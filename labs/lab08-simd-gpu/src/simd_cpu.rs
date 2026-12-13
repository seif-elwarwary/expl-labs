use crate::dataset::{Dataset, QueryParams};
use crate::AggResult;
use rayon::prelude::*;
use wide::{i32x8, CmpGt, CmpLt};

/// Cache-friendly chunk size: 32,768 i32 elements * 3 columns * 4B = 384 KiB,
/// streaming cleanly through L2 cache with zero cross-thread false sharing.
const L2_CHUNK_ELEMS: usize = 32_768;

/// Process a contiguous SoA slice using explicit 8-wide SIMD (`i32x8`) and
/// completely branchless masking (`cmp_gt & cmp_lt`).
#[inline]
fn eval_simd_chunk(xs: &[i32], ys: &[i32], zs: &[i32], params: QueryParams) -> AggResult {
    let len = xs.len();
    let v_thresh = i32x8::splat(params.threshold);
    let v_cap = i32x8::splat(params.cap);
    let v_one = i32x8::splat(1);

    let mut sum: i64 = 0;
    let mut count: u64 = 0;

    // Accumulate inside i32x8 lanes in sub-blocks of 256 vectors (2,048 elements)
    // before widening to i64 so i32 lanes cannot overflow (max |z| <= 2048 -> 2048 * 256 < 2^19).
    let vec_count = len / 8;
    let mut idx = 0usize;
    while idx < vec_count {
        let block_end = (idx + 256).min(vec_count);
        let mut acc_sum = i32x8::splat(0);
        let mut acc_cnt = i32x8::splat(0);

        for v in idx..block_end {
            let off = v * 8;
            let vx = i32x8::new([
                xs[off],
                xs[off + 1],
                xs[off + 2],
                xs[off + 3],
                xs[off + 4],
                xs[off + 5],
                xs[off + 6],
                xs[off + 7],
            ]);
            let vy = i32x8::new([
                ys[off],
                ys[off + 1],
                ys[off + 2],
                ys[off + 3],
                ys[off + 4],
                ys[off + 5],
                ys[off + 6],
                ys[off + 7],
            ]);
            let vz = i32x8::new([
                zs[off],
                zs[off + 1],
                zs[off + 2],
                zs[off + 3],
                zs[off + 4],
                zs[off + 5],
                zs[off + 6],
                zs[off + 7],
            ]);

            // Branchless mask: all 1-bits (-1) where predicate holds, 0 otherwise.
            let mask = vx.cmp_gt(v_thresh) & vy.cmp_lt(v_cap);
            acc_sum += vz & mask;
            acc_cnt += v_one & mask;
        }

        let s_arr: [i32; 8] = acc_sum.into();
        let c_arr: [i32; 8] = acc_cnt.into();
        for lane in 0..8 {
            sum += s_arr[lane] as i64;
            count += c_arr[lane] as u64;
        }
        idx = block_end;
    }

    // Scalar tail for non-multiple-of-8 dataset sizes
    for i in (vec_count * 8)..len {
        let pred = ((xs[i] > params.threshold) & (ys[i] < params.cap)) as i64;
        sum += (zs[i] as i64) * pred;
        count += pred as u64;
    }

    AggResult { sum_z: sum, count }
}

/// Tier 2a: Single-threaded Cache-Aware SIMD over SoA.
pub fn eval_simd_single_soa(ds: &Dataset, params: QueryParams) -> AggResult {
    eval_simd_chunk(&ds.x, &ds.y, &ds.z, params)
}

/// Tier 2b: Multi-threaded Cache-Aware SIMD (`wide::i32x8` + `rayon` L2-aligned chunking).
pub fn eval_simd_parallel_soa(ds: &Dataset, params: QueryParams) -> AggResult {
    let n = ds.len();
    if n == 0 {
        return AggResult { sum_z: 0, count: 0 };
    }
    let num_chunks = n.div_ceil(L2_CHUNK_ELEMS);
    (0..num_chunks)
        .into_par_iter()
        .map(|ci| {
            let start = ci * L2_CHUNK_ELEMS;
            let end = (start + L2_CHUNK_ELEMS).min(n);
            eval_simd_chunk(&ds.x[start..end], &ds.y[start..end], &ds.z[start..end], params)
        })
        .reduce(
            || AggResult { sum_z: 0, count: 0 },
            |a, b| AggResult {
                sum_z: a.sum_z + b.sum_z,
                count: a.count + b.count,
            },
        )
}
