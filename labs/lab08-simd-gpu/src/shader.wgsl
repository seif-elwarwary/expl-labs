struct Params {
    len: u32,
    threshold: i32,
    cap: i32,
    _pad: u32,
};

struct PartialAgg {
    sum_lo: u32,
    sum_hi: u32,
    cnt_lo: u32,
    cnt_hi: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> col_x: array<i32>;
@group(0) @binding(2) var<storage, read> col_y: array<i32>;
@group(0) @binding(3) var<storage, read> col_z: array<i32>;
@group(0) @binding(4) var<storage, read_write> partials: array<PartialAgg>;

var<workgroup> wg_sum_lo: array<u32, 256>;
var<workgroup> wg_sum_hi: array<u32, 256>;
var<workgroup> wg_cnt_lo: array<u32, 256>;
var<workgroup> wg_cnt_hi: array<u32, 256>;

// Exact 64-bit two's-complement addition using (lo, hi) u32 pairs so WGSL matches CPU i64 bit-for-bit.
fn add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    let carry = select(0u, 1u, lo < a.x);
    let hi = a.y + b.y + carry;
    return vec2<u32>(lo, hi);
}

fn sign_extend_i32(v: i32) -> vec2<u32> {
    let lo = bitcast<u32>(v);
    let hi = select(0u, 0xFFFFFFFFu, v < 0);
    return vec2<u32>(lo, hi);
}

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let tid = lid.x;
    let stride = num_wg.x * 256u;
    var idx = wid.x * 256u + tid;

    var local_sum = vec2<u32>(0u, 0u);
    var local_cnt = vec2<u32>(0u, 0u);

    // Grid-stride loop handles arbitrary non-power-of-two sizes up to 100M+ elements cleanly.
    while (idx < params.len) {
        let x = col_x[idx];
        let y = col_y[idx];
        if (x > params.threshold && y < params.cap) {
            local_sum = add64(local_sum, sign_extend_i32(col_z[idx]));
            local_cnt = add64(local_cnt, vec2<u32>(1u, 0u));
        }
        idx = idx + stride;
    }

    wg_sum_lo[tid] = local_sum.x;
    wg_sum_hi[tid] = local_sum.y;
    wg_cnt_lo[tid] = local_cnt.x;
    wg_cnt_hi[tid] = local_cnt.y;
    workgroupBarrier();

    // Parallel workgroup tree reduction in shared memory
    var offset = 128u;
    while (offset > 0u) {
        if (tid < offset) {
            let a_sum = vec2<u32>(wg_sum_lo[tid], wg_sum_hi[tid]);
            let b_sum = vec2<u32>(wg_sum_lo[tid + offset], wg_sum_hi[tid + offset]);
            let r_sum = add64(a_sum, b_sum);
            wg_sum_lo[tid] = r_sum.x;
            wg_sum_hi[tid] = r_sum.y;

            let a_cnt = vec2<u32>(wg_cnt_lo[tid], wg_cnt_hi[tid]);
            let b_cnt = vec2<u32>(wg_cnt_lo[tid + offset], wg_cnt_hi[tid + offset]);
            let r_cnt = add64(a_cnt, b_cnt);
            wg_cnt_lo[tid] = r_cnt.x;
            wg_cnt_hi[tid] = r_cnt.y;
        }
        workgroupBarrier();
        offset = offset >> 1u;
    }

    if (tid == 0u) {
        partials[wid.x] = PartialAgg(wg_sum_lo[0], wg_sum_hi[0], wg_cnt_lo[0], wg_cnt_hi[0]);
    }
}
