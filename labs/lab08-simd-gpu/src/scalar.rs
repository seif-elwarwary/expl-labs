use crate::dataset::{AosRow, Dataset, QueryParams};
use crate::AggResult;

/// Tier 1 (Naive Scalar Baseline): Idiomatic Rust branching loop over AoS rows.
pub fn eval_scalar_aos(rows: &[AosRow], params: QueryParams) -> AggResult {
    let mut sum: i64 = 0;
    let mut count: u64 = 0;
    for r in rows {
        if r.x > params.threshold && r.y < params.cap {
            sum += r.z as i64;
            count += 1;
        }
    }
    AggResult { sum_z: sum, count }
}

/// Scalar SoA reference helper for testing parity without allocating AoS padding.
pub fn eval_scalar_soa(ds: &Dataset, params: QueryParams) -> AggResult {
    let mut sum: i64 = 0;
    let mut count: u64 = 0;
    for i in 0..ds.len() {
        if ds.x[i] > params.threshold && ds.y[i] < params.cap {
            sum += ds.z[i] as i64;
            count += 1;
        }
    }
    AggResult { sum_z: sum, count }
}
