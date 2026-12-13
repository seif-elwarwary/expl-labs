pub mod dataset;
pub mod gpu;
pub mod scalar;
pub mod simd_cpu;

pub use dataset::{AosRow, Dataset, QueryParams};
pub use gpu::{GpuExecutor, GpuRunReport};
pub use scalar::eval_scalar_aos;
pub use simd_cpu::{eval_simd_parallel_soa, eval_simd_single_soa};

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct AggResult {
    pub sum_z: i64,
    pub count: u64,
}
