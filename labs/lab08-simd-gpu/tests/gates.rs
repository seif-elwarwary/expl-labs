use lab08_simd_gpu::{
    eval_scalar_aos, eval_simd_parallel_soa, eval_simd_single_soa, Dataset, GpuExecutor,
    QueryParams,
};

#[test]
fn gate1_bit_exact_parity_across_boundary_conditions() {
    let cases = [
        (0usize, 0, 0),
        (1, -100_000, 100_000),
        (7, -1000, 1000),
        (255, 0, 10000),
        (256, -5000, 5000),
        (257, -5000, 5000),
        (4099, 100_000, -100_000), // empty match set
        (4099, -100_000, 100_000), // full match set
        (131_077, -2000, 9000),    // non-power-of-two multi-chunk
    ];

    let gpu = GpuExecutor::try_new().ok();

    for (len, threshold, cap) in cases {
        let ds = Dataset::generate(len, 999);
        let aos = ds.to_aos();
        let p = QueryParams { threshold, cap };
        let t1 = eval_scalar_aos(&aos, p);
        let t2s = eval_simd_single_soa(&ds, p);
        let t2p = eval_simd_parallel_soa(&ds, p);
        assert_eq!(t1, t2s, "single SIMD mismatch len={len}");
        assert_eq!(t1, t2p, "parallel SIMD mismatch len={len}");
        if let Some(ref g) = gpu {
            let t3 = g.evaluate(&ds, p).unwrap();
            assert_eq!(t1, t3.result, "GPU mismatch len={len}");
        }
    }
}
