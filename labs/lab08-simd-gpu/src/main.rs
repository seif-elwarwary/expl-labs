use anyhow::Result;
use clap::{Parser, Subcommand};
use lab08_simd_gpu::{
    eval_scalar_aos, eval_simd_parallel_soa, eval_simd_single_soa, Dataset, GpuExecutor,
    QueryParams,
};
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "lab08-simd-gpu",
    about = "Phase 0 PRD 08: Hardware & GPU Compute — Scalar vs SIMD SoA vs wgpu WGSL"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run 1M / 10M / 50M sweep benchmarks across all 3 tiers + bit-exact parity gate
    VerifyGates {
        #[arg(long, default_value_t = false)]
        include_50m: bool,
    },
}

fn time_best_of<F, R>(iters: usize, mut f: F) -> (R, f64)
where
    F: FnMut() -> R,
{
    let mut best_ms = f64::INFINITY;
    let mut last = None;
    for _ in 0..iters {
        let t0 = Instant::now();
        let r = std::hint::black_box(f());
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if ms < best_ms {
            best_ms = ms;
        }
        last = Some(r);
    }
    (last.unwrap(), best_ms)
}

fn verify_gates(include_50m: bool) -> Result<()> {
    println!("=== Lab 08 (Hardware & GPU Compute: Scalar vs SIMD vs wgpu) ===");
    let gpu = match GpuExecutor::try_new() {
        Ok(g) => {
            println!(
                "wgpu Adapter: {} (backend={}, type={})",
                g.adapter_name, g.backend, g.device_type
            );
            Some(g)
        }
        Err(e) => {
            println!("wgpu Adapter: unavailable ({e}); running CPU Tier 1 & Tier 2");
            None
        }
    };

    // Gate 1: Bit-exact parity across tricky edge cases
    let edge_cases = [
        ("empty-0", 0usize, QueryParams { threshold: 0, cap: 0 }),
        ("single-1", 1, QueryParams { threshold: -50_000, cap: 50_000 }),
        ("prime-257", 257, QueryParams { threshold: 0, cap: 10_000 }),
        ("non-pow2-10003", 10_003, QueryParams { threshold: -5_000, cap: 5_000 }),
        ("all-filtered-out", 4096, QueryParams { threshold: 100_000, cap: -100_000 }),
        ("all-match-neg", 4097, QueryParams { threshold: -100_000, cap: 100_000 }),
    ];
    for (name, len, params) in edge_cases {
        let ds = Dataset::generate(len, 1337);
        let aos = ds.to_aos();
        let t1 = eval_scalar_aos(&aos, params);
        let t2s = eval_simd_single_soa(&ds, params);
        let t2p = eval_simd_parallel_soa(&ds, params);
        assert_eq!(t1, t2s, "Tier 2 single mismatch on {name}");
        assert_eq!(t1, t2p, "Tier 2 parallel mismatch on {name}");
        if let Some(ref g) = gpu {
            let t3 = g.evaluate(&ds, params)?;
            assert_eq!(t1, t3.result, "Tier 3 GPU mismatch on {name}");
        }
    }
    println!(
        "[PASS] Gate 1 (Bit-Exact Parity): {} edge cases (empty, non-pow2, all-pass, all-drop, negative) matched bit-for-bit across all tiers",
        edge_cases.len()
    );

    // Gate 2 & 3: Dataset size sweep (1M, 10M, optional 50M) with GB/s & honest transfer accounting
    let sizes: Vec<usize> = if include_50m {
        vec![1_000_000, 10_000_000, 50_000_000]
    } else {
        vec![1_000_000, 10_000_000, 25_000_000]
    };
    let params = QueryParams {
        threshold: -4_000,
        cap: 8_000,
    };

    for n in sizes {
        let ds = Dataset::generate(n, 42);
        let aos = ds.to_aos();
        let active_gb = ds.active_bytes() as f64 / 1e9;
        let aos_gb = (aos.len() * std::mem::size_of::<lab08_simd_gpu::AosRow>()) as f64 / 1e9;

        let (r1, t1_ms) = time_best_of(3, || {
            eval_scalar_aos(std::hint::black_box(&aos), std::hint::black_box(params))
        });
        let (r2s, t2s_ms) = time_best_of(3, || {
            eval_simd_single_soa(std::hint::black_box(&ds), std::hint::black_box(params))
        });
        let (r2p, t2p_ms) = time_best_of(3, || {
            eval_simd_parallel_soa(std::hint::black_box(&ds), std::hint::black_box(params))
        });
        assert_eq!(r1, r2s);
        assert_eq!(r1, r2p);

        let bw_t1 = active_gb / (t1_ms / 1000.0);
        let bw_t1_raw = aos_gb / (t1_ms / 1000.0);
        let bw_t2s = active_gb / (t2s_ms / 1000.0);
        let bw_t2p = active_gb / (t2p_ms / 1000.0);

        print!(
            "[SWEEP N={:>10}] sum={} cnt={} | T1(Scalar AoS): {:.2}ms ({:.2} eff GB/s, {:.2} raw GB/s) | T2a(SIMD 1T SoA): {:.2}ms ({:.2} GB/s, {:.2}x) | T2b(SIMD+Rayon): {:.2}ms ({:.2} GB/s, {:.2}x)",
            n,
            r1.sum_z,
            r1.count,
            t1_ms,
            bw_t1,
            bw_t1_raw,
            t2s_ms,
            bw_t2s,
            t1_ms / t2s_ms,
            t2p_ms,
            bw_t2p,
            t1_ms / t2p_ms
        );

        if let Some(ref g) = gpu {
            // Skip 50M on software Vulkan if huge, run up to 10M on software Vulkan or all on real GPU
            if g.device_type != "Cpu" || n <= 10_000_000 {
                let rep = g.evaluate(&ds, params)?;
                assert_eq!(r1, rep.result);
                println!(
                    " | T3(wgpu {}): h2d={:.2}ms kern={:.2}ms ({:.2} GB/s) d2h={:.2}ms e2e={:.2}ms ({:.2} GB/s)",
                    rep.device_type,
                    rep.h2d_upload_ms,
                    rep.kernel_exec_ms,
                    rep.kernel_gb_s,
                    rep.d2h_readback_ms,
                    rep.total_e2e_ms,
                    rep.e2e_gb_s
                );
            } else {
                println!(" | T3(wgpu Cpu): skipped >10M on software lavapipe");
            }
        } else {
            println!();
        }
    }

    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::VerifyGates { include_50m } => verify_gates(include_50m)?,
    }
    Ok(())
}
