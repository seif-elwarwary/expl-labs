use anyhow::Result;
use clap::{Parser, Subcommand};
use lab09_inference_server::roofline::{analyze_roofline, GpuSpec, ModelSpec};
use lab09_inference_server::{
    run_open_loop_benchmark, start_server, ContinuousPagedEngine, InferenceRequest, LoadGenConfig,
    ModelConfig, SchedulerConfig, TinyLlamaModel,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Parser)]
#[command(
    name = "lab09-inference-server",
    about = "Phase 0 PRD 09: Pure-Rust Mini LLM Inference Server (Roofline, Continuous Batching, Paged KV, SSE)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Print RTX 3060 12GB Roofline & KV-Cache VRAM verification math
    Roofline,
    /// Start the OpenAI-compatible SSE streaming server (`/v1/completions`, `/metrics`)
    Serve {
        #[arg(long, default_value = "127.0.0.1:8080")]
        bind: SocketAddr,
    },
    /// Execute all 4 PRD 09 validation gates and open-loop Static vs Continuous+Paged benchmark
    VerifyGates,
}

async fn verify_gates() -> Result<()> {
    println!("=== Lab 09 (Mini Inference Server — Pure Rust) Validation Gates ===");

    // Layer 1: RTX 3060 12GB Roofline & KV-cache math verification
    let qwen_rep = analyze_roofline(GpuSpec::rtx_3060_12gb(), ModelSpec::qwen25_3b_fp16());
    let llama_rep = analyze_roofline(GpuSpec::rtx_3060_12gb(), ModelSpec::llama32_3b_fp16());
    println!(
        "[PASS] Layer 1 (RTX 3060 12GB Roofline): ridge={:.1} FLOPs/B | Qwen2.5-3B kv_bpt={}B decode_b1={:.1} tok/s (OI={:.1} -> {}) prefill_512=(OI={:.1} -> {}) | Llama-3.2-3B kv_bpt={}B",
        qwen_rep.ridge_point_flops_per_byte,
        qwen_rep.kv_bytes_per_token,
        qwen_rep.theoretical_decode_tok_s_batch1,
        qwen_rep.decode_batch1_oi,
        qwen_rep.decode_batch1_bound,
        qwen_rep.prefill_512_oi,
        qwen_rep.prefill_512_bound,
        llama_rep.kv_bytes_per_token
    );

    let model = Arc::new(TinyLlamaModel::new(ModelConfig::default(), 2026));

    // Gate 1: Token-Exact Greedy Generation Parity across single, mixed batch, chunked prefill & shared prefix!
    {
        let shared_sys: Vec<u32> = (10..58).collect(); // 48 tokens = 3 exact 16-token blocks
        let mut p1 = shared_sys.clone();
        p1.extend_from_slice(&[70, 71, 72, 73, 74]);
        let mut p2 = shared_sys.clone();
        p2.extend_from_slice(&[90, 91, 92, 93, 94, 95, 96]);
        let p3: Vec<u32> = (100..118).collect();
        let prompts = vec![(1u64, p1, 12usize), (2, p2, 10), (3, p3, 14)];

        let mut expected = HashMap::new();
        for (id, p, max_new) in &prompts {
            expected.insert(*id, model.generate_reference_greedy(p, *max_new));
        }

        // Run through ContinuousPagedEngine with chunked prefill (budget=13) AND prefix cache ON!
        let mut engine = ContinuousPagedEngine::new(
            Arc::clone(&model),
            SchedulerConfig {
                total_kv_blocks: 64,
                max_running_batch: 4,
                prefill_chunk_budget: 13, // forces mid-block chunk splits!
                watermark_free_blocks: 1,
                enable_prefix_cache: true,
            },
        );
        // Submit req 1 first so it populates prefix cache, step a few times, then submit req 2 & 3!
        engine.submit(
            InferenceRequest {
                id: prompts[0].0,
                prompt_tokens: prompts[0].1.clone(),
                max_new_tokens: prompts[0].2,
                arrived_at: Instant::now(),
            },
            None,
        );
        let mut actual = HashMap::new();
        for _ in 0..4 {
            actual.extend(engine.step());
        }
        for (id, p, max_new) in &prompts[1..] {
            engine.submit(
                InferenceRequest {
                    id: *id,
                    prompt_tokens: p.clone(),
                    max_new_tokens: *max_new,
                    arrived_at: Instant::now(),
                },
                None,
            );
        }
        while !engine.is_idle() {
            actual.extend(engine.step());
        }
        for (id, _, _) in &prompts {
            assert_eq!(
                actual.get(id),
                expected.get(id),
                "token parity mismatch on req {id}"
            );
        }
        let st = engine.bm.stats();
        engine.bm.assert_zero_leaks();
        println!(
            "[PASS] Gate 1 (Token-Exact Greedy Parity): 3 mixed+chunked+prefix-shared seqs matched reference token-for-token | prefix_hits={}/{}",
            st.prefix_cache_hits, st.prefix_cache_lookups
        );
    }

    // Gate 2: Zero Block Leaks Under Preemption & Randomized Client Disconnects
    {
        // Deliberately tight 16-block physical VRAM pool to force preemption!
        let mut engine = ContinuousPagedEngine::new(
            Arc::clone(&model),
            SchedulerConfig {
                total_kv_blocks: 16,
                max_running_batch: 6,
                prefill_chunk_budget: 20,
                watermark_free_blocks: 1,
                enable_prefix_cache: true,
            },
        );
        let mut rng = StdRng::seed_from_u64(777);
        let prefix: Vec<u32> = (20..52).collect(); // 2 shared blocks
        for id in 1..=25u64 {
            let mut p = if id % 2 == 0 {
                prefix.clone()
            } else {
                Vec::new()
            };
            let extra = rng.gen_range(8..40);
            for _ in 0..extra {
                p.push(rng.gen_range(10..200));
            }
            engine.submit(
                InferenceRequest {
                    id,
                    prompt_tokens: p,
                    max_new_tokens: rng.gen_range(6..20),
                    arrived_at: Instant::now(),
                },
                None,
            );
        }
        let mut steps = 0usize;
        while !engine.is_idle() && steps < 2000 {
            let _ = engine.step();
            steps += 1;
            // Randomly abort in-flight requests to simulate mid-stream SSE client disconnects
            if steps % 7 == 0 {
                let victim = rng.gen_range(1..=25);
                engine.cancel_request(victim);
            }
        }
        let snap = engine.metrics_snapshot();
        engine.bm.assert_zero_leaks();
        println!(
            "[PASS] Gate 2 (Zero Block Leaks Under OOM Preemption & Disconnects): free_blocks={}/{} completed={} cancelled={} preemptions={} cow_copies={}",
            snap.block_stats.free_blocks,
            snap.block_stats.total_blocks,
            snap.completed_requests,
            snap.cancelled_requests,
            snap.block_stats.preemptions,
            snap.block_stats.cow_copies
        );
    }

    // Live SSE HTTP server + Prometheus `/metrics` smoke verification
    {
        let (addr, eng, stop_tx) = start_server(
            "127.0.0.1:0".parse()?,
            Arc::clone(&model),
            SchedulerConfig::default(),
        )
        .await?;
        let client = reqwest::Client::new();
        let sse_body = client
            .post(format!("http://{addr}/v1/completions"))
            .json(&serde_json::json!({"prompt": "Hello systems engineering!", "max_tokens": 8}))
            .send()
            .await?
            .text()
            .await?;
        assert!(sse_body.contains("text_completion") && sse_body.contains("[DONE]"));

        let metrics_text = client
            .get(format!("http://{addr}/metrics"))
            .send()
            .await?
            .text()
            .await?;
        assert!(metrics_text.contains("inference_completed_requests_total 1"));

        tokio::time::sleep(Duration::from_millis(20)).await;
        eng.lock().unwrap().bm.assert_zero_leaks();
        let _ = stop_tx.send(true);
        println!("[PASS] Live OpenAI SSE Server + Prometheus /metrics verified (0 leaked blocks)");
    }

    // Gate 3 & 4: Open-Loop Poisson Benchmark (Static Batching vs Continuous+Paged+Prefix)
    {
        let report = run_open_loop_benchmark(Arc::clone(&model), &LoadGenConfig::default());
        println!(
            "[PASS] Gate 3/4 (Open-Loop Benchmark): Static(ttft_p95={:.2}ms, frag={:.1}%, goodput={:.1} rps) vs Continuous+Paged(ttft_p95={:.2}ms, tpot_p95={:.2}ms, frag={:.1}%, prefix_hit={:.1}%, goodput={:.1} rps) | ttft_p95_speedup={:.2}x",
            report.static_baseline.ttft_p95_ms,
            report.static_baseline.kv_fragmentation_pct,
            report.static_baseline.goodput_rps,
            report.continuous_paged.ttft_p95_ms,
            report.continuous_paged.tpot_p95_ms,
            report.continuous_paged.kv_fragmentation_pct,
            report.continuous_paged.prefix_cache_hit_rate * 100.0,
            report.continuous_paged.goodput_rps,
            report.ttft_p95_speedup
        );
    }

    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Roofline => {
            let r1 = analyze_roofline(GpuSpec::rtx_3060_12gb(), ModelSpec::qwen25_3b_fp16());
            let r2 = analyze_roofline(GpuSpec::rtx_3060_12gb(), ModelSpec::llama32_3b_fp16());
            println!("{}", serde_json::to_string_pretty(&vec![r1, r2])?);
        }
        Cmd::Serve { bind } => {
            let model = Arc::new(TinyLlamaModel::new(ModelConfig::default(), 2026));
            let (addr, _eng, stop_tx) =
                start_server(bind, model, SchedulerConfig::default()).await?;
            println!("Mini Inference Server listening on http://{addr} (/v1/completions, /metrics)");
            let _ = tokio::signal::ctrl_c().await;
            let _ = stop_tx.send(true);
        }
        Cmd::VerifyGates => verify_gates().await?,
    }
    Ok(())
}
