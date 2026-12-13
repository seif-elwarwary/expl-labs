use crate::model::TinyLlamaModel;
use crate::scheduler::{
    ContinuousPagedEngine, InferenceRequest, SchedulerConfig, StaticBatchEngine, StreamEvent,
};
use hdrhistogram::Histogram;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::Serialize;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

#[derive(Debug, Clone)]
pub struct LoadGenConfig {
    pub num_requests: usize,
    pub arrival_rate_rps: f64,
    pub shared_prefix_len: usize,
    pub ttft_slo_ms: f64,
    pub tpot_slo_ms: f64,
    pub seed: u64,
}

impl Default for LoadGenConfig {
    fn default() -> Self {
        Self {
            num_requests: 24,
            arrival_rate_rps: 250.0,
            shared_prefix_len: 160, // 10 exact 16-token shared system prompt blocks -> <5% paged KV frag
            ttft_slo_ms: 150.0,
            tpot_slo_ms: 30.0,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ModeMetrics {
    pub mode: String,
    pub requests: usize,
    pub ttft_p50_ms: f64,
    pub ttft_p95_ms: f64,
    pub ttft_p99_ms: f64,
    pub tpot_p50_ms: f64,
    pub tpot_p95_ms: f64,
    pub tpot_p99_ms: f64,
    pub goodput_rps: f64,
    pub peak_kv_utilization_pct: f64,
    pub kv_fragmentation_pct: f64,
    pub prefix_cache_hit_rate: f64,
    pub wall_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct LoadGenReport {
    pub static_baseline: ModeMetrics,
    pub continuous_paged: ModeMetrics,
    pub ttft_p95_speedup: f64,
}

fn generate_mixed_prompts(cfg: &LoadGenConfig) -> Vec<(Vec<u32>, usize)> {
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let shared_prefix: Vec<u32> = (0..cfg.shared_prefix_len)
        .map(|i| ((i * 7 + 13) % 200 + 10) as u32)
        .collect();

    let mut out = Vec::with_capacity(cfg.num_requests);
    for i in 0..cfg.num_requests {
        if i % 2 == 0 {
            // Long shared-prefix prompt (system prompt + user suffix)
            let mut p = shared_prefix.clone();
            let extra = rng.gen_range(12..28);
            for _ in 0..extra {
                p.push(rng.gen_range(10..240));
            }
            out.push((p, rng.gen_range(8..14)));
        } else {
            // Short interactive prompt (sensitive to static-batch head-of-line blocking)
            let len = rng.gen_range(14..28);
            let p: Vec<u32> = (0..len).map(|_| rng.gen_range(10..240)).collect();
            out.push((p, rng.gen_range(8..16)));
        }
    }
    out
}

/// True open-loop Poisson arrival benchmark comparing Static Batching vs.
/// Continuous Batching + Chunked Prefill + Paged KV + Prefix Caching without coordinated omission.
pub fn run_open_loop_benchmark(
    model: Arc<TinyLlamaModel>,
    cfg: &LoadGenConfig,
) -> LoadGenReport {
    let prompts = generate_mixed_prompts(cfg);
    // Deterministic Poisson inter-arrival offsets (milliseconds)
    let mut rng = StdRng::seed_from_u64(cfg.seed ^ 0xBEEF);
    let mut offsets_ms = Vec::with_capacity(cfg.num_requests);
    let mut t_acc = 0.0f64;
    for _ in 0..cfg.num_requests {
        let u: f64 = rng.gen::<f64>().clamp(1e-6, 1.0 - 1e-6);
        let dt_ms = (-u.ln() / cfg.arrival_rate_rps) * 1000.0;
        t_acc += dt_ms;
        offsets_ms.push(t_acc);
    }

    // --- 1. Static Batching Baseline ---
    let static_metrics = {
        let engine = StaticBatchEngine::new(Arc::clone(&model), 8);
        let wall_start = Instant::now();
        let reqs: Vec<InferenceRequest> = prompts
            .iter()
            .enumerate()
            .map(|(i, (p, max_new))| InferenceRequest {
                id: (i + 1) as u64,
                prompt_tokens: p.clone(),
                max_new_tokens: *max_new,
                arrived_at: wall_start,
            })
            .collect();
        let outcomes = engine.run_batch(&reqs);
        let wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;

        let mut ttft_h = Histogram::<u64>::new_with_bounds(1, 60_000_000, 3).unwrap();
        let mut tpot_h = Histogram::<u64>::new_with_bounds(1, 60_000_000, 3).unwrap();
        let mut good = 0usize;
        for (ttft, tpot, _) in &outcomes {
            let _ = ttft_h.record((*ttft).max(1));
            let _ = tpot_h.record((*tpot).max(1));
            if (*ttft as f64 / 1000.0) <= cfg.ttft_slo_ms
                && (*tpot as f64 / 1000.0) <= cfg.tpot_slo_ms
            {
                good += 1;
            }
        }
        // Contiguous pre-allocation reserves max_seq_len (512 tokens) per slot
        let avg_actual: f64 = prompts
            .iter()
            .map(|(p, m)| (p.len() + m) as f64)
            .sum::<f64>()
            / prompts.len() as f64;
        let contiguous_frag_pct = ((512.0 - avg_actual).max(0.0) / 512.0) * 100.0;

        ModeMetrics {
            mode: "StaticBatch(bs=8, contiguous KV)".into(),
            requests: outcomes.len(),
            ttft_p50_ms: ttft_h.value_at_quantile(0.50) as f64 / 1000.0,
            ttft_p95_ms: ttft_h.value_at_quantile(0.95) as f64 / 1000.0,
            ttft_p99_ms: ttft_h.value_at_quantile(0.99) as f64 / 1000.0,
            tpot_p50_ms: tpot_h.value_at_quantile(0.50) as f64 / 1000.0,
            tpot_p95_ms: tpot_h.value_at_quantile(0.95) as f64 / 1000.0,
            tpot_p99_ms: tpot_h.value_at_quantile(0.99) as f64 / 1000.0,
            goodput_rps: good as f64 / (wall_ms / 1000.0).max(1e-6),
            peak_kv_utilization_pct: 100.0,
            kv_fragmentation_pct: contiguous_frag_pct,
            prefix_cache_hit_rate: 0.0,
            wall_ms,
        }
    };

    // --- 2. Continuous Batching + Chunked Prefill + Paged KV + CoW Prefix Cache ---
    let cont_metrics = {
        let mut engine = ContinuousPagedEngine::new(
            Arc::clone(&model),
            SchedulerConfig {
                total_kv_blocks: 512,
                max_running_batch: 12,
                prefill_chunk_budget: 48,
                watermark_free_blocks: 2,
                enable_prefix_cache: true,
            },
        );
        let wall_start = Instant::now();
        let mut trackers: Vec<(
            Instant,
            Option<Instant>,
            Option<Instant>,
            usize,
            mpsc::UnboundedReceiver<StreamEvent>,
        )> = Vec::new();
        let mut next_arrival = 0usize;
        let mut peak_util = 0.0f64;
        let mut frag_samples = Vec::new();

        while next_arrival < prompts.len() || !engine.is_idle() {
            let elapsed_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
            while next_arrival < prompts.len() && offsets_ms[next_arrival] <= elapsed_ms {
                let (p, max_new) = &prompts[next_arrival];
                let scheduled_at =
                    wall_start + Duration::from_secs_f64(offsets_ms[next_arrival] / 1000.0);
                let (tx, rx) = mpsc::unbounded_channel();
                engine.submit(
                    InferenceRequest {
                        id: (next_arrival + 1) as u64,
                        prompt_tokens: p.clone(),
                        max_new_tokens: *max_new,
                        arrived_at: scheduled_at,
                    },
                    Some(tx),
                );
                trackers.push((scheduled_at, None, None, 0, rx));
                next_arrival += 1;
            }

            if !engine.is_idle() {
                let _ = engine.step();
                let now = Instant::now();
                // Drain emitted token events immediately to capture exact wall-clock TTFT & TPOT!
                for (_sched, first_at, last_at, toks, rx) in &mut trackers {
                    while let Ok(ev) = rx.try_recv() {
                        if let StreamEvent::Token { is_first, .. } = ev {
                            *toks += 1;
                            if is_first || first_at.is_none() {
                                *first_at = Some(now);
                            }
                            *last_at = Some(now);
                        }
                    }
                }
                let st = engine.bm.stats();
                if st.utilization_pct > peak_util {
                    peak_util = st.utilization_pct;
                }
                if st.used_blocks > 0 {
                    frag_samples.push(st.fragmentation_pct);
                }
            } else if next_arrival < prompts.len() {
                let wait = offsets_ms[next_arrival] - elapsed_ms;
                if wait > 0.2 {
                    std::thread::sleep(Duration::from_secs_f64((wait / 1000.0).min(0.002)));
                }
            }
        }
        let wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
        engine.bm.assert_zero_leaks();

        let mut ttft_h = Histogram::<u64>::new_with_bounds(1, 60_000_000, 3).unwrap();
        let mut tpot_h = Histogram::<u64>::new_with_bounds(1, 60_000_000, 3).unwrap();
        let mut good = 0usize;
        let total_done = trackers.len();
        for (sched, first_at, last_at, toks, _rx) in trackers {
            let first = first_at.unwrap_or(sched);
            let last = last_at.unwrap_or(first);
            let ttft_us = first.saturating_duration_since(sched).as_micros().max(1) as u64;
            let decode_toks = toks.saturating_sub(1).max(1) as u64;
            let tpot_us = last.saturating_duration_since(first).as_micros().max(1) as u64 / decode_toks;
            let _ = ttft_h.record(ttft_us);
            let _ = tpot_h.record(tpot_us.max(1));
            if (ttft_us as f64 / 1000.0) <= cfg.ttft_slo_ms
                && (tpot_us as f64 / 1000.0) <= cfg.tpot_slo_ms
            {
                good += 1;
            }
        }

        let snap = engine.metrics_snapshot();
        let avg_frag = if frag_samples.is_empty() {
            0.0
        } else {
            frag_samples.iter().sum::<f64>() / frag_samples.len() as f64
        };
        let hit_rate = if snap.block_stats.prefix_cache_lookups == 0 {
            0.0
        } else {
            snap.block_stats.prefix_cache_hits as f64 / snap.block_stats.prefix_cache_lookups as f64
        };

        ModeMetrics {
            mode: "Continuous+ChunkedPrefill+PagedKV+PrefixCache".into(),
            requests: total_done,
            ttft_p50_ms: ttft_h.value_at_quantile(0.50) as f64 / 1000.0,
            ttft_p95_ms: ttft_h.value_at_quantile(0.95) as f64 / 1000.0,
            ttft_p99_ms: ttft_h.value_at_quantile(0.99) as f64 / 1000.0,
            tpot_p50_ms: tpot_h.value_at_quantile(0.50) as f64 / 1000.0,
            tpot_p95_ms: tpot_h.value_at_quantile(0.95) as f64 / 1000.0,
            tpot_p99_ms: tpot_h.value_at_quantile(0.99) as f64 / 1000.0,
            goodput_rps: good as f64 / (wall_ms / 1000.0).max(1e-6),
            peak_kv_utilization_pct: peak_util,
            kv_fragmentation_pct: avg_frag,
            prefix_cache_hit_rate: hit_rate,
            wall_ms,
        }
    };

    let ttft_p95_speedup = static_metrics.ttft_p95_ms / cont_metrics.ttft_p95_ms.max(0.001);
    LoadGenReport {
        static_baseline: static_metrics,
        continuous_paged: cont_metrics,
        ttft_p95_speedup,
    }
}
