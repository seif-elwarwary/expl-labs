use lab09_inference_server::roofline::{analyze_roofline, kv_bytes_per_token, GpuSpec, ModelSpec};
use lab09_inference_server::{
    ContinuousPagedEngine, InferenceRequest, ModelConfig, SchedulerConfig, TinyLlamaModel,
};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

#[test]
fn roofline_kv_math_matches_exact_formula() {
    let qwen = ModelSpec::qwen25_3b_fp16();
    // 2 * 36 * 2 * 128 * 2 = 36,864 bytes/token
    assert_eq!(kv_bytes_per_token(&qwen), 36_864);
    let rep = analyze_roofline(GpuSpec::rtx_3060_12gb(), qwen);
    assert!(rep.ridge_point_flops_per_byte > 140.0);
    assert_eq!(rep.decode_batch1_bound, "MEMORY_BANDWIDTH_BOUND");
    assert_eq!(rep.prefill_512_bound, "COMPUTE_BOUND");
}

#[test]
fn gate1_token_exact_greedy_parity_with_chunked_prefill_and_prefix_cache() {
    let model = Arc::new(TinyLlamaModel::new(ModelConfig::default(), 101));
    let shared: Vec<u32> = (10..42).collect(); // 32 tokens = 2 exact 16-token blocks
    let mut p1 = shared.clone();
    p1.extend_from_slice(&[50, 51, 52, 53]);
    let mut p2 = shared.clone();
    p2.extend_from_slice(&[80, 81, 82, 83, 84]);

    let ref1 = model.generate_reference_greedy(&p1, 10);
    let ref2 = model.generate_reference_greedy(&p2, 10);

    let mut eng = ContinuousPagedEngine::new(
        Arc::clone(&model),
        SchedulerConfig {
            total_kv_blocks: 64,
            max_running_batch: 4,
            prefill_chunk_budget: 11,
            watermark_free_blocks: 1,
            enable_prefix_cache: true,
        },
    );
    eng.submit(
        InferenceRequest {
            id: 1,
            prompt_tokens: p1,
            max_new_tokens: 10,
            arrived_at: Instant::now(),
        },
        None,
    );
    let mut out = HashMap::new();
    for _ in 0..4 {
        out.extend(eng.step());
    }
    eng.submit(
        InferenceRequest {
            id: 2,
            prompt_tokens: p2,
            max_new_tokens: 10,
            arrived_at: Instant::now(),
        },
        None,
    );
    while !eng.is_idle() {
        out.extend(eng.step());
    }

    assert_eq!(out[&1], ref1);
    assert_eq!(out[&2], ref2);
    assert!(eng.bm.prefix_cache_hits >= 2);
    eng.bm.assert_zero_leaks();
}

#[test]
fn gate2_zero_block_leaks_under_preemption_and_cancellations() {
    let model = Arc::new(TinyLlamaModel::new(ModelConfig::default(), 202));
    let mut eng = ContinuousPagedEngine::new(
        Arc::clone(&model),
        SchedulerConfig {
            total_kv_blocks: 12, // Very tight pool to force preemptions
            max_running_batch: 5,
            prefill_chunk_budget: 16,
            watermark_free_blocks: 1,
            enable_prefix_cache: true,
        },
    );
    for id in 1..=15u64 {
        let prompt: Vec<u32> = (0..36).map(|i| ((i + id as usize) % 200 + 10) as u32).collect();
        eng.submit(
            InferenceRequest {
                id,
                prompt_tokens: prompt,
                max_new_tokens: 12,
                arrived_at: Instant::now(),
            },
            None,
        );
    }
    let mut steps = 0;
    while !eng.is_idle() && steps < 1500 {
        let _ = eng.step();
        steps += 1;
        if steps % 5 == 0 {
            eng.cancel_request((steps as u64 % 15) + 1);
        }
    }
    eng.bm.assert_zero_leaks();
}
