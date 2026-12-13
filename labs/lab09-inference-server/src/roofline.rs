use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct ModelSpec {
    pub name: String,
    pub params_billions: f64,
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub bytes_per_element: usize, // 2 for FP16/BF16, 1 for FP8
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuSpec {
    pub name: String,
    pub vram_gb: f64,
    pub hbm_bandwidth_gb_s: f64,
    pub peak_fp16_tflops: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ContextMemoryPoint {
    pub context_len: usize,
    pub kv_cache_mb_per_seq: f64,
    pub max_concurrent_seqs_in_vram: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct RooflineReport {
    pub gpu: GpuSpec,
    pub model: ModelSpec,
    pub kv_bytes_per_token: usize,
    pub weights_gb: f64,
    pub available_kv_vram_gb: f64,
    pub ridge_point_flops_per_byte: f64,
    pub decode_batch1_oi: f64,
    pub decode_batch1_bound: String,
    pub prefill_512_oi: f64,
    pub prefill_512_bound: String,
    pub theoretical_decode_tok_s_batch1: f64,
    pub context_sweep: Vec<ContextMemoryPoint>,
}

impl GpuSpec {
    pub fn rtx_3060_12gb() -> Self {
        Self {
            name: "NVIDIA RTX 3060 12GB (Ampere)".into(),
            vram_gb: 12.0,
            hbm_bandwidth_gb_s: 360.0,
            peak_fp16_tflops: 51.2, // FP16 Tensor Core without sparsity
        }
    }
}

impl ModelSpec {
    pub fn qwen25_3b_fp16() -> Self {
        Self {
            name: "Qwen2.5-3B (FP16)".into(),
            params_billions: 3.09,
            num_layers: 36,
            num_kv_heads: 2,
            head_dim: 128,
            bytes_per_element: 2,
        }
    }

    pub fn llama32_3b_fp16() -> Self {
        Self {
            name: "Llama-3.2-3B (FP16)".into(),
            params_billions: 3.21,
            num_layers: 28,
            num_kv_heads: 8,
            head_dim: 128,
            bytes_per_element: 2,
        }
    }
}

/// Exact KV-cache bytes per token equation from PRD 09:
/// `2 * num_layers * num_kv_heads * head_dim * bytes_per_element`
pub fn kv_bytes_per_token(m: &ModelSpec) -> usize {
    2 * m.num_layers * m.num_kv_heads * m.head_dim * m.bytes_per_element
}

/// Compute full hardware roofline & VRAM capacity verification report.
pub fn analyze_roofline(gpu: GpuSpec, model: ModelSpec) -> RooflineReport {
    let kv_bpt = kv_bytes_per_token(&model);
    let weights_gb = model.params_billions * (model.bytes_per_element as f64);
    // Reserve ~1.0 GB for CUDA context, activations, and workspace overhead.
    let available_kv_vram_gb = (gpu.vram_gb - weights_gb - 1.0).max(0.0);

    // Ridge Point (FLOPs/Byte) = Peak FP16 FLOP/s / Memory Bandwidth (Bytes/s)
    let ridge_point = (gpu.peak_fp16_tflops * 1e12) / (gpu.hbm_bandwidth_gb_s * 1e9);

    // Decode (batch=1): ~2 FLOPs per weight param, reading 2 bytes per param -> OI ≈ 1.0 FLOP/byte (heavily memory-bound!)
    let decode_batch1_oi = 2.0 / (model.bytes_per_element as f64);
    let decode_bound = if decode_batch1_oi < ridge_point {
        "MEMORY_BANDWIDTH_BOUND"
    } else {
        "COMPUTE_BOUND"
    };

    // Prefill (512 tokens): matrix-matrix GEMM reuses weights across 512 tokens -> OI ≈ 512 FLOPs/byte (compute-bound!)
    let prefill_512_oi = (2.0 * 512.0) / (model.bytes_per_element as f64);
    let prefill_bound = if prefill_512_oi < ridge_point {
        "MEMORY_BANDWIDTH_BOUND"
    } else {
        "COMPUTE_BOUND"
    };

    // Memory-bandwidth ceiling for single-stream decode (tokens/sec) = BW / weight_bytes
    let theoretical_decode_tok_s_batch1 = gpu.hbm_bandwidth_gb_s / weights_gb;

    let context_sweep = [512usize, 2048, 4096]
        .into_iter()
        .map(|ctx| {
            let bytes = (kv_bpt * ctx) as f64;
            let mb = bytes / (1024.0 * 1024.0);
            let max_seqs = ((available_kv_vram_gb * 1024.0) / mb).floor() as usize;
            ContextMemoryPoint {
                context_len: ctx,
                kv_cache_mb_per_seq: mb,
                max_concurrent_seqs_in_vram: max_seqs,
            }
        })
        .collect();

    RooflineReport {
        gpu,
        model,
        kv_bytes_per_token: kv_bpt,
        weights_gb,
        available_kv_vram_gb,
        ridge_point_flops_per_byte: ridge_point,
        decode_batch1_oi,
        decode_batch1_bound: decode_bound.into(),
        prefill_512_oi,
        prefill_512_bound: prefill_bound.into(),
        theoretical_decode_tok_s_batch1,
        context_sweep,
    }
}
