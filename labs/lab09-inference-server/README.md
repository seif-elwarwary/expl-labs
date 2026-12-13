# Lab 09 — Pure-Rust Mini LLM Inference Server (Roofline, Continuous Batching, Paged KV & SSE)

> **Domain:** AI Inference & Serving Systems (PRD 09) | **Crate:** `lab09-inference-server` | **Language:** Pure Rust (`tokio`, `axum`, `hdrhistogram`)

## Overview

A complete, self-contained **LLM inference serving engine** written in pure Rust across all three systems layers of PRD 09:
1. **Layer 1 (Hardware Roofline & KV-Cache Math):** Verifies exact RTX 3060 12 GB roofline ridge points and KV-cache byte formulas separating compute-bound Prefill from memory-bandwidth-bound Decode.
2. **Layer 2 (Iteration-Level Continuous Batching & Chunked Prefill):** Replaces static lockstep batching with `waiting`/`running` queues, fixed-budget chunked prefill, KV watermark admission control, instant EOS slot reclamation, and an OpenAI-compatible **SSE streaming HTTP server** (`/v1/completions`) + **Prometheus `/metrics`**.
3. **Layer 3 (OS-Style Paged KV-Cache `BlockManager` & CoW Prefix Caching):** Manages fixed 16-token physical KV blocks with per-sequence logical-to-physical block tables, chained FNV-1a token-hash Copy-on-Write prefix caching, swap/recompute preemption under VRAM exhaustion, and zero-leak verification on abrupt SSE disconnects.

## Architecture & Module Map

```text
POST /v1/completions (SSE)  ──► [ server.rs ] CancelOnDrop leak guard + Prometheus /metrics
                                       │
                                       ▼
[ scheduler.rs ] ContinuousPagedEngine (waiting / running queues, chunked prefill, watermark)
       ├── [ model.rs ]         Pure-Rust TinyLlama (RMSNorm + RoPE + Grouped-Query PagedAttention + SwiGLU)
       └── [ block_manager.rs ] 16-token physical KV blocks, logical->physical tables, CoW hash prefix cache, preemption

[ roofline.rs ]  RTX 3060 12 GB ridge point (142.2 FLOPs/B) + Qwen2.5-3B / Llama-3.2-3B KV byte sweep
[ loadgen.rs ]   Open-loop Poisson HdrHistogram load generator (Static Batching vs. Continuous+Paged)
```

| File | Responsibility |
| :--- | :--- |
| `src/roofline.rs` | Exact `kv_bytes_per_token = 2 * L * H_kv * D * bytes` and GPU roofline ridge point (`Peak FP16 TFLOPS / HBM GB/s`) across context lengths 512 / 2048 / 4096. |
| `src/block_manager.rs` | Pre-allocated physical KV block pool (`BLOCK_SIZE = 16`), logical-to-physical tables, chained hash CoW prefix cache, CoW clone-on-write, swap/recompute preemption, exact fragmentation %, and `assert_zero_leaks()`. |
| `src/model.rs` | Real pure-Rust Llama-style Transformer (`RMSNorm`, `RoPE`, Grouped-Query `PagedAttention`, `SwiGLU` MLP) with both a naive single-request reference pass and a paged KV block forward pass for mathematically token-exact parity testing. |
| `src/scheduler.rs` | `StaticBatchEngine` (lockstep baseline with head-of-line blocking) vs. `ContinuousPagedEngine` (iteration-level scheduling, chunked prefill, watermark admission, preemption, immediate disconnect/EOS reclamation). |
| `src/server.rs` | Live `axum` OpenAI-compatible SSE streaming server (`POST /v1/completions`) with `CancelOnDrop` inside the stream future so client disconnects immediately free KV blocks, plus `GET /metrics`. |
| `src/loadgen.rs` | Open-loop Poisson arrival generator (`HdrHistogram`) measuring real wall-clock p50/p95/p99 TTFT, TPOT, goodput, KV fragmentation, and prefix cache hit rate without coordinated omission. |

---

## How to Run

### Inside Docker
```bash
# Run all 4 validation gates + open-loop Static vs Continuous+Paged benchmark
docker compose run --rm expl-labs lab09-inference-server verify-gates

# Print RTX 3060 12GB roofline JSON report
docker compose run --rm expl-labs lab09-inference-server roofline

# Start live OpenAI-compatible SSE inference server on port 8080
docker compose run --rm --service-ports expl-labs lab09-inference-server serve --bind 0.0.0.0:8080
```

Test the live server:
```bash
curl -N -X POST http://localhost:8080/v1/completions \
  -H 'content-type: application/json' \
  -d '{"prompt":"Hello systems engineering!","max_tokens":16}'
curl http://localhost:8080/metrics
```

### Locally with Cargo
```bash
cargo test -p lab09-inference-server
cargo run --release -p lab09-inference-server -- verify-gates
```

---

## Empirical Roofline, Gate & Benchmark Report

*Environment: Linux `6.18.65` `x86_64` container (2× Intel Xeon vCPU @ 2.30 GHz, release build).*

### Layer 1 — RTX 3060 12 GB Roofline Verification

| Model (FP16) | KV Bytes / Token | KV @ 4,096 Ctx | RTX 3060 Ridge Point | Batch-1 Decode OI & Regime | 512-Tok Prefill OI & Regime | Batch-1 Decode Ceiling |
| :--- | ---: | ---: | ---: | :--- | :--- | ---: |
| **Qwen2.5-3B** (36L, 2 KV heads, D=128) | `36,864 B` | 144 MiB | `142.2 FLOPs/B` | `1.0` → `MEMORY_BANDWIDTH_BOUND` | `512.0` → `COMPUTE_BOUND` | **58.3 tok/s** |
| **Llama-3.2-3B** (28L, 8 KV heads, D=128) | `114,688 B` | 448 MiB | `142.2 FLOPs/B` | `1.0` → `MEMORY_BANDWIDTH_BOUND` | `512.0` → `COMPUTE_BOUND` | **56.1 tok/s** |

### Correctness Gates

| Gate | Proof | Observed Metrics | Result |
| :--- | :--- | :--- | :---: |
| **Gate 1: Token-Exact Greedy Parity** | 3 mixed-length sequences under `ContinuousPagedEngine` with mid-block chunked prefill (`budget=13`) and CoW prefix cache vs. naive contiguous single-request reference pass. | 100% token-for-token exact match across all 3 sequences; `prefix_hits = 3/5`; `0` leaked blocks. | **PASS** |
| **Gate 2: Zero Block Leaks Under Preemption & Disconnects** | 25 mixed sequences squeezed into a tight 16-block pool with randomized mid-stream cancellations. | `free_blocks = 16/16`, `completed = 19`, `cancelled = 6`, `preemptions = 6`, all refcounts `0`. | **PASS** |
| **Live SSE Server & `/metrics`** | Real HTTP `POST /v1/completions` SSE stream + `GET /metrics` Prometheus check. | Streamed valid OpenAI SSE chunks + `[DONE]`, `completed=1`, `0` leaked blocks. | **PASS** |

### Gate 3 & 4 — Open-Loop Poisson Load Benchmark (24 mixed prompts @ 250 req/s, 160-token shared system prompt, 150 ms TTFT / 30 ms TPOT SLO)

| Serving Mode | TTFT p95 | TPOT p95 | KV Fragmentation | Prefix Cache Hit Rate | Goodput (req/s meeting SLO) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Static Batching** (`bs=8`, contiguous 512-tok KV) | 472.32 ms | — | 78.5% | 0.0% | 0.0 req/s (missed 150 ms TTFT SLO) |
| **Continuous + Chunked Prefill + Paged KV + CoW Prefix** | **93.89 ms** (**5.03× faster**) | **8.29 ms** | **5.3%** | **84.5%** | **128.2 req/s** |

### Real Serving Bug Caught & Fixed During Development
Initial compilation flagged `CancelOnDrop` being constructed outside `async_stream::stream!` (which would have dropped immediately when the handler returned the stream instead of when the client disconnected). Moving the `CancelOnDrop` guard inside the `stream!` body ensures abrupt mid-stream SSE disconnects immediately invoke `cancel_request()` and reclaim physical KV blocks.
