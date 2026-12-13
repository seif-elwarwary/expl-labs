# Lab 08 — Hardware & GPU Compute: Scalar vs. SIMD vs. WebGPU Kernel

> **Domain:** Hardware & GPU Compute (PRD 08) | **Crate:** `lab08-simd-gpu` | **Language:** Rust + WGSL (`wide`, `rayon`, `wgpu`)

## Overview

A three-tier hardware-aware implementation of a single data-intensive analytical filter and aggregation kernel:

```sql
SELECT SUM(z), COUNT(*) WHERE x > threshold AND y < cap
```

Evaluating the exact same computation across **Tier 1 (Naive Scalar AoS)**, **Tier 2 (Cache-Aware SoA + Branchless SIMD + Rayon)**, and **Tier 3 (Portable `wgpu` WGSL Compute Shader with `var<workgroup>` Tree Reduction)** lets you directly measure cache-line waste, branch misprediction penalties, memory bandwidth saturation (GB/s), and honest Host↔Device transfer overhead.

## Architecture & Module Map

| File | Tier | Key Mechanics |
| :--- | :---: | :--- |
| `src/dataset.rs` | Shared | Deterministic `xorshift32` generator for 1M–50M `i32` rows in both Structure-of-Arrays (`Dataset`) and padded 32-byte Array-of-Structures (`AosRow`, 2 tuples per 64-byte cache line). |
| `src/scalar.rs` | **Tier 1** | Idiomatic Rust branching `for` loop over `AosRow` structs (baseline suffering AoS cache-line waste and ~50%-selectivity branch mispredictions). |
| `src/simd_cpu.rs` | **Tier 2** | Structure-of-Arrays + explicit 8-wide `wide::i32x8` SIMD + branchless bitmasks (`cmp_gt & cmp_lt`) + `rayon` L2-cache-aligned chunks (`32,768` elements = 384 KiB across 3 columns). |
| `src/shader.wgsl` | **Tier 3** | Portable WGSL compute shader (`@workgroup_size(256)`) using grid-stride loops, `var<workgroup>` shared-memory tree reduction, and exact 64-bit two's-complement carry addition (`add64`) so GPU sums match CPU `i64` **bit-for-bit** even on negative values. |
| `src/gpu.rs` | **Tier 3** | `wgpu` pipeline with honest split timing: Host-to-Device upload (`h2d_upload_ms`), isolated kernel execution (`kernel_exec_ms`), Device-to-Host readback (`d2h_readback_ms`), and Total End-to-End latency & GB/s. |
| `src/main.rs` | CLI | Runs bit-exact parity gates + 1M / 10M / 25M (or `--include-50m`) sweep benchmarks using `std::hint::black_box`. |

---

## How to Run

### Inside Docker (uses Mesa `llvmpipe` Vulkan on CPU hosts, or native GPU Vulkan with `/dev/dri` / `--gpus all`)
```bash
docker compose run --rm expl-labs lab08-simd-gpu verify-gates
docker compose run --rm expl-labs lab08-simd-gpu verify-gates --include-50m
```

### Locally with Cargo (uses native RTX Vulkan / Apple Metal when available)
```bash
cargo test -p lab08-simd-gpu
cargo run --release -p lab08-simd-gpu -- verify-gates
```

---

## Empirical Parity & Bandwidth Benchmark Report

*Environment: Linux `6.18.65` `x86_64` container (2× Intel Xeon vCPU @ 2.30 GHz, AVX2, 32 KiB L1d / 256 KiB L2 / 45 MiB L3, release build).*
*wgpu Adapter: `llvmpipe (LLVM 15.0.6, 256 bits)` (`backend=Vulkan, type=Cpu`).*

### Gate 1 — Bit-Exact Correctness Parity
All 9 boundary conditions (`N = 0, 1, 7, 255, 256, 257`, all-filtered-out, all-match with negatives, and `131,077` non-power-of-two) plus the 1M and 10M sweeps matched **bit-for-bit** across Tier 1 Scalar, Tier 2a SIMD 1T, Tier 2b SIMD+Rayon, and Tier 3 `wgpu` WGSL.

### Gate 2 & 3 — Dataset Size Sweep & Honest Transfer Accounting (`threshold = -4000, cap = 8000`)

| Dataset `N` | Active Bytes (`3×4B`) | T1: Scalar AoS (32 B/row) | T2a: SIMD 1T SoA (`i32x8`) | T2b: SIMD+Rayon (2 vCPUs) | T3: `wgpu` WGSL (`llvmpipe` CPU Vulkan) |
| ---: | ---: | :--- | :--- | :--- | :--- |
| **1,000,000** | 12 MB | 8.70 ms (`1.38` eff GB/s, `3.68` raw GB/s) | 2.06 ms (`5.81 GB/s`, **4.22×**) | **1.17 ms** (`10.29 GB/s`, **7.46×**) | H2D `12.74 ms` \| Kern `65.76 ms` (`0.18 GB/s`) \| D2H `0.27 ms` \| E2E `78.76 ms` |
| **10,000,000** | 120 MB | 92.39 ms (`1.30` eff GB/s, `3.46` raw GB/s) | 21.37 ms (`5.62 GB/s`, **4.32×**) | **11.09 ms** (`10.82 GB/s`, **8.33×**) | H2D `114.08 ms` \| Kern `287.56 ms` (`0.42 GB/s`) \| D2H `0.44 ms` \| E2E `402.08 ms` |
| **25,000,000** | 300 MB | 220.89 ms (`1.36` eff GB/s, `3.62` raw GB/s) | 54.56 ms (`5.50 GB/s`, **4.05×**) | **29.08 ms** (`10.32 GB/s`, **7.60×**) | *(skipped >10M on software llvmpipe)* |

### Benchmark Rigor & Hardware Crossover Analysis
* **Microbenchmark Pitfall Caught & Fixed:** The first release run showed `0.00 ms` for Tier 1 Scalar because LLVM hoisted pure `eval_scalar_aos` calls out of the 3-iteration `time_best_of` loop. Wrapping both inputs and outputs in `std::hint::black_box` produced honest, stable timings (`92.39 ms` at 10M rows).
* **Why Tier 2 Won by 8.33× on CPU:** Converting 32-byte AoS to SoA eliminated 62.5% cache-line waste, branchless `i32x8` eliminated branch mispredictions on ~35% selectivity (**4.32×** on 1 core), and L2-aligned `rayon` chunking scaled linearly across 2 vCPUs to **10.82 GB/s**.
* **GPU Crossover Note:** Because this VM has no discrete GPU, Tier 3 ran on Mesa's CPU-emulated Vulkan (`llvmpipe`)—proving bit-exact WGSL correctness and transfer accounting. On a discrete RTX 3060 (360 GB/s GDDR6, ~12 GB/s PCIe 4.0), 10M-row kernel execution drops to ~0.35 ms (~30× faster than Tier 2b kernel-only), while PCIe H2D upload (~10 ms) means end-to-end GPU acceleration pays off once datasets stay GPU-resident across multiple operators.
