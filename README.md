# Phase 0: The Systems Exploration Lab

A single pure-Rust Cargo workspace and Docker environment implementing all **9 exploration labs** from **Phase 0** of the *Systems Engineering Field Guide*.

## The Idea Behind Phase 0

Before locking into a single multi-year systems specialization (storage engines, networking, kernel/eBPF, distributed consensus, query engines, or AI inference), Phase 0 is designed to give you **real, hands-on signal** across every core domain of systems engineering.

Every lab in this repository is built around the same engineering philosophy:
* **Strip away high-level abstractions** so you directly feel the domain's physical constraints—`fdatasync` latency, TCP backpressure, Linux namespaces & cgroups v2, Raft split-brain livelocks, level-triggered reconciliation crashes, kernel ring buffers, Parquet row-group pruning, CPU cache lines, and GPU memory-bandwidth rooflines.
* **Prove every claim with automated failure gates**—property/differential tests (`proptest`, SQLite parity), crash/OOM/`SIGKILL` recovery, deterministic chaos simulation, and honest `HdrHistogram` open-loop benchmarks avoiding coordinated omission.
* **100% Pure Rust & Runnable in Docker**—all 9 labs share one workspace (`Cargo.toml`) and compile into a single multi-stage Docker image (`Dockerfile` + `docker-compose.yml`) so you can inspect, modify, and run any lab reproducibly on any machine.

---

## Lab Index

Each lab directory contains its own **`README.md`** with a complete architectural deep-dive, module map, run instructions, and empirical gate/benchmark report.

| # | Domain | Project | Crate | Guide & Benchmark Report |
| :-: | :--- | :--- | :--- | :--- |
| **01** | Storage & File Systems | Append-only Bitcask KV store with CRC32 framing, torn-write recovery, dir `fsync`, and compaction | `lab01-bitcask` | [labs/lab01-bitcask/README.md](labs/lab01-bitcask/README.md) |
| **02** | Networking & Wire Protocols | Async L4 TCP shadow proxy with zero-copy `Bytes`, stream-safe `try_send` shedding, and `HdrHistogram` overhead profiling | `lab02-shadow-proxy` | [labs/lab02-shadow-proxy/README.md](labs/lab02-shadow-proxy/README.md) |
| **03** | OS, Kernel & Concurrency | `minirun` Linux process supervisor & container runner (2-pipe re-exec, namespaces, cgroups v2, seccomp BPF, `/proc` watchdog) | `lab03-minirun` | [labs/lab03-minirun/README.md](labs/lab03-minirun/README.md) |
| **04** | Distributed Systems & Coordination | 3-node pure state-machine Raft consensus + fenced leases under 500-seed deterministic chaos simulation | `lab04-raft` | [labs/lab04-raft/README.md](labs/lab04-raft/README.md) |
| **05** | Cloud & Orchestration | Mini control plane & level-triggered stateful reconciler with atomic manifests, fenced leases, rolling upgrades, and auto-rollback | `lab05-control-plane` | [labs/lab05-control-plane/README.md](labs/lab05-control-plane/README.md) |
| **06** | Observability, Profiling & eBPF | Pure-Rust `aya` eBPF kernel tracer (`tcp_retransmit_skb`, `tcp_v4_connect`/`close`, block I/O) + bounded OTLP/JSONL pipeline | `lab06-ebpf-tracer` | [labs/lab06-ebpf-tracer/README.md](labs/lab06-ebpf-tracer/README.md) |
| **07** | Compilers, Runtimes & Query Engines | Mini vectorized SQL engine (AST, RBO constant folding + projection/predicate pushdown, 4,096-row Arrow over Parquet/CSV) | `lab07-vectorized-sql` | [labs/lab07-vectorized-sql/README.md](labs/lab07-vectorized-sql/README.md) |
| **08** | Hardware & GPU Compute | 3-tier columnar filter+sum kernel comparing Scalar AoS vs. branchless `wide` SIMD + Rayon vs. portable `wgpu` WGSL shader | `lab08-simd-gpu` | [labs/lab08-simd-gpu/README.md](labs/lab08-simd-gpu/README.md) |
| **09** | AI Inference & Serving Systems | Pure-Rust mini LLM inference server (RTX 3060 roofline, iteration-level continuous batching, chunked prefill, 16-tok Paged KV + CoW prefix cache, OpenAI SSE) | `lab09-inference-server` | [labs/lab09-inference-server/README.md](labs/lab09-inference-server/README.md) |

---

## Quick Start

### Run all 9 labs inside Docker
```bash
docker compose build
docker compose run --rm expl-labs
```

Or with plain `docker`:
```bash
docker build -t expl-labs:latest .
docker run --rm --privileged --cgroupns=private expl-labs:latest
```

> `--privileged --cgroupns=private` is used so **Lab 03 (`minirun`)** can exercise real Linux namespaces, cgroups v2 limits (`memory.max`, `cpu.max`, `cgroup.kill`), and `seccomp` + `strace` safely inside the container without touching your host OS.

### Run an individual lab inside Docker
```bash
docker compose run --rm expl-labs <binary> verify-gates
# Example:
docker compose run --rm expl-labs lab07-vectorized-sql verify-gates --rows 5000000
```

### Run natively with Cargo
```bash
cargo test --workspace
cargo run --release -p lab04-raft -- verify-gates --seeds 500
```

---

## Repository Structure

```text
expl-labs/
├── Cargo.toml              # Shared Rust workspace for all 9 labs
├── Dockerfile              # Multi-stage build (Rust release + strace, iproute2, Mesa Vulkan)
├── docker-compose.yml      # Privileged + private cgroup runner
├── scripts/run-all.sh      # Executes all 9 labs' gate & benchmark suites
├── README.md               # Overview and index (this file)
└── labs/
    ├── lab01-bitcask/            (includes README.md + benchmarks)
    ├── lab02-shadow-proxy/       (includes README.md + benchmarks)
    ├── lab03-minirun/            (includes README.md + kernel gate report)
    ├── lab04-raft/               (includes README.md + 500-seed chaos report)
    ├── lab05-control-plane/      (includes README.md + SIGKILL/rollback report)
    ├── lab06-ebpf-tracer/        (includes README.md + overhead/flood report)
    ├── lab07-vectorized-sql/     (includes README.md + 5M-row pushdown report)
    ├── lab08-simd-gpu/           (includes README.md + GB/s sweep report)
    └── lab09-inference-server/   (includes README.md + roofline & TTFT/TPOT report)
```