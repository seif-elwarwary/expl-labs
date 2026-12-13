# Phase 0: The Systems Exploration Lab (Pure Rust + Docker)

A complete, self-contained **pure-Rust** implementation of all **9 Phase 0 Exploration Labs** from the *Systems Engineering Field Guide*—covering Storage & File Systems, Networking & Wire Protocols, OS/Kernel & Concurrency, Distributed Consensus, Cloud Control Planes, eBPF Observability, Vectorized Query Engines, SIMD/GPU Compute, and LLM Inference Serving.

Every lab implements its PRD's exact architecture, core invariants, failure modes, and automated correctness gates, and is packaged in a single **Cargo Workspace** runnable both natively and inside **Docker**.

> **Looking for the empirical benchmark numbers, gate pass/fail output, and engineering findings?**
> Read **[`REPORT.md`](REPORT.md)** for the complete execution report captured directly from running all 9 labs inside Docker.

---

## Quick Start (Docker — Recommended)

### 1. Build and run all 9 labs (gates + benchmarks)

```bash
docker compose build
docker compose run --rm expl-labs
```

Or directly with `docker`:

```bash
docker build -t expl-labs:latest .
docker run --rm --privileged --cgroupns=private expl-labs:latest
```

> Why `--privileged --cgroupns=private`?
> **Lab 03 (`minirun`)** exercises real Linux kernel primitives—`unshare(CLONE_NEWPID|CLONE_NEWUTS|CLONE_NEWNS)`, fresh `/proc` mounts, cgroups v2 (`memory.max` OOM kill, `cpu.max` CFS throttling, `cgroup.kill`), and `seccomp` BPF filters verified under `strace`. Running inside a privileged container with a private cgroup namespace lets all 9 labs run safely without modifying your host OS.

### 2. Run any individual lab inside Docker

```bash
docker compose run --rm expl-labs lab01-bitcask verify-gates
docker compose run --rm expl-labs lab02-shadow-proxy verify-gates
docker compose run --rm expl-labs lab03-minirun verify-gates
docker compose run --rm expl-labs lab03-minirun run /app/examples/demo.toml
docker compose run --rm expl-labs lab04-raft verify-gates --seeds 500
docker compose run --rm expl-labs lab05-control-plane verify-gates
docker compose run --rm expl-labs lab06-ebpf-tracer verify-gates
docker compose run --rm expl-labs lab07-vectorized-sql verify-gates --rows 5000000
docker compose run --rm expl-labs lab08-simd-gpu verify-gates
docker compose run --rm expl-labs lab09-inference-server verify-gates
```

### 3. Run interactive services (Shadow Proxy / Inference Server)

```bash
# Start Lab 09 OpenAI-compatible SSE inference server on port 8080
docker compose run --rm --service-ports expl-labs lab09-inference-server serve --bind 0.0.0.0:8080

# Query streaming tokens in another terminal
curl -N -X POST http://localhost:8080/v1/completions \
  -H 'content-type: application/json' \
  -d '{"prompt":"Hello systems engineering!","max_tokens":16}'

# Inspect Prometheus metrics (TTFT/TPOT/KV utilization/fragmentation/prefix hit rate)
curl http://localhost:8080/metrics
```

### 4. Run natively with Cargo

```bash
cargo test --workspace
cargo run --release -p lab01-bitcask -- verify-gates
```

---

## Repository Map

```text
expl-labs/
├── Cargo.toml                         # Root Rust workspace (9 labs + shared ebpf-common)
├── Dockerfile                         # Multi-stage Debian/Rust build + strace + Mesa Vulkan
├── docker-compose.yml                 # One-command privileged + private-cgroup runner
├── scripts/run-all.sh                 # Executes all 9 labs' verification suites in sequence
├── README.md                          # This architectural & conceptual reading guide
├── REPORT.md                          # Empirical gate results, benchmarks & analysis
└── labs/
    ├── lab01-bitcask/                 # PRD 01: Append-only Bitcask KV store
    ├── lab02-shadow-proxy/            # PRD 02: Async L4 TCP Shadow Proxy
    ├── lab03-minirun/                 # PRD 03: Linux Process Supervisor & Container Runner
    ├── lab04-raft/                    # PRD 04: 3-Node Pure State-Machine Raft & Fenced Leases
    ├── lab05-control-plane/           # PRD 05: Mini Control Plane & Stateful Reconciler
    ├── lab06-ebpf-tracer/             # PRD 06: Linux aya eBPF Kernel Tracer & OTLP Pipeline
    │   ├── ebpf-common/               #   #![no_std] #[repr(C)] shared kernel/user event ABI
    │   └── ebpf-probes/               #   #![no_std] pure-Rust aya-ebpf kernel probes
    ├── lab07-vectorized-sql/          # PRD 07: Mini Vectorized SQL Engine (Parquet & CSV)
    ├── lab08-simd-gpu/                # PRD 08: Scalar vs SIMD+Rayon vs wgpu WGSL Compute Kernel
    └── lab09-inference-server/        # PRD 09: Pure-Rust LLM Inference Server (Paged KV + SSE)
```

---

## Deep-Dive Guide to Every Lab

### Lab 01 — Storage & File Systems: Bitcask Append-Only KV Store (`labs/lab01-bitcask`)

**Core Physics:** `fdatasync`/`fsync` durability cost vs. OS page cache, CRC32 framing, torn writes at arbitrary byte offsets, directory entry durability, and offline log compaction.

* **On-Disk Wire Format (`src/format.rs`):** Every record is a self-describing 21-byte fixed header followed by variable key and value bytes:
  ```text
  [ CRC32: 4B ][ Timestamp (ms): 8B ][ KeyLen: 4B ][ ValLen: 4B ][ Flags: 1B ][ Key: K B ][ Val: V B ]
  ```
  * `CRC32` (`crc32fast`) covers bytes `[4..total_len]` so any flipped bit in timestamp, lengths, flags, key, or value is caught deterministically.
  * `Flags`: `0x00` = standard record, `0x01` = tombstone deletion.
* **In-Memory Index (`src/engine.rs`):** `KeyDir` maps `Vec<u8> -> LogPointer { file_id, offset, len }`. On `open(dir, sync_policy)`, the engine scans sequentially from offset `0`, verifying header bounds and CRC32. If a crash left a torn header, torn payload, or corrupted tail record, startup truncates the log back to the last valid offset and `sync_data()`s before accepting new appends.
* **Crash-Consistent Compaction:** `compact()` streams only live keys into `bitcask.log.compact.tmp`, calls `sync_all()`, atomically `rename()`s over `bitcask.log`, and explicitly calls `fsync` on the parent directory descriptor (`sync_dir`) so the directory entry survives sudden power loss (Pillai et al., OSDI 2014).
* **Correctness Gates (`tests/gates.rs` + `verify-gates`):**
  1. `proptest` differential verification against `std::collections::BTreeMap` across randomized `set`, `delete`, `get`, `compact`, and `reopen` traces.
  2. Mid-header truncation, mid-payload truncation, and payload bit-flip recovery.
  3. Compaction space reclamation + directory `fsync` verification.
  4. Honest `HdrHistogram` p50/p95/p99 latency comparison of `SyncPolicy::Always` vs. `SyncPolicy::None`.

---

### Lab 02 — Networking & Wire Protocols: Async L4 TCP Shadow Proxy (`labs/lab02-shadow-proxy`)

**Core Physics:** Full-duplex TCP splitting, `TCP_NODELAY` (preventing 40ms Nagle + Delayed ACK stalls), zero-copy reference-counted byte sharing, stream-safe backpressure shedding, and TCP half-close / RST cleanup.

* **Data Plane Architecture (`src/proxy.rs`, `src/shadow.rs`):**
  ```text
  Client ──► [read into BytesMut → freeze() → Bytes] ──► write_all ──► Primary Upstream
                  │                                                          │
                  │ try_send(chunk.clone())  [O(1) refcount]                 │ tokio::io::copy
                  ▼                                                          ▼
          [per-conn bounded mpsc (cap=32)]                                Client
                  │ (if Full → drop sender permanently; shadow_connections_dropped++)
                  ▼
          [Shadow Worker Task] ──► write_all ──► Shadow Upstream
                  │                                    │
                  └─── tokio::io::copy → sink() ◄──────┘ (prevents TCP send-buffer stall)
  ```
* **Key Invariants:**
  * **Primary Isolation:** Never calls `.send().await` on the shadow channel—only non-blocking `try_send()`.
  * **Stream Integrity:** Dropping a single chunk mid-TCP-stream would corrupt L7 framing on Shadow. Instead, on `TrySendError::Full`, the proxy drops `shadow_tx = None`, cleanly terminating that Shadow connection and bounding memory strictly to `chunk_size * shadow_channel_cap`.
  * **Response Draining:** Every shadow connection runs a background drain task copying shadow's responses into `tokio::io::sink()`, aborted cleanly on teardown so zero tasks or FDs leak.
* **Correctness Gates:** Slow-shadow backpressure (flat RSS, zero primary stall), abrupt TCP RST (`SO_LINGER(0)`) + half-close cleanup (`0` leaked tasks/FDs), and an open-loop `HdrHistogram` forwarding overhead benchmark avoiding coordinated omission.

---

### Lab 03 — OS, Kernel & Concurrency: `minirun` Linux Supervisor (`labs/lab03-minirun`)

**Core Physics:** Linux namespaces (`CLONE_NEWPID | CLONE_NEWUTS | CLONE_NEWNS`), cgroups v2 unified hierarchy, seccomp BPF syscall filtering, PID 1 signal immunity, and zombie reaping.

* **2-Pipe Re-Exec Startup Barrier (`src/namespace.rs`):**
  1. Parent creates `/sys/fs/cgroup/minirun/<name>` and writes `memory.max`, `memory.swap.max = 0`, `cpu.max`, and `pids.max` (`src/cgroup.rs`).
  2. Parent opens `pipe_c2p` and `pipe_p2c` and re-execs `/proc/self/exe --internal-child` (avoiding raw `fork()` deadlocks in multi-threaded Rust).
  3. `--internal-child` calls `unshare(CLONE_NEWUTS | CLONE_NEWNS | CLONE_NEWPID)` and `fork()`s a grandchild—required because `unshare(CLONE_NEWPID)` only places *subsequent children* into the new PID namespace as **PID 1**.
  4. Child sends `grandchild_pid` over `pipe_c2p`. Parent writes `grandchild_pid` into `cgroup.procs` *before* writing `"GO"` to `pipe_p2c`.
  5. Grandchild receives `"GO"`, calls `sethostname`, makes `/` `MS_REC | MS_PRIVATE`, mounts a fresh `/proc`, installs the `seccompiler` BPF deny-list (`reboot`, `mount`, `umount2`, `ptrace`, `kexec_load`, `init_module` → `EPERM` after `PR_SET_NO_NEW_PRIVS`, `src/seccomp.rs`), and calls `execvp`.
* **PID 1 Immunity & `cgroup.kill`:** Linux intentionally drops unhandled `SIGTERM` targeting PID 1 in a PID namespace. `minirun` sends `SIGTERM` for graceful shutdown, then escalates to writing `"1"` to `cgroup.kill` to atomically reap PID 1 and every nested grandchild, leaving `0` zombies and `0` leftover cgroup directories.
* **Watchdog (`src/watchdog.rs`):** Fixed-tick poller reading `/proc/<pid>/stat` (RSS), `/proc/<pid>/fd`, `/proc/<pid>/net/tcp`, `memory.events` (`oom_kill`), and `cpu.stat` (`nr_throttled`, `throttled_usec`), plus a bounded `VecDeque` log ring buffer draining pipe or PTY (`openpty`) output.

---

### Lab 04 — Distributed Systems & Coordination: 3-Node Raft & Fenced Leases (`labs/lab04-raft`)

**Core Physics:** Quorums, split-brain prevention, term monotonicity, Figure 8 commit safety, fast log conflict backtracking, deterministic simulation, and Kleppmann's monotonic fencing tokens.

* **Pure State Machine (`src/raft.rs`):** `RaftNode::step(&mut self, event: Event) -> Vec<Action>` has zero network sockets, zero threads, and zero wall clocks. Every election timeout, heartbeat, `RequestVote`, and `AppendEntries` transition is driven deterministically by logical ticks.
* **Subtle Bug Caught by Our Simulator (Real Systems Signal!):** During initial testing on Seed 1 of the 500-seed chaos matrix, our deterministic simulator immediately caught a classic Raft liveness bug: resetting a follower's election timeout inside `become_follower` when rejecting a higher-term `RequestVote` from a stale partitioned candidate caused post-heal livelock! Fixing `become_follower` so election timeouts reset *only* on valid `AppendEntries` or *granted* votes resolved all 500/500 seeds immediately.
* **Fenced Lease State Machine (`src/lease.rs`):** Implements `AcquireLease(key, ttl) -> (granted, fencing_token)` on top of the replicated Raft log, asserting mutual exclusion and strictly monotonic fencing tokens.
* **Deterministic Chaos Simulator (`src/sim.rs`):** Injects packet drops, duplicates, variable delays, message reordering, symmetric & asymmetric partitions, and node crashes/restarts while asserting **Election Safety**, **Log Matching**, and **State Machine Safety** on *every single tick* across 500 seeded runs plus an explicit stale-leader fencing partition test.

---

### Lab 05 — Cloud & Orchestration: Mini Control Plane & Stateful Reconciler (`labs/lab05-control-plane`)

**Core Physics:** Level-triggered `observe → diff → act` reconciliation, crash-safe atomic manifests, fenced controller lease epochs, zero-downtime surge/drain rolling upgrades, automatic canary rollback, and flapping backoff.

* **5-Module Control Plane:**
  * `state.rs`: Atomically persists `ClusterState` (spec, generation, `fencing_epoch`, live instance PIDs/ports) via `write temp → sync_all → rename → dir fsync`.
  * `driver.rs`: Pluggable `WorkloadDriver` spawning real detached HTTP worker processes (`setsid()`) so workers survive a controller `SIGKILL` and can be adopted cleanly on controller restart.
  * `health.rs`: Lightweight raw HTTP/1.1 `/health/ready` prober + bounded exponential `BackoffTracker`.
  * `rollout.rs`: Pure planner enforcing `max_surge` and `max_unavailable`—surges new version, gates on readiness, drains old version, and automatically rolls back to `previous_stable_version` when a bad canary crosses `failure_threshold`.
  * `reconciler.rs`: Strictly idempotent loop (re-running on a converged cluster returns `ReconcileAction::NoOp`).
* **Correctness Gates:** (1) Real `SIGKILL` of an external controller subprocess mid-rollout (v1 → v2) followed by seamless orphan-free convergence; (2) deploying a broken `v3-bad` under live HTTP traffic with `0` dropped requests and automatic rollback to `v2`; (3) killing managed workers under load + crash-loop flapping protection via exponential backoff.

---

### Lab 06 — Observability, Profiling & eBPF: Linux `aya` eBPF Kernel Tracer (`labs/lab06-ebpf-tracer`)

**Core Physics:** Kernel-to-userspace lock-free ring buffers, BPF `HashMap` in-flight timestamp correlation, bounded userspace ingestion shedding, OTLP/HTTP export with local JSONL durability fallback, and clean probe detachment.

* **Split Kernel / Userspace Architecture:**
  * `ebpf-common/src/lib.rs` (`#![no_std]`): Shared `#[repr(C)] KernelEvent` binary ABI for TCP retransmits, TCP connect/close latency, and block I/O latency.
  * `ebpf-probes/src/main.rs` (`#![no_std]`, `aya-ebpf`): Pure-Rust kernel probes for `tracepoint/tcp/tcp_retransmit_skb`, `kprobe`/`kretprobe/tcp_v4_connect`, `kprobe/tcp_close`, and `tracepoint/block/block_rq_issue` + `block_rq_complete`, backed by BPF `HashMap` timestamp correlation maps, a 256 KiB BPF `RingBuf`, and a `PerCpuArray` kernel drop counter.
  * `src/loader.rs`: Real `aya::Ebpf` loader that attaches compiled BPF ELF bytecode automatically on full Linux hosts with `CAP_BPF` + tracefs/BTF, and gracefully falls back to `/proc/net/snmp` + `/proc/diskstats` collection inside restricted/minimal container kernels without `tracefs` so the entire userspace pipeline and all 3 gates run everywhere.
  * `src/pipeline.rs` & `src/otlp.rs`: Bounded lock-free `crossbeam-channel` with non-blocking `try_send` drop accounting, `HdrHistogram` p50/p99 latency batching, and OpenObserve-compatible OTLP/HTTP JSON export with automatic local JSONL spooling.

---

### Lab 07 — Compilers, Runtimes & Query Engines: Mini Vectorized SQL Engine (`labs/lab07-vectorized-sql`)

**Core Physics:** SQL AST lowering, Rule-Based Optimization (Constant Folding, Projection Pushdown, Predicate Pushdown), Parquet row-group min/max metadata pruning, and 4,096-row vectorized Arrow columnar execution.

* **Query Pipeline:**
  ```text
  SQL String ─► parser.rs (AST + line/col errors) ─► plan.rs (LogicalPlan + EXPLAIN)
       ─► optimizer.rs (Constant Folding, Predicate Pushdown, Projection Pushdown)
       ─► executor.rs (4,096-row Arrow RecordBatches + Parquet row-group pruning + HashAggregate/Sort/Limit)
  ```
* **Correctness & Optimization Gates:**
  1. **Differential Parity (`tests/gates.rs`):** 32 canonical queries (filters, arithmetic, `IS NULL`/`IS NOT NULL`, `GROUP BY`, `COUNT`/`SUM`/`MIN`/`MAX`/`AVG`, `ORDER BY`, `LIMIT`, empty aggregates, CSV & Parquet) verified identically against bundled SQLite (`rusqlite`).
  2. **5M-Row Parquet Pushdown Proof:** Benchmarks a selective query over a 5,000,000-row, 8-column, 50-row-group Parquet file with RBO rules **OFF** vs. **ON**, measuring exact row groups pruned, columns read, compressed bytes read, and wall-clock speedup.
  3. **Robustness:** Malformed SQL, unknown columns, and type mismatches return structured errors with line/column diagnostics and zero panics.

---

### Lab 08 — Hardware & GPU Compute: Scalar vs. SIMD+Rayon vs. WebGPU WGSL (`labs/lab08-simd-gpu`)

**Core Physics:** AoS cache-line waste vs. SoA spatial locality, branch misprediction elimination via SIMD bitmasks, L2-cache-aligned multi-threaded chunking, workgroup shared-memory tree reduction, and honest Host↔Device transfer accounting.

* **Workload:** `SELECT SUM(z), COUNT(*) WHERE x > threshold AND y < cap` evaluated across 1M, 10M, and 25M `i32` rows:
  * **Tier 1 (`src/scalar.rs`):** Naive branching scalar loop over 32-byte padded AoS structs (only 2 tuples per 64-byte cache line).
  * **Tier 2 (`src/simd_cpu.rs`):** Structure-of-Arrays + explicit 8-wide `wide::i32x8` SIMD + branchless bitwise masks (`cmp_gt & cmp_lt`) + `rayon` L2-aligned 32,768-element chunks.
  * **Tier 3 (`src/gpu.rs` + `src/shader.wgsl`):** Portable `wgpu` WGSL compute shader with `var<workgroup>` 256-thread shared-memory tree reduction and exact 64-bit two's-complement carry arithmetic (`add64`) so GPU sums match CPU `i64` **bit-for-bit** even with negative values and non-power-of-two lengths!
* **Honest Transfer Accounting:** Separately times Host-to-Device upload, isolated Kernel execution, Device-to-Host readback, and Total End-to-End GB/s. Inside headless Docker containers without a physical GPU, Mesa's `llvmpipe` software Vulkan driver executes the real WGSL shader end-to-end; on an RTX 3060 or Apple Silicon host, the exact same binary uses hardware Vulkan/Metal automatically.

---

### Lab 09 — AI Inference & Serving Systems: Pure-Rust Mini LLM Inference Server (`labs/lab09-inference-server`)

**Core Physics:** GPU roofline (compute-bound prefill vs. memory-bandwidth-bound decode), KV-cache memory equations, iteration-level continuous batching, chunked prefill, OS-style Paged KV-Cache virtual VRAM (`BlockManager`), hash-based Copy-on-Write prefix caching, preemption, and open-loop Poisson TTFT/TPOT benchmarking.

* **Architecture (100% Pure Rust):**
  * `roofline.rs`: Verifies `KV_bytes_per_token = 2 * L * H_kv * D * bytes` and RTX 3060 12GB ridge point (`51.2 TFLOPS / 360 GB/s = 142.2 FLOPs/B`) for Qwen2.5-3B and Llama-3.2-3B across contexts `512 / 2048 / 4096`.
  * `block_manager.rs`: Pre-allocated pool of 16-token physical KV blocks, logical-to-physical block tables, chained FNV-1a token-hash CoW prefix cache, swap/recompute preemption, exact fragmentation tracking, and `assert_zero_leaks()` invariant verification.
  * `model.rs`: Real pure-Rust Llama-style Transformer (**RMSNorm + RoPE + Grouped-Query PagedAttention + SwiGLU MLP**) with both a naive single-request reference path and a paged KV block path, enabling **token-exact greedy parity** verification.
  * `scheduler.rs`: Compares `StaticBatchEngine` (lockstep batching with head-of-line blocking) against `ContinuousPagedEngine` (iteration-level admission/eviction, fixed-budget chunked prefill, watermark admission control, and instant block reclamation on EOS or client cancel).
  * `server.rs` & `loadgen.rs`: Live `axum` OpenAI-compatible `POST /v1/completions` SSE streaming server (with `CancelOnDrop` leak protection on abrupt client disconnects), `GET /metrics` Prometheus endpoint, and an open-loop Poisson arrival `HdrHistogram` load generator.

---

## Further Reading

* Full empirical test results, benchmarks, hardware caveats, and Decision Gate analysis: **[`REPORT.md`](REPORT.md)**.