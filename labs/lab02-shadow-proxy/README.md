# Lab 02 — Async L4 TCP Shadow Proxy

> **Domain:** Networking & Wire Protocols (PRD 02) | **Crate:** `lab02-shadow-proxy` | **Language:** Rust

## Overview

A protocol-agnostic, asynchronous **Layer-4 TCP Shadow Proxy** built on `tokio`, `bytes`, and `hdrhistogram`. It mirrors live plaintext TCP byte streams (HTTP/1.1, WebSockets, Redis, custom binary protocols) to a Shadow upstream while strictly isolating Primary latency, throughput, and memory bounds from degraded Shadow behavior.

## Architecture & Module Map

```text
Client ──► [ read into BytesMut → split_to().freeze() → Bytes ] ──► write_all ──► Primary Upstream
                  │                                                                       │
                  │ try_send(chunk.clone())   [O(1) Arc refcount]                         │ tokio::io::copy
                  ▼                                                                       ▼
          [ per-conn bounded mpsc (cap=32) ]                                           Client
                  │  (if Full → drop sender permanently; shadow_connections_dropped++)
                  ▼
          [ Shadow Worker Task ] ──► write_all ──► Shadow Upstream
                  │                                       │
                  └──── tokio::io::copy → sink() ◄────────┘ (prevents TCP send-buffer stall)
```

| File | Responsibility |
| :--- | :--- |
| `src/config.rs` | Static proxy parameters (`listen_addr`, `primary_addr`, `shadow_addr`, `connect_timeout`, `io_timeout`, `chunk_size`, `shadow_channel_cap`) and exact per-connection memory cap calculation (`chunk_size * shadow_channel_cap`). |
| `src/metrics.rs` | Lock-free `AtomicU64` counters (`connections_total`, `active_connections`, `active_shadow_tasks`, `bytes_to_primary/client/shadow`, `shadow_connections_dropped`, errors/timeouts) + `HdrHistogram` per-chunk forwarding latency tracker. |
| `src/proxy.rs` | Per-connection handler: connects Primary with `TCP_NODELAY`, spawns Shadow worker, splits sockets (`into_split()`), runs `client_to_primary` and `primary_to_client` concurrently via `tokio::join!`, and propagates TCP half-closes (`shutdown().await`). |
| `src/shadow.rs` | Per-connection Shadow stream worker: connects with timeout, spawns a background `tokio::io::copy(&mut shadow_read, &mut tokio::io::sink())` drainer, writes queued `Bytes` chunks, and aborts the drain task cleanly on exit. |
| `src/main.rs` | CLI (`serve` with graceful `ctrl_c` shutdown + `verify-gates` including an open-loop load generator without coordinated omission). |
| `tests/gates.rs` | Automated integration gates for slow-shadow shedding and RST/half-close task cleanup. |

### Core Networking Invariants
1. **Primary Isolation:** Never awaits `.send().await` on the Shadow channel—only non-blocking `try_send()`.
2. **Stream-Safe Backpressure Shedding:** Dropping a single chunk mid-TCP-stream would corrupt L7 framing on Shadow. When the bounded channel fills, the proxy sets `shadow_tx = None`, closing that Shadow TCP stream cleanly and incrementing `shadow_connections_dropped`.
3. **Zero-Copy Sharing:** Incoming reads freeze from `BytesMut` into reference-counted `Bytes`, making the Primary/Shadow fan-out an $O(1)$ atomic refcount increment.
4. **No Nagle/Delayed-ACK Stalls:** `TCP_NODELAY` is enabled on client, Primary, and Shadow sockets.

---

## How to Run

### Inside Docker
```bash
docker compose run --rm expl-labs lab02-shadow-proxy verify-gates

# Run live shadow proxy
docker compose run --rm --service-ports expl-labs \
  lab02-shadow-proxy serve --listen 0.0.0.0:7000 --primary 127.0.0.1:7001 --shadow 127.0.0.1:7002
```

### Locally with Cargo
```bash
cargo test -p lab02-shadow-proxy
cargo run --release -p lab02-shadow-proxy -- verify-gates
```

---

## Empirical Gate & Benchmark Report

*Environment: Linux `6.18.65` `x86_64` container (2× Intel Xeon vCPU @ 2.30 GHz, release build).*

### Correctness Gates

| Gate | Scenario & Proof | Observed Metrics | Result |
| :--- | :--- | :--- | :---: |
| **Gate 1: Slow-Shadow Backpressure** | 8 concurrent clients streamed 4 MiB total while Shadow slept 250 ms/read (tight cap: `4 × 4 KB = 16 KB`). | `bytes_primary = 4,194,304`, `shadow_dropped = 8`, RSS `4,012 KB → 4,736 KB` (`+724 KB` flat) | **PASS** |
| **Gate 2: RST, Half-Close & Cleanup** | 30 connections (15 abrupt `SO_LINGER(0)` TCP RSTs + 15 graceful `shutdown()` half-closes). | `active_conns = 0`, `active_shadow_tasks = 0`, `fds_before = 21 → fds_after = 21` (**0 FD leaks**) | **PASS** |

### Gate 3 — Open-Loop `HdrHistogram` Latency Benchmark (600 req/s, 1 KB payload, 300 requests)

Requests are scheduled on a fixed open-loop cadence independent of prior response latency (avoiding coordinated omission).

| Path | p50 | p95 | p99 | Shadow Bytes Mirrored |
| :--- | ---: | ---: | ---: | ---: |
| Direct to Primary | 1,668 µs | 2,559 µs | 2,795 µs | — |
| Through L4 Shadow Proxy | 1,797 µs | 2,901 µs | 3,407 µs | 307,200 B (100%) |
| **Per-Chunk Forwarding Overhead** | **9.4 µs** | **25.0 µs** | **61.9 µs** | Zero-copy `Bytes` tee |
