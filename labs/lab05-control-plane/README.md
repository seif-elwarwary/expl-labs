# Lab 05 — Mini Control Plane & Stateful Reconciler

> **Domain:** Cloud & Orchestration (PRD 05) | **Crate:** `lab05-control-plane` | **Language:** Rust

## Overview

A standalone, declarative **level-triggered control plane** and **stateful service reconciler** built in Rust. Like Kubernetes/Borg/Nomad controllers, it continuously runs an idempotent `observe → diff → act` loop against live OS worker processes, persisting cluster state atomically with fenced controller lease epochs, performing zero-downtime surge/drain rolling upgrades, automatically rolling back unhealthy canaries, and throttling flapping crash-loops via bounded exponential backoff.

## Architecture & Module Map

```text
Declarative ServiceSpec (replicas, version, max_surge, max_unavailable, health_path)
       │
       ▼
[ src/reconciler.rs ]  Level-Triggered Idempotent Observe → Diff → Act Loop
       ├── src/state.rs    Atomic manifest (write temp → fsync → rename → dir fsync) + fencing_epoch
       ├── src/health.rs   Lightweight HTTP/1.1 /health/ready prober + exponential BackoffTracker
       ├── src/rollout.rs  Pure surge/drain planner + bad-canary Auto-Rollback
       └── src/driver.rs   Pluggable WorkloadDriver (setsid detached OS workers + SIGTERM→SIGKILL)
```

| File | Responsibility |
| :--- | :--- |
| `src/state.rs` | `ServiceSpec`, `ClusterState`, `InstanceRecord`, `RolloutStatus`, and crash-safe `StateStore` with atomic rename + directory `fsync` and monotonic `fencing_epoch` acquisition. |
| `src/driver.rs` | `WorkloadDriver` trait + `LocalProcessDriver` spawning detached (`setsid()`) HTTP worker subprocesses so workers survive a controller `SIGKILL` and can be adopted without orphans. |
| `src/health.rs` | Raw Tokio HTTP/1.1 health prober (`probe_http_health`) and bounded exponential `BackoffTracker`. |
| `src/rollout.rs` | Pure deterministic `plan_next_step()` respecting `max_surge`, `max_unavailable`, readiness gates, and automatic rollback to `previous_stable_version`. |
| `src/reconciler.rs` | Level-triggered `Reconciler::reconcile_once()` loop; strictly idempotent (`ReconcileAction::NoOp` on converged state). |
| `src/main.rs` | CLI hosting `worker` mode (`healthy`, `v3-bad` HTTP 503, `v-crash` exit 1), `controller-step` subprocess mode, and the live 3-gate harness (`verify-gates`). |
| `tests/gates.rs` | Unit tests for atomic manifest persistence, fencing epochs, rollback planner, and exponential backoff. |

---

## How to Run

### Inside Docker
```bash
docker compose run --rm expl-labs lab05-control-plane verify-gates
```

### Locally with Cargo
```bash
cargo test -p lab05-control-plane
cargo run --release -p lab05-control-plane -- verify-gates
```

---

## Empirical Gate Verification Report

*Environment: Linux `6.18.65` `x86_64` container (2× Intel Xeon vCPU @ 2.30 GHz, release build).*

| Gate | Failure Injected | Observed Result | Status |
| :--- | :--- | :--- | :---: |
| **Gate 1: Mid-Rollout Controller `SIGKILL`** | Launched external controller process rolling 3 replicas `v1 → v2`, sent `SIGKILL` 90 ms mid-rollout, then booted a recovery controller from disk manifest. | Fencing epoch `2 → 4`; adopted surviving workers cleanly; converged to `3× v2`; subsequent tick returned `NoOp` (`idempotent=true`, `orphans=0`). | **PASS** |
| **Gate 2: Bad-Version Canary & Auto-Rollback** | Rolled `v2 → v3-bad` (HTTP 503 on `/health/ready`) while continuously sending live HTTP traffic. | Halted within `max_unavailable`, kept ≥2 healthy `v2` workers serving (`live_requests_ok=5`, **`dropped=0`**), purged broken canary, and automatically rolled spec back to `v2`. | **PASS** |
| **Gate 3: Instance Kill & Flapping Backoff** | (a) `SIGKILL`ed a live `v2` worker under load; (b) deployed a crash-looping `v-crash` binary for 650 ms. | (a) Traffic uninterrupted (`live_ok=6`), dead worker replaced (`killed_replaced=true`); (b) flapping throttled to `3` restarts with `15` exponential `BackoffWait` ticks (no fork-bomb). | **PASS** |
