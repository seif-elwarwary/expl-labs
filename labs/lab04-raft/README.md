# Lab 04 — 3-Node Raft Log & Fenced Lease Service

> **Domain:** Distributed Systems & Coordination (PRD 04) | **Crate:** `lab04-raft` | **Language:** Rust

## Overview

A pure, I/O-free **3-node Raft consensus state machine** layered with a **fenced distributed lease service** (`AcquireLease(key, ttl) -> (granted, fencing_token)`), driven inside a single-threaded **deterministic PRNG network simulator**. Decoupling consensus logic from threads, sockets, and wall clocks lets us replay 500+ chaos scenarios (partitions, packet loss, reordering, duplication, node crashes) in ~130 ms while asserting Raft safety invariants on *every single tick*.

## Architecture & Module Map

```text
                    ┌─────────────────────────────────────────┐
                    │       Deterministic Simulator (sim.rs)   │
                    │  • Seeded PRNG (drop/dup/delay/reorder)  │
                    │  • Symmetric & asymmetric partitions     │
                    │  • Node crash & persistent restart       │
                    │  • Every-tick safety invariant checker   │
                    └───────────────┬─────────────────────────┘
                                    │ Event::{Tick, Message, ClientPropose}
                                    ▼
                    ┌─────────────────────────────────────────┐
                    │   Pure Raft State Machine (raft.rs)      │
                    │   step(&mut self, Event) -> Vec<Action>  │
                    │   • RequestVote + term monotonicity      │
                    │   • AppendEntries + conflict backtrack   │
                    │   • Figure 8 current-term commit safety  │
                    └───────────────┬─────────────────────────┘
                                    │ Action::Apply(LogEntry)
                                    ▼
                    ┌─────────────────────────────────────────┐
                    │   Fenced Lease State Machine (lease.rs)  │
                    │   AcquireLease(key, ttl) -> (ok, token)  │
                    │   • Mutual exclusion per key             │
                    │   • Strictly monotonic fencing_token     │
                    └─────────────────────────────────────────┘
```

| File | Responsibility |
| :--- | :--- |
| `src/raft.rs` | Pure `RaftNode` state machine (`Role::{Follower, Candidate, Leader}`), randomized election timeout ticks, `RequestVote`, `AppendEntries`, fast conflict term/index backtracking, no-op entry on leadership start, and Raft Figure 8 commit rule. |
| `src/lease.rs` | Replicated `LeaseStateMachine` guaranteeing single-holder mutual exclusion per key and strictly increasing `fencing_token` values (Kleppmann's fencing pattern). |
| `src/sim.rs` | Single-threaded seeded `StdRng` network & fault simulator injecting drops (12%), duplicates (8%), random 1–5 tick delays, Fisher-Yates reordering, symmetric/asymmetric partitions, and node crash/restarts. Asserts **Election Safety**, **Log Matching**, and **State Machine Safety** every tick. |
| `src/main.rs` | CLI (`verify-gates --seeds 500`) running the chaos matrix and stale-leader fencing scenario. |
| `tests/gates.rs` | Automated Cargo test suite verifying 500 chaos seeds and stale-leader fencing. |

---

## How to Run

### Inside Docker
```bash
docker compose run --rm expl-labs lab04-raft verify-gates --seeds 500
```

### Locally with Cargo
```bash
cargo test -p lab04-raft
cargo run --release -p lab04-raft -- verify-gates --seeds 500
```

---

## Empirical Simulation & Correctness Report

*Environment: Linux `6.18.65` `x86_64` container (2× Intel Xeon vCPU @ 2.30 GHz, release build).*

### Gate 1 — 500-Seed Deterministic Chaos Matrix

| Metric | Measured Value |
| :--- | ---: |
| Seeded PRNG Runs | **500** |
| Total Logical Ticks Simulated | **92,706** |
| Leader Elections Observed | **1,104** |
| Replicated Log Entries Committed | **4,458** |
| Post-Heal Liveness Recoveries | **500 / 500 (100%)** |
| Safety Invariant Violations (Election / Log Matching / State Machine) | **0** |
| Total Execution Wall Time (release) | **130.1 ms** |

### Gate 2 — Stale-Leader Fencing Partition Scenario

| Verification Check | Observed Result |
| :--- | :--- |
| Partition Setup | Isolated `old_leader = 2` symmetrically from majority `{1, 3}`; elected `new_leader = 3` |
| Stale Proposals Submitted to Isolated Old Leader | `2` proposals submitted (`req_id = 9001, 9002`) → **both overwritten on partition heal (`0` leaked)** |
| Granted Lease Fencing Tokens | `[1, 2, 3, 4]` (**strictly monotonic = `true`**) |
| Post-Heal Cluster Convergence | All 3 node logs converged byte-for-byte identically |

### Real Consensus Bug Caught & Fixed by the Simulator
On **Seed 1** of the very first test run, our simulator caught a classic Raft liveness bug: calling `reset_election_timeout()` inside `become_follower()` when stepping down on a *rejected* higher-term `RequestVote` from a stale partitioned candidate caused post-heal livelock (the stale node kept resetting healthy nodes' election timers). Restricting election timeout resets strictly to valid `AppendEntries` and *granted* votes (Raft Section 5.2) fixed all 500/500 seeds immediately.
