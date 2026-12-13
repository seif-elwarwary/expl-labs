# Lab 01 — Bitcask Append-Only KV Store

> **Domain:** Storage & File Systems (PRD 01) | **Crate:** `lab01-bitcask` | **Language:** Rust

## Overview

A crash-safe, append-only log-structured hash table (**Bitcask**) built from scratch in Rust. This lab strips away database abstractions so you feel the raw physics of disk I/O: binary wire framing, `CRC32` checksums, torn writes at arbitrary byte boundaries, OS page cache vs. `fdatasync` latency, directory entry durability, and offline single-pass compaction.

## Architecture & Module Map

```text
set(k, v) / delete(k)
   │
   ▼
[ src/format.rs ]  Encode 21-byte fixed header + CRC32 + key + value
   │
   ▼
[ src/engine.rs ]  Append to bitcask.log ──► SyncPolicy::Always (sync_data) or None
   │                                           │
   └──► Update in-memory KeyDir HashMap        └──► On startup: sequential scan,
        Vec<u8> -> { file_id, offset, len }         truncate torn/corrupt tail
```

| File | Responsibility |
| :--- | :--- |
| `src/format.rs` | Fixed 21-byte binary frame encoder/decoder, `RecordFlags` (`0x00` Standard, `0x01` Tombstone), `crc32fast` checksum verification, and allocation sanity bounds (`MAX_PAYLOAD_LEN = 64 MiB`). |
| `src/engine.rs` | `Bitcask::open`, `get`, `set`, `delete`, `compact`, `KeyDir` rebuild with torn-tail truncation, `SyncPolicy::{Always, None}`, and explicit parent directory `fsync` (`sync_dir`). |
| `src/main.rs` | CLI (`set`, `get`, `delete`, `compact`, `bench`, `verify-gates`) and `HdrHistogram` latency profiler. |
| `tests/gates.rs` | `proptest` differential suite against `BTreeMap`, torn-write/bit-flip recovery tests, and compaction durability tests. |

### On-Disk Binary Frame Format

| Field | Size | Details |
| :--- | ---: | :--- |
| **CRC32** | 4 B | Little-endian `u32` (`crc32fast`) covering bytes `[4..total_len]` |
| **Timestamp** | 8 B | Little-endian `u64` UNIX epoch milliseconds |
| **Key Length** | 4 B | Little-endian `u32` ($K$) |
| **Value Length** | 4 B | Little-endian `u32` ($V$) |
| **Flags** | 1 B | `0x00` = Standard Record, `0x01` = Tombstone |
| **Key Payload** | $K$ B | Raw key bytes |
| **Value Payload** | $V$ B | Raw value bytes |

### Core Durability Invariants
1. **Torn-Write Recovery:** On startup, `rebuild_keydir` scans from offset `0`. Any incomplete header, truncated payload, invalid flag byte, or `CRC32` mismatch terminates replay cleanly and truncates `bitcask.log` back to the last valid record offset followed by `sync_data()`.
2. **Crash-Consistent Compaction:** `compact()` writes only live keys (sorted by original offset for sequential reads) to `bitcask.log.compact.tmp`, calls `sync_all()`, atomically `rename()`s over `bitcask.log`, and explicitly `fsync`s the parent directory descriptor (`File::open(dir)?.sync_all()?`) so the directory entry survives power loss (Pillai et al., OSDI 2014).

---

## How to Run

### Inside Docker
```bash
docker compose run --rm expl-labs lab01-bitcask verify-gates
docker compose run --rm expl-labs lab01-bitcask bench --always-ops 300 --none-ops 20000 --value-bytes 256
```

### Locally with Cargo
```bash
cargo test -p lab01-bitcask
cargo run --release -p lab01-bitcask -- verify-gates
cargo run --release -p lab01-bitcask -- set --dir /tmp/bc hello world
cargo run --release -p lab01-bitcask -- get --dir /tmp/bc hello
cargo run --release -p lab01-bitcask -- compact --dir /tmp/bc
```

---

## Empirical Gate & Benchmark Report

*Environment: Linux `6.18.65` `x86_64` container (2× Intel Xeon vCPU @ 2.30 GHz, release build).*

### Correctness Gates

| Gate | Proof | Result |
| :--- | :--- | :---: |
| **Differential `proptest`** | 64 randomized traces (up to 120 interleaved `set`, `delete`, `get`, `compact`, `reopen` ops each) matched `std::collections::BTreeMap` identically. | **PASS** |
| **Torn-Write Recovery** | Appended 7 corrupt mid-header bytes after 50 valid records; startup replayed 50 keys and cleanly truncated exactly 7 bytes. | **PASS** |
| **Bit-Flip CRC32 Detection** | Flipped 1 bit in a trailing record's payload; startup rejected the corrupted tail record while preserving all 50 prior keys. | **PASS** |
| **Compaction + Dir `fsync`** | Compacted 1,000 overwrites + 100 tombstones from `43,290 B` to `4,200 B` (**90.3% space reclaimed**, `100` live keys retained) with parent directory `fsync` verified. | **PASS** |

### `HdrHistogram` Durability Benchmark (256-byte values)

| Sync Policy | Ops | Wall Time | Throughput | Write p50 | Write p95 | Write p99 | Write Max | Read p50 | Read p99 | Log Size |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SyncPolicy::Always` (`fdatasync`) | 300 | 2,149.91 ms | **139.5 ops/s** | 6,835 µs | 8,655 µs | 13,007 µs | 32,479 µs | 2 µs | 4 µs | 86,700 B |
| `SyncPolicy::None` (Page Cache) | 20,000 | 90.26 ms | **221,589.3 ops/s** | 3 µs | 5 µs | 13 µs | 3,023 µs | 2 µs | 5 µs | 5,780,000 B |

**Takeaway:** Per-write `fdatasync` adds ~6.8 ms per operation—a **1,588× throughput drop** compared to page-cache appends—while warm reads stay at 2 µs in both modes. This explains why real-world WAL engines batch concurrent writers via **group commit**.
