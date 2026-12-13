# Lab 07 — Mini Vectorized SQL Engine

> **Domain:** Compilers, Runtimes & Query Engines (PRD 07) | **Crate:** `lab07-vectorized-sql` | **Language:** Rust

## Overview

A read-only analytical **vectorized SQL engine** built in Rust over Apache Arrow and Parquet/CSV files. Rather than processing rows one tuple at a time (Volcano model), it lowers SQL into a logical plan, runs a **Rule-Based Optimizer (RBO)** implementing **Constant Folding**, **Projection Pushdown**, and **Predicate Pushdown**, prunes entire Parquet row groups using column min/max statistics, and executes over 4,096-row Arrow `RecordBatch` columnar vectors.

## Architecture & Module Map

```text
SQL String ──► [ parser.rs ] AST + structured line/col errors
                    │
                    ▼
               [ plan.rs ] LogicalPlan (Scan → Filter → HashAggregate/Projection → Sort → Limit) + EXPLAIN
                    │
                    ▼
               [ optimizer.rs ] Rule-Based Optimizer (RBO):
                    • Constant Folding (e.g. `18 + 2 → 20`, `true AND x → x`)
                    • Predicate Pushdown (conjuncts pushed to Parquet row-group min/max pruning)
                    • Projection Pushdown (unused columns pruned before Parquet column decode)
                    │
                    ▼
               [ executor.rs ] 4,096-row Arrow RecordBatch vectorized kernels over Parquet & CSV
```

| File | Responsibility |
| :--- | :--- |
| `src/parser.rs` | SQL frontend (`sqlparser`) supporting `EXPLAIN`, `SELECT`, `FROM <file>`, `WHERE`, `GROUP BY`, `ORDER BY`, `LIMIT`, `IS [NOT] NULL`, arithmetic, and `COUNT`/`SUM`/`MIN`/`MAX`/`AVG`, returning structured `SqlError` with line/column locations and zero panics. |
| `src/plan.rs` | Logical plan tree (`Scan`, `Filter`, `HashAggregate`, `Projection`, `Sort`, `Limit`) and indented `EXPLAIN` formatter. |
| `src/optimizer.rs` | Deterministic RBO passes: Constant Folding, Predicate Pushdown, and Projection Pushdown (toggleable via `OptimizerConfig::all_on()` / `all_off()`). |
| `src/executor.rs` | Vectorized Arrow `RecordBatch` (4,096 rows) execution engine, Parquet `ProjectionMask` + `RowGroupMetaData` min/max pruning, CSV reader, SQL NULL-aware `HashAggregate`, `Sort`, `Limit`, and a 5M-row benchmark Parquet generator. |
| `src/main.rs` | CLI (`query`, `verify-gates --rows 5000000`) with `comfy-table` formatting and `EXPLAIN` plan output. |
| `tests/gates.rs` | 32-query differential correctness suite verified identically against bundled SQLite (`rusqlite`) + robustness tests. |

---

## How to Run

### Inside Docker
```bash
docker compose run --rm expl-labs lab07-vectorized-sql verify-gates --rows 5000000
```

### Locally with Cargo
```bash
cargo test -p lab07-vectorized-sql
cargo run --release -p lab07-vectorized-sql -- verify-gates --rows 5000000
cargo run --release -p lab07-vectorized-sql -- query "EXPLAIN SELECT region, COUNT(*) FROM 'data.parquet' WHERE id >= 100 + 50 GROUP BY region"
```

---

## Empirical Gate & 5M-Row Optimization Report

*Environment: Linux `6.18.65` `x86_64` container (2× Intel Xeon vCPU @ 2.30 GHz, release build).*

### Gate 1 & Gate 3 — Correctness & Robustness

| Gate | Proof | Result |
| :--- | :--- | :---: |
| **Gate 1: Differential Parity** | **32 / 32 canonical SQL queries** (range filters, arithmetic, constant folding, `IS NULL`/`IS NOT NULL`, `GROUP BY`, `COUNT`/`SUM`/`MIN`/`MAX`/`AVG`, `ORDER BY`, `LIMIT`, empty aggregates, Parquet & CSV) matched bundled SQLite (`rusqlite`) identically with RBO both ON and OFF. | **PASS** |
| **Gate 3: Engine Robustness** | Malformed SQL (`SELEC *`), unknown columns, and type mismatches (`region + 5`) returned structured `SqlError` diagnostics with line/column info and **0 panics**. | **PASS** |

### Gate 2 — 5,000,000-Row Parquet Pushdown Benchmark

Benchmark dataset: **5,000,000 rows**, 8 columns (`id`, `region`, `amount`, `qty`, `payload_a..d`), 50 Parquet row groups (100,000 rows/group).

Query:
```sql
SELECT region, COUNT(*) AS cnt, SUM(amount) AS total_amt
FROM 'bench_5m.parquet'
WHERE id >= 4950000 + 0 AND qty > 5 + 5
GROUP BY region ORDER BY region ASC
```

`EXPLAIN` transformation confirmed:
* Constant Folding rewrote `4950000 + 0 → 4950000` and `5 + 5 → 10`.
* Projection Pushdown pruned `8 → 4` columns (`[amount, id, qty, region]`), skipping all 4 wide padding columns.
* Predicate Pushdown skipped **49 of 50** Parquet row groups via min/max metadata before decoding a single page.

| Optimizer Mode | Wall Time | Compressed Bytes Read | Columns Read | Row Groups Pruned | Speedup / I/O Reduction |
| :--- | ---: | ---: | :---: | :---: | :--- |
| **RBO OFF** | 2,002.69 ms | 161,577,850 B (161.6 MB) | 8 / 8 | 0 / 50 | Baseline |
| **RBO ON** | **15.34 ms** | **1,224,818 B (1.22 MB)** | **4 / 8** | **49 / 50** | **130.57× faster, 99.2% bytes saved** |
