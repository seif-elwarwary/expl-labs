use anyhow::Result;
use clap::{Parser, Subcommand};
use comfy_table::Table;
use lab07_vectorized_sql::{
    execute_sql, generate_benchmark_parquet, OptimizerConfig,
};
use tempfile::TempDir;

#[derive(Parser)]
#[command(
    name = "lab07-vectorized-sql",
    about = "Phase 0 PRD 07: Mini Vectorized SQL Engine over Parquet & CSV"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Execute a SQL query against local .parquet or .csv files
    Query {
        sql: String,
        #[arg(long, default_value_t = false)]
        no_opt: bool,
    },
    /// Execute PRD 07 Optimization Proof (5M-row Parquet Pushdown OFF vs ON) & Robustness Gates
    VerifyGates {
        #[arg(long, default_value_t = 5_000_000)]
        rows: usize,
    },
}

fn print_result(res: &lab07_vectorized_sql::QueryResult) {
    if let Some(exp) = &res.explain_text {
        println!("{exp}");
        return;
    }
    let mut table = Table::new();
    table.set_header(&res.columns);
    for r in &res.rows {
        table.add_row(r.iter().map(|v| v.display()).collect::<Vec<_>>());
    }
    println!("{table}");
    println!(
        "rows={} scanned={} row_groups={}/{} pruned={} cols={}/{} bytes_read={} wall_ms={:.2}",
        res.metrics.rows_returned,
        res.metrics.rows_scanned,
        res.metrics.row_groups_total - res.metrics.row_groups_pruned,
        res.metrics.row_groups_total,
        res.metrics.row_groups_pruned,
        res.metrics.columns_read,
        res.metrics.total_columns,
        res.metrics.bytes_read,
        res.metrics.wall_ms
    );
}

fn verify_gates(rows: usize) -> Result<()> {
    println!("=== Lab 07 (Vectorized SQL Engine) Correctness Gates & 5M-Row Benchmark ===");
    let tmp = TempDir::new()?;
    let pq_path = tmp.path().join("bench_5m.parquet");
    generate_benchmark_parquet(&pq_path, rows)?;
    let pq_str = pq_path.to_string_lossy();

    // Selective query touching only 2 of 8 columns and ~1% of row groups (with constant folding!)
    let threshold = (rows as i64) - 50_000;
    let sql = format!(
        "SELECT region, COUNT(*) AS cnt, SUM(amount) AS total_amt FROM '{pq_str}' WHERE id >= {threshold} + 0 AND qty > 5 + 5 GROUP BY region ORDER BY region ASC"
    );

    let explain = execute_sql(&format!("EXPLAIN {sql}"), OptimizerConfig::all_on())?;
    println!("{}", explain.explain_text.unwrap());

    let res_off = execute_sql(&sql, OptimizerConfig::all_off())?;
    let res_on = execute_sql(&sql, OptimizerConfig::all_on())?;

    assert_eq!(res_off.rows, res_on.rows, "optimized result must match unoptimized");
    assert!(res_on.metrics.row_groups_pruned > 0, "expected Parquet row groups pruned");
    assert!(res_on.metrics.columns_read < res_off.metrics.columns_read);
    assert!(res_on.metrics.bytes_read < res_off.metrics.bytes_read);

    let speedup = res_off.metrics.wall_ms / res_on.metrics.wall_ms.max(0.001);
    let bytes_reduction =
        (1.0 - (res_on.metrics.bytes_read as f64 / res_off.metrics.bytes_read.max(1) as f64))
            * 100.0;

    println!(
        "[PASS] Gate 2 (5M-Row Parquet Pushdown Proof): rows={} | OFF: wall={:.2}ms bytes={} cols={}/{} rg_pruned=0 | ON: wall={:.2}ms bytes={} cols={}/{} rg_pruned={}/{} | speedup={:.2}x bytes_saved={:.1}%",
        rows,
        res_off.metrics.wall_ms,
        res_off.metrics.bytes_read,
        res_off.metrics.columns_read,
        res_off.metrics.total_columns,
        res_on.metrics.wall_ms,
        res_on.metrics.bytes_read,
        res_on.metrics.columns_read,
        res_on.metrics.total_columns,
        res_on.metrics.row_groups_pruned,
        res_on.metrics.row_groups_total,
        speedup,
        bytes_reduction
    );

    // Gate 3: Robustness (malformed SQL, unknown column, type mismatch — zero panics)
    let bad_queries = [
        format!("SELEC * FROM '{pq_str}'"),
        format!("SELECT nonexistent_col FROM '{pq_str}'"),
        format!("SELECT region + 5 FROM '{pq_str}'"),
    ];
    for q in &bad_queries {
        let err = execute_sql(q, OptimizerConfig::all_on()).unwrap_err();
        assert!(!err.to_string().is_empty());
    }
    println!("[PASS] Gate 3 (Engine Robustness): malformed SQL, unknown columns, and type mismatches return structured errors with 0 panics");

    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Query { sql, no_opt } => {
            let cfg = if no_opt {
                OptimizerConfig::all_off()
            } else {
                OptimizerConfig::all_on()
            };
            let res = execute_sql(&sql, cfg)?;
            print_result(&res);
        }
        Cmd::VerifyGates { rows } => verify_gates(rows)?,
    }
    Ok(())
}
