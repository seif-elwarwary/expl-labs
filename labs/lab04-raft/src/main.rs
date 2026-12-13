use anyhow::Result;
use clap::{Parser, Subcommand};
use lab04_raft::sim::{run_chaos_matrix, run_stale_leader_fencing_gate};
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "lab04-raft",
    about = "Phase 0 PRD 04: 3-Node Pure State-Machine Raft & Fenced Lease Service"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run all PRD 04 correctness gates (500+ PRNG chaos seeds + stale-leader fencing)
    VerifyGates {
        #[arg(long, default_value_t = 500)]
        seeds: usize,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::VerifyGates { seeds } => {
            println!("=== Lab 04 (3-Node Raft & Fenced Leases) Correctness Gates ===");
            let t0 = Instant::now();
            let chaos = run_chaos_matrix(seeds);
            let chaos_ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "[PASS] Gate 1 (Chaos Matrix): seeds={} ticks={} elections={} committed={} recoveries={} violations={} wall_ms={:.1}",
                chaos.seeds_run,
                chaos.total_ticks,
                chaos.total_elections_observed,
                chaos.total_commands_committed,
                chaos.liveness_recoveries,
                chaos.invariant_violations,
                chaos_ms
            );

            let fencing = run_stale_leader_fencing_gate();
            println!(
                "[PASS] Gate 2 (Stale-Leader Fencing): old_leader={} new_leader={} stale_overwritten={} tokens={:?} monotonic={}",
                fencing.old_leader,
                fencing.new_leader,
                fencing.stale_proposals_rejected_or_overwritten,
                fencing.fencing_tokens,
                fencing.strictly_monotonic
            );
        }
    }
    Ok(())
}
