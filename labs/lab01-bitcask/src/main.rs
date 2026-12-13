use anyhow::Result;
use clap::{Parser, Subcommand};
use hdrhistogram::Histogram;
use lab01_bitcask::{Bitcask, SyncPolicy};
use std::fs::OpenOptions;
use std::io::{Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::time::Instant;
use tempfile::TempDir;

#[derive(Parser)]
#[command(name = "lab01-bitcask", about = "Phase 0 PRD 01: Append-Only Bitcask KV Store")]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Set a key-value pair
    Set {
        #[arg(long)]
        dir: PathBuf,
        key: String,
        value: String,
        #[arg(long, default_value_t = true)]
        sync: bool,
    },
    /// Get a key
    Get {
        #[arg(long)]
        dir: PathBuf,
        key: String,
    },
    /// Delete a key via tombstone
    Delete {
        #[arg(long)]
        dir: PathBuf,
        key: String,
    },
    /// Run single-pass offline compaction
    Compact {
        #[arg(long)]
        dir: PathBuf,
    },
    /// Run honest HdrHistogram benchmark contrasting SyncPolicy::Always vs SyncPolicy::None
    Bench {
        #[arg(long, default_value_t = 500)]
        always_ops: usize,
        #[arg(long, default_value_t = 20_000)]
        none_ops: usize,
        #[arg(long, default_value_t = 256)]
        value_bytes: usize,
    },
    /// Run all PRD 01 verification gates and print a structured report
    VerifyGates,
}

fn run_bench(policy: SyncPolicy, ops: usize, value_bytes: usize) -> Result<()> {
    let tmp = TempDir::new()?;
    let mut store = Bitcask::open(tmp.path(), policy)?;
    let val = vec![b'x'; value_bytes];
    let mut hist = Histogram::<u64>::new_with_bounds(1, 60_000_000, 3)?;

    let wall_start = Instant::now();
    for i in 0..ops {
        let key = format!("key-{i:08}");
        let t0 = Instant::now();
        store.set(key.as_bytes(), &val)?;
        let micros = t0.elapsed().as_micros().max(1) as u64;
        hist.record(micros)?;
    }
    let wall = wall_start.elapsed();
    let throughput = ops as f64 / wall.as_secs_f64();

    // Benchmark reads (warm page cache)
    let mut read_hist = Histogram::<u64>::new_with_bounds(1, 60_000_000, 3)?;
    let read_ops = ops.min(5_000);
    for i in 0..read_ops {
        let key = format!("key-{i:08}");
        let t0 = Instant::now();
        let v = store.get(key.as_bytes())?;
        assert!(v.is_some());
        read_hist.record(t0.elapsed().as_micros().max(1) as u64)?;
    }

    println!(
        "policy={:?} ops={} val_bytes={} wall_ms={:.2} ops_sec={:.1} write_p50_us={} write_p95_us={} write_p99_us={} write_max_us={} read_p50_us={} read_p99_us={} log_bytes={}",
        policy,
        ops,
        value_bytes,
        wall.as_secs_f64() * 1000.0,
        throughput,
        hist.value_at_quantile(0.50),
        hist.value_at_quantile(0.95),
        hist.value_at_quantile(0.99),
        hist.max(),
        read_hist.value_at_quantile(0.50),
        read_hist.value_at_quantile(0.99),
        store.log_size_bytes(),
    );
    Ok(())
}

fn verify_gates() -> Result<()> {
    println!("=== Lab 01 (Bitcask KV) Correctness Gates & Benchmarks ===");

    // Gate 1: Torn-write & bit-flip corruption recovery
    {
        let tmp = TempDir::new()?;
        let mut store = Bitcask::open(tmp.path(), SyncPolicy::Always)?;
        for i in 0..50 {
            store.set(format!("k{i}").as_bytes(), format!("val-{i}").as_bytes())?;
        }
        let valid_len = store.log_size_bytes();
        let data_path = store.data_file_path().to_path_buf();
        drop(store);

        // Append torn mid-header + corrupt tail bytes
        let mut f = OpenOptions::new().append(true).open(&data_path)?;
        f.write_all(&[0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03])?;
        f.sync_all()?;
        drop(f);

        let mut recovered = Bitcask::open(tmp.path(), SyncPolicy::Always)?;
        let stats = recovered.recovery_stats().clone();
        assert!(stats.corruption_detected);
        assert_eq!(stats.truncated_bytes, 7);
        assert_eq!(stats.valid_bytes, valid_len);
        assert_eq!(recovered.len(), 50);
        for i in 0..50 {
            assert_eq!(
                recovered.get(format!("k{i}").as_bytes())?,
                Some(format!("val-{i}").into_bytes())
            );
        }
        println!(
            "[PASS] Gate 1 (Torn-Write Recovery): replayed={} keys, truncated={} corrupt tail bytes",
            stats.live_keys, stats.truncated_bytes
        );

        // Bit flip test on last appended record
        recovered.set(b"victim", b"payload-to-corrupt")?;
        let after_victim = recovered.log_size_bytes();
        drop(recovered);
        let mut f = OpenOptions::new().read(true).write(true).open(&data_path)?;
        f.seek(SeekFrom::Start(after_victim - 2))?;
        f.write_all(&[0xFF])?;
        f.sync_all()?;
        drop(f);

        let mut recovered2 = Bitcask::open(tmp.path(), SyncPolicy::Always)?;
        assert!(recovered2.recovery_stats().corruption_detected);
        assert_eq!(recovered2.get(b"victim")?, None);
        assert_eq!(recovered2.len(), 50);
        println!("[PASS] Gate 1b (Bit-Flip CRC32 Detection): corrupted tail record safely rejected");
    }

    // Gate 2: Compaction & directory fsync verification
    {
        let tmp = TempDir::new()?;
        let mut store = Bitcask::open(tmp.path(), SyncPolicy::None)?;
        for round in 0..5 {
            for i in 0..200 {
                store.set(
                    format!("k{i}").as_bytes(),
                    format!("round-{round}-value-{i}").as_bytes(),
                )?;
            }
        }
        for i in 0..100 {
            store.delete(format!("k{i}").as_bytes())?;
        }
        let cstats = store.compact()?;
        assert_eq!(cstats.keys_retained, 100);
        assert!(cstats.bytes_reclaimed > 0);
        assert!(store.dir_fsync_count() >= 2);
        drop(store);

        let mut reopened = Bitcask::open(tmp.path(), SyncPolicy::None)?;
        assert_eq!(reopened.len(), 100);
        assert_eq!(reopened.get(b"k0")?, None);
        assert_eq!(reopened.get(b"k199")?, Some(b"round-4-value-199".to_vec()));
        println!(
            "[PASS] Gate 2 (Compaction + Dir Fsync): retained={} keys, before={}B -> after={}B (reclaimed={}B)",
            cstats.keys_retained, cstats.bytes_before, cstats.bytes_after, cstats.bytes_reclaimed
        );
    }

    // Gate 3: HdrHistogram Benchmark (SyncPolicy::Always vs None)
    println!("--- HdrHistogram Latency Benchmark (SyncPolicy::Always vs SyncPolicy::None) ---");
    run_bench(SyncPolicy::Always, 300, 256)?;
    run_bench(SyncPolicy::None, 20_000, 256)?;
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::Set {
            dir,
            key,
            value,
            sync,
        } => {
            let policy = if sync {
                SyncPolicy::Always
            } else {
                SyncPolicy::None
            };
            let mut store = Bitcask::open(dir, policy)?;
            store.set(key.as_bytes(), value.as_bytes())?;
            println!("OK");
        }
        Command::Get { dir, key } => {
            let mut store = Bitcask::open(dir, SyncPolicy::None)?;
            match store.get(key.as_bytes())? {
                Some(v) => println!("{}", String::from_utf8_lossy(&v)),
                None => println!("(nil)"),
            }
        }
        Command::Delete { dir, key } => {
            let mut store = Bitcask::open(dir, SyncPolicy::Always)?;
            store.delete(key.as_bytes())?;
            println!("DELETED");
        }
        Command::Compact { dir } => {
            let mut store = Bitcask::open(dir, SyncPolicy::Always)?;
            let stats = store.compact()?;
            println!("{}", serde_json::to_string_pretty(&stats)?);
        }
        Command::Bench {
            always_ops,
            none_ops,
            value_bytes,
        } => {
            run_bench(SyncPolicy::Always, always_ops, value_bytes)?;
            run_bench(SyncPolicy::None, none_ops, value_bytes)?;
        }
        Command::VerifyGates => verify_gates()?,
    }
    Ok(())
}
