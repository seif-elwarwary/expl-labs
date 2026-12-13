use anyhow::Result;
use clap::{Parser, Subcommand};
use hdrhistogram::Histogram;
use lab02_shadow_proxy::{run_proxy, ProxyConfig, ProxyMetrics};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;

#[derive(Parser)]
#[command(
    name = "lab02-shadow-proxy",
    about = "Phase 0 PRD 02: Async L4 TCP Shadow Proxy"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run the live L4 TCP Shadow Proxy server
    Serve {
        #[arg(long, default_value = "127.0.0.1:7000")]
        listen: SocketAddr,
        #[arg(long, default_value = "127.0.0.1:7001")]
        primary: SocketAddr,
        #[arg(long, default_value = "127.0.0.1:7002")]
        shadow: SocketAddr,
        #[arg(long, default_value_t = 16384)]
        chunk_size: usize,
        #[arg(long, default_value_t = 32)]
        shadow_cap: usize,
    },
    /// Execute all 3 PRD 02 correctness gates and open-loop latency overhead benchmark
    VerifyGates,
}

fn read_rss_kb() -> u64 {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                if let Some(kb) = rest.split_whitespace().next() {
                    return kb.parse().unwrap_or(0);
                }
            }
        }
    }
    0
}

fn count_open_fds() -> usize {
    std::fs::read_dir("/proc/self/fd")
        .map(|it| it.count())
        .unwrap_or(0)
}

async fn spawn_echo_server(delay: Option<Duration>) -> Result<(SocketAddr, watch::Sender<bool>)> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let (tx, mut rx) = watch::channel(false);
    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = rx.changed() => { if *rx.borrow() { break; } }
                res = listener.accept() => {
                    if let Ok((mut s, _)) = res {
                        let _ = s.set_nodelay(true);
                        tokio::spawn(async move {
                            let mut buf = vec![0u8; 16384];
                            loop {
                                if let Some(d) = delay {
                                    tokio::time::sleep(d).await;
                                }
                                match s.read(&mut buf).await {
                                    Ok(0) | Err(_) => break,
                                    Ok(n) => {
                                        if s.write_all(&buf[..n]).await.is_err() {
                                            break;
                                        }
                                    }
                                }
                            }
                        });
                    }
                }
            }
        }
    });
    Ok((addr, tx))
}

/// Gate 3: Open-loop latency benchmark (avoids coordinated omission by scheduling
/// requests on a fixed target cadence independent of prior response latency).
async fn run_open_loop_bench(
    target_addr: SocketAddr,
    requests: usize,
    target_rps: u64,
    payload_bytes: usize,
) -> Result<(u64, u64, u64)> {
    let interval = Duration::from_nanos(1_000_000_000 / target_rps.max(1));
    let start = Instant::now();
    let payload = Arc::new(vec![b'A'; payload_bytes]);
    let mut handles = Vec::with_capacity(requests);

    for i in 0..requests {
        let scheduled_at = start + interval * (i as u32);
        let now = Instant::now();
        if scheduled_at > now {
            tokio::time::sleep(scheduled_at - now).await;
        }
        let payload = Arc::clone(&payload);
        handles.push(tokio::spawn(async move {
            let mut stream = TcpStream::connect(target_addr).await?;
            stream.set_nodelay(true)?;
            stream.write_all(&payload).await?;
            stream.shutdown().await?;
            let mut resp = vec![0u8; payload.len()];
            stream.read_exact(&mut resp).await?;
            // Latency measured from scheduled_at (open-loop, no coordinated omission!)
            Ok::<u64, anyhow::Error>(scheduled_at.elapsed().as_micros().max(1) as u64)
        }));
    }

    let mut hist = Histogram::<u64>::new_with_bounds(1, 60_000_000, 3)?;
    for h in handles {
        let us = h.await??;
        hist.record(us)?;
    }
    Ok((
        hist.value_at_quantile(0.50),
        hist.value_at_quantile(0.95),
        hist.value_at_quantile(0.99),
    ))
}

async fn verify_gates() -> Result<()> {
    println!("=== Lab 02 (L4 TCP Shadow Proxy) Correctness Gates & Benchmarks ===");

    // Gate 1: Slow-Shadow Backpressure Validation
    {
        let (primary_addr, p_stop) = spawn_echo_server(None).await?;
        // Stalled shadow server that sleeps 250ms per read to force channel overflow
        let (shadow_addr, s_stop) = spawn_echo_server(Some(Duration::from_millis(250))).await?;

        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let listen_addr = listener.local_addr()?;
        let mut cfg = ProxyConfig::new(listen_addr, primary_addr, shadow_addr);
        cfg.chunk_size = 4096;
        cfg.shadow_channel_cap = 4; // Tight 16KB per-connection shadow bound
        cfg.io_timeout = Duration::from_secs(2);
        let cfg = Arc::new(cfg);
        let metrics = Arc::new(ProxyMetrics::new());
        let (proxy_stop, proxy_rx) = watch::channel(false);
        tokio::spawn(run_proxy(
            listener,
            Arc::clone(&cfg),
            Arc::clone(&metrics),
            proxy_rx,
        ));

        let rss_before = read_rss_kb();
        let mut tasks = Vec::new();
        for _ in 0..8 {
            tasks.push(tokio::spawn(async move {
                let mut stream = TcpStream::connect(listen_addr).await?;
                stream.set_nodelay(true)?;
                let chunk = vec![b'Z'; 4096];
                for _ in 0..128 {
                    stream.write_all(&chunk).await?;
                }
                stream.shutdown().await?;
                let mut total = 0usize;
                let mut rbuf = vec![0u8; 8192];
                loop {
                    let n = stream.read(&mut rbuf).await?;
                    if n == 0 {
                        break;
                    }
                    total += n;
                }
                assert_eq!(total, 4096 * 128);
                Ok::<(), anyhow::Error>(())
            }));
        }
        for t in tasks {
            t.await??;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
        let rss_after = read_rss_kb();
        let snap = metrics.snapshot();
        assert!(
            snap.shadow_connections_dropped > 0,
            "expected shadow shedding under slow shadow"
        );
        assert_eq!(snap.bytes_to_primary, 8 * 4096 * 128);
        assert_eq!(snap.bytes_to_client, 8 * 4096 * 128);
        println!(
            "[PASS] Gate 1 (Slow-Shadow Backpressure): bytes_primary={} shadow_dropped={} rss_before_kb={} rss_after_kb={} delta_kb={}",
            snap.bytes_to_primary,
            snap.shadow_connections_dropped,
            rss_before,
            rss_after,
            rss_after as i64 - rss_before as i64
        );
        let _ = proxy_stop.send(true);
        let _ = p_stop.send(true);
        let _ = s_stop.send(true);
    }

    // Gate 2: Abrupt TCP RSTs, Half-Closes & Task/FD Cleanup
    {
        let (primary_addr, p_stop) = spawn_echo_server(None).await?;
        let (shadow_addr, s_stop) = spawn_echo_server(None).await?;
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let listen_addr = listener.local_addr()?;
        let cfg = Arc::new(ProxyConfig::new(listen_addr, primary_addr, shadow_addr));
        let metrics = Arc::new(ProxyMetrics::new());
        let (proxy_stop, proxy_rx) = watch::channel(false);
        tokio::spawn(run_proxy(
            listener,
            Arc::clone(&cfg),
            Arc::clone(&metrics),
            proxy_rx,
        ));

        let fds_before = count_open_fds();
        for i in 0..30 {
            let mut s = TcpStream::connect(listen_addr).await?;
            s.set_nodelay(true)?;
            s.write_all(b"hello-rst-test").await?;
            if i % 2 == 0 {
                // Abrupt RST via SO_LINGER(0)
                #[allow(deprecated)]
                s.set_linger(Some(Duration::ZERO))?;
                drop(s);
            } else {
                // Half-close
                s.shutdown().await?;
                let mut out = Vec::new();
                let _ = s.read_to_end(&mut out).await;
                assert_eq!(out, b"hello-rst-test");
            }
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
        let fds_after = count_open_fds();
        let snap = metrics.snapshot();
        assert_eq!(snap.active_connections, 0);
        assert_eq!(snap.active_shadow_tasks, 0);
        assert!(
            fds_after <= fds_before + 4,
            "FD leak detected: before={fds_before} after={fds_after}"
        );
        println!(
            "[PASS] Gate 2 (RST/Half-Close/Cleanup): conns={} active_conns={} active_shadow_tasks={} fds_before={} fds_after={}",
            snap.connections_total,
            snap.active_connections,
            snap.active_shadow_tasks,
            fds_before,
            fds_after
        );
        let _ = proxy_stop.send(true);
        let _ = p_stop.send(true);
        let _ = s_stop.send(true);
    }

    // Gate 3: Open-Loop Latency Overhead Benchmark (Direct vs Through Shadow Proxy)
    {
        let (primary_addr, p_stop) = spawn_echo_server(None).await?;
        let (shadow_addr, s_stop) = spawn_echo_server(None).await?;
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let listen_addr = listener.local_addr()?;
        let cfg = Arc::new(ProxyConfig::new(listen_addr, primary_addr, shadow_addr));
        let metrics = Arc::new(ProxyMetrics::new());
        let (proxy_stop, proxy_rx) = watch::channel(false);
        tokio::spawn(run_proxy(
            listener,
            Arc::clone(&cfg),
            Arc::clone(&metrics),
            proxy_rx,
        ));

        let (d_p50, d_p95, d_p99) = run_open_loop_bench(primary_addr, 300, 600, 1024).await?;
        let (p_p50, p_p95, p_p99) = run_open_loop_bench(listen_addr, 300, 600, 1024).await?;
        tokio::time::sleep(Duration::from_millis(100)).await;
        let snap = metrics.snapshot();
        println!(
            "[PASS] Gate 3 (Open-Loop HdrHistogram @ 600 req/s, 1KB): direct_us=(p50={}, p95={}, p99={}) proxy_us=(p50={}, p95={}, p99={}) per_chunk_forward_us=(p50={:.1}, p95={:.1}, p99={:.1}) shadow_bytes={}",
            d_p50, d_p95, d_p99, p_p50, p_p95, p_p99,
            snap.forward_p50_us, snap.forward_p95_us, snap.forward_p99_us, snap.bytes_to_shadow
        );
        let _ = proxy_stop.send(true);
        let _ = p_stop.send(true);
        let _ = s_stop.send(true);
    }

    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::Serve {
            listen,
            primary,
            shadow,
            chunk_size,
            shadow_cap,
        } => {
            let listener = TcpListener::bind(listen).await?;
            let mut cfg = ProxyConfig::new(listen, primary, shadow);
            cfg.chunk_size = chunk_size;
            cfg.shadow_channel_cap = shadow_cap;
            let metrics = Arc::new(ProxyMetrics::new());
            let (stop_tx, stop_rx) = watch::channel(false);
            let m_clone = Arc::clone(&metrics);
            tokio::spawn(async move {
                let _ = tokio::signal::ctrl_c().await;
                let _ = stop_tx.send(true);
            });
            println!("Listening on {listen} -> primary={primary}, shadow={shadow}");
            run_proxy(listener, Arc::new(cfg), metrics, stop_rx).await;
            println!("{}", serde_json::to_string_pretty(&m_clone.snapshot())?);
        }
        Command::VerifyGates => verify_gates().await?,
    }
    Ok(())
}
