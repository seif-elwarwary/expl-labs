use lab02_shadow_proxy::{run_proxy, ProxyConfig, ProxyMetrics};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;

async fn start_echo(delay: Option<Duration>, counter: Arc<AtomicUsize>) -> (std::net::SocketAddr, watch::Sender<bool>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, mut rx) = watch::channel(false);
    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = rx.changed() => if *rx.borrow() { break; },
                res = listener.accept() => {
                    if let Ok((mut s, _)) = res {
                        let c = Arc::clone(&counter);
                        tokio::spawn(async move {
                            let mut buf = vec![0u8; 8192];
                            loop {
                                if let Some(d) = delay {
                                    tokio::time::sleep(d).await;
                                }
                                match s.read(&mut buf).await {
                                    Ok(0) | Err(_) => break,
                                    Ok(n) => {
                                        c.fetch_add(n, Ordering::Relaxed);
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
    (addr, tx)
}

#[tokio::test]
async fn gate1_slow_shadow_sheds_stream_without_stalling_primary() {
    let p_bytes = Arc::new(AtomicUsize::new(0));
    let s_bytes = Arc::new(AtomicUsize::new(0));
    let (p_addr, p_stop) = start_echo(None, Arc::clone(&p_bytes)).await;
    let (s_addr, s_stop) = start_echo(Some(Duration::from_millis(200)), Arc::clone(&s_bytes)).await;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let listen_addr = listener.local_addr().unwrap();
    let mut cfg = ProxyConfig::new(listen_addr, p_addr, s_addr);
    cfg.chunk_size = 2048;
    cfg.shadow_channel_cap = 2;
    let metrics = Arc::new(ProxyMetrics::new());
    let (stop_tx, stop_rx) = watch::channel(false);
    tokio::spawn(run_proxy(listener, Arc::new(cfg), Arc::clone(&metrics), stop_rx));

    let mut client = TcpStream::connect(listen_addr).await.unwrap();
    let payload = vec![b'x'; 2048];
    for _ in 0..64 {
        client.write_all(&payload).await.unwrap();
    }
    client.shutdown().await.unwrap();
    let mut echoed = Vec::new();
    client.read_to_end(&mut echoed).await.unwrap();

    assert_eq!(echoed.len(), 2048 * 64);
    assert_eq!(p_bytes.load(Ordering::Relaxed), 2048 * 64);
    let snap = metrics.snapshot();
    assert!(snap.shadow_connections_dropped >= 1);
    let _ = stop_tx.send(true);
    let _ = p_stop.send(true);
    let _ = s_stop.send(true);
}

#[tokio::test]
async fn gate2_rst_and_half_close_leave_zero_leaked_tasks() {
    let p_bytes = Arc::new(AtomicUsize::new(0));
    let s_bytes = Arc::new(AtomicUsize::new(0));
    let (p_addr, p_stop) = start_echo(None, Arc::clone(&p_bytes)).await;
    let (s_addr, s_stop) = start_echo(None, Arc::clone(&s_bytes)).await;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let listen_addr = listener.local_addr().unwrap();
    let cfg = Arc::new(ProxyConfig::new(listen_addr, p_addr, s_addr));
    let metrics = Arc::new(ProxyMetrics::new());
    let (stop_tx, stop_rx) = watch::channel(false);
    tokio::spawn(run_proxy(listener, cfg, Arc::clone(&metrics), stop_rx));

    for i in 0..20 {
        let mut c = TcpStream::connect(listen_addr).await.unwrap();
        c.write_all(b"ping-stream").await.unwrap();
        if i % 2 == 0 {
            #[allow(deprecated)]
            c.set_linger(Some(Duration::ZERO)).unwrap();
            drop(c);
        } else {
            c.shutdown().await.unwrap();
            let mut out = Vec::new();
            c.read_to_end(&mut out).await.unwrap();
            assert_eq!(out, b"ping-stream");
        }
    }

    tokio::time::sleep(Duration::from_millis(200)).await;
    let snap = metrics.snapshot();
    assert_eq!(snap.active_connections, 0);
    assert_eq!(snap.active_shadow_tasks, 0);
    assert!(snap.bytes_to_shadow > 0);
    let _ = stop_tx.send(true);
    let _ = p_stop.send(true);
    let _ = s_stop.send(true);
}
