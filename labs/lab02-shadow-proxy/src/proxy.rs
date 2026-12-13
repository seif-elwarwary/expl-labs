use crate::config::ProxyConfig;
use crate::metrics::ProxyMetrics;
use crate::shadow::spawn_shadow_worker;
use bytes::{Bytes, BytesMut};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, watch};
use tokio::time::timeout;

struct ConnGuard {
    metrics: Arc<ProxyMetrics>,
}

impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.metrics.active_connections.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Handle a single inbound client TCP connection:
/// - Connects to Primary with `connect_timeout` and `TCP_NODELAY`.
/// - Spawns an isolated per-connection Shadow worker fed by a bounded mpsc channel.
/// - Runs `client_to_primary` (zero-copy BytesMut -> Bytes + stream-safe `try_send`)
///   and `primary_to_client` (`tokio::io::copy`) concurrently with `tokio::join!`.
pub async fn handle_connection(
    client: TcpStream,
    cfg: Arc<ProxyConfig>,
    metrics: Arc<ProxyMetrics>,
) {
    metrics.connections_total.fetch_add(1, Ordering::Relaxed);
    metrics.active_connections.fetch_add(1, Ordering::AcqRel);
    let _guard = ConnGuard {
        metrics: Arc::clone(&metrics),
    };

    let _ = client.set_nodelay(true);

    let primary = match timeout(cfg.connect_timeout, TcpStream::connect(cfg.primary_addr)).await {
        Ok(Ok(s)) => s,
        Ok(Err(_)) => {
            metrics.primary_errors.fetch_add(1, Ordering::Relaxed);
            return;
        }
        Err(_) => {
            metrics.primary_timeouts.fetch_add(1, Ordering::Relaxed);
            return;
        }
    };
    let _ = primary.set_nodelay(true);

    let (shadow_tx_raw, shadow_rx) = mpsc::channel::<Bytes>(cfg.shadow_channel_cap);
    let shadow_handle = spawn_shadow_worker(Arc::clone(&cfg), Arc::clone(&metrics), shadow_rx);

    let (mut client_read, mut client_write) = client.into_split();
    let (mut primary_read, mut primary_write) = primary.into_split();

    let cfg_c2p = Arc::clone(&cfg);
    let metrics_c2p = Arc::clone(&metrics);
    let client_to_primary = async move {
        let mut shadow_tx: Option<mpsc::Sender<Bytes>> = Some(shadow_tx_raw);
        let mut buf = BytesMut::with_capacity(cfg_c2p.chunk_size * 2);

        loop {
            if buf.capacity() < cfg_c2p.chunk_size {
                buf.reserve(cfg_c2p.chunk_size);
            }
            let read_res = timeout(cfg_c2p.io_timeout, client_read.read_buf(&mut buf)).await;
            let n = match read_res {
                Ok(Ok(0)) => break, // Clean client EOF / half-close
                Ok(Ok(n)) => n,
                Ok(Err(_)) => {
                    metrics_c2p.primary_errors.fetch_add(1, Ordering::Relaxed);
                    break;
                }
                Err(_) => {
                    metrics_c2p.primary_timeouts.fetch_add(1, Ordering::Relaxed);
                    break;
                }
            };

            let t0 = Instant::now();
            // Zero-copy freeze into O(1) ref-counted Bytes.
            let chunk: Bytes = buf.split_to(n).freeze();

            // Stream-safe non-blocking backpressure shedding:
            // If shadow's bounded channel is full, drop the sender permanently so
            // the shadow TCP stream closes cleanly instead of dropping a mid-stream chunk.
            if let Some(tx) = shadow_tx.as_ref() {
                match tx.try_send(chunk.clone()) {
                    Ok(()) => {}
                    Err(mpsc::error::TrySendError::Full(_)) => {
                        shadow_tx = None;
                        metrics_c2p
                            .shadow_connections_dropped
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    Err(mpsc::error::TrySendError::Closed(_)) => {
                        shadow_tx = None;
                    }
                }
            }

            match timeout(cfg_c2p.io_timeout, primary_write.write_all(&chunk)).await {
                Ok(Ok(())) => {
                    metrics_c2p
                        .bytes_to_primary
                        .fetch_add(n as u64, Ordering::Relaxed);
                    metrics_c2p.record_forward_ns(t0.elapsed().as_nanos() as u64);
                }
                Ok(Err(_)) => {
                    metrics_c2p.primary_errors.fetch_add(1, Ordering::Relaxed);
                    break;
                }
                Err(_) => {
                    metrics_c2p.primary_timeouts.fetch_add(1, Ordering::Relaxed);
                    break;
                }
            }
        }

        // Propagate TCP half-close to primary and close shadow channel.
        drop(shadow_tx);
        let _ = primary_write.shutdown().await;
    };

    let cfg_p2c = Arc::clone(&cfg);
    let metrics_p2c = Arc::clone(&metrics);
    let primary_to_client = async move {
        let copied = timeout(
            cfg_p2c.io_timeout * 4,
            tokio::io::copy(&mut primary_read, &mut client_write),
        )
        .await;
        match copied {
            Ok(Ok(n)) => {
                metrics_p2c.bytes_to_client.fetch_add(n, Ordering::Relaxed);
            }
            Ok(Err(_)) => {
                metrics_p2c.primary_errors.fetch_add(1, Ordering::Relaxed);
            }
            Err(_) => {
                metrics_p2c.primary_timeouts.fetch_add(1, Ordering::Relaxed);
            }
        }
        let _ = client_write.shutdown().await;
    };

    tokio::join!(client_to_primary, primary_to_client);
    // Ensure the shadow worker exits cleanly (channel sender is already dropped).
    let _ = timeout(cfg.connect_timeout + Duration::from_millis(200), shadow_handle).await;
}

use std::time::Duration;

/// Run the L4 TCP Shadow Proxy accept loop until `shutdown_rx` signals stop.
pub async fn run_proxy(
    listener: TcpListener,
    cfg: Arc<ProxyConfig>,
    metrics: Arc<ProxyMetrics>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    loop {
        tokio::select! {
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    break;
                }
            }
            accepted = listener.accept() => {
                match accepted {
                    Ok((stream, _peer)) => {
                        let cfg = Arc::clone(&cfg);
                        let metrics = Arc::clone(&metrics);
                        tokio::spawn(async move {
                            handle_connection(stream, cfg, metrics).await;
                        });
                    }
                    Err(_) => break,
                }
            }
        }
    }
}
