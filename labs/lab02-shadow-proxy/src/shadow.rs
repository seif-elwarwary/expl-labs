use crate::config::ProxyConfig;
use crate::metrics::ProxyMetrics;
use bytes::Bytes;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use tokio::io::{AsyncWriteExt, sink};
use tokio::net::TcpStream;
use tokio::sync::mpsc;
use tokio::time::timeout;

struct TaskGuard {
    metrics: Arc<ProxyMetrics>,
}

impl Drop for TaskGuard {
    fn drop(&mut self) {
        self.metrics.active_shadow_tasks.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Spawns a per-connection Shadow stream worker that:
/// 1. Connects to the shadow upstream with `connect_timeout` and `TCP_NODELAY`.
/// 2. Spawns a background drain task (`tokio::io::copy` to `tokio::io::sink()`)
///    so shadow's TCP send buffer never fills up and stalls writes.
/// 3. Streams queued zero-copy `Bytes` chunks until the sender closes or errors.
/// 4. Cleanly shuts down the write half and aborts the drain task on exit so
///    zero orphaned tasks or FDs leak.
pub fn spawn_shadow_worker(
    cfg: Arc<ProxyConfig>,
    metrics: Arc<ProxyMetrics>,
    mut rx: mpsc::Receiver<Bytes>,
) -> tokio::task::JoinHandle<()> {
    metrics.active_shadow_tasks.fetch_add(1, Ordering::AcqRel);
    tokio::spawn(async move {
        let _guard = TaskGuard {
            metrics: Arc::clone(&metrics),
        };

        let stream = match timeout(cfg.connect_timeout, TcpStream::connect(cfg.shadow_addr)).await {
            Ok(Ok(s)) => s,
            Ok(Err(_)) | Err(_) => {
                metrics.shadow_errors.fetch_add(1, Ordering::Relaxed);
                return;
            }
        };
        let _ = stream.set_nodelay(true);
        let (mut shadow_read, mut shadow_write) = stream.into_split();

        // Drain shadow responses continuously so shadow's send buffer never stalls.
        let drain_handle = tokio::spawn(async move {
            let mut dev_null = sink();
            let _ = tokio::io::copy(&mut shadow_read, &mut dev_null).await;
        });

        while let Some(chunk) = rx.recv().await {
            let n = chunk.len() as u64;
            match timeout(cfg.io_timeout, shadow_write.write_all(&chunk)).await {
                Ok(Ok(())) => {
                    metrics.bytes_to_shadow.fetch_add(n, Ordering::Relaxed);
                }
                Ok(Err(_)) | Err(_) => {
                    metrics.shadow_errors.fetch_add(1, Ordering::Relaxed);
                    break;
                }
            }
        }

        // Propagate half-close cleanly and abort background response drain.
        let _ = shadow_write.shutdown().await;
        drain_handle.abort();
        let _ = drain_handle.await;
    })
}
