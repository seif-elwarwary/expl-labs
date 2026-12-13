use hdrhistogram::Histogram;
use serde::Serialize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

pub struct ProxyMetrics {
    pub connections_total: AtomicU64,
    pub active_connections: AtomicU64,
    pub active_shadow_tasks: AtomicU64,
    pub primary_errors: AtomicU64,
    pub primary_timeouts: AtomicU64,
    pub bytes_to_primary: AtomicU64,
    pub bytes_to_client: AtomicU64,
    pub bytes_to_shadow: AtomicU64,
    pub shadow_connections_dropped: AtomicU64,
    pub shadow_errors: AtomicU64,
    /// Per-chunk forwarding overhead in nanoseconds.
    forward_overhead_ns: Mutex<Histogram<u64>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MetricsSnapshot {
    pub connections_total: u64,
    pub active_connections: u64,
    pub active_shadow_tasks: u64,
    pub primary_errors: u64,
    pub primary_timeouts: u64,
    pub bytes_to_primary: u64,
    pub bytes_to_client: u64,
    pub bytes_to_shadow: u64,
    pub shadow_connections_dropped: u64,
    pub shadow_errors: u64,
    pub forward_chunks_recorded: u64,
    pub forward_p50_us: f64,
    pub forward_p95_us: f64,
    pub forward_p99_us: f64,
}

impl Default for ProxyMetrics {
    fn default() -> Self {
        Self::new()
    }
}

impl ProxyMetrics {
    pub fn new() -> Self {
        let hist = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3)
            .expect("valid histogram bounds");
        Self {
            connections_total: AtomicU64::new(0),
            active_connections: AtomicU64::new(0),
            active_shadow_tasks: AtomicU64::new(0),
            primary_errors: AtomicU64::new(0),
            primary_timeouts: AtomicU64::new(0),
            bytes_to_primary: AtomicU64::new(0),
            bytes_to_client: AtomicU64::new(0),
            bytes_to_shadow: AtomicU64::new(0),
            shadow_connections_dropped: AtomicU64::new(0),
            shadow_errors: AtomicU64::new(0),
            forward_overhead_ns: Mutex::new(hist),
        }
    }

    pub fn record_forward_ns(&self, ns: u64) {
        if let Ok(mut h) = self.forward_overhead_ns.lock() {
            let _ = h.record(ns.max(1));
        }
    }

    pub fn snapshot(&self) -> MetricsSnapshot {
        let (count, p50, p95, p99) = match self.forward_overhead_ns.lock() {
            Ok(h) if h.len() > 0 => (
                h.len(),
                h.value_at_quantile(0.50) as f64 / 1000.0,
                h.value_at_quantile(0.95) as f64 / 1000.0,
                h.value_at_quantile(0.99) as f64 / 1000.0,
            ),
            _ => (0, 0.0, 0.0, 0.0),
        };
        MetricsSnapshot {
            connections_total: self.connections_total.load(Ordering::Relaxed),
            active_connections: self.active_connections.load(Ordering::Relaxed),
            active_shadow_tasks: self.active_shadow_tasks.load(Ordering::Relaxed),
            primary_errors: self.primary_errors.load(Ordering::Relaxed),
            primary_timeouts: self.primary_timeouts.load(Ordering::Relaxed),
            bytes_to_primary: self.bytes_to_primary.load(Ordering::Relaxed),
            bytes_to_client: self.bytes_to_client.load(Ordering::Relaxed),
            bytes_to_shadow: self.bytes_to_shadow.load(Ordering::Relaxed),
            shadow_connections_dropped: self.shadow_connections_dropped.load(Ordering::Relaxed),
            shadow_errors: self.shadow_errors.load(Ordering::Relaxed),
            forward_chunks_recorded: count,
            forward_p50_us: p50,
            forward_p95_us: p95,
            forward_p99_us: p99,
        }
    }
}
