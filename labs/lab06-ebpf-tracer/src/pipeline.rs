use crate::otlp::OtlpExporter;
use crossbeam_channel::{bounded, Receiver, Sender, TrySendError};
use hdrhistogram::Histogram;
use lab06_ebpf_common::{
    KernelEvent, EVENT_BLOCK_IO_LATENCY, EVENT_TCP_CLOSE_DURATION, EVENT_TCP_CONNECT_LATENCY,
    EVENT_TCP_RETRANSMIT,
};
use serde::Serialize;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct PipelineConfig {
    pub channel_capacity: usize,
    pub flush_interval: Duration,
    /// Optional artificial consumer delay to test Gate 2 backpressure & drop accounting.
    pub export_throttle: Option<Duration>,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            channel_capacity: 4096,
            flush_interval: Duration::from_millis(100),
            export_throttle: None,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct BatchMetrics {
    pub events_processed: u64,
    pub dropped_events: u64,
    pub tcp_retransmits: u64,
    pub tcp_connect_count: u64,
    pub tcp_connect_p50_us: f64,
    pub tcp_connect_p99_us: f64,
    pub tcp_close_count: u64,
    pub block_io_count: u64,
    pub block_io_p50_us: f64,
    pub block_io_p99_us: f64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct PipelineStats {
    pub submitted: u64,
    pub processed: u64,
    pub dropped_events: u64,
    pub batches_exported: u64,
    pub jsonl_fallbacks: u64,
    pub otlp_successes: u64,
    pub last_batch: BatchMetrics,
}

/// Lock-free bounded userspace ingestion queue + batched HdrHistogram aggregator + OTLP exporter.
pub struct TelemetryPipeline {
    tx: Sender<KernelEvent>,
    rx: Option<Receiver<KernelEvent>>,
    cfg: PipelineConfig,
    submitted: Arc<AtomicU64>,
    dropped: Arc<AtomicU64>,
    processed: Arc<AtomicU64>,
    batches_exported: Arc<AtomicU64>,
    jsonl_fallbacks: Arc<AtomicU64>,
    otlp_successes: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
}

#[derive(Clone)]
pub struct EventProducer {
    tx: Sender<KernelEvent>,
    submitted: Arc<AtomicU64>,
    dropped: Arc<AtomicU64>,
}

impl EventProducer {
    /// Non-blocking submission matching kernel RingBuf semantics:
    /// if the bounded queue is full, immediately drop and increment `dropped_events`.
    pub fn try_submit(&self, ev: KernelEvent) -> bool {
        self.submitted.fetch_add(1, Ordering::Relaxed);
        match self.tx.try_send(ev) {
            Ok(()) => true,
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {
                self.dropped.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }

    pub fn dropped_events(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

impl TelemetryPipeline {
    pub fn new(cfg: PipelineConfig) -> Self {
        let (tx, rx) = bounded(cfg.channel_capacity);
        Self {
            tx,
            rx: Some(rx),
            cfg,
            submitted: Arc::new(AtomicU64::new(0)),
            dropped: Arc::new(AtomicU64::new(0)),
            processed: Arc::new(AtomicU64::new(0)),
            batches_exported: Arc::new(AtomicU64::new(0)),
            jsonl_fallbacks: Arc::new(AtomicU64::new(0)),
            otlp_successes: Arc::new(AtomicU64::new(0)),
            stop: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn producer(&self) -> EventProducer {
        EventProducer {
            tx: self.tx.clone(),
            submitted: Arc::clone(&self.submitted),
            dropped: Arc::clone(&self.dropped),
        }
    }

    pub fn stop_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.stop)
    }

    pub fn stats_snapshot(&self, last_batch: BatchMetrics) -> PipelineStats {
        PipelineStats {
            submitted: self.submitted.load(Ordering::Relaxed),
            processed: self.processed.load(Ordering::Relaxed),
            dropped_events: self.dropped.load(Ordering::Relaxed),
            batches_exported: self.batches_exported.load(Ordering::Relaxed),
            jsonl_fallbacks: self.jsonl_fallbacks.load(Ordering::Relaxed),
            otlp_successes: self.otlp_successes.load(Ordering::Relaxed),
            last_batch,
        }
    }

    /// Run the bounded consumer + HdrHistogram batch aggregator until `stop` is signaled
    /// and the channel drains.
    pub async fn run_consumer(mut self, exporter: OtlpExporter) -> PipelineStats {
        let rx = self.rx.take().expect("run_consumer called once");
        let mut tcp_connect_hist = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();
        let mut block_io_hist = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();
        let mut tcp_retransmits = 0u64;
        let mut tcp_connect_count = 0u64;
        let mut tcp_close_count = 0u64;
        let mut block_io_count = 0u64;
        let mut window_events = 0u64;
        let mut last_flush = Instant::now();
        let mut last_batch = BatchMetrics::default();

        loop {
            let mut drained_any = false;
            for _ in 0..512 {
                match rx.try_recv() {
                    Ok(ev) => {
                        drained_any = true;
                        window_events += 1;
                        self.processed.fetch_add(1, Ordering::Relaxed);
                        match ev.kind {
                            EVENT_TCP_RETRANSMIT => tcp_retransmits += 1,
                            EVENT_TCP_CONNECT_LATENCY => {
                                tcp_connect_count += 1;
                                let _ = tcp_connect_hist.record(ev.latency_ns.max(1));
                            }
                            EVENT_TCP_CLOSE_DURATION => tcp_close_count += 1,
                            EVENT_BLOCK_IO_LATENCY => {
                                block_io_count += 1;
                                let _ = block_io_hist.record(ev.latency_ns.max(1));
                            }
                            _ => {}
                        }
                    }
                    Err(_) => break,
                }
            }

            let should_stop = self.stop.load(Ordering::Acquire) && rx.is_empty();
            if last_flush.elapsed() >= self.cfg.flush_interval || (should_stop && window_events > 0)
            {
                if window_events > 0 {
                    if let Some(delay) = self.cfg.export_throttle {
                        tokio::time::sleep(delay).await;
                    }
                    let batch = BatchMetrics {
                        events_processed: window_events,
                        dropped_events: self.dropped.load(Ordering::Relaxed),
                        tcp_retransmits,
                        tcp_connect_count,
                        tcp_connect_p50_us: if tcp_connect_hist.len() > 0 {
                            tcp_connect_hist.value_at_quantile(0.50) as f64 / 1000.0
                        } else {
                            0.0
                        },
                        tcp_connect_p99_us: if tcp_connect_hist.len() > 0 {
                            tcp_connect_hist.value_at_quantile(0.99) as f64 / 1000.0
                        } else {
                            0.0
                        },
                        tcp_close_count,
                        block_io_count,
                        block_io_p50_us: if block_io_hist.len() > 0 {
                            block_io_hist.value_at_quantile(0.50) as f64 / 1000.0
                        } else {
                            0.0
                        },
                        block_io_p99_us: if block_io_hist.len() > 0 {
                            block_io_hist.value_at_quantile(0.99) as f64 / 1000.0
                        } else {
                            0.0
                        },
                    };
                    if let Ok(out) = exporter.export(&batch).await {
                        self.batches_exported.fetch_add(1, Ordering::Relaxed);
                        if out.sent_via_otlp {
                            self.otlp_successes.fetch_add(1, Ordering::Relaxed);
                        }
                        if out.fell_back_to_jsonl {
                            self.jsonl_fallbacks.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    last_batch = batch;
                    window_events = 0;
                    tcp_retransmits = 0;
                    tcp_connect_count = 0;
                    tcp_close_count = 0;
                    block_io_count = 0;
                    tcp_connect_hist.reset();
                    block_io_hist.reset();
                }
                last_flush = Instant::now();
            }

            if should_stop {
                break;
            }
            if !drained_any {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }

        self.stats_snapshot(last_batch)
    }
}
