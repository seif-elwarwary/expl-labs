use lab06_ebpf_tracer::{
    KernelEvent, OtlpExporter, PipelineConfig, TelemetryPipeline, TracerSession,
    EVENT_BLOCK_IO_LATENCY, EVENT_TCP_CONNECT_LATENCY, EVENT_TCP_RETRANSMIT,
};
use std::sync::atomic::Ordering;
use std::time::Duration;
use tempfile::TempDir;

#[tokio::test]
async fn bounded_pipeline_sheds_flood_and_falls_back_to_jsonl() {
    let tmp = TempDir::new().unwrap();
    let cfg = PipelineConfig {
        channel_capacity: 64,
        flush_interval: Duration::from_millis(30),
        export_throttle: Some(Duration::from_millis(20)),
    };
    let pipeline = TelemetryPipeline::new(cfg);
    let producer = pipeline.producer();
    let stop = pipeline.stop_handle();
    let jsonl = tmp.path().join("out.jsonl");
    let exporter = OtlpExporter::new(None, jsonl.clone()).unwrap();
    let task = tokio::spawn(pipeline.run_consumer(exporter));

    for i in 0..5_000u64 {
        let mut ev = KernelEvent::zeroed();
        ev.kind = match i % 3 {
            0 => EVENT_TCP_RETRANSMIT,
            1 => EVENT_TCP_CONNECT_LATENCY,
            _ => EVENT_BLOCK_IO_LATENCY,
        };
        ev.latency_ns = 50_000;
        producer.try_submit(ev);
    }

    tokio::time::sleep(Duration::from_millis(80)).await;
    stop.store(true, Ordering::Release);
    let stats = task.await.unwrap();
    assert_eq!(stats.submitted, 5_000);
    assert!(stats.dropped_events > 0);
    assert!(stats.jsonl_fallbacks >= 1);
    assert!(jsonl.exists());
}

#[tokio::test]
async fn session_attaches_and_detaches_cleanly() {
    let tmp = TempDir::new().unwrap();
    let pipeline = TelemetryPipeline::new(PipelineConfig::default());
    let producer = pipeline.producer();
    let stop = pipeline.stop_handle();
    let exporter = OtlpExporter::new(None, tmp.path().join("detach.jsonl")).unwrap();
    let session = TracerSession::attach(None, producer, stop).unwrap();
    assert!(session.active_link_count() > 0);
    let task = tokio::spawn(pipeline.run_consumer(exporter));
    tokio::time::sleep(Duration::from_millis(40)).await;
    assert_eq!(session.detach(), 0);
    let _ = task.await.unwrap();
}
