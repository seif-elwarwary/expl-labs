use crate::pipeline::BatchMetrics;
use anyhow::Result;
use serde_json::json;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct ExportOutcome {
    pub sent_via_otlp: bool,
    pub fell_back_to_jsonl: bool,
    pub bytes_written: usize,
}

/// Exports aggregated kernel telemetry batches in OpenTelemetry OTLP/HTTP JSON format
/// (compatible with OpenObserve `/api/default/v1/metrics`), automatically falling back
/// to a local JSONL spool file when the upstream collector is unavailable or throttled.
pub struct OtlpExporter {
    endpoint: Option<String>,
    jsonl_path: PathBuf,
    client: reqwest::Client,
}

impl OtlpExporter {
    pub fn new(endpoint: Option<String>, jsonl_path: PathBuf) -> Result<Self> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_millis(250))
            .build()?;
        Ok(Self {
            endpoint,
            jsonl_path,
            client,
        })
    }

    pub fn build_otlp_payload(batch: &BatchMetrics) -> serde_json::Value {
        let ts_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos().to_string())
            .unwrap_or_else(|_| "0".into());

        json!({
            "resourceMetrics": [{
                "resource": {
                    "attributes": [
                        { "key": "service.name", "value": { "stringValue": "lab06-ebpf-tracer" } },
                        { "key": "telemetry.sdk.language", "value": { "stringValue": "rust" } }
                    ]
                },
                "scopeMetrics": [{
                    "scope": { "name": "aya.kernel.probes", "version": "0.1.0" },
                    "metrics": [
                        {
                            "name": "kernel.tcp.retransmits.total",
                            "sum": {
                                "dataPoints": [{ "timeUnixNano": ts_ns, "asInt": batch.tcp_retransmits }]
                            }
                        },
                        {
                            "name": "kernel.tcp.connect.latency.p99_us",
                            "gauge": {
                                "dataPoints": [{ "timeUnixNano": ts_ns, "asDouble": batch.tcp_connect_p99_us }]
                            }
                        },
                        {
                            "name": "kernel.block.io.latency.p99_us",
                            "gauge": {
                                "dataPoints": [{ "timeUnixNano": ts_ns, "asDouble": batch.block_io_p99_us }]
                            }
                        },
                        {
                            "name": "tracer.events.dropped",
                            "sum": {
                                "dataPoints": [{ "timeUnixNano": ts_ns, "asInt": batch.dropped_events }]
                            }
                        }
                    ]
                }]
            }]
        })
    }

    pub async fn export(&self, batch: &BatchMetrics) -> Result<ExportOutcome> {
        let payload = Self::build_otlp_payload(batch);
        let serialized = serde_json::to_string(&payload)?;

        if let Some(url) = &self.endpoint {
            if let Ok(resp) = self
                .client
                .post(url)
                .header("content-type", "application/json")
                .body(serialized.clone())
                .send()
                .await
            {
                if resp.status().is_success() {
                    return Ok(ExportOutcome {
                        sent_via_otlp: true,
                        fell_back_to_jsonl: false,
                        bytes_written: serialized.len(),
                    });
                }
            }
        }

        // Local JSONL fallback ensures zero telemetry loss during OpenObserve blips.
        let mut f: File = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.jsonl_path)?;
        writeln!(f, "{serialized}")?;
        Ok(ExportOutcome {
            sent_via_otlp: false,
            fell_back_to_jsonl: true,
            bytes_written: serialized.len() + 1,
        })
    }
}
