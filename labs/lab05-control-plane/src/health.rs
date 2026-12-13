use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::time::timeout;

#[derive(Debug, Clone)]
pub struct ProbeResult {
    pub healthy: bool,
    pub status_code: u16,
    pub body: String,
}

/// Lightweight raw HTTP/1.1 health prober (`GET <path>`) with strict timeout.
pub async fn probe_http_health(port: u16, path: &str, probe_timeout: Duration) -> ProbeResult {
    let addr = format!("127.0.0.1:{port}");
    let Ok(Ok(mut stream)) = timeout(probe_timeout, TcpStream::connect(&addr)).await else {
        return ProbeResult {
            healthy: false,
            status_code: 0,
            body: "connect_error".into(),
        };
    };

    let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    if timeout(probe_timeout, stream.write_all(req.as_bytes()))
        .await
        .is_err()
    {
        return ProbeResult {
            healthy: false,
            status_code: 0,
            body: "write_error".into(),
        };
    }

    let mut resp = Vec::new();
    let _ = timeout(probe_timeout, stream.read_to_end(&mut resp)).await;
    let text = String::from_utf8_lossy(&resp).to_string();
    let status_code = text
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(0);

    let body = text
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.trim().to_string())
        .unwrap_or_default();

    ProbeResult {
        healthy: (200..300).contains(&status_code),
        status_code,
        body,
    }
}

/// Bounded exponential backoff calculator preventing flapping fork-bombs.
#[derive(Debug, Clone)]
pub struct BackoffTracker {
    pub base_ms: u64,
    pub max_ms: u64,
}

impl BackoffTracker {
    pub fn new(base_ms: u64, max_ms: u64) -> Self {
        Self { base_ms, max_ms }
    }

    pub fn delay_ms(&self, consecutive_failures: u32) -> u64 {
        if consecutive_failures == 0 {
            return 0;
        }
        let exp = (consecutive_failures - 1).min(10);
        self.base_ms.saturating_mul(1u64 << exp).min(self.max_ms)
    }
}
