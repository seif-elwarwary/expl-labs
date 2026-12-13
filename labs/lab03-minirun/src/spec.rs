use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkloadSpec {
    pub name: String,
    pub cmd: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default = "default_hostname")]
    pub hostname: String,
    /// Hard memory ceiling in bytes (`memory.max`).
    #[serde(default)]
    pub memory_max: Option<u64>,
    /// CPU CFS quota in `"<quota_us> <period_us>"` format (e.g., `"20000 100000"` = 20% of 1 CPU).
    #[serde(default)]
    pub cpu_max: Option<String>,
    /// Maximum processes/threads (`pids.max`).
    #[serde(default = "default_pids_max")]
    pub pids_max: Option<u64>,
    /// Syscall names to deny via seccomp BPF (returns EPERM).
    #[serde(default = "default_blocked_syscalls")]
    pub blocked_syscalls: Vec<String>,
    /// Initial exponential restart backoff in milliseconds.
    #[serde(default = "default_backoff_ms")]
    pub restart_backoff_ms: u64,
    /// Maximum restart attempts (0 = run once, do not restart).
    #[serde(default)]
    pub max_restarts: u32,
    /// Graceful SIGTERM wait before escalating to `cgroup.kill` / `SIGKILL`.
    #[serde(default = "default_grace_ms")]
    pub grace_period_ms: u64,
    /// Whether to allocate a PTY via `openpty` instead of pipes for child stdout/stderr.
    #[serde(default)]
    pub use_pty: bool,
    /// Watchdog poll interval in milliseconds.
    #[serde(default = "default_poll_ms")]
    pub watchdog_interval_ms: u64,
}

fn default_hostname() -> String {
    "minirun-container".to_string()
}

fn default_pids_max() -> Option<u64> {
    Some(64)
}

fn default_blocked_syscalls() -> Vec<String> {
    vec![
        "reboot".into(),
        "mount".into(),
        "umount2".into(),
        "ptrace".into(),
        "kexec_load".into(),
        "init_module".into(),
    ]
}

fn default_backoff_ms() -> u64 {
    200
}

fn default_grace_ms() -> u64 {
    500
}

fn default_poll_ms() -> u64 {
    200
}

impl WorkloadSpec {
    pub fn from_toml_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading workload spec {}", path.display()))?;
        Self::from_toml_str(&raw)
    }

    pub fn from_toml_str(raw: &str) -> Result<Self> {
        let spec: Self = toml::from_str(raw).context("parsing workload TOML spec")?;
        anyhow::ensure!(!spec.name.is_empty(), "spec.name must not be empty");
        anyhow::ensure!(!spec.cmd.is_empty(), "spec.cmd must not be empty");
        Ok(spec)
    }

    /// Compute capped exponential backoff for restart attempt `attempt` (0-indexed).
    pub fn backoff_for_attempt(&self, attempt: u32) -> std::time::Duration {
        let shift = attempt.min(6);
        let ms = self
            .restart_backoff_ms
            .saturating_mul(1u64 << shift)
            .min(10_000);
        std::time::Duration::from_millis(ms)
    }
}
