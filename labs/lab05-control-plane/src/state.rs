use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceSpec {
    pub service_name: String,
    pub replicas: usize,
    pub version: String,
    #[serde(default)]
    pub previous_stable_version: Option<String>,
    #[serde(default = "default_one")]
    pub max_surge: usize,
    #[serde(default = "default_one")]
    pub max_unavailable: usize,
    #[serde(default = "default_health_path")]
    pub health_path: String,
    #[serde(default = "default_failure_threshold")]
    pub failure_threshold: u32,
    #[serde(default = "default_backoff_base")]
    pub backoff_base_ms: u64,
    #[serde(default = "default_backoff_max")]
    pub backoff_max_ms: u64,
}

fn default_one() -> usize {
    1
}
fn default_health_path() -> String {
    "/health/ready".into()
}
fn default_failure_threshold() -> u32 {
    3
}
fn default_backoff_base() -> u64 {
    100
}
fn default_backoff_max() -> u64 {
    3_200
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstanceRecord {
    pub id: String,
    pub pid: u32,
    pub port: u16,
    pub version: String,
    pub ready: bool,
    pub consecutive_failures: u32,
    pub started_at_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RolloutStatus {
    Stable,
    InProgress {
        from_version: String,
        to_version: String,
    },
    RolledBack {
        failed_version: String,
        restored_version: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterState {
    pub generation: u64,
    pub fencing_epoch: u64,
    pub leader_id: String,
    pub spec: ServiceSpec,
    pub instances: BTreeMap<String, InstanceRecord>,
    pub rollout_status: RolloutStatus,
    pub next_instance_seq: u64,
    pub total_restarts: u64,
    pub consecutive_crash_restarts: u32,
    pub next_spawn_allowed_ms: u64,
}

impl ClusterState {
    pub fn new(spec: ServiceSpec, leader_id: String) -> Self {
        Self {
            generation: 1,
            fencing_epoch: 1,
            leader_id,
            spec,
            instances: BTreeMap::new(),
            rollout_status: RolloutStatus::Stable,
            next_instance_seq: 1,
            total_restarts: 0,
            consecutive_crash_restarts: 0,
            next_spawn_allowed_ms: 0,
        }
    }
}

/// Crash-safe control-plane state store using atomic write -> fsync -> rename -> dir fsync.
pub struct StateStore {
    dir: PathBuf,
    manifest_path: PathBuf,
}

impl StateStore {
    pub fn new<P: AsRef<Path>>(dir: P) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        let manifest_path = dir.join("cluster_state.json");
        Ok(Self { dir, manifest_path })
    }

    pub fn exists(&self) -> bool {
        self.manifest_path.exists()
    }

    pub fn load(&self) -> Result<ClusterState> {
        let raw = fs::read_to_string(&self.manifest_path)
            .with_context(|| format!("reading {}", self.manifest_path.display()))?;
        let state: ClusterState = serde_json::from_str(&raw)?;
        Ok(state)
    }

    /// Atomically persist cluster state with file + parent directory `fsync`.
    pub fn save_atomic(&self, state: &ClusterState) -> Result<()> {
        let tmp_path = self.dir.join("cluster_state.json.tmp");
        let bytes = serde_json::to_vec_pretty(state)?;
        {
            let mut f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(&tmp_path)?;
            f.write_all(&bytes)?;
            f.sync_all()?;
        }
        fs::rename(&tmp_path, &self.manifest_path)?;
        let dir_fd = File::open(&self.dir)?;
        dir_fd.sync_all()?;
        Ok(())
    }

    /// Acquire/bump the fenced controller lease epoch when a controller takes ownership.
    pub fn acquire_fenced_lease(&self, state: &mut ClusterState, leader_id: &str) -> Result<u64> {
        state.fencing_epoch += 1;
        state.leader_id = leader_id.to_string();
        self.save_atomic(state)?;
        Ok(state.fencing_epoch)
    }
}

pub fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}
