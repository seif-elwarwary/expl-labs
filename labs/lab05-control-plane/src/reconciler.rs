use crate::driver::WorkloadDriver;
use crate::health::{probe_http_health, BackoffTracker};
use crate::rollout::{plan_next_step, RolloutStep};
use crate::state::{now_millis, ClusterState, InstanceRecord, RolloutStatus, ServiceSpec, StateStore};
use anyhow::Result;
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReconcileAction {
    NoOp,
    Spawned { id: String, version: String, port: u16 },
    Drained { id: String, reason: String },
    RolledBack { failed_version: String, restored_version: String },
    WaitingReadiness { id: String },
    BackoffWait { wait_ms: u64 },
}

pub struct Reconciler {
    store: StateStore,
    driver: Arc<dyn WorkloadDriver>,
    pub state: ClusterState,
    pub probe_timeout: Duration,
    pub drain_grace: Duration,
}

impl Reconciler {
    /// Boot or recover the controller from `store`. If prior state exists (e.g., after
    /// controller SIGKILL), loads the atomic manifest and acquires a higher fencing epoch.
    pub fn open_or_init(
        store: StateStore,
        driver: Arc<dyn WorkloadDriver>,
        desired_spec: ServiceSpec,
        leader_id: &str,
    ) -> Result<Self> {
        let mut state = if store.exists() {
            let mut loaded = store.load()?;
            // Update spec if desired version or replicas changed, preserving previous stable version.
            if loaded.spec.version != desired_spec.version {
                let prev = if loaded.rollout_status == RolloutStatus::Stable {
                    Some(loaded.spec.version.clone())
                } else {
                    loaded.spec.previous_stable_version.clone()
                };
                loaded.generation += 1;
                loaded.rollout_status = RolloutStatus::InProgress {
                    from_version: loaded.spec.version.clone(),
                    to_version: desired_spec.version.clone(),
                };
                loaded.spec = desired_spec;
                if loaded.spec.previous_stable_version.is_none() {
                    loaded.spec.previous_stable_version = prev;
                }
            } else if loaded.spec.replicas != desired_spec.replicas {
                loaded.generation += 1;
                loaded.spec.replicas = desired_spec.replicas;
            }
            loaded
        } else {
            ClusterState::new(desired_spec, leader_id.to_string())
        };

        store.acquire_fenced_lease(&mut state, leader_id)?;

        Ok(Self {
            store,
            driver,
            state,
            probe_timeout: Duration::from_millis(120),
            drain_grace: Duration::from_millis(150),
        })
    }

    pub fn update_spec(&mut self, new_spec: ServiceSpec) -> Result<()> {
        if new_spec.version != self.state.spec.version {
            let prev = Some(self.state.spec.version.clone());
            self.state.rollout_status = RolloutStatus::InProgress {
                from_version: self.state.spec.version.clone(),
                to_version: new_spec.version.clone(),
            };
            self.state.spec = new_spec;
            if self.state.spec.previous_stable_version.is_none() {
                self.state.spec.previous_stable_version = prev;
            }
            self.state.generation += 1;
        } else {
            self.state.spec = new_spec;
            self.state.generation += 1;
        }
        self.store.save_atomic(&self.state)
    }

    /// Return ports of all currently healthy ready instances for traffic routing.
    pub fn ready_ports(&self) -> Vec<(String, u16, String)> {
        self.state
            .instances
            .values()
            .filter(|i| i.ready)
            .map(|i| (i.id.clone(), i.port, i.version.clone()))
            .collect()
    }

    /// Level-triggered Observe -> Diff -> Act reconciliation tick.
    /// Strictly idempotent: calling on a converged cluster executes zero mutations and returns `NoOp`.
    pub async fn reconcile_once(&mut self) -> Result<ReconcileAction> {
        // 1. OBSERVE: Check OS liveness and HTTP readiness of every tracked instance.
        let mut dead_ids = Vec::new();
        let ids: Vec<String> = self.state.instances.keys().cloned().collect();
        let mut state_dirty = false;

        for id in ids {
            let inst = self.state.instances.get(&id).unwrap().clone();
            if !self.driver.is_alive(inst.pid) {
                dead_ids.push(id);
                continue;
            }
            let probe = probe_http_health(
                inst.port,
                &self.state.spec.health_path,
                self.probe_timeout,
            )
            .await;

            let entry = self.state.instances.get_mut(&id).unwrap();
            if probe.healthy {
                if !entry.ready || entry.consecutive_failures != 0 {
                    entry.ready = true;
                    entry.consecutive_failures = 0;
                    state_dirty = true;
                }
            } else {
                entry.ready = false;
                entry.consecutive_failures = entry.consecutive_failures.saturating_add(1);
                state_dirty = true;
            }
        }

        if !dead_ids.is_empty() {
            let now = now_millis();
            for id in dead_ids {
                if let Some(dead) = self.state.instances.remove(&id) {
                    // Only count as crash-loop flapping if process died within 2s of startup.
                    if now.saturating_sub(dead.started_at_ms) < 2_000 {
                        self.state.consecutive_crash_restarts += 1;
                        let tracker = BackoffTracker::new(
                            self.state.spec.backoff_base_ms,
                            self.state.spec.backoff_max_ms,
                        );
                        let delay = tracker.delay_ms(self.state.consecutive_crash_restarts);
                        self.state.next_spawn_allowed_ms = now + delay;
                    }
                    self.state.total_restarts += 1;
                }
            }
            state_dirty = true;
        }

        // 2. DIFF: Plan next rollout or scaling step.
        let step = plan_next_step(&self.state);

        // 3. ACT: Execute single bounded mutation and atomically persist state.
        let action = match step {
            RolloutStep::Converged => {
                if matches!(self.state.rollout_status, RolloutStatus::InProgress { .. }) {
                    self.state.rollout_status = RolloutStatus::Stable;
                    self.state.spec.previous_stable_version = Some(self.state.spec.version.clone());
                    self.state.consecutive_crash_restarts = 0;
                    state_dirty = true;
                }
                if state_dirty {
                    self.store.save_atomic(&self.state)?;
                }
                ReconcileAction::NoOp
            }
            RolloutStep::WaitForReadiness { instance_id } => {
                if state_dirty {
                    self.store.save_atomic(&self.state)?;
                }
                ReconcileAction::WaitingReadiness { id: instance_id }
            }
            RolloutStep::Spawn { version } => {
                let now = now_millis();
                if now < self.state.next_spawn_allowed_ms {
                    if state_dirty {
                        self.store.save_atomic(&self.state)?;
                    }
                    return Ok(ReconcileAction::BackoffWait {
                        wait_ms: self.state.next_spawn_allowed_ms - now,
                    });
                }
                let seq = self.state.next_instance_seq;
                self.state.next_instance_seq += 1;
                let id = format!("{}-{}-{seq}", self.state.spec.service_name, version);
                let spawned = self.driver.spawn(&id, &version)?;
                self.state.instances.insert(
                    id.clone(),
                    InstanceRecord {
                        id: id.clone(),
                        pid: spawned.pid,
                        port: spawned.port,
                        version: version.clone(),
                        ready: false,
                        consecutive_failures: 0,
                        started_at_ms: now_millis(),
                    },
                );
                self.store.save_atomic(&self.state)?;
                ReconcileAction::Spawned {
                    id,
                    version,
                    port: spawned.port,
                }
            }
            RolloutStep::DrainAndStop {
                instance_id,
                reason,
            } => {
                if let Some(inst) = self.state.instances.remove(&instance_id) {
                    self.driver.stop_graceful(inst.pid, self.drain_grace)?;
                }
                self.store.save_atomic(&self.state)?;
                ReconcileAction::Drained {
                    id: instance_id,
                    reason,
                }
            }
            RolloutStep::Rollback {
                failed_version,
                restored_version,
                remove_ids,
            } => {
                for id in remove_ids {
                    if let Some(inst) = self.state.instances.remove(&id) {
                        self.driver.stop_graceful(inst.pid, self.drain_grace)?;
                    }
                }
                self.state.spec.version = restored_version.clone();
                self.state.rollout_status = RolloutStatus::RolledBack {
                    failed_version: failed_version.clone(),
                    restored_version: restored_version.clone(),
                };
                self.store.save_atomic(&self.state)?;
                ReconcileAction::RolledBack {
                    failed_version,
                    restored_version,
                }
            }
        };

        Ok(action)
    }

    /// Cleanly terminate all managed worker processes (for teardown).
    pub fn shutdown_all_workers(&mut self) -> Result<()> {
        let all: Vec<InstanceRecord> = self.state.instances.values().cloned().collect();
        for inst in all {
            let _ = self.driver.stop_graceful(inst.pid, self.drain_grace);
        }
        self.state.instances.clear();
        self.store.save_atomic(&self.state)?;
        Ok(())
    }
}
