use crate::state::{ClusterState, InstanceRecord, RolloutStatus};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RolloutStep {
    /// Cluster already matches desired spec cleanly.
    Converged,
    /// Waiting for an already-spawned canary/new instance to pass readiness or hit failure threshold.
    WaitForReadiness { instance_id: String },
    /// Spawn a new instance of `version` (either scale-up or rolling surge).
    Spawn { version: String },
    /// Drain & stop an outdated or excess instance.
    DrainAndStop { instance_id: String, reason: String },
    /// Bad canary detected: rollback spec to `restored_version` and purge broken instances.
    Rollback {
        failed_version: String,
        restored_version: String,
        remove_ids: Vec<String>,
    },
}

/// Pure, deterministic rollout planner computing the next safe transition
/// respecting `max_surge`, `max_unavailable`, and canary failure thresholds.
pub fn plan_next_step(state: &ClusterState) -> RolloutStep {
    let desired_ver = &state.spec.version;
    let desired_replicas = state.spec.replicas;
    let max_total = desired_replicas + state.spec.max_surge.max(1);
    let min_available = desired_replicas.saturating_sub(state.spec.max_unavailable);

    let mut desired_ready: Vec<&InstanceRecord> = Vec::new();
    let mut desired_unready: Vec<&InstanceRecord> = Vec::new();
    let mut old_instances: Vec<&InstanceRecord> = Vec::new();

    for inst in state.instances.values() {
        if &inst.version == desired_ver {
            if inst.ready {
                desired_ready.push(inst);
            } else {
                desired_unready.push(inst);
            }
        } else {
            old_instances.push(inst);
        }
    }

    // 1. Check if a canary of the new version has exceeded failure threshold -> Auto-Rollback!
    if let Some(prev_ver) = &state.spec.previous_stable_version {
        if prev_ver != desired_ver {
            let failed_new: Vec<String> = desired_unready
                .iter()
                .filter(|i| i.consecutive_failures >= state.spec.failure_threshold)
                .map(|i| i.id.clone())
                .collect();
            if !failed_new.is_empty() && !old_instances.is_empty() {
                let all_new_ids: Vec<String> = state
                    .instances
                    .values()
                    .filter(|i| &i.version == desired_ver)
                    .map(|i| i.id.clone())
                    .collect();
                return RolloutStep::Rollback {
                    failed_version: desired_ver.clone(),
                    restored_version: prev_ver.clone(),
                    remove_ids: all_new_ids,
                };
            }
        }
    }

    let total_ready = desired_ready.len() + old_instances.iter().filter(|i| i.ready).count();
    let total_count = state.instances.len();

    // 2. If there are old-version instances to replace:
    if !old_instances.is_empty() {
        // If we have enough ready desired instances (or surge capacity is full & we can safely drain an old one)
        if desired_ready.len() >= desired_replicas
            || (total_ready > min_available && !desired_ready.is_empty() && total_count > desired_replicas)
        {
            return RolloutStep::DrainAndStop {
                instance_id: old_instances[0].id.clone(),
                reason: "rolling-upgrade-drain-old".into(),
            };
        }

        // Wait if a new canary is currently booting and has not yet passed readiness
        if !desired_unready.is_empty() {
            return RolloutStep::WaitForReadiness {
                instance_id: desired_unready[0].id.clone(),
            };
        }

        // Otherwise surge a new-version instance up to max_total
        if total_count < max_total {
            return RolloutStep::Spawn {
                version: desired_ver.clone(),
            };
        }

        return RolloutStep::DrainAndStop {
            instance_id: old_instances[0].id.clone(),
            reason: "rolling-upgrade-free-slot".into(),
        };
    }

    // 3. No old instances remain; converge exact replica count on desired version.
    if total_count < desired_replicas {
        return RolloutStep::Spawn {
            version: desired_ver.clone(),
        };
    }
    if total_count > desired_replicas {
        // Prefer removing an unready instance first, otherwise the newest surplus instance
        let victim = desired_unready
            .first()
            .or_else(|| desired_ready.last())
            .unwrap();
        return RolloutStep::DrainAndStop {
            instance_id: victim.id.clone(),
            reason: "scale-down-excess".into(),
        };
    }

    if let Some(unready) = desired_unready.first() {
        if unready.consecutive_failures >= state.spec.failure_threshold {
            return RolloutStep::DrainAndStop {
                instance_id: unready.id.clone(),
                reason: "unhealthy-liveness-replace".into(),
            };
        }
        return RolloutStep::WaitForReadiness {
            instance_id: unready.id.clone(),
        };
    }

    // Keep RolloutStatus synchronized
    let _ = RolloutStatus::Stable;
    RolloutStep::Converged
}
