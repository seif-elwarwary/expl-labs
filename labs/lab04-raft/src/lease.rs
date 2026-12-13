use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LeaseCommand {
    AcquireLease {
        req_id: u64,
        key: String,
        holder: String,
        /// Lease TTL in logical ticks starting from `issued_at_tick`.
        ttl_ticks: u64,
        /// Logical tick at which the command was proposed.
        issued_at_tick: u64,
    },
    ReleaseLease {
        req_id: u64,
        key: String,
        holder: String,
        fencing_token: u64,
    },
    Noop,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaseOutcome {
    pub req_id: u64,
    pub granted: bool,
    pub fencing_token: u64,
    pub current_holder: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ActiveLease {
    holder: String,
    fencing_token: u64,
    expires_at_tick: u64,
}

/// Deterministic replicated state machine implementing fenced leases:
/// `AcquireLease(key, ttl) -> (granted, fencing_token)`.
/// Every newly granted lease receives a strictly increasing `fencing_token`.
#[derive(Debug, Default, Clone)]
pub struct LeaseStateMachine {
    leases: HashMap<String, ActiveLease>,
    next_fencing_token: u64,
    applied_log: Vec<(u64, LeaseCommand, LeaseOutcome)>,
    last_granted_token: u64,
}

impl LeaseStateMachine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn apply(&mut self, index: u64, cmd: &LeaseCommand) -> LeaseOutcome {
        let outcome = match cmd {
            LeaseCommand::AcquireLease {
                req_id,
                key,
                holder,
                ttl_ticks,
                issued_at_tick,
            } => {
                let is_free_or_expired = match self.leases.get(key) {
                    None => true,
                    Some(active) => {
                        *issued_at_tick >= active.expires_at_tick || active.holder == *holder
                    }
                };

                if is_free_or_expired {
                    self.next_fencing_token += 1;
                    let token = self.next_fencing_token;
                    assert!(
                        token > self.last_granted_token,
                        "fencing token must be strictly monotonic"
                    );
                    self.last_granted_token = token;
                    self.leases.insert(
                        key.clone(),
                        ActiveLease {
                            holder: holder.clone(),
                            fencing_token: token,
                            expires_at_tick: issued_at_tick.saturating_add(*ttl_ticks),
                        },
                    );
                    LeaseOutcome {
                        req_id: *req_id,
                        granted: true,
                        fencing_token: token,
                        current_holder: Some(holder.clone()),
                    }
                } else {
                    let active = self.leases.get(key).unwrap();
                    LeaseOutcome {
                        req_id: *req_id,
                        granted: false,
                        fencing_token: active.fencing_token,
                        current_holder: Some(active.holder.clone()),
                    }
                }
            }
            LeaseCommand::ReleaseLease {
                req_id,
                key,
                holder,
                fencing_token,
            } => {
                let removed = match self.leases.get(key) {
                    Some(active)
                        if active.holder == *holder && active.fencing_token == *fencing_token =>
                    {
                        self.leases.remove(key);
                        true
                    }
                    _ => false,
                };
                LeaseOutcome {
                    req_id: *req_id,
                    granted: removed,
                    fencing_token: *fencing_token,
                    current_holder: self.leases.get(key).map(|a| a.holder.clone()),
                }
            }
            LeaseCommand::Noop => LeaseOutcome {
                req_id: 0,
                granted: true,
                fencing_token: self.next_fencing_token,
                current_holder: None,
            },
        };

        self.applied_log.push((index, cmd.clone(), outcome.clone()));
        outcome
    }

    pub fn applied_history(&self) -> &[(u64, LeaseCommand, LeaseOutcome)] {
        &self.applied_log
    }

    pub fn last_fencing_token(&self) -> u64 {
        self.last_granted_token
    }

    pub fn active_holder(&self, key: &str, now_tick: u64) -> Option<(&str, u64)> {
        self.leases.get(key).and_then(|a| {
            if now_tick < a.expires_at_tick {
                Some((a.holder.as_str(), a.fencing_token))
            } else {
                None
            }
        })
    }
}
