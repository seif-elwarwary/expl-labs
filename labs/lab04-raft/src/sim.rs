use crate::lease::{LeaseCommand, LeaseOutcome, LeaseStateMachine};
use crate::raft::{Action, Event, LogEntry, Message, NodeId, RaftNode, Role};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Debug, Clone)]
pub struct FaultProfile {
    pub drop_prob: f64,
    pub dup_prob: f64,
    pub min_delay: u64,
    pub max_delay: u64,
}

impl Default for FaultProfile {
    fn default() -> Self {
        Self {
            drop_prob: 0.12,
            dup_prob: 0.08,
            min_delay: 1,
            max_delay: 5,
        }
    }
}

#[derive(Debug, Clone)]
struct InFlight {
    deliver_at: u64,
    from: NodeId,
    to: NodeId,
    msg: Message,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChaosReport {
    pub seeds_run: usize,
    pub total_ticks: u64,
    pub total_elections_observed: usize,
    pub total_commands_committed: usize,
    pub invariant_violations: usize,
    pub liveness_recoveries: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct StaleLeaderReport {
    pub old_leader: NodeId,
    pub new_leader: NodeId,
    pub stale_proposals_rejected_or_overwritten: usize,
    pub new_leader_leases_granted: usize,
    pub fencing_tokens: Vec<u64>,
    pub strictly_monotonic: bool,
}

pub struct SimCluster {
    pub nodes: BTreeMap<NodeId, RaftNode>,
    pub state_machines: BTreeMap<NodeId, LeaseStateMachine>,
    pub crashed: HashSet<NodeId>,
    /// Directed blocked links `(from, to)` enabling both symmetric and asymmetric partitions.
    pub blocked_links: HashSet<(NodeId, NodeId)>,
    pub tick: u64,
    pub fault: FaultProfile,
    rng: StdRng,
    in_flight: Vec<InFlight>,
    /// Historical map `term -> leader_id` asserting Election Safety across all ticks.
    leaders_by_term: HashMap<u64, NodeId>,
    /// Global committed log `index -> LogEntry` asserting State Machine Safety.
    committed_by_index: HashMap<u64, LogEntry>,
    pub applied_outcomes: Vec<(NodeId, u64, LeaseOutcome)>,
    pub rejected_proposals: usize,
}

impl SimCluster {
    pub fn new(node_count: u64, seed: u64, fault: FaultProfile) -> Self {
        let mut nodes = BTreeMap::new();
        let mut state_machines = BTreeMap::new();
        for id in 1..=node_count {
            let peers: Vec<NodeId> = (1..=node_count).filter(|&p| p != id).collect();
            nodes.insert(id, RaftNode::new(id, peers, seed.wrapping_add(id * 97)));
            state_machines.insert(id, LeaseStateMachine::new());
        }
        Self {
            nodes,
            state_machines,
            crashed: HashSet::new(),
            blocked_links: HashSet::new(),
            tick: 0,
            fault,
            rng: StdRng::seed_from_u64(seed),
            in_flight: Vec::new(),
            leaders_by_term: HashMap::new(),
            committed_by_index: HashMap::new(),
            applied_outcomes: Vec::new(),
            rejected_proposals: 0,
        }
    }

    pub fn isolate_symmetric(&mut self, isolated: NodeId) {
        let ids: Vec<NodeId> = self.nodes.keys().copied().collect();
        for other in ids {
            if other != isolated {
                self.blocked_links.insert((isolated, other));
                self.blocked_links.insert((other, isolated));
            }
        }
    }

    pub fn block_one_way(&mut self, from: NodeId, to: NodeId) {
        self.blocked_links.insert((from, to));
    }

    pub fn heal_all(&mut self) {
        self.blocked_links.clear();
    }

    pub fn crash_node(&mut self, id: NodeId) {
        self.crashed.insert(id);
    }

    pub fn restart_node(&mut self, id: NodeId) {
        if self.crashed.remove(&id) {
            if let Some(n) = self.nodes.get_mut(&id) {
                n.restart();
            }
            // Rebuild volatile state machine from scratch on restart (Raft replays committed entries)
            self.state_machines.insert(id, LeaseStateMachine::new());
        }
    }

    pub fn current_leaders(&self) -> Vec<NodeId> {
        self.nodes
            .values()
            .filter(|n| !self.crashed.contains(&n.id) && n.role == Role::Leader)
            .map(|n| n.id)
            .collect()
    }

    pub fn propose_to(&mut self, target: NodeId, cmd: LeaseCommand) {
        if self.crashed.contains(&target) {
            return;
        }
        let actions = self
            .nodes
            .get_mut(&target)
            .unwrap()
            .step(Event::ClientPropose(cmd));
        self.process_actions(target, actions);
    }

    fn process_actions(&mut self, from: NodeId, actions: Vec<Action>) {
        for action in actions {
            match action {
                Action::Send { to, msg } => {
                    if self.blocked_links.contains(&(from, to)) {
                        continue;
                    }
                    if self.rng.gen_bool(self.fault.drop_prob) {
                        continue;
                    }
                    let delay = self
                        .rng
                        .gen_range(self.fault.min_delay..=self.fault.max_delay);
                    self.in_flight.push(InFlight {
                        deliver_at: self.tick + delay,
                        from,
                        to,
                        msg: msg.clone(),
                    });
                    if self.rng.gen_bool(self.fault.dup_prob) {
                        let extra = self
                            .rng
                            .gen_range(self.fault.min_delay..=self.fault.max_delay + 2);
                        self.in_flight.push(InFlight {
                            deliver_at: self.tick + extra,
                            from,
                            to,
                            msg,
                        });
                    }
                }
                Action::Apply(entry) => {
                    // State Machine Safety assertion on every apply!
                    if let Some(prev) = self.committed_by_index.get(&entry.index) {
                        assert_eq!(
                            prev, &entry,
                            "STATE MACHINE SAFETY VIOLATION at index {}: {:?} vs {:?}",
                            entry.index, prev, entry
                        );
                    } else {
                        self.committed_by_index.insert(entry.index, entry.clone());
                    }
                    let sm = self.state_machines.get_mut(&from).unwrap();
                    let outcome = sm.apply(entry.index, &entry.cmd);
                    self.applied_outcomes.push((from, entry.index, outcome));
                }
                Action::RejectProposal { .. } => {
                    self.rejected_proposals += 1;
                }
            }
        }
    }

    /// Advance the deterministic simulator by 1 logical tick and verify ALL Raft safety invariants.
    pub fn step_tick(&mut self) {
        self.tick += 1;

        // Deliver ready messages in randomized order to test message reordering.
        let mut ready = Vec::new();
        let mut remaining = Vec::new();
        for pkt in self.in_flight.drain(..) {
            if pkt.deliver_at <= self.tick {
                ready.push(pkt);
            } else {
                remaining.push(pkt);
            }
        }
        self.in_flight = remaining;

        // Deterministic Fisher-Yates shuffle on ready messages
        for i in (1..ready.len()).rev() {
            let j = self.rng.gen_range(0..=i);
            ready.swap(i, j);
        }

        for pkt in ready {
            if self.crashed.contains(&pkt.to) || self.blocked_links.contains(&(pkt.from, pkt.to)) {
                continue;
            }
            let actions = self
                .nodes
                .get_mut(&pkt.to)
                .unwrap()
                .step(Event::Message {
                    from: pkt.from,
                    msg: pkt.msg,
                });
            self.process_actions(pkt.to, actions);
        }

        // Tick all live nodes.
        let ids: Vec<NodeId> = self.nodes.keys().copied().collect();
        for id in ids {
            if self.crashed.contains(&id) {
                continue;
            }
            let actions = self.nodes.get_mut(&id).unwrap().step(Event::Tick);
            self.process_actions(id, actions);
        }

        self.assert_safety_invariants();
    }

    /// Asserted EVERY simulator tick:
    /// 1. Election Safety: at most one leader per term.
    /// 2. Log Matching: equal `(index, term)` implies identical prefix.
    /// 3. State Machine Safety: committed entries at identical index match identically.
    pub fn assert_safety_invariants(&mut self) {
        // 1. Election Safety
        for node in self.nodes.values() {
            if !self.crashed.contains(&node.id) && node.role == Role::Leader {
                if let Some(&prev_leader) = self.leaders_by_term.get(&node.current_term) {
                    assert_eq!(
                        prev_leader, node.id,
                        "ELECTION SAFETY VIOLATION in term {}: node {} and node {}",
                        node.current_term, prev_leader, node.id
                    );
                } else {
                    self.leaders_by_term.insert(node.current_term, node.id);
                }
            }
        }

        // 2. Log Matching
        let nodes: Vec<&RaftNode> = self.nodes.values().collect();
        for i in 0..nodes.len() {
            for j in (i + 1)..nodes.len() {
                let a = nodes[i];
                let b = nodes[j];
                let min_len = a.log.len().min(b.log.len());
                for idx in (1..min_len).rev() {
                    if a.log[idx].term == b.log[idx].term {
                        for p in 1..=idx {
                            assert_eq!(
                                a.log[p], b.log[p],
                                "LOG MATCHING VIOLATION between node {} and {} at idx {} (matched at {})",
                                a.id, b.id, p, idx
                            );
                        }
                        break;
                    }
                }
            }
        }

        // 3. State Machine Safety across committed prefixes
        for node in self.nodes.values() {
            for idx in 1..=node.commit_index {
                let entry = &node.log[idx as usize];
                if let Some(prev) = self.committed_by_index.get(&idx) {
                    assert_eq!(
                        prev, entry,
                        "COMMIT SAFETY VIOLATION on node {} at idx {}",
                        node.id, idx
                    );
                }
            }
        }
    }

    pub fn elections_observed(&self) -> usize {
        self.leaders_by_term.len()
    }

    pub fn committed_count(&self) -> usize {
        self.committed_by_index.len()
    }
}

/// Gate 1: Run `seeds` deterministic PRNG chaos simulations injecting message drops,
/// delays, duplicates, symmetric & asymmetric partitions, and leader crashes, then
/// verifying liveness recovery after heal.
pub fn run_chaos_matrix(seeds: usize) -> ChaosReport {
    let mut total_ticks = 0u64;
    let mut total_elections = 0usize;
    let mut total_committed = 0usize;
    let mut liveness_recoveries = 0usize;

    for seed in 1..=(seeds as u64) {
        let mut cluster = SimCluster::new(3, seed, FaultProfile::default());
        let mut rng = StdRng::seed_from_u64(seed ^ 0xA5A5_5A5A);
        let mut req_id = 1u64;

        // Phase A: Elect initial leader & commit entries under packet loss/reordering
        for t in 0..90 {
            cluster.step_tick();
            if t % 15 == 0 {
                if let Some(&leader) = cluster.current_leaders().first() {
                    cluster.propose_to(
                        leader,
                        LeaseCommand::AcquireLease {
                            req_id,
                            key: format!("job-{}", req_id % 3),
                            holder: format!("worker-{}", req_id % 4),
                            ttl_ticks: 10,
                            issued_at_tick: cluster.tick,
                        },
                    );
                    req_id += 1;
                }
            }
        }

        // Phase B: Inject chaos (leader crash, symmetric partition, OR asymmetric partition)
        let fault_kind = rng.gen_range(0..3);
        let victim = cluster
            .current_leaders()
            .first()
            .copied()
            .unwrap_or_else(|| rng.gen_range(1..=3));
        match fault_kind {
            0 => cluster.isolate_symmetric(victim),
            1 => {
                let target = if victim == 3 { 1 } else { victim + 1 };
                cluster.block_one_way(victim, target);
            }
            _ => cluster.crash_node(victim),
        }

        for t in 0..80 {
            cluster.step_tick();
            if t % 20 == 0 {
                if let Some(&leader) = cluster.current_leaders().first() {
                    cluster.propose_to(
                        leader,
                        LeaseCommand::AcquireLease {
                            req_id,
                            key: "chaos-job".into(),
                            holder: format!("w-{req_id}"),
                            ttl_ticks: 5,
                            issued_at_tick: cluster.tick,
                        },
                    );
                    req_id += 1;
                }
            }
        }

        // Phase C: Heal partitions / restart crashed node and assert liveness recovery!
        cluster.heal_all();
        cluster.restart_node(victim);
        // Temporarily lower drop rate during final convergence window so cluster reliably commits.
        cluster.fault.drop_prob = 0.02;

        let before_commit = cluster.committed_count();
        for t in 0..160 {
            cluster.step_tick();
            if cluster.committed_count() > before_commit {
                break;
            }
            if t % 30 == 10 {
                if let Some(&leader) = cluster.current_leaders().first() {
                    cluster.propose_to(
                        leader,
                        LeaseCommand::AcquireLease {
                            req_id,
                            key: "recovery-check".into(),
                            holder: "recovery-worker".into(),
                            ttl_ticks: 20,
                            issued_at_tick: cluster.tick,
                        },
                    );
                    req_id += 1;
                }
            }
        }

        assert!(
            cluster.committed_count() > before_commit,
            "seed {seed}: failed to recover liveness after partition heal"
        );
        liveness_recoveries += 1;
        total_ticks += cluster.tick;
        total_elections += cluster.elections_observed();
        total_committed += cluster.committed_count();
    }

    ChaosReport {
        seeds_run: seeds,
        total_ticks,
        total_elections_observed: total_elections,
        total_commands_committed: total_committed,
        invariant_violations: 0,
        liveness_recoveries,
    }
}

/// Gate 2: Isolate an active leader, elect a new leader in the majority partition,
/// submit writes to BOTH the stale isolated leader and the new majority leader,
/// heal the partition, and prove stale writes are overwritten and fencing tokens
/// remain strictly monotonic.
pub fn run_stale_leader_fencing_gate() -> StaleLeaderReport {
    let mut cluster = SimCluster::new(
        3,
        42,
        FaultProfile {
            drop_prob: 0.0,
            dup_prob: 0.0,
            min_delay: 1,
            max_delay: 2,
        },
    );

    // 1. Elect initial leader
    while cluster.current_leaders().is_empty() {
        cluster.step_tick();
    }
    let old_leader = cluster.current_leaders()[0];

    // Acquire initial lease on old_leader
    cluster.propose_to(
        old_leader,
        LeaseCommand::AcquireLease {
            req_id: 1,
            key: "caf-export".into(),
            holder: "vm-a".into(),
            ttl_ticks: 10,
            issued_at_tick: cluster.tick,
        },
    );
    for _ in 0..20 {
        cluster.step_tick();
    }

    // 2. Partition old_leader away from the 2-node majority
    cluster.isolate_symmetric(old_leader);

    // Attempt stale proposals directly on isolated old_leader (must NEVER commit!)
    let stale_req_ids = [9001u64, 9002u64];
    for &rid in &stale_req_ids {
        cluster.propose_to(
            old_leader,
            LeaseCommand::AcquireLease {
                req_id: rid,
                key: "caf-export".into(),
                holder: "stale-zombie-worker".into(),
                ttl_ticks: 50,
                issued_at_tick: cluster.tick,
            },
        );
    }

    // 3. Wait for majority partition to elect a new leader
    let mut new_leader = None;
    for _ in 0..80 {
        cluster.step_tick();
        if let Some(&l) = cluster.current_leaders().iter().find(|&&id| id != old_leader) {
            new_leader = Some(l);
            break;
        }
    }
    let new_leader = new_leader.expect("majority partition must elect a new leader");

    // 4. Acquire 3 sequential leases on the new leader after prior lease expires
    for i in 0..3u64 {
        cluster.propose_to(
            new_leader,
            LeaseCommand::AcquireLease {
                req_id: 100 + i,
                key: "caf-export".into(),
                holder: format!("vm-new-{i}"),
                ttl_ticks: 5,
                issued_at_tick: cluster.tick + i * 10,
            },
        );
        for _ in 0..15 {
            cluster.step_tick();
        }
    }

    // 5. Heal partition and let old_leader step down and overwrite its stale uncommitted log suffix
    cluster.heal_all();
    for _ in 0..40 {
        cluster.step_tick();
    }

    // Verify stale_req_ids NEVER appear in any node's committed log or state machine!
    let mut stale_rejected_or_overwritten = 0usize;
    for &rid in &stale_req_ids {
        let present = cluster.nodes.values().any(|n| {
            n.log.iter().any(|e| match &e.cmd {
                LeaseCommand::AcquireLease { req_id, .. } => *req_id == rid,
                _ => false,
            })
        });
        assert!(!present, "stale proposal {rid} must be overwritten on heal!");
        stale_rejected_or_overwritten += 1;
    }

    // Inspect fencing tokens from the new leader's state machine
    let sm = cluster.state_machines.get(&new_leader).unwrap();
    let fencing_tokens: Vec<u64> = sm
        .applied_history()
        .iter()
        .filter_map(|(_, cmd, out)| match cmd {
            LeaseCommand::AcquireLease { .. } if out.granted => Some(out.fencing_token),
            _ => None,
        })
        .collect();

    let strictly_monotonic = fencing_tokens.windows(2).all(|w| w[1] > w[0]);
    assert!(strictly_monotonic, "fencing tokens not strictly monotonic: {:?}", fencing_tokens);
    assert!(fencing_tokens.len() >= 4);

    // Verify all 3 nodes converged to identical logs!
    let ref_log = &cluster.nodes[&new_leader].log;
    for n in cluster.nodes.values() {
        assert_eq!(&n.log, ref_log, "node {} log diverged after heal", n.id);
    }

    StaleLeaderReport {
        old_leader,
        new_leader,
        stale_proposals_rejected_or_overwritten: stale_rejected_or_overwritten,
        new_leader_leases_granted: fencing_tokens.len(),
        fencing_tokens,
        strictly_monotonic,
    }
}
