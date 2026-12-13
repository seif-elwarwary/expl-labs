use crate::lease::LeaseCommand;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

pub type NodeId = u64;
pub type Term = u64;
pub type LogIndex = u64;
pub type Command = LeaseCommand;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Role {
    Follower,
    Candidate,
    Leader,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogEntry {
    pub index: LogIndex,
    pub term: Term,
    pub cmd: Command,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Message {
    RequestVote {
        term: Term,
        candidate_id: NodeId,
        last_log_index: LogIndex,
        last_log_term: Term,
    },
    RequestVoteResp {
        term: Term,
        vote_granted: bool,
    },
    AppendEntries {
        term: Term,
        leader_id: NodeId,
        prev_log_index: LogIndex,
        prev_log_term: Term,
        entries: Vec<LogEntry>,
        leader_commit: LogIndex,
    },
    AppendEntriesResp {
        term: Term,
        success: bool,
        match_index: LogIndex,
        /// Fast conflict backtracking hints when `success == false`.
        conflict_index: LogIndex,
        conflict_term: Option<Term>,
    },
}

#[derive(Debug, Clone)]
pub enum Event {
    Tick,
    Message { from: NodeId, msg: Message },
    ClientPropose(Command),
}

#[derive(Debug, Clone)]
pub enum Action {
    Send { to: NodeId, msg: Message },
    Apply(LogEntry),
    /// Emitted when a client proposal is rejected because this node is not Leader.
    RejectProposal { leader_hint: Option<NodeId> },
}

/// Pure, network-free Raft state machine (`step(event) -> Vec<Action>`).
#[derive(Debug, Clone)]
pub struct RaftNode {
    pub id: NodeId,
    pub peers: Vec<NodeId>,

    // Persistent state (survives crashes/restarts)
    pub current_term: Term,
    pub voted_for: Option<NodeId>,
    /// 1-indexed logically; index 0 is a sentinel entry (index=0, term=0).
    pub log: Vec<LogEntry>,

    // Volatile state
    pub role: Role,
    pub commit_index: LogIndex,
    pub last_applied: LogIndex,
    pub known_leader: Option<NodeId>,

    // Election / heartbeat logical tick counters
    pub ticks_since_heartbeat: u64,
    pub election_timeout: u64,
    pub heartbeat_interval: u64,
    pub heartbeat_ticks: u64,
    pub votes_received: HashSet<NodeId>,

    // Leader-only volatile state
    pub next_index: HashMap<NodeId, LogIndex>,
    pub match_index: HashMap<NodeId, LogIndex>,

    // Deterministic per-node jitter counter for varied election timeouts
    jitter_state: u64,
}

impl RaftNode {
    pub fn new(id: NodeId, peers: Vec<NodeId>, seed: u64) -> Self {
        let mut node = Self {
            id,
            peers,
            current_term: 0,
            voted_for: None,
            log: vec![LogEntry {
                index: 0,
                term: 0,
                cmd: Command::Noop,
            }],
            role: Role::Follower,
            commit_index: 0,
            last_applied: 0,
            known_leader: None,
            ticks_since_heartbeat: 0,
            election_timeout: 15,
            heartbeat_interval: 4,
            heartbeat_ticks: 0,
            votes_received: HashSet::new(),
            next_index: HashMap::new(),
            match_index: HashMap::new(),
            jitter_state: seed ^ (id.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        };
        node.reset_election_timeout();
        node
    }

    /// Simulate a crash + restart: persistent fields (`current_term`, `voted_for`, `log`)
    /// survive; volatile state resets to Follower.
    pub fn restart(&mut self) {
        self.role = Role::Follower;
        self.commit_index = 0;
        self.last_applied = 0;
        self.known_leader = None;
        self.ticks_since_heartbeat = 0;
        self.heartbeat_ticks = 0;
        self.votes_received.clear();
        self.next_index.clear();
        self.match_index.clear();
        self.reset_election_timeout();
    }

    pub fn last_log_index(&self) -> LogIndex {
        self.log.last().unwrap().index
    }

    pub fn last_log_term(&self) -> Term {
        self.log.last().unwrap().term
    }

    pub fn term_at(&self, index: LogIndex) -> Option<Term> {
        self.log.get(index as usize).map(|e| e.term)
    }

    fn quorum(&self) -> usize {
        (self.peers.len() + 1) / 2 + 1
    }

    fn next_rand(&mut self) -> u64 {
        // xorshift64* deterministic PRNG inside node for election timeout jitter
        let mut x = self.jitter_state.max(1);
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.jitter_state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn reset_election_timeout(&mut self) {
        self.ticks_since_heartbeat = 0;
        // Randomized timeout in [12, 27] ticks (>= 3x heartbeat_interval=4)
        self.election_timeout = 12 + (self.next_rand() % 16);
    }

    fn become_follower(&mut self, new_term: Term, leader: Option<NodeId>) {
        if new_term > self.current_term {
            self.current_term = new_term;
            self.voted_for = None;
        }
        self.role = Role::Follower;
        self.votes_received.clear();
        if leader.is_some() {
            self.known_leader = leader;
        }
    }

    fn start_election(&mut self, actions: &mut Vec<Action>) {
        self.current_term += 1;
        self.role = Role::Candidate;
        self.voted_for = Some(self.id);
        self.known_leader = None;
        self.votes_received.clear();
        self.votes_received.insert(self.id);
        self.reset_election_timeout();

        let last_log_index = self.last_log_index();
        let last_log_term = self.last_log_term();
        let term = self.current_term;

        for &peer in &self.peers {
            actions.push(Action::Send {
                to: peer,
                msg: Message::RequestVote {
                    term,
                    candidate_id: self.id,
                    last_log_index,
                    last_log_term,
                },
            });
        }
    }

    fn become_leader(&mut self, actions: &mut Vec<Action>) {
        self.role = Role::Leader;
        self.known_leader = Some(self.id);
        self.heartbeat_ticks = 0;

        // Append a Noop entry for the new term (standard Raft Section 5.4.2 / 8)
        // so previous-term entries can be committed promptly once quorum replicates.
        let noop_index = self.last_log_index() + 1;
        self.log.push(LogEntry {
            index: noop_index,
            term: self.current_term,
            cmd: Command::Noop,
        });

        let next_idx = self.last_log_index() + 1;
        self.next_index.clear();
        self.match_index.clear();
        for &peer in &self.peers {
            self.next_index.insert(peer, next_idx);
            self.match_index.insert(peer, 0);
        }

        self.broadcast_append_entries(actions);
    }

    fn broadcast_append_entries(&self, actions: &mut Vec<Action>) {
        for &peer in &self.peers {
            self.send_append_entries_to(peer, actions);
        }
    }

    fn send_append_entries_to(&self, peer: NodeId, actions: &mut Vec<Action>) {
        let next_idx = *self
            .next_index
            .get(&peer)
            .unwrap_or(&(self.last_log_index() + 1));
        let prev_log_index = next_idx.saturating_sub(1);
        let prev_log_term = self.term_at(prev_log_index).unwrap_or(0);
        let entries = if (next_idx as usize) < self.log.len() {
            self.log[next_idx as usize..].to_vec()
        } else {
            Vec::new()
        };

        actions.push(Action::Send {
            to: peer,
            msg: Message::AppendEntries {
                term: self.current_term,
                leader_id: self.id,
                prev_log_index,
                prev_log_term,
                entries,
                leader_commit: self.commit_index,
            },
        });
    }

    fn advance_commit_index(&mut self, actions: &mut Vec<Action>) {
        if self.role != Role::Leader {
            return;
        }
        let last = self.last_log_index();
        for n in (self.commit_index + 1..=last).rev() {
            // Raft Figure 8 safety rule: a leader may ONLY directly commit entries from its own current_term.
            if self.term_at(n) != Some(self.current_term) {
                continue;
            }
            let mut replicated = 1usize; // self
            for &peer in &self.peers {
                if self.match_index.get(&peer).copied().unwrap_or(0) >= n {
                    replicated += 1;
                }
            }
            if replicated >= self.quorum() {
                self.commit_index = n;
                break;
            }
        }
        self.apply_committed(actions);
    }

    fn apply_committed(&mut self, actions: &mut Vec<Action>) {
        while self.last_applied < self.commit_index {
            self.last_applied += 1;
            let entry = self.log[self.last_applied as usize].clone();
            actions.push(Action::Apply(entry));
        }
    }

    /// Core pure state transition function: `step(State, Event) -> Vec<Action>`.
    pub fn step(&mut self, event: Event) -> Vec<Action> {
        let mut actions = Vec::new();
        match event {
            Event::Tick => match self.role {
                Role::Leader => {
                    self.heartbeat_ticks += 1;
                    if self.heartbeat_ticks >= self.heartbeat_interval {
                        self.heartbeat_ticks = 0;
                        self.broadcast_append_entries(&mut actions);
                    }
                }
                Role::Follower | Role::Candidate => {
                    self.ticks_since_heartbeat += 1;
                    if self.ticks_since_heartbeat >= self.election_timeout {
                        self.start_election(&mut actions);
                    }
                }
            },
            Event::ClientPropose(cmd) => {
                if self.role != Role::Leader {
                    actions.push(Action::RejectProposal {
                        leader_hint: self.known_leader,
                    });
                } else {
                    let index = self.last_log_index() + 1;
                    self.log.push(LogEntry {
                        index,
                        term: self.current_term,
                        cmd,
                    });
                    self.broadcast_append_entries(&mut actions);
                }
            }
            Event::Message { from, msg } => self.handle_message(from, msg, &mut actions),
        }
        actions
    }

    fn handle_message(&mut self, from: NodeId, msg: Message, actions: &mut Vec<Action>) {
        match msg {
            Message::RequestVote {
                term,
                candidate_id,
                last_log_index,
                last_log_term,
            } => {
                if term > self.current_term {
                    self.become_follower(term, None);
                }
                let up_to_date = last_log_term > self.last_log_term()
                    || (last_log_term == self.last_log_term()
                        && last_log_index >= self.last_log_index());

                let can_vote = term == self.current_term
                    && (self.voted_for.is_none() || self.voted_for == Some(candidate_id))
                    && up_to_date;

                if can_vote {
                    self.voted_for = Some(candidate_id);
                    self.reset_election_timeout();
                }

                actions.push(Action::Send {
                    to: from,
                    msg: Message::RequestVoteResp {
                        term: self.current_term,
                        vote_granted: can_vote,
                    },
                });
            }
            Message::RequestVoteResp { term, vote_granted } => {
                if term > self.current_term {
                    self.become_follower(term, None);
                    return;
                }
                if self.role == Role::Candidate && term == self.current_term && vote_granted {
                    self.votes_received.insert(from);
                    if self.votes_received.len() >= self.quorum() {
                        self.become_leader(actions);
                    }
                }
            }
            Message::AppendEntries {
                term,
                leader_id,
                prev_log_index,
                prev_log_term,
                entries,
                leader_commit,
            } => {
                if term < self.current_term {
                    actions.push(Action::Send {
                        to: from,
                        msg: Message::AppendEntriesResp {
                            term: self.current_term,
                            success: false,
                            match_index: 0,
                            conflict_index: 0,
                            conflict_term: None,
                        },
                    });
                    return;
                }

                if term > self.current_term || self.role != Role::Follower {
                    self.become_follower(term, Some(leader_id));
                    self.reset_election_timeout();
                } else {
                    self.known_leader = Some(leader_id);
                    self.reset_election_timeout();
                }

                // Consistency check at prev_log_index
                match self.term_at(prev_log_index) {
                    None => {
                        // Log is too short
                        actions.push(Action::Send {
                            to: from,
                            msg: Message::AppendEntriesResp {
                                term: self.current_term,
                                success: false,
                                match_index: 0,
                                conflict_index: self.last_log_index() + 1,
                                conflict_term: None,
                            },
                        });
                        return;
                    }
                    Some(existing_term) if existing_term != prev_log_term => {
                        // Find first index with `existing_term` for fast backtracking
                        let mut first_idx = prev_log_index;
                        while first_idx > 1 && self.term_at(first_idx - 1) == Some(existing_term) {
                            first_idx -= 1;
                        }
                        actions.push(Action::Send {
                            to: from,
                            msg: Message::AppendEntriesResp {
                                term: self.current_term,
                                success: false,
                                match_index: 0,
                                conflict_index: first_idx,
                                conflict_term: Some(existing_term),
                            },
                        });
                        return;
                    }
                    Some(_) => {}
                }

                // Append any new entries, truncating conflicting suffixes only when terms differ.
                for entry in entries {
                    let idx = entry.index as usize;
                    if idx < self.log.len() {
                        if self.log[idx].term != entry.term {
                            self.log.truncate(idx);
                            self.log.push(entry);
                        }
                    } else if idx == self.log.len() {
                        self.log.push(entry);
                    }
                }

                if leader_commit > self.commit_index {
                    self.commit_index = leader_commit.min(self.last_log_index());
                    self.apply_committed(actions);
                }

                actions.push(Action::Send {
                    to: from,
                    msg: Message::AppendEntriesResp {
                        term: self.current_term,
                        success: true,
                        match_index: self.last_log_index(),
                        conflict_index: 0,
                        conflict_term: None,
                    },
                });
            }
            Message::AppendEntriesResp {
                term,
                success,
                match_index,
                conflict_index,
                conflict_term,
            } => {
                if term > self.current_term {
                    self.become_follower(term, None);
                    return;
                }
                if self.role != Role::Leader || term != self.current_term {
                    return;
                }

                if success {
                    let prev_match = self.match_index.get(&from).copied().unwrap_or(0);
                    let new_match = prev_match.max(match_index);
                    self.match_index.insert(from, new_match);
                    self.next_index.insert(from, new_match + 1);
                    self.advance_commit_index(actions);
                } else {
                    // Fast conflict backtracking
                    let new_next = if let Some(cterm) = conflict_term {
                        match self.log.iter().rposition(|e| e.term == cterm) {
                            Some(pos) => (pos as LogIndex) + 1,
                            None => conflict_index.max(1),
                        }
                    } else {
                        conflict_index.max(1)
                    };
                    self.next_index.insert(from, new_next);
                    self.send_append_entries_to(from, actions);
                }
            }
        }
    }
}
