use crate::block_manager::{BlockManager, BlockStats, BLOCK_SIZE};
use crate::model::{argmax, TinyLlamaModel};
use serde::Serialize;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;

#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub total_kv_blocks: usize,
    pub max_running_batch: usize,
    /// Fixed token budget per step for chunked prefill (prevents long prompts from stalling decodes!).
    pub prefill_chunk_budget: usize,
    /// Reserve watermark of free blocks before admitting a new waiting sequence.
    pub watermark_free_blocks: usize,
    pub enable_prefix_cache: bool,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            total_kv_blocks: 256,
            max_running_batch: 16,
            prefill_chunk_budget: 32,
            watermark_free_blocks: 2,
            enable_prefix_cache: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct InferenceRequest {
    pub id: u64,
    pub prompt_tokens: Vec<u32>,
    pub max_new_tokens: usize,
    pub arrived_at: Instant,
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    Token { token: u32, is_first: bool },
    Finished { generated: Vec<u32> },
    Cancelled,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct EngineMetricsSnapshot {
    pub waiting_queue: usize,
    pub running_batch: usize,
    pub completed_requests: u64,
    pub cancelled_requests: u64,
    pub total_tokens_generated: u64,
    pub step_count: u64,
    pub block_stats: BlockStats,
}

struct ActiveSequence {
    req: InferenceRequest,
    /// Next prompt token index to prefill (starts at `cached_prefix_tokens`).
    prefill_cursor: usize,
    /// Current total KV length processed (`prefill_cursor` during prefill, `prompt.len() + generated.len()` during decode).
    kv_pos: usize,
    /// Running chained hash for sealing completed 16-token prefix blocks.
    prefix_chain_hash: u64,
    generated: Vec<u32>,
    last_logits: Vec<f32>,
    tx: Option<mpsc::UnboundedSender<StreamEvent>>,
}

/// Layer 2 + Layer 3 Engine:
/// Iteration-level continuous batching + chunked prefill + Paged KV BlockManager +
/// hash-based CoW prefix caching + preemption + instant slot/block reclamation on EOS or disconnect.
pub struct ContinuousPagedEngine {
    model: Arc<TinyLlamaModel>,
    cfg: SchedulerConfig,
    pub bm: BlockManager,
    waiting: VecDeque<ActiveSequence>,
    running: Vec<ActiveSequence>,
    completed_requests: u64,
    cancelled_requests: u64,
    total_tokens_generated: u64,
    step_count: u64,
}

impl ContinuousPagedEngine {
    pub fn new(model: Arc<TinyLlamaModel>, cfg: SchedulerConfig) -> Self {
        let bm = BlockManager::new(
            cfg.total_kv_blocks,
            model.cfg.num_layers,
            model.cfg.kv_dim(),
            cfg.enable_prefix_cache,
        );
        Self {
            model,
            cfg,
            bm,
            waiting: VecDeque::new(),
            running: Vec::new(),
            completed_requests: 0,
            cancelled_requests: 0,
            total_tokens_generated: 0,
            step_count: 0,
        }
    }

    pub fn submit(
        &mut self,
        req: InferenceRequest,
        tx: Option<mpsc::UnboundedSender<StreamEvent>>,
    ) {
        self.waiting.push_back(ActiveSequence {
            req,
            prefill_cursor: 0,
            kv_pos: 0,
            prefix_chain_hash: 0,
            generated: Vec::new(),
            last_logits: Vec::new(),
            tx,
        });
    }

    /// Cancel an in-flight or waiting request (e.g. abrupt SSE client disconnect),
    /// immediately freeing its physical KV blocks and decrementing prefix refcounts!
    pub fn cancel_request(&mut self, req_id: u64) -> bool {
        if let Some(pos) = self.waiting.iter().position(|s| s.req.id == req_id) {
            if let Some(s) = self.waiting.remove(pos) {
                if let Some(tx) = s.tx {
                    let _ = tx.send(StreamEvent::Cancelled);
                }
                self.cancelled_requests += 1;
                return true;
            }
        }
        if let Some(pos) = self.running.iter().position(|s| s.req.id == req_id) {
            let s = self.running.remove(pos);
            self.bm.free_sequence(s.req.id);
            if let Some(tx) = s.tx {
                let _ = tx.send(StreamEvent::Cancelled);
            }
            self.cancelled_requests += 1;
            return true;
        }
        false
    }

    pub fn is_idle(&self) -> bool {
        self.waiting.is_empty() && self.running.is_empty()
    }

    /// Execute one iteration of the continuous batching scheduler:
    /// 1. Admit waiting requests while under `max_running_batch` and KV watermark.
    /// 2. Run one decode token for each sequence already in decode phase (no HOL blocking!).
    /// 3. Run chunked prefill up to `prefill_chunk_budget` tokens across prefilling sequences.
    /// 4. Preempt lowest-priority (newest) running sequence if VRAM blocks exhaust mid-step.
    /// 5. Reclaim finished / disconnected sequences immediately on EOS.
    pub fn step(&mut self) -> HashMap<u64, Vec<u32>> {
        self.step_count += 1;
        let mut finished_outputs = HashMap::new();

        // 0. Drop any running sequences whose SSE client receiver already disconnected!
        let mut idx = 0;
        while idx < self.running.len() {
            let disconnected = self.running[idx]
                .tx
                .as_ref()
                .map(|tx| tx.is_closed())
                .unwrap_or(false);
            if disconnected {
                let s = self.running.remove(idx);
                self.bm.free_sequence(s.req.id);
                self.cancelled_requests += 1;
            } else {
                idx += 1;
            }
        }

        // 1. Watermark-gated admission from `waiting` -> `running`
        while self.running.len() < self.cfg.max_running_batch {
            let Some(front) = self.waiting.front() else {
                break;
            };
            // Always allow at least 1 sequence to run even under tight VRAM so progress continues.
            let watermark = if self.running.is_empty() {
                0
            } else {
                self.cfg.watermark_free_blocks
            };
            if !self.bm.can_allocate(1, watermark) {
                break;
            }
            let _ = front;
            let mut seq = self.waiting.pop_front().unwrap();
            let cached = self
                .bm
                .init_sequence_with_prefix(seq.req.id, &seq.req.prompt_tokens);
            seq.prefill_cursor = cached;
            seq.kv_pos = cached;
            // Recompute chained hash up to `cached` so subsequent full blocks seal consistently.
            let mut h = 0u64;
            for b in 0..(cached / BLOCK_SIZE) {
                h = BlockManager::hash_block(
                    h,
                    &seq.req.prompt_tokens[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE],
                );
            }
            seq.prefix_chain_hash = h;
            self.running.push(seq);
        }

        // 2. Iteration-level execution: decode active decoders & chunk-prefill new arrivals
        let mut prefill_budget = self.cfg.prefill_chunk_budget;
        let mut i = 0usize;
        while i < self.running.len() {
            let prompt_len = self.running[i].req.prompt_tokens.len();
            if self.running[i].prefill_cursor < prompt_len {
                // Chunked Prefill phase
                if prefill_budget == 0 {
                    i += 1;
                    continue;
                }
                let remaining = prompt_len - self.running[i].prefill_cursor;
                let to_run = remaining.min(prefill_budget);
                let mut preempted = false;

                for _ in 0..to_run {
                    let pos = self.running[i].prefill_cursor;
                    let tok = self.running[i].req.prompt_tokens[pos];
                    let seq_id = self.running[i].req.id;
                    if self.bm.ensure_capacity_for_token(seq_id, pos).is_err() {
                        // Try preempting the last running sequence (if it's not us!)
                        if self.running.len() > 1 && self.running.len() - 1 != i {
                            let victim = self.running.pop().unwrap();
                            self.bm.preempt_recompute(victim.req.id);
                            let mut reset = victim;
                            reset.prefill_cursor = 0;
                            reset.kv_pos = 0;
                            reset.prefix_chain_hash = 0;
                            reset.generated.clear();
                            reset.last_logits.clear();
                            self.waiting.push_front(reset);
                            if self.bm.ensure_capacity_for_token(seq_id, pos).is_err() {
                                preempted = true;
                                break;
                            }
                        } else {
                            preempted = true;
                            break;
                        }
                    }

                    let logits = self.model.forward_token_paged(seq_id, tok, pos, &mut self.bm);
                    self.running[i].last_logits = logits;
                    self.running[i].prefill_cursor += 1;
                    self.running[i].kv_pos = self.running[i].prefill_cursor;
                    prefill_budget = prefill_budget.saturating_sub(1);

                    // Seal completed 16-token prompt blocks into CoW prefix cache!
                    if self.running[i].prefill_cursor % BLOCK_SIZE == 0 {
                        let b = (self.running[i].prefill_cursor / BLOCK_SIZE) - 1;
                        let slice = &self.running[i].req.prompt_tokens
                            [b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE];
                        let h = BlockManager::hash_block(self.running[i].prefix_chain_hash, slice);
                        self.running[i].prefix_chain_hash = h;
                        self.bm.seal_prefix_block(seq_id, b, h);
                    }
                }

                if preempted {
                    // Re-queue current sequence cleanly for recompute once blocks free up.
                    let mut victim = self.running.remove(i);
                    self.bm.preempt_recompute(victim.req.id);
                    victim.prefill_cursor = 0;
                    victim.kv_pos = 0;
                    victim.prefix_chain_hash = 0;
                    victim.generated.clear();
                    victim.last_logits.clear();
                    self.waiting.push_front(victim);
                    continue;
                }

                // If prefill just completed, emit first generated token right away!
                if self.running[i].prefill_cursor == prompt_len {
                    let next_tok = argmax(&self.running[i].last_logits);
                    self.running[i].generated.push(next_tok);
                    self.total_tokens_generated += 1;
                    if let Some(tx) = &self.running[i].tx {
                        let _ = tx.send(StreamEvent::Token {
                            token: next_tok,
                            is_first: true,
                        });
                    }
                    let done = next_tok == self.model.cfg.eos_token
                        || self.running[i].generated.len() >= self.running[i].req.max_new_tokens;
                    if done {
                        let done_seq = self.running.remove(i);
                        self.bm.free_sequence(done_seq.req.id);
                        self.completed_requests += 1;
                        if let Some(tx) = done_seq.tx {
                            let _ = tx.send(StreamEvent::Finished {
                                generated: done_seq.generated.clone(),
                            });
                        }
                        finished_outputs.insert(done_seq.req.id, done_seq.generated);
                        continue;
                    }
                }
                i += 1;
            } else {
                // Decode phase: 1 token step
                let last_gen = *self.running[i].generated.last().unwrap();
                let pos = self.running[i].kv_pos;
                let seq_id = self.running[i].req.id;

                if self.bm.ensure_capacity_for_token(seq_id, pos).is_err() {
                    if self.running.len() > 1 && self.running.len() - 1 != i {
                        let mut victim = self.running.pop().unwrap();
                        self.bm.preempt_recompute(victim.req.id);
                        victim.prefill_cursor = 0;
                        victim.kv_pos = 0;
                        victim.prefix_chain_hash = 0;
                        victim.generated.clear();
                        victim.last_logits.clear();
                        self.waiting.push_front(victim);
                    }
                    if self.bm.ensure_capacity_for_token(seq_id, pos).is_err() {
                        let mut victim = self.running.remove(i);
                        self.bm.preempt_recompute(victim.req.id);
                        victim.prefill_cursor = 0;
                        victim.kv_pos = 0;
                        victim.prefix_chain_hash = 0;
                        victim.generated.clear();
                        victim.last_logits.clear();
                        self.waiting.push_front(victim);
                        continue;
                    }
                }

                let logits = self
                    .model
                    .forward_token_paged(seq_id, last_gen, pos, &mut self.bm);
                self.running[i].kv_pos += 1;
                self.running[i].last_logits = logits;
                let next_tok = argmax(&self.running[i].last_logits);
                self.running[i].generated.push(next_tok);
                self.total_tokens_generated += 1;
                if let Some(tx) = &self.running[i].tx {
                    let _ = tx.send(StreamEvent::Token {
                        token: next_tok,
                        is_first: false,
                    });
                }

                let done = next_tok == self.model.cfg.eos_token
                    || self.running[i].generated.len() >= self.running[i].req.max_new_tokens;
                if done {
                    let done_seq = self.running.remove(i);
                    self.bm.free_sequence(done_seq.req.id);
                    self.completed_requests += 1;
                    if let Some(tx) = done_seq.tx {
                        let _ = tx.send(StreamEvent::Finished {
                            generated: done_seq.generated.clone(),
                        });
                    }
                    finished_outputs.insert(done_seq.req.id, done_seq.generated);
                    continue;
                }
                i += 1;
            }
        }

        finished_outputs
    }

    pub fn metrics_snapshot(&self) -> EngineMetricsSnapshot {
        EngineMetricsSnapshot {
            waiting_queue: self.waiting.len(),
            running_batch: self.running.len(),
            completed_requests: self.completed_requests,
            cancelled_requests: self.cancelled_requests,
            total_tokens_generated: self.total_tokens_generated,
            step_count: self.step_count,
            block_stats: self.bm.stats(),
        }
    }
}

/// Naive Static Batching baseline (Week 1 "before" comparison):
/// Waits until a static batch fills (or all pending arrive), executes full prompts
/// sequentially without chunked prefill or prefix caching, and holds every slot until
/// the LONGEST sequence in the batch finishes (head-of-line blocking!).
pub struct StaticBatchEngine {
    model: Arc<TinyLlamaModel>,
    batch_size: usize,
}

impl StaticBatchEngine {
    pub fn new(model: Arc<TinyLlamaModel>, batch_size: usize) -> Self {
        Self { model, batch_size }
    }

    /// Run a static batch of requests; returns per-request `(ttft_us, avg_tpot_us, tokens)`.
    /// Models realistic static-batch head-of-line blocking: all requests in a batch wait for
    /// all prompts in the batch to finish full prefill before first token, and the next batch
    /// cannot start until the longest sequence in the current batch completes!
    pub fn run_batch(&self, reqs: &[InferenceRequest]) -> Vec<(u64, u64, Vec<u32>)> {
        let mut results = Vec::with_capacity(reqs.len());
        for chunk in reqs.chunks(self.batch_size.max(1)) {
            let mut bm = BlockManager::new(
                4096,
                self.model.cfg.num_layers,
                self.model.cfg.kv_dim(),
                false,
            );
            let mut logits_per_seq = Vec::with_capacity(chunk.len());
            let mut pos_per_seq = Vec::with_capacity(chunk.len());
            let mut gen_per_seq: Vec<Vec<u32>> = vec![Vec::new(); chunk.len()];

            // Full non-chunked prefill of every prompt in the static batch first
            for (idx, r) in chunk.iter().enumerate() {
                bm.init_sequence_with_prefix(idx as u64, &r.prompt_tokens);
                let mut logits = Vec::new();
                for (p, &tok) in r.prompt_tokens.iter().enumerate() {
                    bm.ensure_capacity_for_token(idx as u64, p).unwrap();
                    logits = self.model.forward_token_paged(idx as u64, tok, p, &mut bm);
                }
                logits_per_seq.push(logits);
                pos_per_seq.push(r.prompt_tokens.len());
            }

            let first_token_at = Instant::now();
            let mut ttft_us = Vec::with_capacity(chunk.len());
            for (idx, r) in chunk.iter().enumerate() {
                let t = argmax(&logits_per_seq[idx]);
                gen_per_seq[idx].push(t);
                ttft_us.push(first_token_at.duration_since(r.arrived_at).as_micros().max(1) as u64);
            }

            // Lockstep decode until the LONGEST request in the batch finishes (no early eviction!)
            let max_steps = chunk.iter().map(|r| r.max_new_tokens).max().unwrap_or(1);
            for _ in 1..max_steps {
                for (idx, r) in chunk.iter().enumerate() {
                    if gen_per_seq[idx].len() < r.max_new_tokens
                        && *gen_per_seq[idx].last().unwrap() != self.model.cfg.eos_token
                    {
                        let last = *gen_per_seq[idx].last().unwrap();
                        let pos = pos_per_seq[idx];
                        bm.ensure_capacity_for_token(idx as u64, pos).unwrap();
                        let logits = self
                            .model
                            .forward_token_paged(idx as u64, last, pos, &mut bm);
                        pos_per_seq[idx] += 1;
                        gen_per_seq[idx].push(argmax(&logits));
                    }
                }
            }
            let batch_done_at = Instant::now();
            for (idx, _r) in chunk.iter().enumerate() {
                bm.free_sequence(idx as u64);
                let extra = gen_per_seq[idx].len().saturating_sub(1).max(1) as u64;
                let decode_us = batch_done_at
                    .duration_since(first_token_at)
                    .as_micros()
                    .max(1) as u64;
                results.push((ttft_us[idx], decode_us / extra, gen_per_seq[idx].clone()));
            }
        }
        results
    }
}
