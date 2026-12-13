use serde::Serialize;
use std::collections::{HashMap, VecDeque};

/// Standard PagedAttention physical block size (16 tokens per KV block).
pub const BLOCK_SIZE: usize = 16;

/// Physical KV block holding K and V tensors for `BLOCK_SIZE` tokens across all layers & KV heads.
#[derive(Debug, Clone)]
pub struct PhysicalBlock {
    pub id: usize,
    /// Layout: `[layer][slot_in_block * kv_dim .. (slot_in_block + 1) * kv_dim]`
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub ref_count: usize,
    pub filled_tokens: usize,
    /// Content hash populated once the block is completely full (16 tokens) for CoW prefix sharing.
    pub prefix_hash: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct BlockStats {
    pub total_blocks: usize,
    pub free_blocks: usize,
    pub used_blocks: usize,
    pub cached_prefix_blocks: usize,
    pub prefix_cache_hits: u64,
    pub prefix_cache_lookups: u64,
    pub cow_copies: u64,
    pub preemptions: u64,
    pub utilization_pct: f64,
    pub fragmentation_pct: f64,
}

/// OS-style virtual VRAM BlockManager implementing:
/// - Pre-allocated physical KV block pool (16 tokens/block)
/// - Per-sequence logical-to-physical block tables
/// - Chained token-hash Copy-on-Write (CoW) prefix caching
/// - Reference-counted deallocation & zero-leak invariant
/// - Watermark admission control & preemption (evict/recompute or swap-to-CPU)
pub struct BlockManager {
    num_layers: usize,
    kv_dim: usize,
    blocks: Vec<PhysicalBlock>,
    free_list: VecDeque<usize>,
    /// Maps chained prefix hash -> physical block ID (for active shared blocks).
    prefix_index: HashMap<u64, usize>,
    /// Per-sequence logical-to-physical block tables.
    seq_tables: HashMap<u64, Vec<usize>>,
    /// Actual logical token count stored per sequence (for exact fragmentation accounting).
    seq_tokens: HashMap<u64, usize>,
    /// CPU swap space for swap-preempted sequences.
    swapped_seqs: HashMap<u64, Vec<(Vec<f32>, Vec<f32>, usize)>>,
    pub prefix_cache_hits: u64,
    pub prefix_cache_lookups: u64,
    pub cow_copies: u64,
    pub preemptions: u64,
    pub enable_prefix_cache: bool,
}

impl BlockManager {
    pub fn new(total_blocks: usize, num_layers: usize, kv_dim: usize, enable_prefix_cache: bool) -> Self {
        let elems_per_block = num_layers * BLOCK_SIZE * kv_dim;
        let mut blocks = Vec::with_capacity(total_blocks);
        let mut free_list = VecDeque::with_capacity(total_blocks);
        for id in 0..total_blocks {
            blocks.push(PhysicalBlock {
                id,
                k: vec![0.0; elems_per_block],
                v: vec![0.0; elems_per_block],
                ref_count: 0,
                filled_tokens: 0,
                prefix_hash: None,
            });
            free_list.push_back(id);
        }
        Self {
            num_layers,
            kv_dim,
            blocks,
            free_list,
            prefix_index: HashMap::new(),
            seq_tables: HashMap::new(),
            seq_tokens: HashMap::new(),
            swapped_seqs: HashMap::new(),
            prefix_cache_hits: 0,
            prefix_cache_lookups: 0,
            cow_copies: 0,
            preemptions: 0,
            enable_prefix_cache,
        }
    }

    pub fn total_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn free_blocks(&self) -> usize {
        self.free_list.len()
    }

    pub fn can_allocate(&self, needed_blocks: usize, watermark_free: usize) -> bool {
        self.free_list.len() >= needed_blocks + watermark_free
    }

    /// Chained 64-bit FNV-1a hash over `(parent_hash, 16 tokens)` so prefix matches
    /// guarantee identical preceding token history.
    pub fn hash_block(parent_hash: u64, tokens: &[u32]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ parent_hash.rotate_left(13);
        for &t in tokens {
            for b in t.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }

    /// Register a new sequence and match as many complete 16-token prefix blocks as possible
    /// from the CoW prefix cache! Returns the number of prompt tokens already cached (skipping prefill).
    pub fn init_sequence_with_prefix(&mut self, seq_id: u64, prompt_tokens: &[u32]) -> usize {
        let mut table = Vec::new();
        let mut cached_tokens = 0usize;

        if self.enable_prefix_cache {
            let full_blocks = prompt_tokens.len() / BLOCK_SIZE;
            // Always leave at least 1 token to run forward so we produce the first output logit!
            let max_cacheable = if prompt_tokens.len() % BLOCK_SIZE == 0 && full_blocks > 0 {
                full_blocks - 1
            } else {
                full_blocks
            };
            let mut parent_hash = 0u64;
            for b in 0..max_cacheable {
                let slice = &prompt_tokens[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE];
                let h = Self::hash_block(parent_hash, slice);
                self.prefix_cache_lookups += 1;
                if let Some(&phys_id) = self.prefix_index.get(&h) {
                    self.blocks[phys_id].ref_count += 1;
                    table.push(phys_id);
                    cached_tokens += BLOCK_SIZE;
                    self.prefix_cache_hits += 1;
                    parent_hash = h;
                } else {
                    break;
                }
            }
        }

        self.seq_tables.insert(seq_id, table);
        self.seq_tokens.insert(seq_id, cached_tokens);
        cached_tokens
    }

    /// Ensure physical block slots exist up to `target_tokens` (exclusive of already allocated).
    /// Returns `Err(())` if physical pool is exhausted (triggering scheduler preemption).
    pub fn ensure_capacity_for_token(&mut self, seq_id: u64, token_pos: usize) -> Result<(), ()> {
        let logical_idx = token_pos / BLOCK_SIZE;
        let current_blocks = self.seq_tables.get(&seq_id).map(|t| t.len()).unwrap_or(0);
        if logical_idx < current_blocks {
            // Check Copy-on-Write: if writing into a block shared by another sequence, clone it!
            let phys_id = self.seq_tables[&seq_id][logical_idx];
            if self.blocks[phys_id].ref_count > 1 {
                let new_id = self.alloc_fresh_block()?;
                let k_clone = self.blocks[phys_id].k.clone();
                let v_clone = self.blocks[phys_id].v.clone();
                let filled = self.blocks[phys_id].filled_tokens;
                self.blocks[phys_id].ref_count -= 1;
                self.blocks[new_id].k = k_clone;
                self.blocks[new_id].v = v_clone;
                self.blocks[new_id].filled_tokens = filled;
                self.seq_tables.get_mut(&seq_id).unwrap()[logical_idx] = new_id;
                self.cow_copies += 1;
            }
            return Ok(());
        }

        let needed = logical_idx + 1 - current_blocks;
        if self.free_list.len() < needed {
            return Err(());
        }
        let mut fresh = Vec::with_capacity(needed);
        for _ in 0..needed {
            fresh.push(self.alloc_fresh_block()?);
        }
        self.seq_tables.entry(seq_id).or_default().extend(fresh);
        Ok(())
    }

    fn alloc_fresh_block(&mut self) -> Result<usize, ()> {
        let id = self.free_list.pop_front().ok_or(())?;
        let blk = &mut self.blocks[id];
        blk.ref_count = 1;
        blk.filled_tokens = 0;
        blk.prefix_hash = None;
        Ok(id)
    }

    /// Write K and V vectors for `(seq_id, layer, token_pos)` into its physical KV block.
    pub fn write_kv(&mut self, seq_id: u64, layer: usize, token_pos: usize, k: &[f32], v: &[f32]) {
        let logical_idx = token_pos / BLOCK_SIZE;
        let slot = token_pos % BLOCK_SIZE;
        let phys_id = self.seq_tables[&seq_id][logical_idx];
        let base = (layer * BLOCK_SIZE + slot) * self.kv_dim;
        let blk = &mut self.blocks[phys_id];
        blk.k[base..base + self.kv_dim].copy_from_slice(k);
        blk.v[base..base + self.kv_dim].copy_from_slice(v);
        if slot + 1 > blk.filled_tokens {
            blk.filled_tokens = slot + 1;
        }
        let seq_len = self.seq_tokens.entry(seq_id).or_insert(0);
        if token_pos + 1 > *seq_len {
            *seq_len = token_pos + 1;
        }
    }

    /// Seal a newly filled 16-token block into the CoW prefix cache index.
    pub fn seal_prefix_block(&mut self, seq_id: u64, logical_idx: usize, prefix_hash: u64) {
        if !self.enable_prefix_cache {
            return;
        }
        if let Some(table) = self.seq_tables.get(&seq_id) {
            if let Some(&phys_id) = table.get(logical_idx) {
                if self.blocks[phys_id].prefix_hash.is_none()
                    && !self.prefix_index.contains_key(&prefix_hash)
                {
                    self.blocks[phys_id].prefix_hash = Some(prefix_hash);
                    self.prefix_index.insert(prefix_hash, phys_id);
                }
            }
        }
    }

    /// Read K and V slices for `(seq_id, layer, token_pos)` via the logical->physical block table.
    pub fn read_kv(&self, seq_id: u64, layer: usize, token_pos: usize) -> (&[f32], &[f32]) {
        let logical_idx = token_pos / BLOCK_SIZE;
        let slot = token_pos % BLOCK_SIZE;
        let phys_id = self.seq_tables[&seq_id][logical_idx];
        let base = (layer * BLOCK_SIZE + slot) * self.kv_dim;
        let blk = &self.blocks[phys_id];
        (&blk.k[base..base + self.kv_dim], &blk.v[base..base + self.kv_dim])
    }

    /// Preempt a sequence via recompute (drops physical blocks cleanly; sequence re-enters waiting queue).
    pub fn preempt_recompute(&mut self, seq_id: u64) {
        self.preemptions += 1;
        self.free_sequence(seq_id);
    }

    /// Preempt a sequence via swap-to-CPU (copies physical KV blocks to host RAM and frees VRAM blocks).
    pub fn preempt_swap_out(&mut self, seq_id: u64) {
        self.preemptions += 1;
        if let Some(table) = self.seq_tables.get(&seq_id).cloned() {
            let saved = table
                .iter()
                .map(|&pid| {
                    let b = &self.blocks[pid];
                    (b.k.clone(), b.v.clone(), b.filled_tokens)
                })
                .collect();
            self.swapped_seqs.insert(seq_id, saved);
        }
        self.free_sequence(seq_id);
    }

    pub fn swap_in(&mut self, seq_id: u64) -> Result<(), ()> {
        let Some(saved) = self.swapped_seqs.get(&seq_id) else {
            return Ok(());
        };
        if self.free_list.len() < saved.len() {
            return Err(());
        }
        let saved = self.swapped_seqs.remove(&seq_id).unwrap();
        let mut table = Vec::with_capacity(saved.len());
        let mut total_toks = 0usize;
        for (k, v, filled) in saved {
            let pid = self.alloc_fresh_block()?;
            self.blocks[pid].k = k;
            self.blocks[pid].v = v;
            self.blocks[pid].filled_tokens = filled;
            total_toks += filled;
            table.push(pid);
        }
        self.seq_tables.insert(seq_id, table);
        self.seq_tokens.insert(seq_id, total_toks);
        Ok(())
    }

    /// Free all blocks belonging to `seq_id`, decrementing refcounts and reclaiming blocks
    /// whose refcount drops to 0. Guarantees `free_blocks == total_blocks` once all sequences drain!
    pub fn free_sequence(&mut self, seq_id: u64) {
        self.seq_tokens.remove(&seq_id);
        if let Some(table) = self.seq_tables.remove(&seq_id) {
            for phys_id in table {
                let blk = &mut self.blocks[phys_id];
                debug_assert!(blk.ref_count > 0, "double free on physical block {phys_id}");
                blk.ref_count -= 1;
                if blk.ref_count == 0 {
                    if let Some(h) = blk.prefix_hash.take() {
                        if self.prefix_index.get(&h) == Some(&phys_id) {
                            self.prefix_index.remove(&h);
                        }
                    }
                    blk.filled_tokens = 0;
                    self.free_list.push_back(phys_id);
                }
            }
        }
    }

    /// Assert zero leaks: every physical block has ref_count == 0, prefix_index is empty,
    /// and `free_blocks == total_blocks`.
    pub fn assert_zero_leaks(&self) {
        assert_eq!(
            self.free_list.len(),
            self.blocks.len(),
            "BLOCK LEAK: free={} total={}",
            self.free_list.len(),
            self.blocks.len()
        );
        assert!(
            self.prefix_index.is_empty(),
            "PREFIX CACHE LEAK: {} entries remain",
            self.prefix_index.len()
        );
        assert!(self.seq_tables.is_empty(), "SEQ TABLE LEAK");
        for b in &self.blocks {
            assert_eq!(b.ref_count, 0, "block {} ref_count={}", b.id, b.ref_count);
        }
    }

    pub fn stats(&self) -> BlockStats {
        let total = self.blocks.len();
        let free = self.free_list.len();
        let used = total - free;
        let allocated_slots: usize = self.seq_tables.values().map(|t| t.len() * BLOCK_SIZE).sum();
        let actual_tokens: usize = self.seq_tokens.values().sum();
        let fragmentation_pct = if allocated_slots == 0 {
            0.0
        } else {
            ((allocated_slots.saturating_sub(actual_tokens)) as f64 / allocated_slots as f64)
                * 100.0
        };
        let _ = (self.num_layers, self.kv_dim);
        BlockStats {
            total_blocks: total,
            free_blocks: free,
            used_blocks: used,
            cached_prefix_blocks: self.prefix_index.len(),
            prefix_cache_hits: self.prefix_cache_hits,
            prefix_cache_lookups: self.prefix_cache_lookups,
            cow_copies: self.cow_copies,
            preemptions: self.preemptions,
            utilization_pct: if total == 0 {
                0.0
            } else {
                (used as f64 / total as f64) * 100.0
            },
            fragmentation_pct,
        }
    }
}
