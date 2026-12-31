// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compact, memory-pool-accounted deferred routing table for multi-window IVF
//! builds.
//!
//! Records `(part_id, row_id)` assignments for tail partitions observed during
//! Window 0 (or the singleton routing pre-pass) without the `O(K * F)`
//! per-(partition, fragment) heap allocation explosion of `Vec<RoaringTreemap>`.
//!
//! All in-memory buffers are tracked live against the build's shared
//! [`MemoryPoolBroker`] via a [`MemoryPoolLease`] and capped at `<= 5%` of the
//! effective container memory limit (e.g. ~75 MiB at 1.5 GiB, holding ~30–38M
//! contiguous rows at `2 B/row` for `K <= 65,534`). If the RAM cap or pool
//! headroom is reached, accumulated runs flush to compact spill chunks on
//! [`OperationSpillScope`] (capped at `<= 25%` of `op_cap`) so even 50M–100M
//! row appends retain single-pass `K`-centroid scoring. Only if both RAM and
//! spill budgets are exhausted does recording degrade cleanly (`is_valid() ==
//! false`), freeing all RAM and spill bytes immediately.

use std::mem::size_of;
use std::ops::Range;
use std::sync::Arc;

use lance_core::{Error, Result};
use lance_index::vector::v3::shuffler::memory::{MemoryPoolBroker, MemoryPoolLease};
use lance_io::spill::Spill;
use roaring::RoaringTreemap;
use tokio::io::AsyncWriteExt;

use super::super::effective_memory_limit_bytes;
use super::super::input::OperationSpillScope;

const MIN_ROUTING_RAM_BUDGET_BYTES: usize = 4 * 1024 * 1024;
const MAX_ROUTING_RAM_BUDGET_BYTES: usize = 256 * 1024 * 1024;
const U16_SKIP_SENTINEL: u16 = u16::MAX;
const U32_SKIP_SENTINEL: u32 = u32::MAX;
const MAX_U16_GAP_SENTINELS: u64 = 7;
const MAX_U32_GAP_SENTINELS: u64 = 3;
const SPILL_READ_CHUNK_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RowRun {
    start_row_id: u64,
    parts_offset: u32,
    len: u32,
}

#[derive(Debug)]
enum PartBuffer {
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl PartBuffer {
    fn new(use_u16: bool) -> Self {
        if use_u16 {
            Self::U16(Vec::new())
        } else {
            Self::U32(Vec::new())
        }
    }

    fn is_u16(&self) -> bool {
        matches!(self, Self::U16(_))
    }

    fn len(&self) -> usize {
        match self {
            Self::U16(v) => v.len(),
            Self::U32(v) => v.len(),
        }
    }

    fn elem_size(&self) -> usize {
        match self {
            Self::U16(_) => size_of::<u16>(),
            Self::U32(_) => size_of::<u32>(),
        }
    }

    fn capacity_bytes(&self) -> usize {
        match self {
            Self::U16(v) => v.capacity().saturating_mul(size_of::<u16>()),
            Self::U32(v) => v.capacity().saturating_mul(size_of::<u32>()),
        }
    }

    fn used_bytes(&self) -> usize {
        self.len().saturating_mul(self.elem_size())
    }

    fn max_gap_sentinels(&self) -> u64 {
        match self {
            Self::U16(_) => MAX_U16_GAP_SENTINELS,
            Self::U32(_) => MAX_U32_GAP_SENTINELS,
        }
    }

    fn reserve(&mut self, additional: usize) {
        match self {
            Self::U16(v) => v.reserve(additional),
            Self::U32(v) => v.reserve(additional),
        }
    }

    fn push_skip(&mut self, count: usize) {
        match self {
            Self::U16(v) => v.extend(std::iter::repeat_n(U16_SKIP_SENTINEL, count)),
            Self::U32(v) => v.extend(std::iter::repeat_n(U32_SKIP_SENTINEL, count)),
        }
    }

    fn push_part(&mut self, part_id: u32) {
        match self {
            Self::U16(v) => v.push(part_id as u16),
            Self::U32(v) => v.push(part_id),
        }
    }

    fn clear_and_shrink(&mut self) {
        match self {
            Self::U16(v) => *v = Vec::new(),
            Self::U32(v) => *v = Vec::new(),
        }
    }
}

struct SpilledRoutingChunk {
    spill: Box<dyn Spill>,
    use_u16: bool,
    runs: Vec<RowRun>,
    parts_len: usize,
    parts_byte_offset: u64,
}

/// Compute the default RAM budget for [`DeferredNewRouting`]: `<= 5%` of
/// effective memory limit (clamped to `[4 MiB, 256 MiB]`), further bounded to
/// at most `1/4` of available pool headroom.
pub(super) fn default_routing_ram_budget_bytes(broker: &MemoryPoolBroker) -> usize {
    let mem_budget = effective_memory_limit_bytes().map_or(MAX_ROUTING_RAM_BUDGET_BYTES, |limit| {
        (limit / 20).clamp(
            MIN_ROUTING_RAM_BUDGET_BYTES as u64,
            MAX_ROUTING_RAM_BUDGET_BYTES as u64,
        ) as usize
    });
    match broker.available_budget_hint() {
        Some(avail) => mem_budget.min(avail / 4),
        None => mem_budget,
    }
}

/// Estimate whether `est_new_rows` can fit in [`DeferredNewRouting`]'s combined
/// RAM + spill budget so `RawVectorSource::disable_replay()` is only called
/// when single-pass routing is expected to stay valid.
pub(super) fn estimated_rows_fit_routing_budget(
    est_new_rows: usize,
    num_partitions: usize,
    ram_budget_bytes: usize,
    op_scope: Option<&OperationSpillScope>,
) -> bool {
    let elem_bytes = if num_partitions < u16::MAX as usize {
        size_of::<u16>()
    } else {
        size_of::<u32>()
    };
    let spill_budget = op_scope.map_or(0u64, |s| s.cap_bytes() / 4);
    let total_budget = (ram_budget_bytes as u64).saturating_add(spill_budget);
    // Account for ~1.25x run/gap overhead over raw partition-ID width.
    let est_bytes = (est_new_rows as u64)
        .saturating_mul(elem_bytes as u64)
        .saturating_mul(5)
        / 4;
    est_bytes <= total_budget
}

/// Compact, byte-accounted routing table for deferred `new` rows.
pub(super) struct DeferredNewRouting {
    num_partitions: usize,
    runs: Vec<RowRun>,
    parts: PartBuffer,
    per_part_counts: Vec<u64>,
    spilled_chunks: Vec<SpilledRoutingChunk>,
    spilled_bytes: u64,
    op_scope: Option<OperationSpillScope>,
    max_ram_bytes: usize,
    max_spill_bytes: u64,
    lease: MemoryPoolLease,
    valid: bool,
}

impl DeferredNewRouting {
    pub(super) fn new(
        num_partitions: usize,
        broker: &Arc<MemoryPoolBroker>,
        op_scope: Option<OperationSpillScope>,
        max_ram_bytes: usize,
    ) -> Self {
        let use_u16 = num_partitions < u16::MAX as usize;
        let max_spill_bytes = op_scope.as_ref().map_or(0, |s| s.cap_bytes() / 4);
        let counts_bytes = num_partitions.saturating_mul(size_of::<u64>());
        let mut lease = broker.empty_lease();
        let valid = max_ram_bytes > counts_bytes && lease.try_grow(counts_bytes).is_ok();
        let per_part_counts = if valid {
            vec![0u64; num_partitions]
        } else {
            Vec::new()
        };
        Self {
            num_partitions,
            runs: Vec::new(),
            parts: PartBuffer::new(use_u16),
            per_part_counts,
            spilled_chunks: Vec::new(),
            spilled_bytes: 0,
            op_scope,
            max_ram_bytes,
            max_spill_bytes,
            lease,
            valid,
        }
    }

    pub(super) fn is_valid(&self) -> bool {
        self.valid
    }

    pub(super) fn partition_count(&self, partition_id: usize) -> u64 {
        self.per_part_counts.get(partition_id).copied().unwrap_or(0)
    }

    pub(super) fn spilled_bytes(&self) -> u64 {
        self.spilled_bytes
    }

    #[cfg(test)]
    pub(super) fn reserved_bytes(&self) -> usize {
        self.lease.total_bytes()
    }

    #[cfg(test)]
    pub(super) fn spilled_chunk_count(&self) -> usize {
        self.spilled_chunks.len()
    }

    fn current_allocated_bytes(&self) -> usize {
        let spilled_meta_bytes: usize = self
            .spilled_chunks
            .iter()
            .map(|c| c.runs.capacity().saturating_mul(size_of::<RowRun>()))
            .fold(0usize, usize::saturating_add);
        self.runs
            .capacity()
            .saturating_mul(size_of::<RowRun>())
            .saturating_add(self.parts.capacity_bytes())
            .saturating_add(
                self.per_part_counts
                    .capacity()
                    .saturating_mul(size_of::<u64>()),
            )
            .saturating_add(spilled_meta_bytes)
    }

    fn plan_batch_growth(&self, entries: &[(u32, u64)]) -> (usize, usize) {
        let max_gap = self.parts.max_gap_sentinels();
        let mut last_end = self
            .runs
            .last()
            .map(|r| r.start_row_id.saturating_add(r.len as u64));
        let mut extra_runs = 0usize;
        let mut extra_parts = 0usize;
        for &(_, row_id) in entries {
            if let Some(end) = last_end
                && row_id >= end
            {
                let gap = row_id - end;
                if gap <= max_gap {
                    extra_parts = extra_parts.saturating_add(gap as usize + 1);
                    last_end = Some(row_id.saturating_add(1));
                    continue;
                }
            }
            extra_runs = extra_runs.saturating_add(1);
            extra_parts = extra_parts.saturating_add(1);
            last_end = Some(row_id.saturating_add(1));
        }
        (extra_runs, extra_parts)
    }

    fn projected_allocated_bytes(&self, extra_runs: usize, extra_parts: usize) -> usize {
        let new_runs_len = self.runs.len().saturating_add(extra_runs);
        let new_runs_cap = if new_runs_len <= self.runs.capacity() {
            self.runs.capacity()
        } else {
            new_runs_len.next_power_of_two().max(16)
        };
        let new_parts_len = self.parts.len().saturating_add(extra_parts);
        let cur_parts_cap = self.parts.capacity_bytes() / self.parts.elem_size().max(1);
        let new_parts_cap = if new_parts_len <= cur_parts_cap {
            cur_parts_cap
        } else {
            new_parts_len.next_power_of_two().max(64)
        };
        let spilled_meta_bytes: usize = self
            .spilled_chunks
            .iter()
            .map(|c| c.runs.capacity().saturating_mul(size_of::<RowRun>()))
            .fold(0usize, usize::saturating_add);
        new_runs_cap
            .saturating_mul(size_of::<RowRun>())
            .saturating_add(new_parts_cap.saturating_mul(self.parts.elem_size()))
            .saturating_add(
                self.per_part_counts
                    .capacity()
                    .saturating_mul(size_of::<u64>()),
            )
            .saturating_add(spilled_meta_bytes)
    }

    fn disable(&mut self) {
        self.valid = false;
        self.runs = Vec::new();
        self.parts.clear_and_shrink();
        self.per_part_counts = Vec::new();
        self.spilled_chunks.clear();
        self.spilled_bytes = 0;
        self.lease.free();
    }

    async fn flush_buffer_to_spill(&mut self) -> bool {
        if self.runs.is_empty() {
            return false;
        }
        let Some(scope) = self.op_scope.as_ref() else {
            return false;
        };
        let parts_bytes = self.parts.used_bytes() as u64;
        if parts_bytes == 0 || self.spilled_bytes.saturating_add(parts_bytes) > self.max_spill_bytes
        {
            return false;
        }
        let Ok((mut writer, spill)) = scope.store().new_spill().await else {
            return false;
        };
        let write_result: Result<()> = async {
            match &self.parts {
                PartBuffer::U16(v) => {
                    let mut buf = Vec::with_capacity(v.len().min(32_768) * size_of::<u16>());
                    for chunk in v.chunks(32_768) {
                        buf.clear();
                        for &p in chunk {
                            buf.extend_from_slice(&p.to_le_bytes());
                        }
                        writer.write_all(&buf).await?;
                    }
                }
                PartBuffer::U32(v) => {
                    let mut buf = Vec::with_capacity(v.len().min(16_384) * size_of::<u32>());
                    for chunk in v.chunks(16_384) {
                        buf.clear();
                        for &p in chunk {
                            buf.extend_from_slice(&p.to_le_bytes());
                        }
                        writer.write_all(&buf).await?;
                    }
                }
            }
            writer.shutdown().await?;
            Ok(())
        }
        .await;
        if write_result.is_err() {
            return false;
        }
        let mut flushed_runs = std::mem::take(&mut self.runs);
        flushed_runs.shrink_to_fit();
        let parts_len = self.parts.len();
        let use_u16 = self.parts.is_u16();
        self.parts.clear_and_shrink();
        self.spilled_bytes = self.spilled_bytes.saturating_add(parts_bytes);
        self.spilled_chunks.push(SpilledRoutingChunk {
            spill,
            use_u16,
            runs: flushed_runs,
            parts_len,
            parts_byte_offset: 0,
        });
        let actual = self.current_allocated_bytes();
        self.lease.reconcile(actual);
        true
    }

    /// Append a batch of `(part_id, row_id)` deferred entries.
    ///
    /// Never fails the build on budget exhaustion: if both RAM and spill
    /// budgets are exceeded, disables routing cleanly and frees all resources.
    pub(super) async fn record_batch(&mut self, entries: &[(u32, u64)]) -> Result<()> {
        if !self.valid || entries.is_empty() {
            return Ok(());
        }
        let (extra_runs, extra_parts) = self.plan_batch_growth(entries);
        let exceeds_u32 = self.parts.len().saturating_add(extra_parts) > u32::MAX as usize;
        let projected = self.projected_allocated_bytes(extra_runs, extra_parts);
        let fits_ram = !exceeds_u32
            && projected <= self.max_ram_bytes
            && self.lease.try_resize(projected).is_ok();
        if !fits_ram {
            if !self.flush_buffer_to_spill().await {
                self.disable();
                return Ok(());
            }
            let (extra_runs, extra_parts) = self.plan_batch_growth(entries);
            let exceeds_u32 = self.parts.len().saturating_add(extra_parts) > u32::MAX as usize;
            let projected = self.projected_allocated_bytes(extra_runs, extra_parts);
            if exceeds_u32
                || projected > self.max_ram_bytes
                || self.lease.try_resize(projected).is_err()
            {
                self.disable();
                return Ok(());
            }
        }

        let max_gap = self.parts.max_gap_sentinels();
        self.runs.reserve(extra_runs);
        self.parts.reserve(extra_parts);
        for &(part_id, row_id) in entries {
            if (part_id as usize) >= self.num_partitions {
                return Err(Error::invalid_input(format!(
                    "deferred partition id {part_id} out of range [0, {})",
                    self.num_partitions
                )));
            }
            self.per_part_counts[part_id as usize] =
                self.per_part_counts[part_id as usize].saturating_add(1);
            if let Some(last) = self.runs.last_mut() {
                let end = last.start_row_id.saturating_add(last.len as u64);
                if row_id >= end {
                    let gap = row_id - end;
                    if gap <= max_gap
                        && let Some(next_len) = last
                            .len
                            .checked_add(gap as u32)
                            .and_then(|v| v.checked_add(1))
                    {
                        if gap > 0 {
                            self.parts.push_skip(gap as usize);
                        }
                        self.parts.push_part(part_id);
                        last.len = next_len;
                        continue;
                    }
                }
            }
            let parts_offset = u32::try_from(self.parts.len())
                .map_err(|_| Error::internal("deferred routing parts_offset overflowed u32"))?;
            self.parts.push_part(part_id);
            self.runs.push(RowRun {
                start_row_id: row_id,
                parts_offset,
                len: 1,
            });
        }
        let actual = self.current_allocated_bytes();
        self.lease.reconcile(actual);
        Ok(())
    }

    /// Extract `(global_part_id, row_ids)` for all deferred rows belonging to
    /// `window` (`w_start..w_end`), merging in-memory runs and any spilled
    /// routing chunks without materializing bitmaps for other windows.
    pub(super) async fn extract_window(
        &self,
        window: Range<usize>,
    ) -> Result<Vec<(u32, RoaringTreemap)>> {
        if !self.valid || window.is_empty() {
            return Ok(Vec::new());
        }
        let mut maps = vec![RoaringTreemap::new(); window.len()];

        for chunk in &self.spilled_chunks {
            scan_spilled_chunk(chunk, &window, &mut maps).await?;
        }
        scan_runs_in_memory(&self.runs, &self.parts, &window, &mut maps);

        Ok(maps
            .into_iter()
            .enumerate()
            .filter(|(_, m)| !m.is_empty())
            .map(|(off, m)| ((window.start + off) as u32, m))
            .collect())
    }
}

fn scan_runs_in_memory(
    runs: &[RowRun],
    parts: &PartBuffer,
    window: &Range<usize>,
    maps: &mut [RoaringTreemap],
) {
    let w_start = window.start;
    let w_end = window.end;
    match parts {
        PartBuffer::U16(v) => {
            for run in runs {
                let start = run.parts_offset as usize;
                let end = start + run.len as usize;
                for (i, &p) in v[start..end].iter().enumerate() {
                    if p == U16_SKIP_SENTINEL {
                        continue;
                    }
                    let p_usize = p as usize;
                    if p_usize >= w_start && p_usize < w_end {
                        maps[p_usize - w_start].insert(run.start_row_id + i as u64);
                    }
                }
            }
        }
        PartBuffer::U32(v) => {
            for run in runs {
                let start = run.parts_offset as usize;
                let end = start + run.len as usize;
                for (i, &p) in v[start..end].iter().enumerate() {
                    if p == U32_SKIP_SENTINEL {
                        continue;
                    }
                    let p_usize = p as usize;
                    if p_usize >= w_start && p_usize < w_end {
                        maps[p_usize - w_start].insert(run.start_row_id + i as u64);
                    }
                }
            }
        }
    }
}

async fn scan_spilled_chunk(
    chunk: &SpilledRoutingChunk,
    window: &Range<usize>,
    maps: &mut [RoaringTreemap],
) -> Result<()> {
    let reader = chunk.spill.reader().await?;
    let elem_size = if chunk.use_u16 {
        size_of::<u16>()
    } else {
        size_of::<u32>()
    };
    let chunk_elems = (SPILL_READ_CHUNK_BYTES / elem_size).max(1);
    let w_start = window.start;
    let w_end = window.end;

    let mut run_idx = 0usize;
    let mut elem_offset = 0usize;
    while elem_offset < chunk.parts_len {
        let count = chunk_elems.min(chunk.parts_len - elem_offset);
        let byte_start = chunk
            .parts_byte_offset
            .saturating_add((elem_offset * elem_size) as u64);
        let byte_end = byte_start.saturating_add((count * elem_size) as u64);
        let bytes = reader.get_range_u64(byte_start..byte_end).await?;
        let slice_end = elem_offset + count;

        while run_idx < chunk.runs.len() {
            let run = chunk.runs[run_idx];
            let run_start = run.parts_offset as usize;
            let run_end = run_start + run.len as usize;
            if run_end <= elem_offset {
                run_idx += 1;
                continue;
            }
            if run_start >= slice_end {
                break;
            }
            let lo = run_start.max(elem_offset);
            let hi = run_end.min(slice_end);
            for pos in lo..hi {
                let rel_elem = pos - elem_offset;
                let off = rel_elem * elem_size;
                let p_opt = if chunk.use_u16 {
                    let p = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
                    (p != U16_SKIP_SENTINEL).then_some(p as usize)
                } else {
                    let p = u32::from_le_bytes([
                        bytes[off],
                        bytes[off + 1],
                        bytes[off + 2],
                        bytes[off + 3],
                    ]);
                    (p != U32_SKIP_SENTINEL).then_some(p as usize)
                };
                if let Some(p_usize) = p_opt
                    && p_usize >= w_start
                    && p_usize < w_end
                {
                    let row_id = run.start_row_id + (pos - run_start) as u64;
                    maps[p_usize - w_start].insert(row_id);
                }
            }
            if run_end <= slice_end {
                run_idx += 1;
            } else {
                break;
            }
        }
        elem_offset = slice_end;
    }
    Ok(())
}
