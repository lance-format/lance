// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Snapshot-exact MVCC superseded-row log for MemWAL primary-key overrides.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{OnceLock, RwLock};

use super::RowPosition;

const CHUNK_SHIFT: usize = 12;
const CHUNK_ROWS: usize = 1 << CHUNK_SHIFT; // 4,096 rows per chunk (16 KiB)
const INLINE_CHUNKS: usize = 1024; // lock-free fast path up to 4,194,304 rows
const INLINE_ROW_LIMIT: u64 = (INLINE_CHUNKS * CHUNK_ROWS) as u64;

struct SupersededChunk {
    /// `0` means not superseded; `k > 0` means superseded at row position `k - 1`.
    superseded_at_plus_one: Box<[AtomicU32; CHUNK_ROWS]>,
}

impl SupersededChunk {
    fn new() -> Self {
        let mut vec = Vec::with_capacity(CHUNK_ROWS);
        vec.resize_with(CHUNK_ROWS, || AtomicU32::new(0));
        let boxed_slice: Box<[AtomicU32]> = vec.into_boxed_slice();
        let boxed_arr: Box<[AtomicU32; CHUNK_ROWS]> = boxed_slice
            .try_into()
            .unwrap_or_else(|_| unreachable!("length equals CHUNK_ROWS"));
        Self {
            superseded_at_plus_one: boxed_arr,
        }
    }

    fn heap_bytes() -> usize {
        CHUNK_ROWS * std::mem::size_of::<AtomicU32>()
    }
}

/// Lock-free (on the reader hot path) snapshot-exact log mapping each superseded
/// physical [`RowPosition`] to the earliest physical [`RowPosition`] that
/// superseded it (via PK upsert or tombstone).
///
/// Allocates `0` heap bytes while the memtable is append-only. Positions beyond
/// the inline chunk directory (`>= 4,194,304`) are retained exactly in the
/// `overflow` map (never dropped); completeness only flips to `false` on
/// `IndexStore` when a non-built-in primary-key plugin reports a rewrite without
/// supplying exact superseded positions.
#[doc(hidden)]
#[derive(Default)]
pub struct SupersededLog {
    has_any: AtomicBool,
    inline_chunks: OnceLock<Box<[OnceLock<SupersededChunk>]>>,
    overflow: RwLock<HashMap<RowPosition, RowPosition>>,
    has_overflow: AtomicBool,
    resident_bytes: AtomicUsize,
}

impl std::fmt::Debug for SupersededLog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SupersededLog")
            .field("has_any", &self.has_any.load(Ordering::Relaxed))
            .field("resident_bytes", &self.resident_bytes())
            .finish()
    }
}

impl SupersededLog {
    /// Create an empty log (`0` heap bytes).
    #[doc(hidden)]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record that `old_pos` was superseded by `new_pos` (`old_pos < new_pos`).
    ///
    /// If `old_pos` was already recorded with a later `new_pos`, retains the
    /// earliest superseding position so every historical snapshot `max_visible`
    /// remains exact.
    #[doc(hidden)]
    pub fn record(&self, old_pos: RowPosition, new_pos: RowPosition) {
        if old_pos >= new_pos {
            return;
        }
        if old_pos < INLINE_ROW_LIMIT && new_pos < (u32::MAX as u64) {
            let dir = self.inline_chunks.get_or_init(|| {
                let mut v = Vec::with_capacity(INLINE_CHUNKS);
                v.resize_with(INLINE_CHUNKS, OnceLock::new);
                self.resident_bytes.fetch_add(
                    INLINE_CHUNKS * std::mem::size_of::<OnceLock<SupersededChunk>>(),
                    Ordering::Relaxed,
                );
                v.into_boxed_slice()
            });
            let chunk_idx = (old_pos as usize) >> CHUNK_SHIFT;
            let in_chunk = (old_pos as usize) & (CHUNK_ROWS - 1);
            let chunk = dir[chunk_idx].get_or_init(|| {
                self.resident_bytes
                    .fetch_add(SupersededChunk::heap_bytes(), Ordering::Relaxed);
                SupersededChunk::new()
            });
            let encoded = (new_pos as u32) + 1;
            let slot = &chunk.superseded_at_plus_one[in_chunk];
            let mut cur = slot.load(Ordering::Acquire);
            loop {
                if cur != 0 && cur <= encoded {
                    break;
                }
                match slot.compare_exchange_weak(cur, encoded, Ordering::AcqRel, Ordering::Acquire)
                {
                    Ok(_) => break,
                    Err(actual) => cur = actual,
                }
            }
        } else {
            let mut map = self.overflow.write().unwrap_or_else(|e| e.into_inner());
            let prev_cap = map.capacity();
            map.entry(old_pos)
                .and_modify(|existing| {
                    if new_pos < *existing {
                        *existing = new_pos;
                    }
                })
                .or_insert(new_pos);
            let new_cap = map.capacity();
            if new_cap > prev_cap {
                let delta = (new_cap - prev_cap)
                    * (std::mem::size_of::<RowPosition>() * 2 + std::mem::size_of::<usize>());
                self.resident_bytes.fetch_add(delta, Ordering::Relaxed);
            }
            self.has_overflow.store(true, Ordering::Release);
        }
        self.has_any.store(true, Ordering::Release);
    }

    /// Whether `pos` has been superseded by another version visible at or
    /// before `max_visible`.
    #[doc(hidden)]
    #[inline]
    pub fn is_superseded(&self, pos: RowPosition, max_visible: RowPosition) -> bool {
        if !self.has_any.load(Ordering::Acquire) {
            return false;
        }
        if pos < INLINE_ROW_LIMIT
            && let Some(dir) = self.inline_chunks.get()
        {
            let chunk_idx = (pos as usize) >> CHUNK_SHIFT;
            if let Some(chunk) = dir[chunk_idx].get() {
                let in_chunk = (pos as usize) & (CHUNK_ROWS - 1);
                let s = chunk.superseded_at_plus_one[in_chunk].load(Ordering::Acquire);
                if s != 0 && ((s - 1) as u64) <= max_visible {
                    return true;
                }
            }
        }
        if self.has_overflow.load(Ordering::Acquire) {
            let map = self.overflow.read().unwrap_or_else(|e| e.into_inner());
            if let Some(&superseded_at) = map.get(&pos) {
                return superseded_at <= max_visible;
            }
        }
        false
    }

    /// Whether any superseded position has ever been recorded.
    #[doc(hidden)]
    #[inline]
    pub fn has_any(&self) -> bool {
        self.has_any.load(Ordering::Acquire)
    }

    /// Heap bytes owned by this log (`0` when append-only).
    #[doc(hidden)]
    #[inline]
    pub fn resident_bytes(&self) -> usize {
        self.resident_bytes.load(Ordering::Relaxed)
    }

    /// Estimate the worst-case heap growth (including transient SwissTable
    /// rehash overlap on `overflow`) when inserting a batch of `rows` rows
    /// starting at physical offset `total_rows_before`.
    ///
    /// Inspects `inline_chunks` and `overflow` independently so a populated
    /// `overflow` map never masks an uninitialized `inline_chunks` directory
    /// (and vice versa), and handles batches starting below `INLINE_ROW_LIMIT`
    /// that cross `INLINE_ROW_LIMIT` (`4,194,304`) and supersede their own
    /// earlier overflow rows.
    pub(crate) fn estimate_growth_bytes(&self, total_rows_before: u64, rows: usize) -> usize {
        if rows == 0 {
            return 0;
        }
        let total_rows_after = total_rows_before.saturating_add(rows as u64);
        let mut growth = 0usize;

        // 1. Inline chunk directory + unallocated chunks for positions `< INLINE_ROW_LIMIT`.
        let max_inline_rows = total_rows_after.min(INLINE_ROW_LIMIT) as usize;
        if max_inline_rows > 0 && total_rows_before < (u32::MAX as u64) {
            let eligible_chunks = max_inline_rows.div_ceil(CHUNK_ROWS).min(INLINE_CHUNKS);
            match self.inline_chunks.get() {
                None => {
                    let dir_bytes = INLINE_CHUNKS
                        .saturating_mul(std::mem::size_of::<OnceLock<SupersededChunk>>());
                    let new_chunks = eligible_chunks.min(rows);
                    growth = growth
                        .saturating_add(dir_bytes)
                        .saturating_add(new_chunks.saturating_mul(SupersededChunk::heap_bytes()));
                }
                Some(dir) => {
                    let unallocated = dir[..eligible_chunks]
                        .iter()
                        .filter(|slot| slot.get().is_none())
                        .count();
                    let new_chunks = unallocated.min(rows);
                    growth = growth
                        .saturating_add(new_chunks.saturating_mul(SupersededChunk::heap_bytes()));
                }
            }
        }

        // 2. Overflow `HashMap<RowPosition, RowPosition>` for positions `>= INLINE_ROW_LIMIT`
        // (or `new_pos >= u32::MAX`).
        let overflow_candidates = if total_rows_after > INLINE_ROW_LIMIT {
            (total_rows_after - INLINE_ROW_LIMIT).min(rows as u64) as usize
        } else {
            0
        };
        let large_new_pos_candidates = if total_rows_after >= (u32::MAX as u64) {
            rows
        } else {
            0
        };
        let max_overflow_inserts = overflow_candidates.max(large_new_pos_candidates);
        if max_overflow_inserts > 0 {
            let map = self.overflow.read().unwrap_or_else(|e| e.into_inner());
            let cur_len = map.len();
            let cur_cap = map.capacity();
            drop(map);

            let new_len = cur_len.saturating_add(max_overflow_inserts);
            if new_len > cur_cap {
                // Hashbrown SwissTable bucket count is a power of two >= ceil(new_len * 8 / 7),
                // min 4 (or 8 for small maps). Each bucket holds `(K, V)` (16 B) + 1 control byte.
                let table_bytes = |cap: usize| -> usize {
                    if cap == 0 {
                        return 0;
                    }
                    let buckets = cap
                        .saturating_mul(8)
                        .div_ceil(7)
                        .max(8)
                        .checked_next_power_of_two()
                        .unwrap_or(usize::MAX);
                    buckets
                        .saturating_mul(std::mem::size_of::<RowPosition>() * 2 + 1)
                        .saturating_add(16)
                };
                let next_cap = new_len
                    .saturating_mul(8)
                    .div_ceil(7)
                    .max(8)
                    .checked_next_power_of_two()
                    .unwrap_or(new_len);
                // Rehash holds old table + new table simultaneously; also bound
                // `SupersededLog::resident_bytes`'s reported delta.
                let rehash_peak = table_bytes(cur_cap).saturating_add(table_bytes(next_cap));
                let resident_delta = next_cap.saturating_sub(cur_cap).saturating_mul(
                    std::mem::size_of::<RowPosition>() * 2 + std::mem::size_of::<usize>(),
                );
                growth = growth.saturating_add(rehash_peak.max(resident_delta));
            }
        }

        growth
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use arrow_array::{
        Array, FixedSizeListArray, Float32Array, Int32Array, RecordBatch, StringArray,
    };
    use arrow_schema::{DataType, Field, Schema};
    use lance_arrow::FixedSizeListArrayExt;
    use lance_core::datatypes::{FieldId, Schema as LanceSchema};

    use crate::dataset::mem_wal::index::{
        FlushContext, FlushOutcome, IndexStore, MemIndex, MemIndexSpec, MemMatches, MemQuery,
        RankedMatch, SearchContext, VectorMemQuery,
    };
    use crate::dataset::mem_wal::memtable::batch_store::BatchStore;
    use crate::dataset::mem_wal::memtable::scanner::MemTableScanner;

    #[test]
    fn test_superseded_log_basic_and_overflow() {
        let log = SupersededLog::new();
        assert!(!log.has_any());
        assert_eq!(log.resident_bytes(), 0);
        assert!(!log.is_superseded(0, 100));

        // Recording old_pos >= new_pos is a no-op.
        log.record(5, 5);
        log.record(6, 4);
        assert!(!log.has_any());
        assert_eq!(log.resident_bytes(), 0);

        // Record later superseding position first, then earlier -> must keep earliest.
        log.record(10, 50);
        assert!(log.has_any());
        assert!(log.resident_bytes() > 0);
        assert!(!log.is_superseded(10, 49));
        assert!(log.is_superseded(10, 50));

        log.record(10, 20);
        assert!(!log.is_superseded(10, 19));
        assert!(log.is_superseded(10, 20));
        assert!(log.is_superseded(10, 50));

        // Overflow path (> INLINE_ROW_LIMIT).
        let big_old = INLINE_ROW_LIMIT + 7;
        let big_new1 = big_old + 100;
        let big_new2 = big_old + 10;
        log.record(big_old, big_new1);
        assert!(!log.is_superseded(big_old, big_new1 - 1));
        assert!(log.is_superseded(big_old, big_new1));
        log.record(big_old, big_new2);
        assert!(!log.is_superseded(big_old, big_new2 - 1));
        assert!(log.is_superseded(big_old, big_new2));
    }

    #[derive(Debug)]
    struct MockSupersededVectorIndex {
        col: String,
        rows: std::sync::RwLock<Vec<(RowPosition, Vec<f32>)>>,
    }

    impl MockSupersededVectorIndex {
        fn new(col: &str) -> Self {
            Self {
                col: col.to_string(),
                rows: std::sync::RwLock::new(Vec::new()),
            }
        }

        fn run_search(
            &self,
            vq: &VectorMemQuery,
            ctx: &SearchContext,
            superseded: Option<&SupersededLog>,
        ) -> MemMatches {
            let qv = vq.vector.value(0);
            let q = qv.as_any().downcast_ref::<Float32Array>().unwrap().values();
            let guard = self.rows.read().unwrap();
            let mut scored: Vec<RankedMatch> = guard
                .iter()
                .filter(|(pos, _)| *pos <= ctx.max_visible)
                .filter(|(pos, _)| {
                    !superseded.is_some_and(|log| log.is_superseded(*pos, ctx.max_visible))
                })
                .map(|(pos, v)| {
                    let d: f32 = q.iter().zip(v.iter()).map(|(a, b)| (a - b) * (a - b)).sum();
                    RankedMatch::new(*pos, d)
                })
                .collect();
            scored.sort_by(|a, b| a.score.total_cmp(&b.score));
            scored.truncate(vq.k);
            MemMatches::ranked(scored)
        }
    }

    #[lance_derive::async_trait]
    impl MemIndex for MockSupersededVectorIndex {
        fn columns(&self) -> &[String] {
            std::slice::from_ref(&self.col)
        }

        fn can_answer(&self, query: &dyn MemQuery) -> bool {
            query.as_any().is::<VectorMemQuery>()
        }

        fn insert(&self, batch: &RecordBatch, row_offset: RowPosition) -> lance_core::Result<()> {
            let fsl = batch
                .column_by_name(&self.col)
                .unwrap()
                .as_any()
                .downcast_ref::<FixedSizeListArray>()
                .unwrap();
            let vals = fsl
                .values()
                .as_any()
                .downcast_ref::<Float32Array>()
                .unwrap()
                .values();
            let dim = fsl.value_length() as usize;
            let mut guard = self.rows.write().unwrap();
            for i in 0..fsl.len() {
                if !fsl.is_null(i) {
                    let start = (fsl.offset() + i) * dim;
                    guard.push((row_offset + i as u64, vals[start..start + dim].to_vec()));
                }
            }
            Ok(())
        }

        fn resident_bytes(&self) -> usize {
            64
        }

        fn search(
            &self,
            query: &dyn MemQuery,
            ctx: &SearchContext,
        ) -> lance_core::Result<Option<MemMatches>> {
            let Some(vq) = query.as_any().downcast_ref::<VectorMemQuery>() else {
                return Ok(None);
            };
            Ok(Some(self.run_search(vq, ctx, None)))
        }

        async fn flush(&self, _ctx: &FlushContext<'_>) -> lance_core::Result<FlushOutcome> {
            Ok(FlushOutcome::Skip)
        }

        fn supports_superseded_filtering(&self) -> bool {
            true
        }

        fn search_with_superseded_opt(
            &self,
            query: &dyn MemQuery,
            ctx: &SearchContext,
            superseded: Option<&SupersededLog>,
        ) -> lance_core::Result<Option<MemMatches>> {
            let Some(vq) = query.as_any().downcast_ref::<VectorMemQuery>() else {
                return Ok(None);
            };
            Ok(Some(self.run_search(vq, ctx, superseded)))
        }
    }

    #[tokio::test]
    async fn test_scanner_dedup_vs_raw_and_intra_batch_pk_rewrites() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("pk", DataType::Int32, false),
            Field::new("tag", DataType::Utf8, false),
            Field::new(
                "vec",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
                true,
            ),
        ]));
        let lance_schema = LanceSchema::try_from(schema.as_ref()).unwrap();
        let mut store = IndexStore::from_specs(
            &[MemIndexSpec::btree("pk_idx", 0, "pk")],
            &lance_schema,
            16,
            4,
        )
        .unwrap();
        store.enable_pk_index(&[("pk".to_string(), FieldId::from(0))]);
        store.add_index(
            "vec_idx".to_string(),
            Arc::new(MockSupersededVectorIndex::new("vec")),
        );

        let batch_store = Arc::new(BatchStore::with_capacity(4));

        // Batch 1: pk=1 (pos 0, near query), pk=1 intra-batch override (pos 1, far), pk=2 (pos 2, mid)
        let b1 = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 1, 2])),
                Arc::new(StringArray::from(vec!["v0", "v1", "v2"])),
                Arc::new(
                    FixedSizeListArray::try_new_from_values(
                        Float32Array::from(vec![
                            0.0, 0.0, 0.0, 0.0, // pos 0 (pk=1, superseded by pos 1)
                            10.0, 0.0, 0.0, 0.0, // pos 1 (pk=1, superseded later by pos 3)
                            2.0, 0.0, 0.0, 0.0, // pos 2 (pk=2, live)
                        ]),
                        4,
                    )
                    .unwrap(),
                ),
            ],
        )
        .unwrap();
        let (pos1, off1, _) = batch_store.append(b1.clone()).unwrap();
        store
            .insert_with_batch_position(&b1, off1, Some(pos1))
            .unwrap();

        // Batch 2: pk=1 rewritten again (pos 3, distance=1.0)
        let b2 = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1])),
                Arc::new(StringArray::from(vec!["v3"])),
                Arc::new(
                    FixedSizeListArray::try_new_from_values(
                        Float32Array::from(vec![1.0, 0.0, 0.0, 0.0]),
                        4,
                    )
                    .unwrap(),
                ),
            ],
        )
        .unwrap();
        let (pos2, off2, _) = batch_store.append(b2.clone()).unwrap();
        store
            .insert_with_batch_position(&b2, off2, Some(pos2))
            .unwrap();

        assert!(store.pk_has_overrides());
        assert!(store.superseded_log_is_complete());
        let log = store.superseded_log();
        assert!(log.is_superseded(0, 1));
        assert!(!log.is_superseded(0, 0));
        assert!(log.is_superseded(1, 3));
        assert!(!log.is_superseded(1, 2));
        assert!(!log.is_superseded(2, 3));
        assert!(!log.is_superseded(3, 3));

        let store = Arc::new(store);
        let q_arr = Float32Array::from(vec![0.0, 0.0, 0.0, 0.0]);
        let ctx = datafusion::prelude::SessionContext::new();

        fn plan_contains(plan: &dyn datafusion::physical_plan::ExecutionPlan, name: &str) -> bool {
            if plan.name() == name {
                return true;
            }
            plan.children()
                .iter()
                .any(|child| plan_contains(child.as_ref(), name))
        }

        fn extract_tags(batches: &[RecordBatch]) -> Vec<String> {
            batches
                .iter()
                .flat_map(|b| {
                    let col = b
                        .column_by_name("tag")
                        .unwrap()
                        .as_any()
                        .downcast_ref::<StringArray>()
                        .unwrap();
                    (0..col.len())
                        .map(|i| col.value(i).to_string())
                        .collect::<Vec<_>>()
                })
                .collect()
        }

        // 1. Production PK dedup path (`with_pk_columns` + `create_plan`):
        //    MUST select `VectorIndexExec` (not brute force) and suppress stale
        //    nearest pos 0 ("v0") and stale pos 1 ("v1") BEFORE top-k, returning
        //    live pos 3 ("v3", dist 1.0) and pos 2 ("v2", dist 2.0).
        let mut dedup_scanner =
            MemTableScanner::new(batch_store.clone(), store.clone(), schema.clone());
        dedup_scanner
            .with_pk_columns(vec!["pk".to_string()])
            .nearest("vec", &q_arr, 2)
            .unwrap()
            .with_row_address();
        let plan = dedup_scanner.create_plan().await.unwrap();
        assert!(
            plan_contains(plan.as_ref(), "VectorIndexExec"),
            "expected VectorIndexExec on complete SupersededLog, got: {:?}",
            plan
        );
        assert!(
            !plan_contains(plan.as_ref(), "MemTableBruteForceVectorExec"),
            "unexpected brute-force fallback on complete SupersededLog"
        );
        let batches = datafusion::physical_plan::collect(plan, ctx.task_ctx())
            .await
            .unwrap();
        let mut dedup_tags = extract_tags(&batches);
        dedup_tags.sort();
        assert_eq!(dedup_tags, vec!["v2".to_string(), "v3".to_string()]);

        // 2. Historical snapshot (`readable_count = 1`, `max_visible = 2`):
        //    Batch 2 (pos 3) is NOT visible yet. pos 0 IS superseded by pos 1
        //    (within batch 1), while pos 1 ("v1", dist 10.0) and pos 2 ("v2",
        //    dist 2.0) are live. Must still select `VectorIndexExec`.
        let mut hist_scanner = MemTableScanner::new_at_readable_count(
            batch_store.clone(),
            store.clone(),
            schema.clone(),
            1,
        );
        hist_scanner
            .with_pk_columns(vec!["pk".to_string()])
            .nearest("vec", &q_arr, 2)
            .unwrap()
            .with_row_address();
        let hist_plan = hist_scanner.create_plan().await.unwrap();
        assert!(
            plan_contains(hist_plan.as_ref(), "VectorIndexExec"),
            "expected VectorIndexExec on historical snapshot, got: {:?}",
            hist_plan
        );
        let hist_batches = datafusion::physical_plan::collect(hist_plan, ctx.task_ctx())
            .await
            .unwrap();
        let mut hist_tags = extract_tags(&hist_batches);
        hist_tags.sort();
        assert_eq!(hist_tags, vec!["v1".to_string(), "v2".to_string()]);

        // 3. Raw scan (no `with_pk_columns`): MUST select `VectorIndexExec` with
        //    `dedup_pk = false` and retain superseded pos 0 ("v0") as nearest!
        let mut raw_scanner =
            MemTableScanner::new(batch_store.clone(), store.clone(), schema.clone());
        raw_scanner
            .nearest("vec", &q_arr, 2)
            .unwrap()
            .with_row_address();
        let raw_plan = raw_scanner.create_plan().await.unwrap();
        assert!(
            plan_contains(raw_plan.as_ref(), "VectorIndexExec"),
            "expected VectorIndexExec on raw scan, got: {:?}",
            raw_plan
        );
        let raw_batches = datafusion::physical_plan::collect(raw_plan, ctx.task_ctx())
            .await
            .unwrap();
        let mut raw_tags = extract_tags(&raw_batches);
        raw_tags.sort();
        assert_eq!(raw_tags, vec!["v0".to_string(), "v3".to_string()]);

        // 4. Incomplete `SupersededLog` fallback: once marked incomplete (e.g.,
        //    non-built-in PK plugin rewrite), `with_pk_columns` + `create_plan`
        //    MUST fall back to `MemTableBruteForceVectorExec` (NOT `VectorIndexExec`)
        //    and still return exact deduplicated results ["v3", "v2"].
        store.mark_pk_overrides(true, false);
        assert!(!store.superseded_log_is_complete());
        let mut fallback_scanner =
            MemTableScanner::new(batch_store.clone(), store.clone(), schema.clone());
        fallback_scanner
            .with_pk_columns(vec!["pk".to_string()])
            .nearest("vec", &q_arr, 2)
            .unwrap()
            .with_row_address();
        let fallback_plan = fallback_scanner.create_plan().await.unwrap();
        assert!(
            plan_contains(fallback_plan.as_ref(), "MemTableBruteForceVectorExec"),
            "expected MemTableBruteForceVectorExec fallback on incomplete log, got: {:?}",
            fallback_plan
        );
        assert!(
            !plan_contains(fallback_plan.as_ref(), "VectorIndexExec"),
            "VectorIndexExec must not be selected when SupersededLog is incomplete"
        );
        let fallback_batches = datafusion::physical_plan::collect(fallback_plan, ctx.task_ctx())
            .await
            .unwrap();
        let mut fallback_tags = extract_tags(&fallback_batches);
        fallback_tags.sort();
        assert_eq!(fallback_tags, vec!["v2".to_string(), "v3".to_string()]);
    }
}
