// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Concurrent row-lineage carry-over and spill placement for compaction.
//!
//! Uses [`CompactionIoPool`] so spilled lineage reads, non-inline deletion
//! reads, and spilled lineage writes share one [`ScanScheduler`] per
//! underlying store and stay within each store's concurrency limit and
//! [`ConstrainedCompactionPolicy`] bounds.

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use futures::stream::FuturesOrdered;
use futures::{StreamExt, TryStreamExt};
use lance_core::utils::deletion::DeletionVector;
use lance_core::{Error, Result};
use lance_table::format::{
    Fragment, ROW_CREATED_AT_VERSION_FIELD_ID, ROW_ID_FIELD_ID,
    ROW_LAST_UPDATED_AT_VERSION_FIELD_ID, RowDatasetVersionMeta, RowDatasetVersionSequence,
    RowIdMeta,
};
use lance_table::rowids::RowIdSequence;

use tokio::sync::Semaphore;

use super::budget::ConstrainedCompactionPolicy;
use super::io_pool::{ByteBudget, ByteBudgetGuard, CompactionIoPool};
use crate::Table;
use crate::io::deletion::read_table_deletion_file;
use crate::rowids::{
    PlacedRowLineage, RowLineage, RowVersionKind, inline_row_lineage_max_bytes,
    load_row_id_sequence, load_row_id_sequence_with_scheduler, load_row_version_sequence,
    load_row_version_sequence_with_scheduler, place_row_lineage,
};

const MAX_LINEAGE_READ_CONCURRENCY: usize = 32;
const MAX_LINEAGE_SPILL_CONCURRENCY: usize = 16;
const SPILL_BYTE_BUDGET_BYTES: u64 = 64 * 1024 * 1024;
const ESTIMATED_BYTES_PER_SPILLED_ROW: u64 = 24;

type FragmentLineage = (
    RowIdSequence,
    RowDatasetVersionSequence,
    RowDatasetVersionSequence,
);

fn collect_lineage_base_ids(fragments: &[Fragment]) -> Result<HashSet<Option<u32>>> {
    let mut base_ids = HashSet::new();
    for frag in fragments {
        if matches!(frag.row_id_meta, Some(RowIdMeta::Column))
            && let Some(file) = frag.row_lineage_file(ROW_ID_FIELD_ID)?
        {
            base_ids.insert(file.base_id);
        }
        if matches!(
            frag.created_at_version_meta,
            Some(RowDatasetVersionMeta::Column)
        ) && let Some(file) = frag.row_lineage_file(ROW_CREATED_AT_VERSION_FIELD_ID)?
        {
            base_ids.insert(file.base_id);
        }
        if matches!(
            frag.last_updated_at_version_meta,
            Some(RowDatasetVersionMeta::Column)
        ) && let Some(file) = frag.row_lineage_file(ROW_LAST_UPDATED_AT_VERSION_FIELD_ID)?
        {
            base_ids.insert(file.base_id);
        }
        if let Some(del) = &frag.deletion_file
            && del.inline.is_none()
        {
            base_ids.insert(del.base_id);
        }
    }
    Ok(base_ids)
}

async fn load_fragment_row_ids(
    dataset: &Table,
    frag: &Fragment,
    io_pool: &CompactionIoPool,
) -> Result<Arc<RowIdSequence>> {
    if matches!(frag.row_id_meta, Some(RowIdMeta::Column)) {
        let base_id = frag
            .row_lineage_file(ROW_ID_FIELD_ID)?
            .and_then(|file| file.base_id);
        let (_permit, scheduler) = io_pool.acquire_store_permit(dataset, base_id).await?;
        load_row_id_sequence_with_scheduler(dataset, frag, Some(scheduler)).await
    } else {
        load_row_id_sequence(dataset, frag).await
    }
}

async fn load_fragment_version(
    dataset: &Table,
    frag: &Fragment,
    kind: RowVersionKind,
    io_pool: &CompactionIoPool,
) -> Result<Option<Arc<RowDatasetVersionSequence>>> {
    let meta = match kind {
        RowVersionKind::CreatedAt => &frag.created_at_version_meta,
        RowVersionKind::LastUpdatedAt => &frag.last_updated_at_version_meta,
    };
    if matches!(meta, Some(RowDatasetVersionMeta::Column)) {
        let base_id = frag
            .row_lineage_file(kind.field_id())?
            .and_then(|file| file.base_id);
        let (_permit, scheduler) = io_pool.acquire_store_permit(dataset, base_id).await?;
        load_row_version_sequence_with_scheduler(dataset, frag, kind, Some(scheduler)).await
    } else {
        load_row_version_sequence(dataset, frag, kind).await
    }
}

pub(super) async fn load_fragment_deletions(
    dataset: &Table,
    frag: &Fragment,
    io_pool: &CompactionIoPool,
) -> Result<Option<Arc<DeletionVector>>> {
    match &frag.deletion_file {
        None => Ok(None),
        Some(del) if del.inline.is_some() => read_table_deletion_file(dataset, frag.id, del)
            .await
            .map(Some),
        Some(del) => {
            // Deletion GETs bypass the scheduler. One scheduled read can
            // consume the entire store budget, so wait for exclusive access.
            let slot = io_pool.slot_for_base(dataset, del.base_id).await?;
            let count = u32::try_from(slot.parallelism)
                .map_err(|_| Error::internal("store parallelism exceeds deletion permit range"))?;
            let _permits = slot
                .permits
                .acquire_many(count)
                .await
                .map_err(|_| Error::internal("compaction I/O pool semaphore closed"))?;
            read_table_deletion_file(dataset, frag.id, del)
                .await
                .map(Some)
        }
    }
}

async fn load_fragment_lineage(
    dataset: &Table,
    frag: &Fragment,
    io_pool: &CompactionIoPool,
) -> Result<FragmentLineage> {
    // Each branch acquires its permits in one step and drops them immediately after
    // its own I/O completes, so `try_join!` cannot deadlock even at permit = 1.
    let (row_ids, raw_created, raw_updated, deletions) = futures::try_join!(
        load_fragment_row_ids(dataset, frag, io_pool),
        load_fragment_version(dataset, frag, RowVersionKind::CreatedAt, io_pool),
        load_fragment_version(dataset, frag, RowVersionKind::LastUpdatedAt, io_pool),
        load_fragment_deletions(dataset, frag, io_pool),
    )?;

    // Default the way readers do: created-at to version 1, last-updated-at to
    // created-at.
    let mut created_at = match raw_created {
        Some(sequence) => sequence.as_ref().clone(),
        None => RowDatasetVersionSequence::from_uniform_row_count(row_ids.len(), 1),
    };
    let mut last_updated_at = match raw_updated {
        Some(sequence) => sequence.as_ref().clone(),
        None => created_at.clone(),
    };
    let mut row_ids = Arc::unwrap_or_clone(row_ids);

    // Mask deleted rows immediately and drop the deletion vector.
    if let Some(deletions) = deletions {
        match deletions.as_ref() {
            DeletionVector::NoDeletions => {}
            DeletionVector::Bitmap(bitmap) => {
                row_ids.mask(bitmap.iter())?;
                created_at.mask(bitmap.iter())?;
                last_updated_at.mask(bitmap.iter())?;
            }
            DeletionVector::Set(_) => {
                let sorted: Vec<u32> = deletions.to_sorted_iter().collect();
                row_ids.mask(sorted.iter().copied())?;
                created_at.mask(sorted.iter().copied())?;
                last_updated_at.mask(sorted.iter().copied())?;
            }
        }
    }

    Ok((row_ids, created_at, last_updated_at))
}

/// Carry the stable row ids and per-row versions of `old_fragments` over to
/// output fragments of `chunk_sizes` rows each, in exact input order.
pub(super) async fn compute_row_lineage_with_policy(
    dataset: &Table,
    old_fragments: &[Fragment],
    chunk_sizes: &[u64],
    constrained_policy: Option<ConstrainedCompactionPolicy>,
) -> Result<Vec<RowLineage>> {
    let io_pool = CompactionIoPool::new(constrained_policy);
    let base_ids = collect_lineage_base_ids(old_fragments)?;
    let (max_parallelism, _) = io_pool.prewarm_bases(dataset, base_ids).await?;
    let window = if io_pool.is_constrained() {
        1
    } else {
        max_parallelism.clamp(1, MAX_LINEAGE_READ_CONCURRENCY)
    };

    let loaded: Vec<FragmentLineage> = futures::stream::iter(0..old_fragments.len())
        .map(|idx| load_fragment_lineage(dataset, &old_fragments[idx], &io_pool))
        .buffered(window)
        .try_collect()
        .await?;

    let mut old_sequences = Vec::with_capacity(loaded.len());
    let mut old_created_at_sequences = Vec::with_capacity(loaded.len());
    let mut old_last_updated_sequences = Vec::with_capacity(loaded.len());
    for (row_ids, created_at, last_updated_at) in loaded {
        old_sequences.push(row_ids);
        old_created_at_sequences.push(created_at);
        old_last_updated_sequences.push(last_updated_at);
    }

    debug_assert_eq!(
        { old_sequences.iter().map(|seq| seq.len()).sum::<u64>() },
        { chunk_sizes.iter().sum::<u64>() },
        "{:?}",
        old_sequences
    );

    let new_row_ids =
        lance_table::rowids::rechunk_sequences(old_sequences, chunk_sizes.iter().copied(), false)?;
    let new_created_at = lance_table::rowids::version::rechunk_version_sequences(
        old_created_at_sequences,
        chunk_sizes.iter().copied(),
        false,
    )?;
    let new_last_updated_at = lance_table::rowids::version::rechunk_version_sequences(
        old_last_updated_sequences,
        chunk_sizes.iter().copied(),
        false,
    )?;

    Ok(new_row_ids
        .into_iter()
        .zip(new_created_at)
        .zip(new_last_updated_at)
        .map(|((row_ids, created_at), last_updated_at)| RowLineage {
            row_ids,
            created_at,
            last_updated_at,
        })
        .collect())
}

async fn place_one_lineage(
    dataset: &Table,
    permits: &Semaphore,
    cancel: &AtomicBool,
    idx: usize,
    lineage: RowLineage,
    _mem_guard: ByteBudgetGuard,
) -> Result<Option<(usize, PlacedRowLineage)>> {
    if cancel.load(Ordering::Acquire) {
        return Ok(None);
    }
    let _permit = permits
        .acquire()
        .await
        .map_err(|_| Error::internal("compaction row-lineage semaphore closed"))?;
    if cancel.load(Ordering::Acquire) {
        return Ok(None);
    }
    let placed = place_row_lineage(dataset, &lineage).await?;
    Ok(Some((idx, placed)))
}

async fn delete_orphaned_lineage_files(dataset: &Table, completed: Vec<(usize, PlacedRowLineage)>) {
    let data_dir = dataset.data_dir();
    for (_, placed) in completed {
        if let Some(file) = placed.file {
            let path = data_dir.clone().join(file.path.as_str());
            if let Err(err) = dataset.state.object_store.delete(&path).await {
                log::warn!(
                    "Failed to remove orphaned row-lineage file '{}': {}",
                    path,
                    err
                );
            }
        }
    }
}

/// Place each fragment's row lineage inline or in a spilled lineage file.
///
/// When multiple output fragments can spill on an uncapped host, uploads run
/// concurrently within the primary store's concurrency limit and a 64 MiB byte
/// budget. On error, new scheduling stops via cooperative cancellation, all
/// in-flight placements drain, and newly written lineage files are deleted
/// before returning the error.
pub(super) async fn place_row_lineages_with_policy(
    dataset: &Table,
    new_fragments: &mut [Fragment],
    lineages: Vec<RowLineage>,
    constrained_policy: Option<ConstrainedCompactionPolicy>,
) -> Result<()> {
    // Even serial placement must clean up earlier spills if a later write fails.
    if new_fragments.len() <= 1 || inline_row_lineage_max_bytes(dataset)?.is_none() {
        for (fragment, lineage) in new_fragments.iter_mut().zip(lineages) {
            place_row_lineage(dataset, &lineage).await?.apply(fragment);
        }
        return Ok(());
    }

    let parallelism = if constrained_policy.is_some() {
        1
    } else {
        dataset.state.object_store.io_parallelism().max(1)
    };
    let window = parallelism.clamp(1, MAX_LINEAGE_SPILL_CONCURRENCY);
    let permits = Semaphore::new(window);
    let byte_budget = ByteBudget::new(SPILL_BYTE_BUDGET_BYTES);
    let cancel = AtomicBool::new(false);
    let mut in_flight = FuturesOrdered::new();
    let mut completed: Vec<(usize, PlacedRowLineage)> = Vec::with_capacity(new_fragments.len());
    let mut first_err: Option<Error> = None;

    for (idx, lineage) in lineages.into_iter().enumerate() {
        if cancel.load(Ordering::Acquire) {
            break;
        }
        let est_bytes = lineage
            .row_ids
            .len()
            .saturating_mul(ESTIMATED_BYTES_PER_SPILLED_ROW);
        let guard = loop {
            if in_flight.len() < window
                && let Some(guard) = byte_budget.try_acquire(est_bytes)
            {
                break Some(guard);
            }
            if let Some(res) = in_flight.next().await {
                match res {
                    Ok(Some(item)) => completed.push(item),
                    Ok(None) => {}
                    Err(err) => {
                        cancel.store(true, Ordering::Release);
                        first_err.get_or_insert(err);
                        break None;
                    }
                }
            } else {
                match byte_budget.acquire(est_bytes).await {
                    Ok(guard) => break Some(guard),
                    Err(err) => {
                        cancel.store(true, Ordering::Release);
                        first_err.get_or_insert(err);
                        break None;
                    }
                }
            }
        };
        if let Some(guard) = guard {
            in_flight.push_back(place_one_lineage(
                dataset, &permits, &cancel, idx, lineage, guard,
            ));
        }
    }

    while let Some(res) = in_flight.next().await {
        match res {
            Ok(Some(item)) => completed.push(item),
            Ok(None) => {}
            Err(err) => {
                cancel.store(true, Ordering::Release);
                first_err.get_or_insert(err);
            }
        }
    }

    if let Some(err) = first_err {
        delete_orphaned_lineage_files(dataset, completed).await;
        return Err(err);
    }

    for (idx, placed) in completed {
        placed.apply(&mut new_fragments[idx]);
    }
    Ok(())
}
