// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! WAL replay into memtables and generations.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use lance_core::{Error, Result};
use lance_index::mem_wal::{MemWalIndexDetails, ShardManifest};
use lance_io::storage::Path;
use lance_io::storage::Storage;
use tokio::sync::OnceCell;
use uuid::Uuid;

use super::config::ShardWriterConfig;
use super::schema::{WriterSchema, conform_to_storage_schema};
use super::writer::{memtable_cannot_take, memtable_reached_flush_threshold};
use crate::Dataset;
use crate::dataset::blob::prepared_blob_ids;
use crate::dataset::mem_wal::api::{ReadOnlyShardRecovery, load_recovery_writer_schema};
use crate::dataset::mem_wal::index::{IndexStore, MemIndexSpec};
use crate::dataset::mem_wal::manifest::ShardManifestStore;
use crate::dataset::mem_wal::memtable::batch_store::{BatchStore, StoredBatch};
use crate::dataset::mem_wal::memtable::flush::MemTableFlusher;
use crate::dataset::mem_wal::memtable::{MemTable, pk_bloom_filter_bytes};
use crate::dataset::mem_wal::scanner::{InMemoryMemTableRef, InMemoryMemTables};
use crate::dataset::mem_wal::wal::{
    BoundaryEpochAnchor, VerifiedReplayPrefetch, WalFlusher, WalReplayReader, WalTailer,
};

/// Replay WAL entries written after the last successfully-flushed SSTable
/// into the freshly-built MemTable. Updates any in-memory indexes attached to
/// the MemTable so replayed rows are immediately searchable.
///
/// Returns the WAL position the next `WalAppender::append` should use — i.e.
/// one past the highest replayed position, or the original start position if
/// the loop found nothing (we proved that position is empty by getting
/// `None` back from the tailer). The caller can pass this directly to
/// `WalAppender::seed_next_position` unconditionally so the first post-open
/// append skips its own discovery probe.
///
/// Aborts with an error if any replayed entry's `writer_epoch` is strictly
/// greater than `our_epoch` — that indicates a successor writer claimed the
/// shard between our `claim_epoch` and this replay, fencing us.
/// Outcome of replaying a shard's WAL into memory.
pub(super) struct ReplayResult {
    /// The active memtable — the final, partial one replay left unfrozen. A fresh
    /// shard yields an empty one; every frozen memtable was flushed to a Lance
    /// generation during replay and is not returned.
    pub(super) active: MemTable,
    /// One past the highest WAL entry position observed — the next write position.
    pub(super) next_wal_position: u64,
}

/// Replay a shard's WAL into memory, flushing frozen memtables as the batch store
/// fills.
///
/// A single memtable holds at most `max_memtable_batches` batches, but a WAL is
/// unbounded — so replay must rotate exactly as the live write path does. It
/// freezes a full memtable and, because the data is already durable, flushes it to
/// a Lance generation right here (the same `MemTableFlusher::flush` the live path
/// uses), rather than holding every frozen memtable in memory until open
/// finishes. That bounds resident memory to ~two memtables and truncates the WAL
/// as it goes, so a later reopen replays only the unflushed tail. Only the final
/// partial memtable is returned, as the active one.
///
/// `make_memtable(generation, global_offset)` builds a fresh, cursor-bound
/// memtable. Generation-bearing entries rotate at their persisted generation
/// boundary, never by reconstructed size thresholds, so each SSTable holds
/// exactly the rows its writer assigned to that generation. Unstamped entries
/// before a recorded generation must stay together too: an earlier replay may
/// have assigned them to that generation before its writer appended more rows.
#[allow(clippy::too_many_arguments)]
#[tracing::instrument(name = "mem_wal_replay", level = "debug", skip_all, fields(%shard_id))]
pub(super) async fn replay_memtable_from_wal(
    storage: Arc<Storage>,
    base_path: Path,
    dir_id: &str,
    shard_id: Uuid,
    our_epoch: u64,
    manifest: &ShardManifest,
    manifest_store: &ShardManifestStore,
    fence_position: Option<u64>,
    replay_prefetch: Option<VerifiedReplayPrefetch>,
    base_generation: u64,
    mut make_memtable: impl FnMut(u64, usize) -> Result<MemTable>,
    // Conforming a replayed entry needs these: a primary key the entry does not
    // carry cannot be filled with a null.
    pk_columns: &[String],
    flusher: &MemTableFlusher,
    wal_flusher: &WalFlusher,
    index_specs: &[MemIndexSpec],
    max_memtable_size: usize,
    max_memtable_rows: usize,
    max_resident_bytes: usize,
) -> Result<ReplayResult> {
    // WAL positions are 1-based (see `FIRST_WAL_ENTRY_POSITION`), so a
    // cursor of 0 means "no flush has ever stamped this shard" and replay
    // starts at position 1. After flushing position N the cursor holds N
    // and replay starts at N+1. The arithmetic collapses to a single
    // saturating_add(1) in both cases — we deliberately do not consult
    // `sstables` here, since an external compactor may
    // legitimately drain that vector back to empty after merging its
    // contents into the base table.
    let start_position = manifest.replay_after_wal_entry_position.saturating_add(1);

    let tailer = WalTailer::new(storage, base_path, dir_id, shard_id);

    // Defer reading the flushed boundary epoch anchor (`replay_after`) until
    // the first `entry.pipelined == true` entry is encountered. Non-pipelined
    // (`K = 1` / pre-upgrade) replays never skip lower-epoch entries and pay
    // zero extra recovery I/O to download or deserialize `replay_after`.
    let mut boundary_anchor_loaded = manifest.replay_after_wal_entry_position == 0;
    let mut max_seen_epoch: u64 = 0;

    let used_prefetch = AtomicBool::new(false);
    let mut reader = WalReplayReader::with_verified_prefetch(
        &tailer,
        start_position,
        fence_position,
        &used_prefetch,
        replay_prefetch,
    );
    let mut position = start_position;
    let mut last_valid_wal_position = manifest.replay_after_wal_entry_position;

    let mut active = make_memtable(base_generation, 0)?;
    let mut last_replayed_generation: Option<u64> = None;
    // Some(start_position) forces the first lookup; None means no stamp remains.
    // Cache each lookup so an unstamped run is scanned at most once, retaining
    // no batches from that scan.
    let mut next_generation_position = Some(start_position);

    loop {
        match reader.read_entry(position).await? {
            // If a fence sentinel was written at `fp >= position`, a missing
            // entry at `position <= fp` violates the contiguous pre-fence WAL
            // contract — check fencing and abort rather than silently stopping
            // short of our own sentinel.
            None => {
                if let Some(fp) = fence_position
                    && position <= fp
                {
                    manifest_store.check_fenced(our_epoch).await?;
                    return Err(Error::io(format!(
                        "WAL replay aborted for shard {}: missing entry at position {} at or before fence sentinel {}",
                        shard_id, position, fp
                    )));
                }
                break;
            }
            Some(entry) => {
                if entry.writer_epoch > our_epoch {
                    return Err(Error::fenced_by_peer(format!(
                        "WAL replay aborted: entry at position {} has writer_epoch {} > our claimed epoch {} for shard {} (writer was fenced during open)",
                        position, entry.writer_epoch, our_epoch, shard_id
                    )));
                }
                // Epoch-monotonic orphan skip (placed strictly BEFORE both
                // `generation < last_replayed_generation`
                // so a lower-epoch post-gap orphan from a crashed pipelined
                // predecessor never triggers false I/O errors or corrupts
                // `last_replayed_generation` / `last_valid_wal_position`).
                //
                // Only skip entries stamped `pipelined = true` (written with
                // `max_in_flight_puts > 1`): pre-upgrade `K = 1` writers lacking
                // post-discovery fencing during a rolling upgrade never set this
                // marker, so their acknowledged writes are preserved verbatim.
                if entry.pipelined {
                    if !boundary_anchor_loaded {
                        reader.shed_followers_for_frontier();
                        boundary_anchor_loaded = true;
                        let boundary_pos = manifest.replay_after_wal_entry_position;
                        let anchor_epoch = read_replay_boundary_epoch(
                            &mut reader,
                            boundary_pos,
                            fence_position,
                            position,
                            our_epoch,
                            shard_id,
                        )
                        .await?;
                        max_seen_epoch = max_seen_epoch.max(anchor_epoch);
                    }
                    if entry.writer_epoch < max_seen_epoch {
                        position = position.checked_add(1).ok_or_else(|| {
                            Error::io(format!(
                                "WAL position overflow during replay for shard {}",
                                shard_id
                            ))
                        })?;
                        continue;
                    }
                }
                max_seen_epoch = max_seen_epoch.max(entry.writer_epoch);

                // Stop strictly at our own startup fence sentinel: any entries
                // beyond `fence_pos` are unacknowledged post-gap orphans from a
                // crashed predecessor and must never be replayed.
                if fence_position == Some(position) {
                    position = position.checked_add(1).ok_or_else(|| {
                        Error::io(format!(
                            "WAL position overflow during replay for shard {}",
                            shard_id
                        ))
                    })?;
                    break;
                }
                // An entry of a generation below the one replay starts from is
                // already in that generation's SSTable. A flush's covered
                // position can trail its generation's last entry, so replay
                // reaches such entries.
                let already_flushed = entry
                    .generation
                    .is_some_and(|generation| generation < base_generation);
                if let (Some(generation), Some(last)) = (entry.generation, last_replayed_generation)
                    && generation < last
                {
                    return Err(Error::io(format!(
                        "WAL entry at position {} has generation {} below the generation {} \
                         replayed before it",
                        position, generation, last
                    )));
                }
                // Fence sentinels deserialize to zero batches and are skipped
                // here — they carry only a position, no rows.
                if !entry.batches.is_empty() && !already_flushed {
                    // Start a new memtable where the entry's recorded generation
                    // changes. Entries with no generation use the size rule below.
                    // Reject any gap (`generation > expected_generation`): the
                    // WAL is missing a generation the writer started.
                    if let Some(generation) = entry.generation
                        && generation > active.generation()
                    {
                        let expected_generation = if active.batch_store().is_empty() {
                            active.generation()
                        } else {
                            active.generation() + 1
                        };
                        if generation != expected_generation {
                            return Err(Error::io(format!(
                                "WAL entry at position {} has generation {} ahead of expected \
                                 generation {} for shard {}",
                                position, generation, expected_generation, shard_id
                            )));
                        }
                        let global_end = active.batch_store().global_end();
                        wal_flusher.advance_durable(global_end);
                        reader.shed_followers_for_frontier();
                        flush_replayed_memtable(
                            flusher,
                            &active,
                            our_epoch,
                            last_valid_wal_position,
                            global_end,
                            index_specs,
                        )
                        .await?;
                        active = make_memtable(generation, global_end)?;
                    }

                    // Re-label to the current storage schema; entries written
                    // before deletes existed also need `_tombstone = false`.
                    let storage_schema = active.schema().clone();
                    if entry
                        .batches
                        .iter()
                        .any(|batch| batch.schema().fields() != storage_schema.fields())
                    {
                        // Reconciliation of older schemas can materialize
                        // wide null arrays. Give it the frontier to itself.
                        reader.shed_followers_for_frontier();
                    }
                    let batches = entry
                        .batches
                        .into_iter()
                        .map(|b| conform_to_storage_schema(b, &storage_schema, pk_columns))
                        .collect::<Result<Vec<_>>>()?;
                    // Refuse legacy preassigned sidecar descriptors (`Packed`/`Dedicated`):
                    // managed-blob flushes write to fresh generation directories and random
                    // data file names, so sidecar IDs tied to an old data file would point
                    // at missing objects if emitted silently.
                    for batch in &batches {
                        if !prepared_blob_ids(batch)?.is_empty() {
                            return Err(Error::invalid_input(format!(
                                "WAL entry at position {} for shard {} contains legacy Packed/Dedicated \
                                 prepared Blob v2 sidecar descriptors that are incompatible with \
                                 managed-blob MemWAL flushes; drain and flush the shard before upgrading",
                                position, shard_id
                            )));
                        }
                    }

                    let entry_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
                    let is_at_flush_threshold = !active.batch_store().is_empty()
                        && memtable_reached_flush_threshold(
                            &active,
                            max_memtable_size,
                            max_memtable_rows,
                            max_resident_bytes,
                            batches.len(),
                            entry_rows,
                        );
                    if entry.generation.is_none()
                        && is_at_flush_threshold
                        && next_generation_position.is_some_and(|next| next <= position)
                    {
                        reader.shed_followers_for_frontier();
                        next_generation_position = find_next_generation_position(
                            &mut reader,
                            position,
                            fence_position,
                            max_seen_epoch,
                            (!boundary_anchor_loaded)
                                .then_some(manifest.replay_after_wal_entry_position),
                            our_epoch,
                            shard_id,
                        )
                        .await?;
                    }
                    // A later stamp can include this entire unstamped prefix.
                    // Do not invent an earlier boundary, even when the stamp
                    // names a later generation: that can leave too much of the
                    // prefix in its successor to reopen with the original caps.
                    let is_generation_constrained = entry.generation.is_some()
                        || (is_at_flush_threshold && next_generation_position.is_some());
                    // Replay cannot split a recorded generation: the rest would
                    // reuse its number. Fail if the memtable cannot hold it.
                    // Byte thresholds do not count here, since replay widens old
                    // rows to the current schema.
                    if is_generation_constrained
                        && !active.batch_store().is_empty()
                        && memtable_cannot_take(
                            &active,
                            max_memtable_rows,
                            batches.len(),
                            entry_rows,
                        )
                    {
                        return Err(Error::io(format!(
                            "WAL entry at position {} continues generation {} past what the \
                             memtable replaying it can hold ({} batches, {} rows); the shard \
                             was written under a larger max_memtable_batches or \
                             max_memtable_rows",
                            position,
                            active.generation(),
                            active.batch_store().capacity(),
                            max_memtable_rows,
                        )));
                    }
                    // Measured over the whole entry, so no entry spans two memtables.
                    if !is_generation_constrained && is_at_flush_threshold {
                        let store = active.batch_store();
                        // The last valid entry this memtable fully absorbed is
                        // `last_valid_wal_position` (never ahead of the entry
                        // about to be inserted).
                        let covered = last_valid_wal_position;
                        let generation = active.generation() + 1;
                        let global_end = store.global_end();

                        // The frozen data is already durable in the WAL — mark it
                        // so the flush's `all_flushed_to_wal` precondition holds and
                        // no WAL re-append is attempted.
                        wal_flusher.advance_durable(global_end);
                        reader.shed_followers_for_frontier();
                        flush_replayed_memtable(
                            flusher,
                            &active,
                            our_epoch,
                            covered,
                            global_end,
                            index_specs,
                        )
                        .await?;

                        active = make_memtable(generation, global_end)?;
                    }

                    // An entry without a stamp predates it; 0 keeps cleanup
                    // from reclaiming any `_blobs/` object until this
                    // generation compacts.
                    active.record_oldest_write_millis(entry.oldest_write_millis.unwrap_or(0));
                    active.insert_batches_only(batches).await?;
                    if entry.generation.is_some() {
                        last_replayed_generation = entry.generation;
                    }
                }
                // Advance `last_valid_wal_position` strictly *after* any
                // mid-replay flush checks and `insert_batches_only` so a crash
                // after an SSTable flush can never skip `position`.
                last_valid_wal_position = position;
                position = position.checked_add(1).ok_or_else(|| {
                    Error::io(format!(
                        "WAL position overflow during replay for shard {}",
                        shard_id
                    ))
                })?;
            }
        }
    }
    drop(reader);
    tracing::debug!(
        %shard_id,
        prefetch_attempted = used_prefetch.load(Ordering::Relaxed),
        start_position,
        next_position = position,
        "finished WAL replay reads"
    );

    index_replayed_batches(&active).await?;

    Ok(ReplayResult {
        active,
        next_wal_position: position,
    })
}

/// Look for a generation stamp before allowing a size-based replay flush. Read
/// incrementally: a WAL-only run can be much larger than one memtable.
async fn find_next_generation_position(
    reader: &mut WalReplayReader<'_>,
    mut position: u64,
    fence_position: Option<u64>,
    mut max_seen_epoch: u64,
    mut boundary_position: Option<u64>,
    our_epoch: u64,
    shard_id: Uuid,
) -> Result<Option<u64>> {
    loop {
        position = position.checked_add(1).ok_or_else(|| {
            Error::io("WAL position overflow while looking ahead for a replay generation")
        })?;
        if fence_position.is_some_and(|fence| position >= fence) {
            return Ok(None);
        }
        let Some((entry, _)) = reader.read_point_entry(position).await? else {
            // A pre-fence gap can hide a stamp that constrains this prefix.
            if let Some(fence) = fence_position {
                return Err(Error::io(format!(
                    "WAL replay aborted for shard {}: missing entry at position {} at or before fence sentinel {}",
                    shard_id, position, fence
                )));
            }
            return Ok(None);
        };
        if entry.pipelined {
            if let Some(boundary_position) = boundary_position.take() {
                let anchor_epoch = read_replay_boundary_epoch(
                    reader,
                    boundary_position,
                    fence_position,
                    position,
                    our_epoch,
                    shard_id,
                )
                .await?;
                max_seen_epoch = max_seen_epoch.max(anchor_epoch);
            }
            if entry.writer_epoch < max_seen_epoch {
                continue;
            }
        }
        max_seen_epoch = max_seen_epoch.max(entry.writer_epoch);
        if entry.generation.is_some() && !entry.batches.is_empty() {
            return Ok(Some(position));
        }
    }
}

/// Replay and its lookahead must agree on which pipelined entries are orphans,
/// including when the flushed boundary was pruned by WAL garbage collection.
async fn read_replay_boundary_epoch(
    reader: &mut WalReplayReader<'_>,
    boundary_pos: u64,
    fence_position: Option<u64>,
    position: u64,
    our_epoch: u64,
    shard_id: Uuid,
) -> Result<u64> {
    if let Some((boundary, _)) = reader.read_point_entry(boundary_pos).await? {
        if boundary.writer_epoch > our_epoch {
            return Err(Error::fenced_by_peer(format!(
                "WAL replay aborted: boundary entry at position {} has writer_epoch {} > our claimed epoch {} for shard {} (writer was fenced during open)",
                boundary_pos, boundary.writer_epoch, our_epoch, shard_id
            )));
        }
        Ok(boundary.writer_epoch)
    } else {
        match reader
            .find_highest_epoch_at_or_below(boundary_pos, fence_position)
            .await?
        {
            BoundaryEpochAnchor::Found(anchor_epoch) => {
                if anchor_epoch > our_epoch {
                    return Err(Error::fenced_by_peer(format!(
                        "WAL replay aborted: boundary anchor <= {} has writer_epoch {} > our claimed epoch {} for shard {} (writer was fenced during open)",
                        boundary_pos, anchor_epoch, our_epoch, shard_id
                    )));
                }
                Ok(anchor_epoch)
            }
            BoundaryEpochAnchor::EmptyPostGc => Ok(0),
            BoundaryEpochAnchor::MissingAnchorWithHigherEntries => Err(Error::io(format!(
                "WAL replay aborted for shard {}: boundary entry {} and all earlier epoch anchors were removed while pipelined WAL entry at position {} remains",
                shard_id, boundary_pos, position
            ))),
        }
    }
}

#[cfg(test)]
mod startup_read_tests {
    use super::*;
    use crate::dataset::mem_wal::util::{shard_wal_path, wal_entry_filename};
    use bytes::Bytes;
    use rstest::rstest;

    enum AuxiliaryRead {
        Lookahead,
        Boundary,
        SurvivingAnchor,
    }

    #[rstest]
    #[case::lookahead(AuxiliaryRead::Lookahead)]
    #[case::boundary(AuxiliaryRead::Boundary)]
    #[case::surviving_anchor(AuxiliaryRead::SurvivingAnchor)]
    #[tokio::test]
    async fn verified_startup_rejects_malformed_auxiliary_ipc(#[case] read: AuxiliaryRead) {
        let storage = Arc::new(Storage::memory());
        let path = Path::from("dataset");
        let shard_id = Uuid::new_v4();
        let malformed_position = 2;
        let malformed = Bytes::copy_from_slice(&i32::MAX.to_le_bytes());
        storage
            .put_payload(
                &shard_wal_path(&path, "", &shard_id).join(wal_entry_filename(malformed_position)),
                malformed.into(),
            )
            .await
            .unwrap();
        let verified = VerifiedReplayPrefetch::new(&storage, 16 * 1024 * 1024);
        let tailer = WalTailer::new(storage, path, "", shard_id);
        let used = AtomicBool::new(false);
        let mut reader =
            WalReplayReader::with_verified_prefetch(&tailer, 1, Some(8), &used, Some(verified));
        let error = match read {
            AuxiliaryRead::Lookahead => {
                find_next_generation_position(&mut reader, 1, Some(8), 0, None, 2, shard_id)
                    .await
                    .unwrap_err()
            }
            AuxiliaryRead::Boundary => {
                read_replay_boundary_epoch(&mut reader, 2, Some(8), 4, 2, shard_id)
                    .await
                    .unwrap_err()
            }
            AuxiliaryRead::SurvivingAnchor => {
                read_replay_boundary_epoch(&mut reader, 3, Some(8), 4, 2, shard_id)
                    .await
                    .unwrap_err()
            }
        };
        assert!(error.to_string().contains(&format!(
            "WAL entry at position {malformed_position} for shard {shard_id} has invalid IPC framing"
        )));
    }
}

/// Index the batches a replayed memtable holds.
///
/// Replay inserts without indexing, and the flush builds the primary-key
/// sidecar from these indexes, so skipping this breaks lookup by key.
async fn index_replayed_batches(memtable: &MemTable) -> Result<()> {
    let Some(indexes) = memtable.indexes_arc() else {
        return Ok(());
    };
    let batch_count = memtable.batch_count();
    if batch_count == 0 {
        return Ok(());
    }
    let store = memtable.batch_store();
    let stored: Vec<StoredBatch> = (0..batch_count)
        .filter_map(|pos| store.get(pos).cloned())
        .collect();
    tokio::task::spawn_blocking(move || indexes.insert_batches(&stored))
        .await
        .map_err(|e| Error::internal(format!("WAL replay index update task panicked: {}", e)))??;
    Ok(())
}

/// Flush a frozen replay memtable to a generation, with its indexes if any.
/// `covered` becomes the generation's `replay_after_wal_entry_position`.
///
/// Type-erased via `Pin<Box<dyn Future + Send>>` so downstream crates (`pylance`)
/// checking `ShardWriter::open: Send` do not recurse through `InsertBuilder` and
/// `aws-sdk-dynamodb` future types (`E0275`).
fn flush_replayed_memtable<'a>(
    flusher: &'a MemTableFlusher,
    memtable: &'a MemTable,
    epoch: u64,
    covered: u64,
    durable: usize,
    index_specs: &'a [MemIndexSpec],
) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<()>> + Send + 'a>> {
    Box::pin(async move {
        index_replayed_batches(memtable).await?;
        if index_specs.is_empty() {
            flusher.flush(memtable, epoch, covered, durable).await?;
        } else {
            Box::pin(flusher.flush_with_indexes(memtable, epoch, index_specs, covered, durable))
                .await?;
        }
        Ok(())
    })
}

/// Shared cooperative memory budget across all shards in a single read-only
/// recovery call.
///
/// Tracks MemWAL's cooperative accounted metric:
/// `BatchStore::slots_bytes(cap) + BatchStore::retained_bytes() + pk_bloom_filter_bytes() + IndexStore::resident_bytes()`.
///
/// Serializes plugin construction and single-batch dynamic index insertion
/// across concurrent shards via `index_gate` so a rejected recovery can never
/// amplify across sibling shards.
pub(in crate::dataset::mem_wal) struct SharedMemoryBudget {
    limit: usize,
    reserved: AtomicUsize,
    peak_reserved: AtomicUsize,
    index_gate: Mutex<()>,
}

impl SharedMemoryBudget {
    pub(in crate::dataset::mem_wal) fn new(limit: usize) -> Arc<Self> {
        Arc::new(Self {
            limit,
            reserved: AtomicUsize::new(0),
            peak_reserved: AtomicUsize::new(0),
            index_gate: Mutex::new(()),
        })
    }

    pub(in crate::dataset::mem_wal) fn limit(&self) -> usize {
        self.limit
    }

    pub(in crate::dataset::mem_wal) fn reserved(&self) -> usize {
        self.reserved.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(in crate::dataset::mem_wal) fn peak_reserved(&self) -> usize {
        self.peak_reserved.load(Ordering::Acquire)
    }

    pub(in crate::dataset::mem_wal) fn remaining(&self) -> usize {
        self.limit.saturating_sub(self.reserved())
    }

    fn lock_index_gate(&self) -> MutexGuard<'_, ()> {
        self.index_gate
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// RAII reservation against a [`SharedMemoryBudget`].
///
/// Releases its held bytes automatically on drop, retry, error, or cancellation.
pub(in crate::dataset::mem_wal) struct BudgetLease {
    budget: Arc<SharedMemoryBudget>,
    held: usize,
}

impl BudgetLease {
    fn new(budget: Arc<SharedMemoryBudget>) -> Self {
        Self { budget, held: 0 }
    }

    fn budget(&self) -> &Arc<SharedMemoryBudget> {
        &self.budget
    }

    fn try_reserve(&mut self, additional: usize, shard_id: Uuid, context: &str) -> Result<()> {
        if additional == 0 {
            return Ok(());
        }
        loop {
            let current = self.budget.reserved.load(Ordering::Acquire);
            let Some(next) = current.checked_add(additional) else {
                return Err(memory_budget_exceeded(
                    shard_id,
                    self.budget.limit,
                    usize::MAX,
                    context,
                ));
            };
            if next > self.budget.limit {
                return Err(memory_budget_exceeded(
                    shard_id,
                    self.budget.limit,
                    next,
                    context,
                ));
            }
            if self
                .budget
                .reserved
                .compare_exchange_weak(current, next, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                self.budget.peak_reserved.fetch_max(next, Ordering::AcqRel);
                self.held += additional;
                return Ok(());
            }
        }
    }

    fn sync_to(&mut self, actual: usize, shard_id: Uuid, context: &str) -> Result<()> {
        if actual > self.held {
            self.try_reserve(actual - self.held, shard_id, context)
        } else if actual < self.held {
            let release = self.held - actual;
            self.budget.reserved.fetch_sub(release, Ordering::AcqRel);
            self.held = actual;
            Ok(())
        } else {
            Ok(())
        }
    }
}

impl Drop for BudgetLease {
    fn drop(&mut self) {
        if self.held > 0 {
            self.budget.reserved.fetch_sub(self.held, Ordering::AcqRel);
            self.held = 0;
        }
    }
}

fn memory_budget_exceeded(shard_id: Uuid, limit: usize, needed: usize, context: &str) -> Error {
    Error::execution(format!(
        "read-only MemWAL recovery for shard {shard_id} exceeded max_resident_bytes \
         ({limit} bytes; needed {needed} bytes while {context})"
    ))
}

fn recovery_cancelled_error(shard_id: Uuid) -> Error {
    Error::execution(format!(
        "read-only MemWAL recovery for shard {shard_id} was cancelled"
    ))
}

/// Complete cooperative accounted resident bytes for one [`InMemoryMemTableRef`],
/// including its pre-allocated `BatchStore` slot array.
pub(in crate::dataset::mem_wal) fn memtable_ref_accounted_bytes(
    memtable: &InMemoryMemTableRef,
) -> usize {
    memtable
        .resident_bytes()
        .saturating_add(BatchStore::slots_bytes(memtable.batch_store.capacity()))
}

fn memtable_non_index_accounted_bytes(memtable: &MemTable) -> usize {
    BatchStore::slots_bytes(memtable.batch_capacity())
        .saturating_add(memtable.batch_store().retained_bytes())
        .saturating_add(pk_bloom_filter_bytes())
}

fn memtable_accounted_bytes(memtable: &MemTable) -> usize {
    memtable_non_index_accounted_bytes(memtable)
        .saturating_add(memtable.indexes().map_or(0, IndexStore::resident_bytes))
}

fn memtable_to_in_memory_ref(memtable: &MemTable) -> InMemoryMemTableRef {
    InMemoryMemTableRef {
        batch_store: memtable.batch_store(),
        index_store: memtable
            .indexes_arc()
            .unwrap_or_else(|| Arc::new(IndexStore::new())),
        schema: memtable.scan_schema().clone(),
        generation: memtable.generation(),
    }
}

/// Owns 100% of the charged resources for one read-only shard recovery attempt.
///
/// Field declaration order is load-bearing: Rust drops fields in declaration
/// order, so `active` and `frozen` are ALWAYS destroyed before `lease` returns
/// bytes to [`SharedMemoryBudget`] — including on early `?` returns, panics, or
/// cancelled futures.
struct RecoveryAttempt {
    active: Option<MemTable>,
    frozen: Vec<InMemoryMemTableRef>,
    lease: BudgetLease,
}

impl RecoveryAttempt {
    fn new(budget: Arc<SharedMemoryBudget>) -> Self {
        Self {
            active: None,
            frozen: Vec::new(),
            lease: BudgetLease::new(budget),
        }
    }

    fn frozen_accounted_bytes(&self) -> usize {
        self.frozen.iter().fold(0usize, |acc, memtable| {
            acc.saturating_add(memtable_ref_accounted_bytes(memtable))
        })
    }

    fn accounted_bytes(&self) -> usize {
        self.frozen_accounted_bytes()
            .saturating_add(self.active.as_ref().map_or(0, memtable_accounted_bytes))
    }

    fn freeze_active(&mut self) {
        if let Some(active) = self.active.take() {
            self.frozen.push(memtable_to_in_memory_ref(&active));
        }
    }

    fn into_in_memory(self) -> (Option<InMemoryMemTables>, BudgetLease) {
        let Self {
            active,
            frozen,
            lease,
        } = self;
        let in_memory = active.map(|active| InMemoryMemTables {
            active: memtable_to_in_memory_ref(&active),
            frozen,
        });
        (in_memory, lease)
    }
}

struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

enum BoundaryEpochOutcome {
    Epoch(u64),
    CoherenceMismatch,
    MissingAnchorWithHigherEntries,
}

enum LookaheadOutcome {
    Position(Option<u64>),
    CoherenceMismatch,
    MissingAnchorWithHigherEntries { position: u64 },
}

enum AttemptOutcome {
    Ready(Option<Box<(ReadOnlyShardRecovery, BudgetLease)>>),
    CoherenceMismatch,
}

fn manifest_coherence_tuple(manifest: &ShardManifest) -> (u64, u64, u64) {
    (
        manifest.writer_epoch,
        manifest.replay_after_wal_entry_position,
        manifest.current_generation,
    )
}

async fn manifest_coherence_changed(
    manifest_store: &ShardManifestStore,
    manifest_1: &ShardManifest,
) -> Result<bool> {
    let Some(manifest_2) = manifest_store.latest().await? else {
        return Ok(true);
    };
    Ok(manifest_coherence_tuple(&manifest_2) != manifest_coherence_tuple(manifest_1))
}

async fn read_replay_boundary_epoch_for_read_only(
    tailer: &WalTailer,
    boundary_pos: u64,
    manifest_epoch: u64,
) -> Result<BoundaryEpochOutcome> {
    if let Some(boundary) = tailer.read_entry(boundary_pos).await? {
        if boundary.writer_epoch > manifest_epoch {
            return Ok(BoundaryEpochOutcome::CoherenceMismatch);
        }
        return Ok(BoundaryEpochOutcome::Epoch(boundary.writer_epoch));
    }
    match tailer
        .find_highest_epoch_at_or_below(boundary_pos, None, None)
        .await?
    {
        BoundaryEpochAnchor::Found(anchor_epoch) => {
            if anchor_epoch > manifest_epoch {
                Ok(BoundaryEpochOutcome::CoherenceMismatch)
            } else {
                Ok(BoundaryEpochOutcome::Epoch(anchor_epoch))
            }
        }
        BoundaryEpochAnchor::EmptyPostGc => Ok(BoundaryEpochOutcome::Epoch(0)),
        BoundaryEpochAnchor::MissingAnchorWithHigherEntries => {
            Ok(BoundaryEpochOutcome::MissingAnchorWithHigherEntries)
        }
    }
}

async fn find_next_generation_position_for_read_only(
    tailer: &WalTailer,
    mut position: u64,
    mut max_seen_epoch: u64,
    mut boundary_position: Option<u64>,
    manifest_epoch: u64,
) -> Result<LookaheadOutcome> {
    loop {
        position = position.checked_add(1).ok_or_else(|| {
            Error::io("WAL position overflow while looking ahead for a replay generation")
        })?;
        let Some(entry) = tailer.read_entry(position).await? else {
            return Ok(LookaheadOutcome::Position(None));
        };
        if entry.writer_epoch > manifest_epoch {
            return Ok(LookaheadOutcome::CoherenceMismatch);
        }
        if entry.pipelined {
            if let Some(boundary_pos) = boundary_position.take() {
                match read_replay_boundary_epoch_for_read_only(tailer, boundary_pos, manifest_epoch)
                    .await?
                {
                    BoundaryEpochOutcome::Epoch(anchor_epoch) => {
                        max_seen_epoch = max_seen_epoch.max(anchor_epoch);
                    }
                    BoundaryEpochOutcome::CoherenceMismatch => {
                        return Ok(LookaheadOutcome::CoherenceMismatch);
                    }
                    BoundaryEpochOutcome::MissingAnchorWithHigherEntries => {
                        return Ok(LookaheadOutcome::MissingAnchorWithHigherEntries { position });
                    }
                }
            }
            if entry.writer_epoch < max_seen_epoch {
                continue;
            }
        }
        max_seen_epoch = max_seen_epoch.max(entry.writer_epoch);
        if entry.generation.is_some() && !entry.batches.is_empty() {
            return Ok(LookaheadOutcome::Position(Some(position)));
        }
    }
}

/// Allocate a read-only memtable shell and build its recovery `IndexStore`
/// plugin-by-plugin under `budget.index_gate`, enforcing the cooperative memory
/// ceiling before and after every step.
async fn create_read_only_memtable(
    mut attempt: RecoveryAttempt,
    writer_schema: Arc<WriterSchema>,
    generation: u64,
    global_offset: usize,
    max_memtable_rows: usize,
    max_memtable_batches: usize,
    shard_id: Uuid,
) -> Result<RecoveryAttempt> {
    let budget = Arc::clone(attempt.lease.budget());

    // Reject zero-budget or already-saturated dirty recovery BEFORE calling
    // `pk_bloom_filter_bytes()` (which lazily constructs a throwaway `Sbbf` via
    // `OnceLock::get_or_init`) and before any MemTable/BatchStore/plugin
    // allocation.
    if budget.limit() == 0 || budget.remaining() == 0 {
        let needed = budget.reserved().saturating_add(1);
        drop(attempt);
        return Err(memory_budget_exceeded(
            shard_id,
            budget.limit(),
            needed,
            "pre-allocating read-only memtable",
        ));
    }

    let pre_floor =
        pk_bloom_filter_bytes().saturating_add(BatchStore::slots_bytes(max_memtable_batches));
    attempt
        .lease
        .try_reserve(pre_floor, shard_id, "allocating read-only memtable shell")?;

    let shell = writer_schema.new_read_only_memtable_shell(
        generation,
        global_offset,
        max_memtable_batches,
    )?;
    attempt.active = Some(shell);

    if writer_schema.index_specs.is_empty() {
        let indexes = writer_schema.new_read_only_index_store(
            max_memtable_rows,
            max_memtable_batches,
            |_| Ok(()),
            |_, _| Ok(()),
        )?;
        let actual = attempt
            .frozen_accounted_bytes()
            .saturating_add(pre_floor)
            .saturating_add(indexes.resident_bytes());
        if let Err(err) =
            attempt
                .lease
                .sync_to(actual, shard_id, "building primary-key index store")
        {
            drop(indexes);
            drop(attempt);
            return Err(err);
        }
        attempt
            .active
            .as_mut()
            .expect("active memtable shell present")
            .set_indexes_arc(Arc::new(indexes));
        return Ok(attempt);
    }

    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_for_worker = Arc::clone(&cancel);
    let _cancel_on_drop = CancelOnDrop(cancel);

    tokio::task::spawn_blocking(move || -> Result<RecoveryAttempt> {
        let cleanup = |attempt: RecoveryAttempt, gate: Option<MutexGuard<'_, ()>>| {
            let RecoveryAttempt {
                active,
                frozen,
                lease,
            } = attempt;
            drop(active);
            drop(frozen);
            drop(lease);
            drop(gate);
        };

        if cancel_for_worker.load(Ordering::Acquire) {
            cleanup(attempt, None);
            return Err(recovery_cancelled_error(shard_id));
        }

        let gate = budget.lock_index_gate();
        if cancel_for_worker.load(Ordering::Acquire) {
            cleanup(attempt, Some(gate));
            return Err(recovery_cancelled_error(shard_id));
        }

        let base_bytes = attempt.frozen_accounted_bytes().saturating_add(pre_floor);
        let built = writer_schema.new_read_only_index_store(
            max_memtable_rows,
            max_memtable_batches,
            |index_name| {
                if cancel_for_worker.load(Ordering::Acquire) {
                    return Err(recovery_cancelled_error(shard_id));
                }
                if budget.remaining() == 0 {
                    return Err(memory_budget_exceeded(
                        shard_id,
                        budget.limit(),
                        budget.reserved().saturating_add(1),
                        &format!("pre-checking budget before creating index '{index_name}'"),
                    ));
                }
                Ok(())
            },
            |store, index_name| {
                if cancel_for_worker.load(Ordering::Acquire) {
                    return Err(recovery_cancelled_error(shard_id));
                }
                let actual = base_bytes.saturating_add(store.resident_bytes());
                attempt.lease.sync_to(
                    actual,
                    shard_id,
                    &format!("creating maintained index '{index_name}'"),
                )
            },
        );

        let indexes = match built {
            Ok(indexes) => indexes,
            Err(err) => {
                // Partially built `IndexStore` was already dropped inside
                // `from_specs_for_recovery`; destroy active + frozen BEFORE
                // returning lease bytes and unlocking `index_gate`.
                cleanup(attempt, Some(gate));
                return Err(err);
            }
        };

        let final_actual = base_bytes.saturating_add(indexes.resident_bytes());
        if let Err(err) =
            attempt
                .lease
                .sync_to(final_actual, shard_id, "finalizing recovery index store")
        {
            drop(indexes);
            cleanup(attempt, Some(gate));
            return Err(err);
        }

        if cancel_for_worker.load(Ordering::Acquire) {
            drop(indexes);
            cleanup(attempt, Some(gate));
            return Err(recovery_cancelled_error(shard_id));
        }

        attempt
            .active
            .as_mut()
            .expect("active memtable shell present")
            .set_indexes_arc(Arc::new(indexes));
        drop(gate);
        Ok(attempt)
    })
    .await
    .map_err(|e| Error::internal(format!("WAL recovery index build task panicked: {e}")))?
}

/// Index `batch_range` of `attempt.active` one `StoredBatch` at a time inside
/// `spawn_blocking` under `budget.index_gate`.
///
/// Moves the ENTIRE [`RecoveryAttempt`] (`active`, `frozen`, `lease`) and the
/// sole `Arc<IndexStore>` (via `take_indexes()`) into `spawn_blocking`, leaving
/// zero outstanding references to `BatchStore`, `IndexStore`, or Arrow buffers
/// in the suspended async caller. On overshoot, insertion error, or
/// cancellation, 100% of charged resources are destroyed strictly BEFORE
/// returning budget bytes or unlocking `index_gate`.
async fn index_replayed_batches_bounded(
    mut attempt: RecoveryAttempt,
    batch_range: Range<usize>,
    shard_id: Uuid,
) -> Result<RecoveryAttempt> {
    if batch_range.is_empty() {
        return Ok(attempt);
    }

    let Some(indexes) = attempt.active.as_mut().and_then(MemTable::take_indexes) else {
        return Ok(attempt);
    };
    debug_assert_eq!(
        Arc::strong_count(&indexes),
        1,
        "read-only recovery must own the sole Arc<IndexStore> before spawn_blocking"
    );

    let budget = Arc::clone(attempt.lease.budget());
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_for_worker = Arc::clone(&cancel);
    let _cancel_on_drop = CancelOnDrop(cancel);

    tokio::task::spawn_blocking(move || -> Result<RecoveryAttempt> {
        let cleanup = |stored: Vec<StoredBatch>,
                       indexes: Arc<IndexStore>,
                       attempt: RecoveryAttempt,
                       gate: Option<MutexGuard<'_, ()>>| {
            drop(stored);
            drop(indexes);
            let RecoveryAttempt {
                active,
                frozen,
                lease,
            } = attempt;
            drop(active);
            drop(frozen);
            drop(lease);
            drop(gate);
        };

        let (frozen_plus_non_index_bytes, stored) = {
            let active = attempt
                .active
                .as_ref()
                .expect("active memtable present during indexing");
            let base = attempt
                .frozen_accounted_bytes()
                .saturating_add(memtable_non_index_accounted_bytes(active));
            let store = active.batch_store();
            let stored: Vec<StoredBatch> = batch_range
                .filter_map(|pos| store.get(pos).cloned())
                .collect();
            (base, stored)
        };

        for idx in 0..stored.len() {
            if cancel_for_worker.load(Ordering::Acquire) {
                cleanup(stored, indexes, attempt, None);
                return Err(recovery_cancelled_error(shard_id));
            }

            let gate = budget.lock_index_gate();
            if cancel_for_worker.load(Ordering::Acquire) {
                cleanup(stored, indexes, attempt, Some(gate));
                return Err(recovery_cancelled_error(shard_id));
            }

            if indexes.has_any_index() && budget.remaining() == 0 {
                let needed = budget.reserved().saturating_add(1);
                cleanup(stored, indexes, attempt, Some(gate));
                return Err(memory_budget_exceeded(
                    shard_id,
                    budget.limit(),
                    needed,
                    "pre-checking budget before indexing replayed WAL batch",
                ));
            }

            if let Err(err) = indexes.insert_batches(&stored[idx..=idx]) {
                cleanup(stored, indexes, attempt, Some(gate));
                return Err(err);
            }

            let actual = frozen_plus_non_index_bytes.saturating_add(indexes.resident_bytes());
            if let Err(err) = attempt
                .lease
                .sync_to(actual, shard_id, "indexing replayed WAL batch")
            {
                cleanup(stored, indexes, attempt, Some(gate));
                return Err(err);
            }

            if cancel_for_worker.load(Ordering::Acquire) {
                cleanup(stored, indexes, attempt, Some(gate));
                return Err(recovery_cancelled_error(shard_id));
            }

            drop(gate);
        }

        drop(stored);
        if cancel_for_worker.load(Ordering::Acquire) {
            cleanup(Vec::new(), indexes, attempt, None);
            return Err(recovery_cancelled_error(shard_id));
        }

        attempt
            .active
            .as_mut()
            .expect("active memtable present after indexing")
            .set_indexes_arc(indexes);
        Ok(attempt)
    })
    .await
    .map_err(|e| Error::internal(format!("WAL recovery index update task panicked: {e}")))?
}

/// Recover a single MemWAL shard strictly read-only, retrying on concurrent
/// manifest/epoch advancement up to `max_coherence_retries`.
#[allow(clippy::too_many_arguments)]
pub(in crate::dataset::mem_wal) async fn recover_shard_read_only(
    dataset: &Dataset,
    details: &MemWalIndexDetails,
    storage: Arc<Storage>,
    base_path: Path,
    shard_id: Uuid,
    config: &ShardWriterConfig,
    max_coherence_retries: usize,
    budget: Arc<SharedMemoryBudget>,
    schema_cell: &OnceCell<Arc<WriterSchema>>,
) -> Result<Option<(ReadOnlyShardRecovery, BudgetLease)>> {
    let manifest_store = ShardManifestStore::new(
        storage.clone(),
        &base_path,
        &details.dir_id,
        shard_id,
        config.manifest_scan_batch_size,
    );

    let total_attempts = max_coherence_retries.saturating_add(1);
    for _attempt_idx in 0..total_attempts {
        match recover_shard_attempt(
            dataset,
            details,
            &storage,
            &base_path,
            shard_id,
            &manifest_store,
            config,
            Arc::clone(&budget),
            schema_cell,
        )
        .await?
        {
            AttemptOutcome::Ready(result) => return Ok(result.map(|boxed| *boxed)),
            AttemptOutcome::CoherenceMismatch => continue,
        }
    }

    Err(Error::io(format!(
        "read-only MemWAL recovery for shard {shard_id} failed coherence check after \
         {max_coherence_retries} retries due to concurrent flush or writer takeover"
    )))
}

#[allow(clippy::too_many_arguments)]
async fn recover_shard_attempt(
    dataset: &Dataset,
    details: &MemWalIndexDetails,
    storage: &Arc<Storage>,
    base_path: &Path,
    shard_id: Uuid,
    manifest_store: &ShardManifestStore,
    config: &ShardWriterConfig,
    budget: Arc<SharedMemoryBudget>,
    schema_cell: &OnceCell<Arc<WriterSchema>>,
) -> Result<AttemptOutcome> {
    let Some(manifest_1) = manifest_store.latest().await? else {
        return Ok(AttemptOutcome::Ready(None));
    };

    let start_position = manifest_1.replay_after_wal_entry_position.saturating_add(1);
    let base_generation = manifest_1.current_generation;
    let manifest_epoch = manifest_1.writer_epoch;

    let tailer = WalTailer::new(
        storage.clone(),
        base_path.clone(),
        &details.dir_id,
        shard_id,
    );
    let mut boundary_anchor_loaded = manifest_1.replay_after_wal_entry_position == 0;
    let mut max_seen_epoch: u64 = 0;

    let used_prefetch = AtomicBool::new(false);
    // `fence_position = None`: zero speculative prefetch GETs; stops strictly
    // at the first gap so post-gap unacknowledged entries are never read.
    let mut reader = WalReplayReader::new(&tailer, start_position, None, &used_prefetch);
    let mut position = start_position;

    let mut attempt = RecoveryAttempt::new(budget);
    let mut last_replayed_generation: Option<u64> = None;
    let mut next_generation_position = Some(start_position);

    loop {
        match reader.read_entry(position).await? {
            None => break,
            Some(entry) => {
                if entry.writer_epoch > manifest_epoch {
                    drop(reader);
                    drop(attempt);
                    return Ok(AttemptOutcome::CoherenceMismatch);
                }

                if entry.pipelined {
                    if !boundary_anchor_loaded {
                        boundary_anchor_loaded = true;
                        let boundary_pos = manifest_1.replay_after_wal_entry_position;
                        match read_replay_boundary_epoch_for_read_only(
                            &tailer,
                            boundary_pos,
                            manifest_epoch,
                        )
                        .await?
                        {
                            BoundaryEpochOutcome::Epoch(anchor_epoch) => {
                                max_seen_epoch = max_seen_epoch.max(anchor_epoch);
                            }
                            BoundaryEpochOutcome::CoherenceMismatch => {
                                drop(reader);
                                drop(attempt);
                                return Ok(AttemptOutcome::CoherenceMismatch);
                            }
                            BoundaryEpochOutcome::MissingAnchorWithHigherEntries => {
                                drop(reader);
                                drop(attempt);
                                if manifest_coherence_changed(manifest_store, &manifest_1).await? {
                                    return Ok(AttemptOutcome::CoherenceMismatch);
                                }
                                return Err(Error::io(format!(
                                    "read-only WAL recovery aborted for shard {shard_id}: \
                                     boundary entry {boundary_pos} and all earlier epoch anchors \
                                     were removed while pipelined WAL entry at position {position} remains"
                                )));
                            }
                        }
                    }
                    if entry.writer_epoch < max_seen_epoch {
                        position = position.checked_add(1).ok_or_else(|| {
                            Error::io(format!(
                                "WAL position overflow during read-only recovery for shard {shard_id}"
                            ))
                        })?;
                        continue;
                    }
                }
                max_seen_epoch = max_seen_epoch.max(entry.writer_epoch);

                let already_flushed = entry
                    .generation
                    .is_some_and(|generation| generation < base_generation);
                if let (Some(generation), Some(last)) = (entry.generation, last_replayed_generation)
                    && generation < last
                {
                    drop(reader);
                    drop(attempt);
                    if manifest_coherence_changed(manifest_store, &manifest_1).await? {
                        return Ok(AttemptOutcome::CoherenceMismatch);
                    }
                    return Err(Error::io(format!(
                        "WAL entry at position {position} has generation {generation} below the \
                         generation {last} replayed before it for shard {shard_id}"
                    )));
                }

                if !entry.batches.is_empty() && !already_flushed {
                    if let Some(generation) = entry.generation {
                        let expected_generation = match attempt.active.as_ref() {
                            None => base_generation,
                            Some(active) if active.batch_store().is_empty() => active.generation(),
                            Some(active) => active.generation() + 1,
                        };
                        let needs_rotation = match attempt.active.as_ref() {
                            None => generation > base_generation,
                            Some(active) => generation > active.generation(),
                        };
                        if needs_rotation && generation != expected_generation {
                            drop(reader);
                            drop(attempt);
                            if manifest_coherence_changed(manifest_store, &manifest_1).await? {
                                return Ok(AttemptOutcome::CoherenceMismatch);
                            }
                            return Err(Error::io(format!(
                                "WAL entry at position {position} has generation {generation} \
                                 ahead of expected generation {expected_generation} for shard {shard_id}"
                            )));
                        }
                    }

                    // Resolve schema and maintained index specs lazily on the
                    // first non-skipped, non-empty unflushed entry.
                    let writer_schema = schema_cell
                        .get_or_try_init(|| load_recovery_writer_schema(dataset, details, config))
                        .await?;

                    if attempt.active.is_none() {
                        attempt = create_read_only_memtable(
                            attempt,
                            Arc::clone(writer_schema),
                            base_generation,
                            0,
                            config.max_memtable_rows,
                            config.max_memtable_batches,
                            shard_id,
                        )
                        .await?;
                    } else if let Some(generation) = entry.generation
                        && generation > attempt.active.as_ref().expect("active").generation()
                    {
                        let global_end = attempt
                            .active
                            .as_ref()
                            .expect("active")
                            .batch_store()
                            .global_end();
                        attempt.freeze_active();
                        attempt = create_read_only_memtable(
                            attempt,
                            Arc::clone(writer_schema),
                            generation,
                            global_end,
                            config.max_memtable_rows,
                            config.max_memtable_batches,
                            shard_id,
                        )
                        .await?;
                    }

                    let storage_schema = attempt
                        .active
                        .as_ref()
                        .expect("active memtable")
                        .schema()
                        .clone();
                    let batches = entry
                        .batches
                        .into_iter()
                        .map(|batch| {
                            conform_to_storage_schema(
                                batch,
                                &storage_schema,
                                &writer_schema.pk_columns,
                            )
                        })
                        .collect::<Result<Vec<_>>>()?;

                    for batch in &batches {
                        if !prepared_blob_ids(batch)?.is_empty() {
                            return Err(Error::invalid_input(format!(
                                "WAL entry at position {position} for shard {shard_id} contains \
                                 legacy Packed/Dedicated prepared Blob v2 sidecar descriptors \
                                 that are incompatible with managed-blob MemWAL recovery; drain \
                                 and flush the shard before upgrading"
                            )));
                        }
                    }

                    let entry_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
                    let is_at_flush_threshold = {
                        let active = attempt.active.as_ref().expect("active memtable");
                        !active.batch_store().is_empty()
                            && memtable_reached_flush_threshold(
                                active,
                                config.max_memtable_size,
                                config.max_memtable_rows,
                                config.max_unflushed_memtable_bytes,
                                batches.len(),
                                entry_rows,
                            )
                    };

                    if entry.generation.is_none()
                        && is_at_flush_threshold
                        && next_generation_position.is_some_and(|next| next <= position)
                    {
                        match find_next_generation_position_for_read_only(
                            &tailer,
                            position,
                            max_seen_epoch,
                            (!boundary_anchor_loaded)
                                .then_some(manifest_1.replay_after_wal_entry_position),
                            manifest_epoch,
                        )
                        .await?
                        {
                            LookaheadOutcome::Position(next_pos) => {
                                next_generation_position = next_pos;
                            }
                            LookaheadOutcome::CoherenceMismatch => {
                                drop(reader);
                                drop(attempt);
                                return Ok(AttemptOutcome::CoherenceMismatch);
                            }
                            LookaheadOutcome::MissingAnchorWithHigherEntries {
                                position: bad_pos,
                            } => {
                                drop(reader);
                                drop(attempt);
                                if manifest_coherence_changed(manifest_store, &manifest_1).await? {
                                    return Ok(AttemptOutcome::CoherenceMismatch);
                                }
                                return Err(Error::io(format!(
                                    "read-only WAL recovery aborted for shard {shard_id}: \
                                     boundary entry {} and all earlier epoch anchors were removed \
                                     while pipelined WAL entry at position {bad_pos} remains",
                                    manifest_1.replay_after_wal_entry_position
                                )));
                            }
                        }
                    }

                    let is_generation_constrained = entry.generation.is_some()
                        || (is_at_flush_threshold && next_generation_position.is_some());

                    {
                        let active = attempt.active.as_ref().expect("active memtable");
                        if is_generation_constrained
                            && !active.batch_store().is_empty()
                            && memtable_cannot_take(
                                active,
                                config.max_memtable_rows,
                                batches.len(),
                                entry_rows,
                            )
                        {
                            let active_gen = active.generation();
                            let cap = active.batch_store().capacity();
                            drop(reader);
                            drop(attempt);
                            if manifest_coherence_changed(manifest_store, &manifest_1).await? {
                                return Ok(AttemptOutcome::CoherenceMismatch);
                            }
                            return Err(Error::io(format!(
                                "WAL entry at position {position} continues generation {active_gen} past \
                                 what the memtable recovering it can hold ({cap} batches, {} rows) \
                                 for shard {shard_id}; the shard was written under a larger \
                                 max_memtable_batches or max_memtable_rows",
                                config.max_memtable_rows
                            )));
                        }
                    }

                    if !is_generation_constrained && is_at_flush_threshold {
                        let (next_generation, global_end) = {
                            let active = attempt.active.as_ref().expect("active memtable");
                            (active.generation() + 1, active.batch_store().global_end())
                        };
                        attempt.freeze_active();
                        attempt = create_read_only_memtable(
                            attempt,
                            Arc::clone(writer_schema),
                            next_generation,
                            global_end,
                            config.max_memtable_rows,
                            config.max_memtable_batches,
                            shard_id,
                        )
                        .await?;
                    }

                    // Normalize BEFORE memory admission so retained bytes
                    // reflect trimmed dictionaries and pushed-down struct nulls.
                    let normalized = attempt
                        .active
                        .as_ref()
                        .expect("active memtable")
                        .normalize_batches(batches)?;
                    let incoming_bytes = BatchStore::estimate_batches_retained_bytes(&normalized);
                    attempt.lease.try_reserve(
                        incoming_bytes,
                        shard_id,
                        "admitting normalized replayed WAL batches",
                    )?;

                    let (prev_batches, new_batches) = {
                        let active = attempt.active.as_mut().expect("active memtable");
                        active.record_oldest_write_millis(entry.oldest_write_millis.unwrap_or(0));
                        let prev = active.batch_count();
                        active.insert_normalized_batches_only(normalized)?;
                        (prev, active.batch_count())
                    };

                    // Reconcile down immediately to exact retained_bytes
                    // (releasing any shared-buffer overestimate).
                    let after_append_bytes = attempt.accounted_bytes();
                    attempt.lease.sync_to(
                        after_append_bytes,
                        shard_id,
                        "reconciling retained batch store bytes",
                    )?;

                    attempt = index_replayed_batches_bounded(
                        attempt,
                        prev_batches..new_batches,
                        shard_id,
                    )
                    .await?;

                    if entry.generation.is_some() {
                        last_replayed_generation = entry.generation;
                    }
                }

                position = position.checked_add(1).ok_or_else(|| {
                    Error::io(format!(
                        "WAL position overflow during read-only recovery for shard {shard_id}"
                    ))
                })?;
            }
        }
    }
    drop(reader);

    // Unconditional post-replay coherence check: closes the race where a writer
    // flushes + WAL-GCs between `manifest_1` and `read_entry(start_position) == None`.
    let Some(manifest_2) = manifest_store.latest().await? else {
        drop(attempt);
        return Ok(AttemptOutcome::Ready(None));
    };
    if manifest_coherence_tuple(&manifest_2) != manifest_coherence_tuple(&manifest_1) {
        drop(attempt);
        return Ok(AttemptOutcome::CoherenceMismatch);
    }

    let (in_memory, lease) = attempt.into_in_memory();
    Ok(AttemptOutcome::Ready(Some(Box::new((
        ReadOnlyShardRecovery {
            manifest: manifest_1,
            in_memory,
        },
        lease,
    )))))
}
