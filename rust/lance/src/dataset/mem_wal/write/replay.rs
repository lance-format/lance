// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! WAL replay into memtables and generations.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use lance_core::{Error, Result};
use lance_index::mem_wal::ShardManifest;
use lance_io::storage::Path;
use lance_io::storage::Storage;
use uuid::Uuid;

use super::schema::conform_to_storage_schema;
use super::writer::{memtable_cannot_take, memtable_reached_flush_threshold};
use crate::dataset::blob::prepared_blob_ids;
use crate::dataset::mem_wal::index::MemIndexSpec;
use crate::dataset::mem_wal::manifest::ShardManifestStore;
use crate::dataset::mem_wal::memtable::MemTable;
use crate::dataset::mem_wal::memtable::batch_store::StoredBatch;
use crate::dataset::mem_wal::memtable::flush::MemTableFlusher;
use crate::dataset::mem_wal::wal::{BoundaryEpochAnchor, WalFlusher, WalReplayReader, WalTailer};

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
    let mut reader = WalReplayReader::new(&tailer, start_position, fence_position, &used_prefetch);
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
                        boundary_anchor_loaded = true;
                        let boundary_pos = manifest.replay_after_wal_entry_position;
                        let anchor_epoch = read_replay_boundary_epoch(
                            &tailer,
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
                        next_generation_position = find_next_generation_position(
                            &tailer,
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

    index_replayed_batches(&active).await?;

    Ok(ReplayResult {
        active,
        next_wal_position: position,
    })
}

/// Look for a generation stamp before allowing a size-based replay flush. Read
/// incrementally: a WAL-only run can be much larger than one memtable.
async fn find_next_generation_position(
    tailer: &WalTailer,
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
        let Some(entry) = tailer.read_entry(position).await? else {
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
                    tailer,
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
    tailer: &WalTailer,
    boundary_pos: u64,
    fence_position: Option<u64>,
    position: u64,
    our_epoch: u64,
    shard_id: Uuid,
) -> Result<u64> {
    if let Some(boundary) = tailer.read_entry(boundary_pos).await? {
        if boundary.writer_epoch > our_epoch {
            return Err(Error::fenced_by_peer(format!(
                "WAL replay aborted: boundary entry at position {} has writer_epoch {} > our claimed epoch {} for shard {} (writer was fenced during open)",
                boundary_pos, boundary.writer_epoch, our_epoch, shard_id
            )));
        }
        Ok(boundary.writer_epoch)
    } else {
        match tailer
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
