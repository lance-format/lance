// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! WAL replay into memtables and generations.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use arrow_array::RecordBatch;
use arrow_schema::Schema as ArrowSchema;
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
    BoundaryEpochAnchor, VerifiedReplayPrefetch, WalFlusher, WalReadEntry, WalReplayReader,
    WalTailer,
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

/// Mode-specific policy parameterizing [`WalReplayCursor`] over read-write
/// startup replay vs strictly read-only recovery.
///
/// Keeping all policy hooks synchronous and statically monomorphized avoids
/// dynamic dispatch, async-trait boxing, and `ShardWriter::open: Send`
/// (`E0275`) recursion while letting the compiler eliminate read-write-only
/// fence/follower branches on the read-only path.
trait WalReplaySource {
    type Abort;
    /// Whether this source may hold speculative prefetch followers that should
    /// be shed before schema widening or boundary/lookahead auxiliary I/O.
    const SHEDS_FOLLOWERS: bool = false;

    fn fence_position(&self) -> Option<u64> {
        None
    }
    fn manifest_store_for_fence(&self) -> Option<&ShardManifestStore> {
        None
    }
    fn fatal(&self, err: Error) -> Self::Abort;
    fn coherence_or_fatal(&self, err: Error) -> Self::Abort;
    fn on_epoch_exceeded(&self, message: impl FnOnce() -> String) -> Self::Abort;
}

struct ReadWriteSource<'a> {
    manifest_store: &'a ShardManifestStore,
    fence_position: Option<u64>,
}

impl WalReplaySource for ReadWriteSource<'_> {
    type Abort = Error;
    const SHEDS_FOLLOWERS: bool = true;

    fn fence_position(&self) -> Option<u64> {
        self.fence_position
    }
    fn manifest_store_for_fence(&self) -> Option<&ShardManifestStore> {
        Some(self.manifest_store)
    }
    fn fatal(&self, err: Error) -> Self::Abort {
        err
    }
    fn coherence_or_fatal(&self, err: Error) -> Self::Abort {
        err
    }
    fn on_epoch_exceeded(&self, message: impl FnOnce() -> String) -> Self::Abort {
        Error::fenced_by_peer(message())
    }
}

/// Structured abort for read-only recovery so the replay scope drops both the
/// cursor and [`RecoveryAttempt`] (releasing [`BudgetLease`] bytes) strictly
/// before issuing a `manifest_store.latest()` coherence check.
enum ReadOnlyAbort {
    Fatal(Error),
    CoherenceMismatch,
    CheckCoherenceOrFatal(Error),
}

impl From<Error> for ReadOnlyAbort {
    fn from(err: Error) -> Self {
        Self::Fatal(err)
    }
}

struct ReadOnlySource;

impl WalReplaySource for ReadOnlySource {
    type Abort = ReadOnlyAbort;

    fn fatal(&self, err: Error) -> Self::Abort {
        ReadOnlyAbort::Fatal(err)
    }
    fn coherence_or_fatal(&self, err: Error) -> Self::Abort {
        ReadOnlyAbort::CheckCoherenceOrFatal(err)
    }
    fn on_epoch_exceeded(&self, _message: impl FnOnce() -> String) -> Self::Abort {
        ReadOnlyAbort::CoherenceMismatch
    }
}

fn epoch_exceeded<S: WalReplaySource>(
    source: &S,
    meta: CursorMeta,
    subject: std::fmt::Arguments<'_>,
    observed_epoch: u64,
) -> S::Abort {
    source.on_epoch_exceeded(|| {
        format!(
            "WAL replay aborted: {subject} has writer_epoch {observed_epoch} > our claimed epoch {} for shard {} (writer was fenced during open)",
            meta.epoch_ceiling, meta.shard_id
        )
    })
}

/// Immutable per-cursor replay bounds, passed separately from `&mut reader`
/// and `&mut epoch_state` to keep field borrows disjoint.
#[derive(Clone, Copy)]
struct CursorMeta {
    shard_id: Uuid,
    epoch_ceiling: u64,
    base_generation: u64,
    boundary_pos: u64,
}

/// Copyable epoch-filter state shared between ordered replay and lookahead.
///
/// Lookahead forks a local copy and discards it on return so speculative
/// boundary observations or future epochs never leak into ordered replay.
#[derive(Clone, Copy)]
struct EpochFilterState {
    boundary_anchor_loaded: bool,
    max_seen_epoch: u64,
}

#[derive(Clone, Copy)]
struct ReplayThresholds {
    max_memtable_size: usize,
    max_memtable_rows: usize,
    max_resident_bytes: usize,
}

enum CursorStep {
    /// Next non-empty, unflushed, non-orphan WAL entry ready for application.
    /// The cursor does not advance `position`, `last_valid_wal_position`, or
    /// `last_replayed_generation` until [`WalReplayCursor::commit_entry`] runs.
    Entry(WalReadEntry),
    /// Replay reached the end of the contiguous WAL (or our own fence sentinel).
    Done { next_wal_position: u64 },
}

enum RotationPlan {
    KeepActive,
    RotateSize {
        next_generation: u64,
        global_end: usize,
    },
}

/// Replay and its lookahead must agree on which pipelined entries are orphans,
/// including when the flushed boundary was pruned by WAL garbage collection.
async fn resolve_boundary_epoch<S: WalReplaySource>(
    reader: &mut WalReplayReader<'_>,
    source: &S,
    meta: CursorMeta,
    trigger_position: u64,
) -> std::result::Result<u64, S::Abort> {
    if let Some((boundary, _)) = reader
        .read_point_entry(meta.boundary_pos)
        .await
        .map_err(|err| source.fatal(err))?
    {
        if boundary.writer_epoch > meta.epoch_ceiling {
            return Err(epoch_exceeded(
                source,
                meta,
                format_args!("boundary entry at position {}", meta.boundary_pos),
                boundary.writer_epoch,
            ));
        }
        Ok(boundary.writer_epoch)
    } else {
        match reader
            .find_highest_epoch_at_or_below(meta.boundary_pos, source.fence_position())
            .await
            .map_err(|err| source.fatal(err))?
        {
            BoundaryEpochAnchor::Found(anchor_epoch) => {
                if anchor_epoch > meta.epoch_ceiling {
                    return Err(epoch_exceeded(
                        source,
                        meta,
                        format_args!("boundary anchor <= {}", meta.boundary_pos),
                        anchor_epoch,
                    ));
                }
                Ok(anchor_epoch)
            }
            BoundaryEpochAnchor::EmptyPostGc => Ok(0),
            BoundaryEpochAnchor::MissingAnchorWithHigherEntries => {
                Err(source.coherence_or_fatal(Error::io(format!(
                    "WAL replay aborted for shard {}: boundary entry {} and all earlier epoch anchors were removed while pipelined WAL entry at position {} remains",
                    meta.shard_id, meta.boundary_pos, trigger_position
                ))))
            }
        }
    }
}

/// Epoch-monotonic orphan filter shared by ordered replay and lookahead.
///
/// Placed strictly before generation monotonicity checks so a lower-epoch
/// post-gap orphan from a crashed pipelined predecessor never triggers false
/// I/O errors or corrupts `last_replayed_generation` / `last_valid_wal_position`.
///
/// Only skips entries stamped `pipelined = true` (written with
/// `max_in_flight_puts > 1`): pre-upgrade `K = 1` writers lacking
/// post-discovery fencing during a rolling upgrade never set this marker, so
/// their acknowledged writes are preserved verbatim.
async fn filter_pipelined_entry<S: WalReplaySource>(
    reader: &mut WalReplayReader<'_>,
    source: &S,
    meta: CursorMeta,
    entry: &WalReadEntry,
    shed_before_boundary: bool,
    epoch_state: &mut EpochFilterState,
) -> std::result::Result<bool, S::Abort> {
    if entry.pipelined {
        if !epoch_state.boundary_anchor_loaded {
            if S::SHEDS_FOLLOWERS && shed_before_boundary {
                reader.shed_followers_for_frontier();
            }
            epoch_state.boundary_anchor_loaded = true;
            let anchor_epoch =
                resolve_boundary_epoch(reader, source, meta, entry.entry_position).await?;
            epoch_state.max_seen_epoch = epoch_state.max_seen_epoch.max(anchor_epoch);
        }
        if entry.writer_epoch < epoch_state.max_seen_epoch {
            return Ok(true);
        }
    }
    epoch_state.max_seen_epoch = epoch_state.max_seen_epoch.max(entry.writer_epoch);
    Ok(false)
}

/// Unified pull-based WAL replay cursor shared by read-write startup replay
/// and strictly read-only shard recovery.
struct WalReplayCursor<'a, S: WalReplaySource> {
    reader: WalReplayReader<'a>,
    source: S,
    meta: CursorMeta,
    epoch_state: EpochFilterState,
    position: u64,
    last_valid_wal_position: u64,
    last_replayed_generation: Option<u64>,
    // Some(start_position) forces the first lookup; None means no stamp remains.
    // Cache each lookup so an unstamped run is scanned at most once, retaining
    // no batches from that scan.
    next_generation_position: Option<u64>,
}

impl<'a, S: WalReplaySource> WalReplayCursor<'a, S> {
    fn new(reader: WalReplayReader<'a>, source: S, meta: CursorMeta) -> Self {
        // WAL positions are 1-based (see `FIRST_WAL_ENTRY_POSITION`), so a
        // cursor of 0 means "no flush has ever stamped this shard" and replay
        // starts at position 1. After flushing position N the cursor holds N
        // and replay starts at N+1. The arithmetic collapses to a single
        // saturating_add(1) in both cases — we deliberately do not consult
        // `sstables` here, since an external compactor may legitimately drain
        // that vector back to empty after merging its contents into the base
        // table.
        let start_position = meta.boundary_pos.saturating_add(1);
        // Defer reading the flushed boundary epoch anchor (`replay_after`)
        // until the first `entry.pipelined == true` entry is encountered.
        // Non-pipelined (`K = 1` / pre-upgrade) replays never skip lower-epoch
        // entries and pay zero extra recovery I/O to download or deserialize
        // `replay_after`.
        Self {
            reader,
            source,
            meta,
            epoch_state: EpochFilterState {
                boundary_anchor_loaded: meta.boundary_pos == 0,
                max_seen_epoch: 0,
            },
            position: start_position,
            last_valid_wal_position: meta.boundary_pos,
            last_replayed_generation: None,
            next_generation_position: Some(start_position),
        }
    }

    fn last_valid_wal_position(&self) -> u64 {
        self.last_valid_wal_position
    }

    fn shed_followers_for_frontier(&mut self) {
        if S::SHEDS_FOLLOWERS {
            self.reader.shed_followers_for_frontier();
        }
    }

    fn checked_next_position(&self, position: u64) -> std::result::Result<u64, S::Abort> {
        position.checked_add(1).ok_or_else(|| {
            self.source.fatal(Error::io(format!(
                "WAL position overflow during replay for shard {}",
                self.meta.shard_id
            )))
        })
    }

    async fn next_entry(&mut self) -> std::result::Result<CursorStep, S::Abort> {
        loop {
            let position = self.position;
            let Some(entry) = self
                .reader
                .read_entry(position)
                .await
                .map_err(|err| self.source.fatal(err))?
            else {
                // If a fence sentinel was written at `fp >= position`, a missing
                // entry at `position <= fp` violates the contiguous pre-fence WAL
                // contract — check fencing and abort rather than silently stopping
                // short of our own sentinel.
                if let Some(fp) = self.source.fence_position()
                    && position <= fp
                {
                    if let Some(manifest_store) = self.source.manifest_store_for_fence() {
                        manifest_store
                            .check_fenced(self.meta.epoch_ceiling)
                            .await
                            .map_err(|err| self.source.fatal(err))?;
                    }
                    return Err(self.source.fatal(Error::io(format!(
                        "WAL replay aborted for shard {}: missing entry at position {} at or before fence sentinel {}",
                        self.meta.shard_id, position, fp
                    ))));
                }
                return Ok(CursorStep::Done {
                    next_wal_position: position,
                });
            };

            if entry.writer_epoch > self.meta.epoch_ceiling {
                return Err(epoch_exceeded(
                    &self.source,
                    self.meta,
                    format_args!("entry at position {position}"),
                    entry.writer_epoch,
                ));
            }
            if filter_pipelined_entry(
                &mut self.reader,
                &self.source,
                self.meta,
                &entry,
                true,
                &mut self.epoch_state,
            )
            .await?
            {
                self.position = self.checked_next_position(position)?;
                continue;
            }

            // Stop strictly at our own startup fence sentinel: any entries
            // beyond `fence_pos` are unacknowledged post-gap orphans from a
            // crashed predecessor and must never be replayed.
            if self.source.fence_position() == Some(position) {
                let next_wal_position = self.checked_next_position(position)?;
                self.position = next_wal_position;
                return Ok(CursorStep::Done { next_wal_position });
            }

            // An entry of a generation below the one replay starts from is
            // already in that generation's SSTable. A flush's covered position
            // can trail its generation's last entry, so replay reaches such entries.
            let already_flushed = entry
                .generation
                .is_some_and(|generation| generation < self.meta.base_generation);
            if let (Some(generation), Some(last)) =
                (entry.generation, self.last_replayed_generation)
                && generation < last
            {
                return Err(self.source.coherence_or_fatal(Error::io(format!(
                    "WAL entry at position {} has generation {} below the generation {} \
                     replayed before it for shard {}",
                    position, generation, last, self.meta.shard_id
                ))));
            }

            // Fence sentinels deserialize to zero batches and are skipped here —
            // they carry only a position, no rows.
            if entry.batches.is_empty() || already_flushed {
                self.last_valid_wal_position = position;
                self.position = self.checked_next_position(position)?;
                continue;
            }

            return Ok(CursorStep::Entry(entry));
        }
    }

    /// Validate a recorded generation advance and return `Some(generation)`
    /// when the active memtable must rotate to `generation`.
    ///
    /// Rejects any gap (`generation > expected_generation`): the WAL is missing
    /// a generation the writer started. Checks emptiness lazily via
    /// `MemTable::batch_count()` only when `generation > current_generation`.
    fn validate_generation_advance(
        &self,
        position: u64,
        entry_generation: Option<u64>,
        active: Option<&MemTable>,
    ) -> std::result::Result<Option<u64>, S::Abort> {
        let Some(generation) = entry_generation else {
            return Ok(None);
        };
        let current_generation = active.map_or(self.meta.base_generation, MemTable::generation);
        if generation <= current_generation {
            return Ok(None);
        }
        let expected_generation = if active.is_none_or(|a| a.batch_count() == 0) {
            current_generation
        } else {
            current_generation + 1
        };
        if generation != expected_generation {
            return Err(self.source.coherence_or_fatal(Error::io(format!(
                "WAL entry at position {} has generation {} ahead of expected \
                 generation {} for shard {}",
                position, generation, expected_generation, self.meta.shard_id
            ))));
        }
        Ok(Some(generation))
    }

    /// Conform batches to the current storage schema and refuse legacy
    /// preassigned Blob v2 sidecar descriptors (`Packed`/`Dedicated`).
    fn prepare_entry_batches(
        &mut self,
        position: u64,
        batches: Vec<RecordBatch>,
        storage_schema: &Arc<ArrowSchema>,
        pk_columns: &[String],
    ) -> Result<Vec<RecordBatch>> {
        if S::SHEDS_FOLLOWERS
            && batches
                .iter()
                .any(|batch| batch.schema().fields() != storage_schema.fields())
        {
            // Reconciliation of older schemas can materialize wide null arrays.
            // Give it the frontier to itself.
            self.reader.shed_followers_for_frontier();
        }
        let conformed = batches
            .into_iter()
            .map(|batch| conform_to_storage_schema(batch, storage_schema, pk_columns))
            .collect::<Result<Vec<_>>>()?;
        // Refuse legacy preassigned sidecar descriptors (`Packed`/`Dedicated`):
        // managed-blob flushes write to fresh generation directories and random
        // data file names, so sidecar IDs tied to an old data file would point
        // at missing objects if emitted silently.
        for batch in &conformed {
            if !prepared_blob_ids(batch)?.is_empty() {
                return Err(Error::invalid_input(format!(
                    "WAL entry at position {} for shard {} contains legacy Packed/Dedicated \
                     prepared Blob v2 sidecar descriptors that are incompatible with \
                     managed-blob MemWAL flushes; drain and flush the shard before upgrading",
                    position, self.meta.shard_id
                )));
            }
        }
        Ok(conformed)
    }

    /// Look for a generation stamp before allowing a size-based replay flush.
    /// Read incrementally: a WAL-only run can be much larger than one memtable.
    async fn find_next_generation_position(
        &mut self,
        mut position: u64,
    ) -> std::result::Result<Option<u64>, S::Abort> {
        let mut lookahead_epoch = self.epoch_state;
        let fence_position = self.source.fence_position();
        loop {
            position = position.checked_add(1).ok_or_else(|| {
                self.source.fatal(Error::io(
                    "WAL position overflow while looking ahead for a replay generation",
                ))
            })?;
            if fence_position.is_some_and(|fence| position >= fence) {
                return Ok(None);
            }
            let Some((entry, _)) = self
                .reader
                .read_point_entry(position)
                .await
                .map_err(|err| self.source.fatal(err))?
            else {
                // A pre-fence gap can hide a stamp that constrains this prefix.
                if let Some(fence) = fence_position {
                    return Err(self.source.fatal(Error::io(format!(
                        "WAL replay aborted for shard {}: missing entry at position {} at or before fence sentinel {}",
                        self.meta.shard_id, position, fence
                    ))));
                }
                return Ok(None);
            };
            if entry.writer_epoch > self.meta.epoch_ceiling {
                return Err(epoch_exceeded(
                    &self.source,
                    self.meta,
                    format_args!("entry at position {position}"),
                    entry.writer_epoch,
                ));
            }
            if filter_pipelined_entry(
                &mut self.reader,
                &self.source,
                self.meta,
                &entry,
                false,
                &mut lookahead_epoch,
            )
            .await?
            {
                continue;
            }
            if entry.generation.is_some() && !entry.batches.is_empty() {
                return Ok(Some(position));
            }
        }
    }

    /// Decide whether `active` must rotate by size before absorbing an entry,
    /// consulting cached generation-stamp lookahead and enforcing hard
    /// generation capacity caps.
    async fn plan_entry_rotation(
        &mut self,
        position: u64,
        entry_generation: Option<u64>,
        active: &MemTable,
        thresholds: ReplayThresholds,
        batch_count: usize,
        entry_rows: usize,
    ) -> std::result::Result<RotationPlan, S::Abort> {
        let is_non_empty = active.batch_count() > 0;
        let is_at_flush_threshold = is_non_empty
            && memtable_reached_flush_threshold(
                active,
                thresholds.max_memtable_size,
                thresholds.max_memtable_rows,
                thresholds.max_resident_bytes,
                batch_count,
                entry_rows,
            );
        if entry_generation.is_none()
            && is_at_flush_threshold
            && self
                .next_generation_position
                .is_some_and(|next| next <= position)
        {
            self.shed_followers_for_frontier();
            self.next_generation_position = self.find_next_generation_position(position).await?;
        }
        // A later stamp can include this entire unstamped prefix.
        // Do not invent an earlier boundary, even when the stamp names a later
        // generation: that can leave too much of the prefix in its successor to
        // reopen with the original caps.
        let is_generation_constrained = entry_generation.is_some()
            || (is_at_flush_threshold && self.next_generation_position.is_some());
        // Replay cannot split a recorded generation: the rest would reuse its
        // number. Fail if the memtable cannot hold it. Byte thresholds do not
        // count here, since replay widens old rows to the current schema.
        if is_generation_constrained
            && is_non_empty
            && memtable_cannot_take(
                active,
                thresholds.max_memtable_rows,
                batch_count,
                entry_rows,
            )
        {
            return Err(self.source.coherence_or_fatal(Error::io(format!(
                "WAL entry at position {} continues generation {} past what the \
                 memtable replaying it can hold ({} batches, {} rows) for shard {}; \
                 the shard was written under a larger max_memtable_batches or \
                 max_memtable_rows",
                position,
                active.generation(),
                active.batch_capacity(),
                thresholds.max_memtable_rows,
                self.meta.shard_id,
            ))));
        }
        // Measured over the whole entry, so no entry spans two memtables.
        if !is_generation_constrained && is_at_flush_threshold {
            return Ok(RotationPlan::RotateSize {
                next_generation: active.generation() + 1,
                global_end: active.batch_store().global_end(),
            });
        }
        Ok(RotationPlan::KeepActive)
    }

    /// Commit an applied entry, advancing `last_replayed_generation`,
    /// `last_valid_wal_position`, and `position` strictly *after* any
    /// mid-replay flush and batch insertion succeed.
    fn commit_entry(
        &mut self,
        position: u64,
        entry_generation: Option<u64>,
    ) -> std::result::Result<(), S::Abort> {
        debug_assert_eq!(position, self.position);
        if entry_generation.is_some() {
            self.last_replayed_generation = entry_generation;
        }
        self.last_valid_wal_position = position;
        self.position = self.checked_next_position(position)?;
        Ok(())
    }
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
    let boundary_pos = manifest.replay_after_wal_entry_position;
    let start_position = boundary_pos.saturating_add(1);
    let tailer = WalTailer::new(storage, base_path, dir_id, shard_id);
    let used_prefetch = AtomicBool::new(false);
    let mut cursor = WalReplayCursor::new(
        WalReplayReader::with_verified_prefetch(
            &tailer,
            start_position,
            fence_position,
            &used_prefetch,
            replay_prefetch,
        ),
        ReadWriteSource {
            manifest_store,
            fence_position,
        },
        CursorMeta {
            shard_id,
            epoch_ceiling: our_epoch,
            base_generation,
            boundary_pos,
        },
    );
    let thresholds = ReplayThresholds {
        max_memtable_size,
        max_memtable_rows,
        max_resident_bytes,
    };

    let mut active = make_memtable(base_generation, 0)?;

    let next_wal_position = loop {
        match cursor.next_entry().await? {
            CursorStep::Done { next_wal_position } => break next_wal_position,
            CursorStep::Entry(entry) => {
                let position = entry.entry_position;
                // Start a new memtable where the entry's recorded generation
                // changes. Entries with no generation use the size rule below.
                if let Some(generation) =
                    cursor.validate_generation_advance(position, entry.generation, Some(&active))?
                {
                    let global_end = active.batch_store().global_end();
                    active = flush_and_rotate_replayed_memtable(
                        &mut cursor,
                        &active,
                        flusher,
                        wal_flusher,
                        our_epoch,
                        global_end,
                        index_specs,
                        generation,
                        &mut make_memtable,
                    )
                    .await?;
                }

                // Re-label to the current storage schema; entries written
                // before deletes existed also need `_tombstone = false`.
                let storage_schema = active.schema().clone();
                let batches = cursor.prepare_entry_batches(
                    position,
                    entry.batches,
                    &storage_schema,
                    pk_columns,
                )?;

                let entry_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
                if let RotationPlan::RotateSize {
                    next_generation,
                    global_end,
                } = cursor
                    .plan_entry_rotation(
                        position,
                        entry.generation,
                        &active,
                        thresholds,
                        batches.len(),
                        entry_rows,
                    )
                    .await?
                {
                    active = flush_and_rotate_replayed_memtable(
                        &mut cursor,
                        &active,
                        flusher,
                        wal_flusher,
                        our_epoch,
                        global_end,
                        index_specs,
                        next_generation,
                        &mut make_memtable,
                    )
                    .await?;
                }

                // An entry without a stamp predates it; 0 keeps cleanup from
                // reclaiming any `_blobs/` object until this generation compacts.
                active.record_oldest_write_millis(entry.oldest_write_millis.unwrap_or(0));
                active.insert_batches_only(batches).await?;
                cursor.commit_entry(position, entry.generation)?;
            }
        }
    };
    drop(cursor);
    tracing::debug!(
        %shard_id,
        prefetch_attempted = used_prefetch.load(Ordering::Relaxed),
        start_position,
        next_position = next_wal_position,
        "finished WAL replay reads"
    );

    index_replayed_batches(&active).await?;

    Ok(ReplayResult {
        active,
        next_wal_position,
    })
}

/// Flush a full replayed memtable at `cursor.last_valid_wal_position()` and
/// build its successor at `next_generation`.
#[allow(clippy::too_many_arguments)]
async fn flush_and_rotate_replayed_memtable(
    cursor: &mut WalReplayCursor<'_, ReadWriteSource<'_>>,
    active: &MemTable,
    flusher: &MemTableFlusher,
    wal_flusher: &WalFlusher,
    our_epoch: u64,
    global_end: usize,
    index_specs: &[MemIndexSpec],
    next_generation: u64,
    make_memtable: &mut impl FnMut(u64, usize) -> Result<MemTable>,
) -> Result<MemTable> {
    // Mark frozen data durable in the WAL so the flush's `all_flushed_to_wal`
    // precondition holds and no WAL re-append is attempted.
    wal_flusher.advance_durable(global_end);
    cursor.shed_followers_for_frontier();
    flush_replayed_memtable(
        flusher,
        active,
        our_epoch,
        cursor.last_valid_wal_position(),
        global_end,
        index_specs,
    )
    .await?;
    make_memtable(next_generation, global_end)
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

    // Scope owns both `cursor` and `attempt` so any `Err(abort)` drops both
    // (returning 100% of `BudgetLease` bytes to `SharedMemoryBudget`) strictly
    // before issuing a `manifest_store.latest()` coherence re-check.
    let replay_outcome: std::result::Result<RecoveryAttempt, ReadOnlyAbort> = async {
        let boundary_pos = manifest_1.replay_after_wal_entry_position;
        let base_generation = manifest_1.current_generation;
        let tailer = WalTailer::new(
            storage.clone(),
            base_path.clone(),
            &details.dir_id,
            shard_id,
        );
        let used_prefetch = AtomicBool::new(false);
        // `fence_position = None`: zero speculative prefetch GETs; stops strictly
        // at the first gap so post-gap unacknowledged entries are never read.
        let mut cursor = WalReplayCursor::new(
            WalReplayReader::new(
                &tailer,
                boundary_pos.saturating_add(1),
                None,
                &used_prefetch,
            ),
            ReadOnlySource,
            CursorMeta {
                shard_id,
                epoch_ceiling: manifest_1.writer_epoch,
                base_generation,
                boundary_pos,
            },
        );
        let thresholds = ReplayThresholds {
            max_memtable_size: config.max_memtable_size,
            max_memtable_rows: config.max_memtable_rows,
            max_resident_bytes: config.max_unflushed_memtable_bytes,
        };
        let mut attempt = RecoveryAttempt::new(budget);

        while let CursorStep::Entry(entry) = cursor.next_entry().await? {
            let position = entry.entry_position;
            let rotate_to_generation = cursor.validate_generation_advance(
                position,
                entry.generation,
                attempt.active.as_ref(),
            )?;

            // Resolve schema and maintained index specs lazily on the first
            // non-skipped, non-empty unflushed entry.
            let writer_schema = schema_cell
                .get_or_try_init(|| load_recovery_writer_schema(dataset, details, config))
                .await?;

            if let Some((generation, global_end, freeze)) = if attempt.active.is_none() {
                Some((base_generation, 0, false))
            } else {
                rotate_to_generation.map(|generation| {
                    let global_end = attempt
                        .active
                        .as_ref()
                        .expect("active")
                        .batch_store()
                        .global_end();
                    (generation, global_end, true)
                })
            } {
                if freeze {
                    attempt.freeze_active();
                }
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
            let batches = cursor.prepare_entry_batches(
                position,
                entry.batches,
                &storage_schema,
                &writer_schema.pk_columns,
            )?;

            let entry_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
            if let RotationPlan::RotateSize {
                next_generation,
                global_end,
            } = cursor
                .plan_entry_rotation(
                    position,
                    entry.generation,
                    attempt.active.as_ref().expect("active memtable"),
                    thresholds,
                    batches.len(),
                    entry_rows,
                )
                .await?
            {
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

            // Normalize BEFORE memory admission so retained bytes reflect trimmed
            // dictionaries and pushed-down struct nulls.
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

            // Reconcile down immediately to exact retained_bytes (releasing any
            // shared-buffer overestimate).
            let after_append_bytes = attempt.accounted_bytes();
            attempt.lease.sync_to(
                after_append_bytes,
                shard_id,
                "reconciling retained batch store bytes",
            )?;

            attempt = index_replayed_batches_bounded(attempt, prev_batches..new_batches, shard_id)
                .await?;
            cursor.commit_entry(position, entry.generation)?;
        }

        Ok(attempt)
    }
    .await;

    let attempt = match replay_outcome {
        Ok(attempt) => attempt,
        Err(ReadOnlyAbort::Fatal(err)) => return Err(err),
        Err(ReadOnlyAbort::CoherenceMismatch) => return Ok(AttemptOutcome::CoherenceMismatch),
        Err(ReadOnlyAbort::CheckCoherenceOrFatal(err)) => {
            return if manifest_coherence_changed(manifest_store, &manifest_1).await? {
                Ok(AttemptOutcome::CoherenceMismatch)
            } else {
                Err(err)
            };
        }
    };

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

#[cfg(test)]
mod startup_read_tests {
    use super::*;
    use crate::dataset::mem_wal::util::{shard_wal_path, wal_entry_filename};
    use crate::dataset::mem_wal::wal::{
        FENCE_SENTINEL_KEY, WRITER_EPOCH_KEY, serialize_appender_batches,
        serialize_pipelined_appender_batches,
    };
    use arrow_array::Int32Array;
    use arrow_ipc::writer::StreamWriter;
    use arrow_schema::{DataType, Field, Fields};
    use bytes::Bytes;
    use lance_core::error::FenceReason;
    use rstest::rstest;

    enum AuxiliaryRead {
        Lookahead,
        Boundary,
        SurvivingAnchor,
    }

    fn test_batch(id: i32) -> RecordBatch {
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "id",
            DataType::Int32,
            false,
        )]));
        RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(vec![id]))]).unwrap()
    }

    async fn put_wal_entry(
        storage: &Storage,
        wal_dir: &Path,
        position: u64,
        epoch: u64,
        pipelined: bool,
        generation: Option<u64>,
        batches: &[RecordBatch],
    ) {
        let bytes = if batches.is_empty() {
            let mut metadata = std::collections::HashMap::new();
            metadata.insert(WRITER_EPOCH_KEY.to_string(), epoch.to_string());
            metadata.insert(FENCE_SENTINEL_KEY.to_string(), "true".to_string());
            let schema = Arc::new(ArrowSchema::new_with_metadata(Fields::empty(), metadata));
            let mut buf = Vec::new();
            StreamWriter::try_new(&mut buf, &schema)
                .unwrap()
                .finish()
                .unwrap();
            buf
        } else if pipelined {
            serialize_pipelined_appender_batches(batches, epoch, generation, None).unwrap()
        } else {
            serialize_appender_batches(batches, epoch, generation, None).unwrap()
        };
        storage
            .put_payload(
                &wal_dir.clone().join(wal_entry_filename(position)),
                bytes.into(),
            )
            .await
            .unwrap();
    }

    fn rw_cursor<'a>(
        tailer: &'a WalTailer,
        manifest_store: &'a ShardManifestStore,
        meta: CursorMeta,
        fence_position: Option<u64>,
        verified: Option<VerifiedReplayPrefetch>,
        used: &'a AtomicBool,
    ) -> WalReplayCursor<'a, ReadWriteSource<'a>> {
        WalReplayCursor::new(
            WalReplayReader::with_verified_prefetch(
                tailer,
                meta.boundary_pos.saturating_add(1),
                fence_position,
                used,
                verified,
            ),
            ReadWriteSource {
                manifest_store,
                fence_position,
            },
            meta,
        )
    }

    fn ro_cursor<'a>(
        tailer: &'a WalTailer,
        meta: CursorMeta,
        used: &'a AtomicBool,
    ) -> WalReplayCursor<'a, ReadOnlySource> {
        WalReplayCursor::new(
            WalReplayReader::new(tailer, meta.boundary_pos.saturating_add(1), None, used),
            ReadOnlySource,
            meta,
        )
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
        let manifest_store = ShardManifestStore::new(Arc::clone(&storage), &path, "", shard_id, 2);
        let tailer = WalTailer::new(storage, path, "", shard_id);
        let used = AtomicBool::new(false);
        let source = ReadWriteSource {
            manifest_store: &manifest_store,
            fence_position: Some(8),
        };
        let error = match read {
            AuxiliaryRead::Lookahead => {
                let meta = CursorMeta {
                    shard_id,
                    epoch_ceiling: 2,
                    base_generation: 1,
                    boundary_pos: 0,
                };
                let mut cursor = rw_cursor(
                    &tailer,
                    &manifest_store,
                    meta,
                    Some(8),
                    Some(verified),
                    &used,
                );
                cursor.find_next_generation_position(1).await.unwrap_err()
            }
            AuxiliaryRead::Boundary => {
                let mut reader = WalReplayReader::with_verified_prefetch(
                    &tailer,
                    1,
                    Some(8),
                    &used,
                    Some(verified),
                );
                let meta = CursorMeta {
                    shard_id,
                    epoch_ceiling: 2,
                    base_generation: 1,
                    boundary_pos: 2,
                };
                resolve_boundary_epoch(&mut reader, &source, meta, 4)
                    .await
                    .unwrap_err()
            }
            AuxiliaryRead::SurvivingAnchor => {
                let mut reader = WalReplayReader::with_verified_prefetch(
                    &tailer,
                    1,
                    Some(8),
                    &used,
                    Some(verified),
                );
                let meta = CursorMeta {
                    shard_id,
                    epoch_ceiling: 2,
                    base_generation: 1,
                    boundary_pos: 3,
                };
                resolve_boundary_epoch(&mut reader, &source, meta, 4)
                    .await
                    .unwrap_err()
            }
        };
        assert!(error.to_string().contains(&format!(
            "WAL entry at position {malformed_position} for shard {shard_id} has invalid IPC framing"
        )));
    }

    #[tokio::test]
    async fn cursor_lookahead_higher_epoch_fences_rw_and_triggers_ro_coherence_mismatch() {
        let storage = Arc::new(Storage::memory());
        let path = Path::from("dataset");
        let shard_id = Uuid::new_v4();

        let wal_dir = shard_wal_path(&path, "", &shard_id);

        // Pos 1: valid unstamped entry at epoch 2.
        // Pos 2: higher-epoch entry at epoch 3 (> ceiling 2) during lookahead.
        put_wal_entry(&storage, &wal_dir, 1, 2, false, None, &[test_batch(1)]).await;
        put_wal_entry(&storage, &wal_dir, 2, 3, false, Some(1), &[test_batch(2)]).await;

        let meta = CursorMeta {
            shard_id,
            epoch_ceiling: 2,
            base_generation: 1,
            boundary_pos: 0,
        };
        let manifest_store = ShardManifestStore::new(Arc::clone(&storage), &path, "", shard_id, 2);
        let tailer = WalTailer::new(Arc::clone(&storage), path, "", shard_id);
        let used_rw = AtomicBool::new(false);
        let used_ro = AtomicBool::new(false);

        let mut rw = rw_cursor(&tailer, &manifest_store, meta, None, None, &used_rw);
        let rw_err = rw.find_next_generation_position(1).await.unwrap_err();
        assert_eq!(
            rw_err.fence_reason(),
            Some(FenceReason::PeerClaimedEpoch),
            "RW lookahead must fail with PeerClaimedEpoch fencing, got {rw_err:?}"
        );

        let mut ro = ro_cursor(&tailer, meta, &used_ro);
        let ro_abort = ro.find_next_generation_position(1).await.unwrap_err();
        assert!(
            matches!(ro_abort, ReadOnlyAbort::CoherenceMismatch),
            "RO lookahead must trigger CoherenceMismatch on higher-epoch entry"
        );
    }

    #[tokio::test]
    async fn lookahead_isolates_epoch_and_boundary_state_across_gc_for_rw_and_ro() {
        let storage = Arc::new(Storage::memory());
        let path = Path::from("dataset");
        let shard_id = Uuid::new_v4();
        let wal_dir = shard_wal_path(&path, "", &shard_id);

        // Boundary at pos 1 (epoch 3).
        // Pos 2: unstamped serial prefix at lower epoch 1 (does not load boundary).
        // Pos 3: pipelined epoch-2 orphan (< boundary 3 -> skipped; boundary 3 preserved).
        // Pos 4: valid pipelined epoch-3 entry (must NOT be skipped even though pos 5 has epoch 4!).
        // Pos 5: stamped pipelined epoch-4 entry (within ceiling 4).
        put_wal_entry(&storage, &wal_dir, 1, 3, false, Some(1), &[test_batch(10)]).await;
        put_wal_entry(&storage, &wal_dir, 2, 1, false, None, &[test_batch(20)]).await;
        put_wal_entry(&storage, &wal_dir, 3, 2, true, None, &[test_batch(30)]).await;
        put_wal_entry(&storage, &wal_dir, 4, 3, true, None, &[test_batch(40)]).await;
        put_wal_entry(&storage, &wal_dir, 5, 4, true, Some(1), &[test_batch(50)]).await;

        let meta = CursorMeta {
            shard_id,
            epoch_ceiling: 4,
            base_generation: 1,
            boundary_pos: 1,
        };
        let manifest_store = ShardManifestStore::new(Arc::clone(&storage), &path, "", shard_id, 2);
        let tailer = WalTailer::new(Arc::clone(&storage), path, "", shard_id);

        // Subcase A: Lookahead observes boundary epoch 3 and later epoch 4 at pos 5,
        // but MUST NOT leak boundary_anchor_loaded or epoch 4 into ordered replay.
        let used_rw = AtomicBool::new(false);
        let mut rw = rw_cursor(&tailer, &manifest_store, meta, None, None, &used_rw);
        let used_ro = AtomicBool::new(false);
        let mut ro = ro_cursor(&tailer, meta, &used_ro);

        let CursorStep::Entry(e2_rw) = rw.next_entry().await.unwrap() else {
            panic!("expected entry at pos 2");
        };
        let CursorStep::Entry(e2_ro) = ro.next_entry().await.ok().unwrap() else {
            panic!("expected RO entry at pos 2");
        };
        assert_eq!(e2_rw.entry_position, 2);
        assert_eq!(e2_ro.entry_position, 2);

        assert_eq!(rw.find_next_generation_position(2).await.unwrap(), Some(5));
        assert_eq!(
            ro.find_next_generation_position(2).await.ok().unwrap(),
            Some(5)
        );
        assert!(
            !rw.epoch_state.boundary_anchor_loaded && !ro.epoch_state.boundary_anchor_loaded,
            "lookahead must never promote boundary_anchor_loaded into ordered replay"
        );
        assert_eq!(rw.epoch_state.max_seen_epoch, 1);
        assert_eq!(ro.epoch_state.max_seen_epoch, 1);

        rw.commit_entry(2, e2_rw.generation).unwrap();
        ro.commit_entry(2, e2_ro.generation).ok().unwrap();

        // Next ordered entry resolves boundary epoch 3 on pos 3, skips epoch-2
        // orphan while retaining max_seen_epoch == 3, and yields pos 4 (epoch 3).
        let CursorStep::Entry(e4_rw) = rw.next_entry().await.unwrap() else {
            panic!("expected valid entry at pos 4 for RW");
        };
        let CursorStep::Entry(e4_ro) = ro.next_entry().await.ok().unwrap() else {
            panic!("expected valid entry at pos 4 for RO");
        };
        assert_eq!(e4_rw.entry_position, 4);
        assert_eq!(e4_ro.entry_position, 4);
        assert!(rw.epoch_state.boundary_anchor_loaded && ro.epoch_state.boundary_anchor_loaded);
        assert_eq!(rw.epoch_state.max_seen_epoch, 3);
        assert_eq!(ro.epoch_state.max_seen_epoch, 3);
        assert_eq!(
            rw.last_valid_wal_position(),
            2,
            "skipped orphan at pos 3 must not advance last_valid_wal_position"
        );
        rw.commit_entry(4, e4_rw.generation).unwrap();
        ro.commit_entry(4, e4_ro.generation).ok().unwrap();

        let CursorStep::Entry(e5_rw) = rw.next_entry().await.unwrap() else {
            panic!("expected stamped entry at pos 5 for RW");
        };
        let CursorStep::Entry(e5_ro) = ro.next_entry().await.ok().unwrap() else {
            panic!("expected stamped entry at pos 5 for RO");
        };
        assert_eq!(e5_rw.entry_position, 5);
        assert_eq!(e5_ro.entry_position, 5);

        // Subcase B: External WAL GC removes boundary entry (pos 1) BETWEEN
        // lookahead and ordered consumption of the first pipelined entry ->
        // both RW and RO must re-resolve boundary and fail closed with Error::IO.
        let used_rw_gc = AtomicBool::new(false);
        let mut rw_gc = rw_cursor(&tailer, &manifest_store, meta, None, None, &used_rw_gc);
        let used_ro_gc = AtomicBool::new(false);
        let mut ro_gc = ro_cursor(&tailer, meta, &used_ro_gc);

        assert!(matches!(
            rw_gc.next_entry().await.unwrap(),
            CursorStep::Entry(e) if e.entry_position == 2
        ));
        assert!(matches!(
            ro_gc.next_entry().await.ok().unwrap(),
            CursorStep::Entry(e) if e.entry_position == 2
        ));
        assert_eq!(
            rw_gc.find_next_generation_position(2).await.unwrap(),
            Some(5)
        );
        assert_eq!(
            ro_gc.find_next_generation_position(2).await.ok().unwrap(),
            Some(5)
        );
        rw_gc.commit_entry(2, None).unwrap();
        ro_gc.commit_entry(2, None).ok().unwrap();

        storage
            .delete(&wal_dir.join(wal_entry_filename(1)))
            .await
            .unwrap();

        let rw_gc_err = rw_gc.next_entry().await.err().unwrap();
        assert!(
            matches!(rw_gc_err, Error::IO { .. })
                && rw_gc_err
                    .to_string()
                    .contains("boundary entry 1 and all earlier epoch anchors were removed"),
            "RW must fail closed after concurrent boundary GC, got {rw_gc_err:?}"
        );

        let ro_gc_abort = ro_gc.next_entry().await.err().unwrap();
        assert!(
            matches!(
                ro_gc_abort,
                ReadOnlyAbort::CheckCoherenceOrFatal(Error::IO { .. })
            ),
            "RO must route concurrent boundary GC through CheckCoherenceOrFatal(Error::IO)"
        );
    }

    #[tokio::test]
    async fn cursor_watermark_and_generation_advance_invariants() {
        let storage = Arc::new(Storage::memory());
        let path = Path::from("dataset");
        let shard_id = Uuid::new_v4();

        let wal_dir = shard_wal_path(&path, "", &shard_id);

        // Base generation = 2, boundary = 0.
        // Pos 1: empty fence entry (epoch 2) -> advances watermark to 1.
        // Pos 2: already-flushed generation 1 (epoch 2) -> advances watermark to 2.
        // Pos 3: pipelined orphan at epoch 1 (< 2) -> must NOT advance watermark.
        // Pos 4: unflushed generation 2 (epoch 2) -> watermark stays 2 until commit_entry.
        put_wal_entry(&storage, &wal_dir, 1, 2, false, None, &[]).await;
        put_wal_entry(&storage, &wal_dir, 2, 2, false, Some(1), &[test_batch(1)]).await;
        put_wal_entry(&storage, &wal_dir, 3, 1, true, Some(2), &[test_batch(2)]).await;
        put_wal_entry(&storage, &wal_dir, 4, 2, false, Some(2), &[test_batch(3)]).await;

        let meta = CursorMeta {
            shard_id,
            epoch_ceiling: 2,
            base_generation: 2,
            boundary_pos: 0,
        };
        let manifest_store = ShardManifestStore::new(Arc::clone(&storage), &path, "", shard_id, 2);
        let tailer = WalTailer::new(Arc::clone(&storage), path, "", shard_id);
        let used = AtomicBool::new(false);
        let mut cursor = rw_cursor(&tailer, &manifest_store, meta, None, None, &used);

        // validate_generation_advance with no active memtable (RO pre-alloc):
        // same generation is a no-op, while jumping ahead to gen 3 is a gap.
        assert_eq!(
            cursor
                .validate_generation_advance(4, Some(2), None)
                .unwrap(),
            None
        );
        let gap_err = cursor
            .validate_generation_advance(4, Some(3), None)
            .unwrap_err();
        assert!(
            gap_err
                .to_string()
                .contains("has generation 3 ahead of expected generation 2"),
            "unexpected gap error: {gap_err:?}"
        );

        let CursorStep::Entry(entry) = cursor.next_entry().await.unwrap() else {
            panic!("expected entry at pos 4");
        };
        assert_eq!(entry.entry_position, 4);
        assert_eq!(
            cursor.last_valid_wal_position(),
            2,
            "watermark must advance across empty pos 1 and already-flushed pos 2, but not orphan pos 3 or uncommitted pos 4"
        );
        cursor.commit_entry(4, entry.generation).unwrap();
        assert_eq!(cursor.last_valid_wal_position(), 4);
        assert!(matches!(
            cursor.next_entry().await.unwrap(),
            CursorStep::Done {
                next_wal_position: 5
            }
        ));
    }
}
