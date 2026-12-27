// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! SSTable compaction by reference.
//!
//! Compacts a shard's oldest SSTables into the base table with merge-insert
//! (keyed upsert) semantics without rewriting rows. Each SSTable's data file
//! joins the base where it lies, as a new fragment whose data file points at
//! the generation's `data/` directory through a registered base path. For a
//! table with a primary key, the compactor reads only the key and
//! `_tombstone` columns, finds the base rows holding an incoming key with a
//! broadcast hash join, and writes deletion vectors for those rows and for
//! superseded or deleted SSTable rows. The commit that adopts the files also
//! advances the shard's compaction watermark.
//!
//! ```text
//! _{dir_id}_mem_wal/{shard}/{random}_gen_{g}/data/{file}.lance
//!           │  adopted in place through the base path
//!           │  "__mem_wal_{dir_id}/{shard}/{random}_gen_{g}"
//!           ▼
//! Operation::Update { new_fragments: adopted files + deletion vectors,
//!                     updated_fragments: base rows replaced by incoming keys,
//!                     inserted_rows_filter: the batch's keys, exact,
//!                     compacted_sstables: {shard: g} }
//! ```
//!
//! A backlog is compacted in bounded batches, one commit each: a batch takes
//! the oldest generations, at most
//! [`CompactSsTablesByReference::max_batch_sstables`], while their keys stay
//! within [`CompactSsTablesByReference::max_batch_keys`] and
//! [`CompactSsTablesByReference::max_batch_key_bytes`], so the batch's key set
//! always fits one worker's memory as the broadcast side of the join.
//!
//! ```text
//! plan ── SSTables, recorded sizes ──► ByReferenceCompactionPlan { tasks }
//!          (no key read, no commit)        │ serializable; run tasks anywhere
//!            ┌─────────────────────────────┼─────────────────────────────┐
//!            ▼                             ▼                             ▼
//!  task 0: read and resolve      task 1: ...                    task N-1: ...
//!  the batch's keys; join its base split; write the split's deletion vectors
//!  and those of the SSTables it owns; stage their index segments; hash its
//!  share of the keys  ──►  {fragments, deletion files, segments, key hashes}
//!            └─────────────────────────────┼─────────────────────────────┘
//!                                          ▼
//! commit_compaction_by_reference ── Update (manifest only) ── CreateIndex (referenced segments)
//! ```
//!
//! With [`ByReferenceCommitWork::Tasks`], the default, the commit only
//! writes manifests, and the per-key and per-fragment work divides among the
//! tasks; [`ByReferenceCompactionPlan::register_bases`] registers the batch's
//! generation bases while the tasks run. The adoption commits at the tasks'
//! read version, so deletion vectors other passes wrote since are merged with
//! the pass's own when it rebases. Adopted index segments keep the SSTable's
//! files and read the SSTable's fragment id as the adopted fragment's through
//! local fragment aliases; index maintenance consolidates them. With
//! [`ByReferenceCommitWork::Committer`], the plan reads and resolves the
//! batch's keys and registers the bases, and the committer reads the keys
//! again, writes every deletion vector, and remaps and merges the adopted
//! segments.
//!
//! A task finds the replaced rows of its split by looking the batch's keys up
//! in the key column's scalar index, or by scanning the split's key column
//! against the key set. [`CompactSsTablesByReference::join_strategy`] picks
//! one by a cost model, or forces either.
//!
//! A pass commits up to three times: `UpdateBases` registers the batch's
//! generation bases, `Update` adopts the files and deletes replaced rows, and,
//! best effort, `CreateIndex` adopts the SSTables' compatible index segments.
//! Every other index catches up through `optimize_indices`.
//!
//! Each generation's base is flagged `remove_when_unreferenced`: the commit
//! that drops its last reference removes it, whether that is a later pass
//! superseding the generation's rows, `compact_files`, or a delete. A base
//! registered by a plan that never commits goes with the commit whose
//! watermark covers its generation.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::Hasher;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_array::{Array, ArrayRef, RecordBatch};
use arrow_row::{RowConverter, SortField};
use chrono::Utc;
use futures::{StreamExt, TryStreamExt};
use lance_core::utils::address::RowAddress;
use lance_core::utils::deletion::DeletionVector;
use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_core::{Error, ROW_ADDR, Result};
use lance_index::IndexCriteria;
use lance_index::mem_wal::{CompactedSsTable, MemWalIndexDetails, SsTable};
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::scalar::RowAddrTranslator;
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_io::object_store::ObjectStoreParams;
use lance_select::RowAddrTreeMap;
use lance_table::format::key_existence::{
    FilterType, KeyExistenceFilter, extract_key_value_from_batch,
};
use lance_table::format::overlay::TOMBSTONE_FIELD_ID;
use lance_table::format::overlay::staleness::{collect_overlay_stale_frags, overlaid_fragments};
use lance_table::format::{BasePath, DataFile, DeletionFile, Fragment, IndexMetadata, pb};
use lance_table::io::deletion::{relative_deletion_file_path, write_deletion_file};
pub use lance_table::system_index::mem_wal::{
    MEM_WAL_BASE_NAME_PREFIX, is_mem_wal_base, mem_wal_base_name,
};
use lance_table_runtime::write::{AppliedDeletions, apply_deletions};
use log::{info, warn};
use prost::Message;
use roaring::{RoaringBitmap, RoaringTreemap};
use rustc_hash::{FxHashMap, FxHasher};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::MemWalLocation;
use super::TOMBSTONE;
use super::api::DatasetMemWalExt;
use super::util::derived_store_params;
use crate::Dataset;
use crate::dataset::DATA_DIR;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::fragment::FileFragment;
use crate::dataset::index::LanceIndexStoreExt;
use crate::dataset::transaction::{Operation, Transaction, UpdateMode};
use crate::dataset::write::CommitBuilder;
use crate::index::scalar::IndexDetails;
use crate::index::scalar_logical::{load_named_scalar_segments, open_scalar_index_segments};
use crate::index::segment::segment_has_btree_details;
use crate::index::{DatasetIndexExt, DatasetIndexInternalExt};

/// Default of [`CompactSsTablesByReference::max_batch_sstables`].
pub const DEFAULT_MAX_BATCH_SSTABLES: usize = 32;

/// Default of [`CompactSsTablesByReference::max_batch_keys`]: 2^22.
pub const DEFAULT_MAX_BATCH_KEYS: u64 = 1 << 22;

/// Default of [`CompactSsTablesByReference::max_batch_key_bytes`]: 256 MiB.
pub const DEFAULT_MAX_BATCH_KEY_BYTES: u64 = 256 << 20;

/// Default of [`CompactSsTablesByReference::split_rows`].
pub const DEFAULT_SPLIT_ROWS: u64 = 8_000_000;

/// A fragment id that never appears in a manifest, used only to name the
/// deletion file of a fragment whose id is assigned at commit. The name is
/// then pinned through [`DeletionFile::path`](lance_table::format::DeletionFile).
const UNASSIGNED_FRAGMENT_ID: u64 = u64::MAX;

/// What one committed pass did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompactByReferenceStats {
    /// Base table version the pass committed.
    pub version: u64,
    /// Base table version of the separate commit that adopted the SSTables'
    /// index segments, made after [`Self::version`]. `None` when no segment
    /// was adopted. A caller continuing from the pass should read at least
    /// this version, or a commit planned on [`Self::version`] can conflict
    /// with the adoption.
    pub index_version: Option<u64>,
    /// Generation the shard's compaction watermark now covers; for a round,
    /// the highest of its shards', each listed in
    /// [`Self::compacted_sstables`].
    pub compacted_generation: u64,
    /// SSTables in the pass's batch.
    pub batch_sstables: usize,
    /// Requested SSTables left for later batches.
    pub remaining_sstables: usize,
    /// Distinct primary keys of the batch: the broadcast side of the join and
    /// the commit's exact key set.
    pub batch_keys: u64,
    /// SSTables adopted as base fragments. An SSTable whose rows are all
    /// superseded or deleted is not adopted.
    pub adopted_fragments: usize,
    /// Live rows the adopted fragments contribute.
    pub adopted_rows: u64,
    /// Base rows deleted because an incoming key replaced or deleted them.
    pub deleted_base_rows: u64,
    /// SSTable rows hidden because a newer generation superseded them or they
    /// are tombstones.
    pub deleted_sstable_rows: u64,
    /// Join tasks the base was split into.
    pub join_tasks: usize,
    /// Base rows the join scanned, counting fragments joined again before a
    /// retried commit.
    pub scanned_base_rows: u64,
    /// SSTable index segments adopted into base indexes. The segments a pass
    /// adopts for one index are merged, so each index gains one segment.
    pub adopted_index_segments: usize,
    /// Committed index segments the table references where an SSTable wrote
    /// them, with no copy.
    pub referenced_index_segments: usize,
    /// Referenced index segments that read the SSTable's fragment id as the
    /// adopted one through local fragment aliases.
    pub aliased_index_segments: usize,
    /// Committed index segments written for the table: remapped or merged by
    /// the committer.
    pub written_index_segments: usize,
    /// What became of each index the pass had segments for.
    pub index_adoption: IndexAdoptionOutcomes,
    /// Base paths removed by the pass's commit: those of earlier adopted
    /// generations whose last reference its deletions dropped, and those an
    /// abandoned plan registered for generations now compacted.
    pub removed_bases: usize,
    /// Commit attempts, counting the one that succeeded.
    pub attempts: u32,
    /// Which process did the pass's per-key and per-fragment work.
    pub commit_work: ByReferenceCommitWork,
    /// [`ByReferenceCommitWork::Tasks`]: a commit retried after a concurrent
    /// change, for which the committer wrote some deletion vectors itself;
    /// see [`Self::dv_rewritten_fragments`].
    pub committer_fallback: bool,
    /// [`ByReferenceCommitWork::Tasks`]: the commit registered a base path the
    /// plan's caller had not, instead of finding them all registered.
    pub bases_registered_in_commit: bool,
    /// Per shard the commit advanced, the generation its watermark now covers.
    pub compacted_sstables: Vec<CompactedSsTable>,
    /// Shards of a round that left it before its commit, because another
    /// compactor covered or changed them or one of their base paths was lost.
    /// Their batches stay for a later pass.
    pub dropped_shards: Vec<Uuid>,
    /// Base fragments joined again before a retried commit: fragments added or
    /// rewritten since the plan, and, when a shard left the round, the
    /// fragments holding rows the round replaced.
    pub rejoined_fragments: usize,
    /// [`ByReferenceCommitWork::Tasks`]: base fragments whose deletion vector
    /// the committer wrote instead of keeping the tasks', because they were
    /// joined again or a concurrent delete changed them. 0 on a first attempt.
    pub dv_rewritten_fragments: usize,
    /// Wall-clock time of each step of the pass.
    pub timings: CompactByReferenceTimings,
}

/// Per index, what became of the SSTable segments a pass prepared for it.
/// A skipped or failed index catches up by append instead.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexAdoptionOutcomes {
    /// Indexes that gained the pass's segment.
    pub adopted: usize,
    /// Indexes skipped because a concurrent commit already indexed one of the
    /// adopted fragments.
    pub skipped_overlap: usize,
    /// Indexes skipped because the latest version no longer has the index or
    /// one of the adopted fragments.
    pub skipped_stale: usize,
    /// Indexes whose commit failed or still conflicted after the retries, or
    /// 1 when preparing the segments failed.
    pub failed: usize,
    /// Commit attempts after the first.
    pub retries: u32,
    /// Committed segments merged with the pass's own into one segment, to keep
    /// a B-tree index within its segment bound.
    pub merged_segments: usize,
    /// Milliseconds spent merging them.
    pub merge_ms: u64,
}

/// What one adoption of index segments committed.
struct AdoptedSegments {
    /// SSTable segments adopted.
    count: usize,
    /// Committed segments the table references where the SSTable wrote them.
    referenced: usize,
    /// Referenced segments read through local fragment aliases.
    aliased: usize,
    /// Committed segments written for the table.
    written: usize,
    version: u64,
}

impl AdoptedSegments {
    fn new(count: usize, committed: &[IndexMetadata], version: u64) -> Self {
        // Only a segment referenced where the SSTable wrote it names a base.
        let referenced = committed.iter().filter(|segment| segment.base_id.is_some());
        let aliased = referenced
            .clone()
            .filter(|segment| !segment.local_fragment_aliases.is_empty())
            .count();
        let referenced = referenced.count();
        Self {
            count,
            referenced,
            aliased,
            written: committed.len() - referenced,
            version,
        }
    }
}

/// Milliseconds a pass spent in each step. Steps that repeat on a commit
/// conflict sum over the attempts.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactByReferenceTimings {
    /// Choosing the batch: reading its keys, resolved newest-first, or, when
    /// the tasks resolve it, opening its SSTables.
    pub read_keys_ms: u64,
    /// Registering the generations' base paths (`UpdateBases`) in the plan, or
    /// in the commit when the plan's caller left them unregistered.
    pub register_bases_ms: u64,
    /// Joining the batch's keys with the base: the join tasks' wall-clock
    /// time when the pass runs them, plus the joins of fragments that changed
    /// before a retried commit.
    pub lookup_ms: u64,
    /// Writing deletion vectors and committing the `Update`.
    pub commit_ms: u64,
    /// Merging and committing the adopted index segments; with
    /// [`ByReferenceCommitWork::Tasks`], only committing them.
    pub adopt_indexes_ms: u64,
    /// Measurements of each join task the pass ran or was given.
    #[serde(default)]
    pub join_tasks: Vec<ByReferenceTaskStats>,
}

/// Where a join task got the batch's keys.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeysSource {
    /// Read once by the plan and shared by every task of the pass.
    #[default]
    Plan,
    /// Read once by [`ByReferenceCompactionPlan::execute_tasks`] and shared
    /// by the tasks of that call.
    Call,
    /// Read by the task itself.
    Task,
}

/// How a join task finds the base rows that hold a key of the batch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ByReferenceJoinStrategy {
    /// Look the keys up in the key column's scalar index when the lookup
    /// costs less than scanning the rows the index covers, and scan otherwise.
    #[default]
    Auto,
    /// Look the keys up in the index wherever it can answer, whatever the
    /// lookup costs. Fragments the index cannot answer are scanned.
    Probe,
    /// Scan the task's fragments and match their keys against the batch's key
    /// set: a broadcast hash join whose work divides with the split.
    Scan,
}

/// Which process does a pass's per-key and per-fragment work.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ByReferenceCommitWork {
    /// The join tasks do it. Every task resolves the batch newest-first from
    /// the keys it reads anyway, writes the deletion vectors of the base
    /// fragments and SSTables it owns, stages those SSTables' index segments,
    /// and hashes its share of the commit's key set. The plan reads no key,
    /// and the commit writes only the manifest. It references the SSTables'
    /// index segments where they are, reading each SSTable's fragment id as
    /// the adopted one through local fragment aliases.
    #[default]
    Tasks,
    /// The plan resolves the batch and reads its keys; the committer reads
    /// them again, writes every deletion vector, and remaps and merges the
    /// adopted index segments.
    Committer,
}

/// Measurements of one join task.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ByReferenceTaskStats {
    pub task_index: usize,
    pub fragments: usize,
    pub scanned_rows: u64,
    pub deleted_rows: u64,
    pub keys_source: KeysSource,
    pub join_strategy: ByReferenceJoinStrategy,
    /// Reading the batch's keys for this task or call: waiting on the scans.
    pub keys_io_ms: u64,
    /// Building the key set from the rows read.
    pub keys_build_ms: u64,
    /// Checking out the plan's read version.
    pub checkout_ms: u64,
    /// Opening the scan of the task's fragments.
    pub scan_open_ms: u64,
    /// Waiting on the scan for batches.
    pub scan_wait_ms: u64,
    /// Converting key columns and probing the key set.
    pub probe_ms: u64,
    pub batches: u64,
    /// Fragments whose rows the key column's scalar index found, rather than
    /// a scan of the key column.
    pub index_fragments: usize,
    /// Index segments the task's lookup searched.
    pub index_segments: usize,
    /// Rows of the task's fragments the key column's index covers, looked up
    /// or scanned: the task scans them when that costs less.
    pub index_covered_rows: u64,
    /// Looking the batch's keys up in the index and checking the rows found.
    pub index_lookup_ms: u64,
    /// Rows the index matched in the task's fragments, deleted ones included.
    pub index_hits: u64,
    /// The task's wall-clock milliseconds, from start to result.
    pub wall_ms: u64,
    pub start_unix_us: u64,
    pub end_unix_us: u64,
    /// [`ByReferenceCommitWork::Tasks`]: resolving the batch newest-first
    /// once its keys are read.
    pub resolve_ms: u64,
    /// Writing the deletion vectors of the base fragments the task owns.
    pub base_deletions_ms: u64,
    /// Base fragments that gained a deletion vector or were removed.
    pub base_deletion_fragments: usize,
    /// SSTables the task owns.
    pub owned_sstables: usize,
    /// Writing the deletion vectors of the SSTables the task owns.
    pub sstable_deletions_ms: u64,
    /// Staging the owned SSTables' compatible index segments.
    pub index_copy_ms: u64,
    /// Index segments the task staged, to be referenced where the SSTable
    /// wrote them.
    pub index_segments_referenced: usize,
    /// Keys the task hashed for the commit's key set.
    pub hashed_keys: u64,
}

/// Result of [`CompactSsTablesByReference::execute`] and
/// [`commit_compaction_by_reference`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompactByReferenceOutcome {
    /// The pass committed.
    Committed(Box<CompactByReferenceStats>),
    /// Another compactor already compacted the generations. From
    /// [`CompactSsTablesByReference::execute`] and
    /// [`CompactSsTablesByReference::plan`]: every requested generation. From
    /// [`commit_compaction_by_reference`]: the plan's batch, so plan again
    /// while [`ByReferenceCompactionPlan::remaining_sstables`] is nonzero.
    Skipped {
        /// The shard's compaction watermark at the version that was read.
        compacted_generation: u64,
    },
}

/// Compact a shard's SSTables into the base table by reference.
///
/// [`Self::execute`] compacts the oldest batch of the requested SSTables in
/// one commit and runs its join tasks in this process;
/// [`Self::execute_all`] repeats it until every requested SSTable is
/// compacted.
///
/// ```no_run
/// # use std::sync::Arc;
/// # use lance::{Dataset, Result};
/// # use lance::dataset::mem_wal::compaction::{CompactSsTablesByReference, CompactByReferenceOutcome};
/// # use lance_index::mem_wal::SsTable;
/// # async fn run(dataset: Arc<Dataset>, dir_id: String, shard: uuid::Uuid, sstables: Vec<SsTable>) -> Result<()> {
/// let outcome = CompactSsTablesByReference::new(dataset, dir_id, shard, sstables)
///     .execute()
///     .await?;
/// if let CompactByReferenceOutcome::Committed(stats) = outcome {
///     println!("adopted {} rows at version {}", stats.adopted_rows, stats.version);
/// }
/// # Ok(()) }
/// ```
///
/// To spread the join over workers, plan the batch, run its tasks wherever
/// the table can be opened, and commit their results in one process:
///
/// ```no_run
/// # use std::sync::Arc;
/// # use lance::{Dataset, Result};
/// # use lance::dataset::mem_wal::compaction::{CompactSsTablesByReference, commit_compaction_by_reference};
/// # use lance_index::mem_wal::SsTable;
/// # async fn run(dataset: Arc<Dataset>, dir_id: String, shard: uuid::Uuid, sstables: Vec<SsTable>) -> Result<()> {
/// let Some(plan) = CompactSsTablesByReference::new(dataset.clone(), dir_id, shard, sstables)
///     .plan()
///     .await?
/// else {
///     return Ok(()); // already compacted
/// };
/// let mut results = Vec::new();
/// for task in plan.tasks() {
///     // Serializable: send `task` to a worker, which opens the table and runs
///     results.push(task.execute(&dataset).await?);
/// }
/// commit_compaction_by_reference(dataset, plan, results).await?;
/// # Ok(()) }
/// ```
///
/// Returns [`Error::NotSupported`] when the pass cannot be done by reference,
/// so callers can fall back to a merge-insert compaction:
///
/// * the table uses stable row ids, whose updates must keep row ids;
/// * an SSTable is not one fragment with one data file in the base's data
///   storage version;
/// * the base has a non-nullable field that an SSTable does not hold.
#[derive(Debug, Clone)]
pub struct CompactSsTablesByReference {
    dataset: Arc<Dataset>,
    dir_id: String,
    shard_id: Uuid,
    sstables: Vec<SsTable>,
    adopt_indexes: bool,
    max_batch_sstables: usize,
    max_batch_keys: u64,
    max_batch_key_bytes: u64,
    split_rows: u64,
    split_concurrency: usize,
    join_strategy: ByReferenceJoinStrategy,
    commit_work: ByReferenceCommitWork,
    retry_timeout: Duration,
}

/// One SSTable, read for a pass.
struct LoadedSsTable {
    sstable: SsTable,
    fragment: Fragment,
    data_file: DataFile,
    physical_rows: u64,
    /// Offsets of the rows the SSTable's own deletion vector keeps.
    live: RoaringBitmap,
    /// Offsets the pass hides: superseded rows and tombstones.
    hidden: RoaringBitmap,
    /// Encoded size of the primary keys of the live rows.
    key_bytes: u64,
    dataset: Arc<Dataset>,
}

impl LoadedSsTable {
    /// Offsets of the rows the pass adopts.
    fn visible(&self) -> RoaringBitmap {
        &self.live - &self.hidden
    }
}

/// The keys of a batch, in the row encoding of the primary key.
struct BatchKeys {
    converter: RowConverter,
    /// Row-format bytes of each key, looked up without allocating a row, with
    /// the shard group of the plan whose SSTable holds it.
    keys: FxHashMap<Box<[u8]>, u32>,
    /// Hashes of the keys for the commit's exact key set; empty unless asked for.
    hashes: HashSet<u64>,
    io_ms: u64,
    build_ms: u64,
}

impl BatchKeys {
    fn new(base: &Dataset, pk_ids: &[i32]) -> Result<Self> {
        let fields = pk_ids
            .iter()
            .map(|id| {
                let field = base
                    .schema()
                    .field_by_id(*id)
                    .ok_or_else(|| Error::internal(format!("primary-key field {id} not found")))?;
                Ok(SortField::new(field.data_type()))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            converter: RowConverter::new(fields)?,
            keys: FxHashMap::default(),
            hashes: HashSet::new(),
            io_ms: 0,
            build_ms: 0,
        })
    }

    /// The batch's keys as one column, for a single-column key.
    fn key_column(&self) -> Result<ArrayRef> {
        let parser = self.converter.parser();
        let mut columns = self
            .converter
            .convert_rows(self.keys.keys().map(|key| parser.parse(key)))?;
        Ok(columns.swap_remove(0))
    }

    /// The exact key set the commit carries, so that concurrent keyed writers
    /// and other shards' passes are checked key by key.
    fn filter(&self, pk_ids: &[i32]) -> KeyExistenceFilter {
        KeyExistenceFilter {
            field_ids: pk_ids.to_vec(),
            filter: FilterType::Xxh64Set(self.hashes.clone()),
        }
    }
}

/// One SSTable of a planned batch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct PlannedSsTable {
    sstable: SsTable,
    uri: String,
    fragment: Fragment,
    data_file: DataFile,
    physical_rows: u64,
    /// Offsets the adopted fragment's deletion vector hides: rows the
    /// SSTable's own deletion vector hides, superseded rows and tombstones.
    #[serde(with = "roaring_bitmap_bytes")]
    masked: RoaringBitmap,
    /// Rows the pass hides: superseded rows and tombstones.
    hidden_rows: u64,
    /// The generation's base, `None` when no row is adopted, or, when the
    /// tasks resolve the batch, until the commit looks it up.
    base_id: Option<u32>,
    /// Whether the SSTable stores Managed blobs, so its base binds its root.
    #[serde(default)]
    managed: bool,
    /// Index of the SSTable's shard among the plan's shards.
    #[serde(default)]
    shard: usize,
    /// Whether the SSTable's manifest lists index segments.
    #[serde(default)]
    indexed: bool,
}

impl PlannedSsTable {
    /// Whether the SSTable's base must bind its root rather than its `data/`:
    /// for its Managed blobs.
    fn requires_root(&self) -> bool {
        self.managed
    }

    /// Whether a new base binds the SSTable's root, so the table can reference
    /// its index segments.
    fn prefers_root(&self, references_segments: bool) -> bool {
        self.indexed && references_segments
    }

    fn visible_rows(&self) -> u64 {
        self.physical_rows - self.masked.len()
    }

    fn visible(&self) -> RoaringBitmap {
        let mut visible = RoaringBitmap::new();
        visible.insert_range(0..self.physical_rows as u32);
        visible -= &self.masked;
        visible
    }
}

/// One shard of a plan: a pass plans one, a round
/// ([`plan_compaction_round`]) several.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlannedShard {
    shard_id: Uuid,
    /// The shard's compaction watermark at the plan's read version.
    start_watermark: Option<u64>,
    /// Requested SSTables of the shard left for later batches.
    remaining_sstables: usize,
}

impl PlannedShard {
    pub fn shard_id(&self) -> Uuid {
        self.shard_id
    }

    /// Requested SSTables of the shard left for later batches.
    pub fn remaining_sstables(&self) -> usize {
        self.remaining_sstables
    }
}

/// The plan of one batch: its SSTables, the bases registered for them, and
/// the join tasks the base is split into. A round's plan holds a batch of
/// each of several shards, joined with the base in one split and committed
/// together.
///
/// Serializable, like its tasks and their results: a plan, its tasks and the
/// results may cross processes as JSON. The plan does not carry the batch's
/// keys; each task reads them from the SSTables. With
/// [`ByReferenceCommitWork::Tasks`] the plan registers no base: call
/// [`Self::register_bases`] while the tasks run, or leave it to the commit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ByReferenceCompactionPlan {
    plan_id: Uuid,
    read_version: u64,
    dir_id: String,
    shards: Vec<PlannedShard>,
    key_field_ids: Vec<i32>,
    /// The shards' batches, each shard's in generation order.
    sstables: Vec<PlannedSsTable>,
    batch_keys: u64,
    tasks: Vec<ByReferenceCompactionTask>,
    adopt_indexes: bool,
    split_rows: u64,
    split_concurrency: usize,
    #[serde(default)]
    join_strategy: ByReferenceJoinStrategy,
    #[serde(default)]
    commit_work: ByReferenceCommitWork,
    retry_timeout_ms: u64,
    timings: CompactByReferenceTimings,
}

impl ByReferenceCompactionPlan {
    /// The join tasks, to run anywhere the table can be opened.
    pub fn tasks(&self) -> &[ByReferenceCompactionTask] {
        &self.tasks
    }

    /// The base table version the plan was made at, after registering bases.
    pub fn read_version(&self) -> u64 {
        self.read_version
    }

    /// The generation the shard's watermark covers once the plan commits; for
    /// a round, the highest of its shards', each listed by
    /// [`Self::compacted_sstables`].
    pub fn compacted_generation(&self) -> u64 {
        self.sstables
            .iter()
            .map(|sstable| sstable.sstable.generation)
            .max()
            .unwrap_or_default()
    }

    /// Per shard of the plan, the generation its watermark covers once the
    /// plan commits.
    pub fn compacted_sstables(&self) -> Vec<CompactedSsTable> {
        let mut last = vec![0u64; self.shards.len()];
        for sstable in &self.sstables {
            last[sstable.shard] = last[sstable.shard].max(sstable.sstable.generation);
        }
        self.shards
            .iter()
            .zip(last)
            .map(|(shard, generation)| CompactedSsTable::new(shard.shard_id, generation))
            .collect()
    }

    /// The plan's shards.
    pub fn shards(&self) -> &[PlannedShard] {
        &self.shards
    }

    /// SSTables of the plan's batch.
    pub fn batch_sstables(&self) -> usize {
        self.sstables.len()
    }

    /// Requested SSTables left for later batches, over the plan's shards.
    pub fn remaining_sstables(&self) -> usize {
        self.shards
            .iter()
            .map(|shard| shard.remaining_sstables)
            .sum()
    }

    /// Distinct primary keys of the batch.
    pub fn batch_keys(&self) -> u64 {
        self.batch_keys
    }

    /// Run `tasks` of this plan in this process, `concurrency` at a time,
    /// reading the batch's keys once for all of them. `dataset` is the table,
    /// at any version. A worker given several tasks runs them this way.
    pub async fn execute_tasks(
        &self,
        dataset: &Dataset,
        tasks: &[ByReferenceCompactionTask],
        concurrency: usize,
    ) -> Result<Vec<ByReferenceTaskResult>> {
        if let Some(task) = tasks.iter().find(|task| task.plan_id != self.plan_id) {
            return Err(Error::invalid_input(format!(
                "join task {} does not belong to this plan",
                task.task_index
            )));
        }
        if tasks.is_empty() {
            return Ok(Vec::new());
        }
        let dataset = dataset.checkout_version(self.read_version).await?;
        if self.commit_work == ByReferenceCommitWork::Tasks {
            let dataset = Arc::new(dataset);
            let partitions: Vec<usize> = tasks.iter().map(|task| task.task_index).collect();
            let resolved = Arc::new(
                resolve_batch(
                    &dataset,
                    &self.sstable_uris(),
                    &self.sstable_groups(),
                    &self.key_field_ids,
                    self.tasks.len(),
                    &partitions,
                )
                .await?,
            );
            let mut results: Vec<ByReferenceTaskResult> = futures::stream::iter(tasks.to_vec())
                .map(|task| {
                    let dataset = dataset.clone();
                    let resolved = resolved.clone();
                    tokio::spawn(async move { task.run(&dataset, &resolved).await })
                })
                .buffer_unordered(concurrency.max(1))
                .map(|ran| {
                    ran.map_err(|error| Error::internal(format!("join task failed: {error}")))?
                })
                .try_collect()
                .await?;
            for result in &mut results {
                result.stats.keys_source = KeysSource::Call;
            }
            if let Some(first) = results.first_mut() {
                first.stats.keys_io_ms = resolved.io_ms;
                first.stats.resolve_ms = resolved.resolve_ms;
            }
            return Ok(results);
        }
        let keys =
            read_batch_keys(&dataset, &self.sstable_uris(), &self.key_field_ids, false).await?;
        let (keys_io_ms, keys_build_ms) = (keys.io_ms, keys.build_ms);
        let mut results = join_in_process(
            Arc::new(dataset),
            tasks.to_vec(),
            Arc::new(keys),
            concurrency,
        )
        .await?;
        for result in &mut results {
            result.stats.keys_source = KeysSource::Call;
        }
        if let Some(first) = results.first_mut() {
            first.stats.keys_io_ms = keys_io_ms;
            first.stats.keys_build_ms = keys_build_ms;
        }
        Ok(results)
    }

    /// Register the base paths the plan's SSTables are adopted through, unless
    /// they are registered already. A [`ByReferenceCommitWork::Tasks`] plan
    /// registers none, so its caller can run this while the tasks run; the
    /// commit registers whatever is still missing. `dataset` is the table, at
    /// any version.
    pub async fn register_bases(&self, dataset: &Dataset) -> Result<()> {
        let mut latest = dataset.clone();
        latest.checkout_latest().await?;
        ensure_bases(
            &mut latest,
            &self.wanted_bases(),
            Duration::from_millis(self.retry_timeout_ms),
        )
        .await
        .map_err(|error| in_step("registering base paths", error))?;
        Ok(())
    }

    /// Name, root and binding of the base each SSTable with a row to adopt
    /// needs.
    fn wanted_bases(&self) -> Vec<Option<WantedBase>> {
        self.sstables
            .iter()
            .map(|sstable| {
                (sstable.visible_rows() > 0).then(|| WantedBase {
                    name: mem_wal_base_name(
                        &self.dir_id,
                        &self.shards[sstable.shard].shard_id,
                        &sstable.sstable.path,
                    ),
                    root: sstable.uri.trim_end_matches('/').to_string(),
                    requires_root: sstable.requires_root(),
                    prefers_root: sstable.prefers_root(self.references_segments()),
                })
            })
            .collect()
    }

    /// Whether the commit adopts index segments the tasks staged, which it
    /// references through generation bases that bind their roots.
    fn references_segments(&self) -> bool {
        self.adopt_indexes && self.commit_work == ByReferenceCommitWork::Tasks
    }

    fn sstable_uris(&self) -> Vec<String> {
        self.sstables
            .iter()
            .map(|sstable| sstable.uri.clone())
            .collect()
    }

    /// The shard group of each SSTable, as the tasks resolve the batch.
    fn sstable_groups(&self) -> Vec<u32> {
        self.sstables
            .iter()
            .map(|sstable| sstable.shard as u32)
            .collect()
    }

    /// Take the shards at `leaving` out of the plan, with their SSTables and
    /// what the tasks prepared for those SSTables.
    fn drop_shards(&mut self, leaving: &HashSet<usize>, prepared: Option<&mut PreparedTaskWork>) {
        let keep: Vec<bool> = self
            .sstables
            .iter()
            .map(|sstable| !leaving.contains(&sstable.shard))
            .collect();
        if let Some(prepared) = prepared {
            let mut keep = keep.iter();
            prepared.sstables.retain(|_| *keep.next().unwrap_or(&false));
        }
        let mut keep = keep.iter();
        self.sstables.retain(|_| *keep.next().unwrap_or(&false));
        let mut renumbered = vec![0usize; self.shards.len()];
        let mut next = 0;
        for (index, slot) in renumbered.iter_mut().enumerate() {
            if !leaving.contains(&index) {
                *slot = next;
                next += 1;
            }
        }
        let mut index = 0;
        self.shards.retain(|_| {
            index += 1;
            !leaving.contains(&(index - 1))
        });
        for sstable in &mut self.sstables {
            sstable.shard = renumbered[sstable.shard];
        }
    }
}

/// A base path an adopted SSTable needs.
struct WantedBase {
    name: String,
    root: String,
    /// Whether the base must bind the SSTable's root as a dataset root, for
    /// its Managed blobs.
    requires_root: bool,
    /// Whether a new base binds the root, so the generation's index segments
    /// resolve under it. One already bound to `data/` is still used.
    prefers_root: bool,
}

/// One join task: a contiguous range of the base's fragments, balanced by
/// rows, joined with the batch's keys.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ByReferenceCompactionTask {
    plan_id: Uuid,
    task_index: usize,
    read_version: u64,
    fragment_ids: Vec<u64>,
    key_field_ids: Vec<i32>,
    sstable_uris: Vec<String>,
    /// The shard group of each of `sstable_uris`; empty for one shard.
    #[serde(default)]
    sstable_groups: Vec<u32>,
    #[serde(default)]
    join_strategy: ByReferenceJoinStrategy,
    #[serde(default)]
    commit_work: ByReferenceCommitWork,
    /// [`ByReferenceCommitWork::Tasks`]: the SSTables whose deletion vectors
    /// and index segments this task writes.
    #[serde(default)]
    owned_sstables: Vec<OwnedSsTable>,
    /// Tasks of the plan; the task hashes the batch keys of its partition.
    #[serde(default)]
    task_count: usize,
    #[serde(default)]
    adopt_indexes: bool,
}

/// An SSTable a task owns: the plan's SSTable at `index`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct OwnedSsTable {
    index: usize,
    physical_rows: u64,
    /// The fragment id the SSTable's own files store.
    fragment_id: u64,
    /// Offsets the SSTable's own deletion vector hides.
    #[serde(with = "roaring_bitmap_bytes")]
    masked: RoaringBitmap,
}

/// What a [`ByReferenceCommitWork::Tasks`] task prepared for the commit.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
struct TaskWork {
    /// The task's base fragments that gained rows to delete, carrying their
    /// new deletion files.
    updated_fragments: Vec<Fragment>,
    /// The task's base fragments whose every row is now deleted.
    removed_fragment_ids: Vec<u64>,
    sstables: Vec<OwnedResult>,
    /// Hashes of the batch keys in the task's partition, for the commit's
    /// exact key set.
    #[serde(with = "u64s_base64")]
    key_hashes: Vec<u64>,
    /// Distinct keys of the batch, as the task resolved it.
    batch_keys: u64,
    /// Digest of the task's resolution, which every task of a plan must share.
    resolution: u64,
}

/// One owned SSTable, ready to adopt.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
struct OwnedResult {
    index: usize,
    /// The adopted fragment's deletion vector, `None` when it hides no row.
    deletion_file: Option<DeletionFile>,
    /// Rows the adopted fragment shows; 0 when the SSTable is not adopted.
    visible_rows: u64,
    /// Rows the pass hides: superseded rows and tombstones.
    hidden_rows: u64,
    segments: Vec<StagedSegment>,
}

/// An SSTable index segment to adopt, left where the SSTable wrote it for the
/// commit to reference through the generation's base. Its files store the
/// SSTable's fragment id.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct StagedSegment {
    stored_fragment_id: u32,
    /// The segment's metadata, protobuf-encoded.
    #[serde(with = "bytes_base64")]
    metadata: Vec<u8>,
}

/// The base rows one join task found holding a key of the batch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ByReferenceTaskResult {
    plan_id: Uuid,
    task_index: usize,
    read_version: u64,
    #[serde(with = "roaring_treemap_bytes")]
    deleted_rows: RoaringTreemap,
    scanned_rows: u64,
    join_ms: u64,
    #[serde(default)]
    stats: ByReferenceTaskStats,
    #[serde(default)]
    work: Option<TaskWork>,
}

impl ByReferenceTaskResult {
    /// Measurements of the task.
    pub fn stats(&self) -> &ByReferenceTaskStats {
        &self.stats
    }

    /// Base rows the task found holding a key of the batch.
    pub fn deleted_rows(&self) -> u64 {
        self.deleted_rows.len()
    }

    /// Base rows the task scanned.
    pub fn scanned_rows(&self) -> u64 {
        self.scanned_rows
    }

    /// Wall-clock milliseconds the task took, reading the keys included.
    pub fn join_ms(&self) -> u64 {
        self.join_ms
    }
}

impl ByReferenceCompactionTask {
    /// Fragments of the base the task joins.
    pub fn fragment_ids(&self) -> &[u64] {
        &self.fragment_ids
    }

    /// Read the batch's keys from its SSTables and join them with this task's
    /// fragments, as `dataset` was at the plan's read version.
    pub async fn execute(&self, dataset: &Dataset) -> Result<ByReferenceTaskResult> {
        let started = Instant::now();
        let start_unix_us = unix_us();
        let dataset = Arc::new(if dataset.manifest().version == self.read_version {
            dataset.clone()
        } else {
            dataset.checkout_version(self.read_version).await?
        });
        let checkout_ms = elapsed_ms(started);
        if self.commit_work == ByReferenceCommitWork::Tasks {
            let resolved = resolve_batch(
                &dataset,
                &self.sstable_uris,
                &self.sstable_groups,
                &self.key_field_ids,
                self.task_count,
                &[self.task_index],
            )
            .await?;
            let mut result = self.run(&dataset, &resolved).await?;
            result.join_ms = elapsed_ms(started);
            result.stats.keys_source = KeysSource::Task;
            result.stats.keys_io_ms = resolved.io_ms;
            result.stats.resolve_ms = resolved.resolve_ms;
            result.stats.checkout_ms = checkout_ms;
            result.stats.wall_ms = result.join_ms;
            result.stats.start_unix_us = start_unix_us;
            return Ok(result);
        }
        let keys =
            read_batch_keys(&dataset, &self.sstable_uris, &self.key_field_ids, false).await?;
        let mut result = self.join(&dataset, &keys).await?;
        result.join_ms = elapsed_ms(started);
        result.stats.keys_source = KeysSource::Task;
        result.stats.keys_io_ms = keys.io_ms;
        result.stats.keys_build_ms = keys.build_ms;
        result.stats.checkout_ms = checkout_ms;
        result.stats.wall_ms = result.join_ms;
        result.stats.start_unix_us = start_unix_us;
        Ok(result)
    }

    async fn join(
        &self,
        dataset: &Arc<Dataset>,
        keys: &BatchKeys,
    ) -> Result<ByReferenceTaskResult> {
        let started = Instant::now();
        let start_unix_us = unix_us();
        let by_id: HashMap<u64, &Fragment> = dataset
            .manifest()
            .fragments
            .iter()
            .map(|fragment| (fragment.id, fragment))
            .collect();
        let fragments = self
            .fragment_ids
            .iter()
            .map(|id| {
                by_id
                    .get(id)
                    .map(|fragment| (*fragment).clone())
                    .ok_or_else(|| {
                        Error::invalid_input(format!(
                            "fragment {id} of the join task is not in version {}",
                            self.read_version
                        ))
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut stats = ByReferenceTaskStats {
            task_index: self.task_index,
            fragments: fragments.len(),
            join_strategy: self.join_strategy,
            start_unix_us,
            ..Default::default()
        };
        let split_rows: u64 = fragments
            .iter()
            .map(|fragment| fragment.physical_rows.unwrap_or(0) as u64)
            .sum();
        // The index matches -0.0 and 0.0 as one key, the scan by their bytes.
        // Under `Auto`, a split the index could not answer more cheaply even
        // with one segment covering all of it skips loading the index.
        let index_answers = self.key_field_ids.len() == 1
            && !keys.keys.is_empty()
            && dataset
                .schema()
                .field_by_id(self.key_field_ids[0])
                .is_some_and(|field| !field.data_type().is_floating());
        let probe_index = match self.join_strategy {
            ByReferenceJoinStrategy::Auto => index_answers && index_probe_pays(keys, 1, split_rows),
            ByReferenceJoinStrategy::Probe => index_answers,
            ByReferenceJoinStrategy::Scan => false,
        };
        let (deleted_rows, scanned_rows) = if probe_index {
            let forced = self.join_strategy == ByReferenceJoinStrategy::Probe;
            join_through_index(
                dataset,
                self.key_field_ids[0],
                fragments,
                keys,
                forced,
                &mut stats,
            )
            .await?
        } else {
            join_fragments(dataset, &self.key_field_ids, fragments, keys, &mut stats).await?
        };
        let join_ms = elapsed_ms(started);
        stats.scanned_rows = scanned_rows;
        stats.deleted_rows = deleted_rows.len();
        stats.wall_ms = join_ms;
        stats.end_unix_us = unix_us();
        Ok(ByReferenceTaskResult {
            plan_id: self.plan_id,
            task_index: self.task_index,
            read_version: self.read_version,
            deleted_rows,
            scanned_rows,
            join_ms,
            stats,
            work: None,
        })
    }

    /// The whole task of a [`ByReferenceCommitWork::Tasks`] plan, with the
    /// batch already resolved: join the task's fragments, write their deletion
    /// vectors, prepare the SSTables it owns, and hash its share of the keys.
    async fn run(
        &self,
        dataset: &Arc<Dataset>,
        resolved: &ResolvedBatch,
    ) -> Result<ByReferenceTaskResult> {
        let started = Instant::now();
        let start_unix_us = unix_us();
        let mut result = if self.key_field_ids.is_empty() || self.fragment_ids.is_empty() {
            ByReferenceTaskResult {
                plan_id: self.plan_id,
                task_index: self.task_index,
                read_version: self.read_version,
                deleted_rows: RoaringTreemap::new(),
                scanned_rows: 0,
                join_ms: 0,
                stats: ByReferenceTaskStats {
                    task_index: self.task_index,
                    join_strategy: self.join_strategy,
                    start_unix_us,
                    ..Default::default()
                },
                work: None,
            }
        } else {
            self.join(dataset, &resolved.keys).await?
        };

        let step = Instant::now();
        let applied = if result.deleted_rows.is_empty() {
            AppliedDeletions::default()
        } else {
            apply_deletions(dataset.table_view(), &result.deleted_rows).await?
        };
        result.stats.base_deletions_ms = elapsed_ms(step);
        result.stats.base_deletion_fragments =
            applied.updated_fragments.len() + applied.removed_fragment_ids.len();

        let base_indices = if self.adopt_indexes && !self.owned_sstables.is_empty() {
            dataset.load_indices().await?
        } else {
            Arc::new(Vec::new())
        };
        let mut sstables = Vec::with_capacity(self.owned_sstables.len());
        for owned in &self.owned_sstables {
            let hidden = resolved.hidden.get(owned.index).ok_or_else(|| {
                Error::invalid_input(format!(
                    "join task {} owns SSTable {}, which the plan does not have",
                    self.task_index, owned.index
                ))
            })?;
            let masked = &owned.masked | hidden;
            let visible_rows = owned.physical_rows - masked.len();
            let mut prepared = OwnedResult {
                index: owned.index,
                visible_rows,
                hidden_rows: hidden.len(),
                ..Default::default()
            };
            if visible_rows > 0 {
                let step = Instant::now();
                let sstable = &resolved.sstables[owned.index];
                prepared.deletion_file = adopted_deletion_file(dataset, &masked).await?;
                result.stats.sstable_deletions_ms += elapsed_ms(step);
                if self.adopt_indexes {
                    let step = Instant::now();
                    let stored = u32::try_from(owned.fragment_id).map_err(|_| {
                        Error::invalid_input(format!(
                            "SSTable fragment id {} does not fit a row address",
                            owned.fragment_id
                        ))
                    })?;
                    prepared.segments =
                        stage_index_segments(dataset, &base_indices, sstable, stored).await?;
                    result.stats.index_copy_ms += elapsed_ms(step);
                    result.stats.index_segments_referenced += prepared.segments.len();
                }
            }
            sstables.push(prepared);
        }
        let key_hashes = resolved
            .hashes
            .get(&self.task_index)
            .cloned()
            .unwrap_or_default();
        result.stats.owned_sstables = sstables.len();
        result.stats.hashed_keys = key_hashes.len() as u64;
        result.stats.wall_ms = elapsed_ms(started);
        result.stats.end_unix_us = unix_us();
        result.work = Some(TaskWork {
            updated_fragments: applied.updated_fragments,
            removed_fragment_ids: applied.removed_fragment_ids,
            sstables,
            key_hashes,
            batch_keys: resolved.keys.keys.len() as u64,
            resolution: resolved.digest,
        });
        Ok(result)
    }
}

/// Stage each index segment of `sstable` that is compatible with a segment of
/// the same name in `base_indices` -- same fields, type, details and version.
///
/// A segment is staged as it is, for the commit to reference where the
/// SSTable wrote it, through the generation's base. Nothing is copied or
/// rewritten: its files keep the SSTable's fragment id, which the commit maps
/// to the adopted fragment's through the segment's local fragment aliases
/// when the two differ.
async fn stage_index_segments(
    dataset: &Dataset,
    base_indices: &[IndexMetadata],
    sstable: &Dataset,
    stored_fragment_id: u32,
) -> Result<Vec<StagedSegment>> {
    let stable_row_ids = dataset.manifest().uses_stable_row_ids();
    let mut staged = Vec::new();
    for segment in sstable.load_indices().await?.iter() {
        if !is_adoptable(segment, stable_row_ids)
            || !base_indices.iter().any(|base| is_compatible(base, segment))
        {
            continue;
        }
        let referenced = IndexMetadata {
            dataset_version: dataset.manifest().version,
            fragment_bitmap: None,
            base_id: None,
            local_fragment_aliases: Default::default(),
            ..segment.clone()
        };
        staged.push(StagedSegment {
            stored_fragment_id,
            metadata: pb::IndexMetadata::from(&referenced).encode_to_vec(),
        });
    }
    Ok(staged)
}

/// Whether an SSTable index segment can join a table index: neither a vector
/// segment -- an SSTable holds a one-partition IVF model, not the base
/// index's trained centroids -- nor one of a type that cannot remap or read
/// through aliases, nor one storing row ids on a table with stable row ids.
fn is_adoptable(segment: &IndexMetadata, stable_row_ids: bool) -> bool {
    segment.index_details.as_ref().is_some_and(|details| {
        let details = IndexDetails(details.clone());
        !details.is_vector()
            && details
                .get_plugin()
                .is_ok_and(|plugin| plugin.supports_batch_row_id_remapping())
    }) && (!stable_row_ids || segment.results_are_row_addrs())
}

/// Whether `segment` belongs to table index segment `base`.
fn is_compatible(base: &IndexMetadata, segment: &IndexMetadata) -> bool {
    base.name == segment.name
        && base.fields == segment.fields
        && base.index_version == segment.index_version
        && base.index_details == segment.index_details
}

/// A plan, or the watermark that already covers every requested generation.
enum Planned {
    Plan(Box<ByReferenceCompactionPlan>, Option<Arc<BatchKeys>>),
    Skipped(u64),
}

impl CompactSsTablesByReference {
    /// Compact `sstables` of shard `shard_id` of the MemWAL `dir_id`.
    ///
    /// Generations at or below the shard's compaction watermark are dropped;
    /// the rest must be consecutive and start right after the watermark.
    pub fn new(
        dataset: Arc<Dataset>,
        dir_id: impl Into<String>,
        shard_id: Uuid,
        sstables: Vec<SsTable>,
    ) -> Self {
        Self {
            dataset,
            dir_id: dir_id.into(),
            shard_id,
            sstables,
            adopt_indexes: true,
            max_batch_sstables: DEFAULT_MAX_BATCH_SSTABLES,
            max_batch_keys: DEFAULT_MAX_BATCH_KEYS,
            max_batch_key_bytes: DEFAULT_MAX_BATCH_KEY_BYTES,
            split_rows: DEFAULT_SPLIT_ROWS,
            split_concurrency: get_num_compute_intensive_cpus(),
            join_strategy: ByReferenceJoinStrategy::Auto,
            commit_work: ByReferenceCommitWork::Tasks,
            retry_timeout: Duration::from_secs(300),
        }
    }

    /// Adopt compatible SSTable index segments after the pass commits.
    /// Default `true`.
    pub fn adopt_indexes(mut self, adopt_indexes: bool) -> Self {
        self.adopt_indexes = adopt_indexes;
        self
    }

    /// Most SSTables a batch takes. Default 32.
    pub fn max_batch_sstables(mut self, max_batch_sstables: usize) -> Self {
        self.max_batch_sstables = max_batch_sstables.max(1);
        self
    }

    /// Most primary keys a batch takes, counted as the SSTables' rows, older
    /// duplicates included. It bounds the join's broadcast side and the
    /// commit's exact key set. A generation over the limit alone is a batch of
    /// its own: it was flushed from one MemTable. Default 2^22.
    pub fn max_batch_keys(mut self, max_batch_keys: u64) -> Self {
        self.max_batch_keys = max_batch_keys;
        self
    }

    /// Most bytes of encoded primary keys a batch takes, which bounds the
    /// broadcast side for wide keys. Default 256 MiB.
    pub fn max_batch_key_bytes(mut self, max_batch_key_bytes: u64) -> Self {
        self.max_batch_key_bytes = max_batch_key_bytes;
        self
    }

    /// Base rows per join task: the base is split into contiguous fragment
    /// ranges of about this many rows. Default 8,000,000.
    pub fn split_rows(mut self, split_rows: u64) -> Self {
        self.split_rows = split_rows.max(1);
        self
    }

    /// Join tasks [`Self::execute`] runs at once. Default: the number of
    /// compute-intensive CPUs.
    pub fn split_concurrency(mut self, split_concurrency: usize) -> Self {
        self.split_concurrency = split_concurrency.max(1);
        self
    }

    /// How the join tasks find the base rows holding a batch key. Carried by
    /// each task, so workers join as the plan says. Default
    /// [`ByReferenceJoinStrategy::Auto`].
    pub fn join_strategy(mut self, join_strategy: ByReferenceJoinStrategy) -> Self {
        self.join_strategy = join_strategy;
        self
    }

    /// Whether the join tasks or the plan and committer do the pass's per-key
    /// and per-fragment work. Default [`ByReferenceCommitWork::Tasks`]. A
    /// keyed batch with an SSTable that does not record its key bytes is
    /// planned with [`ByReferenceCommitWork::Committer`], since only reading
    /// its keys bounds the batch.
    pub fn commit_work(mut self, commit_work: ByReferenceCommitWork) -> Self {
        self.commit_work = commit_work;
        self
    }

    /// Wall-clock budget for the pass to rebase and retry its conflicting
    /// commits: registering base paths, the adoption itself, and adopting
    /// index segments. Default 300 seconds.
    pub fn retry_timeout(mut self, retry_timeout: Duration) -> Self {
        self.retry_timeout = retry_timeout;
        self
    }

    /// Compact the oldest batch of the requested SSTables, running its join
    /// tasks in this process.
    pub async fn execute(self) -> Result<CompactByReferenceOutcome> {
        loop {
            let (plan, keys) = match self.plan_batch(true).await? {
                Planned::Plan(plan, keys) => (*plan, keys),
                Planned::Skipped(compacted_generation) => {
                    return Ok(CompactByReferenceOutcome::Skipped {
                        compacted_generation,
                    });
                }
            };
            let remaining_sstables = plan.remaining_sstables();
            let step = Instant::now();
            let results = match &keys {
                // The tasks read the keys themselves; register the bases while
                // they run.
                _ if plan.commit_work == ByReferenceCommitWork::Tasks => {
                    let (registered, results) = futures::join!(
                        plan.register_bases(&self.dataset),
                        plan.execute_tasks(&self.dataset, &plan.tasks, self.split_concurrency),
                    );
                    registered?;
                    results?
                }
                Some(keys) if !plan.tasks.is_empty() => {
                    let dataset = Arc::new(self.dataset.checkout_version(plan.read_version).await?);
                    join_in_process(
                        dataset,
                        plan.tasks.clone(),
                        keys.clone(),
                        self.split_concurrency,
                    )
                    .await?
                }
                _ => Vec::new(),
            };
            match commit_plan(self.dataset.clone(), plan, results, keys, elapsed_ms(step)).await? {
                // Another compactor covered this batch first; the next batch
                // is still pending.
                CompactByReferenceOutcome::Skipped { .. } if remaining_sstables > 0 => continue,
                outcome => return Ok(outcome),
            }
        }
    }

    /// Compact every requested SSTable, one batch and one commit at a time.
    /// Returns the outcome of each batch.
    pub async fn execute_all(self) -> Result<Vec<CompactByReferenceOutcome>> {
        let mut outcomes = Vec::new();
        let mut dataset = self.dataset.clone();
        loop {
            let pass = Self {
                dataset: dataset.clone(),
                ..self.clone()
            };
            let outcome = pass.execute().await?;
            let done = match &outcome {
                CompactByReferenceOutcome::Committed(stats) => stats.remaining_sstables == 0,
                CompactByReferenceOutcome::Skipped { .. } => true,
            };
            outcomes.push(outcome);
            if done {
                return Ok(outcomes);
            }
            let mut latest = (*dataset).clone();
            latest.checkout_latest().await?;
            dataset = Arc::new(latest);
        }
    }

    /// Plan the oldest batch: choose it and split the base into join tasks.
    /// With [`ByReferenceCommitWork::Committer`], also read its keys and
    /// register its bases. `None` when another compactor already
    /// compacted every requested generation.
    pub async fn plan(self) -> Result<Option<ByReferenceCompactionPlan>> {
        Ok(match self.plan_batch(false).await? {
            Planned::Plan(plan, _) => Some(*plan),
            Planned::Skipped(_) => None,
        })
    }

    /// Plan the oldest uncompacted batch, planning again whenever another
    /// compactor covers part of the batch while its bases are registered.
    async fn plan_batch(&self, keep_keys: bool) -> Result<Planned> {
        let started = Instant::now();
        loop {
            if let Some(planned) = self.plan_batch_once(keep_keys, started).await? {
                return Ok(planned);
            }
        }
    }

    async fn plan_batch_once(&self, keep_keys: bool, started: Instant) -> Result<Option<Planned>> {
        let mut dataset = (*self.dataset).clone();
        dataset.checkout_latest().await?;

        if dataset.manifest().uses_stable_row_ids() {
            return Err(Error::not_supported(
                "compaction by reference does not support tables with stable row ids",
            ));
        }

        let details = self.details(&dataset).await?;
        let location = MemWalLocation::resolve(&dataset, &details).await?;
        let pk_ids = primary_key_ids(&dataset);
        let mut timings = CompactByReferenceTimings::default();
        let tasks = self.commit_work == ByReferenceCommitWork::Tasks;
        let (watermark, sstables) = match self
            .pick(&dataset, &details, &location, &pk_ids, tasks)
            .await?
        {
            ShardPick::Compacted(watermark) => return Ok(Some(Planned::Skipped(watermark))),
            ShardPick::Batch(batch) => {
                timings.read_keys_ms = elapsed_ms(started);
                let plan = self.tasks_plan(&dataset, pk_ids, vec![batch], timings, started);
                return Ok(Some(Planned::Plan(Box::new(plan), None)));
            }
            ShardPick::Unrecorded(watermark, sstables) => (watermark, sstables),
        };
        let (loaded, keys) = self
            .choose_batch(&dataset, &location, &sstables, &pk_ids)
            .await?;
        let remaining_sstables = sstables.len() - loaded.len();
        timings.read_keys_ms = elapsed_ms(started);

        // After every SSTable is known to be adoptable, so a pass that falls
        // back to rewriting leaves no base path behind.
        let step = Instant::now();
        let wanted = self.wanted_bases(&loaded);
        let base_ids = match ensure_bases(
            &mut dataset,
            &wanted,
            self.retry_timeout.saturating_sub(started.elapsed()),
        )
        .await
        {
            Ok(base_ids) => base_ids,
            Err(error) => {
                // Bases registered for generations another compactor has
                // just covered are removed again by the same commit.
                dataset.checkout_latest().await?;
                let moved = compacted_generation(&self.details(&dataset).await?, &self.shard_id);
                if moved > watermark && started.elapsed() < self.retry_timeout {
                    return Ok(None);
                }
                return Err(in_step("registering base paths", error));
            }
        };
        timings.register_bases_ms = elapsed_ms(step);

        let plan_id = Uuid::new_v4();
        let read_version = dataset.manifest().version;
        let sstable_uris: Vec<String> = loaded
            .iter()
            .map(|sstable| sstable.dataset.uri().to_string())
            .collect();
        let tasks = match &keys {
            Some(_) => split_fragments(&dataset.manifest().fragments, self.split_rows)
                .into_iter()
                .enumerate()
                .map(|(task_index, fragment_ids)| ByReferenceCompactionTask {
                    plan_id,
                    task_index,
                    read_version,
                    fragment_ids,
                    key_field_ids: pk_ids.clone(),
                    sstable_uris: sstable_uris.clone(),
                    sstable_groups: Vec::new(),
                    join_strategy: self.join_strategy,
                    commit_work: ByReferenceCommitWork::Committer,
                    owned_sstables: Vec::new(),
                    task_count: 0,
                    adopt_indexes: false,
                })
                .collect(),
            None => Vec::new(),
        };
        let planned = loaded
            .iter()
            .zip(base_ids)
            .map(|(sstable, base_id)| {
                let mut masked = RoaringBitmap::new();
                masked.insert_range(0..sstable.physical_rows as u32);
                masked -= &sstable.visible();
                PlannedSsTable {
                    sstable: sstable.sstable.clone(),
                    uri: sstable.dataset.uri().to_string(),
                    fragment: sstable.fragment.clone(),
                    data_file: sstable.data_file.clone(),
                    physical_rows: sstable.physical_rows,
                    masked,
                    hidden_rows: sstable.hidden.len(),
                    base_id,
                    managed: sstable.dataset.manifest().has_managed_blobs(),
                    shard: 0,
                    indexed: sstable.dataset.manifest().index_section.is_some(),
                }
            })
            .collect();
        let plan = ByReferenceCompactionPlan {
            plan_id,
            read_version,
            dir_id: self.dir_id.clone(),
            shards: vec![PlannedShard {
                shard_id: self.shard_id,
                start_watermark: watermark,
                remaining_sstables,
            }],
            key_field_ids: pk_ids,
            sstables: planned,
            batch_keys: keys.as_ref().map(|k| k.keys.len() as u64).unwrap_or(0),
            tasks,
            adopt_indexes: self.adopt_indexes,
            split_rows: self.split_rows,
            split_concurrency: self.split_concurrency,
            join_strategy: self.join_strategy,
            commit_work: ByReferenceCommitWork::Committer,
            retry_timeout_ms: self
                .retry_timeout
                .saturating_sub(started.elapsed())
                .as_millis() as u64,
            timings,
        };
        Ok(Some(Planned::Plan(
            Box::new(plan),
            keys.filter(|_| keep_keys).map(Arc::new),
        )))
    }

    /// The oldest SSTables whose keys fit the batch limits, loaded and
    /// resolved, with the batch's keys. A first SSTable over a limit is a
    /// batch alone.
    async fn choose_batch(
        &self,
        base: &Dataset,
        location: &MemWalLocation,
        sstables: &[SsTable],
        pk_ids: &[i32],
    ) -> Result<(Vec<LoadedSsTable>, Option<BatchKeys>)> {
        let mut loaded = Vec::new();
        let (mut rows, mut recorded_key_bytes) = (0u64, 0u64);
        for sstable in sstables.iter().take(self.max_batch_sstables) {
            let key_bytes = sstable.primary_key_bytes.unwrap_or(0);
            let over = |rows_after: u64| {
                !loaded.is_empty()
                    && !pk_ids.is_empty()
                    && (rows_after > self.max_batch_keys
                        || recorded_key_bytes + key_bytes > self.max_batch_key_bytes)
            };
            if over(rows + sstable.physical_rows.unwrap_or(0)) {
                break;
            }
            let next = match self.load(base, location, sstable.clone(), pk_ids).await {
                Ok(next) => next,
                // The batch ends before an SSTable it cannot adopt; the pass
                // that reaches it first reports why.
                Err(_) if !loaded.is_empty() => break,
                Err(error) => return Err(error),
            };
            if over(rows + next.physical_rows) {
                break;
            }
            rows += next.physical_rows;
            recorded_key_bytes += key_bytes;
            loaded.push(next);
        }
        if pk_ids.is_empty() {
            return Ok((loaded, None));
        }
        let keys = resolve_incoming(base, &mut loaded, pk_ids).await?;
        // Unrecorded key sizes are measured: keep the oldest SSTables whose
        // keys fit, and resolve them again.
        let measured: u64 = loaded.iter().map(|sstable| sstable.key_bytes).sum();
        if measured <= self.max_batch_key_bytes || loaded.len() == 1 {
            return Ok((loaded, Some(keys)));
        }
        let mut total = 0u64;
        let keep = loaded
            .iter()
            .take_while(|sstable| {
                total += sstable.key_bytes;
                total <= self.max_batch_key_bytes
            })
            .count()
            .max(1);
        loaded.truncate(keep);
        for sstable in loaded.iter_mut() {
            sstable.hidden = RoaringBitmap::new();
        }
        let keys = resolve_incoming(base, &mut loaded, pk_ids).await?;
        Ok((loaded, Some(keys)))
    }

    async fn details(&self, dataset: &Dataset) -> Result<MemWalIndexDetails> {
        mem_wal_details(dataset, &self.dir_id).await
    }

    /// The base each SSTable of `loaded` with a row to adopt needs: its
    /// `data/` directory, or its root as a dataset root when it stores Managed
    /// blobs, so their descriptors resolve under its own `_blobs/`.
    fn wanted_bases(&self, loaded: &[LoadedSsTable]) -> Vec<Option<WantedBase>> {
        loaded
            .iter()
            .map(|sstable| {
                (!sstable.visible().is_empty()).then(|| WantedBase {
                    name: mem_wal_base_name(&self.dir_id, &self.shard_id, &sstable.sstable.path),
                    root: sstable.dataset.uri().trim_end_matches('/').to_string(),
                    requires_root: sstable.dataset.manifest().has_managed_blobs(),
                    prefers_root: false,
                })
            })
            .collect()
    }

    /// The oldest SSTables whose recorded rows and key bytes fit the batch
    /// limits, without reading them. `None` when a keyed SSTable within reach
    /// does not record them, so only reading its keys can bound the batch. A
    /// first SSTable over a limit is a batch alone.
    fn choose_recorded(&self, sstables: &[SsTable], keyed: bool) -> Option<Vec<SsTable>> {
        let mut batch = Vec::new();
        let (mut rows, mut key_bytes) = (0u64, 0u64);
        for sstable in sstables.iter().take(self.max_batch_sstables) {
            let (sstable_rows, sstable_key_bytes) = if keyed {
                (sstable.physical_rows?, sstable.primary_key_bytes?)
            } else {
                (0, 0)
            };
            if !batch.is_empty()
                && keyed
                && (rows + sstable_rows > self.max_batch_keys
                    || key_bytes + sstable_key_bytes > self.max_batch_key_bytes)
            {
                break;
            }
            rows += sstable_rows;
            key_bytes += sstable_key_bytes;
            batch.push(sstable.clone());
        }
        Some(batch)
    }

    /// Open `batch` concurrently. The batch ends before an SSTable it cannot
    /// adopt; the pass that reaches it first reports why.
    async fn load_batch(
        &self,
        base: &Dataset,
        location: &MemWalLocation,
        batch: Vec<SsTable>,
        pk_ids: &[i32],
    ) -> Result<Vec<LoadedSsTable>> {
        let parallelism = base.table_state.object_store.io_parallelism().max(1);
        let opened: Vec<Result<LoadedSsTable>> = futures::stream::iter(batch)
            .map(|sstable| self.load(base, location, sstable, pk_ids))
            .buffered(parallelism)
            .collect()
            .await;
        let mut loaded = Vec::with_capacity(opened.len());
        for (index, sstable) in opened.into_iter().enumerate() {
            match sstable {
                Ok(sstable) => loaded.push(sstable),
                Err(error) if index == 0 => return Err(error),
                Err(_) => break,
            }
        }
        Ok(loaded)
    }

    /// What the shard has to compact at `dataset`. With `recorded`, the oldest
    /// batch is chosen from the sizes the MemWAL records, and opened.
    async fn pick(
        &self,
        dataset: &Dataset,
        details: &MemWalIndexDetails,
        location: &MemWalLocation,
        pk_ids: &[i32],
        recorded: bool,
    ) -> Result<ShardPick> {
        let watermark = compacted_generation(details, &self.shard_id);
        let mut sstables = self.sstables.clone();
        sstables.sort_by_key(|sstable| sstable.generation);
        sstables.dedup_by_key(|sstable| sstable.generation);
        sstables.retain(|sstable| watermark.is_none_or(|w| sstable.generation > w));
        if sstables.is_empty() {
            return Ok(ShardPick::Compacted(watermark.unwrap_or(0)));
        }
        check_consecutive(&sstables, watermark)?;
        if recorded && let Some(batch) = self.choose_recorded(&sstables, !pk_ids.is_empty()) {
            let loaded = self.load_batch(dataset, location, batch, pk_ids).await?;
            return Ok(ShardPick::Batch(ShardBatch {
                shard_id: self.shard_id,
                watermark,
                remaining_sstables: sstables.len() - loaded.len(),
                loaded,
            }));
        }
        Ok(ShardPick::Unrecorded(watermark, sstables))
    }

    /// The shard's batch in a round, `None` when every requested generation is
    /// compacted. When only reading their keys bounds the batch, they are read
    /// here and the tasks resolve the batch again.
    async fn round_batch(
        &self,
        dataset: &Dataset,
        details: &MemWalIndexDetails,
        location: &MemWalLocation,
        pk_ids: &[i32],
    ) -> Result<Option<ShardBatch>> {
        Ok(
            match self.pick(dataset, details, location, pk_ids, true).await? {
                ShardPick::Compacted(_) => None,
                ShardPick::Batch(batch) => Some(batch),
                ShardPick::Unrecorded(watermark, sstables) => {
                    let (loaded, _) = self
                        .choose_batch(dataset, location, &sstables, pk_ids)
                        .await?;
                    Some(ShardBatch {
                        shard_id: self.shard_id,
                        watermark,
                        remaining_sstables: sstables.len() - loaded.len(),
                        loaded,
                    })
                }
            },
        )
    }

    /// The plan of batches the tasks resolve, one per shard: base splits for
    /// the join, made once for every shard, and each SSTable assigned to one
    /// task, which writes its deletion vector and stages its index segments.
    /// No key is read and nothing is committed.
    fn tasks_plan(
        &self,
        dataset: &Dataset,
        pk_ids: Vec<i32>,
        batches: Vec<ShardBatch>,
        timings: CompactByReferenceTimings,
        started: Instant,
    ) -> ByReferenceCompactionPlan {
        let plan_id = Uuid::new_v4();
        let read_version = dataset.manifest().version;
        let mut shards = Vec::with_capacity(batches.len());
        let mut planned: Vec<PlannedSsTable> = Vec::new();
        for (shard, batch) in batches.into_iter().enumerate() {
            shards.push(PlannedShard {
                shard_id: batch.shard_id,
                start_watermark: batch.watermark,
                remaining_sstables: batch.remaining_sstables,
            });
            planned.extend(batch.loaded.iter().map(|sstable| {
                let mut masked = RoaringBitmap::new();
                masked.insert_range(0..sstable.physical_rows as u32);
                masked -= &sstable.live;
                PlannedSsTable {
                    sstable: sstable.sstable.clone(),
                    uri: sstable.dataset.uri().to_string(),
                    fragment: sstable.fragment.clone(),
                    data_file: sstable.data_file.clone(),
                    physical_rows: sstable.physical_rows,
                    masked,
                    hidden_rows: 0,
                    base_id: None,
                    managed: sstable.dataset.manifest().has_managed_blobs(),
                    shard,
                    indexed: sstable.dataset.manifest().index_section.is_some(),
                }
            }));
        }
        let sstable_uris: Vec<String> = planned.iter().map(|sstable| sstable.uri.clone()).collect();
        let sstable_groups: Vec<u32> = if shards.len() > 1 {
            planned.iter().map(|sstable| sstable.shard as u32).collect()
        } else {
            Vec::new()
        };
        let mut splits = if pk_ids.is_empty() {
            Vec::new()
        } else {
            split_fragments(&dataset.manifest().fragments, self.split_rows)
        };
        if splits.is_empty() && !planned.is_empty() {
            splits.push(Vec::new());
        }
        let task_count = splits.len();
        let mut owned = vec![Vec::new(); task_count];
        for (index, sstable) in planned.iter().enumerate() {
            owned[index % task_count].push(OwnedSsTable {
                index,
                physical_rows: sstable.physical_rows,
                fragment_id: sstable.fragment.id,
                masked: sstable.masked.clone(),
            });
        }
        let tasks = splits
            .into_iter()
            .zip(owned)
            .enumerate()
            .map(
                |(task_index, (fragment_ids, owned_sstables))| ByReferenceCompactionTask {
                    plan_id,
                    task_index,
                    read_version,
                    fragment_ids,
                    key_field_ids: pk_ids.clone(),
                    sstable_uris: sstable_uris.clone(),
                    sstable_groups: sstable_groups.clone(),
                    join_strategy: self.join_strategy,
                    commit_work: ByReferenceCommitWork::Tasks,
                    owned_sstables,
                    task_count,
                    adopt_indexes: self.adopt_indexes,
                },
            )
            .collect();
        ByReferenceCompactionPlan {
            plan_id,
            read_version,
            dir_id: self.dir_id.clone(),
            shards,
            key_field_ids: pk_ids,
            sstables: planned,
            batch_keys: 0,
            tasks,
            adopt_indexes: self.adopt_indexes,
            split_rows: self.split_rows,
            split_concurrency: self.split_concurrency,
            join_strategy: self.join_strategy,
            commit_work: ByReferenceCommitWork::Tasks,
            retry_timeout_ms: self
                .retry_timeout
                .saturating_sub(started.elapsed())
                .as_millis() as u64,
            timings,
        }
    }

    async fn load(
        &self,
        base: &Dataset,
        location: &MemWalLocation,
        sstable: SsTable,
        pk_ids: &[i32],
    ) -> Result<LoadedSsTable> {
        let uri = location.sstable_uri(&self.shard_id, &sstable.path);
        let dataset = open_sstable(base, location.store_params(), &uri).await?;
        let generation = sstable.generation;
        let unsupported = |reason: String| {
            Error::not_supported(format!(
                "SSTable generation {generation} of shard {} cannot be compacted by reference: \
                 {reason}",
                self.shard_id
            ))
        };
        let fragments = dataset.manifest().fragments.as_slice();
        let [fragment] = fragments else {
            return Err(unsupported(format!("it has {} fragments", fragments.len())));
        };
        let [data_file] = fragment.files.as_slice() else {
            return Err(unsupported(format!(
                "it has {} data files",
                fragment.files.len()
            )));
        };
        if data_file.base_id.is_some() || data_file.path.contains('/') {
            return Err(unsupported(format!(
                "its data file is at {:?}",
                data_file.path
            )));
        }
        // Base IDs in its descriptors would name bases of the SSTable, not of
        // the table, and a Kind 5 descriptor can only name a registered one.
        if !dataset.manifest().base_paths.is_empty() || !data_file.managed_base_ids.is_empty() {
            return Err(unsupported(
                "it registers base paths or names them in Managed blobs".to_string(),
            ));
        }
        let base_version = base.manifest().data_storage_format.lance_file_format();
        if data_file.file_version()? != base_version {
            return Err(unsupported(format!(
                "its data file version differs from the table's {base_version:?}"
            )));
        }
        let physical_rows = fragment
            .physical_rows
            .ok_or_else(|| unsupported("its row count is not recorded".to_string()))?
            as u64;

        let data_file = adopted_data_file(base, &dataset, data_file);
        let kept: HashSet<i32> = data_file
            .fields
            .iter()
            .copied()
            .filter(|id| *id != TOMBSTONE_FIELD_ID)
            .collect();
        if let Some(field) = base
            .schema()
            .fields_pre_order()
            .find(|field| !field.nullable && !kept.contains(&field.id))
        {
            return Err(unsupported(format!(
                "it does not hold the non-nullable field {:?}",
                field.name
            )));
        }
        for id in pk_ids {
            if !kept.contains(id) {
                return Err(unsupported(format!(
                    "it does not hold primary-key field {id}"
                )));
            }
        }

        let mut live = RoaringBitmap::new();
        live.insert_range(0..physical_rows as u32);
        let deletions = dataset
            .get_fragment(fragment.id as usize)
            .ok_or_else(|| Error::internal("SSTable fragment not found"))?
            .get_deletion_vector()
            .await?;
        if let Some(deletions) = deletions {
            live -= RoaringBitmap::from(deletions.as_ref());
        }
        Ok(LoadedSsTable {
            sstable,
            fragment: fragment.clone(),
            data_file,
            physical_rows,
            live,
            hidden: RoaringBitmap::new(),
            key_bytes: 0,
            dataset,
        })
    }
}

/// A shard's pending batch, opened at a plan's read version.
struct ShardBatch {
    shard_id: Uuid,
    watermark: Option<u64>,
    loaded: Vec<LoadedSsTable>,
    remaining_sstables: usize,
}

/// What a shard has to compact at a version.
enum ShardPick {
    /// Every requested generation is compacted; the shard's watermark.
    Compacted(u64),
    /// The oldest batch, chosen from the sizes the MemWAL records.
    Batch(ShardBatch),
    /// The pending generations, consecutive after the watermark, when the
    /// batch is not chosen from recorded sizes.
    Unrecorded(Option<u64>, Vec<SsTable>),
}

fn primary_key_ids(dataset: &Dataset) -> Vec<i32> {
    dataset
        .schema()
        .unenforced_primary_key()
        .iter()
        .map(|field| field.id)
        .collect()
}

/// Plan one round over several shards of a table: each shard's oldest batch,
/// chosen as [`CompactSsTablesByReference::plan`] chooses it, at one read
/// version, joined with the base in one split of join tasks, and committed by
/// [`commit_compaction_by_reference`] in one `Update` and one adoption of
/// index segments. Each task joins its fragments with the keys of every
/// shard, so the base is scanned once per round rather than once per shard.
///
/// Every row of a primary key must map to one shard, as the MemWAL requires;
/// the tasks refuse a key that two shards' batches hold. The passes must
/// compact one table's MemWAL with [`ByReferenceCommitWork::Tasks`], and the
/// first pass's settings -- split, join strategy, index adoption, retry
/// budget -- apply to the round. Shards whose requested generations are all
/// compacted are left out; `None` when that is every shard.
pub async fn plan_compaction_round(
    passes: Vec<CompactSsTablesByReference>,
) -> Result<Option<ByReferenceCompactionPlan>> {
    let started = Instant::now();
    let Some(first) = passes.first() else {
        return Ok(None);
    };
    let mut shard_ids = HashSet::new();
    for pass in &passes {
        if pass.dir_id != first.dir_id || pass.dataset.uri() != first.dataset.uri() {
            return Err(Error::invalid_input(
                "the passes of a compaction round must compact one table's MemWAL",
            ));
        }
        if pass.commit_work != ByReferenceCommitWork::Tasks {
            return Err(Error::invalid_input(
                "a compaction round's join tasks do its per-key work: plan its passes with \
                 ByReferenceCommitWork::Tasks",
            ));
        }
        if !shard_ids.insert(pass.shard_id) {
            return Err(Error::invalid_input(format!(
                "shard {} appears twice in one compaction round",
                pass.shard_id
            )));
        }
    }
    let mut dataset = (*first.dataset).clone();
    dataset.checkout_latest().await?;
    if dataset.manifest().uses_stable_row_ids() {
        return Err(Error::not_supported(
            "compaction by reference does not support tables with stable row ids",
        ));
    }
    let details = first.details(&dataset).await?;
    let location = MemWalLocation::resolve(&dataset, &details).await?;
    let pk_ids = primary_key_ids(&dataset);
    let picks = futures::future::try_join_all(
        passes
            .iter()
            .map(|pass| pass.round_batch(&dataset, &details, &location, &pk_ids)),
    )
    .await?;
    let batches: Vec<ShardBatch> = picks.into_iter().flatten().collect();
    if batches.is_empty() {
        return Ok(None);
    }
    let timings = CompactByReferenceTimings {
        read_keys_ms: elapsed_ms(started),
        ..Default::default()
    };
    Ok(Some(
        first.tasks_plan(&dataset, pk_ids, batches, timings, started),
    ))
}

/// Plan, run and commit one compaction round in this process; see
/// [`plan_compaction_round`]. `None` when nothing is left to compact.
pub async fn execute_compaction_round(
    passes: Vec<CompactSsTablesByReference>,
) -> Result<Option<CompactByReferenceOutcome>> {
    let Some(first) = passes.first() else {
        return Ok(None);
    };
    let (dataset, concurrency) = (first.dataset.clone(), first.split_concurrency);
    let Some(plan) = plan_compaction_round(passes).await? else {
        return Ok(None);
    };
    let step = Instant::now();
    let (registered, results) = futures::join!(
        plan.register_bases(&dataset),
        plan.execute_tasks(&dataset, &plan.tasks, concurrency),
    );
    registered?;
    let results = results?;
    commit_plan(dataset, plan, results, None, elapsed_ms(step))
        .await
        .map(Some)
}

fn compacted_generation(details: &MemWalIndexDetails, shard_id: &Uuid) -> Option<u64> {
    details
        .compacted_sstables
        .iter()
        .find(|sstable| sstable.shard_id == *shard_id)
        .map(|sstable| sstable.generation)
}

fn check_consecutive(sstables: &[SsTable], watermark: Option<u64>) -> Result<()> {
    let mut expected = watermark.map(|w| w + 1);
    for sstable in sstables {
        if let Some(expected) = expected
            && sstable.generation != expected
        {
            return Err(Error::invalid_input(format!(
                "SSTables must be compacted in generation order: expected generation \
                 {expected}, got {}",
                sstable.generation
            )));
        }
        expected = Some(sstable.generation + 1);
    }
    Ok(())
}

/// Id of the base path named `name`. It must bind the SSTable at `root` as a
/// dataset root, or, unless the SSTable stores Managed blobs, which only a
/// root binding resolves, its `data/` directory. A base of that name bound
/// elsewhere is an error rather than a place to adopt into.
/// Register a base path for every `wanted` base, unless an earlier attempt or
/// a concurrent compactor already did: an SSTable's `data/` directory, or its
/// root as a dataset root -- when it stores Managed blobs, so their
/// descriptors resolve under its own `_blobs/`, and when the table references
/// its index segments. Returns the base id of each entry,
/// `None` for an SSTable with no row to adopt.
async fn ensure_bases(
    dataset: &mut Dataset,
    wanted: &[Option<WantedBase>],
    retry_timeout: Duration,
) -> Result<Vec<Option<u32>>> {
    let missing = |dataset: &Dataset| -> Result<Vec<BasePath>> {
        let mut missing = Vec::new();
        for base in wanted.iter().flatten() {
            if find_base(dataset, &base.name, &base.root, base.requires_root)?.is_none() {
                let binds_root = base.requires_root || base.prefers_root;
                let bound = if binds_root {
                    base.root.clone()
                } else {
                    format!("{}/{DATA_DIR}", base.root)
                };
                // Removed by the commit that drops its last reference, once a
                // later pass, rewrite or delete supersedes the generation's
                // rows. A rewrite that keeps Managed descriptors naming it
                // lists it in `managed_base_ids`.
                missing.push(
                    BasePath::new(0, bound, Some(base.name.clone()), binds_root)
                        .removed_when_unreferenced(),
                );
            }
        }
        Ok(missing)
    };
    let new_bases = missing(dataset)?;
    if !new_bases.is_empty() {
        let transaction = Transaction::new(
            dataset.manifest().version,
            Operation::UpdateBases { new_bases },
            None,
        );
        // Other shards' passes and index catch-up commit to the same table,
        // so registering the bases waits out contention like the pass.
        match CommitBuilder::new(Arc::new(dataset.clone()))
            .with_retry_timeout(retry_timeout)
            .with_skip_auto_cleanup(true)
            .execute(transaction)
            .await
        {
            Ok(committed) => *dataset = committed,
            Err(error) => {
                dataset.checkout_latest().await?;
                if !missing(dataset)?.is_empty() {
                    return Err(error);
                }
            }
        }
    }
    wanted
        .iter()
        .map(|wanted| match wanted {
            Some(base) => find_base(dataset, &base.name, &base.root, base.requires_root)?
                .map(Some)
                .ok_or_else(|| {
                    Error::internal(format!("base path {:?} was not registered", base.name))
                }),
            None => Ok(None),
        })
        .collect()
}

fn find_base(
    dataset: &Dataset,
    name: &str,
    root: &str,
    requires_root: bool,
) -> Result<Option<u32>> {
    let Some(base) = dataset
        .manifest()
        .base_paths
        .values()
        .find(|base| base.name.as_deref() == Some(name))
    else {
        return Ok(None);
    };
    let bound = base.path.trim_end_matches('/');
    let binds = |path: &str| bound == path || bound.ends_with(path.trim_start_matches('/'));
    let data_dir = format!("{root}/{DATA_DIR}");
    if (base.is_dataset_root && binds(root))
        || (!requires_root && !base.is_dataset_root && binds(&data_dir))
    {
        return Ok(Some(base.id));
    }
    Err(Error::invalid_input(format!(
        "base path {name:?} is bound to {bound:?}, not to the SSTable root {root:?}"
    )))
}

fn is_conflict(error: &Error) -> bool {
    matches!(
        error,
        Error::CommitConflict { .. }
            | Error::RetryableCommitConflict { .. }
            | Error::IncompatibleTransaction { .. }
            | Error::TooMuchWriteContention { .. }
    )
}

/// The SSTable's data file as a base data file: a column the base does not
/// define with the same type -- `_tombstone`, or a field dropped since -- is
/// hidden with [`TOMBSTONE_FIELD_ID`].
fn adopted_data_file(base: &Dataset, sstable: &Dataset, file: &DataFile) -> DataFile {
    let fields = file
        .fields
        .iter()
        .map(|id| {
            let Some(field) = sstable.schema().field_by_id(*id) else {
                return TOMBSTONE_FIELD_ID;
            };
            match base.schema().field_by_id(*id) {
                Some(base_field)
                    if field.name != TOMBSTONE
                        && !lance_core::is_system_column(&field.name)
                        && base_field.data_type() == field.data_type() =>
                {
                    *id
                }
                _ => TOMBSTONE_FIELD_ID,
            }
        })
        .collect::<Vec<_>>();
    DataFile {
        fields: Arc::from(fields),
        ..file.clone()
    }
}

/// Physical offsets of the rows of `batch`, from its `_rowaddr` column.
fn row_offsets(batch: &RecordBatch) -> Result<Vec<u32>> {
    let column = batch
        .column_by_name(ROW_ADDR)
        .ok_or_else(|| Error::internal("scan did not return row addresses"))?;
    Ok(column
        .as_primitive::<UInt64Type>()
        .values()
        .iter()
        .map(|addr| RowAddress::from(*addr).row_offset())
        .collect())
}

fn unix_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_micros() as u64)
        .unwrap_or_default()
}

fn elapsed_ms(since: Instant) -> u64 {
    since.elapsed().as_millis() as u64
}

/// Name the commit a pass gave up on in a contention error, keeping its kind.
fn in_step(step: &str, error: Error) -> Error {
    match error {
        Error::TooMuchWriteContention { message, .. } => {
            Error::too_much_write_contention(format!("{step}: {message}"))
        }
        error => error,
    }
}

/// Commit a planned batch with the results of every one of its join tasks:
/// one `Update` that adopts the batch's SSTables, deletes the base rows the
/// tasks found, carries the batch's keys as an exact key set and advances the
/// watermark of each of the plan's shards. Then, best effort, adopt the
/// SSTables' index segments in one commit.
///
/// When the commit conflicts, only the base fragments added or rewritten
/// since the plan's read version are joined again, in this process, and the
/// tasks' deletion vectors are kept for the fragments that did not change. A
/// shard of a round whose watermark moved or one of whose bases was removed
/// leaves the round, and the rest commits. It returns
/// [`Error::RetryableCommitConflict`], for the caller to plan the batch
/// again, when that leaves no shard, a concurrent writer may have inserted a
/// key of the batch, or a transaction since the plan is missing. An error
/// reading the plan's version or those transactions is returned as it is.
pub async fn commit_compaction_by_reference(
    dataset: Arc<Dataset>,
    plan: ByReferenceCompactionPlan,
    results: Vec<ByReferenceTaskResult>,
) -> Result<CompactByReferenceOutcome> {
    commit_plan(dataset, plan, results, None, 0).await
}

async fn commit_plan(
    dataset: Arc<Dataset>,
    mut plan: ByReferenceCompactionPlan,
    results: Vec<ByReferenceTaskResult>,
    keys: Option<Arc<BatchKeys>>,
    join_ms: u64,
) -> Result<CompactByReferenceOutcome> {
    let started = Instant::now();
    let retry_timeout = Duration::from_millis(plan.retry_timeout_ms);
    let mut replaced = RoaringTreemap::new();
    let mut scanned_base_rows = 0u64;
    let mut seen = vec![false; plan.tasks.len()];
    let mut join_tasks = Vec::new();
    let mut task_work = Vec::new();
    for result in results {
        if result.plan_id != plan.plan_id
            || result.read_version != plan.read_version
            || result.task_index >= seen.len()
            || seen[result.task_index]
        {
            return Err(Error::invalid_input(format!(
                "join task result {} does not belong to this plan, or repeats a task",
                result.task_index
            )));
        }
        seen[result.task_index] = true;
        replaced |= &result.deleted_rows;
        scanned_base_rows += result.scanned_rows;
        join_tasks.push(result.stats.clone());
        if plan.commit_work == ByReferenceCommitWork::Tasks {
            task_work.push((
                result.task_index,
                result.work.ok_or_else(|| {
                    Error::invalid_input(format!(
                        "join task result {} carries no task work, which its plan expects",
                        result.task_index
                    ))
                })?,
            ));
        }
    }
    if let Some(missing) = seen.iter().position(|seen| !seen) {
        return Err(Error::invalid_input(format!(
            "the result of join task {missing} is missing"
        )));
    }
    let mut prepared = match plan.commit_work {
        ByReferenceCommitWork::Tasks => Some(PreparedTaskWork::collect(&mut plan, task_work)?),
        ByReferenceCommitWork::Committer => None,
    };

    let mut timings = plan.timings.clone();
    timings.lookup_ms += join_ms;
    timings.join_tasks = join_tasks;
    let mut dataset = if dataset.manifest().version == plan.read_version {
        (*dataset).clone()
    } else {
        dataset.checkout_version(plan.read_version).await?
    };
    // The version the tasks' deletion vectors describe.
    let read = dataset.clone();
    // The tasks' plan registers no base: look each up at the latest version,
    // registering any its caller left unregistered. The adoption still
    // commits at the tasks' read version, so concurrent deletions rebase.
    let mut bases_registered_in_commit = false;
    if let Some(prepared) = &prepared {
        let step = Instant::now();
        let mut latest = dataset.clone();
        latest.checkout_latest().await?;
        let wanted = prepared.wanted_bases(&plan);
        for base in wanted.iter().flatten() {
            if find_base(&latest, &base.name, &base.root, base.requires_root)?.is_none() {
                bases_registered_in_commit = true;
            }
        }
        let base_ids = ensure_bases(
            &mut latest,
            &wanted,
            retry_timeout.saturating_sub(started.elapsed()),
        )
        .await
        .map_err(|error| in_step("registering base paths", error))?;
        for (sstable, base_id) in plan.sstables.iter_mut().zip(base_ids) {
            sstable.base_id = base_id;
        }
        timings.register_bases_ms += elapsed_ms(step);
    }
    let mut keys = match keys {
        Some(keys) => Some(keys),
        None if prepared.is_none() && !plan.key_field_ids.is_empty() => Some(Arc::new(
            read_batch_keys(&dataset, &plan.sstable_uris(), &plan.key_field_ids, true).await?,
        )),
        None => None,
    };
    let mut filter = match &prepared {
        Some(prepared) => prepared.filter.clone(),
        None => keys.as_ref().map(|keys| keys.filter(&plan.key_field_ids)),
    };

    let mut attempts = 0u32;
    // Fragments whose deletion vectors from the tasks still hold: every one
    // until a conflict.
    let mut kept: Option<HashSet<u64>> = None;
    // Fragments joined again on any retry: the tasks' vectors no longer hold
    // for them, even if a later conflict leaves them unchanged.
    let mut discarded: HashSet<u64> = HashSet::new();
    let mut dv_rewritten_fragments = 0usize;
    let mut rejoined_fragments = 0usize;
    let mut dropped_shards = Vec::new();
    loop {
        attempts += 1;
        let step = Instant::now();
        let (new_fragments, adopted_rows) = match &prepared {
            Some(prepared) => prepared.adopted_fragments(&plan),
            None => adopted_fragments(&dataset, &plan.sstables).await?,
        };
        let AppliedDeletions {
            updated_fragments,
            removed_fragment_ids,
        } = match &prepared {
            Some(prepared) => {
                let (applied, written) = prepared
                    .deletions(&dataset, &replaced, kept.as_ref())
                    .await?;
                dv_rewritten_fragments = written;
                applied
            }
            None => apply_deletions(dataset.table_view(), &replaced).await?,
        };
        let compacted_sstables = plan.compacted_sstables();
        let operation = Operation::Update {
            removed_fragment_ids,
            updated_fragments,
            new_fragments: new_fragments.iter().map(|(_, f)| f.clone()).collect(),
            fields_modified: vec![],
            compacted_sstables: compacted_sstables.clone(),
            mem_wal_dir_id: Some(plan.dir_id.clone()),
            fields_for_preserving_frag_bitmap: dataset
                .schema()
                .fields_pre_order()
                .map(|field| field.id as u32)
                .collect(),
            update_mode: Some(UpdateMode::RewriteRows),
            inserted_rows_filter: filter.clone(),
            updated_fragment_offsets: None,
        };
        let transaction = Transaction::new(dataset.manifest().version, operation, None);
        let remaining = retry_timeout.saturating_sub(started.elapsed());
        let committed = CommitBuilder::new(Arc::new(dataset.clone()))
            .with_affected_rows(RowAddrTreeMap::from(replaced.clone()))
            .with_retry_timeout(remaining)
            .with_skip_auto_cleanup(true)
            .execute(transaction)
            .await;
        timings.commit_ms += elapsed_ms(step);
        let error = match committed {
            Ok(committed) => {
                let removed_bases = dataset
                    .manifest()
                    .base_paths
                    .values()
                    .filter(|base| {
                        base.remove_when_unreferenced
                            && !committed.manifest().base_paths.contains_key(&base.id)
                    })
                    .count();
                let mut stats = CompactByReferenceStats {
                    version: committed.manifest().version,
                    index_version: None,
                    compacted_generation: plan.compacted_generation(),
                    batch_sstables: plan.sstables.len(),
                    remaining_sstables: plan.remaining_sstables(),
                    batch_keys: plan.batch_keys,
                    adopted_fragments: new_fragments.len(),
                    adopted_rows,
                    deleted_base_rows: replaced.len(),
                    deleted_sstable_rows: plan.sstables.iter().map(|s| s.hidden_rows).sum(),
                    join_tasks: plan.tasks.len(),
                    scanned_base_rows,
                    adopted_index_segments: 0,
                    referenced_index_segments: 0,
                    aliased_index_segments: 0,
                    written_index_segments: 0,
                    index_adoption: IndexAdoptionOutcomes::default(),
                    removed_bases,
                    attempts,
                    commit_work: plan.commit_work,
                    committer_fallback: dv_rewritten_fragments > 0,
                    bases_registered_in_commit,
                    compacted_sstables,
                    dropped_shards,
                    rejoined_fragments,
                    dv_rewritten_fragments,
                    timings: timings.clone(),
                };
                info!(
                    "compacted {} shard(s) by reference at version {} ({:?}; {} rows adopted, \
                     {} base rows replaced, {} SSTables left)",
                    stats.compacted_sstables.len(),
                    stats.version,
                    stats.compacted_sstables,
                    stats.adopted_rows,
                    stats.deleted_base_rows,
                    stats.remaining_sstables
                );
                if plan.adopt_indexes {
                    let remaining = retry_timeout.saturating_sub(started.elapsed());
                    let step = Instant::now();
                    let adopted: Vec<usize> = new_fragments.iter().map(|(i, _)| *i).collect();
                    let outcomes = &mut stats.index_adoption;
                    let adoption = match &prepared {
                        Some(prepared) => {
                            adopt_staged_segments(
                                committed,
                                &plan.sstables,
                                &prepared.sstables,
                                &adopted,
                                remaining,
                                outcomes,
                            )
                            .await
                        }
                        None => {
                            adopt_index_segments(
                                committed,
                                &plan.sstables,
                                &adopted,
                                remaining,
                                outcomes,
                            )
                            .await
                        }
                    };
                    match adoption {
                        Ok(Some(adopted)) => {
                            stats.adopted_index_segments = adopted.count;
                            stats.referenced_index_segments = adopted.referenced;
                            stats.aliased_index_segments = adopted.aliased;
                            stats.written_index_segments = adopted.written;
                            stats.index_version = Some(adopted.version);
                        }
                        Ok(None) => {}
                        Err(error) => {
                            outcomes.failed = outcomes.failed.max(1);
                            warn!(
                                "adopting SSTable index segments failed; indexes will catch \
                                 up by append: {}",
                                in_step("adopting index segments", error)
                            )
                        }
                    }
                    stats.timings.adopt_indexes_ms = elapsed_ms(step);
                }
                return Ok(CompactByReferenceOutcome::Committed(Box::new(stats)));
            }
            Err(error) if is_conflict(&error) && started.elapsed() < retry_timeout => error,
            Err(error) => return Err(in_step("committing the update", error)),
        };

        let mut latest = dataset.clone();
        latest.checkout_latest().await?;
        let details = mem_wal_details(&latest, &plan.dir_id).await?;
        // Each shard is covered by another compactor, changed concurrently --
        // a moved watermark (a concurrent compaction, or a restore) or a lost
        // base path -- or still the plan's.
        let mut covered = Vec::new();
        let mut changed_shards = Vec::new();
        for (index, (shard, target)) in plan.shards.iter().zip(&compacted_sstables).enumerate() {
            let watermark = compacted_generation(&details, &shard.shard_id);
            let bases_lost = plan
                .sstables
                .iter()
                .filter(|sstable| sstable.shard == index)
                .filter_map(|sstable| sstable.base_id)
                .any(|id| !latest.manifest().base_paths.contains_key(&id));
            if watermark.is_some_and(|w| w >= target.generation) {
                covered.push((index, watermark.unwrap_or(0)));
            } else if watermark != shard.start_watermark || bases_lost {
                changed_shards.push((index, watermark, bases_lost));
            }
        }
        if covered.len() + changed_shards.len() == plan.shards.len() {
            if let Some((index, watermark, bases_lost)) = changed_shards.first() {
                // Nothing of the plan is left to commit: plan from scratch.
                return Err(Error::retryable_commit_conflict_source(
                    latest.manifest().version,
                    format!(
                        "shard {} changed concurrently (compacted generation {:?}, was {:?}; \
                         base paths lost: {bases_lost})",
                        plan.shards[*index].shard_id,
                        watermark,
                        plan.shards[*index].start_watermark
                    )
                    .into(),
                ));
            }
            return Ok(CompactByReferenceOutcome::Skipped {
                compacted_generation: covered.iter().map(|(_, w)| *w).max().unwrap_or(0),
            });
        }
        // Fragments to join again before retrying, and whose deletion vectors
        // are then written here.
        let mut rejoin: HashSet<u64> = HashSet::new();
        let leaving: HashSet<usize> = covered
            .iter()
            .map(|(index, _)| *index)
            .chain(changed_shards.iter().map(|(index, _, _)| *index))
            .collect();
        if !leaving.is_empty() {
            // The round commits without these shards; their batches stay for
            // a later pass. Rows their keys replaced are found again by
            // joining every fragment with a replaced row with the remaining
            // shards' keys.
            dropped_shards.extend(leaving.iter().map(|index| plan.shards[*index].shard_id));
            info!(
                "compaction round drops shard(s) {:?} at version {}",
                leaving
                    .iter()
                    .map(|index| plan.shards[*index].shard_id)
                    .collect::<Vec<_>>(),
                latest.manifest().version
            );
            plan.drop_shards(&leaving, prepared.as_mut());
            rejoin.extend(replaced.bitmaps().map(|(fragment, _)| u64::from(fragment)));
            replaced.clear();
            if !plan.key_field_ids.is_empty() {
                let step = Instant::now();
                let remaining =
                    read_batch_keys(&latest, &plan.sstable_uris(), &plan.key_field_ids, true)
                        .await?;
                timings.lookup_ms += elapsed_ms(step);
                plan.batch_keys = remaining.keys.len() as u64;
                filter = Some(remaining.filter(&plan.key_field_ids));
                keys = Some(Arc::new(remaining));
            }
        }
        if let Some(filter) = &filter {
            check_concurrent_inserts(&dataset, &latest, filter).await?;
        }
        // Row offsets of a fragment whose files are unchanged stay valid, so
        // only added and rewritten fragments are joined again.
        let (dropped, changed) = changed_fragments(&dataset, &latest);
        for id in dropped {
            let start = u64::from(RowAddress::new_from_parts(id as u32, 0));
            replaced.remove_range(start..start + (1 << 32));
            rejoin.remove(&id);
        }
        rejoin.extend(changed);
        discarded.extend(rejoin.iter().copied());
        // The tasks' keys stay with them: read the batch's keys once to join
        // the fragments here.
        if keys.is_none() && !rejoin.is_empty() && !plan.key_field_ids.is_empty() {
            let step = Instant::now();
            keys = Some(Arc::new(
                read_batch_keys(&latest, &plan.sstable_uris(), &plan.key_field_ids, false).await?,
            ));
            timings.lookup_ms += elapsed_ms(step);
        }
        if let Some(keys) = &keys
            && !rejoin.is_empty()
        {
            let step = Instant::now();
            let delta = latest
                .manifest()
                .fragments
                .iter()
                .filter(|fragment| rejoin.contains(&fragment.id))
                .cloned()
                .collect::<Vec<_>>();
            rejoined_fragments += delta.len();
            let tasks = split_fragments(&delta, plan.split_rows)
                .into_iter()
                .enumerate()
                .map(|(task_index, fragment_ids)| ByReferenceCompactionTask {
                    plan_id: plan.plan_id,
                    task_index,
                    read_version: latest.manifest().version,
                    fragment_ids,
                    key_field_ids: plan.key_field_ids.clone(),
                    sstable_uris: Vec::new(),
                    sstable_groups: Vec::new(),
                    join_strategy: plan.join_strategy,
                    commit_work: ByReferenceCommitWork::Committer,
                    owned_sstables: Vec::new(),
                    task_count: 0,
                    adopt_indexes: false,
                })
                .collect();
            let joined = join_in_process(
                Arc::new(latest.clone()),
                tasks,
                keys.clone(),
                plan.split_concurrency,
            )
            .await?;
            for result in joined {
                replaced |= &result.deleted_rows;
                scanned_base_rows += result.scanned_rows;
            }
            timings.lookup_ms += elapsed_ms(step);
        }
        // The tasks' vector of a fragment holds while the fragment is as the
        // tasks read it and is not joined again; a concurrent delete changes
        // its deletion file, so the vector is written again with both.
        if let Some(prepared) = &prepared {
            let before: HashMap<u64, &Fragment> = read
                .manifest()
                .fragments
                .iter()
                .map(|fragment| (fragment.id, fragment))
                .collect();
            let now: HashMap<u64, &Fragment> = latest
                .manifest()
                .fragments
                .iter()
                .map(|fragment| (fragment.id, fragment))
                .collect();
            kept = Some(
                prepared
                    .written_fragments()
                    .filter(|id| !discarded.contains(id))
                    .filter(|id| match (before.get(id), now.get(id)) {
                        (Some(old), Some(new)) => {
                            old.files == new.files
                                && old.overlays == new.overlays
                                && old.deletion_file == new.deletion_file
                        }
                        _ => false,
                    })
                    .collect(),
            );
        }
        info!(
            "compaction by reference of {} shard(s) conflicted ({error}); retrying at version {}",
            plan.shards.len(),
            latest.manifest().version
        );
        dataset = latest;
    }
}

/// What the tasks of a [`ByReferenceCommitWork::Tasks`] plan prepared for its
/// commit.
struct PreparedTaskWork {
    /// The base deletion vectors the tasks wrote at the plan's read version.
    /// A retried commit keeps those of fragments that have not changed since.
    base_deletions: AppliedDeletions,
    /// Per SSTable of the plan.
    sstables: Vec<OwnedResult>,
    filter: Option<KeyExistenceFilter>,
}

impl PreparedTaskWork {
    /// Merge the work of every task, checking that the tasks resolved the
    /// batch alike, wrote disjoint fragments and covered every SSTable once.
    /// Records the resolution in `plan`.
    fn collect(plan: &mut ByReferenceCompactionPlan, work: Vec<(usize, TaskWork)>) -> Result<Self> {
        let mut sstables: Vec<Option<OwnedResult>> = vec![None; plan.sstables.len()];
        let mut applied = AppliedDeletions::default();
        let mut fragments = HashSet::new();
        let mut hashes = HashSet::with_capacity(work.iter().map(|(_, w)| w.key_hashes.len()).sum());
        let mut resolution = None;
        for (task_index, work) in work {
            if *resolution.get_or_insert((work.resolution, work.batch_keys))
                != (work.resolution, work.batch_keys)
            {
                return Err(Error::invalid_input(format!(
                    "join task {task_index} resolved the batch differently from another task"
                )));
            }
            for id in work
                .updated_fragments
                .iter()
                .map(|fragment| fragment.id)
                .chain(work.removed_fragment_ids.iter().copied())
            {
                if !fragments.insert(id) {
                    return Err(Error::invalid_input(format!(
                        "join task {task_index} wrote fragment {id}, which another task wrote"
                    )));
                }
            }
            applied.updated_fragments.extend(work.updated_fragments);
            applied
                .removed_fragment_ids
                .extend(work.removed_fragment_ids);
            hashes.extend(work.key_hashes);
            for owned in work.sstables {
                match sstables.get_mut(owned.index) {
                    Some(slot @ None) => *slot = Some(owned),
                    _ => {
                        return Err(Error::invalid_input(format!(
                            "join task {task_index} returned SSTable {}, which the plan does not \
                             have or another task returned",
                            owned.index
                        )));
                    }
                }
            }
        }
        let sstables = sstables
            .into_iter()
            .enumerate()
            .map(|(index, owned)| {
                owned.ok_or_else(|| {
                    Error::invalid_input(format!("no join task returned SSTable {index}"))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        applied
            .updated_fragments
            .sort_by_key(|fragment| fragment.id);
        applied.removed_fragment_ids.sort_unstable();
        for (planned, owned) in plan.sstables.iter_mut().zip(&sstables) {
            planned.hidden_rows = owned.hidden_rows;
            planned.base_id = None;
        }
        plan.batch_keys = resolution.map_or(0, |(_, keys)| keys);
        let filter = (!plan.key_field_ids.is_empty()).then(|| KeyExistenceFilter {
            field_ids: plan.key_field_ids.clone(),
            filter: FilterType::Xxh64Set(hashes),
        });
        Ok(Self {
            base_deletions: applied,
            sstables,
            filter,
        })
    }

    /// The base deletion vectors to commit at `dataset`: the tasks' for the
    /// fragments in `kept` (every fragment when `None`), and for the rest of
    /// `replaced`, vectors written here. Returns them with the count written
    /// here.
    async fn deletions(
        &self,
        dataset: &Dataset,
        replaced: &RoaringTreemap,
        kept: Option<&HashSet<u64>>,
    ) -> Result<(AppliedDeletions, usize)> {
        let tasks = &self.base_deletions;
        let Some(kept) = kept else {
            return Ok((
                AppliedDeletions {
                    updated_fragments: tasks.updated_fragments.clone(),
                    removed_fragment_ids: tasks.removed_fragment_ids.clone(),
                },
                0,
            ));
        };
        let rest = RoaringTreemap::from_bitmaps(
            replaced
                .bitmaps()
                .filter(|(fragment, _)| !kept.contains(&u64::from(*fragment)))
                .map(|(fragment, rows)| (fragment, rows.clone())),
        );
        let written = if rest.is_empty() {
            AppliedDeletions::default()
        } else {
            apply_deletions(dataset.table_view(), &rest).await?
        };
        let count = written.updated_fragments.len() + written.removed_fragment_ids.len();
        let mut applied = AppliedDeletions {
            updated_fragments: tasks
                .updated_fragments
                .iter()
                .filter(|fragment| kept.contains(&fragment.id))
                .cloned()
                .chain(written.updated_fragments)
                .collect(),
            removed_fragment_ids: tasks
                .removed_fragment_ids
                .iter()
                .copied()
                .filter(|id| kept.contains(id))
                .chain(written.removed_fragment_ids)
                .collect(),
        };
        applied
            .updated_fragments
            .sort_by_key(|fragment| fragment.id);
        applied.removed_fragment_ids.sort_unstable();
        Ok((applied, count))
    }

    /// The base fragments whose deletion vectors the tasks wrote.
    fn written_fragments(&self) -> impl Iterator<Item = u64> + '_ {
        self.base_deletions
            .updated_fragments
            .iter()
            .map(|fragment| fragment.id)
            .chain(self.base_deletions.removed_fragment_ids.iter().copied())
    }

    /// The base each SSTable with a row to adopt needs.
    fn wanted_bases(&self, plan: &ByReferenceCompactionPlan) -> Vec<Option<WantedBase>> {
        plan.sstables
            .iter()
            .zip(&self.sstables)
            .map(|(sstable, owned)| {
                (owned.visible_rows > 0).then(|| WantedBase {
                    name: mem_wal_base_name(
                        &plan.dir_id,
                        &plan.shards[sstable.shard].shard_id,
                        &sstable.sstable.path,
                    ),
                    root: sstable.uri.trim_end_matches('/').to_string(),
                    requires_root: sstable.requires_root(),
                    prefers_root: sstable.prefers_root(plan.references_segments()),
                })
            })
            .collect()
    }

    /// The fragments the plan adds, with the deletion vectors the tasks wrote,
    /// each with the index of its SSTable, and the live rows they contribute.
    fn adopted_fragments(&self, plan: &ByReferenceCompactionPlan) -> (Vec<(usize, Fragment)>, u64) {
        let mut fragments = Vec::new();
        let mut rows = 0u64;
        for (index, (sstable, owned)) in plan.sstables.iter().zip(&self.sstables).enumerate() {
            let Some(base_id) = sstable.base_id else {
                continue;
            };
            rows += owned.visible_rows;
            fragments.push((
                index,
                adopted_fragment(sstable, base_id, owned.deletion_file.clone()),
            ));
        }
        (fragments, rows)
    }
}

/// Run join `tasks` on `dataset`, `concurrency` at a time, each on its own
/// tokio task, sharing one read of the batch's keys.
async fn join_in_process(
    dataset: Arc<Dataset>,
    tasks: Vec<ByReferenceCompactionTask>,
    keys: Arc<BatchKeys>,
    concurrency: usize,
) -> Result<Vec<ByReferenceTaskResult>> {
    futures::stream::iter(tasks)
        .map(|task| {
            let dataset = dataset.clone();
            let keys = keys.clone();
            tokio::spawn(async move { task.join(&dataset, &keys).await })
        })
        .buffer_unordered(concurrency.max(1))
        .map(|joined| {
            joined.map_err(|error| Error::internal(format!("join task failed: {error}")))?
        })
        .try_collect()
        .await
}

/// Split `fragments` into contiguous ranges of about `split_rows` rows each,
/// balanced so the ranges hold similar row counts.
fn split_fragments(fragments: &[Fragment], split_rows: u64) -> Vec<Vec<u64>> {
    let rows = |fragment: &Fragment| fragment.physical_rows.unwrap_or(0) as u64;
    let total: u64 = fragments.iter().map(rows).sum();
    let count = total.div_ceil(split_rows.max(1)).max(1);
    let target = total.div_ceil(count).max(1);
    let mut splits = Vec::new();
    let mut current = Vec::new();
    let mut current_rows = 0u64;
    for fragment in fragments {
        current.push(fragment.id);
        current_rows += rows(fragment);
        if current_rows >= target {
            splits.push(std::mem::take(&mut current));
            current_rows = 0;
        }
    }
    if !current.is_empty() {
        splits.push(current);
    }
    splits
}

/// Cost of looking one key up in one index segment, in units of one key byte
/// scanned. Calibrated on sustained ingest of three corpora with 8 to 49 byte
/// string keys and warm index caches: a lookup costs 0.15-0.21 us per key and
/// segment, a scan about 6 ns per row-format key byte plus 0.1 us per row.
const INDEX_PROBE_KEY_COST: u64 = 33;
/// Cost of scanning one row of the key column beyond its key bytes, in the
/// same units.
const SCAN_ROW_COST: u64 = 16;

/// Whether looking the batch's keys up in `segments` index segments costs
/// less than scanning the `covered_rows` rows they cover. The lookup grows
/// with keys and segments, the scan with rows and key width.
fn index_probe_pays(keys: &BatchKeys, segments: u64, covered_rows: u64) -> bool {
    let count = keys.keys.len() as u64;
    let key_bytes = keys.keys.keys().map(|key| key.len() as u64).sum::<u64>() / count.max(1);
    count
        .saturating_mul(segments)
        .saturating_mul(INDEX_PROBE_KEY_COST)
        < covered_rows.saturating_mul(SCAN_ROW_COST + key_bytes)
}

/// [`join_fragments`], answered by the scalar index on the key column for the
/// fragments its segments cover, and by a scan for the rest: fragments no
/// segment covers, fragments with an overlay that makes the index stale, and
/// every fragment when the column has no index that can look keys up or,
/// unless `forced`, the lookup would cost more than scanning the rows it
/// covers.
async fn join_through_index(
    dataset: &Arc<Dataset>,
    key_field_id: i32,
    fragments: Vec<Fragment>,
    keys: &BatchKeys,
    forced: bool,
    stats: &mut ByReferenceTaskStats,
) -> Result<(RoaringTreemap, u64)> {
    let pk_ids = [key_field_id];
    let column = dataset.schema().field_path(key_field_id)?;
    let Some(metadata) = dataset
        .load_scalar_index(
            IndexCriteria::default()
                .for_column(&column)
                .supports_exact_equality(),
        )
        .await?
        .filter(|metadata| {
            metadata
                .index_details
                .as_ref()
                .is_none_or(|details| !IndexDetails(details.clone()).is_vector())
        })
    else {
        return join_fragments(dataset, &pk_ids, fragments, keys, stats).await;
    };
    let split: RoaringBitmap = fragments
        .iter()
        .map(|fragment| fragment.id as u32)
        .collect();
    let segments: Vec<IndexMetadata> = load_named_scalar_segments(dataset, &column, &metadata.name)
        .await?
        .into_iter()
        .filter(|segment| {
            segment
                .fragment_bitmap
                .as_ref()
                .is_some_and(|coverage| coverage.intersection_len(&split) > 0)
        })
        .collect();
    let mut covered = RoaringBitmap::new();
    let mut stale = RoaringBitmap::new();
    let overlaid = overlaid_fragments(dataset.fragments());
    for segment in &segments {
        if let Some(coverage) = &segment.fragment_bitmap {
            covered |= coverage & &split;
        }
        collect_overlay_stale_frags(segment, &overlaid, &mut stale, dataset.schema())?;
    }
    covered -= &stale;
    let (indexed, scanned): (Vec<Fragment>, Vec<Fragment>) =
        fragments.into_iter().partition(|fragment| {
            covered.contains(fragment.id as u32) && fragment.physical_rows.is_some()
        });
    if indexed.is_empty() {
        return join_fragments(dataset, &pk_ids, scanned, keys, stats).await;
    }
    let covered: RoaringBitmap = indexed.iter().map(|fragment| fragment.id as u32).collect();
    stats.index_covered_rows = indexed
        .iter()
        .map(|fragment| fragment.physical_rows.unwrap_or(0) as u64)
        .sum();
    let searched = segments
        .iter()
        .filter(|segment| {
            segment
                .fragment_bitmap
                .as_ref()
                .is_some_and(|coverage| coverage.intersection_len(&covered) > 0)
        })
        .count();
    if !forced && !index_probe_pays(keys, searched as u64, stats.index_covered_rows) {
        let all = indexed.into_iter().chain(scanned).collect();
        return join_fragments(dataset, &pk_ids, all, keys, stats).await;
    }

    let step = Instant::now();
    let metrics = NoOpMetricsCollector;
    let index = open_scalar_index_segments(
        dataset,
        &column,
        &metadata.name,
        Some(&covered),
        None,
        &metrics,
    )
    .await?;
    let key_column = keys.key_column()?;
    // Without stable row IDs a row ID is the row's address.
    let lookup = if index.results_are_row_addresses() || !dataset.manifest().uses_stable_row_ids() {
        index.lookup(key_column, &metrics)
    } else {
        Err(Error::not_supported("the index reports stable row IDs"))
    };
    let mut matches = match lookup {
        Ok(matches) => matches,
        Err(Error::NotSupported { .. } | Error::InvalidInput { .. }) => {
            let all = indexed.into_iter().chain(scanned).collect();
            return join_fragments(dataset, &pk_ids, all, keys, stats).await;
        }
        Err(error) => return Err(error),
    };
    let mut hits: HashMap<u32, RoaringBitmap> = HashMap::new();
    while let Some(batch) = matches.try_next().await? {
        for &row in batch.column(1).as_primitive::<UInt64Type>().values() {
            let addr = RowAddress::from(row);
            if covered.contains(addr.fragment_id()) {
                stats.index_hits += 1;
                hits.entry(addr.fragment_id())
                    .or_default()
                    .insert(addr.row_offset());
            }
        }
    }
    drop(matches);
    let column = &column;
    let by_id: HashMap<u32, &Fragment> = indexed
        .iter()
        .map(|fragment| (fragment.id as u32, fragment))
        .collect();
    let checked: Vec<(u32, RoaringBitmap)> = futures::stream::iter(hits)
        .map(|(id, offsets)| {
            let fragment = by_id[&id];
            async move {
                let rows = fragment.physical_rows.unwrap_or(0) as u64;
                if offsets
                    .max()
                    .is_some_and(|offset| u64::from(offset) >= rows)
                {
                    return Err(Error::internal(format!(
                        "the index on {column} names a row past the end of fragment {id}, \
                         which has {rows} rows"
                    )));
                }
                let live = match FileFragment::new(dataset.clone(), (*fragment).clone())
                    .get_deletion_vector()
                    .await?
                {
                    Some(deletions) => offsets
                        .iter()
                        .filter(|offset| !deletions.contains(*offset))
                        .collect(),
                    None => offsets,
                };
                Ok((id, live))
            }
        })
        .buffer_unordered(dataset.table_state.object_store.io_parallelism())
        .try_collect()
        .await?;
    let mut replaced = RoaringTreemap::new();
    for (id, offsets) in checked {
        for offset in offsets {
            replaced.insert(u64::from(RowAddress::new_from_parts(id, offset)));
        }
    }
    stats.index_fragments = indexed.len();
    stats.index_segments = searched;
    stats.index_lookup_ms = elapsed_ms(step);

    let (scanned_rows_replaced, scanned_rows) =
        join_fragments(dataset, &pk_ids, scanned, keys, stats).await?;
    replaced |= scanned_rows_replaced;
    Ok((replaced, scanned_rows))
}

/// Base rows of `fragments`, as `dataset` holds them, whose primary key is a
/// key of the batch; and the rows scanned.
async fn join_fragments(
    dataset: &Dataset,
    pk_ids: &[i32],
    fragments: Vec<Fragment>,
    keys: &BatchKeys,
    stats: &mut ByReferenceTaskStats,
) -> Result<(RoaringTreemap, u64)> {
    let mut replaced = RoaringTreemap::new();
    if fragments.is_empty() || keys.keys.is_empty() {
        return Ok((replaced, 0));
    }
    let columns = pk_ids
        .iter()
        .map(|id| dataset.schema().field_path(*id))
        .collect::<Result<Vec<_>>>()?;
    let mut scanner = dataset.scan();
    scanner.with_fragments(fragments);
    scanner.project(&columns)?;
    scanner.with_row_address();
    let step = Instant::now();
    let mut stream = scanner.try_into_stream().await?;
    stats.scan_open_ms = elapsed_ms(step);
    let mut scanned = 0u64;
    loop {
        let step = Instant::now();
        let next = stream.try_next().await?;
        stats.scan_wait_ms += elapsed_ms(step);
        let Some(batch) = next else { break };
        let step = Instant::now();
        stats.batches += 1;
        scanned += batch.num_rows() as u64;
        let key_columns: Vec<ArrayRef> =
            (0..pk_ids.len()).map(|i| batch.column(i).clone()).collect();
        let rows = keys.converter.convert_columns(&key_columns)?;
        let addrs = batch
            .column_by_name(ROW_ADDR)
            .ok_or_else(|| Error::internal("scan did not return row addresses"))?
            .as_primitive::<UInt64Type>();
        for row in 0..batch.num_rows() {
            if keys.keys.contains_key(rows.row(row).as_ref()) {
                replaced.insert(addrs.value(row));
            }
        }
        stats.probe_ms += elapsed_ms(step);
    }
    Ok((replaced, scanned))
}

/// Params the SSTables of `base` open with: those of its MemWAL root.
async fn sstable_store_params(base: &Dataset) -> Result<Option<ObjectStoreParams>> {
    Ok(match base.mem_wal_location().await? {
        Some(location) => location.store_params().cloned(),
        None => base.store_params().map(derived_store_params),
    })
}

/// Open the SSTable dataset at `uri` with the base's session.
async fn open_sstable(
    base: &Dataset,
    params: Option<&ObjectStoreParams>,
    uri: &str,
) -> Result<Arc<Dataset>> {
    let mut builder = DatasetBuilder::from_uri(uri).with_session(base.session());
    if let Some(params) = params {
        builder = builder.with_store_params(params.clone());
    }
    Ok(Arc::new(builder.load().await?))
}

/// Every primary key on a live row of the SSTables at `uris`, tombstoned keys
/// included, with their hashes when `with_hashes`.
async fn read_batch_keys(
    base: &Dataset,
    uris: &[String],
    pk_ids: &[i32],
    with_hashes: bool,
) -> Result<BatchKeys> {
    let mut keys = BatchKeys::new(base, pk_ids)?;
    let params = sstable_store_params(base).await?;
    for uri in uris {
        let step = Instant::now();
        let sstable = open_sstable(base, params.as_ref(), uri).await?;
        let columns = pk_ids
            .iter()
            .map(|id| sstable.schema().field_path(*id))
            .collect::<Result<Vec<_>>>()?;
        let mut scanner = sstable.scan();
        scanner.project(&columns)?;
        let mut stream = scanner.try_into_stream().await?;
        keys.io_ms += elapsed_ms(step);
        loop {
            let step = Instant::now();
            let next = stream.try_next().await?;
            keys.io_ms += elapsed_ms(step);
            let Some(batch) = next else { break };
            let step = Instant::now();
            let key_columns: Vec<ArrayRef> =
                (0..pk_ids.len()).map(|i| batch.column(i).clone()).collect();
            let rows = keys.converter.convert_columns(&key_columns)?;
            let names = key_names(&batch, pk_ids.len());
            for row in 0..batch.num_rows() {
                if keys.keys.insert(rows.row(row).as_ref().into(), 0).is_none() && with_hashes {
                    insert_key_hash(&mut keys.hashes, &batch, row, &names)?;
                }
            }
            keys.build_ms += elapsed_ms(step);
        }
    }
    Ok(keys)
}

fn insert_key_hash(
    hashes: &mut HashSet<u64>,
    batch: &RecordBatch,
    row: usize,
    key_names: &[String],
) -> Result<()> {
    hashes.insert(key_hash(batch, row, key_names)?);
    Ok(())
}

/// The hash the commit's exact key set carries for the key of `row`.
fn key_hash(batch: &RecordBatch, row: usize, key_names: &[String]) -> Result<u64> {
    let key = extract_key_value_from_batch(batch, row, key_names).ok_or_else(|| {
        Error::invalid_input("a primary key of the batch is null or of an unsupported type")
    })?;
    Ok(key.xxh64())
}

/// The task, of `partitions`, that hashes the row-format `key` for the
/// commit's key set. Stable across processes.
fn key_partition(key: &[u8], partitions: u64) -> usize {
    let mut hasher = FxHasher::default();
    hasher.write(key);
    (hasher.finish() % partitions.max(1)) as usize
}

/// Names of the first `count` columns of `batch`: its key columns.
fn key_names(batch: &RecordBatch, count: usize) -> Vec<String> {
    batch
        .schema()
        .fields()
        .iter()
        .take(count)
        .map(|field| field.name().clone())
        .collect()
}

/// Resolve keys across the batch, newest generation first: an older row of a
/// key a newer generation holds is superseded, and a tombstone is never
/// adopted. Returns every key the batch carries, tombstoned ones included,
/// with their hashes.
async fn resolve_incoming(
    base: &Dataset,
    loaded: &mut [LoadedSsTable],
    pk_ids: &[i32],
) -> Result<BatchKeys> {
    let mut keys = BatchKeys::new(base, pk_ids)?;
    for sstable in loaded.iter_mut().rev() {
        let schema = sstable.dataset.schema();
        let mut columns = pk_ids
            .iter()
            .map(|id| schema.field_path(*id))
            .collect::<Result<Vec<_>>>()?;
        let has_tombstone = schema.field(TOMBSTONE).is_some();
        if has_tombstone {
            columns.push(TOMBSTONE.to_string());
        }
        let mut scanner = sstable.dataset.scan();
        scanner.project(&columns)?;
        scanner.with_row_address();
        let mut stream = scanner.try_into_stream().await?;
        sstable.key_bytes = 0;
        while let Some(batch) = stream.try_next().await? {
            let key_columns: Vec<ArrayRef> =
                (0..pk_ids.len()).map(|i| batch.column(i).clone()).collect();
            let rows = keys.converter.convert_columns(&key_columns)?;
            let tombstones = has_tombstone.then(|| batch.column(pk_ids.len()).as_boolean().clone());
            let offsets = row_offsets(&batch)?;
            let names = key_names(&batch, pk_ids.len());
            for (row, offset) in offsets.into_iter().enumerate() {
                let is_tombstone = tombstones
                    .as_ref()
                    .is_some_and(|t| t.is_valid(row) && t.value(row));
                let key = rows.row(row);
                let key: &[u8] = key.as_ref();
                sstable.key_bytes += key.len() as u64;
                if keys.keys.contains_key(key) {
                    sstable.hidden.insert(offset);
                    continue;
                }
                if is_tombstone {
                    sstable.hidden.insert(offset);
                }
                insert_key_hash(&mut keys.hashes, &batch, row, &names)?;
                keys.keys.insert(key.into(), 0);
            }
        }
    }
    Ok(keys)
}

/// A batch as each [`ByReferenceCommitWork::Tasks`] task resolves it from the
/// keys it reads for its join.
struct ResolvedBatch {
    /// Every key the batch carries, tombstoned ones included.
    keys: BatchKeys,
    /// Per SSTable of the plan, the offsets the pass hides: superseded rows
    /// and tombstones.
    hidden: Vec<RoaringBitmap>,
    /// The plan's SSTables, opened.
    sstables: Vec<Arc<Dataset>>,
    /// Per requested key partition, the hashes of its keys.
    hashes: HashMap<usize, Vec<u64>>,
    /// Digest of the resolution, equal for every task of a plan.
    digest: u64,
    io_ms: u64,
    resolve_ms: u64,
}

/// Read the keys and tombstones of the SSTables at `uris`, all at once, then
/// resolve them newest generation first like [`resolve_incoming`]. `groups`
/// names the shard of each SSTable (empty: one shard); a key held by two
/// shards is refused, since a shard resolves only its own generations. Hashes
/// the keys of the `wanted` partitions, of `partitions`, for the commit's
/// exact key set.
async fn resolve_batch(
    base: &Dataset,
    uris: &[String],
    groups: &[u32],
    pk_ids: &[i32],
    partitions: usize,
    wanted: &[usize],
) -> Result<ResolvedBatch> {
    let started = Instant::now();
    let params = sstable_store_params(base).await?;
    let parallelism = base.table_state.object_store.io_parallelism().max(1);
    // Owned URIs keep the read futures `Send` for every caller lifetime.
    let read: Vec<(Arc<Dataset>, Vec<RecordBatch>, bool)> = futures::stream::iter(uris.to_vec())
        .map(|uri: String| {
            let params = params.clone();
            async move {
                let sstable = open_sstable(base, params.as_ref(), &uri).await?;
                if pk_ids.is_empty() {
                    return Ok((sstable, Vec::new(), false));
                }
                let schema = sstable.schema();
                let mut columns = pk_ids
                    .iter()
                    .map(|id| schema.field_path(*id))
                    .collect::<Result<Vec<_>>>()?;
                let has_tombstone = schema.field(TOMBSTONE).is_some();
                if has_tombstone {
                    columns.push(TOMBSTONE.to_string());
                }
                let mut scanner = sstable.scan();
                scanner.project(&columns)?;
                scanner.with_row_address();
                let batches: Vec<RecordBatch> =
                    scanner.try_into_stream().await?.try_collect().await?;
                Ok::<_, Error>((sstable, batches, has_tombstone))
            }
        })
        .buffered(parallelism)
        .try_collect()
        .await?;
    let io_ms = elapsed_ms(started);

    let step = Instant::now();
    let mut keys = BatchKeys::new(base, pk_ids)?;
    let mut hidden = vec![RoaringBitmap::new(); read.len()];
    let mut hashes: HashMap<usize, Vec<u64>> = wanted
        .iter()
        .map(|partition| (*partition, Vec::new()))
        .collect();
    for (index, (_, batches, has_tombstone)) in read.iter().enumerate().rev() {
        let group = groups.get(index).copied().unwrap_or(0);
        for batch in batches {
            let key_columns: Vec<ArrayRef> =
                (0..pk_ids.len()).map(|i| batch.column(i).clone()).collect();
            let rows = keys.converter.convert_columns(&key_columns)?;
            let tombstones = has_tombstone.then(|| batch.column(pk_ids.len()).as_boolean().clone());
            let names = key_names(batch, pk_ids.len());
            for (row, offset) in row_offsets(batch)?.into_iter().enumerate() {
                let key = rows.row(row);
                let key: &[u8] = key.as_ref();
                if let Some(&holder) = keys.keys.get(key) {
                    if holder != group {
                        return Err(Error::invalid_input(format!(
                            "a primary key of SSTable {} is also in another shard's batch \
                             (shard groups {group} and {holder}); every row of a primary key \
                             must map to one shard",
                            uris[index]
                        )));
                    }
                    hidden[index].insert(offset);
                    continue;
                }
                if tombstones
                    .as_ref()
                    .is_some_and(|t| t.is_valid(row) && t.value(row))
                {
                    hidden[index].insert(offset);
                }
                if let Some(partition) = hashes.get_mut(&key_partition(key, partitions as u64)) {
                    partition.push(key_hash(batch, row, &names)?);
                }
                keys.keys.insert(key.into(), group);
            }
        }
    }
    let mut digest = blake3::Hasher::new();
    digest.update(&(keys.keys.len() as u64).to_le_bytes());
    for bitmap in &hidden {
        let mut bytes = Vec::with_capacity(bitmap.serialized_size());
        bitmap
            .serialize_into(&mut bytes)
            .map_err(|error| Error::internal(format!("serializing a bitmap: {error}")))?;
        digest.update(&(bytes.len() as u64).to_le_bytes());
        digest.update(&bytes);
    }
    let mut first = [0u8; 8];
    first.copy_from_slice(&digest.finalize().as_bytes()[..8]);
    keys.io_ms = io_ms;
    keys.build_ms = elapsed_ms(step);
    Ok(ResolvedBatch {
        resolve_ms: keys.build_ms,
        keys,
        hidden,
        sstables: read.into_iter().map(|(sstable, _, _)| sstable).collect(),
        hashes,
        digest: u64::from_le_bytes(first),
        io_ms,
    })
}

/// The deletion file of an adopted fragment that hides `masked`, named for a
/// fragment id the commit assigns. `None` when it hides nothing.
async fn adopted_deletion_file(
    dataset: &Dataset,
    masked: &RoaringBitmap,
) -> Result<Option<DeletionFile>> {
    if masked.is_empty() {
        return Ok(None);
    }
    let file = write_deletion_file(
        &dataset.table_state.base,
        UNASSIGNED_FRAGMENT_ID,
        dataset.manifest().version,
        &DeletionVector::from(masked.clone()),
        dataset.table_state.object_store.as_ref(),
        dataset.inline_deletions_max_bytes()?,
    )
    .await?;
    Ok(file.map(|mut file| {
        if file.inline.is_none() && file.path.is_none() {
            file.path = Some(relative_deletion_file_path(UNASSIGNED_FRAGMENT_ID, &file));
        }
        file
    }))
}

/// The fragment that adopts `sstable` through base `base_id`.
fn adopted_fragment(
    sstable: &PlannedSsTable,
    base_id: u32,
    deletion_file: Option<DeletionFile>,
) -> Fragment {
    let mut data_file = sstable.data_file.clone();
    data_file.base_id = Some(base_id);
    Fragment {
        id: 0,
        files: vec![data_file],
        overlays: vec![],
        deletion_file,
        row_id_meta: None,
        physical_rows: Some(sstable.physical_rows as usize),
        last_updated_at_version_meta: None,
        created_at_version_meta: None,
        ..sstable.fragment.clone()
    }
}

/// The fragments a plan adds, each with the index of its SSTable in
/// `sstables`, and the live rows they contribute.
async fn adopted_fragments(
    dataset: &Dataset,
    sstables: &[PlannedSsTable],
) -> Result<(Vec<(usize, Fragment)>, u64)> {
    let mut fragments = Vec::with_capacity(sstables.len());
    let mut adopted_rows = 0u64;
    for (index, sstable) in sstables.iter().enumerate() {
        let Some(base_id) = sstable.base_id else {
            continue;
        };
        adopted_rows += sstable.visible_rows();
        let deletion_file = adopted_deletion_file(dataset, &sstable.masked).await?;
        fragments.push((index, adopted_fragment(sstable, base_id, deletion_file)));
    }
    Ok((fragments, adopted_rows))
}

/// Fragments of `read` whose join results no longer hold at `latest`, and
/// fragments of `latest` to join: those added since `read`, and those whose
/// files changed.
fn changed_fragments(read: &Dataset, latest: &Dataset) -> (Vec<u64>, Vec<u64>) {
    let before: HashMap<u64, &Fragment> = read
        .manifest()
        .fragments
        .iter()
        .map(|fragment| (fragment.id, fragment))
        .collect();
    let mut dropped = Vec::new();
    let mut changed = Vec::new();
    let mut present = HashSet::new();
    for fragment in latest.manifest().fragments.iter() {
        present.insert(fragment.id);
        match before.get(&fragment.id) {
            Some(old) if old.files == fragment.files && old.overlays == fragment.overlays => {}
            Some(_) => {
                dropped.push(fragment.id);
                changed.push(fragment.id);
            }
            None => changed.push(fragment.id),
        }
    }
    dropped.extend(before.keys().filter(|id| !present.contains(id)));
    (dropped, changed)
}

/// Reject, as a retryable conflict, a commit after `read` that inserted a key
/// of the batch, or one that cannot be read to tell.
async fn check_concurrent_inserts(
    read: &Dataset,
    latest: &Dataset,
    filter: &KeyExistenceFilter,
) -> Result<()> {
    let conflict = |version: u64, reason: String| {
        Error::retryable_commit_conflict_source(
            latest.manifest().version,
            format!("version {version} {reason}; plan the compaction by reference again").into(),
        )
    };
    for version in read.manifest().version + 1..=latest.manifest().version {
        let Some(transaction) = latest.read_transaction_by_version(version).await? else {
            return Err(conflict(version, "has no transaction to check".to_string()));
        };
        if let Operation::Update {
            inserted_rows_filter: Some(other),
            ..
        } = &transaction.operation
        {
            let intersects = other.field_ids != filter.field_ids
                || filter.intersects(other).map(|(hit, _)| hit).unwrap_or(true);
            if intersects {
                return Err(conflict(
                    version,
                    "inserted primary keys of the batch concurrently".to_string(),
                ));
            }
        }
    }
    Ok(())
}

async fn mem_wal_details(dataset: &Dataset, dir_id: &str) -> Result<MemWalIndexDetails> {
    let details = dataset
        .mem_wal_index_details()
        .await?
        .ok_or_else(|| Error::invalid_input("the table has no MemWAL"))?;
    if details.dir_id != dir_id {
        return Err(Error::stale_mem_wal(format!(
            "MemWAL {:?} was replaced by {:?}",
            dir_id, details.dir_id
        )));
    }
    Ok(details)
}

mod roaring_bitmap_bytes {
    use roaring::RoaringBitmap;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(
        bitmap: &RoaringBitmap,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut bytes = Vec::with_capacity(bitmap.serialized_size());
        bitmap
            .serialize_into(&mut bytes)
            .map_err(serde::ser::Error::custom)?;
        serializer.serialize_bytes(&bytes)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<RoaringBitmap, D::Error> {
        let bytes = Vec::<u8>::deserialize(deserializer)?;
        RoaringBitmap::deserialize_from(&bytes[..]).map_err(serde::de::Error::custom)
    }
}

mod roaring_treemap_bytes {
    use roaring::RoaringTreemap;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(
        treemap: &RoaringTreemap,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut bytes = Vec::with_capacity(treemap.serialized_size());
        treemap
            .serialize_into(&mut bytes)
            .map_err(serde::ser::Error::custom)?;
        serializer.serialize_bytes(&bytes)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<RoaringTreemap, D::Error> {
        let bytes = Vec::<u8>::deserialize(deserializer)?;
        RoaringTreemap::deserialize_from(&bytes[..]).map_err(serde::de::Error::custom)
    }
}

/// Standard base64 with padding, so large binary fields of a task result stay
/// compact in JSON.
mod base64_text {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    pub fn encode(bytes: &[u8]) -> String {
        let mut text = String::with_capacity(bytes.len().div_ceil(3) * 4);
        for chunk in bytes.chunks(3) {
            let b1 = chunk.get(1).copied().unwrap_or(0);
            let b2 = chunk.get(2).copied().unwrap_or(0);
            let n = (u32::from(chunk[0]) << 16) | (u32::from(b1) << 8) | u32::from(b2);
            for i in 0..4 {
                if i <= chunk.len() {
                    text.push(ALPHABET[(n >> (18 - 6 * i)) as usize & 63] as char);
                } else {
                    text.push('=');
                }
            }
        }
        text
    }

    pub fn decode(text: &str) -> Option<Vec<u8>> {
        let text = text.as_bytes();
        if !text.len().is_multiple_of(4) {
            return None;
        }
        let mut bytes = Vec::with_capacity(text.len() / 4 * 3);
        for (number, chunk) in text.chunks(4).enumerate() {
            let last = number + 1 == text.len() / 4;
            let mut n = 0u32;
            let mut pad = 0usize;
            for (i, &c) in chunk.iter().enumerate() {
                let value = match c {
                    b'A'..=b'Z' => c - b'A',
                    b'a'..=b'z' => c - b'a' + 26,
                    b'0'..=b'9' => c - b'0' + 52,
                    b'+' => 62,
                    b'/' => 63,
                    b'=' if last && i >= 2 => {
                        pad += 1;
                        0
                    }
                    _ => return None,
                };
                if pad > 0 && c != b'=' {
                    return None;
                }
                n = (n << 6) | u32::from(value);
            }
            bytes.extend_from_slice(&[(n >> 16) as u8, (n >> 8) as u8, n as u8][..3 - pad]);
        }
        Some(bytes)
    }
}

mod bytes_base64 {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&super::base64_text::encode(bytes))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<u8>, D::Error> {
        let text = String::deserialize(deserializer)?;
        super::base64_text::decode(&text).ok_or_else(|| serde::de::Error::custom("invalid base64"))
    }
}

/// A list of `u64`, as the base64 of their little-endian bytes.
mod u64s_base64 {
    use serde::{Deserializer, Serializer};

    pub fn serialize<S: Serializer>(values: &[u64], serializer: S) -> Result<S::Ok, S::Error> {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        super::bytes_base64::serialize(&bytes, serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<u64>, D::Error> {
        let bytes = super::bytes_base64::deserialize(deserializer)?;
        if !bytes.len().is_multiple_of(8) {
            return Err(serde::de::Error::custom(
                "u64 list is not a multiple of 8 bytes",
            ));
        }
        Ok(bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|chunk| u64::from_le_bytes(*chunk))
            .collect())
    }
}

/// Commit attempts of an index adoption after the first. A same-name
/// `CreateIndex` conflicts only when it covers one of the adopted fragments or
/// removed a segment the adoption merges.
const MAX_INDEX_ADOPTION_RETRIES: u32 = 3;

/// Segments an adoption keeps a B-tree index at: when its segment would make
/// one more, it merges with the smallest segments.
const MAX_ADOPTED_INDEX_SEGMENTS: usize = 8;

/// Segments an adoption merges with its own at a time, so one merge frees
/// several slots.
const ADOPTED_SEGMENT_MERGE_BATCH: usize = 4;

/// Rows a merged segment may reach; a segment it cannot join is left alone.
const ADOPTED_SEGMENT_TARGET_ROWS: u64 = 100_000_000;

/// Adopt each SSTable index segment that is compatible with a base index
/// segment of the same name -- same type, details, and version -- by remapping
/// its row addresses to the adopted fragment. `adopted` indexes the SSTables
/// the pass committed as of `dataset`. `outcomes` records what became of each
/// index.
///
/// Vector segments are never compatible: an SSTable holds a one-partition
/// IVF model, not the base index's trained centroids.
async fn adopt_index_segments(
    mut dataset: Dataset,
    sstables: &[PlannedSsTable],
    adopted: &[usize],
    retry_timeout: Duration,
    outcomes: &mut IndexAdoptionOutcomes,
) -> Result<Option<AdoptedSegments>> {
    let started = Instant::now();
    let base_indices = dataset.load_indices().await?;
    let params = sstable_store_params(&dataset).await?;
    let mut new_indices = Vec::new();
    for index in adopted {
        let sstable = &sstables[*index];
        let Some(fragment_id) = sstable
            .base_id
            .and_then(|base_id| adopted_fragment_id(&dataset, &sstable.data_file, base_id))
        else {
            continue;
        };
        let visible = sstable.visible();
        let sstable_dataset = open_sstable(&dataset, params.as_ref(), &sstable.uri).await?;
        for segment in sstable_dataset.load_indices().await?.iter() {
            let Some(base_segment) = base_indices
                .iter()
                .find(|base| is_compatible(base, segment))
            else {
                continue;
            };
            let field_path = sstable_dataset.schema().field_path(segment.fields[0])?;
            // Not a scalar index, or one this build cannot open.
            let Ok(index) = sstable_dataset
                .open_scalar_index(&field_path, &segment.uuid, &NoOpMetricsCollector)
                .await
            else {
                continue;
            };
            let mapping: HashMap<u64, Option<u64>> = (0..sstable.physical_rows as u32)
                .map(|offset| {
                    let from = u64::from(RowAddress::new_from_parts(0, offset));
                    let to = visible
                        .contains(offset)
                        .then(|| u64::from(RowAddress::new_from_parts(fragment_id, offset)));
                    (from, to)
                })
                .collect();
            // Written under the base table's own `_indices/` with no base_id,
            // like the segment merged from these below.
            let uuid = Uuid::new_v4();
            let store = LanceIndexStore::from_dataset_for_new(&dataset, &uuid)?;
            let created = index
                .remap_streaming(
                    &RowAddrTranslator::sync(RowAddrRemap::direct(mapping)),
                    &store,
                )
                .await?;
            new_indices.push(IndexMetadata {
                uuid,
                name: base_segment.name.clone(),
                fields: base_segment.fields.clone(),
                dataset_version: dataset.manifest().version,
                fragment_bitmap: Some(RoaringBitmap::from_iter([fragment_id])),
                index_details: Some(Arc::new(created.index_details)),
                index_version: created.index_version as i32,
                created_at: Some(Utc::now()),
                base_id: None,
                files: Some(store.enrich_table_index_files(created.files)),
                local_fragment_aliases: Default::default(),
                ..segment.clone()
            });
        }
    }
    if new_indices.is_empty() {
        return Ok(None);
    }
    // A key probe searches every segment of the index, so one segment per
    // SSTable would make each later pass's base lookup slower by the number
    // of SSTables adopted. Adopt a pass's segments of one index as one.
    let mut by_name: BTreeMap<String, Vec<IndexMetadata>> = BTreeMap::new();
    for segment in new_indices {
        by_name
            .entry(segment.name.clone())
            .or_default()
            .push(segment);
    }
    // Per index: the SSTable segments it adopts and what it commits.
    let mut pending: BTreeMap<String, (usize, Vec<IndexMetadata>)> = BTreeMap::new();
    for (name, segments) in by_name {
        let count = segments.len();
        if count == 1 {
            pending.insert(name, (count, segments));
            continue;
        }
        match dataset
            .merge_existing_index_segments(segments.clone())
            .await
        {
            Ok(merged) => {
                pending.insert(name, (count, vec![merged]));
            }
            Err(error) => {
                warn!("merging adopted index segments failed; adopting them separately: {error}");
                pending.insert(name, (count, segments));
            }
        }
    }
    loop {
        // An index adopts all of its segments or none: committing one that
        // shares a fragment with a segment committed since would index that
        // fragment's rows twice.
        let latest_indices = dataset.load_indices().await?;
        let fragments = fragment_ids(&dataset);
        pending.retain(|name, (_, segments)| {
            keep_adoptable(&latest_indices, &fragments, name, segments, outcomes)
        });
        if pending.is_empty() {
            return Ok(None);
        }
        let mut new_indices = Vec::new();
        let mut removed_indices = Vec::new();
        for (name, (_, segments)) in &pending {
            // A retry appends only: the conflict may have been a concurrent
            // merge of the segments this one read.
            let merge = if outcomes.retries == 0 {
                let step = Instant::now();
                let merge = merge_smallest(&dataset, &latest_indices, name, segments).await;
                if matches!(merge, Ok(Some(_))) {
                    outcomes.merge_ms += elapsed_ms(step);
                }
                merge.unwrap_or_else(|error| {
                    warn!("merging adopted index segments of {name} failed; appending: {error}");
                    None
                })
            } else {
                None
            };
            match merge {
                Some((merged, inputs)) => {
                    outcomes.merged_segments += inputs.len();
                    new_indices.push(merged);
                    removed_indices.extend(inputs);
                }
                None => new_indices.extend(segments.iter().cloned()),
            }
        }
        let committing = new_indices.clone();
        let transaction = Transaction::new(
            dataset.manifest().version,
            Operation::CreateIndex {
                new_indices,
                removed_indices,
            },
            None,
        );
        let committed = CommitBuilder::new(Arc::new(dataset.clone()))
            .with_retry_timeout(retry_timeout.saturating_sub(started.elapsed()))
            .with_skip_auto_cleanup(true)
            .execute(transaction)
            .await;
        match committed {
            Ok(committed) => {
                outcomes.adopted += pending.len();
                return Ok(Some(AdoptedSegments::new(
                    pending.values().map(|(count, _)| count).sum(),
                    &committing,
                    committed.manifest().version,
                )));
            }
            Err(error) if is_conflict(&error) && outcomes.retries < MAX_INDEX_ADOPTION_RETRIES => {
                if outcomes.retries == 0 {
                    outcomes.merged_segments = 0;
                }
                outcomes.retries += 1;
                dataset.checkout_latest().await?;
            }
            Err(error) => {
                outcomes.failed += pending.len();
                return Err(error);
            }
        }
    }
}

/// Ids of `dataset`'s fragments.
fn fragment_ids(dataset: &Dataset) -> RoaringBitmap {
    dataset
        .manifest()
        .fragments
        .iter()
        .filter_map(|fragment| u32::try_from(fragment.id).ok())
        .collect()
}

/// Whether index `name` can still adopt `segments`: it exists with the same
/// fields, every adopted fragment is still present, and no committed segment
/// already covers one of them. Counts a skipped index in `outcomes`.
fn keep_adoptable(
    latest_indices: &[IndexMetadata],
    fragments: &RoaringBitmap,
    name: &str,
    segments: &[IndexMetadata],
    outcomes: &mut IndexAdoptionOutcomes,
) -> bool {
    let covered = segments
        .iter()
        .filter_map(|segment| segment.fragment_bitmap.as_ref())
        .fold(RoaringBitmap::new(), |acc, bitmap| acc | bitmap);
    let existing: Vec<_> = latest_indices
        .iter()
        .filter(|index| index.name == name)
        .collect();
    if existing.is_empty()
        || existing
            .iter()
            .any(|index| index.fields != segments[0].fields)
        || !covered.is_subset(fragments)
    {
        outcomes.skipped_stale += 1;
        return false;
    }
    if existing.iter().any(|index| {
        index
            .fragment_bitmap
            .as_ref()
            .is_none_or(|bitmap| !bitmap.is_disjoint(&covered))
    }) {
        outcomes.skipped_overlap += 1;
        return false;
    }
    true
}

/// Commit the index segments the tasks staged, unchanged: each covers its
/// adopted fragment and is read where the SSTable wrote it, through the
/// generation's base, reading the SSTable's fragment id as the adopted one
/// through its local fragment aliases when the two differ. Nothing is merged,
/// so an index gains one segment per SSTable until index maintenance
/// consolidates them.
async fn adopt_staged_segments(
    mut dataset: Dataset,
    sstables: &[PlannedSsTable],
    owned: &[OwnedResult],
    adopted: &[usize],
    retry_timeout: Duration,
    outcomes: &mut IndexAdoptionOutcomes,
) -> Result<Option<AdoptedSegments>> {
    let started = Instant::now();
    let mut pending: BTreeMap<String, Vec<IndexMetadata>> = BTreeMap::new();
    for index in adopted {
        let sstable = &sstables[*index];
        // A base an earlier attempt bound to `data/` cannot resolve the
        // generation's `_indices/`: its indexes catch up through maintenance.
        let Some(base_id) = sstable.base_id.filter(|base_id| {
            dataset
                .manifest()
                .base_paths
                .get(base_id)
                .is_some_and(|base| base.is_dataset_root)
        }) else {
            continue;
        };
        let Some(fragment_id) = adopted_fragment_id(&dataset, &sstable.data_file, base_id) else {
            continue;
        };
        for staged in &owned[*index].segments {
            let proto = pb::IndexMetadata::decode(staged.metadata.as_slice()).map_err(|error| {
                Error::invalid_input(format!("decoding a staged index segment: {error}"))
            })?;
            let mut segment = IndexMetadata::try_from(proto)?;
            segment.dataset_version = dataset.manifest().version;
            segment.fragment_bitmap = Some(RoaringBitmap::from_iter([fragment_id]));
            segment.base_id = Some(base_id);
            if staged.stored_fragment_id != fragment_id {
                segment.local_fragment_aliases =
                    BTreeMap::from([(staged.stored_fragment_id, fragment_id)]);
            }
            pending
                .entry(segment.name.clone())
                .or_default()
                .push(segment);
        }
    }
    loop {
        let latest_indices = dataset.load_indices().await?;
        let fragments = fragment_ids(&dataset);
        pending.retain(|name, segments| {
            keep_adoptable(&latest_indices, &fragments, name, segments, outcomes)
        });
        if pending.is_empty() {
            return Ok(None);
        }
        let transaction = Transaction::new(
            dataset.manifest().version,
            Operation::CreateIndex {
                new_indices: pending.values().flatten().cloned().collect(),
                removed_indices: vec![],
            },
            None,
        );
        let committed = CommitBuilder::new(Arc::new(dataset.clone()))
            .with_retry_timeout(retry_timeout.saturating_sub(started.elapsed()))
            .with_skip_auto_cleanup(true)
            .execute(transaction)
            .await;
        match committed {
            Ok(committed) => {
                outcomes.adopted += pending.len();
                let segments: Vec<_> = pending.into_values().flatten().collect();
                return Ok(Some(AdoptedSegments::new(
                    segments.len(),
                    &segments,
                    committed.manifest().version,
                )));
            }
            Err(error) if is_conflict(&error) && outcomes.retries < MAX_INDEX_ADOPTION_RETRIES => {
                outcomes.retries += 1;
                dataset.checkout_latest().await?;
            }
            Err(error) => {
                outcomes.failed += pending.len();
                return Err(error);
            }
        }
    }
}

/// The committed segments of B-tree index `name` to merge with the pass's
/// segment, and the merged segment. When the pass's segment would leave the
/// index above [`MAX_ADOPTED_INDEX_SEGMENTS`], it merges with the smallest
/// compatible segments: [`ADOPTED_SEGMENT_MERGE_BATCH`] of them, or as many as
/// the bound needs, while the merged rows stay within
/// [`ADOPTED_SEGMENT_TARGET_ROWS`]. Segments of another index version or other
/// details, or without a fragment bitmap, are left alone.
async fn merge_smallest(
    dataset: &Dataset,
    latest_indices: &[IndexMetadata],
    name: &str,
    own: &[IndexMetadata],
) -> Result<Option<(IndexMetadata, Vec<IndexMetadata>)>> {
    let [own] = own else {
        return Ok(None);
    };
    let segments: Vec<&IndexMetadata> = latest_indices
        .iter()
        .filter(|segment| segment.name == name)
        .collect();
    if !segment_has_btree_details(own) || segments.len() < MAX_ADOPTED_INDEX_SEGMENTS {
        return Ok(None);
    }
    let rows: HashMap<u32, u64> = dataset
        .manifest()
        .fragments
        .iter()
        .filter_map(|fragment| {
            Some((
                u32::try_from(fragment.id).ok()?,
                fragment.physical_rows? as u64,
            ))
        })
        .collect();
    let rows_of = |segment: &IndexMetadata| -> u64 {
        segment.fragment_bitmap.as_ref().map_or(0, |bitmap| {
            bitmap.iter().filter_map(|id| rows.get(&id)).sum()
        })
    };
    let mut candidates: Vec<(u64, &IndexMetadata)> = segments
        .iter()
        .filter(|segment| {
            segment.fields == own.fields
                && segment.index_version == own.index_version
                && segment.index_details == own.index_details
                && segment.fragment_bitmap.is_some()
        })
        .map(|segment| (rows_of(segment), *segment))
        .collect();
    candidates.sort_by_key(|(rows, segment)| (*rows, segment.uuid));
    let wanted = ADOPTED_SEGMENT_MERGE_BATCH.max(segments.len() + 1 - MAX_ADOPTED_INDEX_SEGMENTS);
    let mut merged_rows = rows_of(own);
    let mut inputs = Vec::new();
    for (rows, segment) in candidates.into_iter().take(wanted) {
        match merged_rows.checked_add(rows) {
            Some(total) if total <= ADOPTED_SEGMENT_TARGET_ROWS => merged_rows = total,
            _ => break,
        }
        inputs.push(segment.clone());
    }
    if inputs.is_empty() {
        return Ok(None);
    }
    let mut sources = inputs.clone();
    sources.push(own.clone());
    let merged = dataset.merge_existing_index_segments(sources).await?;
    Ok(Some((merged, inputs)))
}

/// Id the commit gave the fragment that adopted `data_file`.
fn adopted_fragment_id(dataset: &Dataset, data_file: &DataFile, base_id: u32) -> Option<u32> {
    dataset
        .manifest()
        .fragments
        .iter()
        .rev()
        .find(|fragment| {
            fragment
                .files
                .iter()
                .any(|file| file.base_id == Some(base_id) && file.path == data_file.path)
        })
        .and_then(|fragment| u32::try_from(fragment.id).ok())
}

#[cfg(test)]
mod tests;
