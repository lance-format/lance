// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compaction candidate selection and distributed task planning.
//!
//! This module owns the serializable [`CompactionOptions`], [`CompactionPlan`],
//! and [`TaskData`] contracts, but never rewrites data or publishes a manifest.
//! Tests live in `optimize/tests/planning.rs`.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::ops::Range;
use std::sync::Arc;

use futures::{StreamExt, TryStreamExt};
use lance_core::datatypes::Schema;
use lance_core::{Error, Result};
use lance_file::version::{ConcreteFileVersion, LanceFileVersion};
use lance_file::writer::FileWriterOptions;
use lance_table::format::overlay::TOMBSTONE_FIELD_ID;
use lance_table::format::{
    BasePath, DataFile, Fragment, IndexMetadata, ROW_CREATED_AT_VERSION_FIELD_ID, ROW_ID_FIELD_ID,
    ROW_LAST_UPDATED_AT_VERSION_FIELD_ID,
};
use lance_table::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use lance_table::system_index::is_system_index;
use lance_table::transaction::Operation;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use tracing::warn;

use super::budget::ConstrainedCompactionPolicy;
use super::column_layout::is_dead_user_slot;
use super::io_pool::CompactionIoPool;
use super::{CompactionHooks, CompactionIndexSegment, RewriteResult, repack};
use crate::commit::index::{index_usability, open_v0_frag_reuse_index};
use crate::commit::load_all_indices;
use crate::frag_reuse::validate_stable_row_id_recording_format;
use crate::fragment::byte_attribution::{
    attribute_column_bytes, column_byte_owners, recover_v2_0_structural_headers,
};
use crate::fragment::validate_write_version;
use crate::write::PRIMARY_BASE_ID;
use crate::write::dictionary_budget::DictionaryValueBudget;
use crate::{FileFragment, FragReadConfig, Table, WriteParams};

mod index_boundaries;
use index_boundaries::{IndexSplitDiagnostics, constrain_bins};

/// Bound per-bin and index coverage previews in the debug log.
const MAX_PREVIEW_ITEMS: usize = 100;

/// Default small-file threshold as a percentage of the maximum file size.
const DEFAULT_MIN_FILE_SIZE_PERCENT: u128 = 95;

/// On-disk page buffers are 64-byte aligned, so a live column occupies its
/// buffers rounded up to this alignment.
const PAGE_BUFFER_ALIGNMENT: u64 = lance_encoding::encoder::DEFAULT_PAGE_BUFFER_ALIGNMENT;

/// Controls how data is rewritten during compaction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum CompactionMode {
    /// Decode and re-encode data (default).
    Reencode,
    /// Try binary copy if fragments are compatible, fall back to [`Reencode`](CompactionMode::Reencode) otherwise.
    TryBinaryCopy,
    /// Use binary copy or fail if fragments are not compatible.
    ForceBinaryCopy,
}

impl TryFrom<&str> for CompactionMode {
    type Error = Error;

    fn try_from(value: &str) -> std::result::Result<Self, Self::Error> {
        match value.to_lowercase().as_str() {
            "reencode" => Ok(Self::Reencode),
            "try_binary_copy" => Ok(Self::TryBinaryCopy),
            "force_binary_copy" => Ok(Self::ForceBinaryCopy),
            _ => Err(Error::invalid_input(format!(
                "Invalid compaction mode \"{}\". Valid values: \"reencode\", \"try_binary_copy\", \"force_binary_copy\"",
                value
            ))),
        }
    }
}

/// Controls how compaction planning applies the configured source budgets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum SourceBudgetMode {
    /// Reject a task when adding it would make any cumulative source total
    /// exceed its configured budget.
    ///
    /// If the first indivisible compaction task exceeds any budget, the plan
    /// is empty. This preserves the historical behavior.
    #[default]
    Hard,
    /// Always admit the first indivisible compaction task, even when it exceeds
    /// a configured cumulative source budget.
    ///
    /// If the first task exceeds a budget, the plan stops there. Otherwise,
    /// later tasks use the same cumulative checks as [`SourceBudgetMode::Hard`].
    Soft,
}

impl TryFrom<&str> for SourceBudgetMode {
    type Error = Error;

    fn try_from(value: &str) -> std::result::Result<Self, Self::Error> {
        match value.to_lowercase().as_str() {
            "hard" => Ok(Self::Hard),
            "soft" => Ok(Self::Soft),
            _ => Err(Error::invalid_input(format!(
                "Invalid source budget mode \"{}\". Valid values: \"hard\", \"soft\"",
                value
            ))),
        }
    }
}

/// Controls how the old-to-new row-address mapping is built when remapping
/// indices during compaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum IndexRemapMode {
    /// Store per-fragment rank data and compute row-address mappings during
    /// lookup. This is the default.
    ///
    /// Uses less peak memory because no per-row mapping entry is materialized.
    #[default]
    Compact,
    /// Materialize a mapping entry for every rewritten or deleted row.
    ///
    /// Uses more peak memory. Remains supported when selected explicitly.
    Direct,
}

impl TryFrom<&str> for IndexRemapMode {
    type Error = Error;

    fn try_from(value: &str) -> std::result::Result<Self, Self::Error> {
        match value.to_lowercase().as_str() {
            "compact" => Ok(Self::Compact),
            "direct" => Ok(Self::Direct),
            _ => Err(Error::invalid_input(format!(
                "Invalid index remap mode \"{}\". Valid values: \"compact\", \"direct\"",
                value
            ))),
        }
    }
}

/// Options to be passed to [`crate::optimize::compact_files`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompactionOptions {
    /// Target number of rows per file. Defaults to 1 million.
    ///
    /// Fragments below this row target are candidates for ordinary consolidation
    /// unless a reliable main data file already meets [`Self::min_bytes_per_file`].
    pub target_rows_per_fragment: usize,
    /// Max number of rows per group
    ///
    /// This does not affect which fragments need compaction, but does affect
    /// how they are re-written if selected.
    pub max_rows_per_group: usize,
    /// Max number of bytes per output data file.
    ///
    /// Defaults to [`crate::WriteParams::max_bytes_per_file`].
    /// See [`Self::min_bytes_per_file`] for small-file selection.
    pub max_bytes_per_file: Option<usize>,
    /// Files at or above this size are excluded from small-file compaction.
    /// Defaults to 95% of [`Self::max_bytes_per_file`].
    /// Must be greater than zero and no greater than that limit.
    /// Files needing cleanup may still be compacted.
    ///
    /// ```
    /// use lance_table_runtime::optimize::CompactionOptions;
    /// let options = CompactionOptions {
    ///     min_bytes_per_file: Some(512 * 1024 * 1024),
    ///     ..Default::default()
    /// };
    /// ```
    #[serde(default)]
    pub min_bytes_per_file: Option<usize>,
    /// Whether to compact fragments with deletions so there are no deletions.
    /// Defaults to true.
    pub materialize_deletions: bool,
    /// The fraction of rows that need to be deleted in a fragment before
    /// materializing the deletions. Defaults to 10% (0.1). Setting to zero (or
    /// lower) will materialize deletions for all fragments with deletions.
    /// Setting above 1.0 will never materialize deletions.
    pub materialize_deletions_threshold: f32,
    /// The number of threads to use (how many compaction tasks to run in parallel).
    /// Must be greater than 0. Defaults to the number of compute-intensive CPUs.
    /// Not used when running tasks manually using [`plan_compaction`]
    pub num_threads: Option<usize>,
    /// The batch size to use when scanning the input fragments.  If not
    /// specified then the default (see
    /// `LANCE_DEFAULT_BATCH_SIZE`) will be used.
    pub batch_size: Option<usize>,
    /// The number of bytes to allow to queue up in the I/O buffer when scanning
    /// the input fragments.  Column repacks read with it too; binary-copy
    /// rewrites do not (see `binary_copy_read_batch_bytes`).  If unset, reads
    /// choose a default based on the object store and
    /// `LANCE_DEFAULT_IO_BUFFER_SIZE` can override that default.  Only used
    /// when reading v2 files.
    ///
    /// Increasing this can avoid a deadlock that occurs when a single batch of
    /// data is larger than the I/O buffer size.
    pub io_buffer_size: Option<u64>,
    /// Whether to defer remapping indices during compaction. If true, indices will
    /// not be remapped during this compaction operation. Instead, the fragment reuse index
    /// is updated and will be used to perform remapping later.
    ///
    /// With stable row IDs, every rewritten group's row-address moves are recorded,
    /// indexed or not. Every index must store row addresses and apply the fragment reuse
    /// index, and keeps its coverage through it.
    ///
    /// When this is false (eager, the default) and the dataset uses stable row ids then
    /// the behavior depends on the index.  Some legacy indexes store row ids.  These
    /// indexes remain valid and their fragment bitmaps are updated.  Modern indexes
    /// store row addresses and these indexes need to be remapped as if we were not using
    /// stable row ids. An existing fragment reuse index does not by itself enable recording.
    ///
    /// Eager remapping is rejected while a fragment reuse index still has pending
    /// moves from an earlier deferred compaction. Continue deferring the remap, or
    /// explicitly remap the indices and clean up the fragment reuse index first.
    pub defer_index_remap: bool,
    /// How the old-to-new row-address mapping used to remap indices is built.
    /// Defaults to [`IndexRemapMode::Compact`].
    #[serde(default)]
    pub index_remap_mode: IndexRemapMode,
    /// The compaction mode to use. When set, this takes priority over the
    /// deprecated `enable_binary_copy` and `enable_binary_copy_force` fields.
    ///
    /// Defaults to `None` (falls back to legacy boolean fields).
    pub compaction_mode: Option<CompactionMode>,
    /// Deprecated: use `compaction_mode` instead.
    #[deprecated(note = "Use `compaction_mode` instead")]
    pub enable_binary_copy: bool,
    /// Deprecated: use `compaction_mode` instead.
    #[deprecated(note = "Use `compaction_mode` instead")]
    pub enable_binary_copy_force: bool,
    /// The batch size in bytes for reading during binary copy operations.
    /// Controls how much data is read at once when performing binary copy.
    /// Defaults to 16MB (16 * 1024 * 1024).
    pub binary_copy_read_batch_bytes: Option<usize>,
    /// Maximum number of source fragments to compact in a single run. When set,
    /// tasks are included in the plan until adding the next task would exceed
    /// this limit. This allows for incremental compaction (e.g., compact 20
    /// fragments at a time).
    /// Defaults to `None` (no limit, all eligible fragments are compacted).
    pub max_source_fragments: Option<usize>,
    /// Maximum number of source rows to compact in a single run. Rows are
    /// counted as live rows (physical rows minus soft-deleted rows). When
    /// set, tasks are included in the plan until adding the next task would
    /// exceed this limit.
    /// Defaults to `None` (no limit).
    pub max_source_rows: Option<usize>,
    /// Maximum number of source bytes to compact in a single run, measured as
    /// the total size of the source fragments' data and overlay files (for a
    /// column repack, only the data files holding the columns it moves). When
    /// set, tasks are included in the plan until adding the next task would
    /// exceed this limit.
    /// Blob v2 payloads live in separate blob files and are not counted, so
    /// this is not a cap on total compaction I/O for datasets with blob
    /// columns.
    /// Defaults to `None` (no limit).
    pub max_source_bytes: Option<u64>,
    /// Controls whether `max_source_fragments`, `max_source_rows`, and
    /// `max_source_bytes` are hard or soft limits.
    ///
    /// Budgets apply to cumulative totals across the tasks selected for one
    /// plan. In [`SourceBudgetMode::Hard`] mode, a task is rejected when adding
    /// it would exceed any budget. In [`SourceBudgetMode::Soft`] mode, the first
    /// task is always admitted. If it exceeds a budget, the plan stops there;
    /// otherwise later tasks use the same cumulative checks as hard mode.
    /// If a task has a source file without a recorded size while a byte budget
    /// is configured, soft mode stops at that task because it cannot be safely
    /// compared with the budget. The task is admitted only when it is first,
    /// preserving the soft-mode progress guarantee. Hard mode reports an error.
    /// Defaults to [`SourceBudgetMode::Hard`].
    #[serde(default)]
    pub source_budget_mode: SourceBudgetMode,
    /// Fragment IDs to exclude from compaction planning.
    ///
    /// Excluded fragments act as boundaries between adjacent compaction candidates,
    /// so fragments on opposite sides of an exclusion are never combined into the
    /// same task. IDs that are duplicated or absent from the dataset are ignored.
    /// Defaults to an empty list.
    #[serde(default)]
    pub excluded_fragment_ids: Vec<u32>,
    /// Maximum number of data overlay files a fragment may carry before it is
    /// fully compacted. When set, any fragment with more than this many overlays
    /// is rewritten into a fresh fragment with its overlays (and deletions)
    /// materialized into the base data, dropping the fragment from any index
    /// left stale by those overlays.
    /// Defaults to `Some(10)`. Set to `Some(0)` to compact every fragment that
    /// carries any overlay, or `None` to disable the overlay-count trigger
    /// entirely.
    pub max_overlays_per_fragment: Option<usize>,
    /// Repack a fragment's columns into fewer data files when it holds them in
    /// more than this many ([`FragmentColumnLayoutStats::live_file_count`]).
    /// Each `add_columns` backfill adds a file per fragment. A repack keeps
    /// rows, fragment ids and index coverage (see
    /// [`CompactionTaskKind::RepackColumns`]) and writes each new file whole,
    /// ignoring `max_bytes_per_file`.
    ///
    /// A fragment over the limit is still left alone when `scope` excludes
    /// repacks, a rewrite task takes it, it is in `excluded_fragment_ids`, the
    /// mode is `ForceBinaryCopy`, it holds a legacy (V1) file, or fewer than
    /// two of its files can be emptied: files holding a blob column, a column
    /// only partly in the fragment, or spilled row lineage stay, as do files
    /// sharing a column with the lineage file. Above a limit of 1, when every
    /// file could go, one is kept if a merge can leave it, the largest if
    /// possible. Repack tasks come after every rewrite task, so the
    /// `max_source_*` budgets reach them only once the rewrites fit.
    ///
    /// Defaults to `None`. When set, must be at least 1. A
    /// [`CompactionScope::RepackColumns`] run needs either this limit or
    /// [`DefaultCompactionPlanner::new_with_reclaim_dead_columns`].
    ///
    /// [`FragmentColumnLayoutStats::live_file_count`]: crate::optimize::FragmentColumnLayoutStats::live_file_count
    #[serde(default)]
    pub max_data_files_per_fragment: Option<usize>,
    /// Reclaim a data file's dead column slots only when the share of the
    /// file's bytes that no live column occupies is at least this ratio.
    ///
    /// The share is measured per data file from its footer, so a dead wide
    /// column can qualify while a dead narrow one does not. Footers are only
    /// read when this option is set and the manifest shows the fragment has
    /// dead slots. A slot is dead when its column was dropped, tombstoned by
    /// `UpdateMode::RewriteColumns`, or left behind by a repack; tombstones
    /// written by `merge_insert` count too.
    ///
    /// Only used together with `reclaim_dead_columns`; setting it without that
    /// option has no effect, so a table that carries the config key can still
    /// run ordinary compactions. `None` (the default) and `0.0` reclaim a file
    /// that has any dead slot, without reading footers.
    pub min_dead_bytes_ratio: Option<f64>,
    /// Which kinds of task this run plans. Defaults to [`CompactionScope::All`].
    #[serde(default)]
    pub scope: CompactionScope,
    /// Exact data file version for compacted output.
    ///
    /// If omitted, use the dataset's default write version without changing it.
    /// The planner resolves release selectors before distributing tasks.
    /// Targets cannot cross the V1/V2 boundary.
    ///
    /// ```
    /// # use lance_table_runtime::optimize::CompactionOptions;
    /// # use lance_file::version::LanceFileVersion;
    /// let options = CompactionOptions {
    ///     data_storage_version: Some(LanceFileVersion::V2_2),
    ///     ..Default::default()
    /// };
    /// ```
    pub data_storage_version: Option<LanceFileVersion>,
    /// Transaction properties to store with this commit.
    ///
    /// These key-value pairs are stored in the transaction file
    /// and can be read later to identify the source of the commit
    /// (e.g., job_id for tracking completed compaction jobs).
    #[serde(skip)]
    pub transaction_properties: Option<Arc<HashMap<String, String>>>,
    /// Internal: cached result of `has_eager_remappable_index` for the
    /// dataset state the plan was computed against. Not meant to be set by
    /// callers; `pub` only because `CompactionOptions` is constructed with
    /// struct literal syntax outside this crate, which requires every field
    /// to be visible even when filled in via `..Default::default()`.
    ///
    /// [`DefaultCompactionPlanner::plan`] fills this in once, and
    /// `rewrite_files` reuses it instead of reloading index metadata for
    /// every task. Left as `None` by any options a caller builds directly
    /// (including via [`Default`]), which makes `rewrite_files` fall back to
    /// loading it itself. `commit_compaction` never reads this: it always
    /// reloads live, since its dataset handle can have moved past the plan's
    /// read version by the time it runs.
    #[doc(hidden)]
    #[serde(default)]
    pub has_eager_remappable_index: Option<bool>,

    /// Minimum number of adjacent `CompactWithNeighbors` fragments required in a
    /// candidate bin before small-fragment compaction triggers (analogous to
    /// HBase `hbase.hstore.compaction.min` and Paimon
    /// `num-sorted-run.compaction-trigger`).
    ///
    /// Bins that contain at least one `CompactItself` fragment (for deletions,
    /// overlays, or dead-column lineage) are always admitted regardless of this
    /// threshold. Defaults to `None` (preserve existing behavior: >= 2).
    #[serde(default)]
    pub min_fragments_to_compact: Option<usize>,
    /// Size-tiered compaction ratio guard (analogous to HBase
    /// `hbase.hstore.compaction.ratio`).
    ///
    /// When set (must be finite and > 0.0, e.g. `1.2`..`2.0`), leading
    /// `CompactWithNeighbors` fragments whose size exceeds
    /// `ratio * sum(remaining_smaller_fragments)` are trimmed from the bin so
    /// already-large L1/L2 fragments are not repeatedly rewritten just to absorb
    /// a small L0 tail. Fragment sizes are compared in bytes when every
    /// fragment in the bin reports a reliable single-file byte size, and
    /// otherwise fall back to row counts across the whole bin so units are
    /// never mixed. This bounds write amplification to size tiers while
    /// keeping `CompactItself` fragments untouched. Defaults to `None`.
    #[serde(default)]
    pub compaction_size_ratio: Option<f32>,
    /// How many bytes to use for buffering column data.
    ///
    /// The budget is divided evenly across columns. The default is 8 MiB per
    /// column.
    /// See [`lance_file::writer::FileWriterOptions::data_cache_bytes`].
    pub data_cache_bytes: Option<u64>,
}

#[allow(deprecated)]
impl Default for CompactionOptions {
    fn default() -> Self {
        Self {
            // Matching defaults for WriteParams
            target_rows_per_fragment: 1024 * 1024,
            max_rows_per_group: 1024,
            materialize_deletions: true,
            materialize_deletions_threshold: 0.1,
            num_threads: None,
            max_bytes_per_file: None,
            min_bytes_per_file: None,
            batch_size: None,
            io_buffer_size: None,
            defer_index_remap: false,
            index_remap_mode: IndexRemapMode::Compact,
            compaction_mode: None,
            enable_binary_copy: false,
            enable_binary_copy_force: false,
            binary_copy_read_batch_bytes: Some(16 * 1024 * 1024),
            max_source_fragments: None,
            max_source_rows: None,
            max_source_bytes: None,
            source_budget_mode: SourceBudgetMode::Hard,
            excluded_fragment_ids: Vec::new(),
            max_overlays_per_fragment: Some(10),
            max_data_files_per_fragment: None,
            min_dead_bytes_ratio: None,
            scope: CompactionScope::All,
            data_storage_version: None,
            transaction_properties: None,
            has_eager_remappable_index: None,
            min_fragments_to_compact: None,
            compaction_size_ratio: None,
            data_cache_bytes: None,
        }
    }
}

/// Config key prefix for compaction options stored in the dataset manifest.
pub const COMPACTION_CONFIG_PREFIX: &str = "lance.compaction.";

#[allow(deprecated)]
impl CompactionOptions {
    /// Create [`CompactionOptions`] by starting with defaults and applying any
    /// overrides found in the dataset manifest config.
    ///
    /// Config keys are prefixed with `lance.compaction.` and map to fields:
    /// - `lance.compaction.target_rows_per_fragment`
    /// - `lance.compaction.max_rows_per_group`
    /// - `lance.compaction.max_bytes_per_file`
    /// - `lance.compaction.min_bytes_per_file`
    /// - `lance.compaction.materialize_deletions`
    /// - `lance.compaction.materialize_deletions_threshold`
    /// - `lance.compaction.defer_index_remap`
    /// - `lance.compaction.index_remap_mode`
    /// - `lance.compaction.batch_size`
    /// - `lance.compaction.io_buffer_size`
    /// - `lance.compaction.compaction_mode`
    /// - `lance.compaction.binary_copy_read_batch_bytes`
    /// - `lance.compaction.max_source_fragments`
    /// - `lance.compaction.max_source_rows`
    /// - `lance.compaction.max_source_bytes`
    /// - `lance.compaction.source_budget_mode`
    /// - `lance.compaction.max_overlays_per_fragment`
    /// - `lance.compaction.max_data_files_per_fragment`
    /// - `lance.compaction.min_dead_bytes_ratio`
    /// - `lance.compaction.data_storage_version`
    pub fn from_dataset_config(config: &HashMap<String, String>) -> Result<Self> {
        let mut opts = Self::default();
        opts.apply_dataset_config(config)?;
        Ok(opts)
    }

    /// Apply overrides from the dataset manifest config to this options struct.
    ///
    /// Only fields with corresponding config keys are modified; other fields
    /// retain their current values.
    pub fn apply_dataset_config(&mut self, config: &HashMap<String, String>) -> Result<()> {
        for (key, value) in config {
            let Some(field) = key.strip_prefix(COMPACTION_CONFIG_PREFIX) else {
                continue;
            };
            match field {
                "target_rows_per_fragment" => {
                    self.target_rows_per_fragment = value.parse().map_err(|_| {
                        Error::invalid_input(format!(
                            "Invalid value for {}: '{}' (expected a non-negative integer)",
                            key, value
                        ))
                    })?;
                }
                "max_rows_per_group" => {
                    self.max_rows_per_group = value.parse().map_err(|_| {
                        Error::invalid_input(format!(
                            "Invalid value for {}: '{}' (expected a non-negative integer)",
                            key, value
                        ))
                    })?;
                }
                "max_bytes_per_file" => {
                    self.max_bytes_per_file = Some(value.parse().map_err(|_| {
                        Error::invalid_input(format!(
                            "Invalid value for {}: '{}' (expected a non-negative integer)",
                            key, value
                        ))
                    })?);
                }
                "min_bytes_per_file" => {
                    self.min_bytes_per_file = Some(value.parse().map_err(|_| {
                        Error::invalid_input(format!(
                            "Invalid value for {}: '{}' (expected a positive integer)",
                            key, value
                        ))
                    })?);
                }
                "materialize_deletions" => {
                    self.materialize_deletions = match value.to_lowercase().as_str() {
                        "true" => true,
                        "false" => false,
                        _ => {
                            return Err(Error::invalid_input(format!(
                                "Invalid value for {}: '{}' (expected 'true' or 'false')",
                                key, value
                            )));
                        }
                    };
                }
                "materialize_deletions_threshold" => {
                    self.materialize_deletions_threshold = value.parse().map_err(|_| {
                        Error::invalid_input(format!(
                            "Invalid value for {}: '{}' (expected a float between 0.0 and 1.0)",
                            key, value
                        ))
                    })?;
                }
                "defer_index_remap" => {
                    self.defer_index_remap = match value.to_lowercase().as_str() {
                        "true" => true,
                        "false" => false,
                        _ => {
                            return Err(Error::invalid_input(format!(
                                "Invalid value for {}: '{}' (expected 'true' or 'false')",
                                key, value
                            )));
                        }
                    };
                }
                "index_remap_mode" => {
                    self.index_remap_mode = IndexRemapMode::try_from(value.as_str())?;
                }
                "batch_size" => {
                    self.batch_size = Some(value.parse().map_err(|_| {
                        Error::invalid_input(format!(
                            "Invalid value for {}: '{}' (expected a non-negative integer)",
                            key, value
                        ))
                    })?);
                }
                "io_buffer_size" => {
                    self.io_buffer_size = Some(value.parse().map_err(|_| {
                        Error::invalid_input(format!(
                            "Invalid value for {}: '{}' (expected a non-negative integer)",
                            key, value
                        ))
                    })?);
                }
                "compaction_mode" => {
                    self.compaction_mode = Some(CompactionMode::try_from(value.as_str())?);
                }
                "data_storage_version" => {
                    self.data_storage_version = Some(value.parse().map_err(|error| {
                        Error::invalid_input(format!(
                            "Invalid value for {}: '{}': {}",
                            key, value, error
                        ))
                    })?);
                }
                "binary_copy_read_batch_bytes" => {
                    self.binary_copy_read_batch_bytes = Some(value.parse().map_err(|_| {
                        Error::invalid_input(format!(
                            "Invalid value for {}: '{}' (expected a non-negative integer)",
                            key, value
                        ))
                    })?);
                }
                "max_source_fragments" => {
                    self.max_source_fragments = Some(value.parse().map_err(|_| {
                        Error::invalid_input(format!(
                            "Invalid value for {}: '{}' (expected a non-negative integer)",
                            key, value
                        ))
                    })?);
                }
                "max_source_rows" => {
                    self.max_source_rows = Some(value.parse().map_err(|_| {
                        Error::invalid_input(format!(
                            "Invalid value for {}: '{}' (expected a non-negative integer)",
                            key, value
                        ))
                    })?);
                }
                "max_source_bytes" => {
                    self.max_source_bytes = Some(value.parse().map_err(|_| {
                        Error::invalid_input(format!(
                            "Invalid value for {}: '{}' (expected a non-negative integer)",
                            key, value
                        ))
                    })?);
                }
                "source_budget_mode" => {
                    self.source_budget_mode = SourceBudgetMode::try_from(value.as_str())?;
                }
                "max_overlays_per_fragment" => {
                    // The default is `Some(10)`, so an explicit "none" is the only
                    // way to disable the trigger through the manifest config.
                    self.max_overlays_per_fragment = match value.to_ascii_lowercase().as_str() {
                        "none" => None,
                        _ => Some(value.parse().map_err(|_| {
                            Error::invalid_input(format!(
                                "Invalid value for {}: '{}' (expected a non-negative integer or 'none')",
                                key, value
                            ))
                        })?),
                    };
                }
                "max_data_files_per_fragment" => {
                    self.max_data_files_per_fragment = Some(value.parse().map_err(|_| {
                        Error::invalid_input(format!(
                            "Invalid value for {}: '{}' (expected a positive integer)",
                            key, value
                        ))
                    })?);
                }
                "min_dead_bytes_ratio" => {
                    self.min_dead_bytes_ratio = Some(value.parse().map_err(|_| {
                        Error::invalid_input(format!(
                            "Invalid value for {}: '{}' (expected a float between 0.0 and 1.0)",
                            key, value
                        ))
                    })?);
                }
                "min_fragments_to_compact" => {
                    self.min_fragments_to_compact = Some(value.parse().map_err(|_| {
                        Error::invalid_input(format!(
                            "Invalid value for {}: '{}' (expected an integer >= 2)",
                            key, value
                        ))
                    })?);
                }
                "compaction_size_ratio" => {
                    self.compaction_size_ratio = Some(value.parse().map_err(|_| {
                        Error::invalid_input(format!(
                            "Invalid value for {}: '{}' (expected a positive float)",
                            key, value
                        ))
                    })?);
                }
                _ => {
                    warn!("Ignoring unknown compaction config key: {}", key);
                }
            }
        }
        Ok(())
    }

    pub fn validate(&mut self) -> Result<()> {
        self.validate_for_planning(false)
    }

    fn validate_for_planning(&mut self, reclaim_dead_columns: bool) -> Result<()> {
        let max_bytes = self
            .max_bytes_per_file
            .unwrap_or_else(|| WriteParams::default().max_bytes_per_file);
        if let Some(min_bytes) = self.min_bytes_per_file
            && (min_bytes == 0 || min_bytes > max_bytes)
        {
            return Err(Error::invalid_input(format!(
                "CompactionOptions::min_bytes_per_file must be greater than 0 and at most max_bytes_per_file ({max_bytes}), got {min_bytes}"
            )));
        }

        // If threshold is 100%, same as turning off deletion materialization.
        if self.materialize_deletions && self.materialize_deletions_threshold >= 1.0 {
            self.materialize_deletions = false;
        }

        if self.max_data_files_per_fragment == Some(0) {
            return Err(Error::invalid_input(
                "CompactionOptions::max_data_files_per_fragment must be at least 1 \
                 (use None for no limit)",
            ));
        }

        if let Some(min_frags) = self.min_fragments_to_compact
            && min_frags < 2
        {
            return Err(Error::invalid_input(format!(
                "CompactionOptions::min_fragments_to_compact must be at least 2, got {min_frags}"
            )));
        }

        if let Some(ratio) = self.compaction_size_ratio
            && (!ratio.is_finite() || ratio <= 0.0)
        {
            return Err(Error::invalid_input(format!(
                "CompactionOptions::compaction_size_ratio must be finite and > 0.0, got {ratio}"
            )));
        }
        // The table config key is read for every compaction, including ones
        // that do not reclaim. When reclamation is off the ratio is ignored, so
        // a bad value must not make those runs fail.
        if reclaim_dead_columns
            && let Some(ratio) = self.min_dead_bytes_ratio
            && (!ratio.is_finite() || !(0.0..=1.0).contains(&ratio))
        {
            return Err(Error::invalid_input(format!(
                "CompactionOptions::min_dead_bytes_ratio must be a finite ratio between \
                 0.0 and 1.0, got {ratio}"
            )));
        }
        if reclaim_dead_columns {
            if self.scope == CompactionScope::RewriteFragments {
                return Err(Error::invalid_input(
                    "reclaim_dead_columns cannot be used with scope=rewrite_fragments",
                ));
            }
            if self.compaction_mode() == CompactionMode::ForceBinaryCopy {
                return Err(Error::invalid_input(
                    "reclaim_dead_columns cannot be used with compaction_mode=force_binary_copy",
                ));
            }
        }
        if self.scope == CompactionScope::RepackColumns {
            if self.max_data_files_per_fragment.is_none() && !reclaim_dead_columns {
                return Err(Error::invalid_input(
                    "CompactionOptions::scope is RepackColumns but \
                     max_data_files_per_fragment is not set, so no repack would be planned",
                ));
            }
            if matches!(self.compaction_mode(), CompactionMode::ForceBinaryCopy) {
                return Err(Error::invalid_input(
                    "CompactionOptions::scope is RepackColumns but compaction_mode is \
                     ForceBinaryCopy, which does not reencode, and a repack does",
                ));
            }
        }

        for (name, value) in [
            (
                "max_source_fragments",
                self.max_source_fragments.map(|v| v as u64),
            ),
            ("max_source_rows", self.max_source_rows.map(|v| v as u64)),
            ("max_source_bytes", self.max_source_bytes),
        ] {
            if value == Some(0) {
                return Err(Error::invalid_input(format!(
                    "CompactionOptions::{} must be greater than 0 (use None for no limit)",
                    name
                )));
            }
        }
        Ok(())
    }

    /// Returns the effective [`CompactionMode`], preferring the new
    /// `compaction_mode` field and falling back to the deprecated boolean
    /// fields for backwards compatibility.
    pub fn compaction_mode(&self) -> CompactionMode {
        if let Some(mode) = self.compaction_mode {
            return mode;
        }
        // Fall back to deprecated booleans
        match (self.enable_binary_copy, self.enable_binary_copy_force) {
            (true, true) => CompactionMode::ForceBinaryCopy,
            (true, false) => CompactionMode::TryBinaryCopy,
            _ => CompactionMode::Reencode,
        }
    }

    /// Set transaction properties to store in the commit manifest.
    pub fn transaction_properties(mut self, properties: HashMap<String, String>) -> Self {
        self.transaction_properties = Some(Arc::new(properties));
        self
    }

    pub(super) fn write_version(&self, dataset: &Table) -> ConcreteFileVersion {
        self.data_storage_version
            .map(LanceFileVersion::resolve)
            .unwrap_or_else(|| dataset.manifest.data_storage_format.lance_file_format())
    }

    pub(super) fn file_writer_options(&self) -> FileWriterOptions {
        FileWriterOptions {
            data_cache_bytes: self.data_cache_bytes,
            ..Default::default()
        }
    }
}

/// A plan for what groups of fragments to compact.
///
/// See [plan_compaction()] for more details.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CompactionPlan {
    pub tasks: Vec<TaskData>,
    pub read_version: u64,
    pub options: CompactionOptions,
}

/// A grouped compaction plan with an optional registered output base for each task.
///
/// Build it with [`DefaultCompactionPlanner::plan_groups_with_output_bases_and_hooks`].
/// The plan uses its own JSON representation so an ordinary [`CompactionPlan`]
/// reader cannot lose the output destinations during deserialization.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CompactionPlanWithOutputBases {
    pub(super) tasks_with_output_bases: Vec<(TaskData, Option<u32>)>,
    pub(super) read_version: u64,
    pub(super) options: CompactionOptions,
}

/// A source limit that stopped admission of further tasks.
///
/// Several limits can apply to the same task. See
/// [`SourceBudgetSummary::limiting_budgets`] and the example on
/// [`DefaultCompactionPlanner::plan_with_budget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SourceBudgetLimit {
    /// The admitted prefix plus the next task exceeds
    /// [`CompactionOptions::max_source_fragments`].
    Fragments,
    /// The admitted prefix plus the next task exceeds
    /// [`CompactionOptions::max_source_rows`].
    Rows,
    /// The admitted prefix plus the next task exceeds
    /// [`CompactionOptions::max_source_bytes`], or its size is unknown in soft mode.
    Bytes,
}

/// Source work selected by a compaction plan's run budgets.
///
/// The next-task fields describe the first task held back, and
/// [`Self::limiting_budgets`] identifies limits it would exceed when added
/// to the selected prefix, or a byte limit stopped soft-mode admission because
/// a source size was unknown. If no tasks were selected, the task's requirements
/// give the minimum values for the limiting budgets. For a nonempty plan,
/// account for the selected prefix as well. Bytes are measured only when
/// [`CompactionOptions::max_source_bytes`] is configured.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SourceBudgetSummary {
    /// Number of eligible tasks before applying the run budgets.
    pub candidate_tasks: usize,
    /// Number of tasks admitted into this plan.
    pub selected_tasks: usize,
    /// Live source rows admitted into this plan.
    pub selected_source_rows: usize,
    /// Source fragments admitted into this plan.
    pub selected_source_fragments: usize,
    /// Admitted source data and overlay bytes, using the same accounting as
    /// [`CompactionOptions::max_source_bytes`]. `None` when that limit is unset;
    /// also `None` if soft mode admits a task with unknown sizes. An empty plan
    /// with a byte limit reports `Some(0)`.
    pub selected_source_bytes: Option<u64>,
    /// Live source rows in the first task excluded by a budget.
    pub next_task_source_rows: Option<usize>,
    /// Source fragments in the first task excluded by a budget.
    pub next_task_source_fragments: Option<usize>,
    /// Source bytes in the first excluded task, using the same accounting as
    /// [`Self::selected_source_bytes`]. `None` when
    /// no task was excluded, [`CompactionOptions::max_source_bytes`] is unset,
    /// grouped fragment admission encounters unrecorded sizes, or soft mode stops
    /// after admitting an oversized or unmeasurable first task.
    pub next_task_source_bytes: Option<u64>,
    /// Configured limits that stopped admission, including unknown bytes in
    /// soft mode. Empty when every candidate was admitted.
    /// Grouped fragment admission preserves its early cutoff: if that task's
    /// byte sizes are unrecorded, only its fragment and row limits can be reported.
    pub limiting_budgets: Vec<SourceBudgetLimit>,
}

impl SourceBudgetSummary {
    /// Whether a source budget left eligible work out of this plan.
    ///
    /// ```
    /// use lance_table_runtime::optimize::SourceBudgetSummary;
    /// assert!(!SourceBudgetSummary::default().budget_exhausted());
    /// ```
    pub fn budget_exhausted(&self) -> bool {
        self.selected_tasks < self.candidate_tasks
    }

    /// Whether eligible work exists but the first task cannot fit the budgets.
    ///
    /// ```
    /// use lance_table_runtime::optimize::SourceBudgetSummary;
    /// assert!(!SourceBudgetSummary::default().is_blocked());
    /// ```
    pub fn is_blocked(&self) -> bool {
        self.selected_tasks == 0 && self.budget_exhausted()
    }
}

/// A compaction plan together with its source-budget admission outcome.
///
/// Obtained from [`DefaultCompactionPlanner::plan_with_budget`]. The ordinary
/// [`CompactionPlan`] remains unchanged for existing callers and serialized plans.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CompactionPlanningResult {
    /// The tasks admitted under the configured source-budget mode.
    pub plan: CompactionPlan,
    /// Admitted work and the first task that could not fit.
    pub source_budget: SourceBudgetSummary,
}

/// A grouped plan with output bases and its source-budget admission outcome.
///
/// See [`DefaultCompactionPlanner::plan_groups_with_output_bases_and_hooks`]
/// for an example of planning and inspecting the result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CompactionPlanningResultWithOutputBases {
    /// The admitted tasks and their output destinations.
    pub plan: CompactionPlanWithOutputBases,
    /// Admitted work and the first task that could not fit.
    pub source_budget: SourceBudgetSummary,
}

/// A single group of fragments to compact, which is a view into the compaction
/// plan. We keep the `replace_range` indices so we can map the result of the
/// compact back to the fragments it replaces.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskData {
    /// The fragments to compact.
    pub fragments: Vec<Fragment>,
    /// What the task does with them. Absent in a task serialized before
    /// repacking existed, which rewrote its fragments. A worker built before
    /// then ignores the field and rewrites a repack task's fragment instead.
    #[serde(default)]
    pub kind: CompactionTaskKind,
    /// `Fragment::clustering_id` of every output fragment, chosen by the
    /// planner. `None`, the outputs carry no definition, whatever the inputs
    /// carried: Lance does not infer it from the inputs, since a compaction
    /// may span fragments of different clusterings. The commit refuses an id
    /// whose definition the landing manifest does not hold. Independent of
    /// `output_metadata`: metadata needs no definition.
    ///
    /// Serialized tasks stay readable in both directions, but the output
    /// properties are honoured only by a worker that knows the fields: a
    /// worker built before them rewrites unlabelled outputs with empty
    /// metadata. A planner that hands such tasks to other processes must ensure
    /// every Rust or Java worker preserves both output properties.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_clustering_id: Option<u32>,
    /// `Fragment::metadata` of every output fragment, replacing whatever the
    /// writer set; never copied from the inputs. Opaque to Lance. Empty, the
    /// outputs carry no metadata.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub output_metadata: HashMap<String, String>,
}

impl TaskData {
    /// A task that rewrites `fragments` into new fragments.
    pub fn rewrite_fragments(fragments: Vec<Fragment>) -> Self {
        Self {
            fragments,
            kind: CompactionTaskKind::RewriteFragments,
            output_clustering_id: None,
            output_metadata: HashMap::new(),
        }
    }

    /// A task that writes `fragment`'s columns into new files, one per entry of
    /// `files` (the top-level field ids that file holds), without moving its
    /// rows.
    pub fn repack_columns(fragment: Fragment, files: Vec<Vec<i32>>) -> Self {
        Self {
            fragments: vec![fragment],
            kind: CompactionTaskKind::RepackColumns { files },
            output_clustering_id: None,
            output_metadata: HashMap::new(),
        }
    }
}

/// What a compaction task does.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompactionTaskKind {
    /// Rewrite the task's fragments into new fragments, merging small ones,
    /// dropping deleted rows and materializing overlays. Moves rows, so
    /// indices covering the fragments have to follow them (see
    /// [`CompactionOptions::defer_index_remap`]).
    #[default]
    RewriteFragments,
    /// Rewrite some columns of the task's one fragment into new data files,
    /// leaving the fragment id, rows, deletions, overlays and index coverage
    /// as they are. Each entry of `files` is one new file, given as the field
    /// ids of the top-level columns it holds. The files the columns leave
    /// keep their other columns; a file then left with no schema column and
    /// no spilled row lineage is dropped.
    RepackColumns { files: Vec<Vec<i32>> },
}

/// Which kinds of task a compaction plans.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompactionScope {
    /// Rewrite the fragments that need it and repack the columns of the
    /// others.
    #[default]
    All,
    /// Only rewrite fragments.
    RewriteFragments,
    /// Only repack columns based on the file count or opt-in dead-column reclamation.
    RepackColumns,
}

impl TryFrom<&str> for CompactionScope {
    type Error = Error;

    fn try_from(value: &str) -> std::result::Result<Self, Self::Error> {
        match value.to_lowercase().as_str() {
            "all" => Ok(Self::All),
            "rewrite_fragments" => Ok(Self::RewriteFragments),
            "repack_columns" => Ok(Self::RepackColumns),
            _ => Err(Error::invalid_input(format!(
                "Invalid compaction scope \"{}\". Valid values: \"all\", \"rewrite_fragments\", \"repack_columns\"",
                value
            ))),
        }
    }
}

impl CompactionPlan {
    fn new(read_version: u64, options: CompactionOptions) -> Self {
        Self {
            tasks: Vec::new(),
            read_version,
            options,
        }
    }

    fn extend_tasks(&mut self, tasks: impl IntoIterator<Item = TaskData>) {
        self.tasks.extend(tasks);
    }
}

/// Trait for implementing custom compaction planning strategies.
///
/// This trait allows users to define their own compaction strategies by implementing
/// the `plan` method. The default implementation is provided by [`DefaultCompactionPlanner`].
#[lance_derive::async_trait]
pub trait CompactionPlanner: Send + Sync {
    /// Build compaction plan.
    ///
    /// This method analyzes the dataset's fragments and generates a [`CompactionPlan`]
    /// containing a list of compaction tasks to execute.
    ///
    /// # Arguments
    ///
    /// * `dataset` - Reference to the dataset to be compacted
    async fn plan(&self, dataset: &Table) -> Result<CompactionPlan>;
}

/// Formulate a plan to compact the files in a dataset
///
/// The compaction plan will contain a list of tasks to execute. Each task
/// will contain approximately `target_rows_per_fragment` rows and will be
/// rewriting fragments that are adjacent in the dataset's fragment list. Some
/// tasks may contain a single fragment when that fragment has deletions that
/// are being materialized and doesn't have any neighbors that need to be
/// compacted.
///
/// Fragments no rewrite task takes are then checked for a column repack
/// against [`Table::column_layout_stats`], one task per fragment.
#[derive(Debug, Clone, Default)]
pub struct DefaultCompactionPlanner {
    options: CompactionOptions,
    excluded_fragment_ids: RoaringBitmap,
    can_replace_vector_segments: bool,
    reclaim_dead_columns: bool,
}

impl DefaultCompactionPlanner {
    pub fn new(options: CompactionOptions) -> Result<Self> {
        Self::with_repack_policy(options, false)
    }

    /// Enable reclamation of dead columns in one eligible V2 data file per
    /// fragment. Whole-fragment rewrites take precedence, and the normal
    /// exclusions and source budgets apply.
    ///
    /// ```
    /// # use lance_table_runtime::optimize::{CompactionOptions, CompactionScope, DefaultCompactionPlanner};
    /// let planner = DefaultCompactionPlanner::new_with_reclaim_dead_columns(CompactionOptions {
    ///     scope: CompactionScope::RepackColumns,
    ///     ..Default::default()
    /// })?;
    /// # let _ = planner;
    /// # Ok::<(), lance_core::Error>(())
    /// ```
    pub fn new_with_reclaim_dead_columns(options: CompactionOptions) -> Result<Self> {
        Self::with_repack_policy(options, true)
    }

    fn with_repack_policy(
        mut options: CompactionOptions,
        reclaim_dead_columns: bool,
    ) -> Result<Self> {
        options.validate_for_planning(reclaim_dead_columns)?;
        if !reclaim_dead_columns {
            // The table config key is read for every compaction. When
            // reclamation is off the ratio is ignored; drop it here so it
            // cannot leak into a serialized plan.
            options.min_dead_bytes_ratio = None;
        }
        let excluded_fragment_ids = options.excluded_fragment_ids.iter().copied().collect();
        Ok(Self {
            options,
            excluded_fragment_ids,
            can_replace_vector_segments: false,
            reclaim_dead_columns,
        })
    }

    /// Allow a planning hook to group compatible segments when the selected
    /// compaction remapper can atomically replace them.
    pub fn with_vector_segment_replacement(mut self, supported: bool) -> Self {
        self.can_replace_vector_segments = supported;
        self
    }
}

impl DefaultCompactionPlanner {
    /// Why one fragment is a compaction candidate, if it is: the same rule for
    /// ordinary planning and for caller-chosen groups.
    #[doc(hidden)]
    pub fn candidacy_of(
        &self,
        fragment: &Fragment,
        metrics: &FragmentMetrics,
        schema_field_ids: &HashSet<i32>,
        is_binary_copy_only: bool,
    ) -> Option<CompactionCandidacy> {
        let over_overlay_limit = self
            .options
            .max_overlays_per_fragment
            .is_some_and(|max| fragment.overlays.len() > max);
        if over_overlay_limit {
            // Too many overlays: fully compact this fragment on its own,
            // regardless of its size or deletion count.
            Some(CompactionCandidacy::CompactItself)
        } else if !is_binary_copy_only
            && pins_dead_user_columns_for_lineage(fragment, schema_field_ids)
        {
            // Only a rewrite moves the row lineage out of a file whose user
            // columns are all gone and lets the file go.
            Some(CompactionCandidacy::CompactItself)
        } else if self.options.materialize_deletions
            && metrics.deletion_percentage() > self.options.materialize_deletions_threshold
        {
            Some(CompactionCandidacy::CompactItself)
        } else if metrics.physical_rows < self.options.target_rows_per_fragment {
            let min_bytes_per_file = self.options.min_bytes_per_file.map_or_else(
                || {
                    let max_bytes_per_file = self
                        .options
                        .max_bytes_per_file
                        .unwrap_or_else(|| WriteParams::default().max_bytes_per_file);

                    (max_bytes_per_file as u128 * DEFAULT_MIN_FILE_SIZE_PERCENT).div_ceil(100)
                        as u64
                },
                |bytes| bytes as u64,
            );
            // Worth compacting only with neighbors, to make a larger fragment.
            fragment_file_bytes(fragment, schema_field_ids)
                .is_none_or(|bytes| bytes < min_bytes_per_file)
                .then_some(CompactionCandidacy::CompactWithNeighbors)
        } else {
            None
        }
    }
}

/// A caller-chosen set of fragments allowed to compact together, and only
/// together, with the properties their outputs carry. A group is a boundary,
/// not an order to rewrite every member: Lance applies its ordinary candidacy
/// inside the group and leaves the rest untouched.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactionGroup {
    /// The group's fragments, in ascending id order.
    pub fragments: Vec<Fragment>,
    /// [`TaskData::output_clustering_id`] of every task of the group.
    pub output_clustering_id: Option<u32>,
    /// [`TaskData::output_metadata`] of every task of the group.
    pub output_metadata: HashMap<String, String>,
}

impl DefaultCompactionPlanner {
    /// Plan the compaction of explicitly chosen, mutually disjoint fragment
    /// groups, which need not be adjacent in the manifest. Lance interprets
    /// nothing about why fragments were grouped: the caller chooses the groups
    /// and the output properties, Lance selects and binds the work.
    ///
    /// Inside a group the ordinary rules apply, through the same code as
    /// [`CompactionPlanner::plan`]: a fragment under the target compacts with
    /// its group, one over the target is left alone unless deletions, overlays
    /// or dead columns call for rewriting it by itself, candidates are split at
    /// index boundaries and by output size, and a lone fragment that would
    /// only gain from neighbours is not rewritten. Several small fragments of
    /// one group compact together even when their total stays under the
    /// target. Inputs of different groups are never mixed.
    ///
    /// Outputs replace exactly the selected sources; every other fragment
    /// keeps its id, files and metadata, and the outputs take fresh ids at the
    /// end of the manifest, as any compaction does on this version.
    ///
    /// Refused before anything is written: an empty group, a group out of
    /// ascending id order, a fragment absent from the dataset, named by two
    /// groups, or excluded by [`CompactionOptions::excluded_fragment_ids`].
    /// A member covered by an index this build cannot read is held back
    /// instead of refusing the plan: no metric of it is read, it is left out of
    /// every task, one log line names a bounded sample of the held ids, and
    /// the rest of its group and every other group still plan.
    /// `max_source_fragments`, `max_source_rows` and `max_source_bytes` bound
    /// the selected tasks, in group order. Only rewrites are planned: `scope`
    /// and `max_data_files_per_fragment` are not consulted.
    pub async fn plan_groups(
        &self,
        dataset: &Table,
        groups: Vec<CompactionGroup>,
    ) -> Result<CompactionPlan> {
        Ok(self.plan_groups_with_budget(dataset, groups).await?.plan)
    }

    /// Plan caller-supplied groups and report work held back by source budgets.
    ///
    /// Group ordering, output labels, and selected-source validation follow
    /// [`Self::plan_groups`]. Candidate counts include tasks excluded by its
    /// early fragment cutoff. Missing byte sizes in a task already excluded
    /// by that cutoff leave its byte requirement unknown instead of rejecting
    /// the selected prefix.
    ///
    /// ```
    /// # use lance_core::Result;
    /// # use lance_table_runtime::Table;
    /// # use lance_table_runtime::optimize::{CompactionGroup, CompactionOptions, DefaultCompactionPlanner};
    /// # async fn plan(dataset: &Table, groups: Vec<CompactionGroup>) -> Result<()> {
    /// let result = DefaultCompactionPlanner::new(CompactionOptions {
    ///     max_source_rows: Some(5_000_000), ..Default::default()
    /// })?.plan_groups_with_budget(dataset, groups).await?;
    /// let has_more_work = result.source_budget.budget_exhausted();
    /// # let _ = has_more_work;
    /// # Ok(()) }
    /// ```
    pub async fn plan_groups_with_budget(
        &self,
        dataset: &Table,
        groups: Vec<CompactionGroup>,
    ) -> Result<CompactionPlanningResult> {
        self.plan_groups_with_budget_and_hooks(dataset, groups, &CompactionHooks::default())
            .await
    }

    /// Plan explicit groups with optional registered output base IDs and index bindings.
    ///
    /// Each `Some(base_id)` names a registered non-primary base for that group's
    /// V2 rewrite outputs. `None` writes to the primary base. Targeted rewrites
    /// re-encode data, including in `TryBinaryCopy` mode. They require a schema
    /// without Blob v2 columns and a mode other than `ForceBinaryCopy`.
    ///
    /// The result uses the same grouping and source-budget rules as
    /// [`Self::plan_groups_with_budget_and_hooks`].
    ///
    /// ```
    /// # use lance_core::Result;
    /// # use lance_table_runtime::Table;
    /// # use lance_table_runtime::optimize::{CompactionGroup, CompactionHooks, CompactionOptions, DefaultCompactionPlanner};
    /// # async fn plan(dataset: &Table, group: CompactionGroup, base_id: u32) -> Result<()> {
    /// let planner = DefaultCompactionPlanner::new(CompactionOptions::default())?;
    /// let result = planner.plan_groups_with_output_bases_and_hooks(
    ///     dataset, vec![(group, Some(base_id))], &CompactionHooks::default(),
    /// ).await?;
    /// let plan = result.plan;
    /// # let _ = plan;
    /// # Ok(()) }
    /// ```
    pub async fn plan_groups_with_output_bases_and_hooks(
        &self,
        dataset: &Table,
        groups: Vec<(CompactionGroup, Option<u32>)>,
        hooks: &CompactionHooks<'_>,
    ) -> Result<CompactionPlanningResultWithOutputBases> {
        let mut output_bases = HashMap::new();
        let mut fragment_groups = Vec::with_capacity(groups.len());
        for (group, output_base_id) in groups {
            if let Some(base_id) = output_base_id {
                validate_rewrite_output_base(dataset, &self.options, base_id)?;
                output_bases.extend(
                    group
                        .fragments
                        .iter()
                        .map(|fragment| (fragment.id, base_id)),
                );
            }
            fragment_groups.push(group);
        }
        let result = self
            .plan_groups_with_budget_and_hooks(dataset, fragment_groups, hooks)
            .await?;
        let CompactionPlan {
            tasks,
            read_version,
            options,
        } = result.plan;
        // The planner checks disjoint groups and only places fragments from one
        // group in a task, even when it splits a group or applies source budgets.
        let tasks_with_output_bases = tasks
            .into_iter()
            .map(|task| {
                let output_base_id = task
                    .fragments
                    .first()
                    .and_then(|fragment| output_bases.get(&fragment.id).copied());
                (task, output_base_id)
            })
            .collect();
        Ok(CompactionPlanningResultWithOutputBases {
            plan: CompactionPlanWithOutputBases {
                tasks_with_output_bases,
                read_version,
                options,
            },
            source_budget: result.source_budget,
        })
    }

    /// Plan explicit groups using the caller's index bindings.
    pub async fn plan_groups_with_budget_and_hooks(
        &self,
        dataset: &Table,
        groups: Vec<CompactionGroup>,
        hooks: &CompactionHooks<'_>,
    ) -> Result<CompactionPlanningResult> {
        let write_version = self.options.write_version(dataset);
        validate_write_version(
            dataset.manifest.data_storage_format.lance_file_format(),
            write_version,
        )?;
        if self.options.defer_index_remap && dataset.manifest.uses_stable_row_ids() {
            ensure_frag_reuse_recording_allowed(dataset, hooks).await?;
        }
        let eager_remap_capable =
            if !self.options.defer_index_remap && dataset.manifest.uses_stable_row_ids() {
                Some(needs_row_addrs(dataset, hooks).await?)
            } else {
                None
            };
        if !self.options.defer_index_remap
            && (!dataset.manifest.uses_stable_row_ids() || eager_remap_capable == Some(true))
        {
            reject_eager_remap_over_undrained_fri(dataset).await?;
        }

        // The manifest's own copy of each fragment is what gets planned, so a
        // caller's stale listing cannot carry outdated files or counts.
        let present: HashMap<u64, FileFragment> = dataset
            .load_file_fragments()
            .await?
            .into_iter()
            .map(|fragment| (fragment.id() as u64, fragment))
            .collect();
        let mut named = HashSet::new();
        for group in &groups {
            if group.fragments.is_empty() {
                return Err(Error::invalid_input(
                    "a compaction group must name at least one fragment",
                ));
            }
            if let Some(pair) = group
                .fragments
                .windows(2)
                .find(|pair| pair[0].id >= pair[1].id)
            {
                return Err(Error::invalid_input(format!(
                    "a compaction group's fragments must be in ascending id order: fragment {} precedes fragment {}",
                    pair[0].id, pair[1].id
                )));
            }
            for fragment in &group.fragments {
                if !present.contains_key(&fragment.id) {
                    return Err(Error::invalid_input(format!(
                        "compaction group names fragment {}, which is not in the dataset",
                        fragment.id
                    )));
                }
                if u32::try_from(fragment.id)
                    .is_ok_and(|id| self.excluded_fragment_ids.contains(id))
                {
                    return Err(Error::invalid_input(format!(
                        "compaction group names fragment {}, which is excluded from compaction",
                        fragment.id
                    )));
                }
                if !named.insert(fragment.id) {
                    return Err(Error::invalid_input(format!(
                        "fragment {} is named by more than one compaction group",
                        fragment.id
                    )));
                }
            }
        }
        // A fragment covered by an index this build cannot read is held out of
        // every group before binning, for the reason ordinary planning folds
        // that coverage into its exclusions: the index is left addressing the
        // rows it already addresses, and the other members of the same group
        // and of every other group still plan. Group boundaries are untouched.
        let unreadable_coverage = if !self.options.defer_index_remap {
            unremappable_index_coverage(dataset, hooks, false).await?
        } else {
            Vec::new()
        };
        let held_back =
            unreadable_coverage
                .iter()
                .fold(RoaringBitmap::new(), |mut covered, (_, fragments)| {
                    covered |= fragments;
                    covered
                });
        // Otherwise a group that plans nothing looks like a group with nothing
        // to do. One summary line per plan, over the requested fragments only:
        // coverage of fragments no group named changes nothing here. The ids
        // are sampled, so coverage of an arbitrarily wide index cannot turn one
        // plan into an unbounded line; which group and which index held each
        // one is a debug detail.
        let held: BTreeSet<u64> = groups
            .iter()
            .flat_map(|group| group.fragments.iter().map(|fragment| fragment.id))
            .filter(|id| u32::try_from(*id).is_ok_and(|id| held_back.contains(id)))
            .collect();
        if !held.is_empty() {
            log::info!(
                "holding {} of this plan's {} requested fragment(s) back from compaction, \
                 including {}: they are covered by an index this build cannot read, and so \
                 cannot be remapped here",
                held.len(),
                named.len(),
                describe_held(&held),
            );
            if log::log_enabled!(log::Level::Debug) {
                for (group_index, group) in groups.iter().enumerate() {
                    for (index, covered) in &unreadable_coverage {
                        let held_here: BTreeSet<u64> = group
                            .fragments
                            .iter()
                            .map(|fragment| fragment.id)
                            .filter(|id| u32::try_from(*id).is_ok_and(|id| covered.contains(id)))
                            .collect();
                        if !held_here.is_empty() {
                            log::debug!(
                                "compaction group {} holds back {}, covered by index {:?}",
                                group_index,
                                describe_held(&held_here),
                                index,
                            );
                        }
                    }
                }
            }
        }

        let schema_field_ids = dataset
            .schema()
            .fields_pre_order()
            .map(|field| field.id)
            .collect::<HashSet<_>>();
        let is_binary_copy_only = matches!(
            self.options.compaction_mode(),
            CompactionMode::ForceBinaryCopy
        );

        // Metrics for every measured member of every group, read with the same bounded
        // parallelism as ordinary planning; `buffered` keeps input order, so
        // the results line up with the groups. A held-back member is a `None`
        // sentinel instead: no metric of it is read, since it will not be
        // planned either way, and the sentinel keeps the gap it leaves visible
        // to the binning below.
        let present = &present;
        let held_back = &held_back;
        let members = groups
            .iter()
            .enumerate()
            .flat_map(|(group_index, group)| {
                group.fragments.iter().map(move |listed| {
                    let held = u32::try_from(listed.id).is_ok_and(|id| held_back.contains(id));
                    (group_index, (!held).then(|| present[&listed.id].clone()))
                })
            })
            .collect::<Vec<_>>();
        let mut measured: Vec<(usize, Option<(Fragment, FragmentMetrics)>)> =
            futures::stream::iter(members)
                .map(|(group_index, fragment)| async move {
                    let Some(fragment) = fragment else {
                        return Ok((group_index, None));
                    };
                    collect_metrics(&fragment)
                        .await
                        .map(|metrics| (group_index, Some((fragment.into(), metrics))))
                })
                .buffered(dataset.state.storage.as_ref().io_parallelism())
                .try_collect()
                .await?;
        measured.reverse();

        let mut bins = Vec::with_capacity(groups.len());
        let mut properties = Vec::with_capacity(groups.len());
        for (group_index, group) in groups.into_iter().enumerate() {
            // A held-back member is the only thing that terminates a run here:
            // its rows stay addressed by an index this build cannot read, so
            // the candidates on either side of it must not be planned
            // together. Any other non-candidate - an over-target member, say -
            // is skipped without ending the run, so the candidates around it
            // still compact as one task. This is narrower than ordinary
            // planning, which ends its bin at every non-candidate: a group is
            // an explicit request to compact those fragments together, and
            // only coverage this build cannot remap overrides it.
            let mut runs: Vec<CandidateBin> = Vec::new();
            let mut current: Option<CandidateBin> = None;
            for _ in &group.fragments {
                let Some((measured_group, measured_member)) = measured.pop() else {
                    return Err(Error::internal(
                        "grouped compaction lost a fragment's metrics",
                    ));
                };
                debug_assert_eq!(measured_group, group_index);
                let Some((fragment, metrics)) = measured_member else {
                    runs.extend(current.take());
                    continue;
                };
                if let Some(reason) =
                    self.candidacy_of(&fragment, &metrics, &schema_field_ids, is_binary_copy_only)
                {
                    let current = current.get_or_insert_with(|| CandidateBin {
                        fragments: Vec::new(),
                        pos_range: 0..0,
                        candidacy: Vec::new(),
                        row_counts: Vec::new(),
                        indices: Vec::new(),
                    });
                    current.candidacy.push(reason);
                    current.row_counts.push(metrics.num_rows());
                    current.fragments.push(fragment);
                    current.pos_range.end = current.fragments.len();
                }
            }
            runs.extend(current);
            let properties_of_group = (group.output_clustering_id, group.output_metadata);
            for run in runs {
                bins.push(run);
                properties.push(properties_of_group.clone());
            }
        }

        // Split each group at index boundaries exactly as ordinary planning
        // splits its candidate bins, so no task straddles an index segment.
        let can_merge_vector_segments = self.can_replace_vector_segments
            && !self.options.defer_index_remap
            && !dataset.manifest.uses_stable_row_ids();
        let candidate_windows = bins
            .iter()
            .filter(|bin| bin.fragments.len() > 1)
            .map(|bin| {
                bin.fragments
                    .iter()
                    .map(|fragment| fragment.id as u32)
                    .collect::<RoaringBitmap>()
            })
            .collect::<Vec<_>>();
        let index_fragmaps = load_index_fragmaps(
            dataset,
            can_merge_vector_segments,
            &candidate_windows,
            hooks,
            None,
        )
        .await?;
        let indices_containing_frag = |frag_id: u32| {
            index_fragmaps
                .iter()
                .enumerate()
                .filter(|(_, bitmap)| bitmap.contains(frag_id))
                .map(|(pos, _)| pos)
                .collect::<Vec<_>>()
        };

        let mut all_tasks: Vec<(TaskData, usize)> = Vec::new();
        for (bin, (output_clustering_id, output_metadata)) in bins.into_iter().zip(properties) {
            let mut constrained = Vec::new();
            let mut current: Option<CandidateBin> = None;
            for (offset, ((fragment, candidacy), row_count)) in bin
                .fragments
                .into_iter()
                .zip(bin.candidacy)
                .zip(bin.row_counts)
                .enumerate()
            {
                let indices = indices_containing_frag(fragment.id as u32);
                if current
                    .as_ref()
                    .is_some_and(|current| current.indices != indices)
                {
                    constrained.extend(current.take());
                }
                let current = current.get_or_insert_with(|| CandidateBin {
                    fragments: Vec::new(),
                    candidacy: Vec::new(),
                    row_counts: Vec::new(),
                    pos_range: offset..offset,
                    indices,
                });
                current.fragments.push(fragment);
                current.candidacy.push(candidacy);
                current.row_counts.push(row_count);
                current.pos_range.end = offset + 1;
            }
            constrained.extend(current);
            // A split can leave one fragment on its own; it is rewritten only
            // for the reasons ordinary compaction rewrites a fragment alone.
            all_tasks.extend(
                constrained
                    .into_iter()
                    .filter_map(|bin| {
                        bin.apply_size_tier_policy(
                            self.options.min_fragments_to_compact,
                            self.options.compaction_size_ratio,
                            &schema_field_ids,
                        )
                    })
                    .filter(|bin| !bin.is_noop())
                    .flat_map(|bin| bin.split_for_size(self.options.target_rows_per_fragment))
                    .filter(|bin| !bin.is_noop())
                    .map(|bin| {
                        let live_rows = bin.row_counts.iter().sum();
                        (
                            TaskData {
                                fragments: bin.fragments,
                                kind: CompactionTaskKind::RewriteFragments,
                                output_clustering_id,
                                output_metadata: output_metadata.clone(),
                            },
                            live_rows,
                        )
                    }),
            );
        }

        // Preserve hard-mode fragment admission before byte-size validation.
        // Soft mode must reach the shared limiter to admit its first task.
        let num_candidate_tasks = all_tasks.len();
        let mut fragment_cutoff = None;
        let all_tasks = if self.options.source_budget_mode == SourceBudgetMode::Hard
            && let Some(max_frags) = self.options.max_source_fragments
        {
            let mut total = 0_usize;
            let mut kept = Vec::with_capacity(all_tasks.len());
            for (task, live_rows) in all_tasks {
                total += task.fragments.len();
                if total > max_frags {
                    fragment_cutoff = Some((task, live_rows));
                    break;
                }
                kept.push((task, live_rows));
            }
            kept
        } else {
            all_tasks
        };
        let (tasks, mut source_budget) =
            limit_tasks_to_source_budget(&self.options, dataset.schema(), all_tasks)?;
        source_budget.candidate_tasks = num_candidate_tasks;
        if source_budget.next_task_source_rows.is_none()
            && let Some((task, live_rows)) = fragment_cutoff
        {
            let next_fragments = source_budget
                .selected_source_fragments
                .saturating_add(task.fragments.len());
            let next_rows = source_budget.selected_source_rows.saturating_add(live_rows);
            // This task was already excluded by fragment admission. An absent
            // size in an unused file must not invalidate the selected prefix.
            // The accounting is metadata-only, and its only error is an
            // unrecorded file size; report unknown bytes in that case.
            let task_bytes = self.options.max_source_bytes.and_then(|_| {
                let fields = dataset.schema().field_ids().into_iter().collect();
                task_source_bytes(&task, dataset.schema(), &fields, true)
                    .ok()
                    .flatten()
            });
            let next_bytes = source_budget
                .selected_source_bytes
                .zip(task_bytes)
                .map(|(selected, next)| selected.saturating_add(next));
            source_budget.next_task_source_rows = Some(live_rows);
            source_budget.next_task_source_fragments = Some(task.fragments.len());
            source_budget.next_task_source_bytes = task_bytes;
            source_budget.limiting_budgets = [
                (true, SourceBudgetLimit::Fragments),
                (
                    self.options
                        .max_source_rows
                        .is_some_and(|max| next_rows > max),
                    SourceBudgetLimit::Rows,
                ),
                (
                    next_bytes
                        .zip(self.options.max_source_bytes)
                        .is_some_and(|(bytes, max)| bytes > max),
                    SourceBudgetLimit::Bytes,
                ),
            ]
            .into_iter()
            .filter_map(|(is_exceeded, limit)| is_exceeded.then_some(limit))
            .collect();
            debug_assert!(
                self.options
                    .max_source_fragments
                    .is_some_and(|max| next_fragments > max),
                "the fragment cutoff must exceed the configured fragment budget"
            );
        }
        warn_blocked_source_budget(&self.options, &source_budget);

        // The hold-back above kept every covered fragment out of every bin, so
        // no task can name one; `reject_unremappable_rewrite` checks the
        // sources again at commit time, against the manifest of the moment.
        debug_assert!(
            !tasks
                .iter()
                .flat_map(|task| &task.fragments)
                .any(|fragment| u32::try_from(fragment.id).is_ok_and(|id| held_back.contains(id))),
            "grouped compaction selected a held-back fragment"
        );

        let mut options = self.options.clone();
        options.data_storage_version = Some(write_version.to_selector());
        options.has_eager_remappable_index = eager_remap_capable;
        let mut compaction_plan = CompactionPlan::new(dataset.manifest.version, options);
        compaction_plan.extend_tasks(tasks);
        Ok(CompactionPlanningResult {
            plan: compaction_plan,
            source_budget,
        })
    }
}

#[lance_derive::async_trait]
impl CompactionPlanner for DefaultCompactionPlanner {
    async fn plan(&self, dataset: &Table) -> Result<CompactionPlan> {
        Ok(self.plan_with_budget(dataset).await?.plan)
    }
}

pub(super) fn validate_rewrite_output_base<'a>(
    dataset: &'a Table,
    options: &CompactionOptions,
    base_id: u32,
) -> Result<&'a BasePath> {
    let base = dataset
        .manifest
        .base_paths
        .get(&base_id)
        .filter(|_| base_id != PRIMARY_BASE_ID)
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "compaction output base ID {base_id} must be registered"
            ))
        })?;
    if matches!(options.compaction_mode(), CompactionMode::ForceBinaryCopy) {
        return Err(Error::not_supported_source(
            format!("compaction output base ID {base_id} is incompatible with ForceBinaryCopy")
                .into(),
        ));
    }
    if options.write_version(dataset) == ConcreteFileVersion::V1 {
        return Err(Error::not_supported_source(
            format!("compaction output base ID {base_id} requires a V2 output file version").into(),
        ));
    }
    // Compaction prepares Blob v2 references for primary storage. Moving the
    // resulting descriptors to another base can change implicit payload paths.
    if dataset
        .schema()
        .fields_pre_order()
        .any(|field| field.is_blob_v2())
    {
        return Err(Error::not_supported_source(
            format!("compaction output base ID {base_id} does not support Blob v2 columns").into(),
        ));
    }
    Ok(base)
}

impl DefaultCompactionPlanner {
    /// Plan compaction and report work held back by the source budgets.
    /// Unlike an empty plan alone, the summary distinguishes an idle dataset
    /// from an oversized first task. Tasks are admitted whole. Inspect
    /// [`SourceBudgetSummary::limiting_budgets`] to determine which limits need
    /// adjusting; a task's row count is a minimum for the row limit only.
    ///
    /// ```
    /// # use lance_core::Result;
    /// # use lance_table_runtime::Table;
    /// # use lance_table_runtime::optimize::{CompactionOptions, DefaultCompactionPlanner, SourceBudgetLimit};
    /// # async fn plan(dataset: &Table) -> Result<()> {
    /// let result = DefaultCompactionPlanner::new(CompactionOptions {
    ///     max_source_rows: Some(5_000_000), ..Default::default()
    /// })?.plan_with_budget(dataset).await?;
    /// if result.source_budget.is_blocked()
    ///     && result.source_budget.limiting_budgets.contains(&SourceBudgetLimit::Rows)
    /// {
    ///     let minimum = result.source_budget.next_task_source_rows;
    ///     # let _ = minimum;
    /// }
    /// # Ok(()) }
    /// ```
    pub async fn plan_with_budget(&self, dataset: &Table) -> Result<CompactionPlanningResult> {
        self.plan_with_budget_and_hooks(dataset, &CompactionHooks::default())
            .await
    }

    /// Plan against the table using the caller's index bindings.
    pub async fn plan_with_budget_and_hooks(
        &self,
        dataset: &Table,
        hooks: &CompactionHooks<'_>,
    ) -> Result<CompactionPlanningResult> {
        let write_version = self.options.write_version(dataset);
        validate_write_version(
            dataset.manifest.data_storage_format.lance_file_format(),
            write_version,
        )?;
        let mut all_tasks = if self.options.scope == CompactionScope::RepackColumns {
            Vec::new()
        } else {
            self.plan_rewrites(dataset, hooks).await?
        };
        if self.options.scope != CompactionScope::RewriteFragments {
            let rewritten: HashSet<u64> = all_tasks
                .iter()
                .flat_map(|(task, _)| task.fragments.iter().map(|fragment| fragment.id))
                .collect();
            all_tasks.extend(self.plan_repacks(dataset, &rewritten).await?);
        }

        let (tasks, source_budget) =
            limit_tasks_to_source_budget(&self.options, dataset.schema(), all_tasks)?;

        // A repack keeps every row where it is, so it neither records moves
        // nor remaps an index: only a plan that rewrites fragments is checked.
        let moves_rows = tasks
            .iter()
            .any(|task| task.kind == CompactionTaskKind::RewriteFragments);
        let moves_rows_with_stable_row_ids = moves_rows && dataset.manifest.uses_stable_row_ids();
        if self.options.defer_index_remap && moves_rows_with_stable_row_ids {
            ensure_frag_reuse_recording_allowed(dataset, hooks).await?;
        }
        // Computed at most once here, rather than reloaded by every task in
        // `rewrite_files` and the planner above: see the doc comment on
        // `CompactionOptions::has_eager_remappable_index`.
        let eager_remap_capable =
            if !self.options.defer_index_remap && moves_rows_with_stable_row_ids {
                Some(needs_row_addrs(dataset, hooks).await?)
            } else {
                None
            };
        if moves_rows
            && !self.options.defer_index_remap
            && (!dataset.manifest.uses_stable_row_ids() || eager_remap_capable == Some(true))
        {
            reject_eager_remap_over_undrained_fri(dataset).await?;
        }
        warn_blocked_source_budget(&self.options, &source_budget);

        let mut options = self.options.clone();
        options.data_storage_version = Some(write_version.to_selector());
        options.has_eager_remappable_index = eager_remap_capable;
        let mut compaction_plan = CompactionPlan::new(dataset.manifest.version, options);
        compaction_plan.extend_tasks(tasks);

        Ok(CompactionPlanningResult {
            plan: compaction_plan,
            source_budget,
        })
    }

    /// The tasks that rewrite fragments, each with its live row count.
    async fn plan_rewrites(
        &self,
        dataset: &Table,
        hooks: &CompactionHooks<'_>,
    ) -> Result<Vec<(TaskData, usize)>> {
        // get_fragments should be returning fragments in sorted order (by id)
        // and fragment ids should be unique
        let fragments = dataset.load_file_fragments().await?;

        debug_assert!(
            fragments.windows(2).all(|w| w[0].id() < w[1].id()),
            "fragments in manifest are not sorted"
        );
        // Leave unremappable index coverage in place. The exclusions end the
        // current bin so candidates on either side cannot be planned together.
        let mut excluded_fragment_ids = self.excluded_fragment_ids.clone();
        if !self.options.defer_index_remap {
            let unremappable = unremappable_index_coverage(dataset, hooks, false)
                .await?
                .into_iter()
                .fold(RoaringBitmap::new(), |mut covered, (_, fragments)| {
                    covered |= fragments;
                    covered
                });
            if !unremappable.is_empty() {
                // Otherwise a compaction that plans nothing looks like a
                // compaction that found nothing to do.
                log::info!(
                    "holding {} fragment(s) back from compaction: they are covered by an index \
                     this build cannot read, and so cannot be remapped here",
                    unremappable.len(),
                );
            }
            excluded_fragment_ids |= unremappable;
        }
        let excluded_fragment_ids = &excluded_fragment_ids;

        let mut fragment_metrics = futures::stream::iter(fragments)
            .map(|fragment| async move {
                if u32::try_from(fragment.id())
                    .is_ok_and(|fragment_id| excluded_fragment_ids.contains(fragment_id))
                {
                    Ok(None)
                } else {
                    collect_metrics(&fragment)
                        .await
                        .map(|metrics| Some((fragment.into(), metrics)))
                }
            })
            .buffered(dataset.state.storage.as_ref().io_parallelism());

        let schema_field_ids = dataset
            .schema()
            .fields_pre_order()
            .map(|field| field.id)
            .collect::<HashSet<_>>();
        // Only reencoding reclaims a lineage carrier whose user columns are
        // gone: its fields are not the schema's, so binary copy never applies
        // to it, and under `ForceBinaryCopy` its task would fail the whole run.
        let is_binary_copy_only = matches!(
            self.options.compaction_mode(),
            CompactionMode::ForceBinaryCopy
        );

        let dictionary_boundaries = dictionary_limited_boundaries(dataset).await;

        let mut candidate_bins: Vec<CandidateBin> = Vec::new();
        let mut current_bin: Option<CandidateBin> = None;
        let mut i = 0;

        while let Some(res) = fragment_metrics.next().await {
            let Some((fragment, metrics)) = res? else {
                // Exclusions preserve adjacency semantics: they terminate the
                // current bin instead of allowing candidates on either side to
                // be planned together.
                if let Some(bin) = current_bin.take() {
                    candidate_bins.push(bin);
                }
                i += 1;
                continue;
            };

            let candidacy =
                self.candidacy_of(&fragment, &metrics, &schema_field_ids, is_binary_copy_only);

            // A rewrite would split these two neighbors apart again, so they must not
            // share a bin; each can still merge with its other neighbor.
            if let Some(bin) = &current_bin
                && bin.fragments.last().is_some_and(|previous| {
                    dictionary_boundaries.contains(&(previous.id, fragment.id))
                })
            {
                candidate_bins.extend(current_bin.take());
            }

            let indices = Vec::new();

            match (candidacy, &mut current_bin) {
                (None, None) => {} // keep searching
                (Some(candidacy), None) => {
                    // Start a new bin
                    current_bin = Some(CandidateBin {
                        fragments: vec![fragment],
                        pos_range: i..(i + 1),
                        candidacy: vec![candidacy],
                        row_counts: vec![metrics.num_rows()],
                        indices,
                    });
                }
                (Some(candidacy), Some(bin)) => {
                    bin.fragments.push(fragment);
                    bin.pos_range.end += 1;
                    bin.candidacy.push(candidacy);
                    bin.row_counts.push(metrics.num_rows());
                }
                (None, Some(_)) => {
                    // Bin is complete
                    candidate_bins.push(current_bin.take().unwrap());
                }
            }

            i += 1;
        }

        // Flush the last bin
        if let Some(bin) = current_bin {
            candidate_bins.push(bin);
        }

        // Candidate windows precede index constraints: the old boundary-constrained
        // plan can be empty even when crossing a compatible boundary would help.
        let candidate_windows = candidate_bins
            .iter()
            .filter(|bin| bin.fragments.len() > 1)
            .map(|bin| {
                bin.fragments
                    .iter()
                    .map(|fragment| fragment.id as u32)
                    .collect::<RoaringBitmap>()
            })
            .collect::<Vec<_>>();
        // Removing a physical index boundary is safe only when publication remaps
        // and atomically replaces every segment in the resulting merge group.
        let can_merge_vector_segments = self.can_replace_vector_segments
            && !self.options.defer_index_remap
            && !dataset.manifest.uses_stable_row_ids();
        let mut diagnostics =
            log::log_enabled!(log::Level::Debug).then(IndexSplitDiagnostics::default);
        let index_fragmaps = load_index_fragmaps(
            dataset,
            can_merge_vector_segments,
            &candidate_windows,
            hooks,
            diagnostics.as_mut(),
        )
        .await?;
        let constrained_bins =
            constrain_bins(candidate_bins, &index_fragmaps, diagnostics.as_mut());

        if let Some(diagnostics) = diagnostics {
            log::debug!("Compaction index coverage: {diagnostics:?}");
            // Bound both dimensions of the candidate bin previews.
            const MAX_PREVIEW_BINS: usize = 100;
            log::debug!(
                "Compaction constrained_bins: count={}, omitted_bins={}, index_fragmaps={:?}",
                constrained_bins.len(),
                constrained_bins.len().saturating_sub(MAX_PREVIEW_BINS),
                index_fragmaps,
            );
            for (bin_index, bin) in constrained_bins.iter().take(MAX_PREVIEW_BINS).enumerate() {
                let fragment_ids: Vec<_> = bin
                    .fragments
                    .iter()
                    .take(MAX_PREVIEW_ITEMS)
                    .map(|fragment| fragment.id)
                    .collect();
                log::debug!(
                    "Compaction constrained_bins[{}]: pos_range={:?}, fragment_count={}, \
                     fragment_ids_preview={:?}, candidacy_preview={:?}, row_counts_preview={:?}, \
                     index_count={}, indices_preview={:?}, preview_item_limit={}",
                    bin_index,
                    bin.pos_range,
                    bin.fragments.len(),
                    fragment_ids,
                    &bin.candidacy[..bin.candidacy.len().min(MAX_PREVIEW_ITEMS)],
                    &bin.row_counts[..bin.row_counts.len().min(MAX_PREVIEW_ITEMS)],
                    bin.indices.len(),
                    &bin.indices[..bin.indices.len().min(MAX_PREVIEW_ITEMS)],
                    MAX_PREVIEW_ITEMS,
                );
            }
        }

        let all_tasks: Vec<(TaskData, usize)> = constrained_bins
            .into_iter()
            .filter_map(|bin| {
                bin.apply_size_tier_policy(
                    self.options.min_fragments_to_compact,
                    self.options.compaction_size_ratio,
                    &schema_field_ids,
                )
            })
            .filter(|bin| !bin.is_noop())
            .flat_map(|bin| bin.split_for_size(self.options.target_rows_per_fragment))
            .map(|bin| {
                let live_rows = bin.row_counts.iter().sum();
                (TaskData::rewrite_fragments(bin.fragments), live_rows)
            })
            .collect();
        Ok(all_tasks)
    }

    /// The share of each candidate file's bytes that dead slots occupy, keyed
    /// by file path. Only files reclaim could select are opened, and only when
    /// the threshold is set, so excluded fragments, legacy files, shared files
    /// and files reclaim would skip never reach the footer reader.
    #[allow(
        clippy::too_many_arguments,
        reason = "internal planner helper; each argument is a distinct piece of planning state"
    )]
    async fn dead_byte_ratios(
        &self,
        dataset: &Table,
        schema: &Schema,
        schema_ids: &HashSet<i32>,
        shared_paths: &HashSet<&str>,
        fragments: &[Fragment],
        stats: &[super::column_layout::FragmentColumnLayoutStats],
        rewritten: &HashSet<u64>,
    ) -> Result<HashMap<String, f64>> {
        let mut candidates = Vec::new();
        for (fragment, stats) in fragments.iter().zip(stats) {
            if stats.dead_slot_ratio <= 0.0 || rewritten.contains(&fragment.id) {
                continue;
            }
            if u32::try_from(fragment.id).is_ok_and(|id| self.excluded_fragment_ids.contains(id)) {
                continue;
            }
            for (index, _) in repack::reclaim_candidates(schema, schema_ids, shared_paths, fragment)
            {
                candidates.push(fragment.files[index].clone());
            }
        }

        let constrained = ConstrainedCompactionPolicy::current();
        // In a constrained cgroup, read footers one at a time with the
        // constrained buffer size, like the other compaction I/O paths.
        let parallelism = if constrained.is_some() {
            1
        } else {
            dataset.state.storage.as_ref().io_parallelism().max(1)
        };
        let pool = CompactionIoPool::new(constrained);
        let shares = futures::stream::iter(candidates)
            .map(|file| Self::file_dead_byte_ratio(&pool, dataset, file, schema_ids))
            .buffered(parallelism)
            .try_collect::<Vec<_>>()
            .await?;
        Ok(shares.into_iter().flatten().collect())
    }

    /// The share of `file`'s data section that no live column occupies, from
    /// its footer. `None` when the footer records no data bytes.
    ///
    /// Dead bytes are the data section minus the buffers of the live columns,
    /// so payloads that `page.buffer_sizes` does not record, such as blob
    /// payloads stored inside the file, count as dead when their column is.
    /// Live buffers are counted at their aligned on-disk length so padding is
    /// not mistaken for dead space. Payloads written to a separate `.blob` file
    /// are outside the data section and are never counted.
    async fn file_dead_byte_ratio(
        pool: &CompactionIoPool,
        dataset: &Table,
        file: DataFile,
        schema_ids: &HashSet<i32>,
    ) -> Result<Option<(String, f64)>> {
        let (_, metadata) = pool.open_data_file(dataset, &file, 0).await?;
        let total = metadata.num_data_bytes;
        if total == 0 {
            return Ok(None);
        }
        let sizes = metadata
            .column_metadatas
            .iter()
            .map(|column| {
                let page_bytes = column
                    .pages
                    .iter()
                    .map(|page| {
                        page.buffer_sizes
                            .iter()
                            .map(|size| size.next_multiple_of(PAGE_BUFFER_ALIGNMENT))
                            .sum::<u64>()
                    })
                    .sum::<u64>();
                // No Lance encoder writes column-level buffers today, but they
                // are part of the data section and belong to this column when
                // one starts to.
                let column_bytes = column
                    .buffer_sizes
                    .iter()
                    .map(|size| size.next_multiple_of(PAGE_BUFFER_ALIGNMENT))
                    .sum::<u64>();
                page_bytes + column_bytes
            })
            .collect::<Vec<_>>();
        // A structural parent may have no physical column (`column_indices` is
        // `-1`), and a column with no boundary continues the field before it.
        // Attribute bytes exactly as the reader does, so a parent slot cannot
        // take the bytes of the column that follows it.
        let slots = file
            .fields
            .iter()
            .copied()
            .zip(file.column_indices.iter().copied())
            .collect::<Vec<_>>();
        let mut field_id_to_column_idx = BTreeMap::from_iter(slots.iter().copied().filter_map(
            |(field_id, column_index)| {
                (column_index >= 0).then_some((field_id as u32, column_index as u32))
            },
        ));
        recover_v2_0_structural_headers(
            metadata.version(),
            &metadata.file_schema,
            &file.schema(dataset.schema()),
            &mut field_id_to_column_idx,
        );
        let owners = column_byte_owners(&slots, &field_id_to_column_idx);
        let attributed = attribute_column_bytes(&owners, &sizes);
        let live: u64 = attributed
            .iter()
            .filter(|(field_id, _)| !is_dead_user_slot(*field_id as i32, schema_ids))
            .map(|(_, bytes)| *bytes)
            .sum();
        // A footer that understates the live buffers would give a negative
        // share; treat it as no dead bytes rather than exceeding 1.0.
        let dead = total.saturating_sub(live);
        Ok(Some((file.path.to_string(), dead as f64 / total as f64)))
    }

    /// The tasks that repack the columns of a fragment not in `rewritten`,
    /// each with its live row count. A fragment is considered when it holds
    /// columns in more than `max_data_files_per_fragment` files, as
    /// [`Table::column_layout_stats`] counts them, and
    /// `repack::plan_fragment_repack` decides what to merge.
    async fn plan_repacks(
        &self,
        dataset: &Table,
        rewritten: &HashSet<u64>,
    ) -> Result<Vec<(TaskData, usize)>> {
        let max_files = self.options.max_data_files_per_fragment;
        if max_files.is_none() && !self.reclaim_dead_columns {
            return Ok(Vec::new());
        }
        // A repack reencodes the columns it moves.
        if matches!(
            self.options.compaction_mode(),
            CompactionMode::ForceBinaryCopy
        ) {
            log::info!(
                "not planning column repacks: compaction_mode=ForceBinaryCopy does not \
                 reencode, and a repack does"
            );
            return Ok(Vec::new());
        }
        let schema = dataset.schema();
        let resolved_fragments = dataset.view().load_all_fragments().await?;
        let stats = crate::optimize::column_layout_stats(schema, resolved_fragments.as_slice());
        // A fragment is a candidate when the manifest shows any dead slot.
        // When a threshold is set, each of its files is then measured in bytes.
        // `0.0` means "any dead slot", the same as `None`, so it skips footer
        // reads and reclaims every eligible candidate.
        let min_dead_bytes_ratio = self
            .options
            .min_dead_bytes_ratio
            .filter(|ratio| *ratio > 0.0);
        let reclaim = (self.reclaim_dead_columns
            && stats.iter().any(|stats| stats.dead_slot_ratio > 0.0))
        .then(|| {
            let schema_ids = schema.fields_pre_order().map(|field| field.id).collect();
            // Dropping one reference to a shared file cannot reclaim it.
            let mut seen = HashSet::new();
            let shared_paths = resolved_fragments
                .iter()
                .flat_map(Fragment::referenced_lance_files)
                .filter(|file| file.base_id.is_none())
                .map(|file| file.path.as_str())
                .filter(|path| !seen.insert(*path))
                .collect();
            (schema_ids, shared_paths)
        });
        let dead_byte_ratios = match (&reclaim, min_dead_bytes_ratio) {
            (Some((schema_ids, shared_paths)), Some(_)) => Some(
                self.dead_byte_ratios(
                    dataset,
                    schema,
                    schema_ids,
                    shared_paths,
                    &resolved_fragments,
                    &stats,
                    rewritten,
                )
                .await?,
            ),
            _ => None,
        };
        let tasks = resolved_fragments
            .iter()
            .zip(stats)
            .filter(|(fragment, _)| {
                !rewritten.contains(&fragment.id)
                    && !u32::try_from(fragment.id)
                        .is_ok_and(|id| self.excluded_fragment_ids.contains(id))
            })
            .filter_map(|(fragment, stats)| {
                let files = reclaim
                    .as_ref()
                    .filter(|_| stats.dead_slot_ratio > 0.0)
                    .and_then(|(ids, shared_paths)| {
                        repack::plan_fragment_reclaim(
                            schema,
                            ids,
                            shared_paths,
                            fragment,
                            min_dead_bytes_ratio,
                            dead_byte_ratios.as_ref(),
                        )
                    })
                    .or_else(|| {
                        repack::plan_fragment_repack(
                            schema,
                            fragment,
                            stats.live_file_count,
                            max_files?,
                        )
                    })?;
                let live_rows = fragment.num_rows().unwrap_or_default();
                Some((TaskData::repack_columns(fragment.clone(), files), live_rows))
            })
            .collect();
        Ok(tasks)
    }
}

/// Rows read at a time when checking whether rewritten fragments' dictionaries fit together.
const DICTIONARY_CHECK_BATCH_SIZE: u32 = 8192;

/// Pairs of neighboring fragments, `(left id, right id)`, that the dataset's latest
/// commit, a compaction, wrote as separate files because their dictionaries could not
/// share one.
///
/// With narrow dictionary keys the writer finishes a file before its dictionaries
/// outgrow the key type, so fragments whose values cannot share one dictionary come
/// back as many as they went in. Planning such a pair into one bin again would rewrite
/// the same rows into the same fragments, so the planner splits its bins at these
/// boundaries; each fragment can still merge with its other neighbor. Any later commit
/// (an append, a delete, a config change, an index) makes another commit the latest one
/// and lets the pairs be planned together again.
///
/// This is best effort: if the check fails, no boundary is kept.
async fn dictionary_limited_boundaries(dataset: &Table) -> HashSet<(u64, u64)> {
    match dictionary_limited_rewrite_boundaries(dataset).await {
        Ok(boundaries) => boundaries,
        Err(err) => {
            warn!(
                "could not check version {} for an ineffective compaction, planning every \
                 candidate: {err}",
                dataset.manifest.version
            );
            HashSet::new()
        }
    }
}

async fn dictionary_limited_rewrite_boundaries(dataset: &Table) -> Result<HashSet<(u64, u64)>> {
    // Only dictionaries narrower than 32-bit keys make the writer keep small files
    // apart, so other datasets skip reading the transaction.
    let dictionary_fields = arrow_schema::Schema::from(dataset.schema())
        .fields()
        .iter()
        .filter(|field| {
            matches!(
                DictionaryValueBudget::try_new(&arrow_schema::Schema::new(vec![Arc::clone(field)])),
                Ok(Some(_))
            )
        })
        .cloned()
        .collect::<Vec<_>>();
    if dictionary_fields.is_empty() {
        return Ok(HashSet::new());
    }
    let Some(Operation::Rewrite { groups, .. }) = dataset
        .read_transaction()
        .await?
        .map(|transaction| transaction.operation)
    else {
        return Ok(HashSet::new());
    };
    // The transaction can record the outputs before the commit gave them ids, so they
    // are found by their data files. One that took on deletions or overlays at commit
    // has changed since.
    let resolved_fragments = dataset.view().load_all_fragments().await?;
    let unchanged = resolved_fragments
        .iter()
        .filter(|fragment| fragment.deletion_file.is_none() && fragment.overlays.is_empty())
        .filter_map(|fragment| {
            let file = fragment.files.first()?;
            Some((file.path.as_str(), fragment))
        })
        .collect::<HashMap<_, _>>();
    let dictionary_schema = arrow_schema::Schema::new(dictionary_fields);
    let mut boundaries = HashSet::new();
    // A group of one fragment is rewritten for its deletions, overlays or columns,
    // not to merge it.
    for group in groups.iter().filter(|group| {
        group.old_fragments.len() > 1 && group.new_fragments.len() >= group.old_fragments.len()
    }) {
        let outputs = group
            .new_fragments
            .iter()
            .map(|fragment| {
                let file = fragment.files.first()?;
                unchanged.get(file.path.as_str()).copied()
            })
            .collect::<Vec<_>>();
        for pair in outputs.windows(2) {
            let [Some(left), Some(right)] = pair else {
                continue;
            };
            if overflow_dictionaries(dataset, &dictionary_schema, &[left, right]).await? {
                boundaries.insert((left.id, right.id));
            }
        }
    }
    Ok(boundaries)
}

/// Whether `fragments` together hold more distinct values in some dictionary column
/// than its key type addresses, so a rewrite that reads each of them whole would split
/// them apart again.
///
/// A rewrite can also keep its fragment count for other reasons, such as a row target
/// smaller than the one the next run uses; such neighbors fit and stay mergeable.
/// Smaller read batches (`batch_size`) can still pack values across the file
/// boundary; such a run merges them only once a later commit clears this check.
/// Only the dictionary columns are read.
async fn overflow_dictionaries(
    dataset: &Table,
    dictionary_schema: &arrow_schema::Schema,
    fragments: &[&Fragment],
) -> Result<bool> {
    let Some(mut budget) = DictionaryValueBudget::try_new(dictionary_schema)? else {
        return Ok(false);
    };
    let columns = dictionary_schema
        .fields()
        .iter()
        .map(|field| field.name().as_str())
        .collect::<Vec<_>>();
    let projection = dataset.schema().project(&columns)?;
    let table = Arc::new(dataset.clone());
    for fragment in fragments {
        let reader = FileFragment::new(Arc::clone(&table), (*fragment).clone())
            .open(&projection, FragReadConfig::default())
            .await?;
        let mut batches = reader.read_all(DICTIONARY_CHECK_BATCH_SIZE).await?;
        while let Some(batch) = batches.next().await {
            if budget
                .admit(&VecDeque::from([batch.await?]), usize::MAX)?
                .is_full
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Information about a fragment used to decide its fate in compaction
#[derive(Debug)]
#[doc(hidden)]
pub struct FragmentMetrics {
    /// The number of original rows in the fragment
    pub physical_rows: usize,
    /// The number of rows that have been deleted
    pub num_deletions: usize,
}

impl FragmentMetrics {
    /// The fraction of rows that have been deleted
    fn deletion_percentage(&self) -> f32 {
        if self.physical_rows > 0 {
            self.num_deletions as f32 / self.physical_rows as f32
        } else {
            0.0
        }
    }

    /// The number of rows that are still in the fragment
    fn num_rows(&self) -> usize {
        self.physical_rows - self.num_deletions
    }
}

/// The number of held-back fragment ids a log line names before summarizing.
#[doc(hidden)]
pub const HELD_BACK_SAMPLE_LIMIT: usize = 8;

/// Render held-back fragment ids for a log line: the first
/// [`HELD_BACK_SAMPLE_LIMIT`] in ascending order, then how many are left, so
/// that coverage of an arbitrarily wide index cannot produce an unbounded line.
#[doc(hidden)]
pub fn describe_held(ids: &BTreeSet<u64>) -> String {
    let sample = ids
        .iter()
        .take(HELD_BACK_SAMPLE_LIMIT)
        .map(|id| id.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    match ids.len().saturating_sub(HELD_BACK_SAMPLE_LIMIT) {
        0 => format!("fragment(s) {sample}"),
        more => format!("fragment(s) {sample} and {more} more"),
    }
}

async fn collect_metrics(fragment: &FileFragment) -> Result<FragmentMetrics> {
    let physical_rows = fragment.physical_rows();
    let num_deletions = fragment.count_deletions();
    let (physical_rows, num_deletions) =
        futures::future::try_join(physical_rows, num_deletions).await?;
    Ok(FragmentMetrics {
        physical_rows,
        num_deletions,
    })
}

/// Read the main-file size when it reliably indicates whether merging can help.
/// Multi-file, deleted, overlaid, and obsolete-column layouts return unknown.
/// Blob sidecars are excluded because the byte cap applies to the main file.
#[doc(hidden)]
pub fn fragment_file_bytes(fragment: &Fragment, schema_field_ids: &HashSet<i32>) -> Option<u64> {
    if fragment.files.len() != 1
        || fragment.deletion_file.is_some()
        || !fragment.overlays.is_empty()
    {
        return None;
    }
    let file = &fragment.files[0];
    if file
        .fields
        .iter()
        .any(|id| *id >= 0 && !schema_field_ids.contains(id))
    {
        return None;
    }
    file.file_size_bytes.get().map(|size| size.get())
}

/// Whether one of `fragment`'s data files is referenced only for the row
/// lineage columns it carries, while the user columns next to them have all
/// been dropped or replaced. `schema_field_ids` holds the ids of the schema's
/// fields.
///
/// Compaction writes spilled lineage into the data file of each fragment it
/// writes. Once every user column in that file is dropped, cast or replaced,
/// the lineage alone keeps the file, and its dead bytes, referenced: cleanup
/// cannot remove it and nothing else rewrites it. A lineage-only file, which
/// binary copy and update write, holds no dead user column and never matches;
/// nor does any file compaction writes, so compacting a fragment that matches
/// cannot leave one that matches again.
#[doc(hidden)]
pub fn pins_dead_user_columns_for_lineage(
    fragment: &Fragment,
    schema_field_ids: &HashSet<i32>,
) -> bool {
    fragment.files.iter().any(|file| {
        let mut holds_dead_user_column = false;
        let mut holds_lineage = false;
        for field_id in file.fields.iter() {
            if schema_field_ids.contains(field_id) {
                return false;
            }
            match *field_id {
                ROW_ID_FIELD_ID
                | ROW_CREATED_AT_VERSION_FIELD_ID
                | ROW_LAST_UPDATED_AT_VERSION_FIELD_ID => holds_lineage = true,
                TOMBSTONE_FIELD_ID => holds_dead_user_column = true,
                // A user field the schema no longer has: dropping a column
                // leaves the ids of the files it keeps as they are.
                other => holds_dead_user_column |= other >= 0,
            }
        }
        holds_dead_user_column && holds_lineage
    })
}

/// Truncates a planned task list to the configured per-run source budgets
/// (`max_source_fragments`, `max_source_rows`, `max_source_bytes`).
///
/// All configured budgets apply together to cumulative totals across selected
/// tasks. Tasks are kept, in order, until adding the next task would exceed any
/// one of them. In [`SourceBudgetMode::Hard`] mode the returned plan is empty if
/// the first task exceeds a budget. [`SourceBudgetMode::Soft`] always admits the
/// first task. If it exceeds a budget, the plan stops there; otherwise later
/// tasks use the same cumulative checks as hard mode.
///
/// Each task is paired with the number of live rows in its source fragments.
#[doc(hidden)]
pub fn limit_tasks_to_source_budget(
    options: &CompactionOptions,
    schema: &lance_core::datatypes::Schema,
    all_tasks: Vec<(TaskData, usize)>,
) -> Result<(Vec<TaskData>, SourceBudgetSummary)> {
    let schema_field_ids: HashSet<i32> = if options.max_source_bytes.is_some() {
        schema.field_ids().into_iter().collect()
    } else {
        HashSet::new()
    };
    let mut summary = SourceBudgetSummary {
        candidate_tasks: all_tasks.len(),
        ..Default::default()
    };
    let mut total_bytes = options.max_source_bytes.map(|_| 0_u64);
    let mut tasks = Vec::with_capacity(all_tasks.len());
    let mut stop_after_first = false;
    let mut stopped_for_bytes = false;
    for (task, live_rows) in all_tasks {
        let next_fragments = summary
            .selected_source_fragments
            .saturating_add(task.fragments.len());
        let next_rows = summary.selected_source_rows.saturating_add(live_rows);
        // Once soft mode admits an oversized or unmeasurable first task,
        // do not inspect subsequent file sizes, even for the report.
        let task_bytes = if options.max_source_bytes.is_some() && !stop_after_first {
            task_source_bytes(
                &task,
                schema,
                &schema_field_ids,
                options.source_budget_mode == SourceBudgetMode::Soft,
            )?
        } else {
            None
        };
        let next_bytes = total_bytes
            .zip(task_bytes)
            .map(|(selected, next)| selected.saturating_add(next));
        let is_over_fragment_budget = options
            .max_source_fragments
            .is_some_and(|max| next_fragments > max);
        let is_over_row_budget = options.max_source_rows.is_some_and(|max| next_rows > max);
        let is_over_byte_budget = if stop_after_first {
            stopped_for_bytes
        } else {
            options
                .max_source_bytes
                .is_some_and(|max| next_bytes.is_none_or(|bytes| bytes > max))
        };
        let over_budget = is_over_fragment_budget || is_over_row_budget || is_over_byte_budget;
        let admit_oversized_first_task =
            tasks.is_empty() && options.source_budget_mode == SourceBudgetMode::Soft;
        if stop_after_first || (over_budget && !admit_oversized_first_task) {
            summary.next_task_source_rows = Some(live_rows);
            summary.next_task_source_fragments = Some(task.fragments.len());
            summary.next_task_source_bytes = task_bytes;
            summary.limiting_budgets = [
                (is_over_fragment_budget, SourceBudgetLimit::Fragments),
                (is_over_row_budget, SourceBudgetLimit::Rows),
                (is_over_byte_budget, SourceBudgetLimit::Bytes),
            ]
            .into_iter()
            .filter_map(|(is_exceeded, limit)| is_exceeded.then_some(limit))
            .collect();
            break;
        }
        summary.selected_source_fragments = next_fragments;
        summary.selected_source_rows = next_rows;
        total_bytes = next_bytes;
        tasks.push(task);
        stop_after_first = over_budget;
        stopped_for_bytes = is_over_byte_budget;
    }
    summary.selected_tasks = tasks.len();
    summary.selected_source_bytes = total_bytes;
    Ok((tasks, summary))
}

fn warn_blocked_source_budget(options: &CompactionOptions, summary: &SourceBudgetSummary) {
    if summary.is_blocked() {
        warn!(candidate_tasks = summary.candidate_tasks,
            max_source_fragments = ?options.max_source_fragments,
            max_source_rows = ?options.max_source_rows,
            max_source_bytes = ?options.max_source_bytes,
            limiting_budgets = ?summary.limiting_budgets,
            first_task_source_rows = ?summary.next_task_source_rows,
            first_task_source_fragments = ?summary.next_task_source_fragments,
            first_task_source_bytes = ?summary.next_task_source_bytes,
            "Compaction source budget cannot admit the first eligible task");
    }
}

/// Returns the total size in bytes of a task's source data and overlay files.
///
/// Files whose fields are all absent from `schema_field_ids` only back
/// dropped columns; compaction does not read them, so they are neither
/// counted nor required to have a recorded size. A column repack reads only
/// the files holding the columns it moves, and no overlay, so only those
/// files count.
/// Only sizes recorded in the manifest are used rather than issuing metadata
/// requests against object storage, which would turn planning into one round
/// trip per file. A missing size returns `None` only when `allow_missing_size`
/// is true; otherwise it is an error. Deletion files are not counted.
fn task_source_bytes(
    task: &TaskData,
    schema: &lance_core::datatypes::Schema,
    schema_field_ids: &HashSet<i32>,
    allow_missing_size: bool,
) -> Result<Option<u64>> {
    // The field ids a task reads: every schema field, or a repack's columns.
    let read_ids: Cow<'_, HashSet<i32>> = match &task.kind {
        CompactionTaskKind::RewriteFragments => Cow::Borrowed(schema_field_ids),
        CompactionTaskKind::RepackColumns { files } => {
            let columns: Vec<i32> = files.iter().flatten().copied().collect();
            Cow::Owned(
                schema
                    .project_by_ids(&columns, true)
                    .field_ids()
                    .into_iter()
                    .collect(),
            )
        }
    };
    let reads_overlays = task.kind == CompactionTaskKind::RewriteFragments;
    let mut total_bytes = 0_u64;
    for fragment in &task.fragments {
        let overlay_files = fragment
            .overlays
            .iter()
            .filter(|_| reads_overlays)
            .map(|overlay| &overlay.data_file);
        for data_file in fragment.files.iter().chain(overlay_files) {
            if !data_file
                .fields
                .iter()
                .any(|field_id| read_ids.contains(field_id))
            {
                continue;
            }
            let Some(size) = data_file.file_size_bytes.get() else {
                if allow_missing_size {
                    return Ok(None);
                }
                return Err(Error::invalid_input(format!(
                    "max_source_bytes is set but file '{}' of fragment {} has no size recorded \
                     in the manifest; unset max_source_bytes to compact this dataset",
                    data_file.path, fragment.id
                )));
            };
            total_bytes = total_bytes.saturating_add(size.get());
        }
    }
    Ok(Some(total_bytes))
}

#[derive(Debug, Clone)]
#[doc(hidden)]
pub enum CompactionCandidacy {
    /// Compact the fragment if it has neighbors that are also candidates
    CompactWithNeighbors,
    /// Compact the fragment regardless.
    CompactItself,
}

/// Internal struct used for planning compaction.
#[doc(hidden)]
pub struct CandidateBin {
    pub fragments: Vec<Fragment>,
    /// Where these fragments sit in the sequence this run binned, not in the
    /// manifest: the whole-dataset planner counts the fragments it considered,
    /// and grouped planning counts within the group's own run. Only
    /// [`Self::split_for_size`] and the planning logs read it, both of which
    /// just need the ranges of one run to partition that run.
    pub pos_range: Range<usize>,
    pub candidacy: Vec<CompactionCandidacy>,
    pub row_counts: Vec<usize>,
    pub indices: Vec<usize>,
}

impl CandidateBin {
    /// Return true if compacting these fragments wouldn't do anything.
    pub fn is_noop(&self) -> bool {
        if self.fragments.is_empty() {
            return true;
        }
        // If there's only one fragment, it's a noop if it's not CompactItself
        if self.fragments.len() == 1 {
            matches!(self.candidacy[0], CompactionCandidacy::CompactWithNeighbors)
        } else {
            false
        }
    }

    /// Apply HBase/Paimon-style size-tiered ratio guard and minimum-fragment
    /// threshold to a candidate bin.
    ///
    /// Leading `CompactWithNeighbors` fragments whose size exceeds
    /// `ratio * sum(following_fragments)` are trimmed out so large L1/L2
    /// fragments are never rewritten just to absorb a small L0 tail.
    /// Fragments marked `CompactItself` are never trimmed and always admit the
    /// bin regardless of `min_fragments_to_compact`.
    pub fn apply_size_tier_policy(
        mut self,
        min_fragments_to_compact: Option<usize>,
        compaction_size_ratio: Option<f32>,
        schema_field_ids: &HashSet<i32>,
    ) -> Option<Self> {
        if min_fragments_to_compact.is_none() && compaction_size_ratio.is_none() {
            return Some(self);
        }

        let has_compact_itself = self
            .candidacy
            .iter()
            .any(|c| matches!(c, CompactionCandidacy::CompactItself));

        if let Some(ratio) = compaction_size_ratio
            && self.fragments.len() > 1
        {
            // Compare in bytes only when every fragment in the bin has a known
            // single-file byte size; otherwise fall back to row counts for the
            // whole bin so byte and row units are never mixed.
            let sizes: Vec<u128> = self
                .fragments
                .iter()
                .map(|frag| fragment_file_bytes(frag, schema_field_ids).map(u128::from))
                .collect::<Option<Vec<u128>>>()
                .unwrap_or_else(|| {
                    self.row_counts
                        .iter()
                        .map(|&rows| u128::from(rows.max(1) as u64))
                        .collect()
                });

            let mut suffix_sum: u128 = sizes.iter().copied().sum();
            let mut trim_prefix = 0_usize;
            let min_keep = min_fragments_to_compact.unwrap_or(2);
            while trim_prefix < self.fragments.len() {
                if matches!(
                    self.candidacy[trim_prefix],
                    CompactionCandidacy::CompactItself
                ) {
                    break;
                }
                let remaining_after = self.fragments.len() - trim_prefix - 1;
                if remaining_after == 0 {
                    break;
                }
                let current = sizes[trim_prefix];
                let rest_sum = suffix_sum - current;
                // Trim leading large fragment if current > ratio * rest_sum.
                if (current as f64) > (ratio as f64) * (rest_sum as f64) {
                    suffix_sum = rest_sum;
                    trim_prefix += 1;
                    // Stop trimming once remaining fragments drop below min_keep
                    // unless another CompactItself sits later in the bin.
                    if self.fragments.len() - trim_prefix < min_keep && !has_compact_itself {
                        return None;
                    }
                } else {
                    break;
                }
            }
            if trim_prefix > 0 {
                self.fragments.drain(..trim_prefix);
                self.candidacy.drain(..trim_prefix);
                self.row_counts.drain(..trim_prefix);
                self.pos_range.start += trim_prefix;
            }
        }

        if let Some(min_frags) = min_fragments_to_compact {
            let still_has_compact_itself = self
                .candidacy
                .iter()
                .any(|c| matches!(c, CompactionCandidacy::CompactItself));
            if !still_has_compact_itself && self.fragments.len() < min_frags {
                return None;
            }
        }

        Some(self)
    }

    /// Split into one or more bins with at least `min_num_rows` in them.
    pub fn split_for_size(self, min_num_rows: usize) -> Vec<Self> {
        let total_rows = self.row_counts.iter().sum::<usize>();
        let mut remaining_rows = total_rows;
        let mut current_rows = 0;
        let mut current_len = 0;
        let mut split_lengths = Vec::new();

        for row_count in &self.row_counts {
            current_rows += *row_count;
            current_len += 1;
            remaining_rows -= *row_count;

            // Only split once the current bin is large enough and there is
            // enough left over to form another worthwhile non-empty bin.
            if current_rows >= min_num_rows && remaining_rows > 0 && remaining_rows >= min_num_rows
            {
                split_lengths.push(current_len);
                current_rows = 0;
                current_len = 0;
            }
        }

        if split_lengths.is_empty() {
            return vec![self];
        }

        let mut bins = Vec::with_capacity(split_lengths.len() + 1);
        let mut fragments = self.fragments.into_iter();
        let mut candidacy = self.candidacy.into_iter();
        let mut row_counts = self.row_counts.into_iter();
        let mut pos_start = self.pos_range.start;

        for bin_len in split_lengths {
            bins.push(Self {
                fragments: fragments.by_ref().take(bin_len).collect(),
                pos_range: pos_start..(pos_start + bin_len),
                candidacy: candidacy.by_ref().take(bin_len).collect(),
                row_counts: row_counts.by_ref().take(bin_len).collect(),
                // By the time we are splitting for size we are done considering indices
                indices: Vec::new(),
            });
            pos_start += bin_len;
        }

        bins.push(Self {
            fragments: fragments.collect(),
            pos_range: pos_start..self.pos_range.end,
            candidacy: candidacy.collect(),
            row_counts: row_counts.collect(),
            indices: self.indices,
        });

        bins
    }
}

async fn load_index_fragmaps(
    dataset: &Table,
    can_merge_vector_segments: bool,
    candidate_windows: &[RoaringBitmap],
    hooks: &CompactionHooks<'_>,
    mut diagnostics: Option<&mut IndexSplitDiagnostics>,
) -> Result<Vec<RoaringBitmap>> {
    // A rewrite group must respect the coverage of every user segment,
    // including opaque indices a query could not use.
    let indices = load_all_indices(dataset, hooks.commit_index.as_deref()).await?;
    let mut segments = Vec::with_capacity(indices.len());
    for index in indices.iter().filter(|index| !is_system_index(index)) {
        segments.push(CompactionIndexSegment {
            index,
            coverage: index_fragment_coverage(dataset, index).await?,
        });
    }

    let mut merge_group_by_id = HashMap::new();
    let mut index_fragmaps = Vec::with_capacity(segments.len());
    if can_merge_vector_segments && let Some(hook) = hooks.index {
        let merge_groups = hook
            .merge_index_segments(dataset, &segments, candidate_windows)
            .await;
        for group in merge_groups {
            for id in group {
                merge_group_by_id.insert(id, index_fragmaps.len());
            }
            index_fragmaps.push(RoaringBitmap::new());
        }
    }

    for segment in segments {
        let position = if let Some(&group) = merge_group_by_id.get(&segment.index.uuid) {
            index_fragmaps[group] |= segment.coverage;
            group
        } else {
            let position = index_fragmaps.len();
            index_fragmaps.push(segment.coverage);
            position
        };
        if let Some(stats) = &mut diagnostics {
            stats.record_segment(position, segment.index);
        }
    }
    Ok(index_fragmaps)
}

/// The fragments an index segment covers, reconstructing the coverage of a
/// legacy segment that predates the bitmap from the dataset it was written
/// against.
async fn index_fragment_coverage(dataset: &Table, index: &IndexMetadata) -> Result<RoaringBitmap> {
    if let Some(fragment_bitmap) = index.fragment_bitmap.as_ref() {
        return Ok(fragment_bitmap.clone());
    }

    let dataset_at_index = dataset.checkout_version(index.dataset_version).await?;
    let mut coverage = RoaringBitmap::new();
    if let Some(max) = dataset_at_index.manifest.max_fragment_id {
        coverage.insert_range(0..=max);
    }
    // Stored bitmaps are already translated by load_all_indices. The legacy
    // fallback reconstructs an old bitmap, so project it through v0 history.
    if let Some(history) = legacy_frag_reuse_index(dataset).await? {
        history.remap_fragment_bitmap_for_index(&mut coverage, &index.name)?;
    }
    Ok(coverage)
}

/// Find coverage whose indices require an engine to follow moved rows.
async fn unremappable_index_coverage(
    dataset: &Table,
    hooks: &CompactionHooks<'_>,
    no_remapper_factory: bool,
) -> Result<Vec<(String, RoaringBitmap)>> {
    // Stable row IDs do not make an unreadable index safe to rewrite: its
    // entries may be physical row addresses. Preserve its covered fragments
    // instead of letting manifest maintenance strip the index's coverage.
    let is_usable = index_usability(hooks.commit_index.as_deref());
    let indices = load_all_indices(dataset, hooks.commit_index.as_deref()).await?;
    let mut coverage = Vec::new();
    for index in indices.iter().filter(|index| !is_system_index(index)) {
        if hooks.index.is_none() || no_remapper_factory || !is_usable(index) {
            coverage.push((
                index.name.clone(),
                index_fragment_coverage(dataset, index).await?,
            ));
        }
    }
    Ok(coverage)
}

/// Refuse a plan that rewrites fragments an index this build cannot read covers.
///
/// [`DefaultCompactionPlanner`] keeps those fragments out of the plan, but
/// nothing forces a caller through it: `compact_files_with_planner` takes any
/// planner, [`CompactionPlan`] is public and serializable, and a distributed
/// driver hands [`crate::optimize::commit_compaction`] results planned elsewhere. Committing such
/// a plan strands the index on fragment ids the rewrite deleted, so the commit
/// boundary checks coverage again.
pub(super) async fn reject_unremappable_rewrite(
    dataset: &Table,
    completed_tasks: &[RewriteResult],
    hooks: &CompactionHooks<'_>,
) -> Result<()> {
    let rewritten = completed_tasks
        .iter()
        .flat_map(|task| task.original_fragments.iter())
        .filter_map(|fragment| u32::try_from(fragment.id).ok())
        .collect::<RoaringBitmap>();

    for (name, covered) in
        unremappable_index_coverage(dataset, hooks, hooks.remapper.is_none()).await?
    {
        let blocked = covered & &rewritten;
        if !blocked.is_empty() {
            return Err(Error::invalid_input(format!(
                "compaction would rewrite fragment(s) {:?}, which index {:?} covers. This build \
                 has no reader for that index, so it cannot be remapped onto the rewritten \
                 fragments and the commit would leave it addressing rows that no longer exist. \
                 Plan with DefaultCompactionPlanner, which holds those fragments back, \
                 or compact from a build that can read the index.",
                blocked.iter().collect::<Vec<_>>(),
                name,
            )));
        }
    }
    Ok(())
}

pub async fn plan_compaction(
    dataset: &Table,
    options: &CompactionOptions,
) -> Result<CompactionPlan> {
    let planner = DefaultCompactionPlanner::new(options.clone())?;
    planner.plan(dataset).await
}

/// Ask the host whether an eager remap would consume row addresses.
pub(super) async fn needs_row_addrs(dataset: &Table, hooks: &CompactionHooks<'_>) -> Result<bool> {
    match hooks.index {
        Some(hook) => hook.needs_row_addrs(dataset).await,
        None => Ok(false),
    }
}

pub(super) async fn ensure_frag_reuse_recording_allowed(
    dataset: &Table,
    hooks: &CompactionHooks<'_>,
) -> Result<()> {
    let indices = load_all_indices(dataset, hooks.commit_index.as_deref()).await?;
    validate_stable_row_id_recording_format(&dataset.manifest, &indices)?;
    if let Some(hook) = hooks.index {
        hook.validate_stable_row_id_recording(&indices)?;
    } else if indices.iter().any(|index| !is_system_index(index)) {
        return Err(Error::not_supported(
            "Cannot verify user indices on a stable-row-id table with fragment reuse",
        ));
    }
    Ok(())
}

async fn legacy_frag_reuse_index(
    dataset: &Table,
) -> Result<Option<Arc<lance_table::system_index::frag_reuse::CompactFragReuseIndex>>> {
    let indices = dataset.load_index_metadata().await?;
    let Some(entry) = indices
        .iter()
        .find(|index| index.name == FRAG_REUSE_INDEX_NAME)
    else {
        return Ok(None);
    };
    match entry.index_version {
        0 => Ok(Some(open_v0_frag_reuse_index(dataset, entry).await?)),
        1 => Ok(None),
        version => Err(Error::not_supported(format!(
            "FRI index_version {version} is unsupported. Please upgrade to a newer version",
        ))),
    }
}

/// Refuse an eager index remap while the table's fragment reuse index is not
/// fully drained, regardless of whether the table uses stable row ids.
///
/// A remappable index (e.g. BTree) is remapped by reading its persisted
/// pages' stored addresses directly and translating them with this
/// compaction's own old-to-new move map; it never composes that read with a
/// fragment reuse index's pending moves. If the table still carries one -- a
/// prior deferred compaction left addresses that only the FRI translates --
/// remapping now would write those untranslated addresses into the rebuilt
/// index and the manifest would then claim full coverage, silently dropping
/// every row the FRI still had to translate. Explicitly remapping the indices
/// and cleaning up the FRI first, or compacting with `defer_index_remap` set
/// instead, keeps the index's pages in step with its coverage.
pub(super) async fn reject_eager_remap_over_undrained_fri(dataset: &Table) -> Result<()> {
    if let Some(fri) = legacy_frag_reuse_index(dataset).await?
        && !fri.is_empty()
    {
        return Err(Error::not_supported(
            "Cannot eagerly compact while the fragment reuse index has pending remaps from \
             an earlier compaction. Continue compacting with defer_index_remap=true, or \
             explicitly remap the indices and clean up the fragment reuse index first. \
             optimize_indices alone may leave pending remaps.",
        ));
    }
    Ok(())
}

pub(super) async fn validate_fragment_groups_preserve_index_boundaries<'a>(
    dataset: &Table,
    groups: impl Iterator<Item = &'a [Fragment]>,
    hooks: &CompactionHooks<'_>,
) -> Result<()> {
    let indices = load_all_indices(dataset, hooks.commit_index.as_deref()).await?;
    let mut physical_index_boundaries = Vec::new();
    // Hosts can identify segments for which a partial rewrite is safe.
    for index in indices.iter().filter(|index| {
        !is_system_index(index)
            && hooks
                .index
                .is_none_or(|hook| hook.requires_whole_segment(dataset, index))
    }) {
        physical_index_boundaries.push((
            index.name.clone(),
            index.uuid,
            index_fragment_coverage(dataset, index).await?,
        ));
    }

    for (task_idx, fragments) in groups.enumerate() {
        let old_fragment_ids = fragments
            .iter()
            .map(|fragment| fragment.id)
            .collect::<Vec<_>>();
        for (index_name, segment_id, fragment_bitmap) in &physical_index_boundaries {
            let covered_fragment_ids = old_fragment_ids
                .iter()
                .copied()
                .filter(|fragment_id| {
                    u32::try_from(*fragment_id)
                        .is_ok_and(|fragment_id| fragment_bitmap.contains(fragment_id))
                })
                .collect::<Vec<_>>();
            if !covered_fragment_ids.is_empty()
                && covered_fragment_ids.len() != old_fragment_ids.len()
            {
                return Err(Error::invalid_input(format!(
                    "Compaction rewrite group {task_idx} with old fragments {old_fragment_ids:?} \
                     crosses the physical coverage boundary of index '{index_name}' segment \
                     {segment_id} (covered fragments {covered_fragment_ids:?}), but the selected \
                     remapper/publication path cannot atomically replace vector segments. \
                     Use a boundary-preserving DefaultCompactionPlanner plan, or select the \
                     a remapper with atomic segment replacement and eager address remapping"
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod size_tier_tests {
    use super::*;
    use lance_file::version::ConcreteFileVersion;
    use lance_io::utils::CachedFileSize;
    use lance_table::format::DataFile;

    fn make_frag(id: u64, file_bytes: u64, rows: usize) -> Fragment {
        let mut frag = Fragment::new(id);
        frag.files = vec![DataFile::new_unstarted(
            format!("{id}.lance"),
            ConcreteFileVersion::V2_2,
        )];
        frag.files[0].fields = vec![0].into();
        frag.files[0].file_size_bytes = CachedFileSize::new(file_bytes);
        frag.physical_rows = Some(rows);
        frag
    }

    fn make_bin(specs: &[(u64, u64, usize, CompactionCandidacy)]) -> CandidateBin {
        CandidateBin {
            fragments: specs
                .iter()
                .map(|&(id, bytes, rows, _)| make_frag(id, bytes, rows))
                .collect(),
            pos_range: 0..specs.len(),
            candidacy: specs.iter().map(|s| s.3.clone()).collect(),
            row_counts: specs.iter().map(|s| s.2).collect(),
            indices: Vec::new(),
        }
    }

    #[test]
    fn ratio_guard_trims_large_l1_fragment_and_compacts_l0_tail() {
        let schema_fields = HashSet::from([0_i32]);
        // 256 MiB L1 followed by four 20 MiB L0 fragments (sum = 80 MiB).
        // With ratio = 1.2, 256 > 1.2 * 80 (= 96), so L1 is preserved and only L0s compact.
        let mb = 1024 * 1024_u64;
        let bin = make_bin(&[
            (0, 256 * mb, 1400, CompactionCandidacy::CompactWithNeighbors),
            (1, 20 * mb, 110, CompactionCandidacy::CompactWithNeighbors),
            (2, 20 * mb, 110, CompactionCandidacy::CompactWithNeighbors),
            (3, 20 * mb, 110, CompactionCandidacy::CompactWithNeighbors),
            (4, 20 * mb, 110, CompactionCandidacy::CompactWithNeighbors),
        ]);
        let trimmed = bin
            .apply_size_tier_policy(Some(4), Some(1.2), &schema_fields)
            .expect("L0 tail meets min_fragments_to_compact=4");
        let ids: Vec<u64> = trimmed.fragments.iter().map(|f| f.id).collect();
        assert_eq!(ids, vec![1, 2, 3, 4]);
    }

    #[test]
    fn min_fragments_waits_for_enough_l0_files_unless_compact_itself() {
        let schema_fields = HashSet::from([0_i32]);
        let mb = 1024 * 1024_u64;
        let small_tail = make_bin(&[
            (0, 256 * mb, 1400, CompactionCandidacy::CompactWithNeighbors),
            (1, 20 * mb, 110, CompactionCandidacy::CompactWithNeighbors),
            (2, 20 * mb, 110, CompactionCandidacy::CompactWithNeighbors),
        ]);
        assert!(
            small_tail
                .apply_size_tier_policy(Some(4), Some(1.2), &schema_fields)
                .is_none()
        );

        // Once 3 more 80 MiB L1s accumulate behind the 256 MiB L1 (sum=240 MiB),
        // 256 <= 1.2 * 240 (= 288) -> all 4 merge into a 496 MiB L2 fragment.
        let tier_merge = make_bin(&[
            (0, 256 * mb, 1400, CompactionCandidacy::CompactWithNeighbors),
            (1, 80 * mb, 440, CompactionCandidacy::CompactWithNeighbors),
            (2, 80 * mb, 440, CompactionCandidacy::CompactWithNeighbors),
            (3, 80 * mb, 440, CompactionCandidacy::CompactWithNeighbors),
        ]);
        let merged = tier_merge
            .apply_size_tier_policy(Some(4), Some(1.2), &schema_fields)
            .expect("tier merge passes ratio guard");
        assert_eq!(merged.fragments.len(), 4);

        // CompactItself (e.g. deletion materialization) is never dropped by min_fragments.
        let with_deletions = make_bin(&[
            (0, 256 * mb, 1400, CompactionCandidacy::CompactItself),
            (1, 20 * mb, 110, CompactionCandidacy::CompactWithNeighbors),
        ]);
        let kept = with_deletions
            .apply_size_tier_policy(Some(4), Some(1.2), &schema_fields)
            .expect("CompactItself is always preserved");
        assert_eq!(kept.fragments[0].id, 0);
    }

    #[test]
    fn write_amplification_simulation_flat_vs_tiered() {
        // Simulate continuous ingestion with frequent background compaction ticks:
        // 32 ticks × 2 new 20 MiB L0 fragments per tick (1,280 MiB total), target = 512 MiB.
        let schema_fields = HashSet::from([0_i32]);
        let mb = 1024 * 1024_u64;
        let target_bytes = 512 * mb;

        let run_sim = |ratio: Option<f32>, min_frags: Option<usize>| -> (u64, usize) {
            let mut frags: Vec<(u64, u64)> = Vec::new(); // (id, bytes)
            let mut next_id = 0_u64;
            let mut compacted_bytes = 0_u64;
            for _tick in 0..32 {
                for _ in 0..2 {
                    frags.push((next_id, 20 * mb));
                    next_id += 1;
                }
                let candidates: Vec<_> = frags
                    .iter()
                    .enumerate()
                    .filter(|(_, (_, b))| *b < target_bytes)
                    .map(|(idx, &(id, b))| (idx, id, b))
                    .collect();
                if candidates.len() >= 2 {
                    let bin = make_bin(
                        &candidates
                            .iter()
                            .map(|&(_, id, b)| {
                                (
                                    id,
                                    b,
                                    (b / mb) as usize * 5,
                                    CompactionCandidacy::CompactWithNeighbors,
                                )
                            })
                            .collect::<Vec<_>>(),
                    );
                    if let Some(selected) =
                        bin.apply_size_tier_policy(min_frags, ratio, &schema_fields)
                    {
                        let sel_ids: HashSet<u64> =
                            selected.fragments.iter().map(|f| f.id).collect();
                        let merged_bytes: u64 = frags
                            .iter()
                            .filter(|(id, _)| sel_ids.contains(id))
                            .map(|(_, b)| *b)
                            .sum();
                        compacted_bytes += merged_bytes;
                        frags.retain(|(id, _)| !sel_ids.contains(id));
                        frags.push((next_id, merged_bytes));
                        next_id += 1;
                    }
                }
            }
            (compacted_bytes, frags.len())
        };

        let (flat_bytes, flat_frags) = run_sim(None, None);
        let (tiered_bytes, tiered_frags) = run_sim(Some(1.2), Some(4));
        tracing::info!(
            flat_mib = flat_bytes / mb,
            flat_frags,
            flat_rewrite_amp = flat_bytes as f64 / (1280 * mb) as f64,
            tiered_mib = tiered_bytes / mb,
            tiered_frags,
            tiered_rewrite_amp = tiered_bytes as f64 / (1280 * mb) as f64,
            "compaction simulation (1280 MiB ingested)"
        );
        // Under continuous background compaction, flat compaction rewrites growing
        // fragments on every tick (~6.3x rewrite); size-tiered ratio guard cuts
        // compaction write I/O by > 50% while keeping fragment count tiny.
        assert!(tiered_bytes > 0);
        assert!(
            tiered_bytes * 2 < flat_bytes,
            "expected tiered ({} MiB, {} frags) < half of flat ({} MiB, {} frags)",
            tiered_bytes / mb,
            tiered_frags,
            flat_bytes / mb,
            flat_frags
        );
        assert!(tiered_frags <= 8);
    }

    #[test]
    fn ratio_guard_uses_consistent_row_counts_for_mixed_fragment_layouts() {
        let schema_fields = HashSet::from([0_i32, 1_i32]);
        let mb = 1024 * 1024_u64;

        let make_multi_file_frag = |id: u64, rows: usize| -> Fragment {
            let mut frag = Fragment::new(id);
            let mut f0 =
                DataFile::new_unstarted(format!("{id}_a.lance"), ConcreteFileVersion::V2_2);
            f0.fields = vec![0].into();
            f0.file_size_bytes = CachedFileSize::new(10 * mb);
            let mut f1 =
                DataFile::new_unstarted(format!("{id}_b.lance"), ConcreteFileVersion::V2_2);
            f1.fields = vec![1].into();
            f1.file_size_bytes = CachedFileSize::new(10 * mb);
            frag.files = vec![f0, f1];
            frag.physical_rows = Some(rows);
            frag
        };

        // Four equal-sized 20 MiB / 100-row fragments where fragment 0 is single-file
        // (known byte size) and fragments 1..=3 are multi-file (unknown byte size).
        // Falling back to row counts for the whole bin yields [100, 100, 100, 100],
        // so fragment 0 is NOT falsely trimmed and all 4 fragments compact together.
        let mixed_equal = CandidateBin {
            fragments: vec![
                make_frag(0, 20 * mb, 100),
                make_multi_file_frag(1, 100),
                make_multi_file_frag(2, 100),
                make_multi_file_frag(3, 100),
            ],
            pos_range: 0..4,
            candidacy: vec![CompactionCandidacy::CompactWithNeighbors; 4],
            row_counts: vec![100, 100, 100, 100],
            indices: Vec::new(),
        };
        let kept = mixed_equal
            .apply_size_tier_policy(Some(4), Some(1.2), &schema_fields)
            .expect("consistent row-count fallback must not trim equal mixed-layout fragments");
        let kept_ids: Vec<u64> = kept.fragments.iter().map(|f| f.id).collect();
        assert_eq!(kept_ids, vec![0, 1, 2, 3]);

        // A genuinely disproportionate leading fragment (10,000 rows vs four 100-row
        // multi-file fragments) is still trimmed under the row-count fallback.
        let mixed_skewed = CandidateBin {
            fragments: vec![
                make_frag(0, 256 * mb, 10_000),
                make_multi_file_frag(1, 100),
                make_multi_file_frag(2, 100),
                make_multi_file_frag(3, 100),
                make_multi_file_frag(4, 100),
            ],
            pos_range: 0..5,
            candidacy: vec![CompactionCandidacy::CompactWithNeighbors; 5],
            row_counts: vec![10_000, 100, 100, 100, 100],
            indices: Vec::new(),
        };
        let trimmed = mixed_skewed
            .apply_size_tier_policy(Some(4), Some(1.2), &schema_fields)
            .expect("four small multi-file fragments still compact");
        let trimmed_ids: Vec<u64> = trimmed.fragments.iter().map(|f| f.id).collect();
        assert_eq!(trimmed_ids, vec![1, 2, 3, 4]);
    }
}
