// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use uuid::Uuid;

use crate::progress::{IndexBuildProgress, noop_progress};
use crate::resources::IndexBuildOptions;

/// Options for optimizing all indices.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct OptimizeOptions {
    /// Execution-only memory and scratch limits in bytes for the whole invocation.
    /// Dataset optimization currently refuses bounded execution.
    pub index_build_options: IndexBuildOptions,

    /// Maximum parallelism of compute-intensive stages during local index optimization.
    ///
    /// Must be greater than zero. `None` preserves the configured defaults.
    /// This limits current vector partition builders and scalar index workers.
    /// Legacy v1 vector writers retain their existing parallelism.
    /// It does not impose a process-wide CPU or thread limit: independent
    /// stages, I/O, and internal Rayon parallelism may still run concurrently.
    /// Only used by `Dataset::optimize_indices`, not by individually executed
    /// distributed planning, build, or merge tasks.
    pub num_threads: Option<usize>,

    /// Number of delta indices to merge for one column. Default: None.
    ///
    /// If `num_indices_to_merge` is None, lance will create a new delta index if no partition is split, otherwise it will merge all delta indices.
    /// If `num_indices_to_merge` is Some(N), the delta updates and latest N indices
    /// will be merged into one single index.
    ///
    /// It is up to the caller to decide how many indices to merge / keep. Callers can
    /// find out how many indices are there by calling `Dataset::index_statistics`.
    ///
    /// A common usage pattern will be that, the caller can keep a large snapshot of the index of the base version,
    /// and accumulate a few delta indices, then merge them into the snapshot.
    pub num_indices_to_merge: Option<usize>,

    /// Choose the number of segments to merge by their size, for each index.
    /// Default: unset.
    ///
    /// When set (finite and > 0.0, for example `1.5`), the oldest segments are
    /// left as they are for as long as each covers more than this many times
    /// the rows of all newer ones together. The rest is merged; new rows count
    /// as the newest segment. So a large segment is not written again to absorb
    /// a small append, while the number of segments stays logarithmic in the
    /// size of the table. `CompactionOptions::compaction_size_ratio` is the same
    /// rule for fragments.
    ///
    /// Older segments of a vector index that have another model are left as
    /// they are. With no segments to merge, a vector index may still rebalance
    /// its partitions, as with an unset `num_indices_to_merge`.
    ///
    /// Queries mask the deleted rows of a segment that stays, but a full-text
    /// index counts them in its BM25 statistics until the segment is merged.
    ///
    /// Cannot be combined with `num_indices_to_merge`, `retrain`, a
    /// consolidation or an upgrade.
    pub segment_size_ratio: Option<f32>,

    /// Allow automatic IVF partition splitting and joining with an explicit merge count.
    /// Default: false.
    ///
    /// With a positive merge count, rebalancing is restricted to the latest
    /// `num_indices_to_merge` segments. If no partition needs adjustment, those
    /// segments are still merged with new data.
    ///
    /// With a merge count of zero ([`Self::append`]), new data is still appended
    /// as a delta segment unless the new rows and the newest segments that share
    /// the newest segment's model leave a partition above or below the thresholds
    /// derived from the index's `target_partition_size`. Only then are those
    /// segments merged with the new rows into one rebalanced segment. Every
    /// oversized partition is split in the same pass, into enough pieces to reach
    /// the target size, so an index built on a small table keeps up as it grows.
    /// Vector indices only; other index types append as usual.
    ///
    /// With an unset merge count, automatic rebalancing remains enabled regardless of
    /// this option. It cannot be combined with [`Self::max_rows_per_task`] or
    /// [`Self::max_rows_per_segment`]: split builds must retain their reference model.
    pub enable_partition_rebalancing: bool,

    /// the index names to optimize. If None, all indices will be optimized.
    pub index_names: Option<Vec<String>>,

    /// whether to retrain the whole index. Default: false.
    ///
    /// If true, the index will be retrained based on the current data,
    /// `num_indices_to_merge` will be ignored, and all indices will be merged into one.
    /// If false, the index will be optimized by merging `num_indices_to_merge` indices.
    ///
    /// This is useful when the data distribution has changed significantly,
    /// and we want to retrain the index to improve the search quality.
    /// The index is rebuilt from the source data.
    ///
    /// NOTE: only vector indices are retrained; scalar and full-text search
    /// indices are not.
    pub retrain: bool,

    /// Transaction properties to store with this commit.
    ///
    /// These key-value pairs are stored in the transaction file
    /// and can be read later to identify the source of the commit
    /// (e.g., job_id for tracking completed index jobs).
    pub transaction_properties: Option<Arc<HashMap<String, String>>>,

    /// Progress callback for index building during optimization.
    pub progress: Arc<dyn IndexBuildProgress>,

    /// Upper bound on the rows one build task covers. Default: unbounded.
    ///
    /// Unindexed fragments are packed into tasks of at most this many rows,
    /// and of at most `max_rows_per_segment`, since a task's output is never
    /// split (nor is a fragment); with neither set each index is one task.
    ///
    /// Setting either bound splits the build of every index that can merge
    /// segments, in `optimize_indices` as in the distributed plan, except an
    /// index whose committed segments still store row ids from before their
    /// type moved to the row-address domain: that cohort migrates in one task,
    /// because a split would rebuild only the segments it absorbs and the
    /// commit refuses a result that mixes both domains. The
    /// `lance::index::optimize` module documents how that differs.
    pub max_rows_per_task: Option<u64>,

    /// Upper bound on the rows one committed segment holds. Default: unbounded.
    ///
    /// Existing segments and new tasks are packed into output segments of at
    /// most this many rows; `None` merges everything into one segment. See
    /// `max_rows_per_task` for what setting it changes.
    pub max_rows_per_segment: Option<u64>,

    /// Consolidate the newest vector segments within this physical-row budget
    /// per logical index. At least two complete segments must fit; older segments
    /// and unindexed fragments are left untouched. Default: disabled.
    ///
    /// Compatible segments merge directly when consolidated partitions stay
    /// within the per-partition skew ceiling (`400,000` rows for flat IVF
    /// sub-indices; `2,097,152` rows for HNSW sub-indices) and memory bounds.
    /// Otherwise only the selected coverage is re-encoded using the newest
    /// selected segment's quantizer and centroids, selectively sub-splitting
    /// only oversized partitions via bounded local k-means if needed and
    /// failing closed with `NotSupported` if skew cannot be resolved within
    /// the partition cap (`max(K_ref, min(2 * K_ref, 8,000))`) or split depth.
    /// Each segment is charged the greater of its physical index
    /// entries and its current covered fragments' physical rows, including
    /// deleted rows. This bounds both direct merges and raw-vector scans.
    /// Cannot be combined with retraining, partition rebalancing, an explicit
    /// merge count, or `max_rows_per_segment`. `max_rows_per_task` may bound the
    /// re-encoding tasks, but fragments are indivisible and must fit that bound.
    pub max_rows_to_consolidate: Option<u64>,
    /// Consolidate these segments of one vector index instead of a bounded
    /// suffix; set with [`Self::consolidate_selected`]. Default: unset.
    pub segments_to_consolidate: Option<Vec<Uuid>>,
    /// Rebuild index segments that are behind the current minor version,
    /// within this physical-row budget per logical index; set with
    /// [`Self::upgrade`]. Default: disabled.
    pub max_rows_to_upgrade: Option<u64>,
}

impl Default for OptimizeOptions {
    fn default() -> Self {
        Self {
            index_build_options: IndexBuildOptions::default(),
            num_threads: None,
            num_indices_to_merge: None,
            segment_size_ratio: None,
            enable_partition_rebalancing: false,
            index_names: None,
            retrain: false,
            transaction_properties: None,
            progress: noop_progress(),
            max_rows_per_task: None,
            max_rows_per_segment: None,
            max_rows_to_consolidate: None,
            segments_to_consolidate: None,
            max_rows_to_upgrade: None,
        }
    }
}

impl OptimizeOptions {
    /// Set limits for the whole invocation, including all segments and merges.
    ///
    /// ```
    /// use lance_index::{optimize::OptimizeOptions, resources::IndexBuildOptions};
    /// let options = OptimizeOptions::new().with_index_build_options(IndexBuildOptions {
    ///     memory_limit_bytes: Some(256 * 1024 * 1024),
    ///     ..Default::default()
    /// });
    /// ```
    pub fn with_index_build_options(mut self, options: IndexBuildOptions) -> Self {
        self.index_build_options = options;
        self
    }

    /// Limit compute-stage parallelism for local index optimization.
    ///
    /// See [`Self::num_threads`] for the scope of the limit. Zero is rejected
    /// when optimization starts.
    ///
    /// ```
    /// use lance_index::optimize::OptimizeOptions;
    /// let options = OptimizeOptions::append().with_num_threads(2);
    /// assert_eq!(options.num_threads, Some(2));
    /// ```
    pub fn with_num_threads(mut self, num_threads: usize) -> Self {
        self.num_threads = Some(num_threads);
        self
    }

    pub fn new() -> Self {
        Self::default()
    }

    pub fn merge(num: usize) -> Self {
        Self {
            num_indices_to_merge: Some(num),
            index_names: None,
            ..Default::default()
        }
    }

    pub fn append() -> Self {
        Self {
            num_indices_to_merge: Some(0),
            index_names: None,
            ..Default::default()
        }
    }

    /// Consolidate a bounded suffix of each vector index without a full model
    /// retrain.
    ///
    /// Reuses the newest selected segment's quantizer and centroids directly
    /// whenever consolidated partitions stay within the per-partition skew
    /// ceiling (`400,000` rows for flat IVF sub-indices; `2,097,152` rows for
    /// HNSW sub-indices). If any consolidated partition exceeds that ceiling,
    /// consolidation selectively sub-splits only the oversized partition(s) via
    /// bounded local k-means while keeping the remaining centroids and
    /// quantizer intact. If skew cannot be resolved within the partition cap
    /// (`max(K_ref, min(2 * K_ref, 8,000))`) or split depth (for example,
    /// unsplittable zero-variance duplicates), planning fails closed with
    /// `NotSupported`; callers can fall back to `retrain` or
    /// [`Self::consolidate_selected`] with [`Self::max_rows_per_segment`].
    ///
    /// Unindexed rows remain available to ordinary queries and can be indexed
    /// separately with [`Self::append`]. A budget of zero is invalid.
    pub fn consolidate(max_rows: u64) -> Self {
        Self {
            max_rows_to_consolidate: Some(max_rows),
            ..Default::default()
        }
    }

    /// Consolidate the named segments of one vector index, wherever they sit.
    ///
    /// Segments that share one model merge directly when compatible (single
    /// output segment, no partial deletions or overlay refresh, and within the
    /// per-partition skew ceiling and memory bounds); otherwise they are
    /// re-encoded using its quantizer and centroids (selectively sub-splitting
    /// only oversized partitions above the per-partition skew ceiling, and
    /// failing closed with `NotSupported` if skew cannot be resolved within
    /// the partition cap or split depth). Segments with different models are
    /// retrained on the selected rows, since encoding data under a model
    /// trained on other data loses recall. Re-encoding drops deleted rows.
    /// Output is one segment, or segments of at most
    /// [`Self::max_rows_per_segment`] live rows; a fragment larger than that is
    /// an output of its own. The selection is not bounded by a row budget, and
    /// segments the index no longer has are skipped.
    pub fn consolidate_selected(index_name: impl Into<String>, segments: Vec<Uuid>) -> Self {
        Self {
            index_names: Some(vec![index_name.into()]),
            segments_to_consolidate: Some(segments),
            ..Default::default()
        }
    }

    /// Bring index segments written in an older layout up to date.
    ///
    /// Each segment the index statistics report as behind is rebuilt from the
    /// rows of the fragments it covers by the current writer, and replaced by
    /// one segment. A vector segment keeps its model, as with
    /// [`Self::consolidate_selected`]; a scalar or full-text segment is built
    /// again with its own parameters. Segments are taken oldest first and
    /// charged the physical rows of those fragments (a vector segment as
    /// [`Self::max_rows_to_consolidate`] charges it). Segments that are
    /// current and unindexed fragments are left alone.
    ///
    /// `max_rows` is a hard cap per index: a segment that does not fit what is
    /// left waits, and one larger than `max_rows` waits until a pass is given
    /// a budget it fits. A budget of zero is invalid.
    ///
    /// An upgrade keeps the segments of an index as they are: each rebuilt
    /// segment is replaced by one segment over the same fragments. Only
    /// segments whose rows a compaction put in the same fragment, or whose
    /// recorded coverage overlaps, are rebuilt into one.
    ///
    /// Only a table that tracks minor versions has segments to upgrade (see
    /// `Dataset::start_tracking_index_minor_versions`). An upgrade never
    /// changes a segment's index version: a segment at an older one is left
    /// alone, as is any segment sharing fragments with it.
    ///
    /// [`Self::max_rows_per_task`] splits a rebuild as it splits an ordinary
    /// optimize: a fragment over the bound is a task of its own, and a type
    /// that cannot merge task outputs is rebuilt in one task.
    ///
    /// A segment under a tagged fragment reuse history, awaiting a
    /// compaction remap, or without recorded coverage is rebuilt over the
    /// fragments its rows are in now (for the last, the fragments no other
    /// segment covers), and a vector segment in that state is retrained.
    ///
    /// ```
    /// use lance_index::optimize::OptimizeOptions;
    /// let options = OptimizeOptions::upgrade(1_000_000);
    /// assert_eq!(options.max_rows_to_upgrade, Some(1_000_000));
    /// ```
    pub fn upgrade(max_rows: u64) -> Self {
        Self {
            max_rows_to_upgrade: Some(max_rows),
            ..Default::default()
        }
    }

    pub fn retrain() -> Self {
        Self {
            num_indices_to_merge: None,
            index_names: None,
            retrain: true,
            ..Default::default()
        }
    }

    pub fn num_indices_to_merge(mut self, num: Option<usize>) -> Self {
        self.num_indices_to_merge = num;
        self
    }

    /// Merge the newest segments and leave large older ones as they are; see
    /// the field [`Self::segment_size_ratio`].
    ///
    /// ```
    /// use lance_index::optimize::OptimizeOptions;
    /// let options = OptimizeOptions::default().segment_size_ratio(Some(1.5));
    /// assert_eq!(options.segment_size_ratio, Some(1.5));
    /// ```
    pub fn segment_size_ratio(mut self, ratio: Option<f32>) -> Self {
        self.segment_size_ratio = ratio;
        self
    }

    /// Enable automatic IVF partition splitting and joining within the merge window.
    ///
    /// For example, `OptimizeOptions::merge(1).with_partition_rebalancing()` merges
    /// new data into the latest segment and adjusts its partitions when needed.
    /// Earlier segments keep their existing models and files.
    ///
    /// `OptimizeOptions::append().with_partition_rebalancing()` appends a delta
    /// segment and rebalances only when a partition outgrows the index's target
    /// size; see [`Self::enable_partition_rebalancing`].
    ///
    /// ```
    /// use lance_index::optimize::OptimizeOptions;
    /// let options = OptimizeOptions::append().with_partition_rebalancing();
    /// assert_eq!(options.num_indices_to_merge, Some(0));
    /// assert!(options.enable_partition_rebalancing);
    /// ```
    pub fn with_partition_rebalancing(mut self) -> Self {
        self.enable_partition_rebalancing = true;
        self
    }

    pub fn index_names(mut self, names: Vec<String>) -> Self {
        self.index_names = Some(names);
        self
    }

    /// Set transaction properties to store in the commit manifest.
    pub fn transaction_properties(mut self, properties: HashMap<String, String>) -> Self {
        self.transaction_properties = Some(Arc::new(properties));
        self
    }

    /// Set progress callback for index building during optimization.
    pub fn progress(mut self, progress: Arc<dyn IndexBuildProgress>) -> Self {
        self.progress = progress;
        self
    }

    /// Bound the rows one build task covers.
    pub fn max_rows_per_task(mut self, rows: Option<u64>) -> Self {
        self.max_rows_per_task = rows;
        self
    }

    /// Bound the rows one committed segment holds.
    pub fn max_rows_per_segment(mut self, rows: Option<u64>) -> Self {
        self.max_rows_per_segment = rows;
        self
    }
}
