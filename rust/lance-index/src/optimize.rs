// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use uuid::Uuid;

use crate::progress::{IndexBuildProgress, noop_progress};

/// Options for optimizing all indices.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct OptimizeOptions {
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

    /// Allow automatic IVF partition splitting and joining with an explicit merge count.
    /// Default: true.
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
    /// this option. A build split by [`Self::max_rows_per_task`] or
    /// [`Self::max_rows_per_segment`] and a consolidation never rebalance: their
    /// outputs must retain the reference model.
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
    /// Compatible segments merge directly. Otherwise only the selected coverage
    /// is re-encoded using the newest selected segment's full model, without
    /// training. Each segment is charged the greater of its physical index
    /// entries and its current covered fragments' physical rows, including
    /// deleted rows. This bounds both direct merges and raw-vector scans.
    /// Cannot be combined with retraining, an explicit merge count, or
    /// `max_rows_per_segment`. `max_rows_per_task` may bound the
    /// re-encoding tasks, but fragments are indivisible and must fit that bound.
    pub max_rows_to_consolidate: Option<u64>,
    /// Consolidate these segments of one vector index instead of a bounded
    /// suffix; set with [`Self::consolidate_selected`]. Default: unset.
    pub segments_to_consolidate: Option<Vec<Uuid>>,
}

impl Default for OptimizeOptions {
    fn default() -> Self {
        Self {
            num_threads: None,
            num_indices_to_merge: None,
            enable_partition_rebalancing: true,
            index_names: None,
            retrain: false,
            transaction_properties: None,
            progress: noop_progress(),
            max_rows_per_task: None,
            max_rows_per_segment: None,
            max_rows_to_consolidate: None,
            segments_to_consolidate: None,
        }
    }
}

impl OptimizeOptions {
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

    /// Consolidate a bounded suffix of each vector index without training.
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
    /// Their rows are re-encoded, dropping deleted ones. Segments that share
    /// one model keep it; otherwise a new model is trained on the selected
    /// rows, since encoding data under a model trained on other data loses
    /// recall. Output is one segment, or segments of at most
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

    /// Enable automatic IVF partition splitting and joining within the merge window.
    /// This is the default; see [`Self::without_partition_rebalancing`].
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

    /// Keep the IVF partitions as they are under an explicit merge count; see
    /// [`Self::enable_partition_rebalancing`].
    ///
    /// ```
    /// use lance_index::optimize::OptimizeOptions;
    /// let options = OptimizeOptions::append().without_partition_rebalancing();
    /// assert!(!options.enable_partition_rebalancing);
    /// ```
    pub fn without_partition_rebalancing(mut self) -> Self {
        self.enable_partition_rebalancing = false;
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
