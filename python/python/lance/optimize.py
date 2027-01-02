# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

from dataclasses import dataclass
from typing import Literal, NamedTuple, Optional, TypedDict

# Re-exported from native module. See src/dataset/optimize.rs and
# src/dataset/optimize_indices.rs for implementation.
from .lance import Compaction as Compaction
from .lance import CompactionMetrics as CompactionMetrics
from .lance import CompactionPlan as CompactionPlan
from .lance import CompactionTask as CompactionTask
from .lance import IndexSegmentResult as IndexSegmentResult
from .lance import OptimizeIndexMerge as OptimizeIndexMerge
from .lance import OptimizeIndexTask as OptimizeIndexTask
from .lance import OptimizeIndices as OptimizeIndices
from .lance import OptimizeIndicesPlan as OptimizeIndicesPlan
from .lance import PackEvacuationMetrics as PackEvacuationMetrics
from .lance import RewriteResult as RewriteResult


@dataclass(frozen=True)
class SourceBudgetSummary:
    """Source work considered and admitted for one compaction plan.

    ``candidate_tasks`` counts eligible tasks before budgets apply. Selected
    totals count admitted tasks, live rows, source fragments and source bytes.
    The next-task fields describe the first excluded task and are ``None``
    when every candidate fits. Add its requirements to the selected totals
    to find the budgets needed to admit it in the same run.

    Bytes count source data and overlay files under ``max_source_bytes``.
    An empty plan with a byte limit selects zero bytes. Without a byte limit
    both byte counts are ``None``. A missing source size raises an error in
    hard byte mode. Soft mode can admit an unmeasurable first task with
    ``selected_source_bytes=None``. After an oversized or unmeasurable first
    task it leaves the next task's bytes unmeasured.

    ``limiting_budgets`` names the limits that stopped admission.
    ``budget_exhausted`` means a budget held back eligible work.
    ``is_blocked`` means it held back even the first task.
    """

    candidate_tasks: int
    selected_tasks: int
    selected_source_rows: int
    selected_source_fragments: int
    selected_source_bytes: Optional[int]
    next_task_source_rows: Optional[int]
    next_task_source_fragments: Optional[int]
    next_task_source_bytes: Optional[int]
    limiting_budgets: tuple[Literal["fragments", "rows", "bytes"], ...]
    is_blocked: bool
    budget_exhausted: bool


class CompactionPlanningResult(NamedTuple):
    """A worker-ready plan and the source budgets applied to its candidates."""

    plan: CompactionPlan
    source_budget: SourceBudgetSummary


class CompactionPhaseOutcome(NamedTuple):
    """Publication evidence for one data phase of this commit invocation."""

    status: Literal["not_published", "unknown", "published"]
    version: Optional[int]
    metrics: Optional[CompactionMetrics]


class CompactionCommitError(OSError):
    """A distributed commit failed. Published phases carry a version and metrics.

    Inspect ``rewrite`` and ``repack`` to report completed work. An unknown phase
    may have published even if the caller's dataset has not advanced. Reopen
    the dataset and plan fresh work after a conflict. The original exception
    is available as ``__cause__``.
    """

    def __init__(
        self,
        cause: OSError,
        rewrite: CompactionPhaseOutcome,
        repack: CompactionPhaseOutcome,
    ) -> None:
        super().__init__(str(cause))
        self.__cause__ = cause
        self.rewrite = rewrite
        self.repack = repack

    def __reduce__(self):
        return type(self), (self.__cause__, self.rewrite, self.repack)


class CompactionOptions(TypedDict, total=False):
    """Options for compaction."""

    target_rows_per_fragment: Optional[int]
    """
    The target number of rows per fragment. This is the number of rows
    that will be in each fragment after compaction. (default: 1024*1024)
    """
    max_rows_per_group: Optional[int]
    """
    Max number of rows per group. This does not affect which fragments
    need compaction, but does affect how they are re-written if selected.
    (default: 1024)
    """
    max_bytes_per_file: Optional[int]
    """
    Maximum bytes per output file. Defaults to the dataset config value, or the
    `writer's default <https://docs.rs/lance/latest/lance/dataset/write/struct.WriteParams.html#structfield.max_bytes_per_file>`_.
    """
    min_bytes_per_file: Optional[int]
    """
    Files at or above this size are excluded from small-file compaction.
    When omitted or None, defaults to the dataset config value, or 95% of
    :attr:`max_bytes_per_file`.
    Must be greater than zero and no greater than that limit.
    Files needing cleanup may still be compacted.
    Example: ``Compaction.plan(ds, {"min_bytes_per_file": 512 * 1024 * 1024})``.
    """
    materialize_deletions: Optional[bool]
    """
    Whether to compact fragments with soft deleted rows so they are no
    longer present in the file. (default: True)
    """
    materialize_deletions_threshold: Optional[float]
    """
    The fraction of original rows that are soft deleted in a fragment
    before the fragment is a candidate for compaction.
    (default: 0.1 = 10%)
    """
    num_threads: Optional[int]
    """
    The number of threads to use when performing compaction. If not
    specified, defaults to the number of cores on the machine.
    """
    batch_size: Optional[int]
    """
    The batch size to use when scanning input fragments.  You may want
    to reduce this if you are running out of memory during compaction.

    The default will use the same default from ``scanner``.
    """
    data_cache_bytes: Optional[int]
    """
    Total budget in bytes for buffering column data in each output file writer
    during re-encoding. Divided evenly among cache-owning field encoders,
    including nested fields. Omitted or None uses the Rust writer default of
    8 MiB per cache owner. Must be non-negative; zero is allowed. Does not
    affect binary copy or input scanner buffers.
    Example: ``Compaction.plan(ds, {"data_cache_bytes": 4 * 1024 * 1024})``.
    """
    io_buffer_size: Optional[int]
    """
    The number of bytes to allow to queue up in the I/O buffer when scanning
    input fragments.  Column repacks read with it too; binary-copy rewrites do
    not (see ``binary_copy_read_batch_bytes``).  Increasing this can avoid a
    deadlock that occurs when a single batch of data is larger than the I/O
    buffer size.

    The default will use the same default from ``scanner``.
    """
    compaction_mode: Optional[
        Literal["reencode", "try_binary_copy", "force_binary_copy"]
    ]
    """
    The compaction mode to use. Valid values:

    - ``"reencode"``: Decode and re-encode data (default).
    - ``"try_binary_copy"``: Try binary copy if fragments are compatible,
      fall back to reencode otherwise.
    - ``"force_binary_copy"``: Use binary copy or fail if fragments are
      not compatible.
    """
    binary_copy_read_batch_bytes: Optional[int]
    """
    The batch size in bytes for reading during binary copy operations.
    Controls how much data is read at once when performing binary copy.
    (default: 16MB)
    """
    defer_index_remap: Optional[bool]
    """
    Whether to defer index remapping during compaction (default: False).

    On a dataset with stable row IDs, every index must store row addresses
    and apply the fragment reuse index. Current built-in scalar indices
    (including FM, MinHash LSH, and JSON over compatible address-domain scalar
    targets) support deferred remapping when they store row addresses; vector
    indices store stable row IDs by default. The first deferred compaction makes
    the dataset unreadable by Lance releases older than 17. See the
    ``defer_index_remap`` argument of ``DatasetOptimizer.compact_files`` for
    the details.
    """
    max_source_fragments: Optional[int]
    """
    Maximum number of source fragments to compact in a single run. Tasks
    are included until adding the next task would exceed this limit,
    allowing for incremental compaction (e.g., compact 20 fragments at a
    time). Rewrite tasks are admitted first, in fragment order, then repack
    tasks.
    (default: None, no limit)
    """
    max_source_rows: Optional[int]
    """
    Maximum number of source rows to compact in a single run. Rows are
    counted as live rows (physical rows minus soft-deleted rows). Tasks
    are included until adding the next task would exceed this limit.
    (default: None, no limit)
    """
    max_source_bytes: Optional[int]
    """
    Maximum number of source bytes to compact in a single run, measured as
    the total size of the source fragments' data and overlay files (for a
    column repack, only the data files holding the columns it moves). Tasks
    are included until adding the next task would exceed this limit.
    Blob v2 payloads live in separate blob files and are not counted, so
    this is not a cap on total compaction I/O for datasets with blob
    columns.
    (default: None, no limit)
    """
    source_budget_mode: Optional[Literal["hard", "soft"]]
    """
    Controls how all configured max-source budgets are applied to cumulative
    totals across the tasks selected for one plan. ``"hard"`` rejects a task
    when adding it would exceed any cumulative budget and is the default.
    ``"soft"`` always admits the first task. If that task exceeds a budget,
    the plan stops there; otherwise later tasks use the same cumulative checks
    as ``"hard"``. If a byte budget is set but the first task has a source
    file without a recorded size, ``"soft"`` admits that task and stops;
    ``"hard"`` reports an error.
    """
    excluded_fragment_ids: Optional[list[int]]
    """
    Fragment IDs to exclude from compaction planning. Excluded fragments
    remain unchanged and act as boundaries, so fragments on opposite sides
    are not combined into the same task. Duplicate and unknown IDs are
    ignored. (default: None)
    """
    max_overlays_per_fragment: Optional[int]
    """
    Maximum number of data overlays a fragment may carry before it is rewritten
    into a fresh fragment with its overlays materialized into the base data.
    Set to 0 to fold every fragment carrying an overlay. Disabling the trigger
    entirely is a table config setting (``"none"``), not a per-call value.
    (default: the table config ``lance.compaction.max_overlays_per_fragment``,
    else 10)
    """
    max_data_files_per_fragment: Optional[int]
    """
    Maximum number of data files a fragment may hold columns in before its
    columns are repacked into fewer files. Each ``add_columns`` backfill adds
    one file per fragment. A repack rewrites only the columns that move and
    keeps rows, fragment ids and indices as they are. (default: the table config
    ``lance.compaction.max_data_files_per_fragment``, else None)
    """
    min_dead_bytes_ratio: Optional[float]
    """
    Reclaim dead columns only when the share of a data file's bytes that no
    live column occupies is at least this ratio. Counted per file, in bytes.
    Only used with ``reclaim_dead_columns=True`` and ignored otherwise.
    (default: the table config ``lance.compaction.min_dead_bytes_ratio``, else
    reclaim any dead slot)
    """
    reclaim_dead_columns: bool
    """
    Repack one eligible V2 file per fragment holding both live and dead
    columns. Whole-fragment rewrites take precedence. Requires a scope that
    allows repacks and a mode that allows re-encoding. (default: False)
    """
    scope: Optional[Literal["all", "rewrite_fragments", "repack_columns"]]
    """
    Which tasks to plan: ``"rewrite_fragments"`` only rewrites fragments,
    ``"repack_columns"`` only repacks columns, ``"all"`` does both.
    ``"repack_columns"`` requires ``max_data_files_per_fragment`` or
    ``reclaim_dead_columns=True`` and refuses the ``"force_binary_copy"`` mode.
    (default: "all")
    """
    data_storage_version: Optional[str]
    """
    Output data file version, such as "2.2", "stable", or "next". If omitted,
    compaction uses the compaction config target when set, otherwise the dataset's
    default write version. It does not change that default.
    The planner fixes release selectors to exact versions before distributing
    tasks. V1/V2 cross-family targets are rejected. Binary copy requires matching
    input versions and no overlays; TryBinaryCopy reencodes ineligible inputs,
    while ForceBinaryCopy reports an error.
    """
    commit_message: Optional[str]
    """
    Message to store as ``__lance_commit_message`` in the transaction
    properties of the compaction commit(s). If both ``commit_message`` and
    ``transaction_properties`` contain ``__lance_commit_message``,
    ``commit_message`` takes precedence.
    """
    transaction_properties: Optional[dict[str, str]]
    """
    Optional key-value pairs to store on the compaction transaction(s),
    readable via :meth:`~lance.LanceDataset.read_transaction`.
    """
