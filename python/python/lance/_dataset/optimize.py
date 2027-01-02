# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Dataset-wide maintenance operations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Literal, Optional, TypedDict

from ..lance import (
    Compaction,
    CompactionMetrics,
    PackEvacuationMetrics,
    _evacuate_blob_packs,
)

if TYPE_CHECKING:
    import uuid

    from ..dataset import LanceDataset


class AutoCleanupConfig(TypedDict):
    interval: int
    older_than_seconds: int


class DatasetOptimizer:
    def __init__(self, dataset: LanceDataset):
        self._dataset = dataset

    def compact_files(
        self,
        *,
        target_rows_per_fragment: Optional[int] = None,
        max_rows_per_group: Optional[int] = None,
        max_bytes_per_file: Optional[int] = None,
        min_bytes_per_file: Optional[int] = None,
        materialize_deletions: Optional[bool] = None,
        materialize_deletions_threshold: Optional[float] = None,
        defer_index_remap: Optional[bool] = None,
        num_threads: Optional[int] = None,
        batch_size: Optional[int] = None,
        compaction_mode: Optional[
            Literal["reencode", "try_binary_copy", "force_binary_copy"]
        ] = None,
        binary_copy_read_batch_bytes: Optional[int] = None,
        max_source_fragments: Optional[int] = None,
        max_source_rows: Optional[int] = None,
        max_source_bytes: Optional[int] = None,
        source_budget_mode: Optional[Literal["hard", "soft"]] = None,
        excluded_fragment_ids: Optional[list[int]] = None,
        data_storage_version: Optional[str] = None,
        max_overlays_per_fragment: Optional[int] = None,
        max_data_files_per_fragment: Optional[int] = None,
        min_dead_bytes_ratio: Optional[float] = None,
        reclaim_dead_columns: bool = False,
        scope: Optional[Literal["all", "rewrite_fragments", "repack_columns"]] = None,
        data_cache_bytes: Optional[int] = None,
        commit_message: Optional[str] = None,
        transaction_properties: Optional[dict[str, str]] = None,
    ) -> CompactionMetrics:
        """Compacts small files in the dataset, reducing total number of files.

        This does a few things:
         * Removes deleted rows from fragments
         * Removes dropped columns from fragments
         * Merges small fragments into larger ones
         * Repacks a fragment's columns into fewer data files, when
           ``max_data_files_per_fragment`` asks for it

        Compaction does not guarantee insertion order across the dataset.
        Each rewrite task preserves the relative order of surviving rows,
        but rewritten fragments receive new IDs. For example, if fragments
        0 and 1 merge into fragment 3 and fragment 2 stays unchanged, the
        manifest lists fragment 2 before fragment 3.

        This method only merges adjacent fragments, so a small fragment may
        remain unmerged if neither neighbor needs compaction.

        The dataset moves to the new version once the compaction commits. If
        another thread is using the dataset at that moment, it stays at its
        previous version and a warning is logged; call ``checkout_latest()``
        after that thread finishes to see the compacted fragments.

        Default values for these options can be stored in the dataset manifest
        config using keys prefixed with ``lance.compaction.``. For example,
        setting the config key ``lance.compaction.target_rows_per_fragment`` to
        ``"500000"`` will use 500,000 as the default target rows per fragment.
        Explicitly provided parameters take precedence over manifest config
        values, which in turn take precedence over hardcoded defaults.

        Supported config keys: ``lance.compaction.target_rows_per_fragment``,
        ``lance.compaction.max_rows_per_group``,
        ``lance.compaction.max_bytes_per_file``,
        ``lance.compaction.min_bytes_per_file``,
        ``lance.compaction.materialize_deletions``,
        ``lance.compaction.materialize_deletions_threshold``,
        ``lance.compaction.defer_index_remap``,
        ``lance.compaction.batch_size``,
        ``lance.compaction.compaction_mode``,
        ``lance.compaction.binary_copy_read_batch_bytes``,
        ``lance.compaction.max_source_fragments``,
        ``lance.compaction.max_source_rows``,
        ``lance.compaction.max_source_bytes``,
        ``lance.compaction.max_overlays_per_fragment``,
        ``lance.compaction.max_data_files_per_fragment``,
        ``lance.compaction.min_dead_bytes_ratio``,
        ``lance.compaction.source_budget_mode``,
        ``lance.compaction.data_storage_version``.

        Parameters
        ----------
        target_rows_per_fragment: int, optional
            The target number of rows per fragment. This is the number of rows
            that will be in each fragment after compaction. If not specified,
            uses the manifest config value, or 1024*1024.
        max_rows_per_group: int, optional
            Max number of rows per group. This does not affect which fragments
            need compaction, but does affect how they are re-written if selected.
            If not specified, uses the manifest config value, or 1024.

            This setting only affects datasets using the legacy storage format.
            The newer format does not require row groups.
        max_bytes_per_file: Optional[int], default None
            Maximum bytes per output file. See
            :attr:`lance.optimize.CompactionOptions.max_bytes_per_file`
            for defaults.
        min_bytes_per_file: int, optional
            Files at or above this size are excluded from small-file compaction.
            When omitted or None, defaults to the dataset config value, or 95% of
            :attr:`lance.optimize.CompactionOptions.max_bytes_per_file`.
            Must be greater than zero and no greater than that limit.
            Files needing cleanup may still be compacted.
            For example, ``compact_files(min_bytes_per_file=512 * 1024 * 1024)``.
        materialize_deletions: bool, optional
            Whether to compact fragments with soft deleted rows so they are no
            longer present in the file. If not specified, uses the manifest
            config value, or True.
        materialize_deletions_threshold: float, optional
            The fraction of original rows that are soft deleted in a fragment
            before the fragment is a candidate for compaction. If not specified,
            uses the manifest config value, or 0.1.
        defer_index_remap: bool, optional
            Whether to defer index remapping during compaction. If not specified,
            uses the manifest config value, or False.

            A dataset with stable row IDs can defer remapping only if every index
            stores row addresses and applies the fragment reuse index. The
            ``results_are_row_addrs`` flag in the ``segment_formats`` of
            ``dataset.stats.index_stats(name)`` checks only the first requirement.
            Current built-in scalar indices (including FM, MinHash LSH, and JSON
            indices over a compatible address-domain scalar target) satisfy both
            when built in the row-address domain. Older row-ID-domain segments
            can be rebuilt with ``create_scalar_index(..., replace=True)``, while
            vector indices store stable row IDs by default on these datasets.

            If either requirement fails, the error lists the blocking indices.
            Set ``defer_index_remap=False`` for eager compaction only if there
            are no pending remaps from an earlier compaction.

            The first deferred compaction on a dataset with stable row IDs also
            sets a feature flag. Lance releases older than 17 cannot open that
            version or any later one, even after the fragment reuse index is
            cleaned up.
        num_threads: int, optional
            The number of threads to use when performing compaction. If not
            specified, defaults to the number of cores on the machine.
        batch_size: int, optional
            The batch size to use when scanning input fragments.  You may want
            to reduce this if you are running out of memory during compaction.

            The default will use the same default from ``scanner``.
        compaction_mode: str, optional
            The compaction mode. Valid values:

            - ``"reencode"``: Decode and re-encode data (default).
            - ``"try_binary_copy"``: Try binary copy if fragments are
              compatible, fall back to reencode otherwise.
            - ``"force_binary_copy"``: Use binary copy or fail if fragments
              are not compatible.
        binary_copy_read_batch_bytes: int, optional
            The batch size in bytes for reading during binary copy operations.
            Controls how much data is read at once when performing binary copy.
            Defaults to 16MB.
        max_source_fragments: int, optional
            Maximum number of source fragments to compact in a single run.
            Compaction tasks are included until adding the next task would
            exceed this limit, allowing compaction to proceed incrementally.
            Fragments are processed oldest first. If not specified, uses the
            manifest config value, or applies no limit.
        max_source_rows: int, optional
            Maximum number of source rows to compact in a single run. Rows are
            counted as live rows (physical rows minus soft-deleted rows).
            Tasks are included until adding the next task would exceed this
            limit.
        max_source_bytes: int, optional
            Maximum number of source bytes to compact in a single run,
            measured as the total size of the source fragments' data and
            overlay files. Tasks are included until adding the next task
            would exceed this limit. Blob v2 payloads live in separate
            blob files and are not counted, so this is not a cap on total
            compaction I/O for datasets with blob columns.
        source_budget_mode: {"hard", "soft"}, optional
            Controls how all configured ``max_source_*`` budgets are applied
            to cumulative totals across the tasks selected for one plan.
            ``"hard"`` rejects a task when adding it would exceed any
            cumulative budget and is the default. ``"soft"`` always admits
            the first indivisible task. If that task exceeds a budget, the
            plan stops there; otherwise later tasks use the same cumulative
            checks as ``"hard"``. If a byte budget is set but the first task
            has a source file without a recorded size, ``"soft"`` admits that
            task and stops; ``"hard"`` reports an error.
        excluded_fragment_ids: list[int], optional
            Fragment IDs to exclude from compaction planning. Excluded
            fragments remain unchanged and act as boundaries, so fragments
            on opposite sides are not combined into the same compaction task.
            Duplicate and unknown IDs are ignored.
        data_storage_version: str, optional
            Output data file version, such as "2.2", "stable", or "next".
            Uses the compaction config target when set, otherwise the dataset's
            default write version. Does not change that default or the versions
            of unselected files. V1/V2 cross-family targets are rejected.
        max_overlays_per_fragment: int, optional
            Maximum number of data overlays a fragment may carry before it is
            rewritten into a fresh fragment with its overlays materialized into
            the base data. Set to 0 to fold every fragment carrying an overlay.
            If not specified, uses the manifest config value, or 10.
        max_data_files_per_fragment: int, optional
            Maximum number of data files a fragment may hold columns in before
            its columns are repacked into fewer files. Each ``add_columns``
            backfill adds one file per fragment. A repack rewrites only the
            columns that move and keeps rows, fragment ids and indices as they
            are. If not specified, uses the manifest config value, or no limit.
        min_dead_bytes_ratio: float, optional
            Reclaim a data file's dead columns only when the share of that
            file's bytes that no live column occupies is at least this ratio.
            The share is measured per data file from its footer, so a dead wide
            column can qualify while a dead narrow one does not. Footers are
            only read when this is set and the manifest shows dead slots.
            Dead columns come from dropped columns, in-place column rewrites,
            and repacks; columns tombstoned by ``merge_insert`` count too.
            Only used with ``reclaim_dead_columns=True`` and ignored otherwise,
            so a table that carries the config key can still run ordinary
            compactions. When omitted, the table config
            ``lance.compaction.min_dead_bytes_ratio`` applies; without either,
            any dead slot is reclaimed. For example,
            ``compact_files(reclaim_dead_columns=True, min_dead_bytes_ratio=0.5)``.
        reclaim_dead_columns: bool, default False
            Repack one eligible V2 file per fragment that holds both live and
            dead columns. Whole-fragment rewrites take precedence. Requires a
            scope that allows repacks and a mode that allows re-encoding.
        scope: str, optional
            Which tasks to plan: ``"rewrite_fragments"`` only rewrites
            fragments, ``"repack_columns"`` only repacks columns, and
            ``"all"`` (the default) does both. ``"repack_columns"`` requires
            ``max_data_files_per_fragment`` or ``reclaim_dead_columns=True``
            and refuses the ``"force_binary_copy"`` mode. A run that
            does both commits the rewrites and the repacks separately; if the
            repack commit fails, the rewrites stay committed and the dataset is
            left at their version, or at its previous version if another thread
            is using it then.
        data_cache_bytes: int, optional
            Total budget in bytes for buffering column data in each output
            file writer during re-encoding. Divided evenly among cache-owning
            field encoders, including nested fields. Defaults to the Rust
            writer's 8 MiB per cache owner when omitted or None. Must be
            non-negative; zero is allowed. Does not affect binary copy or the
            input scanner's buffers.
            For example, ``compact_files(data_cache_bytes=4 * 1024 * 1024)``.
        commit_message: str, optional
            Message to store as ``__lance_commit_message`` in the transaction
            properties of the compaction commit(s). If both ``commit_message``
            and ``transaction_properties`` contain ``__lance_commit_message``,
            ``commit_message`` takes precedence.
        transaction_properties: dict[str, str], optional
            Optional key-value pairs to store on the compaction transaction(s),
            readable via :meth:`~lance.LanceDataset.read_transaction`.

        Returns
        -------
        CompactionMetrics
            Metrics about the compaction process

        See Also
        --------
        lance.optimize.Compaction
        """
        opts = {
            k: v
            for k, v in dict(
                target_rows_per_fragment=target_rows_per_fragment,
                max_rows_per_group=max_rows_per_group,
                max_bytes_per_file=max_bytes_per_file,
                min_bytes_per_file=min_bytes_per_file,
                materialize_deletions=materialize_deletions,
                materialize_deletions_threshold=materialize_deletions_threshold,
                defer_index_remap=defer_index_remap,
                num_threads=num_threads,
                batch_size=batch_size,
                compaction_mode=compaction_mode,
                binary_copy_read_batch_bytes=binary_copy_read_batch_bytes,
                max_source_fragments=max_source_fragments,
                max_source_rows=max_source_rows,
                max_source_bytes=max_source_bytes,
                source_budget_mode=source_budget_mode,
                excluded_fragment_ids=excluded_fragment_ids,
                data_storage_version=data_storage_version,
                max_overlays_per_fragment=max_overlays_per_fragment,
                max_data_files_per_fragment=max_data_files_per_fragment,
                min_dead_bytes_ratio=min_dead_bytes_ratio,
                reclaim_dead_columns=reclaim_dead_columns,
                scope=scope,
                data_cache_bytes=data_cache_bytes,
                commit_message=commit_message,
                transaction_properties=transaction_properties,
            ).items()
            if v is not None
        }
        return Compaction.execute(self._dataset, opts)

    def evacuate_blob_packs(
        self,
        *,
        columns: Optional[Iterable[str]] = None,
        min_dead_bytes_ratio: Optional[float] = None,
        min_reclaim_to_rewrite_ratio: Optional[float] = None,
        max_bytes_to_rewrite: Optional[int] = None,
        force: bool = False,
    ) -> PackEvacuationMetrics:
        """Repack sparse Managed Blob payloads at the branch head without moving rows.

        Routine mode skips objects protected by tags, branch heads or fork
        points, detached snapshots, and version hints. Ordinary unpinned
        history can expire normally.

        With ``force=True``, targeted Managed or Packed payloads are moved and
        deleted slots are cleared at the current branch head regardless of cost
        thresholds, ``max_bytes_to_rewrite``, or snapshot pins. This may
        temporarily increase storage. Physical deletion still requires removing
        any remaining tags, branches, or other references that pin the old
        packs, expiring old snapshots, and running cleanup.

        On Lance file format 2.2, a rewrite that would separate a nested Blob
        column from its siblings is rejected before staging to preserve
        compatibility with older readers (format 2.3 supports nested sibling
        splits). A concurrent commit rejects evacuation so a retry can reassess
        liveness.

        The dataset handle moves to the new version after commit. If another
        thread holds a borrow on the handle at that moment, it stays at its
        previous version and a warning is logged; call ``checkout_latest()``
        after that thread finishes to see the new version.

        Parameters
        ----------
        columns : Iterable[str], optional
            Blob v2 leaf column paths (nested leaves use dot-separated paths).
            ``None`` or an empty iterable targets every Managed Blob v2 leaf.
        min_dead_bytes_ratio : float, optional
            Minimum fraction of an object unreferenced by live rows in
            ``[0.0, 1.0]``. ``None`` uses the Rust default (``0.3``). Ignored
            when ``force=True``.
        min_reclaim_to_rewrite_ratio : float, optional
            Minimum finite, non-negative ratio of dead bytes per byte copied.
            ``None`` uses the Rust default (``0.5``). Ignored when
            ``force=True``.
        max_bytes_to_rewrite : int, optional
            Non-negative limit on relocated pack bytes in routine mode. ``0``
            is valid and still evacuates 100%-dead objects with no live bytes.
            Inline bytes copied with a column are excluded. ``None`` means
            unlimited. Ignored when ``force=True``.
        force : bool, default False
            When ``True``, move every targeted Managed or Packed object and
            clear deleted slots at the current branch head only, ignoring cost
            thresholds, ``max_bytes_to_rewrite``, and snapshot pins.

        Returns
        -------
        PackEvacuationMetrics
            Payload accounting for the committed evacuation. File metadata is
            excluded.

        Raises
        ------
        TypeError
            If ``columns`` is a bare ``str`` or ``bytes`` or yields non-``str``
            elements, if ratios are not real numbers (or are ``bool``), if
            ``max_bytes_to_rewrite`` is not an integer (or is ``bool``), or if
            ``force`` is not a ``bool``.
        ValueError
            If the table does not use Managed Blobs, uses a file format older
            than 2.2, attempts a nested sibling split on format 2.2, specifies
            an unknown or non-Blob column, passes a negative or out-of-range
            ``max_bytes_to_rewrite``, or passes invalid threshold ratios with
            ``force=False``.
        lance.commit.CommitConflictError
            If a concurrent commit modified the dataset before evacuation
            committed.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> field = lance.blob_field("blob", inline_size_threshold=0)
        >>> payloads = [bytes([i]) * 64 for i in range(10)]
        >>> schema = pa.schema([pa.field("id", pa.int64()), field])
        >>> data = {"id": range(10), "blob": lance.blob_array(payloads)}
        >>> table = pa.table(data, schema=schema)
        >>> uri = "memory://evacuate_blob_packs"
        >>> ds = lance.write_dataset(table, uri, data_storage_version="2.2")
        >>> ds.delete("id < 6")
        {'num_deleted_rows': 6}
        >>> metrics = ds.optimize.evacuate_blob_packs()
        >>> metrics.objects_evacuated
        1
        >>> metrics.live_bytes_rewritten
        256
        """
        if not isinstance(force, bool):
            raise TypeError(f"force must be a bool, got {type(force).__name__}")
        return _evacuate_blob_packs(
            self._dataset,
            columns=columns,
            min_dead_bytes_ratio=min_dead_bytes_ratio,
            min_reclaim_to_rewrite_ratio=min_reclaim_to_rewrite_ratio,
            max_bytes_to_rewrite=max_bytes_to_rewrite,
            force=force,
        )

    def inline_deletions(self) -> int:
        """Move small deletion vectors from ``_deletions/`` files into the manifest.

        A reader fetches every deletion file it needs with one request each, so
        on a table where most fragments carry a few deleted rows the first
        ``take`` of a process costs one request per fragment. Deletion vectors
        stored in the manifest arrive with it instead.

        The budget comes from the table config key
        ``lance.deletions.inline_max_bytes``: a deletion vector whose bitmap
        encoding is at most that many bytes is stored inline, both by this
        call and by later deletes. Set it with :meth:`LanceDataset.update_config`
        first. Readers must support the ``FLAG_INLINE_DELETIONS`` feature flag
        once a fragment stores its deletions inline, and the move is one way:
        setting the budget back to ``0`` stops new inline writes but leaves the
        moved vectors in the manifest, so upgrade every reader of the table
        before calling this.

        Returns
        -------
        int
            The number of fragments whose deletion vector moved into the
            manifest. Nothing is committed when it is zero.

        Raises
        ------
        lance.commit.CommitConflictError
            A concurrent commit conflicts with this change. If ``retryable``
            is true, the change may succeed on the latest version. Call
            :meth:`LanceDataset.checkout_latest` before retrying.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> ds = lance.write_dataset(pa.table({"a": range(100)}), "memory://inline")
        >>> ds.delete("a < 10")
        {'num_deleted_rows': 10}
        >>> ds.update_config({"lance.deletions.inline_max_bytes": "65536"})
        {'lance.deletions.inline_max_bytes': '65536'}
        >>> ds.optimize.inline_deletions()
        1
        >>> ds.count_rows()
        90
        """
        return self._dataset._ds.inline_deletions()

    def optimize_indices(
        self,
        *,
        num_indices_to_merge: Optional[int] = None,
        segment_size_ratio: Optional[float] = None,
        enable_partition_rebalancing: Optional[bool] = None,
        index_names: Optional[list[str]] = None,
        retrain: Optional[bool] = None,
        max_rows_per_task: Optional[int] = None,
        max_rows_per_segment: Optional[int] = None,
        max_rows_to_consolidate: Optional[int] = None,
        segments_to_consolidate: Optional[Iterable[str | uuid.UUID]] = None,
        max_rows_to_upgrade: Optional[int] = None,
        commit_message: Optional[str] = None,
        transaction_properties: Optional[dict[str, str]] = None,
    ) -> None:
        """Optimizes index performance.

        As new data arrives it is not added to existing indexes automatically.
        When searching we need to perform an indexed search of the old data plus
        an expensive unindexed search on the new data.  As the amount of new
        unindexed data grows this can have an impact on search latency.
        This function will add the new data to existing indexes, restoring the
        performance. By default, this function does not retrain the index: it
        assigns the new data to existing partitions, splitting vector index
        partitions that grow too large and joining ones that shrink too small.
        This means an update is much quicker than retraining the entire index but
        may have less accuracy (especially if the new data exhibits new patterns,
        concepts, or trends)

        Parameters
        ----------
        num_indices_to_merge: optional, int, default None
            The number of indices to merge.
            If set to 0, new delta index will be created.
            If set, vector index partitions are only split and joined when
            `enable_partition_rebalancing` is true.
        segment_size_ratio: optional, float, default None
            Choose the number of segments to merge by their size, for each
            index. The oldest segments are left as they are for as long as each
            covers more than this many times the rows of all newer ones
            together. The rest is merged; new rows count as the newest segment.
            With frequent small updates, `1.5` neither rewrites a large segment
            every time nor lets small ones pile up.
            A full-text index counts the deleted rows of a segment that stays
            in its BM25 statistics until the segment is merged.
            Cannot be combined with `num_indices_to_merge`, `retrain`,
            `max_rows_to_consolidate`, `segments_to_consolidate` or
            `max_rows_to_upgrade`.
        enable_partition_rebalancing: optional, bool, default None
            Whether vector index partitions may split and join when
            `num_indices_to_merge` is set. None is the same as False.
            With a positive `num_indices_to_merge`, rebalancing is restricted
            to the latest `num_indices_to_merge` segments, which are merged with
            new data even when no partition needs adjustment. With
            `num_indices_to_merge=0`, new data is still appended as a delta
            segment unless a partition of the newest segments that share a
            model outgrows (or shrinks well below) the index's
            `target_partition_size`; only then are those segments merged with
            the new data and every such partition rebalanced. With
            `num_indices_to_merge` unset, partitions are always rebalanced.
            Cannot be combined with `max_rows_per_task` or
            `max_rows_per_segment`.
        index_names: optional, list[str], default None
            The names of the indices to optimize.
            If None, all indices will be optimized.
        retrain: optional, bool, default None
            Whether to retrain the whole index. None is the same as False.
            If true, the index will be retrained based on the current data,
            `num_indices_to_merge` will be ignored,
            and all indices will be merged into one.

            This is useful when the data distribution has changed significantly,
            and we want to retrain the index to improve the search quality.
            This rebuilds the index from the source data and may be expensive.
            Only vector indices are retrained; scalar and full-text search
            indices are not.
        max_rows_per_task: optional, int, default None
            Upper bound on the rows one build task covers. Setting this or
            `max_rows_per_segment` splits the build of every index whose
            segments can be merged into several tasks; a split vector build
            never rebalances the partitions (set `retrain` to rebuild).
        max_rows_per_segment: optional, int, default None
            Upper bound on the rows one committed segment holds.

            The limits are packing targets: an indivisible fragment or segment
            larger than a target is processed on its own.
        max_rows_to_consolidate: optional, int, default None
            Consolidate the newest segments of each vector index within this
            budget of physical rows, reusing the newest selected segment's
            quantizer and centroids instead of a full model retrain whenever
            consolidated partitions stay within the per-partition skew ceiling
            (`400,000` rows for flat IVF sub-indices; `2,097,152` rows for HNSW
            sub-indices). If any consolidated partition exceeds that ceiling,
            consolidation selectively sub-splits only the oversized
            partition(s) via bounded local k-means while keeping the remaining
            centroids and quantizer intact; if skew cannot be resolved within
            the partition cap (`max(K_ref, min(2 * K_ref, 8,000))`) or split
            depth (for example, unsplittable zero-variance duplicates),
            consolidation fails closed (raising `OSError` here, or
            `NotImplementedError` via `OptimizeIndices.plan` / `commit`; use
            `retrain=True` or `segments_to_consolidate` with
            `max_rows_per_segment` instead).
            At least two whole segments must fit; older segments and unindexed
            fragments are left untouched. A segment counts the greater of its
            physical index entries and the physical rows of the fragments it
            covers, deleted rows included. Cannot be combined with `retrain`,
            `num_indices_to_merge` or `max_rows_per_segment`;
            `max_rows_per_task` may bound the re-encoding tasks, each of which
            must fit its fragments.
        segments_to_consolidate: Iterable[str | uuid.UUID], default None
            Consolidate these physical segments of one vector index, which
            `index_names` must name exactly, with distinct ids. When the
            selected segments share one model, compatible selections (single
            output segment, no partial deletions or overlay refresh, and within
            the per-partition skew ceiling and memory bounds) merge directly;
            otherwise they re-encode using its quantizer and centroids
            (selectively sub-splitting only partitions exceeding the
            per-partition skew ceiling, and failing closed with `OSError` here
            or `NotImplementedError` via `OptimizeIndices.plan` / `commit` if
            skew cannot be resolved within the partition cap or split depth).
            Selections spanning different models are retrained as a whole.
            Re-encoding drops deleted rows, and selected segments the dataset
            no longer has are skipped. This is the only option that takes
            `max_rows_per_segment`, packing the output into several segments
            and splitting a selected segment larger than the limit. Cannot be
            combined with `max_rows_to_consolidate`, `retrain`,
            `num_indices_to_merge` or `enable_partition_rebalancing`.
        max_rows_to_upgrade: optional, int, default None
            Rebuild segments behind their type's current minor version from
            their source rows, oldest first, within this budget of physical
            rows per index; a segment over the remaining budget waits.
            Only a dataset that tracks minor versions has segments behind (see
            :py:meth:`lance.LanceDataset.start_tracking_index_minor_versions`).
        commit_message: optional, str, default None
            Optional commit message to store in the transaction properties as
            ``__lance_commit_message``. If both ``commit_message`` and
            ``transaction_properties`` specify ``__lance_commit_message``,
            ``commit_message`` takes precedence.
        transaction_properties: optional, dict[str, str], default None
            Additional key-value pairs to store in the transaction properties
            for the commit.

        See :py:class:`lance.optimize.OptimizeIndices` to run the same
        optimization as a plan whose tasks execute on several workers. Options
        that decide commit-time checks, such as `max_rows_to_consolidate` and
        `segments_to_consolidate`, also belong to
        :py:meth:`lance.optimize.OptimizeIndices.commit`, which uses the
        defaults when they are omitted.
        """
        self._dataset._ds.optimize_indices(
            num_indices_to_merge=num_indices_to_merge,
            segment_size_ratio=segment_size_ratio,
            enable_partition_rebalancing=enable_partition_rebalancing,
            index_names=index_names,
            retrain=retrain,
            max_rows_per_task=max_rows_per_task,
            max_rows_per_segment=max_rows_per_segment,
            max_rows_to_consolidate=max_rows_to_consolidate,
            segments_to_consolidate=segments_to_consolidate,
            max_rows_to_upgrade=max_rows_to_upgrade,
            commit_message=commit_message,
            transaction_properties=transaction_properties,
        )

    def cleanup_frag_reuse_index(self, *, commit_message: Optional[str] = None) -> None:
        """Prune obsolete generations from the fragment-reuse system index.

        Compaction with ``defer_index_remap=True`` records row-address
        movements in the ``__lance_frag_reuse`` system index so existing
        indices can translate old addresses without immediate remapping. Once
        all user indices have caught up (for example after rebuilding with
        ``replace=True`` or retraining/merging via :meth:`optimize_indices`),
        this method trims generations that are no longer needed so opening
        indices does not keep loading stale remap history.

        This is a no-op if the dataset has no fragment-reuse index or if every
        recorded generation is still required by at least one index.

        Parameters
        ----------
        commit_message: optional, str, default None
            Optional commit message to store with the transaction metadata.

        Raises
        ------
        lance.commit.CommitConflictError
            If a concurrent commit modifies the fragment-reuse index or index
            coverage. Call :meth:`LanceDataset.checkout_latest` and retry when
            ``retryable`` is ``True``.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> ds = lance.write_dataset(
        ...     pa.table({"i": range(200)}),
        ...     "memory://cleanup_frag_reuse",
        ...     max_rows_per_file=50,
        ... )
        >>> ds.create_scalar_index("i", "BTREE")
        >>> _ = ds.optimize.compact_files(
        ...     target_rows_per_fragment=200,
        ...     defer_index_remap=True,
        ...     num_threads=1,
        ... )
        >>> ds.stats.index_stats("__lance_frag_reuse")["num_versions"]
        1
        >>> ds.create_scalar_index("i", "BTREE", replace=True)
        >>> ds.optimize.cleanup_frag_reuse_index()
        >>> ds.stats.index_stats("__lance_frag_reuse")["num_versions"]
        0
        """
        self._dataset._ds.cleanup_frag_reuse_index(commit_message=commit_message)

    def enable_auto_cleanup(self, auto_cleanup_config: AutoCleanupConfig, **kwargs):
        """Enable autocleaning for an existing dataset.

        Parameters
        ----------
        auto_cleanup_config: AutoCleanupConfig
            Config options for automatic cleanup of the dataset.
            If set, dataset's old versions will be automatically
            cleaned up according to this parameter.

        Raises
        ------
        lance.commit.CommitConflictError
            A concurrent commit conflicts with this change. If ``retryable``
            is true, the change may succeed on the latest version. Call
            :meth:`LanceDataset.checkout_latest` before retrying.
        """
        self._dataset._ds.update_config(
            {
                "lance.auto_cleanup.interval": str(auto_cleanup_config["interval"]),
                "lance.auto_cleanup.older_than": f"{auto_cleanup_config['older_than_seconds']}s",  # noqa E501
            }
        )

    def disable_auto_cleanup(self, **kwargs):
        """Disable every automatic cleanup activation form.

        Raises
        ------
        lance.commit.CommitConflictError
            A concurrent commit conflicts with this change. If ``retryable``
            is true, the change may succeed on the latest version. Call
            :meth:`LanceDataset.checkout_latest` before retrying.
        """
        config = self._dataset.config()
        keys = [
            "lance.auto_cleanup.interval",
            "lance.auto_cleanup.older_than",
            "lance.auto_cleanup.policy_interval",
            "lance.auto_cleanup.policy",
            *(key for key in config if key.startswith("lance.auto_cleanup.keep_one.")),
        ]
        self._dataset._ds.delete_config_keys(keys)
