# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Dataset and index statistics exposed to Python."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, TypedDict

import pyarrow as pa

if TYPE_CHECKING:
    from ..lance import _Dataset


@dataclass
class FieldStatistics:
    """Statistics about a field in the dataset"""

    id: int  #: id of the field
    bytes_on_disk: int  #: (possibly compressed) bytes on disk used to store the field


@dataclass
class DataStatistics:
    """Statistics about the data in the dataset"""

    fields: List[FieldStatistics]  #: Encoded page-buffer bytes for each field
    referenced_blob_object_bytes: Optional[int] = None


class DatasetStats(TypedDict):
    num_deleted_rows: int
    num_fragments: int
    num_small_files: int


class FragmentColumnLayoutStats(TypedDict):
    fragment_id: int
    #: Data files holding at least one column of the schema. A file holding
    #: only tombstones, dropped columns, or spilled row lineage is not counted.
    live_file_count: int
    #: Recorded size in bytes of each data file, in the fragment's file order;
    #: ``None`` when the manifest has no size for the file.
    file_sizes: List[Optional[int]]
    #: Number of schema fields each data file holds, in the fragment's file order.
    fields_per_file: List[int]
    #: Share of the fragment's field slots holding no live data (tombstoned by a
    #: column update or repack, or left by a dropped column). Spilled row
    #: lineage is not counted. A fragment rewrite reclaims these slots.
    dead_slot_ratio: float
    #: Data overlay files attached to the fragment.
    overlay_count: int


class LanceStats:
    """
    Statistics about a LanceDataset.
    """

    def __init__(self, dataset: _Dataset):
        self._ds = dataset

    def dataset_stats(self, max_rows_per_group: int = 1024) -> DatasetStats:
        """
        Statistics about the dataset.
        """
        return {
            "num_deleted_rows": self._ds.count_deleted_rows(),
            "num_fragments": self._ds.count_fragments(),
            "num_small_files": self._ds.num_small_files(max_rows_per_group),
        }

    def index_stats(self, index_name: str) -> Dict[str, Any]:
        """
        Statistics about an index.

        Parameters
        ----------
        index_name: str
            The name of the index to get statistics for.

        Returns
        -------
        dict
            The statistics of the index. Keys that apply to every index type:

            ``index_type``, ``name``
                The type and the name of the index.
            ``num_segments`` (also ``num_indices``)
                The number of segments of the index.
            ``segments`` (also ``indices``)
                One dictionary per segment with the statistics of its index
                type. The keys differ between index types.
            ``segment_formats``
                One dictionary per segment, in the same order, describing how
                the segment is stored. See below.
            ``num_segments_behind``
                The number of segments with ``behind`` set in
                ``segment_formats``.
            ``num_indexed_fragments``, ``num_unindexed_fragments``
                The number of fragments the index covers and does not cover.
            ``num_indexed_rows``, ``num_unindexed_rows``
                The number of rows the index covers and does not cover.
            ``num_indexed_rows_per_delta``
                The number of rows covered by each segment.
            ``updated_at_timestamp_ms``
                When the newest segment was created, in milliseconds since the
                Unix epoch, or None if it is not recorded.

            Each entry of ``segment_formats`` has these keys:

            ``uuid``
                The UUID of the segment.
            ``results_are_row_addrs``
                True if the segment stores row addresses,
                ``(fragment_id << 32) | offset``, rather than stable row IDs.
                Without stable row IDs, row IDs and addresses coincide, so
                ignore this flag. With stable row IDs, deferred compaction
                requires True for every segment. Each index must also apply
                the fragment reuse index (supported by current built-in scalar
                indices, including FM, MinHash LSH, and JSON over compatible
                address-domain targets).
            ``minor_version``, ``current_minor_version``, ``behind``
                The minor version of the layout the segment was written in,
                the minor version the index type writes now, and whether the
                segment is behind. Only a dataset that tracks minor versions
                (see :py:meth:`lance.LanceDataset.start_tracking_index_minor_versions`)
                has segments behind. ``optimize.optimize_indices`` rebuilds
                them within the budget ``max_rows_to_upgrade``.

        Examples
        --------
        Check whether every segment of an index stores row addresses:

        >>> import tempfile
        >>> import lance
        >>> import pyarrow as pa
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     ds = lance.write_dataset(
        ...         pa.table({"id": [1, 2, 3]}), tmp, enable_stable_row_ids=True
        ...     )
        ...     ds.create_scalar_index("id", "BTREE", name="id_idx")
        ...     stats = ds.stats.index_stats("id_idx")
        ...     all(s["results_are_row_addrs"] for s in stats["segment_formats"])
        True
        """
        index_stats = json.loads(self._ds.index_statistics(index_name))
        return index_stats

    def data_stats(self, *, include_blob_objects: bool = False) -> DataStatistics:
        """
        Return field storage statistics for this snapshot.

        With ``include_blob_objects=True``, also report the full lengths of distinct
        Lance-owned Blob v2 objects referenced by live rows. A shared pack counts
        once, including its unused space. Inline payloads are stored inside data
        files and external objects are excluded. Objects reached through separately
        configured storage clients can count separately.

        This option scans blob descriptors, may spill object keys to disk, and
        requests each object's length. The default leaves
        ``referenced_blob_object_bytes`` unset and only reads field statistics.
        Neither measure includes all dataset files or retained versions.

        Examples
        --------
        >>> import tempfile
        >>> from pathlib import Path
        >>> import lance
        >>> import pyarrow as pa
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     ds = lance.write_dataset(pa.table({"id": [1]}), Path(tmp) / "items")
        ...     stats = ds.stats.data_stats(include_blob_objects=True)
        ...     stats.referenced_blob_object_bytes
        0
        """
        return self._ds.data_stats(include_blob_objects=include_blob_objects)

    def column_value_range(self, column: str) -> Optional[Tuple[Any, Any]]:
        """
        Global ``[min, max]`` for ``column`` from its ZoneMap index.

        The range is read from index metadata and does not scan data. It is a
        superset of live values: deletion vectors can only make it wider.
        Bounds Python can represent exactly are returned as Python scalars.
        A bound that would lose precision, such as ``time64[ns]``, stays a
        PyArrow scalar so callers cannot prune a matching row.

        Parameters
        ----------
        column : str
            Column to bound. The column must exist in the dataset schema.

        Returns
        -------
        tuple or None
            ``(min, max)``, or ``None`` when no sound bound exists: the column
            has no ZoneMap index, some live fragment is not covered, a data
            overlay committed after a segment was built, or the column
            contains NaN.

        Raises
        ------
        ValueError
            If ``column`` is not in the dataset schema.
        """
        return self._ds.column_value_range(column)

    def zone_statistics(self, index_name: str) -> pa.Table:
        """
        Per-zone statistics for a ZoneMap index.

        The table contains the persisted index entries and does not scan data
        files. It is not a snapshot of the current dataset: ``fragment_id`` and
        ``zone_start`` use the original index address domain, ``zone_length``
        is the recorded offset span rather than a post-deletion row count, and
        fragment reuse, data overlays, and later appends are not remapped or
        represented.

        Parameters
        ----------
        index_name : str
            Name of the ZoneMap index.

        Returns
        -------
        pyarrow.Table
            One row per zone. Columns are ``min``, ``max``, ``null_count``,
            ``nan_count``, ``negative_nan_count``, ``fragment_id``,
            ``zone_start``, and ``zone_length``. ``zone_length`` is an offset
            span. ``negative_nan_count`` is null for a legacy zone with NaNs
            whose sign split was not persisted; it must not be read as zero.

            The ``rows_per_zone`` schema metadata is present only when every
            returned segment uses the same value. It is omitted when segments
            of one index use different values.

        Raises
        ------
        ValueError
            If ``index_name`` does not exist or is not a ZoneMap index.

        Examples
        --------
        .. code-block:: python

            zones = dataset.stats.zone_statistics("x_zonemap")
            print(
                zones.select(
                    [
                        "fragment_id",
                        "zone_start",
                        "zone_length",
                        "negative_nan_count",
                    ]
                )
            )
        """
        return pa.Table.from_batches([self._ds.zone_statistics(index_name)])

    def zone_null_rows(self, index_name: str) -> Optional[pa.Array]:
        """
        Exact null row positions from a ZoneMap index.

        The array is built from the persisted null bitmap and does not scan
        data files. ``zone_statistics()`` reports per-zone ``null_count``;
        this method returns the exact positions. Values are row addresses
        when stable row ids are off, and row ids when they are on. Later
        deletions do not remove stored positions. Positions stored for a
        fragment that an in-place column rewrite withdrew from the index are
        left out while that fragment is still in the table. The same holds for a
        fragment that the index covers when a data overlay committed after the
        index segment was built replaced its indexed values. That leaves out the
        rows the overlay did not touch as well, and positions stored before a
        compaction with a deferred index remap or, with stable row ids, an
        update moved the row into that fragment. Positions stored for a fragment
        that has since left the table, because compaction replaced it or all its
        rows were deleted, can still be returned, also when the row is no longer
        null. Rebuild the index to get the current positions. After compaction
        and version cleanup, stable row ids are recovered from remaining rewrite
        metadata when the training snapshot is gone.

        Parameters
        ----------
        index_name : str
            Name of the ZoneMap index.

        Returns
        -------
        pyarrow.Array or None
            Sorted ``uint64`` positions of null rows. ``None`` when any
            segment of the index has no persisted null bitmap.

        Raises
        ------
        ValueError
            If ``index_name`` does not exist or is not a ZoneMap index.

        Examples
        --------
        .. code-block:: python

            null_rows = dataset.stats.zone_null_rows("x_zonemap")
            if null_rows is not None:
                print(null_rows.to_pylist())
        """
        return self._ds.zone_null_rows(index_name)

    def bitmap_value_counts(
        self, index_name: str, fragment_ids: Optional[List[int]] = None
    ) -> pa.Table:
        """
        Per-fragment value counts from a BITMAP index.

        The table is built from the index bitmaps and does not scan data files.
        Counts are membership at index-build time: later deletions are not
        subtracted. Each segment contributes only fragments it currently
        covers, so leftover postings after an in-place rewrite are not
        counted with a later replacement. A fragment whose indexed values
        were replaced by a data overlay committed after the segment was built
        is left out in the same way, including its rows that the overlay did
        not touch, until the index is rebuilt. ``fragment_ids`` limits the
        result to those fragments.

        Parameters
        ----------
        index_name : str
            Name of the BITMAP index.
        fragment_ids : list of int, optional
            Fragments to count. ``None`` counts every fragment covered by the
            index. An empty list, or fragments outside the current BITMAP
            coverage, returns a zero-row table with the same columns.

        Returns
        -------
        pyarrow.Table
            One row per ``(fragment_id, value)`` pair with a positive count.
            Columns are ``fragment_id``, ``value``, and ``count``. ``value`` is
            nullable; a null means the indexed column's null value.

        Raises
        ------
        ValueError
            If ``index_name`` does not exist or is not a BITMAP index.

        Examples
        --------
        .. code-block:: python

            counts = dataset.stats.bitmap_value_counts(
                "status_bitmap", fragment_ids=[1]
            )
            print(counts.select(["fragment_id", "value", "count"]))
        """
        return pa.Table.from_batches(
            [self._ds.bitmap_value_counts(index_name, fragment_ids)]
        )

    def column_layout_stats(self) -> List[FragmentColumnLayoutStats]:
        """
        How each fragment's columns are laid out across data files, in
        manifest fragment order. Only manifest metadata is read.

        This is an experimental API. It may change at any time.
        """
        return self._ds.column_layout_stats()
