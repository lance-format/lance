# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Dataset index metadata and readers."""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, TypedDict, Union
from uuid import UUID

if TYPE_CHECKING:
    from datetime import datetime

    import pyarrow as pa

    from ..bitmap import Bitmap
    from ..dataset import LanceDataset
    from ..lance.indices import IvfModel


@dataclass
class IndexFile:
    """Metadata about a file in an index segment."""

    path: str
    size_bytes: int
    file_metadata_size_bytes: Optional[int] = None


@dataclass
class Index:
    """Represents an index in the dataset."""

    uuid: str
    name: str
    fields: List[int]
    dataset_version: int
    fragment_ids: Bitmap
    """The fragments covered by this index. A ``Set[int]``/``List[int]`` is
    also accepted when constructing an ``Index``."""
    index_version: int
    created_at: Optional[datetime] = None
    base_id: Optional[int] = None
    files: Optional[List["IndexFile"]] = None
    index_details: Optional[Tuple[str, bytes]] = None
    covering_fields: List[int] = dataclasses.field(default_factory=list)
    clustering_id: Optional[int] = None
    """The clustering definition this segment was built under, if any."""
    metadata: Dict[str, str] = dataclasses.field(default_factory=dict)
    """Generic metadata attached to this segment. Preserved verbatim, including
    keys this library does not understand."""
    local_fragment_aliases: Dict[int, int] = dataclasses.field(default_factory=dict)
    """Fragment ids stored in the index files, mapped to the committed ids.
    Empty when the files already store committed ids."""
    minor_version: int = 0
    """The minor version of the segment's layout within ``index_version``.
    Recorded only on tables that track index minor versions."""


class IndexInformation(TypedDict):
    """Information about a single index segment, as returned by
    :meth:`LanceDataset.list_indices`."""

    name: str
    type: str
    uuid: str
    fields: List[str]
    version: int
    fragment_ids: Bitmap
    base_id: Optional[int]


class VectorIndexReader:
    """
    This class allows you to initialize a reader for a specific vector index,
    retrieve a segment's IVF model and the number of partitions,
    and read specific partitions of the index. The reader keeps the dataset
    version it was opened on. Open a new reader to inspect a later version.

    Parameters
    ----------
    dataset: LanceDataset
        The dataset containing the index.
    index_name: str
        The name of the vector index to read.

    Examples
    --------
    .. code-block:: python

        import lance
        from lance._dataset.index import VectorIndexReader
        import numpy as np
        import pyarrow as pa
        vectors = np.random.rand(256, 2)
        data = pa.table({"vector": pa.array(vectors.tolist(),
            type=pa.list_(pa.float32(), 2))})
        dataset = lance.write_dataset(data, "/tmp/index_reader_demo")
        dataset.create_index("vector", index_type="IVF_PQ",
            num_partitions=4, num_sub_vectors=2)
        reader = VectorIndexReader(dataset, "vector_idx")
        assert reader.num_partitions() == 4
        partition = reader.read_partition(0)
        assert "_rowid" in partition.column_names
        # The identity column is the first one, named for what the index
        # stores; translate it before using it as a row id.
        row_ids = reader.to_row_ids(partition.column(0))
        assert len(row_ids) == partition.num_rows

    Exceptions
    ----------
    ValueError
        If the specified index is not a vector index.
    """

    def __init__(self, dataset: LanceDataset, index_name: str):
        dataset = copy.copy(dataset)
        stats = dataset.stats.index_stats(index_name)
        self.dataset = dataset
        self.index_name = index_name
        self.stats = stats
        try:
            self.num_partitions()
        except KeyError:
            raise ValueError(f"Index {index_name} is not vector index")

    def get_ivf_model(self, segment_uuid: str | UUID) -> IvfModel:
        """Return the IVF model of one physical segment of this index.

        Segments trained independently can have different centroids even
        when they have the same number of partitions. The segment must belong
        to this index at the dataset version the reader was opened on.

        Parameters
        ----------
        segment_uuid : str or uuid.UUID
            Segment UUID from :meth:`LanceDataset.describe_indices`.

        Returns
        -------
        lance.lance.indices.IvfModel
            The stored model. Its ``centroids`` property contains a PyArrow
            fixed-size list array in partition order, or ``None`` if absent.

        Raises
        ------
        ValueError
            If the UUID is invalid or does not identify a vector segment of
            this index.
        TypeError
            If the segment UUID is neither a string nor a UUID object.

        Examples
        --------
        .. code-block:: python

            reader = VectorIndexReader(dataset, "vector_idx")
            index = next(
                i for i in reader.dataset.describe_indices()
                if i.name == reader.index_name
            )
            for segment in index.segments:
                centroids = reader.get_ivf_model(segment.uuid).centroids
        """
        if not isinstance(segment_uuid, (str, UUID)):
            raise TypeError("segment_uuid must be a str or uuid.UUID")
        return self.dataset._ds.get_ivf_model(
            self.index_name, segment_uuid=str(segment_uuid)
        )

    def num_partitions(self) -> int:
        """
        Returns the number of partitions in the dataset.

        Returns
        -------
        int
            The number of partitions.
        """

        return self.stats["indices"][0]["num_partitions"]

    @property
    def results_are_row_addrs(self) -> bool:
        """
        Whether this index stores row addresses rather than row IDs.

        An index in the row-address domain stores each vector's physical row
        address, ``(fragment_id << 32) | offset``, and :meth:`read_partition`
        returns it as ``_rowaddr``. Any other index stores row IDs, returned
        as ``_rowid``. Every segment of one index agrees on this.

        On a dataset with stable row IDs, new vector indices are currently
        built in the row-id domain. Without stable row IDs the two domains
        coincide.

        Returns
        -------
        bool
            True when the index stores row addresses.
        """

        formats = self.stats.get("segment_formats") or []
        return any(segment.get("results_are_row_addrs") for segment in formats)

    def to_row_ids(
        self, identifiers: Union[pa.Array, pa.ChunkedArray]
    ) -> pa.UInt64Array:
        """
        Translate the identity column from :meth:`read_partition` into row IDs.

        Row IDs are what the rest of the API speaks: they are what a search
        reports and what :meth:`LanceDataset.take_row_ids` accepts. This is a
        no-op for an index that stores row IDs already, so a caller does not
        have to branch on :attr:`results_are_row_addrs` itself.

        Identifiers are translated exactly as a search's hits are, so the two
        agree on the reader's snapshot: an identifier whose row was deleted
        by that version comes back as
        null, because no search reports a deleted row either, and so does one
        whose fragment the dataset no longer has.

        Parameters
        ----------
        identifiers : pyarrow.Array or pyarrow.ChunkedArray
            The ``_rowaddr`` or ``_rowid`` column of a partition, as this
            index stores it.

        Returns
        -------
        pyarrow.UInt64Array
            Row IDs in input order, null where an identifier names no live row.
        """

        import pyarrow as pa

        if isinstance(identifiers, pa.ChunkedArray):
            identifiers = identifiers.combine_chunks()
        identifiers = identifiers.cast(pa.uint64())
        return pa.array(
            self.dataset._ds.vector_index_row_addrs_to_row_ids(
                self.index_name, identifiers
            )
        )

    def read_partition(
        self, partition_id: int, *, with_vector: bool = False
    ) -> pa.Table:
        """
        Returns a pyarrow table for the given IVF partition

        Parameters
        ----------
        partition_id: int
            The id of the partition to read
        with_vector: bool, default False
            Whether to include the vector column in the reader,
            for IVF_PQ, the vector column is PQ codes

        Returns
        -------
        pa.Table
            A pyarrow table for the given partition: the identifier column
            first, then quantized vectors (if with_vector is True).

        Notes
        -----
        This reports what the partition physically holds, under a column named
        for it: ``_rowaddr`` holding row addresses when
        :attr:`results_are_row_addrs` is true, and ``_rowid`` holding row IDs
        otherwise. Translating here would deny callers that want the physical
        identifiers -- a remap, a storage audit -- the ones they came for.

        So a caller that wants row IDs, or that means to feed the identifiers
        to :meth:`LanceDataset.take_row_ids`, must translate them first with
        :meth:`to_row_ids`, which is a no-op on an index that stores row IDs::

            partition = reader.read_partition(0)
            row_ids = reader.to_row_ids(partition.column(0))
            rows = reader.dataset.take_row_ids(row_ids.drop_null().to_pylist())
        """

        if partition_id < 0 or partition_id >= self.num_partitions():
            raise IndexError(
                f"Partition id {partition_id} is out of range, "
                f"expected 0 <= partition_id < {self.num_partitions()}"
            )

        return self.dataset._ds.read_index_partition(
            self.index_name, partition_id, with_vector
        ).read_all()
