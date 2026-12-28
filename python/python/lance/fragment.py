# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Dataset Fragment"""

from __future__ import annotations

import copy
import json
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Literal,
    Optional,
    Tuple,
    Union,
    overload,
)

import pyarrow as pa

from .bitmap import Bitmap
from .lance import (
    DeletionFile as DeletionFile,
)
from .lance import (
    FragmentAddColumnsCleanup,
    _Fragment,
    _OverlayWriter,
    _write_fragments,
    _write_fragments_transaction,
)
from .lance import (
    RowDatasetVersionMeta as RowDatasetVersionMeta,
)
from .lance import (
    RowIdMeta as RowIdMeta,
)
from .lance import (
    RowIdSequence as RowIdSequence,
)
from .lance import _Session as Session
from .progress import FragmentWriteProgress, NoopFragmentWriteProgress
from .types import (
    _coerce_merge_reader,
    _coerce_reader,
    _nested_struct_indices,
    _rebase_nested_structs,
)
from .udf import BatchUDF, normalize_transform
from .util import _check_take_indices

if TYPE_CHECKING:
    from pyarrow._compute import Expression

    from ._dataset.scanner import ColumnOrdering, LanceScanner
    from ._dataset.transaction import LanceOperation, Transaction
    from .dataset import LanceDataset
    from .lance import DatasetBasePath, LanceSchema, ScanStatistics
    from .namespace import LanceNamespace
    from .types import ReaderLike


DEFAULT_MAX_BYTES_PER_FILE = 90 * 1024 * 1024 * 1024


@dataclass
class FragmentMetadata:
    """Metadata for a fragment.

    Attributes
    ----------
    id : int
        The ID of the fragment.
    files : List[DataFile]
        The data files of the fragment. Each data file must have the same number
        of rows. Each file stores a different subset of the columns.
    physical_rows : int
        The number of rows originally in this fragment. This is the number of rows
        in the data files before deletions.
    deletion_file : Optional[DeletionFile]
        The deletion file, if any.
    row_id_meta : Optional[RowIdMeta]
        The stable row ids of this fragment's rows, if any. When committing a
        transaction by hand on a dataset that uses stable row ids, set this to
        carry the ids of rewritten rows over to their new fragment; build it with
        :class:`RowIdSequence`. Rows left without an id are treated as newly
        inserted and are assigned ids during the commit.
    created_at_version_meta : Optional[RowDatasetVersionMeta]
        The dataset version each row was created in. Derived during the commit
        from ``row_id_meta`` -- a rewritten row keeps the version it first
        appeared in -- so leave this as None when building a transaction. Any
        value set here is ignored for newly written fragments.
    last_updated_at_version_meta : Optional[RowDatasetVersionMeta]
        The dataset version each row was last modified in. Derived during the
        commit, like ``created_at_version_meta``; leave this as None. It cannot
        be computed ahead of time because a commit that loses a race is retried
        against a later version than the one it was built for.
    overlays : List[LanceOperation.DataOverlayFile]
        The data overlay files layered over this fragment's base data, if any.
        Overlays are created via :class:`LanceOperation.DataOverlay`; they are
        carried here so they survive operations that round-trip fragment
        metadata (e.g. a manual ``Delete``, ``Update``, or ``Merge`` commit).
    clustering_id : Optional[int]
        The clustering definition this fragment was organized under, if any.
    metadata : Dict[str, str]
        Generic metadata attached to this fragment. Preserved verbatim through
        operations on the fragment, including keys this library does not
        understand; carried here so manual commits round-trip it.
    """

    id: int
    files: List[DataFile]
    physical_rows: int
    deletion_file: Optional[DeletionFile] = None
    row_id_meta: Optional[RowIdMeta] = None
    created_at_version_meta: Optional[RowDatasetVersionMeta] = None
    last_updated_at_version_meta: Optional[RowDatasetVersionMeta] = None
    overlays: List["LanceOperation.DataOverlayFile"] = field(default_factory=list)
    clustering_id: Optional[int] = None
    metadata: Dict[str, str] = field(default_factory=dict)

    @property
    def num_deletions(self) -> int:
        """The number of rows that have been deleted from this fragment."""
        if self.deletion_file is None:
            return 0
        else:
            return self.deletion_file.num_deleted_rows

    @property
    def num_rows(self) -> int:
        """The number of rows in this fragment after deletions."""
        return self.physical_rows - self.num_deletions

    def data_files(self) -> List[DataFile]:
        warnings.warn(
            "FragmentMetadata.data_files is deprecated. Use .files instead.",
            DeprecationWarning,
        )
        return self.files

    def to_json(self) -> dict:
        """Get this as a simple JSON-serializable dictionary."""

        def _data_file_to_json(f: DataFile) -> dict:
            d = asdict(f)
            d["path"] = d.pop("_path")
            return d

        def _offsets_to_json(offsets):
            # `offsets` is a Bitmap (dense) or a list of Bitmap/int-list (sparse,
            # per field); normalize to plain (nested) lists of ints for JSON.
            if isinstance(offsets, Bitmap):
                return list(offsets)
            return [list(o) if isinstance(o, Bitmap) else o for o in offsets]

        files = [_data_file_to_json(f) for f in self.files]
        overlays = [
            dict(
                data_file=_data_file_to_json(o.data_file),
                offsets=_offsets_to_json(o.offsets),
                committed_version=o.committed_version,
            )
            for o in self.overlays
        ]
        return dict(
            id=self.id,
            files=files,
            overlays=overlays,
            physical_rows=self.physical_rows,
            deletion_file=(
                self.deletion_file.asdict() if self.deletion_file is not None else None
            ),
            row_id_meta=(
                self.row_id_meta.asdict() if self.row_id_meta is not None else None
            ),
            created_at_version_meta=(
                json.loads(self.created_at_version_meta.json())
                if self.created_at_version_meta is not None
                else None
            ),
            last_updated_at_version_meta=(
                json.loads(self.last_updated_at_version_meta.json())
                if self.last_updated_at_version_meta is not None
                else None
            ),
            clustering_id=self.clustering_id,
            metadata=dict(self.metadata),
        )

    @staticmethod
    def from_json(json_data: str) -> FragmentMetadata:
        json_data = json.loads(json_data)

        deletion_file = json_data.get("deletion_file")
        if deletion_file is not None:
            deletion_file = DeletionFile(**deletion_file)

        row_id_meta = json_data.get("row_id_meta")
        if row_id_meta is not None:
            row_id_meta = RowIdMeta.from_dict(row_id_meta)

        created_at_version_meta = json_data.get("created_at_version_meta")
        if created_at_version_meta is not None:
            created_at_version_meta = RowDatasetVersionMeta.from_json(
                json.dumps(created_at_version_meta)
            )

        last_updated_at_version_meta = json_data.get("last_updated_at_version_meta")
        if last_updated_at_version_meta is not None:
            last_updated_at_version_meta = RowDatasetVersionMeta.from_json(
                json.dumps(last_updated_at_version_meta)
            )

        overlays = []
        overlays_json = json_data.get("overlays")
        if overlays_json:
            from ._dataset.transaction import LanceOperation

            overlays = [
                LanceOperation.DataOverlayFile(
                    data_file=DataFile(**o["data_file"]),
                    offsets=o["offsets"],
                    committed_version=o.get("committed_version"),
                )
                for o in overlays_json
            ]

        return FragmentMetadata(
            id=json_data["id"],
            files=[DataFile(**f) for f in json_data["files"]],
            physical_rows=json_data["physical_rows"],
            deletion_file=deletion_file,
            row_id_meta=row_id_meta,
            created_at_version_meta=created_at_version_meta,
            last_updated_at_version_meta=last_updated_at_version_meta,
            overlays=overlays,
            # Absent in JSON written before these fields existed.
            clustering_id=json_data.get("clustering_id"),
            metadata=dict(json_data.get("metadata") or {}),
        )


class _DataFilePath(str):
    # Older callers use data_file.path() instead of the property.
    def __call__(self):
        warnings.warn(
            "DataFile.path() is deprecated, use DataFile.path instead",
            DeprecationWarning,
        )
        return self

    def __reduce__(self):
        return (str, (str(self),))


@dataclass
class DataFile:
    """
    A data file in a fragment.

    Attributes
    ----------
    path : str
        The path relative to the data directory selected by ``base_id``.
    fields : List[int]
        The field ids of the columns in this file.
    column_indices : List[int]
        The column indices where the fields are stored in the file.  Will  have
        the same length as `fields`.
    file_major_version : int
        The major version of the data storage format.
    file_minor_version : int
        The minor version of the data storage format.
    file_size_bytes : Optional[int]
        The size of the data file in bytes, if available.
    file_metadata_size_bytes : Optional[int]
        The size of the data file's metadata suffix in bytes, if available.
    """

    _path: str
    fields: List[int]
    column_indices: List[int] = field(default_factory=list)
    file_major_version: int = 0
    file_minor_version: int = 0
    file_size_bytes: Optional[int] = None
    base_id: Optional[int] = None
    file_metadata_size_bytes: Optional[int] = None

    def __init__(
        self,
        path: str,
        fields: List[int],
        column_indices: List[int] = None,
        file_major_version: int = 0,
        file_minor_version: int = 0,
        file_size_bytes: Optional[int] = None,
        base_id: Optional[int] = None,
        file_metadata_size_bytes: Optional[int] = None,
    ):
        # TODO: only we eliminate the path method, we can remove this
        self._path = path
        self.fields = fields
        self.column_indices = column_indices or []
        self.file_major_version = file_major_version
        self.file_minor_version = file_minor_version
        self.file_size_bytes = file_size_bytes
        self.base_id = base_id
        self.file_metadata_size_bytes = file_metadata_size_bytes

    def __repr__(self):
        # pretend we have a 'path' attribute
        return (
            f"DataFile(path='{self._path}', fields={self.fields}, "
            f"column_indices={self.column_indices}, "
            f"file_major_version={self.file_major_version}, "
            f"file_minor_version={self.file_minor_version}, "
            f"file_size_bytes={self.file_size_bytes})"
        )

    @property
    def path(self) -> str:
        return _DataFilePath(self._path)

    def field_ids(self) -> List[int]:
        warnings.warn(
            "DataFile.field_ids is deprecated, use DataFile.fields instead",
            DeprecationWarning,
        )
        return self.fields

    @classmethod
    def create(
        cls,
        dataset: "LanceDataset",
        path: str,
        *,
        base_id: Optional[int] = None,
    ) -> "DataFile":
        """Create a DataFile by reading metadata from an existing lance file.

        This is a convenience method for creating DataFile metadata needed
        for operations like DataReplacement. It opens the file, reads its
        schema and version information, matches columns to the dataset's
        schema to determine field IDs, and calculates column indices.

        Parameters
        ----------
        dataset : LanceDataset
            The dataset this file will belong to.
        path : str
            The path relative to the data directory selected by ``base_id``.
            OpenDAL-backed stores treat ``/`` as a directory separator.
            Native stores percent-encode it within the object name for
            compatibility with existing datasets.
        base_id : int, optional
            The base path ID if the file is outside the dataset directory.

        Returns
        -------
        DataFile
        """
        return _Fragment.create_data_file(dataset._ds, path, base_id=base_id)


@dataclass(frozen=True)
class FragmentSlice:
    """
    A range of physical row offsets in a fragment, for
    :meth:`LanceDataset.scanner`'s ``fragment_slices``.

    Attributes
    ----------
    fragment_id : int
        The ID of the fragment in the scanned dataset version.
    row_offset : int
        The first physical row offset. Deleted rows keep their offsets.
    row_count : int
        The number of physical row offsets. Zero selects no rows.
    """

    fragment_id: int
    row_offset: int
    row_count: int


class LanceFragment(pa.dataset.Fragment):
    def __init__(
        self,
        dataset: "LanceDataset",
        fragment_id: Optional[int],
        *,
        fragment: Optional[_Fragment] = None,
        _dataset_is_snapshot: bool = False,
    ):
        # Scanner replay and blob lookups need the same snapshot as the native
        # fragment. Dataset lookups can share a snapshot captured before lookup.
        self._ds = dataset if _dataset_is_snapshot else copy.copy(dataset)
        if fragment is None:
            if fragment_id is None:
                raise ValueError("Either fragment or fragment_id must be specified")
            fragment = self._ds._ds.get_fragment(fragment_id)
            if fragment is None:
                raise ValueError(f"Fragment id does not exist: {fragment_id}")
        self._fragment: _Fragment = fragment

    def __repr__(self):
        return self._fragment.__repr__()

    def __reduce__(self):
        return LanceFragment, (self._ds, self.fragment_id)

    @staticmethod
    def create_from_file(
        filename: str,
        dataset: LanceDataset,
        fragment_id: int,
    ) -> FragmentMetadata:
        """Create a fragment from the given datafile uri.

        This can be used if the datafile is loss from dataset.

        .. warning::

            Internal API. This method is not intended to be used by end users.

        Parameters
        ----------
        filename: str
            The filename of the datafile.
        dataset: LanceDataset
            The dataset that the fragment belongs to.
        fragment_id: int
            The ID of the fragment.
        """
        return _Fragment.create_from_file(filename, dataset._ds, fragment_id)

    @staticmethod
    def create(
        dataset_uri: Union[str, Path],
        data: ReaderLike,
        fragment_id: Optional[int] = None,
        schema: Optional[pa.Schema] = None,
        max_rows_per_group: Optional[int] = 1024,
        progress: Optional[FragmentWriteProgress] = None,
        mode: str = "append",
        *,
        data_storage_version: Optional[str] = None,
        use_legacy_format: Optional[bool] = None,
        storage_options: Optional[Dict[str, str]] = None,
        namespace_client: Optional["LanceNamespace"] = None,
        table_id: Optional[List[str]] = None,
        session: Optional[Session] = None,
    ) -> FragmentMetadata:
        """Create a :class:`FragmentMetadata` from the given data.

        This can be used if the dataset is not yet created.

        .. warning::

            Internal API. This method is not intended to be used by end users.

        Parameters
        ----------
        dataset_uri: str
            The URI of the dataset.
        fragment_id: int
            The ID of the fragment.
        data: pa.Table or pa.RecordBatchReader
            The data to be written to the fragment.
        schema: pa.Schema, optional
            The schema of the data. If not specified, the schema will be inferred
            from the data.
        max_rows_per_group: int, optional, default 1024
            The maximum number of rows per group in the data file. ``None``
            leaves the writer default in place.
        progress: FragmentWriteProgress, optional
            *Experimental API*. Progress tracking for writing the fragment. Pass
            a custom class that defines hooks to be called when each fragment is
            starting to write and finishing writing.
        mode: str, default "append"
            The write mode. If "append" is specified, the data will be checked
            against the existing dataset's schema. Otherwise, pass "create" or
            "overwrite" to assign new field ids to the schema.
        data_storage_version: optional, str, default None
            The version of the data storage format to use. Newer versions are more
            efficient but require newer versions of lance to read.  The default (None)
            will use the latest stable version.  See the user guide for more details.
        use_legacy_format: bool, default None
            Deprecated parameter.  Use data_storage_version instead.
        storage_options : optional, dict
            Extra options that make sense for a particular storage connection. This is
            used to store connection parameters like credentials, endpoint, etc.
        namespace_client : optional, LanceNamespace
            A namespace client for automatic credential refresh. When provided with
            `table_id`, a storage options provider will be created automatically to
            refresh credentials via the namespace. Must be provided together with
            `table_id`. The caller should provide initial/merged storage options via
            the `storage_options` parameter.
        table_id : optional, List[str]
            The table identifier when using a namespace (e.g., ["my_table"]).
            Must be provided together with `namespace_client`.
        session : optional, Session
            A session to reuse across operations. The session holds shared
            caches (metadata and index) and the object store registry.

        See Also
        --------
        lance.LanceOperation.Overwrite :
            The operation used to create a new dataset or overwrite one using
            fragments created with this API. See the doc page for an example of
            using this API.
        lance.LanceOperation.Append :
            The operation used to append fragments created with this API to an
            existing dataset. See the doc page for an example of using this API.

        Returns
        -------
        FragmentMetadata
        """
        # Validate namespace_client and table_id are provided together
        if namespace_client is not None and table_id is None:
            raise ValueError(
                "Both 'namespace_client' and 'table_id' must be provided together."
            )
        elif table_id is not None and namespace_client is None:
            raise ValueError(
                "Both 'namespace_client' and 'table_id' must be provided together."
            )

        if use_legacy_format is not None:
            warnings.warn(
                "use_legacy_format is deprecated, use data_storage_version instead",
                DeprecationWarning,
            )
            if use_legacy_format:
                data_storage_version = "legacy"
            else:
                data_storage_version = "stable"

        reader = _coerce_reader(data, schema)

        if isinstance(dataset_uri, Path):
            dataset_uri = str(dataset_uri)
        if progress is None:
            progress = NoopFragmentWriteProgress()

        return _Fragment.create(
            dataset_uri,
            fragment_id,
            reader,
            max_rows_per_group=max_rows_per_group,
            progress=progress,
            mode=mode,
            data_storage_version=data_storage_version,
            storage_options=storage_options,
            namespace_client=namespace_client,
            table_id=table_id,
            session=session,
        )

    @property
    def fragment_id(self):
        return self._fragment.id()

    def count_rows(self, filter: Optional[Union[Expression, str]] = None) -> int:
        if isinstance(filter, pa.compute.Expression):
            return self.scanner(
                with_row_id=True, columns=[], filter=filter
            ).count_rows()
        return self._fragment.count_rows(filter)

    def storage_stats(self) -> List[Tuple[int, int]]:
        """Return ``(field_id, bytes_on_disk)`` for every field in the current schema.

        Ids match :meth:`LanceStats.data_stats`, including fields with no bytes
        in this fragment (those are ``0``). Field ids removed from the schema,
        and tombstoned slots still stored in a data file, are omitted. A field
        stored in more than one data file is returned once, with the sizes
        added together. Pairs are sorted by field id. Summing these across
        :meth:`LanceDataset.get_fragments` matches :meth:`LanceStats.data_stats`.
        V1 datasets return those zeros without reading data files.
        """
        return self._fragment.storage_stats()

    @property
    def num_deletions(self) -> int:
        """Return the number of deleted rows in this fragment."""
        return self._fragment.num_deletions

    @property
    def physical_rows(self) -> int:
        """
        Return the number of rows originally in this fragment.

        To get the number of rows after deletions, use
        :meth:`count_rows` instead.
        """
        return self._fragment.physical_rows

    def validate(self) -> None:
        """
        Validate the fragment.

        This checks the integrity of the fragment and will raise an exception if
        the fragment is corrupted. Unlike :meth:`lance.LanceDataset.validate`,
        which checks every fragment, this validates only this fragment.
        """
        self._fragment.validate()

    @property
    def physical_schema(self) -> pa.Schema:
        # override the pyarrow super class method otherwise causes segfault
        raise NotImplementedError("Not implemented yet for LanceFragment")

    @property
    def partition_expression(self) -> pa.Schema:
        # override the pyarrow super class method otherwise causes segfault
        raise NotImplementedError("Not implemented yet for LanceFragment")

    def head(self, num_rows: int) -> pa.Table:
        return self.scanner(limit=num_rows).to_table()

    def scanner(
        self,
        schema: Optional[pa.Schema] = None,
        *,
        columns: Optional[Union[List[str], Dict[str, str]]] = None,
        batch_size: Optional[int] = None,
        filter: Optional[Union[str, Expression]] = None,
        limit: Optional[int] = None,
        offset: Optional[int] = None,
        with_row_id: bool = False,
        with_row_address: bool = False,
        batch_readahead: Optional[int] = None,
        blob_handling: Optional[
            Literal["all_binary", "blobs_descriptions", "all_descriptions"]
        ] = None,
        order_by: Optional[List[Union[ColumnOrdering, str]]] = None,
        use_scalar_index: Optional[bool] = None,
        ignored_scalar_indices: Optional[List[str]] = None,
        io_buffer_size: Optional[int] = None,
        late_materialization: Optional[bool | List[str]] = None,
        include_deleted_rows: Optional[bool] = None,
        batch_size_bytes: Optional[int] = None,
        strict_batch_size: Optional[bool] = None,
        scan_stats_callback: Optional[Callable[[ScanStatistics], None]] = None,
    ) -> "LanceScanner":
        """See Dataset::scanner for details

        Parameters
        ----------
        schema: pa.Schema, default None
            Accepted for compatibility with ``pyarrow.dataset.Fragment.scanner``,
            which passes the dataset schema positionally (DataFusion's
            ``register_dataset`` does this). Only ``None`` or this dataset's own
            schema is accepted, on datasets without ``default_scan_options``; it
            never changes which columns are returned. Use ``columns`` to project.
        scan_stats_callback: Callable[[ScanStatistics], None], default None
            A callback function that will be called with the scan statistics after the
            scan is complete.  Errors raised by the callback will be logged but not
            re-raised.
        """
        from ._dataset.scanner import (
            ColumnOrdering,
            LanceScanner,
            ScannerBuilder,
            _check_non_negative,
            _check_positive,
            _normalize_orderings,
            _serialize_expression,
            _snapshot_scanner_builder,
        )

        _check_positive("batch_size", batch_size)
        _check_non_negative("batch_size_bytes", batch_size_bytes)
        _check_non_negative("io_buffer_size", io_buffer_size)

        if schema is not None:
            if not isinstance(schema, pa.Schema):
                raise TypeError(f"schema must be a pyarrow.Schema, got {type(schema)}")
            # Fragment scans do not apply the dataset's defaults, so honoring a
            # caller's schema here could silently return rows the view excludes.
            if self._ds._default_scan_options:
                raise NotImplementedError(
                    "LanceFragment.scanner(schema=...) does not apply the dataset's "
                    f"default_scan_options {sorted(self._ds._default_scan_options)}"
                )
            if not schema.equals(self._ds.schema):
                raise NotImplementedError(
                    "LanceFragment.scanner only accepts its dataset's schema; "
                    f"got {schema}, expected {self._ds.schema}"
                )

        if isinstance(filter, pa.compute.Expression):
            filter_str = None
            substrait_filter = _serialize_expression(filter, self._ds._ds.schema)
        else:
            filter_str = str(filter) if filter is not None else None
            substrait_filter = None

        columns_arg = {}
        if isinstance(columns, dict):
            # convert to list of tuples
            columns_arg = {"columns_with_transform": list(columns.items())}
        elif isinstance(columns, list):
            columns_arg = {"columns": columns}

        if order_by is not None:
            # Native scan and pandas replay must use the same captured sort keys.
            order_by = [
                ColumnOrdering(order.column_name, order.ascending, order.nulls_first)
                for order in _normalize_orderings(order_by)
            ]
        s = self._fragment.scanner(
            batch_size=batch_size,
            filter=filter_str,
            substrait_filter=substrait_filter,
            limit=limit,
            offset=offset,
            with_row_id=with_row_id,
            with_row_address=with_row_address,
            batch_readahead=batch_readahead,
            blob_handling=blob_handling,
            order_by=order_by,
            use_scalar_index=use_scalar_index,
            ignored_scalar_indices=ignored_scalar_indices,
            io_buffer_size=io_buffer_size,
            late_materialization=late_materialization,
            include_deleted_rows=include_deleted_rows,
            batch_size_bytes=batch_size_bytes,
            strict_batch_size=strict_batch_size,
            scan_stats_callback=scan_stats_callback,
            **columns_arg,
        )
        snapshot = {
            # The defaults of the options that a fragment scan does not take.
            **_snapshot_scanner_builder(ScannerBuilder(self._ds)),
            "_limit": limit,
            "_filter": filter_str,
            "_search_filter": None,
            "_substrait_filter": substrait_filter,
            "_prefilter": False,
            "_late_materialization": late_materialization,
            "_blob_handling": blob_handling,
            "_offset": offset,
            "_columns": tuple(columns) if isinstance(columns, list) else None,
            "_columns_with_transform": (
                tuple(columns.items()) if isinstance(columns, dict) else None
            ),
            "_nearest": None,
            "_batch_size": batch_size,
            "_batch_size_bytes": batch_size_bytes,
            "_io_buffer_size": io_buffer_size,
            "_batch_readahead": batch_readahead,
            "_fragment_readahead": None,
            "_scan_in_order": True,
            "_fragments": (self,),
            "_with_row_id": with_row_id,
            "_with_row_address": with_row_address,
            "_use_stats": True,
            "_fast_search": False,
            "_full_text_query": None,
            "_use_scalar_index": use_scalar_index,
            "_ignored_scalar_indices": ignored_scalar_indices,
            "_include_deleted_rows": include_deleted_rows,
            "_scan_stats_callback": scan_stats_callback,
            "_strict_batch_size": (
                strict_batch_size if strict_batch_size is not None else False
            ),
            "_orderings": tuple(order_by) if order_by is not None else None,
            "_disable_scoring_autoprojection": False,
            "_substrait_aggregate": None,
        }
        return LanceScanner(s, self._ds, snapshot=snapshot)

    def open_session(
        self,
        columns: Optional[Union[List[str], Dict[str, str]]] = None,
        with_row_address: Optional[bool] = None,
    ) -> "FragmentSession":
        """Open a FragmentSession, which manages a short-lived session of LanceFragment.
         This API works well for users making repeated requests over the same columns.

        Parameters
        ----------
        columns: list of str, or dict of str to str default None
            List of column names to be fetched.
            Or a dictionary of column names to SQL expressions.
            All columns are fetched if None or unspecified.
        with_row_address: enable returns with row addresses.

        Returns
        -------
        session : FragmentSession
        """
        return FragmentSession(self._fragment.open_session(columns, with_row_address))

    def take(
        self,
        indices,
        columns: Optional[Union[List[str], Dict[str, str]]] = None,
    ) -> pa.Table:
        _check_take_indices(indices)
        return pa.Table.from_batches([self._fragment.take(indices, columns=columns)])

    def to_batches(
        self,
        *,
        columns: Optional[Union[List[str], Dict[str, str]]] = None,
        batch_size: Optional[int] = None,
        filter: Optional[Union[str, Expression]] = None,
        limit: Optional[int] = None,
        offset: Optional[int] = None,
        with_row_id: bool = False,
        with_row_address: bool = False,
        batch_readahead: Optional[int] = None,
        blob_handling: Optional[
            Literal["all_binary", "blobs_descriptions", "all_descriptions"]
        ] = None,
        order_by: Optional[List[Union[ColumnOrdering, str]]] = None,
        use_scalar_index: Optional[bool] = None,
        ignored_scalar_indices: Optional[List[str]] = None,
        io_buffer_size: Optional[int] = None,
        late_materialization: Optional[bool | List[str]] = None,
        include_deleted_rows: Optional[bool] = None,
        batch_size_bytes: Optional[int] = None,
        strict_batch_size: Optional[bool] = None,
    ) -> Iterator[pa.RecordBatch]:
        return self.scanner(
            columns=columns,
            batch_size=batch_size,
            filter=filter,
            limit=limit,
            offset=offset,
            with_row_id=with_row_id,
            with_row_address=with_row_address,
            batch_readahead=batch_readahead,
            blob_handling=blob_handling,
            order_by=order_by,
            use_scalar_index=use_scalar_index,
            ignored_scalar_indices=ignored_scalar_indices,
            io_buffer_size=io_buffer_size,
            late_materialization=late_materialization,
            include_deleted_rows=include_deleted_rows,
            batch_size_bytes=batch_size_bytes,
            strict_batch_size=strict_batch_size,
        ).to_batches()

    def to_table(
        self,
        columns: Optional[Union[List[str], Dict[str, str]]] = None,
        filter: Optional[Union[str, Expression]] = None,
        limit: Optional[int] = None,
        offset: Optional[int] = None,
        with_row_id: bool = False,
        with_row_address: bool = False,
        blob_handling: Optional[
            Literal["all_binary", "blobs_descriptions", "all_descriptions"]
        ] = None,
        order_by: Optional[List[Union[ColumnOrdering, str]]] = None,
        use_scalar_index: Optional[bool] = None,
        io_buffer_size: Optional[int] = None,
        late_materialization: Optional[bool | List[str]] = None,
        include_deleted_rows: Optional[bool] = None,
        batch_size_bytes: Optional[int] = None,
        strict_batch_size: Optional[bool] = None,
        ignored_scalar_indices: Optional[List[str]] = None,
    ) -> pa.Table:
        return self.scanner(
            columns=columns,
            filter=filter,
            limit=limit,
            offset=offset,
            with_row_id=with_row_id,
            with_row_address=with_row_address,
            blob_handling=blob_handling,
            order_by=order_by,
            use_scalar_index=use_scalar_index,
            ignored_scalar_indices=ignored_scalar_indices,
            io_buffer_size=io_buffer_size,
            late_materialization=late_materialization,
            include_deleted_rows=include_deleted_rows,
            batch_size_bytes=batch_size_bytes,
            strict_batch_size=strict_batch_size,
        ).to_table()

    def to_pandas(
        self,
        columns: Optional[Union[List[str], Dict[str, str]]] = None,
        filter: Optional[Union[str, Expression]] = None,
        limit: Optional[int] = None,
        offset: Optional[int] = None,
        batch_size: Optional[int] = None,
        with_row_id: bool = False,
        with_row_address: bool = False,
        blob_mode: str = "lazy",
        order_by: Optional[List[Union[ColumnOrdering, str]]] = None,
        *,
        batch_size_bytes: Optional[int] = None,
        use_scalar_index: Optional[bool] = None,
        ignored_scalar_indices: Optional[List[str]] = None,
        io_buffer_size: Optional[int] = None,
        late_materialization: Optional[bool | List[str]] = None,
        include_deleted_rows: Optional[bool] = None,
        strict_batch_size: Optional[bool] = None,
        **kwargs: Any,
    ) -> Any:
        """Read this fragment into a :py:class:`pandas.DataFrame`.

        Parameters are the same as :meth:`to_table`, except pandas export uses
        ``blob_mode`` instead of Arrow-facing ``blob_handling`` and accepts
        ``batch_size`` for scan batching. To include deleted rows, pass
        ``include_deleted_rows=True`` and ``with_row_id=True``. For blob
        columns on those rows, use ``blob_mode="bytes"`` or ``"descriptions"``.

        Parameters
        ----------
        blob_mode: str, default "lazy"
            Controls how blob columns are returned.

            - ``"lazy"``: return :class:`lance.BlobFile` objects
            - ``"bytes"``: return Python ``bytes``
            - ``"descriptions"``: preserve ``to_table().to_pandas()`` behavior
        batch_size: int, optional
            The maximum number of rows per scan batch.
        batch_size_bytes: int, optional
            Approximate byte target per scan batch.
        **kwargs
            Forwarded to :meth:`pyarrow.Table.to_pandas` for non-blob columns.
        """
        return self.scanner(
            columns=columns,
            filter=filter,
            limit=limit,
            offset=offset,
            batch_size=batch_size,
            batch_size_bytes=batch_size_bytes,
            with_row_id=with_row_id,
            with_row_address=with_row_address,
            order_by=order_by,
            use_scalar_index=use_scalar_index,
            ignored_scalar_indices=ignored_scalar_indices,
            io_buffer_size=io_buffer_size,
            late_materialization=late_materialization,
            include_deleted_rows=include_deleted_rows,
            strict_batch_size=strict_batch_size,
        ).to_pandas(blob_mode=blob_mode, **kwargs)

    def merge(
        self,
        data_obj: ReaderLike,
        left_on: str,
        right_on: Optional[str] = None,
        schema=None,
    ) -> Tuple[FragmentMetadata, LanceSchema]:
        """
        Merge another dataset into this fragment.

        Performs a left join, where the fragment is the left side and data_obj
        is the right side. Rows existing in the dataset but not on the left will
        be filled with null values, unless Lance doesn't support null values for
        some types, in which case an error will be raised.
        The right-side join column must contain unique keys; null counts as a
        key, so at most one null value is allowed. Duplicate right-side keys
        raise an error.

        Parameters
        ----------
        data_obj: Reader-like
            The data to be merged. Acceptable types are:
            - Pandas DataFrame, Pyarrow Table, Dataset, Scanner,
            Iterator[RecordBatch], or RecordBatchReader
        left_on: str
            The name of the column in the dataset to join on.
        right_on: str or None
            The name of the column in data_obj to join on. If None, defaults to
            left_on.

        Examples
        --------

        >>> import lance
        >>> import pyarrow as pa
        >>> df = pa.table({'x': [1, 2, 3], 'y': ['a', 'b', 'c']})
        >>> dataset = lance.write_dataset(df, "dataset")
        >>> dataset.to_table().to_pandas()
           x  y
        0  1  a
        1  2  b
        2  3  c
        >>> fragments = dataset.get_fragments()
        >>> new_df = pa.table({'x': [1, 2, 3], 'z': ['d', 'e', 'f']})
        >>> merged = []
        >>> schema = None
        >>> for f in fragments:
        ...     f, schema = f.merge(new_df, 'x')
        ...     merged.append(f)
        >>> merge = lance.LanceOperation.Merge(merged, schema)
        >>> dataset = lance.LanceDataset.commit("dataset", merge, read_version=1)
        >>> dataset.to_table().to_pandas()
           x  y  z
        0  1  a  d
        1  2  b  e
        2  3  c  f

        See Also
        --------
        LanceDataset.merge_columns :
            Add columns to this Fragment.

        Returns
        -------
        Tuple[FragmentMetadata, LanceSchema]
            A new fragment with the merged column(s) and the final schema.
        """
        if right_on is None:
            right_on = left_on

        reader = _coerce_merge_reader(data_obj, schema)
        metadata, schema = self._fragment.merge(reader, left_on, right_on)
        return metadata, schema

    @overload
    def update_columns(
        self,
        data_obj: ReaderLike,
        left_on: str = "_rowid",
        right_on: Optional[str] = None,
        schema=None,
        *,
        with_offsets: Literal[False] = False,
        strategy: Literal["auto", "hash", "sort_merge"] = "auto",
        max_hash_rows: Optional[int] = None,
        max_hash_bytes: Optional[int] = None,
        external_memory_pool_bytes: Optional[int] = None,
        max_temp_directory_bytes: Optional[int] = None,
        skip_null: bool = False,
    ) -> Tuple[FragmentMetadata, List[int]]: ...

    @overload
    def update_columns(
        self,
        data_obj: ReaderLike,
        left_on: str = "_rowid",
        right_on: Optional[str] = None,
        schema=None,
        *,
        with_offsets: Literal[True],
        strategy: Literal["auto", "hash", "sort_merge"] = "auto",
        max_hash_rows: Optional[int] = None,
        max_hash_bytes: Optional[int] = None,
        external_memory_pool_bytes: Optional[int] = None,
        max_temp_directory_bytes: Optional[int] = None,
        skip_null: bool = False,
    ) -> Tuple[FragmentMetadata, List[int], bytes]: ...

    def update_columns(
        self,
        data_obj: ReaderLike,
        left_on: str = "_rowid",
        right_on: Optional[str] = None,
        schema=None,
        *,
        with_offsets: bool = False,
        strategy: Literal["auto", "hash", "sort_merge"] = "auto",
        max_hash_rows: Optional[int] = None,
        max_hash_bytes: Optional[int] = None,
        external_memory_pool_bytes: Optional[int] = None,
        max_temp_directory_bytes: Optional[int] = None,
        skip_null: bool = False,
    ) -> Union[
        Tuple[FragmentMetadata, List[int]],
        Tuple[FragmentMetadata, List[int], bytes],
    ]:
        """
        Update existing columns in this fragment.

        This operation performs a left-outer join with the right table (new data)
        on the column specified by left_on and right_on. For every row in the current
        fragment, the updated column value is:

        1. If no matched row on the right side, the column value of the left side row.
        2. If there is exactly one corresponding row on the right side, the column value
           of the matching row.
        3. If there are multiple corresponding rows, the column value of a random row.

        Parameters
        ----------
        data_obj: Reader-like
            The data to be used for updating. Acceptable types are:
            - Pandas DataFrame, Pyarrow Table, Dataset, Scanner,
            Iterator[RecordBatch], or RecordBatchReader
            The data must include the join column (right_on) and the columns to update.
        left_on: str, default "_rowid"
            The name of the column in the fragment to join on.
        right_on: str or None
            The name of the column in data_obj to join on. If None, defaults to left_on.
        schema: pa.Schema, optional
            The schema of the data. If not specified, the schema will be inferred.
        with_offsets: bool, default False
            If True, also return the physical row offsets (0-based within this
            fragment) that matched the join, serialized in the portable
            RoaringBitmap format. Pass them to
            :class:`LanceOperation.Update <lance.LanceOperation.Update>` as
            ``updated_fragment_offsets`` with ``update_mode="rewrite_columns"``
            so a commit over stable row ids refreshes row-level version
            metadata for the matched rows only.
        strategy: {"auto", "hash", "sort_merge"}, default "auto"
            The update join algorithm. ``auto`` selects an algorithm using the row and
            estimated-memory thresholds.
        max_hash_rows: int, optional
            The largest right-side row count eligible for the hash path in ``auto``
            mode. Must be specified together with ``max_hash_bytes``. The default is
            250,000 rows.
        max_hash_bytes: int, optional
            The largest estimated right-side allocation eligible for the hash path in
            ``auto`` mode. Must be specified together with ``max_hash_rows``. The
            default is 1 GiB.
        external_memory_pool_bytes: int, optional
            The memory-pool budget (in bytes) used for the spillable sort-merge
            DataFusion pool and for LHS fragment-decode budgeting across both
            ``hash`` and ``sort_merge`` strategies. This does not bound total
            process memory or the in-memory RHS hash table. If an indivisible
            legacy V1 row group or V2.0 single row/retained page exceeds this
            budget, the update raises ``NotImplementedError`` before decoding it.
            If unset, the operation uses ``LANCE_MEM_POOL_SIZE`` or a
            container-aware default (up to 256 MiB).
        max_temp_directory_bytes: int, optional
            The maximum temporary spill-directory usage for the sort-merge path.
        skip_null: bool, default False
            If True, a null value in data_obj keeps the existing value of the
            matched row instead of overwriting it with null. Only top-level nulls
            are skipped: a non-null struct replaces the old struct as a whole,
            including its null children. A row of data_obj whose columns other
            than right_on are all null changes nothing and is treated as
            unmatched, so it is excluded from the offsets returned with
            ``with_offsets``.

        Returns
        -------
        Tuple[FragmentMetadata, List[int]]
            A tuple of:
            - FragmentMetadata: The updated fragment metadata
            - List[int]: The list of field IDs that were modified

            When ``with_offsets`` is True, the tuple has a third element:
            - bytes: The matched physical row offsets as portable
              RoaringBitmap bytes

        Examples
        --------

        >>> import lance
        >>> import pyarrow as pa
        >>> # Create initial dataset
        >>> df = pa.table({
        ...     'id': [1, 2],
        ...     'name': ['a', 'b'],
        ...     'value': [10, 20]
        ... })
        >>> dataset = lance.write_dataset(df, "dataset")
        >>> # Prepare update data with _rowid (must be UInt64)
        >>> update_data = pa.table({
        ...     'id': [1],
        ...     'name': ['x'],
        ...     'value': [100]
        ... })
        >>> # Update the fragment
        >>> fragment = dataset.get_fragment(0)
        >>> updated_fragment, fields_modified = fragment.update_columns(
        ...     update_data,
        ...     left_on="id",
        ...     right_on="id"
        ... )
        >>> # Commit the changes
        >>> from lance import LanceOperation
        >>> op = LanceOperation.Update(
        ...     updated_fragments=[updated_fragment],
        ...     fields_modified=fields_modified,
        ... )
        >>> dataset = lance.LanceDataset.commit(
        ...     "dataset",
        ...     op,
        ...     read_version=dataset.version
        ... )

        See Also
        --------
        LanceFragment.merge :
            Merge new columns into this fragment (adds columns).
        LanceDataset.update :
            Update rows in the entire dataset.

        Notes
        -----
        - The columns to update must already exist in the fragment
        - ``right_on`` is removed from the replacement payload and cannot be updated
        - When ``left_on`` and ``right_on`` differ, a replacement column named
          ``left_on`` can update the left join key
        - Metadata columns (_rowid, _rowaddr) cannot be updated
        - Large update inputs may use temporary spill storage
        - If the right side contains duplicate join keys, which matching row is
          selected is undefined
        - This is a low-level API; for most use cases, use Dataset.update() instead
        """
        if right_on is None:
            right_on = left_on

        reader = _coerce_merge_reader(data_obj, schema)
        metadata, fields_modified, matched_offsets = self._fragment.update_columns(
            reader,
            left_on,
            right_on,
            with_offsets,
            strategy,
            max_hash_rows,
            max_hash_bytes,
            external_memory_pool_bytes,
            max_temp_directory_bytes,
            skip_null,
        )
        if matched_offsets is not None:
            return metadata, fields_modified, matched_offsets
        return metadata, fields_modified

    @overload
    def update_columns_from_stream(
        self,
        data_obj: ReaderLike,
        schema: Optional[pa.Schema] = None,
        *,
        batch_size: Optional[int] = None,
        with_offsets: Literal[False] = False,
    ) -> Tuple[FragmentMetadata, List[int]]: ...

    @overload
    def update_columns_from_stream(
        self,
        data_obj: ReaderLike,
        schema: Optional[pa.Schema] = None,
        *,
        batch_size: Optional[int] = None,
        with_offsets: Literal[True],
    ) -> Tuple[FragmentMetadata, List[int], bytes]: ...

    def update_columns_from_stream(
        self,
        data_obj: ReaderLike,
        schema: Optional[pa.Schema] = None,
        *,
        batch_size: Optional[int] = None,
        with_offsets: bool = False,
    ) -> Union[
        Tuple[FragmentMetadata, List[int]],
        Tuple[FragmentMetadata, List[int], bytes],
    ]:
        """
        Overwrite existing columns from data aligned with this fragment's rows.

        Unlike :meth:`update_columns`, there is no join and the current values
        are never read, so column payload memory is bounded by the size of the
        batches in ``data_obj`` and by ``batch_size`` rather than by the
        fragment. Alignment bookkeeping retains a bitmap of the live row
        offsets, so total memory is not independent of fragment size. The
        data must supply every live row exactly once, in
        ascending ``_rowaddr`` order (what an in-order scan of this fragment,
        the default, returns), and must carry each row's ``_rowaddr``. Every
        ``_rowaddr`` is checked against the row it lands on, so data that
        skips, reorders, or adds a row is rejected rather than written onto
        other rows. The legacy file format is not supported.

        Parameters
        ----------
        data_obj: Reader-like
            The new values: a ``_rowaddr`` column (UInt64) plus the columns to
            overwrite. Struct columns must be supplied with all their fields,
            and blob columns as logical blobs (see :func:`lance.blob_array`).
            Acceptable types are the same as for :meth:`update_columns`.
        schema: pa.Schema, optional
            The schema of the data. If not specified, the schema will be inferred.
        batch_size: int, optional
            How many rows are processed at a time.
        with_offsets: bool, default False
            If True, also return the physical row offsets that were rewritten
            (every live row), serialized as in :meth:`update_columns`.

        Returns
        -------
        Tuple[FragmentMetadata, List[int]]
            The updated fragment metadata and the modified field IDs, plus the
            offsets when ``with_offsets`` is True. Commit them with
            :class:`LanceOperation.Update <lance.LanceOperation.Update>`,
            ``update_mode="rewrite_columns"`` and the offsets as
            ``updated_fragment_offsets``, against the version this fragment was
            read from. Without that mode, a data overlay on a rewritten field
            keeps overriding the new values; without it or the offsets, a
            dataset with stable row ids does not advance
            ``_row_last_updated_at_version``.

        Examples
        --------

        >>> import lance
        >>> import pyarrow as pa
        >>> dataset = lance.write_dataset(
        ...     pa.table({"id": [1, 2, 3], "value": [10, 20, 30]}), "aligned"
        ... )
        >>> fragment = dataset.get_fragment(0)
        >>> rows = fragment.to_table(columns=["value"], with_row_address=True)
        >>> new_values = pa.table({
        ...     "_rowaddr": rows["_rowaddr"],
        ...     "value": pa.compute.multiply(rows["value"], 2),
        ... })
        >>> metadata, fields_modified, offsets = fragment.update_columns_from_stream(
        ...     new_values, with_offsets=True
        ... )
        >>> dataset = lance.LanceDataset.commit(
        ...     "aligned",
        ...     lance.LanceOperation.Update(
        ...         updated_fragments=[metadata],
        ...         fields_modified=fields_modified,
        ...         update_mode="rewrite_columns",
        ...         updated_fragment_offsets={metadata.id: offsets},
        ...     ),
        ...     read_version=dataset.version,
        ... )
        >>> dataset.to_table()["value"].to_pylist()
        [20, 40, 60]
        """
        reader = _coerce_merge_reader(data_obj, schema)
        metadata, fields_modified, matched_offsets = (
            self._fragment.update_columns_from_stream(
                reader, batch_size=batch_size, with_offsets=with_offsets
            )
        )
        if matched_offsets is not None:
            return metadata, fields_modified, matched_offsets
        return metadata, fields_modified

    def merge_columns(
        self,
        value_func: (
            Dict[str, str]
            | BatchUDF
            | ReaderLike
            | Callable[[pa.RecordBatch], pa.RecordBatch]
        ),
        columns: Optional[list[str]] = None,
        batch_size: Optional[int] = None,
        reader_schema: Optional[pa.Schema] = None,
        return_cleanup: bool = False,
    ) -> (
        Tuple[FragmentMetadata, LanceSchema]
        | Tuple[FragmentMetadata, LanceSchema, FragmentAddColumnsCleanup]
    ):
        """Add columns to this Fragment.

        .. warning::

            Internal API. This method is not intended to be used by end users.

        The parameters and their interpretation are the same as in the
        :meth:`lance.LanceDataset.add_columns` operation.

        The only difference is that, instead of modifying the dataset, a new
        fragment is created.  The new schema of the fragment is returned as well.
        These can be used in a later operation to commit the changes to the dataset.

        A child added to a stored ``list<struct>`` column needs lists of the same
        length as the stored lists in every row. A child added to a stored struct
        must not leave a row without a value for a required field: see
        :meth:`lance.LanceDataset.add_columns`. Otherwise this raises ``ValueError`` and
        the new data file is removed.

        Set ``return_cleanup=True`` to also return a cleanup token that owns only
        the files staged by this operation. Retain the token until the outer merge
        commits. If the commit definitively fails, call ``cleanup.cleanup()``.
        Dropping the token does not remove files because a failed commit response
        can have an ambiguous outcome.

        See Also
        --------
        lance.LanceOperation.Merge :
            The operation used to commit these changes to the dataset. See the
            doc page for an example of using this API.

        Returns
        -------
        Tuple[FragmentMetadata, LanceSchema] or
        Tuple[FragmentMetadata, LanceSchema, FragmentAddColumnsCleanup]
            A new fragment with the added column(s), the final schema, and, when
            requested, an explicit cleanup token for the staged files.
        """
        transforms = normalize_transform(value_func, self, columns, reader_schema)

        if isinstance(transforms, BatchUDF):
            if transforms.cache is not None:
                raise ValueError(
                    "A checkpoint file cannot be used when applying a UDF with "
                    "LanceFragment.merge_columns.  You must apply your own "
                    "checkpointing for fragment-level operations."
                )

        if isinstance(transforms, pa.RecordBatchReader):
            if return_cleanup:
                return self._fragment.add_columns_from_reader_with_cleanup(
                    transforms, batch_size
                )
            return self._fragment.add_columns_from_reader(transforms, batch_size)
        else:
            if return_cleanup:
                return self._fragment.add_columns_with_cleanup(
                    transforms, columns, batch_size
                )
            return self._fragment.add_columns(transforms, columns, batch_size)

    def write_overlay(self, columns: List[str]) -> OverlayWriter:
        """Stage a data overlay supplying new values for cells of this fragment.

        A data overlay replaces the values of selected ``(row, column)`` cells
        without rewriting the fragment's base data files. The returned writer
        stages one overlay file; commit its result with
        :class:`lance.dataset.LanceOperation.DataOverlay` against the dataset
        version this fragment was opened on.

        .. warning::

            Internal API. This method is not intended to be used by end users.

        Parameters
        ----------
        columns : List[str]
            Names of the dataset columns the overlay may cover. Each batch fed
            to the writer must carry ``_rowaddr`` plus a subset of these
            columns, with the same type and nullability as in the dataset. A
            struct column must be declared and written as a whole.

        Returns
        -------
        OverlayWriter

        Examples
        --------
        Replace ``val`` at two rows and ``tag`` at one row of fragment 0 with a
        single sparse overlay. Release builds refuse datasets with overlays
        unless ``LANCE_ENABLE_UNSTABLE_DATA_OVERLAY_FILES`` is set:

        >>> import os
        >>> import lance
        >>> import pyarrow as pa
        >>> os.environ["LANCE_ENABLE_UNSTABLE_DATA_OVERLAY_FILES"] = "1"
        >>> table = pa.table({"val": [0, 10, 20, 30], "tag": ["a", "b", "c", "d"]})
        >>> dataset = lance.write_dataset(table, "overlay_example")
        >>> fragment = dataset.get_fragment(0)
        >>> addrs = fragment.to_table(with_row_address=True)["_rowaddr"].to_pylist()
        >>> with fragment.write_overlay(["val", "tag"]) as writer:
        ...     writer.write_batch(
        ...         pa.table(
        ...             {
        ...                 "_rowaddr": pa.array([addrs[1], addrs[3]], pa.uint64()),
        ...                 "val": [11, 33],
        ...             }
        ...         )
        ...     )
        ...     writer.write_batch(
        ...         pa.table(
        ...             {"_rowaddr": pa.array([addrs[2]], pa.uint64()), "tag": ["C"]}
        ...         )
        ...     )
        ...     group = writer.finish()
        >>> group.fragment_id
        0
        >>> op = lance.LanceOperation.DataOverlay([group])
        >>> dataset = lance.LanceDataset.commit(
        ...     dataset, op, read_version=dataset.version
        ... )
        >>> dataset.to_table().to_pydict()
        {'val': [0, 11, 20, 33], 'tag': ['a', 'b', 'C', 'd']}

        See Also
        --------
        lance.dataset.LanceOperation.DataOverlay :
            The operation used to commit the staged overlay.
        """
        return OverlayWriter(self._fragment.write_overlay(list(columns)))

    def delete(self, predicate: str) -> FragmentMetadata | None:
        """Delete rows from this Fragment.

        This will add or update the deletion file of this fragment. It does not
        modify or delete the data files of this fragment. If no rows are left after
        the deletion, this method will return None.

        .. warning::

            Internal API. This method is not intended to be used by end users.

        Parameters
        ----------
        predicate: str
            A SQL predicate that specifies the rows to delete.

        Returns
        -------
        FragmentMetadata or None
            A new fragment containing the new deletion file, or None if no rows left.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> tab = pa.table({"a": [1, 2, 3], "b": [4, 5, 6]})
        >>> dataset = lance.write_dataset(tab, "dataset")
        >>> frag = dataset.get_fragment(0)
        >>> frag.delete("a > 1")
        FragmentMetadata(id=0, files=[DataFile(path='...', fields=[0, 1], ...), ...)
        >>> frag.delete("a > 0") is None
        True

        See Also
        --------
        lance.LanceOperation.Delete :
            The operation used to commit these changes to a dataset. See the
            doc page for an example of using this API.
        """
        raw_fragment = self._fragment.delete(predicate)
        if raw_fragment is None:
            return None
        return raw_fragment.metadata()

    def delete_rows(self, offsets: "Iterable[int]") -> FragmentMetadata | None:
        """Delete rows by their local (within-fragment) physical row offsets.

        Adds the given 0-based offsets to this fragment's deletion file and
        returns a new fragment, or None if no rows are left. Unlike
        :meth:`delete`, this deletes exactly the supplied rows without
        re-evaluating a SQL predicate -- useful when the caller already knows
        which rows to delete (e.g. offsets collected from a prior scan).

        .. warning::

            Internal API. This method is not intended to be used by end users.
        """
        raw_fragment = self._fragment.delete_rows([int(o) for o in offsets])
        if raw_fragment is None:
            return None
        return raw_fragment.metadata()

    @property
    def schema(self) -> pa.Schema:
        """Return the schema of this fragment."""

        return self._fragment.schema()

    def data_files(self) -> List[DataFile]:
        """Return the data files of this fragment."""

        return self._fragment.data_files()

    def deletion_file(self) -> Optional[str]:
        """Return the deletion file, if any"""
        return self._fragment.deletion_file()

    def deletion_vector(self) -> Optional[Bitmap]:
        """Return the deleted physical row offsets in this fragment.

        Offsets are fragment-local, matching the Rust deletion vector. Returns
        ``None`` when this fragment has no deletion file. Inline deletion
        vectors stored in fragment metadata are included. Existing APIs
        :meth:`deletion_file`, :attr:`num_deletions`, and
        :attr:`~lance.fragment.DeletionFile.num_deleted_rows` are unchanged.

        Returns
        -------
        Bitmap or None
            Deleted physical offsets, or ``None`` if this fragment has no
            deletions.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> tab = pa.table({"a": [1, 2, 3]})
        >>> dataset = lance.write_dataset(tab, "dataset")
        >>> frag = dataset.get_fragment(0)
        >>> frag.deletion_vector() is None
        True
        >>> _ = dataset.delete("a = 2")
        >>> dataset.get_fragment(0).deletion_vector() == [1]
        True
        """
        return self._fragment.deletion_vector()

    @property
    def metadata(self) -> FragmentMetadata:
        """Return the metadata of this fragment.

        Returns
        -------
        FragmentMetadata
        """
        return self._fragment.metadata()


class OverlayWriter:
    """Stages one data overlay file for one fragment.

    Obtain one from :meth:`LanceFragment.write_overlay`. Feed it batches with
    :meth:`write_batch`, then call :meth:`finish` to close the staged file and
    obtain the :class:`~lance.dataset.LanceOperation.DataOverlayGroup` to
    commit. Used as a context manager, leaving the block without having called
    :meth:`finish` (including by an exception) aborts the writer and discards
    the staged file.

    .. warning::

        Internal API. This class is not intended to be used by end users.

    Every batch must contain a non-null ``uint64`` ``_rowaddr`` column that
    addresses rows of the writer's fragment in strictly ascending order, plus
    one or more of the columns declared when the writer was opened. Row
    addresses must also keep ascending across batches for each column.

    Coverage is independent from the value itself: a null value overwrites the
    covered cell with null, whereas a row address that is never written leaves
    the base value in place. Columns written for different subsets of rows
    produce a sparse overlay; a column never written is left untouched.

    The staged overlay is bound to the dataset version the fragment was opened
    on, so pass that version as ``read_version`` when committing.
    """

    def __init__(self, writer: _OverlayWriter):
        self._writer = writer
        self._finished = False

    def __enter__(self) -> OverlayWriter:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if not self._finished:
            self.abort()

    def write_batch(self, batch: Union[pa.RecordBatch, pa.Table]) -> None:
        """Stage the values of ``batch``.

        Parameters
        ----------
        batch : pa.RecordBatch or pa.Table
            ``_rowaddr`` plus a subset of the declared overlay columns. A table
            is written one record batch at a time.
        """
        if isinstance(batch, pa.Table):
            indices = _nested_struct_indices(batch.schema)
            for record_batch in batch.to_batches():
                if indices:
                    record_batch = _rebase_nested_structs(record_batch, indices)
                self._writer.write_batch(record_batch)
        else:
            if isinstance(batch, pa.RecordBatch):
                batch = _rebase_nested_structs(batch)
            self._writer.write_batch(batch)

    def finish(self) -> Optional[LanceOperation.DataOverlayGroup]:
        """Close the staged file and describe it for a ``DataOverlay`` commit.

        Returns
        -------
        Optional[LanceOperation.DataOverlayGroup]
            The group to include in
            :class:`~lance.dataset.LanceOperation.DataOverlay`, or ``None``
            when no cells were written (the empty file is removed).
        """
        group = self._writer.finish()
        self._finished = True
        return group

    def abort(self) -> None:
        """Discard the staged file. A no-op once finished or aborted."""
        self._writer.abort()
        self._finished = True


if TYPE_CHECKING:

    @overload
    def write_fragments(
        data: ReaderLike,
        dataset_uri: Union[str, Path, LanceDataset],
        schema: Optional[pa.Schema] = None,
        *,
        return_transaction: Literal[True],
        mode: str = "append",
        max_rows_per_file: int = 1024 * 1024,
        max_rows_per_group: Optional[int] = 1024,
        max_bytes_per_file: int = DEFAULT_MAX_BYTES_PER_FILE,
        data_cache_bytes: Optional[int] = None,
        max_page_bytes: Optional[int] = None,
        progress: Optional[FragmentWriteProgress] = None,
        data_storage_version: Optional[str] = None,
        use_legacy_format: Optional[bool] = None,
        storage_options: Optional[Dict[str, str]] = None,
        enable_stable_row_ids: bool = False,
        target_bases: Optional[List[str]] = None,
        target_all_bases: Optional[bool] = None,
        initial_bases: Optional[List["DatasetBasePath"]] = None,
        base_store_params: Optional[Dict[str, Dict[str, str]]] = None,
        external_blob_mode: Literal["reference", "ingest"] = "reference",
        allow_external_blob_outside_bases: bool = False,
        namespace_client: Optional[LanceNamespace] = None,
        table_id: Optional[List[str]] = None,
        session: Optional[Session] = None,
    ) -> Transaction: ...

    @overload
    def write_fragments(
        data: ReaderLike,
        dataset_uri: Union[str, Path, LanceDataset],
        schema: Optional[pa.Schema] = None,
        *,
        return_transaction: Literal[False] = False,
        mode: str = "append",
        max_rows_per_file: int = 1024 * 1024,
        max_rows_per_group: Optional[int] = 1024,
        max_bytes_per_file: int = DEFAULT_MAX_BYTES_PER_FILE,
        data_cache_bytes: Optional[int] = None,
        max_page_bytes: Optional[int] = None,
        progress: Optional[FragmentWriteProgress] = None,
        data_storage_version: Optional[str] = None,
        use_legacy_format: Optional[bool] = None,
        storage_options: Optional[Dict[str, str]] = None,
        enable_stable_row_ids: bool = False,
        target_bases: Optional[List[str]] = None,
        target_all_bases: Optional[bool] = None,
        initial_bases: Optional[List["DatasetBasePath"]] = None,
        base_store_params: Optional[Dict[str, Dict[str, str]]] = None,
        external_blob_mode: Literal["reference", "ingest"] = "reference",
        allow_external_blob_outside_bases: bool = False,
        namespace_client: Optional[LanceNamespace] = None,
        table_id: Optional[List[str]] = None,
        session: Optional[Session] = None,
    ) -> List[FragmentMetadata]: ...


def write_fragments(
    data: ReaderLike,
    dataset_uri: Union[str, Path, LanceDataset],
    schema: Optional[pa.Schema] = None,
    *,
    return_transaction: bool = False,
    mode: str = "append",
    max_rows_per_file: int = 1024 * 1024,
    max_rows_per_group: Optional[int] = 1024,
    max_bytes_per_file: int = DEFAULT_MAX_BYTES_PER_FILE,
    data_cache_bytes: Optional[int] = None,
    max_page_bytes: Optional[int] = None,
    progress: Optional[FragmentWriteProgress] = None,
    data_storage_version: Optional[str] = None,
    use_legacy_format: Optional[bool] = None,
    storage_options: Optional[Dict[str, str]] = None,
    enable_stable_row_ids: bool = False,
    target_bases: Optional[List[str]] = None,
    target_all_bases: Optional[bool] = None,
    initial_bases: Optional[List["DatasetBasePath"]] = None,
    base_store_params: Optional[Dict[str, Dict[str, str]]] = None,
    external_blob_mode: Literal["reference", "ingest"] = "reference",
    allow_external_blob_outside_bases: bool = False,
    namespace_client: Optional[LanceNamespace] = None,
    table_id: Optional[List[str]] = None,
    session: Optional[Session] = None,
) -> List[FragmentMetadata] | Transaction:
    """
    Write data into one or more fragments.

    .. warning::

        This is a low-level API intended for manually implementing distributed
        writes. For most users, :func:`lance.write_dataset` is the recommended API.

    Parameters
    ----------
    data : pa.Table or pa.RecordBatchReader
        The data to be written to the fragment.
    dataset_uri : str, Path, or LanceDataset
        The URI of the dataset or the dataset object.
    schema : pa.Schema, optional
        The schema of the data. If not specified, the schema will be inferred
        from the data.
    return_transaction: bool, default False
        If it's true, the transaction will be returned.
    mode : str, default "append"
        The write mode. If "append" is specified, the data will be checked
        against the existing dataset's schema. Otherwise, pass "create" or
        "overwrite" to assign new field ids to the schema.
    max_rows_per_file : int, default 1024 * 1024
        The maximum number of rows per data file.
    max_rows_per_group : int, optional, default 1024
        The maximum number of rows per group in the data file. ``None`` leaves
        the writer default in place.
    max_bytes_per_file : int, default 90 * 1024 * 1024 * 1024
        The max number of bytes to write before starting a new file. This is a
        soft limit. This limit is checked after each group is written, which
        means larger groups may cause this to be overshot meaningfully. This
        defaults to 90 GB, since we have a hard limit of 100 GB per file on
        object stores.
    data_cache_bytes : int, optional
        Total bytes to buffer for column data before writing pages. The budget
        is divided evenly across top-level columns. If not set, the current
        file writer uses 8 MiB per column. Ignored for legacy V1 files.
    max_page_bytes : int, optional
        Best-effort maximum page size in bytes. If not set, the current file
        writer uses its configured default. Ignored for legacy V1 files.
    progress : FragmentWriteProgress, optional
        *Experimental API*. Progress tracking for writing the fragment. Pass
        a custom class that defines hooks to be called when each fragment is
        starting to write and finishing writing.
    data_storage_version: optional, str, default None
        The version of the data storage format to use. Newer versions are more
        efficient but require newer versions of lance to read.  The default (None)
        will use the 2.0 version.  See the user guide for more details.
    use_legacy_format : optional, bool, default None
        Deprecated method for setting the data storage version. Use the
        `data_storage_version` parameter instead.
    storage_options : Optional[Dict[str, str]]
        Extra options that make sense for a particular storage connection. This is
        used to store connection parameters like credentials, endpoint, etc.
    enable_stable_row_ids: bool
        Has no effect. Row ids are not assigned by this function; they are
        assigned when the fragments are committed to a dataset (e.g. via
        :class:`lance.LanceOperation.Append`, or
        :class:`lance.LanceOperation.Merge` when merging staged fragments
        with existing ones, together with :meth:`lance.LanceDataset.commit`),
        based on whether the target dataset uses stable row ids.
    target_bases : list of str, optional
        References to base paths where data should be written. Can be
        specified in all modes.

        A string equal to the dataset URI targets the dataset's primary
        storage. Every other string must match exactly one registered base,
        either by its name (e.g., "hot", "archive") or by its path URI (e.g.,
        "s3://bucket1/data"). A string that matches more than one base is
        rejected.

        **CREATE mode**: References must match bases in `initial_bases`
        **APPEND/OVERWRITE modes**: References must match bases in the
        existing manifest
    target_all_bases : bool, optional
        Write new data files round-robin across every base registered in the
        manifest, resolved at execution time. When True, the dataset's
        primary storage participates as the first slot. Cannot be combined
        with `target_bases`.
    initial_bases : list of DatasetBasePath, optional
        Base paths to register when creating a new dataset (CREATE mode only).

        This allows `target_bases` references to be resolved during fragment
        writing. Example:

        >>> from lance import DatasetBasePath
        >>> initial_bases = [DatasetBasePath(path="s3://bucket1/data", name="base1")]

        **Only valid in CREATE mode**. Will raise an error if used with
        APPEND/OVERWRITE modes.
    base_store_params : dict of str to dict, optional
        Runtime-only object store parameters keyed by base path URI or URI
        prefix. Each value is a dict of storage options for the bases it
        matches; the most specific match applies. These settings are not
        persisted to the manifest. When no entry matches a base, top-level
        ``storage_options`` is used as a fallback. If ``dataset_uri`` is a
        LanceDataset and this is omitted, the dataset's base store params are
        inherited.
    external_blob_mode: {"reference", "ingest"}, default "reference"
        How external blob URIs are handled on write.

        - ``"reference"`` stores the URI as an external blob reference.
        - ``"ingest"`` reads the external bytes during write and stores them in
          Lance-managed storage using the normal inline / packed / dedicated
          thresholds.
    allow_external_blob_outside_bases: bool, default False
        If False, external blob URIs must map to a registered non-dataset-root
        base path. If True, external blob URIs outside registered bases are
        allowed. Only valid when ``external_blob_mode="reference"``. Setting
        this to True with ``"ingest"`` mode raises an error.
    namespace_client : optional, LanceNamespace
        A namespace client for automatic credential refresh. When provided with
        `table_id`, a storage options provider will be created automatically to
        refresh credentials via the namespace. Must be provided together with
        `table_id`. The caller should provide initial/merged storage options via
        the `storage_options` parameter.
    table_id : optional, List[str]
        The table identifier when using a namespace (e.g., ["my_table"]).
        Must be provided together with `namespace_client`.
    session : optional, Session
        A session to reuse across operations. The session holds shared caches
        (metadata and index) and the object store registry.

    Returns
    -------
    List[FragmentMetadata] | Transaction
        If return_transaction is False:
            a list of :class:`FragmentMetadata` for the fragments written. The
            fragment ids are left as zero meaning they are not yet specified. They
            will be assigned when the fragments are committed to a dataset.

        If return_transaction is True:
            The write transaction. The type of transaction will correspond to
            the mode parameter specified. This transaction can be passed to
            :meth:`LanceDataset.commit`.

    """
    from .dataset import LanceDataset

    # Validate namespace_client and table_id are provided together
    if namespace_client is not None and table_id is None:
        raise ValueError(
            "Both 'namespace_client' and 'table_id' must be provided together."
        )
    elif table_id is not None and namespace_client is None:
        raise ValueError(
            "Both 'namespace_client' and 'table_id' must be provided together."
        )

    reader = _coerce_reader(data, schema)

    if isinstance(dataset_uri, Path):
        dataset_uri = str(dataset_uri)
    elif isinstance(dataset_uri, LanceDataset):
        if base_store_params is None:
            base_store_params = dataset_uri._base_store_params
        if storage_options is None:
            storage_options = dataset_uri._storage_options
        if session is not None and not session.is_same_as(dataset_uri.session()):
            raise ValueError(
                "The provided session is not the destination dataset's own "
                "session. Please pass the dataset's session or omit the "
                "'session' parameter."
            )
        dataset_uri = dataset_uri._ds
    elif not isinstance(dataset_uri, str):
        raise TypeError(f"Unknown dataset_uri type {type(dataset_uri)}")

    if use_legacy_format is not None:
        warnings.warn(
            "use_legacy_format is deprecated, use data_storage_version instead",
            DeprecationWarning,
        )
        if use_legacy_format:
            data_storage_version = "legacy"
        else:
            data_storage_version = "stable"

    function = _write_fragments_transaction if return_transaction else _write_fragments

    return function(
        dataset_uri,
        reader,
        mode=mode,
        max_rows_per_file=max_rows_per_file,
        max_rows_per_group=max_rows_per_group,
        max_bytes_per_file=max_bytes_per_file,
        data_cache_bytes=data_cache_bytes,
        max_page_bytes=max_page_bytes,
        progress=progress,
        data_storage_version=data_storage_version,
        storage_options=storage_options,
        namespace_client=namespace_client,
        table_id=table_id,
        enable_stable_row_ids=enable_stable_row_ids,
        target_bases=target_bases,
        target_all_bases=target_all_bases,
        initial_bases=initial_bases,
        base_store_params=base_store_params,
        external_blob_mode=external_blob_mode,
        allow_external_blob_outside_bases=allow_external_blob_outside_bases,
        session=session,
    )


class FragmentSession:
    def __init__(self, session):
        self._session = session

    def take(self, indices):
        """
        Take rows from this fragment based on the offset in the fragment.

        Parameters
        ----------
        indices : Array or array-like
            indices of rows to select in the fragment.

        Returns
        -------
        table : pyarrow.Table
        """
        return pa.Table.from_batches([self._session.take(indices)])
