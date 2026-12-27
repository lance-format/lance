# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

from __future__ import annotations

import copy
import json
import operator
import os
import random
import re
import time
import warnings
from contextlib import nullcontext
from dataclasses import asdict
from datetime import timedelta
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)
from uuid import UUID

import pyarrow as pa
import pyarrow.dataset
from pyarrow import Schema

from lance.log import LOGGER

from ._dataset.cleanup import CleanupPolicy, KeepOne, _cleanup_policy_to_json
from ._dataset.delta import DatasetDelta, _DatasetDeltaBuilder
from ._dataset.merge_insert import MergeInsertAnalysis as MergeInsertAnalysis
from ._dataset.merge_insert import MergeInsertBuilder
from ._dataset.optimize import AutoCleanupConfig, DatasetOptimizer
from ._dataset.refs import (
    Branches,
    Tags,
    TransactionHistoryPage,
    Version,
    VersionRef,
    _convert_version_timestamp,
    _timestamp_from_nanos,
)
from ._dataset.scanner import (
    _BLOB_PANDAS_MODE_LAZY,
    ColumnOrdering,
    LanceScanner,
    ScannerBuilder,
    VectorSearchQuery,
    _check_non_negative,
    _check_positive,
    _contains_blob_field,
    _serialize_expression,
    _slice_tuples,
    _without_pagination_and_ordering,
)
from ._dataset.sql import SqlQueryBuilder
from ._dataset.stats import LanceStats
from ._dataset.transaction import (
    AlterColumn,
    BulkCommitResult,
    DeleteResult,
    LanceOperation,
    Transaction,
    UpdateResult,
)

# Imported at runtime, not only for the annotations below: importing it here
# is what registers `Bitmap` as a `collections.abc.MutableSet`.
from .bitmap import Bitmap  # noqa: TC001
from .blob import DEFAULT_BLOB_BUFFER_SIZE, BlobFile, _validate_buffer_size
from .cuvs import is_cuvs_accelerator
from .dependencies import (
    _check_for_numpy,
    _check_for_torch,
    _is_pydantic_base_model_class,
    _validate_pydantic_list,
    model_to_dict,
    torch,
)
from .dependencies import numpy as np
from .dependencies import pandas as pd
from .fragment import FragmentSlice, LanceFragment
from .indices import IndexConfig, IndexSegment, ScalarIndexEvaluation
from .lance import (
    CleanupExplanation,
    CleanupStats,
    DatasetBasePath,
    ExpireVersionsPlan,
    ExpireVersionsStats,
    IOStats,
    LanceSchema,
    ManifestInfo,
    ReadSnapshot,
    ScanStatistics,
    _Dataset,
    _write_dataset,
    indices,
)
from .lance import __version__ as __version__
from .lance import _Session as Session
from .query import (
    CheckedIndexedBm25,
    DocumentGranularity,
    FullTextQuery,
    MinHashQuery,
)
from .types import (
    AUTO_COLUMN_GROUP_OWNER,
    ColumnGroupSpec,
    CreateColumnGroupSpec,
    RegroupColumnGroupsRequest,
    RegroupGroup,
    _coerce_merge_reader,
    _coerce_reader,
    _coerce_source,
    _WriteSource,
)
from .udf import BatchUDF, normalize_transform
from .udf import BatchUDFCheckpoint as BatchUDFCheckpoint
from .udf import batch_udf as batch_udf
from .util import (
    _check_io_parallelism,
    _check_take_indices,
    _normalize_index_segment_ids,
    _target_partition_size_to_num_partitions,
    sanitize_ts,
    td_to_micros,
)

if TYPE_CHECKING:
    from pyarrow._compute import Expression

    from lance.namespace import LanceNamespace

    from . import mem_wal
    from ._dataset.index import Index, IndexInformation
    from .commit import CommitLock
    from .lance.indices import (
        IndexDescription,
        IndexLabelStatistics,
        IndexNGramStatistics,
        IndexScanStatistics,
        IndexTermStatistics,
    )
    from .progress import FragmentWriteProgress, IndexProgress
    from .types import ReaderLike
    from .util import ts_types

LANCE_COMMIT_MESSAGE_KEY = "__lance_commit_message"
# Mirrors Rust's `lance::dataset::DEFAULT_COMMIT_TIMEOUT`; keep the two in sync.
_DEFAULT_COMMIT_TIMEOUT = timedelta(minutes=30)

# FTS build options that create_scalar_index accepts as keyword arguments. With
# an IndexConfig they are written into its parameters, which use the same names.
_FTS_INDEX_OPTIONS = (
    "analyzer",
    "document_granularity",
    "covering_columns",
    "with_position",
    "base_tokenizer",
    "language",
    "max_token_length",
    "lower_case",
    "stem",
    "remove_stop_words",
    "custom_stop_words",
    "ascii_folding",
    "min_ngram_length",
    "max_ngram_length",
    "prefix_only",
    "block_size",
    "split_identifiers",
    "split_on_numerics",
    "preserve_original",
    "index_operators",
    "memory_limit",
    "num_workers",
    "format_version",
)
# None disables the token length limit and selects the built-in stop words.
# For the other options, None means the default, so it leaves the config as is.
_FTS_OPTIONS_WITH_NONE = ("max_token_length", "custom_stop_words")
# Computed by scans, never stored: `is_system_column` in lance-core.
_ROW_METADATA_COLUMNS = (
    "_rowid",
    "_rowaddr",
    "_rowoffset",
    "_row_created_at_version",
    "_row_last_updated_at_version",
)


def _resolve_blob_selection(
    ids: Optional[Union[List[int], pa.Array]],
    addresses: Optional[Union[List[int], pa.Array]],
    indices: Optional[Union[List[int], pa.Array]],
) -> Tuple[str, Union[List[int], pa.Array]]:
    if sum([bool(v is not None) for v in [ids, addresses, indices]]) != 1:
        raise ValueError("Exactly one of ids, indices, or addresses must be specified")

    if ids is not None:
        _check_take_indices(ids, "ids")
        return "ids", ids
    if addresses is not None:
        _check_take_indices(addresses, "addresses")
        return "addresses", addresses
    if indices is not None:
        _check_take_indices(indices)
        return "indices", indices
    raise ValueError("Either ids, addresses, or indices must be specified")


def _check_cleanup_args(
    retain_versions: Optional[int] = None,
    delete_rate_limit: Optional[int] = None,
    delete_concurrency: Optional[int] = None,
    versions: Optional[List[int]] = None,
    before_version: Optional[int] = None,
) -> None:
    """Reject negative counts and versions before they reach unsigned bindings."""
    _check_non_negative("retain_versions", retain_versions)
    _check_non_negative("delete_rate_limit", delete_rate_limit)
    _check_non_negative("delete_concurrency", delete_concurrency)
    _check_non_negative("before_version", before_version)
    # versions can be a NumPy array, whose truth value is ambiguous.
    if versions is not None:
        for version in versions:
            _check_non_negative("versions", version)


# Saved scan options that cannot change how many rows match the filter that is
# passed to ``count_rows``. That filter replaces a saved one.
_ROW_NEUTRAL_SCAN_OPTIONS = frozenset(
    {
        "batch_readahead",
        "batch_size",
        "batch_size_bytes",
        "blob_handling",
        "columns",
        "disable_scoring_autoprojection",
        "filter",
        "fragment_readahead",
        "ignored_scalar_indices",
        "index_segments",
        "io_buffer_size",
        "late_materialization",
        "limit",
        "offset",
        "order_by",
        "ordered_index",
        "ordered_results",
        "prefilter",
        "scan_in_order",
        "scan_stats_callback",
        "strict_batch_size",
        "substrait_aggregate",
        "use_scalar_index",
        "use_stats",
        "with_row_address",
        "with_row_id",
    }
)


def _snapshot_scan_scope_defaults(
    options: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if options is None:
        return None
    # Schema access and subsequent scans must not exhaust a scope iterator.
    for key in (
        "fragments",
        "fragment_slices",
        "index_segments",
        "ignored_scalar_indices",
    ):
        scope = options.get(key)
        if key == "ignored_scalar_indices":
            if isinstance(scope, dict) and scope.keys() == {"index_names"}:
                scope = scope["index_names"]
            # Reusable iterables can reflect changes to the names between scans.
            if not isinstance(scope, Iterator):
                continue
        if scope is not None:
            selection = (
                _normalize_index_segment_ids(scope)
                if key == "index_segments"
                else tuple(item for item in scope)
            )
            options = {**options, key: selection}
    return options


def _explicit_scan_options(**options: Optional[bytes]) -> dict[str, bytes]:
    # Existing scanner overrides may supply their own masks or aggregate when
    # these keywords are absent. An empty byte string still needs validation.
    return {key: value for key, value in options.items() if value is not None}


class IndexMergePlan:
    """A coordinator's plan for merging one logical index's segments.

    Produced by :meth:`LanceDataset.plan_index_segment_merge`. The wire form
    is JSON owned by the Rust core, so the plan pickles and ships to an
    executor without a shared object graph.
    """

    def __init__(self, payload: str):
        self._payload = payload
        self._fields: Dict[str, Any] = json.loads(payload)

    @classmethod
    def from_json(cls, payload: str) -> "IndexMergePlan":
        return cls(payload)

    def to_json(self) -> str:
        return self._payload

    @property
    def index_name(self) -> str:
        return self._fields["index_name"]

    @property
    def read_version(self) -> int:
        return self._fields["read_version"]

    @property
    def tasks(self) -> List[Dict[str, Any]]:
        return self._fields["tasks"]

    @property
    def task_ids(self) -> List[int]:
        return [task["task_id"] for task in self._fields["tasks"]]

    def __len__(self) -> int:
        return len(self._fields["tasks"])

    def __repr__(self) -> str:
        return (
            f"IndexMergePlan(index_name={self.index_name!r}, "
            f"read_version={self.read_version}, tasks={len(self)})"
        )


class IndexMergeResult:
    """One worker attempt's report for a merge task."""

    def __init__(self, payload: str):
        self._payload = payload
        self._fields: Dict[str, Any] = json.loads(payload)

    @classmethod
    def from_json(cls, payload: str) -> "IndexMergeResult":
        return cls(payload)

    def to_json(self) -> str:
        return self._payload

    @property
    def task_id(self) -> int:
        return self._fields["task_id"]

    @property
    def attempt_id(self) -> str:
        return self._fields["attempt_id"]

    @property
    def output_id(self) -> str:
        return self._fields["output"]["uuid"]

    def __repr__(self) -> str:
        return (
            f"IndexMergeResult(task_id={self.task_id}, "
            f"attempt_id={self.attempt_id!r}, output_id={self.output_id!r})"
        )


class LanceDataset(pa.dataset.Dataset):
    """A Lance Dataset in Lance format where the data is stored at the given uri."""

    def __init__(
        self,
        uri: Union[str, Path],
        version: Optional[int | str] = None,
        block_size: Optional[int] = None,
        index_cache_size: Optional[int] = None,
        metadata_cache_size: Optional[int] = None,
        commit_lock: Optional[CommitLock] = None,
        storage_options: Optional[Dict[str, str]] = None,
        serialized_manifest: Optional[bytes] = None,
        default_scan_options: Optional[Dict[str, Any]] = None,
        metadata_cache_size_bytes: Optional[int] = None,
        index_cache_size_bytes: Optional[int] = None,
        read_params: Optional[Dict[str, Any]] = None,
        session: Optional[Session] = None,
        namespace_client: Optional[Any] = None,
        table_id: Optional[List[str]] = None,
        namespace_client_managed_versioning: bool = False,
        base_store_params: Optional[Dict[str, Dict[str, str]]] = None,
        *,
        _caller_option_keys: Optional[set[str]] = None,
    ):
        uri = os.fspath(uri) if isinstance(uri, Path) else uri
        self._storage_options = storage_options
        self._base_store_params = base_store_params
        # operator.index raises TypeError for a non-integer, as the bindings do.
        if block_size is not None:
            _check_positive("block_size", operator.index(block_size))
        for name, value in (
            ("index_cache_size", index_cache_size),
            ("metadata_cache_size", metadata_cache_size),
            ("metadata_cache_size_bytes", metadata_cache_size_bytes),
            ("index_cache_size_bytes", index_cache_size_bytes),
        ):
            if value is not None:
                _check_non_negative(name, operator.index(value))

        # Handle deprecation warning for index_cache_size
        if index_cache_size is not None:
            warnings.warn(
                "The 'index_cache_size' parameter is deprecated. "
                "Use 'index_cache_size_bytes' instead. "
                "The old parameter will be converted to bytes using 20 MiB per entry.",
                DeprecationWarning,
                stacklevel=2,
            )

        # Store namespace_client and table_id for credential refresh in file operations
        self._namespace_client = namespace_client
        self._table_id = table_id
        self._namespace_client_managed_versioning = namespace_client_managed_versioning

        # Storage options provider is automatically created in Rust when
        # namespace_client and table_id are provided
        self._ds = _Dataset(
            uri,
            version,
            block_size,
            index_cache_size,
            metadata_cache_size,
            commit_lock,
            storage_options,
            serialized_manifest,
            metadata_cache_size_bytes=metadata_cache_size_bytes,
            index_cache_size_bytes=index_cache_size_bytes,
            read_params=read_params,
            session=session,
            namespace_client=namespace_client,
            table_id=table_id,
            namespace_client_managed_versioning=namespace_client_managed_versioning,
            base_store_params=base_store_params,
            caller_option_keys=_caller_option_keys,
        )
        self._uri = self._ds.uri
        self._default_scan_options = _snapshot_scan_scope_defaults(default_scan_options)
        self._read_params = read_params

    @classmethod
    def __deserialize__(
        cls,
        uri: str,
        storage_options: Optional[Dict[str, str]],
        version: int,
        manifest: bytes,
        default_scan_options: Optional[Dict[str, Any]],
        read_params: Optional[Dict[str, Any]] = None,
        base_store_params: Optional[Dict[str, Dict[str, str]]] = None,
        namespace_client: Optional["LanceNamespace"] = None,
        table_id: Optional[List[str]] = None,
        namespace_client_managed_versioning: bool = False,
    ):
        return cls(
            uri,
            version,
            storage_options=storage_options,
            serialized_manifest=manifest,
            default_scan_options=default_scan_options,
            read_params=read_params,
            base_store_params=base_store_params,
            namespace_client=namespace_client,
            table_id=table_id,
            namespace_client_managed_versioning=namespace_client_managed_versioning,
        )

    @classmethod
    def from_pydantic_model(
        cls,
        model_class,
        data,
        uri: Optional[Union[str, Path]] = None,
        mode: str = "create",
        **kwargs,
    ) -> "LanceDataset":
        """Create a LanceDataset from a Pydantic model class and a list of instances.

        The table name is inferred from the model class name converted to snake_case.
        Unless you pass an Arrow schema, Lance infers the schema from the model's
        field annotations, so optional fields keep their type even when all values
        in a batch are None.

        Parameters
        ----------
        model_class : type
            A Pydantic BaseModel subclass.
        data : list
            A list of Pydantic model instances.
        uri : str or Path, optional
            The URI to write the dataset to. If not provided, the model class name
            converted to snake_case is used as the path.
        mode : str, optional
            The write mode. One of "create", "overwrite", or "append".
        **kwargs
            Additional arguments for write_dataset(). Pass ``schema=dataset.schema``
            to append a mixed tuple whose values fit the existing column.
        """
        if not _is_pydantic_base_model_class(model_class):
            raise TypeError(
                f"`model_class` must be a Pydantic BaseModel subclass, "
                f"got {model_class!r}"
            )
        _validate_pydantic_list(data, model_class)
        if not data:
            raise ValueError(
                "`data` must be a non-empty list of Pydantic model instances."
            )
        if uri is None:
            uri = re.sub(r"(?<!^)(?=[A-Z])", "_", model_class.__name__).lower()
        from .pydantic import _pydantic_table_with_schema, pydantic_to_schema

        schema = kwargs.pop("schema", None)
        if schema is None:
            dicts = [model_to_dict(item, use_field_names=True) for item in data]
            table = pa.Table.from_pylist(dicts, schema=pydantic_to_schema(model_class))
        else:
            table = _pydantic_table_with_schema(model_class, data, schema)
        return write_dataset(table, uri, mode=mode, **kwargs)

    def __reduce__(self):
        return type(self).__deserialize__, self.__getstate__()

    def __getstate__(self):
        state = (
            self.uri,
            self._storage_options,
            self._ds.version(),
            self._ds.serialized_manifest(),
            self._default_scan_options,
            self._read_params,
            self._base_store_params,
        )
        if self._namespace_client is None:
            return state
        # The namespace client supplies credential refresh and, when it manages
        # versioning, the commit handler. Dropping it would make a restored
        # dataset commit straight to storage and bypass the namespace.
        return state + (
            self._namespace_client,
            self._table_id,
            self._namespace_client_managed_versioning,
        )

    def __setstate__(self, state):
        # Handle backwards compatibility - state may not have read_params or
        # base_store_params.
        (
            self._uri,
            self._storage_options,
            version,
            manifest,
            default_scan_options,
            *rest,  # Capture optional read_params and base_store_params.
        ) = state
        read_params = rest[0] if rest else None
        base_store_params = rest[1] if len(rest) > 1 else None
        self._ds = _Dataset(
            self._uri,
            version,
            storage_options=self._storage_options,
            manifest=manifest,
            default_scan_options=default_scan_options,
            read_params=read_params,
            base_store_params=base_store_params,
        )
        self._default_scan_options = default_scan_options
        self._read_params = read_params
        self._base_store_params = base_store_params
        self._namespace_client = None
        self._table_id = None
        self._namespace_client_managed_versioning = False

    def __copy__(self):
        ds = LanceDataset.__new__(LanceDataset)
        ds._uri = self._uri
        ds._storage_options = self._storage_options
        ds._base_store_params = self._base_store_params
        ds._namespace_client = self._namespace_client
        ds._table_id = self._table_id
        ds._namespace_client_managed_versioning = (
            self._namespace_client_managed_versioning
        )
        ds._ds = copy.copy(self._ds)
        ds._default_scan_options = self._default_scan_options
        ds._read_params = self._read_params.copy() if self._read_params else None
        return ds

    def __len__(self):
        return self.count_rows()

    @property
    def uri(self) -> str:
        """
        The location of the data
        """
        return self._uri

    @property
    def tags(self) -> Tags:
        """Tag management for the dataset.

        Similar to Git, tags are a way to add metadata to a specific version of the
        dataset.

        .. warning::

            Tagged versions are exempted from the :py:meth:`cleanup_old_versions()`
            process.

            To remove a version that has been tagged, you must first
            :py:meth:`~Tags.delete` the associated tag.

        Examples
        --------
        >>> from tempfile import TemporaryDirectory
        >>> import lance
        >>> import pyarrow as pa
        >>> with TemporaryDirectory() as uri:
        ...     _ = lance.write_dataset(pa.table({"id": [1]}), uri)
        ...     ds = lance.dataset(uri)
        ...     ds.tags.create("prod", ds.version, metadata={"owner": "analytics"})
        ...     ds.tags.list()["prod"]["metadata"]["owner"]
        'analytics'
        """
        return Tags(self._ds)

    @property
    def branches(self) -> "Branches":
        """Branch management for the dataset.

        Examples
        --------
        >>> from tempfile import TemporaryDirectory
        >>> import lance
        >>> import pyarrow as pa
        >>> with TemporaryDirectory() as uri:
        ...     _ = lance.write_dataset(pa.table({"id": [1]}), uri)
        ...     ds = lance.dataset(uri)
        ...     branch = ds.create_branch("prod", metadata={"owner": "analytics"})
        ...     ds.branches.list()["prod"]["metadata"]["owner"]
        'analytics'
        """
        return Branches(self._ds)

    def create_branch(
        self,
        branch: str,
        reference: Optional[int | str | Tuple[Optional[str], Optional[int]]] = None,
        storage_options: Optional[Dict[str, str]] = None,
        *,
        metadata: Optional[Dict[str, str]] = None,
    ) -> "LanceDataset":
        """Create a new branch from a version or tag.

        Parameters
        ----------
        branch: str
            Name of the branch to create. ``"main"`` is reserved for the
            default branch and cannot be used as a new branch name. A literal
            ``"."`` path segment is rejected. New names are limited to a
            portable budget of 211 bytes measured after the name is storage
            path encoded twice; longer names that already exist remain
            available for lookup, checkout, metadata updates, and deletion.
        reference: Optional[int | str | Tuple[Optional[str], Optional[int]]
            Omitting the reference uses the checked-out snapshot and fails if
            that version has been removed or replaced.
            An integer specifies a version number in the current branch; a string
            specifies a tag name; a Tuple[Optional[str], Optional[int]] specifies
            a version number in a specified branch. (None, None) means the latest
            version_number on the default branch. ``("main", version)`` is an
            explicit alias for the default branch in this reference context.
            The reference cannot resolve to a detached version, which is not
            part of the dataset's history; restore it first.
        storage_options: Optional[Dict[str, str]]
            Storage options for the underlying object store. If not provided,
            the storage options from the current dataset will be used.
        metadata: dict[str, str], optional
            Metadata stored with the branch when its name is reserved.
        Returns
        -------
        LanceDataset
            A dataset instance pointing to the new branch.
        """
        if storage_options is None:
            storage_options = self._storage_options
        else:
            storage_options = dict(storage_options)
        new_ds = self._ds.create_branch(
            branch, reference, storage_options, metadata=metadata
        )
        ds = LanceDataset.__new__(LanceDataset)
        ds._ds = new_ds
        ds._uri = new_ds.uri
        ds._storage_options = storage_options
        ds._base_store_params = self._base_store_params
        ds._namespace_client = self._namespace_client
        ds._table_id = self._table_id
        ds._namespace_client_managed_versioning = (
            self._namespace_client_managed_versioning
        )
        ds._default_scan_options = self._default_scan_options
        ds._read_params = self._read_params
        return ds

    def checkout_latest(self):
        """Check out the latest version of the current branch."""
        self._ds.checkout_latest()

    def list_indices(self) -> List[IndexInformation]:
        """
        Returns index information for all indices in the dataset.

        This method is deprecated.  Use describe_indices() instead, which returns
        richer per-index information.

        Each returned :class:`IndexInformation` describes one index segment.
        """
        warnings.warn(
            "The 'list_indices' method is deprecated. It may be removed in a future "
            "version. Use describe_indices() instead.",
            DeprecationWarning,
        )

        return [
            {
                "name": desc.name,
                "type": desc.index_type,
                "uuid": segment.uuid,
                "fields": desc.field_names,
                "version": segment.dataset_version_at_last_update,
                "fragment_ids": segment.fragment_ids,
                "base_id": segment.base_id,
                "column_group_id": segment.column_group_id,
                "content_digest": segment.content_digest,
                "files": segment.files,
            }
            for desc in self.describe_indices()
            for segment in desc.segments
        ]

    def describe_indices(self) -> List[IndexDescription]:
        """Returns index information for all indices in the dataset."""
        return self._ds.describe_indices()

    def index_artifacts(self, version: Optional[int] = None) -> Dict[str, Any]:
        """Return a read-only inventory of the index artifacts of one version.

        The listing is advisory and cache-facing: it reports dataset identity,
        layout, bases, column groups, logical indices and their segments/files
        with ownership (``column_group_id``), placement (``base_id``), content
        digests and coverage. It is metadata-only: it never reads index file
        contents, writes objects, commits versions, pins objects, changes
        GC/tag/retention state or prewarms caches.

        The dict mirrors the Rust ``IndexArtifacts`` serde JSON
        (``schema_version = 1``). Fields a cache consumer needs for content-
        addressed keys (dataset ``table_uuid`` or its normalized-URI fallback,
        logical index name, segment UUID, relative file path, size, digest) are
        available under ``logical_indices``/``segments``/``files``; the
        ``warnings`` list reports advisory conditions such as
        ``digest_unavailable``, ``q4_intermediate`` and
        ``hidden_lineage_residual``. Listings never emit ``object_missing``
        (listings do not probe storage); a consumer that needs it can ``head``
        the listed objects.

        A segment reported with ``digest_unavailable`` (legacy or imported
        files without a digest) cannot form a content-addressed key; a consumer
        can only fall back to storage metadata (ETag/version) for it. Lance does
        not persist or emit ETags in the listing, and the JSON has no separate
        ``cache_keys`` field: derive keys from the listed fields.

        Parameters
        ----------
        version : int, optional
            Committed version to inspect. ``None`` reads the current snapshot;
            otherwise the committed version is read without checking out the
            dataset. The version is not pinned against GC: a listing never
            prevents cleanup, so a concurrently cleaned version may become
            unreadable and fail with a version-not-found error.

        Returns
        -------
        dict
            The serialized ``IndexArtifacts`` document, with
            ``schema_version``, ``dataset``, ``groups``, ``ungrouped_field_ids``,
            ``logical_indices``, ``system_indices`` and ``warnings``.

        Note
        ----
        Legacy (L0) tables are listed too (``layout = "L0"``,
        ``ungrouped_field_ids = null``, ``legacy_L0`` warning); their segments
        may be digest-less. The retired prototype layout and old port layouts
        are rejected. On the column-group layout, a duplicate committed segment
        UUID is reported as corrupt metadata rather than silently deduplicated.
        """
        return self._ds.index_artifacts(version)

    def index_artifact_diff(self, from_version: int, to_version: int) -> Dict[str, Any]:
        """Diff index artifacts between two committed versions.

        The diff aligns committed segments by UUID and classifies each changed
        entry into ``change_kind`` values (``relocation``, ``coverage_only``,
        ``metadata_only``, ``owner_changed``, ``unknown``), each carrying a
        ``suggested_action`` (``prewarm``, ``no_prewarm``, ``keep`` or
        ``invalidate``); a rebuilt segment appears as a removal plus an
        addition (and a ``rebuilt`` hint). It also reports ``added``,
        ``removed``, ``unchanged``, ``group_changes`` and ``warnings``.

        Suggested cache consumption (advisory; Lance does not execute storage
        warmup or invalidation): warm ``added`` segments and changed entries
        with ``change_kind`` ``relocation``, ``owner_changed`` or ``unknown``
        (i.e. ``suggested_action == "prewarm"``); update the mapping only for
        ``coverage_only``/``metadata_only`` (``no_prewarm``); keep ``unchanged``
        entries; treat ``removed`` as an invalidation hint. A consumer can drive
        external warmup from these hints and use the existing
        :meth:`prewarm_index` for process-local index caches.

        This is a read-only advisory call: it never writes, commits, pins
        objects, triggers storage warmup/invalidation or touches a cache. Lance
        does not execute storage warmup; consumers drive external warmup, for
        example using the existing :meth:`prewarm_index` for process-local
        index caches.

        Parameters
        ----------
        from_version, to_version : int
            Committed versions to compare. The baseline may be later than the
            target (a rollback produces the reversed diff). ``from_version ==
            to_version`` yields an empty diff. A baseline that is missing or no
            longer reachable degrades to a full listing with a warning.

        Returns
        -------
        dict
            The serialized ``IndexArtifactDiff`` document
            (``schema_version = 1``): ``from_version``, ``to_version``,
            ``from_available``, ``added``, ``changed``, ``removed``,
            ``unchanged``, ``rebuilt``, ``group_changes`` and ``warnings``.
        """
        return self._ds.index_artifact_diff(from_version, to_version)

    def remap_row_addrs(
        self, addrs: Union[List[int], pa.Array, pa.ChunkedArray]
    ) -> Optional[pa.Array]:
        """Remap row addresses across compactions still recorded in the
        fragment-reuse index. Rows a compaction dropped become null. The index
        retains only recent rounds (older ones are pruned as index remap catches
        up), so remap promptly: an address whose round was pruned is returned
        unchanged, not remapped. Returns ``None`` when there is no fragment-reuse
        index.

        Pass a list of integers or an Arrow integer array, including a chunked
        column. Addresses must fit in uint64. Arrow nulls remain null.
        """
        if isinstance(addrs, list):
            # Arrow can silently truncate floats when given an explicit integer type.
            if any(
                isinstance(addr, bool) or not isinstance(addr, Integral)
                for addr in addrs
            ):
                raise TypeError("Row addresses must be integers")
            try:
                addrs = pa.array(addrs, type=pa.uint64())
            except OverflowError as exc:
                raise ValueError("Row addresses must fit in uint64") from exc
        elif isinstance(addrs, (pa.Array, pa.ChunkedArray)) and pa.types.is_integer(
            addrs.type
        ):
            if isinstance(addrs, pa.ChunkedArray):
                addrs = addrs.combine_chunks()
            addrs = addrs.cast(pa.uint64())
        else:
            raise TypeError("Expected a list of integers or an Arrow integer array")
        return self._ds.remap_row_addrs(addrs)

    def index_scan_statistics(
        self,
        index_name: str,
        *,
        include_segment_stats: bool = False,
        resolve_data_file_sizes: bool = False,
        include_scalar_stats: bool = False,
        include_fts_stats: bool = False,
        include_hnsw_stats: bool = False,
        include_partition_bytes: bool = False,
        include_coverage_gaps: bool = False,
    ) -> IndexScanStatistics:
        """Inspect a named data index at this dataset version.

        The default reads only the pinned manifest. Unknown measurements are
        returned as ``None``. An empty ``covered_fragment_ids`` bitmap means
        the segment covers zero fragments. Set ``include_segment_stats=True``
        to resolve fragment-reuse coverage, verify legacy JSON, v0 ZoneMap and
        BloomFilter coverage on stable-row-ID tables, and legacy vector address
        coverage, and inspect IVF models. This may read index
        files, including partitions when verifying legacy vector coverage.
        For overlapping legacy vector segments that store stable row IDs,
        coverage remains unknown even in detailed mode. Detailed statistics
        return one entry count per partition of each eligible vector segment.
        Set ``include_partition_bytes=True`` with ``include_segment_stats=True``
        to report encoded payload bytes in the same partition order. The
        measurement excludes file-wide metadata and is ``None`` when the
        layout cannot attribute all payload bytes to individual partitions.
        Each data byte total counts a whole file once by storage base and path.
        A file shared by covered and uncovered fragments contributes once to
        each coverage total. Set ``resolve_data_file_sizes=True`` to issue HEAD
        requests for sizes missing from the manifest.

        Set ``include_scalar_stats=True`` to read scalar lookup files, summaries,
        footers, and projected key dictionaries. Set ``include_fts_stats=True``
        to read document footers, token dictionaries, and posting lengths for
        FTS corpus statistics. These flags preserve the default coverage
        inspection. Stored entries may refer to stale or deleted rows.

        Set ``include_hnsw_stats=True`` to read stored graph summaries from
        supported IVF-HNSW root files. This does not open graph partitions
        or enable coverage verification.
        Set ``include_coverage_gaps=True`` to count eligible live rows missing
        from supported single-vector IVF indices in covered fragments. This
        scans the covered vector column and stored index row IDs, and can
        read deletion and row-ID mapping metadata. The result is available as
        ``coverage.missing_live_rows`` when membership can be verified.
        Rows requiring overlay replay are reported separately.
        JSON details report ``target_index_type`` and include
        ``target_index_version`` when the wrapper recorded a version.

        Raises
        ------
        KeyError
            If the name is absent from the snapshot.
        ValueError
            If partition bytes are requested without segment statistics.

        Examples
        --------
        >>> stats = dataset.index_scan_statistics("embedding_idx")  # doctest: +SKIP
        >>> stats.dataset_version == dataset.version  # doctest: +SKIP
        True
        """
        return self._ds.index_scan_statistics(
            index_name,
            include_segment_stats=include_segment_stats,
            resolve_data_file_sizes=resolve_data_file_sizes,
            include_scalar_stats=include_scalar_stats,
            include_fts_stats=include_fts_stats,
            include_hnsw_stats=include_hnsw_stats,
            include_partition_bytes=include_partition_bytes,
            include_coverage_gaps=include_coverage_gaps,
        )

    def index_scan_statistics_many(
        self,
        index_names: Sequence[str],
        *,
        include_segment_stats: bool = False,
        resolve_data_file_sizes: bool = False,
        include_scalar_stats: bool = False,
        include_fts_stats: bool = False,
        include_hnsw_stats: bool = False,
        include_partition_bytes: bool = False,
        include_coverage_gaps: bool = False,
    ) -> list[IndexScanStatistics]:
        """Inspect named indices at this version in input order.

        Repeated names share work. An empty sequence requires no reads.
        The first absent name raises ``KeyError``. The options have the same
        read costs as :meth:`index_scan_statistics`.
        """
        return self._ds.index_scan_statistics_many(
            index_names,
            include_segment_stats=include_segment_stats,
            resolve_data_file_sizes=resolve_data_file_sizes,
            include_scalar_stats=include_scalar_stats,
            include_fts_stats=include_fts_stats,
            include_hnsw_stats=include_hnsw_stats,
            include_partition_bytes=include_partition_bytes,
            include_coverage_gaps=include_coverage_gaps,
        )

    def index_term_statistics(
        self, index_name: str, terms: Sequence[str]
    ) -> list[IndexTermStatistics]:
        """Look up exact dictionary tokens for a named full-text index.

        Pass terms already normalized for the target index. Results preserve
        input order and repeats. Frequencies count stored documents, including
        individual list elements, and can include stale entries. Missing tokens
        have frequency zero when all contributing segments can be inspected.
        Unsupported contributors yield ``None`` for unknown frequencies.

        This reads index metadata, dictionaries, and matching posting lengths.
        Encoded posting bytes are currently unknown. An absent index raises
        ``KeyError``. An index of another family raises ``ValueError``.
        """
        return self._ds.index_term_statistics(index_name, terms)

    def index_top_terms(self, index_name: str, limit: int) -> list[IndexTermStatistics]:
        """Find the most common normalized terms in a native full-text index.

        Terms are sorted by descending stored document frequency, then
        alphabetically by UTF-8 bytes. Repetition within one document counts
        once. List-element indices count elements, not rows; stored entries can
        include documents pending maintenance. This is not a live row count.
        Reads index dictionaries and posting lengths, not source text. Grouping
        a large vocabulary may spill to local disk.

        Examples
        --------
        >>> stats = dataset.index_top_terms("text_idx", 10)  # doctest: +SKIP
        >>> [(s.term, s.document_frequency) for s in stats]  # doctest: +SKIP
        """
        return self._ds.index_top_terms(index_name, limit)

    def index_label_statistics(
        self, index_name: str, labels: Sequence[Any]
    ) -> list[IndexLabelStatistics]:
        """Measure postings for typed, non-null keys in a native LabelList index.

        Cold lookups can read the entire label dictionary and matching postings.
        Warm lookups can reuse the dictionary. Repeated keys share I/O and
        results preserve input order. Counts include stale and deleted entries.
        Serialized bitmap lengths exclude file metadata and shared page overhead.
        An absent index raises ``KeyError``. An invalid key or family raises
        ``ValueError``.

        Examples
        --------
        >>> dataset.index_label_statistics("tags_idx", ["red"])  # doctest: +SKIP
        """
        return self._ds.index_label_statistics(index_name, labels)

    def index_ngram_statistics(
        self, index_name: str, ngrams: Sequence[str]
    ) -> list[IndexNGramStatistics]:
        """Measure postings for exact trigram keys in a native NGram index.

        Use three ASCII lowercase letters or digits per key. A cold lookup can
        read the token dictionary and matching postings. Warm lookups can reuse
        the dictionary. Counts and byte lengths describe original stored
        postings. Repeated keys share I/O and results preserve input order.
        An absent index raises ``KeyError``. An invalid key or family raises
        ``ValueError``.

        Examples
        --------
        >>> dataset.index_ngram_statistics("text_idx", ["abc"])  # doctest: +SKIP
        """
        return self._ds.index_ngram_statistics(index_name, ngrams)

    def index_statistics(self, index_name: str) -> Dict[str, Any]:
        warnings.warn(
            "LanceDataset.index_statistics() is deprecated, "
            + "use LanceDataset.stats.index_stats() instead",
            DeprecationWarning,
        )
        return json.loads(self._ds.index_statistics(index_name))

    @property
    def has_index(self):
        return len(self.describe_indices()) > 0

    def _apply_default_scan_options(
        self,
        builder: ScannerBuilder,
        *,
        override_nearest: bool = False,
        row_addr_allowlist: Optional[bytes] = None,
        row_addr_blocklist: Optional[bytes] = None,
    ):
        default_options = self._default_scan_options
        if default_options:
            # The two scanner arguments share a single builder setter.
            if (
                "row_addr_allowlist" in default_options
                or "row_addr_blocklist" in default_options
            ):
                default_options = default_options.copy()
                allowlist = default_options.pop("row_addr_allowlist", None)
                blocklist = default_options.pop("row_addr_blocklist", None)
                if row_addr_allowlist is None:
                    row_addr_allowlist = allowlist
                if row_addr_blocklist is None:
                    row_addr_blocklist = blocklist
            # Vector and MinHash queries use separate builder fields, so an
            # explicit nearest drops every default key that sets either one.
            if override_nearest:
                default_options = {
                    key: value
                    for key, value in default_options.items()
                    if key not in ("nearest", "minhash_search")
                }
            builder.apply_defaults(default_options)
        if row_addr_allowlist is not None or row_addr_blocklist is not None:
            builder.row_addr_prefilter(row_addr_allowlist, row_addr_blocklist)
        return builder

    def scanner(
        self,
        columns: Optional[Union[List[str], Dict[str, str]]] = None,
        filter: Optional[
            Union[str, Expression, FullTextQuery, VectorSearchQuery, Dict[str, Any]]
        ] = None,
        limit: Optional[int] = None,
        offset: Optional[int] = None,
        nearest: Optional[Union[Dict[str, Any], MinHashQuery]] = None,
        batch_size: Optional[int] = None,
        batch_size_bytes: Optional[int] = None,
        batch_readahead: Optional[int] = None,
        fragment_readahead: Optional[int] = None,
        scan_in_order: Optional[bool] = None,
        fragments: Optional[Iterable[LanceFragment]] = None,
        index_segments: Optional[Iterable[Union[str, UUID]]] = None,
        full_text_query: Optional[Union[str, Dict[str, Any], FullTextQuery]] = None,
        *,
        prefilter: Optional[bool] = None,
        with_row_id: Optional[bool] = None,
        with_row_address: Optional[bool] = None,
        use_stats: Optional[bool] = None,
        fast_search: Optional[bool] = None,
        io_buffer_size: Optional[int] = None,
        late_materialization: Optional[bool | List[str]] = None,
        blob_handling: Optional[
            Literal["all_binary", "blobs_descriptions", "all_descriptions"]
        ] = None,
        use_scalar_index: Optional[bool] = None,
        scalar_index_policy: Optional[str] = None,
        ignored_scalar_indices: Optional[Iterable[str]] = None,
        ordered_index: Optional[str] = None,
        include_deleted_rows: Optional[bool] = None,
        scan_stats_callback: Optional[Callable[[ScanStatistics], None]] = None,
        strict_batch_size: Optional[bool] = None,
        order_by: Optional[List[Union[ColumnOrdering, str]]] = None,
        disable_scoring_autoprojection: Optional[bool] = None,
        ordered_results: Optional[bool] = None,
        row_addr_allowlist: Optional[bytes] = None,
        row_addr_blocklist: Optional[bytes] = None,
        fragment_slices: Optional[Iterable[FragmentSlice]] = None,
        substrait_aggregate: Optional[bytes] = None,
    ) -> LanceScanner:
        """Return a Scanner that can support various pushdowns.

        Parameters
        ----------
        columns: list of str, or dict of str to str default None
            List of column names to be fetched.
            Or a dictionary of column names to SQL expressions.
            All columns are fetched if None or unspecified.
        filter: pa.compute.Expression, str, VectorSearchQuery, FullTextQuery or dict
            Lance supports 2 kinds of filters: expression filter and search filter.

            - Expression filter is pa.compute.Expression or str that is a valid SQL
             where clause. See `Lance filter pushdown
             <https://lance.org/guide/read_and_write/#filter-push-down>`_
             for valid SQL expressions. Expression filter is applied to filtered scan,
             full text search and vector search.
             PyArrow ``is_in``/``isin`` expressions with nulls in the value set
             raise ``ValueError`` because serialization loses ``skip_nulls``.
             Use a null-free value set combined with an explicit ``is_null()``
             expression to match null rows.
             As in PyArrow, ``isin`` is false for a null row, so ``~isin`` keeps
             null rows. The SQL filter ``NOT IN`` drops them.

            - VectorSearchQuery is a vector search that can only be applied to full
             text search. Example:
           .. code-block:: python

             filter=VectorSearchQuery(
                        "vector",
                        np.array([12, 17, 300, 10], dtype=np.float32),
                        5,
                        20,
                        True,
                    )

            - FullTextQuery is a full text search that can only be applied to vector
             search. Example:
           .. code-block:: python

             filter=PhraseQuery("hello world", "col")

            - Dictionary is a combined filter containing both expression filter with
             key `expr_filter` and search filter with key `search_filter`. An FTS
             search filter can also specify its logical index with `index_name`.
             Example:
           .. code-block:: python

                scanner = ds.scanner(
                    nearest={
                        "column": "vector",
                        "q": np.array([12, 17, 300, 10], dtype=np.float32),
                        "k": 5,
                        "minimum_nprobes": 20,
                        "use_index": True,
                    },
                    filter={
                        "expr_filter": "category='geography'",
                        "search_filter": PhraseQuery("hello world", "col"),
                    },
                )
        limit: int, default None
            Fetch up to this many rows. All rows if None or unspecified.
        offset: int, default None
            Fetch starting with this row. 0 if None or unspecified.
        nearest: dict or MinHashQuery, default None
            Get the rows corresponding to the K most similar vectors, or, when a
            :class:`~lance.query.MinHashQuery` is given, the ``limit`` rows most
            similar to its text under the column's MinHash LSH index (adds a
            ``_distance`` column equal to ``1 - estimated Jaccard similarity``;
            unindexed rows are scored on the fly unless ``fast_search`` is set).
            Vector search example:

            .. code-block:: python

                {
                    "column": <embedding col name>,
                    "q": <query vector as pa.Float32Array>,
                    "k": 10,
                    "minimum_nprobes": 1,
                    "maximum_nprobes": 50,
                    "refine_factor": 1,
                    "distance_range": (0.0, 1.0),
                }

            ``q`` may also be a 2-D array-like value, a list of vectors, or an Arrow
            list, large-list, or fixed-size-list array. Arrow arrays of one-dimensional
            fixed-shape tensors are also accepted. Arrow inputs may be chunked.
            For fixed-size vector columns, Lance runs a batch nearest-neighbor
            query, returns up to ``k`` rows for each query vector, and adds
            an Int32 non-null ``query_index`` as the first output column to identify
            the source query for each result row.
            Flattened 1-D arrays whose length is a multiple of the vector dimension are
            rejected. Datasets that already contain a ``query_index`` column cannot be
            used for batch nearest-neighbor search. When ``use_index`` is true and a
            vector index is available, each query vector is searched through the index
            path; otherwise the flat batch path is used.
            For multivector columns, a list-shaped query is one late-interaction
            query. The ``"warp_imputation_rank"`` option tunes WARP search.
            See :meth:`ScannerBuilder.nearest`.

        batch_size: int, default None
            The maximum number of rows per batch.  In some cases batches can be
            smaller than this size. If a byte limit is also configured, both
            limits apply and the one reached first determines the batch size.
        batch_size_bytes: int, default None
            If set, the scanner will produce batches whose total size in bytes
            is approximately this value. If ``batch_size`` is also set, both
            limits apply and the one reached first determines the batch size.
            This cannot be combined with ``strict_batch_size=True`` because
            strict row batching can merge batches beyond the byte limit.
            This can also be configured at the dataset level via
            ``FileReaderOptions``.  A scanner-level setting takes precedence
            over the dataset-level default.
        io_buffer_size: int, default None
            The maximum number of bytes to buffer from storage before applying
            backpressure. See ``ScannerBuilder.io_buffer_size`` for more information.
        batch_readahead: int, optional
            The number of batches to decode concurrently.
        fragment_readahead: int, optional
            The number of fragments whose reads may be scheduled concurrently.
            This applies even when ``scan_in_order`` is true. Set this to ``1``
            to avoid overlapping I/O from multiple fragments.
        scan_in_order: bool, default True
            Whether to return fragments and batches in order. This does not make
            storage reads sequential; use ``fragment_readahead=1`` for that. If
            false, throughput may be higher, but batches will be returned out of
            order and memory use might increase.
        fragments: iterable of LanceFragment, default None
            Restrict the search scope to these fragments; an empty iterable returns
            no rows. Vector search enforces this scope before candidate selection,
            even with ``prefilter=False``. Index segments cannot return rows outside
            it. Ordinary scans preserve the given order when ``scan_in_order=True``;
            vector search ranks results by distance.
        fragment_slices: iterable of FragmentSlice, default None
            Restrict the scan to physical row ranges of this dataset version; an
            empty iterable returns no rows. Overlapping slices select a row once.
            A deleted row keeps its offset and is omitted unless
            ``include_deleted_rows=True``. A zero-length slice
            selects nothing, but its offset must be in bounds. ``fragments`` is
            intersected with the slices, and rows follow scan order, not slice
            order. Not supported with ``nearest`` (including MinHash),
            ``full_text_query`` or legacy storage.
        index_segments: iterable of str or uuid.UUID, default None
            Restrict vector index search to these segment UUIDs. When omitted, Lance
            selects a suitable logical index and its relevant segments automatically.
            With explicit ``fragments`` and ``fast_search=False``, fragments not
            covered by the selected segments are searched with flat KNN, including
            fragments covered only by an unselected segment. Without ``fragments``,
            indexed search searches only the selected segments and does not add
            appended unindexed fragments.

            The list must be nonempty. With index use enabled, UUIDs must identify
            existing segments of one logical index on the query's vector column.
            Query metric compatibility is checked when selected segments overlap
            the fragment scope. With no overlap, ordinary search uses flat KNN with
            the query metric, or the selected index's metric when unset, while fast
            search returns no rows.
            Only supported for vector search.
            With ``nearest["use_index"]=False``, a flat scan uses the fragment scope
            rather than segment selection.
        prefilter: bool, default False
            If True, select vector top-k from rows matching the SQL filter. This can
            be more expensive and does not guarantee exact results from an
            approximate index.

            If False, apply the SQL filter after the combined ANN and flat top-k.
            Rejected rows are not replaced, so fewer than ``k`` rows (or none) may
            be returned. This also applies to searches without a vector index.
            The fragment scope, deletions, and external row masks restrict candidates
            regardless of this setting.
        use_scalar_index: bool, default True
            Lance will automatically use scalar indices to optimize a query.  In some
            corner cases this can make query performance worse and this parameter can
            be used to disable scalar indices in these cases.
        scalar_index_policy: str, default "auto"
            Set to ``"require_full"`` to raise ``ValueError`` at planning time if
            scalar indices cannot answer the entire filter on every selected
            fragment. For example, ``ds.scanner(filter="id = 42",
            scalar_index_policy="require_full").to_table()`` fails after an
            unindexed append. See ``ScannerBuilder.scalar_index_policy`` for
            supported scans.
        ignored_scalar_indices: iterable of str, default None
            Logical scalar index names to ignore during expression-filter planning
            and ordered reads.
            Other scalar indices remain eligible, and the original filter is still
            evaluated. Inverted indices used by ``contains_tokens`` filters are
            included; vector index segments and explicit full-text search queries
            are unaffected. If no index query remains, ``fast_search`` falls back
            to scanning all selected fragments and may return more matching rows.
            See ``ScannerBuilder.ignored_scalar_indices`` for more information.
        ordered_index: str, default None
            Whether a scan with ``order_by`` and a limit may read a B-tree index in
            key order instead of sorting.  ``"auto"``, the default, reads the index
            when it can serve the ordering, and ``"off"`` always sorts.
            ``"required"`` reads the index as ``"auto"`` does, and raises
            ``ValueError`` with the reason instead of sorting when it cannot.  An index
            named in ``ignored_scalar_indices`` never serves the read.  See
            ``ScannerBuilder.ordered_index`` for more information.
        late_materialization: bool or List[str], default None
            Allows custom control over late materialization.  Late materialization
            fetches non-query columns using a take operation after the filter.  This
            is useful when there are few results or columns are very large.

            Early materialization can be better when there are many results or the
            columns are very narrow.

            If True, then all columns are late materialized.
            If False, then all columns are early materialized.
            If a list of strings, then only the columns in the list are
            late materialized.

            The default uses a heuristic that assumes filters will select about 0.1%
            of the rows.  If your filter is more selective (e.g. find by id) you may
            want to set this to True.  If your filter is not very selective (e.g.
            matches 20% of the rows) you may want to set this to False.
        blob_handling: str, default None
            Controls how blob columns are returned.

            - "all_binary": read blob columns as binary / large_binary values
            - "blobs_descriptions": read blob columns as descriptions (default)
            - "all_descriptions": read all binary columns as descriptions
        full_text_query: str, FullTextQuery or dict, optional
            query string to search for, the results will be ranked by BM25.
            e.g. "hello world", would match documents containing "hello" or "world".
            or a dictionary with the following keys:

            - columns: list[str]
                The columns to search,
                currently only supports a single column in the columns list.
            - query: str or FullTextQuery
                The query string or typed query to search for.
            - index_name: str, optional
                Select a logical FTS index. Missing or incompatible names raise
                an error. If columns are omitted, use the named index's field.
                Unindexed rows retain that index's analyzer during fallback.
                Without a name, the first compatible index in snapshot metadata
                order is selected, including indices with empty coverage.
            - minimum_should_match: int, optional
                Require this many immediate SHOULD clauses of a root BooleanQuery
                before ranking. Supports ordinary row-level lexical scans,
                including scalar prefilters and unindexed rows. Nested queries
                count as one clause; MUST and MUST_NOT are unchanged.
                Does not support combined search queries, cursor pagination or
                total-hit metadata.
        fast_search:  bool, default False
            If True, then vector search, full text search, and scalar-indexed
            filters will only search indexed fragments, which yields faster
            search time but may skip recently appended unindexed data. Vector search
            skips flat fallback outside the selected segments' coverage and stale
            overlay rows needing replay. The fragment scope and SQL filter placement
            still apply. With no usable vector index coverage, the result is empty.
        scan_stats_callback: Callable[[ScanStatistics], None], default None
            A callback function that will be called with the scan statistics after the
            scan is complete.  Errors raised by the callback will be logged but not
            re-raised.
        strict_batch_size: bool, default False
            If True, all batches except the last batch will have exactly
            ``batch_size`` rows. This cannot be combined with a byte limit,
            including one configured through ``FileReaderOptions``.
        include_deleted_rows: bool, default False
            If True, then rows that have been deleted, but are still present in the
            fragment, will be returned.  These rows will have the _rowid column set
            to null.  All other columns will reflect the value stored on disk and may
            not be null.  A cast that rewrites part of a list of structs stores no
            items for rows that were already deleted, so those rows have an empty
            list in that column.  If a child was added, cast or updated after the rows
            were deleted, they can also have an empty list or a null struct.

            Note: if this is a search operation, or a take operation (including scalar
            indexed scans) then deleted rows cannot be returned.
        order_by: list of ColumnOrdering or str, default None
            If not specified, the rows will be returned as the file order
            if scan_in_order is true. Otherwise it will fellow as a random order.
            If specified, the return rows will follow the orderings. If a string is
            specified, it will assume ascending and nulls last ordering.
        ordered_results: bool, default True
            Vector and full-text searches normally return rows in score order.
            Set False when you need the selected hits and scores in any order.
            Ties at the cutoff follow the search's usual tie handling.
            Explicit order_by and pages with a positive offset retain their order.
        disable_scoring_autoprojection: bool, default False
            Currently, when a search (vector or full text) is performed, the scoring
            column (_distance, _score) is added to the end of the output even when a
            projection is specified.  In the future, this will change.  The columns will
            only be present if there is no projection or if they are explicitly
            specified in the projection.

            This parameter allows you to opt-in to the new behavior early, to avoid
            being subject to breaking changes in the future.
        row_addr_allowlist: bytes, default None
            Restrict the scan to logical ``_rowid`` values encoded with
            :func:`lance.serialize_row_addrs` (``RowAddrTreeMap`` format). Applied
            before KNN / BM25 ranking, so top-k is computed over the surviving rows
            rather than filtered afterwards.
        row_addr_blocklist: bytes, default None
            Exclude these logical row IDs, even if they also appear in
            ``row_addr_allowlist``. Both lists use the same encoding.
        substrait_aggregate: bytes, default None
            Serialized Substrait plan rooted at an aggregate. Omit its input
            or use a table read that preserves the dataset's field positions.
            Pass row filters through ``filter`` on the scanner.
            Call ``scanner.to_table()`` for a single scan or
            :meth:`LanceScanner.plan_aggregate_splits` for distributed execution.


        .. note::

            With both ``filter`` and ``nearest``, SQL filtering runs after vector
            top-k by default. Set ``prefilter=True`` to filter before top-k instead.
            Both strategies support explicit fragments and mixed ANN and flat search.


        For debugging ANN results, you can choose to not use the index
        even if present by specifying ``use_index=False``. For example,
        the following will always return exact KNN results:


        .. code-block:: python

            dataset.to_table(nearest={
                "column": "vector",
                "k": 10,
                "q": <query vector>,
                "use_index": False
            })

        Examples
        --------
        A segment covers F0/F1 and F2 is appended after indexing. Searching F1/F2
        combines indexed and unindexed rows; fast search keeps only indexed F1.

        >>> from tempfile import TemporaryDirectory
        >>> import lance
        >>> import numpy as np
        >>> import pyarrow as pa
        >>> table = pa.table({
        ...     "id": range(12),
        ...     "vector": pa.array(
        ...         [[float(i), 0, 0, 0] for i in range(12)],
        ...         type=pa.list_(pa.float32(), 4),
        ...     ),
        ... })
        >>> with TemporaryDirectory() as uri:
        ...     dataset = lance.write_dataset(
        ...         table.slice(0, 8), uri, max_rows_per_file=4,
        ...     )
        ...     dataset = dataset.create_index(
        ...         "vector", "IVF_FLAT", num_partitions=1,
        ...         ivf_centroids=np.zeros((1, 4), dtype=np.float32),
        ...     )
        ...     dataset = lance.write_dataset(table.slice(8), uri, mode="append")
        ...     segment_uuid = dataset.describe_indices()[0].segments[0].uuid
        ...     options = dict(
        ...         columns=["id"], fragments=dataset.get_fragments()[1:],
        ...         index_segments=[segment_uuid], prefilter=False,
        ...         nearest={
        ...             "column": "vector", "q": [0.0] * 4, "k": 6, "metric": "l2",
        ...         },
        ...     )
        ...     mixed = dataset.scanner(**options, fast_search=False).to_table()
        ...     fast = dataset.scanner(**options, fast_search=True).to_table()
        ...     mixed_ids, fast_ids = mixed["id"].to_pylist(), fast["id"].to_pylist()
        >>> mixed_ids
        [4, 5, 6, 7, 8, 9]
        >>> fast_ids
        [4, 5, 6, 7]

        """
        builder = ScannerBuilder(self)
        builder = self._apply_default_scan_options(
            builder,
            override_nearest=nearest is not None,
            row_addr_allowlist=row_addr_allowlist,
            row_addr_blocklist=row_addr_blocklist,
        )

        # Calls the setter if the user provided a non-None value
        # We need to avoid calling the setter with a None value so
        # we don't override any defaults from _default_scan_options
        def setopt(opt, val):
            if val is not None:
                opt(val)

        setopt(builder.filter, filter)
        setopt(builder.prefilter, prefilter)
        setopt(builder.limit, limit)
        setopt(builder.offset, offset)
        setopt(builder.batch_size, batch_size)
        setopt(builder.batch_size_bytes, batch_size_bytes)
        setopt(builder.io_buffer_size, io_buffer_size)
        setopt(builder.batch_readahead, batch_readahead)
        setopt(builder.fragment_readahead, fragment_readahead)
        setopt(builder.scan_in_order, scan_in_order)
        setopt(builder.with_fragments, fragments)
        setopt(builder.with_fragment_slices, fragment_slices)
        setopt(builder.substrait_aggregate, substrait_aggregate)
        setopt(builder.with_index_segments, index_segments)
        setopt(builder.late_materialization, late_materialization)
        setopt(builder.blob_handling, blob_handling)
        setopt(builder.with_row_id, with_row_id)
        setopt(builder.with_row_address, with_row_address)
        setopt(builder.use_stats, use_stats)
        setopt(builder.use_scalar_index, use_scalar_index)
        setopt(builder.scalar_index_policy, scalar_index_policy)
        setopt(builder.ignored_scalar_indices, ignored_scalar_indices)
        setopt(builder.ordered_index, ordered_index)
        setopt(builder.fast_search, fast_search)
        setopt(builder.include_deleted_rows, include_deleted_rows)
        setopt(builder.scan_stats_callback, scan_stats_callback)
        setopt(builder.strict_batch_size, strict_batch_size)
        setopt(builder.order_by, order_by)
        setopt(builder.ordered_results, ordered_results)
        setopt(builder.disable_scoring_autoprojection, disable_scoring_autoprojection)
        # columns=None has a special meaning. we can't treat it as "user didn't specify"
        if self._default_scan_options is None:
            # No defaults, use user-provided, if any
            builder = builder.columns(columns)
        else:
            default_columns = self._default_scan_options.get("columns", None)
            if default_columns is None:
                # No default_columns, use user-provided, if any
                builder = builder.columns(columns)
            else:
                if columns is not None:
                    # User supplied None, fallback to default (no way to override
                    # default to None)
                    builder = builder.columns(columns)
                else:
                    # User supplied non-None, use that
                    builder = builder.columns(default_columns)

        if full_text_query is not None:
            if isinstance(full_text_query, (str, FullTextQuery)):
                builder = builder.full_text_search(full_text_query)
            elif isinstance(full_text_query, dict):
                builder = builder.full_text_search(**full_text_query)
            else:
                raise TypeError(
                    "full_text_query must be a str, FullTextQuery, or dict; "
                    f"got {type(full_text_query).__name__}"
                )
        if nearest is not None:
            if isinstance(nearest, MinHashQuery):
                builder = builder.minhash_search(nearest)
            else:
                builder = builder.nearest(**nearest)
        return builder.to_scanner()

    @property
    def schema(self) -> pa.Schema:
        """
        The pyarrow Schema for this dataset
        """
        if self._default_scan_options is None:
            return self._ds.schema
        if "scalar_index_policy" in self._default_scan_options:
            # The view schema has no caller predicate to check for index coverage.
            return self.scanner(scalar_index_policy="auto").projected_schema
        return self.scanner().projected_schema

    @property
    def lance_schema(self) -> "LanceSchema":
        """
        The LanceSchema for this dataset
        """
        return self._ds.lance_schema

    @property
    def data_storage_version(self) -> str:
        """
        The default data file version for writes that omit ``data_storage_version``.
        Existing files may use other V2 versions; this is not a snapshot version
        summary.
        """
        return self._ds.data_storage_version

    @property
    def has_stable_row_ids(self) -> bool:
        """
        Whether this dataset has stable row IDs enabled.

        This is based on the dataset manifest feature flag and does not depend on
        whether the current version has any fragments.
        """
        return self._ds.has_stable_row_ids

    @property
    def snapshot_identity(self) -> str | None:
        """Immutable identity of this handle's snapshot, when available.

        Unlike the numeric :attr:`version`, this distinguishes snapshots after
        a dataset is dropped and recreated at the same location. Historical
        manifests without sufficient immutable identity information return
        ``None``. Reopening or checking out another version may change it.

        Examples
        --------
        A handle stays pinned to its snapshot when another write commits:

        >>> import lance
        >>> import pyarrow as pa
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     ds = lance.write_dataset(pa.table({"value": [1]}), tmp)
        ...     version, identity = ds.version, ds.snapshot_identity
        ...     latest = lance.write_dataset(
        ...         pa.table({"value": [2]}), tmp, mode="append"
        ...     )
        ...     assert ds.version == version
        ...     assert ds.snapshot_identity == identity
        ...     pinned = lance.dataset(tmp, version=version)
        ...     assert pinned.snapshot_identity == identity
        ...     assert latest.snapshot_identity != identity
        """
        return self._ds.snapshot_identity

    def fts_global_statistics(
        self, query: FullTextQuery, *, index_name: str | None = None
    ) -> bytes:
        """Export opaque global BM25 statistics for an indexed full-text query.

        Parameters
        ----------
        query : FullTextQuery
            An existing full-text query object, such as
            :class:`lance.query.MatchQuery`.
        index_name : str, optional
            Logical FTS index to use. An explicit name is recommended when
            passing statistics between processes. If omitted, native index
            resolution is used. Invalid explicit names raise an error.

        Returns
        -------
        bytes
            An owning copy of the native V1 statistics payload. Treat its
            contents as opaque rather than depending on its encoding.

        Notes
        -----
        Statistics cover all committed indexed segments of the resolved logical
        index; unindexed rows are excluded. This exports statistics only, not a
        complete distributed search operation. Successful export does not imply
        support for the query in a subsequent checked search API.

        Keep the original query, pinned dataset version, :attr:`snapshot_identity`
        and payload associated when transferring them. V1 checks do not
        independently authenticate the original query or immutable producer
        snapshot; a numeric dataset version is not an immutable identity.
        The returned bytes remain valid after this dataset handle is released.

        Examples
        --------
        Retain the original query and snapshot metadata with the opaque payload:

        >>> import lance
        >>> import pyarrow as pa
        >>> import tempfile
        >>> from lance.query import MatchQuery
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     ds = lance.write_dataset(
        ...         pa.table({"text": ["apple banana", "banana"]}), tmp
        ...     )
        ...     ds.create_scalar_index("text", "INVERTED", name="text_idx")
        ...     pinned = lance.dataset(tmp, version=ds.version)
        ...     query = MatchQuery("banana", "text")
        ...     exported = {
        ...         "query": query,
        ...         "version": pinned.version,
        ...         "snapshot_identity": pinned.snapshot_identity,
        ...         "payload": pinned.fts_global_statistics(
        ...             query, index_name="text_idx"
        ...         ),
        ...     }
        ...     assert isinstance(exported["payload"], bytes)
        """
        if not isinstance(query, FullTextQuery):
            raise TypeError("query must be a FullTextQuery")
        return self._ds.fts_global_statistics(query.inner, index_name=index_name)

    def evaluate_assigned_scalar_filter(
        self,
        filter: str,
        *,
        index_name: str,
        expected_snapshot_identity: str,
        scope_fragments: Bitmap | Sequence[int],
        assigned_segments: Sequence[str | UUID],
    ) -> ScalarIndexEvaluation:
        """Evaluate a predicate using explicitly assigned scalar index segments.

        Parameters
        ----------
        filter : str
            SQL predicate resolved against this pinned dataset. Only built-in
            immutable row-level expressions are accepted. Resolve query-local
            values such as ``now()`` to literals before distributing the query.
        index_name : str
            Explicit logical B-tree, Bitmap, LabelList, ZoneMap, or BloomFilter
            index. B-tree, Bitmap, and LabelList require a complete exact native
            index plan; LabelList requires format version 1 or newer and
            supports exact membership predicates (such as ``array_has``,
            ``array_has_any``, and ``array_has_all``), not whole-list equality.
            ZoneMap and BloomFilter return conservative ``AtMost`` candidate
            bounds (requiring residual evaluation) for pruning predicates and
            mixed conjuncts, and exact bounds for standalone ``IS NULL`` (plus
            ZoneMap ``IS NOT NULL``) when the index stores a null bitmap. Other
            families remain unsupported.
        expected_snapshot_identity : str
            Trusted immutable identity, required to match this handle. Numeric
            version alone is insufficient; historical handles without an identity
            are rejected.
        scope_fragments : lance.bitmap.Bitmap or sequence of int
            Requested output fragments, independently of segment ownership.
        assigned_segments : sequence of str or uuid.UUID
            Compatible committed segments of the named index. Duplicates and
            foreign segments are errors, including with an empty fragment scope.

        Returns
        -------
        lance.indices.ScalarIndexEvaluation
            Immutable, snapshot-pinned native bounds and evaluation coverage.
            Unknown membership is not an exact empty answer. Empty assignments
            with a nonempty scope require residual evaluation.

        Notes
        -----
        Exact evaluation requires complete contributors and coverage for the
        entire predicate and scope. Disjoint segment UUIDs do not imply disjoint
        output rows. The caller owns task assignment, retries, composition and
        residual execution. A non-indexable deterministic predicate or incomplete
        coverage returns native unknown bounds for the whole scope; no fallback
        scan is executed here. Metadata discovery may inspect unassigned segments.

        ``to_arrow()`` retains compact native TwoMask bounds. Its two rows are
        control records, not matching data rows. Use compatible native readers;
        request metadata is not producer authentication. ``iter_row_addresses``
        is available only for exact bounds with complete evaluation coverage.
        It yields physical ``_rowaddr`` even with stable row IDs enabled. Use
        :meth:`take_row_addrs` on the same immutable snapshot, not logical-ID
        take or the Scanner's logical row-ID mask parameters.

        For unresolved membership, preserve the original predicate and evaluate
        it with existing fragment-scoped reads, disabling scalar index reuse if
        it could open unassigned payloads. Evaluation coverage is not an external
        task completion ledger. SQL NOT must remain native and NULL-aware.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     ds = lance.write_dataset(
        ...         pa.table({"value": [1, 2, None, 3]}), tmp,
        ...         max_rows_per_file=2, enable_stable_row_ids=True,
        ...     )
        ...     ds.create_scalar_index("value", "BTREE", name="value_idx")
        ...     pinned = lance.dataset(tmp, version=ds.version)
        ...     identity = pinned.snapshot_identity
        ...     assert identity is not None
        ...     description = next(
        ...         d for d in pinned.describe_indices() if d.name == "value_idx"
        ...     )
        ...     scope = pinned.fragment_ids()
        ...     result = pinned.evaluate_assigned_scalar_filter(
        ...         "value >= 2", index_name="value_idx",
        ...         expected_snapshot_identity=identity, scope_fragments=scope,
        ...         assigned_segments=[s.uuid for s in description.segments],
        ...     )
        ...     assert not result.requires_residual
        ...     assert result.evaluated_fragments == result.scope_fragments == scope
        ...     assert result.to_arrow().num_rows == 2
        ...     rows = [pinned.take_row_addrs(
        ...         addresses, columns=["value"], missing_row_policy="error"
        ...     ) for addresses in result.iter_row_addresses(batch_size=1)]
        ...     assert pa.concat_tables(rows)["value"].to_pylist() == [2, 3]
        """
        return self._ds.evaluate_assigned_scalar_filter(
            filter,
            index_name=index_name,
            expected_snapshot_identity=expected_snapshot_identity,
            scope_fragments=scope_fragments,
            assigned_segments=assigned_segments,
        )

    def checked_indexed_bm25(
        self,
        query: FullTextQuery,
        *,
        index_name: str,
        statistics: bytes,
        expected_snapshot_identity: str,
        max_import_bytes: int = 64 * 1024 * 1024,
    ) -> CheckedIndexedBm25:
        """Import trusted global statistics for assigned indexed FTS retrieval.

        Parameters
        ----------
        query : FullTextQuery
            Original exact, unboosted row-level MatchQuery over a top-level
            UTF8 text field. Phrase, fuzzy, prefix and compound queries are
            unsupported; query settings are never silently rewritten.
        index_name : str
            Explicit logical inverted index used by the producer.
        statistics : bytes
            Opaque bytes from ``fts_global_statistics`` for the same query and
            pinned committed index corpus, excluding unindexed rows.
        expected_snapshot_identity : str
            Trusted immutable snapshot identity. Must match this handle;
            historical snapshots without an identity are rejected.
        max_import_bytes : int, default 67108864
            Positive native import budget. Encoded size is checked before
            copying bytes. This is not a bound on total heap or candidate size.

        Returns
        -------
        lance.query.CheckedIndexedBm25
            Immutable, process-local context retaining the pinned native Dataset
            and prepared scorer. Later checkout of this handle cannot retarget it.

        Notes
        -----
        V1 checks structure, supported profile and committed corpus metadata.
        It does not authenticate the producer query, analyzer, immutable producer
        snapshot or numerical truth of statistics. The expected identity binds
        the worker handle to trusted caller context; it does not authenticate
        the bytes. Retain the original query, URI, version, identity and payload
        together and distribute them through trusted transport. The protobuf
        encoding is not a stable public Python contract.

        Statistics export requires access to the whole named committed corpus.
        This API provides local retrieval, without scheduling or unindexed-tail
        completion. See the context's search method for ranking/limit semantics.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> import tempfile
        >>> from lance.query import MatchQuery
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     ds = lance.write_dataset(
        ...         pa.table({"text": ["apple banana", "banana"]}), tmp
        ...     )
        ...     ds.create_scalar_index("text", "INVERTED", name="text_idx")
        ...     pinned = lance.dataset(tmp, version=ds.version)
        ...     query = MatchQuery("banana", "text")
        ...     identity = pinned.snapshot_identity
        ...     assert identity is not None
        ...     payload = pinned.fts_global_statistics(query, index_name="text_idx")
        ...     context = pinned.checked_indexed_bm25(
        ...         query, index_name="text_idx", statistics=payload,
        ...         expected_snapshot_identity=identity,
        ...     )
        ...     batch = context.search_indexed_segments(context.segment_order)
        ...     rows = pinned.take_row_ids(
        ...         batch["row_id"], columns=["text"], missing_row_policy="error"
        ...     )
        ...     assert rows.num_rows == batch.num_rows == 2
        """
        if not isinstance(query, FullTextQuery):
            raise TypeError("query must be a FullTextQuery")
        return CheckedIndexedBm25._from_native(
            self._ds.checked_indexed_bm25(
                query.inner,
                index_name=index_name,
                statistics=statistics,
                expected_snapshot_identity=expected_snapshot_identity,
                max_import_bytes=max_import_bytes,
            )
        )

    def get_row_addresses(
        self, row_ids: Union[List[int], pa.Array, pa.ChunkedArray]
    ) -> pa.UInt64Array:
        """
        Resolve row IDs to their current row addresses, in input order.

        A row address is ``(fragment_id << 32) | offset``. With stable row IDs,
        null, unknown and deleted IDs come back as null. Without stable row IDs,
        row IDs are row addresses, so each non-null ID is returned unchanged.

        Parameters
        ----------
        row_ids : list of int, pyarrow.Array or pyarrow.ChunkedArray
            Row IDs from ``_rowid``. Integer arrays are cast to uint64, so
            negative values raise an error.

        Returns
        -------
        pyarrow.UInt64Array

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> table = pa.table({"x": [1, 2, 3]})
        >>> ds = lance.write_dataset(
        ...     table, "memory://get_row_addresses", enable_stable_row_ids=True
        ... )
        >>> _ = ds.delete("x = 2")
        >>> ds.get_row_addresses([0, 1, 2, 100]).to_pylist()
        [0, None, 2, None]
        """
        dataset = self._ds
        stable = dataset.has_stable_row_ids
        if isinstance(row_ids, pa.ChunkedArray):
            row_ids = row_ids.combine_chunks()
            if not stable and row_ids.type == pa.uint64():
                # Combining the chunks already copied the physical addresses.
                return row_ids
        if isinstance(row_ids, pa.Array):
            row_ids = row_ids.cast(pa.uint64())
        else:
            row_ids = pa.array(row_ids, type=pa.uint64())
        if stable:
            return pa.array(dataset.row_ids_to_row_addrs(row_ids))
        # Physical IDs are addresses. Keep the result independent of the input.
        return pa.concat_arrays([row_ids])

    @property
    def max_field_id(self) -> int:
        """
        The max_field_id in manifest
        """
        return self._ds.max_field_id

    def to_table(
        self,
        columns: Optional[Union[List[str], Dict[str, str]]] = None,
        filter: Optional[Union[str, Expression]] = None,
        limit: Optional[int] = None,
        offset: Optional[int] = None,
        nearest: Optional[Union[Dict[str, Any], MinHashQuery]] = None,
        batch_size: Optional[int] = None,
        batch_size_bytes: Optional[int] = None,
        batch_readahead: Optional[int] = None,
        fragment_readahead: Optional[int] = None,
        scan_in_order: Optional[bool] = None,
        *,
        prefilter: Optional[bool] = None,
        with_row_id: Optional[bool] = None,
        with_row_address: Optional[bool] = None,
        use_stats: Optional[bool] = None,
        fast_search: Optional[bool] = None,
        full_text_query: Optional[Union[str, Dict[str, Any], FullTextQuery]] = None,
        io_buffer_size: Optional[int] = None,
        late_materialization: Optional[bool | List[str]] = None,
        blob_handling: Optional[str] = None,
        use_scalar_index: Optional[bool] = None,
        scalar_index_policy: Optional[str] = None,
        ignored_scalar_indices: Optional[Iterable[str]] = None,
        ordered_index: Optional[str] = None,
        include_deleted_rows: Optional[bool] = None,
        order_by: Optional[List[ColumnOrdering]] = None,
        disable_scoring_autoprojection: Optional[bool] = None,
        ordered_results: Optional[bool] = None,
        row_addr_allowlist: Optional[bytes] = None,
        row_addr_blocklist: Optional[bytes] = None,
        fragment_slices: Optional[Iterable[FragmentSlice]] = None,
        substrait_aggregate: Optional[bytes] = None,
    ) -> pa.Table:
        """Read the data into memory as a :py:class:`pyarrow.Table`

        Parameters
        ----------
        columns: list of str, or dict of str to str default None
            List of column names to be fetched.
            Or a dictionary of column names to SQL expressions.
            All columns are fetched if None or unspecified.
        filter : pa.compute.Expression or str
            Expression or str that is a valid SQL where clause. See
            `Lance filter pushdown <https://lance.org/guide/read_and_write/#filter-push-down>`_
            for valid SQL expressions.
        limit: int, default None
            Fetch up to this many rows. All rows if None or unspecified.
        offset: int, default None
            Fetch starting with this row. 0 if None or unspecified.
        nearest: dict or MinHashQuery, default None
            Get the rows corresponding to the K most similar vectors, or, when a
            :class:`~lance.query.MinHashQuery` is given, the ``limit`` rows most
            similar to its text under the column's MinHash LSH index (adds a
            ``_distance`` column equal to ``1 - estimated Jaccard similarity``;
            unindexed rows are scored on the fly unless ``fast_search`` is set).
            Vector search example:

            .. code-block:: python

                {
                    "column": <embedding col name>,
                    "q": <query vector as pa.Float32Array>,
                    "k": 10,
                    "metric": "cosine",
                    "minimum_nprobes": 1,
                    "maximum_nprobes": 50,
                    "refine_factor": 1
                }

        batch_size: int, optional
            The number of rows to read at a time.
        io_buffer_size: int, default None
            The size of the IO buffer.  See ``ScannerBuilder.io_buffer_size``
            for more information.
        batch_readahead: int, optional
            The number of batches to read ahead.
        fragment_readahead: int, optional
            The number of fragments to read ahead.
        scan_in_order: bool, optional, default True
            Whether to read the fragments and batches in order. If false,
            throughput may be higher, but batches will be returned out of order
            and memory use might increase.
        prefilter: bool, optional, default False
            If True, select vector top-k from rows matching the SQL filter. If False,
            filter the top-k result without replacing rejected rows. See
            :meth:`scanner` for details; approximate indices remain approximate.
        late_materialization: bool or List[str], default None
            Allows custom control over late materialization.  See
            ``ScannerBuilder.late_materialization`` for more information.
        blob_handling: str, default None
            Controls how blob columns are returned. See ``LanceDataset.scanner`` for
            details.
        use_scalar_index: bool, default True
            Allows custom control over scalar index usage.  See
            ``ScannerBuilder.use_scalar_index`` for more information.
        scalar_index_policy: str, default "auto"
            See ``ScannerBuilder.scalar_index_policy`` for the coverage rules.
        ignored_scalar_indices: iterable of str, default None
            Scalar index names to ignore during expression-filter planning and
            ordered reads. See ``ScannerBuilder.ignored_scalar_indices`` for more
            information.
        ordered_index: str, default None
            ``"auto"``, ``"off"``, or ``"required"``.  See
            ``ScannerBuilder.ordered_index`` for more information.
        with_row_id: bool, optional, default False
            Return row ID.
        with_row_address: bool, optional, default False
            Return row address
        use_stats: bool, optional, default True
            Use stats pushdown during filters.
        fast_search: bool, optional, default False
            Only search indexed fragments for vector, full text, and scalar-indexed
            filter queries. This may skip recently appended unindexed data.
        full_text_query: str, FullTextQuery or dict, optional
            query string to search for, the results will be ranked by BM25.
            e.g. "hello world", would match documents contains "hello" or "world".
            or a dictionary with the following keys:

            - columns: list[str]
                The columns to search,
                currently only supports a single column in the columns list.
            - query: str or FullTextQuery
                The query string or typed query to search for.
            - index_name: str, optional
                Select a logical FTS index. Missing or incompatible names raise
                an error. If columns are omitted, use the named index's field.
                Unindexed rows retain that index's analyzer during fallback.
                Without a name, the first compatible index in snapshot metadata
                order is selected, including indices with empty coverage.
            - minimum_should_match: int, optional
                Require this many immediate SHOULD clauses of a root BooleanQuery
                before ranking. Supports ordinary row-level lexical scans,
                including scalar prefilters and unindexed rows. See :meth:`scanner`.
        include_deleted_rows: bool, optional, default False
            If True, then rows that have been deleted, but are still present in the
            fragment, will be returned.  These rows will have the _rowid column set
            to null.  All other columns will reflect the value stored on disk and may
            not be null.  A cast that rewrites part of a list of structs stores no
            items for rows that were already deleted, so those rows have an empty
            list in that column.  If a child was added, cast or updated after the rows
            were deleted, they can also have an empty list or a null struct.

            Note: if this is a search operation, or a take operation (including scalar
            indexed scans) then deleted rows cannot be returned.
        order_by: list of ColumnOrdering, default None
            If not specified, the rows will be returned as the file order
            if scan_in_order is true. Otherwise it will fellow as a random order.
            If specified, the return rows will follow the orderings. If a string is
            specified, it will assume ascending and nulls last ordering.
        ordered_results: bool, default True
            Vector and full-text searches normally return rows in score order.
            Set False when you need the selected hits and scores in any order.
            Ties at the cutoff follow the search's usual tie handling.
            Explicit order_by and pages with a positive offset retain their order.
        disable_scoring_autoprojection: bool, default False
            Currently, when a search (vector or full text) is performed, the scoring
            column (_distance, _score) is added to the end of the output even when a
            projection is specified.  In the future, this will change.  The columns will
            only be present if there is no projection or if they are explicitly
            specified in the projection.

            This parameter allows you to opt-in to the new behavior early, to avoid
            being subject to breaking changes in the future.
        row_addr_allowlist: bytes, default None
            Keep only the logical ``_rowid`` values encoded by
            :func:`lance.serialize_row_addrs`. An empty set selects no rows.
        row_addr_blocklist: bytes, default None
            Exclude these encoded row IDs, including IDs in the allowlist.
            An empty set excludes no rows.
        fragment_slices: iterable of FragmentSlice, default None
            Restrict the scan to physical row ranges. For split reads, pass
            the same row ID lists to every worker as to the planner.
        substrait_aggregate: bytes, default None
            Serialized Substrait aggregate to compute after applying the masks
            and filter. For distributed aggregation use :meth:`scanner` and
            :meth:`LanceScanner.plan_aggregate_splits`.

        Notes
        -----
        With both ``filter`` and ``nearest``, SQL filtering runs after vector top-k
        by default. Set ``prefilter=True`` to filter before top-k instead. Postfilter
        may return fewer than ``k`` rows. For fragment and segment selection, use
        :meth:`scanner` followed by :meth:`LanceScanner.to_table`.
        """
        return self.scanner(
            columns=columns,
            filter=filter,
            limit=limit,
            offset=offset,
            nearest=nearest,
            batch_size=batch_size,
            batch_size_bytes=batch_size_bytes,
            io_buffer_size=io_buffer_size,
            batch_readahead=batch_readahead,
            fragment_readahead=fragment_readahead,
            late_materialization=late_materialization,
            blob_handling=blob_handling,
            use_scalar_index=use_scalar_index,
            scalar_index_policy=scalar_index_policy,
            ignored_scalar_indices=ignored_scalar_indices,
            ordered_index=ordered_index,
            scan_in_order=scan_in_order,
            prefilter=prefilter,
            with_row_id=with_row_id,
            with_row_address=with_row_address,
            use_stats=use_stats,
            fast_search=fast_search,
            full_text_query=full_text_query,
            include_deleted_rows=include_deleted_rows,
            order_by=order_by,
            disable_scoring_autoprojection=disable_scoring_autoprojection,
            ordered_results=ordered_results,
            fragment_slices=fragment_slices,
            **_explicit_scan_options(
                row_addr_allowlist=row_addr_allowlist,
                row_addr_blocklist=row_addr_blocklist,
                substrait_aggregate=substrait_aggregate,
            ),
        ).to_table()

    def to_pandas(
        self,
        columns: Optional[Union[List[str], Dict[str, str]]] = None,
        filter: Optional[Union[str, Expression]] = None,
        limit: Optional[int] = None,
        offset: Optional[int] = None,
        nearest: Optional[Union[Dict[str, Any], MinHashQuery]] = None,
        batch_size: Optional[int] = None,
        batch_readahead: Optional[int] = None,
        fragment_readahead: Optional[int] = None,
        scan_in_order: Optional[bool] = None,
        *,
        prefilter: Optional[bool] = None,
        with_row_id: Optional[bool] = None,
        with_row_address: Optional[bool] = None,
        use_stats: Optional[bool] = None,
        fast_search: Optional[bool] = None,
        full_text_query: Optional[Union[str, Dict[str, Any], FullTextQuery]] = None,
        io_buffer_size: Optional[int] = None,
        late_materialization: Optional[bool | List[str]] = None,
        blob_mode: str = _BLOB_PANDAS_MODE_LAZY,
        batch_size_bytes: Optional[int] = None,
        use_scalar_index: Optional[bool] = None,
        scalar_index_policy: Optional[str] = None,
        ignored_scalar_indices: Optional[Iterable[str]] = None,
        ordered_index: Optional[str] = None,
        include_deleted_rows: Optional[bool] = None,
        order_by: Optional[List[ColumnOrdering]] = None,
        disable_scoring_autoprojection: Optional[bool] = None,
        ordered_results: Optional[bool] = None,
        row_addr_allowlist: Optional[bytes] = None,
        row_addr_blocklist: Optional[bytes] = None,
        fragment_slices: Optional[Iterable[FragmentSlice]] = None,
        substrait_aggregate: Optional[bytes] = None,
        **kwargs,
    ) -> "pd.DataFrame":
        """Read the data into a :py:class:`pandas.DataFrame`.

        Parameters are the same as :meth:`to_table`, except pandas export uses
        ``blob_mode`` instead of Arrow-facing ``blob_handling``.

        Parameters
        ----------
        batch_size_bytes: int, optional
            Approximate byte target per scan batch.
        row_addr_allowlist, row_addr_blocklist: bytes, optional
            Include or exclude logical row IDs encoded with
            :func:`lance.serialize_row_addrs`. See :meth:`to_table` for details.
        fragment_slices: iterable of FragmentSlice, default None
            Restrict the scan to physical row ranges. See :meth:`scanner` for
            details.
        substrait_aggregate: bytes, optional
            Serialized Substrait aggregate to compute after applying the masks
            and filter.
        blob_mode: str, default "lazy"
            Controls how blob columns are returned.

            - ``"lazy"``: return :class:`lance.BlobFile` objects
            - ``"bytes"``: return Python ``bytes``
            - ``"descriptions"``: preserve ``to_table().to_pandas()`` behavior
        **kwargs
            Forwarded to :meth:`pyarrow.Table.to_pandas` for non-blob columns.
        """
        return self.scanner(
            columns=columns,
            filter=filter,
            limit=limit,
            offset=offset,
            nearest=nearest,
            batch_size=batch_size,
            batch_size_bytes=batch_size_bytes,
            io_buffer_size=io_buffer_size,
            batch_readahead=batch_readahead,
            fragment_readahead=fragment_readahead,
            late_materialization=late_materialization,
            use_scalar_index=use_scalar_index,
            scalar_index_policy=scalar_index_policy,
            ignored_scalar_indices=ignored_scalar_indices,
            ordered_index=ordered_index,
            scan_in_order=scan_in_order,
            prefilter=prefilter,
            with_row_id=with_row_id,
            with_row_address=with_row_address,
            use_stats=use_stats,
            fast_search=fast_search,
            full_text_query=full_text_query,
            include_deleted_rows=include_deleted_rows,
            order_by=order_by,
            disable_scoring_autoprojection=disable_scoring_autoprojection,
            ordered_results=ordered_results,
            fragment_slices=fragment_slices,
            **_explicit_scan_options(
                row_addr_allowlist=row_addr_allowlist,
                row_addr_blocklist=row_addr_blocklist,
                substrait_aggregate=substrait_aggregate,
            ),
        ).to_pandas(blob_mode=blob_mode, **kwargs)

    @property
    def partition_expression(self):
        """
        Not implemented (just override pyarrow dataset to prevent segfault)
        """
        raise NotImplementedError("partitioning not yet supported")

    # Calling the inherited PyArrow implementation on a LanceDataset can segfault.
    def replace_schema(self, schema: Schema):
        """Replacing the dataset schema is unsupported.

        Use :meth:`update_schema_metadata` or :meth:`update_field_metadata`
        to change metadata. By default, only the supplied keys are updated.
        Pass ``replace=True`` to replace all metadata on the schema or on
        each specified field.
        """
        raise NotImplementedError(
            "Cannot replace the schema of a dataset. Use update_schema_metadata "
            "or update_field_metadata to change metadata. Pass replace=True to "
            "replace all metadata on the schema or each specified field."
        )

    def replace_schema_metadata(self, new_metadata: Dict[str, str]):
        """
        Replace the schema metadata of the dataset

        .. deprecated:: 0.32.1
            Use :func:`update_schema_metadata` with ``replace=True`` instead.
            This method will be removed in a future version.

        Parameters
        ----------
        new_metadata: dict
            The new metadata to set

        Raises
        ------
        lance.commit.CommitConflictError
            A concurrent commit conflicts with this change. If ``retryable``
            is true, the change may succeed on the latest version. Call
            :meth:`LanceDataset.checkout_latest` before retrying.
        """
        warnings.warn(
            "replace_schema_metadata is deprecated. "
            "Use update_schema_metadata(metadata, replace=True) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.update_schema_metadata(new_metadata, replace=True)

    def replace_field_metadata(self, field_name: str, new_metadata: Dict[str, str]):
        """
        Replace the metadata of a field in the schema

        .. deprecated:: 0.32.1
            Use :func:`update_field_metadata` with ``replace=True`` instead.
            This method will be removed in a future version.

        Parameters
        ----------
        field_name: str
            The name of the field to replace the metadata for
        new_metadata: dict
            The new metadata to set

        Raises
        ------
        lance.commit.CommitConflictError
            A concurrent commit conflicts with this change. If ``retryable``
            is true, the change may succeed on the latest version. Call
            :meth:`LanceDataset.checkout_latest` before retrying.
        """
        warnings.warn(
            "replace_field_metadata is deprecated. "
            "Use update_field_metadata with field paths and replace=True instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.update_field_metadata({field_name: new_metadata}, replace=True)

    # Unified metadata APIs

    @property
    def metadata(self) -> Dict[str, str]:
        """
        Get the table metadata of the dataset.

        Returns
        -------
        Dict[str, str]
            The table metadata as a dictionary of key-value pairs.
        """
        return self._ds.metadata()

    @property
    def schema_metadata(self) -> Dict[str, str]:
        """
        Get the schema metadata of the dataset.

        Returns
        -------
        Dict[str, str]
            The schema metadata as a dictionary of key-value pairs.
        """
        return self._ds.schema_metadata()

    def update_metadata(
        self,
        values: Dict[str, Optional[str]],
        *,
        replace: bool = False,
        commit_message: Optional[str] = None,
    ) -> Dict[str, str]:
        """
        Update the table metadata of the dataset.

        This method supports both incremental updates (default) and full replacement.

        Parameters
        ----------
        values : Dict[str, Optional[str]]
            Metadata updates where keys are metadata keys and values are:
            - str: Set the metadata key to this value
            - None: Remove the metadata key (ignored in replace mode)
        replace : bool, default False
            If True, completely replace all table metadata with the provided values.
            If False, incrementally update only the specified keys.
        commit_message : str, optional
            Message to store on the metadata update transaction. It is available
            in the transaction properties returned by :meth:`read_transaction`.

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
        >>> data = pa.table([pa.array([1, 2, 3])], names=['x'])
        >>> dataset = lance.write_dataset(data, "memory://test_metadata")
        >>> # Incremental update (add/update specific keys)
        >>> dataset.update_metadata(
        ...     {"author": "John", "version": "1.2"}) # doctest: +ELLIPSIS
        {...}
        >>> # Remove a key (incremental mode only)
        >>> dataset.update_metadata({"old_key": None}) # doctest: +ELLIPSIS
        {...}
        >>> # Full replacement (replaces all metadata)
        >>> dataset.update_metadata(
        ...     {"author": "John"}, replace=True) # doctest: +ELLIPSIS
        {...}
        """
        return self._ds.update_metadata(
            values, replace=replace, commit_message=commit_message
        )

    def start_tracking_index_minor_versions(self) -> None:
        """Record the minor version of the layout each new index segment is
        written in, so ``optimize.optimize_indices(max_rows_to_upgrade=...)``
        can rebuild segments that are behind. This refuses writers that do not
        record minor versions, and cannot be undone.

        Raises
        ------
        lance.commit.CommitConflictError
            A concurrent commit conflicts with this change. If ``retryable``
            is true, the change may succeed on the latest version. Call
            :meth:`LanceDataset.checkout_latest` before retrying.
        """
        self._ds.start_tracking_index_minor_versions()

    def update_config(
        self,
        values: Dict[str, Optional[str]],
        *,
        replace: bool = False,
        commit_message: Optional[str] = None,
    ) -> Dict[str, str]:
        """
        Update the configuration of the dataset using unified API.

        This method supports both incremental updates (default) and full replacement.

        Parameters
        ----------
        values : Dict[str, Optional[str]]
            Configuration updates where keys are config keys and values are:
            - str: Set the config key to this value
            - None: Remove the config key (ignored in replace mode)
        replace : bool, default False
            If True, completely replace all configuration with the provided values.
            If False, incrementally update only the specified keys.
        commit_message : str, optional
            Message to store on the config update transaction. It is available
            in the transaction properties returned by :meth:`read_transaction`.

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
        >>> data = pa.table([pa.array([1, 2, 3])], names=['x'])
        >>> dataset = lance.write_dataset(data, "memory://test_config")
        >>> # Incremental update (add/update specific keys)
        >>> dataset.update_config(
        ...     {"batch_size": "1000", "compression": "zstd"}) # doctest: +ELLIPSIS
        {...}
        >>> # Remove a key (incremental mode only)
        >>> dataset.update_config({"batch_size": None}) # doctest: +ELLIPSIS
        {...}
        >>> # Full replacement (replaces all config)
        >>> dataset.update_config(
        ...     {"batch_size": "1000"}, replace=True) # doctest: +ELLIPSIS
        {...}
        """
        return self._ds.update_config(
            values, replace=replace, commit_message=commit_message
        )

    def update_schema_metadata(
        self,
        values: Dict[str, Optional[str]],
        *,
        replace: bool = False,
        commit_message: Optional[str] = None,
    ) -> Dict[str, str]:
        """
        Update the schema metadata of the dataset.

        This method supports both incremental updates (default) and full replacement.

        Parameters
        ----------
        values : Dict[str, Optional[str]]
            Schema metadata updates where keys are metadata keys and values are:
            - str: Set the metadata key to this value
            - None: Remove the metadata key (ignored in replace mode)
        replace : bool, default False
            If True, completely replace all schema metadata with the provided values.
            If False, incrementally update only the specified keys.
        commit_message : str, optional
            Message to store on the schema metadata update transaction. It is
            available in the transaction properties returned by
            :meth:`read_transaction`.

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
        >>> data = pa.table([pa.array([1, 2, 3])], names=['x'])
        >>> dataset = lance.write_dataset(data, "memory://test_schema")
        >>> # Incremental update (add/update specific keys)
        >>> dataset.update_schema_metadata(
        ...     {"encoding": "utf-8", "created_by": "lance"}) # doctest: +ELLIPSIS
        {...}
        >>> # Remove a key (incremental mode only)
        >>> dataset.update_schema_metadata({"encoding": None}) # doctest: +ELLIPSIS
        {...}
        >>> # Full replacement (replaces all schema metadata)
        >>> dataset.update_schema_metadata(
        ...     {"encoding": "utf-8"}, replace=True) # doctest: +ELLIPSIS
        {...}
        """
        return self._ds.update_schema_metadata(
            values, replace=replace, commit_message=commit_message
        )

    def update_field_metadata(
        self,
        field_updates: Dict[str, Dict[str, Optional[str]]],
        *,
        replace: bool = False,
        commit_message: Optional[str] = None,
    ) -> None:
        """
        Update metadata for multiple fields in the dataset.

        This method supports both incremental updates (default) and full replacement.

        Parameters
        ----------
        field_updates : Dict[str, Dict[str, Optional[str]]]
            Field metadata updates where keys are field paths and values are
            metadata dictionaries.
            For each field's metadata dictionary:
            - str values: Set the metadata key to this value
            - None values: Remove the metadata key (ignored in replace mode)
        replace : bool, default False
            If True, completely replace all metadata for the specified fields.
            If False, incrementally update only the specified keys for each field.

            A replace removes every key it does not restate, so restate the
            annotations needed to decode or interpret the values a field
            already holds: the packed markers (``packed``,
            ``lance-encoding:packed``), the blob marker
            (``lance-encoding:blob``), and extension-type metadata
            (``ARROW:extension:name``, ``ARROW:extension:metadata``), with
            their values unchanged. The update is refused if it changes, adds
            or drops a packed or blob key, or the extension name of a Blob v2
            field. Other extension-type metadata is not checked, and dropping
            it makes readers return the values as their storage type.
        commit_message : str, optional
            Message to store on the field metadata update transaction. It is
            available in the transaction properties returned by
            :meth:`read_transaction`.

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
        >>> data = pa.table([pa.array([1, 2, 3]), pa.array(['a', 'b', 'c'])],
        ...                names=['user_id', 'user_name'])
        >>> dataset = lance.write_dataset(data, "memory://test_field")
        >>> # Incremental update for multiple fields
        >>> dataset.update_field_metadata({
        ...     "user_id": {"description": "User ID", "nullable": "false"},
        ...     "user_name": {"description": "User name", "max_length": "100"}
        ... })
        >>>
        >>> # Remove keys (incremental mode only)
        >>> dataset.update_field_metadata({"user_id": {"old_key": None}})
        >>>
        >>> # Full replacement for specific fields
        >>> dataset.update_field_metadata({
        ...     "user_id": {"description": "User ID"}
        ... }, replace=True)
        """
        # Use the new path-based Rust function directly
        self._ds.update_field_metadata_by_path(
            field_updates, replace=replace, commit_message=commit_message
        )

    def get_fragments(
        self, filter: Optional[Union[str, Expression]] = None
    ) -> List[LanceFragment]:
        """Get candidate fragments in manifest order.

        If supplied, a SQL predicate or PyArrow expression can rule out
        fragments using scalar index metadata. Read the returned fragments at
        the same dataset version with the same resolved filter. Bind
        query-scoped values such as ``now()`` once before planning and reuse
        that filter on workers. With no filter, return all fragments.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> dataset = lance.write_dataset(
        ...     pa.table({"x": [0, 1, 2, 3]}), "memory://", max_rows_per_file=2
        ... )
        >>> dataset.create_scalar_index("x", "ZONEMAP")
        >>> fragments = dataset.get_fragments(filter="x >= 2")
        >>> scan = dataset.scanner(fragments=fragments, filter="x >= 2")
        >>> scan.to_table()["x"].to_pylist()
        [2, 3]
        """
        snapshot = copy.copy(self)
        encoded_filter = snapshot._encode_fragment_filter(filter)
        return [
            LanceFragment(snapshot, None, fragment=fragment, _dataset_is_snapshot=True)
            for fragment in snapshot._ds.get_fragments(encoded_filter)
        ]

    def fragment_ids(self, filter: Optional[Union[str, Expression]] = None) -> Bitmap:
        """Get candidate fragment IDs in the currently checked out version.

        If supplied, a SQL predicate or PyArrow expression can rule out
        fragments using scalar index metadata. Fragments with incomplete index
        coverage or inconclusive statistics are retained. Apply the same
        resolved filter at the same dataset version when reading or updating
        candidates. Bind query-scoped values such as ``now()`` once before
        planning and reuse that filter on workers.
        With no filter, return all fragment IDs.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> data = pa.table({"x": range(4)})
        >>> dataset = lance.write_dataset(
        ...     data, "memory://fragment_ids", max_rows_per_file=2
        ... )
        >>> list(dataset.fragment_ids())
        [0, 1]
        >>> dataset.create_scalar_index("x", "ZONEMAP")
        >>> list(dataset.fragment_ids(filter=pa.compute.field("x") >= 2))
        [1]
        """
        return self._ds.fragment_ids(self._encode_fragment_filter(filter))

    def _encode_fragment_filter(
        self, filter: Optional[Union[str, Expression]]
    ) -> Optional[Union[str, bytes]]:
        if isinstance(filter, pa.compute.Expression):
            return _serialize_expression(filter, self._ds.schema)
        if filter is not None and not isinstance(filter, str):
            raise TypeError("filter must be a SQL string or a PyArrow expression")
        return filter

    def serialize_partial_state(self, slices: Iterable[FragmentSlice]) -> bytes:
        """Encode one split for :func:`lance.scan_partial_state`. Experimental.

        The state holds only the fragments that ``slices`` name, so a worker
        reads the split without downloading the full manifest. Use a split
        from :meth:`LanceScanner.plan_splits` and send the worker the bytes,
        this table's URI, and the scanner's columns and SQL filter.
        Unpublished datasets and legacy storage are rejected.

        Known limits:

        - The split does not carry a row ID mask.
        - The worker's filters do not use scalar indices.
        - Workers that share a session cache the metadata of data files
          between tasks, but not deletion files, row ID sequences or the
          partial manifest.
        - The bytes are opaque, valid only for the same Lance version and
          this table, and not a stable format.
        - ``_rowoffset`` counts rows in fragments outside the state, so the
          worker rejects it in ``columns`` and ``filter``.

        Parameters
        ----------
        slices : iterable of FragmentSlice
            The split to encode.

        Returns
        -------
        state : bytes

        Raises
        ------
        ValueError
            If a slice names a fragment that is not in this snapshot, its end
            overflows, or it ends past the fragment's physical row count when
            the manifest records a trusted one. Otherwise the worker checks
            the range.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> from tempfile import TemporaryDirectory
        >>> with TemporaryDirectory() as uri:
        ...     ds = lance.write_dataset(
        ...         pa.table({"id": range(10)}), uri, max_rows_per_file=4
        ...     )
        ...     splits = ds.scanner(filter="id > 2").plan_splits(max_rows=6)
        ...     states = [ds.serialize_partial_state(split) for split in splits]
        ...     sum(
        ...         lance.scan_partial_state(uri, state, ["id"], "id > 2")
        ...         .read_all()
        ...         .num_rows
        ...         for state in states
        ...     )
        7
        """
        return self._ds.serialize_partial_state(_slice_tuples(slices))

    def get_fragment(self, fragment_id: int) -> Optional[LanceFragment]:
        """Get the fragment with fragment id."""
        if fragment_id < 0:
            raise ValueError(f"fragment_id must be non-negative, got {fragment_id}")
        snapshot = copy.copy(self)
        raw_fragment = snapshot._ds.get_fragment(fragment_id)
        if raw_fragment is None:
            return None
        return LanceFragment(
            snapshot, None, fragment=raw_fragment, _dataset_is_snapshot=True
        )

    def io_stats_snapshot(self) -> IOStats:
        """
        Get a snapshot of current IO statistics without resetting counters.

        Returns the current IO statistics without modifying the internal state.
        Use this when you need to check stats without resetting them. Multiple
        calls will return the same values until IO operations are performed.

        Returns
        -------
        IOStats
            Object containing IO statistics with the following attributes:
            - read_iops: Number of read operations
            - read_bytes: Total bytes read
            - write_iops: Number of write operations
            - write_bytes: Total bytes written
            - num_hops: Number of network hops (for remote storage)

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> data = pa.table({"x": [1, 2, 3]})
        >>> dataset = lance.write_dataset(data, "memory://test_stats")
        >>> result = dataset.to_table()
        >>> # Check stats without resetting
        >>> stats = dataset.io_stats_snapshot()
        >>> print(f"Read {stats.read_bytes} bytes in {stats.read_iops} operations")
        Read ... bytes in ... operations
        >>> # Can check again and see the same values
        >>> stats2 = dataset.io_stats_snapshot()
        >>> assert stats.read_bytes == stats2.read_bytes

        See Also
        --------
        io_stats_incremental : Get stats and reset counters for incremental tracking
        """
        return self._ds.io_stats_snapshot()

    def io_stats_incremental(self) -> IOStats:
        """
        Get incremental IO statistics and reset the counters.

        Returns IO statistics (number of operations and bytes) since the last
        time this method was called, then resets the internal counters to zero.
        This is useful for tracking IO operations between different stages of
        processing.

        Returns
        -------
        IOStats
            Object containing IO statistics with the following attributes:
            - read_iops: Number of read operations
            - read_bytes: Total bytes read
            - write_iops: Number of write operations
            - write_bytes: Total bytes written
            - num_hops: Number of network hops (for remote storage)

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> data = pa.table({"x": [1, 2, 3]})
        >>> dataset = lance.write_dataset(data, "memory://test_stats")
        >>> result = dataset.to_table()
        >>> # Get incremental stats (and reset)
        >>> stats = dataset.io_stats_incremental()
        >>> print(f"Read {stats.read_bytes} bytes in {stats.read_iops} operations")
        Read ... bytes in ... operations
        >>> # Next call returns only new stats since last call
        >>> more_data = dataset.to_table()
        >>> stats2 = dataset.io_stats_incremental()
        >>> print(f"Read {stats2.read_bytes} more bytes")
        Read ... more bytes

        See Also
        --------
        io_stats_snapshot : Get stats without resetting counters
        """
        return self._ds.io_stats_incremental()

    def to_batches(
        self,
        columns: Optional[Union[List[str], Dict[str, str]]] = None,
        filter: Optional[Union[str, Expression]] = None,
        limit: Optional[int] = None,
        offset: Optional[int] = None,
        nearest: Optional[Union[Dict[str, Any], MinHashQuery]] = None,
        batch_size: Optional[int] = None,
        batch_size_bytes: Optional[int] = None,
        batch_readahead: Optional[int] = None,
        fragment_readahead: Optional[int] = None,
        scan_in_order: Optional[bool] = None,
        *,
        prefilter: Optional[bool] = None,
        with_row_id: Optional[bool] = None,
        with_row_address: Optional[bool] = None,
        use_stats: Optional[bool] = None,
        full_text_query: Optional[Union[str, Dict[str, Any]]] = None,
        io_buffer_size: Optional[int] = None,
        late_materialization: Optional[bool | List[str]] = None,
        blob_handling: Optional[str] = None,
        use_scalar_index: Optional[bool] = None,
        scalar_index_policy: Optional[str] = None,
        ignored_scalar_indices: Optional[Iterable[str]] = None,
        ordered_index: Optional[str] = None,
        strict_batch_size: Optional[bool] = None,
        order_by: Optional[List[ColumnOrdering]] = None,
        disable_scoring_autoprojection: Optional[bool] = None,
        ordered_results: Optional[bool] = None,
        fragments: Optional[Iterable[LanceFragment]] = None,
        index_segments: Optional[Iterable[Union[str, UUID]]] = None,
        fast_search: Optional[bool] = None,
        include_deleted_rows: Optional[bool] = None,
        scan_stats_callback: Optional[Callable[[ScanStatistics], None]] = None,
        row_addr_allowlist: Optional[bytes] = None,
        row_addr_blocklist: Optional[bytes] = None,
        fragment_slices: Optional[Iterable[FragmentSlice]] = None,
        substrait_aggregate: Optional[bytes] = None,
        **kwargs,
    ) -> Iterator[pa.RecordBatch]:
        """Read the dataset as materialized record batches.

        Parameters
        ----------
        substrait_aggregate : bytes, optional
            Serialized aggregate plan to pass to :py:meth:`~LanceDataset.scanner`.
        **kwargs : dict, optional
            Arguments for :py:meth:`~LanceDataset.scanner`.

        Returns
        -------
        record_batches : Iterator of :py:class:`~pyarrow.RecordBatch`
        """
        return self.scanner(
            columns=columns,
            filter=filter,
            limit=limit,
            offset=offset,
            nearest=nearest,
            batch_size=batch_size,
            batch_size_bytes=batch_size_bytes,
            io_buffer_size=io_buffer_size,
            batch_readahead=batch_readahead,
            fragment_readahead=fragment_readahead,
            late_materialization=late_materialization,
            blob_handling=blob_handling,
            use_scalar_index=use_scalar_index,
            scalar_index_policy=scalar_index_policy,
            ignored_scalar_indices=ignored_scalar_indices,
            ordered_index=ordered_index,
            scan_in_order=scan_in_order,
            prefilter=prefilter,
            with_row_id=with_row_id,
            with_row_address=with_row_address,
            use_stats=use_stats,
            full_text_query=full_text_query,
            strict_batch_size=strict_batch_size,
            order_by=order_by,
            disable_scoring_autoprojection=disable_scoring_autoprojection,
            ordered_results=ordered_results,
            fragments=fragments,
            index_segments=index_segments,
            fast_search=fast_search,
            include_deleted_rows=include_deleted_rows,
            scan_stats_callback=scan_stats_callback,
            row_addr_allowlist=row_addr_allowlist,
            row_addr_blocklist=row_addr_blocklist,
            fragment_slices=fragment_slices,
            substrait_aggregate=substrait_aggregate,
        ).to_batches()

    def sample(
        self,
        num_rows: int,
        columns: Optional[Union[List[str], Dict[str, str]]] = None,
        randomize_order: bool = True,
        **kwargs,
    ) -> pa.Table:
        """Select a random sample of rows without replacement.

        If the dataset was opened with default scan options that select rows,
        such as a filter, a limit or offset, a fragment selection, a search or
        ``include_deleted_rows``, the sample is drawn from the rows that scan
        returns. For example,
        ``lance.dataset(uri, default_scan_options={"filter": "x > 0"}).sample(10)``
        returns ten rows that match ``x > 0``. :meth:`count_rows` without
        arguments still ignores those options.

        Sampling a saved scan needs NumPy and draws from NumPy's global random
        state, so seed it with ``np.random.seed``. It normally reads the scan
        once and holds up to about three times ``num_rows`` rows in memory.
        Ordered samples (``randomize_order=False``) from a saved scalar filter
        with ordinary binary payload projections can sample row IDs first,
        then read only the selected rows. The result has the schema of the
        saved scan, so options such as ``columns`` or ``with_row_id`` change the
        columns returned. Sampling the whole dataset uses the ``random`` module
        and :meth:`take`, and still applies saved ``columns``, ``with_row_id``,
        and ``with_row_address`` options.

        Parameters
        ----------
        num_rows: int
            number of rows to retrieve. Raises ``ValueError`` if fewer rows
            are available.
        columns: list of str, or dict of str to str default None
            List of column names to be fetched.
            Or a dictionary of column names to SQL expressions.
            Uses the dataset's saved ``columns`` if set, or all columns
            otherwise, when None or unspecified.
        randomize_order: bool, default True
            If False, return the sampled rows in dataset order, or in scan
            order when sampling a saved scan.
        **kwargs : dict, optional
            ``io_parallelism`` is passed to :meth:`take`. It is checked but
            has no effect when sampling a saved scan.

        Returns
        -------
        table : Table
        """
        from .sampler import (
            _has_saved_row_selection,
            _sample_saved_scan,
            _take_columns,
        )

        defaults = self._default_scan_options or {}
        if defaults.get("include_deleted_rows") or _has_saved_row_selection(self):
            # Dataset.take uses positions in the whole dataset, not the saved scan.
            for name in sorted(kwargs.keys() - {"io_parallelism"}):
                raise TypeError(f"sample() got an unexpected keyword argument '{name}'")
            _check_io_parallelism(kwargs.get("io_parallelism"))
            return _sample_saved_scan(self, num_rows, columns, randomize_order)

        total_num_rows = self.count_rows()
        indices = random.sample(range(total_num_rows), num_rows)
        if not randomize_order:
            # Sort the indices in order to increase the locality and thus reduce
            # the number of random reads.
            indices = sorted(indices)
        columns = _take_columns(self, columns, None)
        return self.take(indices, columns, **kwargs)

    def take(
        self,
        indices: Union[List[int], pa.Array, pa.ChunkedArray],
        columns: Optional[Union[List[str], Dict[str, str]]] = None,
        *,
        io_parallelism: Optional[int] = None,
    ) -> pa.Table:
        """Select rows of data by index.

        Parameters
        ----------
        indices : Array or array-like
            Absolute row positions to select, in order. Arrow integer arrays
            and chunked arrays can be passed directly.
        columns: list of str, or dict of str to str default None
            List of column names to be fetched.
            Or a dictionary of column names to SQL expressions.
            All columns are fetched if None or unspecified.
        io_parallelism: int, optional
            Maximum active fragment-reader data and overlay reads in the
            primary base for this take. This overrides the store's
            per-scheduler default and caps fragment-reader fanout at
            ``min(store_parallelism, io_parallelism)``, without increasing
            fanout above the store default, so actual concurrency may be lower.
            Legacy v1 files, additional-base per-file schedulers, and auxiliary
            metadata or lineage reads (such as deletion vectors and spilled
            row-ID or row-version sequences) keep their existing schedulers.

        Returns
        -------
        table : pyarrow.Table
        """
        io_parallelism = _check_io_parallelism(io_parallelism)
        _check_take_indices(indices)
        columns_with_transform = None
        if isinstance(columns, dict):
            columns_with_transform = list(columns.items())
            columns = None
        return pa.Table.from_batches(
            [
                self._ds.take(
                    indices,
                    columns,
                    columns_with_transform,
                    io_parallelism=io_parallelism,
                )
            ]
        )

    def take_row_ids(
        self,
        row_ids: Union[List[int], pa.Array, pa.ChunkedArray],
        columns: Optional[Union[List[str], Dict[str, str]]] = None,
        *,
        ignore_deletions: bool = False,
        missing_row_policy: Literal["ignore", "error"] = "ignore",
    ) -> pa.Table:
        """Select rows by their row IDs, in the requested order.

        Get row IDs from the ``_rowid`` column of a scan with
        ``with_row_id=True``. These are different from the row positions used
        by :py:meth:`take`. When stable row IDs are enabled, they can also differ
        from the ``_rowaddr`` column returned by ``with_row_address=True``.

        Use IDs from the same dataset version. IDs from another version may
        refer to different rows or no longer exist, for example after compaction
        when stable row IDs are disabled.

        Parameters
        ----------
        row_ids : list of int, pyarrow.Array or pyarrow.ChunkedArray
            Row IDs to select. Duplicate IDs produce duplicate rows. Arrow
            integers, such as a ``_rowid`` column, are read without converting
            each value to Python.
        columns: list of str, or dict of str to str default None
            List of column names to be fetched.
            Or a dictionary of column names to SQL expressions.
            All columns are fetched if None or unspecified.
        ignore_deletions: bool, default False
            Take the rows as if the dataset had no deletions. Deletion files
            are read only where a row id could name more than one physical
            copy (fragments whose id spans overlap, as after an update), which
            on a table with many fragments saves one request per fragment. A
            deleted row may come back with its stored values or be dropped, so
            the result is only complete for live ids: use it only for ids known
            to be live, for example ids read from an index built after the
            last deletion.
        missing_row_policy: {"ignore", "error"}, default "ignore"
            How to handle IDs that do not name a live row. With ``"ignore"``,
            deleted rows are omitted, though ``ignore_deletions=True`` may
            return them. An unknown ID is omitted when stable row IDs are
            enabled. Otherwise IDs are physical addresses: an unknown fragment
            or offset raises ``OSError``, and so does a deleted row when
            ``columns`` reads the ``_rowoffset`` system column. With
            ``"error"``, a deleted or unknown ID raises ``ValueError``. With
            stable row IDs, the message counts the missing IDs and lists the
            first few. With physical addresses, it repeats the default's error
            message, or gives the returned and requested row counts.
            ``"error"`` cannot be combined with ``ignore_deletions=True``.

        Returns
        -------
        table : pyarrow.Table
            Selected rows in input order. Under ``missing_row_policy="ignore"``,
            a result shorter than the input shows that rows were omitted.
            Projecting ``_rowid`` and comparing it with the input identifies
            them.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> ds = lance.write_dataset(
        ...     pa.table({"a": [1, 2, 3], "b": ["x", "y", "z"]}),
        ...     "memory://take_row_ids",
        ... )
        >>> row_ids = ds.to_table(
        ...     columns=[], filter="a > 1", with_row_id=True
        ... )["_rowid"]
        >>> ds.take_row_ids(row_ids, columns=["b"]).to_pydict()
        {'b': ['y', 'z']}
        """
        columns_with_transform = None
        if isinstance(columns, dict):
            columns_with_transform = list(columns.items())
            columns = None
        return pa.Table.from_batches(
            [
                self._ds.take_rows(
                    row_ids,
                    columns,
                    columns_with_transform,
                    ignore_deletions=ignore_deletions,
                    missing_row_policy=missing_row_policy,
                )
            ]
        )

    def take_row_addrs(
        self,
        row_addrs: Union[List[int], pa.Array, pa.ChunkedArray],
        columns: Optional[Union[List[str], Dict[str, str]]] = None,
        *,
        ignore_deletions: bool = False,
        missing_row_policy: Literal["ignore", "error"] = "ignore",
    ) -> pa.Table:
        """Select rows by their physical row addresses, in the requested order.

        Get row addresses from the ``_rowaddr`` column of a scan with
        ``with_row_address=True`` (or after remapping with
        :py:meth:`remap_row_addrs`; drop any ``null`` entries produced for
        compacted-away rows before calling ``take_row_addrs``). These are
        physical ``(fragment_id, row_offset)`` addresses, distinct from the
        logical row positions used by :py:meth:`take` and, when stable row IDs
        are enabled, distinct from ``_rowid`` used by :py:meth:`take_row_ids`.

        Use addresses from the same dataset version. Addresses may change after
        compaction or other rewrites.

        Parameters
        ----------
        row_addrs : list of int, pyarrow.Array or pyarrow.ChunkedArray
            Physical row addresses (``_rowaddr``) to select. Duplicate addresses
            produce duplicate rows. Arrow integers, such as a ``_rowaddr`` column,
            are read without converting each value to Python.
        columns : list of str, or dict of str to str, default None
            List of column names to be fetched, or a dictionary mapping output
            column names to SQL expressions. All columns are fetched if None.
        ignore_deletions : bool, default False
            Take rows without filtering through deletion files. Use this only
            for addresses known to be live. Cannot be combined with
            ``missing_row_policy="error"``.
        missing_row_policy : {"ignore", "error"}, default "ignore"
            How to handle addresses that do not name a live row. With ``"ignore"``,
            deleted rows are omitted (unless ``ignore_deletions=True``), while an
            unknown fragment or out-of-range offset raises ``OSError`` (as does a
            deleted row when ``columns`` reads ``_rowoffset``). With ``"error"``,
            any deleted or unknown address raises ``ValueError``.

        Returns
        -------
        table : pyarrow.Table
            Selected rows in input order.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> ds = lance.write_dataset(
        ...     pa.table({"a": [1, 2, 3], "b": ["x", "y", "z"]}),
        ...     "memory://take_row_addrs",
        ...     enable_stable_row_ids=True,
        ... )
        >>> addrs = ds.to_table(
        ...     columns=[], filter="a > 1", with_row_address=True
        ... )["_rowaddr"]
        >>> ds.take_row_addrs(addrs, columns=["b"]).to_pydict()
        {'b': ['y', 'z']}
        """
        columns_with_transform = None
        if isinstance(columns, dict):
            columns_with_transform = list(columns.items())
            columns = None
        return pa.Table.from_batches(
            [
                self._ds.take_row_addrs(
                    row_addrs,
                    columns,
                    columns_with_transform,
                    ignore_deletions=ignore_deletions,
                    missing_row_policy=missing_row_policy,
                )
            ]
        )

    def _take_rows(
        self,
        row_ids: Union[List[int], pa.Array, pa.ChunkedArray],
        columns: Optional[Union[List[str], Dict[str, str]]] = None,
        *,
        ignore_deletions: bool = False,
        missing_row_policy: Literal["ignore", "error"] = "ignore",
        **kargs,
    ) -> pa.Table:
        """Compatibility alias for :py:meth:`take_row_ids`."""
        # Omit only the built-in default, so a default call works with an older
        # `take_row_ids` override and any other value reaches Rust validation.
        kwargs = {}
        if type(missing_row_policy) is not str or missing_row_policy != "ignore":
            kwargs["missing_row_policy"] = missing_row_policy
        return self.take_row_ids(
            row_ids, columns=columns, ignore_deletions=ignore_deletions, **kwargs
        )

    def take_blobs(
        self,
        blob_column: str,
        ids: Optional[Union[List[int], pa.Array]] = None,
        addresses: Optional[Union[List[int], pa.Array]] = None,
        indices: Optional[Union[List[int], pa.Array]] = None,
        *,
        buffer_size: int = DEFAULT_BLOB_BUFFER_SIZE,
    ) -> List[Optional[BlobFile]]:
        """
        Select blobs by row IDs.

        Instead of loading large binary blob data into memory before processing it,
        this API allows you to open binary blob data as a regular Python file-like
        object. For more details, see :py:class:`lance.BlobFile`.

        If you plan to read each selected blob completely with ``read()`` or
        ``readall()``, use :py:meth:`read_blobs` instead. It materializes blob
        payloads with Lance's planned batched reader.

        ``read_range`` and ``read_ranges`` do not use the sequential buffer and
        do not change the sequential cursor.

        Exactly one of ids, addresses, or indices must be specified.

        Parameters
        ----------
        blob_column : str
            The name of the blob column to select.
        ids : Integer Array or array-like
            row IDs to select in the dataset.
        addresses: Integer Array or array-like
            The (unstable) row addresses to select in the dataset.
        indices : Integer Array or array-like
            The offset / indices of the row in the dataset.
        buffer_size : int, default 512 KiB
            Sequential read-ahead size in bytes. ``0`` disables read-ahead.

        Returns
        -------
        blob_files : List[Optional[BlobFile]]
            One element per selected row. Null blob values return ``None``;
            valid empty blobs return a ``BlobFile`` with size zero.
        """
        buffer_size = _validate_buffer_size(buffer_size)
        selection_kind, selection_values = _resolve_blob_selection(
            ids, addresses, indices
        )

        if selection_kind == "ids":
            lance_blob_files = self._ds.take_blobs(selection_values, blob_column)
        elif selection_kind == "addresses":
            lance_blob_files = self._ds.take_blobs_by_addresses(
                selection_values, blob_column
            )
        else:
            lance_blob_files = self._ds.take_blobs_by_indices(
                selection_values, blob_column
            )
        return [
            BlobFile(lance_blob_file, buffer_size=buffer_size)
            if lance_blob_file is not None
            else None
            for lance_blob_file in lance_blob_files
        ]

    def read_blobs(
        self,
        blob_column: str,
        ids: Optional[Union[List[int], pa.Array]] = None,
        addresses: Optional[Union[List[int], pa.Array]] = None,
        indices: Optional[Union[List[int], pa.Array]] = None,
        *,
        io_buffer_size: Optional[int] = None,
        preserve_order: Optional[bool] = None,
    ) -> List[Tuple[int, Optional[bytes]]]:
        """
        Read blobs directly into memory using Lance's planned blob reader.

        Unlike :py:meth:`take_blobs`, which returns file-like :py:class:`lance.BlobFile`
        handles for random access, this API plans and executes batched reads and
        returns materialized blob payloads. Use this API for training loaders,
        batch preprocessing, and other workflows that need complete blob bytes.

        Exactly one of ids, addresses, or indices must be specified.

        Parameters
        ----------
        blob_column : str
            The name of the blob column to read.
        ids : Integer Array or array-like
            Row IDs to read in the dataset.
        addresses : Integer Array or array-like
            The (unstable) row addresses to read in the dataset.
        indices : Integer Array or array-like
            The offset / indices of the row in the dataset.
        io_buffer_size : int, optional
            Override the scheduler I/O buffer size used while materializing blobs.
        preserve_order : bool, optional
            If True, returned rows follow the requested selection order.

        Returns
        -------
        blobs : List[Tuple[int, Optional[bytes]]]
            One ``(row_address, blob_bytes)`` pair per selected row. Null blob
            values return ``None``; valid empty blobs return ``b""``.
        """
        selection_kind, selection_values = _resolve_blob_selection(
            ids, addresses, indices
        )

        kwargs = {
            "io_buffer_size": io_buffer_size,
            "preserve_order": preserve_order,
        }
        if selection_kind == "ids":
            return self._ds.read_blobs(selection_values, blob_column, **kwargs)
        if selection_kind == "addresses":
            return self._ds.read_blobs_by_addresses(
                selection_values, blob_column, **kwargs
            )
        return self._ds.read_blobs_by_indices(selection_values, blob_column, **kwargs)

    def read_blob_ranges(
        self,
        blob_column: str,
        requests: Sequence[Tuple[int, int, int]],
        *,
        selector: Literal["ids", "addresses", "indices"],
        io_buffer_size: Optional[int] = None,
        preserve_order: Optional[bool] = None,
    ) -> List[Tuple[int, int, Optional[bytes]]]:
        """
        Read row-specific blob-local byte ranges with one planned API call.

        Each request is a ``(row, offset, length)`` tuple. ``selector`` defines
        whether every ``row`` value is interpreted as a stable row ID, physical
        row address, or dataset index. Repeat a row value to read multiple ranges
        from the same blob. Planning, range validation, physical-source grouping,
        request coalescing, and bounded I/O scheduling all happen in Rust; this
        method does not use a Python thread pool.

        Every request produces one result. Requests on null blobs return ``None``,
        including when the requested range is empty. Empty ranges on non-null
        blobs return empty bytes without issuing payload I/O. For every request,
        offset plus length must fit in an unsigned 64-bit integer. Ranges on
        non-null blobs must not extend beyond the logical blob size. Blob-local
        bounds are not evaluated for null values because they have no logical
        payload length. By default results preserve the input request order.

        Parameters
        ----------
        blob_column : str
            The name of the blob column to read.
        requests : Sequence[Tuple[int, int, int]]
            Complete ``(row, offset, length)`` requests.
        selector : {"ids", "addresses", "indices"}
            Interpretation of every request's ``row`` value.
        io_buffer_size : int, optional
            Override the scheduler I/O buffer size used while materializing ranges.
        preserve_order : bool, optional
            If True, returned results follow request order. If False,
            ``request_index`` still identifies every result.

        Examples
        --------
        Read two disjoint ranges from the same row index:

        .. code-block:: python

            dataset.read_blob_ranges(
                "images",
                requests=[(7, 0, 1024), (7, 4096, 1024)],
                selector="indices",
            )

        Returns
        -------
        results : List[Tuple[int, int, Optional[bytes]]]
            One ``(request_index, row_address, data)`` tuple per request.
            The Python list retains all returned payload bytes in memory; peak
            result memory is therefore proportional to their total logical size.
        """
        return self._ds.read_blob_ranges(
            list(requests),
            blob_column,
            selector,
            io_buffer_size=io_buffer_size,
            preserve_order=preserve_order,
        )

    def head(self, num_rows, **kwargs):
        """
        Load the first N rows of the dataset.

        Parameters
        ----------
        num_rows : int
            The number of rows to load.
        **kwargs : dict, optional
            See scanner() method for full parameter description.

        Returns
        -------
        table : Table
        """
        kwargs["limit"] = num_rows
        return self.scanner(**kwargs).to_table()

    def slice(
        self,
        start: int,
        end: int,
        columns: Optional[Union[List[str], Dict[str, str]]] = None,
    ) -> pa.Table:
        """Select a contiguous range of rows by position.

        Equivalent to ``dataset.take(list(range(start, end)))``, but pushed
        down as an offset/limit scan instead of a materialized index list.

        Parameters
        ----------
        start : int
            The index of the first row to include (inclusive). Must be
            non-negative.
        end : int
            The index to stop before (exclusive). Must be greater than or
            equal to ``start``.
        columns: list of str, or dict of str to str default None
            List of column names to be fetched.
            Or a dictionary of column names to SQL expressions.
            All columns are fetched if None or unspecified.

        Returns
        -------
        table : pyarrow.Table

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> tbl = pa.table({"id": range(100)})
        >>> dataset = lance.write_dataset(tbl, "memory://slice_dataset")
        >>> dataset.slice(10, 20)
        pyarrow.Table
        id: int64
        ----
        id: [[10,11,12,13,14,15,16,17,18,19]]
        """
        if start < 0:
            raise ValueError(f"start must be non-negative, got {start}")
        if end < start:
            raise ValueError(f"end ({end}) must be >= start ({start})")
        return self.scanner(offset=start, limit=end - start, columns=columns).to_table()

    def count_rows(
        self,
        filter: Optional[Union[str, Expression]] = None,
        *,
        scalar_index_policy: Optional[str] = None,
        **kwargs: Any,
    ) -> int:
        """Count rows in the dataset matching the filter.

        A filtered count uses the saved scan options that choose rows, for
        example ``fragments``, ``nearest`` or ``include_deleted_rows``. Counts on
        ordinary scans ignore saved ``limit``, ``offset``, and ``order_by``. A
        count without a filter covers every live row of the dataset.

        Parameters
        ----------
        filter : str or pyarrow.compute.Expression, optional
            Count only rows matching this predicate.
        scalar_index_policy : str, optional
            Override the saved policy for this count. For example,
            ``ds.count_rows(filter="id = 42", scalar_index_policy="require_full")``
            requires full index coverage. See ``ScannerBuilder.scalar_index_policy``.
        **kwargs : dict, optional
            PyArrow scan tuning arguments are accepted for compatibility.
            To count rows in a selected fragment, use :meth:`LanceFragment.count_rows`.

        Returns
        -------
        count : int
            The number of matching rows.

        """
        if kwargs.get("fragments") is not None:
            raise TypeError(
                "LanceDataset.count_rows() does not support fragments. "
                "Call LanceFragment.count_rows() on the selected fragments."
            )
        # The native count path cannot carry a saved option that chooses rows.
        defaults = self._default_scan_options or {}
        if (
            isinstance(filter, pa.compute.Expression)
            or scalar_index_policy is not None
            or (
                filter is not None
                and any(
                    value is not None
                    and value is not False
                    and option not in _ROW_NEUTRAL_SCAN_OPTIONS
                    for option, value in defaults.items()
                )
            )
        ):
            scanner = self.scanner(
                columns=[],
                with_row_id=True,
                filter=filter,
                scalar_index_policy=scalar_index_policy,
            )
            return _without_pagination_and_ordering(scanner).count_rows()

        return self._ds.count_rows(filter)

    def join(
        self,
        right_dataset,
        keys,
        right_keys=None,
        join_type="left outer",
        left_suffix=None,
        right_suffix=None,
        coalesce_keys=True,
        use_threads=True,
    ):
        """
        Not implemented (just override pyarrow dataset to prevent segfault)
        """
        raise NotImplementedError("Versioning not yet supported in Rust")

    # The inherited PyArrow implementations of these methods read state that a
    # LanceDataset never sets up: filter raises AttributeError, and sort_by and
    # join_asof crash the interpreter.
    def filter(self, expression):
        """Not supported. Pass ``filter=`` to :meth:`scanner` or :meth:`to_table`."""
        raise NotImplementedError(
            "LanceDataset.filter is not supported. Pass filter= to scanner() "
            "or to_table() instead."
        )

    def sort_by(self, sorting, **kwargs):
        """Not supported. Pass ``order_by=`` to :meth:`scanner` or
        :meth:`to_table`."""
        raise NotImplementedError(
            "LanceDataset.sort_by is not supported. Pass order_by= to scanner() "
            "or to_table() instead."
        )

    def join_asof(self, right_dataset, on, by, tolerance, right_on=None, right_by=None):
        """Not supported."""
        raise NotImplementedError("LanceDataset.join_asof is not supported.")

    def alter_columns(
        self,
        *alterations: AlterColumn,
        commit_message: Optional[str] = None,
    ):
        """Alter column name, data type, and nullability.

        Columns that are renamed can keep any indices that are on them. A column
        cannot be cast to another type while an index depends on it, on a field
        nested inside it, or on a column that contains it: the call fails and
        names the indices. Drop them with :meth:`drop_index`, cast the column,
        then create them again.

        Column types can be upcasted (such as int32 to int64) or downcasted
        (such as int64 to int32). However, downcasting will fail if there are
        any values that cannot be represented in the new type, such as an
        integer out of range, a timestamp with more precision than the new
        unit, a timestamp that is not at midnight in its time zone when
        casting to a date, a date64 value that is not a whole number of days
        when casting to date32, or a decimal with digits beyond the new scale.
        Casting a timestamp to time32 or time64 keeps only the time of day, so
        it can discard the date and any subsecond precision without failing.
        Floats can be downcasted with a loss of precision, but a finite value
        that is too large for the new type fails rather than becoming
        infinity. In general,
        columns can be casted to same general type: integers to integers,
        floats to floats, and strings to strings. However, strings, binary, and
        list columns can be casted between their size variants. For example,
        string to large string, binary to large binary, and list to large list.

        Parameters
        ----------
        *alterations : AlterColumn
            One or more dictionaries, each passed as its own argument and each
            with the following keys:

            - "path": str
                The column path to alter. For a top-level column, this is the name.
                For a nested column, this is the dot-separated path, e.g. "a.b.c".
            - "name": str, optional
                The new name of the column. If not specified, the column name is
                not changed. A field under a column with an Arrow extension type
                (for example a coordinate of a GeoArrow point) cannot be renamed.
            - "nullable": bool, optional
                Whether the column should be nullable. If not specified, the column
                nullability is not changed. A non-nullable column can be made
                nullable, except for primary-key columns and a map column's
                entries and key fields (which raise ``OSError``). A nullable column
                can be made non-nullable only if it contains no NULL values;
                otherwise an error is raised. A NULL enclosing struct does not
                count as a NULL in a nested field.
            - "data_type": pyarrow.DataType, optional
                The new data type to cast the column to. If not specified, the column
                data type is not changed.
        commit_message : str, optional
            Message to store on the alter transaction. It is available in the
            transaction properties returned by :meth:`read_transaction`.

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
        >>> schema = pa.schema([pa.field('a', pa.int64()),
        ...                     pa.field('b', pa.string(), nullable=False)])
        >>> table = pa.table({"a": [1, 2, 3], "b": ["a", "b", "c"]})
        >>> dataset = lance.write_dataset(table, "example")
        >>> dataset.alter_columns({"path": "a", "name": "x"},
        ...                       {"path": "b", "nullable": True})
        >>> dataset.to_table().to_pandas()
           x  b
        0  1  a
        1  2  b
        2  3  c
        >>> dataset.alter_columns({"path": "x", "data_type": pa.int32()})
        >>> dataset.schema
        x: int32
        b: string
        """
        self._ds.alter_columns(list(alterations), commit_message=commit_message)

    def merge(
        self,
        data_obj: ReaderLike,
        left_on: str,
        right_on: Optional[str] = None,
        schema=None,
        *,
        commit_message: Optional[str] = None,
        ignore_overlapping_columns: bool = False,
    ):
        """
        Merge another dataset into this one.

        Performs a left join with the dataset on the left and ``data_obj`` on
        the right. For rows without a match, new columns are filled with nulls.
        If a new column cannot contain nulls, the merge raises an error.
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
        commit_message : str, optional
            Message to store on the merge transaction. It is available in the
            transaction properties returned by :meth:`read_transaction`.
        ignore_overlapping_columns : bool, default False
            By default, a non-key column in ``data_obj`` with the same name as
            a dataset column raises an error. Set this to True to keep the
            dataset's values and add only new columns from ``data_obj``.
            Row metadata from a scan, such as ``_rowid``, is left out too.
            At least one new column is required.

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
        >>> df = pa.table({'x': [1, 2, 3], 'y': ['a', 'b', 'c']})
        >>> dataset = lance.write_dataset(df, "dataset")
        >>> dataset.to_table().to_pandas()
           x  y
        0  1  a
        1  2  b
        2  3  c
        >>> new_df = pa.table({'x': [1, 2, 3], 'z': ['d', 'e', 'f']})
        >>> dataset.merge(new_df, 'x')
        >>> dataset.to_table().to_pandas()
           x  y  z
        0  1  a  d
        1  2  b  e
        2  3  c  f

        >>> extra = pa.table({"x": [2], "y": ["other"], "score": [5]})
        >>> dataset.merge(extra, "x", ignore_overlapping_columns=True)
        >>> dataset.to_table(columns=["y", "score"]).to_pydict()
        {'y': ['a', 'b', 'c'], 'score': [None, 5, None]}

        See Also
        --------
        LanceDataset.add_columns :
            Add new columns by computing batch-by-batch.
        """
        if not isinstance(ignore_overlapping_columns, bool):
            raise TypeError("ignore_overlapping_columns must be a bool")
        if right_on is None:
            right_on = left_on

        if ignore_overlapping_columns:
            # Not `self.schema`, which holds only the columns of the default scan.
            left_names = {*self._ds.schema.names, *_ROW_METADATA_COLUMNS}
            if isinstance(data_obj, LanceDataset):
                data_obj = data_obj.scanner()
            if type(data_obj) is LanceScanner and not any(
                _contains_blob_field(field)
                for field in data_obj.projected_schema
                if field.name not in left_names
            ):
                # Do not read the values of blobs that are ignored.
                data_obj = data_obj.to_reader()
        reader = _coerce_merge_reader(data_obj, schema)
        if ignore_overlapping_columns:
            right_schema = reader.schema
            keep = [
                i
                for i, name in enumerate(right_schema.names)
                if name == right_on or name not in left_names
            ]
            if len(keep) < len(right_schema):
                # Project each batch before the join sizes or spills its input.
                projected = pa.schema(
                    [right_schema[i] for i in keep], metadata=right_schema.metadata
                )
                reader = pa.RecordBatchReader.from_batches(
                    projected, (batch.select(keep) for batch in reader)
                )

        self._ds.merge(reader, left_on, right_on, commit_message=commit_message)

    def add_columns_with_groups(
        self,
        transforms: Dict[str, str] | BatchUDF | ReaderLike,
        group_name: str,
        group_version: str,
        mode: str = "ensure",
        columns: List[str] | None = None,
        base_id: Optional[int] = None,
        read_columns: List[str] | None = None,
        batch_size: Optional[int] = None,
        reader_schema: Optional[pa.Schema] = None,
    ):
        """Add new columns and place them in a business-named column group.

        The group key is stored in the new fields' metadata. ``mode`` is
        ``new_generation`` (the group must not exist), ``append`` (it must
        exist), or ``ensure`` (create if missing, append otherwise). Use
        :meth:`add_columns_with_group_specs` to add several groups in one
        commit.

        Parameters
        ----------
        transforms : dict, BatchUDF, or ReaderLike
            New column names and their SQL expressions, a batch UDF, or a
            reader providing the new column values from an external source.
        group_name : str
            Business name of the label family, e.g. ``"traffic_light"``.
        group_version : str
            Version/generation of the labels, e.g. ``"2026-12"``.
        mode : str
            ``"new_generation"``, ``"append"``, or ``"ensure"``.
        columns : list of str, optional
            The new columns that belong to the group. Defaults to all new
            columns.
        base_id : int, optional
            Registered base holding this group's data files and manifest
            object. ``None`` keeps them on primary storage.
        read_columns : list of str, optional
            Columns a UDF reads; inferred for SQL expressions.
        batch_size : int, optional
            Batch size for the backfill.
        reader_schema : pa.Schema, optional
            Only valid when ``transforms`` is a ``ReaderLike`` object. Used to
            determine the reader schema when it cannot be inferred.
        """
        transforms = normalize_transform(transforms, self, read_columns, reader_schema)
        if isinstance(transforms, pa.RecordBatchReader):
            self._ds.add_columns_from_reader_with_groups(
                transforms,
                group_name,
                group_version,
                mode,
                columns,
                base_id,
                batch_size,
            )
            return
        self._ds.add_columns_with_groups(
            transforms,
            group_name,
            group_version,
            mode,
            columns,
            base_id,
            read_columns,
            batch_size,
        )
        if isinstance(transforms, BatchUDF):
            if transforms.cache is not None:
                transforms.cache.cleanup()

    def add_columns_with_group_specs(
        self,
        transforms: Dict[str, str] | BatchUDF | ReaderLike,
        group_specs: Sequence[Union[ColumnGroupSpec, Mapping[str, Any]]],
        read_columns: List[str] | None = None,
        batch_size: Optional[int] = None,
        reader_schema: Optional[pa.Schema] = None,
    ):
        """Add new columns into several business-named groups in one commit.

        This is the multi-group counterpart of
        :meth:`add_columns_with_groups`. Every new column produced by
        ``transforms`` must be listed in exactly one spec's ``columns``; the
        call is committed atomically and the new column order follows the
        reader / transform output, not the order of ``group_specs``.

        Parameters
        ----------
        transforms : dict, BatchUDF, or ReaderLike
            New column names and their SQL expressions, a batch UDF, or a
            reader providing the new column values from an external source.
        group_specs : sequence of ColumnGroupSpec or dict
            Groups to create or append. Each spec requires ``name``,
            ``version``, and ``columns``; ``mode`` defaults to ``"ensure"`` and
            ``base_id`` defaults to ``None`` (primary storage).
        read_columns : list of str, optional
            Columns a UDF reads; inferred for SQL expressions.
        batch_size : int, optional
            Batch size for the backfill.
        reader_schema : pa.Schema, optional
            Only valid when ``transforms`` is a ``ReaderLike`` object. Used to
            determine the reader schema when it cannot be inferred.
        """
        specs = _normalize_column_group_specs(group_specs)
        transforms = normalize_transform(transforms, self, read_columns, reader_schema)
        if isinstance(transforms, pa.RecordBatchReader):
            self._ds.add_columns_from_reader_with_group_specs(
                transforms, specs, batch_size
            )
            return
        self._ds.add_columns_with_group_specs(
            transforms, specs, read_columns, batch_size
        )
        if isinstance(transforms, BatchUDF):
            if transforms.cache is not None:
                transforms.cache.cleanup()

    def list_column_groups(self):
        """List persisted column groups.

        Named groups include ``name`` and ``version``; groups created by width
        packing have ``None`` for both. Each entry also has ``group_id``,
        ``base_id`` (registered base holding the group data/manifest, or
        ``None`` for the primary storage), ``field_ids``, ``field_names``,
        ``manifest_path``, and ``manifest_size``.
        """
        return self._ds.list_column_groups()

    def drop_column_group(self, name: str, version: str):
        """Drop every field of a business-named column group."""
        self._ds.drop_column_group(name, version)

    def name_column_group(self, group_id: int, name: str, version: str):
        """Give an anonymous group a business name/version."""
        self._ds.name_column_group(group_id, name, version)

    def move_column_group(self, name: str, version: str, target_base: int):
        """Move an existing group's data and co-located indices to another base.

        Group-owned index files and metadata follow the group; root/global
        indices stay in place. Data and index relocation are two idempotent
        commits (not one atomic commit), and only this method currently follows
        indices across bases. Old objects remain for time travel and are removed
        by the normal cleanup path; rows and field ids do not change.
        """
        self._ds.move_column_group(name, version, target_base)

    def regroup_column_groups(
        self,
        request: Union[RegroupColumnGroupsRequest, Mapping[str, Any]],
    ) -> Optional[Dict[str, int]]:
        """Apply an explicit regroup/split/merge/rename/rebase plan.

        Automatic regrouping was removed: a column-group table only changes
        its group layout through a caller-stated plan. ``request`` names the
        existing groups taking part and how their fields are partitioned into
        result groups; nothing is inferred (no default retention, no
        width-based packing, no derived names). The whole change commits as one
        atomic version: fragments whose files are not already one file per
        result group on the result group's base are rewritten without moving
        rows, and the definitions are updated, added and dropped in the same
        commit. A plain (un-grouped) table has no groups to regroup and is
        rejected.

        A group-owned index keeps its owner group, all of its dependency
        columns and its base: dropping the owner, moving a dependency column to
        another result group, or changing the owner's base is rejected. Root
        and global indices are untouched. Every rejected plan leaves the
        dataset untouched.

        Parameters
        ----------
        request : RegroupColumnGroupsRequest or dict
            ``source_groups`` (non-empty, unique ids of existing groups) and
            ``groups`` (one entry per result group: ``columns`` required;
            optional ``retain`` source group id, ``name``/``version``, ``base_id``,
            and ``clear_base``). A dict uses the same field names; a
            :class:`lance.RegroupGroup` object is accepted in ``groups``.

        Returns
        -------
        dict or None
            ``None`` for an identity plan (nothing changes and no version is
            committed); otherwise a dict with ``fragments``, ``files_added``,
            and ``files_removed``.

        Raises
        ------
        ValueError
            For a missing (``None``) request or any invalid plan, such as an
            unknown source group, non-partitioning columns, a retained group
            that keeps none of its fields, conflicting keys, an invalid base,
            or an index whose owner/dependencies/base would change.

        Examples
        --------
        >>> import lance  # doctest: +SKIP
        >>> ds = lance.dataset("/tmp/grouped.lance")  # doctest: +SKIP
        >>> groups = {g["name"]: g for g in ds.list_column_groups()}  # doctest: +SKIP
        >>> ds.regroup_column_groups(  # doctest: +SKIP
        ...     lance.RegroupColumnGroupsRequest(
        ...         source_groups=[groups["traffic_light"]["group_id"]],
        ...         groups=[
        ...             lance.RegroupGroup(
        ...                 retain=groups["traffic_light"]["group_id"],
        ...                 columns=["c0", "c1"],
        ...             ),
        ...             lance.RegroupGroup(columns=["c2", "c3"]),
        ...         ],
        ...     )
        ... )
        """
        normalized = _normalize_regroup_request(request)
        return self._ds.regroup_column_groups(normalized)

    def move_index_to_base(self, name: str, base_id: int):
        """Move an existing index's files to another registered base.

        This is a same-UUID relocation taken with one commit: ``name``'s
        logical index keeps its ownership, UUID, content digest, coverage and
        metadata, and only its placement changes. A root/global index stays
        root/global and a group-owned index stays owned by its group (moving
        a co-located index to another false base makes it an explicit fast
        index; moving it back makes it co-located again). A non-root group's
        index cannot move to the dataset root; use :meth:`move_index_to_root`
        only for root/global and root-group indices.

        The target must be a registered ``is_dataset_root=false`` base; a
        ``true`` (``is_dataset_root=true``) base is rejected. A digest-less
        legacy/imported segment cannot prove unchanged content and is rejected.
        Old files stay for older versions and are reclaimed by cleanup.
        """
        self._ds.move_index_to_base(name, _index_u32("base_id", base_id))

    def move_index_to_root(self, name: str):
        """Move an existing index's files back to the dataset root.

        The root counterpart of :meth:`move_index_to_base`: a root/global index
        or a root group's co-located index may return to the root, while a
        non-root group's index has no root placement and is rejected.
        Ownership, UUID and content digest are preserved.
        """
        self._ds.move_index_to_root(name)

    def add_columns(
        self,
        transforms: (
            Dict[str, str]
            | BatchUDF
            | ReaderLike
            | pyarrow.Field
            | List[pyarrow.Field]
            | pyarrow.Schema
        ),
        read_columns: List[str] | None = None,
        reader_schema: Optional[pa.Schema] = None,
        batch_size: Optional[int] = None,
        *,
        commit_message: Optional[str] = None,
    ):
        """
        Add new columns with defined values.

        There are several ways to specify the new columns. First, you can provide
        SQL expressions for each new column. Second you can provide a UDF that
        takes a batch of existing data and returns a new batch with the new
        columns. These new columns will be appended to the dataset.

        You can also provide a RecordBatchReader which will read the new column
        values from some external source.  This is often useful when the new column
        values have already been staged to files (often by some distributed process)

        See the :func:`lance.add_columns_udf` decorator for more information on
        writing UDFs.

        A reader, a UDF or a SQL expression can also add a child to a stored
        ``list<struct>`` column. The new lists must have the same length as the
        stored lists in every row. If all stored lists or all new lists of a
        fragment are null, the others can have items only if the null side has no
        required (non-nullable) field in them.

        A child can be added to a stored struct as well. In a row where the stored
        struct is null and the new one is not, a required field of the stored struct
        would have no value, so the new struct has to be null there too. The same
        holds the other way round for a required new field, and for a struct in a
        list. Making the required field nullable with :meth:`alter_columns` before
        the child is added lifts the limit.

        Parameters
        ----------
        transforms : dict or AddColumnsUDF or ReaderLike
            If this is a dictionary, then the keys are the names of the new
            columns and the values are SQL expression strings. These strings can
            reference existing columns in the dataset.
            If this is a AddColumnsUDF, then it is a UDF that takes a batch of
            existing data and returns a new batch with the new columns.
            If this is :class:`pyarrow.Field` or :class:`pyarrow.Schema`, it adds
            all NULL columns with the given schema, in a metadata-only operation.
        read_columns : list of str, optional
            The names of the columns that the UDF will read. If None, then the
            UDF will read all columns. This is only used when transforms is a
            UDF. Otherwise, the read columns are inferred from the SQL expressions.
            For a nested path such as ``s.x`` the UDF gets the struct ``s`` with
            only the field ``x``.

            This can include _rowid or _rowaddr to read the row id or row address
            from the dataset.
        reader_schema: pa.Schema, optional
            Only valid if transforms is a `ReaderLike` object.  This will be used to
            determine the schema of the reader.
        batch_size: int, optional
            The number of rows to read at a time from the source dataset when applying
            the transform.  This is ignored if the dataset is a v1 dataset.
        commit_message : str, optional
            Message to store on the add_columns transaction. It is available in
            the transaction properties returned by :meth:`read_transaction`.

        Raises
        ------
        OSError
            If a child added to a stored ``list<struct>`` column has lists of
            other lengths than the stored column, or if a row of a struct would
            have no value for a required field. Nothing is committed.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> table = pa.table({"a": [1, 2, 3]})
        >>> dataset = lance.write_dataset(table, "my_dataset")
        >>> @lance.batch_udf()
        ... def double_a(batch):
        ...     df = batch.to_pandas()
        ...     return pd.DataFrame({'double_a': 2 * df['a']})
        >>> dataset.add_columns(double_a)
        >>> dataset.to_table().to_pandas()
           a  double_a
        0  1         2
        1  2         4
        2  3         6
        >>> dataset.add_columns({"triple_a": "a * 3"})
        >>> dataset.to_table().to_pandas()
           a  double_a  triple_a
        0  1         2         3
        1  2         4         6
        2  3         6         9

        See Also
        --------
        LanceDataset.merge :
            Merge a pre-computed set of columns into the dataset.
        """
        if isinstance(transforms, pa.Field):
            transforms = [transforms]
        if (
            isinstance(transforms, list)
            and len(transforms) > 0
            and isinstance(transforms[0], pa.Field)
        ):
            transforms = pa.schema(transforms)

        if isinstance(transforms, pa.Schema):
            self._ds.add_columns_with_schema(transforms, commit_message=commit_message)
            return

        transforms = normalize_transform(transforms, self, read_columns, reader_schema)
        if isinstance(transforms, pa.RecordBatchReader):
            self._ds.add_columns_from_reader(
                transforms, batch_size, commit_message=commit_message
            )
            return
        else:
            self._ds.add_columns(
                transforms, read_columns, batch_size, commit_message=commit_message
            )

            if isinstance(transforms, BatchUDF):
                if transforms.cache is not None:
                    transforms.cache.cleanup()

    def drop_columns(self, columns: List[str], *, commit_message: Optional[str] = None):
        """Drop one or more columns from the dataset

        This is a metadata-only operation and does not remove the data from the
        underlying storage. In order to remove the data, you must subsequently
        call ``compact_files`` to rewrite the data without the removed columns and
        then call ``cleanup_old_versions`` to remove the old files.

        A field under a column with an Arrow extension type (for example a
        coordinate of a GeoArrow point) cannot be dropped while the column
        stays, and the call raises ``ValueError``. Drop the whole column
        instead. Dropping a map column's key, value, or the only field of a
        key or value struct also raises ``ValueError`` while the map stays;
        drop the whole map or its entries field instead.

        Parameters
        ----------
        columns : list of str
            The names of the columns to drop. These can be nested column references
            (e.g. "a.b.c") or top-level column names (e.g. "a").
        commit_message : str, optional
            Message to store on the drop_columns transaction. It is available in
            the transaction properties returned by :meth:`read_transaction`.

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
        >>> table = pa.table({"a": [1, 2, 3], "b": ["a", "b", "c"]})
        >>> dataset = lance.write_dataset(table, "example")
        >>> dataset.drop_columns(["a"])
        >>> dataset.to_table().to_pandas()
           b
        0  a
        1  b
        2  c
        """
        self._ds.drop_columns(columns, commit_message=commit_message)
        # Indices might have changed
        self._list_indices_res = None

    def delete(
        self,
        predicate: Union[str, Expression],
        *,
        conflict_retries: int = 10,
        retry_timeout: timedelta = timedelta(seconds=30),
        commit_message: Optional[str] = None,
    ) -> DeleteResult:
        """
        Delete rows from the dataset.

        This marks rows as deleted, but does not physically remove them from the
        files. This keeps the existing indexes still valid.

        Parameters
        ----------
        predicate : str or pa.compute.Expression
            The predicate to use to select rows to delete. May either be a SQL
            string or a pyarrow Expression.
        conflict_retries : int, optional
            Number of times to retry the operation if there is contention.
            Default is 10.
        retry_timeout : timedelta, optional
            Time budget for retries. The first attempt is always allowed to finish.
            On later attempts the timeout limits execution and backoff. Once a
            commit starts, it finishes and returns its result even if the timeout
            expires. Default is 30 seconds.
        commit_message : str, optional
            Message to store on the delete transaction. It is available in the
            transaction properties returned by :meth:`read_transaction`.

        Returns
        -------
        dict
            A dictionary containing the number of rows deleted, with the key
            ``num_deleted_rows``.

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
        >>> table = pa.table({"a": [1, 2, 3], "b": ["a", "b", "c"]})
        >>> dataset = lance.write_dataset(table, "example")
        >>> dataset.delete("a = 1 or b in ('a', 'b')", commit_message="Remove matches")
        {'num_deleted_rows': 2}
        """
        _check_non_negative("conflict_retries", conflict_retries)
        encoded_predicate = (
            _serialize_expression(predicate, self._ds.schema)
            if isinstance(predicate, pa.compute.Expression)
            else predicate
        )
        return self._ds.delete(
            encoded_predicate, conflict_retries, retry_timeout, commit_message
        )

    def truncate_table(self, *, commit_message: Optional[str] = None) -> None:
        """
        Truncate the dataset by deleting all rows.
        The schema is preserved and a new version is created.

        Parameters
        ----------
        commit_message : str, optional
            Message to store on the truncate transaction. It is available in
            the transaction properties returned by :meth:`read_transaction`.

        Raises
        ------
        lance.commit.CommitConflictError
            A concurrent commit conflicts with this change. If ``retryable``
            is true, the change may succeed on the latest version. Call
            :meth:`LanceDataset.checkout_latest` before retrying.
        """
        if commit_message is not None:
            self._ds.delete("true", None, None, commit_message)
        else:
            self._ds.truncate_table()
        self._list_indices_res = None

    def insert(
        self,
        data: ReaderLike,
        *,
        mode="append",
        **kwargs,
    ):
        """
        Insert data into the dataset.

        Parameters
        ----------
        data_obj: Reader-like
            The data to be written. Acceptable types are:
            - Pandas DataFrame, Pyarrow Table, Dataset, Scanner, or RecordBatchReader
            - Huggingface dataset
        mode: str, default 'append'
            The mode to use when writing the data. Options are:
                **create** - create a new dataset (raises if uri already exists).
                **overwrite** - create a new snapshot version
                **append** - create a new version that is the concat of the input the
                latest version (raises if uri does not exist)
        **kwargs : dict, optional
            Additional keyword arguments to pass to :func:`write_dataset`.

        Raises
        ------
        lance.commit.CommitConflictError
            A concurrent commit conflicts with this change. If ``retryable``
            is true, the change may succeed on the latest version. Call
            :meth:`LanceDataset.checkout_latest` before retrying.
        """
        new_ds = write_dataset(data, self, mode=mode, **kwargs)
        self._ds = new_ds._ds

    def merge_insert(
        self,
        on: Optional[Union[str, Iterable[str]]] = None,
    ) -> MergeInsertBuilder:
        """
        Returns a builder that can be used to create a "merge insert" operation

        This operation can add rows, update rows, and remove rows in a single
        transaction. It is a very generic tool that can be used to create
        behaviors like "insert if not exists", "update or insert (i.e. upsert)",
        or even replace a portion of existing data with new data (e.g. replace
        all data where month="january")

        The merge insert operation works by combining new data from a
        **source table** with existing data in a **target table** by using a
        join.  There are three categories of records.

        "Matched" records are records that exist in both the source table and
        the target table. "Not matched" records exist only in the source table
        (e.g. these are new data). "Not matched by source" records exist only
        in the target table (this is old data).

        The builder returned by this method can be used to customize what
        should happen for each category of data.

        Please note that the data will be reordered as part of this
        operation.  This is because updated rows will be deleted from the
        dataset and then reinserted at the end with the new values.  The
        order of the newly inserted rows may fluctuate randomly because a
        hash-join operation is used internally.

        Parameters
        ----------

        on: Optional[Union[str, Iterable[str]]], default None
            A column (or columns) to join on.  This is how records from the
            source table and target table are matched.  Typically this is some
            kind of key or id column.

            If ``on`` is not provided (or is ``None``), the merge insert
            operation will use the dataset's unenforced primary key as defined
            in the schema metadata. If no primary key is configured and
            ``on`` is None, a :class:`ValueError` will be raised.

        Notes
        -----
        A conflicting concurrent commit raises :class:`lance.commit.CommitConflictError`
        when you call ``execute()``. If ``retryable`` is true, call
        :meth:`LanceDataset.checkout_latest` before rebuilding the merge and
        trying again.

        Examples
        --------

        Use `when_matched_update_all()` and `when_not_matched_insert_all()` to
        perform an "upsert" operation.  This will update rows that already exist
        in the dataset and insert rows that do not exist.

        >>> import lance
        >>> import pyarrow as pa
        >>> table = pa.table({"a": [2, 1, 3], "b": ["a", "b", "c"]})
        >>> dataset = lance.write_dataset(table, "example")
        >>> new_table = pa.table({"a": [2, 3, 4], "b": ["x", "y", "z"]})
        >>> # Perform a "upsert" operation
        >>> dataset.merge_insert("a")     \\
        ...             .when_matched_update_all()     \\
        ...             .when_not_matched_insert_all() \\
        ...             .execute(new_table)
        {'num_inserted_rows': 1, 'num_updated_rows': 2, 'num_deleted_rows': 0}
        >>> dataset.to_table().sort_by("a").to_pandas()
           a  b
        0  1  b
        1  2  x
        2  3  y
        3  4  z

        Use `when_not_matched_insert_all()` to perform an "insert if not exists"
        operation.  This will only insert rows that do not already exist in the
        dataset.

        >>> import lance
        >>> import pyarrow as pa
        >>> table = pa.table({"a": [1, 2, 3], "b": ["a", "b", "c"]})
        >>> dataset = lance.write_dataset(table, "example2")
        >>> new_table = pa.table({"a": [2, 3, 4], "b": ["x", "y", "z"]})
        >>> # Perform an "insert if not exists" operation
        >>> dataset.merge_insert("a")     \\
        ...             .when_not_matched_insert_all() \\
        ...             .execute(new_table)
        {'num_inserted_rows': 1, 'num_updated_rows': 0, 'num_deleted_rows': 0}
        >>> dataset.to_table().sort_by("a").to_pandas()
           a  b
        0  1  a
        1  2  b
        2  3  c
        3  4  z

        You are not required to provide all the columns. If you only want to
        update a subset of columns, you can omit columns you don't want to
        update. Omitted columns will keep their existing values if they are
        updated, or will be null if they are inserted.

        >>> import lance
        >>> import pyarrow as pa
        >>> table = pa.table({"a": [1, 2, 3], "b": ["a", "b", "c"], \\
        ...                   "c": ["x", "y", "z"]})
        >>> dataset = lance.write_dataset(table, "example3")
        >>> new_table = pa.table({"a": [2, 3, 4], "b": ["x", "y", "z"]})
        >>> # Perform an "upsert" operation, only updating column "a"
        >>> dataset.merge_insert("a")     \\
        ...             .when_matched_update_all()     \\
        ...             .when_not_matched_insert_all() \\
        ...             .execute(new_table)
        {'num_inserted_rows': 1, 'num_updated_rows': 2, 'num_deleted_rows': 0}
        >>> dataset.to_table().sort_by("a").to_pydict()
        {'a': [1, 2, 3, 4], 'b': ['a', 'x', 'y', 'z'], 'c': ['x', 'y', 'z', None]}
        """
        return MergeInsertBuilder(self._ds, on)

    def update(
        self,
        updates: Dict[str, str],
        where: Optional[Union[str, Expression]] = None,
        conflict_retries: int = 10,
        retry_timeout: timedelta = timedelta(seconds=30),
        data_storage_version: Optional[str] = None,
        *,
        commit_message: Optional[str] = None,
    ) -> UpdateResult:
        """
        Update column values for rows matching where.

        Parameters
        ----------
        updates : dict of str to str
            A mapping of column names to a SQL expression. A key may also name a
            field nested in struct columns, such as ``"s.x"``, which keeps the
            other fields of ``s``. In a row where ``s`` is null, ``s`` becomes a
            struct with ``x`` set and its other fields null. A JSON column takes
            null, JSON text, or bytes that hold JSONB or JSON text. The update
            fails on any other value. Cast a number to a string to store it.
        where : str or pa.compute.Expression, optional
            A SQL predicate or pyarrow Expression indicating which rows should
            be updated.
        conflict_retries : int, optional
            Number of times to retry the operation if there is contention.
            Default is 10.
        retry_timeout : timedelta, optional
            Time budget for retries. The first attempt is always allowed to finish.
            On later attempts the timeout limits execution and backoff. Once a
            commit starts, it finishes and returns its result even if the timeout
            expires. Default is 30 seconds.
        data_storage_version : str, optional
            Output data file version, such as "2.2", "stable", or "next". If
            omitted, use the dataset's default write version without changing it.
            V1/V2 cross-family targets are rejected.
        commit_message : str, optional
            Message to store on the update transaction. It is available in the
            transaction properties returned by :meth:`read_transaction`.

        Returns
        -------
        updates : dict
            A dictionary containing the number of rows updated.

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
        >>> table = pa.table({"a": [1, 2, 3], "b": ["a", "b", "c"]})
        >>> dataset = lance.write_dataset(table, "example")
        >>> update_stats = dataset.update(dict(a = 'a + 2'), where="b != 'a'")
        >>> update_stats["num_updated_rows"] = 2
        >>> dataset.to_table().to_pandas()
           a  b
        0  1  a
        1  4  b
        2  5  c
        """
        _check_non_negative("conflict_retries", conflict_retries)
        encoded_where = (
            _serialize_expression(where, self._ds.schema)
            if isinstance(where, pa.compute.Expression)
            else where
        )
        return self._ds.update(
            updates,
            encoded_where,
            conflict_retries,
            retry_timeout,
            data_storage_version,
            commit_message,
        )

    def versions(
        self,
        *,
        offset: int = 0,
        limit: Optional[int] = None,
        descending: bool = False,
    ) -> List[Version]:
        """
        Return a page of versions in this dataset.

        Versions are ordered ascending by version, or descending when
        ``descending`` is ``True``. ``offset`` is the number of versions to skip
        and ``limit`` is the maximum number to return, so the defaults return the
        whole history. ``limit=None`` means no limit, ``limit=0`` returns an empty
        list without listing or reading any manifest, and an ``offset`` past the
        end of the history returns an empty list. Detached versions are never part
        of the history.

        Each entry is a :class:`Version` with ``version``, ``timestamp``,
        ``metadata``, and ``manifest_size``. ``manifest_size`` is the size in
        bytes of that version's manifest file, or ``None`` if the commit
        handler could not report it.

        Only the manifests in the returned page are read. A descending page on a
        lexically ordered store with V2 manifest paths stops listing once the page
        is filled; ascending pages, V1 manifest paths, and stores without lexically
        ordered listings enumerate every manifest location before selecting the
        page.
        """
        if offset < 0:
            raise ValueError(f"offset must be non-negative, got {offset}")
        if limit is not None and limit < 0:
            raise ValueError(f"limit must be non-negative, got {limit}")
        versions = self._ds.versions(offset, limit, descending)
        for v in versions:
            _convert_version_timestamp(v)
        return versions

    def versions_before(
        self, before_version: int, *, limit: Optional[int] = None
    ) -> List[Version]:
        """Read retained versions strictly below a version number, newest first.

        Pass the last version of a descending page on the same dataset handle.
        New commits do not shift the next page. The boundary need not exist.
        The number does not identify a branch across reopens. Cleanup may remove
        versions or cause a read error during the call.

        Each call starts a new listing and can revisit newer entries. Only the
        selected manifests are read. By default all matching versions are
        returned. A zero limit performs no I/O.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> ds = lance.write_dataset(pa.table({"x": [1]}), "memory://")
        >>> ds = lance.write_dataset(pa.table({"x": [2]}), ds, mode="append")
        >>> first = ds.versions_before(ds.version + 1, limit=1)
        >>> [v["version"] for v in ds.versions_before(first[-1]["version"], limit=1)]
        [1]
        """
        if before_version < 0:
            raise ValueError(
                f"before_version must be non-negative, got {before_version}"
            )
        if limit is not None and limit < 0:
            raise ValueError(f"limit must be non-negative, got {limit}")
        versions = self._ds.versions_before(before_version, limit)
        for v in versions:
            _convert_version_timestamp(v)
        return versions

    def count_versions(self) -> int:
        """
        Return the number of versions in this dataset.
        """
        return self._ds.count_versions()

    def get_version(self) -> Version:
        """
        Return the currently checked out version, with its timestamp and the
        summary of its manifest.

        The summary is in ``metadata``. It counts the fragments, data files,
        deletion files, rows and bytes of the version, and is computed from the
        manifest that is already loaded, so nothing is read from storage.

        Use :attr:`version` instead when only the version number is needed.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> data = pa.table({"x": [1, 2, 3]})
        >>> dataset = lance.write_dataset(data, "memory://get_version")
        >>> version = dataset.get_version()
        >>> version["version"]
        1
        >>> version["metadata"]["total_rows"]
        '3'
        """
        return _convert_version_timestamp(self._ds.current_version())

    def version_refs(self) -> List[VersionRef]:
        """
        Return lightweight references to all attached versions in the current branch.

        Unlike :meth:`versions`, this does not read or deserialize every manifest.
        Use :attr:`latest_version` instead when only the latest version is needed.
        """
        return self._ds.version_refs()

    @property
    def uuid(self) -> Optional[UUID]:
        """Return the table UUID, or None if the table was created without one.

        Versions and branches share the UUID. Independent clones have their
        own UUID. This reads the opened snapshot without accessing storage.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> ds = lance.write_dataset(
        ...     pa.table({"a": [1]}), "memory://", enable_table_uuid=True
        ... )
        >>> ds.uuid is not None
        True
        """
        value = self._ds.uuid()
        return UUID(value) if value is not None else None

    def manifest_info(self) -> ManifestInfo:
        """Return structured fields from the opened manifest.

        The snapshot already in memory supplies these fields. The schema,
        fragments, and table UUID are not included; use :attr:`uuid` for the
        UUID.

        ``writer_version`` is ``None`` when the manifest was written before
        that field existed. Physical row counts from those older writers are
        not trustworthy.

        ``uses_fragment_tree`` follows reader feature flag bit 12. That bit
        means fragment records live in the manifest fragment tree and the
        fragments list is empty. This runtime keeps the flag only. It does
        not keep the tree, so the other fields still describe the opened
        snapshot.

        ``index_section`` is the file position of the index metadata, or
        ``None`` when this snapshot has no index section. ``max_fragment_id``
        is the highest fragment id allocated so far, or ``None`` when no id
        has been allocated. ``next_row_id`` is the next stable row id to
        allocate, and is zero when stable row ids are off.

        Returns
        -------
        ManifestInfo
            Writer version, reader and writer feature flags, fragment and row
            id high-water marks, index section position, and
            ``uses_fragment_tree``.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> ds = lance.write_dataset(
        ...     pa.table({"a": [1, 2]}), "memory://manifest-info"
        ... )
        >>> info = ds.manifest_info()
        >>> info.writer_version.library
        'lance'
        >>> info.index_section is None
        True
        >>> info.uses_fragment_tree
        False
        """
        return self._ds.manifest_info()

    @property
    def version(self) -> int:
        """
        Returns the currently checked out version of the dataset
        """
        return self._ds.version()

    def read_snapshot(self) -> ReadSnapshot:
        """
        Identify the opened version for a later :meth:`commit`.

        Take the snapshot from the dataset you read, and pass it as
        ``read_version``. The commit then fails if the table or branch was
        deleted and recreated under the same name in the meantime. A snapshot
        can be pickled, so one process can read and another can commit.

        On a branch other than main, this reads the manifest and the branch
        metadata again, in case the branch was recreated while it was opened.

        Returns
        -------
        ReadSnapshot

        Raises
        ------
        ValueError
            The version is detached, the opened branch was deleted or recreated,
            its opened version was removed, or this is the main branch of a table
            that has neither a :attr:`uuid` nor transaction files.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> dataset = lance.write_dataset(pa.table({"id": [1]}), "memory://")
        >>> dataset.read_snapshot()
        ReadSnapshot(version=1, branch=None)
        """
        return self._ds.read_snapshot()

    @property
    def latest_version(self) -> int:
        """
        Returns the latest version of the dataset.
        """
        return self._ds.latest_version()

    @property
    def initial_storage_options(self) -> Optional[Dict[str, str]]:
        """
        Get the initial storage options used to open this dataset.

        This returns the options that were provided when the dataset was opened,
        without any refresh from the provider. Returns None if no storage options
        were provided.
        """
        return self._ds.initial_storage_options()

    def latest_storage_options(self) -> Optional[Dict[str, str]]:
        """
        Get the latest storage options, potentially refreshed from the provider.

        If a storage options provider was configured and credentials are expiring,
        this will refresh them.

        Returns
        -------
        Optional[Dict[str, str]]
            - Storage options dict if configured (static or refreshed from provider)
            - None if no storage options were configured for this dataset

        Raises
        ------
        IOError
            If an error occurs while fetching/refreshing options from the provider
        """
        return self._ds.latest_storage_options()

    @property
    def storage_options_accessor(self):
        """
        Get the storage options accessor for this dataset.

        The accessor bundles static storage options and optional dynamic provider,
        handling caching and refresh logic internally.

        Returns None if neither storage options nor a provider were configured.
        """
        return self._ds.storage_options_accessor()

    def new_file_session(self):
        """
        Create a new file session for reading and writing files in this dataset.

        The file session will use the dataset's storage options and provider
        for credential management, enabling automatic credential refresh for
        long-running operations.

        Returns
        -------
        LanceFileSession
            A file session configured for this dataset's storage location.
        """
        from lance.file import LanceFileSession

        return LanceFileSession(
            base_path=self._uri,
            storage_options=self.latest_storage_options(),
            namespace_client=self._namespace_client,
            table_id=self._table_id,
        )

    def checkout_version(
        self, version: int | str | Tuple[Optional[str], Optional[int]]
    ) -> "LanceDataset":
        """
        Load the given version of the dataset.

        Unlike the :func:`dataset` constructor, this will re-use the
        current cache.
        This is a no-op if the dataset is already at the given version.

        Parameters
        ----------
        version: int | str | Tuple[Optional[str], Optional[int]],
            An integer specifies a version number in the current branch; a string
            specifies a tag name; a Tuple[Optional[str], Optional[int]] specifies
            a version number in a specified branch. (None, None) means the latest
            version_number on the default branch. ``("main", version)`` is an
            explicit alias for the default branch in this reference context.

        Returns
        -------
        LanceDataset
        """
        ds = copy.copy(self)
        if version != ds.version:
            ds._ds = self._ds.checkout_version(version)
            ds._uri = ds._ds.uri
        return ds

    def checkout_asof(self, asof: ts_types) -> LanceDataset:
        """
        Return the highest retained version on this branch committed before
        ``asof``, leaving the current dataset unchanged.

        This searches the entire branch, even when the current version is
        historical or was opened by tag. The returned dataset reuses the
        session and default scan options. Lookup and checkout are separate
        reads. Keep the table and its namespace registration stable until
        checkout completes. Without a table UUID, a replacement that reuses
        both the version and timestamp cannot be distinguished.

        Parameters
        ----------
        asof : datetime or str
            Exclusive cutoff, with the same timestamp and cleanup semantics
            as the ``asof`` argument to :func:`lance.dataset`.

        Raises
        ------
        ValueError
            If no retained version predates the cutoff or the selected version
            changes before checkout completes.

        Examples
        --------
        >>> import tempfile
        >>> import lance
        >>> import pyarrow as pa
        >>> with tempfile.TemporaryDirectory() as path:
        ...     main = lance.write_dataset(pa.table({"id": [1]}), path)
        ...     dev = main.create_branch("dev")
        ...     dev = lance.write_dataset(pa.table({"id": [2]}), dev, mode="append")
        ...     before = dev.checkout_asof(dev.get_version()["timestamp"])
        ...     before.to_table()["id"].to_pylist()
        [1]
        """
        snapshot = copy.copy(self)
        ts_cutoff = sanitize_ts(asof)
        # A tzinfo whose utcoffset() is None does not make the cutoff aware:
        # Python still compares such datetimes as naive local times.
        is_aware = ts_cutoff.utcoffset() is not None

        def older(ts_nanos: int) -> bool:
            ts = _timestamp_from_nanos(ts_nanos)
            return (ts.astimezone() if is_aware else ts) < ts_cutoff

        selected = snapshot._ds._checkout_as_of(older)
        if selected is None:
            raise ValueError(
                f"{ts_cutoff} is earlier than the first version of this dataset"
            )

        snapshot._ds = selected
        snapshot._uri = selected.uri
        return snapshot

    def restore(self, *, commit_message: Optional[str] = None) -> None:
        """
        Restore the currently checked out version as the latest version of the dataset.

        This creates a new commit.

        Parameters
        ----------
        commit_message : str, optional
            Message to store on the restore transaction. It is available in the
            transaction properties returned by :meth:`read_transaction`.

        Raises
        ------
        lance.commit.CommitConflictError
            A concurrent commit conflicts with the restore. If ``retryable``
            is true, call :meth:`LanceDataset.checkout_latest` to review the
            new version, then check out the intended version again before
            restoring.
        """
        self._ds.restore(commit_message=commit_message)

    def restore_from(
        self,
        expected_latest_version: int,
        *,
        commit_message: Optional[str] = None,
    ) -> None:
        """
        Restore the currently checked out version as the latest version of the
        dataset, but only if ``expected_latest_version`` is still the latest.

        ``expected_latest_version`` is a fence, not the version to restore from:
        the version restored is the one this dataset is checked out at.

        Unlike :meth:`restore`, this never rebases over commits that landed after
        the caller inspected the table. If the latest version has advanced, or
        another writer publishes while the restore is being committed, the call
        raises :class:`lance.commit.CommitConflictError` with ``retryable`` set
        and the dataset is left unchanged. Reload the latest version, validate it
        again and retry.

        The restore is published through the commit handler of this dataset,
        including namespace-managed version registration.

        Parameters
        ----------
        expected_latest_version : int
            The latest version the caller observed and validated before deciding
            to restore.
        commit_message : str, optional
            Message to store on the restore transaction. It is available in the
            transaction properties returned by :meth:`read_transaction`.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     ds = lance.write_dataset(pa.table({"a": [1]}), tmp)
        ...     ds = lance.write_dataset(pa.table({"a": [2]}), tmp, mode="append")
        ...     target = ds.checkout_version(1)
        ...     target.restore_from(expected_latest_version=ds.version)
        ...     target.version
        3
        """
        self._ds.restore_from(expected_latest_version, commit_message=commit_message)

    def base_paths(self) -> Dict[int, DatasetBasePath]:
        """Return the base paths registered in the current dataset snapshot.

        The returned dictionary maps each base path ID to an independent
        :class:`DatasetBasePath` object. It includes registered bases that are not
        referenced by any data files. The primary dataset storage is not added to
        the result unless it was explicitly registered as a base path.

        This method does not refresh the dataset to the latest version. Modifying
        the returned dictionary does not modify the dataset, and previously
        returned values do not change when the dataset is updated or checked out
        at another version. The dictionary iteration order is unspecified.

        Returns
        -------
        Dict[int, DatasetBasePath]
            Registered base paths keyed by base path ID. Each value exposes
            ``id``, ``name``, ``path``, and ``is_dataset_root`` as read-only
            attributes. ``is_dataset_root`` describes the base's path layout; it
            does not identify the dataset's current primary storage. Runtime
            storage options are not included.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> dataset = lance.write_dataset(
        ...     pa.table({"x": [1]}),
        ...     "memory://base-paths-example",
        ...     initial_bases=[
        ...         lance.DatasetBasePath(
        ...             "memory://base-paths-data", name="data"
        ...         )
        ...     ],
        ... )
        >>> base_paths = dataset.base_paths()
        >>> all(base_id == base.id for base_id, base in base_paths.items())
        True
        """
        return self._ds.base_paths()

    def add_bases(
        self,
        new_bases: list,
        transaction_properties: Optional[Dict[str, str]] = None,
        *,
        commit_message: Optional[str] = None,
    ):
        """
        Add new base paths to the dataset for multi-base storage.

        This method allows you to register additional storage locations (bases)
        that can be used for future data writes. The base paths are added to the
        dataset's manifest and can be referenced by name in subsequent write operations.

        Parameters
        ----------
        new_bases : list[DatasetBasePath]
            A list of DatasetBasePath objects representing the new storage locations
            to add. Each base path should have a unique name and path.
        transaction_properties : Optional[Dict[str, str]]
            Optional key-value pairs for audit metadata.
        commit_message : str, optional
            Message to store as ``__lance_commit_message`` in the transaction
            properties. If both ``commit_message`` and
            ``transaction_properties`` contain ``__lance_commit_message``,
            ``commit_message`` takes precedence.

        Returns
        -------
        LanceDataset
            Returns self to allow method chaining.

        Raises
        ------
        lance.commit.CommitConflictError
            A concurrent commit conflicts with this change. If ``retryable``
            is true, the change may succeed on the latest version. Call
            :meth:`LanceDataset.checkout_latest` before retrying.
        """
        merged_properties = _merge_message_to_properties(
            commit_message, transaction_properties
        )
        self._ds.add_bases(new_bases, merged_properties)
        return self

    def cleanup_old_versions(
        self,
        older_than: Optional[timedelta] = None,
        retain_versions: Optional[int] = None,
        *,
        delete_unverified: bool = False,
        unverified_min_age: Optional[timedelta] = None,
        error_if_tagged_old_versions: bool = True,
        delete_rate_limit: Optional[int] = None,
        versions: Optional[List[int]] = None,
        delete_concurrency: Optional[int] = None,
        keep_one: Optional[KeepOne] = None,
        policy: Optional[CleanupPolicy] = None,
    ) -> CleanupStats:
        """
        Cleans up old versions of the dataset.

        Some dataset changes, such as overwriting, leave behind data that is not
        referenced by the latest dataset version.  The old data is left in place
        to allow the dataset to be restored back to an older version.

        This method will remove older versions and any data files they reference.
        Once this cleanup task has run you will not be able to checkout or restore
        these older versions.

        Open a table with managed versioning through its namespace to protect
        both storage tags and catalog tags. Cleanup stops before deleting files
        if the catalog cannot list all tags or confirm the storage location.
        For manual and automatic cleanup, have the namespace return the same
        storage options (including custom endpoints) in `describe_table`, then
        reopen the table. Vended credentials can rotate.
        Cleanup can remove files only if the namespace derives its version
        history from storage, as the native DirectoryNamespace does. For REST
        and custom Python namespaces, use namespace-managed maintenance.
        You can still preview candidates with :meth:`explain_cleanup_old_versions`.
        Automatic cleanup follows the same restriction without failing a write.
        Opening a storage URI directly gives cleanup access only to storage tags.

        Parameters
        ----------

        older_than: timedelta, optional
            Remove all versions older than this wall-clock age, including sampled
            commits from ``keep_one``. Without ``keep_one``, ``retain_versions``
            or ``versions``, defaults to two weeks. With ``keep_one`` alone,
            sampled history has no expiration limit.

        retain_versions: int, optional
            Retain the last N versions of the dataset. Must be positive.

        delete_unverified: bool, default False
            Delete unverified files regardless of age. By default, cleanup protects
            files that may belong to an in-progress write for seven days.

            This should only be set to True if you can guarantee that no other process
            is currently working on this dataset.  Otherwise the dataset could be put
            into a corrupted state.

            Exception: objects under ``_blobs/`` modified within the Blob v2 upload
            deadline (five minutes by default) before cleanup starts are kept
            regardless of this flag or ``unverified_min_age``, because a MemWAL
            writer may not have recorded them yet. On a table with a MemWAL,
            cleanup also keeps those that may belong to data not yet compacted
            into the table. Compact the MemWAL and run cleanup again to reclaim
            them.

        unverified_min_age: timedelta, optional
            Only remove unverified files last modified strictly more than this
            long before cleanup starts. Defaults to seven days. For example,
            use ``unverified_min_age=timedelta(days=14)`` if a writer may take
            more than a week to commit. This does not change version retention.

            Must be non-negative. A shorter window can remove files still being
            written. Use zero only when no writers are active. Cannot be combined
            with ``delete_unverified=True``.

        error_if_tagged_old_versions: bool, default True
            Some versions may have tags associated with them. Tagged versions will
            not be cleaned up, regardless of how old they are. If this argument
            is set to `True` (the default), an exception will be raised if any
            tagged versions match the parameters. Otherwise, tagged versions will
            be ignored without any error and only untagged versions will be
            cleaned up.

        delete_concurrency: int, optional
            Maximum concurrent file deletions across this cleanup and its cascaded
            branches. Defaults to the object store's I/O parallelism.
            Must be positive (at most 2**61 - 1 on 64-bit platforms).

        delete_rate_limit: int, optional
            Maximum number of delete operations per second. When not set (default),
            deletions run at full speed. Set this to a positive integer to avoid
            hitting object store request rate limits (e.g. S3 HTTP 503 SlowDown).
            For example, ``delete_rate_limit=100`` limits to 100 operations/second.

        versions: list[int], optional
            Clean up only the specified dataset versions. The current version is
            never removed, and tagged versions are still protected by
            ``error_if_tagged_old_versions``.

        keep_one: KeepOne, optional
            Keep the newest eligible commit per UTC epoch-aligned interval, breaking
            timestamp ties by version. Its ``older_than`` age controls when thinning
            begins and is independent of this method's expiration ``older_than``.
            The hinted version and all later versions are protected from thinning
            even with backwards clocks. Tags, current versions and branch
            dependencies remain protected. For daily history between two and seven
            days, use ``older_than=timedelta(days=7),
            keep_one=KeepOne(timedelta(days=1), timedelta(days=2))``.
            The two-day delay bounds exposure to delayed hint writes; it does not
            make hint updates monotonic.

        policy: CleanupPolicy, optional
            Retention rules ordered by strictly increasing ``older_than`` ages.
            Each version uses the oldest matching KeepOne rule. RemoveAll is
            optional and must be last; without it, sampled history never expires.
            KeepOne ages are hint-relative and at least two days; RemoveAll uses
            wall-clock age. All comparisons are strictly older-than, so a version
            exactly at a threshold remains in the younger band. Version filters,
            tags and branch protections still apply. Cannot be combined with
            ``older_than`` or ``keep_one``. For example::

                dataset.cleanup_old_versions(policy=CleanupPolicy(rules=[
                    KeepOne(timedelta(hours=1), timedelta(days=2)),
                    KeepOne(timedelta(days=1), timedelta(days=7)),
                    RemoveAll(timedelta(days=30)),
                ]))
        """
        if policy is not None and (older_than is not None or keep_one is not None):
            raise ValueError("policy cannot be combined with older_than or keep_one")
        if (
            older_than is None
            and retain_versions is None
            and versions is None
            and keep_one is None
            and policy is None
        ):
            policy = CleanupPolicy()

        _check_cleanup_args(
            retain_versions=retain_versions,
            delete_rate_limit=delete_rate_limit,
            delete_concurrency=delete_concurrency,
            versions=versions,
        )
        return self._ds.cleanup_old_versions(
            td_to_micros(older_than) if older_than is not None else None,
            retain_versions,
            delete_unverified,
            error_if_tagged_old_versions,
            delete_rate_limit,
            versions,
            delete_concurrency,
            (
                td_to_micros(keep_one.per_interval),
                td_to_micros(keep_one.older_than),
            )
            if keep_one is not None
            else None,
            _cleanup_policy_to_json(policy) if policy is not None else None,
            unverified_min_age,
        )

    def expire_versions(
        self,
        before: Optional[timedelta] = None,
        before_version: Optional[int] = None,
        *,
        keep_one_per: Optional[timedelta] = None,
        error_if_tagged_old_versions: bool = True,
        delete_rate_limit: Optional[int] = None,
    ) -> "ExpireVersionsStats":
        """Remove version history without deleting any data files.

        Unlike :meth:`cleanup_old_versions`, this never computes the set of live data
        files, so it does not read the manifests it is expiring. On a table with a very
        large number of versions that difference is hours against minutes.

        The data files that only an expired version referenced are **not** removed. They
        become unreferenced, and the next :meth:`cleanup_old_versions` reclaims them --
        and is much cheaper for having fewer manifests left to read. The intended order
        is expire, then clean up.

        The newest version, tags on the current branch, and versions a branch is rooted
        at are never removed.

        When a table with managed versioning is opened through its namespace,
        expiry has the same requirements as :meth:`cleanup_old_versions`.
        For REST and custom Python namespaces, you can preview expiry with
        :meth:`explain_expire_versions`, but removing manifests requires
        namespace-managed maintenance.

        Parameters
        ----------
        before: timedelta, optional
            Expire versions written more than this long ago. Age comes from the manifest
            object's write time, not the commit timestamp recorded inside it; use
            ``before_version`` when an exact boundary matters.
        before_version: int, optional
            Expire versions numbered below this. Exact, and needs no timestamps.
        keep_one_per: timedelta, optional
            Instead of expiring every version past the cutoff, keep the newest one in
            each bucket of this width. ``timedelta(hours=1)`` keeps one per hour.
            Applies only beyond the cutoff, so ``before=timedelta(days=7)`` with
            ``keep_one_per=timedelta(hours=1)`` reads as "full history for a week,
            hourly before that". Must be at least one hour.

            .. warning::
                Thinning carries a rollback risk on an actively committing table.
                Resolving the latest version starts at the version hint and probes
                upward, stopping at the first version that is missing. Expiry refuses to
                remove anything at or above the hint, but that floor is read once and
                hint writes are unconditional, so a commit that started earlier can
                publish a *lower* hint afterwards. A gap above that lowered hint hides
                every version above it, and the table reads as an older state while the
                newer manifests are still there. The one-hour minimum bounds the
                exposure rather than removing it. Use thinning to repair a table that
                has accumulated far more versions than it can carry, not as a default.
        error_if_tagged_old_versions: bool, default True
            Raise instead of silently keeping a tagged version the policy would expire.
        delete_rate_limit: int, optional
            Maximum delete requests per second. One request is one manifest.

        Returns
        -------
        ExpireVersionsStats
            Counts of what was removed and retained. ``failed_deletes`` is non-zero
            when the run completed but could not remove everything it selected; those
            versions remain expirable and a later run retries them.

        Notes
        -----
        With no ``before`` and no ``before_version`` this expires nothing, rather than
        everything.
        """
        _check_cleanup_args(
            delete_rate_limit=delete_rate_limit, before_version=before_version
        )
        return self._ds.expire_versions(
            td_to_micros(before) if before is not None else None,
            before_version,
            td_to_micros(keep_one_per) if keep_one_per is not None else None,
            error_if_tagged_old_versions,
            delete_rate_limit,
        )

    def explain_expire_versions(
        self,
        before: Optional[timedelta] = None,
        before_version: Optional[int] = None,
        *,
        keep_one_per: Optional[timedelta] = None,
        error_if_tagged_old_versions: bool = True,
        delete_rate_limit: Optional[int] = None,
    ) -> "ExpireVersionsPlan":
        """Report what :meth:`expire_versions` would remove, without removing it.

        Takes the same arguments as :meth:`expire_versions`.
        """
        _check_cleanup_args(
            delete_rate_limit=delete_rate_limit, before_version=before_version
        )
        return self._ds.explain_expire_versions(
            td_to_micros(before) if before is not None else None,
            before_version,
            td_to_micros(keep_one_per) if keep_one_per is not None else None,
            error_if_tagged_old_versions,
            delete_rate_limit,
        )

    def explain_cleanup_old_versions(
        self,
        older_than: Optional[timedelta] = None,
        retain_versions: Optional[int] = None,
        *,
        delete_unverified: bool = False,
        unverified_min_age: Optional[timedelta] = None,
        error_if_tagged_old_versions: bool = True,
        delete_rate_limit: Optional[int] = None,
        versions: Optional[List[int]] = None,
        include_files: bool = False,
        max_files: int = 1000,
        keep_one: Optional[KeepOne] = None,
        policy: Optional[CleanupPolicy] = None,
    ) -> CleanupExplanation:
        """
        Explain what :meth:`cleanup_old_versions` would remove without deleting files.

        Parameters
        ----------

        older_than: timedelta, optional
            Remove all versions older than this wall-clock age, including sampled
            commits. Defaults to two weeks only when no version filters or
            ``keep_one`` are specified, as in :meth:`cleanup_old_versions`.

        retain_versions: int, optional
            Retain the last N versions of the dataset. Must be positive.

        delete_unverified: bool, default False
            Include unverified files that cleanup would remove when this is set.

        unverified_min_age: timedelta, optional
            Apply the same age threshold as :meth:`cleanup_old_versions`
            (default seven days), measured from the start of this preview.

        error_if_tagged_old_versions: bool, default True
            If set to `True`, an exception will be raised if any tagged versions
            match the parameters. Otherwise, tagged versions will be ignored.

        delete_rate_limit: int, optional
            Retained for compatibility; ignored because explain does not delete files.

        versions: list[int], optional
            Explain cleanup only for the specified dataset versions.

        include_files: bool, default False
            If `True`, include candidate files in the explanation up to
            ``max_files`` entries. Aggregate stats always include all candidates.

        max_files: int, default 1000
            Maximum number of candidate files to include when ``include_files``
            is `True`.

        keep_one: KeepOne, optional
            Thinning interval and minimum age, as in :meth:`cleanup_old_versions`.
            Its age is independent of the expiration ``older_than`` argument.

        policy: CleanupPolicy, optional
            Ordered retention rules, as in :meth:`cleanup_old_versions`.
            Cannot be combined with ``older_than`` or ``keep_one``.
        """
        if policy is not None and (older_than is not None or keep_one is not None):
            raise ValueError("policy cannot be combined with older_than or keep_one")
        if (
            older_than is None
            and retain_versions is None
            and versions is None
            and keep_one is None
            and policy is None
        ):
            policy = CleanupPolicy()
        if max_files <= 0:
            raise ValueError("max_files must be positive")

        _check_cleanup_args(
            retain_versions=retain_versions,
            delete_rate_limit=delete_rate_limit,
            versions=versions,
        )
        return self._ds.explain_cleanup_old_versions(
            td_to_micros(older_than) if older_than is not None else None,
            retain_versions,
            delete_unverified,
            error_if_tagged_old_versions,
            delete_rate_limit,
            versions,
            include_files,
            max_files,
            (
                td_to_micros(keep_one.per_interval),
                td_to_micros(keep_one.older_than),
            )
            if keep_one is not None
            else None,
            _cleanup_policy_to_json(policy) if policy is not None else None,
            unverified_min_age,
        )

    def _prepare_scalar_index_request(
        self,
        column: Union[str, List[str]],
        index_type: Union[str, IndexConfig],
        kwargs: dict,
    ) -> tuple[str, str, str]:
        """Validate and normalize a scalar-index request for the native
        ``create_index`` call.
        """
        has_covering_option = "covering_columns" in kwargs or (
            isinstance(index_type, IndexConfig)
            and "covering_columns" in index_type.parameters
        )
        if has_covering_option and self._normalized_index_type(index_type) not in (
            "INVERTED",
            "FTS",
        ):
            raise ValueError("covering_columns requires an FTS index")

        if isinstance(column, str):
            column = [column]

        if len(column) > 1:
            raise NotImplementedError(
                "Scalar indices currently only support a single column"
            )

        column = column[0]
        lance_field = self._ds.lance_schema.field_case_insensitive(column)

        if isinstance(index_type, str):
            index_type = index_type.upper()
            if index_type not in [
                "BTREE",
                "BITMAP",
                "NGRAM",
                "ZONEMAP",
                "LABEL_LIST",
                "INVERTED",
                "FTS",
                "BLOOMFILTER",
                "RTREE",
                "MINHASHLSH",
                "FM",
            ]:
                raise NotImplementedError(
                    'Only "BTREE", "BITMAP", "NGRAM", "ZONEMAP", "LABEL_LIST", '
                    '"INVERTED", "BLOOMFILTER", "RTREE", "MINHASHLSH" or "FM" are '
                    f"supported for scalar columns.  Received {index_type}"
                )

            if lance_field is None:
                if index_type in ["INVERTED", "FTS"]:
                    # Rust resolves public FTS paths through intervening list layers.
                    return column, index_type, index_type
                raise KeyError(f"{column} not found in schema")

            field = lance_field.to_arrow()

            field_type = field.type
            field_meta = field.metadata
            if hasattr(field_type, "storage_type"):
                field_type = field_type.storage_type

            if index_type in ["BTREE", "BITMAP"]:
                # Dictionary columns (e.g. pandas categoricals) are indexed by
                # their values, so validate the value type.
                if pa.types.is_dictionary(field_type):
                    field_type = field_type.value_type
                if (
                    not pa.types.is_integer(field_type)
                    and not pa.types.is_floating(field_type)
                    and not pa.types.is_boolean(field_type)
                    and not pa.types.is_string(field_type)
                    and not pa.types.is_large_string(field_type)
                    and not pa.types.is_binary(field_type)
                    and not pa.types.is_large_binary(field_type)
                    and not pa.types.is_temporal(field_type)
                    and not pa.types.is_decimal(field_type)
                    and not pa.types.is_fixed_size_binary(field_type)
                ):
                    raise TypeError(
                        f"BTREE/BITMAP index column {column} must be int"
                        ", float, bool, str, large_str, binary, large_binary, "
                        "decimal, fixed-size-binary, or temporal"
                    )
            elif index_type == "LABEL_LIST":
                if not (
                    pa.types.is_list(field_type) or pa.types.is_large_list(field_type)
                ):
                    raise TypeError(
                        f"LABEL_LIST index column {column} must be a list or large list"
                    )
            elif index_type == "NGRAM":
                if not pa.types.is_string(field_type) and not pa.types.is_large_string(
                    field_type
                ):
                    raise TypeError(f"NGRAM index column {column} must be a string")
            elif index_type in ["INVERTED", "FTS"]:
                value_type = field_type
                while pa.types.is_list(value_type) or pa.types.is_large_list(
                    value_type
                ):
                    value_type = value_type.value_type
                if (
                    not pa.types.is_string(value_type)
                    and not pa.types.is_large_string(value_type)
                    and not (
                        pa.types.is_large_binary(value_type)
                        and (field_meta or {}).get(b"ARROW:extension:name")
                        == b"lance.json"
                    )
                ):
                    raise TypeError(
                        f"INVERTED index column {column} must be string, large string"
                        f" or list of strings, or json, but got {value_type}"
                    )

            return column, index_type, index_type
        elif isinstance(index_type, IndexConfig):
            logical_index_type = index_type.index_type.upper()
            if lance_field is None and logical_index_type not in ["INVERTED", "FTS"]:
                raise KeyError(f"{column} not found in schema")
            parameters = dict(index_type.parameters)
            if logical_index_type in ["INVERTED", "FTS"]:
                # The native call reads only the config, so explicit options
                # must be written into it to take precedence, as they do with a
                # string index type.
                for key in _FTS_INDEX_OPTIONS:
                    if key in kwargs and (
                        kwargs[key] is not None or key in _FTS_OPTIONS_WITH_NONE
                    ):
                        parameters[key] = kwargs[key]
            config = json.dumps(parameters)
            kwargs["config"] = indices.IndexConfig(index_type.index_type, config)
            return column, "scalar", logical_index_type
        else:
            raise Exception("index_type must be str or IndexConfig")

    @staticmethod
    def _normalized_index_type(
        index_type: Union[str, IndexConfig],
    ) -> str:
        if isinstance(index_type, IndexConfig):
            index_type = index_type.index_type
        return index_type.upper()

    @classmethod
    def _is_segment_native_scalar_index_type(
        cls,
        index_type: Union[str, IndexConfig],
    ) -> bool:
        return cls._normalized_index_type(index_type) in {
            "BTREE",
            "BITMAP",
            "INVERTED",
            "FTS",
            "NGRAM",
            "RTREE",
            "ZONEMAP",
            "BLOOMFILTER",
            "LABEL_LIST",
            "MINHASHLSH",
            "FM",
        }

    def create_scalar_index(
        self,
        column: str,
        index_type: Union[
            Literal["BTREE"],
            Literal["BITMAP"],
            Literal["LABEL_LIST"],
            Literal["INVERTED"],
            Literal["FTS"],
            Literal["NGRAM"],
            Literal["ZONEMAP"],
            Literal["BLOOMFILTER"],
            Literal["RTREE"],
            Literal["MINHASHLSH"],
            Literal["FM"],
            IndexConfig,
        ],
        name: Optional[str] = None,
        *,
        replace: bool = True,
        train: bool = True,
        fragment_ids: Optional[List[int]] = None,
        index_uuid: Optional[str] = None,
        base_id: Optional[int] = None,
        column_group_id: Optional[int] = AUTO_COLUMN_GROUP_OWNER,
        progress_callback: Optional[Callable[[IndexProgress], None]] = None,
        format_version: Optional[Union[int, str]] = None,
        document_granularity: Optional[DocumentGranularity] = None,
        covering_columns: Optional[list[str]] = None,
        commit_message: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        """Create a scalar index on a column.

        Scalar indices, like vector indices, can be used to speed up scans.  A scalar
        index can speed up scans that contain filter expressions on the indexed column.
        For example, the following scan will be faster if the column ``my_col`` has
        a scalar index:

        .. code-block:: python

            import lance

            dataset = lance.dataset("/tmp/images.lance")
            my_table = dataset.scanner(filter="my_col != 7").to_table()

        Vector search with pre-filers can also benefit from scalar indices. For example,

        .. code-block:: python

            import lance

            dataset = lance.dataset("/tmp/images.lance")
            my_table = dataset.scanner(
                nearest=dict(
                   column="vector",
                   q=[1, 2, 3, 4],
                   k=10,
                ),
                filter="my_col != 7",
                prefilter=True
            )


        Lance supports the following scalar index types:

        * ``BTREE``. The most common type is ``BTREE``. This index is inspired
          by the btree data structure although only the first few layers of the btree
          are cached in memory.  It will
          perform well on columns with a large number of unique values and few rows per
          value.
        * ``BITMAP``. This index stores a bitmap for each unique value in the column.
          This index is useful for columns with a small number of unique values and
          many rows per value.
        * ``LABEL_LIST``. A special index that is used to index list
          columns whose values have small cardinality.  For example, a column that
          contains lists of tags (e.g. ``["tag1", "tag2", "tag3"]``) can be indexed
          with a ``LABEL_LIST`` index. This index can speed up list membership
          filters such as ``array_has_any``, ``array_has_all``, and
          ``array_has`` / ``array_contains``.
        * ``NGRAM``. A special index that is used to index string columns. This index
          creates a bitmap for each ngram in the string.  By default we use trigrams.
          This index can currently speed up queries using the ``contains`` function
          in filters.
        * ``ZONEMAP``. This inexact index breaks the column into fixed-size chunks
          called zones and stores summary statistics for each zone (min, max,
          null_count, nan_count, fragment_id, local_row_offset). It's very small but
          only effective if the column is at least approximately in sorted order.
        * ``INVERTED`` (alias: ``FTS``). It is used to index document columns. This
          index can conduct full-text searches. For example, a column that contains any
          word
          of query string "hello world". The results will be ranked by BM25.
        * ``BLOOMFILTER``. This inexact index uses a bloom filter.  It is small
             but can only handle filters with equals and not equals and may require
             more I/O than a btree or bitmap index.
        * ``FM``. An FM-index for substring search. It answers ``contains``
          filters exactly, including single-character patterns.

        Index training sorts can spill to disk under memory pressure.
        ``LANCE_MEM_POOL_SIZE`` configures this pool in bytes; it is not a limit
        on the process's total memory usage. Spilling still requires memory for
        individual input batches and for sorting and merging them, so large
        batches or a small pool can cause memory reservation failures.

        Setting ``LANCE_BYPASS_SPILLING`` to any value (including ``0`` or
        ``false``) bypasses the bounded memory pool for these sorts. Sorting then
        stays in memory, ignoring ``LANCE_MEM_POOL_SIZE``. This can avoid pool
        reservation failures but increases memory use and can exhaust system
        memory; use it only when the sort fits in available memory. The historical
        SortExec allocation issues in
        https://github.com/apache/datafusion/issues/10073 were fixed upstream by
        https://github.com/apache/datafusion/pull/14644; that fix does not remove
        the batch-size and memory-pool constraints above.

        **Experimental API**

        Parameters
        ----------
        column : str
            The column to be indexed.  Must be a boolean, integer, float,
            string, binary, decimal, fixed-size-binary, or
            supported temporal column.
        index_type : str
            The type of the index.  One of ``"BTREE"``, ``"BITMAP"``,
            ``"LABEL_LIST"``, ``"NGRAM"``, ``"ZONEMAP"``, ``"INVERTED"``,
            ``"FTS"``, ``"BLOOMFILTER"``, ``"RTREE"``, ``"MINHASHLSH"``, ``"FM"``.
        name : str, optional
            The index name. If not provided, it will be generated from the
            column name.
        replace : bool, default True
            Replace the existing index if it exists.
        train : bool, default True
            If True, the index will be trained on the data to determine optimal
            structure. If False, an empty index will be created that can be
            populated later.
        fragment_ids : List[int], optional
            Use :meth:`create_index_uncommitted` to build an index over a
            fragment subset.
        index_uuid : str, optional
            A UUID to use for the index written by this call. If omitted,
            Lance generates one.
        base_id : int, optional
            Registered base on which to write the index files. The index
            metadata records the same ``base_id``. ``None`` keeps the default
            root placement.

            On a column-group dataset this is explicit placement, independent
            of ownership: a build pinned to a base is owned by the single group
            covering its complete dependency set (key, covering and plugin
            dependencies), and the base may be the group's data base (co-located)
            or another registered ``is_dataset_root=false`` base (an explicit
            fast base). A build spanning groups or containing an ungrouped
            dependency stays root/global. A ``true`` (``is_dataset_root=true``)
            base is rejected as an index target.
        column_group_id : int, optional
            Explicit ownership on a column-group dataset. Omitted (the default,
            ``lance.AUTO_COLUMN_GROUP_OWNER``): automatic ownership as described
            for ``base_id``. ``None``: force root/global ownership even when a
            single group covers the dependencies and the build is pinned to a
            base. A group id: require that group to own the index; the complete
            dependency set must belong to it, and the placement must be legal
            for the group (a non-root group's index needs a registered
            ``is_dataset_root=false`` base; a root group may stay at the root).
            A plain (un-grouped) table keeps root/global ownership and rejects
            an explicit group id.
        progress_callback : callable, optional
            A callback that receives :class:`lance.progress.IndexProgress` events while
            the index is being built.
        commit_message : str, optional
            Optional commit message to store with the transaction metadata.
            Cannot be used with ``fragment_ids``.
        format_version: int or str, optional
            This is for the ``INVERTED`` / ``FTS`` index. Explicit on-disk FTS
            format version to write when creating a new index. Accepts ``1``,
            ``2``, ``3``, ``"v1"``, ``"v2"``, or ``"v3"``.
            If unset, Lance uses ``LANCE_FTS_FORMAT_VERSION`` when present and
            otherwise writes v2 for text analysis with ``block_size=128`` and
            v3 for code analysis or ``block_size=256``.

        num_segments: int, optional
            This is for ``index_type="FM"``. Split the fragments, in order, into
            at most this many segments, each an independent FM-index. There are
            never more segments than fragments. ``create_index_uncommitted``
            ignores it and always writes one segment.

        covering_columns: list of str, optional
            Top-level columns to store alongside a row-level FTS index. A search
            that projects these columns can read them from the index. For example,
            use ``covering_columns=["id", "tenant"]`` to carry both fields.
            The default and an empty list create an ordinary FTS index.
        document_granularity: DocumentGranularity, optional
            This is for the ``INVERTED`` / ``FTS`` index. ``ROW`` treats all
            selected text in one dataset row as one document. ``LIST_ELEMENT``
            treats each element of the deepest list on ``column`` as one document.
            If unset, uses the ``document_granularity`` parameter of an
            ``IndexConfig``, or ``ROW`` when there is none. Like this option,
            the other ``INVERTED`` options below, and ``format_version``,
            override the parameters of an ``IndexConfig``.

        with_position: bool, default False
            This is for the ``INVERTED`` index. If True, the index will store the
            positions of the words in the document, so that you can conduct phrase
            query. This will significantly increase the index size.
            It won't impact the performance of non-phrase queries even if it is set to
            True.
            This option is not supported with the ``ngram`` tokenizer when creating
            a new index.
        block_size: int, default 128
            This is for the ``INVERTED`` index. Number of documents per compressed
            posting block. Must be one of ``128`` or ``256``.
            ``block_size=256`` is experimental and may introduce breaking changes.
            Use ``128`` when stable compatibility with the legacy posting layout is
            required.
        memory_limit: int, optional
            This is for the ``INVERTED`` index. Total build-time memory limit in MiB.
            If set, Lance divides this budget evenly across the workers. If unset,
            the default will be 2 GiB per worker. This parameter is only used for the
            current build and is not persisted with the index.

            A larger memory limit will create an index with fewer shards which will
            be easier to search so this is a trade-off between build resources and
            search cost.
        num_workers: int, optional
            This is for the ``INVERTED`` index. Number of workers to use for
            the current build. The effective worker count is clamped to
            ``[1, num_compute_cpus]``. If unset, Lance uses ``num_compute_cpus``
            workers unless ``LANCE_FTS_NUM_SHARDS`` is set. This parameter is
            only used for the current build and is not persisted with the index.
        base_tokenizer: str, default "simple"
            This is for the ``INVERTED`` index. The base tokenizer to use. The
            value can be:
            * "simple": splits tokens on whitespace and punctuation.
            * "whitespace": splits tokens on whitespace.
            * "raw": no tokenization.
            * "ngram": produces character N-grams for substring search.
            * "icu": ICU dictionary-based Unicode word segmentation.
            * "icu/split": ICU segmentation with simple-style delimiter splitting.
            * "code": splits code-like text. Requires FTS format v3 and enables
              the code analyzer options below.
        language: str, default "English"
            This is for the ``INVERTED`` index. The language for stemming
            and stop words. This is only used when `stem` or `remove_stop_words` is true
        max_token_length: Optional[int], default 40
            This is for the ``INVERTED`` index. The exclusive token length limit
            in UTF-8 bytes, not characters. Tokens of this length or longer are
            removed. For example, the default removes both 40 ASCII characters
            and 20 repetitions of ``é`` (40 UTF-8 bytes). Set to ``None`` to
            disable the limit.
        lower_case: bool, default True
            This is for the ``INVERTED`` index. If True, the index will convert all
            text to lowercase.
        stem: bool, default True (False for the "ngram" tokenizer)
            This is for the ``INVERTED`` index. If True, the index will stem the
            tokens.
        remove_stop_words: bool, default True (False for the "ngram" tokenizer)
            This is for the ``INVERTED`` index. If True, the index will remove
            stop words.
        custom_stop_words: Optional[List[str]], default None
            This is for the ``INVERTED`` index, only used when `remove_stop_words` is
            true.
            Users can specify their customised stop words, if none, the built-in stop
            words for the specified language will be used.
        ascii_folding: bool, default True
            This is for the ``INVERTED`` index. If True, the index will convert
            non-ascii characters to ascii characters if possible.
            This would remove accents like "é" -> "e".
        analyzer: str, optional
            This is for the ``INVERTED`` index. Selects an analyzer profile:
            ``"text"`` (the default) or ``"code"``. The ``"code"`` profile sets
            ``base_tokenizer="code"`` and applies code-oriented defaults:
            ``split_identifiers=False``, ``split_on_numerics=True``,
            ``preserve_original=True``, ``stem=False``, and
            ``remove_stop_words=False``. If unset, the profile is inferred from
            ``base_tokenizer="code"``. Explicit values override the profile defaults.
            Tokenizer options set to ``None`` use these defaults, except
            ``max_token_length=None``, which disables the length limit.
            Code analysis requires FTS format v3.
        split_identifiers: bool, default False
            This is for the ``INVERTED`` index with the code analyzer. If True,
            identifiers such as ``getUserName`` are split into subwords
            (``get``, ``User``, ``Name``) so each subword is searchable. Plural
            acronyms such as ``URLs`` in ``parseURLs`` produce both ``URLs`` and
            ``URL`` at the same position. When False, an identifier is only
            indexed as a whole, so ``getUserName``
            is not matched by ``user``.
        split_on_numerics: bool, default False (True for the "code" analyzer)
            This is for the ``INVERTED`` index with the code analyzer. If True,
            identifier subwords are split at letter/number boundaries, for
            example ``value42`` into ``value`` and ``42``. Only takes effect
            when ``split_identifiers=True``.
        preserve_original: bool, default False (True for the "code" analyzer)
            This is for the ``INVERTED`` index with the code analyzer. If True,
            the complete identifier is indexed in addition to its subwords.
            Only takes effect when ``split_identifiers=True``.
        index_operators: bool, default False
            This is for the ``INVERTED`` index with the code analyzer. If True,
            code operators such as ``::``, ``->``, and ``!=`` are indexed.
            Other punctuation is still dropped.
        commit_message : str, optional
            Optional commit message to store with the transaction metadata.
            Cannot be used with ``fragment_ids``.

        Examples
        --------

        .. code-block:: python

            import lance

            dataset = lance.dataset("/tmp/images.lance")
            dataset.create_scalar_index(
                "category",
                "BTREE",
            )

        Scalar indices can only speed up scans for basic filters using
        equality, comparison, range (e.g. ``my_col BETWEEN 0 AND 100``), and set
        membership (e.g. `my_col IN (0, 1, 2)`)

        Scalar indices can be used if the filter contains multiple indexed columns and
        the filter criteria are AND'd or OR'd together
        (e.g. ``my_col < 0 AND other_col> 100``)

        Scalar indices may be used if the filter contains non-indexed columns but,
        depending on the structure of the filter, they may not be usable.  For example,
        if the column ``not_indexed`` does not have a scalar index then the filter
        ``my_col = 0 OR not_indexed = 1`` will not be able to use any scalar index on
        ``my_col``.

        To determine if a scan is making use of a scalar index you can use
        ``explain_plan`` to look at the query plan that lance has created.  Queries
        that use scalar indices will either have a ``ScalarIndexQuery`` relation or a
        ``MaterializeIndex`` operator.

        """
        if document_granularity is not None:
            if not isinstance(document_granularity, DocumentGranularity):
                raise TypeError(
                    "document_granularity must be a lance.query.DocumentGranularity"
                )
            kwargs["document_granularity"] = document_granularity.value
        if covering_columns is not None:
            kwargs["covering_columns"] = covering_columns
        # Set before the request is prepared so that it also overrides the
        # parameters of an IndexConfig.
        if format_version is not None:
            kwargs["format_version"] = format_version
        column, index_type, logical_index_type = self._prepare_scalar_index_request(
            column, index_type, kwargs
        )

        if fragment_ids is not None and commit_message is not None:
            raise ValueError(
                "commit_message cannot be set when fragment_ids is provided because "
                "fragment-level index builds are uncommitted; pass commit_message to "
                "commit_existing_index_segments instead."
            )
        if fragment_ids is not None and self._is_segment_native_scalar_index_type(
            logical_index_type
        ):
            raise ValueError(
                f"{logical_index_type} distributed indexing uses "
                "create_index_uncommitted(..., "
                f'index_type="{logical_index_type}", fragment_ids=...)'
            )
        # Add fragment_ids and index_uuid to kwargs if provided
        if fragment_ids is not None:
            kwargs["fragment_ids"] = fragment_ids
        if index_uuid is not None:
            kwargs["index_uuid"] = index_uuid
        if progress_callback is not None:
            kwargs["progress_callback"] = progress_callback
        self._ds.create_index(
            [column],
            index_type,
            name,
            replace,
            train,
            None,
            kwargs,
            commit_message=commit_message,
            base_id=base_id,
            **_index_owner_kwargs(column_group_id),
        )

    def _create_index_impl(
        self,
        column: Union[str, List[str]],
        index_type: str,
        name: Optional[str] = None,
        metric: str = "L2",
        replace: bool = False,
        num_partitions: Optional[int] = None,
        ivf_centroids: Optional[
            Union[np.ndarray, pa.FixedSizeListArray, pa.FixedShapeTensorArray]
        ] = None,
        pq_codebook: Optional[
            Union[np.ndarray, pa.FixedSizeListArray, pa.FixedShapeTensorArray]
        ] = None,
        num_sub_vectors: Optional[int] = None,
        accelerator: Optional[Union[str, "torch.Device"]] = None,
        index_cache_size: Optional[int] = None,
        shuffle_partition_batches: Optional[int] = None,
        shuffle_partition_concurrency: Optional[int] = None,
        ivf_centroids_file: Optional[str] = None,
        precomputed_partition_dataset: Optional[str] = None,
        storage_options: Optional[Dict[str, str]] = None,
        filter_nan: bool = True,
        train: bool = True,
        fragment_ids: Optional[List[int]] = None,
        index_uuid: Optional[str] = None,
        *,
        target_partition_size: Optional[int] = None,
        streaming_sample_rate: Optional[int] = None,
        streaming_coreset_rate: Optional[int] = None,
        streaming_refine_passes: Optional[int] = None,
        kmeans_algorithm: Optional[str] = None,
        skip_transpose: bool = False,
        rabitq_model: Optional[str] = None,
        require_commit: bool = True,
        commit_message: Optional[str] = None,
        base_id: Optional[int] = None,
        column_group_id: Optional[int] = AUTO_COLUMN_GROUP_OWNER,
        **kwargs,
    ) -> Index:
        if not require_commit and fragment_ids is None:
            raise ValueError(
                "create_index_uncommitted requires fragment_ids "
                "for distributed index build"
            )
        if not require_commit and commit_message is not None:
            raise ValueError(
                "commit_message cannot be set on create_index_uncommitted; "
                "pass commit_message to commit_existing_index_segments instead."
            )
        if fragment_ids is not None and commit_message is not None:
            raise ValueError(
                "commit_message cannot be set when fragment_ids is provided because "
                "fragment-level index builds are uncommitted; pass commit_message to "
                "commit_existing_index_segments instead."
            )

        # Only support building index for 1 column from the API aspect, however
        # the internal implementation might support building multi-column index later.
        if isinstance(column, str):
            column = [column]

        index_type = index_type.upper()
        use_cuvs = index_type == "IVF_PQ" and is_cuvs_accelerator(accelerator)
        if use_cuvs:
            if fragment_ids is not None:
                raise ValueError("accelerator='cuvs' requires a whole-dataset build")
            if not train:
                raise ValueError("accelerator='cuvs' requires train=True")
            index_file_version = kwargs.get("index_file_version", "V3")
            if (
                not isinstance(index_file_version, str)
                or index_file_version.lower() != "v3"
            ):
                raise ValueError("accelerator='cuvs' requires index_file_version='V3'")
            if kwargs.get("retrain"):
                raise ValueError("accelerator='cuvs' requires retrain=False")
            if (
                any(
                    value is not None
                    for value in (
                        ivf_centroids,
                        ivf_centroids_file,
                        pq_codebook,
                        precomputed_partition_dataset,
                    )
                )
                or any(
                    key in kwargs
                    for key in (
                        "precomputed_partitions_file",
                        "precomputed_shuffle_buffers",
                        "precomputed_shuffle_buffers_path",
                    )
                )
                or kwargs.get("precomputed_partition_artifact_uri") is not None
            ):
                raise ValueError(
                    "accelerator='cuvs' cannot be combined with precomputed inputs"
                )
            if len(column) != 1:
                raise ValueError("accelerator='cuvs' requires a single vector column")
            if num_sub_vectors is None or num_sub_vectors <= 0:
                raise ValueError("accelerator='cuvs' requires positive num_sub_vectors")
            if target_partition_size is not None and target_partition_size <= 0:
                raise ValueError("target_partition_size must be greater than zero")

        # validate args
        for c in column:
            lance_field = self._ds.lance_schema.field_case_insensitive(c)
            if lance_field is None:
                raise KeyError(f"{c} not found in schema")
            field = lance_field.to_arrow()
            if pa.types.is_fixed_size_list(field.type):
                dimension = field.type.list_size
            elif pa.types.is_list(field.type) and pa.types.is_fixed_size_list(
                field.type.value_type
            ):
                dimension = field.type.value_type.list_size
            elif (
                isinstance(field.type, pa.FixedShapeTensorType)
                and len(field.type.shape) == 1
            ):
                dimension = field.type.shape[0]
            else:
                raise TypeError(
                    f"Vector column {c} must be FixedSizeListArray "
                    f"1-dimensional FixedShapeTensorArray, got {field.type}"
                )

            if num_sub_vectors is not None and dimension % num_sub_vectors != 0:
                raise ValueError(
                    f"dimension ({dimension}) must be divisible by num_sub_vectors"
                    f" ({num_sub_vectors})"
                )

        if index_cache_size is not None:
            # The parameter has never reached Rust: index building does not use
            # the index cache, and the cache is sized on the dataset or session.
            warnings.warn(
                "The 'index_cache_size' parameter of create_index is ignored. "
                "The index cache is sized on the dataset, via "
                "lance.dataset(..., index_cache_size_bytes=...) or a Session.",
                DeprecationWarning,
                stacklevel=3,
            )

        if not isinstance(metric, str) or metric.lower() not in [
            "l2",
            "cosine",
            "euclidean",
            "dot",
            "hamming",
        ]:
            raise ValueError(f"Metric {metric} not supported.")

        kwargs["metric_type"] = metric

        valid_index_types = [
            "IVF_FLAT",
            "IVF_PQ",
            "IVF_SQ",
            "IVF_HNSW_FLAT",
            "IVF_HNSW_PQ",
            "IVF_HNSW_SQ",
            "IVF_HNSW_RQ",
            "IVF_RQ",
        ]
        if index_type not in valid_index_types:
            raise NotImplementedError(
                f"Only {valid_index_types} index types supported. Got {index_type}"
            )

        # Accelerated builds train in Python before reaching Rust's build path.
        for c in column:
            self._ds.validate_vector_index(c, index_type, metric)

        # Handle timing for various parts of accelerated builds
        timers = {}
        if accelerator is not None and index_type != "IVF_PQ":
            LOGGER.warning(
                "Index type %s does not support GPU acceleration; falling back to CPU",
                index_type,
            )
            accelerator = None

        # IMPORTANT: Distributed indexing is CPU-only. Enforce single-node when
        # accelerator or torch-related paths are detected.
        torch_detected = False
        try:
            if accelerator is not None:
                torch_detected = not use_cuvs
            else:
                impl = kwargs.get("implementation")
                use_torch_flag = kwargs.get("use_torch") is True
                one_pass_flag = kwargs.get("one_pass_ivfpq") is True
                torch_centroids = _check_for_torch(ivf_centroids)
                torch_codebook = _check_for_torch(pq_codebook)
                if (
                    (isinstance(impl, str) and impl.lower() == "torch")
                    or use_torch_flag
                    or one_pass_flag
                    or torch_centroids
                    or torch_codebook
                ):
                    torch_detected = True
        except Exception:
            # Be conservative: if detection fails, do not modify behavior
            pass

        if torch_detected:
            if require_commit:
                if fragment_ids is not None or index_uuid is not None:
                    LOGGER.info(
                        "Torch detected; "
                        "enforce single-node indexing (distributed is CPU-only)."
                    )
                fragment_ids = None
                index_uuid = None
            else:
                if index_uuid is not None:
                    LOGGER.info(
                        "Torch detected; "
                        "enforce single-node indexing (distributed is CPU-only)."
                    )
                index_uuid = None

        if index_type.startswith("IVF"):
            if (ivf_centroids is not None) and (ivf_centroids_file is not None):
                raise ValueError(
                    "ivf_centroids and ivf_centroids_file"
                    " cannot be provided at the same time"
                )
            if ivf_centroids_file is not None:
                from pyarrow.fs import FileSystem

                fs, path = FileSystem.from_uri(ivf_centroids_file)
                with fs.open_input_file(path) as f:
                    ivf_centroids = np.load(f)

            if isinstance(num_partitions, float):
                warnings.warn("num_partitions is float, converting to int")
                num_partitions = int(num_partitions)
            elif num_partitions is not None and not isinstance(num_partitions, int):
                raise TypeError(
                    f"num_partitions must be int, got {type(num_partitions)}"
                )

            if (
                ivf_centroids is not None
                and _check_for_numpy(ivf_centroids)
                and isinstance(ivf_centroids, np.ndarray)
            ):
                if len(ivf_centroids.shape) != 2:
                    raise ValueError(
                        f"Ivf centroids must be 2D array: (clusters, dim), "
                        f"got {ivf_centroids.shape}"
                    )
                if ivf_centroids.shape[0] == 0:
                    # Zero partitions panics in the Rust residual step.
                    raise ValueError(
                        "Ivf centroids must have at least one cluster, "
                        f"got {ivf_centroids.shape}"
                    )
                if (
                    num_partitions is not None
                    and ivf_centroids.shape[0] != num_partitions
                ):
                    raise ValueError(
                        f"Ivf centroids has {ivf_centroids.shape[0]} clusters, "
                        f"but num_partitions={num_partitions}"
                    )
                is_hamming = metric.lower() == "hamming"
                allowed_dtypes = (
                    (np.float16, np.float32, np.float64, np.uint8)
                    if is_hamming
                    else (np.float16, np.float32, np.float64)
                )
                if ivf_centroids.dtype not in allowed_dtypes:
                    expected = "floating or uint8" if is_hamming else "floating"
                    raise TypeError(
                        f"IVF centroids must be {expected} number, "
                        f"got {ivf_centroids.dtype}"
                    )

        if "PQ" in index_type and num_sub_vectors is None:
            raise ValueError(
                "num_partitions and num_sub_vectors are required for IVF_PQ"
            )

        if (
            accelerator is not None
            and not use_cuvs
            and ivf_centroids is not None
            and pq_codebook is not None
        ):
            LOGGER.info(
                "IVF centroids and PQ codebook are provided; "
                "skipping accelerated training."
            )
            accelerator = None

        if accelerator is not None and num_partitions is None and ivf_centroids is None:
            num_partitions = _target_partition_size_to_num_partitions(
                self.count_rows(), target_partition_size
            )
        if accelerator is not None and not use_cuvs:
            from .vector import (
                one_pass_assign_ivf_pq_on_accelerator,
                one_pass_train_ivf_pq_on_accelerator,
            )

            LOGGER.info("Doing one-pass ivfpq accelerated computations")
            timers["ivf+pq_train:start"] = time.time()
            (
                ivf_centroids,
                ivf_kmeans,
                pq_codebook,
                pq_kmeans_list,
            ) = one_pass_train_ivf_pq_on_accelerator(
                self,
                column[0],
                num_partitions,
                metric,
                accelerator,
                num_sub_vectors=num_sub_vectors,
                batch_size=20480,
                filter_nan=filter_nan,
                ivf_centroids=ivf_centroids,
            )
            timers["ivf+pq_train:end"] = time.time()
            ivfpq_train_time = timers["ivf+pq_train:end"] - timers["ivf+pq_train:start"]
            LOGGER.info("ivf+pq training time: %ss", ivfpq_train_time)
            if fragment_ids is None:
                timers["ivf+pq_assign:start"] = time.time()
                shuffle_output_dir, shuffle_buffers = (
                    one_pass_assign_ivf_pq_on_accelerator(
                        self,
                        column[0],
                        metric,
                        accelerator,
                        ivf_kmeans,
                        pq_kmeans_list,
                        batch_size=20480,
                        filter_nan=filter_nan,
                    )
                )
                timers["ivf+pq_assign:end"] = time.time()
                ivfpq_assign_time = (
                    timers["ivf+pq_assign:end"] - timers["ivf+pq_assign:start"]
                )
                LOGGER.info("ivf+pq transform time: %ss", ivfpq_assign_time)

                kwargs["precomputed_shuffle_buffers"] = shuffle_buffers
                kwargs["precomputed_shuffle_buffers_path"] = os.path.join(
                    shuffle_output_dir, "data"
                )
        if index_type.startswith("IVF"):
            if num_partitions is not None:
                kwargs["num_partitions"] = num_partitions
            if target_partition_size is not None:
                kwargs["target_partition_size"] = target_partition_size
            if streaming_sample_rate is not None:
                kwargs["streaming_sample_rate"] = streaming_sample_rate
            if streaming_coreset_rate is not None:
                kwargs["streaming_coreset_rate"] = streaming_coreset_rate
            if streaming_refine_passes is not None:
                kwargs["streaming_refine_passes"] = streaming_refine_passes
            if kmeans_algorithm is not None:
                kwargs["kmeans_algorithm"] = kmeans_algorithm

            if (precomputed_partition_dataset is not None) and (ivf_centroids is None):
                raise ValueError(
                    "ivf_centroids must be provided when"
                    " precomputed_partition_dataset is provided"
                )
            if precomputed_partition_dataset is not None:
                LOGGER.info("Using provided precomputed partition dataset")
                precomputed_ds = LanceDataset(
                    precomputed_partition_dataset, storage_options=storage_options
                )
                if not (
                    "PQ" in index_type
                    and pq_codebook is None
                    and accelerator is not None
                    and "precomputed_partitions_file" in kwargs
                ):
                    # In this case, the precomputed partitions file would be used
                    # without being turned into a set of precomputed buffers, so it
                    # needs to have a very specific format
                    if len(precomputed_ds.get_fragments()) != 1:
                        raise ValueError(
                            "precomputed_partition_dataset must have only one fragment"
                        )
                    files = precomputed_ds.get_fragments()[0].data_files()
                    if len(files) != 1:
                        raise ValueError(
                            "precomputed_partition_dataset must have only one files"
                        )
                kwargs["precomputed_partitions_file"] = precomputed_partition_dataset

            if (ivf_centroids is None) and (pq_codebook is not None):
                raise ValueError(
                    "ivf_centroids must be specified when pq_codebook is provided"
                )

            if ivf_centroids is not None:
                # User provided IVF centroids
                if _check_for_numpy(ivf_centroids) and isinstance(
                    ivf_centroids, np.ndarray
                ):
                    dim = ivf_centroids.shape[1]
                    values = pa.array(ivf_centroids.reshape(-1))
                    ivf_centroids = pa.FixedSizeListArray.from_arrays(values, dim)
                kwargs["ivf_centroids"] = pa.RecordBatch.from_arrays(
                    [ivf_centroids], ["_ivf_centroids"]
                )

        if "PQ" in index_type:
            kwargs["num_sub_vectors"] = num_sub_vectors

            # Always attach PQ codebook if provided (global training invariant)
            if pq_codebook is not None:
                # User provided PQ codebook
                if _check_for_numpy(pq_codebook) and isinstance(
                    pq_codebook, np.ndarray
                ):
                    num_bits = kwargs.get("num_bits", 8)
                    expected_centroids = 2**num_bits
                    if (
                        len(pq_codebook.shape) != 3
                        or pq_codebook.shape[0] != num_sub_vectors
                        or pq_codebook.shape[1] != expected_centroids
                    ):
                        raise ValueError(
                            "PQ codebook must be 3D array: "
                            f"(sub_vectors, {expected_centroids}, dim) "
                            f"for num_bits={num_bits}, "
                            f"got {pq_codebook.shape}"
                        )
                    if pq_codebook.dtype not in [np.float16, np.float32, np.float64]:
                        raise TypeError(
                            "PQ codebook must be floating number"
                            + f"got {pq_codebook.dtype}"
                        )
                    values = pa.array(pq_codebook.reshape(-1))
                    pq_codebook = pa.FixedSizeListArray.from_arrays(
                        values, pq_codebook.shape[2]
                    )
                pq_codebook_batch = pa.RecordBatch.from_arrays(
                    [pq_codebook], ["_pq_codebook"]
                )
                kwargs["pq_codebook"] = pq_codebook_batch

        if shuffle_partition_batches is not None:
            kwargs["shuffle_partition_batches"] = shuffle_partition_batches
        if shuffle_partition_concurrency is not None:
            kwargs["shuffle_partition_concurrency"] = shuffle_partition_concurrency

        if skip_transpose:
            kwargs["skip_transpose"] = True

        if "merge_write_pipeline_depth" in kwargs:
            depth = kwargs["merge_write_pipeline_depth"]
            if isinstance(depth, bool):
                raise TypeError("merge_write_pipeline_depth must be an int, not bool")
            kwargs["merge_write_pipeline_depth"] = operator.index(depth)
            if kwargs["merge_write_pipeline_depth"] < 0:
                raise ValueError("merge_write_pipeline_depth must not be negative")

        if rabitq_model is not None:
            kwargs["rabitq_model"] = rabitq_model

        # Add fragment_ids and index_uuid to kwargs if provided for
        # distributed indexing
        if fragment_ids is not None:
            kwargs["fragment_ids"] = fragment_ids
        if index_uuid is not None:
            kwargs["index_uuid"] = index_uuid

        native_dataset = self._ds
        with (
            TemporaryDirectory(prefix="lance-cuvs-artifact-")
            if use_cuvs
            else nullcontext()
        ) as artifact_dir:
            if artifact_dir is not None:
                from .cuvs import build_vector_index_on_cuvs

                cuvs_batch_size = operator.index(
                    kwargs.pop("cuvs_batch_size", 128 * 1024)
                )
                if cuvs_batch_size <= 0:
                    raise ValueError("cuvs_batch_size must be greater than zero")
                cuvs_direct_io = kwargs.pop("cuvs_direct_io", False)
                if not isinstance(cuvs_direct_io, bool):
                    raise TypeError(
                        "cuvs_direct_io must be a bool, "
                        f"got {type(cuvs_direct_io).__name__}"
                    )
                dataset_uri = native_dataset.uri
                dataset_version = native_dataset.version()
                if storage_options is None:
                    storage_options = native_dataset.latest_storage_options()
                start = time.time()
                artifact_uri, ivf_centroids, pq_codebook = build_vector_index_on_cuvs(
                    dataset_uri,
                    column[0],
                    artifact_dir,
                    dataset_version=dataset_version,
                    dimension=dimension,
                    metric_type=metric,
                    num_partitions=num_partitions,
                    num_sub_vectors=num_sub_vectors,
                    sample_rate=kwargs.get("sample_rate", 256),
                    max_iters=kwargs.get("max_iters", 50),
                    num_bits=kwargs.get("num_bits", 8),
                    batch_size=cuvs_batch_size,
                    filter_nan=filter_nan,
                    storage_options=storage_options,
                    direct_io=cuvs_direct_io,
                )
                LOGGER.info("cuVS ivf+pq build time: %ss", time.time() - start)
                kwargs["precomputed_partition_artifact_uri"] = artifact_uri
                kwargs["ivf_centroids"] = pa.RecordBatch.from_arrays(
                    [ivf_centroids], ["_ivf_centroids"]
                )
                kwargs["pq_codebook"] = pa.RecordBatch.from_arrays(
                    [pq_codebook], ["_pq_codebook"]
                )
                kwargs["_expected_dataset_version"] = dataset_version
                # insert() replaces the native handle, leaving the old version intact.
                if self._ds is not native_dataset:
                    raise RuntimeError(
                        "The dataset changed during cuVS index preparation. "
                        "Retry create_index on the current dataset."
                    )

            timers["final_create_index:start"] = time.time()
            index = native_dataset.create_index(
                column,
                index_type,
                name,
                replace,
                train,
                storage_options,
                kwargs,
                commit_message=commit_message,
                base_id=base_id,
                **_index_owner_kwargs(column_group_id),
            )
        timers["final_create_index:end"] = time.time()
        final_create_index_time = (
            timers["final_create_index:end"] - timers["final_create_index:start"]
        )
        LOGGER.info("Final create_index rust time: %ss", final_create_index_time)
        # Save disk space
        if "precomputed_shuffle_buffers_path" in kwargs.keys() and os.path.exists(
            kwargs["precomputed_shuffle_buffers_path"]
        ):
            LOGGER.info(
                "Temporary shuffle buffers stored at %s, you may want to delete it.",
                kwargs["precomputed_shuffle_buffers_path"],
            )
        return index

    def create_index(
        self,
        column: Union[str, List[str]],
        index_type: str,
        name: Optional[str] = None,
        metric: str = "L2",
        replace: bool = False,
        num_partitions: Optional[int] = None,
        ivf_centroids: Optional[
            Union[np.ndarray, pa.FixedSizeListArray, pa.FixedShapeTensorArray]
        ] = None,
        pq_codebook: Optional[
            Union[np.ndarray, pa.FixedSizeListArray, pa.FixedShapeTensorArray]
        ] = None,
        num_sub_vectors: Optional[int] = None,
        accelerator: Optional[Union[str, "torch.Device"]] = None,
        index_cache_size: Optional[int] = None,
        shuffle_partition_batches: Optional[int] = None,
        shuffle_partition_concurrency: Optional[int] = None,
        # experimental parameters
        ivf_centroids_file: Optional[str] = None,
        precomputed_partition_dataset: Optional[str] = None,
        storage_options: Optional[Dict[str, str]] = None,
        filter_nan: bool = True,
        train: bool = True,
        # distributed indexing parameters
        fragment_ids: Optional[List[int]] = None,
        index_uuid: Optional[str] = None,
        *,
        target_partition_size: Optional[int] = None,
        streaming_sample_rate: Optional[int] = None,
        streaming_coreset_rate: Optional[int] = None,
        streaming_refine_passes: Optional[int] = None,
        kmeans_algorithm: Optional[str] = None,
        skip_transpose: bool = False,
        progress_callback: Optional[Callable[[IndexProgress], None]] = None,
        commit_message: Optional[str] = None,
        base_id: Optional[int] = None,
        column_group_id: Optional[int] = AUTO_COLUMN_GROUP_OWNER,
        **kwargs,
    ) -> LanceDataset:
        """Create index on column.

        **Experimental API**

        Parameters
        ----------
        column : str
            The column to be indexed.
        index_type : str
            The type of the index. Vector index types are ``"IVF_FLAT"``,
            ``"IVF_PQ"``, ``"IVF_SQ"``, ``"IVF_RQ"``, ``"IVF_HNSW_FLAT"``,
            ``"IVF_HNSW_PQ"``, ``"IVF_HNSW_SQ"``, and ``"IVF_HNSW_RQ"``.
            Int8 index builds support L2 with IVF_PQ/IVF_HNSW_PQ and L2 or dot with
            IVF_RQ/IVF_HNSW_RQ. UInt8 binary vectors support hamming with
            IVF_FLAT/IVF_HNSW_FLAT. Multivectors require cosine distance.
        name : str, optional
            The index name. If not provided, it will be generated from the
            column name.
        metric : str
            The distance metric type, i.e., "L2" (alias to "euclidean"), "cosine"
            or "dot" (dot product). Default is "L2".
        replace : bool
            Replace the existing index if it exists.
        num_partitions : int, optional
            The number of partitions of IVF (Inverted File Index).
            Deprecated. Use target_partition_size instead.
        ivf_centroids : optional
            It can be either :py:class:`np.ndarray`,
            :py:class:`pyarrow.FixedSizeListArray` or
            :py:class:`pyarrow.FixedShapeTensorArray`.
            A ``num_clusters x dimension`` array of existing K-mean centroids
            for IVF clustering. The row count determines the number of IVF
            partitions. If not provided, a new KMeans model will be trained.
        ivf_centroids_file : str, optional
            Path to a ``.npy`` file holding the same array as ``ivf_centroids``.
            Mutually exclusive with it. The file's row count sets the number of
            IVF partitions, so passing a ``num_partitions`` that disagrees with
            it is an error.
        pq_codebook : optional,
            It can be :py:class:`np.ndarray`, :py:class:`pyarrow.FixedSizeListArray`,
            or :py:class:`pyarrow.FixedShapeTensorArray`.
            A ``num_sub_vectors x (2 ^ num_bits) x
            (dimensions // num_sub_vectors)`` array of K-mean centroids for PQ
            codebook. ``num_bits`` defaults to 8.
            If not provided, a new PQ model will be trained.
        num_sub_vectors : int, optional
            The number of sub-vectors for PQ (Product Quantization).
        accelerator : str or ``torch.Device``, optional
            Use ``"cuda"`` (Nvidia GPU) or ``"mps"`` (Apple Silicon GPU) with
            PyTorch, or ``"cuvs"`` with the optional ``pylance-cuvs`` loader and
            a compatible backend. The cuVS path builds a whole-dataset V3
            ``IVF_PQ`` index from the current snapshot. It requires ``train=True``
            and trains its own centroids and codebook. If omitted, use the CPU.
        index_cache_size : int, optional
            Deprecated and ignored. Index building does not read the index cache;
            size it on the dataset with
            ``lance.dataset(..., index_cache_size_bytes=...)`` or on a ``Session``.
        shuffle_partition_batches : int, optional
            The number of batches, using the row group size of the dataset, to include
            in each shuffle partition. Default value is 10240.

            Assuming the row group size is 1024, each shuffle partition will hold
            10240 * 1024 = 10,485,760 rows. By making this value smaller, this shuffle
            will consume less memory but will take longer to complete, and vice versa.
        shuffle_partition_concurrency : int, optional
            The number of shuffle partitions to process concurrently. Default value is 2

            By making this value smaller, this shuffle will consume less memory but will
            take longer to complete, and vice versa.
        storage_options : optional, dict
            Extra options that make sense for a particular storage connection. This is
            used to store connection parameters like credentials, endpoint, etc.
        filter_nan: bool
            Defaults to True. False is UNSAFE, and will cause a crash if any null/nan
            values are present (and otherwise will not). Disables the null filter used
            for nullable columns. Obtains a small speed boost.
        train : bool, default True
            If True, the index will be trained on the data (e.g., compute IVF
            centroids, PQ codebooks). If False, an empty index structure will be
            created without training, which can be populated later.
        fragment_ids : List[int], optional
            If provided, the index will be created only on the specified fragments.
            This enables distributed/fragment-level indexing. When provided, the
            method creates one segment but does not commit the index
            to the dataset. The returned metadata can be passed to
            ``merge_existing_index_segments(...)`` if grouping is needed and then
            committed with ``commit_existing_index_segments(...)``.

            Vector segments support both shared and independent model scopes. If
            the caller provides the same IVF centroids, and for IVF_PQ the same
            PQ codebook, to each worker, the resulting segments share model
            semantics and are suitable for workflows that physically merge
            compatible segments. If those artifacts are omitted, each segment can
            train its own IVF/PQ model for its assigned fragments. Such segments
            can be committed together and are queried independently by segment
            UUID; partition ids are interpreted within each segment's own model.
            Keep independently trained segments as separate physical segments
            unless the merge workflow can preserve or reconcile the model state.
        index_uuid : str, optional
            A UUID to use for the segment written by this call.
            If not provided, a new UUID will be generated.
        base_id : int, optional
            Registered base on which to write the index files and record
            ``base_id`` in the index metadata. ``None`` keeps the default root
            placement.

            On a column-group dataset this is explicit placement, independent
            of ownership: a build pinned to a base is owned by the single group
            covering its complete dependency set (key, covering and plugin
            dependencies), and the base may be the group's data base (co-located)
            or another registered ``is_dataset_root=false`` base (an explicit
            fast base). A build spanning groups or containing an ungrouped
            dependency stays root/global. A ``true`` (``is_dataset_root=true``)
            base is rejected as an index target.
        column_group_id : int, optional
            Explicit ownership on a column-group dataset. Omitted (the default,
            ``lance.AUTO_COLUMN_GROUP_OWNER``): automatic ownership as described
            for ``base_id``. ``None``: force root/global ownership even when a
            single group covers the dependencies and the build is pinned to a
            base. A group id: require that group to own the index; the complete
            dependency set must belong to it, and the placement must be legal
            for the group (a non-root group's index needs a registered
            ``is_dataset_root=false`` base; a root group may stay at the root).
            A plain (un-grouped) table keeps root/global ownership and rejects
            an explicit group id. For a group-owned index, ``base_id=None``
            places it on the group's data base; pass another registered
            ``is_dataset_root=false`` base for explicit fast placement.
        progress_callback : callable, optional
            A callback that receives :class:`lance.progress.IndexProgress` events while
            the index is being built.
        commit_message : str, optional
            Optional commit message to store with the transaction metadata.
            Cannot be used with ``fragment_ids``.
        target_partition_size: int, optional
            The target partition size. If set, the number of partitions will be computed
            based on the target partition size.
            Otherwise, the target partition size will be set by index type.
        streaming_sample_rate : int, optional
            If set below ``sample_rate``, IVF kmeans trains incrementally and samples
            at most ``num_partitions * streaming_sample_rate`` vectors per step. For
            ``num_partitions > 256``, chunks are compressed into a weighted coreset
            and final centroids are trained with weighted hierarchical kmeans.
        streaming_coreset_rate : int, optional
            If set, controls the final weighted coreset budget independently from
            ``streaming_sample_rate``. The budget is
            ``num_partitions * streaming_coreset_rate``.
        streaming_refine_passes : int, optional
            Number of extra streaming Lloyd refinement passes to run after streaming
            coreset training. Each pass loads at most
            ``num_partitions * streaming_sample_rate`` raw vectors at a time.
        kmeans_algorithm : str, optional
            The clustering that trains IVF centroids and PQ codebooks:
            ``"lloyd"`` (the default) or ``"emeans"``. e-means supports only
            ``l2`` and ``cosine``; other metrics are rejected, even with
            ``ivf_centroids``. It ignores ``max_iters``. IVF uses it at each
            node of hierarchical k-means, when more than 256 partitions are
            trained from a sample; streaming training and retraining from
            ``ivf_centroids`` always run Lloyd. PQ uses it for codebooks trained
            from scratch on at least 16 rows per code.
        kwargs :
            Parameters passed to the index building process.

        ``IVF_SQ`` and ``IVF_HNSW_SQ`` use 8-bit scalar quantization (SQ).
        The ``sample_rate`` option (default 256) controls both IVF and SQ
        training. Set ``sq_sample_rate`` to a positive integer to override
        the SQ rate only. If omitted or ``None``, it follows ``sample_rate``.
        For example, ``sample_rate=32, sq_sample_rate=4``
        requests up to ``32 * num_partitions`` vectors for IVF clustering
        and ``4 * 256`` vectors for SQ training.

        If ``index_type`` is "IVF_*", then the following parameters are required:
            num_partitions

        If ``index_type`` is with "PQ", then the following parameters are required:
            num_sub_vectors

        Optional parameters for `IVF_PQ`:

            - ivf_centroids
                Existing K-mean centroids for IVF clustering.
            - num_bits
                The number of bits for PQ (Product Quantization). Default is 8.
                Only 4, 8 are supported.
            - index_file_version
                The version of the index file. Default is "V3".
            - merge_write_pipeline_depth
                Number of storage batches whose page writes the merge step may leave
                pending while the next batches are encoded. The default, 0, writes
                each batch before starting the next. A deeper pipeline holds roughly
                this many partitions of encoded pages in memory. It applies to
                single-node builds of vector indices, not to distributed builds or
                ``optimize_indices``, and has been tested only with ``IVF_PQ``.
            - cuvs_batch_size
                Rows per encoding batch with ``accelerator="cuvs"``. The
                default is 131072 rows. ``sample_rate``, ``max_iters``,
                ``num_bits``, and ``filter_nan`` are passed to cuVS training.
            - cuvs_direct_io
                Read the dataset with O_DIRECT, bypassing the page cache, when
                ``accelerator="cuvs"``. The default is ``False``. It applies to
                local datasets only and is ignored, with a warning, for other
                datasets. Lance passes the backend a ``file+direct://`` dataset URI,
                so the ``pylance-cuvs`` backend must register that scheme.
            - precomputed_partition_artifact_uri
                URI of a partition artifact for a whole-dataset V3 IVF_PQ build.
                Supply the IVF centroids and PQ codebook used to produce that
                artifact for the dataset snapshot. Use ``retrain=False`` and
                omit other precomputed partition inputs.

        Optional parameters for `IVF_RQ` and `IVF_HNSW_RQ`:

            - num_bits
                The number of bits for RQ (Rabit Quantization). Default is 5.

        Optional parameters for `IVF_HNSW_*`:
            max_level
                Int, the maximum number of levels in the graph.
            m
                Int, the number of edges per node in the graph.
            ef_construction
                Int, the number of nodes to examine during the construction.

        Examples
        --------

        .. code-block:: python

            import lance

            dataset = lance.dataset("/tmp/sift.lance")
            dataset.create_index(
                "vector",
                "IVF_PQ",
                num_partitions=256,
                num_sub_vectors=16
            )

        .. code-block:: python

            import lance

            dataset = lance.dataset("/tmp/sift.lance")
            dataset.create_index(
                "vector",
                "IVF_HNSW_SQ",
                num_partitions=256,
            )

        This example builds IVF_PQ using PyTorch's CUDA accelerator.

        .. code-block:: python

            import lance

            dataset = lance.dataset("/tmp/sift.lance")
            dataset.create_index(
                "vector",
                "IVF_PQ",
                num_partitions=256,
                num_sub_vectors=16,
                accelerator="cuda"
            )

        The cuVS backend uses the same index type and accepts an encoding batch size.

        .. code-block:: python

            dataset.create_index(
                "vector",
                "IVF_PQ",
                num_partitions=256,
                num_sub_vectors=16,
                accelerator="cuvs",
                cuvs_batch_size=65536,
            )

        Note: GPU acceleration is currently supported only for the ``IVF_PQ`` index
        type. Providing an accelerator for other index types will fall back to CPU
        index building.

        References
        ----------
        * `Faiss Index <https://github.com/facebookresearch/faiss/wiki/Faiss-indexes>`_
        * IVF introduced in `Video Google: a text retrieval approach to object matching
          in videos <https://ieeexplore.ieee.org/abstract/document/1238663>`_
        * `Product quantization for nearest neighbor search
          <https://hal.inria.fr/inria-00514462v2/document>`_

        """
        if progress_callback is not None:
            kwargs["progress_callback"] = progress_callback
        self._create_index_impl(
            column,
            index_type,
            name=name,
            metric=metric,
            replace=replace,
            num_partitions=num_partitions,
            ivf_centroids=ivf_centroids,
            pq_codebook=pq_codebook,
            num_sub_vectors=num_sub_vectors,
            accelerator=accelerator,
            index_cache_size=index_cache_size,
            shuffle_partition_batches=shuffle_partition_batches,
            shuffle_partition_concurrency=shuffle_partition_concurrency,
            ivf_centroids_file=ivf_centroids_file,
            precomputed_partition_dataset=precomputed_partition_dataset,
            storage_options=storage_options,
            filter_nan=filter_nan,
            train=train,
            fragment_ids=fragment_ids,
            index_uuid=index_uuid,
            target_partition_size=target_partition_size,
            streaming_sample_rate=streaming_sample_rate,
            streaming_coreset_rate=streaming_coreset_rate,
            streaming_refine_passes=streaming_refine_passes,
            kmeans_algorithm=kmeans_algorithm,
            skip_transpose=skip_transpose,
            require_commit=True,
            commit_message=commit_message,
            base_id=base_id,
            column_group_id=column_group_id,
            **kwargs,
        )
        return self

    def create_group_index(
        self,
        group_id: int,
        column: Union[str, List[str]],
        index_type: Union[str, IndexConfig],
        name: Optional[str] = None,
        *,
        replace: bool = False,
        base_id: Optional[int] = None,
        **kwargs: Any,
    ) -> "LanceDataset":
        """Create an index explicitly owned by one column group.

        ``group_id`` names the owning group. The complete dependency set of the
        built index (key, covering and plugin dependencies, with nested fields
        counted through their top-level ancestor) must belong to that group, or
        the build is rejected. The index is recorded in the group's object
        rather than the root index section, and its files carry a content
        digest; the build uses a server-generated UUID.

        Parameters
        ----------
        group_id : int
            Stable group id, as listed by :meth:`list_column_groups`.
        column : str or list of str
            Column (or columns) to index.
        index_type : str or IndexConfig
            Index type or scalar index configuration.
        name : str, optional
            Logical index name; generated from the column when omitted.
        replace : bool, default False
            Replace an existing index of the same name.
        base_id : int, optional
            Registered ``is_dataset_root=false`` base for the index files.
            ``None`` uses the group's data base (the dataset root for a root
            group). Any other false base is an explicit fast base: ownership
            stays with ``group_id`` while the files live elsewhere. A ``true``
            (``is_dataset_root=true``) base or an unregistered base is rejected.
        **kwargs
            Index parameters, as accepted by :meth:`create_index` (vector
            models/options) or :meth:`create_scalar_index` (tokenizer options,
            ``covering_columns``, ``format_version``, ...).

        Returns
        -------
        LanceDataset
            This dataset, updated to the new committed version.

        Raises
        ------
        ValueError
            If the group does not exist, the index depends on a field outside
            the group, the base is illegal for the group, or the dataset has no
            column groups.

        Examples
        --------
        >>> import lance  # doctest: +SKIP
        >>> ds = lance.dataset("/tmp/grouped.lance")  # doctest: +SKIP
        >>> group = ds.list_column_groups()[0]  # doctest: +SKIP
        >>> ds.create_group_index(  # doctest: +SKIP
        ...     group["group_id"], "c0", "BTREE", name="c0_idx"
        ... )
        """
        owner = _index_u32("group_id", group_id)
        normalized_type = self._normalized_index_type(index_type)
        if normalized_type.startswith("IVF_"):
            self._create_index_impl(
                column,
                normalized_type,
                name=name,
                replace=replace,
                base_id=base_id,
                column_group_id=owner,
                **kwargs,
            )
            return self
        columns = [column] if isinstance(column, str) else list(column)
        if len(columns) != 1:
            raise ValueError(
                "create_group_index builds scalar indices on exactly one column; "
                f"got {len(columns)} columns"
            )
        self.create_scalar_index(
            columns[0],
            index_type,
            name=name,
            replace=replace,
            base_id=base_id,
            column_group_id=owner,
            **kwargs,
        )
        return self

    def create_index_uncommitted(
        self,
        column: Union[str, List[str]],
        index_type: Union[str, IndexConfig],
        name: Optional[str] = None,
        metric: str = "L2",
        replace: bool = False,
        num_partitions: Optional[int] = None,
        ivf_centroids: Optional[
            Union[np.ndarray, pa.FixedSizeListArray, pa.FixedShapeTensorArray]
        ] = None,
        pq_codebook: Optional[
            Union[np.ndarray, pa.FixedSizeListArray, pa.FixedShapeTensorArray]
        ] = None,
        num_sub_vectors: Optional[int] = None,
        accelerator: Optional[Union[str, "torch.Device"]] = None,
        index_cache_size: Optional[int] = None,
        shuffle_partition_batches: Optional[int] = None,
        shuffle_partition_concurrency: Optional[int] = None,
        ivf_centroids_file: Optional[str] = None,
        precomputed_partition_dataset: Optional[str] = None,
        storage_options: Optional[Dict[str, str]] = None,
        filter_nan: bool = True,
        train: bool = True,
        fragment_ids: Optional[List[int]] = None,
        index_uuid: Optional[str] = None,
        *,
        target_partition_size: Optional[int] = None,
        streaming_sample_rate: Optional[int] = None,
        streaming_coreset_rate: Optional[int] = None,
        streaming_refine_passes: Optional[int] = None,
        kmeans_algorithm: Optional[str] = None,
        skip_transpose: bool = False,
        rabitq_model: Optional[str] = None,
        covering_columns: Optional[list[str]] = None,
        **kwargs,
    ) -> Index:
        """
        Create one segment without publishing it and return its metadata.

        This is the public distributed-build API for vector, BTREE scalar,
        canonical bitmap scalar, INVERTED scalar, NGRAM scalar, RTREE scalar,
        ZONEMAP scalar, BLOOMFILTER scalar, LABEL_LIST scalar, MINHASHLSH
        scalar, and FM scalar index construction.
        Unlike :meth:`create_index`, this method does not publish the index into
        the dataset manifest. Instead, it writes one segment under
        ``_indices/<segment_uuid>/`` and returns the resulting
        :class:`Index` metadata.

        Callers should:

        1. run :meth:`create_index_uncommitted` on each worker with that worker's
           assigned ``fragment_ids``
        2. collect the returned :class:`Index` objects
        3. optionally merge caller-defined groups with
           :meth:`merge_existing_index_segments`
        4. commit the final segment list with
           :meth:`commit_existing_index_segments`

        BTREE, BITMAP, INVERTED, NGRAM, RTREE, ZONEMAP, BLOOMFILTER,
        LABEL_LIST, MINHASHLSH, and FM segments may be merged with
        :meth:`merge_existing_index_segments` before commit. MINHASHLSH
        segments of one index must share parameters. NGRAM segments
        built before a deferred compaction must be merged before commit so
        their postings can be rebuilt against current row addresses.
        Parameters are the same as :meth:`create_index`, with one additional
        requirement:

        - ``fragment_ids`` must be provided
        - For FTS, ``covering_columns`` has the same meaning as in
          :meth:`create_scalar_index`.
        - Vector segments support both shared and independent model scopes. Pass
          the same IVF centroids, and for IVF_PQ the same PQ codebook, to each
          worker when segments need shared model semantics or physical merge
          compatibility. If these artifacts are omitted, each segment may train
          its own IVF/PQ model and can be committed with other segments as one
          logical index; query execution searches each segment by UUID and
          interprets partition ids within that segment. Keep independently
          trained segments as separate physical segments unless the merge
          workflow can preserve or reconcile the model state.
        - ``rabitq_model`` (``IVF_RQ`` and ``IVF_HNSW_RQ``): a JSON string produced by
          ``lance.lance.indices.build_rq_model``. It must be identical across all
          workers for their segments to be mergeable, since it pins the RaBitQ
          rotation so every segment rotates vectors the same way. If omitted, each
          call generates its own random rotation, which is only safe for a single,
          non-merged segment.
        - ``base_id`` is not supported by this uncommitted-segment API; segments
          are written under the dataset root.
        - On a column-group dataset this API is not supported and fails closed:
          an uncommitted build bypasses the server-generated UUID, absent-target-
          directory and content-digest guarantees that layout requires. Build
          and commit the index directly, or keep the table in the legacy layout.

        Returns
        -------
        Index
            Metadata for the segment that was written by this call.
        """
        if kwargs.pop("commit_message", None) is not None:
            raise ValueError(
                "commit_message cannot be set on create_index_uncommitted; "
                "pass commit_message to commit_existing_index_segments instead."
            )
        if "base_id" in kwargs:
            raise ValueError(
                "base_id is not supported by create_index_uncommitted; "
                "use create_index or create_scalar_index for a base-local index"
            )
        if covering_columns is not None:
            if not self._is_segment_native_scalar_index_type(index_type):
                raise ValueError("covering_columns requires an FTS index")
            kwargs["covering_columns"] = covering_columns
        is_scalar_segment_request = self._is_segment_native_scalar_index_type(
            index_type
        )
        if is_scalar_segment_request:
            if fragment_ids is None:
                raise ValueError(
                    "create_index_uncommitted requires fragment_ids "
                    "for distributed index build"
                )

            kwargs = dict(kwargs)
            column, rust_index_type, _ = self._prepare_scalar_index_request(
                column, index_type, kwargs
            )
            kwargs["fragment_ids"] = fragment_ids
            if index_uuid is not None:
                kwargs["index_uuid"] = index_uuid

            return self._ds.create_index(
                [column],
                rust_index_type,
                name,
                replace,
                train,
                storage_options,
                kwargs,
                base_id=None,
            )

        return self._create_index_impl(
            column,
            index_type,
            name=name,
            metric=metric,
            replace=replace,
            num_partitions=num_partitions,
            ivf_centroids=ivf_centroids,
            pq_codebook=pq_codebook,
            num_sub_vectors=num_sub_vectors,
            accelerator=accelerator,
            index_cache_size=index_cache_size,
            shuffle_partition_batches=shuffle_partition_batches,
            shuffle_partition_concurrency=shuffle_partition_concurrency,
            ivf_centroids_file=ivf_centroids_file,
            precomputed_partition_dataset=precomputed_partition_dataset,
            storage_options=storage_options,
            filter_nan=filter_nan,
            train=train,
            fragment_ids=fragment_ids,
            index_uuid=index_uuid,
            target_partition_size=target_partition_size,
            streaming_sample_rate=streaming_sample_rate,
            streaming_coreset_rate=streaming_coreset_rate,
            streaming_refine_passes=streaming_refine_passes,
            kmeans_algorithm=kmeans_algorithm,
            skip_transpose=skip_transpose,
            rabitq_model=rabitq_model,
            require_commit=False,
            **kwargs,
        )

    def drop_index(self, name: str, *, commit_message: Optional[str] = None):
        """
        Drops an index from the dataset

        Note: Indices are dropped by "index name".  This is not the same as the field
        name. If you did not specify a name when you created the index then a name was
        generated for you.  You can use the `describe_indices` method to get the names
        of the indices.

        Parameters
        ----------
        name: str
            The name of the index to drop.
        commit_message: str, optional
            Optional commit message to store with the transaction metadata.
        """
        return self._ds.drop_index(name, commit_message=commit_message)

    def prewarm_index(
        self,
        name: str,
        *,
        with_position: bool = False,
        index_segments: Optional[Iterable[Union[str, UUID]]] = None,
    ):
        """
        Prewarm an index

        By default, this will load the entire index into memory. This can help
        avoid cold start issues with index queries. If the index does not fit in
        the index cache, then this will result in wasted I/O.

        Use ``session().index_cache_size_bytes()`` before and after prewarm to
        inspect how much the index cache grew.

        Parameters
        ----------
        name: str
            The name of the index to prewarm.
        with_position: bool, default False
            This is only supported for ``INVERTED`` indices. If True, positions are
            also loaded into the cache during prewarm so phrase queries do not need a
            separate lazy positions read.
        index_segments: iterable of str or uuid.UUID, default None
            If specified, prewarm only these physical index segment UUIDs from the
            named logical index. Use :meth:`describe_indices` to inspect logical
            indices and obtain segment UUIDs from ``IndexDescription.segments``.
        """
        return self._ds.prewarm_index(
            name,
            with_position=with_position,
            index_segments=_normalize_index_segment_ids(index_segments),
        )

    def merge_index_metadata(
        self,
        index_uuid: str,
        index_type: str,
        batch_readhead: Optional[int] = None,
        progress_callback: Optional[Callable[[IndexProgress], None]] = None,
    ):
        """
        Deprecated. Build segments with :meth:`create_index_uncommitted`,
        optionally merge them with :meth:`merge_existing_index_segments`,
        then publish them with :meth:`commit_existing_index_segments`.
        """
        migration = (
            "Use create_index_uncommitted(), optionally "
            "merge_existing_index_segments(), then commit_existing_index_segments()."
        )
        warnings.warn(
            f"LanceDataset.merge_index_metadata() is deprecated. {migration}",
            DeprecationWarning,
            stacklevel=2,
        )
        raise ValueError(
            f"{index_type} distributed indexing no longer supports "
            f"merge_index_metadata. {migration}"
        )

    def plan_index_segment_merge(
        self,
        index_name: str,
        segments_per_task: int,
        max_segments_to_merge: Optional[int] = None,
    ) -> IndexMergePlan:
        """Plan a distributed merge of ``index_name``'s segments.

        Each task merges up to ``segments_per_task`` disjoint segments. Run
        tasks with :meth:`execute_index_merge_task` and publish the results
        with :meth:`commit_index_merge_results`.
        """
        return IndexMergePlan(
            self._ds.plan_index_segment_merge(
                index_name, segments_per_task, max_segments_to_merge
            )
        )

    def execute_index_merge_task(
        self, plan: IndexMergePlan, task_id: int
    ) -> IndexMergeResult:
        """Run one task of ``plan``, reopening at the plan's pinned version."""
        return IndexMergeResult(
            self._ds.execute_index_merge_task(plan.to_json(), task_id)
        )

    def commit_index_merge_results(
        self, plan: IndexMergePlan, results: List[IndexMergeResult]
    ) -> "LanceDataset":
        """Publish the merged segments of one fan-out round atomically."""
        self._ds.commit_index_merge_results(
            plan.to_json(), [result.to_json() for result in results]
        )
        return self

    def merge_existing_index_segments(self, segments: List[Index]) -> Index:
        """
        Merge one caller-defined group of existing uncommitted segments.
        """
        return self._ds.merge_existing_index_segments(segments)

    def commit_existing_index_segments(
        self,
        index_name: str,
        column: str,
        segments: List[Union[IndexSegment, Index]],
        *,
        commit_message: Optional[str] = None,
    ) -> LanceDataset:
        """
        Commit built index segments as one logical index.

        Parameters
        ----------
        index_name: str
            Name of the logical index.
        column: str
            Indexed column name.
        segments: list of IndexSegment or Index
            Built uncommitted index segments to commit.
        commit_message: str, optional
            Optional commit message to store with the transaction metadata.
        """
        self._ds.commit_existing_index_segments(
            index_name, column, segments, commit_message=commit_message
        )
        return self

    def session(self) -> Session:
        """
        Return the dataset session, which holds the dataset's state.
        """
        return self._ds.session()

    @staticmethod
    def _inherit_base_store_params(
        dataset_or_uri: Union[str, Path, LanceDataset, None],
        base_store_params: Optional[Dict[str, Dict[str, str]]],
    ) -> Optional[Dict[str, Dict[str, str]]]:
        if base_store_params is None and isinstance(dataset_or_uri, LanceDataset):
            return dataset_or_uri._base_store_params
        return base_store_params

    @staticmethod
    def _inherit_connection(ds: LanceDataset, source: Optional[LanceDataset]) -> None:
        """Fill connection settings the caller left unset from the source dataset.

        The native handle of a dataset committed onto ``source`` keeps the
        source's object store and commit handler. Pickling and clones rebuild
        from these Python fields instead, so a restored copy would otherwise
        lose the source's credentials and commit straight to storage instead
        of through its namespace.
        """
        if source is None:
            return
        if ds._storage_options is None:
            ds._storage_options = source._storage_options
        if ds._namespace_client is None and ds._table_id is None:
            ds._namespace_client = source._namespace_client
            ds._table_id = source._table_id
            ds._namespace_client_managed_versioning = (
                source._namespace_client_managed_versioning
            )

    @staticmethod
    def _commit(
        base_uri: Union[str, Path],
        operation: LanceOperation.BaseOperation,
        read_version: Optional[int] = None,
        commit_lock: Optional[CommitLock] = None,
    ) -> LanceDataset:
        warnings.warn(
            "LanceDataset._commit() is deprecated, use LanceDataset.commit() instead",
            DeprecationWarning,
        )
        return LanceDataset.commit(base_uri, operation, read_version, commit_lock)

    @staticmethod
    def commit(
        base_uri: Union[str, Path, LanceDataset],
        operation: Union[LanceOperation.BaseOperation, Transaction],
        read_version: Optional[Union[int, ReadSnapshot]] = None,
        commit_lock: Optional[CommitLock] = None,
        storage_options: Optional[Dict[str, str]] = None,
        enable_v2_manifest_paths: Optional[bool] = None,
        detached: Optional[bool] = False,
        max_retries: int = 20,
        *,
        commit_message: Optional[str] = None,
        enable_stable_row_ids: Optional[bool] = None,
        enable_table_uuid: bool = False,
        namespace_client: Optional["LanceNamespace"] = None,
        table_id: Optional[List[str]] = None,
        namespace_client_managed_versioning: bool = False,
        base_store_params: Optional[Dict[str, Dict[str, str]]] = None,
        commit_timeout: Optional[timedelta] = _DEFAULT_COMMIT_TIMEOUT,
        append_idempotency_property: Optional[str] = None,
    ) -> LanceDataset:
        """Create a new version of dataset

        This method is an advanced method which allows users to describe a change
        that has been made to the data files.  This method is not needed when using
        Lance to apply changes (e.g. when using :py:class:`LanceDataset` or
        :py:func:`write_dataset`.)

        It's current purpose is to allow for changes being made in a distributed
        environment where no single process is doing all of the work.  For example,
        a distributed bulk update or a distributed bulk modify operation.

        Once all of the changes have been made, this method can be called to make
        the changes visible by updating the dataset manifest.

        Warnings
        --------
        This is an advanced API and doesn't provide the same level of validation
        as the other APIs. For example, it's the responsibility of the caller to
        ensure that the fragments are valid for the schema.

        Parameters
        ----------
        base_uri: str, Path, or LanceDataset
            The base uri of the dataset, or the dataset object itself. Using
            the dataset object can be more efficient because it can re-use the
            file metadata cache.
        operation: BaseOperation or Transaction
            The operation to apply (see :class:`LanceOperation`) or a transaction
            that includes the operation and its read version.
        read_version: int or ReadSnapshot, optional
            The base version for a bare operation. Optional for overwrite and
            restore. For a Transaction, omit this argument or supply the same
            version as ``Transaction.read_version``. A mismatch raises
            ``ValueError``.

            Pass the result of :meth:`read_snapshot` to protect against a table
            or branch that was deleted and recreated under the same name after
            you read it. An integer does not give this protection: the
            recreated history reuses the same version numbers, so the commit can
            apply your change to data you never read. The check runs before the
            version is written, so it can miss a table recreated during the
            commit. A snapshot cannot be combined with ``detached=True``.
        commit_lock : CommitLock, optional
            A custom commit lock.  Only needed if your object store does not support
            atomic commits. Omit this for a namespace-managed destination.
        storage_options : optional, dict
            Extra options that make sense for a particular storage connection. This is
            used to store connection parameters like credentials, endpoint, etc.
        enable_v2_manifest_paths : bool, optional
            If True, and this is a new dataset, uses the new V2 manifest paths.
            These paths provide more efficient opening of datasets with many
            versions on object stores. This parameter has no effect if the dataset
            already exists. To migrate an existing dataset, instead use the
            :meth:`migrate_manifest_paths_v2` method. Default is True. WARNING:
            turning this on will make the dataset unreadable for older versions
            of Lance (prior to 0.17.0).
        detached : bool, optional
            If True, then the commit will not be part of the dataset lineage.  It will
            never show up as the latest dataset and the only way to check it out in the
            future will be to specifically check it out by version.  The version will be
            a random version that is only unique amongst detached commits.  The caller
            should store this somewhere as there will be no other way to obtain it in
            the future.
        max_retries : int
            The maximum number of retries to perform when committing the dataset.
        commit_message: str, optional
            A message to associate with this commit. This message will be stored in the
            dataset's metadata and can be retrieved using read_transaction().
        enable_stable_row_ids: bool, optional
            If True, enables stable row IDs when creating a new dataset.  Each new
            row is assigned the next id in increasing order and keeps that id for
            its lifetime: compaction, update and merge insert relocate or rewrite
            the row without changing its id.  This option is ignored for existing
            datasets.
        enable_table_uuid : bool, default False
            Assign a persistent UUID when creating a dataset. Existing datasets
            keep their setting. See :func:`write_dataset` for writer compatibility.
        namespace_client : LanceNamespace, optional
            A namespace client. Must be provided together with table_id.
            Use lance.namespace.connect() to create a namespace.
        table_id : List[str], optional
            The table identifier within the namespace (e.g., ["workspace", "table"]).
            Must be provided together with namespace_client.
        base_store_params : dict of str to dict, optional
            Runtime-only object store parameters keyed by base path URI.
        commit_timeout : timedelta, optional
            Maximum time to wait for the commit operation (including retries on
            conflict) to complete. Defaults to 30 minutes. Pass ``None`` to
            disable the timeout entirely. Must be a positive duration.

        append_idempotency_property : str, optional
            Name of a transaction property whose nonempty value identifies a
            logical append, for example ``"job_id"``. Requires an Append Transaction
            on an existing dataset and a non-detached commit. Use a distinct
            value for each append. Only versions after ``Transaction.read_version``
            are checked. Preserve that version and the same property name and
            value on retries. Retain the intervening history.
            The first matching append on this branch wins even if files differ.
            All writers of the logical append must use this option.

            .. code-block:: python

                txn = lance.Transaction(
                    base.version,
                    lance.LanceOperation.Append(fragments),
                    transaction_properties={"job_id": "batch-42"},
                )
                try:
                    version = lance.LanceDataset.commit(
                        base, txn, append_idempotency_property="job_id"
                    ).version
                except lance.AppendAlreadyCommittedError as exc:
                    version = exc.committed_version

        Raises
        ------
        lance.AppendAlreadyCommittedError
            The append already committed. Its original version is available
            as ``committed_version``. No new version is published.
        OSError
            ``read_version`` is a :class:`ReadSnapshot`, and the table or branch
            was recreated or the version was removed since the snapshot was
            taken, or ``detached`` is set. This is checked before the version is
            written. If the branch is recreated during the write, the version can
            be written although the commit fails.

        Returns
        -------
        LanceDataset
            A new version of Lance Dataset.

        Examples
        --------

        Creating a new dataset with the :class:`LanceOperation.Overwrite` operation:

        >>> import lance
        >>> import pyarrow as pa
        >>> tab1 = pa.table({"a": [1, 2], "b": ["a", "b"]})
        >>> tab2 = pa.table({"a": [3, 4], "b": ["c", "d"]})
        >>> fragment1 = lance.fragment.LanceFragment.create("example", tab1)
        >>> fragment2 = lance.fragment.LanceFragment.create("example", tab2)
        >>> fragments = [fragment1, fragment2]
        >>> operation = lance.LanceOperation.Overwrite(tab1.schema, fragments)
        >>> dataset = lance.LanceDataset.commit("example", operation)
        >>> dataset.to_table().to_pandas()
           a  b
        0  1  a
        1  2  b
        2  3  c
        3  4  d

        Appending to a branch with a snapshot, so that the commit fails if the
        branch was recreated in the meantime:

        >>> branch = dataset.create_branch("staging")
        >>> snapshot = branch.read_snapshot()
        >>> fragment3 = lance.fragment.LanceFragment.create(branch.uri, tab1)
        >>> append = lance.LanceOperation.Append([fragment3])
        >>> branch = lance.LanceDataset.commit(branch, append, read_version=snapshot)
        >>> branch.count_rows()
        6
        """
        base_store_params = LanceDataset._inherit_base_store_params(
            base_uri, base_store_params
        )
        source = base_uri if isinstance(base_uri, LanceDataset) else None

        if isinstance(base_uri, Path):
            base_uri = str(base_uri)
        elif isinstance(base_uri, LanceDataset):
            base_uri = base_uri._ds
        elif not isinstance(base_uri, str):
            raise TypeError(
                f"base_uri must be str, Path, or LanceDataset, got {type(base_uri)}"
            )

        _validate_commit_lock(commit_lock, namespace_client_managed_versioning)

        read_snapshot = None
        if isinstance(read_version, ReadSnapshot):
            read_snapshot = read_version
            read_version = read_snapshot.version

        if (
            isinstance(operation, LanceOperation.BaseOperation)
            and read_version is None
            and not isinstance(
                operation, (LanceOperation.Overwrite, LanceOperation.Restore)
            )
        ):
            raise ValueError(
                "read_version is required for all operations except "
                "Overwrite and Restore"
            )

        # Storage options provider is automatically created in Rust when
        # namespace_client and table_id are provided
        if isinstance(operation, Transaction):
            if read_version is not None and read_version != operation.read_version:
                raise ValueError(
                    f"read_version ({read_version}) does not match "
                    f"Transaction.read_version ({operation.read_version})"
                )
            if commit_message is not None:
                raise ValueError(
                    "commit_message is not supported when calling commit with "
                    "a Transaction.  Set the message on the transaction properties "
                    "instead."
                )
            new_ds = _Dataset.commit_transaction(
                base_uri,
                operation,
                commit_lock,
                storage_options=storage_options,
                enable_v2_manifest_paths=enable_v2_manifest_paths,
                detached=detached,
                max_retries=max_retries,
                enable_stable_row_ids=enable_stable_row_ids,
                enable_table_uuid=enable_table_uuid,
                namespace_client=namespace_client,
                table_id=table_id,
                namespace_client_managed_versioning=namespace_client_managed_versioning,
                commit_timeout=commit_timeout,
                append_idempotency_property=append_idempotency_property,
                base_store_params=base_store_params,
                read_snapshot=read_snapshot,
            )
        elif isinstance(operation, LanceOperation.BaseOperation):
            if append_idempotency_property is not None:
                raise ValueError(
                    "append_idempotency_property requires a Transaction with "
                    "transaction_properties"
                )
            new_ds = _Dataset.commit(
                base_uri,
                operation,
                read_version,
                commit_lock,
                storage_options=storage_options,
                enable_v2_manifest_paths=enable_v2_manifest_paths,
                detached=detached,
                max_retries=max_retries,
                commit_message=commit_message,
                enable_stable_row_ids=enable_stable_row_ids,
                enable_table_uuid=enable_table_uuid,
                namespace_client=namespace_client,
                table_id=table_id,
                namespace_client_managed_versioning=namespace_client_managed_versioning,
                commit_timeout=commit_timeout,
                base_store_params=base_store_params,
                read_snapshot=read_snapshot,
            )
        else:
            raise TypeError(
                "operation must be a LanceOperation.BaseOperation or Transaction, "
                f"got {type(operation)}"
            )

        ds = LanceDataset.__new__(LanceDataset)
        ds._storage_options = storage_options
        ds._base_store_params = base_store_params
        ds._namespace_client = namespace_client
        ds._table_id = table_id
        ds._namespace_client_managed_versioning = namespace_client_managed_versioning
        LanceDataset._inherit_connection(ds, source)
        ds._ds = new_ds
        ds._uri = new_ds.uri
        ds._default_scan_options = None
        ds._read_params = None
        return ds

    @staticmethod
    def commit_batch(
        dest: Union[str, Path, LanceDataset],
        transactions: Sequence[Transaction],
        commit_lock: Optional[CommitLock] = None,
        storage_options: Optional[Dict[str, str]] = None,
        enable_v2_manifest_paths: Optional[bool] = None,
        detached: Optional[bool] = False,
        max_retries: int = 20,
        base_store_params: Optional[Dict[str, Dict[str, str]]] = None,
        commit_timeout: Optional[timedelta] = _DEFAULT_COMMIT_TIMEOUT,
    ) -> BulkCommitResult:
        """Create a new version of dataset with multiple transactions.

        This method is an advanced method which allows users to describe a change
        that has been made to the data files.  This method is not needed when using
        Lance to apply changes (e.g. when using :py:class:`LanceDataset` or
        :py:func:`write_dataset`.)

        Parameters
        ----------
        dest: str, Path, or LanceDataset
            The base uri of the dataset, or the dataset object itself. Using
            the dataset object can be more efficient because it can re-use the
            file metadata cache.
        transactions: Iterable[Transaction]
            The transactions to apply to the dataset. These will be merged into
            a single transaction and applied to the dataset. Note: Only append
            transactions are currently supported. Other transaction types will be
            supported in the future.
        commit_lock : CommitLock, optional
            A custom commit lock.  Only needed if your object store does not support
            atomic commits.  See the user guide for more details.
        storage_options : optional, dict
            Extra options that make sense for a particular storage connection. This is
            used to store connection parameters like credentials, endpoint, etc.
        enable_v2_manifest_paths : bool, optional
            If True, and this is a new dataset, uses the new V2 manifest paths.
            These paths provide more efficient opening of datasets with many
            versions on object stores. This parameter has no effect if the dataset
            already exists. To migrate an existing dataset, instead use the
            :meth:`migrate_manifest_paths_v2` method. Default is True. WARNING:
            turning this on will make the dataset unreadable for older versions
            of Lance (prior to 0.17.0).
        detached : bool, optional
            If True, then the commit will not be part of the dataset lineage.  It will
            never show up as the latest dataset and the only way to check it out in the
            future will be to specifically check it out by version.  The version will be
            a random version that is only unique amongst detached commits.  The caller
            should store this somewhere as there will be no other way to obtain it in
            the future.
        max_retries : int
            The maximum number of retries to perform when committing the dataset.
        base_store_params : dict of str to dict, optional
            Runtime-only object store parameters keyed by base path URI.
        commit_timeout : timedelta, optional
            Maximum time to wait for the commit operation (including retries on
            conflict) to complete. Defaults to 30 minutes. Pass ``None`` to
            disable the timeout entirely. Must be a positive duration.

        Returns
        -------
        dict with keys:
            dataset: LanceDataset
                A new version of Lance Dataset.
            merged: Transaction
                The merged transaction that was applied to the dataset.
        """
        base_store_params = LanceDataset._inherit_base_store_params(
            dest, base_store_params
        )
        source = dest if isinstance(dest, LanceDataset) else None

        if isinstance(dest, Path):
            dest = str(dest)
        elif isinstance(dest, LanceDataset):
            dest = dest._ds
        elif not isinstance(dest, str):
            raise TypeError(
                f"base_uri must be str, Path, or LanceDataset, got {type(dest)}"
            )

        if commit_lock:
            if not callable(commit_lock):
                raise TypeError(
                    f"commit_lock must be a function, got {type(commit_lock)}"
                )

        new_ds, merged = _Dataset.commit_batch(
            dest,
            transactions,
            commit_lock,
            storage_options=storage_options,
            enable_v2_manifest_paths=enable_v2_manifest_paths,
            detached=detached,
            max_retries=max_retries,
            commit_timeout=commit_timeout,
            base_store_params=base_store_params,
        )
        ds = LanceDataset.__new__(LanceDataset)
        ds._ds = new_ds
        ds._uri = new_ds.uri
        ds._storage_options = storage_options
        ds._base_store_params = base_store_params
        ds._namespace_client = None
        ds._table_id = None
        ds._namespace_client_managed_versioning = False
        LanceDataset._inherit_connection(ds, source)
        ds._default_scan_options = None
        ds._read_params = None
        return BulkCommitResult(
            dataset=ds,
            merged=merged,
        )

    def validate(self):
        """
        Validate the dataset.

        This checks the integrity of the dataset and will raise an exception if
        the dataset is corrupted.
        """
        self._ds.validate()

    def shallow_clone(
        self,
        target_path: str | Path,
        reference: int | str | Tuple[Optional[str], Optional[int]],
        storage_options: Optional[Dict[str, str]] = None,
        **kwargs,
    ) -> "LanceDataset":
        """
        Shallow clone the specified version into a new dataset at target_path.

        This operation copies only the dataset metadata and references, without
        rewriting data files.

        Parameters
        ----------
        target_path : str or Path
            The URI or filesystem path to clone the dataset into.
        reference : int, str or Tuple[Optional[str], Optional[int]]
            An integer specifies a version number in the current branch; a string
            specifies a tag name; a Tuple[Optional[str], Optional[int]] specifies
            a version number in a specified branch. (None, None) means the latest
            version_number on the default branch. ``("main", version)`` is an
            explicit alias for the default branch in this reference context.
            The reference cannot resolve to a detached version, which is not
            part of the dataset's history; restore it first.
        storage_options : dict, optional
            Object store configuration for the new dataset (e.g., credentials,
            endpoints). This replaces the store the target metadata is written
            through; it does not replace the bindings used to read files that stay
            in the source dataset. If not specified, the storage options of the
            source dataset will be used.
        **kwargs
            Additional :class:`LanceDataset` constructor arguments for the returned
            handle. ``read_params`` is applied to the returned native handle
            directly. Arguments that configure native handle state, such as
            ``block_size``, ``session``, cache sizes, ``commit_lock``, or
            ``base_store_params``, reconfigure the returned handle while preserving
            the clone's inherited source bindings and session.

        Returns
        -------
        LanceDataset
            A new LanceDataset representing the shallow-cloned dataset.

        Notes
        -----
        Only metadata is copied, so the returned handle keeps the source dataset's
        store bindings and session to read the shared data files. Reopening it later
        in another process therefore requires the source store options, passed as
        :func:`lance.dataset`'s ``base_store_params``.
        """
        if isinstance(target_path, Path):
            target_uri = os.fspath(target_path)
        else:
            target_uri = target_path

        default_scan_options = _snapshot_scan_scope_defaults(
            kwargs.pop("default_scan_options", None)
        )
        read_params = kwargs.pop("read_params", None)

        if storage_options is None:
            storage_options = self._storage_options
        # The native handle keeps the source store bindings for the files that stay
        # behind. Reopening the target here would only have the target's options and
        # could not read a single row of a cross-store clone.
        new_ds = self._ds.shallow_clone(target_uri, reference, storage_options)

        # Mirror the native bindings for Python-side reconstruction (e.g. pickling)
        # and for the constructor-only arguments below: the clone's own base is this
        # dataset, and bases inherited through earlier shallow clones keep the
        # bindings this dataset was opened with. Binding the source explicitly, even
        # with no options, prevents a rebuild from falling back to target options.
        base_store_params = dict(self._base_store_params or {})
        base_store_params[self.uri] = self._storage_options or {}

        return self._wrap_cloned_dataset(
            "shallow_clone",
            target_uri,
            new_ds,
            storage_options,
            base_store_params,
            default_scan_options,
            read_params,
            kwargs,
        )

    def _wrap_cloned_dataset(
        self,
        method_name: str,
        target_uri: str,
        new_ds: _Dataset,
        storage_options: Optional[Dict[str, str]],
        base_store_params: Optional[Dict[str, Dict[str, str]]],
        default_scan_options: Optional[Dict[str, Any]],
        read_params: Optional[Dict[str, Any]],
        kwargs: Dict[str, Any],
    ) -> "LanceDataset":
        cache_size_options = {
            "index_cache_size",
            "index_cache_size_bytes",
            "metadata_cache_size",
            "metadata_cache_size_bytes",
        }
        # As in the constructor, None means that the option was not passed.
        for name in (
            *cache_size_options,
            "session",
            "namespace_client_managed_versioning",
        ):
            if kwargs.get(name) is None:
                kwargs.pop(name, None)
        for name in ("index_cache_size", "metadata_cache_size"):
            entries = kwargs.get(name)
            if _check_for_numpy(entries) and isinstance(entries, np.integer):
                # The size in bytes may not fit a small NumPy type.
                kwargs[name] = int(entries)

        if not kwargs:
            if read_params is not None:
                new_ds = new_ds._with_read_params(read_params)

            ds = LanceDataset.__new__(LanceDataset)
            ds._ds = new_ds
            ds._uri = new_ds.uri
            ds._storage_options = storage_options
            ds._base_store_params = base_store_params
            ds._namespace_client = None
            ds._table_id = None
            ds._namespace_client_managed_versioning = False
            ds._default_scan_options = default_scan_options
            ds._read_params = read_params
            return ds

        # Constructor-only arguments reconfigure the native clone handle in place,
        # so its inherited stores, session, and providers stay exactly as the native
        # clone bound them. Only the caller's explicit options change.
        version = kwargs.pop("version", None)
        serialized_manifest = kwargs.pop("serialized_manifest", None)
        explicit_base_store_params = kwargs.pop("base_store_params", None)
        if explicit_base_store_params:
            if base_store_params is None:
                base_store_params = dict(explicit_base_store_params)
            else:
                base_store_params.update(explicit_base_store_params)

        if serialized_manifest is not None:
            # An explicit manifest replaces the target's, so reopen through the
            # public constructor; inherited bindings and session keep shared files
            # readable.
            if "session" not in kwargs and cache_size_options.isdisjoint(kwargs):
                kwargs["session"] = new_ds.session()
            return LanceDataset(
                target_uri,
                version,
                storage_options=storage_options,
                serialized_manifest=serialized_manifest,
                base_store_params=base_store_params,
                default_scan_options=default_scan_options,
                read_params=read_params,
                **kwargs,
            )

        if "index_cache_size" in kwargs:
            warnings.warn(
                "The 'index_cache_size' parameter is deprecated. "
                "Use 'index_cache_size_bytes' instead. "
                "The old parameter will be converted to bytes using 20 MiB per entry.",
                DeprecationWarning,
                stacklevel=3,
            )
            if "index_cache_size_bytes" not in kwargs:
                kwargs["index_cache_size_bytes"] = (
                    kwargs["index_cache_size"] * 20 * 1024 * 1024
                )
            kwargs.pop("index_cache_size")
        if "metadata_cache_size" in kwargs:
            if "metadata_cache_size_bytes" not in kwargs:
                kwargs["metadata_cache_size_bytes"] = (
                    kwargs["metadata_cache_size"] * 10 * 1024 * 1024
                )
            kwargs.pop("metadata_cache_size")

        namespace_client = kwargs.pop("namespace_client", None)
        table_id = kwargs.pop("table_id", None)
        namespace_client_managed_versioning = kwargs.pop(
            "namespace_client_managed_versioning", False
        )

        new_ds = new_ds._reconfigure(
            block_size=kwargs.pop("block_size", None),
            index_cache_size_bytes=kwargs.pop("index_cache_size_bytes", None),
            metadata_cache_size_bytes=kwargs.pop("metadata_cache_size_bytes", None),
            commit_lock=kwargs.pop("commit_lock", None),
            session=kwargs.pop("session", None),
            namespace_client=namespace_client,
            table_id=table_id,
            namespace_client_managed_versioning=namespace_client_managed_versioning,
            # The native clone already carries inherited bindings. Only explicit
            # caller entries are reapplied, so those exact bindings stay untouched.
            base_store_params=explicit_base_store_params,
            storage_options=storage_options,
        )
        if kwargs:
            raise TypeError(
                f"{method_name}() got unexpected keyword arguments {sorted(kwargs)}"
            )
        if read_params is not None:
            new_ds = new_ds._with_read_params(read_params)
        if version is not None:
            new_ds = new_ds.checkout_version(version)

        ds = LanceDataset.__new__(LanceDataset)
        ds._ds = new_ds
        ds._uri = new_ds.uri
        ds._storage_options = storage_options
        ds._base_store_params = base_store_params
        ds._namespace_client = namespace_client
        ds._table_id = table_id
        ds._namespace_client_managed_versioning = namespace_client_managed_versioning
        ds._default_scan_options = default_scan_options
        ds._read_params = read_params
        return ds

    def deep_clone(
        self,
        target_path: str | Path,
        reference: int | str | Tuple[Optional[str], Optional[int]],
        storage_options: Optional[Dict[str, str]] = None,
        *,
        resume: bool = False,
        **kwargs,
    ) -> "LanceDataset":
        """
        Deep clone the specified version into a new dataset at target_path.

        This operation copies the data, deletion, and index files referenced by
        the selected version before committing the destination dataset.

        Parameters
        ----------
        target_path : str or Path
            The URI or filesystem path to clone the dataset into.
        reference : int, str or Tuple[Optional[str], Optional[int]]
            An integer specifies a version number in the current branch; a string
            specifies a tag name; a Tuple[Optional[str], Optional[int]] specifies
            a version number in a specified branch.
            The reference cannot resolve to a detached version, which is not
            part of the dataset's history; restore it first.
        storage_options : dict, optional
            Object store configuration for the destination dataset. If omitted,
            the source dataset's storage options are used.
        resume : bool, default False
            Reuse completed file copies when retrying the same source snapshot
            and destination. Pass True on both the first attempt and the retry.
            Requires a native local destination and a source with a persisted
            transaction identity and no managed blobs or external bases.
            Retrying without this option discards saved progress.
        **kwargs
            Additional :class:`LanceDataset` constructor arguments for the returned
            handle. ``read_params`` is applied to the returned native handle
            directly. Other handle options reconfigure the returned handle while
            preserving inherited base bindings, external-blob read settings, and
            session.

        Returns
        -------
        LanceDataset
            The deep-cloned dataset.

        Examples
        --------
        To retry an interrupted copy, repeat the call with the same version:

        .. code-block:: python

            snapshot = source.version
            cloned = source.deep_clone("/local/copy.lance", snapshot, resume=True)
        """
        if isinstance(target_path, Path):
            target_uri = os.fspath(target_path)
        else:
            target_uri = target_path

        default_scan_options = _snapshot_scan_scope_defaults(
            kwargs.pop("default_scan_options", None)
        )
        read_params = kwargs.pop("read_params", None)
        # Reject invalid sizes as the constructor does, before copying any file.
        if kwargs.get("block_size") is not None:
            _check_positive("block_size", operator.index(kwargs["block_size"]))
        for name in (
            "index_cache_size",
            "metadata_cache_size",
            "metadata_cache_size_bytes",
            "index_cache_size_bytes",
        ):
            if kwargs.get(name) is not None:
                _check_non_negative(name, operator.index(kwargs[name]))

        if storage_options is None:
            storage_options = self._storage_options
        new_ds = self._ds.deep_clone(
            target_uri, reference, storage_options, resume=resume
        )

        base_store_params = (
            dict(self._base_store_params)
            if self._base_store_params is not None and new_ds.base_paths()
            else None
        )

        return self._wrap_cloned_dataset(
            "deep_clone",
            target_uri,
            new_ds,
            storage_options,
            base_store_params,
            default_scan_options,
            read_params,
            kwargs,
        )

    def migrate_manifest_paths_v2(self):
        """
        Migrate the manifest paths to the new format.

        This will update the manifest to use the new v2 format for paths.

        This function is idempotent, and can be run multiple times without
        changing the state of the object store.

        DANGER: this should not be run while other concurrent operations are happening.
        And it should also run until completion before resuming other operations.
        """
        self._ds.migrate_manifest_paths_v2()

    def migrate_to_stable_row_ids(self) -> None:
        """
        Enable stable row IDs on an existing dataset.

        Passing ``enable_stable_row_ids=True`` to a later write does not migrate
        an existing dataset; this method does. It commits a new version and
        refreshes this object to it. It is a no-op when the dataset already uses
        stable row IDs.

        Before calling it:

        - Stop all index builds and index commits and keep them stopped until the
          migration finishes; drop every secondary index and recreate it
          afterwards. A build started on the old snapshot could otherwise commit
          later with stale row addresses.
        - Quiesce data writers. The migration is one atomic commit that is not
          retried on a conflict; retry it yourself.
        - If the current manifest has no writer version, first commit a no-op
          ``delete("false")`` with this version of Lance and reopen the latest
          version, so physical row counts are recomputed.

        After migration, re-read ``_rowid`` from the dataset instead of reusing
        IDs saved earlier: they were not stable and may differ.

        See the `stable row ID migration protocol
        <https://lance.org/format/table/row_id_lineage/#enabling-stable-row-ids>`_.

        Raises
        ------
        ValueError
            If the dataset has secondary indices.
        OSError
            If a concurrent write conflicts with the migration.
        """
        self._ds.migrate_to_stable_row_ids()

    def migrate_to_non_reusable_field_ids(self) -> None:
        """
        Stop reusing field IDs in this dataset.

        By default, the highest field ID can be reused after its column is
        dropped. The migration records the largest currently referenced field
        ID as a persistent high-water mark. Later schema changes assign new
        IDs above this mark and advance it as needed.

        Activation commits a new version and updates this dataset handle.
        The migration is one-way and idempotent.

        WARNING: before running this, make sure every client that writes to the
        dataset enforces writer feature flags. A client that ignores them may
        discard the high-water mark and reuse field IDs.

        Raises
        ------
        lance.commit.CommitConflictError
            A concurrent commit conflicts with this change. If ``retryable``
            is true, the change may succeed on the latest version. Call
            :meth:`LanceDataset.checkout_latest` before retrying.

        Examples
        --------
        To migrate an existing dataset::

            dataset = lance.dataset("example.lance")
            dataset.migrate_to_non_reusable_field_ids()
        """
        self._ds.migrate_to_non_reusable_field_ids()

    def delete_config_keys(
        self, keys: list[str], *, commit_message: Optional[str] = None
    ) -> None:
        """Delete specified configuration keys from the dataset.

        Parameters
        ----------
        keys : list of str
            A list of configuration keys to remove from the dataset.
            Non-existent keys will be silently ignored.
        commit_message : str, optional
            Message to store on the config update transaction. It is available
            in the transaction properties returned by :meth:`read_transaction`.

        Raises
        ------
        lance.commit.CommitConflictError
            A concurrent commit conflicts with this change. If ``retryable``
            is true, the change may succeed on the latest version. Call
            :meth:`LanceDataset.checkout_latest` before retrying.
        """
        self._ds.delete_config_keys(keys, commit_message=commit_message)

    def config(self) -> dict[str, str]:
        """Get configs of the dataset.

        Parameters
        ----------
        Returns
        -------
        dict[str, str]
            A list of configuration items.
        """
        return self._ds.config()

    def read_transaction(self, version: int) -> Optional[Transaction]:
        """Get Transaction at a specific version.

        Parameters
        ----------
        version: int
            The version number of the dataset to retrieve properties from

        Returns
        -------
        Dict[str, str] or None
            A dictionary containing the properties of the Transaction
            , or None if the transaction doesn't exist.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> from lance.dataset import LANCE_COMMIT_MESSAGE_KEY
        >>> table1 = pa.table({"a": [1, 2], "b": ["a", "b"]})
        >>> ds = lance.write_dataset(   \\
        ... table1, \\
        ... "properties_example",   \\
        ... commit_message="initial")
        >>> table2 = pa.table({"a": [3, 4], "b": ["c", "d"]})
        >>> properties2 = {LANCE_COMMIT_MESSAGE_KEY: "Second commit", \\
        ... "another_prop": "another_value"}
        >>> ds = lance.write_dataset( \\
        ... table2, \\
        ... "properties_example",   \\
        ... mode="append",  \\
        ... transaction_properties=properties2)
        >>> print(ds.read_transaction(1).transaction_properties)
        {'__lance_commit_message': 'initial'}
        >>> print(ds.read_transaction(2).transaction_properties.get("another_prop"))
        another_value
        """
        return self._ds.read_transaction(version)

    def transaction_history(
        self,
        limit: int,
        *,
        before_version: Optional[int] = None,
        property_keys: Optional[List[str]] = None,
    ) -> TransactionHistoryPage:
        """Audit retained transactions on this branch, newest first.

        Return at most ``limit`` entries starting at the checked-out attached
        version. Zero performs no I/O. To continue, pass the last version as
        ``before_version`` on the same handle. This exclusive bound may be at
        most the checked-out version plus one.

        Each entry includes the version, commit timestamp, operation name
        (None if no transaction was recorded), and only the requested
        transaction properties. Missing keys are omitted. If a referenced
        transaction cannot be read, the call fails.

        ``gaps`` lists inclusive (start, end) ranges of unlisted numbers
        below the bound through the last entry, newest range first. A short
        page includes gaps down to version 1. Cleanup can change later
        pages. Use :meth:`delta` for replay requiring continuous history.

        Examples
        --------
        >>> import tempfile
        >>> import lance
        >>> import pyarrow as pa
        >>> with tempfile.TemporaryDirectory() as path:
        ...     ds = lance.write_dataset(pa.table({"id": [1]}), path)
        ...     page = ds.transaction_history(10, property_keys=["job_id"])
        ...     page["entries"][0]["operation"]
        'Overwrite'
        """
        if limit < 0:
            raise ValueError(f"limit must be non-negative, got {limit}")
        if before_version is not None and before_version < 0:
            raise ValueError(
                f"before_version must be non-negative, got {before_version}"
            )
        page = self._ds.transaction_history(limit, before_version, property_keys)
        for entry in page["entries"]:
            if isinstance(entry["timestamp"], int):
                entry["timestamp"] = _timestamp_from_nanos(entry["timestamp"])
        return page

    def get_transactions(self, recent_transactions=10) -> List[Optional[Transaction]]:
        return self._ds.get_transactions(recent_transactions)

    def sql(
        self,
        sql: str,
        *,
        parameters: Optional[
            Union[Sequence[Any], Dict[str, Any], pa.RecordBatch]
        ] = None,
    ) -> "SqlQueryBuilder":
        """Execute SQL query on the dataset.

        The ``hybrid`` table function combines vector and full-text search on this
        dataset snapshot. Use the SQL table name (default ``dataset``) as its
        first argument.

        Parameters
        ----------
        sql : str
            SQL SELECT statement to execute. The query must reference the dataset
            as the FROM clause or omit the FROM clause to query the current dataset.
        parameters : sequence, dict, or pyarrow.RecordBatch, optional
            Values to bind to SQL placeholders. See
            :meth:`SqlQueryBuilder.parameters` for supported forms.

        Returns
        -------
        SqlQueryBuilder
            A builder that can be used to configure and build the query.

        Examples
        --------
         .. code-block:: python

            import lance
            dataset = lance.dataset("/tmp/data.lance")
            query = dataset.sql("SELECT id, name FROM dataset WHERE age > 30").build()
            query.to_batch_records()

        """
        builder = SqlQueryBuilder(self._ds.sql(sql))
        if parameters is not None:
            builder.parameters(parameters)
        return builder

    def delta(
        self,
        compared_against: Optional[int] = None,
        *,
        begin_version: Optional[int] = None,
        end_version: Optional[int] = None,
        begin_date: Optional[ts_types] = None,
        end_date: Optional[ts_types] = None,
        expected_begin_version: Optional[int] = None,
        expected_end_version: Optional[int] = None,
    ) -> "DatasetDelta":
        """
        Compare changes between two versions of this dataset.

        You must specify either ``compared_against`` (shorthand for comparing the
        current version against a specific version), both ``begin_version``
        and ``end_version`` for an explicit range, or a ``begin_date`` window.

        Delta accessors raise ``ValueError`` if ``begin_version`` is greater than
        ``end_version``.

        Reading row changes requires stable row IDs at both nonzero endpoints.
        Enable them when creating the dataset with ``enable_stable_row_ids=True``.
        Transaction listing is available without stable row IDs.

        Parameters
        ----------
        compared_against : int, optional
            The version to compare the current dataset version against.
            The smaller version is the start and the larger version is the end.
        begin_version : int, optional
            The start version (exclusive) for the comparison range.
            Must be used together with ``end_version``.
        end_version : int, optional
            The end version (inclusive) for the comparison range.
            Must be used together with ``begin_version``.
        begin_date : datetime or str, optional
            Exclusive start of a time window. Accepts the same values as
            ``asof``, including a pandas ``Timestamp``. A naive datetime, or one whose
            ``utcoffset()`` is ``None``, is a local wall time, matching
            :meth:`versions` and ``asof``. An aware datetime converts as an
            instant. Must not be combined with a version range.

            Bounds use the microsecond precision :meth:`versions` and
            :meth:`get_version` expose. Those methods floor manifest
            nanoseconds; passing a reported timestamp back selects that same
            commit. The latest commit at or before this microsecond is
            excluded. Commits that share a microsecond are one boundary, the
            later commit, so this start skips every commit in that microsecond.
        end_date : datetime or str, optional
            Inclusive end of a time window, interpreted the same way as
            ``begin_date``. The latest commit at or before this microsecond is
            included, which keeps every commit that shares it. Requires
            ``begin_date``. When omitted, the latest committed version is the
            end, including commits from another writer, and row reads use that
            same snapshot.
        expected_begin_version : int, optional
            Require the excluded baseline for ``begin_date`` to match this
            saved version. Date windows search retained history, so expiry
            can otherwise move the start back and replay earlier changes.
        expected_end_version : int, optional
            Require the inclusive boundary for ``end_date`` to match this
            version. Each expectation requires its date. Accessors raise
            ``ValueError`` on a mismatch. Zero denotes an empty snapshot.
            These checks compare version numbers only.

        Returns
        -------
        DatasetDelta
            An object that can list transactions or stream inserted/updated rows.

        Raises
        ------
        ValueError
            If both ``compared_against`` and version range are specified,
            or if neither is specified.

        Examples
        --------
        .. code-block:: python

            import lance
            import pyarrow as pa

            # Write initial data (v1)
            ds = lance.write_dataset(
                pa.table({"id": [1, 2], "val": ["a", "b"]}),
                "memory://delta_demo",
                enable_stable_row_ids=True,
            )

            # Append some data to create v2
            ds.insert(pa.table({"id": [3], "val": ["c"]}))

            # Compute inserted rows from v1 -> v2 (shorthand)
            delta = ds.delta(compared_against=1)
            reader = delta.get_inserted_rows()
            for batch in reader:
                print(batch)

            # Or using explicit version range
            delta = ds.delta(begin_version=1, end_version=2)

            # Check a date checkpoint against the previously seen version.
            delta = ds.delta(
                begin_date=ds.versions()[0]["timestamp"], expected_begin_version=1
            )
        """
        builder = _DatasetDeltaBuilder(self._ds.delta())

        # Forward every argument as given: the Rust builder rejects conflicting
        # or half-set selections, which filtering here would hide.
        if compared_against is not None:
            builder = builder.compared_against_version(compared_against)
        if begin_version is not None:
            builder = builder.with_begin_version(begin_version)
        if end_version is not None:
            builder = builder.with_end_version(end_version)
        if begin_date is not None:
            builder = builder.with_begin_date(begin_date)
        if end_date is not None:
            builder = builder.with_end_date(end_date)
        if expected_begin_version is not None:
            builder = builder.with_expected_begin_version(expected_begin_version)
        if expected_end_version is not None:
            builder = builder.with_expected_end_version(expected_end_version)

        return builder.build()

    @property
    def optimize(self) -> "DatasetOptimizer":
        return DatasetOptimizer(self)

    @property
    def stats(self) -> "LanceStats":
        """
        **Experimental API**
        """
        return LanceStats(self._ds)

    @staticmethod
    def drop(
        base_uri: Union[str, Path],
        storage_options: Optional[Dict[str, str]] = None,
        ignore_not_found: Optional[bool] = None,
    ) -> None:
        """Delete a dataset and everything under ``base_uri``.

        To limit the damage a mistyped or misconfigured path can do, ``base_uri``
        must be a dataset root, meaning it holds a manifest that can be read, or a
        namespace declare/deregister marker. Anything else raises
        :class:`ValueError`, including a path that holds only data files or only
        unreadable manifests: such leftovers need an explicit storage-level delete.

        Note that a path which passes this check is deleted in full, including any
        unmanaged files kept next to the dataset.

        Parameters
        ----------
        base_uri : str or Path
            Root of the dataset to delete.
        storage_options : optional, dict
            Extra options for the storage backend.
        ignore_not_found : optional, bool
            If True, return successfully when ``base_uri`` does not exist.

        Raises
        ------
        ValueError
            If ``base_uri`` is not a Lance dataset root.
        """
        _Dataset.drop(str(base_uri), storage_options, ignore_not_found=ignore_not_found)

    def get_ivf_model(self, index_name: str):
        """Return the IVF model for a vector index.

        This directly forwards to the underlying Rust Dataset implementation
        and returns a ``PyIvfModel`` instance (see ``lance.indices``).

        Parameters
        ----------
        index_name : str
            The name of the vector index (e.g. ``"vector_idx"``).
        """
        return self._ds.get_ivf_model(index_name)

    def _default_vector_index_for_column(self, column: str) -> str:
        """Return the first index name that covers *column* and is IVF-based.

        Raises KeyError if no such index exists.
        """
        # Resolve column path to field id for describe_indices matching.
        lance_field = self._ds.lance_schema.field_case_insensitive(column)
        if lance_field is None:
            raise KeyError(f"No IVF index for column '{column}'")
        field_id = lance_field.id()

        indices = self.describe_indices()
        for idx in indices:
            if field_id in idx.fields:
                # Use index_stats to get the concrete IVF subtype.
                index_type = self.stats.index_stats(idx.name).get("index_type", "")
                if index_type.startswith("IVF"):
                    return idx.name
        raise KeyError(f"No IVF index for column '{column}'")

    def centroids(
        self,
        *,
        index_name: str | None = None,
        column: str | None = None,
    ):
        """Return IVF centroids for a given index/column.

        Parameters
        ----------
        index_name : str, optional
            Explicit index name.  If omitted, *column* must be provided.
        column : str, optional
            Column whose default IVF index should be inspected.
        """

        if index_name is None:
            if column is None:
                raise ValueError("Must provide 'index_name' or 'column'.")
            index_name = self._default_vector_index_for_column(column)

        ivf = self.get_ivf_model(index_name)
        if ivf is None:
            return None

        return ivf.centroids

    def initialize_mem_wal(
        self,
        *,
        maintained_indexes: Optional[List[str]] = None,
        bucket_column: Optional[str] = None,
        num_buckets: Optional[int] = None,
        identity_column: Optional[str] = None,
        unsharded: bool = False,
        durable_write: Optional[bool] = None,
        max_wal_buffer_size: Optional[int] = None,
        max_wal_flush_interval_ms: Optional[int] = None,
        max_memtable_size: Optional[int] = None,
        max_memtable_rows: Optional[int] = None,
        max_memtable_batches: Optional[int] = None,
        max_unflushed_memtable_bytes: Optional[int] = None,
        manifest_scan_batch_size: Optional[int] = None,
        backpressure_log_interval_ms: Optional[int] = None,
        stats_log_interval_ms: Optional[int] = None,
        hnsw_params: Optional[Dict[str, Dict[str, int]]] = None,
    ) -> None:
        """Initialize MemWAL on this dataset.

        Must be called once before any calls to `mem_wal_writer`. Append-only
        tables may omit primary-key metadata; primary keys are only required
        for primary-key lookup and last-write-wins deduplication workflows.

        At most one sharding mode may be selected: bucket sharding
        (``bucket_column`` + ``num_buckets``), identity sharding
        (``identity_column``), or ``unsharded``. With none selected, shards are
        managed manually by passing shard IDs to `mem_wal_writer`.

        Any writer-configuration keyword arguments (``durable_write``,
        ``max_memtable_size``, ``max_wal_flush_interval_ms``, etc. — the same
        knobs accepted by `mem_wal_writer`) are recorded as the default
        `~lance.mem_wal.ShardWriter` configuration in the MemWAL index, so
        every writer starts from the same defaults.

        Parameters
        ----------
        maintained_indexes : list of str, optional
            Names of existing indexes to keep updated as data is written
            through the MemWAL. Must reference indexes that already exist.
            Omitted (the default) keeps every index on the table updated,
            including ones created later; an empty list keeps none.
        hnsw_params : dict, optional
            Per-index HNSW build-parameter overrides recorded as writer-config
            defaults, keyed by maintained vector index name. Each value is a dict
            with any of ``num_edges`` (graph degree; level 0 keeps
            ``2 * num_edges``, equivalent to FAISS's ``M``), ``ef_construction``,
            and ``max_level``. Without an override an index uses the default
            parameters. These are writer config — they affect the MemTable a
            writer builds and may be overridden per-writer in
            :meth:`mem_wal_writer`.
        bucket_column : str, optional
            With ``num_buckets``, hash-bucket writes by this scalar column.
        num_buckets : int, optional
            Number of hash buckets (shards). Required with ``bucket_column``.
        identity_column : str, optional
            Shard by the raw value of this scalar column.
        unsharded : bool, default False
            Route every write to a single shard.

        Raises
        ------
        IOError
            - An entry in *maintained_indexes* does not exist on the dataset.
            - MemWAL has already been initialized on this dataset.
        ValueError
            More than one sharding mode was selected, or bucket sharding was
            given only one of ``bucket_column`` / ``num_buckets``.
        lance.commit.CommitConflictError
            A concurrent commit conflicts with this change. If ``retryable``
            is true, the change may succeed on the latest version. Call
            :meth:`LanceDataset.checkout_latest` before retrying.
        """
        self._ds.initialize_mem_wal(
            maintained_indexes=maintained_indexes,
            bucket_column=bucket_column,
            num_buckets=num_buckets,
            identity_column=identity_column,
            unsharded=unsharded,
            durable_write=durable_write,
            max_wal_buffer_size=max_wal_buffer_size,
            max_wal_flush_interval_ms=max_wal_flush_interval_ms,
            max_memtable_size=max_memtable_size,
            max_memtable_rows=max_memtable_rows,
            max_memtable_batches=max_memtable_batches,
            max_unflushed_memtable_bytes=max_unflushed_memtable_bytes,
            manifest_scan_batch_size=manifest_scan_batch_size,
            backpressure_log_interval_ms=backpressure_log_interval_ms,
            stats_log_interval_ms=stats_log_interval_ms,
            hnsw_params=hnsw_params,
        )

    def mem_wal_shard_snapshots(self) -> List["mem_wal.ShardSnapshot"]:
        """Return the flushed state of every MemWAL shard of this dataset.

        Each snapshot is read from the shard's latest manifest and lists its
        SSTables, except those this version of the dataset records as
        compacted into the base table. Pass them to
        `LsmScanner.from_snapshots` with this dataset, or use
        `LsmScanner.latest`, to read the base table plus every flushed row.
        Rows still in a writer's MemTable are not included.

        Returns
        -------
        list of ShardSnapshot
            One per shard with a manifest, ordered by shard ID. Empty when
            MemWAL has not been initialized on this dataset.
        """
        from .mem_wal import ShardSnapshot

        return [
            ShardSnapshot._from_raw(raw) for raw in self._ds.mem_wal_shard_snapshots()
        ]

    def mem_wal_index_details(self) -> Optional[Dict[str, Any]]:
        """Return the MemWAL index details, or ``None`` if not initialized.

        Returns
        -------
        dict or None
            A dict with ``num_shards``, ``maintained_indexes``,
            ``writer_config_defaults``, ``sharding_specs``, and ``dir_id``, or
            ``None`` when MemWAL has not been initialized on this dataset.
            ``dir_id`` names the MemWAL that commits recording compaction
            progress must carry.
        """
        return self._ds.mem_wal_index_details()

    def mem_wal_writer(
        self,
        shard_id: str,
        *,
        durable_write: Optional[bool] = None,
        max_wal_buffer_size: Optional[int] = None,
        max_wal_flush_interval_ms: Optional[int] = None,
        max_memtable_size: Optional[int] = None,
        max_memtable_rows: Optional[int] = None,
        max_memtable_batches: Optional[int] = None,
        max_unflushed_memtable_bytes: Optional[int] = None,
        manifest_scan_batch_size: Optional[int] = None,
        backpressure_log_interval_ms: Optional[int] = None,
        stats_log_interval_ms: Optional[int] = None,
        hnsw_params: Optional[Dict[str, Dict[str, int]]] = None,
    ) -> "mem_wal.ShardWriter":
        """Get a ShardWriter for the specified shard.

        `initialize_mem_wal` must be called before using this method.
        Explicit options override the defaults saved at initialization. The
        built-in defaults below apply to unset options and to tables initialized
        before writer defaults took effect. HNSW overrides replace the settings
        for the named index.
        Each shard is an independent write path; use different shard IDs
        to achieve parallel ingestion without writer contention.

        Parameters
        ----------
        shard_id : str
            UUID string identifying the write shard (e.g.
            ``str(uuid.uuid4())``).
        durable_write : bool, optional
            Whether to fsync WAL writes (default: ``True``).
        max_wal_buffer_size : int, optional
            Maximum WAL buffer size in bytes (default: 10 MB).
        max_wal_flush_interval_ms : int, optional
            Maximum WAL flush interval in milliseconds (default: 100). Must be
            between 1 and 60000; opening the writer fails otherwise.
        max_memtable_size : int, optional
            Maximum MemTable size in bytes (default: 256 MB).
        max_memtable_rows : int, optional
            Maximum rows per MemTable (default: 100 000).
        max_memtable_batches : int, optional
            Maximum batches per MemTable (default: 8 000).
        max_unflushed_memtable_bytes : int, optional
            Maximum unflushed bytes before backpressure (default: 1 GB).
        manifest_scan_batch_size : int, optional
            Batch size for manifest scans (default: 2).
        backpressure_log_interval_ms : int, optional
            Interval for backpressure log messages in milliseconds
            (default: 30 000).
        stats_log_interval_ms : int, optional
            Interval for statistics log messages in milliseconds
            (default: 60 000).  Pass ``0`` to disable.
        hnsw_params : dict, optional
            Per-index HNSW build-parameter overrides for the MemTable this
            writer builds, keyed by maintained vector index name. Each value is
            a dict with any of ``num_edges`` (graph degree; level 0 keeps
            ``2 * num_edges``, equivalent to FAISS's ``M``), ``ef_construction``,
            and ``max_level``. Without an override an index uses the default
            parameters.

        Returns
        -------
        ShardWriter
            A context-manager-compatible writer for the specified shard.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> import tempfile
        >>> import uuid
        >>> schema = pa.schema([
        ...     pa.field("id", pa.int64(), nullable=False,
        ...              metadata={"lance-schema:unenforced-primary-key": "true"}),
        ...     pa.field("val", pa.float32()),
        ... ])
        >>> with tempfile.TemporaryDirectory() as tmpdir:
        ...     ds = lance.write_dataset(
        ...         pa.table({"id": [1], "val": [0.1]}, schema=schema),
        ...         tmpdir,
        ...     )
        ...     ds.initialize_mem_wal()
        ...     shard_id = str(uuid.uuid4())
        ...     new_data = pa.table({"id": [2], "val": [0.2]}, schema=schema)
        ...     with ds.mem_wal_writer(shard_id) as writer:
        ...         writer.put(new_data)
        """
        import lance.mem_wal as _mw

        kwargs = {
            name: val
            for name, val in [
                ("durable_write", durable_write),
                ("max_wal_buffer_size", max_wal_buffer_size),
                ("max_wal_flush_interval_ms", max_wal_flush_interval_ms),
                ("max_memtable_size", max_memtable_size),
                ("max_memtable_rows", max_memtable_rows),
                ("max_memtable_batches", max_memtable_batches),
                ("max_unflushed_memtable_bytes", max_unflushed_memtable_bytes),
                ("manifest_scan_batch_size", manifest_scan_batch_size),
                ("backpressure_log_interval_ms", backpressure_log_interval_ms),
                ("stats_log_interval_ms", stats_log_interval_ms),
                ("hnsw_params", hnsw_params),
            ]
            if val is not None
        }
        raw = self._ds.mem_wal_writer(shard_id, **kwargs)
        return _mw.ShardWriter(raw)

    def tracked_files(
        self,
        *,
        min_version: Optional[int] = None,
        progress: Optional[Callable] = None,
    ) -> pa.RecordBatchReader:
        """Stream all files referenced by any manifest version of this dataset.

        Parameters
        ----------
        min_version : int, optional
            If set, only include manifests with version >= min_version.
        progress : callable, optional
            Called after each manifest is processed with two arguments:
            ``(manifests_processed: int, manifests_total: Optional[int])``.
            ``manifests_total`` is ``None`` until all manifest locations
            have been listed. Works well with ``tqdm``::

                from tqdm import tqdm
                pbar = tqdm(unit="manifest")
                def on_progress(processed, total):
                    if total is not None:
                        pbar.total = total
                    pbar.update(1)
                reader = ds.tracked_files(progress=on_progress)
                table = reader.read_all()
                pbar.close()

        Returns
        -------
        pyarrow.RecordBatchReader
            Schema:

            - **version** (int64): manifest version number
            - **base_uri** (dictionary<int32, utf8>): storage root URI
            - **path** (utf8): file path relative to ``base_uri``
            - **type** (dictionary<int8, utf8>): one of ``manifest``,
              ``data file``, ``deletion file``, ``transaction file``,
              ``index file``, ``blob file``

            Output order is non-deterministic. Read to completion before using
            the inventory. A named branch can be deleted or recreated during
            the scan, even after some batches arrive. Discard all rows on
            error. Progress alone does not signal success.
        """
        return self._ds.tracked_files(min_version=min_version, progress=progress)

    def all_files(self) -> pa.RecordBatchReader:
        """Stream all files physically present at this dataset's base URI.

        Returns a :class:`pyarrow.RecordBatchReader` with schema:

        - **base_uri** (dictionary<int32, utf8>): storage root URI
        - **path** (utf8): file path relative to ``base_uri``
        - **size_bytes** (int64): file size in bytes
        - **last_modified** (timestamp[us, UTC]): last modification time

        Only the primary object store is scanned; alternate ``base_paths``
        entries are not included.
        """
        return self._ds.all_files()


def _validate_n_jobs(n_jobs: Optional[int]) -> int:
    if n_jobs is None:
        return 1
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, int):
        raise TypeError(
            f"n_jobs must be an int or None, got {type(n_jobs).__name__}: {n_jobs!r}"
        )
    if n_jobs < 1:
        raise ValueError(f"n_jobs must be >= 1, got {n_jobs}")
    return n_jobs


def _ensure_parallel_write_supported(
    mode: str, unsupported: list[tuple[str, bool]]
) -> None:
    if mode != "overwrite":
        raise ValueError(
            f"n_jobs >= 2 currently only supports mode='overwrite', got {mode!r}."
        )
    set_options = sorted(name for name, is_set in unsupported if is_set)
    if set_options:
        raise ValueError(
            "n_jobs >= 2 cannot be combined with the following option(s): "
            f"{', '.join(set_options)}. Use n_jobs=1 to use them."
        )


def _validate_commit_lock(
    commit_lock: Optional[CommitLock], managed_versioning: bool
) -> None:
    if commit_lock is None:
        return
    if not callable(commit_lock):
        raise TypeError(f"commit_lock must be a function, got {type(commit_lock)}")
    if managed_versioning:
        raise ValueError("Omit commit_lock for a namespace-managed table")


def _normalize_column_groups(
    column_groups: Optional[Union[Literal["auto", "disabled"], int]],
) -> Optional[str]:
    if column_groups is None:
        return None
    if isinstance(column_groups, bool):
        raise TypeError(
            "column_groups must be 'auto', 'disabled', or a positive integer width"
        )
    if isinstance(column_groups, int):
        if column_groups <= 0:
            raise ValueError("column_groups width must be positive")
        return f"fixed:{column_groups}"
    if isinstance(column_groups, str):
        normalized = column_groups.strip().lower()
        if normalized in ("auto", "disabled"):
            return normalized
        if normalized.startswith("fixed:"):
            width = normalized.split(":", 1)[1]
            if width.isdigit() and int(width) > 0:
                return f"fixed:{int(width)}"
        raise ValueError(
            "column_groups must be 'auto', 'disabled', or a positive integer width"
        )
    raise TypeError(
        "column_groups must be 'auto', 'disabled', or a positive integer width"
    )


def _normalize_column_group_specs(
    group_specs: Sequence[Union[ColumnGroupSpec, Mapping[str, Any]]],
) -> List[Dict[str, Any]]:
    if isinstance(group_specs, (ColumnGroupSpec, Mapping, str, bytes)):
        raise TypeError(
            "group_specs must be a sequence of ColumnGroupSpec or mapping objects"
        )
    try:
        raw_specs = list(group_specs)
    except TypeError as exc:
        raise TypeError(
            "group_specs must be a sequence of ColumnGroupSpec or mapping objects"
        ) from exc
    if not raw_specs:
        raise ValueError("group_specs must not be empty")

    allowed = {"name", "version", "mode", "columns", "base_id"}
    normalized_specs = []
    for index, spec in enumerate(raw_specs):
        if isinstance(spec, ColumnGroupSpec):
            spec_dict = asdict(spec)
        elif isinstance(spec, Mapping):
            spec_dict = dict(spec)
        else:
            raise TypeError(
                f"group_specs[{index}] must be a ColumnGroupSpec or mapping, "
                f"got {type(spec).__name__}"
            )
        unknown = sorted(set(spec_dict) - allowed)
        if unknown:
            raise ValueError(
                f"group_specs[{index}] has unknown field(s): {', '.join(unknown)}"
            )
        missing = [
            key for key in ("name", "version", "columns") if key not in spec_dict
        ]
        if missing:
            raise ValueError(
                f"group_specs[{index}] is missing required field(s): "
                f"{', '.join(missing)}"
            )
        for key in ("name", "version", "mode"):
            if key in spec_dict and not isinstance(spec_dict[key], str):
                raise TypeError(f"group_specs[{index}].{key} must be a string")
        columns = spec_dict["columns"]
        if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
            raise TypeError(
                f"group_specs[{index}].columns must be a sequence of column names"
            )
        if not all(isinstance(column, str) for column in columns):
            raise TypeError(f"group_specs[{index}].columns must contain only strings")
        base_id = spec_dict.get("base_id")
        if base_id is not None and (
            isinstance(base_id, bool) or not isinstance(base_id, int)
        ):
            raise TypeError(f"group_specs[{index}].base_id must be an integer or None")
        spec_dict["columns"] = list(columns)
        spec_dict.setdefault("mode", "ensure")
        normalized_specs.append(spec_dict)
    return normalized_specs


def _index_u32(field: str, value: Any) -> int:
    """Validate an unsigned 32-bit id (group id, base id) at the API boundary."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{field} must be a non-negative integer, got {type(value).__name__}"
        )
    if value < 0 or value > 0xFFFFFFFF:
        raise ValueError(
            f"{field} must be in the unsigned 32-bit range 0..=4294967295, got {value}"
        )
    return value


def _index_owner_kwargs(column_group_id: Any) -> Dict[str, Any]:
    """Translate the public ``column_group_id`` argument for the native call.

    ``AUTO_COLUMN_GROUP_OWNER`` (the default) omits the keyword so the Rust
    builder applies its automatic ownership rule. An explicit ``None`` forces
    root/global ownership; the native binding cannot tell an omitted keyword
    from an explicit ``None``, so it is sent as the internal ``"global"``
    marker.
    """
    if column_group_id is AUTO_COLUMN_GROUP_OWNER:
        return {}
    if column_group_id is None:
        return {"column_group_id": "global"}
    return {"column_group_id": _index_u32("column_group_id", column_group_id)}


def _normalize_write_column_group_specs(
    specs: Optional[Sequence[Union[CreateColumnGroupSpec, Mapping[str, Any]]]],
) -> List[Dict[str, Any]]:
    """Normalize explicit column-group layout specs for a create or overwrite."""
    if specs is None:
        return []
    if isinstance(specs, (CreateColumnGroupSpec, Mapping, str, bytes)):
        raise TypeError(
            "column_group_specs must be a sequence of CreateColumnGroupSpec or "
            "mapping objects"
        )
    try:
        raw_specs = list(specs)
    except TypeError as exc:
        raise TypeError(
            "column_group_specs must be a sequence of CreateColumnGroupSpec or "
            "mapping objects"
        ) from exc

    allowed = {"name", "version", "columns", "base_id"}
    normalized_specs = []
    for index, spec in enumerate(raw_specs):
        if isinstance(spec, CreateColumnGroupSpec):
            spec_dict = {
                "name": spec.name,
                "version": spec.version,
                "columns": list(spec.columns),
                "base_id": spec.base_id,
            }
        elif isinstance(spec, Mapping):
            spec_dict = dict(spec)
        else:
            raise TypeError(
                f"column_group_specs[{index}] must be a CreateColumnGroupSpec or "
                "mapping, "
                f"got {type(spec).__name__}"
            )
        unknown = sorted(set(spec_dict) - allowed)
        if unknown:
            raise ValueError(
                f"column_group_specs[{index}] has unknown field(s): "
                f"{', '.join(unknown)}"
            )
        if "columns" not in spec_dict:
            raise ValueError(
                f"column_group_specs[{index}] is missing required fields: columns"
            )
        columns = spec_dict["columns"]
        if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
            raise TypeError(
                f"column_group_specs[{index}].columns must be a sequence of "
                "column names"
            )
        if not all(isinstance(column, str) for column in columns):
            raise TypeError(
                f"column_group_specs[{index}].columns must contain only strings"
            )
        for key in ("name", "version"):
            value = spec_dict.get(key)
            if value is not None and not isinstance(value, str):
                raise TypeError(
                    f"column_group_specs[{index}].{key} must be a string or None"
                )
        base_id = spec_dict.get("base_id")
        if base_id is not None:
            base_id = _index_u32(f"column_group_specs[{index}].base_id", base_id)
        normalized_specs.append(
            {
                "name": spec_dict.get("name"),
                "version": spec_dict.get("version"),
                "columns": list(columns),
                "base_id": base_id,
            }
        )
    return normalized_specs


def _normalize_regroup_request(request: Any) -> Dict[str, Any]:
    """Normalize an explicit regroup request for the native binding."""
    if request is None:
        raise ValueError(
            "regroup_column_groups requires an explicit RegroupColumnGroupsRequest; "
            "automatic regrouping was removed. Pass `source_groups` (the existing "
            "groups taking part) and `groups` (how their fields are partitioned "
            "into result groups)"
        )
    if isinstance(request, RegroupColumnGroupsRequest):
        source_groups = request.source_groups
        groups = request.groups
    elif isinstance(request, Mapping):
        allowed = {"source_groups", "groups"}
        unknown = sorted(set(request) - allowed)
        if unknown:
            raise ValueError(
                "regroup request has unknown field(s): " + ", ".join(unknown)
            )
        missing = [key for key in ("source_groups", "groups") if key not in request]
        if missing:
            raise ValueError(
                "regroup request is missing required field(s): " + ", ".join(missing)
            )
        source_groups = request["source_groups"]
        groups = request["groups"]
    elif hasattr(request, "source_groups") and hasattr(request, "groups"):
        source_groups = request.source_groups
        groups = request.groups
    else:
        raise TypeError(
            "regroup request must be a RegroupColumnGroupsRequest, a mapping with "
            "`source_groups` and `groups`, or an object with those attributes"
        )

    if isinstance(source_groups, (str, bytes)) or not isinstance(
        source_groups, Sequence
    ):
        raise TypeError(
            "regroup request `source_groups` must be a sequence of group ids"
        )
    normalized_sources = [
        _index_u32(f"source_groups[{index}]", group_id)
        for index, group_id in enumerate(source_groups)
    ]

    if isinstance(groups, (str, bytes, Mapping)) or not isinstance(groups, Sequence):
        raise TypeError(
            "regroup request `groups` must be a sequence of RegroupGroup or mappings"
        )
    allowed_group = {"columns", "retain", "name", "version", "base_id", "clear_base"}
    normalized_groups = []
    for index, group in enumerate(groups):
        if isinstance(group, RegroupGroup):
            group_dict = {
                "columns": list(group.columns),
                "retain": group.retain,
                "name": group.name,
                "version": group.version,
                "base_id": group.base_id,
                "clear_base": group.clear_base,
            }
        elif isinstance(group, Mapping):
            group_dict = dict(group)
        elif hasattr(group, "columns"):
            group_dict = {
                key: getattr(group, key)
                for key in (
                    "columns",
                    "retain",
                    "name",
                    "version",
                    "base_id",
                    "clear_base",
                )
                if hasattr(group, key)
            }
        else:
            raise TypeError(
                f"groups[{index}] must be a RegroupGroup or mapping, "
                f"got {type(group).__name__}"
            )
        unknown = sorted(set(group_dict) - allowed_group)
        if unknown:
            raise ValueError(
                f"groups[{index}] has unknown field(s): {', '.join(unknown)}"
            )
        if "columns" not in group_dict:
            raise ValueError(f"groups[{index}] is missing required field(s): columns")
        columns = group_dict["columns"]
        if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
            raise TypeError(
                f"groups[{index}].columns must be a sequence of column names"
            )
        if not all(isinstance(column, str) for column in columns):
            raise TypeError(f"groups[{index}].columns must contain only strings")
        retain = group_dict.get("retain")
        if retain is not None:
            retain = _index_u32(f"groups[{index}].retain", retain)
        base_id = group_dict.get("base_id")
        if base_id is not None:
            base_id = _index_u32(f"groups[{index}].base_id", base_id)
        for key in ("name", "version"):
            value = group_dict.get(key)
            if value is not None and not isinstance(value, str):
                raise TypeError(f"groups[{index}].{key} must be a string or None")
        clear_base = group_dict.get("clear_base", False)
        if not isinstance(clear_base, bool):
            raise TypeError(f"groups[{index}].clear_base must be a bool")
        normalized_groups.append(
            {
                "columns": list(columns),
                "retain": retain,
                "name": group_dict.get("name"),
                "version": group_dict.get("version"),
                "base_id": base_id,
                "clear_base": clear_base,
            }
        )
    return {"source_groups": normalized_sources, "groups": normalized_groups}


def write_dataset(
    data_obj: ReaderLike,
    uri: Optional[Union[str, Path, LanceDataset]] = None,
    schema: Optional[pa.Schema] = None,
    mode: str = "create",
    *,
    max_rows_per_file: int = 1024 * 1024,
    max_rows_per_group: int = 1024,
    max_bytes_per_file: int = 90 * 1024 * 1024 * 1024,
    n_jobs: Optional[int] = None,
    data_cache_bytes: Optional[int] = None,
    max_page_bytes: Optional[int] = None,
    commit_lock: Optional[CommitLock] = None,
    progress: Optional[FragmentWriteProgress] = None,
    storage_options: Optional[Dict[str, str]] = None,
    data_storage_version: Optional[
        Literal["stable", "2.0", "2.1", "2.2", "2.3", "next", "legacy", "0.1"]
    ] = None,
    use_legacy_format: Optional[bool] = None,
    enable_v2_manifest_paths: bool = True,
    enable_stable_row_ids: bool = False,
    enable_table_uuid: bool = False,
    enable_non_reusable_field_ids: bool = False,
    auto_cleanup_options: Optional[AutoCleanupConfig] = None,
    disable_transaction_file: bool = False,
    commit_message: Optional[str] = None,
    transaction_properties: Optional[Dict[str, str]] = None,
    initial_bases: Optional[List[DatasetBasePath]] = None,
    column_groups: Optional[Union[Literal["auto", "disabled"], int]] = None,
    column_group_specs: Optional[
        Sequence[Union[CreateColumnGroupSpec, Mapping[str, Any]]]
    ] = None,
    regroup_column_groups: bool = False,
    target_bases: Optional[List[str]] = None,
    target_all_bases: Optional[bool] = None,
    base_store_params: Optional[Dict[str, Dict[str, str]]] = None,
    external_blob_mode: Literal["reference", "ingest"] = "reference",
    allow_external_blob_outside_bases: bool = False,
    blob_pack_file_size_threshold: Optional[int] = None,
    namespace_client: Optional[LanceNamespace] = None,
    table_id: Optional[List[str]] = None,
    session: Optional[Session] = None,
) -> LanceDataset:
    """Write a given data_obj to the given uri

    Parameters
    ----------
    data_obj: Reader-like
        The data to be written. Acceptable types are:
        - Pandas DataFrame, Polars DataFrame
        - Pyarrow Table, RecordBatch, Dataset, Scanner, or RecordBatchReader
        - LanceDataset or LanceScanner. Blobs are copied. The write fails if a
          row to copy has an external Blob v2 value.
        - An object exposing the Arrow PyCapsule stream protocol (requires
          PyArrow 15.0 or later)
        - An iterable of Pyarrow RecordBatch (requires ``schema``)
        - A dict of columns, or a non-empty list of row dicts
        - A non-empty list of instances of the same Pydantic model class
        - Huggingface dataset
    uri: str, Path, LanceDataset, or None
        Where to write the dataset to (directory). If a LanceDataset is passed,
        the session will be reused.
        Either `uri` or (`namespace_client` + `table_id`) must be provided.
    schema: Schema, optional
        If specified, the input is converted or cast to this schema. For a
        pandas DataFrame it is used instead of the default pandas to arrow
        conversion. Input that cannot be cast to it raises an error.
    mode: str
        **create** - create a new dataset (raises if uri already exists).
        **overwrite** - create a new snapshot version
        **append** - create a new version that is the concat of the input and the
        latest version, or a new dataset if uri doesn't exist.
    max_rows_per_file: int, default 1024 * 1024
        The max number of rows to write before starting a new file
    max_rows_per_group: int, default 1024
        The max number of rows before starting a new group (in the same file)
    max_bytes_per_file: int, default 90 * 1024 * 1024 * 1024
        The max number of bytes to write before starting a new file. This is a
        soft limit. This limit is checked after each group is written, which
        means larger groups may cause this to be overshot meaningfully. This
        defaults to 90 GB, since we have a hard limit of 100 GB per file on
        object stores.
    n_jobs: int, optional, default None
        Maximum number of partitions written concurrently. Values greater than
        one require an in-memory ``pyarrow.Table``, ``mode="overwrite"``, and an
        effective data storage version of 2.1 or later. These requirements apply
        to empty and single-row tables as well. The table is split into nonempty
        contiguous partitions and committed as a single version, using the same
        conflict detection as a sequential overwrite. A partition failure aborts
        the write before publication. Lance attempts to remove the staged data
        files before returning the write error. ``None`` and ``1`` use sequential
        writing. Unsupported inputs, modes, and option combinations raise an error.
    data_cache_bytes : int, optional
        Total bytes to buffer for column data before writing pages. The budget
        is divided evenly across top-level columns. If not set, the current
        file writer uses 8 MiB per column. Ignored for legacy V1 files.
    max_page_bytes : int, optional
        Best-effort maximum page size in bytes. If not set, the current file
        writer uses its configured default. Ignored for legacy V1 files.
    commit_lock : CommitLock, optional
        A custom commit lock for stores without atomic commits. A managed
        namespace coordinates creation itself. Omit the lock when appending
        to or overwriting a managed table.
    progress: FragmentWriteProgress, optional
        *Experimental API*. Progress tracking for writing the fragment. Pass
        a custom class that defines hooks to be called when each fragment is
        starting to write and finishing writing.
    storage_options : optional, dict
        Extra options that make sense for a particular storage connection. This is
        used to store connection parameters like credentials, endpoint, etc.

        For writes involving additional base paths, a key of the form
        ``base_<id>.<key>`` applies ``<key>`` only to the base path with that
        id, overriding the unscoped options that every base inherits. For
        example ``{"account_key": "shared", "base_1.account_key": "abc"}``
        makes base 1 use ``account_key = abc`` while all other options are
        shared.
    data_storage_version: optional, str, default None
        The version of the data storage format to use. Newer versions are more
        efficient but require newer versions of Lance to read. ``None`` inherits
        the existing dataset's write version or uses the default format for a
        new dataset. On append, an explicit V2 version applies only to new files.
    use_legacy_format : optional, bool, default None
        Deprecated method for setting the data storage version. Use the
        `data_storage_version` parameter instead.
    enable_v2_manifest_paths : bool, optional
        If True, and this is a new dataset, uses the new V2 manifest paths.
        These paths provide more efficient opening of datasets with many
        versions on object stores. This parameter has no effect if the dataset
        already exists. To migrate an existing dataset, instead use the
        :meth:`LanceDataset.migrate_manifest_paths_v2` method. Default is True.
    enable_stable_row_ids : bool, optional
        Experimental parameter: if set to true, the writer will use stable row ids.
        A row then keeps the same id for its lifetime: compaction, update and merge
        insert relocate or rewrite the row without changing its id. This only
        applies to new datasets; a write to an existing dataset keeps that
        dataset's own setting.
    enable_table_uuid : bool, default False
        Assign a persistent UUID when creating a dataset. Existing datasets keep
        their setting. Upgrade all writers, including maintenance jobs, before
        enabling this feature. Older writers may refuse writes or lose the UUID.
    enable_non_reusable_field_ids : bool, default False
        If True, and this creates a new dataset, field IDs are never reused: a
        field added after another is dropped gets an ID above every ID the
        dataset has used. This only applies to new datasets; to enable it on an
        existing dataset, use
        :meth:`LanceDataset.migrate_to_non_reusable_field_ids`.
    auto_cleanup_options: optional, AutoCleanupConfig
        Config options for automatic cleanup of the dataset.
        If set, and this is a new dataset, old dataset versions will be automatically
        cleaned up according to this parameter.
        To add autocleaning to an existing dataset, use Dataset::update_config to set
        lance.auto_cleanup.interval and lance.auto_cleanup.older_than.
        Both parameters must be set to invoke autocleaning.
        If you do not set this parameter(default behavior),
        then no autocleaning will be performed.
        Note: this option only takes effect when creating a new dataset,
        it has no effect on existing datasets.
    disable_transaction_file: bool, default False
        If True, this write's commit stores its transaction only inline in the
        manifest and skips the separate file under ``_transactions/``, saving one
        object write. The transaction is inlined regardless of its size (up to
        4 GiB), so very large transactions grow the manifest. The new version
        gets a writer feature flag, so Lance releases older than 1.0.0 refuse to
        write to it. Later commits that leave this unset write the transaction
        file again and drop the flag. Readers older than Lance 14.0 return no
        transaction for such a version and cannot rebase a concurrent commit
        across it, so keep the transaction file when clients older than 14.0
        read transaction history or commit concurrently.
    commit_message: str, optional
        A message to associate with this commit. This message will be stored in the
        dataset's metadata and can be retrieved using read_transaction().
    transaction_properties: dict of str to str, optional
        Custom properties to associate with this transaction.
        Properties will be stored in the dataset's transaction
        and can be retrieved using read_transaction().
        If both `commit_message` and `properties` are provided, `commit_message` will
        override any "lance.commit.message" key in `properties`.
    initial_bases: list of DatasetBasePath, optional
        New base paths to register in the manifest. Only used in **CREATE mode**.
        Cannot be specified in APPEND or OVERWRITE modes.
    column_groups: {"auto", "disabled"} or int, optional
        Column-group layout for a newly created dataset. ``"auto"`` derives a
        group width from the schema; a positive integer groups that many
        top-level columns; ``None`` or ``"disabled"`` keeps the legacy
        ungrouped layout. Only used in **CREATE mode**; an overwrite of a
        column-group dataset takes its layout from ``column_group_specs``
        alone. Use :meth:`LanceDataset.add_columns_with_groups` (or
        :meth:`LanceDataset.add_columns`) to write columns after creation.
    column_group_specs: sequence of CreateColumnGroupSpec or dict, optional
        Explicit column-group layout for a grouped create or a grouped
        **overwrite**. Each spec names its ``columns`` and optionally its
        business ``name``/``version`` (both or neither: anonymous when absent)
        and data-only ``base_id`` (``None`` = dataset root; a create may name
        an id from ``initial_bases``, an overwrite only an already-registered
        base). The specs state the complete layout: every groupable top-level
        column belongs to exactly one group; blob and row-lineage columns stay
        ungrouped at the root.

        On **overwrite** of a dataset that carries column-group state
        (including one whose groups were all dropped), this list is required:
        the overwrite resets the table, clears the old groups and indices, and
        rebuilds definitions and per-group data files from the specs. A plain
        (un-grouped) table overwrites without groups and rejects specs. On
        **create**, a non-empty list defines the initial layout.
    regroup_column_groups: bool, default False
        Legacy automatic-regroup flag. Automatic regrouping was removed: a
        column-group table only changes its layout through an explicit
        :meth:`LanceDataset.regroup_column_groups` request. On a grouped table
        this flag is rejected for appends and overwrites, with an error pointing
        to the explicit request or ``column_group_specs``; on a plain
        (un-grouped) table it is ignored and never activates grouping
        implicitly. Default is False.
    target_bases: list of str, optional
        References to base paths where data should be written. Can be
        specified in all modes.

        A string equal to the dataset URI targets the dataset's primary
        storage. Every other string must match exactly one registered base,
        either by its name (e.g., "hot", "archive") or by its path URI (e.g.,
        "s3://bucket1/data"). A string that matches more than one base is
        rejected.

        **CREATE mode**: References must match bases in `initial_bases`
        **APPEND/OVERWRITE modes**: References must match bases in the existing manifest
    target_all_bases: bool, optional
        Write new data files round-robin across every base registered in the
        manifest. When True (include primary), the dataset's primary storage
        participates in the rotation as the first slot; when False, only the
        registered bases are used. Cannot be combined with ``target_bases``.
    base_store_params : dict of str to dict, optional
        Runtime-only object store parameters keyed by base path URI or URI
        prefix. Each key is a URI (e.g., "s3://bucket/path") and each value is
        a dict of storage options (credentials, endpoint, etc.) for the bases
        it matches; the most specific match applies. These are not persisted to
        the manifest. These take precedence over ``base_<id>.<key>`` entries in
        ``storage_options``. When no entry matches a base, the top-level
        ``storage_options`` is used as a fallback. When writing to a
        LanceDataset without ``storage_options``, each base uses the options
        the dataset reads it with.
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
    blob_pack_file_size_threshold: optional, int, default None
        Maximum size in bytes for blob v2 pack (.blob) sidecar files. When a pack
        file reaches this size, a new one is started. If not set, defaults to 1 GiB.
    namespace_client : optional, LanceNamespace
        A namespace client from which to fetch table location and storage options.
        Must be provided together with `table_id`. Cannot be used with `uri`.
        When provided, the table location will be fetched automatically from the
        namespace via describe_table(). Storage options will be automatically refreshed
        before they expire.
    table_id : optional, List[str]
        The table identifier when using a namespace (e.g., ["my_table"]).
        Must be provided together with `namespace_client`. Cannot be used with `uri`.

    Raises
    ------
    lance.commit.CommitConflictError
        A concurrent commit conflicts with this write. If ``retryable`` is true,
        the write may succeed on the latest version. When ``uri`` is a
        :class:`LanceDataset`, call :meth:`LanceDataset.checkout_latest` on it
        before retrying. A write to a path or to a namespace table opens the
        latest version itself, so it can be retried as is. A one-shot reader
        has to be created again for the retry.

    Examples
    --------
    >>> import tempfile
    >>> import lance
    >>> import pyarrow as pa
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     table = pa.table({"id": [1, 2, 3, 4]})
    ...     ds = lance.write_dataset(table, directory, mode="overwrite", n_jobs=2)
    ...     ds.count_rows()
    4

    Notes
    -----
    When using `namespace_client` and `table_id`:
    - The `uri` parameter is optional and will be fetched from the namespace
    - Storage options from describe_table() will be used automatically
    - Storage options provider will be created automatically for credential refresh
    - Initial storage options from describe_table() will be merged with
      any provided `storage_options`
    """
    # Validate that user provides either uri OR (namespace_client + table_id), not both
    has_uri = uri is not None
    has_namespace = namespace_client is not None or table_id is not None

    if has_uri and has_namespace:
        raise ValueError(
            "Cannot specify both 'uri' and 'namespace_client/table_id'. "
            "Please provide either 'uri' or both 'namespace_client' and 'table_id'."
        )
    elif not has_uri and not has_namespace:
        raise ValueError(
            "Must specify either 'uri' or both 'namespace_client' and 'table_id'."
        )

    n_jobs = _validate_n_jobs(n_jobs)
    partition_readers: list[pa.RecordBatchReader] = []
    if n_jobs > 1:
        if not isinstance(data_obj, pa.Table):
            raise TypeError(
                "n_jobs >= 2 is only supported for in-memory pyarrow.Table input, "
                f"got {type(data_obj).__name__}."
            )
        _ensure_parallel_write_supported(
            mode,
            unsupported=[
                ("schema", schema is not None),
                ("namespace_client", namespace_client is not None),
                ("table_id", table_id is not None),
                ("initial_bases", initial_bases is not None),
                ("column_group_specs", bool(column_group_specs)),
                ("target_bases", target_bases is not None),
                ("target_all_bases", target_all_bases is not None),
                ("base_store_params", base_store_params is not None),
                ("commit_lock", commit_lock is not None),
                ("progress", progress is not None),
                ("auto_cleanup_options", auto_cleanup_options is not None),
                ("commit_message", commit_message is not None),
                ("transaction_properties", transaction_properties is not None),
                ("enable_stable_row_ids", enable_stable_row_ids),
                ("external_blob_mode", external_blob_mode != "reference"),
                (
                    "allow_external_blob_outside_bases",
                    allow_external_blob_outside_bases,
                ),
                (
                    "blob_pack_file_size_threshold",
                    blob_pack_file_size_threshold is not None,
                ),
            ],
        )

        if data_obj.num_rows > 1:
            partition_size = -(-data_obj.num_rows // n_jobs)
            partition_readers = [
                _coerce_reader(data_obj.slice(offset, partition_size))
                for offset in range(0, data_obj.num_rows, partition_size)
            ]

    # Handle namespace-based dataset writing
    if namespace_client is not None:
        if table_id is None:
            raise ValueError(
                "Both 'namespace_client' and 'table_id' must be provided together."
            )

        # Implement write_into_namespace logic in Python
        # This follows the same pattern as the Rust implementation:
        # - CREATE mode: calls namespace.declare_table()
        # - APPEND/OVERWRITE mode: calls namespace.describe_table()
        # - Both modes: create storage options provider and merge storage options

        from .namespace import (
            DeclareTableRequest,
            DescribeTableRequest,
        )

        # Determine which namespace method to call based on mode. Some servers
        # vend credentials only when asked, and the write needs them to reach
        # the table's storage.
        if mode == "create":
            declare_request = DeclareTableRequest(
                id=table_id, location=None, vend_credentials=True
            )
            response = namespace_client.declare_table(declare_request)
        elif mode in ("append", "overwrite"):
            request = DescribeTableRequest(
                id=table_id, version=None, vend_credentials=True
            )
            response = namespace_client.describe_table(request)
        else:
            raise ValueError(f"Invalid mode: {mode}")

        # Get table location from response
        uri = response.location
        if not uri:
            raise ValueError(
                f"Namespace did not return a table location in {mode} response"
            )

        # Check if namespace manages versioning (commits go through namespace API)
        namespace_client_managed_versioning = (
            getattr(response, "managed_versioning", None) is True
        )

        # Use namespace storage options
        namespace_storage_options = response.storage_options

        # Merge namespace storage options with any existing options
        # Namespace options take precedence (same as Rust implementation)
        # Storage options provider will be created automatically in Rust
        if namespace_storage_options is not None:
            if storage_options is None:
                storage_options = dict(namespace_storage_options)
            else:
                merged_options = dict(storage_options)
                merged_options.update(namespace_storage_options)
                storage_options = merged_options
    elif table_id is not None:
        raise ValueError(
            "Both 'namespace_client' and 'table_id' must be provided together."
        )
    else:
        namespace_client_managed_versioning = False

    # A managed declaration already reserved the name. As in Rust, let the
    # namespace publish the initial version instead of abandoning the reservation.
    if namespace_client_managed_versioning and mode == "create":
        commit_lock = None
    _validate_commit_lock(commit_lock, namespace_client_managed_versioning)

    if use_legacy_format is not None:
        warnings.warn(
            "use_legacy_format is deprecated, use data_storage_version instead",
            DeprecationWarning,
        )
        if use_legacy_format:
            data_storage_version = "legacy"
        else:
            data_storage_version = "stable"

    reader = (
        partition_readers[0] if partition_readers else _coerce_reader(data_obj, schema)
    )
    _validate_schema(reader.schema)
    # TODO add support for passing in LanceDataset and LanceScanner here
    base_store_params = LanceDataset._inherit_base_store_params(uri, base_store_params)

    # Merge properties and commit_message with priority to commit_message
    merged_properties = _merge_message_to_properties(
        commit_message, transaction_properties
    )

    params = {
        "mode": mode,
        "max_rows_per_file": max_rows_per_file,
        "max_rows_per_group": max_rows_per_group,
        "max_bytes_per_file": max_bytes_per_file,
        "data_cache_bytes": data_cache_bytes,
        "max_page_bytes": max_page_bytes,
        "progress": progress,
        "storage_options": storage_options,
        "data_storage_version": data_storage_version,
        "enable_v2_manifest_paths": enable_v2_manifest_paths,
        "enable_stable_row_ids": enable_stable_row_ids,
        "enable_table_uuid": enable_table_uuid,
        "enable_non_reusable_field_ids": enable_non_reusable_field_ids,
        "auto_cleanup_options": auto_cleanup_options,
        "disable_transaction_file": disable_transaction_file,
        "transaction_properties": merged_properties,
        "initial_bases": initial_bases,
        "column_groups": _normalize_column_groups(column_groups),
        "column_group_specs": _normalize_write_column_group_specs(column_group_specs),
        "regroup_column_groups": regroup_column_groups,
        "target_bases": target_bases,
        "target_all_bases": target_all_bases,
        "base_store_params": base_store_params,
        "external_blob_mode": external_blob_mode,
        "allow_external_blob_outside_bases": allow_external_blob_outside_bases,
        "blob_pack_file_size_threshold": blob_pack_file_size_threshold,
        "session": session,
    }

    # Add namespace_client and table_id for storage options provider and managed
    # versioning. The storage options provider will be created automatically in Rust.
    if namespace_client is not None and table_id is not None:
        params["namespace_client"] = namespace_client
        params["table_id"] = table_id
        params["namespace_client_managed_versioning"] = (
            namespace_client_managed_versioning
        )

    if commit_lock:
        params["commit_handler"] = commit_lock

    source = uri if isinstance(uri, LanceDataset) else None
    if isinstance(uri, Path):
        uri = os.fspath(uri)
    elif isinstance(uri, LanceDataset):
        uri = uri._ds
    elif not isinstance(uri, str):
        raise TypeError(f"dest must be a str, Path, or LanceDataset. Got {type(uri)}")

    if n_jobs > 1:
        inner_ds = _write_dataset(
            reader, uri, params, additional_readers=partition_readers[1:]
        )
    else:
        inner_ds = _write_dataset(reader, uri, params)

    ds = LanceDataset.__new__(LanceDataset)
    ds._storage_options = storage_options
    ds._base_store_params = base_store_params
    ds._namespace_client = namespace_client
    ds._table_id = table_id
    ds._namespace_client_managed_versioning = namespace_client_managed_versioning
    LanceDataset._inherit_connection(ds, source)
    ds._ds = inner_ds
    ds._uri = inner_ds.uri
    ds._default_scan_options = None
    ds._read_params = None
    return ds


def _validate_schema(schema: pa.Schema):
    """
    Make sure the metadata is valid utf8
    """
    if schema.metadata is not None:
        _validate_metadata(schema.metadata)


def _validate_metadata(metadata: dict):
    """
    Make sure the metadata values are valid utf8 (can be nested)

    Raises ValueError if not valid utf8
    """
    for k, v in metadata.items():
        if isinstance(v, bytes):
            try:
                v.decode("utf8")
            except UnicodeDecodeError:
                raise ValueError(
                    f"Metadata key {k} is not valid utf8. "
                    "Consider base64 encode for generic binary metadata."
                )
        elif isinstance(v, dict):
            _validate_metadata(v)


def _merge_message_to_properties(
    commit_message: Optional[str],
    properties: Optional[Dict[str, str]],
) -> Optional[Dict[str, str]]:
    """
    handles merging commit_message into properties,
    prioritizing the commit_message if properties also has the same key
    """
    if properties is None and commit_message is None:
        return None

    merged_properties = properties.copy() if properties else {}
    if commit_message is not None:
        merged_properties[LANCE_COMMIT_MESSAGE_KEY] = commit_message
    return merged_properties


@_coerce_source.register(LanceDataset)
def _lance_dataset_source(data_obj: LanceDataset, schema=None) -> _WriteSource:
    # Capture the native dataset version and all default scan options once.
    return _coerce_source(data_obj.scanner(), schema)
