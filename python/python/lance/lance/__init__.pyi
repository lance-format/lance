#  Copyright (c) 2023. Lance Developers
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

from datetime import timedelta
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Literal,
    Mapping,
    NoReturn,
    Optional,
    Self,
    Sequence,
    Tuple,
    Union,
)
from uuid import UUID

import pyarrow as pa
from lance_namespace import LanceNamespace

from .._arrow.bf16 import BFloat16Array
from .._dataset.index import Index
from .._dataset.merge_insert import MergeInsertAnalysis
from .._dataset.refs import (
    Branch,
    BranchDeletionBlockers,
    BranchDeletionInspection,
    Tag,
    TransactionHistoryPage,
    Version,
    VersionRef,
)
from .._dataset.scanner import ColumnOrdering
from .._dataset.stats import DataStatistics
from .._dataset.transaction import (
    AlterColumn,
    DeleteResult,
    ExecuteResult,
    LanceOperation,
    Transaction,
    UpdateResult,
)
from ..commit import CommitLock
from ..dataset import LanceDataset
from ..fragment import (
    DataFile,
    FragmentMetadata,
)
from ..progress import FragmentWriteProgress as FragmentWriteProgress
from ..types import ColumnGroupSpec as ColumnGroupSpec
from ..types import ReaderLike as ReaderLike
from ..udf import BatchUDF as BatchUDF
from .bitmap import Bitmap as Bitmap
from .debug import format_fragment as format_fragment
from .debug import format_manifest as format_manifest
from .debug import format_schema as format_schema
from .debug import list_transactions as list_transactions
from .fragment import (
    DeletionFile as DeletionFile,
)
from .fragment import (
    RowIdMeta as RowIdMeta,
)
from .fragment import (
    RowIdSequence as RowIdSequence,
)
from .indices import IndexDescription as IndexDescription
from .indices import IndexLabelStatistics as IndexLabelStatistics
from .indices import IndexNGramStatistics as IndexNGramStatistics
from .indices import IndexScanStatistics as IndexScanStatistics
from .indices import IndexSegment as IndexSegment
from .indices import IndexTermStatistics as IndexTermStatistics
from .indices import ScalarIndexEvaluation as ScalarIndexEvaluation
from .optimize import (
    Compaction as Compaction,
)
from .optimize import (
    CompactionMetrics as CompactionMetrics,
)
from .optimize import (
    CompactionPlan as CompactionPlan,
)
from .optimize import (
    CompactionTask as CompactionTask,
)
from .optimize import (
    IndexSegmentResult as IndexSegmentResult,
)
from .optimize import (
    OptimizeIndexMerge as OptimizeIndexMerge,
)
from .optimize import (
    OptimizeIndexTask as OptimizeIndexTask,
)
from .optimize import (
    OptimizeIndices as OptimizeIndices,
)
from .optimize import (
    OptimizeIndicesPlan as OptimizeIndicesPlan,
)
from .optimize import (
    PackEvacuationMetrics as PackEvacuationMetrics,
)
from .optimize import (
    RewriteResult as RewriteResult,
)
from .schema import LanceSchema as LanceSchema
from .trace import TraceEvent as TraceEvent
from .trace import capture_trace_events as capture_trace_events
from .trace import shutdown_tracing as shutdown_tracing
from .trace import trace_to_chrome as trace_to_chrome

class MetricPoint:
    name: str
    kind: str
    attributes: Dict[str, str]
    value: Optional[float]
    buckets: Optional[List[Tuple[str, int]]]
    count: Optional[int]
    sum: Optional[float]

class MetricDescription:
    name: str
    kind: str
    unit: Optional[str]
    description: str

def register_lance_metrics_recorder() -> bool: ...
def lance_metrics_catalog() -> List[MetricDescription]: ...
def snapshot_lance_metrics(refresh_heap: bool = True) -> List[MetricPoint]: ...
def set_memory_observation(enabled: bool) -> None: ...

class FtsToken:
    text: str
    position: int
    def __repr__(self) -> str: ...

class InsertedRowsFilter:
    @property
    def field_ids(self) -> List[int]: ...
    @property
    def kind(self) -> Literal["exact", "bloom"]: ...
    @property
    def payload(self) -> bytes: ...
    @property
    def number_of_items(self) -> Optional[int]: ...
    @property
    def probability(self) -> Optional[float]: ...
    def might_contain(
        self, values: Union[pa.Array, pa.RecordBatch, pa.Table]
    ) -> List[bool]: ...

def tokenize(
    query: str,
    *,
    analyzer: Optional[Literal["text", "code"]] = None,
    base_tokenizer: Optional[str] = None,
    language: Optional[str] = None,
    max_token_length: Optional[int] = 40,
    lower_case: Optional[bool] = None,
    stem: Optional[bool] = None,
    remove_stop_words: Optional[bool] = None,
    custom_stop_words: Optional[List[str]] = None,
    ascii_folding: Optional[bool] = None,
    min_ngram_length: Optional[int] = None,
    max_ngram_length: Optional[int] = None,
    prefix_only: Optional[bool] = None,
    split_identifiers: Optional[bool] = None,
    split_on_numerics: Optional[bool] = None,
    preserve_original: Optional[bool] = None,
    index_operators: Optional[bool] = None,
) -> List[FtsToken]:
    """Tokenize an FTS query without an index.

    ``max_token_length`` is an exclusive limit in UTF-8 bytes, not characters.
    Tokens of this length or longer are removed. It defaults to 40; pass
    ``None`` to disable the limit.
    """
    ...

class CleanupStats:
    bytes_removed: int
    """Estimated bytes removed. May be a lower bound when
    ``bytes_removed_is_estimate`` is true."""
    bytes_removed_is_estimate: bool
    """True when ``bytes_removed`` may undercount: the fast path derives some
    sizes without listing."""
    old_versions: int
    data_files_removed: int
    transaction_files_removed: int
    index_files_removed: int
    deletion_files_removed: int
    column_manifests_removed: int
    """Immutable column-group manifest objects removed."""
    failed_deletes: int

class ExpireVersionsStats:
    versions_removed: int
    versions_retained: int
    bytes_removed: int
    failed_deletes: int

class ExpireVersionsPlan:
    versions: List[int]
    stats: ExpireVersionsStats
    tagged_but_kept: List[int]

class CleanupCandidateFile:
    path: str
    kind: str
    unverified: bool
    size_bytes: int

class CleanupReferencedBranch:
    name: str
    referenced_version: int
    cleanup_candidate: bool

class CleanupExplanation:
    read_version: int
    stats: CleanupStats
    candidate_files: List[CleanupCandidateFile]
    candidate_files_truncated: bool
    candidate_file_limit: int
    referenced_branches: List[CleanupReferencedBranch]
    warnings: List[str]

class FragmentAddColumnsCleanup:
    def cleanup(self) -> None: ...

class LanceFileWriteSummary:
    num_rows: int
    size_bytes: int

    def __repr__(self) -> str: ...

class LanceFileWriter:
    def __init__(
        self,
        path: str,
        schema: Optional[pa.Schema],
        data_cache_bytes: Optional[int],
        version: Optional[str],
        storage_options: Optional[Dict[str, str]],
        namespace_client: Optional[LanceNamespace],
        table_id: Optional[List[str]],
        keep_original_array: Optional[bool],
        max_page_bytes: Optional[int],
    ): ...
    def write_batch(self, batch: pa.RecordBatch) -> None: ...
    def finish(self) -> LanceFileWriteSummary: ...
    def add_schema_metadata(self, key: str, value: str) -> None: ...
    def add_global_buffer(self, data: bytes) -> int: ...

class BlobDescriptor:
    def __repr__(self) -> str: ...

class PackedBlobWriter:
    @property
    def blob_id(self) -> int: ...
    @property
    def path(self) -> str: ...
    @property
    def field(self) -> pa.Field: ...
    def write_blob(self, data: bytes) -> None: ...
    def write_blobs(
        self,
        payloads: Union[
            pa.BinaryArray,
            pa.LargeBinaryArray,
            pa.BinaryViewArray,
            pa.FixedSizeBinaryArray,
            pa.ChunkedArray,
        ],
    ) -> None: ...
    def finish(self) -> List[BlobDescriptor]: ...
    def finish_array(self, field_name: str) -> pa.StructArray: ...

class ManagedBlobWriter:
    @property
    def path(self) -> str: ...
    def write_blob(self, data: bytes) -> None: ...
    def write_blobs(
        self,
        payloads: Union[
            pa.BinaryArray,
            pa.LargeBinaryArray,
            pa.BinaryViewArray,
            pa.FixedSizeBinaryArray,
            pa.ChunkedArray,
        ],
    ) -> None: ...
    def finish(self) -> List[BlobDescriptor]: ...
    def finish_column(self, field_name: str) -> tuple[pa.Field, pa.StructArray]: ...

class DedicatedBlobWriter:
    @property
    def blob_id(self) -> int: ...
    @property
    def path(self) -> str: ...
    def write(self, data: bytes) -> None: ...
    def finish(self) -> BlobDescriptor: ...

class BlobDescriptorArrayBuilder:
    def __init__(self, column: str): ...
    @property
    def field(self) -> pa.Field: ...
    def extend_packed(
        self, blob_id: int, offsets: List[int], sizes: List[int]
    ) -> None: ...
    def append_dedicated(self, blob_id: int, size: int) -> None: ...
    def append_managed(
        self, uri: str, offset: int, size: int, *, base_id: Optional[int] = None
    ) -> None: ...
    def append(self, value: BlobDescriptor) -> None: ...
    def extend(self, values: List[BlobDescriptor]) -> None: ...
    def append_inline(self, data: bytes) -> None: ...
    def append_null(self) -> None: ...
    def finish(self) -> pa.Array: ...

class LanceFileSession:
    def __init__(
        self,
        base_path: str,
        storage_options: Optional[Dict[str, str]] = None,
        namespace_client: Optional[LanceNamespace] = None,
        table_id: Optional[List[str]] = None,
        *,
        session: Optional[_Session] = None,
    ): ...
    def open_reader(
        self, path: str, columns: Optional[List[str]] = None
    ) -> LanceFileReader: ...
    def open_writer(
        self,
        path: str,
        schema: Optional[pa.Schema] = None,
        data_cache_bytes: Optional[int] = None,
        version: Optional[str] = None,
        keep_original_array: Optional[bool] = None,
        max_page_bytes: Optional[int] = None,
    ) -> LanceFileWriter: ...
    def open_managed_blob_writer(
        self, *, base_id: Optional[int] = None
    ) -> ManagedBlobWriter: ...
    def open_packed_blob_writer(self, path: str, blob_id: int) -> PackedBlobWriter: ...
    def open_dedicated_blob_writer(
        self, path: str, blob_id: int
    ) -> DedicatedBlobWriter: ...
    def contains(self, path: str) -> bool: ...
    def list(self, path: Optional[str] = None) -> List[str]: ...
    def list_with_delimiter(
        self, path: Optional[str] = None
    ) -> tuple[List[str], List[str]]: ...
    def read_range(self, path: str, offset: int, length: int) -> bytes: ...
    def size(self, path: str) -> int: ...
    def delete_file(self, path: str) -> None: ...
    def upload_file(self, local_path: str, remote_path: str) -> None: ...
    def download_file(self, remote_path: str, local_path: str) -> None: ...

class LanceFileReader:
    def __init__(
        self,
        path: str,
        storage_options: Optional[Dict[str, str]],
        namespace_client: Optional[LanceNamespace],
        table_id: Optional[List[str]],
        columns: Optional[List[str]] = None,
        session: Optional[_Session] = None,
    ): ...
    def read_all(
        self, batch_size: int, batch_readahead: int
    ) -> pa.RecordBatchReader: ...
    def read_range(
        self, start: int, num_rows: int, batch_size: int, batch_readahead: int
    ) -> pa.RecordBatchReader: ...
    def take_rows(
        self, indices: List[int], batch_size: int, batch_readahead: int
    ) -> pa.RecordBatchReader: ...
    def read_global_buffer(self, index: int) -> bytes: ...
    def metadata(self) -> LanceFileMetadata: ...
    def file_statistics(self) -> LanceFileStatistics: ...
    def num_rows(self): ...

class LanceBufferDescriptor:
    position: int
    size: int

class LancePageMetadata:
    buffers: List[LanceBufferDescriptor]
    encoding: str

class LanceColumnMetadata:
    column_buffers: List[LanceBufferDescriptor]
    pages: List[LancePageMetadata]

class LanceFileMetadata:
    schema: pa.Schema
    num_rows: int
    num_data_bytes: int
    num_column_metadata_bytes: int
    num_global_buffer_bytes: int
    global_buffers: List[LanceBufferDescriptor]
    columns: List[LanceColumnMetadata]

class LanceFileStatistics:
    columns: List[LanceColumnStatistics]

class LanceColumnStatistics:
    num_pages: int
    size_bytes: int

class _StorageRegistry:
    """Resolves dataset URIs to object stores, exported as
    ``lance.StorageRegistry``.

    A new registry knows the built-in schemes. Pass it as
    ``Session(store_registry=...)`` to open URIs whose scheme is registered
    on it with ``lance.dataset(uri, session=...)``.
    """

    def __init__(self) -> None: ...
    def register_provider(self, scheme: str, provider: Any) -> None:
        """Register ``provider`` under ``scheme``.

        Registering a scheme again replaces its provider. Registering a
        built-in scheme such as ``"memory"`` overrides the built-in one.

        ``provider`` is an ``_StorageProvider`` or any object that
        implements the versioned provider protocol: a method
        ``__lance_object_store_provider__()`` that returns a ``PyCapsule``
        named ``lance_object_store_provider_abi_v1``, carrying a provider that
        follows version 1 of the ``lance-io-ffi`` interface. Version 1 is
        read-only, so writes through such a provider fail.

        Registration calls the protocol method once and keeps its own
        reference to the provider, so the capsule and the object that returned
        it may be dropped afterwards. The same capsule may be registered on
        several registries, for example through objects whose protocol method
        returns that capsule. Each registration holds its own reference, and
        all of them share one provider instance.
        """
        ...

class _Session:
    def __init__(
        self,
        index_cache_size_bytes: Optional[int] = None,
        metadata_cache_size_bytes: Optional[int] = None,
        index_cache_backend: Optional[str | Dict[str, Any]] = None,
        metadata_cache_backend: Optional[str | Dict[str, Any]] = None,
        store_registry: Optional[_StorageRegistry] = None,
        read_memory_limit: Optional[int] = None,
    ) -> None:
        """Create a Lance session.

        Cache backends may be backend URI strings such as
        ``"moka://?capacity=1048576"`` or dictionaries such as
        ``{"kind": "moka", "options": {"capacity": "1048576"}}``.
        ``index_cache_backend`` is mutually exclusive with
        ``index_cache_size_bytes``. ``metadata_cache_backend`` is mutually
        exclusive with ``metadata_cache_size_bytes``.

        ``store_registry`` is a ``lance.StorageRegistry`` that resolves
        the URIs of datasets opened with this session. It defaults to a registry
        with only the built-in schemes.

        ``read_memory_limit`` sets a soft read memory budget in bytes shared
        across datasets opened with this session. Reads wait while read-ahead
        would exceed the budget, though a reader holding no memory may
        temporarily exceed it (one query at a time) so oversized units and
        ``read_memory_limit=0`` still make forward progress. Index and metadata
        caches and already-emitted batches are not counted. ``None`` leaves
        reads unbounded.
        """
        ...
    def size_bytes(self) -> int: ...
    def read_memory_limit(self) -> Optional[int]:
        """Return the configured read memory budget in bytes, or ``None``."""
        ...
    def index_cache_size_bytes(self) -> int: ...
    def cache_diagnostics(
        self, refresh: bool = False, by_type: bool = False
    ) -> Dict[str, Dict[str, Any]]:
        """Inspect lifetime activity and backend accounting for both caches.

        The top-level keys are ``index`` and ``metadata``. Each value contains
        ``activity``, ``backend``, and ``utilization``. Unsupported backend
        measurements, unknown capacities, and utilization for zero capacity are
        represented by ``None``. Setting ``refresh`` requests backend maintenance
        before sampling. Setting ``by_type`` scans resident entries and adds a
        ``by_type`` dictionary with bounded activity and approximate occupancy.
        Either option may be more expensive.
        """
        ...
    def set_index_cache_capacity(self, capacity_bytes: int) -> None: ...
    def set_metadata_cache_capacity(self, capacity_bytes: int) -> None: ...

def read_blob_files(
    blob_files: List[Optional[LanceBlobFile]],
    *,
    io_parallelism: Optional[int] = None,
    io_buffer_size: Optional[int] = None,
    preserve_order: Optional[bool] = None,
) -> List[Tuple[int, Optional[bytes]]]: ...
def read_blob_file_ranges(
    requests: List[Tuple[Optional[LanceBlobFile], int, int]],
    *,
    io_parallelism: Optional[int] = None,
    io_buffer_size: Optional[int] = None,
    preserve_order: Optional[bool] = None,
) -> List[Tuple[int, Optional[bytes]]]: ...
def _evacuate_blob_packs(
    dataset: Any,
    *,
    columns: Optional[Iterable[str]] = None,
    min_dead_bytes_ratio: Optional[float] = None,
    min_reclaim_to_rewrite_ratio: Optional[float] = None,
    max_bytes_to_rewrite: Optional[int] = None,
    force: Optional[bool] = None,
) -> PackEvacuationMetrics: ...

class LanceBlobFile:
    def close(self): ...
    def is_closed(self) -> bool: ...
    def seek(self, offset: int): ...
    def tell(self) -> int: ...
    def size(self) -> int: ...
    def readall(self) -> bytes: ...
    def _read_up_to(self, size: int) -> bytes: ...
    def read_range(self, offset: int, length: int) -> bytes: ...
    def read_ranges(self, ranges: List[Tuple[int, int]]) -> List[bytes]: ...
    def read_into(self, b: bytearray) -> int: ...
    def set_buffer_size(self, buffer_size: int) -> None: ...
    def _range_submission_count(self) -> int: ...

class TagSnapshot:
    @property
    def contents(self) -> Tag: ...
    def update(
        self, reference: int | str | Tuple[Optional[str], Optional[int]]
    ) -> None: ...
    def publish(self, target: LanceDataset, metadata: Dict[str, str]) -> None: ...
    def delete(self) -> None: ...
    def close(self) -> None: ...

class _CheckedIndexedBm25:
    def __reduce__(self) -> NoReturn: ...
    @property
    def snapshot_identity(self) -> str: ...
    @property
    def segment_order(self) -> List[str]: ...
    def search_indexed_segments(
        self, segment_uuids: Sequence[str], *, segment_limit: int | None = None
    ) -> pa.RecordBatch: ...

class _Dataset:
    @property
    def uri(self) -> str: ...
    def __init__(
        self,
        uri: str,
        version: Optional[int | str] = None,
        block_size: Optional[int] = None,
        index_cache_size: Optional[int] = None,
        metadata_cache_size: Optional[int] = None,
        commit_handler: Optional[CommitLock] = None,
        storage_options: Optional[Dict[str, str]] = None,
        manifest: Optional[bytes] = None,
        metadata_cache_size_bytes: Optional[int] = None,
        index_cache_size_bytes: Optional[int] = None,
        **kwargs,
    ): ...
    def _with_read_params(
        self, read_params: Optional[Dict[str, Any]] = None
    ) -> _Dataset: ...
    def _reconfigure(
        self,
        block_size: Optional[int] = None,
        index_cache_size_bytes: Optional[int] = None,
        metadata_cache_size_bytes: Optional[int] = None,
        commit_lock: Optional[CommitLock] = None,
        session: Optional[_Session] = None,
        namespace_client: Optional[Any] = None,
        table_id: Optional[List[str]] = None,
        namespace_client_managed_versioning: bool = False,
        base_store_params: Optional[Dict[str, Dict[str, str]]] = None,
        storage_options: Optional[Dict[str, str]] = None,
    ) -> _Dataset: ...
    @property
    def schema(self) -> pa.Schema: ...
    @property
    def lance_schema(self) -> LanceSchema: ...
    def replace_schema_metadata(self, metadata: Dict[str, str]): ...
    def replace_field_metadata(self, field_name: str, metadata: Dict[str, str]): ...
    @property
    def data_storage_version(self) -> str: ...
    @property
    def has_stable_row_ids(self) -> bool: ...
    @property
    def snapshot_identity(self) -> str | None: ...
    def fts_global_statistics(
        self, query: PyFullTextQuery, *, index_name: Optional[str] = None
    ) -> bytes: ...
    def evaluate_assigned_scalar_filter(
        self,
        filter: str,
        *,
        index_name: str,
        expected_snapshot_identity: str,
        scope_fragments: Bitmap | Sequence[int],
        assigned_segments: Sequence[str | UUID],
    ) -> ScalarIndexEvaluation: ...
    def index_statistics(self, index_name: str) -> str: ...
    def checked_indexed_bm25(
        self,
        query: PyFullTextQuery,
        *,
        index_name: str,
        statistics: bytes,
        expected_snapshot_identity: str,
        max_import_bytes: int,
    ) -> _CheckedIndexedBm25: ...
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
    ) -> IndexScanStatistics: ...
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
    ) -> list[IndexScanStatistics]: ...
    def index_term_statistics(
        self, index_name: str, terms: Sequence[str]
    ) -> list[IndexTermStatistics]: ...
    def index_top_terms(
        self, index_name: str, limit: int
    ) -> list[IndexTermStatistics]: ...
    def index_label_statistics(
        self, index_name: str, labels: Sequence[Any]
    ) -> list[IndexLabelStatistics]: ...
    def index_ngram_statistics(
        self, index_name: str, ngrams: Sequence[str]
    ) -> list[IndexNGramStatistics]: ...
    def serialized_manifest(self) -> bytes: ...
    def base_paths(self) -> Dict[int, DatasetBasePath]: ...
    def describe_indices(self) -> List[IndexDescription]: ...
    def remap_row_addrs(self, addrs: pa.Array) -> Optional[pa.Array]: ...
    def scanner(
        self,
        columns: Optional[List[str]] = None,
        columns_with_transform: Optional[List[Tuple[str, str]]] = None,
        filter: Optional[str] = None,
        search_filter: Optional[PySearchFilter] = None,
        prefilter: Optional[bool] = None,
        limit: Optional[int] = None,
        offset: Optional[int] = None,
        nearest: Optional[Dict] = None,
        batch_size: Optional[int] = None,
        io_buffer_size: Optional[int] = None,
        batch_readahead: Optional[int] = None,
        fragment_readahead: Optional[int] = None,
        scan_in_order: Optional[bool] = None,
        fragments: Optional[List[_Fragment]] = None,
        index_segments: Optional[List[str]] = None,
        with_row_id: Optional[bool] = None,
        with_row_address: Optional[bool] = None,
        use_stats: Optional[bool] = None,
        substrait_filter: Optional[bytes] = None,
        fast_search: Optional[bool] = None,
        full_text_query: Optional[dict] = None,
        late_materialization: Optional[bool | List[str]] = None,
        blob_handling: Optional[str] = None,
        use_scalar_index: Optional[bool] = None,
        ignored_scalar_indices: Optional[List[str]] = None,
        include_deleted_rows: Optional[bool] = None,
        scan_stats_callback: Optional[Callable[[Any], None]] = None,
        strict_batch_size: Optional[bool] = None,
        order_by: Optional[List[Any]] = None,
        disable_scoring_autoprojection: Optional[bool] = None,
        substrait_aggregate: Optional[bytes] = None,
        row_addr_allowlist: Optional[bytes] = None,
        row_addr_blocklist: Optional[bytes] = None,
        minhash_query: Optional[Dict[str, str]] = None,
        ordered_results: Optional[bool] = None,
        ordered_index: Optional[str] = None,
        fragment_slices: Optional[List[Tuple[int, int, int]]] = None,
        scalar_index_policy: Optional[str] = None,
    ) -> _Scanner: ...
    def count_rows(self, filter: Optional[str] = None) -> int: ...
    def take(
        self,
        row_indices: Union[List[int], pa.Array, pa.ChunkedArray],
        columns: Optional[List[str]] = None,
        columns_with_transform: Optional[List[Tuple[str, str]]] = None,
        io_parallelism: Optional[int] = None,
    ) -> pa.RecordBatch: ...
    def take_rows(
        self,
        row_indices: Union[List[int], pa.Array, pa.ChunkedArray],
        columns: Optional[List[str]] = None,
        columns_with_transform: Optional[List[Tuple[str, str]]] = None,
        ignore_deletions: bool = False,
        missing_row_policy: Literal["ignore", "error"] = "ignore",
    ) -> pa.RecordBatch: ...
    def take_row_addrs(
        self,
        row_addrs: Union[List[int], pa.Array, pa.ChunkedArray],
        columns: Optional[List[str]] = None,
        columns_with_transform: Optional[List[Tuple[str, str]]] = None,
        ignore_deletions: bool = False,
        missing_row_policy: Literal["ignore", "error"] = "ignore",
    ) -> pa.RecordBatch: ...
    def take_blobs(
        self,
        row_ids: List[int],
        blob_column: str,
    ) -> List[Optional[LanceBlobFile]]: ...
    def take_blobs_by_addresses(
        self,
        row_addresses: List[int],
        blob_column: str,
    ) -> List[Optional[LanceBlobFile]]: ...
    def take_blobs_by_indices(
        self,
        row_indices: List[int],
        blob_column: str,
    ) -> List[Optional[LanceBlobFile]]: ...
    def read_blobs(
        self,
        row_ids: List[int],
        blob_column: str,
        io_buffer_size: Optional[int] = None,
        preserve_order: Optional[bool] = None,
    ) -> List[Tuple[int, Optional[bytes]]]: ...
    def read_blobs_by_addresses(
        self,
        row_addresses: List[int],
        blob_column: str,
        io_buffer_size: Optional[int] = None,
        preserve_order: Optional[bool] = None,
    ) -> List[Tuple[int, Optional[bytes]]]: ...
    def read_blobs_by_indices(
        self,
        row_indices: List[int],
        blob_column: str,
        io_buffer_size: Optional[int] = None,
        preserve_order: Optional[bool] = None,
    ) -> List[Tuple[int, Optional[bytes]]]: ...
    def read_blob_ranges(
        self,
        requests: List[Tuple[int, int, int]],
        blob_column: str,
        selector: Literal["ids", "addresses", "indices"],
        io_buffer_size: Optional[int] = None,
        preserve_order: Optional[bool] = None,
    ) -> List[Tuple[int, int, Optional[bytes]]]: ...
    def take_scan(
        self,
        row_slices: Iterable[Tuple[int, int]],
        columns: Optional[List[str]] = None,
        batch_readahead: int = 10,
    ) -> pa.RecordBatchReader: ...
    def alter_columns(
        self,
        alterations: List[AlterColumn],
        *,
        commit_message: Optional[str] = None,
    ): ...
    def merge(
        self,
        reader: pa.RecordBatchReader,
        left_on: str,
        right_on: str,
        *,
        commit_message: Optional[str] = None,
    ): ...
    def delete(
        self,
        predicate: str | bytes,
        conflict_retries: int | None = None,
        retry_timeout: timedelta | None = None,
        commit_message: str | None = None,
    ) -> DeleteResult: ...
    def update(
        self,
        updates: Dict[str, str],
        predicate: Optional[str | bytes] = None,
        conflict_retries: Optional[int] = None,
        retry_timeout: Optional[timedelta] = None,
        data_storage_version: Optional[str] = None,
        commit_message: Optional[str] = None,
    ) -> UpdateResult: ...
    def count_deleted_rows(self) -> int: ...
    def column_layout_stats(self) -> List[Dict[str, Any]]: ...
    def versions(
        self,
        offset: int = 0,
        limit: Optional[int] = None,
        descending: bool = False,
    ) -> List[Version]: ...
    def versions_before(
        self, before_version: int, limit: Optional[int] = None
    ) -> List[Version]: ...
    def _checkout_as_of(
        self, matches_timestamp: Callable[[int], bool]
    ) -> _Dataset | None: ...
    def count_versions(self) -> int: ...
    def transaction_history(
        self,
        limit: int,
        before_version: Optional[int] = None,
        property_keys: Optional[List[str]] = None,
    ) -> TransactionHistoryPage: ...
    def version_refs(self) -> List[VersionRef]: ...
    def uuid(self) -> Optional[str]: ...
    def manifest_info(self) -> ManifestInfo: ...
    def version(self) -> int: ...
    def read_snapshot(self) -> ReadSnapshot: ...
    def current_version(self) -> Version: ...
    def latest_version(self) -> int: ...
    def checkout_version(
        self, version: int | str | Tuple[Optional[str], Optional[int]]
    ) -> _Dataset: ...
    def checkout_latest(self) -> _Dataset: ...
    def shallow_clone(
        self,
        target_path: str,
        reference: Optional[int | str | Tuple[Optional[str], Optional[int]]] = None,
        storage_options: Optional[Dict[str, str]] = None,
    ) -> _Dataset: ...
    def deep_clone(
        self,
        target_path: str,
        reference: Optional[int | str | Tuple[Optional[str], Optional[int]]],
        storage_options: Optional[Dict[str, str]] = None,
        *,
        resume: bool = False,
    ) -> _Dataset: ...
    def restore(self, *, commit_message: Optional[str] = None) -> None: ...
    def restore_from(
        self, expected_latest_version: int, *, commit_message: Optional[str] = None
    ) -> None: ...
    def cleanup_old_versions(
        self,
        older_than_micros: Optional[int] = None,
        retain_versions: Optional[int] = None,
        delete_unverified: Optional[bool] = None,
        error_if_tagged_old_versions: Optional[bool] = None,
        delete_rate_limit: Optional[int] = None,
        versions: Optional[List[int]] = None,
        delete_concurrency: Optional[int] = None,
        keep_one_micros: Optional[Tuple[int, int]] = None,
        policy_json: Optional[str] = None,
        unverified_min_age: Optional[timedelta] = None,
    ) -> CleanupStats: ...
    def explain_cleanup_old_versions(
        self,
        older_than_micros: Optional[int] = None,
        retain_versions: Optional[int] = None,
        delete_unverified: Optional[bool] = None,
        error_if_tagged_old_versions: Optional[bool] = None,
        delete_rate_limit: Optional[int] = None,
        versions: Optional[List[int]] = None,
        include_files: bool = False,
        max_files: int = 1000,
        keep_one_micros: Optional[Tuple[int, int]] = None,
        policy_json: Optional[str] = None,
        unverified_min_age: Optional[timedelta] = None,
    ) -> CleanupExplanation: ...
    def get_version(self, tag: str) -> int: ...
    # Tag operations
    def observe_tag(self, tag: str) -> TagSnapshot: ...
    def get_tag(self, tag: str) -> Tag: ...
    def tags(self) -> Dict[str, Tag]: ...
    def tags_page(
        self, limit: int, start_after: str | None
    ) -> tuple[dict[str, Tag], str | None]: ...
    def tags_ordered(self, order: Optional[str]) -> List[Tuple[str, Tag]]: ...
    def create_tag(
        self,
        tag: str,
        reference: Optional[int | str | Tuple[Optional[str], Optional[int]]] = None,
        *,
        metadata: Optional[Dict[str, str]] = None,
    ) -> None: ...
    def delete_tag(self, tag: str): ...
    def update_tag(
        self,
        tag: str,
        reference: Optional[int | str | Tuple[Optional[str], Optional[int]]] = None,
    ): ...
    def replace_tag_metadata(
        self,
        tag: str,
        metadata: Dict[str, str],
    ) -> None: ...
    # Branch operations
    def get_branch(self, branch: str) -> Branch: ...
    def branch_deletion_blockers(self, branch: str) -> BranchDeletionBlockers: ...
    def inspect_branch_deletion(self, branch: str) -> BranchDeletionInspection: ...
    def delete_branch_if_matches(
        self, branch: str, branch_identifier: list[tuple[int, str]]
    ) -> None: ...
    def branches(self) -> Dict[str, Branch]: ...
    def branches_page(
        self, limit: int, start_after: str | None
    ) -> tuple[dict[str, Branch], str | None]: ...
    def branches_ordered(self, order: Optional[str]) -> List[Tuple[str, Branch]]: ...
    def create_branch(
        self,
        branch: str,
        reference: Optional[int | str | Tuple[Optional[str], Optional[int]]] = None,
        storage_options: Optional[Dict[str, str]] = None,
        *,
        metadata: Optional[Dict[str, str]] = None,
    ) -> _Dataset: ...
    def delete_branch(self, branch: str) -> None: ...
    def replace_branch_metadata(
        self,
        branch: str,
        metadata: Dict[str, str],
    ) -> None: ...
    def optimize_indices(self, **kwargs): ...
    def start_tracking_index_minor_versions(self) -> None: ...
    def cleanup_frag_reuse_index(
        self, *, commit_message: Optional[str] = None
    ) -> None: ...
    def validate_vector_index(
        self, column: str, index_type: str, metric: str
    ) -> None: ...
    def create_index(
        self,
        columns: List[str],
        index_type: str,
        name: Optional[str] = None,
        replace: Optional[bool] = None,
        train: Optional[bool] = None,
        storage_options: Optional[Dict[str, str]] = None,
        kwargs: Optional[Dict[str, Any]] = None,
        *,
        commit_message: Optional[str] = None,
        base_id: Optional[int] = None,
        column_group_id: Optional[Union[int, str]] = None,
    ): ...
    # `column_group_id`: omitted/None = automatic ownership; `"global"` (the
    # internal marker the Python wrapper sends for an explicit `None`) = force
    # root/global; an integer = require that column group.
    def drop_index(self, name: str, *, commit_message: Optional[str] = None): ...
    def prewarm_index(
        self,
        name: str,
        *,
        with_position: bool = False,
        index_segments: Optional[List[str]] = None,
    ): ...
    def plan_index_segment_merge(
        self,
        index_name: str,
        segments_per_task: int,
        max_segments_to_merge: Optional[int] = None,
    ) -> str: ...
    def execute_index_merge_task(self, plan: str, task_id: int) -> str: ...
    def commit_index_merge_results(self, plan: str, results: List[str]) -> None: ...
    def merge_existing_index_segments(self, segments: List[Index]) -> Index: ...
    def commit_existing_index_segments(
        self,
        index_name: str,
        column: str,
        segments: List[Union[IndexSegment, Index]],
        *,
        commit_message: Optional[str] = None,
    ) -> None: ...
    def count_fragments(self) -> int: ...
    def fragment_ids(self, filter: Optional[Union[str, bytes]] = None) -> Bitmap: ...
    def serialize_partial_state(self, slices: List[Tuple[int, int, int]]) -> bytes: ...
    def num_small_files(self, max_rows_per_group: int) -> int: ...
    def data_stats(self, *, include_blob_objects: bool = False) -> DataStatistics: ...
    def get_fragments(
        self, filter: Optional[Union[str, bytes]] = None
    ) -> List[_Fragment]: ...
    def get_fragment(self, fragment_id: int) -> Optional[_Fragment]: ...
    def index_cache_entry_count(self) -> int: ...
    def index_cache_hit_rate(self) -> float: ...
    def session(self) -> _Session: ...
    @staticmethod
    def drop(
        dest: str,
        storage_options: Optional[Dict[str, str]] = None,
        ignore_not_found: Optional[bool] = None,
    ): ...
    @staticmethod
    def commit(
        dest: str | _Dataset,
        operation: LanceOperation.BaseOperation,
        read_version: Optional[int] = None,
        commit_lock: Optional[CommitLock] = None,
        storage_options: Optional[Dict[str, str]] = None,
        enable_v2_manifest_paths: Optional[bool] = None,
        detached: Optional[bool] = None,
        max_retries: Optional[int] = None,
        enable_stable_row_ids: Optional[bool] = None,
        commit_timeout: Optional[timedelta] = None,
        base_store_params: Optional[Dict[str, Dict[str, str]]] = None,
        enable_table_uuid: bool = False,
        read_snapshot: Optional[ReadSnapshot] = None,
        **kwargs,
    ) -> _Dataset: ...
    @staticmethod
    def commit_transaction(
        dest: str | _Dataset,
        transaction: Transaction,
        commit_lock: Optional[CommitLock] = None,
        storage_options: Optional[Dict[str, str]] = None,
        enable_v2_manifest_paths: Optional[bool] = None,
        detached: Optional[bool] = None,
        max_retries: Optional[int] = None,
        enable_stable_row_ids: Optional[bool] = None,
        namespace_client: Optional[LanceNamespace] = None,
        table_id: Optional[List[str]] = None,
        namespace_client_managed_versioning: bool = False,
        commit_timeout: Optional[timedelta] = None,
        append_idempotency_property: Optional[str] = None,
        base_store_params: Optional[Dict[str, Dict[str, str]]] = None,
        enable_table_uuid: bool = False,
        read_snapshot: Optional[ReadSnapshot] = None,
    ) -> _Dataset: ...
    @staticmethod
    def commit_batch(
        dest: str | _Dataset,
        transactions: Sequence[Transaction],
        commit_lock: Optional[CommitLock] = None,
        storage_options: Optional[Dict[str, str]] = None,
        enable_v2_manifest_paths: Optional[bool] = None,
        detached: Optional[bool] = None,
        max_retries: Optional[int] = None,
        commit_timeout: Optional[timedelta] = None,
        base_store_params: Optional[Dict[str, Dict[str, str]]] = None,
    ) -> Tuple[_Dataset, Transaction]: ...
    def validate(self): ...
    def migrate_manifest_paths_v2(self): ...
    def migrate_to_stable_row_ids(self) -> None: ...
    def migrate_to_non_reusable_field_ids(self) -> None: ...
    def drop_columns(
        self, columns: List[str], *, commit_message: Optional[str] = None
    ): ...
    def add_columns_from_reader(
        self,
        reader: pa.RecordBatchReader,
        batch_size: Optional[int] = None,
        *,
        commit_message: Optional[str] = None,
    ): ...
    def add_columns(
        self,
        transforms: Dict[str, str] | BatchUDF | ReaderLike,
        read_columns: Optional[List[str]] = None,
        batch_size: Optional[int] = None,
        *,
        commit_message: Optional[str] = None,
    ): ...
    def add_columns_with_schema(
        self, schema: pa.Schema, *, commit_message: Optional[str] = None
    ): ...
    def add_columns_from_reader_with_groups(
        self,
        reader: pa.RecordBatchReader,
        group_name: str,
        group_version: str,
        mode: str,
        columns: Optional[List[str]] = None,
        base_id: Optional[int] = None,
        batch_size: Optional[int] = None,
    ): ...
    def add_columns_with_groups(
        self,
        transforms: Dict[str, str] | BatchUDF | ReaderLike,
        group_name: str,
        group_version: str,
        mode: str,
        columns: Optional[List[str]] = None,
        base_id: Optional[int] = None,
        read_columns: Optional[List[str]] = None,
        batch_size: Optional[int] = None,
    ): ...
    def add_columns_from_reader_with_group_specs(
        self,
        reader: pa.RecordBatchReader,
        group_specs: Sequence[ColumnGroupSpec | Mapping[str, Any]],
        batch_size: Optional[int] = None,
    ): ...
    def add_columns_with_group_specs(
        self,
        transforms: Dict[str, str] | BatchUDF | ReaderLike,
        group_specs: Sequence[ColumnGroupSpec | Mapping[str, Any]],
        read_columns: Optional[List[str]] = None,
        batch_size: Optional[int] = None,
    ): ...
    def list_column_groups(self) -> List[Dict[str, Any]]: ...
    def drop_column_group(self, name: str, version: str) -> None: ...
    def name_column_group(self, group_id: int, name: str, version: str) -> None: ...
    def move_column_group(self, name: str, version: str, target_base: int) -> None: ...
    def regroup_column_groups(
        self, request: Dict[str, Any]
    ) -> Optional[Dict[str, int]]: ...
    def move_index_to_base(self, name: str, base_id: int) -> None: ...
    def move_index_to_root(self, name: str) -> None: ...
    def index_artifacts(self, version: Optional[int] = None) -> Dict[str, Any]: ...
    def index_artifact_diff(
        self, from_version: int, to_version: int
    ) -> Dict[str, Any]: ...
    def read_transaction(self, version: int) -> Optional[Transaction]: ...
    def get_transactions(
        self, recent_transactions=10
    ) -> List[Optional[Transaction]]: ...
    def find_duplicate_pairs(
        self,
        column: str,
        distance_threshold: float,
        *,
        memory_limit: Optional[int] = None,
        max_concurrency: Optional[int] = None,
    ) -> pa.RecordBatchReader: ...
    def find_duplicate_pairs_in_partition(
        self,
        column: str,
        segment_id: str,
        partition_id: int,
        distance_threshold: float,
        *,
        memory_limit: Optional[int] = None,
        max_concurrency: Optional[int] = None,
    ) -> pa.RecordBatchReader: ...
    def hamming_clustering_for_ivf_partition(
        self,
        index_name: str,
        partition_id: int,
        hamming_threshold: int,
        index_segments: Optional[List[str]] = None,
    ) -> pa.RecordBatchReader: ...
    def get_ivf_partition_info(
        self,
        index_name: str,
        index_segments: Optional[List[str]] = None,
    ) -> List[dict]: ...
    def hamming_clustering_for_sample(
        self,
        column: str,
        sample_size: Optional[int],
        hamming_threshold: int,
    ) -> pa.RecordBatchReader: ...
    def hamming_clustering_for_range(
        self,
        column: str,
        fragment_id: int,
        start_row: int,
        num_rows: int,
        hamming_threshold: int,
    ) -> pa.RecordBatchReader: ...

class _MergeInsertBuilder:
    def _analyze_plan_report_dataset(self, source: _Dataset) -> MergeInsertAnalysis: ...
    def _analyze_plan_report_replayable(
        self, schema: pa.Schema, factory: Callable[[], pa.RecordBatchReader]
    ) -> MergeInsertAnalysis: ...
    def _analyze_plan_report(
        self, new_data: pa.RecordBatchReader, is_materialized: bool
    ) -> MergeInsertAnalysis: ...
    def __init__(self, dataset: _Dataset, on: str | Iterable[str]): ...
    def when_matched_update_all(self, condition: Optional[str] = None) -> Self: ...
    def when_matched_fail(self) -> Self: ...
    def when_not_matched_insert_all(self) -> Self: ...
    def when_not_matched_by_source_delete(self, expr: Optional[str] = None) -> Self: ...
    def write_mode(
        self, mode: Literal["auto", "rewrite_rows", "rewrite_columns"]
    ) -> Self: ...
    def data_storage_version(self, version: str) -> Self: ...
    def commit_message(self, message: str) -> Self: ...
    def target_bases(self, bases: list[str]) -> Self: ...
    def target_all_bases(self, include_primary: bool = True) -> Self: ...
    def execute(self, new_data: pa.RecordBatchReader) -> ExecuteResult: ...
    def execute_batches(self, new_data: pa.RecordBatchReader) -> ExecuteResult: ...
    def execute_dataset(self, source: _Dataset) -> ExecuteResult: ...
    def analyze_plan_dataset(self, source: _Dataset) -> str: ...
    def execute_replayable(
        self, schema: pa.Schema, factory: Callable[[], pa.RecordBatchReader]
    ) -> ExecuteResult: ...
    def analyze_plan_replayable(
        self, schema: pa.Schema, factory: Callable[[], pa.RecordBatchReader]
    ) -> str: ...
    def execute_uncommitted(
        self, new_data: pa.RecordBatchReader
    ) -> tuple[Transaction, ExecuteResult]: ...
    def execute_uncommitted_dataset(
        self, source: _Dataset
    ) -> tuple[Transaction, ExecuteResult]: ...
    def execute_uncommitted_batches(
        self, new_data: pa.RecordBatchReader
    ) -> tuple[Transaction, ExecuteResult]: ...

class _AggregateSplitPlan:
    @property
    def splits(self) -> list[list[tuple[int, int, int]]]: ...
    @property
    def partial_schema(self) -> pa.Schema: ...
    def merge(self, partials: pa.RecordBatchReader) -> pa.RecordBatchReader: ...

class _Scanner:
    @property
    def schema(self) -> pa.Schema: ...
    def explain_plan(self, verbose: bool) -> str: ...
    def analyze_plan(self, count_rows: bool = False) -> str: ...
    def count_rows(self) -> int: ...
    def without_pagination_and_ordering(self) -> _Scanner: ...
    def take_sorted_positions(
        self, positions: list[int]
    ) -> tuple[list[pa.RecordBatch], int]: ...
    def _with_fragment_id(self) -> tuple[_Scanner, str]: ...
    def plan_splits(
        self,
        max_rows: int | None = None,
        max_bytes: int | None = None,
        *,
        indexed_max_fragments: int | None = None,
        unindexed_max_fragments: int | None = None,
        unindexed_max_rows: int | None = None,
        unindexed_max_bytes: int | None = None,
    ) -> list[list[tuple[int, int, int]]]: ...
    def plan_aggregate_splits(
        self,
        max_rows: int | None = None,
        max_bytes: int | None = None,
        *,
        indexed_max_fragments: int | None = None,
        unindexed_max_fragments: int | None = None,
        unindexed_max_rows: int | None = None,
        unindexed_max_bytes: int | None = None,
    ) -> _AggregateSplitPlan: ...
    def execute_aggregate_split(
        self, split: list[tuple[int, int, int]]
    ) -> pa.RecordBatchReader: ...
    def _read_with_total_hits(
        self, up_to: int | None = None
    ) -> tuple[pa.RecordBatchReader, int, Literal["eq", "gte"]]: ...
    def _read_page(
        self, page_size: int, page_token: str | None = None
    ) -> tuple[pa.RecordBatchReader, str | None]: ...
    def logical_blob_schema(self) -> pa.Schema: ...
    def to_logical_blobs(self) -> pa.RecordBatchReader: ...
    def to_pyarrow(self, output_limit: int | None = None) -> pa.RecordBatchReader: ...

class _Fragment:
    @staticmethod
    def create_from_file(
        filename: str,
        dataset: _Dataset,
        fragment_id: int,
    ) -> FragmentMetadata: ...
    @staticmethod
    def create(
        dataset_uri: str,
        fragment_id: Optional[int],
        reader: ReaderLike,
        **kwargs,
    ): ...
    def id(self) -> int: ...
    def metadata(self) -> FragmentMetadata: ...
    def count_rows(self, _filter: Optional[str] = None) -> int: ...
    def take(
        self,
        row_indices: List[int],
        columns: Optional[Union[List[str], Dict[str, str]]],
    ) -> pa.RecordBatch: ...
    def scanner(
        self,
        columns: Optional[List[str]] = None,
        columns_with_transform: Optional[List[Tuple[str, str]]] = None,
        batch_size: Optional[int] = None,
        filter: Optional[str] = None,
        limit: Optional[int] = None,
        offset: Optional[int] = None,
        with_row_id: Optional[bool] = None,
        with_row_address: Optional[bool] = None,
        batch_readahead: Optional[int] = None,
        blob_handling: Optional[str] = None,
        order_by: Optional[List[Any]] = None,
        use_scalar_index: Optional[bool] = None,
        ignored_scalar_indices: Optional[List[str]] = None,
        io_buffer_size: Optional[int] = None,
        late_materialization: Optional[bool | List[str]] = None,
        include_deleted_rows: Optional[bool] = None,
        batch_size_bytes: Optional[int] = None,
        strict_batch_size: Optional[bool] = None,
        substrait_filter: Optional[bytes] = None,
        scan_stats_callback: Optional[Callable[[Any], None]] = None,
    ) -> _Scanner: ...
    def add_columns_from_reader(
        self,
        reader: ReaderLike,
        batch_size: Optional[int],
    ) -> Tuple[FragmentMetadata, LanceSchema]: ...
    def add_columns_from_reader_with_cleanup(
        self,
        reader: ReaderLike,
        batch_size: Optional[int] = None,
    ) -> Tuple[FragmentMetadata, LanceSchema, FragmentAddColumnsCleanup]: ...
    def add_columns(
        self,
        transforms: Dict[str, str] | BatchUDF | ReaderLike,
        read_columns: Optional[List[str]],
        batch_size: Optional[int],
    ) -> Tuple[FragmentMetadata, LanceSchema]: ...
    def add_columns_with_cleanup(
        self,
        transforms: Dict[str, str] | BatchUDF | ReaderLike,
        read_columns: Optional[List[str]] = None,
        batch_size: Optional[int] = None,
    ) -> Tuple[FragmentMetadata, LanceSchema, FragmentAddColumnsCleanup]: ...
    def update_columns_from_stream(
        self,
        reader: pa.RecordBatchReader,
        batch_size: Optional[int] = None,
        with_offsets: bool = False,
    ) -> Tuple[FragmentMetadata, List[int], Optional[bytes]]: ...
    def write_overlay(self, columns: List[str]) -> _OverlayWriter: ...
    def delete(self, predicate: str) -> Optional[_Fragment]: ...
    def delete_rows(self, offsets: List[int]) -> Optional[_Fragment]: ...
    def schema(self) -> pa.Schema: ...
    def data_files(self) -> List[DataFile]: ...
    def deletion_file(self) -> Optional[str]: ...
    def deletion_vector(self) -> Optional[Bitmap]: ...
    @property
    def physical_rows(self) -> int: ...
    @property
    def num_deletions(self) -> int: ...
    def validate(self) -> None: ...

class _OverlayWriter:
    def write_batch(self, batch: pa.RecordBatch) -> None: ...
    def finish(self) -> Optional[LanceOperation.DataOverlayGroup]: ...
    def abort(self) -> None: ...

def iops_counter() -> int: ...
def bytes_read_counter() -> int: ...

class QueryCancelledError(RuntimeError):
    """A blocking Lance call was stopped because its CancelToken was cancelled."""

class CancelToken:
    """Cancels blocking Lance calls made in Python contexts it is bound to.

    ``with token:`` binds it to the current context; ``token.cancel()`` from any
    thread makes the running call raise :class:`QueryCancelledError` within
    about 100ms. Bindings follow ``contextvars`` propagation, including
    ``asyncio.to_thread``. Readers surface cancellation as an Arrow error.
    Meant for reads: a cancelled write may already have committed.
    """

    def __init__(self) -> None: ...
    def cancel(self, reason: Optional[str] = None) -> bool: ...
    @property
    def cancelled(self) -> bool: ...
    @property
    def reason(self) -> Optional[str]: ...
    def __enter__(self) -> "CancelToken": ...
    def __exit__(self, *args: Any) -> bool: ...

def _bound_cancel_tokens() -> int: ...
def stable_version() -> str: ...
def _write_dataset(
    reader: pa.RecordBatchReader,
    uri: str | Path | _Dataset,
    params: Dict[str, Any],
    *,
    additional_readers: Optional[List[pa.RecordBatchReader]] = None,
) -> _Dataset: ...
def _write_fragments(
    dataset_uri: str | Path | _Dataset,
    reader: ReaderLike,
    mode: str,
    max_rows_per_file: int,
    max_rows_per_group: int,
    max_bytes_per_file: int,
    progress: Optional[FragmentWriteProgress],
    data_storage_version: Optional[str],
    storage_options: Optional[Dict[str, str]],
    namespace_client: Optional[LanceNamespace],
    table_id: Optional[List[str]],
    enable_stable_row_ids: bool,
    target_bases: Optional[List[str]] = None,
    target_all_bases: Optional[bool] = None,
    initial_bases: Optional[List[Any]] = None,
    base_store_params: Optional[Dict[str, Dict[str, str]]] = None,
    external_blob_mode: Literal["reference", "ingest"] = "reference",
    allow_external_blob_outside_bases: bool = False,
    session: Optional[_Session] = None,
): ...
def _write_fragments_transaction(
    dataset_uri: str | Path | _Dataset,
    reader: ReaderLike,
    mode: str,
    max_rows_per_file: int,
    max_rows_per_group: int,
    max_bytes_per_file: int,
    progress: Optional[FragmentWriteProgress],
    data_storage_version: Optional[str],
    storage_options: Optional[Dict[str, str]],
    namespace_client: Optional[LanceNamespace],
    table_id: Optional[List[str]],
    enable_stable_row_ids: bool,
    target_bases: Optional[List[str]] = None,
    target_all_bases: Optional[bool] = None,
    initial_bases: Optional[List[Any]] = None,
    base_store_params: Optional[Dict[str, Dict[str, str]]] = None,
    external_blob_mode: Literal["reference", "ingest"] = "reference",
    allow_external_blob_outside_bases: bool = False,
    session: Optional[_Session] = None,
) -> Transaction: ...
def _json_to_schema(schema_json: str) -> pa.Schema: ...
def _schema_to_json(schema: pa.Schema) -> str: ...
def _parse_field_path(path: str) -> list[str]: ...
def _format_field_path(segments: list[str]) -> str: ...
def _scan_partial_state(
    uri: str,
    state: bytes,
    columns: List[str],
    filter: Optional[str] = None,
    *,
    storage_options: Optional[Dict[str, str]] = None,
    base_store_params: Optional[Dict[str, Dict[str, str]]] = None,
    session: Optional[_Session] = None,
    batch_size: Optional[int] = None,
    batch_readahead: Optional[int] = None,
    fragment_readahead: Optional[int] = None,
    io_buffer_size: Optional[int] = None,
    late_materialization: Optional[bool | List[str]] = None,
    scan_stats_callback: Optional[Callable[[ScanStatistics], None]] = None,
) -> pa.RecordBatchReader: ...
def _evaluate_sharding_spec(
    batch: pa.RecordBatch,
    spec: Dict[str, Any],
    schema: LanceSchema,
) -> pa.RecordBatch: ...

class _CompactedSsTable:
    shard_id: str
    generation: int
    def __init__(self, shard_id: str, generation: int) -> None: ...

class _ShardSnapshot:
    shard_id: str
    spec_id: int
    current_generation: int
    sstables: List[Tuple[int, str]]
    def __init__(self, shard_id: str) -> None: ...
    def with_spec_id(self, spec_id: int) -> Self: ...
    def with_current_generation(self, generation: int) -> Self: ...
    def with_sstable(self, generation: int, path: str) -> Self: ...

class _ShardWriter:
    shard_id: str
    def put(self, data: Any, *, max_bytes: int = ...) -> None: ...
    def delete(self, keys: Any, *, max_bytes: int = ...) -> None: ...
    def flush(self) -> None: ...
    def close(self) -> None: ...
    def stats(self) -> Dict[str, Any]: ...
    def memtable_stats(self) -> Dict[str, Any]: ...
    def lsm_scanner(
        self, shard_snapshots: List[_ShardSnapshot] = ...
    ) -> _LsmScanner: ...
    def __enter__(self) -> Self: ...
    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool: ...

class _LsmScanner:
    @staticmethod
    def from_snapshots(
        dataset: _Dataset, shard_snapshots: List[_ShardSnapshot]
    ) -> _LsmScanner: ...
    @staticmethod
    def latest(dataset: _Dataset) -> _LsmScanner: ...
    def project(self, columns: List[str]) -> Self: ...
    def filter(self, expr: str) -> Self: ...
    def order_by(self, orderings: Optional[list[ColumnOrdering]]) -> Self: ...
    def nearest(
        self, column: str, q: pa.Array, k: int = 10, *, metric: Optional[str] = None
    ) -> Self: ...
    def full_text_search(self, query: PyFullTextQuery) -> Self: ...
    def limit(self, n: Optional[int] = None, offset: Optional[int] = None) -> Self: ...
    def with_row_address(self) -> Self: ...
    def with_memtable_gen(self) -> Self: ...
    def to_batch(self) -> pa.RecordBatch: ...
    def to_batches(self) -> List[pa.RecordBatch]: ...
    def to_reader(self) -> pa.RecordBatchReader: ...
    def count_rows(self) -> int: ...

class _ExecutionPlan:
    schema: pa.Schema
    dataset_schema: pa.Schema
    def explain(self) -> str: ...
    def to_reader(self) -> pa.RecordBatchReader: ...
    def to_batches(self) -> List[pa.RecordBatch]: ...

class _LsmPointLookupPlanner:
    def __init__(
        self,
        dataset: _Dataset,
        shard_snapshots: List[_ShardSnapshot],
        pk_columns: Optional[List[str]] = None,
    ) -> None: ...
    def plan_lookup(
        self, pk_value: pa.Array, columns: Optional[List[str]] = None
    ) -> _ExecutionPlan: ...

class _LsmVectorSearchPlanner:
    def __init__(
        self,
        dataset: _Dataset,
        shard_snapshots: List[_ShardSnapshot],
        vector_column: str,
        pk_columns: Optional[List[str]] = None,
        distance_type: Optional[str] = None,
        filter: Optional[str] = None,
    ) -> None: ...
    def plan_search(
        self,
        query: pa.Array,
        k: int = 10,
        nprobes: int = 20,
        columns: Optional[List[str]] = None,
        refine_base_table: bool = False,
        overfetch_factor: float = 1.0,
    ) -> _ExecutionPlan: ...

class _Hnsw:
    @staticmethod
    def build(
        vectors_array: Iterator[pa.Array],
        max_level: int,
        m: int,
        ef_construction: int,
    ): ...
    def to_lance_file(self, file_path: str): ...
    def vectors(self) -> pa.Array: ...

class _KMeans:
    def __init__(
        self,
        k: int,
        metric_type: str,
        max_iters: int,
        centroids_arr: Optional[pa.FixedSizeListArray] = None,
    ): ...
    def fit(self, data: pa.FixedSizeListArray): ...
    def predict(self, data: pa.FixedSizeListArray) -> pa.UInt32Array: ...
    def centroids(
        self,
    ) -> Union[pa.FixedShapeTensorType, pa.FixedSizeListType | None]: ...

class BFloat16:
    def __init__(self, value: float) -> None: ...
    @classmethod
    def from_bytes(cls, bytes: bytes) -> BFloat16: ...
    def as_float(self) -> float: ...
    def __float__(self) -> float: ...
    def __lt__(self, other: BFloat16) -> bool: ...
    def __le__(self, other: BFloat16) -> bool: ...
    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...
    def __gt__(self, other: BFloat16) -> bool: ...
    def __ge__(self, other: BFloat16) -> bool: ...

def bfloat16_array(values: Sequence[float | None]) -> BFloat16Array: ...

class Statistics:
    """Snapshot from :class:`StatisticsAccumulator`.

    ``min`` and ``max`` are PyArrow scalars, or ``None`` when no value
    contributes to the extrema. ``nan_count`` and ``negative_nan_count`` are
    ``None`` when a NaN sign split is not tracked. ``item_nulls`` is ``None``
    for non-list types.
    """

    min: Optional[pa.Scalar]
    max: Optional[pa.Scalar]
    null_count: int
    nan_count: Optional[int]
    negative_nan_count: Optional[int]
    item_nulls: Optional[int]
    buffer_memory: int

class StatisticsAccumulator:
    """Accumulate min, max, null, and NaN statistics for one Arrow type.

    Lance ``BFloat16Type`` keeps bfloat16 identity: min and max compare numeric
    values, and plain ``fixed_size_binary[2]`` is a different type.
    ``statistics`` does not consume the accumulator. ``finish`` does.
    """

    def __init__(self, data_type: pa.DataType) -> None: ...
    def update(self, array: pa.Array) -> None: ...
    def statistics(self) -> Statistics: ...
    def finish(self) -> Statistics: ...

class PyFullTextQuery:
    @staticmethod
    def match_query(
        query: str,
        column: str,
        boost: float = 1.0,
        fuzziness: Optional[int] = 0,
        max_expansions: int = 50,
        operator: str = "OR",
        prefix_length: int = 0,
        document_granularity: Optional[str] = None,
        json_path: Optional[str] = None,
        last_as_prefix: bool = False,
    ) -> PyFullTextQuery: ...
    @staticmethod
    def phrase_query(
        query: str,
        column: str,
    ) -> PyFullTextQuery: ...
    @staticmethod
    def boost_query(
        positive: PyFullTextQuery,
        negative: PyFullTextQuery,
        negative_boost: Optional[float],
    ) -> PyFullTextQuery: ...
    @staticmethod
    def multi_match_query(
        query: str,
        columns: List[str],
        boosts: Optional[List[float]] = None,
        operator: str = "OR",
    ) -> PyFullTextQuery: ...
    @staticmethod
    def combined_fields_query(
        query: str,
        columns: List[str],
        boosts: Optional[List[float]] = None,
        operator: str = "OR",
    ) -> PyFullTextQuery: ...

class PySearchFilter:
    @staticmethod
    def from_full_text_query(
        query: PyFullTextQuery, index_name: Optional[str] = None
    ) -> PySearchFilter: ...
    @staticmethod
    def from_vector_search_query(query: Dict[str, Any]) -> PySearchFilter: ...

class ScanStatistics:
    """Statistics about a scan operation."""

    iops: int
    requests: int
    bytes_read: int
    indices_loaded: int
    parts_loaded: int
    index_comparisons: int
    index_cache_hits: int
    """Number of index cache page lookups where the loader was not executed
    in this scan. Counts both true cache hits on already-populated entries
    and coalesced concurrent loads (a follower attached to another caller's
    in-flight load).

    Instrumented boundaries in this release: BTree, IVF v2 (write-cache scan
    path), inverted posting list (grouped and per-token) and its per-token
    metadata, inverted phrase positions, bitmap (Equals / Range / IsIn),
    ngram, rtree.

    Caveats:

    * IVF v2 streaming scans and legacy v1 IVF partitions bypass the cache
      by design and are therefore reported as a miss on every call.
    * A cold posting-list lookup on the grouped inverted layout can record
      up to two misses (group + per-token metadata) for a single term.

    Uninstrumented paths (HNSW graph pages, quantizer codebooks) do not
    contribute to either counter."""
    index_cache_misses: int
    """Number of index cache page lookups where the loader ran (the page was
    not resident and had to be materialised, typically from storage). See
    the sibling ``index_cache_hits`` for the paired counter and the list of
    instrumented boundaries."""
    all_counts: Dict[str, int]
    """Additional counters for debugging. Keys are subject to change.

    ``scalar_index_evaluations`` counts the scalar index searches the scan
    started, including those served from the index cache, which
    ``indices_loaded`` does not count. It counts searches, not indices or
    predicates: ``a = 1 OR a = 2`` searches one index twice, and a predicate
    that an ``AND`` short-circuit skips counts nothing. A scan that searched
    no scalar index omits the key."""
    all_times: Dict[str, int]
    """Additional debugging timings in nanoseconds. Keys are subject to change.

    Nested and concurrent stages overlap; summing these values does not
    reconstruct query wall time."""

class ManifestWriterVersion:
    @property
    def library(self) -> str: ...
    @property
    def version(self) -> str: ...
    @property
    def prerelease(self) -> Optional[str]: ...
    @property
    def build_metadata(self) -> Optional[str]: ...

class ReadSnapshot:
    @property
    def version(self) -> int: ...
    @property
    def branch(self) -> Optional[str]: ...
    def __repr__(self) -> str: ...
    def __eq__(self, other: object) -> bool: ...
    @staticmethod
    def _from_json(json: str) -> ReadSnapshot: ...
    def __reduce__(self) -> Tuple[Callable[[str], ReadSnapshot], Tuple[str]]: ...

class ManifestInfo:
    @property
    def writer_version(self) -> Optional[ManifestWriterVersion]: ...
    @property
    def reader_feature_flags(self) -> int: ...
    @property
    def writer_feature_flags(self) -> int: ...
    @property
    def max_fragment_id(self) -> Optional[int]: ...
    @property
    def next_row_id(self) -> int: ...
    @property
    def index_section(self) -> Optional[int]: ...
    @property
    def uses_fragment_tree(self) -> bool: ...

class DatasetBasePath:
    def __init__(
        self,
        path: str,
        name: Optional[str] = None,
        is_dataset_root: bool = False,
        id: Optional[int] = None,
    ) -> None: ...
    @property
    def id(self) -> int: ...
    @property
    def name(self) -> Optional[str]: ...
    @property
    def path(self) -> str: ...
    @property
    def is_dataset_root(self) -> bool: ...

__version__: str
language_model_home: Callable[[], str]
