# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Read Lance dataset as torch DataPipe."""

# PEP-585. Can be removed after deprecating python 3.8 support.
from __future__ import annotations

import copy
import json
import logging
import math
import warnings
from pathlib import Path
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Literal,
    Optional,
    Protocol,
    Tuple,
    Union,
)

import pyarrow as pa
import pyarrow.compute as pc

import lance
from lance._dataset.cache import CachedDataset
from lance.dependencies import _check_for_numpy, torch
from lance.dependencies import numpy as np

from ..lance import _format_field_path, _parse_field_path
from ..sampler import (
    FullScanSampler,
    Sampler,
    ShardedBatchSampler,
    ShardedFragmentSampler,
    _SharedEpoch,
    maybe_sample,
)
from .dist import get_global_rank, get_global_world_size

__all__ = ["LanceDataset", "SafeLanceDataset", "get_safe_loader"]


class ToTensorFn(Protocol):
    def __call__(
        self,
        batch: Union[pa.RecordBatch, Dict[str, Any]],
        *,
        hf_converter: Optional[dict] = None,
        use_blob_api: bool = False,
        **kwargs: Any,
    ) -> Union[dict[str, torch.Tensor], torch.Tensor]: ...


def _is_blob_column(field: pa.Field) -> bool:
    """Check if a field is a Blob v1 (``large_binary``) or Blob v2 column."""
    if (
        isinstance(field.type, pa.ExtensionType)
        and field.type.extension_name == "lance.blob.v2"
    ):
        return True
    return (
        field.type == pa.large_binary()
        and field.metadata is not None
        and field.metadata.get(b"lance-encoding:blob") == b"true"
    )


def _field_named(parent: Union[pa.Schema, pa.StructType], name: str):
    """The field *name*, or else the first one that matches ignoring ASCII case.

    This is the rule of ``resolve_column`` in ``lance-datafusion``."""
    index = parent.get_field_index(name)
    if index >= 0:
        return parent.field(index)
    lower = name.encode().lower()  # Only bytes.lower() keeps non-ASCII letters.
    return next((f for f in parent if f.name.encode().lower() == lower), None)


def _field_at_path(
    schema: pa.Schema, path: str
) -> Tuple[Optional[pa.Field], Optional[str]]:
    """The field of a column path such as ``a.b`` or ``` `my column` ```, and its path
    with the stored names. Both are None if *path* is no such path.

    As in a scan, a top-level column with *path* as its name comes first."""
    field = _field_named(schema, path)
    if field is not None:
        return field, _format_field_path([field.name])
    try:
        names = _parse_field_path(path)
    except ValueError:
        return None, None
    parent, stored = schema, []
    for name in names:
        if field is not None:
            if not pa.types.is_struct(field.type):
                return None, None
            parent = field.type
        field = _field_named(parent, name)
        if field is None:
            return None, None
        stored.append(field.name)
    return field, _format_field_path(stored)


def _is_bfloat16_type(t: pa.DataType) -> bool:
    """Check if a PyArrow type is the lance bfloat16 extension type."""
    return isinstance(t, pa.ExtensionType) and t.extension_name == "lance.bfloat16"


def _bf16_to_tensor(arr: pa.Array) -> torch.Tensor:
    """Convert a bfloat16 extension array to a torch.bfloat16 tensor.

    Reinterprets the raw bytes as int16 and views as bfloat16,
    since they share the same 2-byte memory layout. PyTorch before 2.3 has
    no uint16.
    Null values are replaced with NaN.
    """
    storage = arr.storage if isinstance(arr.type, pa.ExtensionType) else arr
    if len(storage) == 0:
        return torch.empty(0, dtype=torch.bfloat16)
    buf = storage.buffers()[1]
    offset = storage.offset * 2  # 2 bytes per bf16 value
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="The given buffer is not writable",
                category=UserWarning,
            )
            tensor = torch.frombuffer(
                memoryview(buf),
                dtype=torch.int16,
                count=len(storage),
                offset=offset,
            ).view(torch.bfloat16)
    except (AttributeError, RuntimeError, TypeError):
        np_int16 = np.frombuffer(buf, dtype=np.int16, count=len(storage), offset=offset)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="The given NumPy array is not writable",
                category=UserWarning,
            )
            tensor = torch.from_numpy(np_int16).view(torch.bfloat16)
    if arr.null_count > 0:
        tensor = tensor.clone()
        null_mask = torch.from_numpy(arr.is_null().to_numpy(zero_copy_only=False))
        tensor[null_mask] = float("nan")
    return tensor


def _numeric_to_numpy(arr: pa.Array) -> np.ndarray:
    values = arr.to_numpy(zero_copy_only=False)
    # Arrow promotes nullable integer arrays to float64 to represent nulls as
    # NaN. Only int64 and uint64 can contain integers that do not fit exactly.
    if (pa.types.is_int64(arr.type) or pa.types.is_uint64(arr.type)) and (
        0 < arr.null_count < len(arr)
    ):
        bounds = pc.min_max(arr).as_py()
        minimum, maximum = bounds["min"], bounds["max"]
        if minimum < -(2**53) or maximum > 2**53:
            # Check the bounds before casting back: a rounded integer maximum
            # can lie outside its original type, where casts may saturate.
            exact_bounds = (
                int(float(minimum)) == minimum and int(float(maximum)) == maximum
            )
            if not exact_bounds or not arr.equals(
                pa.array(values, from_pandas=True).cast(arr.type)
            ):
                raise ValueError(
                    "The default tensor converter cannot represent nullable "
                    "integer values without losing precision. Use to_tensor_fn=None "
                    "to read Arrow batches or provide a custom to_tensor_fn."
                )
    return values


# Convert an Arrow FSL array into a 2D torch tensor
def _fsl_to_tensor(arr: pa.FixedSizeListArray, dimension: int) -> torch.Tensor:
    has_null_rows = arr.null_count > 0
    if has_null_rows and pa.types.is_integer(arr.type.value_type):
        raise ValueError(
            "The default tensor converter cannot represent null rows in integer "
            "vectors. Use to_tensor_fn=None to read Arrow batches or provide a "
            "custom to_tensor_fn."
        )
    # The child array includes values outside the list slice.
    values = arr.values.slice(arr.offset * dimension, len(arr) * dimension)
    if _is_bfloat16_type(values.type):
        tensor = _bf16_to_tensor(values).view(-1, dimension)
    else:
        nparr = _numeric_to_numpy(values).reshape(-1, dimension)
        tensor = torch.from_numpy(nparr)
    if has_null_rows:
        # Child validity does not include the list's parent validity.
        # Do not write into tensors that may share the Arrow value buffer.
        null_rows = torch.from_numpy(arr.is_null().to_numpy(zero_copy_only=False))
        return tensor.masked_fill(null_rows[:, None], float("nan"))
    return tensor


def _to_tensor(
    batch: Union[pa.RecordBatch, Dict[str, pa.Array]],
    *,
    uint64_as_int64: bool = True,
    hf_converter: Optional[dict] = None,
    use_blob_api: bool = False,
    **kwargs,
) -> Union[dict[str, torch.Tensor], torch.Tensor]:
    """Convert a pyarrow RecordBatch to torch Tensor."""
    ret = {}

    cols = (
        batch.column_names if isinstance(batch, pa.RecordBatch) else list(batch.keys())
    )
    for col in cols:
        arr: pa.Array = batch[col]

        if (
            # Blob columns are lists of files, with None for a null value.
            use_blob_api and isinstance(arr, list)
        ):
            raise NotImplementedError(
                'Need user-provided "to_tensor_fn" for Blob files'
            )

        tensor: torch.Tensor = None
        tensor_type: Optional[pa.FixedShapeTensorType] = None
        if isinstance(arr.type, pa.FixedShapeTensorType) and (
            pa.types.is_floating(arr.type.value_type)
            or pa.types.is_integer(arr.type.value_type)
            or _is_bfloat16_type(arr.type.value_type)
        ):
            tensor_type = arr.type
            arr = arr.storage

        if pa.types.is_fixed_size_list(arr.type) and (
            pa.types.is_floating(arr.type.value_type)
            or pa.types.is_integer(arr.type.value_type)
            or _is_bfloat16_type(arr.type.value_type)
        ):
            tensor = _fsl_to_tensor(arr, arr.type.list_size)
            if tensor_type is not None:
                # Keep every tensor dimension, laid out like
                # FixedShapeTensorArray.to_numpy_ndarray().
                tensor = tensor.reshape(-1, *tensor_type.shape)
                if tensor_type.permutation is not None:
                    tensor = tensor.permute(
                        0, *(1 + dim for dim in tensor_type.permutation)
                    )
        elif (
            pa.types.is_integer(arr.type)
            or pa.types.is_floating(arr.type)
            or pa.types.is_boolean(arr.type)
        ):
            values = _numeric_to_numpy(arr)
            if uint64_as_int64 and values.dtype == np.uint64:
                # Convert before PyTorch sees it: before 2.3 it has no uint64.
                values = values.astype(np.int64)
            tensor = torch.from_numpy(values)
        elif _is_bfloat16_type(arr.type):
            tensor = _bf16_to_tensor(arr)
        elif hf_converter is not None:
            tensor = hf_converter.to_pytorch(col, arr)

        if tensor is None:
            raise ValueError(
                "Only support FixedSizeList<f16/bf16/f32/f64> or "
                + f"numeric/bfloat16 values, got: {arr.type}"
            )

        del arr
        ret[col] = tensor
    if len(ret) == 1:
        t = next(iter(ret.values()))
        del ret
        return t
    return ret


def _from_numpy(data: np.ndarray) -> torch.Tensor:
    if not data.dtype.isnative:
        data = data.astype(data.dtype.newbyteorder("="))
    # PyTorch cannot represent negative strides, even on a size-one axis.
    elif any(stride < 0 for stride in data.strides):
        data = data.copy()
    return torch.from_numpy(data)


class TensorDataset(torch.utils.data.Dataset):
    """A PyTorch Dataset that wraps over a tensor, returns in batches.

    Unlike `torch.utils.data.TensorDataset`, this has the same behavior as LanceDataset
    that it yields tensor in batches.
    """

    def __init__(
        self, data: Union[torch.Tensor, np.ndarray], batch_size: int, *args, **kwargs
    ):
        super().__init__(*args, **kwargs)
        if _check_for_numpy(data) and isinstance(data, np.ndarray):
            data = _from_numpy(data)
        self._data: torch.Tensor = data
        self._batch_size = batch_size

    def __repr__(self):
        return "LanceTensorDataset"

    def __len__(self) -> int:
        return math.ceil(self._data.shape[0] / self._batch_size)

    def __getitem__(self, idx: int) -> torch.Tensor:
        if idx >= len(self):
            raise StopIteration
        start = idx * self._batch_size
        end = min((idx + 1) * self._batch_size, self._data.shape[0])
        return self._data[start:end]


def concat_batches(bs):
    if bs[0].num_columns == 0:
        # Constructing a batch from no arrays would lose its row count.
        return pa.record_batch(
            [pa.nulls(sum(b.num_rows for b in bs))],
            names=["_"],
            metadata=bs[0].schema.metadata,
        ).select([])
    return pa.RecordBatch.from_arrays(
        [pa.concat_arrays([b.column(i) for b in bs]) for i in range(bs[0].num_columns)],
        schema=bs[0].schema,
    )


def _buffer_arrow_batches(
    it: Iterable[pa.RecordBatch],
    buffer_size: int = 10240,
) -> Iterable[pa.RecordBatch]:
    buffer = []
    cur_size = 0
    for item in it:
        if cur_size > 0 and cur_size + item.num_rows > buffer_size:
            if len(buffer) == 1:
                # Most of the time, we are in the happy situation where we have a single
                # batch to yield.
                yield buffer[0]
            else:
                yield concat_batches(buffer)
            buffer = []
            cur_size = 0

        buffer.append(item)
        cur_size += item.num_rows
    if buffer:
        yield concat_batches(buffer)


class LanceDataset(torch.utils.data.IterableDataset):
    """PyTorch :class:`torch.utils.data.IterableDataset` over lance dataset."""

    def __init__(
        self,
        dataset: Union[torch.utils.data.Dataset, str, Path],
        batch_size: int,
        *args,
        dataset_options: Optional[Dict[str, Any]] = None,
        columns: Optional[Union[List[str], Dict[str, str]]] = None,
        filter: Optional[str] = None,
        samples: Optional[int] = 0,
        cache: Optional[Union[str, bool]] = None,
        with_row_id: bool = False,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
        shard_granularity: Optional[Literal["fragment", "batch"]] = None,
        batch_readahead: int = 16,
        to_tensor_fn: Optional[ToTensorFn] = _to_tensor,
        sampler: Optional[Sampler] = None,
        auto_detect_rank: bool = True,
        **kwargs,
    ):
        """Use PyTorch Dataset API to read Lance dataset.

        Parameters
        ----------
        dataset : Union[torch.utils.data.Dataset, str, Path]
            Lance dataset to read. Can be URI, path, or an initialized Lance Dataset.
        batch_size : int
            Batch size to yield for each iteration.
        columns : list of str, optional
            The names of the column to read, by default None, which means reading all
            columns. A nested field is named by its path, such as ``"meta.score"``.
            The values of a blob column are read as :class:`lance.BlobFile` objects,
            which need a custom ``to_tensor_fn``.
        samples : int, optional
            Target number of sampled rows. Zero or None leaves selection to the
            sampler. A positive value cannot be combined with an explicit sampler.
            With multiple shards, the target must be at least the pinned dataset's
            row count. This performs a sharded full scan instead of assigning
            a sampling quota to each shard.
        filter : str, optional
            Yield rows matching this predicate. To shuffle matching rows across
            ranks each epoch, pass a :class:`lance.sampler.ShardedBatchSampler`
            with ``materialize_row_ids=True`` and ``randomize=True`` and call
            ``sampler.set_epoch(epoch)`` before iterating.
        cache : str or bool, optional
            If set true, the dataset will be cached on disk from the first iteration.
            The following iterations will read from the cache.
            An interrupted first iteration discards its partial cache; the next
            iteration rebuilds it from the source. Interrupting a later iteration
            preserves the completed cache. Blob lookups use the snapshot from
            the pass that produced the cached rows.
        with_row_id : bool, optional
            If set true, the returned batch will have an additional column named
            `_rowid` that contains the row id of the batch.
        rank: int, optional (deprecated)
            If set, the rank (idx) of this process in distributed training / inference.
        world_size: int, optional (deprecated)
            If set, the total number of processes in distributed training / inference.
        shard_granularity: str, optional
            The basic unit of sharding data. If set to "fragment", each worker will get
            the a subset of fragments.
            If set to "batch", it will read the "batch" interleave with the
            same fragments.
        batch_readahead: int, optional
            The number of batches to read ahead in different (Rust) threads for each
            fragment.
        sampler: callable, optional
            A function that samples the dataset. The epoch of a
            :class:`lance.sampler.ShardedFragmentSampler` or
            :class:`lance.sampler.ShardedBatchSampler` is moved into shared memory
            so that ``sampler.set_epoch()`` reaches DataLoader workers, including
            persistent ones.
        to_tensor_fn : callable, optional
            A function that converts a pyarrow RecordBatch to torch.Tensor.
            Should accept a batch (RecordBatch or Dict[str, pa.Array]) as the first
            argument, plus optional keyword arguments ``hf_converter`` and
            ``use_blob_api``. The default converter fills null rows in floating
            point vectors with NaNs and rejects null rows in integer vectors.
            Integer arrays containing null elements are promoted to float64
            with NaNs only if the non-null values are exactly representable.
            Pass None to yield Arrow batches with their original validity. With
            blob columns, each batch is then a dict, which holds a list of
            :class:`lance.BlobFile` objects (None for a null) for each blob column.
        auto_detect_rank: bool = True, optional
            If set true, the rank and world_size will be detected automatically.
            With DataLoader workers, the distributed rank and worker ID together
            determine the shard. Use the same number of workers on each rank.
        """
        super().__init__()
        if isinstance(dataset, (str, Path)):
            dataset_options = dataset_options or {}
            dataset = lance.dataset(dataset, **dataset_options)
        self.dataset = dataset
        # Copy the projection so that later changes to the caller's dict or list
        # cannot bypass the validation and blob routing derived from it below.
        if isinstance(columns, dict):
            columns = dict(columns)
        elif columns is not None:
            columns = list(columns)
        self.columns = columns
        self.batch_size = batch_size
        self.samples: Optional[int] = samples
        self.filter = filter
        self.with_row_id = with_row_id
        self.batch_readahead = batch_readahead
        self._to_tensor_fn = to_tensor_fn
        self._hf_converter = None

        schema = dataset.schema
        self._blob_columns = self._blob_columns(schema)
        if self._blob_columns:
            if (
                isinstance(columns, dict)
                and columns.get("_rowid", "_rowid").strip() != "_rowid"
            ):
                raise ValueError(
                    "columns cannot map '_rowid' to another expression when blob "
                    "columns are selected, because blobs are read by row ID"
                )
            self.with_row_id = True

        # As Shared Dataset
        self.shard_granularity = shard_granularity
        self.rank = rank
        self.world_size = world_size
        if rank is not None and world_size is not None:
            warnings.warn("rank and world_size are deprecated", DeprecationWarning)
        self.sampler = sampler

        # Dataset with huggingface metadata
        metadata = schema.metadata
        if (
            metadata is not None
            and (hf_meta := metadata.get(b"huggingface")) is not None
        ):
            from ..hf import HuggingFaceConverter

            hf_ds_info = json.loads(hf_meta)
            self._hf_converter = HuggingFaceConverter(hf_ds_info)

        self.cache = cache
        self.cached_ds: Optional[CachedDataset] = None
        self._cached_blob_dataset: Optional[lance.LanceDataset] = None
        self._auto_detect_rank = auto_detect_rank

    def __repr__(self) -> str:
        return f"LanceTorchDataset({self.dataset.uri}, size={self.samples})"

    @property
    def sampler(self) -> Optional[Sampler]:
        """The sampler, or None to let iteration choose one.

        Assigning a sharded sampler moves its epoch into shared memory, as
        passing it to the constructor does.
        """
        return self._sampler

    @sampler.setter
    def sampler(self, sampler: Optional[Sampler]) -> None:
        if isinstance(sampler, _SharedEpoch):
            # Let set_epoch in the main process reach persistent DataLoader workers.
            sampler._share_epoch_with_workers()
        self._sampler = sampler

    def __getstate__(self) -> Any:
        # Spawned workers do not inherit the training process's group. Capture
        # it here because the group may be initialized after dataset construction.
        state = super().__getstate__()
        state, slots = state if isinstance(state, tuple) else (state, None)
        state = dict(state or {})
        if (
            state.get("_auto_detect_rank")
            and state.get("_sampler") is None
            and state.get("rank") is None
            and state.get("world_size") is None
            and torch.distributed.is_initialized()
        ):
            state["_parent_dist"] = (
                torch.distributed.get_rank(),
                torch.distributed.get_world_size(),
            )
        elif torch.utils.data.get_worker_info() is None:
            # A copy in the same worker still belongs to the original rank.
            state.pop("_parent_dist", None)
        return (state, slots) if slots is not None else state

    def __setstate__(self, state: Any) -> None:
        # A subclass with __slots__ pickles as (__dict__, slots).
        state, slots = state if isinstance(state, tuple) else (state, None)
        state = dict(state or {})
        # Datasets pickled by earlier releases stored the sampler as ``sampler``,
        # which the property now shadows.
        if "sampler" in state:
            state.setdefault("_sampler", state.pop("sampler"))
        self.__dict__.update(state)
        for name, value in (slots or {}).items():
            setattr(self, name, value)
        # Deep copies and plain pickles carry an unshared epoch tensor; fork
        # workers only see set_epoch through shared storage, so share it again.
        # A subclass that skips LanceDataset.__init__ may have no sampler at all.
        sampler = getattr(self, "_sampler", None)
        if sampler is not None:
            self.sampler = sampler

    @property
    def schema(self) -> pa.Schema:
        if self.columns is None:
            return self.dataset.schema
        if isinstance(self.columns, dict):
            return self.dataset.scanner(columns=self.columns).projected_schema
        schema = self.dataset.schema
        if any(not schema.get_all_field_indices(col) for col in self.columns):
            # Nested paths and metadata columns are not top-level fields.
            return self.dataset.scanner(columns=self.columns).projected_schema
        fields = [schema.field(col) for col in self.columns]
        return pa.schema(fields, metadata=schema.metadata)

    def _resolve_shard(self):
        if not self._auto_detect_rank:
            return self.rank, self.world_size

        parent = getattr(self, "_parent_dist", None)
        if parent is not None and not torch.distributed.is_initialized():
            worker = torch.utils.data.get_worker_info()
            if worker is not None and self.rank is None and self.world_size is None:
                rank, world_size = parent
                # Split each rank's shard among its workers. Giving consecutive
                # shards to a rank can leave another rank with no data.
                return (
                    worker.id * world_size + rank,
                    world_size * worker.num_workers,
                )

        return (
            self.rank if self.rank is not None else get_global_rank(),
            self.world_size if self.world_size is not None else get_global_world_size(),
        )

    def __iter__(self):
        samples = self.samples
        sharded_sampling = False
        if samples and self.sampler is not None:
            raise ValueError(
                "samples cannot be combined with a sampler; omit samples "
                "and let the sampler select rows"
            )

        if self.sampler is None:
            rank, world_size = self._resolve_shard()
            if samples:
                if samples < 0:
                    raise ValueError(f"n must be non-negative, got {samples}")
                worker = torch.utils.data.get_worker_info()
                if (
                    worker is not None
                    and worker.num_workers > 1
                    and (
                        not self._auto_detect_rank
                        or self.rank is not None
                        or self.world_size is not None
                    )
                ):
                    raise ValueError(
                        "using samples with multiple DataLoader workers requires "
                        "automatic sharding; remove rank and world_size overrides "
                        "and enable auto_detect_rank, or use num_workers=0"
                    )
                sharded_sampling = world_size is not None and world_size > 1
            if self.shard_granularity is None:
                if rank is not None and world_size is not None:
                    sampler = ShardedFragmentSampler(rank=rank, world_size=world_size)
                else:
                    sampler = FullScanSampler()
            elif self.shard_granularity == "batch":
                sampler = ShardedBatchSampler(rank, world_size)
            elif self.shard_granularity == "fragment":
                sampler = ShardedFragmentSampler(rank, world_size)
            else:
                raise ValueError(f"Invalid shard_granularity: {self.shard_granularity}")
        else:
            sampler = self.sampler

        dataset = self.dataset
        use_blob_api = bool(self._blob_columns)
        projected_columns = self._projection()
        if projected_columns is None:
            projected_columns = dataset.schema.names
        if use_blob_api:
            if isinstance(projected_columns, dict):
                projected_columns = {
                    name: expr
                    for name, expr in projected_columns.items()
                    if name not in self._blob_columns
                }
            else:
                projected_columns = [
                    c for c in projected_columns if c not in self._blob_columns
                ]

        stream: Iterable[pa.RecordBatch]
        if (
            self.cached_ds is not None
            and not self.cached_ds.finished_origin_stream
            and self.cached_ds.cache_dir is None
        ):
            # The first cache fill was cancelled and its partial files removed.
            # Build a new scanner rather than reuse the interrupted source stream.
            self.cached_ds = None
            self._cached_blob_dataset = None
        if self.cached_ds:
            stream = self.cached_ds
            # Older serialized loaders may not carry the source reader.
            cached_blob_dataset = getattr(self, "_cached_blob_dataset", None)
            if cached_blob_dataset is not None:
                dataset = cached_blob_dataset
        else:
            if sharded_sampling and (
                type(dataset) is not lance.LanceDataset or dataset._default_scan_options
            ):
                raise ValueError(
                    "samples with multiple shards requires an unscoped LanceDataset; "
                    "omit samples to use the existing scan options, or sample on "
                    "one rank without multiple DataLoader workers"
                )
            if use_blob_api or sharded_sampling:
                # The count and scan must agree on the snapshot, as must any
                # blob reads which use row IDs from the sampler.
                dataset = copy.copy(dataset)
            if samples and sharded_sampling and samples < dataset.count_rows():
                raise ValueError(
                    "partial sampling is not supported with multiple shards; "
                    "omit samples for a sharded full scan, or sample on one "
                    "rank without multiple DataLoader workers"
                )
            if samples and not sharded_sampling:
                raw_stream = maybe_sample(
                    dataset,
                    n=samples,
                    columns=projected_columns,
                    batch_size=self.batch_size,
                    filt=self.filter,
                    with_row_id=self.with_row_id,
                )
            else:
                raw_stream = sampler(
                    dataset,
                    columns=projected_columns,
                    filter=self.filter,
                    batch_size=self.batch_size,
                    with_row_id=self.with_row_id,
                    batch_readahead=self.batch_readahead,
                )

            stream = _buffer_arrow_batches(raw_stream, buffer_size=self.batch_size)

            if self.cache:
                self.cached_ds = CachedDataset(stream, cache=self.cache)
                if use_blob_api:
                    self._cached_blob_dataset = dataset
                stream = self.cached_ds

        for batch in stream:
            if use_blob_api:
                dict_batch = {}
                assert "_rowid" in batch.column_names
                row_ids = batch["_rowid"]
                for col in batch.column_names:
                    dict_batch[col] = batch[col]
                for col, source in self._blob_columns.items():
                    dict_batch[col] = dataset.take_blobs(
                        ids=row_ids.to_pylist(), blob_column=source
                    )
                batch = dict_batch
            if self._to_tensor_fn is not None:
                batch = self._to_tensor_fn(
                    batch, hf_converter=self._hf_converter, use_blob_api=use_blob_api
                )
            yield batch
            del batch

    def _projection(self) -> Optional[Union[List[str], Dict[str, str]]]:
        """The columns to read, with nested paths as expressions.

        A scan returns the nested column ``"a.b"`` as a column of that name, but
        ``take``, which the batch samplers use, returns the struct ``a`` holding
        only ``b``. Reading the path as an expression gives the same column on
        both paths.
        """
        if not self.columns or isinstance(self.columns, dict):
            return self.columns
        names = self.dataset.schema.names
        if not any(
            "." in col and col not in names and col not in self._blob_columns
            for col in self.columns
        ):
            return self.columns

        def expression(col: str) -> str:
            # A blob column is matched by name and read through the blob API.
            if col in self._blob_columns:
                return col
            # Quote every name, which may hold SQL syntax such as the "-" in
            # "meta.score-1".
            segments = [col] if col in names else _parse_field_path(col)
            return ".".join(f"`{name.replace('`', '``')}`" for name in segments)

        return {col: expression(col) for col in self.columns}

    def _blob_columns(self, schema: pa.Schema) -> Dict[str, str]:
        """Maps each projected Blob (v1 or v2) output column to its source column."""
        cols = self.columns
        if cols is None:
            cols = schema.names
        if not isinstance(cols, dict):
            cols = {col: col for col in cols}
        blob_cols = {}
        if not isinstance(self.columns, dict) and any(
            not schema.get_all_field_indices(col) for col in cols
        ):
            # Let the scanner resolve nested paths and metadata columns such as
            # ``_rowid``, and reject columns that do not exist.
            try:
                self.dataset.scanner(columns=list(cols)).projected_schema
            except ValueError as e:
                raise KeyError(f"Cannot select columns {list(cols)}: {e}") from e
        raw_schema = (
            getattr(getattr(self.dataset, "_ds", None), "schema", schema)
            if getattr(self.dataset, "_default_scan_options", None) is not None
            else schema
        )
        for col, source in cols.items():
            # Dict columns map output names to SQL expressions. Only an
            # expression that is the path of a column can select a blob column.
            field, stored = _field_at_path(raw_schema, source)
            if field is None or not _is_blob_column(field):
                continue
            if raw_schema.get_field_index(source) < 0 and not self._selects_blob(
                source
            ):
                continue
            logging.debug("Column %s is a Blob column", col)
            blob_cols[col] = stored
        return blob_cols

    def _selects_blob(self, path: str) -> bool:
        """Whether a scan reads the path of a blob column as that column. For example,
        ``meta.score-1`` is a subtraction in SQL."""
        columns = {path: path} if isinstance(self.columns, dict) else [path]
        kwargs = {}
        if (getattr(self.dataset, "_default_scan_options", None) or {}).get(
            "blob_handling"
        ) == "all_binary":
            kwargs["blob_handling"] = "blobs_descriptions"
        try:
            scanner = self.dataset.scanner(
                columns=columns,
                with_row_id=True,
                **kwargs,
            )
            field = scanner.projected_schema.field(path)
        except ValueError:
            # Reading the column reports the error.
            return False
        return (field.metadata or {}).get(b"lance-encoding:blob") == b"true"


class SafeLanceDataset(torch.utils.data.Dataset):
    """A map-style dataset whose row count and reads use one Lance snapshot."""

    def __init__(self, uri, *, dataset_options=None, **kwargs):
        super().__init__(**kwargs)
        self.uri = uri
        self.dataset_options = dict(dataset_options or {})
        ds = lance.dataset(self.uri, **self.dataset_options)
        self._snapshot_uri = ds.uri
        self._version = ds.version
        self._snapshot_identity = ds.snapshot_identity
        self._len = ds.count_rows()
        self._ds = None
        selector = self.dataset_options.get("version")
        self._namespace_ref = None
        if self.uri is None and isinstance(selector, str):
            self._namespace_ref = (ds.tags.get(selector)["branch"], self._version)

    def __getstate__(self):
        # Spawned workers reopen the snapshot with their own native handle,
        # even if the dataset has already been read in the parent process.
        state = super().__getstate__()
        fields, slots = state if isinstance(state, tuple) else (state, None)
        if not fields or "_ds" not in fields:
            return state
        fields = {**fields, "_ds": None}
        return (fields, slots) if slots is not None else fields

    def _open_snapshot(self):
        options = {**self.dataset_options, "version": self._version}
        if self.uri is not None:
            # Tags can name another branch with the same version number.
            ds = lance.dataset(self._snapshot_uri, **options)
        else:
            # Namespace opens must keep resolving credentials through the catalog.
            # When a tag selected a branch, check out its concrete version there.
            if self._namespace_ref is not None:
                options.update(version=None, asof=None)
                ds = lance.dataset(None, **options).checkout_version(
                    self._namespace_ref
                )
            else:
                ds = lance.dataset(None, **options)
            if ds.uri != self._snapshot_uri:
                raise RuntimeError(
                    "The namespace resolved a different snapshot location"
                )
        if (
            self._snapshot_identity is not None
            and ds.snapshot_identity != self._snapshot_identity
        ):
            raise RuntimeError("The Lance dataset snapshot identity changed")
        return ds

    def __len__(self):
        return self._len

    def __getitem__(self, idx):
        return self.__getitems__([idx])[0]

    def __getitems__(self, indices):
        """Batch data fetching with worker-safe initialization

        Args:
            indices: List[int] - batch indices to retrieve

        Returns:
            List[dict] - samples in original data format
        """
        if self._ds is None:
            # Worker-process initialization
            self._ds = self._open_snapshot()

        # Leverage native batch reading
        batch = self._ds.take(indices)

        # Convert to python-native format
        return batch.to_pylist()


def get_safe_loader(dataset, batch_size=32, num_workers=4, **kwargs):
    """Create a DataLoader with safe multiprocessing defaults

    Args:
        dataset: Input dataset object
        batch_size: Number of samples per batch (default=32)
        num_workers: Number of parallel data workers (default=4)
        **kwargs: Additional DataLoader arguments. Note:
                 - Forces 'spawn' context for Windows compatibility
                 - Sets persistent_workers=True by default
                 - Both defaults apply only when num_workers > 0
                 - User-provided args override defaults

    Returns:
        Configured DataLoader instance with process-safe settings
    """

    loader_args = {"batch_size": batch_size, "num_workers": num_workers}
    # DataLoader rejects persistent_workers=True and multiprocessing_context
    # when num_workers == 0, so only set them for multi-process loading.
    if num_workers > 0:
        loader_args["persistent_workers"] = True
        # Force spawn context for Windows/multiprocessing compatibility
        loader_args["multiprocessing_context"] = torch.multiprocessing.get_context(
            "spawn"
        )
    # User-provided arguments take priority
    loader_args.update(kwargs)

    return torch.utils.data.DataLoader(dataset, **loader_args)
