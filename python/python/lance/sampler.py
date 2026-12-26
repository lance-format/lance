# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

# PEP-585. Can be removed after deprecating python 3.8 support.
from __future__ import annotations

import copy
import functools
import gc
import math
import operator
import random
import re
import types
from abc import ABC, abstractmethod
from array import array
from dataclasses import dataclass, field
from heapq import heappush, heappushpop
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Generic,
    Iterable,
    List,
    Optional,
    TypeVar,
    Union,
)

import pyarrow as pa
import pyarrow.compute as pc

import lance
from lance._dataset.scanner import _is_blob_field
from lance.dependencies import numpy as np
from lance.dependencies import torch
from lance.log import LOGGER
from lance.udf import _quoted

if TYPE_CHECKING:
    from collections.abc import Generator

__all__ = [
    "maybe_sample",
    "Sampler",
    "FragmentSampler",
    "FullScanSampler",
    "ShardedFragmentSampler",
    "ShardedBatchSampler",
]


def _copy_dataset_with_scan_options(
    dataset: lance.LanceDataset, default_scan_options: Dict[str, Any]
) -> lance.LanceDataset:
    """Shallow-copy a LanceDataset (including subclasses) with new scan defaults."""
    cls = type(dataset)
    snapshot = cls.__new__(cls)
    if hasattr(dataset, "__dict__"):
        snapshot.__dict__.update(dataset.__dict__)
    for base in cls.__mro__:
        slots = base.__dict__.get("__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        prefix = base.__name__.lstrip("_")
        for slot in slots:
            if slot in ("__dict__", "__weakref__"):
                continue
            attr = (
                f"_{prefix}{slot}"
                if prefix and slot.startswith("__") and not slot.endswith("__")
                else slot
            )
            member = base.__dict__.get(attr)
            if isinstance(member, types.MemberDescriptorType):
                try:
                    value = member.__get__(dataset, cls)
                except AttributeError:
                    continue
                member.__set__(snapshot, value)
    snapshot._ds = copy.copy(dataset._ds)
    snapshot._read_params = (
        dataset._read_params.copy() if dataset._read_params else None
    )
    snapshot._default_scan_options = default_scan_options
    return snapshot


def _instance_scanner_override(dataset: lance.LanceDataset) -> tuple[bool, Any]:
    if hasattr(dataset, "__dict__") and "scanner" in dataset.__dict__:
        return True, dataset.__dict__["scanner"]
    for base in type(dataset).__mro__:
        if isinstance(
            base.__dict__.get("scanner"), types.MemberDescriptorType
        ) and hasattr(dataset, "scanner"):
            return True, getattr(dataset, "scanner")
    return False, None


def _rebind_scanner_override(
    override: Any, dataset: lance.LanceDataset, snapshot: lance.LanceDataset
) -> Any:
    if isinstance(override, types.MethodType) and override.__self__ is dataset:
        return types.MethodType(override.__func__, snapshot)
    if isinstance(override, functools.partial):
        if override.args and override.args[0] is dataset:
            return functools.partial(
                override.func, snapshot, *override.args[1:], **override.keywords
            )
        if (
            isinstance(override.func, types.MethodType)
            and override.func.__self__ is dataset
        ):
            return functools.partial(
                types.MethodType(override.func.__func__, snapshot),
                *override.args,
                **override.keywords,
            )
    return None


def _can_rebind_scanner_override(override: Any, dataset: lance.LanceDataset) -> bool:
    if isinstance(override, types.MethodType) and override.__self__ is dataset:
        return True
    if isinstance(override, functools.partial):
        if override.args and override.args[0] is dataset:
            return True
        if (
            isinstance(override.func, types.MethodType)
            and override.func.__self__ is dataset
        ):
            return True
    return False


def _efficient_sample(
    dataset: lance.LanceDataset,
    n: int,
    columns: Optional[Union[List[str], Dict[str, str]]],
    batch_size: int,
    max_takes: int,
) -> Generator[pa.RecordBatch, None, None]:
    """Sample n records from the dataset.

    Parameters
    ----------
    dataset : lance.LanceDataset
        The dataset to sample from.
    n : int
        The number of records to sample.
    columns : list[str]
        The columns to load.
    batch_size : int
        The batch size to use when loading the data.
    max_takes : int
        The target number of strata to sample from. A large enough value can give
        a good random sample. Reads within each output batch are coalesced into
        takes of at most 8192 rows.

    Returns
    -------
    Generator of a RecordBatch.
    """
    indices: list[int] = []

    def load_batch() -> pa.RecordBatch:
        buf: list[pa.RecordBatch] = []
        for start in range(0, len(indices), 8192):
            buf.extend(
                dataset.take(
                    indices[start : start + 8192], columns=columns
                ).to_batches()
            )
        indices.clear()
        return pa.Table.from_batches(buf).combine_chunks().to_batches()[0]

    total_records = len(dataset)
    assert total_records > n
    chunk_size = math.ceil(total_records / max_takes)

    for idx, i in enumerate(range(0, total_records, chunk_size)):
        end = min(i + chunk_size, total_records)
        local_size = end - i
        # Sample each chunk in proportion to its size. The per-chunk counts add
        # up to exactly n, and never exceed the chunk size because n < total.
        local_sample_size = n * end // total_records - n * i // total_records
        if local_sample_size == 0:
            continue

        if local_sample_size < local_size:
            # Add more randomness within each chunk, if there is room.
            offset = i + np.random.randint(
                0, local_size - local_sample_size + 1, dtype=np.int64
            )
        else:
            offset = i

        indices.extend(range(offset, offset + local_sample_size))
        if idx % 50 == 0:
            LOGGER.info("Sampled at offset=%s, len=%s", offset, local_sample_size)
        if len(indices) >= batch_size:
            yield load_batch()
    if indices:
        yield load_batch()


# Lists shuffle faster at ordinary shard counts. Above this cutoff,
# storing shard IDs as packed integers avoids boxing millions of IDs.
_COMPACT_SHARD_ORDER_MIN = 1 << 20
_SHARD_UINT_BITS = array("I").itemsize * 8


# The path of a nested field with every name quoted, such as "`item`.`vector`".
_QUOTED_PATH = re.compile(r"`(?:[^`]|``)+`(?:\.`(?:[^`]|``)+`)+")


def _shuffled_filtered_shards(num_shards: int) -> Union[list[int], array[int]]:
    shards: Union[list[int], array[int]]
    if num_shards < _COMPACT_SHARD_ORDER_MIN:
        shards = list(range(num_shards))
    else:
        typecode = "I" if num_shards <= (1 << _SHARD_UINT_BITS) else "Q"
        shards = array(typecode, range(num_shards))
    random.shuffle(shards)
    return shards


def _filtered_efficient_sample(
    dataset: lance.LanceDataset,
    n: int,
    columns: Union[List[str], Dict[str, str]],
    batch_size: int,
    target_takes: int,
    filter: str,
    with_row_id: Optional[bool],
) -> Generator[pa.RecordBatch, None, None]:
    if n == 0:
        return
    if isinstance(columns, dict):
        # A nested column is read as an expression that only names its path.
        source = next(iter(columns.values())) if len(columns) == 1 else None
        if not isinstance(source, str) or not _QUOTED_PATH.fullmatch(source):
            raise NotImplementedError(
                f"Partial filtered sampling requires column names, got {columns!r}"
            )
        # Names that differ only by case are different fields.
        drop_null = (
            filter.startswith(source)
            and filter[len(source) :].lower() == " is not null"
        )
    else:
        drop_null = len(columns) == 1 and filter.lower() in (
            f"{columns[0]} is not null".lower(),
            f"{_quoted(columns[0])} is not null".lower(),
        )

    # Explicit shard offsets and limits replace scanner defaults. Keep the
    # shards inside the saved window before dropping nulls in each shard.
    defaults = getattr(dataset, "_default_scan_options", None) or {}
    offset = operator.index(defaults.get("offset") or 0)
    if offset < 0:
        raise ValueError("Offset must be non-negative")
    limit = defaults.get("limit")
    total_records = len(dataset)
    # len(dataset) counts live rows, not physical rows in a deletion scan.
    if defaults.get("include_deleted_rows") and hasattr(dataset, "_ds"):
        total_records += dataset._ds.count_deleted_rows()
    total_records = max(0, total_records - offset)
    if limit is not None:
        if limit < 0:
            raise ValueError("Limit must be non-negative")
        total_records = min(total_records, operator.index(limit))
    shard_size = math.ceil(n / target_takes)
    num_shards = math.ceil(total_records / shard_size)

    shards = _shuffled_filtered_shards(num_shards)

    tables = []
    remaining_rows = n
    buffered_rows = 0
    for shard in shards:
        start = shard * shard_size
        end = min(start + shard_size, total_records)
        table = dataset.to_table(
            columns=columns,
            offset=offset + start,
            limit=(end - start),
            batch_size=shard_size,
            **({} if with_row_id is None else {"with_row_id": with_row_id}),
        )
        if drop_null:
            table = pc.drop_null(table)
        elif filter is not None:
            raise NotImplementedError(f"Can't yet run filter <{filter}> in-memory")
        if table.num_rows > 0:
            if table.num_rows > remaining_rows:
                table = table.slice(0, remaining_rows)
            tables.append(table)
            remaining_rows -= table.num_rows
            buffered_rows += table.num_rows
            if buffered_rows >= batch_size:
                combined = pa.concat_tables(tables).combine_chunks()
                full_batch_rows = buffered_rows // batch_size * batch_size
                yield from combined.slice(0, full_batch_rows).to_batches(
                    max_chunksize=batch_size
                )
                buffered_rows -= full_batch_rows
                tables = [combined.slice(full_batch_rows)] if buffered_rows else []
            if remaining_rows <= 0:
                break

    if buffered_rows:
        yield from (
            pa.concat_tables(tables)
            .combine_chunks()
            .to_batches(max_chunksize=batch_size)
        )


def _sample_scan(
    batches: Iterable[pa.RecordBatch], n: int, batch_size: int
) -> Generator[pa.RecordBatch, None, None]:
    # Assign each row a random priority and keep the n smallest. Trim in
    # chunks so a large sample isn't copied again for every input batch.
    if n == 0:
        return
    candidates = []
    priorities = []
    count = 0
    cutoff = 1.0
    for batch in batches:
        if not len(batch):
            continue
        if batch.num_columns == 0:
            # Rows are indistinguishable and Arrow take loses their count.
            size = min(len(batch), n)
            for start in range(0, size, batch_size):
                yield batch.slice(start, min(batch_size, size - start))
            n -= size
            if not n:
                return
            continue
        keys = np.random.random(len(batch))
        if cutoff < 1.0:
            positions = np.flatnonzero(keys <= cutoff)
            if not len(positions):
                continue
            batch = batch.take(positions)
            keys = keys[positions]
        candidates.append(batch)
        priorities.append(keys)
        count += len(batch)
        if count >= 2 * n:
            keys = np.concatenate(priorities)
            keep = np.argpartition(keys, n - 1)[:n]
            candidates = pa.Table.from_batches(candidates).take(keep).to_batches()
            priorities = [keys[keep]]
            cutoff = priorities[0].max()
            count = n

    if count:
        result = pa.Table.from_batches(candidates)
        if count > n:
            keep = np.argpartition(np.concatenate(priorities), n - 1)[:n]
            result = result.take(keep)
        yield from result.to_batches(max_chunksize=batch_size)


def _ordered_binary_sample_columns(
    dataset: lance.LanceDataset,
    columns: Optional[Union[list[str], dict[str, str]]],
    shuffle: bool,
) -> Optional[list[str]]:
    # The row-ID scan can have different batch boundaries from a payload scan.
    # Keep the existing shuffled path and its seeded permutation unchanged.
    defaults = getattr(dataset, "_default_scan_options", None) or {}
    if (
        shuffle
        or type(dataset) is not lance.LanceDataset
        or {"scanner", "take_row_ids"}.intersection(vars(dataset))
        or set(defaults) - {"filter", "columns"}
        or not isinstance(defaults.get("filter"), str)
    ):
        return None

    schema = dataset._ds.schema
    names = columns if columns is not None else defaults.get("columns")
    if names is None:
        names = schema.names
    physical_names = set(schema.names)
    if (
        not isinstance(names, list)
        or not names
        or any(
            not isinstance(name, str)
            or name not in physical_names
            or "." in name
            or "`" in name
            for name in names
        )
        or len(set(names)) != len(names)
    ):
        return None

    has_binary = False
    for name in names:
        field = schema.field(name)
        ty = field.type
        binary = (
            pa.types.is_binary(ty)
            or pa.types.is_large_binary(ty)
            or pa.types.is_fixed_size_binary(ty)
        )
        # Leave special representations and nested or computed projections
        # on the ordinary scan. Narrow numeric-only samples are cheaper there.
        if (
            _is_blob_field(field)
            or b"ARROW:extension:name" in (field.metadata or {})
            or not (
                binary
                or pa.types.is_primitive(ty)
                or pa.types.is_decimal(ty)
                or pa.types.is_string(ty)
                or pa.types.is_large_string(ty)
            )
        ):
            return None
        has_binary |= binary
    return names if has_binary else None


def _sample_saved_scan(
    dataset: lance.LanceDataset,
    n: int,
    columns: Optional[Union[list[str], dict[str, str]]],
    shuffle: bool,
) -> pa.Table:
    """Sample n rows from the dataset's default scan, in scan order unless shuffled."""
    n = operator.index(n)
    if n < 0:
        raise ValueError("Sample larger than population or is negative")
    if isinstance(columns, tuple):
        # take accepts a tuple of names, the scanner only a list.
        columns = list(columns)
    defaults = getattr(dataset, "_default_scan_options", None) or {}
    if (
        columns is not None
        and defaults.get("columns") is not None
        and type(dataset) is lance.LanceDataset
        and "scanner" not in vars(dataset)
    ):
        # Explicit columns replace the saved ones, but the scanner builder keeps a
        # saved list beside an explicit dict and cannot apply a saved dict, and
        # the scan fails either way. Scan a copy without the saved columns. A
        # subclass or a dataset whose scanner was replaced is not copied,
        # because LanceDataset.__copy__ drops the override.
        dataset = copy.copy(dataset)
        dataset._default_scan_options = {
            key: value for key, value in defaults.items() if key != "columns"
        }
    late_columns = (
        _ordered_binary_sample_columns(dataset, columns, shuffle) if n else None
    )
    if late_columns is not None:
        # The ID scan and the following take must use the same pinned snapshot,
        # even if the caller updates its dataset object in the meantime.
        dataset = copy.copy(dataset)
    scanner = dataset.scanner(columns=columns)
    if n == 0:
        return scanner.projected_schema.empty_table()

    if late_columns is not None:
        schema = dataset._ds.schema
        physical_schema = pa.schema(
            [schema.field(name) for name in late_columns], metadata=schema.metadata
        )
        if scanner.projected_schema.equals(physical_schema, check_metadata=True):
            # No projected values are needed to choose the sample. Strip only
            # the saved projection on this private copy; keep the scalar filter.
            defaults = dataset._default_scan_options or {}
            dataset._default_scan_options = {"filter": defaults["filter"]}
            scanner = dataset.scanner(columns=[], with_row_id=True)
        else:
            late_columns = None

    def numbered():
        # Number the rows so the sample can be put back in scan order.
        start = 0
        for batch in scanner.to_batches():
            positions = pa.array(np.arange(start, start + len(batch), dtype=np.int64))
            start += len(batch)
            yield pa.RecordBatch.from_arrays(
                [*batch.columns, positions],
                schema=batch.schema.append(pa.field("", pa.int64())),
            )

    batches = list(_sample_scan(numbered(), n, n))
    if sum(len(batch) for batch in batches) < n:
        raise ValueError("Sample larger than population or is negative")
    table = pa.Table.from_batches(batches)
    last = table.num_columns - 1
    # Shuffle with NumPy's state, which also picked the rows.
    order = np.random.permutation(n) if shuffle else pc.sort_indices(table.column(last))
    selected = table.take(order).remove_column(last)
    if late_columns is not None:
        return dataset.take_row_ids(
            selected["_rowid"], columns=late_columns, missing_row_policy="error"
        )
    return selected


def _take_columns(
    dataset: lance.LanceDataset,
    columns: Optional[Union[List[str], Dict[str, str]]],
    with_row_id: Optional[bool],
) -> Optional[Union[List[str], Dict[str, str]]]:
    """Resolve saved columns, ``with_row_id`` and ``with_row_address`` for take."""
    defaults = getattr(dataset, "_default_scan_options", None) or {}
    if columns is None:
        columns = defaults.get("columns")
    add_row_id = (
        bool(defaults.get("with_row_id")) if with_row_id is None else bool(with_row_id)
    )
    add_row_addr = bool(defaults.get("with_row_address"))
    if not add_row_id and not add_row_addr:
        return columns

    if columns is None:
        columns = dataset._ds.schema.names
    extras = [
        name
        for enabled, name in ((add_row_id, "_rowid"), (add_row_addr, "_rowaddr"))
        if enabled and name not in columns
    ]
    if not extras:
        return columns
    if isinstance(columns, dict):
        return {**columns, **{name: name for name in extras}}
    return [*columns, *extras]


_SAVED_SEARCH_OPTIONS = (
    "nearest",
    "minhash_search",
    "full_text_query",
    "full_text_search",
)

_SEARCH_COMPUTED_COLUMNS = ("_distance", "_score", "query_index")
_NARROW_SEARCH_ONLY_COLUMNS = frozenset(
    (*_SEARCH_COMPUTED_COLUMNS, "_rowid", "_rowaddr", "_rowoffset")
)
_SYSTEM_COLUMN_NAMES = frozenset(
    (
        "_rowid",
        "_rowaddr",
        "_rowoffset",
        "_row_created_at_version",
        "_row_last_updated_at_version",
    )
)


def _fields_compatible(src_field: pa.Field, target_field: pa.Field) -> bool:
    return src_field.type.equals(target_field.type) and (src_field.metadata or {}) == (
        target_field.metadata or {}
    )


def _unquote_single_ident(name: str) -> str:
    if len(name) >= 2 and name.startswith("`") and name.endswith("`"):
        inner = name[1:-1]
        if "`" not in inner.replace("``", ""):
            return inner.replace("``", "`")
    return name


def _plain_expr_reads_colliding_column(
    plain_snapshot: lance.LanceDataset,
    expr: str,
    colliding_physical_names: set[str],
    probe_alias: str,
) -> bool:
    """Return whether *expr* reads any colliding physical column via Lance's planner."""
    try:
        plan = plain_snapshot.scanner(
            columns={probe_alias: expr},
            with_row_id=True,
            use_scalar_index=False,
            blob_handling="all_binary",
        ).explain_plan(verbose=False)
    except (OSError, ValueError, pa.ArrowException):
        return True
    if plan.count("LanceRead:") != 1:
        return True
    tail = plan[plan.find("LanceRead:") :]
    marker = ", projection=["
    suffix = "], num_fragments="
    if tail.count(marker) != 1 or tail.count(suffix) != 1:
        return True
    start = tail.find(marker)
    end = tail.find(suffix)
    if end < start + len(marker):
        return True
    proj = tail[start + len(marker) : end]
    if not proj:
        return False
    return any(name in colliding_physical_names for name in proj.split(", "))


def _sql_field_path_for_take(name: str, physical_names: set[str]) -> str:
    if name in physical_names:
        return _quoted(name)
    if len(name) >= 2 and name.startswith("`") and name.endswith("`"):
        return name
    if "." in name:
        return ".".join(_quoted(part) for part in name.split("."))
    return _quoted(name)


def _has_saved_search(dataset: lance.LanceDataset) -> bool:
    """Whether the default scan options include a search query."""
    defaults = getattr(dataset, "_default_scan_options", None) or {}
    return any(defaults.get(key) is not None for key in _SAVED_SEARCH_OPTIONS)


def _has_saved_row_selection(dataset: lance.LanceDataset) -> bool:
    """Whether the default scan options select a subset of the dataset's rows."""
    defaults = getattr(dataset, "_default_scan_options", None) or {}
    return any(
        defaults.get(key) is not None
        for key in (
            "filter",
            "fragments",
            "fragment_slices",
            "limit",
            "offset",
            "row_addr_allowlist",
            "row_addr_blocklist",
            *_SAVED_SEARCH_OPTIONS,
        )
    )


def maybe_sample(
    dataset: Union[str, Path, lance.LanceDataset],
    n: int,
    columns: Union[list[str], dict[str, str], str],
    batch_size: int = 10240,
    max_takes: int = 2048,
    filt: Optional[str] = None,
    *,
    with_row_id: Optional[bool] = None,
) -> Generator[pa.RecordBatch, None, None]:
    """Sample n records from the dataset.

    Parameters
    ----------
    dataset : Union[str, Path, lance.LanceDataset]
        The dataset to sample from.
    n : int
        The number of records to sample.
    columns : Union[list[str], dict[str, str], str]
        The columns to load.
    batch_size : int, optional
        The batch size to use when loading the data, by default 10240.
    max_takes : int, optional
        The target number of sampling strata, by default 2048. Must be positive.
        A sufficiently large value can provide an effective random sample. For
        unfiltered stratified sampling, reads within each output batch are
        coalesced into takes of at most 8192 rows;
        this parameter does not impose a hard limit on the number of take calls.
    filt : str, optional
        The filter to apply to the dataset, by default None.  If a filter is provided,
        then we will first load all row ids in memory and then batch through the ids
        in random order until enough matches have been found.
    with_row_id : bool, optional
        Include the dataset row ID. For example,
        ``maybe_sample(dataset, 10, "value", with_row_id=True)`` yields
        batches with ``value`` and ``_rowid`` columns. By default, None uses the
        dataset's saved ``with_row_id``. False leaves the row ID out, unless the
        dataset saves ``include_deleted_rows``, which needs it.

    Returns
    -------
    Generator[pa.RecordBatch]
        A generator that yields [RecordBatch] of data.

    Notes
    -----
    Unfiltered sampling uses NumPy's global random state. The bounded-memory
    selection algorithm and corrected stratum window bounds change exact sampled
    rows and random-state advancement for a given seed compared with earlier
    implementations. Without an explicit filter, a saved search, filter,
    fragment selection or window makes partial sampling use the scan rather than
    dataset-wide positions. This scans the matching rows once and buffers
    a number of rows proportional to ``n``. Partial filtered sampling
    drops nulls within each shard of the saved window.
    """
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if max_takes <= 0:
        raise ValueError(f"max_takes must be positive, got {max_takes}")

    if isinstance(dataset, (str, Path)):
        dataset = lance.dataset(dataset)
    elif type(dataset) is lance.LanceDataset:
        # Count and read the same version. Copying a subclass would drop its
        # overrides because LanceDataset.__copy__ returns a LanceDataset.
        dataset = copy.copy(dataset)

    if isinstance(columns, str):
        columns = [columns]

    live_rows = len(dataset)
    full_scan = n >= live_rows
    defaults = getattr(dataset, "_default_scan_options", None) or {}
    include_deleted = defaults.get("include_deleted_rows", False)
    if with_row_id is not None:
        with_row_id = bool(with_row_id)
    if not with_row_id and (include_deleted or not defaults.get("with_row_id")):
        # A scan of deleted rows needs its saved row ID. With nothing saved, leave
        # the option out: a dataset subclass may not accept it.
        with_row_id = None
    scoped_sample = filt is None and (
        include_deleted or _has_saved_row_selection(dataset)
    )
    if full_scan or scoped_sample:
        batches = dataset.to_batches(
            columns=columns,
            batch_size=batch_size,
            filter=filt,
            **({} if with_row_id is None else {"with_row_id": with_row_id}),
        )
        # A scan including deleted rows can exceed the live row count even
        # when the requested sample covers every live row.
        if full_scan and (
            not include_deleted or n >= live_rows + dataset._ds.count_deleted_rows()
        ):
            yield from batches
        else:
            # Dataset.take uses positions in the whole dataset, not the saved scan.
            yield from _sample_scan(batches, n, batch_size)
        return
    if filt is not None:
        yield from _filtered_efficient_sample(
            dataset, n, columns, batch_size, max_takes, filt, with_row_id
        )
        return

    columns = _take_columns(dataset, columns, with_row_id)
    if n > max_takes:
        yield from _efficient_sample(dataset, n, columns, batch_size, max_takes)
    else:
        # Floyd's algorithm samples without allocating a population-sized permutation.
        selected = set()
        choices = []
        for upper in range(len(dataset) - n, len(dataset)):
            candidate = int(np.random.randint(0, upper + 1, dtype=np.int64))
            index = upper if candidate in selected else candidate
            selected.add(index)
            choices.append(index)
        np.random.shuffle(choices)
        idx = 0
        while idx < len(choices):
            end = min(idx + batch_size, len(choices))
            tbl = dataset.take(choices[idx:end], columns=columns).combine_chunks()
            yield tbl.to_batches()[0]
            idx += batch_size


T = TypeVar("T")


@dataclass(order=True)
class PrioritizedItem(Generic[T]):
    priority: int
    item: T = field(compare=False)


def reservoir_sampling(stream: Iterable[T], k: int) -> list[T]:
    rng = np.random.default_rng()
    heap = []
    for idx, item in enumerate(stream):
        entry = PrioritizedItem(rng.integers(0, k * 2), item)
        if len(heap) < k:
            heappush(heap, entry)
        else:
            vic = heappushpop(heap, entry)
            del vic
        if idx % 10240 == 0:
            LOGGER.info("Force Python GC")
            gc.collect()
    samples = [i.item for i in heap]
    del heap
    return samples


class Sampler(ABC):
    """Sampler over LanceDataset.

    To implement a new `Sampler`, you can implement the `__call__` method to yield
    a `pyarrow.RecordBatch`.
    """

    @abstractmethod
    def __call__(
        self,
        ds: lance.LanceDataset,
        *args,
        batch_size: int = 128,
        columns: Optional[Union[List[str], Dict[str, str]]] = None,
        filter: Optional[str] = None,
        batch_readahead: int = 16,
        with_row_id: bool = False,
        **kwargs,
    ) -> Generator[pa.RecordBatch, None, None]:
        """A generator to yield `pyarrow.RecordBatch` from the dataset."""
        pass


class _SharedEpoch:
    """Epoch storage that can reach persistent DataLoader workers.

    The epoch is a plain int until :class:`lance.torch.data.LanceDataset` calls
    :meth:`_share_epoch_with_workers`. A persistent worker keeps the sampler copy
    it received at startup, so an int set by ``set_epoch`` in the main process
    never reaches it. Torch's multiprocessing pickler sends a shared-memory tensor
    as a handle to the same storage, so once shared, DataLoader workers and
    shallow copies of the sampler read the epoch the main process last set.
    """

    _epoch_value: Union[int, torch.Tensor] = 0

    @property
    def _epoch(self) -> int:
        return int(self._epoch_value)

    @_epoch.setter
    def _epoch(self, epoch: int) -> None:
        try:
            epoch = operator.index(epoch)
        except TypeError:
            # Earlier releases accepted float epochs, so keep accepting integral
            # ones and reject the rest rather than truncating them.
            if isinstance(epoch, float) and epoch.is_integer():
                epoch = int(epoch)
            else:
                raise TypeError(f"epoch must be an integer, got {epoch!r}") from None
        if isinstance(self._epoch_value, int):
            self._epoch_value = epoch
        else:
            # The tensor is an inference tensor when it was created or copied
            # inside inference mode, and those only accept in-place updates
            # there. A normal tensor updated there stays normal and shared.
            with torch.inference_mode():
                self._epoch_value.fill_(epoch)

    def set_epoch(self, epoch: int):
        """Set the epoch that is combined with ``seed`` to shuffle.

        Call it before each epoch. Once the sampler is passed to
        :class:`lance.torch.data.LanceDataset`, DataLoader workers and shallow
        copies of the sampler share one epoch, so per-worker epochs set in
        ``worker_init_fn`` overwrite each other. Copies made with :mod:`pickle` or
        :func:`copy.deepcopy` keep an independent epoch.
        """
        self._epoch = epoch

    def __setstate__(self, state: Any) -> None:
        # A subclass with __slots__ pickles as (__dict__, slots).
        state, slots = state if isinstance(state, tuple) else (state, None)
        state = dict(state or {})
        # Samplers pickled by earlier releases stored the epoch as ``_epoch``,
        # which the property now shadows.
        legacy_epoch = state.pop("_epoch", None)
        self.__dict__.update(state)
        for name, value in (slots or {}).items():
            setattr(self, name, value)
        if legacy_epoch is not None and "_epoch_value" not in state:
            self._epoch = legacy_epoch

    def _share_epoch_with_workers(self) -> None:
        value = self._epoch_value
        if not isinstance(value, int) and value.device.type == "meta":
            raise ValueError(
                "the sampler's epoch is a tensor on the meta device and has no "
                "value; load the sampler onto the CPU"
            )
        # Shared memory is CPU only, so pin the tensor there: a default device
        # (e.g. CUDA) or torch.load(map_location=...) must not redirect it.
        if isinstance(value, int) or value.device.type != "cpu":
            self._epoch_value = torch.tensor(
                int(value), dtype=torch.int64, device="cpu"
            )
        # A deep copy of a shared sampler holds an unshared tensor. A tensor
        # received from another process is already shared, and sharing it again
        # under a strategy other than the sender's would move it to new storage
        # the sender never writes.
        if not self._epoch_value.is_shared():
            self._epoch_value.share_memory_()


class FragmentSampler(Sampler):
    """Sampling over Fragments.

    To implement a new `FragmentSampler`, you can implement the `iter_fragments` method
    to yield fragments in desired order.
    """

    def __call__(
        self,
        dataset: lance.LanceDataset,
        *args,
        batch_size: int = 128,
        columns: Optional[Union[List[str], Dict[str, str]]] = None,
        filter: Optional[str] = None,
        batch_readahead: int = 16,
        with_row_id: Optional[bool] = None,
        **kwargs,
    ) -> Generator[pa.RecordBatch, None, None]:
        fragments = list(self.iter_fragments(dataset, *args, **kwargs))
        defaults = getattr(dataset, "_default_scan_options", None) or {}
        # Compare in order: a reordered (shuffled) list would apply the window
        # to the new order.
        if any(defaults.get(key) is not None for key in _WHOLE_SCAN_OPTIONS) and [
            fragment.fragment_id for fragment in fragments
        ] != [fragment.fragment_id for fragment in _sampler_fragments(dataset)]:
            yield from _scan_rows_in_fragments(
                dataset,
                self._owned_fragment_ids(dataset, fragments),
                batch_size=batch_size,
                columns=columns,
                filter=filter,
                batch_readahead=batch_readahead,
                with_row_id=with_row_id,
            )
            return
        scanner = dataset.scanner(
            batch_size=batch_size,
            columns=columns,
            filter=filter,
            with_row_id=with_row_id,
            batch_readahead=batch_readahead,
            fragments=fragments,
        )
        yield from scanner.to_batches()

    @abstractmethod
    def iter_fragments(
        self, ds: lance.LanceDataset, *args, **kwargs
    ) -> Generator[lance.LanceFragment, None, None]:
        """Iterate over data fragments."""
        pass

    def _owned_fragment_ids(
        self, dataset: lance.LanceDataset, fragments: list[lance.LanceFragment]
    ) -> set[int]:
        """IDs of the fragments whose rows of a whole-dataset scan this sampler
        yields."""
        return {fragment.fragment_id for fragment in fragments}


# Default scan options that pick rows from the whole scan. A scan of some of the
# fragments would apply them to those fragments alone: each shard would get its
# own window or its own top results.
_WHOLE_SCAN_OPTIONS = (
    "limit",
    "offset",
    *_SAVED_SEARCH_OPTIONS,
)


def _scan_rows_in_fragments(
    dataset: lance.LanceDataset,
    fragment_ids: set[int],
    *,
    batch_size: int,
    columns: Optional[Union[List[str], Dict[str, str]]],
    filter: Optional[str],
    batch_readahead: int,
    with_row_id: Optional[bool],
) -> Generator[pa.RecordBatch, None, None]:
    """Yield the rows of the dataset's scan that are stored in *fragment_ids*."""
    # Every rank runs this scan, so all of them must pick the same rows: an
    # unordered scan can apply the window to a different order each time.
    scanner = dataset.scanner(
        batch_size=batch_size,
        columns=columns,
        filter=filter,
        with_row_id=with_row_id,
        batch_readahead=batch_readahead,
        scan_in_order=True,
    )
    # The tags name the fragment that stored each row, also for deleted rows
    # and whatever the projection calls its columns.
    for tagged in scanner.scan_batches():
        if tagged.fragment.fragment_id in fragment_ids and tagged.record_batch.num_rows:
            yield tagged.record_batch


def _sampler_fragments(dataset: lance.LanceDataset) -> list[lance.LanceFragment]:
    # get_fragments() lists the whole manifest, even for a scoped dataset.
    fragments = (getattr(dataset, "_default_scan_options", None) or {}).get("fragments")
    return dataset.get_fragments() if fragments is None else list(fragments)


class FullScanSampler(FragmentSampler):
    """Default Sampler, which scan the entire dataset sequentially."""

    def iter_fragments(
        self, dataset: lance.LanceDataset, **kwargs
    ) -> Generator[lance.LanceFragment, None, None]:
        yield from _sampler_fragments(dataset)


class ShardedFragmentSampler(FragmentSampler, _SharedEpoch):
    """Sharded fragments by rank and world_size.

    Each rank / process will process a subset of the fragments.
    It yields batches from ``ds.fragments[rank::world_size]``.

    This sampler is more efficient than `ShardedBatchSampler` when the dataset is large.

    If the dataset's ``default_scan_options`` hold a ``limit``, an ``offset`` or a
    search, those apply to the whole scan: each rank reads the scan and keeps
    the rows stored in its fragments, in scan order. That scan runs in order
    even if ``scan_in_order`` is saved as ``False``, so that all ranks pick
    the same rows. ``limit`` and the ``k`` of a search then cap the rows of
    all ranks together, so some ranks can receive fewer rows or none. A
    fragment listed more than once in the saved scope belongs to the rank of
    its first position.

    Parameters
    ----------
    rank : int
        The rank of the process in the distributed cluster.
    world_size : int
        The total number of processes in the distributed cluster.
    randomize : bool
        If set true, randomize
    seed : int
        The random seed to use when randomize is set true.
    """

    def __init__(
        self, rank: int, world_size: int, randomize: bool = False, seed: int = 0
    ):
        super().__init__()

        self._rank = rank
        self._world_size = world_size
        self._randomize = randomize
        self._seed = seed
        self._epoch = 0

    @staticmethod
    def from_torch(randomize: bool = False, seed: int = 0) -> ShardedFragmentSampler:
        """Use from a PyTorch distributed environment.

        Automatically infer `rank` and `world_size` from :mod:`torch.distributed`.
        """
        import torch

        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
        return ShardedFragmentSampler(rank, world_size, randomize=randomize, seed=seed)

    def _ordered_fragments(
        self, dataset: lance.LanceDataset
    ) -> list[lance.LanceFragment]:
        fragments = _sampler_fragments(dataset)
        if self._randomize:
            random.Random(self._seed + self._epoch).shuffle(fragments)
        return fragments

    def iter_fragments(
        self, dataset: lance.LanceDataset, **kwargs
    ) -> Generator[lance.LanceFragment, None, None]:
        fragments = self._ordered_fragments(dataset)
        for idx in range(self._rank, len(fragments), self._world_size):
            yield fragments[idx]

    def _owned_fragment_ids(
        self, dataset: lance.LanceDataset, fragments: list[lance.LanceFragment]
    ) -> set[int]:
        # A fragment listed more than once belongs to the rank of its first
        # position only, so no two ranks yield the same rows.
        first: dict[int, int] = {}
        for idx, fragment in enumerate(self._ordered_fragments(dataset)):
            first.setdefault(fragment.fragment_id, idx)
        return {
            fragment_id
            for fragment_id, idx in first.items()
            if idx % self._world_size == self._rank
        }


class ShardedBatchSampler(Sampler, _SharedEpoch):
    """Sharded batch sampler.

    Without a filter, each rank reads every Nth batch of consecutive rows,
    where N is the world size. Setting ``randomize=True`` shuffles the order
    of these batches.

    With a filter, each rank streams every Nth matching row by default.
    Setting ``randomize=True`` shuffles batches within each rank using a
    bounded shuffle buffer. Each row stays on the same rank across epochs.

    If the dataset's ``default_scan_options`` select a subset of the rows and no
    filter is passed, the batches cover that subset. For saved search queries,
    each rank streams the search scan in order, keeping only its own batches so
    search-computed columns such as ``_distance``, ``_score``, and
    ``query_index`` are preserved without materializing the full result; setting
    ``randomize=True`` shuffles batches within each rank using a bounded
    shuffle buffer. For other saved selections, each rank stores the row IDs of
    the subset in memory.

    Set ``materialize_row_ids=True`` to collect the matching row IDs on each
    rank before fetching any batches. With ``randomize=True``, all ranks
    shuffle the same IDs using the seed plus epoch, then each rank reads
    every Nth ID from that permutation. This lets rows move between ranks.
    Use the same dataset version, filter, seed and epoch on all ranks.
    This option only affects filtered scans. Each rank stores all matching
    IDs in memory and fetches the projected columns for its own batches.

    Ranks can receive different numbers of batches when the number of batches
    is not a multiple of the world size. In distributed training the rank that
    runs out first stops joining collective calls such as all-reduce, and the
    other ranks wait until the process group times out. Set
    ``even_batches=False`` to keep only complete groups of ``world_size``
    batches, so every rank yields the same number of batches. Each epoch then
    drops at most ``world_size - 1`` trailing batches. This option does not
    support filtered reads.

    Examples
    --------
    >>> import lance
    >>> import pyarrow as pa
    >>> from lance.sampler import ShardedBatchSampler
    >>> ds = lance.write_dataset(pa.table({"id": range(10)}), "memory://shards")
    >>> sampler = ShardedBatchSampler(0, 2, randomize=True, materialize_row_ids=True)
    >>> sampler.set_epoch(1)
    >>> sum(len(batch) for batch in sampler(ds, filter="id >= 2"))
    4
    """

    # Samplers pickled before this option was added use the streaming path.
    _materialize_row_ids = False
    # Samplers pickled before this option was added keep every batch.
    _even_batches = True

    def __init__(
        self,
        rank: int,
        world_size: int,
        randomize: bool = False,
        seed: int = 0,
        *,
        materialize_row_ids: bool = False,
        even_batches: bool = True,
    ):
        self._materialize_row_ids = materialize_row_ids
        self._even_batches = even_batches
        self._rank = rank
        self._world_size = world_size
        self._randomize = randomize
        self._seed = seed
        self._epoch = 0

    def __len__(self):
        return self._len

    @staticmethod
    def from_torch(
        randomize: bool = False,
        seed: int = 0,
        *,
        materialize_row_ids: bool = False,
        even_batches: bool = True,
    ) -> ShardedBatchSampler:
        """Use it from a PyTorch distributed environment.

        Automatically infer `rank` and `world_size` from `torch.distributed`.
        """
        import torch

        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
        return ShardedBatchSampler(
            rank,
            world_size,
            randomize,
            seed,
            materialize_row_ids=materialize_row_ids,
            even_batches=even_batches,
        )

    # Performs a filtered scan of the dataset and then throws away all but the Nth
    # rows (where N is the world size)
    def _shard_scan(
        self,
        dataset: lance.LanceDataset,
        batch_size: int,
        columns: Optional[Union[List[str], Dict[str, str]]],
        batch_readahead: int,
        filter: str,
        with_row_id: Optional[bool],
    ) -> Generator[pa.RecordBatch, None, None]:
        accumulated_batches = []
        rows_accumulated = 0
        rows_to_skip = self._rank
        indices = None
        for batch in dataset.scanner(
            columns=columns,
            batch_readahead=batch_readahead,
            filter=filter,
            scan_in_order=True,
            with_row_id=with_row_id,
        ).to_batches():
            if rows_to_skip >= batch.num_rows:
                # This batch ends before this rank's next row.
                rows_to_skip -= batch.num_rows
                continue
            batch = batch.slice(rows_to_skip)
            # After slicing, each batch uses a prefix of the same strided indices.
            positions = range(0, batch.num_rows, self._world_size)
            if indices is None or len(indices) < len(positions):
                indices = pa.array(list(positions), type=pa.int64())
            rows_to_skip = (
                self._world_size - (batch.num_rows % self._world_size)
            ) % self._world_size
            batch = batch.take(indices.slice(0, len(positions)))

            # Add to our collection
            rows_accumulated += batch.num_rows
            accumulated_batches.append(batch)

            # If we have enough to generate 1 or more batches then do so
            if rows_accumulated >= batch_size:
                big_batch = (
                    pa.Table.from_batches(accumulated_batches)
                    .combine_chunks()
                    .to_batches()[0]
                )
                accumulated_batches = []
                while big_batch.num_rows >= batch_size:
                    next_batch = big_batch.slice(0, batch_size)
                    big_batch = big_batch.slice(batch_size)
                    yield next_batch
                rows_accumulated = big_batch.num_rows
                if big_batch.num_rows > 0:
                    accumulated_batches.append(big_batch)
        # deliver any batches left over, they will be <= batch
        # size but that is ok because we are done
        if accumulated_batches:
            last_batch = (
                pa.Table.from_batches(accumulated_batches)
                .combine_chunks()
                .to_batches()[0]
            )
            yield last_batch

    def _shuffle_batches(
        self, batches: Iterable[pa.RecordBatch]
    ) -> Generator[pa.RecordBatch, None, None]:
        rng = random.Random(self._seed + self._epoch)
        # A full Fisher-Yates shuffle would buffer the whole shard, so keep a
        # bounded shuffle buffer instead. Each new batch replaces a uniformly
        # chosen buffered batch, which is emitted. Fixed-range random
        # priorities do not work here: the buffer fills with high priorities
        # and later batches pass straight through in scan order.
        #
        # 256 batches is 32Ki rows with the default batch size. A larger
        # buffer mixes more but needs more memory.
        k = 256
        buffer: list[pa.RecordBatch] = []
        for batch in batches:
            if len(buffer) < k:
                buffer.append(batch)
                batch = None
            else:
                slot = rng.randrange(k)
                holder = [buffer[slot]]
                buffer[slot] = batch
                batch = None
                yield holder.pop()
        rng.shuffle(buffer)
        buffer.reverse()
        while buffer:
            yield buffer.pop()

    def _sample_filtered(
        self,
        dataset: lance.LanceDataset,
        batch_size: int,
        columns: Optional[Union[List[str], Dict[str, str]]],
        batch_readahead: int,
        filter: str,
        with_row_id: Optional[bool],
    ) -> Generator[pa.RecordBatch, None, None]:
        shard_scan = self._shard_scan(
            dataset, batch_size, columns, batch_readahead, filter, with_row_id
        )
        if not self._randomize:
            yield from shard_scan
            return
        yield from self._shuffle_batches(shard_scan)

    def _sample_by_row_id(
        self,
        dataset: lance.LanceDataset,
        batch_size: int,
        columns: Optional[Union[List[str], Dict[str, str]]],
        batch_readahead: int,
        filter: str,
    ) -> Generator[pa.RecordBatch, None, None]:
        # Resolve the IDs against the same snapshot even if the caller writes
        # to the dataset between batches.
        snapshot = copy.copy(dataset)
        row_ids = snapshot.to_table(
            columns=[],
            filter=filter,
            with_row_id=True,
            scan_in_order=True,
            batch_readahead=batch_readahead,
            include_deleted_rows=False,
        )["_rowid"].to_numpy()
        if self._randomize:
            # NumPy requires a non-negative seed, including for negative epochs.
            rng = np.random.default_rng((int(self._seed) + self._epoch) % (1 << 64))
            row_ids = rng.permutation(row_ids)
        shard = row_ids[self._rank :: self._world_size]
        for start in range(0, len(shard), batch_size):
            ids = pa.array(shard[start : start + batch_size])
            yield from snapshot.take_row_ids(ids, columns=columns).to_batches()

    def _batch_starts(self, total: int, batch_size: int) -> Union[range, List[int]]:
        """Offsets of the batches this rank reads out of ``total`` rows."""
        stop = total
        if not self._even_batches:
            num_batches = -(-total // batch_size)
            # Keep complete groups of world_size batches so every rank gets the
            # same count; the last kept batch may still be shorter than batch_size.
            kept_batches = num_batches - num_batches % self._world_size
            stop = min(total, kept_batches * batch_size)
        starts: Union[range, List[int]] = range(
            self._rank * batch_size, stop, self._world_size * batch_size
        )
        if self._randomize:
            starts = list(starts)
            random.Random(self._seed + self._epoch).shuffle(starts)
        return starts

    @staticmethod
    def _combine_batches(chunks: list[pa.RecordBatch]) -> list[pa.RecordBatch]:
        if len(chunks) == 1:
            return [chunks[0]]
        if chunks[0].num_columns == 0:
            total_rows = sum(chunk.num_rows for chunk in chunks)
            batch = pa.RecordBatch.from_arrays(
                [pa.nulls(total_rows)], names=["_"]
            ).select([])
            if chunks[0].schema.metadata:
                batch = batch.replace_schema_metadata(chunks[0].schema.metadata)
            return [batch]
        return pa.Table.from_batches(chunks).combine_chunks().to_batches()

    def _prepare_saved_search_scan(
        self,
        dataset: lance.LanceDataset,
        batch_size: int,
        columns: Optional[Union[List[str], Dict[str, str]]],
        with_row_id: Optional[bool],
    ) -> tuple[
        lance.LanceDataset,
        Optional[Union[List[str], Dict[str, str]]],
        Dict[str, Any],
    ]:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if isinstance(columns, (list, tuple)):
            columns = list(dict.fromkeys(columns))
        if with_row_id is not None:
            with_row_id = bool(with_row_id)
        scanner_kwargs: Dict[str, Any] = {}
        if with_row_id is not None:
            scanner_kwargs["with_row_id"] = with_row_id
        defaults = getattr(dataset, "_default_scan_options", None) or {}
        if columns is None and isinstance(defaults.get("columns"), dict):
            columns = dict(defaults["columns"])
        updated_defaults = dict(defaults)
        changed = False
        if updated_defaults:
            if columns is not None and updated_defaults.get("columns") is not None:
                del updated_defaults["columns"]
                changed = True
            elif columns is None and isinstance(
                updated_defaults.get("columns"), (list, tuple)
            ):
                saved_cols = list(dict.fromkeys(updated_defaults["columns"]))
                if saved_cols != updated_defaults["columns"]:
                    updated_defaults["columns"] = saved_cols
                    changed = True
            for flag in ("with_row_id", "with_row_address"):
                val = updated_defaults.get(flag)
                if val is not None and not isinstance(val, bool):
                    updated_defaults[flag] = bool(val)
                    changed = True

        has_override, override = (
            _instance_scanner_override(dataset)
            if isinstance(dataset, lance.LanceDataset)
            else (False, None)
        )
        if isinstance(dataset, lance.LanceDataset) and not has_override:
            if type(dataset) is lance.LanceDataset:
                snapshot = copy.copy(dataset)
                if changed:
                    snapshot._default_scan_options = updated_defaults
            elif changed:
                snapshot = _copy_dataset_with_scan_options(dataset, updated_defaults)
            else:
                snapshot = dataset
        elif isinstance(dataset, lance.LanceDataset) and has_override:
            if changed and _can_rebind_scanner_override(override, dataset):
                snapshot = _copy_dataset_with_scan_options(dataset, updated_defaults)
                rebound = _rebind_scanner_override(override, dataset, snapshot)
                object.__setattr__(snapshot, "scanner", rebound)
            else:
                snapshot = dataset
                if defaults:
                    if columns is None and isinstance(
                        defaults.get("columns"), (list, tuple)
                    ):
                        columns = list(dict.fromkeys(defaults["columns"]))
                    if (
                        with_row_id is None
                        and defaults.get("with_row_id") is not None
                        and not isinstance(defaults["with_row_id"], bool)
                    ):
                        scanner_kwargs["with_row_id"] = bool(defaults["with_row_id"])
                    if defaults.get("with_row_address") is not None and not isinstance(
                        defaults["with_row_address"], bool
                    ):
                        scanner_kwargs["with_row_address"] = bool(
                            defaults["with_row_address"]
                        )
        else:
            snapshot = dataset
            if defaults:
                if columns is None and isinstance(
                    defaults.get("columns"), (list, tuple)
                ):
                    columns = list(dict.fromkeys(defaults["columns"]))
                if (
                    with_row_id is None
                    and defaults.get("with_row_id") is not None
                    and not isinstance(defaults["with_row_id"], bool)
                ):
                    scanner_kwargs["with_row_id"] = bool(defaults["with_row_id"])
                if defaults.get("with_row_address") is not None and not isinstance(
                    defaults["with_row_address"], bool
                ):
                    scanner_kwargs["with_row_address"] = bool(
                        defaults["with_row_address"]
                    )
        return snapshot, columns, scanner_kwargs

    def _plan_saved_search_narrow(
        self,
        snapshot: lance.LanceDataset,
        batch_size: int,
        columns: Optional[Union[List[str], Dict[str, str]]],
        batch_readahead: int,
        scanner_kwargs: Dict[str, Any],
    ) -> Optional[
        tuple[
            lance.LanceDataset,
            pa.Schema,
            lance.LanceScanner,
            Optional[Union[List[str], Dict[str, str]]],
            List[tuple[str, str, str]],
        ]
    ]:
        # Build target_scanner only to inspect the projected schema (no I/O).
        target_scanner = snapshot.scanner(
            columns=columns,
            batch_size=batch_size,
            scan_in_order=True,
            batch_readahead=batch_readahead,
            include_deleted_rows=False,
            **scanner_kwargs,
        )
        target_schema = target_scanner.projected_schema

        plain_snapshot = copy.copy(snapshot)
        plain_snapshot._default_scan_options = None
        narrow_snapshot = copy.copy(snapshot)
        narrow_defaults = getattr(narrow_snapshot, "_default_scan_options", None)
        if isinstance(narrow_defaults, dict) and "columns" in narrow_defaults:
            narrow_snapshot._default_scan_options = {
                key: value for key, value in narrow_defaults.items() if key != "columns"
            }
        try:
            physical_names = set(
                plain_snapshot.scanner(
                    blob_handling="all_binary"
                ).projected_schema.names
            )
        except (OSError, ValueError, pa.ArrowException):
            return None

        try:
            base_narrow_names = set(
                narrow_snapshot.scanner(
                    columns=[],
                    with_row_id=True,
                    disable_scoring_autoprojection=False,
                    include_deleted_rows=False,
                ).projected_schema.names
            )
        except (OSError, ValueError, pa.ArrowException):
            return None
        active_search_cols = tuple(
            name for name in _SEARCH_COMPUTED_COLUMNS if name in base_narrow_names
        )
        narrow_only = set(active_search_cols) | {"_rowid", "_rowaddr", "_rowoffset"}

        need_row_addr = False
        take_columns: Optional[Union[List[str], Dict[str, str]]] = None
        narrow_columns: Union[List[str], Dict[str, str]]
        source_by_name: Dict[str, tuple[str, str]] = {}

        if isinstance(columns, dict):
            active_search_lower = {name.lower() for name in active_search_cols}
            colliding_physical_names = {
                name for name in physical_names if name.lower() in active_search_lower
            }
            reserved_aliases = (
                set(target_schema.names)
                | physical_names
                | set(_SEARCH_COMPUTED_COLUMNS)
                | _SYSTEM_COLUMN_NAMES
            )
            take_dict: Dict[str, str] = {}
            narrow_dict: Dict[str, str] = {}
            alias_idx = 0
            while True:
                probe_alias = f"__lance_sampler_probe_{alias_idx}"
                alias_idx += 1
                if probe_alias not in reserved_aliases:
                    reserved_aliases.add(probe_alias)
                    break
            for out_name, expr in columns.items():
                if out_name not in target_schema.names:
                    return None
                target_field = target_schema.field(out_name)
                use_take = False
                if not (
                    colliding_physical_names
                    and _plain_expr_reads_colliding_column(
                        plain_snapshot,
                        expr,
                        colliding_physical_names,
                        probe_alias,
                    )
                ):
                    try:
                        dry_schema = plain_snapshot.take_row_ids(
                            [], columns={out_name: expr}
                        ).schema
                    except (OSError, ValueError, pa.ArrowException):
                        dry_schema = None
                    if (
                        dry_schema is not None
                        and dry_schema.names == [out_name]
                        and _fields_compatible(dry_schema.field(out_name), target_field)
                    ):
                        use_take = True
                if use_take:
                    take_dict[out_name] = expr
                    source_by_name[out_name] = ("take", out_name)
                else:
                    # Allocate a fresh alias so expressions targeting _rowid or
                    # score names never overwrite the join key or auto-projected
                    # search metadata columns.
                    while True:
                        alias = f"__lance_sampler_narrow_{alias_idx}"
                        alias_idx += 1
                        if alias not in reserved_aliases:
                            reserved_aliases.add(alias)
                            break
                    narrow_dict[alias] = expr
                    source_by_name[out_name] = ("narrow", alias)

            for name in target_schema.names:
                if name in source_by_name:
                    continue
                if name == "_rowaddr":
                    need_row_addr = True
                source_by_name[name] = ("narrow", name)

            narrow_columns = narrow_dict if narrow_dict else []
            take_columns = take_dict if take_dict else None
        else:
            narrow_cols: List[str] = []
            take_names: List[str] = []
            effective_columns = (
                columns
                if columns is not None
                else (getattr(snapshot, "_default_scan_options", None) or {}).get(
                    "columns"
                )
            )
            explicit_list_cols = (
                set(effective_columns)
                if isinstance(effective_columns, (list, tuple))
                else set()
            )
            for name in target_schema.names:
                bare = name if name in physical_names else _unquote_single_ident(name)
                if bare in narrow_only:
                    source_by_name[name] = ("narrow", name)
                    if bare == "_rowaddr":
                        if name == "_rowaddr" and name not in explicit_list_cols:
                            need_row_addr = True
                        else:
                            narrow_cols.append(name)
                    elif bare == "_rowid":
                        if name != "_rowid":
                            narrow_cols.append(name)
                    elif bare == "_rowoffset":
                        narrow_cols.append(name)
                    elif name in explicit_list_cols:
                        narrow_cols.append(name)
                else:
                    take_names.append(name)
                    source_by_name[name] = ("take", name)

            if take_names:
                if all(
                    name in physical_names and "." not in name and "`" not in name
                    for name in take_names
                ):
                    take_columns = take_names
                else:
                    take_columns = {
                        name: _sql_field_path_for_take(name, physical_names)
                        for name in take_names
                    }
                # Always dry-run against plain take_row_ids so incompatible
                # storage/scan projections (e.g. blob_handling="all_binary")
                # fall back cleanly to streaming without crashing or mismatching.
                try:
                    dry_schema = plain_snapshot.take_row_ids(
                        [], columns=take_columns
                    ).schema
                except (OSError, ValueError, pa.ArrowException):
                    return None
                if dry_schema.names != take_names or any(
                    not _fields_compatible(
                        dry_schema.field(name), target_schema.field(name)
                    )
                    for name in take_names
                ):
                    return None
            narrow_columns = narrow_cols

        column_sources: List[tuple[str, str, str]] = [
            (name, source_by_name[name][0], source_by_name[name][1])
            for name in target_schema.names
        ]
        try:
            narrow_scanner = narrow_snapshot.scanner(
                columns=narrow_columns,
                batch_size=batch_size,
                scan_in_order=True,
                batch_readahead=batch_readahead,
                include_deleted_rows=False,
                with_row_id=True,
                with_row_address=need_row_addr,
            )
        except (OSError, ValueError, pa.ArrowException):
            return None

        narrow_schema = narrow_scanner.projected_schema
        if "_rowid" not in narrow_schema.names or not narrow_schema.field(
            "_rowid"
        ).type.equals(pa.uint64()):
            return None
        for target_name, kind, src_name in column_sources:
            if kind != "narrow":
                continue
            if src_name not in narrow_schema.names or not _fields_compatible(
                narrow_schema.field(src_name), target_schema.field(target_name)
            ):
                return None

        return (
            plain_snapshot,
            target_schema,
            narrow_scanner,
            take_columns,
            column_sources,
        )

    def _iter_saved_search_narrow(
        self,
        plain_snapshot: lance.LanceDataset,
        target_schema: pa.Schema,
        narrow_scanner: lance.LanceScanner,
        take_columns: Optional[Union[List[str], Dict[str, str]]],
        column_sources: List[tuple[str, str, str]],
        batch_size: int,
    ) -> Generator[pa.RecordBatch, None, None]:
        # Indexed FTS can emit the entire hit set in one native batch regardless
        # of batch_size, so scan only row IDs, scores, and score-dependent
        # expressions upfront, then take payloads per assigned rank batch.
        narrow_table = narrow_scanner.to_table()
        if narrow_table.num_rows == 0:
            return
        narrow_table = narrow_table.combine_chunks()
        total = narrow_table.num_rows
        for start in self._batch_starts(total, batch_size):
            length = min(batch_size, total - start)
            narrow_slice = narrow_table.slice(start, length)
            if take_columns is None:
                if len(target_schema) == 0:
                    out_batch = pa.RecordBatch.from_arrays(
                        [pa.nulls(length)], names=["_"]
                    ).select([])
                    if target_schema.metadata:
                        out_batch = out_batch.replace_schema_metadata(
                            target_schema.metadata
                        )
                else:
                    arrays = [
                        narrow_slice.column(src).combine_chunks()
                        for _, _, src in column_sources
                    ]
                    out_batch = pa.RecordBatch.from_arrays(arrays, schema=target_schema)
                    arrays = None
                narrow_slice = None
                holder = [out_batch]
                out_batch = None
                yield holder.pop()
                continue

            ids = narrow_slice.column("_rowid")
            taken = plain_snapshot.take_row_ids(
                ids, columns=take_columns, missing_row_policy="error"
            )
            ids = None
            taken_batches = taken.combine_chunks().to_batches()
            taken = None
            if not self._even_batches and len(taken_batches) > 1:
                taken_batches = None
                narrow_slice = None
                raise ValueError(
                    "Logical batch exceeds single RecordBatch capacity "
                    "and cannot preserve equal batch counts with "
                    "even_batches=False; reduce batch_size or use "
                    "large_binary/large_string columns."
                )
            sub_offset = 0
            for tb in taken_batches:
                tb_len = tb.num_rows
                sub_narrow = narrow_slice.slice(sub_offset, tb_len)
                arrays = [
                    tb.column(src)
                    if kind == "take"
                    else sub_narrow.column(src).combine_chunks()
                    for _, kind, src in column_sources
                ]
                out_batch = pa.RecordBatch.from_arrays(arrays, schema=target_schema)
                arrays = None
                sub_narrow = None
                tb = None
                sub_offset += tb_len
                holder = [out_batch]
                out_batch = None
                yield holder.pop()
            taken_batches = None
            narrow_slice = None

    def _iter_saved_search_batches(
        self,
        dataset: lance.LanceDataset,
        batch_size: int,
        columns: Optional[Union[List[str], Dict[str, str]]],
        batch_readahead: int,
        with_row_id: Optional[bool],
        *,
        _prepared: Optional[
            tuple[
                lance.LanceDataset,
                Optional[Union[List[str], Dict[str, str]]],
                Dict[str, Any],
            ]
        ] = None,
    ) -> Generator[pa.RecordBatch, None, None]:
        # Streaming fallback for subclasses, replaced-scanner instances, and
        # saved-search projections that cannot split into narrow scan + take.
        if _prepared is None:
            snapshot, columns, scanner_kwargs = self._prepare_saved_search_scan(
                dataset, batch_size, columns, with_row_id
            )
        else:
            snapshot, columns, scanner_kwargs = _prepared
        scanner = snapshot.scanner(
            columns=columns,
            batch_size=batch_size,
            scan_in_order=True,
            batch_readahead=batch_readahead,
            include_deleted_rows=False,
            **scanner_kwargs,
        )

        batch_idx = 0
        batch_pos = 0
        current_chunks: list[pa.RecordBatch] = []
        last_rank = self._world_size - 1
        if self._even_batches:
            for raw_batch in scanner.to_batches():
                num_rows = raw_batch.num_rows
                offset = 0
                while offset < num_rows:
                    take = min(batch_size - batch_pos, num_rows - offset)
                    is_mine = batch_idx % self._world_size == self._rank
                    if is_mine:
                        chunk = (
                            raw_batch
                            if offset == 0 and take == num_rows
                            else raw_batch.slice(offset, take)
                        )
                        current_chunks.append(chunk)
                        chunk = None

                    offset += take
                    if offset == num_rows:
                        raw_batch = None
                    batch_pos += take
                    if batch_pos == batch_size:
                        if is_mine:
                            combined = self._combine_batches(current_chunks)
                            current_chunks = []
                            combined.reverse()
                            while combined:
                                yield combined.pop()
                        batch_idx += 1
                        batch_pos = 0
                raw_batch = None

            if current_chunks:
                combined = self._combine_batches(current_chunks)
                current_chunks = []
                combined.reverse()
                while combined:
                    yield combined.pop()
        else:
            my_round_batch: Optional[pa.RecordBatch] = None
            round_split = False
            for raw_batch in scanner.to_batches():
                num_rows = raw_batch.num_rows
                offset = 0
                while offset < num_rows:
                    take = min(batch_size - batch_pos, num_rows - offset)
                    slot_rank = batch_idx % self._world_size
                    is_mine = slot_rank == self._rank
                    chunk = (
                        raw_batch
                        if offset == 0 and take == num_rows
                        else raw_batch.slice(offset, take)
                    )
                    current_chunks.append(chunk)
                    chunk = None

                    offset += take
                    if offset == num_rows:
                        raw_batch = None
                    batch_pos += take
                    if batch_pos == batch_size:
                        combined = self._combine_batches(current_chunks)
                        current_chunks = []
                        if len(combined) > 1:
                            round_split = True
                        elif is_mine:
                            my_round_batch = combined[0]
                        combined = None
                        if slot_rank == last_rank:
                            if round_split:
                                my_round_batch = None
                                raise ValueError(
                                    "Logical batch exceeds single RecordBatch capacity "
                                    "and cannot preserve equal batch counts with "
                                    "even_batches=False; reduce batch_size or use "
                                    "large_binary/large_string columns."
                                )
                            holder = [my_round_batch]
                            my_round_batch = None
                            round_split = False
                            yield holder.pop()
                        batch_idx += 1
                        batch_pos = 0
                raw_batch = None

            if current_chunks and batch_idx % self._world_size == last_rank:
                combined = self._combine_batches(current_chunks)
                current_chunks = []
                if len(combined) > 1:
                    round_split = True
                elif self._rank == last_rank:
                    my_round_batch = combined[0]
                combined = None
                if round_split:
                    my_round_batch = None
                    raise ValueError(
                        "Logical batch exceeds single RecordBatch capacity "
                        "and cannot preserve equal batch counts with "
                        "even_batches=False; reduce batch_size or use "
                        "large_binary/large_string columns."
                    )
                holder = [my_round_batch]
                my_round_batch = None
                yield holder.pop()
            else:
                my_round_batch = None
                current_chunks = []

    def _sample_saved_search(
        self,
        dataset: lance.LanceDataset,
        batch_size: int,
        columns: Optional[Union[List[str], Dict[str, str]]],
        batch_readahead: int,
        with_row_id: Optional[bool],
    ) -> Generator[pa.RecordBatch, None, None]:
        prepared = self._prepare_saved_search_scan(
            dataset, batch_size, columns, with_row_id
        )
        snapshot, norm_columns, scanner_kwargs = prepared
        defaults = getattr(dataset, "_default_scan_options", None) or {}
        has_custom_override = isinstance(dataset, lance.LanceDataset) and (
            _instance_scanner_override(dataset)[0] or "take_row_ids" in vars(dataset)
        )
        if (
            type(dataset) is lance.LanceDataset
            and not has_custom_override
            and defaults.get("substrait_aggregate") is None
        ):
            plan = self._plan_saved_search_narrow(
                snapshot, batch_size, norm_columns, batch_readahead, scanner_kwargs
            )
            if plan is not None:
                yield from self._iter_saved_search_narrow(*plan, batch_size=batch_size)
                return

        batches = self._iter_saved_search_batches(
            dataset,
            batch_size,
            columns,
            batch_readahead,
            with_row_id,
            _prepared=prepared,
        )
        if self._randomize:
            yield from self._shuffle_batches(batches)
        else:
            yield from batches

    def _sample_saved_selection(
        self,
        dataset: lance.LanceDataset,
        batch_size: int,
        columns: Optional[Union[List[str], Dict[str, str]]],
        batch_readahead: int,
    ) -> Generator[pa.RecordBatch, None, None]:
        # Offsets passed to take and take_scan address the whole dataset, not the
        # saved scan, so resolve the selected rows once and take them by ID.
        snapshot = copy.copy(dataset)
        row_ids = snapshot.to_table(
            columns=[],
            with_row_id=True,
            scan_in_order=True,
            batch_readahead=batch_readahead,
            include_deleted_rows=False,
        )["_rowid"].combine_chunks()
        for start in self._batch_starts(len(row_ids), batch_size):
            ids = row_ids.slice(start, batch_size)
            yield from snapshot.take_row_ids(ids, columns=columns).to_batches()

    def _sample_all(
        self,
        dataset: lance.LanceDataset,
        batch_size: int,
        columns: Optional[Union[List[str], Dict[str, str]]],
        batch_readahead: int,
    ) -> Generator[pa.RecordBatch, None, None]:
        # A computed projection calls take once per batch, unlike native take_scan.
        # Keep every take on the version used to plan the ranges.
        if isinstance(columns, dict):
            dataset = copy.copy(dataset)
        total = dataset.count_rows()
        starts = self._batch_starts(total, batch_size)

        if isinstance(columns, dict):
            # take_scan reads plain columns only; take evaluates the expressions.
            return (
                batch
                for start in starts
                for batch in dataset.take(
                    range(start, min(start + batch_size, total)), columns=columns
                ).to_batches()
            )
        return dataset._ds.take_scan(
            ((start, min(start + batch_size, total)) for start in starts),
            columns=columns,
            batch_readahead=batch_readahead,
        )

    def __call__(
        self,
        dataset: lance.LanceDataset,
        *args,
        batch_size: int = 128,
        columns: Optional[Union[List[str], Dict[str, str]]] = None,
        filter: Optional[str] = None,
        batch_readahead: int = 16,
        with_row_id: Optional[bool] = None,
        **kwargs,
    ) -> Generator[pa.RecordBatch, None, None]:
        if filter is not None and not self._even_batches:
            raise ValueError(
                "even_batches=False is not supported with a filter, "
                f"got filter={filter!r}"
            )
        if filter is not None and not self._materialize_row_ids:
            return self._sample_filtered(
                dataset, batch_size, columns, batch_readahead, filter, with_row_id
            )
        if filter is None and _has_saved_search(dataset):
            return self._sample_saved_search(
                dataset, batch_size, columns, batch_readahead, with_row_id
            )

        columns = _take_columns(dataset, columns, with_row_id)
        if filter is not None:
            return self._sample_by_row_id(
                dataset, batch_size, columns, batch_readahead, filter
            )
        if _has_saved_row_selection(dataset):
            return self._sample_saved_selection(
                dataset, batch_size, columns, batch_readahead
            )
        return self._sample_all(dataset, batch_size, columns, batch_readahead)


class ShardedFixedBatchSampler(ShardedBatchSampler):
    """
    Sharded fixed batch sampler for distributed index-based batching.

    This sampler is designed for static datasets with a known total number of rows.
    It divides the dataset into consecutive index ranges (batches) and assigns each
    process (rank) a unique subset of these batches for efficient distributed loading.

    Features:
    - Requires `total_num_rows` and `batch_size` to be specified.
    - Each rank receives consecutive, non-overlapping index ranges.
    - Length reports this rank's batch count, including partial batches and
      zero batches for ranks beyond the dataset.
    - Optionally randomizes the order of batches per epoch if `randomize=True`.
    - Suitable for integration with PyTorch DataLoader or similar frameworks.

    Example (total_num_rows=1000, world_size=4, batch_size=100):
    - Rank 0: [0-99], [100-199], [200-249]
    - Rank 1: [250-349], [350-449], [450-499]
    - Rank 2: [500-599], [600-699], [700-749]
    - Rank 3: [750-849], [850-949], [950-999]

    Parameters
    ----------
    rank : int
        The rank (process index) in the distributed cluster.
    world_size : int
        The total number of processes in the distributed cluster.
    randomize : bool, default False
        Whether to randomize the order of batches for each epoch.
        Sequential iteration retains only the current batch. Randomized iteration
        also retains one start offset per batch.
    seed : int, default 0
        Random seed for reproducibility when randomize is enabled.
    batch_size : int, default 0
        The number of rows per batch. Must be positive for nonempty datasets.
    total_num_rows : int, default 0
        The non-negative total number of rows in the dataset. Empty datasets
        yield no batches, including with the default batch size of zero.
    """

    def __init__(
        self,
        rank: int,
        world_size: int,
        randomize: bool = False,
        seed: int = 0,
        batch_size: int = 0,
        total_num_rows: int = 0,
    ):
        if world_size <= 0:
            raise ValueError(f"world_size must be positive, got {world_size}")
        if not 0 <= rank < world_size:
            raise ValueError(
                f"rank must satisfy 0 <= rank < world_size ({world_size}), got {rank}"
            )
        if total_num_rows < 0:
            raise ValueError(
                f"total_num_rows must be non-negative, got {total_num_rows}"
            )
        if batch_size < 0 or (batch_size == 0 and total_num_rows > 0):
            raise ValueError(
                "batch_size must be non-negative for empty datasets and positive "
                f"otherwise, got batch_size={batch_size}, "
                f"total_num_rows={total_num_rows}"
            )
        super().__init__(rank, world_size, randomize, seed)
        self._total_num_rows = total_num_rows
        self._batch_size = batch_size
        per_rank = (total_num_rows + world_size - 1) // world_size
        self._start = min(rank * per_rank, total_num_rows)
        self._end = min(self._start + per_rank, total_num_rows)
        self._len = self._compute_length()

    # The sampler here is mainly implemented with the hope that
    # the data of batch_size are all adjacent, so we don't want
    # to use filter to break this adjacent feature.
    def _compute_length(self):
        num_rows = self._end - self._start
        if num_rows == 0:
            return 0
        return (num_rows + self._batch_size - 1) // self._batch_size

    def __len__(self):
        return self._len

    def __iter__(self) -> Generator[List[int], None, None]:
        start, end = self._start, self._end

        batch_starts: Union[range, List[int]] = (
            range(start, end, self._batch_size) if start < end else range(0)
        )

        if self._randomize:
            batch_starts = list(batch_starts)
            random.Random(self._seed + self._epoch).shuffle(batch_starts)

        for current in batch_starts:
            yield list(range(current, min(current + self._batch_size, end)))

    @staticmethod
    def from_torch(
        batch_size: int, total_num_rows: int, randomize: bool = False, seed: int = 0
    ) -> ShardedFixedBatchSampler:
        import torch

        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
        return ShardedFixedBatchSampler(
            rank, world_size, randomize, seed, batch_size, total_num_rows
        )
