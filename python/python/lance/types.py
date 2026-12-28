# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

from __future__ import annotations

import datetime
import decimal
import itertools
import math
from dataclasses import dataclass
from functools import singledispatch
from numbers import Number
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Iterable,
    Iterator,
    Literal,
    Optional,
    Union,
)

import pyarrow as pa
import pyarrow.dataset
from pyarrow import RecordBatch

from .dependencies import (
    _check_for_hugging_face,
    _check_for_numpy,
    _check_for_pandas,
    _check_for_polars,
    _is_pydantic_base_model,
    _validate_pydantic_list,
)
from .dependencies import numpy as np
from .dependencies import pandas as pd
from .dependencies import polars as pl

if TYPE_CHECKING:
    from pyarrow.dataset import Dataset as ArrowDataset
    from pyarrow.dataset import Scanner as ArrowScanner
    from pydantic import BaseModel

    from .dependencies import datasets

    ReaderLike = Union[
        pd.DataFrame,
        pl.DataFrame,
        pa.Table,
        pa.RecordBatch,
        pa.RecordBatchReader,
        ArrowDataset,
        ArrowScanner,
        datasets.Dataset,
        datasets.IterableDataset,
        dict[str, Any],
        list[dict[str, Any]],
        list[BaseModel],
        Iterable[RecordBatch],
    ]


def _casting_recordbatch_iter(
    input_iter: Iterable[pa.RecordBatch], schema: pa.Schema
) -> Iterable[pa.RecordBatch]:
    """
    Wrapper around an iterator of record batches. If the batches don't match the
    schema, try to cast them to the schema. If that fails, raise an error.

    This is helpful for users who might have written the iterator with default
    data types in PyArrow, but specified more specific types in the schema. For
    example, PyArrow defaults to float64 for floating point types, but Lance
    uses float32 for vectors.
    """
    for batch in input_iter:
        if not isinstance(batch, pa.RecordBatch):
            raise TypeError(f"Expected RecordBatch, got {type(batch)}")
        if batch.schema != schema:
            table = pa.Table.from_batches([batch])
            if table.column_names != schema.names and sorted(
                table.column_names
            ) == sorted(schema.names):
                # Table.cast matches fields by position, so line them up by name.
                table = table.select(schema.names)
            try:
                # RecordBatch doesn't have a cast method, but table does.
                cast = table.cast(schema).to_batches()
                # An empty batch can come back as no batches at all.
                batch = cast[0] if cast else pa.RecordBatch.from_pylist([], schema)
            except pa.lib.ArrowInvalid:
                raise ValueError(
                    f"Input RecordBatch iterator yielded a batch with schema that "
                    f"does not match the expected schema.\nExpected:\n{schema}\n"
                    f"Got:\n{batch.schema}"
                )
        yield batch


def _is_struct(dt: pa.DataType) -> bool:
    if isinstance(dt, pa.ExtensionType):
        dt = dt.storage_type
    return pa.types.is_struct(dt)


def _nests_struct(dt: pa.DataType) -> bool:
    """Whether slicing an array of this type also slices a struct inside it.

    That holds for a struct inside a struct or a fixed-size list. The offsets of
    a list or map keep a slice from reaching its values.
    """
    if isinstance(dt, pa.ExtensionType):
        return _nests_struct(dt.storage_type)
    if pa.types.is_struct(dt):
        children = [dt.field(i).type for i in range(dt.num_fields)]
    elif pa.types.is_fixed_size_list(dt):
        children = [dt.value_type]
    else:
        return False
    return any(_is_struct(child) or _nests_struct(child) for child in children)


def _rebase_array(array: pa.Array) -> pa.Array:
    if isinstance(array, pa.ExtensionArray):
        return pa.ExtensionArray.from_storage(array.type, _rebase_array(array.storage))
    if pa.types.is_struct(array.type) and array.type.num_fields > 0:
        # `field` applies the offset to the child, so no values are copied.
        indices = range(array.type.num_fields)
        return pa.StructArray.from_arrays(
            [_rebase_array(array.field(i)) for i in indices],
            fields=[array.type.field(i) for i in indices],
            mask=array.is_null() if array.null_count else None,
        )
    if _nests_struct(array.type) and (array.offset or array.values.offset):
        # Concatenating copies the values into an array without an offset.
        return pa.concat_arrays([array, array.slice(0, 0)])
    return array


def _nested_struct_indices(schema: pa.Schema) -> list[int]:
    return [i for i, field in enumerate(schema) if _nests_struct(field.type)]


def _rebase_nested_structs(
    batch: pa.RecordBatch, indices: Optional[list[int]] = None
) -> pa.RecordBatch:
    """Rebuild sliced nested structs without offsets, so that Rust can import them.

    Arrow Rust before version 60 applies the offset of a slice twice to the
    children of a struct inside another struct, and panics
    (https://github.com/apache/arrow-rs/issues/7750). ``Table.slice``,
    ``to_batches(max_chunksize=...)`` and Parquet scans produce such slices.
    """
    if indices is None:
        indices = _nested_struct_indices(batch.schema)
    if not indices:
        return batch
    if len(indices) == 1 and hasattr(batch, "set_column"):
        # Avoid wrapping every other column in Python on wide batches.
        i = indices[0]
        return batch.set_column(
            i, batch.schema.field(i), _rebase_array(batch.column(i))
        )
    columns = batch.columns
    for i in indices:
        columns[i] = _rebase_array(columns[i])
    return pa.RecordBatch.from_arrays(columns, schema=batch.schema)


def _rebase_reader(reader: pa.RecordBatchReader) -> pa.RecordBatchReader:
    indices = _nested_struct_indices(reader.schema)
    if not indices:
        return reader
    return pa.RecordBatchReader.from_batches(
        reader.schema, (_rebase_nested_structs(batch, indices) for batch in reader)
    )


@dataclass(frozen=True)
class _WriteSource:
    """Internal adapter for Python write inputs.

    ``open_reader`` is a zero-argument callable that returns a RecordBatchReader.
    Construction does not call it. A write opens a reader when execution needs
    the input. Each reader must have ``schema``, including its metadata.

    ``mode="replayable"`` promises a fresh reader with the same values and row
    order on every call, including retries. Keep the source unchanged, or pin
    its version, until the operation finishes. The factory can run on a worker
    thread. Factory calls can overlap, so the factory must support concurrent
    calls. Lance owns each returned reader and releases it after execution.
    Cancellation cannot interrupt a factory before it returns. Do not return a
    shared or previously consumed reader.

    ``mode="materialized"`` permits Lance to collect an already resident input
    into an in-memory table. ``mode="streaming"`` supplies one reader and uses
    the existing replay buffer when a merge enables retries. Other write APIs
    consume one reader, regardless of the mode.

    """

    schema: pa.Schema
    open_reader: Callable[[], pa.RecordBatchReader]
    mode: Literal["materialized", "replayable", "streaming"] = "replayable"

    def __post_init__(self):
        if not isinstance(self.schema, pa.Schema):
            raise TypeError(f"schema must be a pyarrow.Schema, got {type(self.schema)}")
        if not callable(self.open_reader):
            raise TypeError("open_reader must be callable")
        if self.mode not in ("materialized", "replayable", "streaming"):
            raise ValueError(f"Unknown write source mode: {self.mode!r}")
        factory = self.open_reader
        schema = self.schema

        def checked_open_reader() -> pa.RecordBatchReader:
            reader = factory()
            if not isinstance(reader, pa.RecordBatchReader):
                raise TypeError(
                    "open_reader must return a pyarrow.RecordBatchReader, "
                    f"got {type(reader)}"
                )
            if not reader.schema.equals(schema, check_metadata=True):
                actual = reader.schema
                reader.close()
                raise ValueError(
                    "Write source reader schema does not match the declared schema."
                    f"\nExpected:\n{schema}\nGot:\n{actual}"
                )
            return _rebase_reader(reader)

        object.__setattr__(self, "open_reader", checked_open_reader)

    @classmethod
    def from_reader(
        cls, reader: pa.RecordBatchReader, *, materialized: bool = False
    ) -> _WriteSource:
        """Adapt one reader, optionally declaring its input already resident."""
        if not isinstance(reader, pa.RecordBatchReader):
            raise TypeError(f"Expected RecordBatchReader, got {type(reader)}")
        return cls(
            reader.schema,
            lambda: reader,
            "materialized" if materialized else "streaming",
        )


@singledispatch
def _coerce_source(data_obj, schema: Optional[pa.Schema] = None) -> _WriteSource:
    """Adapt a write input with the internal type-specific registry.

    Native ordered Lance scans can be rescanned when their settings preserve
    values and row order. Arrow support covers unfiltered built-in
    ``InMemoryDataset``, ``FileSystemDataset``, and unions of these datasets.
    Arrow dataset files must remain unchanged until execution finishes. Filters,
    computed projections, searches, custom Arrow datasets, and opaque scanners
    retain the streaming path when Lance cannot establish stable results.

    """
    if _check_for_pandas(data_obj) and isinstance(data_obj, pd.DataFrame):
        _coerce_source.register(pd.DataFrame, _pandas_source)
        return _pandas_source(data_obj, schema)
    if _check_for_polars(data_obj) and isinstance(data_obj, pl.DataFrame):
        _coerce_source.register(pl.DataFrame, _polars_source)
        return _polars_source(data_obj, schema)
    if _check_for_hugging_face(data_obj):
        _coerce_source.register(type(data_obj), _hugging_face_source)
        return _hugging_face_source(data_obj, schema)
    if hasattr(data_obj, "__arrow_c_stream__"):
        if not hasattr(pa.RecordBatchReader, "from_stream"):
            raise TypeError(
                "Arrow PyCapsule stream input requires pyarrow>=15.0, "
                f"got {pa.__version__}"
            )
        # The schema is a request that the producer may ignore.
        reader = pa.RecordBatchReader.from_stream(data_obj, schema=schema)
        return _cast_source(_WriteSource.from_reader(reader), schema)
    return _iterable_source(data_obj, schema)


@_coerce_source.register(_WriteSource)
def _write_source(data_obj: _WriteSource, schema=None) -> _WriteSource:
    return data_obj


def _cast_source(source: _WriteSource, schema: Optional[pa.Schema]) -> _WriteSource:
    """Cast an Arrow source to ``schema``, as iterables of batches already are."""
    if schema is None or source.schema.equals(schema, check_metadata=True):
        return source
    open_source_reader = source.open_reader

    def open_reader() -> pa.RecordBatchReader:
        reader = open_source_reader()
        return pa.RecordBatchReader.from_batches(
            schema, _casting_recordbatch_iter(reader, schema)
        )

    return _WriteSource(schema, open_reader, source.mode)


@_coerce_source.register(pa.Table)
def _table_source(data_obj: pa.Table, schema=None) -> _WriteSource:
    source = _WriteSource(data_obj.schema, data_obj.to_reader, "materialized")
    return _cast_source(source, schema)


@_coerce_source.register(pa.RecordBatch)
def _batch_source(data_obj: pa.RecordBatch, schema=None) -> _WriteSource:
    return _coerce_source(pa.Table.from_batches([data_obj]), schema)


@_coerce_source.register(pa.RecordBatchReader)
def _reader_source(data_obj: pa.RecordBatchReader, schema=None) -> _WriteSource:
    return _cast_source(_WriteSource.from_reader(data_obj), schema)


def _arrow_dataset_replayable(data_obj: pa.dataset.Dataset) -> bool:
    if type(data_obj) not in (
        pa.dataset.InMemoryDataset,
        pa.dataset.FileSystemDataset,
        pa.dataset.UnionDataset,
    ):
        return False
    try:
        # This public API rejects hidden Dataset filters before yielding fragments.
        # Do not consume the iterator or inspect source data to test repeatability.
        data_obj.get_fragments()
    except ValueError:
        return False
    if isinstance(data_obj, pa.dataset.UnionDataset):
        return all(_arrow_dataset_replayable(child) for child in data_obj.children)
    return True


@_coerce_source.register(pa.dataset.Dataset)
def _arrow_dataset_source(data_obj: pa.dataset.Dataset, schema=None) -> _WriteSource:
    scanner = pa.dataset.Scanner.from_dataset(data_obj)
    source = _WriteSource(
        scanner.projected_schema,
        scanner.to_reader,
        "replayable" if _arrow_dataset_replayable(data_obj) else "streaming",
    )
    return _cast_source(source, schema)


@_coerce_source.register(pa.dataset.Scanner)
def _arrow_scanner_source(data_obj: pa.dataset.Scanner, schema=None) -> _WriteSource:
    # Scanner.from_batches is one-shot. Arrow exposes no public capability query.
    return _cast_source(_WriteSource.from_reader(data_obj.to_reader()), schema)


def _arrow_sequence_items(value):
    """Read sequence elements as Arrow's Python converter does."""
    if isinstance(value, list):
        return list.__iter__(value)
    if isinstance(value, tuple):
        return tuple.__iter__(value)
    if isinstance(value, (range, set)) or type(value) is type({}.values()):
        return iter(value)
    if _check_for_numpy(value) and isinstance(value, np.ndarray):
        if value.ndim == 1:
            return (np.ndarray.__getitem__(value, i) for i in range(len(value)))
        return None
    # Python-defined mappings such as UserDict and ChainMap expose indexed
    # sequence access to Arrow. Actual dicts and mapping proxies do not.
    if not isinstance(value, (dict, MappingProxyType)) and hasattr(
        value, "__getitem__"
    ):
        try:
            size = len(value)
        except TypeError:
            return None
        return (value[i] for i in range(size))
    return None


def _integer_input_validator(
    dtype: pa.DataType, path: str
) -> Optional[Callable[[Iterable[Any]], None]]:
    """Build a validator for Python values destined for integer fields.

    Arrow's Python-sequence builders can truncate fractions even with an
    explicit type. Check only integer leaves, without inferring a second
    schema (which can itself lose precision or reject valid inputs).
    """
    if isinstance(dtype, pa.BaseExtensionType):
        return _integer_input_validator(dtype.storage_type, path)
    if pa.types.is_dictionary(dtype):
        return _integer_input_validator(dtype.value_type, path)
    if pa.types.is_integer(dtype):

        def check(values):
            for value in values:
                if value is None or type(value) is int:
                    continue
                if not isinstance(value, Number):
                    if not _check_for_numpy(value):
                        continue
                    if isinstance(value, np.ndarray):
                        # Object scalars can wrap another NumPy scalar array.
                        # Stop at unsupported/cyclic arrays and let Arrow reject them.
                        seen = set()
                        while isinstance(value, np.ndarray) and value.ndim == 0:
                            if id(value) in seen:
                                break
                            seen.add(id(value))
                            value = value[()]
                        if isinstance(value, np.ndarray):
                            continue
                    if not isinstance(value, Number) and not (
                        isinstance(value, np.generic)
                        and value.dtype.kind not in "mMOSU"
                    ):
                        continue
                try:
                    integer = int(value)
                except (TypeError, ValueError, OverflowError):
                    # Arrow handles unsupported types and non-finite values.
                    continue
                if value != integer:
                    raise ValueError(
                        f"Cannot write fractional value {value!r} at {path} as {dtype}"
                    )

        return check
    is_map = pa.types.is_map(dtype)
    is_fixed_list = pa.types.is_fixed_size_list(dtype)
    if (
        is_map
        or is_fixed_list
        or pa.types.is_list(dtype)
        or pa.types.is_large_list(dtype)
        or (_PA_IS_LIST_VIEW is not None and _PA_IS_LIST_VIEW(dtype))
        or (_PA_IS_LARGE_LIST_VIEW is not None and _PA_IS_LARGE_LIST_VIEW(dtype))
    ):
        # Arrow converts map entries as a list of key/value structs.
        child_type = (
            pa.struct([dtype.key_field, dtype.item_field])
            if is_map
            else dtype.value_type
        )
        child = _integer_input_validator(child_type, f"{path}[]")
        if child is None:
            return None

        def check_lists(values):
            for value in values:
                if value is None:
                    continue
                if is_map and isinstance(value, dict):
                    child(dict.items(value))
                    continue
                if _check_for_numpy(value) and isinstance(value, np.ndarray):
                    if pa.types.is_integer(child_type) and value.dtype.kind in "iu":
                        # No fractional values exist in an integer NumPy array.
                        continue
                    if is_fixed_list and value.ndim != 1:
                        # Arrow flattens fixed-size NumPy arrays in C order.
                        value = np.ravel(value, order="C")
                items = _arrow_sequence_items(value)
                if items is not None:
                    child(items)

        return check_lists
    if pa.types.is_struct(dtype):
        fields = list(dtype)
        checks = [
            _integer_input_validator(field.type, f"{path}.{field.name}")
            for field in fields
        ]
        if not any(checks):
            return None
        names = [field.name for field in fields]
        byte_names = [name.encode("utf-8") for name in names]
        key_names = None

        def infer_key_names(keys):
            nonlocal key_names
            # Arrow remembers the first matching key's representation for the
            # whole struct converter, even when it is a non-integer field.
            for key in keys:
                if key in names:
                    key_names = names
                    break
                if key in byte_names:
                    key_names = byte_names
                    break

        def check_structs(values):
            for value in values:
                if isinstance(value, dict):
                    if key_names is None:
                        infer_key_names(dict.keys(value))
                    if key_names is not None:
                        for name, child in zip(key_names, checks):
                            if child is not None:
                                child((dict.get(value, name),))
                elif isinstance(value, tuple):
                    for index, child in enumerate(checks):
                        if child is not None and index < tuple.__len__(value):
                            child((tuple.__getitem__(value, index),))
                else:
                    items = _arrow_sequence_items(value)
                    if items is None:
                        continue
                    pairs = list(items)
                    if key_names is None:
                        infer_key_names(
                            tuple.__getitem__(pair, 0)
                            for pair in pairs
                            if isinstance(pair, tuple) and tuple.__len__(pair) == 2
                        )
                    if key_names is not None:
                        # Named tuples of pairs must be in schema order. Arrow
                        # ignores entries beyond the number of declared fields.
                        for pair, name, child in zip(pairs, key_names, checks):
                            if (
                                child is not None
                                and isinstance(pair, tuple)
                                and tuple.__len__(pair) == 2
                                and tuple.__getitem__(pair, 0) == name
                            ):
                                child((tuple.__getitem__(pair, 1),))

        return check_structs
    return None


def _table_from_dict_columns(data_obj, schema: pa.Schema) -> pa.Table:
    checks = [_integer_input_validator(field.type, field.name) for field in schema]
    if not any(checks):
        return pa.Table.from_pydict(data_obj, schema=schema)
    columns = []
    for field, check in zip(schema, checks):
        # Arrow prefers the string key, then the UTF-8 bytes key. Resolve it
        # only once and pass the selected column directly to Arrow.
        try:
            values = data_obj[field.name]
        except KeyError:
            try:
                values = data_obj[field.name.encode("utf-8")]
            except KeyError:
                missing = [name for name in schema.names if name not in data_obj]
                raise KeyError(
                    "The passed mapping doesn't contain the following field(s) "
                    f"of the schema: {', '.join(missing)}"
                ) from None
        if check is not None and not isinstance(
            values, (pa.Array, pa.ChunkedArray, range)
        ):
            if (
                _check_for_numpy(values)
                and isinstance(values, np.ndarray)
                and values.ndim == 1
                and values.dtype.kind in "biuf"
                and pa.types.is_integer(field.type)
            ):
                pass  # Typed NumPy columns use Arrow's checked cast.
            elif hasattr(values, "__arrow_array__"):
                pass  # Arrow uses the typed array protocol, not sequence conversion.
            elif _check_for_pandas(values):
                # Arrow reads pandas' backing object array, not overridden
                # iteration on a Series or Index subclass.
                backing = getattr(values, "values", values)
                if _check_for_numpy(backing) and isinstance(backing, np.ndarray):
                    if backing.dtype.kind == "O":
                        check(_arrow_sequence_items(backing))
                else:
                    check(values)
            else:
                items = _arrow_sequence_items(values)
                if items is not None:
                    check(items)
                elif isinstance(values, (dict, MappingProxyType)) or not hasattr(
                    values, "__getitem__"
                ):
                    # Arrow materializes non-sequence iterables. Do not replace
                    # unsupported indexed inputs (e.g. 2-D NumPy columns) with
                    # lists, which would change Arrow's conversion semantics.
                    try:
                        values = list(iter(values))
                    except TypeError:
                        pass
                    else:
                        check(values)
        columns.append(values)
    return pa.Table.from_arrays(columns, schema=schema)


def _record_batch_from_dict_rows(rows, schema: pa.Schema) -> pa.RecordBatch:
    checks = [_integer_input_validator(field.type, field.name) for field in schema]
    if not any(checks):
        return pa.RecordBatch.from_pylist(rows, schema=schema)

    # Like Arrow's from_pylist, collect each declared column by name. Reuse
    # those values for validation and conversion instead of traversing the
    # rows twice, and preserve missing values and custom mapping semantics.
    plain_dicts = all(type(row) is dict for row in rows)
    columns = []
    for field, check in zip(schema, checks):
        name = field.name
        if plain_dicts:
            values = list(map(dict.get, rows, itertools.repeat(name)))
        else:
            values = [row[name] if name in row else None for row in rows]
        if check is not None:
            check(values)
        columns.append(values)
    return pa.RecordBatch.from_arrays(columns, schema=schema)


@_coerce_source.register(dict)
def _dict_source(data_obj: dict[str, object], schema=None) -> _WriteSource:
    # DatasetDict subclasses dict, so singledispatch reaches this handler first.
    if _check_for_hugging_face(data_obj):
        _coerce_source.register(type(data_obj), _hugging_face_source)
        return _hugging_face_source(data_obj, schema)
    if isinstance(schema, pa.Schema):
        table = _table_from_dict_columns(data_obj, schema)
    else:
        table = pa.Table.from_pydict(data_obj, schema=schema)
    return _coerce_source(table)


def _fill_missing_keys(rows: list[object]) -> list[object]:
    # Arrow infers columns from the first row only, dropping keys that appear later.
    if not all(isinstance(row, dict) for row in rows):
        return rows
    keys = dict.fromkeys(itertools.chain.from_iterable(rows))
    if all(len(row) == len(keys) for row in rows):
        return rows
    # Arrow fills absent values with null once the first row names every column.
    # Keep the existing get() behavior for custom mappings.
    if type(rows) is list and all(type(row) is dict for row in rows):
        if len(rows[0]) == len(keys):
            return rows
        result = rows.copy()
        result[0] = keys | rows[0]
        return result
    return [{key: row.get(key) for key in keys} for row in rows]


@_coerce_source.register(list)
def _list_source(data_obj: list[object], schema=None) -> _WriteSource:
    if data_obj and isinstance(data_obj[0], dict):
        if schema is None:
            data_obj = _fill_missing_keys(data_obj)
        if isinstance(schema, pa.Schema):
            batch = _record_batch_from_dict_rows(data_obj, schema)
        else:
            batch = pa.RecordBatch.from_pylist(data_obj, schema=schema)
        return _coerce_source(batch)
    if data_obj and _is_pydantic_base_model(data_obj[0]):
        model_class = type(data_obj[0])
        _validate_pydantic_list(data_obj, model_class)
        from .pydantic import _pydantic_table

        table = _pydantic_table(model_class, data_obj, schema)
        return _WriteSource.from_reader(table.to_reader())
    return _iterable_source(data_obj, schema)


def _iterable_source(data_obj, schema) -> _WriteSource:
    if isinstance(data_obj, Iterable):
        if schema is not None:
            data = _casting_recordbatch_iter(data_obj, schema)
            return _WriteSource.from_reader(
                pa.RecordBatchReader.from_batches(schema, data)
            )
        else:
            raise ValueError(
                "Must provide schema to write dataset from RecordBatch iterable"
            )
    else:
        raise TypeError(
            f"Unknown data type {type(data_obj)}. "
            "Please check "
            "https://lance.org/guide/read_and_write/ "
            "to see supported types."
        )


def _pandas_source(data_obj, schema=None) -> _WriteSource:
    return _coerce_source(pa.Table.from_pandas(data_obj, schema=schema))


def _polars_source(data_obj, schema=None) -> _WriteSource:
    return _coerce_source(data_obj.to_arrow(), schema)


def _hugging_face_source(data_obj, schema=None) -> _WriteSource:
    from .dependencies import datasets as hf_datasets

    if isinstance(data_obj, hf_datasets.Dataset):
        # ``Dataset.data`` is the backing table, which still holds the rows
        # that ``select``, ``filter``, ``shuffle`` or ``train_test_split``
        # removed or reordered through an indices mapping. Iterating in Arrow
        # format applies that mapping. The mapped tables come in one-row
        # chunks, so combine them to avoid writing one-row batches. Combining
        # copies the rows, so read large rows in windows of about 16 MiB.
        def hf_batches():
            backing = data_obj.data
            row_bytes = backing.nbytes // max(backing.num_rows, 1)
            batch_size = min(1000, max(1, 16 * 1024**2 // max(row_bytes, 1)))
            for table in data_obj.with_format("arrow").iter(batch_size=batch_size):
                yield from table.combine_chunks().to_batches()

        reader = pa.RecordBatchReader.from_batches(data_obj.data.schema, hf_batches())
        return _coerce_source(reader, schema)
    if isinstance(data_obj, hf_datasets.DatasetDict):
        raise ValueError(
            "DatasetDict is not yet supported. For now please "
            "iterate through the DatasetDict and pass in single "
            "Dataset instances (e.g., from dataset_dict.data) to "
            "`write_dataset`. "
        )
    if isinstance(data_obj, hf_datasets.IterableDataset):
        rows = _iterable_rows(data_obj)

        def batch_iter(batch_schema, inferred=False):
            # Callers can supply their own reader to control the batch size.
            while batch := list(itertools.islice(rows, 1000)):
                if batch_schema is None:
                    # The first batch sets the schema, and is checked against it
                    # like the rest: Arrow infers one type for a column and
                    # converts every value to it.
                    batch_schema = pa.RecordBatch.from_pylist(
                        _fill_missing_keys(batch)
                    ).schema
                    inferred = True
                if inferred:
                    yield _conform_to_inferred_schema(batch, batch_schema)
                    continue
                yield pa.RecordBatch.from_pylist(batch, schema=batch_schema)

        if schema is None and data_obj.features is not None:
            schema = data_obj.features.arrow_schema
        if schema is None:
            # Generators without declared features, and maps that change the
            # columns, only reveal their schema in the data.
            batches = batch_iter(None)
            first = next(batches, None)
            if first is None:
                raise ValueError(
                    "Cannot infer the schema of an empty Hugging Face "
                    "IterableDataset without features; pass a schema"
                )
            schema = first.schema
            batches = itertools.chain([first], batch_iter(schema, inferred=True))
        else:
            batches = batch_iter(schema)
        return _WriteSource.from_reader(
            pa.RecordBatchReader.from_batches(schema, batches)
        )
    raise TypeError(
        f"Unknown HuggingFace dataset type: {type(data_obj)}. "
        "Please provide a single Dataset or DatasetDict."
    )


def _conform_to_inferred_schema(rows: list[dict[str, Any]], schema: pa.Schema):
    """Convert rows to the schema the first 1000 rows inferred, without losing data.

    Converting a value to a column type can change it without an error: Arrow
    drops struct fields the type lacks, ``1.5`` becomes ``1`` in an integer
    column, a timestamp loses its time of day in a date column, and ``1e40``
    becomes ``inf`` in a float32 column. Compare every converted value with the
    row's own value, and fail if a field was dropped or a value changed.
    """
    field_names = set(schema.names)
    new = list(dict.fromkeys(k for row in rows for k in row if k not in field_names))
    columns = []
    unfit = None
    for field in schema:
        values = [row.get(field.name) for row in rows]
        try:
            column = pa.array(values, type=field.type)
        except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError):
            # Arrow converts some values, such as a date for a timestamp
            # column, only by casting their own inferred type.
            try:
                column = pa.array(values).cast(field.type)
            except (
                pa.ArrowInvalid,
                pa.ArrowTypeError,
                pa.ArrowNotImplementedError,
            ) as e:
                raise _unfit_column_error(field) from e
        changed = []
        for value, converted in zip(values, column.to_pylist()):
            _find_changes(value, converted, field.name, new, changed)
        if changed and unfit is None:
            unfit = field
        columns.append(column)
    if new:
        raise ValueError(
            f"Hugging Face IterableDataset rows gained fields {new} that the "
            "schema inferred from the first 1000 rows does not have; pass a "
            "schema or declare the dataset's features"
        )
    if unfit is not None:
        raise _unfit_column_error(unfit)
    return pa.RecordBatch.from_arrays(columns, schema=schema)


def _unfit_column_error(field: pa.Field) -> ValueError:
    return ValueError(
        f"Hugging Face IterableDataset column {field.name!r} has values that do "
        f"not fit its type {field.type}, which the first 1000 rows inferred; "
        "pass a schema or declare the dataset's features"
    )


def _find_changes(value, converted, path: str, dropped: list, changed: list):
    """Record where ``converted`` lost a field or a value of ``value``.

    ``value`` is a row's own Python value and ``converted`` the same value read
    back from its column. A struct may be written as a tuple, a dict, or a
    sequence of fields; widening an int to a float or a date to a timestamp
    keeps the value.
    """
    if hasattr(value, "tolist") and type(value).__module__ == "numpy":
        value = value.tolist()
    if value is None or converted is None:
        if value is not converted:
            changed.append(path)
        return
    if isinstance(value, dict):
        if isinstance(converted, dict):
            for key, item in value.items():
                if key in converted:
                    _find_changes(
                        item, converted[key], f"{path}.{key}", dropped, changed
                    )
                elif f"{path}.{key}" not in dropped:
                    dropped.append(f"{path}.{key}")
            return
        value = list(value.items())
    if isinstance(value, (list, tuple)):
        if isinstance(converted, dict):
            if len(value) != len(converted):
                changed.append(path)
                return
            for item, (key, new_item) in zip(value, converted.items()):
                _find_changes(item, new_item, f"{path}.{key}", dropped, changed)
        elif isinstance(converted, (list, tuple)) and len(value) == len(converted):
            for item, new_item in zip(value, converted):
                _find_changes(item, new_item, f"{path}[]", dropped, changed)
        else:
            changed.append(path)
        return
    if not _same_scalar(value, converted):
        changed.append(path)


def _same_scalar(value, converted) -> bool:
    if isinstance(value, bool) or isinstance(converted, bool):
        return type(value) is type(converted) and value == converted
    if isinstance(value, _NUMBERS) and isinstance(converted, _NUMBERS):
        if isinstance(value, float) and math.isnan(value):
            return isinstance(converted, float) and math.isnan(converted)
        return value == converted
    if isinstance(value, datetime.datetime) or isinstance(converted, datetime.datetime):
        if type(value) is datetime.date:
            return (
                converted.tzinfo is None
                and converted.time() == datetime.time()
                and converted.date() == value
            )
        if isinstance(value, datetime.datetime) and isinstance(
            converted, datetime.datetime
        ):
            if value.tzinfo is converted.tzinfo:
                # Datetime equality ignores the fold when the timezone is shared.
                return value == converted and (
                    value.fold == converted.fold
                    or value.utcoffset() == converted.utcoffset()
                )
            if value.utcoffset() is not None and converted.utcoffset() is not None:
                # Equality across timezones rejects repeated hours even at the same
                # instant. Subtraction accounts for both UTC offsets.
                return value - converted == datetime.timedelta(0)
        return isinstance(value, datetime.datetime) and value == converted
    if isinstance(value, (bytes, bytearray, memoryview)):
        return isinstance(converted, bytes) and bytes(value) == converted
    return type(value) is type(converted) and value == converted


_NUMBERS = (int, float, decimal.Decimal)


def _iterable_rows(data_obj) -> Iterator[dict[str, Any]]:
    """Iterate the stored rows of a Hugging Face IterableDataset as dicts.

    An output format set by ``with_format`` changes what iteration yields:
    table formats yield one-row tables instead of dicts, and tensor formats
    yield tensors that Arrow cannot always convert back and whose default types
    can be narrower than the stored ones. The format does not change the data,
    so read the rows without it, as a formatted ``Dataset`` is written.
    """
    formatting = data_obj._formatting
    if formatting is None or formatting.format_type is None:
        yield from _undecoded_iterable(data_obj)
        return
    # The Arrow format reads Arrow-backed examples the way every other format
    # does, so a checkpoint taken while iterating the formatted dataset still
    # resumes at the same row. It also leaves media features undecoded. Python
    # examples are read as they are: a table format would convert them one by
    # one, which skips empty rows and can change nested values.
    use_arrow = data_obj._ex_iterable.iter_arrow is not None
    unformatted = data_obj.with_format("arrow" if use_arrow else None)
    unformatted.set_epoch(data_obj.epoch)
    if data_obj._starting_state_dict is not None:
        if not use_arrow and formatting.format_type in ("arrow", "pandas", "polars"):
            # The checkpoint counts converted tables, not the Python examples.
            raise ValueError(
                "Cannot write a resumed Hugging Face IterableDataset of Python "
                f"examples with the {formatting.format_type!r} format; call "
                "with_format(None) before iterating and load_state_dict"
            )
        unformatted.load_state_dict(data_obj._starting_state_dict)
    if not use_arrow:
        yield from _undecoded_iterable(unformatted)
        return
    for table in unformatted:
        yield from table.to_pylist()


def _undecoded_iterable(data_obj):
    """Return ``data_obj`` with media decoding turned off.

    Decoded features such as ``Image`` become objects (``PIL.Image``) that
    Arrow cannot convert back, so iterate their stored ``{bytes, path}``
    form instead. The copy keeps the epoch and any checkpoint loaded with
    ``load_state_dict``, so a resumed write starts where the dataset would.
    """
    from datasets.features.features import require_decoding

    features = data_obj.features
    if features is None or not require_decoding(features):
        return data_obj
    undecoded = data_obj.decode(False)
    undecoded.set_epoch(data_obj.epoch)
    state = data_obj._starting_state_dict
    if state is not None:
        if type(undecoded._ex_iterable) is not type(data_obj._ex_iterable):
            # The checkpoint was taken through a decoding step that the
            # undecoded copy does not have, so it cannot be resumed there.
            raise ValueError(
                "Cannot write a resumed Hugging Face IterableDataset whose "
                "media features are decoded in worker threads; call "
                "decode(False) before load_state_dict"
            )
        undecoded.load_state_dict(state)
    return undecoded


def _coerce_reader(
    data_obj: ReaderLike, schema: Optional[pa.Schema] = None
) -> pa.RecordBatchReader:
    return _coerce_source(data_obj, schema).open_reader()


_MERGE_PARQUET_TARGET_BATCH_BYTES = 16 * 1024 * 1024
_MERGE_PARQUET_READ_BUFFER_SIZE = 65536
_MERGE_PARQUET_MAX_FIXED_ROWS = 16_384
_MERGE_PARQUET_MAX_VARWIDTH_ROWS = 1024
_MERGE_PARQUET_MAX_DICT_VARWIDTH_ROWS = 16
_MERGE_PARQUET_SAFE_PLAIN_ENCODINGS = frozenset({"PLAIN", "RLE", "BIT_PACKED"})
_MERGE_PARQUET_SCAN_OPTION_ATTRS = (
    "arrow_extensions_enabled",
    "decryption_properties",
    "page_checksum_verification",
    "parquet_decryption_config",
    "thrift_container_size_limit",
    "thrift_string_size_limit",
)
_MERGE_PARQUET_READ_OPTION_ATTRS = (
    "binary_type",
    "dictionary_columns",
    "list_type",
)


_PA_IS_BINARY_VIEW = getattr(pa.types, "is_binary_view", None)
_PA_IS_STRING_VIEW = getattr(pa.types, "is_string_view", None)
_PA_IS_LIST_VIEW = getattr(pa.types, "is_list_view", None)
_PA_IS_LARGE_LIST_VIEW = getattr(pa.types, "is_large_list_view", None)


def _decoded_row_width_info(dt: pa.DataType) -> tuple[int, bool, bool]:
    """Return `(min_slot_bytes_per_row, has_varwidth, has_repeated_nested)`.

    - `min_slot_bytes_per_row`: physical Arrow bytes allocated per row even for a
      NULL slot (including primitive widths, `FixedSizeBinary`, recursive
      `FixedSizeList` child slot widths + child null bitmap, and variable-width
      offset/view slots).
    - `has_varwidth`: whether variable-length data buffers can exist.
    - `has_repeated_nested`: whether Parquet stores variable/repeated child
      values (`List`, `LargeList`, `ListView`, `LargeListView`, `Map`, `Union`,
      `RunEndEncoded`, or `FixedSizeList` of variable/repeated children) whose
      decoded row size can expand via `num_values` / RLE levels / repeated dict
      entries.
    """
    if isinstance(dt, pa.ExtensionType):
        return _decoded_row_width_info(dt.storage_type)
    if pa.types.is_dictionary(dt):
        val_min, val_var, val_rep = _decoded_row_width_info(dt.value_type)
        idx_bits = getattr(dt.index_type, "bit_width", None)
        idx_bytes = (
            max(1, (idx_bits + 7) // 8)
            if isinstance(idx_bits, int) and idx_bits > 0
            else 4
        )
        # `ParquetFile.iter_batches` decodes dictionary columns to flat arrays
        # while `pa.nulls` / partition repeat allocates index slots; take max.
        return (max(idx_bytes, val_min), val_var, val_rep)
    if pa.types.is_null(dt):
        return (0, False, False)
    if pa.types.is_boolean(dt):
        return (1, False, False)
    if pa.types.is_fixed_size_binary(dt):
        return (max(1, int(dt.byte_width)), False, False)
    if pa.types.is_fixed_size_list(dt):
        child_min, child_var, child_rep = _decoded_row_width_info(dt.value_type)
        list_size = max(0, int(dt.list_size))
        # Include child validity bitmap (1 bit per element) plus outer validity.
        child_null_bitmap = (list_size + 7) // 8
        return (
            child_min * list_size + child_null_bitmap + 1,
            child_var,
            child_rep or child_var,
        )
    if pa.types.is_struct(dt):
        min_total = 1
        has_var = False
        has_rep = False
        for idx in range(dt.num_fields):
            c_min, c_var, c_rep = _decoded_row_width_info(dt.field(idx).type)
            min_total += c_min
            has_var = has_var or c_var
            has_rep = has_rep or c_rep
        return (min_total, has_var, has_rep)
    if pa.types.is_primitive(dt) or pa.types.is_decimal(dt):
        bit_width = getattr(dt, "bit_width", None)
        if isinstance(bit_width, int) and bit_width > 0:
            return (max(1, (bit_width + 7) // 8), False, False)
        return (16, False, False)
    if pa.types.is_binary(dt) or pa.types.is_string(dt):
        return (4, True, False)
    if pa.types.is_large_binary(dt) or pa.types.is_large_string(dt):
        return (8, True, False)
    if (_PA_IS_BINARY_VIEW is not None and _PA_IS_BINARY_VIEW(dt)) or (
        _PA_IS_STRING_VIEW is not None and _PA_IS_STRING_VIEW(dt)
    ):
        return (16, True, False)
    if pa.types.is_list(dt) or pa.types.is_map(dt):
        return (4, True, True)
    if pa.types.is_large_list(dt):
        return (8, True, True)
    if _PA_IS_LIST_VIEW is not None and _PA_IS_LIST_VIEW(dt):
        return (8, True, True)
    if _PA_IS_LARGE_LIST_VIEW is not None and _PA_IS_LARGE_LIST_VIEW(dt):
        return (16, True, True)
    return (16, True, True)


def _parquet_leaf_count(dt: pa.DataType) -> Optional[int]:
    """Return exact Parquet leaf column count for an Arrow type, or `None`."""
    if isinstance(dt, pa.ExtensionType):
        return _parquet_leaf_count(dt.storage_type)
    if pa.types.is_dictionary(dt):
        return _parquet_leaf_count(dt.value_type)
    if (
        pa.types.is_list(dt)
        or pa.types.is_large_list(dt)
        or pa.types.is_fixed_size_list(dt)
        or (_PA_IS_LIST_VIEW is not None and _PA_IS_LIST_VIEW(dt))
        or (_PA_IS_LARGE_LIST_VIEW is not None and _PA_IS_LARGE_LIST_VIEW(dt))
    ):
        return _parquet_leaf_count(dt.value_type)
    if pa.types.is_map(dt):
        k_cnt = _parquet_leaf_count(dt.key_type)
        v_cnt = _parquet_leaf_count(dt.item_type)
        return None if (k_cnt is None or v_cnt is None) else k_cnt + v_cnt
    if pa.types.is_struct(dt):
        total = 0
        for idx in range(dt.num_fields):
            c_cnt = _parquet_leaf_count(dt.field(idx).type)
            if c_cnt is None:
                return None
            total += c_cnt
        return total
    if pa.types.is_union(dt):
        return None
    return 1


def _map_parquet_leaves_to_fields(
    rg_meta: Any,
    physical_schema: pa.Schema,
    projected: set[str],
) -> tuple[dict[str, list[Any]], bool]:
    """Map Parquet row-group leaf column metadata to top-level field names.

    Uses exact pre-order leaf counts when they match `rg_meta.num_columns`
    (avoiding dot-splitting bugs on top-level column names containing `.`, such
    as `"event.key"`), and otherwise falls back to exact-name / prefix matching.
    Returns `(col_leaves_by_name, all_expected_mapped)`.
    """
    col_leaves: dict[str, list[Any]] = {name: [] for name in projected}
    expected_counts: dict[str, Optional[int]] = {}
    ordered_counts: list[tuple[str, int]] = []
    exact_layout = True

    for field in physical_schema:
        cnt = _parquet_leaf_count(field.type)
        if field.name in projected:
            expected_counts[field.name] = cnt
        if cnt is None:
            exact_layout = False
        else:
            ordered_counts.append((field.name, cnt))

    num_rg_cols = int(rg_meta.num_columns)
    if exact_layout and sum(cnt for _, cnt in ordered_counts) == num_rg_cols:
        leaf_idx = 0
        owned_leaf_indices: set[int] = set()
        for name, cnt in ordered_counts:
            if name in col_leaves:
                for offset in range(cnt):
                    idx = leaf_idx + offset
                    owned_leaf_indices.add(idx)
                    col_leaves[name].append(rg_meta.column(idx))
            leaf_idx += cnt
        # PyArrow's name-based `ParquetFile.iter_batches(columns=...)` can also
        # decode an unprojected nested leaf whose `path_in_schema` collides with
        # a projected dotted top-level field (e.g. literal `"event.key"` alongside
        # struct `event { key }`). Signal uncounted selection so the caller falls
        # back to single-row decoding.
        for col_idx in range(num_rg_cols):
            if col_idx in owned_leaf_indices:
                continue
            path = rg_meta.column(col_idx).path_in_schema
            if path in projected or any(
                path.startswith(name + ".") for name in projected
            ):
                return (col_leaves, False)
        return (col_leaves, True)

    # Fallback when physical Parquet leaf count does not match Arrow leaf count.
    for col_idx in range(num_rg_cols):
        col_meta = rg_meta.column(col_idx)
        path = col_meta.path_in_schema
        if path in col_leaves:
            col_leaves[path].append(col_meta)
        for name in projected:
            if path != name and path.startswith(name + "."):
                col_leaves[name].append(col_meta)

    all_mapped = True
    for name in projected:
        if expected_counts.get(name, 1) != 0 and not col_leaves[name]:
            all_mapped = False
            break
    return (col_leaves, all_mapped)


def _has_child_scan_filter(ds: pa.dataset.Dataset) -> bool:
    if isinstance(ds, pa.dataset.UnionDataset):
        for child in ds.children:
            opts = getattr(child, "_scan_options", None)
            if isinstance(opts, dict) and opts.get("filter") is not None:
                return True
            if _has_child_scan_filter(child):
                return True
    return False


def _parquet_fragment_coerce_int96_unit(
    frag: Any,
    default_read_opts: Any,
    default_scan_opts: Any,
) -> Optional[str]:
    """Return `coerce_int96_timestamp_unit` if the fragment can be opened via
    `pq.ParquetFile` with exact option parity, or `None` to fall back to Scanner.
    """
    fmt = getattr(frag, "format", None)
    if fmt is None:
        return None
    read_opts = getattr(fmt, "read_options", None)
    scan_opts = getattr(fmt, "default_fragment_scan_options", None)
    if read_opts is None or scan_opts is None:
        return None

    for attr in _MERGE_PARQUET_READ_OPTION_ATTRS:
        if getattr(read_opts, attr, None) != getattr(default_read_opts, attr, None):
            return None

    for attr in _MERGE_PARQUET_SCAN_OPTION_ATTRS:
        if getattr(scan_opts, attr, None) != getattr(default_scan_opts, attr, None):
            return None

    coerce_unit = getattr(read_opts, "coerce_int96_timestamp_unit", "ns")
    if coerce_unit is None:
        return "ns"
    return str(coerce_unit)


def _repeat_partition_scalar(value: Any, dt: pa.DataType, num_rows: int) -> pa.Array:
    return pa.repeat(pa.scalar(value, type=dt), num_rows)


def _synthesized_row_bytes(
    dataset_schema: pa.Schema,
    physical_cols: list[str],
    partition_keys: dict[str, Any],
) -> int:
    """Estimate per-row memory allocated for partition and missing-column arrays."""
    physical_set = set(physical_cols)
    total = 0
    for f in dataset_schema:
        if f.name in physical_set:
            continue
        min_slot_bytes, has_var, _ = _decoded_row_width_info(f.type)
        if f.name in partition_keys:
            val = partition_keys[f.name]
            extra = 0
            if has_var and val is not None:
                if isinstance(val, str):
                    extra = len(val.encode("utf-8"))
                elif isinstance(val, (bytes, bytearray, memoryview)):
                    extra = len(val)
                else:
                    extra = 16
            total += max(1, min_slot_bytes + extra)
        else:
            # Missing schema-evolution columns are materialized via `pa.nulls`,
            # which allocates full fixed/offset/bitmap child slots recursively.
            total += max(1, min_slot_bytes)
    return total


def _is_flat_fixed_list(dt: pa.DataType) -> bool:
    """Return True only for a single-level list of flat fixed-width elements."""
    if isinstance(dt, pa.ExtensionType):
        return _is_flat_fixed_list(dt.storage_type)
    if not (pa.types.is_list(dt) or pa.types.is_large_list(dt)):
        return False
    val_type = dt.value_type
    if isinstance(val_type, pa.ExtensionType):
        val_type = val_type.storage_type
    if pa.types.is_dictionary(val_type):
        val_type = val_type.value_type
    return bool(
        pa.types.is_boolean(val_type)
        or pa.types.is_primitive(val_type)
        or pa.types.is_decimal(val_type)
        or pa.types.is_fixed_size_binary(val_type)
    )


def _max_nested_element_slot_bytes(dt: pa.DataType) -> int:
    """Return max physical per-element slot bytes of any child/leaf inside `dt`."""
    if isinstance(dt, pa.ExtensionType):
        return _max_nested_element_slot_bytes(dt.storage_type)
    if pa.types.is_dictionary(dt):
        return _max_nested_element_slot_bytes(dt.value_type)
    if (
        pa.types.is_list(dt)
        or pa.types.is_large_list(dt)
        or (_PA_IS_LIST_VIEW is not None and _PA_IS_LIST_VIEW(dt))
        or (_PA_IS_LARGE_LIST_VIEW is not None and _PA_IS_LARGE_LIST_VIEW(dt))
    ):
        child_min, _, _ = _decoded_row_width_info(dt.value_type)
        return max(16, child_min, _max_nested_element_slot_bytes(dt.value_type))
    if pa.types.is_fixed_size_list(dt):
        slot_min, _, _ = _decoded_row_width_info(dt)
        return max(16, slot_min, _max_nested_element_slot_bytes(dt.value_type))
    if pa.types.is_map(dt):
        return max(
            16,
            _decoded_row_width_info(dt.key_type)[0],
            _decoded_row_width_info(dt.item_type)[0],
            _max_nested_element_slot_bytes(dt.key_type),
            _max_nested_element_slot_bytes(dt.item_type),
        )
    if pa.types.is_struct(dt):
        best = 16
        for idx in range(dt.num_fields):
            ft = dt.field(idx).type
            best = max(
                best,
                _decoded_row_width_info(ft)[0],
                _max_nested_element_slot_bytes(ft),
            )
        return best
    return max(16, _decoded_row_width_info(dt)[0] + 1)


def _nested_leaf_row_group_upper_bound(
    col_meta: Any,
    is_plain_only: bool,
    elem_slot_bytes: int,
    allow_fixed_slot_shortcut: bool,
) -> int:
    """Conservative whole-row-group decoded byte upper bound for one nested leaf."""
    uncompressed = max(0, int(col_meta.total_uncompressed_size))
    num_values = max(0, int(col_meta.num_values))
    # Every leaf element can occupy up to `elem_slot_bytes` (at least 16 B for
    # offsets/views/validity, or wider for FixedSizeBinary/FixedSizeList items)
    # even when RLE-encoded as NULL in a tiny Parquet column chunk.
    slot_bound = num_values * max(16, elem_slot_bytes)
    if allow_fixed_slot_shortcut:
        # Flat single-level lists of fixed-width elements (e.g. list<int32>)
        # have no inner list offsets and decode to at most `elem_slot_bytes` per
        # element regardless of dictionary encoding.
        return slot_bound
    if is_plain_only:
        return uncompressed + slot_bound
    # Deeper nesting or variable-width leaves under dictionary / DELTA_BYTE_ARRAY
    # / unknown encodings can expand both inner offsets and payloads per element.
    return max(1, num_values) * max(1, uncompressed) + slot_bound


def _parquet_row_group_batch_size(
    rg_meta: Any,
    physical_cols: list[str],
    physical_schema: pa.Schema,
    dataset_schema: pa.Schema,
    synthesized_row_bytes: int = 0,
) -> int:
    """Compute a decoded-byte-bounded row batch size for one Parquet row group."""
    num_rows = max(1, int(rg_meta.num_rows))
    col_info: dict[str, tuple[int, bool, bool]] = {}

    for col_name in physical_cols:
        field_idx = physical_schema.get_field_index(col_name)
        if field_idx < 0:
            continue
        phys_min, phys_var, phys_rep = _decoded_row_width_info(
            physical_schema.field(field_idx).type
        )
        ds_idx = dataset_schema.get_field_index(col_name)
        if ds_idx >= 0:
            ds_min, ds_var, ds_rep = _decoded_row_width_info(
                dataset_schema.field(ds_idx).type
            )
            col_info[col_name] = (
                max(phys_min, ds_min),
                phys_var or ds_var,
                phys_rep or ds_rep,
            )
        else:
            col_info[col_name] = (phys_min, phys_var, phys_rep)

    col_leaves, all_mapped = _map_parquet_leaves_to_fields(
        rg_meta, physical_schema, set(col_info.keys())
    )
    if not all_mapped:
        # Unable to map one or more projected columns to Parquet leaf metadata;
        # fall back to single-row decoding so wide unmapped columns cannot spike.
        return 1

    has_varwidth_or_nested = False
    has_non_plain_varwidth = False
    per_row_bytes = synthesized_row_bytes
    total_reserved_rg_bytes = 0

    for col_name, (
        min_slot_bytes,
        has_varwidth,
        has_repeated_nested,
    ) in col_info.items():
        leaves = col_leaves.get(col_name, ())
        col_uncompressed = 0
        col_plain_only = True
        for col_meta in leaves:
            col_uncompressed += max(0, int(col_meta.total_uncompressed_size))
            encodings = set(col_meta.encodings or ())
            leaf_plain_only = (
                not bool(col_meta.has_dictionary_page)
                and bool(encodings)
                and "PLAIN" in encodings
                and encodings <= _MERGE_PARQUET_SAFE_PLAIN_ENCODINGS
            )
            if not leaf_plain_only:
                col_plain_only = False

        if has_repeated_nested:
            has_varwidth_or_nested = True
            per_row_bytes += min_slot_bytes
            field_idx = physical_schema.get_field_index(col_name)
            elem_slot_bytes = (
                _max_nested_element_slot_bytes(physical_schema.field(field_idx).type)
                if field_idx >= 0
                else 16
            )
            allow_fixed_slot_shortcut = (
                _is_flat_fixed_list(physical_schema.field(field_idx).type)
                if field_idx >= 0
                else False
            )
            ds_idx = dataset_schema.get_field_index(col_name)
            if ds_idx >= 0:
                ds_dt = dataset_schema.field(ds_idx).type
                elem_slot_bytes = max(
                    elem_slot_bytes,
                    _max_nested_element_slot_bytes(ds_dt),
                )
                allow_fixed_slot_shortcut = (
                    allow_fixed_slot_shortcut and _is_flat_fixed_list(ds_dt)
                )
            for col_meta in leaves:
                encodings = set(col_meta.encodings or ())
                leaf_plain_only = (
                    not bool(col_meta.has_dictionary_page)
                    and bool(encodings)
                    and "PLAIN" in encodings
                    and encodings <= _MERGE_PARQUET_SAFE_PLAIN_ENCODINGS
                )
                total_reserved_rg_bytes += _nested_leaf_row_group_upper_bound(
                    col_meta,
                    leaf_plain_only,
                    elem_slot_bytes,
                    allow_fixed_slot_shortcut,
                )
            continue

        if not has_varwidth:
            # Fixed-width columns (including dictionary-encoded FixedSizeBinary and
            # FixedSizeList) decode to `min_slot_bytes` per row regardless of
            # compression.
            per_row_bytes += max(1, min_slot_bytes, col_uncompressed // num_rows)
            continue

        has_varwidth_or_nested = True
        per_row_bytes += min_slot_bytes
        if not col_plain_only:
            has_non_plain_varwidth = True
            # Dictionary, DELTA_BYTE_ARRAY, or unknown encodings can expand up to
            # `col_uncompressed` bytes per decoded row, so charge full chunk per row.
            per_row_bytes += max(1, col_uncompressed)
        else:
            total_reserved_rg_bytes += col_uncompressed

    if total_reserved_rg_bytes > _MERGE_PARQUET_TARGET_BATCH_BYTES:
        # Whole-row-group upper bound for PLAIN variable-width or repeated nested
        # columns exceeds 16 MiB (clustering, repeated dict elements, or RLE-null
        # child arrays have no safe multi-row bound), so decode one row at a time.
        return 1

    if has_non_plain_varwidth:
        max_rows = _MERGE_PARQUET_MAX_DICT_VARWIDTH_ROWS
    elif has_varwidth_or_nested:
        max_rows = _MERGE_PARQUET_MAX_VARWIDTH_ROWS
    else:
        max_rows = _MERGE_PARQUET_MAX_FIXED_ROWS

    # Reserve the entire <=16 MiB variable/nested upper bound up front so even 100%
    # clustered rows plus fixed/synthesized columns cannot exceed the batch target.
    remaining_budget = _MERGE_PARQUET_TARGET_BATCH_BYTES - total_reserved_rg_bytes
    return max(
        1,
        min(
            max_rows,
            remaining_budget // max(1, per_row_bytes),
        ),
    )


def _coerce_merge_scanner_fallback(
    data_obj: pa.dataset.Dataset, schema: Optional[pa.Schema]
) -> pa.RecordBatchReader:
    scanner = pa.dataset.Scanner.from_dataset(
        data_obj,
        batch_readahead=1,
        fragment_readahead=1,
    )
    return _coerce_reader(scanner, schema)


def _coerce_merge_reader(
    data_obj: ReaderLike, schema: Optional[pa.Schema] = None
) -> pa.RecordBatchReader:
    """Coerce a merge right-hand input while decoding Parquet datasets incrementally.

    PyArrow's `Scanner.from_dataset` materializes an entire Parquet row group into a
    Table before slicing to `batch_size`. For native PyArrow `FileSystemDataset` and
    `UnionDataset` Parquet inputs (strictly excluding `LanceDataset`), read each
    fragment incrementally via `pq.ParquetFile` (`pre_buffer=False`,
    `buffer_size=65536`) while preserving original fragment objects, buffer sources,
    supported Parquet read options, row-group selections, per-fragment filesystems,
    partition value precedence, filters, empty-batch semantics, and schema casting.
    """
    if type(data_obj) not in (
        pa.dataset.FileSystemDataset,
        pa.dataset.UnionDataset,
    ):
        return _coerce_reader(data_obj, schema)

    if _has_child_scan_filter(data_obj):
        return _coerce_merge_scanner_fallback(data_obj, schema)

    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    filter_expr = None
    try:
        raw_fragments = list(data_obj.get_fragments())
    except ValueError:
        scan_options = getattr(data_obj, "_scan_options", None)
        filter_expr = (
            scan_options.get("filter") if isinstance(scan_options, dict) else None
        )
        get_frags = getattr(data_obj, "_get_fragments", None)
        if isinstance(filter_expr, pc.Expression) and callable(get_frags):
            raw_fragments = list(get_frags(filter_expr))
        else:
            return _coerce_merge_scanner_fallback(data_obj, schema)

    dataset_schema = data_obj.schema
    default_parquet_fmt = pa.dataset.ParquetFileFormat()
    default_read_opts = default_parquet_fmt.read_options
    default_scan_opts = default_parquet_fmt.default_fragment_scan_options
    had_raw_fragments = len(raw_fragments) > 0

    fragment_plans: list[
        tuple[Any, list[int], list[str], dict[str, Any], str, int]
    ] = []
    for frag in raw_fragments:
        if not isinstance(frag, pa.dataset.ParquetFileFragment):
            return _coerce_merge_scanner_fallback(data_obj, schema)
        coerce_int96_unit = _parquet_fragment_coerce_int96_unit(
            frag, default_read_opts, default_scan_opts
        )
        if coerce_int96_unit is None:
            return _coerce_merge_scanner_fallback(data_obj, schema)
        # File-like fragments (e.g. `io.BytesIO`, `pa.BufferReader`) report
        # `buffer=None` and `filesystem=None` with `path="<Buffer>"`; use Scanner
        # fallback so all PyArrow versions (>=14) read them safely.
        if frag.buffer is None and (frag.filesystem is None or not frag.path):
            return _coerce_merge_scanner_fallback(data_obj, schema)
        if filter_expr is not None:
            frag = frag.subset(filter=filter_expr, schema=dataset_schema)
        rg_ids = [rg.id for rg in frag.row_groups]
        if not rg_ids:
            continue
        physical_schema = frag.physical_schema
        physical_names = set(physical_schema.names)
        partition_keys = pa.dataset.get_partition_keys(frag.partition_expression)
        physical_cols: list[str] = []
        for field in dataset_schema:
            # Partition constants take precedence over physical columns of the same
            # name, matching `pa.dataset.Scanner` semantics.
            if field.name in partition_keys:
                continue
            elif field.name in physical_names:
                physical_cols.append(field.name)
            elif not field.nullable:
                return _coerce_merge_scanner_fallback(data_obj, schema)
        synth_bytes = _synthesized_row_bytes(
            dataset_schema, physical_cols, partition_keys
        )
        fragment_plans.append(
            (
                frag,
                rg_ids,
                physical_cols,
                partition_keys,
                coerce_int96_unit,
                synth_bytes,
            )
        )

    def _iter_parquet_batches() -> Iterable[pa.RecordBatch]:
        yielded_any = False
        try:
            for (
                frag,
                rg_ids,
                physical_cols,
                partition_keys,
                coerce_int96_unit,
                synth_bytes,
            ) in fragment_plans:
                if not physical_cols:
                    total_rows = sum(rg.num_rows for rg in frag.row_groups)
                    chunk_cap = max(
                        1,
                        min(
                            _MERGE_PARQUET_MAX_FIXED_ROWS,
                            _MERGE_PARQUET_TARGET_BATCH_BYTES // max(1, synth_bytes),
                        ),
                    )
                    remaining = total_rows
                    while remaining > 0:
                        chunk = min(remaining, chunk_cap)
                        arrays = [
                            _repeat_partition_scalar(
                                partition_keys[f.name], f.type, chunk
                            )
                            if f.name in partition_keys
                            else pa.nulls(chunk, type=f.type)
                            for f in dataset_schema
                        ]
                        batch = pa.RecordBatch.from_arrays(
                            arrays, schema=dataset_schema
                        )
                        if filter_expr is not None:
                            filtered = pa.Table.from_batches(
                                [batch], schema=dataset_schema
                            ).filter(filter_expr)
                            for fb in filtered.to_batches():
                                if fb.num_rows > 0:
                                    yielded_any = True
                                    yield fb
                        else:
                            yielded_any = True
                            yield batch
                        remaining -= chunk
                    continue

                if frag.buffer is not None:
                    pf_source: Any = pa.BufferReader(frag.buffer)
                    pf_fs: Any = None
                else:
                    pf_source = frag.path
                    pf_fs = frag.filesystem

                with pq.ParquetFile(
                    pf_source,
                    filesystem=pf_fs,
                    pre_buffer=False,
                    buffer_size=_MERGE_PARQUET_READ_BUFFER_SIZE,
                    coerce_int96_timestamp_unit=coerce_int96_unit,
                ) as pf:
                    physical_schema = frag.physical_schema
                    physical_name_set = set(physical_cols)
                    for rg_id in rg_ids:
                        rg_meta = pf.metadata.row_group(rg_id)
                        rg_batch_size = _parquet_row_group_batch_size(
                            rg_meta,
                            physical_cols,
                            physical_schema,
                            dataset_schema,
                            synthesized_row_bytes=synth_bytes,
                        )
                        for raw_batch in pf.iter_batches(
                            batch_size=rg_batch_size,
                            row_groups=[rg_id],
                            columns=physical_cols,
                            use_threads=False,
                        ):
                            num_rows = raw_batch.num_rows
                            arrays = []
                            for f in dataset_schema:
                                if f.name in partition_keys:
                                    arr = _repeat_partition_scalar(
                                        partition_keys[f.name], f.type, num_rows
                                    )
                                elif f.name in physical_name_set:
                                    arr = raw_batch.column(f.name)
                                    if arr.type != f.type:
                                        arr = arr.cast(f.type)
                                else:
                                    arr = pa.nulls(num_rows, type=f.type)
                                arrays.append(arr)
                            batch = pa.RecordBatch.from_arrays(
                                arrays, schema=dataset_schema
                            )
                            if filter_expr is not None:
                                filtered = pa.Table.from_batches(
                                    [batch], schema=dataset_schema
                                ).filter(filter_expr)
                                for fb in filtered.to_batches():
                                    if fb.num_rows > 0:
                                        yielded_any = True
                                        yield fb
                            else:
                                yielded_any = True
                                yield batch
            if had_raw_fragments and not yielded_any:
                # Match `pa.dataset.Scanner` semantics: when fragments exist but
                # contain zero matching rows (empty file or fully filtered RHS),
                # emit one typed empty batch so nullable schema extension succeeds.
                empty_arrays = [pa.array([], type=f.type) for f in dataset_schema]
                yield pa.RecordBatch.from_arrays(empty_arrays, schema=dataset_schema)
        finally:
            pa.default_memory_pool().release_unused()

    reader = pa.RecordBatchReader.from_batches(dataset_schema, _iter_parquet_batches())
    return _coerce_reader(reader, schema)
