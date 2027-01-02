# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import base64
import contextlib
import copy
import importlib
import json
import os
import pickle
import platform
import random
import re
import shutil
import subprocess
import sys
import textwrap
import threading
import time
import uuid
from array import array
from collections import ChainMap, UserDict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone, tzinfo
from decimal import Decimal
from enum import Enum
from functools import partial
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, List, Optional
from unittest import mock

import lance
import lance.fragment
import numpy as np
import pandas as pd
import pandas.testing as tm
import polars as pl
import psutil
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pa_ds
import pyarrow.parquet as pq
import pytest
from helper import ProgressForTest
from lance._dataset.optimize import AutoCleanupConfig
from lance._dataset.refs import _timestamp_from_nanos
from lance._dataset.scanner import (
    ScannerBuilder,
    _scanner_from_snapshot,
    _snapshot_scanner_builder,
)
from lance._dataset.sharded_batch_iterator import ShardedBatchIterator
from lance.bitmap import Bitmap
from lance.commit import CommitConflictError
from lance.dataset import LANCE_COMMIT_MESSAGE_KEY
from lance.debug import format_fragment
from lance.file import LanceFileWriter, stable_version
from lance.indices import IndexConfig
from lance.progress import NoopFragmentWriteProgress
from lance.query import MinHashQuery
from lance.schema import LanceSchema
from lance.util import sanitize_ts, validate_vector_index

BaseModel = pytest.importorskip("pydantic").BaseModel

# Various valid inputs for write_dataset
input_schema = pa.schema([pa.field("a", pa.float64()), pa.field("b", pa.int64())])


class _InputModel(BaseModel):
    a: float
    b: int


input_data = [
    # (schema, data)
    (None, pa.table({"a": [1.0, 2.0], "b": [20, 30]})),
    (None, pa.record_batch([[1.0, 2.0], [20, 30]], names=["a", "b"])),
    (None, pd.DataFrame({"a": [1.0, 2.0], "b": [20, 30]})),
    (None, pl.DataFrame({"a": [1.0, 2.0], "b": [20, 30]})),
    (None, pa.dataset.dataset(pa.table({"a": [1.0, 2.0], "b": [20, 30]}))),
    (
        None,
        pa.dataset.dataset(pa.table({"a": [1.0, 2.0], "b": [20, 30]})).scanner(),
    ),
    (
        input_schema,
        [pa.record_batch([pa.array([1.0, 2.0]), pa.array([20, 30])], names=["a", "b"])],
    ),
    # Can provide an iterator with a schema that is different but cast-able
    (
        input_schema,
        iter(
            pa.table(
                {
                    "a": [1.0, 2.0],
                    "b": pa.array([20, 30], pa.int32()),
                }
            ).to_batches()
        ),
    ),
    # Pydantic model instances are auto-converted
    (None, [_InputModel(a=1.0, b=20), _InputModel(a=2.0, b=30)]),
    (None, {"a": [1.0, 2.0], "b": [20, 30]}),
    (None, [{"a": 1.0, "b": 20}, {"a": 2.0, "b": 30}]),
]


@pytest.mark.parametrize("schema,data", input_data, ids=type)
def test_input_data(tmp_path: Path, schema, data):
    base_dir = tmp_path / "test"
    dataset = lance.write_dataset(data, base_dir, schema=schema)
    expected = input_data[0][1]
    # Pydantic model instances derive their schema from the model class, so
    # required (non-Optional) fields are correctly non-nullable -- stricter
    # than, but castable to, the nullable reference schema below.
    assert dataset.to_table().cast(expected.schema) == expected


def _nested_numpy_scalar(value):
    result = np.empty((), dtype=object)
    result[()] = np.array(value)
    return result


@pytest.mark.parametrize("layout", ["rows", "columns"])
@pytest.mark.parametrize(
    "dtype,good,bad",
    [
        pytest.param(pa.int64(), 4.0, 1.75, id="signed"),
        pytest.param(pa.uint64(), 4.0, -0.75, id="unsigned"),
        pytest.param(pa.int32(), 4.0, -1.75, id="negative"),
        pytest.param(pa.int64(), 4.0, np.float32(1.75), id="numpy-scalar"),
        pytest.param(pa.int64(), 4.0, Decimal("1.75"), id="decimal"),
        pytest.param(pa.int64(), 4.0, np.array(1.75), id="numpy-0d"),
        pytest.param(
            pa.int64(),
            _nested_numpy_scalar(4.0),
            _nested_numpy_scalar(1.75),
            id="numpy-nested-0d",
        ),
        pytest.param(pa.list_(pa.int64()), [4.0, None], [1.75, None], id="list"),
        pytest.param(
            pa.list_(pa.int64(), 2), [4.0, None], [1.75, None], id="fixed-list"
        ),
        pytest.param(
            pa.list_(pa.int64()), np.array([4.0]), np.array([1.75]), id="numpy-list"
        ),
        pytest.param(
            pa.struct([("amount", pa.int64())]),
            {"amount": 4.0},
            {"amount": 1.75},
            id="struct-dict",
        ),
        pytest.param(
            pa.struct([("amount", pa.int64())]),
            (4.0,),
            (1.75,),
            id="struct-tuple",
        ),
        pytest.param(
            pa.struct([("amount", pa.int64())]),
            [("amount", 4.0)],
            [("amount", 1.75)],
            id="struct-pairs",
        ),
        pytest.param(
            pa.map_(pa.string(), pa.int64()),
            {"total": 4.0},
            {"total": 1.75},
            id="map-value",
        ),
        pytest.param(
            pa.map_(pa.int64(), pa.string()),
            [(4.0, "total")],
            [(1.75, "total")],
            id="map-key",
        ),
        pytest.param(
            pa.struct([("amount", pa.int64())]),
            {b"amount": 4.0},
            {b"amount": 1.75},
            id="struct-byte-dict",
        ),
        pytest.param(
            pa.struct([("amount", pa.int64())]),
            [(b"amount", 4.0)],
            [(b"amount", 1.75)],
            id="struct-byte-pair",
        ),
        pytest.param(
            pa.list_(pa.struct([("amount", pa.int64())])),
            [{b"amount": 4.0}],
            [{b"amount": 1.75}],
            id="nested-struct-byte",
        ),
        pytest.param(
            pa.struct([("amount", pa.int64())]),
            deque([(b"amount", 4.0)]),
            deque([(b"amount", 1.75)]),
            id="struct-deque",
        ),
        pytest.param(
            pa.map_(pa.string(), pa.int64()),
            [{"key": "total", "value": 4.0}],
            [{"key": "total", "value": 1.75}],
            id="map-dict-entry",
        ),
        pytest.param(
            pa.map_(pa.int64(), pa.string()),
            [{"key": 4.0, "value": "total"}],
            [{"key": 1.75, "value": "total"}],
            id="map-dict-key",
        ),
        pytest.param(
            pa.map_(pa.string(), pa.int64()),
            [{b"key": "total", b"value": 4.0}],
            [{b"key": "total", b"value": 1.75}],
            id="map-byte-entry",
        ),
        pytest.param(
            pa.map_(pa.string(), pa.int64()),
            {("total", 4.0)},
            {("total", 1.75)},
            id="map-set",
        ),
        pytest.param(
            pa.map_(pa.string(), pa.int64()),
            deque([("total", 4.0)]),
            deque([("total", 1.75)]),
            id="map-deque",
        ),
        pytest.param(
            pa.map_(pa.string(), pa.int64()),
            np.array([{"key": "total", "value": 4.0}], dtype=object),
            np.array([{"key": "total", "value": 1.75}], dtype=object),
            id="map-object-array",
        ),
        pytest.param(
            pa.map_(pa.string(), pa.int64()),
            {"x": ("total", 4.0)}.values(),
            {"x": ("total", 1.75)}.values(),
            id="map-dict-values",
        ),
        pytest.param(
            pa.map_(pa.string(), pa.list_(pa.int64())),
            [{"key": "total", "value": [4.0]}],
            [{"key": "total", "value": [1.75]}],
            id="map-nested-list",
        ),
        pytest.param(
            pa.list_(pa.int64(), 2),
            np.array([[4.0, 7.0]]),
            np.array([[1.75, 7.0]]),
            id="fixed-list-multidimensional",
        ),
    ],
)
def test_dict_integer_schema_rejects_fractional_values(
    tmp_path, layout, dtype, good, bad
):
    schema = pa.schema([("qty", dtype)])

    def data(values):
        if layout == "rows":
            return [{"qty": value} for value in values]
        return {"qty": values}

    with pytest.raises(ValueError, match="fractional value.*qty"):
        lance.write_dataset(data([good, bad]), tmp_path / "invalid", schema=schema)
    assert not (tmp_path / "invalid").exists()

    uri = tmp_path / "valid"
    ds = lance.write_dataset(
        data([good, None]), uri, schema=schema, max_rows_per_file=1
    )
    expected = pa.table({"qty": [good, None]}, schema=schema)
    assert ds.to_table() == expected
    assert len(ds.get_fragments()) == 2
    with pytest.raises(ValueError, match="fractional value.*qty"):
        lance.write_dataset(data([bad]), uri, schema=schema, mode="append")
    reopened = lance.dataset(uri)
    assert reopened.version == ds.version
    assert reopened.to_table() == expected


@pytest.mark.parametrize("layout", ["rows", "columns"])
def test_dict_integer_schema_rejects_fractional_merge(tmp_path, layout):
    ds = lance.write_dataset({"id": [1, 2]}, tmp_path, max_rows_per_file=1)
    schema = pa.schema([("id", pa.int64()), ("qty", pa.int64())])
    data = [{"id": 1, "qty": 1.75}] if layout == "rows" else {"id": [1], "qty": [1.75]}
    with pytest.raises(ValueError, match="fractional value.*qty"):
        ds.merge(data, "id", schema=schema)
    reopened = lance.dataset(tmp_path)
    assert reopened.version == ds.version
    assert reopened.to_table().to_pydict() == {"id": [1, 2]}


@pytest.mark.parametrize("layout", ["rows", "columns"])
def test_dict_integer_schema_rejects_fractional_bfloat16(tmp_path, layout):
    ml_dtypes = pytest.importorskip("ml_dtypes")
    value = ml_dtypes.bfloat16(1.75)
    data = [{"qty": value}] if layout == "rows" else {"qty": [value]}
    with pytest.raises(ValueError, match="fractional value.*qty"):
        lance.write_dataset(data, tmp_path, schema=pa.schema([("qty", pa.int64())]))


@pytest.mark.parametrize(
    "column",
    [
        pytest.param(lambda: iter([1.75]), id="generator"),
        pytest.param(lambda: np.array([1.75], dtype=object), id="numpy-object"),
        pytest.param(lambda: pd.Series([1.75], dtype=object), id="pandas-object"),
    ],
)
def test_dict_integer_schema_rejects_fractional_column_iterables(tmp_path, column):
    with pytest.raises(ValueError, match="fractional value.*qty"):
        lance.write_dataset(
            {"qty": column()}, tmp_path, schema=pa.schema([("qty", pa.int64())])
        )


@pytest.mark.parametrize("layout", ["rows", "columns"])
def test_dict_explicit_schema_preserves_valid_integer_values(tmp_path, layout):
    schema = pa.schema(
        [("qty", pa.uint64()), ("score", pa.float32())],
        metadata={b"custom": b"metadata"},
    )
    rows = [
        {"qty": 2**64 - 1, "score": 1.75, "extra": "ignored"},
        {"qty": 4.0, "score": 2.25},
        {"score": 3.5},
    ]
    data = (
        rows
        if layout == "rows"
        else {
            "extra": ["ignored"] * 3,
            "score": [1.75, 2.25, 3.5],
            "qty": iter([2**64 - 1, 4.0, None]),
        }
    )
    ds = lance.write_dataset(data, tmp_path, schema=schema)
    assert ds.to_table().schema.equals(schema, check_metadata=True)
    assert ds.to_table().to_pydict() == {
        "qty": [2**64 - 1, 4, None],
        "score": [1.75, 2.25, 3.5],
    }


@pytest.mark.parametrize(
    "data",
    [np.array([4.0, 7.0]), pa.array([4.0, 7.0]), pd.Series([4.0, 7.0])],
)
def test_dict_integer_schema_accepts_integral_array_values(tmp_path, data):
    ds = lance.write_dataset(
        {"qty": data}, tmp_path, schema=pa.schema([("qty", pa.int64())])
    )
    assert ds.to_table().to_pydict() == {"qty": [4, 7]}


def test_dict_integer_schema_uses_row_mapping_values(tmp_path):
    class Row(dict):
        def get(self, key, default=None):
            return 4

    schema = pa.schema([("qty", pa.int64())])
    for row in (Row(qty=1.75), UserDict(qty=1.75)):
        with pytest.raises(ValueError, match="fractional value.*qty"):
            lance.write_dataset([{"qty": 4}, row], tmp_path, schema=schema)


@pytest.mark.parametrize("key", [b"qty", "qty"])
def test_dict_schema_column_key_precedence(tmp_path, key):
    schema = pa.schema([("qty", pa.int64())])
    with pytest.raises(ValueError, match="fractional value.*qty"):
        lance.write_dataset({key: iter([1.75])}, tmp_path / "invalid", schema=schema)
    ds = lance.write_dataset(
        {b"qty": [1.75], "qty": [4.0]}, tmp_path / "valid", schema=schema
    )
    assert ds.to_table().to_pydict() == {"qty": [4]}
    ds = lance.write_dataset({b"qty": iter([4.0])}, tmp_path / "byte", schema=schema)
    assert ds.to_table().to_pydict() == {"qty": [4]}


@pytest.mark.parametrize("layout", ["rows", "columns"])
def test_dict_integer_schema_struct_key_kind(tmp_path, layout):
    dtype = pa.struct([("score", pa.float32()), ("amount", pa.int64())])
    schema = pa.schema([("qty", dtype)])

    def input(values):
        return [{"qty": v} for v in values] if layout == "rows" else {"qty": values}

    values = [
        {b"score": 1.75, b"amount": 4.0, "amount": 1.75},
        {"amount": 1.75, b"amount": 7.0},
    ]
    ds = lance.write_dataset(input(values), tmp_path / "valid", schema=schema)
    assert ds.to_table() == pa.table({"qty": values}, schema=schema)
    with pytest.raises(ValueError, match="fractional value.*qty"):
        lance.write_dataset(
            input([{b"score": 1.75}, {"amount": 4.0, b"amount": 1.75}]),
            tmp_path / "invalid",
            schema=schema,
        )


def test_dict_integer_schema_uses_arrow_sequence_items(tmp_path):
    class Values(list):
        def __iter__(self):
            return iter([4.0])

    class Struct(dict):
        def __getitem__(self, key):
            return 4.0

    with pytest.raises(ValueError, match="fractional value.*qty"):
        lance.write_dataset(
            {"qty": Values([1.75])},
            tmp_path / "column",
            schema=pa.schema([("qty", pa.int64())]),
        )
    with pytest.raises(ValueError, match="fractional value.*qty"):
        lance.write_dataset(
            {"qty": [Values([1.75])]},
            tmp_path / "list",
            schema=pa.schema([("qty", pa.list_(pa.int64()))]),
        )
    with pytest.raises(ValueError, match="fractional value.*qty"):
        lance.write_dataset(
            {"qty": [Struct(amount=1.75)]},
            tmp_path / "struct",
            schema=pa.schema([("qty", pa.struct([("amount", pa.int64())]))]),
        )


@pytest.mark.parametrize("method", ["execute", "execute_uncommitted"])
def test_dict_integer_schema_merge_insert_byte_fields(tmp_path, method):
    original = pa.table({"id": [1], "qty": [4]})
    ds = lance.write_dataset(original, tmp_path)
    merge = ds.merge_insert("id").when_matched_update_all()
    with pytest.raises(ValueError, match="fractional value.*qty"):
        getattr(merge, method)({b"id": [1], b"qty": [1.75]}, schema=original.schema)
    reopened = lance.dataset(tmp_path)
    assert reopened.version == ds.version
    assert reopened.to_table() == original


@pytest.mark.parametrize("mapping_type", [UserDict, ChainMap])
def test_dict_integer_schema_indexed_mapping_column(tmp_path, mapping_type):
    schema = pa.schema([("qty", pa.int64())])
    data = {"qty": mapping_type({0: 4.0, 1: 7.0})}
    ds = lance.write_dataset(data, tmp_path / "valid", schema=schema)
    assert ds.to_table() == pa.table(data, schema=schema)
    with pytest.raises(ValueError, match="fractional value.*qty"):
        lance.write_dataset(
            {"qty": mapping_type({0: 1.75})}, tmp_path / "invalid", schema=schema
        )


@pytest.mark.parametrize("layout", ["rows", "columns"])
@pytest.mark.parametrize("mapping_type", [UserDict, ChainMap])
@pytest.mark.parametrize(
    "dtype,good,bad",
    [
        (pa.list_(pa.int64()), 4.0, 1.75),
        (pa.struct([("amount", pa.int64())]), ("amount", 4.0), ("amount", 1.75)),
        (pa.map_(pa.string(), pa.int64()), ("total", 4.0), ("total", 1.75)),
        (pa.map_(pa.int64(), pa.string()), (4.0, "total"), (1.75, "total")),
    ],
)
def test_dict_integer_schema_indexed_mapping_nested(
    tmp_path, layout, mapping_type, dtype, good, bad
):
    schema = pa.schema([("qty", dtype)])

    def data(value):
        value = mapping_type({0: value})
        return [{"qty": value}] if layout == "rows" else {"qty": [value]}

    ds = lance.write_dataset(data(good), tmp_path / "valid", schema=schema)
    assert ds.to_table() == pa.table({"qty": [mapping_type({0: good})]}, schema=schema)
    with pytest.raises(ValueError, match="fractional value.*qty"):
        lance.write_dataset(data(bad), tmp_path / "invalid", schema=schema)


@pytest.mark.parametrize("mapping_type", [dict, MappingProxyType])
def test_dict_integer_schema_mapping_column_keeps_arrow_key_iteration(
    tmp_path, mapping_type
):
    schema = pa.schema([("qty", pa.int64())])
    data = {"qty": mapping_type({4: 0, 7: 1})}
    ds = lance.write_dataset(data, tmp_path, schema=schema)
    assert ds.to_table() == pa.table(data, schema=schema)


@pytest.mark.parametrize("dtype", [pa.list_(pa.int64()), pa.list_(pa.int64(), 2)])
def test_dict_integer_schema_rejects_multidimensional_column(tmp_path, dtype):
    data = {"qty": np.array([[4, 7]])}
    schema = pa.schema([("qty", dtype)])
    with pytest.raises(pa.ArrowInvalid):
        pa.table(data, schema=schema)
    with pytest.raises(pa.ArrowInvalid):
        lance.write_dataset(data, tmp_path, schema=schema)


def test_dict_without_schema_infers_floating_values(tmp_path):
    ds = lance.write_dataset([{"qty": 1.75}], tmp_path)
    assert ds.to_table().to_pydict() == {"qty": [1.75]}


def test_polars_input_with_schema(tmp_path: Path):
    # Polars exports large_string and float64 here; the requested schema wins,
    # as it does for pandas, so the frame can also be appended to a dataset
    # written with that schema.
    schema = pa.schema([pa.field("s", pa.string()), pa.field("f", pa.float32())])
    df = pl.DataFrame({"s": ["x", "y"], "f": [1.0, 2.0]})
    dataset = lance.write_dataset(df, tmp_path, schema=schema)
    assert dataset.schema == schema

    dataset = lance.write_dataset(df, tmp_path, schema=schema, mode="append")
    assert dataset.to_table() == pa.table(
        {"s": ["x", "y"] * 2, "f": [1.0, 2.0] * 2}, schema=schema
    )


def test_from_pydantic_model(tmp_path: Path):
    class UserRecord(BaseModel):
        name: str
        score: float

    data = [UserRecord(name="alice", score=0.9), UserRecord(name="bob", score=0.8)]
    uri = str(tmp_path / "user_record")
    ds = lance.LanceDataset.from_pydantic_model(UserRecord, data, uri=uri)

    table = ds.to_table()
    assert table.num_rows == 2
    assert table.schema.names == ["name", "score"]
    assert table.column("name").to_pylist() == ["alice", "bob"]
    assert table.column("score").to_pylist() == [0.9, 0.8]


class _Color(Enum):
    RED = "red"
    BLUE = "blue"


class _Priority(Enum):
    LOW = 1
    HIGH = 2


class _Tag(BaseModel):
    color: _Color


class _EnumRecord(BaseModel):
    color: _Color
    priority: _Priority
    tags: List[_Tag]
    colors: List[_Color]
    vector: List[float]


@pytest.mark.parametrize("entry_point", ["write_dataset", "from_pydantic_model"])
def test_pydantic_enum_fields_store_enum_values(tmp_path: Path, entry_point):
    data = [
        _EnumRecord(
            color=_Color.BLUE,
            priority=_Priority.HIGH,
            tags=[],
            colors=[],
            vector=[0.5, 1.5],
        ),
        _EnumRecord(
            color=_Color.RED,
            priority=_Priority.LOW,
            tags=[_Tag(color=_Color.BLUE)],
            colors=[_Color.RED, _Color.BLUE],
            vector=[2.5, 3.5],
        ),
    ]
    uri = str(tmp_path / "enum_record")
    if entry_point == "from_pydantic_model":
        ds = lance.LanceDataset.from_pydantic_model(_EnumRecord, data, uri=uri)
    else:
        ds = lance.write_dataset(data, uri)

    assert ds.to_table().to_pylist() == [
        {
            "color": "blue",
            "priority": 2,
            "tags": [],
            "colors": [],
            "vector": [0.5, 1.5],
        },
        {
            "color": "red",
            "priority": 1,
            "tags": [{"color": "blue"}],
            "colors": ["red", "blue"],
            "vector": [2.5, 3.5],
        },
    ]


def test_pydantic_enum_values_in_mixed_collections_and_dict_keys(tmp_path: Path):
    from typing import Any, Dict, Tuple, Union

    from lance.dependencies import _enum_values

    class _StrColor(str, Enum):
        RED = "red"

    class _MixedListRow(BaseModel):
        items: List[Union[str, _Color]]

    class _MixedTupleRow(BaseModel):
        items: Tuple[str, _Color]

    class _MixedAnyRow(BaseModel):
        items: List[Any]

    class _EnumKeyDictRow(BaseModel):
        counts: Dict[_Color, int]

    list_schema = pa.schema([("items", pa.list_(pa.string()))])

    ds_list = lance.write_dataset(
        [_MixedListRow(items=["plain", _Color.RED])],
        tmp_path / "mixed_list",
        schema=list_schema,
    )
    assert ds_list.to_table().to_pylist() == [{"items": ["plain", "red"]}]

    ds_tuple = lance.write_dataset(
        [_MixedTupleRow(items=("plain", _Color.RED))],
        tmp_path / "mixed_tuple",
        schema=list_schema,
    )
    assert ds_tuple.to_table().to_pylist() == [{"items": ["plain", "red"]}]

    ds_str_enum = lance.write_dataset(
        [_MixedAnyRow(items=[_StrColor.RED, _Color.BLUE])],
        tmp_path / "mixed_str_enum",
        schema=list_schema,
    )
    assert ds_str_enum.to_table().to_pylist() == [{"items": ["red", "blue"]}]

    ds_map = lance.write_dataset(
        [_EnumKeyDictRow(counts={_Color.RED: 1, _Color.BLUE: 2})],
        tmp_path / "enum_map",
        schema=pa.schema([("counts", pa.map_(pa.string(), pa.int64()))]),
    )
    assert ds_map.to_table().to_pylist() == [{"counts": [("red", 1), ("blue", 2)]}]

    ds_struct = lance.write_dataset(
        [_EnumKeyDictRow(counts={_Color.RED: 1})],
        tmp_path / "enum_struct",
        schema=pa.schema([("counts", pa.struct([("red", pa.int64())]))]),
    )
    assert ds_struct.to_table().to_pylist() == [{"counts": {"red": 1}}]

    # Nested containers behind plain scalars, tuple dict keys, and fast-path identity.
    assert _enum_values([1, {"color": _Color.RED}, [2, _Color.BLUE]]) == [
        1,
        {"color": "red"},
        [2, "blue"],
    ]
    assert _enum_values({(0, _Color.RED): _Color.BLUE}) == {(0, "red"): "blue"}
    assert _enum_values(("plain", _Color.RED)) == ("plain", "red")
    assert _enum_values((("count", _Priority.HIGH), ("color", _Color.RED))) == [
        ("count", 2),
        ("color", "red"),
    ]
    assert _enum_values(
        (("count", _Priority.HIGH), ("color", _Color.RED)), preserve_tuples=True
    ) == (("count", 2), ("color", "red"))

    class Weight(float, Enum):
        HALF = 0.5

    class Label(int, Enum):
        FIRST = 1

    numeric = _enum_values({"score": 2.5, "weight": Weight.HALF, "label": Label.FIRST})
    assert numeric == {"score": 2.5, "weight": 0.5, "label": 1}
    assert type(numeric["weight"]) is float
    assert type(numeric["label"]) is int
    plain_vec = [0.5, 1.5, 2.5]
    assert _enum_values(plain_vec) is plain_vec
    plain_nested_tuple = (1, [2])
    assert _enum_values(plain_nested_tuple) is plain_nested_tuple


def test_pydantic_enum_dict_key_collision_raises(tmp_path: Path):
    from typing import Any, Dict

    from lance.dependencies import _enum_values

    class _AltColor(Enum):
        RED = "red"

    class _BoolFlag(Enum):
        YES = True

    class _Row(BaseModel):
        counts: Dict[Any, int]

    schema = pa.schema([("counts", pa.map_(pa.string(), pa.int64()))])
    for name, payload in [
        ("enum_str", {_Color.RED: 1, "red": 2}),
        ("cross_enum", {_Color.RED: 1, _AltColor.RED: 2}),
    ]:
        row = _Row(counts=payload)
        assert len(row.counts) == 2
        with pytest.raises(ValueError, match="Conflicting dictionary keys"):
            lance.write_dataset([row], tmp_path / name, schema=schema)

    with pytest.raises(ValueError, match="Conflicting dictionary keys"):
        _enum_values({_BoolFlag.YES: 1, 1: 2})
    with pytest.raises(ValueError, match="Conflicting dictionary keys"):
        _enum_values({(0, _Color.RED): 1, (0, "red"): 2})


def test_pydantic_tuple_preserved_for_positional_struct_and_map_pairs(tmp_path: Path):
    from typing import Any, List, Tuple

    class _PositionalRow(BaseModel):
        pair: Tuple[Any, List[int]]

    class _MapPairsRow(BaseModel):
        pairs: List[Tuple[_Color, int]]

    non_enum_schema = pa.schema(
        [("pair", pa.struct([("n", pa.int64()), ("xs", pa.list_(pa.int64()))]))]
    )
    ds_plain = lance.write_dataset(
        [_PositionalRow(pair=(1, [2]))],
        tmp_path / "positional_plain",
        schema=non_enum_schema,
    )
    assert ds_plain.to_table().to_pylist() == [{"pair": {"n": 1, "xs": [2]}}]

    enum_schema = pa.schema(
        [("pair", pa.struct([("c", pa.string()), ("xs", pa.list_(pa.int64()))]))]
    )
    ds_enum = lance.write_dataset(
        [_PositionalRow(pair=(_Color.RED, [2]))],
        tmp_path / "positional_enum",
        schema=enum_schema,
    )
    assert ds_enum.to_table().to_pylist() == [{"pair": {"c": "red", "xs": [2]}}]

    ds_pairs = lance.write_dataset(
        [_MapPairsRow(pairs=[(_Color.RED, 1), (_Color.BLUE, 2)])],
        tmp_path / "map_pairs",
        schema=pa.schema([("pairs", pa.map_(pa.string(), pa.int64()))]),
    )
    assert ds_pairs.to_table().to_pylist() == [{"pairs": [("red", 1), ("blue", 2)]}]

    class _NamedPairsRow(BaseModel):
        pair: Tuple[Tuple[str, _Color], Tuple[str, _Priority]]

    ds_named = lance.write_dataset(
        [_NamedPairsRow(pair=(("c", _Color.RED), ("n", _Priority.HIGH)))],
        tmp_path / "named_pairs",
        schema=pa.schema(
            [("pair", pa.struct([("c", pa.string()), ("n", pa.int64())]))]
        ),
    )
    assert ds_named.to_table().to_pylist() == [{"pair": {"c": "red", "n": 2}}]


@pytest.mark.parametrize("entry_point", ["write_dataset", "from_pydantic_model"])
@pytest.mark.parametrize("dtype", [None, pa.int64(), pa.float32(), pa.float64()])
def test_pydantic_serialized_list(tmp_path, entry_point, dtype):
    from pydantic import computed_field, field_serializer

    class Payment(BaseModel):
        amounts: list[int | None] | None

        @computed_field
        @property
        def currency(self) -> str:
            return "USD"

        @field_serializer("amounts")
        def dollars(self, values):
            if values is None:
                return None
            return [v / 100 if v is not None else None for v in values]

    schema = pa.schema([("amounts", pa.list_(dtype))]) if dtype else None

    def write(rows, mode="create"):
        if entry_point == "write_dataset":
            return lance.write_dataset(
                rows, tmp_path, schema=schema, mode=mode, max_rows_per_file=1
            )
        return lance.LanceDataset.from_pydantic_model(
            Payment, rows, tmp_path, schema=schema, mode=mode, max_rows_per_file=1
        )

    rows = [Payment(amounts=None), Payment(amounts=[]), Payment(amounts=[200, None])]
    fractional = Payment(amounts=[175, 101])
    if dtype in (None, pa.int64()):
        with pytest.raises(ValueError, match=r"1\.75.*amounts"):
            write([*rows, fractional])
        assert not list(tmp_path.iterdir())
        ds = write(rows)
        assert len(ds.get_fragments()) == 3
        assert ds.schema.field("amounts").type == pa.list_(pa.int64())
        with pytest.raises(ValueError, match=r"1\.75.*amounts"):
            write([fractional], mode="append")
        reopened = lance.dataset(tmp_path)
        assert reopened.version == ds.version
        assert reopened.to_table().to_pydict() == {"amounts": [None, [], [2, None]]}
    else:
        write([fractional])
        write([fractional], mode="append")
        expected = pa.Table.from_pylist([fractional.model_dump()] * 2, schema=schema)
        assert lance.dataset(tmp_path).to_table() == expected


@pytest.mark.parametrize("entry_point", ["write_dataset", "from_pydantic_model"])
@pytest.mark.parametrize("dtype", [None, pa.int32(), pa.float64()])
def test_pydantic_mutated_nested_list(tmp_path, entry_point, dtype):
    class Payment(BaseModel):
        amounts: list[list[int]]

    class Invoice(BaseModel):
        payment: Payment

    row = Invoice(payment=Payment(amounts=[[], [1]]))
    row.payment.amounts[1][0] = 1.75
    schema = None
    if dtype is not None:
        payment = pa.struct([("amounts", pa.list_(pa.list_(dtype)))])
        schema = pa.schema([("payment", payment)])

    def write():
        if entry_point == "write_dataset":
            return lance.write_dataset([row], tmp_path, schema=schema)
        return lance.LanceDataset.from_pydantic_model(
            Invoice, [row], tmp_path, schema=schema
        )

    with pytest.warns(UserWarning, match="Pydantic serializer warnings"):
        if dtype == pa.float64():
            assert write().to_table().to_pylist() == [
                {"payment": {"amounts": [[], [1.75]]}}
            ]
        else:
            with pytest.raises(ValueError, match=r"1\.75.*payment.amounts"):
                write()


@pytest.mark.parametrize(
    "write", [lance.write_dataset, lance.LanceDataset.from_pydantic_model]
)
@pytest.mark.parametrize(
    "dtype, good, bad",
    [
        (pa.int8(), 127, 128),
        (pa.int64(), 1.0, float(2**63)),
        (pa.float32(), 1.01, 1e40),
        (pa.timestamp("ms"), datetime(2024, 1, 1), datetime(2024, 1, 1, microsecond=1)),
        (
            pa.time64("us"),
            pa.scalar(1000, pa.time64("ns")),
            pa.scalar(1, pa.time64("ns")),
        ),
        (pa.duration("us"), np.timedelta64(1000, "ns"), np.timedelta64(1, "ns")),
        (pa.timestamp("us"), pd.Timestamp(1000), pd.Timestamp(1)),
        (
            pa.timestamp("us"),
            np.array(np.datetime64(1000, "ns")),
            np.array(np.datetime64(1, "ns")),
        ),
        (
            pa.timestamp("us"),
            pa.scalar(1000, pa.timestamp("ns")),
            pa.scalar(1000, pa.timestamp("us", "America/New_York")),
        ),
        (
            pa.timestamp("us", "America/New_York"),
            pa.scalar(1000, pa.timestamp("ns", "America/New_York")),
            pa.scalar(1000, pa.timestamp("us", "UTC")),
        ),
    ],
)
def test_pydantic_checked_append(tmp_path, write, dtype, good, bad):
    from pydantic import field_serializer

    class Row(BaseModel):
        items: int

        @field_serializer("items")
        def serialize_items(self, value):
            return [{"value": bad if value else good}]

    schema = pa.schema([("items", pa.list_(pa.struct([("value", dtype)])))])
    args = () if write is lance.write_dataset else (Row,)
    ds = write(*args, [Row(items=0)], tmp_path, schema=schema)
    before = ds.to_table()
    stored = before["items"].combine_chunks().values.field("value")
    expected = good[()] if isinstance(good, np.ndarray) else good
    assert stored[0].equals(pa.scalar(expected).cast(dtype))
    with pytest.raises((ValueError, OverflowError)):
        write(*args, [Row(items=1)], tmp_path, mode="append", schema=schema)
    reopened = lance.dataset(tmp_path)
    assert reopened.version == ds.version
    assert reopened.to_table() == before


@pytest.mark.parametrize(
    "write", [lance.write_dataset, lance.LanceDataset.from_pydantic_model]
)
def test_pydantic_ambiguous_nested_alias_append(tmp_path, write):
    from pydantic import Field, field_serializer

    class Pair(BaseModel):
        left: int = Field(serialization_alias="right")
        right: int = Field(serialization_alias="left")

    class Row(BaseModel):
        pairs: list[Pair]

        @field_serializer("pairs")
        def serialize_pairs(self, pairs):
            return [pair.model_dump(by_alias=True) for pair in pairs]

    args = () if write is lance.write_dataset else (Row,)
    ds = write(*args, [Row(pairs=[])], tmp_path)
    rows = [Row(pairs=[Pair(left=1, right=2)])]
    with pytest.raises(ValueError, match="Ambiguous aliases.*Pair"):
        write(*args, rows, tmp_path, schema=ds.schema, mode="append")
    reopened = lance.dataset(tmp_path)
    assert reopened.version == ds.version
    assert reopened.to_table().to_pylist() == [{"pairs": []}]


@pytest.mark.parametrize(
    "write", [lance.write_dataset, lance.LanceDataset.from_pydantic_model]
)
def test_pydantic_passthrough_dump_aliases(tmp_path, write):
    from pydantic import ConfigDict, Field

    class Payment(BaseModel):
        model_config = ConfigDict(serialize_by_alias=True)
        amount: int | None = Field(serialization_alias="price")

    class Row(Payment):
        payments: list[Payment]

        def model_dump(self, **kwargs):
            return super().model_dump(**kwargs)

    row = Row(amount=42, payments=[Payment(amount=17)])
    args = () if write is lance.write_dataset else (Row,)
    ds = write(*args, [row], tmp_path)
    expected = {"amount": 42, "payments": [{"amount": 17}]}
    assert lance.dataset(tmp_path).to_table().to_pylist() == [expected]
    if write is lance.write_dataset:
        # An explicit schema here uses the model's default serialization keys.
        schema = pa.schema([("price", pa.int64())])
        explicit = write([row], tmp_path / "explicit", schema=schema)
        assert explicit.to_table().to_pylist() == [{"price": 42}]
    else:
        write(*args, [row], tmp_path, schema=ds.schema, mode="append")
        assert lance.dataset(tmp_path).to_table().to_pylist() == [expected] * 2


@pytest.mark.parametrize(
    "write", [lance.write_dataset, lance.LanceDataset.from_pydantic_model]
)
def test_pydantic_float64_values(tmp_path, write):
    class Row(BaseModel):
        value: float

    values = [1.0 + 2**-52, -0.0, sys.float_info.max, float("inf")]
    rows = [Row(value=v) for v in values]
    args = () if write is lance.write_dataset else (Row,)
    ds = write(*args, rows, tmp_path, max_rows_per_file=2)
    result = ds.to_table()["value"].to_numpy()
    assert result.tobytes() == np.array(values, dtype=np.float64).tobytes()


@pytest.mark.parametrize(
    "write", [lance.write_dataset, lance.LanceDataset.from_pydantic_model]
)
@pytest.mark.parametrize("dtype", [pa.float32(), pa.float64()])
def test_pydantic_wide_float_overflow(tmp_path, write, dtype):
    from pydantic import field_serializer

    class Row(BaseModel):
        value: int

        @field_serializer("value")
        def serialize_value(self, value):
            if value:
                return np.finfo(np.longdouble).max
            return np.longdouble("inf")

    args = () if write is lance.write_dataset else (Row,)
    schema = pa.schema([("value", dtype)])
    ds = write(*args, [Row(value=0)], tmp_path, schema=schema)
    assert ds.to_table()["value"].to_pylist() == [float("inf")]
    if np.finfo(np.longdouble).max > np.finfo(dtype.to_pandas_dtype()).max:
        with pytest.raises(ValueError, match="overflow.*value"):
            write(*args, [Row(value=1)], tmp_path, mode="append", schema=schema)
        assert lance.dataset(tmp_path).version == ds.version


@pytest.mark.parametrize("dump", ["override", "forced_alias", "pairs"])
@pytest.mark.parametrize(
    "write", [lance.write_dataset, lance.LanceDataset.from_pydantic_model]
)
def test_pydantic_emitted_alias(tmp_path, write, dump):
    from pydantic import Field, model_serializer

    calls = []

    class Payment(BaseModel):
        amount: int | None = Field(serialization_alias="price")

        if dump != "pairs":

            def model_dump(self, **kwargs):
                calls.append(kwargs.copy())
                if dump == "forced_alias":
                    return super().model_dump(by_alias=True, **kwargs)
                kwargs["by_alias"] = True
                return super().model_dump(**kwargs)
        else:

            @model_serializer
            def serialize(self):
                return (("price", self.amount),)

    args = () if write is lance.write_dataset else (Payment,)
    row = Payment(amount=42)
    ds = write(*args, [row], tmp_path)
    write(*args, [row], tmp_path, mode="append", schema=ds.schema)
    assert lance.dataset(tmp_path).to_table().to_pylist() == [{"amount": 42}] * 2
    if dump != "pairs":
        assert calls == [{}, {}]
    if write is lance.write_dataset:
        schema = pa.schema([("price", pa.int64())])
        explicit = write([row], tmp_path / "projected", schema=schema)
        assert explicit.to_table().to_pylist() == [{"price": 42}]


def test_pydantic_declared_schema_append_with_serializer(tmp_path):
    from pydantic import ConfigDict, Field, field_serializer

    class Reading(BaseModel):
        model_config = ConfigDict(serialize_by_alias=True)
        score: int | None = Field(serialization_alias="points")
        other: int

        @field_serializer("other")
        def serialize_other(self, value):
            return value

    class Batch(Reading):
        readings: list[Reading]

    def row(score):
        return Batch(score=score, other=1, readings=[Reading(score=score + 1, other=2)])

    ds = lance.write_dataset([row(7)], tmp_path)
    lance.write_dataset([row(9)], tmp_path, schema=ds.schema, mode="append")
    assert lance.dataset(tmp_path).to_table().to_pylist() == [
        row(score).model_dump(by_alias=False) for score in (7, 9)
    ]


@pytest.mark.parametrize("as_list", [False, True])
def test_pydantic_projected_field_serializer_aliases(tmp_path, as_list):
    from pydantic import ConfigDict, Field, field_serializer

    class Pair(BaseModel):
        amount: int | None = Field(serialization_alias="price")
        left: int = Field(serialization_alias="right")
        right: int = Field(serialization_alias="left")

    class Row(BaseModel):
        model_config = ConfigDict(serialize_by_alias=True)
        pair: list[Pair] if as_list else Pair = Field(serialization_alias="p")

        @field_serializer("pair")
        def serialize_pair(self, value):
            if as_list:
                return [pair.model_dump(by_alias=True) for pair in value]
            return value.model_dump(by_alias=True)

    def schema(*names):
        dtype = pa.struct([(name, pa.int64()) for name in names])
        return pa.schema([("p", pa.list_(dtype) if as_list else dtype)])

    pair = Pair(amount=42, left=1, right=2)
    row = Row(pair=[pair] if as_list else pair)
    ds = lance.write_dataset([row], tmp_path, schema=schema("amount"))
    expected = {"amount": 42}
    assert ds.to_table().to_pylist() == [{"p": [expected] if as_list else expected}]
    with pytest.raises(ValueError, match="Ambiguous aliases.*Pair"):
        lance.write_dataset(
            [row], tmp_path / "ambiguous", schema=schema("left", "right")
        )


@pytest.mark.parametrize(
    "write", [lance.write_dataset, lance.LanceDataset.from_pydantic_model]
)
@pytest.mark.parametrize("array_dtype", [float, object])
def test_pydantic_zero_dimensional_array(tmp_path, write, array_dtype):
    from pydantic import field_serializer

    class Row(BaseModel):
        amount: int

        @field_serializer("amount")
        def dollars(self, value):
            return np.array(value / 100, dtype=array_dtype)

    args = () if write is lance.write_dataset else (Row,)
    row = Row(amount=175)
    ds = write(*args, [Row(amount=200)], tmp_path)
    for schema in (None, ds.schema):
        with pytest.raises(ValueError, match=r"1\.75.*amount"):
            write(*args, [row], tmp_path, schema=schema, mode="append")
    reopened = lance.dataset(tmp_path)
    assert reopened.version == ds.version
    assert reopened.to_table().to_pylist() == [{"amount": 2}]
    schema = pa.schema([("amount", pa.float64())])
    explicit = write(*args, [row], tmp_path / "double", schema=schema)
    assert explicit.to_table().to_pylist() == [{"amount": 1.75}]


def test_pydantic_nested_object_arrays(tmp_path):
    from pydantic import field_serializer

    class Row(BaseModel):
        values: list[int]

        @field_serializer("values")
        def serialize_values(self, values):
            result = np.empty(len(values), dtype=object)
            for i, value in enumerate(values):
                scalar = np.empty((), dtype=object)
                scalar[()] = np.array(value / 100) if value else scalar
                result[i] = scalar
            return result

    schema = pa.schema([("values", pa.list_(pa.float64()))])
    ds = lance.write_dataset([Row(values=[175])], tmp_path, schema=schema)
    assert ds.to_table().to_pylist() == [{"values": [1.75]}]
    with pytest.raises(ValueError, match="Cyclic scalar array"):
        lance.write_dataset([Row(values=[0])], tmp_path, schema=schema, mode="append")
    assert lance.dataset(tmp_path).version == ds.version


def test_pydantic_projected_aliases(tmp_path):
    from pydantic import ConfigDict, Field, field_serializer

    class Reading(BaseModel):
        model_config = ConfigDict(serialize_by_alias=True)
        score: int = Field(serialization_alias="points")
        left: int = Field(serialization_alias="right")
        right: int = Field(serialization_alias="left")

        @field_serializer("score")
        def serialize_score(self, score):
            return score / 100

    row = Reading(score=175, left=1, right=2)
    schema = pa.schema([("points", pa.float64())])
    ds = lance.write_dataset([row], tmp_path, schema=schema)
    assert ds.to_table().to_pylist() == [{"points": 1.75}]
    with pytest.raises(ValueError, match="Ambiguous aliases"):
        lance.write_dataset(
            [row], tmp_path / "ambiguous", schema=pa.schema([("left", pa.int64())])
        )


@pytest.mark.parametrize("entry_point", ["write_dataset", "from_pydantic_model"])
def test_pydantic_inferred_schema_uses_field_names(tmp_path: Path, entry_point):
    from pydantic import ConfigDict, Field

    class Reading(BaseModel):
        model_config = ConfigDict(serialize_by_alias=True)
        score: int | None = Field(serialization_alias="points")

    rows = [Reading(score=value) for value in (7, None, 9)]
    if entry_point == "from_pydantic_model":
        ds = lance.LanceDataset.from_pydantic_model(
            Reading, rows, uri=tmp_path, max_rows_per_file=2
        )
    else:
        ds = lance.write_dataset(rows, tmp_path, max_rows_per_file=2)
        schema = pa.schema([("points", pa.int64())])
        explicit = lance.write_dataset(rows, tmp_path / "explicit", schema=schema)
        assert explicit.to_table().to_pydict() == {"points": [7, None, 9]}

    assert ds.to_table().to_pydict() == {"score": [7, None, 9]}


@pytest.mark.parametrize(
    ("dtype", "pair"),
    [
        (pa.list_(pa.float64()), (7, 0.875)),
        (pa.list_(pa.int64(), 2), (2**53 + 1, 7.0)),
        (pa.list_(pa.uint64()), (2**63, 1.0)),
    ],
)
def test_from_pydantic_model_append_mixed_tuple(tmp_path: Path, dtype, pair):
    class Prediction(BaseModel):
        result: tuple[int, float]

    schema = pa.schema([("result", dtype)])
    ds = lance.write_dataset(pa.table({"result": [[1, 2]]}, schema=schema), tmp_path)
    ds = lance.LanceDataset.from_pydantic_model(
        Prediction,
        [Prediction(result=pair)],
        uri=tmp_path,
        mode="append",
        schema=ds.schema,
    )
    assert ds.to_table()["result"].to_pylist() == [[1, 2], list(pair)]


def test_from_pydantic_model_append_reordered_fields(tmp_path: Path):
    class Reading(BaseModel):
        sensor: str
        score: float

    schema = pa.schema([("score", pa.float32()), ("sensor", pa.string())])
    ds = lance.write_dataset(
        pa.table({"score": [1.0], "sensor": ["a"]}, schema), tmp_path
    )
    ds = lance.LanceDataset.from_pydantic_model(
        Reading,
        [Reading(sensor="b", score=2.5)],
        tmp_path,
        mode="append",
        schema=ds.schema,
    )
    expected = pa.table({"score": [1.0, 2.5], "sensor": ["a", "b"]}, schema)
    assert ds.to_table().equals(expected, check_metadata=True)


def test_from_pydantic_model_explicit_nested_tuple_schema(tmp_path: Path):
    from lance.pydantic import Vector

    class Reading(BaseModel):
        pairs: list[tuple[float, int]]
        vector: Vector(1)

    class Record(BaseModel):
        reading: Reading | None

    schema = pa.schema(
        [
            (
                "reading",
                pa.struct(
                    [
                        ("vector", pa.list_(pa.float64())),
                        ("pairs", pa.list_(pa.list_(pa.float64()))),
                    ]
                ),
            )
        ]
    )
    rows = [
        Record(reading=Reading(pairs=[(0.875, 7)], vector=[1.00000001])),
        Record(reading=None),
    ]
    ds = lance.LanceDataset.from_pydantic_model(
        Record, rows, uri=tmp_path, schema=schema
    )
    assert ds.to_table()["reading"].to_pylist() == [
        {"vector": [1.00000001], "pairs": [[0.875, 7.0]]},
        None,
    ]


def test_from_pydantic_model_tuple_with_explicit_struct_names(tmp_path: Path):
    class Row(BaseModel):
        pair: tuple[tuple[str, _Priority], tuple[str, float]]

    left = pa.struct([("label", pa.string()), ("value", pa.int64())])
    right = pa.struct([("label", pa.string()), ("value", pa.float64())])
    schema = pa.schema([("pair", pa.struct([("left", left), ("right", right)]))])
    row = Row(pair=(("a", _Priority.LOW), ("b", 0.875)))
    ds = lance.LanceDataset.from_pydantic_model(Row, [row], uri=tmp_path, schema=schema)
    assert ds.to_table()["pair"][0].as_py() == {
        "left": {"label": "a", "value": 1},
        "right": {"label": "b", "value": 0.875},
    }


@pytest.mark.parametrize("wrap", [MappingProxyType, pa.scalar])
def test_from_pydantic_model_read_only_rows(tmp_path: Path, wrap):
    from pydantic import model_serializer

    class Row(BaseModel):
        count: int

        @model_serializer
        def serialize(self):
            return wrap({"count": self.count})

    ds = lance.LanceDataset.from_pydantic_model(Row, [Row(count=3)], tmp_path)
    ds = lance.LanceDataset.from_pydantic_model(
        Row, [Row(count=7)], tmp_path, schema=ds.schema, mode="append"
    )
    assert ds.to_table()["count"].to_pylist() == [3, 7]


def test_from_pydantic_model_nested_tuple_iterator(tmp_path: Path):
    from pydantic import field_serializer

    class Row(BaseModel):
        pairs: list[tuple[int, float]]

        @field_serializer("pairs")
        def as_iterator(self, pairs):
            return iter(pairs)

    schema = pa.schema([("pairs", pa.list_(pa.list_(pa.float64())))])
    rows = [Row(pairs=[(7, 0.875)]), Row(pairs=[]), Row(pairs=[(3, 2.5), (1, 0.5)])]
    ds = lance.LanceDataset.from_pydantic_model(Row, rows, tmp_path, schema=schema)
    assert ds.to_table()["pairs"].to_pylist() == [
        [[7, 0.875]],
        [],
        [[3, 2.5], [1, 0.5]],
    ]


def test_from_pydantic_model_mixed_tuple_duplicate_struct_key(tmp_path: Path):
    from pydantic import field_serializer

    class Row(BaseModel):
        pair: tuple[int, float]

        @field_serializer("pair")
        def as_struct(self, pair):
            return {"count": pair[0], b"count": pair[1]}

    schema = pa.schema([("pair", pa.struct([("count", pa.int64())]))])
    ds = lance.LanceDataset.from_pydantic_model(
        Row, [Row(pair=(7, 0.875))], tmp_path, schema=schema
    )
    assert ds.to_table()["pair"].to_pylist() == [{"count": 7}]


@pytest.mark.parametrize(
    ("tz", "expected"),
    [(None, date(2024, 1, 2)), ("America/New_York", date(2024, 1, 1))],
)
@pytest.mark.parametrize("other", [datetime, date, int])
def test_from_pydantic_model_timestamp_tuple_to_dates(
    tmp_path: Path, tz, expected, other
):
    from pydantic import Field

    class Row(BaseModel):
        pair: tuple[datetime, other | None] = Field(json_schema_extra={"tz": tz})

    stamp = datetime(2024, 1, 1, 23, 30, tzinfo=timezone(-timedelta(hours=5)))
    schema = pa.schema([("pair", pa.list_(pa.date32()))])
    original = pa.table(
        {"pair": [[stamp, None]]},
        schema=pa.schema([("pair", pa.list_(pa.timestamp("us", tz=tz)))]),
    )
    ds = lance.write_dataset(original.cast(schema), tmp_path)
    item = 0 if other is int else None
    ds = lance.LanceDataset.from_pydantic_model(
        Row, [Row(pair=(stamp, item))], tmp_path, schema=ds.schema, mode="append"
    )
    day = date(1970, 1, 1) if other is int else None
    assert ds.to_table()["pair"].to_pylist() == [[expected, None], [expected, day]]


def test_from_pydantic_model_nested_tuple_to_dates(tmp_path: Path):
    from pydantic import Field

    class LocalEvent(BaseModel):
        ts: datetime = Field(json_schema_extra={"tz": "America/New_York"})

    class UtcEvent(BaseModel):
        ts: datetime

    class Row(BaseModel):
        pairs: tuple[tuple[LocalEvent], tuple[UtcEvent, UtcEvent | None]]

    stamp = datetime(2024, 1, 1, 23, 30, tzinfo=timezone(-timedelta(hours=5)))
    dates = pa.struct([("ts", pa.date32())])
    schema = pa.schema([("pairs", pa.list_(pa.list_(dates)))])
    row = Row(pairs=((LocalEvent(ts=stamp),), (UtcEvent(ts=stamp), None)))
    ds = lance.LanceDataset.from_pydantic_model(Row, [row], tmp_path, schema=schema)
    assert ds.to_table()["pairs"][0].as_py() == [
        [{"ts": date(2024, 1, 1)}],
        [{"ts": date(2024, 1, 2)}, None],
    ]


def test_from_pydantic_model_timestamp_tuple_precision(tmp_path: Path):
    class Row(BaseModel):
        pair: tuple[datetime, datetime | None]

    schema = pa.schema([("pair", pa.list_(pa.timestamp("s")))])
    stamp = datetime(2024, 1, 1)
    ds = lance.LanceDataset.from_pydantic_model(
        Row, [Row(pair=(stamp, None))], tmp_path, schema=schema
    )
    with pytest.raises(pa.ArrowInvalid):
        lance.LanceDataset.from_pydantic_model(
            Row,
            [Row(pair=(stamp.replace(microsecond=875000), None))],
            tmp_path,
            schema=ds.schema,
            mode="append",
        )
    assert lance.dataset(tmp_path).version == ds.version


def test_write_dataset_pydantic_tuple_of_field_values(tmp_path: Path):
    class Row(BaseModel):
        pair: tuple[tuple[str, int], tuple[str, float]]

    dtype = pa.struct([("count", pa.int64()), ("confidence", pa.float64())])
    row = Row(pair=(("count", 7), ("confidence", 0.875)))
    ds = lance.write_dataset([row], tmp_path, schema=pa.schema([("pair", dtype)]))
    assert ds.to_table()["pair"][0].as_py() == {"count": 7, "confidence": 0.875}


@pytest.mark.parametrize("output", ["positional", "named", "arrow"])
def test_from_pydantic_model_nested_serializer(tmp_path: Path, output):
    from pydantic import model_serializer

    class Reading(BaseModel):
        a: int
        b: int
        pair: tuple[int, float]

        @model_serializer
        def serialize(self):
            if output == "arrow":
                return pa.scalar({"a": self.a, "b": self.b, "pair": self.pair})
            if output == "named":
                return (("a", self.a), ("b", self.b), ("pair", self.pair))
            return self.a, self.b, self.pair

    class Row(BaseModel):
        reading: Reading

    dtype = pa.struct(
        [("b", pa.int64()), ("a", pa.int64()), ("pair", pa.list_(pa.int64()))]
    )
    schema = pa.schema([("reading", dtype)])
    row = Row(reading=Reading(a=1, b=2, pair=(3, 4.0)))
    ds = lance.LanceDataset.from_pydantic_model(Row, [row], tmp_path, schema=schema)
    assert ds.to_table()["reading"][0].as_py() == {"b": 2, "a": 1, "pair": [3, 4]}


@pytest.mark.parametrize(
    ("name", "dtype"), [("score", pa.int64()), ("other", pa.float64())]
)
def test_from_pydantic_model_rejects_incompatible_schema(tmp_path: Path, name, dtype):
    class Reading(BaseModel):
        score: float

    schema = pa.schema([(name, dtype)])
    ds = lance.write_dataset(pa.table({name: [1]}, schema=schema), tmp_path)
    with pytest.raises(ValueError):
        lance.LanceDataset.from_pydantic_model(
            Reading,
            [Reading(score=0.875)],
            uri=tmp_path,
            mode="append",
            schema=ds.schema,
        )
    assert lance.dataset(tmp_path).version == ds.version


@pytest.mark.parametrize(
    ("annotation", "value", "dtype"),
    [
        (Any, 0.875, pa.int64()),
        (int | float, 0.875, pa.int64()),
        (list[Any], [0.875], pa.list_(pa.int64())),
        (dict[str, Any], {"x": 0.875}, pa.struct([("x", pa.int64())])),
    ],
)
def test_from_pydantic_model_append_unsupported_annotation(
    tmp_path: Path, annotation, value, dtype
):
    class Row(BaseModel):
        score: annotation

    ds = lance.write_dataset(
        pa.table({"score": pa.array([None], type=dtype)}), tmp_path
    )
    with pytest.raises(ValueError, match="fractional value"):
        lance.LanceDataset.from_pydantic_model(
            Row, [Row(score=value)], tmp_path, mode="append", schema=ds.schema
        )
    assert lance.dataset(tmp_path).version == ds.version


@pytest.mark.parametrize(
    ("serialized", "dtype"),
    [
        ((1.0, 7.875), pa.list_(pa.int64())),
        ((0.875, 2), pa.fixed_shape_tensor(pa.int64(), [2])),
        ((0.875, 2), pa.list_(pa.timestamp("s"))),
        (array("d", [7.875, 2.0]), pa.list_(pa.int64())),
        ([float(2**63)], pa.list_(pa.int64())),
        (np.array([float(2**63)]), pa.list_(pa.int64())),
        (([1], [float(2**63)]), pa.list_(pa.list_(pa.int64()))),
        (
            ([(b"count", 0.875)], 7),
            pa.struct(
                [("stats", pa.struct([("count", pa.int64())])), ("id", pa.int64())]
            ),
        ),
        ((False, 7), pa.list_(pa.bool_())),
    ],
)
def test_from_pydantic_model_rejects_lossy_tuple_cast(
    tmp_path: Path, serialized, dtype
):
    from pydantic import field_serializer

    class Prediction(BaseModel):
        result: tuple[float, int]

        @field_serializer("result")
        def serialize_result(self, value):
            return serialized

    schema = pa.schema([("result", dtype)])
    with pytest.raises(ValueError):
        lance.LanceDataset.from_pydantic_model(
            Prediction, [Prediction(result=(1.0, 7))], uri=tmp_path, schema=schema
        )


def test_from_pydantic_model_rejects_non_model_class(tmp_path: Path):
    uri = str(tmp_path / "not_a_model")
    with pytest.raises(TypeError, match="BaseModel subclass"):
        lance.LanceDataset.from_pydantic_model(dict, [{"a": 1}], uri=uri)


class _OtherRecord(BaseModel):
    x: int


@pytest.mark.parametrize(
    "bad_item",
    [{"name": "eve", "score": 1.0}, _OtherRecord(x=1)],
    ids=["dict", "different_model"],
)
def test_from_pydantic_model_rejects_invalid_item(tmp_path: Path, bad_item):
    """A dict or an instance of a different model slipped into `data` must be
    rejected up front with the offending index, rather than either reaching
    model_to_dict() and raising an opaque AttributeError (dict case) or being
    silently serialized against the first item's schema (different-model
    case)."""

    class UserRecord(BaseModel):
        name: str
        score: float

    data = [UserRecord(name="alice", score=0.9), bad_item]
    uri = str(tmp_path / "invalid_item")
    with pytest.raises(TypeError, match=r"data\[1\]"):
        lance.LanceDataset.from_pydantic_model(UserRecord, data, uri=uri)


@pytest.mark.parametrize(
    "bad_item",
    [{"name": "eve"}, _OtherRecord(x=1)],
    ids=["dict", "different_model"],
)
def test_write_dataset_pydantic_list_rejects_invalid_item(tmp_path: Path, bad_item):
    """Same guard as from_pydantic_model(), but via the plain write_dataset()
    entry point (the _coerce_reader() Pydantic branch in types.py)."""

    class Record(BaseModel):
        name: str

    data = [Record(name="alice"), bad_item]
    uri = str(tmp_path / "invalid_item_write_dataset")
    with pytest.raises(TypeError, match=r"data\[1\]"):
        lance.write_dataset(data, uri)


def test_from_pydantic_model_rejects_non_list_data(tmp_path: Path):
    """A generator (or other non-list iterable) must be rejected up front --
    otherwise it gets drained by item validation and the caller silently
    writes a 0-row table instead of getting an error."""

    class Record(BaseModel):
        name: str

    data = (Record(name=n) for n in ["alice", "bob"])
    uri = str(tmp_path / "generator_input")
    with pytest.raises(TypeError, match="must be provided as a list"):
        lance.LanceDataset.from_pydantic_model(Record, data, uri=uri)


class _RecordSubclass(_OtherRecord):
    y: int = 0


@pytest.mark.parametrize(
    "entry_point",
    ["from_pydantic_model", "write_dataset"],
)
def test_pydantic_list_rejects_subclass_instance(tmp_path: Path, entry_point):
    """A subclass instance must not be accepted in place of the exact model
    class: the schema is derived from the declared model class, but a
    subclass instance may carry extra/overridden fields that model_to_dict()
    would then try to serialize against that schema."""

    data = [_OtherRecord(x=1), _RecordSubclass(x=2, y=3)]
    uri = str(tmp_path / f"subclass_rejected_{entry_point}")
    with pytest.raises(TypeError, match=r"data\[1\].*exactly"):
        if entry_point == "from_pydantic_model":
            lance.LanceDataset.from_pydantic_model(_OtherRecord, data, uri=uri)
        else:
            lance.write_dataset(data, uri)


def test_write_dataset_pydantic_optional_field_typed_correctly_when_all_none(
    tmp_path: Path,
):
    """Regression test: passing a list of Pydantic instances directly to
    write_dataset() (not via from_pydantic_model()) must still derive the
    schema from the model class, not from the batch's row data -- otherwise
    an Optional field that happens to be None for every row in the batch
    gets typed as Arrow's literal null type instead of its real type."""

    class Record(BaseModel):
        name: str
        tag: Optional[str] = None

    data = [Record(name="alice"), Record(name="bob")]
    uri = str(tmp_path / "all_none_optional")
    dataset = lance.write_dataset(data, uri)

    assert dataset.schema.field("tag").type == pa.string()
    assert dataset.schema.field("tag").nullable is True

    dataset.insert([Record(name="carol", tag="vip")])
    assert dataset.to_table().column("tag").to_pylist() == [None, None, "vip"]


def test_roundtrip_types(tmp_path: Path):
    table = pa.table(
        {
            "dict": pa.array(["a", "b", "a"], pa.dictionary(pa.int8(), pa.string())),
            # PyArrow doesn't support creating large_string dictionaries easily.
            "large_dict": pa.DictionaryArray.from_arrays(
                pa.array([0, 1, 1], pa.int8()),
                pa.array(["foo", "bar"], pa.large_string()),
            ),
            "list": pa.array(
                [["a", "b"], ["c", "d"], ["e", "f"]], pa.list_(pa.string())
            ),
            "large_list": pa.array(
                [["a", "b"], ["c", "d"], ["e", "f"]], pa.large_list(pa.string())
            ),
        }
    )

    # TODO: V2 does not currently handle large_dict
    dataset = lance.write_dataset(table, tmp_path, data_storage_version="legacy")
    assert dataset.schema == table.schema
    assert dataset.to_table() == table


@pytest.mark.skipif(
    not hasattr(pa, "decimal32"), reason="pyarrow before 19 has no decimal32"
)
def test_decimal32_and_decimal64_round_trip(tmp_path: Path):
    from decimal import Decimal

    table = pa.table(
        {
            "d32": pa.array(
                [Decimal("-9999999.99"), None, Decimal("0.05")], pa.decimal32(9, 2)
            ),
            "d64": pa.array(
                [Decimal("9999999999999999.99"), Decimal("-1.00"), None],
                pa.decimal64(18, 2),
            ),
        }
    )
    dataset = lance.write_dataset(table, tmp_path, data_storage_version="2.3")
    dataset = lance.dataset(tmp_path)
    assert dataset.schema == table.schema
    assert dataset.to_table() == table
    assert dataset.to_table(filter="d32 < 0.055")["d32"].to_pylist() == [
        Decimal("-9999999.99"),
        Decimal("0.05"),
    ]


@pytest.mark.skipif(
    not hasattr(pa, "decimal32"), reason="pyarrow before 19 has no decimal32"
)
@pytest.mark.parametrize("data_storage_version", ["2.1", "2.2"])
def test_decimal32_and_decimal64_require_2_3(tmp_path: Path, data_storage_version):
    from decimal import Decimal

    table = pa.table({"d32": pa.array([Decimal("1.00")], pa.decimal32(9, 2))})
    with pytest.raises(
        OSError, match="'d32' has data type Decimal32.*require data storage version 2.3"
    ):
        lance.write_dataset(table, tmp_path, data_storage_version=data_storage_version)


@pytest.mark.parametrize("data_storage_version", ["legacy", "stable", "2.1"])
def test_write_zero_dimension_fixed_size_list(
    tmp_path: Path, data_storage_version: str
):
    # Zero-dimension fixed-size lists must be rejected with a clean error
    # instead of a divide-by-zero panic (#5102)
    schema = pa.schema(
        [
            pa.field("id", pa.int64()),
            pa.field("vec", pa.list_(pa.float32(), 0)),
        ]
    )
    table = pa.table({"id": [1], "vec": [[]]}, schema=schema)
    with pytest.raises(OSError, match="dimension must be a positive integer"):
        lance.write_dataset(
            table, tmp_path / "ds.lance", data_storage_version=data_storage_version
        )


@pytest.mark.parametrize(
    "param", ["max_rows_per_file", "max_rows_per_group", "max_bytes_per_file"]
)
def test_write_rejects_negative_sizes(tmp_path: Path, param: str):
    table = pa.table({"x": [1, 2, 3]})
    with pytest.raises(ValueError, match=f"{param} is out of range: -1"):
        lance.write_dataset(table, tmp_path / "ds.lance", **{param: -1})
    with pytest.raises(ValueError, match=f"{param} is out of range: -1"):
        lance.fragment.write_fragments(table, tmp_path / "frags.lance", **{param: -1})


def test_dataset_overwrite(tmp_path: Path):
    table1 = pa.Table.from_pylist([{"a": 1, "b": 2}, {"a": 10, "b": 20}])
    base_dir = tmp_path / "test"
    lance.write_dataset(table1, base_dir)

    table2 = pa.Table.from_pylist([{"s": "one"}, {"s": "two"}])
    lance.write_dataset(table2, base_dir, mode="overwrite")

    dataset = lance.dataset(base_dir)
    assert dataset.to_table() == table2

    ds_v1 = lance.dataset(base_dir, version=1)
    assert ds_v1.to_table() == table1


@pytest.mark.parametrize("operation", ["delete", "update", "truncate_table", "insert"])
def test_write_conflict_after_overwrite(tmp_path: Path, operation):
    data = pa.table({"id": range(8), "v": range(8)})
    ds = lance.write_dataset(data, tmp_path, max_rows_per_file=4)
    stale = lance.dataset(tmp_path)
    ds.insert(data, mode="overwrite")

    with pytest.raises(CommitConflictError) as exc_info:
        if operation == "delete":
            stale.delete("id = 1")
        elif operation == "update":
            stale.update({"v": "v + 1"}, where="id = 1")
        elif operation == "truncate_table":
            stale.truncate_table()
        else:
            stale.insert(data)
    assert exc_info.value.retryable is False


@pytest.mark.parametrize("operation", ["delete", "update"])
def test_write_contention_raises_commit_conflict(tmp_path: Path, operation):
    data = pa.table({"id": range(8), "v": range(8)})
    ds = lance.write_dataset(data, tmp_path)
    stale = lance.dataset(tmp_path)
    ds.update({"v": "v + 100"}, where="id < 4")

    def write(dataset, retries):
        if operation == "delete":
            dataset.delete("id < 4", conflict_retries=retries)
        else:
            dataset.update({"v": "v + 1"}, where="id < 4", conflict_retries=retries)

    with pytest.raises(CommitConflictError) as exc_info:
        write(stale, 0)
    assert exc_info.value.retryable is True

    write(stale, 10)
    assert stale.version == ds.version + 1


def test_write_dataset_conflict_after_overwrite(tmp_path: Path):
    data = pa.table({"id": range(8)})
    ds = lance.write_dataset(data, tmp_path, max_rows_per_file=4)
    stale = lance.dataset(tmp_path)
    ds.insert(data, mode="overwrite")

    with pytest.raises(CommitConflictError) as exc_info:
        lance.write_dataset(data, stale, mode="overwrite")
    assert exc_info.value.retryable is True

    stale.checkout_latest()
    written = lance.write_dataset(data, stale, mode="overwrite")
    assert written.version == ds.version + 1


def test_restore_conflict_with_metadata_update(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"id": range(8)}), tmp_path, max_rows_per_file=4)

    @contextlib.contextmanager
    def commit_lock(version):
        # Restore reads the latest version first. Commit between that read and
        # publication on a separate thread to avoid re-entering the Rust runtime.
        if version == 2:
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(ds.update_metadata, {"k": "a"}).result()
        yield

    stale = lance.dataset(tmp_path, commit_lock=commit_lock)
    with pytest.raises(CommitConflictError) as exc_info:
        stale.restore()
    assert exc_info.value.retryable is False


def test_truncate_table(tmp_path: Path):
    base_dir = tmp_path / "truncate"
    table = pa.table(
        {
            "i": pa.array([1, 2, 3], pa.int32()),
            "dict": pa.DictionaryArray.from_arrays(
                pa.array([0, 1, 2], pa.uint16()), pa.array(["a", "b", "c"])
            ),
        }
    )
    ds = lance.write_dataset(table, base_dir, data_storage_version="stable")
    assert ds.count_rows() == 3

    ds.truncate_table()
    assert ds.count_rows() == 0
    assert ds.schema == table.schema


def test_truncate_table_commit_message(tmp_path: Path):
    table = pa.table({"i": pa.array([1, 2, 3, 4], pa.int32())})
    ds = lance.write_dataset(table, tmp_path / "ds_with_msg", max_rows_per_file=2)
    assert len(ds.get_fragments()) == 2

    ds.truncate_table(commit_message="Clear all rows")
    assert ds.count_rows() == 0
    assert ds.schema == table.schema

    reopened = lance.dataset(tmp_path / "ds_with_msg")
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Clear all rows"
    }

    ds_no_msg = lance.write_dataset(table, tmp_path / "ds_no_msg", max_rows_per_file=2)
    ds_no_msg.truncate_table()
    reopened_no_msg = lance.dataset(tmp_path / "ds_no_msg")
    assert (
        reopened_no_msg.read_transaction(reopened_no_msg.version).transaction_properties
        == {}
    )


def test_metadata_and_config_commit_message(tmp_path: Path):
    table = pa.table({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    ds = lance.write_dataset(table, tmp_path / "dataset")

    ds.update_metadata({"author": "alice"}, commit_message="Set table metadata")
    reopened = lance.dataset(tmp_path / "dataset")
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Set table metadata"
    }

    ds.update_metadata(
        {"author": "bob"}, replace=True, commit_message="Replace table metadata"
    )
    reopened = lance.dataset(tmp_path / "dataset")
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Replace table metadata"
    }

    ds.update_config({"lance.test.key": "val"}, commit_message="Set config")
    reopened = lance.dataset(tmp_path / "dataset")
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Set config"
    }

    ds.delete_config_keys(["lance.test.key"], commit_message="Delete config")
    reopened = lance.dataset(tmp_path / "dataset")
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Delete config"
    }

    ds.update_schema_metadata({"owner": "team"}, commit_message="Set schema metadata")
    reopened = lance.dataset(tmp_path / "dataset")
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Set schema metadata"
    }

    ds.update_field_metadata(
        {"a": {"description": "col a"}}, commit_message="Set field metadata"
    )
    reopened = lance.dataset(tmp_path / "dataset")
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Set field metadata"
    }

    ds.update_field_metadata(
        {"a": {"description": "replaced col a"}},
        replace=True,
        commit_message="Replace field metadata",
    )
    reopened = lance.dataset(tmp_path / "dataset")
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Replace field metadata"
    }

    ds.update_config({"lance.test.no_msg": "val"})
    reopened = lance.dataset(tmp_path / "dataset")
    assert reopened.read_transaction(reopened.version).transaction_properties == {}


def test_dataset_append(tmp_path: Path):
    table = pa.Table.from_pydict({"colA": [1, 2, 3], "colB": [4, 5, 6]})
    base_dir = tmp_path / "test"

    # verify append works even if no dataset existed at the uri
    lance.write_dataset(table, base_dir, mode="append")
    dataset = lance.dataset(base_dir)
    assert dataset.uuid is None
    assert dataset.to_table() == table

    # verify appending batches with a different schema doesn't work
    table2 = pa.Table.from_pydict({"COLUMN-C": [1, 2, 3], "colB": [4, 5, 6]})
    with pytest.raises(OSError):
        lance.write_dataset(table2, dataset, mode="append")

    # But we can append subschemas
    table3 = pa.Table.from_pydict({"colA": [4, 5, 6]})
    dataset.insert(table3)  # Append is default
    assert dataset.to_table() == pa.table(
        {"colA": [1, 2, 3, 4, 5, 6], "colB": [4, 5, 6, None, None, None]}
    )


def test_dataset_from_record_batch_iterable(tmp_path: Path):
    base_dir = tmp_path / "test"

    test_pylist = [{"colA": "Alice", "colB": 20}, {"colA": "Blob", "colB": 30}]

    # split into two batches
    batches = [
        pa.RecordBatch.from_pylist([test_pylist[0]]),
        pa.RecordBatch.from_pylist([test_pylist[1]]),
    ]

    # define schema
    schema = pa.schema(
        [
            pa.field("colA", pa.string()),
            pa.field("colB", pa.int64()),
        ]
    )

    # write dataset with iterator
    lance.write_dataset(iter(batches), base_dir, schema)
    dataset = lance.dataset(base_dir)

    # After combined into one batch, make sure it is the same as original pylist
    assert list(dataset.to_batches())[0].to_pylist() == test_pylist

    # write dataset with list
    lance.write_dataset(batches, base_dir, schema, mode="overwrite")

    # After combined into one batch, make sure it is the same as original pylist
    assert list(dataset.to_batches())[0].to_pylist() == test_pylist


def test_to_batches_with_partial_last_batch(tmp_path: Path):
    base_dir = tmp_path / "test_batches"
    row_count_per_file = 32
    batch_size = 5

    # Generate 3 batches of 32 rows each (96 total)
    pylist = [{"colA": f"Row{i}", "colB": i} for i in range(row_count_per_file * 3)]
    batches = [
        pa.RecordBatch.from_pylist(
            pylist[i * row_count_per_file : (i + 1) * row_count_per_file]
        )
        for i in range(3)
    ]

    # Write dataset
    schema = pa.schema([pa.field("colA", pa.string()), pa.field("colB", pa.int64())])
    lance.write_dataset(batches, base_dir, schema, max_rows_per_file=row_count_per_file)
    dataset = lance.dataset(base_dir)

    # Check batch sizes
    # strict_batch_size = True, batch_size = 5(batch_size < row_count_per_file),
    all_batches = list(
        dataset.to_batches(batch_size=batch_size, strict_batch_size=True)
    )
    print(all_batches)
    assert sum(b.num_rows for b in all_batches) == row_count_per_file * 3  # Total rows
    assert all(b.num_rows == batch_size for b in all_batches[:-1])  # Full batches
    assert all_batches[-1].num_rows == 1  # Final partial batch
    # Verify data integrity
    combined = [row for batch in all_batches for row in batch.to_pylist()]
    assert combined == pylist

    # strict_batch_size = True, batch_size = 5*10 (batch_size > row_count_per_file),
    large_batch_size = 10 * batch_size
    all_batches = list(
        dataset.to_batches(batch_size=large_batch_size, strict_batch_size=True)
    )
    assert sum(b.num_rows for b in all_batches) == row_count_per_file * 3  # Total rows
    assert all(b.num_rows == large_batch_size for b in all_batches[:-1])  # Full batches
    assert all_batches[-1].num_rows == 46  # Final partial batch

    # strict_batch_size = False
    # fragment 32 rows --> [5,5,5,5,5,5,2]
    all_batches = list(
        dataset.to_batches(batch_size=batch_size, strict_batch_size=False)
    )
    assert sum(b.num_rows for b in all_batches) == row_count_per_file * 3  # Total rows
    partial_batches = [b for b in all_batches if b.num_rows < batch_size]
    partial_batch_count = 3
    assert len(partial_batches) == partial_batch_count
    assert all(b.num_rows == 2 for b in partial_batches[:-1])

    # strict_batch_size = False, batch_size = 5*10 (batch_size > row_count_per_file),
    all_batches = list(
        dataset.to_batches(batch_size=large_batch_size, strict_batch_size=False)
    )
    assert sum(b.num_rows for b in all_batches) == row_count_per_file * 3  # Total rows
    assert all(b.num_rows == 32 for b in all_batches)  # Full batches
    # 32 rows, 1 row per file
    ds = lance.write_dataset(
        pa.table({"a": range(32)}), base_dir, max_rows_per_file=1, mode="overwrite"
    )
    # 1 row per batch if strict_batch_size is False (regardless of batch_size)
    for batch in ds.to_batches():
        assert batch.num_rows == 1
    for batch in ds.to_batches(batch_size=8):
        assert batch.num_rows == 1

    # We should get 8 rows per batch if strict_batch_size is True
    for batch in ds.to_batches(batch_size=8, strict_batch_size=True):
        assert batch.num_rows == 8


def test_to_batches_forwards_scanner_options(tmp_path: Path):
    ds = lance.write_dataset(
        pa.table({"a": range(10)}), tmp_path / "dataset", max_rows_per_file=4
    )
    fragment = ds.get_fragments()[1]
    table = pa.Table.from_batches(ds.to_batches(fragments=[fragment]))
    assert table["a"].to_pylist() == [4, 5, 6, 7]

    ds.delete("a < 2")
    table = pa.Table.from_batches(
        ds.to_batches(columns=["a"], with_row_id=True, include_deleted_rows=True)
    )
    assert table.num_rows == 10

    stats = []
    list(ds.to_batches(scan_stats_callback=stats.append))
    assert len(stats) == 1


def test_schema_metadata(tmp_path: Path):
    schema = pa.schema(
        [
            pa.field("a", pa.int64(), metadata={b"thisis": "a"}),
            pa.field("b", pa.int64(), metadata={b"thisis": "b"}),
        ],
        metadata={b"foo": b"bar", b"baz": b"qux"},
    )
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)}, schema=schema)
    ds = lance.write_dataset(table, tmp_path)
    # Original schema
    assert ds.schema.metadata == {b"foo": b"bar", b"baz": b"qux"}
    assert ds.schema.field("a").metadata == {b"thisis": b"a"}
    assert ds.schema.field("b").metadata == {b"thisis": b"b"}

    with pytest.raises(NotImplementedError) as exc:
        ds.replace_schema(schema.with_metadata({b"foo": b"baz"}))
    assert "update_schema_metadata" in str(exc.value)
    assert "update_field_metadata" in str(exc.value)
    assert "replace=True" in str(exc.value)

    # Replace schema metadata (using new unified API)
    ds.update_schema_metadata({"foo": "baz"}, replace=True)
    assert ds.schema.metadata == {b"foo": b"baz"}
    assert ds.schema.field("a").metadata == {b"thisis": b"a"}
    assert ds.schema.field("b").metadata == {b"thisis": b"b"}

    # Replace field metadata (using new unified API)
    # Use field path instead of field ID
    ds.update_field_metadata({"a": {"thisis": "c"}}, replace=True)
    assert ds.schema.field("a").metadata == {b"thisis": b"c"}
    assert ds.schema.field("b").metadata == {b"thisis": b"b"}

    # Overwrite overwrites metadata
    ds = lance.write_dataset(table, tmp_path, mode="overwrite")
    assert ds.schema.metadata == {b"foo": b"bar", b"baz": b"qux"}
    assert ds.schema.field("a").metadata == {b"thisis": b"a"}
    assert ds.schema.field("b").metadata == {b"thisis": b"b"}


def test_unsupported_pyarrow_dataset_methods_raise(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"a": [2, 1]}), tmp_path)

    with pytest.raises(NotImplementedError, match="to_table"):
        ds.filter(pc.field("a") > 1)
    with pytest.raises(NotImplementedError, match="order_by"):
        ds.sort_by("a")
    with pytest.raises(NotImplementedError):
        ds.join_asof(ds, on="a", by=[], tolerance=1)

    assert ds.to_table(filter=pc.field("a") > 1).to_pylist() == [{"a": 2}]
    assert ds.to_table(order_by=["a"]).to_pylist() == [{"a": 1}, {"a": 2}]


def test_get_version(tmp_path: Path):
    lance.write_dataset(pa.table({"a": range(10)}), tmp_path)
    lance.write_dataset(pa.table({"a": range(5)}), tmp_path, mode="append")
    dataset = lance.dataset(tmp_path)
    dataset.delete("a < 3")

    info = dataset.get_version()
    assert info == dataset.versions()[-1]
    assert info["version"] == dataset.version
    assert isinstance(info["timestamp"], datetime)
    assert info["metadata"]["total_fragments"] == "2"
    assert info["metadata"]["total_rows"] == "9"
    assert info["metadata"]["total_deletion_files"] == "2"
    assert info["metadata"]["total_deletion_file_rows"] == "6"

    assert dataset.checkout_version(1).get_version() == dataset.versions()[0]


def _manifest_file_size(base_dir: Path, version: int) -> int:
    """Return the on-disk size of the manifest file for ``version``.

    Manifest files may use V1 (``_versions/{version}.manifest``) or V2
    (``_versions/{u64::MAX - version:020}.manifest``) naming, so resolve by
    parsing the version back out of the file name rather than guessing.
    """
    candidates = []
    for path in (base_dir / "_versions").glob("*.manifest"):
        try:
            number = int(path.stem)
        except ValueError:
            # Detached versions are named ``d{version}.manifest``; they are not
            # part of the attached version history, so skip them.
            continue
        # V2 stores the bitwise-inverted version so that the newest version
        # sorts first lexicographically.
        candidates.append(
            (number if number < (1 << 63) else (1 << 64) - 1 - number, path)
        )

    matches = [
        path for candidate_version, path in candidates if candidate_version == version
    ]
    assert len(matches) == 1, (
        f"expected exactly one manifest file for version {version}"
    )
    return matches[0].stat().st_size


def test_versions(tmp_path: Path):
    table1 = pa.Table.from_pylist([{"a": 1, "b": 2}, {"a": 10, "b": 20}])
    base_dir = tmp_path / "test"
    lance.write_dataset(table1, base_dir)

    dataset = lance.dataset(base_dir)
    assert len(dataset.versions()) == 1
    assert dataset.version_refs() == [{"version": 1}]
    assert dataset.latest_version == dataset.version_refs()[-1]["version"]

    table2 = pa.Table.from_pylist([{"s": "one"}, {"s": "two"}])
    time.sleep(1)
    lance.write_dataset(table2, base_dir, mode="overwrite")

    dataset = lance.dataset(base_dir)
    assert len(dataset.versions()) == 2
    assert dataset.version_refs() == [{"version": 1}, {"version": 2}]
    assert dataset.latest_version == dataset.version_refs()[-1]["version"]

    v1, v2 = lance.dataset(base_dir).versions()
    assert v1["version"] == 1
    assert v2["version"] == 2
    assert isinstance(v1["timestamp"], datetime)
    assert isinstance(v2["timestamp"], datetime)
    assert v1["timestamp"] < v2["timestamp"]
    assert isinstance(v1["metadata"], dict)
    assert isinstance(v2["metadata"], dict)

    # manifest_size must be pinned to the on-disk manifest file for each version.
    for version in (v1, v2):
        manifest_size = version["manifest_size"]
        assert manifest_size is not None
        assert manifest_size > 0
        # The key is always present, but the value is optional by contract.
        assert version.get("manifest_size") == _manifest_file_size(
            base_dir, version["version"]
        )

    # `get_version()` returns the checked-out version, which must agree with the
    # last entry of `versions()` - including the manifest size, even though the
    # two take it from different places.
    current = lance.dataset(base_dir).get_version()
    assert current["manifest_size"] == v2["manifest_size"]
    assert current["manifest_size"] == _manifest_file_size(base_dir, 2)


@pytest.mark.parametrize("uri", ["memory://versions_pagination", "local"])
def test_versions_pagination(tmp_path: Path, uri: str):
    if uri == "local":
        uri = str(tmp_path / "test")
    table = pa.table({"a": [1, 2]})
    dataset = lance.write_dataset(table, uri)
    for _ in range(4):
        dataset = lance.write_dataset(table, dataset, mode="append")

    def ids(versions):
        return [v["version"] for v in versions]

    all_versions = dataset.versions()
    assert ids(all_versions) == [1, 2, 3, 4, 5]
    assert dataset.count_versions() == 5

    assert ids(dataset.versions(limit=2, descending=True)) == [5, 4]
    assert ids(dataset.versions(offset=2, limit=2, descending=True)) == [3, 2]
    assert ids(dataset.versions(offset=4, limit=2, descending=True)) == [1]
    assert ids(dataset.versions(offset=1, limit=3)) == [2, 3, 4]
    assert ids(dataset.versions(offset=3)) == [4, 5]
    assert dataset.versions(offset=5, limit=2) == []
    assert dataset.versions(limit=0) == []
    assert dataset.versions(limit=1, descending=True) == [all_versions[-1]]

    with pytest.raises(ValueError, match="offset"):
        dataset.versions(offset=-1)
    with pytest.raises(ValueError, match="limit"):
        dataset.versions(limit=-1)

    # A new head moves the offset page, but not the exclusive version bound.
    first = dataset.versions(limit=2, descending=True)
    latest = lance.write_dataset(table, dataset, mode="append")
    assert ids(dataset.versions(offset=2, limit=2, descending=True)) == [4, 3]
    assert (
        dataset.versions_before(first[-1]["version"], limit=2) == all_versions[2:0:-1]
    )
    assert dataset.versions_before(1) == []
    assert dataset.versions_before(4, limit=0) == []
    with pytest.raises(ValueError, match="before_version"):
        dataset.versions_before(-1)
    with pytest.raises(ValueError, match="limit"):
        dataset.versions_before(4, limit=-1)

    latest.tags.create("keep", 1)
    latest.expire_versions(before_version=5, error_if_tagged_old_versions=False)
    assert dataset.versions_before(4) == all_versions[:1]


def test_version_id(tmp_path: Path):
    table1 = pa.Table.from_pylist([{"a": 1, "b": 2}, {"a": 10, "b": 20}])
    base_dir = tmp_path / "test"
    original_ds = lance.write_dataset(table1, base_dir)

    assert original_ds.version == 1
    assert original_ds.latest_version == 1

    table2 = pa.Table.from_pylist([{"s": "one"}, {"s": "two"}])
    time.sleep(1)
    updated_ds = lance.write_dataset(table2, base_dir, mode="overwrite")

    assert original_ds.version == 1
    assert original_ds.latest_version == 2

    assert updated_ds.version == 2
    assert updated_ds.latest_version == 2

    historical_ds = updated_ds.checkout_version(1)
    assert historical_ds.version == 1
    assert historical_ds.latest_version == 2
    assert historical_ds.checkout_version(historical_ds.latest_version).version == 2


def test_checkout(tmp_path: Path):
    tab = pa.table({"a": range(3)})
    ds1 = lance.write_dataset(tab, tmp_path)
    ds1.delete("a = 1")

    ds2 = ds1.checkout_version(1)

    assert ds2.version == 1
    assert ds2.to_table() == tab

    assert ds1.version == 2
    assert ds1.to_table() == pa.table({"a": [0, 2]})

    ds1.delete("a = 2")
    assert ds1.count_rows() == 1

    assert ds2.checkout_version(ds2.latest_version).version == ds1.version


def test_negative_version_number(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"a": range(3)}), tmp_path)

    match = "version number must be a non-negative integer, got -1"
    with pytest.raises(ValueError, match=match):
        lance.dataset(tmp_path, version=-1)
    with pytest.raises(ValueError, match=match):
        ds.checkout_version(-1)
    with pytest.raises(ValueError, match=match):
        ds.checkout_version((None, -1))
    with pytest.raises(ValueError, match=match):
        ds.tags.create("tag", -1)


def test_asof_checkout(tmp_path: Path):
    table = pa.Table.from_pydict({"colA": [1, 2, 3], "colB": [4, 5, 6]})
    base_dir = tmp_path / "test"

    lance.write_dataset(table, base_dir)
    assert len(lance.dataset(base_dir).versions()) == 1
    time.sleep(0.1)
    ts_1 = datetime.now()
    time.sleep(0.1)

    lance.write_dataset(table, base_dir, mode="append")
    assert len(lance.dataset(base_dir).versions()) == 2
    time.sleep(0.1)
    ts_2 = datetime.now()
    time.sleep(0.1)

    lance.write_dataset(table, base_dir, mode="append")
    assert len(lance.dataset(base_dir).versions()) == 3
    time.sleep(0.1)
    ts_3 = datetime.now()

    # check that only the first batch is present
    ds = lance.dataset(base_dir, asof=pd.Timestamp(ts_1))
    assert ds.version == 1
    assert len(ds.to_table()) == 3

    # check that the first and second batch are present
    ds = lance.dataset(base_dir, asof=ts_2.isoformat())
    assert ds.version == 2
    assert len(ds.to_table()) == 6

    # check that all batches are present
    ds = lance.dataset(base_dir, asof=ts_3)
    assert ds.version == 3
    assert len(ds.to_table()) == 9

    # Aware cutoffs name the same instants in any zone.
    for offset in (timedelta(hours=-12), timedelta(hours=14)):
        aware_ts_1 = ts_1.astimezone(timezone(offset))
        assert lance.dataset(base_dir, asof=aware_ts_1).version == 1
        assert lance.dataset(base_dir, asof=pd.Timestamp(aware_ts_1)).version == 1
        aware_ts_2 = ts_2.astimezone(timezone(offset))
        assert lance.dataset(base_dir, asof=aware_ts_2.isoformat()).version == 2

    with pytest.raises(ValueError, match="NaT is not a valid version timestamp"):
        lance.dataset(base_dir, asof=pd.NaT)

    # An explicit version takes precedence over the timestamp cutoff.
    assert lance.dataset(base_dir, version=1, asof=pd.NaT).version == 1


def test_asof_current_branch(tmp_path: Path):
    main = lance.write_dataset(pa.table({"id": [0, 1]}), tmp_path, max_rows_per_file=1)
    dev = main.create_branch("dev")
    main.tags.create("start", ("dev", 1))
    dev = lance.write_dataset(pa.table({"id": [2]}), dev, mode="append")
    main = lance.write_dataset(pa.table({"id": [3]}), main, mode="append")
    dev = lance.write_dataset(pa.table({"id": [4]}), dev, mode="append")
    cutoff = dev.get_version()["timestamp"]

    # The same version number on main has different rows.
    assert main.checkout_asof(cutoff).to_table()["id"].to_pylist() == [0, 1, 3]
    snapshot = dev.checkout_asof(cutoff)
    assert snapshot.version == 2
    assert snapshot.uri == dev.uri
    assert snapshot.to_table()["id"].to_pylist() == [0, 1, 2]
    assert dev.version == 3

    # A historical handle selects from the whole branch with its scan defaults.
    tagged = lance.dataset(
        tmp_path, version="start", default_scan_options={"filter": "id > 0"}
    )
    historical = tagged.checkout_asof(cutoff)
    assert historical.version == 2
    assert historical.to_table()["id"].to_pylist() == [1, 2]
    assert tagged.version == 1


@pytest.mark.parametrize("alias", ["3.backup.manifest", "3.manifest"])
def test_asof_uses_checkout_manifest(tmp_path: Path, alias: str):
    main = lance.write_dataset(
        pa.table({"id": [1, 2]}),
        tmp_path,
        max_rows_per_file=1,
        enable_v2_manifest_paths=True,
    )
    main = lance.write_dataset(pa.table({"id": [3]}), main, mode="append")
    dev = main.create_branch("dev")
    dev = lance.write_dataset(pa.table({"id": [4]}), dev, mode="append")
    versions = Path(dev.uri) / "_versions"
    saved = (versions / f"{(1 << 64) - 1 - dev.version:020}.manifest").read_bytes()
    main.branches.delete("dev")

    dev = main.create_branch("dev")
    dev = lance.write_dataset(pa.table({"id": [5]}), dev, mode="append")
    # An older backup or V1 copy cannot supply the timestamp of V2 version 3.
    (versions / alias).write_bytes(saved)
    assert dev.count_versions() == 3
    before = dev.checkout_asof(dev.get_version()["timestamp"])
    assert before.version == 2
    assert before.to_table()["id"].to_pylist() == [1, 2, 3]


def test_asof_recreated_branch_during_lookup(tmp_path: Path):
    main = lance.write_dataset(pa.table({"id": [1]}), tmp_path)
    dev = main.create_branch("dev")

    class Cutoff(datetime):
        def __gt__(self, other):
            main.branches.delete("dev")
            main.create_branch("dev")
            return True

    with pytest.raises(ValueError, match="deleted and recreated"):
        dev.checkout_asof(Cutoff(2030, 1, 1))


@pytest.mark.parametrize("enable_table_uuid", [False, True])
def test_asof_replaced_main_during_lookup(tmp_path: Path, enable_table_uuid):
    def write(value):
        return lance.write_dataset(
            pa.table({"id": [value]}), tmp_path, enable_table_uuid=enable_table_uuid
        )

    original = write(1)

    class Cutoff(datetime):
        def __gt__(self, other):
            shutil.rmtree(tmp_path)
            replacement = write(2)
            assert replacement.version == original.version
            return super().__gt__(other)

    with pytest.raises(ValueError, match="changed during as-of checkout"):
        original.checkout_asof(Cutoff.now())


def test_asof_replaced_table_before_lookup(tmp_path: Path):
    old = lance.write_dataset(pa.table({"id": [1]}), tmp_path, enable_table_uuid=True)
    shutil.rmtree(tmp_path)
    new = lance.write_dataset(pa.table({"id": [2]}), tmp_path, enable_table_uuid=True)
    assert old.uuid != new.uuid
    with pytest.raises(ValueError, match="changed during as-of checkout"):
        old.checkout_asof(new.get_version()["timestamp"] + timedelta(seconds=1))


def test_asof_revalidates_equal_version(tmp_path: Path):
    main = lance.write_dataset(pa.table({"id": [1]}), tmp_path)
    left = main.create_branch("left")
    right = main.create_branch("right")
    left = lance.write_dataset(pa.table({"id": [2]}), left, mode="append")
    right = lance.write_dataset(pa.table({"id": [3]}), right, mode="append")
    saved = pickle.dumps(left.create_branch("dev"))
    main.branches.delete("dev")
    current = right.create_branch("dev")

    # Unpickling resolves today's location but carries the previous manifest.
    restored = pickle.loads(saved)
    assert restored.version == current.version
    assert restored.to_table()["id"].to_pylist() == [1, 2]
    cutoff = current.get_version()["timestamp"] + timedelta(seconds=1)
    assert restored.checkout_asof(cutoff).to_table()["id"].to_pylist() == [1, 3]


def test_asof_preserves_default_scan_options(tmp_path: Path):
    first = lance.write_dataset(
        pa.table({"id": range(4)}), tmp_path, max_rows_per_file=2
    )
    latest = lance.write_dataset(pa.table({"id": [4, 5]}), tmp_path, mode="append")
    cutoff = latest.versions()[-1]["timestamp"]
    options = {"with_row_address": True, "filter": "id >= 2"}

    historical = lance.dataset(tmp_path, asof=cutoff, default_scan_options=options)
    explicit = lance.dataset(
        tmp_path, version=first.version, default_scan_options=options
    )

    assert historical.version == explicit.version == first.version
    assert historical.schema.names == ["id", "_rowaddr"]
    expected = explicit.to_table()
    assert expected["id"].to_pylist() == [2, 3]
    assert historical.to_table().equals(expected)


@pytest.mark.parametrize("scope", ["fragments", "index_segments"])
def test_asof_preserves_iterator_scan_scope(tmp_path: Path, scope: str):
    data = pa.table(
        {
            "id": range(6),
            "vector": pa.array(
                [[float(i), 0.0] for i in range(6)], type=pa.list_(pa.float32(), 2)
            ),
        }
    )
    indexed = lance.write_dataset(data.slice(0, 4), tmp_path, max_rows_per_file=2)
    indexed = indexed.create_index(
        "vector",
        "IVF_FLAT",
        num_partitions=1,
        ivf_centroids=np.zeros((1, 2), dtype=np.float32),
    )
    latest = lance.write_dataset(data.slice(4), tmp_path, mode="append")
    cutoff = latest.versions()[-1]["timestamp"]

    def options():
        if scope == "fragments":
            return {"fragments": iter(indexed.get_fragments()[1:])}
        segment = indexed.describe_indices()[0].segments[0].uuid
        return {
            "nearest": {"column": "vector", "q": [5.0, 0.0], "k": 3},
            "index_segments": iter([segment]),
        }

    historical = lance.dataset(tmp_path, asof=cutoff, default_scan_options=options())
    explicit = lance.dataset(
        tmp_path, version=indexed.version, default_scan_options=options()
    )

    assert historical.version == explicit.version == indexed.version
    expected = explicit.to_table()
    expected_ids = [2, 3] if scope == "fragments" else [3, 2, 1]
    assert expected["id"].to_pylist() == expected_ids
    assert historical.to_table() == expected
    assert historical.to_table() == expected


def test_asof_checkout_beyond_recent_history(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"a": [1]}), tmp_path)
    for value in range(2, 19):
        ds = lance.write_dataset(pa.table({"a": [value]}), tmp_path, mode="append")

    first, second = ds.versions(limit=2)
    historical = lance.dataset(tmp_path, asof=second["timestamp"])
    assert historical.version == 1
    assert historical.to_table() == pa.table({"a": [1]})
    with pytest.raises(ValueError, match="earlier than the first version"):
        lance.dataset(tmp_path, asof=first["timestamp"])


def test_asof_preserves_comparison_exception(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"x": [1]}), tmp_path)
    comparison_error = ValueError("as-of comparison failed")

    class Cutoff(datetime):
        def __gt__(self, other):
            assert ds.count_rows() == 1
            raise comparison_error

    with pytest.raises(ValueError, match="as-of comparison failed") as exc:
        lance.dataset(tmp_path, asof=Cutoff(2026, 1, 1))
    assert exc.value is comparison_error


class _NoOffsetTzInfo(tzinfo):
    """A tzinfo without a UTC offset; Python treats such datetimes as naive."""

    def utcoffset(self, dt):
        return None

    def dst(self, dt):
        return None

    def tzname(self, dt):
        return None


def test_asof_cutoff_without_utc_offset_is_naive(tmp_path: Path):
    lance.write_dataset(pa.table({"x": [1]}), tmp_path)
    version_ts = lance.dataset(tmp_path).versions()[0]["timestamp"]
    cutoff = (version_ts + timedelta(days=1)).replace(tzinfo=_NoOffsetTzInfo())
    assert cutoff.tzinfo is not None
    assert cutoff.utcoffset() is None

    # Python compares this as a naive local time, so it keeps the pre-existing
    # behavior for naive cutoffs instead of treating it as an aware instant.
    assert lance.dataset(tmp_path, asof=cutoff).version == 1
    assert lance.dataset(tmp_path, asof=cutoff.replace(tzinfo=None)).version == 1


@pytest.mark.parametrize("cleanup", ["explicit", "branch", "tag", "all_older"])
def test_asof_checkout_after_cleanup(tmp_path: Path, cleanup):
    ds = lance.write_dataset(pa.table({"x": [1]}), tmp_path)
    ds = lance.write_dataset(pa.table({"x": [2]}), tmp_path, mode="append")
    time.sleep(0.1)
    ds = lance.write_dataset(pa.table({"x": [3]}), tmp_path, mode="append")

    versions = ds.versions()
    ts_2, ts_3 = (v["timestamp"] for v in versions[1:])
    cutoff = ts_2 + (ts_3 - ts_2) / 2
    before_cleanup = lance.dataset(tmp_path, asof=cutoff)
    assert before_cleanup.version == 2
    assert before_cleanup.to_table()["x"].to_pylist() == [1, 2]
    assert len(before_cleanup.get_fragments()) == 2

    if cleanup == "explicit":
        ds.cleanup_old_versions(versions=[2])
    else:
        if cleanup == "branch":
            ds.create_branch("keep-v1", 1)
        elif cleanup == "tag":
            ds.tags.create("keep-v1", 1)
        ds.cleanup_old_versions(
            older_than=timedelta(0), error_if_tagged_old_versions=cleanup != "tag"
        )

    with pytest.raises(ValueError, match="[Vv]ersion.*not found"):
        lance.dataset(tmp_path, version=2)

    if cleanup == "all_older":
        assert [v["version"] for v in ds.versions()] == [3]
        with pytest.raises(ValueError, match="earlier than the first version"):
            lance.dataset(tmp_path, asof=cutoff)
    else:
        assert [v["version"] for v in ds.versions()] == [1, 3]
        after_cleanup = lance.dataset(tmp_path, asof=cutoff)
        assert after_cleanup.version == 1
        assert after_cleanup.to_table()["x"].to_pylist() == [1]


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="time.tzset is Unix-only")
@pytest.mark.parametrize(
    ("cutoff", "expected"),
    [
        pytest.param(datetime(2026, 11, 1, 5, 45, tzinfo=timezone.utc), 2, id="aware"),
        pytest.param(datetime(2026, 11, 1, 1, 30), 1, id="naive-equal"),
        pytest.param(datetime(2026, 11, 1, 1, 30, 0, 1), 3, id="naive-after"),
    ],
)
def test_asof_cutoff_in_repeated_local_hour(
    tmp_path: Path, monkeypatch, cutoff, expected
):
    # In New York, 05:30Z and 06:30Z are both 01:30 local time on 2026-11-01.
    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    try:
        ds = lance.write_dataset(pa.table({"x": [1]}), tmp_path)
        for x in (2, 3):
            ds = lance.write_dataset(pa.table({"x": [x]}), tmp_path, mode="append")
        instants = (
            datetime(2026, 11, 1, 5, 0, tzinfo=timezone.utc),
            datetime(2026, 11, 1, 5, 30, tzinfo=timezone.utc),
            datetime(2026, 11, 1, 6, 30, tzinfo=timezone.utc),
        )
        # Use fixed instants for conversion while the binding reads real manifests.
        stamps = {
            version["timestamp"]: int(instant.timestamp()) * 10**9 + 999
            for version, instant in zip(ds._ds.versions(), instants, strict=True)
        }
        monkeypatch.setattr(
            importlib.import_module("lance.dataset"),
            "_timestamp_from_nanos",
            lambda nanos: _timestamp_from_nanos(stamps[nanos]),
        )

        historical = lance.dataset(tmp_path, asof=cutoff)
        assert historical.version == expected
        assert historical.to_table()["x"].to_pylist() == list(range(1, expected + 1))
    finally:
        monkeypatch.undo()
        time.tzset()


@pytest.mark.parametrize(
    "ts", ["2026-01-01", pd.Timestamp("2026-01-01"), datetime(2026, 1, 1)]
)
def test_sanitize_ts(ts):
    assert sanitize_ts(ts) == datetime(2026, 1, 1)


@pytest.mark.parametrize(
    "ts,error", [(pd.NaT, ValueError), (object(), TypeError)], ids=["nat", "object"]
)
def test_sanitize_ts_rejects(ts, error):
    with pytest.raises(error):
        sanitize_ts(ts)


def test_sanitize_ts_without_pandas(monkeypatch):
    monkeypatch.setattr("lance.util._PANDAS_AVAILABLE", False)
    assert sanitize_ts("2026-01-01 00:00:00") == datetime(2026, 1, 1)
    with pytest.raises(ValueError, match="Try installing Pandas"):
        sanitize_ts("2026-01-01")


def test_enable_stable_row_ids(tmp_path: Path):
    table = pa.Table.from_pylist(
        [{"name": "Alice", "age": 20}, {"name": "Bob", "age": 30}]
    )
    lance.write_dataset(table, tmp_path, enable_stable_row_ids=True)
    ds = lance.write_dataset(table, tmp_path, enable_stable_row_ids=True, mode="append")
    table_before = ds.scanner(with_row_id=True, with_row_address=True).to_table()
    assert len(table_before) == 4
    assert table_before["_rowid"][0].as_py() == 0
    assert table_before["_rowid"][1].as_py() == 1
    assert table_before["_rowid"][2].as_py() == 2
    assert table_before["_rowid"][3].as_py() == 3

    assert table_before["_rowaddr"][0].as_py() == 0
    assert table_before["_rowaddr"][1].as_py() == 1
    assert table_before["_rowaddr"][2].as_py() == (1 << 32) + 0
    assert table_before["_rowaddr"][3].as_py() == (1 << 32) + 1

    ds.optimize.compact_files()

    table_after = ds.scanner(with_row_id=True, with_row_address=True).to_table()
    assert len(table_after) == 4
    assert table_after["_rowid"][0].as_py() == 0
    assert table_after["_rowid"][1].as_py() == 1
    assert table_after["_rowid"][2].as_py() == 2
    assert table_after["_rowid"][3].as_py() == 3

    assert table_after["_rowaddr"][0].as_py() == (2 << 32) + 0
    assert table_after["_rowaddr"][1].as_py() == (2 << 32) + 1
    assert table_after["_rowaddr"][2].as_py() == (2 << 32) + 2
    assert table_after["_rowaddr"][3].as_py() == (2 << 32) + 3


@pytest.mark.parametrize("enable_stable_row_ids", [True, False])
@pytest.mark.parametrize(
    "rows",
    [[{"a": 1}, {"a": 2}], []],
    ids=["non_empty", "empty"],
)
def test_has_stable_row_ids_property(tmp_path: Path, enable_stable_row_ids: bool, rows):
    schema = pa.schema([pa.field("a", pa.int64())])
    table = pa.Table.from_pylist(rows, schema=schema)

    path = tmp_path / f"stable_row_ids_{enable_stable_row_ids}_{len(rows)}"
    lance.write_dataset(
        table,
        path,
        enable_stable_row_ids=enable_stable_row_ids,
    )
    ds = lance.dataset(path)

    assert ds.count_rows() == len(rows)
    assert len(ds.get_fragments()) == (0 if len(rows) == 0 else 1)
    assert ds.has_stable_row_ids is enable_stable_row_ids


def test_manifest_info(tmp_path: Path):
    # Bit 12 is FLAG_FRAGMENT_TREE. An ordinary table leaves it unset.
    fragment_tree_flag = 1 << 12
    ds = lance.write_dataset(pa.table({"a": [1, 2, 3]}), tmp_path)
    info = ds.manifest_info()

    assert isinstance(info, lance.ManifestInfo)
    writer = info.writer_version
    assert isinstance(writer, lance.ManifestWriterVersion)
    assert writer.library == "lance"
    assert writer.version
    assert writer.prerelease is None or isinstance(writer.prerelease, str)
    assert writer.build_metadata is None or isinstance(writer.build_metadata, str)
    assert isinstance(info.reader_feature_flags, int)
    assert isinstance(info.writer_feature_flags, int)
    assert info.reader_feature_flags >= 0
    assert info.writer_feature_flags >= 0
    assert info.reader_feature_flags & fragment_tree_flag == 0
    assert info.max_fragment_id == 0
    # Stable row ids are off, so the row-id high-water mark stays at zero.
    assert info.next_row_id == 0
    assert info.index_section is None
    assert info.uses_fragment_tree is False

    ds.create_scalar_index("a", "BTREE")
    indexed = lance.dataset(tmp_path).manifest_info()
    # The index section is the first protobuf in the manifest file, so its
    # position can be zero. Presence is the signal that an index exists.
    assert isinstance(indexed.index_section, int)
    assert indexed.uses_fragment_tree is False
    assert indexed.writer_version is not None
    assert indexed.writer_version.library == "lance"
    assert indexed.max_fragment_id == 0
    assert indexed.next_row_id == 0


def test_migrate_to_stable_row_ids(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"a": range(6)}), tmp_path, max_rows_per_file=3)
    assert not ds.has_stable_row_ids

    ds.create_scalar_index("a", "BTREE", name="a_idx")
    with pytest.raises(ValueError, match="a_idx"):
        ds.migrate_to_stable_row_ids()
    assert not ds.has_stable_row_ids
    ds.drop_index("a_idx")

    ds.migrate_to_stable_row_ids()
    assert ds.has_stable_row_ids
    assert lance.dataset(tmp_path).has_stable_row_ids

    def row_id_to_value(dataset):
        rows = dataset.to_table(columns=["a"], with_row_id=True)
        return dict(zip(rows["_rowid"].to_pylist(), rows["a"].to_pylist()))

    migrated = row_id_to_value(ds)
    assert sorted(migrated.values()) == list(range(6))

    version = ds.version
    ds.migrate_to_stable_row_ids()
    assert ds.version == version

    ds.optimize.compact_files(target_rows_per_fragment=100)
    assert row_id_to_value(ds) == migrated


def _live_row_addrs(ds):
    rows = ds.to_table(columns=[], with_row_id=True, with_row_address=True)
    return dict(zip(rows["_rowid"].to_pylist(), rows["_rowaddr"].to_pylist()))


def test_get_row_addresses(tmp_path: Path):
    table = pa.table({"a": range(6)})
    ds = lance.write_dataset(
        table, tmp_path / "stable", enable_stable_row_ids=True, max_rows_per_file=3
    )
    ds.update({"a": "a + 10"}, where="a = 1")
    ds.delete("a = 4")
    ds.optimize.compact_files(target_rows_per_fragment=100)
    live = _live_row_addrs(ds)
    assert sorted(live) == [0, 1, 2, 3, 5]
    # an update rewrote row 1 and compaction moved every row, so addresses no
    # longer equal ids
    assert any(row_id != addr for row_id, addr in live.items())

    ids = [5, 4, None, 1, 1, 100]
    expected = [live[5], None, None, live[1], live[1], None]
    assert ds.get_row_addresses(ids).to_pylist() == expected
    chunked = pa.chunked_array([[5, 4], [None, 1, 1, 100]], type=pa.int64())
    assert ds.get_row_addresses(chunked).to_pylist() == expected
    assert ds.get_row_addresses([]).to_pylist() == []
    with pytest.raises(pa.ArrowInvalid):
        ds.get_row_addresses(pa.array([-1], type=pa.int64()))

    plain = lance.write_dataset(table, tmp_path / "plain", max_rows_per_file=3)
    assert plain.get_row_addresses([0, None, 1 << 32]).to_pylist() == [
        0,
        None,
        1 << 32,
    ]

    values = np.array([7, 2**64 - 1, 9, 1 << 32, 1 << 32], dtype=np.uint64)
    row_ids = pa.array(values, mask=np.array([False, False, True, False, False]))
    addresses = plain.get_row_addresses(row_ids.slice(1))
    single_chunk = plain.get_row_addresses(pa.chunked_array([row_ids.slice(1)]))
    chunks = pa.chunked_array([row_ids.slice(1, 2), row_ids.slice(3)])
    chunked_addresses = plain.get_row_addresses(chunks)
    values[1] = 0
    assert addresses.to_pylist() == [2**64 - 1, None, 1 << 32, 1 << 32]
    assert single_chunk.equals(addresses)
    assert chunked_addresses.equals(addresses)
    assert len(plain.get_row_addresses(pa.chunked_array([], type=pa.uint64()))) == 0


def _list_manifests(versions_dir):
    # Ignore the version hint and the persistent local publication lock.
    return [
        name
        for name in os.listdir(versions_dir)
        if not name.startswith("latest_version_hint") and name != ".lancedb_v1.lock"
    ]


def test_v2_manifest_paths(tmp_path: Path):
    lance.write_dataset(
        pa.table({"a": range(100)}), tmp_path, enable_v2_manifest_paths=True
    )
    manifest_path = _list_manifests(tmp_path / "_versions")
    assert len(manifest_path) == 1
    assert re.match(r"\d{20}\.manifest", manifest_path[0])


def test_default_v2_manifest_paths(tmp_path: Path):
    lance.write_dataset(pa.table({"a": range(100)}), tmp_path)
    manifest_path = _list_manifests(tmp_path / "_versions")
    assert len(manifest_path) == 1
    assert re.match(r"\d{20}\.manifest", manifest_path[0])


def test_v2_manifest_paths_migration(tmp_path: Path):
    # Create a dataset with v1 manifest paths
    lance.write_dataset(
        pa.table({"a": range(100)}), tmp_path, enable_v2_manifest_paths=False
    )
    manifest_path = _list_manifests(tmp_path / "_versions")
    assert manifest_path == ["1.manifest"]

    # Migrate to v2 manifest paths
    lance.dataset(tmp_path).migrate_manifest_paths_v2()
    manifest_path = _list_manifests(tmp_path / "_versions")
    assert len(manifest_path) == 1
    assert re.match(r"\d{20}\.manifest", manifest_path[0])


@pytest.mark.parametrize(
    ("method", "args"),
    [("update", (2,)), ("replace_metadata", ({"owner": "review"},)), ("delete", ())],
)
def test_contended_tag_mutation(tmp_path: Path, method: str, args: tuple):
    fcntl = pytest.importorskip("fcntl")
    # Use the same local CI filesystems as the native process-race fixture.
    parents = tmp_path.resolve().parents
    mounts = [
        p for p in psutil.disk_partitions(all=True) if Path(p.mountpoint) in parents
    ]
    mount = max(mounts, key=lambda p: len(p.mountpoint), default=None)
    if (
        sys.platform not in {"linux", "darwin"}
        or mount is None
        or mount.fstype not in {"apfs", "ext4", "overlay", "tmpfs"}
    ):
        pytest.skip(
            "the contention fixture requires a local APFS, ext4, overlay or tmpfs mount"
        )
    lance.write_dataset(pa.table({"id": [1]}), tmp_path)
    ds = lance.write_dataset(pa.table({"id": [2]}), tmp_path, mode="append")
    ds.tags.create("release", 1)
    original = ds.tags.get("release")
    with (tmp_path / "_refs" / "tags" / "release.json").open("rb") as tag:
        fcntl.flock(tag, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="Ref conflict error"):
            getattr(ds.tags, method)("release", *args)
        assert lance.dataset(tmp_path).tags.get("release") == original
        external = lance.dataset(
            tmp_path, storage_options={"local_tag_external_coordination": "true"}
        )
        getattr(external.tags, method)("release", *args)
    tags = lance.dataset(tmp_path).tags
    if method == "delete":
        assert "release" not in tags.list()
    elif method == "replace_metadata":
        assert tags.get("release")["metadata"] == args[0]
    else:
        assert tags.get("release")["version"] == args[0]


def test_field_id_migration_conflict_after_delete(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"id": range(8)}), tmp_path, max_rows_per_file=4)
    stale = lance.dataset(tmp_path)
    ds.delete("id = 1")

    with pytest.raises(CommitConflictError) as exc_info:
        stale.migrate_to_non_reusable_field_ids()
    assert exc_info.value.retryable is True

    stale.checkout_latest()
    stale.migrate_to_non_reusable_field_ids()
    assert stale.version == ds.version + 1


@pytest.mark.parametrize("migrate", [False, True])
def test_migrate_to_non_reusable_field_ids(tmp_path: Path, migrate: bool):
    ds = lance.write_dataset(pa.table({"a": [1, 2, 3]}), tmp_path)
    ds.add_columns({"b": "a * 10"})
    if migrate:
        version = ds.version
        ds.migrate_to_non_reusable_field_ids()
        assert ds.version == version + 1
        # Running it again is a no-op.
        ds.migrate_to_non_reusable_field_ids()
        assert ds.version == version + 1
    ds.drop_columns(["b"])
    ds.add_columns({"c": "a * 7"})

    field_ids = {
        f.name(): f.id() for f in lance.dataset(tmp_path).lance_schema.fields()
    }
    # Without the migration, c takes b's dropped ID.
    assert field_ids == {"a": 0, "c": 2 if migrate else 1}


@pytest.mark.parametrize("enable", [False, True])
@pytest.mark.parametrize(
    "mode,n_jobs",
    [
        pytest.param("create", None, id="serial_create"),
        pytest.param("overwrite", 2, id="parallel_overwrite_create"),
    ],
)
def test_write_dataset_enable_non_reusable_field_ids(
    tmp_path: Path, enable: bool, mode: str, n_jobs: int | None
):
    ds = lance.write_dataset(
        pa.table({"a": [1, 2, 3]}),
        tmp_path,
        mode=mode,
        n_jobs=n_jobs,
        enable_non_reusable_field_ids=enable,
    )
    if n_jobs == 2:
        assert len(ds.get_fragments()) > 1
    ds.add_columns({"b": "a * 10"})
    ds.drop_columns(["b"])
    ds.add_columns({"c": "a * 7"})

    fields = lance.dataset(tmp_path).lance_schema.fields()
    field_ids = {f.name(): f.id() for f in fields}
    # Without the option, c takes b's dropped ID.
    assert field_ids == {"a": 0, "c": 2 if enable else 1}


@pytest.mark.parametrize("enable_table_uuid", [False, True])
def test_implicit_ref_rejects_replaced_checkout(tmp_path: Path, enable_table_uuid):
    path = tmp_path / "table"

    def write(start):
        return lance.write_dataset(
            pa.table({"id": [start, start + 1]}),
            path,
            max_rows_per_file=1,
            enable_table_uuid=enable_table_uuid,
        )

    stale = write(10)
    path.rename(tmp_path / "old")
    current = write(90)
    current.tags.create("release", 1, metadata={"owner": "qa"})
    before = current.tags.get("release")

    with pytest.raises(ValueError, match="snapshot"):
        stale.tags.create("candidate")
    with pytest.raises(ValueError, match="snapshot"):
        stale.tags.update("release")
    with pytest.raises(OSError, match="snapshot"):
        stale.create_branch("child")
    assert current.tags.list() == {"release": before}
    assert "child" not in current.branches.list()

    # Explicit selectors still resolve at the URI.
    stale.tags.create("candidate", 1)
    stale.tags.update("candidate", (None, None))
    child = stale.create_branch("child", "candidate")
    assert child.to_table().equals(current.to_table())


def test_implicit_ref_keeps_checked_out_version(tmp_path: Path):
    uri = str(tmp_path / "table") + "/"
    data = pa.table({"id": [10, 11]})
    held = lance.write_dataset(
        data, uri, max_rows_per_file=1, disable_transaction_file=True
    )
    latest = lance.write_dataset(pa.table({"id": [12]}), uri, mode="append")
    latest.tags.create("release", 2, metadata={"owner": "qa"})
    held.tags.create("candidate", metadata={"checked": "yes"})
    held.tags.update("release")
    assert latest.tags.get_version("candidate") == 1
    assert latest.tags.get("candidate")["metadata"] == {"checked": "yes"}
    assert latest.tags.get_version("release") == 1
    assert latest.tags.get("release")["metadata"] == {"owner": "qa"}
    assert held.create_branch("child").to_table().equals(data)


def test_observed_tag_promotion():
    uri = f"shared-memory://promotion-{uuid.uuid4()}/table"
    ds = lance.write_dataset(pa.table({"value": [1]}), uri)
    peer = lance.write_dataset(pa.table({"value": [2]}), uri, mode="append")
    ds.tags.create("release", 1, metadata={"owner": "test"})
    observed = ds.tags.observe("release")
    assert observed.contents == ds.tags.get("release")
    peer.tags.observe("release").update(2)
    with pytest.raises(ValueError, match="release changed"):
        observed.update(1)
    assert lance.dataset(uri, version="release").to_table().to_pydict() == {
        "value": [1, 2]
    }
    fresh = ds.tags.observe("release")
    fresh.close()
    fresh.close()
    with pytest.raises(ValueError, match="closed"):
        fresh.update(1)

    retirement = ds.tags.observe("release")
    with pytest.raises(NotImplementedError, match="release"):
        retirement.delete()
    with pytest.raises(ValueError, match="closed"):
        retirement.delete()
    assert peer.tags.get_version("release") == 2


def test_observed_tag_deletion_preserves_new_pin(tmp_path):
    ds = lance.write_dataset(pa.table({"id": [1, 2]}), tmp_path, max_rows_per_file=1)
    ds.tags.create("release", 1)
    try:
        old = ds.tags.observe("release")
    except NotImplementedError:
        # The local mount does not support inode coordination.
        assert ds.tags.get_version("release") == 1
        return

    peer = lance.dataset(tmp_path)
    peer.insert(pa.table({"id": [3]}))
    peer.tags.update("release", 2)
    peer.insert(pa.table({"id": [4]}))
    with pytest.raises(ValueError, match="release changed"):
        old.delete()
    with pytest.raises(ValueError, match="closed"):
        old.delete()

    peer.expire_versions(before_version=3, error_if_tagged_old_versions=False)
    assert [v["version"] for v in peer.versions()] == [2, 3]
    assert lance.dataset(tmp_path, version="release").count_rows() == 3
    current = peer.tags.observe("release")
    current.delete()
    with pytest.raises(ValueError, match="closed"):
        current.update(3)
    current.close()
    peer.expire_versions(before_version=3)
    assert [v["version"] for v in peer.versions()] == [3]


def test_observed_tag_publication():
    uri = f"shared-memory://publish-{uuid.uuid4()}/table"
    lance.write_dataset(pa.table({"id": [1, 2]}), uri, max_rows_per_file=1)
    # Branch checkout drops the main URI's trailing directory separator.
    ds = lance.dataset(uri + "/")
    ds.tags.create("prod", 1, metadata={"old": "approval"})
    release = ds.tags.observe("prod")
    stale = ds.tags.observe("prod")
    branch = ds.create_branch("candidate")
    target = lance.write_dataset(pa.table({"id": [3]}), branch, mode="append")
    latest = lance.write_dataset(pa.table({"id": [4]}), target, mode="append")
    assert latest.version == 3
    release.publish(target, metadata={"qa": "passed"})
    record = ds.tags.get("prod")
    assert (record["branch"], record["version"]) == ("candidate", 2)
    assert record["metadata"] == {"qa": "passed"}
    assert lance.dataset(uri, version="prod").to_table()["id"].to_pylist() == [1, 2, 3]
    with pytest.raises(ValueError, match="prod changed"):
        stale.publish(ds, {"qa": "obsolete"})
    with pytest.raises(ValueError, match="closed"):
        release.publish(ds, {})
    other = lance.write_dataset(pa.table({"id": [5]}), uri + "-other")
    with pytest.raises(ValueError, match="different table"):
        ds.tags.observe("prod").publish(other, {})
    unverified = lance.write_dataset(
        pa.table({"id": [6]}), ds, mode="append", disable_transaction_file=True
    )
    with pytest.raises(NotImplementedError, match="transaction and timestamp"):
        ds.tags.observe("prod").publish(unverified, {})
    assert ds.tags.get("prod") == record


def test_tag(tmp_path: Path):
    table = pa.Table.from_pydict({"colA": [1, 2, 3], "colB": [4, 5, 6]})
    base_dir = tmp_path / "test"

    lance.write_dataset(table, base_dir)
    ds = lance.write_dataset(table, base_dir, mode="append")

    assert len(ds.tags.list()) == 0

    with pytest.raises(
        ValueError, match="Ref not found error: tag tag1 does not exist"
    ):
        ds.tags.get("tag1")

    with pytest.raises(ValueError):
        ds.tags.create("tag1", 3)

    with pytest.raises(ValueError):
        ds.tags.delete("tag1")

    ds.tags.create("tag1", 1, metadata={"description": "first tag"})
    tag1_meta = ds.tags.get("tag1")
    assert tag1_meta == ds.tags.list()["tag1"]
    assert tag1_meta["version"] == 1
    assert tag1_meta["branch"] is None
    assert tag1_meta["manifest_size"] > 0
    assert tag1_meta["created_at"] is not None
    assert isinstance(tag1_meta["created_at"], datetime)
    assert tag1_meta["updated_at"] is not None
    assert isinstance(tag1_meta["updated_at"], datetime)
    assert tag1_meta["created_at"] == tag1_meta["updated_at"]
    assert len(ds.tags.list()) == 1
    assert ds.tags.list()["tag1"]["metadata"] == {"description": "first tag"}

    with pytest.raises(ValueError, match="already exists"):
        ds.tags.create("tag1", metadata={"description": "duplicate"})
    assert ds.tags.get("tag1") == tag1_meta

    ds.tags.delete("tag1")

    ds.tags.create("tag1", 1)
    ds.tags.create("tag2", 1)

    assert len(ds.tags.list()) == 2
    assert ds.tags.get("tag1")["metadata"] == {}

    with pytest.raises(OSError):
        ds.checkout_version("tag3")

    assert ds.checkout_version("tag1").version == 1

    ds = lance.dataset(base_dir, "tag1")
    assert ds.version == 1

    with pytest.raises(ValueError):
        lance.dataset(base_dir, "missing-tag")

    # test tag update
    with pytest.raises(
        ValueError, match="Version not found error: version main:3 does not exist"
    ):
        ds.tags.update("tag1", 3)

    with pytest.raises(
        ValueError, match="Ref not found error: tag tag3 does not exist"
    ):
        ds.tags.update("tag3", 1)

    tag1_meta = ds.tags.get("tag1")
    tag1_created_at = tag1_meta["created_at"]
    tag1_updated_at = tag1_meta["updated_at"]
    assert tag1_created_at is not None
    assert tag1_updated_at is not None
    ds.tags.replace_metadata("tag1", {"description": "updated tag"})
    ds = lance.dataset(base_dir, "tag1")
    assert ds.version == 1
    replaced_tag1_meta = ds.tags.get("tag1")
    assert replaced_tag1_meta["metadata"] == {"description": "updated tag"}
    assert replaced_tag1_meta["updated_at"] == tag1_updated_at

    ds.tags.replace_metadata("tag1", {"owner": "ml-team"})
    replaced_again_tag1_meta = ds.tags.get("tag1")
    assert replaced_again_tag1_meta["metadata"] == {"owner": "ml-team"}
    assert replaced_again_tag1_meta["updated_at"] == tag1_updated_at

    ds.tags.update("tag1", 2)
    updated_tag1_meta = ds.tags.get("tag1")
    assert updated_tag1_meta["version"] == 2
    assert updated_tag1_meta["branch"] is None
    assert updated_tag1_meta["created_at"] == tag1_created_at
    assert updated_tag1_meta["updated_at"] is not None
    assert updated_tag1_meta["updated_at"] >= tag1_updated_at
    ds = lance.dataset(base_dir, "tag1")
    assert ds.version == 2
    assert ds.tags.list()["tag1"]["metadata"] == {"owner": "ml-team"}

    ds.tags.replace_metadata("tag1", {})
    ds = lance.dataset(base_dir, "tag1")
    assert ds.version == 2
    assert ds.tags.list()["tag1"]["metadata"] == {}

    ds.tags.update("tag1", 1)
    ds = lance.dataset(base_dir, "tag1")
    assert ds.version == 1
    assert ds.tags.list()["tag1"]["metadata"] == {}

    version = ds.tags.get_version("tag1")
    assert version == 1

    ds.create_branch("branch", "tag1")
    ds.tags.create("tag3", ("branch", None))
    target_tag = ds.tags.get("tag3")
    assert target_tag == ds.tags.list()["tag3"]
    assert ds.checkout_version(("branch", 1)).tags.get("tag3") == target_tag
    assert ds.tags.get_version("tag3") == 1
    assert len(ds.tags.list()) == 3
    assert target_tag is not None
    assert target_tag["version"] == 1
    assert target_tag["branch"] == "branch"

    ds.tags.update("tag3", (None, 2))
    target_tag = ds.tags.get("tag3")
    assert ds.tags.get_version("tag3") == 2
    assert target_tag is not None
    assert target_tag["version"] == 2
    assert target_tag["branch"] is None

    ds.create_branch("branch2", 2)
    ds.tags.update("tag3", ("branch2", 2))
    target_tag = ds.tags.get("tag3")
    assert ds.tags.get_version("tag3") == 2
    assert target_tag is not None
    assert target_tag["version"] == 2
    assert target_tag["branch"] == "branch2"

    ds.tags.delete("tag3")
    assert len(ds.tags.list()) == 2

    with pytest.raises(
        ValueError, match="Ref not found error: tag tag3 does not exist"
    ):
        ds.tags.get("tag3")


@pytest.mark.parametrize("tag", ["", "invalid/tag", ".invalid"])
def test_tag_get_invalid_name(tmp_path: Path, tag: str):
    ds = lance.write_dataset(pa.table({"a": [1]}), tmp_path)

    with pytest.raises(ValueError, match="Ref is invalid"):
        ds.tags.get(tag)


def test_numpy_integer_version_refs(tmp_path: Path):
    # Version numbers often come out of NumPy or pandas as NumPy integers.
    table = pa.table({"a": [1, 2]})
    base_dir = tmp_path / "test"
    lance.write_dataset(table, base_dir)
    ds = lance.write_dataset(table, base_dir, mode="append")
    v1 = np.int64(1)

    assert lance.dataset(base_dir, version=v1).version == 1
    assert ds.checkout_version(v1).version == 1
    ds.tags.create("v1", v1)
    assert ds.tags.get_version("v1") == 1
    ds.tags.update("v1", np.uint32(2))
    assert ds.tags.get_version("v1") == 2
    assert ds.create_branch("branch", v1).count_rows() == 2


@pytest.mark.parametrize("kind", ["tags", "branches"])
def test_reference_page(tmp_path: Path, kind: str):
    ds = lance.write_dataset(pa.table({"id": [1, 2]}), tmp_path, max_rows_per_file=1)
    refs = getattr(ds, kind)
    assert refs.list_page(1) == ({}, None)

    middle = "build/next" if kind == "branches" else "build"
    for name in ("release", middle, "alpha"):
        if kind == "branches":
            ds.create_branch(name, metadata={"owner": name})
        else:
            ds.tags.create(name, 1, metadata={"owner": name})

    expected = refs.list()
    assert refs.list_page(0) == ({}, None)
    first, cursor = refs.list_page(2)
    assert list(first) == ["alpha", middle]
    assert first == {name: expected[name] for name in ("alpha", middle)}
    assert cursor == middle

    # The exclusive boundary survives deletion of the last selected name.
    refs.delete(middle)
    assert refs.list_page(1, start_after=cursor) == (
        {"release": expected["release"]},
        None,
    )
    assert refs.list_page(1, start_after="release") == ({}, None)


@pytest.mark.parametrize("kind", ["tags", "branches"])
def test_reference_page_reads_only_selected_metadata(tmp_path: Path, kind: str):
    ds = lance.write_dataset(pa.table({"id": [1]}), tmp_path)
    if kind == "branches":
        ds.create_branch("alpha")
    else:
        ds.tags.create("alpha", 1)
    refs = getattr(ds, kind)
    (tmp_path / "_refs" / kind / "broken.json").write_text("invalid JSON")

    page, cursor = refs.list_page(1)
    assert page == {"alpha": refs.get("alpha")}
    assert cursor == "alpha"
    with pytest.raises(RuntimeError, match="expected value"):
        refs.list_page(1, start_after=cursor)
    with pytest.raises(RuntimeError, match="expected value"):
        refs.list()


def test_reference_page_preserves_escaped_tag_selector(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"id": [1]}), tmp_path)
    ds.tags.create("α", 1)
    # A historical writer used the raw name beside the escaped object.
    (tmp_path / "_refs" / "tags" / "α.json").write_text(
        '{"version":1,"manifestSize":12}'
    )
    first, cursor = ds.tags.list_page(1)
    assert cursor == "%CE%B1"
    assert first == {cursor: ds.tags.get(cursor)}
    assert first[cursor]["manifest_size"] == 12
    assert ds.tags.list_page(1, start_after=cursor) == ({"α": ds.tags.get("α")}, None)


@pytest.mark.parametrize("kind", ["tags", "branches"])
def test_reference_page_arguments(tmp_path: Path, kind: str):
    ds = lance.write_dataset(pa.table({"id": [1]}), tmp_path)
    refs = getattr(ds, kind)
    with pytest.raises(ValueError, match="limit"):
        refs.list_page(-1)
    with pytest.raises(TypeError):
        refs.list_page(True)
    with pytest.raises(TypeError):
        refs.list_page(1.5)
    with pytest.raises(OverflowError):
        refs.list_page(1 << 100)
    with pytest.raises(TypeError):
        refs.list_page(1, start_after=1)


def test_tag_order(tmp_path: Path):
    table = pa.Table.from_pydict({"colA": [1, 2, 3], "colB": [4, 5, 6]})
    base_dir = tmp_path / "test"

    for i in range(3):
        mode = "append" if i > 0 else "create"
        ds = lance.write_dataset(table, base_dir, mode=mode)

    expected_tags = {"tag3": 3, "tag2": 2, "tag1": 1}
    for name, version in expected_tags.items():
        ds.tags.create(name, version)

    tags_asc = ds.tags.list_ordered(order="asc")
    assert len(tags_asc) == 3
    first_tag = tags_asc[0][1]
    assert first_tag["created_at"] is not None
    assert isinstance(first_tag["created_at"], datetime)
    assert first_tag["updated_at"] is not None
    assert isinstance(first_tag["updated_at"], datetime)
    tag_names_asc = [t[0] for t in tags_asc]
    assert tag_names_asc == sorted(expected_tags.keys()), (
        f"Unexpected ascending order: {tag_names_asc}"
    )

    # Test descending order (default)
    tags_desc = ds.tags.list_ordered(order="desc")
    assert len(tags_desc) == 3
    tag_names_desc = [t[0] for t in tags_desc]
    assert tag_names_desc == list(expected_tags.keys()), (
        f"Unexpected descending order: {tag_names_desc}"
    )

    # Test without parameter (should default to descending)
    tags_default = ds.tags.list_ordered()
    assert tags_default == tags_desc, "Default order should match descending order"


def test_sample(tmp_path: Path):
    table1 = pa.Table.from_pydict({"x": [0, 10, 20, 30, 40, 50], "y": range(6)})
    base_dir = tmp_path / "test"
    lance.write_dataset(table1, base_dir)

    dataset = lance.dataset(base_dir)
    sampled = dataset.sample(3)

    assert sampled.num_rows == 3
    assert sampled.num_columns == 2

    sampled = dataset.sample(4, columns=["x"])

    assert sampled.num_rows == 4
    assert sampled.num_columns == 1

    for row in sampled.column(0).chunk(0):
        assert row.as_py() % 10 == 0


def test_take(tmp_path: Path):
    table1 = pa.Table.from_pylist([{"a": 1, "b": 2}, {"a": 10, "b": 20}])
    base_dir = tmp_path / "test"
    lance.write_dataset(table1, base_dir)

    dataset = lance.dataset(base_dir)
    table2 = dataset.take([0, 1])

    assert isinstance(table2, pa.Table)
    assert table2 == table1


def test_take_numpy_positions(tmp_path: Path):
    table = pa.table({"a": range(5)})
    ds = lance.write_dataset(table, tmp_path)
    positions = np.tile(np.array([4, 3, 0, 3], dtype=np.int32), 512)
    for offsets in [positions[1:], positions[::-1], positions.astype(">i4")]:
        assert ds.take(offsets) == table.take(offsets.tolist())

    class CustomPositions(np.ndarray):
        def __iter__(self):
            return iter([1, 2])

    assert ds.take(positions.view(CustomPositions)) == table.take([1, 2])
    # Stable IDs are disabled and the table has one fragment.
    expected = table.take(positions.tolist())
    assert ds.take_row_ids(positions) == expected
    assert ds.take_row_addrs(positions.astype(np.uint64)) == expected


class _RowIdList(list):
    # A list's contents are its row ids, whatever its other attributes are.
    chunks = [pa.array([0], pa.uint64())]
    __arrow_c_array__ = None

    @property
    def __class__(self):
        raise RuntimeError("row id list's __class__ was read")


class _IntWithOtherIndex(int):
    # Python's integer conversion reads an int subclass's own value.
    def __index__(self):
        return -99


class _FloatIndex:
    def __index__(self):
        return -0.5


class _ReadOnceIndex:
    # The error names the value read during conversion, without reading it again.
    def __init__(self):
        self.reads = 0

    def __index__(self):
        self.reads += 1
        if self.reads > 1:
            raise RuntimeError("row id read again")
        return -3


class _IntegerExtensionType(pa.ExtensionType):
    # Integer storage under an extension type holds values that are not row ids.
    def __init__(self):
        super().__init__(pa.int64(), "lance.test.integer")

    def __arrow_ext_serialize__(self):
        return b""

    @classmethod
    def __arrow_ext_deserialize__(cls, storage_type, serialized):
        return cls()


class _RowIdScalar(pa.ExtensionScalar):
    # A null converts too, so only its validity marks it as null.
    def __index__(self):
        return self.value.as_py() + 1 if self.is_valid else 0


class _RowIdExtensionType(_IntegerExtensionType):
    # The scalars, not the storage, hold the row ids.
    def __arrow_ext_scalar_class__(self):
        return _RowIdScalar


def _extension_array():
    return pa.ExtensionArray.from_storage(
        _IntegerExtensionType(), pa.array([1, 0], pa.int64())
    )


def _row_id_extension_array(row_ids):
    storage = pc.subtract(row_ids.cast(pa.int64()), 1)
    return pa.ExtensionArray.from_storage(_RowIdExtensionType(), storage)


@pytest.mark.parametrize("enable_stable_row_ids", [False, True])
@pytest.mark.parametrize(
    "to_input",
    [
        pytest.param(lambda ids: ids.to_pylist(), id="list"),
        pytest.param(lambda ids: _RowIdList(ids.to_pylist()), id="list_subclass"),
        pytest.param(lambda ids: ids.to_numpy(), id="numpy_array"),
        pytest.param(lambda ids: ids, id="uint64_array"),
        pytest.param(lambda ids: ids.cast(pa.int64()), id="int64_array"),
        pytest.param(lambda ids: pa.chunked_array([ids]), id="single_chunk"),
        pytest.param(_row_id_extension_array, id="extension_array"),
        pytest.param(
            lambda ids: pa.chunked_array([_row_id_extension_array(ids)]),
            id="extension_chunked_array",
        ),
        # One chunk per ID, so an empty input has no chunks at all.
        pytest.param(
            lambda ids: pa.chunked_array(
                [ids[i : i + 1] for i in range(len(ids))], ids.type
            ),
            id="multi_chunk",
        ),
    ],
)
@pytest.mark.parametrize("columns", [None, ["b"], {"doubled": "a * 2"}])
def test_take_row_ids(tmp_path: Path, enable_stable_row_ids, to_input, columns):
    table = pa.table({"a": range(6), "b": ["a", "b", "c", "d", "e", "f"]})
    ds = lance.write_dataset(
        table,
        tmp_path,
        max_rows_per_file=2,
        enable_stable_row_ids=enable_stable_row_ids,
    )
    indices = [4, 0, 4, 2]
    row_ids = ds.to_table(columns=[], with_row_id=True)["_rowid"].combine_chunks()
    row_ids = row_ids.take(indices)

    expected = table.take(indices)
    if columns == ["b"]:
        expected = expected.select(["b"])
    elif isinstance(columns, dict):
        expected = pa.table({"doubled": [8, 0, 8, 4]})

    assert ds.take_row_ids(to_input(row_ids), columns=columns) == expected
    assert ds._take_rows(to_input(row_ids), columns=columns) == expected

    # `_take_rows` still works with an override that predates the policy.
    class ExistingDataset(lance.LanceDataset):
        def take_row_ids(self, row_ids, columns=None, *, ignore_deletions=False):
            return super().take_row_ids(
                row_ids, columns=columns, ignore_deletions=ignore_deletions
            )

    existing = ExistingDataset(tmp_path)
    assert existing._take_rows(to_input(row_ids), columns=columns) == expected
    # Live IDs across fragments, with duplicates, need no strict exception.
    strict = ds.take_row_ids(
        to_input(row_ids), columns=columns, missing_row_policy="error"
    )
    assert strict == expected
    # PyArrow infers the null type for the last two empty inputs.
    for empty in (to_input(row_ids[:0]), pa.array([]), pa.chunked_array([[]])):
        assert ds.take_row_ids(empty, columns=columns) == expected.slice(0, 0)


@pytest.mark.parametrize("enable_stable_row_ids", [False, True])
@pytest.mark.parametrize(
    "to_input",
    [
        pytest.param(lambda arr: arr.to_pylist(), id="list"),
        pytest.param(lambda arr: arr, id="array"),
        pytest.param(
            lambda arr: pa.chunked_array([arr[:2], arr[2:]]), id="chunked_array"
        ),
    ],
)
@pytest.mark.parametrize("columns", [None, ["b"], {"doubled": "a * 2"}])
def test_take_row_addrs(tmp_path: Path, enable_stable_row_ids, to_input, columns):
    table = pa.table({"a": range(6), "b": ["a", "b", "c", "d", "e", "f"]})
    ds = lance.write_dataset(
        table,
        tmp_path,
        max_rows_per_file=2,
        enable_stable_row_ids=enable_stable_row_ids,
    )
    if enable_stable_row_ids:
        # Delete and compact so stable `_rowid` diverges from physical `_rowaddr`.
        ds.delete("a = 1")
        ds.optimize.compact_files()
        ds = lance.dataset(tmp_path)

    full = ds.to_table(with_row_id=True, with_row_address=True)
    if enable_stable_row_ids:
        assert full["_rowid"].to_pylist() != full["_rowaddr"].to_pylist()

    indices = [4, 0, 4, 2]
    row_addrs = full["_rowaddr"].combine_chunks().take(indices)
    expected = full.select(["a", "b"]).take(indices)
    if columns == ["b"]:
        expected = expected.select(["b"])
    elif isinstance(columns, dict):
        expected = pa.table({"doubled": [v * 2 for v in expected["a"].to_pylist()]})

    assert ds.take_row_addrs(to_input(row_addrs), columns=columns) == expected
    assert (
        ds.take_row_addrs(
            to_input(row_addrs), columns=columns, missing_row_policy="error"
        )
        == expected
    )
    for empty in (to_input(row_addrs[:0]), pa.array([]), pa.chunked_array([[]])):
        assert ds.take_row_addrs(empty, columns=columns) == expected.slice(0, 0)


def test_take_row_addrs_deleted_and_missing(tmp_path: Path):
    table = pa.table({"a": range(4), "b": ["a", "b", "c", "d"]})
    ds = lance.write_dataset(
        table, tmp_path, max_rows_per_file=2, enable_stable_row_ids=True
    )
    addrs = (
        ds.to_table(columns=[], with_row_address=True)["_rowaddr"]
        .combine_chunks()
        .to_pylist()
    )
    ds.delete("a = 1")
    ds = lance.dataset(tmp_path)

    # Deleted row address is omitted under default "ignore" policy.
    assert ds.take_row_addrs([addrs[0], addrs[1], addrs[2]], columns=["a"]) == pa.table(
        {"a": [0, 2]}
    )
    # Strict policy raises ValueError on deleted row address.
    with pytest.raises(ValueError):
        ds.take_row_addrs(
            [addrs[0], addrs[1], addrs[2]], columns=["a"], missing_row_policy="error"
        )
    # ignore_deletions=True reads the physical slot directly, and cannot be
    # combined with missing_row_policy="error".
    assert ds.take_row_addrs(
        [addrs[0], addrs[1], addrs[2]], columns=["a"], ignore_deletions=True
    ) == pa.table({"a": [0, 1, 2]})
    with pytest.raises(ValueError, match="ignore_deletions"):
        ds.take_row_addrs(
            [addrs[0], addrs[2]],
            columns=["a"],
            ignore_deletions=True,
            missing_row_policy="error",
        )

    # System column projections (`_rowid`, `_rowaddr`, `_rowoffset`) work on live rows.
    sys_cols = ds.take_row_addrs(
        [addrs[0], addrs[2]], columns=["a", "_rowid", "_rowaddr", "_rowoffset"]
    )
    assert sys_cols["a"].to_pylist() == [0, 2]
    assert sys_cols["_rowaddr"].to_pylist() == [addrs[0], addrs[2]]
    assert sys_cols["_rowoffset"].to_pylist() == [0, 1]
    sys_sql = ds.take_row_addrs(
        [addrs[0], addrs[2]],
        columns={"addr": "_rowaddr", "offset": "_rowoffset"},
    )
    assert sys_sql["addr"].to_pylist() == [addrs[0], addrs[2]]
    assert sys_sql["offset"].to_pylist() == [0, 1]

    # Deleted row with `_rowoffset` raises OSError (ignore) or ValueError (error).
    with pytest.raises(OSError):
        ds.take_row_addrs([addrs[0], addrs[1]], columns=["a", "_rowoffset"])
    with pytest.raises(ValueError):
        ds.take_row_addrs(
            [addrs[0], addrs[1]],
            columns=["a", "_rowoffset"],
            missing_row_policy="error",
        )

    # Unknown fragment and out-of-range offset in an existing fragment both
    # raise OSError (ignore) or ValueError (error).
    unknown_fragment_addr = (99 << 32) | 0
    out_of_range_offset_addr = addrs[0] + 100
    for bad_addr in (unknown_fragment_addr, out_of_range_offset_addr):
        with pytest.raises(OSError):
            ds.take_row_addrs([bad_addr], columns=["a"])
        with pytest.raises(ValueError):
            ds.take_row_addrs([bad_addr], columns=["a"], missing_row_policy="error")

    # Invalid policy and invalid input types.
    with pytest.raises(ValueError, match="missing_row_policy"):
        ds.take_row_addrs([addrs[0]], missing_row_policy="invalid")
    with pytest.raises(TypeError):
        ds.take_row_addrs([addrs[0], None])
    with pytest.raises(OverflowError):
        ds.take_row_addrs([-1])


@pytest.mark.parametrize(
    ("row_ids", "error", "message"),
    [
        pytest.param([0, None], TypeError, "position 1 is null", id="null_in_list"),
        pytest.param(
            [0, pa.scalar(None, pa.uint64())],
            TypeError,
            "position 1 is null",
            id="null_scalar_in_list",
        ),
        pytest.param(
            pa.array([0, None], pa.uint64()),
            TypeError,
            "position 1 is null",
            id="null_in_array",
        ),
        pytest.param(
            pa.chunked_array([[0], [1, None]], pa.uint64()),
            TypeError,
            "position 2 is null",
            id="null_in_chunked_array",
        ),
        # PyArrow infers the null type for all-null input.
        pytest.param(
            pa.array([None]), TypeError, "position 0 is null", id="null_only_array"
        ),
        pytest.param(
            pa.chunked_array([[None]]),
            TypeError,
            "position 0 is null",
            id="null_only_chunked_array",
        ),
        pytest.param(
            _row_id_extension_array(pa.array([1, None])),
            TypeError,
            "position 1 is null",
            id="null_in_extension_array",
        ),
        pytest.param(
            pa.chunked_array(
                [_row_id_extension_array(pa.array(ids)) for ids in ([1], [1, None])]
            ),
            TypeError,
            "position 2 is null",
            id="null_in_extension_chunked_array",
        ),
        pytest.param(
            [0, _row_id_extension_array(pa.array([None], pa.int64()))[0]],
            TypeError,
            "position 1 is null",
            id="null_extension_scalar_in_list",
        ),
        pytest.param([0, -3], OverflowError, "position 1 is -3", id="negative_in_list"),
        pytest.param(
            np.array([0, -3] * 512),
            OverflowError,
            "position 1 is -3",
            id="negative_in_numpy",
        ),
        pytest.param(
            [0, _IntWithOtherIndex(-3)],
            OverflowError,
            "position 1 is -3",
            id="negative_int_subclass_in_list",
        ),
        pytest.param(
            [0, _ReadOnceIndex()],
            OverflowError,
            "position 1 is -3",
            id="negative_read_once_in_list",
        ),
        pytest.param(
            pa.array([0, -3]), OverflowError, "position 1 is -3", id="negative_in_array"
        ),
        pytest.param(
            pa.chunked_array([[0], [1, -3]]),
            OverflowError,
            "position 2 is -3",
            id="negative_in_chunked_array",
        ),
    ],
)
def test_take_row_ids_rejects_null_and_negative(
    tmp_path: Path, row_ids, error, message
):
    ds = lance.write_dataset(pa.table({"a": range(3)}), tmp_path)
    with pytest.raises(error, match=message):
        ds.take_row_ids(row_ids)


@pytest.mark.parametrize(
    ("make_row_ids", "message"),
    [
        pytest.param(lambda: {1: "payload"}, "Sequence", id="dict"),
        pytest.param(lambda: [0, _FloatIndex()], "non-int", id="float_index_in_list"),
        pytest.param(_extension_array, "ExtensionScalar", id="extension_array"),
        pytest.param(
            lambda: pa.chunked_array([_extension_array()]),
            "ExtensionScalar",
            id="extension_chunked_array",
        ),
    ],
)
def test_take_row_ids_rejects_non_integer_input(tmp_path: Path, make_row_ids, message):
    ds = lance.write_dataset(pa.table({"a": range(3)}), tmp_path)
    with pytest.raises(TypeError, match=message):
        ds.take_row_ids(make_row_ids())


def test_take_row_ids_negative_arrow_scalar(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"a": range(3)}), tmp_path)
    row_ids = [0, pa.scalar(-3, pa.int64())]
    # PyArrow integer scalars gained `__index__` after PyArrow 14.
    if hasattr(pa.Int64Scalar, "__index__"):
        with pytest.raises(OverflowError, match="position 1 is -3"):
            ds.take_row_ids(row_ids)
    else:
        with pytest.raises(TypeError, match="cannot be interpreted as an integer"):
            ds.take_row_ids(row_ids)


def test_take_with_io_parallelism(tmp_path: Path):
    table = pa.table({"a": range(8), "b": [str(i) for i in range(8)]})
    dataset = lance.write_dataset(table, tmp_path, max_rows_per_file=1)
    indices = [7, 0, 4, 2]

    expected = dataset.take(indices)
    assert dataset.take(indices, io_parallelism=None) == expected
    assert dataset.take(indices, io_parallelism=1) == expected
    assert dataset.take(indices, io_parallelism=np.int64(1)) == expected

    for invalid in (0, -1):
        with pytest.raises(ValueError, match="io_parallelism must be greater than 0"):
            dataset.take(indices, io_parallelism=invalid)

    for invalid in (True, False, 0.0, -1.5):
        with pytest.raises(TypeError, match="io_parallelism must be an integer"):
            dataset.take(indices, io_parallelism=invalid)


@pytest.mark.parametrize("max_rows_per_file", [1, 2])
def test_take_literal_column_names(tmp_path: Path, max_rows_per_file):
    table = pa.table(
        {
            "a": pa.array([1, 2], type=pa.int64()),
            "`a`": pa.array([10, 20], type=pa.int32()),
            "a`b": pa.array(["x", "y"], type=pa.string()),
            "`_rowaddr`": pa.array([100, 200], type=pa.int32()),
        }
    )
    dataset = lance.write_dataset(
        table, tmp_path, max_rows_per_file=max_rows_per_file, max_rows_per_group=1
    )
    assert dataset.schema == table.schema
    for indices in ([0], [1, 0, 1]):
        actual = dataset.take(indices)
        assert actual.schema == table.schema
        assert actual.equals(table.take(indices))


@pytest.mark.parametrize("columns", [["a", "nope"], ["s.nope"], ["a.b"]])
def test_take_unknown_column(tmp_path: Path, columns):
    table = pa.table({"a": [1, 10], "s": pa.array([{"x": 2}, {"x": 20}])})
    dataset = lance.write_dataset(table, tmp_path)
    with pytest.raises(ValueError, match="not found"):
        dataset.take([0], columns=columns)
    with pytest.raises(ValueError, match="not found"):
        dataset.take_row_ids([0], columns=columns)


@pytest.mark.parametrize("data_storage_version", ["legacy", "stable"])
def test_slice(tmp_path: Path, data_storage_version: str):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"
    lance.write_dataset(
        table, base_dir, data_storage_version=data_storage_version, max_rows_per_file=10
    )
    dataset = lance.dataset(base_dir)

    # Equivalent to take(range(start, end))
    assert dataset.slice(10, 20) == dataset.take(list(range(10, 20)))

    # Basic range within a single fragment
    assert dataset.slice(5, 8) == table.slice(5, 3)

    # Range spanning multiple fragments
    assert dataset.slice(5, 25) == table.slice(5, 20)

    # Skipping entire fragments
    assert dataset.slice(50, 75) == table.slice(50, 25)

    # Full dataset
    assert dataset.slice(0, 100) == table.slice(0, 100)

    # Empty range (start == end)
    assert dataset.slice(10, 10) == table.slice(10, 0)

    # Range extending past the end of the dataset
    assert dataset.slice(90, 1000) == table.slice(90, 10)

    # Range entirely past the end of the dataset
    assert dataset.slice(100, 110) == table.slice(100, 0)

    # With column projection
    assert dataset.slice(10, 20, columns=["a"]) == table.select(["a"]).slice(10, 10)

    # Invalid start
    with pytest.raises(ValueError, match="start must be non-negative"):
        dataset.slice(-1, 10)

    # end < start
    with pytest.raises(ValueError, match="must be >= start"):
        dataset.slice(10, 5)


def test_take_rowid_rowaddr(tmp_path: Path):
    sample_size = 10
    table1 = pa.table({"a": range(1000), "b": range(1000)})
    base_dir = tmp_path / "test_take_rowid_rowaddr"
    lance.write_dataset(
        table1, base_dir, enable_stable_row_ids=False, max_rows_per_file=50
    )
    dataset = lance.dataset(base_dir)
    total_rows = len(dataset)
    sampled_indices = random.sample(range(total_rows), min(sample_size, total_rows))

    sample_dataset = dataset.take(sampled_indices, columns=["_rowid"])
    assert sample_dataset.num_rows == 10
    assert sample_dataset.num_columns == 1

    sample_dataset = dataset.take(sampled_indices, columns=["_rowid", "_rowid"])
    assert sample_dataset.num_rows == 10
    assert sample_dataset.num_columns == 2

    sample_dataset = dataset.take([1, 2, 3, 4, 5, 6, 7, 8, 9, 100], columns=["_rowid"])
    assert sample_dataset.num_rows == 10
    assert sample_dataset.num_columns == 1

    sample_dataset = dataset.take(sampled_indices, columns=["_rowaddr"])
    assert sample_dataset.num_rows == 10
    assert sample_dataset.num_columns == 1

    sample_dataset = dataset.take(
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 100], columns=["_rowaddr"]
    )
    assert sample_dataset.num_rows == 10
    assert sample_dataset.num_columns == 1

    sample_dataset = dataset.take(sampled_indices, columns=["_rowaddr", "_rowid"])
    assert sample_dataset.num_rows == 10
    assert sample_dataset.num_columns == 2

    sample_dataset = dataset.take(
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 100], columns=["_rowaddr", "_rowid"]
    )
    assert sample_dataset.num_rows == 10
    assert sample_dataset.num_columns == 2

    sample_dataset = dataset.take(sampled_indices, columns=["_rowid", "_rowaddr"])
    assert sample_dataset.num_rows == 10
    assert sample_dataset.num_columns == 2

    sample_dataset = dataset.take(
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 100], columns=["_rowid", "_rowaddr"]
    )
    assert sample_dataset.num_rows == 10
    assert sample_dataset.num_columns == 2

    sample_dataset = dataset.take(sampled_indices, columns=["a", "_rowid", "_rowaddr"])
    assert sample_dataset.num_rows == 10
    assert sample_dataset.num_columns == 3

    sample_dataset = dataset.take(
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 100], columns=["a", "_rowid", "_rowaddr"]
    )
    assert sample_dataset.num_rows == 10
    assert sample_dataset.num_columns == 3

    sample_dataset = dataset.take(sampled_indices, columns=["_rowid", "_rowaddr", "b"])
    assert sample_dataset.num_rows == 10
    assert sample_dataset.num_columns == 3

    sample_dataset = dataset.take(
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 100], columns=["_rowid", "_rowaddr", "b"]
    )
    assert sample_dataset.num_rows == 10
    assert sample_dataset.num_columns == 3

    sample_dataset = dataset.take(sampled_indices, columns=["a", "b"])
    assert sample_dataset.num_rows == 10
    assert sample_dataset.num_columns == 2

    sample_dataset = dataset.take([1, 2, 3, 4, 5, 6, 7, 8, 9, 100], columns=["a", "b"])
    assert sample_dataset.num_rows == 10
    assert sample_dataset.num_columns == 2


@pytest.mark.parametrize(
    "column_name",
    [
        "_rowid",
        "_rowaddr",
        "_rowoffset",
        "_row_created_at_version",
        "_row_last_updated_at_version",
    ],
)
def test_take_system_columns_values(tmp_path: Path, column_name: str):
    """Test that system columns return correct values in take."""
    table = pa.table({"a": range(100), "b": range(100, 200)})
    base_dir = tmp_path / "test_take_system_columns_values"
    # Use max_rows_per_file to create multiple fragments
    lance.write_dataset(
        table,
        base_dir,
        max_rows_per_file=25,
        enable_stable_row_ids=column_name
        in ("_row_created_at_version", "_row_last_updated_at_version"),
    )
    dataset = lance.dataset(base_dir)

    indices = [0, 5, 10, 50, 99]
    result = dataset.take(indices, columns=[column_name, "a"])
    assert result.num_rows == len(indices)
    assert result.schema.names == [column_name, "a"]

    col_values = result.column(column_name).to_pylist()
    a_values = result.column("a").to_pylist()

    # Verify column type is UInt64
    assert result.column(column_name).type == pa.uint64()

    # Verify data column values
    assert a_values == indices

    # Verify system column values based on column type
    if column_name == "_rowid":
        # Without stable row IDs, _rowid equals _rowaddr (not the index).
        # Row address = (fragment_id << 32) | row_offset_within_fragment
        # With max_rows_per_file=25: frag0=0-24, frag1=25-49, frag2=50-74, frag3=75-99
        expected_rowids = [
            (0 << 32) | 0,  # index 0: fragment 0, offset 0
            (0 << 32) | 5,  # index 5: fragment 0, offset 5
            (0 << 32) | 10,  # index 10: fragment 0, offset 10
            (2 << 32) | 0,  # index 50: fragment 2, offset 0
            (3 << 32) | 24,  # index 99: fragment 3, offset 24
        ]
        assert col_values == expected_rowids
    elif column_name in ("_row_created_at_version", "_row_last_updated_at_version"):
        # All rows created/updated at version 1
        assert col_values == [1] * len(indices)
    # _rowaddr and _rowoffset values depend on fragment layout


def test_take_system_columns_column_ordering(tmp_path: Path):
    """Test that column ordering is preserved when using system columns."""
    table = pa.table({"a": range(50), "b": range(50, 100)})
    base_dir = tmp_path / "test_take_column_ordering"
    lance.write_dataset(table, base_dir, enable_stable_row_ids=True)
    dataset = lance.dataset(base_dir)

    indices = [0, 1, 2]

    # Test different orderings with all system columns
    result = dataset.take(indices, columns=["_rowid", "a", "_rowaddr"])
    assert result.schema.names == ["_rowid", "a", "_rowaddr"]

    result = dataset.take(indices, columns=["a", "_rowaddr", "_rowid"])
    assert result.schema.names == ["a", "_rowaddr", "_rowid"]

    result = dataset.take(indices, columns=["_rowaddr", "_rowid", "b", "a"])
    assert result.schema.names == ["_rowaddr", "_rowid", "b", "a"]

    # Test with version columns
    result = dataset.take(
        indices,
        columns=[
            "_row_created_at_version",
            "a",
            "_row_last_updated_at_version",
            "_rowid",
        ],
    )
    assert result.schema.names == [
        "_row_created_at_version",
        "a",
        "_row_last_updated_at_version",
        "_rowid",
    ]

    # Test with all system columns in mixed order
    result = dataset.take(
        indices,
        columns=[
            "_rowoffset",
            "_row_last_updated_at_version",
            "b",
            "_rowaddr",
            "_row_created_at_version",
            "a",
            "_rowid",
        ],
    )
    assert result.schema.names == [
        "_rowoffset",
        "_row_last_updated_at_version",
        "b",
        "_rowaddr",
        "_row_created_at_version",
        "a",
        "_rowid",
    ]


def test_take_version_system_columns(tmp_path: Path):
    """Test _row_created_at_version and _row_last_updated_at_version columns."""
    table = pa.table({"a": range(50)})
    base_dir = tmp_path / "test_take_version_columns"
    lance.write_dataset(table, base_dir, enable_stable_row_ids=True)
    dataset = lance.dataset(base_dir)

    # Initial version is 1
    initial_version = dataset.version

    indices = [0, 10, 25]
    result = dataset.take(
        indices,
        columns=["a", "_row_created_at_version", "_row_last_updated_at_version"],
    )

    assert result.num_rows == 3
    created_at = result.column("_row_created_at_version").to_pylist()
    updated_at = result.column("_row_last_updated_at_version").to_pylist()

    # All rows were created and last updated at the initial version
    assert created_at == [initial_version] * 3
    assert updated_at == [initial_version] * 3

    # Now update some rows by overwriting
    table2 = pa.table({"a": range(50, 100)})
    lance.write_dataset(table2, base_dir, mode="append")
    dataset = lance.dataset(base_dir)

    # New rows should have version 2
    result = dataset.take([50, 60], columns=["_row_created_at_version"])
    created_at = result.column("_row_created_at_version").to_pylist()
    assert created_at == [dataset.version] * 2


@pytest.mark.parametrize(
    "indices",
    [
        [],
        [1, 1],
        [1, 1, 20, 20, 21],
        [21, 0, 21, 1, 0],
        pytest.param(pa.array([3, 21, 0, 21], pa.uint64()).slice(1), id="arrow_slice"),
        pytest.param(
            pa.chunked_array([[21, 0], [], [21]], pa.int32()), id="arrow_chunks"
        ),
    ],
)
def test_take_duplicate_index(tmp_path: Path, indices):
    table = pa.table({"x": range(24)})
    dataset = lance.write_dataset(
        table, tmp_path, max_rows_per_group=3, max_rows_per_file=9
    )
    expected = table.take(indices) if len(indices) else table.slice(0, 0)

    assert dataset.take(indices) == expected


@pytest.mark.parametrize("indices", [[23], [0, 23], [30, 1]])
def test_take_index_out_of_bounds(tmp_path: Path, indices: List[int]):
    table = pa.table({"x": range(24)})
    dataset = lance.write_dataset(table, tmp_path, max_rows_per_file=9)
    dataset.delete("x = 0")

    out_of_bounds = max(indices)
    with pytest.raises(
        OSError,
        match=f"take index {out_of_bounds} is out of bounds for a table with 23 rows",
    ):
        dataset.take(indices)


@pytest.mark.parametrize(
    "indices",
    [
        [0, -1],
        [np.int64(0), np.int64(-1)],
        np.array([2, -3]),
        pa.array([1, -2], pa.int64()),
        pa.chunked_array([[0], [-1]]),
    ],
)
def test_take_negative_indices(tmp_path: Path, indices):
    dataset = lance.write_dataset(pa.table({"x": range(5)}), tmp_path)
    fragment = dataset.get_fragments()[0]

    match = "indices must be non-negative integers"
    with pytest.raises(ValueError, match=match):
        dataset.take(indices)
    with pytest.raises(ValueError, match=match):
        fragment.take(indices)


@pytest.mark.parametrize(
    "indices",
    [
        [0, None],
        pa.array([1, None], pa.int64()),
        pa.array([None], pa.uint64()),
        pa.chunked_array([[0], [None]], pa.int64()),
    ],
)
def test_take_null_indices(tmp_path: Path, indices):
    dataset = lance.write_dataset(pa.table({"x": range(5)}), tmp_path)
    fragment = dataset.get_fragments()[0]

    match = "indices must not contain nulls"
    with pytest.raises(ValueError, match=match):
        dataset.take(indices)
    with pytest.raises(ValueError, match=match):
        fragment.take(indices)


def test_take_with_columns(tmp_path: Path):
    table1 = pa.Table.from_pylist([{"a": 1, "b": 2}, {"a": 10, "b": 20}])
    base_dir = tmp_path / "test"
    lance.write_dataset(table1, base_dir)

    dataset = lance.dataset(base_dir)
    table2 = dataset.take([0], columns=["b"])

    assert table2 == pa.Table.from_pylist([{"b": 2}])


def test_take_with_projection(tmp_path: Path):
    table1 = pa.Table.from_pylist([{"a": 1, "b": "x"}, {"a": 2, "b": "y"}])
    base_dir = tmp_path / "test"
    lance.write_dataset(table1, base_dir)

    dataset = lance.dataset(base_dir)
    table2 = dataset.take([0], columns={"a2": "a*2", "bup": "UPPER(b)"})

    assert table2 == pa.Table.from_pylist([{"a2": 2, "bup": "X"}])

    table3 = dataset.take_row_ids([0], columns={"a2": "a*2", "bup": "UPPER(b)"})
    assert table3 == table2


def test_take_with_json_column(tmp_path: Path):
    """Test that take/take_rows return JSON columns in Arrow JSON format (Utf8).

    Previously, take would return lance.json (LargeBinary) instead of
    arrow.json (Utf8), which is the user-facing format.
    """
    json_type = pa.json_()
    data = pa.table(
        {
            "id": pa.array(range(10), type=pa.int64()),
            "meta": pa.array(
                [f'{{"val":{i}}}' for i in range(10)],
                type=json_type,
            ),
        }
    )
    base_dir = tmp_path / "test_take_json"
    lance.write_dataset(data, base_dir)
    dataset = lance.dataset(base_dir)

    # Dataset.take should return arrow.json type
    result = dataset.take([2, 5, 8])
    meta_field = result.schema.field("meta")
    assert meta_field.type == pa.utf8() or meta_field.type == pa.json_(), (
        f"Expected arrow.json (Utf8), got {meta_field.type}"
    )
    metas = result.column("meta").to_pylist()
    assert metas[0] == '{"val":2}'
    assert metas[1] == '{"val":5}'
    assert metas[2] == '{"val":8}'

    # Dataset.take_row_ids should also return arrow.json type
    result = dataset.take_row_ids([0, 3, 9])
    meta_field = result.schema.field("meta")
    assert meta_field.type == pa.utf8() or meta_field.type == pa.json_(), (
        f"Expected arrow.json (Utf8), got {meta_field.type}"
    )
    metas = result.column("meta").to_pylist()
    assert metas[0] == '{"val":0}'
    assert metas[1] == '{"val":3}'
    assert metas[2] == '{"val":9}'


def test_filter(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"
    lance.write_dataset(table, base_dir)

    dataset = lance.dataset(base_dir)
    actual_tab = dataset.to_table(columns=["a"], filter=(pa.compute.field("b") > 50))
    assert actual_tab == pa.Table.from_pydict({"a": range(51, 100)})


def test_filter_meta_columns(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"
    ds = lance.write_dataset(table, base_dir)

    rowids = ds.to_table(with_row_id=True, columns=[])
    some_row_id = random.sample(rowids.column(0).to_pylist(), 1)[0]
    filtered = ds.to_table(filter=f"_rowid = {some_row_id}", with_row_id=True)

    assert len(filtered) == 1

    rowaddrs = ds.to_table(with_row_address=True, columns=[])
    some_row_addr = random.sample(rowaddrs.column(0).to_pylist(), 1)[0]
    filtered = ds.to_table(filter=f"_rowaddr = {some_row_addr}", with_row_address=True)

    assert len(filtered) == 1


@pytest.mark.parametrize("data_storage_version", ["legacy", "stable"])
def test_limit_offset(tmp_path: Path, data_storage_version: str):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"
    lance.write_dataset(
        table, base_dir, data_storage_version=data_storage_version, max_rows_per_file=10
    )
    dataset = lance.dataset(base_dir)

    # test just limit
    assert dataset.to_table(limit=10) == table.slice(0, 10)
    assert dataset.to_table(limit=100) == table.slice(0, 100)

    # test just offset
    assert dataset.to_table(offset=0) == table.slice(0, 100)
    assert dataset.to_table(offset=10) == table.slice(10, 90)

    # test both
    assert dataset.to_table(offset=10, limit=10) == table.slice(10, 10)

    # Slicing in the middle of fragments
    assert dataset.to_table(offset=5, limit=20) == table.slice(5, 20)

    # Slicing within a single fragment
    assert dataset.to_table(offset=5, limit=3) == table.slice(5, 3)

    # Skipping entire fragments
    assert dataset.to_table(offset=50, limit=25) == table.slice(50, 25)

    # Limit past the end
    assert dataset.to_table(limit=101) == table.slice(0, 100)

    # Limit with offset past the end
    assert dataset.to_table(offset=50, limit=51) == table.slice(50, 50)

    # Offset past the end
    assert dataset.to_table(offset=100) == table.slice(100, 0)  # Empty table
    assert dataset.to_table(offset=101) == table.slice(100, 0)  # Empty table

    # Offset with limit past the end
    assert dataset.to_table(offset=100, limit=1) == table.slice(100, 0)  # Empty table
    assert dataset.to_table(offset=101, limit=1) == table.slice(100, 0)  # Empty table

    # Invalid limit / offset
    with pytest.raises(ValueError, match="Offset must be non-negative"):
        assert dataset.to_table(offset=-1, limit=10) == table.slice(50, 50)
    with pytest.raises(ValueError, match="Limit must be non-negative"):
        assert dataset.to_table(offset=10, limit=-1) == table.slice(50, 50)

    full_ds_version = dataset.version
    dataset.delete("a % 2 = 0")
    filt_table = table.filter((pa.compute.bit_wise_and(pa.compute.field("a"), 1)) != 0)
    assert (
        dataset.to_table(offset=10).combine_chunks()
        == filt_table.slice(10).combine_chunks()
    )

    dataset = dataset.checkout_version(full_ds_version)
    dataset.restore()
    dataset.delete("a > 2 AND a < 7")
    filt_table = table.slice(7, 1)

    assert dataset.to_table(offset=3, limit=1) == filt_table


def test_scanner_head_read_budget(tmp_path):
    data = pa.table({"id": range(8192)})
    dataset = lance.write_dataset(data, tmp_path, max_rows_per_file=2048)
    stats = []
    scanner = dataset.scanner(
        filter="id >= 64",
        batch_size=128,
        batch_readahead=2,
        fragment_readahead=1,
        scan_stats_callback=stats.append,
    )
    assert scanner.head(1) == data.slice(64, 1)
    assert len(stats) == 1
    rows_read = stats[0].all_counts["rows_scanned"]
    assert 0 < rows_read < len(data), f"head scanned {rows_read} rows"
    assert scanner.to_table() == data.slice(64)


@pytest.mark.parametrize(
    "options", [{"limit": 5}, {"offset": 1}, {"offset": 1, "limit": 5}]
)
def test_scanner_head_with_existing_read_range(tmp_path, options):
    data = pa.table({"id": range(12)})
    dataset = lance.write_dataset(data, tmp_path, max_rows_per_file=4)
    scanner = dataset.scanner(**options)
    expected = data.slice(options.get("offset", 0), options.get("limit"))
    assert scanner.head(1) == expected.slice(0, 1)
    assert scanner.to_table() == expected


@pytest.mark.parametrize("stop", [0, 1, np.int64(2), 10**30, -1, None])
def test_scanner_head_preserves_scan(tmp_path, stop):
    data = pa.table({"id": [4, 2, 3, 1], "label": ["d", "b", "c", "a"]})
    dataset = lance.write_dataset(data, tmp_path, max_rows_per_file=2)
    stats = []
    scanner = dataset.scanner(
        columns=["label"],
        order_by=["id"],
        filter="id > 1",
        offset=1,
        limit=2,
        scan_stats_callback=stats.append,
    )
    dataset.delete("id = 3")
    expected = pa.table({"label": ["c", "d"]})
    assert scanner.head(stop) == expected[:stop]
    assert len(stats) == 1
    assert scanner.to_table() == expected


def test_scanner_head_uses_subclass_reader(tmp_path):
    data = pa.table({"id": [0, 1, 2]})
    ds = lance.write_dataset(data, tmp_path)

    class SkipFirst(lance.LanceScanner):
        def to_reader(self):
            return super().to_reader().read_all().slice(1).to_reader()

    scanner = SkipFirst(ds.scanner()._scanner, ds)
    assert scanner.head(1) == data.slice(1, 1)


def test_scanner_head_uses_subclass_table():
    data = pa.table({"id": [1, 2]})

    class TableScanner(lance.LanceScanner):
        def __init__(self):
            self.table = data

        def to_table(self):
            return self.table

    assert TableScanner().head(1) == data.slice(0, 1)


def test_relative_paths(tmp_path: Path):
    # relative paths get coerced to the full absolute path
    current_dir = os.getcwd()
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    rel_uri = "test.lance"
    try:
        os.chdir(tmp_path)
        lance.write_dataset(table, rel_uri)

        # relative path works in the current dir
        ds = lance.dataset(rel_uri)
        assert ds.to_table() == table
    finally:
        os.chdir(current_dir)

    # relative path doesn't work in the context of a different dir
    with pytest.raises(ValueError):
        ds = lance.dataset(rel_uri)

    # relative path gets resolved to the right absolute path
    ds = lance.dataset(tmp_path / rel_uri)
    assert ds.to_table() == table


@pytest.mark.skipif(
    (platform.system() == "Windows"),
    reason="mocking user's home folder it not working",
)
def test_tilde_paths(tmp_path: Path):
    # tilde paths get resolved to the right absolute path
    tilde_uri = "~/test.lance"
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})

    with mock.patch.dict(
        os.environ, {"HOME": str(tmp_path), "USERPROFILE": str(tmp_path)}
    ):
        # NOTE: the resolution logic is a bit finicky
        # link 1 - https://docs.rs/dirs/4.0.0/dirs/fn.home_dir.html
        # link 2 - https://docs.python.org/3/library/os.path.html#os.path.expanduser
        expected_abs_path = os.path.expanduser(tilde_uri)
        assert expected_abs_path == os.fspath(tmp_path / "test.lance")

        lance.write_dataset(table, tilde_uri)
        # works in the current context
        ds = lance.dataset(tilde_uri)
        assert ds.to_table() == table

    # works with the resolved absolute path
    ds = lance.dataset(expected_abs_path)
    assert ds.to_table() == table


def test_to_batches(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"
    lance.write_dataset(table, base_dir)

    dataset = lance.dataset(base_dir)
    batches = dataset.to_batches(batch_readahead=20)
    assert pa.Table.from_batches(batches) == table

    unordered_batches = dataset.to_batches(batch_readahead=20, scan_in_order=False)
    sorted_batches = pa.Table.from_batches(unordered_batches).sort_by("a")
    assert sorted_batches == table


def test_list_from_parquet(tmp_path: Path):
    # This is a regression for GH-1482, the parquet reader creates
    # list fields with the name 'element' instead of 'item'.  We should
    # ignore that
    tab = pa.Table.from_pydict(
        {"x": pa.array([[1, 2], [3, 4]], pa.list_(pa.float32(), 2))}
    )
    pq.write_table(tab, tmp_path / "foo.parquet")
    tab = pq.read_table(tmp_path / "foo.parquet")
    lance.write_dataset(tab, tmp_path / "foo.lance")


def test_pickle(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"
    lance.write_dataset(table, base_dir)

    dataset = lance.dataset(base_dir)
    pickled = pickle.dumps(dataset)
    unpickled = pickle.loads(pickled)
    assert dataset.to_table() == unpickled.to_table()


def test_nested_projection(tmp_path: Path):
    table = pa.Table.from_pydict(
        {
            "a": range(100),
            "b": range(100),
            "struct": [{"x": counter, "y": counter % 2 == 0} for counter in range(100)],
        }
    )
    base_dir = tmp_path / "test"
    lance.write_dataset(table, base_dir)

    dataset = lance.dataset(base_dir)

    projected = dataset.to_table(columns=["struct.x"])
    assert projected == pa.Table.from_pydict({"struct.x": range(100)})

    projected = dataset.to_table(columns=["struct.y"])
    assert projected == pa.Table.from_pydict(
        {"struct.y": [i % 2 == 0 for i in range(100)]}
    )


def test_nested_projection_list(tmp_path: Path):
    table = pa.Table.from_pydict(
        {
            "a": range(100),
            "b": range(100),
            "list_struct": [
                [{"x": counter, "y": counter % 2 == 0}] for counter in range(100)
            ],
        }
    )
    base_dir = tmp_path / "test"
    lance.write_dataset(table, base_dir)

    dataset = lance.dataset(base_dir)

    projected = dataset.to_table(columns={"list_struct": "list_struct[1]['x']"})
    assert projected == pa.Table.from_pydict({"list_struct": range(100)})

    # FIXME: sqlparser seems to ignore the .y part, but I can't create a simple
    # reproducible example for sqlparser. Possibly an issue in our dialect.
    # projected = dataset.to_table(
    #   columns={"list_struct": "array_element(list_struct, 1).y"})
    # assert projected == pa.Table.from_pydict(
    #     {"list_struct": [i % 2 == 0 for i in range(100)]}
    # )


def test_polar_scan(tmp_path: Path):
    some_structs = [{"x": counter, "y": counter} for counter in range(100)]
    table = pa.Table.from_pydict(
        {
            "a": range(100),
            "b": range(100),
            "struct": some_structs,
        }
    )
    base_dir = tmp_path / "test"
    lance.write_dataset(table, base_dir)

    dataset = lance.dataset(base_dir)
    polars_df = pl.scan_pyarrow_dataset(dataset)
    df = dataset.to_table().to_pandas()
    tm.assert_frame_equal(polars_df.collect().to_pandas(), df)

    # Note, this doesn't verify that the filter is actually pushed down.
    # It only checks that, if the filter is pushed down, we interpret it
    # correctly.
    def check_pushdown_filt(pl_filt, sql_filt):
        polars_df = pl.scan_pyarrow_dataset(dataset).filter(pl_filt)
        df = dataset.to_table(filter=sql_filt).to_pandas()
        tm.assert_frame_equal(polars_df.collect().to_pandas(), df)

    # These three should push down (but we don't verify)
    check_pushdown_filt(pl.col("a") > 50, "a > 50")
    check_pushdown_filt(~(pl.col("a") > 50), "a <= 50")
    check_pushdown_filt(pl.col("a").is_in([50, 51, 52]), "a IN (50, 51, 52)")
    # At the current moment it seems polars cannot pushdown this
    # kind of filter
    check_pushdown_filt((pl.col("a") + 3) < 100, "(a + 3) < 100")

    # Compare with the PyArrow expression filter, which reaches the scanner as a
    # nested Substrait field reference.
    polars_df = pl.scan_pyarrow_dataset(dataset).filter(
        pl.col("struct").struct.field("x") < 10
    )
    df = dataset.to_table(filter=pc.field("struct", "x") < 10).to_pandas()
    assert len(df) == 10
    tm.assert_frame_equal(polars_df.collect().to_pandas(), df)


def test_filter_on_struct_field_expression(tmp_path: Path):
    rows = [{"x": i, "inner": {"y": i % 3}} for i in range(10)]
    table = pa.table(
        {
            "id": pa.array(range(12), pa.int64()),
            "meta": pa.array(
                rows + [{"x": None, "inner": None}, None],
                pa.struct(
                    [("x", pa.int64()), ("inner", pa.struct([("y", pa.int64())]))]
                ),
            ),
        }
    )
    ds = lance.write_dataset(table, tmp_path, max_rows_per_file=4)
    by_x = pc.field("meta", "x") >= 6
    by_y = pc.field("meta", "inner", "y") == 0

    assert ds.to_table(filter=by_x)["id"].to_pylist() == [6, 7, 8, 9]
    assert ds.to_table(filter=by_y)["id"].to_pylist() == [0, 3, 6, 9]
    assert ds.count_rows(filter=by_x) == 4
    assert ds.get_fragments()[1].to_table(filter=by_x)["id"].to_pylist() == [6, 7]

    # The filter decodes to the same expression as `meta.x >= 6`, so it can use
    # an index on the struct field.
    ds.create_scalar_index("meta.x", "BTREE")
    assert "ScalarIndexQuery" in ds.scanner(filter=by_x).explain_plan()
    assert ds.to_table(filter=by_x)["id"].to_pylist() == [6, 7, 8, 9]
    is_null = pc.field("meta", "x").is_null()
    assert ds.to_table(filter=is_null)["id"].to_pylist() == [10, 11]

    ds.update({"id": "id + 100"}, where=by_y)
    ds.delete(by_x)
    assert sorted(ds.to_table()["id"].to_pylist()) == [1, 2, 4, 5, 10, 11, 100, 103]


def test_count_fragments(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"
    lance.write_dataset(table, base_dir)

    dataset = lance.dataset(base_dir)
    count_fragments = dataset.stats.dataset_stats()["num_fragments"]
    assert count_fragments == 1


@pytest.mark.parametrize(
    "cap,expected",
    [(None, (3, "eq")), (2, (2, "gte")), (3, (3, "gte")), (4, (3, "eq"))],
)
def test_scan_total_hits_on_pinned_snapshot(tmp_path, cap, expected):
    table = pa.table({"id": [0, 1, 2, 3], "visible": [True, True, False, True]})
    ds = lance.write_dataset(table, tmp_path, max_rows_per_file=2)
    scan = ds.scanner(
        columns=["id"], filter="visible", order_by=["id"], offset=1, limit=1
    )
    lance.write_dataset(table, tmp_path, mode="append")

    page, hits = scan.to_table_with_total_hits(up_to=cap)
    assert page == pa.table({"id": [1]})
    assert (hits.value, hits.relation) == expected


def test_scan_total_hits_empty_page(tmp_path):
    data = pa.table({"id": [0, 1, 2]})
    ds = lance.write_dataset(data, tmp_path)
    table, hits = ds.scanner(offset=3, limit=1).to_table_with_total_hits()
    assert table.schema == data.schema
    assert table.num_rows == 0
    assert hits == lance.query.TotalHits(3, "eq")


def test_scan_total_hits_text(tmp_path):
    data = pa.table({"id": [0, 1, 2], "text": ["pear", "apple", "pear"]})
    ds = lance.write_dataset(data, tmp_path, max_rows_per_file=2)
    ds.create_scalar_index("text", "INVERTED")
    scan = ds.scanner(full_text_query=lance.query.MatchQuery("pear", "text"), limit=1)
    page, hits = scan.to_table_with_total_hits()
    assert page == scan.to_table()
    assert hits == lance.query.TotalHits(2, "eq")


def test_scan_total_hits_rejects_vector_search(tmp_path):
    vectors = pa.array([[1.0], [2.0]], type=pa.list_(pa.float32(), 1))
    ds = lance.write_dataset(pa.table({"v": vectors}), tmp_path)
    scan = ds.scanner(nearest={"column": "v", "q": [1.0], "k": 1})
    with pytest.raises(NotImplementedError, match="total_hits"):
        scan.to_table_with_total_hits()


@pytest.mark.parametrize(
    "cap,error", [(0, ValueError), (2**64, ValueError), (True, TypeError)]
)
def test_scan_total_hits_rejects_invalid_cap(tmp_path, cap, error):
    ds = lance.write_dataset(pa.table({"id": [1]}), tmp_path)
    with pytest.raises(error, match="up_to"):
        ds.scanner().to_table_with_total_hits(up_to=cap)


def test_count_rows(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"
    lance.write_dataset(table, base_dir)

    dataset = lance.dataset(base_dir)
    count_rows = dataset.count_rows()
    assert count_rows == 100

    assert dataset.count_rows(filter="a < 50") == 50


@pytest.mark.parametrize(
    ("options", "scan_ids"),
    [
        pytest.param({"limit": 2}, [4, 1], id="limit"),
        pytest.param({"offset": 2}, [2, 3, 0, 5], id="offset"),
        pytest.param({"order_by": ["id"]}, list(range(6)), id="order-by"),
        pytest.param(
            {"limit": 2, "filter": {"filter": pc.field("id") >= 0}},
            [4, 1],
            id="wrapped-arrow-filter",
        ),
        pytest.param(
            {"limit": 2, "filter": {"filter": {"expr_filter": pc.field("id") >= 0}}},
            [4, 1],
            id="wrapped-structured-filter",
        ),
    ],
)
def test_count_rows_with_pagination_or_ordering_defaults(tmp_path, options, scan_ids):
    dataset = lance.write_dataset(
        pa.table({"id": [4, 1, 2, 3, 0, 5]}), tmp_path, max_rows_per_file=3
    )
    reopened = lance.dataset(tmp_path, default_scan_options=options)
    predicate = pc.field("id") >= 1

    assert reopened.count_rows() == 6
    assert reopened.count_rows(filter="id >= 1") == 5
    assert dataset.count_rows(filter=predicate) == 5
    assert reopened.count_rows(filter=predicate) == 5
    assert reopened.to_table()["id"].to_pylist() == scan_ids


@pytest.mark.parametrize(
    ("scope", "expected_ids"),
    [
        pytest.param("unscoped", [1, 2, 3, 4, 5], id="unscoped"),
        pytest.param("fragment", [3, 4, 5], id="fragment"),
        pytest.param("slice", [4], id="slice"),
        pytest.param("empty-fragments", [], id="empty-fragments"),
        pytest.param("empty-slices", [], id="empty-slices"),
        pytest.param("allowlist", [1, 4], id="allowlist"),
        pytest.param("empty-allowlist", [], id="empty-allowlist"),
        pytest.param("blocklist", [2, 3, 5], id="blocklist"),
        pytest.param("allowlist-in-fragment", [4], id="allowlist-in-fragment"),
    ],
)
def test_count_rows_with_saved_row_scope(tmp_path, scope, expected_ids):
    dataset = lance.write_dataset(
        pa.table({"id": range(6)}), tmp_path, max_rows_per_file=3
    )
    last = dataset.get_fragments()[-1]
    addrs = dataset.to_table(columns=["_rowaddr"])["_rowaddr"].to_pylist()
    chosen = lance.serialize_row_addrs([addrs[0], addrs[1], addrs[4]])
    defaults = {
        "unscoped": {},
        "fragment": {"fragments": [last]},
        "slice": {"fragment_slices": [lance.FragmentSlice(last.fragment_id, 1, 1)]},
        "empty-fragments": {"fragments": []},
        "empty-slices": {"fragment_slices": []},
        "allowlist": {"row_addr_allowlist": chosen},
        "empty-allowlist": {"row_addr_allowlist": lance.serialize_row_addrs([])},
        "blocklist": {"row_addr_blocklist": chosen},
        "allowlist-in-fragment": {"fragments": [last], "row_addr_allowlist": chosen},
    }[scope]
    scoped = lance.dataset(tmp_path, default_scan_options=defaults)
    sql = "id >= 1"
    expected = len(expected_ids)
    scanner = scoped.scanner(filter=sql)

    assert scanner.to_table()["id"].to_pylist() == expected_ids
    assert scanner.count_rows() == expected
    assert scoped.count_rows(filter=pc.field("id") >= 1) == expected
    assert scoped.count_rows(filter=sql, scalar_index_policy="auto") == expected
    assert scoped.count_rows(filter=sql) == expected


@pytest.mark.parametrize("include_deleted", [None, False, True])
def test_count_rows_with_saved_include_deleted_rows(tmp_path, include_deleted):
    dataset = lance.write_dataset(pa.table({"id": range(6)}), tmp_path)
    dataset.delete("id IN (0, 2, 3)")
    defaults = {"with_row_id": True, "include_deleted_rows": include_deleted}
    reopened = lance.dataset(tmp_path, default_scan_options=defaults)
    sql = "id >= 1"
    expected_ids = [1, 2, 3, 4, 5] if include_deleted else [1, 4, 5]

    assert reopened.to_table(filter=sql)["id"].to_pylist() == expected_ids
    assert reopened.count_rows(filter=pc.field("id") >= 1) == len(expected_ids)
    assert reopened.count_rows(filter=sql) == len(expected_ids)
    assert reopened.count_rows() == 3


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        pytest.param({"nearest": {"column": "vector", "q": [0.0, 0.0], "k": 3}}, 2),
        pytest.param({"full_text_query": "odd"}, 4),
        pytest.param({"full_text_query": "odd", "fast_search": True}, 3),
        pytest.param({"fast_search": True}, 5),
        pytest.param({"fast_search": False}, 7),
        pytest.param({"prefilter": True, "use_scalar_index": False}, 7),
    ],
    ids=["nearest", "text", "text-fast", "fast", "not-fast", "neutral"],
)
def test_count_rows_with_saved_search(tmp_path, options, expected):
    vectors = pa.FixedSizeListArray.from_arrays(pa.array(range(16), pa.float32()), 2)
    text = ["even", "odd"] * 4
    data = pa.table({"id": range(8), "text": text, "vector": vectors})
    dataset = lance.write_dataset(data.slice(0, 6), tmp_path)
    dataset.create_scalar_index("id", "BTREE")
    dataset.create_scalar_index("text", "INVERTED")
    # Fast search leaves out these two rows, which no index covers.
    lance.write_dataset(data.slice(6), tmp_path, mode="append")
    reopened = lance.dataset(tmp_path, default_scan_options=options)
    sql = "id >= 1"

    assert reopened.to_table(filter=sql).num_rows == expected
    assert reopened.count_rows(filter=pc.field("id") >= 1) == expected
    assert reopened.count_rows(filter=sql) == expected
    assert reopened.count_rows() == 8


@pytest.mark.parametrize(
    "predicate", ["id >= 1", pc.field("id") >= 1], ids=["sql", "arrow"]
)
def test_count_rows_pagination_with_fragment_scope(tmp_path, predicate):
    dataset = lance.write_dataset(
        pa.table({"id": range(6)}), tmp_path, max_rows_per_file=3
    )
    fragment_scope = {"fragments": dataset.get_fragments()[1:]}
    scoped = lance.dataset(tmp_path, default_scan_options=fragment_scope)
    paginated = lance.dataset(
        tmp_path, default_scan_options={**fragment_scope, "limit": 1}
    )
    assert scoped.count_rows(filter=predicate) == 3
    assert paginated.count_rows(filter=predicate) == 3
    assert paginated.to_table()["id"].to_pylist() == [3]


def test_count_rows_pagination_uses_bound_scanner(tmp_path):
    small = lance.write_dataset(pa.table({"id": range(2)}), tmp_path / "small")
    lance.write_dataset(pa.table({"id": range(4)}), tmp_path / "large")
    large = lance.dataset(tmp_path / "large", default_scan_options={"limit": 1})
    large.scanner = small.scanner
    assert large.count_rows(filter=pc.field("id") >= 0) == 2


def test_count_rows_pagination_with_scanner_wrapper(tmp_path):
    lance.write_dataset(pa.table({"id": range(6)}), tmp_path, max_rows_per_file=3)

    class TailDataset(lance.LanceDataset):
        def scanner(self, **kwargs):
            return super().scanner(fragments=self.get_fragments()[1:], **kwargs)

    tail = TailDataset(tmp_path, default_scan_options={"limit": 1})
    assert tail.count_rows(filter=pc.field("id") >= 0) == 3
    assert tail.scanner().to_table()["id"].to_pylist() == [3]


def test_count_rows_pagination_keeps_scanner_version(tmp_path):
    lance.write_dataset(pa.table({"id": range(6)}), tmp_path, max_rows_per_file=3)
    dataset = lance.dataset(tmp_path, default_scan_options={"limit": 1})
    predicate = pc.field("id") >= 3
    selected = dataset.scanner(filter=predicate)
    dataset.delete("id >= 3")
    dataset.scanner = lambda **kwargs: selected

    assert selected.to_table()["id"].to_pylist() == [3]
    assert dataset.count_rows(filter=predicate) == 3


def test_count_rows_keeps_pagination_for_saved_search(tmp_path):
    vectors = pa.FixedSizeListArray.from_arrays(pa.array(range(8), pa.float32()), 2)
    lance.write_dataset(pa.table({"id": range(4), "vector": vectors}), tmp_path)
    search = {"nearest": {"column": "vector", "q": [0.0, 0.0], "k": 3}}
    predicate = pc.field("id") >= 0

    searched = lance.dataset(tmp_path, default_scan_options=search)
    assert searched.count_rows(filter=predicate) == 3
    paginated = lance.dataset(tmp_path, default_scan_options={**search, "limit": 2})
    with pytest.raises(ValueError, match="limit/offset with aggregate"):
        paginated.count_rows(filter=predicate)


@pytest.mark.parametrize(
    ("predicate", "expected"),
    [(None, [3, 3]), ("a < 4", [3, 1]), (pc.field("a") < 4, [3, 1])],
    ids=["unfiltered", "sql", "arrow"],
)
def test_count_rows_selected_fragments(tmp_path: Path, predicate, expected):
    ds = lance.write_dataset(pa.table({"a": range(6)}), tmp_path, max_rows_per_file=3)
    fragments = ds.get_fragments()
    with pytest.raises(TypeError, match=r"LanceFragment\.count_rows"):
        ds.count_rows(filter=predicate, fragments=fragments[:1])
    assert [fragment.count_rows(filter=predicate) for fragment in fragments] == expected


def test_count_rows_selected_fragments_empty(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"a": range(3)}), tmp_path)
    with pytest.raises(TypeError, match=r"LanceFragment\.count_rows"):
        ds.count_rows(fragments=[])
    assert ds.count_rows(fragments=None, use_threads=False) == 3


def test_count_rows_via_scanner(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"a": range(100), "b": range(100)}), tmp_path)

    assert ds.scanner(filter="a < 50", columns=[], with_row_id=True).count_rows() == 50
    assert (
        ds.scanner(filter="a < 50", columns=["a"], with_row_id=True).count_rows() == 50
    )
    assert ds.scanner(with_row_id=True).count_rows() == 100
    assert ds.scanner(columns=[]).count_rows() == 100
    assert ds.scanner().count_rows() == 100


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"batch_size": -1}, "batch_size must be greater than 0"),
        ({"batch_size_bytes": -1}, "batch_size_bytes must be non-negative"),
        ({"io_buffer_size": -1}, "io_buffer_size must be non-negative"),
    ],
)
def test_scanner_rejects_negative_sizes(tmp_path: Path, kwargs, match):
    ds = lance.write_dataset(pa.table({"a": range(10)}), tmp_path)

    with pytest.raises(ValueError, match=match):
        ds.to_table(**kwargs)
    with pytest.raises(ValueError, match=match):
        ds.scanner(**kwargs)
    with pytest.raises(ValueError, match=match):
        ds.get_fragments()[0].scanner(**kwargs)
    assert ds.to_table(**{k: 1 for k in kwargs}).num_rows == 10


def test_select_none(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"
    ds = lance.write_dataset(table, base_dir)

    assert "projection=[a]" in ds.scanner(
        columns=[], filter="a < 50", with_row_id=True
    ).explain_plan(True)


def test_analyze_filtered_scan(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"
    ds = lance.write_dataset(table, base_dir)
    plan = ds.scanner(columns=[], filter="a < 50", with_row_id=True).analyze_plan()
    assert re.search(
        r"^\s*LanceRead:.*output_rows=50.*rows_scanned=100.*$", plan, re.MULTILINE
    )


def test_analyze_index_scan(tmp_path: Path):
    table = pa.table({"filter": range(100)})
    dataset = lance.write_dataset(table, tmp_path)
    dataset.create_scalar_index("filter", "BTREE")
    plan = dataset.scanner(filter="filter = 10").analyze_plan()
    assert re.search(
        r"^\s*LanceRead:.*output_rows=1.*rows_scanned=1.*$", plan, re.MULTILINE
    )


def test_analyze_scan(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    dataset = lance.write_dataset(table, tmp_path)
    plan = dataset.scanner().analyze_plan()
    assert re.search(
        r"^\s*LanceRead:.*bytes_read=\d+.*iops=\d+.*requests=\d+.*$", plan, re.MULTILINE
    )


def test_analyze_take(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    dataset = lance.write_dataset(table, tmp_path)
    dataset.create_scalar_index("a", "BTREE")
    plan = dataset.scanner(filter="a = 50").analyze_plan()
    assert re.search(
        r"^\s*LanceRead:.*bytes_read=\d+.*iops=\d+.*requests=\d+.*$", plan, re.MULTILINE
    )


def test_analyze_vector_search(tmp_path: Path):
    table = pa.Table.from_pydict(
        {
            "id": [i for i in range(10)],
            "vector": pa.array(
                [[1.0, 1.0] for _ in range(10)], pa.list_(pa.float32(), 2)
            ),
        }
    )
    dataset = lance.write_dataset(table, tmp_path / "dataset", mode="create")
    dataset.delete("id = 0")
    plan = dataset.scanner(
        nearest={"column": "vector", "k": 10, "q": [1.0, 1.0]}
    ).analyze_plan()
    assert "KNNVectorDistance:" in plan
    assert "metric=l2" in plan
    assert "output_rows=10" in plan


def test_get_fragments(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"
    lance.write_dataset(table, base_dir)

    dataset = lance.dataset(base_dir)
    fragment = dataset.get_fragments()[0]
    assert fragment.count_rows() == 100
    assert fragment.physical_rows == 100
    assert fragment.num_deletions == 0

    assert fragment.metadata.id == 0

    head = fragment.head(10)
    tm.assert_frame_equal(head.to_pandas(), table.to_pandas()[0:10])

    assert fragment.to_table() == table

    taken = fragment.take([18, 20, 33, 53])
    assert taken == pa.Table.from_pydict({"a": [18, 20, 33, 53], "b": [18, 20, 33, 53]})


@pytest.mark.parametrize(
    ("param", "value", "match"),
    [
        ("block_size", 0, "block_size must be greater than 0"),
        ("block_size", -1, "block_size must be greater than 0"),
        ("index_cache_size", -1, "index_cache_size must be non-negative"),
        ("index_cache_size_bytes", -1, "index_cache_size_bytes must be non-negative"),
        (
            "metadata_cache_size_bytes",
            -1,
            "metadata_cache_size_bytes must be non-negative",
        ),
    ],
)
def test_open_dataset_rejects_invalid_sizes(tmp_path: Path, param, value, match):
    lance.write_dataset(pa.table({"a": range(10)}), tmp_path)
    with pytest.raises(ValueError, match=match):
        lance.dataset(tmp_path, **{param: value})


@pytest.mark.parametrize("block_size", [1, 4, 8, 15, 16, 4096])
def test_dataset_valid_block_size(tmp_path: Path, block_size: int):
    table = pa.table({"id": range(4)})
    lance.write_dataset(table, tmp_path, max_rows_per_file=2)

    assert lance.dataset(tmp_path, block_size=block_size).to_table() == table


@pytest.mark.parametrize(
    "param",
    [
        "block_size",
        "index_cache_size",
        "metadata_cache_size",
        "index_cache_size_bytes",
        "metadata_cache_size_bytes",
    ],
)
def test_lance_dataset_size_checks(tmp_path: Path, param):
    lance.write_dataset(pa.table({"a": range(10)}), tmp_path)
    # Negative values raise a ValueError that names the argument.
    with pytest.raises(ValueError, match=f"^{param} must be"):
        lance.LanceDataset(tmp_path, **{param: -1})
    # Other types still raise TypeError, as before the checks were added.
    for value in ("bad", 0.5):
        with pytest.raises(TypeError):
            lance.LanceDataset(tmp_path, **{param: value})


def test_get_fragment_negative_id(tmp_path: Path):
    dataset = lance.write_dataset(pa.table({"a": range(10)}), tmp_path)
    assert dataset.get_fragment(100) is None
    with pytest.raises(ValueError, match="fragment_id must be non-negative, got -1"):
        dataset.get_fragment(-1)


def test_fragment_ids(tmp_path: Path):
    lance.write_dataset(pa.table({"a": range(10)}), tmp_path, max_rows_per_file=2)
    dataset = lance.dataset(tmp_path)
    assert list(dataset.fragment_ids()) == [0, 1, 2, 3, 4]

    ids = dataset.fragment_ids()
    ids.add(100)
    assert list(dataset.fragment_ids()) == [0, 1, 2, 3, 4]

    dataset.delete("a < 4")
    assert list(dataset.fragment_ids()) == [2, 3, 4]

    dataset.create_scalar_index("a", "BTREE")
    lance.write_dataset(pa.table({"a": range(2)}), tmp_path, mode="append")
    dataset = lance.dataset(tmp_path)
    (index,) = dataset.describe_indices()
    indexed = index.segments[0].fragment_ids
    assert list(dataset.fragment_ids() - indexed) == [5]


@pytest.mark.parametrize("filter_format", ["sql", "pyarrow"])
def test_fragment_pruning(tmp_path: Path, filter_format: str):
    dataset = lance.write_dataset(
        pa.table({"price": [0, 1, 10, 11, 20, 21]}),
        tmp_path,
        max_rows_per_file=2,
    )
    predicate = (
        "price >= 11" if filter_format == "sql" else pa.compute.field("price") >= 11
    )
    assert list(dataset.fragment_ids(filter=predicate)) == [0, 1, 2]
    dataset.create_scalar_index("price", "ZONEMAP")

    ids = dataset.fragment_ids(filter=predicate)
    fragments = dataset.get_fragments(filter=predicate)
    assert list(ids) == [1, 2]
    assert [fragment.fragment_id for fragment in fragments] == [1, 2]
    assert dataset.scanner(fragments=fragments, filter=predicate).to_table() == (
        dataset.to_table(filter=predicate, use_scalar_index=False)
    )
    assert list(dataset.fragment_ids()) == [0, 1, 2]
    assert [fragment.fragment_id for fragment in dataset.get_fragments()] == [0, 1, 2]
    assert list(dataset.fragment_ids(filter="price > 100")) == []
    assert dataset.get_fragments(filter="price > 100") == []

    dataset = lance.write_dataset(pa.table({"price": [100]}), tmp_path, mode="append")
    assert list(dataset.fragment_ids(filter=predicate)) == [1, 2, 3]
    assert [fragment.fragment_id for fragment in dataset.get_fragments(predicate)] == [
        1,
        2,
        3,
    ]


def test_fragment_pruning_invalid_filter(tmp_path: Path):
    dataset = lance.write_dataset(pa.table({"price": [0, 1]}), tmp_path)
    for get_candidates in (dataset.fragment_ids, dataset.get_fragments):
        with pytest.raises(TypeError, match="SQL string or a PyArrow expression"):
            get_candidates(filter=1)
        with pytest.raises(ValueError, match="does not return a boolean"):
            get_candidates(filter="price")


@pytest.mark.parametrize(
    ("use_zonemap", "expected_fragments", "expected_prices"),
    [
        pytest.param(False, [0, 2], [0, 21], id="rowaddr_in"),
        pytest.param(True, [1, 2], [10, 21], id="rowaddr_or_zonemap"),
    ],
)
def test_fragment_pruning_row_address(
    tmp_path: Path,
    use_zonemap: bool,
    expected_fragments: list[int],
    expected_prices: list[int],
):
    dataset = lance.write_dataset(
        pa.table({"price": [0, 1, 10, 11, 20, 21]}),
        tmp_path,
        max_rows_per_file=2,
    )
    addresses = dataset.to_table(with_row_address=True)["_rowaddr"].to_pylist()
    if use_zonemap:
        dataset.create_scalar_index("price", "ZONEMAP")
        predicate = f"_rowaddr = {addresses[2]} OR price > 20"
    else:
        predicate = f"_rowaddr IN ({addresses[0]}, {addresses[5]})"

    assert list(dataset.fragment_ids(filter=predicate)) == expected_fragments
    fragments = dataset.get_fragments(filter=predicate)
    assert [fragment.fragment_id for fragment in fragments] == expected_fragments
    result = dataset.scanner(fragments=fragments, filter=predicate).to_table()
    assert result.sort_by("price") == dataset.to_table(
        filter=predicate, use_scalar_index=False
    ).sort_by("price")
    assert sorted(result["price"].to_pylist()) == expected_prices


def test_pickle_fragment(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"
    storage_options = {"allow_http": "true"}
    lance.write_dataset(table, base_dir, storage_options=storage_options)

    dataset = lance.dataset(base_dir, storage_options=storage_options)
    fragment = dataset.get_fragments()[0]
    with mock.patch.object(
        lance.LanceDataset,
        "__init__",
        side_effect=AssertionError("pickling reopened the dataset"),
    ):
        pickled = pickle.dumps(fragment)
    unpickled = pickle.loads(pickled)

    assert unpickled._ds._storage_options == storage_options
    assert fragment.to_table() == unpickled.to_table()


def test_scheduler_error_mode_storage_option(tmp_path: Path):
    table = pa.table({"a": range(10)})
    uri = tmp_path / "scheduler_error_mode"
    lance.write_dataset(table, uri)

    dataset = lance.dataset(uri, storage_options={"scheduler_error_mode": "fail_fast"})
    assert dataset.to_table() == table

    with pytest.raises(
        ValueError,
        match="Invalid scheduler_error_mode value 'invalid'",
    ):
        lance.dataset(uri, storage_options={"scheduler_error_mode": "invalid"})


def test_cleanup_old_versions(tmp_path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"
    lance.write_dataset(table, base_dir)
    time.sleep(0.1)
    moment = datetime.now()
    lance.write_dataset(table, base_dir, mode="overwrite")

    dataset = lance.dataset(base_dir)

    with pytest.raises(OSError, match="delete_concurrency"):
        dataset.cleanup_old_versions(delete_concurrency=0)

    # These calls do nothing, but make sure we can call the method ok

    # Ok, defaults to two weeks ago
    stats = dataset.cleanup_old_versions()
    assert stats.bytes_removed == 0
    assert stats.bytes_removed_is_estimate is False
    assert stats.old_versions == 0

    # Ok, can accept timedelta
    dataset.cleanup_old_versions(older_than=timedelta(days=14))

    # print(tmp_path)
    # for root, dirnames, filenames in os.walk(tmp_path):
    #     for filename in filenames:
    #         print(root + "/" + filename)

    # Now this call will actually delete the old version
    stats = dataset.cleanup_old_versions(older_than=(datetime.now() - moment))
    assert stats.bytes_removed > 0
    assert stats.bytes_removed_is_estimate is False
    assert stats.old_versions == 1


@pytest.mark.parametrize(
    ("method", "kwargs", "param"),
    [
        ("cleanup_old_versions", {"retain_versions": -1}, "retain_versions"),
        ("cleanup_old_versions", {"delete_rate_limit": -1}, "delete_rate_limit"),
        ("cleanup_old_versions", {"delete_concurrency": -1}, "delete_concurrency"),
        ("cleanup_old_versions", {"versions": [1, -1]}, "versions"),
        ("explain_cleanup_old_versions", {"retain_versions": -1}, "retain_versions"),
        (
            "explain_cleanup_old_versions",
            {"delete_rate_limit": -1},
            "delete_rate_limit",
        ),
        ("explain_cleanup_old_versions", {"versions": [1, -1]}, "versions"),
        ("cleanup_old_versions", {"versions": np.array([1, -1])}, "versions"),
        ("expire_versions", {"before_version": -1}, "before_version"),
        (
            "expire_versions",
            {"before_version": 1, "delete_rate_limit": -1},
            "delete_rate_limit",
        ),
        ("explain_expire_versions", {"before_version": -1}, "before_version"),
        (
            "explain_expire_versions",
            {"before_version": 1, "delete_rate_limit": -1},
            "delete_rate_limit",
        ),
    ],
)
def test_cleanup_rejects_negative_args(tmp_path, method, kwargs, param):
    ds = lance.write_dataset(pa.table({"a": range(10)}), tmp_path)
    with pytest.raises(ValueError, match=f"{param} must be non-negative"):
        getattr(ds, method)(**kwargs)


@pytest.mark.parametrize(
    "method", ["explain_cleanup_old_versions", "cleanup_old_versions"]
)
def test_cleanup_accepts_numpy_versions(tmp_path, method):
    for _ in range(3):
        ds = lance.write_dataset(pa.table({"a": range(10)}), tmp_path, mode="overwrite")
    assert len(ds.versions()) == 3
    # A NumPy array with more than one element has no single truth value.
    getattr(ds, method)(versions=np.array([1, 2], dtype=np.uint64))


def test_explain_cleanup_old_versions(tmp_path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"
    lance.write_dataset(table, base_dir)
    time.sleep(0.1)
    moment = datetime.now()
    lance.write_dataset(table, base_dir, mode="overwrite")

    dataset = lance.dataset(base_dir)
    before_versions = len(dataset.versions())

    explanation = dataset.explain_cleanup_old_versions(
        older_than=(datetime.now() - moment),
        include_files=True,
        max_files=1000,
        delete_rate_limit=0,
    )

    assert explanation.read_version == dataset.version
    assert explanation.stats.bytes_removed > 0
    assert explanation.stats.old_versions == 1
    assert explanation.candidate_files
    assert not explanation.candidate_files_truncated
    assert len(dataset.versions()) == before_versions

    summary = dataset.explain_cleanup_old_versions(older_than=(datetime.now() - moment))
    assert summary.stats.old_versions == explanation.stats.old_versions
    assert summary.candidate_files == []

    with pytest.raises(ValueError, match="max_files must be positive"):
        dataset.explain_cleanup_old_versions(
            older_than=(datetime.now() - moment),
            max_files=0,
        )

    stats = dataset.cleanup_old_versions(older_than=(datetime.now() - moment))
    assert stats.bytes_removed == explanation.stats.bytes_removed
    assert stats.old_versions == explanation.stats.old_versions


# About 290,000 years: it fits in i64 microseconds, but subtracting it from now
# reaches past the earliest timestamp chrono can represent.
UNREPRESENTABLE_AGE = timedelta(days=106_000_000)


def test_cleanup_unverified_min_age(tmp_path: Path):
    base = lance.write_dataset(pa.table({"id": [1]}), tmp_path)
    pending = lance.fragment.write_fragments(pa.table({"id": [3]}), base)
    staged = tmp_path / "data" / pending[0].files[0].path
    abandoned = staged.with_name("abandoned.lance")
    recent = staged.with_name("recent.lance")
    abandoned.write_bytes(b"old")
    recent.write_bytes(b"new")
    for path, days in [(staged, 8), (abandoned, 15), (recent, 1)]:
        modified = time.time() - timedelta(days=days).total_seconds()
        os.utime(path, (modified, modified))

    # Another writer commits while the first one is waiting to publish.
    ds = lance.write_dataset(pa.table({"id": [2]}), tmp_path, mode="append")

    def candidates(**kwargs):
        preview = ds.explain_cleanup_old_versions(
            retain_versions=2, include_files=True, **kwargs
        )
        return {Path(f.path).name for f in preview.candidate_files if f.unverified}

    assert candidates() == {staged.name, abandoned.name}
    assert candidates(unverified_min_age=timedelta(0)) == {
        staged.name,
        abandoned.name,
        recent.name,
    }
    age = timedelta(days=14)
    assert candidates(unverified_min_age=age) == {abandoned.name}
    assert abandoned.exists()
    ds.cleanup_old_versions(retain_versions=2, unverified_min_age=age)
    assert not abandoned.exists()
    assert recent.exists()

    lance.LanceDataset.commit(
        tmp_path, lance.LanceOperation.Append(pending), read_version=base.version
    )
    assert lance.dataset(tmp_path).to_table()["id"].to_pylist() == [1, 2, 3]


@pytest.mark.parametrize(
    "method", ["explain_cleanup_old_versions", "cleanup_old_versions"]
)
@pytest.mark.parametrize(
    "age,force,error,match",
    [
        (timedelta(microseconds=-1), False, ValueError, "negative timedelta"),
        (timedelta(days=14), True, OSError, "delete_unverified"),
        (UNREPRESENTABLE_AGE, False, OSError, "exceeds timestamp range"),
    ],
)
def test_cleanup_unverified_min_age_invalid(tmp_path, method, age, force, error, match):
    data = pa.table({"id": [1]})
    lance.write_dataset(data, tmp_path)
    ds = lance.write_dataset(data, tmp_path, mode="overwrite")
    with pytest.raises(error, match=match):
        getattr(ds, method)(
            retain_versions=1, unverified_min_age=age, delete_unverified=force
        )
    assert len(lance.dataset(tmp_path).versions()) == 2


def test_explain_cleanup_old_versions_unrepresentable_age(tmp_path):
    base_dir = tmp_path / "test"
    lance.write_dataset(pa.table({"a": range(10)}), base_dir)
    lance.write_dataset(pa.table({"a": range(10)}), base_dir, mode="overwrite")
    dataset = lance.dataset(base_dir)

    with pytest.raises(ValueError, match="earliest representable timestamp"):
        dataset.explain_cleanup_old_versions(older_than=UNREPRESENTABLE_AGE)
    assert len(dataset.versions()) == 2


def test_explain_expire_versions_unrepresentable_age(tmp_path):
    base_dir = tmp_path / "test"
    lance.write_dataset(pa.table({"a": range(10)}), base_dir)
    lance.write_dataset(pa.table({"a": range(10)}), base_dir, mode="overwrite")
    dataset = lance.dataset(base_dir)

    with pytest.raises(ValueError, match="earliest representable timestamp"):
        dataset.explain_expire_versions(before=UNREPRESENTABLE_AGE)
    assert len(dataset.versions()) == 2


def test_expire_versions(tmp_path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"
    lance.write_dataset(table, base_dir)
    for _ in range(3):
        lance.write_dataset(table, base_dir, mode="overwrite")

    dataset = lance.dataset(base_dir)
    latest = dataset.version
    data_files_before = len(list((base_dir / "data").iterdir()))

    # No condition expires nothing, rather than everything.
    stats = dataset.expire_versions()
    assert stats.versions_removed == 0

    # A dry run must not delete.
    plan = dataset.explain_expire_versions(before_version=latest)
    assert plan.versions == [1, 2, 3]
    assert plan.stats.versions_removed == 3
    assert lance.dataset(base_dir).version == latest
    assert len(lance.dataset(base_dir).versions()) == 4

    stats = dataset.expire_versions(before_version=latest)
    assert stats.versions_removed == 3
    assert stats.failed_deletes == 0
    assert stats.bytes_removed > 0

    # The latest version survives and the table still reads.
    reopened = lance.dataset(base_dir)
    assert reopened.version == latest
    assert reopened.count_rows() == 100
    assert len(reopened.versions()) == 1

    # Data files are untouched: reclaiming them is cleanup_old_versions' job.
    assert len(list((base_dir / "data").iterdir())) == data_files_before


def test_expire_versions_keeps_tagged(tmp_path):
    table = pa.Table.from_pydict({"a": range(10)})
    base_dir = tmp_path / "test"
    lance.write_dataset(table, base_dir)
    for _ in range(3):
        lance.write_dataset(table, base_dir, mode="overwrite")

    dataset = lance.dataset(base_dir)
    dataset.tags.create("keepme", 2)

    # A tagged version inside the expiry range is an error by default.
    with pytest.raises(OSError, match="tagged"):
        dataset.expire_versions(before_version=dataset.version)

    stats = dataset.expire_versions(
        before_version=dataset.version, error_if_tagged_old_versions=False
    )
    assert stats.versions_removed == 2
    assert lance.dataset(base_dir, version=2).count_rows() == 10


def test_expire_versions_zero_before_is_a_cutoff(tmp_path):
    table = pa.Table.from_pydict({"a": range(10)})
    base_dir = tmp_path / "test"
    lance.write_dataset(table, base_dir)
    for _ in range(2):
        lance.write_dataset(table, base_dir, mode="overwrite")

    dataset = lance.dataset(base_dir)
    # timedelta(0) is falsy, but it is still an explicit cutoff at the current time.
    plan = dataset.explain_expire_versions(before=timedelta(0))
    assert plan.versions == [1, 2]

    stats = dataset.expire_versions(before=timedelta(0))
    assert stats.versions_removed == 2
    assert len(lance.dataset(base_dir).versions()) == 1


def test_expire_versions_keep_one_per(tmp_path):
    table = pa.Table.from_pydict({"a": range(10)})
    base_dir = tmp_path / "test"
    lance.write_dataset(table, base_dir)
    for _ in range(5):
        lance.write_dataset(table, base_dir, mode="overwrite")

    dataset = lance.dataset(base_dir)
    latest = dataset.version

    # All six versions land inside one hour, so thinning keeps exactly one of the
    # five expirable ones alongside the latest.
    stats = dataset.expire_versions(
        before_version=latest, keep_one_per=timedelta(hours=1)
    )
    assert stats.versions_removed == 4
    remaining = sorted(v["version"] for v in lance.dataset(base_dir).versions())
    assert len(remaining) == 2, remaining
    assert remaining[-1] == latest


def test_expire_versions_keep_one_per_minimum(tmp_path):
    table = pa.Table.from_pydict({"a": range(10)})
    base_dir = tmp_path / "test"
    lance.write_dataset(table, base_dir)
    for _ in range(3):
        lance.write_dataset(table, base_dir, mode="overwrite")

    dataset = lance.dataset(base_dir)
    latest = dataset.version
    manifests_before = len(dataset.versions())

    # Thinning competes with the version hint, whose protective floor is read once and
    # can be lowered afterwards by a slow committer. Widths finer than an hour put
    # deletions next to that window, so they are refused. timedelta(0) is falsy, so this
    # also pins that it is not silently treated as "not supplied".
    for too_fine in (timedelta(0), timedelta(microseconds=1), timedelta(minutes=59)):
        with pytest.raises(OSError, match="at least"):
            dataset.expire_versions(before_version=latest, keep_one_per=too_fine)
    assert len(lance.dataset(base_dir).versions()) == manifests_before

    # Exactly one hour is accepted.
    plan = dataset.explain_expire_versions(
        before_version=latest, keep_one_per=timedelta(hours=1)
    )
    assert plan.stats.versions_removed >= 0


def test_cleanup_error_when_tagged_old_versions(tmp_path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"
    lance.write_dataset(table, base_dir)
    lance.write_dataset(table, base_dir, mode="overwrite")
    time.sleep(0.1)
    moment = datetime.now()
    lance.write_dataset(table, base_dir, mode="overwrite")

    dataset = lance.dataset(base_dir)
    dataset.tags.create("old-tag", 1)
    dataset.tags.create("another-old-tag", 2)

    with pytest.raises(OSError):
        dataset.cleanup_old_versions(older_than=(datetime.now() - moment))
    assert len(dataset.versions()) == 3

    dataset.tags.delete("old-tag")
    with pytest.raises(OSError):
        dataset.cleanup_old_versions(older_than=(datetime.now() - moment))
    assert len(dataset.versions()) == 3

    dataset.tags.delete("another-old-tag")
    stats = dataset.cleanup_old_versions(older_than=(datetime.now() - moment))
    assert stats.bytes_removed > 0
    assert stats.old_versions == 2
    assert len(dataset.versions()) == 1


def test_cleanup_around_tagged_old_versions(tmp_path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"
    lance.write_dataset(table, base_dir)
    lance.write_dataset(table, base_dir, mode="overwrite")
    time.sleep(0.1)
    moment = datetime.now()
    lance.write_dataset(table, base_dir, mode="overwrite")

    dataset = lance.dataset(base_dir)
    dataset.tags.create("old-tag", 1)
    dataset.tags.create("another-old-tag", 2)
    dataset.tags.create("tag-latest", 3)

    stats = dataset.cleanup_old_versions(
        older_than=(datetime.now() - moment), error_if_tagged_old_versions=False
    )
    assert stats.bytes_removed == 0
    assert stats.old_versions == 0

    dataset.tags.delete("old-tag")
    stats = dataset.cleanup_old_versions(
        older_than=(datetime.now() - moment), error_if_tagged_old_versions=False
    )
    assert stats.bytes_removed > 0
    assert stats.old_versions == 1

    dataset.tags.delete("another-old-tag")
    stats = dataset.cleanup_old_versions(
        older_than=(datetime.now() - moment), error_if_tagged_old_versions=False
    )
    assert stats.bytes_removed > 0
    assert stats.old_versions == 1


def test_cleanup_with_retain_versions(tmp_path: Path):
    base_dir = tmp_path / "cleanup_policy"
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    lance.write_dataset(table, base_dir, mode="create")
    time.sleep(0.05)
    lance.write_dataset(table, base_dir, mode="overwrite")
    time.sleep(0.05)
    lance.write_dataset(table, base_dir, mode="overwrite")
    time.sleep(0.05)
    ds = lance.write_dataset(table, base_dir, mode="append")

    assert len(ds.versions()) == 4
    with pytest.raises(OSError, match="retain_versions must be greater than 0, got 0"):
        ds.cleanup_old_versions(retain_versions=0)
    assert len(ds.versions()) == 4

    stats = ds.cleanup_old_versions(retain_versions=3)
    assert stats.old_versions == 1
    assert stats.data_files_removed == 1
    assert stats.transaction_files_removed == 1
    assert stats.index_files_removed == 0
    assert stats.deletion_files_removed == 0
    assert len(ds.versions()) == 3
    assert ds.count_rows() == len(ds.to_table())


@pytest.mark.parametrize(
    "invalid_rules,message",
    [
        ({}, "requires a cleanup policy"),
        (
            {"lance.auto_cleanup.keep_one.older_than": "2days"},
            "requires a cleanup policy",
        ),
        (
            {"lance.auto_cleanup.keep_one.per_intervl": "1day"},
            "Unknown retention configuration key",
        ),
    ],
)
def test_cleanup_retention_rejects_incomplete_activation(
    tmp_path: Path, invalid_rules, message
):
    ds = lance.write_dataset(pa.table({"value": [1, 2]}), tmp_path)
    with pytest.raises(OSError, match=message):
        ds.update_config({"lance.auto_cleanup.policy_interval": "1", **invalid_rules})
    assert lance.dataset(tmp_path).version == 1


@pytest.mark.parametrize("shorthand", [False, True])
def test_cleanup_retention_activation_is_atomic(tmp_path: Path, shorthand):
    table = pa.table({"value": [1, 2, 3, 4]})
    ds = lance.write_dataset(table, tmp_path, max_rows_per_file=2)
    for _ in range(2):
        ds = lance.write_dataset(table, tmp_path, mode="overwrite", max_rows_per_file=2)
    ds.update_config(
        {"lance.auto_cleanup.interval": "1", "lance.auto_cleanup.older_than": "7days"}
    )
    before = ds.version
    config = {"lance.auto_cleanup.policy_interval": "1"}
    if shorthand:
        config["lance.auto_cleanup.keep_one.per_interval"] = "1day"
    else:
        config["lance.auto_cleanup.policy"] = json.dumps(
            {
                "rules": [
                    {"type": "keep_one", "per_interval": "1day", "older_than": "2days"},
                    {"type": "remove_all", "older_than": "30days"},
                ]
            }
        )
    with pytest.raises(OSError, match="remove lance.auto_cleanup.interval"):
        ds.update_config(config)
    assert lance.dataset(tmp_path).version == before
    assert [version["version"] for version in ds.versions()] == list(
        range(1, before + 1)
    )
    config["lance.auto_cleanup.interval"] = None
    config["lance.auto_cleanup.older_than"] = None
    applied = ds.update_config(config)
    assert "lance.auto_cleanup.interval" not in applied
    assert applied["lance.auto_cleanup.policy_interval"] == "1"
    assert [version["version"] for version in ds.versions()] == list(
        range(1, before + 2)
    )
    for version in range(1, 4):
        assert lance.dataset(tmp_path, version=version).to_table() == table


@pytest.mark.parametrize("delete_unverified", [False, True])
def test_cleanup_retention_policy(tmp_path: Path, delete_unverified):
    options = {"delete_unverified": delete_unverified}
    assert list(lance.CleanupPolicy().rules) == [lance.RemoveAll(timedelta(days=14))]
    assert isinstance(lance.KeepOne(timedelta(hours=1)), lance.CleanupRule)
    assert isinstance(lance.RemoveAll(timedelta(days=30)), lance.CleanupRule)
    table = pa.table({"a": [1, 2, 3, 4]})
    ds = lance.write_dataset(table, tmp_path, max_rows_per_file=2)
    for _ in range(3):
        ds = lance.write_dataset(table, tmp_path, mode="overwrite", max_rows_per_file=2)
    policy = lance.CleanupPolicy(
        rules=[
            lance.KeepOne(
                per_interval=timedelta(hours=1), older_than=timedelta(days=2)
            ),
            lance.KeepOne(per_interval=timedelta(days=1), older_than=timedelta(days=7)),
            lance.RemoveAll(older_than=timedelta(days=30)),
        ]
    )
    assert (
        ds.explain_cleanup_old_versions(policy=policy, **options).stats.old_versions
        == 0
    )
    assert ds.cleanup_old_versions(policy=policy, **options).old_versions == 0
    assert len(ds.versions()) == 4
    large_interval = lance.CleanupPolicy(
        [lance.KeepOne(timedelta(days=365 * 10_000, microseconds=1))]
    )
    assert (
        ds.explain_cleanup_old_versions(
            policy=large_interval, **options
        ).stats.old_versions
        == 0
    )
    assert ds.cleanup_old_versions(policy=large_interval, **options).old_versions == 0
    orphan = tmp_path / "data" / "uncommitted.lance"
    orphan.write_bytes(b"uncommitted")
    expiration = lance.CleanupPolicy([lance.RemoveAll(older_than=timedelta(0))])
    explanation = ds.explain_cleanup_old_versions(policy=expiration, **options)
    assert len(ds.versions()) == 4
    assert explanation.stats.old_versions == 3
    assert orphan.exists()
    stats = ds.cleanup_old_versions(policy=expiration, **options)
    assert stats.old_versions == explanation.stats.old_versions
    assert (
        stats.data_files_removed
        == explanation.stats.data_files_removed
        == 6 + int(delete_unverified)
    )
    assert orphan.exists() == (not delete_unverified)
    assert [version["version"] for version in ds.versions()] == [4]
    assert ds.to_table() == table
    assert ds.cleanup_old_versions(policy=expiration, **options).old_versions == 0


@pytest.mark.parametrize(
    "policy,message",
    [
        ([], "must not be empty"),
        ([lance.KeepOne(timedelta(hours=1), timedelta(days=1))], "at least 2 days"),
        ([lance.KeepOne(timedelta(0))], "keep_one.per_interval"),
        (
            [lance.KeepOne(timedelta(hours=1)), lance.KeepOne(timedelta(days=1))],
            "strictly increasing",
        ),
        (
            [lance.RemoveAll(timedelta(days=30)), lance.KeepOne(timedelta(hours=1))],
            "final retention rule",
        ),
    ],
)
def test_cleanup_rejects_invalid_retention_policy(tmp_path: Path, policy, message):
    policy = lance.CleanupPolicy(rules=policy)
    ds = lance.write_dataset(pa.table({"a": [1, 2]}), tmp_path)
    with pytest.raises(OSError, match=message):
        ds.explain_cleanup_old_versions(policy=policy)
    with pytest.raises(OSError, match=message):
        ds.cleanup_old_versions(policy=policy)
    assert len(ds.versions()) == 1


@pytest.mark.parametrize(
    "conflict",
    [{"older_than": timedelta(days=7)}, {"keep_one": lance.KeepOne(timedelta(days=1))}],
)
def test_cleanup_rejects_conflicting_retention_policy(tmp_path: Path, conflict):
    ds = lance.write_dataset(pa.table({"a": [1, 2]}), tmp_path)
    policy = lance.CleanupPolicy([lance.RemoveAll(timedelta(days=30))])
    with pytest.raises(ValueError, match="policy cannot be combined"):
        ds.explain_cleanup_old_versions(policy=policy, **conflict)
    with pytest.raises(ValueError, match="policy cannot be combined"):
        ds.cleanup_old_versions(policy=policy, **conflict)


@pytest.mark.parametrize("period", [timedelta(0), timedelta(microseconds=-1)])
def test_cleanup_rejects_invalid_keep_one(tmp_path: Path, period):
    ds = lance.write_dataset(pa.table({"a": [1, 2]}), tmp_path)
    with pytest.raises(OSError, match="keep_one"):
        ds.cleanup_old_versions(keep_one=lance.KeepOne(period))
    with pytest.raises(OSError, match="keep_one"):
        ds.explain_cleanup_old_versions(keep_one=lance.KeepOne(period))
    assert len(ds.versions()) == 1


def test_cleanup_keeps_one_per_period(tmp_path: Path):
    uri = tmp_path
    table = pa.table({"a": [1, 2, 3, 4]})
    ds = lance.write_dataset(table, uri, max_rows_per_file=2)
    for _ in range(3):
        ds = lance.write_dataset(table, uri, mode="overwrite", max_rows_per_file=2)
    assert (
        ds.cleanup_old_versions(keep_one=lance.KeepOne(timedelta(days=1))).old_versions
        == 0
    )
    period = timedelta(days=365 * 10_000)
    explanation = ds.explain_cleanup_old_versions(
        older_than=timedelta(days=7), keep_one=lance.KeepOne(period, timedelta(days=2))
    )
    assert explanation.stats.old_versions == 0
    assert len(ds.versions()) == 4
    stats = ds.cleanup_old_versions(
        older_than=timedelta(days=7), keep_one=lance.KeepOne(period, timedelta(days=2))
    )
    assert stats.old_versions == explanation.stats.old_versions
    assert stats.data_files_removed == explanation.stats.data_files_removed == 0
    assert stats.bytes_removed == explanation.stats.bytes_removed
    assert [v["version"] for v in ds.versions()] == [1, 2, 3, 4]
    assert lance.dataset(uri, version=3).to_table() == table
    assert ds.to_table() == table

    expiration = dict(
        older_than=timedelta(0), keep_one=lance.KeepOne(timedelta(days=1))
    )
    explanation = ds.explain_cleanup_old_versions(**expiration)
    assert explanation.stats.old_versions == 3
    assert ds.cleanup_old_versions(**expiration).old_versions == 3
    assert [v["version"] for v in ds.versions()] == [4]
    assert ds.to_table() == table


@pytest.mark.parametrize(
    "age", [timedelta(0), timedelta(days=1), timedelta(days=2, microseconds=-1)]
)
def test_cleanup_thinning_requires_two_days(tmp_path: Path, age):
    ds = lance.write_dataset(pa.table({"a": [1, 2]}), tmp_path)
    with pytest.raises(OSError, match="older_than must be at least 2 days"):
        ds.cleanup_old_versions(
            older_than=timedelta(days=7), keep_one=lance.KeepOne(timedelta(days=1), age)
        )
    with pytest.raises(OSError, match="older_than must be at least 2 days"):
        ds.explain_cleanup_old_versions(
            older_than=timedelta(days=7), keep_one=lance.KeepOne(timedelta(days=1), age)
        )
    assert len(ds.versions()) == 1


def test_cleanup_specific_versions(tmp_path: Path):
    base_dir = tmp_path / "cleanup_specific_versions"
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    lance.write_dataset(table, base_dir, mode="create")
    time.sleep(0.05)
    lance.write_dataset(table, base_dir, mode="overwrite")
    time.sleep(0.05)
    lance.write_dataset(table, base_dir, mode="overwrite")
    time.sleep(0.05)
    ds = lance.write_dataset(table, base_dir, mode="append")

    assert [v["version"] for v in ds.versions()] == [1, 2, 3, 4]

    stats = ds.cleanup_old_versions(versions=[2])
    assert stats.old_versions == 1
    assert [v["version"] for v in ds.versions()] == [1, 3, 4]


def test_cleanup_with_older_than_and_retain_versions(tmp_path: Path):
    base_dir = tmp_path / "cleanup_policy"
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    lance.write_dataset(table, base_dir, mode="create")
    time.sleep(0.05)
    lance.write_dataset(table, base_dir, mode="overwrite")
    time.sleep(0.05)
    lance.write_dataset(table, base_dir, mode="overwrite")
    moment = datetime.now()
    time.sleep(0.05)
    ds = lance.write_dataset(table, base_dir, mode="append")

    stats = ds.cleanup_old_versions(
        older_than=datetime.now() - moment, retain_versions=2
    )
    assert stats.old_versions == 2
    assert len(ds.versions()) == 2
    assert ds.count_rows() == len(ds.to_table())


def _wait_until_latest_version_is_older_than(dataset, older_than_seconds):
    latest_timestamp = dataset.versions()[-1]["timestamp"]
    threshold = latest_timestamp + timedelta(seconds=older_than_seconds)
    deadline = time.monotonic() + older_than_seconds + 1

    while True:
        now = (
            datetime.now(latest_timestamp.tzinfo)
            if latest_timestamp.tzinfo is not None
            else datetime.now()
        )
        remaining = (threshold - now).total_seconds()
        if remaining < 0:
            return

        timeout_remaining = deadline - time.monotonic()
        if timeout_remaining <= 0:
            pytest.fail("latest dataset version did not pass the cleanup age threshold")
        time.sleep(min(remaining + 0.05, timeout_remaining))


def test_auto_cleanup(tmp_path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"
    auto_cleanup_options = AutoCleanupConfig(
        interval=1,
        older_than_seconds=1,
    )
    lance.write_dataset(
        table, base_dir, auto_cleanup_options=auto_cleanup_options, mode="create"
    )
    lance.write_dataset(table, base_dir, mode="append")
    lance.write_dataset(table, base_dir, mode="append")
    lance.write_dataset(table, base_dir, mode="append")

    dataset = lance.dataset(base_dir)
    _wait_until_latest_version_is_older_than(dataset, 1)

    # trigger cleanup
    lance.write_dataset(table, base_dir, mode="append")
    assert len(dataset.versions()) == 2


@pytest.mark.parametrize("operation", ["enable_auto_cleanup", "disable_auto_cleanup"])
def test_auto_cleanup_config_conflict(tmp_path: Path, operation):
    ds = lance.write_dataset(pa.table({"id": range(8)}), tmp_path, max_rows_per_file=4)
    stale = lance.dataset(tmp_path)
    config = {"interval": 100, "older_than_seconds": 3600}
    ds.optimize.enable_auto_cleanup(config)

    with pytest.raises(CommitConflictError) as exc_info:
        if operation == "enable_auto_cleanup":
            stale.optimize.enable_auto_cleanup(config)
        else:
            stale.optimize.disable_auto_cleanup()
    assert exc_info.value.retryable is False


def test_config_update_auto_cleanup(tmp_path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"
    ds = lance.write_dataset(table, base_dir, mode="create")
    ds.update_config(
        {"lance.auto_cleanup.interval": "1", "lance.auto_cleanup.older_than": "1ms"}
    )
    lance.write_dataset(table, base_dir, mode="append")
    lance.write_dataset(table, base_dir, mode="append")
    lance.write_dataset(table, base_dir, mode="append")

    _wait_until_latest_version_is_older_than(ds, 0.001)

    # trigger cleanup
    lance.write_dataset(table, base_dir, mode="append")
    dataset = lance.dataset(base_dir)
    assert len(dataset.versions()) == 2


def test_access_config(tmp_path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"
    ds = lance.write_dataset(table, base_dir, mode="create")
    ds.update_config({"test_key": "test_value"})
    config_value = ds.config()["test_key"]
    assert config_value == "test_value"
    assert 1 == len(ds.config())

    ds.delete_config_keys(["test_key"])
    assert 0 == len(ds.config())


def test_auto_cleanup_invalid(tmp_path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"
    auto_cleanup_options = AutoCleanupConfig(
        interval=1,
        older_than_seconds=1,
    )
    lance.write_dataset(table, base_dir, mode="create")
    lance.write_dataset(
        table, base_dir, auto_cleanup_options=auto_cleanup_options, mode="append"
    )
    lance.write_dataset(
        table, base_dir, auto_cleanup_options=auto_cleanup_options, mode="append"
    )

    dataset = lance.dataset(base_dir)
    assert "lance.auto_cleanup.interval" not in dataset.config()
    assert "lance.auto_cleanup.older_than" not in dataset.config()

    lance.write_dataset(
        table, base_dir, auto_cleanup_options=auto_cleanup_options, mode="append"
    )
    assert len(dataset.versions()) == 4


def test_enable_disable_auto_cleanup(tmp_path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"
    ds = lance.write_dataset(table, base_dir, mode="create")
    auto_cleanup_options = AutoCleanupConfig(
        interval=1,
        older_than_seconds=1,
    )
    # enable auto cleanup
    ds.optimize.enable_auto_cleanup(auto_cleanup_options)
    lance.write_dataset(table, base_dir, mode="append")
    lance.write_dataset(table, base_dir, mode="append")
    lance.write_dataset(table, base_dir, mode="append")

    _wait_until_latest_version_is_older_than(ds, 1)

    # trigger cleanup
    lance.write_dataset(table, base_dir, mode="append")
    assert len(ds.versions()) == 2

    # this is a transactional commit, so will increase a version
    ds.optimize.disable_auto_cleanup()
    assert "lance.auto_cleanup.interval" not in ds.config()
    assert "lance.auto_cleanup.older_than" not in ds.config()

    lance.write_dataset(table, base_dir, mode="append")
    lance.write_dataset(table, base_dir, mode="append")
    lance.write_dataset(table, base_dir, mode="append")

    _wait_until_latest_version_is_older_than(ds, 1)

    # wait to see if cleanup would be trigger
    lance.write_dataset(table, base_dir, mode="append")

    assert len(ds.versions()) == 7


@pytest.mark.parametrize("shorthand", [False, True])
def test_disable_retention_auto_cleanup(tmp_path: Path, shorthand: bool):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    ds = lance.write_dataset(table, tmp_path, mode="create")
    config = {"lance.auto_cleanup.policy_interval": "1"}
    if shorthand:
        config["lance.auto_cleanup.keep_one.per_interval"] = "1day"
        config["lance.auto_cleanup.keep_one.older_than"] = "2days"
    else:
        config["lance.auto_cleanup.policy"] = json.dumps(
            {"rules": [{"type": "remove_all", "older_than": "0s"}]}
        )
    ds.update_config(config)
    ds = lance.dataset(tmp_path)

    ds.optimize.disable_auto_cleanup()
    ds = lance.dataset(tmp_path)
    assert not any(key.startswith("lance.auto_cleanup.") for key in ds.config())
    before = [version["version"] for version in ds.versions()]

    for _ in range(4):
        lance.write_dataset(table, tmp_path, mode="append")

    assert [
        version["version"] for version in lance.dataset(tmp_path).versions()
    ] == list(range(before[0], before[-1] + 5))


def test_cleanup_with_rate_limit(tmp_path):
    """Test that cleanup_old_versions works with delete_rate_limit parameter."""
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"

    lance.write_dataset(table, base_dir, mode="create")
    lance.write_dataset(table, base_dir, mode="overwrite")
    lance.write_dataset(table, base_dir, mode="overwrite")
    lance.write_dataset(table, base_dir, mode="overwrite")

    dataset = lance.dataset(base_dir)
    latest_version_timestamp = dataset.versions()[-1]["timestamp"]
    now = (
        datetime.now(latest_version_timestamp.tzinfo)
        if latest_version_timestamp.tzinfo is not None
        else datetime.now()
    )

    start = time.time_ns()
    # Cleanup with a rate limit should still remove old versions correctly
    stats = dataset.cleanup_old_versions(
        older_than=(now - latest_version_timestamp),
        delete_rate_limit=1,
        delete_concurrency=2,
    )
    finished = time.time_ns()

    assert stats.old_versions == 3
    assert stats.bytes_removed > 0
    assert (finished - start) >= 2_000_000_000  # 2s


@pytest.mark.parametrize("as_transaction", [False, True])
def test_create_from_commit(tmp_path: Path, as_transaction: bool):
    metadata = {b"source": b"user metadata"}
    table = pa.Table.from_pydict(
        {"a": range(100), "b": range(100)}
    ).replace_schema_metadata(metadata)
    base_dir = tmp_path / "test"
    fragments = [
        lance.fragment.LanceFragment.create(base_dir, table.slice(offset, 50))
        for offset in (0, 50)
    ]
    with pytest.raises(ValueError, match="was not found"):
        lance.dataset(base_dir, session=lance.Session())

    operation = lance.LanceOperation.Overwrite(table.schema, fragments)
    transaction = lance.Transaction(0, operation) if as_transaction else operation
    dataset = lance.LanceDataset.commit(base_dir, transaction, enable_table_uuid=True)
    assert isinstance(dataset.uuid, uuid.UUID)
    tbl = dataset.to_table()
    assert tbl == table
    assert len(dataset.get_fragments()) == 2
    assert dataset.schema.metadata == metadata
    reopened = lance.dataset(base_dir, session=lance.Session())
    assert reopened.version == 1
    assert reopened.to_table().equals(table, check_metadata=True)


def test_overwrite_rejects_invalid_initial_bases(tmp_path: Path):
    table = pa.table({"id": [1, 2]})
    dataset = lance.write_dataset(table, tmp_path)
    base = lance.DatasetBasePath(str(tmp_path / "base"), id=1)
    operation = lance.LanceOperation.Overwrite(
        table.schema, [], initial_bases=[base, "invalid"]
    )

    with pytest.raises(TypeError, match="DatasetBasePath"):
        lance.LanceDataset.commit(tmp_path, operation, read_version=dataset.version)

    reopened = lance.dataset(tmp_path, session=lance.Session())
    assert reopened.version == dataset.version
    assert reopened.to_table() == table


def test_strict_overwrite(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"

    fragment = lance.fragment.LanceFragment.create(base_dir, table)
    operation = lance.LanceOperation.Overwrite(table.schema, [fragment])
    dataset_v1 = lance.LanceDataset.commit(base_dir, operation, max_retries=0)
    lance.LanceDataset.commit(
        base_dir, operation, read_version=dataset_v1.version, max_retries=0
    )
    with pytest.raises(
        OSError, match=f"Commit conflict for version {dataset_v1.version + 1}"
    ) as exc_info:
        lance.LanceDataset.commit(
            base_dir, operation, read_version=dataset_v1.version, max_retries=0
        )
    # CommitConflict means commit-step retries were exhausted; it is safe to retry.
    assert exc_info.value.retryable is True


def test_fragment_object_metadata_round_trips_through_append(tmp_path: Path):
    """A fragment's generic metadata map crosses Python -> Rust -> Python intact."""
    import dataclasses

    table = pa.Table.from_pydict({"a": range(10)})
    base_dir = tmp_path / "fragment_metadata"
    dataset = lance.write_dataset(table, base_dir)

    metadata = {
        "org.example.cluster.bucket": "3",
        "org.example.unknown": "  opaque value: 東京  ",
        "org.example.empty": "",
    }
    fragment = lance.fragment.LanceFragment.create(base_dir, table)
    assert fragment.clustering_id is None
    assert fragment.metadata == {}
    stamped = dataclasses.replace(fragment, metadata=metadata)

    dataset = lance.LanceDataset.commit(
        dataset, lance.LanceOperation.Append([stamped]), read_version=dataset.version
    )
    committed = [f.metadata for f in dataset.get_fragments()]
    assert committed[0].metadata == {}
    assert committed[1].metadata == metadata
    assert committed[1].clustering_id is None

    # Operations on the same fragment keep the map.
    dataset.delete("a = 3")
    kept = dataset.get_fragments()[1].metadata
    assert kept.metadata == metadata
    assert kept.deletion_file is not None


def test_nonzero_clustering_reference_reaches_rust_validation(tmp_path: Path):
    """A nonzero clustering_id crosses Python -> Rust on fragments and indices.

    No definition can exist in a table created from Python yet, so the manifest
    validation error is the evidence that the reference arrived in Rust.
    """
    import dataclasses

    from lance._dataset.index import Index

    table = pa.Table.from_pydict({"a": range(10)})
    base_dir = tmp_path / "clustering_reference"
    dataset = lance.write_dataset(table, base_dir)

    fragment = dataclasses.replace(
        lance.fragment.LanceFragment.create(base_dir, table), clustering_id=7
    )
    with pytest.raises(OSError, match="references clustering definition 7"):
        lance.LanceDataset.commit(
            dataset,
            lance.LanceOperation.Append([fragment]),
            read_version=dataset.version,
        )

    index = Index(
        uuid="00000000-0000-0000-0000-000000000001",
        name="a_idx",
        fields=[0],
        dataset_version=dataset.version,
        fragment_ids=set(f.fragment_id for f in dataset.get_fragments()),
        index_version=0,
        clustering_id=9,
    )
    with pytest.raises(OSError, match="references clustering definition 9"):
        lance.LanceDataset.commit(
            dataset,
            lance.LanceOperation.CreateIndex(new_indices=[index], removed_indices=[]),
            read_version=dataset.version,
        )


def test_commit_timeout(tmp_path: Path):
    from datetime import timedelta

    table = pa.Table.from_pydict({"a": range(10)})
    base_dir = tmp_path / "timeout"
    dataset = lance.write_dataset(table, base_dir)

    fragment = lance.fragment.LanceFragment.create(base_dir, table)
    append = lance.LanceOperation.Append([fragment])

    # A zero duration reaches Rust and is rejected as invalid input.
    with pytest.raises(OSError, match="non-zero"):
        lance.LanceDataset.commit(
            dataset, append, read_version=1, commit_timeout=timedelta(0)
        )

    # A negative duration is rejected by PyO3's timedelta -> Duration conversion.
    with pytest.raises(ValueError):
        lance.LanceDataset.commit(
            dataset, append, read_version=1, commit_timeout=timedelta(seconds=-1)
        )

    # None disables the timeout.
    dataset_no_timeout = lance.LanceDataset.commit(
        dataset, append, read_version=1, commit_timeout=None
    )
    assert dataset_no_timeout.version == dataset.version + 1

    # Explicit positive timeout works.
    fragment2 = lance.fragment.LanceFragment.create(base_dir, table)
    append2 = lance.LanceOperation.Append([fragment2])
    dataset_with_timeout = lance.LanceDataset.commit(
        dataset_no_timeout,
        append2,
        read_version=dataset_no_timeout.version,
        commit_timeout=timedelta(minutes=1),
    )
    assert dataset_with_timeout.version == dataset_no_timeout.version + 1

    # Timeout *firing* behavior is covered by the Rust test
    # `test_commit_timeout_triggers`, which uses a throttled store for a
    # reliable trigger; reproducing it from Python without exposing
    # throttling would be flaky on fast runners.


def test_append_with_commit(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"

    dataset = lance.write_dataset(table, base_dir)

    fragment = lance.fragment.LanceFragment.create(base_dir, table)
    append = lance.LanceOperation.Append([fragment])

    with pytest.raises(ValueError):
        # Must specify read version
        dataset = lance.LanceDataset.commit(dataset, append)

    dataset = lance.LanceDataset.commit(dataset, append, read_version=1)

    tbl = dataset.to_table()

    expected = pa.Table.from_pydict(
        {
            "a": list(range(100)) + list(range(100)),
            "b": list(range(100)) + list(range(100)),
        }
    )
    assert tbl == expected


def test_distributed_append_visibility(tmp_path):
    seed = pa.table({"key": [0]})
    base = lance.write_dataset(seed, tmp_path)
    fragments = []
    observers = []
    for keys in ([1, 2], [3, 4]):
        fragments.append(
            lance.fragment.LanceFragment.create(tmp_path, pa.table({"key": keys}))
        )
        observer = lance.dataset(tmp_path, session=lance.Session())
        assert observer.version == base.version
        assert observer.to_table() == seed
        observers.append(observer)

    committed = lance.LanceDataset.commit(
        base, lance.LanceOperation.Append(fragments), read_version=base.version
    )
    latest = lance.dataset(tmp_path, session=lance.Session())
    assert latest.version == committed.version == base.version + 1
    assert latest.to_table().sort_by("key") == pa.table({"key": range(5)})
    for observer in observers:
        assert observer.to_table() == seed


@pytest.mark.parametrize("property_name", [None, "job_id"])
def test_commit_rejects_mismatched_read_version(tmp_path: Path, property_name):
    txn = lance.Transaction(
        1, lance.LanceOperation.Append([]), transaction_properties={"job_id": "a"}
    )
    with pytest.raises(ValueError, match=r"read_version .* does not match Transaction"):
        lance.LanceDataset.commit(
            tmp_path, txn, read_version=0, append_idempotency_property=property_name
        )


def _branch_with_rows(main, ids):
    branch = main.create_branch("x")
    return lance.write_dataset(pa.table({"id": ids}), branch, mode="append")


@pytest.mark.parametrize("as_transaction", [False, True])
def test_commit_read_snapshot_rejects_recreated_branch(tmp_path: Path, as_transaction):
    # https://github.com/lance-format/lance/issues/12957
    main = lance.write_dataset(pa.table({"id": [0, 1, 2]}), tmp_path)
    old_x = _branch_with_rows(main, [100, 101])
    snapshot = old_x.read_snapshot()
    operation = lance.LanceOperation.Delete(
        updated_fragments=[],
        deleted_fragment_ids=[old_x.get_fragments()[-1].fragment_id],
        predicate="id >= 100",
    )
    if as_transaction:
        operation = lance.Transaction(snapshot.version, operation)

    main = lance.dataset(tmp_path)
    main.branches.delete("x")
    new_x = _branch_with_rows(main, [200, 201])
    assert new_x.version == snapshot.version

    fresh_x = lance.dataset(tmp_path).checkout_version(("x", None))
    with pytest.raises(OSError, match="branch x was deleted and recreated"):
        lance.LanceDataset.commit(fresh_x, operation, read_version=snapshot)

    latest = lance.dataset(tmp_path).checkout_version(("x", None))
    assert latest.version == new_x.version
    assert sorted(latest.to_table()["id"].to_pylist()) == [0, 1, 2, 200, 201]


@pytest.mark.parametrize("enable_table_uuid", [False, True])
def test_commit_read_snapshot_rejects_recreated_main(tmp_path: Path, enable_table_uuid):
    uri = tmp_path / "data.lance"
    table = pa.table({"id": [0]})
    old = lance.write_dataset(table, uri, enable_table_uuid=enable_table_uuid)
    snapshot = old.read_snapshot()
    shutil.rmtree(uri)
    new = lance.write_dataset(table, uri, enable_table_uuid=enable_table_uuid)
    append = lance.LanceOperation.Append(lance.fragment.write_fragments(table, new))
    with pytest.raises(OSError, match="recreated|table identity"):
        lance.LanceDataset.commit(uri, append, read_version=snapshot)
    assert lance.dataset(uri).version == 1


def test_read_snapshot_of_unpickled_dataset(tmp_path: Path):
    # A pickled dataset carries its manifest, but looks up its branch again.
    main = lance.write_dataset(pa.table({"id": [0]}), tmp_path)
    old_x = _branch_with_rows(main, [1])
    pickled = pickle.dumps(old_x)
    assert pickle.loads(pickled).read_snapshot() == old_x.read_snapshot()

    main.branches.delete("x")
    _branch_with_rows(main, [2])
    with pytest.raises(ValueError, match="branch x was deleted and recreated"):
        pickle.loads(pickled).read_snapshot()


def test_read_snapshot_commits_from_another_process(tmp_path: Path):
    uri = tmp_path / "data.lance"
    main = lance.write_dataset(pa.table({"id": [0, 1, 2]}), uri, enable_table_uuid=True)
    branch = _branch_with_rows(main, [100, 101])
    snapshot = branch.read_snapshot()
    assert (snapshot.version, snapshot.branch) == (2, "x")
    assert repr(snapshot) == "ReadSnapshot(version=2, branch='x')"
    assert snapshot == branch.read_snapshot()
    assert snapshot != main.read_snapshot()
    assert pickle.loads(pickle.dumps(snapshot)) == snapshot

    delete = lance.LanceOperation.Delete(
        updated_fragments=[],
        deleted_fragment_ids=[branch.get_fragments()[-1].fragment_id],
        predicate="id >= 100",
    )
    job = tmp_path / "job.pickle"
    job.write_bytes(pickle.dumps((delete, snapshot)))
    # The worker imports nothing from lance before it loads the snapshot.
    script = textwrap.dedent(
        """
        import pickle, sys

        uri, job = sys.argv[1:]
        with open(job, "rb") as f:
            operation, snapshot = pickle.load(f)

        import lance

        ds = lance.dataset(uri).checkout_version((snapshot.branch, None))
        lance.LanceDataset.commit(ds, operation, read_version=snapshot)
        """
    )
    subprocess.run(
        [sys.executable, "-c", script, str(uri), str(job)], check=True, timeout=60
    )

    latest = lance.dataset(uri).checkout_version(("x", None))
    assert latest.version == 3
    assert sorted(latest.to_table()["id"].to_pylist()) == [0, 1, 2]


def test_commit_read_snapshot_with_arrow_schema(tmp_path: Path):
    # An Arrow schema is resolved against the read version before the commit.
    main = lance.write_dataset(pa.table({"id": [0]}), tmp_path)
    old_x = _branch_with_rows(main, [1])
    snapshot = old_x.read_snapshot()
    main.branches.delete("x")
    new_x = main.create_branch("x")
    assert new_x.version < snapshot.version

    overwrite = lance.LanceOperation.Overwrite(pa.schema({"id": pa.int64()}), [])
    with pytest.raises(OSError, match="branch x was deleted and recreated"):
        lance.LanceDataset.commit(new_x, overwrite, read_version=snapshot)


def test_commit_rejects_incompatible_read_snapshot(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"id": [0]}), tmp_path)
    ds = lance.write_dataset(pa.table({"id": [1]}), ds, mode="append")
    append = lance.LanceOperation.Append([])
    with pytest.raises(ValueError, match=r"read_version \(2\) does not match"):
        lance.LanceDataset.commit(
            ds, lance.Transaction(1, append), read_version=ds.read_snapshot()
        )
    with pytest.raises(OSError, match="does not support a read snapshot"):
        lance.LanceDataset.commit(
            ds, append, read_version=ds.read_snapshot(), detached=True
        )
    assert lance.dataset(tmp_path).version == 2


def _stage_append_id(dataset, row_id, **properties):
    fragments = lance.fragment.write_fragments(pa.table({"id": [row_id]}), dataset)
    return lance.Transaction(
        dataset.version,
        lance.LanceOperation.Append(fragments),
        transaction_properties=properties,
    )


def test_append_idempotency(tmp_path: Path):
    base = lance.write_dataset(pa.table({"id": [0]}), tmp_path)

    first = _stage_append_id(base, 1, job_id="a")
    second = _stage_append_id(base, 2, job_id="b")
    commit = lance.LanceDataset.commit
    assert commit(base, first, append_idempotency_property="job_id").version == 2
    assert commit(base, second, append_idempotency_property="job_id").version == 3

    with pytest.raises(lance.AppendAlreadyCommittedError) as exc:
        commit(
            tmp_path,
            _stage_append_id(base, 3, job_id="a"),
            read_version=base.version,
            append_idempotency_property="job_id",
        )
    assert exc.value.committed_version == 2
    latest = lance.dataset(tmp_path)
    assert latest.version == 3
    assert sorted(latest.to_table()["id"].to_pylist()) == [0, 1, 2]


def test_append_idempotency_on_diverged_branches(tmp_path):
    seed = pa.table({"id": [0]})
    main = lance.write_dataset(seed, tmp_path)
    branch = main.create_branch("dev", main.version)
    # Give the same logical key different winning versions on the two branches.
    lance.write_dataset(pa.table({"id": [5]}), branch, mode="append")
    commit = lance.LanceDataset.commit
    for target, row_id, version in [(main, 11, 2), (branch, 22, 3)]:
        txn = _stage_append_id(target, row_id, job_id="load")
        result = commit(target, txn, append_idempotency_property="job_id")
        assert result.version == version

    for name, target, version, ids in [
        (None, main, 2, [0, 11]),
        ("dev", branch, 3, [0, 5, 22]),
    ]:
        replay = _stage_append_id(target, 99, job_id="load")
        with pytest.raises(lance.AppendAlreadyCommittedError) as err:
            commit(target, replay, append_idempotency_property="job_id")
        assert err.value.committed_version == version
        latest = lance.dataset(tmp_path).checkout_version((name, None))
        assert latest.version == version
        assert latest.to_table().sort_by("id") == pa.table({"id": ids})
        assert target.to_table() == seed


@pytest.mark.parametrize("earlier", ["other_property", "non_append"])
def test_append_idempotency_matches_operation_and_property(tmp_path, earlier):
    base = lance.write_dataset(pa.table({"id": [0]}), tmp_path)
    commit = lance.LanceDataset.commit
    if earlier == "other_property":
        other = _stage_append_id(base, 1, producer_id="load")
        commit(base, other, append_idempotency_property="producer_id")
        expected_ids = [0, 1, 2]
    else:
        operation = lance.LanceOperation.UpdateConfig(
            table_metadata_updates=lance.LanceOperation.UpdateMap({"note": "kept"})
        )
        commit(
            base,
            lance.Transaction(
                base.version, operation, transaction_properties={"job_id": "load"}
            ),
        )
        expected_ids = [0, 2]

    txn = _stage_append_id(base, 2, job_id="load")
    winner = commit(base, txn, append_idempotency_property="job_id")
    assert winner.version == base.version + 2
    with pytest.raises(lance.AppendAlreadyCommittedError) as err:
        commit(base, txn, append_idempotency_property="job_id")
    assert err.value.committed_version == winner.version
    latest = lance.dataset(tmp_path)
    assert latest.version == winner.version
    assert latest.to_table().sort_by("id") == pa.table({"id": expected_ids})
    if earlier == "non_append":
        assert latest.metadata["note"] == "kept"


@pytest.mark.parametrize("remove_winner", [False, True], ids=["known", "unknown"])
def test_append_replay_with_a_gap_in_history(tmp_path, remove_winner):
    base = lance.write_dataset(pa.table({"id": [0]}), tmp_path)
    other = lance.write_dataset(pa.table({"id": [1]}), tmp_path, mode="append")
    txn = _stage_append_id(base, 2, job_id="load")
    commit = lance.LanceDataset.commit
    winner = commit(base, txn, append_idempotency_property="job_id")
    head = lance.write_dataset(pa.table({"id": [3]}), tmp_path, mode="append")
    expired = winner.version if remove_winner else other.version
    assert head.cleanup_old_versions(versions=[expired]).old_versions == 1

    reader = lance.dataset(tmp_path, session=lance.Session())
    if remove_winner:
        with pytest.raises(
            lance.commit.CommitConflictError, match="missing at versions"
        ):
            commit(reader, txn, append_idempotency_property="job_id")
    else:
        with pytest.raises(lance.AppendAlreadyCommittedError) as err:
            commit(reader, txn, append_idempotency_property="job_id")
        assert err.value.committed_version == winner.version
    latest = lance.dataset(tmp_path)
    assert latest.version == head.version
    assert latest.to_table().sort_by("id") == pa.table({"id": [0, 1, 2, 3]})


def _create_val_index(dataset):
    dataset.create_scalar_index("val", "BTREE", name="val_idx")


def _replace_vec_index(dataset):
    dataset.create_index(
        "vec", "IVF_FLAT", num_partitions=1, name="vec_idx", replace=True
    )


@pytest.mark.parametrize(
    "before, in_gap, stale_op, refused",
    [
        pytest.param(
            None, _create_val_index, _create_val_index, True, id="same_index_created"
        ),
        pytest.param(
            _create_val_index,
            lambda ds: ds.optimize.compact_files(),
            lambda ds: ds.drop_index("val_idx"),
            True,
            id="index_remapped_then_dropped",
        ),
        pytest.param(
            None,
            lambda ds: ds.drop_columns(["val"]),
            _create_val_index,
            True,
            id="column_dropped",
        ),
        pytest.param(
            None,
            lambda ds: ds.alter_columns({"path": "val", "data_type": pa.int32()}),
            _create_val_index,
            True,
            id="column_cast",
        ),
        pytest.param(
            _replace_vec_index,
            _replace_vec_index,
            _replace_vec_index,
            True,
            id="vector_index_replaced",
        ),
        pytest.param(
            None,
            lambda ds: ds.create_scalar_index("id", "BTREE", name="id_idx"),
            _create_val_index,
            False,
            id="other_index_created",
        ),
        pytest.param(
            None,
            lambda ds: ds.alter_columns({"path": "val", "name": "value"}),
            _create_val_index,
            False,
            id="column_renamed",
        ),
    ],
)
def test_index_commit_with_a_gap_in_history(
    tmp_path, before, in_gap, stale_op, refused
):
    # A cleaned-up version hides its transaction from a commit that read an
    # earlier version. An index commit must not land over an index or a column
    # that such a version changed.
    rows = 24
    table = pa.table(
        {
            "id": range(rows),
            "val": [10 * i for i in range(rows)],
            "vec": pa.array(
                [[float(i), 0.0, 0.0, 1.0] for i in range(rows)],
                pa.list_(pa.float32(), 4),
            ),
        }
    )
    stale = lance.write_dataset(table, tmp_path, max_rows_per_file=8)
    if before is not None:
        before(stale)
        stale = lance.dataset(tmp_path)
    in_gap(lance.dataset(tmp_path))
    hidden = list(range(stale.version + 1, lance.dataset(tmp_path).version + 1))
    lance.dataset(tmp_path).update_config({"note": "kept"})
    head = lance.dataset(tmp_path)
    assert head.cleanup_old_versions(versions=hidden).old_versions == len(hidden)

    if refused:
        with pytest.raises(lance.commit.CommitConflictError, match="cleaned up"):
            stale_op(stale)
        assert lance.dataset(tmp_path).version == head.version
        return

    stale_op(stale)
    latest = lance.dataset(tmp_path)
    assert latest.version == head.version + 1
    assert "val_idx" in {index.name for index in latest.describe_indices()}
    latest.validate()
    column = "value" if "value" in latest.schema.names else "val"
    assert latest.to_table(filter=f"{column} = 30")["id"].to_pylist() == [3]


@pytest.mark.parametrize("removal", ["delete", "restore"])
def test_append_replay_after_removing_the_winning_rows(tmp_path, removal):
    base = lance.write_dataset(pa.table({"id": [0]}), tmp_path)
    commit = lance.LanceDataset.commit
    winner = commit(
        base,
        _stage_append_id(base, 1, job_id="load"),
        append_idempotency_property="job_id",
    )
    if removal == "delete":
        lance.dataset(tmp_path).delete("id = 1")
    else:
        lance.dataset(tmp_path, version=base.version).restore()
    head = lance.write_dataset(pa.table({"id": [2]}), tmp_path, mode="append")

    with pytest.raises(lance.AppendAlreadyCommittedError) as err:
        commit(
            base,
            _stage_append_id(base, 99, job_id="load"),
            append_idempotency_property="job_id",
        )
    assert err.value.committed_version == winner.version
    latest = lance.dataset(tmp_path)
    assert latest.version == head.version
    assert latest.to_table().sort_by("id") == pa.table({"id": [0, 2]})
    assert winner.to_table().sort_by("id") == pa.table({"id": [0, 1]})


def test_append_idempotency_requires_transaction_property(tmp_path: Path):
    base = lance.write_dataset(pa.table({"id": [0]}), tmp_path)
    fragments = lance.fragment.write_fragments(pa.table({"id": [1]}), base)
    append = lance.LanceOperation.Append(fragments)
    with pytest.raises(ValueError, match="requires a Transaction"):
        lance.LanceDataset.commit(
            base,
            append,
            read_version=base.version,
            append_idempotency_property="job_id",
        )
    with pytest.raises(OSError, match="nonempty transaction property"):
        lance.LanceDataset.commit(
            base,
            lance.Transaction(base.version, append),
            append_idempotency_property="job_id",
        )
    assert lance.dataset(tmp_path).version == 1


@pytest.mark.parametrize("winner", ["append", "overwrite", "restore"])
@pytest.mark.parametrize("newer_first", [False, True])
def test_mixed_version_append_batch_after_intervening_commit(
    tmp_path, winner, newer_first
):
    seed = lance.write_dataset(pa.table({"id": [0]}), tmp_path)
    before = lance.write_dataset(pa.table({"id": [1]}), tmp_path, mode="append")
    old = _stage_append_id(before, 10)
    if winner == "restore":
        seed.restore()
        winning_ids = [0]
    elif winner == "overwrite":
        lance.write_dataset(pa.table({"id": [5, 6]}), tmp_path, mode="overwrite")
        winning_ids = [5, 6]
    else:
        lance.write_dataset(pa.table({"id": [2]}), tmp_path, mode="append")
        winning_ids = [0, 1, 2]

    after = lance.dataset(tmp_path)
    new = _stage_append_id(after, 20)
    members = [new, old] if newer_first else [old, new]
    if winner == "append":
        result = lance.LanceDataset.commit_batch(after, members)
        assert result["merged"].read_version == before.version
        expected_version = after.version + 1
        expected_ids = [*winning_ids, 10, 20]
    else:
        with pytest.raises(lance.commit.CommitConflictError):
            lance.LanceDataset.commit_batch(after, members)
        expected_version = after.version
        expected_ids = winning_ids

    latest = lance.dataset(tmp_path)
    assert latest.version == expected_version
    assert latest.to_table().sort_by("id") == pa.table({"id": expected_ids})
    assert after.to_table().sort_by("id") == pa.table({"id": winning_ids})
    assert before.to_table().sort_by("id") == pa.table({"id": [0, 1]})


def test_commit_batch_append():
    data1 = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    dataset = lance.write_dataset(data1, "memory://test")

    data2 = pa.Table.from_pydict({"a": range(100, 200), "b": range(100, 200)})
    fragments2 = lance.fragment.write_fragments(data2, dataset)
    op2 = lance.LanceOperation.Append(fragments2)
    txn2 = lance.Transaction(1, op2)
    data3 = pa.Table.from_pydict({"a": range(200, 300), "b": range(200, 300)})
    fragments3 = lance.fragment.write_fragments(data3, dataset)
    op3 = lance.LanceOperation.Append(fragments3)
    txn3 = lance.Transaction(2, op3)

    result = lance.LanceDataset.commit_batch(dataset, [txn2, txn3])
    dataset = result["dataset"]
    assert dataset.version == 2
    assert dataset.checkout_version(1).version == 1
    assert len(dataset.get_fragments()) == 3
    assert dataset.to_table() == pa.concat_tables([data1, data2, data3])
    merged_txn = result["merged"]
    assert isinstance(merged_txn, lance.Transaction)
    assert isinstance(merged_txn.operation, lance.LanceOperation.Append)
    assert merged_txn.operation.fragments == fragments2 + fragments3


def test_delete_with_commit(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"

    lance.write_dataset(table, base_dir)
    lance.write_dataset(table, base_dir, mode="append")

    half_table = pa.Table.from_pydict({"a": range(50), "b": range(50)})

    fragments = lance.dataset(base_dir).get_fragments()

    updated_fragment = fragments[0].delete("a >= 50")
    delete = lance.LanceOperation.Delete(
        [updated_fragment], [fragments[1].fragment_id], "hello"
    )

    dataset = lance.LanceDataset.commit(base_dir, delete, read_version=2)

    tbl = dataset.to_table()
    assert tbl == half_table


def test_count_deleted_rows(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"

    dataset = lance.write_dataset(table, base_dir)
    dataset.delete("a >= 50")

    assert dataset.stats.dataset_stats()["num_deleted_rows"] == 50


def test_restore_with_commit(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"

    lance.write_dataset(table, base_dir)
    lance.write_dataset(table, base_dir, mode="append")

    restore = lance.LanceOperation.Restore(1)
    dataset = lance.LanceDataset.commit(base_dir, restore)

    tbl = dataset.to_table()
    assert tbl == table


def test_merge_insert_visibility_before_and_after_commit(tmp_path):
    old = pa.table({"id": [1, 2, 3], "value": ["a", "b", "c"]})
    new = pa.table({"id": [2, 3, 4], "value": ["B", "c", "d"]})
    base = lance.write_dataset(old, tmp_path, max_rows_per_file=2)
    transaction, stats = (
        base.merge_insert("id")
        .when_matched_update_all("target.value != source.value")
        .when_not_matched_insert_all()
        .when_not_matched_by_source_delete()
        .execute_uncommitted(new)
    )
    check_merge_stats(stats, (1, 1, 1))
    observer = lance.dataset(tmp_path, session=lance.Session())
    assert observer.version == base.version
    assert observer.to_table().sort_by("id") == old
    committed = lance.LanceDataset.commit(base, transaction)
    assert observer.to_table().sort_by("id") == old
    latest = lance.dataset(tmp_path, session=lance.Session())
    assert latest.version == committed.version == observer.version + 1
    assert latest.to_table().sort_by("id") == new


@pytest.mark.parametrize("reset", ["overwrite", "restore"])
def test_staged_three_action_merge_across_reset(tmp_path: Path, reset):
    from lance.commit import CommitConflictError

    original = _history_table({1: 10, 2: 20, 3: 30})
    base = lance.write_dataset(original, tmp_path, max_rows_per_file=2)
    restore_target = base.version
    base.create_scalar_index("id", "BTREE")
    source = _history_table({2: 200, 3: 30, 4: 400})

    def merge(ds):
        return (
            ds.merge_insert("id")
            .when_matched_update_all("target.value != source.value")
            .when_not_matched_insert_all()
            .when_not_matched_by_source_delete("id < 9")
        )

    pending, stats = merge(base).execute_uncommitted(source)
    check_merge_stats(stats, (1, 1, 1))
    if reset == "overwrite":
        winning = _history_table({1: 100, 4: 40, 5: 50})
        writer = lance.write_dataset(winning, tmp_path, mode="overwrite")
        fresh_counts = (2, 1, 2)
    else:
        writer = lance.dataset(tmp_path, version=restore_target)
        writer.restore()
        winning = original
        fresh_counts = (1, 1, 1)
    tail = _history_table({9: 90})
    writer.insert(tail)
    with pytest.raises(CommitConflictError) as err:
        lance.LanceDataset.commit(tmp_path, pending)
    assert not err.value.retryable
    latest = lance.dataset(tmp_path, session=lance.Session())
    assert latest.version == writer.version
    assert latest.to_table().sort_by("id") == pa.concat_tables([winning, tail])
    assert base.to_table().sort_by("id") == original

    check_merge_stats(merge(latest).execute(source), fresh_counts)
    assert lance.dataset(tmp_path).to_table().sort_by("id") == pa.concat_tables(
        [source, tail]
    )


def test_merge_insert_with_commit():
    table = pa.table({"id": range(10), "updated": [False] * 10})
    dataset = lance.write_dataset(table, "memory://test")

    updates = pa.Table.from_pylist([{"id": 1, "updated": True}])
    transaction, stats = (
        dataset.merge_insert(on="id")
        .when_matched_update_all()
        .execute_uncommitted(updates)
    )

    assert isinstance(stats, dict)
    assert stats["num_updated_rows"] == 1
    assert stats["num_inserted_rows"] == 0
    assert stats["num_deleted_rows"] == 0

    assert isinstance(transaction, lance.Transaction)
    assert isinstance(transaction.operation, lance.LanceOperation.Update)

    dataset = lance.LanceDataset.commit(dataset, transaction)
    assert dataset.to_table().sort_by("id") == pa.table(
        {"id": range(10), "updated": [False] + [True] + [False] * 8}
    )


@pytest.mark.parametrize(
    "handoff,other_id,conflicts",
    [
        ("staged", 0, False),
        ("staged", 2, True),
        ("reader", 0, False),
        ("dataset", 0, False),
        ("legacy", 0, True),
        ("legacy", 4, False),
        ("edited", 1, True),
        ("edited_layout", 0, True),
    ],
)
def test_staged_merge_row_conflicts_after_pickle(
    tmp_path, handoff, other_id, conflicts
):
    from lance.commit import CommitConflictError

    uri = tmp_path / "target"
    ds = lance.write_dataset(
        pa.table({"id": range(6), "value": [0] * 6}), uri, max_rows_per_file=3
    )

    def stage(key):
        source = pa.table({"id": [key], "value": [20]})
        if handoff == "reader":
            source = source.to_reader()
        elif handoff == "dataset":
            source = lance.write_dataset(source, tmp_path / "source")
        return (
            ds.merge_insert("id")
            .when_matched_update_all()
            .execute_uncommitted(source)[0]
        )

    txn = stage(2)
    if handoff == "legacy":
        txn = lance.Transaction(txn.read_version, txn.operation, txn.uuid)
    elif handoff == "edited":
        txn.operation = stage(1).operation
    elif handoff == "edited_layout":
        txn.operation.updated_fragments[0].physical_rows += 1
    txn = pickle.loads(pickle.dumps(txn))
    ds.delete(f"id = {other_id}")
    if conflicts:
        with pytest.raises(CommitConflictError):
            lance.LanceDataset.commit(uri, txn)
        assert lance.dataset(uri).version == ds.version
    else:
        lance.LanceDataset.commit(uri, txn)
    result = lance.dataset(uri).to_table().sort_by("id")
    ids = [key for key in range(6) if key != other_id]
    assert result == pa.table(
        {"id": ids, "value": [20 if key == 2 and not conflicts else 0 for key in ids]}
    )


@pytest.fixture
def keyed_merge_schema():
    return pa.schema(
        [
            pa.field(
                "id",
                pa.int32(),
                nullable=False,
                metadata={b"lance-schema:unenforced-primary-key": b"true"},
            ),
            pa.field("value", pa.int32(), nullable=False),
        ]
    )


def test_staged_merge_untracked_inserts_keep_fragment_conflict(tmp_path):
    from lance.commit import CommitConflictError

    ds = lance.write_dataset(pa.table({"id": [0, 1, 2], "value": [0, 0, 0]}), tmp_path)
    builder = (
        ds.merge_insert("id").when_matched_update_all().when_not_matched_insert_all()
    )

    def stage(key):
        txn, _ = builder.execute_uncommitted(
            pa.table({"id": [key, 3], "value": [key + 1] * 2})
        )
        return pickle.loads(pickle.dumps(txn))

    first, second = stage(0), stage(1)
    current = lance.LanceDataset.commit(tmp_path, first)
    with pytest.raises(CommitConflictError):
        lance.LanceDataset.commit(tmp_path, second)
    assert lance.dataset(tmp_path).version == current.version
    assert current.to_table().sort_by("id").to_pydict() == {
        "id": [0, 1, 2, 3],
        "value": [1, 0, 0, 1],
    }


@pytest.mark.parametrize(
    "updated_key, delete_key, restore, legacy",
    [
        pytest.param(1, None, True, False, id="same_fragment"),
        pytest.param(3, None, True, False, id="other_fragment"),
        pytest.param(3, 4, True, False, id="two_concurrent_deletes"),
        pytest.param(3, None, True, True, id="legacy_other_fragment"),
        pytest.param(3, 4, False, False, id="disjoint_delete"),
        pytest.param(3, 2, False, False, id="other_fragment_preserves_deletions"),
    ],
)
def test_staged_merge_conflicts_when_an_inserted_key_is_revived(
    tmp_path, keyed_merge_schema, updated_key, delete_key, restore, legacy
):
    from lance.commit import CommitConflictError

    schema = keyed_merge_schema
    initial = pa.table({"id": range(6), "value": [0] * 6}, schema=schema)
    ds = lance.write_dataset(initial, tmp_path, max_rows_per_file=3)
    original = ds.get_fragments()[0].metadata
    ds.delete("id = 0")
    txn, stats = (
        ds.merge_insert("id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute_uncommitted(
            pa.table({"id": [0, updated_key], "value": [10, 20]}, schema=schema)
        )
    )
    assert stats["num_inserted_rows"] == stats["num_updated_rows"] == 1
    assert txn.operation.inserted_rows_filter is not None
    if legacy:
        txn = lance.Transaction(txn.read_version, txn.operation, txn.uuid)
    if delete_key is not None:
        ds.delete(f"id = {delete_key}")
    if restore:
        restored = lance.LanceDataset.commit(
            tmp_path,
            lance.LanceOperation.Delete([original], [], ""),
            read_version=ds.version,
        )
        with pytest.raises(CommitConflictError):
            lance.LanceDataset.commit(tmp_path, pickle.loads(pickle.dumps(txn)))
        assert lance.dataset(tmp_path).version == restored.version
    else:
        lance.LanceDataset.commit(tmp_path, pickle.loads(pickle.dumps(txn)))
    ids = [key for key in range(6) if key != delete_key]
    changes = {} if restore else {0: 10, updated_key: 20}
    assert lance.dataset(tmp_path).to_table().sort_by("id") == pa.table(
        {"id": ids, "value": [changes.get(key, 0) for key in ids]}, schema=schema
    )


@pytest.mark.parametrize(
    "updated_key,keep_deleted,restore,include_key,allow_insert",
    [
        pytest.param(1, False, True, True, True, id="same_fragment_empty_mask"),
        pytest.param(4, True, True, True, True, id="other_fragment_nonempty_mask"),
        pytest.param(1, False, False, True, True, id="disjoint_rewrite"),
        pytest.param(1, False, True, False, False, id="update_only"),
        pytest.param(4, True, True, False, True, id="upsert_without_inserts"),
    ],
)
def test_staged_merge_after_relocated_key(
    tmp_path,
    keyed_merge_schema,
    updated_key,
    keep_deleted,
    restore,
    include_key,
    allow_insert,
):
    from lance.commit import CommitConflictError

    def table(keys, values):
        return pa.table({"id": keys, "value": values}, schema=keyed_merge_schema)

    ds = lance.write_dataset(table(range(8), [0] * 8), tmp_path, max_rows_per_file=4)
    if keep_deleted:
        ds.delete("id = 2")
    before = ds.get_fragments()[0].metadata
    ds.delete("id = 0")
    source = (
        table([0, updated_key], [10, 30]) if include_key else table([updated_key], [30])
    )

    def stage(snapshot):
        merge = snapshot.merge_insert("id").when_matched_update_all()
        if allow_insert:
            merge = merge.when_not_matched_insert_all()
        return merge.execute_uncommitted(source)

    txn, stats = stage(ds)
    assert stats["num_updated_rows"] == 1
    assert stats["num_inserted_rows"] == int(include_key)
    if allow_insert:
        assert txn.operation.inserted_rows_filter is not None
    if restore:
        ds = lance.LanceDataset.commit(
            tmp_path,
            lance.LanceOperation.Delete([before], [], ""),
            read_version=ds.version,
        )
    moved = 0 if restore else 3
    stats = (
        ds.merge_insert("id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute(table([moved], [99]))
    )
    assert stats["num_updated_rows"] == 1
    assert stats["num_inserted_rows"] == 0
    txn = pickle.loads(pickle.dumps(txn))
    keys = [key for key in range(8) if key != 2 or not keep_deleted]
    if restore and include_key:
        with pytest.raises(CommitConflictError):
            lance.LanceDataset.commit(tmp_path, txn)
        current = lance.dataset(tmp_path)
        assert current.version == ds.version
        assert current.to_table().sort_by("id") == table(
            keys, [99 if key == moved else 0 for key in keys]
        )
        txn, stats = stage(current)
        assert stats["num_updated_rows"] == 2
        assert stats["num_inserted_rows"] == 0
    result = lance.LanceDataset.commit(tmp_path, txn)
    changes = {moved: 99, updated_key: 30}
    if include_key:
        changes[0] = 10
    assert result.to_table().sort_by("id") == table(
        keys, [changes.get(key, 0) for key in keys]
    )


@pytest.fixture
def composite_merge_schema():
    def key_field(name, position):
        return pa.field(
            name,
            pa.int32(),
            nullable=False,
            metadata={b"lance-schema:unenforced-primary-key:position": position},
        )

    return pa.schema(
        [key_field("id", b"1"), key_field("part", b"2"), pa.field("value", pa.int32())]
    )


@pytest.mark.parametrize("columns", [["user-id", "part"], ["part", "user-id"]])
def test_merge_insert_explicit_primary_key_names(
    tmp_path, composite_merge_schema, columns
):
    schema = composite_merge_schema.set(
        0, composite_merge_schema.field(0).with_name("user-id")
    )

    def table(ids, values):
        return pa.table(
            {"user-id": ids, "part": [7] * len(ids), "value": values}, schema
        )

    ds = lance.write_dataset(table([1, 2, 3], [0, 0, 0]), tmp_path, max_rows_per_file=2)
    txn, _ = (
        ds.merge_insert(columns)
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute_uncommitted(table([1, 90], [4, 5]))
    )
    assert txn.operation.inserted_rows_filter.field_ids == [0, 1]
    result = lance.LanceDataset.commit(tmp_path, txn)
    assert result.to_table().sort_by("user-id") == table([1, 2, 3, 90], [4, 0, 0, 5])


@pytest.mark.parametrize("reverse_commit", [False, True])
@pytest.mark.parametrize(
    "same_key,old_writer", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("indexed_partial", [False, True])
def test_staged_merge_composite_key_order(
    tmp_path,
    composite_merge_schema,
    reverse_commit,
    same_key,
    old_writer,
    indexed_partial,
):
    from lance.commit import CommitConflictError

    schema = composite_merge_schema
    if indexed_partial:
        schema = schema.append(pa.field("extra", pa.int32()))

    def table(ids, values):
        columns = {"id": ids, "part": [7] * len(ids), "value": values}
        if indexed_partial:
            columns["extra"] = [None] * len(ids)
        return pa.table(columns, schema=schema)

    ds = lance.write_dataset(table(range(1, 7), [0] * 6), tmp_path, max_rows_per_file=3)
    if indexed_partial:
        ds.create_scalar_index("id", "BTREE")
        ds.create_scalar_index("part", "BTREE")
    stages = []
    # Exercise retained rows in one fragment and disjoint indexed/historical writers.
    matched = [1, 4 if indexed_partial or old_writer else 2]
    new_keys = [90, 90 if same_key else 91]
    for i, columns in enumerate((["id", "part"], ["part", "id"])):
        source = table([matched[i], new_keys[i]], [i + 1] * 2)
        if indexed_partial:
            source = source.drop_columns(["extra"])
        txn, _ = (
            ds.merge_insert(columns)
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute_uncommitted(source)
        )
        assert txn.operation.update_mode == (
            "rewrite_columns" if indexed_partial else "rewrite_rows"
        )
        assert txn.operation.inserted_rows_filter.field_ids == [0, 1]
        if i == 1 and old_writer:
            # A worker using the old reversed ON order sent neither the
            # inserted-key filter nor a staged row set to the coordinator.
            txn.operation.inserted_rows_filter = None
            txn = lance.Transaction(txn.read_version, txn.operation, txn.uuid)
        stages.append(pickle.loads(pickle.dumps(txn)))
    first = int(reverse_commit)
    lance.LanceDataset.commit(tmp_path, stages[first])
    expected = [0] * 6
    expected[matched[first] - 1] = first + 1
    if same_key:
        with pytest.raises(CommitConflictError):
            lance.LanceDataset.commit(tmp_path, stages[1 - first])
        assert lance.dataset(tmp_path).to_table().sort_by("id") == table(
            [1, 2, 3, 4, 5, 6, 90], expected + [first + 1]
        )
    else:
        lance.LanceDataset.commit(tmp_path, stages[1 - first])
        expected[matched[1 - first] - 1] = 2 - first
        assert lance.dataset(tmp_path).to_table().sort_by("id") == table(
            [1, 2, 3, 4, 5, 6, 90, 91], expected + [1, 2]
        )


@pytest.mark.parametrize("drop", [True, False], ids=["drop_key", "rename_key"])
def test_staged_merge_after_composite_key_projection(
    tmp_path, drop, composite_merge_schema
):
    from lance.commit import CommitConflictError

    schema = composite_merge_schema
    ds = lance.write_dataset(
        pa.table({"id": range(6), "part": [0] * 6, "value": [0] * 6}, schema=schema),
        tmp_path,
        max_rows_per_file=3,
    )
    txn, stats = (
        ds.merge_insert(["id", "part"])
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute_uncommitted(
            pa.table({"id": [0, 3], "part": [1, 0], "value": [10, 30]}, schema=schema)
        )
    )
    assert stats["num_inserted_rows"] == stats["num_updated_rows"] == 1
    if drop:
        ds.drop_columns(["part"])
    else:
        ds.alter_columns({"path": "part", "name": "renamed"})
    ds.delete("id = 4")
    txn = pickle.loads(pickle.dumps(txn))
    if drop:
        with pytest.raises(CommitConflictError):
            lance.LanceDataset.commit(tmp_path, txn)
        assert lance.dataset(tmp_path).version == ds.version
        assert lance.dataset(tmp_path).to_table().sort_by("id").to_pydict() == {
            "id": [0, 1, 2, 3, 5],
            "value": [0] * 5,
        }
    else:
        committed = lance.LanceDataset.commit(tmp_path, txn)
        sorted_rows = committed.to_table().sort_by(
            [("id", "ascending"), ("renamed", "ascending")]
        )
        assert sorted_rows.to_pydict() == {
            "id": [0, 0, 1, 2, 3, 5],
            "renamed": [0, 1, 0, 0, 0, 0],
            "value": [0, 10, 0, 0, 30, 0],
        }


@pytest.mark.parametrize("insert", [False, True])
def test_staged_merge_after_delete_in_new_fragment(
    tmp_path, keyed_merge_schema, insert
):
    def table(keys, values):
        return pa.table({"id": keys, "value": values}, schema=keyed_merge_schema)

    ds = lance.write_dataset(table(range(6), [0] * 6), tmp_path, max_rows_per_file=3)
    builder = (
        ds.merge_insert("id").when_matched_update_all().when_not_matched_insert_all()
    )
    keys = [0, 7] if insert else [0]
    txn, _ = builder.execute_uncommitted(table(keys, [10] * len(keys)))
    builder.execute(table([3, 4, 6], [20] * 3))
    current = lance.dataset(tmp_path)
    current.delete("id = 3")
    committed = lance.LanceDataset.commit(tmp_path, pickle.loads(pickle.dumps(txn)))
    assert committed.to_table().sort_by("id") == table(
        [0, 1, 2, 4, 5, 6] + ([7] if insert else []),
        [10, 0, 0, 20, 0, 20] + ([10] if insert else []),
    )


@pytest.mark.parametrize("restore", [False, True])
def test_staged_merge_checks_mask_on_first_version_of_new_fragment(
    tmp_path, keyed_merge_schema, restore
):
    from dataclasses import replace

    from lance.commit import CommitConflictError

    def table(keys, values):
        return pa.table({"id": keys, "value": values}, schema=keyed_merge_schema)

    ds = lance.write_dataset(table(range(6), [0] * 6), tmp_path, max_rows_per_file=3)
    ds.update_config({"lance.deletions.inline_max_bytes": "4096"})
    ds.delete("id = 3")
    stale, _ = (
        ds.merge_insert("id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute_uncommitted(table([0, 3], [10, 10]))
    )
    original = ds.get_fragments()[1].metadata
    assert original.deletion_file.inline is not None
    # Publish the same physical rows and tombstone under a new fragment ID.
    group = lance.LanceOperation.RewriteGroup([original], [replace(original, id=0)])
    ds = lance.LanceDataset.commit(
        tmp_path, lance.LanceOperation.Rewrite([group], []), read_version=ds.version
    )
    introduced = ds.get_fragments()[1].metadata
    assert introduced.id != original.id
    if restore:
        ds = lance.LanceDataset.commit(
            tmp_path,
            lance.LanceOperation.Delete(
                [replace(introduced, deletion_file=None)], [], ""
            ),
            read_version=ds.version,
        )
        # Moving the revived key hides its offset again before the stale commit.
        ds.merge_insert(
            "id"
        ).when_matched_update_all().when_not_matched_insert_all().execute(
            table([3], [90])
        )
        with pytest.raises(CommitConflictError):
            lance.LanceDataset.commit(tmp_path, stale)
        expected = table(range(6), [0, 0, 0, 90, 0, 0])
    else:
        ds.delete("id = 5")
        lance.LanceDataset.commit(tmp_path, stale)
        expected = table([0, 1, 2, 3, 4], [10, 0, 0, 10, 0])
    assert lance.dataset(tmp_path).to_table().sort_by("id") == expected


@pytest.mark.parametrize(
    "key_type, first_type, second_type, other_insert, conflicts",
    [
        pytest.param(pa.int16(), None, None, 90, True, id="key_missing_from_bloom"),
        pytest.param(pa.int32(), None, None, 90, True, id="same_insert"),
        pytest.param(pa.int32(), None, None, 91, False, id="disjoint_inserts"),
        pytest.param(pa.string(), "string_view", None, 90, True, id="string_view"),
        pytest.param(pa.binary(), None, "binary_view", 90, True, id="binary_view"),
        pytest.param(pa.string(), None, None, 91, False, id="disjoint_strings"),
        pytest.param(pa.binary(), None, None, 91, False, id="disjoint_binary"),
        pytest.param(pa.string(), None, None, None, False, id="string_no_insert"),
        pytest.param(pa.binary(), None, None, None, False, id="binary_no_insert"),
        pytest.param(
            pa.large_string(), None, None, None, False, id="large_string_no_insert"
        ),
        pytest.param(
            pa.large_binary(), None, None, None, False, id="large_binary_no_insert"
        ),
    ],
)
@pytest.mark.parametrize("rows_per_file", [1, 4])
def test_staged_merge_with_concurrent_insert(
    tmp_path,
    keyed_merge_schema,
    key_type,
    first_type,
    second_type,
    other_insert,
    conflicts,
    rows_per_file,
):
    from lance.commit import CommitConflictError

    schema = keyed_merge_schema.set(0, keyed_merge_schema.field(0).with_type(key_type))

    def table(keys, values, source_type=None):
        if not pa.types.is_integer(key_type):
            keys = [str(key) for key in keys]
        source = schema
        if source_type is not None:
            arrow = pytest.importorskip("pyarrow", minversion="16.0.0")
            source = schema.set(
                0, schema.field(0).with_type(getattr(arrow, source_type)())
            )
        return pa.table({"id": keys, "value": values}, schema=source)

    ds = lance.write_dataset(
        table([1, 2, 3, 4], [0] * 4), tmp_path, max_rows_per_file=rows_per_file
    )

    def stage(keys, value, source_type):
        txn, stats = (
            ds.merge_insert("id")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute_uncommitted(table(keys, [value] * len(keys), source_type))
        )
        assert stats["num_inserted_rows"] == len(keys) - 1
        assert stats["num_updated_rows"] == 1
        return pickle.loads(pickle.dumps(txn))

    first = stage([1, 90], 10, first_type)
    second = stage([2] if other_insert is None else [2, other_insert], 20, second_type)
    committed = lance.LanceDataset.commit(tmp_path, first)
    if conflicts:
        with pytest.raises(CommitConflictError):
            lance.LanceDataset.commit(tmp_path, second)
        assert lance.dataset(tmp_path).version == committed.version
        ids, values = [1, 2, 3, 4, 90], [10, 0, 0, 0, 10]
    else:
        lance.LanceDataset.commit(tmp_path, second)
        ids, values = [1, 2, 3, 4, 90], [10, 20, 0, 0, 10]
        if other_insert is not None:
            ids.append(other_insert)
            values.append(20)
    assert lance.dataset(tmp_path).to_table().sort_by("id") == table(ids, values)


@pytest.mark.parametrize(("first", "second"), [("slot", "id"), ("id", "slot")])
@pytest.mark.parametrize("patch", ["row_key", "column_key", "column_value"])
def test_staged_merge_retries_mixed_key_filters(
    tmp_path, keyed_merge_schema, first, second, patch
):
    from lance.commit import CommitConflictError

    schema = keyed_merge_schema.append(pa.field("slot", pa.int32())).append(
        pa.field("extra", pa.int32())
    )

    def table(ids, values, slots):
        return pa.table(
            {"id": ids, "value": values, "slot": slots, "extra": [0] * len(ids)},
            schema=schema,
        )

    ds = lance.write_dataset(
        table(range(6), [0] * 6, range(6)), tmp_path, max_rows_per_file=3
    )
    sources = {"slot": table([90], [77], [1]), "id": table([4, 90], [22, 22], [4, 1])}
    if patch == "column_key":
        sources["slot"] = sources["slot"].select(["id", "value", "slot"])
    elif patch == "column_value":
        sources["slot"] = sources["slot"].select(["value", "slot"])
        sources["id"] = table([1, 4, 90], [22] * 3, [1, 4, 1])

    def stage(dataset, on):
        condition = (
            "target.value = 77 OR target.id = 4"
            if patch == "column_value" and on == "id"
            else None
        )
        builder = dataset.merge_insert(on).when_matched_update_all(condition)
        if on == "slot" and patch != "row_key":
            builder = builder.write_mode("rewrite_columns")
        else:
            builder = builder.when_not_matched_insert_all()
        return builder.execute_uncommitted(sources[on])

    txns = {}
    for on, fragment in [("slot", 0), ("id", 1)]:
        txn, stats = stage(ds, on)
        assert stats["num_inserted_rows"] == int(on == "id")
        assert (txn.operation.inserted_rows_filter is not None) == (on == "id")
        assert [f.id for f in txn.operation.updated_fragments] == [fragment]
        if on == "slot" and patch != "row_key":
            assert txn.operation.update_mode == "rewrite_columns"
            assert not txn.operation.new_fragments
            assert (0 in txn.operation.fields_modified) == (patch == "column_key")
        txns[on] = pickle.loads(pickle.dumps(txn))

    current = lance.LanceDataset.commit(tmp_path, txns[first])
    with pytest.raises(CommitConflictError):
        lance.LanceDataset.commit(tmp_path, txns[second])
    if first == "slot":
        ids = range(6) if patch == "column_value" else [0, 90, 2, 3, 4, 5]
        expected = table(ids, [0, 77, 0, 0, 0, 0], range(6))
    else:
        expected = table(
            [0, 1, 2, 3, 4, 5, 90], [0, 0, 0, 0, 22, 0, 22], [*range(6), 1]
        )
    reopened = lance.dataset(tmp_path)
    assert reopened.version == current.version
    assert reopened.to_table().sort_by("id") == expected.sort_by("id")
    if patch == "column_value":
        # The predicate reads id 1's value, and the slot join reads the new row.
        # Restaging sees both dependencies in the actual publication order.
        retry, _ = stage(reopened, second)
        lance.LanceDataset.commit(tmp_path, retry)
        value = 22 if first == "slot" else 77
        assert lance.dataset(tmp_path).to_table().sort_by("id") == table(
            [0, 1, 2, 3, 4, 5, 90], [0, value, 0, 0, 22, 0, value], [*range(6), 1]
        )


@pytest.mark.parametrize("inserting", [None, 0, 1])
def test_staged_merge_indexed_column_patch_without_insert_evidence(
    tmp_path, keyed_merge_schema, inserting
):
    schema = keyed_merge_schema.set(
        0, keyed_merge_schema.field(0).with_type(pa.string())
    ).append(pa.field("extra", pa.int32()))
    ds = lance.write_dataset(
        pa.table(
            {"id": list("abcdef"), "value": [0] * 6, "extra": [None] * 6}, schema=schema
        ),
        tmp_path,
        max_rows_per_file=3,
    )
    ds.create_scalar_index("id", "BTREE")
    txns = []
    for i, key in enumerate(["a", "d"]):
        keys = [key, "z"] if i == inserting else [key]
        source = pa.table(
            {"id": keys, "value": [i + 1] * len(keys)},
            schema=pa.schema(list(schema)[:2]),
        )
        txn, stats = (
            ds.merge_insert("id")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute_uncommitted(source)
        )
        assert txn.operation.update_mode == "rewrite_columns"
        assert bool(txn.operation.new_fragments) == (i == inserting)
        assert stats["num_inserted_rows"] == int(i == inserting)
        # A coordinator may receive just the wire operation from an older worker.
        txns.append(lance.Transaction(txn.read_version, txn.operation, txn.uuid))
    for txn in txns:
        lance.LanceDataset.commit(tmp_path, txn)
    ids = list("abcdef")
    values = [1, 0, 0, 2, 0, 0]
    if inserting is not None:
        ids.append("z")
        values.append(inserting + 1)
    assert lance.dataset(tmp_path).to_table().sort_by("id").to_pydict() == {
        "id": ids,
        "value": values,
        "extra": [None] * len(ids),
    }


def test_staged_merge_edited_output_drops_zero_insert_count(
    tmp_path, keyed_merge_schema
):
    from lance.commit import CommitConflictError

    arrow = pytest.importorskip("pyarrow", minversion="16.0.0")
    schema = keyed_merge_schema.set(
        0, keyed_merge_schema.field(0).with_type(pa.string())
    )
    source_schema = schema.set(0, schema.field(0).with_type(arrow.string_view()))
    ds = lance.write_dataset(
        pa.table({"id": ["a", "b", "c"], "value": [0, 0, 0]}, schema=schema), tmp_path
    )

    def stage(keys, value):
        txn, _ = (
            ds.merge_insert("id")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute_uncommitted(
                pa.table(
                    {"id": keys, "value": [value] * len(keys)}, schema=source_schema
                )
            )
        )
        return txn

    stale = stage(["a"], 1)
    stale.operation.new_fragments = stage(["a", "x"], 1).operation.new_fragments
    winner = lance.LanceDataset.commit(tmp_path, stage(["b", "x"], 2))
    with pytest.raises(CommitConflictError):
        lance.LanceDataset.commit(tmp_path, pickle.loads(pickle.dumps(stale)))
    assert lance.dataset(tmp_path).version == winner.version
    assert winner.to_table().sort_by("id").to_pydict() == {
        "id": ["a", "b", "c", "x"],
        "value": [0, 2, 0, 2],
    }


def test_staged_merge_with_json_text_and_jsonb_keys(tmp_path, keyed_merge_schema):
    from lance.commit import CommitConflictError

    arrow = pytest.importorskip("pyarrow", minversion="19.0.0")
    key = keyed_merge_schema.field("id").with_type(arrow.json_())
    schema = keyed_merge_schema.set(0, key)
    ds = lance.write_dataset(
        pa.table({"id": ["2"], "value": [0]}, schema=schema), tmp_path
    )
    text = pa.table({"id": [" 90 "], "value": [10]}, schema=schema)
    raw_key = pa.field(
        "id",
        pa.large_binary(),
        nullable=False,
        metadata={
            **key.metadata,
            b"ARROW:extension:name": b"lance.json",
            b"ARROW:extension:metadata": b"",
        },
    )
    raw_keys = [
        ds.to_table(columns={"value": "value", "raw": f"jsonb '{value}'"})["raw"][
            0
        ].as_py()
        for value in ("2", "90")
    ]
    raw = pa.table({"id": raw_keys, "value": [20, 20]}, schema=schema.set(0, raw_key))

    def stage(dataset, source):
        return (
            dataset.merge_insert("id")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute_uncommitted(source)
        )

    first, first_stats = stage(ds, text)
    second, second_stats = stage(ds, raw)
    assert first_stats["num_inserted_rows"] == 1
    assert second_stats["num_inserted_rows"] == second_stats["num_updated_rows"] == 1
    latest = lance.LanceDataset.commit(tmp_path, first)
    with pytest.raises(CommitConflictError):
        lance.LanceDataset.commit(tmp_path, pickle.loads(pickle.dumps(second)))
    assert lance.dataset(tmp_path).version == latest.version
    fresh, fresh_stats = stage(latest, raw)
    assert (
        fresh_stats["num_updated_rows"] == 2 and fresh_stats["num_inserted_rows"] == 0
    )
    completed = lance.LanceDataset.commit(tmp_path, fresh)
    rows = completed.to_table().to_pylist()
    assert sorted((row["id"], row["value"]) for row in rows) == [("2", 20), ("90", 20)]


def test_update_with_commit_updated_fragment_offsets():
    table = pa.table({"id": range(10), "updated": [False] * 10})
    dataset = lance.write_dataset(table, "memory://test")

    updates = pa.Table.from_pylist([{"id": 1, "updated": True}])
    transaction, _ = (
        dataset.merge_insert(on="id")
        .when_matched_update_all()
        .execute_uncommitted(updates)
    )
    assert transaction.operation.updated_fragment_offsets is None

    # Portable RoaringBitmap serializations of {1, 3, 5, 7} and {0, 2, 100000}.
    offsets = {
        0: (
            b"\x3a\x30\x00\x00\x01\x00\x00\x00\x00\x00\x03\x00"
            b"\x10\x00\x00\x00\x01\x00\x03\x00\x05\x00\x07\x00"
        ),
        2: (
            b"\x3a\x30\x00\x00\x02\x00\x00\x00\x00\x00\x01\x00\x01\x00\x00"
            b"\x00\x18\x00\x00\x00\x1c\x00\x00\x00\x00\x00\x02\x00\xa0\x86"
        ),
    }
    transaction.operation.updated_fragment_offsets = offsets

    dataset = lance.LanceDataset.commit(dataset, transaction)
    read_back = dataset.read_transaction(dataset.version)
    assert read_back.operation.updated_fragment_offsets == offsets


def test_update_with_commit_rejects_invalid_offset_bytes():
    table = pa.table({"id": range(10), "updated": [False] * 10})
    dataset = lance.write_dataset(table, "memory://test")

    updates = pa.Table.from_pylist([{"id": 1, "updated": True}])
    transaction, _ = (
        dataset.merge_insert(on="id")
        .when_matched_update_all()
        .execute_uncommitted(updates)
    )
    transaction.operation.updated_fragment_offsets = {0: b"not a bitmap"}

    with pytest.raises(ValueError, match="RoaringBitmap"):
        lance.LanceDataset.commit(dataset, transaction)


@pytest.mark.parametrize(
    "winner", ["index-only", "append-then-index", "delete-then-index"]
)
def test_staged_column_merge_after_index_creation(tmp_path: Path, winner):
    from lance.commit import CommitConflictError

    original = pa.table({"id": [1, 2, 3, 4]})
    base = lance.write_dataset(original, tmp_path, max_rows_per_file=2)
    right = pa.table({"id": [1, 3], "label": [10, 30]})
    staged = [fragment.merge(right, "id") for fragment in base.get_fragments()]
    merge = lance.LanceOperation.Merge(
        [fragment for fragment, _ in staged], staged[0][1]
    )

    writer = lance.dataset(tmp_path)
    expected = original
    if winner == "append-then-index":
        writer.insert(pa.table({"id": [5]}))
        expected = pa.table({"id": [1, 2, 3, 4, 5]})
    elif winner == "delete-then-index":
        writer.delete("id = 2")
        expected = pa.table({"id": [1, 3, 4]})
    writer.create_scalar_index("id", "BTREE", name="id_winner")
    expected_version = writer.version
    if winner == "index-only":
        lance.LanceDataset.commit(tmp_path, merge, read_version=base.version)
        expected_version += 1
        expected = expected.append_column("label", pa.array([10, None, 30, None]))
    else:
        with pytest.raises(CommitConflictError) as err:
            lance.LanceDataset.commit(tmp_path, merge, read_version=base.version)
        assert err.value.retryable
    latest = lance.dataset(tmp_path, session=lance.Session())
    assert latest.version == expected_version
    assert latest.to_table().sort_by("id") == expected
    scan = latest.scanner(columns=["id"], filter="id = 3")
    assert "id_winner" in scan.explain_plan()
    assert scan.to_table().to_pydict() == {"id": [3]}
    assert base.to_table().sort_by("id") == original


def test_restore_joined_column_and_its_index(tmp_path: Path):
    base = lance.write_dataset(
        pa.table({"id": [1, 2, 3, 4]}), tmp_path, max_rows_per_file=2
    )
    base.delete("id = 2")
    base.insert(pa.table({"id": [5]}))
    before_join = base.version
    ids = pa.table({"id": [1, 3, 4, 5]})
    base.merge(pa.table({"id": [1, 2, 4, 5], "label": [7, 99, 7, 8]}), "id")
    base.create_scalar_index("label", "BTREE", name="joined_label")
    indexed = base.version
    joined = ids.append_column("label", pa.array([7, None, 7, 8]))
    replacement = pa.table({"id": [1, 3, 4, 5], "label": [8, 7, None, 8]})
    head = lance.write_dataset(replacement, tmp_path, mode="overwrite")
    head.create_scalar_index("label", "BTREE", name="joined_label")
    replaced = head.version

    def check_index(ds, rows, sevens, nulls):
        assert ds.to_table().sort_by("id") == rows
        for predicate, expected in [("label = 7", sevens), ("label IS NULL", nulls)]:
            scan = ds.scanner(columns=["id"], filter=predicate)
            assert "joined_label" in scan.explain_plan()
            full = ds.to_table(columns=["id"], filter=predicate, use_scalar_index=False)
            assert (
                scan.to_table().sort_by("id")
                == full.sort_by("id")
                == pa.table({"id": expected})
            )

    first = lance.dataset(tmp_path, version=before_join)
    first.restore()
    assert first.version == replaced + 1
    reopened = lance.dataset(tmp_path, session=lance.Session())
    assert reopened.to_table().sort_by("id") == ids
    assert "joined_label" not in {index.name for index in reopened.describe_indices()}
    second = lance.dataset(tmp_path, version=indexed)
    second.restore()
    assert second.version == first.version + 1
    check_index(lance.dataset(tmp_path, session=lance.Session()), joined, [1, 4], [3])
    check_index(lance.dataset(tmp_path, version=replaced), replacement, [3], [4])
    assert (
        lance.dataset(tmp_path, version=first.version).to_table().sort_by("id") == ids
    )


def test_merge_with_commit(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"

    lance.write_dataset(table, base_dir)

    fragment = lance.dataset(base_dir).get_fragments()[0]
    merged = fragment.merge_columns(
        lambda _: pa.RecordBatch.from_pydict({"c": range(100)})
    )[0]

    expected = pa.Table.from_pydict({"a": range(100), "b": range(100), "c": range(100)})

    # PyArrow schema is deprecated, but should still work for now.
    with pytest.deprecated_call():
        merge = lance.LanceOperation.Merge([merged], expected.schema)
        dataset = lance.LanceDataset.commit(base_dir, merge, read_version=1)

    tbl = dataset.to_table()

    assert tbl == expected


@pytest.mark.parametrize(
    ("delete_predicate", "expected_ids"),
    [
        pytest.param("id < 50", list(range(50, 150)), id="leading"),
        pytest.param(
            "id >= 50 AND id < 100",
            list(range(50)) + list(range(100, 150)),
            id="middle",
        ),
        pytest.param("id >= 100", list(range(100)), id="trailing"),
    ],
)
def test_merge_columns_with_deleted_batch_commit(
    tmp_path: Path, delete_predicate: str, expected_ids: list
):
    # A fully deleted read batch must still contribute its rows to the new data
    # file, otherwise the fragment's data files disagree on the physical row
    # count. The deleted run is placed at the start, middle, and end because the
    # updater can only borrow a placeholder row from a batch that has live rows.
    base_dir = tmp_path / "test"
    table = pa.table({"id": range(150), "value": range(150)})
    dataset = lance.write_dataset(table, base_dir, max_rows_per_file=200)

    dataset.delete(delete_predicate)
    assert dataset.count_rows() == 100

    merged_frags = []
    schema = None
    for frag in dataset.get_fragments():
        live_ids = frag.scanner(columns=["id"]).to_table()["id"].to_pylist()
        right_table = pa.table(
            {"merged": pa.array([row_id * 10 for row_id in live_ids], pa.int64())},
            schema=pa.schema([pa.field("merged", pa.int64(), nullable=False)]),
        )
        merged, schema = frag.merge_columns(right_table, batch_size=50)
        merged_frags.append(merged)

    dataset = lance.LanceDataset.commit(
        dataset.uri,
        lance.LanceOperation.Merge(merged_frags, schema),
        read_version=dataset.version,
    )
    dataset.validate()

    assert dataset.to_table() == pa.table(
        {
            "id": expected_ids,
            "value": expected_ids,
            "merged": [row_id * 10 for row_id in expected_ids],
        },
        schema=pa.schema(
            [
                pa.field("id", pa.int64()),
                pa.field("value", pa.int64()),
                # The blanks written for the deleted rows are copies of a live row,
                # so the merged column stays non-nullable end to end.
                pa.field("merged", pa.int64(), nullable=False),
            ]
        ),
    )


def test_merge_with_schema_holes(tmp_path: Path):
    # Create table with 3 cols
    table = pa.table({"a": range(10)})
    dataset = lance.write_dataset(table, tmp_path)
    dataset.add_columns({"b": "a + 1"})
    dataset.add_columns({"c": "a + 2"})
    # Delete the middle column to create a hole in the field ids
    dataset.drop_columns(["b"])

    fragment = dataset.get_fragments()[0]
    merged, schema = fragment.merge_columns(
        lambda _: pa.RecordBatch.from_pydict({"d": range(10, 20)})
    )

    merge = lance.LanceOperation.Merge([merged], schema)
    dataset = lance.LanceDataset.commit(tmp_path, merge, read_version=dataset.version)

    dataset.validate()

    tbl = dataset.to_table()
    expected = pa.table(
        {
            "a": range(10),
            "c": range(2, 12),
            "d": range(10, 20),
        }
    )
    assert tbl == expected


def test_merge_columns_rowid(tmp_path: Path):
    base_ds = lance.write_dataset(
        pa.table({"a": range(10), "b": range(10)}), tmp_path / "base"
    )

    merged_frags = []
    schema = None
    for frag in base_ds.get_fragments():

        def copy_row_id(batch: pa.RecordBatch) -> pa.RecordBatch:
            return pa.record_batch(
                {
                    "row_id_copy": batch["_rowid"],
                }
            )

        merged, new_schema = frag.merge_columns(copy_row_id, columns=["_rowid"])
        merged_frags.append(merged)
        schema = new_schema

    merged_ds = lance.LanceDataset.commit(
        base_ds.uri,
        lance.LanceOperation.Merge(merged_frags, schema),
        read_version=base_ds.version,
    )

    assert merged_ds.to_table() == pa.table(
        {
            "a": range(10),
            "b": range(10),
            "row_id_copy": pa.array(range(10), pa.uint64()),
        }
    )


def test_merge_separate_dataset(tmp_path: Path):
    base_ds = lance.write_dataset(
        pa.table({"a": range(10), "b": range(10)}), tmp_path / "base"
    )

    def create_view():
        for batch in base_ds.to_batches(columns=["a"], with_row_id=True):
            new_batch = pa.record_batch(
                {
                    "original_row_id": batch["_rowid"],
                    "double_a": pc.multiply(batch["a"], 2),
                }
            )
            yield new_batch

    schema = list(create_view())[0].schema

    view_ds = lance.write_dataset(create_view(), tmp_path / "view", schema=schema)
    view_ds.create_scalar_index("original_row_id", "BTREE")

    merged_frags = []
    schema = None
    for frag in base_ds.get_fragments():
        # TODO: It would be nice to use frag.merge_columns with a UDF, but if the UDF
        # reads from another dataset, we will get a deadlock.
        table = frag.to_table(with_row_id=True)
        min_id = table["_rowid"][0]
        max_id = table["_rowid"][-1]
        view_table = view_ds.to_table(
            columns=["double_a"],
            filter=f"original_row_id >= {min_id} and original_row_id <= {max_id}",
        )
        if view_table.num_rows != table.num_rows:
            raise ValueError(
                f"Expected {table.num_rows} rows, got {view_table.num_rows}"
            )

        merged, new_schema = frag.merge_columns(view_table)
        merged_frags.append(merged)
        schema = new_schema

    merged_ds = lance.LanceDataset.commit(
        base_ds.uri,
        lance.LanceOperation.Merge(merged_frags, schema),
        read_version=base_ds.version,
    )

    assert merged_ds.to_table() == pa.table(
        {"a": range(10), "b": range(10), "double_a": range(0, 20, 2)}
    )


def test_merge_search(tmp_path: Path):
    left_table = pa.Table.from_pydict({"id": [1, 2, 3], "left": ["a", "b", "c"]})
    right_table = pa.Table.from_pydict({"id": [1, 2, 3], "right": ["A", "B", "C"]})

    left_ds = lance.write_dataset(left_table, tmp_path / "left")

    right_ds = lance.write_dataset(right_table, tmp_path / "right")
    left_ds.merge(right_ds, "id")

    full = left_ds.to_table()
    full_filtered = left_ds.to_table(filter="id < 3")

    partial = left_ds.to_table(columns=["left"])

    assert full.column("left") == partial.column("left")

    partial = left_ds.to_table(columns=["left"], filter="id < 3")

    assert full_filtered.column("left") == partial.column("left")


def test_data_files(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"
    fragment = lance.fragment.LanceFragment.create(base_dir, table)

    data_files = fragment.files
    assert len(data_files) == 1
    # Filename should be in format: 24-bit binary prefix + 26 hex chars
    with pytest.warns(DeprecationWarning):
        path = data_files[0].path()
    filename_without_ext = os.path.splitext(path)[0]

    # Should be 50 characters: 24 binary + 26 hex
    assert len(filename_without_ext) == 50
    # First 24 should be binary (0s and 1s)
    assert all(c in "01" for c in filename_without_ext[:24])
    # Last 26 should be hex
    assert all(c in "0123456789abcdef" for c in filename_without_ext[24:])

    assert fragment.deletion_file is None


def test_deletion_file(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"
    dataset = lance.write_dataset(table, base_dir)
    fragment = dataset.get_fragment(0)

    assert fragment.deletion_file() is None

    new_fragment = fragment.delete("a < 10")

    # Old fragment unchanged
    assert fragment.deletion_file() is None

    # New fragment has deletion file
    assert new_fragment.deletion_file is not None
    assert re.match(
        "_deletions/0-1-[0-9]{1,32}.arrow", new_fragment.deletion_file.path(0)
    )
    # Delete, not Overwrite: the deletion file belongs to fragment 0 of this
    # dataset, and an overwrite's fragments are newly written ones that get fresh
    # ids, which a deletion file cannot follow.
    operation = lance.LanceOperation.Delete([new_fragment], [], "a < 10")
    dataset = lance.LanceDataset.commit(
        base_dir, operation, read_version=dataset.version
    )
    assert dataset.count_rows() == 90


def test_commit_fragments_via_scanner(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    parquet_dir = tmp_path / "parquet.parquet"
    pq.write_to_dataset(table, parquet_dir)

    base_dir = tmp_path / "test"
    scanner = pa.dataset.dataset(parquet_dir).scanner()
    fragment_metadata = lance.fragment.LanceFragment.create(base_dir, scanner)

    # Pickle-able
    pickled = pickle.dumps(fragment_metadata)
    unpickled = pickle.loads(pickled)
    assert fragment_metadata == unpickled
    with pytest.warns(DeprecationWarning):
        path = fragment_metadata.files[0].path()
        assert path == unpickled.files[0].path()

    operation = lance.LanceOperation.Overwrite(table.schema, [fragment_metadata])
    dataset = lance.LanceDataset.commit(base_dir, operation)
    assert dataset.schema == table.schema

    tbl = dataset.to_table()
    assert tbl == table


def test_load_scanner_from_fragments(tmp_path: Path):
    tab = pa.table({"a": range(100), "b": range(100)})
    for _ in range(3):
        lance.write_dataset(tab, tmp_path / "dataset", mode="append")

    dataset = lance.dataset(tmp_path / "dataset")
    fragments = list(dataset.get_fragments())
    assert len(fragments) == 3

    scanner = dataset.scanner(fragments=fragments[0:2])
    assert scanner.to_table().num_rows == 2 * 100

    # Accepts an iterator
    scanner = dataset.scanner(fragments=iter(fragments[0:2]), scan_in_order=False)
    assert scanner.to_table().num_rows == 2 * 100


@pytest.mark.parametrize(
    ("filter_options", "expected_ids"),
    [({}, [1, 3, 4, 10, 11]), ({"filter": "id >= 3"}, [3, 4, 10, 11])],
    ids=["unfiltered", "btree-filter"],
)
def test_scan_fragment_slices(tmp_path: Path, filter_options, expected_ids):
    data = pa.table({"id": range(12)})
    dataset = lance.write_dataset(data.slice(0, 6), tmp_path)
    # The index covers fragment 0 only.
    dataset.create_scalar_index("id", "BTREE")
    dataset = lance.write_dataset(data.slice(6), tmp_path, mode="append")
    dataset.delete("id = 2")
    first, second = dataset.get_fragments()
    slices = [
        lance.FragmentSlice(first.fragment_id, 1, 3),
        lance.FragmentSlice(first.fragment_id, 2, 3),
        lance.FragmentSlice(second.fragment_id, 4, 2),
        lance.FragmentSlice(second.fragment_id, 0, 0),
    ]
    options = {"columns": ["id"], "with_row_address": True, **filter_options}
    unsliced = dataset.to_table(**options)

    def restrict(slices):
        mask = [
            any(
                address >> 32 == s.fragment_id
                and s.row_offset <= address & 0xFFFFFFFF < s.row_offset + s.row_count
                for s in slices
            )
            for address in unsliced["_rowaddr"].to_pylist()
        ]
        return unsliced.filter(pa.array(mask))

    sliced = dataset.to_table(**options, fragment_slices=slices)
    assert sliced == restrict(slices)
    assert sliced["id"].to_pylist() == expected_ids
    batches = dataset.to_batches(**options, fragment_slices=iter(slices))
    assert pa.Table.from_batches(batches, sliced.schema) == sliced
    frame = dataset.to_pandas(**options, fragment_slices=iter(slices))
    tm.assert_frame_equal(frame, sliced.to_pandas())
    scoped = dataset.scanner(**options, fragments=[first], fragment_slices=slices)
    assert scoped.to_table() == restrict(slices[:2])
    empty = [lance.FragmentSlice(first.fragment_id, 6, 0)]
    assert dataset.to_table(**options, fragment_slices=empty).num_rows == 0
    with_deleted = dataset.to_table(
        columns=["id"],
        with_row_id=True,
        include_deleted_rows=True,
        fragment_slices=slices[:1],
    )
    assert with_deleted["id"].to_pylist() == [1, 2, 3]

    defaults = lance.dataset(
        tmp_path, default_scan_options={**options, "fragment_slices": iter(slices)}
    )
    assert defaults.to_table() == sliced
    assert defaults.to_table() == sliced


def test_fragment_slice_snapshot_reuses_immutable_ranges(tmp_path, monkeypatch):
    dataset = lance.write_dataset(
        pa.table({"id": range(12)}), tmp_path, max_rows_per_file=6
    )
    first, second = dataset.get_fragments()
    initial = [
        lance.FragmentSlice(first.fragment_id, 1, 2),
        lance.FragmentSlice(second.fragment_id, 0, 2),
    ]
    builder = ScannerBuilder(dataset).with_fragment_slices(initial)
    ranges = builder._fragment_slices
    assert ranges is not None
    deepcopy = copy.deepcopy

    def checked_deepcopy(value, memo=None):
        assert value is not ranges, "immutable fragment ranges should not deep-copy"
        return deepcopy(value, memo)

    monkeypatch.setattr(copy, "deepcopy", checked_deepcopy)
    snapshot = _snapshot_scanner_builder(builder)
    assert snapshot["_fragment_slices"] == ranges
    assert snapshot["_fragment_slices"] is not ranges
    initial.clear()
    ranges.clear()
    assert _scanner_from_snapshot(dataset, snapshot).to_table()["id"].to_pylist() == [
        1,
        2,
        6,
        7,
    ]


def test_fragment_slice_snapshot_copies_int_subclass(tmp_path):
    class Count(int):
        notes: list[str]

    dataset = lance.write_dataset(pa.table({"id": range(2)}), tmp_path)
    count = Count(1)
    count.notes = ["original"]
    builder = ScannerBuilder(dataset).with_fragment_slices(
        [lance.FragmentSlice(0, 0, count)]
    )
    snapshot = _snapshot_scanner_builder(builder)
    count.notes.append("changed")
    assert snapshot["_fragment_slices"][0][2].notes == ["original"]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        pytest.param(
            {"fragment_slices": [lance.FragmentSlice(0, 5, 2)]},
            "fragment_id=0, row_offset=5, row_count=2, physical_row_count=6",
            id="out-of-bounds",
        ),
        pytest.param(
            {"fragment_slices": [lance.FragmentSlice(7, 0, 1)]},
            "fragment_id=7, row_offset=0, row_count=1, physical_row_count=unknown",
            id="unknown-fragment",
        ),
        pytest.param(
            {
                "fragment_slices": [lance.FragmentSlice(0, 0, 1)],
                "nearest": {"column": "vector", "q": [0.0, 0.0], "k": 1},
            },
            "not supported for vector, full-text or MinHash search",
            id="nearest",
        ),
        pytest.param(
            {
                "fragment_slices": [lance.FragmentSlice(0, 0, 1)],
                "full_text_query": "a",
            },
            "not supported for vector, full-text or MinHash search",
            id="full-text-query",
        ),
        pytest.param(
            {
                "fragment_slices": [lance.FragmentSlice(0, 0, 1)],
                "nearest": MinHashQuery("a", "text"),
            },
            "not supported for vector, full-text or MinHash search",
            id="minhash",
        ),
    ],
)
def test_scan_fragment_slices_rejected(tmp_path: Path, options, message):
    data = pa.table(
        {
            "text": ["a"] * 12,
            "vector": pa.array([[0.0, 0.0]] * 12, type=pa.list_(pa.float32(), 2)),
        }
    )
    dataset = lance.write_dataset(data, tmp_path, max_rows_per_file=6)
    with pytest.raises(ValueError, match=re.escape(message)):
        dataset.to_table(**options)


@pytest.mark.parametrize(
    "filter_options",
    [{}, {"filter": "id % 3 = 0"}],
    ids=["unfiltered", "filtered"],
)
def test_plan_splits(tmp_path: Path, filter_options):
    dataset = lance.write_dataset(
        pa.table({"id": range(30)}), tmp_path, max_rows_per_file=10
    )
    dataset.delete("id < 5")
    options = {"columns": ["id"], "with_row_address": True, **filter_options}
    splits = dataset.scanner(**options).plan_splits(max_rows=7)
    assert len(splits) > 1
    for split in splits:
        assert all(isinstance(s, lance.FragmentSlice) for s in split)
        assert sum(s.row_count for s in split) <= 7

    def row_addrs(**slice_options):
        table = dataset.to_table(**options, **slice_options)
        return table["_rowaddr"].to_pylist()

    scanned = [a for split in splits for a in row_addrs(fragment_slices=split)]
    assert sorted(scanned) == sorted(row_addrs())

    for cap in ("max_rows", "max_bytes"):
        with pytest.raises(ValueError, match=f"{cap}=0"):
            dataset.scanner().plan_splits(**{cap: 0})


@pytest.mark.parametrize(
    ("predicate", "max_rows", "late_materialization"),
    [(None, None, False), (None, 3, True), ("id >= 5", 3, ["value"])],
    ids=["whole-fragments", "sliced", "sliced-filtered"],
)
def test_scan_partial_state(tmp_path: Path, predicate, max_rows, late_materialization):
    data = pa.table({"id": range(12), "value": [1, None, 2] * 4})
    dataset = lance.write_dataset(data, tmp_path, max_rows_per_file=4)
    dataset.create_scalar_index("id", "ZONEMAP")
    dataset.delete("id IN (2, 9)")
    columns = ["id", "value"]
    scanner = dataset.scanner(columns=columns, filter=predicate)
    expected = scanner.to_table()
    states = [
        dataset.serialize_partial_state(split)
        for split in scanner.plan_splits(max_rows=max_rows)
    ]

    # Workers read the planned snapshot, not the latest version.
    planned_version = dataset.version
    dataset.delete("id = 11")
    session = lance.Session()
    stats = []
    batches = []
    for state in states:
        reader = lance.scan_partial_state(
            dataset.uri,
            state,
            columns,
            predicate,
            storage_options={},
            base_store_params={},
            session=session,
            batch_size=1,
            batch_readahead=2,
            fragment_readahead=1,
            io_buffer_size=1 << 20,
            late_materialization=late_materialization,
            scan_stats_callback=stats.append,
        )
        batches.extend(reader)
    assert all(batch.num_rows <= 1 for batch in batches)
    assert pa.Table.from_batches(batches, expected.schema) == expected
    assert len(stats) == len(states)
    # The partial manifests must not reach the session's caches.
    full = lance.dataset(tmp_path, version=planned_version, session=session)
    assert full.count_rows() == 10


def test_scan_partial_state_errors(tmp_path: Path):
    dataset = lance.write_dataset(pa.table({"id": range(3)}), tmp_path)
    [split] = dataset.scanner().plan_splits()
    state = dataset.serialize_partial_state(split)
    with pytest.raises(ValueError, match="partial table state"):
        lance.scan_partial_state(dataset.uri, state[:-1], ["id"])
    # Zero the first tag of the manifest embedded as the state's first field.
    corrupt = bytearray(state)
    length_end = 1
    while corrupt[length_end] & 0x80:
        length_end += 1
    corrupt[length_end + 1] = 0
    with pytest.raises(ValueError, match="failed to decode Protobuf"):
        lance.scan_partial_state(dataset.uri, bytes(corrupt), ["id"])
    with pytest.raises(NotImplementedError, match="_rowoffset"):
        lance.scan_partial_state(dataset.uri, state, ["_rowoffset"])


def _substrait_aggregate(table, sql):
    from datafusion import SessionContext
    from datafusion.substrait import Plan, Producer

    ctx = SessionContext()
    ctx.register_record_batches("source", [table.to_batches()])
    query = ctx.sql(sql)
    # SQL puts aliases on a projection above the aggregate. Lance reads the
    # aggregate directly and takes its output names from the Substrait root.
    aggregate = query.logical_plan().inputs()[0]
    plan = json.loads(Producer.to_substrait_plan(aggregate, ctx).to_json())
    plan["relations"][0]["root"]["names"] = query.schema().names
    return Plan.from_json(json.dumps(plan)).encode()


@pytest.mark.parametrize(
    "tail_limits,tail_rows",
    [
        pytest.param({"unindexed_max_fragments": 1}, 4, id="fragments"),
        pytest.param({"unindexed_max_rows": 2}, 2, id="rows"),
        pytest.param({"unindexed_max_bytes": 1}, 1, id="bytes"),
    ],
)
def test_plan_splits_by_index(tmp_path, tail_limits, tail_rows):
    # Match the six-fragment prefix scan in the Rust split planner tests.
    ids = pa.chunked_array(
        [
            ["abc0", "x", None, "abc1"],
            ["x", "abc2", "abc3", None],
            ["abc4", "abc4", "x", "y"],
            [None, "z", "abc5", "abc6"],
            ["x", "abc7", None, "abc8"],
            ["abc9", "y", "abc10", None],
        ]
    )
    data = pa.table({"id": ids, "seq": range(24)})
    ds = lance.write_dataset(data.slice(0, 16), tmp_path, max_rows_per_file=4)
    ds.create_scalar_index("id", "BTREE")
    ds = lance.write_dataset(
        data.slice(16), tmp_path, mode="append", max_rows_per_file=4
    )
    ds.delete("seq IN (5, 20)")
    version = ds.version
    predicate = "id LIKE 'abc%'"
    aggregate = _substrait_aggregate(
        data,
        """SELECT count(*) AS n, count(DISTINCT id) AS ids,
                  sum(seq) AS total, avg(seq) AS mean FROM source""",
    )
    options = {"filter": predicate, "substrait_aggregate": aggregate}
    limits = {"indexed_max_fragments": 3, **tail_limits}
    read = ds.scanner(filter=predicate)
    agg_scan = ds.scanner(**options)
    splits = read.plan_splits(24, None, **limits)
    plan = agg_scan.plan_aggregate_splits(24, None, **limits)
    fragments = [f.fragment_id for f in ds.get_fragments()]
    assert len(fragments) == 6
    whole = [lance.FragmentSlice(i, 0, 4) for i in fragments]
    # Without index limits the same scanners still pack all six fragments.
    assert read.plan_splits(24) == agg_scan.plan_aggregate_splits(24).splits == [whole]
    expected = [whole[:3], [whole[3]]] + [
        [lance.FragmentSlice(i, offset, tail_rows)]
        for i in fragments[4:]
        for offset in range(0, 4, tail_rows)
    ]
    assert splits == plan.splits == expected

    # Workers must reopen the planned version even after another commit.
    ds.delete("seq = 0")
    rows = []
    for split in splits:
        worker = lance.dataset(tmp_path, version=version)
        batch = worker.to_table(filter=predicate, fragment_slices=split)
        rows.extend(batch["seq"].to_pylist())
    assert sorted(rows) == [0, 3, 6, 8, 9, 14, 15, 17, 19, 22]

    def partials():
        for split in reversed(plan.splits):
            worker = lance.dataset(tmp_path, version=version).scanner(**options)
            with worker.execute_aggregate_split(split) as reader:
                yield from reader

    assert plan.merge(partials()).read_all().to_pylist() == [
        {"n": 10, "ids": 9, "total": 113, "mean": 11.3}
    ]


def test_plan_splits_index_limits_empty_dataset(tmp_path):
    data = pa.table({"id": [1]})
    ds = lance.write_dataset(data.slice(0, 0), tmp_path)
    aggregate = _substrait_aggregate(data, "SELECT count(*) AS n FROM source")
    limits = {"indexed_max_fragments": 2, "unindexed_max_rows": 1}
    assert ds.scanner().plan_splits(**limits) == []
    plan = ds.scanner(substrait_aggregate=aggregate).plan_aggregate_splits(**limits)
    assert plan.splits == []
    assert plan.merge([]).read_all().to_pylist() == [{"n": 0}]


@pytest.mark.parametrize("saved_max", [False, True])
def test_dataset_reads_forward_substrait_aggregate(tmp_path, saved_max):
    data = pa.table({"x": [4, 5, 6]})
    ds = lance.write_dataset(data, tmp_path, max_rows_per_file=2)
    total = _substrait_aggregate(data, "SELECT sum(x) AS value FROM source")
    if saved_max:
        maximum = _substrait_aggregate(data, "SELECT max(x) AS value FROM source")
        ds = lance.dataset(
            ds.uri, default_scan_options={"substrait_aggregate": maximum}
        )
        assert pa.Table.from_batches(ds.to_batches()).to_pylist() == [{"value": 6}]
        assert ds.to_table().to_pylist() == [{"value": 6}]
    else:
        assert pa.Table.from_batches(ds.to_batches()).equals(data)
        assert ds.to_table().equals(data)

    expected = ds.scanner(substrait_aggregate=total).to_table()
    assert expected.to_pylist() == [{"value": 15}]
    assert ds.to_table(substrait_aggregate=total).equals(expected)
    tm.assert_frame_equal(ds.to_pandas(substrait_aggregate=total), expected.to_pandas())
    assert pa.Table.from_batches(ds.to_batches(substrait_aggregate=total)).equals(
        expected
    )


@pytest.mark.parametrize("stable", [False, True])
@pytest.mark.parametrize(
    "allow,block,expected",
    [
        ([0, 1, 4, 5, 6, 7], None, [1, 4, 5, 7]),
        (None, [2, 5], [1, 3, 4, 7]),
        ([0, 1, 4, 5, 6, 7], [2, 5], [1, 4, 7]),
        ([], None, []),
        (None, [], [1, 2, 3, 4, 5, 7]),
    ],
)
def test_row_id_masks_across_splits(tmp_path, stable, allow, block, expected):
    data = pa.table({"id": range(8)})
    ds = lance.write_dataset(
        data, tmp_path, max_rows_per_file=4, enable_stable_row_ids=stable
    )
    ids = ds.to_table(with_row_id=True)["_rowid"].to_pylist()
    ds.delete("id = 6")
    options = {"filter": "id > 0"}
    if allow is not None:
        options["row_addr_allowlist"] = lance.serialize_row_addrs(ids[i] for i in allow)
    if block is not None:
        options["row_addr_blocklist"] = lance.serialize_row_addrs(ids[i] for i in block)

    assert ds.to_table(**options)["id"].to_pylist() == expected
    assert ds.to_pandas(**options)["id"].tolist() == expected
    worker = lance.dataset(ds.uri, version=ds.version)
    rows = []
    for split in ds.scanner(**options).plan_splits(max_rows=2):
        rows.extend(worker.to_table(fragment_slices=split, **options)["id"].to_pylist())
    assert rows == expected

    aggregate = _substrait_aggregate(
        data, "SELECT count(*) AS n, sum(id) AS total FROM source"
    )
    totals = [{"n": len(expected), "total": sum(expected) if expected else None}]
    table = ds.to_table(substrait_aggregate=aggregate, **options)
    assert table.to_pylist() == totals
    tm.assert_frame_equal(
        ds.to_pandas(substrait_aggregate=aggregate, **options), table.to_pandas()
    )
    scanner = worker.scanner(substrait_aggregate=aggregate, **options)
    plan = scanner.plan_aggregate_splits(max_rows=2)
    batches = (
        b for split in plan.splits for b in scanner.execute_aggregate_split(split)
    )
    assert plan.merge(batches).read_all().to_pylist() == totals


@pytest.fixture
def aggregate_split_data(tmp_path):
    data = pa.table(
        {
            "id": pa.array(range(12), pa.int32()),
            "k": ["A", "A", "A", "B", "A", "A", "B", None, "A", "A", None, "A"],
            "x": pa.array(
                [2, 4, 2, None, 4, 12, None, 5, None, 100, 5, 200], pa.int32()
            ),
            "keep": [
                True,
                False,
                True,
                True,
                True,
                True,
                None,
                True,
                True,
                True,
                False,
                True,
            ],
        }
    )
    ds = lance.write_dataset(data, tmp_path, max_rows_per_file=4)
    ds.delete("id = 9")
    return ds, data


@pytest.mark.parametrize("aggregate", [False, True], ids=["read", "aggregate"])
def test_plan_splits_index_options(aggregate_split_data, aggregate):
    ds, data = aggregate_split_data
    if aggregate:
        expr = _substrait_aggregate(data, "SELECT count(*) AS n FROM source")
        plan = ds.scanner(substrait_aggregate=expr).plan_aggregate_splits
    else:
        plan = ds.scanner().plan_splits

    caps = (
        "indexed_max_fragments",
        "unindexed_max_fragments",
        "unindexed_max_rows",
        "unindexed_max_bytes",
    )
    with pytest.raises(TypeError):
        plan(8, None, 1)
    for cap in caps:
        with pytest.raises(ValueError, match=f"{cap}=0"):
            plan(**{cap: 0})
        for invalid in (-1, 2**64):
            with pytest.raises(OverflowError):
                plan(**{cap: invalid})
    for cap in ("max_rows", "max_bytes"):
        with pytest.raises(ValueError, match=f"unindexed_{cap}=9.*{cap}=8"):
            plan(**{cap: 8, f"unindexed_{cap}": 9})

    def slices(result):
        return result.splits if aggregate else result

    expected = slices(plan(max_rows=8, max_bytes=2**64 - 1))
    assert slices(plan(8, 2**64 - 1, **dict.fromkeys(caps))) == expected
    assert slices(plan(8, 2**64 - 1, unindexed_max_rows=8)) == expected
    assert len(slices(plan(**dict.fromkeys(caps, 2**64 - 1)))) == 1


@pytest.mark.parametrize("max_rows", [3, 4, 8], ids=["cut", "whole", "packed"])
def test_aggregate_splits(aggregate_split_data, max_rows):
    ds, data = aggregate_split_data
    aggregate = _substrait_aggregate(
        data,
        """SELECT k, count(*) AS n, count(x) AS present, sum(x) AS total,
                  avg(x) AS mean, min(x) AS lo, max(x) AS hi,
                  sum(x) FILTER (WHERE keep) AS kept
           FROM source GROUP BY k""",
    )
    options = {"filter": "id < 11", "substrait_aggregate": aggregate}
    version = ds.version
    scanner = ds.scanner(**options)
    expected = scanner.to_table().sort_by("k")
    assert expected.column_names == [
        "k",
        "n",
        "present",
        "total",
        "mean",
        "lo",
        "hi",
        "kept",
    ]
    plan = scanner.plan_aggregate_splits(max_rows=max_rows)
    assert isinstance(plan, lance.AggregateSplitPlan)
    assert all(sum(s.row_count for s in split) <= max_rows for split in plan.splits)
    assert plan.partial_schema != expected.schema
    assignments = plan.splits
    assignments[0].clear()
    assert plan.splits[0]
    with pytest.raises(TypeError, match="pickle"):
        pickle.dumps(plan)

    ds.delete("id = 5")

    def partials():
        for split in reversed(plan.splits):
            worker = lance.dataset(ds.uri, version=version).scanner(**options)
            with worker.execute_aggregate_split(iter(split)) as reader:
                assert reader.schema.equals(plan.partial_schema, check_metadata=True)
                yield from reader

    result = plan.merge(partials()).read_all().sort_by("k")
    assert result.equals(expected, check_metadata=True)
    assert [tuple(row.values()) for row in result.to_pylist()] == [
        ("A", 6, 5, 24, 4.8, 2, 12, 20),
        ("B", 2, 0, None, None, None, None, None),
        (None, 2, 2, 10, 5, 5, 5, 5),
    ]


def test_aggregate_split_ipc(aggregate_split_data):
    ds, data = aggregate_split_data
    aggregate = _substrait_aggregate(
        data,
        """SELECT k, count(DISTINCT x, keep) AS pairs,
                  count(DISTINCT k, x) AS keys, sum(DISTINCT x) AS total,
                  avg(DISTINCT x) AS mean, sum(DISTINCT x) FILTER (WHERE keep) AS kept,
                  count(id ORDER BY x) AS n, first_value(x ORDER BY id) AS first_x,
                  last_value(x ORDER BY id) AS last_x,
                  last_value(x ORDER BY id) FILTER (WHERE x IS NOT NULL) AS last_valid
           FROM source GROUP BY k""",
    )
    scanner = ds.scanner(substrait_aggregate=aggregate, filter="id < 11")
    plan = scanner.plan_aggregate_splits(max_bytes=1)
    assert len(plan.splits) > len(ds.get_fragments())
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, plan.partial_schema) as stream:
        for split in reversed(plan.splits):
            with scanner.execute_aggregate_split(split) as reader:
                for batch in reader:
                    stream.write_batch(batch)
    with pa.ipc.open_stream(sink.getvalue()) as reader:
        result = plan.merge(reader).read_all().sort_by("k")
    assert result.equals(scanner.to_table().sort_by("k"), check_metadata=True)
    assert [tuple(row.values()) for row in result.to_pylist()] == [
        ("A", 4, 3, 18, 6, 18, 6, 2, None, 12),
        ("B", 0, 0, None, None, None, 2, None, None, None),
        (None, 2, 0, 5, 5, 5, 2, 5, 5, 5),
    ]


@pytest.mark.parametrize("grouped", [False, True])
def test_aggregate_split_empty(aggregate_split_data, grouped):
    ds, data = aggregate_split_data
    sql = "SELECT count(*) AS n, avg(x) AS mean FROM source"
    if grouped:
        sql = "SELECT k, count(*) AS n, avg(x) AS mean FROM source GROUP BY k"
    aggregate = _substrait_aggregate(data, sql)
    scanner = ds.scanner(substrait_aggregate=aggregate, fragments=[])
    plan = scanner.plan_aggregate_splits()
    assert plan.splits == []
    expected = scanner.to_table()
    assert expected.num_rows == int(not grouped)
    if not grouped:
        assert expected.to_pylist() == [{"n": 0, "mean": None}]
    worker = ds.scanner(substrait_aggregate=aggregate)
    for partials in (
        [],
        pa.RecordBatchReader.from_batches(plan.partial_schema, []),
        worker.execute_aggregate_split([]),
    ):
        assert plan.merge(partials).read_all().equals(expected, check_metadata=True)


def test_aggregate_split_validation(aggregate_split_data):
    ds, data = aggregate_split_data
    with pytest.raises(ValueError, match="require Scanner::aggregate"):
        ds.scanner().plan_aggregate_splits()
    with pytest.raises(ValueError, match="require Scanner::aggregate"):
        ds.scanner().execute_aggregate_split([])
    with pytest.raises(ValueError):
        ds.scanner(substrait_aggregate=b"invalid")
    filtered = _substrait_aggregate(
        data, "SELECT COUNT(*) AS n FROM source WHERE id < 1"
    )
    with pytest.raises(ValueError, match="AggregateRel input.*scanner filter"):
        ds.scanner(substrait_aggregate=filtered)
    aggregate = _substrait_aggregate(data, "SELECT avg(x) FROM source")
    scanner = ds.scanner(substrait_aggregate=aggregate)
    with pytest.raises(NotImplementedError, match="plan_aggregate_splits"):
        scanner.plan_splits()
    for cap in ("max_rows", "max_bytes"):
        with pytest.raises(ValueError, match=f"{cap}=0"):
            scanner.plan_aggregate_splits(**{cap: 0})
        with pytest.raises(OverflowError):
            scanner.plan_aggregate_splits(**{cap: -1})
    for option in ({"limit": 1}, {"order_by": ["id"]}, {"fragment_slices": []}):
        invalid = ds.scanner(substrait_aggregate=aggregate, **option)
        with pytest.raises(NotImplementedError, match=next(iter(option))):
            invalid.plan_aggregate_splits()
        with pytest.raises(NotImplementedError, match=next(iter(option))):
            invalid.execute_aggregate_split([])
    with pytest.raises(TypeError, match="FragmentSlice"):
        scanner.execute_aggregate_split([(0, 0, 1)])
    with pytest.raises(OverflowError):
        scanner.execute_aggregate_split([lance.FragmentSlice(0, -1, 1)])
    with pytest.raises(ValueError, match="fragment_id=7"):
        scanner.execute_aggregate_split([lance.FragmentSlice(7, 0, 1)])


def test_aggregate_split_defaults(aggregate_split_data):
    from lance._dataset.scanner import serialize_row_addrs

    ds, data = aggregate_split_data
    count = _substrait_aggregate(data, "SELECT count(*) AS n FROM source")
    total = _substrait_aggregate(data, "SELECT sum(x) AS total FROM source")
    defaults = {"filter": "id < 11", "substrait_aggregate": count}
    scoped = lance.dataset(ds.uri, default_scan_options=defaults)
    masked = lance.dataset(
        ds.uri, default_scan_options={"row_addr_allowlist": serialize_row_addrs([0])}
    ).scanner(substrait_aggregate=count)
    for scanner, expected in [
        (scoped.scanner(), {"n": 10}),
        (scoped.scanner(substrait_aggregate=total), {"total": 34}),
        (masked, {"n": 1}),
    ]:
        plan = scanner.plan_aggregate_splits()
        batches = (
            b for split in plan.splits for b in scanner.execute_aggregate_split(split)
        )
        assert plan.merge(batches).read_all().to_pylist() == [expected]
    empty = masked.execute_aggregate_split([])
    assert masked.plan_aggregate_splits().merge(empty).read_all().to_pylist() == [
        {"n": 0}
    ]


def test_aggregate_split_merge_errors(aggregate_split_data):
    ds, data = aggregate_split_data
    aggregate = _substrait_aggregate(data, "SELECT avg(x) AS mean FROM source")
    scanner = ds.scanner(substrait_aggregate=aggregate, filter="id < 11")
    plan = scanner.plan_aggregate_splits()
    with pytest.raises(ValueError, match="state schema mismatch"):
        plan.merge(pa.RecordBatchReader.from_batches(scanner.to_reader().schema, []))
    for invalid in (pa.record_batch([], names=[]), pa.table({})):
        with pytest.raises(TypeError, match="iterable"):
            plan.merge(invalid)

    def partials():
        for split in plan.splits:
            yield from scanner.execute_aggregate_split(split)

    def failed():
        yield from partials()
        raise RuntimeError("worker failed after a batch")

    batch = next(partials())
    bad = batch.rename_columns(["wrong"] * batch.num_columns)
    for stream, message in [
        ([batch, bad], "state schema mismatch"),
        (
            pa.RecordBatchReader.from_batches(batch.schema, [batch, bad]),
            "state schema mismatch",
        ),
        ([batch, scanner.to_table().to_batches()[0]], "state schema mismatch"),
        ([batch, None], "partial RecordBatch"),
        (failed(), "worker failed after a batch"),
    ]:
        with pytest.raises(pa.ArrowException, match=message):
            plan.merge(stream).read_all()
    assert plan.merge(partials()).read_all().to_pylist() == [{"mean": 34 / 7}]


def test_aggregate_split_lifetime(aggregate_split_data):
    ds, data = aggregate_split_data
    aggregate = _substrait_aggregate(data, "SELECT count(*) AS n FROM source")
    scanner = ds.scanner(substrait_aggregate=aggregate)
    plan = scanner.plan_aggregate_splits()
    split = plan.splits[0]
    batch = next(scanner.execute_aggregate_split(split))
    started = threading.Event()
    release = threading.Event()
    stopped = threading.Event()
    read_again = threading.Event()

    def blocked():
        try:
            started.set()
            assert release.wait(10)
            yield batch
            read_again.set()
        finally:
            stopped.set()

    result = plan.merge(blocked())
    try:
        assert started.wait(10)
        result.close()
        result.close()
    finally:
        release.set()
    assert stopped.wait(10)
    assert not read_again.is_set()
    reader = scanner.execute_aggregate_split(split)
    result = plan.merge(reader)
    del scanner, plan, reader
    assert result.read_all().to_pylist() == [{"n": 4}]


def test_aggregate_split_close_before_first_read(aggregate_split_data, monkeypatch):
    ds, data = aggregate_split_data
    aggregate = _substrait_aggregate(data, "SELECT count(*) FROM source")
    plan = ds.scanner(substrait_aggregate=aggregate).plan_aggregate_splits()
    source = mock.MagicMock(spec=pa.RecordBatchReader, schema=plan.partial_schema)
    # Simulate cancellation before the executor polls its input.
    cancelled = SimpleNamespace(
        partial_schema=plan.partial_schema, merge=lambda reader: reader.close()
    )
    monkeypatch.setattr(plan, "_plan", cancelled)
    plan.merge(source)
    source.__enter__.return_value.__iter__.assert_not_called()
    source.__exit__.assert_called_once()


@pytest.mark.parametrize("distinct", ["", "DISTINCT "])
def test_aggregate_split_negative_scale(tmp_path, distinct):
    from decimal import Decimal

    data = pa.table(
        {"x": pa.array([Decimal("10"), Decimal("20")], pa.decimal128(10, -1))}
    )
    ds = lance.write_dataset(data, tmp_path)
    aggregate = _substrait_aggregate(data, f"SELECT avg({distinct}x) FROM source")
    scanner = ds.scanner(substrait_aggregate=aggregate)
    split = ds.scanner().plan_splits()[0]
    for read in (scanner.to_reader, scanner.to_table):
        with pytest.raises(ValueError, match="negative scale"):
            read()
    with pytest.raises(NotImplementedError, match="negative scale"):
        scanner.plan_aggregate_splits()
    with pytest.raises(NotImplementedError, match="negative scale"):
        scanner.execute_aggregate_split(split)


def test_aggregate_split_physical_schema(tmp_path):
    from decimal import Decimal

    data = pa.table(
        {
            "k": pa.array(['"a"', '"a"'], pa.json_()),
            "d": pa.array([Decimal("10"), Decimal("20")], pa.decimal128(10, 0)),
            "t": pa.array([5, 10], pa.duration("us")),
        }
    )
    ds = lance.write_dataset(data, tmp_path, max_rows_per_file=1)
    aggregate = _substrait_aggregate(
        data, "SELECT k, avg(d) AS mean, avg(t) AS elapsed FROM source GROUP BY k"
    )
    scanner = ds.scanner(substrait_aggregate=aggregate)
    plan = scanner.plan_aggregate_splits()
    assert plan.partial_schema.field(0).type == pa.large_binary()
    assert pa.decimal256(39, 0) in plan.partial_schema.types
    batches = (
        b for split in plan.splits for b in scanner.execute_aggregate_split(split)
    )
    result = plan.merge(batches).read_all()
    assert result.equals(scanner.to_table(), check_metadata=True)
    assert result.to_pylist() == [
        {"k": '"a"', "mean": Decimal("15"), "elapsed": timedelta(microseconds=7)}
    ]


def test_merge_data_legacy(tmp_path: Path):
    tab = pa.table({"a": range(100), "b": range(100)})
    lance.write_dataset(
        tab, tmp_path / "dataset", mode="append", data_storage_version="legacy"
    )

    dataset = lance.dataset(tmp_path / "dataset")

    # rejects partial data for non-nullable types
    new_tab = pa.table({"a": range(40), "c": range(40)})
    with pytest.raises(OSError, match=r"Column 'c' has null values of type: Int64"):
        dataset.merge(new_tab, "a")


def test_merge_data(tmp_path: Path):
    tab = pa.table({"a": range(100)})
    lance.write_dataset(tab, tmp_path / "dataset", mode="append")

    dataset = lance.dataset(tmp_path / "dataset")

    # accepts partial data for nullable types
    new_tab = pa.table({"a": range(40), "b": range(40)})
    dataset.merge(new_tab, "a")
    assert dataset.version == 2
    assert dataset.to_table() == pa.table(
        {
            "a": range(100),
            "b": pa.array(list(range(40)) + [None] * 60),
        }
    )

    # accepts a full merge
    new_tab = pa.table({"a": range(100), "c": range(100)})
    dataset.merge(new_tab, "a")
    assert dataset.version == 3
    assert dataset.to_table() == pa.table(
        {
            "a": range(100),
            "b": pa.array(list(range(40)) + [None] * 60),
            "c": range(100),
        }
    )

    # accepts a partial for string
    new_tab = pa.table({"a2": range(5), "d": ["a", "b", "c", "d", "e"]})
    dataset.merge(new_tab, left_on="a", right_on="a2")
    assert dataset.version == 4
    expected = pa.table(
        {
            "a": range(100),
            "b": pa.array(list(range(40)) + [None] * 60),
            "c": range(100),
            "d": ["a", "b", "c", "d", "e"] + [None] * 95,
        }
    )
    assert dataset.to_table() == expected
    # Verify we can also load from fresh instance
    dataset = lance.dataset(tmp_path / "dataset")
    assert dataset.to_table() == expected


@pytest.mark.parametrize(
    "default_scan_options",
    [
        None,
        {"columns": ["source_id"]},
        # `tag` is a new column for the merge, not a stored one.
        {"columns": {"tag": "status"}},
    ],
)
@pytest.mark.parametrize("right_on", [None, "source_id"])
def test_merge_ignore_overlapping_columns(
    tmp_path: Path, right_on, default_scan_options
):
    left = pa.table(
        {"id": [1, 2, 3, 4], "status": ["a", "b", None, "d"], "source_id": range(4)}
    )
    lance.write_dataset(left, tmp_path, max_rows_per_file=2)
    ds = lance.dataset(tmp_path, default_scan_options=default_scan_options)
    score = pa.field("score", pa.int64(), metadata={b"unit": b"points"})
    right = pa.table(
        {"status": [10, 20], right_on or "id": [3, 1], "tag": ["c", "a"]}
    ).add_column(1, score, pa.array([30, 10]))
    with pytest.raises(OSError, match="Column status exists in both sides"):
        ds.merge(right, "id", right_on=right_on)
    assert ds.version == 1

    ds.merge(
        right.to_reader(max_chunksize=1),
        "id",
        right_on=right_on,
        ignore_overlapping_columns=True,
        commit_message="Add scores",
    )
    reopened = lance.dataset(tmp_path)
    expected = left.append_column(score, pa.array([10, None, 30, None]))
    expected = expected.append_column("tag", pa.array(["a", None, "c", None]))
    assert reopened.to_table().equals(expected, check_metadata=True)
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Add scores"
    }


@pytest.mark.parametrize(
    "columns, message",
    [
        ({"status": [0], "id": [1]}, "nothing to merge"),
        (
            {"status": [0, 1], "id": [1, 1], "score": [3, 4]},
            "Duplicate right-side join key",
        ),
        ({"status": [0], "other_id": [1], "score": [3]}, "Column id does not exist"),
    ],
)
def test_merge_ignore_overlapping_columns_preserves_validation(columns, message):
    left = pa.table({"id": [1, 2], "status": ["a", "b"]})
    ds = lance.write_dataset(left, "memory://")
    right = pa.table(columns)
    with pytest.raises(OSError, match=message):
        ds.merge(right, "id", ignore_overlapping_columns=True)
    assert ds.version == 1
    assert ds.to_table() == left


@pytest.mark.parametrize("in_default_scan", [False, True])
def test_merge_ignore_overlapping_columns_skips_row_metadata(
    tmp_path: Path, in_default_scan
):
    left = pa.table({"id": [1, 2], "status": ["a", "b"]})
    lance.write_dataset(left, tmp_path, enable_stable_row_ids=True)
    columns = [
        "id",
        "_rowid",
        "_rowaddr",
        "_rowoffset",
        "_row_created_at_version",
        "_row_last_updated_at_version",
    ]
    options = {"columns": columns} if in_default_scan else None
    ds = lance.dataset(tmp_path, default_scan_options=options)
    score = pa.array([10, 20])
    right = ds.to_table(columns=columns).append_column("score", score)
    ds.merge(right, "id", ignore_overlapping_columns=True)
    assert lance.dataset(tmp_path).to_table() == left.append_column("score", score)


def test_merge_ignore_overlapping_columns_requires_bool():
    ds = lance.write_dataset(pa.table({"id": [1], "value": [2]}), "memory://")
    right = pa.table({"id": [1], "value": [3], "score": [4]})
    with pytest.raises(TypeError, match="ignore_overlapping_columns must be a bool"):
        ds.merge(right, "id", ignore_overlapping_columns="false")
    assert ds.version == 1


def test_merge_from_dataset(tmp_path: Path):
    tab1 = pa.table({"a": range(100), "b": range(100)})
    ds1 = lance.write_dataset(tab1, tmp_path / "dataset1", mode="append")

    tab2 = pa.table({"a": range(100), "c": range(100)})
    ds2 = lance.write_dataset(tab2, tmp_path / "dataset2", mode="append")

    ds1.merge(ds2.to_batches(), "a", schema=ds2.schema)
    assert ds1.version == 2
    assert ds1.to_table() == pa.table(
        {
            "a": range(100),
            "b": range(100),
            "c": range(100),
        }
    )


def test_merge_parquet_dataset_filtered_row_groups_partitions_and_fallback(
    tmp_path: Path, monkeypatch
):
    import pyarrow.dataset as pads
    import pyarrow.fs as pafs

    # 1. Filtered pre-subsetted 2-row-group Parquet fragment
    # (`row_group_ids=[1]` + `key >= 0`): key 0 from excluded row group 0 must
    # remain unmatched (None).
    pq_dir = tmp_path / "subset_pq"
    pq_dir.mkdir()
    pq_path = pq_dir / "part.parquet"
    pq_schema = pa.schema([("key", pa.int64()), ("payload", pa.large_binary())])
    with pq.ParquetWriter(pq_path, pq_schema) as writer:
        writer.write_table(
            pa.table(
                {"key": [0], "payload": [b"excluded_rg0"]},
                schema=pq_schema,
            )
        )
        writer.write_table(
            pa.table(
                {"key": [-1, 1], "payload": [b"filtered_out", b"included_rg1"]},
                schema=pq_schema,
            )
        )

    sub_fs = pafs.SubTreeFileSystem(str(pq_dir), pafs.LocalFileSystem())
    fmt = pads.ParquetFileFormat()
    full_frag = fmt.make_fragment("part.parquet", filesystem=sub_fs)
    rg1_frag = full_frag.subset(row_group_ids=[1])
    filtered_ds = pads.FileSystemDataset([rg1_frag], pq_schema, fmt, sub_fs).filter(
        pc.field("key") >= 0
    )

    seen_pq_kwargs = []
    real_parquet_file = pq.ParquetFile

    def spy_parquet_file(*args, **kwargs):
        seen_pq_kwargs.append((args, kwargs))
        return real_parquet_file(*args, **kwargs)

    monkeypatch.setattr(pq, "ParquetFile", spy_parquet_file)

    left = lance.write_dataset(
        pa.table({"key": pa.array([0, 1, -1], type=pa.int64())}),
        tmp_path / "ds_subset",
    )
    left.merge(filtered_ds, "key")
    assert left.to_table() == pa.table(
        {
            "key": pa.array([0, 1, -1], type=pa.int64()),
            "payload": pa.array([None, b"included_rg1", None], type=pa.large_binary()),
        }
    )
    assert len(seen_pq_kwargs) == 1
    assert seen_pq_kwargs[0][1]["filesystem"] == sub_fs
    assert seen_pq_kwargs[0][1]["pre_buffer"] is False
    assert seen_pq_kwargs[0][1]["buffer_size"] == 65536

    # 2. Hive-partitioned Parquet directory + explicit `schema` cast.
    hive_dir = tmp_path / "hive_pq"
    (hive_dir / "part=alpha").mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "key": pa.array([0, 1], type=pa.int32()),
                "v": pa.array([10, 20], type=pa.int32()),
            }
        ),
        hive_dir / "part=alpha" / "data.parquet",
    )
    hive_ds = pads.dataset(hive_dir, format="parquet", partitioning="hive")
    cast_schema = pa.schema(
        [
            pa.field("key", pa.int64()),
            pa.field("v", pa.int64()),
            pa.field("part", pa.string()),
        ]
    )
    left_hive = lance.write_dataset(
        pa.table({"key": pa.array([0, 1, 2], type=pa.int64())}),
        tmp_path / "ds_hive",
    )
    left_hive.merge(hive_ds, "key", schema=cast_schema)
    assert left_hive.to_table() == pa.table(
        {
            "key": pa.array([0, 1, 2], type=pa.int64()),
            "v": pa.array([10, 20, None], type=pa.int64()),
            "part": pa.array(["alpha", "alpha", None], type=pa.string()),
        }
    )

    # 3. Scanner fallback (non-Parquet IPC filtered dataset) preserves dataset filter.
    ipc_path = tmp_path / "data.ipc"
    with pa.ipc.new_file(ipc_path, pq_schema) as ipc_writer:
        ipc_writer.write_table(
            pa.table({"key": [0, 1], "payload": [b"zero", b"one"]}, schema=pq_schema)
        )
    filtered_ipc = pads.dataset(ipc_path, format="ipc").filter(pc.field("key") >= 1)
    left_ipc = lance.write_dataset(
        pa.table({"key": pa.array([0, 1], type=pa.int64())}),
        tmp_path / "ds_ipc",
    )
    left_ipc.merge(filtered_ipc, "key")
    assert left_ipc.to_table() == pa.table(
        {
            "key": pa.array([0, 1], type=pa.int64()),
            "payload": pa.array([None, b"one"], type=pa.large_binary()),
        }
    )

    # 4. Native `LanceDataset` dispatch must still go through `data_obj.scanner()`.
    rhs_lance = lance.write_dataset(
        pa.table({"key": pa.array([0, 1], type=pa.int64()), "extra": ["a", "b"]}),
        tmp_path / "rhs_lance",
    )
    scanner_called = []
    real_scanner = rhs_lance.scanner

    def spy_scanner(*args, **kwargs):
        scanner_called.append(True)
        return real_scanner(*args, **kwargs)

    monkeypatch.setattr(rhs_lance, "scanner", spy_scanner)
    left_lance = lance.write_dataset(
        pa.table({"key": pa.array([0, 1], type=pa.int64())}),
        tmp_path / "ds_lance",
    )
    left_lance.merge(rhs_lance, "key")
    assert scanner_called == [True]
    assert left_lance.to_table().column("extra").to_pylist() == ["a", "b"]


def test_merge_parquet_dictionary_encoded_batch_cap(tmp_path: Path):
    import pyarrow.dataset as pads
    from lance.types import _coerce_merge_reader

    pq_path = tmp_path / "dict.parquet"
    payload_val = b"x" * (512 * 1024)
    tbl = pa.table(
        {
            "key": pa.array(list(range(64)), type=pa.int64()),
            "payload": pa.array([payload_val] * 64, type=pa.large_binary()),
        }
    )
    pq.write_table(tbl, pq_path, use_dictionary=["payload"])
    meta = pq.read_metadata(pq_path)
    col_meta = meta.row_group(0).column(1)
    assert col_meta.has_dictionary_page or (
        set(col_meta.encodings) & {"PLAIN_DICTIONARY", "RLE_DICTIONARY"}
    )

    reader = _coerce_merge_reader(pads.dataset(pq_path, format="parquet"))
    batch_sizes = [b.num_rows for b in reader]
    assert sum(batch_sizes) == 64
    assert max(batch_sizes) <= 16


def test_merge_parquet_partition_precedence_and_options(tmp_path: Path):
    import datetime

    import pyarrow.dataset as pads
    import pyarrow.fs as pafs

    # 1. Conflicting partition constant vs physical column: partition must win.
    part_root = tmp_path / "part_conflict"
    part_dir = part_root / "part=dir"
    part_dir.mkdir(parents=True)
    pq.write_table(
        pa.table({"part": ["file"], "extra": ["from_dir_partition"]}),
        part_dir / "data.parquet",
    )
    part_ds = pads.dataset(part_root, format="parquet", partitioning="hive")
    left_part = lance.write_dataset(
        pa.table({"part": ["dir", "file"]}), tmp_path / "left_part"
    )
    left_part.merge(part_ds, "part")
    assert left_part.to_table() == pa.table(
        {
            "part": ["dir", "file"],
            "extra": ["from_dir_partition", None],
        }
    )

    # 2. Buffer-backed ParquetFileFragment (`frag.path == "<Buffer>"`).
    buf_tbl = pa.table({"key": [0, 1], "val": [b"b0", b"b1"]})
    sink = pa.BufferOutputStream()
    pq.write_table(buf_tbl, sink)
    fmt = pads.ParquetFileFormat()
    bfrag = fmt.make_fragment(sink.getvalue())
    bds = pads.FileSystemDataset([bfrag], buf_tbl.schema, fmt, pafs.LocalFileSystem())
    left_buf = lance.write_dataset(pa.table({"key": [0, 1]}), tmp_path / "left_buf")
    left_buf.merge(bds, "key")
    assert left_buf.to_table() == buf_tbl

    # 3. INT96 timestamp with `coerce_int96_timestamp_unit="us"` (year 2500).
    int96_path = tmp_path / "int96.parquet"
    ts_2500 = pa.scalar(16725225600000000, type=pa.timestamp("us"))
    pq.write_table(
        pa.table({"key": [1], "ts": pa.array([ts_2500])}),
        int96_path,
        use_deprecated_int96_timestamps=True,
    )
    int96_ds = pads.dataset(
        int96_path, format=pads.ParquetFileFormat(coerce_int96_timestamp_unit="us")
    )
    left_int96 = lance.write_dataset(pa.table({"key": [1]}), tmp_path / "left_int96")
    left_int96.merge(int96_ds, "key")
    assert left_int96.to_table().column("ts").to_pylist() == [
        datetime.datetime(2500, 1, 1, 0, 0)
    ]

    # 4. Non-default ParquetReadOptions (`dictionary_columns`) falls back cleanly.
    dict_opt_path = tmp_path / "dict_opt.parquet"
    pq.write_table(pa.table({"key": [1, 2], "tag": ["x", "y"]}), dict_opt_path)
    dict_opt_ds = pads.dataset(
        dict_opt_path, format=pads.ParquetFileFormat(dictionary_columns={"tag"})
    )
    left_dict = lance.write_dataset(pa.table({"key": [1, 2]}), tmp_path / "left_dict")
    left_dict.merge(dict_opt_ds, "key")
    assert left_dict.to_table().column("tag").to_pylist() == ["x", "y"]


def test_merge_parquet_fully_filtered_rhs(tmp_path: Path):
    import pyarrow.dataset as pads

    pq_path = tmp_path / "filtered_empty.parquet"
    pq.write_table(
        pa.table(
            {
                "key": pa.array([1, 2, 3], type=pa.int64()),
                "payload": pa.array(["a", "b", "c"], type=pa.string()),
            }
        ),
        pq_path,
    )

    # Row-group-pruned filter AND row-level filter excluding all rows.
    for idx, filt in enumerate(
        [
            pc.field("key") > 100,
            (pc.field("key") == 2) & (pc.field("payload") == "missing"),
        ]
    ):
        rhs = pads.dataset(pq_path, format="parquet").filter(filt)
        ds = lance.write_dataset(
            pa.table({"key": pa.array([1, 2], type=pa.int64())}),
            tmp_path / f"ds_empty_filt_{idx}",
        )
        ds.merge(rhs, "key")
        assert ds.to_table() == pa.table(
            {
                "key": pa.array([1, 2], type=pa.int64()),
                "payload": pa.array([None, None], type=pa.string()),
            }
        )


def test_merge_parquet_clustered_and_fixed_size_dict_batch_cap(tmp_path: Path):
    import pyarrow.dataset as pads
    from lance.types import _coerce_merge_reader

    # 1. Clustered wide LargeBinary: 32 x 2 MiB + 4096 empty rows in one 64 MiB RG.
    clust_path = tmp_path / "clustered.parquet"
    vals = [b"x" * (2 * 1024 * 1024)] * 32 + [b""] * 4096
    pq.write_table(
        pa.table(
            {
                "key": pa.array(range(len(vals)), type=pa.int64()),
                "payload": pa.array(vals, type=pa.large_binary()),
            }
        ),
        clust_path,
        row_group_size=len(vals),
        use_dictionary=False,
        compression="NONE",
        data_page_size=65536,
        write_batch_size=1,
    )
    clust_reader = _coerce_merge_reader(pads.dataset(clust_path, format="parquet"))
    clust_max_bytes = 0
    clust_rows = 0
    for batch in clust_reader:
        clust_max_bytes = max(clust_max_bytes, batch.nbytes)
        clust_rows += batch.num_rows
    assert clust_rows == len(vals)
    assert clust_max_bytes <= 16 * 1024 * 1024 + 4096

    # 2. Dictionary-encoded FixedSizeBinary(512 KiB) x 64 rows (32 MiB decoded).
    fsb_path = tmp_path / "fsb_dict.parquet"
    elem = b"z" * (512 * 1024)
    pq.write_table(
        pa.table(
            {
                "key": pa.array(range(64), type=pa.int64()),
                "payload": pa.array([elem] * 64, type=pa.binary(512 * 1024)),
            }
        ),
        fsb_path,
        row_group_size=64,
        use_dictionary=True,
    )
    fsb_meta = pq.read_metadata(fsb_path).row_group(0).column(1)
    assert fsb_meta.has_dictionary_page or (
        set(fsb_meta.encodings) & {"PLAIN_DICTIONARY", "RLE_DICTIONARY"}
    )
    fsb_reader = _coerce_merge_reader(pads.dataset(fsb_path, format="parquet"))
    fsb_max_bytes = 0
    fsb_rows = 0
    for batch in fsb_reader:
        fsb_max_bytes = max(fsb_max_bytes, batch.nbytes)
        fsb_rows += batch.num_rows
    assert fsb_rows == 64
    assert fsb_max_bytes <= 16 * 1024 * 1024 + 4096

    # 3. DELTA_BYTE_ARRAY shared-prefix 32 x 1 MiB (~1 MiB raw, 32 MiB decoded).
    delta_path = tmp_path / "delta_byte_array.parquet"
    prefix = b"P" * (1024 * 1024 - 16)
    delta_vals = [prefix + f"{i:016d}".encode() for i in range(32)]
    pq.write_table(
        pa.table(
            {
                "key": pa.array(range(32), type=pa.int64()),
                "payload": pa.array(delta_vals, type=pa.large_binary()),
            }
        ),
        delta_path,
        row_group_size=32,
        use_dictionary=False,
        compression="NONE",
        column_encoding={"payload": "DELTA_BYTE_ARRAY"},
    )
    delta_max_bytes = 0
    delta_rows = 0
    for batch in _coerce_merge_reader(pads.dataset(delta_path, format="parquet")):
        delta_max_bytes = max(delta_max_bytes, batch.nbytes)
        delta_rows += batch.num_rows
    assert delta_rows == 32
    assert delta_max_bytes <= 16 * 1024 * 1024 + 4096

    # 4. Clustered 3 x 6 MiB PLAIN values (18 MiB RG > 16 MiB target -> batch_size=1).
    plain_path = tmp_path / "clustered_3x6m.parquet"
    plain_vals = [b"A" * (6 * 1024 * 1024)] * 3 + [b""] * 100
    pq.write_table(
        pa.table(
            {
                "key": pa.array(range(len(plain_vals)), type=pa.int64()),
                "payload": pa.array(plain_vals, type=pa.large_binary()),
            }
        ),
        plain_path,
        row_group_size=len(plain_vals),
        use_dictionary=False,
        compression="NONE",
        data_page_size=65536,
        write_batch_size=1,
    )
    plain_max_bytes = 0
    plain_rows = 0
    for batch in _coerce_merge_reader(pads.dataset(plain_path, format="parquet")):
        plain_max_bytes = max(plain_max_bytes, batch.nbytes)
        plain_rows += batch.num_rows
    assert plain_rows == len(plain_vals)
    assert plain_max_bytes <= 16 * 1024 * 1024 + 4096

    # 5. Schema-evolution missing wide FixedSizeList<Float32, 4096> (16 KiB/row)
    #    bounded on BOTH physical-col and partition-only reconstruction paths.
    evo_dir = tmp_path / "evo_missing_vec"
    evo_part = evo_dir / "part=1"
    evo_part.mkdir(parents=True)
    pq.write_table(
        pa.table({"key": pa.array(range(1200), type=pa.int64())}),
        evo_part / "old.parquet",
    )
    vec_type = pa.list_(pa.float32(), 4096)
    part_dt = pa.dictionary(pa.int32(), pa.int32())
    hive_part = pads.HivePartitioning(
        pa.schema([("part", part_dt)]),
        dictionaries={"part": pa.array([1], type=pa.int32())},
    )
    evo_schema = pa.schema(
        [
            ("key", pa.int64()),
            ("part", part_dt),
            ("vec", vec_type),
        ]
    )
    evo_ds = pads.dataset(
        evo_dir,
        format="parquet",
        schema=evo_schema,
        partitioning=hive_part,
    )
    evo_max_bytes = 0
    evo_rows = 0
    for batch in _coerce_merge_reader(evo_ds):
        evo_max_bytes = max(evo_max_bytes, batch.nbytes)
        evo_rows += batch.num_rows
        assert batch.column("part").to_pylist() == [1] * batch.num_rows
    assert evo_rows == 1200
    assert evo_max_bytes <= 16 * 1024 * 1024 + 4096

    # Partition-only reconstruction path (no physical cols projected from file).
    part_only_schema = pa.schema(
        [
            ("part", part_dt),
            ("vec", vec_type),
        ]
    )
    part_only_ds = pads.dataset(
        evo_dir,
        format="parquet",
        schema=part_only_schema,
        partitioning=hive_part,
    )
    po_max_bytes = 0
    po_rows = 0
    for batch in _coerce_merge_reader(part_only_ds):
        po_max_bytes = max(po_max_bytes, batch.nbytes)
        po_rows += batch.num_rows
    assert po_rows == 1200
    assert po_max_bytes <= 16 * 1024 * 1024 + 4096

    # 6. File-like fragments (`io.BytesIO`, `pa.BufferReader`) fall back cleanly.
    import io

    import pyarrow.fs as pafs

    fl_tbl = pa.table({"key": [0, 1], "val": [b"x", b"y"]})
    sink = pa.BufferOutputStream()
    pq.write_table(fl_tbl, sink)
    raw = sink.getvalue().to_pybytes()
    fmt = pads.ParquetFileFormat()
    for src in (io.BytesIO(raw), pa.BufferReader(sink.getvalue())):
        frag = fmt.make_fragment(src)
        fl_ds = pads.FileSystemDataset(
            [frag], fl_tbl.schema, fmt, pafs.LocalFileSystem()
        )
        out_tbl = _coerce_merge_reader(fl_ds).read_all()
        assert out_tbl.equals(fl_tbl)

    # 7. Nested list<binary> dict & list<int32> RLE-null child expansion bounded.
    lbin_path = tmp_path / "list_bin_dict.parquet"
    elem = b"B" * (256 * 1024)
    pq.write_table(
        pa.table(
            {
                "key": pa.array(range(16), type=pa.int64()),
                "payload": pa.array(
                    [[elem] * 8 for _ in range(16)], type=pa.list_(pa.binary())
                ),
            }
        ),
        lbin_path,
        row_group_size=16,
        use_dictionary=True,
    )
    lbin_batches = list(_coerce_merge_reader(pads.dataset(lbin_path, format="parquet")))
    assert sum(b.num_rows for b in lbin_batches) == 16
    assert max(b.nbytes for b in lbin_batches) <= 16 * 1024 * 1024 + 4096

    lint_path = tmp_path / "list_int_nulls.parquet"
    offsets = pa.array([i * 64000 for i in range(81)], type=pa.int32())
    larr = pa.ListArray.from_arrays(offsets, pa.nulls(80 * 64000, type=pa.int32()))
    pq.write_table(
        pa.table({"key": pa.array(range(80), type=pa.int64()), "payload": larr}),
        lint_path,
        row_group_size=80,
        use_dictionary=False,
    )
    lint_batches = list(_coerce_merge_reader(pads.dataset(lint_path, format="parquet")))
    assert sum(b.num_rows for b in lint_batches) == 80
    assert max(b.nbytes for b in lint_batches) <= 16 * 1024 * 1024 + 4096

    # 8. Missing FixedSizeList<string, 4096> accounts for child offsets on both paths.
    fsl_str = pa.list_(pa.string(), 4096)
    for evo_sub_schema in (
        pa.schema([("key", pa.int64()), ("part", part_dt), ("fsl_str", fsl_str)]),
        pa.schema([("part", part_dt), ("fsl_str", fsl_str)]),
    ):
        sub_ds = pads.dataset(
            evo_dir,
            format="parquet",
            schema=evo_sub_schema,
            partitioning=hive_part,
        )
        sub_max = 0
        sub_rows = 0
        for batch in _coerce_merge_reader(sub_ds):
            sub_max = max(sub_max, batch.nbytes)
            sub_rows += batch.num_rows
        assert sub_rows == 1200
        assert sub_max <= 16 * 1024 * 1024 + 4096

    # 9. Dotted top-level column name ("event.key") maps to its Parquet leaf metadata.
    dot_path = tmp_path / "dotted_key.parquet"
    dot_vals = [bytes([(i % 251) + 1]) * (2 * 1024 * 1024) for i in range(16)]
    pq.write_table(
        pa.table(
            {
                "event.key": pa.array(dot_vals, type=pa.large_binary()),
                "v": pa.array(range(16), type=pa.int64()),
            }
        ),
        dot_path,
        row_group_size=16,
        use_dictionary=False,
        compression="NONE",
        data_page_size=65536,
        write_batch_size=1,
    )
    dot_batches = list(_coerce_merge_reader(pads.dataset(dot_path, format="parquet")))
    assert sum(b.num_rows for b in dot_batches) == 16
    assert max(b.nbytes for b in dot_batches) <= 16 * 1024 * 1024 + 4096

    # 10. Dotted literal column ("event.key") colliding with unprojected struct
    #     `event { key }` must bound the RAW decoded batch inside `iter_batches`.
    col_path = tmp_path / "dotted_collision.parquet"
    wide_nested = [bytes([(i % 251) + 1]) * (1024 * 1024) for i in range(24)]
    pq.write_table(
        pa.table(
            {
                "id": pa.array(range(24), type=pa.int64()),
                "event.key": pa.array([f"k{i}" for i in range(24)], type=pa.string()),
                "event": pa.array(
                    [{"key": v} for v in wide_nested],
                    type=pa.struct([("key", pa.large_binary())]),
                ),
            }
        ),
        col_path,
        row_group_size=24,
        use_dictionary=False,
        compression="NONE",
        data_page_size=65536,
        write_batch_size=1,
    )
    proj_schema = pa.schema([("id", pa.int64()), ("event.key", pa.string())])
    col_ds = pads.dataset(col_path, format="parquet", schema=proj_schema)
    raw_max_bytes = 0
    orig_iter = pq.ParquetFile.iter_batches

    def spy_iter(self, *args, **kwargs):
        nonlocal raw_max_bytes
        for raw_b in orig_iter(self, *args, **kwargs):
            raw_max_bytes = max(raw_max_bytes, raw_b.nbytes)
            yield raw_b

    pq.ParquetFile.iter_batches = spy_iter
    try:
        col_batches = list(_coerce_merge_reader(col_ds))
    finally:
        pq.ParquetFile.iter_batches = orig_iter
    assert sum(b.num_rows for b in col_batches) == 24
    assert raw_max_bytes <= 16 * 1024 * 1024 + 4096

    # 11. Deeply nested dict list<list<fixed_size_binary[16]>> must keep the
    #     conservative calculation so inner list offsets cannot breach 16 MiB.
    deep_path = tmp_path / "deep_nested_fsb16.parquet"
    inner_vals = pa.array([b"0123456789abcdef"] * (512 * 2000), type=pa.binary(16))
    inner_list = pa.ListArray.from_arrays(
        pa.array(range(512 * 2000 + 1), type=pa.int32()), inner_vals
    )
    outer_list = pa.ListArray.from_arrays(
        pa.array([i * 2000 for i in range(513)], type=pa.int32()), inner_list
    )
    pq.write_table(
        pa.table({"id": pa.array(range(512), type=pa.int64()), "v": outer_list}),
        deep_path,
        row_group_size=512,
        use_dictionary=True,
    )
    deep_raw_max = 0

    def spy_deep(self, *args, **kwargs):
        nonlocal deep_raw_max
        for raw_b in orig_iter(self, *args, **kwargs):
            deep_raw_max = max(deep_raw_max, raw_b.nbytes)
            yield raw_b

    pq.ParquetFile.iter_batches = spy_deep
    try:
        deep_batches = list(
            _coerce_merge_reader(pads.dataset(deep_path, format="parquet"))
        )
    finally:
        pq.ParquetFile.iter_batches = orig_iter
    assert sum(b.num_rows for b in deep_batches) == 512
    assert deep_raw_max <= 16 * 1024 * 1024 + 4096


def test_delete_data(tmp_path: Path):
    # We pass schema explicitly since we want b to be non-nullable.
    schema = pa.schema(
        [
            pa.field("a", pa.int64()),
            pa.field("b", pa.int64(), nullable=False),
        ]
    )
    tab = pa.table({"a": range(100), "b": range(100)}, schema=schema)
    lance.write_dataset(tab, tmp_path / "dataset", mode="append")

    dataset = lance.dataset(tmp_path / "dataset")

    dataset.delete("a < 10")
    dataset.delete("b in (98, 99)")
    assert dataset.version == 3
    assert dataset.to_table() == pa.table(
        {"a": range(10, 98), "b": range(10, 98)}, schema=schema
    )

    dataset.delete(pa_ds.field("a") < 20)
    assert dataset.version == 4
    assert dataset.to_table() == pa.table(
        {"a": range(20, 98), "b": range(20, 98)}, schema=schema
    )

    # These sorts of filters were previously used as a work-around for not
    # supporting "WHERE true". But now we need to make sure they still work
    # even with presence of expression simplification passes.
    old_version = dataset.version
    dataset.delete("b IS NOT NULL")
    assert dataset.count_rows() == 0

    dataset = lance.dataset(tmp_path / "dataset", version=old_version)
    dataset.restore()
    assert dataset.count_rows() > 0
    dataset.delete("true")
    assert dataset.count_rows() == 0


@pytest.mark.parametrize(
    "predicate", ["id = 1", pc.field("id") == 1], ids=["sql", "arrow"]
)
def test_delete_commit_message(tmp_path: Path, predicate):
    dataset = lance.write_dataset(pa.table({"id": [0, 1, 2]}), tmp_path)

    assert dataset.delete(predicate, commit_message="Remove row 1") == {
        "num_deleted_rows": 1
    }

    reopened = lance.dataset(tmp_path)
    assert reopened.to_table().to_pydict() == {"id": [0, 2]}
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Remove row 1"
    }


def test_delete_rejects_trailing_clause(tmp_path: Path):
    data = pa.table({"a": [0, 1, 2, 3], "b": [10, 20, 30, 40]})
    dataset = lance.write_dataset(data, tmp_path, max_rows_per_file=2)
    assert len(dataset.get_fragments()) == 2

    with pytest.raises(OSError, match="found LIMIT after it"):
        dataset.delete("a > 0 LIMIT 1")
    reopened = lance.dataset(tmp_path)
    assert reopened.version == 1
    assert reopened.to_table() == data


@pytest.mark.parametrize(
    "predicate, remaining_ids",
    [
        pytest.param(pc.field("s") != "C:\\temp", [0, 3], id="escaped_string"),
        pytest.param(
            pc.field("s").isin(["C:\\temp", 'say "hi"']),
            [2, 3],
            id="isin_and_quote",
        ),
        pytest.param(~(pc.field("s") == "plain"), [2, 3], id="negation"),
        pytest.param(pc.field("s").is_null(), [0, 1, 2], id="is_null"),
    ],
)
def test_delete_pyarrow_expression(tmp_path: Path, predicate, remaining_ids):
    data = pa.table(
        {
            "id": [0, 1, 2, 3],
            "vec": pa.array(
                [[0.0], [1.0], [2.0], [3.0]], type=pa.list_(pa.float32(), 1)
            ),
            "s": ["C:\\temp", 'say "hi"', "plain", None],
        }
    )
    dataset = lance.write_dataset(data, tmp_path, max_rows_per_file=2)
    assert len(dataset.get_fragments()) == 2

    deleted_rows = len(data) - len(remaining_ids)
    assert dataset.count_rows(filter=predicate) == deleted_rows
    assert dataset.delete(predicate) == {"num_deleted_rows": deleted_rows}
    assert sorted(dataset.to_table()["id"].to_pylist()) == remaining_ids


def check_merge_stats(merge_dict, expected):
    assert (
        merge_dict["num_inserted_rows"],
        merge_dict["num_updated_rows"],
        merge_dict["num_deleted_rows"],
    ) == expected


@pytest.mark.parametrize(
    "source", ["table", "reader", "arrow_dataset", "lance_dataset"]
)
def test_merge_insert_conflict_after_overwrite(tmp_path: Path, source):
    data = pa.table({"id": range(8), "v": range(8)})
    ds = lance.write_dataset(data, tmp_path / "target", max_rows_per_file=4)
    stale = lance.dataset(tmp_path / "target")
    ds.insert(data, mode="overwrite")

    incoming = pa.table({"id": [1], "v": [10]})
    if source == "reader":
        incoming = incoming.to_reader()
    elif source == "arrow_dataset":
        incoming = pa_ds.dataset(incoming)
    elif source == "lance_dataset":
        incoming = lance.write_dataset(incoming, tmp_path / "source")

    with pytest.raises(CommitConflictError) as exc_info:
        stale.merge_insert("id").when_matched_update_all().execute(incoming)
    assert exc_info.value.retryable is False


def test_merge_insert(tmp_path: Path):
    nrows = 1000
    # Create a schema with some metadata to regress an issue where the metadata
    # caused schema comparison problems in merge_insert.
    schema = pa.schema(
        [
            pa.field("a", pa.int64()),
            pa.field("b", pa.int64()),
            pa.field("c", pa.int64()),
        ],
        metadata={"foo": "bar"},
    )
    table = pa.Table.from_pydict(
        {
            "a": range(nrows),
            "b": [1 for _ in range(nrows)],
            "c": [x % 2 for x in range(nrows)],
        },
        schema=schema,
    )
    dataset = lance.write_dataset(
        table, tmp_path / "dataset", mode="create", max_rows_per_file=100
    )
    version = dataset.version

    new_table = pa.Table.from_pydict(
        {
            "a": range(300, 300 + nrows),
            "b": [2 for _ in range(nrows)],
            "c": [0 for _ in range(nrows)],
        },
        schema=schema,
    )

    is_new = pc.field("b") == 2

    merge_dict = (
        dataset.merge_insert("a")
        .when_not_matched_insert_all()
        .retry_timeout(timedelta(seconds=5))
        .conflict_retries(0)
        .execute(new_table)
    )
    table = dataset.to_table()
    assert table.num_rows == 1300
    assert table.filter(is_new).num_rows == 300
    check_merge_stats(merge_dict, (300, 0, 0))

    dataset = lance.dataset(tmp_path / "dataset", version=version)
    dataset.restore()
    merge_dict = dataset.merge_insert("a").when_matched_update_all().execute(new_table)
    table = dataset.to_table()
    assert table.num_rows == 1000
    assert table.filter(is_new).num_rows == 700
    check_merge_stats(merge_dict, (0, 700, 0))

    dataset = lance.dataset(tmp_path / "dataset", version=version)
    dataset.restore()
    merge_dict = (
        dataset.merge_insert("a")
        .when_not_matched_insert_all()
        .when_matched_update_all()
        .execute(new_table)
    )
    table = dataset.to_table()
    assert table.num_rows == 1300
    assert table.filter(is_new).num_rows == 1000
    check_merge_stats(merge_dict, (300, 700, 0))

    dataset = lance.dataset(tmp_path / "dataset", version=version)
    dataset.restore()
    merge_dict = (
        dataset.merge_insert("a")
        .when_not_matched_insert_all()
        .when_matched_update_all("target.c == source.c")
        .execute(new_table)
    )
    table = dataset.to_table()
    assert table.num_rows == 1300
    assert table.filter(is_new).num_rows == 650
    check_merge_stats(merge_dict, (300, 350, 0))

    dataset = lance.dataset(tmp_path / "dataset", version=version)
    dataset.restore()
    merge_dict = (
        dataset.merge_insert("a").when_not_matched_by_source_delete().execute(new_table)
    )
    table = dataset.to_table()
    assert table.num_rows == 700
    assert table.filter(is_new).num_rows == 0
    check_merge_stats(merge_dict, (0, 0, 300))

    dataset = lance.dataset(tmp_path / "dataset", version=version)
    dataset.restore()
    merge_dict = (
        dataset.merge_insert("a")
        .when_not_matched_by_source_delete("a < 100")
        .when_not_matched_insert_all()
        .execute(new_table)
    )

    table = dataset.to_table()
    assert table.num_rows == 1200
    assert table.filter(is_new).num_rows == 300
    check_merge_stats(merge_dict, (300, 0, 100))

    # If the user doesn't specify anything then the merge_insert is
    # a no-op and the operation fails
    dataset = lance.dataset(tmp_path / "dataset", version=version)
    dataset.restore()
    with pytest.raises(ValueError):
        merge_dict = dataset.merge_insert("a").execute(new_table)
        check_merge_stats(merge_dict, (None, None, None))


@pytest.mark.parametrize("materialized", [True, False])
def test_merge_insert_input_kinds(tmp_path: Path, materialized: bool):
    # A materialized pa.Table is routed through the in-memory (MemTable) path,
    # while a RecordBatchReader is routed through the streaming path. Both must
    # produce identical results.
    schema = pa.schema([pa.field("id", pa.int64()), pa.field("value", pa.int64())])
    base = pa.table({"id": range(5), "value": [0] * 5}, schema=schema)
    new = pa.table({"id": [1, 2, 5, 6], "value": [10, 20, 50, 60]}, schema=schema)

    dataset = lance.write_dataset(base, tmp_path / "dataset", mode="create")
    source = new if materialized else new.to_reader()

    dataset.merge_insert(
        "id"
    ).when_matched_update_all().when_not_matched_insert_all().execute(source)

    result = dataset.to_table().sort_by("id").to_pydict()
    assert result == {
        "id": [0, 1, 2, 3, 4, 5, 6],
        "value": [0, 10, 20, 0, 0, 50, 60],
    }


@pytest.mark.parametrize("source_kind", ["table", "reader", "dataset"])
def test_merge_insert_source_with_long_dictionary(tmp_path: Path, source_kind: str):
    # An int8 key counts 128 entries, and this dictionary holds two more.
    tag_type = pa.dictionary(pa.int8(), pa.string())
    stored = pa.array(["tag-0"] * 1000).cast(tag_type)
    dataset = lance.write_dataset(
        pa.table({"id": range(1000), "tag": stored}), tmp_path / "dataset"
    )
    # The indexed join copies the source rows of every kind of source.
    dataset.create_scalar_index("id", "BTREE")
    tags = pa.DictionaryArray.from_arrays(
        pa.array(range(20), pa.int8()), pa.array([f"tag-{i}" for i in range(130)])
    )
    table = pa.table({"id": range(990, 1010), "tag": tags})
    source = {
        "table": table,
        "reader": table.to_reader(max_chunksize=10),
        "dataset": pa_ds.dataset(table),
    }[source_kind]

    dataset.merge_insert(
        "id"
    ).when_matched_update_all().when_not_matched_insert_all().execute(source)

    merged = dataset.to_table(filter="id >= 989").sort_by("id")
    assert merged["id"].to_pylist() == list(range(989, 1010))
    assert merged["tag"].to_pylist() == ["tag-0"] + [f"tag-{i}" for i in range(20)]


def test_merge_insert_commit_message(tmp_path: Path):
    base = pa.table(
        {"id": [0, 1, 2, 3], "a": [10, 20, 30, 40], "b": ["x", "y", "z", "w"]}
    )
    dataset = lance.write_dataset(base, tmp_path / "dataset", max_rows_per_file=2)
    assert len(dataset.get_fragments()) == 2

    # 1. Standard multi-fragment upsert
    upsert = pa.table({"id": [1, 4], "a": [200, 400], "b": ["yy", "new"]})
    dataset.merge_insert(
        "id"
    ).when_matched_update_all().when_not_matched_insert_all().commit_message(
        "Upsert rows"
    ).execute(upsert)
    reopened = lance.dataset(tmp_path / "dataset")
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Upsert rows"
    }

    # 2. Partial-column rewrite_columns path
    patch = pa.table({"id": [2], "a": [300]})
    dataset.merge_insert("id").when_matched_update_all().write_mode(
        "rewrite_columns"
    ).commit_message("Patch column").execute(patch)
    reopened = lance.dataset(tmp_path / "dataset")
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Patch column"
    }

    # 3. Matched delete path
    deletes = pa.table({"id": [0], "a": [10], "b": ["x"]})
    dataset.merge_insert("id").when_matched_delete().commit_message(
        "Delete matched"
    ).execute(deletes)
    reopened = lance.dataset(tmp_path / "dataset")
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Delete matched"
    }

    # 4. Scalar-indexed path
    dataset.create_scalar_index("id", "BTREE")
    indexed_upsert = pa.table({"id": [3, 5], "a": [404, 500], "b": ["ww", "five"]})
    dataset.merge_insert(
        "id"
    ).when_matched_update_all().when_not_matched_insert_all().use_index(
        True
    ).commit_message("Indexed upsert").execute(indexed_upsert)
    reopened = lance.dataset(tmp_path / "dataset")
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Indexed upsert"
    }

    # 5. Uncommitted execution + explicit commit
    staged = pa.table({"id": [4], "a": [444], "b": ["staged"]})
    tx, _stats = (
        dataset.merge_insert("id")
        .when_matched_update_all()
        .commit_message("Staged merge")
        .execute_uncommitted(staged)
    )
    assert tx.transaction_properties == {LANCE_COMMIT_MESSAGE_KEY: "Staged merge"}
    committed = lance.LanceDataset.commit(dataset, tx)
    reopened = lance.dataset(tmp_path / "dataset")
    assert committed.version == reopened.version
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Staged merge"
    }


def test_merge_insert_subcols(tmp_path: Path):
    initial_data = pa.table(
        {
            "a": range(10),
            "b": range(10),
            "c": range(10, 20),
        }
    )
    # Split across two fragments
    dataset = lance.write_dataset(
        initial_data, tmp_path / "dataset", max_rows_per_file=5
    )

    new_values = pa.table(
        {
            "a": range(3, 5),
            "b": range(20, 22),
        }
    )
    (dataset.merge_insert("a").when_matched_update_all().execute(new_values))

    # Partial-schema upserts run through the v2 `FullSchemaMergeInsertExec`
    # path (see Rust issue #6442). We only assert the semantic outcome here
    # — the exact fragment / file layout is an implementation detail of the
    # v1 RewriteColumns optimization that no longer applies. Column `c`
    # (not in the source) must retain its original values for the updated
    # rows.
    expected = pa.table(
        {
            "a": range(10),
            "b": [0, 1, 2, 20, 21, 5, 6, 7, 8, 9],
            "c": range(10, 20),
        }
    )
    assert dataset.to_table().sort_by("a") == expected

    new_values = pa.table(
        {
            "a": range(9, 12),
            "b": range(30, 33),
        }
    )
    (
        dataset.merge_insert("a")
        .when_not_matched_insert_all()
        .when_matched_update_all()
        .execute(new_values)
    )

    assert dataset.count_rows() == 12
    # Newly inserted rows (keys 10, 11) get NULL for column `c` because
    # the source did not provide a value for it and `c` is nullable.
    expected = pa.table(
        {
            "a": range(0, 12),
            "b": [0, 1, 2, 20, 21, 5, 6, 7, 8, 30, 31, 32],
            "c": list(range(10, 20)) + [None] * 2,
        }
    )
    assert dataset.to_table().sort_by("a") == expected


@pytest.mark.parametrize("container", ["struct", "list"])
def test_merge_insert_subcols_preserves_nested_blob(tmp_path: Path, container: str):
    blob_field = lance.blob_field("blob")
    blob_values = lance.blob_array([b"one", b"two"])
    if container == "struct":
        nested_values = pa.StructArray.from_arrays(
            [blob_values],
            fields=[blob_field],
        )
        expected_nested = [{"blob": b"one"}, {"blob": b"two"}]
    else:
        nested_values = pa.ListArray.from_arrays(
            pa.array([0, 1, 2], type=pa.int32()),
            blob_values,
            type=pa.list_(blob_field),
        )
        expected_nested = [[b"one"], [b"two"]]

    dataset_uri = tmp_path / f"partial_nested_blob_{container}"
    dataset = lance.write_dataset(
        pa.table(
            {
                "id": pa.array([1, 2]),
                "nested": nested_values,
                "other": pa.array([10, 20]),
            }
        ),
        dataset_uri,
        data_storage_version="2.2",
    )
    source = pa.table({"id": pa.array([2]), "other": pa.array([200])})

    dataset.merge_insert("id").when_matched_update_all().execute(source)

    result = (
        lance.dataset(dataset_uri).to_table(blob_handling="all_binary").sort_by("id")
    )
    assert result["other"].to_pylist() == [10, 200]
    assert result["nested"].to_pylist() == expected_nested


@pytest.mark.parametrize(
    "base_version,patch_version",
    [("2.0", "2.2"), ("2.2", "2.0"), ("2.1", "2.3"), ("2.3", "2.1")],
)
def test_merge_insert_subcols_in_place(tmp_path: Path, base_version, patch_version):
    """`write_mode("rewrite_columns")` patches the source columns into the
    fragments that already hold the matched rows.

    Compare with `test_merge_insert_subcols`, which runs the same merge in the
    default `"auto"` mode and gets whole rows rewritten into a new fragment
    instead.
    """
    initial_data = pa.table(
        {
            "a": range(10),
            "b": range(10),
            "c": range(10, 20),
        }
    )
    # Split across two fragments
    dataset = lance.write_dataset(
        initial_data,
        tmp_path / "dataset",
        max_rows_per_file=5,
        data_storage_version=base_version,
    )
    fragments_before = [f.fragment_id for f in dataset.get_fragments()]

    new_values = pa.table(
        {
            "a": range(3, 5),
            "b": range(20, 22),
        }
    )
    (
        dataset.merge_insert("a")
        .when_matched_update_all()
        .write_mode("rewrite_columns")
        .data_storage_version(patch_version)
        .execute(new_values)
    )

    # No fragment is added, removed, or renumbered, and column `c` (absent from
    # the source) is neither read nor written.
    assert [f.fragment_id for f in dataset.get_fragments()] == fragments_before
    expected = pa.table(
        {
            "a": range(10),
            "b": [0, 1, 2, 20, 21, 5, 6, 7, 8, 9],
            "c": range(10, 20),
        }
    )
    dataset = lance.dataset(dataset.uri)
    assert {
        f"{file.file_major_version}.{file.file_minor_version}"
        for fragment in dataset.get_fragments()
        for file in fragment.metadata.files
    } == {base_version, patch_version}
    assert dataset.to_table().sort_by("a") == expected
    assert dataset.to_table(columns=["c", "b", "a"], filter="b >= 20") == (
        expected.filter(pc.greater_equal(expected["b"], 20)).select(["c", "b", "a"])
    )
    assert dataset.take([9, 3, 0, 4, 3]) == expected.take([9, 3, 0, 4, 3])

    # Patching columns cannot add rows, so asking for it explicitly on a merge
    # that also inserts is rejected rather than quietly rewriting whole rows.
    new_values = pa.table(
        {
            "a": range(9, 12),
            "b": range(30, 33),
        }
    )
    with pytest.raises(OSError, match="adds rows, which patching cannot do"):
        (
            dataset.merge_insert("a")
            .when_not_matched_insert_all()
            .when_matched_update_all()
            .write_mode("rewrite_columns")
            .execute(new_values)
        )

    # The same merge under the default mode picks the row-rewrite sink.
    (
        dataset.merge_insert("a")
        .when_not_matched_insert_all()
        .when_matched_update_all()
        .execute(new_values)
    )

    assert dataset.count_rows() == 12
    expected = pa.table(
        {
            "a": range(0, 12),
            "b": [0, 1, 2, 20, 21, 5, 6, 7, 8, 30, 31, 32],
            "c": list(range(10, 20)) + [None] * 2,
        }
    )
    assert dataset.to_table().sort_by("a") == expected


def _noisy_value(id: int, tag: str) -> str:
    state = (id + 1) * 0x9E3779B97F4A7C15
    chars = []
    for _ in range(96):
        state = (state ^ (state << 13)) & 0xFFFFFFFFFFFFFFFF
        state ^= state >> 7
        state ^= state << 17
        state &= 0xFFFFFFFFFFFFFFFF
        chars.append(chr(97 + state % 26))
    return f"{tag}{id:03}" + "".join(chars)


@pytest.mark.parametrize(
    "updated,expected_mode",
    [([2], "rewrite_rows"), (list(range(10)), "rewrite_columns")],
)
def test_merge_insert_auto_partial(tmp_path: Path, updated, expected_mode):
    """The default `auto` mode prices one strategy for the whole merge."""
    ids = list(range(10))
    initial = pa.table(
        {
            "id": ids,
            "payload": [_noisy_value(i, "old") for i in ids],
            "untouched": [_noisy_value(i + 100, "keep") for i in ids],
        }
    )
    dataset = lance.write_dataset(initial, tmp_path / "dataset", max_rows_per_file=5)
    dataset.create_scalar_index("id", "BTREE", name="id_idx")
    new_values = pa.table(
        {"id": updated, "payload": [_noisy_value(i, "new") for i in updated]}
    )

    transaction, stats = (
        dataset.merge_insert("id")
        .when_matched_update_all()
        .execute_uncommitted(new_values)
    )
    assert stats["num_updated_rows"] == len(updated)
    assert transaction.operation.update_mode == expected_mode

    dataset = lance.LanceDataset.commit(dataset, transaction)
    expected = pa.table(
        {
            "id": ids,
            "payload": [_noisy_value(i, "new" if i in updated else "old") for i in ids],
            "untouched": [_noisy_value(i + 100, "keep") for i in ids],
        }
    )
    assert dataset.to_table().sort_by("id") == expected


def test_merge_insert_full_fragment_rewrite_json_e2e(tmp_path: Path):
    """End-to-end test: merge_insert with JSON columns where ALL rows are updated.

    This exercises the "all rows updated" fast path in handle_fragment which
    bypasses the Updater and writes directly. Without proper JSON conversion,
    Utf8 data (i32 offsets) is written with a LargeBinary schema (i64 offsets),
    causing a decoder panic on subsequent reads:
        "the offset of the new Buffer cannot exceed the existing Length:
         slice offset=0 Length=N selfLen=N/2"

    Conditions to trigger the fast path:
    1. Subschema update (not all columns provided)
    2. ALL rows in a fragment are matched/updated
    3. data_storage_version = 2.2
    """
    import json

    json_type = pa.json_()

    # Create dataset with v2.2 storage format
    initial_data = pa.table(
        {
            "unique_id": pa.array([f"id_{i}" for i in range(5)], type=pa.utf8()),
            "coarse": pa.array(
                [f'{{"original":{i}}}' for i in range(5)],
                type=json_type,
            ),
            "score": pa.array(range(5), type=pa.int64()),
        }
    )
    dataset = lance.write_dataset(
        initial_data,
        tmp_path / "e2e_json_rewrite",
        data_storage_version="2.2",
    )
    assert dataset.count_rows() == 5
    assert len(dataset.get_fragments()) == 1

    # Subschema merge_insert: only provide [unique_id, coarse], update ALL rows
    # This triggers: subschema → v1 path → all rows matched → fast path
    update_data = pa.table(
        {
            "unique_id": pa.array([f"id_{i}" for i in range(5)], type=pa.utf8()),
            "coarse": pa.array(
                [f'{{"updated":true,"id":{i}}}' for i in range(5)],
                type=json_type,
            ),
        }
    )
    dataset.merge_insert("unique_id").when_matched_update_all().execute(update_data)

    # Critical: read back should NOT panic
    result = dataset.to_table().sort_by("unique_id")
    assert result.num_rows == 5

    # Verify score column (not in update) is preserved
    scores = result.column("score").to_pylist()
    assert scores == [0, 1, 2, 3, 4]

    # Verify JSON column was updated correctly
    coarse_values = result.column("coarse").to_pylist()
    for i, val in enumerate(coarse_values):
        parsed = json.loads(val) if isinstance(val, str) else val
        assert parsed.get("updated") is True, (
            f"Row {i} should have updated coarse, got {val}"
        )

    # Verify take also works (different read path)
    take_result = dataset.take([0, 2, 4])
    assert take_result.num_rows == 3
    take_coarse = take_result.column("coarse").to_pylist()
    for val in take_coarse:
        parsed = json.loads(val) if isinstance(val, str) else val
        assert parsed.get("updated") is True

    # Verify sample also works
    sample_result = dataset.sample(3)
    assert sample_result.num_rows == 3


def test_merge_insert_subcols_with_json_column(tmp_path: Path):
    """Test merge_insert with subschema update on a JSON extension type column.

    Previously this would fail with:
    'Incorrect datatype for StructArray field, expected Utf8 got LargeBinary'
    because the update_fragments path didn't handle the Arrow JSON ↔ Lance JSON
    type mismatch during interleave.
    """
    import json

    json_type = pa.json_()
    initial_data = pa.table(
        {
            "id": pa.array([1, 2, 3, 4, 5], type=pa.int64()),
            "name": pa.array(["a", "b", "c", "d", "e"], type=pa.utf8()),
            "score": pa.array([10, 20, 30, 40, 50], type=pa.int64()),
            "meta": pa.array(
                ['{"x":1}', '{"x":2}', '{"x":3}', '{"x":4}', '{"x":5}'],
                type=json_type,
            ),
        }
    )
    dataset = lance.write_dataset(initial_data, tmp_path / "merge_json_subcols")

    # Subschema update: only provide id (key) + meta (JSON column to update)
    new_values = pa.table(
        {
            "id": pa.array([2, 4], type=pa.int64()),
            "meta": pa.array(
                ['{"updated":true,"id":2}', '{"updated":true,"id":4}'],
                type=json_type,
            ),
        }
    )

    # This should NOT raise a type mismatch error
    dataset.merge_insert("id").when_matched_update_all().execute(new_values)

    # Verify results
    result = dataset.to_table().sort_by("id")
    ids = result.column("id").to_pylist()
    scores = result.column("score").to_pylist()
    metas = result.column("meta").to_pylist()

    # Score column (not in update) should be preserved
    assert scores == [10, 20, 30, 40, 50]

    # Meta column should be updated for id=2 and id=4
    for id_val, meta_val in zip(ids, metas):
        parsed = json.loads(meta_val) if isinstance(meta_val, str) else meta_val
        if id_val in (2, 4):
            assert parsed.get("updated") is True, (
                f"id={id_val} should have updated meta, got {meta_val}"
            )
        else:
            assert "x" in str(parsed), (
                f"id={id_val} should have original meta, got {meta_val}"
            )


@pytest.mark.parametrize(
    ("version", "write_version"),
    [("2.1", "2.1"), ("2.2", "2.2"), ("2.1", "2.2")],
)
@pytest.mark.parametrize("indexed", [False, True], ids=["scan", "index"])
def test_merge_insert_rejects_null_partial_struct(
    tmp_path, version, write_version, indexed
):
    full = pa.struct([("x", pa.int64()), ("y", pa.string())])
    partial = pa.struct([("x", pa.int64())])
    initial = pa.table(
        {
            "id": [1, 2, 3],
            "info": pa.array(
                [{"x": 1, "y": "one"}, {"x": 2, "y": "two"}, None], type=full
            ),
        }
    )
    ds = lance.write_dataset(
        initial.slice(0, 1), tmp_path, data_storage_version=version
    )
    if indexed:
        ds.create_scalar_index("id", "BTREE")
    ds.insert(initial.slice(1))
    assert len(ds.get_fragments()) == 2
    before = ds.version

    # The valid update comes first, in a different fragment from the ambiguous
    # update. Failure must leave both fragments and the version unchanged.
    updates = pa.table(
        {"id": [1, 2], "info": pa.array([{"x": 10}, None], type=partial)}
    )
    source = updates.to_reader(max_chunksize=1)
    with pytest.raises(OSError, match=r"null partial struct 'info'.*complete struct"):
        (
            ds.merge_insert("id")
            .use_index(indexed)
            .data_storage_version(write_version)
            .when_matched_update_all()
            .execute(source)
        )
    reopened = lance.dataset(tmp_path)
    assert reopened.version == before
    assert reopened.to_table().sort_by("id") == initial


@pytest.mark.parametrize("null_parent", ["outer", "outer.info"])
def test_merge_insert_rejects_null_partial_struct_ancestor(tmp_path, null_parent):
    full = pa.struct([("x", pa.int64()), ("y", pa.string())])
    partial = pa.struct([("x", pa.int64())])
    initial = pa.table(
        {
            "id": [1],
            "outer": pa.array(
                [{"info": {"x": 1, "y": "one"}}], type=pa.struct([("info", full)])
            ),
        }
    )
    ds = lance.write_dataset(initial, tmp_path)
    # The physical Arrow child of a null outer struct is masked. Diagnose the
    # outer assignment itself, not a child that is invisible under it.
    value = None if null_parent == "outer" else {"info": None}
    updates = pa.table(
        {
            "id": [1],
            "outer": pa.array([value], type=pa.struct([("info", partial)])),
        }
    )
    before = ds.version
    with pytest.raises(
        OSError, match=rf"null partial struct '{re.escape(null_parent)}'"
    ):
        ds.merge_insert("id").when_matched_update_all().execute(updates)
    reopened = lance.dataset(tmp_path)
    assert reopened.version == before
    assert reopened.to_table() == initial


@pytest.mark.parametrize("indexed", [False, True], ids=["scan", "index"])
def test_merge_insert_partial_struct_null_controls(tmp_path, indexed):
    full = pa.struct([("x", pa.int64()), ("y", pa.string())])
    partial = pa.struct([("x", pa.int64())])
    initial = pa.table(
        {
            "id": [1, 2, 3],
            "info": pa.array(
                [{"x": 1, "y": "one"}, {"x": 2, "y": "two"}, None], type=full
            ),
        }
    )
    ds = lance.write_dataset(initial, tmp_path)
    if indexed:
        ds.create_scalar_index("id", "BTREE")
    updates = pa.table(
        {
            "id": [1, 2, 3, 99],
            "info": pa.array([{"x": None}, None, {"x": 30}, None], type=partial),
        }
    )
    # id 2 is matched but excluded by the condition; id 99 is unmatched.
    stats = (
        ds.merge_insert("id")
        .use_index(indexed)
        .when_matched_update_all("target.id <> 2")
        .execute(updates)
    )
    assert stats["num_updated_rows"] == 2
    assert ds.to_table().sort_by("id").column("info").to_pylist() == [
        {"x": None, "y": "one"},
        {"x": 2, "y": "two"},
        {"x": 30, "y": None},
    ]

    clear = pa.table({"id": [2], "info": pa.array([None], type=full)})
    ds.merge_insert("id").when_matched_update_all().execute(clear)
    assert ds.to_table(columns=["id"], filter="info IS NULL")["id"].to_pylist() == [2]


def test_merge_insert_partial_struct_allows_unmatched_null(tmp_path):
    full = pa.struct([("x", pa.int64()), ("y", pa.string())])
    partial = pa.struct([("x", pa.int64())])
    initial = pa.table({"id": [1], "info": pa.array([{"x": 1, "y": "one"}], type=full)})
    ds = lance.write_dataset(initial, tmp_path)
    updates = pa.table(
        {"id": [1, 2], "info": pa.array([{"x": 10}, None], type=partial)}
    )
    stats = (
        ds.merge_insert("id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute(updates)
    )
    assert stats["num_updated_rows"] == stats["num_inserted_rows"] == 1
    assert ds.to_table().sort_by("id").column("info").to_pylist() == [
        {"x": 10, "y": "one"},
        None,
    ]


@pytest.mark.parametrize("write", ["append", "insert", "merge_update", "merge_upsert"])
@pytest.mark.parametrize("stored", ["packed_struct", "map_value"])
def test_write_rejects_partial_packed_struct_or_map(tmp_path, stored, write):
    """A packed struct and a map are each stored whole, so no write can leave
    out one of their fields."""
    full = pa.struct([("x", pa.int64()), ("y", pa.int64())])
    partial = pa.struct([("x", pa.int64())])
    if stored == "packed_struct":
        field = pa.field("w", full, metadata={"lance-encoding:packed": "true"})
        value, patch, patch_type = {"x": 1, "y": 10}, {"x": 100}, partial
        missing = "w.y"
    else:
        field = pa.field("w", pa.map_(pa.string(), full))
        value, patch = [("k", {"x": 1, "y": 10})], [("k", {"x": 100})]
        patch_type = pa.map_(pa.string(), partial)
        missing = "w.entries.value.y"
    schema = pa.schema([pa.field("id", pa.int64()), field])
    initial = pa.table({"id": [1], "w": pa.array([value], field.type)}, schema=schema)
    ds = lance.write_dataset(initial, tmp_path, data_storage_version="2.2")
    # Only the merge update matches the stored row. Every other write adds a row.
    source_id = 1 if write == "merge_update" else 2
    source = pa.table(
        {
            "id": pa.array([source_id], pa.int64()),
            "w": pa.array([patch], patch_type),
        }
    )

    with pytest.raises(OSError, match=rf"missing=\[{re.escape(missing)}\]"):
        if write == "append":
            lance.write_dataset(source, tmp_path, mode="append")
        elif write == "insert":
            ds.insert(source)
        else:
            builder = ds.merge_insert("id").when_matched_update_all()
            if write == "merge_upsert":
                builder = builder.when_not_matched_insert_all()
            builder.execute(source)

    reopened = lance.dataset(tmp_path)
    assert reopened.version == 1
    assert reopened.to_table() == initial


def test_merge_insert_partial_packed_struct_on_legacy_file(tmp_path):
    """Legacy files store each field of a packed struct in its own column, so
    a merge can still update some of them."""
    full = pa.struct([("x", pa.int64()), ("y", pa.int64())])
    field = pa.field("w", full, metadata={"lance-encoding:packed": "true"})
    schema = pa.schema([pa.field("id", pa.int64()), field])
    initial = pa.table(
        {"id": [1, 2], "w": pa.array([{"x": 1, "y": 10}, {"x": 2, "y": 20}], full)},
        schema=schema,
    )
    ds = lance.write_dataset(initial, tmp_path, data_storage_version="legacy")
    source = pa.table(
        {
            "id": pa.array([1], pa.int64()),
            "w": pa.array([{"x": 100}], pa.struct([("x", pa.int64())])),
        }
    )

    ds.merge_insert("id").when_matched_update_all().execute(source)

    assert lance.dataset(tmp_path).to_table().sort_by("id").to_pylist() == [
        {"id": 1, "w": {"x": 100, "y": 10}},
        {"id": 2, "w": {"x": 2, "y": 20}},
    ]


@pytest.mark.parametrize("indexed", [False, True], ids=["scan", "index"])
def test_merge_insert_rewrite_columns_partial_struct(tmp_path, indexed):
    """`write_mode("rewrite_columns")` accepts a source that names every column
    but only some fields of a struct, and leaves the other fields in place."""
    full = pa.struct([pa.field("x", pa.int64()), pa.field("y", pa.string(), False)])
    partial = pa.struct([("x", pa.int64())])
    stored = [{"x": 1, "y": "one"}, {"x": 2, "y": "two"}, None, {"x": 4, "y": "four"}]
    initial = pa.table({"id": [1, 2, 3, 4], "info": pa.array(stored, type=full)})
    # Two fragments. The patch covers every row of the first and one of the second.
    ds = lance.write_dataset(initial, tmp_path, max_rows_per_file=2)
    if indexed:
        ds.create_scalar_index("id", "BTREE")
    fragments_before = [f.fragment_id for f in ds.get_fragments()]
    assert len(fragments_before) == 2

    def patch(source):
        return (
            ds.merge_insert("id")
            .when_matched_update_all()
            .write_mode("rewrite_columns")
            .execute(source)
        )

    updates = pa.table(
        {
            "id": [1, 2, 4],
            "info": pa.array([{"x": 10}, {"x": 20}, {"x": 40}], type=partial),
        }
    )
    assert patch(updates)["num_updated_rows"] == 3
    assert [f.fragment_id for f in ds.get_fragments()] == fragments_before
    patched = [
        {"x": 10, "y": "one"},
        {"x": 20, "y": "two"},
        None,
        {"x": 40, "y": "four"},
    ]
    assert ds.to_table().sort_by("id").column("info").to_pylist() == patched
    seen = ds.to_table(filter="info.x >= 20", columns=["id"]).column("id")
    assert sorted(seen.to_pylist()) == [2, 4]

    # A source that supplies the whole struct has nothing to skip.
    whole = pa.table({"id": [1], "info": pa.array([{"x": 1, "y": "a"}], type=full)})
    with pytest.raises(OSError, match="covers every dataset column"):
        patch(whole)

    # A matched row whose struct is null cannot take a patch that leaves out
    # a field that must not be null.
    null_row = pa.table({"id": [3], "info": pa.array([{"x": 30}], type=partial)})
    version = ds.version
    with pytest.raises(OSError, match="'info' is null with a partial struct"):
        patch(null_row)
    assert ds.latest_version == version

    # The patched files read back the same after a compaction into one fragment.
    ds.optimize.compact_files()
    assert len(ds.get_fragments()) == 1
    assert ds.to_table().sort_by("id").column("info").to_pylist() == patched


@pytest.mark.parametrize("whole", ["packed_struct", "map", "packed_struct_order"])
def test_merge_insert_rewrite_columns_partial_whole_field(tmp_path, whole):
    """`write_mode("rewrite_columns")` still refuses a source that leaves out
    part of a packed struct or of a map value, or that gives the fields of a
    packed struct in another order, even beside a partial struct. Those are
    stored whole."""
    pair = pa.struct([("x", pa.int64()), ("y", pa.int64())])
    half = pa.struct([("x", pa.int64())])
    if whole == "map":
        stored = pa.field("w", pa.map_(pa.string(), pair))
        value = [("k", {"x": 1, "y": 10})]
        patch = pa.array([[("k", {"x": 100})]], type=pa.map_(pa.string(), half))
        error = r"missing=\[w\.entries\.value\.y\]"
    else:
        stored = pa.field("w", pair, metadata={"lance-encoding:packed": "true"})
        value = {"x": 1, "y": 10}
        if whole == "packed_struct":
            patch = pa.array([{"x": 100}], type=half)
            error = r"missing=\[w\.y\]"
        else:
            swapped = pa.struct([("y", pa.int64()), ("x", pa.int64())])
            patch = pa.array([{"y": 200, "x": 100}], type=swapped)
            error = "covers every dataset column"
    initial = pa.table(
        {
            "id": [1],
            "w": pa.array([value], type=stored.type),
            "info": pa.array([{"x": 1, "y": 10}], type=pair),
        },
        schema=pa.schema([pa.field("id", pa.int64()), stored, pa.field("info", pair)]),
    )
    ds = lance.write_dataset(initial, tmp_path, data_storage_version="2.2")
    source = pa.table(
        {"id": [1], "w": patch, "info": pa.array([{"x": 100}], type=half)}
    )
    with pytest.raises(OSError, match=error):
        (
            ds.merge_insert("id")
            .when_matched_update_all()
            .write_mode("rewrite_columns")
            .execute(source)
        )
    assert ds.latest_version == ds.version
    assert ds.to_table().to_pylist() == initial.to_pylist()


def test_merge_insert_rewrite_columns_partial_struct_key(tmp_path):
    """A join key is matched, not written, so a source that names only part of
    a struct key still has nothing to skip."""
    pair = pa.struct([("x", pa.int64()), ("y", pa.int64())])
    half = pa.struct([("x", pa.int64())])
    initial = pa.table({"k": pa.array([{"x": 1, "y": 10}], type=pair), "v": [1]})
    ds = lance.write_dataset(initial, tmp_path)
    source = pa.table({"k": pa.array([{"x": 1}], type=half), "v": [2]})
    with pytest.raises(OSError, match="covers every dataset column"):
        (
            ds.merge_insert("k")
            .when_matched_update_all()
            .write_mode("rewrite_columns")
            .execute(source)
        )
    assert ds.latest_version == ds.version


def test_merge_insert_defaults_to_pk_when_on_omitted(tmp_path):
    base_dir = tmp_path / "merge_insert_pk_default"

    schema = pa.schema(
        [
            pa.field(
                "id",
                pa.int32(),
                nullable=False,
                metadata={b"lance-schema:unenforced-primary-key": b"true"},
            ),
            pa.field("value", pa.int32(), nullable=False),
        ]
    )

    base_table = pa.table({"id": [1, 2, 3], "value": [10, 20, 30]}, schema=schema)
    dataset = lance.write_dataset(base_table, base_dir)

    new_table = pa.table({"id": [2, 3, 4], "value": [200, 300, 400]}, schema=schema)

    builder = dataset.merge_insert()
    builder = builder.when_matched_update_all().when_not_matched_insert_all()
    stats = builder.execute(new_table)

    assert stats["num_inserted_rows"] == 1
    assert stats["num_updated_rows"] == 2
    assert stats["num_deleted_rows"] == 0

    result = dataset.to_table().sort_by("id")
    assert result.to_pydict() == {"id": [1, 2, 3, 4], "value": [10, 200, 300, 400]}


def test_merge_insert_inserted_rows_filter(tmp_path):
    base_dir = tmp_path / "merge_insert_inserted_rows_filter"
    schema = pa.schema(
        [
            pa.field(
                "id",
                pa.int32(),
                nullable=False,
                metadata={b"lance-schema:unenforced-primary-key": b"true"},
            ),
            pa.field("value", pa.int32(), nullable=False),
        ]
    )
    dataset = lance.write_dataset(
        pa.table({"id": [1, 2], "value": [10, 20]}, schema=schema), base_dir
    )
    dataset.merge_insert("id").when_not_matched_insert_all().execute(
        pa.table({"id": [2, 4], "value": [21, 40]}, schema=schema)
    )

    txn = dataset.read_transaction(dataset.version)
    inserted = txn.operation.inserted_rows_filter
    assert inserted is not None
    assert inserted.kind == "bloom"
    assert len(inserted.field_ids) == 1
    assert len(inserted.payload) % 32 == 0
    assert inserted.number_of_items is not None
    assert inserted.probability is not None
    assert inserted.might_contain(pa.array([4, None], type=pa.int32())) == [
        True,
        False,
    ]
    assert inserted.might_contain(pa.record_batch({"id": [4, None]})) == [True, False]
    assert inserted.might_contain(pa.table({"id": [4, None]})) == [True, False]

    recommitted = lance.LanceDataset.commit(
        dataset,
        lance.LanceOperation.Update(inserted_rows_filter=inserted),
        read_version=dataset.version,
    )
    round_trip = recommitted.read_transaction(recommitted.version)
    restored = round_trip.operation.inserted_rows_filter
    assert restored is not None
    assert restored.kind == "bloom"
    assert restored.field_ids == inserted.field_ids
    assert restored.payload == inserted.payload
    assert restored.number_of_items == inserted.number_of_items
    assert restored.probability == inserted.probability
    assert restored.might_contain(pa.array([4, None], type=pa.int32())) == [
        True,
        False,
    ]


@pytest.mark.parametrize("transport", ["pickle", "deepcopy"])
def test_inserted_rows_filter_transport(tmp_path, transport):
    base_dir = tmp_path / f"inserted_rows_filter_{transport}"
    schema = pa.schema(
        [
            pa.field(
                "id",
                pa.int32(),
                nullable=False,
                metadata={b"lance-schema:unenforced-primary-key": b"true"},
            ),
            pa.field("value", pa.int32(), nullable=False),
        ]
    )
    dataset = lance.write_dataset(
        pa.table({"id": [1, 2], "value": [10, 20]}, schema=schema), base_dir
    )
    txn, _ = (
        dataset.merge_insert("id")
        .when_not_matched_insert_all()
        .execute_uncommitted(pa.table({"id": [4], "value": [40]}, schema=schema))
    )

    if transport == "pickle":
        restored_txn = pickle.loads(pickle.dumps(txn))
    else:
        restored_txn = copy.deepcopy(txn)

    original = txn.operation.inserted_rows_filter
    restored = restored_txn.operation.inserted_rows_filter
    assert original is not None
    assert restored is not None
    assert restored is not original
    assert restored.field_ids == original.field_ids
    assert restored.kind == original.kind
    assert restored.payload == original.payload
    assert restored.number_of_items == original.number_of_items
    assert restored.probability == original.probability
    assert restored.might_contain(pa.table({"id": [4, None]})) == [True, False]


def test_inserted_rows_filter_preserves_bloom_config(tmp_path):
    base_dir = tmp_path / "inserted_rows_filter_bloom_config"
    dataset = lance.write_dataset(pa.table({"value": [1, 2]}), base_dir)
    payload = b"\x00" * 32
    state = SimpleNamespace(
        field_ids=[0],
        kind="bloom",
        payload=payload,
        num_bits=len(payload) * 8,
        number_of_items=123,
        probability=0.01,
    )

    committed = lance.LanceDataset.commit(
        dataset,
        lance.LanceOperation.Update(inserted_rows_filter=state),
        read_version=dataset.version,
    )
    restored = committed.read_transaction(
        committed.version
    ).operation.inserted_rows_filter
    assert restored is not None
    assert restored.payload == payload

    transported = pickle.loads(pickle.dumps(restored))
    assert transported.payload == payload
    assert transported.number_of_items == 123
    assert transported.probability == 0.01


@pytest.mark.parametrize(
    ("kind", "payload", "error"),
    [
        ("bloom", b"", "must not be empty"),
        ("bloom", b"\x00" * 31, "multiple of 32"),
        ("exact", b"\x00" * 9, "multiple of 8"),
    ],
)
def test_inserted_rows_filter_rejects_invalid_payload(tmp_path, kind, payload, error):
    dataset = lance.write_dataset(
        pa.table({"value": [1]}), tmp_path / f"invalid_{kind}_{len(payload)}"
    )
    state = SimpleNamespace(field_ids=[0], kind=kind, payload=payload)

    with pytest.raises(ValueError, match=error):
        lance.LanceDataset.commit(
            dataset,
            lance.LanceOperation.Update(inserted_rows_filter=state),
            read_version=dataset.version,
            max_retries=0,
        )


def test_inserted_rows_filter_rejects_reconstructed_conflict(
    tmp_path, keyed_merge_schema
):
    from lance.commit import CommitConflictError

    base_dir = tmp_path / "inserted_rows_filter_conflict"
    schema = keyed_merge_schema
    dataset = lance.write_dataset(
        pa.table({"id": [1, 2], "value": [10, 20]}, schema=schema), base_dir
    )
    dataset.merge_insert("id").when_not_matched_insert_all().execute(
        pa.table({"id": [100], "value": [1]}, schema=schema)
    )
    assert dataset.version == 2

    txn = dataset.read_transaction(dataset.version)
    filter_state = pickle.loads(pickle.dumps(txn.operation.inserted_rows_filter))
    fragment = lance.fragment.LanceFragment.create(
        dataset.uri, pa.table({"id": [100], "value": [2]}, schema=schema)
    )
    operation = lance.LanceOperation.Update(
        new_fragments=[fragment], inserted_rows_filter=filter_state
    )

    with pytest.raises(CommitConflictError) as exc_info:
        lance.LanceDataset.commit(dataset.uri, operation, read_version=1, max_retries=0)
    assert exc_info.value.retryable is True

    # The same stale update succeeds without the filter, proving the failure
    # above came from the reconstructed inserted-key conflict check.
    committed = lance.LanceDataset.commit(
        dataset.uri,
        lance.LanceOperation.Update(new_fragments=[fragment]),
        read_version=1,
        max_retries=0,
    )
    assert committed.version == 3
    assert sorted(committed.to_table(filter="id = 100")["value"].to_pylist()) == [1, 2]


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"update_mode": "rewrite_row"}, ValueError),
        ({"update_mode": None}, TypeError),
        ({"fields_for_preserving_frag_bitmap": ["wrong"]}, TypeError),
        ({"fields_for_preserving_frag_bitmap": [-1]}, OverflowError),
    ],
)
def test_raw_update_rejects_invalid_options(
    tmp_path, keyed_merge_schema, options, error
):
    def table(key):
        return pa.table({"id": [key], "value": [0]}, schema=keyed_merge_schema)

    ds = lance.write_dataset(table(1), tmp_path)
    ds.merge_insert("id").when_not_matched_insert_all().execute(table(100))
    fragment = lance.fragment.LanceFragment.create(ds.uri, table(100))
    update = lance.LanceOperation.Update(new_fragments=[fragment], **options)
    with pytest.raises(error):
        lance.LanceDataset.commit(tmp_path, update, read_version=1, max_retries=0)
    reopened = lance.dataset(tmp_path)
    assert reopened.version == 2
    assert sorted(reopened.to_table()["id"].to_pylist()) == [1, 100]


@pytest.mark.parametrize("keyed_first", [True, False])
@pytest.mark.parametrize(
    "other_kind", ["blind_append", "staged_merge", "disjoint_keyed"]
)
def test_inserted_rows_filter_commit_orders(
    tmp_path, keyed_merge_schema, keyed_first, other_kind
):
    from lance.commit import CommitConflictError

    def table(key, value):
        return pa.table({"id": [key], "value": [value]}, schema=keyed_merge_schema)

    ds = lance.write_dataset(table(1, 0), tmp_path)

    def stage(on, key, value):
        txn, _ = (
            ds.merge_insert(on)
            .when_not_matched_insert_all()
            .execute_uncommitted(table(key, value))
        )
        return txn

    def reconstruct(txn):
        return lance.Transaction(
            txn.read_version,
            lance.LanceOperation.Update(
                new_fragments=txn.operation.new_fragments,
                inserted_rows_filter=pickle.loads(
                    pickle.dumps(txn.operation.inserted_rows_filter)
                ),
            ),
        )

    keyed = reconstruct(stage("id", 100, 1))
    if other_kind == "disjoint_keyed":
        other_key = 101
        other = reconstruct(stage("id", other_key, 2))
        assert other.operation.inserted_rows_filter is not None
    else:
        other_key = 100
        other = stage("value", other_key, 2)
        assert other.operation.inserted_rows_filter is None
        if other_kind == "blind_append":
            other = reconstruct(other)
    first, second = (keyed, other) if keyed_first else (other, keyed)
    lance.LanceDataset.commit(tmp_path, first)
    if other_kind == "disjoint_keyed" or (other_kind == "blind_append" and keyed_first):
        lance.LanceDataset.commit(tmp_path, second, max_retries=0)
        expected = [(1, 0), (100, 1), (other_key, 2)]
    else:
        with pytest.raises(CommitConflictError) as exc_info:
            lance.LanceDataset.commit(tmp_path, second, max_retries=0)
        assert exc_info.value.retryable
        expected = [(1, 0), (100, 1 if keyed_first else 2)]
    rows = lance.dataset(tmp_path).to_table().to_pylist()
    assert sorted((row["id"], row["value"]) for row in rows) == expected


def test_merge_insert_raises_without_pk_and_on_omitted(tmp_path):
    base_dir = tmp_path / "merge_insert_no_pk"

    table = pa.table({"id": [1, 2, 3], "value": [10, 20, 30]})
    dataset = lance.write_dataset(table, base_dir)

    with pytest.raises(ValueError) as excinfo:
        dataset.merge_insert()

    msg = str(excinfo.value)
    assert "join keys" in msg or "primary key" in msg


def test_flat_vector_search_with_delete(tmp_path: Path):
    table = pa.Table.from_pydict(
        {
            "id": [i for i in range(10)],
            "vector": pa.array(
                [[1.0, 1.0] for _ in range(10)], pa.list_(pa.float32(), 2)
            ),
        }
    )
    dataset = lance.write_dataset(table, tmp_path / "dataset", mode="create")
    dataset.delete("id = 0")
    assert (
        dataset.scanner(nearest={"column": "vector", "k": 10, "q": [1.0, 1.0]})
        .to_table()
        .num_rows
        == 9
    )


def test_null_reader_with_deletes(tmp_path: Path):
    full_schema = pa.schema(
        [
            pa.field("id", pa.int64()),
            pa.field("other", pa.int64()),
        ]
    )
    ds = lance.write_dataset([], tmp_path, schema=full_schema, mode="create")
    ds.insert(pa.table({"id": [1, 2, 3, 4, 5]}))
    ds.delete("id in (1, 2)")
    ds.to_table()


@pytest.mark.parametrize("indexed", [False, True], ids=["scan", "btree"])
def test_conditional_upsert_retry_preserves_newer_events(tmp_path, indexed):
    def events(ids, revisions, payloads):
        return pa.table({"id": ids, "revision": revisions, "payload": payloads})

    initial = events([0, 1, 2, 4], [1, 1, 1, 1], ["a", "b", "c", "d"])
    writer = lance.write_dataset(initial, tmp_path, max_rows_per_file=2)
    if indexed:
        writer.create_scalar_index("id", "BTREE")
    stale = lance.dataset(tmp_path)
    winner = events([0, 1, 3], [5, 4, 6], ["first", "tie-winner", "inserted"])
    (
        writer.merge_insert("id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute(winner)
    )
    incoming = events(
        [0, 1, 2, 3, 5], [4, 4, 7, 5, 1], ["older", "tie-loser", "newer", "late", "new"]
    )

    # Row 3 moved from missing to matched. Rows 0 and 1 now fail the guard.
    def upsert(retries):
        return (
            stale.merge_insert("id")
            .when_matched_update_all("source.revision > target.revision")
            .when_not_matched_insert_all()
            .conflict_retries(retries)
            .execute(incoming)
        )

    with pytest.raises(OSError, match="Too many concurrent writers"):
        upsert(0)
    current = lance.dataset(tmp_path)
    winning_rows = events(
        [0, 1, 2, 3, 4], [5, 4, 1, 6, 1], ["first", "tie-winner", "c", "inserted", "d"]
    )
    assert current.version == writer.version
    assert current.to_table().sort_by("id") == winning_rows
    stats = upsert(1)
    latest = lance.dataset(tmp_path)
    assert latest.version == current.version + 1
    assert latest.to_table().sort_by("id") == events(
        range(6),
        [5, 4, 7, 6, 1, 1],
        ["first", "tie-winner", "newer", "inserted", "d", "new"],
    )
    check_merge_stats(stats, (1, 1, 0))
    assert current.to_table().sort_by("id") == winning_rows


def test_merge_insert_conditional_upsert_example(tmp_path: Path):
    table = pa.Table.from_pydict(
        {
            "id": [1, 2, 3, 4, 5],
            "txNumber": [1, 1, 2, 2, 3],
            "vector": pa.array([[1.0, 1.0] for _ in range(5)], pa.list_(pa.float32())),
        }
    )
    dataset = lance.write_dataset(table, tmp_path / "dataset", mode="create")

    new_table = pa.Table.from_pydict(
        {
            "id": [1, 2, 3, 4, 5],
            "txNumber": [1, 2, 1, 2, 5],
            "vector": pa.array([[2.0, 2.0] for _ in range(5)], pa.list_(pa.float32())),
        }
    )

    merge_dict = (
        dataset.merge_insert("id")
        .when_matched_update_all("target.txNumber < source.txNumber")
        .execute(new_table)
    )

    table = dataset.to_table()

    expected = pa.Table.from_pydict(
        {
            "id": [1, 2, 3, 4, 5],
            "txNumber": [1, 2, 2, 2, 5],
            "vector": pa.array(
                [[1.0, 1.0], [2.0, 2.0], [1.0, 1.0], [1.0, 1.0], [2.0, 2.0]],
                pa.list_(pa.float32()),
            ),
        }
    )

    assert table.sort_by("id") == expected
    check_merge_stats(merge_dict, (0, 2, 0))

    # No matches

    new_table = pa.Table.from_pydict(
        {
            "id": [1, 2, 3, 4, 5],
            "txNumber": [0, 0, 0, 0, 0],
            "vector": pa.array([[2.0, 2.0] for _ in range(5)], pa.list_(pa.float32())),
        }
    )

    merge_dict = (
        dataset.merge_insert("id")
        .when_matched_update_all("target.txNumber < source.txNumber")
        .execute(new_table)
    )

    check_merge_stats(merge_dict, (0, 0, 0))


def test_merge_insert_source_is_dataset(tmp_path: Path):
    nrows = 1000
    table = pa.Table.from_pydict({"a": range(nrows), "b": [1 for _ in range(nrows)]})
    dataset = lance.write_dataset(
        table, tmp_path / "dataset", mode="create", max_rows_per_file=100
    )
    version = dataset.version

    new_table = pa.Table.from_pydict(
        {
            "a": range(300, 300 + nrows),
            "b": [2 for _ in range(nrows)],
        }
    )
    new_dataset = lance.write_dataset(
        new_table, tmp_path / "dataset2", mode="create", max_rows_per_file=80
    )

    is_new = pc.field("b") == 2

    merge_dict = (
        dataset.merge_insert("a").when_not_matched_insert_all().execute(new_dataset)
    )
    table = dataset.to_table()
    assert table.num_rows == 1300
    assert table.filter(is_new).num_rows == 300
    check_merge_stats(merge_dict, (300, 0, 0))

    dataset = lance.dataset(tmp_path / "dataset", version=version)
    dataset.restore()

    reader = new_dataset.to_batches()

    merge_dict = (
        dataset.merge_insert("a")
        .when_not_matched_insert_all()
        .execute(reader, schema=new_dataset.schema)
    )
    table = dataset.to_table()
    assert table.num_rows == 1300
    assert table.filter(is_new).num_rows == 300
    check_merge_stats(merge_dict, (300, 0, 0))


def test_merge_insert_multiple_keys(tmp_path: Path):
    nrows = 1000
    # a - [0, 1, 2, ..., 999]
    # b - [1, 1, 1, ..., 1]
    # c - [0, 1, 0, ..., 1]
    table = pa.Table.from_pydict(
        {
            "a": range(nrows),
            "b": [1 for _ in range(nrows)],
            "c": [i % 2 for i in range(nrows)],
        }
    )
    dataset = lance.write_dataset(
        table, tmp_path / "dataset", mode="create", max_rows_per_file=100
    )

    # a - [300, 301, 302, ..., 1299]
    # b - [2, 2, 2, ..., 2]
    # c - [0, 0, 0, ..., 0]
    new_table = pa.Table.from_pydict(
        {
            "a": range(300, 300 + nrows),
            "b": [2 for _ in range(nrows)],
            "c": [0 for _ in range(nrows)],
        }
    )

    is_new = pc.field("b") == 2

    merge_dict = (
        dataset.merge_insert(["a", "c"]).when_matched_update_all().execute(new_table)
    )
    table = dataset.to_table()
    assert table.num_rows == 1000
    assert table.filter(is_new).num_rows == 350
    check_merge_stats(merge_dict, (0, 350, 0))


def test_indexed_merge_insert_deduplicates_cross_batch_candidates(tmp_path: Path):
    target = pa.table(
        {
            "a": [1, 1, 2, 2],
            "b": [10, 20, 10, 20],
            "value": [110, 120, 210, 220],
        }
    )
    dataset = lance.write_dataset(target, tmp_path / "dataset")
    dataset.create_scalar_index("a", "BTREE")
    dataset.create_scalar_index("b", "BTREE")

    first = pa.RecordBatch.from_pydict(
        {"a": [1], "b": [10], "value": [901]}, schema=target.schema
    )
    # The per-column index probe for this batch also reaches (1, 10), which
    # was already emitted for the first batch. The exact join filters that
    # over-match, but the indexed scan must not read the target row twice.
    second = pa.RecordBatch.from_pydict(
        {"a": [1, 2], "b": [20, 10], "value": [902, 903]},
        schema=target.schema,
    )
    source = pa.RecordBatchReader.from_batches(target.schema, [first, second])

    stats = dataset.merge_insert(["a", "b"]).when_matched_update_all().execute(source)

    check_merge_stats(stats, (0, 3, 0))
    assert (
        dataset.to_table().sort_by([("a", "ascending"), ("b", "ascending")]).to_pydict()
    ) == {
        "a": [1, 1, 2, 2],
        "b": [10, 20, 10, 20],
        "value": [901, 902, 903, 220],
    }


def test_merge_insert_vector_column(tmp_path: Path):
    table = pa.Table.from_pydict(
        {
            "vec": pa.array([[1, 2, 3], [4, 5, 6]], pa.list_(pa.float32(), 3)),
            "key": [1, 2],
        }
    )

    new_table = pa.Table.from_pydict(
        {
            "vec": pa.array([[7, 8, 9], [10, 11, 12]], pa.list_(pa.float32(), 3)),
            "key": [2, 3],
        }
    )

    dataset = lance.write_dataset(
        table, tmp_path / "dataset", mode="create", max_rows_per_file=100
    )

    merge_dict = (
        dataset.merge_insert(["key"])
        .when_not_matched_insert_all()
        .when_matched_update_all()
        .execute(new_table)
    )
    expected = pa.Table.from_pydict(
        {
            "vec": pa.array(
                [[1, 2, 3], [7, 8, 9], [10, 11, 12]], pa.list_(pa.float32(), 3)
            ),
            "key": [1, 2, 3],
        }
    )

    assert dataset.to_table().sort_by("key") == expected
    check_merge_stats(merge_dict, (1, 1, 0))


def test_merge_insert_when_matched_fail(tmp_path: Path):
    data = pa.table({"id": [1, 2, 3, 4, 5], "val": [10, 20, 30, 40, 50]})
    ds = lance.write_dataset(data, tmp_path / "dataset")
    version = ds.version

    # No matching rows should succeed
    new_data = pa.table({"id": [6, 7, 8], "val": [60, 70, 80]})
    result = (
        ds.merge_insert("id")
        .when_matched_fail()
        .when_not_matched_insert_all()
        .execute(new_data)
    )
    assert result["num_inserted_rows"] == 3
    assert result["num_updated_rows"] == 0
    assert result["num_deleted_rows"] == 0

    # Matching rows should fail
    ds = lance.dataset(tmp_path / "dataset", version=version)
    ds.restore()
    new_data = pa.table({"id": [1, 2, 9], "val": [100, 200, 900]})
    with pytest.raises(Exception):
        ds.merge_insert("id").when_matched_fail().when_not_matched_insert_all().execute(
            new_data
        )

    # Test with execute_uncommitted
    # This should raise an exception because there are matching rows
    ds = lance.dataset(tmp_path / "dataset", version=version)
    ds.restore()
    with pytest.raises(Exception):
        transaction, _ = (
            ds.merge_insert("id")
            .when_matched_fail()
            .when_not_matched_insert_all()
            .execute_uncommitted(new_data)
        )

    # Verify that the data remains unchanged after failed operation
    ds = lance.dataset(tmp_path / "dataset", version=version)
    ds.restore()
    unchanged_ds = lance.dataset(tmp_path / "dataset")
    unchanged_data = unchanged_ds.to_table().sort_by("id")
    expected = pa.table({"id": [1, 2, 3, 4, 5], "val": [10, 20, 30, 40, 50]})
    assert unchanged_data == expected


def test_merge_insert_when_matched_delete(tmp_path: Path):
    """Test when_matched_delete functionality for merge insert."""
    # Create initial dataset with ids 1-6
    data = pa.table({"id": [1, 2, 3, 4, 5, 6], "val": [10, 20, 30, 40, 50, 60]})
    ds = lance.write_dataset(data, tmp_path / "dataset")
    version = ds.version

    # Test 1: Basic when_matched_delete - delete matched rows only
    # Source has ids 4, 5, 6 (match) and 7, 8, 9 (no match)
    # Only matched rows should be deleted, unmatched rows are ignored
    delete_keys = pa.table({"id": [4, 5, 6, 7, 8, 9], "val": [0, 0, 0, 0, 0, 0]})
    result = ds.merge_insert("id").when_matched_delete().execute(delete_keys)

    assert result["num_deleted_rows"] == 3
    assert result["num_inserted_rows"] == 0
    assert result["num_updated_rows"] == 0

    # Verify only ids 1, 2, 3 remain
    remaining = ds.to_table().sort_by("id")
    expected = pa.table({"id": [1, 2, 3], "val": [10, 20, 30]})
    assert remaining == expected

    # Test 2: when_matched_delete with ID-only source
    # Source contains only the key column
    ds = lance.dataset(tmp_path / "dataset", version=version)
    ds.restore()

    id_only_source = pa.table({"id": [2, 4, 6]})  # Delete even ids
    result = ds.merge_insert("id").when_matched_delete().execute(id_only_source)

    assert result["num_deleted_rows"] == 3
    assert result["num_inserted_rows"] == 0
    assert result["num_updated_rows"] == 0

    # Verify only odd ids remain
    remaining = ds.to_table().sort_by("id")
    expected = pa.table({"id": [1, 3, 5], "val": [10, 30, 50]})
    assert remaining == expected

    # Test 3: when_matched_delete combined with when_not_matched_insert_all
    # Delete existing rows that match, insert new rows that don't match
    ds = lance.dataset(tmp_path / "dataset", version=version)
    ds.restore()

    new_data = pa.table(
        {"id": [4, 5, 6, 7, 8, 9], "val": [400, 500, 600, 700, 800, 900]}
    )
    result = (
        ds.merge_insert("id")
        .when_matched_delete()
        .when_not_matched_insert_all()
        .execute(new_data)
    )

    # Should delete 3 (ids 4, 5, 6) and insert 3 (ids 7, 8, 9)
    assert result["num_deleted_rows"] == 3
    assert result["num_inserted_rows"] == 3
    assert result["num_updated_rows"] == 0

    # Verify: ids 1, 2, 3 (original), 7, 8, 9 (new inserts)
    remaining = ds.to_table().sort_by("id")
    expected = pa.table({"id": [1, 2, 3, 7, 8, 9], "val": [10, 20, 30, 700, 800, 900]})
    assert remaining == expected

    # Test 4: when_matched_delete with no matches (should be a no-op delete)
    ds = lance.dataset(tmp_path / "dataset", version=version)
    ds.restore()

    non_matching = pa.table({"id": [100, 200, 300], "val": [0, 0, 0]})
    result = ds.merge_insert("id").when_matched_delete().execute(non_matching)

    assert result["num_deleted_rows"] == 0
    assert result["num_inserted_rows"] == 0
    assert result["num_updated_rows"] == 0

    # Data should be unchanged
    remaining = ds.to_table().sort_by("id")
    expected = pa.table({"id": [1, 2, 3, 4, 5, 6], "val": [10, 20, 30, 40, 50, 60]})
    assert remaining == expected


def test_merge_insert_large():
    # Doing subcolumns update with merge insert triggers this error.
    # Data needs to be large enough to make DataFusion create multiple batches
    # when outputting join results.
    # https://github.com/lancedb/lance/issues/3406
    # This test is in Python because for whatever reason, the error doesn't
    # reproduce in the equivalent Rust test.
    dims = 32
    nrows = 20_000
    data = pa.table({"id": range(nrows), "num": [str(i) for i in range(nrows)]})

    ds = lance.write_dataset(data, "memory://")

    ds.add_columns({"vector": f"arrow_cast(NULL, 'FixedSizeList({dims}, Float32)')"})

    batch_size = 10_000
    other_columns = pa.table(
        {
            "id": range(batch_size),
            "vector": pa.FixedSizeListArray.from_arrays(
                pc.random(batch_size * dims).cast(pa.float32()), dims
            ),
        }
    )

    (
        ds.merge_insert(on="id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute(other_columns)
    )


def test_merge_insert_large_rows():
    # Verify that merge_insert succeeds when individual batches exceed the
    # DataFusion memory pool size (100 MiB by default).  DataFusion's sort
    # cannot spill a single batch that is larger than the pool, so the
    # HardCapBatchSizeExec node must rechunk before the sort.
    #
    # The sort path (update_fragments) is only used for partial/subcolumn
    # updates, so the source must have a subset of the target columns.
    #
    # One batch of ~400 MiB which exceeds the 300 MiB memory pool.
    # Without HardCapBatchSizeExec rechunking it before the sort, the sort
    # would fail because it cannot handle a single batch larger than the pool.
    os.environ["LANCE_MEM_POOL_SIZE"] = str(1024 * 1024 * 1024)
    rows_per_batch = 2000
    num_batches = 1
    nrows = rows_per_batch * num_batches
    # ~200 KiB per row → ~400 MiB per batch
    blob_size = 200 * 1024

    # Create dataset with id, blob, and an extra column so the source is partial.
    full_schema = pa.schema(
        [("id", pa.int64()), ("blob", pa.large_binary()), ("extra", pa.int32())]
    )

    def make_full_batches():
        for i in range(num_batches):
            start = i * rows_per_batch
            ids = pa.array(range(start, start + rows_per_batch), type=pa.int64())
            blobs = pa.array(
                [b"x" * blob_size] * rows_per_batch, type=pa.large_binary()
            )
            extras = pa.array(range(start, start + rows_per_batch), type=pa.int32())
            yield pa.record_batch([ids, blobs, extras], schema=full_schema)

    reader = pa.RecordBatchReader.from_batches(full_schema, make_full_batches())
    ds = lance.write_dataset(reader, "memory://")

    # Partial update: only update the blob column (omit extra).
    # This triggers the update_fragments path which uses the sort.
    partial_schema = pa.schema([("id", pa.int64()), ("blob", pa.large_binary())])

    def make_partial_batches():
        for i in range(num_batches):
            start = i * rows_per_batch
            ids = pa.array(range(start, start + rows_per_batch), type=pa.int64())
            blobs = pa.array(
                [b"y" * blob_size] * rows_per_batch, type=pa.large_binary()
            )
            yield pa.record_batch([ids, blobs], schema=partial_schema)

    new_reader = pa.RecordBatchReader.from_batches(
        partial_schema, make_partial_batches()
    )

    stats = ds.merge_insert(on="id").when_matched_update_all().execute(new_reader)

    assert stats["num_updated_rows"] == nrows
    assert stats["num_inserted_rows"] == 0

    result = ds.to_table()
    assert result.num_rows == nrows
    # Spot-check that the blobs were updated and extra column preserved.
    assert result.column("blob")[0].as_py() == b"y" * blob_size
    assert result.column("extra")[0].as_py() == 0

    del os.environ["LANCE_MEM_POOL_SIZE"]


def test_merge_insert_empty_index():
    # Reported in https://github.com/lancedb/lancedb/issues/2285
    empty_table = pa.table({"id": pa.array([], type=pa.float64())})
    empty_ds = lance.write_dataset(empty_table, "memory://")

    empty_ds.create_scalar_index("id", "BTREE")

    df = pa.table({"id": [1.0, 2.0, 3.0]})

    empty_ds.merge_insert("id").when_not_matched_insert_all().execute(df)


@pytest.mark.parametrize("streaming", [False, True])
def test_merge_insert_structured_analysis(streaming):
    data = pa.table({"id": list(range(64)), "value": list(range(64))})
    ds = lance.write_dataset(
        data, "memory://", max_rows_per_file=32, max_rows_per_group=32
    )
    source = pa.table({"id": [1, 100], "value": [999, 999]})
    if streaming:
        source = source.to_reader()
    report = (
        ds.merge_insert("id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .analyze_plan_report(source)
    )
    assert report["outcome"] == "complete"
    assert report["error"] is None
    assert report["write_mode"] == "rewrite_rows"
    assert report["elapsed_ns"] >= 0
    assert report["stats"]["num_updated_rows"] == 1
    assert report["stats"]["num_inserted_rows"] == 1
    assert report["stats"]["bytes_written"] > 0
    assert report["fragments_touched"] == 1
    assert report["target_rows_read"] == 64
    assert report["fragments_read"] == 2
    assert report["index_used"] is False
    assert report["join_index_segments"] == 0
    assert report["replay_spills"]["bytes_written"] == 0
    assert len(report["joins"]) == 1
    join = report["joins"][0]
    assert join["strategy"] == "hash"
    assert join["join_type"] == ("Right" if streaming else "Left")
    expected_source = "StreamingTableExec" if streaming else "DataSourceExec"
    assert expected_source in report["plan"]
    assert any(operator["path"] == join["path"] for operator in report["operators"])
    assert report["counts"]["bytes_read"] >= 0
    assert ds.version == 1
    assert ds.to_table() == data


@pytest.mark.parametrize("ids", [[], [None]])
@pytest.mark.parametrize("indexed", [False, True])
def test_merge_insert_structured_analysis_empty_and_null(ids, indexed):
    data = pa.table({"id": [1, 2, 3, 4]})
    ds = lance.write_dataset(
        data, "memory://", max_rows_per_file=2, max_rows_per_group=2
    )
    if indexed:
        ds.create_scalar_index("id", "BTREE")
    version = ds.version
    source = pa.table({"id": pa.array(ids, type=pa.int64())})
    report = (
        ds.merge_insert("id").when_not_matched_insert_all().analyze_plan_report(source)
    )
    assert report["outcome"] == "complete"
    assert report["stats"]["num_inserted_rows"] == len(ids)
    if indexed:
        assert len(report["joins"]) == 1
        assert report["joins"][0]["strategy"] == "index"
        assert report["joins"][0]["partition_mode"] is None
    assert report["stats"]["num_updated_rows"] == 0
    assert report["fragments_touched"] == 0
    assert report["index_used"] == indexed
    assert ds.version == version
    assert ds.to_table() == data
    result = ds.merge_insert("id").when_not_matched_insert_all().execute(source)
    assert report["stats"]["num_inserted_rows"] == result["num_inserted_rows"]


@pytest.mark.parametrize("indexed", [False, True])
def test_merge_insert_structured_analysis_source_failure(indexed):
    data = pa.table({"id": [1, 2, 3, 4]})
    ds = lance.write_dataset(data, "memory://")

    if indexed:
        ds.create_scalar_index("id", "BTREE")
    version = ds.version

    def batches():
        yield pa.record_batch({"id": [10]})
        raise ValueError("analysis source failed")

    reader = pa.RecordBatchReader.from_batches(data.schema, batches())
    report = (
        ds.merge_insert("id").when_not_matched_insert_all().analyze_plan_report(reader)
    )
    assert report["outcome"] == "failed"
    assert "analysis source failed" in report["error"]
    assert report["stats"] is None
    assert report["fragments_touched"] is None
    assert ds.version == version
    assert ds.to_table() == data


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
def test_merge_analysis_spills_and_subplans(indexed, streaming, tmp_path):
    data = pa.table(
        {"id": [0, 1, 2, 3, 4, 5], "value": [0, 1, 2, 3, 4, 5], "other": [0] * 6}
    )
    ds = lance.write_dataset(
        data, tmp_path / "analysis", max_rows_per_file=3, max_rows_per_group=3
    )
    if indexed:
        ds.create_scalar_index("id", "BTREE")
    version = ds.version
    files = sorted(
        path.relative_to(tmp_path) for path in tmp_path.rglob("*") if path.is_file()
    )
    source = pa.table({"id": [1, 4], "value": [99, 44]})
    if streaming:
        source = source.to_reader()
    report = ds.merge_insert("id").when_matched_update_all().analyze_plan_report(source)
    assert report["outcome"] == "complete", report["error"]
    assert report["index_used"] == indexed
    assert report["join_index_segments"] == int(indexed)
    # One of three rows in each fragment matches, so Auto moves whole rows on the
    # indexed partial-schema path too; the unindexed fast path rewrites rows.
    assert report["write_mode"] == "rewrite_rows"
    assert report["stats"]["num_updated_rows"] == 2
    assert report["stats"]["bytes_written"] > 0
    assert report["join_duration_ns"] is not None
    assert report["merge_write_duration_ns"] is not None
    assert report["joined_rows"] is not None
    assert report["scratch_spills"] is None
    assert report["operator_spills"]["bytes_read"] is None
    if indexed:
        assert report["mapped_target_rows"] == 2
        assert report["replay_spills"]["bytes_written"] > 0
        assert report["replay_spills"]["bytes_read"] > 0
        assert any(
            plan["purpose"] == "fragment_update_sort" for plan in report["subplans"]
        )
        ids = {plan["id"] for plan in report["subplans"]}
        assert len(ids) == len(report["subplans"])
        assert all(join["subplan_id"] in ids for join in report["joins"])
    assert ds.version == version
    assert ds.to_table() == data
    assert (
        sorted(
            path.relative_to(tmp_path) for path in tmp_path.rglob("*") if path.is_file()
        )
        == files
    )


@pytest.mark.parametrize("filtered", [False, True])
def test_merge_analysis_partial_index_coverage(filtered, tmp_path):
    data = pa.table({"id": [0, 1], "value": [0, 1]})
    ds = lance.write_dataset(data, tmp_path / "partial")
    ds.create_scalar_index("id", "BTREE")
    ds = lance.write_dataset(
        pa.table({"id": [2, 3], "value": [2, 3]}), ds.uri, mode="append"
    )
    before = ds.to_table()
    version = ds.version
    builder = ds.merge_insert("id").when_matched_update_all(
        "source.value < 0" if filtered else None
    )
    source = pa.table({"id": [1, 3], "value": [11, 33]})
    report = builder.analyze_plan_report(source)
    assert report["outcome"] == "complete", report["error"]
    assert report["index_used"] is True
    assert report["join_index_segments"] == 1
    assert report["stats"]["num_updated_rows"] == (0 if filtered else 2)
    assert report["stats"]["num_inserted_rows"] == 0
    assert ds.version == version
    assert ds.to_table() == before
    result = builder.execute(source)
    assert result["num_updated_rows"] == (0 if filtered else 2)


@pytest.mark.parametrize("indexed", [False, True])
def test_merge_insert_structured_analysis_partial_indexed_insert(indexed, tmp_path):
    data = pa.table({"id": [0, 1], "value": [10, 20], "note": ["a", "b"]})
    ds = lance.write_dataset(
        data, tmp_path / "partial-insert", max_rows_per_file=1, max_rows_per_group=1
    )
    if indexed:
        ds.create_scalar_index("id", "BTREE")
    version = ds.version
    before = ds.to_table()
    source = pa.table({"id": [2], "value": [30]})
    builder = ds.merge_insert("id").when_not_matched_insert_all()
    report = builder.analyze_plan_report(source)
    assert report["outcome"] == "complete", report["error"]
    assert report["index_used"] is indexed
    assert report["join_index_segments"] == int(indexed)
    assert report["write_mode"] == "rewrite_rows"
    assert report["stats"]["num_updated_rows"] == 0
    assert report["stats"]["num_inserted_rows"] == 1
    assert report["fragments_touched"] == 0
    assert ds.version == version
    assert ds.to_table() == before

    result = builder.execute(source)
    assert result["num_updated_rows"] == 0
    assert result["num_inserted_rows"] == 1
    assert lance.dataset(ds.uri).count_rows() == 3


def test_merge_insert_explain_analyze_plan():
    """Test that explain_plan and analyze_plan work on merge insert operations."""
    # Create a simple test dataset
    data = pa.table(
        [pa.array([1, 2, 3, 4]), pa.array(["a", "b", "c", "d"])], names=["id", "value"]
    )

    dataset = lance.write_dataset(data, "memory://test-merge-explain")

    # Create merge insert builder
    builder = (
        dataset.merge_insert("id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
    )

    # Test explain_plan with default schema (None)
    plan = builder.explain_plan()  # Uses dataset schema by default
    assert isinstance(plan, str)
    assert len(plan) > 0
    assert "MergeInsert" in plan

    # Test with explicit schema (must match dataset schema exactly)
    source_schema = pa.schema(
        [pa.field("id", pa.int64()), pa.field("value", pa.string())]
    )
    plan_explicit = builder.explain_plan(source_schema, verbose=False)
    assert isinstance(plan_explicit, str)
    assert len(plan_explicit) > 0
    assert "MergeInsert" in plan_explicit

    # Test verbose mode with default schema
    plan_verbose = builder.explain_plan(verbose=True)
    assert isinstance(plan_verbose, str)
    assert len(plan_verbose) > 0
    assert "MergeInsert" in plan_verbose

    # Create test source data for analyze_plan (must match dataset schema exactly)
    source_data = pa.table(
        [
            pa.array([1, 5]),  # 1 matches existing, 5 is new
            pa.array(["updated_a", "e"]),
        ],
        names=["id", "value"],
    )

    # Test analyze_plan
    analysis = builder.analyze_plan(source_data)
    assert isinstance(analysis, str)
    assert len(analysis) > 0
    assert "MergeInsert" in analysis
    assert "metrics" in analysis
    # Check for new write metrics
    assert "bytes_written" in analysis
    assert "num_files_written" in analysis


def test_merge_insert_analyze_plan_matches_execute_routing():
    """analyze_plan must report the plan the given source would actually run.

    execute() wraps a materialized source in an in-memory table, which reports
    exact statistics; a stream reports none. DataFusion picks the collected side of
    the join from those statistics and from the two sides' sizes, so the same merge
    plans differently depending on which one it is handed. analyze_plan used to
    coerce every input to a stream, so it reported the stream's plan whatever it
    was given.
    """
    data = pa.table({"id": range(64), "value": [i * 10 for i in range(64)]})
    dataset = lance.write_dataset(data, "memory://test-merge-analyze-routing")

    def builder():
        return (
            dataset.merge_insert("id")
            .when_matched_update_all()
            .when_not_matched_insert_all()
        )

    # Two source rows against the target's 64 keeps the source the smaller side,
    # which is what lets the join collect it. Raise it above 64 and the join
    # collects the target instead and the join type stays Right.
    source = pa.table({"id": [1, 100], "value": [999, 999]})

    materialized = builder().analyze_plan(source)
    assert "DataSourceExec" in materialized, materialized
    assert "StreamingTableExec" not in materialized, materialized
    assert "join_type=Left" in materialized, materialized

    streaming = builder().analyze_plan(source.to_reader())
    assert "StreamingTableExec" in streaming, streaming
    assert "DataSourceExec" not in streaming, streaming
    assert "join_type=Right" in streaming, streaming


@pytest.mark.parametrize("source_state", ["plain", "deleted", "older_version"])
def test_merge_insert_native_dataset_matches_scanner(
    tmp_path, monkeypatch, source_state
):
    source_data = pa.table(
        {"id": [1, 2, 3], "value": [10, 20, 30]}
    ).replace_schema_metadata({b"source": b"metadata"})
    source = lance.write_dataset(source_data, tmp_path / "source", max_rows_per_file=1)
    if source_state == "deleted":
        source.delete("id = 2")
    elif source_state == "older_version":
        lance.write_dataset(
            pa.table({"id": [4], "value": [40]}).replace_schema_metadata(
                {b"source": b"metadata"}
            ),
            tmp_path / "source",
            mode="append",
        )
        source = lance.dataset(tmp_path / "source").checkout_version(1)

    scanner = source.scanner()

    def unexpected_scan(*args, **kwargs):
        raise AssertionError("native source must not create a Python scanner")

    monkeypatch.setattr(source, "scanner", unexpected_scan)
    results = []
    for kind in ("native", "scanner"):
        target = lance.write_dataset(
            pa.table({"id": [0, 1], "value": [-1, -1]}), tmp_path / kind
        )
        data = source if kind == "native" else scanner
        target.merge_insert(
            "id"
        ).when_matched_update_all().when_not_matched_insert_all().execute(data)
        results.append(target.to_table().sort_by("id"))
    assert results[0] == results[1]
    assert results[0].schema.equals(results[1].schema, check_metadata=True)


def test_native_dataset_falls_back_for_blob_v2(tmp_path, monkeypatch):
    def table(ids, values):
        return pa.table({"id": ids, "blob": lance.blob_array(values)})

    source = lance.write_dataset(
        table([1, 2], [b"new", b"insert"]),
        tmp_path / "source",
        max_rows_per_file=1,
        data_storage_version="2.2",
    )
    target = lance.write_dataset(
        table([0, 1], [b"keep", b"old"]),
        tmp_path / "target",
        data_storage_version="2.2",
    )
    calls = []
    scanner = source.scanner

    def track_scanner(*args, **kwargs):
        calls.append(True)
        return scanner(*args, **kwargs)

    monkeypatch.setattr(source, "scanner", track_scanner)
    target.merge_insert(
        "id"
    ).when_matched_update_all().when_not_matched_insert_all().execute(source)
    assert calls == [True]
    rows = target.to_table(blob_handling="all_binary").sort_by("id")
    assert rows["blob"].to_pylist() == [b"keep", b"new", b"insert"]


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("same_dataset", [False, True])
def test_merge_report_preserves_dataset_source_routing(
    tmp_path, monkeypatch, native, same_dataset
):
    data = pa.table({"id": [0, 1, 2, 3], "value": [0, 1, 2, 3]})
    target = lance.write_dataset(data, tmp_path / "target", max_rows_per_file=2)
    source = (
        target
        if same_dataset
        else lance.write_dataset(
            pa.table({"id": [1, 9], "value": [11, 99]}), tmp_path / "source"
        )
    )
    input_source = source if native else source.scanner()
    if native:

        def reject_scanner(*args, **kwargs):
            raise AssertionError("native analysis must not create a Python scanner")

        monkeypatch.setattr(source, "scanner", reject_scanner)
    report = (
        target.merge_insert("id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .analyze_plan_report(input_source)
    )
    assert report["outcome"] == "complete", report["error"]
    assert report["stats"]["num_updated_rows"] == (4 if same_dataset else 1)
    assert report["stats"]["num_inserted_rows"] == (0 if same_dataset else 1)
    assert report["target_rows_read"] == 4
    assert report["fragments_read"] == 2
    if native:
        assert "StreamingTableExec" not in report["plan"]
        # Restore target scanning before checking a native self-merge's contents.
        monkeypatch.undo()
    assert target.version == 1
    assert target.to_table() == data


def test_merge_insert_native_dataset_build_side(tmp_path):
    rows = 128 * 1024 + 1
    target = lance.write_dataset(
        pa.table({"id": range(rows), "value": range(rows), "wide": ["x" * 128] * rows}),
        tmp_path / "target",
    )
    source = lance.write_dataset(
        pa.table({"id": [1, rows + 1], "value": [999, 1000]}), tmp_path / "source"
    )

    def analyze(data):
        return (
            target.merge_insert("id")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .write_mode("rewrite_rows")
            .analyze_plan(data)
        )

    native = analyze(source)
    scanner = analyze(source.scanner())
    # Neither source is a stable snapshot and the variable-width target has no
    # size estimate, so both plan a target build. The native source reports
    # exact statistics, so DataFusion swaps it onto the build side.
    assert "mode=CollectLeft, join_type=Left" in native, native
    # The scanner's stream reports none, so the target stays the build side.
    assert "mode=CollectLeft, join_type=Right" in scanner, scanner
    assert "StreamingTableExec" not in native, native
    assert "StreamingTableExec" in scanner, scanner


def _commit_competing_write(uri, conflict_kind="update"):
    """Change target rows so a merge from the previous version must retry."""
    competing = lance.dataset(uri)
    if conflict_kind == "upsert":
        (
            competing.merge_insert("id")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute(pa.table({"id": [0, 1], "value": [-2, -2]}))
        )
    else:
        competing.update({"value": "-2"})
    assert competing.version == 2


class _ArrowStream:
    def __init__(self, data):
        self._reader = data.to_reader(max_chunksize=1)
        self.requested_schemas = []

    def __arrow_c_stream__(self, requested_schema=None):
        self.requested_schemas.append(requested_schema)
        return self._reader.__arrow_c_stream__(requested_schema)


@pytest.mark.parametrize("pass_schema", [False, True], ids=["inferred", "requested"])
def test_write_dataset_arrow_pycapsule_stream(tmp_path: Path, pass_schema: bool):
    schema = pa.schema(
        [pa.field("id", pa.int64(), metadata={"field": "metadata"})],
        metadata={"schema": "metadata"},
    )
    data = pa.table({"id": [0, 1, 2]}, schema=schema)
    source = _ArrowStream(data)
    if pass_schema:
        dataset = lance.write_dataset(source, tmp_path, schema=schema)
    else:
        dataset = lance.write_dataset(source, tmp_path)

    assert dataset.to_table().equals(data, check_metadata=True)
    assert len(source.requested_schemas) == 1
    assert (source.requested_schemas[0] is not None) == pass_schema


def test_write_dataset_arrow_pycapsule_stream_without_from_stream(tmp_path: Path):
    source = _ArrowStream(pa.table({"id": [0]}))
    with mock.patch("lance.types.pa.RecordBatchReader", object):
        with pytest.raises(TypeError, match="pyarrow>=15.0"):
            lance.write_dataset(source, tmp_path)
    assert source.requested_schemas == []


def _int32_ids():
    return pa.record_batch([pa.array([1, 2], pa.int32())], names=["id"])


_ARROW_WRITE_SOURCES = {
    "table": lambda: pa.Table.from_batches([_int32_ids()]),
    "record_batch": _int32_ids,
    "reader": lambda: pa.RecordBatchReader.from_batches(
        _int32_ids().schema, [_int32_ids()]
    ),
    "arrow_dataset": lambda: pa_ds.dataset(pa.Table.from_batches([_int32_ids()])),
    "arrow_scanner": lambda: pa_ds.Scanner.from_batches(
        iter([_int32_ids()]), schema=_int32_ids().schema
    ),
    "pycapsule_ignoring_request": lambda: _IgnoresRequestedSchema(
        pa.Table.from_batches([_int32_ids()])
    ),
}


class _IgnoresRequestedSchema(_ArrowStream):
    """A producer may ignore the requested schema in the PyCapsule protocol."""

    def __arrow_c_stream__(self, requested_schema=None):
        return super().__arrow_c_stream__(None)


@pytest.mark.parametrize("source_kind", list(_ARROW_WRITE_SOURCES))
def test_write_dataset_casts_arrow_input_to_schema(tmp_path: Path, source_kind: str):
    from lance.types import _coerce_source

    schema = pa.schema([pa.field("id", pa.int64())], metadata={"k": "v"})
    make = _ARROW_WRITE_SOURCES[source_kind]

    source = _coerce_source(make(), schema)
    assert source.schema.equals(schema, check_metadata=True)
    assert source.mode == _coerce_source(make()).mode

    dataset = lance.write_dataset(make(), tmp_path, schema=schema)
    assert dataset.schema.field("id").type == pa.int64()
    assert dataset.to_table()["id"].to_pylist() == [1, 2]

    # As for iterators of batches, values that don't fit the schema raise.
    with pytest.raises(OSError, match="does not match the expected schema"):
        lance.write_dataset(
            make(),
            tmp_path / "bad",
            schema=pa.schema([pa.field("id", pa.decimal128(2, 2))]),
        )


@pytest.mark.parametrize("source_kind", ["table", "reader", "iterable"])
def test_write_dataset_reorders_columns_to_schema(tmp_path: Path, source_kind: str):
    table = pa.table({"b": ["x", "y"], "a": pa.array([1, 2], pa.int32())})
    schema = pa.schema([("a", pa.int64()), ("b", pa.string())])
    source = {
        "table": lambda: table,
        "reader": lambda: table.to_reader(),
        "iterable": lambda: iter(table.to_batches()),
    }[source_kind]()

    ds = lance.write_dataset(source, tmp_path, schema=schema)
    assert ds.schema == schema
    assert ds.to_table().to_pylist() == [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]


def test_write_dataset_casts_empty_batch_to_schema(tmp_path: Path):
    batches = [
        pa.record_batch({"i": pa.array(rows, type=pa.int32())}) for rows in ([], [2])
    ]
    reader = pa.RecordBatchReader.from_batches(batches[0].schema, batches)
    ds = lance.write_dataset(reader, tmp_path, schema=pa.schema([("i", pa.int64())]))
    assert ds.schema.field("i").type == pa.int64()
    assert ds.to_table().to_pylist() == [{"i": 2}]


@pytest.mark.parametrize("source_kind", ["dataset", "scanner"])
def test_write_dataset_casts_lance_input_to_schema(tmp_path: Path, source_kind: str):
    source = lance.write_dataset(
        pa.Table.from_batches([_int32_ids()]), tmp_path / "src"
    )
    if source_kind == "scanner":
        source = source.scanner()
    schema = pa.schema([pa.field("id", pa.int64())])

    dataset = lance.write_dataset(source, tmp_path / "dst", schema=schema)
    assert dataset.schema.field("id").type == pa.int64()
    assert dataset.to_table()["id"].to_pylist() == [1, 2]


@pytest.mark.parametrize(
    "source_kind",
    [
        "lance",
        "lance_scanner",
        "arrow",
        "arrow_memory",
        "arrow_union",
        "arrow_scanner",
        "arrow_scanner_factory",
        "batches",
        "pycapsule",
        "table",
    ],
)
@pytest.mark.parametrize("conflict_kind", ["update", "upsert"])
@pytest.mark.parametrize("conflict_retries", [0, 2], ids=["no-retry", "retry"])
def test_merge_insert_source_retry(
    tmp_path, source_kind, conflict_kind, conflict_retries
):
    """Overlapping commits require source replay instead of an automatic rebase."""
    from lance.types import _coerce_source, _WriteSource

    data = pa.table({"id": [0, 1, 2, 3], "value": [10, 11, 12, 13]})
    target_uri = tmp_path / "target"
    lance.write_dataset(pa.table({"id": [0], "value": [-1]}), target_uri)
    source_ds = lance.write_dataset(data, tmp_path / "source", max_rows_per_file=2)
    if source_kind == "lance":
        source = source_ds
    elif source_kind == "lance_scanner":
        source = source_ds.scanner(batch_size=1)
    elif source_kind == "arrow_memory":
        source = pa_ds.dataset(data)
    elif source_kind == "arrow_union":
        source = pa_ds.dataset(
            [pa_ds.dataset(data.slice(0, 2)), pa_ds.dataset(data.slice(2))]
        )
    elif source_kind in ("arrow", "arrow_scanner", "arrow_scanner_factory"):
        pq.write_table(data.slice(0, 2), tmp_path / "part0.parquet")
        pq.write_table(data.slice(2), tmp_path / "part1.parquet")
        source = pa_ds.dataset([tmp_path / "part0.parquet", tmp_path / "part1.parquet"])
        if source_kind == "arrow_scanner":
            source = source.scanner(batch_size=1)
        elif source_kind == "arrow_scanner_factory":
            scanner = source.scanner(
                columns=["value", "id"], filter=pc.field("id") >= 0, batch_size=1
            )
            source = _WriteSource(scanner.projected_schema, scanner.to_reader)
    elif source_kind == "pycapsule":
        source = _ArrowStream(data)
    elif source_kind == "batches":
        source = pa_ds.Scanner.from_batches(iter(data.to_batches()), schema=data.schema)
    else:
        source = data

    # Coercion must not consume one-shot scanners.
    if source_kind not in ("arrow_scanner", "batches", "pycapsule"):
        expected_mode = "materialized" if source_kind == "table" else "replayable"
        assert _coerce_source(source).mode == expected_mode

    target = lance.dataset(target_uri)
    _commit_competing_write(target_uri, conflict_kind)
    assert target.version == 1
    builder = (
        target.merge_insert("id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .conflict_retries(conflict_retries)
    )

    if conflict_retries == 0:
        # Success here would mean the transaction rebased without replaying.
        with pytest.raises(OSError, match="Too many concurrent writers"):
            builder.execute(source)
        assert target.version == 1
        latest = lance.dataset(target_uri)
        assert latest.version == 2
        expected_ids = [0, 1] if conflict_kind == "upsert" else [0]
        assert latest.to_table().sort_by("id") == pa.table(
            {"id": expected_ids, "value": [-2] * len(expected_ids)}
        )
        if source_kind == "pycapsule":
            assert source.requested_schemas == [None]
        return

    stats = builder.execute(source)
    assert target.version == 3
    assert lance.dataset(target_uri).version == 3
    assert target.to_table().sort_by("id") == data
    check_merge_stats(stats, (2, 2, 0) if conflict_kind == "upsert" else (3, 1, 0))
    if source_kind == "pycapsule":
        assert source.requested_schemas == [None]


def test_write_source_registry_is_internal():
    import lance.types as source_types

    assert not hasattr(source_types, "WriteSource")
    assert not hasattr(source_types, "coerce_source")


def test_native_dataset_retry_without_scanner_or_replay_spill(tmp_path, monkeypatch):
    source = lance.write_dataset(
        pa.table({"id": [0, 1, 2], "value": [10, 11, 12]}),
        tmp_path / "source",
        max_rows_per_file=1,
    )
    uri = tmp_path / "target"
    lance.write_dataset(pa.table({"id": [0], "value": [-1]}), uri)
    target = lance.dataset(uri)
    _commit_competing_write(uri)
    spill_dir = tmp_path / "spill"
    spill_dir.mkdir()
    monkeypatch.setenv("TMPDIR", str(spill_dir))

    def unexpected_scan(*args, **kwargs):
        raise AssertionError("native source must not create a Python scanner")

    monkeypatch.setattr(source, "scanner", unexpected_scan)
    target.merge_insert(
        "id"
    ).when_matched_update_all().when_not_matched_insert_all().conflict_retries(
        2
    ).execute(source)
    assert target.version == 3
    assert target.to_table().sort_by("id") == pa.table(
        {"id": [0, 1, 2], "value": [10, 11, 12]}
    )
    assert list(spill_dir.iterdir()) == []


@pytest.mark.parametrize(
    "default_scan_options",
    [
        {"filter": "id > 0"},
        {"limit": 1},
        {"scan_in_order": False},
        {"batch_size": 1},
    ],
)
@pytest.mark.parametrize(
    "operation", ["execute", "execute_uncommitted", "analyze_plan"]
)
def test_native_dataset_falls_back_for_scan_defaults(
    tmp_path, monkeypatch, operation, default_scan_options
):
    data = pa.table({"id": [0, 1, 2], "value": [10, 11, 12]})
    lance.write_dataset(data, tmp_path / "source")
    source = lance.dataset(
        tmp_path / "source", default_scan_options=default_scan_options
    )
    initial = data.slice(0, 1)
    target = lance.write_dataset(initial, tmp_path / "target")
    expected_target = lance.write_dataset(initial, tmp_path / "expected")
    calls = []
    scanner = source.scanner

    def track_scanner(*args, **kwargs):
        calls.append(True)
        return scanner(*args, **kwargs)

    monkeypatch.setattr(source, "scanner", track_scanner)
    builder = (
        target.merge_insert("id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
    )
    result = getattr(builder, operation)(source)
    assert calls

    expected_builder = (
        expected_target.merge_insert("id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
    )
    expected_result = getattr(expected_builder, operation)(scanner())
    if operation == "execute_uncommitted":
        transaction, _ = result
        target = lance.LanceDataset.commit(target, transaction)
        expected_transaction, _ = expected_result
        expected_target = lance.LanceDataset.commit(
            expected_target, expected_transaction
        )
    if operation != "analyze_plan":
        assert target.to_table().sort_by("id") == expected_target.to_table().sort_by(
            "id"
        )


def test_native_dataset_falls_back_for_schema_changing_scan_defaults(
    tmp_path, monkeypatch
):
    data = pa.table({"id": [0, 1], "value": [10, 11]})
    lance.write_dataset(data, tmp_path / "source")
    source = lance.dataset(
        tmp_path / "source", default_scan_options={"with_row_id": True}
    )
    target = lance.write_dataset(data.slice(0, 1), tmp_path / "target")
    calls = []
    scanner = source.scanner

    def track_scanner(*args, **kwargs):
        calls.append(True)
        return scanner(*args, **kwargs)

    monkeypatch.setattr(source, "scanner", track_scanner)
    with pytest.raises(OSError, match="_rowid"):
        target.merge_insert("id").when_not_matched_insert_all().execute(source)
    assert calls


def test_native_dataset_execute_uncommitted_without_scanner(tmp_path, monkeypatch):
    source = lance.write_dataset(
        pa.table({"id": [1, 2], "value": [10, 20]}),
        tmp_path / "source",
        max_rows_per_file=1,
    )
    target = lance.write_dataset(
        pa.table({"id": [0, 1], "value": [-1, -1]}), tmp_path / "target"
    )

    def unexpected_scan(*args, **kwargs):
        raise AssertionError("native source must not create a Python scanner")

    monkeypatch.setattr(source, "scanner", unexpected_scan)
    transaction, stats = (
        target.merge_insert("id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute_uncommitted(source)
    )
    check_merge_stats(stats, (1, 1, 0))
    committed = lance.LanceDataset.commit(target, transaction)
    assert committed.to_table().sort_by("id") == pa.table(
        {"id": [0, 1, 2], "value": [-1, 10, 20]}
    )


@pytest.mark.parametrize("operation", ["execute", "execute_uncommitted"])
def test_merge_insert_dataset_source_applies_schema(tmp_path, operation):
    source = lance.write_dataset(
        pa.table(
            {
                "id": pa.array([1, 2], pa.int32()),
                "value": pa.array([10.0, 20.0], pa.float32()),
            }
        ),
        tmp_path / "source",
    )
    target = lance.write_dataset(
        pa.table({"id": [0, 1], "value": [-1.0, -1.0]}), tmp_path / "target"
    )
    builder = (
        target.merge_insert("id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
    )
    # The source is cast to the requested schema, as for any other input.
    result = getattr(builder, operation)(source, schema=target.schema)
    if operation == "execute_uncommitted":
        target = lance.LanceDataset.commit(target, result[0])
    assert target.to_table().sort_by("id") == pa.table(
        {"id": [0, 1, 2], "value": [-1.0, 10.0, 20.0]}
    )


def test_native_dataset_falls_back_for_subclasses(tmp_path):
    class FilteredDataset(lance.LanceDataset):
        def scanner(self, **kwargs):
            return super().scanner(filter="id > 0", **kwargs)

    data = pa.table({"id": [0, 1], "value": [10, 11]})
    lance.write_dataset(data, tmp_path / "source")
    source = FilteredDataset(tmp_path / "source")
    target = lance.write_dataset(data.slice(0, 1), tmp_path / "target")
    target.merge_insert("id").when_not_matched_insert_all().execute(source)
    assert target.to_table().sort_by("id") == data


def test_registered_source_retry_and_lifecycle(tmp_path):
    """An external type supplies executable capabilities without native objects."""
    import threading
    import weakref

    from lance.types import _coerce_source, _WriteSource

    class ExternalSource:
        def __init__(self, table):
            self.table = table
            self.calls = []

        def open(self):
            self.calls.append(threading.get_ident())
            return self.table.to_reader(max_chunksize=1)

    @_coerce_source.register(ExternalSource)
    def adapt(source, schema=None):
        return _WriteSource(source.table.schema, source.open, mode="replayable")

    data = pa.table({"id": [0, 1], "value": [10, 11]})
    source = ExternalSource(data)
    source_ref = weakref.ref(source)
    assert _coerce_source(source).mode == "replayable"
    assert source.calls == []
    uri = tmp_path / "target"
    lance.write_dataset(data, uri)
    target = lance.dataset(uri)
    _commit_competing_write(uri)
    assert target.version == 1
    target.merge_insert("id").when_matched_update_all().execute(source)
    assert target.version == 3
    assert len(source.calls) == 2
    assert all(call != threading.get_ident() for call in source.calls)
    assert target.to_table().sort_by("id") == data
    del source
    import gc

    gc.collect()
    assert source_ref() is None


@pytest.mark.parametrize("operation", ["write", "uncommitted", "analyze"])
def test_registered_source_single_read_entrypoints(tmp_path, operation):
    from lance.types import _coerce_source, _WriteSource

    class ExternalSource:
        pass

    data = pa.table({"id": [0, 1], "value": [10, 11]})
    calls = []

    def reader():
        calls.append(True)
        return data.to_reader()

    @_coerce_source.register(ExternalSource)
    def adapt(source, schema=None):
        return _WriteSource(data.schema, reader, mode="replayable")

    source = ExternalSource()
    if operation == "write":
        assert lance.write_dataset(source, tmp_path).to_table() == data
    else:
        target = lance.write_dataset(data, tmp_path)
        version = target.version
        builder = target.merge_insert("id").when_matched_update_all()
        if operation == "uncommitted":
            transaction, stats = builder.execute_uncommitted(source)
            assert transaction is not None
            check_merge_stats(stats, (0, 2, 0))
        else:
            plan = builder.analyze_plan(source)
            assert "StreamingTableExec" in plan
            assert "output_rows=" in plan
        assert target.version == version
        assert lance.dataset(tmp_path).version == version
    assert calls == [True]


def test_replayable_source_pins_lance_version_and_schema(tmp_path):
    from lance.types import _coerce_source

    schema = pa.schema(
        [pa.field("id", pa.int64(), metadata={"field": "value"})],
        metadata={"source": "snapshot"},
    )
    data = pa.table({"id": [0, 1, 2]}, schema=schema)
    source = lance.write_dataset(data, tmp_path, max_rows_per_file=1)
    adapted = _coerce_source(source)
    source.update({"id": "id + 10"})
    first = adapted.open_reader().read_all()
    second = adapted.open_reader().read_all()
    assert first.equals(data, check_metadata=True)
    assert second.equals(data, check_metadata=True)


def test_replayable_lance_scan_preserves_projection_and_order(tmp_path):
    from lance.types import _coerce_source

    data = pa.table({"id": [1, 1, 2, 2, 3], "value": [10, 11, 12, 13, 14]})
    dataset = lance.write_dataset(data, tmp_path, max_rows_per_file=2)
    scanner = dataset.scanner(columns=["value", "id"], offset=1, limit=3, batch_size=1)
    source = _coerce_source(scanner)
    assert source.mode == "replayable"
    expected = data.select(["value", "id"]).slice(1, 3)
    # Duplicate keys make encounter order observable, including across fragments.
    assert source.open_reader().read_all() == expected
    assert source.open_reader().read_all() == expected


def test_replayable_source_conflict_without_retries(tmp_path):
    from lance.types import _coerce_source, _WriteSource

    class ExternalSource:
        pass

    data = pa.table({"id": [0], "value": [1]})
    calls = []

    def open_reader():
        calls.append(True)
        return data.to_reader()

    @_coerce_source.register(ExternalSource)
    def adapt(source, schema=None):
        return _WriteSource(data.schema, open_reader, mode="replayable")

    lance.write_dataset(data, tmp_path)
    target = lance.dataset(tmp_path)
    _commit_competing_write(tmp_path)
    assert target.version == 1
    with pytest.raises(OSError, match="Too many concurrent writers"):
        target.merge_insert("id").when_matched_update_all().conflict_retries(0).execute(
            ExternalSource()
        )
    assert calls == [True]
    assert target.version == 1
    latest = lance.dataset(tmp_path)
    assert latest.version == 2
    assert latest.to_table() == pa.table({"id": [0], "value": [-2]})


@pytest.mark.parametrize(
    "options",
    [
        {"columns": {"id": "id", "value": "random()"}},
        {"filter": "id > 0"},
        {"scan_in_order": False},
        {"order_by": ["value"]},
    ],
)
def test_lance_source_preserves_unsafe_scan_options(tmp_path, options):
    from lance.types import _coerce_source

    data = pa.table({"id": [0, 1, 2], "value": [3, 2, 1]})
    lance.write_dataset(data, tmp_path, max_rows_per_file=1)
    if "columns" in options or "order_by" in options:
        source = lance.dataset(tmp_path).scanner(**options)
    else:
        source = lance.dataset(tmp_path, default_scan_options=options)
    adapted = _coerce_source(source)
    assert adapted.mode == "streaming"
    actual = adapted.open_reader().read_all()
    if "filter" in options:
        assert actual == data.slice(1)
    elif "order_by" in options:
        assert actual == data.sort_by("value")
    elif "columns" in options:
        assert actual.schema.field("value").type == pa.float64()
        assert all(0 <= value < 1 for value in actual["value"].to_pylist())
    else:
        assert actual.sort_by("id") == data


def test_filtered_arrow_dataset_source_preserves_filter():
    from lance.types import _coerce_source

    data = pa.table({"id": [0, 1, 2]})
    source = pa_ds.dataset(data).filter(pc.field("id") > 0)
    adapted = _coerce_source(source)
    assert adapted.mode == "streaming"
    assert adapted.open_reader().read_all() == data.slice(1)


def test_computed_source_replays_original_values_on_retry(tmp_path, monkeypatch):
    data = pa.table({"id": [0, 1, 2], "value": [0.0, 0.0, 0.0]})
    dataset = lance.write_dataset(data, tmp_path / "source", max_rows_per_file=1)
    scanner = dataset.scanner(columns={"id": "id", "value": "random()"})
    original_reader = scanner.to_reader
    calls = []
    observed = []

    def open_reader():
        calls.append(True)
        reader = original_reader()

        def batches():
            for batch in reader:
                observed.append(batch)
                yield batch

        return pa.RecordBatchReader.from_batches(reader.schema, batches())

    monkeypatch.setattr(scanner, "to_reader", open_reader)
    uri = tmp_path / "target"
    lance.write_dataset(data, uri)
    target = lance.dataset(uri)
    _commit_competing_write(uri)
    assert target.version == 1
    target.merge_insert("id").when_matched_update_all().execute(scanner)
    assert target.version == 3
    assert calls == [True]
    assert target.to_table().sort_by("id") == pa.Table.from_batches(observed).sort_by(
        "id"
    )


def test_lazy_source_registration_preserves_custom_adapter(monkeypatch):
    from functools import singledispatch

    import lance.types as source_types

    datasets = pytest.importorskip("datasets")
    # Use a fresh registry to exercise lazy loading regardless of test order.
    registry = singledispatch(source_types._coerce_source.__wrapped__)
    monkeypatch.setattr(source_types, "_coerce_source", registry)
    data = pa.table({"id": [1, 2]})

    @registry.register(datasets.IterableDataset)
    def custom_source(source, schema=None):
        return source_types._WriteSource(data.schema, data.to_reader)

    dataset = datasets.Dataset.from_dict({"id": [1, 2]})
    ordinary = registry(dataset)
    assert ordinary.open_reader().read_all() == data
    assert registry.dispatch(datasets.IterableDataset) is custom_source
    adapted = registry(dataset.to_iterable_dataset())
    assert adapted.mode == "replayable"
    assert adapted.open_reader().read_all() == data


@pytest.mark.parametrize("base", [pa_ds.Scanner, lance.LanceScanner])
def test_custom_scanner_source_only_requires_to_reader(tmp_path, base):
    from lance.types import _coerce_source

    data = pa.table({"id": [1, 2]})

    class CustomScanner(base):
        def __init__(self):
            self.reads = 0

        @property
        def projected_schema(self):
            raise AssertionError(
                "The custom scanner exposes its schema through a reader"
            )

        def to_reader(self):
            self.reads += 1
            return data.to_reader()

    scanner = CustomScanner()
    adapted = _coerce_source(scanner)
    assert adapted.mode == "streaming"
    assert adapted.open_reader().read_all() == data
    assert scanner.reads == 1
    scanner = CustomScanner()
    assert lance.write_dataset(scanner, tmp_path).to_table() == data
    assert scanner.reads == 1


@pytest.mark.parametrize("failure", ["factory", "metadata", "batch"])
@pytest.mark.parametrize("operation", ["execute", "analyze_plan"])
@pytest.mark.parametrize("mode", ["replayable", "streaming"])
def test_write_source_errors(tmp_path, failure, operation, mode):
    from lance.types import _coerce_source, _WriteSource

    class ExternalSource:
        pass

    data = pa.table({"id": [0, 1]}, metadata={"version": "1"})

    def reader():
        if failure == "factory":
            raise ValueError("external factory failure")
        if failure == "metadata":
            return data.replace_schema_metadata({"version": "2"}).to_reader()

        def batches():
            yield data.to_batches()[0]
            raise ValueError("external batch failure")

        return pa.RecordBatchReader.from_batches(data.schema, batches())

    @_coerce_source.register(ExternalSource)
    def adapt(source, schema=None):
        return _WriteSource(data.schema, reader, mode=mode)

    target = lance.write_dataset(data, tmp_path)
    match = "schema" if failure == "metadata" else f"external {failure} failure"
    with pytest.raises((OSError, ValueError), match=match):
        builder = target.merge_insert("id").when_matched_update_all()
        getattr(builder, operation)(ExternalSource())
    assert lance.dataset(tmp_path).version == 1
    assert lance.dataset(tmp_path).to_table() == data


def test_merge_insert_use_index():
    """Test that use_index parameter controls whether indices are used."""
    data = pa.table({"id": range(100), "value": [i * 10 for i in range(100)]})
    dataset = lance.write_dataset(data, "memory://test-merge-use-index")
    dataset.create_scalar_index("id", "BTREE")

    source_data = pa.table({"id": [1, 2, 101], "value": [999, 999, 999]})

    # Test 1: use_index=False should allow explain_plan to succeed
    builder_no_index = (
        dataset.merge_insert("id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .use_index(False)  # Force not using index
    )

    # With use_index=False, explain_plan should succeed even with an index present
    plan = builder_no_index.explain_plan()
    assert isinstance(plan, str)
    assert "MergeInsert" in plan
    # Should use hash join, not index scan
    assert "HashJoinExec" in plan
    assert "IndexJoin" not in plan

    # Test 2: use_index=True (default)
    builder_with_index = (
        dataset.merge_insert("id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .use_index(True)  # Explicitly set to use index (though it's the default)
    )
    plan = builder_with_index.explain_plan()
    assert "IndexJoin" in plan
    assert "HashJoinExec" not in plan

    legacy = builder_with_index.use_index_join(False).analyze_plan_report(source_data)
    assert legacy["index_used"]
    assert any(p["purpose"] == "index_probe" for p in legacy["subplans"])

    # Test 3: Verify actual execution works with no index
    result = builder_no_index.execute(source_data)
    assert result["num_updated_rows"] == 2
    assert result["num_inserted_rows"] == 1

    # Verify the data was updated correctly
    updated_table = dataset.to_table()
    values = updated_table.column("value").to_pylist()
    updated_count = sum(1 for v in values if v == 999)
    assert updated_count == 3


def test_add_null_columns(tmp_path: Path):
    data = pa.table({"id": [1, 2, 4]})
    ds = lance.write_dataset(data, tmp_path)
    fragments = ds.get_fragments()
    assert len(fragments) == 1
    assert len(fragments[0].data_files()) == 1

    ds.add_columns(pa.field("f1", pa.float32()))
    fragments = ds.get_fragments()
    assert len(fragments) == 1
    assert len(fragments[0].data_files()) == 1
    assert ds.schema == pa.schema(
        [
            pa.field("id", pa.int64()),
            pa.field("f1", pa.float32()),
        ]
    )

    ds.add_columns(
        [pa.field("v2", pa.list_(pa.float32(), 32)), pa.field("v3", pa.int32())]
    )
    fragments = ds.get_fragments()
    assert len(fragments) == 1
    assert len(fragments[0].data_files()) == 1
    assert ds.schema == pa.schema(
        [
            pa.field("id", pa.int64()),
            pa.field("f1", pa.float32()),
            pa.field("v2", pa.list_(pa.float32(), 32)),
            pa.field("v3", pa.int32()),
        ]
    )

    ds.add_columns(
        pa.schema([pa.field("s6", pa.struct([("a", pa.int32()), ("b", pa.bool_())]))])
    )
    fragments = ds.get_fragments()
    assert len(fragments) == 1
    assert len(fragments[0].data_files()) == 1
    assert ds.schema == pa.schema(
        [
            pa.field("id", pa.int64()),
            pa.field("f1", pa.float32()),
            pa.field("v2", pa.list_(pa.float32(), 32)),
            pa.field("v3", pa.int32()),
            pa.field("s6", pa.struct([("a", pa.int32()), ("b", pa.bool_())])),
        ]
    )


def test_merge_insert_permissive_nullability(tmp_path):
    """
    Reported in https://github.com/lancedb/lance/issues/4518
    Tests that merge_insert works when the source schema is nullable
    but the target is not, as long as no nulls are present.
    """
    target_schema = pa.schema(
        [
            pa.field("id", pa.int64(), nullable=False),
            pa.field("value", pa.int64(), nullable=False),
        ]
    )
    initial_data = pa.table(
        {"id": [1, 2, 3], "value": [10, 20, 30]}, schema=target_schema
    )

    uri = tmp_path / "dataset"
    ds = lance.write_dataset(initial_data, uri)

    source_schema = pa.schema(
        [
            pa.field("id", pa.int64(), nullable=True),
            pa.field("value", pa.int64(), nullable=True),
        ]
    )

    new_data = pa.table(
        {"id": [2, 4, 5], "value": [200, 400, 500]}, schema=source_schema
    )

    # Execute merge_insert, which should now succeed.
    stats = (
        ds.merge_insert("id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute(new_data)
    )

    # Verify the results.
    assert stats["num_updated_rows"] == 1
    assert stats["num_inserted_rows"] == 2

    expected_data = pa.table(
        {"id": [1, 2, 3, 4, 5], "value": [10, 200, 30, 400, 500]}, schema=target_schema
    )

    result_table = ds.to_table()
    assert result_table.sort_by("id").equals(expected_data.sort_by("id"))


def test_add_null_columns_with_conflict_names(tmp_path: Path):
    data = pa.table({"id": [1, 2, 4]})
    ds = lance.write_dataset(data, tmp_path)
    fragments = ds.get_fragments()
    assert len(fragments) == 1
    assert len(fragments[0].data_files()) == 1

    with pytest.raises(
        Exception, match=".*Type conflicts between id\\(Int64\\) and id\\(Float32\\).*"
    ):
        ds.add_columns(pa.field("id", pa.float32()))

    with pytest.raises(
        Exception, match=".*Type conflicts between id\\(Int64\\) and id\\(Float32\\).*"
    ):
        ds.add_columns([pa.field("id", pa.float32()), pa.field("good", pa.int32())])


def check_update_stats(update_dict, expected):
    assert (update_dict["num_rows_updated"],) == expected


def test_update_dataset(tmp_path: Path):
    nrows = 100
    vecs = pa.FixedSizeListArray.from_arrays(
        pa.array(range(2 * nrows), type=pa.float32()), 2
    )
    tab = pa.table({"a": range(nrows), "b": range(nrows), "vec": vecs})
    lance.write_dataset(tab, tmp_path / "dataset", mode="append")

    dataset = lance.dataset(tmp_path / "dataset")

    update_dict = dataset.update(dict(b="b + 1"))
    expected = pa.table({"a": range(100), "b": range(1, 101)})
    assert dataset.to_table(columns=["a", "b"]) == expected
    check_update_stats(update_dict, (100,))

    update_dict = dataset.update(dict(a="a * 2"), where="a < 50")
    expected = pa.table(
        {
            "a": [x * 2 if x < 50 else x for x in range(100)],
            "b": range(1, 101),
        }
    )
    assert dataset.to_table(columns=["a", "b"]).sort_by("b") == expected
    check_update_stats(update_dict, (50,))

    update_dict = dataset.update(dict(vec="[42.0, 43.0]"))
    expected = pa.table(
        {
            "b": range(1, 101),
            "vec": pa.array(
                [[42.0, 43.0] for _ in range(100)], pa.list_(pa.float32(), 2)
            ),
        }
    )
    assert dataset.to_table(columns=["b", "vec"]).sort_by("b") == expected
    check_update_stats(update_dict, (100,))


@pytest.mark.parametrize("make_list", [pa.list_, pa.large_list], ids=["list", "large"])
@pytest.mark.parametrize("where", ["id = 1", pc.field("id") == 1], ids=["sql", "arrow"])
@pytest.mark.parametrize("data_storage_version", ["2.1", "2.2"])
def test_update_list_literal_preserves_item_metadata(
    tmp_path, make_list, where, data_storage_version
):
    dtype = make_list(
        pa.field("price", pa.int32(), nullable=False, metadata={b"unit": b"cents"})
    )
    data = pa.table(
        {
            "id": [1, 2],
            "price": pa.array([[1, 2], [3, 4]], type=dtype),
            "copy_from": pa.array([[51, 52], [53, 54]], type=dtype),
            "incompatible": pa.array([[{"amount": 5}], [{"amount": 6}]]),
        }
    )
    dataset = lance.write_dataset(
        data, tmp_path, max_rows_per_file=1, data_storage_version=data_storage_version
    )

    initial_version = dataset.version
    assert dataset.update({"price": "[17, 19]"}, where=where) == {"num_rows_updated": 1}
    reopened = lance.dataset(tmp_path)
    assert reopened.version == initial_version + 1
    assert reopened.schema.equals(data.schema, check_metadata=True)
    assert reopened.to_table().sort_by("id")["price"].to_pylist() == [[17, 19], [3, 4]]

    with pytest.raises((OSError, ValueError), match="Cannot automatically convert"):
        reopened.update({"price": "incompatible"}, where=where)
    with pytest.raises((OSError, ValueError), match="[Nn]ull"):
        reopened.update({"price": "[17, NULL]"}, where=where)
    assert lance.dataset(tmp_path).version == initial_version + 1
    assert reopened.to_table().sort_by("id")["price"].to_pylist() == [[17, 19], [3, 4]]

    assert reopened.update({"price": "copy_from"}, where="id = 2") == {
        "num_rows_updated": 1
    }
    assert reopened.to_table().sort_by("id")["price"].to_pylist() == [
        [17, 19],
        [53, 54],
    ]


def test_update_list_literal_into_nested_struct_field(tmp_path):
    prices = pa.field(
        "prices", pa.list_(pa.field("item", pa.int32(), metadata={b"unit": b"cents"}))
    )
    details = pa.struct([prices, ("label", pa.string())])
    data = pa.table(
        {
            "id": [0, 1],
            "details": pa.array(
                [{"prices": [1], "label": "keep"}, {"prices": [], "label": "other"}],
                type=details,
            ),
        }
    )
    dataset = lance.write_dataset(data, tmp_path)
    assert dataset.update({"details.prices": "[5, 6]"}, where="id = 0") == {
        "num_rows_updated": 1
    }
    assert dataset.schema.equals(data.schema, check_metadata=True)
    assert dataset.to_table().sort_by("id")["details"].to_pylist() == [
        {"prices": [5, 6], "label": "keep"},
        {"prices": [], "label": "other"},
    ]


@pytest.mark.parametrize(
    "where",
    [
        pytest.param(pc.field("p") == "C:\\data\\a.csv", id="escaped_string"),
        pytest.param(pc.field("p").isin(["C:\\data\\a.csv"]), id="isin"),
    ],
)
def test_update_pyarrow_expression(tmp_path: Path, where):
    data = pa.table(
        {"id": [0, 1, 2], "p": ["C:\\data\\a.csv", "x", "y"], "n": [0, 0, 0]}
    )
    dataset = lance.write_dataset(data, tmp_path, max_rows_per_file=2)
    assert len(dataset.get_fragments()) == 2

    assert dataset.update({"n": "1"}, where=where) == {"num_rows_updated": 1}
    assert dataset.to_table().sort_by("id")["n"].to_pylist() == [1, 0, 0]


@pytest.mark.parametrize(
    ("where", "expected_updated", "expected_values"),
    [
        pytest.param("id = 1", 1, [10, 21, 30], id="sql"),
        pytest.param(pc.field("id") == 1, 1, [10, 21, 30], id="arrow"),
        pytest.param(None, 3, [11, 21, 31], id="all_rows"),
    ],
)
def test_update_commit_message(
    tmp_path: Path, where, expected_updated: int, expected_values: list[int]
):
    data = pa.table({"id": [0, 1, 2], "val": [10, 20, 30]})
    dataset = lance.write_dataset(data, tmp_path, max_rows_per_file=2)
    assert len(dataset.get_fragments()) == 2

    assert dataset.update(
        {"val": "val + 1"},
        where=where,
        commit_message="Increment val",
    ) == {"num_rows_updated": expected_updated}

    reopened = lance.dataset(tmp_path)
    assert reopened.to_table().sort_by("id")["val"].to_pylist() == expected_values
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Increment val"
    }


def test_update_dataset_scanner_after_stable_row_id_update(tmp_path: Path):
    dataset = lance.write_dataset(
        pa.table(
            {
                "name_1": pa.array(["1", "4", "7"]),
                "name_2": pa.array(["2", "5", "8"]),
                "name_3": pa.array(["3", "6", "9"]),
            }
        ),
        tmp_path / "dataset",
        enable_stable_row_ids=True,
    )

    update_dict = dataset.update(updates=dict(name_3="'xxxx'"), where="name_1 = '7'")
    check_update_stats(update_dict, (1,))

    expected = pa.table(
        {
            "name_1": pa.array(["1", "4", "7"]),
            "name_2": pa.array(["2", "5", "8"]),
            "name_3": pa.array(["3", "6", "xxxx"]),
        }
    )
    actual = dataset.to_table().sort_by("name_1")
    assert actual == expected

    scanner_table = dataset.scanner(limit=10).to_table().sort_by("name_1")
    assert scanner_table == expected
    assert scanner_table == actual


def test_update_by_rowid(tmp_path: Path):
    nrows = 30
    table = pa.table(
        {
            "id": pa.array(range(nrows), pa.int64()),
            "name": pa.array(["foo"] * nrows, pa.string()),
        }
    )
    dataset = lance.write_dataset(
        table,
        tmp_path / "dataset",
        max_rows_per_file=10,
        enable_stable_row_ids=True,
    )

    orig = dataset.to_table(columns=["id"], with_row_id=True)
    target_idx = 5
    target_row_id = orig.column("_rowid")[target_idx].as_py()
    target_id = orig.column("id")[target_idx].as_py()

    update_dict = dataset.update(
        updates=dict(name="'updated'"),
        where=f"_rowid = {target_row_id}",
    )
    check_update_stats(update_dict, (1,))

    actual = dataset.to_table().sort_by("id")
    for row in actual.to_pylist():
        if row["id"] == target_id:
            assert row["name"] == "updated"
        else:
            assert row["name"] == "foo"


def test_update_by_rowid_in_list(tmp_path: Path):
    nrows = 30
    table = pa.table(
        {
            "id": pa.array(range(nrows), pa.int64()),
            "name": pa.array(["foo"] * nrows, pa.string()),
        }
    )
    dataset = lance.write_dataset(
        table,
        tmp_path / "dataset",
        max_rows_per_file=10,
        enable_stable_row_ids=True,
    )

    orig = dataset.to_table(columns=["id"], with_row_id=True)
    target_indices = [3, 7, 15]
    target_row_ids = [orig.column("_rowid")[i].as_py() for i in target_indices]
    target_ids = {orig.column("id")[i].as_py() for i in target_indices}

    in_list = ", ".join(str(rid) for rid in target_row_ids)
    update_dict = dataset.update(
        updates=dict(name="'updated'"),
        where=f"_rowid IN ({in_list})",
    )
    check_update_stats(update_dict, (3,))

    actual = dataset.to_table().sort_by("id")
    for row in actual.to_pylist():
        if row["id"] in target_ids:
            assert row["name"] == "updated"
        else:
            assert row["name"] == "foo"


def test_update_dataset_all_types(tmp_path: Path):
    table = pa.table(
        {
            "int32": pa.array([1], pa.int32()),
            "int64": pa.array([1], pa.int64()),
            "uint32": pa.array([1], pa.uint32()),
            "string": pa.array(["foo"], pa.string()),
            "large_string": pa.array(["foo"], pa.large_string()),
            "float32": pa.array([1.0], pa.float32()),
            "float64": pa.array([1.0], pa.float64()),
            "bool": pa.array([True], pa.bool_()),
            "date32": pa.array([date(2021, 1, 1)], pa.date32()),
            "timestamp_ns": pa.array([datetime(2021, 1, 1)], pa.timestamp("ns")),
            "timestamp_ms": pa.array([datetime(2021, 1, 1)], pa.timestamp("ms")),
            "vec_f32": pa.array([[1.0, 2.0]], pa.list_(pa.float32(), 2)),
            "vec_f64": pa.array([[1.0, 2.0]], pa.list_(pa.float64(), 2)),
        }
    )

    dataset = lance.write_dataset(table, tmp_path)

    # One update with all matching types
    update_dict = dataset.update(
        dict(
            int32="2",
            int64="2",
            uint32="2",
            string="'bar'",
            large_string="'bar'",
            float32="2.0",
            float64="2.0",
            bool="false",
            date32="DATE '2021-01-02'",
            timestamp_ns='TIMESTAMP "2021-01-02 00:00:00"',
            timestamp_ms='TIMESTAMP "2021-01-02 00:00:00"',
            vec_f32="[3.0, 4.0]",
            vec_f64="[3.0, 4.0]",
        )
    )
    expected = pa.table(
        {
            "int32": pa.array([2], pa.int32()),
            "int64": pa.array([2], pa.int64()),
            "uint32": pa.array([2], pa.uint32()),
            "string": pa.array(["bar"], pa.string()),
            "large_string": pa.array(["bar"], pa.large_string()),
            "float32": pa.array([2.0], pa.float32()),
            "float64": pa.array([2.0], pa.float64()),
            "bool": pa.array([False], pa.bool_()),
            "date32": pa.array([date(2021, 1, 2)], pa.date32()),
            "timestamp_ns": pa.array([datetime(2021, 1, 2)], pa.timestamp("ns")),
            "timestamp_ms": pa.array([datetime(2021, 1, 2)], pa.timestamp("ms")),
            "vec_f32": pa.array([[3.0, 4.0]], pa.list_(pa.float32(), 2)),
            "vec_f64": pa.array([[3.0, 4.0]], pa.list_(pa.float64(), 2)),
        }
    )
    assert dataset.to_table() == expected
    check_update_stats(update_dict, (1,))


def test_update_with_binary_field(tmp_path: Path):
    # Create a lance dataset with binary fields
    table = pa.Table.from_pydict(
        {
            "a": [f"str-{i}" for i in range(100)],
            "b": [b"bin-{i}" for i in range(100)],
            "c": list(range(100)),
        }
    )
    dataset = lance.write_dataset(table, tmp_path)

    # Update binary field
    update_dict = dataset.update({"b": "X'616263'"}, where="c < 2")

    ds = lance.dataset(tmp_path)
    assert ds.scanner(filter="c < 2").to_table().column(
        "b"
    ).combine_chunks() == pa.array([b"abc", b"abc"])
    check_update_stats(update_dict, (2,))


def test_create_update_empty_dataset(tmp_path: Path, provide_pandas: bool):
    base_dir = tmp_path / "dataset"

    fields = [
        ("a", pa.string()),
        ("b", pa.int64()),
        ("c", pa.float64()),
    ]
    df = pd.DataFrame(columns=[name for name, _ in fields])
    tab = pa.Table.from_pandas(df, schema=pa.schema(fields))
    dataset = lance.write_dataset(tab, base_dir)

    assert dataset.count_rows() == 0
    expected_schema = pa.schema(
        [
            pa.field("a", pa.string()),
            pa.field("b", pa.int64()),
            pa.field("c", pa.float64()),
        ]
    )
    assert dataset.schema == expected_schema
    assert dataset.to_table() == pa.table(
        {"a": [], "b": [], "c": []}, schema=expected_schema
    )

    tab2 = pa.table({"a": ["foo"], "b": [1], "c": [2.0]})
    dataset = lance.write_dataset(tab2, base_dir, mode="append")

    assert dataset.count_rows() == 1
    assert dataset.to_table() == pa.table(
        {"a": ["foo"], "b": [1], "c": [2.0]}, schema=expected_schema
    )


@pytest.mark.parametrize(
    "double_first", [True, False], ids=["double-first", "add-first"]
)
@pytest.mark.parametrize("stable_row_ids", [False, True])
def test_overlapping_updates_apply_each_expression_once(
    tmp_path, double_first, stable_row_ids
):
    def rows(values):
        return pa.table({"id": range(5), "value": values, "delta": [1, 3, 7, 5, 9]})

    original = rows([4, 5, 6, 7, None])
    first = lance.write_dataset(
        original, tmp_path, max_rows_per_file=2, enable_stable_row_ids=stable_row_ids
    )
    stale = lance.dataset(tmp_path)
    double = ({"value": "value * 2"}, "id <= 2")
    add = ({"value": "value + delta"}, "id BETWEEN 1 AND 3")
    if double_first:
        first_op, second_op = double, add
        winner = rows([8, 10, 12, 7, None])
        both = rows([8, 13, 19, 12, None])
    else:
        first_op, second_op = add, double
        winner = rows([4, 8, 13, 12, None])
        both = rows([8, 16, 26, 12, None])

    assert first.update(*first_op)["num_rows_updated"] == 3
    with pytest.raises(OSError, match="Too many concurrent writers"):
        stale.update(*second_op, conflict_retries=0)
    current = lance.dataset(tmp_path)
    assert current.version == first.version
    assert current.to_table().sort_by("id") == winner
    assert stale.update(*second_op, conflict_retries=1)["num_rows_updated"] == 3
    latest = lance.dataset(tmp_path)
    assert latest.version == current.version + 1
    assert latest.to_table().sort_by("id") == both
    assert current.to_table().sort_by("id") == winner
    assert latest.checkout_version(1).to_table() == original


def test_update_with_retry_parameters(tmp_path: Path):
    """Test that update accepts conflict_retries and retry_timeout parameters"""
    nrows = 10
    tab = pa.table({"a": range(nrows), "b": range(nrows)})
    lance.write_dataset(tab, tmp_path / "dataset", mode="append")

    dataset = lance.dataset(tmp_path / "dataset")

    # Test with custom conflict_retries and retry_timeout
    update_dict = dataset.update(
        updates=dict(b="b + 1"), conflict_retries=5, retry_timeout=timedelta(seconds=60)
    )

    expected = pa.table({"a": range(10), "b": range(1, 11)})
    assert dataset.to_table(columns=["a", "b"]) == expected
    check_update_stats(update_dict, (10,))


@pytest.mark.parametrize("operation", ["update", "delete"])
@pytest.mark.parametrize(
    "matches_remain", [True, False], ids=["new-matches", "no-matches"]
)
def test_retry_rechecks_predicate_on_named_branch(tmp_path, operation, matches_remain):
    original = pa.table({"id": [0, 1, 2], "value": [10, 0, 20]})
    main = lance.write_dataset(original, tmp_path)
    pinned = main.create_branch("dev", main.version)
    stale = main.checkout_version(("dev", None))
    winner = main.checkout_version(("dev", None))
    main.update({"value": "value + 100"})
    main_rows = pa.table({"id": [0, 1, 2], "value": [110, 100, 120]})

    # Row 0 leaves the predicate. In the first case row 1 enters and row 2 stays.
    assignment = "CASE WHEN id = 1 THEN 30 ELSE 1 END" if matches_remain else "1"
    winner.update({"value": assignment}, where="id < 2" if matches_remain else None)
    winning_rows = pa.table(
        {"id": [0, 1, 2], "value": [1, 30, 20] if matches_remain else [1, 1, 1]}
    )

    def run(retries):
        if operation == "delete":
            return stale.delete("value >= 10", conflict_retries=retries)[
                "num_deleted_rows"
            ]
        return stale.update(
            {"value": "value + 1"}, where="value >= 10", conflict_retries=retries
        )["num_rows_updated"]

    with pytest.raises(OSError, match="Too many concurrent writers"):
        run(0)
    head = main.checkout_version(("dev", None))
    assert head.version == winner.version
    assert head.to_table().sort_by("id") == winning_rows
    assert run(1) == (2 if matches_remain else 0)
    if matches_remain and operation == "update":
        expected = pa.table({"id": [0, 1, 2], "value": [1, 31, 21]})
    elif matches_remain:
        expected = pa.table({"id": [0], "value": [1]})
    else:
        expected = winning_rows
    latest = main.checkout_version(("dev", None))
    if matches_remain:
        assert latest.version == winner.version + 1
    assert stale.version == latest.version
    assert latest.to_table().sort_by("id") == expected
    assert pinned.to_table().sort_by("id") == original
    reopened_main = lance.dataset(tmp_path)
    assert reopened_main.version == main.version
    assert reopened_main.to_table().sort_by("id") == main_rows


def test_conflict_retries_rejects_negative(tmp_path: Path):
    dataset = lance.write_dataset(pa.table({"a": range(4)}), tmp_path / "dataset")
    with pytest.raises(ValueError, match="conflict_retries must be non-negative"):
        dataset.delete("a = 1", conflict_retries=-1)
    with pytest.raises(ValueError, match="conflict_retries must be non-negative"):
        dataset.update({"a": "a + 1"}, conflict_retries=-1)
    builder = dataset.merge_insert("a").when_matched_update_all()
    with pytest.raises(ValueError, match="max_retries must be non-negative"):
        builder.conflict_retries(-1)
    assert dataset.count_rows() == 4
    assert dataset.version == 1


@pytest.mark.parametrize(
    "version", [None, "2.0", "2.1", "2.2", "2.3", "stable", "next"]
)
def test_update_exact_data_storage_version(tmp_path: Path, version):
    dataset = lance.write_dataset(
        pa.table({"id": [1, 2], "value": [10, 20]}),
        tmp_path / "dataset",
        data_storage_version="2.1",
        max_rows_per_file=1,
    )

    dataset.update({"value": "value + 1"}, data_storage_version=version)

    files = [
        file for fragment in dataset.get_fragments() for file in fragment.metadata.files
    ]
    exact = {None: "2.1", "stable": "2.2", "next": "2.3"}.get(version, version)
    assert {
        f"{file.file_major_version}.{file.file_minor_version}" for file in files
    } == {exact}
    assert dataset.data_storage_version == "2.1"
    assert dataset.to_table().sort_by("id").to_pydict() == {
        "id": [1, 2],
        "value": [11, 21],
    }


@pytest.mark.parametrize(
    "version", [None, "2.0", "2.1", "2.2", "2.3", "stable", "next"]
)
def test_merge_insert_exact_data_storage_version(tmp_path: Path, version):
    dataset = lance.write_dataset(
        pa.table({"id": [1, 2], "value": [10, 20]}),
        tmp_path / "dataset",
        data_storage_version="2.1",
        max_rows_per_file=1,
    )

    builder = (
        dataset.merge_insert("id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
    )
    if version is not None:
        builder.data_storage_version(version)
    builder.execute(pa.table({"id": [2, 3], "value": [21, 30]}))

    versions = {
        f"{file.file_major_version}.{file.file_minor_version}"
        for fragment in dataset.get_fragments()
        for file in fragment.metadata.files
    }
    exact = {None: "2.1", "stable": "2.2", "next": "2.3"}.get(version, version)
    assert versions == {"2.1", exact}
    assert dataset.data_storage_version == "2.1"
    assert dataset.to_table().sort_by("id").to_pydict() == {
        "id": [1, 2, 3],
        "value": [10, 21, 30],
    }


def _assert_mixed_version_reads(dataset, expected):
    expected = expected.sort_by("id")
    ordered = dataset.to_table(scan_in_order=True)
    assert ordered.sort_by("id") == expected
    assert dataset.to_table(columns=["value", "id"]).sort_by("id") == (
        expected.select(["value", "id"])
    )
    assert dataset.to_table(filter="value >= 50").sort_by("id") == expected.filter(
        pc.greater_equal(expected["value"], 50)
    )
    assert dataset.to_table(filter="value IS NULL").sort_by("id") == expected.filter(
        pc.is_null(expected["value"])
    )
    # Updates can move rows to new fragments. Use scan order only for positional
    # addressing; the full scan above is independently checked against the oracle.
    indices = [len(ordered) - 1, 0, len(ordered) // 2, 0]
    assert dataset.take(indices) == ordered.take(indices)
    assert dataset.take(indices, columns=["value", "id"]) == ordered.take(
        indices
    ).select(["value", "id"])


@pytest.mark.parametrize(
    "versions",
    [
        ("2.0", "2.1", "2.2", "2.3"),
        ("2.1", "2.2", "2.3", "2.0"),
        ("2.2", "2.3", "2.0", "2.1"),
        ("2.3", "2.0", "2.1", "2.2"),
    ],
)
@pytest.mark.parametrize("mode", ["reencode", "try_binary_copy"])
def test_mixed_version_mutations_preserve_data(tmp_path: Path, versions, mode):
    data = pa.table(
        {
            "id": range(8),
            "value": pa.array([10, None, 30, 40, 50, 60, None, 80], pa.int64()),
            "label": ["zero", None, "", "你好", "four", "five", "six", "seven"],
            "items": pa.array(
                [[0], None, [], [None, 3], [4, 5], [], [6], [7]],
                pa.list_(pa.int64()),
            ),
        }
    )
    uri = tmp_path / "dataset"
    dataset = lance.write_dataset(
        data.slice(0, 4),
        uri,
        max_rows_per_file=2,
        data_storage_version=versions[0],
        enable_table_uuid=True,
    )
    table_uuid = dataset.uuid
    assert isinstance(table_uuid, uuid.UUID)
    _assert_mixed_version_reads(lance.dataset(uri), data.slice(0, 4))
    dataset = lance.write_dataset(
        data.slice(4),
        dataset,
        mode="append",
        max_rows_per_file=2,
        data_storage_version=versions[1],
    )
    assert {
        f"{file.file_major_version}.{file.file_minor_version}"
        for fragment in dataset.get_fragments()
        for file in fragment.metadata.files
    } == set(versions[:2])
    _assert_mixed_version_reads(lance.dataset(uri), data)

    expected_rows = data.to_pylist()
    dataset.update(
        {"value": "coalesce(value, 0) + 100"},
        where="id IN (1, 4)",
        data_storage_version=versions[2],
    )
    expected_rows[1]["value"] = 100
    expected_rows[4]["value"] = 150
    _assert_mixed_version_reads(
        lance.dataset(uri), pa.Table.from_pylist(expected_rows, schema=data.schema)
    )

    merged_rows = [
        {"id": 2, "value": None, "label": "changed", "items": [9, None]},
        {"id": 8, "value": 800, "label": "new", "items": []},
    ]
    (
        dataset.merge_insert("id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .data_storage_version(versions[3])
        .execute(pa.Table.from_pylist(merged_rows, schema=data.schema))
    )
    expected_rows[2] = merged_rows[0]
    expected_rows.append(merged_rows[1])
    _assert_mixed_version_reads(
        lance.dataset(uri), pa.Table.from_pylist(expected_rows, schema=data.schema)
    )

    dataset.delete("id IN (0, 6)")
    expected = pa.Table.from_pylist(
        [row for row in expected_rows if row["id"] not in (0, 6)], schema=data.schema
    )
    _assert_mixed_version_reads(lance.dataset(uri), expected)

    retained = dataset.get_fragments()[0].metadata
    metrics = dataset.optimize.compact_files(
        target_rows_per_fragment=32,
        excluded_fragment_ids=[retained.id],
        data_storage_version=versions[0],
        compaction_mode=mode,
    )
    assert metrics.fragments_removed > 0
    assert retained in [fragment.metadata for fragment in dataset.get_fragments()]
    _assert_mixed_version_reads(lance.dataset(uri), expected)

    dataset.optimize.compact_files(
        target_rows_per_fragment=32,
        data_storage_version=versions[1],
        compaction_mode=mode,
    )
    assert len(dataset.get_fragments()) == 1
    reopened = lance.dataset(uri)
    assert reopened.uuid == table_uuid
    _assert_mixed_version_reads(reopened, expected)


@pytest.mark.parametrize("copy_kind", ["shallow_clone", "deep_clone", "branch"])
def test_mixed_version_snapshot_data_isolation(tmp_path: Path, copy_kind):
    uri = tmp_path / "source"
    expected = pa.table(
        {"id": range(8), "value": pa.array([10, None, 30, 40, 50, 60, None, 80])}
    )
    for i, version in enumerate(["2.0", "2.1", "2.2", "2.3"]):
        dataset = lance.write_dataset(
            expected.slice(i * 2, 2),
            uri,
            mode="create" if i == 0 else "append",
            data_storage_version=version,
        )
    snapshot = dataset.version
    assert {
        f"{file.file_major_version}.{file.file_minor_version}"
        for fragment in dataset.get_fragments()
        for file in fragment.metadata.files
    } == {"2.0", "2.1", "2.2", "2.3"}
    _assert_mixed_version_reads(lance.dataset(uri), expected)
    if copy_kind == "branch":
        copied = dataset.create_branch("copy", snapshot)
    else:
        copied = getattr(dataset, copy_kind)(tmp_path / "copy", snapshot)
    _assert_mixed_version_reads(lance.dataset(copied.uri), expected)

    copied.update({"value": "999"}, where="id = 3", data_storage_version="2.1")
    copy_rows = expected.to_pylist()
    copy_rows[3]["value"] = 999
    copy_expected = pa.Table.from_pylist(copy_rows, schema=expected.schema)
    _assert_mixed_version_reads(lance.dataset(copied.uri), copy_expected)
    _assert_mixed_version_reads(lance.dataset(uri), expected)

    dataset.delete("id IN (0, 7)")
    dataset.optimize.compact_files(data_storage_version="2.2")
    changed_version = dataset.version
    changed = expected.slice(1, 6)
    _assert_mixed_version_reads(lance.dataset(uri), changed)
    _assert_mixed_version_reads(lance.dataset(uri, version=snapshot), expected)
    _assert_mixed_version_reads(lance.dataset(copied.uri), copy_expected)

    restored = dataset.checkout_version(snapshot)
    restored.restore()
    _assert_mixed_version_reads(lance.dataset(uri), expected)
    _assert_mixed_version_reads(lance.dataset(uri, version=changed_version), changed)
    appended = pa.table({"id": [8], "value": [90]}, schema=expected.schema)
    lance.write_dataset(appended, restored, mode="append", data_storage_version="2.3")
    _assert_mixed_version_reads(
        lance.dataset(uri), pa.concat_tables([expected, appended])
    )
    _assert_mixed_version_reads(lance.dataset(copied.uri), copy_expected)


@pytest.mark.parametrize("operation", ["update", "merge_insert", "compaction"])
@pytest.mark.parametrize("version", ["invalid", "legacy"])
def test_operation_rejects_invalid_data_storage_version(
    tmp_path: Path, operation, version
):
    data = pa.table({"id": [1, 2], "value": [10, 20]})
    dataset = lance.write_dataset(
        data, tmp_path / "dataset", data_storage_version="2.1"
    )
    # The core validates both the selector and the V1/V2 boundary before committing.
    error = OSError if operation == "compaction" and version == "legacy" else ValueError
    message = (
        "Unknown Lance storage version: invalid"
        if version == "invalid"
        else "V1 and V2 storage versions cannot be mixed"
    )
    with pytest.raises(error, match=message):
        if operation == "update":
            dataset.update({"value": "value + 1"}, data_storage_version=version)
        elif operation == "merge_insert":
            dataset.merge_insert("id").data_storage_version(
                version
            ).when_matched_update_all().execute(data)
        else:
            dataset.optimize.compact_files(data_storage_version=version)
    assert dataset.version == 1
    assert dataset.to_table() == data


def test_scan_with_batch_size(tmp_path: Path):
    base_dir = tmp_path / "dataset"
    df = pd.DataFrame({"a": range(10000), "b": range(10000)})
    dataset = lance.write_dataset(df, base_dir)

    batches = dataset.scanner(batch_size=16, scan_in_order=True).to_batches()

    for idx, batch in enumerate(batches):
        assert batch.num_rows == 16
        df = batch.to_pandas()
        assert df["a"].iloc[0] == idx * 16

    os.environ["LANCE_DEFAULT_BATCH_SIZE"] = "12"
    batches = dataset.scanner(scan_in_order=True).to_batches()
    for batch in batches:
        # The last batch in each file has 4 rows
        assert batch.num_rows == 12 or batch.num_rows == 4

    del os.environ["LANCE_DEFAULT_BATCH_SIZE"]
    batches = dataset.scanner(scan_in_order=True).to_batches()
    for batch in batches:
        assert batch.num_rows != 12


def test_dictionaries(tmp_path: Path):
    data = pa.table(
        {
            "id": pa.array([1, 2, 3]),
            "dict": pa.array(
                ["foo", "bar", "baz"], pa.dictionary(pa.int32(), pa.string())
            ),
        }
    )
    ds = lance.write_dataset(data, tmp_path)
    assert ds.schema == pa.schema(
        {"id": pa.int64(), "dict": pa.dictionary(pa.int32(), pa.string())}
    )
    assert ds.to_table() == data

    # Can insert data with new values
    new_data = pa.table(
        {
            "id": [4, 5, 6],
            "dict": pa.array(
                ["qux", "quux", "corge"], pa.dictionary(pa.int32(), pa.string())
            ),
        }
    )
    ds.insert(new_data)
    table = ds.to_table().combine_chunks()
    assert table == pa.table(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "dict": pa.array(
                ["foo", "bar", "baz", "qux", "quux", "corge"],
                pa.dictionary(pa.int32(), pa.string()),
            ),
        }
    )

    dict_arr = table.column("dict").chunk(0)
    assert dict_arr.type == pa.dictionary(pa.int32(), pa.string())
    assert dict_arr.to_pylist() == ["foo", "bar", "baz", "qux", "quux", "corge"]

    assert dict_arr.dictionary.to_pylist() == [
        "foo",
        "bar",
        "baz",
        "qux",
        "quux",
        "corge",
    ]

    # Can merge insert data that has even more values
    new_data = pa.table(
        {
            "id": [1, 7],
            "dict": pa.array(
                ["grault", "garply"], pa.dictionary(pa.int32(), pa.string())
            ),
        }
    )
    ds.merge_insert(
        "id"
    ).when_matched_update_all().when_not_matched_insert_all().execute(new_data)
    table = ds.to_table().combine_chunks().sort_by("id")
    assert table.column("id").to_pylist() == [1, 2, 3, 4, 5, 6, 7]
    assert table.column("dict").to_pylist() == [
        "grault",
        "bar",
        "baz",
        "qux",
        "quux",
        "corge",
        "garply",
    ]


@pytest.mark.parametrize("data_storage_version", ["2.0", "2.1"])
def test_categorical_nulls_to_pandas(tmp_path: Path, data_storage_version: str):
    values = ["a", "b", None, "a", "c", None]
    df = pd.DataFrame({"c": pd.Categorical(values, categories=["a", "b", "c"])})
    ds = lance.write_dataset(
        df, tmp_path, data_storage_version=data_storage_version, max_rows_per_file=4
    )

    table = ds.to_table()
    for chunk in table.column("c").chunks:
        assert chunk.dictionary.null_count == 0
    tm.assert_frame_equal(ds.to_pandas(), df)
    taken = ds.take([1, 2, 4]).to_pandas()["c"]
    assert taken.isna().tolist() == [False, True, False]
    assert taken.astype(object).tolist()[::2] == ["b", "c"]


@pytest.mark.slow
def test_io_buffer_size(tmp_path: Path):
    # These cases regress deadlock issues that happen when the
    # batch size was very large (in bytes) so that batches are
    # bigger than the I/O buffer size
    #
    # The test is slow (it needs to generate enough data to cover a variety
    # of cases) but it is essential to run if any changes are made to the
    # 2.0 scheduling priority / decoding strategy
    #
    # In this test we create 4 pages of data, 2 for each column.  We
    # then set the I/O buffer size to 5000 bytes so that we only read
    # 1 page at a time and set the batch size to 2M rows so that we
    # read in all 4 pages for a single batch.
    #
    # The scheduler will schedule in this order: C0P0, C1P0, C0P1, C1P1
    #
    # The deadlock would happen because the decoder was decoding in this
    # order: C0P0, C0P1, C1P0, C1P1.
    #
    # The decoder will wait for C0P1 but the scheduler will only have scheduled
    # C1P0 and so deadlock would happen.
    #
    # The fix was to change the decoder to decode in the same order as the
    # scheduler.
    base_dir = tmp_path / "dataset"

    def datagen():
        for i in range(2):
            yield pa.record_batch(
                [
                    pa.array(range(1024 * 1024), pa.uint64()),
                    pa.array(range(1024 * 1024), pa.uint64()),
                ],
                names=["a", "b"],
            )

    schema = pa.schema({"a": pa.uint64(), "b": pa.uint64()})

    dataset = lance.write_dataset(
        datagen(),
        base_dir,
        schema=schema,
        data_storage_version="stable",
        max_rows_per_file=2 * 1024 * 1024,
        mode="overwrite",
    )

    dataset.scanner(batch_size=2 * 1024 * 1024, io_buffer_size=5000).to_table()

    # This test is similar but the first column is a list column.  The I/O to grab
    # the list items will span multiple requests and it is important that all of
    # those requests share the priority of the parent list

    def datagen():
        for i in range(2):
            yield pa.record_batch(
                [
                    pa.array([[0]] * 1024 * 1024, pa.list_(pa.uint64())),
                    pa.array(range(1024 * 1024), pa.uint64()),
                ],
                names=["a", "b"],
            )

    schema = pa.schema({"a": pa.list_(pa.uint64()), "b": pa.uint64()})

    dataset = lance.write_dataset(
        datagen(),
        base_dir,
        schema=schema,
        data_storage_version="stable",
        max_rows_per_file=2 * 1024 * 1024,
        mode="overwrite",
    )

    dataset.scanner(batch_size=2 * 1024 * 1024, io_buffer_size=5000).to_table()

    # Another scenario.  Each list item is a page in itself and we have two list
    # columns

    def datagen():
        for i in range(16):
            yield pa.record_batch(
                [
                    pa.array([[0] * 5 * 1024 * 1024], pa.list_(pa.uint64())),
                    pa.array([[0] * 5 * 1024 * 1024], pa.list_(pa.uint64())),
                ],
                names=["a", "b"],
            )

    schema = pa.schema({"a": pa.list_(pa.uint64()), "b": pa.list_(pa.uint64())})

    dataset = lance.write_dataset(
        datagen(),
        base_dir,
        schema=schema,
        data_storage_version="stable",
        mode="overwrite",
    )

    dataset.scanner(batch_size=16, io_buffer_size=5000).to_table()

    # Same scenario as above except now it's a list<list<int>>

    def datagen():
        for i in range(16):
            yield pa.record_batch(
                [
                    pa.array(
                        [[[0] * 5 * 1024 * 1024]], pa.list_(pa.list_(pa.uint64()))
                    ),
                    pa.array(
                        [[[0] * 5 * 1024 * 1024]], pa.list_(pa.list_(pa.uint64()))
                    ),
                ],
                names=["a", "b"],
            )

    schema = pa.schema(
        {"a": pa.list_(pa.list_(pa.uint64())), "b": pa.list_(pa.list_(pa.uint64()))}
    )

    dataset = lance.write_dataset(
        datagen(),
        base_dir,
        schema=schema,
        data_storage_version="stable",
        mode="overwrite",
    )

    dataset.scanner(batch_size=16, io_buffer_size=5000).to_table()

    # Next we consider the case where the column is a struct column and we want to
    # make sure we don't decode too deeply into the struct child

    def datagen():
        for i in range(2):
            yield pa.record_batch(
                [
                    pa.array(
                        [{"foo": i} for i in range(1024 * 1024)],
                        pa.struct([pa.field("foo", pa.uint64())]),
                    ),
                    pa.array(range(1024 * 1024), pa.uint64()),
                ],
                names=["a", "b"],
            )

    schema = pa.schema(
        {"a": pa.struct([pa.field("foo", pa.uint64())]), "b": pa.uint64()}
    )

    dataset = lance.write_dataset(
        datagen(),
        base_dir,
        schema=schema,
        data_storage_version="stable",
        max_rows_per_file=2 * 1024 * 1024,
        mode="overwrite",
    )

    dataset.scanner(batch_size=2 * 1024 * 1024, io_buffer_size=5000).to_table()

    # This reproduces another issue we saw where there are a bunch of empty lists and
    # lance was calculating the page priority incorrectly.

    fsl_type = pa.list_(pa.uint64(), 32 * 1024 * 1024)
    list_type = pa.list_(fsl_type)

    def datagen():
        # Each item is 32
        values = pa.array(range(32 * 1024 * 1024 * 7), pa.uint64())
        fsls = pa.FixedSizeListArray.from_arrays(values, 32 * 1024 * 1024)
        # 3 items, 5 empties, 2 items
        offsets = pa.array([0, 1, 2, 3, 4, 4, 5, 6, 7], pa.int32())
        lists = pa.ListArray.from_arrays(offsets, fsls)

        values2 = pa.array(range(32 * 1024 * 1024 * 8), pa.uint64())
        fsls2 = pa.FixedSizeListArray.from_arrays(values2, 32 * 1024 * 1024)
        offsets2 = pa.array([0, 1, 2, 3, 4, 5, 6, 7, 8], pa.int32())
        lists2 = pa.ListArray.from_arrays(offsets2, fsls2)

        yield pa.record_batch(
            [
                lists,
                lists2,
            ],
            names=["a", "b"],
        )

    schema = pa.schema({"a": list_type, "b": list_type})

    dataset = lance.write_dataset(
        datagen(),
        base_dir,
        schema=schema,
        data_storage_version="stable",
        mode="overwrite",
    )

    dataset.scanner(batch_size=10, io_buffer_size=5000).to_table()

    # We need to make sure that different data files within a fragment are
    # given the same priority.  This is because we scan both files at the same
    # time in order.

    def datagen():
        for i in range(2):
            buf = pa.allocate_buffer(8 * 1024 * 1024)
            arr = pa.FixedSizeBinaryArray.from_buffers(
                pa.binary(1024 * 1024), 8, [None, buf]
            )
            yield pa.record_batch(
                [
                    arr,
                    pa.array(range(8), pa.uint64()),
                ],
                names=["a", "b"],
            )

    schema = pa.schema({"a": pa.binary(1024 * 1024), "b": pa.uint64()})

    dataset = lance.write_dataset(
        datagen(),
        base_dir,
        schema=schema,
        data_storage_version="stable",
        max_rows_per_file=2 * 1024 * 1024,
        mode="overwrite",
    )

    dataset.add_columns({"c": "b"})

    dataset.scanner(batch_size=1, io_buffer_size=5000).to_table()


def test_scan_no_columns(tmp_path: Path):
    base_dir = tmp_path / "dataset"
    df = pd.DataFrame({"a": range(100)})
    dataset = lance.write_dataset(df, base_dir)

    # columns=[] can be used to get just the row ids
    batches = dataset.scanner(columns=[], with_row_id=True).to_batches()

    expected_schema = pa.schema([pa.field("_rowid", pa.uint64())])
    for batch in batches:
        assert batch.schema == expected_schema

    # Can specify nothing at all to get empty batches (with correct counts)
    batches = list(dataset.scanner(columns=[], batch_size=10).to_batches())
    assert len(batches) == 10
    for batch in batches:
        assert batch.schema.names == []
        assert batch.num_rows == 10

    # also test with deleted data to make sure deleted ids not included
    dataset.delete("a = 5")
    num_rows = 0
    for batch in dataset.scanner(columns=[], with_row_id=True).to_batches():
        num_rows += batch.num_rows

    assert num_rows == 99


def test_scan_prefilter(tmp_path: Path):
    base_dir = tmp_path / "dataset"
    vecs = pa.array(
        [[1, 1], [2, 2], [3, 3], [4, 4], [5, 5], [6, 6]], type=pa.list_(pa.float32(), 2)
    )
    df = pa.Table.from_pydict(
        {
            "index": [1, 2, 3, 4, 5, 6],
            "type": ["a", "a", "a", "b", "b", "b"],
            "vecs": vecs,
        }
    )
    dataset = lance.write_dataset(df, base_dir)
    query = pa.array([1, 1], pa.float32())
    args = {
        "columns": ["index"],
        "filter": "type = 'b'",
        "nearest": {"column": "vecs", "q": pa.array(query), "k": 2, "use_index": False},
    }

    # With post-filter no results are returned because all
    # the closest results don't match the filter
    assert dataset.scanner(**args).to_table().num_rows == 0

    args["prefilter"] = True
    table = dataset.scanner(**args).to_table()

    expected = pa.Table.from_pydict({"index": [4, 5]})

    assert table.column("index") == expected.column("index")

    table = dataset.to_table(**args)
    assert table.column("index") == expected.column("index")

    table = pa.Table.from_batches(dataset.to_batches(**args))
    assert table.column("index") == expected.column("index")


def test_scan_count_rows(tmp_path: Path):
    base_dir = tmp_path / "dataset"
    df = pd.DataFrame({"a": range(42), "b": range(42)})
    dataset = lance.write_dataset(df, base_dir)

    assert dataset.scanner(columns=[], with_row_id=True).count_rows() == 42
    assert dataset.count_rows(filter="a < 10") == 10
    assert dataset.count_rows(filter=pa_ds.field("a") < 20) == 20


def test_with_row_offset(tmp_path: Path):
    base_dir = tmp_path / "dataset"
    df = pd.DataFrame({"a": range(100)})
    dataset = lance.write_dataset(df, base_dir, max_rows_per_file=25)

    tbl = dataset.scanner(columns=["_rowoffset"]).to_table()
    tbl = tbl.combine_chunks()
    assert tbl == pa.table({"_rowoffset": pa.array(range(100), pa.uint64())})


def test_system_columns(tmp_path: Path):
    base_dir = tmp_path / "dataset"
    df = pd.DataFrame({"a": range(100)})
    dataset = lance.write_dataset(df, base_dir, max_rows_per_file=25)

    # Projection order is respected when system columns are specified via projection
    tbl = dataset.scanner(columns=["_rowid", "_rowaddr", "_rowoffset"]).to_table()
    assert tbl.schema.names == ["_rowid", "_rowaddr", "_rowoffset"]
    tbl = dataset.scanner(columns=["_rowoffset", "_rowid", "_rowaddr"]).to_table()
    assert tbl.schema.names == ["_rowoffset", "_rowid", "_rowaddr"]

    # If specified using with_row_id or with_row_address, the system columns are
    # added to the end of the schema
    tbl = dataset.scanner(with_row_id=True).to_table()
    assert tbl.schema.names == ["a", "_rowid"]
    tbl = dataset.scanner(with_row_address=True).to_table()
    assert tbl.schema.names == ["a", "_rowaddr"]
    tbl = dataset.scanner(with_row_address=True, with_row_id=True).to_table()
    assert tbl.schema.names == ["a", "_rowid", "_rowaddr"]


def test_scoring_columns(tmp_path: Path):
    base_dir = tmp_path / "dataset"
    df = pa.table(
        {
            "vec": pa.array([[i, i] for i in range(100)], pa.list_(pa.float32(), 2)),
        }
    )
    dataset = lance.write_dataset(df, base_dir)

    nearest = {
        "column": "vec",
        "q": pa.array([1, 1], pa.float32()),
        "k": 10,
        "use_index": False,
    }

    # Common behavior, no projection means we add distance column at the end
    print(dataset.scanner(nearest=nearest).explain_plan())
    tbl = dataset.scanner(nearest=nearest).to_table()
    assert tbl.schema.names == ["vec", "_distance"]

    # If _rowid or _rowaddr specified via legacy means, they go after distance
    tbl = dataset.scanner(nearest=nearest, with_row_id=True).to_table()
    assert tbl.schema.names == ["vec", "_distance", "_rowid"]

    tbl = dataset.scanner(nearest=nearest, with_row_address=True).to_table()
    assert tbl.schema.names == ["vec", "_distance", "_rowaddr"]

    tbl = dataset.scanner(
        nearest=nearest, with_row_address=True, with_row_id=True
    ).to_table()
    assert tbl.schema.names == ["vec", "_distance", "_rowid", "_rowaddr"]

    # If _rowid or _rowaddr are specified via projection, they stay in the specified
    # order
    tbl = dataset.scanner(
        columns=["_rowid", "vec"], nearest=nearest, disable_scoring_autoprojection=False
    ).to_table()
    assert tbl.schema.names == ["_rowid", "vec", "_distance"]
    tbl = dataset.scanner(
        columns=["vec", "_rowaddr"],
        nearest=nearest,
        disable_scoring_autoprojection=False,
    ).to_table()
    assert tbl.schema.names == ["vec", "_rowaddr", "_distance"]

    # Legacy behavior
    # Even though projection happens, the distance column is still added to the end
    tbl = dataset.scanner(
        columns=["vec"], nearest=nearest, disable_scoring_autoprojection=False
    ).to_table()
    assert tbl.schema.names == ["vec", "_distance"]

    # If we disable scoring autoprojection, the distance column is not added
    tbl = dataset.scanner(
        columns=["vec"], nearest=nearest, disable_scoring_autoprojection=True
    ).to_table()
    assert tbl.schema.names == ["vec"]


def test_scanner_schemas(tmp_path: Path):
    base_dir = tmp_path / "dataset"
    df = pd.DataFrame({"a": range(50), "s": [f"s-{i}" for i in range(50)]})

    dataset = lance.write_dataset(df, base_dir)

    scanner = dataset.scanner(columns=["a"])
    assert scanner.dataset_schema == dataset.schema
    assert scanner.projected_schema == pa.schema([pa.field("a", pa.int64())])


@pytest.mark.parametrize(
    "projection", ["empty", "id", "row_address", "computed_row_address"]
)
def test_scan_batches_tags_ordered_filtered_runs(tmp_path, projection):
    ds = lance.write_dataset(
        pa.table({"id": [0, 4, 7, 1, 5, 6, 2, 3, 8]}),
        tmp_path / "ds",
        max_rows_per_file=3,
    )
    options = {
        "filter": "id < 7 AND id != 3",
        "order_by": ["id"],
        "batch_size": 8,
        "strict_batch_size": True,
    }
    reference = ds.scanner(columns=["id"], with_row_address=True, **options).to_table()
    if projection == "computed_row_address":
        columns = {"_rowaddr": "id + 100", "_lance_fragment_id": "id", "id": "id"}
    else:
        columns = [] if projection == "empty" else ["id"]
    scanner = ds.scanner(
        columns=columns, with_row_address=projection == "row_address", **options
    )
    expected = scanner.to_table()
    assert [batch.num_rows for batch in expected.to_batches()] == [6]
    expected_fragment_ids = [
        row_address >> 32 for row_address in reference["_rowaddr"].to_pylist()
    ]

    ds.delete("id IN (0, 4, 7)")

    tagged = list(scanner.scan_batches())
    assert all(isinstance(item, pa_ds.TaggedRecordBatch) for item in tagged)
    assert [item.fragment.fragment_id for item in tagged] == [0, 1, 2, 0, 1]
    assert [
        item.fragment.fragment_id
        for item in tagged
        for _ in range(item.record_batch.num_rows)
    ] == expected_fragment_ids
    assert [item.fragment.count_rows() for item in tagged] == [3] * 5
    actual = pa.Table.from_batches([item.record_batch for item in tagged])
    assert actual.equals(expected, check_metadata=True)
    assert scanner.to_table().equals(expected, check_metadata=True)


@pytest.mark.parametrize("delete", ["id = 0", "id < 2"], ids=["partial", "full"])
def test_scan_batches_tags_explicit_fragment(tmp_path, delete):
    ds = lance.write_dataset(
        pa.table({"id": [0, 1, 2, 3]}), tmp_path / "ds", max_rows_per_file=2
    )
    original_fragment = ds.get_fragments()[0]
    ds.delete(delete)

    scanner = ds.scanner(fragments=[original_fragment])
    expected = scanner.to_table()
    assert expected["id"].to_pylist() == [0, 1]
    tagged = list(scanner.scan_batches())
    assert pa.Table.from_batches([item.record_batch for item in tagged]) == expected
    assert all(item.fragment.to_table() == expected for item in tagged)


@pytest.mark.parametrize("original_first", [False, True], ids=["current", "original"])
def test_scan_batches_rejects_conflicting_fragment_ids(tmp_path, original_first):
    ds = lance.write_dataset(pa.table({"id": [0, 1]}), tmp_path / "ds")
    original = ds.get_fragments()[0]
    ds.delete("id = 0")
    current = ds.get_fragments()[0]
    fragments = [original, current] if original_first else [current, original]
    scanner = ds.scanner(fragments=fragments)

    with mock.patch.object(
        type(scanner._scanner),
        "to_pyarrow",
        side_effect=AssertionError("opened reader"),
    ):
        with pytest.raises(
            ValueError, match="conflicting fragment descriptors for ID 0"
        ):
            next(scanner.scan_batches())


def test_scan_batches_accepts_matching_fragment_ids(tmp_path):
    ds = lance.write_dataset(pa.table({"id": [0, 1]}), tmp_path / "ds")
    first = ds.get_fragments()[0]
    second = ds.get_fragments()[0]
    scanner = ds.scanner(fragments=[first, second])

    expected = scanner.to_table()
    tagged = list(scanner.scan_batches())
    assert pa.Table.from_batches([item.record_batch for item in tagged]) == expected
    assert all(item.fragment.to_table() == first.to_table() for item in tagged)


@pytest.mark.parametrize("stable_row_ids", [False, True], ids=["physical", "stable"])
@pytest.mark.parametrize("with_row_address", [False, True], ids=["rowid", "rowaddr"])
def test_scan_batches_tags_deleted_rows(tmp_path, stable_row_ids, with_row_address):
    ds = lance.write_dataset(
        pa.table({"id": [0, 3, 1, 4, 2, 5]}),
        tmp_path / "ds",
        max_rows_per_file=2,
        enable_stable_row_ids=stable_row_ids,
    )
    ds.delete("id IN (1, 2)")
    scanner = ds.scanner(
        columns=["id"],
        with_row_id=True,
        with_row_address=with_row_address,
        include_deleted_rows=True,
        filter="id < 5",
        order_by=["id"],
        strict_batch_size=True,
        batch_size=8,
    )
    expected = scanner.to_table()
    assert expected["id"].to_pylist() == [0, 1, 2, 3, 4]
    assert expected["_rowid"].null_count == 2
    if with_row_address:
        assert expected["_rowaddr"].null_count == 2
    tagged = list(scanner.scan_batches())
    assert pa.Table.from_batches([item.record_batch for item in tagged]) == expected
    assert [
        item.fragment.fragment_id
        for item in tagged
        for _ in range(item.record_batch.num_rows)
    ] == [0, 1, 2, 0, 1]


def test_scan_batches_tags_legacy_deleted_rows(tmp_path):
    fixture = Path(__file__).resolve().parents[3] / "test_data/v0.7.5/with_deletions"
    ds = lance.dataset(shutil.copytree(fixture, tmp_path / "ds"))
    scanner = ds.scanner(
        with_row_id=True,
        with_row_address=True,
        include_deleted_rows=True,
        order_by=["x"],
    )
    expected = scanner.to_table()
    assert expected["x"].to_pylist() == list(range(100))
    assert expected["_rowaddr"].null_count == 10
    tagged = list(scanner.scan_batches())
    assert pa.Table.from_batches([item.record_batch for item in tagged]) == expected
    assert {item.fragment.fragment_id for item in tagged} == {0}


def test_scan_batches_empty(tmp_path):
    ds = lance.write_dataset(
        pa.table({"id": [1, 2]}), tmp_path / "ds", max_rows_per_file=1
    )
    assert list(ds.scanner(filter="id < 0").scan_batches()) == []


def test_scan_batches_rejects_aggregate(tmp_path):
    from datafusion import SessionContext
    from datafusion.substrait import Producer

    table = pa.table({"id": [1, 2]})
    ds = lance.write_dataset(table, tmp_path / "ds", max_rows_per_file=1)
    ctx = SessionContext()
    ctx.register_record_batches("source", [table.to_batches()])
    plan = ctx.sql("SELECT COUNT(*) FROM source").logical_plan()
    aggregate = Producer.to_substrait_plan(plan.inputs()[0], ctx).encode()
    scanner = ScannerBuilder(ds).substrait_aggregate(aggregate).to_scanner()

    assert scanner.to_table().column(0).to_pylist() == [2]
    with pytest.raises(NotImplementedError, match="cannot tag aggregate results"):
        next(scanner.scan_batches())


@pytest.mark.parametrize("outcome", ["exhausted", "closed", "error"])
def test_scan_batches_closes_reader(tmp_path, monkeypatch, outcome):
    ds = lance.write_dataset(
        pa.table({"id": [1, 2]}), tmp_path / "ds", max_rows_per_file=1
    )
    scanner = ds.scanner(batch_size=1)
    native_type = type(scanner._scanner)
    original_to_pyarrow = native_type.to_pyarrow
    reader = None

    class TrackingReader:
        def __init__(self, inner):
            self.inner = inner
            self.schema = inner.schema
            self.batches_read = 0
            self.closed = False

        def __iter__(self):
            for batch in self.inner:
                self.batches_read += 1
                yield batch
                if outcome == "error":
                    raise pa.ArrowInvalid("simulated read failure")

        def close(self):
            self.closed = True
            self.inner.close()

    def open_reader(native):
        nonlocal reader
        reader = TrackingReader(original_to_pyarrow(native))
        return reader

    monkeypatch.setattr(native_type, "to_pyarrow", open_reader)
    batches = scanner.scan_batches()
    assert reader is None
    assert next(batches).record_batch["id"].to_pylist() == [1]
    assert reader.batches_read == 1
    assert not reader.closed

    if outcome == "error":
        with pytest.raises(pa.ArrowInvalid, match="simulated read failure"):
            next(batches)
    elif outcome == "closed":
        batches.close()
        assert reader.batches_read == 1
    else:
        assert [item.record_batch["id"].to_pylist() for item in batches] == [[2]]
    assert reader.closed


def test_scan_deleted_rows(tmp_path: Path):
    base_dir = tmp_path / "dataset"
    df = pd.DataFrame({"a": range(100), "b": range(100)})
    ds = lance.write_dataset(df, base_dir, max_rows_per_file=25)
    ds.create_scalar_index("b", "BTREE")
    ds.delete("a < 30")

    assert ds.count_rows() == 70

    assert ds.scanner(with_row_id=True).to_table().num_rows == 70
    with_deleted = ds.scanner(with_row_id=True, include_deleted_rows=True).to_table()

    assert with_deleted.num_rows == 75

    assert with_deleted.slice(0, 5) == pa.table(
        {
            "a": range(25, 30),
            "b": range(25, 30),
            "_rowid": pa.array([None] * 5, pa.uint64()),
        }
    )

    assert (
        ds.scanner(with_row_id=True, include_deleted_rows=True, filter="a < 32")
        .to_table()
        .num_rows
        == 7
    )

    assert (
        ds.scanner(include_deleted_rows=True, with_row_id=True, filter="b < 30")
        .to_table()
        .num_rows
        == 5
    )

    with pytest.raises(ValueError, match="with_row_id is false"):
        ds.scanner(include_deleted_rows=True, filter="a < 30").to_table()


def test_custom_commit_lock(tmp_path: Path):
    called_lock = False
    called_release = False

    @contextlib.contextmanager
    def commit_lock(version: int):
        nonlocal called_lock
        nonlocal called_release
        called_lock = True
        assert version == 1
        yield
        called_release = True

    lance.write_dataset(
        pa.table({"a": range(100)}), tmp_path / "test1", commit_lock=commit_lock
    )
    assert called_lock
    assert called_release

    @contextlib.contextmanager
    def commit_lock(_version: int):
        try:
            yield
        finally:
            raise Exception("hello world!")

    with pytest.raises(Exception, match="hello world!"):
        lance.write_dataset(
            pa.table({"a": range(100)}), tmp_path / "test2", commit_lock=commit_lock
        )
    assert lance.dataset(tmp_path / "test2").count_rows() == 100

    # Import only after the generic error case to verify users need not import it first.
    commit_module = importlib.import_module("lance.commit")

    @contextlib.contextmanager
    def conflicting_lock(_version: int):
        raise commit_module.CommitConflictError()

    # Creating a dataset treats a conflict as another writer having created it first.
    with pytest.raises(OSError, match="Dataset already exists"):
        lance.write_dataset(
            pa.table({"a": range(100)}),
            tmp_path / "test3",
            commit_lock=conflicting_lock,
        )

    # On an existing dataset a conflict is retried, and the lock is called again.
    lock_calls = []

    @contextlib.contextmanager
    def contended_lock(version: int):
        lock_calls.append(version)
        if len(lock_calls) == 1:
            raise commit_module.CommitConflictError()
        yield

    dataset = lance.dataset(tmp_path / "test1", commit_lock=contended_lock)
    dataset.delete("a < 10")
    assert len(lock_calls) == 2
    assert dataset.count_rows() == 90


@pytest.mark.parametrize("manager_type", ["class", "generator"])
@pytest.mark.parametrize("exit_behavior", ["propagate", "suppress", "raise"])
def test_custom_commit_lock_failed_write(tmp_path, manager_type, exit_behavior):
    data = pa.table({"a": [1, 2]})
    lance.write_dataset(data, tmp_path, max_rows_per_file=1)
    manifest_path = tmp_path / "_versions" / f"{2**64 - 1 - 2:020}.manifest"
    lock = threading.Lock()
    exit_args = []
    leases = []

    class Lease:
        def __enter__(self):
            assert lock.acquire(blocking=False)
            # HEAD does not treat this directory as a manifest, but publishing
            # the manifest file fails. No timing or permission changes are needed.
            manifest_path.mkdir()

        def __exit__(self, exc_type, exc_value, traceback):
            exit_args.append((exc_type, exc_value, traceback))
            manifest_path.rmdir()
            lock.release()
            if exit_behavior == "raise":
                raise ValueError("lease cleanup failed")
            return exit_behavior == "suppress"

    @contextlib.contextmanager
    def generator_lease():
        with Lease():
            yield

    def commit_lock(version):
        assert version == 2
        lease = Lease() if manager_type == "class" else generator_lease()
        # Retain generators so garbage collection cannot hide a missing __exit__.
        leases.append(lease)
        return lease

    try:
        message = (
            "lease cleanup failed"
            if exit_behavior == "raise"
            else re.escape(manifest_path.name)
        )
        with pytest.raises(OSError, match=message):
            lance.write_dataset(
                pa.table({"a": [3]}), tmp_path, mode="append", commit_lock=commit_lock
            )

        assert len(exit_args) == 1
        exc_type, exc_value, traceback = exit_args[0]
        assert exc_type is OSError
        assert isinstance(exc_value, OSError)
        assert str(exc_value) == "commit failed"
        if manager_type == "class":
            assert traceback is None
        else:
            # Throwing into the generator adds its yield frame to the traceback.
            assert traceback is not None
        assert not lock.locked()
        assert not manifest_path.exists()
        dataset = lance.dataset(tmp_path)
        assert dataset.version == 1
        assert dataset.to_table() == data
    finally:
        if manager_type == "generator":
            for lease in leases:
                with contextlib.suppress(ValueError):
                    lease.gen.close()


@pytest.mark.parametrize("suppress", [False, True])
def test_custom_commit_lock_retries_after_conflict(tmp_path, suppress):
    lance.write_dataset(pa.table({"a": [1, 2]}), tmp_path, max_rows_per_file=1)
    lock = threading.Lock()
    attempted_versions = []
    outcomes = []
    leases = []

    @contextlib.contextmanager
    def lease(version):
        assert lock.acquire(blocking=False)
        attempted_versions.append(version)
        try:
            if version == 2:
                # A separate process avoids re-entering Lance's runtime or
                # blocking its only worker while waiting for the competing write.
                subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        textwrap.dedent("""
                            import sys
                            import lance
                            import pyarrow as pa

                            dataset = lance.write_dataset(
                                pa.table({"a": [3]}), sys.argv[1], mode="append"
                            )
                            assert dataset.version == 2
                        """),
                        str(tmp_path),
                    ],
                    check=True,
                    capture_output=True,
                    timeout=30,
                )
            try:
                yield
            except OSError as exc:
                outcomes.append((version, type(exc), str(exc)))
                if not suppress:
                    raise
            else:
                outcomes.append((version, None, None))
        finally:
            lock.release()

    def commit_lock(version):
        context = lease(version)
        leases.append(context)
        return context

    try:
        dataset = lance.dataset(tmp_path, commit_lock=commit_lock)
        dataset.merge_insert("a").when_not_matched_insert_all().execute(
            pa.table({"a": [4]})
        )

        assert attempted_versions == [2, 3]
        assert outcomes == [(2, OSError, "commit failed"), (3, None, None)]
        assert not lock.locked()
        assert dataset.version == 3
        actual = lance.dataset(tmp_path).to_table().sort_by("a")
        assert actual == pa.table({"a": [1, 2, 3, 4]})
    finally:
        for context in leases:
            context.gen.close()


def test_dataset_restore(tmp_path: Path):
    data = pa.table({"a": range(100)})
    dataset = lance.write_dataset(data, tmp_path)
    assert dataset.version == 1
    assert dataset.count_rows() == 100

    dataset.delete("a >= 50")
    assert dataset.count_rows() == 50
    assert dataset.version == 2

    dataset = lance.dataset(tmp_path, version=1)
    assert dataset.version == 1

    dataset.restore()
    assert dataset.version == 3
    assert dataset.count_rows() == 100


def test_dataset_restore_from(tmp_path: Path):
    from lance.commit import CommitConflictError

    lance.write_dataset(pa.table({"a": range(100)}), tmp_path)
    ds = lance.dataset(tmp_path)
    ds.delete("a >= 50")
    expected = ds.latest_version
    target = lance.dataset(tmp_path, version=1)
    # Another writer publishes after the caller observed `expected`.
    ds.delete("a >= 25")
    assert ds.latest_version == expected + 1

    with pytest.raises(CommitConflictError, match="latest version advanced") as e:
        target.restore_from(expected)
    assert e.value.retryable is True
    assert target.version == 1
    assert lance.dataset(tmp_path).version == expected + 1

    target.restore_from(expected_latest_version=expected + 1)
    assert target.version == expected + 2
    reopened = lance.dataset(tmp_path)
    assert reopened.version == expected + 2
    assert reopened.count_rows() == 100


def test_dataset_restore_commit_message(tmp_path: Path):
    lance.write_dataset(pa.table({"a": range(4)}), tmp_path)
    ds = lance.dataset(tmp_path)
    ds.delete("a >= 2")

    v1 = ds.checkout_version(1)
    v1.restore(commit_message="Revert delete")
    reopened = lance.dataset(tmp_path)
    assert reopened.count_rows() == 4
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Revert delete"
    }

    v2 = ds.checkout_version(2)
    v2.restore_from(expected_latest_version=3, commit_message="Fenced restore")
    reopened = lance.dataset(tmp_path)
    assert reopened.count_rows() == 2
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Fenced restore"
    }

    v1.restore()
    reopened = lance.dataset(tmp_path)
    assert reopened.read_transaction(reopened.version).transaction_properties == {}


def test_mixed_mode_overwrite(tmp_path: Path):
    data = pa.table({"a": range(100)})
    dataset = lance.write_dataset(data, tmp_path, data_storage_version="legacy")

    assert dataset.data_storage_version == "0.1"

    dataset = lance.write_dataset(data, tmp_path, mode="overwrite")

    assert dataset.data_storage_version == "0.1"


def test_roundtrip_reader(tmp_path: Path):
    # Can roundtrip a reader
    data = pa.table({"a": range(100)})
    dataset = lance.write_dataset(data, tmp_path / "test1")
    reader = dataset.to_batches()
    lance.write_dataset(reader, tmp_path / "test2", schema=dataset.schema)

    # Can roundtrip a whole dataset
    lance.write_dataset(dataset, tmp_path / "test3")


def test_metadata(tmp_path: Path):
    data = pa.table({"a": range(100)})
    data = data.replace_schema_metadata({"foo": pickle.dumps("foo")})
    with pytest.raises(ValueError):
        lance.write_dataset(data, tmp_path)

    data = data.replace_schema_metadata({"foo": base64.b64encode(pickle.dumps("foo"))})
    lance.write_dataset(data, tmp_path)


def test_default_scan_options(tmp_path: Path):
    data = pa.table({"a": range(100), "b": range(100)})
    dataset = lance.write_dataset(data, tmp_path)
    assert dataset.schema.names == ["a", "b"]

    dataset = lance.dataset(tmp_path)
    assert dataset.schema.names == ["a", "b"]

    dataset = lance.dataset(
        tmp_path,
        default_scan_options={
            "with_row_id": True,
        },
    )
    assert dataset.schema.names == ["a", "b", "_rowid"]

    dataset = lance.dataset(tmp_path, default_scan_options={"with_row_address": True})
    assert dataset.schema.names == ["a", "b", "_rowaddr"]


@pytest.mark.parametrize("selection_form", ["list", "iterator", "mapping"])
def test_default_scan_options_fragments(tmp_path: Path, selection_form: str):
    data = pa.table({"id": [0, 1, 2, 3]})
    dataset = lance.write_dataset(data, tmp_path, max_rows_per_file=2)
    first, second = dataset.get_fragments()
    selected = [second]
    if selection_form == "iterator":
        selected = iter(selected)
    elif selection_form == "mapping":
        selected = {second: "selected"}
    scoped = lance.dataset(tmp_path, default_scan_options={"fragments": selected})

    expected = dataset.scanner(fragments=[second]).to_table()
    assert expected == data.slice(2)
    assert scoped.schema == expected.schema
    assert scoped.to_table() == expected
    assert scoped.to_table() == expected
    assert scoped.scanner(fragments=[first]).to_table() == data.slice(0, 2)
    assert scoped.scanner(fragments=[]).to_table() == data.slice(0, 0)


@pytest.mark.parametrize("fragments", [None, [], {}], ids=["none", "empty", "mapping"])
def test_default_scan_options_empty_fragments(tmp_path: Path, fragments):
    data = pa.table({"id": [0, 1]})
    dataset = lance.write_dataset(data, tmp_path, max_rows_per_file=1)
    scoped = lance.dataset(tmp_path, default_scan_options={"fragments": fragments})
    assert scoped.to_table() == dataset.scanner(fragments=fragments).to_table()


@pytest.mark.parametrize(
    ("selection_form", "clone_options"),
    [
        pytest.param("string", None, id="string"),
        pytest.param("uuid", None, id="uuid"),
        pytest.param("iterator", None, id="iterator"),
        pytest.param("mapping", None, id="mapping"),
        pytest.param("iterator", {}, id="native-clone"),
        pytest.param("iterator", {"block_size": 4096}, id="reconfigured-clone"),
    ],
)
def test_default_scan_options_index_segments(
    tmp_path: Path, selection_form: str, clone_options
):
    data = pa.table(
        {
            "id": range(6),
            "vector": pa.array(
                [[float(i), 0.0] for i in range(6)], type=pa.list_(pa.float32(), 2)
            ),
        }
    )
    dataset = lance.write_dataset(data.slice(0, 4), tmp_path, max_rows_per_file=2)
    dataset = dataset.create_index(
        "vector",
        "IVF_FLAT",
        num_partitions=1,
        ivf_centroids=np.zeros((1, 2), dtype=np.float32),
    )
    segment = dataset.describe_indices()[0].segments[0].uuid
    dataset = lance.write_dataset(data.slice(4), dataset, mode="append")
    nearest = {"column": "vector", "q": [5.0, 0.0], "k": 3}
    assert dataset.scanner(nearest=nearest).to_table()["id"].to_pylist() == [5, 4, 3]
    expected = dataset.scanner(nearest=nearest, index_segments=[segment]).to_table()
    expected_ids = [3, 2, 1]
    ids = expected["id"].to_pylist()
    assert len(set(ids) & set(expected_ids)) / len(expected_ids) == 1.0
    assert ids == expected_ids

    selected = [str(segment)]
    if selection_form == "uuid":
        selected = [uuid.UUID(str(segment))]
    elif selection_form == "iterator":
        selected = iter(selected)
    elif selection_form == "mapping":
        selected = {str(segment): "selected"}
    options = {"nearest": nearest, "index_segments": selected}
    if clone_options is None:
        scoped = lance.dataset(tmp_path, default_scan_options=options)
    else:
        scoped = dataset.shallow_clone(
            tmp_path / "clone",
            reference=(None, None),
            default_scan_options=options,
            **clone_options,
        )
    assert scoped.schema == expected.schema
    assert scoped.to_table() == expected
    assert scoped.to_table() == expected
    assert scoped.scanner(index_segments=None).to_table() == expected


@pytest.mark.parametrize(
    "segments",
    [str(uuid.UUID(int=0)), uuid.UUID(int=0), [123]],
    ids=["bare-string", "bare-uuid", "invalid-element"],
)
def test_default_scan_options_invalid_index_segments(tmp_path: Path, segments):
    lance.write_dataset(pa.table({"id": [0]}), tmp_path)
    with pytest.raises(TypeError, match="index_segments must be an iterable"):
        lance.dataset(tmp_path, default_scan_options={"index_segments": segments})


def test_shallow_clone_with_failing_default_scope(tmp_path: Path):
    dataset = lance.write_dataset(pa.table({"id": [0]}), tmp_path / "source")
    target = tmp_path / "clone"

    def failing_segments():
        yield str(uuid.UUID(int=0))
        raise RuntimeError("selection interrupted")

    with pytest.raises(RuntimeError, match="selection interrupted"):
        dataset.shallow_clone(
            target,
            reference=(None, None),
            default_scan_options={"index_segments": failing_segments()},
        )
    assert not target.exists()


@pytest.mark.parametrize("option", ["full_text_query", "full_text_search"])
@pytest.mark.parametrize(
    "query",
    [
        pytest.param("apple", id="string"),
        pytest.param({"query": "apple", "columns": ["text"]}, id="dictionary"),
        pytest.param(lance.query.MatchQuery("apple", column="text"), id="object"),
    ],
)
def test_default_scan_options_full_text_query(tmp_path: Path, option: str, query):
    data = pa.table({"id": [0, 1, 2, 3], "text": [None, "pear", "", "apple"]})
    dataset = lance.write_dataset(data, tmp_path, max_rows_per_file=2)
    dataset.create_scalar_index("text", "INVERTED")
    expected = dataset.scanner(full_text_query=query).to_table()
    assert expected["id"].to_pylist() == [3]

    searched = lance.dataset(tmp_path, default_scan_options={option: query})
    assert searched.to_table() == expected
    assert searched.scanner(full_text_query="pear").to_table()["id"].to_pylist() == [1]


@pytest.mark.parametrize("query", [pytest.param(["apple"], id="list"), 42])
def test_scanner_rejects_invalid_full_text_query(tmp_path: Path, query):
    data = pa.table({"text": ["apple", "pear"]})
    dataset = lance.write_dataset(data, tmp_path, max_rows_per_file=1)

    with pytest.raises(TypeError, match=f"full_text_query.*{type(query).__name__}"):
        dataset.scanner(full_text_query=query)


def test_default_scan_options_full_text_query_none(tmp_path: Path):
    data = pa.table({"text": ["apple", "pear"]})
    lance.write_dataset(data, tmp_path, max_rows_per_file=1)
    dataset = lance.dataset(tmp_path, default_scan_options={"full_text_query": None})
    assert dataset.to_table() == data


def test_default_scan_options_unknown(tmp_path: Path):
    lance.write_dataset(pa.table({"id": [0]}), tmp_path)
    dataset = lance.dataset(tmp_path, default_scan_options={"unknown_option": True})
    with pytest.raises(ValueError, match="Unknown option unknown_option"):
        dataset.scanner()


def test_inline_deletions_conflict_after_delete(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"id": range(8)}), tmp_path, max_rows_per_file=4)
    ds.delete("id in (0, 4)")
    ds.update_config({"lance.deletions.inline_max_bytes": "4096"})
    stale = lance.dataset(tmp_path)
    ds.delete("id = 1")

    with pytest.raises(CommitConflictError) as exc_info:
        stale.optimize.inline_deletions()
    assert exc_info.value.retryable is True

    stale.checkout_latest()
    assert stale.optimize.inline_deletions() == 1


def test_inline_deletions(tmp_path: Path):
    import json

    ds = lance.write_dataset(pa.table({"a": range(40)}), tmp_path, max_rows_per_file=10)
    ds.delete("a in (3, 17, 18, 39)")
    deletion_files = [f.metadata.deletion_file for f in ds.get_fragments()]
    assert sum(f is not None for f in deletion_files) == 3
    assert all(f is None or f.inline is None for f in deletion_files)

    with pytest.raises(OSError, match="lance.deletions.inline_max_bytes"):
        ds.optimize.inline_deletions()
    ds.update_config({"lance.deletions.inline_max_bytes": "4096"})
    assert ds.optimize.inline_deletions() == 3
    assert ds.optimize.inline_deletions() == 0

    reopened = lance.dataset(tmp_path)
    assert reopened.count_rows() == 36
    assert sorted(reopened.to_table()["a"].to_pylist()) == [
        v for v in range(40) if v not in (3, 17, 18, 39)
    ]
    for fragment in reopened.get_fragments():
        deletion_file = fragment.metadata.deletion_file
        if deletion_file is not None:
            assert deletion_file.inline is not None
            assert deletion_file.file_type == "bitmap"
            assert deletion_file.path(fragment.fragment_id) is None
            assert fragment.deletion_file() is None
            assert "_deletions/" not in repr(fragment)
            # Round-tripping the metadata through JSON keeps the vector.
            round_trip = lance.fragment.FragmentMetadata.from_json(
                json.dumps(fragment.metadata.to_json())
            )
            assert round_trip.deletion_file.inline == deletion_file.inline

    # Later deletes stay inline as well.
    reopened.delete("a = 0")
    assert reopened.get_fragments()[0].metadata.deletion_file.inline is not None
    assert reopened.count_rows() == 35


def test_scan_with_row_ids(tmp_path: Path):
    """Test expose physical row ids in the scanner."""
    data = pa.table({"a": range(1000)})
    ds = lance.write_dataset(data, tmp_path, max_rows_per_file=250)

    tbl = ds.scanner(filter="a % 10 == 0 AND a < 500", with_row_id=True).to_table()
    assert "_rowid" in tbl.column_names
    row_ids = tbl["_rowid"].to_pylist()
    assert row_ids == list(range(0, 250, 10)) + list(range(2**32, 2**32 + 250, 10))

    tbl2 = ds.take_row_ids(row_ids)
    assert tbl2["a"] == tbl["a"]


@pytest.mark.parametrize("enable_stable_row_ids", [False, True])
@pytest.mark.parametrize("method", ["take_row_ids", "_take_rows"])
def test_take_rows_ignore_deletions(tmp_path: Path, method, enable_stable_row_ids):
    data = pa.table({"a": range(8)})
    # One fragment, so row IDs and physical addresses are both 0..7.
    ds = lance.write_dataset(
        data, tmp_path, enable_stable_row_ids=enable_stable_row_ids
    )
    ds.delete("a in (1, 7)")
    take_rows = getattr(ds, method)

    assert take_rows([0, 1, 7, 4])["a"].to_pylist() == [0, 4]
    # Deleted rows come back with their stored values; no deletion file is read.
    for kwargs in ({}, {"missing_row_policy": "ignore"}):
        rows = take_rows([0, 1, 7, 4], ignore_deletions=True, **kwargs)
        assert rows["a"].to_pylist() == [0, 1, 7, 4]
    with pytest.raises(ValueError, match="cannot be combined with ignore_deletions"):
        take_rows([0, 4], ignore_deletions=True, missing_row_policy="error")
    with pytest.raises(ValueError, match="must be one of 'ignore' or 'error'"):
        take_rows([0, 4], missing_row_policy="strict")
    with pytest.raises(TypeError):
        take_rows([0, 4], missing_row_policy=np.array("ignore"))

    # Rust validates the policy, whatever it compares equal to in Python.
    class ErrorPolicy(str):
        def __ne__(self, other):
            return False

    if enable_stable_row_ids:
        missing = r"2 of 4 requested row IDs are deleted or unknown; "
        missing += r"first missing: \[1, 7\]"
    else:
        missing = "take returned 2 of 4 requested rows; the others are deleted"
    for policy in ("error", ErrorPolicy("error")):
        with pytest.raises(ValueError, match=missing):
            take_rows([0, 1, 7, 4], missing_row_policy=policy)
    if not enable_stable_row_ids:
        # An output with one row per address keeps the default's error.
        with pytest.raises(OSError) as default:
            take_rows([0, 1, 7, 4], columns=["_rowoffset"])
        with pytest.raises(ValueError) as strict:
            take_rows([0, 1, 7, 4], columns=["_rowoffset"], missing_row_policy="error")
        assert str(strict.value) == str(default.value)

    # An offset past the fragment, a missing fragment, and an ID of at least 2**63.
    for unknown in (8, 1 << 32, 1 << 63):
        if enable_stable_row_ids:
            assert take_rows([0, unknown])["a"].to_pylist() == [0]
            missing = r"1 of 2 requested row IDs are deleted or unknown; "
            missing += rf"first missing: \[{unknown}\]"
        else:
            with pytest.raises(OSError):
                take_rows([0, unknown])
            missing = None
        with pytest.raises(ValueError, match=missing):
            take_rows([0, unknown], missing_row_policy="error")


@pytest.mark.cuda
def test_random_dataset_recall_accelerated(tmp_path: Path):
    dims = 32
    schema = pa.schema([pa.field("a", pa.list_(pa.float32(), dims), False)])
    values = pc.random(512 * dims).cast("float32")
    table = pa.Table.from_pydict(
        {"a": pa.FixedSizeListArray.from_arrays(values, dims)}, schema=schema
    )

    base_dir = tmp_path / "test"

    dataset = lance.write_dataset(table, base_dir)

    from lance.dependencies import torch

    # create index and assert no rows are uncounted
    dataset.create_index(
        "a",
        "IVF_PQ",
        num_partitions=2,
        num_sub_vectors=32,
        accelerator=torch.device("cpu"),
    )
    validate_vector_index(dataset, "a", pass_threshold=0.5)


@pytest.mark.cuda
def test_random_dataset_recall_accelerated_one_pass(tmp_path: Path):
    dims = 32
    schema = pa.schema([pa.field("a", pa.list_(pa.float32(), dims), False)])
    values = pc.random(512 * dims).cast("float32")
    table = pa.Table.from_pydict(
        {"a": pa.FixedSizeListArray.from_arrays(values, dims)}, schema=schema
    )

    base_dir = tmp_path / "test"

    dataset = lance.write_dataset(table, base_dir)

    from lance.dependencies import torch

    # create index and assert no rows are uncounted
    dataset.create_index(
        "a",
        "IVF_PQ",
        num_partitions=2,
        num_sub_vectors=32,
        accelerator=torch.device("cpu"),
        one_pass_ivfpq=True,
    )
    validate_vector_index(dataset, "a", pass_threshold=0.5)


@pytest.mark.cuda
def test_count_index_rows_accelerated(tmp_path: Path):
    dims = 32
    schema = pa.schema([pa.field("a", pa.list_(pa.float32(), dims), False)])
    values = pc.random(512 * dims).cast("float32")
    table = pa.Table.from_pydict(
        {"a": pa.FixedSizeListArray.from_arrays(values, dims)}, schema=schema
    )

    base_dir = tmp_path / "test"

    dataset = lance.write_dataset(table, base_dir)

    # assert we return None for index name that doesn't exist
    index_name = "a_idx"
    with pytest.raises(KeyError):
        dataset.stats.index_stats(index_name)["num_unindexed_rows"]
    with pytest.raises(KeyError):
        dataset.stats.index_stats(index_name)["num_indexed_rows"]

    from lance.dependencies import torch

    # create index and assert no rows are uncounted
    dataset.create_index(
        "a",
        "IVF_PQ",
        name=index_name,
        num_partitions=2,
        num_sub_vectors=1,
        accelerator=torch.device("cpu"),
    )
    assert dataset.stats.index_stats(index_name)["num_unindexed_rows"] == 0
    assert dataset.stats.index_stats(index_name)["num_indexed_rows"] == 512

    # append some data
    new_table = pa.Table.from_pydict(
        {"a": [[float(i) for i in range(32)] for _ in range(512)]}, schema=schema
    )
    dataset = lance.write_dataset(new_table, base_dir, mode="append")

    # assert rows added since index was created are uncounted
    assert dataset.stats.index_stats(index_name)["num_unindexed_rows"] == 512
    assert dataset.stats.index_stats(index_name)["num_indexed_rows"] == 512


@pytest.mark.cuda
def test_count_index_rows_accelerated_one_pass(tmp_path: Path):
    dims = 32
    schema = pa.schema([pa.field("a", pa.list_(pa.float32(), dims), False)])
    values = pc.random(512 * dims).cast("float32")
    table = pa.Table.from_pydict(
        {"a": pa.FixedSizeListArray.from_arrays(values, dims)}, schema=schema
    )

    base_dir = tmp_path / "test"

    dataset = lance.write_dataset(table, base_dir)

    # assert we return None for index name that doesn't exist
    index_name = "a_idx"
    with pytest.raises(KeyError):
        dataset.stats.index_stats(index_name)["num_unindexed_rows"]
    with pytest.raises(KeyError):
        dataset.stats.index_stats(index_name)["num_indexed_rows"]

    from lance.dependencies import torch

    # create index and assert no rows are uncounted
    dataset.create_index(
        "a",
        "IVF_PQ",
        name=index_name,
        num_partitions=2,
        num_sub_vectors=1,
        accelerator=torch.device("cpu"),
        one_pass_ivfpq=True,
    )
    assert dataset.stats.index_stats(index_name)["num_unindexed_rows"] == 0
    assert dataset.stats.index_stats(index_name)["num_indexed_rows"] == 512

    # append some data
    new_table = pa.Table.from_pydict(
        {"a": [[float(i) for i in range(32)] for _ in range(512)]}, schema=schema
    )
    dataset = lance.write_dataset(new_table, base_dir, mode="append")

    # assert rows added since index was created are uncounted
    assert dataset.stats.index_stats(index_name)["num_unindexed_rows"] == 512
    assert dataset.stats.index_stats(index_name)["num_indexed_rows"] == 512


def test_count_index_rows(tmp_path: Path):
    dims = 32
    schema = pa.schema([pa.field("a", pa.list_(pa.float32(), dims), False)])
    values = pc.random(512 * dims).cast("float32")
    table = pa.Table.from_pydict(
        {"a": pa.FixedSizeListArray.from_arrays(values, dims)}, schema=schema
    )

    base_dir = tmp_path / "test"

    dataset = lance.write_dataset(table, base_dir)

    # assert we return None for index name that doesn't exist
    index_name = "a_idx"
    with pytest.raises(KeyError):
        dataset.stats.index_stats(index_name)["num_unindexed_rows"]
    with pytest.raises(KeyError):
        dataset.stats.index_stats(index_name)["num_indexed_rows"]

    # create index and assert no rows are uncounted
    dataset.create_index(
        "a", "IVF_PQ", name=index_name, num_partitions=2, num_sub_vectors=1
    )
    assert dataset.stats.index_stats(index_name)["num_unindexed_rows"] == 0
    assert dataset.stats.index_stats(index_name)["num_indexed_rows"] == 512

    # append some data
    new_table = pa.Table.from_pydict(
        {"a": [[float(i) for i in range(32)] for _ in range(512)]}, schema=schema
    )
    dataset = lance.write_dataset(new_table, base_dir, mode="append")

    # assert rows added since index was created are uncounted
    assert dataset.stats.index_stats(index_name)["num_unindexed_rows"] == 512
    assert dataset.stats.index_stats(index_name)["num_indexed_rows"] == 512


@pytest.mark.parametrize(
    "num_rows",
    [
        pytest.param(10, id="exact_multiple"),
        pytest.param(7, id="last_file_under_limit"),
    ],
)
def test_dataset_progress(tmp_path: Path, num_rows: int):
    data = pa.table({"a": range(num_rows)})
    progress = ProgressForTest()
    ds = lance.write_dataset(data, tmp_path, max_rows_per_file=5, progress=progress)
    assert len(ds.get_fragments()) == 2
    assert progress.begin_called == 2
    assert progress.complete_called == 2


@pytest.mark.parametrize("mode", ["append", "overwrite"])
def test_reader_during_failed_streamed_write(tmp_path, mode):
    from concurrent.futures import ThreadPoolExecutor

    seed = pa.table({"id": [0, 1], "payload": ["zero", None]})
    incoming = pa.table({"id": [2, 3, 4, 5], "payload": ["two", None, "four", "five"]})
    base = lance.write_dataset(seed, tmp_path)
    closed = threading.Event()
    resume = threading.Event()

    class PauseAfterFile(ProgressForTest):
        def complete(self, fragment):
            super().complete(fragment)
            if self.complete_called == 1:
                assert fragment.physical_rows == 1
                assert (tmp_path / "data" / fragment.files[0].path).is_file()
                closed.set()
                assert resume.wait(timeout=10), "reader did not release the writer"

    def batches():
        yield from incoming.to_batches(max_chunksize=1)
        assert resume.wait(timeout=15), "reader did not release the failing source"
        raise ValueError("input failed after a complete file")

    reader = pa.RecordBatchReader.from_batches(incoming.schema, batches())
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(
            lance.write_dataset,
            reader,
            tmp_path,
            mode=mode,
            max_rows_per_file=1,
            progress=PauseAfterFile(),
        )
        try:
            assert closed.wait(timeout=10), "writer did not finish its first file"
            during = lance.dataset(tmp_path, session=lance.Session())
            assert during.version == base.version
            assert during.to_table() == seed
        finally:
            resume.set()
        with pytest.raises(OSError, match="input failed after a complete file"):
            pending.result(timeout=10)

    after = lance.dataset(tmp_path, session=lance.Session())
    assert after.version == base.version
    assert after.to_table() == during.to_table() == seed
    lance.write_dataset(incoming, tmp_path, mode=mode, max_rows_per_file=1)
    latest = lance.dataset(tmp_path, session=lance.Session())
    assert latest.version == base.version + 1
    expected = pa.concat_tables([seed, incoming]) if mode == "append" else incoming
    assert latest.to_table() == expected
    assert during.to_table() == seed


def test_empty_scanner_remains_empty_after_refill(tmp_path):
    seed = pa.table({"id": [7]})
    writer = lance.write_dataset(seed, tmp_path)
    writer.delete("true")
    empty = lance.dataset(tmp_path, session=lance.Session())
    scanner = empty.scanner()
    new = pa.table({"id": [42]})
    writer.insert(new)
    assert scanner.to_table().equals(seed.slice(0, 0), check_metadata=True)
    latest = lance.dataset(tmp_path, session=lance.Session())
    assert latest.version == empty.version + 1
    assert latest.to_table() == new


_HISTORY_WRITES = ("append", "update", "delete", "overwrite", "restore")
_HISTORY_DRAIN_ORDERS = ("oldest-first", "newest-first")


def _history_table(rows):
    return pa.table({"id": list(rows), "value": list(rows.values())})


@pytest.fixture(scope="module")
def reader_history_seed(tmp_path_factory):
    path = tmp_path_factory.mktemp("reader-seed")
    original = {0: 0, 1: 10, 2: 20}
    seed = lance.write_dataset(_history_table(original), path, max_rows_per_file=2)
    restore_version = seed.version
    seed.insert(_history_table({3: 30}))
    return path, restore_version, original


@pytest.fixture(scope="module")
def reader_version_history(tmp_path_factory, request, reader_history_seed):
    seed_path, restore_version, original = reader_history_seed
    path = tmp_path_factory.mktemp("reader-history") / "dataset"
    shutil.copytree(seed_path, path)
    writer = lance.dataset(path)
    expected = {**original, 3: 30}
    history = {
        restore_version: _history_table(original),
        writer.version: _history_table(expected),
    }
    # Share the commits across drain orders. Each order has its own session,
    # parent handle and Arrow streams, all bound before the relevant commit.
    readers = {
        order: lance.dataset(path, session=lance.Session())
        for order in _HISTORY_DRAIN_ORDERS
    }
    pending = {order: [] for order in readers}

    for step, operation in enumerate(request.param, start=1):
        before = writer.version
        for order, reader in readers.items():
            bound = reader.checkout_version(before) if step == 2 else reader
            assert bound.version == before
            batches = bound.scanner(batch_size=step, scan_in_order=True).to_reader()
            first = batches.read_next_batch()
            assert 0 < first.num_rows < len(expected)
            pending[order].append((bound.version, first, batches))
        existing = min(expected)
        new_key = 10 * step
        if operation == "append":
            writer.insert(_history_table({new_key: new_key * 10}))
            expected = {**expected, new_key: new_key * 10}
        elif operation == "update":
            writer.update({"value": "value + 1"}, where=f"id = {existing}")
            expected = {**expected, existing: expected[existing] + 1}
        elif operation == "delete":
            writer.delete(f"id = {existing}")
            expected = {key: val for key, val in expected.items() if key != existing}
        elif operation == "overwrite":
            expected = {key: -key for key in range(new_key, new_key + 3)}
            writer = lance.write_dataset(
                _history_table(expected), path, mode="overwrite", max_rows_per_file=2
            )
        else:
            writer = writer.checkout_version(restore_version)
            writer.restore()
            expected = original
        assert writer.version == before + 1
        history[writer.version] = _history_table(expected).sort_by("id")
        for reader in readers.values():
            reader.checkout_latest()
            assert reader.version == writer.version
            assert reader.to_table().sort_by("id") == history[writer.version]

    pending["newest-first"].reverse()
    observed = {}
    for order, streams in pending.items():
        observed[order] = [
            (version, pa.Table.from_batches([first, *batches]).sort_by("id"))
            for version, first, batches in streams
        ]
    for version, _ in observed["oldest-first"]:
        retained = lance.dataset(path, version=version, session=lance.Session())
        assert retained.to_table().sort_by("id") == history[version]
    return history, observed


@pytest.mark.parametrize(
    "reader_version_history",
    [
        pytest.param(
            (first, second),
            id=f"second-{second}-first-{first}",
            marks=pytest.mark.xdist_group(f"reader-history-{first}-{second}"),
        )
        for second in _HISTORY_WRITES
        for first in _HISTORY_WRITES
    ],
    indirect=True,
    scope="module",
)
@pytest.mark.parametrize("drain_order", _HISTORY_DRAIN_ORDERS)
def test_streams_follow_bound_version_history(reader_version_history, drain_order):
    history, observed = reader_version_history
    for version, actual in observed[drain_order]:
        assert actual == history[version], version


@pytest.mark.parametrize("failing_hook", ["begin", "complete"])
def test_dataset_progress_failing_hook(tmp_path: Path, failing_hook: str):
    class FailsOnSecondFile(ProgressForTest):
        def begin(self, fragment, **kwargs):
            super().begin(fragment, **kwargs)
            if failing_hook == "begin" and self.begin_called == 2:
                raise RuntimeError("injected failure")

        def complete(self, fragment):
            super().complete(fragment)
            if failing_hook == "complete" and self.complete_called == 2:
                raise RuntimeError("injected failure")

    with pytest.raises(OSError, match=f"Failed to call {failing_hook}"):
        lance.write_dataset(
            pa.table({"a": range(7)}),
            tmp_path,
            max_rows_per_file=5,
            progress=FailsOnSecondFile(),
        )

    assert list(tmp_path.glob("data/*")) == []


def test_tensor_type(tmp_path: Path):
    arr = [[1, 2, 3, 4], [10, 20, 30, 40], [100, 200, 300, 400]]
    storage = pa.array(arr, pa.list_(pa.float32(), 4))
    tensor_type = pa.fixed_shape_tensor(pa.float32(), [4])
    ext_arr = pa.ExtensionArray.from_storage(tensor_type, storage)
    data = pa.table({"tensor": ext_arr})

    ds = lance.write_dataset(data, tmp_path)

    query_arr = [[10, 20, 30, 40]]
    storage = pa.array(query_arr, pa.list_(pa.float32(), 4))
    ext_arr = pa.ExtensionArray.from_storage(tensor_type, storage)
    ext_scalar = ext_arr[0]

    results = ds.to_table(
        nearest={
            "column": "tensor",
            "k": 1,
            "q": ext_scalar,
        }
    )
    assert results.num_rows == 1


def test_sharded_iterator_fragments(tmp_path: Path):
    arr = pa.array(range(1000))
    tbl = pa.table({"a": arr})
    # Write about 10 files
    lance.write_dataset(tbl, tmp_path, max_rows_per_group=20, max_rows_per_file=100)

    shard_datast = ShardedBatchIterator(tmp_path, 1, 2, columns=["a"])
    batches = pa.concat_arrays([b["a"] for b in shard_datast])
    assert batches == pa.array(
        list(range(100, 200))
        + list(range(300, 400))
        + list(range(500, 600))
        + list(range(700, 800))
        + list(range(900, 1000))
    )


def test_sharded_iterator_batches(tmp_path: Path):
    arr = pa.array(range(1000))
    tbl = pa.table({"a": arr})
    # Write about 10 files
    ds = lance.write_dataset(tbl, tmp_path, max_rows_per_file=100)

    RANK = 1
    WORLD_SIZE = 2
    BATCH_SIZE = 15
    shard_datast = ShardedBatchIterator(
        ds,
        RANK,
        WORLD_SIZE,
        columns=["a"],
        batch_size=BATCH_SIZE,
        granularity="batch",
    )
    batches = pa.concat_arrays([b["a"] for b in shard_datast])
    assert batches == pa.array(
        [
            j
            for i in range(RANK * BATCH_SIZE, 1000, WORLD_SIZE * BATCH_SIZE)
            for j in range(i, i + BATCH_SIZE)
        ]
    )


def test_sharded_iterator_batches_with_column_expressions(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"a": range(10)}), tmp_path, max_rows_per_file=4)

    shard_datast = ShardedBatchIterator(
        ds,
        0,
        2,
        columns={"a2": "a * 2"},
        batch_size=3,
        granularity="batch",
    )
    batches = list(shard_datast)
    assert all(b.schema.names == ["a2"] for b in batches)
    values = pa.concat_arrays([b["a2"] for b in batches]).to_pylist()
    assert values == [2 * a for a in [0, 1, 2, 6, 7, 8]]


def test_sharded_iterator_non_full_batch(tmp_path: Path):
    arr = pa.array(range(1186))
    tbl = pa.table({"a": arr})

    ds = lance.write_dataset(tbl, tmp_path)
    shard_datast = ShardedBatchIterator(
        ds,
        1,
        2,
        columns=["a"],
        batch_size=100,
        granularity="batch",
    )
    batches = pa.concat_arrays([b["a"] for b in shard_datast])

    # Can read partial batches
    assert len(set(range(1100, 1186)) - set(batches.to_pylist())) == 0


def test_dynamic_projection(tmp_path: Path):
    table1 = pa.Table.from_pylist([{"a": 1, "b": 2}, {"a": 10, "b": 20}])
    base_dir = tmp_path / "test"
    lance.write_dataset(table1, base_dir)

    dataset = lance.dataset(base_dir)
    table2 = dataset.to_table(
        columns={
            "bool": "a > 5",
        }
    )

    expected = pa.Table.from_pylist([{"bool": False}, {"bool": True}])
    assert expected == table2


def test_migrate_manifest(tmp_path: Path):
    from lance.lance import manifest_needs_migration

    table = pa.table({"x": [1, 2, 3]})
    ds = lance.write_dataset(table, tmp_path)
    # We shouldn't need a migration for a brand new dataset.
    assert not manifest_needs_migration(ds)


def test_snapshot_identity(tmp_path: Path):
    table = pa.table({"value": [1, 2]})
    ds = lance.write_dataset(table, tmp_path)
    identity = ds.snapshot_identity
    version = ds.version
    assert isinstance(identity, str)
    assert identity == ds._ds.snapshot_identity
    assert ds.snapshot_identity == identity
    assert lance.dataset(tmp_path, version=version).snapshot_identity == identity
    with pytest.raises(AttributeError):
        ds.snapshot_identity = "replacement"

    latest = lance.write_dataset(table, tmp_path, mode="append")
    assert latest.snapshot_identity != identity
    assert ds.snapshot_identity == identity
    assert latest.checkout_version(version).snapshot_identity == identity
    ds.checkout_latest()
    assert ds.snapshot_identity == latest.snapshot_identity

    # Recreating numeric version 1 at the same URI is a different snapshot.
    del ds, latest
    shutil.rmtree(tmp_path)
    recreated = lance.write_dataset(table, tmp_path)
    assert recreated.version == version
    assert recreated.snapshot_identity != identity


def test_snapshot_identity_historical_manifest():
    fixture = Path(__file__).resolve().parents[3] / "test_data/v0.5.9/no_fragments"
    ds = lance.dataset(fixture)
    assert ds.snapshot_identity is None
    assert ds._ds.snapshot_identity is None


def test_legacy_dataset(tmp_path: Path):
    table = pa.table({"a": range(100), "b": range(100)})
    dataset = lance.write_dataset(table, tmp_path, data_storage_version="stable")
    batches = list(dataset.to_batches())
    assert len(batches) == 1
    assert pa.Table.from_batches(batches) == table
    fragment = list(dataset.get_fragments())[0]
    assert "major_version: 2" in format_fragment(fragment.metadata, dataset)
    assert dataset.data_storage_version == stable_version()

    # Append will write v2 if dataset was originally created with v2
    dataset = lance.write_dataset(table, tmp_path, mode="append")

    assert len(dataset.get_fragments()) == 2

    fragment = list(dataset.get_fragments())[1]
    assert "major_version: 2" in format_fragment(fragment.metadata, dataset)

    dataset = lance.write_dataset(
        table, tmp_path, data_storage_version="legacy", mode="overwrite"
    )
    assert dataset.data_storage_version == "0.1"

    fragment = list(dataset.get_fragments())[0]
    assert "major_version: 2" not in format_fragment(fragment.metadata, dataset)

    # Explicit targets cannot cross the V1/V2 boundary. Omitting the target
    # continues to use the dataset default.
    with pytest.raises(OSError, match="V1 and V2 storage versions cannot be mixed"):
        lance.write_dataset(
            table, tmp_path, data_storage_version="stable", mode="append"
        )
    assert lance.dataset(tmp_path).version == dataset.version
    dataset = lance.write_dataset(table, tmp_path, mode="append")

    fragment = list(dataset.get_fragments())[1]
    assert "major_version: 2" not in format_fragment(fragment.metadata, dataset)

    # Writing an empty table with v2 will put dataset in "v2 mode"
    dataset = lance.write_dataset(
        [],
        tmp_path,
        schema=table.schema,
        data_storage_version="stable",
        mode="overwrite",
    )

    assert len(dataset.get_fragments()) == 0

    with pytest.raises(OSError, match="V1 and V2 storage versions cannot be mixed"):
        lance.write_dataset(
            table, tmp_path, data_storage_version="legacy", mode="append"
        )
    assert lance.dataset(tmp_path).version == dataset.version
    dataset = lance.write_dataset(table, tmp_path, mode="append")

    fragment = list(dataset.get_fragments())[0]
    assert "major_version: 2" in format_fragment(fragment.metadata, dataset)

    # Writing an empty table with v1 will put dataset in "v1 mode"
    dataset = lance.write_dataset(
        [],
        tmp_path,
        schema=table.schema,
        data_storage_version="legacy",
        mode="overwrite",
    )

    assert len(dataset.get_fragments()) == 0

    with pytest.raises(OSError, match="V1 and V2 storage versions cannot be mixed"):
        lance.write_dataset(
            table, tmp_path, data_storage_version="stable", mode="append"
        )
    assert lance.dataset(tmp_path).version == dataset.version
    dataset = lance.write_dataset(table, tmp_path, mode="append")

    fragment = list(dataset.get_fragments())[0]
    assert "major_version: 2" not in format_fragment(fragment.metadata, dataset)


def test_late_materialization_param(tmp_path: Path):
    table = pa.table(
        {
            "filter": np.arange(4),
            "values": pa.array([b"abcd", b"efgh", b"ijkl", b"mnop"]),
        }
    )
    dataset = lance.write_dataset(
        table, tmp_path, data_storage_version="stable", max_rows_per_file=10000
    )
    filt = "filter % 2 == 0"

    # A late-materialized column is fetched by a row-stream read
    # (`projection=[values], source=stream`); an eager column appears in the
    # scan projection
    late = "projection=[values], source=stream"
    assert late in dataset.scanner(filter=filt, late_materialization=None).explain_plan(
        True
    )
    assert ", values" in dataset.scanner(
        filter=filt, late_materialization=False
    ).explain_plan(True)
    assert late in dataset.scanner(filter=filt, late_materialization=True).explain_plan(
        True
    )
    assert late in dataset.scanner(
        filter=filt, late_materialization=["values"]
    ).explain_plan(True)
    assert ", values" in dataset.scanner(
        filter=filt, late_materialization=["filter"]
    ).explain_plan(True)

    # These tests just make sure we can pass in the parameter.  There's no great
    # way to know if late materialization happened or not.  That will have to be
    # for benchmarks
    expected = dataset.to_table(filter=filt)
    assert dataset.to_table(filter=filt, late_materialization=None) == expected
    assert dataset.to_table(filter=filt, late_materialization=False) == expected
    assert dataset.to_table(filter=filt, late_materialization=True) == expected
    assert dataset.to_table(filter=filt, late_materialization=["values"]) == expected

    expected = list(dataset.to_batches(filter=filt))
    assert list(dataset.to_batches(filter=filt, late_materialization=None)) == expected
    assert list(dataset.to_batches(filter=filt, late_materialization=False)) == expected
    assert list(dataset.to_batches(filter=filt, late_materialization=True)) == expected
    assert (
        list(dataset.to_batches(filter=filt, late_materialization=["values"]))
        == expected
    )


def test_late_materialization_batch_size(tmp_path: Path):
    table = pa.table({"filter": np.arange(32 * 32), "values": np.arange(32 * 32)})
    dataset = lance.write_dataset(
        table, tmp_path, data_storage_version="stable", max_rows_per_file=10000
    )
    for batch in dataset.to_batches(
        columns=["values"],
        filter="filter % 2 == 0",
        batch_size=32,
        late_materialization=True,
    ):
        assert batch.num_rows == 32


@pytest.mark.parametrize("batch_size", [7, 10, 20])
@pytest.mark.parametrize("late_materialization", [None, True])
def test_late_materialization_max_batch_size(
    tmp_path: Path, batch_size: int, late_materialization
):
    n = 300
    table = pa.table(
        {
            "id": pa.array(range(n), pa.int64()),
            "v": pa.array([i % 5 for i in range(n)], pa.int64()),
            "s": pa.array([str(i) * 3 for i in range(n)]),
        }
    )
    dataset = lance.write_dataset(table, tmp_path, max_rows_per_file=100)
    sizes = [
        batch.num_rows
        for batch in dataset.to_batches(
            columns=["s"],
            filter="v = 2",
            batch_size=batch_size,
            late_materialization=late_materialization,
        )
    ]
    assert sum(sizes) == n // 5
    assert all(rows <= batch_size for rows in sizes), sizes


def test_batch_size_bytes_chopping_fallback(tmp_path: Path):
    # Write rows with large strings (~10KiB each). The file reader's byte-size
    # estimation is based on on-disk size which, for strings, can differ
    # significantly from in-memory size.  The rechunk fallback should still
    # split oversized batches so no single batch exceeds the target by too much.
    num_rows = 200
    row_text = "x" * 10 * 1024  # 10 KiB per row
    table = pa.table(
        {
            "id": pa.array(range(num_rows), type=pa.int64()),
            "text": pa.array([row_text] * num_rows, type=pa.large_string()),
        }
    )
    dataset = lance.write_dataset(table, tmp_path, data_storage_version="stable")

    # Target ~50 KiB per batch with ~10 KiB per row → expect ~5 rows per batch.
    # Without the rechunk fallback all 200 rows would arrive in a single batch.
    target_bytes = 50 * 1024
    batches = list(
        dataset.to_batches(
            filter="id >= 0",
            batch_size_bytes=target_bytes,
            late_materialization=False,
        )
    )

    total_rows = sum(b.num_rows for b in batches)
    assert total_rows == num_rows

    # We should get many batches, not one giant batch.
    assert len(batches) > 1, f"expected many batches, got {len(batches)}"
    # Each batch should have a small number of rows (target ~5, allow up to 10).
    for batch in batches:
        assert batch.num_rows <= 10, (
            f"batch has {batch.num_rows} rows, expected at most ~10 "
            f"for a {target_bytes} byte target with ~10KiB rows"
        )


def test_use_scalar_index(tmp_path: Path):
    table = pa.table({"filter": range(100)})
    dataset = lance.write_dataset(table, tmp_path)
    dataset.create_scalar_index("filter", "BTREE")

    assert "ScalarIndexQuery: query=[filter = 10]@filter_idx" in dataset.scanner(
        filter="filter = 10"
    ).explain_plan(True)

    assert "ScalarIndexQuery: query=[filter = 10]@filter_idx" in dataset.scanner(
        filter="filter = 10", use_scalar_index=True
    ).explain_plan(True)

    assert "ScalarIndexQuery" not in dataset.scanner(
        filter="filter = 10", use_scalar_index=False
    ).explain_plan(True)


@pytest.mark.parametrize("wrapped", [False, True], ids=["names", "builder-keyword"])
@pytest.mark.parametrize("form", ["list", "iterable", "iterator"])
def test_default_ignored_scalar_indices(tmp_path: Path, wrapped: bool, form: str):
    dataset = lance.write_dataset(pa.table({"id": [1, None, 2]}), tmp_path)
    dataset.create_scalar_index("id", "BTREE", name="by_id")
    dataset.insert(pa.table({"id": [3, None]}))

    names = ["by_id"]

    class LiveNames:
        def __iter__(self):
            return iter(names)

    selected = {"list": names, "iterable": LiveNames(), "iterator": iter(names)}[form]
    view = lance.dataset(
        tmp_path,
        default_scan_options={
            "ignored_scalar_indices": {"index_names": selected} if wrapped else selected
        },
    )

    def fast_ids(**kwargs):
        table = view.to_table(filter="id >= 2", fast_search=True, **kwargs)
        return sorted(table["id"].to_pylist())

    assert view.schema == dataset.schema
    assert fast_ids() == [2, 3]
    assert fast_ids(ignored_scalar_indices=[]) == [2]
    assert fast_ids() == [2, 3]

    names.clear()
    assert fast_ids() == ([2, 3] if form == "iterator" else [2])


def test_ignored_scalar_indices(tmp_path: Path):
    table = pa.table({"a": range(100), "b": range(100)})
    dataset = lance.write_dataset(table, tmp_path)
    dataset.create_scalar_index("a", "ZONEMAP", name="a_zonemap")
    dataset.create_scalar_index("b", "BTREE", name="b_btree")

    scanner = dataset.scanner(
        filter="a < 50 AND b < 50", ignored_scalar_indices=["a_zonemap"]
    )
    plan = scanner.explain_plan(True)
    assert "@a_zonemap(ZoneMap)" not in plan
    assert "@b_btree(BTree)" in plan
    assert scanner.to_table().num_rows == 50

    with pytest.raises(ValueError, match="must contain non-empty strings"):
        dataset.scanner(ignored_scalar_indices=[""])


def test_fast_search_scalar_index_skips_unindexed_fragments(tmp_path: Path):
    table = pa.table({"filter": range(100)})
    dataset = lance.write_dataset(table, tmp_path, max_rows_per_file=100)
    dataset.create_scalar_index("filter", "BTREE")
    dataset = lance.write_dataset(
        pa.table({"filter": range(100, 110)}), tmp_path, mode="append"
    )

    normal = dataset.to_table(filter="filter >= 95")
    fast = dataset.to_table(filter="filter >= 95", fast_search=True)

    assert normal.num_rows == 15
    assert fast.num_rows == 5
    assert sorted(fast.column("filter").to_pylist()) == list(range(95, 100))


EXPECTED_DEFAULT_STORAGE_VERSION = stable_version()
EXPECTED_MAJOR_VERSION = int(stable_version().split(".")[0])
EXPECTED_MINOR_VERSION = int(stable_version().split(".")[1])


def test_zone_statistics(tmp_path: Path):
    values = [
        1.0,
        2.0,
        np.nan,
        -np.nan,
        None,
        None,
        None,
        None,
        -5.0,
        None,
        5.0,
        np.nan,
    ]
    table = pa.table({"x": pa.array(values, type=pa.float64()), "y": ["a"] * 12})
    dataset = lance.write_dataset(table, tmp_path)
    dataset.create_scalar_index(
        "x",
        index_type=IndexConfig(index_type="zonemap", parameters={"rows_per_zone": 4}),
        name="x_zonemap",
    )
    dataset.create_scalar_index("y", index_type="BTREE", name="y_btree")

    zones = dataset.stats.zone_statistics("x_zonemap")
    assert zones.column_names == [
        "min",
        "max",
        "null_count",
        "nan_count",
        "negative_nan_count",
        "fragment_id",
        "zone_start",
        "zone_length",
    ]
    assert zones.schema.metadata[b"rows_per_zone"] == b"4"
    assert zones.schema.field("negative_nan_count").nullable
    assert zones["min"].to_pylist() == [1.0, None, -5.0]
    assert zones["max"].to_pylist() == [2.0, None, 5.0]
    assert zones["null_count"].to_pylist() == [0, 4, 1]
    assert zones["nan_count"].to_pylist() == [2, 0, 1]
    assert zones["negative_nan_count"].to_pylist() == [1, 0, 0]
    assert zones["fragment_id"].to_pylist() == [0, 0, 0]
    assert zones["zone_start"].to_pylist() == [0, 4, 8]
    assert zones["zone_length"].to_pylist() == [4, 4, 4]

    with pytest.raises(ValueError, match="not found"):
        dataset.stats.zone_statistics("missing")
    with pytest.raises(ValueError, match="not a ZoneMap"):
        dataset.stats.zone_statistics("y_btree")


def test_zone_statistics_multi_segment(tmp_path: Path):
    dataset = lance.write_dataset(
        pa.table({"x": pa.array(range(8), type=pa.float64())}),
        tmp_path,
        max_rows_per_file=4,
    )
    fragments = dataset.get_fragments()
    segments = [
        dataset.create_index_uncommitted(
            "x",
            IndexConfig(
                index_type="zonemap", parameters={"rows_per_zone": rows_per_zone}
            ),
            name="x_zonemap",
            fragment_ids=[fragment.fragment_id],
        )
        for fragment, rows_per_zone in zip(fragments, [2, 4])
    ]
    dataset = dataset.commit_existing_index_segments("x_zonemap", "x", segments)

    zones = dataset.stats.zone_statistics("x_zonemap")

    assert zones["fragment_id"].to_pylist() == [0, 0, 1]
    assert zones["zone_start"].to_pylist() == [0, 2, 0]
    assert zones["zone_length"].to_pylist() == [2, 2, 4]
    assert zones["negative_nan_count"].to_pylist() == [0, 0, 0]
    assert (
        zones.schema.metadata is None or b"rows_per_zone" not in zones.schema.metadata
    )


@pytest.mark.parametrize("enable_stable_row_ids", [False, True])
def test_bitmap_value_counts(tmp_path: Path, enable_stable_row_ids: bool):
    table = pa.table(
        {
            "status": [
                "CREATED",
                "PAID",
                "CREATED",
                None,
                "PAID",
                "UNKNOWN",
                "UNKNOWN",
                "PAID",
            ]
        }
    )
    dataset = lance.write_dataset(
        table,
        tmp_path,
        max_rows_per_file=4,
        enable_stable_row_ids=enable_stable_row_ids,
    )
    dataset.create_scalar_index("status", index_type="BITMAP", name="status_bitmap")
    dataset.create_scalar_index("status", index_type="BTREE", name="status_btree")

    counts = dataset.stats.bitmap_value_counts("status_bitmap")
    assert counts.column_names == ["fragment_id", "value", "count"]
    rows = {
        (row["fragment_id"], row["value"]): row["count"] for row in counts.to_pylist()
    }
    assert rows == {
        (0, "CREATED"): 2,
        (0, "PAID"): 1,
        (0, None): 1,
        (1, "PAID"): 2,
        (1, "UNKNOWN"): 2,
    }

    filtered = dataset.stats.bitmap_value_counts("status_bitmap", fragment_ids=[1])
    filtered_rows = {
        (row["fragment_id"], row["value"]): row["count"] for row in filtered.to_pylist()
    }
    assert filtered_rows == {(1, "PAID"): 2, (1, "UNKNOWN"): 2}

    for fragment_ids in ([], [99]):
        empty = dataset.stats.bitmap_value_counts(
            "status_bitmap", fragment_ids=fragment_ids
        )
        assert empty.num_rows == 0
        assert empty.column_names == ["fragment_id", "value", "count"]
        assert empty.schema.field("fragment_id").type == pa.uint64()
        assert empty.schema.field("value").type == pa.string()
        assert empty.schema.field("value").nullable
        assert empty.schema.field("count").type == pa.uint64()

    dataset.delete("status = 'UNKNOWN'")
    after_delete = dataset.stats.bitmap_value_counts("status_bitmap", fragment_ids=[1])
    after_rows = {
        (row["fragment_id"], row["value"]): row["count"]
        for row in after_delete.to_pylist()
    }
    assert after_rows[(1, "UNKNOWN")] == 2

    with pytest.raises(ValueError, match="not found"):
        dataset.stats.bitmap_value_counts("missing")
    with pytest.raises(ValueError, match="not a BITMAP"):
        dataset.stats.bitmap_value_counts("status_btree")


@pytest.mark.parametrize("enable_stable_row_ids", [False, True])
def test_zone_null_rows(tmp_path: Path, enable_stable_row_ids: bool):
    table = pa.table(
        {"x": pa.array([1, None, 2, None, 3, None, 4, 5], type=pa.int32())}
    )
    dataset = lance.write_dataset(
        table,
        tmp_path,
        max_rows_per_file=4,
        enable_stable_row_ids=enable_stable_row_ids,
    )
    dataset.create_scalar_index(
        "x",
        index_type=IndexConfig(
            index_type="zonemap",
            parameters={"rows_per_zone": 2, "store_null_bitmap": True},
        ),
        name="x_zonemap",
    )
    dataset.create_scalar_index("x", index_type="BTREE", name="x_btree")

    null_rows = dataset.stats.zone_null_rows("x_zonemap")
    assert null_rows is not None
    id_column = "_rowid" if enable_stable_row_ids else "_rowaddr"
    expected = dataset.to_table(
        columns=["x"],
        filter="x IS NULL",
        with_row_id=enable_stable_row_ids,
        with_row_address=not enable_stable_row_ids,
    )[id_column].to_pylist()
    assert sorted(null_rows.to_pylist()) == sorted(expected)
    assert len(null_rows) == 3

    with pytest.raises(ValueError, match="not found"):
        dataset.stats.zone_null_rows("missing")
    with pytest.raises(ValueError, match="not a ZoneMap"):
        dataset.stats.zone_null_rows("x_btree")


@pytest.mark.parametrize("defer", [False, True])
def test_stable_null_positions_after_compaction(tmp_path: Path, defer: bool):
    ds = lance.write_dataset(
        pa.table({"x": pa.array([1, None, 2, None, 3, None, 4, 5], type=pa.int32())}),
        tmp_path,
        max_rows_per_file=4,
        enable_stable_row_ids=True,
    )
    ds.create_scalar_index("x", index_type="ZONEMAP", name="x_zm")
    assert ds.stats.zone_null_rows("x_zm").to_pylist() == [1, 3, 5]
    ds.optimize.compact_files(target_rows_per_fragment=32, defer_index_remap=defer)
    assert len(ds.get_fragments()) == 1
    assert ds.stats.zone_null_rows("x_zm").to_pylist() == [1, 3, 5]


@pytest.mark.parametrize("defer", [False, True])
@pytest.mark.parametrize("delete_before_compact", [False, True])
def test_zone_null_rows_after_cleanup(
    tmp_path: Path, defer: bool, delete_before_compact: bool
):
    ds = lance.write_dataset(
        pa.table(
            {
                "x": pa.array([1, None, 2, None, 3, None, 4, 5], type=pa.int32()),
                "id": pa.array([0, 1, 2, 3, 4, 5, 6, 7], type=pa.int32()),
            }
        ),
        tmp_path,
        max_rows_per_file=4,
        enable_stable_row_ids=True,
    )
    ds.create_scalar_index(
        "x",
        index_type=IndexConfig(
            index_type="zonemap",
            parameters={"rows_per_zone": 2, "store_null_bitmap": True},
        ),
        name="x_zm",
    )
    if delete_before_compact:
        ds.delete("id = 1")
    ds.optimize.compact_files(target_rows_per_fragment=32, defer_index_remap=defer)
    assert ds.stats.zone_null_rows("x_zm").to_pylist() == [1, 3, 5]
    ds.cleanup_old_versions(
        retain_versions=1,
        delete_unverified=True,
        error_if_tagged_old_versions=False,
    )
    reopened = lance.dataset(tmp_path)
    assert reopened.stats.zone_null_rows("x_zm").to_pylist() == [1, 3, 5]


def test_zone_null_rows_aliased_segments(tmp_path: Path):
    from dataclasses import replace

    table = pa.table(
        {"x": pa.array([1, None, 2, None, 3, None, 4, 5], type=pa.int32())}
    )
    dataset = lance.write_dataset(
        table,
        tmp_path,
        max_rows_per_file=4,
        enable_stable_row_ids=True,
    )
    dataset.create_scalar_index("x", index_type="ZONEMAP", name="x_zm")
    original = dataset.read_transaction(dataset.version).operation.new_indices[0]
    dataset = lance.write_dataset(
        table,
        tmp_path,
        mode="append",
        max_rows_per_file=4,
        enable_stable_row_ids=True,
    )
    aliased = replace(
        original,
        dataset_version=dataset.version,
        fragment_ids={2, 3},
        local_fragment_aliases={0: 2, 1: 3},
    )
    dataset = lance.LanceDataset.commit(
        dataset.uri,
        lance.LanceOperation.CreateIndex(
            new_indices=[aliased], removed_indices=[original]
        ),
        read_version=dataset.version,
    )
    assert dataset.stats.zone_null_rows("x_zm").to_pylist() == [9, 11, 13]


def test_zone_null_rows_without_bitmap(tmp_path: Path):
    dataset = lance.write_dataset(
        pa.table({"x": pa.array([1, None, 2, None], type=pa.int32())}),
        tmp_path,
    )
    dataset.create_scalar_index(
        "x",
        index_type=IndexConfig(
            index_type="zonemap",
            parameters={"rows_per_zone": 2, "store_null_bitmap": False},
        ),
        name="x_zonemap",
    )
    assert dataset.stats.zone_null_rows("x_zonemap") is None


def test_stats(tmp_path: Path):
    table = pa.table({"x": [1, 2, 3, 4], "y": ["foo", "bar", "baz", "qux"]})
    dataset = lance.write_dataset(table, tmp_path)
    stats = dataset.stats.dataset_stats()

    assert stats["num_deleted_rows"] == 0
    assert stats["num_fragments"] == 1
    assert stats["num_small_files"] == 1

    data_stats = dataset.stats.data_stats()

    assert data_stats.fields[0].id == 0
    assert data_stats.fields[0].bytes_on_disk > 0
    assert data_stats.fields[1].id == 1
    assert data_stats.fields[1].bytes_on_disk > 0

    dataset.add_columns({"z": "y"})

    dataset.insert(pa.table({"x": [5], "z": ["quux"]}))

    data_stats = dataset.stats.data_stats()

    assert data_stats.fields[0].id == 0
    assert data_stats.fields[0].bytes_on_disk > 0
    assert data_stats.fields[1].id == 1
    assert data_stats.fields[1].bytes_on_disk > 0
    assert data_stats.fields[2].id == 2
    assert data_stats.fields[2].bytes_on_disk > 0


def test_column_value_range(tmp_path: Path):
    table = pa.table({"x": list(range(100)), "y": ["a"] * 100})
    dataset = lance.write_dataset(table, tmp_path)
    dataset.create_scalar_index("x", index_type="ZONEMAP", name="x_zonemap")

    value_range = dataset.stats.column_value_range("x")
    assert value_range == (0, 99)
    assert dataset.stats.column_value_range("y") is None

    dataset.insert(pa.table({"x": [1000], "y": ["b"]}))
    # The new fragment is not covered by the index built before the insert.
    assert dataset.stats.column_value_range("x") is None

    with pytest.raises(ValueError, match="not found"):
        dataset.stats.column_value_range("missing")


def test_column_value_range_time64_ns_keeps_live_values(tmp_path: Path):
    values = pa.array([1, 2, 3], type=pa.time64("ns"))
    dataset = lance.write_dataset(pa.table({"x": values}), tmp_path)
    dataset.create_scalar_index("x", index_type="ZONEMAP")
    value_range = dataset.stats.column_value_range("x")
    assert value_range is not None
    _, hi = value_range
    assert not pc.any(pc.greater(values, pa.scalar(hi, type=values.type))).as_py()


def test_column_layout_stats(tmp_path: Path):
    table = pa.table({"x": range(8), "y": range(8)})
    dataset = lance.write_dataset(table, tmp_path, max_rows_per_file=4)

    stats = dataset.stats.column_layout_stats()
    assert [s["fragment_id"] for s in stats] == [
        f.fragment_id for f in dataset.get_fragments()
    ]
    for s in stats:
        assert s["live_file_count"] == 1
        assert s["fields_per_file"] == [2]
        assert s["file_sizes"][0] > 0
        assert s["dead_slot_ratio"] == 0.0
        assert s["overlay_count"] == 0

    dataset.add_columns({"z": "x + 1"})
    dataset.drop_columns(["y"])
    for s in dataset.stats.column_layout_stats():
        assert s["live_file_count"] == 2
        assert s["fields_per_file"] == [1, 1]
        # `y` is still a slot of the first file, with nothing reading it.
        assert s["dead_slot_ratio"] == pytest.approx(1 / 3)


def test_default_storage_version(tmp_path: Path):
    table = pa.table({"x": [0]})
    dataset = lance.write_dataset(table, tmp_path)
    assert dataset.data_storage_version == EXPECTED_DEFAULT_STORAGE_VERSION

    frag = lance.LanceFragment.create(dataset.uri, table)
    sample_file = frag.files[0]
    assert sample_file.file_major_version == EXPECTED_MAJOR_VERSION
    assert sample_file.file_minor_version == EXPECTED_MINOR_VERSION

    from lance.fragment import write_fragments

    frags = write_fragments(table, dataset.uri)
    frag = frags[0]
    sample_file = frag.files[0]
    assert sample_file.file_major_version == EXPECTED_MAJOR_VERSION
    assert sample_file.file_minor_version == EXPECTED_MINOR_VERSION


def test_no_detached_v1(tmp_path: Path):
    table = pa.table({"x": [0]})
    dataset = lance.write_dataset(table, tmp_path, enable_v2_manifest_paths=False)

    # Make a detached append
    table = pa.table({"x": [1]})
    frag = lance.LanceFragment.create(dataset.uri, table)
    op = lance.LanceOperation.Append([frag])
    with pytest.raises(OSError, match="v1 manifest paths"):
        dataset.commit(dataset.uri, op, read_version=dataset.version, detached=True)


def test_detached_commits(tmp_path: Path):
    table = pa.table({"x": [0]})
    dataset = lance.write_dataset(table, tmp_path, enable_v2_manifest_paths=True)

    # Make a detached append
    table = pa.table({"x": [1]})
    frag = lance.LanceFragment.create(dataset.uri, table)
    op = lance.LanceOperation.Append([frag])
    detached = dataset.commit(
        dataset.uri, op, read_version=dataset.version, detached=True
    )
    assert (detached.version & 0x8000000000000000) != 0

    assert detached.to_table() == pa.table({"x": [0, 1]})
    # Detached commit should not show up in the dataset
    dataset = lance.dataset(tmp_path)
    assert dataset.to_table() == pa.table({"x": [0]})

    # We can make more commits to dataset and they don't affect attached
    table = pa.table({"x": [2]})
    dataset = lance.write_dataset(table, tmp_path, mode="append")
    assert dataset.to_table() == pa.table({"x": [0, 2]})

    # We can check out the detached commit
    detached = dataset.checkout_version(detached.version)
    assert detached.to_table() == pa.table({"x": [0, 1]})

    # Detached commit can use detached commit as read version
    table = pa.table({"x": [3]})
    frag = lance.LanceFragment.create(detached.uri, table)
    op = lance.LanceOperation.Append([frag])

    detached2 = dataset.commit(
        dataset.uri, op, read_version=detached.version, detached=True
    )

    assert detached2.to_table() == pa.table({"x": [0, 1, 3]})


@pytest.mark.parametrize("copy", ["shallow_clone", "deep_clone", "create_branch"])
@pytest.mark.parametrize("by_tag", [False, True])
def test_copy_of_detached_version_is_rejected(tmp_path: Path, copy: str, by_tag: bool):
    dataset = lance.write_dataset(pa.table({"x": [0]}), tmp_path / "src")
    frag = lance.LanceFragment.create(dataset.uri, pa.table({"x": [1]}))
    op = lance.LanceOperation.Append([frag])
    detached = dataset.commit(
        dataset.uri, op, read_version=dataset.version, detached=True
    )
    reference = detached.version
    if by_tag:
        dataset.tags.create("staged", detached.version)
        reference = "staged"

    target = tmp_path / "copy"
    with pytest.raises(OSError, match=f"detached version {detached.version}"):
        if copy == "create_branch":
            dataset.create_branch("copy", reference)
        else:
            getattr(dataset, copy)(target, reference)
    assert dataset.branches.list() == {}
    assert not target.exists()

    # Once restored, the staged rows can be copied.
    dataset.checkout_version(reference).restore()
    restored = lance.dataset(tmp_path / "src")
    if copy == "create_branch":
        copied = restored.create_branch("copy", restored.version)
    else:
        copied = getattr(restored, copy)(target, restored.version)
    assert copied.to_table() == pa.table({"x": [0, 1]})


def test_detached_raw_arrow_merge_preserves_schema_metadata(tmp_path: Path):
    metadata = {b"source": b"user metadata"}
    table = pa.table({"x": [0, 1]}).replace_schema_metadata(metadata)
    dataset = lance.write_dataset(table, tmp_path)
    fragment = dataset.get_fragments()[0].metadata
    with pytest.deprecated_call():
        operation = lance.LanceOperation.Merge([fragment], dataset.schema, True)

    detached = lance.LanceDataset.commit(
        dataset,
        operation,
        read_version=dataset.version,
        detached=True,
    )

    assert detached.to_table() == dataset.to_table()
    assert detached.schema.metadata == metadata


def test_dataset_drop(tmp_path: Path):
    table = pa.table({"x": [0]})
    lance.write_dataset(table, tmp_path)
    assert Path(tmp_path).exists()
    lance.LanceDataset.drop(tmp_path)
    assert not Path(tmp_path).exists()
    lance.LanceDataset.drop(tmp_path, ignore_not_found=True)
    with pytest.raises(OSError):
        lance.LanceDataset.drop(tmp_path, ignore_not_found=False)
    with pytest.raises(OSError):
        lance.LanceDataset.drop(tmp_path)


def test_dataset_drop_rejects_non_dataset_directory(tmp_path: Path):
    warehouse = tmp_path / "warehouse"
    lance.write_dataset(pa.table({"x": [0]}), warehouse / "t.lance")

    # Pointing at the parent of a dataset must not wipe out the whole warehouse.
    with pytest.raises(ValueError, match="no readable Lance manifest"):
        lance.LanceDataset.drop(warehouse)
    assert (warehouse / "t.lance").exists()

    lance.LanceDataset.drop(warehouse / "t.lance")
    assert not (warehouse / "t.lance").exists()


@pytest.mark.parametrize(
    "entries",
    [
        # A storage root holding a "data" prefix is indistinguishable from the
        # leftovers of a write that died before committing.
        ["data/0.lance"],
        # A file merely sitting under _versions/, or merely named like a manifest, is
        # not evidence that a dataset was ever committed here.
        ["_versions/README", "reports/q1.csv"],
        ["_versions/1.manifest", "reports/q1.csv"],
    ],
)
def test_dataset_drop_rejects_paths_without_readable_manifest(
    tmp_path: Path, entries: list
):
    storage_root = tmp_path / "storage_root"
    for entry in entries:
        path = storage_root / entry
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"irreplaceable")

    with pytest.raises(ValueError, match="no readable Lance manifest"):
        lance.LanceDataset.drop(storage_root)
    for entry in entries:
        assert (storage_root / entry).exists()


def test_dataset_drop_allows_create_over_uncommitted_leftovers(tmp_path: Path):
    # Refusing to drop data files without a manifest costs nothing, because those
    # leftovers do not stop the dataset from being created and then dropped.
    dataset_dir = tmp_path / "t.lance"
    (dataset_dir / "data").mkdir(parents=True)
    (dataset_dir / "data" / "0.lance").write_bytes(b"partial")

    lance.write_dataset(pa.table({"x": [0]}), dataset_dir)
    lance.LanceDataset.drop(dataset_dir)
    assert not dataset_dir.exists()


def test_dataset_drop_allows_dataset_with_unmanaged_files(tmp_path: Path):
    # Cleanup deliberately preserves unmanaged files under a dataset root, so their
    # presence must not stop a drop either.
    dataset_dir = tmp_path / "t.lance"
    lance.write_dataset(pa.table({"x": [0]}), dataset_dir)
    (dataset_dir / "notes.txt").write_text("kept next to the dataset")

    lance.LanceDataset.drop(dataset_dir)
    assert not dataset_dir.exists()


def test_dataset_schema(tmp_path: Path):
    table = pa.table({"x": [0]})
    ds = lance.write_dataset(table, str(tmp_path))  # noqa: F841
    ds._default_scan_options = {"with_row_id": True}
    assert ds.schema == ds.to_table().schema


def test_data_replacement(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100), "b": [str(i) for i in range(100)]})
    base_dir = tmp_path / "test"

    dataset = lance.write_dataset(table, base_dir)

    # Note: by using a string column here we are making sure the new file has a
    # different size than the old file (this regresses a bug).
    table = pa.Table.from_pydict(
        {"a": range(100, 200), "b": [str(i) for i in range(100, 200)]}
    )
    fragment = lance.fragment.LanceFragment.create(base_dir, table)
    data_file = fragment.files[0]
    data_replacement = lance.LanceOperation.DataReplacement(
        [lance.LanceOperation.DataReplacementGroup(0, data_file)]
    )
    dataset = lance.LanceDataset.commit(dataset, data_replacement, read_version=1)

    tbl = dataset.to_table()

    expected = pa.Table.from_pydict(
        {
            "a": list(range(100, 200)),
            "b": list([str(i) for i in range(100, 200)]),
        }
    )
    assert tbl == expected


def _write_overlay_file(
    dataset,
    base_dir: Path,
    name: str,
    batch: pa.Table,
    fields: List[int],
    *,
    version: Optional[str] = None,
):
    """Write an overlay value file (one value column per covered field, no key
    column) and return a DataFile mapping its columns to the given dataset
    `fields`. Omission uses the exact version of the first base data file."""
    base_df = dataset.get_fragments()[0].metadata.files[0]
    version = version or f"{base_df.file_major_version}.{base_df.file_minor_version}"
    path = base_dir / "data" / name
    with LanceFileWriter(str(path), version=version) as writer:
        writer.write_batch(batch)
    major, minor = map(int, version.split("."))
    return lance.fragment.DataFile(
        path=name,
        fields=fields,
        column_indices=list(range(len(fields))),
        file_major_version=major,
        file_minor_version=minor,
        file_size_bytes=os.path.getsize(path),
    )


@pytest.mark.parametrize("overlay_version", ["2.2", "2.3"])
@pytest.mark.parametrize("mode", ["reencode", "try_binary_copy", "force_binary_copy"])
def test_mixed_version_overlays_preserve_data(
    tmp_path: Path, enable_unstable_data_overlay_files, overlay_version, mode
):
    uri = tmp_path / "dataset"
    data = pa.table({"id": range(6), "value": [10, 20, 30, 40, 50, 60]})
    dataset = lance.write_dataset(data.slice(0, 3), uri, data_storage_version="2.0")
    dataset = lance.write_dataset(
        data.slice(3), dataset, mode="append", data_storage_version="2.1"
    )
    # Only the second fragment has overlays. The newer overlay replaces one
    # covered value with NULL, while a different updated row is later deleted.
    for name, offsets, values in [
        ("older.lance", [0, 1, 2], [400, 500, 600]),
        ("newer.lance", [0, 2], [None, 999]),
    ]:
        file = _write_overlay_file(
            dataset,
            uri,
            name,
            pa.table({"value": pa.array(values, pa.int64())}),
            fields=[1],
            version=overlay_version,
        )
        dataset = lance.LanceDataset.commit(
            dataset,
            lance.LanceOperation.DataOverlay(
                [
                    lance.LanceOperation.DataOverlayGroup(
                        1, [lance.LanceOperation.DataOverlayFile(file, offsets=offsets)]
                    )
                ]
            ),
            read_version=dataset.version,
        )
    expected = pa.table({"id": range(6), "value": [10, 20, 30, None, 500, 999]})
    _assert_mixed_version_reads(lance.dataset(uri), expected)
    dataset.delete("value = 500")
    expected = expected.filter(pc.not_equal(expected["id"], 4))
    _assert_mixed_version_reads(lance.dataset(uri), expected)
    before = dataset.version
    options = dict(
        target_rows_per_fragment=32,
        data_storage_version="2.2",
        compaction_mode=mode,
    )
    if mode == "force_binary_copy":
        with pytest.raises(OSError, match="binary copy"):
            dataset.optimize.compact_files(**options)
        assert lance.dataset(uri).version == before
    else:
        dataset.optimize.compact_files(**options)
        assert len(dataset.get_fragments()) == 1
        assert not dataset.get_fragments()[0].metadata.overlays
    _assert_mixed_version_reads(lance.dataset(uri), expected)


def test_data_overlay_dense(tmp_path: Path, enable_unstable_data_overlay_files):
    base_dir = tmp_path / "test"
    table = pa.table(
        {
            "id": pa.array(range(10), pa.int32()),
            "val": pa.array([i * 10 for i in range(10)], pa.int32()),
        }
    )
    dataset = lance.write_dataset(table, base_dir)

    # Overlay `val` at physical offsets {1, 4} with new values.
    data_file = _write_overlay_file(
        dataset,
        base_dir,
        "ov.lance",
        pa.table({"val": pa.array([111, 444], pa.int32())}),
        fields=[1],
    )
    assert data_file.fields == [1]  # `val` is field id 1

    overlay = lance.LanceOperation.DataOverlayFile(data_file, offsets=[1, 4])
    op = lance.LanceOperation.DataOverlay(
        [lance.LanceOperation.DataOverlayGroup(0, [overlay])]
    )
    dataset = lance.LanceDataset.commit(dataset, op, read_version=dataset.version)

    result = dataset.to_table()
    assert result.column("val").to_pylist() == [0, 111, 20, 30, 444, 50, 60, 70, 80, 90]
    # The unrelated `id` column is untouched.
    assert result.column("id").to_pylist() == list(range(10))


def test_staged_merge_after_disjoint_overlay_and_delete(
    tmp_path: Path, enable_unstable_data_overlay_files
):
    table = pa.table({"id": range(4), "value": [0] * 4})
    ds = lance.write_dataset(table, tmp_path)
    txn, _ = (
        ds.merge_insert("id")
        .when_matched_update_all()
        .execute_uncommitted(pa.table({"id": [2], "value": [20]}))
    )
    file = _write_overlay_file(
        ds, tmp_path, "overlay.lance", pa.table({"value": [10]}), fields=[1]
    )
    overlay = lance.LanceOperation.DataOverlayFile(file, offsets=[0])
    operation = lance.LanceOperation.DataOverlay(
        [lance.LanceOperation.DataOverlayGroup(0, [overlay])]
    )
    current = lance.LanceDataset.commit(ds, operation, read_version=ds.version)
    current.delete("id = 1")
    committed = lance.LanceDataset.commit(tmp_path, pickle.loads(pickle.dumps(txn)))
    assert committed.to_table().sort_by("id") == pa.table(
        {"id": [0, 2, 3], "value": [10, 20, 0]}
    )


@pytest.mark.parametrize(
    "change", ["overlay_key", "overlay_value", "replace_key", "repack", "update_key"]
)
def test_staged_merge_after_key_or_value_change(
    tmp_path, keyed_merge_schema, enable_unstable_data_overlay_files, change
):
    from lance.commit import CommitConflictError

    def table(ids, values):
        return pa.table({"id": ids, "value": values}, schema=keyed_merge_schema)

    ds = lance.write_dataset(table(range(6), [0] * 6), tmp_path, max_rows_per_file=3)
    txn, stats = (
        ds.merge_insert("id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute_uncommitted(table([90, 3], [10, 30]))
    )
    assert stats["num_inserted_rows"] == stats["num_updated_rows"] == 1
    if change.startswith("overlay"):
        column = "id" if change == "overlay_key" else "value"
        file = _write_overlay_file(
            ds,
            tmp_path,
            "concurrent.lance",
            pa.table({column: pa.array([90], type=pa.int32())}),
            fields=[keyed_merge_schema.get_field_index(column)],
        )
        overlay = lance.LanceOperation.DataOverlayFile(file, offsets=[1])
        operation = lance.LanceOperation.DataOverlay(
            [lance.LanceOperation.DataOverlayGroup(1, [overlay])]
        )
    elif change == "update_key":
        rewritten, fields = ds.get_fragment(0).update_columns(
            pa.table(
                {
                    "_rowid": pa.array([0], pa.uint64()),
                    "id": pa.array([90], pa.int32()),
                }
            )
        )
        no_insert, stats = (
            ds.merge_insert("id")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute_uncommitted(table([1], [0]))
        )
        assert stats["num_inserted_rows"] == 0
        assert no_insert.operation.inserted_rows_filter is not None
        operation = lance.LanceOperation.Update(
            updated_fragments=[rewritten],
            fields_modified=fields,
            update_mode="rewrite_columns",
            inserted_rows_filter=no_insert.operation.inserted_rows_filter,
        )
    else:
        changes_keys = change == "replace_key"
        values = table([90, 91, 92] if changes_keys else [0, 1, 2], [0] * 3)
        file = lance.fragment.LanceFragment.create(tmp_path, values).files[0]
        operation = lance.LanceOperation.DataReplacement(
            [lance.LanceOperation.DataReplacementGroup(0, file)],
            data_change=changes_keys,
        )
    latest = lance.LanceDataset.commit(ds, operation, read_version=ds.version)
    if change in ("replace_key", "repack"):
        latest.delete("id = 4")
    before = latest.to_table().sort_by("id")
    txn = pickle.loads(pickle.dumps(txn))
    if change in ("overlay_key", "replace_key", "update_key"):
        with pytest.raises(CommitConflictError):
            lance.LanceDataset.commit(tmp_path, txn)
        assert lance.dataset(tmp_path).version == latest.version
        assert lance.dataset(tmp_path).to_table().sort_by("id") == before
    else:
        committed = lance.LanceDataset.commit(tmp_path, txn)
        rows = before.to_pylist()
        next(row for row in rows if row["id"] == 3)["value"] = 30
        rows.append({"id": 90, "value": 10})
        assert committed.to_table().sort_by("id") == pa.Table.from_pylist(
            rows, schema=keyed_merge_schema
        )


def test_data_overlay_newest_wins(tmp_path: Path, enable_unstable_data_overlay_files):
    base_dir = tmp_path / "test"
    table = pa.table(
        {
            "id": pa.array(range(10), pa.int32()),
            "val": pa.array([i * 10 for i in range(10)], pa.int32()),
        }
    )
    dataset = lance.write_dataset(table, base_dir)

    older = _write_overlay_file(
        dataset,
        base_dir,
        "older.lance",
        pa.table({"val": pa.array([111, 444], pa.int32())}),
        fields=[1],
    )
    dataset = lance.LanceDataset.commit(
        dataset,
        lance.LanceOperation.DataOverlay(
            [
                lance.LanceOperation.DataOverlayGroup(
                    0,
                    [lance.LanceOperation.DataOverlayFile(older, offsets=[1, 4])],
                )
            ]
        ),
        read_version=dataset.version,
    )
    # A newer overlay re-covers offset 1; it must win there.
    newer = _write_overlay_file(
        dataset,
        base_dir,
        "newer.lance",
        pa.table({"val": pa.array([999], pa.int32())}),
        fields=[1],
    )
    dataset = lance.LanceDataset.commit(
        dataset,
        lance.LanceOperation.DataOverlay(
            [
                lance.LanceOperation.DataOverlayGroup(
                    0, [lance.LanceOperation.DataOverlayFile(newer, offsets=[1])]
                )
            ]
        ),
        read_version=dataset.version,
    )

    val = dataset.to_table().column("val").to_pylist()
    assert val[1] == 999  # newest overlay wins
    assert val[4] == 444  # only the older overlay covers offset 4


def test_data_overlay_sparse_per_field(
    tmp_path: Path, enable_unstable_data_overlay_files
):
    base_dir = tmp_path / "test"
    table = pa.table(
        {
            "id": pa.array(range(10), pa.int32()),
            "val": pa.array([i * 10 for i in range(10)], pa.int32()),
        }
    )
    dataset = lance.write_dataset(table, base_dir)

    # Sparse overlay: `id` covers offset {2}, `val` covers offset {3}. The value
    # file carries one value per field (rank 0 of each field's coverage).
    data_file = _write_overlay_file(
        dataset,
        base_dir,
        "sparse.lance",
        pa.table(
            {
                "id": pa.array([777], pa.int32()),
                "val": pa.array([330], pa.int32()),
            }
        ),
        fields=[0, 1],
    )
    assert data_file.fields == [0, 1]

    overlay = lance.LanceOperation.DataOverlayFile(data_file, offsets=[[2], [3]])
    op = lance.LanceOperation.DataOverlay(
        [lance.LanceOperation.DataOverlayGroup(0, [overlay])]
    )
    dataset = lance.LanceDataset.commit(dataset, op, read_version=dataset.version)

    result = dataset.to_table()
    assert result.column("id").to_pylist()[2] == 777
    assert result.column("val").to_pylist()[3] == 330
    # Fields resolve independently: id at offset 3 and val at offset 2 fall through.
    assert result.column("id").to_pylist()[3] == 3
    assert result.column("val").to_pylist()[2] == 20


def test_data_overlay_offsets_accept_bitmap(
    tmp_path: Path, enable_unstable_data_overlay_files
):
    from lance.bitmap import Bitmap

    base_dir = tmp_path / "test"
    table = pa.table(
        {
            "id": pa.array(range(10), pa.int32()),
            "val": pa.array([i * 10 for i in range(10)], pa.int32()),
        }
    )
    dataset = lance.write_dataset(table, base_dir)

    # Dense coverage as a single Bitmap.
    dense_file = _write_overlay_file(
        dataset,
        base_dir,
        "dense.lance",
        pa.table({"val": pa.array([111, 444], pa.int32())}),
        fields=[1],
    )
    dataset = lance.LanceDataset.commit(
        dataset,
        lance.LanceOperation.DataOverlay(
            [
                lance.LanceOperation.DataOverlayGroup(
                    0,
                    [
                        lance.LanceOperation.DataOverlayFile(
                            dense_file, offsets=Bitmap([1, 4])
                        )
                    ],
                )
            ]
        ),
        read_version=dataset.version,
    )
    result = dataset.to_table()
    assert result.column("val").to_pylist() == [0, 111, 20, 30, 444, 50, 60, 70, 80, 90]

    # Sparse coverage as a list of per-field iterables, mixing a Bitmap
    # with a plain list.
    sparse_file = _write_overlay_file(
        dataset,
        base_dir,
        "sparse.lance",
        pa.table(
            {
                "id": pa.array([777], pa.int32()),
                "val": pa.array([330], pa.int32()),
            }
        ),
        fields=[0, 1],
    )
    dataset = lance.LanceDataset.commit(
        dataset,
        lance.LanceOperation.DataOverlay(
            [
                lance.LanceOperation.DataOverlayGroup(
                    0,
                    [
                        lance.LanceOperation.DataOverlayFile(
                            sparse_file, offsets=[Bitmap([2]), [3]]
                        )
                    ],
                )
            ]
        ),
        read_version=dataset.version,
    )
    result = dataset.to_table()
    assert result.column("id").to_pylist()[2] == 777
    assert result.column("val").to_pylist()[3] == 330


def test_data_overlay_round_trips_through_fragment_metadata(
    tmp_path: Path, enable_unstable_data_overlay_files
):
    import json

    from lance.bitmap import Bitmap

    base_dir = tmp_path / "test"
    table = pa.table(
        {
            "id": pa.array(range(10), pa.int32()),
            "val": pa.array([i * 10 for i in range(10)], pa.int32()),
        }
    )
    dataset = lance.write_dataset(table, base_dir)

    data_file = _write_overlay_file(
        dataset,
        base_dir,
        "ov.lance",
        pa.table({"val": pa.array([111, 444], pa.int32())}),
        fields=[1],
    )
    overlay = lance.LanceOperation.DataOverlayFile(data_file, offsets=[1, 4])
    dataset = lance.LanceDataset.commit(
        dataset,
        lance.LanceOperation.DataOverlay(
            [lance.LanceOperation.DataOverlayGroup(0, [overlay])]
        ),
        read_version=dataset.version,
    )
    overlay_version = dataset.version

    # Reading the fragment surfaces its overlays, stamped with the commit version.
    metadata = dataset.get_fragments()[0].metadata
    assert len(metadata.overlays) == 1
    assert isinstance(metadata.overlays[0].offsets, Bitmap)
    assert metadata.overlays[0].offsets == [1, 4]
    assert metadata.overlays[0].committed_version == overlay_version

    # The overlays survive a JSON round-trip of the metadata.
    restored = lance.fragment.FragmentMetadata.from_json(json.dumps(metadata.to_json()))
    assert len(restored.overlays) == 1
    assert restored.overlays[0].offsets == [1, 4]
    assert restored.overlays[0].committed_version == overlay_version

    # A commit that round-trips the fragment (here an Overwrite) must keep the
    # overlays, so the overlay still resolves on read instead of being dropped.
    dataset = lance.LanceDataset.commit(
        dataset,
        lance.LanceOperation.Overwrite(dataset.schema, [restored]),
        read_version=dataset.version,
    )
    result = dataset.to_table()
    assert result.column("val").to_pylist() == [0, 111, 20, 30, 444, 50, 60, 70, 80, 90]
    assert result.column("id").to_pylist() == list(range(10))


def test_data_overlay_offsets_accept_one_shot_iterable(
    tmp_path: Path, enable_unstable_data_overlay_files
):
    # `offsets` is documented as an Iterable, so a generator must work. The
    # dense/sparse shape probe must not consume it before the sparse form is
    # resolved, or the first field's coverage would be silently dropped.
    base_dir = tmp_path / "test"
    dataset = lance.write_dataset(
        pa.table(
            {
                "id": pa.array([0, 1, 2], pa.int32()),
                "val": pa.array([0, 10, 20], pa.int32()),
            }
        ),
        base_dir,
    )
    data_file = _write_overlay_file(
        dataset,
        base_dir,
        "sparse.lance",
        pa.table(
            {
                "id": pa.array([777], pa.int32()),
                "val": pa.array([999], pa.int32()),
            }
        ),
        fields=[0, 1],
    )

    overlay = lance.LanceOperation.DataOverlayFile(
        data_file, offsets=(item for item in ([1], [2]))
    )
    dataset = lance.LanceDataset.commit(
        dataset,
        lance.LanceOperation.DataOverlay(
            [lance.LanceOperation.DataOverlayGroup(0, [overlay])]
        ),
        read_version=dataset.version,
    )

    result = dataset.to_table()
    assert result.column("id").to_pylist() == [0, 777, 2]
    assert result.column("val").to_pylist() == [0, 10, 999]


def test_data_overlay_rejects_invalid_one_shot_iterable(
    tmp_path: Path, enable_unstable_data_overlay_files
):
    # A one-shot iterable whose contents are invalid must be rejected at
    # commit time, not committed as empty coverage that only fails at read.
    base_dir = tmp_path / "test"
    dataset = lance.write_dataset(
        pa.table({"val": pa.array([0, 10, 20], pa.int32())}), base_dir
    )
    data_file = _write_overlay_file(
        dataset,
        base_dir,
        "invalid.lance",
        pa.table({"val": pa.array([999], pa.int32())}),
        fields=[0],
    )

    overlay = lance.LanceOperation.DataOverlayFile(data_file, offsets=iter([1, "bad"]))
    with pytest.raises(ValueError, match="offsets must be an iterable"):
        lance.LanceDataset.commit(
            dataset,
            lance.LanceOperation.DataOverlay(
                [lance.LanceOperation.DataOverlayGroup(0, [overlay])]
            ),
            read_version=dataset.version,
        )


def test_data_overlay_sparse_offsets_round_trip_through_json(
    tmp_path: Path, enable_unstable_data_overlay_files
):
    # `to_json` has to normalize per-field Bitmaps to plain lists, the same way
    # it does a dense one -- `json.dumps` cannot serialize a Bitmap.
    import json

    base_dir = tmp_path / "test"
    dataset = lance.write_dataset(
        pa.table(
            {
                "id": pa.array(range(4), pa.int32()),
                "val": pa.array([i * 10 for i in range(4)], pa.int32()),
            }
        ),
        base_dir,
    )
    data_file = _write_overlay_file(
        dataset,
        base_dir,
        "sparse.lance",
        pa.table(
            {
                "id": pa.array([777], pa.int32()),
                "val": pa.array([330], pa.int32()),
            }
        ),
        fields=[0, 1],
    )
    overlay = lance.LanceOperation.DataOverlayFile(data_file, offsets=[[2], [3]])
    dataset = lance.LanceDataset.commit(
        dataset,
        lance.LanceOperation.DataOverlay(
            [lance.LanceOperation.DataOverlayGroup(0, [overlay])]
        ),
        read_version=dataset.version,
    )

    metadata = dataset.get_fragments()[0].metadata
    assert metadata.to_json()["overlays"][0]["offsets"] == [[2], [3]]

    restored = lance.fragment.FragmentMetadata.from_json(json.dumps(metadata.to_json()))
    assert [list(o) for o in restored.overlays[0].offsets] == [[2], [3]]


@pytest.mark.parametrize(
    "offsets",
    [
        [1, 1],  # dense
        [[1, 1]],  # sparse
    ],
    ids=["dense", "sparse"],
)
def test_data_overlay_rejects_duplicate_offsets(
    tmp_path: Path, offsets, enable_unstable_data_overlay_files
):
    # Offsets map positionally to value rows: the smallest covered offset to
    # row 0, the next to row 1, and so on. A repeat would collapse into the
    # coverage set and shift every later offset onto the wrong row, so it must
    # be rejected rather than silently corrupting the mapping.
    base_dir = tmp_path / "test"
    dataset = lance.write_dataset(
        pa.table({"val": pa.array([0, 1, 2], pa.int32())}), base_dir
    )
    data_file = _write_overlay_file(
        dataset,
        base_dir,
        "ov.lance",
        pa.table({"val": pa.array([9, 9], pa.int32())}),
        fields=[0],
    )

    overlay = lance.LanceOperation.DataOverlayFile(data_file, offsets=offsets)
    with pytest.raises(ValueError, match="must not repeat an offset"):
        lance.LanceDataset.commit(
            dataset,
            lance.LanceOperation.DataOverlay(
                [lance.LanceOperation.DataOverlayGroup(0, [overlay])]
            ),
            read_version=dataset.version,
        )


@pytest.mark.parametrize(
    "offsets",
    [
        [-1],  # dense
        [[-1]],  # sparse
    ],
    ids=["dense", "sparse"],
)
def test_data_overlay_rejects_out_of_range_offsets(
    tmp_path: Path, offsets, enable_unstable_data_overlay_files
):
    # The shape is unambiguous here, so the error must name the bad value
    # rather than complaining about the shape.
    base_dir = tmp_path / "test"
    dataset = lance.write_dataset(
        pa.table({"val": pa.array([0, 1, 2], pa.int32())}), base_dir
    )
    data_file = _write_overlay_file(
        dataset,
        base_dir,
        "ov.lance",
        pa.table({"val": pa.array([9], pa.int32())}),
        fields=[0],
    )

    overlay = lance.LanceOperation.DataOverlayFile(data_file, offsets=offsets)
    with pytest.raises(ValueError, match="unsigned 32-bit integer, got -1"):
        lance.LanceDataset.commit(
            dataset,
            lance.LanceOperation.DataOverlay(
                [lance.LanceOperation.DataOverlayGroup(0, [overlay])]
            ),
            read_version=dataset.version,
        )


def test_data_overlay_accepts_empty_offsets(
    tmp_path: Path, enable_unstable_data_overlay_files
):
    # An empty iterable can't distinguish dense from sparse, and doesn't need
    # to: it covers no rows either way.
    base_dir = tmp_path / "test"
    dataset = lance.write_dataset(
        pa.table({"val": pa.array([0, 10, 20], pa.int32())}), base_dir
    )
    data_file = _write_overlay_file(
        dataset,
        base_dir,
        "empty.lance",
        # A Lance file needs at least one row to carry a schema; the empty
        # coverage means no row of it is ever read.
        pa.table({"val": pa.array([99], pa.int32())}),
        fields=[0],
    )

    overlay = lance.LanceOperation.DataOverlayFile(data_file, offsets=[])
    dataset = lance.LanceDataset.commit(
        dataset,
        lance.LanceOperation.DataOverlay(
            [lance.LanceOperation.DataOverlayGroup(0, [overlay])]
        ),
        read_version=dataset.version,
    )

    assert dataset.to_table().column("val").to_pylist() == [0, 10, 20]


def test_data_overlay_rejects_invalid_offsets(
    tmp_path: Path, enable_unstable_data_overlay_files
):
    base_dir = tmp_path / "test"
    table = pa.table({"val": pa.array([0, 1, 2], pa.int32())})
    dataset = lance.write_dataset(table, base_dir)
    data_file = _write_overlay_file(
        dataset,
        base_dir,
        "ov.lance",
        pa.table({"val": pa.array([9], pa.int32())}),
        fields=[0],
    )

    # offsets is neither an iterable of ints (dense) nor an iterable of int
    # iterables (sparse), so the coverage shape can't be resolved.
    with pytest.raises(ValueError, match="offsets must be an iterable"):
        lance.LanceDataset.commit(
            dataset,
            lance.LanceOperation.DataOverlay(
                [
                    lance.LanceOperation.DataOverlayGroup(
                        0,
                        [
                            lance.LanceOperation.DataOverlayFile(
                                data_file, offsets=[0, [1]]
                            )
                        ],
                    )
                ]
            ),
            read_version=dataset.version,
        )


@pytest.mark.parametrize(
    "offsets",
    [
        [2, 1],  # dense, descending
        [[2, 1]],  # sparse, descending
    ],
)
def test_data_overlay_accepts_any_offset_order(
    tmp_path: Path, offsets, enable_unstable_data_overlay_files
):
    """Offsets are always resolved in ascending order (the smallest covered
    offset maps to value-file row 0, the next-smallest to row 1, ...)
    regardless of what order the caller lists them in — an out-of-order list
    is accepted and resolves identically to a pre-sorted one."""
    base_dir = tmp_path / "test"
    table = pa.table({"val": pa.array([0, 1, 2], pa.int32())})
    dataset = lance.write_dataset(table, base_dir)
    data_file = _write_overlay_file(
        dataset,
        base_dir,
        "ov.lance",
        pa.table({"val": pa.array([100, 200], pa.int32())}),
        fields=[0],
    )

    overlay = lance.LanceOperation.DataOverlayFile(data_file, offsets=offsets)
    dataset = lance.LanceDataset.commit(
        dataset,
        lance.LanceOperation.DataOverlay(
            [lance.LanceOperation.DataOverlayGroup(0, [overlay])]
        ),
        read_version=dataset.version,
    )

    result = dataset.to_table().column("val").to_pylist()
    # rank 0 (offset 1) -> value row 0 (100); rank 1 (offset 2) -> value row 1 (200)
    assert result[1] == 100
    assert result[2] == 200


def _overlay_writer_dataset(base_dir: Path):
    """Two 5-row fragments of `id`, `val` and nullable `tag`."""
    table = pa.table(
        {
            "id": pa.array(range(10), pa.int32()),
            "val": pa.array([i * 10 for i in range(10)], pa.int32()),
            "tag": pa.array([f"t{i}" for i in range(10)]),
        }
    )
    dataset = lance.write_dataset(table, base_dir, max_rows_per_file=5)
    assert len(dataset.get_fragments()) == 2
    return dataset


def _rowaddrs(fragment, offsets: List[int]) -> pa.Array:
    """The `_rowaddr` of the given physical offsets within `fragment`."""
    addrs = fragment.to_table(columns=[], with_row_address=True)["_rowaddr"]
    return pa.array([addrs[o].as_py() for o in offsets], pa.uint64())


def _overlay_files_on_disk(base_dir: Path, dataset) -> set:
    base_files = {
        os.path.basename(f.path)
        for frag in dataset.get_fragments()
        for f in frag.metadata.files
    }
    return {p.name for p in (base_dir / "data").iterdir()} - base_files


def test_overlay_writer_sparse_across_fragments(
    tmp_path: Path, enable_unstable_data_overlay_files
):
    """One writer per fragment stages a sparse overlay (different rows per
    column, one written to NULL); both groups commit in a single DataOverlay
    operation and resolve on scan, filter and take."""
    base_dir = tmp_path / "test"
    dataset = _overlay_writer_dataset(base_dir)
    read_version = dataset.version

    groups = []
    for fragment in dataset.get_fragments():
        with fragment.write_overlay(["val", "tag"]) as writer:
            # `val` at offsets 1 and 3, spread over two batches; `tag` at 3 -> NULL.
            writer.write_batch(
                pa.table(
                    {
                        "_rowaddr": _rowaddrs(fragment, [1]),
                        "val": pa.array([-1], pa.int32()),
                    }
                )
            )
            writer.write_batch(
                pa.table(
                    {
                        "_rowaddr": _rowaddrs(fragment, [3]),
                        "val": pa.array([-3], pa.int32()),
                        "tag": pa.array([None], pa.string()),
                    }
                )
            )
            group = writer.finish()
        assert isinstance(group, lance.LanceOperation.DataOverlayGroup)
        assert group.fragment_id == fragment.fragment_id
        # Coverage differs per field, so the writer emitted sparse coverage.
        (overlay,) = group.overlays
        assert [list(bm) for bm in overlay.offsets] == [[1, 3], [3]]
        assert overlay.data_file.fields == [1, 2]
        groups.append(group)

    dataset = lance.LanceDataset.commit(
        dataset, lance.LanceOperation.DataOverlay(groups), read_version=read_version
    )

    expected_val = [
        -1 if i % 5 == 1 else -3 if i % 5 == 3 else i * 10 for i in range(10)
    ]
    expected_tag = [None if i % 5 == 3 else f"t{i}" for i in range(10)]
    result = dataset.to_table()
    assert result.column("id").to_pylist() == list(range(10))
    assert result.column("val").to_pylist() == expected_val
    assert result.column("tag").to_pylist() == expected_tag
    assert dataset.to_table(filter="val < 0").column("id").to_pylist() == [1, 3, 6, 8]
    assert dataset.take([3, 8], columns=["val", "tag"]).to_pydict() == {
        "val": [-3, -3],
        "tag": [None, None],
    }
    for fragment in dataset.get_fragments():
        assert len(fragment.metadata.overlays) == 1
    # The only extra files in data/ are the two committed overlays.
    assert len(_overlay_files_on_disk(base_dir, dataset)) == 2


def test_overlay_writer_dense_when_columns_share_rows(
    tmp_path: Path, enable_unstable_data_overlay_files
):
    base_dir = tmp_path / "test"
    dataset = _overlay_writer_dataset(base_dir)
    fragment = dataset.get_fragment(1)

    writer = fragment.write_overlay(["tag", "val"])
    writer.write_batch(
        pa.record_batch(
            {
                "_rowaddr": _rowaddrs(fragment, [0, 4]),
                "val": pa.array([100, 400], pa.int32()),
                "tag": pa.array(["a", "e"]),
            }
        )
    )
    group = writer.finish()
    (overlay,) = group.overlays
    # Identical coverage collapses into one shared (dense) offset set.
    assert isinstance(overlay.offsets, Bitmap)
    assert list(overlay.offsets) == [0, 4]
    # Columns follow the declared order, not the batch order.
    assert overlay.data_file.fields == [2, 1]

    dataset = lance.LanceDataset.commit(
        dataset, lance.LanceOperation.DataOverlay([group]), read_version=dataset.version
    )
    result = dataset.to_table()
    assert result.column("val").to_pylist()[5:] == [100, 60, 70, 80, 400]
    assert result.column("tag").to_pylist()[5:] == ["a", "t6", "t7", "t8", "e"]


def test_overlay_writer_finish_without_writes_returns_none(
    tmp_path: Path, enable_unstable_data_overlay_files
):
    base_dir = tmp_path / "test"
    dataset = _overlay_writer_dataset(base_dir)
    writer = dataset.get_fragment(0).write_overlay(["val"])
    assert writer.finish() is None
    assert _overlay_files_on_disk(base_dir, dataset) == set()
    with pytest.raises(RuntimeError, match="already been finished"):
        writer.finish()


def test_overlay_writer_drop_discards_staged_file_when_cancelled(
    tmp_path: Path, enable_unstable_data_overlay_files
):
    dataset = _overlay_writer_dataset(tmp_path)
    writer = dataset.get_fragment(0).write_overlay(["val"])
    assert _overlay_files_on_disk(tmp_path, dataset)

    token = lance.CancelToken()
    token.cancel()
    with token:
        del writer
    assert _overlay_files_on_disk(tmp_path, dataset) == set()


def test_overlay_writer_abort_discards_staged_file(
    tmp_path: Path, enable_unstable_data_overlay_files
):
    base_dir = tmp_path / "test"
    dataset = _overlay_writer_dataset(base_dir)
    fragment = dataset.get_fragment(0)

    with pytest.raises(ZeroDivisionError):
        with fragment.write_overlay(["val"]) as writer:
            writer.write_batch(
                pa.record_batch(
                    {
                        "_rowaddr": _rowaddrs(fragment, [2]),
                        "val": pa.array([222], pa.int32()),
                    }
                )
            )
            1 / 0
    assert _overlay_files_on_disk(base_dir, dataset) == set()
    with pytest.raises(RuntimeError, match="already been finished or aborted"):
        writer.write_batch(
            pa.record_batch(
                {
                    "_rowaddr": _rowaddrs(fragment, [2]),
                    "val": pa.array([222], pa.int32()),
                }
            )
        )
    # Leaving the block without finish() also discards the staged file.
    with fragment.write_overlay(["val"]) as writer:
        writer.write_batch(
            pa.record_batch(
                {
                    "_rowaddr": _rowaddrs(fragment, [2]),
                    "val": pa.array([222], pa.int32()),
                }
            )
        )
    assert _overlay_files_on_disk(base_dir, dataset) == set()
    writer.abort()  # no-op once aborted


@pytest.mark.parametrize(
    "columns, match",
    [
        ([], "at least one column"),
        (["missing"], "missing"),
        (["_rowaddr"], "system column '_rowaddr'"),
    ],
)
def test_overlay_writer_rejects_unknown_columns(
    tmp_path: Path, columns, match, enable_unstable_data_overlay_files
):
    dataset = _overlay_writer_dataset(tmp_path / "test")
    with pytest.raises(ValueError, match=match):
        dataset.get_fragment(0).write_overlay(columns)


def _bad_overlay_batch(case: str, fragment, other_fragment) -> pa.RecordBatch:
    """A batch violating one writer invariant; the writer declared only `val`."""
    val = pa.array([1], pa.int32())
    first = _rowaddrs(fragment, [0])
    if case == "missing_rowaddr":
        return pa.record_batch({"val": val})
    if case == "rowaddr_not_uint64":
        return pa.record_batch({"_rowaddr": pa.array([1], pa.int64()), "val": val})
    if case == "null_rowaddr":
        return pa.record_batch({"_rowaddr": pa.array([None], pa.uint64()), "val": val})
    if case == "foreign_fragment":
        return pa.record_batch({"_rowaddr": _rowaddrs(other_fragment, [0]), "val": val})
    if case == "out_of_range_offset":
        past_end = pa.array([first[0].as_py() + fragment.physical_rows], pa.uint64())
        return pa.record_batch({"_rowaddr": past_end, "val": val})
    if case == "descending_rowaddrs":
        return pa.record_batch(
            {
                "_rowaddr": _rowaddrs(fragment, [3, 1]),
                "val": pa.array([3, 1], pa.int32()),
            }
        )
    if case == "undeclared_column":
        return pa.record_batch({"_rowaddr": first, "val": val, "tag": pa.array(["x"])})
    if case == "wrong_type":
        return pa.record_batch({"_rowaddr": first, "val": pa.array([1], pa.int64())})
    raise AssertionError(f"unknown case {case}")


@pytest.mark.parametrize(
    "case, match",
    [
        ("missing_rowaddr", "_rowaddr"),
        ("rowaddr_not_uint64", "UInt64"),
        ("null_rowaddr", "null"),
        ("foreign_fragment", "fragment"),
        ("out_of_range_offset", "physical rows"),
        ("descending_rowaddrs", "strictly ascend"),
        ("undeclared_column", "tag"),
        ("wrong_type", "val"),
    ],
)
def test_overlay_writer_rejects_invalid_batches(
    tmp_path: Path, case, match, enable_unstable_data_overlay_files
):
    """Every invariant the Rust writer enforces surfaces as a ValueError, and a
    rejected batch leaves the writer usable."""
    base_dir = tmp_path / "test"
    dataset = _overlay_writer_dataset(base_dir)
    fragment, other_fragment = dataset.get_fragments()
    writer = fragment.write_overlay(["val"])

    with pytest.raises(ValueError, match=match):
        writer.write_batch(_bad_overlay_batch(case, fragment, other_fragment))

    writer.write_batch(
        pa.record_batch(
            {"_rowaddr": _rowaddrs(fragment, [2]), "val": pa.array([2], pa.int32())}
        )
    )
    group = writer.finish()
    assert list(group.overlays[0].offsets) == [2]
    assert _overlay_files_on_disk(base_dir, dataset) == {
        os.path.basename(group.overlays[0].data_file.path)
    }


def test_overlay_writer_rejects_offsets_descending_across_batches(
    tmp_path: Path, enable_unstable_data_overlay_files
):
    dataset = _overlay_writer_dataset(tmp_path / "test")
    fragment = dataset.get_fragment(0)
    writer = fragment.write_overlay(["val"])
    writer.write_batch(
        pa.record_batch(
            {"_rowaddr": _rowaddrs(fragment, [2]), "val": pa.array([2], pa.int32())}
        )
    )
    with pytest.raises(ValueError, match="strictly ascend"):
        writer.write_batch(
            pa.record_batch(
                {"_rowaddr": _rowaddrs(fragment, [2]), "val": pa.array([2], pa.int32())}
            )
        )
    writer.abort()


def test_schema_project_drop_column(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100, 200), "b": range(300, 400)})
    base_dir = tmp_path / "test"

    dataset = lance.write_dataset(table, base_dir)

    schema = pa.Table.from_pydict({"a": range(1)}).schema
    lance_schema = LanceSchema.from_pyarrow(schema)

    project = lance.LanceOperation.Project(lance_schema)
    dataset = lance.LanceDataset.commit(dataset, project, read_version=1)

    tbl = dataset.to_table()

    expected = pa.Table.from_pydict(
        {
            "a": list(range(100, 200)),
        }
    )
    assert tbl == expected


def test_schema_project_rename_column(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100, 200), "b": range(300, 400)})
    base_dir = tmp_path / "test"

    dataset = lance.write_dataset(table, base_dir)

    schema = pa.Table.from_pydict({"c": range(1), "d": range(1)}).schema
    lance_schema = LanceSchema.from_pyarrow(schema)

    project = lance.LanceOperation.Project(lance_schema)
    dataset = lance.LanceDataset.commit(dataset, project, read_version=1)

    tbl = dataset.to_table()

    expected = pa.Table.from_pydict(
        {
            "c": list(range(100, 200)),
            "d": list(range(300, 400)),
        }
    )
    assert tbl == expected


def test_schema_project_swap_column(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100, 200), "b": range(300, 400)})
    base_dir = tmp_path / "test"

    dataset = lance.write_dataset(table, base_dir)

    schema = pa.Table.from_pydict({"b": range(1), "a": range(1)}).schema
    lance_schema = LanceSchema.from_pyarrow(schema)

    project = lance.LanceOperation.Project(lance_schema)
    dataset = lance.LanceDataset.commit(dataset, project, read_version=1)

    tbl = dataset.to_table()

    expected = pa.Table.from_pydict(
        {
            "b": list(range(100, 200)),
            "a": list(range(300, 400)),
        }
    )
    assert tbl == expected


def test_empty_structs(tmp_path):
    schema = pa.schema([pa.field("id", pa.int32()), pa.field("empties", pa.struct([]))])
    table = pa.table({"id": [0, 1, 2], "empties": [{}] * 3}, schema=schema)
    ds = lance.write_dataset(table, tmp_path)
    res = ds.take([2, 0, 1])
    assert res.num_rows == 3
    assert res == table.take([2, 0, 1])


def test_create_table_from_pylist(tmp_path):
    data = [
        {"foo": 1, "bar": "one"},
        {"foo": 3, "bar": "three"},
    ]
    ds = lance.write_dataset(data, tmp_path)

    assert ds.to_table() == pa.Table.from_pylist(data)


@pytest.mark.parametrize("operation", ["create", "append", "merge"])
@pytest.mark.parametrize(
    "first",
    [{"id": 1}, {"id": 1, "score": None}, {"id": 1, "score": None, "label": None}],
    ids=["late_keys", "equal_width_different_keys", "complete_first_row"],
)
def test_pylist_keeps_keys_from_later_rows(tmp_path, operation, first):
    rows = [first.copy(), {"id": 2, "score": 42}, {"id": 3, "label": "new"}]
    expected = pa.table(
        {"id": [1, 2, 3], "score": [None, 42, None], "label": [None, None, "new"]}
    )

    if operation == "create":
        ds = lance.write_dataset(rows, tmp_path, max_rows_per_file=2)
    elif operation == "append":
        ds = lance.write_dataset(expected.slice(0, 0), tmp_path)
        ds.insert(rows)
    else:
        original = pa.table(
            {"id": [1, 2, 3], "score": [None, 10, None], "label": [None, None, "old"]}
        )
        ds = lance.write_dataset(original, tmp_path)
        ds.merge_insert("id").when_matched_update_all().execute(rows)

    assert ds.to_table().sort_by("id") == expected
    assert rows[0] == first


def test_pylist_with_schema_ignores_extra_keys(tmp_path):
    rows = [{"id": 1}, {"id": 2, "score": 42, "other": 5}]
    schema = pa.schema([("score", pa.int32()), ("id", pa.int64())])
    ds = lance.write_dataset(rows, tmp_path, schema=schema)
    assert ds.to_table() == pa.Table.from_pylist(rows, schema=schema)


@pytest.mark.parametrize(
    "dat",
    [
        {"foo": [1, 3], "bar": ["one", "three"]},
        {
            "foo": pa.chunked_array([[1], [2, 3]]),
            "bar": pa.chunked_array([["one", None], ["three"]]),
            "flag": [True, False, True],
        },
    ],
    ids=["lists", "chunked"],
)
def test_create_table_from_pydict(tmp_path, dat):
    ds = lance.write_dataset(dat, tmp_path, max_rows_per_file=2)
    assert ds.to_table() == pa.Table.from_pydict(dat)


def test_metadata_cache_size(tmp_path):
    lance.write_dataset(pa.table({"id": [1, 2, 3]}), tmp_path / "test")

    ds = lance.dataset(tmp_path / "test")
    ds.to_table()  # Populate cache
    default_size = ds.session().size_bytes()
    assert default_size > 0

    ds = lance.dataset(tmp_path / "test", metadata_cache_size_bytes=0)
    ds.to_table()  # Attempt to populate cache (should be limited by 0 size)
    zero_cache_size = ds.session().size_bytes()

    # With zero cache size, session should be smaller than default
    # (it won't be exactly 0 due to struct overhead)
    assert zero_cache_size < default_size


def test_dataset_sql_hybrid_snapshot(tmp_path: Path):
    schema = pa.schema(
        [
            ("id", pa.int32()),
            ("body", pa.string()),
            ("vec", pa.list_(pa.float32(), 2)),
            lance.blob_field("payload"),
        ]
    )
    rows = pa.Table.from_arrays(
        [
            pa.array([0, 1, 2, 3]),
            pa.array(["quiet", "lake", "lake lake", "other"]),
            pa.array([[0, 0], [1, 0], [3, 0], [8, 0]], type=schema.field("vec").type),
            lance.blob_array([b"a", b"bb", b"cc", b"d"]),
        ],
        schema=schema,
    )
    ds = lance.write_dataset(
        rows,
        tmp_path / "docs",
        max_rows_per_file=2,
        enable_stable_row_ids=True,
        data_storage_version="2.2",
    )
    ds.create_scalar_index("body", "INVERTED")
    ds.optimize.compact_files(target_rows_per_fragment=16)
    snapshot = lance.dataset(ds.uri, version=ds.version)
    ds.delete("id = 1")

    relation = """hybrid('datafusion.public."Docs"', '{"column":"vec","q":[0,0]}',
        '{"match":{"column":"body","terms":"lake"}}',
        '{"vector_candidates":2,"fts_candidates":2,"limit":3,
          "filter":"payload[''size''] = 2"}')"""
    sql = f"SELECT id, payload FROM {relation} ORDER BY _relevance_score DESC, id"
    batches = (
        snapshot.sql(sql)
        .table_name('"Docs"')
        .with_row_id()
        .with_row_addr()
        .blob_handling("all_binary")
        .batch_size(1)
        .build()
        .to_batch_records()
    )
    assert all(batch.num_rows <= 1 for batch in batches)
    result = pa.Table.from_batches(batches)
    assert result["id"].to_pylist() == [1, 2]
    assert result["payload"].to_pylist() == [b"bb", b"cc"]
    scanned = snapshot.to_table(columns=["id"], with_row_id=True, with_row_address=True)
    identity = {r["id"]: (r["_rowid"], r["_rowaddr"]) for r in scanned.to_pylist()}
    assert [(r["_rowid"], r["_rowaddr"]) for r in result.to_pylist()] == [
        identity[1],
        identity[2],
    ]


@pytest.mark.parametrize("columns", [["_rowaddr"], ["id", "_rowaddr"]])
def test_dataset_sql_hybrid_legacy_addresses(tmp_path: Path, columns):
    data = pa.table(
        {
            "id": [0, 1, 2, 3],
            "body": ["quiet", "lake", "lake lake", "other"],
            "vec": pa.array(
                [[0, 0], [1, 0], [3, 0], [8, 0]], type=pa.list_(pa.float32(), 2)
            ),
        }
    )
    ds = lance.write_dataset(
        data,
        tmp_path / "docs",
        data_storage_version="0.1",
        max_rows_per_file=2,
        enable_stable_row_ids=True,
    )
    ds.create_scalar_index("body", "INVERTED")
    sql = f"""SELECT {", ".join(columns)} FROM hybrid(
        'dataset', '{{"column":"vec","q":[0,0]}}',
        '{{"match":{{"column":"body","terms":"lake"}}}}',
        '{{"vector_candidates":2,"fts_candidates":2,"limit":3}}') ORDER BY _rowaddr"""
    expected = ds.to_table(columns=["id"], filter="id < 3", with_row_address=True)
    actual = ds.sql(sql).with_row_addr().build().to_batch_records()
    assert pa.Table.from_batches(actual).equals(
        expected.sort_by("_rowaddr").select(columns)
    )


def test_dataset_sql(tmp_path: Path):
    table = pa.table({"id": [1, 2, 3], "value": ["a", "b", "c"]})
    ds = lance.write_dataset(table, tmp_path / "test")

    query = ds.sql("SELECT * FROM test WHERE id > 1").table_name("test").build()

    result = query.to_batch_records()
    expected = pa.table({"id": [2, 3], "value": ["b", "c"]})
    assert pa.Table.from_batches(result) == expected

    stream_result = (
        ds.sql("SELECT value FROM test WHERE id = 1")
        .table_name("test")
        .build()
        .to_stream_reader()
    )
    batches = list(stream_result)
    assert len(batches) == 1
    assert batches[0].to_pydict() == {"value": ["a"]}

    complex_query = ds.sql("""
                           SELECT id as user_id, UPPER(value) as val
                           FROM dataset
                           WHERE id BETWEEN 1 AND 3
                           """).build()
    complex_result = complex_query.to_batch_records()
    expected_complex = pa.table({"user_id": [1, 2, 3], "val": ["A", "B", "C"]})
    assert pa.Table.from_batches(complex_result) == expected_complex


@pytest.mark.parametrize("result_method", ["to_batch_records", "to_stream_reader"])
@pytest.mark.parametrize("parameter_form", ["positional", "named", "record_batch"])
@pytest.mark.parametrize("register_ids", [False, True])
def test_dataset_sql_parameters(
    tmp_path: Path, result_method, parameter_form, register_ids
):
    key = "O'Reilly' OR 1=1 -- $1"
    table = pa.table({"id": [1, 2, 3, 4], "value": ["other", key, None, key]})
    ds = lance.write_dataset(
        table, tmp_path / "test", max_rows_per_file=2, max_rows_per_group=2
    )
    if parameter_form == "positional":
        parameters = [2, key]
        lower, value = "$1", "$2"
    else:
        parameters = {"lower": 2, "value": key}
        if parameter_form == "record_batch":
            parameters = pa.record_batch({name: [v] for name, v in parameters.items()})
        lower, value = "$lower", "$value"
    sql = (
        f"SELECT id, {value} AS bound_value, '$1' AS literal FROM test "
        f"WHERE id >= {lower} AND (value = {value} OR value = {value})"
    )
    if register_ids:
        sql += f" AND id IN (SELECT id FROM ids WHERE id >= {lower})"
    builder = ds.sql(sql + " ORDER BY id", parameters=parameters).table_name("test")
    if register_ids:
        builder.register_arrow("ids", pa.table({"id": [1, 4, 99]}))
    query = builder.with_row_id().with_row_addr().batch_size(1).build()
    result = pa.Table.from_batches(list(getattr(query, result_method)()))
    expected_ids = [4] if register_ids else [2, 4]
    assert result["id"].to_pylist() == expected_ids
    assert result["bound_value"].to_pylist() == [key] * len(expected_ids)
    assert result["literal"].to_pylist() == ["$1"] * len(expected_ids)
    assert result["_rowid"].null_count == 0
    assert result["_rowaddr"].null_count == 0


def test_dataset_sql_parameters_count_and_replace(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"id": [1, 2, 3]}), tmp_path / "test")
    builder = ds.sql("SELECT count(*) AS n FROM dataset WHERE id = $1", parameters=[1])
    first = builder.build()
    second = builder.parameters((99,)).build()
    assert pa.Table.from_batches(first.to_batch_records()).to_pydict() == {"n": [1]}
    assert pa.Table.from_batches(second.to_batch_records()).to_pydict() == {"n": [0]}
    assert pa.Table.from_batches(first.to_batch_records()).to_pydict() == {"n": [1]}


@pytest.mark.parametrize(
    "value,arrow_type",
    [
        (None, pa.null()),
        (True, pa.bool_()),
        (3.5, pa.float64()),
        (b"bytes", pa.binary()),
        (date(2026, 1, 2), pa.date32()),
        (pa.scalar(42, pa.int32()), pa.int32()),
        (pa.scalar(None, pa.int64()), pa.int64()),
        (pa.scalar("text", pa.large_string()), pa.large_string()),
        (pa.scalar(b"bytes", pa.large_binary()), pa.large_binary()),
    ],
)
def test_dataset_sql_parameter_types(tmp_path: Path, value, arrow_type):
    ds = lance.write_dataset(pa.table({"id": [1]}), tmp_path / "test")
    result = pa.Table.from_batches(
        ds.sql("SELECT $1 AS value", parameters=[value]).build().to_batch_records()
    )
    assert result.column_names == ["value"]
    assert result["value"].combine_chunks() == pa.array([value], type=arrow_type)


def test_dataset_sql_null_parameter(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"id": [1, None]}), tmp_path / "test")
    result = pa.Table.from_batches(
        ds.sql("SELECT id FROM dataset WHERE id IS NOT DISTINCT FROM $1")
        .parameters([None])
        .build()
        .to_batch_records()
    )
    assert result.to_pydict() == {"id": [None]}


@pytest.mark.parametrize(
    "dtype",
    [pa.list_(pa.int32()), pa.large_list(pa.int64()), pa.list_(pa.float32(), 2)],
)
def test_dataset_sql_null_list_parameter(tmp_path: Path, dtype):
    values = pa.array([[1, 2], None], type=dtype)
    ds = lance.write_dataset(pa.table({"v": values}), tmp_path, max_rows_per_file=1)
    missing = ds.to_table()["v"][1]

    query = ds.sql("SELECT $v AS v", parameters={"v": missing}).build()
    result = query.to_stream_reader().read_all()

    assert result["v"].combine_chunks() == values.slice(1)


@pytest.mark.parametrize(
    "sql,parameters,message",
    [
        ("SELECT id FROM dataset WHERE id = $1", None, "Placeholder.*not provided"),
        ("SELECT $1", [], "No value found for placeholder with id \\$1"),
        ("SELECT $missing", {}, "No value found for placeholder with name \\$missing"),
        ("SELECT id + $1 FROM dataset", [True], "type"),
    ],
)
def test_dataset_sql_invalid_bindings(tmp_path: Path, sql, parameters, message):
    ds = lance.write_dataset(pa.table({"id": [1]}), tmp_path / "test")
    with pytest.raises(ValueError, match=message):
        ds.sql(sql, parameters=parameters).build().to_batch_records()


@pytest.mark.parametrize("parameters", ["text", b"bytes", bytearray(b"bytes"), 1])
def test_dataset_sql_invalid_parameter_container(tmp_path: Path, parameters):
    ds = lance.write_dataset(pa.table({"id": [1]}), tmp_path / "test")
    with pytest.raises(TypeError, match="SQL parameters must be"):
        ds.sql("SELECT $1", parameters=parameters)


@pytest.mark.parametrize("values", [[], [1, 2]])
def test_dataset_sql_invalid_parameter_batch(tmp_path: Path, values):
    ds = lance.write_dataset(pa.table({"id": [1]}), tmp_path / "test")
    parameters = pa.record_batch({"value": values})
    with pytest.raises(ValueError, match="must have exactly one row"):
        ds.sql("SELECT $value", parameters=parameters)


def test_dataset_sql_duplicate_parameter_names(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"id": [1]}), tmp_path / "test")
    parameters = pa.record_batch([[1], [2]], names=["value", "value"])
    with pytest.raises(ValueError, match='duplicate column name "value"'):
        ds.sql("SELECT $value", parameters=parameters)


@pytest.mark.parametrize("as_reader", [False, True], ids=["table", "reader"])
def test_dataset_sql_register_arrow(tmp_path: Path, as_reader: bool):
    table = pa.table({"id": [1, 2, 3, 4, 5], "value": ["a", "b", "c", "d", "e"]})
    ds = lance.write_dataset(table, tmp_path / "test")

    # A subset of ids to join against, including one id (99) not in the dataset.
    # Exercise both accepted input forms: a pyarrow Table and a RecordBatchReader.
    ids = pa.table({"id": [4, 2, 99]})
    data = ids.to_reader() if as_reader else ids

    result = (
        ds.sql("SELECT id FROM t WHERE id IN (SELECT id FROM ids) ORDER BY id")
        .table_name("t")
        .register_arrow("ids", data)
        .build()
        .to_batch_records()
    )

    # Only the intersection, in ascending order.
    expected = pa.table({"id": [2, 4]})
    assert pa.Table.from_batches(result) == expected


@pytest.mark.parametrize("name", ["t", "T", '"t"'], ids=["exact", "case", "quoted"])
def test_dataset_sql_register_arrow_table_name_collision(tmp_path: Path, name: str):
    table = pa.table({"id": [1, 2, 3]})
    ds = lance.write_dataset(table, tmp_path / "test")

    # A registered name that resolves to the query's own table name would hide the
    # dataset. The check lives in the Rust builder, which runs when the query is
    # executed rather than when build() returns, so build() itself succeeds.
    builder = (
        ds.sql("SELECT id FROM t")
        .table_name("t")
        .register_arrow(name, pa.table({"id": [4]}))
    )
    query = builder.build()

    # to_batch_records surfaces Lance errors as ValueError, to_stream_reader as OSError.
    with pytest.raises(ValueError, match="resolves to"):
        query.to_batch_records()
    with pytest.raises(OSError, match="resolves to"):
        builder.build().to_stream_reader()


def test_dataset_sql_register_arrow_empty(tmp_path: Path):
    table = pa.table({"id": [1, 2, 3]})
    ds = lance.write_dataset(table, tmp_path / "test")

    # An empty relation has no batches to derive a schema from, so registration
    # raises (translated to ValueError by the PyO3 binding).
    schema = pa.schema([("id", pa.int64())])
    empty = pa.RecordBatchReader.from_batches(schema, [])
    with pytest.raises(ValueError):
        ds.sql("SELECT id FROM ids").table_name("t").register_arrow("ids", empty)


def test_dataset_sql_batch_size_rows(tmp_path: Path):
    table = pa.table({"id": range(50)})
    ds = lance.write_dataset(table, tmp_path / "test_sql_batch_size_rows")

    batches = list(
        ds.sql("SELECT * FROM dataset").batch_size(7).build().to_stream_reader()
    )

    assert sum(batch.num_rows for batch in batches) == 50
    assert all(batch.num_rows <= 7 for batch in batches)


@pytest.mark.parametrize("batch_size", [0, 2**32])
def test_dataset_sql_rejects_invalid_batch_size(tmp_path: Path, batch_size: int):
    ds = lance.write_dataset(
        pa.table({"id": range(3)}), tmp_path / "test_sql_invalid_batch_size"
    )

    with pytest.raises(ValueError, match="batch_size must be between 1 and 4294967295"):
        (
            ds.sql("SELECT * FROM dataset")
            .batch_size(batch_size)
            .build()
            .to_batch_records()
        )


def test_file_reader_options(tmp_path: Path):
    """Test cache_repetition_index and validate_on_decode options"""
    # Create a dataset with large repetitive strings to test cache_repetition_index
    # Using large strings to ensure repetition index is used
    large_string = "x" * 1000
    table = pa.table(
        {
            "id": range(10000),
            "text": [large_string] * 10000,  # Highly repetitive column
            "unique": [f"unique_{i}" for i in range(10000)],  # Non-repetitive column
        }
    )
    lance.write_dataset(table, tmp_path / "test")

    # Test cache_repetition_index reduces I/O operations
    # First read without cache
    dataset_no_cache = lance.dataset(
        tmp_path / "test", read_params={"cache_repetition_index": False}
    )
    iops_before = lance.iops_counter()
    result1 = dataset_no_cache.scanner(columns=["text"]).to_table()
    iops_without_cache = lance.iops_counter() - iops_before
    assert result1.num_rows == 10000

    # Second read with cache enabled
    dataset_with_cache = lance.dataset(
        tmp_path / "test", read_params={"cache_repetition_index": True}
    )
    iops_before = lance.iops_counter()
    result2 = dataset_with_cache.scanner(columns=["text"]).to_table()
    iops_with_cache = lance.iops_counter() - iops_before
    assert result2.num_rows == 10000

    # With cache, we should see fewer I/O operations for repetitive data
    # The difference might be small for small datasets, but should be measurable
    assert iops_with_cache <= iops_without_cache

    # Test validate_on_decode option
    # For now just verify it doesn't break normal operation
    dataset_validate = lance.dataset(
        tmp_path / "test", read_params={"validate_on_decode": True}
    )
    result3 = dataset_validate.to_table()
    assert result3.num_rows == 10000

    # Test both options together
    dataset_both = lance.dataset(
        tmp_path / "test",
        read_params={"cache_repetition_index": True, "validate_on_decode": False},
    )
    result4 = dataset_both.to_table()
    assert result4.num_rows == 10000

    # Test that scanner inherits options from dataset
    dataset_inherit = lance.dataset(
        tmp_path / "test",
        read_params={"cache_repetition_index": True, "validate_on_decode": True},
    )
    scanner = dataset_inherit.scanner()
    result5 = scanner.to_table()
    assert result5.num_rows == 10000

    # Verify the scanner is using the same options by checking I/O pattern
    iops_before = lance.iops_counter()
    scanner2 = dataset_inherit.scanner(columns=["text"])
    result6 = scanner2.to_table()
    assert result6.num_rows == 10000
    iops_scanner = lance.iops_counter() - iops_before

    # Scanner with inherited cache option should have similar I/O pattern as
    # direct dataset read
    assert iops_scanner <= iops_without_cache


def test_transaction_audit_fields(tmp_path):
    import uuid

    from lance.mem_wal import CompactedSsTable

    dataset = lance.write_dataset(pa.table({"id": [1, 2]}), tmp_path / "base")
    dataset = lance.write_dataset(
        pa.table({"id": [3, 4]}), tmp_path / "base", mode="append"
    )

    shard_id = str(uuid.uuid4())
    recorded = lance.LanceOperation.UpdateMemWalState(
        compacted_sstables=[CompactedSsTable(shard_id, 3)]
    )
    with pytest.raises(OSError, match="Stale MemWAL"):
        lance.LanceDataset.commit(
            dataset,
            lance.Transaction(read_version=dataset.version, operation=recorded),
        )

    update = lance.LanceOperation.Update(
        compacted_sstables=[CompactedSsTable(shard_id, 1)]
    )
    with pytest.raises(OSError, match="mem_wal_dir_id"):
        lance.LanceDataset.commit(
            dataset,
            lance.Transaction(read_version=dataset.version, operation=update),
        )

    dataset.initialize_mem_wal(unsharded=True)
    dir_id = dataset.mem_wal_index_details()["dir_id"]
    empty = lance.LanceOperation.UpdateMemWalState(dir_id=dir_id)
    tagged = lance.Transaction(
        read_version=dataset.version, operation=empty, tag="audit-window"
    )
    dataset = lance.LanceDataset.commit(dataset, tagged)
    read_back = dataset.read_transaction(dataset.version)
    assert read_back.tag == "audit-window"
    assert isinstance(read_back.operation, lance.LanceOperation.UpdateMemWalState)
    assert list(read_back.operation.compacted_sstables) == []
    assert read_back.operation.dir_id == dir_id

    dataset.optimize.compact_files()
    rewrite = dataset.read_transaction(dataset.version)
    assert isinstance(rewrite.operation, lance.LanceOperation.Rewrite)
    assert rewrite.operation.frag_reuse_index is None


def test_read_transaction_properties(tmp_path):
    """Test retrieving properties from transactions at different versions."""
    # Create schema and data for the dataset
    schema = pa.schema([pa.field("id", pa.int32()), pa.field("value", pa.string())])

    # First batch with properties
    batch1 = pa.RecordBatch.from_arrays(
        [pa.array([1, 2, 3]), pa.array(["a", "b", "c"])], schema=schema
    )

    # Create the first version with properties
    properties1 = {
        LANCE_COMMIT_MESSAGE_KEY: "First commit",
        "custom_prop": "custom_value",
    }

    dataset = lance.write_dataset(batch1, tmp_path, transaction_properties=properties1)
    mytrans = dataset.read_transaction(1)
    print(mytrans)

    # Test retrieving properties from the first version
    transaction = dataset.read_transaction(1)
    props = transaction.transaction_properties
    assert props.get(LANCE_COMMIT_MESSAGE_KEY) == "First commit"
    assert props.get("custom_prop") == "custom_value"

    # Create a second batch with different properties
    batch2 = pa.RecordBatch.from_arrays(
        [pa.array([4, 5]), pa.array(["d", "e"])], schema=schema
    )

    # Add the second batch with different properties
    properties2 = {
        LANCE_COMMIT_MESSAGE_KEY: "Second commit",
        "another_prop": "another_value",
    }

    dataset = lance.write_dataset(
        batch2, tmp_path, mode="append", transaction_properties=properties2
    )

    # Test retrieving properties from the second version
    transaction = dataset.read_transaction(2)
    props = transaction.transaction_properties
    assert props.get(LANCE_COMMIT_MESSAGE_KEY) == "Second commit"
    assert props.get("another_prop") == "another_value"

    # Test retrieving properties from the first version again
    # to ensure old versions' properties are still accessible
    transaction = dataset.read_transaction(1)
    props = transaction.transaction_properties
    assert props.get(LANCE_COMMIT_MESSAGE_KEY) == "First commit"
    assert props.get("custom_prop") == "custom_value"


def test_disable_transaction_file(tmp_path: Path):
    table = pa.table({"id": [1, 2, 3]})
    transactions_dir = tmp_path / "_transactions"

    dataset = lance.write_dataset(table, tmp_path, disable_transaction_file=True)
    assert not transactions_dir.exists() or not any(transactions_dir.iterdir())
    # The transaction is still readable from the manifest's inline section.
    operation = dataset.read_transaction(1).operation
    assert isinstance(operation, lance.LanceOperation.Overwrite)

    dataset = lance.write_dataset(table, tmp_path, mode="append")
    assert len(list(transactions_dir.iterdir())) == 1
    assert dataset.count_rows() == 6


def test_get_properties_with_no_properties(tmp_path):
    """Test retrieving properties when none were set."""
    # Create a test dataset without properties

    # Create schema and data for the dataset
    schema = pa.schema([pa.field("id", pa.int32())])
    batch = pa.RecordBatch.from_arrays([pa.array([1, 2, 3])], schema=schema)

    # Create the dataset without properties
    dataset = lance.write_dataset(batch, tmp_path)

    # Test retrieving properties - should return None
    transaction = dataset.read_transaction(1)
    assert transaction.transaction_properties == {}


def test_commit_message_and_get_properties(tmp_path):
    """Test accessing commit messages via get_transactions."""
    table = pa.table({"a": [1]})

    # 1. Test case: Commit with a message
    dataset = lance.write_dataset(table, tmp_path, commit_message="first commit")
    transactions = dataset.get_transactions()
    assert len(transactions) == 1
    assert (
        transactions[0].transaction_properties.get(LANCE_COMMIT_MESSAGE_KEY)
        == "first commit"
    )
    # 2. Test case: Commit without a message
    lance.write_dataset(table, tmp_path, mode="append")
    dataset = lance.dataset(tmp_path)
    transactions = dataset.get_transactions()
    # Transactions are listed in reverse chronological order
    assert len(transactions) == 2
    # The latest transaction has no message,
    # so the key should be missing or properties is None
    assert (
        transactions[0].transaction_properties == {}
        or LANCE_COMMIT_MESSAGE_KEY not in transactions[0].transaction_properties
    )
    # The first transaction should still have the message
    assert (
        transactions[1].transaction_properties.get(LANCE_COMMIT_MESSAGE_KEY)
        == "first commit"
    )
    # 3. Test case: Transaction with no properties at all
    # A delete operation creates a new version that may have no properties.
    dataset.delete("a > 100")  # A no-op delete
    transactions = dataset.get_transactions()
    assert len(transactions) == 3
    # The latest transaction from delete should have no properties.
    assert transactions[0].transaction_properties == {}

    # 4. Test case: Commit using the commit method instead of write_dataset
    frags = lance.fragment.write_fragments(pa.table({"a": [5]}), dataset.uri)
    dataset = lance.LanceDataset.commit(
        dataset.uri,
        lance.LanceOperation.Append(frags),
        read_version=dataset.version,
        commit_message="Use Dataset.commit",
    )

    transactions = dataset.get_transactions()
    assert len(transactions) == 4
    assert (
        transactions[0].transaction_properties.get(LANCE_COMMIT_MESSAGE_KEY)
        == "Use Dataset.commit"
    )


@pytest.mark.parametrize("method", ["read_transaction", "get_transactions"])
def test_concurrent_transaction_history_reads(tmp_path, method):
    from concurrent.futures import ThreadPoolExecutor

    table = pa.table({"id": [0, 1]})
    ds = lance.write_dataset(table, tmp_path, max_rows_per_file=1)
    ds.insert(pa.table({"id": [2]}))
    version = ds.version
    expected = ds.read_transaction(version).uuid
    start = threading.Barrier(4)

    def read_history():
        start.wait()
        if method == "read_transaction":
            return ds.read_transaction(version).uuid
        return ds.get_transactions(1)[0].uuid

    with ThreadPoolExecutor(max_workers=start.parties) as pool:
        reads = [pool.submit(read_history) for _ in range(start.parties)]
        assert [read.result() for read in reads] == [expected] * start.parties


def test_retained_transactions(tmp_path):
    table = pa.table({"id": range(4)})
    ds = lance.write_dataset(table, tmp_path, max_rows_per_file=2)
    ds.tags.create("baseline", 1)
    for job in ("old", "new"):
        ds = lance.write_dataset(
            table,
            ds,
            mode="append",
            transaction_properties={"job": job, "extra": "omit"},
        )
    ds.cleanup_old_versions(retain_versions=1, error_if_tagged_old_versions=False)
    ds = lance.dataset(tmp_path)
    assert ds.transaction_history(0) == {"entries": [], "gaps": []}
    assert ds.transaction_history(1)["entries"][0]["transaction_properties"] == {}
    page = ds.transaction_history(1, property_keys=["job", "missing"])
    assert page["gaps"] == []
    assert page["entries"] == [
        {
            "version": 3,
            "timestamp": ds.versions(descending=True)[0]["timestamp"],
            "operation": "Append",
            "transaction_properties": {"job": "new"},
        }
    ]
    rest = ds.transaction_history(2, before_version=page["entries"][0]["version"])
    assert rest["gaps"] == [(2, 2)]
    assert [row["version"] for row in rest["entries"]] == [1]
    assert rest["entries"][0]["operation"] == "Overwrite"
    with pytest.raises(ValueError, match="before_version"):
        ds.transaction_history(1, before_version=5)


def test_get_transactions_on_branch(tmp_path):
    table = pa.table({"a": [1]})
    dataset = lance.write_dataset(table, tmp_path)
    branch = dataset.create_branch("dev")

    branch = lance.write_dataset(table, branch.uri, mode="append")
    transactions = branch.get_transactions(2)

    assert len(transactions) == 2
    assert transactions[0] is not None
    assert isinstance(transactions[0].operation, lance.LanceOperation.Append)

    clone_transaction = transactions[1]
    assert clone_transaction is not None
    assert clone_transaction.read_version == dataset.version
    clone = clone_transaction.operation
    assert isinstance(clone, lance.LanceOperation.Clone)
    assert clone.is_shallow
    assert clone.ref_name is None
    assert clone.ref_version == dataset.version
    assert clone.ref_path == dataset.uri
    assert clone.branch_name == "dev"


def test_commit_deep_clone_rejected(tmp_path: Path):
    source = lance.write_dataset(pa.table({"a": range(10)}), tmp_path / "source")
    clone = lance.LanceOperation.Clone(
        is_shallow=False,
        ref_name=None,
        ref_version=source.version,
        ref_path=source.uri,
        branch_name=None,
    )

    # Committed directly, a deep clone would reference files never copied to
    # the target; LanceDataset.deep_clone copies them first.
    with pytest.raises(OSError, match="deep Clone cannot be committed directly"):
        lance.LanceDataset.commit(tmp_path / "target", clone, read_version=0)


def test_commit_with_stable_row_ids(tmp_path: Path):
    """Test that commit() with enable_stable_row_ids creates stable row IDs."""
    base_uri = str(tmp_path)
    table = pa.table({"a": range(10)})

    # Create dataset via commit with Overwrite and enable_stable_row_ids
    fragments = lance.fragment.write_fragments(table, base_uri)
    operation = lance.LanceOperation.Overwrite(table.schema, fragments)
    ds = lance.LanceDataset.commit(
        base_uri,
        operation,
        enable_stable_row_ids=True,
    )

    # Append more data
    table2 = pa.table({"a": range(10, 20)})
    fragments2 = lance.fragment.write_fragments(table2, base_uri)
    ds = lance.LanceDataset.commit(
        base_uri,
        lance.LanceOperation.Append(fragments2),
        read_version=ds.version,
    )

    # Verify row IDs are sequential (stable row IDs assign monotonic IDs)
    result = ds.scanner(with_row_id=True).to_table()
    assert len(result) == 20
    row_ids = [result["_rowid"][i].as_py() for i in range(20)]
    assert row_ids == list(range(20))


@pytest.mark.parametrize(
    "operation",
    [
        "update_metadata",
        "update_config",
        "delete_config_keys",
        "update_schema_metadata",
        "update_field_metadata",
        "start_tracking_index_minor_versions",
    ],
)
def test_metadata_commit_conflict_is_incompatible(tmp_path: Path, operation):
    ds = lance.write_dataset(pa.table({"id": range(8)}), tmp_path, max_rows_per_file=4)
    stale = lance.dataset(tmp_path)
    if operation == "delete_config_keys":
        ds.update_config({"k": "a"})
        run = partial(stale.delete_config_keys, ["k"])
    elif operation == "start_tracking_index_minor_versions":
        ds.start_tracking_index_minor_versions()
        run = stale.start_tracking_index_minor_versions
    elif operation == "update_field_metadata":
        ds.update_field_metadata({"id": {"k": "a"}})
        run = partial(stale.update_field_metadata, {"id": {"k": "b"}})
    else:
        getattr(ds, operation)({"k": "a"})
        run = partial(getattr(stale, operation), {"k": "b"})

    with pytest.raises(CommitConflictError) as exc_info:
        run()
    assert exc_info.value.retryable is False


@pytest.mark.parametrize(
    "operation", ["replace_schema_metadata", "replace_field_metadata"]
)
def test_replace_metadata_conflict_is_incompatible(tmp_path: Path, operation):
    ds = lance.write_dataset(pa.table({"id": range(8)}), tmp_path, max_rows_per_file=4)
    stale = lance.dataset(tmp_path)
    if operation == "replace_field_metadata":
        ds.update_field_metadata({"id": {"k": "a"}})
        run = partial(stale.replace_field_metadata, "id", {"k": "b"})
    else:
        ds.update_schema_metadata({"k": "a"})
        run = partial(stale.replace_schema_metadata, {"k": "b"})

    with pytest.warns(DeprecationWarning):
        with pytest.raises(CommitConflictError) as exc_info:
            run()
    assert exc_info.value.retryable is False


def test_table_metadata_updates(tmp_path: Path):
    """Test table metadata incremental updates and full replacement."""
    arr = pa.array([1, 2, 3])
    tbl = pa.table({"a": arr})
    ds = lance.write_dataset(tbl, tmp_path)

    # Test incremental updates
    ds.update_metadata({"key1": "value1", "key2": "value2"})
    metadata = ds.metadata
    assert metadata["key1"] == "value1"
    assert metadata["key2"] == "value2"

    # Test updating existing key
    ds.update_metadata({"key1": "updated_value1", "key3": "value3"})
    metadata = ds.metadata
    assert metadata["key1"] == "updated_value1"
    assert metadata["key2"] == "value2"  # Should remain
    assert metadata["key3"] == "value3"

    # Test deletion with None values
    ds.update_metadata({"key2": None, "key4": "value4"})
    metadata = ds.metadata
    assert metadata["key1"] == "updated_value1"
    assert "key2" not in metadata  # Should be deleted
    assert metadata["key3"] == "value3"
    assert metadata["key4"] == "value4"

    # Test full replacement
    ds.update_metadata({"new_key": "new_value"}, replace=True)
    metadata = ds.metadata
    assert metadata == {"new_key": "new_value"}  # All previous keys gone


def test_config_updates(tmp_path: Path):
    """Test config incremental updates and full replacement."""
    arr = pa.array([1, 2, 3])
    tbl = pa.table({"a": arr})
    ds = lance.write_dataset(tbl, tmp_path)

    original_config = ds.config()

    # Test incremental updates
    ds.update_config({"custom_key1": "value1", "custom_key2": "value2"})
    config = ds.config()
    assert config["custom_key1"] == "value1"
    assert config["custom_key2"] == "value2"
    # Original config should still be there
    for key, value in original_config.items():
        assert config[key] == value

    # Test updating existing custom key
    ds.update_config({"custom_key1": "updated_value1", "custom_key3": "value3"})
    config = ds.config()
    assert config["custom_key1"] == "updated_value1"
    assert config["custom_key2"] == "value2"
    assert config["custom_key3"] == "value3"

    # Test deletion with None values
    ds.update_config({"custom_key2": None, "custom_key4": "value4"})
    config = ds.config()
    assert config["custom_key1"] == "updated_value1"
    assert "custom_key2" not in config
    assert config["custom_key3"] == "value3"
    assert config["custom_key4"] == "value4"

    # Test full replacement (should preserve original config plus new values)
    ds.update_config({"only_custom": "only_value"}, replace=True)
    config = ds.config()
    assert config == {"only_custom": "only_value"}


def test_schema_metadata_updates(tmp_path: Path):
    """Test schema metadata incremental updates and full replacement."""
    arr = pa.array([1, 2, 3])
    tbl = pa.table({"a": arr})
    ds = lance.write_dataset(tbl, tmp_path)

    # Test incremental updates
    ds.update_schema_metadata({"schema_key1": "value1", "schema_key2": "value2"})
    schema_metadata = ds.schema_metadata
    assert schema_metadata["schema_key1"] == "value1"
    assert schema_metadata["schema_key2"] == "value2"

    # Test updating existing key
    ds.update_schema_metadata(
        {"schema_key1": "updated_value1", "schema_key3": "value3"}
    )
    schema_metadata = ds.schema_metadata
    assert schema_metadata["schema_key1"] == "updated_value1"
    assert schema_metadata["schema_key2"] == "value2"
    assert schema_metadata["schema_key3"] == "value3"

    # Test deletion with None values
    ds.update_schema_metadata({"schema_key2": None, "schema_key4": "value4"})
    schema_metadata = ds.schema_metadata
    assert schema_metadata["schema_key1"] == "updated_value1"
    assert "schema_key2" not in schema_metadata
    assert schema_metadata["schema_key3"] == "value3"
    assert schema_metadata["schema_key4"] == "value4"

    # Test full replacement
    ds.update_schema_metadata({"only_schema": "only_value"}, replace=True)
    schema_metadata = ds.schema_metadata
    assert schema_metadata == {"only_schema": "only_value"}


def test_field_metadata_updates(tmp_path: Path):
    """Test field metadata updates using field paths."""
    arr = pa.array([1, 2, 3])
    tbl = pa.table({"a": arr})
    ds = lance.write_dataset(tbl, tmp_path)

    # Test incremental updates using field path
    ds.update_field_metadata({"a": {"field_key1": "value1", "field_key2": "value2"}})

    # Get field metadata for verification
    field_a = None
    for f in ds.lance_schema.fields():
        if f.name() == "a":
            field_a = f
            break
    field_metadata = field_a.metadata
    assert field_metadata["field_key1"] == "value1"
    assert field_metadata["field_key2"] == "value2"

    # Test updating existing key
    ds.update_field_metadata(
        {"a": {"field_key1": "updated_value1", "field_key3": "value3"}}
    )
    field_a = None
    for f in ds.lance_schema.fields():
        if f.name() == "a":
            field_a = f
            break
    field_metadata = field_a.metadata
    assert field_metadata["field_key1"] == "updated_value1"
    assert field_metadata["field_key2"] == "value2"  # Should remain
    assert field_metadata["field_key3"] == "value3"

    # Test deletion with None values
    ds.update_field_metadata({"a": {"field_key2": None, "field_key4": "value4"}})
    field_a = None
    for f in ds.lance_schema.fields():
        if f.name() == "a":
            field_a = f
            break
    field_metadata = field_a.metadata
    assert field_metadata["field_key1"] == "updated_value1"
    assert "field_key2" not in field_metadata  # Should be deleted
    assert field_metadata["field_key3"] == "value3"
    assert field_metadata["field_key4"] == "value4"

    # Test full replacement
    ds.update_field_metadata({"a": {"only_field": "only_value"}}, replace=True)
    field_a = None
    for f in ds.lance_schema.fields():
        if f.name() == "a":
            field_a = f
            break
    field_metadata = field_a.metadata
    assert field_metadata == {"only_field": "only_value"}


def test_field_metadata_multiple_fields(tmp_path: Path):
    """Test field metadata updates on multiple fields at once."""
    arr1 = pa.array([1, 2, 3])
    arr2 = pa.array(["a", "b", "c"])
    tbl = pa.table({"num": arr1, "str": arr2})
    ds = lance.write_dataset(tbl, tmp_path)

    # Update metadata for both fields
    ds.update_field_metadata(
        {
            "num": {"type": "numeric", "unit": "count"},
            "str": {"type": "string", "encoding": "utf8"},
        }
    )

    # Verify both fields got updated
    num_field = None
    str_field = None
    for f in ds.lance_schema.fields():
        if f.name() == "num":
            num_field = f
        elif f.name() == "str":
            str_field = f

    assert num_field.metadata["type"] == "numeric"
    assert num_field.metadata["unit"] == "count"
    assert str_field.metadata["type"] == "string"
    assert str_field.metadata["encoding"] == "utf8"

    # Update one field while leaving the other
    ds.update_field_metadata({"num": {"unit": "items", "description": "Item count"}})

    num_field = None
    str_field = None
    for f in ds.lance_schema.fields():
        if f.name() == "num":
            num_field = f
        elif f.name() == "str":
            str_field = f

    # num field should be updated
    assert num_field.metadata["type"] == "numeric"  # preserved
    assert num_field.metadata["unit"] == "items"  # updated
    assert num_field.metadata["description"] == "Item count"  # added

    # str field should be unchanged
    assert str_field.metadata["type"] == "string"
    assert str_field.metadata["encoding"] == "utf8"


@pytest.mark.parametrize("data_storage_version", ["2.0", "2.1", "2.2"])
def test_field_metadata_rejects_decoding_change(tmp_path: Path, data_storage_version):
    """A metadata update cannot change how a column's stored data decodes."""
    struct_type = pa.struct([("a", pa.int32()), ("b", pa.int32())])
    tbl = pa.table(
        {
            "s": pa.array([{"a": 1, "b": 2}, {"a": 3, "b": 4}], struct_type),
            "l": pa.array([[1, 2], [3]], pa.list_(pa.int32())),
            "bin": pa.array([b"x", b"yy"], pa.large_binary()),
        }
    )
    ds = lance.write_dataset(tbl, tmp_path, data_storage_version=data_storage_version)
    version = ds.version

    with pytest.raises(OSError, match="'s'.*packed"):
        ds.update_field_metadata({"s": {"packed": "true"}})
    with pytest.raises(OSError, match="'l'.*packed"):
        ds.update_field_metadata({"l": {"packed": "true"}})
    with pytest.raises(OSError, match="'bin'.*lance-encoding:blob"):
        ds.update_field_metadata({"bin": {"lance-encoding:blob": "true"}})

    ds = lance.dataset(tmp_path)
    assert ds.version == version
    assert ds.to_table() == tbl

    # Other keys on the same columns are still updatable.
    ds.update_field_metadata({"s": {"description": "a struct"}})
    assert ds.to_table() == tbl


def test_metadata_apis_return_post_image(tmp_path: Path):
    """Test that metadata update methods return the post-update state."""
    arr = pa.array([1, 2, 3])
    tbl = pa.table({"a": arr})
    ds = lance.write_dataset(tbl, tmp_path)

    # Test table metadata
    result = ds.update_metadata({"key1": "value1", "key2": "value2"})
    assert result["key1"] == "value1"
    assert result["key2"] == "value2"

    result = ds.update_metadata({"key1": "updated", "key3": "value3"})
    assert result["key1"] == "updated"
    assert result["key2"] == "value2"
    assert result["key3"] == "value3"

    # Test config
    original_config = ds.config()
    result = ds.update_config({"custom": "value"})
    expected = {**original_config, "custom": "value"}
    assert result == expected

    # Test schema metadata
    result = ds.update_schema_metadata({"schema_key": "schema_value"})
    assert result["schema_key"] == "schema_value"


def test_update_config_transaction(tmp_path: Path):
    """Test UpdateConfig operation using transaction with new UpdateMap pattern."""
    # Create initial dataset
    arr = pa.array([1, 2, 3])
    tbl = pa.table({"a": arr, "b": [10, 20, 30]})
    schema = pa.schema(
        [
            pa.field("a", pa.int64(), metadata={b"field_a": b"original"}),
            pa.field("b", pa.int64(), metadata={b"field_b": b"original"}),
        ],
        metadata={b"schema_key": b"original"},
    )
    tbl = tbl.replace_schema_metadata(schema.metadata)
    ds = lance.write_dataset(tbl, tmp_path, schema=schema)

    # Test 1: Update configuration using UpdateConfig transaction
    config_update_map = lance.LanceOperation.UpdateMap(
        updates={"key1": "value1", "key2": "value2"}, replace=False
    )

    update_config_op = lance.LanceOperation.UpdateConfig(
        config_updates=config_update_map,
        table_metadata_updates=None,
        schema_metadata_updates=None,
        field_metadata_updates=None,
    )

    transaction = lance.Transaction(
        read_version=ds.version, operation=update_config_op, uuid=str(uuid.uuid4())
    )

    # Commit transaction
    ds_v2 = lance.LanceDataset.commit(tmp_path, transaction)
    assert ds_v2.version == 2
    config = ds_v2.config()
    assert config["key1"] == "value1"
    assert config["key2"] == "value2"

    # Test 2: Delete configuration key with null value
    config_delete_map = lance.LanceOperation.UpdateMap(
        updates={"key1": None},  # None means delete
        replace=False,
    )

    update_config_op2 = lance.LanceOperation.UpdateConfig(
        config_updates=config_delete_map,
        table_metadata_updates=None,
        schema_metadata_updates=None,
        field_metadata_updates=None,
    )

    transaction2 = lance.Transaction(
        read_version=ds_v2.version, operation=update_config_op2, uuid=str(uuid.uuid4())
    )

    ds_v3 = lance.LanceDataset.commit(tmp_path, transaction2)
    assert ds_v3.version == 3
    config = ds_v3.config()
    assert "key1" not in config
    assert config["key2"] == "value2"

    # Test 3: Update schema metadata
    schema_update_map = lance.LanceOperation.UpdateMap(
        updates={"schema_new": "schema_value", "schema_key": "updated"}, replace=False
    )

    update_config_op3 = lance.LanceOperation.UpdateConfig(
        config_updates=None,
        table_metadata_updates=None,
        schema_metadata_updates=schema_update_map,
        field_metadata_updates=None,
    )

    transaction3 = lance.Transaction(
        read_version=ds_v3.version, operation=update_config_op3, uuid=str(uuid.uuid4())
    )

    ds_v4 = lance.LanceDataset.commit(tmp_path, transaction3)
    assert ds_v4.version == 4
    schema_metadata = ds_v4.schema_metadata
    assert schema_metadata["schema_new"] == "schema_value"
    assert schema_metadata["schema_key"] == "updated"

    # Test 4: Update field metadata for multiple fields
    field_a_update_map = lance.LanceOperation.UpdateMap(
        updates={"field_a": "updated_a", "new_key_a": "new_value_a"}, replace=False
    )

    field_b_update_map = lance.LanceOperation.UpdateMap(
        updates={"field_b": "updated_b", "new_key_b": "new_value_b"}, replace=False
    )

    update_config_op4 = lance.LanceOperation.UpdateConfig(
        config_updates=None,
        table_metadata_updates=None,
        schema_metadata_updates=None,
        field_metadata_updates={
            0: field_a_update_map,  # field "a"
            1: field_b_update_map,  # field "b"
        },
    )

    transaction4 = lance.Transaction(
        read_version=ds_v4.version, operation=update_config_op4, uuid=str(uuid.uuid4())
    )

    ds_v5 = lance.LanceDataset.commit(tmp_path, transaction4)
    assert ds_v5.version == 5

    # Verify field metadata updates
    field_a = None
    field_b = None
    for field in ds_v5.lance_schema.fields():
        if field.name() == "a":
            field_a = field
        elif field.name() == "b":
            field_b = field

    assert field_a is not None
    assert field_b is not None
    assert field_a.metadata["field_a"] == "updated_a"
    assert field_a.metadata["new_key_a"] == "new_value_a"
    assert field_b.metadata["field_b"] == "updated_b"
    assert field_b.metadata["new_key_b"] == "new_value_b"

    # Test 5: Replace mode - completely replace metadata
    table_replace_map = lance.LanceOperation.UpdateMap(
        updates={"only_key": "only_value"},
        replace=True,  # This will replace all existing table metadata
    )

    # First add some table metadata to replace
    ds_v5.update_metadata(
        {"existing_key": "existing_value", "another_key": "another_value"}
    )
    # Reload dataset to get the updated version
    ds_v6 = lance.dataset(tmp_path)

    update_config_op5 = lance.LanceOperation.UpdateConfig(
        config_updates=None,
        table_metadata_updates=table_replace_map,
        schema_metadata_updates=None,
        field_metadata_updates=None,
    )

    transaction5 = lance.Transaction(
        read_version=ds_v6.version,  # Use the actual latest version
        operation=update_config_op5,
        uuid=str(uuid.uuid4()),
    )

    ds_v7 = lance.LanceDataset.commit(tmp_path, transaction5)
    table_metadata = ds_v7.metadata
    assert table_metadata == {
        "only_key": "only_value"
    }  # All previous metadata should be gone


def test_shallow_clone(tmp_path: Path):
    """Shallow clone a filesystem dataset by version number and by tag.

    Arrange:
      - Create a source dataset at a filesystem path with two versions
        (create v1, then overwrite to v2).
      - Create a tag "v1" pointing to version 1.
    Act:
      - Shallow clone by version=2 (numeric) to one destination.
      - Shallow clone by version="v1" (tag) to another destination.
    Assert:
      - Re-open cloned datasets and verify their tables equal the source
        version they were cloned from (schema and record count).

    This test uses pathlib paths and tmp_path for cross-platform compatibility
    and should not skip on Windows.
    """
    # Prepare source dataset with two versions
    src_dir = tmp_path / "shallow_src"
    table_v1 = pa.table({"a": [1, 2, 3], "b": [10, 20, 30]})
    lance.write_dataset(table_v1, src_dir, mode="create")

    table_v2 = pa.table({"a": [4, 5, 6], "b": [40, 50, 60]})
    ds = lance.write_dataset(table_v2, src_dir, mode="overwrite")

    # Create a tag pointing to version 1
    ds.tags.create("v1", 1)

    # Clone by numeric version (v2) and assert equality
    clone_v2_dir = tmp_path / "clone_v2"
    ds_clone_v2 = ds.shallow_clone(clone_v2_dir, 2)
    assert ds_clone_v2.to_table() == table_v2
    assert lance.dataset(clone_v2_dir).to_table() == table_v2

    # Clone by tag (v1) and assert equality
    clone_v1_tag_dir = tmp_path / "clone_v1_tag"
    ds_clone_v1_tag = ds.shallow_clone(clone_v1_tag_dir, "v1")
    assert ds_clone_v1_tag.to_table() == table_v1
    assert lance.dataset(clone_v1_tag_dir).to_table() == table_v1

    table_v3 = pa.table({"a": [7, 8, 9], "b": [40, 50, 60]})
    branch = ds.create_branch("branch", 2)
    lance.write_dataset(table_v3, branch.uri, mode="overwrite")
    clone_branch_v3 = tmp_path / "clone_branch_v3"
    cloned_by_branch = branch.shallow_clone(clone_branch_v3, 3)
    assert cloned_by_branch.to_table() == table_v3
    assert lance.dataset(clone_branch_v3).to_table() == table_v3


def test_shallow_clone_cross_store_returns_readable_dataset():
    """A cross-store shallow clone is returned already bound to the source store.

    Arrange:
      - Register one in-memory provider per scheme and open a session on that
        registry, so source, target, and chained target live in different stores
        that are built from different storage options.
      - Write a two-fragment source dataset into the source store.
    Act:
      - Shallow clone it into the target store with target-only options, then
        shallow clone the returned dataset into a third store.
    Assert:
      - The returned handles read the shared data files without any caller-side
        ``base_store_params`` and the target store holds metadata but no data
        files, so nothing was copied into it.

    Local paths cannot express this: a target opened with target-only options
    would still reach the source files, while a distinct provider only serves the
    source data to a handle that kept the source bindings.
    """
    from lance.lance import (
        _Session,
        _StorageProvider,
        _StorageRegistry,
    )

    registry = _StorageRegistry()
    for scheme in ["test-clone-src", "test-clone-dst", "test-clone-chain"]:
        registry.register_provider(scheme, _StorageProvider.memory())
    session = _Session(store_registry=registry)

    source_uri = "test-clone-src://bucket/source.lance"
    target_uri = "test-clone-dst://bucket/target.lance"
    chained_uri = "test-clone-chain://bucket/chained.lance"
    source_options = {"test_store_options": "source"}
    target_options = {"test_store_options": "target"}

    expected = pa.table(
        {
            "id": pa.array(range(8), type=pa.int32()),
            "value": pa.array([f"row-{i}" for i in range(8)], type=pa.string()),
        }
    )
    source = lance.write_dataset(
        expected,
        source_uri,
        mode="create",
        storage_options=source_options,
        session=session,
        max_rows_per_file=4,
    )
    assert len(source.get_fragments()) == 2
    assert source.to_table() == expected

    cloned = source.shallow_clone(
        target_uri, source.version, storage_options=target_options
    )
    assert cloned.uri == target_uri
    assert cloned.version == 1
    assert {base.path for base in cloned.base_paths().values()} == {source_uri}
    assert cloned.to_table() == expected

    # The chained clone resolves the source binding inherited through `cloned`.
    chained = cloned.shallow_clone(
        chained_uri,
        cloned.version,
        storage_options={"test_store_options": "chain"},
    )
    assert {base.path for base in chained.base_paths().values()} == {
        source_uri,
        target_uri,
    }
    assert chained.to_table() == expected

    # The clone publishes its own metadata and references the shared files instead
    # of copying them into the target store.
    target_paths = cloned.all_files().read_all().column("path").to_pylist()
    assert target_paths
    assert not [path for path in target_paths if path.startswith("data/")]

    # Constructor-only options reconfigure the returned handle, but must keep the
    # inherited source binding and session so a cross-store clone still reads.
    configured_uri = "test-clone-dst://bucket/configured.lance"
    configured = source.shallow_clone(
        configured_uri,
        source.version,
        storage_options=target_options,
        block_size=1024,
    )
    assert configured.uri == configured_uri
    assert {base.path for base in configured.base_paths().values()} == {source_uri}
    assert configured.to_table() == expected

    explicit = source.shallow_clone(
        "test-clone-dst://bucket/explicit.lance",
        source.version,
        storage_options=target_options,
        session=session,
        base_store_params={source_uri: source_options},
    )
    assert explicit.to_table() == expected


def test_shallow_clone_applies_session_and_cache_sizes(tmp_path: Path):
    """Constructor cache/session options still configure the returned handle."""
    expected = pa.table({"id": range(8)})
    source = lance.write_dataset(expected, tmp_path / "source")

    cache_configured = source.shallow_clone(
        tmp_path / "cache_configured",
        source.version,
        index_cache_size_bytes=8 * 1024 * 1024,
        metadata_cache_size_bytes=2 * 1024 * 1024,
    )
    diagnostics = cache_configured.session().cache_diagnostics()
    assert diagnostics["index"]["backend"]["capacity_bytes"] == 8 * 1024 * 1024
    assert diagnostics["metadata"]["backend"]["capacity_bytes"] == 2 * 1024 * 1024
    assert cache_configured.to_table() == expected

    session = lance.Session(
        index_cache_size_bytes=4 * 1024 * 1024,
        metadata_cache_size_bytes=1024 * 1024,
    )
    session_configured = source.shallow_clone(
        tmp_path / "session_configured", source.version, session=session
    )
    diagnostics = session_configured.session().cache_diagnostics()
    assert diagnostics["index"]["backend"]["capacity_bytes"] == 4 * 1024 * 1024
    assert diagnostics["metadata"]["backend"]["capacity_bytes"] == 1024 * 1024
    assert session_configured.to_table() == expected

    class RecordingLock:
        def __init__(self):
            self.calls = 0

        def __call__(self, version):
            self.calls += 1
            return contextlib.nullcontext()

    lock = RecordingLock()
    writable = source.shallow_clone(
        tmp_path / "writable", source.version, commit_lock=lock
    )
    writable.delete("id < 2")
    assert lock.calls == 1
    assert writable.count_rows() == 6


def test_shallow_clone_applies_read_params_to_native_handle(tmp_path: Path):
    """read_params must configure the returned native handle, not only its state.

    Nested data uses the full-zip repetition index, so disabling the repetition
    index cache removes the extra initialization read from a scanner over the
    returned handle. The native parsing of both read_params keys is covered by
    the pylance crate Rust test for ``file_reader_options_from_read_params``.
    """
    n = 10_000
    values = [[f"value-{i}", "x" * 1000] for i in range(n)]
    table = pa.table({"vals": pa.array(values, type=pa.list_(pa.string()))})
    source = lance.write_dataset(table, tmp_path / "source")
    expected = table

    def read_iops(name: str, cache_repetition_index: bool) -> int:
        read_params = {
            "cache_repetition_index": cache_repetition_index,
            "validate_on_decode": True,
        }
        cloned = source.shallow_clone(
            tmp_path / name, source.version, read_params=read_params
        )
        assert cloned._read_params == read_params

        before = lance.iops_counter()
        result = cloned.scanner(columns=["vals"]).to_table()
        iops = lance.iops_counter() - before
        assert result == expected
        return iops

    without_cache = read_iops("without_cache", False)
    with_cache = read_iops("with_cache", True)
    assert with_cache > without_cache


def test_shallow_clone_installs_namespace_credentials_on_target(tmp_path: Path):
    """Constructor namespace credentials must back the returned handle.

    The native clone builds its target store from the static ``storage_options``
    before the refreshable namespace accessor is installed. The installed
    accessor must still reach the live target handle and vendor refreshed
    credentials for it, and the handle must stay readable and writable.
    """
    from lance_namespace import DescribeTableResponse, LanceNamespace

    class RotatingNamespace(LanceNamespace):
        def namespace_id(self) -> str:
            return "shallow-clone-rotating-namespace"

        def describe_table(self, request):
            return DescribeTableResponse(
                location=str(tmp_path / "cloned"),
                storage_options={"test_credential": "refreshed-temporary"},
            )

    expected = pa.table({"id": pa.array(range(8), type=pa.int32())})
    source = lance.write_dataset(expected, tmp_path / "source")
    initial_options = {
        "test_credential": "expired-temporary",
        "expires_at_millis": "0",
        "refresh_offset_millis": "1000",
    }

    cloned = source.shallow_clone(
        tmp_path / "cloned",
        source.version,
        storage_options=initial_options,
        namespace_client=RotatingNamespace(),
        table_id=["test_ns", "cloned"],
    )

    accessor = cloned.storage_options_accessor
    assert accessor.has_provider()
    assert accessor.get_storage_options()["test_credential"] == "refreshed-temporary"
    assert cloned.to_table() == expected
    cloned.delete("id < 2")
    assert cloned.count_rows() == 6


def test_deep_clone(tmp_path: Path):
    source_dir = tmp_path / "deep_src"
    destination_dir = tmp_path / "deep_clone"
    expected = pa.table({"id": [1, 2, 3], "value": ["a", "b", "c"]})
    source = lance.write_dataset(expected, source_dir)

    cloned = source.deep_clone(destination_dir, source.version)

    assert cloned.to_table() == expected
    assert lance.dataset(destination_dir).to_table() == expected
    assert list(destination_dir.glob("data/*.lance"))
    assert cloned._base_store_params is None


@pytest.mark.parametrize("mode", ["base_store_params", "outside_bases"])
def test_deep_clone_preserves_external_blob_settings(tmp_path: Path, mode: str):
    from lance.blob import Blob, blob_array, blob_field
    from lance.file import LanceFileSession

    payloads = (b"BLOB_0", b"BLOB_1", b"BLOB_2")
    want = [b"BLOB_0", None, b"BLOB_2"]
    schema = pa.schema([pa.field("id", pa.int64()), blob_field("b", nullable=True)])

    if mode == "base_store_params":
        suffix = uuid.uuid4().hex
        src = f"shared-memory://src-{suffix}/t"
        ext = f"shared-memory://ext-{suffix}/blobs"
        target_opts = {"test_store_options": "target"}
        uris = []
        for data in payloads:
            w = LanceFileSession(ext).open_managed_blob_writer()
            name = w.path.split("/")[-1]
            w.write_blob(data)
            w.finish()
            uris.append(f"{ext}/_blobs/{name}")
        base = lance.DatasetBasePath(ext, name="ext", is_dataset_root=False)
        write_kw = {"initial_bases": [base], "base_store_params": {ext: {}}}
        open_kw = {"base_store_params": {ext: {}}}
        dst_a = f"shared-memory://dc-{suffix}/t"
        dst_b = f"shared-memory://dc-kw-{suffix}/t"
        clone_kw = {"storage_options": target_opts}
    else:
        unreg = tmp_path / "unreg"
        unreg.mkdir()
        uris = []
        for i, data in enumerate(payloads):
            p = unreg / f"b{i}.bin"
            p.write_bytes(data)
            uris.append(p.as_uri())
        src = tmp_path / "src"
        write_kw = {"allow_external_blob_outside_bases": True}
        open_kw = {"read_params": {"allow_external_blob_outside_bases": True}}
        dst_a, dst_b = tmp_path / "dc", tmp_path / "dc_kw"
        clone_kw = {}

    blobs = [
        Blob.from_uri(uris[0]),
        Blob.from_uri(uris[1]),
        None,
        Blob.from_uri(uris[2]),
    ]
    table = pa.table({"id": [0, 1, 2, 3], "b": blob_array(blobs)}, schema=schema)
    ds = lance.write_dataset(
        table, src, data_storage_version="2.2", max_rows_per_file=2, **write_kw
    )
    ds.delete("id == 1")
    ds = lance.dataset(src, **open_kw)

    def read_blobs(d: lance.LanceDataset):
        return d.scanner(blob_handling="all_binary").to_table()["b"].to_pylist()

    dc = ds.deep_clone(dst_a, ds.version, **clone_kw)
    assert read_blobs(dc) == want
    reconf = ds.deep_clone(dst_b, ds.version, block_size=1024, **clone_kw)
    assert read_blobs(reconf) == want

    if mode == "base_store_params":
        assert dc._storage_options == target_opts
        assert dc._base_store_params == {ext: {}}
        assert read_blobs(pickle.loads(pickle.dumps(dc))) == want
    else:
        off = ds.deep_clone(
            tmp_path / "dc_off",
            ds.version,
            read_params={"allow_external_blob_outside_bases": False},
        )
        with pytest.raises((ValueError, OSError, pa.ArrowInvalid), match="outside"):
            read_blobs(off)


@pytest.mark.parametrize(
    ("name", "kwargs", "want_cache", "want_ids"),
    [
        ("inherit", {}, 5 * 1024 * 1024, [0, 1, 2, 3]),
        (
            "cache",
            {"index_cache_size_bytes": 8 * 1024 * 1024},
            8 * 1024 * 1024,
            [0, 1, 2, 3],
        ),
        (
            "scan_opts",
            {"default_scan_options": {"filter": "id >= 2"}},
            5 * 1024 * 1024,
            [2, 3],
        ),
        (
            "read_params",
            {"read_params": {"cache_repetition_index": False}},
            5 * 1024 * 1024,
            [0, 1, 2, 3],
        ),
    ],
)
def test_deep_clone_session_and_kwargs(
    tmp_path: Path, name: str, kwargs: dict, want_cache: int, want_ids: list[int]
):
    session = lance.Session(index_cache_size_bytes=5 * 1024 * 1024)
    src = lance.write_dataset(
        pa.table({"id": [0, 1, 2, 3]}), tmp_path / "src", session=session
    )
    cloned = src.deep_clone(tmp_path / name, src.version, **kwargs)
    diag = cloned.session().cache_diagnostics()
    assert diag["index"]["backend"]["capacity_bytes"] == want_cache
    assert cloned.to_table()["id"].to_pylist() == want_ids
    if "read_params" in kwargs:
        assert cloned._read_params == kwargs["read_params"]


@pytest.mark.parametrize("kwargs", [{"block_size": 0}, {"index_cache_size_bytes": -1}])
def test_deep_clone_rejects_invalid_sizes(tmp_path: Path, kwargs: dict):
    src = lance.write_dataset(pa.table({"id": [0]}), tmp_path / "src")
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        src.deep_clone(tmp_path / "clone", src.version, **kwargs)
    assert not (tmp_path / "clone").exists()


@pytest.mark.parametrize("method", ["shallow_clone", "deep_clone"])
@pytest.mark.parametrize(
    "option",
    [
        "index_cache_size",
        "metadata_cache_size",
        "index_cache_size_bytes",
        "metadata_cache_size_bytes",
        "session",
        "namespace_client_managed_versioning",
    ],
)
@pytest.mark.parametrize("with_manifest", [False, True])
def test_clone_treats_none_as_unset(
    tmp_path: Path, method: str, option: str, with_manifest: bool
):
    table = pa.table({"id": [0, 1]})
    session = lance.Session(index_cache_size_bytes=5 * 1024 * 1024)
    src = lance.write_dataset(table, tmp_path / "src", session=session)
    kwargs = {option: None}
    if with_manifest:
        kwargs["serialized_manifest"] = src._ds.serialized_manifest()
    cloned = getattr(src, method)(tmp_path / "clone", src.version, **kwargs)
    assert cloned.count_rows() == 2
    # The clone keeps the source's session.
    index_cache = cloned.session().cache_diagnostics()["index"]["backend"]
    assert index_cache["capacity_bytes"] == 5 * 1024 * 1024


@pytest.mark.parametrize("method", ["shallow_clone", "deep_clone"])
@pytest.mark.parametrize(
    ("cache", "bytes_per_entry"),
    [("index", 20 * 1024 * 1024), ("metadata", 10 * 1024 * 1024)],
)
@pytest.mark.parametrize(
    "sizes",
    [
        {"cache_size": 3, "cache_size_bytes": None},
        # The size in bytes does not fit the NumPy type.
        {"cache_size": np.int8(3)},
    ],
    ids=["bytes_none", "numpy_int8"],
)
def test_clone_converts_deprecated_cache_sizes(
    tmp_path: Path, method: str, cache: str, bytes_per_entry: int, sizes: dict
):
    src = lance.write_dataset(pa.table({"id": [0]}), tmp_path / "src")
    kwargs = {f"{cache}_{name}": value for name, value in sizes.items()}
    # Only index_cache_size has a deprecation warning.
    with (
        pytest.warns(DeprecationWarning, match="'index_cache_size' parameter")
        if cache == "index"
        else contextlib.nullcontext()
    ):
        cloned = getattr(src, method)(tmp_path / "clone", src.version, **kwargs)
    diagnostics = cloned.session().cache_diagnostics()
    assert diagnostics[cache]["backend"]["capacity_bytes"] == 3 * bytes_per_entry


def test_deep_clone_resume_reuses_completed_file(tmp_path: Path):
    expected = pa.table({"id": [1, 2]})
    source_dir = tmp_path / "source"
    target = tmp_path / "target"
    source = lance.write_dataset(
        expected, source_dir, max_rows_per_file=1, max_rows_per_group=1
    )
    available, missing = (
        source_dir / "data" / frag.data_files()[0].path
        for frag in source.get_fragments()
    )
    unavailable = missing.rename(tmp_path / missing.name)

    with pytest.raises(OSError):
        source.deep_clone(target, source.version, resume=True)
    with pytest.raises(ValueError, match="was not found"):
        lance.dataset(target)
    copied = target / "data" / available.name
    completed_inode = copied.stat().st_ino

    unavailable.rename(missing)
    cloned = source.deep_clone(target, source.version, resume=True)
    assert cloned.to_table() == expected
    assert copied.stat().st_ino == completed_inode


def test_deep_clone_resume_requires_local_target(tmp_path: Path):
    source = lance.write_dataset(pa.table({"id": [1]}), tmp_path / "source")
    with pytest.raises(OSError, match="native local target"):
        source.deep_clone("memory://deep-clone-resume", source.version, resume=True)


def test_branches(tmp_path: Path):
    # Step 1: create branch1 from main → append to branch1 → create branch2 from tag
    base_dir = tmp_path / "test_branches"
    main_table = pa.Table.from_pydict({"a": [1, 2, 3], "b": [4, 5, 6]})
    ds_main = lance.write_dataset(main_table, base_dir)

    branch1 = ds_main.create_branch("branch1", metadata={"owner": "analytics"})
    with pytest.raises(OSError, match="already exists"):
        ds_main.create_branch("branch1", metadata={"owner": "duplicate"})
    assert branch1.branches.list()["branch1"]["metadata"] == {"owner": "analytics"}
    ds_main.branches.replace_metadata("branch1", {"description": "branch one"})
    assert branch1.version == 1
    # The dataset returned by create_branch must be fully constructed
    assert branch1.checkout_version(("main", None)).version == 1
    branch1_append = pa.Table.from_pydict({"a": [7, 8], "b": [9, 10]})
    branch1 = lance.write_dataset(branch1_append, branch1, mode="append")
    assert branch1.version == 2

    expected_branch1 = pa.Table.from_pydict(
        {"a": [1, 2, 3, 7, 8], "b": [4, 5, 6, 9, 10]}
    )
    assert branch1.to_table().combine_chunks() == expected_branch1.combine_chunks()

    # Step 2:
    # tag latest of branch1 → create branch2 from that tag
    # test create tag on the main branch by different ways
    # test create branch from the main branch by specifying "main"
    branch1.tags.create("branch1_latest", ("branch1", None))
    branch1.tags.create("main_latest", (None, None))
    branch1.tags.create("main_latest2", ("main", None))
    branch1.create_branch("branch_from_main", ("main", None))
    ordered_tags = dict(branch1.tags.list_ordered())
    branches_with_main = branch1.branches.list()
    assert branch1.tags.list()["branch1_latest"]["branch"] == "branch1"
    assert branch1.tags.list()["main_latest"]["branch"] is None
    assert branch1.tags.list()["main_latest2"]["branch"] is None
    assert ordered_tags["branch1_latest"]["branch"] == "branch1"
    assert ordered_tags["main_latest"]["branch"] is None
    assert branches_with_main["branch_from_main"]["parent_branch"] is None
    assert branches_with_main["branch_from_main"]["branch_identifier"][0][0] == 1
    assert isinstance(
        branches_with_main["branch_from_main"]["branch_identifier"][0][1], str
    )
    assert branches_with_main["branch_from_main"]["parent_version"] == 1
    assert branch1.checkout_version("main_latest").latest_version == 1
    assert branch1.checkout_version("main_latest2").latest_version == 1
    assert branch1.checkout_version(("branch_from_main", None)).latest_version == 1
    branch2 = branch1.create_branch("branch2", "branch1_latest")
    assert branch2.version == 2

    # Step 3: append more data to branch2 → verify contains branch1 data + new
    branch2_append = pa.Table.from_pydict({"a": [11], "b": [12]})
    branch2 = lance.write_dataset(branch2_append, branch2, mode="append")
    assert branch2.version == 3

    expected_branch2 = pa.Table.from_pydict(
        {"a": [1, 2, 3, 7, 8, 11], "b": [4, 5, 6, 9, 10, 12]}
    )
    assert branch2.to_table().combine_chunks() == expected_branch2.combine_chunks()

    # Step 4: validate branches.list() and metadata
    # delete branch1; validate list after deletion
    branches = ds_main.branches.list()
    assert "branch1" in branches
    assert "branch2" in branches

    b1_meta = ds_main.branches.get("branch1")
    assert b1_meta == branches["branch1"]
    assert branch1.branches.get("branch2") == branches["branch2"]
    assert isinstance(b1_meta["parent_version"], int)
    assert b1_meta["manifest_size"] > 0
    assert b1_meta["branch_identifier"][0][0] == b1_meta["parent_version"]
    assert isinstance(b1_meta["branch_identifier"][0][1], str)
    assert len(b1_meta["branch_identifier"][0][1]) > 0
    assert "create_at" in b1_meta
    assert b1_meta["metadata"] == {"description": "branch one"}
    ordered_branches = dict(ds_main.branches.list_ordered())
    assert ordered_branches["branch1"]["metadata"] == {"description": "branch one"}
    assert "metadata" in ordered_branches["branch2"]

    try:
        ds_main.checkout_version("branch_not_exists")
        assert False, "Expected OSError was not raised"
    except OSError as e:
        if "does not exist" not in str(e):
            raise

    ds_main.branches.delete("branch2")
    with pytest.raises(ValueError, match="branch branch2 does not exist"):
        ds_main.branches.get("branch2")
    branches_after = ds_main.branches.list()
    assert "branch2" not in branches_after
    assert "branch1" in branches_after

    branch1 = ds_main.checkout_version(("branch1", None))
    assert branch1.version == 2
    assert branch1.to_table().combine_chunks() == expected_branch1.combine_chunks()
    branch1 = ds_main.checkout_version(("branch1", 1))
    assert branch1.version == 1
    assert branch1.to_table().combine_chunks() == main_table.combine_chunks()
    branch1.checkout_latest()
    assert branch1.version == 2
    assert branch1.to_table().combine_chunks() == expected_branch1.combine_chunks()


def test_branch_deletion_blockers(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"id": [1, 2]}), tmp_path, max_rows_per_file=1)
    dev = ds.create_branch("dev")
    dev = lance.write_dataset(pa.table({"id": [3]}), dev, mode="append")
    child = dev.create_branch("audit")
    child = lance.write_dataset(pa.table({"id": [4]}), child, mode="append")
    child.create_branch("review")
    ds.tags.create("baseline", 1)
    ds.tags.create("other", ("audit", 3))
    ds.tags.create("release", ("dev", 2))
    ds.tags.create("first", ("dev", 1))

    assert ds.branches.deletion_blockers("dev") == {
        "branches": [("review", 2), ("audit", 2)],
        "tags": [("first", 1), ("release", 2)],
    }
    assert ds.checkout_version("release").count_rows() == 3
    assert child.branches.get("review")["parent_version"] == 3

    with pytest.raises(ValueError, match="branch missing does not exist"):
        ds.branches.deletion_blockers("missing")
    with pytest.raises(ValueError, match="Ref is invalid"):
        ds.branches.deletion_blockers("main")


def test_delete_branch_if_matches(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"id": [1, 2]}), tmp_path, max_rows_per_file=1)
    old = ds.create_branch("dev")
    old.insert(pa.table({"id": [3]}))
    plan = ds.branches.inspect_deletion("dev")
    assert plan == {
        "branch_identifier": ds.branches.get("dev")["branch_identifier"],
        "tags": [],
        "branches": [],
    }

    peer = lance.dataset(tmp_path)
    peer.branches.delete("dev")
    current = peer.create_branch("dev")
    current.insert(pa.table({"id": [4]}))
    assert old.version == current.version
    with pytest.raises(ValueError, match="dev no longer matches"):
        ds.branches.delete_if_matches("dev", plan["branch_identifier"])
    reopened = ds.checkout_version(("dev", None))
    assert sorted(reopened.to_table()["id"].to_pylist()) == [1, 2, 4]

    fresh = ds.branches.inspect_deletion("dev")
    peer.tags.create("release", ("dev", 2))
    with pytest.raises(ValueError, match="release"):
        ds.branches.delete_if_matches("dev", fresh["branch_identifier"])
    peer.tags.delete("release")
    current.insert(pa.table({"id": [5]}))
    ds.branches.delete_if_matches("dev", fresh["branch_identifier"])
    assert "dev" not in peer.branches.list()


def test_branch_get_reads_only_requested_ref(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"id": [1]}), tmp_path)
    ds.create_branch("feature/dev")
    expected = ds.branches.list()["feature/dev"]
    refs = tmp_path / "_refs" / "branches"
    (refs / "broken.json").write_text("invalid JSON")

    assert ds.branches.get("feature/dev") == expected
    with pytest.raises(OSError):
        ds.branches.get("broken")


@pytest.mark.parametrize("branch", ["", "invalid//name", "main"])
def test_branch_get_invalid_name(tmp_path: Path, branch: str):
    ds = lance.write_dataset(pa.table({"id": [1]}), tmp_path)
    with pytest.raises(ValueError, match="Ref is invalid"):
        ds.branches.get(branch)


@pytest.mark.parametrize(
    "branch_options,expected_error_mode,reuse_options",
    [
        pytest.param(None, "best_effort", False, id="inherited"),
        pytest.param(
            {"scheduler_error_mode": "fail_fast"}, "fail_fast", False, id="override"
        ),
        pytest.param({}, None, False, id="empty-override"),
        pytest.param(
            {"scheduler_error_mode": "fail_fast"}, "fail_fast", True, id="reused"
        ),
    ],
)
def test_branch_storage_options_survive_pickle(
    tmp_path, branch_options, expected_error_mode, reuse_options
):
    table = pa.table({"id": list(range(6))})
    lance.write_dataset(table, tmp_path, max_rows_per_file=3)
    parent = lance.dataset(
        tmp_path, storage_options={"scheduler_error_mode": "best_effort"}
    )

    options = dict(branch_options) if branch_options is not None else None
    branch = parent.create_branch("experiment", storage_options=options)
    assert len(branch.get_fragments()) == 2
    initial_mode = (branch.initial_storage_options or {}).get("scheduler_error_mode")
    assert initial_mode == expected_error_mode

    if reuse_options:
        assert options is not None
        options["scheduler_error_mode"] = "best_effort"

    restored = pickle.loads(pickle.dumps(branch))
    restored_mode = (restored.initial_storage_options or {}).get("scheduler_error_mode")
    assert restored_mode == expected_error_mode
    assert restored.uri == branch.uri
    assert restored.to_table() == table
    parent_mode = (parent.initial_storage_options or {}).get("scheduler_error_mode")
    assert parent_mode == "best_effort"


@pytest.mark.parametrize(
    "source_branch,target_branch,selection",
    [
        pytest.param("main", "dev", "version", id="checkout-main-to-dev"),
        pytest.param("dev", "main", "version", id="checkout-dev-to-main"),
        pytest.param("main", "dev", "tag", id="checkout-tag"),
        pytest.param("main", "dev", "open_tag", id="open-tag"),
        pytest.param("main", "main", "version", id="same-main"),
        pytest.param("dev", "dev", "version", id="same-dev"),
    ],
)
def test_branch_snapshot_uri(tmp_path: Path, source_branch, target_branch, selection):
    main = lance.write_dataset(pa.table({"id": [0]}), tmp_path / "data.lance")
    dev = main.create_branch("dev")
    dev = lance.write_dataset(pa.table({"id": [1]}), dev, mode="append")
    main = lance.write_dataset(pa.table({"id": [2]}), main, mode="append")
    assert main.version == dev.version

    branches = {"main": main, "dev": dev}
    source = branches[source_branch]
    target = branches[target_branch]
    source_uri = source.uri
    if selection == "version":
        snapshot = source.checkout_version((target_branch, target.version))
    else:
        target.tags.create("snapshot", (target_branch, target.version))
        if selection == "tag":
            snapshot = source.checkout_version("snapshot")
        else:
            snapshot = lance.dataset(source.uri, version="snapshot")

    expected = target.to_table()
    assert snapshot.to_table() == expected
    assert snapshot.version == target.version
    assert snapshot._ds.uri == target.uri
    assert snapshot.uri == target.uri
    assert lance.dataset(snapshot.uri, version=snapshot.version).to_table() == expected
    restored = pickle.loads(pickle.dumps(snapshot))
    assert restored.uri == target.uri
    assert restored.to_table() == expected
    assert source.uri == source_uri


def test_default_scan_options_nearest(tmp_path: Path) -> None:
    dim = 4
    num_rows = 10

    values = []
    for i in range(num_rows):
        values.extend(float(i) for _ in range(dim))
    value_array = pa.array(values, type=pa.float32())
    vector_array = pa.FixedSizeListArray.from_arrays(value_array, dim)
    table = pa.Table.from_pydict({"vector": vector_array, "id": list(range(num_rows))})

    base_dir = tmp_path / "nearest_default_scan_options"
    lance.write_dataset(table, base_dir)

    query_vec = [0.0] * dim
    default_scan_options = {
        "nearest": {
            "column": "vector",
            "q": query_vec,
            "k": 5,
        },
    }

    ds = lance.dataset(base_dir, default_scan_options=default_scan_options)
    result = ds.to_table()

    assert result.num_rows == 5

    assert "_distance" in result.column_names
    distances = result["_distance"].to_pylist()
    assert distances == sorted(distances)


def test_tracked_files(tmp_path):
    table = pa.table({"x": [1, 2, 3]})
    ds = lance.write_dataset(table, tmp_path / "ds")
    ds.delete("x = 2")  # adds a deletion file

    reader = ds.tracked_files()
    assert isinstance(reader, pa.RecordBatchReader)

    result = reader.read_all()
    assert result.schema.field("version").type == pa.int64()
    assert result.num_rows >= 2  # at least manifest + data file

    types = set(result.column("type").to_pylist())
    assert "manifest" in types
    assert "data file" in types
    assert "deletion file" in types


def test_tracked_files_rejects_recreated_branch(tmp_path):
    table = pa.table({"id": [1, 2]})
    root = lance.write_dataset(table, tmp_path, max_rows_per_file=1)
    old = root.create_branch("exp")

    def data_paths(ds):
        files = ds.tracked_files().read_all().to_pylist()
        return {f["path"] for f in files if f["type"] == "data file"}

    initial = data_paths(old)
    root.checkout_version(("exp", None)).insert(table)
    original = data_paths(old)
    assert initial < original
    root.branches.delete("exp")
    current = root.create_branch("exp")
    current.insert(table)
    replacement = data_paths(current)
    assert replacement - original
    updates = []
    reader = old.tracked_files(progress=lambda *args: updates.append(args))
    with pytest.raises(pa.ArrowInvalid, match="branch exp was deleted and recreated"):
        reader.read_next_batch()
    assert updates == []


def test_all_files(tmp_path):
    table = pa.table({"x": [1, 2, 3]})
    root = tmp_path / "ds"
    ds = lance.write_dataset(table, root)
    (root / "empty").touch()

    reader = ds.all_files()
    assert isinstance(reader, pa.RecordBatchReader)

    result = reader.read_all()
    assert result.schema.field("size_bytes").type == pa.int64()
    files = dict(
        zip(
            result.column("path").to_pylist(),
            result.column("size_bytes").to_pylist(),
            strict=True,
        )
    )
    assert result.num_rows == len(files)
    assert files == {
        path.relative_to(root).as_posix(): path.stat().st_size
        for path in root.rglob("*")
        if path.is_file()
    }
    assert any(path.startswith("data/") and size > 0 for path, size in files.items())
    assert any(path.endswith(".manifest") and size > 0 for path, size in files.items())


# --- write_dataset(n_jobs=...) parallel in-memory writes (issue #1980) ---


def _n_jobs_table(num_rows: int = 1000) -> pa.Table:
    return pa.table(
        {
            "id": pa.array(range(num_rows), pa.int64()),
            "val": pa.array([float(i) for i in range(num_rows)], pa.float32()),
        }
    )


@pytest.mark.parametrize("n_jobs", [None, 1])
@pytest.mark.parametrize(
    "mode, previous_version",
    [
        pytest.param("create", None, id="create"),
        pytest.param("overwrite", None, id="overwrite"),
        pytest.param("overwrite", "0.1", id="overwrite_legacy"),
        pytest.param("overwrite", "2.0", id="overwrite_v2_0"),
        pytest.param("append", None, id="append"),
    ],
)
def test_write_dataset_n_jobs_sequential_all_modes(
    tmp_path: Path, n_jobs, mode, previous_version
):
    previous = _n_jobs_table(2)
    table = _n_jobs_table(10).slice(2)
    uri = tmp_path / "ds"
    if mode != "create":
        lance.write_dataset(previous, uri, data_storage_version=previous_version)

    lance.write_dataset(table, uri, mode=mode, n_jobs=n_jobs)

    ds = lance.dataset(uri)
    expected = pa.concat_tables([previous, table]) if mode == "append" else table
    assert ds.version == (1 if mode == "create" else 2)
    assert ds.to_table() == expected
    if previous_version is not None:
        assert ds.data_storage_version == previous_version


@pytest.mark.parametrize("n_jobs", [2, 4])
@pytest.mark.parametrize(
    "previous_version", [None, "0.1", "2.0"], ids=["new", "legacy", "v2_0"]
)
def test_write_dataset_n_jobs_parallel_correctness(
    tmp_path: Path, n_jobs, previous_version
):
    table = _n_jobs_table(23)
    uri = tmp_path / "ds"
    existing = previous_version is not None
    if existing:
        lance.write_dataset(
            pa.table({"old": [0]}), uri, data_storage_version=previous_version
        )

    lance.write_dataset(
        table, uri, mode="overwrite", n_jobs=n_jobs, data_storage_version="2.1"
    )

    ds = lance.dataset(uri)
    assert ds.version == (2 if existing else 1)
    assert ds.to_table() == table
    assert ds.data_storage_version == "2.1"
    assert ds.read_transaction(ds.version).read_version == (1 if existing else 0)


@pytest.mark.parametrize("data_storage_version", ["2.1", "stable"])
def test_write_dataset_n_jobs_dictionary_chunks(tmp_path: Path, data_storage_version):
    first_value = "first"
    values = [f"value-{i}" for i in range(128)]
    first = pa.DictionaryArray.from_arrays(
        pa.array([0], type=pa.int8()), pa.array([first_value])
    )
    second = pa.DictionaryArray.from_arrays(
        pa.array([*range(128), None], type=pa.int8()), pa.array(values)
    )
    table = pa.table({"label": pa.chunked_array([first, second])})
    uri = tmp_path / "ds"

    lance.write_dataset(
        table,
        uri,
        mode="overwrite",
        n_jobs=2,
        data_storage_version=data_storage_version,
    )

    ds = lance.dataset(uri)
    expected_version = (
        stable_version() if data_storage_version == "stable" else data_storage_version
    )
    assert ds.data_storage_version == expected_version
    assert ds.schema == table.schema
    assert ds.to_table()["label"].to_pylist() == [first_value, *values, None]


@pytest.mark.parametrize("mode", ["create", "append"])
@pytest.mark.parametrize("n_jobs", [2, 4])
def test_write_dataset_n_jobs_unsupported_mode_rejected(tmp_path: Path, n_jobs, mode):
    # Parallel writes currently support only mode="overwrite"; create/append
    # must raise clearly rather than silently degrade their semantics.
    table = _n_jobs_table(10)
    with pytest.raises(ValueError, match="only supports mode='overwrite'"):
        lance.write_dataset(table, str(tmp_path / "ds"), mode=mode, n_jobs=n_jobs)


def test_write_dataset_n_jobs_produces_multiple_fragments(tmp_path: Path):
    table = _n_jobs_table(1000)
    uri = str(tmp_path / "ds")

    lance.write_dataset(table, uri, mode="overwrite", n_jobs=4)

    ds = lance.dataset(uri)
    # Parallel writes fan out into several fragments. The exact count is not a
    # public guarantee, so only assert that more than one fragment was produced.
    assert len(ds.get_fragments()) > 1
    assert ds.count_rows() == 1000


def test_write_dataset_n_jobs_one_matches_sequential(tmp_path: Path):
    table = _n_jobs_table(1000)
    seq_uri = str(tmp_path / "seq")
    one_uri = str(tmp_path / "one")

    lance.write_dataset(table, seq_uri, mode="create")
    lance.write_dataset(table, one_uri, mode="create", n_jobs=1)

    seq = lance.dataset(seq_uri)
    one = lance.dataset(one_uri)
    # n_jobs=1 must be identical to the sequential path, including fragment layout.
    assert len(one.get_fragments()) == len(seq.get_fragments())
    assert one.to_table().to_pydict() == seq.to_table().to_pydict()


@pytest.mark.parametrize("bad", [0, -1, -5])
def test_write_dataset_n_jobs_invalid_value(tmp_path: Path, bad):
    table = _n_jobs_table(10)
    with pytest.raises(ValueError, match="n_jobs must be >= 1"):
        lance.write_dataset(table, str(tmp_path / "ds"), n_jobs=bad)


@pytest.mark.parametrize("bad", [2.5, "2", True, False])
def test_write_dataset_n_jobs_invalid_type(tmp_path: Path, bad):
    table = _n_jobs_table(10)
    with pytest.raises(TypeError, match="n_jobs must be an int or None"):
        lance.write_dataset(table, str(tmp_path / "ds"), n_jobs=bad)


def test_write_dataset_n_jobs_oversized_workers(tmp_path: Path):
    table = _n_jobs_table(3)
    uri = str(tmp_path / "ds")

    # More workers requested than rows: must succeed and cap effective workers
    # at the number of non-empty partitions (no empty fragments).
    lance.write_dataset(table, uri, mode="overwrite", n_jobs=100)

    ds = lance.dataset(uri)
    assert ds.count_rows() == 3
    assert 1 <= len(ds.get_fragments()) <= 3
    assert ds.to_table().sort_by("id").to_pydict() == table.sort_by("id").to_pydict()


@pytest.mark.parametrize("num_rows", [0, 1], ids=["empty", "single_row"])
def test_write_dataset_n_jobs_small_table(tmp_path: Path, num_rows):
    table = _n_jobs_table(num_rows)
    uri = tmp_path / "ds"

    lance.write_dataset(table, uri, mode="overwrite", n_jobs=4)

    ds = lance.dataset(uri)
    assert ds.version == 1
    assert ds.to_table() == table


def test_write_dataset_n_jobs_null_values(tmp_path: Path):
    num_rows = 100
    table = pa.table(
        {
            "id": pa.array(range(num_rows), pa.int64()),
            "maybe": pa.array([None] * num_rows, pa.int64()),
        }
    )
    uri = str(tmp_path / "ds")

    lance.write_dataset(table, uri, mode="overwrite", n_jobs=4)

    ds = lance.dataset(uri)
    assert ds.count_rows() == num_rows
    assert ds.to_table().column("maybe").null_count == num_rows


@pytest.mark.parametrize("converter", [pa.Table.to_reader, pa.Table.to_pandas])
def test_write_dataset_n_jobs_unsupported_input_type(tmp_path: Path, converter):
    with pytest.raises(TypeError, match="only supported for in-memory pyarrow.Table"):
        lance.write_dataset(converter(_n_jobs_table(10)), tmp_path / "ds", n_jobs=2)


def test_write_dataset_n_jobs_unsupported_option(tmp_path: Path):
    table = _n_jobs_table(10)
    with pytest.raises(ValueError, match="cannot be combined with"):
        lance.write_dataset(
            table,
            str(tmp_path / "ds"),
            mode="overwrite",
            n_jobs=2,
            commit_message="hello",
        )


def test_write_dataset_n_jobs_schema_not_silently_ignored(tmp_path: Path):
    table = _n_jobs_table(10)
    # The parallel path uses table.schema directly, so an explicit schema= must
    # be rejected rather than silently ignored.
    other_schema = pa.schema(
        [pa.field("id", pa.int64()), pa.field("val", pa.float64())]
    )
    with pytest.raises(ValueError, match="cannot be combined with.*schema"):
        lance.write_dataset(
            table,
            str(tmp_path / "ds"),
            mode="overwrite",
            n_jobs=2,
            schema=other_schema,
        )


@pytest.fixture
def set_write_progress(monkeypatch):
    """Install a progress callback at the native write boundary."""
    dataset_module = importlib.import_module("lance.dataset")
    write_dataset = dataset_module._write_dataset

    def install(progress):
        def write_with_progress(reader, uri, params, **kwargs):
            return write_dataset(
                reader, uri, {**params, "progress": progress}, **kwargs
            )

        monkeypatch.setattr(dataset_module, "_write_dataset", write_with_progress)

    return install


@pytest.mark.parametrize("old_version", ["0.1", "2.0"], ids=["legacy", "v2_0"])
@pytest.mark.parametrize(
    "num_rows, inherit",
    [
        pytest.param(2, False, id="explicit"),
        pytest.param(2, True, id="inherited"),
        pytest.param(0, False, id="empty"),
        pytest.param(1, True, id="single_row"),
    ],
)
def test_write_dataset_n_jobs_rejects_old_format(
    tmp_path: Path, set_write_progress, old_version, num_rows, inherit
):
    uri = tmp_path / "ds"
    previous = pa.table({"id": [99]})
    if inherit:
        lance.write_dataset(previous, uri, data_storage_version=old_version)
    files_before = {path for path in uri.rglob("*") if path.is_file()}

    class UnexpectedProgress(NoopFragmentWriteProgress):
        def begin(self, fragment, **kwargs):
            raise AssertionError("format rejection must precede fragment writing")

    set_write_progress(UnexpectedProgress())
    expected_version = re.escape(old_version)
    message = rf"require data storage version 2\.1 or later, got {expected_version}"
    with pytest.raises(OSError, match=message):
        lance.write_dataset(
            _n_jobs_table(num_rows),
            uri,
            mode="overwrite",
            n_jobs=2,
            data_storage_version=None if inherit else old_version,
        )

    assert {path for path in uri.rglob("*") if path.is_file()} == files_before
    if inherit:
        ds = lance.dataset(uri)
        assert ds.version == 1
        assert ds.data_storage_version == old_version
        assert ds.to_table() == previous
    else:
        with pytest.raises(ValueError, match="was not found"):
            lance.dataset(uri)


@pytest.mark.parametrize("existing", [False, True], ids=["new", "existing"])
def test_write_dataset_n_jobs_worker_failure_no_commit(
    tmp_path, set_write_progress, existing
):
    uri = tmp_path / "ds"
    previous = pa.table({"id": [99]})
    if existing:
        lance.write_dataset(previous, uri)
    data_dir = uri / "data"
    before = {path for path in data_dir.rglob("*") if path.is_file()}
    table = pa.Table.from_arrays(
        [pa.array([1, 2]), lance.blob_array([b"left", b"right"])],
        schema=pa.schema(
            [
                pa.field("id", pa.int64()),
                lance.blob_field("blob", inline_size_threshold=0),
            ],
            metadata={"lance.blob.managed": "true"},
        ),
    )

    class FailingProgress(NoopFragmentWriteProgress):
        def __init__(self):
            self.lock = threading.Lock()
            self.completed = 0

        def complete(self, fragment):
            with self.lock:
                self.completed += 1
                if self.completed == 2:
                    assert len(list(uri.glob("_blobs/*.blob"))) == 2
                    raise RuntimeError("fragment write failed")

    set_write_progress(FailingProgress())
    with pytest.raises(OSError, match="fragment write failed"):
        lance.write_dataset(
            table, uri, mode="overwrite", n_jobs=2, data_storage_version="2.2"
        )

    assert {path for path in data_dir.rglob("*") if path.is_file()} == before
    assert not list(uri.glob("_blobs/*.blob"))
    if existing:
        ds = lance.dataset(uri)
        assert ds.version == 1
        assert ds.to_table() == previous
    else:
        with pytest.raises(ValueError, match="was not found"):
            lance.dataset(uri)


@pytest.mark.parametrize("n_jobs", [1, 2], ids=["sequential", "parallel"])
def test_write_dataset_n_jobs_overwrite_conflict(tmp_path, set_write_progress, n_jobs):
    uri = tmp_path / "ds"
    lance.write_dataset(pa.table({"id": [0]}), uri)
    data_dir = uri / "data"
    files_before = set(data_dir.glob("*.lance"))

    class CompetingOverwrite(NoopFragmentWriteProgress):
        def __init__(self):
            self.lock = threading.Lock()
            self.started = False

        def begin(self, fragment, **kwargs):
            # The native writer has resolved the destination before staging files.
            with self.lock:
                if self.started:
                    return
                self.started = True

            # The callback runs inside the Lance runtime. Use another process to
            # commit to the same dataset while this writer is still staging files.
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import lance, pyarrow as pa, sys; "
                    "ds = lance.write_dataset(pa.table({'id': [99]}), sys.argv[1], "
                    "mode='overwrite'); assert ds.version == 2",
                    str(uri),
                ],
                check=True,
                timeout=30,
            )

    set_write_progress(CompetingOverwrite())
    with pytest.raises(OSError, match="Retryable commit conflict for version 2"):
        lance.write_dataset(
            pa.table({"id": [1, 2]}), uri, mode="overwrite", n_jobs=n_jobs
        )

    ds = lance.dataset(uri)
    assert ds.version == 2
    assert ds.to_table() == pa.table({"id": [99]})
    winner_files = {
        data_dir / data_file.path
        for fragment in ds.get_fragments()
        for data_file in fragment.data_files()
    }
    assert set(data_dir.glob("*.lance")) == files_before | winner_files


class TestLanceScannerTake:
    def _make_dataset(self, tmp_path, max_rows_per_file=20):
        table = pa.table({"id": pa.array(range(0, 20))})
        return lance.write_dataset(
            table, tmp_path / "ds", max_rows_per_file=max_rows_per_file
        )

    def test_take_filtered_relative_positions(self, tmp_path):
        # issue #9142: take() positions are within the scanner's output, i.e.
        # after the filter is applied — not absolute dataset row numbers.
        ds = self._make_dataset(tmp_path, max_rows_per_file=4)
        scanner = ds.scanner(filter="id % 2 = 0")  # matches id = 0, 2, 4, ...

        # index i selects the i-th matching row: id = 2*i.
        result = scanner.take(0).to_pylist()
        assert result == [{"id": 0}]

        result = scanner.take([0, 2, 4]).to_pylist()
        assert [r["id"] for r in result] == [0, 4, 8]

        position = scanner.to_table()["id"].to_numpy().argmax()
        assert scanner.take(position)["id"].to_pylist() == [18]

    def test_take_without_filter_matches_dataset_take(self, tmp_path):
        ds = self._make_dataset(tmp_path)
        scanner = ds.scanner()

        expected = ds.take([0, 19]).to_pylist()
        result = scanner.take([0, 19]).to_pylist()
        assert result == expected

    @pytest.mark.parametrize("position", [20, 2**64])
    def test_take_out_of_bounds_raises(self, tmp_path, position):
        ds = self._make_dataset(tmp_path)
        scanner = ds.scanner()  # 20 rows

        with pytest.raises(IndexError):
            scanner.take(position)

        with pytest.raises(
            IndexError, match=rf"index {position} is out of bounds.*20 rows"
        ):
            scanner.take([0, position])

    def test_take_empty_indices_raises(self, tmp_path):
        ds = self._make_dataset(tmp_path)
        scanner = ds.scanner()

        with pytest.raises(ValueError):
            scanner.take([])

    def test_take_negative_indices_raises(self, tmp_path):
        ds = self._make_dataset(tmp_path)
        scanner = ds.scanner()

        with pytest.raises(ValueError):
            scanner.take([-1])
        with pytest.raises(ValueError, match="non-negative"):
            scanner.take(np.array([1, -1], dtype=np.int32))

    def test_take_respects_scanner_projection(self, tmp_path):
        table = pa.table(
            {"id": pa.array(range(20)), "val": [f"v{i}" for i in range(20)]}
        )
        ds = lance.write_dataset(table, tmp_path / "ds")
        scanner = ds.scanner(columns=["val"])
        result = scanner.take(0).to_pylist()
        assert result == [{"val": "v0"}]
        assert "id" not in result[0]

    def test_take_spans_multiple_batches(self, tmp_path):
        ds = self._make_dataset(tmp_path, max_rows_per_file=4)
        scanner = ds.scanner(batch_size=4, strict_batch_size=True)
        positions = [2, 3, 4, 5, 7, 8, 19]
        assert scanner.take(positions)["id"].to_pylist() == positions

        # Ordered positions need no second gather across the native batches.
        ordered = scanner.take(range(1, 20, 3))
        assert ordered["id"].to_pylist() == list(range(1, 20, 3))
        assert ordered["id"].num_chunks > 1
        assert scanner.take([1, 1, 5])["id"].to_pylist() == [1, 1, 5]
        assert scanner.take(range(4, 0, -2))["id"].to_pylist() == [4, 2]

    @pytest.mark.parametrize(
        "positions",
        [
            [8, 0, 5, 2, 8, 1, 0, 7],
            np.array([7, 0, 1, 8, 2, 5, 0, 8], dtype=np.int64)[::-1],
            pa.chunked_array([[8, 0, 5], [2, 8, 1, 0, 7]], type=pa.uint64()),
        ],
        ids=["list", "strided-numpy", "chunked-arrow"],
    )
    def test_take_duplicates_and_unsorted(self, tmp_path, positions):
        ds = self._make_dataset(tmp_path, max_rows_per_file=4)
        scanner = ds.scanner(filter="id % 2 = 0", batch_size=1, strict_batch_size=True)
        actual = scanner.take(positions)
        assert actual.equals(scanner.to_table().take(positions))
        assert actual["id"].to_pylist() == [16, 0, 10, 4, 16, 2, 0, 14]

    def test_take_does_not_read_each_batch_in_python(self, tmp_path, monkeypatch):
        ds = self._make_dataset(tmp_path, max_rows_per_file=4)
        scanner = ds.scanner(filter="id BETWEEN 4 AND 5 OR id >= 12", batch_size=2)

        def to_reader(_):
            pytest.fail("take opened a Python batch reader")

        monkeypatch.setattr(type(scanner), "to_reader", to_reader)
        assert scanner.take([2, 0, 2])["id"].to_pylist() == [12, 4, 12]

    def test_take_positions_are_within_limited_output(self, tmp_path):
        ds = self._make_dataset(tmp_path, max_rows_per_file=4)
        scanner = ds.scanner(filter="id % 2 = 0", limit=5, offset=3, batch_size=2)
        positions = [4, 0, 2, 4]
        actual = scanner.take(positions)
        assert actual.equals(scanner.to_table().take(positions))
        assert actual["id"].to_pylist() == [14, 6, 10, 14]

    def test_take_zero_columns_preserves_duplicate_rows(self, tmp_path):
        table = pa.table({"id": range(20)}, metadata={b"source": b"test"})
        ds = lance.write_dataset(table, tmp_path / "ds", max_rows_per_file=4)
        scanner = ds.scanner(columns=[], filter="id % 2 = 0", limit=5)
        result = scanner.take([4, 0, 4])
        assert scanner.take(np.array([4, 0, 4])).shape == (3, 0)
        assert result.shape == (3, 0)
        assert result.schema.equals(scanner.projected_schema, check_metadata=True)
        with pytest.raises(IndexError):
            scanner.take([0, 5])

    def test_take_out_of_bounds_with_scanner_limit(self, tmp_path):
        # The out-of-bounds path must not call count_rows, which rejects
        # scanners carrying a limit (aggregate + limit is invalid).
        ds = self._make_dataset(tmp_path)
        scanner = ds.scanner(limit=5)
        with pytest.raises(IndexError):
            scanner.take(5)

    def test_take_propagates_scan_read_errors(self, tmp_path):
        ds = self._make_dataset(tmp_path)
        next((tmp_path / "ds" / "data").glob("*.lance")).unlink()
        with pytest.raises(pa.ArrowInvalid, match="External error"):
            ds.scanner().take(0)

    @pytest.mark.parametrize(
        "positions",
        [
            pa.array([0, 2]),
            np.array([0, 2], dtype=np.uint64),
            pa.chunked_array([[0], [], [2]], type=pa.int32()),
        ],
        ids=["arrow", "numpy", "chunked-arrow"],
    )
    def test_take_accepts_integer_arrays(self, tmp_path, positions):
        ds = self._make_dataset(tmp_path, max_rows_per_file=5)
        scanner = ds.scanner(filter="id >= 4")
        assert scanner.take(positions)["id"].to_pylist() == [4, 6]

    @pytest.mark.parametrize("positions", [pa.array([-1, 2]), pa.array([0, None])])
    def test_take_rejects_invalid_arrow_positions(self, tmp_path, positions):
        scanner = self._make_dataset(tmp_path).scanner()
        with pytest.raises(ValueError, match="non-negative integers"):
            scanner.take(positions)


@pytest.mark.parametrize(
    "method,keyword,error_type",
    [
        ("cleanup_old_versions", "older_than", OSError),
        ("explain_cleanup_old_versions", "older_than", OSError),
        ("expire_versions", "before", ValueError),
        ("explain_expire_versions", "before", ValueError),
    ],
)
def test_cleanup_rejects_negative_age(tmp_path: Path, method, keyword, error_type):
    # A negative age puts the cutoff in the future, which would remove every old
    # version without any error.
    data = pa.table({"a": [1]})
    lance.write_dataset(data, tmp_path)
    ds = lance.write_dataset(data, tmp_path, mode="append")

    with pytest.raises(error_type, match=f"{keyword} must be non-negative"):
        getattr(ds, method)(**{keyword: timedelta(days=-1)})
    assert len(lance.dataset(tmp_path).versions()) == 2


@pytest.mark.parametrize(
    "options,error_type,match",
    [
        (
            {"interval": "5"},
            TypeError,
            r"auto_cleanup_options\['interval'\]: .*cannot be interpreted as an int",
        ),
        (
            {"older_than_seconds": "2592000"},
            TypeError,
            r"auto_cleanup_options\['older_than_seconds'\]: ",
        ),
        (
            {"interval": -1},
            OverflowError,
            r"auto_cleanup_options\['interval'\]: ",
        ),
        (
            {"older_than_seconds": 2**62},
            ValueError,
            r"auto_cleanup_options\['older_than_seconds'\] is out of range",
        ),
        (True, TypeError, "Mapping"),
    ],
)
def test_auto_cleanup_options_reject_invalid_values(
    tmp_path, options, error_type, match
):
    # Falling back to the default would configure a retention the caller never asked
    # for.
    with pytest.raises(error_type, match=match):
        lance.write_dataset(
            pa.table({"a": [1]}), tmp_path, mode="create", auto_cleanup_options=options
        )


def test_auto_cleanup_options_partial_and_mapping(tmp_path):
    table = pa.table({"a": [1]})
    # A key whose value is None gets its default, like a key that is left out.
    lance.write_dataset(
        table,
        tmp_path / "a",
        auto_cleanup_options={"interval": None, "older_than_seconds": 3600},
    )
    config = lance.dataset(tmp_path / "a").config()
    assert config["lance.auto_cleanup.interval"] == "20"
    assert config["lance.auto_cleanup.older_than"] == "1h"

    # Any mapping is accepted, not only a dict.
    lance.write_dataset(
        table,
        tmp_path / "b",
        auto_cleanup_options=MappingProxyType({"interval": 5}),
    )
    assert lance.dataset(tmp_path / "b").config()["lance.auto_cleanup.interval"] == "5"


def test_auto_cleanup_options_keep_errors_from_index(tmp_path):
    # Only pyo3's own conversion errors get the option name. A ValueError or a
    # TypeError subclass raised by a user's __index__ reaches the caller unchanged.
    class CustomTypeError(TypeError):
        pass

    for raised in [ValueError("bad interval"), CustomTypeError("bad interval")]:

        class Interval:
            def __index__(self):
                raise raised

        with pytest.raises(type(raised)) as exc_info:
            lance.write_dataset(
                pa.table({"a": [1]}),
                tmp_path / type(raised).__name__,
                auto_cleanup_options={"interval": Interval()},
            )
        assert exc_info.value is raised


def test_merge_insert_while_the_handle_is_borrowed(tmp_path: Path):
    # A merge that committed while another call was using the same handle used to
    # raise PanicException ("Already borrowed") after the commit had landed.
    # `take_scan` holds the handle while it calls `__iter__` on its argument, so the
    # merge below always commits inside that borrow.
    uri = tmp_path / "data"
    ds = lance.write_dataset(pa.table({"id": range(10), "value": [0] * 10}), uri)
    stats = []

    class MergeOnIter:
        def __iter__(self):
            new_rows = pa.table({"id": range(10), "value": [1] * 10})
            merge = ds.merge_insert("id").when_matched_update_all()
            stats.append(merge.execute(new_rows))
            return iter([])

    ds._ds.take_scan(MergeOnIter())

    assert stats[0]["num_updated_rows"] == 10
    assert ds.version == 1
    ds.checkout_latest()
    assert ds.version == 2
    assert ds.to_table()["value"].to_pylist() == [1] * 10


@pytest.mark.parametrize("retryable", [True, False])
def test_commit_lock_conflict_error_keeps_type(tmp_path: Path, retryable):
    # A CommitConflictError raised by a custom lock is a commit conflict, not a generic
    # internal OSError. A retryable one is retried; one that is not fails at once.
    commit_module = importlib.import_module("lance.commit")
    lock_calls = []
    max_retries = 3

    @contextlib.contextmanager
    def conflicting_lock(version: int):
        lock_calls.append(version)
        raise commit_module.CommitConflictError("taken", retryable=retryable)

    dataset = lance.write_dataset(pa.table({"a": range(10)}), tmp_path / "data")
    fragment = dataset.get_fragments()[0]

    with pytest.raises(commit_module.CommitConflictError) as exc_info:
        lance.LanceDataset.commit(
            str(tmp_path / "data"),
            lance.LanceOperation.Append([fragment.metadata]),
            read_version=dataset.version,
            commit_lock=conflicting_lock,
            max_retries=max_retries,
        )
    assert exc_info.value.retryable is retryable
    assert len(lock_calls) == (1 + max_retries if retryable else 1)
    assert lance.dataset(tmp_path / "data").version == 1


def test_commit_lock_release_conflict_is_not_a_commit_conflict(tmp_path: Path):
    # A lock that raises CommitConflictError on release does so after the manifest
    # was written. That must not be treated as a rejected commit.
    commit_module = importlib.import_module("lance.commit")
    lock_calls = []

    @contextlib.contextmanager
    def releasing_lock(version: int):
        lock_calls.append(version)
        yield
        raise commit_module.CommitConflictError("release failed", retryable=False)

    dataset = lance.write_dataset(pa.table({"a": range(10)}), tmp_path / "data")
    fragment = dataset.get_fragments()[0]

    with pytest.raises(OSError, match="Error from commit handler") as exc_info:
        lance.LanceDataset.commit(
            str(tmp_path / "data"),
            lance.LanceOperation.Append([fragment.metadata]),
            read_version=dataset.version,
            commit_lock=releasing_lock,
            max_retries=3,
        )
    assert not isinstance(exc_info.value, commit_module.CommitConflictError)
    assert len(lock_calls) == 1
    # The manifest was written before the release failed.
    assert lance.dataset(tmp_path / "data").version == 2


@pytest.mark.parametrize("search", ["vector", "fts"])
def test_ordered_results_preserves_winners(tmp_path, search):
    ids = [3, 0, 4, 1, 2]
    table = pa.table(
        {
            "id": ids,
            "payload": pa.array([bytes([i]) * 512 for i in ids], type=pa.binary(512)),
            "vector": pa.array([[i] for i in ids], type=pa.list_(pa.float32(), 1)),
            "text": [" ".join(["apple"] * (i + 1) + ["pear"] * (5 - i)) for i in ids],
        }
    )
    ds = lance.write_dataset(table, tmp_path, max_rows_per_file=3)
    if search == "fts":
        ds.create_scalar_index("text", "INVERTED")
        query = {"full_text_query": "apple", "limit": 3}
        expected = [4, 3, 2]
    else:
        ds.create_index(
            "vector",
            "IVF_FLAT",
            num_partitions=1,
            ivf_centroids=np.array([[2.0]], dtype=np.float32),
        )
        query = {"nearest": {"column": "vector", "q": [0.0], "k": 3}}
        expected = [0, 1, 2]
    options = {"columns": ["id", "payload"], "batch_size_bytes": 512, **query}
    ranked = ds.to_table(**options)
    assert ranked["id"].to_pylist() == expected
    assert ranked.equals(ds.to_table(ordered_results=True, **options))
    unordered = ds.to_table(ordered_results=False, **options)
    assert ranked.sort_by("id").equals(unordered.sort_by("id"))

    for overrides in ({"offset": 1, "limit": 2}, {"order_by": ["id"]}):
        page = {**options, **overrides}
        expected_page = ds.to_table(**page)
        assert len(expected_page) >= 2
        assert ds.to_table(ordered_results=False, **page).equals(expected_page)

    ds.delete("id = 3")
    tail = pa.Table.from_pylist(
        [
            {
                "id": 5,
                "vector": [0.25],
                "text": "apple " * 15,
                "payload": bytes([5]) * 512,
            }
        ],
        schema=table.schema,
    )
    ds = lance.write_dataset(tail, tmp_path, mode="append")
    mixed = ds.to_table(**options)
    assert 5 in mixed["id"].to_pylist()
    assert 3 not in mixed["id"].to_pylist()
    assert mixed.sort_by("id").equals(
        ds.to_table(ordered_results=False, **options).sort_by("id")
    )


def test_schema_evolution_and_merge_commit_message(tmp_path: Path):
    base = pa.table({"a": [0, 1, 2, 3]})
    ds = lance.write_dataset(base, tmp_path / "dataset")

    ds.add_columns({"b": "a * 2"}, commit_message="Add computed col")
    reopened = lance.dataset(tmp_path / "dataset")
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Add computed col"
    }

    ds.add_columns(pa.field("null_col", pa.int32()), commit_message="Add null col")
    reopened = lance.dataset(tmp_path / "dataset")
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Add null col"
    }

    reader_batch = pa.table({"reader_col": [10, 20, 30, 40]})
    reader = pa.RecordBatchReader.from_batches(
        reader_batch.schema, reader_batch.to_batches()
    )
    ds.add_columns(reader, commit_message="Add reader col")
    reopened = lance.dataset(tmp_path / "dataset")
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Add reader col"
    }

    ds.alter_columns({"path": "b", "name": "b2"}, commit_message="Rename col")
    reopened = lance.dataset(tmp_path / "dataset")
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Rename col"
    }

    ds.alter_columns({"path": "b2", "data_type": pa.int32()}, commit_message="Cast col")
    reopened = lance.dataset(tmp_path / "dataset")
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Cast col"
    }

    ds.drop_columns(["null_col"], commit_message="Drop col")
    reopened = lance.dataset(tmp_path / "dataset")
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Drop col"
    }

    ds.merge(
        pa.table({"a": [0, 1, 2, 3], "m": [100, 200, 300, 400]}),
        "a",
        commit_message="Merge cols",
    )
    reopened = lance.dataset(tmp_path / "dataset")
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Merge cols"
    }

    ds.drop_columns(["reader_col"])
    reopened = lance.dataset(tmp_path / "dataset")
    assert reopened.read_transaction(reopened.version).transaction_properties == {}


def test_index_commit_message(tmp_path: Path):
    base = pa.table(
        {
            "id": range(16),
            "vec": pa.FixedSizeListArray.from_arrays(
                pa.array([float(i) for i in range(16 * 4)], type=pa.float32()), 4
            ),
        }
    )
    ds = lance.write_dataset(base, tmp_path / "dataset", max_rows_per_file=8)

    ds.create_scalar_index("id", "BTREE", name="id_idx", commit_message="Create btree")
    reopened = lance.dataset(tmp_path / "dataset")
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Create btree"
    }

    ds.create_scalar_index("id", "BTREE", name="id_idx_none", commit_message=None)
    reopened = lance.dataset(tmp_path / "dataset")
    assert reopened.read_transaction(reopened.version).transaction_properties == {}

    ds.drop_index("id_idx_none", commit_message="Drop btree")
    reopened = lance.dataset(tmp_path / "dataset")
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Drop btree"
    }

    ds.create_index(
        "vec",
        "IVF_FLAT",
        name="vec_idx",
        num_partitions=2,
        commit_message="Create vector index",
    )
    reopened = lance.dataset(tmp_path / "dataset")
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Create vector index"
    }

    with pytest.raises(ValueError, match="commit_message"):
        ds.create_index(
            "vec",
            "IVF_FLAT",
            num_partitions=2,
            fragment_ids=[0],
            commit_message="Should fail",
        )
    with pytest.raises(ValueError, match="commit_message"):
        ds.create_index(
            "vec",
            "IVF_FLAT",
            num_partitions=2,
            fragment_ids=[0],
            use_torch=True,
            commit_message="Should fail",
        )
    with pytest.raises(ValueError, match="commit_message"):
        ds.create_scalar_index(
            "id", "BTREE", fragment_ids=[0], commit_message="Should fail"
        )
    with pytest.raises(ValueError, match="commit_message"):
        ds.create_index_uncommitted(
            "vec",
            "IVF_FLAT",
            num_partitions=2,
            fragment_ids=[0],
            commit_message="Should fail",
        )
    with pytest.raises(ValueError, match="commit_message"):
        ds.create_index_uncommitted(
            "id",
            "ZONEMAP",
            fragment_ids=[0],
            commit_message="Should fail",
        )

    segments = [
        ds.create_index_uncommitted(
            "id", "ZONEMAP", name="id_zm", fragment_ids=[fragment.fragment_id]
        )
        for fragment in ds.get_fragments()
    ]
    ds.commit_existing_index_segments(
        "id_zm", "id", segments, commit_message="Commit index segments"
    )
    reopened = lance.dataset(tmp_path / "dataset")
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Commit index segments"
    }


def _read_dataset_in_callback(other):
    """Read `other` in each way that a Python callback of another call could."""
    assert other.count_rows() == 10
    assert other.take([1, 3]).num_rows == 2
    assert other.to_table().num_rows == 10
    assert sum(batch.num_rows for batch in other.to_batches()) == 10
    reader = other.scanner().to_reader()
    token = lance.CancelToken()
    token.cancel()
    with token, pytest.raises(Exception, match="lance query cancelled"):
        reader.read_all()

    def broken_slices():
        yield (0, 2)
        raise ValueError("bad slice")

    with pytest.raises(Exception, match="ValueError: bad slice"):
        other._ds.take_scan(broken_slices(), ["b"], 1).read_all()


def test_index_progress_callback_can_read_dataset(tmp_path):
    # PyArrow releases the GIL while it reads a Lance stream. Inside a callback, Lance
    # then used the interpreter without the GIL and crashed the process.
    ds = lance.write_dataset(pa.table({"a": range(4)}), tmp_path / "ds")
    other = lance.write_dataset(pa.table({"b": range(10)}), tmp_path / "other")
    events = []

    def progress(event):
        _read_dataset_in_callback(other)
        events.append(event)

    ds.create_scalar_index("a", "BTREE", progress_callback=progress)
    assert events


def _run_with_udf(ds, path, read):
    def udf(batch):
        read("udf")
        return batch.rename_columns(["copy"])

    ds.add_columns(
        lance.batch_udf(output_schema=pa.schema([("copy", pa.int64())]))(udf)
    )


def _run_with_udf_checkpoint(ds, path, read):
    udf = lance.batch_udf(
        output_schema=pa.schema([("copy", pa.int64())]), checkpoint_file=path / "cache"
    )(lambda batch: batch.rename_columns(["copy"]))
    for name in ["get_batch", "get_fragment", "insert_batch", "insert_fragment"]:
        original = getattr(udf.cache, name)
        setattr(
            udf.cache, name, lambda *args, n=name, f=original: (read(n), f(*args))[1]
        )
    ds.add_columns(udf)


def _run_with_write_progress(ds, path, read):
    class Progress(NoopFragmentWriteProgress):
        def begin(self, fragment, **kwargs):
            read("begin")

        def complete(self, fragment, **kwargs):
            read("complete")

    lance.write_dataset(ds.to_table(), path / "out", progress=Progress())


def _run_with_commit_lock(ds, path, read):
    @contextlib.contextmanager
    def lock(version):
        read("lock")
        yield
        read("release")

    lance.write_dataset(ds.to_table(), ds.uri, mode="append", commit_lock=lock)
    # This commit runs on a worker thread of the Lance runtime.
    lance.dataset(ds.uri, commit_lock=lock).add_columns({"copy": "a"})


def _run_with_row_slices(ds, path, read):
    def slices():
        read("slices")
        yield (0, 2)

    assert ds._ds.take_scan(slices(), ["a"], 1).read_all().num_rows == 2


def _run_with_scan_stats(ds, path, read):
    ds.scanner(scan_stats_callback=lambda _: read("stats")).to_table()


def _run_with_tracked_files(ds, path, read):
    ds.tracked_files(progress=lambda *args: read("progress")).read_all()


@pytest.mark.parametrize(
    ("run", "calls"),
    [
        (_run_with_udf, {"udf"}),
        (
            _run_with_udf_checkpoint,
            {"get_batch", "get_fragment", "insert_batch", "insert_fragment"},
        ),
        (_run_with_write_progress, {"begin", "complete"}),
        (_run_with_commit_lock, {"lock", "release"}),
        (_run_with_row_slices, {"slices"}),
        (_run_with_scan_stats, {"stats"}),
        (_run_with_tracked_files, {"progress"}),
    ],
)
def test_callback_can_read_dataset(tmp_path, run, calls):
    # Lance runs these callbacks on a thread that also drives its tasks. A blocking
    # call inside one used to panic or hang.
    ds = lance.write_dataset(
        pa.table({"a": range(4)}), tmp_path / "ds", max_rows_per_file=2
    )
    other = lance.write_dataset(pa.table({"b": range(10)}), tmp_path / "other")
    seen = set()

    def read(call):
        _read_dataset_in_callback(other)
        seen.add(call)

    run(ds, tmp_path, read)
    assert seen == calls
