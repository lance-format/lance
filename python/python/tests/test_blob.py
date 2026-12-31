# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import gc
import importlib
import io
import pickle
import queue
import random
import shutil
import subprocess
import sys
import tarfile
import textwrap
import threading
import tracemalloc
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lance
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from lance import Blob, BlobColumn, BlobFile, DatasetBasePath
from lance.blob import BlobType
from lance.dataset import ColumnOrdering
from lance.file import LanceFileSession
from lance.fragment import LanceFragment, write_fragments

lance_dataset_module = importlib.import_module("lance.dataset")

LEGACY_BLOB_STORAGE_VERSION = "2.1"


@pytest.mark.parametrize("complete", [False, True], ids=["minimal", "complete"])
@pytest.mark.parametrize("nested", [False, True], ids=["top-level", "nested"])
@pytest.mark.parametrize(
    "child, value",
    [
        ("kind", 0),
        ("position", 0),
        ("size", 5),
        ("blob_id", 1),
        ("blob_uri", "external.bin"),
    ],
)
def test_blob_v2_descriptor_subfield_queries(tmp_path, complete, nested, child, value):
    external = tmp_path / "external.bin"
    external.write_bytes(b"world!")
    blobs = lance.blob_array([b"hello", None, external.as_uri(), b"again"])
    if not complete:
        storage_type = pa.struct(list(blobs.type.storage_type)[:2])
        blob_type = BlobType.__arrow_ext_deserialize__(storage_type, b"")
        storage = pa.StructArray.from_arrays(
            [blobs.storage.field("data"), blobs.storage.field("uri")],
            fields=list(storage_type),
            mask=blobs.is_null(),
        )
        blobs = pa.ExtensionArray.from_storage(blob_type, storage)
    if nested:
        data = pa.table(
            {
                "id": [0, 1, 2, 3],
                "meta": pa.StructArray.from_arrays([blobs], names=["video"]),
            }
        )
        parent = "meta.video"
    else:
        data = pa.table({"id": [0, 1, 2, 3], "video": blobs})
        parent = "video"
    ds = lance.write_dataset(
        data,
        tmp_path / "dataset",
        data_storage_version="2.2",
        initial_bases=[DatasetBasePath(tmp_path.as_uri(), name="external", id=1)],
        max_rows_per_file=3,
        max_rows_per_group=3,
    )
    assert len(ds.get_fragments()) == 2
    descriptors = ds.to_table(columns=[parent])[parent].to_pylist()
    expected = [None if row is None else row[child] for row in descriptors]
    column = f"{parent}.{child}"
    for columns in [[column], [parent, column]]:
        result = ds.to_table(columns=columns)
        assert result.column_names == columns
        assert result[column].to_pylist() == expected

    literal = f"'{value}'" if isinstance(value, str) else str(value)
    expected_ids = [i for i, item in enumerate(expected) if item == value]
    for columns in [["id"], ["id", parent]]:
        result = ds.to_table(columns=columns, filter=f"{column} = {literal}")
        assert result.column_names == columns
        assert result["id"].to_pylist() == expected_ids
        if parent in columns:
            assert result[parent].to_pylist() == [descriptors[i] for i in expected_ids]
        result = ds.to_table(columns=columns, filter=f"{column} IS NULL")
        assert result.column_names == columns
        assert result["id"].to_pylist() == [
            i for i, item in enumerate(expected) if item is None
        ]

    for index, (predicate, deleted_ids) in enumerate(
        [
            (f"{column} = {literal}", expected_ids),
            (f"{column} IS NULL", [1]),
            (f"{column} IS NOT NULL", [0, 2, 3]),
        ]
    ):
        assert ds.to_table(columns=["id"], filter=predicate)["id"].to_pylist() == (
            deleted_ids
        )
        path = shutil.copytree(tmp_path / "dataset", tmp_path / f"delete_{index}")
        deleted = lance.dataset(path)
        deleted.delete(predicate)
        remaining_ids = [i for i in range(4) if i not in deleted_ids]
        result = deleted.to_table(columns=["id", parent])
        assert result["id"].to_pylist() == remaining_ids
        assert result[parent].to_pylist() == [descriptors[i] for i in remaining_ids]


def _blob_row_ids(dataset):
    return dataset.to_table(columns=[], with_row_id=True).column("_rowid").to_pylist()


def _blob_row_addresses(dataset):
    return (
        dataset.to_table(columns=["idx"], with_row_address=True)
        .column("_rowaddr")
        .to_pylist()
    )


def _commit_blob_fragments(dataset_uri, schema, fragments, initial_bases=None):
    operation = lance.LanceOperation.Overwrite(
        schema,
        fragments,
        initial_bases=initial_bases,
    )
    return lance.LanceDataset.commit(dataset_uri, operation)


def _external_blob_table(blob_path, payload=b"hello"):
    blob_path.parent.mkdir(parents=True, exist_ok=True)
    blob_path.write_bytes(payload)
    return pa.table({"blob": lance.blob_array([blob_path.as_uri()])})


def _blob_sidecar_path(data_dir, data_file_key, blob_id):
    sidecar_name = f"{int(f'{blob_id:032b}'[::-1], 2):032b}.blob"
    return data_dir / data_file_key / sidecar_name


def _complete_blob_table(ids, values):
    schema = pa.schema([pa.field("id", pa.int64()), lance.blob_field("blob")])
    return pa.Table.from_arrays(
        [pa.array(ids, type=pa.int64()), lance.blob_array(values)],
        schema=schema,
    )


def _complete_blob_storage_table(data, uri, position, size):
    storage = pa.StructArray.from_arrays(
        [
            pa.array([data], type=pa.large_binary()),
            pa.array([uri], type=pa.utf8()),
            pa.array([position], type=pa.uint64()),
            pa.array([size], type=pa.uint64()),
        ],
        names=["data", "uri", "position", "size"],
    )
    blobs = pa.ExtensionArray.from_storage(BlobType(), storage)
    return pa.Table.from_arrays([blobs], schema=pa.schema([lance.blob_field("blob")]))


def _assert_complete_blob_schema(dataset):
    blob_type = dataset.schema.field("blob").type
    assert isinstance(blob_type, pa.ExtensionType)
    assert blob_type.extension_name == "lance.blob.v2"
    assert [field.name for field in blob_type.storage_type] == [
        "data",
        "uri",
        "position",
        "size",
    ]


def _assert_blob_storage_type_equal(actual, expected):
    assert isinstance(actual, pa.StructType)
    assert isinstance(expected, pa.StructType)
    assert len(actual) == len(expected)
    for actual_field, expected_field in zip(actual, expected):
        assert actual_field.equals(expected_field, check_metadata=True)


def _inline_blob_array(storage_type, value):
    arrays = [
        pa.array([value], type=pa.large_binary()),
        pa.array([None], type=pa.utf8()),
    ]
    if len(storage_type) == 4:
        arrays.extend(
            [
                pa.array([None], type=pa.uint64()),
                pa.array([None], type=pa.uint64()),
            ]
        )
    storage = pa.StructArray.from_arrays(arrays, fields=list(storage_type))
    blob_type = BlobType.__arrow_ext_deserialize__(storage_type, b"")
    return pa.ExtensionArray.from_storage(blob_type, storage)


def _add_columns_blob_v2_values(tmp_path):
    external_base = tmp_path / "external_base"
    external_blob = external_base / "external_blob.bin"
    external_blob.parent.mkdir(parents=True, exist_ok=True)
    external_blob.write_bytes(b"external")

    payloads = [
        b"inline",
        b"p" * (64 * 1024 + 1024),
        b"d" * (4 * 1024 * 1024 + 1024),
        b"external",
    ]
    values = [payloads[0], payloads[1], payloads[2], external_blob.as_uri()]
    initial_bases = [DatasetBasePath(external_base.as_uri(), name="external", id=1)]
    return values, payloads, initial_bases


def _assert_blob_v2_add_columns_result(dataset, column, payloads):
    desc = dataset.to_table(columns=[column]).column(column).chunk(0)

    assert desc.field("kind").to_pylist() == [0, 1, 2, 3]
    assert desc.field("blob_id").to_pylist()[3] == 1
    assert desc.field("blob_uri").to_pylist()[3] == "external_blob.bin"

    blobs = dataset.take_blobs(column, indices=range(len(payloads)))
    assert [blob.readall() for blob in blobs] == payloads


def _dataset_file_set(dataset_path):
    return {
        path.relative_to(dataset_path)
        for path in dataset_path.rglob("*")
        if path.is_file()
    }


def _write_two_fragment_blob_v2_seed_dataset(tmp_path, name):
    values, payloads, initial_bases = _add_columns_blob_v2_values(tmp_path)
    dataset_path = tmp_path / name
    ds = lance.write_dataset(
        pa.table({"id": range(8)}),
        dataset_path,
        data_storage_version="2.2",
        initial_bases=initial_bases,
        max_rows_per_file=4,
        max_rows_per_group=4,
    )
    return ds, dataset_path, values, payloads


def _out_of_order_blob_selection(dataset_with_blobs, selection_kind):
    addresses = _blob_row_addresses(dataset_with_blobs)
    expected = [(addresses[4], b"quux"), (addresses[0], b"foo")]

    if selection_kind == "ids":
        return [
            _blob_row_ids(dataset_with_blobs)[4],
            _blob_row_ids(dataset_with_blobs)[0],
        ], expected
    if selection_kind == "addresses":
        return [addresses[4], addresses[0]], expected
    return [4, 0], expected


def test_blob_read_from_binary():
    values = [b"foo", b"bar", b"baz"]
    data = pa.table(
        {
            "bin": pa.array(values, type=pa.binary()),
            "largebin": pa.array(values, type=pa.large_binary()),
        }
    )

    for col_name in ["bin", "largebin"]:
        blobs = BlobColumn(data.column(col_name))
        assert [blob.read() for blob in blobs] == values


def test_blob_read_from_binary_with_nulls():
    for blob_type in [pa.binary(), pa.large_binary()]:
        values = pa.array([b"foo", None, b""], type=blob_type)
        files = iter(BlobColumn(values))
        assert next(files).read() == b"foo"
        missing, empty = files
        assert missing is None
        assert empty.read() == b""
        assert list(files) == []


def test_blob_reject_invalid_col():
    values = pa.array([1, 2, 3])
    with pytest.raises(ValueError, match="Expected a binary array"):
        BlobColumn(values)


def test_blob_descriptions(tmp_path):
    values = pa.array([b"foo", b"bar", b"baz"], pa.large_binary())
    table = pa.table(
        [values],
        schema=pa.schema(
            [
                pa.field(
                    "blobs", pa.large_binary(), metadata={"lance-encoding:blob": "true"}
                )
            ]
        ),
    )
    ds = lance.write_dataset(
        table,
        tmp_path / "test_ds",
        data_storage_version=LEGACY_BLOB_STORAGE_VERSION,
    )
    # These positions may be surprising but lance pads buffers to 64-byte boundaries
    expected_positions = pa.array([0, 64, 128], pa.uint64())
    expected_sizes = pa.array([3, 3, 3], pa.uint64())
    descriptions = ds.to_table().column("blobs").chunk(0)

    assert descriptions.field(0) == expected_positions
    assert descriptions.field(1) == expected_sizes


def test_scan_blob_as_binary(tmp_path):
    values = [b"foo", b"bar", b"baz"]
    arr = pa.array(values, pa.large_binary())
    table = pa.table(
        [arr],
        schema=pa.schema(
            [
                pa.field(
                    "blobs", pa.large_binary(), metadata={"lance-encoding:blob": "true"}
                )
            ]
        ),
    )
    ds = lance.write_dataset(
        table,
        tmp_path / "test_ds",
        data_storage_version=LEGACY_BLOB_STORAGE_VERSION,
    )

    tbl = ds.scanner(columns=["blobs"], blob_handling="all_binary").to_table()
    assert tbl.column("blobs").to_pylist() == values


def test_sql_blob_as_binary(tmp_path):
    values = [b"foo", b"bar", b"baz"]
    table = pa.table(
        [pa.array(values, pa.large_binary())],
        schema=pa.schema(
            [
                pa.field(
                    "blobs", pa.large_binary(), metadata={"lance-encoding:blob": "true"}
                )
            ]
        ),
    )
    ds = lance.write_dataset(
        table,
        tmp_path / "test_ds",
        data_storage_version=LEGACY_BLOB_STORAGE_VERSION,
    )

    batches = (
        ds.sql("SELECT blobs FROM dataset")
        .blob_handling("all_binary")
        .build()
        .to_batch_records()
    )
    assert pa.Table.from_batches(batches).column("blobs").to_pylist() == values


def test_v2_0_blob_descriptor_projection_and_reads(tmp_path):
    values = [b"abc", b"defgh", b"ijklmnop"]
    blob_field = pa.field(
        "blob", pa.large_binary(), metadata={"lance-encoding:blob": "true"}
    )
    schema = pa.schema([pa.field("id", pa.int32()), blob_field])
    table = pa.table(
        {"id": [0, 1, 2], "blob": values},
        schema=schema,
    )
    ds = lance.write_dataset(table, tmp_path / "test_ds", data_storage_version="2.0")

    for blob_handling in [None, "all_descriptions", "blobs_descriptions"]:
        kwargs = {} if blob_handling is None else {"blob_handling": blob_handling}
        descriptions = ds.scanner(columns=["blob"], **kwargs).to_table().column("blob")
        chunk = descriptions.chunk(0)
        assert chunk.type == pa.struct(
            [
                pa.field("position", pa.uint64()),
                pa.field("size", pa.uint64()),
            ]
        )
        assert chunk.field("size").to_pylist() == [3, 5, 8]

    tbl = ds.scanner(columns=["blob"], blob_handling="all_binary").to_table()
    assert tbl.column("blob").to_pylist() == values
    assert [blob.read() for blob in ds.take_blobs("blob", indices=[0, 1, 2])] == values
    assert ds.read_blobs("blob", indices=[0, 1, 2]) == [
        (0, b"abc"),
        (1, b"defgh"),
        (2, b"ijklmnop"),
    ]


def test_fragment_scan_blob_as_binary(tmp_path):
    values = [b"foo", b"bar", b"baz"]
    arr = pa.array(values, pa.large_binary())
    table = pa.table(
        [arr],
        schema=pa.schema(
            [
                pa.field(
                    "blobs", pa.large_binary(), metadata={"lance-encoding:blob": "true"}
                )
            ]
        ),
    )
    ds = lance.write_dataset(
        table,
        tmp_path / "test_ds",
        data_storage_version=LEGACY_BLOB_STORAGE_VERSION,
    )

    fragment = ds.get_fragments()[0]

    tbl = fragment.scanner(columns=["blobs"], blob_handling="all_binary").to_table()
    assert tbl.column("blobs").to_pylist() == values

    tbl = fragment.to_table(columns=["blobs"], blob_handling="all_binary")
    assert tbl.column("blobs").to_pylist() == values


@pytest.fixture
def dataset_with_blobs(tmp_path):
    values = pa.array([b"foo", b"bar", b"baz"], pa.large_binary())
    idx = pa.array([0, 1, 2], pa.uint64())
    table = pa.table(
        [values, idx],
        schema=pa.schema(
            [
                pa.field(
                    "blobs", pa.large_binary(), metadata={"lance-encoding:blob": "true"}
                ),
                pa.field("idx", pa.uint64()),
            ]
        ),
    )
    ds = lance.write_dataset(
        table,
        tmp_path / "test_ds",
        data_storage_version=LEGACY_BLOB_STORAGE_VERSION,
    )

    values = pa.array([b"qux", b"quux", b"corge"], pa.large_binary())
    idx = pa.array([3, 4, 5], pa.uint64())
    table = pa.table(
        [values, idx],
        schema=pa.schema(
            [
                pa.field(
                    "blobs", pa.large_binary(), metadata={"lance-encoding:blob": "true"}
                ),
                pa.field("idx", pa.uint64()),
            ]
        ),
    )
    ds.insert(table)
    return ds


@pytest.fixture
def dataset_with_mixed_blob_v2(tmp_path):
    external_blob = tmp_path / "external.bin"
    external_blob.write_bytes(b"external")
    payloads = [b"in", b"packed!!", b"dedicated payload", b"external", None, b""]
    values = [
        payloads[0],
        payloads[1],
        payloads[2],
        external_blob.as_uri(),
        None,
        payloads[5],
    ]
    schema = pa.schema(
        [
            lance.blob_field(
                "blobs",
                inline_size_threshold=4,
                dedicated_size_threshold=12,
            ),
            pa.field("idx", pa.uint64()),
        ]
    )
    table = pa.table(
        {"blobs": lance.blob_array(values), "idx": range(len(values))}, schema=schema
    )
    dataset = lance.write_dataset(
        table,
        tmp_path / "mixed_blob_v2",
        data_storage_version="2.2",
        allow_external_blob_outside_bases=True,
        max_rows_per_file=2,
        max_rows_per_group=2,
    )
    assert len(dataset.get_fragments()) == 3
    with pytest.raises(
        (ValueError, OSError), match="allow_external_blob_outside_bases"
    ):
        lance.dataset(dataset.uri).to_table(blob_handling="all_binary")
    dataset = lance.dataset(
        dataset.uri, read_params={"allow_external_blob_outside_bases": True}
    )
    return dataset, payloads


@pytest.mark.parametrize("namespace", [False, True], ids=["uri", "namespace"])
def test_external_blob_read_opt_in_survives_reopen(tmp_path, namespace):
    source = tmp_path / "sample.bin"
    source.write_bytes(b"shared")
    uri = tmp_path / "dataset.lance"
    table = pa.table({"blob": lance.blob_array([source.as_uri()])})
    written = lance.write_dataset(
        table, uri, data_storage_version="2.2", allow_external_blob_outside_bases=True
    )
    with pytest.raises(
        (ValueError, OSError), match="allow_external_blob_outside_bases"
    ):
        written.to_table(blob_handling="all_binary")
    read_params = {"allow_external_blob_outside_bases": True}
    if namespace:
        from lance_namespace import DescribeTableResponse, LanceNamespace

        class FixtureNamespace(LanceNamespace):
            def namespace_id(self):
                return "blob-read-fixture"

            def describe_table(self, request):
                return DescribeTableResponse(location=str(uri))

        opened = lance.dataset(
            namespace_client=FixtureNamespace(),
            table_id=["sample"],
            read_params=read_params,
        )
        state = opened.checkout_version(1).__getstate__()
        restored = type(opened).__deserialize__(*state)
    else:
        opened = lance.dataset(uri, read_params=read_params)
        restored = pickle.loads(pickle.dumps(opened.checkout_version(1)))
    assert restored.to_table(blob_handling="all_binary")["blob"].to_pylist() == [
        b"shared"
    ]


def test_blob_files(dataset_with_blobs):
    row_ids = (
        dataset_with_blobs.to_table(columns=[], with_row_id=True)
        .column("_rowid")
        .to_pylist()
    )
    blobs = dataset_with_blobs.take_blobs("blobs", ids=row_ids)

    for expected in [b"foo", b"bar", b"baz"]:
        with blobs.pop(0) as f:
            assert f.read() == expected


def test_blob_files_close_no_shutdown_panic(tmp_path):
    script = textwrap.dedent(
        f"""
        import pyarrow as pa
        import lance

        table = pa.table(
            [pa.array([b"foo", b"bar"], pa.large_binary())],
            schema=pa.schema(
                [
                    pa.field(
                        "blob",
                        pa.large_binary(),
                        metadata={{"lance-encoding:blob": "true"}},
                    )
                ]
            ),
        )
        ds = lance.write_dataset(
            table,
            {str(tmp_path / "ds")!r},
            data_storage_version={LEGACY_BLOB_STORAGE_VERSION!r},
        )
        row_ids = ds.to_table(columns=[], with_row_id=True).column("_rowid").to_pylist()
        blobs = ds.take_blobs("blob", ids=row_ids)
        for blob in blobs:
            blob.close()
        print("done")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "interpreter_lifecycle.rs" not in result.stderr
    assert "The Python interpreter is not initialized" not in result.stderr


def test_blob_files_by_address(dataset_with_blobs):
    addresses = (
        dataset_with_blobs.to_table(columns=[], with_row_address=True)
        .column("_rowaddr")
        .to_pylist()
    )
    blobs = dataset_with_blobs.take_blobs("blobs", addresses=addresses)

    for expected in [b"foo", b"bar", b"baz"]:
        with blobs.pop(0) as f:
            assert f.read() == expected


def test_blob_files_by_address_with_stable_row_ids(tmp_path):
    table = pa.table(
        {
            "blobs": pa.array([b"foo"], pa.large_binary()),
            "idx": pa.array([0], pa.uint64()),
        },
        schema=pa.schema(
            [
                pa.field(
                    "blobs", pa.large_binary(), metadata={"lance-encoding:blob": "true"}
                ),
                pa.field("idx", pa.uint64()),
            ]
        ),
    )
    ds = lance.write_dataset(
        table,
        tmp_path / "test_ds",
        data_storage_version=LEGACY_BLOB_STORAGE_VERSION,
        enable_stable_row_ids=True,
    )

    ds.insert(
        pa.table(
            {
                "blobs": pa.array([b"bar"], pa.large_binary()),
                "idx": pa.array([1], pa.uint64()),
            },
            schema=table.schema,
        )
    )

    t = ds.to_table(columns=["idx"], with_row_address=True)
    row_idx = t.column("idx").to_pylist().index(1)
    addr = t.column("_rowaddr").to_pylist()[row_idx]

    blobs = ds.take_blobs("blobs", addresses=[addr])
    assert len(blobs) == 1
    with blobs[0] as f:
        assert f.read() == b"bar"


def test_blob_by_indices(tmp_path, dataset_with_blobs):
    indices = [0, 4]
    blobs = dataset_with_blobs.take_blobs("blobs", indices=indices)

    blobs2 = dataset_with_blobs.take_blobs("blobs", ids=[0, (1 << 32) + 1])
    assert len(blobs) == len(blobs2)
    for b1, b2 in zip(blobs, blobs2):
        with b1 as f1, b2 as f2:
            assert f1.read() == f2.read()


@pytest.mark.parametrize("selection_kind", ["ids", "addresses", "indices"])
@pytest.mark.parametrize(
    "values",
    [
        pytest.param([0, -1], id="list"),
        pytest.param((0, -1), id="tuple"),
        pytest.param(range(0, -2, -1), id="range"),
        pytest.param([np.int64(0), np.int64(-1)], id="numpy-scalars"),
        pytest.param(np.array([0, -1]), id="numpy-array"),
        pytest.param(pa.array([0, -1], pa.int64()), id="arrow-array"),
        pytest.param(pa.chunked_array([[0], [-1]]), id="chunked-array"),
    ],
)
def test_take_blobs_rejects_negative_selection(
    dataset_with_blobs, selection_kind, values
):
    match = f"{selection_kind} must be non-negative integers, got -1"
    with pytest.raises(ValueError, match=match):
        dataset_with_blobs.take_blobs("blobs", **{selection_kind: values})


def test_take_blobs_accepts_range(dataset_with_blobs):
    from_range = dataset_with_blobs.take_blobs("blobs", indices=range(2))
    from_list = dataset_with_blobs.take_blobs("blobs", indices=[0, 1])
    assert len(from_range) == len(from_list) == 2
    for b1, b2 in zip(from_range, from_list):
        with b1 as f1, b2 as f2:
            assert f1.read() == f2.read()


@pytest.mark.parametrize(
    ("selection_kind", "selection_values", "expected"),
    [
        ("ids", [0, (1 << 32) + 1], [(0, b"foo"), ((1 << 32) + 1, b"quux")]),
        ("addresses", [0, (1 << 32) + 1], [(0, b"foo"), ((1 << 32) + 1, b"quux")]),
        ("indices", [0, 4], [(0, b"foo"), ((1 << 32) + 1, b"quux")]),
    ],
)
def test_read_blobs(dataset_with_blobs, selection_kind, selection_values, expected):
    kwargs = {selection_kind: selection_values}

    blobs = dataset_with_blobs.read_blobs(
        "blobs",
        **kwargs,
        io_buffer_size=1024,
        preserve_order=True,
    )

    assert blobs == expected


def test_read_blobs_requires_single_selector(dataset_with_blobs):
    with pytest.raises(
        ValueError, match="Exactly one of ids, indices, or addresses must be specified"
    ):
        dataset_with_blobs.read_blobs("blobs", ids=[0], indices=[0])


def test_read_blobs_requires_selector(dataset_with_blobs):
    with pytest.raises(
        ValueError, match="Exactly one of ids, indices, or addresses must be specified"
    ):
        dataset_with_blobs.read_blobs("blobs")


def test_read_blobs_rejects_non_blob_column(dataset_with_blobs):
    with pytest.raises(ValueError, match="not a blob column"):
        dataset_with_blobs.read_blobs("idx", indices=[0])


@pytest.mark.parametrize(
    ("selection_kind", "selection_values", "expected"),
    [
        (
            "ids",
            pa.array([0, (1 << 32) + 1], type=pa.uint64()),
            [(0, b"foo"), ((1 << 32) + 1, b"quux")],
        ),
        (
            "addresses",
            pa.array([0, (1 << 32) + 1], type=pa.uint64()),
            [(0, b"foo"), ((1 << 32) + 1, b"quux")],
        ),
        (
            "indices",
            pa.array([0, 4], type=pa.uint64()),
            [(0, b"foo"), ((1 << 32) + 1, b"quux")],
        ),
    ],
)
def test_read_blobs_accepts_arrow_array_selectors(
    dataset_with_blobs, selection_kind, selection_values, expected
):
    kwargs = {selection_kind: selection_values}

    blobs = dataset_with_blobs.read_blobs("blobs", **kwargs)

    assert blobs == expected


@pytest.mark.parametrize(
    ("selection_kind", "selection_values"),
    [
        ("ids", []),
        ("addresses", []),
        ("indices", []),
        ("ids", pa.array([], type=pa.uint64())),
        ("addresses", pa.array([], type=pa.uint64())),
        ("indices", pa.array([], type=pa.uint64())),
    ],
)
def test_read_blobs_accepts_empty_selection(
    dataset_with_blobs, selection_kind, selection_values
):
    kwargs = {selection_kind: selection_values}

    assert dataset_with_blobs.read_blobs("blobs", **kwargs) == []


@pytest.mark.parametrize(
    ("planner_kwargs", "error_message"),
    [
        ({"io_buffer_size": 0}, "io_buffer_size must be greater than 0"),
    ],
)
def test_read_blobs_rejects_invalid_planner_options(
    dataset_with_blobs, planner_kwargs, error_message
):
    with pytest.raises(ValueError, match=error_message):
        dataset_with_blobs.read_blobs("blobs", indices=[0], **planner_kwargs)


@pytest.mark.parametrize("selection_kind", ["ids", "addresses", "indices"])
def test_read_blobs_preserves_input_order(dataset_with_blobs, selection_kind):
    selection_values, expected = _out_of_order_blob_selection(
        dataset_with_blobs, selection_kind
    )
    kwargs = {selection_kind: selection_values}

    blobs = dataset_with_blobs.read_blobs("blobs", **kwargs, preserve_order=True)

    assert blobs == expected


@pytest.mark.parametrize("selection_kind", ["ids", "addresses", "indices"])
def test_read_blobs_without_preserve_order_returns_same_rows(
    dataset_with_blobs, selection_kind
):
    selection_values, expected = _out_of_order_blob_selection(
        dataset_with_blobs, selection_kind
    )
    kwargs = {selection_kind: selection_values}

    blobs = dataset_with_blobs.read_blobs("blobs", **kwargs, preserve_order=False)

    assert sorted(blobs) == sorted(expected)


@pytest.mark.parametrize("selection_kind", ["ids", "addresses", "indices"])
@pytest.mark.parametrize(
    "selected_indices",
    [
        [0, 5],
        [0, 5, 4],
        [5],
        [0, 5, 1],
        [4, 4, 5],
    ],
)
def test_blob_selection_apis_preserve_nulls_and_empty_values(
    dataset_with_mixed_blob_v2, selection_kind, selected_indices
):
    dataset, payloads = dataset_with_mixed_blob_v2
    if selection_kind == "ids":
        all_selectors = _blob_row_ids(dataset)
    elif selection_kind == "addresses":
        all_selectors = _blob_row_addresses(dataset)
    else:
        all_selectors = list(range(len(payloads)))
    selectors = [all_selectors[index] for index in selected_indices]
    kwargs = {selection_kind: selectors}
    expected = [payloads[index] for index in selected_indices]

    blob_files = dataset.take_blobs("blobs", **kwargs)
    assert [None if blob is None else blob.readall() for blob in blob_files] == expected

    blobs = dataset.read_blobs("blobs", **kwargs, preserve_order=True)
    assert [data for _, data in blobs] == expected


@pytest.mark.parametrize("selection_kind", ["ids", "addresses", "indices"])
def test_read_blob_ranges_mixed_sources_preserves_request_identity(
    dataset_with_mixed_blob_v2, selection_kind
):
    dataset, payloads = dataset_with_mixed_blob_v2
    selected_indices = [3, 1, 1, 0, 2, 4, 5]
    ranges = [(1, 3), (2, 4), (0, 4), (1, 1), (5, 0), (0, 0), (0, 0)]
    addresses = _blob_row_addresses(dataset)
    if selection_kind == "ids":
        all_selectors = _blob_row_ids(dataset)
    elif selection_kind == "addresses":
        all_selectors = addresses
    else:
        all_selectors = list(range(len(payloads)))
    selectors = [all_selectors[index] for index in selected_indices]
    requests = [
        (row, offset, length) for row, (offset, length) in zip(selectors, ranges)
    ]

    results = dataset.read_blob_ranges(
        "blobs",
        requests,
        selector=selection_kind,
        io_buffer_size=1024,
        preserve_order=True,
    )

    expected = []
    for request_index, (row_index, (offset, length)) in enumerate(
        zip(selected_indices, ranges)
    ):
        payload = payloads[row_index]
        expected.append(
            (
                request_index,
                addresses[row_index],
                None if payload is None else payload[offset : offset + length],
            )
        )
    assert results == expected


def test_blob_selection_apis_preserve_blob_v1_nulls_and_empty_values(tmp_path):
    schema = pa.schema(
        [
            pa.field(
                "blobs",
                pa.large_binary(),
                metadata={"lance-encoding:blob": "true"},
            ),
            pa.field("idx", pa.uint64()),
        ]
    )
    dataset = lance.write_dataset(
        pa.table({"blobs": [None, b"", b"abc"], "idx": range(3)}, schema=schema),
        tmp_path / "blob_v1_nulls",
        data_storage_version="2.0",
    )
    addresses = _blob_row_addresses(dataset)

    blob_files = dataset.take_blobs("blobs", indices=[0, 1, 2])
    assert [None if blob is None else blob.readall() for blob in blob_files] == [
        None,
        b"",
        b"abc",
    ]

    blobs = dataset.read_blobs("blobs", indices=[0, 1, 2])
    assert [data for _, data in blobs] == [None, b"", b"abc"]

    results = dataset.read_blob_ranges(
        "blobs",
        [(0, 0, 0), (0, 0, 1), (1, 0, 0), (2, 1, 1)],
        selector="indices",
    )

    assert results == [
        (0, addresses[0], None),
        (1, addresses[0], None),
        (2, addresses[1], b""),
        (3, addresses[2], b"b"),
    ]


def test_read_blob_ranges_without_preserve_order_keeps_request_identity(
    dataset_with_mixed_blob_v2,
):
    dataset, _ = dataset_with_mixed_blob_v2
    results = dataset.read_blob_ranges(
        "blobs",
        [(3, 0, 1), (4, 0, 1), (1, 1, 2), (0, 0, 2)],
        selector="indices",
        preserve_order=False,
    )

    assert sorted(results) == sorted(
        [
            (0, _blob_row_addresses(dataset)[3], b"e"),
            (1, _blob_row_addresses(dataset)[4], None),
            (2, _blob_row_addresses(dataset)[1], b"ac"),
            (3, _blob_row_addresses(dataset)[0], b"in"),
        ]
    )


@pytest.mark.parametrize(
    ("requests", "message"),
    [
        ([(0, 2**64 - 1, 2)], "offset \\+ length overflowed"),
        ([(0, 0, 4)], "exceeds blob size"),
    ],
)
def test_read_blob_ranges_rejects_invalid_ranges(
    dataset_with_mixed_blob_v2, requests, message
):
    dataset, _ = dataset_with_mixed_blob_v2

    with pytest.raises(ValueError, match=message):
        dataset.read_blob_ranges("blobs", requests, selector="indices")


def test_read_blob_ranges_rejects_invalid_selector(dataset_with_mixed_blob_v2):
    dataset, _ = dataset_with_mixed_blob_v2

    with pytest.raises(ValueError, match="selector must be one of"):
        dataset.read_blob_ranges("blobs", [], selector="offsets")


def test_read_blob_ranges_accepts_empty_batch(dataset_with_mixed_blob_v2):
    dataset, _ = dataset_with_mixed_blob_v2

    assert dataset.read_blob_ranges("blobs", [], selector="indices") == []


def test_read_blob_files_preserves_handles_nulls_and_empty_values(
    dataset_with_mixed_blob_v2,
):
    dataset, payloads = dataset_with_mixed_blob_v2
    selected_indices = [3, 1, 1, 0, 2, 4, 5]
    handles = dataset.take_blobs("blobs", indices=selected_indices)

    results = lance.read_blob_files(handles, io_buffer_size=1024)

    assert results == [
        (request_index, payloads[row_index])
        for request_index, row_index in enumerate(selected_indices)
    ]


def test_read_blob_files_does_not_move_cursor(dataset_with_mixed_blob_v2):
    dataset, payloads = dataset_with_mixed_blob_v2
    (handle,) = dataset.take_blobs("blobs", indices=[2])
    assert handle.read(4) == payloads[2][:4]

    assert lance.read_blob_files([handle]) == [(0, payloads[2])]
    assert handle.read() == payloads[2][4:]


def test_read_blob_files_without_preserve_order_keeps_request_identity(
    dataset_with_mixed_blob_v2,
):
    dataset, payloads = dataset_with_mixed_blob_v2
    handles = dataset.take_blobs("blobs", indices=[2, 4, 0, 2])

    results = lance.read_blob_files(handles, preserve_order=False)

    assert sorted(results, key=lambda result: result[0]) == [
        (0, payloads[2]),
        (1, None),
        (2, payloads[0]),
        (3, payloads[2]),
    ]


def test_read_blob_files_reads_legacy_blob_columns(dataset_with_blobs):
    handles = dataset_with_blobs.take_blobs("blobs", indices=[4, 0])

    assert lance.read_blob_files(handles) == [(0, b"quux"), (1, b"foo")]


def test_read_blob_files_skip_descriptor_reads(dataset_with_mixed_blob_v2):
    dataset, payloads = dataset_with_mixed_blob_v2
    # Inline, packed and dedicated payloads across two fragments.
    indices = [0, 1, 2]
    handles = dataset.take_blobs("blobs", indices=indices)

    dataset.io_stats_incremental()
    by_handles = lance.read_blob_files(handles)
    handle_reads = dataset.io_stats_incremental().read_iops
    by_rows = dataset.read_blobs("blobs", indices=indices)
    row_reads = dataset.io_stats_incremental().read_iops

    expected = [payloads[index] for index in indices]
    assert [data for _, data in by_handles] == expected
    assert [data for _, data in by_rows] == expected
    assert handle_reads == len(indices)
    assert row_reads > handle_reads


def test_read_blob_files_outlive_later_commits(dataset_with_mixed_blob_v2):
    dataset, payloads = dataset_with_mixed_blob_v2
    handles = dataset.take_blobs("blobs", indices=[1, 2])

    dataset.delete("true")
    assert dataset.count_rows() == 0

    assert lance.read_blob_files(handles) == [(0, payloads[1]), (1, payloads[2])]


@pytest.mark.parametrize("preserve_order", [True, False])
def test_read_blob_file_ranges_mixed_sources_preserves_request_identity(
    dataset_with_mixed_blob_v2,
    preserve_order,
):
    dataset, payloads = dataset_with_mixed_blob_v2
    selected_indices = [3, 1, 1, 0, 2, 4, 5]
    ranges = [(1, 3), (2, 4), (0, 4), (1, 1), (5, 0), (0, 0), (0, 0)]
    handles = dataset.take_blobs("blobs", indices=selected_indices)
    requests = [
        (handle, offset, length) for handle, (offset, length) in zip(handles, ranges)
    ]

    results = lance.read_blob_file_ranges(
        requests, io_buffer_size=1024, io_parallelism=2, preserve_order=preserve_order
    )
    if not preserve_order:
        results.sort(key=lambda result: result[0])

    expected = []
    for request_index, (row_index, (offset, length)) in enumerate(
        zip(selected_indices, ranges)
    ):
        payload = payloads[row_index]
        expected.append(
            (
                request_index,
                None if payload is None else payload[offset : offset + length],
            )
        )
    assert results == expected


@pytest.mark.parametrize(
    ("offset", "length", "message"),
    [
        (2**64 - 1, 2, "offset \\+ length overflowed"),
        (0, 3, "request 0 is invalid: .*exceeds blob size"),
    ],
)
def test_read_blob_file_ranges_rejects_invalid_ranges(
    dataset_with_mixed_blob_v2, offset, length, message
):
    dataset, _ = dataset_with_mixed_blob_v2
    (handle,) = dataset.take_blobs("blobs", indices=[0])

    with pytest.raises(ValueError, match=message):
        lance.read_blob_file_ranges([(handle, offset, length)])


def test_read_blob_file_ranges_null_handle_skips_bounds():
    assert lance.read_blob_file_ranges([(None, 10, 10)]) == [(0, None)]
    with pytest.raises(ValueError, match=r"offset \+ length overflowed"):
        lance.read_blob_file_ranges([(None, 2**64 - 1, 1)])


def test_read_blob_files_rejects_closed_handle(dataset_with_mixed_blob_v2):
    dataset, _ = dataset_with_mixed_blob_v2
    (handle,) = dataset.take_blobs("blobs", indices=[1])
    handle.close()

    with pytest.raises(ValueError, match="already closed"):
        lance.read_blob_files([handle])


def test_read_blob_files_rejects_non_blob_file():
    with pytest.raises(TypeError, match="Expected a lance.BlobFile or None, got int"):
        lance.read_blob_files([0])
    with pytest.raises(TypeError, match="Expected a lance.BlobFile or None, got int"):
        lance.read_blob_file_ranges([(0, 0, 1)])


def test_read_blob_files_accept_empty_batch():
    assert lance.read_blob_files([]) == []
    assert lance.read_blob_file_ranges([]) == []
    assert lance.read_blob_files([None, None]) == [(0, None), (1, None)]


@pytest.mark.parametrize("option", ["io_buffer_size", "io_parallelism"])
def test_read_blob_files_reject_zero_io_options(option):
    with pytest.raises(ValueError, match=f"{option} must be greater than 0"):
        lance.read_blob_files([], **{option: 0})
    with pytest.raises(ValueError, match=f"{option} must be greater than 0"):
        lance.read_blob_file_ranges([], **{option: 0})


def test_read_blob_files_mix_datasets(tmp_path):
    handles = []
    for name, payload in [("first", b"abc"), ("second", b"xyz")]:
        table = pa.table(
            {"blobs": lance.blob_array([payload])},
            schema=pa.schema([lance.blob_field("blobs")]),
        )
        dataset = lance.write_dataset(
            table, tmp_path / name, data_storage_version="2.2"
        )
        handles.extend(dataset.take_blobs("blobs", indices=[0]))
    del dataset
    assert lance.read_blob_files(handles[::-1]) == [(0, b"xyz"), (1, b"abc")]
    assert lance.read_blob_file_ranges(
        [(handles[1], 1, 2), (None, 0, 0), (handles[0], 0, 1)]
    ) == [(0, b"yz"), (1, None), (2, b"a")]


def test_blob_file_seek(tmp_path, dataset_with_blobs):
    row_ids = (
        dataset_with_blobs.to_table(columns=[], with_row_id=True)
        .column("_rowid")
        .to_pylist()
    )
    blobs = dataset_with_blobs.take_blobs("blobs", ids=row_ids)
    with blobs[1] as f:
        assert f.seek(1) == 1
        assert f.read(1) == b"a"
        assert f.seek(-1, io.SEEK_CUR) == 1
        assert f.seek(-1, io.SEEK_END) == 2


@pytest.mark.parametrize(
    "whence",
    [
        pytest.param(io.SEEK_SET, id="set"),
        pytest.param(io.SEEK_CUR, id="cur"),
        pytest.param(io.SEEK_END, id="end"),
    ],
)
def test_blob_file_negative_seek_raises_value_error(dataset_with_blobs, whence):
    blob = dataset_with_blobs.take_blobs("blobs", indices=[1])[0]
    offset = -(blob.size() + 1) if whence == io.SEEK_END else -1
    with pytest.raises(ValueError, match="negative seek value -1"):
        blob.seek(offset, whence)
    assert blob.tell() == 0


def test_blob_file_negative_seek_does_not_move_cursor(dataset_with_blobs):
    blob = dataset_with_blobs.take_blobs("blobs", indices=[1])[0]
    blob.seek(2)
    with pytest.raises(ValueError, match="negative seek value -1"):
        blob.seek(-1)
    assert blob.tell() == 2


@pytest.mark.parametrize(("method", "size"), [("read", -1), ("read", 4), ("read1", 4)])
def test_blob_file_read_past_eof_leaves_cursor(dataset_with_blobs, method, size):
    with dataset_with_blobs.take_blobs("blobs", indices=[1])[0] as blob:
        past_eof = blob.size() + 1
        assert blob.seek(past_eof) == past_eof
        assert getattr(blob, method)(size) == b""
        assert blob.tell() == past_eof


@pytest.mark.parametrize(
    "ranges",
    [
        pytest.param([], id="empty_list"),
        pytest.param([(0, 0), (4, 0)], id="empty_ranges"),
        pytest.param([(2, 1), (0, 1), (1, 1)], id="non_monotonic"),
        pytest.param([(1, 2), (0, 4), (1, 2), (0, 0), (2, 2)], id="dup_overlap"),
    ],
)
def test_blob_file_read_ranges_matches_read_range(dataset_with_blobs, ranges):
    row_ids = _blob_row_ids(dataset_with_blobs)
    blobs = dataset_with_blobs.take_blobs("blobs", ids=row_ids)
    with blobs[4] as f:
        expected = [f.read_range(offset, length) for offset, length in ranges]
        assert f.read_ranges(ranges) == expected


def test_blob_file_read_ranges_preserves_input_order(dataset_with_blobs):
    row_ids = _blob_row_ids(dataset_with_blobs)
    blobs = dataset_with_blobs.take_blobs("blobs", ids=row_ids)
    with blobs[1] as f:
        assert f.read_ranges([(2, 1), (0, 1), (1, 2)]) == [b"r", b"b", b"ar"]


def test_blob_file_read_ranges_does_not_change_cursor(dataset_with_blobs):
    row_ids = _blob_row_ids(dataset_with_blobs)
    blobs = dataset_with_blobs.take_blobs("blobs", ids=row_ids)
    with blobs[1] as f:
        assert f.tell() == 0
        assert f.read_ranges([(0, 3)]) == [b"bar"]
        assert f.tell() == 0
        f.seek(2)
        assert f.read_ranges([(2, 1), (0, 3)]) == [b"r", b"bar"]
        assert f.tell() == 2
        assert f.read(1) == b"r"


@pytest.mark.parametrize(
    ("ranges", "message"),
    [
        pytest.param([(2**64 - 1, 2)], "offset \\+ length overflowed", id="overflow"),
        pytest.param([(0, 1), (1, 100)], "exceeds blob size", id="out_of_bounds"),
    ],
)
def test_blob_file_read_ranges_rejects_invalid_ranges(
    dataset_with_blobs, ranges, message
):
    row_ids = _blob_row_ids(dataset_with_blobs)
    blobs = dataset_with_blobs.take_blobs("blobs", ids=row_ids)
    with blobs[0] as f:
        with pytest.raises(ValueError, match=message):
            f.read_ranges(ranges)
        assert f.tell() == 0


def test_null_blobs(tmp_path):
    table = pa.table(
        {
            "id": range(100),
            "blob": pa.array([None] * 100, pa.large_binary()),
        },
        schema=pa.schema(
            [
                pa.field("id", pa.uint64()),
                pa.field(
                    "blob", pa.large_binary(), metadata={"lance-encoding:blob": "true"}
                ),
            ]
        ),
    )
    ds = lance.write_dataset(
        table,
        tmp_path / "test_ds",
        data_storage_version=LEGACY_BLOB_STORAGE_VERSION,
    )

    blobs = ds.take_blobs("blob", ids=range(100))
    assert blobs == [None] * 100

    ds.insert(pa.table({"id": pa.array(range(100, 200), pa.uint64())}))

    ds.add_columns(
        pa.field(
            "more_blob",
            pa.large_binary(),
            metadata={"lance-encoding:blob": "true"},
        )
    )

    for blob_col in ["blob", "more_blob"]:
        blobs = ds.take_blobs(blob_col, indices=range(100, 200))
        assert blobs == [None] * 100

        blobs = ds.to_table(columns=[blob_col])
        for blob in blobs.column(blob_col):
            py_blob = blob.as_py()
            # When we write blobs to a file we store the position as 1 and size as 0
            # to avoid needing a validity buffer.
            assert py_blob is None or py_blob == {
                "position": 1,
                "size": 0,
            }


def test_blob_file_read_middle(tmp_path, dataset_with_blobs):
    # This regresses an issue where we were not setting the cursor
    # correctly after a call to `read` when the blob was not the
    # first thing in the file.
    row_ids = (
        dataset_with_blobs.to_table(columns=[], with_row_id=True)
        .column("_rowid")
        .to_pylist()
    )
    blobs = dataset_with_blobs.take_blobs("blobs", ids=row_ids)
    with blobs[1] as f:
        assert f.read(1) == b"b"
        assert f.read(1) == b"a"
        assert f.read(1) == b"r"


@pytest.mark.parametrize("method", ["read", "read1"])
def test_blob_file_sized_read_allocates_for_returned_bytes(tmp_path, method):
    payload = b"0123456789"
    ds = lance.write_dataset(
        _complete_blob_table([0], [payload]),
        tmp_path / "short_read",
        data_storage_version="2.2",
    )
    with ds.take_blobs("blob", indices=[0])[0] as blob:
        blob.seek(2)
        read = getattr(blob, method)
        tracemalloc.start()
        try:
            data = read(8 * 1024 * 1024)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert data == payload[2:]
        assert blob.tell() == len(payload)
        assert peak < 1024 * 1024


def test_blob_file_sized_read_retries_short_reads(monkeypatch):
    inner = _CountingBlobInner(b"abcdefg")
    read_up_to = inner._read_up_to
    monkeypatch.setattr(inner, "_read_up_to", lambda size: read_up_to(min(size, 2)))
    with BlobFile(inner, buffer_size=0) as blob:
        assert blob.read1(4) == b"ab"
        assert blob.tell() == 2
        assert blob.read(4) == b"cdef"
        assert blob.tell() == 6
        assert blob.read(4) == b"g"
        assert blob.tell() == 7


def test_blob_file_buffer_size_configures_inner():
    inner = _CountingBlobInner(b"x")
    blob = BlobFile(inner, buffer_size=64 * 1024)

    assert isinstance(blob, io.BufferedIOBase)
    assert inner.buffer_size == 64 * 1024


def test_blob_file_buffer_size_zero_configures_inner():
    inner = _CountingBlobInner(b"x")
    BlobFile(inner, buffer_size=0)
    assert inner.buffer_size == 0


def test_blob_file_read_range_does_not_issue_sequential_read():
    payload = bytes(range(256))
    inner = _CountingBlobInner(payload)
    blob = BlobFile(inner, buffer_size=64)

    assert blob.read_range(1, 3) == payload[1:4]
    assert blob.tell() == 0
    assert inner.read_sizes == []
    assert blob.read(2) == payload[:2]


def test_blob_file_read_range_does_not_move_cursor():
    payload = bytes(range(256)) * 4
    inner = _CountingBlobInner(payload)
    blob = BlobFile(inner, buffer_size=64)

    assert blob.read(8) == payload[:8]
    assert blob.tell() == 8
    assert blob.read_range(20, 5) == payload[20:25]
    assert blob.tell() == 8
    assert blob.read(4) == payload[8:12]


@pytest.mark.parametrize("payload", [b"", b"abcdefgh\nlast", b"no newline"])
def test_blob_file_readline_matches_bytesio(tmp_path, payload):
    ds = lance.write_dataset(
        _complete_blob_table([0], [payload]),
        tmp_path / "line_semantics",
        data_storage_version="2.2",
    )
    blob = ds.take_blobs("blob", indices=[0], buffer_size=8)[0]
    expected = io.BytesIO(payload)
    for size in (0, 1, 7, None, -2, -1):
        assert blob.readline(size) == expected.readline(size)
        assert blob.tell() == expected.tell()
    blob.seek(0)
    expected.seek(0)
    assert blob.readline() == expected.readline()
    assert blob.tell() == expected.tell()
    assert blob.read_range(0, min(3, len(payload))) == payload[:3]
    assert blob.tell() == expected.tell()
    assert blob.read(2) == expected.read(2)
    assert blob.tell() == expected.tell()
    blob.seek(0)
    expected.seek(0)
    assert list(blob) == list(expected)


@pytest.mark.parametrize("buffer_size", [32, 0])
def test_blob_file_text_wrapper_readline(buffer_size):
    payload = b"hello\nworld\n"
    blob = BlobFile(_CountingBlobInner(payload), buffer_size=buffer_size)
    wrapper = io.TextIOWrapper(blob, encoding="utf-8")

    assert wrapper.readline() == "hello\n"
    assert wrapper.readline() == "world\n"


def test_take_blobs_sequential_small_reads_reuse_prefetch(tmp_path):
    payload = bytes(range(256)) * 160
    ds = lance.write_dataset(
        _complete_blob_table([0], [payload]),
        tmp_path / "seq_prefetch",
        data_storage_version="2.2",
    )
    blob = ds.take_blobs("blob", indices=[0], buffer_size=32 * 1024)[0]

    assert _read_in_8k_chunks(blob) == payload
    assert blob.inner._range_submission_count() == 2


def test_take_blobs_readline_across_chunk_reuses_prefetch(tmp_path):
    payload = b"x" * 8192 + b"\nsecond\nlast"
    ds = lance.write_dataset(
        _complete_blob_table([0], [payload]),
        tmp_path / "line_prefetch",
        data_storage_version="2.2",
    )
    blob = ds.take_blobs("blob", indices=[0], buffer_size=8192)[0]
    expected = io.BytesIO(payload)
    before = blob.inner._range_submission_count()
    for size in (0, 1):
        assert blob.readline(size) == expected.readline(size)
        assert blob.tell() == expected.tell()
    assert blob.read_range(10, 3) == payload[10:13]
    assert blob.tell() == expected.tell()
    blob.seek(0)
    expected.seek(0)
    for _ in range(4):
        assert blob.readline() == expected.readline()
        assert blob.tell() == expected.tell()
    assert blob.inner._range_submission_count() - before == 3
    blob.seek(len(payload) + 5)
    expected.seek(len(payload) + 5)
    assert blob.readline() == expected.readline()
    assert blob.tell() == expected.tell()
    with pytest.raises(OverflowError):
        blob.readline(10**100)


@pytest.mark.parametrize("line_length", [4096, 32 * 1024 + 1])
def test_take_blobs_readline_native_calls(tmp_path, line_length):
    payload = b"v" * (line_length - 1) + b"\nnext"
    ds = lance.write_dataset(
        _complete_blob_table([0], [payload]),
        tmp_path / "native_line",
        data_storage_version="2.2",
    )
    original = ds.take_blobs("blob", indices=[0])[0]

    class CountNativeCalls:
        def __init__(self, inner):
            self.inner = inner
            self.calls = 0

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def _read_line(self, size):
            self.calls += 1
            return self.inner._read_line(size)

    inner = CountNativeCalls(original.inner)
    blob = BlobFile(inner, buffer_size=8192)
    before = inner._range_submission_count()
    assert blob.readline() == payload[:line_length]
    assert inner.calls == 1
    assert inner._range_submission_count() - before == (line_length + 8191) // 8192
    assert blob.tell() == line_length


def test_take_blobs_buffer_size_zero_fetches_each_sequential_read(tmp_path):
    payload = b"x" * (24 * 1024)
    ds = lance.write_dataset(
        _complete_blob_table([0], [payload]),
        tmp_path / "seq_unbuffered",
        data_storage_version="2.2",
    )
    blob = ds.take_blobs("blob", indices=[0], buffer_size=0)[0]

    assert _read_in_8k_chunks(blob) == payload
    assert blob.inner._range_submission_count() == 3


def test_take_blobs_seek_inside_prefetch_does_not_refetch(tmp_path):
    payload = bytes((i * 31) % 256 for i in range(40 * 1024))
    ds = lance.write_dataset(
        _complete_blob_table([0], [payload]),
        tmp_path / "seek_inside",
        data_storage_version="2.2",
    )
    blob = ds.take_blobs("blob", indices=[0], buffer_size=32 * 1024)[0]

    assert blob.read(100) == payload[:100]
    after_fill = blob.inner._range_submission_count()
    blob.seek(1000)
    assert blob.read(100) == payload[1000:1100]
    assert blob.inner._range_submission_count() == after_fill


def test_take_blobs_seek_outside_prefetch_issues_new_range_submission(tmp_path):
    payload = random.Random(0).randbytes(40 * 1024)
    ds = lance.write_dataset(
        _complete_blob_table([0], [payload]),
        tmp_path / "seek_outside",
        data_storage_version="2.2",
    )
    blob = ds.take_blobs("blob", indices=[0], buffer_size=32 * 1024)[0]

    assert blob.read(100) == payload[:100]
    after_fill = blob.inner._range_submission_count()
    blob.seek(33 * 1024)
    assert blob.read(100) == payload[33 * 1024 : 33 * 1024 + 100]
    assert blob.inner._range_submission_count() == after_fill + 1


def test_take_blobs_read_fills_across_buffer_boundary(tmp_path):
    payload = bytes(range(40))
    ds = lance.write_dataset(
        _complete_blob_table([0], [payload]),
        tmp_path / "read_boundary",
        data_storage_version="2.2",
    )
    blob = ds.take_blobs("blob", indices=[0], buffer_size=16)[0]
    assert blob.read(4) == payload[:4]
    assert blob.read(20) == payload[4:24]
    assert blob.tell() == 24

    blob = ds.take_blobs("blob", indices=[0], buffer_size=16)[0]
    assert blob.read(4) == payload[:4]
    buf = bytearray(20)
    assert blob.readinto(buf) == 20
    assert bytes(buf) == payload[4:24]

    blob = ds.take_blobs("blob", indices=[0], buffer_size=16)[0]
    assert blob.read(4) == payload[:4]
    assert blob.read1(20) == payload[4:24]
    assert blob.tell() == 24


def test_take_blobs_text_wrapper_readline(tmp_path):
    payload = b"hello\nworld\n"
    ds = lance.write_dataset(
        _complete_blob_table([0], [payload]),
        tmp_path / "text_wrapper",
        data_storage_version="2.2",
    )
    blob = ds.take_blobs("blob", indices=[0])[0]
    wrapper = io.TextIOWrapper(blob, encoding="utf-8")

    assert wrapper.readline() == "hello\n"
    assert wrapper.readline() == "world\n"


def test_blob_file_readinto_readonly_does_not_advance_cursor():
    inner = _CountingBlobInner(b"abcdef")
    blob = BlobFile(inner, buffer_size=0)

    with pytest.raises(TypeError, match="read-write"):
        blob.readinto(b"xx")
    assert blob.tell() == 0
    assert inner.read_sizes == []


def test_blob_file_read_after_close_raises(dataset_with_blobs):
    blob = dataset_with_blobs.take_blobs("blobs", indices=[1])[0]
    blob.close()

    for read in (blob.read, blob.read1):
        for size in (0, 1):
            with pytest.raises(ValueError, match="read of closed file"):
                read(size)
    with pytest.raises(ValueError, match="readinto of closed file"):
        blob.readinto(bytearray())


@pytest.mark.parametrize(
    ("buffer_size", "match"),
    [
        pytest.param(-1, "non-negative", id="negative"),
        pytest.param(True, "must be an int", id="bool"),
        pytest.param(1.5, "must be an int", id="float"),
    ],
)
def test_blob_file_rejects_invalid_buffer_size(buffer_size, match):
    with pytest.raises((TypeError, ValueError), match=match):
        BlobFile(_CountingBlobInner(b"x"), buffer_size=buffer_size)


def test_take_blobs_buffer_size_zero_reads_payload(dataset_with_blobs):
    blob = dataset_with_blobs.take_blobs("blobs", indices=[1], buffer_size=0)[0]
    assert isinstance(blob, BlobFile)
    assert blob.read() == b"bar"


def test_take_blobs_rejects_invalid_buffer_size_for_empty_selection(dataset_with_blobs):
    with pytest.raises(ValueError, match="non-negative"):
        dataset_with_blobs.take_blobs("blobs", indices=[], buffer_size=-1)


def test_blob_file_zipfile_reads_payload(tmp_path):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("hello.txt", "hello blob")
    payload = archive.getvalue()

    table = pa.table(
        {"blob": lance.blob_array([payload])},
        schema=pa.schema([lance.blob_field("blob")]),
    )
    ds = lance.write_dataset(
        table,
        tmp_path / "zip_blob",
        data_storage_version="2.2",
    )
    blob = ds.take_blobs("blob", indices=[0])[0]
    with zipfile.ZipFile(blob) as zf:
        assert zf.read("hello.txt") == b"hello blob"


def test_take_deleted_blob(tmp_path, dataset_with_blobs):
    row_ids = (
        dataset_with_blobs.to_table(columns=[], with_row_id=True)
        .column("_rowid")
        .to_pylist()
    )
    dataset_with_blobs.delete("idx = 1")

    with pytest.raises(
        NotImplementedError,
        match="A take operation that includes row addresses must not target deleted",
    ):
        dataset_with_blobs.take_blobs("blobs", ids=row_ids)


def test_scan_blob(tmp_path, dataset_with_blobs):
    ds = dataset_with_blobs.scanner(filter="idx = 2").to_table()
    assert ds.num_rows == 1


def test_blob_extension_write_inline(tmp_path):
    batch = pa.record_batch([pa.array([1, 2])], names=["feature"])
    table = pa.table({"blob": lance.blob_array([b"foo", batch.serialize()])})
    ds = lance.write_dataset(
        table,
        tmp_path / "test_ds_v2",
        data_storage_version="2.2",
        max_rows_per_file=1,
    )

    desc = ds.to_table(columns=["blob"]).column("blob").chunk(0)
    assert pa.types.is_struct(desc.type)

    blobs = ds.take_blobs("blob", indices=[0, 1])
    with blobs[0] as f:
        assert f.read() == b"foo"
    with blobs[1] as f:
        assert pa.ipc.read_record_batch(f, batch.schema) == batch


def test_complete_blob_schema_survives_create(tmp_path):
    dataset_path = tmp_path / "complete_blob_create"
    ds = lance.write_dataset(
        _complete_blob_table([0], [b"created"]),
        dataset_path,
        data_storage_version="2.2",
    )
    _assert_complete_blob_schema(ds)
    assert ds.to_table(blob_handling="all_binary")["blob"].to_pylist() == [b"created"]


def test_complete_blob_schema_survives_append(tmp_path):
    dataset_path = tmp_path / "complete_blob_append"
    lance.write_dataset(
        _complete_blob_table([0], [b"initial"]),
        dataset_path,
        data_storage_version="2.2",
    )

    lance.write_dataset(
        _complete_blob_table([1], [b"appended"]), dataset_path, mode="append"
    )
    ds = lance.dataset(dataset_path)
    _assert_complete_blob_schema(ds)
    result = ds.to_table(blob_handling="all_binary").sort_by("id")
    assert result["id"].to_pylist() == [0, 1]
    assert result["blob"].to_pylist() == [b"initial", b"appended"]


def test_complete_blob_schema_survives_merge_insert(tmp_path):
    dataset_path = tmp_path / "complete_blob_merge_insert"
    ds = lance.write_dataset(
        _complete_blob_table([0, 1], [b"zero", b"initial"]),
        dataset_path,
        data_storage_version="2.2",
    )

    (
        ds.merge_insert("id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute(_complete_blob_table([1, 2], [b"updated", b"inserted"]))
    )
    ds = lance.dataset(dataset_path)
    _assert_complete_blob_schema(ds)

    result = ds.to_table(blob_handling="all_binary").sort_by("id")
    assert result["id"].to_pylist() == [0, 1, 2]
    assert result["blob"].to_pylist() == [b"zero", b"updated", b"inserted"]


@pytest.mark.parametrize(
    ("use_uri", "position", "size"),
    [
        pytest.param(True, 3, None, id="missing-size"),
        pytest.param(False, 3, 2, id="range-without-uri"),
    ],
)
def test_complete_blob_rows_reject_invalid_ranges(tmp_path, use_uri, position, size):
    source = tmp_path / "source.bin"
    source.write_bytes(b"0123456789")
    storage = pa.StructArray.from_arrays(
        [
            pa.array([None], type=pa.large_binary()),
            pa.array([source.as_uri() if use_uri else None], type=pa.utf8()),
            pa.array([position], type=pa.uint64()),
            pa.array([size], type=pa.uint64()),
        ],
        names=["data", "uri", "position", "size"],
    )
    blobs = pa.ExtensionArray.from_storage(BlobType(), storage)
    table = pa.Table.from_arrays([blobs], schema=pa.schema([lance.blob_field("blob")]))

    with pytest.raises(OSError, match="position|size|uri"):
        lance.write_dataset(
            table,
            tmp_path / "dataset",
            data_storage_version="2.2",
            allow_external_blob_outside_bases=True,
        )


def test_mem_wal_rejects_overflowing_blob_range_before_freeze(tmp_path):
    ds = lance.write_dataset(
        _complete_blob_table([0], [b"base"]),
        tmp_path / "ds",
        data_storage_version="2.2",
    )
    ds.initialize_mem_wal()
    uri = (tmp_path / "source.bin").as_uri()
    invalid = Blob.from_uri(uri, position=2**64 - 1, size=1)
    with ds.mem_wal_writer(str(uuid.uuid4()), max_memtable_rows=2) as writer:
        writer.put(_complete_blob_table([1], [b"pending"]))
        generation = writer.memtable_stats()["generation"]
        with pytest.raises(OSError, match="range overflows u64"):
            writer.put(_complete_blob_table([2, 3], [b"data", invalid]))
        assert writer.memtable_stats()["generation"] == generation
        valid = Blob.from_uri(uri, position=2**64 - 2, size=1)
        writer.put(_complete_blob_table([2], [valid]))


@pytest.mark.parametrize("mode", ["reference", "ingest"])
def test_complete_blob_rows_reject_zero_size_range(tmp_path, mode):
    source = tmp_path / "source.bin"
    source.write_bytes(b"0123456789")
    table = _complete_blob_storage_table(None, source.as_uri(), 3, 0)

    with pytest.raises(OSError, match="greater than zero"):
        lance.write_dataset(
            table,
            tmp_path / "dataset",
            data_storage_version="2.2",
            external_blob_mode=mode,
            allow_external_blob_outside_bases=mode == "reference",
        )


@pytest.mark.parametrize(
    ("data", "use_uri"),
    [
        pytest.param(b"small", True, id="both-small"),
        pytest.param(b"x" * 70_000, True, id="both-packed"),
        pytest.param(None, False, id="neither"),
    ],
)
def test_complete_blob_rows_reject_invalid_representation(tmp_path, data, use_uri):
    source = tmp_path / "source.bin"
    source.write_bytes(b"external")
    table = _complete_blob_storage_table(
        data, source.as_uri() if use_uri else None, None, None
    )

    with pytest.raises(OSError, match="data|uri"):
        lance.write_dataset(
            table,
            tmp_path / "dataset",
            data_storage_version="2.2",
            allow_external_blob_outside_bases=True,
        )


@pytest.mark.parametrize("mode", ["reference", "ingest"])
def test_empty_external_object_without_range(tmp_path, mode):
    source = tmp_path / "empty.bin"
    source.write_bytes(b"")

    dataset = lance.write_dataset(
        pa.table({"blob": lance.blob_array([source.as_uri()])}),
        tmp_path / "dataset",
        data_storage_version="2.2",
        external_blob_mode=mode,
        allow_external_blob_outside_bases=mode == "reference",
    )

    if mode == "reference":
        dataset = lance.dataset(
            dataset.uri, read_params={"allow_external_blob_outside_bases": True}
        )
    with dataset.take_blobs("blob", indices=[0])[0] as blob:
        assert blob.read() == b""


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        pytest.param({}, "must set `data` or `uri`", id="neither"),
        pytest.param(
            {"data": b"data", "uri": "file:///source.bin"},
            "both data and uri",
            id="both",
        ),
        pytest.param(
            {"uri": "file:///source.bin", "position": 3, "size": 0},
            "greater than zero",
            id="zero-size",
        ),
    ],
)
def test_blob_rejects_invalid_logical_value(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Blob(**kwargs)


@pytest.mark.parametrize(
    "storage_type",
    [
        pytest.param(
            pa.struct(
                [
                    pa.field("data", pa.large_binary()),
                    pa.field("uri", pa.utf8()),
                ]
            ),
            id="minimal",
        ),
        pytest.param(BlobType().storage_type, id="complete-nullable-range"),
        pytest.param(
            pa.struct(
                [
                    pa.field(
                        "data",
                        pa.large_binary(),
                        metadata={b"source": b"preserved"},
                    ),
                    pa.field("uri", pa.utf8()),
                    pa.field("position", pa.uint64(), nullable=False),
                    pa.field("size", pa.uint64(), nullable=False),
                ]
            ),
            id="complete-required-range-with-metadata",
        ),
    ],
)
def test_blob_type_preserves_storage_type_through_arrow_ipc(storage_type):
    blob_type = BlobType.__arrow_ext_deserialize__(storage_type, b"")
    schema = pa.schema([pa.field("blob", blob_type)])
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, schema):
        pass

    restored_type = pa.ipc.open_stream(sink.getvalue()).schema.field("blob").type

    assert isinstance(restored_type, BlobType)
    _assert_blob_storage_type_equal(restored_type.storage_type, storage_type)


@pytest.mark.parametrize(
    "storage_type",
    [
        pytest.param(pa.int32(), id="not-struct"),
        pytest.param(
            pa.struct(
                [
                    pa.field("data", pa.large_binary()),
                    pa.field("uri", pa.utf8()),
                    pa.field("position", pa.uint64()),
                ]
            ),
            id="incomplete-range-shape",
        ),
        pytest.param(
            pa.struct(
                [
                    pa.field("data", pa.large_binary(), nullable=False),
                    pa.field("uri", pa.utf8()),
                ]
            ),
            id="required-data",
        ),
        pytest.param(
            pa.struct(
                [
                    pa.field("data", pa.large_binary()),
                    pa.field("uri", pa.utf8()),
                    pa.field("position", pa.uint64()),
                    pa.field("size", pa.int64()),
                ]
            ),
            id="wrong-range-type",
        ),
    ],
)
def test_blob_type_rejects_invalid_storage_type(storage_type):
    with pytest.raises(TypeError, match="BlobType storage"):
        BlobType.__arrow_ext_deserialize__(storage_type, b"")


@pytest.mark.parametrize(
    ("initial_storage_type", "append_storage_type"),
    [
        pytest.param(
            pa.struct(
                [
                    pa.field("data", pa.large_binary()),
                    pa.field("uri", pa.utf8()),
                ]
            ),
            BlobType().storage_type,
            id="complete-to-minimal",
        ),
        pytest.param(
            BlobType().storage_type,
            pa.struct(
                [
                    pa.field("data", pa.large_binary()),
                    pa.field("uri", pa.utf8()),
                ]
            ),
            id="minimal-to-complete",
        ),
    ],
)
def test_blob_v2_append_accepts_mixed_logical_shapes(
    tmp_path, initial_storage_type, append_storage_type
):
    dataset_path = tmp_path / "mixed_blob_shapes"
    initial = pa.Table.from_arrays(
        [_inline_blob_array(initial_storage_type, b"initial")], names=["blob"]
    )
    append = pa.Table.from_arrays(
        [_inline_blob_array(append_storage_type, b"appended")], names=["blob"]
    )

    lance.write_dataset(initial, dataset_path, data_storage_version="2.2")
    lance.write_dataset(append, dataset_path, mode="append")
    dataset = lance.dataset(dataset_path)

    _assert_blob_storage_type_equal(
        dataset.schema.field("blob").type.storage_type,
        initial_storage_type,
    )
    blobs = dataset.take_blobs("blob", indices=[0, 1])
    assert [blob.readall() for blob in blobs] == [b"initial", b"appended"]


def test_blob_field_threshold_metadata():
    field = lance.blob_field(
        "blob",
        inline_size_threshold=16 * 1024,
        dedicated_size_threshold=2 * 1024 * 1024,
        pack_file_size_threshold=512 * 1024 * 1024,
    )

    assert field.metadata[b"lance-encoding:blob-inline-size-threshold"] == b"16384"
    assert field.metadata[b"lance-encoding:blob-dedicated-size-threshold"] == b"2097152"
    assert (
        field.metadata[b"lance-encoding:blob-pack-file-size-threshold"] == b"536870912"
    )


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        pytest.param(
            {"inline_size_threshold": -1},
            ValueError,
            "inline_size_threshold must be non-negative",
            id="negative_inline",
        ),
        pytest.param(
            {"dedicated_size_threshold": 0},
            ValueError,
            "dedicated_size_threshold must be positive",
            id="zero_dedicated",
        ),
        pytest.param(
            {"dedicated_size_threshold": -1},
            ValueError,
            "dedicated_size_threshold must be positive",
            id="negative_dedicated",
        ),
        pytest.param(
            {"inline_size_threshold": True},
            TypeError,
            "inline_size_threshold must be an int",
            id="bool_inline",
        ),
        pytest.param(
            {"dedicated_size_threshold": True},
            TypeError,
            "dedicated_size_threshold must be an int",
            id="bool_dedicated",
        ),
        pytest.param(
            {"inline_size_threshold": 1.5},
            TypeError,
            "inline_size_threshold must be an int",
            id="float_inline",
        ),
        pytest.param(
            {"inline_size_threshold": 2**100},
            OverflowError,
            "inline_size_threshold must fit in a Rust usize",
            id="overflow_inline",
        ),
        pytest.param(
            {"dedicated_size_threshold": 2**100},
            OverflowError,
            "dedicated_size_threshold must fit in a Rust usize",
            id="overflow_dedicated",
        ),
        pytest.param(
            {"pack_file_size_threshold": 0},
            ValueError,
            "pack_file_size_threshold must be positive",
            id="zero_pack_file",
        ),
        pytest.param(
            {"pack_file_size_threshold": -1},
            ValueError,
            "pack_file_size_threshold must be positive",
            id="negative_pack_file",
        ),
        pytest.param(
            {"pack_file_size_threshold": True},
            TypeError,
            "pack_file_size_threshold must be an int",
            id="bool_pack_file",
        ),
        pytest.param(
            {"pack_file_size_threshold": 2**100},
            OverflowError,
            "pack_file_size_threshold must fit in a Rust usize",
            id="overflow_pack_file",
        ),
    ],
)
def test_blob_field_rejects_invalid_thresholds(kwargs, error, message):
    with pytest.raises(error, match=message):
        lance.blob_field("blob", **kwargs)


def test_blob_extension_inline_threshold_per_column(tmp_path):
    payload = b"x" * 2048
    schema = pa.schema(
        [
            lance.blob_field("inline_blob", inline_size_threshold=4096),
            lance.blob_field("packed_blob", inline_size_threshold=1024),
        ]
    )
    table = pa.table(
        {
            "inline_blob": lance.blob_array([payload]),
            "packed_blob": lance.blob_array([payload]),
        },
        schema=schema,
    )
    ds = lance.write_dataset(
        table,
        tmp_path / "test_ds_v2_inline_threshold_per_column",
        data_storage_version="2.2",
    )

    desc = ds.to_table(columns=["inline_blob", "packed_blob"])
    assert desc.column("inline_blob").chunk(0).field("kind").to_pylist() == [0]
    assert desc.column("packed_blob").chunk(0).field("kind").to_pylist() == [4]


def test_blob_extension_threshold_metadata_persists_after_reopen(tmp_path):
    dataset_path = tmp_path / "test_ds_v2_threshold_metadata_persists"
    schema = pa.schema([lance.blob_field("blob", inline_size_threshold=1024)])
    table = pa.table({"blob": lance.blob_array([b"x"])}, schema=schema)

    lance.write_dataset(table, dataset_path, data_storage_version="2.2")
    reopened = lance.dataset(dataset_path)

    assert (
        reopened.schema.field("blob").metadata[
            b"lance-encoding:blob-inline-size-threshold"
        ]
        == b"1024"
    )


def test_blob_extension_append_rejects_explicit_threshold_mismatch(tmp_path):
    dataset_path = tmp_path / "test_ds_v2_append_threshold_mismatch"
    initial_schema = pa.schema([lance.blob_field("blob", inline_size_threshold=4096)])
    initial = pa.table(
        {"blob": lance.blob_array([b"x" * 2048])},
        schema=initial_schema,
    )
    lance.write_dataset(initial, dataset_path, data_storage_version="2.2")

    append_schema = pa.schema([lance.blob_field("blob", inline_size_threshold=1024)])
    append = pa.table(
        {"blob": lance.blob_array([b"x" * 2048])},
        schema=append_schema,
    )

    with pytest.raises(
        OSError, match="Cannot append data with blob threshold metadata"
    ):
        lance.write_dataset(append, dataset_path, mode="append")


def test_blob_extension_pack_file_threshold_metadata_persists_after_reopen(
    tmp_path: Path,
):
    dataset_path = tmp_path / "test_ds_v2_pack_file_threshold_persists"
    threshold = 512 * 1024 * 1024
    schema = pa.schema([lance.blob_field("blob", pack_file_size_threshold=threshold)])
    table = pa.table({"blob": lance.blob_array([b"x"])}, schema=schema)

    lance.write_dataset(table, dataset_path, data_storage_version="2.2")
    reopened = lance.dataset(dataset_path)

    assert (
        reopened.schema.field("blob").metadata[
            b"lance-encoding:blob-pack-file-size-threshold"
        ]
        == str(threshold).encode()
    )


def test_blob_extension_append_rejects_pack_file_threshold_mismatch(tmp_path: Path):
    dataset_path = tmp_path / "test_ds_v2_append_pack_file_mismatch"
    initial_schema = pa.schema(
        [lance.blob_field("blob", pack_file_size_threshold=512 * 1024 * 1024)]
    )
    initial = pa.table(
        {"blob": lance.blob_array([b"x" * 2048])},
        schema=initial_schema,
    )
    lance.write_dataset(initial, dataset_path, data_storage_version="2.2")

    append_schema = pa.schema(
        [lance.blob_field("blob", pack_file_size_threshold=256 * 1024 * 1024)]
    )
    append = pa.table(
        {"blob": lance.blob_array([b"x" * 2048])},
        schema=append_schema,
    )

    with pytest.raises(
        OSError, match="Cannot append data with blob threshold metadata"
    ):
        lance.write_dataset(append, dataset_path, mode="append")


def test_blob_extension_dedicated_threshold_precedes_inline_threshold(tmp_path):
    payload = b"x" * 2048
    schema = pa.schema(
        [
            lance.blob_field(
                "blob",
                inline_size_threshold=4096,
                dedicated_size_threshold=1024,
            )
        ],
        metadata={"lance.blob.managed": "false"},
    )
    table = pa.table({"blob": lance.blob_array([payload])}, schema=schema)
    ds = lance.write_dataset(
        table,
        tmp_path / "test_ds_v2_dedicated_precedes_inline",
        data_storage_version="2.2",
    )

    desc = ds.to_table(columns=["blob"]).column("blob").chunk(0)
    assert desc.field("kind").to_pylist() == [2]


def test_blob_extension_write_external(tmp_path):
    blob_path = tmp_path / "external_blob.bin"
    blob_path.write_bytes(b"hello")
    uri = blob_path.as_uri()

    table = pa.table({"blob": lance.blob_array([uri])})
    ds = lance.write_dataset(
        table,
        tmp_path / "test_ds_v2_external",
        data_storage_version="2.2",
        allow_external_blob_outside_bases=True,
    )
    ds = lance.dataset(ds.uri, read_params={"allow_external_blob_outside_bases": True})

    blob = ds.take_blobs("blob", indices=[0])[0]
    assert blob.size() == 5
    with blob as f:
        assert f.read() == b"hello"
    blob_path.unlink()
    assert (
        ds.stats.data_stats(include_blob_objects=True).referenced_blob_object_bytes == 0
    )


@pytest.mark.parametrize(
    ("position", "size"),
    [
        pytest.param(None, None, id="explicit_none"),
        pytest.param(1, 3, id="slice"),
    ],
)
def test_blob_from_uri_accepts_optional_slice_metadata(position, size):
    blob = Blob.from_uri("file:///tmp/blob.bin", position=position, size=size)

    assert blob.uri == "file:///tmp/blob.bin"
    assert blob.position == position
    assert blob.size == size


@pytest.mark.parametrize("size", [0, 2])
def test_stats_managed_object_length_errors(tmp_path, size):
    dataset_uri = tmp_path / "objects"
    key = "_blobs/empty-or-missing.blob"
    builder = lance.BlobDescriptorArrayBuilder("blob")
    builder.append_managed(key, 0, size)
    schema = pa.schema([builder.field], metadata={"lance.blob.managed": "true"})
    ds = lance.write_dataset(
        pa.Table.from_arrays([builder.finish()], schema=schema),
        dataset_uri,
        data_storage_version="2.2",
    )
    assert ds.stats.data_stats().referenced_blob_object_bytes is None
    if size:
        with pytest.raises((OSError, ValueError), match="empty-or-missing"):
            ds.stats.data_stats(include_blob_objects=True)
    else:
        assert (
            ds.stats.data_stats(include_blob_objects=True).referenced_blob_object_bytes
            == 0
        )
    backing = dataset_uri / key
    backing.parent.mkdir(exist_ok=True)
    backing.write_bytes(b"x")
    if size:
        with pytest.raises(RuntimeError, match="range ends at 2"):
            ds.stats.data_stats(include_blob_objects=True)
    else:
        assert (
            ds.stats.data_stats(include_blob_objects=True).referenced_blob_object_bytes
            == 1
        )


@pytest.mark.parametrize("wide_offsets", [False, True], ids=["list", "large_list"])
def test_stats_blob_objects_under_nullable_containers(tmp_path, wide_offsets):
    dataset_uri = tmp_path / "nested"
    key = "_blobs/visible.blob"
    backing = dataset_uri / key
    backing.parent.mkdir(parents=True)
    backing.write_bytes(b"visible")
    builder = lance.BlobDescriptorArrayBuilder("blob")
    for uri in ["_blobs/null-list.blob", "_blobs/null-struct.blob", key]:
        builder.append_managed(uri, 0, 1)
    items = pa.StructArray.from_arrays(
        [builder.finish(), pa.array([b"x" * 1024] * 3)],
        fields=[builder.field, pa.field("sibling", pa.binary())],
        mask=pa.array([False, True, False]),
    )
    list_array = pa.LargeListArray if wide_offsets else pa.ListArray
    values = list_array.from_arrays([0, 1, 3], items, mask=pa.array([True, False]))
    table = pa.table({"items": values}).replace_schema_metadata(
        {"lance.blob.managed": "true"}
    )
    ds = lance.write_dataset(table, dataset_uri, data_storage_version="2.2")
    stats = ds.stats.data_stats(include_blob_objects=True)
    assert stats.referenced_blob_object_bytes == len(b"visible")


def test_stats_blob_objects_across_fields_and_bases(tmp_path):
    dataset_uri = tmp_path / "dataset"
    other_base = tmp_path / "registered"
    key = "_blobs/common.blob"
    for root, payload in [(dataset_uri, b"primary"), (other_base, b"other")]:
        path = root / key
        path.parent.mkdir(parents=True)
        path.write_bytes(payload)

    fields, arrays = [], []
    for name in ["left", "right"]:
        builder = lance.BlobDescriptorArrayBuilder(name)
        for base in [None, 7, 9]:
            builder.append_managed(key, 0, 1, base_id=base)
        fields.append(builder.field)
        arrays.append(builder.finish())
    ds = lance.write_dataset(
        pa.Table.from_arrays(
            arrays, schema=pa.schema(fields, metadata={"lance.blob.managed": "true"})
        ),
        dataset_uri.as_uri(),
        data_storage_version="2.2",
        enable_stable_row_ids=True,
        max_rows_per_file=1,
        initial_bases=[
            DatasetBasePath(dataset_uri.as_uri(), id=7),
            DatasetBasePath(other_base.as_uri(), id=9),
        ],
    )
    stats = ds.stats.data_stats(include_blob_objects=True)
    assert stats.referenced_blob_object_bytes == len(b"primaryother")
    clone = ds.shallow_clone(tmp_path / "clone", ds.version)
    assert clone.stats.data_stats(
        include_blob_objects=True
    ).referenced_blob_object_bytes == len(b"primaryother")


def test_blob_extension_write_external_ingest(tmp_path):
    blob_path = tmp_path / "external_blob.bin"
    blob_path.write_bytes(b"hello")
    uri = blob_path.as_uri()

    table = pa.table({"blob": lance.blob_array([uri])})
    ds = lance.write_dataset(
        table,
        tmp_path / "test_ds_v2_external_ingest",
        data_storage_version="2.2",
        external_blob_mode="ingest",
    )

    blob_path.unlink()

    blob = ds.take_blobs("blob", indices=[0])[0]
    assert blob.size() == 5
    with blob as f:
        assert f.read() == b"hello"


def test_blob_extension_write_external_ingest_rejects_reference_only_options(tmp_path):
    blob_path = tmp_path / "external_blob.bin"
    blob_path.write_bytes(b"hello")
    uri = blob_path.as_uri()
    message = (
        "allow_external_blob_outside_bases only applies when "
        'external_blob_mode="reference"'
    )

    table = pa.table({"blob": lance.blob_array([uri])})
    with pytest.raises(OSError, match=message):
        lance.write_dataset(
            table,
            tmp_path / "test_ds_v2_external_ingest_invalid",
            data_storage_version="2.2",
            external_blob_mode="ingest",
            allow_external_blob_outside_bases=True,
        )


@pytest.fixture
def add_columns_blob_dataset(tmp_path):
    values, payloads, initial_bases = _add_columns_blob_v2_values(tmp_path)
    # Exercise packed and dedicated descriptors instead of managed sidecars.
    table = pa.table(
        {"id": range(6), "blob": lance.blob_array([*values, None, b""])},
        metadata={"lance.blob.managed": "false"},
    )
    ds = lance.write_dataset(
        table,
        tmp_path / "dataset",
        data_storage_version="2.2",
        initial_bases=initial_bases,
        max_rows_per_file=2,
        max_rows_per_group=2,
    )
    assert len(ds.get_fragments()) == 3
    return ds, payloads


@pytest.mark.parametrize("read_columns", [["blob"], None], ids=["selected", "all"])
def test_add_columns_reads_blob_v2_descriptors(add_columns_blob_dataset, read_columns):
    ds, payloads = add_columns_blob_dataset
    descriptor = ds.to_table(columns=["blob"]).schema.field("blob")

    @lance.batch_udf()
    def blob_kind(batch):
        assert batch.schema.names == (read_columns or ["id", "blob"])
        assert batch["blob"].type == descriptor.type
        return pa.record_batch([pc.struct_field(batch["blob"], "kind")], ["blob_kind"])

    ds.add_columns(blob_kind, read_columns=read_columns)
    assert ds.to_table()["blob_kind"].to_pylist() == [0, 1, 2, 3, None, 0]
    blobs = ds.take_blobs("blob", indices=range(6))
    assert [b.readall() if b is not None else None for b in blobs] == [
        *payloads,
        None,
        b"",
    ]


def test_add_columns_sql_reads_blob_v2_descriptors(add_columns_blob_dataset):
    ds, _ = add_columns_blob_dataset
    before = ds.to_table()["blob"]
    ds.add_columns({"blob_kind": "blob.kind", "blob_size": "blob.size"})
    ds.add_columns({"descriptor": "blob"})
    ds.add_columns({"id2": "id + 1"})
    ds = lance.dataset(ds.uri)
    table = ds.to_table()
    assert table["blob_kind"].to_pylist() == [0, 1, 2, 3, None, 0]
    assert table["blob_size"].to_pylist() == [
        row["size"] if row is not None else None for row in before.to_pylist()
    ]
    assert table["id2"].to_pylist() == list(range(1, 7))
    assert table["blob"] == table["descriptor"] == before
    field = ds.schema.field("descriptor")
    assert field.type == before.type
    assert b"ARROW:extension:name" not in (field.metadata or {})
    assert b"lance-encoding:blob" not in (field.metadata or {})


def test_add_columns_blob_v2_checkpoint_resume(tmp_path, add_columns_blob_dataset):
    ds, _ = add_columns_blob_dataset
    checkpoint = tmp_path / "checkpoint.sqlite"
    output = pa.schema([("blob_kind", pa.uint8())])
    calls = []

    @lance.batch_udf(output_schema=output, checkpoint_file=checkpoint)
    def blob_kind(batch):
        row = batch["id"][0].as_py()
        calls.append(row)
        if calls == [0, 1, 2, 3]:
            # One completed fragment and one cached batch in the next fragment.
            raise RuntimeError("interrupted blob UDF")
        return pa.record_batch([pc.struct_field(batch["blob"], "kind")], schema=output)

    with pytest.raises(RuntimeError, match="interrupted blob UDF"):
        ds.add_columns(blob_kind, batch_size=1)
    ds.add_columns(blob_kind, batch_size=1)
    assert calls == [0, 1, 2, 3, 3, 4, 5]
    assert ds.to_table()["blob_kind"].to_pylist() == [0, 1, 2, 3, None, 0]


@pytest.mark.parametrize("version", ["2.0", "2.1"])
def test_add_columns_legacy_blob_stays_binary(tmp_path, version):
    ds = lance.write_dataset(
        pa.table({"id": [0, 1]}), tmp_path / "dataset", data_storage_version=version
    )
    field = pa.field(
        "blob", pa.large_binary(), metadata={"lance-encoding:blob": "true"}
    )
    payloads = [b"one", b"two"]
    ds.add_columns(
        pa.table([pa.array(payloads, pa.large_binary())], schema=pa.schema([field]))
    )

    @lance.batch_udf(output_schema=pa.schema([("copy", pa.large_binary())]))
    def copy_blob(batch):
        assert batch["blob"].type == pa.large_binary()
        return pa.record_batch([batch["blob"]], ["copy"])

    ds.add_columns(copy_blob, read_columns=["blob"])
    assert ds.to_table()["copy"].to_pylist() == payloads


def test_blob_extension_add_columns_record_batch_reader_all_kinds(tmp_path):
    values, payloads, initial_bases = _add_columns_blob_v2_values(tmp_path)
    ds = lance.write_dataset(
        pa.table({"id": range(4)}),
        tmp_path / "test_add_columns_reader_blob_v2",
        data_storage_version="2.2",
        initial_bases=initial_bases,
    )

    ds.add_columns(pa.table({"blob": lance.blob_array(values)}).to_reader())

    _assert_blob_v2_add_columns_result(ds, "blob", payloads)


@pytest.mark.parametrize(
    "failure_mode",
    [
        pytest.param("raises_after_first_fragment", id="reader_raises_mid_stream"),
        pytest.param("wrong_schema", id="reader_yields_wrong_schema"),
        pytest.param("too_many_rows", id="reader_produces_too_many_rows"),
    ],
)
def test_blob_extension_add_columns_record_batch_reader_failure_cleans_files(
    tmp_path,
    failure_mode,
):
    ds, dataset_path, values, payloads = _write_two_fragment_blob_v2_seed_dataset(
        tmp_path,
        f"test_add_columns_reader_blob_v2_fail_cleanup_{failure_mode}",
    )
    external_blob_path = tmp_path / "external_base" / "external_blob.bin"
    files_before = _dataset_file_set(dataset_path)

    schema = pa.schema([lance.blob_field("blob")])
    first_fragment_batch = pa.record_batch([lance.blob_array(values)], schema=schema)
    second_fragment_batch = pa.record_batch([lance.blob_array(values)], schema=schema)

    if failure_mode == "raises_after_first_fragment":
        match = "reader failed after first fragment"

        def failing_reader():
            yield first_fragment_batch
            raise RuntimeError("reader failed after first fragment")

    elif failure_mode == "wrong_schema":
        match = "field names"

        def failing_reader():
            yield first_fragment_batch
            yield pa.record_batch([pa.array(range(4))], ["not_blob"])

    else:
        match = "Stream produced more values than expected for dataset"

        def failing_reader():
            yield first_fragment_batch
            yield second_fragment_batch
            yield pa.record_batch([lance.blob_array([payloads[0]])], schema=schema)

    with pytest.raises(OSError, match=match):
        ds.add_columns(failing_reader(), reader_schema=schema)

    assert ds.version == 1
    files_after = _dataset_file_set(dataset_path)
    assert files_before <= files_after
    assert files_after == files_before
    ds.cleanup_old_versions(delete_unverified=True)
    assert _dataset_file_set(dataset_path) == files_before
    assert external_blob_path.exists()


def test_blob_extension_add_columns_batch_udf_failure_cleans_files(tmp_path):
    ds, dataset_path, values, _ = _write_two_fragment_blob_v2_seed_dataset(
        tmp_path,
        "test_add_columns_udf_blob_v2_fail_cleanup",
    )
    external_blob_path = tmp_path / "external_base" / "external_blob.bin"
    files_before = _dataset_file_set(dataset_path)
    call_count = 0

    @lance.batch_udf(output_schema=pa.schema([lance.blob_field("blob")]))
    def fail_on_second_fragment(batch):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise RuntimeError("udf failed after first fragment")
        blob_values = [values[row.as_py() % len(values)] for row in batch["id"]]
        return pa.record_batch(
            [lance.blob_array(blob_values)],
            ["blob"],
        )

    with pytest.raises(RuntimeError, match="udf failed after first fragment"):
        ds.add_columns(fail_on_second_fragment, read_columns=["id"], batch_size=4)

    assert call_count == 2
    assert ds.version == 1
    files_after = _dataset_file_set(dataset_path)
    assert files_before <= files_after
    assert files_after == files_before
    ds.cleanup_old_versions(delete_unverified=True)
    assert _dataset_file_set(dataset_path) == files_before
    assert external_blob_path.exists()


def test_blob_extension_add_columns_batch_udf_all_kinds(tmp_path):
    values, payloads, initial_bases = _add_columns_blob_v2_values(tmp_path)
    ds = lance.write_dataset(
        pa.table({"id": range(4)}),
        tmp_path / "test_add_columns_udf_blob_v2",
        data_storage_version="2.2",
        initial_bases=initial_bases,
    )

    @lance.batch_udf(output_schema=pa.schema([lance.blob_field("blob")]))
    def make_blob_column(batch):
        return pa.record_batch(
            [lance.blob_array([values[row.as_py()] for row in batch["id"]])],
            ["blob"],
        )

    ds.add_columns(make_blob_column, read_columns=["id"])

    _assert_blob_v2_add_columns_result(ds, "blob", payloads)


def test_blob_extension_add_columns_all_nulls_blob_v2(tmp_path):
    ds = lance.write_dataset(
        pa.table({"id": range(4)}),
        tmp_path / "test_add_columns_all_nulls_blob_v2",
        data_storage_version="2.2",
    )

    ds.add_columns(lance.blob_field("blob"))

    assert ds.to_table(columns=["blob"]).column("blob").to_pylist() == [None] * 4
    assert ds.take_blobs("blob", indices=range(4)) == [None] * 4
    assert [data for _, data in ds.read_blobs("blob", indices=range(4))] == [None] * 4
    ranges = ds.read_blob_ranges(
        "blob",
        [(index, 0, 1) for index in range(4)],
        selector="indices",
    )
    assert [data for _, _, data in ranges] == [None] * 4


@pytest.mark.parametrize("version", ["2.2", "2.3"])
@pytest.mark.parametrize("nested", [False, True], ids=["top_level", "struct"])
@pytest.mark.parametrize(
    "prepared", [False, True], ids=["logical_upload", "prepared_upload"]
)
def test_prepared_managed_blob_sharing_lifecycle(tmp_path, version, nested, prepared):
    dataset_uri = tmp_path / "shared.lance"

    def table(ids, field, values):
        if nested:
            values = pa.StructArray.from_arrays([values], fields=[field])
            field = pa.field(
                "value", values.type, metadata={b"example:type": b"opaque"}
            )
        return pa.Table.from_arrays(
            [pa.array(ids, type=pa.int64()), values],
            schema=pa.schema(
                [pa.field("id", pa.int64()), field],
                metadata={"lance.blob.managed": "true"},
            ),
        )

    if prepared:
        writer = LanceFileSession(dataset_uri).open_managed_blob_writer()
        assert isinstance(writer, lance.ManagedBlobWriter)
        writer.write_blobs(pa.array([b"shared", b"", None, b"unused"]))
        shared, empty, null, _unused = writer.finish()
        with pytest.raises(ValueError, match="ManagedBlobWriter is already finished"):
            writer.write_blob(b"late")
        builder = lance.BlobDescriptorArrayBuilder("blob")
        builder.append(shared)
        initial = table([0], builder.field, builder.finish())
    else:
        initial = table(
            [0],
            lance.blob_field("blob", inline_size_threshold=0),
            lance.blob_array([b"shared"]),
        )
    ds = lance.write_dataset(initial, dataset_uri, data_storage_version=version)
    blob_column = "value.blob" if nested else "blob"
    row = ds.to_table(blob_handling="all_descriptions").to_pylist()[0]
    descriptor = (row["value"] if nested else row)["blob"]
    assert descriptor["kind"] == 4
    payload_files = set(dataset_uri.glob("_blobs/*.blob"))
    assert len(payload_files) == 1
    payload_contents = b"sharedunused" if prepared else b"shared"
    assert next(iter(payload_files)).read_bytes() == payload_contents

    builder = lance.BlobDescriptorArrayBuilder("blob")
    if prepared:
        builder.extend([shared, shared])
    else:
        for _ in range(2):
            builder.append_managed(
                descriptor["blob_uri"], descriptor["position"], descriptor["size"]
            )
    builder.append_managed(descriptor["blob_uri"], descriptor["position"] + 1, 3)
    if prepared:
        builder.extend([null, empty])
    else:
        builder.append_null()
        builder.append_inline(b"")
    ds = lance.write_dataset(
        table([1, 2, 3, 4, 5], builder.field, builder.finish()),
        dataset_uri,
        mode="append",
        max_rows_per_file=1,
    )
    assert len(ds.get_fragments()) == 6
    assert ds.stats.data_stats(
        include_blob_objects=True
    ).referenced_blob_object_bytes == len(payload_contents)
    assert [data for _, data in ds.read_blobs(blob_column, indices=range(6))] == [
        b"shared",
        b"shared",
        b"shared",
        b"har",
        None,
        b"",
    ]
    assert set(dataset_uri.glob("_blobs/*.blob")) == payload_files

    ds.optimize.compact_files()
    assert ds.stats.data_stats().referenced_blob_object_bytes is None
    assert ds.stats.data_stats(
        include_blob_objects=True
    ).referenced_blob_object_bytes == len(payload_contents)
    assert len(ds.get_fragments()) == 1
    ds.delete("id = 0")
    ds.cleanup_old_versions(retain_versions=1, delete_unverified=True)
    assert [data for _, data in ds.read_blobs(blob_column, indices=range(5))] == [
        b"shared",
        b"shared",
        b"har",
        None,
        b"",
    ]
    assert set(dataset_uri.glob("_blobs/*.blob")) == payload_files
    if nested:
        assert ds.schema.field("value").metadata == {b"example:type": b"opaque"}
    assert next(iter(payload_files)).read_bytes() == payload_contents

    protected_version = ds.version
    ds.tags.create("shared", protected_version)
    ds.delete("id < 4 or id = 5")
    ds.cleanup_old_versions(
        retain_versions=1, delete_unverified=True, error_if_tagged_old_versions=False
    )
    protected = lance.dataset(dataset_uri, version=protected_version)
    assert (
        ds.stats.data_stats(include_blob_objects=True).referenced_blob_object_bytes == 0
    )
    assert protected.stats.data_stats(
        include_blob_objects=True
    ).referenced_blob_object_bytes == len(payload_contents)
    assert protected.take_blobs(blob_column, indices=[0])[0].readall() == b"shared"
    assert set(dataset_uri.glob("_blobs/*.blob")) == payload_files

    ds.tags.delete("shared")
    ds.cleanup_old_versions(retain_versions=1, delete_unverified=True)
    # Deleted rows still reference the payload until compaction rewrites the file.
    assert set(dataset_uri.glob("_blobs/*.blob")) == payload_files

    ds.optimize.compact_files()
    ds.cleanup_old_versions(retain_versions=1, delete_unverified=True)
    assert not list(dataset_uri.glob("_blobs/*.blob"))
    assert ds.take_blobs(blob_column, indices=[0]) == [None]


@pytest.mark.parametrize("base_id", [None, 7, 2**32 - 1])
def test_managed_blob_writer_finish_column_and_commit_validation(tmp_path, base_id):
    dataset_uri = tmp_path / "prepared.lance"
    payload_base = dataset_uri if base_id is None else tmp_path / "payloads"
    writer = LanceFileSession(payload_base).open_managed_blob_writer(base_id=base_id)
    writer.write_blobs(pa.array([b"abc", b"", None]))
    field, values = writer.finish_column("blob")
    assert field.name == "blob"
    assert field.metadata[b"ARROW:extension:name"] == b"lance.blob.v2"
    with pytest.raises(ValueError, match="ManagedBlobWriter is already finished"):
        writer.finish_column("blob")
    assert values.field("kind").to_pylist() == [4 if base_id is None else 5] * 2 + [
        None
    ]
    table = pa.Table.from_arrays(
        [values],
        schema=pa.schema([field], metadata={"lance.blob.managed": "false"}),
    )
    with pytest.raises(
        OSError, match="requires schema metadata lance.blob.managed=true"
    ):
        lance.write_dataset(table, dataset_uri, data_storage_version="2.2")
    table = pa.Table.from_arrays([values], schema=pa.schema([field]))
    if base_id is not None:
        with pytest.raises(OSError, match=f"unknown base_id {base_id}"):
            lance.write_dataset(table, dataset_uri, data_storage_version="2.2")
        nested_base = dataset_uri / "payloads"
        with pytest.raises(
            OSError, match=f"Managed blob base_id {base_id} .*nested inside table root"
        ):
            lance.write_dataset(
                table,
                dataset_uri,
                data_storage_version="2.2",
                initial_bases=[DatasetBasePath(nested_base.as_uri(), id=base_id)],
            )
    table = table.take(pa.array([0, 0, 0, 1, 2]))
    ds = lance.write_dataset(
        table,
        dataset_uri,
        data_storage_version="2.2",
        initial_bases=(
            [DatasetBasePath(payload_base.as_uri(), id=base_id)]
            if base_id is not None
            else None
        ),
        target_all_bases=True if base_id is not None else None,
        max_rows_per_file=1,
    )
    assert len(ds.get_fragments()) == 5
    assert (
        ds.stats.data_stats(include_blob_objects=True).referenced_blob_object_bytes == 3
    )
    if base_id is not None:
        assert list(dataset_uri.glob("data/*.lance"))
        assert list(payload_base.glob("*.lance"))
    assert [data for _, data in ds.read_blobs("blob", indices=range(5))] == [
        b"abc",
        b"abc",
        b"abc",
        b"",
        None,
    ]
    assert [path.read_bytes() for path in payload_base.glob("_blobs/*.blob")] == [
        b"abc"
    ]


@pytest.mark.parametrize("base_id", [None, 7])
def test_blob_descriptor_array_builder_managed(base_id):
    builder = lance.BlobDescriptorArrayBuilder("blob")
    builder.append_managed("_blobs/existing.blob", 10, 0, base_id=base_id)
    assert builder.finish().to_pylist() == [
        {
            "kind": 4 if base_id is None else 5,
            "data": None,
            "uri": "_blobs/existing.blob",
            "blob_id": base_id,
            "blob_size": 0,
            "position": 10,
        }
    ]
    with pytest.raises(ValueError, match="already finished"):
        builder.append_managed("_blobs/existing.blob", 0, 1)


def test_new_blob_v2_table_enables_managed_blobs_by_default(tmp_path):
    field = lance.blob_field("blob", inline_size_threshold=4)
    payload = b"0123456789"

    default_table = pa.table(
        {"blob": lance.blob_array([payload])}, schema=pa.schema([field])
    )
    default_ds = lance.write_dataset(
        default_table, tmp_path / "default.lance", data_storage_version="2.2"
    )
    assert default_ds.schema.metadata == {b"lance.blob.managed": b"true"}
    assert default_ds.to_table().column("blob").chunk(0).field("kind").to_pylist() == [
        4
    ]

    opt_out_schema = pa.schema([field], metadata={"lance.blob.managed": "false"})
    opt_out_table = pa.table(
        {"blob": lance.blob_array([payload])}, schema=opt_out_schema
    )
    opt_out_ds = lance.write_dataset(
        opt_out_table, tmp_path / "opt_out.lance", data_storage_version="2.2"
    )
    assert opt_out_ds.schema.metadata == {b"lance.blob.managed": b"false"}
    assert opt_out_ds.to_table().column("blob").chunk(0).field("kind").to_pylist() == [
        1
    ]


@pytest.mark.parametrize(
    "uri,offset,size,message",
    [
        ("../outside.blob", 0, 1, "canonical relative object path"),
        ("s3://bucket/object", 0, 1, "canonical relative object path"),
        ("_blobs/existing.blob", 2**64 - 1, 1, "overflows u64"),
    ],
)
def test_blob_descriptor_array_builder_rejects_invalid_managed(
    uri, offset, size, message
):
    builder = lance.BlobDescriptorArrayBuilder("blob")
    with pytest.raises(ValueError, match=message):
        builder.append_managed(uri, offset, size)
    assert len(builder.finish()) == 0


def test_blob_descriptor_array_builder_writes_prepared_packed_blob_for_data_replacement(
    tmp_path,
):
    dataset_uri = tmp_path / "test_blob_descriptor_array_builder_data_replacement"
    logical_schema = pa.schema(
        [
            pa.field("id", pa.uint32(), nullable=False),
            lance.blob_field("blob"),
        ]
    )
    initial = pa.table(
        [
            pa.array([0], type=pa.uint32()),
            lance.blob_array([b"initial"]),
        ],
        schema=logical_schema,
    )
    ds = lance.write_dataset(initial, dataset_uri, data_storage_version="2.2")

    file_id = str(uuid.uuid4())
    data_file_name = f"{file_id}.lance"
    blob_id = 1
    blob_path = _blob_sidecar_path(dataset_uri / "data", file_id, blob_id)

    files = LanceFileSession(dataset_uri / "data")
    blob_writer = lance.BlobDescriptorArrayBuilder("blob")
    packed = files.open_packed_blob_writer(data_file_name, blob_id)
    assert packed.path.endswith(blob_path.relative_to(dataset_uri).as_posix())
    packed.write_blob(b"replacement")
    blob_writer.extend(packed.finish())

    physical_schema = pa.schema(
        [
            pa.field("id", pa.uint32(), nullable=False),
            blob_writer.field,
        ]
    )
    replacement = pa.record_batch(
        [
            pa.array([1], type=pa.uint32()),
            blob_writer.finish(),
        ],
        schema=physical_schema,
    )

    with files.open_writer(
        data_file_name, schema=physical_schema, version="2.2"
    ) as file_writer:
        file_writer.write_batch(replacement)

    data_file = lance.fragment.DataFile.create(ds, data_file_name)
    operation = lance.LanceOperation.DataReplacement(
        [lance.LanceOperation.DataReplacementGroup(0, data_file)]
    )
    ds = lance.LanceDataset.commit(ds, operation, read_version=ds.version)

    assert ds.to_table(columns=["id"]).column("id").to_pylist() == [1]
    blobs = ds.take_blobs("blob", indices=[0])
    assert len(blobs) == 1
    assert blobs[0].readall() == b"replacement"


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(b"payload", id="bytes"),
        pytest.param(bytearray(b"payload"), id="bytearray"),
        pytest.param(memoryview(b"payload"), id="memoryview"),
        pytest.param(list(b"payload"), id="integer_sequence"),
    ],
)
def test_packed_blob_writer_scalar_buffer_inputs(tmp_path, payload):
    file_id = str(uuid.uuid4())
    blob_id = 7
    files = LanceFileSession(tmp_path)
    packed = files.open_packed_blob_writer(f"{file_id}.lance", blob_id)

    packed.write_blob(payload)
    descriptors = packed.finish()

    assert [repr(descriptor) for descriptor in descriptors] == [
        "Packed { blob_id: 7, offset: 0, size: 7 }"
    ]
    assert _blob_sidecar_path(tmp_path, file_id, blob_id).read_bytes() == b"payload"


@pytest.mark.parametrize(
    "array_type", [pa.binary(), pa.large_binary(), pa.binary_view()]
)
@pytest.mark.parametrize("as_chunked", [False, True], ids=["array", "chunked_array"])
@pytest.mark.parametrize(
    "values,slice_offset,slice_length,expected_values,expected_data",
    [
        pytest.param(
            [b"prefix", b"a", None, b"", b"bc", b"suffix"],
            1,
            4,
            [b"a", None, b"", b"bc"],
            b"abc",
            id="interleaved_null",
        ),
        pytest.param(
            [b"prefix", b"a", b"", b"bc", b"suffix"],
            1,
            3,
            [b"a", b"", b"bc"],
            b"abc",
            id="all_valid",
        ),
        pytest.param(
            [b"prefix", None, None, b"suffix"],
            1,
            2,
            [None, None],
            b"",
            id="all_null",
        ),
        pytest.param(
            [b"prefix", b"suffix"],
            1,
            0,
            [],
            b"",
            id="empty",
        ),
    ],
)
def test_packed_blob_writer_bulk_arrow_array(
    tmp_path,
    array_type,
    as_chunked,
    values,
    slice_offset,
    slice_length,
    expected_values,
    expected_data,
):
    file_id = str(uuid.uuid4())
    data_file_name = f"{file_id}.lance"
    blob_id = 7
    payloads = pa.array(values, type=array_type).slice(slice_offset, slice_length)
    if as_chunked:
        split_at = max(1, len(payloads) // 2)
        payloads = pa.chunked_array(
            [payloads.slice(0, split_at), payloads.slice(split_at)]
        )

    files = LanceFileSession(tmp_path)
    packed = files.open_packed_blob_writer(data_file_name, blob_id)
    with pytest.raises(ValueError, match="available after finish_array"):
        packed.field
    packed.write_blobs(payloads)
    descriptors = packed.finish_array("image_bytes")
    descriptor_field = packed.field

    expected_descriptors = []
    position = 0
    for value in expected_values:
        if value is None:
            expected_descriptors.append(None)
        else:
            expected_descriptors.append(
                {
                    "kind": 1,
                    "data": None,
                    "uri": None,
                    "blob_id": blob_id,
                    "blob_size": len(value),
                    "position": position,
                }
            )
            position += len(value)

    assert descriptors.to_pylist() == expected_descriptors
    assert descriptor_field == lance.BlobDescriptorArrayBuilder("image_bytes").field
    assert descriptor_field.metadata[b"ARROW:extension:name"] == b"lance.blob.v2"
    assert pa.record_batch(
        [descriptors], schema=pa.schema([descriptor_field])
    ).num_rows == len(expected_values)
    assert _blob_sidecar_path(tmp_path, file_id, blob_id).read_bytes() == expected_data


@pytest.mark.parametrize(
    "array_type,offset_type",
    [
        pytest.param(pa.binary(), pa.int32(), id="binary"),
        pytest.param(pa.large_binary(), pa.int64(), id="large_binary"),
    ],
)
def test_packed_blob_writer_bulk_excludes_physical_null_bytes(
    tmp_path, array_type, offset_type
):
    offsets = pa.array([0, 1, 5, 5, 7], type=offset_type).buffers()[1]
    payloads = pa.Array.from_buffers(
        array_type,
        4,
        [
            pa.py_buffer(bytes([0b00001101])),
            offsets,
            pa.py_buffer(b"aJUNKbc"),
        ],
    )
    file_id = str(uuid.uuid4())
    blob_id = 7
    files = LanceFileSession(tmp_path)
    packed = files.open_packed_blob_writer(f"{file_id}.lance", blob_id)

    packed.write_blobs(payloads)
    descriptors = packed.finish_array("image_bytes")

    assert descriptors.to_pylist() == [
        {
            "kind": 1,
            "data": None,
            "uri": None,
            "blob_id": blob_id,
            "blob_size": 1,
            "position": 0,
        },
        None,
        {
            "kind": 1,
            "data": None,
            "uri": None,
            "blob_id": blob_id,
            "blob_size": 0,
            "position": 1,
        },
        {
            "kind": 1,
            "data": None,
            "uri": None,
            "blob_id": blob_id,
            "blob_size": 2,
            "position": 1,
        },
    ]
    assert _blob_sidecar_path(tmp_path, file_id, blob_id).read_bytes() == b"abc"


@pytest.mark.parametrize(
    "array_type,offset_type",
    [
        pytest.param(pa.binary(), pa.int32(), id="binary"),
        pytest.param(pa.large_binary(), pa.int64(), id="large_binary"),
    ],
)
@pytest.mark.parametrize("as_chunked", [False, True], ids=["array", "chunked_array"])
def test_packed_blob_writer_bulk_rejects_non_monotonic_offsets(
    tmp_path, array_type, offset_type, as_chunked
):
    offsets = pa.array([0, 2, 1, 2], type=offset_type).buffers()[1]
    malformed = pa.Array.from_buffers(
        array_type,
        3,
        [None, offsets, pa.py_buffer(b"ab")],
    )
    payloads = malformed
    expected_context = "Packed blob payload array"
    if as_chunked:
        payloads = pa.chunked_array([pa.array([b"valid"], type=array_type), malformed])
        expected_context = "Packed blob payload chunk 1"

    file_id = str(uuid.uuid4())
    blob_id = 7
    files = LanceFileSession(tmp_path)
    packed = files.open_packed_blob_writer(f"{file_id}.lance", blob_id)

    with pytest.raises(ValueError, match="invalid Arrow data") as error:
        packed.write_blobs(payloads)
    assert expected_context in str(error.value)
    assert "non-monotonic offset" in str(error.value)

    packed.write_blob(b"still usable")
    descriptors = packed.finish_array("blob")
    assert len(descriptors) == 1
    assert (
        _blob_sidecar_path(tmp_path, file_id, blob_id).read_bytes() == b"still usable"
    )


def test_packed_blob_writer_mixed_calls_preserve_legacy_finish_alignment(tmp_path):
    file_id = str(uuid.uuid4())
    blob_id = 7
    files = LanceFileSession(tmp_path)
    packed = files.open_packed_blob_writer(f"{file_id}.lance", blob_id)

    packed.write_blob(b"s")
    packed.write_blobs(pa.array([b"a", None, b""], type=pa.binary()))
    packed.write_blobs(pa.array([None, b"bc"], type=pa.large_binary()))
    descriptors = packed.finish()

    assert [repr(descriptor) for descriptor in descriptors] == [
        "Packed { blob_id: 7, offset: 0, size: 1 }",
        "Packed { blob_id: 7, offset: 1, size: 1 }",
        "Null",
        "Packed { blob_id: 7, offset: 2, size: 0 }",
        "Null",
        "Packed { blob_id: 7, offset: 2, size: 2 }",
    ]
    assert _blob_sidecar_path(tmp_path, file_id, blob_id).read_bytes() == b"sabc"


@pytest.mark.parametrize(
    "payloads",
    [
        pytest.param(pa.array([1, 2], type=pa.int32()), id="array"),
        pytest.param(pa.chunked_array([[1], [2]], type=pa.int32()), id="chunked_array"),
        pytest.param([b"not an Arrow array"], id="python_list"),
    ],
)
def test_packed_blob_writer_bulk_rejects_non_binary_array(tmp_path, payloads):
    files = LanceFileSession(tmp_path)
    packed = files.open_packed_blob_writer("data-file.lance", 1)

    with pytest.raises(ValueError, match="Binary") as error:
        packed.write_blobs(payloads)
    if isinstance(payloads, pa.Array):
        assert "chunk" not in str(error.value)

    packed.write_blob(b"still usable")
    assert len(packed.finish_array("blob")) == 1


@pytest.mark.parametrize(
    "open_writer",
    [
        pytest.param("open_packed_blob_writer", id="packed"),
        pytest.param("open_dedicated_blob_writer", id="dedicated"),
    ],
)
def test_failed_blob_writer_traceback_can_be_released_on_another_thread(
    tmp_path, monkeypatch, open_writer
):
    failures = queue.Queue()

    def fail_with_live_writer():
        files = LanceFileSession(tmp_path)
        writer = getattr(files, open_writer)("data-file.lance", 1)
        assert writer.blob_id == 1
        try:
            raise OSError("simulated object-store write failure")
        except OSError as error:
            # The traceback retains this frame and its local writer, matching a
            # writer-thread failure handed to an owning thread for propagation.
            failures.put(error)

    writer_thread = threading.Thread(target=fail_with_live_writer)
    writer_thread.start()
    writer_thread.join(timeout=10)
    assert not writer_thread.is_alive()

    unraisable = []
    monkeypatch.setattr(sys, "unraisablehook", unraisable.append)
    error = failures.get_nowait()
    assert str(error) == "simulated object-store write failure"
    del error
    gc.collect()

    assert unraisable == []


def test_blob_extension_write_fragments_external_denied_by_default(tmp_path):
    blob_path = tmp_path / "external_blob.bin"

    table = _external_blob_table(blob_path)
    with pytest.raises(OSError, match="outside registered external bases"):
        write_fragments(
            table,
            tmp_path / "test_fragments_v2_external_denied",
            data_storage_version="2.2",
            external_blob_mode="reference",
        )


def test_blob_extension_write_fragments_external_outside_base_allowed(tmp_path):
    blob_path = tmp_path / "external_blob.bin"
    dataset_uri = tmp_path / "test_fragments_v2_external_allowed"

    table = _external_blob_table(blob_path)
    fragments = write_fragments(
        table,
        dataset_uri,
        data_storage_version="2.2",
        external_blob_mode="reference",
        allow_external_blob_outside_bases=True,
    )
    _commit_blob_fragments(dataset_uri, table.schema, fragments)
    ds = lance.dataset(
        dataset_uri, read_params={"allow_external_blob_outside_bases": True}
    )

    blob = ds.take_blobs("blob", indices=[0])[0]
    assert blob.size() == 5
    with blob as f:
        assert f.read() == b"hello"


def test_blob_extension_write_fragments_transaction_external_outside_base_allowed(
    tmp_path,
):
    blob_path = tmp_path / "external_blob.bin"
    dataset_uri = tmp_path / "test_fragments_transaction_v2_external_allowed"

    table = _external_blob_table(blob_path)
    transaction = write_fragments(
        table,
        dataset_uri,
        mode="create",
        return_transaction=True,
        data_storage_version="2.2",
        external_blob_mode="reference",
        allow_external_blob_outside_bases=True,
    )
    lance.LanceDataset.commit(dataset_uri, transaction)
    ds = lance.dataset(
        dataset_uri, read_params={"allow_external_blob_outside_bases": True}
    )

    blob = ds.take_blobs("blob", indices=[0])[0]
    assert blob.size() == 5
    with blob as f:
        assert f.read() == b"hello"


def test_blob_extension_write_fragments_external_registered_base(tmp_path):
    external_base = tmp_path / "external_base"
    blob_path = external_base / "external_blob.bin"
    dataset_uri = tmp_path / "test_fragments_v2_external_registered_base"

    table = _external_blob_table(blob_path)
    initial_bases = [DatasetBasePath(external_base.as_uri(), name="external", id=1)]
    fragments = write_fragments(
        table,
        dataset_uri,
        mode="create",
        data_storage_version="2.2",
        external_blob_mode="reference",
        initial_bases=initial_bases,
    )
    ds = _commit_blob_fragments(
        dataset_uri,
        table.schema,
        fragments,
        initial_bases=initial_bases,
    )

    blob = ds.take_blobs("blob", indices=[0])[0]
    assert blob.size() == 5
    with blob as f:
        assert f.read() == b"hello"


def test_blob_extension_write_fragments_external_ingest(tmp_path):
    blob_path = tmp_path / "external_blob.bin"
    dataset_uri = tmp_path / "test_fragments_v2_external_ingest"

    table = _external_blob_table(blob_path)
    fragments = write_fragments(
        table,
        dataset_uri,
        data_storage_version="2.2",
        external_blob_mode="ingest",
    )
    ds = _commit_blob_fragments(dataset_uri, table.schema, fragments)

    blob_path.unlink()

    blob = ds.take_blobs("blob", indices=[0])[0]
    assert blob.size() == 5
    with blob as f:
        assert f.read() == b"hello"


def test_blob_extension_write_fragments_transaction_external_ingest(tmp_path):
    blob_path = tmp_path / "external_blob.bin"
    dataset_uri = tmp_path / "test_fragments_transaction_v2_external_ingest"

    table = _external_blob_table(blob_path)
    transaction = write_fragments(
        table,
        dataset_uri,
        mode="create",
        return_transaction=True,
        data_storage_version="2.2",
        external_blob_mode="ingest",
    )
    ds = lance.LanceDataset.commit(dataset_uri, transaction)

    blob_path.unlink()

    blob = ds.take_blobs("blob", indices=[0])[0]
    assert blob.size() == 5
    with blob as f:
        assert f.read() == b"hello"


def test_blob_extension_write_fragments_external_ingest_rejects_reference_only_options(
    tmp_path,
):
    blob_path = tmp_path / "external_blob.bin"
    message = (
        "allow_external_blob_outside_bases only applies when "
        'external_blob_mode="reference"'
    )

    table = _external_blob_table(blob_path)
    with pytest.raises(OSError, match=message):
        write_fragments(
            table,
            tmp_path / "test_fragments_v2_external_ingest_invalid",
            data_storage_version="2.2",
            external_blob_mode="ingest",
            allow_external_blob_outside_bases=True,
        )


def test_blob_extension_write_external_slice(tmp_path):
    tar_path = tmp_path / "container.tar"
    names = ["a.bin", "b.bin", "c.bin"]
    payloads = [b"alpha", b"bravo", b"charlie"]

    # Build a tar container with three distinct binary entries.
    with tarfile.open(tar_path, "w") as tf:
        for name, data in zip(names, payloads):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))

    # Re-open the tar to obtain offsets and sizes for each member.
    positions: list[int] = []
    sizes: list[int] = []
    with tarfile.open(tar_path, "r") as tf:
        for name in names:
            member = tf.getmember(name)
            positions.append(member.offset_data)
            sizes.append(member.size)

    uri = tar_path.as_uri()

    blob_values = [
        Blob.from_uri(uri, position, size) for position, size in zip(positions, sizes)
    ]

    table = pa.table({"blob": lance.blob_array(blob_values)})

    ds = lance.write_dataset(
        table,
        tmp_path / "ds",
        data_storage_version="2.2",
        allow_external_blob_outside_bases=True,
    )
    ds = lance.dataset(ds.uri, read_params={"allow_external_blob_outside_bases": True})

    blobs = ds.take_blobs("blob", indices=[0, 1, 2])
    assert len(blobs) == len(payloads)

    for expected, blob_file in zip(payloads, blobs):
        assert blob_file.size() == len(expected)
        with blob_file as f:
            assert f.read() == expected

    assert ds.read_blobs("blob", indices=[0, 1, 2]) == [
        (0, b"alpha"),
        (1, b"bravo"),
        (2, b"charlie"),
    ]


def test_blob_extension_write_external_slice_ingest(tmp_path):
    tar_path = tmp_path / "container.tar"
    names = ["a.bin", "b.bin", "c.bin"]
    payloads = [b"alpha", b"bravo", b"charlie"]

    with tarfile.open(tar_path, "w") as tf:
        for name, data in zip(names, payloads):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))

    positions: list[int] = []
    sizes: list[int] = []
    with tarfile.open(tar_path, "r") as tf:
        for name in names:
            member = tf.getmember(name)
            positions.append(member.offset_data)
            sizes.append(member.size)

    uri = tar_path.as_uri()
    blob_values = [
        Blob.from_uri(uri, position, size) for position, size in zip(positions, sizes)
    ]
    table = pa.table({"blob": lance.blob_array(blob_values)})

    ds = lance.write_dataset(
        table,
        tmp_path / "ds_ingest",
        data_storage_version="2.2",
        external_blob_mode="ingest",
    )

    tar_path.unlink()

    blobs = ds.take_blobs("blob", indices=[0, 1, 2])
    assert len(blobs) == len(payloads)

    for expected, blob_file in zip(payloads, blobs):
        assert blob_file.size() == len(expected)
        with blob_file as f:
            assert f.read() == expected


@pytest.mark.parametrize(
    ("payload", "is_dataset_root"),
    [
        (b"inline", True),
        (b"p" * (64 * 1024 + 1024), True),
        (b"d" * (4 * 1024 * 1024 + 1024), True),
        (b"x" * (64 * 1024 + 1024), False),
    ],
    ids=["inline", "packed", "dedicated", "packed_data_only_base"],
)
def test_blob_extension_take_blobs_multi_base(payload, is_dataset_root, tmp_path):
    base_path = tmp_path / "blob_base"
    base_path.mkdir(parents=True, exist_ok=True)
    table = pa.table({"blob": lance.blob_array([payload])})

    ds = lance.write_dataset(
        table,
        tmp_path / "primary_ds",
        mode="create",
        data_storage_version="2.2",
        initial_bases=[
            DatasetBasePath(
                str(base_path), name="blob_base", is_dataset_root=is_dataset_root
            )
        ],
        target_bases=["blob_base"],
    )

    fragments = list(ds.get_fragments())
    assert len(fragments) == 1
    data_file = fragments[0].data_files()[0]
    assert data_file.base_id is not None

    blobs = ds.take_blobs("blob", indices=[0])
    assert len(blobs) == 1
    with blobs[0] as f:
        assert f.read() == payload

    assert ds.read_blobs("blob", indices=[0]) == [(0, payload)]


@pytest.fixture
def dataset_for_pandas_blob_tests(tmp_path):
    table = pa.table(
        {
            "id": pa.array([1, 2, 3], pa.int64()),
            "blob": pa.array([b"hello", None, b"world"], pa.large_binary()),
            "bin": pa.array([b"x", b"y", b"z"], pa.large_binary()),
        },
        schema=pa.schema(
            [
                pa.field("id", pa.int64()),
                pa.field(
                    "blob", pa.large_binary(), metadata={"lance-encoding:blob": "true"}
                ),
                pa.field("bin", pa.large_binary()),
            ]
        ),
    )
    return lance.write_dataset(
        table,
        tmp_path / "blob_pandas_ds",
        data_storage_version=LEGACY_BLOB_STORAGE_VERSION,
    )


@pytest.fixture
def dataset_for_pandas_no_blob_tests(tmp_path):
    table = pa.table(
        {
            "id": pa.array([1, 2, 3], pa.int64()),
            "name": pa.array(["one", "two", "three"], pa.string()),
            "bin": pa.array([b"x", b"y", b"z"], pa.large_binary()),
        }
    )
    return lance.write_dataset(
        table, tmp_path / "no_blob_pandas_ds", max_rows_per_file=2
    )


def _lazy_blob_values(dataset):
    values = dataset.scanner(columns=["blob"]).to_pandas(blob_mode="lazy")["blob"]
    return [None if value is None else value.readall() for value in values]


@pytest.mark.parametrize(
    "values, has_sidecar",
    [
        pytest.param([b"", b"payload", None], False, id="leading_empty"),
        pytest.param([b"", b"", b""], False, id="all_empty"),
        pytest.param([None, None, None], False, id="all_null"),
        pytest.param(
            [b"payload", b"", None, b"tail", b""],
            False,
            id="payload_empty_null",
        ),
        pytest.param(
            [b"", b"p" * (64 * 1024 + 1024), None, b""],
            True,
            id="sidecar_backed",
        ),
    ],
)
def test_blob_v2_lazy_preserves_empty_and_null(tmp_path, values, has_sidecar):
    dataset_path = tmp_path / "blob_v2_lazy_empty"
    schema = pa.schema([lance.blob_field("blob")])
    dataset = lance.write_dataset(
        pa.Table.from_arrays([lance.blob_array(values)], schema=schema),
        dataset_path,
        data_storage_version="2.2",
        max_rows_per_file=2,
    )

    descriptions = dataset.to_table(columns=["blob"]).column("blob").to_pylist()
    assert [description is None for description in descriptions] == [
        value is None for value in values
    ]
    if values[0] == b"":
        assert descriptions[0]["position"] == 0
        assert descriptions[0]["size"] == 0
    if has_sidecar:
        assert any(
            description is not None and description["kind"] == 4
            for description in descriptions
        )
        assert any(path.suffix == ".blob" for path in _dataset_file_set(dataset_path))

    assert _lazy_blob_values(dataset) == values


def test_blob_v1_lazy_preserves_empty_and_null_sentinels(tmp_path):
    values = [b"", None, b"payload"]
    schema = pa.schema(
        [
            pa.field(
                "blob",
                pa.large_binary(),
                metadata={"lance-encoding:blob": "true"},
            )
        ]
    )
    dataset = lance.write_dataset(
        pa.Table.from_arrays(
            [pa.array(values, type=pa.large_binary())],
            schema=schema,
        ),
        tmp_path / "blob_v1_lazy_empty",
        data_storage_version="2.0",
    )

    descriptions = dataset.to_table(columns=["blob"]).column("blob").to_pylist()
    assert descriptions[0] == {"position": 0, "size": 0}
    assert descriptions[1] == {"position": 1, "size": 0}
    assert _lazy_blob_values(dataset) == values


@pytest.mark.parametrize("source", ["dataset", "scanner", "fragment"])
def test_to_pandas_without_blobs_matches_arrow_with_kwargs(
    dataset_for_pandas_no_blob_tests,
    source,
):
    kwargs = {"types_mapper": pd.ArrowDtype}
    ds = dataset_for_pandas_no_blob_tests
    batch_size_bytes = 32

    if source == "dataset":
        actual = ds.to_pandas(batch_size_bytes=batch_size_bytes, **kwargs)
        expected = ds.to_table(batch_size_bytes=batch_size_bytes).to_pandas(**kwargs)
    elif source == "scanner":
        scanner = ds.scanner(
            columns=["id", "name"],
            filter="id >= 2",
            limit=2,
            offset=0,
            batch_size=1,
            batch_size_bytes=batch_size_bytes,
        )
        actual = scanner.to_pandas(**kwargs)
        expected = scanner.to_table().to_pandas(**kwargs)
    else:
        fragment = ds.get_fragments()[0]
        actual = fragment.to_pandas(
            columns=["id", "name"],
            filter="id >= 2",
            limit=2,
            offset=0,
            batch_size=1,
            batch_size_bytes=batch_size_bytes,
            **kwargs,
        )
        expected = fragment.to_table(
            columns=["id", "name"],
            filter="id >= 2",
            limit=2,
            offset=0,
            batch_size_bytes=batch_size_bytes,
        ).to_pandas(**kwargs)

    pd.testing.assert_frame_equal(actual, expected)
    assert actual.dtypes["id"] == pd.ArrowDtype(pa.int64())


@pytest.mark.parametrize("blob_mode", ["descriptions", "bytes", "lazy"])
def test_scanner_to_pandas_calls_original_stats_callback(tmp_path, blob_mode):
    ds = lance.write_dataset(
        _complete_blob_table([1, 2], [b"a", b"b"]),
        tmp_path / "blobs",
        data_storage_version="2.2",
        max_rows_per_file=1,
    )

    class ScanLog:
        def __init__(self):
            self.rows = []

        def record(self, stats):
            self.rows.append(stats.all_counts["rows_scanned"])

    log = ScanLog()
    frame = ds.scanner(scan_stats_callback=log.record).to_pandas(blob_mode=blob_mode)
    assert frame["id"].tolist() == [1, 2]
    assert log.rows == [2]


def test_dataset_to_pandas_blob_lazy(dataset_for_pandas_blob_tests):
    df = dataset_for_pandas_blob_tests.to_pandas()

    assert list(df.columns) == ["id", "blob", "bin"]
    assert isinstance(df.iloc[0]["blob"], BlobFile)
    assert df.iloc[1]["blob"] is None
    assert isinstance(df.iloc[2]["blob"], BlobFile)
    assert df["bin"].tolist() == [b"x", b"y", b"z"]
    assert [df.iloc[0]["blob"].readall(), df.iloc[2]["blob"].readall()] == [
        b"hello",
        b"world",
    ]


def test_dataset_to_pandas_blob_bytes(dataset_for_pandas_blob_tests):
    df = dataset_for_pandas_blob_tests.to_pandas(blob_mode="bytes")

    assert list(df.columns) == ["id", "blob", "bin"]
    assert df["blob"].tolist() == [b"hello", None, b"world"]
    assert df["bin"].tolist() == [b"x", b"y", b"z"]


def test_dataset_to_pandas_blob_descriptions(dataset_for_pandas_blob_tests):
    descriptions_df = dataset_for_pandas_blob_tests.to_pandas(blob_mode="descriptions")
    table_df = dataset_for_pandas_blob_tests.to_table().to_pandas()

    assert descriptions_df.equals(table_df)


def test_scanner_to_pandas_blob_alias(dataset_for_pandas_blob_tests):
    df = dataset_for_pandas_blob_tests.scanner(
        columns={"video": "blob", "id": "id"}
    ).to_pandas()

    assert list(df.columns) == ["video", "id"]
    assert isinstance(df.iloc[0]["video"], BlobFile)
    assert df.iloc[1]["video"] is None
    assert df.iloc[2]["video"].readall() == b"world"


@pytest.mark.parametrize("mutation", ["append", "delete"])
@pytest.mark.parametrize("scope", ["dataset", "fragments", "fragment", "fragment_id"])
def test_scanner_to_pandas_blob_pins_snapshot(tmp_path, mutation, scope):
    payloads = {i: f"payload-{i}".encode() for i in range(1, 9)}
    schema = pa.schema([pa.field("id", pa.int64()), lance.blob_field("blob")])

    def make_table(ids):
        return pa.Table.from_arrays(
            [pa.array(ids), lance.blob_array([payloads[i] for i in ids])],
            schema=schema,
        )

    ds = lance.write_dataset(
        make_table([1, 2, 3, 4, 5, 6]),
        tmp_path / "blob_pandas_snapshot",
        data_storage_version="2.2",
        max_rows_per_file=2,
    )
    fragments = ds.get_fragments()
    assert len(fragments) == 3

    scan_options = {
        "columns": {"id": "id", "video": "blob"},
        "with_row_address": scope != "dataset",
        "order_by": [ColumnOrdering("id")],
    }
    if scope == "fragment":
        scanner = fragments[1].scanner(**scan_options)
        expected_ids = [3, 4]
    elif scope == "fragment_id":
        scanner = LanceFragment(ds, fragments[1].fragment_id).scanner(**scan_options)
        expected_ids = [3, 4]
    elif scope == "fragments":
        scanner = ds.scanner(fragments=fragments[1:], **scan_options)
        expected_ids = [3, 4, 5, 6]
    else:
        scanner = ds.scanner(**scan_options)
        expected_ids = [1, 2, 3, 4, 5, 6]
    original = scanner.to_table()
    assert original["id"].to_pylist() == expected_ids

    if mutation == "append":
        ds.insert(make_table([7, 8]))
        updated_ids = [1, 2, 3, 4, 5, 6, 7, 8]
    else:
        ds.delete("id IN (3, 5)")
        updated_ids = [1, 2, 4, 6]

    assert scanner.projected_schema.equals(original.schema, check_metadata=True)
    pd.testing.assert_frame_equal(
        scanner.to_pandas(blob_mode="descriptions"), original.to_pandas()
    )
    expected = original.to_pandas()
    expected["video"] = [payloads[i] for i in expected_ids]
    pd.testing.assert_frame_equal(scanner.to_pandas(blob_mode="bytes"), expected)

    lazy = scanner.to_pandas(blob_mode="lazy")
    assert all(isinstance(blob, BlobFile) for blob in lazy["video"])
    lazy["video"] = [blob.readall() for blob in lazy["video"]]
    pd.testing.assert_frame_equal(lazy, expected)

    updated = ds.scanner(**scan_options).to_pandas(blob_mode="bytes")
    assert updated["id"].tolist() == updated_ids
    assert updated["video"].tolist() == [payloads[i] for i in updated_ids]


@pytest.mark.parametrize("lookup", ["get_fragment", "get_fragments"])
@pytest.mark.parametrize("blob_mode", ["bytes", "lazy"])
def test_fragment_lookup_pins_blob_snapshot(tmp_path, monkeypatch, lookup, blob_mode):
    ids = [1, 2, 3, 4]
    payloads = [b"original-1", b"original-2", b"original-3", b"original-4"]
    alternatives = [b"alternate-1", b"alternate-2", b"alternate-3", b"alternate-4"]
    table = pa.Table.from_arrays(
        [pa.array(ids), lance.blob_array(payloads), lance.blob_array(alternatives)],
        schema=pa.schema(
            [
                pa.field("id", pa.int64()),
                lance.blob_field("blob"),
                lance.blob_field("other_blob"),
            ]
        ),
    )
    ds = lance.write_dataset(
        table, tmp_path / "blob_lookup", data_storage_version="2.2", max_rows_per_file=2
    )
    updated = lance.dataset(ds.uri)
    updated.alter_columns({"path": "blob", "name": "original_blob"})
    updated.alter_columns({"path": "other_blob", "name": "blob"})

    wrapping = threading.Event()
    resume = threading.Event()
    original_init = LanceFragment.__init__

    def pause_wrapping(self, *args, **kwargs):
        wrapping.set()
        assert resume.wait(timeout=10), "fragment wrapping did not resume"
        original_init(self, *args, **kwargs)

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as pool:
        patch.setattr(LanceFragment, "__init__", pause_wrapping)
        if lookup == "get_fragment":
            pending = pool.submit(ds.get_fragment, 0)
        else:
            pending = pool.submit(ds.get_fragments)
        try:
            assert wrapping.wait(timeout=10), "fragment lookup did not reach wrapping"
            ds.checkout_latest()
            assert ds.version == updated.version
        finally:
            resume.set()
        result = pending.result(timeout=10)

    fragments = [result] if lookup == "get_fragment" else result
    assert all(fragment._ds is fragments[0]._ds for fragment in fragments)
    expected_ids = ids[:2] if lookup == "get_fragment" else ids
    actual = []
    for fragment in fragments:
        frame = fragment.to_pandas(columns=["id", "blob"], blob_mode=blob_mode)
        blobs = frame["blob"].tolist()
        if blob_mode == "lazy":
            blobs = [blob.readall() for blob in blobs]
        actual.extend(zip(frame["id"].tolist(), blobs))
    assert actual == [(i, payloads[i - 1]) for i in expected_ids]
    assert ds.to_pandas(columns=["blob"], blob_mode="bytes")["blob"].tolist() == (
        alternatives
    )


def test_scanner_to_pandas_blob_filter_limit_order(dataset_for_pandas_blob_tests):
    df = dataset_for_pandas_blob_tests.scanner(
        columns=["id", "blob"],
        filter="id > 1",
        limit=1,
        order_by=["id"],
    ).to_pandas(blob_mode="bytes")

    assert list(df.columns) == ["id", "blob"]
    assert df["id"].tolist() == [2]
    assert df["blob"].tolist() == [None]


@pytest.mark.parametrize("source", ["dataset", "scanner", "fragment"])
def test_to_pandas_blob_scan_parameters(dataset_for_pandas_blob_tests, source):
    ds = dataset_for_pandas_blob_tests
    scan_kwargs = {
        "columns": ["id", "blob"],
        "filter": "id > 1",
        "limit": 1,
        "offset": 1,
        "batch_size": 1,
    }

    if source == "dataset":
        df = ds.to_pandas(**scan_kwargs, blob_mode="bytes")
    elif source == "scanner":
        df = ds.scanner(**scan_kwargs).to_pandas(blob_mode="bytes")
    else:
        df = ds.get_fragments()[0].to_pandas(**scan_kwargs, blob_mode="bytes")

    assert list(df.columns) == ["id", "blob"]
    assert df["id"].tolist() == [3]
    assert df["blob"].tolist() == [b"world"]


def test_to_pandas_blob_only_fragment_slices(tmp_path):
    ds = lance.write_dataset(
        _complete_blob_table(range(4), [b"a", b"b", b"c", b"d"]),
        tmp_path,
        max_rows_per_file=2,
        data_storage_version="2.2",
    )
    split = ds.scanner().plan_splits(max_rows=2)[1]
    frame = ds.to_pandas(columns=["blob"], fragment_slices=split)
    assert [blob.readall() for blob in frame["blob"]] == [b"c", b"d"]

    ids = ds.to_table(columns=["id"], with_row_id=True)["_rowid"].to_pylist()
    masked = ds.to_pandas(
        columns=["blob"],
        fragment_slices=split,
        row_addr_allowlist=lance.serialize_row_addrs(ids[1:]),
        row_addr_blocklist=lance.serialize_row_addrs(ids[2:3]),
    )
    assert [blob.readall() for blob in masked["blob"]] == [b"d"]


def test_scanner_to_pandas_blob_empty_result(dataset_for_pandas_blob_tests):
    df = dataset_for_pandas_blob_tests.scanner(
        columns=["id", "blob"], filter="id > 10"
    ).to_pandas()

    assert list(df.columns) == ["id", "blob"]
    assert df.empty


@pytest.mark.parametrize(
    ("name", "limit", "ignore_metadata", "expected_index"),
    [
        ("doc", None, False, pd.RangeIndex(10, 14, 2, name="doc")),
        ("doc", 1, False, pd.RangeIndex(1)),
        ("doc", 0, False, pd.RangeIndex(0)),
        ("doc", None, True, pd.RangeIndex(2)),
        (("feed", "id"), None, False, pd.RangeIndex(2)),
    ],
)
def test_to_pandas_blob_only_range_index(
    tmp_path, name, limit, ignore_metadata, expected_index
):
    columns = pd.MultiIndex.from_tuples(
        [("meta", pd.Timestamp("2000-01-01", tz="UTC"))]
    )
    frame = pd.DataFrame(
        [[1], [2]], columns=columns, index=pd.RangeIndex(10, 14, 2, name=name)
    )
    table = pa.Table.from_pandas(frame).append_column(
        lance.blob_field("payload"), lance.blob_array([b"a", b"b"])
    )
    ds = lance.write_dataset(
        table, tmp_path, max_rows_per_file=1, data_storage_version="2.2"
    )
    scan = ds.scanner(columns=["payload"], limit=limit)
    actual = scan.to_pandas(blob_mode="lazy", ignore_metadata=ignore_metadata)
    pd.testing.assert_index_equal(actual.index, expected_index, exact=True)
    assert actual.columns.tolist() == ["payload"]
    assert [blob.readall() for blob in actual["payload"]] == [b"a", b"b"][:limit]


@pytest.mark.parametrize(
    "index",
    [
        pd.Index([71, 93], name="docid"),
        pd.MultiIndex.from_arrays([["a", "b"], [71, 93]], names=["group", "docid"]),
    ],
    ids=["index", "multi_index"],
)
@pytest.mark.parametrize("ignore_metadata", [False, True])
def test_to_pandas_lazy_blob_with_stored_index(tmp_path, index, ignore_metadata):
    frame = pd.DataFrame({"score": [11, 22]}, index=index)
    table = pa.Table.from_pandas(frame).append_column(
        lance.blob_field("attachment"), lance.blob_array([b"x", b"y"])
    )
    table = table.append_column("tail", pa.array(["a", "b"]))
    ds = lance.write_dataset(
        table, tmp_path, data_storage_version="2.2", max_rows_per_file=1
    )

    expected = ds.to_pandas(blob_mode="bytes", ignore_metadata=ignore_metadata)
    actual = ds.to_pandas(blob_mode="lazy", ignore_metadata=ignore_metadata)
    actual["attachment"] = [blob.readall() for blob in actual["attachment"]]
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize("blob_mode", ["descriptions", "bytes", "lazy"])
def test_fragment_to_pandas_preserves_scan_ordering(tmp_path, blob_mode):
    dataset = lance.write_dataset(
        _complete_blob_table([2, 1, 4, 3], [b"two", b"one", b"four", b"three"]),
        tmp_path,
        max_rows_per_file=2,
        data_storage_version="2.2",
    )
    fragment = dataset.get_fragments()[0]
    ordering = ColumnOrdering("id")
    scanner = fragment.scanner(order_by=[ordering], limit=1)

    ordering.ascending = False
    descending = fragment.scanner(order_by=[ordering], limit=1)
    assert descending.to_table()["id"].to_pylist() == [2]
    assert scanner.to_table()["id"].to_pylist() == [1]
    assert scanner.to_pandas(blob_mode=blob_mode)["id"].tolist() == [1]


def test_fragment_to_pandas_blob(dataset_for_pandas_blob_tests):
    fragment = dataset_for_pandas_blob_tests.get_fragments()[0]
    df = fragment.to_pandas(columns=["id", "blob"], batch_size=1, blob_mode="bytes")

    assert list(df.columns) == ["id", "blob"]
    assert df["blob"].tolist() == [b"hello", None, b"world"]


def test_dataset_to_pandas_invalid_blob_mode(dataset_for_pandas_blob_tests):
    with pytest.raises(ValueError, match="blob_mode must be one of"):
        dataset_for_pandas_blob_tests.to_pandas(blob_mode="inline")


@pytest.fixture
def dataset_with_nested_blobs(tmp_path):
    blob_field = pa.field(
        "blob", pa.large_binary(), metadata={"lance-encoding:blob": "true"}
    )
    info_type = pa.struct([pa.field("name", pa.string()), blob_field])
    info_array = pa.array(
        [
            {"name": "a", "blob": b"foo"},
            {"name": "b", "blob": None},
            {"name": "c", "blob": b"baz"},
        ],
        type=info_type,
    )
    table = pa.table(
        [pa.array([1, 2, 3], pa.int64()), info_array],
        schema=pa.schema([pa.field("id", pa.int64()), pa.field("info", info_type)]),
    )
    return lance.write_dataset(
        table,
        tmp_path / "nested_blob_ds",
        data_storage_version=LEGACY_BLOB_STORAGE_VERSION,
    )


def test_to_pandas_returns_blob_file_handles_for_nested_fields(
    dataset_with_nested_blobs,
):
    df = dataset_with_nested_blobs.to_pandas()
    row0, row1, row2 = df["info"].tolist()

    assert row0["blob"].readall() == b"foo"
    assert row1["blob"] is None
    assert row2["blob"].readall() == b"baz"


def test_to_pandas_reads_nested_blob_bytes_directly(dataset_with_nested_blobs):
    rows = dataset_with_nested_blobs.to_pandas(blob_mode="bytes")["info"].tolist()

    assert [r["blob"] for r in rows] == [b"foo", None, b"baz"]


def test_to_pandas_returns_descriptors_for_nested_fields(dataset_with_nested_blobs):
    descriptions_df = dataset_with_nested_blobs.to_pandas(blob_mode="descriptions")
    table_df = dataset_with_nested_blobs.to_table().to_pandas()

    assert descriptions_df.equals(table_df)


def test_take_blobs_resolves_nested_field_path(dataset_with_nested_blobs):
    blobs = dataset_with_nested_blobs.take_blobs("info.blob", indices=[0, 2])

    with blobs[0] as f:
        assert f.read() == b"foo"
    with blobs[1] as f:
        assert f.read() == b"baz"


def test_read_blobs_resolves_nested_field_path(dataset_with_nested_blobs):
    results = dataset_with_nested_blobs.read_blobs("info.blob", indices=[0, 2])

    assert [data for _, data in results] == [b"foo", b"baz"]


def test_write_nested_blob_v2_and_take_by_field_path(tmp_path):
    packed = b"x" * (70 * 1024)
    blob_field = lance.blob_field("blob")
    info_fields = [pa.field("name", pa.string()), blob_field]
    info_type = pa.struct(info_fields)
    info_array = pa.StructArray.from_arrays(
        [pa.array(["a", "b", "c"]), lance.blob_array([b"foo", packed, None])],
        fields=info_fields,
    )
    table = pa.table(
        [info_array],
        schema=pa.schema([pa.field("info", info_type)]),
    )

    dataset = lance.write_dataset(
        table,
        tmp_path / "nested_blob_v2",
        data_storage_version="2.2",
    )

    desc = dataset.to_table(columns=["info.blob"]).column("info.blob").chunk(0)
    assert desc.field("kind").to_pylist()[:2] == [0, 4]

    blobs = dataset.take_blobs("info.blob", indices=[0, 1])
    with blobs[0] as f:
        assert f.read() == b"foo"
    with blobs[1] as f:
        assert f.read() == packed

    assert dataset.take_blobs("info.blob", indices=[2]) == [None]


def test_write_list_struct_nested_blob_v2(tmp_path):
    payload_fields = [
        lance.blob_field("blob"),
        pa.field("format", pa.string()),
    ]
    payload_values = pa.StructArray.from_arrays(
        [
            lance.blob_array([b"first", b"second", None]),
            pa.array(["bin", "bin", "bin"]),
        ],
        fields=payload_fields,
    )
    media_fields = [
        pa.field("type", pa.string()),
        pa.field("payload", payload_values.type),
    ]
    media_values = pa.StructArray.from_arrays(
        [pa.array(["image", "image", "image"]), payload_values],
        fields=media_fields,
    )
    media = pa.ListArray.from_arrays(pa.array([0, 2, 3]), media_values)
    table = pa.table({"media": media})

    dataset = lance.write_dataset(
        table,
        tmp_path / "list_struct_nested_blob_v2",
        data_storage_version="2.2",
    )

    media = (
        dataset.scanner(columns=["media"], blob_handling="all_binary")
        .to_table()
        .column("media")
        .combine_chunks()
    )
    blobs = media.values.field("payload").field("blob")
    assert blobs.to_pylist() == [b"first", b"second", None]


def test_to_pandas_returns_blob_files_for_projected_nested_fields(
    dataset_with_nested_blobs,
):
    images = (
        dataset_with_nested_blobs.scanner(columns=["info.blob"])
        .to_pandas()["info.blob"]
        .tolist()
    )

    assert images[0].readall() == b"foo"
    assert images[1] is None
    assert images[2].readall() == b"baz"


@pytest.mark.parametrize("via", ["dataset", "fragment"])
def test_to_pandas_returns_blob_files_for_projected_nested_blob_v2(tmp_path, via):
    info_fields = [pa.field("name", pa.string()), lance.blob_field("blob")]
    info = pa.StructArray.from_arrays(
        [pa.array(["a", "b", "c"]), lance.blob_array([b"foo", None, b""])],
        fields=info_fields,
    )
    ds = lance.write_dataset(
        pa.table({"info": info}),
        tmp_path / "nested_blob_v2",
        data_storage_version="2.2",
    )
    source = ds if via == "dataset" else ds.get_fragments()[0]

    expected = source.to_pandas(columns=["info.blob"], blob_mode="bytes")
    assert expected["info.blob"].tolist() == [b"foo", None, b""]

    images = source.to_pandas(columns=["info.blob"])["info.blob"].tolist()
    assert [None if f is None else f.readall() for f in images] == [b"foo", None, b""]


def test_to_pandas_reads_bytes_for_projected_nested_fields(dataset_with_nested_blobs):
    df = dataset_with_nested_blobs.scanner(columns=["info.blob"]).to_pandas(
        blob_mode="bytes"
    )

    assert df["info.blob"].tolist() == [b"foo", None, b"baz"]


def test_to_pandas_returns_blob_files_when_nested_field_is_aliased(
    dataset_with_nested_blobs,
):
    images = (
        dataset_with_nested_blobs.scanner(columns={"my_img": "info.blob"})
        .to_pandas()["my_img"]
        .tolist()
    )

    assert images[0].readall() == b"foo"
    assert images[1] is None
    assert images[2].readall() == b"baz"


@pytest.mark.parametrize("as_chunked", [False, True], ids=["array", "chunked_array"])
def test_packed_blob_writer_bulk_binary_view(tmp_path, as_chunked):
    file_id = str(uuid.uuid4())
    blob_id = 7
    values = [b"hello", None, b"", b"world"]
    payloads = pa.array(values, type=pa.binary_view())
    if as_chunked:
        payloads = pa.chunked_array([payloads.slice(0, 2), payloads.slice(2)])

    files = LanceFileSession(tmp_path)
    packed = files.open_packed_blob_writer(f"{file_id}.lance", blob_id)
    packed.write_blobs(payloads)
    descriptors = packed.finish_array("image_bytes")

    expected_descriptors = []
    position = 0
    for value in values:
        if value is None:
            expected_descriptors.append(None)
        else:
            expected_descriptors.append(
                {
                    "kind": 1,
                    "data": None,
                    "uri": None,
                    "blob_id": blob_id,
                    "blob_size": len(value),
                    "position": position,
                }
            )
            position += len(value)

    assert descriptors.to_pylist() == expected_descriptors
    assert _blob_sidecar_path(tmp_path, file_id, blob_id).read_bytes() == b"helloworld"


@pytest.mark.parametrize("as_chunked", [False, True], ids=["array", "chunked_array"])
def test_packed_blob_writer_bulk_fixed_size_binary(tmp_path, as_chunked):
    file_id = str(uuid.uuid4())
    blob_id = 7
    values = [b"word", None, b"test"]
    payloads = pa.array(values, type=pa.binary(4))
    if as_chunked:
        payloads = pa.chunked_array([payloads.slice(0, 2), payloads.slice(2)])

    files = LanceFileSession(tmp_path)
    packed = files.open_packed_blob_writer(f"{file_id}.lance", blob_id)
    packed.write_blobs(payloads)
    descriptors = packed.finish_array("image_bytes")

    expected_descriptors = []
    position = 0
    for value in values:
        if value is None:
            expected_descriptors.append(None)
        else:
            expected_descriptors.append(
                {
                    "kind": 1,
                    "data": None,
                    "uri": None,
                    "blob_id": blob_id,
                    "blob_size": len(value),
                    "position": position,
                }
            )
            position += len(value)

    assert descriptors.to_pylist() == expected_descriptors
    assert _blob_sidecar_path(tmp_path, file_id, blob_id).read_bytes() == b"wordtest"


class _CountingBlobInner:
    def __init__(self, payload: bytes):
        self._payload = payload
        self._pos = 0
        self._closed = False
        self.buffer_size: int | None = None
        self.read_sizes: list[int] = []

    def set_buffer_size(self, buffer_size: int) -> None:
        self.buffer_size = buffer_size

    def close(self) -> None:
        self._closed = True

    def is_closed(self) -> bool:
        return self._closed

    def seek(self, position: int) -> None:
        self._pos = position

    def tell(self) -> int:
        return self._pos

    def size(self) -> int:
        return len(self._payload)

    def readall(self) -> bytes:
        data = self._payload[self._pos :]
        if data:
            self.read_sizes.append(len(data))
        self._pos = len(self._payload)
        return data

    def read_range(self, offset: int, length: int) -> bytes:
        return self._payload[offset : offset + length]

    def read_ranges(self, ranges: list[tuple[int, int]]) -> list[bytes]:
        return [self.read_range(offset, length) for offset, length in ranges]

    def _read_up_to(self, size: int) -> bytes:
        if self._pos >= len(self._payload):
            return b""
        data = self._payload[self._pos : self._pos + size]
        self.read_sizes.append(len(data))
        self._pos += len(data)
        return data

    def read_into(self, b: bytearray) -> int:
        data = self._read_up_to(len(b))
        b[: len(data)] = data
        return len(data)


def _read_in_8k_chunks(blob: BlobFile) -> bytes:
    chunks = []
    while True:
        chunk = blob.read(8192)
        if not chunk:
            break
        chunks.append(chunk)
    return b"".join(chunks)


@pytest.mark.parametrize("with_row_address", [False, True])
def test_blob_scan_orders_payload_bytes(tmp_path, with_row_address):
    dataset = lance.write_dataset(
        pa.table(
            {"id": [0, 1, 2, 3], "blob": lance.blob_array([b"ccc", b"a", None, b"bb"])}
        ),
        tmp_path / "sort.lance",
        data_storage_version="2.2",
        max_rows_per_file=2,
    )
    result = dataset.to_table(
        columns=["id"],
        order_by=["blob"],
        blob_handling="all_binary",
        with_row_address=with_row_address,
    )
    assert result["id"].to_pylist() == [1, 3, 0, 2]
    assert result.column_names == (["id", "_rowaddr"] if with_row_address else ["id"])
    for blob_handling in (None, "all_descriptions"):
        result = dataset.to_table(
            columns=["id", "blob"], order_by=["blob"], blob_handling=blob_handling
        )
        assert pa.types.is_struct(result["blob"].type)
        assert result["id"].to_pylist() == [3, 0, 1, 2]
    assert dataset.to_table(columns=["id"], order_by=["blob.size", "id"])[
        "id"
    ].to_pylist() == [1, 3, 0, 2]


@pytest.mark.parametrize("metadata_first", [False, True])
@pytest.mark.parametrize("filter_expr", [None, "id >= 0"])
@pytest.mark.parametrize("limit,offset", [(None, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("project_payload", [False, True])
@pytest.mark.parametrize("shape", ["complete", "nested", "minimal"])
def test_blob_mixed_metadata_and_content_order(
    tmp_path, metadata_first, filter_expr, limit, offset, project_payload, shape
):
    payloads = [b"c" * 32, b"a" * 32, b"b" * 32, b"z" * 16, b"", None]
    if shape == "minimal":
        storage_type = pa.struct([("data", pa.large_binary()), ("uri", pa.string())])
        storage = pa.array(
            [None if value is None else {"data": value} for value in payloads],
            type=storage_type,
        )
        blob_type = BlobType.__arrow_ext_deserialize__(storage_type, b"")
        blobs = pa.ExtensionArray.from_storage(blob_type, storage)
    else:
        blobs = lance.blob_array(payloads)
    data = {"id": range(len(payloads)), "payload": blobs}
    payload_column = "payload"
    if shape == "nested":
        data = {
            "id": range(len(payloads)),
            "meta": pa.StructArray.from_arrays([blobs], names=["payload"]),
        }
        payload_column = "meta.payload"
    dataset = lance.write_dataset(
        pa.table(data),
        tmp_path / "mixed_sort.lance",
        data_storage_version="2.2",
        max_rows_per_file=2,
    )
    ordering = [f"{payload_column}.size", payload_column]
    expected_ids = [4, 3, 1, 2, 0, 5]
    if not metadata_first:
        ordering.reverse()
        expected_ids = [4, 1, 2, 0, 3, 5]
    expected_ids = expected_ids[offset:][:limit]
    result = dataset.to_table(
        columns=["id", payload_column] if project_payload else ["id"],
        order_by=ordering,
        filter=filter_expr,
        blob_handling="all_binary",
        limit=limit,
        offset=offset,
    )
    expected = {"id": expected_ids}
    if project_payload:
        expected[payload_column] = [payloads[index] for index in expected_ids]
    assert result.to_pydict() == expected


@pytest.mark.parametrize("filter_expr", [None, "id >= 0"])
@pytest.mark.parametrize("same_column", [False, True])
@pytest.mark.parametrize("limit,offset", [(None, 0), (3, 1)])
def test_blob_descriptor_order_preserves_binary_output(
    tmp_path, filter_expr, same_column, limit, offset
):
    dataset = lance.write_dataset(
        pa.table(
            {
                "id": [0, 1, 2, 3, 4],
                "payload": lance.blob_array([b"four", b"z", b"qq", b"bbb", None]),
                "sort_blob": lance.blob_array([b"ccc", b"", None, b"x", b"yy"]),
            }
        ),
        tmp_path / "descriptor_sort.lance",
        data_storage_version="2.2",
        max_rows_per_file=2,
    )
    sort_column = "payload" if same_column else "sort_blob"
    result = dataset.to_table(
        columns=["payload"],
        filter=filter_expr,
        order_by=[f"{sort_column}.size", "id"],
        blob_handling="all_binary",
        limit=limit,
        offset=offset,
    )
    assert result.schema.field("payload").type == pa.large_binary()
    expected = (
        [b"z", b"qq", b"bbb", b"four", None]
        if same_column
        else [b"z", b"bbb", None, b"four", b"qq"]
    )
    assert result.to_pydict() == {"payload": expected[offset:][:limit]}


@pytest.mark.parametrize(
    "prefilter, indexed",
    [(None, False), (False, False), (True, False), (False, True), (True, True)],
    ids=[
        "scan",
        "flat-postfilter",
        "flat-prefilter",
        "indexed-postfilter",
        "indexed-prefilter",
    ],
)
@pytest.mark.parametrize("filter_expr", ["blob IS NOT NULL", "blob.size > 0"])
def test_blob_filter_preserves_binary_output(tmp_path, prefilter, indexed, filter_expr):
    vectors = pa.FixedSizeListArray.from_arrays(
        pa.array(
            [float(row) for row in range(32) for _ in range(2)], type=pa.float32()
        ),
        2,
    )
    payloads = [None if row % 3 == 1 else bytes([row]) for row in range(32)]
    dataset = lance.write_dataset(
        pa.table({"vector": vectors, "blob": lance.blob_array(payloads)}),
        tmp_path / "vectors.lance",
        data_storage_version="2.2",
        max_rows_per_file=16,
    )
    if indexed:
        dataset.create_index("vector", "IVF_FLAT", num_partitions=2)
    scanner = dataset.scanner(
        columns=["blob"],
        filter=filter_expr,
        prefilter=bool(prefilter),
        nearest=(
            {"column": "vector", "q": [0.0, 0.0], "k": 32, "nprobes": 2}
            if prefilter is not None
            else None
        ),
        blob_handling="all_binary",
    )
    if indexed:
        assert "ANNSubIndex" in scanner.explain_plan()
    result = scanner.to_table()
    assert result["blob"].type == pa.large_binary()
    assert sorted(result["blob"].to_pylist()) == sorted(
        value for value in payloads if value is not None
    )


def _make_managed_blob_table(ids, payloads, *, column="blob"):
    field = lance.blob_field(column, inline_size_threshold=0)
    schema = pa.schema([pa.field("id", pa.int64()), field])
    return pa.Table.from_arrays(
        [pa.array(ids, type=pa.int64()), lance.blob_array(payloads)],
        schema=schema,
    )


def _blob_pack_uris(ds, column="blob"):
    rows = ds.to_table(columns=[column], blob_handling="all_descriptions").to_pylist()
    return {row[column]["blob_uri"] for row in rows if row[column] is not None}


def test_evacuate_blob_packs_routine_and_noop(tmp_path):
    from lance.optimize import PackEvacuationMetrics

    uri = tmp_path / "evacuate_routine.lance"
    payloads = [bytes([i]) * 100 for i in range(10)]
    ds = lance.write_dataset(
        _make_managed_blob_table(range(10), payloads),
        uri,
        data_storage_version="2.2",
    )
    old_uris = _blob_pack_uris(ds)
    assert len(old_uris) == 1

    ds.delete("id < 6")
    version_before = ds.version
    metrics = ds.optimize.evacuate_blob_packs()

    assert isinstance(metrics, PackEvacuationMetrics)
    assert ds.version == version_before + 1
    assert metrics == PackEvacuationMetrics(
        fragments_rewritten=1,
        objects_evacuated=1,
        live_bytes_rewritten=400,
        estimated_bytes_reclaimed=600,
        packs_written=1,
    )
    assert metrics == pickle.loads(pickle.dumps(metrics))
    assert "PackEvacuationMetrics(" in repr(metrics)
    assert metrics != PackEvacuationMetrics(0, 0, 0, 0, 0)

    new_uris = _blob_pack_uris(ds)
    assert len(new_uris) == 1
    assert new_uris.isdisjoint(old_uris)
    assert [data for _, data in ds.read_blobs("blob", indices=range(4))] == payloads[6:]

    version_after = ds.version
    noop = ds.optimize.evacuate_blob_packs()
    assert noop == PackEvacuationMetrics(0, 0, 0, 0, 0)
    assert ds.version == version_after


@pytest.mark.parametrize("pin", ["tag", "branch"])
def test_evacuate_blob_packs_pins_and_force_purge(tmp_path, pin):
    from datetime import timedelta

    from lance.optimize import PackEvacuationMetrics

    uri = tmp_path / f"evacuate_pin_{pin}.lance"
    payloads = [bytes([i]) * 100 for i in range(10)]
    ds = lance.write_dataset(
        _make_managed_blob_table(range(10), payloads),
        uri,
        data_storage_version="2.2",
    )
    v1 = ds.version
    old_files = set(uri.glob("_blobs/*.blob"))
    assert len(old_files) == 1
    old_file = next(iter(old_files))

    if pin == "tag":
        ds.tags.create("pin", v1)
    else:
        ds.create_branch("pin_branch", v1)

    ds.delete("id < 6")
    version_before = ds.version
    assert ds.optimize.evacuate_blob_packs() == PackEvacuationMetrics(0, 0, 0, 0, 0)
    assert ds.version == version_before

    forced = ds.optimize.evacuate_blob_packs(force=True)
    assert forced.objects_evacuated == 1
    assert forced.live_bytes_rewritten == 400
    assert ds.version == version_before + 1
    assert old_file.exists()

    if pin == "tag":
        ds.tags.delete("pin")
    else:
        ds.branches.delete("pin_branch")

    ds.cleanup_old_versions(older_than=timedelta(0), delete_unverified=False)
    assert not old_file.exists()
    assert [data for _, data in ds.read_blobs("blob", indices=range(4))] == payloads[6:]


def test_evacuate_blob_packs_dense_pack_requires_force(tmp_path):
    from lance.optimize import PackEvacuationMetrics

    uri = tmp_path / "evacuate_dense.lance"
    payloads = [bytes([i]) * 100 for i in range(10)]
    ds = lance.write_dataset(
        _make_managed_blob_table(range(10), payloads),
        uri,
        data_storage_version="2.2",
    )
    ds.delete("id = 0")
    version_before = ds.version
    assert ds.optimize.evacuate_blob_packs() == PackEvacuationMetrics(0, 0, 0, 0, 0)
    assert ds.version == version_before

    forced = ds.optimize.evacuate_blob_packs(force=True)
    assert forced.objects_evacuated == 1
    assert forced.live_bytes_rewritten == 900
    assert ds.version == version_before + 1


def test_evacuate_blob_packs_max_bytes_budget(tmp_path):
    uri = tmp_path / "evacuate_budget.lance"
    ds = lance.write_dataset(
        _make_managed_blob_table(range(10), [bytes([i]) * 100 for i in range(10)]),
        uri,
        data_storage_version="2.2",
    )
    for start in (10, 20):
        ds = lance.write_dataset(
            _make_managed_blob_table(
                range(start, start + 10), [bytes([i]) * 100 for i in range(10)]
            ),
            uri,
            mode="append",
        )
    # Deleting all of A removes its fragment. B and C each retain 200 live bytes.
    ds.delete("id < 10 OR (id >= 10 AND id < 18) OR (id >= 20 AND id < 28)")

    assert len(ds.get_fragments()) == 2
    version_before = ds.version
    zero_budget = ds.optimize.evacuate_blob_packs(max_bytes_to_rewrite=0)
    assert ds.version == version_before
    assert zero_budget.objects_evacuated == 0
    assert zero_budget.live_bytes_rewritten == 0

    partial_budget = ds.optimize.evacuate_blob_packs(max_bytes_to_rewrite=200)
    assert partial_budget.objects_evacuated == 1
    assert partial_budget.live_bytes_rewritten == 200

    forced = ds.optimize.evacuate_blob_packs(max_bytes_to_rewrite=0, force=True)
    # Force also rewrites the dense replacement created by the partial run.
    assert forced.objects_evacuated == 2
    assert forced.live_bytes_rewritten == 400
    expected = [bytes([i]) * 100 for i in (8, 9, 8, 9)]
    assert [data for _, data in ds.read_blobs("blob", indices=range(4))] == expected


def test_evacuate_blob_packs_columns_and_v22_nested_split(tmp_path):
    uri = tmp_path / "evacuate_columns.lance"
    schema = pa.schema(
        [
            pa.field("id", pa.int64()),
            lance.blob_field(
                "a", inline_size_threshold=0, pack_file_size_threshold=10_000
            ),
            lance.blob_field(
                "b", inline_size_threshold=0, pack_file_size_threshold=20_000
            ),
        ]
    )
    table = pa.Table.from_arrays(
        [
            pa.array(range(10), type=pa.int64()),
            lance.blob_array([b"a" * 100 for _ in range(10)]),
            lance.blob_array([b"b" * 100 for _ in range(10)]),
        ],
        schema=schema,
    )
    ds = lance.write_dataset(table, uri, data_storage_version="2.2")
    a_before = _blob_pack_uris(ds, "a")
    b_before = _blob_pack_uris(ds, "b")
    assert len(a_before) == 1
    assert len(b_before) == 1
    assert a_before.isdisjoint(b_before)
    ds.delete("id < 6")

    metrics_a = ds.optimize.evacuate_blob_packs(columns=["a"])
    assert metrics_a.objects_evacuated == 1
    assert _blob_pack_uris(ds, "a").isdisjoint(a_before)
    assert _blob_pack_uris(ds, "b") == b_before

    # Empty columns behaves identically to None (selects remaining Blob v2 leaf).
    metrics_rest = ds.optimize.evacuate_blob_packs(columns=[])
    assert metrics_rest.objects_evacuated == 1
    assert _blob_pack_uris(ds, "b").isdisjoint(b_before)

    # Lance 2.2 rejects splitting nested Blob columns from siblings before staging.
    nested_uri = tmp_path / "evacuate_nested_v22.lance"
    nested_struct = pa.StructArray.from_arrays(
        [
            lance.blob_array([b"x" * 100 for _ in range(10)]),
            lance.blob_array([b"y" * 100 for _ in range(10)]),
        ],
        fields=[
            lance.blob_field("a", inline_size_threshold=0),
            lance.blob_field("b", inline_size_threshold=0),
        ],
    )
    nested_table = pa.Table.from_arrays(
        [pa.array(range(10), type=pa.int64()), nested_struct],
        schema=pa.schema(
            [pa.field("id", pa.int64()), pa.field("parent", nested_struct.type)]
        ),
    )
    nested_ds = lance.write_dataset(
        nested_table, nested_uri, data_storage_version="2.2"
    )
    nested_ds.delete("id < 6")
    nested_version = nested_ds.version
    with pytest.raises(ValueError, match="would split a nested column"):
        nested_ds.optimize.evacuate_blob_packs(columns=["parent.a"], force=True)
    assert nested_ds.version == nested_version
    with pytest.raises(ValueError, match="would split a nested column"):
        nested_ds.optimize.evacuate_blob_packs()
    assert nested_ds.version == nested_version


def test_evacuate_blob_packs_validation(tmp_path):
    from fractions import Fraction

    uri = tmp_path / "evacuate_validation.lance"
    ds = lance.write_dataset(
        _make_managed_blob_table(range(10), [bytes([i]) * 100 for i in range(10)]),
        uri,
        data_storage_version="2.2",
    )
    ds.delete("id < 6")
    version_before = ds.version

    # Advance storage via a separate handle so we prove failures keep `ds` untouched.
    concurrent = lance.dataset(uri)
    concurrent.delete("id = 6")

    for bad_ratio in [True, np.bool_(True), np.timedelta64(1, "s"), 1j, "0.3"]:
        with pytest.raises(TypeError):
            ds.optimize.evacuate_blob_packs(min_dead_bytes_ratio=bad_ratio)
        with pytest.raises(TypeError):
            ds.optimize.evacuate_blob_packs(min_reclaim_to_rewrite_ratio=bad_ratio)

    for bad_budget in [True, np.bool_(True), 1.5, np.timedelta64(1, "s")]:
        with pytest.raises(TypeError):
            ds.optimize.evacuate_blob_packs(max_bytes_to_rewrite=bad_budget)

    for bad_cols in ["blob", b"blob", [123]]:
        with pytest.raises(TypeError):
            ds.optimize.evacuate_blob_packs(columns=bad_cols)

    for bad_force in [1, np.bool_(True), "false", None]:
        with pytest.raises(TypeError):
            ds.optimize.evacuate_blob_packs(force=bad_force)

    for bad_dead in [-0.1, 1.1, float("nan"), float("inf"), float("-inf")]:
        with pytest.raises(ValueError):
            ds.optimize.evacuate_blob_packs(min_dead_bytes_ratio=bad_dead)

    for bad_reclaim in [-0.1, float("nan"), float("inf"), float("-inf")]:
        with pytest.raises(ValueError):
            ds.optimize.evacuate_blob_packs(min_reclaim_to_rewrite_ratio=bad_reclaim)

    for bad_budget_val in [-1, 2**64]:
        with pytest.raises(ValueError):
            ds.optimize.evacuate_blob_packs(max_bytes_to_rewrite=bad_budget_val)

    for bad_col_name in [["missing"], ["id"]]:
        with pytest.raises(ValueError):
            ds.optimize.evacuate_blob_packs(columns=bad_col_name)

    with pytest.raises(ValueError):
        ds.optimize.evacuate_blob_packs(max_bytes_to_rewrite=-1, force=True)
    with pytest.raises(ValueError):
        ds.optimize.evacuate_blob_packs(columns=["missing"], force=True)
    assert ds.version == version_before

    # Non-Managed-Blobs table rejected.
    unmanaged_uri = tmp_path / "unmanaged.lance"
    unmanaged_schema = pa.schema(
        [
            pa.field("id", pa.int64()),
            lance.blob_field("blob", inline_size_threshold=0),
        ],
        metadata={"lance.blob.managed": "false"},
    )
    unmanaged = lance.write_dataset(
        pa.Table.from_arrays(
            [
                pa.array(range(4), type=pa.int64()),
                lance.blob_array([b"a" * 64 for _ in range(4)]),
            ],
            schema=unmanaged_schema,
        ),
        unmanaged_uri,
        data_storage_version="2.2",
    )
    with pytest.raises(ValueError):
        unmanaged.optimize.evacuate_blob_packs()

    # Ecosystem numeric types accepted; force=True ignores invalid threshold ratios.
    metrics = ds.optimize.evacuate_blob_packs(
        min_dead_bytes_ratio=0,
        min_reclaim_to_rewrite_ratio=np.int64(0),
        max_bytes_to_rewrite=np.int64(1024),
    )
    assert metrics.objects_evacuated == 1
    assert (
        ds.optimize.evacuate_blob_packs(
            min_dead_bytes_ratio=np.float32(0.5),
            min_reclaim_to_rewrite_ratio=Fraction(1, 2),
        ).objects_evacuated
        == 0
    )
    assert (
        ds.optimize.evacuate_blob_packs(
            min_dead_bytes_ratio=-1.0,
            min_reclaim_to_rewrite_ratio=float("nan"),
            force=True,
        ).objects_evacuated
        == 1
    )


def test_evacuate_blob_packs_while_handle_is_borrowed(tmp_path):
    uri = tmp_path / "evacuate_borrowed.lance"
    payloads = [bytes([i]) * 100 for i in range(10)]
    ds = lance.write_dataset(
        _make_managed_blob_table(range(10), payloads),
        uri,
        data_storage_version="2.2",
    )
    ds.delete("id < 6")
    version_before = ds.version

    # Tag creation holds a mutable borrow while converting the version.
    class EvacuateOnIndex:
        def __index__(self):
            ds.optimize.evacuate_blob_packs()
            return version_before

    with pytest.raises(RuntimeError, match="Already mutably borrowed"):
        ds.tags.create("busy", EvacuateOnIndex())
    assert lance.dataset(uri).version == version_before

    results = []

    class EvacuateOnIter:
        def __iter__(self):
            results.append(ds.optimize.evacuate_blob_packs())
            return iter([])

    ds._ds.take_scan(EvacuateOnIter())

    assert results[0].objects_evacuated == 1
    assert ds.version == version_before
    ds.checkout_latest()
    assert ds.version == version_before + 1
    assert [data for _, data in ds.read_blobs("blob", indices=range(4))] == payloads[6:]


def _blob_source(uri, ids, version="2.2", shape="top"):
    values = [None if i == 1 else b"" if i == 2 else b"value-%d" % i for i in ids]
    ids, ids_field = pa.array(ids, pa.int64()), pa.field("id", pa.int64())
    if version == "2.2":
        blobs, field = lance.blob_array(values), lance.blob_field("blob")
    else:
        blobs = pa.array(values, pa.large_binary())
        metadata = {"lance-encoding:blob": "true"}
        field = pa.field("blob", pa.large_binary(), metadata=metadata)
    if shape == "struct":
        blobs = pa.StructArray.from_arrays([blobs, ids], fields=[field, ids_field])
        field = pa.field("blob", blobs.type)
    elif shape == "list":
        offsets = pa.array(range(len(ids) + 1), pa.int32())
        type_ = pa.list_(field.with_name("item"))
        blobs = pa.ListArray.from_arrays(offsets, blobs, type=type_)
        field = pa.field("blob", type_)
    table = pa.Table.from_arrays([ids, blobs], schema=pa.schema([ids_field, field]))
    return lance.write_dataset(
        table, uri, data_storage_version=version, max_rows_per_file=2
    )


def _blob_rows(dataset):
    return dataset.to_table(blob_handling="all_binary").sort_by("id").to_pylist()


@pytest.mark.parametrize("as_scanner", [False, True], ids=["dataset", "scanner"])
@pytest.mark.parametrize(
    ("version", "shape"),
    [
        ("2.2", "top"),
        ("2.2", "struct"),
        ("2.2", "list"),
        ("2.1", "top"),
        ("2.1", "struct"),
        ("2.0", "top"),
        ("2.0", "struct"),
        ("2.0", "list"),
    ],
)
def test_write_blobs_from_a_dataset(tmp_path, version, shape, as_scanner):
    dataset = _blob_source(tmp_path / "source", range(5), version, shape)
    expected = _blob_rows(dataset)
    source = dataset.scanner() if as_scanner else dataset

    copy = lance.write_dataset(source, tmp_path / "copy", data_storage_version=version)
    assert _blob_rows(copy) == expected
    assert copy.schema.equals(dataset.schema)

    target = _blob_source(tmp_path / "append", range(10, 12), version, shape)
    target = lance.write_dataset(source, target, mode="append")
    assert _blob_rows(target)[:5] == expected

    target = _blob_source(tmp_path / "merge", range(3, 7), version, shape)
    merge = target.merge_insert("id")
    merge.when_matched_update_all().when_not_matched_insert_all().execute(source)
    assert _blob_rows(target)[:5] == expected

    uri = tmp_path / "fragments"
    fragments = write_fragments(source, uri, data_storage_version=version)
    operation = lance.LanceOperation.Overwrite(dataset.schema, fragments)
    assert _blob_rows(lance.LanceDataset.commit(uri, operation)) == expected

    target = lance.write_dataset(
        pa.table({"id": range(5)}), tmp_path / "column", data_storage_version=version
    )
    target.merge(source, "id")
    assert _blob_rows(target) == expected


@pytest.mark.parametrize("version", ["2.0", "2.1"])
@pytest.mark.parametrize(
    "selection",
    [{"order_by": ["blob"], "limit": 2}, {"filter": "blob IS NOT NULL"}],
    ids=["order", "filter"],
)
def test_write_legacy_blobs_that_a_scanner_selects(tmp_path, version, selection):
    metadata = {"lance-encoding:blob": "true"}
    schema = pa.schema(
        [
            pa.field("id", pa.int64()),
            pa.field("blob", pa.large_binary(), metadata=metadata),
        ]
    )

    def write(name, values):
        blobs = pa.array(values, pa.large_binary())
        table = pa.Table.from_arrays([pa.array(range(4)), blobs], schema=schema)
        return lance.write_dataset(table, tmp_path / name, data_storage_version=version)

    values = [b"zz", b"a", b"mmm", None]
    source = write("source", values)
    # The scan sorts and filters descriptors, not bytes.
    scanner = source.scanner(**selection)
    selected = scanner.to_table()["id"].to_pylist()

    copy = lance.write_dataset(
        scanner, tmp_path / "copy", data_storage_version=version
    ).to_table(blob_handling="all_binary")
    assert copy["id"].to_pylist() == selected
    assert copy["blob"].to_pylist() == [values[i] for i in selected]

    target = write("target", [b"old"] * 4)
    target.merge_insert("id").when_matched_update_all().execute(scanner)
    assert _blob_rows(target) == [
        {"id": i, "blob": values[i] if i in selected else b"old"} for i in range(4)
    ]


def test_write_part_of_a_blob_dataset(tmp_path):
    dataset = _blob_source(tmp_path / "source", range(5))
    scans = []
    scanner = dataset.scanner(
        columns={"copy": "blob", "id": "id"},
        filter="id != 1",
        limit=2,
        scan_stats_callback=scans.append,
    )

    copy = lance.write_dataset(scanner, tmp_path / "copy")

    assert copy.schema.names == ["copy", "id"]
    assert _blob_rows(copy) == [
        {"copy": b"value-0", "id": 0},
        {"copy": b"", "id": 2},
    ]
    assert len(scans) == 1


def test_write_external_blobs_from_a_dataset(tmp_path):
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"0123456789")
    part = Blob.from_uri(payload.as_uri(), position=2, size=3)
    params = {"allow_external_blob_outside_bases": True}
    blobs = lance.blob_array([b"stored", part])
    source = pa.table({"id": [0, 1], "blob": blobs, "new": [5, 6]})
    source = lance.write_dataset(source, tmp_path / "source", **params)
    target = _blob_source(tmp_path / "target", range(2))
    expected = _blob_rows(target)
    ids = lance.write_dataset(pa.table({"id": [0, 1]}), tmp_path / "ids")
    scanner = source.scanner(columns=["id", "blob"])

    # A link could find another object with the storage options of the target.
    for write in (
        lambda: lance.write_dataset(scanner, tmp_path / "copy", **params),
        lambda: lance.write_dataset(scanner, target, mode="append", **params),
        lambda: write_fragments(scanner, target, mode="append", **params),
        lambda: target.merge_insert("id").when_matched_update_all().execute(scanner),
        lambda: ids.merge(source, "id"),
    ):
        with pytest.raises((ValueError, OSError), match="Cannot copy the external"):
            write()
    assert not (tmp_path / "copy" / "_versions").exists()
    assert lance.dataset(target.uri).version == target.version
    assert lance.dataset(ids.uri).version == ids.version

    # The blobs of an ignored column are not read.
    target.merge(source, "id", ignore_overlapping_columns=True)
    assert _blob_rows(target) == [
        {**row, "new": new} for row, new in zip(expected, [5, 6])
    ]

    source = lance.dataset(source.uri, read_params=params)
    copy = lance.write_dataset(
        source.scanner(blob_handling="all_binary"), tmp_path / "binary"
    )
    assert copy.to_table()["blob"].to_pylist() == [b"stored", b"234"]


def test_write_blob_reads_that_were_asked_for(tmp_path):
    dataset = _blob_source(tmp_path / "source", range(2))

    scanner = dataset.scanner(blob_handling="all_binary")
    binary = lance.write_dataset(scanner, tmp_path / "binary")
    assert binary.schema.field("blob").type == pa.large_binary()
    assert binary.to_table()["blob"].to_pylist() == [b"value-0", None]

    descriptions = dataset.to_table()
    plain = pa.schema([field.remove_metadata() for field in descriptions.schema])
    copy = lance.write_dataset(dataset, tmp_path / "descriptions", schema=plain)
    assert copy.to_table()["blob"].to_pylist() == descriptions["blob"].to_pylist()
