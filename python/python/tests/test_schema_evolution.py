# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import json
import os
import uuid
from decimal import Decimal
from functools import partial
from pathlib import Path

import lance
import lance.dependencies as dependencies
import lance.udf as udf_module
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from lance import LanceDataset
from lance.commit import CommitConflictError
from lance.file import LanceFileReader, LanceFileWriter
from lance.fragment import write_fragments
from lance.schema import LanceSchema


def test_drop_columns(tmp_path: Path):
    dims = 32
    nrows = 512
    values = pc.random(nrows * dims).cast("float32")
    table = pa.table(
        {
            "a": pa.FixedSizeListArray.from_arrays(values, dims),
            "b": range(nrows),
            "c": range(nrows),
        }
    )
    dataset = lance.write_dataset(table, tmp_path)
    dataset.create_index("a", "IVF_PQ", num_partitions=2, num_sub_vectors=1)

    # Drop a column, index is kept
    dataset.drop_columns(["b"])
    assert dataset.schema == pa.schema(
        {
            "a": pa.list_(pa.float32(), dims),
            "c": pa.int64(),
        }
    )
    assert len(dataset.describe_indices()) == 1

    # Drop vector column, index is dropped
    dataset.drop_columns(["a"])
    assert dataset.schema == pa.schema({"c": pa.int64()})
    assert len(dataset.describe_indices()) == 0

    # Can't drop all columns
    with pytest.raises(ValueError):
        dataset.drop_columns(["c"])


# The LanceDataset.add_columns and LanceFragment.merge_columns should be mostly the
# same.  Tests that test these methods can use this fixture to test both methods.
def check_add_columns(
    dataset: LanceDataset, expected: pa.Table, use_fragments: bool, *args, **kwargs
):
    if use_fragments:
        # Ensure we are working with latest dataset version
        dataset = lance.dataset(dataset.uri)
        new_frags = []
        for fragment in dataset.get_fragments():
            # the parameter name is different in `merge_columns` (backwards compat.)
            if "read_columns" in kwargs:
                kwargs["columns"] = kwargs.pop("read_columns")
            new_frag, schema = fragment.merge_columns(*args, **kwargs)
            new_frags.append(new_frag)
        op = lance.LanceOperation.Merge(new_frags, schema)
        dataset = LanceDataset.commit(dataset.uri, op, read_version=dataset.version)
        assert dataset.to_table() == expected
    else:
        dataset.add_columns(*args, **kwargs)
        assert dataset.to_table() == expected


def check_add_columns_fails(
    dataset: LanceDataset,
    use_fragments: bool,
    expected_exception: any,
    match: str,
    *args,
    **kwargs,
):
    if use_fragments:
        with pytest.raises(expected_exception, match=match):
            frag = dataset.get_fragments()[0]
            frag.merge_columns(*args, **kwargs)
    else:
        with pytest.raises(expected_exception, match=match):
            dataset.add_columns(*args, **kwargs)


@pytest.mark.parametrize("use_fragments", [False, True])
def test_add_columns_udf(tmp_path, use_fragments):
    tab = pa.table({"a": range(100), "b": range(100)})
    dataset = lance.write_dataset(tab, tmp_path, max_rows_per_file=25)

    @lance.batch_udf(
        output_schema=pa.schema([pa.field("double_a", pa.int64())]),
    )
    def double_a(batch):
        assert batch.schema.names == ["a"]
        return pa.record_batch(
            [pa.array([2 * x.as_py() for x in batch["a"]])], ["double_a"]
        )

    expected = tab.append_column("double_a", pa.array([2 * x for x in range(100)]))
    check_add_columns(dataset, expected, use_fragments, double_a, read_columns=["a"])

    # Check: errors if produces inconsistent schema
    @lance.batch_udf()
    def make_new_col(batch):
        col_name = str(uuid.uuid4())
        return pa.record_batch([batch["a"]], [col_name])

    check_add_columns_fails(
        dataset,
        use_fragments,
        Exception,
        "Output schema of function does not match the expected schema",
        make_new_col,
    )

    # Schema inference and Pandas conversion
    @lance.batch_udf()
    def triple_a(batch):
        return pd.DataFrame({"triple_a": [3 * x.as_py() for x in batch["a"]]})

    expected = expected.append_column("triple_a", pa.array([3 * x for x in range(100)]))
    check_add_columns(dataset, expected, use_fragments, triple_a, read_columns=["a"])


class UdfError(Exception):
    pass


@pytest.mark.parametrize("use_fragments", [False, True])
def test_add_columns_udf_error_is_raised_unchanged(tmp_path, use_fragments):
    dataset = lance.write_dataset(pa.table({"a": range(10)}), tmp_path)

    @lance.batch_udf(output_schema=pa.schema([pa.field("b", pa.int64())]))
    def failing_udf(batch):
        raise UdfError("udf failed")

    with pytest.raises(UdfError, match="udf failed") as exc_info:
        if use_fragments:
            dataset.get_fragments()[0].merge_columns(failing_udf)
        else:
            dataset.add_columns(failing_udf)
    assert exc_info.traceback[-1].name == "failing_udf"
    assert dataset.schema.names == ["a"]


@pytest.mark.parametrize("use_fragments", [False, True])
def test_add_columns_udf_infers_schema_for_each_dataset(tmp_path, use_fragments):
    @lance.batch_udf()
    def double_a(batch):
        return pa.record_batch([pc.multiply(batch["a"], 2)], ["double_a"])

    ints = lance.write_dataset(pa.table({"a": [1, 2]}), tmp_path / "ints")
    floats = lance.write_dataset(pa.table({"a": [1.5, 2.5]}), tmp_path / "floats")

    expected = pa.table({"a": [1, 2], "double_a": [2, 4]})
    check_add_columns(ints, expected, use_fragments, double_a)
    # The schema inferred from `ints` must not be kept for `floats`.
    expected = pa.table({"a": [1.5, 2.5], "double_a": [3.0, 5.0]})
    check_add_columns(floats, expected, use_fragments, double_a)
    assert double_a.output_schema is None


@pytest.mark.parametrize("decorated", [False, True])
@pytest.mark.parametrize(
    "options",
    [{"columns": ["a"]}, {"filter": "a > 100"}, {"offset": 100}],
    ids=["columns", "filter", "offset"],
)
def test_add_columns_udf_infers_schema_without_scan_defaults(
    tmp_path, options, decorated
):
    lance.write_dataset(pa.table({"a": [1, 2, 3], "b": [10, 20, 30]}), tmp_path)
    dataset = lance.dataset(tmp_path, default_scan_options=options)
    seen = []

    def double_b(batch):
        seen.append(batch.schema.names)
        return pa.record_batch([pc.multiply(batch["b"], 2)], ["b2"])

    dataset.add_columns(lance.batch_udf()(double_b) if decorated else double_b)

    # The batch used for inference looks like the batches of the update.
    assert seen == [["a", "b"]] * 2
    assert lance.dataset(tmp_path).to_table().to_pydict() == {
        "a": [1, 2, 3],
        "b": [10, 20, 30],
        "b2": [20, 40, 60],
    }
    # The dataset keeps its own defaults.
    assert dataset._default_scan_options == options


@pytest.mark.parametrize("decorated", [False, True])
@pytest.mark.parametrize("options", [None, {"blob_handling": "all_binary"}])
@pytest.mark.parametrize("version", ["2.1", "2.2"])
def test_add_columns_udf_infers_schema_from_blobs(
    tmp_path, version, options, decorated
):
    if version == "2.1":
        blob = pa.field(
            "blob", pa.large_binary(), metadata={"lance-encoding:blob": "true"}
        )
        data = pa.table({"blob": [b"abc"]}, schema=pa.schema([blob]))
    else:
        data = pa.table({"blob": lance.blob_array([b"abc"])})
    lance.write_dataset(data, tmp_path, data_storage_version=version)
    dataset = lance.dataset(tmp_path, default_scan_options=options)
    seen = []

    def one(batch):
        seen.append(batch.schema.field("blob").type)
        return pa.record_batch([pa.array([1] * batch.num_rows)], ["one"])

    dataset.add_columns(lance.batch_udf()(one) if decorated else one)

    # Legacy blobs arrive as bytes and Blob v2 columns as descriptions.
    assert len(seen) == 2
    assert seen[0] == seen[1]
    assert (seen[0] == pa.large_binary()) == (version == "2.1")


@pytest.mark.parametrize("options", [None, {"blob_handling": "all_binary"}])
@pytest.mark.parametrize("shape", ["list", "struct_list", "list_struct"])
def test_add_columns_udf_infers_schema_from_nested_blobs(tmp_path, shape, options):
    metadata = {"lance-encoding:blob": "true"}
    blob = pa.field("item", pa.large_binary(), metadata=metadata)
    struct = pa.struct([blob.with_name("x"), ("n", pa.int64())])
    data_type, value = {
        "list": (pa.list_(blob), [b"abc", None]),
        "struct_list": (pa.struct([("x", pa.list_(blob))]), {"x": [b"abc"]}),
        "list_struct": (pa.list_(struct), [{"x": b"abc", "n": 1}]),
    }[shape]
    data = pa.table({"id": [0], "blob": pa.array([value], data_type)})
    lance.write_dataset(data, tmp_path, data_storage_version="2.0")
    dataset = lance.dataset(tmp_path, default_scan_options=options)
    seen = []

    def one(batch):
        seen.append(batch)
        return pa.record_batch([pa.array([1] * batch.num_rows)], ["one"])

    dataset.add_columns(one)

    sample, first = seen
    assert sample.equals(first)
    assert sample.column("blob").to_pylist() == [value]


@pytest.mark.parametrize("all_binary", [False, True])
def test_add_columns_udf_infers_schema_from_blob_list_next_to_blob_v2(
    tmp_path, all_binary
):
    """Reading such a list can open the file of the Blob v2, here a missing one."""
    file = tmp_path / "files" / "external.bin"
    file.parent.mkdir()
    file.write_bytes(b"external")
    bases = [lance.DatasetBasePath(path=str(file.parent), name="files")]

    metadata = {"lance-encoding:blob": "true"}
    blob = pa.field("new", pa.large_binary(), metadata=metadata)
    nested = pa.struct([("old", pa.list_(blob.with_name("item"))), blob])
    row = {"s": {"old": [b"abc"], "new": b"de"}}
    lance.write_dataset(
        pa.Table.from_pylist([row], pa.schema([("s", nested)])),
        tmp_path / "table",
        data_storage_version="2.0",
        initial_bases=bases,
    )
    external = lance.blob_array([lance.Blob.from_uri(file.as_uri())])
    lance.write_dataset(
        pa.table({"s": pa.StructArray.from_arrays([external], names=["new"])}),
        tmp_path / "table",
        mode="append",
        data_storage_version="2.2",
    )
    file.unlink()
    options = {"blob_handling": "all_binary"} if all_binary else None
    dataset = lance.dataset(tmp_path / "table", default_scan_options=options)
    seen = []

    def one(batch):
        seen.append(batch.column("s").to_pylist()[0]["old"])
        return pa.record_batch([pa.array([1] * batch.num_rows)], ["one"])

    dataset.add_columns(one)

    description = [{"position": 0, "size": 3}]
    assert seen[:2] == [[b"abc"] if all_binary else description, [b"abc"]]


@pytest.mark.parametrize(
    "read_columns", [None, ["old"], ["s"], ["s.new.size", "s.old"]]
)
@pytest.mark.parametrize("options", [None, {"blob_handling": "all_binary"}])
def test_add_columns_udf_infers_schema_from_mixed_blobs(
    tmp_path, options, read_columns
):
    def legacy_blob(name):
        metadata = {"lance-encoding:blob": "true"}
        return pa.field(name, pa.large_binary(), metadata=metadata)

    nested = pa.struct([legacy_blob("old"), legacy_blob("new")])
    schema = pa.schema([legacy_blob("old"), pa.field("s", nested)])
    rows = [{"old": b"abc", "s": {"old": b"defg", "new": b"hi"}}]
    lance.write_dataset(
        pa.Table.from_pylist(rows, schema), tmp_path, data_storage_version="2.1"
    )
    # Appending only "s.new" with 2.2 turns that column into Blob v2.
    schema = pa.schema([pa.field("s", pa.struct([legacy_blob("new")]))])
    lance.write_dataset(
        pa.Table.from_pylist([{"s": {"new": b"j"}}], schema),
        tmp_path,
        mode="append",
        data_storage_version="2.2",
    )
    dataset = lance.dataset(tmp_path, default_scan_options=options)
    seen = []

    def one(batch):
        seen.append(batch.slice(0, 1))
        return pa.record_batch([pa.array([1] * batch.num_rows)], ["one"])

    dataset.add_columns(one, read_columns=read_columns)

    sample, first, _ = seen
    assert sample.equals(first)
    row = sample.to_pylist()[0]
    if "old" in row:
        assert row["old"] == b"abc"
    if "s" in row:
        assert row["s"]["old"] == b"defg"
        assert row["s"]["new"]["size"] == 2


@pytest.mark.parametrize("use_fragments", [False, True])
@pytest.mark.parametrize("decorated", [False, True])
@pytest.mark.parametrize(
    "read_columns",
    [
        ["s.x"],
        ["s.in.`p.q`", "id", "s.x"],
        ["s.in.r", "s", "s.x"],
        ["`id`", "_rowid", "s.in"],
    ],
)
@pytest.mark.parametrize("first", [None, {"x": 1, "y": 2, "in": None}])
def test_add_columns_udf_infers_schema_from_nested_columns(
    tmp_path, first, read_columns, decorated, use_fragments
):
    structs = [first, {"x": 3, "y": 4, "in": {"p.q": 5, "r": 6}}]
    dataset = lance.write_dataset(pa.table({"id": [1, 2], "s": structs}), tmp_path)
    seen = []

    def one(batch):
        seen.append(batch.slice(0, 1))
        return pa.record_batch([pa.array([1] * batch.num_rows)], ["one"])

    udf = lance.batch_udf()(one) if decorated else one
    if use_fragments:
        dataset.get_fragments()[0].merge_columns(udf, columns=read_columns)
    else:
        dataset.add_columns(udf, read_columns=read_columns)

    sample, batch = seen
    assert sample.equals(batch)


@pytest.mark.parametrize("deleted", [False, True])
@pytest.mark.parametrize("decorated", [False, True])
def test_add_columns_udf_without_rows_needs_a_schema(tmp_path, deleted, decorated):
    data = pa.table({"a": pa.array([1] if deleted else [], pa.int64())})
    ds = lance.write_dataset(data, tmp_path)
    if deleted:
        ds.delete("true")

    def double(batch):
        return pa.record_batch({"b": pc.multiply(batch["a"], 2)})

    udf = lance.batch_udf()(double) if decorated else double
    with pytest.raises(ValueError, match="no rows to call it with.*output_schema"):
        ds.add_columns(udf, read_columns=["a"])
    assert ds.schema.names == ["a"]

    output_schema = pa.schema([pa.field("b", pa.int64())])
    ds.add_columns(lance.batch_udf(output_schema)(double), read_columns=["a"])
    assert ds.schema.field("b").type == pa.int64()
    assert ds.count_rows() == 0


def test_add_columns_udf_read_errors_do_not_blame_the_function(tmp_path):
    ds = lance.write_dataset(pa.table({"a": [1]}), tmp_path)

    def broken(batch):
        raise ValueError("broken function")

    with pytest.raises(ValueError, match="missing"):
        ds.add_columns(broken, read_columns=["missing"])
    with pytest.raises(TypeError, match="gave an error when called.*broken function"):
        ds.add_columns(broken, read_columns=["a"])


def test_add_columns_names_the_type_of_a_bad_expression(tmp_path):
    ds = lance.write_dataset(pa.table({"a": [1]}), tmp_path)
    with pytest.raises(TypeError, match="must be a string. Got <class 'int'>"):
        ds.add_columns({"b": 1})


def test_add_columns_udf_infers_schema_without_read_columns(tmp_path):
    dataset = lance.write_dataset(pa.table({"a": [1, 2]}), tmp_path)

    def rows(batch):
        return pa.record_batch([pa.array([batch.num_rows] * batch.num_rows)], ["rows"])

    dataset.add_columns(rows, read_columns=[])
    assert dataset.to_table()["rows"].to_pylist() == [2, 2]


def test_add_columns_udf_schema_reads_only_legacy_blobs(tmp_path):
    """The sample must not open the file of a Blob v2 next to a legacy blob."""

    def legacy_blob(name):
        metadata = {"lance-encoding:blob": "true"}
        return pa.field(name, pa.large_binary(), metadata=metadata)

    file = tmp_path / "files" / "external.bin"
    file.parent.mkdir()
    file.write_bytes(b"external")
    bases = [lance.DatasetBasePath(path=str(file.parent), name="files")]

    # Not a blob, but with the fields of a blob description.
    span = pa.struct([("position", pa.int64()), ("size", pa.int64())])
    nested = pa.struct([legacy_blob("old"), legacy_blob("new"), ("span", span)])
    schema = pa.schema([("id", pa.int64()), ("*", nested)])
    row = {"old": b"abc", "new": b"de", "span": {"position": 1, "size": 2}}
    lance.write_dataset(
        pa.Table.from_pylist([{"id": 0, "*": row}], schema),
        tmp_path / "table",
        data_storage_version="2.1",
        initial_bases=bases,
    )
    external = lance.blob_array([lance.Blob.from_uri(file.as_uri())])
    column = pa.StructArray.from_arrays([external], names=["new"])
    dataset = lance.write_dataset(
        pa.table({"id": [1], "*": column}),
        tmp_path / "table",
        mode="append",
        data_storage_version="2.2",
    )
    file.unlink()
    seen = []

    def one(batch):
        seen.append(batch)
        return pa.record_batch([pa.array([1] * batch.num_rows)], ["one"])

    dataset.add_columns(one)

    sample, first, _ = seen
    assert sample.equals(first)
    value = sample.column("*").to_pylist()[0]
    assert (value["old"], value["span"]) == (row["old"], row["span"])


@pytest.mark.parametrize("use_fragments", [False, True])
@pytest.mark.parametrize("decorated", [False, True])
@pytest.mark.parametrize(
    "read_columns",
    [
        ["a"],
        ["`a`"],
        ["```a```"],
        ["`a``b`"],
        ["*"],
        ["`*`.x"],
        ["s.x", "_rowid"],
        ["my col", "a-b", "select", "_rowaddr"],
    ],
)
def test_add_columns_udf_infers_schema_from_quoted_and_special_columns(
    tmp_path, read_columns, decorated, use_fragments
):
    table = pa.table(
        {
            "a": [1, 2],
            "`a`": ["bt1", "bt2"],
            "a`b": [3, 4],
            "`a``b`": ["bt3", "bt4"],
            "*": [{"x": 10, "y": 20}, {"x": 30, "y": 40}],
            "`*`": ["star_bt1", "star_bt2"],
            "s": [{"x": 5, "y": 6}, {"x": 7, "y": 8}],
            "`s`": ["not_struct1", "not_struct2"],
            "my col": [11, 12],
            "a-b": [13, 14],
            "select": [15, 16],
            "other": ["o1", "o2"],
        }
    )
    dataset = lance.write_dataset(table, tmp_path)
    seen = []

    def mirror(batch):
        seen.append(batch.slice(0, 1))
        return pa.record_batch(
            [batch.column(i) for i in range(batch.num_columns)],
            [f"out_{i}" for i in range(batch.num_columns)],
        )

    udf = lance.batch_udf()(mirror) if decorated else mirror
    if use_fragments:
        dataset.get_fragments()[0].merge_columns(udf, columns=read_columns)
    else:
        dataset.add_columns(udf, read_columns=read_columns)

    sample, batch = seen
    assert sample.equals(batch)


@pytest.mark.parametrize("read_columns", [["old", "new"], ["*", "new"], ["s"]])
def test_add_columns_udf_infers_schema_from_mixed_blobs_with_backtick_siblings(
    tmp_path, read_columns
):
    def legacy_blob(name):
        metadata = {"lance-encoding:blob": "true"}
        return pa.field(name, pa.large_binary(), metadata=metadata)

    nested = pa.struct([legacy_blob("old"), legacy_blob("new")])
    schema = pa.schema(
        [
            legacy_blob("old"),
            pa.field("`old`", pa.string()),
            legacy_blob("*"),
            pa.field("`*`", pa.string()),
            pa.field("s", nested),
            pa.field("`s`", pa.string()),
            legacy_blob("new"),
        ]
    )
    rows = [
        {
            "old": b"abc",
            "`old`": "not_blob",
            "*": b"star",
            "`*`": "not_star",
            "s": {"old": b"defg", "new": b"hi"},
            "`s`": "not_struct",
            "new": b"jk",
        }
    ]
    lance.write_dataset(
        pa.Table.from_pylist(rows, schema), tmp_path, data_storage_version="2.1"
    )
    append_schema = pa.schema(
        [
            pa.field("s", pa.struct([legacy_blob("new")])),
            legacy_blob("new"),
        ]
    )
    lance.write_dataset(
        pa.Table.from_pylist([{"s": {"new": b"l"}, "new": b"m"}], append_schema),
        tmp_path,
        mode="append",
        data_storage_version="2.2",
    )
    dataset = lance.dataset(tmp_path)
    seen = []

    def one(batch):
        seen.append(batch.slice(0, 1))
        return pa.record_batch([pa.array([1] * batch.num_rows)], ["one"])

    dataset.add_columns(one, read_columns=read_columns)

    sample, first, _ = seen
    assert sample.equals(first)
    row = sample.to_pylist()[0]
    if "old" in row:
        assert row["old"] == b"abc"
    if "*" in row:
        assert row["*"] == b"star"
    if "s" in row:
        assert row["s"]["old"] == b"defg"
        assert row["s"]["new"]["size"] == 2


def test_add_columns_udf_rejects_missing_column_matching_backtick_sibling(tmp_path):
    dataset = lance.write_dataset(pa.table({"`A`": ["bt1", "bt2"]}), tmp_path)

    @lance.batch_udf()
    def one(batch):
        return pa.record_batch([pa.array([1] * batch.num_rows)], ["one"])

    with pytest.raises(ValueError, match="No field named a"):
        dataset.add_columns(one, read_columns=["a"])
    with pytest.raises(ValueError, match='No field named "my col"'):
        dataset.add_columns(one, read_columns=["my col"])


def test_add_columns_from_rbr(tmp_path):
    tab = pa.table({"a": range(100), "b": range(100)})
    dataset = lance.write_dataset(tab, tmp_path / "dataset", max_rows_per_file=25)

    # New data in smaller chunks than old data
    def gen_data():
        for i in range(34):
            num_rows = 3
            if i == 33:
                num_rows = 1
            yield pa.record_batch(
                [pa.array(range(num_rows)), pa.array(range(num_rows))], ["c", "d"]
            )

    dataset.add_columns(
        gen_data(),
        reader_schema=pa.schema([pa.field("c", pa.int64()), pa.field("d", pa.int64())]),
    )

    expected = tab.append_column(
        "c", pa.array([i % 3 for i in range(100)])
    ).append_column("d", pa.array([i % 3 for i in range(100)]))

    assert expected == dataset.to_table()

    # New data in larger chunks than old data
    def gen_data():
        for i in range(3):
            num_rows = 40
            if i == 2:
                num_rows = 20
            yield pa.record_batch([pa.array(range(num_rows))], ["e"])

    dataset.add_columns(
        gen_data(),
        reader_schema=pa.schema([pa.field("e", pa.int64())]),
    )

    expected = expected.append_column("e", pa.array([i % 40 for i in range(100)]))

    assert expected == dataset.to_table()

    # Insufficient number of rows

    def gen_data():
        yield pa.record_batch([pa.array(range(50))], ["f"])

    with pytest.raises(
        OSError, match="Stream ended before producing values for all rows in dataset"
    ):
        dataset.add_columns(
            gen_data(),
            reader_schema=pa.schema([pa.field("f", pa.int64())]),
        )

    # Too many rows

    def gen_data():
        yield pa.record_batch([pa.array(range(101))], ["f"])

    with pytest.raises(
        OSError, match="Stream produced more values than expected for dataset"
    ):
        dataset.add_columns(
            gen_data(),
            reader_schema=pa.schema([pa.field("f", pa.int64())]),
        )


def test_add_columns_from_file(tmp_path):
    tab = pa.table({"a": range(100), "b": range(100)})
    dataset = lance.write_dataset(tab, tmp_path / "dataset", max_rows_per_file=25)

    tbl_one = dataset.to_table(columns={"double_b": "b * 2"}, limit=50)
    with LanceFileWriter(tmp_path / "tbl_0") as writer:
        writer.write_batch(tbl_one)

    tbl_two = dataset.to_table(columns={"double_b": "b * 2"}, offset=50, limit=50)
    with LanceFileWriter(tmp_path / "tbl_1") as writer:
        writer.write_batch(tbl_two)

    def data_gen():
        for i in range(2):
            reader = LanceFileReader(str(tmp_path / f"tbl_{i}"))
            for batch in reader.read_all().to_batches():
                yield batch

    reader_schema = pa.schema([pa.field("double_b", pa.int64())])

    dataset.add_columns(data_gen(), reader_schema=reader_schema)

    expected = tab.append_column("double_b", pa.array([2 * x for x in range(100)]))
    assert expected == dataset.to_table()


@pytest.mark.parametrize("cache_kind", ["fragment", "batch"])
@pytest.mark.parametrize(
    "change",
    [
        "unchanged",
        "delete",
        "update",
        "schema",
        "projection",
        "batch_size",
        "output_schema",
        "dataset",
        "branch_recreated",
        "branch_unchanged",
        "missing_context",
        "malformed_context",
    ],
)
@pytest.mark.parametrize("stable_row_ids", [False, True])
def test_checkpoint_resume(tmp_path, monkeypatch, cache_kind, change, stable_row_ids):
    table = pa.table({"id": range(30), "value": [None, 1, 2] * 10})
    dataset = lance.write_dataset(
        table,
        tmp_path / "data",
        max_rows_per_file=10,
        data_storage_version="2.2",
        enable_stable_row_ids=stable_row_ids,
    )
    if change in ("branch_recreated", "branch_unchanged"):
        original = dataset
        dataset = original.create_branch("checkpoint")
    metadata_key = b"lance:udf_checkpoint_context"
    output_schema = pa.schema(
        [pa.field("double", pa.int64())],
        metadata={metadata_key: b"user value", b"b": b"2", b"a": b"1"},
    )
    fail_at = 20 if cache_kind == "fragment" else 4
    checkpoint = tmp_path / "checkpoint.sqlite"

    @lance.batch_udf(output_schema=output_schema, checkpoint_file=checkpoint)
    def interrupted(batch):
        if batch["id"][0].as_py() >= fail_at:
            raise RuntimeError("injected UDF failure")
        return pa.record_batch([pc.multiply(batch["value"], 2)], schema=output_schema)

    with pytest.raises(Exception, match="injected UDF failure"):
        dataset.add_columns(interrupted, read_columns=["id", "value"], batch_size=2)

    read_columns = ["id", "value"]
    batch_size = 2
    if change == "delete":
        dataset.delete("id < 3")
    elif change == "update":
        dataset.update({"value": "100"}, where="id = 5")
    elif change == "schema":
        dataset.add_columns({"z": "CAST(NULL AS BIGINT)"})
    elif change == "projection":
        read_columns.reverse()
    elif change == "batch_size":
        batch_size = 3
    elif change == "output_schema":
        output_schema = pa.schema([pa.field("another_column", pa.int64())])
    elif change == "dataset":
        dataset = lance.write_dataset(
            table,
            tmp_path / "other",
            max_rows_per_file=10,
            data_storage_version="2.2",
            enable_stable_row_ids=stable_row_ids,
        )
    elif change == "branch_recreated":
        original.branches.delete("checkpoint")
        dataset = original.create_branch("checkpoint")
    elif change in ("missing_context", "malformed_context"):
        # Model an older checkpoint or a store that did not preserve metadata.
        if cache_kind == "fragment":
            get_fragment = udf_module.BatchUDFCheckpoint.get_fragment

            def read_fragment(store, fragment_id):
                cached = get_fragment(store, fragment_id)
                if cached is None:
                    return None
                fragment = json.loads(cached)
                metadata = fragment.setdefault("metadata", {})
                metadata.pop(metadata_key.decode(), None)
                if change == "malformed_context":
                    metadata[metadata_key.decode()] = "invalid context"
                return json.dumps(fragment)

            monkeypatch.setattr(
                udf_module.BatchUDFCheckpoint, "get_fragment", read_fragment
            )
        else:
            get_batch = udf_module.BatchUDFCheckpoint.get_batch

            def read_batch(store, info):
                cached = get_batch(store, info)
                if cached is None:
                    return None
                metadata = dict(cached.schema.metadata or {})
                metadata.pop(metadata_key, None)
                if change == "malformed_context":
                    metadata[metadata_key] = b"invalid context"
                return cached.replace_schema_metadata(metadata)

            monkeypatch.setattr(udf_module.BatchUDFCheckpoint, "get_batch", read_batch)

    before = dataset.to_table()
    version = dataset.version
    calls = []

    @lance.batch_udf(output_schema=output_schema, checkpoint_file=checkpoint)
    def resumed(batch):
        calls.append(batch["id"][0].as_py())
        return pa.record_batch([pc.multiply(batch["value"], 2)], schema=output_schema)

    if change in ("unchanged", "branch_unchanged"):
        dataset.add_columns(resumed, read_columns=read_columns, batch_size=batch_size)
        assert dataset.to_table() == table.append_column(
            "double", pc.multiply(table["value"], 2)
        )
        assert min(calls) == fail_at
        assert all(
            not fragment.metadata.metadata for fragment in dataset.get_fragments()
        )
        for fragment in dataset.get_fragments():
            column_file = fragment.metadata.files[-1].path
            reader = LanceFileReader(str(Path(dataset.uri) / "data" / column_file))
            assert reader.metadata().schema.metadata[metadata_key] == b"user value"
    else:
        with pytest.raises(OSError, match="UDF checkpoint.*incompatible"):
            dataset.add_columns(
                resumed, read_columns=read_columns, batch_size=batch_size
            )
        assert dataset.version == version
        assert dataset.to_table() == before


def test_add_columns_udf_caching(tmp_path):
    tab = pa.table(
        {
            "a": range(100),
            "b": range(100),
        }
    )
    dataset = lance.write_dataset(tab, tmp_path, max_rows_per_file=20)

    @lance.batch_udf(checkpoint_file=tmp_path / "cache.sqlite")
    def double_a(batch):
        if batch["a"][0].as_py() >= 50:
            raise RuntimeError("I failed")
        return pa.record_batch([pc.multiply(batch["a"], pa.scalar(2))], ["a_times_2"])

    with pytest.raises(Exception):
        dataset.add_columns(double_a, read_columns=["a"])

    assert dataset.version == 1
    assert "cache.sqlite" in os.listdir(tmp_path)

    @lance.batch_udf(checkpoint_file=tmp_path / "cache.sqlite")
    def double_a(batch):
        # We should skip these batches if they are cached
        # (It can be zero due to schema inference looking at the first batch.)
        assert batch["a"][0].as_py() == 0 or batch["a"][0].as_py() >= 50
        return pa.record_batch([pc.multiply(batch["a"], pa.scalar(2))], ["a_times_2"])

    dataset.add_columns(double_a, read_columns=["a"])
    assert dataset.schema.names == ["a", "b", "a_times_2"]

    assert "cache.sqlite" not in os.listdir(tmp_path)


def test_add_columns_udf_with_checkpoint_is_reusable(tmp_path):
    schema = pa.schema([("a_times_2", pa.int64())])
    checkpoint = tmp_path / "cache.sqlite"

    @lance.batch_udf(output_schema=schema, checkpoint_file=checkpoint)
    def double_a(batch):
        if double_a.fail and batch["a"][0].as_py() >= 2:
            raise RuntimeError("I failed")
        return pa.record_batch([pc.multiply(batch["a"], pa.scalar(2))], schema=schema)

    double_a.fail = False
    source = pa.table({"a": range(4)})
    expected = pa.table({"a": range(4), "a_times_2": range(0, 8, 2)})
    # A successful call removes the checkpoint file, so each call starts anew.
    for name in ["first", "second"]:
        dataset = lance.write_dataset(source, tmp_path / name, max_rows_per_file=2)
        dataset.add_columns(double_a)
        assert dataset.to_table() == expected
        assert not checkpoint.exists()

    # The new checkpoint still saves the fragments of a call that fails.
    dataset = lance.write_dataset(source, tmp_path / "third", max_rows_per_file=2)
    double_a.fail = True
    with pytest.raises(Exception, match="I failed"):
        dataset.add_columns(double_a)
    assert double_a.cache.get_fragment(0) is not None
    double_a.fail = False
    dataset.add_columns(double_a)
    assert dataset.to_table() == expected

    # A table without fragments never opens the checkpoint.
    dataset = lance.write_dataset(source.slice(0, 0), tmp_path / "empty")
    dataset.add_columns(double_a)
    assert dataset.schema == expected.schema


@pytest.mark.parametrize("use_fragments", [False, True])
def test_add_columns_exprs(tmp_path, use_fragments):
    tab = pa.table({"a": range(100)})
    dataset = lance.write_dataset(tab, tmp_path)
    expected = pa.table({"a": range(100), "b": range(1, 101)})
    check_add_columns(dataset, expected, use_fragments, {"b": "a + 1"})


def test_add_many_columns(tmp_path: Path):
    table = pa.table([pa.array([1, 2, 3])], names=["0"])
    dataset = lance.write_dataset(table, tmp_path)
    dataset.add_columns(dict([(str(i), "0") for i in range(1, 1000)]))
    dataset = lance.dataset(tmp_path)
    assert dataset.to_table().num_rows == 3


def test_add_columns_udf_pandas_uses_output_schema(tmp_path):
    # The second batch holds only nulls and the third a null after a number.
    values = [1, 2, None, None, 5, None]
    dataset = lance.write_dataset(
        pa.table({"a": pa.array(values, pa.int64())}), tmp_path
    )
    schema = pa.schema(
        [
            pa.field("text", pa.string()),
            pa.field("number", pa.int32()),
            pa.field("items", pa.list_(pa.int64())),
        ]
    )

    @lance.batch_udf(output_schema=schema)
    def func(batch):
        rows = batch["a"].to_pylist()
        return pd.DataFrame(
            {
                "text": [None if v is None else f"v{v}" for v in rows],
                "number": [None if v is None else v * 2 for v in rows],
                "items": [None if v is None else [v] for v in rows],
            }
        )

    dataset.add_columns(func, batch_size=2)

    result = dataset.to_table(columns=["text", "number", "items"])
    assert result.schema == schema
    assert result.to_pydict() == {
        "text": ["v1", "v2", None, None, "v5", None],
        "number": [2, 4, None, None, 10, None],
        "items": [[1], [2], None, None, [5], None],
    }


@pytest.mark.parametrize(
    ("data_type", "values"),
    [
        pytest.param(pa.int64(), [1.5, 2.0], id="fraction"),
        pytest.param(pa.list_(pa.int64()), [[1.5], [2.5]], id="fraction_in_list"),
        pytest.param(pa.int8(), [1, 300], id="overflow"),
        pytest.param(
            pa.struct([("x", pa.int64())]), [{"x": 1}, {"x": 2, "y": 3}], id="field"
        ),
        pytest.param(
            pa.list_(pa.struct([("x", pa.int64())])),
            [[{"x": 1}], [{"x": 2, "y": 3}]],
            id="field_in_list",
        ),
    ],
)
def test_add_columns_udf_pandas_rejects_lossy_values(tmp_path, data_type, values):
    dataset = lance.write_dataset(pa.table({"a": [0, 1]}), tmp_path)

    @lance.batch_udf(output_schema=pa.schema([pa.field("b", data_type)]))
    def func(batch):
        return pd.DataFrame({"b": [values[i] for i in batch["a"].to_pylist()]})

    with pytest.raises(Exception):
        dataset.add_columns(func)
    assert lance.dataset(tmp_path).schema.names == ["a"]


def test_add_columns_udf_pandas_rejects_other_field_in_map(tmp_path):
    dataset = lance.write_dataset(pa.table({"a": [0, 1]}), tmp_path)
    point = pa.struct([("x", pa.int64())])
    returned = pa.map_(pa.string(), pa.struct([("x", pa.int64()), ("y", pa.int64())]))
    values = pa.array([[("p", {"x": 1, "y": 2})], [("q", {"x": 3, "y": 4})]], returned)

    @lance.batch_udf(
        output_schema=pa.schema([pa.field("b", pa.map_(pa.string(), point))])
    )
    def func(batch):
        column = values.take(batch["a"])
        return pd.DataFrame({"b": pd.Series(column, dtype=pd.ArrowDtype(returned))})

    with pytest.raises(Exception, match="does not match the expected schema"):
        dataset.add_columns(func)
    assert lance.dataset(tmp_path).schema.names == ["a"]


class _PointExtension(pa.ExtensionType):
    def __init__(self):
        storage = pa.struct([("x", pa.int64()), ("y", pa.int64())])
        super().__init__(storage, "lance.test.point")

    def __arrow_ext_serialize__(self):
        return b""

    @classmethod
    def __arrow_ext_deserialize__(cls, storage_type, serialized):
        return cls()


@pytest.mark.parametrize("in_list", [False, True])
def test_add_columns_udf_pandas_rejects_other_field_in_extension(tmp_path, in_list):
    dataset = lance.write_dataset(pa.table({"a": [0, 1]}), tmp_path)
    point = _PointExtension()
    values = pa.ExtensionArray.from_storage(
        point, pa.array([{"x": 1, "y": 2}, {"x": 3, "y": 4}], point.storage_type)
    )
    declared = pa.struct([("x", pa.int64())])
    if in_list:
        values = pa.ListArray.from_arrays(pa.array([0, 1, 2], pa.int32()), values)
        declared = pa.list_(declared)

    @lance.batch_udf(output_schema=pa.schema([pa.field("b", declared)]))
    def func(batch):
        column = values.take(batch["a"])
        return pd.DataFrame({"b": pd.Series(column, dtype=pd.ArrowDtype(column.type))})

    with pytest.raises(Exception, match="does not match the expected schema"):
        dataset.add_columns(func)
    assert lance.dataset(tmp_path).schema.names == ["a"]


# PyArrow 14 to 16 lack pa.opaque.
requires_opaque = pytest.mark.skipif(
    not hasattr(pa, "opaque"), reason="pa.opaque needs PyArrow 17 or later"
)


class _WrappedPointExtension(pa.ExtensionType):
    # An extension whose storage is another extension type.
    def __init__(self):
        storage = pa.opaque(
            pa.struct([("x", pa.int64()), ("y", pa.int64())]), "point", "test"
        )
        super().__init__(storage, "lance.test.wrapped_point")

    def __arrow_ext_serialize__(self):
        return b""

    @classmethod
    def __arrow_ext_deserialize__(cls, storage_type, serialized):
        return cls()


def _opaque_point_values():
    opaque = pa.opaque(
        pa.struct([("x", pa.int64()), ("y", pa.int64())]), "point", "test"
    )
    storage = pa.array([{"x": 1, "y": 2}, {"x": 3, "y": 4}], opaque.storage_type)
    return pa.ExtensionArray.from_storage(opaque, storage)


def _wrapped_point_values():
    wrapped = _WrappedPointExtension()
    return pa.ExtensionArray.from_storage(wrapped, _opaque_point_values())


@pytest.mark.parametrize("in_list", [False, True])
@pytest.mark.parametrize(
    "make_values",
    [
        pytest.param(_opaque_point_values, id="opaque", marks=requires_opaque),
        pytest.param(
            _wrapped_point_values, id="extension_storage", marks=requires_opaque
        ),
    ],
)
def test_add_columns_udf_pandas_rejects_other_field_in_nested_extension(
    tmp_path, in_list, make_values
):
    dataset = lance.write_dataset(pa.table({"a": [0, 1]}), tmp_path)
    values = make_values()
    declared = pa.struct([("x", pa.int64())])
    if in_list:
        values = pa.ListArray.from_arrays(pa.array([0, 1, 2], pa.int32()), values)
        declared = pa.list_(declared)

    @lance.batch_udf(output_schema=pa.schema([pa.field("b", declared)]))
    def func(batch):
        column = values.take(batch["a"])
        return pd.DataFrame({"b": pd.Series(column, dtype=pd.ArrowDtype(column.type))})

    with pytest.raises(Exception, match="does not match the expected schema"):
        dataset.add_columns(func)
    assert lance.dataset(tmp_path).schema.names == ["a"]


@requires_opaque
def test_add_columns_udf_pandas_rejects_other_field_for_opaque_target(tmp_path):
    dataset = lance.write_dataset(pa.table({"a": [0, 1]}), tmp_path)
    declared = pa.opaque(pa.struct([("x", pa.int64())]), "point", "test")

    @lance.batch_udf(output_schema=pa.schema([pa.field("b", declared)]))
    def func(batch):
        rows = [{"x": 1, "y": 2}, {"x": 3, "y": 4}]
        return pd.DataFrame({"b": [rows[i] for i in batch["a"].to_pylist()]})

    with pytest.raises(Exception, match="does not match the expected schema"):
        dataset.add_columns(func)
    assert lance.dataset(tmp_path).schema.names == ["a"]


@pytest.mark.parametrize("target", ["list", "large_list", "fixed_size_list"])
@pytest.mark.parametrize("dropped", ["value_field", "value"])
def test_add_columns_udf_pandas_rejects_map_to_list_field_loss(
    tmp_path, target, dropped
):
    dataset = lance.write_dataset(pa.table({"a": [0, 1]}), tmp_path)
    point = pa.struct([("x", pa.int64()), ("y", pa.int64())])
    returned = pa.map_(pa.string(), point)
    values = pa.array([[("p", {"x": 1, "y": 2})], [("q", {"x": 3, "y": 4})]], returned)
    if dropped == "value_field":
        entry = pa.struct(
            [("key", pa.string()), ("value", pa.struct([("x", pa.int64())]))]
        )
    else:
        entry = pa.struct([("key", pa.string())])
    declared = {
        "list": pa.list_(entry),
        "large_list": pa.large_list(entry),
        "fixed_size_list": pa.list_(entry, 1),
    }[target]

    @lance.batch_udf(output_schema=pa.schema([pa.field("b", declared)]))
    def func(batch):
        column = values.take(batch["a"])
        return pd.DataFrame({"b": pd.Series(column, dtype=pd.ArrowDtype(returned))})

    with pytest.raises(Exception, match="does not match the expected schema"):
        dataset.add_columns(func)
    assert lance.dataset(tmp_path).schema.names == ["a"]


@pytest.mark.parametrize("decorated", [False, True])
def test_add_columns_pandas_inferred_schema_rejects_new_field(tmp_path, decorated):
    # The schema is inferred from the first row, which lacks `y`.
    dataset = lance.write_dataset(pa.table({"a": [0, 1]}), tmp_path)

    def func(batch):
        rows = [{"x": 1}, {"x": 2, "y": 3}]
        return pd.DataFrame({"b": [rows[i] for i in batch["a"].to_pylist()]})

    with pytest.raises(Exception, match="does not match the expected schema"):
        dataset.add_columns(lance.batch_udf()(func) if decorated else func)
    assert lance.dataset(tmp_path).schema.names == ["a"]


def test_add_columns_udf_pandas_rejects_other_columns(tmp_path):
    dataset = lance.write_dataset(pa.table({"a": [1, 2]}), tmp_path)

    @lance.batch_udf(output_schema=pa.schema([pa.field("b", pa.int64())]))
    def func(batch):
        return pd.DataFrame({"b": [1, 2], "extra": [3, 4]})

    with pytest.raises(Exception, match="does not match the expected schema"):
        dataset.add_columns(func)
    assert dataset.schema.names == ["a"]


@pytest.mark.parametrize("use_fragments", [False, True])
def test_add_columns_callable(tmp_path: Path, use_fragments):
    table = pa.table({"a": range(100)})
    dataset = lance.write_dataset(table, tmp_path)

    def mapper(batch: pa.RecordBatch):
        plus_one = pc.add(batch["a"], 1)
        return pa.record_batch([plus_one], names=["b"])

    expected = pa.table({"a": range(100), "b": range(1, 101)})
    check_add_columns(dataset, expected, use_fragments, mapper)


@pytest.mark.parametrize("use_batch_udf", [False, True])
def test_add_columns_arrow_udf_without_pandas_dependency(
    tmp_path: Path, monkeypatch, use_batch_udf
):
    table = pa.table({"caption": ["a Shutterstock photo", "clean"]})
    dataset = lance.write_dataset(table, tmp_path)

    def mapper(batch: pa.RecordBatch) -> pa.RecordBatch:
        flags = pc.match_substring_regex(
            pc.utf8_lower(batch["caption"]), "shutterstock"
        )
        return pa.record_batch([flags], names=["wm"])

    if use_batch_udf:
        mapper = lance.batch_udf()(mapper)

    # CI has pandas installed, so simulate Lance's no-pandas lazy proxy state.
    # Without the guard, accessing pd.DataFrame raises ModuleNotFoundError.
    monkeypatch.setattr(dependencies, "_PANDAS_AVAILABLE", False)
    monkeypatch.setattr(
        udf_module,
        "pd",
        dependencies._LazyModule("pandas", module_available=False),
    )

    dataset.add_columns(mapper, read_columns=["caption"], batch_size=64)

    expected = table.append_column("wm", pa.array([True, False]))
    assert dataset.to_table() == expected


@pytest.mark.parametrize("operation", ["alter_columns", "merge", "drop_columns"])
def test_schema_commit_conflict_is_typed(tmp_path: Path, operation):
    ds = lance.write_dataset(
        pa.table({"id": range(8), "v": range(8)}), tmp_path, max_rows_per_file=4
    )
    stale = lance.dataset(tmp_path)
    if operation == "drop_columns":
        ds.add_columns({"extra": "id + 1"})
        run = partial(stale.drop_columns, ["v"])
    else:
        ds.delete("id = 1")
        if operation == "alter_columns":
            run = partial(stale.alter_columns, {"path": "v", "data_type": pa.int32()})
        else:
            run = partial(stale.merge, pa.table({"id": range(8), "m": range(8)}), "id")

    with pytest.raises(CommitConflictError) as exc_info:
        run()
    assert isinstance(exc_info.value, OSError)
    assert exc_info.value.retryable is True

    stale.checkout_latest()
    run()
    assert stale.version == ds.version + 1


def test_drop_missing_column_raises_value_error(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"id": range(2)}), tmp_path, max_rows_per_file=1)
    message = "^Column missing does not exist in the dataset$"
    with pytest.raises(ValueError, match=message):
        ds.drop_columns(["missing"])


def test_alter_missing_column_raises_os_error(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"id": range(2)}), tmp_path, max_rows_per_file=1)
    message = 'Invalid user input: Column "missing" does not exist in the dataset'
    with pytest.raises(OSError, match=message) as exc_info:
        ds.alter_columns({"path": "missing", "name": "new"})
    assert type(exc_info.value) is OSError


def test_query_after_merge(tmp_path):
    # https://github.com/lancedb/lance/issues/1905
    tab = pa.table(
        {
            "id": range(100),
            "vec": pa.FixedShapeTensorArray.from_numpy_ndarray(
                np.random.rand(100, 128).astype("float32")
            ),
        }
    )
    tab2 = pa.table(
        {
            "id": range(100),
            "data": range(100, 200),
        }
    )
    dataset = lance.write_dataset(tab, tmp_path)

    dataset.merge(tab2, left_on="id")

    dataset.to_table(
        nearest=dict(column="vec", k=10, q=np.random.rand(128).astype("float32"))
    )


def test_alter_columns(tmp_path: Path):
    schema = pa.schema(
        [
            pa.field("a", pa.int64(), nullable=False),
            pa.field("b", pa.string(), nullable=False),
        ]
    )
    tab = pa.table(
        {"a": pa.array([1, 2, 1024]), "b": pa.array(["a", "b", "c"])}, schema=schema
    )

    dataset = lance.write_dataset(tab, tmp_path)

    dataset.alter_columns(
        {"path": "a", "name": "x", "nullable": True},
        {"path": "b", "name": "y"},
    )

    expected_schema = pa.schema(
        [
            pa.field("x", pa.int64()),
            pa.field("y", pa.string(), nullable=False),
        ]
    )
    assert dataset.schema == expected_schema

    expected_tab = pa.table(
        {"x": pa.array([1, 2, 1024]), "y": pa.array(["a", "b", "c"])},
        schema=expected_schema,
    )
    assert dataset.to_table() == expected_tab

    dataset.alter_columns(
        {"path": "x", "data_type": pa.int32()},
        {"path": "y", "data_type": pa.large_string()},
    )
    expected_schema = pa.schema(
        [
            pa.field("x", pa.int32()),
            pa.field("y", pa.large_string(), nullable=False),
        ]
    )
    assert dataset.schema == expected_schema

    expected_tab = pa.table(
        {"x": pa.array([1, 2, 1024], type=pa.int32()), "y": pa.array(["a", "b", "c"])},
        schema=expected_schema,
    )
    assert dataset.to_table() == expected_tab
    with pytest.raises(Exception, match="Can't cast value 1024 to type Int8"):
        dataset.alter_columns({"path": "x", "data_type": pa.int8()})

    with pytest.raises(Exception, match='Cannot cast column "x" from Int32 to Utf8'):
        dataset.alter_columns({"path": "x", "data_type": pa.string()})

    with pytest.raises(Exception, match='Column "q" does not exist'):
        dataset.alter_columns({"path": "q", "name": "z"})

    with pytest.raises(ValueError, match="Unknown key: type"):
        dataset.alter_columns({"path": "x", "type": "string"})

    with pytest.raises(
        ValueError,
        match="At least one of name, nullable, or data_type must be specified",
    ):
        dataset.alter_columns({"path": "x"})


@pytest.mark.parametrize("data_storage_version", ["2.1", "2.2"])
@pytest.mark.parametrize("nested", [False, True])
def test_alter_columns_tightens_child_under_null_structs(
    tmp_path: Path, data_storage_version: str, nested: bool
):
    def struct_type(nullable):
        leaf = pa.struct(
            [pa.field("value", pa.int64(), nullable=nullable), ("label", pa.string())]
        )
        return pa.struct([("inner", leaf)]) if nested else leaf

    values = [{"value": 1, "label": "first"}, None, {"value": 3}]
    path = "value"
    if nested:
        values = [
            {"inner": values[0]},
            None,
            {"inner": values[2]},
            {"inner": None},
        ]
        path = "inner.value"

    source = pa.table({"profile": pa.array(values, type=struct_type(True))})
    target = pa.table({"renamed": pa.array(values, type=struct_type(False))})
    dataset = lance.write_dataset(
        source,
        tmp_path / "alter",
        data_storage_version=data_storage_version,
        max_rows_per_file=1,
    )

    dataset.alter_columns(
        {"path": "profile", "name": "renamed"},
        {"path": f"profile.{path}", "nullable": False},
    )
    dataset = lance.dataset(tmp_path / "alter")
    assert dataset.version == 2
    assert dataset.schema == target.schema
    assert dataset.to_table() == target
    assert dataset.take([2, 1, 0]) == target.take([2, 1, 0])
    flat = dataset.to_table(columns=[f"renamed.{path}"])
    assert flat.column(0).to_pylist() == [1, None, 3] + ([None] if nested else [])
    assert flat.schema.field(0).nullable

    # The tightened schema should read and accept the same data as a direct write.
    direct = lance.write_dataset(
        target, tmp_path / "direct", data_storage_version=data_storage_version
    )
    assert dataset.to_table() == direct.to_table()
    dataset.insert(target)
    assert dataset.to_table() == pa.concat_tables([target, target])


@pytest.mark.parametrize(
    ("deleted_id", "expected_error"),
    [
        (None, r'Column "profile.value" contains NULL values'),
        (1, "deleted rows still store NULL values"),
    ],
)
def test_alter_columns_rejects_unmasked_nulls(
    tmp_path: Path, deleted_id, expected_error
):
    table = pa.table(
        {
            "id": [0, 1, 2],
            "profile": pa.array(
                [None, {"value": None}, {"value": 3}],
                type=pa.struct([("value", pa.int64())]),
            ),
        }
    )
    dataset = lance.write_dataset(table, tmp_path)
    if deleted_id is not None:
        dataset.delete(f"id = {deleted_id}")
    version = dataset.version

    with pytest.raises(OSError, match=expected_error):
        dataset.alter_columns({"path": "profile.value", "nullable": False})
    assert dataset.version == version
    assert dataset.schema == table.schema


@pytest.mark.parametrize("masked_in_base", [False, True])
def test_alter_columns_checks_unmasked_nulls_beneath_overlay(
    tmp_path: Path, enable_unstable_data_overlay_files, masked_in_base: bool
):
    profile_type = pa.struct([("value", pa.int64())])
    table = pa.table(
        {
            "profile": pa.array(
                [None, None if masked_in_base else {"value": None}, {"value": 3}],
                type=profile_type,
            )
        }
    )
    dataset = lance.write_dataset(table, tmp_path)
    fragment = dataset.get_fragment(0)
    addr = fragment.to_table(with_row_address=True)["_rowaddr"].slice(1, 1)
    with fragment.write_overlay(["profile"]) as writer:
        writer.write_batch(
            pa.table(
                {
                    "_rowaddr": addr,
                    "profile": pa.array([{"value": 2}], type=profile_type),
                }
            )
        )
        group = writer.finish()
    dataset = LanceDataset.commit(
        dataset, lance.LanceOperation.DataOverlay([group]), read_version=dataset.version
    )

    version = dataset.version
    alteration = {"path": "profile.value", "nullable": False}
    if masked_in_base:
        dataset.alter_columns(alteration)
        assert dataset.version == version + 1
        assert dataset.to_table()["profile"].to_pylist() == [
            None,
            {"value": 2},
            {"value": 3},
        ]
    else:
        with pytest.raises(OSError, match="data overlays hide NULL values"):
            dataset.alter_columns(alteration)
        assert dataset.version == version


def test_alter_columns_tightens_parent_and_child_atomically(tmp_path: Path):
    table = pa.table(
        {
            "profile": pa.array(
                [{"value": 1}, None], type=pa.struct([("value", pa.int64())])
            )
        }
    )
    dataset = lance.write_dataset(table, tmp_path)
    with pytest.raises(OSError, match=r'Column "profile" contains NULL values'):
        dataset.alter_columns(
            {"path": "profile.value", "nullable": False},
            {"path": "profile", "nullable": False},
        )
    assert dataset.version == 1
    assert dataset.to_table() == table


@pytest.mark.parametrize(
    ("values", "data_type"),
    [
        pytest.param(pa.array([1.5, 1e300]), pa.float32(), id="float_overflow"),
        pytest.param(
            pa.array([1_000_000_001_500_000_000], pa.timestamp("ns")),
            pa.timestamp("s"),
            id="timestamp_unit",
        ),
        pytest.param(
            pa.array([1_000_000_001_500_000_000], pa.timestamp("ns")),
            pa.date32(),
            id="timestamp_to_date",
        ),
        pytest.param(
            pa.array([Decimal("1.25"), Decimal("2.50")], pa.decimal128(10, 2)),
            pa.decimal128(10, 0),
            id="decimal_scale",
        ),
    ],
)
def test_alter_columns_rejects_lossy_cast(tmp_path: Path, values, data_type):
    dataset = lance.write_dataset(pa.table({"x": values}), tmp_path)

    with pytest.raises(OSError, match="cannot be represented in the new type"):
        dataset.alter_columns({"path": "x", "data_type": data_type})

    dataset = lance.dataset(tmp_path)
    assert dataset.version == 1
    assert dataset.to_table()["x"].combine_chunks() == values


@pytest.mark.parametrize(
    ("values", "data_type"),
    [
        pytest.param(pa.array([1.5, 0.1, None]), pa.float32(), id="float_precision"),
        pytest.param(
            pa.array([1_000_000_001_000_000_000, None], pa.timestamp("ns")),
            pa.timestamp("s"),
            id="whole_seconds",
        ),
        pytest.param(
            pa.array([86_400_000_000_000], pa.timestamp("ns")),
            pa.date32(),
            id="midnight_to_date",
        ),
        pytest.param(
            pa.array([Decimal("1.00"), None], pa.decimal128(10, 2)),
            pa.decimal128(10, 0),
            id="whole_decimal",
        ),
    ],
)
def test_alter_columns_representable_downcast(tmp_path: Path, values, data_type):
    dataset = lance.write_dataset(pa.table({"x": values}), tmp_path)

    dataset.alter_columns({"path": "x", "data_type": data_type})

    expected = values.cast(data_type, safe=False)
    assert dataset.to_table()["x"].combine_chunks() == expected


def test_alter_columns_map_children(tmp_path: Path):
    ms_t = pa.map_(pa.string(), pa.struct([("k", pa.int32()), ("v", pa.string())]))
    mk_k = pa.field("key", pa.struct([("a", pa.int32()), ("b", pa.string())]), False)
    mk_t = pa.map_(mk_k, pa.field("value", pa.int32()))
    lsm_t = pa.list_(pa.struct([("a", pa.int32()), ("m", ms_t)]))
    tbl = pa.table(
        {
            "id": pa.array([0, 1], pa.int64()),
            "mf": pa.array(
                [[("a", 1.5)], [("b", 1e100)]], pa.map_(pa.string(), pa.float64())
            ),
            "m_sv": pa.array([[("a", 1)], []], pa.map_(pa.string(), pa.int32())),
            "m_ik": pa.array([[(1, "a")], None], pa.map_(pa.int32(), pa.string())),
            "ms": pa.array([[("a", {"k": 1, "v": "x"})], []], ms_t),
            "mk": pa.array([[({"a": 1, "b": "x"}, 10)], []], mk_t),
            "lsm": pa.array([[{"a": 7, "m": [("a", {"k": 1, "v": "x"})]}], []], lsm_t),
        }
    )
    ds = lance.write_dataset(
        tbl, tmp_path, data_storage_version="2.2", max_rows_per_file=1
    )
    k_alt = {"path": "mf.entries.key", "data_type": pa.large_string()}
    v_alt = {"path": "mf.entries.value", "data_type": pa.float32()}
    for alts in [[k_alt, v_alt], [v_alt]]:
        with pytest.raises(OSError, match="cannot be represented in the new type"):
            ds.alter_columns(*alts)
        assert lance.dataset(tmp_path).version == 1
        assert lance.dataset(tmp_path).to_table().equals(tbl)

    ds.alter_columns(
        {"path": "ms.entries.key", "data_type": pa.large_string()},
        {"path": "ms.entries.value.k", "data_type": pa.int64()},
        {"path": "mk.entries.key.a", "data_type": pa.int64()},
        {"path": "mk.entries.value", "data_type": pa.int64()},
        {"path": "m_sv.entries.value", "data_type": pa.int64()},
        {"path": "m_ik.entries.key", "data_type": pa.int64()},
        {"path": "lsm.item.m.entries.value.k", "data_type": pa.int64()},
    )
    reopened = lance.dataset(tmp_path)
    reopened.validate()
    out = reopened.to_table()
    assert out.to_pydict() == tbl.to_pydict()
    assert reopened.take([0])["ms"].to_pylist() == [[("a", {"k": 1, "v": "x"})]]
    sql_b = reopened.sql("SELECT id, ms FROM dataset ORDER BY id").build()
    assert (
        pa.Table.from_batches(sql_b.to_batch_records())["ms"].to_pylist()
        == out["ms"].to_pylist()
    )
    s = out.schema
    assert (
        s.field("ms").type.key_type,
        s.field("ms").type.item_type.field("k").type,
        s.field("mk").type.key_type.field("a").type,
        s.field("mk").type.item_type,
        s.field("m_sv").type.item_type,
        s.field("m_ik").type.key_type,
        s.field("lsm").type.value_type.field("m").type.item_type.field("k").type,
    ) == (pa.large_string(),) + (pa.int64(),) * 6
    reopened.optimize.compact_files()
    assert lance.dataset(tmp_path).to_table().equals(out)


def _add_list_child(dataset, source, new_child, batch_size=None):
    if source == "reader":
        reader = pa.table({"s": new_child}).to_reader()
        dataset.add_columns(reader, batch_size=batch_size)
        return

    @lance.batch_udf(output_schema=pa.schema([pa.field("s", new_child.type)]))
    def child(batch):
        return pa.record_batch([new_child.take(batch["id"])], ["s"])

    if source == "udf":
        dataset.add_columns(child, batch_size=batch_size)
    else:
        fragment = dataset.get_fragments()[0]
        merged, schema = fragment.merge_columns(child, batch_size=batch_size)
        operation = lance.LanceOperation.Merge([merged], schema)
        lance.LanceDataset.commit(dataset.uri, operation, read_version=dataset.version)


# A batch of one row has the stored null list on its own. A read merges such a
# batch whatever the new list holds, so the answer must not depend on the batches.
@pytest.mark.parametrize("batch_size", [None, 1, 2])
@pytest.mark.parametrize("source", ["reader", "udf", "fragments"])
@pytest.mark.parametrize(
    "new_lists",
    [
        pytest.param([[{"z": 1}], [{"z": 2}, {"z": 9}], None, []], id="one_longer"),
        pytest.param([[{"z": 1}, {"z": 9}], [], None, []], id="shifted"),
        pytest.param([[{"z": 1}], [{"z": 2}], [{"z": 9}], []], id="stored_null"),
    ],
)
def test_add_columns_rejects_list_child_with_other_lengths(
    tmp_path, source, new_lists, batch_size
):
    stored = pa.table({"id": [0, 1, 2, 3], "s": [[{"p": 1}], [{"p": 2}], None, []]})
    dataset = lance.write_dataset(stored, tmp_path)
    data_files = sorted(os.listdir(tmp_path / "data"))
    new_child = pa.array(new_lists, pa.list_(pa.struct([("z", pa.int64())])))

    with pytest.raises(
        (OSError, ValueError),
        match="column `s` do not line up with the lists stored in fragment 0",
    ):
        _add_list_child(dataset, source, new_child, batch_size)

    # Nothing was committed, the rejected file is gone and the table still reads.
    dataset = lance.dataset(tmp_path)
    assert dataset.version == 1
    assert sorted(os.listdir(tmp_path / "data")) == data_files
    assert dataset.to_table() == stored


# One side has only null lists. A read fills its fields with nulls in the items of
# the other side, which it cannot do for a required field.
@pytest.mark.parametrize("batch_size", [None, 1])
@pytest.mark.parametrize("source", ["reader", "udf", "fragments"])
@pytest.mark.parametrize("required", [True, False])
@pytest.mark.parametrize("null_side", ["stored", "new"])
def test_add_columns_list_child_beside_null_lists(
    tmp_path, null_side, required, source, batch_size
):
    def lists(name, side):
        nullable = not (required and side == null_side)
        child = pa.struct([pa.field(name, pa.int64(), nullable=nullable)])
        values = [None, None] if side == null_side else [None, [{name: 1}]]
        return pa.array(values, pa.list_(child))

    stored = pa.table({"id": [0, 1], "s": lists("p", "stored")})
    dataset = lance.write_dataset(stored, tmp_path)
    data_files = sorted(os.listdir(tmp_path / "data"))
    new_child = lists("z", "new")

    if not required:
        _add_list_child(dataset, source, new_child, batch_size)
        item = {"p": None, "z": 1} if null_side == "stored" else {"p": 1, "z": None}
        merged = lance.dataset(tmp_path).to_table()["s"].to_pylist()
        assert merged == [None, [item]]
        return

    with pytest.raises((OSError, ValueError), match="do not line up with the lists"):
        _add_list_child(dataset, source, new_child, batch_size)
    dataset = lance.dataset(tmp_path)
    assert dataset.version == 1
    assert sorted(os.listdir(tmp_path / "data")) == data_files
    assert dataset.to_table() == stored


@pytest.mark.parametrize("source", ["reader", "udf"])
def test_add_columns_rejects_list_child_in_a_later_fragment(tmp_path, source):
    lists = [[{"p": 1}], [{"p": 2}], [{"p": 3}], [{"p": 4}]]
    stored = pa.table({"id": [0, 1, 2, 3], "s": lists})
    dataset = lance.write_dataset(stored, tmp_path, max_rows_per_file=2)
    assert len(dataset.get_fragments()) == 2
    data_files = sorted(os.listdir(tmp_path / "data"))
    # The new lists line up in the first fragment and not in the second.
    new_lists = [[{"z": 1}], [{"z": 2}], [{"z": 3}], [{"z": 4}, {"z": 9}]]
    child_type = pa.list_(pa.struct([("z", pa.int64())]))
    new_child = pa.array(new_lists, child_type)

    @lance.batch_udf(output_schema=pa.schema([pa.field("s", child_type)]))
    def child(batch):
        return pa.record_batch([new_child.take(batch["id"])], ["s"])

    with pytest.raises(
        OSError,
        match="column `s` do not line up with the lists stored in fragment 1",
    ):
        if source == "reader":
            dataset.add_columns(pa.table({"s": new_child}).to_reader())
        else:
            dataset.add_columns(child)

    # Nothing was committed, and the file written for the first fragment is gone too.
    dataset = lance.dataset(tmp_path)
    assert dataset.version == 1
    assert sorted(os.listdir(tmp_path / "data")) == data_files
    assert dataset.to_table() == stored


@pytest.mark.parametrize("source", ["reader", "udf", "fragments"])
def test_add_columns_list_child_with_matching_lengths(tmp_path, source):
    stored = pa.table({"id": [0, 1, 2, 3], "s": [[{"p": 1}], [{"p": 2}], None, []]})
    dataset = lance.write_dataset(stored, tmp_path)
    # A null list and an empty list line up with each other.
    new_lists = [[{"z": 1}], [{"z": 2}], [], None]
    new_child = pa.array(new_lists, pa.list_(pa.struct([("z", pa.int64())])))

    _add_list_child(dataset, source, new_child)

    merged = lance.dataset(tmp_path).to_table()["s"].to_pylist()
    assert merged == [[{"p": 1, "z": 1}], [{"p": 2, "z": 2}], [], []]


def test_add_columns_list_child_that_is_not_nullable(tmp_path):
    stored = pa.table({"id": [0, 1, 2, 3], "s": [[{"p": 1}], [{"p": 2}], None, []]})
    dataset = lance.write_dataset(stored, tmp_path)
    required = pa.struct([pa.field("z", pa.int64(), nullable=False)])
    new_child = pa.array([[{"z": 1}], [{"z": 2}], None, []], pa.list_(required))

    _add_list_child(dataset, "reader", new_child)

    merged = lance.dataset(tmp_path).to_table()["s"].to_pylist()
    assert merged == [[{"p": 1, "z": 1}], [{"p": 2, "z": 2}], None, []]


@pytest.mark.parametrize("batch_size", [None, 1])
def test_add_columns_sql_list_child(tmp_path, batch_size):
    stored_type = pa.list_(pa.struct([("p", pa.int64())]))
    stored = pa.table({"id": [0, 1], "s": pa.array([[{"p": 1}], None], stored_type)})
    dataset = lance.write_dataset(stored, tmp_path)
    one_struct = "make_array(named_struct('z', id))"

    # The expression gives a list of one struct where the stored list is null.
    with pytest.raises(
        (OSError, ValueError),
        match="column `s` do not line up with the lists stored in fragment 0",
    ):
        dataset.add_columns({"s": one_struct}, batch_size=batch_size)
    assert lance.dataset(tmp_path).version == 1

    lined_up = f"CASE WHEN id = 1 THEN NULL ELSE {one_struct} END"
    dataset.add_columns({"s": lined_up}, batch_size=batch_size)
    merged = lance.dataset(tmp_path).to_table()["s"].to_pylist()
    assert merged == [[{"p": 1, "z": 0}], None]


def test_add_columns_list_child_from_sliced_batches(tmp_path):
    stored = pa.table({"id": [0, 1, 2, 3], "s": [[{"p": 1}], [{"p": 2}], None, []]})
    dataset = lance.write_dataset(stored, tmp_path)
    # The four lists sit in the middle of a longer array and arrive in three batches.
    child_type = pa.list_(pa.struct([("z", pa.int64())]))
    padded = [[{"z": 0}, {"z": 0}], [{"z": 1}], [{"z": 2}], None, [], [{"z": 0}]]
    new_child = pa.array(padded, child_type).slice(1, 4)
    schema = pa.schema([pa.field("s", child_type)])
    batches = [
        pa.record_batch([new_child.slice(offset, length)], schema=schema)
        for offset, length in [(0, 1), (1, 2), (3, 1)]
    ]

    dataset.add_columns(pa.RecordBatchReader.from_batches(schema, batches))

    merged = lance.dataset(tmp_path).to_table()["s"].to_pylist()
    assert merged == [[{"p": 1, "z": 1}], [{"p": 2, "z": 2}], None, []]


@pytest.mark.parametrize("batch_size", [None, 1])
def test_add_columns_checks_every_file_of_the_list(tmp_path, batch_size):
    stored_type = pa.list_(pa.struct([("p", pa.int64())]))
    stored = pa.table({"id": [0, 1], "s": pa.array([None, None], stored_type)})
    dataset = lance.write_dataset(stored, tmp_path)

    def child(name, lists):
        return pa.array(lists, pa.list_(pa.struct([(name, pa.int64())])))

    # Null lists line up with anything, so the first child sets the lengths.
    first = child("q", [[{"q": 1}], [{"q": 2}]])
    _add_list_child(dataset, "reader", first, batch_size)
    with_q = [[{"p": None, "q": 1}], [{"p": None, "q": 2}]]
    dataset = lance.dataset(tmp_path)
    assert dataset.to_table()["s"].to_pylist() == with_q

    # The next child has to line up with `q`, which is in the second data file.
    with pytest.raises(OSError, match="column `s` do not line up with the lists"):
        longer = child("z", [[{"z": 1}], [{"z": 2}, {"z": 9}]])
        _add_list_child(dataset, "reader", longer, batch_size)

    dataset = lance.dataset(tmp_path)
    assert dataset.version == 2
    assert dataset.to_table()["s"].to_pylist() == with_q


@pytest.mark.parametrize("batch_size", [None, 1])
def test_add_columns_list_child_counts_deleted_rows(tmp_path, batch_size):
    # The stored list is null in the one row that is left. The deleted rows still
    # hold lists, and a compaction merges them with the new file.
    lists = [[{"p": 1}, {"p": 2}], None, [{"p": 3}], [{"p": 4}]]
    dataset = lance.write_dataset(pa.table({"id": [0, 1, 2, 3], "s": lists}), tmp_path)
    dataset.delete("id != 1")
    child_type = pa.list_(pa.struct([("z", pa.int64())]))

    with pytest.raises(OSError, match="column `s` do not line up with the lists"):
        _add_list_child(
            dataset, "reader", pa.array([[{"z": 9}]], child_type), batch_size
        )
    dataset = lance.dataset(tmp_path)
    assert dataset.version == 2

    # A null list lines up, and the table can be scanned and compacted afterwards.
    _add_list_child(dataset, "reader", pa.array([None], child_type), batch_size)
    dataset = lance.dataset(tmp_path)
    assert dataset.to_table(filter="id = 1")["s"].to_pylist() == [None]
    dataset.optimize.compact_files()
    assert lance.dataset(tmp_path).to_table()["s"].to_pylist() == [None]


@pytest.mark.parametrize(
    "rows, deleted",
    [
        pytest.param(150, "id in (3, 140)", id="two_rows"),
        pytest.param(1000, "id % 2 = 1", id="every_other_row"),
    ],
)
def test_add_columns_list_child_of_a_full_dictionary_beside_deleted_rows(
    tmp_path, rows, deleted
):
    # Below a list, Arrow cannot filter a dictionary that has more values than
    # its keys can count. The check has to leave the deleted rows where they are.
    stored = pa.array([[{"p": row}] for row in range(rows)])
    table = pa.table({"id": list(range(rows)), "s": stored})
    dataset = lance.write_dataset(table, tmp_path)
    dataset.delete(deleted)
    live = dataset.to_table(columns=["id"])["id"].to_pylist()

    keys = pa.array([row % 100 for row in live], pa.int8())
    words = pa.array([f"v{word}" for word in range(130)])
    values = pa.DictionaryArray.from_arrays(keys, words)
    items = pa.StructArray.from_arrays([values], ["z"])
    offsets = pa.array(range(len(live) + 1), pa.int32())
    _add_list_child(dataset, "reader", pa.ListArray.from_arrays(offsets, items))

    dataset = lance.dataset(tmp_path)
    assert dataset.version == 3
    expected = [[{"p": row, "z": f"v{row % 100}"}] for row in live]
    assert dataset.to_table()["s"].to_pylist() == expected


@pytest.mark.parametrize(
    "new_lists",
    [
        pytest.param([[[{"z": 1}, {"z": 9}], [{"z": 2}]], [[{"z": 3}]]], id="inner"),
        pytest.param([[[{"z": 1}]], [[{"z": 2}], [{"z": 3}]]], id="outer"),
    ],
)
def test_add_columns_rejects_nested_list_child_with_other_lengths(tmp_path, new_lists):
    def nested(name):
        return pa.list_(pa.list_(pa.struct([(name, pa.int64())])))

    stored_lists = [[[{"p": 1}], [{"p": 2}]], [[{"p": 3}]]]
    stored = pa.table({"id": [0, 1], "s": pa.array(stored_lists, nested("p"))})
    dataset = lance.write_dataset(stored, tmp_path)

    with pytest.raises(OSError, match="column `s` do not line up with the lists"):
        _add_list_child(dataset, "reader", pa.array(new_lists, nested("z")))

    dataset = lance.dataset(tmp_path)
    assert dataset.version == 1
    assert dataset.to_table() == stored


@pytest.mark.parametrize("container", ["large_list", "in_struct"])
def test_add_columns_rejects_list_child_in_another_container(tmp_path, container):
    def column(name, lists):
        item = pa.struct([(name, pa.int64())])
        if container == "large_list":
            return pa.array(lists, pa.large_list(item))
        # The list is a field of a struct column.
        in_struct = pa.struct([("l", pa.list_(item))])
        return pa.array([{"l": row} for row in lists], in_struct)

    stored = pa.table({"id": [0, 1], "s": column("p", [[{"p": 1}], [{"p": 2}]])})
    dataset = lance.write_dataset(stored, tmp_path)

    with pytest.raises(OSError, match="column `s` do not line up with the lists"):
        longer = column("z", [[{"z": 1}], [{"z": 2}, {"z": 9}]])
        _add_list_child(dataset, "reader", longer)

    dataset = lance.dataset(tmp_path)
    assert dataset.version == 1
    assert dataset.to_table() == stored

    _add_list_child(dataset, "reader", column("z", [[{"z": 1}], [{"z": 2}]]))

    merged = [[{"p": 1, "z": 1}], [{"p": 2, "z": 2}]]
    if container == "in_struct":
        merged = [{"l": row} for row in merged]
    assert lance.dataset(tmp_path).to_table()["s"].to_pylist() == merged


@pytest.mark.parametrize(
    "child, value, read_back",
    [
        pytest.param(
            pa.field(
                "z",
                pa.struct([("data", pa.large_binary()), ("uri", pa.utf8())]),
                metadata={"ARROW:extension:name": "lance.blob.v2"},
            ),
            {"data": b"xyz", "uri": None},
            3,
            id="blob_v2",
        ),
        pytest.param(
            pa.field("z", pa.large_binary(), metadata={"lance-encoding:blob": "true"}),
            b"xyz",
            3,
            id="legacy_blob",
        ),
        pytest.param(
            pa.field("z", pa.utf8(), metadata={"ARROW:extension:name": "arrow.json"}),
            '{"a":1}',
            '{"a":1}',
            id="json",
        ),
        pytest.param(
            pa.field("z", pa.dictionary(pa.int8(), pa.utf8())),
            "abc",
            "abc",
            id="dictionary",
        ),
        pytest.param(pa.field("z", pa.string_view()), "abc", "abc", id="string_view"),
        pytest.param(
            pa.field("z", pa.list_(pa.float32(), 2)),
            [1.0, 2.0],
            [1.0, 2.0],
            id="fixed_size_list",
        ),
        pytest.param(
            pa.field(
                "z",
                pa.struct([("a", pa.int64()), ("b", pa.int32())]),
                metadata={"lance-encoding:packed": "true"},
            ),
            {"a": 1, "b": 2},
            {"a": 1, "b": 2},
            id="packed_struct",
        ),
        pytest.param(
            pa.field("z", pa.map_(pa.utf8(), pa.int64())),
            [("k", 1)],
            [("k", 1)],
            id="map",
        ),
    ],
)
def test_add_columns_list_child_kept_in_another_form(tmp_path, child, value, read_back):
    # These children are stored or read in another form than they are written in.
    # The check has to read them the way a scan does, or it would refuse them all.
    stored = pa.table({"id": [0, 1, 2, 3], "s": [[{"p": 1}], [{"p": 2}], None, []]})
    dataset = lance.write_dataset(stored, tmp_path)
    child_type = pa.list_(pa.struct([child]))
    item = {"z": value}

    with pytest.raises(OSError, match="column `s` do not line up with the lists"):
        longer = pa.array([[item], [item, item], None, []], child_type)
        _add_list_child(dataset, "reader", longer)
    assert lance.dataset(tmp_path).version == 1

    _add_list_child(dataset, "reader", pa.array([[item], [item], None, []], child_type))

    def seen(item):
        # A blob reads back as its description.
        z = item["z"]
        return item["p"], z["size"] if isinstance(z, dict) and "size" in z else z

    def rows(table):
        lists = table.sort_by("id")["s"].to_pylist()
        return [row and [seen(item) for item in row] for row in lists]

    merged = [[(1, read_back)], [(2, read_back)], None, []]
    dataset = lance.dataset(tmp_path)
    assert rows(dataset.to_table()) == merged

    # The merged column reads the same through a filter, and after a compaction
    # that rewrites the two data files into one.
    assert rows(dataset.to_table(filter="id > 0")) == merged[1:]
    dataset.delete("id = 0")
    dataset.optimize.compact_files()
    (fragment,) = dataset.get_fragments()
    assert len(fragment.data_files()) == 1
    assert rows(dataset.to_table()) == merged[1:]


def _structs(name, values, required=False):
    field = pa.field(name, pa.int64(), nullable=not required)
    rows = [None if value is None else {name: value} for value in values]
    return pa.array(rows, pa.struct([field]))


# A struct is stored in each file that has a child of it, with its own nulls. A read
# shows the row if one of them does, and a required child of the other has no value.
@pytest.mark.parametrize("batch_size", [None, 1])
@pytest.mark.parametrize("source", ["reader", "udf", "fragments"])
@pytest.mark.parametrize("null_side", ["stored", "new"])
def test_add_columns_rejects_struct_child_that_hides_a_required_field(
    tmp_path, null_side, source, batch_size
):
    stored_is_null = null_side == "stored"
    p = [1, None, 3] if stored_is_null else [1, 2, 3]
    z = [1, 2, 3] if stored_is_null else [1, None, 3]
    column = _structs("p", p, required=stored_is_null)
    stored = pa.table({"id": [0, 1, 2], "s": column})
    dataset = lance.write_dataset(stored, tmp_path)
    data_files = sorted(os.listdir(tmp_path / "data"))
    new_child = _structs("z", z, required=not stored_is_null)

    field = "s.p" if stored_is_null else "s.z"
    message = (
        rf"the {null_side} struct `s` is null in row 1 of fragment 0 .* "
        rf"the {null_side} field `{field}` is not nullable"
    )
    error = ValueError if source == "fragments" else OSError
    with pytest.raises(error, match=message):
        _add_list_child(dataset, source, new_child, batch_size)

    # Nothing was committed, the rejected file is gone and the table still reads.
    dataset = lance.dataset(tmp_path)
    assert dataset.version == 1
    assert sorted(os.listdir(tmp_path / "data")) == data_files
    assert dataset.to_table() == stored


@pytest.mark.parametrize("way_out", ["null_in_the_same_rows", "nullable_field"])
def test_add_columns_sql_struct_child_beside_a_null_struct(tmp_path, way_out):
    stored = pa.table({"id": [0, 1], "s": _structs("p", [1, None], required=True)})
    dataset = lance.write_dataset(stored, tmp_path)
    child = "named_struct('z', id)"
    with pytest.raises(OSError, match="make `s.p` nullable first"):
        dataset.add_columns({"s": child})
    assert lance.dataset(tmp_path).version == 1

    if way_out == "nullable_field":
        dataset.alter_columns({"path": "s.p", "nullable": True})
        expected = [{"p": 1, "z": 0}, {"p": None, "z": 1}]
    else:
        child = f"CASE WHEN s IS NULL THEN NULL ELSE {child} END"
        expected = [{"p": 1, "z": 0}, None]
    dataset.add_columns({"s": child})

    dataset = lance.dataset(tmp_path)
    assert dataset.to_table()["s"].to_pylist() == expected
    dataset.optimize.compact_files()
    assert lance.dataset(tmp_path).to_table()["s"].to_pylist() == expected


@pytest.mark.parametrize("container", ["list", "large_list", "fixed_size_list"])
def test_add_columns_struct_child_beside_a_null_item(tmp_path, container):
    def column(structs):
        if container == "fixed_size_list":
            return pa.FixedSizeListArray.from_arrays(structs, 2)
        if container == "large_list":
            offsets = pa.array([0, 2, 4], pa.int64())
            return pa.LargeListArray.from_arrays(offsets, structs)
        return pa.ListArray.from_arrays(pa.array([0, 2, 4], pa.int32()), structs)

    items = _structs("p", [1, 2, None, 4], required=True)
    dataset = lance.write_dataset(pa.table({"s": column(items)}), tmp_path)
    message = (
        r"`s.item` is null in row 1 of fragment 0 .* make `s.item.p` nullable first"
    )
    with pytest.raises(OSError, match=message):
        _add_list_child(dataset, "reader", column(_structs("z", [1, 2, 3, 4])))
    assert lance.dataset(tmp_path).version == 1

    # The path in the message can be passed on as it is.
    dataset.alter_columns({"path": "s.item.p", "nullable": True})
    _add_list_child(dataset, "reader", column(_structs("z", [1, 2, 3, 4])))
    merged = lance.dataset(tmp_path).to_table()["s"].to_pylist()
    assert merged[1] == [{"p": None, "z": 3}, {"p": 4, "z": 4}]


def test_add_columns_beside_a_required_struct_in_both_files(tmp_path):
    # `s` is null in row 0. The new file has the required `sub` too, with a value.
    def required(name, data_type):
        return pa.field(name, data_type, nullable=False)

    int32 = pa.int32()
    x, y = pa.struct([("x", int32)]), pa.struct([("y", int32)])
    old = pa.struct([("a", int32), required("sub", x)])
    new = pa.struct([required("sub", y), required("z", int32)])
    stored = pa.array([None, {"a": 6, "sub": {"x": 2}}], old)
    added = pa.array([{"sub": {"y": i}, "z": i + 10} for i in range(2)], new)
    dataset = lance.write_dataset(
        pa.table({"s": stored}), tmp_path, data_storage_version="2.2"
    )

    _add_list_child(dataset, "reader", added)

    table = lance.dataset(tmp_path).to_table()
    table.validate(full=True)
    assert table["s"].to_pylist() == [
        {"a": None, "sub": {"x": None, "y": 0}, "z": 10},
        {"a": 6, "sub": {"x": 2, "y": 1}, "z": 11},
    ]


def test_add_columns_names_the_physical_row_of_a_null_struct(tmp_path):
    # Fragment 1 holds the rows 4 to 7. Row 5 is deleted and null, row 6 is only null.
    p = [0, 1, 2, 3, 4, None, None, 7]
    stored = pa.table({"id": range(8), "s": _structs("p", p, required=True)})
    dataset = lance.write_dataset(stored, tmp_path, max_rows_per_file=4)
    dataset.delete("id = 5")

    def reader(values):
        column = _structs("z", values)
        batches = [
            pa.record_batch([column.slice(offset, length)], ["s"])
            for offset, length in [(0, 3), (3, 0), (3, 3), (6, 1)]
        ]
        return pa.RecordBatchReader.from_batches(batches[0].schema, batches)

    with pytest.raises(OSError, match=r"is null in row 2 of fragment 1 \(deleted rows"):
        dataset.add_columns(reader([0, 1, 2, 3, 4, 6, 7]))
    assert lance.dataset(tmp_path).version == 2

    # The deleted row differs as well, and is no reason to refuse the values.
    dataset.add_columns(reader([0, 1, 2, 3, 4, None, 7]))
    rows = [0, 1, 2, 3, 4, None, 7]
    expected = [row if row is None else {"p": row, "z": row} for row in rows]
    assert lance.dataset(tmp_path).to_table()["s"].to_pylist() == expected
    dataset.optimize.compact_files()
    assert lance.dataset(tmp_path).to_table()["s"].to_pylist() == expected


@pytest.mark.parametrize(
    "p, z",
    [
        pytest.param([1, 2], [1, 2], id="no_nulls"),
        pytest.param([1, None], [1, None], id="same_nulls"),
        pytest.param([None, None], [None, None], id="all_null"),
        pytest.param([], [], id="no_rows"),
    ],
)
def test_add_columns_struct_child_with_required_fields_on_both_sides(tmp_path, p, z):
    stored = pa.table({"s": _structs("p", p, required=True)})
    dataset = lance.write_dataset(stored, tmp_path)

    _add_list_child(dataset, "reader", _structs("z", z, required=True))

    merged = lance.dataset(tmp_path).to_table()["s"].to_pylist()
    pairs = zip(p, z)
    assert merged == [None if a is None else {"p": a, "z": b} for a, b in pairs]


@pytest.mark.parametrize("deleted", ["id < 2", "true"])
def test_add_columns_struct_child_beside_a_fully_deleted_fragment(tmp_path, deleted):
    # The null structs are all in fragment 0, which has no live row.
    column = _structs("p", [None, None, 3, 4], required=True)
    stored = pa.table({"id": range(4), "s": column})
    dataset = lance.write_dataset(stored, tmp_path, max_rows_per_file=2)
    dataset.delete(deleted)
    values = dataset.to_table()["id"].to_pylist()

    _add_list_child(dataset, "reader", _structs("z", values))

    merged = lance.dataset(tmp_path).to_table()["s"].to_pylist()
    assert merged == [{"p": value + 1, "z": value} for value in values]


@pytest.mark.parametrize("deleted", [None, "id = 0", "id = 1"])
@pytest.mark.parametrize("child", ["p", "z"])
def test_cast_struct_child_beside_a_required_field(tmp_path, child, deleted):
    fields = [pa.field("p", pa.int32(), nullable=False), pa.field("z", pa.int32())]
    rows = [{"p": 1, "z": 1}, None, None, {"p": 4, "z": None}]
    stored = pa.table({"id": range(4), "s": pa.array(rows, pa.struct(fields))})
    dataset = lance.write_dataset(stored, tmp_path)
    if deleted is not None:
        dataset.delete(deleted)
    expected = dataset.to_table()["s"].to_pylist()

    dataset.alter_columns({"path": f"s.{child}", "data_type": pa.int64()})

    dataset = lance.dataset(tmp_path)
    assert dataset.schema.field("s").type.field(child).type == pa.int64()
    assert dataset.to_table()["s"].to_pylist() == expected


@pytest.mark.parametrize(
    "way_out", ["nullable", "drop_new", "drop_stored", "delete", "restore"]
)
def test_struct_that_lacks_a_required_value_can_be_repaired(tmp_path, way_out):
    # Versions that did not check the new values could commit such a table.
    rows = pa.table({"id": [0, 1, 2], "s": _structs("p", [1, None, 3])})
    dataset = lance.write_dataset(rows, tmp_path)
    _add_list_child(dataset, "reader", _structs("z", [1, 2, 3]))
    fields = [pa.field("p", pa.int64(), nullable=False), pa.field("z", pa.int64())]
    schema = pa.schema([pa.field("id", pa.int64()), pa.field("s", pa.struct(fields))])
    project = lance.LanceOperation.Project(LanceSchema.from_pyarrow(schema))
    dataset = lance.LanceDataset.commit(dataset, project, read_version=2)
    with pytest.raises(Exception, match="Cannot merge non-nullable field 'p'"):
        dataset.to_table()

    # A new column and a child from a schema alone do not read the struct.
    dataset.add_columns({"k": "id + 1"})
    all_null = pa.struct([pa.field("w", pa.int64())])
    dataset.add_columns(pa.schema([pa.field("s", all_null)]))
    # One more child with values does, because it could not be read either.
    with pytest.raises(OSError, match="Cannot merge non-nullable field 'p'"):
        _add_list_child(dataset, "reader", _structs("y", [1, None, 3]))

    full = [{"p": p, "z": z, "w": None} for p, z in [(1, 1), (None, 2), (3, 3)]]
    if way_out == "nullable":
        dataset.alter_columns({"path": "s.p", "nullable": True})
        expected = full
    elif way_out == "drop_new":
        dataset.drop_columns(["s.z"])
        expected = [{"p": 1, "w": None}, None, {"p": 3, "w": None}]
    elif way_out == "drop_stored":
        dataset.drop_columns(["s.p"])
        expected = [{"z": row["z"], "w": None} for row in full]
    elif way_out == "delete":
        dataset.delete("id = 1")
        expected = [full[0], full[2]]
    else:
        dataset.checkout_version(1).restore()
        expected = [{"p": 1}, None, {"p": 3}]
    assert lance.dataset(tmp_path).to_table()["s"].to_pylist() == expected


def test_merge_columns(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"
    lance.write_dataset(table, base_dir)

    dataset = lance.dataset(base_dir)
    fragments = dataset.get_fragments()

    fragment = fragments[0]

    def adder(batch: pa.RecordBatch) -> pa.RecordBatch:
        c_array = pa.compute.multiply(batch.column(0), 2)
        return pa.RecordBatch.from_arrays([c_array], names=["c"])

    fragment_metadata, schema = fragment.merge_columns(adder, columns=["a"])

    operation = lance.LanceOperation.Overwrite(schema.to_pyarrow(), [fragment_metadata])
    dataset = lance.LanceDataset.commit(base_dir, operation)
    assert dataset.schema == schema.to_pyarrow()

    tbl = dataset.to_table()
    assert tbl == pa.Table.from_pydict(
        {
            "a": range(100),
            "b": range(100),
            "c": pa.array(range(0, 200, 2), pa.int64()),
        }
    )


def test_merge_columns_cleanup_after_outer_commit_failure(tmp_path: Path):
    base_dir = tmp_path / "test"
    dataset = lance.write_dataset(
        pa.table({"a": range(100)}), base_dir, max_rows_per_file=25
    )
    read_version = dataset.version
    fragments = dataset.get_fragments()
    assert len(fragments) == 4

    def data_files() -> set[Path]:
        return {
            path.relative_to(base_dir)
            for path in (base_dir / "data").rglob("*")
            if path.is_file()
        }

    def dataset_files() -> set[Path]:
        return {
            path.relative_to(base_dir) for path in base_dir.rglob("*") if path.is_file()
        }

    files_before_staging = data_files()
    staged_fragment, staged_schema, cleanup = fragments[0].merge_columns(
        {"staged": "a * 2"}, return_cleanup=True
    )
    staged_files = data_files() - files_before_staging
    assert staged_files

    # Preserve every fragment in the outer Merge while replacing the one that
    # carries the staged column data.
    merged_fragments = [staged_fragment]
    merged_fragments.extend(fragment.metadata for fragment in fragments[1:])

    # A concurrent Delete updates the same fragment without changing field ids,
    # so the staged Merge based on read_version conflicts before it can land.
    dataset.delete("a = 0")
    files_before_cleanup = data_files()
    dataset_files_before_cleanup = dataset_files()
    with pytest.raises(Exception, match="conflict"):
        lance.LanceDataset.commit(
            base_dir,
            lance.LanceOperation.Merge(merged_fragments, staged_schema),
            read_version=read_version,
        )

    cleanup.cleanup()
    assert data_files() == files_before_cleanup - staged_files
    assert dataset_files() == dataset_files_before_cleanup - staged_files
    assert files_before_staging <= data_files()


def test_merge_columns_from_reader(tmp_path: Path):
    table = pa.Table.from_pydict({"a": range(100), "b": range(100)})
    base_dir = tmp_path / "test"
    lance.write_dataset(table, base_dir)

    dataset = lance.dataset(base_dir)
    fragments = dataset.get_fragments()

    fragment = fragments[0]

    with LanceFileWriter(tmp_path / "some_file") as writer:
        writer.write_batch(pa.table({"c": range(100), "d": range(100)}))

    def datareader():
        reader = LanceFileReader(str(tmp_path / "some_file"))
        for batch in reader.read_all(batch_size=10).to_batches():
            yield batch

    fragment_metadata, schema = fragment.merge_columns(
        datareader(),
        reader_schema=pa.schema([pa.field("c", pa.int64()), pa.field("d", pa.int64())]),
        batch_size=15,
    )

    operation = lance.LanceOperation.Overwrite(schema.to_pyarrow(), [fragment_metadata])
    dataset = lance.LanceDataset.commit(base_dir, operation)
    assert dataset.schema == schema.to_pyarrow()

    tbl = dataset.to_table()
    assert tbl == pa.Table.from_pydict(
        {
            "a": range(100),
            "b": range(100),
            "c": range(100),
            "d": range(100),
        }
    )


def test_merge_batch_size(tmp_path: Path):
    # Create dataset with 10 fragments with 100 rows each
    table = pa.table({"a": range(1000)})
    for batch_size in [1, 10, 100, 1000]:
        ds_path = str(tmp_path / str(batch_size))
        dataset = lance.write_dataset(table, ds_path, max_rows_per_file=100)
        fragments = []

        def mutate(batch):
            assert batch.num_rows <= batch_size
            return pa.RecordBatch.from_pydict({"b": batch.column("a")})

        for frag in dataset.get_fragments():
            merged, schema = frag.merge_columns(mutate, batch_size=batch_size)
            fragments.append(merged)

        merge = lance.LanceOperation.Merge(fragments, schema)
        dataset = lance.LanceDataset.commit(
            ds_path, merge, read_version=dataset.version
        )

        dataset.validate()
        tbl = dataset.to_table()
        expected = pa.table({"a": range(1000), "b": range(1000)})
        assert tbl == expected


def test_add_cols_batch_size(tmp_path: Path):
    # Same test as `test_merge_batch_size` but using LanceDataset.add_columns instead
    table = pa.table({"a": range(1000)})
    for batch_size in [1, 10, 100, 1000]:
        ds_path = str(tmp_path / str(batch_size))
        dataset = lance.write_dataset(table, ds_path, max_rows_per_file=100)

        def mutate(batch):
            assert batch.num_rows <= batch_size
            return pa.RecordBatch.from_pydict({"b": batch.column("a")})

        dataset.add_columns(mutate, batch_size=batch_size)

        dataset.validate()
        tbl = dataset.to_table()
        expected = pa.table({"a": range(1000), "b": range(1000)})
        assert tbl == expected


def test_no_checkpoint_merge_columns(tmp_path: Path):
    tab = pa.table(
        {
            "a": range(100),
            "b": range(100),
        }
    )
    dataset = lance.write_dataset(tab, tmp_path, max_rows_per_file=20)

    @lance.batch_udf(checkpoint_file=tmp_path / "cache.sqlite")
    def some_udf(batch):
        return batch

    frag = dataset.get_fragments()[0]

    with pytest.raises(ValueError, match="A checkpoint file cannot be used"):
        frag.merge_columns(some_udf, columns=["a"])


def test_add_cols_all_null_with_sql(tmp_path: Path):
    tab = pa.table(
        {
            "a": range(100),
        }
    )
    dataset = lance.write_dataset(
        tab, tmp_path, max_rows_per_file=50, data_storage_version="stable"
    )
    fragments_before = dataset.get_fragments()
    dataset.add_columns({"b": "CAST(NULL AS INT)"})
    fragments_after = dataset.get_fragments()

    # assert this was a metadata only operation and no data was written
    assert len(fragments_before) == len(fragments_after)
    for frag_before, frag_after in zip(fragments_before, fragments_after):
        assert frag_before.fragment_id == frag_after.fragment_id
        assert frag_before.data_files() == frag_after.data_files()

    # assert the schema is as expected
    assert dataset.schema == pa.schema(
        {
            "a": pa.int64(),
            "b": pa.int32(),
        }
    )


def test_merge_nullability_assertion(tmp_path: Path):
    tbl = pa.table({"value": pa.array([1, 2], pa.int32())})
    lance.write_dataset(tbl, tmp_path)
    written_at = lance.dataset(tmp_path).version

    # Stage an append against the original schema, then add a non-nullable
    # column. The merge claims non-null, and reading it back must preserve
    # the claim, or recommitting it would silently drop the barrier.
    fragments = write_fragments(
        pa.table({"value": pa.array([7], pa.int32())}), tmp_path, mode="append"
    )
    lance.dataset(tmp_path).add_columns({"one": "1"})
    txn = lance.dataset(tmp_path).read_transaction(2)
    assert txn is not None
    assert txn.operation.preserves_nullability is False

    # The stale append omits the required column, so its rows would read as
    # null under the merged schema; the claim refuses it.
    op = lance.LanceOperation.Append(fragments)
    with pytest.raises(Exception, match="preempted"):
        lance.LanceDataset.commit(tmp_path, op, read_version=written_at)

    # A nullable add preserves nullability and skips the barrier.
    lance.dataset(tmp_path).add_columns({"copied": "value"})
    txn = lance.dataset(tmp_path).read_transaction(3)
    assert txn is not None
    assert txn.operation.preserves_nullability is True


def test_project_nullability_assertion_round_trips(tmp_path: Path):
    tbl = pa.table({"value": pa.array([1, 2], pa.int32())})
    lance.write_dataset(tbl, tmp_path)
    lance.dataset(tmp_path).alter_columns({"path": "value", "nullable": False})

    # Reading the tightening back must preserve the claim, or recommitting it
    # would silently drop the concurrency barrier.
    txn = lance.dataset(tmp_path).read_transaction(2)
    assert txn is not None
    assert txn.operation.preserves_nullability is False

    # A Python-built non-assertion must reach the barrier: race an append.
    written_at = lance.dataset(tmp_path).version
    appended = lance.write_dataset(
        pa.table({"value": pa.array([7], pa.int32())}), tmp_path, mode="append"
    )
    assert appended.version > written_at
    relax = lance.LanceOperation.Project(
        schema=txn.operation.schema, preserves_nullability=False
    )
    with pytest.raises(Exception, match="preempted"):
        lance.LanceDataset.commit(tmp_path, relax, read_version=written_at)
