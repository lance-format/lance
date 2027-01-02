# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import shutil

import lance
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from lance import FFILanceTableProvider, LanceDataset


def normalize(batches: list[pa.RecordBatch]) -> pa.RecordBatch:
    normalized = pa.Table.from_batches(batches).combine_chunks()
    batches = normalized.to_batches()
    assert len(batches) == 1
    return batches[0]


def test_table_loading():
    pytest.importorskip("datafusion")
    from datafusion import SessionContext, col

    lancedb_temp_path = "/tmp/test.lance"
    shutil.rmtree(lancedb_temp_path, ignore_errors=True)

    big_str = ("a" * 1000000).encode("utf-8")
    # Need a good amount of data to expose certain I/O patterns (if the file is too
    # small we trigger the small-files path which avoids I/O entirely during scan.)
    df = pa.table(
        {
            "col1": range(1000000),
            "col2": [str(i) for i in range(1000000)],
            "col3": [float(i) for i in range(1000000)],
        },
        schema=pa.schema(
            [
                pa.field("col1", pa.int64()),
                pa.field("col2", pa.string()),
                pa.field("col3", pa.float64()),
            ],
            metadata={
                b"big_str": big_str,
            },
        ),
    )
    dataset: LanceDataset = lance.write_dataset(df, lancedb_temp_path)
    dataset.create_scalar_index("col1", "BTREE")

    # We remake the context each time.  This ensures we are not skipping over any
    # I/O because we just happen to have data in the cache.
    def make_ctx():
        ctx = SessionContext()

        dataset = lance.dataset(lancedb_temp_path)
        ffi_lance_table = FFILanceTableProvider(
            dataset, with_row_id=True, with_row_addr=True
        )
        ctx.register_table("ffi_lance_table", ffi_lance_table)
        return ctx

    ctx = make_ctx()
    result = normalize(ctx.table("ffi_lance_table").collect())

    assert len(result) == 1000000
    assert result.num_columns == 5

    expected = pd.DataFrame(
        {
            "col1": np.array(range(1000000), dtype=np.int64),
            "col2": [str(i) for i in range(1000000)],
            "col3": np.array([float(i) for i in range(1000000)], dtype=np.float64),
            "_rowid": np.array(range(1000000), dtype=np.uint64),
            "_rowaddr": np.array(range(1000000), dtype=np.uint64),
        }
    )

    pd.testing.assert_frame_equal(result.to_pandas(), expected)

    ctx = make_ctx()
    result = normalize(ctx.table("ffi_lance_table").filter(col("col1") == 4).collect())
    assert len(result) == 1

    ctx = make_ctx()
    result = normalize(ctx.table("ffi_lance_table").limit(1).collect())
    assert len(result) == 1
    assert result["col1"][0].as_py() == 0

    ctx = make_ctx()
    result = normalize(ctx.table("ffi_lance_table").limit(1, offset=1).collect())
    assert len(result) == 1
    assert result["col1"][0].as_py() == 1


def test_custom_udf_filter(tmp_path):
    pytest.importorskip("datafusion")
    from datafusion import SessionContext, udf

    def is_even(values: pa.Array) -> pa.Array:
        return pa.array([value.as_py() % 2 == 0 for value in values], type=pa.bool_())

    is_even_udf = udf(
        is_even,
        input_fields=[pa.int64()],
        return_field=pa.bool_(),
        volatility="stable",
        name="is_even",
    )

    dataset = lance.write_dataset(pa.table({"i": [1, 2, 3, 4]}), str(tmp_path))
    provider = FFILanceTableProvider(dataset, with_row_id=True, with_row_addr=True)

    ctx = SessionContext()
    ctx.register_table("numbers", provider)
    ctx.register_udf(is_even_udf)

    result = normalize(
        ctx.sql("SELECT i FROM numbers WHERE i = 2 AND is_even(i)").collect()
    )
    assert result["i"].to_pylist() == [2]


def test_float_column_comparison_filter(tmp_path):
    pytest.importorskip("datafusion")
    from datafusion import SessionContext, udf

    # Lance plans comparisons between two float columns with its own function,
    # which the caller's session does not know.
    table = pa.table(
        {
            "id": range(6),
            "a": [0.5, -0.0, 2.0, None, 1.0, 3.0],
            "b": [1.0, 0.0, 1.0, 1.0, None, 3.0],
            "i": pa.array([1, 0, 2, 3, None, 4], pa.int64()),
        }
    )
    dataset = lance.write_dataset(table, tmp_path)

    def is_even(values: pa.Array) -> pa.Array:
        return pa.array(
            [None if v is None else v % 2 == 0 for v in values.to_pylist()],
            type=pa.bool_(),
        )

    ctx = SessionContext()
    ctx.register_table("t", FFILanceTableProvider(dataset))
    ctx.register_udf(
        udf(
            is_even,
            input_fields=[pa.int64()],
            return_field=pa.bool_(),
            volatility="stable",
            name="is_even",
        )
    )

    rows = table.to_pylist()

    def matching(predicate):
        return [row["id"] for row in rows if predicate(row) is True]

    def both(row):
        return row["a"] is not None and row["b"] is not None

    cases = {
        "a > b": matching(lambda r: both(r) and r["a"] > r["b"]),
        "a = b": matching(lambda r: both(r) and r["a"] == r["b"]),
        "a < b + 1": matching(lambda r: both(r) and r["a"] < r["b"] + 1),
        "a IS DISTINCT FROM b": matching(
            lambda r: r["a"] != r["b"]
            if both(r)
            else (r["a"] is None) != (r["b"] is None)
        ),
        "CAST(i AS DOUBLE) > a": matching(
            lambda r: r["i"] is not None and r["a"] is not None and r["i"] > r["a"]
        ),
        "is_even(i) AND a <= b": matching(
            lambda r: both(r) and r["i"] % 2 == 0 and r["a"] <= r["b"]
        ),
    }
    assert cases["a = b"] == [1, 5]
    for where, expected in cases.items():
        result = ctx.sql(f"SELECT id FROM t WHERE {where}").to_arrow_table()
        assert sorted(result["id"].to_pylist()) == expected, where


def test_float_column_comparison_filter_keeps_session_config(tmp_path):
    pytest.importorskip("datafusion")
    from datafusion import SessionConfig, SessionContext

    # Midnight in the session's -05:00 time zone is 18000 seconds after the
    # epoch. The float comparison must not drop that setting for the rest of
    # the filter.
    dataset = lance.write_dataset(
        pa.table({"id": [1], "a": [2.0], "b": [1.0], "s": ["1970-01-01T00:00:00"]}),
        tmp_path,
    )
    config = SessionConfig().set("datafusion.execution.time_zone", "-05:00")
    ctx = SessionContext(config)
    ctx.register_table("t", FFILanceTableProvider(dataset))

    def ids(where):
        result = ctx.sql(f"SELECT id FROM t WHERE {where}").to_arrow_table()
        return result["id"].to_pylist()

    assert ids("to_unixtime(s) = 18000") == [1]
    assert ids("to_unixtime(s) = 18000 AND a > b") == [1]


@pytest.fixture
def annotated_blob_dataset(tmp_path):
    field = lance.blob_field("payload").with_metadata({b"fixture": b"nested-blob"})
    blobs = lance.blob_array([None, b"", b"abc"])
    items = pa.ListArray.from_arrays([0, 1, 2, 3], blobs, type=pa.list_(field))
    nested = pa.StructArray.from_arrays(
        [blobs, items], fields=[field, pa.field("items", items.type)]
    )
    table = pa.table({"id": [0, 1, 2], "blob": blobs, "nested": nested})
    return lance.write_dataset(
        table,
        tmp_path,
        data_storage_version="2.2",
        max_rows_per_file=2,
        max_rows_per_group=2,
    )


def test_ffi_exports_blob_descriptors(annotated_blob_dataset):
    df = pytest.importorskip("datafusion")
    ctx = df.SessionContext()
    ctx.register_table("dataset", FFILanceTableProvider(annotated_blob_dataset))
    field = ctx.table("dataset").schema().field("blob")
    assert pa.types.is_struct(field.type)
    assert [child.name for child in field.type] == [
        "kind",
        "position",
        "size",
        "blob_id",
        "blob_uri",
    ]
    counts = normalize(
        ctx.sql(
            "SELECT COUNT(*) AS total, COUNT(blob) AS present FROM dataset"
        ).collect()
    )
    assert counts.to_pylist() == [{"total": 3, "present": 2}]
    result = pa.Table.from_batches(
        ctx.sql("SELECT id, blob, nested FROM dataset ORDER BY id").collect()
    )
    assert result["id"].to_pylist() == [0, 1, 2]
    for field, values in [
        (result.schema.field("blob"), result["blob"]),
        (
            result.schema.field("nested").type.field("payload"),
            result["nested"].flatten()[0],
        ),
    ]:
        assert b"ARROW:extension:name" not in field.metadata
        assert [b["size"] if b is not None else None for b in values.to_pylist()] == [
            None,
            0,
            3,
        ]
    assert (
        result.schema.field("nested").type.field("payload").metadata[b"fixture"]
        == b"nested-blob"
    )


def test_sql_preserves_nested_blob_annotations(annotated_blob_dataset):
    result = pa.Table.from_batches(
        annotated_blob_dataset.sql(
            """SELECT arrow_metadata(nested['payload'], 'ARROW:extension:name') AS ext,
                      arrow_metadata(nested['payload'], 'fixture') AS annotation,
                      nested
               FROM dataset
               WHERE arrow_metadata(nested['payload'], 'fixture') = 'nested-blob'
               ORDER BY CASE arrow_metadata(nested['payload'], 'fixture')
                             WHEN 'nested-blob'
                             THEN -id ELSE id END LIMIT 1"""
        )
        .build()
        .to_batch_records()
    )
    assert result["ext"].to_pylist() == ["lance.blob.v2"]
    assert result["annotation"].to_pylist() == ["nested-blob"]
    assert result["nested"][0].as_py()["payload"]["size"] == 3
    field = result.schema.field("nested").type.field("payload")
    assert field.metadata[b"fixture"] == b"nested-blob"
    assert b"ARROW:extension:name" not in field.metadata
    item = result.schema.field("nested").type.field("items").type.value_field
    assert item.metadata[b"fixture"] == b"nested-blob"
    assert b"ARROW:extension:name" not in item.metadata
    assert result["nested"][0].as_py()["items"][0]["size"] == 3


@pytest.mark.parametrize("branch", [None, "dev"])
def test_ffi_branch_scan(tmp_path, branch):
    df = pytest.importorskip("datafusion")
    main = lance.write_dataset(
        pa.table({"id": range(24)}), tmp_path, max_rows_per_file=4
    )
    dev = lance.write_dataset(
        pa.table({"id": [24]}), main.create_branch("dev"), mode="append"
    )
    assert sorted(dev.to_table(columns=["id"])["id"].to_pylist()) == list(range(25))

    ctx = df.SessionContext()
    ctx.register_table("snap", FFILanceTableProvider(main if branch is None else dev))
    result = pa.Table.from_batches(
        ctx.sql("SELECT id FROM snap WHERE id > 21 ORDER BY id").collect()
    )
    assert result["id"].to_pylist() == ([22, 23] if branch is None else [22, 23, 24])


def test_ffi_deleted_branch_error(tmp_path):
    df = pytest.importorskip("datafusion")
    main = lance.write_dataset(
        pa.table({"id": range(24)}), tmp_path, max_rows_per_file=4
    )
    dev = main.create_branch("dev")
    main.branches.delete("dev")

    ctx = df.SessionContext()
    ctx.register_table("snap", FFILanceTableProvider(dev))
    with pytest.raises(Exception, match="branch dev does not exist"):
        ctx.sql("SELECT id FROM snap WHERE id > 21").collect()
