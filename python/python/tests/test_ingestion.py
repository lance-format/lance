# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors
import lance
import lance.mem_wal
import pyarrow as pa
import pyarrow.dataset as pa_ds
import pyarrow.parquet as pq
import pytest
from lance.file import LanceFileReader, LanceFileWriter


@pytest.mark.parametrize("data_storage_version", ["legacy", "2.0"])
def test_nullability(tmp_path, data_storage_version):
    nullable_schema = pa.schema([pa.field("a", pa.string(), nullable=True)])
    non_nullable_schema = pa.schema([pa.field("a", pa.string(), nullable=False)])

    def can_write(data, dataset, schema=None):
        lance.write_dataset(pa.table(data, schema=schema), dataset.uri, mode="append")

    def cannot_write(data, dataset, schema=None):
        with pytest.raises(Exception, match=r"contain(ed|s) null values"):
            can_write(data, dataset, schema)

    nullable_dataset = lance.write_dataset(
        [],
        str(tmp_path / "nullable.lance"),
        schema=nullable_schema,
        data_storage_version=data_storage_version,
    )
    non_nullable_dataset = lance.write_dataset(
        [],
        str(tmp_path / "non_nullable.lance"),
        schema=non_nullable_schema,
        data_storage_version=data_storage_version,
    )

    # Can write nullable data into nullable table
    can_write({"a": ["7", None]}, nullable_dataset, nullable_schema)
    # Can write non-nullable data into nullable table
    can_write({"a": ["7"]}, nullable_dataset, non_nullable_schema)
    # Can write non-nullable data into non-nullable table
    can_write({"a": ["7"]}, non_nullable_dataset, non_nullable_schema)
    # Can write nullable data into non-nullable table if
    # the data does not contain nulls
    can_write({"a": ["7"]}, non_nullable_dataset, nullable_schema)
    # If the data contains nulls, it will raise an error
    cannot_write({"a": [None]}, non_nullable_dataset, nullable_schema)
    # This is true even if the data lies and claims it is non-nullable
    cannot_write({"a": [None]}, non_nullable_dataset, non_nullable_schema)

    # Verify nested nullabilities too
    outer_nullable = pa.schema(
        [
            pa.field(
                "point",
                pa.struct([pa.field("x", pa.string(), nullable=False)]),
                nullable=True,
            )
        ]
    )
    dataset = lance.write_dataset(
        [],
        str(tmp_path / "outer_struct_nullable.lance"),
        schema=outer_nullable,
        data_storage_version=data_storage_version,
    )
    if data_storage_version == "2.0":
        with pytest.raises(OSError, match="does not encode struct validity"):
            can_write({"point": [None]}, dataset, outer_nullable)
    else:
        can_write({"point": [None]}, dataset, outer_nullable)
    cannot_write({"point": [{"x": None}]}, dataset, outer_nullable)

    inner_nullable = pa.schema(
        [
            pa.field(
                "point",
                pa.struct([pa.field("x", pa.string(), nullable=True)]),
                nullable=False,
            )
        ]
    )
    dataset = lance.write_dataset(
        [],
        str(tmp_path / "inner_struct_nullable.lance"),
        schema=inner_nullable,
        data_storage_version=data_storage_version,
    )
    cannot_write({"point": [None]}, dataset, inner_nullable)
    can_write({"point": [{"x": None}]}, dataset, inner_nullable)

    outer_nullable = pa.schema(
        [
            pa.field(
                "list",
                pa.list_(pa.field("item", pa.string(), nullable=False)),
                nullable=True,
            )
        ]
    )
    dataset = lance.write_dataset(
        [],
        str(tmp_path / "outer_list_nullable.lance"),
        schema=outer_nullable,
        data_storage_version=data_storage_version,
    )
    can_write({"list": [None]}, dataset, outer_nullable)
    cannot_write({"list": [[None]]}, dataset, outer_nullable)

    inner_nullable = pa.schema(
        [
            pa.field(
                "list",
                pa.list_(pa.field("item", pa.string(), nullable=True)),
                nullable=False,
            )
        ]
    )
    dataset = lance.write_dataset(
        [],
        str(tmp_path / "inner_list_nullable.lance"),
        schema=inner_nullable,
        data_storage_version=data_storage_version,
    )
    cannot_write({"list": [None]}, dataset, inner_nullable)
    can_write({"list": [[None]]}, dataset, inner_nullable)


_POINT = pa.struct([pa.field("x", pa.int32()), pa.field("name", pa.string())])


def _point(i):
    return None if i % 5 == 3 else {"x": i, "name": None if i % 4 == 0 else str(i)}


def _nested_struct_table(num_rows=12):
    """Struct columns whose slices reach a struct inside them."""
    rows = range(num_rows)
    outer = pa.struct([pa.field("point", _POINT), pa.field("tag", pa.string())])
    return pa.table(
        {
            "id": pa.array(rows, pa.int64()),
            "nested": pa.array(
                [
                    None if i % 6 == 4 else {"point": _point(i), "tag": f"t{i}"}
                    for i in rows
                ],
                outer,
            ),
            "deep": pa.array(
                [{"mid": {"point": _point(i), "tag": f"d{i}"}} for i in rows],
                pa.struct([pa.field("mid", outer)]),
            ),
            "pair": pa.array(
                [
                    None if i % 7 == 5 else [_point(i), {"x": -i, "name": "p"}]
                    for i in rows
                ],
                pa.list_(_POINT, 2),
            ),
        }
    )


@pytest.mark.parametrize("column", ["nested", "deep", "pair"])
def test_write_sliced_nested_struct(tmp_path, column):
    expected = _nested_struct_table().select(["id", column]).slice(3, 7)
    dataset = lance.write_dataset(expected, tmp_path / "t", data_storage_version="2.2")
    assert dataset.to_table().to_pylist() == expected.to_pylist()


@pytest.mark.parametrize(
    "columns", [["id", "nested"], ["nested", "id", "deep", "pair"]]
)
def test_write_nested_struct_reader_with_small_batches(tmp_path, columns):
    expected = _nested_struct_table().select(columns)
    index = columns.index("nested")
    field = expected.field(index).with_metadata({"source": "features"})
    expected = expected.set_column(index, field, expected.column(index))
    reader = pa.RecordBatchReader.from_batches(
        expected.schema, expected.to_batches(max_chunksize=5)
    )
    dataset = lance.write_dataset(
        reader, tmp_path / "t", data_storage_version="2.2", max_rows_per_file=6
    )
    assert len(dataset.get_fragments()) == 2
    assert dataset.schema.field("nested").metadata == field.metadata
    assert dataset.to_table().to_pylist() == expected.to_pylist()


def test_write_nested_struct_parquet_scan(tmp_path):
    expected = _nested_struct_table().select(["id", "nested"])
    pq.write_table(expected, tmp_path / "t.parquet")
    # The scan slices the row group into batches.
    scanner = pa_ds.dataset(tmp_path / "t.parquet").scanner(batch_size=5)
    dataset = lance.write_dataset(scanner, tmp_path / "t")
    assert dataset.to_table().to_pylist() == expected.to_pylist()


def test_write_nested_struct_in_parallel(tmp_path):
    expected = _nested_struct_table()
    dataset = lance.write_dataset(
        expected,
        tmp_path / "t",
        mode="overwrite",
        n_jobs=3,
        data_storage_version="2.2",
    )
    actual = dataset.to_table().sort_by("id")
    assert actual.to_pylist() == expected.to_pylist()


def test_merge_insert_sliced_nested_struct(tmp_path):
    table = _nested_struct_table().select(["id", "nested"])
    dataset = lance.write_dataset(table.take([0, 1, 2]), tmp_path / "t")
    dataset.merge_insert("id").when_not_matched_insert_all().execute(table.slice(3))
    actual = dataset.to_table().sort_by("id")
    assert actual.to_pylist() == table.to_pylist()


def test_add_sliced_nested_struct_columns(tmp_path):
    table = _nested_struct_table()
    dataset = lance.write_dataset(
        table.select(["id"]), tmp_path / "t", data_storage_version="2.2"
    )

    @lance.batch_udf(output_schema=table.select(["nested"]).schema)
    def nested(batch):
        start = batch["id"][0].as_py()
        return table.select(["nested"]).slice(start, len(batch)).to_batches()[0]

    dataset.add_columns(nested, read_columns=["id"], batch_size=5)
    added = table.select(["pair"])
    dataset.add_columns(
        pa.RecordBatchReader.from_batches(added.schema, added.to_batches(5))
    )
    expected = table.select(["id", "nested", "pair"])
    assert dataset.to_table().to_pylist() == expected.to_pylist()


def test_file_writer_sliced_nested_struct(tmp_path):
    expected = _nested_struct_table()
    path = str(tmp_path / "t.lance")
    with LanceFileWriter(path, version="2.2") as writer:
        for batch in expected.to_batches(max_chunksize=5):
            writer.write_batch(batch)
    actual = LanceFileReader(path).read_all().to_table()
    assert actual.to_pylist() == expected.to_pylist()


@pytest.mark.parametrize("kind", ["table", "batch", "reader"])
def test_sql_register_arrow_sliced_nested_struct(tmp_path, kind):
    base = _nested_struct_table(10).select(["id", "nested"])
    ds = lance.write_dataset(base, tmp_path / "base")
    sliced = base.slice(2, 6)
    unoffset = pa.Table.from_pylist(sliced.to_pylist(), schema=sliced.schema)

    data = {
        "table": sliced,
        "batch": sliced.to_batches()[0],
        "reader": sliced.to_reader(),
    }[kind]
    actual = pa.Table.from_batches(
        ds.sql("SELECT * FROM tbl")
        .register_arrow("tbl", data)
        .build()
        .to_batch_records()
    )
    expected = pa.Table.from_batches(
        ds.sql("SELECT * FROM tbl")
        .register_arrow("tbl", unoffset)
        .build()
        .to_batch_records()
    )
    assert actual.to_pylist() == expected.to_pylist()


@pytest.mark.parametrize("via_builder", [False, True], ids=["sql_kwarg", "builder"])
def test_sql_parameters_sliced_nested_struct(tmp_path, via_builder):
    base = _nested_struct_table(10).select(["id", "nested"])
    ds = lance.write_dataset(base, tmp_path / "base")
    row = base.slice(2, 1).to_batches()[0]
    query = "SELECT id FROM dataset WHERE id = $id"
    if via_builder:
        built = ds.sql(query).parameters(row).build()
    else:
        built = ds.sql(query, parameters=row).build()
    actual = pa.Table.from_batches(built.to_batch_records())
    assert actual["id"].to_pylist() == [2]


@pytest.mark.parametrize("as_table", [True, False], ids=["table", "batch"])
def test_overlay_writer_sliced_nested_struct(tmp_path, monkeypatch, as_table):
    monkeypatch.setenv("LANCE_ENABLE_UNSTABLE_DATA_OVERLAY_FILES", "1")
    source = _nested_struct_table(10).select(["id", "nested"])
    nested_type = source.schema.field("nested").type
    base = pa.table(
        {
            "id": source["id"],
            "nested": pa.array(
                [{"point": {"x": -1, "name": "old"}, "tag": "old"}] * 10,
                type=nested_type,
            ),
        }
    )
    ds_sliced = lance.write_dataset(base, tmp_path / "sliced")
    ds_plain = lance.write_dataset(base, tmp_path / "plain")
    addrs = ds_sliced.to_table(with_row_address=True)["_rowaddr"].to_pylist()

    full_ov = pa.table(
        {"_rowaddr": pa.array(addrs, pa.uint64()), "nested": source["nested"]}
    )
    sliced_ov = full_ov.slice(2, 6)
    unoffset_ov = pa.Table.from_pylist(sliced_ov.to_pylist(), schema=sliced_ov.schema)
    if not as_table:
        sliced_ov = sliced_ov.to_batches()[0]
        unoffset_ov = unoffset_ov.to_batches()[0]

    for ds, payload in [(ds_sliced, sliced_ov), (ds_plain, unoffset_ov)]:
        read_version = ds.version
        with ds.get_fragment(0).write_overlay(["nested"]) as writer:
            writer.write_batch(payload)
            group = writer.finish()
        assert group is not None
        lance.LanceDataset.commit(
            ds, lance.LanceOperation.DataOverlay([group]), read_version=read_version
        )

    assert lance.dataset(ds_sliced.uri).to_table().to_pylist() == (
        lance.dataset(ds_plain.uri).to_table().to_pylist()
    )


def test_evaluate_sharding_spec_sliced_nested_struct(tmp_path):
    base = _nested_struct_table(10).select(["id", "nested"])
    ds = lance.write_dataset(base, tmp_path / "base")
    spec = lance.mem_wal.ShardingSpec(
        spec_id=1,
        fields=[
            lance.mem_wal.ShardingField(
                field_id="shard_id",
                source_ids=[0],
                transform="identity",
                result_type="int64",
            )
        ],
    )
    sliced = base.to_batches()[0].slice(2, 6)
    unoffset = pa.RecordBatch.from_pylist(sliced.to_pylist(), schema=sliced.schema)

    actual = lance.evaluate_sharding_spec(sliced, spec, ds.lance_schema)
    expected = lance.evaluate_sharding_spec(unoffset, spec, ds.lance_schema)
    assert actual.to_pydict() == expected.to_pydict()
