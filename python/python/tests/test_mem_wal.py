# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors
import asyncio
import math
import os
import time
import uuid
import weakref

import lance
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from lance.commit import CommitConflictError
from lance.dataset import ColumnOrdering
from lance.mem_wal import (
    CompactedSsTable,
    LsmPointLookupPlanner,
    LsmScanner,
    LsmVectorSearchPlanner,
    ShardingField,
    ShardingSpec,
    ShardSnapshot,
    evaluate_sharding_spec,
)
from lance.query import DocumentGranularity, MatchQuery
from lance.schema import LanceSchema

_PK_META = {"lance-schema:unenforced-primary-key": "true"}
_LOOKUP_SCHEMA = pa.schema(
    [
        pa.field("id", pa.int64(), nullable=False, metadata=_PK_META),
        pa.field("name", pa.utf8()),
    ]
)
_APPEND_ONLY_SCHEMA = pa.schema(
    [
        pa.field("id", pa.int64(), nullable=False),
        pa.field("name", pa.utf8()),
    ]
)


def _lookup_table(ids, prefix: str) -> pa.Table:
    """Build a table where name = '{prefix}_{id}' for each id."""
    return pa.table(
        {
            "id": pa.array(ids, pa.int64()),
            "name": pa.array([f"{prefix}_{i}" for i in ids], pa.utf8()),
        },
        schema=_LOOKUP_SCHEMA,
    )


def _append_only_table(ids, prefix: str) -> pa.Table:
    """Build a table without primary-key metadata."""
    return pa.table(
        {
            "id": pa.array(ids, pa.int64()),
            "name": pa.array([f"{prefix}_{i}" for i in ids], pa.utf8()),
        },
        schema=_APPEND_ONLY_SCHEMA,
    )


def _mem_wal_dir(ds: lance.LanceDataset) -> str:
    """The storage directory of ``ds``'s MemWAL: ``_{dir_id}_mem_wal``."""
    dir_id = ds.mem_wal_index_details()["dir_id"]
    return os.path.join(ds.uri, f"_{dir_id}_mem_wal")


def _write_sstable(
    ds: lance.LanceDataset, shard_id: str, gen_folder: str, data: pa.Table
):
    """Write an SSTable Lance dataset at the expected sub-path.

    The collector resolves SSTable paths as:
        {base_dataset_path}/_{dir_id}_mem_wal/{shard_id}/{gen_folder}

    Production flush also writes a primary-key dedup sidecar (`_pk_index/`) that
    the LSM scanner opens to dedup across generations; stage it here too so the
    SSTable faithfully matches what flush produces.
    """
    from lance.lance import _write_pk_sidecar

    gen_path = os.path.join(_mem_wal_dir(ds), shard_id, gen_folder)
    lance.write_dataset(data, gen_path, schema=_LOOKUP_SCHEMA)
    _write_pk_sidecar(gen_path, data, ["id"])


def test_mark_sstables_as_compacted(tmp_path):
    ds_path = str(tmp_path / "base")
    shard_id = str(uuid.uuid4())
    dataset = lance.write_dataset(
        _lookup_table([1, 2, 3], "base"), ds_path, schema=_LOOKUP_SCHEMA
    )
    dataset.initialize_mem_wal()
    dir_id = dataset.mem_wal_index_details()["dir_id"]
    assert dir_id

    # Progress for any MemWAL but the table's own is refused.
    with pytest.raises(OSError, match="Stale MemWAL"):
        (
            dataset.merge_insert("id")
            .when_matched_update_all()
            .mark_sstables_as_compacted([CompactedSsTable(shard_id, 1)], "stale")
            .execute(_lookup_table([2], "stale"))
        )

    (
        dataset.merge_insert("id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .mark_sstables_as_compacted([CompactedSsTable(shard_id, 1)], dir_id)
        .execute(_lookup_table([2, 4], "compacted"))
    )

    assert dataset.count_rows() == 4


def test_lsm_scanner_latest_reads_every_flushed_shard(tmp_path):
    """A reader that has only the URI sees the rows every shard flushed."""
    uri = str(tmp_path / "base")
    dataset = lance.write_dataset(
        _lookup_table([1, 2, 3], "base"), uri, schema=_LOOKUP_SCHEMA
    )
    assert dataset.mem_wal_shard_snapshots() == []
    assert LsmScanner.latest(dataset).to_table().num_rows == 3

    dataset.initialize_mem_wal()
    dir_id = dataset.mem_wal_index_details()["dir_id"]
    shard_a, shard_b = sorted(str(uuid.uuid4()) for _ in range(2))
    for shard_id, ids, prefix in (
        (shard_a, [2, 4], "a1"),
        (shard_a, [4, 5], "a2"),
        (shard_b, [6], "b1"),
    ):
        with dataset.mem_wal_writer(shard_id) as writer:
            writer.put(_lookup_table(ids, prefix))

    reader = lance.dataset(uri)
    assert reader.count_rows() == 3
    snapshots = reader.mem_wal_shard_snapshots()
    assert [s.shard_id for s in snapshots] == [shard_a, shard_b]
    assert [g for g, _ in snapshots[0].sstables] == [1, 2]
    assert [g for g, _ in snapshots[1].sstables] == [1]
    assert snapshots[0].current_generation == 3

    expected = {1: "base_1", 2: "a1_2", 3: "base_3", 4: "a2_4", 5: "a2_5", 6: "b1_6"}
    table = LsmScanner.latest(reader).to_table()
    assert dict(zip(table["id"].to_pylist(), table["name"].to_pylist())) == expected
    table = LsmScanner.from_snapshots(reader, snapshots).to_table()
    assert dict(zip(table["id"].to_pylist(), table["name"].to_pylist())) == expected

    # Compacting generation 1 of shard A drops it from the snapshot, so a
    # later base-table delete of one of its keys is not undone.
    (
        reader.merge_insert("id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .mark_sstables_as_compacted([CompactedSsTable(shard_a, 1)], dir_id)
        .execute(_lookup_table([2, 4], "a1"))
    )
    reader = lance.dataset(uri)
    reader.delete("id = 2")
    reader = lance.dataset(uri)
    assert [g for g, _ in reader.mem_wal_shard_snapshots()[0].sstables] == [2]
    table = LsmScanner.latest(reader).to_table()
    del expected[2]
    assert dict(zip(table["id"].to_pylist(), table["name"].to_pylist())) == expected


def test_lsm_scanner_latest_requires_primary_key(tmp_path):
    dataset = lance.write_dataset(
        _append_only_table([1], "base"), str(tmp_path / "base")
    )
    with pytest.raises(ValueError, match="no primary key"):
        LsmScanner.latest(dataset)


def test_point_lookup_with_memtables(tmp_path):
    """
    Lookup against a base table that has one SSTable containing an
    update.  The SSTable version must win over the base table version.

    Setup
    -----
    base   : ids [1, 2, 3]  names ["base_1",  "base_2",  "base_3"]
    gen_1  : ids [2]        names ["gen1_2"]          ← update to id=2

    ShardSnapshot: sstable(gen=1, path="gen_1"), current_generation=2
    """
    ds_path = str(tmp_path / "base")
    shard_id = str(uuid.uuid4())

    # --- Base dataset ---
    base_ds = lance.write_dataset(
        _lookup_table([1, 2, 3], "base"), ds_path, schema=_LOOKUP_SCHEMA
    )
    base_ds.initialize_mem_wal()

    # --- SSTable: overwrites id=2 ---
    _write_sstable(base_ds, shard_id, "gen_1", _lookup_table([2], "gen1"))

    # --- ShardSnapshot describing the SSTable state ---
    snap = ShardSnapshot(shard_id).with_sstable(1, "gen_1").with_current_generation(2)

    planner = LsmPointLookupPlanner(base_ds, [snap])
    assert not hasattr(planner, "lookup")

    # id=2 must return the SSTable version
    plan = planner.plan_lookup(pa.array([2], type=pa.int64()))
    assert plan.schema.names == ["id", "name"]
    assert plan.dataset_schema.names == ["id", "name"]
    explained = plan.explain()
    assert "Take" in explained or "Scan" in explained or "LanceRead" in explained
    result = plan.to_table()
    assert len(result) == 1, "Expected exactly one row for id=2"
    assert result.column("name")[0].as_py() == "gen1_2", (
        "SSTable must win over base table"
    )

    # id=1 is only in the base table
    result_base = planner.plan_lookup(pa.array([1], type=pa.int64())).to_table()
    assert len(result_base) == 1
    assert result_base.column("name")[0].as_py() == "base_1"

    # id=99 does not exist anywhere
    result_miss = planner.plan_lookup(pa.array([99], type=pa.int64())).to_table()
    assert len(result_miss) == 0, "Non-existent key must return empty result"


def test_lsm_scanner_to_reader_json_column(tmp_path):
    """to_reader returns a JSON column as Arrow JSON, the same as
    Dataset.to_table, not as Lance's stored JSONB bytes."""
    schema = pa.schema(
        [
            pa.field("id", pa.int64(), nullable=False, metadata=_PK_META),
            pa.field("doc", pa.json_(pa.utf8())),
        ]
    )
    docs = pa.array(['{"a": 1}', '{"b": 2}'], pa.json_(pa.utf8()))
    data = pa.table({"id": pa.array([1, 2], pa.int64()), "doc": docs}, schema=schema)
    base_ds = lance.write_dataset(data, str(tmp_path / "base"), schema=schema)
    base_ds.initialize_mem_wal()
    snap = ShardSnapshot(str(uuid.uuid4())).with_current_generation(1)

    expected = base_ds.to_table().sort_by("id")
    assert expected.schema.field("doc").type == pa.json_(pa.utf8())

    reader = LsmScanner.from_snapshots(base_ds, [snap]).to_reader()
    assert reader.read_all().sort_by("id") == expected


def test_lsm_planner_plans_json_column(tmp_path):
    """Point lookup and vector search plans return a JSON column as Arrow
    JSON, the same as Dataset.to_table, not as Lance's stored JSONB bytes."""
    schema = pa.schema(
        [
            pa.field("id", pa.int64(), nullable=False, metadata=_PK_META),
            pa.field("doc", pa.json_(pa.utf8())),
            pa.field("vector", pa.list_(pa.float32(), 2)),
        ]
    )
    data = pa.table(
        {
            "id": pa.array([1, 2], pa.int64()),
            "doc": pa.array(['{"a": 1}', '{"b": 2}'], pa.json_(pa.utf8())),
            "vector": pa.array([[0.0, 0.0], [1.0, 1.0]], pa.list_(pa.float32(), 2)),
        },
        schema=schema,
    )
    base_ds = lance.write_dataset(data, str(tmp_path / "base"), schema=schema)
    base_ds.initialize_mem_wal()
    snap = ShardSnapshot(str(uuid.uuid4())).with_current_generation(1)

    expected = base_ds.to_table(columns=["id", "doc"]).sort_by("id")
    assert expected.schema.field("doc").type == pa.json_(pa.utf8())

    def lookup():
        return LsmPointLookupPlanner(base_ds, [snap]).plan_lookup(
            pa.array([1], type=pa.int64())
        )

    def search():
        return LsmVectorSearchPlanner(base_ds, [snap], "vector").plan_search(
            pa.array([1.0, 1.0], pa.float32()), k=2
        )

    for make_plan, ids in [(lookup, [1]), (search, [1, 2])]:
        want = expected.filter(pc.is_in(expected["id"], pa.array(ids, pa.int64())))
        schema = make_plan().schema
        assert schema.field("doc").type == pa.json_(pa.utf8())
        for table in [
            make_plan().to_table(),
            pa.Table.from_batches(make_plan().to_batches(), schema=schema),
            make_plan().to_reader().read_all(),
        ]:
            assert table.schema.field("doc").type == pa.json_(pa.utf8())
            assert table.select(["id", "doc"]).sort_by("id") == want


def test_lsm_scanner_with_memtables(tmp_path):
    """
    Full-scan via LsmScanner.from_snapshots deduplicates rows across LSM
    levels: each primary key appears exactly once, from its newest level.

    base  : ids [1, 2, 3]  names ["base_1",  "base_2",  "base_3"]
    gen_1 : ids [2]        names ["gen1_2"]    ← overwrites id=2

    Expected result: 3 unique rows — id=2 from gen_1, id=1 and id=3 from base.
    """
    ds_path = str(tmp_path / "base")
    shard_id = str(uuid.uuid4())

    base_ds = lance.write_dataset(
        _lookup_table([1, 2, 3], "base"), ds_path, schema=_LOOKUP_SCHEMA
    )
    base_ds.initialize_mem_wal()

    _write_sstable(base_ds, shard_id, "gen_1", _lookup_table([2], "gen1"))

    snap = ShardSnapshot(shard_id).with_sstable(1, "gen_1").with_current_generation(2)

    scanner = LsmScanner.from_snapshots(base_ds, [snap])
    table = scanner.to_table()

    assert len(table) == 3, f"Expected 3 deduplicated rows, got {len(table)}"
    name_by_id = {row["id"]: row["name"] for row in table.to_pylist()}

    assert name_by_id[1] == "base_1"
    assert name_by_id[2] == "gen1_2", "SSTable gen must overwrite base for id=2"
    assert name_by_id[3] == "base_3"

    reader = LsmScanner.from_snapshots(base_ds, [snap]).to_reader()
    assert isinstance(reader, pa.RecordBatchReader)
    assert reader.schema == table.schema
    assert reader.read_all().sort_by("id") == table.sort_by("id")

    offset_table = (
        LsmScanner.from_snapshots(base_ds, [snap]).limit(None, offset=1).to_table()
    )
    assert len(offset_table) == 2, "Offset-only LSM scan should not require a limit"


def test_lsm_scanner_order_by(tmp_path):
    def rows(ids, names):
        return pa.table({"id": ids, "name": names}, schema=_LOOKUP_SCHEMA)

    ds = lance.write_dataset(
        rows([3, 1, 5, 2, 4, 6], ["x", "z", "m", "y", "m", None]),
        tmp_path / "base",
        max_rows_per_file=2,
    )
    ds.initialize_mem_wal()
    with ds.mem_wal_writer(str(uuid.uuid4())) as writer:
        writer.put(rows([1, 3, 7], ["n", "w", "m"]))
        writer.delete(pa.table({"id": [2]}))
        writer.flush()
        writer.put(rows([1, 8], ["a", None]))
        writer.delete(pa.table({"id": [3]}))

        order = [ColumnOrdering("name", ascending=False, nulls_first=False), "id"]
        # Published order: 3(w), 1(n), 4/5/7(m), 6(NULL).
        published = LsmScanner.latest(lance.dataset(ds.uri))
        page = published.order_by(order).limit(2, 1).to_table()
        assert page["id"].to_pylist() == [1, 4]
        # Writer order: 4/5/7(m), 1(a), 6/8(NULL).
        scanner = writer.lsm_scanner()
        assert scanner.order_by(iter(order)) is scanner
        assert scanner.limit(2, 1).to_reader().read_all()["id"].to_pylist() == [5, 7]
        scanner.filter("id IN (8, 7, 6, 5, 4, 3, 2, 1, 1)").limit(3)
        assert scanner.to_table()["id"].to_pylist() == [4, 5, 7]
        assert scanner.limit(2, 1).to_table()["id"].to_pylist() == [5, 7]
        ascending = scanner.order_by(["name", "id"]).limit().to_table()
        assert ascending["id"].to_pylist() == [1, 4, 5, 7, 6, 8]
        first = [ColumnOrdering("name", nulls_first=True), "id"]
        assert scanner.order_by(first).limit(2).to_table()["id"].to_pylist() == [6, 8]


@pytest.mark.parametrize("nested", [False, True])
def test_shard_writer_takes_a_dictionary_with_unreachable_entries(tmp_path, nested):
    def rows(ids, entries):
        tags = pa.DictionaryArray.from_arrays(
            pa.array([i % 10 for i in ids], pa.int8()),
            pa.array([f"tag-{i}" for i in range(entries)]),
        )
        if nested:
            tags = pa.ListArray.from_arrays(range(len(ids) + 1), tags)
        blobs = lance.blob_array([b"blob"] * len(ids))
        schema = pa.schema(
            [
                pa.field("id", pa.int64(), nullable=False, metadata=_PK_META),
                pa.field("tag", tags.type),
                lance.blob_field("blob"),
            ]
        )
        return pa.Table.from_arrays(
            [pa.array(ids, pa.int64()), tags, blobs], schema=schema
        )

    ds = lance.write_dataset(rows([0], 10), tmp_path, data_storage_version="2.2")
    ds.initialize_mem_wal()
    with ds.mem_wal_writer(str(uuid.uuid4())) as writer:
        # An int8 key addresses 128 entries.
        writer.put(rows([11, 12], 130))
        read = writer.lsm_scanner().filter("id >= 12").project(["tag"]).to_table()
    expected = [["tag-2"]] if nested else ["tag-2"]
    assert read["tag"].to_pylist() == expected


def test_lsm_scanner_order_by_validation(tmp_path):
    ds = _mem_wal_dataset(tmp_path)
    scanner = LsmScanner.from_snapshots(ds, []).project(["id"])
    with pytest.raises(TypeError, match="list of column names or ColumnOrdering"):
        scanner.order_by("name")
    with pytest.raises(TypeError, match="must contain column names or ColumnOrdering"):
        scanner.order_by([1])
    scanner.order_by(["name"])
    assert scanner.count_rows() == 3
    with pytest.raises(OSError, match="not in the scan projection"):
        scanner.to_table()
    assert scanner.order_by(None).to_table().num_rows == 3
    with pytest.raises(ValueError, match="order_by column 'missing' not found"):
        scanner.order_by(["missing"])


def test_lsm_scanner_full_text_search_with_memtables(tmp_path):
    schema = pa.schema(
        [
            pa.field("id", pa.int64(), nullable=False, metadata=_PK_META),
            pa.field("c", pa.utf8()),
        ]
    )
    ds = lance.write_dataset(
        pa.table({"id": [0], "c": ["def getUserName(): pass"]}, schema=schema),
        tmp_path / "base",
        schema=schema,
    )
    ds.create_scalar_index(
        "c",
        "INVERTED",
        analyzer="code",
        split_identifiers=True,
        with_position=True,
        name="c_idx",
    )
    ds.initialize_mem_wal(maintained_indexes=["c_idx"], unsharded=True)
    query = MatchQuery("user", "c")

    assert ds.to_table(full_text_query=query)["id"].to_pylist() == [0]

    shard_id = str(uuid.uuid4())
    with ds.mem_wal_writer(shard_id) as writer:
        writer.put(
            pa.table(
                {
                    "id": [1, 2],
                    "c": ["fn parseUserName(x: &str)", "fn unrelated()"],
                },
                schema=schema,
            )
        )
        scanner = writer.lsm_scanner()
        with pytest.raises(TypeError, match="FullTextQuery.*str"):
            scanner.full_text_search("user")  # type: ignore[arg-type]
        assert scanner.full_text_search(query) is scanner
        with pytest.raises(OSError, match="order_by with vector or full-text search"):
            scanner.order_by(["id"]).to_table()
        scanner.order_by([])
        hits = scanner.with_row_address().with_memtable_gen().project(["id"]).to_table()
        columns = ["id", "_rowaddr", "_memtable_gen"]
        active = hits.select(columns).sort_by("id")
        expected = (
            writer.lsm_scanner()
            .filter("id < 2")
            .with_row_address()
            .with_memtable_gen()
            .to_table()
            .select(columns)
            .sort_by("id")
        )
        assert active.equals(expected)
        assert active["id"].to_pylist() == [0, 1]
        assert active["_rowaddr"].to_pylist() == [0, None]
        assert active["_memtable_gen"][0].as_py() == 0
        assert active["_memtable_gen"][1].as_py() > 0
        assert hits["_score"].null_count == 0
        empty = scanner.limit(0).to_table()
        assert empty.num_rows == 0
        assert empty.schema == hits.schema

    # The old generation has no physical value for this filter-only column.
    ds.add_columns(pa.field("_memtable_gen", pa.int64()))
    with ds.mem_wal_writer(shard_id) as writer:
        flushed = (
            writer.lsm_scanner()
            .with_memtable_gen()
            .filter("_memtable_gen IS NULL")
            .project(["id", "_rowaddr"])
            .full_text_search(query)
            .to_table()
        )
        assert flushed.select(columns).sort_by("id").equals(active)


def test_lsm_row_search_preserves_metadata_named_data_columns(tmp_path):
    # Both names are legal data fields. Only list-element search produces
    # coordinates, and a plain scan keeps an explicitly projected data field
    # when it shares the generation tag's name.
    schema = pa.schema(
        [
            pa.field("id", pa.int64(), nullable=False, metadata=_PK_META),
            pa.field("text", pa.string()),
            pa.field("_doc_index", pa.string()),
            pa.field("_memtable_gen", pa.string()),
        ]
    )
    rows = pa.table(
        {"id": [0], "text": ["user"], "_doc_index": ["doc"], "_memtable_gen": ["gen"]},
        schema=schema,
    )
    ds = lance.write_dataset(rows, tmp_path / "base")
    ds.create_scalar_index("text", "INVERTED", name="text_idx")
    ds.initialize_mem_wal(maintained_indexes=["text_idx"], unsharded=True)
    with ds.mem_wal_writer(str(uuid.uuid4())) as writer:
        query = MatchQuery("user", "text")
        columns = ["_doc_index", "_memtable_gen"]
        plain = writer.lsm_scanner().project(columns).with_memtable_gen().to_table()
        hits = (
            writer.lsm_scanner()
            .project(columns)
            .with_memtable_gen()
            .full_text_search(query)
            .to_table()
        )
        assert hits.select(columns).equals(plain.select(columns))
        assert hits.select(columns).to_pylist() == [
            {"_doc_index": "doc", "_memtable_gen": "gen"}
        ]


@pytest.mark.parametrize("key", ["_doc_index", "_score"])
def test_lsm_element_search_rejects_computed_column_named_primary_key(tmp_path, key):
    schema = pa.schema(
        [
            pa.field(key, pa.int64(), nullable=False, metadata=_PK_META),
            pa.field("tags", pa.list_(pa.string())),
        ]
    )
    rows = pa.table({key: [1], "tags": [["user"]]}, schema=schema)
    ds = lance.write_dataset(rows, tmp_path / "base")
    granularity = DocumentGranularity.LIST_ELEMENT
    ds.create_scalar_index(
        "tags", "INVERTED", name="tags_idx", document_granularity=granularity
    )
    ds.initialize_mem_wal(maintained_indexes=["tags_idx"], unsharded=True)
    query = MatchQuery("user", "tags", document_granularity=granularity)
    with ds.mem_wal_writer(str(uuid.uuid4())) as writer:
        with pytest.raises(
            OSError, match=f"primary key and a computed column named {key}"
        ):
            writer.lsm_scanner().full_text_search(query).to_table()


def test_lsm_element_search_preserves_coordinates_after_flush(tmp_path):
    # A stored field can even have the same name and type as the computed one.
    coordinates = pa.list_(pa.field("item", pa.uint32(), nullable=False))
    schema = pa.schema(
        [
            pa.field("id", pa.int64(), nullable=False, metadata=_PK_META),
            pa.field("tags", pa.list_(pa.string())),
            pa.field("_doc_index", coordinates, nullable=False),
            pa.field("_score", pa.float32()),
        ]
    )
    ds = lance.write_dataset(
        pa.table(
            {
                "id": [0],
                "tags": [["other", "user"]],
                "_doc_index": [[42]],
                "_score": [42.0],
            },
            schema=schema,
        ),
        tmp_path / "base",
    )
    granularity = DocumentGranularity.LIST_ELEMENT
    ds.create_scalar_index(
        "tags", "INVERTED", name="tags_idx", document_granularity=granularity
    )
    ds.initialize_mem_wal(maintained_indexes=["tags_idx"], unsharded=True)
    shard_id = str(uuid.uuid4())
    with ds.mem_wal_writer(shard_id) as writer:
        writer.put(
            pa.table(
                {"id": [1], "tags": [["user"]], "_doc_index": [[43]], "_score": [43.0]},
                schema=schema,
            )
        )
    with ds.mem_wal_writer(shard_id) as writer:
        hits = (
            writer.lsm_scanner()
            .full_text_search(
                MatchQuery("user", "tags", document_granularity=granularity)
            )
            .project(["id", "`_doc_index`", "_doc_index", "_score"])
            .to_table()
            .sort_by("id")
        )
    assert hits["id"].to_pylist() == [0, 1]
    assert hits.column_names.count("_doc_index") == 1
    assert hits["_doc_index"].to_pylist() == [[1], [0]]
    assert all(
        score is not None and 0 < score < 42 for score in hits["_score"].to_pylist()
    )


@pytest.mark.parametrize("column", ["_score", "_doc_index"])
def test_lsm_fts_filter_on_column_added_after_flush(tmp_path, column):
    coordinates = pa.list_(pa.field("item", pa.uint32(), nullable=False))
    field = pa.field(column, pa.float32() if column == "_score" else coordinates)
    schema = pa.schema(
        [
            pa.field("id", pa.int64(), nullable=False, metadata=_PK_META),
            pa.field("tags", pa.list_(pa.string())),
        ]
    )
    ds = lance.write_dataset(
        pa.table({"id": [1], "tags": [["user"]]}, schema=schema), tmp_path / "base"
    )
    granularity = DocumentGranularity.LIST_ELEMENT
    ds.create_scalar_index(
        "tags", "INVERTED", name="fts", document_granularity=granularity
    )
    ds.initialize_mem_wal(maintained_indexes=["fts"], unsharded=True)
    shard_id = str(uuid.uuid4())
    with ds.mem_wal_writer(shard_id) as writer:
        writer.put(
            pa.table(
                {"id": [2, 3], "tags": [["other", "user user user"], ["other"] * 8]},
                schema=schema,
            )
        )
    ds.add_columns(field)

    with ds.mem_wal_writer(shard_id) as writer:
        writer.put(
            pa.table(
                {
                    "id": [4],
                    "tags": [["user"]],
                    column: [42.0 if column == "_score" else [42]],
                },
                schema=schema.append(field),
            )
        )
        query = MatchQuery("user", "tags", document_granularity=granularity)

        def scan():
            return writer.lsm_scanner().project(["id"]).full_text_search(query)

        hits = scan().to_table()
        assert sorted(hits["id"].to_pylist()) == [1, 2, 4]
        assert hits["id"][0].as_py() == 2
        assert hits["_doc_index"][0].as_py() == [1]
        assert hits["_score"][0].as_py() > hits["_score"][1].as_py() > 0

        # Both older sources predate the physical field. Their FTS outputs
        # keep the scores and coordinates from the unfiltered query.
        older = hits.filter(pc.not_equal(hits["id"], 4))
        missing = scan().filter(f"{column} IS NULL")
        assert missing.to_table().equals(older)
        assert missing.limit(1).to_table().equals(older.slice(0, 1))
        present = scan().filter(f"{column} IS NOT NULL").to_table()
        assert present.equals(hits.filter(pc.equal(hits["id"], 4)))


def test_lsm_fts_filter_on_stored_score_and_missing_label(tmp_path):
    schema = pa.schema(
        [
            pa.field("id", pa.int64(), nullable=False, metadata=_PK_META),
            pa.field("text", pa.string()),
            pa.field("_score", pa.float32()),
        ]
    )
    ds = lance.write_dataset(
        pa.table({"id": [0], "text": ["other"], "_score": [0.0]}, schema=schema),
        tmp_path / "base",
    )
    ds.create_scalar_index("text", "INVERTED", name="fts")
    ds.initialize_mem_wal(maintained_indexes=["fts"], unsharded=True)
    shard_id = str(uuid.uuid4())
    with ds.mem_wal_writer(shard_id) as writer:
        writer.put(
            pa.table(
                {"id": [1, 2], "text": ["user user", "user"], "_score": [None, -1.0]},
                schema=schema,
            )
        )
    ds.add_columns(pa.field("label", pa.string()))

    with ds.mem_wal_writer(shard_id) as writer:
        query = MatchQuery("user", "text")
        hits = (
            writer.lsm_scanner()
            .full_text_search(query)
            .filter("_score IS NOT NULL AND label IS NULL")
            .project(["id"])
            .limit(1)
            .to_table()
        )
    assert hits["id"].to_pylist() == [2]
    assert hits["_score"][0].as_py() > 0


def test_shard_writer_view_columns(tmp_path):
    schema = pa.schema(
        [
            pa.field("id", pa.int64(), nullable=False, metadata=_PK_META),
            pa.field("name", pa.string_view()),
            pa.field("data", pa.binary_view()),
        ]
    )
    rows = pa.table(
        {
            "id": [1, 2, 3, 4],
            "name": ["base", "short", "a longer string stored out of line", None],
            "data": [b"base", b"", b"\xff\x00abcdefghijklmn", None],
        },
        schema=schema,
    )
    ds = lance.write_dataset(rows.slice(0, 1), tmp_path / "base")
    ds.initialize_mem_wal()
    expected = rows.cast(ds.schema)
    with ds.mem_wal_writer(
        str(uuid.uuid4()), durable_write=True, max_wal_buffer_size=1
    ) as writer:
        writer.put(rows.slice(1))
        assert writer.lsm_scanner().to_table().sort_by("id") == expected
        writer.flush()
        assert LsmScanner.latest(ds).to_table().sort_by("id") == expected


def test_lsm_scanner_json_column(tmp_path):
    """Every LsmScanner read method returns a JSON column as Arrow JSON, the
    same as Dataset.to_table, not as Lance's stored JSONB bytes. A writer
    takes Arrow JSON back, at the top level and inside a struct or a list."""
    json_type = pa.json_(pa.utf8())
    schema = pa.schema(
        [
            pa.field("id", pa.int64(), nullable=False, metadata=_PK_META),
            pa.field("doc", json_type),
            pa.field("payload", pa.struct([pa.field("doc", json_type)])),
            pa.field("items", pa.list_(json_type)),
        ]
    )

    def rows(ids, docs, schema):
        docs = pa.array(docs, json_type)
        payload = pa.StructArray.from_arrays(
            [docs], fields=[schema.field("payload").type.field(0)]
        )
        items = pa.ListArray.from_arrays(list(range(len(ids) + 1)), docs)
        columns = [pa.array(ids, pa.int64()), docs, payload, items]
        return pa.Table.from_arrays(columns, schema=schema)

    data = rows([1, 2], ['{"a": 1}', '{"b": 2}'], schema)
    base_ds = lance.write_dataset(data, str(tmp_path / "base"), schema=schema)
    base_ds.initialize_mem_wal()
    snap = ShardSnapshot(str(uuid.uuid4())).with_current_generation(1)

    expected = base_ds.to_table().sort_by("id")
    assert expected.schema.field("doc").type == json_type
    assert expected.schema.field("payload").type.field(0).type == json_type
    assert expected.schema.field("items").type.value_type == json_type

    def scanner():
        return LsmScanner.from_snapshots(base_ds, [snap])

    assert scanner().to_table().sort_by("id") == expected
    assert pa.Table.from_batches(scanner().to_batches()).sort_by("id") == expected
    assert scanner().count_rows() == 2

    with base_ds.mem_wal_writer(
        str(uuid.uuid4()), durable_write=True, max_wal_buffer_size=1
    ) as writer:
        writer.put(base_ds.to_table())
        extra = rows([3, 4], ['{"c":3}', None], base_ds.schema)
        writer.put(extra)
        combined = pa.concat_tables([expected, extra])
        assert writer.lsm_scanner().to_table().sort_by("id") == combined
        writer.flush()
        assert LsmScanner.latest(base_ds).to_table().sort_by("id") == combined


def test_shard_writer_flush_publishes_pending_writes(tmp_path):
    ds = _mem_wal_dataset(tmp_path)
    ds.initialize_mem_wal()

    def read_latest():
        return LsmScanner.latest(lance.dataset(ds.uri)).to_table().sort_by("id")

    with ds.mem_wal_writer(
        str(uuid.uuid4()), durable_write=True, max_wal_buffer_size=1
    ) as writer:
        base = _lookup_table([1, 2, 3], "base")
        batch = _lookup_table([4, 5], "first")
        writer.put(batch)
        expected = pa.concat_tables([base, batch])
        assert writer.lsm_scanner().to_table().sort_by("id") == expected
        assert read_latest() == base

        writer.flush()
        assert read_latest() == expected
        assert len(ds.mem_wal_shard_snapshots()[0].sstables) == 1
        writer.flush()
        assert len(ds.mem_wal_shard_snapshots()[0].sstables) == 1

        writer.delete(pa.table({"id": [4]}))
        writer.put(_lookup_table([5, 6], "second"))
        assert read_latest() == expected
        writer.flush()
        assert read_latest() == pa.concat_tables(
            [base, _lookup_table([5, 6], "second")]
        )
        assert ds.count_rows() == len(base)

    with pytest.raises(OSError, match="already closed"):
        writer.flush()


def test_shard_writer_lsm_scanner_includes_own_sstables(tmp_path):
    ds_path = str(tmp_path / "base")
    shard_id = str(uuid.uuid4())
    ds = lance.write_dataset(_lookup_table([0], "base"), ds_path, schema=_LOOKUP_SCHEMA)
    ds.initialize_mem_wal()

    with ds.mem_wal_writer(
        shard_id,
        durable_write=True,
        max_wal_buffer_size=1,
        max_wal_flush_interval_ms=10,
        max_memtable_batches=1,
    ) as writer:
        writer.put(_lookup_table([1, 2], "writer"))

        deadline = time.time() + 5
        while True:
            table = writer.lsm_scanner().to_table()
            name_by_id = {row["id"]: row["name"] for row in table.to_pylist()}
            if name_by_id.get(1) == "writer_1" and name_by_id.get(2) == "writer_2":
                break
            if time.time() >= deadline:
                assert False, "writer.lsm_scanner() did not include SSTable writer rows"
            time.sleep(0.05)


def test_shard_writer_lsm_scanner_skips_compacted_sstables(tmp_path):
    # Two writers upsert the same key, and a compactor merges both SSTables
    # into the base table. A writer reopened on that base must read the newer
    # base value, not its own SSTable, which its manifest still lists.
    ds_path = str(tmp_path / "base")
    ds = lance.write_dataset(_lookup_table([0], "base"), ds_path, schema=_LOOKUP_SCHEMA)
    ds.initialize_mem_wal()
    dir_id = ds.mem_wal_index_details()["dir_id"]
    shard_a, shard_b = str(uuid.uuid4()), str(uuid.uuid4())
    with ds.mem_wal_writer(shard_a) as writer:
        writer.put(_lookup_table([1], "a"))
    with lance.dataset(ds_path).mem_wal_writer(shard_b) as writer:
        writer.put(_lookup_table([1], "b"))

    for shard_id, prefix in ((shard_a, "a"), (shard_b, "b")):
        (
            lance.dataset(ds_path)
            .merge_insert("id")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .mark_sstables_as_compacted([CompactedSsTable(shard_id, 1)], dir_id)
            .execute(_lookup_table([1], prefix))
        )

    with lance.dataset(ds_path).mem_wal_writer(shard_a) as writer:
        rows = writer.lsm_scanner().to_table().sort_by("id").to_pylist()
    assert rows == [{"id": 0, "name": "base_0"}, {"id": 1, "name": "b_1"}]


def test_shard_writer_lsm_scanner_reads_frozen_memtables(tmp_path):
    """A row is readable from the moment ``put`` returns.

    ``max_memtable_batches=1`` seals the MemTable on every put, so each row
    spends time in a frozen MemTable: no longer the active one, not yet an
    SSTable. The scanner must read that state too.
    """
    ds_path = str(tmp_path / "base")
    shard_id = str(uuid.uuid4())
    ds = lance.write_dataset(_lookup_table([0], "base"), ds_path, schema=_LOOKUP_SCHEMA)
    ds.initialize_mem_wal()

    with ds.mem_wal_writer(
        shard_id,
        durable_write=True,
        max_wal_buffer_size=1,
        max_wal_flush_interval_ms=10,
        max_memtable_batches=1,
    ) as writer:
        for row_id in range(1, 9):
            writer.put(_lookup_table([row_id], "writer"))
            table = writer.lsm_scanner().to_table()
            assert sorted(table["id"].to_pylist()) == list(range(row_id + 1))


@pytest.mark.parametrize("source", ["dataset", "scanner", "reader"])
def test_shard_writer_takes_lance_sources(tmp_path, source):
    # Reading a Lance stream inside `put` or `delete` used to crash the process.
    ds = lance.write_dataset(
        _lookup_table([1, 2, 3], "base"), tmp_path / "base", schema=_LOOKUP_SCHEMA
    )
    ds.initialize_mem_wal()

    def lance_source(name, ids):
        src = lance.write_dataset(
            _lookup_table(ids, name), tmp_path / name, schema=_LOOKUP_SCHEMA
        )
        return {
            "dataset": lambda: src,
            "scanner": src.scanner,
            "reader": lambda: src.scanner(batch_size=1).to_reader(),
        }[source]()

    with ds.mem_wal_writer(str(uuid.uuid4())) as writer:
        writer.put(lance_source("new", [3, 4]))
        writer.delete(lance_source("old", [2]))
        table = writer.lsm_scanner().to_table()

    rows = {row["id"]: row["name"] for row in table.to_pylist()}
    assert rows == {1: "base_1", 3: "new_3", 4: "new_4"}


def test_shard_writer_delete_binding_masks_base_row(tmp_path):
    ds_path = str(tmp_path / "base")
    shard_id = str(uuid.uuid4())
    ds = lance.write_dataset(
        _lookup_table([1, 2, 3], "base"), ds_path, schema=_LOOKUP_SCHEMA
    )
    ds.initialize_mem_wal()

    delete_keys = pa.table({"id": pa.array([2], type=pa.int64())})

    with ds.mem_wal_writer(
        shard_id,
        durable_write=True,
        max_wal_buffer_size=1,
        max_wal_flush_interval_ms=10,
    ) as writer:
        writer.put(_lookup_table([4], "writer"))
        writer.delete(delete_keys)
        table = writer.lsm_scanner().to_table()

    rows = {row["id"]: row["name"] for row in table.to_pylist()}
    assert rows[1] == "base_1"
    assert 2 not in rows, "deleted base row should be masked by the tombstone"
    assert rows[3] == "base_3"
    assert rows[4] == "writer_4"


@pytest.mark.parametrize("operation", ["put", "delete"])
@pytest.mark.parametrize("max_bytes", [1, 2 * 128 * 1024 + 16 * 1024])
def test_shard_writer_reader_byte_limit(tmp_path, operation, max_bytes):
    ds = lance.write_dataset(_lookup_table([0], "base"), tmp_path / "base")
    ds.initialize_mem_wal()
    batch_bytes = 128 * 1024
    generated = 0
    baseline = pa.total_allocated_bytes()
    peak_bytes = 0

    def batches():
        nonlocal generated, peak_bytes
        for i in range(20):
            # Fresh Arrow allocations make retention observable without relying
            # on RSS or allocating a large fixture. Delete must bound ignored
            # non-key columns too.
            batch = pa.record_batch(
                [pa.array([i], pa.int64()), pa.array(["x" * batch_bytes])],
                schema=_LOOKUP_SCHEMA,
            )
            generated += 1
            peak_bytes = max(peak_bytes, pa.total_allocated_bytes() - baseline)
            yield batch

    reader = pa.RecordBatchReader.from_batches(_LOOKUP_SCHEMA, batches())
    with ds.mem_wal_writer(str(uuid.uuid4())) as writer:
        with pytest.raises(OSError, match=f"exceeds max_bytes={max_bytes}"):
            getattr(writer, operation)(reader, max_bytes=max_bytes)
        assert generated == (1 if max_bytes == 1 else 3)
        assert peak_bytes <= max_bytes + 2 * batch_bytes + 4096
        assert writer.stats()["put_count"] == 0
        assert writer.lsm_scanner().to_table() == _lookup_table([0], "base")


@pytest.mark.parametrize("operation", ["put", "delete"])
@pytest.mark.parametrize(
    "slice_kind", ["array", "buffer", "dictionary", "nested", "list", "large_list"]
)
def test_shard_writer_reader_retained_parent_limit(tmp_path, operation, slice_kind):
    max_bytes = 64 * 1024
    dictionary_type = pa.dictionary(pa.int8(), pa.string())
    name_type = {
        "array": pa.string(),
        "buffer": pa.string(),
        "dictionary": dictionary_type,
        "nested": pa.struct([("value", dictionary_type)]),
        "list": pa.list_(pa.string()),
        "large_list": pa.large_list(pa.string()),
    }[slice_kind]
    schema = pa.schema([_LOOKUP_SCHEMA.field("id"), pa.field("name", name_type)])
    base_name = {"value": "base"} if slice_kind == "nested" else "base"
    if slice_kind in ("list", "large_list"):
        base_name = ["base"]
    base = pa.table({"id": [0], "name": [base_name]}, schema=schema)
    ds = lance.write_dataset(base, tmp_path / "base")
    ds.initialize_mem_wal()
    parent_bytes = 128 * 1024
    generated = 0
    baseline = pa.total_allocated_bytes()
    peak_bytes = 0

    def batches():
        nonlocal generated, peak_bytes
        for i in range(12):
            if slice_kind == "buffer":
                parent = pa.allocate_buffer(parent_bytes)
                memoryview(parent).cast("B")[:5] = b"small"
                names = pa.Array.from_buffers(
                    pa.string(),
                    1,
                    [
                        None,
                        pa.array([0, 5], pa.int32()).buffers()[1],
                        parent.slice(0, 5),
                    ],
                )
                del parent
            elif slice_kind in ("list", "large_list"):
                names = pa.array(
                    [["x" * parent_bytes], ["small"], ["unused"]], type=name_type
                ).slice(1, 1)
            else:
                # A nonzero offset must not copy or charge the discarded prefix.
                names = pa.array(["x" * parent_bytes, "small"]).slice(1, 1)
                if slice_kind in ("dictionary", "nested"):
                    names = pa.DictionaryArray.from_arrays(
                        pa.array([0], pa.int8()), names
                    )
                if slice_kind == "nested":
                    names = pa.StructArray.from_arrays([names], names=["value"])
            batch = pa.record_batch([pa.array([i + 1], pa.int64()), names], schema)
            generated += 1
            peak_bytes = max(peak_bytes, pa.total_allocated_bytes() - baseline)
            yield batch
        raise ValueError("reader exhausted")

    reader = pa.RecordBatchReader.from_batches(schema, batches())
    with ds.mem_wal_writer(str(uuid.uuid4())) as writer:
        with pytest.raises(ValueError, match="reader exhausted"):
            getattr(writer, operation)(reader, max_bytes=max_bytes)
        # The owned copies must release the complete parents of tiny slices.
        # Allow overlap between the producer's previous and incoming batches.
        assert peak_bytes <= max_bytes + 2 * parent_bytes + 4096
        assert generated == 12
        assert writer.stats()["put_count"] == 0


@pytest.mark.parametrize("operation", ["put", "delete"])
@pytest.mark.parametrize(
    "layout", ["key", "primitive", "validity", "dictionary", "nested"]
)
@pytest.mark.parametrize("reader_error", [False, True])
def test_shard_writer_reader_foreign_owners(tmp_path, operation, layout, reader_error):
    name_type = {
        "key": pa.string(),
        "primitive": pa.int64(),
        "validity": pa.int64(),
        "dictionary": pa.dictionary(pa.int8(), pa.int64()),
        "nested": pa.struct([("value", pa.dictionary(pa.int8(), pa.int64()))]),
    }[layout]
    schema = pa.schema([_LOOKUP_SCHEMA.field("id"), pa.field("name", name_type)])
    base_name = "base" if layout == "key" else {"value": 0} if layout == "nested" else 0
    base = pa.table({"id": [0], "name": [base_name]}, schema=schema)
    ds = lance.write_dataset(base, tmp_path / "base")
    ds.initialize_mem_wal()
    owner_bytes = 128 * 1024
    owners = []
    expected = base.to_pylist()
    peak_bytes = 0

    def batches():
        nonlocal peak_bytes
        for i in range(12):
            parent = np.arange(owner_bytes // 8, dtype=np.int64)
            owners.append(weakref.ref(parent))
            # A nonzero view offset also checks that copying preserves values.
            values = pa.array(parent[1:4])
            ids = pa.array([3 * i + 1, 3 * i + 2, 3 * i + 3], pa.int64())
            if layout == "key":
                parent[1:4] = [3 * i + 1, 3 * i + 2, 3 * i + 3]
                ids, values = values, pa.array(["small"] * 3)
            elif layout == "validity":
                parent = np.full(owner_bytes, 0b00000101, dtype=np.uint8)
                owners.append(weakref.ref(parent))
                values = pa.Array.from_buffers(
                    pa.int64(), 3, [pa.py_buffer(parent[:1]), values.buffers()[1]]
                )
            elif layout in ("dictionary", "nested"):
                values = pa.DictionaryArray.from_arrays(
                    pa.array([1, 0, 2], pa.int8()), values
                )
                if layout == "nested":
                    values = pa.StructArray.from_arrays([values], names=["value"])
            batch = pa.record_batch([ids, values], schema=schema)
            del parent
            expected.extend(batch.to_pylist())
            # Weak references observe foreign allocations without retaining them.
            peak_bytes = max(
                peak_bytes,
                sum(
                    owner.nbytes
                    for ref in owners
                    for owner in [ref()]
                    if owner is not None
                ),
            )
            yield batch
        if reader_error:
            raise ValueError("reader failed")

    reader = pa.RecordBatchReader.from_batches(schema, batches())
    with ds.mem_wal_writer(str(uuid.uuid4())) as writer:
        if reader_error:
            with pytest.raises(ValueError, match="reader failed"):
                getattr(writer, operation)(reader, max_bytes=64 * 1024)
            assert writer.stats()["put_count"] == 0
        else:
            getattr(writer, operation)(reader, max_bytes=64 * 1024)
        # Allow previous/incoming producer overlap, including validity owners.
        incoming_bytes = owner_bytes * (2 if layout == "validity" else 1)
        assert peak_bytes <= 64 * 1024 + 2 * incoming_bytes + 4096
        assert all(ref() is None for ref in owners)
        actual = writer.lsm_scanner().to_table().to_pylist()
        expected = (
            expected if operation == "put" and not reader_error else base.to_pylist()
        )
        assert sorted(actual, key=lambda row: row["id"]) == expected


@pytest.mark.parametrize("operation", ["put", "delete"])
@pytest.mark.parametrize("limit", ["max_memtable_rows", "max_memtable_batches"])
def test_shard_writer_reader_memtable_limit(tmp_path, operation, limit):
    ds = lance.write_dataset(_lookup_table([0], "base"), tmp_path / "base")
    ds.initialize_mem_wal()
    generated = 0

    def batches():
        nonlocal generated
        for i in range(10):
            generated += 1
            yield _lookup_table([i], "input").to_batches()[0]

    reader = pa.RecordBatchReader.from_batches(_LOOKUP_SCHEMA, batches())
    with ds.mem_wal_writer(str(uuid.uuid4()), **{limit: 2}) as writer:
        with pytest.raises(OSError, match=f"exceeds {limit}=2"):
            getattr(writer, operation)(reader)
        assert generated == 3
        assert writer.stats()["put_count"] == 0


@pytest.mark.parametrize("operation", ["put", "delete"])
@pytest.mark.parametrize("reader_error", [None, ValueError, KeyboardInterrupt])
def test_shard_writer_reader_atomicity(tmp_path, operation, reader_error):
    ds = lance.write_dataset(_lookup_table([0, 1], "base"), tmp_path / "base")
    ds.initialize_mem_wal()

    def batches():
        yield _lookup_table([0], "input").to_batches()[0]
        if reader_error is not None:
            raise reader_error("reader failed")
        yield _lookup_table([1], "input").to_batches()[0]

    reader = pa.RecordBatchReader.from_batches(_LOOKUP_SCHEMA, batches())
    with ds.mem_wal_writer(str(uuid.uuid4())) as writer:
        if reader_error is not None:
            with pytest.raises(reader_error, match="reader failed"):
                getattr(writer, operation)(reader, max_bytes=1024 * 1024)
            expected = _lookup_table([0, 1], "base")
            assert writer.stats()["put_count"] == 0
        else:
            getattr(writer, operation)(reader, max_bytes=1024 * 1024)
            expected = (
                _lookup_table([0, 1], "input")
                if operation == "put"
                else _lookup_table([], "base")
            )
            assert writer.stats()["put_count"] == 1
        assert writer.lsm_scanner().to_table().sort_by("id") == expected


@pytest.mark.parametrize("operation", ["put", "delete"])
def test_shard_writer_reader_validation_before_consumption(tmp_path, operation):
    ds = lance.write_dataset(_lookup_table([0], "base"), tmp_path / "base")
    ds.initialize_mem_wal()

    def batches():
        raise AssertionError("reader should not be consumed")
        yield

    reader = pa.RecordBatchReader.from_batches(_LOOKUP_SCHEMA, batches())
    writer = ds.mem_wal_writer(str(uuid.uuid4()))
    with pytest.raises(OSError, match="max_bytes must be positive"):
        getattr(writer, operation)(reader, max_bytes=0)
    writer.close()
    with pytest.raises(OSError, match="already closed"):
        getattr(writer, operation)(reader)


_VDIM = 4  # matches Rust test fixture dimension


def _vector_search_schema():
    """Schema for vector-search tests: id (int32 PK) + vector column."""
    pk_meta = {"lance-schema:unenforced-primary-key": "true"}
    return pa.schema(
        [
            pa.field("id", pa.int32(), nullable=False, metadata=pk_meta),
            pa.field("vector", pa.list_(pa.float32(), _VDIM)),
        ]
    )


def _vector_search_table(ids):
    """Build a table with deterministic vectors matching the Rust fixture.

    For id=N the vector is [N*0.1, N*0.1+0.1, N*0.1+0.2, N*0.1+0.3].
    """
    flat = []
    for i in ids:
        base = i * 0.1
        flat.extend([base, base + 0.1, base + 0.2, base + 0.3])
    storage = pa.array(flat, type=pa.float32())
    vectors = pa.FixedSizeListArray.from_arrays(storage, _VDIM)
    return pa.table(
        {"id": pa.array(ids, pa.int32()), "vector": vectors},
        schema=_vector_search_schema(),
    )


def test_lsm_scanner_nearest_reads_unpublished_vectors(tmp_path):
    def rows(ids, eligible):
        return _vector_search_table(ids).append_column("eligible", pa.array(eligible))

    ds = lance.write_dataset(
        rows([10, 20, 30], [False, True, True]), tmp_path / "vec", max_rows_per_file=1
    )
    ds.initialize_mem_wal()
    query = pa.array([0.0, 0.1, 0.2, 0.3], type=pa.float32())

    def search(scanner):
        return scanner.project(["id"]).filter("eligible").nearest("vector", query, k=2)

    with ds.mem_wal_writer(
        str(uuid.uuid4()), durable_write=True, max_wal_buffer_size=1
    ) as writer:
        writer.put(rows([1, 2], [True, True]))
        writer.flush()
        # Both old SSTable hits must be shadowed, even though the update fails
        # the filter and the tombstone has no vector to score.
        writer.put(rows([0, 1], [True, False]))
        writer.delete(pa.table({"id": pa.array([2], type=pa.int32())}))

        published = search(LsmScanner.latest(lance.dataset(ds.uri)))
        assert published.to_table()["id"].to_pylist() == [1, 2]
        scanner = search(writer.lsm_scanner())
        hits = scanner.to_table()
        # Exact squared L2 distances for the eligible live IDs 0, 20 and 30
        # are 0, 16 and 36 respectively.
        assert hits.column_names == ["id", "_distance"]
        assert hits["id"].to_pylist() == [0, 20]
        assert hits["_distance"].to_pylist() == pytest.approx([0.0, 16.0])

        metadata = scanner.with_row_address().with_memtable_gen().to_table()
        assert metadata["_rowaddr"].to_pylist() == [None, 1 << 32]
        assert metadata["_memtable_gen"].to_pylist() == [2, 0]
        page = scanner.nearest("vector", query, k=1).limit(1, offset=1).to_table()
        assert page.equals(metadata.slice(1, 1))

        writer.flush()
        assert search(writer.lsm_scanner()).to_table().equals(hits)
        assert search(LsmScanner.latest(lance.dataset(ds.uri))).to_table().equals(hits)
        assert published.to_table()["id"].to_pylist() == [1, 2]


def test_lsm_scanner_nearest_invalid_query(tmp_path):
    ds = lance.write_dataset(_vector_search_table([10, 20, 30]), tmp_path / "vec")
    scanner = LsmScanner.from_snapshots(ds, []).project(["id"])
    query = pa.array([1.0] * _VDIM, type=pa.float32())
    assert scanner.nearest("vector", query, k=1, metric="dot") is scanner
    with pytest.raises(ValueError, match="k must be positive"):
        scanner.nearest("vector", query, k=0)
    with pytest.raises(ValueError, match="non-zero length"):
        scanner.nearest("vector", query.slice(0, 0))
    with pytest.raises(ValueError, match="non-null"):
        scanner.nearest("vector", pa.array([None] * _VDIM, type=pa.float32()))
    with pytest.raises(ValueError, match="manhattan"):
        scanner.nearest("vector", query, metric="manhattan")
    exact = ds.to_table(
        columns=["id", "_distance"],
        nearest={
            "column": "vector",
            "q": query,
            "k": 1,
            "metric": "dot",
            "use_index": False,
        },
    )
    assert scanner.to_table().equals(exact)

    with pytest.raises(OSError, match="dimension 3 does not match column dimension 4"):
        scanner.nearest("vector", query.slice(0, 3)).to_table()
    assert scanner.nearest("vector", query, k=1).to_table()["id"].to_pylist() == [10]


@pytest.mark.parametrize("pk_columns", [None, ["id"]])
@pytest.mark.parametrize("distance_type", [None, "l2"])
def test_lsm_vector_search_filter_binding(tmp_path, pk_columns, distance_type):
    ds_path = str(tmp_path / "vec")
    ds = lance.write_dataset(
        _vector_search_table(range(400)),
        ds_path,
        schema=_vector_search_schema(),
        max_rows_per_file=200,
    )
    assert len(ds.get_fragments()) == 2
    ds.create_index(
        "vector",
        index_type="IVF_PQ",
        name="vector_idx",
        num_partitions=2,
        num_sub_vectors=2,
    )
    ds.initialize_mem_wal(maintained_indexes=["vector_idx"])

    planner = LsmVectorSearchPlanner(
        ds,
        [],
        "vector",
        pk_columns=pk_columns,
        distance_type=distance_type,
        filter="id >= 200",
    )
    query_id = 250
    query = pa.array([25.0, 25.1, 25.2, 25.3], type=pa.float32())
    table = planner.plan_search(query, k=20, nprobes=2, columns=["id"]).to_table()

    ids = table.column("id").to_pylist()
    assert ids, "filtered vector search should return at least one row"
    assert min(ids) >= 200
    assert query_id in ids, f"filtered vector search recall missed id={query_id}: {ids}"
    expected_ids = set(
        ds.to_table(
            nearest={"column": "vector", "q": query, "k": 20, "use_index": False},
            filter="id >= 200",
            columns=["id"],
        )
        .column("id")
        .to_pylist()
    )
    recall = len(expected_ids.intersection(ids)) / len(expected_ids)
    assert recall >= 0.5

    with pytest.raises(ValueError, match="k must be positive"):
        planner.plan_search(query, k=0, nprobes=2, columns=["id"])
    with pytest.raises(ValueError, match="nprobes must be positive"):
        planner.plan_search(query, k=20, nprobes=0, columns=["id"])
    with pytest.raises(ValueError, match="overfetch_factor must be finite"):
        planner.plan_search(
            query, k=20, nprobes=2, columns=["id"], overfetch_factor=math.inf
        )


@pytest.mark.parametrize("filter", ["MyVal = 20", "MYVAL = 20", '"MyVal" = 20'])
def test_lsm_vector_search_filter_mixed_case_column(tmp_path, filter):
    rows = _vector_search_table([1, 2, 3]).append_column(
        "MyVal", pa.array([10, 20, 30])
    )
    ds = lance.write_dataset(rows, tmp_path / "vec")
    ds.initialize_mem_wal()

    planner = LsmVectorSearchPlanner(ds, [], "vector", filter=filter)
    query = pa.array([0.1, 0.2, 0.3, 0.4], type=pa.float32())
    hits = planner.plan_search(query, k=3, columns=["id"]).to_table()
    assert hits["id"].to_pylist() == [2]


@pytest.mark.parametrize("with_sstable", [False, True])
def test_lsm_vector_search_plan_runs_more_than_once(tmp_path, with_sstable):
    """A planned search returns the same rows every time it runs.

    Operators keep state from a run: a top-k sort keeps its distance threshold
    (a second run dropped the k-th row) and a repartition consumes its input
    channels (a second run panicked).
    """
    ds = lance.write_dataset(
        _vector_search_table(range(400)),
        str(tmp_path / "vec"),
        schema=_vector_search_schema(),
        max_rows_per_file=200,
    )
    # IVF_FLAT keeps exact distances, so the nearest ids are known.
    ds.create_index(
        "vector", index_type="IVF_FLAT", name="vector_idx", num_partitions=2
    )
    ds.initialize_mem_wal(maintained_indexes=["vector_idx"])
    snapshots = []
    if with_sstable:
        with ds.mem_wal_writer(str(uuid.uuid4())) as writer:
            # ids 400..409 get the vectors of ids 250..259.
            moved = _vector_search_table(range(250, 260))
            writer.put(moved.set_column(0, "id", pa.array(range(400, 410), pa.int32())))
            writer.flush()
        ds = lance.dataset(ds.uri)
        snapshots = ds.mem_wal_shard_snapshots()
        assert len(snapshots[0].sstables) == 1

    planner = LsmVectorSearchPlanner(ds, snapshots, "vector")
    query = pa.array([25.0, 25.1, 25.2, 25.3], type=pa.float32())
    # Nearest: id 250 (and 400), then 249 and 251 (and 401) at one distance;
    # the next rows are farther, so the top k is unique.
    k = 5 if with_sstable else 3
    expected_ids = [249, 250, 251] + ([400, 401] if with_sstable else [])

    def ids(table):
        return sorted(table.column("id").to_pylist())

    plan = planner.plan_search(query, k=k, nprobes=2, columns=["id"])
    for _ in range(3):
        assert ids(plan.to_table()) == expected_ids
    assert ids(pa.Table.from_batches(plan.to_batches())) == expected_ids
    # A fresh plan per run gives the same rows.
    fresh = planner.plan_search(query, k=k, nprobes=2, columns=["id"])
    assert ids(fresh.to_table()) == expected_ids


def test_lsm_vector_search_planner_inner_product_alias(tmp_path):
    ds = lance.write_dataset(
        _vector_search_table(range(64)),
        str(tmp_path / "vec"),
        schema=_vector_search_schema(),
    )
    ds.create_index(
        "vector",
        index_type="IVF_PQ",
        name="vector_idx",
        num_partitions=2,
        num_sub_vectors=2,
        metric="dot",
    )
    ds.initialize_mem_wal(maintained_indexes=["vector_idx"])

    query = pa.array([6.0, 6.1, 6.2, 6.3], type=pa.float32())
    dot_result = (
        LsmVectorSearchPlanner(ds, [], "vector", distance_type="dot")
        .plan_search(query, k=5, nprobes=2, columns=["id"])
        .to_table()
    )
    alias_result = (
        LsmVectorSearchPlanner(ds, [], "vector", distance_type="INNER_PRODUCT")
        .plan_search(query, k=5, nprobes=2, columns=["id"])
        .to_table()
    )
    assert dot_result.num_rows > 0
    assert alias_result.equals(dot_result)

    with pytest.raises(
        ValueError,
        match=(
            "Unknown distance_type 'manhattan'. "
            "Valid values: 'l2', 'cosine', 'dot', 'hamming'"
        ),
    ):
        LsmVectorSearchPlanner(ds, [], "vector", distance_type="manhattan")

    # The alias is scoped to MemWAL; regular nearest keeps the Rust parser's
    # contract and rejects it.
    with pytest.raises(
        ValueError, match="Metric type 'inner_product' is not supported"
    ):
        ds.scanner(
            nearest={
                "column": "vector",
                "q": query.to_pylist(),
                "k": 5,
                "metric": "INNER_PRODUCT",
            }
        )


VECTOR_DIM = 32
ROWS_PER_BATCH = 50
NUM_WRITE_ROUNDS = 3
BATCHES_PER_ROUND = 3


def _e2e_schema():
    """Schema for the e2e test: id (PK), vector, text."""
    pk_meta = {"lance-schema:unenforced-primary-key": "true"}
    return pa.schema(
        [
            pa.field("id", pa.int64(), nullable=False, metadata=pk_meta),
            pa.field("vector", pa.list_(pa.float32(), VECTOR_DIM)),
            pa.field("text", pa.utf8()),
        ]
    )


def _e2e_batch(schema, start_id: int, num_rows: int) -> pa.RecordBatch:
    """Deterministic RecordBatch for the e2e test."""
    ids = list(range(start_id, start_id + num_rows))
    flat_vecs = [
        math.sin((start_id + i) * 0.1 + d * 0.01)
        for i in range(num_rows)
        for d in range(VECTOR_DIM)
    ]
    storage = pa.array(flat_vecs, type=pa.float32())
    vector_array = pa.FixedSizeListArray.from_arrays(storage, VECTOR_DIM)
    texts = [f"Sample text for row {start_id + i}" for i in range(num_rows)]
    return pa.record_batch(
        {
            "id": pa.array(ids, pa.int64()),
            "vector": vector_array,
            "text": pa.array(texts, pa.utf8()),
        },
        schema=schema,
    )


def test_shard_writer_e2e_correctness(tmp_path):
    """
    End-to-end correctness test for ShardWriter covering:
    - Multi-round writes that trigger WAL and MemTable flushes
    - File-system layout verification (_{dir_id}_mem_wal/<shard_id>/wal/ and
      manifest/)
    - SSTable data readable via LsmScanner
    - New writer created after close can write and scan correctly

    Mirrors Rust test: shard_writer_tests::test_shard_writer_e2e_correctness
    """
    schema = _e2e_schema()
    ds_path = str(tmp_path / "ds")

    # 500 seed rows so BTree index training succeeds
    initial_batch = _e2e_batch(schema, start_id=0, num_rows=500)
    ds = lance.write_dataset(
        pa.Table.from_batches([initial_batch]), ds_path, schema=schema
    )

    ds.create_scalar_index("id", "BTREE", name="id_btree")
    ds.initialize_mem_wal(maintained_indexes=["id_btree"])

    # Small buffers to trigger WAL and MemTable flushes during the test
    shard_id = str(uuid.uuid4())
    writer = ds.mem_wal_writer(
        shard_id,
        durable_write=True,
        max_wal_buffer_size=10 * 1024,  # 10 KB
        max_wal_flush_interval_ms=50,
        max_memtable_size=80,  # flush after ~80 rows
    )

    total_rows_written = 0
    for _round in range(NUM_WRITE_ROUNDS):
        start_id = 500 + total_rows_written
        for i in range(BATCHES_PER_ROUND):
            batch = _e2e_batch(schema, start_id + i * ROWS_PER_BATCH, ROWS_PER_BATCH)
            writer.put(pa.Table.from_batches([batch]))
        total_rows_written += BATCHES_PER_ROUND * ROWS_PER_BATCH
        time.sleep(0.15)  # allow async WAL/memtable flush

    writer.close()

    # === Stats ===
    stats = writer.stats()
    assert stats["put_count"] == NUM_WRITE_ROUNDS * BATCHES_PER_ROUND
    assert stats["wal_flush_count"] >= 1, "Expected at least one WAL flush"

    closed_memtable_stats = writer.memtable_stats()
    assert closed_memtable_stats["row_count"] == 0
    assert closed_memtable_stats["batch_count"] == 0
    assert closed_memtable_stats["generation"] >= 1
    assert "frozen_count" in closed_memtable_stats
    # close() flushes every frozen memtable, so nothing is still owed to flush.
    assert closed_memtable_stats["frozen_bytes"] == 0

    # === File-system layout ===
    mem_wal_dir = os.path.join(_mem_wal_dir(ds), shard_id)
    assert os.path.isdir(mem_wal_dir), f"MemWAL directory missing: {mem_wal_dir}"

    wal_dir = os.path.join(mem_wal_dir, "wal")
    assert os.path.isdir(wal_dir), "WAL sub-directory missing"
    wal_files = os.listdir(wal_dir)
    assert len(wal_files) >= 1
    assert all(f.endswith(".arrow") for f in wal_files), (
        f"All WAL files should have .arrow extension, got: {wal_files}"
    )

    manifest_dir = os.path.join(mem_wal_dir, "manifest")
    assert os.path.isdir(manifest_dir), "Manifest sub-directory missing"
    assert len(os.listdir(manifest_dir)) >= 1

    # === Generation counter advanced ===
    mt_stats = writer.memtable_stats()
    assert mt_stats["generation"] >= 1

    # === New writer: write and read back via active MemTable scanner ===
    ds2 = lance.dataset(ds_path)
    shard_id2 = str(uuid.uuid4())
    with ds2.mem_wal_writer(shard_id2, durable_write=False) as writer2:
        verify_batch = _e2e_batch(schema, start_id=10000, num_rows=10)
        writer2.put(pa.Table.from_batches([verify_batch]))
        result = writer2.lsm_scanner().to_table()

    assert len(result) >= 10
    new_ids = result.column("id").to_pylist()
    assert 10000 in new_ids
    assert 10009 in new_ids


# === initialize_mem_wal: sharding, maintained indexes, writer defaults ===


def _mem_wal_dataset(tmp_path, name: str = "ds"):
    """A base dataset with an unenforced primary key, ready for MemWAL init."""
    ds_path = str(tmp_path / name)
    return lance.write_dataset(
        _lookup_table([1, 2, 3], "base"), ds_path, schema=_LOOKUP_SCHEMA
    )


def test_initialize_mem_wal_conflict_after_overwrite(tmp_path):
    data = pa.table({"id": range(8), "v": range(8)})
    ds = lance.write_dataset(data, tmp_path, max_rows_per_file=4)
    stale = lance.dataset(tmp_path)
    ds.insert(data, mode="overwrite")

    with pytest.raises(CommitConflictError) as exc_info:
        stale.initialize_mem_wal()
    assert exc_info.value.retryable is False


def test_initialize_mem_wal_manual(tmp_path):
    ds = _mem_wal_dataset(tmp_path)
    ds.initialize_mem_wal()

    details = ds.mem_wal_index_details()
    assert details is not None
    assert details["num_shards"] == 0
    assert details["sharding_specs"] == []
    assert details["maintained_indexes"] == []
    assert details["maintain_all_indexes"] is True
    assert details["writer_config_defaults"] == {}


def test_initialize_mem_wal_unsharded(tmp_path):
    ds = _mem_wal_dataset(tmp_path)
    ds.initialize_mem_wal(unsharded=True)

    details = ds.mem_wal_index_details()
    assert details["num_shards"] == 1
    specs = details["sharding_specs"]
    assert len(specs) == 1
    assert specs[0]["fields"][0]["transform"] == "unsharded"


def test_initialize_mem_wal_bucket_sharding(tmp_path):
    ds = _mem_wal_dataset(tmp_path)
    ds.initialize_mem_wal(bucket_column="name", num_buckets=8)

    details = ds.mem_wal_index_details()
    assert details["num_shards"] == 8
    field = details["sharding_specs"][0]["fields"][0]
    assert field["transform"] == "bucket"
    assert "expression" in field
    assert field["parameters"]["num_buckets"] == "8"
    assert len(field["source_ids"]) == 1

    batch = _lookup_table([1, 2, 3], "base").to_batches()[0]
    result = evaluate_sharding_spec(
        batch, details["sharding_specs"][0], LanceSchema.from_pyarrow(batch.schema)
    )
    assert result.column_names == [field["field_id"]]
    assert result.num_rows == batch.num_rows


def test_initialize_mem_wal_bucket_sharding_without_primary_key(tmp_path):
    ds_path = str(tmp_path / "append_only")
    ds = lance.write_dataset(
        _append_only_table([1, 2, 3], "base"),
        ds_path,
        schema=_APPEND_ONLY_SCHEMA,
    )
    ds.initialize_mem_wal(bucket_column="id", num_buckets=8)

    details = ds.mem_wal_index_details()
    assert details["num_shards"] == 8
    field = details["sharding_specs"][0]["fields"][0]
    assert field["transform"] == "bucket"
    assert field["parameters"]["num_buckets"] == "8"


def test_initialize_mem_wal_identity_sharding(tmp_path):
    ds = _mem_wal_dataset(tmp_path)
    ds.initialize_mem_wal(identity_column="name")

    details = ds.mem_wal_index_details()
    # identity sharding has an open-ended shard count
    assert details["num_shards"] == 0
    field = details["sharding_specs"][0]["fields"][0]
    assert field["transform"] == "identity"
    assert field["result_type"] == "utf8"


def test_initialize_mem_wal_maintained_indexes(tmp_path):
    ds = _mem_wal_dataset(tmp_path)
    ds.create_scalar_index("id", "BTREE", name="id_btree")
    ds.initialize_mem_wal(maintained_indexes=["id_btree"])

    details = ds.mem_wal_index_details()
    assert details["maintained_indexes"] == ["id_btree"]
    assert details["maintain_all_indexes"] is False


def test_initialize_mem_wal_maintains_none_and_all_differently(tmp_path):
    # Both leave maintained_indexes empty, so the flag is the only thing
    # separating "every index the table has" from "no index at all".
    ds = _mem_wal_dataset(tmp_path)
    ds.create_scalar_index("id", "BTREE", name="id_btree")
    ds.initialize_mem_wal(maintained_indexes=[])

    details = ds.mem_wal_index_details()
    assert details["maintained_indexes"] == []
    assert details["maintain_all_indexes"] is False

    all_ds = _mem_wal_dataset(tmp_path, "all")
    all_ds.create_scalar_index("id", "BTREE", name="id_btree")
    all_ds.initialize_mem_wal()

    all_details = all_ds.mem_wal_index_details()
    assert all_details["maintained_indexes"] == []
    assert all_details["maintain_all_indexes"] is True


def test_initialize_mem_wal_writer_config_defaults(tmp_path):
    ds = _mem_wal_dataset(tmp_path)
    ds.initialize_mem_wal(
        durable_write=False,
        max_memtable_rows=1,
        max_memtable_size=8 * 1024 * 1024,
        max_wal_flush_interval_ms=250,
    )

    defaults = ds.mem_wal_index_details()["writer_config_defaults"]
    assert defaults["durable_write"] == "false"
    assert defaults["max_memtable_size"] == str(8 * 1024 * 1024)
    # Duration knobs are recorded in milliseconds with a `_ms` suffix.
    assert defaults["max_wal_flush_interval_ms"] == "250"
    # Every ShardWriterConfig tunable is recorded once any default is set.
    assert "enable_memtable" in defaults

    reopened = lance.dataset(tmp_path / "ds")
    shard_id = str(uuid.uuid4())
    batch = _lookup_table([4, 5], "new").to_batches()[0]
    with reopened.mem_wal_writer(shard_id, durable_write=True) as writer:
        with pytest.raises(OSError, match="exceeds max_memtable_rows=1"):
            writer.put(batch)
        with pytest.raises(
            OSError, match="max_memtable_batches must be greater than zero"
        ):
            reopened.mem_wal_writer(shard_id, max_memtable_batches=0)
        writer.put(_lookup_table([6], "incumbent").to_batches()[0])
        writer.flush()
    with reopened.mem_wal_writer(shard_id, max_memtable_rows=100_000) as writer:
        writer.put(batch)


def test_initialize_mem_wal_no_writer_config_defaults_when_unset(tmp_path):
    ds = _mem_wal_dataset(tmp_path)
    ds.initialize_mem_wal(bucket_column="id", num_buckets=4)
    assert ds.mem_wal_index_details()["writer_config_defaults"] == {}


def test_initialize_mem_wal_rejects_conflicting_sharding(tmp_path):
    ds = _mem_wal_dataset(tmp_path)
    with pytest.raises(ValueError, match="at most one"):
        ds.initialize_mem_wal(unsharded=True, bucket_column="id", num_buckets=8)


def test_initialize_mem_wal_rejects_partial_bucket(tmp_path):
    ds = _mem_wal_dataset(tmp_path)
    with pytest.raises(ValueError, match="num_buckets"):
        ds.initialize_mem_wal(bucket_column="id")


def test_evaluate_sharding_spec_python_binding():
    batch = pa.record_batch(
        [pa.array([1, 2, None, 3], type=pa.int32())],
        names=["id"],
    )
    spec = ShardingSpec(
        1,
        [
            ShardingField(
                field_id="bucket",
                source_ids=[0],
                transform="bucket",
                result_type="int32",
                parameters={"num_buckets": "8"},
            )
        ],
    )

    result = evaluate_sharding_spec(batch, spec, LanceSchema.from_pyarrow(batch.schema))

    assert result.column_names == ["bucket"]
    assert result.column(0).to_pylist() == [2, 7, 0, 1]


def test_evaluate_sharding_spec_python_binding_column_parameter():
    batch = pa.record_batch(
        [pa.array(["a", "b", None], type=pa.utf8())],
        names=["key"],
    )
    spec = {
        "spec_id": 1,
        "fields": [
            {
                "field_id": "key_bucket",
                "source_ids": [0],
                "transform": "bucket",
                "expression": None,
                "result_type": "int32",
                "parameters": {"num_buckets": "8"},
            }
        ],
    }

    result = evaluate_sharding_spec(batch, spec, LanceSchema.from_pyarrow(batch.schema))

    assert result.column_names == ["key_bucket"]
    assert result.column(0).to_pylist() == [1, 5, 0]


def test_mem_wal_index_details_none_before_init(tmp_path):
    ds = _mem_wal_dataset(tmp_path)
    assert ds.mem_wal_index_details() is None


def _fenced_writer(tmp_path):
    """Return a writer whose close() fails because a successor fenced it."""
    ds = lance.write_dataset(_lookup_table([0], "base"), tmp_path / "ds")
    ds.initialize_mem_wal()
    shard_id = str(uuid.uuid4())
    fenced = ds.mem_wal_writer(shard_id, durable_write=False)
    fenced.put(_lookup_table([1], "input"))
    # A second writer on the same shard fences the first one.
    return fenced, ds.mem_wal_writer(shard_id)


def test_shard_writer_flush_reports_fencing(tmp_path):
    fenced, successor = _fenced_writer(tmp_path)
    with successor:
        with pytest.raises(OSError, match="Writer fenced"):
            fenced.flush()
        with pytest.raises(OSError, match="Writer fenced"):
            fenced.close()


@pytest.mark.parametrize(
    ("in_flight", "raised", "match"),
    [
        (None, OSError, "Writer fenced"),
        (KeyboardInterrupt, KeyboardInterrupt, "in flight"),
        (ValueError, ValueError, "in flight"),
    ],
)
def test_shard_writer_close_failure_is_reported_again(
    tmp_path, in_flight, raised, match
):
    # A close() that fails gives the writer up. A later close() must report the same
    # failure instead of returning as if the rows had been flushed.
    fenced, successor = _fenced_writer(tmp_path)

    # Leaving the block reports the failure again when the body caught it and exits
    # normally, and does not replace an exception that is propagating.
    with pytest.raises(raised, match=match):
        with fenced:
            with pytest.raises(OSError, match="Writer fenced"):
                fenced.close()
            if in_flight is not None:
                raise in_flight("in flight")
    # Later, an empty `with` block and close() both report it again.
    with pytest.raises(OSError, match="Writer fenced"):
        with fenced:
            pass
    with pytest.raises(OSError, match="Writer fenced"):
        fenced.close()
    successor.close()


@pytest.mark.parametrize(
    ("in_flight", "raised", "match"),
    [
        (None, OSError, "Writer fenced"),
        (ValueError, OSError, "Writer fenced"),
        (SystemExit, OSError, "Writer fenced"),
        (GeneratorExit, OSError, "Writer fenced"),
        (KeyboardInterrupt, KeyboardInterrupt, "in flight"),
        (asyncio.CancelledError, asyncio.CancelledError, "in flight"),
    ],
)
def test_shard_writer_exit_flush_failure(tmp_path, in_flight, raised, match):
    # A flush that fails on exit is raised when the block exits normally and replaces
    # an Exception, SystemExit or GeneratorExit, but must not turn KeyboardInterrupt or
    # a cancellation into an OSError that `except Exception` would swallow.
    fenced, successor = _fenced_writer(tmp_path)
    with pytest.raises(raised, match=match):
        with fenced:
            if in_flight is not None:
                raise in_flight("in flight")
    with pytest.raises(OSError, match="Writer fenced"):
        fenced.close()
    successor.close()


def test_shard_writer_close_after_clean_close_returns(tmp_path):
    ds = lance.write_dataset(_lookup_table([0], "base"), tmp_path / "ds")
    ds.initialize_mem_wal()
    with ds.mem_wal_writer(str(uuid.uuid4())) as writer:
        writer.put(_lookup_table([1], "input"))
        writer.close()
    writer.close()
