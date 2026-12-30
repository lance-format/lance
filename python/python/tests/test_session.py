# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import re
from pathlib import Path

import lance
import pyarrow as pa
import pytest


def test_cache_size_bytes(
    tmp_path: Path,
):
    data = pa.table({"a": range(1000)})
    lance.write_dataset(data, tmp_path, max_rows_per_file=250)

    ds = lance.dataset(tmp_path)

    initial_size = ds.session().size_bytes()

    ds.scanner().to_table()

    after_scan_size = ds.session().size_bytes()

    assert after_scan_size > initial_size


def test_share_session(tmp_path: Path):
    data = pa.table({"a": range(1000)})
    ds1 = lance.write_dataset(data, tmp_path, max_rows_per_file=250)

    assert ds1.to_table() == data

    ds2 = lance.dataset(tmp_path, session=ds1.session())

    assert ds1.session().is_same_as(ds2.session())

    assert ds1.session().size_bytes() == ds2.session().size_bytes()

    assert ds1.to_table() == ds2.to_table()


def test_fragment_write_with_session(tmp_path: Path):
    from lance.fragment import LanceFragment, write_fragments

    data = pa.table({"a": range(10), "b": [str(i) for i in range(10)]})
    ds = lance.write_dataset(data, tmp_path)
    # Drop a column so the surviving field id is non-trivial (!= 0). Appends
    # that infer the schema must pick up this field id from the dataset.
    ds.drop_columns(["a"])
    field_id = ds.lance_schema.field_case_insensitive("b").id()
    assert field_id != 0

    session = ds.session()
    size_before = session.size_bytes()

    append_data = pa.table({"b": ["x", "y"]})
    fragments = write_fragments(
        append_data, str(tmp_path), mode="append", session=session
    )
    assert len(fragments) == 1
    assert fragments[0].files[0].fields == [field_id]

    fragment = LanceFragment.create(
        str(tmp_path), append_data, mode="append", session=session
    )
    assert fragment.files[0].fields == [field_id]

    # The manifest loads for schema inference went through the shared session.
    assert session.size_bytes() > size_before

    # A LanceDataset destination always uses its own session; a different
    # explicit session is rejected.
    with pytest.raises(ValueError, match="not the destination dataset's own session"):
        write_fragments(append_data, ds, mode="append", session=lance.Session())


def test_cache_backend_uri_config():
    session = lance.Session(index_cache_backend="moka://?capacity=1048576")

    assert session.index_cache_size_bytes() == 0


def test_cache_backend_dict_config():
    session = lance.Session(
        index_cache_backend={
            "kind": "MOKA",
            "options": {"capacity": "1048576"},
        },
    )

    assert session.index_cache_size_bytes() == 0


@pytest.mark.parametrize("refresh", [False, True])
@pytest.mark.parametrize("by_type", [False, True])
def test_cache_diagnostics_reports_both_cache_tiers(refresh: bool, by_type: bool):
    session = lance.Session(
        index_cache_size_bytes=0,
        metadata_cache_size_bytes=2048,
    )

    diagnostics = session.cache_diagnostics(refresh=refresh, by_type=by_type)

    assert diagnostics.keys() == {"index", "metadata"}
    for cache in diagnostics.values():
        expected_keys = {"activity", "backend", "utilization"}
        if by_type:
            expected_keys.add("by_type")
        assert cache.keys() == expected_keys
        assert cache["activity"]["loads_in_flight"] == 0
        assert cache["activity"]["warm"] == {
            "attempts": 0,
            "hits": 0,
            "loads_started": 0,
            "loads_succeeded": 0,
            "loads_failed": 0,
            "loads_cancelled": 0,
            "load_bytes": 0,
            "errors": 0,
        }
        assert cache["backend"]["kind"] == "quick"
        assert cache["backend"]["pool_id"] is not None
        if by_type:
            assert cache["by_type"].keys() == {
                "activity",
                "occupancy",
                "type_label_overflow_events",
            }
            assert cache["by_type"]["activity"] == {}
            assert cache["by_type"]["occupancy"] == {
                "types": {},
                "untagged_size_bytes": 0,
                "untagged_num_entries": 0,
            }
            assert cache["by_type"]["type_label_overflow_events"] == 0

    assert diagnostics["index"]["backend"]["capacity_bytes"] == 0
    assert diagnostics["index"]["backend"]["enabled"] is False
    assert diagnostics["index"]["utilization"] is None
    assert diagnostics["metadata"]["backend"]["capacity_bytes"] == 2048
    assert diagnostics["metadata"]["backend"]["enabled"] is True
    assert diagnostics["metadata"]["utilization"] == 0.0

    # Existing APIs keep their return types and semantics.
    assert isinstance(session.size_bytes(), int)
    assert session.index_cache_size_bytes() == 0


@pytest.mark.parametrize("backend", ["quick", "moka"])
def test_cache_diagnostics_after_indexed_reads(tmp_path: Path, backend: str):
    data = pa.table({"a": range(32)})
    dataset = lance.write_dataset(data, tmp_path, max_rows_per_file=8)
    dataset.create_scalar_index("a", "BTREE")
    session = (
        lance.Session()
        if backend == "quick"
        else lance.Session(index_cache_backend="moka://?capacity=1048576")
    )
    dataset = lance.dataset(tmp_path, session=session)
    assert len(dataset.get_fragments()) == 4

    assert dataset.to_table(filter="a = 7") == data.slice(7, 1)
    first = session.cache_diagnostics(refresh=True)
    assert dataset.to_table(filter="a = 7") == data.slice(7, 1)
    second = session.cache_diagnostics(refresh=True, by_type=True)

    for tier in ("metadata", "index"):
        cache = second[tier]
        activity = cache["activity"]
        assert activity["hits"] > first[tier]["activity"]["hits"]
        assert activity["misses"] > 0
        assert activity["loads_started"] == activity["loads_succeeded"] > 0
        assert activity["load_success_duration_ns"] > 0
        for field in (
            "lookup_errors",
            "loads_failed",
            "loads_cancelled",
            "loads_in_flight",
        ):
            assert activity[field] == 0
        rows = cache["by_type"]["activity"]
        assert rows
        for field in ("hits", "misses", "loads_started", "loads_succeeded"):
            assert sum(row[field] for row in rows.values()) == activity[field]
        occupancy = cache["by_type"]["occupancy"]
        assert occupancy["types"]
        assert sum(row["num_entries"] for row in occupancy["types"].values()) > 0
        assert cache["backend"]["write_attempts"] > 0
        assert cache["backend"]["size_bytes"] > 0
    assert second["index"]["backend"]["kind"] == backend
    assert second["metadata"]["backend"]["kind"] == "quick"
    assert second["index"]["backend"]["size_bytes"] == session.index_cache_size_bytes()


def test_cache_backend_rejects_size_and_backend():
    with pytest.raises(
        ValueError,
        match="index_cache_size_bytes and index_cache_backend are mutually exclusive",
    ):
        lance.Session(
            index_cache_size_bytes=1024,
            index_cache_backend="moka://?capacity=1048576",
        )


def test_cache_backend_rejects_unknown_dict_key():
    with pytest.raises(ValueError, match="unknown dict key"):
        lance.Session(
            index_cache_backend={
                "kind": "moka",
                "capacity": "1048576",
            },
        )


def test_cache_backend_rejects_moka_without_capacity():
    with pytest.raises(ValueError, match="capacity is required"):
        lance.Session(index_cache_backend="moka://")


def test_cache_backend_rejects_moka_empty_capacity():
    with pytest.raises(ValueError, match="capacity must not be empty"):
        lance.Session(index_cache_backend="moka://?capacity=")


def test_set_cache_capacity_evicts_resident_entries(tmp_path: Path):
    data = pa.table({"a": range(1000)})
    lance.write_dataset(data, tmp_path, max_rows_per_file=250)
    session = lance.Session(
        index_cache_size_bytes=1 << 20, metadata_cache_size_bytes=1 << 20
    )
    ds = lance.dataset(tmp_path, session=session)
    ds.scanner().to_table()

    # An empty session reports only its own size, so counts above that are
    # resident cache entries.
    empty_bytes = lance.Session().size_bytes()
    assert session.size_bytes() > empty_bytes

    # Shrinking to zero evicts everything from both caches.
    session.set_index_cache_capacity(0)
    session.set_metadata_cache_capacity(0)
    assert session.index_cache_size_bytes() == 0
    assert session.size_bytes() == empty_bytes

    # Growing the budget again lets new entries be cached once more.
    session.set_index_cache_capacity(1 << 20)
    session.set_metadata_cache_capacity(1 << 20)
    ds.scanner().to_table()
    assert session.size_bytes() > empty_bytes


def test_set_cache_capacity_rejects_unsupported_backend():
    session = lance.Session(index_cache_backend="moka://?capacity=1048576")
    with pytest.raises(ValueError, match="does not support resizing"):
        session.set_index_cache_capacity(1024)
    # The default metadata backend still supports resizing.
    session.set_metadata_cache_capacity(1024)


def test_fts_covering_cache_projects_encoded_columns(tmp_path: Path):
    # Incompressible sibling data makes reading or retaining the entire docs file
    # observable even on this small fixture.
    import random

    count = 128
    wide = random.Random(17).randbytes(4 * 1024 * 1024)
    source = pa.table(
        {
            "text": ["unique"] + ["rest"] * (count - 1),
            "id": list(range(count)),
            "wide": [b"hit", wide] + [b"small"] * (count - 2),
        }
    )
    ds = lance.write_dataset(
        source, tmp_path, features=["independent_covering_fields", "object_metadata"]
    )
    ds.create_scalar_index("text", "FTS", covering_columns=["id", "wide"])

    session = lance.Session(index_cache_size_bytes=128 * 1024 * 1024)
    ds = lance.dataset(tmp_path, session=session)

    def resident():
        cache = session.cache_diagnostics(refresh=True, by_type=True)["index"]
        return cache["by_type"]["occupancy"]["types"].get("FtsCoveringEncodedColumn")

    query = {"query": "unique", "columns": ["text"]}
    ds.io_stats_incremental()
    ds.prewarm_index("text_idx")
    ds.to_table(columns=["_score"], full_text_query=query)
    assert resident() is None
    # A tiny projection may fetch storage metadata along with the scored column.
    # Both paths must stay well below the size of the unrelated sibling.
    assert ds.io_stats_incremental().read_bytes < len(wide) // 2
    assert ds.to_table(columns=["id"], full_text_query=query)["id"].to_pylist() == [0]
    assert ds.io_stats_incremental().read_bytes < len(wide) // 2
    entry = resident()
    assert entry["num_entries"] == 1
    assert 0 < entry["size_bytes"] < len(wide) // 2
    assert ds.to_table(columns=["wide"], full_text_query=query)["wide"].to_pylist() == [
        b"hit"
    ]
    entry = resident()
    assert entry["num_entries"] == 2
    assert entry["size_bytes"] >= len(wide)

    session.set_index_cache_capacity(0)
    assert resident() is None
    assert ds.to_table(columns=["id"], full_text_query=query)["id"].to_pylist() == [0]
    assert resident() is None


def test_fts_covering_analyze_plan_metrics(tmp_path: Path):
    source = pa.table({"text": ["shared"], "id": ["indexed"]})
    ds = lance.write_dataset(
        source, tmp_path, features=["independent_covering_fields", "object_metadata"]
    )
    ds.create_scalar_index("text", "FTS", covering_columns=["id"])
    lance.write_dataset(
        pa.table({"text": ["shared"], "id": ["tail"]}), tmp_path, mode="append"
    )
    session = lance.Session(index_cache_size_bytes=16 * 1024 * 1024)
    ds = lance.dataset(tmp_path, session=session)

    def analyze():
        plan = ds.scanner(
            columns=["id"],
            full_text_query={"query": "shared", "columns": ["text"]},
            limit=2,
        ).analyze_plan()
        node = next(line for line in plan.splitlines() if "FtsCoveringExec" in line)
        return dict(re.findall(r"(covering_\w+)=([^,\]]+)", node))

    cold = analyze()
    assert cold["covering_column_fills"] == "1"
    assert cold["covering_column_fill_bytes"] != "0"
    assert cold["covering_session_fill_peak_bytes"] != "0"
    assert cold["covering_output_peak_bytes"] != "0"
    assert cold["covering_demand_rows"] == "0"
    assert cold["covering_take_rows"] == "1"

    warm = analyze()
    assert warm["covering_column_fills"] == "0"
    assert warm["covering_column_fill_bytes"] == "0"
    assert warm["covering_session_fill_peak_bytes"] == "0"
    assert warm["covering_output_peak_bytes"] != "0"
    assert warm["covering_demand_rows"] == "0"
    assert warm["covering_take_rows"] == "1"

    session.set_index_cache_capacity(0)
    demand = analyze()
    assert demand["covering_column_fills"] == "0"
    assert demand["covering_column_fill_bytes"] == "0"
    assert demand["covering_session_fill_peak_bytes"] == "0"
    assert demand["covering_output_peak_bytes"] != "0"
    assert demand["covering_demand_rows"] == "1"
    assert demand["covering_take_rows"] == "1"


def test_session_read_memory_limit_config(tmp_path: Path):
    default_session = lance.Session()
    assert default_session.read_memory_limit() is None

    limit = 16 * 1024 * 1024
    limited_session = lance.Session(read_memory_limit=limit)
    assert limited_session.read_memory_limit() == limit

    zero_session = lance.Session(read_memory_limit=0)
    assert zero_session.read_memory_limit() == 0

    data = pa.table({"id": range(16)})
    first_path = tmp_path / "first.lance"
    second_path = tmp_path / "second.lance"
    lance.write_dataset(data, first_path)
    lance.write_dataset(data, second_path)

    ds1 = lance.dataset(first_path, session=limited_session)
    ds2 = lance.dataset(second_path, session=limited_session)
    assert ds1.session().is_same_as(limited_session)
    assert ds2.session().is_same_as(limited_session)
    assert ds1.session().read_memory_limit() == limit
    assert ds2.session().read_memory_limit() == limit


@pytest.mark.parametrize(
    ("invalid_limit", "exc_type", "match"),
    [
        (-1, ValueError, "read_memory_limit must be an integer between 0 and"),
        (1 << 64, ValueError, "read_memory_limit must be an integer between 0 and"),
        (True, TypeError, "read_memory_limit: expected non-negative int, got bool"),
        (False, TypeError, "read_memory_limit: expected non-negative int, got bool"),
        ("1048576", TypeError, "read_memory_limit: expected non-negative int, got str"),
        (1.5, TypeError, "read_memory_limit: expected non-negative int, got float"),
    ],
)
def test_session_read_memory_limit_rejects_invalid_values(
    invalid_limit: object,
    exc_type: type[Exception],
    match: str,
):
    with pytest.raises(exc_type, match=match):
        lance.Session(read_memory_limit=invalid_limit)  # type: ignore[arg-type]


def test_session_read_memory_limit_splits_wide_scan_requests(tmp_path: Path):
    import random

    rng = random.Random(42)
    row_count = 256
    # Isolate wide reads from narrow-page reuse. Distinct values keep the
    # payload from collapsing to a small dictionary on disk.
    table = pa.table(
        {
            "payload": pa.array(
                [rng.randbytes(64 * 1024) for _ in range(row_count)],
                type=pa.binary(),
            ),
        }
    )
    lance.write_dataset(table, tmp_path)
    uri = f"file-object-store://{tmp_path}"

    implicit_ds = lance.dataset(uri)
    assert implicit_ds.session().read_memory_limit() is None
    implicit_ds.io_stats_incremental()
    implicit_out = implicit_ds.scanner().to_table()
    implicit_stats = implicit_ds.io_stats_incremental()

    default_ds = lance.dataset(uri, session=lance.Session())
    assert default_ds.session().read_memory_limit() is None
    default_ds.io_stats_incremental()
    default_out = default_ds.scanner().to_table()
    default_stats = default_ds.io_stats_incremental()

    # 16 MiB payload under a 2 MiB session read limit (1 MiB read units)
    # forces ReadMemoryBudget to split the fragment scan across read units.
    limited_session = lance.Session(read_memory_limit=2 * 1024 * 1024)
    limited_ds = lance.dataset(uri, session=limited_session)
    assert limited_ds.session().read_memory_limit() == 2 * 1024 * 1024
    limited_ds.io_stats_incremental()
    limited_out = limited_ds.scanner().to_table()
    limited_stats = limited_ds.io_stats_incremental()

    assert implicit_out == table
    assert default_out == table
    assert limited_out == table
    assert default_stats.read_iops == implicit_stats.read_iops
    assert limited_stats.read_iops > default_stats.read_iops * 4
