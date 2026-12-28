# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import os
import random
import time
from datetime import datetime, timedelta, timezone, tzinfo

import lance
import pandas as pd
import pyarrow as pa
import pytest
from lance import write_dataset


def test_delta_get_inserted_rows():
    # Create initial dataset (version 1)
    table1 = pa.table(
        {
            "id": pa.array([1, 2, 3], type=pa.int32()),
            "val": pa.array(["a", "b", "c"], type=pa.string()),
        }
    )
    ds = write_dataset(table1, "memory://delta_api_test", enable_stable_row_ids=True)

    # Append more rows to create version 2
    table2 = pa.table(
        {
            "id": pa.array([4, 5], type=pa.int32()),
            "val": pa.array(["d", "e"], type=pa.string()),
        }
    )
    ds.insert(table2)

    # Build delta compared to v1 and fetch inserted rows
    delta = ds.delta(compared_against=1)
    print(delta.list_transactions())
    reader = delta.get_inserted_rows()

    # Sum rows from all batches
    total_rows = 0
    for batch in reader:
        total_rows += batch.num_rows

    assert total_rows == 2


@pytest.mark.parametrize(
    "method,expected_ids,expected_created",
    [
        pytest.param("get_inserted_rows", [3], [2], id="inserted"),
        pytest.param("get_updated_rows", [1], [1], id="updated"),
        pytest.param("get_upserted_rows", [1, 3], [1, 2], id="upserted"),
    ],
)
def test_delta_rows_projection(tmp_path, method, expected_ids, expected_created):
    payload_size = 2 * 1024 * 1024
    random_bytes = random.Random(42)
    ds = write_dataset(
        pa.table(
            {
                "id": [1, 2],
                "*": ["first", "second"],
                "`*`": ["quoted first", "quoted second"],
                "val": ["a", "b"],
                "details": [{"label": 10, "other": 1}, {"label": 20, "other": 2}],
                "payload": [random_bytes.randbytes(payload_size), b"b"],
            }
        ),
        tmp_path,
        enable_stable_row_ids=True,
        max_rows_per_file=1,
    )
    ds.insert(
        pa.table(
            {
                "id": [3],
                "*": ["third"],
                "`*`": ["quoted third"],
                "val": ["c"],
                "details": [{"label": 30, "other": 3}],
                "payload": [random_bytes.randbytes(payload_size)],
            }
        )
    )
    ds.update({"val": "'updated'"}, where="id IN (1, 3)")
    delta = ds.delta(begin_version=1, end_version=3)
    read_rows = getattr(delta, method)
    system = ["_rowid", "_row_created_at_version", "_row_last_updated_at_version"]

    ds.io_stats_incremental()
    projected = read_rows(columns=["*"]).read_all()
    projected_bytes = ds.io_stats_incremental().read_bytes
    full = read_rows().read_all()
    full_bytes = ds.io_stats_incremental().read_bytes
    assert projected_bytes < payload_size // 2, projected_bytes
    assert full_bytes >= payload_size * len(expected_ids), full_bytes

    full = full.sort_by("_rowid")
    assert full.column_names == ["id", "*", "`*`", "val", "details", "payload", *system]
    assert full["id"].to_pylist() == expected_ids
    assert full["val"].to_pylist() == ["updated"] * len(expected_ids)
    assert full["_row_created_at_version"].to_pylist() == expected_created
    assert full["_row_last_updated_at_version"].to_pylist() == [3] * len(expected_ids)
    projected = projected.sort_by("_rowid")
    assert projected["*"].to_pylist() == [
        ["first", "second", "third"][row_id - 1] for row_id in expected_ids
    ]
    assert projected.equals(full.select(["*", *system]))

    reordered = read_rows(columns=["`*`", "*", "id"]).read_all().sort_by("_rowid")
    assert reordered.equals(full.select(["`*`", "*", "id", *system]))
    nested = read_rows(columns=["details.label"]).read_all().sort_by("_rowid")
    assert nested.column_names == ["details.label", *system]
    assert nested["details.label"].to_pylist() == [
        row_id * 10 for row_id in expected_ids
    ]
    assert (
        read_rows(columns=[]).read_all().sort_by("_rowid").equals(full.select(system))
    )
    assert read_rows(columns=None).read_all().sort_by("_rowid").equals(full)

    # Resolve projected columns against the end snapshot even after a schema change.
    ds.drop_columns(["val"])
    historical = ds.delta(begin_version=1, end_version=3)
    actual = getattr(historical, method)(columns=["val"]).read_all().sort_by("_rowid")
    assert actual.equals(full.select(["val", *system]))

    empty = ds.delta(begin_version=3, end_version=4)
    read_empty = getattr(empty, method)
    reader = read_empty(columns=["id"])
    assert reader.schema == full.select(["id", *system]).schema
    assert reader.read_all().num_rows == 0
    with pytest.raises(
        ValueError, match=r"Column 'val' not found in dataset version 4"
    ):
        read_empty(columns=["val"])


def test_delta_get_updated_rows():
    # Create initial dataset (version 1)
    table1 = pa.table(
        {
            "id": pa.array([1, 2, 3], type=pa.int32()),
            "val": pa.array(["a", "b", "c"], type=pa.string()),
        }
    )
    ds = write_dataset(
        table1, "memory://delta_api_test_update", enable_stable_row_ids=True
    )

    # Update an existing row to create version 2
    update_stats = ds.update({"val": "'b_updated'"}, where="id = 2")
    assert update_stats["num_rows_updated"] == 1

    # Build delta compared to v1 and fetch updated rows
    delta = ds.delta(compared_against=1)

    # Ensure the transaction is an Update (not an Append/Delete)
    txs = delta.list_transactions()
    assert len(txs) == 1
    assert type(txs[0].operation).__name__ == "Update"

    reader = delta.get_updated_rows()

    # Collect updated rows and validate contents
    total_rows = 0
    for batch in reader:
        total_rows += batch.num_rows

    assert total_rows == 1

    # Ensure no inserted rows are present in this diff
    inserted_reader = delta.get_inserted_rows()
    total_inserted = 0
    for batch in inserted_reader:
        total_inserted += batch.num_rows
    assert total_inserted == 0


def test_delta_with_explicit_version_range():
    # Create initial dataset (version 1)
    table1 = pa.table(
        {
            "id": pa.array([1, 2, 3], type=pa.int32()),
            "val": pa.array(["a", "b", "c"], type=pa.string()),
        }
    )
    ds = write_dataset(
        table1, "memory://delta_version_range_test", enable_stable_row_ids=True
    )

    # Append more rows to create version 2
    table2 = pa.table(
        {
            "id": pa.array([4, 5], type=pa.int32()),
            "val": pa.array(["d", "e"], type=pa.string()),
        }
    )
    ds.insert(table2)

    # Use explicit version range instead of compared_against
    delta = ds.delta(begin_version=1, end_version=2)
    reader = delta.get_inserted_rows()

    total_rows = 0
    for batch in reader:
        total_rows += batch.num_rows

    assert total_rows == 2

    # Version 0 is the empty snapshot: (0, 1] holds the first write, (0, 0] nothing.
    inserted = ds.delta(begin_version=0, end_version=1).get_inserted_rows()
    assert sorted(inserted.read_all().column("id").to_pylist()) == [1, 2, 3]
    empty = ds.delta(begin_version=0, end_version=0).get_inserted_rows()
    assert empty.read_all().num_rows == 0


def test_delta_validation_errors():
    table = pa.table({"id": pa.array([1, 2, 3], type=pa.int32())})
    ds = write_dataset(table, "memory://delta_validation_test")

    # Error: no parameters specified
    with pytest.raises(ValueError, match="Must specify either"):
        ds.delta()

    # Error: only begin_version specified
    with pytest.raises(
        ValueError,
        match="Invalid user input: Must specify both with_begin_version "
        "and with_end_version",
    ):
        ds.delta(begin_version=1)

    # Error: only end_version specified
    with pytest.raises(
        ValueError,
        match="Invalid user input: Must specify both with_begin_version "
        "and with_end_version",
    ):
        ds.delta(end_version=2)

    # Error: compared_against combined with a version range
    with pytest.raises(
        ValueError,
        match="Invalid user input: Cannot combine compared_against_version",
    ):
        ds.delta(compared_against=1, begin_version=1, end_version=1)


@pytest.mark.parametrize(
    "method",
    [
        "list_transactions",
        "get_inserted_rows",
        "get_updated_rows",
        "get_deleted_row_ids",
        "get_deleted_rows",
    ],
)
@pytest.mark.parametrize("begin_version", [2, 3], ids=["existing", "missing"])
def test_delta_rejects_reversed_version_range(method, begin_version):
    ds = write_dataset(
        pa.table({"id": [1, 2]}),
        "memory://",
        max_rows_per_file=1,
        enable_stable_row_ids=True,
    )
    ds.insert(pa.table({"id": [3]}))
    delta = ds.delta(begin_version=begin_version, end_version=1)

    with pytest.raises(
        ValueError, match=f"begin version {begin_version} is newer than end version 1"
    ):
        getattr(delta, method)()


@pytest.mark.parametrize(
    "method", ["get_inserted_rows", "get_updated_rows", "change_counts"]
)
@pytest.mark.parametrize("begin_version", [0, 1, 3])
def test_delta_row_changes_require_stable_row_ids(method, begin_version):
    ds = write_dataset(pa.table({"id": [1, 2]}), "memory://", max_rows_per_file=1)
    ds.insert(pa.table({"id": [3]}))
    ds.update({"id": "4"}, where="id = 1")
    delta = ds.delta(begin_version=begin_version, end_version=3)

    # Transaction history is available without row-level version tracking.
    assert len(delta.list_transactions()) == 3 - begin_version
    with pytest.raises(ValueError, match="require stable row ids, version"):
        getattr(delta, method)()


@pytest.mark.parametrize(
    "column", ["_row_created_at_version", "_row_last_updated_at_version"]
)
@pytest.mark.parametrize(
    "read,error_type",
    [
        ("projection", ValueError),
        ("expression", ValueError),
        ("filter", ValueError),
        ("take", OSError),
    ],
)
def test_row_version_columns_require_stable_row_ids(column, read, error_type):
    ds = write_dataset(pa.table({"id": [1, 2]}), "memory://", max_rows_per_file=1)
    ds.insert(pa.table({"id": [3]}))

    with pytest.raises(error_type, match="requires stable row ids"):
        if read == "projection":
            ds.to_table(columns=["id", column])
        elif read == "expression":
            ds.to_table(columns={"version": f"{column} + 1"})
        elif read == "filter":
            ds.to_table(filter=f"{column} > 1")
        else:
            ds.take([2], columns=[column])


def test_delta_get_deleted_row_ids():
    table = pa.table(
        {
            "id": pa.array([1, 2, 3, 4], type=pa.int32()),
            "val": pa.array(["a", "b", "c", "d"], type=pa.string()),
        }
    )
    ds = write_dataset(
        table, "memory://delta_api_test_delete", enable_stable_row_ids=True
    )
    row_ids = ds.to_table(columns=[], with_row_id=True).column("_rowid").to_pylist()

    ds.delete("id in (2, 3)")

    delta = ds.delta(compared_against=1)
    reader = delta.get_deleted_row_ids()

    deleted = []
    for batch in reader:
        assert batch.schema.names == ["_rowid"]
        deleted.extend(batch.column("_rowid").to_pylist())

    assert sorted(deleted) == sorted([row_ids[1], row_ids[2]])


def test_delta_get_deleted_rows_reads_begin_snapshot(tmp_path):
    payload_size = 2 * 1024 * 1024
    random_bytes = random.Random(42)
    ds = write_dataset(
        pa.table(
            {
                "id": pa.array([1, 2, 3, 4], type=pa.int32()),
                "val": pa.array([10, 10, 10, None], type=pa.int32()),
                "payload": [
                    random_bytes.randbytes(payload_size),
                    b"b",
                    b"c",
                    b"d",
                ],
            }
        ),
        tmp_path,
        enable_stable_row_ids=True,
        max_rows_per_file=1,
    )
    ds.update({"val": "11"}, where="id = 2")
    ds.delete("id IN (2, 4)")

    system = ["_rowid", "_row_created_at_version", "_row_last_updated_at_version"]
    delta = ds.delta(begin_version=1, end_version=3)
    full = delta.get_deleted_rows().read_all().sort_by("_rowid")
    assert full.column_names == ["id", "val", "payload", *system]
    assert full["id"].to_pylist() == [2, 4]
    assert full["val"].to_pylist() == [10, None]
    assert full["_rowid"].to_pylist() == sorted(
        delta.get_deleted_row_ids().read_all().column("_rowid").to_pylist()
    )
    assert full["_row_created_at_version"].to_pylist() == [1, 1]
    assert full["_row_last_updated_at_version"].to_pylist() == [1, 1]

    # The begin snapshot is resolved per range, so an update inside the range
    # is visible when the range starts after it.
    later = (
        ds.delta(begin_version=2, end_version=3)
        .get_deleted_rows(columns=["id", "val"])
        .read_all()
        .sort_by("_rowid")
    )
    assert later.column_names == ["id", "val", *system]
    assert later["id"].to_pylist() == [2, 4]
    assert later["val"].to_pylist() == [11, None]

    assert (
        delta.get_deleted_rows(columns=[])
        .read_all()
        .sort_by("_rowid")
        .equals(full.select(system))
    )
    reordered = (
        delta.get_deleted_rows(columns=["val", "id"]).read_all().sort_by("_rowid")
    )
    assert reordered.equals(full.select(["val", "id", *system]))
    assert (
        delta.get_deleted_rows(columns=None).read_all().sort_by("_rowid").equals(full)
    )

    # A projection reads only the requested columns from the begin snapshot.
    ds.io_stats_incremental()
    projected = delta.get_deleted_rows(columns=["payload"]).read_all()
    projected_bytes = ds.io_stats_incremental().read_bytes
    assert projected.num_rows == 2
    assert projected_bytes < payload_size // 2, projected_bytes

    # Resolve projected columns against the begin snapshot even after a schema
    # change at the end snapshot.
    ds.drop_columns(["val"])
    historical = ds.delta(begin_version=1, end_version=3)
    assert (
        historical.get_deleted_rows(columns=["val"])
        .read_all()
        .sort_by("_rowid")
        .equals(full.select(["val", *system]))
    )
    ds.add_columns({"tag": "id * 2"})
    with pytest.raises(
        ValueError, match=r"Column 'tag' not found in dataset version 1"
    ):
        ds.delta(begin_version=1, end_version=3).get_deleted_rows(columns=["tag"])

    # Reading a cleaned-up begin version fails exactly like the id reader.
    ds.cleanup_old_versions(retain_versions=1)
    with pytest.raises(Exception) as id_error:
        ds.delta(begin_version=1, end_version=3).get_deleted_row_ids().read_all()
    with pytest.raises(type(id_error.value)):
        ds.delta(begin_version=1, end_version=3).get_deleted_rows(
            columns=["id"]
        ).read_all()


def test_delta_deleted_rows_take_is_scoped_to_affected_fragments(tmp_path):
    # A cold poll for one deleted row must not load every begin fragment's
    # row-id lineage. Spilled sequences make the reads observable; growing the
    # untouched fragments while keeping the delete fixed keeps them comparable.
    overheads = []
    for n in (2, 16, 64):
        path = tmp_path / f"sparse_{n}"
        ds = write_dataset(
            pa.table({"id": list(range(n * 8)), "value": ["value"] * (n * 8)}),
            path,
            enable_stable_row_ids=True,
            max_rows_per_file=2,
        )
        ds.update_config(
            {
                "lance.row_lineage.spill": "true",
                "lance.row_lineage.inline_max_bytes": "0",
            }
        )
        ds.optimize.compact_files(target_rows_per_fragment=8)
        assert len(ds.get_fragments()) == n
        assert all(
            f.metadata.row_id_meta.asdict() == "Column" for f in ds.get_fragments()
        )
        begin = ds.version
        ds.delete("id = 0")

        counts = []
        for method in ("get_deleted_row_ids", "get_deleted_rows"):
            cold = lance.dataset(
                path, metadata_cache_size_bytes=0, index_cache_size_bytes=0
            )
            cold.io_stats_incremental()
            delta = cold.delta(begin_version=begin, end_version=ds.version)
            kwargs = {"columns": ["id"]} if method == "get_deleted_rows" else {}
            assert getattr(delta, method)(**kwargs).read_all().num_rows == 1
            counts.append(cold.io_stats_incremental().read_iops)
        overheads.append(counts[1] - counts[0])

    assert overheads[-1] <= overheads[0] + 4, overheads


def test_delta_get_upserted_rows():
    table = pa.table(
        {
            "id": pa.array([1, 2, 3], type=pa.int32()),
            "val": pa.array(["a", "b", "c"], type=pa.string()),
        }
    )
    ds = write_dataset(
        table, "memory://delta_api_test_upsert", enable_stable_row_ids=True
    )
    ds.update({"val": "'b_updated'"}, where="id = 2")
    ds.insert(
        pa.table(
            {
                "id": pa.array([4], type=pa.int32()),
                "val": pa.array(["d"], type=pa.string()),
            }
        )
    )

    rows = ds.delta(begin_version=1, end_version=3).get_upserted_rows().read_all()
    assert sorted(rows.column("id").to_pylist()) == [2, 4]


def test_delta_with_dates():
    table = pa.table({"id": pa.array([1, 2], type=pa.int32())})
    ds = write_dataset(
        table, "memory://delta_api_test_dates", enable_stable_row_ids=True
    )
    # versions() returns a naive local datetime. Attach the local zone before
    # converting to UTC; labeling that wall time as UTC shifts the window.
    created = ds.versions()[0]["timestamp"]
    local_tz = datetime.now().astimezone().tzinfo
    created_utc = created.replace(tzinfo=local_tz).astimezone(timezone.utc)
    begin = created_utc + timedelta(microseconds=1)
    ds.insert(pa.table({"id": pa.array([3], type=pa.int32())}))

    end = datetime.now(timezone.utc) + timedelta(hours=1)
    inserted = ds.delta(begin_date=begin, end_date=end).get_inserted_rows().read_all()
    assert inserted.column("id").to_pylist() == [3]

    # Aware values name instants. The same window in another zone still
    # selects the write that happened inside it.
    shifted_begin = begin.astimezone(timezone(timedelta(hours=8)))
    shifted_end = end.astimezone(timezone(timedelta(hours=-5)))
    inserted = (
        ds.delta(begin_date=shifted_begin, end_date=shifted_end)
        .get_inserted_rows()
        .read_all()
    )
    assert inserted.column("id").to_pylist() == [3]

    # Naive datetimes are local wall times, matching versions() and asof.
    # Dropping the zone from a UTC value would name a different instant
    # wherever the machine is not on UTC.
    naive_begin = begin.astimezone().replace(tzinfo=None)
    naive_end = end.astimezone().replace(tzinfo=None)
    inserted = (
        ds.delta(begin_date=naive_begin, end_date=naive_end)
        .get_inserted_rows()
        .read_all()
    )
    assert inserted.column("id").to_pylist() == [3]


def test_delta_date_checkpoint(tmp_path):
    ds = write_dataset(
        pa.table({"id": [1, 2]}), tmp_path / "data", enable_stable_row_ids=True
    )
    begin = ds.get_version()["timestamp"]
    ds.insert(pa.table({"id": [3]}))
    end = ds.get_version()["timestamp"]
    assert end > begin
    checked = ds.delta(
        begin_date=begin, end_date=end, expected_begin_version=1, expected_end_version=2
    )
    assert checked.get_inserted_rows().read_all()["id"].to_pylist() == [3]
    ds.expire_versions(before_version=2)
    with pytest.raises(
        ValueError, match="begin date resolved to version 0, expected 1"
    ):
        checked.change_counts()
    with pytest.raises(ValueError, match="end date resolved to version 0, expected 1"):
        ds.delta(
            begin_date=begin, end_date=begin, expected_end_version=1
        ).list_transactions()


@pytest.mark.parametrize("boundary", ["begin", "end"])
def test_delta_expectation_requires_date(boundary):
    ds = write_dataset(pa.table({"id": [1]}), "memory://")
    name = f"expected_{boundary}_version"
    with pytest.raises(ValueError, match=f"{name} requires {boundary}_date"):
        ds.delta(compared_against=1, **{name: 1})


def test_delta_equal_date_bounds_are_empty():
    ds = write_dataset(pa.table({"id": [1]}), "memory://", enable_stable_row_ids=True)
    stamp = ds.get_version()["timestamp"]
    delta = ds.delta(begin_date=stamp, end_date=stamp.astimezone(timezone.utc))
    assert delta.list_transactions() == []
    assert delta.get_upserted_rows().read_all().num_rows == 0
    assert delta.get_deleted_row_ids().read_all().num_rows == 0


def test_delta_rejects_reversed_date_range():
    ds = write_dataset(pa.table({"id": [1]}), "memory://")
    end = datetime(1970, 1, 1, tzinfo=timezone.utc)
    begin = end + timedelta(microseconds=1)
    delta = ds.delta(begin_date=begin, end_date=end)
    with pytest.raises(ValueError, match="begin date .* is newer than end date"):
        delta.list_transactions()


def test_date_delta_after_external_append(tmp_path):
    uri = tmp_path / "data.lance"
    original = write_dataset(pa.table({"id": [1]}), uri, enable_stable_row_ids=True)
    begin = datetime.now(timezone.utc)
    writer = lance.dataset(uri)
    writer.insert(pa.table({"id": [2]}))
    assert original.version == 1
    assert writer.version == 2

    delta = original.delta(begin_date=begin)
    assert len(delta.list_transactions()) == 1
    observed = delta.get_upserted_rows().read_all()["id"].to_pylist()
    assert observed == [2]
    assert delta.change_counts() == {"inserted": 1, "updated": 0, "deleted": 0}


class _NoOffsetTzInfo(tzinfo):
    """A tzinfo without a UTC offset; Python treats such datetimes as naive."""

    def utcoffset(self, dt):
        return None

    def dst(self, dt):
        return None

    def tzname(self, dt):
        return None


@pytest.fixture
def asia_shanghai_tz():
    # time.tzset is Unix-only, matching the guard in test_dataset.py.
    if not hasattr(time, "tzset"):
        pytest.skip("time.tzset is Unix-only")
    previous = os.environ.get("TZ")
    os.environ["TZ"] = "Asia/Shanghai"
    time.tzset()
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = previous
        time.tzset()


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="time.tzset is Unix-only")
@pytest.mark.usefixtures("asia_shanghai_tz")
def test_delta_naive_version_timestamp_is_local_wall_time(tmp_path):
    """A naive version timestamp passed back as begin_date stays local.

    versions() and get_version() return naive local wall times. In
    Asia/Shanghai, 12:00 is 04:00Z. Labeling that naive value as UTC would
    move an exclusive begin to 12:00Z and skip commits over the next eight
    hours.
    """
    noon = datetime(2026, 6, 1, 12, 0)
    assert noon.utcoffset() is None
    assert noon.astimezone(timezone.utc) == datetime(
        2026, 6, 1, 4, 0, tzinfo=timezone.utc
    )

    ds = write_dataset(
        pa.table({"id": pa.array([1], type=pa.int32())}),
        tmp_path / "delta.lance",
        enable_stable_row_ids=True,
    )
    created = ds.get_version()["timestamp"]
    assert created.tzinfo is None
    assert created == ds.versions()[0]["timestamp"]
    # The same eight-hour shift as 12:00 local versus 12:00Z.
    assert created.astimezone(timezone.utc) == created.replace(
        tzinfo=timezone.utc
    ) - timedelta(hours=8)

    ds.insert(pa.table({"id": pa.array([2], type=pa.int32())}))

    # The commit timestamp, unchanged, is an exclusive begin. The following
    # write stays inside the window.
    inserted = ds.delta(begin_date=created).get_inserted_rows().read_all()
    assert inserted.column("id").to_pylist() == [2]

    # Aware UTC names the same instant.
    inserted = (
        ds.delta(begin_date=created.astimezone(timezone.utc))
        .get_inserted_rows()
        .read_all()
    )
    assert inserted.column("id").to_pylist() == [2]

    # A tzinfo with no offset is naive too, matching asof.
    unmarked = created.replace(tzinfo=_NoOffsetTzInfo())
    assert unmarked.tzinfo is not None
    assert unmarked.utcoffset() is None
    inserted = ds.delta(begin_date=unmarked).get_inserted_rows().read_all()
    assert inserted.column("id").to_pylist() == [2]


@pytest.mark.usefixtures("asia_shanghai_tz")
def test_delta_dates_accept_the_types_of_asof(tmp_path):
    ds = write_dataset(
        pa.table({"id": [1]}), tmp_path / "delta.lance", enable_stable_row_ids=True
    )
    begin = ds.get_version()["timestamp"]
    _wait_until_after(begin)
    ds.insert(pa.table({"id": [2]}))
    end = ds.get_version()["timestamp"]
    _wait_until_after(end)
    ds.insert(pa.table({"id": [3]}))

    def as_utc(stamp):
        return pd.Timestamp(stamp.astimezone(timezone.utc))

    for convert in (pd.Timestamp, as_utc, str):
        delta = ds.delta(begin_date=convert(begin), end_date=convert(end))
        assert delta.get_inserted_rows().read_all()["id"].to_pylist() == [2]


@pytest.mark.parametrize(
    ("value", "error", "message"),
    [
        (pd.NaT, ValueError, "NaT is not a valid version timestamp"),
        (1, TypeError, "Unrecognized version timestamp 1"),
    ],
)
def test_delta_rejects_other_dates(tmp_path, value, error, message):
    ds = write_dataset(pa.table({"id": [1]}), tmp_path / "delta.lance")
    with pytest.raises(error, match=message):
        ds.delta(begin_date=value)
    with pytest.raises(error, match=message):
        ds.delta(begin_date=ds.get_version()["timestamp"], end_date=value)


def _wait_until_after(stamp: datetime) -> None:
    """Block until the local clock moves past ``stamp``.

    An inclusive end keeps every commit in that microsecond. The commit that
    exercises the upper bound has to land in a later one.
    """
    deadline = time.monotonic() + 2.0
    while datetime.now() <= stamp:
        if time.monotonic() > deadline:
            break
        time.sleep(0.0002)


def test_delta_exposed_version_timestamps_round_trip(tmp_path):
    """get_version() timestamps are the exclusive begin and inclusive end.

    Create ids 1 and 9, append 2, delete 9, then a later append. (1, 3] is
    inserted id 2 and deleted row id 1. A membership check on 2 would still
    pass if version 1 leaked, and a begin that resolved to version 0 would
    report no deletions.
    """
    uri = tmp_path / "delta.lance"
    ds = write_dataset(pa.table({"id": [1, 9]}), uri, enable_stable_row_ids=True)
    ds.insert(pa.table({"id": [2]}))
    live = ds.to_table(columns=["id"], with_row_id=True)
    row_id_of_9 = dict(zip(live["id"].to_pylist(), live["_rowid"].to_pylist()))[9]
    assert row_id_of_9 == 1
    ds.delete("id = 9")
    end_commit = ds.get_version()["timestamp"]
    _wait_until_after(end_commit)
    ds.insert(pa.table({"id": [3]}))
    assert ds.version == 4

    begin = lance.dataset(uri, version=1).get_version()["timestamp"]
    end = lance.dataset(uri, version=3).get_version()["timestamp"]
    reported = {v["version"]: v["timestamp"] for v in ds.versions()}
    assert begin == reported[1]
    assert end == reported[3]
    assert begin.tzinfo is None
    assert end.tzinfo is None

    delta = ds.delta(begin_date=begin, end_date=end)
    assert len(delta.list_transactions()) == 2
    inserted = delta.get_inserted_rows().read_all()["id"].to_pylist()
    deleted = delta.get_deleted_row_ids().read_all()["_rowid"].to_pylist()
    assert inserted == [2]
    assert deleted == [1]

    by_version = ds.delta(begin_version=1, end_version=3)
    assert by_version.get_inserted_rows().read_all()["id"].to_pylist() == inserted
    assert by_version.get_deleted_row_ids().read_all()["_rowid"].to_pylist() == deleted


def test_delta_groups_commits_that_share_a_microsecond(tmp_path):
    """Commits versions() reports at one timestamp are a single boundary.

    An exclusive begin skips every commit in that microsecond. An inclusive
    end keeps every one of them. Expected ids are that group, so a second
    commit sharing the microsecond cannot leak past the end or survive the
    begin.
    """
    uri = tmp_path / "delta.lance"
    ds = write_dataset(pa.table({"id": [1]}), uri, enable_stable_row_ids=True)
    ds.insert(pa.table({"id": [2]}))
    _wait_until_after(ds.get_version()["timestamp"])
    ds.insert(pa.table({"id": [3]}))
    assert ds.version == 3

    written = {1: 1, 2: 2, 3: 3}
    order = []
    groups = {}
    for entry in ds.versions():
        stamp = entry["timestamp"]
        assert stamp.tzinfo is None
        if stamp not in groups:
            order.append(stamp)
            groups[stamp] = []
        groups[stamp].append(entry["version"])
    assert order[-1] > order[0]

    def ids_of(versions):
        return [written[version] for version in versions]

    shared = order[0]
    after = order[-1]
    before = shared - timedelta(seconds=1)
    first = groups[shared]
    later = [version for stamp in order[1:] for version in groups[stamp]]

    skipped = (
        ds.delta(begin_date=shared, end_date=after)
        .get_inserted_rows()
        .read_all()["id"]
        .to_pylist()
    )
    assert skipped == ids_of(later)

    kept = (
        ds.delta(begin_date=before, end_date=shared)
        .get_inserted_rows()
        .read_all()["id"]
        .to_pylist()
    )
    assert kept == ids_of(first)


@pytest.mark.parametrize("begin,end", [(0, 5), (1, 5), (2, 5), (5, 5), (0, 0)])
def test_delta_change_counts(tmp_path, begin, end):
    ds = write_dataset(
        pa.table({"id": [1, 2, 3], "val": ["a", "b", "c"]}),
        tmp_path,
        enable_stable_row_ids=True,
        max_rows_per_file=1,
    )
    ds.insert(pa.table({"id": [4, 5], "val": ["d", "e"]}))
    ds.update({"val": "'changed'"}, where="id IN (1, 4)")
    ds.delete("id IN (2, 5)")
    ds.insert(pa.table({"id": [6], "val": ["f"]}))
    delta = ds.delta(begin_version=begin, end_version=end)
    expected = {
        "inserted": sum(batch.num_rows for batch in delta.get_inserted_rows()),
        "updated": sum(batch.num_rows for batch in delta.get_updated_rows()),
        "deleted": sum(batch.num_rows for batch in delta.get_deleted_row_ids()),
    }
    assert delta.change_counts() == expected
    if (begin, end) == (1, 5):
        assert expected == {"inserted": 2, "updated": 1, "deleted": 1}


def test_delta_change_counts_avoids_payload_reads(tmp_path):
    payload_size = 2 * 1024 * 1024
    random_bytes = random.Random(42)
    ds = write_dataset(
        pa.table({"id": [1], "payload": [random_bytes.randbytes(payload_size)]}),
        tmp_path,
        enable_stable_row_ids=True,
    )
    ds.insert(pa.table({"id": [2], "payload": [random_bytes.randbytes(payload_size)]}))
    delta = ds.delta(compared_against=1)
    ds.io_stats_incremental()
    assert delta.change_counts() == {"inserted": 1, "updated": 0, "deleted": 0}
    assert ds.io_stats_incremental().read_bytes < payload_size // 2
    assert delta.get_inserted_rows().read_all().num_rows == 1
    assert ds.io_stats_incremental().read_bytes >= payload_size


def test_delta_change_counts_after_compaction(tmp_path):
    ds = write_dataset(
        pa.table({"id": [1, 2, 3], "val": ["a", "b", "c"]}),
        tmp_path,
        enable_stable_row_ids=True,
        max_rows_per_file=1,
    )
    ds.insert(pa.table({"id": [4], "val": ["d"]}))
    ds.update({"val": "'updated'"}, where="id = 1")
    ds.delete("id = 2")
    ds.optimize.compact_files()
    assert ds.delta(compared_against=1).change_counts() == {
        "inserted": 1,
        "updated": 1,
        "deleted": 1,
    }
