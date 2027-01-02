# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import duckdb
import lance
import pyarrow as pa
import pyarrow.dataset as pads
import pytest


@pytest.mark.skip(reason="Unsigned integers not available for pushdown yet")
def test_duckdb_filter_on_rowid(tmp_path):
    tab = pa.table({"a": [1, 2, 3], "b": [4, 5, 6]})
    ds = lance.write_dataset(tab, str(tmp_path))
    ds = lance.dataset(str(tmp_path), default_scan_options={"with_row_id": True})
    row_ids = ds.scanner(columns=[], with_row_id=True).to_table().column(0).to_pylist()
    expected = tab.slice(1, 1)
    actual = duckdb.query(
        f"SELECT * FROM ds WHERE _rowid = {row_ids[1]}"
    ).to_arrow_table()

    assert actual.to_pydict() == expected.to_pydict()


def test_duckdb_pushdown_extension_types(tmp_path):
    # PyArrow encodes unsigned integers and large strings/binaries as Arrow's
    # Substrait extension types. Polars writes every string column as large_string.
    tab = pa.table(
        {
            "filterme": [1, 2, 3],
            "largebin": pa.array([b"123", b"456", b"789"], pa.large_binary()),
            "largestr": pa.array(["a", "b", "c"], pa.large_string()),
            "unsigned": pa.array([1, 2, 2**64 - 1], pa.uint64()),
            "othercol": [4, 5, 6],
        }
    )
    ds = lance.write_dataset(tab, str(tmp_path))  # noqa: F841
    expected = tab.slice(1, 1)
    actual = duckdb.query("SELECT * FROM ds WHERE filterme = 2").to_arrow_table()
    assert actual.to_pydict() == expected.to_pydict()

    expected = tab.slice(0, 1)
    actual = duckdb.query("SELECT * FROM ds WHERE othercol = 4").to_arrow_table()
    assert actual.to_pydict() == expected.to_pydict()

    # Unclear if all of these result in pushdown or not but they shouldn't error if
    # they do.
    for filt in [
        "filterme != 2 AND filterme != 1",
        "filterme in (1)",
        "filterme IS NULL",
        "filterme IS NOT NULL",
        "filterme < 2",
        "largebin = '456'",
        "largestr = 'b'",
        "largestr IN ('a', 'c')",
        "unsigned > 1",
        "unsigned = 18446744073709551615",
    ]:
        expected = duckdb.query(f"SELECT * FROM tab WHERE {filt}").to_arrow_table()
        actual = duckdb.query(f"SELECT * FROM ds WHERE {filt}").to_arrow_table()
        assert actual == expected


def test_duckdb_pushdown_struct_field(tmp_path):
    # DuckDB pushes a filter on a struct field down as a nested field reference.
    tab = pa.table(
        {
            "id": [1, 2, 3],
            "meta": [{"x": 1, "y": "a"}, {"x": 6, "y": "b"}, {"x": 9, "y": "c"}],
        }
    )
    ds = lance.write_dataset(tab, str(tmp_path))  # noqa: F841
    actual = duckdb.query("SELECT id FROM ds WHERE meta.x > 5 ORDER BY id").fetchall()
    assert actual == [(2,), (3,)]
    actual = duckdb.query("SELECT id FROM ds WHERE meta.y = 'a'").fetchall()
    assert actual == [(1,)]


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT id FROM t WHERE val > 3 ORDER BY id",
        "SELECT * FROM t WHERE id >= 20 ORDER BY id",
        "SELECT count(*) AS c FROM t",
        "SELECT count(*) AS c FROM t WHERE val > 3",
    ],
)
def test_datafusion_reads_lance_as_pyarrow_dataset(tmp_path, sql):
    df = pytest.importorskip("datafusion")
    table = pa.table({"id": list(range(24)), "val": [i % 7 for i in range(24)]})
    lance.write_dataset(table, str(tmp_path), max_rows_per_file=4)
    lance.dataset(str(tmp_path)).delete("id = 9")
    ds = lance.dataset(str(tmp_path))

    def query(dataset):
        ctx = df.SessionContext()
        ctx.register_dataset("t", dataset)
        return pa.Table.from_batches(ctx.sql(sql).collect()).to_pydict()

    # The same query on an ordinary PyArrow dataset is the unaffected control.
    assert query(ds) == query(pads.dataset(ds.to_table()))
