# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors


"""Tests for sort by"""

from pathlib import Path

import lance
import pyarrow as pa
import pytest
from lance._dataset.scanner import ColumnOrdering


def test_one_column_order_by(tmp_path: Path):
    base_dir = tmp_path / "dataset"
    data = pa.table(
        {"int_col": [2, 1, 3, None, 4], "str_col": ["a", None, "d", "b", "c"]}
    )
    dataset = lance.write_dataset(data, base_dir)

    ## asc null_last
    ordering = ColumnOrdering("int_col")
    true_value = pa.table(
        {"int_col": [1, 2, 3, 4, None], "str_col": [None, "a", "d", "c", "b"]}
    )
    assert dataset.scanner(order_by=[ordering]).to_table() == true_value

    ## asc null_first
    ordering = ColumnOrdering("int_col", nulls_first=True)
    true_value = pa.table(
        {
            "int_col": [None, 1, 2, 3, 4],
            "str_col": ["b", None, "a", "d", "c"],
        }
    )
    assert dataset.scanner(order_by=[ordering]).to_table() == true_value

    ## desc null_last
    ordering = ColumnOrdering("int_col", ascending=False)
    true_value = pa.table(
        {
            "int_col": [4, 3, 2, 1, None],
            "str_col": ["c", "d", "a", None, "b"],
        }
    )
    assert dataset.scanner(order_by=[ordering]).to_table() == true_value

    ## desc null_first
    ordering = ColumnOrdering("int_col", ascending=False, nulls_first=True)
    true_value = pa.table(
        {
            "int_col": [None, 4, 3, 2, 1],
            "str_col": ["b", "c", "d", "a", None],
        }
    )
    assert dataset.scanner(order_by=[ordering]).to_table() == true_value


def test_two_column_order_by(tmp_path: Path):
    base_dir = tmp_path / "dataset"
    data = pa.table(
        {
            "int_col": [2, 1, 3, 3, None, 4, 3],
            "str_col": ["a", None, "d", None, "b", "c", "e"],
        }
    )
    dataset = lance.write_dataset(data, base_dir)

    ## int column asc null_last and str col desc null
    ordering1 = ColumnOrdering("int_col")
    ordering2 = ColumnOrdering("str_col", ascending=False, nulls_first=True)

    true_value = pa.table(
        {
            "int_col": [1, 2, 3, 3, 3, 4, None],
            "str_col": [None, "a", None, "e", "d", "c", "b"],
        }
    )
    assert dataset.scanner(order_by=[ordering1, ordering2]).to_table() == true_value

    ## Can also pass just column name for default behavior
    assert dataset.to_table(order_by=["int_col", ordering2]) == true_value


def test_all_order_by_support_functions(tmp_path: Path):
    base_dir = tmp_path / "dataset"
    data = pa.table(
        {"int_col": [2, 1, 3, None, 4], "str_col": ["a", None, "d", "b", "c"]}
    )
    dataset = lance.write_dataset(data, base_dir)

    ## asc null_last
    ordering = ColumnOrdering("int_col")
    true_value = pa.table(
        {"int_col": [1, 2, 3, 4, None], "str_col": [None, "a", "d", "c", "b"]}
    )

    assert dataset.to_table(order_by=[ordering]) == true_value
    assert pa.Table.from_batches(dataset.to_batches(order_by=[ordering])) == true_value
    assert dataset.scanner(order_by=[ordering]).to_table() == true_value

    fragment = dataset.get_fragment(0)
    assert fragment.to_table(order_by=[ordering]) == true_value
    assert pa.Table.from_batches(fragment.to_batches(order_by=[ordering])) == true_value
    assert fragment.scanner(order_by=[ordering]).to_table() == true_value


@pytest.mark.parametrize(
    "ordering",
    [
        pytest.param("value", id="column-name"),
        pytest.param(ColumnOrdering("value"), id="ordering-object"),
    ],
)
def test_default_scan_options_order_by(tmp_path: Path, ordering: str | ColumnOrdering):
    data = pa.table({"value": [3, None, 1, 2]})
    dataset = lance.write_dataset(data, tmp_path, max_rows_per_file=2)
    ascending = pa.table({"value": [1, 2, 3, None]})
    assert dataset.scanner(order_by=["value"]).to_table() == ascending

    ordered = lance.dataset(tmp_path, default_scan_options={"order_by": [ordering]})
    assert ordered.to_table() == ascending

    override = [ColumnOrdering("value", ascending=False, nulls_first=True)]
    assert ordered.scanner(order_by=override).to_table() == pa.table(
        {"value": [None, 3, 2, 1]}
    )
    assert ordered.scanner(order_by=[]).to_table() == data


def test_default_scan_options_order_by_rejects_bare_string(tmp_path: Path):
    data = pa.table({"x": [3, 1, 2], "y": [3, 2, 1], "xy": [1, 3, 2]})
    lance.write_dataset(data, tmp_path, max_rows_per_file=2)
    ordered = lance.dataset(tmp_path, default_scan_options={"order_by": "xy"})
    with pytest.raises(TypeError, match="orderings must"):
        ordered.to_table()


@pytest.mark.parametrize(
    ("indexed", "row_filter", "expected_pages"),
    [
        (False, "id != 2", [[1, 3], [6, 0], [5, 4]]),
        (True, "rank >= 1", [[1, 2], [3, 6], [0, 5]]),
    ],
)
def test_cursor_page_preserves_ties_and_exact_eof(
    tmp_path: Path, indexed: bool, row_filter: str, expected_pages: list[list[int]]
):
    data = pa.table({"id": range(7), "rank": [2, 1, 1, 1, None, 2, 1]})
    dataset = lance.write_dataset(data, tmp_path, max_rows_per_file=2)
    if indexed:
        dataset.create_scalar_index("rank", "BTREE")
    scan = dataset.scanner(
        columns=["id"],
        filter=row_filter,
        order_by=["rank"],
        ordered_index="required" if indexed else "off",
        batch_size=1,
    )

    token = None
    for position, expected in enumerate(expected_pages):
        page, token = scan.to_page(2, page_token=token)
        assert page["id"].to_pylist() == expected
        assert (token is None) == (position == len(expected_pages) - 1)

    expected_ids = sorted(row for page in expected_pages for row in page)
    full_scan = dataset.scanner(columns=["id"], filter=row_filter, ordered_index="off")
    assert sorted(full_scan.to_table()["id"].to_pylist()) == expected_ids


def test_cursor_page_requires_original_scan_and_snapshot(tmp_path: Path):
    dataset = lance.write_dataset(pa.table({"id": [1, 2, 3]}), tmp_path)
    options = {"columns": ["id"], "filter": "id > 0", "order_by": ["id"]}
    scanner = dataset.scanner(**options)
    first, token = scanner.to_page(2)
    assert first["id"].to_pylist() == [1, 2]
    assert token is not None

    other_filter = dataset.scanner(**{**options, "filter": "id > 1"})
    with pytest.raises(ValueError, match="Pagination query mismatch"):
        other_filter.to_page(2, page_token=token)

    current = lance.write_dataset(pa.table({"id": [4]}), tmp_path, mode="append")
    with pytest.raises(ValueError, match="Pagination snapshot mismatch"):
        current.scanner(**options).to_page(2, page_token=token)

    pinned = lance.dataset(tmp_path, version=dataset.version)
    last, next_token = pinned.scanner(**options).to_page(2, page_token=token)
    assert last["id"].to_pylist() == [3]
    assert next_token is None


def test_cursor_page_plain_scan_and_empty_result(tmp_path: Path):
    dataset = lance.write_dataset(
        pa.table({"id": [2, 1, 3, 0]}), tmp_path, max_rows_per_file=2
    )
    plain = dataset.scanner()
    first, token = plain.to_page(3)
    assert first["id"].to_pylist() == [2, 1, 3]
    assert token is not None
    last, next_token = plain.to_page(1, page_token=token)
    assert last["id"].to_pylist() == [0]
    assert next_token is None

    empty, token = dataset.scanner(filter="id > 10").to_page(2)
    assert empty == pa.table({"id": pa.array([], type=pa.int64())})
    assert token is None


@pytest.mark.parametrize("invalid_size", [0, -1, True, 2.5])
def test_cursor_page_rejects_invalid_sizes(tmp_path: Path, invalid_size):
    dataset = lance.write_dataset(pa.table({"id": [1, 2]}), tmp_path)
    exc = TypeError if isinstance(invalid_size, (bool, float)) else ValueError
    with pytest.raises(exc):
        dataset.scanner().to_page(invalid_size)


def test_cursor_page_rejects_malformed_token(tmp_path: Path):
    dataset = lance.write_dataset(pa.table({"id": [1, 2]}), tmp_path)
    with pytest.raises(ValueError, match="Invalid page token"):
        dataset.scanner().to_page(1, page_token="not-a-page-token")


@pytest.mark.parametrize("options", [{"limit": 1}, {"offset": 1}])
def test_cursor_page_rejects_limit_and_offset(tmp_path: Path, options):
    dataset = lance.write_dataset(pa.table({"id": [1, 2]}), tmp_path)
    with pytest.raises(ValueError, match="cannot be combined with limit"):
        dataset.scanner(**options).to_page(1)


def test_cursor_page_rejects_vector_search(tmp_path: Path):
    data = pa.table({"vector": pa.array([[1.0, 2.0]], type=pa.list_(pa.float32(), 2))})
    dataset = lance.write_dataset(data, tmp_path)
    scan = dataset.scanner(nearest={"column": "vector", "q": [1.0, 2.0]})
    with pytest.raises(NotImplementedError, match="vector or full-text search"):
        scan.to_page(1)
