# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors


"""Tests for predicate pushdown"""

import random
from datetime import date, datetime, timedelta
from decimal import Decimal
from functools import reduce
from operator import and_, or_
from pathlib import Path
from zoneinfo import ZoneInfo

import lance
import numpy as np
import pandas as pd
import pandas.testing as tm
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from lance._dataset import expression
from lance._dataset.expression import _metadata_items, balance_and_or
from lance._dataset.scanner import _serialize_expression
from lance.vector import vec_to_table

# PyArrow 16 and later write unsigned integers, large_string, large_binary,
# date64, time32 and time64("ns") as types Lance can decode inside a struct or
# list. Older versions cannot filter on such nested fields.
requires_pyarrow_16 = pytest.mark.skipif(
    int(pa.__version__.split(".")[0]) < 16,
    reason="PyArrow < 16 cannot write these nested types to Substrait",
)


def create_table(nrows=100):
    intcol = pa.array(range(nrows))
    floatcol = pa.array(np.arange(nrows) * 2 / 3, type=pa.float32())
    arr = np.arange(nrows) < nrows / 2
    structcol = pa.StructArray.from_arrays(
        [
            pa.array(arr, type=pa.bool_()),
            pa.array([date(2021, 1, 1) + timedelta(days=i) for i in range(nrows)]),
            pa.array([datetime(2021, 1, 1) + timedelta(hours=i) for i in range(nrows)]),
        ],
        names=["bool", "date", "dt"],
    )
    random.seed(42)

    def gen_str(n):
        return "".join(random.choices("abc", k=n))

    string_col = pa.array([gen_str(2) for _ in range(nrows)])

    decimal_col = pa.array([Decimal(f"{str(i)}.000") for i in range(nrows)])

    tbl = pa.Table.from_arrays(
        [intcol, floatcol, structcol, string_col, decimal_col],
        names=["int", "float", "rec", "str", "decimal"],
    )
    return tbl


@pytest.fixture()
def dataset(tmp_path: Path):
    tbl = create_table()
    yield lance.write_dataset(tbl, tmp_path)


def test_simple_predicates(dataset):
    predicates = [
        pc.field("int") >= 50,
        pc.field("int") == 50,
        pc.field("int") != 50,
        pc.field("float") < 30.0,
        pc.field("float") > 30.0,
        pc.field("float") <= 30.0,
        pc.field("float") >= 30.0,
        pc.field("str") != "aa",
        pc.field("str") == "aa",
        (pc.field("int") >= 50) & (pc.field("int") < 200),
        pc.invert(pc.field("int") >= 50),
        pc.is_null(pc.field("int")),
        pc.field("int") + 3 >= 50,
        pc.is_valid(pc.field("int")),
    ]
    # test simple
    for expr in predicates:
        assert dataset.to_table(filter=expr) == dataset.to_table().filter(expr)


@pytest.mark.parametrize(
    "expr",
    [
        pytest.param(pc.field("f32").isin([0.1, 0.7]), id="float32"),
        pytest.param(~pc.field("f32").isin([0.1]), id="float32_not"),
        pytest.param(
            (pc.field("f32") > 0.5) & pc.field("f32").isin([0.7]), id="float32_and"
        ),
        pytest.param(pc.field("i64").isin([float(2**53)]), id="int64"),
        pytest.param(pc.field("u64").isin([float(2**53)]), id="uint64"),
        pytest.param(pc.field("s", "f32").isin([0.1]), id="struct_field"),
        pytest.param(pc.field("f32").isin([0.1, 1e300]), id="float32_overflow"),
        pytest.param(~pc.field("f32").isin([0.1, 1e300]), id="float32_overflow_not"),
        pytest.param(pc.field("f32").isin([0.1, 1e-300]), id="float32_underflow"),
        pytest.param(pc.field("i64").isin([-0.0, float(2**53)]), id="int64_zero"),
        pytest.param(pc.field("u64").isin([-0.0, float(2**53)]), id="uint64_zero"),
    ],
)
@pytest.mark.parametrize("use_index", [False, True])
def test_pyarrow_isin_float_value_set(tmp_path: Path, expr, use_index):
    """PyArrow casts an `isin` value set to the column's type. Widening the
    column to float64 instead makes 0.1 miss the float32 nearest to it, and
    makes 2**53 match 2**53 + 1 as well."""
    table = pa.table(
        {
            "id": range(6),
            "f32": pa.array([0.1, 0.5, 0.7, 1.0, float("inf"), 0.0], pa.float32()),
            "i64": pa.array([1, 2**53, 2**53 + 1, 5, 0, 7], pa.int64()),
            "u64": pa.array([1, 2**53, 2**53 + 1, 5, 0, 7], pa.uint64()),
            "s": pa.array(
                [{"f32": v} for v in [0.1, 0.5, 0.7, 1.0, 2.0, 3.0]],
                pa.struct([("f32", pa.float32())]),
            ),
        }
    )
    dataset = lance.write_dataset(table, tmp_path, max_rows_per_file=2)
    if use_index:
        for column in ["f32", "i64", "u64"]:
            dataset.create_scalar_index(column, "BTREE")

    expected = table.filter(expr)["id"].to_pylist()
    assert 0 < len(expected) < table.num_rows
    assert sorted(dataset.to_table(filter=expr)["id"].to_pylist()) == expected
    assert dataset.count_rows(filter=expr) == len(expected)
    assert dataset.delete(expr)["num_deleted_rows"] == len(expected)


@pytest.mark.parametrize("value_set", [[1, None], [None], [1], []])
@pytest.mark.parametrize("skip_nulls", [False, True])
@pytest.mark.parametrize("use_index", [False, True])
@pytest.mark.parametrize("all_null", [False, True])
def test_pyarrow_isin_null_value_set(
    tmp_path: Path, value_set, skip_nulls, use_index, all_null
):
    values = [None] * 6 if all_null else [1, None, 2, 1, None, 2]
    table = pa.table({"i": pa.array(values, pa.int64())})
    dataset = lance.write_dataset(table, tmp_path, max_rows_per_file=3)
    assert len(dataset.get_fragments()) == 2
    if use_index:
        dataset.create_scalar_index("i", "BTREE")

    expr = pc.is_in(
        pc.field("i"),
        value_set=pa.array(value_set, pa.int64()),
        skip_nulls=skip_nulls,
    )
    if not skip_nulls:
        assert expr.equals(pc.field("i").isin(pa.array(value_set, pa.int64())))
    if None in value_set:
        # PyArrow drops skip_nulls during Substrait serialization, so both modes
        # must be rejected rather than silently applying SQL IN semantics.
        for predicate in [expr, ~expr, expr | (pc.field("i") == 2)]:
            with pytest.raises(ValueError, match="skip_nulls"):
                dataset.to_table(filter=predicate)
            with pytest.raises(ValueError, match="skip_nulls"):
                dataset.count_rows(filter=predicate)
            with pytest.raises(ValueError, match="skip_nulls"):
                dataset.get_fragments()[0].to_table(filter=predicate)
        if not skip_nulls:
            non_null_values = pa.array(
                [value for value in value_set if value is not None], pa.int64()
            )
            explicit_null_match = (
                pc.field("i").isin(non_null_values) | pc.field("i").is_null()
            )
            assert dataset.to_table(filter=explicit_null_match) == table.filter(expr)
    else:
        # A null value is not in the set, so PyArrow keeps null rows under ~isin.
        for predicate in [
            expr,
            ~expr,
            ~(expr | (pc.field("i") == 2)),
            expr == pc.scalar(False),
            ~expr.isin([False]),
        ]:
            expected = table.filter(predicate)
            assert dataset.to_table(filter=predicate) == expected
            assert dataset.count_rows(filter=predicate) == expected.num_rows

    assert dataset.to_table(filter="i IN (1, NULL)")["i"].to_pylist() == [
        value for value in values if value == 1
    ]


def test_pyarrow_predicate_with_default_row_id(tmp_path: Path):
    table = pa.table({"uid": [1, 2, 3], "number": [10, 20, 10]})
    lance.write_dataset(table, tmp_path)
    dataset = lance.dataset(tmp_path, default_scan_options={"with_row_id": True})

    actual = dataset.to_table(filter=pc.field("number") == 10)

    expected = pa.table(
        {
            "uid": [1, 3],
            "number": [10, 10],
            "_rowid": pa.array([0, 2], pa.uint64()),
        }
    )
    assert actual == expected


def test_sql_predicates(dataset):
    # Predicate and expected number of rows
    predicates_nrows = [
        ("int >= 50", 50),
        ("int = 50", 1),
        ("int != 50", 99),
        ("int BETWEEN 50 AND 60", 11),
        ("float < 30.0", 45),
        ("str = 'aa'", 16),
        ("str in ('aa', 'bb')", 26),
        ("rec.bool", 50),
        ("rec.bool is true", 50),
        ("rec.bool is not true", 50),
        ("rec.bool is false", 50),
        ("rec.bool is not false", 50),
        ("rec.date = cast('2021-01-01' as date)", 1),
        ("rec.dt = cast('2021-01-01 00:00:00' as timestamp(6))", 1),
        ("rec.dt = cast('2021-01-01 00:00:00' as timestamp)", 1),
        ("rec.dt = cast('2021-01-01 00:00:00' as datetime(6))", 1),
        ("rec.dt = cast('2021-01-01 00:00:00' as datetime)", 1),
        ("rec.dt = TIMESTAMP '2021-01-01 00:00:00'", 1),
        ("rec.dt = TIMESTAMP(6) '2021-01-01 00:00:00'", 1),
        ("rec.date = DATE '2021-01-01'", 1),
        ("rec.date >= cast('2021-01-31' as date)", 70),
        ("cast(rec.date as string) = '2021-01-01'", 1),
        ("decimal = DECIMAL(5,3) '12.000'", 1),
        ("decimal >= DECIMAL(5,3) '50.000'", 50),
    ]

    for expr, expected_num_rows in predicates_nrows:
        assert dataset.to_table(filter=expr).num_rows == expected_num_rows


@pytest.mark.parametrize("unit", ["s", "ms", "us"])
@pytest.mark.parametrize("timezone", [None, "UTC", "America/New_York"])
def test_timestamp_pyarrow_predicates(tmp_path: Path, unit: str, timezone: str | None):
    # PyArrow filters reach Lance as Substrait, where the timestamp literal used to be
    # decoded in the wrong unit.
    tz = ZoneInfo(timezone) if timezone else None
    start = datetime(2021, 1, 1, tzinfo=tz)
    ts_type = pa.timestamp(unit, timezone)
    table = pa.table(
        {"ts": pa.array([start + timedelta(hours=i) for i in range(100)], ts_type)}
    )
    dataset = lance.write_dataset(table, tmp_path / f"{unit}_{timezone}")

    cutoff = pa.scalar(start + timedelta(hours=50), ts_type)
    for expr in [
        pc.field("ts") > cutoff,
        pc.field("ts") < cutoff,
        pc.field("ts") == cutoff,
    ]:
        assert dataset.to_table(filter=expr) == table.filter(expr)


@pytest.mark.parametrize("unit", ["s", "ms", "us"])
def test_timestamp_filters_with_finer_literals(tmp_path: Path, unit: str):
    # A literal finer than the column's unit used to be truncated to that unit, so
    # `ts >= <12:00:00.5>` also matched the row at 12:00:00.
    start = datetime(2021, 1, 1, 12)
    table = pa.table(
        {
            "id": range(3),
            "ts": pa.array(
                [start + timedelta(seconds=i) for i in range(3)], pa.timestamp(unit)
            ),
        }
    )
    dataset = lance.write_dataset(table, tmp_path / unit)

    # Half of the column's unit past row 0.
    fraction = {"s": "5", "ms": "0005", "us": "0000005"}[unit]
    literal = f"CAST('2021-01-01 12:00:00.{fraction}' AS TIMESTAMP(9))"
    expected = {
        f"ts >= {literal}": [1, 2],
        f"ts > {literal}": [1, 2],
        f"ts < {literal}": [0],
        f"ts <= {literal}": [0],
        f"ts = {literal}": [],
        f"ts != {literal}": [0, 1, 2],
        f"ts IN ({literal})": [],
    }
    for predicate, ids in expected.items():
        assert dataset.to_table(filter=predicate)["id"].to_pylist() == ids, predicate
        assert dataset.count_rows(predicate) == len(ids), predicate

    # Deleting from the bound on must keep the row before it.
    dataset.delete(f"ts >= {literal}")
    assert dataset.to_table()["id"].to_pylist() == [0]


def test_sql_current_date(tmp_path: Path):
    table = pa.table(
        {"date": pa.array([date(2020, 1, 1), date(2020, 1, 2)], type=pa.date32())}
    )
    dataset = lance.write_dataset(table, tmp_path / "current_date")

    filtered = dataset.to_table(filter="date <= current_date()")
    assert filtered.equals(dataset.to_table())


def _float_dictionary_table() -> pa.Table:
    # Both signs of zero and of NaN, as plain floats and dictionary encoded.
    negative_nan = float(np.copysign(np.nan, -1.0))
    values = [-1.0, -0.0, 0.0, 1.0, float("nan"), negative_nan, None]
    other = [0.0, 0.0, -0.0, 1.0, negative_nan, negative_nan, None]

    def encoded(column):
        keys = pa.array([0, 1, 2, 3, 4, 5, None], pa.int32())
        return pa.DictionaryArray.from_arrays(keys, pa.array(column[:6]))

    return pa.table(
        {
            "id": range(7),
            "plain": pa.array(values),
            "plain_other": pa.array(other),
            "encoded": encoded(values),
            "encoded_other": encoded(other),
        }
    )


@pytest.mark.parametrize(
    "predicate,expected",
    [
        ("{c} = 0.0", [1, 2]),
        ("{c} != 0.0", [0, 3, 4, 5]),
        ("{c} < 0.0", [0]),
        ("{c} >= 0.0", [1, 2, 3, 4, 5]),
        ("{c} <= 1.0", [0, 1, 2, 3]),
        ("{c} IN (0.0, 1.0)", [1, 2, 3]),
        ("{c} NOT IN (0.0, 7.0, 8.0, 9.0)", [0, 3, 4, 5]),
        ("{c} BETWEEN 0.0 AND 1.0", [1, 2, 3]),
        ("{c} = CAST('NaN' AS DOUBLE)", [4, 5]),
        ("{c} < CAST('NaN' AS DOUBLE)", [0, 1, 2, 3]),
        ("{c} = {c}_other", [1, 2, 3, 4, 5]),
        ("{c} < {c}_other", [0]),
    ],
)
@pytest.mark.parametrize("index", [None, "BTREE", "BITMAP"])
def test_sql_filter_on_float_dictionary(tmp_path: Path, predicate, expected, index):
    # The sign of a zero or of a NaN takes no part in a comparison, however the
    # column is encoded.
    dataset = lance.write_dataset(_float_dictionary_table(), tmp_path)
    if index is not None:
        dataset.create_scalar_index("plain", index)
        dataset.create_scalar_index("encoded", index)

    def ids(column):
        rows = dataset.to_table(columns=["id"], filter=predicate.format(c=column))
        return sorted(rows["id"].to_pylist())

    assert ids("plain") == expected
    assert ids("encoded") == expected


def test_delete_with_float_dictionary_filter(tmp_path: Path):
    dataset = lance.write_dataset(_float_dictionary_table(), tmp_path)
    dataset.delete("encoded = 0.0")
    assert dataset.to_table(columns=["id"])["id"].to_pylist() == [0, 3, 4, 5, 6]


@pytest.mark.parametrize(
    "predicate,expected",
    [
        ("array_has({c}, 0.0)", [0, 1, 4]),
        ("NOT array_has({c}, 0.0)", [2, 3, 5]),
        ("array_has({c}, CAST('NaN' AS DOUBLE))", [3, 5]),
        ("array_has_any({c}, [0.0])", [0, 1, 4]),
        ("array_has_all({c}, [0.0, 1.0])", [4]),
    ],
)
@pytest.mark.parametrize("index", [None, "LABEL_LIST"])
def test_list_of_float_dictionaries_membership(
    tmp_path: Path, predicate, expected, index
):
    negative_nan = float(np.copysign(np.nan, -1.0))
    values = pa.array([-0.0, 0.0, 1.0, float("nan"), negative_nan])
    items = pa.DictionaryArray.from_arrays(pa.array([0, 1, 2, 3, 2, 0, 4]), values)
    offsets = [0, 1, 2, 3, 4, 6, 7]
    table = pa.table(
        {
            "id": range(6),
            "plain": pa.ListArray.from_arrays(offsets, items.dictionary_decode()),
            "encoded": pa.ListArray.from_arrays(offsets, items),
        }
    )
    dataset = lance.write_dataset(table, tmp_path)
    if index is not None:
        dataset.create_scalar_index("plain", index)
        dataset.create_scalar_index("encoded", index)

    for column in ["plain", "encoded"]:
        scanner = dataset.scanner(columns=["id"], filter=predicate.format(c=column))
        assert sorted(scanner.to_table()["id"].to_pylist()) == expected, column
        if index is not None:
            assert "ScalarIndexQuery" in scanner.explain_plan(), column
    deleted = dataset.delete(predicate.format(c="encoded"))
    assert deleted["num_deleted_rows"] == len(expected)


def test_illegal_predicates(dataset):
    bad_parse = [
        "str BETWEEN 10 AND 20",
        "str > 10",
        "str AN",
        "🥞",
        "int > 0 LIMIT 1",
    ]
    for expr in bad_parse:
        with pytest.raises(ValueError, match="Invalid user input: *"):
            dataset.to_table(filter=expr)
    with pytest.raises(ValueError, match="No field named foo"):
        dataset.to_table(filter="foo = 7")
    with pytest.raises(ValueError, match="does not return a boolean"):
        dataset.to_table(filter="int")


def test_compound(dataset):
    predicates = [
        pc.field("int") >= 50,
        pc.field("float") < 90.0,
        pc.field("str") == "aa",
    ]
    # test compound
    for expr in predicates:
        for other_expr in predicates:
            compound = expr & other_expr
            assert dataset.to_table(filter=compound) == dataset.to_table().filter(
                compound
            )
            compound = expr | other_expr
            assert dataset.to_table(filter=compound) == dataset.to_table().filter(
                compound
            )


def test_match(tmp_path: Path, provide_pandas: bool):
    array = pa.array(["aaa", "bbb", "abc", "bca", "cab", "cba"])
    table = pa.Table.from_arrays([array], names=["str"])
    dataset = lance.write_dataset(table, tmp_path / "test_match")

    result = dataset.to_table(filter="str LIKE 'a%'").to_pandas()
    pd.testing.assert_frame_equal(result, pd.DataFrame({"str": ["aaa", "abc"]}))

    result = dataset.to_table(filter="str NOT LIKE 'a%'").to_pandas()
    pd.testing.assert_frame_equal(
        result, pd.DataFrame({"str": ["bbb", "bca", "cab", "cba"]})
    )

    result = dataset.to_table(filter="regexp_match(str, 'c.+')").to_pandas()
    pd.testing.assert_frame_equal(result, pd.DataFrame({"str": ["bca", "cab", "cba"]}))


def test_escaped_name(tmp_path: Path, provide_pandas: bool):
    table = pa.table({"silly :name": pa.array([0, 1, 2])})
    dataset = lance.write_dataset(table, tmp_path / "test_escaped_name")

    dataset = lance.dataset(tmp_path / "test_escaped_name")
    result = dataset.to_table(filter="`silly :name` > 1").to_pandas()
    pd.testing.assert_frame_equal(result, pd.DataFrame({"silly :name": [2]}))

    # nested case
    table = pa.table({"outer field": pa.array([{"inner field": i} for i in range(3)])})
    dataset = lance.write_dataset(table, tmp_path / "test_escaped_name_nested")

    dataset = lance.dataset(tmp_path / "test_escaped_name_nested")
    result = dataset.to_table(filter="`outer field`.`inner field` > 1").to_pandas()
    pd.testing.assert_frame_equal(
        result, pd.DataFrame({"outer field": [{"inner field": 2}]})
    )

    # test uppercase name
    table = pa.table({"ALLCAPSNAME": pa.array([0, 1]), "other": pa.array([2, 3])})
    _ = lance.write_dataset(table, tmp_path / "test_uppercase_name")

    dataset = lance.dataset(tmp_path / "test_uppercase_name")
    result = dataset.to_table(filter="`ALLCAPSNAME` > 0").to_pandas()
    pd.testing.assert_frame_equal(
        result, pd.DataFrame([{"ALLCAPSNAME": 1, "other": 3}])
    )

    table = pa.table(
        {"Nested with Space": pa.array([{"Inner With Caps": i} for i in range(3)])}
    )
    _ = lance.write_dataset(table, tmp_path / "test_escaped_name_nested_and_capped")

    dataset = lance.dataset(tmp_path / "test_escaped_name_nested_and_capped")
    result = dataset.to_table(
        filter="`Nested with Space`.`Inner With Caps` > 1"
    ).to_pandas()
    pd.testing.assert_frame_equal(
        result, pd.DataFrame({"Nested with Space": [{"Inner With Caps": 2}]})
    )


def test_functions(tmp_path: Path):
    # Ensure that we can use complex functions
    table = pa.table(
        {"genres": [["action", "comedy"], ["anime", "drama"], ["adventure"]]}
    )
    expected = table.slice(1, 2)
    dataset = lance.write_dataset(table, tmp_path / "test_neg_expr")
    assert (
        dataset.to_table(filter="array_has_any(genres, Array['anime', 'adventure'])")
        == expected
    )

    expected = table.slice(0, 1)
    assert dataset.to_table(filter="array_contains(genres, 'comedy')") == expected


def test_negative_expressions(tmp_path: Path):
    table = pa.table({"x": [-1, 0, 1, 1], "y": [1, 2, 3, 4]})
    dataset = lance.write_dataset(table, tmp_path / "test_neg_expr")
    filters_expected = [
        ("x = -1", [-1]),
        ("x > -1", [0, 1, 1]),
        ("x = 1 * -1", [-1]),
        ("x <= 2 + -2 ", [-1, 0]),
        ("x = y - 2", [-1, 0, 1]),
    ]
    for filter, expected in filters_expected:
        assert dataset.scanner(filter=filter).to_table()["x"].to_pylist() == expected


def create_table_for_duckdb(nvec=10000, ndim=768):
    mat = np.random.randn(nvec, ndim)
    price = (np.random.rand(nvec) + 1) * 100

    def gen_str(n):
        return "".join(random.choices("abc"))

    meta = np.array([gen_str(1) for _ in range(nvec)])
    tbl = (
        vec_to_table(data=mat)
        .append_column("price", pa.array(price))
        .append_column("meta", pa.array(meta))
        .append_column("id", pa.array(range(nvec)))
    )
    return tbl


def test_datatypes(tmp_path):
    table = pa.table(
        {
            "binary": pa.array([b"abc", None], type=pa.binary()),
            "largebin": pa.array([b"abc", None], type=pa.large_binary()),
        }
    )
    dataset = lance.write_dataset(table, tmp_path)

    for filter, expected_matches in [
        ("binary = X'616263'", 1),
        ("binary is NULL", 1),
        ("largebin = X'616263'", 1),
        ("largebin is NULL", 1),
    ]:
        assert dataset.count_rows(filter=filter) == expected_matches


def test_duckdb(tmp_path):
    duckdb = pytest.importorskip("duckdb")
    tbl = create_table_for_duckdb()
    ds = lance.write_dataset(tbl, str(tmp_path))  # noqa: F841

    actual = duckdb.query("SELECT id, meta, price FROM ds WHERE id==1000").to_df()
    expected = duckdb.query("SELECT id, meta, price FROM ds").to_df()
    expected = expected[expected.id == 1000].reset_index(drop=True)
    tm.assert_frame_equal(actual, expected)

    actual = duckdb.query("SELECT id, meta, price FROM ds WHERE id=1000").to_df()
    expected = duckdb.query("SELECT id, meta, price FROM ds").to_df()
    expected = expected[expected.id == 1000].reset_index(drop=True)
    tm.assert_frame_equal(actual, expected)

    actual = duckdb.query(
        "SELECT id, meta, price FROM ds WHERE price>20.0 and price<=90"
    ).to_df()
    expected = duckdb.query("SELECT id, meta, price FROM ds").to_df()
    expected = expected[(expected.price > 20.0) & (expected.price <= 90)].reset_index(
        drop=True
    )
    tm.assert_frame_equal(actual, expected, check_dtype=False)

    actual = duckdb.query("SELECT id, meta, price FROM ds WHERE meta=='aa'").to_df()
    expected = duckdb.query("SELECT id, meta, price FROM ds").to_df()
    expected = expected[expected.meta == "aa"].reset_index(drop=True)
    tm.assert_frame_equal(actual, expected, check_dtype=False)


def test_struct_field_order(tmp_path):
    """
    This test regresses some old behavior where the order of struct fields would get
    messed up due to late materialization and we would get {y,x} instead of {x,y}
    """
    data = pa.table({"struct": [{"x": i, "y": i} for i in range(10)]})
    dataset = lance.write_dataset(data, tmp_path)

    for late_materialization in [True, False]:
        result = dataset.to_table(
            filter="struct.y > 5", late_materialization=late_materialization
        )
        expected = pa.table({"struct": [{"x": i, "y": i} for i in range(6, 10)]})
        assert result == expected


def test_filter_on_column_beside_struct_with_extension_type(tmp_path):
    tensor_type = pa.fixed_shape_tensor(pa.float32(), (3,))
    tensor_arr = pa.ExtensionArray.from_storage(
        tensor_type,
        pa.FixedSizeListArray.from_arrays(pa.array([1.0, 2.0, 3.0], pa.float32()), 3),
    )
    struct_arr = pa.StructArray.from_arrays([tensor_arr], names=["vec"])

    arrow_table = pa.table(
        {
            "id": pa.array([1], pa.int64()),
            "checkpoint": pa.array([None], pa.int64()),
            "items": struct_arr,
        }
    )
    ds = lance.write_dataset(arrow_table, tmp_path)

    expr = pc.field("checkpoint").is_null() | (pc.field("checkpoint") == 0)
    result = ds.to_table(filter=expr)
    assert result["id"].to_pylist() == [1]


def test_filter_on_column_beside_root_extension_type(tmp_path):
    """Filtering should work when the schema has a top-level extension type column.

    fixed_shape_tensor at the root level cannot be converted to a substrait type,
    so it must also be replaced with a placeholder.
    """
    tensor_type = pa.fixed_shape_tensor(pa.float32(), (3,))
    tensor_arr = pa.ExtensionArray.from_storage(
        tensor_type,
        pa.FixedSizeListArray.from_arrays(pa.array([1.0, 2.0, 3.0], pa.float32()), 3),
    )
    arrow_table = pa.table(
        {
            "id": pa.array([1], pa.int64()),
            "checkpoint": pa.array([None], pa.int64()),
            "vec": tensor_arr,
        }
    )
    ds = lance.write_dataset(arrow_table, tmp_path)

    expr = pc.field("checkpoint").is_null() | (pc.field("checkpoint") == 0)
    result = ds.to_table(filter=expr)
    assert result["id"].to_pylist() == [1]


@pytest.mark.parametrize(
    "column",
    [
        # Polars writes list columns as large_list.
        pytest.param(
            pa.array([["a"], ["b"]], pa.large_list(pa.large_string())), id="large_list"
        ),
        # pandas writes timedelta columns as duration.
        pytest.param(
            pa.array([timedelta(seconds=1)] * 2, pa.duration("us")), id="duration"
        ),
        pytest.param(pa.array([Decimal(1)] * 2, pa.decimal256(40, 0)), id="decimal256"),
        pytest.param(pa.array([1, 2], pa.time64("us")), id="time64_us"),
        pytest.param(pa.array([[1], [2]], pa.list_(pa.uint8())), id="list_of_uint8"),
        pytest.param(
            pa.array([{"x": 1}] * 2, pa.struct([("x", pa.uint32())])),
            id="struct_of_uint32",
        ),
        pytest.param(
            pa.array([[("k", 1)]] * 2, pa.map_(pa.large_string(), pa.int64())),
            id="map_with_large_string_key",
        ),
        # Polars writes categorical columns as dictionary<uint32, large_string>.
        pytest.param(
            pa.array(
                [{"c": "a"}, {"c": "b"}],
                pa.struct([("c", pa.dictionary(pa.uint32(), pa.large_string()))]),
            ),
            id="struct_of_categorical",
        ),
    ],
)
def test_filter_on_column_beside_unsupported_substrait_type(tmp_path, column):
    """Filtering should work beside a column whose type cannot round-trip
    through substrait."""
    table = pa.table({"id": [1, 2], "other": column})
    ds = lance.write_dataset(table, tmp_path, max_rows_per_file=1)
    assert ds.to_table(filter=pc.field("id") == 1)["id"].to_pylist() == [1]
    fragment = ds.get_fragments()[1]
    assert fragment.to_table(filter=pc.field("id") == 2)["id"].to_pylist() == [2]
    ds.update({"id": "id + 10"}, where=pc.field("id") == 2)
    ds.delete(pc.field("id") == 1)
    assert ds.to_table()["id"].to_pylist() == [12]


def _tensor_array(values):
    storage = pa.array(values, pa.list_(pa.float32(), 2))
    return pa.ExtensionArray.from_storage(
        pa.fixed_shape_tensor(pa.float32(), (2,)), storage
    )


# Columns of types that Lance binds as a placeholder, with a null in row 1.
_PLACEHOLDER_COLUMNS = [
    pytest.param(
        pa.array(
            [[1.0, 2.0], None, [None, None], [3.0, 4.0]], pa.list_(pa.float32(), 2)
        ),
        id="fixed_size_list",
    ),
    pytest.param(
        pa.array([["a"], None, [], [None]], pa.large_list(pa.large_string())),
        id="large_list",
    ),
    pytest.param(
        pa.array([timedelta(1), None, timedelta(0), timedelta(2)], pa.duration("us")),
        id="duration",
    ),
    pytest.param(pa.array([1, None, 0, 2], pa.time64("us")), id="time64_us"),
    pytest.param(
        pa.array([Decimal(1), None, Decimal(0), Decimal(2)], pa.decimal256(40, 0)),
        id="decimal256",
    ),
    pytest.param(
        _tensor_array([[1.0, 2.0], None, [0.0, 0.0], [3.0, 4.0]]), id="tensor"
    ),
]


@pytest.mark.parametrize("column", _PLACEHOLDER_COLUMNS)
@pytest.mark.parametrize(
    "expr",
    [
        pytest.param(pc.field("col").is_null(), id="is_null"),
        pytest.param(pc.field("col").is_valid(), id="is_valid"),
        pytest.param(
            ~pc.field("col").is_null() & (pc.field("id") > 0), id="two_columns"
        ),
        pytest.param(pc.field("s", "col").is_null(), id="struct_field"),
        pytest.param(pc.field("id") > 1, id="other_column"),
    ],
)
@pytest.mark.parametrize("list_of_struct", [False, True])
def test_pyarrow_null_check_on_unsupported_substrait_type(
    tmp_path, column, expr, list_of_struct
):
    """A null check does not read the values, so it works on columns whose type
    cannot round-trip through substrait, such as embeddings and Polars lists."""
    table = pa.table(
        {
            "col": column,
            "s": pa.StructArray.from_arrays([column, pa.array(range(4))], ["col", "n"]),
            "id": range(4),
        }
    )
    if list_of_struct:
        # Lance matches the bound types with the stored ones when PyArrow leaves
        # out names, as it does below a list.
        table = table.append_column("items", pa.array([[{"x": 1}], [], None, [None]]))
    ds = lance.write_dataset(table, tmp_path, max_rows_per_file=2)

    expected = table.filter(expr)["id"].to_pylist()
    assert 0 < len(expected) < 4
    assert ds.to_table(filter=expr)["id"].to_pylist() == expected
    assert ds.count_rows(filter=expr) == len(expected)
    ds.delete(expr)
    kept = [i for i in range(4) if i not in expected]
    assert ds.to_table()["id"].to_pylist() == kept


@pytest.mark.parametrize("column", _PLACEHOLDER_COLUMNS)
def test_pyarrow_filter_rejects_unsupported_substrait_type(tmp_path, column):
    """Only the nulls of these columns can be checked. Filters that Lance would
    evaluate differently from PyArrow are rejected with the null check too."""
    table = pa.table({"col": column, "other": column, "score": [float("nan")] * 4})
    ds = lance.write_dataset(table, tmp_path)
    col = pc.field("col")
    for expr in [
        col == column[0],
        col != pc.field("other"),
        col.is_valid() & (pc.field("score") > 1.0),
        pc.if_else(pc.field("score") > 1.0, col, pc.field("other")).is_null(),
    ]:
        with pytest.raises((pa.ArrowInvalid, pa.ArrowNotImplementedError)):
            ds.delete(expr)
    assert ds.count_rows() == 4


_NS_FILTER_TIME = datetime(2024, 1, 2, 3, 4, 5, 678901)


@pytest.mark.parametrize("tz", [None, "UTC", "America/New_York"])
@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize(
    "make_expr",
    [
        pytest.param(lambda ts, t: ts == t, id="eq"),
        pytest.param(lambda ts, t: ts != t, id="ne"),
        pytest.param(lambda ts, t: ts < t, id="lt"),
        pytest.param(lambda ts, t: ts <= t, id="le"),
        pytest.param(lambda ts, t: ts > t, id="gt"),
        pytest.param(lambda ts, t: ts >= t, id="ge"),
        pytest.param(lambda ts, t: ~(ts >= t), id="not"),
        pytest.param(lambda ts, t: ts >= t.replace(microsecond=0), id="seconds"),
        pytest.param(lambda ts, t: (ts > t) & (pc.field("id") < 5), id="two_columns"),
        pytest.param(lambda ts, t: ts > pd.Timestamp(t).as_unit("ns"), id="pandas_ns"),
        pytest.param(
            lambda ts, t: (
                ts > pa.scalar(t).cast(pa.timestamp("ns", t.tzinfo and str(t.tzinfo)))
            ),
            id="arrow_ns",
        ),
        pytest.param(lambda ts, t: pc.field("s", "ts") <= t, id="struct_field"),
    ],
)
def test_pyarrow_filter_on_nanosecond_timestamp(tmp_path: Path, make_expr, indexed, tz):
    """PyArrow cannot write nanosecond literals to Substrait. The PyArrow table
    filter is the expected result."""
    time = (
        _NS_FILTER_TIME if tz is None else _NS_FILTER_TIME.replace(tzinfo=ZoneInfo(tz))
    )
    base = pa.scalar(time).cast(pa.timestamp("ns", tz)).value
    # Neighbors less than a microsecond away must not compare as equal.
    values = [None, base - 1000, base - 1, base, base + 1, base + 999, base + 1000, -1]
    ts = pa.array(values, pa.timestamp("ns", tz))
    table = pa.table(
        {
            "id": range(len(values)),
            "ts": ts,
            "s": pa.StructArray.from_arrays([ts], ["ts"]),
        }
    )
    ds = lance.write_dataset(table, tmp_path, max_rows_per_file=5)
    if indexed:
        ds.create_scalar_index("ts", "BTREE")

    expr = make_expr(pc.field("ts"), time)
    expected = table.filter(expr)["id"].to_pylist()
    assert 0 < len(expected) < len(values)
    assert sorted(ds.to_table(filter=expr)["id"].to_pylist()) == expected
    assert ds.count_rows(filter=expr) == len(expected)

    ds.delete(expr)
    kept = [i for i in range(len(values)) if i not in expected]
    assert sorted(ds.to_table()["id"].to_pylist()) == kept


@pytest.mark.parametrize(
    "expr",
    [
        pytest.param(
            pc.field("meta", "name") == "b",
            id="large_string",
            marks=requires_pyarrow_16,
        ),
        pytest.param(
            pc.field("meta", "count") > 1, id="uint32", marks=requires_pyarrow_16
        ),
        pytest.param(
            pc.field("meta", "day") > pa.scalar(date(2024, 1, 1), pa.date64()),
            id="date64",
            marks=requires_pyarrow_16,
        ),
        pytest.param(
            pc.field("meta", "inner", "key") == pa.scalar(b"y", pa.large_binary()),
            id="nested_large_binary",
            marks=requires_pyarrow_16,
        ),
        pytest.param(pc.field("meta", "id") == 2, id="int64_beside_large_string"),
        pytest.param(
            pc.field("meta", "inner", "level") > 1,
            id="nested_int32_beside_large_binary",
        ),
        pytest.param(pc.field("meta").is_null(), id="struct_is_null"),
        pytest.param(
            pc.field("tags").is_valid(),
            id="list_of_large_string",
            marks=requires_pyarrow_16,
        ),
    ],
)
def test_pyarrow_filter_on_struct_fields(tmp_path: Path, expr):
    """Filters can name any struct field Lance can decode, even when other
    fields of the struct cannot be written to Substrait. PyArrow writes
    large_string, unsigned and date64 values as user-defined types, which Lance
    decodes inside structs and lists too. Polars writes every string, including
    struct fields, as large_string, and lists as large_list."""
    meta_type = pa.struct(
        [
            ("embedding", pa.list_(pa.float32(), 2)),
            ("notes", pa.large_list(pa.large_string())),
            ("id", pa.int64()),
            ("name", pa.large_string()),
            ("count", pa.uint32()),
            ("day", pa.date64()),
            (
                "inner",
                pa.struct(
                    [
                        ("wait", pa.duration("s")),
                        ("key", pa.large_binary()),
                        ("level", pa.int32()),
                    ]
                ),
            ),
        ]
    )

    def meta(name, count, day, key):
        return {
            "embedding": [0.5, 1.5],
            "notes": [name],
            "id": count,
            "name": name,
            "count": count,
            "day": date(2024, 1, day),
            "inner": {"wait": timedelta(seconds=count), "key": key, "level": count},
        }

    table = pa.table(
        {
            "id": range(4),
            "meta": pa.array(
                [
                    meta("a", 1, 1, b"x"),
                    meta("b", 2, 2, b"y"),
                    None,
                    meta("b", 3, 3, b"y"),
                ],
                meta_type,
            ),
            "tags": pa.array([["x"], None, [], ["y"]], pa.list_(pa.large_string())),
        }
    )
    ds = lance.write_dataset(table, tmp_path, max_rows_per_file=2)

    expected = table.filter(expr)["id"].to_pylist()
    assert ds.to_table(filter=expr)["id"].to_pylist() == expected
    assert ds.count_rows(filter=expr) == len(expected)
    ds.delete(expr)
    kept = [i for i in range(4) if i not in expected]
    assert ds.to_table()["id"].to_pylist() == kept


@requires_pyarrow_16
def test_duckdb_filter_on_polars_struct_field(tmp_path: Path):
    duckdb = pytest.importorskip("duckdb")
    pl = pytest.importorskip("polars")
    meta = [{"src": "a", "tags": ["x"]}, {"src": "b", "tags": []}, {"src": "a"}]
    df = pl.DataFrame({"id": [1, 2, 3], "meta": meta})
    ds = lance.write_dataset(df, tmp_path)

    rows = duckdb.query("SELECT id FROM ds WHERE meta.src = 'a' ORDER BY id")
    assert rows.fetchall() == [(1,), (3,)]
    filtered = ds.to_table(filter=pc.field("meta", "src") == "a")
    assert filtered["id"].to_pylist() == [1, 3]


@pytest.mark.parametrize(
    "expr",
    [
        pytest.param(pc.field("u8") == 5, id="uint8"),
        pytest.param(pc.field("u8") < 300, id="uint8_out_of_range"),
        pytest.param(pc.field("u8") != -1, id="uint8_negative"),
        pytest.param(pc.field("u8").isin([1, 5]), id="uint8_isin"),
        pytest.param(~(pc.field("u16") >= 5), id="uint16_not"),
        pytest.param(pc.field("u32") > 5, id="uint32"),
        pytest.param(pc.field("u64") <= 5, id="uint64"),
        pytest.param(pc.field("i8") < 300, id="int8_out_of_range"),
        pytest.param(pc.field("f32") > 0.7, id="float32_gt"),
        pytest.param(pc.field("f32") >= 0.1, id="float32_ge"),
        pytest.param(pc.field("f32") == 0.7, id="float32_eq"),
        pytest.param(pc.field("fsb") == b"0005", id="fixed_size_binary"),
        pytest.param(pc.field("fsb") < b"00055", id="fixed_size_binary_longer"),
        pytest.param(pc.field("s", "i8") > 200, id="struct_int8"),
        pytest.param(
            (pc.field("u8") > 3) & (pc.field("fsb") != b"0007"), id="two_columns"
        ),
    ],
)
@pytest.mark.parametrize("indexed", [False, True])
def test_pyarrow_filter_with_wider_literal(tmp_path: Path, expr, indexed):
    """PyArrow casts the column in these comparisons, which its Substrait
    serializer rejects. The PyArrow dataset filter is the expected result."""
    values = [None, *range(10)]
    floats = [None, *(v / 10 for v in range(10))]
    table = pa.table(
        {
            "id": range(len(values)),
            "u8": pa.array(values, pa.uint8()),
            "u16": pa.array(values, pa.uint16()),
            "u32": pa.array(values, pa.uint32()),
            "u64": pa.array(values, pa.uint64()),
            "i8": pa.array(values, pa.int8()),
            "f32": pa.array(floats, pa.float32()),
            "fsb": pa.array(
                [None if v is None else b"%04d" % v for v in values], pa.binary(4)
            ),
            "s": pa.array([{"i8": v} for v in values], pa.struct([("i8", pa.int8())])),
            # Filters on the other columns must not depend on this one. PyArrow 14
            # and 15 cannot write its type, so there the float32 and isin cases fail.
            "tag": pa.array(["a"] * len(values)).dictionary_encode(),
        }
    )
    ds = lance.write_dataset(table, tmp_path, max_rows_per_file=6)
    if indexed:
        for column in ["u8", "u16", "u32", "u64", "i8", "f32", "fsb"]:
            ds.create_scalar_index(column, "BTREE")

    expected = table.filter(expr)["id"].to_pylist()
    assert sorted(ds.to_table(filter=expr)["id"].to_pylist()) == expected
    assert ds.count_rows(filter=expr) == len(expected)

    ds.delete(expr)
    kept = [i for i in range(len(values)) if i not in expected]
    assert sorted(ds.to_table()["id"].to_pylist()) == kept


@pytest.mark.parametrize(
    "expr",
    [
        pytest.param(pc.field("tag") == "b", id="string_eq"),
        pytest.param(pc.field("tag") != "b", id="string_ne"),
        pytest.param(~(pc.field("tag") < "c"), id="string_not_lt"),
        pytest.param((pc.field("tag") == "b").is_null(), id="string_is_null"),
        pytest.param(pc.field("name") != "b", id="large_string"),
        pytest.param(pc.field("code") > 10, id="int16_values"),
        pytest.param(pc.field("raw") == b"b", id="binary"),
        pytest.param(pc.field("large_raw") > b"a", id="large_binary"),
        pytest.param(pc.field("s", "tag") == "a", id="struct_field"),
        pytest.param(
            (pc.field("tag") == "a") | (pc.field("code") == 30), id="two_columns"
        ),
        pytest.param(
            (pc.field("tag") == "a") & pc.field("score").is_valid(),
            id="float_is_valid",
        ),
    ],
)
@pytest.mark.parametrize("indexed", [False, True])
def test_pyarrow_filter_on_dictionary_column(tmp_path: Path, expr, indexed):
    """PyArrow casts a dictionary column to compare it with a literal, which
    its Substrait serializer rejects. The PyArrow table filter is the expected
    result."""
    tags = [None, "a", "b", "c", "a", "b"]
    codes = [None, 10, 20, 30, 10, 20]
    raw = [None if v is None else v.encode() for v in tags]
    tag_type = pa.dictionary(pa.int32(), pa.string())
    table = pa.table(
        {
            "id": range(len(tags)),
            "tag": pa.array(tags, tag_type),
            # pandas stores a categorical column of strings as this type
            "name": pa.array(tags, pa.large_string())
            .dictionary_encode()
            .cast(pa.dictionary(pa.int8(), pa.large_string())),
            "code": pa.array(codes, pa.int16()).dictionary_encode(),
            "raw": pa.array(raw, pa.binary()).dictionary_encode(),
            "large_raw": pa.array(raw, pa.large_binary()).dictionary_encode(),
            "s": pa.array([{"tag": v} for v in tags], pa.struct([("tag", tag_type)])),
            "score": [None, float("nan"), 1.0, 2.0, None, 3.0],
            # PyArrow leaves out the names below a list, so Lance has to match the
            # bound types with the stored ones to complete them.
            "items": pa.array([[{"x": 1}]] * len(tags)),
        }
    )
    ds = lance.write_dataset(table, tmp_path, max_rows_per_file=4)
    if indexed:
        ds.create_scalar_index("tag", "BITMAP")
        ds.create_scalar_index("name", "BITMAP")
        ds.create_scalar_index("code", "BTREE")

    expected = table.filter(expr)["id"].to_pylist()
    assert 0 < len(expected) < table.num_rows
    assert sorted(ds.to_table(filter=expr)["id"].to_pylist()) == expected
    assert ds.count_rows(filter=expr) == len(expected)

    ds.delete(expr)
    kept = [i for i in range(len(tags)) if i not in expected]
    assert sorted(ds.to_table()["id"].to_pylist()) == kept


@pytest.mark.parametrize(
    "values, expr",
    [
        pytest.param(
            pa.array([0.5, 0.7, None], pa.float32()),
            pc.field("d").isin([0.7]),
            id="float32_isin",
        ),
        pytest.param(
            pa.array([-0.0, 0.0, None], pa.float64()),
            pc.field("d") == 0.0,
            id="float64_signed_zero",
        ),
        pytest.param(
            pa.array([True, False, None]),
            pc.field("d") == pc.scalar(True),
            id="bool",
        ),
    ],
)
def test_pyarrow_filter_rejects_other_dictionaries(tmp_path: Path, values, expr):
    """Lance cannot plan a comparison on a dictionary of booleans, and floats
    would need their own checks for NaN and signed zero. These filters are
    still rejected."""
    table = pa.table({"id": range(3), "d": values.dictionary_encode()})
    ds = lance.write_dataset(table, tmp_path)
    with pytest.raises(pa.ArrowInvalid, match="unsafe casts"):
        ds.to_table(filter=expr)


@pytest.mark.parametrize(
    "expr",
    [
        pytest.param(pc.field("tag").isin(["a"]), id="isin"),
        pytest.param(pc.field("tag").isin(["a"]).is_null(), id="isin_is_null"),
        pytest.param(pc.field("code").isin([float(2**53)]), id="float_isin"),
        pytest.param(pc.if_else(pc.field("tag") == "a", False, True), id="if_else"),
        pytest.param(
            (pc.field("tag") == "b") | ~pc.field("code").isin([0]), id="nested_isin"
        ),
        pytest.param(
            pc.struct_field(
                pc.if_else(pc.field("tag") == "a", pc.field("s"), pc.field("s")), "tag"
            )
            == "a",
            id="field_of_if_else",
        ),
    ],
)
def test_pyarrow_filter_rejects_dictionary_isin_and_if_else(tmp_path: Path, expr):
    """Lance evaluates `isin` with a float list on large integers, and `if_else`
    with a null condition, differently from PyArrow. On a dictionary column both
    are rejected, so that `delete` cannot remove rows that PyArrow leaves out."""
    struct_type = pa.struct([("tag", pa.dictionary(pa.int32(), pa.string()))])
    table = pa.table(
        {
            "id": range(3),
            "tag": pa.array(["a", None, "b"]).dictionary_encode(),
            "code": pa.array([2**53, 2**53 + 1, None], pa.int64()).dictionary_encode(),
            "s": pa.array([{"tag": v} for v in ["a", None, "b"]], struct_type),
        }
    )
    ds = lance.write_dataset(table, tmp_path)
    with pytest.raises(pa.ArrowInvalid, match="unsafe casts"):
        ds.delete(expr)
    assert ds.count_rows() == 3


@pytest.mark.parametrize(
    "expr",
    [
        pytest.param(pc.field("score") > 1.0, id="float64"),
        pytest.param(pc.field("small") >= pc.field("small"), id="float32"),
        pytest.param(~(pc.field("s", "score") <= 1.0), id="struct_field"),
        pytest.param(pc.scalar(float("nan")) > 1.0, id="literal"),
        pytest.param(
            pc.struct_field(pc.scalar(pa.scalar({"x": float("nan")})), "x")
            > pc.struct_field(pc.scalar(pa.scalar({"x": 1.0})), "x"),
            id="struct_literal",
        ),
    ],
)
def test_pyarrow_filter_rejects_dictionary_with_float(tmp_path: Path, expr):
    """Lance orders NaN above every number, so `score > 1.0` selects it, while
    PyArrow leaves it out. Next to a comparison on a dictionary column, a float
    is rejected, so that `delete` cannot remove rows that PyArrow leaves out."""
    scores = [float("nan"), 2.0, None]
    table = pa.table(
        {
            "tag": pa.array(["a", "a", "b"]).dictionary_encode(),
            "score": pa.array(scores, pa.float64()),
            "small": pa.array(scores, pa.float32()),
            "s": [{"score": v} for v in scores],
        }
    )
    ds = lance.write_dataset(table, tmp_path)
    with pytest.raises(pa.ArrowInvalid, match="unsafe casts"):
        ds.delete((pc.field("tag") == "a") & expr)
    assert ds.count_rows() == 3


def test_duckdb_filter_on_nanosecond_timestamp(tmp_path: Path):
    duckdb = pytest.importorskip("duckdb")

    times = [datetime(2024, 1, 1), datetime(2024, 1, 2), None]
    table = pa.table({"id": [1, 2, 3], "ts": pa.array(times).cast(pa.timestamp("ns"))})
    ds = lance.write_dataset(table, tmp_path)  # noqa: F841
    query = "SELECT id FROM ds WHERE ts >= '2024-01-02'"
    assert duckdb.sql(query).fetchall() == [(2,)]


_DATE_FILTER_TIME = datetime(2024, 6, 15, 12, 30)


@pytest.mark.parametrize("type_", [pa.date32(), pa.date64()], ids=str)
@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize(
    "make_expr",
    [
        pytest.param(lambda col: col > _DATE_FILTER_TIME, id="gt"),
        pytest.param(lambda col: col <= _DATE_FILTER_TIME, id="le"),
        pytest.param(lambda col: col == datetime(2024, 6, 15), id="eq_midnight"),
        pytest.param(lambda col: ~(col > pd.Timestamp("1969-12-31 12:00")), id="not"),
        pytest.param(lambda col: col == pc.field("ts"), id="timestamp_column"),
        pytest.param(lambda col: pc.field("s", "col") > _DATE_FILTER_TIME, id="struct"),
        pytest.param(
            lambda col: (col < _DATE_FILTER_TIME) & (pc.field("cat") == "a"),
            id="with_dictionary",
        ),
    ],
)
def test_pyarrow_filter_on_date_with_datetime(
    tmp_path: Path, make_expr, indexed, type_
):
    """PyArrow casts a date column to compare it with a datetime, and its
    Substrait serializer rejects that cast. The PyArrow table filter is the
    expected result."""
    days = [None, date(1969, 12, 31), date(2024, 6, 14), date(2024, 6, 15)]
    col = pa.array([*days, date(2024, 6, 16)], type_)
    times = [None, *(datetime(2024, 6, day, day % 2) for day in (13, 14, 15, 16))]
    table = pa.table(
        {
            "id": range(5),
            "col": col,
            "ts": pa.array(times, pa.timestamp("us")),
            "s": pa.StructArray.from_arrays([col], ["col"]),
            "cat": pa.array(["a", "a", "a", "b", "b"]).dictionary_encode(),
        }
    )
    ds = lance.write_dataset(table, tmp_path, max_rows_per_file=3)
    if indexed:
        ds.create_scalar_index("col", "BTREE")

    expr = make_expr(pc.field("col"))
    expected = table.filter(expr)["id"].to_pylist()
    assert 0 < len(expected) < 4
    assert sorted(ds.to_table(filter=expr)["id"].to_pylist()) == expected
    assert ds.count_rows(filter=expr) == len(expected)

    ds.delete(expr)
    kept = [i for i in range(5) if i not in expected]
    assert sorted(ds.to_table()["id"].to_pylist()) == kept


@pytest.mark.parametrize("type_", [pa.date32(), pa.date64()], ids=str)
@pytest.mark.parametrize(
    "make_expr",
    [
        # Lance and PyArrow select different rows for the first three.
        pytest.param(lambda late: pc.if_else(late, False, True), id="if_else"),
        pytest.param(
            lambda late: late & (pc.field("score") > pc.field("limit")), id="nan"
        ),
        pytest.param(lambda late: late & pc.field("id").isin([1.0]), id="float_isin"),
        # Lance compares a date with a timestamp in nanoseconds.
        pytest.param(
            lambda late: pc.field("col") > datetime(1600, 1, 1, 12), id="out_of_range"
        ),
    ],
)
def test_pyarrow_filter_on_date_with_datetime_rejects(tmp_path: Path, make_expr, type_):
    table = pa.table(
        {
            "id": range(3),
            "col": pa.array([None, date(2024, 6, 14), date(2024, 6, 16)], type_),
            "score": [1.0, 1.0, float("nan")],
            "limit": [0.5, 0.5, 0.5],
        }
    )
    ds = lance.write_dataset(table, tmp_path)
    expr = make_expr(pc.field("col") > _DATE_FILTER_TIME)
    with pytest.raises((ValueError, OSError)):
        ds.to_table(filter=expr)
    with pytest.raises((ValueError, OSError)):
        ds.delete(expr)
    assert ds.count_rows() == 3


def test_polars_filter_on_date64(tmp_path: Path):
    """Polars reads date64 as a datetime, and compares it with one."""
    pl = pytest.importorskip("polars")

    days = [date(2024, 6, 14), date(2024, 6, 15), date(2024, 6, 16), None]
    table = pa.table({"id": range(4), "day": pa.array(days, pa.date64())})
    ds = lance.write_dataset(table, tmp_path)
    frame = pl.scan_pyarrow_dataset(ds).filter(pl.col("day") > date(2024, 6, 15))
    assert frame.collect()["id"].to_list() == [2]


def test_pyarrow_filter_rejects_sub_microsecond_literal(tmp_path: Path):
    """A literal that microseconds cannot hold must fail, not be rounded."""
    table = pa.table({"ts": pa.array([0, 1, 2], pa.timestamp("ns"))})
    ds = lance.write_dataset(table, tmp_path)
    with pytest.raises(pa.ArrowNotImplementedError):
        ds.to_table(filter=pc.field("ts") >= pa.scalar(1, pa.timestamp("ns")))


@pytest.mark.parametrize(
    "expr",
    [
        # Rows 0 and 1 match in float32 arithmetic, but only row 1 in float64.
        pytest.param(
            (pc.field("f") + pa.scalar(0.1, pa.float32())) > 0.70000004, id="float32"
        ),
        pytest.param(
            (pc.field("u") == 5) & (pc.field("f") * pc.field("f") > 0.5), id="nested"
        ),
    ],
)
def test_pyarrow_filter_rejects_widened_arithmetic(tmp_path: Path, expr):
    """Binding the columns as wider types would change the arithmetic, so the
    expression is rejected instead of selecting or deleting other rows."""
    table = pa.table(
        {
            "id": [0, 1, 2],
            "f": pa.array([0.6, 0.7, None], pa.float32()),
            "u": pa.array([5, 5, 5], pa.uint8()),
        }
    )
    ds = lance.write_dataset(table, tmp_path)
    with pytest.raises(pa.ArrowInvalid):
        ds.to_table(filter=expr)
    with pytest.raises(pa.ArrowInvalid):
        ds.delete(~expr)
    assert ds.count_rows() == 3


def _ns_table_with_other_columns():
    values = [None, *range(8)]
    base = pa.scalar(_NS_FILTER_TIME).cast(pa.timestamp("ns")).value
    return pa.table(
        {
            "id": range(len(values)),
            "ts": pa.array(
                [None if v is None else base + (v - 2) * 500 for v in values],
                pa.timestamp("ns"),
            ),
            "u8": pa.array(values, pa.uint8()),
            "f": pa.array(
                [None if v is None else v / 10 for v in values], pa.float32()
            ),
        }
    )


@pytest.mark.parametrize(
    "make_expr",
    [
        pytest.param(
            lambda t: (pc.field("ts") > t) & (pc.field("u8") != 6), id="wider_literal"
        ),
        pytest.param(
            lambda t: (pc.field("ts") > t) | (pc.field("id") + 1 < 3), id="arithmetic"
        ),
    ],
)
def test_pyarrow_filter_on_nanosecond_timestamp_with_other_columns(
    tmp_path: Path, make_expr
):
    """A nanosecond timestamp comparison next to a wider literal, or next to
    arithmetic that needs no wider binding. The PyArrow table filter is the
    expected result."""
    table = _ns_table_with_other_columns()
    ds = lance.write_dataset(table, tmp_path)
    expr = make_expr(_NS_FILTER_TIME)
    expected = table.filter(expr)["id"].to_pylist()
    assert 0 < len(expected) < table.num_rows
    assert sorted(ds.to_table(filter=expr)["id"].to_pylist()) == expected
    assert ds.count_rows(filter=expr) == len(expected)


def test_pyarrow_filter_rejects_widened_arithmetic_with_nanosecond_timestamp(
    tmp_path: Path,
):
    """Binding the timestamp in microseconds must not let arithmetic on a
    widened column through."""
    ds = lance.write_dataset(_ns_table_with_other_columns(), tmp_path)
    expr = (
        (pc.field("ts") > _NS_FILTER_TIME)
        & (pc.field("u8") == 5)
        & (pc.field("f") * pc.field("f") > 0.5)
    )
    with pytest.raises((pa.ArrowInvalid, pa.ArrowNotImplementedError)):
        ds.to_table(filter=expr)
    with pytest.raises((pa.ArrowInvalid, pa.ArrowNotImplementedError)):
        ds.delete(~expr)
    assert ds.count_rows() == 9


def test_duckdb_fixed_size_binary_filter(tmp_path: Path):
    duckdb = pytest.importorskip("duckdb")

    table = pa.table(
        {"id": [1, 2, 3], "key": pa.array([b"aa", b"bb", None], pa.binary(2))}
    )
    ds = lance.write_dataset(table, tmp_path)  # noqa: F841
    assert duckdb.sql("SELECT id FROM ds WHERE key = 'bb'::BLOB").fetchall() == [(2,)]


@pytest.mark.skip(
    reason="requires a release build; see "
    "https://github.com/lance-format/lance/pull/4190"
)
def test_filter_depth_limit():
    column_name = "a_very_long_column_name"
    ds = lance.write_dataset(pa.table({column_name: [1, 2]}), "memory://")
    ds.create_scalar_index(column_name, "BTREE")

    filter = " AND ".join([f"{column_name} = {i}" for i in range(500)])
    ds.to_table(filter=filter)
    with pytest.raises(ValueError, match="the filter expression is too long"):
        filter = " AND ".join([f"{column_name} = {i}" for i in range(501)])
        ds.to_table(filter=filter)


@pytest.mark.parametrize(
    "predicate,expected",
    [
        ("double_y > 10", [12]),
        ("y * 2 > 10", [12]),
        ("y > 1 AND double_y > 10", [12]),
        ("y > 100 OR double_y > 10", [12]),
        ("NOT (double_y <= 10)", [12]),
        ("double_y < 5", [2]),
        ("abs(double_y) > 10", [12]),
        ("abs(double_y) + 1 > 11", [12]),
    ],
)
def test_filter_on_derived_projection_column(tmp_path: Path, predicate, expected):
    ds = lance.write_dataset(pa.table({"y": [1, 5, 6]}), tmp_path)
    result = ds.to_table(columns={"double_y": "y * 2"}, filter=predicate)
    assert result["double_y"].to_pylist() == expected


def test_filter_on_derived_column_with_nulls(tmp_path: Path):
    ds = lance.write_dataset(
        pa.table({"y": pa.array([1, None, 5, 6, None, 7], type=pa.int32())}),
        tmp_path,
    )
    result = ds.to_table(columns={"double_y": "y * 2"}, filter="double_y > 10")
    assert result["double_y"].to_pylist() == [12, 14]


def test_filter_on_decimal_derived_alias(tmp_path: Path):
    ds = lance.write_dataset(
        pa.table(
            {
                "price": pa.array(
                    [Decimal("10.55"), Decimal("20.00")], type=pa.decimal128(15, 2)
                )
            }
        ),
        tmp_path,
    )
    result = ds.to_table(columns={"p": "price"}, filter="p = 10.55")
    assert result["p"].to_pylist() == [Decimal("10.55")]


@pytest.mark.parametrize(
    "predicate,expected",
    [
        ("_rowoffset > 2", [40, 50]),
        ("_rowoffset < 2", [10, 20]),
        ("_rowoffset <> 2", [10, 20, 40, 50]),
        ("_rowoffset NOT IN (0, 1, 2)", [40, 50]),
        ("x > 20 AND _rowoffset > 2", [40, 50]),
        ("x < 20 OR _rowoffset > 3", [10, 50]),
        ("NOT (_rowoffset <= 2)", [40, 50]),
        ("_rowoffset IN (1, 3)", [20, 40]),
        ("x > 20 AND _rowoffset IN (1, 3)", [40]),
        ("_rowoffset IN (1, 3) AND _rowoffset > 2", [40]),
        ("_rowoffset > 2 AND _rowoffset IN (3, 4)", [40, 50]),
    ],
)
def test_filter_on_row_offset(tmp_path: Path, predicate, expected):
    ds = lance.write_dataset(pa.table({"x": [10, 20, 30, 40, 50]}), tmp_path)
    assert ds.to_table(filter=predicate)["x"].to_pylist() == expected


def test_row_offset_filter_keeps_global_numbering(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"x": [10, 20, 30, 40, 50]}), tmp_path)
    result = ds.to_table(
        columns={"o": "_rowoffset"}, filter="x > 20 AND _rowoffset > 2"
    )
    assert result["o"].to_pylist() == [3, 4]


def test_row_offset_filter_with_deletions(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"x": [10, 20, 30, 40, 50, 60]}), tmp_path)
    ds.delete("x = 20")
    assert ds.to_table(filter="_rowoffset > 2")["x"].to_pylist() == [50, 60]


@pytest.mark.parametrize(
    "predicate,limit,offset,expected",
    [
        ("_rowoffset > 2", 2, None, [40, 50]),
        ("_rowoffset > 1", 2, 1, [40, 50]),
        ("x > 20 AND _rowoffset > 2", 1, None, [40]),
        ("_rowoffset > 2", 1, 1, [50]),
    ],
)
def test_row_offset_filter_applies_limit_after_filter(
    tmp_path: Path, predicate, limit, offset, expected
):
    ds = lance.write_dataset(pa.table({"x": [10, 20, 30, 40, 50]}), tmp_path)
    result = ds.to_table(filter=predicate, limit=limit, offset=offset)
    assert result["x"].to_pylist() == expected


def _long_filter_dataset(path):
    rows = [{"a": i, "b": i % 3 == 0, "s": {"x": i}} for i in range(60)]
    rows += [{"a": None, "b": None, "s": None}, {"a": 1, "b": None, "s": {"x": None}}]
    return lance.write_dataset(pa.Table.from_pylist(rows), path)


@pytest.mark.parametrize("length", [18, 200])
@pytest.mark.parametrize(
    ("combine", "compare"),
    [
        pytest.param(lambda x, y: x | y, "__eq__", id="or"),
        pytest.param(lambda x, y: y | x, "__eq__", id="or_right"),
        pytest.param(lambda x, y: x & y, "__ne__", id="and"),
    ],
)
def test_long_and_or_filter(tmp_path, combine, compare, length):
    """PyArrow writes twice as many bytes for every level of nested calls."""
    ds = _long_filter_dataset(tmp_path)
    column = pc.field("a")
    # Pad the filter with values that no row has.
    values = [*range(0, 30, 2), *range(1000, 1000 + length - 15)]
    expr = reduce(combine, [getattr(column, compare)(value) for value in values])
    assert len(_serialize_expression(expr, ds.schema)) < 10_000_000

    expected = ds.to_table().filter(expr)
    assert ds.to_table(filter=expr) == expected
    ds.delete(expr)
    assert ds.count_rows() == 62 - expected.num_rows


def test_long_filter_with_mixed_operators(tmp_path):
    ds = _long_filter_dataset(tmp_path)
    a, b, x = pc.field("a"), pc.field("b"), pc.field("s", "x")
    pairs = reduce(lambda p, q: p | q, [(a == i) & (x < i + i % 2) for i in range(30)])
    differs = reduce(lambda p, q: p & q, [x != i for i in range(0, 60, 7)])
    for expr in [
        pairs,
        pairs & b,
        ~pairs,
        differs | ~b,
        (pairs | a.isin([50, 51])) & differs & b.is_valid(),
        pairs | pa.scalar(None, pa.bool_()),
    ]:
        assert ds.to_table(filter=expr) == ds.to_table().filter(expr), expr


@pytest.mark.parametrize("nested_first", [False, True])
def test_balance_and_or_with_nested_operands(nested_first):
    """An operand that is nested itself has to stay near the top of its chain."""
    from pyarrow.substrait import serialize_expressions

    fields = [pc.field(f"x{i}") for i in range(45)]
    schema = pa.schema([(f"x{i}", pa.bool_()) for i in range(45)])

    def group(operands, combine):
        if len(operands) == 1:
            return operands[0]
        middle = len(operands) // 2
        return combine(
            group(operands[:middle], combine), group(operands[middle:], combine)
        )

    # Every level combines a balanced group of 8 conditions with the levels before.
    nested = fields[0]
    for i, combine in enumerate([or_, and_, or_, and_]):
        balanced = group(fields[8 * i + 1 : 8 * i + 9], combine)
        nested = (
            combine(nested, balanced) if nested_first else combine(balanced, nested)
        )
    size = len(serialize_expressions([nested], ["my_filter"], schema))
    assert len(_serialize_expression(nested, schema)) == size

    longer = reduce(or_, fields[33:], nested)
    assert len(_serialize_expression(longer, schema)) < 5 * size


@pytest.mark.parametrize(
    "change",
    [
        lambda tokens: [(b"end", b"or_kleene"), *tokens],
        lambda tokens: [(b"version", b"2"), *tokens],
        lambda tokens: tokens[:-1],
        lambda tokens: [(k, v + b";x" if k == b"call" else v) for k, v in tokens],
    ],
    ids=["unreadable", "more_tokens", "fewer_tokens", "other_calls"],
)
def test_balance_and_or_with_unknown_pickle_layout(monkeypatch, change):
    """The pickled form is private to PyArrow, so another version may change it."""
    chain = reduce(or_, [pc.field("a") == i for i in range(20)])
    assert balance_and_or(chain) is not chain
    monkeypatch.setattr(
        expression, "_metadata_items", lambda schema: change(_metadata_items(schema))
    )
    assert balance_and_or(chain) is chain


def test_balance_and_or_keeps_other_filters():
    a, b = pc.field("a"), pc.field("b")
    chain = [a == i for i in range(8)]
    # PyArrow converts the arguments of `if_else` once, and of `&` and `|` twice.
    conditions = nested = b
    for i in range(8):
        conditions = pc.if_else(a == i, conditions, b)
        nested = (nested & b) | b
    for expr in [
        a.is_null(),
        reduce(lambda x, y: x | y, chain),
        # Converting these values more often takes more time than the levels save.
        reduce(lambda x, y: x | y, [*chain, a == 8, a.isin(pa.array(range(100_000)))]),
        reduce(lambda x, y: x | y, [*[conditions] * 8, nested & b]),
        # Such a filter cannot be pickled.
        reduce(lambda x, y: x | y, [pc.field(0) == i for i in range(12)]),
        # The `|` operator gives neither of these calls.
        pc.Expression._call("or_kleene", chain + chain),
        pc.Expression._call("or_kleene", chain[:2], pc.NullOptions()),
        pc.Expression._call("and_kleene", []),
    ]:
        assert balance_and_or(expr) is expr
    for conditions in (
        [*chain, *(a == i for i in range(8, 12))],
        [a.isin(range(i, i + 200)) for i in range(12)],
        [pc.field("s") == str(i) * 1000 for i in range(12)],
    ):
        long_chain = reduce(lambda x, y: x | y, conditions)
        balanced = balance_and_or(long_chain)
        assert str(balanced).count("(") == str(long_chain).count("(")
        assert not balanced.equals(long_chain)
