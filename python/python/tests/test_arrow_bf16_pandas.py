# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Comparisons of pandas columns of ``lance.bfloat16``."""

import operator
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from lance.arrow import BFloat16, bfloat16_array


@pytest.mark.parametrize(
    "op",
    [operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge],
)
def test_bf16_pandas_comparisons(op, monkeypatch):
    """Compares like a float32 column, also without ml_dtypes."""
    monkeypatch.setitem(sys.modules, "ml_dtypes", None)
    values = [1.0, 2.5, None, float("nan"), -0.0, float("inf")]
    others = [1.0, 3.0, 1.0, None, 0.0, float("nan")]

    def bf16_series(items):
        chunks = [bfloat16_array(items[:2]), bfloat16_array(items[2:])]
        return pa.chunked_array(chunks).to_pandas()

    left, right = bf16_series(values), bf16_series(others)
    expected_left = pd.Series(values, dtype="float32")
    expected_right = pd.Series(others, dtype="float32")

    for other in [
        1,
        2.5,
        np.float64(2.5),
        float("nan"),
        None,
        pd.NA,
        {1.0, 2.5},
        expected_right.astype("Float64"),
        expected_right.astype("float32[pyarrow]"),
        pa.array(others, pa.float32()),
        np.ones((6, 1), dtype=object),
        pd.Categorical(others),
        [1.0],
    ]:
        assert_same_result(op, (left, other), (expected_left, other))
        assert_same_result(op, (other, left), (other, expected_left))

    for scalar in [BFloat16(2.5), np.array(BFloat16(2.5), dtype=object)]:
        assert_same_result(op, (left, scalar), (expected_left, 2.5))
    expected = (expected_left, expected_right.to_numpy())
    items = right.tolist()
    for other in [right, right.array, right.array.data, items, tuple(items)]:
        assert_same_result(op, (left, other), expected)
    assert_same_result(op, (expected_left, right), expected)


def assert_same_result(op, operands, expected_operands):
    try:
        expected = op(*expected_operands)
    except (TypeError, ValueError) as error:
        with pytest.raises(type(error)):
            op(*operands)
    else:
        pd.testing.assert_series_equal(op(*operands), expected)


def test_bf16_pandas_compares_ml_dtypes():
    ml_dtypes = pytest.importorskip("ml_dtypes")
    series = bfloat16_array([1.0, 2.5, None]).to_pandas()
    values = np.array([1.0, 2.0, 3.0], dtype=ml_dtypes.bfloat16)
    assert (series == values).tolist() == [True, False, False]
    assert (series > values).tolist() == [False, True, False]
    assert (series == ml_dtypes.bfloat16(2.5)).tolist() == [False, True, False]


def test_bf16_pandas_filter_and_equals():
    series = bfloat16_array([1.1, None, 3.4, float("nan")]).to_pandas()
    assert series[series == 1.1].tolist() == [BFloat16(1.1)]
    assert series[series > 2].tolist() == [BFloat16(3.4)]
    assert (series == "a").tolist() == [False] * 4
    mask = series > 0
    mask[0] = False
    assert mask.tolist() == [False, False, True, False]
    with pytest.raises(TypeError):
        series < "a"

    # Like in other columns, NaN equals NaN at the same position here.
    assert series.equals(series.copy())
    assert series.to_frame().equals(series.to_frame())
    assert not series.equals(bfloat16_array([1.1, None, 3.4, None]).to_pandas())
    assert not series.equals(bfloat16_array([1.1, None, 3.5, np.nan]).to_pandas())
    assert not series.equals(series[:3])
    assert not series.equals(series.astype("float32"))
