# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import io
import math
import os
import pickle
import re
import sys
from array import array as buffer_array
from pathlib import Path

import lance
import lance.arrow
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from lance.arrow import (
    BFloat16,
    BFloat16Array,
    BFloat16Type,
    EncodedImageType,
    FixedShapeImageTensorArray,
    FixedShapeImageTensorType,
    ImageArray,
    ImageURIArray,
    PandasBFloat16Array,
    Statistics,
    StatisticsAccumulator,
    bfloat16_array,
)
from lance.file import LanceFileReader
from ml_dtypes import bfloat16


def test_bf16_value():
    val = BFloat16(1.124565)
    assert val == BFloat16(1.124565)
    assert str(val) == "1.125"
    assert float(val) == val.as_float() == 1.125

    should_be_true = [
        BFloat16(1.1) > BFloat16(1.0),
        BFloat16(1.1) >= BFloat16(1.0),
        BFloat16(1.1) != BFloat16(1.0),
        BFloat16(1.0) < BFloat16(1.1),
        BFloat16(1.0) <= BFloat16(1.1),
    ]
    assert all(comparison for comparison in should_be_true)

    should_be_false = [
        BFloat16(1.1) < BFloat16(1.0),
        BFloat16(1.1) <= BFloat16(1.0),
        BFloat16(1.1) == BFloat16(1.0),
        BFloat16(1.0) >= BFloat16(1.1),
        BFloat16(1.0) >= BFloat16(1.1),
    ]
    assert not any(comparison for comparison in should_be_false)


def test_bf16_scalar_equality_without_ml_dtypes(monkeypatch):
    values = bfloat16_array([1.5, None, 1.5])
    assert values[0] == bfloat16(1.5)

    monkeypatch.setitem(sys.modules, "ml_dtypes", None)
    assert values[0] == values[2]
    assert values[0] == BFloat16(1.5)
    assert values[1] == values[1]
    assert not (values[0] == values[1])
    assert not (values[0] == 1.5)


def test_bf16_from_bytes_roundtrip():
    assert BFloat16.from_bytes(b"\xc0\x3f") == BFloat16(1.5)


@pytest.mark.parametrize("bad", [b"", b"\x00", b"\x00\x00\x00", b"\x00" * 4])
def test_bf16_from_bytes_invalid_length_raises(bad):
    with pytest.raises(ValueError, match="expected 2 bytes"):
        BFloat16.from_bytes(bad)


def test_bf16_repr():
    data = [1.1, None, 3.4]
    arr = bfloat16_array(data)
    assert isinstance(arr, BFloat16Array)

    expected = [BFloat16(1.1), None, BFloat16(3.4)]
    assert arr[0].as_py() == expected[0]
    assert arr[1].as_py() == expected[1]
    assert arr[2].as_py() == expected[2]

    assert arr.to_pylist() == expected

    expected_re = r"""<lance.arrow.BFloat16Array object at 0x[\w\d]+>
\[
  1.1015625,
  None,
  3.40625
\]"""
    assert re.match(expected_re, repr(arr))

    # TODO: uncomment tests once fixed upstream.
    # https://github.com/apache/arrow/issues/36648


#     tab = pa.table({"x": arr})
#     expected_re = r"""pyarrow.Table
# x: extension<lance.bfloat16<BFloat16Type>>
# ---
# x: \[\[1.1015625, None, 3.40625\]\]"""
#     assert re.match(expected_re, repr(tab))


def test_bf16_to_numpy_sliced():
    np_arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=bfloat16)
    arr = BFloat16Array.from_numpy(np_arr)
    sliced = arr.slice(2, 2)
    assert sliced.to_numpy().tolist() == [3.0, 4.0]
    assert arr.to_numpy().tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_bf16_array_str():
    from ml_dtypes import bfloat16

    np_arr = np.array([1.0, 2.0, 3.0], dtype=bfloat16)
    arr = BFloat16Array.from_numpy(np_arr)
    assert str(arr) == "[\n  1,\n  2,\n  3\n]"


def test_bf16_pandas(provide_pandas):
    data = [1.1, None, 3.4]
    arr = bfloat16_array(data)
    arr_pandas = arr.to_pandas()
    assert arr_pandas[0] == BFloat16(1.1)
    assert arr_pandas[1] is None
    assert arr_pandas[2] == BFloat16(3.4)

    # Can instantiate with dtype string
    series = pd.Series(arr_pandas, dtype="lance.bfloat16")
    pd.testing.assert_series_equal(arr_pandas, series)

    # Can roundtrip to Arrow
    arr_arrow = pa.array(arr_pandas)
    assert isinstance(arr_arrow, BFloat16Array)
    assert arr == arr_arrow

    pd.testing.assert_series_equal(arr_arrow.to_pandas(), arr_pandas)


@pytest.mark.parametrize("dtype", ["Float32", "Int64", "float32[pyarrow]"])
def test_bf16_pandas_nullable_input(dtype):
    series = pd.Series([1, pd.NA, -2], dtype=dtype).astype("lance.bfloat16")
    assert pa.array(series) == bfloat16_array([1, None, -2])


def test_bf16_pandas_nullable_iterator():
    # pandas accepts iterators here, but its annotation does not list them.
    array = pd.array(
        iter([1, pd.NA, -2]),  # ty: ignore[invalid-argument-type]
        dtype="lance.bfloat16",
    )
    assert pa.array(array) == bfloat16_array([1, None, -2])


def test_bf16_pandas_missing_scalars():
    series = pd.Series([pd.NA, None, np.nan], dtype="lance.bfloat16")
    assert series.isna().tolist() == [True, True, False]
    assert math.isnan(series.iloc[2].as_float())

    with pytest.raises(TypeError):
        pd.Series([pd.NA, "invalid"], dtype="lance.bfloat16")


def test_bf16_pandas_dataframe_ops(provide_pandas):
    table = pa.table({"x": bfloat16_array([1.0, 2.5, None, 4.0]), "i": [1, 2, 3, 4]})
    df = table.to_pandas()

    pos = df["i"].to_numpy().argmax()
    assert df["x"].iloc[pos] == BFloat16(4.0)
    assert df["x"].iloc[np.int64(-2)] is None
    converted = df["x"].astype("float32")
    assert converted.dtype == np.float32
    np.testing.assert_array_equal(converted.to_numpy(), [1.0, 2.5, np.nan, 4.0])
    assert df.head(2)["x"].tolist() == [BFloat16(1.0), BFloat16(2.5)]
    assert df.copy()["x"].tolist() == [
        BFloat16(1.0),
        BFloat16(2.5),
        None,
        BFloat16(4.0),
    ]
    assert df[df["i"] > 2]["x"].tolist() == [None, BFloat16(4.0)]
    positions = np.array([3, 2, 0, 3], dtype=np.intp)
    expected = [BFloat16(4.0), None, BFloat16(1.0), BFloat16(4.0)]
    assert df.iloc[positions]["x"].tolist() == expected
    assert df["x"].array.take(positions).tolist() == expected
    assert df["x"].array.take([-1, -4]).tolist() == [BFloat16(4.0), BFloat16(1.0)]
    np.testing.assert_array_equal(positions, [3, 2, 0, 3])
    assert df["x"].reindex([1, 5]).tolist() == [BFloat16(2.5), None]
    assert pd.concat([df, df])["x"].tolist() == df["x"].tolist() * 2

    roundtrip = pa.Table.from_pandas(df[df["i"] > 1], preserve_index=False)
    assert roundtrip.column("x").combine_chunks() == bfloat16_array([2.5, None, 4.0])


@pytest.mark.parametrize(
    "make_indexer",
    [
        lambda pos: pa.array([0, pos], type=pa.uint64()),
        lambda pos: pa.chunked_array([[0], [pos]], type=pa.uint64()),
        lambda pos: buffer_array("Q", [0, pos]),
        lambda pos: memoryview(buffer_array("Q", [0, pos])),
    ],
    ids=["arrow", "chunked", "buffer", "memoryview"],
)
@pytest.mark.parametrize("position", [2, 2**63, 2**64 - 2, 2**64 - 1])
@pytest.mark.parametrize("operation", ["getitem", "take", "fill"])
def test_bf16_pandas_unsigned_index_overflow(make_indexer, position, operation):
    values = PandasBFloat16Array(bfloat16_array([1.0, 2.0]))
    indexer = make_indexer(position)
    with pytest.raises(IndexError):
        if operation == "getitem":
            values[indexer]
        else:
            values.take(indexer, allow_fill=operation == "fill")


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("dtype", [pa.int8(), pa.int64(), pa.uint64()])
@pytest.mark.parametrize("positions", [[0, None], [None, None]])
@pytest.mark.parametrize("operation", ["getitem", "take", "fill"])
def test_bf16_pandas_missing_arrow_indices(chunked, dtype, positions, operation):
    values = PandasBFloat16Array(bfloat16_array([1.0, 2.0]))
    if chunked:
        # Include a null in a later chunk, after an empty chunk.
        indexer = pa.chunked_array([positions[:1], [], positions[1:]], type=dtype)
    else:
        indexer = pa.array(positions, type=dtype)

    # A null position is invalid even when -1 is a valid fill sentinel.
    with pytest.raises(ValueError, match="missing values"):
        if operation == "getitem":
            values[indexer]
        else:
            values.take(indexer, allow_fill=operation == "fill")


@pytest.mark.parametrize(
    ("indexer", "expected", "filled"),
    [
        (pa.array([-1, 0], type=pa.int64()), [2.0, 1.0], [None, 1.0]),
        (pa.chunked_array([[-1], [0]], type=pa.int64()), [2.0, 1.0], [None, 1.0]),
        (buffer_array("q", [-1, 0]), [2.0, 1.0], [None, 1.0]),
        (memoryview(buffer_array("q", [-1, 0])), [2.0, 1.0], [None, 1.0]),
        (pa.array([1, 0], type=pa.uint64()), [2.0, 1.0], [2.0, 1.0]),
        (pa.chunked_array([[1], [0]], type=pa.uint64()), [2.0, 1.0], [2.0, 1.0]),
        (buffer_array("Q", [1, 0]), [2.0, 1.0], [2.0, 1.0]),
        (memoryview(buffer_array("Q", [1, 0])), [2.0, 1.0], [2.0, 1.0]),
        (pa.array([], type=pa.uint64()), [], []),
        (pa.chunked_array([], type=pa.uint64()), [], []),
        # A null outside the slice does not invalidate the selected positions.
        (pa.array([None, 0, 1, None]).slice(1, 2), [1.0, 2.0], [1.0, 2.0]),
    ],
)
def test_bf16_pandas_valid_integer_indices(indexer, expected, filled):
    values = PandasBFloat16Array(
        pa.chunked_array([bfloat16_array([1.0]), bfloat16_array([2.0])])
    )
    assert values[indexer].tolist() == bfloat16_array(expected).to_pylist()
    assert values.take(indexer).tolist() == bfloat16_array(expected).to_pylist()
    assert (
        values.take(indexer, allow_fill=True).tolist()
        == bfloat16_array(filled).to_pylist()
    )


@pytest.mark.parametrize(
    ("indexer", "expected"),
    [
        pytest.param([3, 1, -4, 3], [4.0, None, 1.0, 4.0], id="integer-list"),
        pytest.param(np.array([2, 0]), [2.5, 1.0], id="integer-array"),
        pytest.param([], [], id="empty-indexer"),
        pytest.param([True, False, True, False], [1.0, 2.5], id="boolean-list"),
        pytest.param(
            pd.array([True, pd.NA, True, False], dtype="boolean"),
            [1.0, 2.5],
            id="nullable-boolean",
        ),
    ],
)
def test_bf16_pandas_array_indexers(indexer, expected):
    values = pa.chunked_array([bfloat16_array([1.0, None]), bfloat16_array([2.5, 4.0])])
    array = pa.table({"x": values}).to_pandas()["x"].array

    actual = array[indexer]

    assert isinstance(actual, PandasBFloat16Array)
    assert actual.tolist() == bfloat16_array(expected).to_pylist()


@pytest.mark.parametrize("dtype", [np.uint64, "UInt64"])
def test_bf16_pandas_unsigned_indices(dtype):
    array = PandasBFloat16Array(bfloat16_array([1.0, 2.0]))
    make_indices = pd.array if dtype == "UInt64" else np.array
    valid = make_indices([1, 0], dtype=dtype)
    assert array[valid].tolist() == bfloat16_array([2.0, 1.0]).to_pylist()

    # Casting this index to np.intp first turns it into the -1 fill sentinel.
    invalid = make_indices([np.iinfo(np.uint64).max], dtype=dtype)
    with pytest.raises(IndexError):
        array[invalid]
    with pytest.raises(IndexError):
        array.take(invalid)
    with pytest.raises(IndexError):
        array.take(invalid, allow_fill=True)


def test_bf16_pandas_to_numpy_from_table(provide_pandas):
    from ml_dtypes import bfloat16

    table = pa.table({"x": bfloat16_array([1.0, 2.5, 4.0])})
    series = table.to_pandas()["x"]

    np.testing.assert_array_equal(
        series.to_numpy(), np.array([1.0, 2.5, 4.0], dtype=bfloat16)
    )

    with_nulls = pa.table({"x": bfloat16_array([1.0, None, 4.0])}).to_pandas()["x"]
    assert with_nulls.to_numpy().tolist() == [bfloat16(1.0), None, bfloat16(4.0)]
    filled = with_nulls.to_numpy(na_value=np.nan)
    assert filled.dtype == bfloat16
    # Compare as float32, which holds every bfloat16 value exactly: NumPy's NaN check
    # does not treat bfloat16 NaNs as equal.
    np.testing.assert_array_equal(
        filled.astype(np.float32), np.array([1.0, np.nan, 4.0], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        with_nulls.to_numpy(dtype="float32", na_value=np.nan),
        np.array([1.0, np.nan, 4.0], dtype=np.float32),
    )


@pytest.mark.parametrize("dtype", [bfloat16, np.float32])
def test_bf16_pandas_to_numpy_copy(dtype):
    array = PandasBFloat16Array.from_numpy(np.array([1.0, 2.5], dtype=bfloat16))
    series = pd.Series(array, copy=False)

    result = series.to_numpy(dtype=dtype, copy=True)
    assert result.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(result, [1.0, 2.5])
    result[0] = 7
    assert float(series.iloc[0]) == 1.0


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_bf16_pandas_astype_empty(provide_pandas, dtype):
    storage = pa.Array.from_buffers(pa.binary(2), 0, [None, None])
    array = pa.ExtensionArray.from_storage(BFloat16Type(), storage)
    result = array.to_pandas().astype(dtype)
    assert result.empty
    assert result.dtype == np.dtype(dtype)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_bf16_pandas_astype_signaling_nan(provide_pandas, dtype):
    values = np.array([0x8000, 0x7F81, 0x3F80, 0xFFC3, 0xFF82], dtype=np.uint16).view(
        np.dtype(bfloat16)
    )
    chunks = [BFloat16Array.from_numpy(values), bfloat16_array([None, 2.0])]
    series = pa.table({"x": pa.chunked_array(chunks)}).to_pandas()["x"]
    with np.errstate(all="raise"):
        expected = np.array(series.tolist(), dtype=dtype)
        assert series.astype(dtype).to_numpy().tobytes() == expected.tobytes()


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_bf16_pandas_nullable_float_export(provide_pandas, dtype, monkeypatch):
    chunks = [bfloat16_array([3.0, -0.0]), bfloat16_array([None, 1.5])]
    series = pa.table({"x": pa.chunked_array(chunks)}).to_pandas()["x"]
    result = series.to_numpy(dtype=dtype)
    assert result.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(result, [3.0, -0.0, np.nan, 1.5])
    assert np.signbit(result[1])
    cast = series.astype(dtype)
    assert cast.dtype == result.dtype
    np.testing.assert_array_equal(cast.to_numpy(), result)
    assert np.signbit(cast.iloc[1])
    cast.iloc[0] = 0
    result[0] = 0
    np.testing.assert_array_equal(
        series.to_numpy(dtype=dtype, na_value=-2.5), [3.0, -0.0, -2.5, 1.5]
    )

    monkeypatch.setitem(sys.modules, "ml_dtypes", None)
    np.testing.assert_array_equal(
        series.astype(dtype).to_numpy(), [3.0, -0.0, np.nan, 1.5]
    )


@pytest.mark.parametrize(
    "bits, fill",
    [
        pytest.param(0x7F81, None, id="signaling-nan"),
        pytest.param(0x7F81, 0.0, id="signaling-nan-with-fill"),
        pytest.param(0x3F80, -0.0, id="negative-zero"),
        pytest.param(0x3F80, 2**24 + 1, id="integer-rounding"),
        pytest.param(0x3F80, 1e100, id="overflow"),
        pytest.param(0x3F80, 1e-100, id="underflow"),
    ],
)
@pytest.mark.parametrize("size", [2, 1024])
def test_bf16_pandas_strict_float_export(provide_pandas, bits, fill, size):
    values = np.zeros(size, dtype=np.uint16)
    values[0] = bits
    values = values.view(np.dtype(bfloat16))
    chunks = [BFloat16Array.from_numpy(values[:-1]), bfloat16_array([None])]
    series = pa.table({"x": pa.chunked_array(chunks)}).to_pandas()["x"]

    # NumPy versions differ in which floating-point exceptions they report.
    with np.errstate(all="raise"):
        try:
            expected = values.astype(object)
            expected[-1] = fill
            expected = expected.astype("float32")
        except FloatingPointError:
            with pytest.raises(FloatingPointError):
                series.to_numpy(dtype="float32", na_value=fill)
        else:
            result = series.to_numpy(dtype="float32", na_value=fill)
            assert result.tobytes() == expected.tobytes()


def test_bf16_numpy():
    import numpy as np
    from ml_dtypes import bfloat16

    data = [1.1, 2.1, 3.4]
    arr = bfloat16_array(data)
    arr_numpy = arr.to_numpy()

    expected = np.array(data, dtype=bfloat16)

    np.testing.assert_array_equal(arr_numpy, expected)

    # Can roundtrip to Pandas
    arr_pandas = PandasBFloat16Array.from_numpy(arr_numpy)
    np.testing.assert_array_equal(arr_pandas.to_numpy(), expected)

    # Can roundtrip to Arrow
    arr_arrow = BFloat16Array.from_numpy(arr_numpy)
    assert arr == arr_arrow
    np.testing.assert_array_equal(arr_arrow.to_numpy(), expected)


def test_float_cast_without_ml_dtypes(monkeypatch):
    monkeypatch.setitem(sys.modules, "ml_dtypes", None)
    values = pa.array([1.5, None, -2.0], type=pa.float64())
    assert lance.arrow.cast(values, pa.float32()) == values.cast(pa.float32())


def test_bf16_array_cast():
    for dt in [np.float16, np.float32, np.float64]:
        floats = pa.array(np.array([1.0, 2.0, 3.0, 4.0], dtype=dt))
        bf16_arr = lance.arrow.cast(floats, "bfloat16")
        assert isinstance(bf16_arr, BFloat16Array)
        assert not bf16_arr.to_numpy().flags.writeable
        assert bf16_arr[0] == BFloat16(1.0)
        assert bf16_arr[0] == bfloat16(1.0)

        casted = lance.arrow.cast(bf16_arr, floats.type)
        assert casted == floats
        assert lance.arrow.cast(bf16_arr, str(floats.type)) == floats
        assert lance.arrow.cast(bf16_arr, dt.__name__) == floats

    bf16_arr = lance.arrow.cast(pa.array([1.0], pa.float32()), "bfloat16")
    for invalid_src in (bf16_arr, pa.chunked_array([], type=BFloat16Type())):
        with pytest.raises(ValueError, match="floating"):
            lance.arrow.cast(invalid_src, "int32")


def test_bf16_array_cast_with_nulls():
    for dt in [pa.float16(), pa.float32(), pa.float64()]:
        scalar = dt.to_pandas_dtype()
        floats = pa.array([scalar(1), None, scalar(3), scalar(4), None], dt).slice(1)
        bf16_arr = lance.arrow.cast(floats, "bfloat16")
        assert isinstance(bf16_arr, BFloat16Array)
        assert bf16_arr.is_null().to_pylist() == [True, False, False, True]
        assert bf16_arr[1] == BFloat16(3.0)

        casted = lance.arrow.cast(bf16_arr.slice(1), dt)
        assert casted.type == dt
        assert casted.to_pylist() == [3.0, 4.0, None]

    # Element nulls inside a fixed size list survive the cast as well.
    fsl = pa.FixedSizeListArray.from_arrays(pa.array([1.0, None, 3.0, 4.0]), 2)
    bf16_fsl = lance.arrow.cast(fsl, pa.list_(lance.arrow.BFloat16Type(), 2))
    assert bf16_fsl.values.is_null().to_pylist() == [False, True, False, False]
    assert lance.arrow.cast(bf16_fsl, fsl.type) == fsl


def test_bf16_fixed_size_list_cast():
    for dt in [np.float16, np.float32, np.float64]:
        floats = pa.array(np.array([1.0, 2.0, 3.0, 4.0], dtype=dt))
        fsl = pa.FixedSizeListArray.from_arrays(floats, 2)
        bf16_fsl = lance.arrow.cast(fsl, pa.list_(lance.arrow.BFloat16Type(), 2))
        assert bf16_fsl.values == BFloat16Array.from_numpy(
            np.array([1.0, 2.0, 3.0, 4.0], dtype=bfloat16)
        )

        casted = lance.arrow.cast(bf16_fsl, fsl.type)
        assert casted == fsl


def test_fixed_size_list_cast_sliced_with_nulls():
    values = pa.array(np.arange(20, dtype=np.float32))
    # ``from_arrays(mask=...)`` needs PyArrow 15, so build from buffers.
    validity = pa.array([True] * 4 + [False] + [True] * 5)
    fsl = pa.Array.from_buffers(
        pa.list_(pa.float32(), 2),
        10,
        [validity.buffers()[1]],
        null_count=1,
        children=[values],
    )
    sliced = fsl.slice(4, 3)
    targets = [pa.float64(), lance.arrow.BFloat16Type()]
    try:
        # Casting float32 to float16 is not implemented in older PyArrow.
        pa.array([1.0], pa.float32()).cast(pa.float16())
        targets.append(pa.float16())
    except pa.ArrowNotImplementedError:
        pass
    for target in targets:
        casted = lance.arrow.cast(sliced, pa.list_(target, 2))
        assert len(casted) == 3
        assert casted.is_null().to_pylist() == [True, False, False]
        back = lance.arrow.cast(casted, sliced.type)
        assert back.is_null().to_pylist() == [True, False, False]
        assert back.values.slice(2, 4).to_pylist() == [10.0, 11.0, 12.0, 13.0]


def test_fixed_size_list_cast_without_nulls():
    fsl = pa.FixedSizeListArray.from_arrays(pa.array([1, 2, 3, 4], pa.float32()), 2)
    casted = lance.arrow.cast(fsl, pa.list_(pa.float64(), 2))
    assert casted.null_count == 0
    assert casted.to_pylist() == [[1.0, 2.0], [3.0, 4.0]]


def test_bf16_self_cast_and_string_target_edge_cases(monkeypatch):
    bf16_arr = lance.arrow.cast(pa.array([1.0, None, 3.0], pa.float32()), "bf16")
    bf16_fsl = pa.FixedSizeListArray.from_arrays(bf16_arr.slice(0, 2), 2)

    # Casting bfloat16 (or FixedSizeList<bfloat16>) to itself should be a no-op
    # and should not require ml_dtypes.
    monkeypatch.setitem(sys.modules, "ml_dtypes", None)
    for target in [BFloat16Type(), "bfloat16", "bf16"]:
        same = lance.arrow.cast(bf16_arr, target)
        assert same == bf16_arr
        assert same.is_null().to_pylist() == [False, True, False]

    same_fsl = lance.arrow.cast(bf16_fsl, pa.list_(BFloat16Type(), 2))
    assert same_fsl == bf16_fsl
    chunked_bf16 = pa.chunked_array([bf16_arr])
    assert lance.arrow.cast(chunked_bf16, "bfloat16") is chunked_bf16

    # String target types on FixedSizeList should fall back to pyarrow instead of
    # raising AttributeError inside pa.types.is_fixed_size_list(target_type).
    fsl_f32 = pa.FixedSizeListArray.from_arrays(pa.array([1.0, 2.0], pa.float32()), 2)
    with pytest.raises(pa.ArrowNotImplementedError):
        lance.arrow.cast(fsl_f32, "float32")

    # Zero-width non-null FixedSizeList, target child field metadata, and cast kwargs.
    fsl_zero = pa.array([[], [], []], type=pa.list_(pa.float32(), 0))
    casted_zero = lance.arrow.cast(fsl_zero, pa.list_(pa.float64(), 0))
    assert len(casted_zero) == 3
    assert casted_zero.type == pa.list_(pa.float64(), 0)
    assert casted_zero.to_pylist() == [[], [], []]

    custom_type = pa.list_(pa.field("v", pa.float64(), nullable=True), 2)
    assert lance.arrow.cast(fsl_f32, custom_type).type == custom_type

    fsl_f64 = pa.FixedSizeListArray.from_arrays(pa.array([1.5, 2.5], pa.float64()), 2)
    for arr in (fsl_f64, pa.chunked_array([fsl_f64])):
        assert lance.arrow.cast(
            arr, pa.list_(pa.int32(), 2), safe=False
        ).to_pylist() == [[1, 2]]


@pytest.mark.parametrize(
    ("values", "src_type", "target"),
    [
        ([1.0, None, 3.0], BFloat16Type(), "halffloat"),
        ([1.0, None, 3.0], pa.float32(), "bfloat16"),
        ([1.0, 2.0, 3.0], pa.float32(), "bf16"),
        (
            [[[1.0, None]], None, [[3.0, 4.0]]],
            pa.list_(pa.list_(pa.float32(), 2), 1),
            pa.list_(pa.list_(BFloat16Type(), 2), 1),
        ),
    ],
)
def test_cast_chunked_array(values, src_type, target):
    if isinstance(src_type, BFloat16Type):
        chunks = [bfloat16_array(values[:2]), bfloat16_array(values[1:]).slice(1)]
    else:
        chunks = [pa.array(values[:2], src_type), pa.array(values[1:], src_type)[1:]]
    column = pa.table({"col": pa.chunked_array(chunks)})["col"]
    casted = lance.arrow.cast(column, target)
    expected = pa.chunked_array([lance.arrow.cast(part, target) for part in chunks])
    assert isinstance(casted, pa.ChunkedArray) and casted == expected
    empty = lance.arrow.cast(pa.chunked_array([], type=src_type), target)
    assert empty.num_chunks == 0 and empty.type == expected.type


@pytest.mark.parametrize(
    "kind", ["string", "large_string", "binary", "large_binary", "tensor", "permuted"]
)
def test_image_array_from_chunked_columns(kind):
    if kind in ("tensor", "permuted"):
        perm = [1, 0] if kind == "permuted" else None
        dtype = pa.fixed_shape_tensor(pa.uint8(), [2, 2], permutation=perm)
        values, storage = [list(range(4)), None, list(range(4, 8))], dtype.storage_type
    else:
        dtype = storage = getattr(pa, kind)()
        values = ["a", None, "b"] if "string" in kind else [b"a", None, b"b"]
    chunks = [pa.array(values[:2], storage), pa.array(values[1:], storage).slice(1)]
    if kind in ("tensor", "permuted"):
        chunks = [pa.ExtensionArray.from_storage(dtype, part) for part in chunks]
    column = pa.table({"col": pa.chunked_array(chunks)})["col"]
    expected = ImageArray.from_array(column.combine_chunks())
    empty_img = ImageArray.from_array(pa.nulls(0, type=dtype))
    image_col = pa.chunked_array([ImageArray.from_array(part) for part in chunks])
    assert ImageArray.from_array(column) == ImageArray.from_array(image_col) == expected
    for empty_type in (dtype, expected.type):
        assert ImageArray.from_array(pa.chunked_array([], type=empty_type)) == empty_img
    if "string" in kind:
        uris = ImageURIArray.from_uris(column)
        assert uris == expected and uris.to_pylist() == values
        assert ImageURIArray.from_uris(pa.chunked_array([], type=dtype)) == empty_img


def test_bf16_roundtrip(tmp_path: Path):
    import numpy as np
    from ml_dtypes import bfloat16

    values = BFloat16Array.from_numpy(np.random.random(9).astype(bfloat16))
    vectors = pa.FixedSizeListArray.from_arrays(values, 3)
    tensors = pa.ExtensionArray.from_storage(
        pa.fixed_shape_tensor(values.type, [3]), vectors
    )
    data = pa.table(
        {
            "values": values.slice(0, 3),
            "vector": vectors,
            "tensors": tensors,
        }
    )
    ds = lance.write_dataset(data, tmp_path)
    assert ds.schema == data.schema
    assert ds.to_table() == data


def test_roundtrip_take_ext_types(tmp_path: Path):
    tensor_type = pa.fixed_shape_tensor(pa.float32(), [2, 3])
    inner = pa.array([float(x) for x in range(0, 18)], pa.float32())
    storage = pa.FixedSizeListArray.from_arrays(inner, 6)
    tensor_arr = pa.ExtensionArray.from_storage(tensor_type, storage)

    tbl = pa.Table.from_arrays([tensor_arr], ["tensor"])
    lance.write_dataset(tbl, tmp_path)

    tbl2 = lance.dataset(tmp_path)
    rows = tbl2.take([0, 2])
    assert rows["tensor"].to_pylist() == [
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        [12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
    ]


def test_struct_variable_children_roundtrip(tmp_path: Path):
    struct_type = pa.struct(
        [
            pa.field("id", pa.int32()),
            pa.field("text", pa.utf8()),
            pa.field("payload", pa.binary()),
        ]
    )
    struct_field = pa.field(
        "record",
        struct_type,
        metadata={"lance-encoding:packed": "true"},
    )
    struct_array = pa.StructArray.from_arrays(
        [
            pa.array([1, 2, 3, 4], pa.int32()),
            pa.array(["alpha", "beta", "gamma", "delta"], pa.utf8()),
            pa.array(
                [b"\x01\x02", b"\xff", b"\x03\x04\x05", b"\x10"],
                type=pa.binary(),
            ),
        ],
        type=struct_type,
    )
    table = pa.Table.from_arrays([struct_array], schema=pa.schema([struct_field]))

    dataset_uri = tmp_path / "struct.lance"
    ds = lance.write_dataset(table, dataset_uri, data_storage_version="2.2")

    round_trip = ds.to_table()
    assert round_trip.schema == table.schema
    assert round_trip.equals(table)
    assert round_trip.to_pylist() == table.to_pylist()

    data_file = next((dataset_uri / "data").glob("*.lance"))
    metadata = LanceFileReader(str(data_file)).metadata()
    encodings = [page.encoding for page in metadata.columns[0].pages]
    assert any("VariablePackedStruct" in encoding for encoding in encodings)


@pytest.fixture
def png_uris():
    local_path = "file://" + os.path.join(os.path.dirname(__file__), "images/1.png")
    png_uris = [local_path] * 10
    if os.name == "nt":
        png_uris = [str(Path(x)) for x in png_uris]
    return png_uris


def test_image_uri_arrays(tmp_path: Path, png_uris):
    from_list = ImageURIArray.from_uris(png_uris)
    from_pyarrow = ImageURIArray.from_uris(pa.array(png_uris, pa.string()))
    from_pyarrow_large = ImageURIArray.from_uris(pa.array(png_uris, pa.large_string()))
    for arr in [from_list, from_pyarrow, from_pyarrow_large]:
        assert arr.to_pylist() == png_uris

    image_array = ImageURIArray.from_uris(png_uris)
    assert ImageArray.from_array(image_array) == image_array

    encoded_image_array = image_array.read_uris()
    assert len(ImageArray.from_array(encoded_image_array.storage)) == 10
    assert ImageArray.from_array(encoded_image_array) == encoded_image_array

    large_array = encoded_image_array.storage.cast(pa.large_binary())
    large_array = ImageArray.from_array(large_array)
    assert large_array.to_pylist() == encoded_image_array.to_pylist()


def test_image_uri_arrays_with_nulls(png_uris):
    image_path = Path(__file__).parent / "images" / "1.png"
    uris = [png_uris[0], None, image_path]
    image_array = ImageURIArray.from_uris(uris)
    assert image_array.to_pylist() == [png_uris[0], None, str(image_path)]
    assert image_array.null_count == 1

    encoded = image_array.read_uris()
    assert encoded.is_null().to_pylist() == [False, True, False]
    expected = ImageURIArray.from_uris(png_uris[:1]).read_uris()[0].as_py()
    assert encoded.to_pylist() == [expected, None, expected]

    dict_col = pa.table({"uri": pa.array(["a", None]).dictionary_encode()})["uri"]
    assert ImageURIArray.from_uris(dict_col).to_pylist() == ["a", None]
    assert ImageArray.from_array(dict_col).to_pylist() == ["a", None]
    assert ImageArray.from_array(dict_col.combine_chunks()).to_pylist() == ["a", None]
    scalars = [pa.scalar("a", pa.string()), pa.scalar(None, pa.string())]
    assert ImageURIArray.from_uris(scalars).to_pylist() == ["a", None]


def test_image_tensor_arrays(tmp_path: Path, png_uris):
    n = 10

    encoded_image_array = ImageURIArray.from_uris(png_uris).read_uris()

    tensor_image_array = encoded_image_array.to_tensor()
    fixed_shape_tensor_array = pa.ExtensionArray.from_storage(
        pa.fixed_shape_tensor(
            tensor_image_array.storage.type.value_type, tensor_image_array.type.shape
        ),
        tensor_image_array.storage,
    )
    assert (
        ImageArray.from_array(fixed_shape_tensor_array).storage
        == fixed_shape_tensor_array.storage
    )
    assert ImageArray.from_array(tensor_image_array) == tensor_image_array

    assert len(ImageArray.from_array(tensor_image_array)) == n
    assert len(tensor_image_array) == n
    assert tensor_image_array.storage.type == pa.list_(pa.uint8(), 4)
    assert tensor_image_array[2].as_py() == [42, 42, 42, 255]

    test_tensor = np.array([42, 42, 42, 255] * n, dtype=np.uint8).reshape((n, 1, 1, 4))

    assert test_tensor.shape == (n, 1, 1, 4)
    assert np.array_equal(tensor_image_array.to_numpy(), test_tensor)
    assert tensor_image_array.to_encoded().to_tensor() == tensor_image_array

    def png_encoder(images):
        import io

        from PIL import Image

        encoded_images = []
        for image in images:
            with io.BytesIO() as buf:
                Image.fromarray(image).save(buf, format="PNG")
                encoded_images.append(buf.getvalue())
        return pa.array(encoded_images, type=pa.binary())

    assert tensor_image_array.to_encoded(png_encoder).to_tensor() == tensor_image_array
    uris = [
        "file://" + os.path.join(os.path.dirname(__file__), "images/1.png"),
        "file://" + os.path.join(os.path.dirname(__file__), "images/2.jpeg"),
    ]
    if os.name == "nt":
        uris = [str(Path(x)) for x in uris]

    encoded_image_array = ImageArray.from_array(uris).read_uris()
    with pytest.raises(ValueError, match="all input arrays must have the same shape"):
        encoded_image_array.to_tensor()

    pattern = r"(object at) 0x[\w\d]+(:?>)"
    repl = r"\1 0x..\2"
    repr_ = re.sub(pattern, repl, encoded_image_array.__repr__())
    assert repr_.startswith("<lance.arrow.EncodedImageArray object at 0x..>\n[<PIL.")
    assert "image mode=RGBA size=1x1" in repr_
    assert (
        "b'\\x89PNG\\r\\n\\x1a\\n\\x00\\x00\\x00\\rIHDR\\x00\\x00\\x00\\x01\\x00\\x00"
        "\\x00\\x01\\x08\\x06\\x00\\x00\\x00\\x1f'"
    ) in repr_


@pytest.mark.parametrize("storage_type", [pa.binary(), pa.large_binary()])
@pytest.mark.parametrize(
    ("selection", "preview"),
    [
        pytest.param(slice(1, 1), "\n[]", id="empty"),
        pytest.param(slice(0, 1), "\n[None]", id="null-only"),
        pytest.param(slice(0, 2), "\n[None, ..]", id="leading-null"),
    ],
)
def test_encoded_image_repr_empty_or_null(png_uris, storage_type, selection, preview):
    png = ImageURIArray.from_uris(png_uris[:1]).read_uris().storage[0].as_py()
    images = ImageArray.from_array(pa.array([None, png], type=storage_type))

    assert repr(images[selection]).endswith(preview)


@pytest.mark.parametrize("as_tensor_array", [False, True])
@pytest.mark.parametrize("transposed", [False, True])
def test_image_to_tensor_keeps_decoded_pixels(png_uris, as_tensor_array, transposed):
    encoded_image_array = ImageURIArray.from_uris(png_uris[:3]).read_uris()
    pixels = np.arange(3 * 2 * 2 * 3, dtype=np.uint8).reshape((3, 2, 2, 3))
    if transposed:
        # A transposed array is not contiguous, so Arrow stores it with a permutation.
        # The images are square, so only the pixel values show a wrong layout.
        pixels = pixels.transpose(0, 2, 1, 3)

    def decoder(images):
        assert len(images) == 3
        if as_tensor_array:
            return pa.FixedShapeTensorArray.from_numpy_ndarray(pixels)
        return pixels

    tensor_image_array = encoded_image_array.to_tensor(decoder)

    assert isinstance(tensor_image_array, FixedShapeImageTensorArray)
    assert list(tensor_image_array.type.shape) == [2, 2, 3]
    assert tensor_image_array.type.arrow_type == pa.uint8()
    assert np.array_equal(tensor_image_array.to_numpy(), pixels)


def test_image_array_from_permuted_tensor_array():
    pixels = np.arange(2 * 2 * 3 * 4, dtype=np.uint8).reshape((2, 2, 3, 4))
    # A transposed array is not contiguous, so Arrow stores it with a permutation.
    pixels = pixels.transpose(0, 2, 1, 3)
    tensors = pa.FixedShapeTensorArray.from_numpy_ndarray(pixels)
    assert list(tensors.type.permutation) == [1, 0, 2]

    images = ImageArray.from_array(tensors)

    assert isinstance(images, FixedShapeImageTensorArray)
    assert list(images.type.shape) == [3, 2, 4]
    assert np.array_equal(images.to_numpy(), pixels)


def test_permuted_image_slice_owns_pixels():
    pixels = np.arange(24, dtype=np.uint8)
    storage = pa.FixedSizeListArray.from_arrays(pixels, 6)
    tensor_type = pa.fixed_shape_tensor(pa.uint8(), [2, 1, 3], permutation=[1, 0, 2])
    tensors = pa.ExtensionArray.from_storage(tensor_type, storage)

    images = ImageArray.from_array(tensors.slice(1, 2))
    pixels.fill(0)
    assert list(images.type.shape) == [1, 2, 3]
    assert images.to_pylist() == [list(range(6, 12)), list(range(12, 18))]


def test_image_to_tensor_keeps_singleton_axis(png_uris):
    encoded_image_array = ImageURIArray.from_uris(png_uris[:2]).read_uris()
    # The stride of a singleton axis is never used, so these strides are
    # C-contiguous, but Arrow can read them as a permuted layout.
    pixels = np.lib.stride_tricks.as_strided(
        np.arange(2 * 2 * 3, dtype=np.uint8), (2, 2, 3, 1), (6, 3, 1, 6)
    )

    tensor_image_array = encoded_image_array.to_tensor(lambda images: pixels)

    assert list(tensor_image_array.type.shape) == [2, 3, 1]
    assert np.array_equal(tensor_image_array.to_numpy(), pixels)


def test_image_to_tensor_keeps_null_images(png_uris):
    encoded_image_array = ImageURIArray.from_uris(png_uris[:3]).read_uris()
    pixels = np.arange(3 * 2 * 3 * 4, dtype=np.uint8).reshape((3, 2, 3, 4))
    # Arrow stores the transposed array permuted, so its values are reordered.
    permuted = pa.FixedShapeTensorArray.from_numpy_ndarray(pixels.transpose(0, 2, 1, 3))
    null_storage = pa.Array.from_buffers(
        permuted.storage.type,
        3,
        [pa.array([True, False, True]).buffers()[1]],
        children=[permuted.storage.values],
    )
    with_null = pa.ExtensionArray.from_storage(permuted.type, null_storage)

    tensor_image_array = encoded_image_array.to_tensor(lambda images: with_null)

    assert list(tensor_image_array.type.shape) == [3, 2, 4]
    assert tensor_image_array.is_null().to_pylist() == [False, True, False]
    expected = pixels.transpose(0, 2, 1, 3)
    for i in (0, 2):
        assert np.array_equal(
            np.asarray(tensor_image_array.storage[i].values).reshape(3, 2, 4),
            expected[i],
        )


def test_image_to_tensor_default_decoder_keeps_null_images(png_uris):
    # read_uris keeps a null URI null, so the default decoder must accept it.
    uris = [png_uris[0], None, png_uris[1]]
    tensor_image_array = ImageURIArray.from_uris(uris).read_uris().to_tensor()

    assert list(tensor_image_array.type.shape) == [1, 1, 4]
    assert tensor_image_array.is_null().to_pylist() == [False, True, False]
    pixel = [42, 42, 42, 255]
    assert tensor_image_array.to_pylist() == [pixel, None, pixel]


@pytest.mark.parametrize("storage_type", [pa.binary(), pa.large_binary()])
@pytest.mark.parametrize("custom_encoder", [False, True])
@pytest.mark.parametrize("nulls", [[1], [0, 3], [0, 1, 2, 3]])
def test_image_to_encoded_keeps_null_images(
    tmp_path: Path, nulls, custom_encoder, storage_type
):
    Image = pytest.importorskip("PIL.Image")
    pixels = np.arange(4 * 2 * 3 * 3, dtype=np.uint8).reshape(4, 2, 3, 3)
    valid = [i not in nulls for i in range(4)]
    storage = pa.array(
        [img.reshape(-1).tolist() if ok else None for img, ok in zip(pixels, valid)],
        pa.list_(pa.uint8(), 18),
    )
    image_type = FixedShapeImageTensorType(pa.uint8(), [2, 3, 3])
    tensors = pa.ExtensionArray.from_storage(image_type, storage)
    ds = lance.write_dataset(pa.table({"image": tensors}), tmp_path)
    tensors = ds.to_table()["image"].combine_chunks()

    def encode(images):
        out = []
        for image in images:
            buf = io.BytesIO()
            Image.fromarray(image).save(buf, format="PNG")
            out.append(buf.getvalue())
        return pa.array(out, type=storage_type)

    for offset in range(3):
        encoded = tensors[offset:].to_encoded(
            encode if custom_encoder else None, storage_type=storage_type
        )
        assert encoded.type == EncodedImageType(storage_type)
        assert encoded.is_valid().to_pylist() == valid[offset:]
        for data, expected in zip(encoded.storage.to_pylist(), pixels[offset:]):
            if data is not None:
                decoded = np.asarray(Image.open(io.BytesIO(data)))
                np.testing.assert_array_equal(decoded, expected)


@pytest.mark.parametrize(
    "dtype", [np.int8, np.int16, np.int32, np.uint32, np.int64, np.float32]
)
def test_image_to_encoded_rejects_dtypes_png_cannot_hold(dtype):
    pytest.importorskip("PIL.Image")
    pixels = np.array([[[-1, 0, 70000], [2**31 - 1, 255, 1]]]).astype(dtype)
    tensors = ImageArray.from_array(pa.FixedShapeTensorArray.from_numpy_ndarray(pixels))
    with pytest.raises(ValueError, match=rf"got {np.dtype(dtype).name}\."):
        tensors.to_encoded()


@pytest.mark.parametrize(
    "pixels",
    [
        np.array([[[0, 1, 255], [7, 128, 254]]], dtype=np.uint8),
        np.array([[[0, 1, 65535], [256, 32768, 65534]]], dtype=np.uint16),
    ],
    ids=["uint8", "uint16"],
)
def test_image_to_encoded_round_trips_png_dtypes(pixels):
    pytest.importorskip("PIL.Image")
    tensors = ImageArray.from_array(pa.FixedShapeTensorArray.from_numpy_ndarray(pixels))
    decoded = tensors.to_encoded().to_tensor()
    assert decoded.type == tensors.type
    np.testing.assert_array_equal(decoded.to_numpy(), pixels)


def test_roundtrip_image_tensor(tmp_path: Path):
    import os

    png_uris = [
        os.path.join(os.path.dirname(__file__), "images/1.png"),
    ] * 5
    uri_array = ImageURIArray.from_uris(png_uris)
    encoded_image_array = uri_array.read_uris()
    tensor_image_array = encoded_image_array.to_tensor()

    tbl = pa.Table.from_arrays(
        [uri_array, encoded_image_array, tensor_image_array],
        ["uri_array", "encoded_image_array", "tensor_image_array"],
    )
    lance.write_dataset(tbl, tmp_path)
    tbl2 = lance.dataset(tmp_path)
    indices = list(range(len(png_uris)))

    assert tbl.take(indices).to_pylist() == tbl2.take(indices).to_pylist()
    tensor_image_array_2 = tbl2.take(indices).column(2)

    assert tensor_image_array_2.type == tensor_image_array.type


def test_image_array_pickle(tmp_path: Path, png_uris):
    # Note: this test will only fail in PyArrow 12.0.0. It was fixed in 13.0.0.
    uri_array = ImageURIArray.from_uris(png_uris)
    encoded_array = uri_array.read_uris()
    tensor_array = pa.FixedShapeTensorArray.from_numpy_ndarray(
        np.random.random((10, 1, 1, 4)).astype(np.uint8)
    )
    tensor_array = pa.ExtensionArray.from_storage(
        FixedShapeImageTensorType(pa.uint8(), tensor_array.type.shape),
        tensor_array.storage,
    )

    arrays = [uri_array, encoded_array, tensor_array]
    for arr in arrays:
        data = pickle.dumps(arr)
        arr2 = pickle.loads(data)
        assert arr == arr2


def _scalar_value(scalar: pa.Scalar | None):
    assert isinstance(scalar, pa.Scalar)
    return scalar.as_py()


def test_statistics_accumulator_int32_with_null():
    # Matches the Rust StatisticsAccumulator doctest.
    acc = StatisticsAccumulator(pa.int32())
    acc.update(pa.array([1, None, 3], type=pa.int32()))
    stats = acc.statistics()

    assert isinstance(stats, Statistics)
    assert stats.null_count == 1
    assert stats.nan_count is None
    assert stats.negative_nan_count is None
    assert stats.item_nulls is None
    assert _scalar_value(stats.min) == 1
    assert _scalar_value(stats.max) == 3
    assert isinstance(stats.buffer_memory, int)
    assert stats.buffer_memory > 0
    # statistics() does not consume the accumulator.
    assert _scalar_value(acc.statistics().max) == 3


def test_statistics_accumulator_float_nan_sign():
    negative_nan = math.copysign(float("nan"), -1.0)
    acc = StatisticsAccumulator(pa.float64())
    acc.update(
        pa.array([2.0, float("nan"), negative_nan, None, -7.0], type=pa.float64())
    )
    stats = acc.statistics()

    assert stats.null_count == 1
    assert stats.nan_count == 2
    assert stats.negative_nan_count == 1
    assert stats.item_nulls is None
    assert _scalar_value(stats.min) == -7.0
    assert _scalar_value(stats.max) == 2.0


def test_statistics_accumulator_list_item_nulls():
    values = pa.array([[1, None, 5], [None, 3]], type=pa.list_(pa.int32()))
    acc = StatisticsAccumulator(values.type)
    acc.update(values)
    stats = acc.statistics()

    assert stats.null_count == 0
    assert stats.item_nulls == 2
    assert stats.nan_count is None
    assert stats.negative_nan_count is None
    assert _scalar_value(stats.min) == 1
    assert _scalar_value(stats.max) == 5


def test_statistics_accumulator_batches_accumulate():
    acc = StatisticsAccumulator(pa.int32())
    acc.update(pa.array([5, 3], type=pa.int32()))
    first = acc.statistics()
    assert _scalar_value(first.min) == 3
    assert _scalar_value(first.max) == 5
    assert first.null_count == 0
    first_bytes = first.buffer_memory

    acc.update(pa.array([1, None, 7], type=pa.int32()))
    stats = acc.statistics()
    assert _scalar_value(stats.min) == 1
    assert _scalar_value(stats.max) == 7
    assert stats.null_count == 1
    assert stats.buffer_memory > first_bytes


def test_statistics_accumulator_dtype_mismatch():
    acc = StatisticsAccumulator(pa.int32())
    with pytest.raises(ValueError, match="Type mismatch"):
        acc.update(pa.array([1.0], type=pa.float64()))
    stats = acc.statistics()
    assert stats.null_count == 0
    assert stats.min is None
    assert stats.max is None


def test_statistics_accumulator_finish_consumes():
    acc = StatisticsAccumulator(pa.int32())
    acc.update(pa.array([4], type=pa.int32()))
    stats = acc.finish()
    assert _scalar_value(stats.min) == 4
    assert _scalar_value(stats.max) == 4
    with pytest.raises(ValueError, match="consumed"):
        acc.update(pa.array([5], type=pa.int32()))
    with pytest.raises(ValueError, match="consumed"):
        acc.statistics()


def test_statistics_accumulator_bfloat16_numeric_order():
    # 1.0 is bytes 80 3f and 2.0 is bytes 00 40, so byte order reverses them.
    acc = StatisticsAccumulator(BFloat16Type())
    assert "lance.bfloat16" in repr(acc)
    assert "FixedSizeBinary" not in repr(acc)
    acc.update(bfloat16_array([1.0, 2.0]))
    stats = acc.statistics()

    assert stats.min is not None
    assert stats.max is not None
    assert stats.min.type == BFloat16Type()
    assert stats.max.type == BFloat16Type()
    assert stats.min.as_py() == BFloat16(1.0)
    assert stats.max.as_py() == BFloat16(2.0)
    assert stats.nan_count == 0
    assert stats.negative_nan_count == 0


def test_statistics_accumulator_bfloat16_nan_excluded():
    negative_nan = math.copysign(float("nan"), -1.0)
    acc = StatisticsAccumulator(BFloat16Type())
    acc.update(bfloat16_array([1.0, float("nan"), negative_nan, None, 2.0]))
    stats = acc.statistics()

    assert stats.null_count == 1
    assert stats.nan_count == 2
    assert stats.negative_nan_count == 1
    assert stats.min is not None
    assert stats.max is not None
    assert stats.min.as_py() == BFloat16(1.0)
    assert stats.max.as_py() == BFloat16(2.0)


def test_statistics_accumulator_bfloat16_rejects_plain_binary():
    plain = pa.array(
        [bytes([0x80, 0x3F]), bytes([0x00, 0x40])],
        type=pa.binary(2),
    )
    bf16_acc = StatisticsAccumulator(BFloat16Type())
    with pytest.raises(ValueError, match="Type mismatch"):
        bf16_acc.update(plain)

    binary_acc = StatisticsAccumulator(pa.binary(2))
    with pytest.raises(ValueError, match="Type mismatch"):
        binary_acc.update(bfloat16_array([1.0, 2.0]))


def test_statistics_accumulator_fixed_size_binary_keeps_byte_order():
    # Unsigned byte order: 00 40 sorts below 80 3f.
    values = pa.array(
        [bytes([0x80, 0x3F]), bytes([0x00, 0x40])],
        type=pa.binary(2),
    )
    acc = StatisticsAccumulator(pa.binary(2))
    acc.update(values)
    stats = acc.statistics()

    assert stats.nan_count is None
    assert _scalar_value(stats.min) == bytes([0x00, 0x40])
    assert _scalar_value(stats.max) == bytes([0x80, 0x3F])


def _bfloat16_nested(kind: str, values: list[float | None]):
    storage = bfloat16_array(values)
    if kind == "fixed_size_list":
        return pa.FixedSizeListArray.from_arrays(storage, len(values))
    offset_type = pa.int32() if kind == "list" else pa.int64()
    offsets = pa.array([0, len(values)], type=offset_type)
    if kind == "list":
        return pa.ListArray.from_arrays(offsets, storage)
    return pa.LargeListArray.from_arrays(offsets, storage)


def _plain_binary_nested(kind: str, values: list[bytes]):
    storage = pa.array(values, type=pa.binary(2))
    if kind == "fixed_size_list":
        return pa.FixedSizeListArray.from_arrays(storage, len(values))
    offset_type = pa.int32() if kind == "list" else pa.int64()
    offsets = pa.array([0, len(values)], type=offset_type)
    if kind == "list":
        return pa.ListArray.from_arrays(offsets, storage)
    return pa.LargeListArray.from_arrays(offsets, storage)


@pytest.mark.parametrize("kind", ["fixed_size_list", "list", "large_list"])
def test_statistics_accumulator_nested_bfloat16_numeric_order(kind: str):
    # 1.0 is bytes 80 3f and 2.0 is bytes 00 40, so byte order reverses them.
    values = _bfloat16_nested(kind, [1.0, 2.0])
    acc = StatisticsAccumulator(values.type)
    acc.update(values)
    stats = acc.statistics()

    assert stats.min is not None
    assert stats.max is not None
    assert stats.min.type == BFloat16Type()
    assert stats.max.type == BFloat16Type()
    assert stats.min.as_py() == BFloat16(1.0)
    assert stats.max.as_py() == BFloat16(2.0)
    assert stats.nan_count == 0
    assert stats.negative_nan_count == 0


@pytest.mark.parametrize("kind", ["fixed_size_list", "list", "large_list"])
def test_statistics_accumulator_nested_bfloat16_nan_excluded(kind: str):
    negative_nan = math.copysign(float("nan"), -1.0)
    values = _bfloat16_nested(kind, [1.0, float("nan"), negative_nan, 2.0])
    acc = StatisticsAccumulator(values.type)
    acc.update(values)
    stats = acc.statistics()

    assert stats.nan_count == 2
    assert stats.negative_nan_count == 1
    assert stats.min is not None
    assert stats.max is not None
    assert stats.min.type == BFloat16Type()
    assert stats.max.type == BFloat16Type()
    assert stats.min.as_py() == BFloat16(1.0)
    assert stats.max.as_py() == BFloat16(2.0)


@pytest.mark.parametrize("kind", ["fixed_size_list", "list", "large_list"])
def test_statistics_accumulator_nested_bfloat16_rejects_plain_binary(kind: str):
    bf16_values = _bfloat16_nested(kind, [1.0, 2.0])
    plain_values = _plain_binary_nested(
        kind, [bytes([0x80, 0x3F]), bytes([0x00, 0x40])]
    )

    bf16_acc = StatisticsAccumulator(bf16_values.type)
    with pytest.raises(ValueError, match="Type mismatch"):
        bf16_acc.update(plain_values)

    binary_acc = StatisticsAccumulator(plain_values.type)
    with pytest.raises(ValueError, match="Type mismatch"):
        binary_acc.update(bf16_values)
    binary_acc.update(plain_values)
    stats = binary_acc.statistics()
    assert stats.nan_count is None
    assert _scalar_value(stats.min) == bytes([0x00, 0x40])
    assert _scalar_value(stats.max) == bytes([0x80, 0x3F])
