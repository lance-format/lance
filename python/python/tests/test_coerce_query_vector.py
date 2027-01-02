# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Tests for query vector coercion and scanner input validation."""

import lance
import numpy as np
import pyarrow as pa
import pytest
from lance._dataset.scanner import VectorSearchQuery, _coerce_query_vector


class TestCoerceQueryVectorInvalidTypes:
    """Non-vector inputs should raise TypeError, not numpy ValueError."""

    def test_string_raises_typeerror(self):
        with pytest.raises(TypeError, match="query vector must be list-like"):
            _coerce_query_vector("not a vector")

    def test_integer_raises_typeerror(self):
        with pytest.raises(
            TypeError, match="Query vectors should be an array of floats"
        ):
            _coerce_query_vector(42)

    def test_object_raises_typeerror(self):
        """A random object that is not array-like should raise TypeError."""

        class NotAVector:
            pass

        with pytest.raises(
            TypeError, match="Query vectors should be an array of floats"
        ):
            _coerce_query_vector(NotAVector())

    def test_none_raises_typeerror(self):
        with pytest.raises(
            TypeError, match="Query vectors should be an array of floats"
        ):
            _coerce_query_vector(None)


@pytest.mark.parametrize(
    "value",
    [
        [1.0, 2.0, 3.0],
        (1.0, 2.0, 3.0),
        np.array([1.0, 2.0, 3.0]),
        pa.array([1.0, 2.0, 3.0]),
        pa.array([1, 2, 3]),
        pa.chunked_array([[1.0, 2.0, 3.0]]),
    ],
    ids=["list", "tuple", "numpy", "pa_float", "pa_int", "pa_chunked"],
)
def test_valid_vector_inputs(value):
    result, dim = _coerce_query_vector(value)
    assert isinstance(result, pa.FloatingPointArray)
    assert dim == 3


@pytest.mark.parametrize("contiguous", [False, True], ids=["strided", "contiguous"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_coerce_numpy_batch_owns_values(contiguous, dtype):
    matrix = np.array([[1, 9, np.nan], [2, 9, 3]], dtype=dtype)[::-1, ::2]
    if contiguous:
        matrix = np.ascontiguousarray(matrix)
    query, dim = _coerce_query_vector(matrix)

    matrix[:] = 0
    assert dim == 2
    assert query.equals(pa.array([[2, 3], [1, None]], type=pa.list_(pa.float32())))


@pytest.mark.parametrize("target", [pa.float32(), pa.float64()])
def test_list_batch_matches_individual_queries(target):
    rows = [[1, 2.5, None], [0.0, float("nan"), 1.0 + 2**-24]]
    query, dim = _coerce_query_vector(rows, target_element_type=target)

    assert dim == 3
    assert query.type == pa.list_(target)
    for vector, row in zip(query, rows):
        expected, _ = _coerce_query_vector(row, target_element_type=target)
        assert vector.values.equals(expected)


def test_float64_batch_matches_individual_queries_with_strict_numpy_errors():
    matrix = np.array([[1e100, 1e-80], [-1e100, 1.0 + 2**-24]], dtype=np.float64)
    with np.errstate(all="raise"):
        query, _ = _coerce_query_vector(matrix)
        for vector, row in zip(query, matrix):
            assert vector.values.equals(_coerce_query_vector(row)[0])


QUERIES = [[1, 0], [0, 1]]


@pytest.fixture(
    params=[
        pytest.param((query_type, layout), id=f"{type_id}-{layout}")
        for query_type, type_id in [
            (pa.list_(pa.int32()), "list"),
            (pa.large_list(pa.float32()), "large_list"),
            (pa.list_(pa.float64(), 2), "fixed_size_list"),
            (pa.fixed_shape_tensor(pa.float32(), [2]), "tensor"),
        ]
        for layout in ("array", "slice", "chunked")
    ]
    + [
        pytest.param((pa.list_(pa.int32(), 2), "offset"), id="fixed_size_list-offset"),
        pytest.param((pa.list_(pa.int32(), 2), "prefix"), id="fixed_size_list-prefix"),
    ]
)
def arrow_queries(request):
    query_type, layout = request.param
    if layout == "array":
        return pa.array(QUERIES, type=query_type)
    if layout == "offset":
        return pa.array(
            [[16777217, 0], *QUERIES, [16777217, 0]], type=query_type
        ).slice(1, 2)
    if layout == "prefix":
        return pa.array([*QUERIES, [16777217, 0]], type=query_type).slice(0, 2)

    padded = pa.array([[9, 9], *QUERIES, [8, None]], type=query_type)
    if layout == "slice":
        return padded.slice(1, 2)
    return pa.chunked_array([padded.slice(1, 1), padded.slice(2, 1)])


def test_coerce_arrow_query_vectors(arrow_queries):
    result, dim = _coerce_query_vector(arrow_queries)
    reference = pa.array(QUERIES, type=arrow_queries.type)
    if isinstance(reference, pa.FixedShapeTensorArray):
        reference = reference.storage
    assert result.type.value_type == pa.float32()
    assert type(result.type) is type(reference.type)
    if isinstance(reference, pa.FixedSizeListArray):
        assert isinstance(result, pa.FixedSizeListArray)
        assert result.type.list_size == 2
    assert len(result) == 2
    assert result.to_pylist() == reference.to_pylist()
    assert dim == 2


def test_coerce_query_vector_rejects_matrix_tensors():
    matrices = pa.array(QUERIES, type=pa.fixed_shape_tensor(pa.float32(), [1, 2]))
    with pytest.raises(TypeError, match="query vector must be list-like"):
        _coerce_query_vector(matrices)


def test_float64_query_keeps_small_integer_batches_compact():
    queries = pa.array([[1, 2], [3, 4]], type=pa.list_(pa.int32()))
    batch, _ = _coerce_query_vector(queries, target_element_type=pa.float64())
    assert batch.type.value_type == pa.float32()
    assert batch.to_pylist() == queries.to_pylist()


def test_coerce_fixed_size_list_slice_rejects_inexact_float32():
    query = pa.array([[1, 0], [16777217, 0]], type=pa.list_(pa.int32(), 2))
    with pytest.raises(pa.ArrowInvalid, match="16777217"):
        _coerce_query_vector(query.slice(1, 1))


def test_coerce_fixed_size_list_slice_preserves_nulls_and_field():
    field = pa.field("coordinate", pa.int32(), metadata={"unit": "pixels"})
    query = pa.array([[9, 9], [1, 0], None, [0, 1]], type=pa.list_(field, 2))

    result, dim = _coerce_query_vector(query.slice(1, 2))

    assert dim == 2
    assert result.to_pylist() == [[1, 0], None]
    assert result.type.value_field.equals(
        field.with_type(pa.float32()), check_metadata=True
    )


@pytest.fixture
def vector_dataset(tmp_path):
    vector_type = pa.list_(pa.float32(), 2)
    return lance.write_dataset(
        pa.table(
            {
                "id": [1, 2, 3, 4],
                "vector": pa.array([[1, 0], [2, 0], [0, 2], [0, 1]], type=vector_type),
                "refine": pa.array([[2, 0], [1, 0], [0, 1], [0, 2]], type=vector_type),
            }
        ),
        tmp_path / "vectors",
        max_rows_per_file=2,
    )


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_nearest_snapshots_mapped_batch(vector_dataset, tmp_path, dtype):
    path = tmp_path / "queries.npy"
    np.save(path, np.array(QUERIES, dtype=dtype))
    queries = np.load(path, mmap_mode="r+")
    scanner = vector_dataset.scanner(
        columns=["id", "_distance"],
        nearest={"column": "vector", "q": queries, "k": 1, "use_index": False},
    )
    queries[:] = 0
    assert scanner.to_table().to_pydict() == {
        "query_index": [0, 1],
        "id": [1, 4],
        "_distance": [0.0, 0.0],
    }


@pytest.mark.parametrize(
    "list_type",
    [pa.list_, pa.large_list, lambda field: pa.list_(field, 2)],
    ids=["list", "large_list", "fixed_size_list"],
)
def test_float16_arrow_batch_on_float32_vectors(vector_dataset, list_type):
    field = pa.field("coordinate", pa.float16(), metadata={"unit": "pixels"})
    rows = np.array([[9, 9], *QUERIES, [8, 8]], dtype=np.float16)
    query = pa.array(list(rows), type=list_type(field)).slice(1, 2)
    nearest = {"column": "vector", "q": query, "k": 1, "use_index": False}
    result = vector_dataset.to_table(columns=["id", "_distance"], nearest=nearest)
    assert result.to_pydict() == {
        "query_index": [0, 1],
        "id": [1, 4],
        "_distance": [0.0, 0.0],
    }

    nullable = pa.array(
        [rows[0], [np.float16(np.nan), None], None, rows[-1]], type=list_type(field)
    ).slice(1, 2)
    widened, dim = _coerce_query_vector(nullable, target_element_type=pa.float32())
    assert dim == 2
    assert widened.type.value_field.equals(
        field.with_type(pa.float32()), check_metadata=True
    )
    assert np.isnan(widened[0].values[0].as_py())
    assert widened[0].values[1].as_py() is None
    assert not widened[1].is_valid


@pytest.mark.parametrize("values", [QUERIES[0], QUERIES], ids=["single", "batch"])
def test_nearest_series_with_integer_labels(vector_dataset, values):
    import pandas as pd

    query = pd.Series(values, index=[4, 5])
    options = {"column": "vector", "k": 1, "use_index": False}
    expected = vector_dataset.to_table(nearest={**options, "q": values})
    actual = vector_dataset.to_table(nearest={**options, "q": query})
    assert actual.equals(expected)


@pytest.mark.parametrize("query_type", [pa.float16(), pa.float32(), pa.float64()])
@pytest.mark.parametrize("kind", ["array", "chunked", "scalar", "series"])
@pytest.mark.parametrize("column_type", [pa.float16(), pa.float32(), pa.float64()])
def test_nearest_casts_single_query_to_column(tmp_path, column_type, query_type, kind):
    vectors = np.array([[0, 0], [1, 3], [4, 0], [2, 2]], np.float64)
    values = np.array([1.5, 2], query_type.to_pandas_dtype())
    storage = pa.array(vectors.ravel().astype(column_type.to_pandas_dtype()))
    dataset = lance.write_dataset(
        pa.table({"vector": pa.FixedSizeListArray.from_arrays(storage, 2)}), tmp_path
    )
    query = pa.array(values)
    if kind == "chunked":
        query = pa.chunked_array([query.slice(0, 1), query.slice(1)])
    elif kind == "scalar":
        query = pa.FixedSizeListArray.from_arrays(query, 2)[0]
    elif kind == "series":
        query = pytest.importorskip("pandas").Series(values)

    result = dataset.to_table(
        columns=["_distance"],
        nearest={"column": "vector", "q": query, "k": 4, "use_index": False},
        with_row_id=True,
    )

    # All values are exact in every float type, so NumPy gives the exact answer.
    expected = ((vectors - values) ** 2).sum(axis=1)
    order = np.argsort(expected)
    assert result["_rowid"].to_pylist() == order.tolist()
    assert result["_distance"].to_pylist() == expected[order].tolist()


@pytest.mark.parametrize("as_filter", [False, True], ids=["nearest", "filter"])
@pytest.mark.parametrize("kind", ["array", "chunked", "scalar", "series"])
def test_uint8_column_drops_fraction_of_double_query(tmp_path, kind, as_filter):
    vectors = np.array([[1, 0], [0, 0], [3, 0], [7, 0]], np.uint8)
    storage = pa.array(vectors.ravel())
    dataset = lance.write_dataset(
        pa.table(
            {
                "vector": pa.FixedSizeListArray.from_arrays(storage, 2),
                "text": ["word"] * 4,
            }
        ),
        tmp_path,
    )
    # Just below 1, but 1 as a Float32.
    values = np.array([1 - 2**-26, 0])
    assert values.astype(np.float32)[0] == 1
    query = pa.array(values)
    if kind == "chunked":
        query = pa.chunked_array([query.slice(0, 1), query.slice(1)])
    elif kind == "scalar":
        query = pa.FixedSizeListArray.from_arrays(query, 2)[0]
    elif kind == "series":
        query = pytest.importorskip("pandas").Series(values)

    # NumPy also drops the fraction, so the query is [0, 0].
    expected = np.unpackbits(vectors ^ values.astype(np.uint8), axis=1).sum(axis=1)
    options = {"column": "vector", "q": query, "metric": "hamming", "use_index": False}
    if as_filter:
        dataset.create_scalar_index("text", "INVERTED")
        result = dataset.to_table(
            columns=["text"],
            full_text_query="word",
            filter=VectorSearchQuery(**options, k=1),
            prefilter=True,
            with_row_id=True,
        )
        assert result["_rowid"].to_pylist() == [int(expected.argmin())]
    else:
        result = dataset.to_table(
            columns=["_distance"], nearest={**options, "k": 4}, with_row_id=True
        )
        assert result["_rowid"].to_pylist() == expected.argsort().tolist()
        assert result["_distance"].to_pylist() == np.sort(expected).tolist()


@pytest.mark.parametrize(
    "query_type",
    [pa.list_(pa.float32()), pa.large_list(pa.float32()), pa.list_(pa.float32(), 2)],
    ids=["list", "large_list", "fixed_size_list"],
)
def test_nearest_with_one_arrow_list_scalar(vector_dataset, query_type):
    query = pa.array(QUERIES, type=query_type)[1]
    result = vector_dataset.to_table(
        nearest={"column": "vector", "q": query, "k": 1, "use_index": False}
    )
    assert result["id"].to_pylist() == [4]
    assert "query_index" not in result.column_names


def test_batch_search_with_arrow_queries(vector_dataset, arrow_queries):
    options = {"column": "vector", "k": 2, "use_index": False}
    reference = pa.array(QUERIES, type=arrow_queries.type)
    expected = vector_dataset.scanner(
        columns=["id"], with_row_id=True, nearest={**options, "q": reference}
    ).to_table()
    actual = vector_dataset.scanner(
        columns=["id"], with_row_id=True, nearest={**options, "q": arrow_queries}
    ).to_table()
    assert actual.equals(expected)
    assert actual["query_index"].to_pylist() == [0, 0, 1, 1]
    assert actual["id"].to_pylist() == [1, 2, 4, 3]
    assert actual["_distance"].to_pylist() == [0.0, 1.0, 0.0, 1.0]


@pytest.mark.parametrize(
    "query_type",
    [pa.list_(pa.float32()), pa.large_list(pa.float32()), pa.list_(pa.float32(), 2)],
    ids=["list", "large_list", "fixed_size_list"],
)
def test_scanner_snapshots_only_the_query_slice(vector_dataset, query_type):
    values = np.zeros((64, 2), dtype=np.float32)
    values[:2] = QUERIES
    values[10:12] = QUERIES
    queries = pa.FixedSizeListArray.from_arrays(values.ravel(), 2).cast(query_type)
    scanner = vector_dataset.scanner(
        nearest={
            "column": "vector",
            "q": queries.slice(10, 2),
            "k": 1,
            "use_index": False,
            "refine_column": "refine",
            "refine_q": queries.slice(0, 2),
            "refine_metric": "l2",
            "refine_factor": 2,
        }
    )
    assert scanner.to_table()["id"].to_pylist() == [2, 3]

    values[:] = 0
    for name in ("q", "refine_q"):
        saved = scanner._snapshot["_nearest"][name]
        assert saved.to_pylist() == QUERIES
        assert saved.values.buffers()[1].size == values[:2].nbytes


@pytest.mark.parametrize(
    "list_type",
    [pa.list_, pa.large_list, lambda t: pa.list_(t, 2)],
    ids=["list", "large_list", "fixed_size_list"],
)
@pytest.mark.parametrize(
    ("element_type", "first", "nearby", "outside"),
    [
        pytest.param(pa.float64(), 1.0, 1.0 + 2**-26, 0.0, id="double"),
        pytest.param(pa.int64(), 1_700_000_000, 1_700_000_001, 2**53 + 1, id="integer"),
    ],
)
def test_arrow_query_batches_preserve_float64_precision(
    tmp_path, list_type, element_type, first, nearby, outside
):
    # Each pair is distinct in Float64 but rounds to the same Float32 value.
    dataset = lance.write_dataset(
        pa.table(
            {
                "id": [1, 2],
                "vector": pa.array(
                    [[first, 0], [nearby, 0]], type=pa.list_(pa.float64(), 2)
                ),
            }
        ),
        tmp_path / "float64_vectors",
        max_rows_per_file=1,
    )
    # Casting the slice must not inspect an integer outside Float64's exact range.
    queries = pa.array(
        [[outside, 0], [nearby, 0], [first, 0], [outside, 0]],
        type=list_type(element_type),
    ).slice(1, 2)
    options = {"column": "vector", "k": 1, "use_index": False}
    individual = pa.concat_tables(
        [
            dataset.scanner(
                columns=["id"], nearest={**options, "q": query.values}
            ).to_table()
            for query in queries
        ]
    )
    chunked = pa.chunked_array([queries.slice(0, 1), queries.slice(1, 1)])
    for q in (queries, chunked):
        batch = dataset.scanner(columns=["id"], nearest={**options, "q": q}).to_table()
        assert batch["query_index"].to_pylist() == [0, 1]
        assert batch["id"].to_pylist() == [2, 1]
        assert batch.drop_columns(["query_index"]).equals(individual)


@pytest.fixture(params=[False, True], ids=["flat", "ivf-flat"])
def float64_dataset(tmp_path, request):
    low = 100_000_000.0
    vectors = [[low, 0.0], [low + 1.0, 0.0]]
    # Enough vectors to train a one-partition IVF_FLAT index.
    vectors += [[low + 20.0 * i, 0.0] for i in range(2, 64)]
    dataset = lance.write_dataset(
        pa.table(
            {
                "id": list(range(len(vectors))),
                "vector": pa.array(vectors, type=pa.list_(pa.float64(), 2)),
            }
        ),
        tmp_path / "float64_vectors",
    )
    if request.param:
        dataset.create_index("vector", "IVF_FLAT", num_partitions=1)
    return dataset


@pytest.mark.parametrize(
    "kind",
    ["list", "integer-list", "numpy", "arrow"],
)
def test_nearest_on_float64_vectors(float64_dataset, kind):
    values = [100_000_001.0, 0.0]
    if kind == "integer-list":
        values = [int(value) for value in values]
    elif kind == "numpy":
        values = np.array(values, dtype=np.float64)
    elif kind == "arrow":
        values = pa.array(values, type=pa.float64())
    result = float64_dataset.to_table(
        columns=["id", "_distance"],
        nearest={"column": "vector", "q": values, "k": 1, "nprobes": 1},
    )
    assert result.to_pydict() == {"id": [1], "_distance": [0.0]}


@pytest.mark.parametrize("kind", ["list", "numpy", "strided-numpy", "arrow"])
def test_batch_nearest_on_float64_vectors(float64_dataset, kind):
    values = [[100_000_000.0, 0.0], [100_000_001.0, 0.0]]
    if kind == "numpy":
        values = np.array(values, dtype=np.float64)
    elif kind == "strided-numpy":
        backing = np.zeros((2, 4), dtype=np.float64)
        backing[:, ::2] = values
        values = backing[:, ::2]
    elif kind == "arrow":
        values = pa.array(values, type=pa.list_(pa.float64(), 2))
    scanner = float64_dataset.scanner(
        columns=["id", "_distance"],
        nearest={"column": "vector", "q": values, "k": 1, "nprobes": 1},
    )
    if isinstance(values, np.ndarray):
        # The scanner must own its inputs even when no dtype conversion is needed.
        values[:] = 0.0
    assert scanner.to_table().to_pydict() == {
        "query_index": [0, 1],
        "id": [0, 1],
        "_distance": [0.0, 0.0],
    }


def test_multivector_search_on_float64_vectors(tmp_path):
    vectors = [[[1.0, 0.0], [0.0, 2.0]], [[1.0 + 2**-26, 0.0], [0.0, 2.0]]]
    dataset = lance.write_dataset(
        pa.table(
            {
                "id": [0, 1],
                "vector": pa.array(vectors, type=pa.list_(pa.list_(pa.float64(), 2))),
            }
        ),
        tmp_path / "float64_multivectors",
    )
    result = dataset.to_table(
        columns=["id", "_distance"],
        nearest={"column": "vector", "q": vectors[1], "k": 1, "use_index": False},
    )
    assert result.to_pydict() == {"id": [1], "_distance": [0.0]}


def test_batch_binary_search_with_large_list_queries(tmp_path):
    vectors = pa.array([[1, 0], [3, 0], [0, 3], [0, 1]], type=pa.list_(pa.uint8(), 2))
    dataset = lance.write_dataset(
        pa.table({"id": [1, 2, 3, 4], "vector": vectors}),
        tmp_path / "binary_vectors",
        max_rows_per_file=2,
    )
    query = pa.array(QUERIES, type=pa.large_list(pa.uint8()))
    options = {"column": "vector", "k": 2, "metric": "hamming", "use_index": False}
    expected = dataset.scanner(
        columns=["id"], nearest={**options, "q": QUERIES}
    ).to_table()
    actual = dataset.scanner(columns=["id"], nearest={**options, "q": query}).to_table()
    assert actual.equals(expected)
    assert actual["id"].to_pylist() == [1, 2, 4, 3]


def test_multivector_search_with_arrow_queries(tmp_path, arrow_queries):
    dataset = lance.write_dataset(
        pa.table(
            {
                "id": [1, 2],
                "vector": pa.array(
                    [[[1, 0], [0, 1]], [[-1, 0], [0, -1]]],
                    type=pa.list_(pa.list_(pa.float32(), 2)),
                ),
            }
        ),
        tmp_path / "multivectors",
        max_rows_per_file=1,
    )
    options = {"column": "vector", "k": 1, "metric": "cosine", "use_index": False}
    expected = dataset.scanner(
        columns=["id"], nearest={**options, "q": QUERIES}
    ).to_table()
    actual = dataset.scanner(
        columns=["id"], nearest={**options, "q": arrow_queries}
    ).to_table()
    assert actual.equals(expected)
    assert actual.column_names == ["id", "_distance"]
    assert actual["id"].to_pylist() == [1]


def test_refine_with_arrow_queries(vector_dataset, arrow_queries):
    options = {
        "column": "vector",
        "q": QUERIES,
        "k": 1,
        "use_index": False,
        "refine_column": "refine",
        "refine_metric": "l2",
        "refine_factor": 2,
    }
    reference = pa.array(QUERIES, type=arrow_queries.type)
    expected = vector_dataset.scanner(
        columns=["id"], with_row_id=True, nearest={**options, "refine_q": reference}
    ).to_table()
    actual = vector_dataset.scanner(
        columns=["id"], with_row_id=True, nearest={**options, "refine_q": arrow_queries}
    ).to_table()
    assert actual.equals(expected)
    assert actual["query_index"].to_pylist() == [0, 1]
    assert actual["id"].to_pylist() == [2, 3]


@pytest.mark.parametrize(
    "query,message",
    [
        pytest.param(
            pa.array([], type=pa.list_(pa.float32())),
            "must have non-zero length",
            id="empty",
        ),
        pytest.param(
            pa.array([None, [1, 0]], type=pa.list_(pa.float32(), 2)),
            "vectors must be non-null",
            id="null_vector",
        ),
        pytest.param(
            pa.array(
                [[9, 9], [1, 0], None, [0, 1]], type=pa.list_(pa.int32(), 2)
            ).slice(1, 2),
            "vectors must be non-null",
            id="null_vector_in_slice",
        ),
        pytest.param(
            pa.array([[1, None]], type=pa.large_list(pa.float32())),
            "values must be non-null",
            id="null_coordinate",
        ),
        pytest.param(
            pa.array([[1, 0], [1]], type=pa.large_list(pa.float32())),
            r"query dim\(1\).*vector dim\(2\) at query index 1",
            id="ragged",
        ),
        pytest.param(
            pa.array([[1, 0, 0]], type=pa.list_(pa.float32(), 3)),
            r"dim\(3\).*dim\(2\)",
            id="wrong_dimension",
        ),
    ],
)
def test_rejects_invalid_arrow_query_vectors(vector_dataset, query, message):
    nearest = {"column": "vector", "q": query, "k": 1, "use_index": False}
    with pytest.raises(ValueError, match=message):
        vector_dataset.scanner(nearest=nearest)
    with pytest.raises(ValueError, match=message):
        vector_dataset._ds.scanner(nearest=nearest)


@pytest.mark.parametrize(
    "query",
    [
        np.array([3, -2], dtype=np.int8),
        np.array([3, -2], dtype=np.int64),
        [3, -2],
        pa.array([3, -2], type=pa.int8()),
    ],
    ids=["numpy_int8", "numpy_int64", "list", "pa_int8"],
)
def test_nearest_on_int8_vectors(int8_dataset, query):
    result = int8_dataset.to_table(
        columns=["id"], nearest={"column": "vector", "q": query, "k": 2}
    )
    assert result["id"].to_pylist() == [2, 1]
    assert result["_distance"].to_pylist() == [1.0, 13.0]

    batch = int8_dataset.to_table(
        columns=["id"],
        nearest={"column": "vector", "q": np.array([query, [-5, 4]]), "k": 1},
    )
    assert batch["query_index"].to_pylist() == [0, 1]
    assert batch["id"].to_pylist() == [2, 3]


@pytest.fixture
def int8_dataset(tmp_path):
    return lance.write_dataset(
        pa.table(
            {
                "id": [1, 2, 3],
                "vector": pa.array(
                    [[0, 0], [3, -1], [-5, 4]], type=pa.list_(pa.int8(), 2)
                ),
            }
        ),
        tmp_path / "int8_vectors",
        max_rows_per_file=2,
    )


@pytest.mark.parametrize("contiguous", [False, True], ids=["strided", "contiguous"])
def test_int8_batch_owns_values(contiguous):
    matrix = np.array([[-128, 0, 127], [3, 0, -2]], dtype=np.int8)[::-1, ::2]
    if contiguous:
        matrix = np.ascontiguousarray(matrix)
    query, dim = _coerce_query_vector(matrix, target_element_type=pa.int8())
    matrix[:] = 0

    assert dim == 2
    assert query.equals(pa.array([[3, -2], [-128, 127]], type=pa.list_(pa.int8())))


@pytest.mark.parametrize(
    "queries",
    [
        pa.array([[3, -2], [-5, 4]], type=pa.list_(pa.int64())),
        pa.array([[3, -2], [-5, 4]], type=pa.list_(pa.int64(), 2)),
        np.array([[3, -2], [-5, 4]], dtype=np.float32),
        np.array([[3, -2], [-5, 4]], dtype=np.int8),
    ],
    ids=[
        "arrow_list_int64",
        "arrow_fixed_size_list_int64",
        "numpy_float32_matrix",
        "numpy_int8_matrix",
    ],
)
def test_batch_nearest_on_int8_vectors(int8_dataset, queries):
    batch = int8_dataset.to_table(
        columns=["id"], nearest={"column": "vector", "q": queries, "k": 1}
    )
    assert batch["query_index"].to_pylist() == [0, 1]
    assert batch["id"].to_pylist() == [2, 3]


@pytest.mark.parametrize(
    "query",
    [
        [0.5, 1.0],
        [127.000001, 0],
        np.array([127.000001, 0], dtype=np.float64),
        np.array([128, 0], dtype=np.int64),
        pa.array([127.000001, 0], type=pa.float64()),
        [[127.000001, 0], [0, 0]],
        pa.array([[127.000001, 0]], type=pa.list_(pa.float64())),
    ],
    ids=[
        "list_fraction",
        "list_fraction_above_range",
        "numpy_float64_fraction_above_range",
        "numpy_int64_out_of_range",
        "arrow_float64_fraction_above_range",
        "nested_list_fraction_above_range",
        "arrow_list_float64_fraction_above_range",
    ],
)
def test_nearest_on_int8_vectors_rejects_inexact_query(int8_dataset, query):
    # The values are checked before any rounding to Float32, which would turn
    # 127.000001 into 127.
    with pytest.raises(pa.ArrowInvalid):
        int8_dataset.to_table(nearest={"column": "vector", "q": query, "k": 1})
