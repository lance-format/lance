# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

from pathlib import Path
from unittest.mock import Mock

import lance
import numpy as np
import pyarrow as pa
import pytest
from lance.arrow import BFloat16Type, bfloat16_array

torch = pytest.importorskip("torch")

from lance.indices import IndicesBuilder  # noqa: E402
from lance.torch import preferred_device  # noqa: E402
from lance.torch.distance import dot_distance, l2_distance  # noqa: E402
from lance.torch.kmeans import KMeans  # noqa: E402
from lance.util import validate_vector_index  # noqa: E402
from lance.vector import (  # noqa: E402
    compute_partitions,
    one_pass_assign_ivf_pq_on_accelerator,
    one_pass_train_ivf_pq_on_accelerator,
    train_ivf_centroids_on_accelerator,
    train_pq_codebook_on_accelerator,
)


def test_kmeans():
    arr = np.array(range(128)).reshape(-1, 8).astype(np.float32)
    # These duplicate centroids reproduce the empty clusters that made this test
    # depend on random initialization before empty-cluster recovery was fixed.
    centroids = torch.from_numpy(arr[[5, 5, 13, 13]])
    kmeans = KMeans(4, centroids=centroids, device="cpu")
    kmeans.fit(arr)

    cluster_ids = kmeans.transform(arr)
    _, cnts = torch.unique(cluster_ids, return_counts=True)
    assert (cnts >= 1).all() and (cnts <= 8).all()
    assert len(cnts) == 4  # all cluster has data


@pytest.mark.parametrize(
    "centroids,expected",
    [
        (None, [[4.5, 0.5]]),
        (torch.tensor([[0.0, 2.0], [8.0, 0.0]]), [[0, 1], [9, 0]]),
    ],
    ids=["random", "preset"],
)
def test_kmeans_fit_reversed_numpy_vectors(centroids, expected):
    data = np.array([[0, 0], [0, 2], [8, 0], [10, 0]], dtype="f")[::-1]
    model = KMeans(
        len(expected), centroids=centroids, seed=1, max_iters=1, device="cpu"
    )
    model.fit(data)
    assert model.centroids.tolist() == expected


def test_kmeans_transform_reversed_numpy_vectors():
    data = np.eye(2, dtype="f")[::-1]
    model = KMeans(2, centroids=torch.eye(2), device="cpu")
    assert model.transform(data).tolist() == [1, 0]
    # Even a C-contiguous single row can retain a negative stride.
    assert model.transform(data[:1]).tolist() == [1]


def test_kmeans_fit_sliced_fixed_size_list():
    data = np.array([[-10, 0], [0, 0], [0, 2], [8, 0], [10, 0], [20, 0]], dtype="f")
    vectors = pa.FixedSizeListArray.from_arrays(data.ravel(), 2)
    model = KMeans(
        2, centroids=torch.from_numpy(data[[1, 3]]), device="cpu", max_iters=1
    )

    model.fit(vectors.slice(1, 4))

    assert model.centroids.tolist() == [[0, 1], [9, 0]]


def test_kmeans_float64_centroid_precision():
    # These meter coordinates are distinct in float64 but occupy one float32 bin.
    rows = torch.tensor(
        [[6000000.0], [6000000.0625], [6000000.125], [6000000.1875]],
        dtype=torch.float64,
    )
    model = KMeans(2, centroids=rows[[0, 2]], max_iters=1, device="cpu")

    # The regression is in the centroid update, outside the distance kernel.
    with torch._dynamo.config.patch(disable=True):
        model.fit(rows)
        assignments = model.transform(rows)

    expected = torch.stack([rows[:2].mean(0), rows[2:].mean(0)])
    assert torch.equal(model.centroids, expected)
    assert assignments.tolist() == [0, 0, 1, 1]


@pytest.mark.parametrize(
    "kind,pa_type,torch_dtype",
    [
        ("fsl", pa.float16(), torch.float16),
        ("fsl", BFloat16Type(), torch.bfloat16),
        ("fsl", pa.float32(), torch.float32),
        ("fsl", pa.float64(), torch.float64),
        ("fst", pa.float32(), torch.float32),
    ],
    ids=["fsl-f16", "fsl-bf16", "fsl-f32", "fsl-f64", "fst-f32"],
)
def test_kmeans_fit_skips_null_arrow_vectors(kind, pa_type, torch_dtype):
    raw = [-10, 0, 0, 0, 999, 999, 0, 2, 8, 0, 888, 888, 10, 0, 20, 0]
    values = (
        bfloat16_array(raw)
        if isinstance(pa_type, BFloat16Type)
        else pa.array(raw, type=pa_type)
    )
    mask = pa.array([False, False, True, False, False, True, False, False])
    vectors = pa.FixedSizeListArray.from_arrays(values, 2, mask=mask)
    if kind == "fst":
        vectors = pa.FixedShapeTensorArray.from_storage(
            pa.fixed_shape_tensor(pa_type, [2]), vectors
        )
    centroids = torch.tensor([[0, 0], [8, 0]], dtype=torch_dtype)
    model = KMeans(2, centroids=centroids, device="cpu", max_iters=1)

    model.fit(vectors.slice(1, 6))

    assert model.centroids.dtype == torch_dtype
    assert model.centroids.tolist() == [[0, 1], [9, 0]]


def test_kmeans_fit_all_null_arrow_vectors():
    vectors = pa.FixedSizeListArray.from_arrays(
        pa.array([1, 0, 0, 1], type=pa.float32()), 2, mask=pa.array([True, True])
    )
    preset = torch.eye(2)
    model = KMeans(2, centroids=preset.clone(), device="cpu", max_iters=2)
    model.fit(vectors)
    assert torch.equal(model.centroids, preset)

    with pytest.raises(ValueError, match="no finite vectors"):
        KMeans(2, seed=0, device="cpu", max_iters=2).fit(vectors)


def test_kmeans_float16_total_distance():
    # Each squared distance fits in float16, but their sum does not.
    data = torch.tensor([[128, 0], [-128, 0], [0, 128], [0, -128]], dtype=torch.float16)
    model = KMeans(1, centroids=torch.zeros_like(data[:1]), max_iters=3, device="cpu")

    model.fit(data)

    assert model.total_distance == 65536
    assert model.centroids.dtype == torch.float16


@pytest.mark.parametrize(
    "default_dtype", [torch.float16, torch.bfloat16], ids=["float16", "bfloat16"]
)
def test_kmeans_low_precision_default_dtype(default_dtype):
    centers = torch.tensor([[-20.0], [20.0]], dtype=torch.float32)
    model = KMeans(2, metric="dot", centroids=centers.sign(), max_iters=1, device="cpu")
    # Accumulation happens outside the compiled distance kernel.
    model.dist_func = dot_distance.__wrapped__
    data = centers.repeat(4096, 1)

    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(default_dtype)
        model.fit(data)
    finally:
        torch.set_default_dtype(previous_dtype)

    torch.testing.assert_close(model.centroids, centers)
    assert model.total_distance == -19 * len(data)


def test_kmeans_dot_updates_centroids_for_large_norm_vectors():
    # For vectors with norm > 1 the dot distance (1 - x.y) sums to a negative
    # value, which must not be treated as converged before the first update.
    centers = np.array([[10, 0], [0, 10], [-10, -10]], dtype=np.float32)
    noise = np.random.default_rng(0).normal(scale=0.5, size=(300, 2))
    data = np.repeat(centers, 100, axis=0) + noise.astype(np.float32)
    # One initial centroid per blob, so no cluster empties out.
    initial = torch.from_numpy(data[[0, 100, 200]].copy())

    kmeans = KMeans(3, metric="dot", centroids=initial, device="cpu")
    kmeans.fit(data)

    blob_means = torch.from_numpy(data.reshape(3, 100, 2).mean(axis=1))
    assert torch.allclose(kmeans.centroids, blob_means, atol=1e-4)


@pytest.mark.parametrize(
    "metric,expected",
    [("L2", "l2"), ("euclidean", "l2"), ("COSINE", "cosine"), ("Dot", "dot")],
)
def test_kmeans_normalizes_metric(metric, expected):
    kmeans = KMeans(4, metric=metric, device="cpu")
    assert kmeans.metric == expected
    assert kmeans.dist_func is (dot_distance if expected == "dot" else l2_distance)


def test_torch_kmeans_accept_torch_device(tmp_path: Path):
    values = pa.array(np.array(range(128)).astype(np.float32))
    arr = pa.FixedSizeListArray.from_arrays(values, 8)
    tbl = pa.Table.from_arrays([arr], ["vector"])
    ds = lance.write_dataset(tbl, tmp_path)
    # Not raising exception if pass a `torch.device()` directly
    train_ivf_centroids_on_accelerator(
        ds,
        "vector",
        2,
        metric_type="L2",
        accelerator=torch.device("cpu"),
    )


@pytest.mark.parametrize("column", ["my vector", "vector-1", "my`vector"])
def test_accelerator_ivf_with_quoted_column_name(tmp_path: Path, column):
    values = np.random.default_rng(0).standard_normal(600 * 8).astype(np.float32)
    vectors = pa.FixedSizeListArray.from_arrays(pa.array(values), 8)
    ds = lance.write_dataset(pa.table({column: vectors}), tmp_path / "source")
    assert ds.schema.field(column).nullable

    # 600 rows exceed the 2 * 256 training sample, so training samples them.
    _, kmeans = train_ivf_centroids_on_accelerator(
        ds, column, 2, metric_type="L2", accelerator=torch.device("cpu"), max_iters=2
    )
    partitions = compute_partitions(
        ds, column, kmeans, dst_dataset_uri=tmp_path / "partitions"
    )
    assert lance.dataset(partitions).count_rows() == 600


@pytest.mark.parametrize("nulls", ["struct", "vector", None])
@pytest.mark.parametrize("name", ["vector", "my.vector"])
def test_accelerated_index_of_nested_column(tmp_path, name, nulls):
    dim, num_rows = 8, 1000
    values = np.random.default_rng(0).standard_normal((num_rows, dim), dtype=np.float32)
    has_vector = np.arange(num_rows) % 7 != 3 if nulls else np.ones(num_rows, bool)
    vectors = pa.array(
        [
            None if nulls == "vector" and not has else value
            for value, has in zip(values.tolist(), has_vector)
        ],
        pa.list_(pa.float32(), dim),
    )
    # Only the field that holds the nulls is nullable.
    items = pa.StructArray.from_arrays(
        [vectors],
        fields=[pa.field(name, vectors.type, nullable=nulls == "vector")],
        mask=pa.array(~has_vector) if nulls == "struct" else None,
    )
    schema = pa.schema(
        [
            pa.field("id", pa.int64()),
            pa.field("item", items.type, nullable=nulls == "struct"),
        ]
    )
    table = pa.table([pa.array(range(num_rows)), items], schema=schema)
    ds = lance.write_dataset(table, tmp_path / "source")
    column = f"item.`{name}`" if "." in name else f"item.{name}"
    expected = np.flatnonzero(has_vector).tolist()
    accelerator = torch.device("cpu")

    builder = IndicesBuilder(ds, column)
    # 2 * 256 rows are a partial sample, which must leave out the null rows.
    ivf = builder.train_ivf(2, accelerator=accelerator)
    assert np.isfinite(np.stack(ivf.centroids.to_numpy(zero_copy_only=False))).all()
    partitions = lance.dataset(
        builder.assign_ivf_partitions(ivf, accelerator=accelerator)
    ).to_table()
    row_ids = ds.to_table(
        columns=[], filter=f"item.`{name}` is not null", with_row_id=True
    )
    assert sorted(partitions["row_id"].to_pylist()) == row_ids["_rowid"].to_pylist()

    ds = ds.create_index(
        column, "IVF_PQ", num_partitions=2, num_sub_vectors=4, accelerator=accelerator
    )
    query = {"column": column, "q": values[0], "nprobes": 2}
    hits = ds.to_table(nearest={**query, "k": num_rows}, columns=["id"])
    assert sorted(hits["id"].to_pylist()) == expected
    hits = ds.to_table(nearest={**query, "k": 5, "refine_factor": 200}, columns=["id"])
    distances = ((values - values[0]) ** 2).sum(axis=1)
    distances[~has_vector] = np.inf
    assert hits["id"].to_pylist() == np.argsort(distances)[:5].tolist()


def test_sampled_partitions_keep_source_row_ids(tmp_path):
    centroids = torch.arange(6, dtype=torch.float32).reshape(-1, 1)
    vectors = pa.FixedSizeListArray.from_arrays(centroids.flatten().numpy(), 1)
    ds = lance.write_dataset(
        pa.table({"vector": vectors}), tmp_path / "source", max_rows_per_file=2
    )
    # Each source vector is its own centroid, so its partition identifies the row.
    row_ids = ds.to_table(columns=[], with_row_id=True)["_rowid"]
    partitions = compute_partitions(
        ds,
        "vector",
        KMeans(6, centroids=centroids, device="cpu"),
        batch_size=2,
        dst_dataset_uri=tmp_path / "partitions",
        sample_size=4,
    )
    rows = lance.dataset(partitions).to_table()
    assert rows.num_rows == 4
    assert rows["row_id"].equals(row_ids.take(rows["partition"]))


def test_partition_assignment_ignores_distributed_rank(tmp_path, monkeypatch):
    vectors = pa.FixedSizeListArray.from_arrays(
        pa.array(np.arange(32, dtype=np.float32)), 2
    )
    ds = lance.write_dataset(
        pa.table({"vector": vectors}), tmp_path / "source", max_rows_per_file=4
    )
    row_ids = sorted(ds.to_table(columns=[], with_row_id=True)["_rowid"].to_pylist())

    # As in rank 0 of a two-process torchrun job. Index builds are single-node,
    # so every row must still be assigned.
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda *_: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda *_: 0)

    ivf = KMeans(2, centroids=torch.tensor([[0.0, 0.0], [30.0, 30.0]]), device="cpu")
    partitions = compute_partitions(
        ds, "vector", ivf, batch_size=4, dst_dataset_uri=tmp_path / "partitions"
    )
    assigned = lance.dataset(partitions).to_table()["row_id"].to_pylist()
    assert sorted(assigned) == row_ids

    pq = [KMeans(2, centroids=torch.tensor([[0.0], [1.0]]), device="cpu")] * 2
    codes_uri, _ = one_pass_assign_ivf_pq_on_accelerator(
        ds,
        "vector",
        "l2",
        "cpu",
        ivf,
        pq,
        dst_dataset_uri=tmp_path / "codes",
        batch_size=4,
    )
    assigned = lance.dataset(codes_uri).to_table()["row_id"].to_pylist()
    assert sorted(assigned) == row_ids


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("num_rows", [300, 900])
def test_accelerated_index_build_ignores_distributed_rank(
    tmp_path, monkeypatch, rank, num_rows
):
    # Training for two partitions samples 512 rows, so 900 rows are sampled and
    # 300 rows are read in full. All rows are in one fragment, which leaves
    # nothing for rank 1 if the training reads are sharded.
    dim = 4
    values = np.random.default_rng(0).standard_normal((num_rows, dim), dtype=np.float32)
    table = pa.table(
        {
            "id": np.arange(num_rows),
            "vector": pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), dim),
        }
    )
    ds = lance.write_dataset(table, tmp_path / "source")

    # As in one process of a two-process torchrun job.
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda *_: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda *_: rank)

    ds = ds.create_index(
        "vector",
        "IVF_PQ",
        num_partitions=2,
        num_sub_vectors=2,
        accelerator=torch.device("cpu"),
    )

    query = {"column": "vector", "q": values[0], "nprobes": 2}
    hits = ds.to_table(nearest={**query, "k": num_rows}, columns=["id"])
    assert sorted(hits["id"].to_pylist()) == list(range(num_rows))
    hits = ds.to_table(
        nearest={**query, "k": 10, "refine_factor": num_rows}, columns=["id"]
    )
    expected = np.argsort(((values - values[0]) ** 2).sum(axis=1))[:10]
    assert hits["id"].to_pylist() == expected.tolist()


@pytest.mark.parametrize("scope", ["filter", "limit", "fragments"])
def test_accelerated_index_of_saved_scan_covers_every_row(tmp_path, scope):
    dim = 4
    values = np.random.default_rng(0).standard_normal(900 * dim).astype(np.float32)
    schema = pa.schema(
        [
            pa.field("id", pa.int64()),
            pa.field("vector", pa.list_(pa.float32(), dim), nullable=False),
        ]
    )
    table = pa.table(
        {
            "id": np.arange(900),
            "vector": pa.FixedSizeListArray.from_arrays(pa.array(values), dim),
        },
        schema=schema,
    )
    uri = tmp_path / "source"
    ds = lance.write_dataset(table, uri, max_rows_per_file=300)
    options = {
        "filter": {"filter": "id < 300"},
        "limit": {"limit": 300},
        "fragments": {"fragments": ds.get_fragments()[:1]},
    }[scope]
    view = lance.dataset(uri, default_scan_options=options)
    assert view.to_table().num_rows == 300
    row_ids = sorted(ds.to_table(columns=[], with_row_id=True)["_rowid"].to_pylist())

    # Like the CPU build, the index covers the dataset, not the saved scan.
    view.create_index(
        "vector",
        "IVF_PQ",
        num_partitions=2,
        num_sub_vectors=2,
        accelerator=torch.device("cpu"),
    )
    hits = lance.dataset(uri).to_table(
        nearest={"column": "vector", "q": values[:dim], "k": 900, "nprobes": 2},
        columns=["id"],
    )
    assert sorted(hits["id"].to_pylist()) == list(range(900))

    # IndicesBuilder.assign_ivf_partitions reads the dataset it was given.
    ivf = KMeans(2, centroids=torch.tensor([[0.0] * dim, [1.0] * dim]), device="cpu")
    partitions = compute_partitions(
        view, "vector", ivf, dst_dataset_uri=tmp_path / "partitions"
    )
    assigned = lance.dataset(partitions).to_table()["row_id"].to_pylist()
    assert sorted(assigned) == row_ids


def test_torch_kmeans_nans(tmp_path: Path):
    kmeans = KMeans(4, centroids=torch.rand(4, 8), device="cpu")
    values = np.arange(64).astype(np.float32)
    np.put(values, range(8, 16), np.nan)
    values = pa.array(values)
    fsl = pa.FixedSizeListArray.from_arrays(values, 8)

    part_ids = kmeans.transform(fsl)
    for idx, part_id in enumerate(part_ids):
        if idx == 1:
            assert part_ids[1] == -1
        else:
            assert part_ids[idx] != -1


def test_cosine_kmeans_with_non_unit_centroids():
    centroids = torch.tensor([[10.0, 0.0], [0.0, 0.1]])
    data = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])
    model = KMeans(2, metric="cosine", centroids=centroids, max_iters=1, device="cpu")

    model.fit(data)
    assert model.centroids[1].tolist() == [0.0, 1.0]


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32], ids=str)
def test_cosine_kmeans_ignores_row_length(dtype):
    # Cosine only compares directions, so the center lies halfway between the rows.
    data = torch.tensor([[100, 0], [0, 1]], dtype=dtype)
    centroids = torch.ones((1, 2), dtype=dtype)
    model = KMeans(1, metric="cosine", centroids=centroids, max_iters=1, device="cpu")

    model.fit(data)
    expected = torch.full((1, 2), 0.5**0.5, dtype=dtype)
    torch.testing.assert_close(model.centroids, expected)


def test_cosine_kmeans_with_float16_zero_centroid():
    data = torch.tensor([[0, 0], [1, 0], [0, 1], [0.8, 0.2]], dtype=torch.float16)
    model = KMeans(2, metric="cosine", centroids=data[:2], max_iters=1, device="cpu")

    model.fit(data)
    assert model.centroids.dtype == torch.float16
    assert torch.isfinite(model.centroids).all()
    assert (model.transform(data[1:]) >= 0).all()


@pytest.mark.gpu
@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
def test_kmeans_transform_cpu_centroids_on_accelerator(metric):
    centroids = torch.eye(2, device="cpu")
    model = KMeans(2, metric=metric, centroids=centroids)

    ids = model.transform(centroids.flip(0))

    assert ids.device.type == preferred_device().type
    assert ids.tolist() == [1, 0]
    assert model.centroids is centroids


@pytest.mark.parametrize("metric", ["l2", "dot"])
def test_kmeans_fit_with_inference_centroids(metric):
    with torch.inference_mode():
        centroids = torch.eye(2)
    model = KMeans(2, metric=metric, centroids=centroids, max_iters=1, device="cpu")
    vectors = torch.tensor(
        [[2.0, 0.0], [1.0, 0.25], [0.0, 2.0], [0.25, 1.0]], requires_grad=True
    )

    # Exercise autograd eagerly to avoid compiling kernels for four rows.
    with torch._dynamo.config.patch(disable=True):
        model.fit(vectors)

    torch.testing.assert_close(
        model.centroids, torch.tensor([[1.5, 0.125], [0.125, 1.5]])
    )
    model.centroids.sum().backward()
    torch.testing.assert_close(vectors.grad, torch.full_like(vectors, 0.5))


@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
def test_kmeans_transform_with_inference_centroids(metric):
    with torch.inference_mode():
        centroids = torch.eye(2)
    model = KMeans(2, metric=metric, centroids=centroids, device="cpu")
    vectors = torch.tensor([[0.0, 1.0], [1.0, 0.0]], requires_grad=True)

    ids = model.transform(vectors)
    assert ids.tolist() == [1, 0]
    vectors[ids].sum().backward()
    assert torch.equal(vectors.grad, torch.ones_like(vectors))


@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
def test_kmeans_transform_masked_vectors(metric):
    # The child values under a null list can still be valid embeddings.
    vectors = pa.FixedSizeListArray.from_arrays(
        pa.array([1, 0, 0, 1, 1, 0, 0, 1], type=pa.float32()),
        2,
        mask=pa.array([False, True, True, False]),
    )
    model = KMeans(2, metric=metric, centroids=torch.eye(2), device="cpu")

    assert model.transform(vectors.slice(1)).tolist() == [-1, -1, 1]
    assert model.transform(vectors.slice(1, 2)).tolist() == [-1, -1]


@pytest.mark.parametrize("as_tensor", [False, True])
def test_kmeans_transform_sliced_arrow_vectors(as_tensor):
    data = np.arange(80, dtype=np.float32).reshape(10, 8)
    if as_tensor:
        vectors = pa.FixedShapeTensorArray.from_numpy_ndarray(data)
    else:
        vectors = pa.FixedSizeListArray.from_arrays(pa.array(data.reshape(-1)), 8)
    kmeans = KMeans(3, centroids=torch.from_numpy(data[[0, 4, 8]]), device="cpu")

    expected = kmeans.transform(torch.from_numpy(data[4:7]))
    assert len(expected) == 3
    assert torch.equal(kmeans.transform(vectors.slice(4, 3)), expected)


@pytest.mark.parametrize("shape, values", [([2, 2], [[1, 2, 3, 4]]), ([2], [None])])
def test_kmeans_transform_rejects_matrix_or_null_tensor(shape, values):
    dtype = pa.fixed_shape_tensor(pa.float32(), shape)
    vectors = pa.FixedShapeTensorArray.from_storage(
        dtype, pa.array(values, type=dtype.storage_type)
    )
    model = KMeans(2, centroids=torch.eye(2), device="cpu")
    with pytest.raises(ValueError, match="non-null vectors"):
        model.transform(vectors)


def test_kmeans_rejects_unsupported_initialization():
    data = torch.tensor([[0.0], [1.0]])
    model = KMeans(2, init="kmeans++", max_iters=1, device="cpu")
    with pytest.raises(ValueError, match=r"kmeans\+\+.*random"):
        model.fit(data)


def test_kmeans_random_init_is_seeded():
    data = torch.arange(64 * 4, dtype=torch.float32).reshape(64, 4)

    def init(seed):
        kmeans = KMeans(16, seed=seed, device="cpu")
        kmeans._random_init(data)
        return kmeans.centroids

    first, second = init(7), init(7)
    assert torch.equal(first, second)
    assert not torch.equal(first, init(8))
    expected = data[np.random.default_rng(7).choice(len(data), 16)]
    assert torch.equal(first, expected)


def test_kmeans_random_init_skips_non_finite_rows():
    mixed = torch.tensor(
        [[float("nan"), float("nan")], [float("inf"), 0.0], [1.0, 0.0], [0.0, 1.0]]
    )
    for seed in (1, 3):
        assert not torch.isfinite(
            mixed[np.random.default_rng(seed).choice(len(mixed), 2)]
        ).all()
        model = KMeans(2, seed=seed, device="cpu")
        model._random_init(mixed)
        assert torch.isfinite(model.centroids).all()

    nan_data = torch.tensor([[float("nan"), float("nan")], [1.0, 0.0], [0.0, 1.0]])
    model = KMeans(2, seed=2, max_iters=3, device="cpu")
    model.fit(nan_data)
    assert torch.isfinite(model.centroids).all()

    # Fewer than k finite rows still sample with replacement instead of failing.
    model = KMeans(3, seed=3, max_iters=3, device="cpu")
    model.fit(nan_data)
    assert model.centroids.shape == (3, 2)
    assert torch.isfinite(model.centroids).all()

    all_bad = torch.tensor([[float("nan"), 1.0], [float("inf"), 0.0]])
    with pytest.raises(ValueError, match="no finite vectors"):
        KMeans(2, seed=0, max_iters=2, device="cpu").fit(all_bad)


@pytest.mark.parametrize("rows", [12, 40])
@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
def test_kmeans_fit_skips_infinite_rows(metric, rows):
    # Torch computes the L2 distances of small and large batches differently.
    clean = torch.from_numpy(
        np.random.default_rng(0).standard_normal((rows, 4)).astype(np.float32)
    )
    bad = clean[:3].clone()
    bad[0, 1] = float("inf")
    bad[1, 2] = float("-inf")
    bad[2] = torch.tensor([float("inf"), float("-inf"), 0.0, float("nan")])

    def fit(data):
        model = KMeans(
            2, metric=metric, centroids=clean[:2].clone(), max_iters=5, device="cpu"
        )
        model.fit(data)
        return model

    expected = fit(clean)
    actual = fit(torch.cat([bad, clean]))
    torch.testing.assert_close(actual.centroids, expected.centroids)
    assert actual.total_distance == pytest.approx(expected.total_distance)


def test_kmeans_fit_keeps_finite_rows_with_infinite_distance():
    # The squared distance does not fit in float16, but the row is valid.
    data = torch.tensor([[1000.0, 0.0], [1004.0, 0.0]], dtype=torch.float16)
    centroids = torch.zeros((1, 2), dtype=torch.float16)
    model = KMeans(1, centroids=centroids, max_iters=1, device="cpu")

    model.fit(data)
    assert model.centroids.tolist() == [[1002.0, 0.0]]


@pytest.mark.parametrize("accelerator", [None, torch.device("cpu")])
@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
def test_ivf_pq_leaves_out_infinite_rows(tmp_path: Path, metric, accelerator):
    values = np.random.default_rng(0).standard_normal((300, 4)).astype(np.float32)
    values[:5, 0] = np.inf
    values[5:10, 0] = -np.inf
    vectors = pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), 4)
    ds = lance.write_dataset(
        pa.table({"id": range(300), "vector": vectors}), tmp_path / "source"
    )
    if accelerator is not None:
        ivf_centroids, _, pq_codebook, _ = one_pass_train_ivf_pq_on_accelerator(
            ds, "vector", 2, metric, accelerator, num_sub_vectors=2
        )
        assert np.isfinite(ivf_centroids).all()
        assert np.isfinite(pq_codebook).all()

    ds = ds.create_index(
        "vector",
        "IVF_PQ",
        metric=metric,
        num_partitions=2,
        num_sub_vectors=2,
        accelerator=accelerator,
    )
    hits = ds.to_table(
        nearest={"column": "vector", "q": values[10], "k": 300, "nprobes": 2},
        columns=["id"],
    )
    assert sorted(hits["id"].to_pylist()) == list(range(10, 300))


@pytest.mark.parametrize("value", [np.inf, np.nan])
def test_ivf_pq_assignment_skips_batch_without_finite_rows(tmp_path: Path, value):
    values = np.ones((24, 4), dtype=np.float32)
    values[8:16, 0] = value
    vectors = pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), 4)
    ds = lance.write_dataset(pa.table({"vector": vectors}), tmp_path / "source")
    ivf = KMeans(1, metric="dot", centroids=torch.ones(1, 4), device="cpu")
    pq = [KMeans(1, centroids=torch.ones(1, 2), device="cpu")] * 2

    uri, _ = one_pass_assign_ivf_pq_on_accelerator(
        ds, "vector", "dot", "cpu", ivf, pq, tmp_path / "codes", batch_size=8
    )
    row_ids = lance.dataset(uri).to_table()["row_id"].to_pylist()
    assert sorted(row_ids) == [*range(8), *range(16, 24)]


@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
def test_accelerated_ivf_pq_with_four_bits(tmp_path: Path, metric):
    from lance._dataset.index import VectorIndexReader

    values = np.random.default_rng(0).standard_normal((600, 8)).astype(np.float32)
    vectors = pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), 8)
    ds = lance.write_dataset(pa.table({"vector": vectors}), tmp_path / "source")
    options = dict(metric=metric, num_partitions=2, num_sub_vectors=4, num_bits=4)

    accelerator = torch.device("cpu")
    ivf_centroids, ivf, pq_codebook, pq = one_pass_train_ivf_pq_on_accelerator(
        ds, "vector", 2, metric, accelerator, num_sub_vectors=4, num_bits=4
    )
    assert pq_codebook.shape == (4, 16, 2)
    uri, _ = one_pass_assign_ivf_pq_on_accelerator(
        ds, "vector", metric, accelerator, ivf, pq, num_bits=4
    )
    codes = lance.dataset(uri).to_table().sort_by("row_id")["__pq_code"].to_pylist()
    assert len(codes) == 600

    # The CPU build gives the same codes for the same centroids and codebook.
    ds = ds.create_index(
        "vector",
        "IVF_PQ",
        name="pq",
        ivf_centroids=ivf_centroids,
        pq_codebook=pq_codebook,
        **options,
    )
    reader = VectorIndexReader(ds, "pq")
    for partition in range(2):
        row_ids, stored = reader.read_partition(partition, with_vector=True).columns
        # The index stores the first byte of all rows, then the second one.
        stored = np.array(stored.to_pylist()).reshape(2, -1).T
        assert stored.tolist() == [codes[row_id] for row_id in row_ids.to_pylist()]

    ds = ds.create_index(
        "vector", "IVF_PQ", name="pq", replace=True, accelerator=accelerator, **options
    )
    assert len(ds.describe_indices()) == 1
    validate_vector_index(ds, "vector", refine_factor=20, sample_size=16)


def test_accelerated_ivf_pq_checks_options_before_training(tmp_path: Path, monkeypatch):
    train_ivf = Mock(side_effect=AssertionError("training must not run"))
    monkeypatch.setattr("lance.vector.train_ivf_centroids_on_accelerator", train_ivf)
    vectors = pa.array([[0.0] * 6] * 300, pa.list_(pa.float32(), 6))
    ds = lance.write_dataset(pa.table({"vector": vectors}), tmp_path / "source")
    options = dict(num_partitions=1, accelerator=torch.device("cpu"))
    with pytest.raises(ValueError, match="num_bits must be 4 or 8, got 5"):
        ds.create_index("vector", "IVF_PQ", num_sub_vectors=2, num_bits=5, **options)
    with pytest.raises(ValueError, match="num_sub_vectors must be divisible by 2"):
        ds.create_index("vector", "IVF_PQ", num_sub_vectors=3, num_bits=4, **options)
    for option in ("sample_rate", "max_iters"):
        with pytest.raises(ValueError, match=f"must be positive, got .*{option}=0"):
            ds.create_index(
                "vector", "IVF_PQ", num_sub_vectors=2, **{option: 0}, **options
            )


def test_accelerated_ivf_pq_uses_training_options(tmp_path: Path, monkeypatch):
    train_ivf = Mock(wraps=lance.vector.train_ivf_centroids_on_accelerator)
    monkeypatch.setattr("lance.vector.train_ivf_centroids_on_accelerator", train_ivf)
    train_pq = Mock(wraps=lance.vector.train_pq_codebook_on_accelerator)
    monkeypatch.setattr("lance.vector.train_pq_codebook_on_accelerator", train_pq)
    values = pa.array(np.random.default_rng(0).standard_normal(4000), pa.float32())
    table = pa.table({"vector": pa.FixedSizeListArray.from_arrays(values, 4)})
    options = dict(num_partitions=2, num_sub_vectors=2, accelerator=torch.device("cpu"))
    # The size of the training sample does not fit in a uint8.
    options.update(num_bits=np.uint8(4), sample_rate=np.uint8(20), max_iters=3)

    # Neither an empty dataset nor train=False has anything to train.
    empty = lance.write_dataset(table.slice(0, 0), tmp_path / "empty")
    ds = lance.write_dataset(table, tmp_path / "source")
    for dataset in (empty, ds):
        dataset.create_index("vector", "IVF_PQ", train=False, **options)
        assert [index.name for index in dataset.describe_indices()] == ["vector_idx"]
    train_ivf.assert_not_called()

    ds.create_index("vector", "IVF_PQ", replace=True, **options)
    for train in (train_ivf, train_pq):
        assert train.call_args.kwargs["sample_rate"] == 20
        assert train.call_args.kwargs["max_iters"] == 3
    residuals = train_pq.call_args.args[0]
    assert lance.dataset(residuals).count_rows() == 16 * 20

    loader = Mock(wraps=lance.torch.data.LanceDataset)
    monkeypatch.setattr("lance.torch.data.LanceDataset", loader)
    _, trained = train_pq_codebook_on_accelerator(
        residuals,
        "l2",
        "cpu",
        2,
        num_bits=np.uint8(4),
        sample_rate=np.uint8(20),
        max_iters=3,
    )
    assert loader.call_args.kwargs["samples"] == 16 * 20
    assert [kmeans.max_iters for kmeans in trained] == [3, 3]


def test_accelerated_ivf_pq_accepts_narrow_integers(tmp_path: Path):
    """The number of centroids and of bits in a code do not fit in a uint8."""
    values = pa.array(np.random.default_rng(0).standard_normal(512 * 32), pa.float32())
    table = pa.table({"vector": pa.FixedSizeListArray.from_arrays(values, 32)})
    ds = lance.write_dataset(table, tmp_path)
    options = dict(num_bits=np.uint8(8), sample_rate=np.uint8(2), max_iters=np.uint8(2))
    ds = ds.create_index(
        "vector",
        "IVF_PQ",
        num_partitions=1,
        num_sub_vectors=32,
        accelerator=torch.device("cpu"),
        **options,
    )
    pq = ds.stats.index_stats("vector_idx")["indices"][0]["sub_index"]
    assert (pq["nbits"], pq["num_sub_vectors"]) == (8, 32)


@pytest.mark.gpu
def test_create_ivf_pq_float64_on_accelerator(tmp_path: Path):
    values = pa.array(np.random.default_rng(0).standard_normal(512 * 16))
    arr = pa.FixedSizeListArray.from_arrays(values, 16)
    ds = lance.write_dataset(pa.Table.from_arrays([arr], ["vector"]), tmp_path)

    ds = ds.create_index(
        "vector",
        index_type="IVF_PQ",
        num_partitions=4,
        num_sub_vectors=4,
        accelerator=preferred_device().type,
    )

    validate_vector_index(ds, "vector", sample_size=16)


@pytest.mark.parametrize("metric", ["l2", "cosine"])
def test_accelerated_ivf_pq_uses_given_centroids(tmp_path: Path, monkeypatch, metric):
    rng = np.random.default_rng(123)
    centers = rng.standard_normal((8, 16)).astype(np.float32) * 3.0
    vectors = centers[rng.integers(0, 8, 320)]
    vectors = vectors + 0.25 * rng.standard_normal((320, 16)).astype(np.float32)
    vectors[0] = np.nan
    rows = [None if i == 1 else vectors[i].tolist() for i in range(320)]
    table = pa.table({"vector": pa.array(rows, pa.list_(pa.float32(), 16))})

    centroids = centers[:2]
    if metric == "cosine":
        centroids = centroids / np.linalg.norm(centroids, axis=1, keepdims=True)
    centroids_file = tmp_path / "centroids.npy"
    np.save(centroids_file, centroids)

    train_ivf = Mock(side_effect=AssertionError("IVF training must be skipped"))
    monkeypatch.setattr("lance.vector.train_ivf_centroids_on_accelerator", train_ivf)

    from_array = lance.write_dataset(table, tmp_path / "from_array")
    from_array.create_index(
        "vector",
        "IVF_PQ",
        metric=metric,
        num_sub_vectors=4,
        ivf_centroids=centroids,
        accelerator=torch.device("cpu"),
    )
    from_file = lance.write_dataset(table, tmp_path / "from_file")
    from_file.create_index(
        "vector",
        "IVF_PQ",
        metric=metric,
        num_sub_vectors=4,
        ivf_centroids_file=str(centroids_file),
        accelerator=torch.device("cpu"),
    )

    train_ivf.assert_not_called()
    for dataset in (from_array, from_file):
        stored = np.array(
            dataset.centroids(column="vector").to_pylist(), dtype=np.float32
        )
        np.testing.assert_array_equal(stored, centroids)
    validate_vector_index(from_array, "vector", sample_size=16)


def test_accelerated_ivf_pq_skips_training_when_model_given(
    tmp_path: Path, monkeypatch
):
    rng = np.random.default_rng(7)
    vectors = rng.standard_normal((300, 16)).astype(np.float32)
    table = pa.table({"vector": pa.FixedSizeListArray.from_arrays(vectors.ravel(), 16)})
    centroids = rng.standard_normal((2, 16)).astype(np.float32)
    codebook = rng.standard_normal((4, 256, 4)).astype(np.float32)

    skip_accel = Mock(side_effect=AssertionError("accelerator must be skipped"))
    monkeypatch.setattr("lance.vector.one_pass_train_ivf_pq_on_accelerator", skip_accel)
    monkeypatch.setattr(
        "lance.vector.one_pass_assign_ivf_pq_on_accelerator", skip_accel
    )

    dataset = lance.write_dataset(table, tmp_path / "both")
    dataset.create_index(
        "vector",
        "IVF_PQ",
        num_partitions=2,
        num_sub_vectors=4,
        ivf_centroids=centroids,
        pq_codebook=codebook,
        accelerator=torch.device("cpu"),
    )

    skip_accel.assert_not_called()
    stored = np.array(dataset.centroids(column="vector").to_pylist(), dtype=np.float32)
    np.testing.assert_array_equal(stored, centroids)


def test_accelerated_ivf_pq_requires_num_sub_vectors(tmp_path: Path, monkeypatch):
    vectors = np.random.default_rng(7).standard_normal((300, 16)).astype(np.float32)
    table = pa.table({"vector": pa.FixedSizeListArray.from_arrays(vectors.ravel(), 16)})
    dataset = lance.write_dataset(table, tmp_path / "missing_sub_vectors")

    train_accel = Mock(side_effect=AssertionError("training must not run"))
    monkeypatch.setattr(
        "lance.vector.one_pass_train_ivf_pq_on_accelerator", train_accel
    )

    with pytest.raises(ValueError, match="num_sub_vectors are required"):
        dataset.create_index(
            "vector",
            "IVF_PQ",
            num_partitions=2,
            accelerator=torch.device("cpu"),
        )
    train_accel.assert_not_called()


def test_accelerated_uncommitted_fragment_ids(tmp_path: Path, monkeypatch):
    from lance._dataset.index import VectorIndexReader
    from lance.indices import IndicesBuilder

    def read_row_ids(uri: str) -> list[int]:
        reader = VectorIndexReader(lance.dataset(uri), "vector_idx")
        row_ids = []
        for partition in range(2):
            row_ids.extend(reader.read_partition(partition)["_rowid"].to_pylist())
        return row_ids

    rng = np.random.default_rng(99)
    vectors = rng.standard_normal((600, 16)).astype(np.float32)
    vectors[0] = np.nan
    rows = [None if i == 300 else vectors[i].tolist() for i in range(600)]
    table = pa.table(
        {"id": np.arange(600), "vector": pa.array(rows, pa.list_(pa.float32(), 16))}
    )
    dataset = lance.write_dataset(table, tmp_path / "shared", max_rows_per_file=300)
    artifacts = IndicesBuilder(dataset, "vector").prepare_global_ivf_pq(
        2, 4, sample_rate=2, max_iters=2
    )

    assign_accel = Mock(
        side_effect=AssertionError("fragment build must assign in Rust")
    )
    monkeypatch.setattr(
        "lance.vector.one_pass_assign_ivf_pq_on_accelerator", assign_accel
    )

    first_segment = dataset.create_index_uncommitted(
        "vector",
        "IVF_PQ",
        name="vector_idx",
        num_partitions=2,
        num_sub_vectors=4,
        ivf_centroids=artifacts["ivf_centroids"],
        pq_codebook=artifacts["pq_codebook"],
        fragment_ids=[0],
        accelerator=torch.device("cpu"),
    )
    second_segment = dataset.create_index_uncommitted(
        "vector",
        "IVF_PQ",
        name="vector_idx",
        num_partitions=2,
        num_sub_vectors=4,
        ivf_centroids=artifacts["ivf_centroids"],
        pq_codebook=artifacts["pq_codebook"],
        fragment_ids=[1],
        accelerator=torch.device("cpu"),
    )
    merged_segment = dataset.merge_existing_index_segments(
        [first_segment, second_segment]
    )
    dataset.commit_existing_index_segments("vector_idx", "vector", [merged_segment])

    merged_row_ids = read_row_ids(dataset.uri)
    assert len(merged_row_ids) == 598
    assert len(set(merged_row_ids)) == 598
    query = {"column": "vector", "q": vectors[1], "k": 20, "nprobes": 2}
    result_ids = (
        lance.dataset(dataset.uri)
        .to_table(columns=["id"], nearest=query)["id"]
        .to_pylist()
    )
    assert len(result_ids) == 20
    assert len(set(result_ids)) == 20
    assert 1 in result_ids

    trained_dataset = lance.write_dataset(
        table, tmp_path / "trained", max_rows_per_file=300
    )
    with pytest.raises(ValueError, match="Unknown fragment id"):
        trained_dataset.create_index_uncommitted(
            "vector",
            "IVF_PQ",
            name="vector_idx",
            num_partitions=2,
            num_sub_vectors=4,
            ivf_centroids=artifacts["ivf_centroids"],
            pq_codebook=artifacts["pq_codebook"],
            fragment_ids=[999],
            accelerator=torch.device("cpu"),
        )
    trained_segment = trained_dataset.create_index_uncommitted(
        "vector",
        "IVF_PQ",
        name="vector_idx",
        num_partitions=2,
        num_sub_vectors=4,
        fragment_ids=[0],
        accelerator=torch.device("cpu"),
    )
    trained_dataset.commit_existing_index_segments(
        "vector_idx", "vector", [trained_segment]
    )

    trained_row_ids = read_row_ids(trained_dataset.uri)
    assert len(trained_row_ids) == 299
    assert {row_id >> 32 for row_id in trained_row_ids} == {0}
    assign_accel.assert_not_called()
