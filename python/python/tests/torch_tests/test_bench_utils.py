# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
import pytest

torch = pytest.importorskip("torch")
from lance.torch import preferred_device  # noqa: E402
from lance.torch.bench_utils import ground_truth, sort_tensors  # noqa: E402


def test_sort_tensor():
    ids = torch.tensor([[5, 7, 3, 9, 1], [10, 2, 4, 6, 8]], dtype=torch.float32)
    values = ids.clone()

    sorted_vals, sorted_ids = sort_tensors(values, ids, 3)

    assert torch.allclose(
        sorted_vals, torch.tensor([[1, 3, 5], [2, 4, 6]], dtype=torch.float32)
    )
    assert torch.allclose(
        sorted_ids, torch.tensor([[1, 3, 5], [2, 4, 6]], dtype=torch.float32)
    )


def test_sort_tensor_tied_neighbors():
    distances = torch.tensor([[4.0, 1.0, 3.0, 0.0, 1.0, 2.0]])
    ids = torch.tensor([[10, 11, 12, 13, 14, 15]])

    values, neighbors = sort_tensors(distances, ids, 2)

    assert values.tolist() == [[0.0, 1.0]]
    assert neighbors[0, 0].item() == 13
    assert neighbors[0, 1].item() in (11, 14)


@pytest.mark.parametrize("k", [True, None])
def test_sort_tensor_slice_stop(k):
    distances = torch.tensor([[3.0, 1.0, 2.0, 0.0]])
    ids = torch.tensor([[10, 11, 12, 13]])

    values, neighbors = sort_tensors(distances, ids, k)

    assert values.tolist() == [[0.0, 1.0, 2.0, 3.0][:k]]
    assert neighbors.tolist() == [[13, 11, 12, 10][:k]]


def test_ground_truth(tmp_path: Path):
    N = 1000
    NUM_QUERIES = 50
    DIM = 128
    K = 20

    device = "cpu"  # Github action friendly.
    # Keep the fixture independent of other tests that seed NumPy's global RNG.
    # This seed also keeps every top-20 boundary more than 8e-3 apart.
    rng = np.random.RandomState(4415)
    data = rng.rand(N, DIM).astype(np.float32)
    fsl = pa.FixedSizeListArray.from_arrays(data.reshape(-1), DIM)
    torch_data = torch.from_numpy(data).to(device)

    tbl = pa.Table.from_arrays([fsl], ["vec"])

    ds = lance.write_dataset(tbl, tmp_path)

    idx = rng.choice(N, NUM_QUERIES)
    keys = torch_data[idx, :]

    gt = ground_truth(ds, "vec", keys, k=K, batch_size=128, device=device)
    gt, _ = torch.sort(gt, dim=1)

    # Use direct float64 distances as an oracle, independent of pairwise_l2's
    # float32 matrix-multiplication reduction order.
    data64 = data.astype(np.float64)
    expected = []
    boundary_gaps = []
    for query in data64[idx]:
        distances = np.sum(np.square(data64 - query), axis=1)
        row_ids = np.argsort(distances, kind="stable")
        expected.append(np.sort(row_ids[:K]))
        boundary_gaps.append(distances[row_ids[K]] - distances[row_ids[K - 1]])

    assert min(boundary_gaps) > 8e-3, "fixture is too close to the top-k boundary"
    np.testing.assert_array_equal(np.stack(expected), gt.cpu().numpy())


def _write_low_precision_vectors(tmp_path, values, dtype, batch_size):
    from lance.arrow import bfloat16_array

    if dtype == "bfloat16":
        flat = bfloat16_array(values.ravel().tolist())
    else:
        flat = pa.array(values.ravel().astype(np.float16))
    column = pa.FixedSizeListArray.from_arrays(flat, values.shape[1])
    return lance.write_dataset(
        pa.table({"vec": column}), tmp_path, max_rows_per_file=batch_size
    )


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("batch_size", [1, 4])
def test_ground_truth_low_precision_l2(tmp_path, dtype, reverse, batch_size):
    # 1 and 1 + (1/64)**2 round to the same half-precision value;
    # 300**2 and 400**2 both overflow float16.
    values = np.array([[400, 0], [300, 0], [1, 1 / 64], [1, 0]], dtype=np.float32)
    if reverse:
        values = values[::-1]
    ds = _write_low_precision_vectors(tmp_path, values, dtype, batch_size)
    query = torch.tensor([[0, 0], [0, 1 / 64]], dtype=getattr(torch, dtype))

    ids = ground_truth(ds, "vec", query, k=3, batch_size=batch_size, device="cpu")

    # Compute the reference directly from differences, not the pairwise kernel.
    row_ids = ds.to_table(columns=[], with_row_id=True)["_rowid"].to_numpy()
    diff = values.astype(np.float64) - query.double().numpy()[:, None, :]
    expected = np.argsort(np.sum(diff**2, axis=2), axis=1)[:, :3]
    np.testing.assert_array_equal(ids.numpy(), row_ids[expected])


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("batch_size", [1, 4])
def test_ground_truth_low_precision_cosine(tmp_path, dtype, reverse, batch_size):
    # 200 * 400 overflows float16. The two nearly parallel candidates
    # also have indistinguishable norms in both half-precision formats.
    values = np.array([[400, 400], [256, 1], [256, 0], [0, 100]], dtype=np.float32)
    if reverse:
        values = values[::-1]
    ds = _write_low_precision_vectors(tmp_path, values, dtype, batch_size)
    query = torch.tensor([[200, 0], [0, 200]], dtype=getattr(torch, dtype))
    ids = ground_truth(
        ds, "vec", query, "cosine", k=3, batch_size=batch_size, device="cpu"
    )

    row_ids = ds.to_table(columns=[], with_row_id=True)["_rowid"].to_numpy()
    # The queries point along the two coordinate axes.
    vectors = values.astype(np.float64)
    scores = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    expected = np.argsort(-scores.T, axis=1)[:, :3]
    np.testing.assert_array_equal(ids.numpy(), row_ids[expected])


@pytest.mark.parametrize(
    "metric,rows", [("l2", [[64], [65], [67]]), ("cosine", [[200, 201], [200, 200]])]
)
def test_ground_truth_half_under_autocast(tmp_path, metric, rows):
    values = np.array(rows, dtype=np.float16)
    vec = pa.FixedSizeListArray.from_arrays(values.ravel(), values.shape[1])
    ds = lance.write_dataset(pa.table({"vec": vec}), tmp_path)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ids = ground_truth(
            ds, "vec", torch.from_numpy(values[1:2]), metric, k=1, device="cpu"
        )

    assert ids.tolist() == [[1]]


@pytest.mark.parametrize("metric", ["L2", "cosine"])
def test_ground_truth_does_not_save_batches_for_backward(tmp_path, metric):
    vec = pa.array([[1, 0], [1, 1], [0, 1]], type=pa.list_(pa.float32(), 2))
    ds = lance.write_dataset(pa.table({"vec": vec}), tmp_path, max_rows_per_file=2)
    row_ids = ds.to_table(columns=[], with_row_id=True)["_rowid"].to_pylist()
    query = torch.eye(2, requires_grad=True)
    saved = []

    def pack(tensor):
        saved.append(tensor.shape)
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        ids = ground_truth(ds, "vec", query, metric, k=1, batch_size=2, device="cpu")

    assert ids.tolist() == [[row_ids[0]], [row_ids[2]]]
    assert not saved
    query.sum().backward()
    assert torch.equal(query.grad, torch.ones_like(query))


@pytest.mark.parametrize("metric", ["L2", "cosine"])
@pytest.mark.parametrize("all_null", [False, True])
def test_ground_truth_excludes_null_vectors(tmp_path, metric, all_null):
    values = [None] * 4 if all_null else [[1, 0], None, [1, 1], [0, 1]]
    vec = pa.array(values, type=pa.list_(pa.float32(), 2))
    ds = lance.write_dataset(pa.table({"vec": vec}), tmp_path, max_rows_per_file=2)
    row_ids = ds.to_table(columns=[], with_row_id=True)["_rowid"].to_pylist()

    ids = ground_truth(ds, "vec", torch.eye(2), metric, k=4, batch_size=2, device="cpu")

    expected = [] if all_null else [row_ids[0], row_ids[2], row_ids[3]]
    assert ids.dtype == torch.int64
    assert ids.tolist() == [expected, expected[::-1]]


@pytest.mark.parametrize("step", [1, -1], ids=["original", "reversed_numpy"])
def test_ground_truth_scans_all_fragments_on_distributed_rank(
    tmp_path, monkeypatch, step
):
    data = np.eye(4, dtype=np.float32)
    vec = pa.FixedSizeListArray.from_arrays(data.ravel(), 4)
    ds = lance.write_dataset(pa.table({"vec": vec}), tmp_path, max_rows_per_file=2)
    row_ids = ds.to_table(columns=[], with_row_id=True)["_rowid"].to_pylist()

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)

    # Each query's nearest neighbor is itself, including those on the other shard.
    ids = ground_truth(ds, "vec", data[::step], k=1, device="cpu")
    assert ids.flatten().tolist() == row_ids[::step]


@pytest.mark.gpu
def test_ground_truth_float64_on_accelerator(tmp_path: Path):
    data = np.random.default_rng(0).standard_normal((256, 8))
    fsl = pa.FixedSizeListArray.from_arrays(data.reshape(-1), 8)
    ds = lance.write_dataset(pa.Table.from_arrays([fsl], ["vec"]), tmp_path)

    gt = ground_truth(
        ds, "vec", data[:4], k=1, batch_size=64, device=preferred_device().type
    )

    assert gt.reshape(-1).tolist() == [0, 1, 2, 3]
