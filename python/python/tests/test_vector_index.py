# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import inspect
import json
import logging
import os
import pickle
import platform
import random
import shutil
import string
import sys
import tempfile
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock

import lance
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from conftest import (
    ProgressRecorder,
    assert_progress_memory,
    progress_event_tags,
    stage_progress_values,
)
from lance import LanceDataset, LanceFragment
from lance._dataset.index import VectorIndexReader
from lance._dataset.scanner import ScannerBuilder, VectorSearchQuery
from lance.indices import IndexFileVersion, IndexScanStatistics, IndicesBuilder
from lance.query import MatchQuery, PhraseQuery
from lance.util import (  # noqa: E402
    _target_partition_size_to_num_partitions,
    validate_vector_index,
)
from lance.vector import vec_to_table  # noqa: E402


@pytest.mark.parametrize(
    "index_type,metric",
    [
        ("IVF_FLAT", "l2"),
        ("IVF_PQ", "cosine"),
        ("IVF_PQ", "dot"),
        ("IVF_SQ", "l2"),
        ("IVF_RQ", "cosine"),
        ("IVF_HNSW_FLAT", "l2"),
        ("IVF_HNSW_PQ", "cosine"),
        ("IVF_HNSW_PQ", "dot"),
        ("IVF_HNSW_SQ", "l2"),
        ("IVF_HNSW_RQ", "cosine"),
    ],
)
@pytest.mark.parametrize("raw_rust", [False, True])
@pytest.mark.parametrize("train", [False, True])
def test_create_index_rejects_unsupported_int8(
    tmp_path, monkeypatch, index_type, metric, raw_rust, train
):
    dataset = lance.write_dataset(
        pa.table({"v": pa.array([[1] * 8, None], pa.list_(pa.int8(), 8))}),
        tmp_path / "data.lance",
        max_rows_per_file=1,
    )
    trainer = Mock(side_effect=AssertionError("preflight must run before training"))
    monkeypatch.setattr("lance.vector.one_pass_train_ivf_pq_on_accelerator", trainer)
    with pytest.raises(ValueError, match=f"{index_type}.*{metric}.*Int8"):
        if raw_rust:
            dataset._ds.create_index(
                ["v"],
                index_type,
                None,
                False,
                train,
                None,
                {"metric_type": metric, "num_partitions": 1, "num_sub_vectors": 2},
            )
        else:
            dataset.create_index(
                "v",
                index_type,
                metric=metric,
                train=train,
                num_partitions=1,
                num_sub_vectors=2,
                accelerator="cuda",
            )
    trainer.assert_not_called()
    assert dataset.describe_indices() == []


@pytest.mark.parametrize("vectors", [[], [None], [None, []], [[[None]]]])
def test_create_index_rejects_int8_multivectors(tmp_path, vectors):
    dataset = lance.write_dataset(
        pa.table({"v": pa.array(vectors, pa.list_(pa.list_(pa.int8(), 1)))}),
        tmp_path / "data.lance",
    )
    with pytest.raises(ValueError, match="IVF_FLAT.*cosine.*Int8"):
        dataset.create_index("v", "IVF_FLAT", metric="cosine", num_partitions=1)


@pytest.mark.parametrize(
    "index_type,metric",
    [
        ("IVF_PQ", "l2"),
        ("IVF_RQ", "l2"),
        ("IVF_RQ", "dot"),
        ("IVF_HNSW_PQ", "l2"),
        ("IVF_HNSW_RQ", "l2"),
        ("IVF_HNSW_RQ", "dot"),
    ],
)
def test_create_index_supported_int8_definition(tmp_path, index_type, metric):
    dataset = lance.write_dataset(
        pa.table({"v": pa.array([[1] * 8, None], pa.list_(pa.int8(), 8))}),
        tmp_path / "data.lance",
        max_rows_per_file=1,
    )
    dataset.create_index(
        "v",
        index_type,
        metric=metric,
        num_partitions=2,
        num_sub_vectors=2,
        num_bits=4,
        train=False,
    )
    indices = dataset.describe_indices()
    assert len(indices) == 1
    assert indices[0].field_names == ["v"]
    assert dataset.stats.index_stats("v_idx")["num_indexed_rows"] == 0


@pytest.mark.parametrize(
    "index_type,metric",
    [
        ("IVF_PQ", "l2"),
        ("IVF_RQ", "l2"),
        ("IVF_RQ", "dot"),
        ("IVF_HNSW_PQ", "l2"),
        ("IVF_HNSW_RQ", "l2"),
        ("IVF_HNSW_RQ", "dot"),
    ],
)
@pytest.mark.parametrize("refine_factor", [None, 2])
@pytest.mark.parametrize("index_mode", ["complete", "appended"])
def test_query_supported_int8_index(
    tmp_path, index_type, metric, refine_factor, index_mode
):
    # Thirteen groups of near-identical vectors around well-separated centers of
    # equal norm. The five nearest rows of a query are then its own group for L2
    # and for dot, however the unseeded index training turns out. Every query has
    # values of both signs, so a query read with the wrong sign lands in another
    # group. Rows 60 to 65 share the last center: 60 to 63 are indexed, the null
    # row takes the place of 64, and 65 is the appended row.
    sign = np.array([[1, 1], [1, -1]])
    hadamard = np.kron(np.kron(sign, sign), sign)
    centers = np.concatenate([hadamard[1:], -hadamard[:6]]) * 48
    vectors = np.repeat(centers, [5] * 12 + [6], axis=0)
    noise = np.random.default_rng(13509).integers(-3, 4, size=vectors.shape)
    vectors = (vectors + noise).astype(np.int8)
    table = pa.table(
        {
            "id": np.arange(65),
            "vector": pa.array(vectors[:64].tolist() + [None], pa.list_(pa.int8(), 8)),
        }
    )
    dataset = lance.write_dataset(table, tmp_path / "ds", max_rows_per_file=33)
    dataset.create_index(
        "vector",
        index_type,
        metric=metric,
        num_partitions=2,
        num_sub_vectors=4,
        num_bits=4,
    )
    query_ids = [0, 1]
    if index_mode == "appended":
        dataset = lance.write_dataset(
            pa.table(
                {
                    "id": [65],
                    "vector": pa.array([vectors[65].tolist()], pa.list_(pa.int8(), 8)),
                }
            ),
            dataset.uri,
            mode="append",
        )
        query_ids[1] = 65
    queries = vectors[query_ids]
    nearest = {"metric": metric, "nprobes": 2, "refine_factor": refine_factor}
    for query_id, query in zip(query_ids, queries):
        scanner = dataset.scanner(
            columns=["id"],
            nearest={"column": "vector", "q": query, "k": 5, **nearest},
        )
        assert "ANNSubIndex" in scanner.explain_plan()
        actual = scanner.to_table()
        expected = dataset.to_table(
            columns=["id"],
            nearest={
                "column": "vector",
                "q": query,
                "k": 5,
                "metric": metric,
                "use_index": False,
            },
        )
        assert len(set(actual["id"].to_pylist()) & set(expected["id"].to_pylist())) >= 3
        if query_id == 65:
            # The appended row is not in the index, so only the scan of the
            # unindexed fragment can return it.
            assert 65 in actual["id"].to_pylist()
    _assert_batch_matches_single_queries(dataset, queries, k=5, nearest_kwargs=nearest)


@pytest.mark.parametrize("query_scale", [0.25, 4.0])
def test_dot_auto_probe_overrides(tmp_path, monkeypatch, query_scale):
    centroids = np.eye(16, dtype=np.float32)
    vectors = np.repeat(centroids, 16, axis=0)
    vectors *= np.tile(np.linspace(1, 2, 16, dtype=np.float32), 16)[:, None]
    vectors += (
        np.random.default_rng(2249).normal(0, 0.001, vectors.shape).astype(np.float32)
    )
    table = vec_to_table(vectors).append_column("id", pa.array(np.arange(len(vectors))))
    dataset = lance.write_dataset(table, tmp_path / "dot.lance", max_rows_per_file=32)
    dataset.create_index(
        "vector", "IVF_FLAT", metric="dot", num_partitions=16, ivf_centroids=centroids
    )
    query = centroids[0] * query_scale
    nearest = {"column": "vector", "q": query, "k": 10, "metric": "dot"}
    expected = set(np.argsort(-(vectors @ query))[:10].tolist())
    monkeypatch.setenv("LANCE_AUTO_PROBE_MARGIN", "0")
    monkeypatch.setenv("LANCE_AUTO_MIN_INITIAL_NPROBES", "2")
    monkeypatch.setenv("LANCE_AUTO_MAX_INITIAL_NPROBES", "2")
    captured = []
    result = dataset.scanner(
        columns=["id"], nearest=nearest, scan_stats_callback=captured.append
    ).to_table()
    assert set(result["id"].to_pylist()) == expected
    assert captured[0].all_counts["partitions_searched"] == 2
    # Python callbacks must expose the same nanosecond timings as native consumers.
    assert captured[0].all_times["index_search_time"] > 0
    assert captured[0].all_times["ANNSubIndexExec_elapsed_compute"] > 0

    # An initial cap must not prevent later probing when filters exhaust it.
    captured.clear()
    filtered = dataset.scanner(
        columns=["id"],
        nearest=nearest,
        filter="id >= 224",
        prefilter=True,
        scan_stats_callback=captured.append,
    ).to_table()
    assert len(filtered) == 10
    assert min(filtered["id"].to_pylist()) >= 224
    assert captured[0].all_counts["partitions_searched"] > 2
    assert captured[0].all_times["index_search_time"] > 0
    assert captured[0].all_times["ANNSubIndexExec_elapsed_compute"] > 0

    monkeypatch.setenv("LANCE_AUTO_PROBE_MARGIN", "invalid")
    with pytest.raises(pa.ArrowInvalid, match="LANCE_AUTO_PROBE_MARGIN"):
        dataset.to_table(columns=["id"], nearest=nearest)
    # Fixed budgets bypass Auto configuration, but an upper bound does not.
    fixed = dataset.to_table(columns=["id"], nearest={**nearest, "nprobes": 16})
    assert set(fixed["id"].to_pylist()) == expected
    with pytest.raises(pa.ArrowInvalid, match="LANCE_AUTO_PROBE_MARGIN"):
        dataset.to_table(columns=["id"], nearest={**nearest, "maximum_nprobes": 4})


@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
@pytest.mark.parametrize("k", [100, 101, 1000])
@pytest.mark.parametrize("segments", [1, 2])
def test_large_k_auto_probe_initial_budget(tmp_path, monkeypatch, metric, k, segments):
    rng = np.random.default_rng(2254)
    centroids = np.eye(16, dtype=np.float32)
    vectors = np.tile(np.repeat(centroids, 128, axis=0), (segments, 1))
    vectors += rng.normal(0, 0.001, vectors.shape).astype(np.float32)
    table = vec_to_table(vectors).append_column("id", pa.array(np.arange(len(vectors))))
    dataset = lance.write_dataset(
        table.slice(0, 2048), tmp_path / "ds.lance", max_rows_per_file=512
    )
    dataset.create_index(
        "vector", "IVF_FLAT", metric=metric, num_partitions=16, ivf_centroids=centroids
    )
    if segments == 2:
        dataset = lance.write_dataset(table.slice(2048), dataset.uri, mode="append")
        dataset.optimize.optimize_indices(num_indices_to_merge=0)
    assert dataset.stats.index_stats("vector_idx")["num_segments"] == segments
    # Distinct centroid scores make recall meaningful even after late expansion.
    query = np.linspace(1, 0.1, 16, dtype=np.float32)
    nearest = {
        "column": "vector",
        "q": query,
        "k": k,
        "metric": metric,
        "query_parallelism": 2,
    }
    if metric == "l2":
        distances = np.sum((vectors - query) ** 2, axis=1)
    elif metric == "cosine":
        distances = -(vectors @ query) / np.linalg.norm(vectors, axis=1)
    else:
        distances = -(vectors @ query)
    expected = set(np.argsort(distances)[:k].tolist())
    monkeypatch.setenv("LANCE_AUTO_PROBE_MARGIN", "0")
    monkeypatch.setenv("LANCE_AUTO_MIN_INITIAL_NPROBES", "2")
    monkeypatch.setenv("LANCE_AUTO_MAX_INITIAL_NPROBES", "2")

    def search(**options):
        captured = []
        result = dataset.scanner(
            columns=["id"], scan_stats_callback=captured.append, **options
        ).to_table()
        return result, captured[0].all_counts["partitions_searched"]

    # Assess recall with the calibrated defaults. The deliberately tiny override
    # below only guarantees enough results after late expansion, not full recall.
    with monkeypatch.context() as defaults:
        for variable in (
            "LANCE_AUTO_PROBE_MARGIN",
            "LANCE_AUTO_MIN_INITIAL_NPROBES",
            "LANCE_AUTO_MAX_INITIAL_NPROBES",
        ):
            defaults.delenv(variable)
        default, _ = search(nearest=nearest)
        assert len(set(default["id"].to_pylist()) & expected) / k >= 0.95

    # The initial cap applies on both sides of the k=100 profile boundary.
    result, partitions = search(nearest=nearest)
    assert len(result) == k
    if k <= 256:
        fixed, _ = search(nearest={**nearest, "nprobes": 2})
        assert partitions == 2 * segments
        assert set(result["id"].to_pylist()) == set(fixed["id"].to_pylist())
    else:
        # Two partitions hold fewer than k rows, so late probing continues.
        assert partitions > 2 * segments

    bounded, partitions = search(nearest={**nearest, "maximum_nprobes": 3})
    assert len(bounded) == min(k, 384 * segments)
    assert partitions == (2 if k <= 256 else 3) * segments

    # Filters and deletions that leave fewer than k rows in the initial budget
    # must not stop at the initial cap.
    small_k = min(k, 101)
    filtered, partitions = search(
        nearest={**nearest, "k": small_k}, filter="id % 8 = 0", prefilter=True
    )
    assert len(filtered) == small_k
    assert all(i % 8 == 0 for i in filtered["id"].to_pylist())
    assert partitions > 2 * segments
    bounded, partitions = search(
        nearest={**nearest, "k": small_k, "maximum_nprobes": 3},
        filter="id % 8 = 0",
        prefilter=True,
    )
    assert len(bounded) == 48 * segments
    assert all(i % 8 == 0 for i in bounded["id"].to_pylist())
    assert partitions == 3 * segments
    dataset.delete("id % 8 != 0")
    deleted, partitions = search(nearest={**nearest, "k": small_k})
    assert len(deleted) == small_k
    assert all(i % 8 == 0 for i in deleted["id"].to_pylist())
    assert partitions > 2 * segments

    # Caller minimums can exceed the learned initial cap, while caller maximums
    # bound both initial and late probing after deletions.
    minimum, partitions = search(
        nearest={**nearest, "k": small_k, "minimum_nprobes": 8}
    )
    assert len(minimum) == small_k
    assert partitions == 8 * segments
    bounded, partitions = search(nearest={**nearest, "maximum_nprobes": 2})
    assert len(bounded) == min(k, 32 * segments)
    assert partitions == 2 * segments
    monkeypatch.setenv("LANCE_AUTO_PROBE_MARGIN", "invalid")
    with pytest.raises(pa.ArrowInvalid, match="LANCE_AUTO_PROBE_MARGIN"):
        search(nearest=nearest)
    with pytest.raises(pa.ArrowInvalid, match="LANCE_AUTO_PROBE_MARGIN"):
        search(nearest={**nearest, "maximum_nprobes": 2})
    fixed, partitions = search(nearest={**nearest, "nprobes": 2})
    assert len(fixed) == min(k, 32 * segments)
    assert partitions == 2 * segments


@pytest.mark.parametrize(
    "index_type,index_options,dtype,refine_factor",
    [
        ("IVF_FLAT", {}, np.float32, None),
        ("IVF_PQ", {"num_sub_vectors": 16, "num_bits": 4}, np.float32, None),
        ("IVF_SQ", {}, np.float32, None),
        ("IVF_RQ", {"num_bits": 5}, np.float32, None),
        ("IVF_HNSW_FLAT", {}, np.float32, None),
        ("IVF_HNSW_PQ", {"num_sub_vectors": 16, "num_bits": 4}, np.float32, None),
        ("IVF_HNSW_SQ", {}, np.float32, None),
        ("IVF_HNSW_RQ", {"num_bits": 5}, np.float32, None),
        ("IVF_FLAT", {}, np.float16, None),
        ("IVF_FLAT", {}, np.float64, None),
        ("IVF_FLAT", {}, np.float32, 2),
        ("IVF_RQ", {"num_bits": 5}, np.float32, 2),
        ("IVF_HNSW_PQ", {"num_sub_vectors": 16, "num_bits": 4}, np.float32, 2),
    ],
)
@pytest.mark.parametrize("segments", [1, 2])
def test_auto_probe_index_types(
    tmp_path, monkeypatch, index_type, index_options, dtype, refine_factor, segments
):
    centroids = 4 * np.eye(16, dtype=np.float32)
    vectors = np.tile(np.repeat(centroids, 16, axis=0), (segments, 1))
    vectors *= np.tile(np.linspace(1, 1.1875, 16, dtype=np.float32), 16 * segments)[
        :, None
    ]
    vectors += (
        np.random.default_rng(2254).normal(0, 0.0001, vectors.shape).astype(np.float32)
    )
    vectors = vectors.astype(dtype)
    table = pa.table(
        {
            "vector": pa.FixedSizeListArray.from_arrays(vectors.reshape(-1), 16),
            "id": pa.array(np.arange(len(vectors))),
        }
    )
    dataset = lance.write_dataset(table, tmp_path / "ds.lance", max_rows_per_file=64)
    assert dataset.schema.field("vector").type.value_type == pa.from_numpy_dtype(dtype)
    if "PQ" in index_type:
        # Keep this routing regression independent of stochastic PQ training.
        codewords = np.arange(16, dtype=np.float32) * 0.05
        index_options = {
            **index_options,
            "pq_codebook": np.tile(codewords[None, :, None], (16, 1, 1)),
        }
    fragments = [fragment.fragment_id for fragment in dataset.get_fragments()]
    index_segments = _build_segments(
        dataset,
        "vector",
        index_type,
        [fragments[start : start + 4] for start in range(0, len(fragments), 4)],
        metric="l2",
        num_partitions=16,
        ivf_centroids=centroids,
        max_iters=2,
        **index_options,
    )
    dataset = dataset.commit_existing_index_segments(
        "vector_idx", "vector", index_segments
    )
    assert dataset.stats.index_stats("vector_idx")["num_segments"] == segments
    query = centroids[0] * 1.03
    nearest = {
        "column": "vector",
        "q": query,
        "k": 10,
        "metric": "l2",
        "refine_factor": refine_factor,
    }
    expected = set(np.argsort(np.sum((vectors - query) ** 2, axis=1))[:10].tolist())

    def search(nearest, **options):
        captured = []
        result = dataset.scanner(
            columns=["id"],
            nearest=nearest,
            scan_stats_callback=captured.append,
            **options,
        ).to_table()
        return set(result["id"].to_pylist()), captured[0].all_counts[
            "partitions_searched"
        ]

    default_ids, _ = search(nearest)
    assert len(default_ids & expected) / 10 >= 0.5
    monkeypatch.setenv("LANCE_AUTO_PROBE_MARGIN", "0")
    monkeypatch.setenv("LANCE_AUTO_MIN_INITIAL_NPROBES", "2")
    monkeypatch.setenv("LANCE_AUTO_MAX_INITIAL_NPROBES", "2")
    auto_ids, partitions = search(nearest)
    fixed_ids, fixed_partitions = search({**nearest, "nprobes": 2})
    assert auto_ids == fixed_ids
    assert len(auto_ids & expected) / 10 >= 0.5
    assert partitions == fixed_partitions == 2 * segments

    filtered_ids, partitions = search(nearest, filter="id % 256 >= 224", prefilter=True)
    assert len(filtered_ids) == 10
    assert all(row_id % 256 >= 224 for row_id in filtered_ids)
    assert partitions > 2 * segments

    monkeypatch.setenv("LANCE_AUTO_PROBE_MARGIN", "invalid")
    for k in (10, 10_000, 100_000):
        with pytest.raises(pa.ArrowInvalid, match="LANCE_AUTO_PROBE_MARGIN"):
            search({**nearest, "k": k})
    # Explicit budgets still bypass Auto's overrides for every index type.
    assert search({**nearest, "nprobes": 2}) == (fixed_ids, fixed_partitions)


def create_table(nvec=1000, ndim=128, nans=0, nullify=False, dtype=np.float32):
    mat = np.random.randn(nvec, ndim)
    if nans > 0:
        nans_mat = np.empty((nans, ndim))
        nans_mat[:] = np.nan
        mat = np.concatenate((mat, nans_mat), axis=0)
    mat = mat.astype(dtype)
    price = np.random.rand(nvec + nans) * 100

    def gen_str(n):
        return "".join(random.choices(string.ascii_letters + string.digits, k=n))

    meta = np.array([gen_str(100) for _ in range(nvec + nans)])
    tbl = (
        vec_to_table(data=mat)
        .append_column("price", pa.array(price))
        .append_column("meta", pa.array(meta))
        .append_column("id", pa.array(range(nvec + nans)))
    )
    if nullify:
        idx = tbl.schema.get_field_index("vector")
        vecs = tbl[idx].to_pylist()
        nullified = [vec if i % 2 == 0 else None for i, vec in enumerate(vecs)]
        field = tbl.schema.field(idx)
        vecs = pa.array(nullified, field.type)
        tbl = tbl.set_column(idx, field, vecs)
    return tbl


def create_multivec_table(
    nvec=1000,
    nvec_per_row=5,
    ndim=128,
    nans=0,
    nullify=False,
    dtype=np.float32,
    seed=None,
):
    rng = np.random.default_rng(seed)
    text_rng = random.Random(seed)
    mat = rng.standard_normal((nvec, nvec_per_row, ndim))
    if nans > 0:
        nans_mat = np.empty((nans, ndim))
        nans_mat[:] = np.nan
        mat = np.concatenate((mat, nans_mat), axis=0)
    mat = mat.astype(dtype)
    price = rng.random(nvec + nans) * 100

    def gen_str(n):
        return "".join(text_rng.choices(string.ascii_letters + string.digits, k=n))

    meta = np.array([gen_str(100) for _ in range(nvec + nans)])

    multi_vec_type = pa.list_(pa.list_(pa.float32(), ndim))
    tbl = pa.Table.from_arrays(
        [
            pa.array((mat[i].tolist() for i in range(nvec)), type=multi_vec_type),
        ],
        schema=pa.schema(
            [
                pa.field("vector", pa.list_(pa.list_(pa.float32(), ndim))),
            ]
        ),
    )
    tbl = (
        tbl.append_column("price", pa.array(price))
        .append_column("meta", pa.array(meta))
        .append_column("id", pa.array(range(nvec + nans)))
    )
    if nullify:
        idx = tbl.schema.get_field_index("vector")
        vecs = tbl[idx].to_pylist()
        nullified = [vec if i % 2 == 0 else None for i, vec in enumerate(vecs)]
        field = tbl.schema.field(idx)
        vecs = pa.array(nullified, field.type)
        tbl = tbl.set_column(idx, field, vecs)
    return tbl


@pytest.fixture()
def dataset(tmp_path):
    tbl = create_table()
    yield lance.write_dataset(tbl, tmp_path)


@pytest.fixture()
def indexed_dataset(tmp_path):
    tbl = create_table()
    dataset = lance.write_dataset(tbl, tmp_path)
    # Train on all rows to avoid the tiny partitions caused by undersampling.
    yield dataset.create_index(
        "vector",
        index_type="IVF_PQ",
        num_partitions=4,
        num_sub_vectors=16,
        max_iters=2,
        sample_rate=tbl.num_rows // 4,
    )


@pytest.fixture()
def multivec_dataset():
    # Keep at least 100 logical rows for the top-k assertions below. Five
    # vectors per row still exercises multivector deduplication and fanout.
    tbl = create_multivec_table(nvec=128, seed=42)
    yield lance.write_dataset(tbl, "memory://")


@pytest.fixture()
def indexed_multivec_dataset(multivec_dataset):
    yield multivec_dataset.create_index(
        "vector",
        index_type="IVF_PQ",
        num_partitions=1,
        num_sub_vectors=4,
        num_bits=4,
        max_iters=2,
        sample_rate=2,
        metric="cosine",
    )


def run(ds, q=None, assert_func=None):
    if q is None:
        q = np.random.randn(128)
    project = [None, ["price"], ["vector", "price"], ["vector", "meta", "price"]]
    refine = [None, 1, 2]
    filters = [None, pc.field("price") > 50.0]
    times = []

    for columns in project:
        expected_columns = []
        if columns is None:
            expected_columns.extend(ds.schema.names)
        else:
            expected_columns.extend(columns)
        # TODO: _distance shouldn't be returned by default either
        if "_distance" not in expected_columns:
            expected_columns.append("_distance")

        for filter_ in filters:
            for rf in refine:
                start = time.time()
                rs = ds.to_table(
                    columns=columns,
                    nearest={
                        "column": "vector",
                        "q": q,
                        "k": 15,
                        "nprobes": 1,
                        "refine_factor": rf,
                    },
                    filter=filter_,
                )
                end = time.time()
                times.append(end - start)
                assert rs.column_names == expected_columns
                if filter_ is not None:
                    inmem = pa.dataset.dataset(rs)
                    assert len(inmem.to_table(filter=filter_)) == len(rs)
                else:
                    assert len(rs) == 15
                    distances = rs["_distance"].to_numpy()
                    assert (distances.max() - distances.min()) > 1e-6
                    if assert_func is not None:
                        assert_func(rs)
    return times


def test_flat(dataset):
    run(dataset)


@pytest.fixture
def cross_column_dataset(tmp_path):
    rng = np.random.default_rng(734)
    coarse = rng.normal(size=(320, 4)).astype(np.float32)
    original = rng.normal(size=(320, 16)).astype(np.float32)
    original[1] = 0
    original[2] = np.nan
    values = original.tolist()
    values[3] = None
    table = pa.table(
        {
            "id": np.arange(320),
            "coarse": pa.array(coarse.tolist(), type=pa.list_(pa.float32(), 4)),
            "original": pa.array(values, type=pa.list_(pa.float32(), 16)),
        }
    )
    return tmp_path, table, coarse, original


@pytest.mark.parametrize("index_mode", ["none", "complete", "appended"])
@pytest.mark.parametrize("stable_ids", [False, True])
@pytest.mark.parametrize("prefilter", [False, True])
def test_cross_column_refinement(
    cross_column_dataset, index_mode, stable_ids, prefilter
):
    path, table, coarse, original = cross_column_dataset
    initial = 256 if index_mode == "appended" else len(table)
    ds = lance.write_dataset(
        table.slice(0, initial),
        path,
        max_rows_per_file=128,
        enable_stable_row_ids=stable_ids,
    )
    if index_mode != "none":
        ds.create_index("coarse", "IVF_FLAT", metric="l2", num_partitions=4)
    if initial < len(table):
        ds = lance.write_dataset(table.slice(initial), path, mode="append")
    ds.delete("id = 9")
    queries = [260, 33]
    # M covers all rows so independent full-space exact results are the reference.
    nearest = dict(
        column="coarse",
        q=coarse[queries],
        metric="l2",
        k=10,
        nprobes=4,
        refine_factor=40,
        refine_column="original",
        refine_q=original[queries],
        refine_metric="cosine",
    )
    scanner = ds.scanner(
        columns=["id"],
        nearest=nearest,
        with_row_id=True,
        filter="id >= 20",
        prefilter=prefilter,
    )
    plan = scanner.explain_plan()
    assert "metric=cosine" in plan
    if index_mode != "none":
        assert "ANNSubIndex" in plan
    actual = scanner.to_table()
    for qi, query_id in enumerate(queries):
        part = actual.filter(pc.equal(actual["query_index"], qi))
        single = ds.to_table(
            columns=["id"],
            filter="id >= 20",
            prefilter=prefilter,
            nearest={**nearest, "q": coarse[query_id], "refine_q": original[query_id]},
        )
        assert part["id"].to_pylist() == single["id"].to_pylist()
        candidate_ids = np.arange(len(table))
        valid = ~np.isin(candidate_ids, [1, 2, 3, 9])
        if prefilter:
            valid &= candidate_ids >= 20
        candidate_ids = candidate_ids[valid]
        vectors = original[candidate_ids].astype(np.float64)
        query = original[query_id].astype(np.float64)
        distances = 1 - vectors @ query / np.linalg.norm(
            vectors, axis=1
        ) / np.linalg.norm(query)
        order = np.argsort(distances)[:10]
        expected = candidate_ids[order]
        expected_distances = distances[order]
        if not prefilter:
            keep = expected >= 20
            expected, expected_distances = expected[keep], expected_distances[keep]
        assert part["id"].to_pylist() == expected.tolist()
        np.testing.assert_allclose(
            part["_distance"].to_numpy(), expected_distances, atol=2e-6
        )
    assert "coarse" not in actual.column_names and "original" not in actual.column_names


@pytest.mark.parametrize(
    "index_type, kwargs",
    [
        ("IVF_FLAT", {}),
        ("IVF_PQ", {"num_sub_vectors": 2, "num_bits": 4}),
        ("IVF_SQ", {}),
        ("IVF_HNSW_SQ", {"max_level": 2, "m": 4, "ef_construction": 16}),
    ],
)
@pytest.mark.parametrize("index_mode", ["complete", "appended", "updated"])
def test_cross_column_candidate_budget_and_range(
    cross_column_dataset, index_type, kwargs, index_mode
):
    path, table, coarse, original = cross_column_dataset
    initial = 256 if index_mode == "appended" else len(table)
    ds = lance.write_dataset(table.slice(0, initial), path, max_rows_per_file=128)
    ds.create_index("coarse", index_type, metric="l2", num_partitions=4, **kwargs)
    query_id = 260 if index_mode == "appended" else 33
    if index_mode == "appended":
        ds = lance.write_dataset(table.slice(initial), path, mode="append")
    elif index_mode == "updated":
        ds.update({"coarse": str(coarse[query_id].tolist())}, where="id = 319")
    common = dict(column="coarse", q=coarse[query_id], metric="l2", nprobes=4)
    candidates = ds.to_table(columns=["id"], nearest={**common, "k": 20})
    if index_mode == "appended":
        assert query_id in candidates["id"].to_pylist()
    elif index_mode == "updated":
        assert 319 in candidates["id"].to_pylist()
    if index_type == "IVF_FLAT":
        legacy = ds.to_table(
            columns=["id"], nearest={**common, "k": 10, "refine_factor": 2}
        )
        assert legacy["id"].to_pylist() == candidates["id"].to_pylist()[:10]
    ids = np.asarray(candidates["id"])
    ids = ids[~np.isin(ids, [1, 2, 3])]
    vectors = original[ids].astype(np.float64)
    query = original[query_id].astype(np.float64)
    distances = 1 - vectors @ query / np.linalg.norm(vectors, axis=1) / np.linalg.norm(
        query
    )
    order = np.argsort(distances)
    # A final-space bound must not eliminate candidates in the coarse L2 space.
    for bounds in [None, (None, 0.9)]:
        options = {
            **common,
            "k": 10,
            "refine_factor": 2,
            "refine_column": "original",
            "refine_q": query,
            "refine_metric": "cosine",
            "distance_range": bounds,
        }
        actual = ds.to_table(columns=["id"], nearest=options)
        keep = order if bounds is None else order[distances[order] < bounds[1]]
        assert actual["id"].to_pylist() == ids[keep[:10]].tolist()
    empty = ds.to_table(
        columns=["id"],
        filter="id < 0",
        prefilter=True,
        nearest=options,
    )
    assert len(empty) == 0


@pytest.mark.parametrize(
    "override, message",
    [
        ({"refine_q": None}, "provided together"),
        ({"refine_factor": None}, "positive refine_factor"),
        ({"refine_q": np.ones(15)}, "dim"),
        ({"refine_q": np.ones((2, 16))}, "batch shape"),
        ({"refine_q": np.full(16, np.nan)}, "finite"),
        ({"refine_q": np.zeros(16)}, "nonzero norm"),
        ({"refine_column": "id"}, "vector"),
    ],
)
def test_cross_column_validation(cross_column_dataset, override, message):
    path, table, coarse, original = cross_column_dataset
    ds = lance.write_dataset(table, path)
    nearest = dict(
        column="coarse",
        q=coarse[10],
        metric="l2",
        k=10,
        refine_factor=2,
        refine_column="original",
        refine_q=original[10],
        refine_metric="cosine",
    )
    with pytest.raises((ValueError, OSError), match=message):
        ds.to_table(nearest={**nearest, **override})


def test_cross_column_refinement_rejects_query_filter(cross_column_dataset):
    path, table, coarse, original = cross_column_dataset
    table = table.append_column("text", pa.array(["document"] * len(table)))
    ds = lance.write_dataset(table, path)
    with pytest.raises((ValueError, OSError), match="does not support.*query filter"):
        ds.to_table(
            filter=MatchQuery("document", "text"),
            prefilter=True,
            nearest=dict(
                column="coarse",
                q=coarse[33],
                k=10,
                refine_factor=2,
                refine_column="original",
                refine_q=original[33],
                refine_metric="cosine",
            ),
        )


@pytest.mark.parametrize("stable_ids", [False, True])
def test_cross_column_refinement_updated_column(cross_column_dataset, stable_ids):
    path, table, coarse, original = cross_column_dataset
    ds = lance.write_dataset(
        table, path, max_rows_per_file=128, enable_stable_row_ids=stable_ids
    )
    ds.create_index("coarse", "IVF_FLAT", metric="l2", num_partitions=4)
    pinned = lance.dataset(path, version=ds.version)
    query_id = 33
    nearest = dict(
        column="coarse",
        q=coarse[query_id],
        metric="l2",
        k=10,
        nprobes=4,
        refine_factor=2,
        refine_column="original",
        refine_q=original[query_id],
        refine_metric="cosine",
    )
    before = pinned.to_table(columns=["id", "_distance"], nearest=nearest)
    assert before["id"][0].as_py() == query_id
    updated_vector = (-original[query_id]).tolist()
    ds.update({"original": str(updated_vector)}, where=f"id = {query_id}")
    after = ds.to_table(columns=["id", "_distance"], nearest=nearest)
    assert query_id not in after["id"].to_pylist()
    assert pinned.to_table(columns=["id", "_distance"], nearest=nearest).equals(before)


def test_cross_column_refinement_nested_column(cross_column_dataset):
    path, table, coarse, original = cross_column_dataset
    nested = pa.table(
        {
            "id": table["id"],
            "coarse": table["coarse"],
            "payload": pa.StructArray.from_arrays(
                [table["original"].combine_chunks()], names=["original"]
            ),
        }
    )
    ds = lance.write_dataset(nested, path)
    nearest = dict(
        column="coarse",
        q=coarse[33],
        k=10,
        metric="l2",
        refine_factor=40,
        refine_column="payload.original",
        refine_q=original[33],
        refine_metric="cosine",
    )
    actual = ds.to_table(columns=["id", "_distance"], nearest=nearest)
    expected = ds.to_table(
        columns=["id", "_distance"],
        nearest={
            "column": "payload.original",
            "q": original[33],
            "k": 10,
            "metric": "cosine",
            "use_index": False,
        },
    )
    assert actual.equals(expected)


@pytest.mark.parametrize(
    "queries",
    [
        np.random.randn(2, 128).astype(np.float32),
        np.random.randn(1, 128).astype(np.float32),
    ],
    ids=["two_queries", "single_query"],
)
def test_batch_flat_query_matches_repeated_single_queries(dataset, queries):
    k = 5
    _assert_batch_matches_single_queries(
        dataset,
        queries,
        k=k,
        nearest_kwargs={"use_index": False},
    )


@pytest.mark.parametrize("metric", ["l2", "cosine"])
@pytest.mark.parametrize("query_count", [3, 1], ids=["three_queries", "single_query"])
@pytest.mark.parametrize("refine_factor", [None, 1, 4])
def test_batch_indexed_query_matches_repeated_single_queries(
    dataset, metric, query_count, refine_factor
):
    indexed = dataset.create_index(
        "vector",
        index_type="IVF_PQ",
        num_partitions=4,
        num_sub_vectors=16,
        metric=metric,
    )
    # Give the query vectors deliberately different magnitudes: a cosine batch
    # that normalized the whole concatenated key by one global norm would scale
    # them unequally and diverge from per-query single search.
    scales = np.linspace(0.1, 10.0, query_count).reshape(-1, 1)
    queries = (np.random.randn(query_count, 128) * scales).astype(np.float32)
    k = 5

    # nprobes covers every partition so the shared-scan batch path and the
    # repeated single-query path search the same partitions deterministically.
    nearest_kwargs = {"use_index": True, "nprobes": 4}
    if refine_factor is not None:
        nearest_kwargs["refine_factor"] = refine_factor
    _assert_batch_matches_single_queries(
        indexed,
        queries,
        k=k,
        nearest_kwargs=nearest_kwargs,
    )


@pytest.mark.parametrize("index_type", ["IVF_SQ", "IVF_HNSW_SQ"])
def test_cosine_zero_query_matches_flat_scan(tmp_path, index_type):
    rng = np.random.default_rng(7)
    vecs = (np.abs(rng.standard_normal((200, 16))) + 0.01).astype(np.float32)
    fsl = pa.FixedSizeListArray.from_arrays(pa.array(vecs.ravel(), pa.float32()), 16)
    ds = lance.write_dataset(pa.table({"id": range(200), "vec": fsl}), tmp_path / "ds")
    extra = {"m": 8, "ef_construction": 32} if "HNSW" in index_type else {}
    ds.create_index("vec", index_type, metric="cosine", num_partitions=2, **extra)
    ds = lance.dataset(tmp_path / "ds")
    q0 = np.zeros(16, dtype=np.float32)
    q = {"column": "vec", "q": q0, "k": 5, "metric": "cosine", "nprobes": 2}
    res = ds.to_table(columns=["id"], nearest={**q, "distance_range": (0.0, 2.0)})
    assert res.num_rows == 0
    mixed = ds.to_table(
        columns=["query_index", "id"], nearest={**q, "q": np.stack([q0, vecs[0]])}
    )
    assert mixed["query_index"].to_pylist() == [1] * 5


@pytest.mark.parametrize("query_count", [1, 2])
@pytest.mark.parametrize("use_index", [False, True])
def test_batch_binary_query_matches_repeated_single_queries(
    tmp_path, query_count, use_index
):
    vectors = np.array([[0, 0], [255, 0], [0, 255], [255, 255]], dtype=np.uint8)
    dataset = lance.write_dataset(
        pa.table(
            {
                "id": pa.array(range(len(vectors)), type=pa.int32()),
                "vector": pa.array(vectors.tolist(), type=pa.list_(pa.uint8(), 2)),
            }
        ),
        tmp_path,
    )
    if use_index:
        dataset = dataset.create_index(
            "vector",
            index_type="IVF_FLAT",
            num_partitions=1,
            metric="hamming",
        )

    queries = np.array([[0, 0], [255, 255]], dtype=np.uint8)[:query_count]
    k = 2
    nearest_kwargs = {"metric": "hamming", "use_index": use_index}
    _assert_batch_matches_single_queries(
        dataset,
        queries,
        k=k,
        nearest_kwargs=nearest_kwargs,
    )


def _assert_batch_matches_single_queries(ds, queries, k, nearest_kwargs):
    batch = ds.to_table(
        columns=["id"],
        nearest={
            "column": "vector",
            "q": queries,
            "k": k,
            **nearest_kwargs,
        },
    )
    query_count = len(queries)
    assert batch.num_rows == query_count * k
    assert batch.column_names == ["query_index", "id", "_distance"]
    query_index_field = batch.schema.field("query_index")
    assert query_index_field.type == pa.int32()
    assert not query_index_field.nullable
    assert batch["query_index"].to_pylist() == sum(
        [[i] * k for i in range(query_count)], []
    )

    if "distance_range" in nearest_kwargs:
        lo, hi = nearest_kwargs["distance_range"]
        assert all(lo <= d < hi for d in batch["_distance"].to_pylist())

    for query_index, query in enumerate(queries):
        single = ds.to_table(
            columns=["id"],
            nearest={
                "column": "vector",
                "q": query,
                "k": k,
                **nearest_kwargs,
            },
        )
        batch_slice = batch.filter(pc.field("query_index") == query_index)
        assert batch_slice["id"].to_pylist() == single["id"].to_pylist()
        np.testing.assert_allclose(
            batch_slice["_distance"].to_numpy(),
            single["_distance"].to_numpy(),
        )


def test_batch_vector_search_rejects_dataset_query_index_column(tmp_path):
    dim = 128
    table = create_table(nvec=80, ndim=dim)
    table = table.append_column(
        "query_index",
        pa.array(range(80), type=pa.uint32()),
    )
    ds = lance.write_dataset(table, tmp_path / "with_query_index")

    queries = np.random.randn(2, dim).astype(np.float32)
    with pytest.raises(Exception, match="query_index"):
        ds.to_table(
            columns=["id", "query_index"],
            nearest={
                "column": "vector",
                "q": queries,
                "k": 5,
                "use_index": False,
            },
        )


def test_flat_1d_query_length_multiple_of_dim_is_rejected(dataset):
    q = np.random.randn(256).astype(np.float32)
    with pytest.raises(ValueError, match=r"256.*128"):
        dataset.to_table(
            columns=["id"],
            nearest={
                "column": "vector",
                "q": q,
                "k": 5,
                "use_index": False,
            },
        )


def test_batch_fast_search_without_index_returns_empty_with_query_index(dataset):
    queries = np.random.randn(2, 128).astype(np.float32)
    batch = dataset.to_table(
        columns=["id"],
        nearest={
            "column": "vector",
            "q": queries,
            "k": 5,
        },
        fast_search=True,
    )
    assert batch.num_rows == 0
    assert "query_index" in batch.column_names


def test_ann(indexed_dataset):
    # run() searches a single partition, so query the largest one. Every row
    # lands in one partition, so its size is at least num_rows / num_partitions
    # regardless of how k-means balances the data.
    index_name = indexed_dataset.describe_indices()[0].name
    reader = VectorIndexReader(indexed_dataset, index_name)
    partition_sizes = [
        reader.read_partition(part).num_rows for part in range(reader.num_partitions())
    ]
    largest_partition = max(
        range(len(partition_sizes)), key=partition_sizes.__getitem__
    )
    assert partition_sizes[largest_partition] >= 15
    centroids = indexed_dataset.centroids(index_name=index_name)
    query = np.asarray(centroids[largest_partition].as_py(), dtype=np.float32)
    run(indexed_dataset, q=query)


def test_create_index_progress_callback_vector(tmp_path):
    ds = _make_sample_dataset_base(
        tmp_path, "vector_progress", 1024, 16, max_rows_per_file=512
    )
    recorder = ProgressRecorder()

    ds.create_index(
        column="vector",
        index_type="IVF_PQ",
        num_partitions=4,
        num_sub_vectors=4,
        progress_callback=recorder,
    )

    tags = progress_event_tags(recorder.events)
    expected_order = [
        "start:train_ivf",
        "complete:train_ivf",
        "start:train_quantizer",
        "complete:train_quantizer",
        "start:shuffle",
        "complete:shuffle",
        "start:merge_partitions",
        "complete:merge_partitions",
    ]
    positions = [tags.index(tag) for tag in expected_order]
    assert positions == sorted(positions)

    shuffle_progress = stage_progress_values(recorder.events, "shuffle")
    assert shuffle_progress
    assert shuffle_progress[-1] == ds.count_rows()

    merge_progress = stage_progress_values(recorder.events, "merge_partitions")
    assert merge_progress
    assert merge_progress[-1] == 4
    assert_progress_memory(recorder.events)

    vectors = np.asarray(ds.to_table(columns=["vector"])["vector"].to_pylist())
    query = vectors[0]
    expected = set(np.argsort(np.linalg.norm(vectors - query, axis=1))[:10])
    actual = ds.to_table(
        columns=["id"],
        nearest={
            "column": "vector",
            "q": query,
            "k": 10,
            "nprobes": 4,
            "refine_factor": 4,
        },
    )["id"].to_pylist()
    assert len(expected.intersection(actual)) / 10 >= 0.5


def test_create_index_progress_callback_error_before_completion_propagates(tmp_path):
    ds = _make_sample_dataset_base(
        tmp_path, "vector_progress_post_commit_error", 1500, 128
    )
    recorder = ProgressRecorder(fail_on_tag="start:train_ivf")

    with pytest.raises(RuntimeError, match="progress callback failure"):
        ds.create_index(
            column="vector",
            index_type="IVF_PQ",
            num_partitions=4,
            num_sub_vectors=4,
            progress_callback=recorder,
        )

    tags = progress_event_tags(recorder.events)
    assert tags == ["start:train_ivf"]
    assert_progress_memory(recorder.events)
    assert not ds.has_index
    assert ds.describe_indices() == []
    assert lance.dataset(ds.uri).describe_indices() == []


def test_distributed_ivf_pq_partition_window_env_override(tmp_path, monkeypatch):
    # Keep this before other distributed vector merge tests so the process-level
    # lazy window size initialization reads this override.
    monkeypatch.setenv("LANCE_IVF_PQ_MERGE_PARTITION_WINDOW_SIZE", "4")
    monkeypatch.setenv("LANCE_IVF_PQ_MERGE_PARTITION_PREFETCH_WINDOW_COUNT", "2")

    rng = np.random.default_rng(42)
    matrix = rng.standard_normal((640, 32), dtype=np.float32)
    data = vec_to_table(data=matrix).append_column("id", pa.array(range(640)))
    q = rng.standard_normal(32).astype(np.float32)
    assert_distributed_vector_consistency(
        data,
        "vector",
        index_type="IVF_PQ",
        index_params={
            "num_partitions": 10,
            "num_sub_vectors": 4,
            "max_iters": 2,
        },
        queries=[q],
        topk=10,
        world=2,
        tmp_path=tmp_path,
        similarity_metric="recall",
        similarity_threshold=0.80,
    )


@pytest.mark.parametrize(
    "fixture_name,index_type,index_params,similarity_threshold",
    [
        ("dataset", "IVF_FLAT", {"num_partitions": 4}, 0.80),
        (
            "indexed_dataset",
            "IVF_PQ",
            {"num_partitions": 4, "num_sub_vectors": 16},
            0.80,
        ),
        ("dataset", "IVF_SQ", {"num_partitions": 4}, 0.80),
    ],
)
def test_distributed_vector(
    request, fixture_name, index_type, index_params, similarity_threshold
):
    ds = request.getfixturevalue(fixture_name)
    q = np.random.default_rng(42).standard_normal(128).astype(np.float32)
    assert_distributed_vector_consistency(
        ds.to_table(),
        "vector",
        index_type=index_type,
        index_params=index_params,
        queries=[q],
        topk=10,
        world=2,
        similarity_metric="recall",
        similarity_threshold=similarity_threshold,
    )


def test_rowid_order(indexed_dataset):
    rs = indexed_dataset.to_table(
        columns=["meta"],
        with_row_id=True,
        nearest={
            "column": "vector",
            "q": np.random.randn(128),
            "k": 10,
            "use_index": False,
        },
        limit=10,
    )

    assert rs.schema[0].name == "meta"
    assert rs.schema[1].name == "_distance"
    assert rs.schema[2].name == "_rowid"


def test_ann_append(tmp_path):
    tbl = create_table()
    dataset = lance.write_dataset(tbl, tmp_path)
    dataset = dataset.create_index(
        "vector", index_type="IVF_PQ", num_partitions=4, num_sub_vectors=16
    )
    new_data = create_table(nvec=10)
    dataset = lance.write_dataset(new_data, dataset.uri, mode="append")
    q = new_data["vector"][0].as_py()

    def func(rs: pa.Table):
        if "vector" not in rs:
            return
        assert rs["vector"][0].as_py() == q

    run(dataset, q=np.array(q), assert_func=func)


def test_invalid_subvectors(tmp_path):
    tbl = create_table()
    dataset = lance.write_dataset(tbl, tmp_path)
    with pytest.raises(
        ValueError,
        match="dimension .* must be divisible by num_sub_vectors",
    ):
        dataset.create_index(
            "vector", index_type="IVF_PQ", num_partitions=4, num_sub_vectors=15
        )


@pytest.mark.parametrize(
    "param",
    ["num_partitions", "num_sub_vectors", "num_bits", "sample_rate", "max_iters"],
)
@pytest.mark.parametrize("value", [-1, 2**128])
def test_create_index_rejects_out_of_range_params(tmp_path, param, value):
    dataset = lance.write_dataset(create_table(nvec=100, ndim=16), tmp_path)
    params = dict(num_partitions=2, num_sub_vectors=2)
    params[param] = value
    # Python checks num_sub_vectors against the dimension before Rust reads it,
    # so match only the option name and the value.
    with pytest.raises(ValueError, match=f"{param}.*{value}"):
        dataset.create_index("vector", index_type="IVF_PQ", **params)


@pytest.mark.parametrize("value,error", [(256, ValueError), ("invalid", TypeError)])
def test_create_index_num_bits_validation(tmp_path, value, error):
    # 256 is one past the u8 limit; a wrong type still raises TypeError.
    dataset = lance.write_dataset(create_table(nvec=100, ndim=16), tmp_path)
    message = f"^num_bits is out of range: {value}$" if error is ValueError else None
    with pytest.raises(error, match=message):
        dataset.create_index(
            "vector",
            index_type="IVF_PQ",
            num_partitions=2,
            num_sub_vectors=2,
            num_bits=value,
        )


@pytest.mark.cuda
def test_invalid_subvectors_cuda(tmp_path):
    tbl = create_table()
    dataset = lance.write_dataset(tbl, tmp_path)
    with pytest.raises(
        ValueError,
        match="dimension .* must be divisible by num_sub_vectors",
    ):
        dataset.create_index(
            "vector",
            index_type="IVF_PQ",
            num_partitions=4,
            num_sub_vectors=15,
            accelerator="cuda",
        )


@pytest.mark.cuda
def test_f16_cuda(tmp_path):
    tbl = create_table(dtype=np.float16)
    dataset = lance.write_dataset(tbl, tmp_path)
    dataset = dataset.create_index(
        "vector",
        index_type="IVF_PQ",
        num_partitions=4,
        num_sub_vectors=16,
        accelerator="cuda",
        one_pass_ivfpq=True,
    )
    validate_vector_index(dataset, "vector")


@pytest.mark.parametrize(
    "index_file_version", [IndexFileVersion.V3, IndexFileVersion.LEGACY]
)
def test_index_with_nans(tmp_path, index_file_version):
    tbl = create_table(nvec=256, ndim=32, nans=8)

    dataset = lance.write_dataset(tbl, tmp_path)
    dataset = dataset.create_index(
        "vector",
        index_type="IVF_PQ",
        num_partitions=1,
        num_sub_vectors=4,
        max_iters=2,
        index_file_version=index_file_version,
    )
    idx_stats = dataset.stats.index_stats("vector_idx")
    assert idx_stats["indices"][0]["index_file_version"] == index_file_version
    validate_vector_index(dataset, "vector", sample_size=16)


@pytest.mark.parametrize("sample_size", [None, 4])
def test_validate_vector_index_does_not_read_payload(tmp_path, sample_size):
    rng = np.random.default_rng(42)
    count, width = 16, 128 * 1024
    vectors = rng.standard_normal((count, 8)).astype(np.float32)
    table = vec_to_table(vectors).append_column(
        "payload", pa.array([rng.bytes(width) for _ in range(count)])
    )
    dataset = lance.write_dataset(table, tmp_path)
    dataset.create_index("vector", "IVF_FLAT", num_partitions=1)

    dataset.io_stats_incremental()
    validate_vector_index(dataset, "vector", sample_size=sample_size)
    # The vector and index reads together are smaller than even one payload row.
    assert dataset.io_stats_incremental().read_bytes < width


@pytest.mark.parametrize("sample_size", [None, 8], ids=["scan", "take"])
def test_validate_multivector_index(tmp_path, sample_size, monkeypatch):
    east, north = [1.0, 0.0], [0.0, 1.0]
    docs = [
        [east, north],
        [[-1.0, 0.0], [0.0, -1.0]],
        None,
        [],
        [None],
        [[0.0, 0.0]],
        [None, east, [np.nan, 0.0]],
        [[None, 1.0], north],
    ]
    column = pa.array(docs, type=pa.list_(pa.list_(pa.float32(), 2)))
    ds = lance.write_dataset(
        pa.table({"id": range(len(docs)), "v": column}), tmp_path, max_rows_per_file=4
    )
    ds.create_index("v", "IVF_FLAT", metric="cosine", num_partitions=1)

    for i, query in enumerate(docs[:2]):
        found = ds.to_table(columns=["id"], nearest={"column": "v", "q": query, "k": 1})
        assert found["id"].to_pylist() == [i]
    to_table = ds.to_table
    query_sizes = []

    def record_query(**kwargs):
        if "nearest" in kwargs:
            query_sizes.append(len(kwargs["nearest"]["q"]))
        return to_table(**kwargs)

    monkeypatch.setattr(ds, "to_table", record_query)
    validate_vector_index(ds, "v", sample_size=sample_size)
    assert sorted(query_sizes) == [1, 1, 2, 2]


def test_validate_vector_index_dot_metric(tmp_path):
    # The dot distance of a vector to itself is 1 - |v|^2, so an exact index
    # must still pass the in-sample check.
    tbl = create_table(nvec=256, ndim=16)
    dataset = lance.write_dataset(tbl, tmp_path)
    dataset = dataset.create_index(
        "vector", index_type="IVF_FLAT", num_partitions=1, metric="dot"
    )
    validate_vector_index(dataset, "vector")


def test_validate_vector_index_float16_dot_metric(tmp_path):
    # The engine computes a float16 dot distance in float32, so the reference
    # must not round |v|^2 to float16.
    vectors = np.random.default_rng(12914).normal(size=(32, 16)).astype(np.float16)
    array = pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel()), 16)
    dataset = lance.write_dataset(pa.table({"vector": array}), tmp_path)
    dataset = dataset.create_index(
        "vector", index_type="IVF_FLAT", num_partitions=1, metric="dot"
    )
    validate_vector_index(dataset, "vector")


def test_validate_vector_index_multiple_metrics(tmp_path):
    # With an L2 and a dot index on the column, the query must use the index
    # whose metric the check expects.
    vectors = np.random.default_rng(12913).normal(size=(32, 16)).astype(np.float32)
    array = pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel()), 16)
    dataset = lance.write_dataset(pa.table({"vector": array}), tmp_path)
    dataset.create_index(
        "vector", "IVF_FLAT", name="z_l2", metric="l2", num_partitions=1
    )
    dataset = dataset.create_index(
        "vector", "IVF_FLAT", name="a_dot", metric="dot", num_partitions=1
    )
    validate_vector_index(dataset, "vector")


@pytest.mark.parametrize("metric", ["l2", "dot", "cosine"])
def test_validate_vector_index_unsearchable_vectors(tmp_path, metric):
    vectors = pa.array(
        [[1, 0], [0, 0], None, [0, 1], [-1, 0], [np.nan, 1]],
        type=pa.list_(pa.float32(), 2),
    )
    dataset = lance.write_dataset(
        pa.table({"vector": vectors}), tmp_path, max_rows_per_file=3
    )
    dataset.create_index("vector", "IVF_FLAT", num_partitions=1, metric=metric)
    validate_vector_index(dataset, "vector", pass_threshold=1.0)


@pytest.mark.parametrize("sample_size", [None, 31])
def test_validate_vector_index_nested_column(tmp_path, sample_size):
    rng = np.random.default_rng(13004)
    for idx, mode in enumerate(("create", "append")):
        raw = rng.standard_normal((16, 8)).astype(np.float32)
        if idx == 0:
            raw[3, 0] = np.nan
        vecs = pa.FixedSizeListArray.from_arrays(
            pa.array(raw.ravel()),
            8,
            mask=pa.array([i == 1 for i in range(16)]),
        )
        inner = pa.StructArray.from_arrays(
            [vecs], names=["v-1"], mask=pa.array([i == 2 for i in range(16)])
        )
        outer = pa.StructArray.from_arrays(
            [vecs, inner],
            names=["v", "mid"],
            mask=pa.array([i == 0 for i in range(16)]),
        )
        tbl = pa.table({"id": range(idx * 16, (idx + 1) * 16), "top": outer})
        dataset = lance.write_dataset(tbl, tmp_path, mode=mode)
    dataset.delete("id = 4")
    dataset = dataset.create_index("top.v", index_type="IVF_FLAT", num_partitions=1)
    dataset = dataset.create_index(
        "top.mid.`v-1`", index_type="IVF_FLAT", num_partitions=1, metric="dot"
    )
    validate_vector_index(dataset, "top.v", sample_size=sample_size)
    validate_vector_index(dataset, "top.mid.`v-1`", sample_size=sample_size)
    validate_vector_index(dataset, "`top`.`mid`.`v-1`", sample_size=sample_size)


@pytest.mark.parametrize(
    "default_scan_options",
    [
        {"offset": 1},
        {"limit": 0},
        {"filter": "id = 0"},
        {"columns": ["id"]},
    ],
)
def test_validate_vector_index_ignores_default_scan_options(
    tmp_path, default_scan_options
):
    rng = np.random.default_rng(13964)
    vecs = pa.FixedSizeListArray.from_arrays(
        pa.array(rng.standard_normal(64 * 8).astype(np.float32)), 8
    )
    ds = lance.write_dataset(pa.table({"id": range(64), "vec": vecs}), tmp_path)
    ds.create_index("vec", index_type="IVF_FLAT", num_partitions=2)
    view = lance.dataset(tmp_path, default_scan_options=default_scan_options)
    expected_options = dict(view._default_scan_options)
    validate_vector_index(view, "vec", sample_size=5)
    assert view._default_scan_options == expected_options


@pytest.mark.parametrize("precision", ["highest", "medium"])
def test_torch_cpu_index_preserves_matmul_precision(tmp_path, precision):
    import subprocess

    pytest.importorskip("torch")
    path = tmp_path / "data"
    vectors = np.random.default_rng(42).standard_normal((320, 16), dtype=np.float32)
    lance.write_dataset(vec_to_table(vectors), path)
    # The precision policy is process-wide, including settings inherited by backends.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import lance
import torch

torch.set_float32_matmul_precision(sys.argv[2])
lance.dataset(sys.argv[1]).create_index(
    "vector", index_type="IVF_PQ", num_partitions=1, num_sub_vectors=2,
    accelerator=torch.device("cpu"), one_pass_ivfpq=True,
)
assert torch.get_float32_matmul_precision() == sys.argv[2]
""",
            str(path),
            precision,
        ],
        check=True,
    )


@pytest.mark.parametrize(
    "index_file_version", [IndexFileVersion.V3, IndexFileVersion.LEGACY]
)
def test_torch_index_with_nans(tmp_path, index_file_version):
    torch = pytest.importorskip("torch")

    # Torch PQ initialization samples 256 valid residuals. Keep a small margin
    # after NaN filtering so every platform can produce a complete sample batch.
    tbl = create_table(nvec=320, ndim=32, nans=8)

    dataset = lance.write_dataset(tbl, tmp_path)
    dataset = dataset.create_index(
        "vector",
        index_type="IVF_PQ",
        num_partitions=1,
        num_sub_vectors=4,
        max_iters=2,
        accelerator=torch.device("cpu"),
        one_pass_ivfpq=True,
        index_file_version=index_file_version,
    )
    idx_stats = dataset.stats.index_stats("vector_idx")
    assert idx_stats["indices"][0]["index_file_version"] == index_file_version
    validate_vector_index(dataset, "vector", sample_size=16)


def test_torch_index_nan_init_centroid(tmp_path):
    """A NaN vector must never seed a centroid.

    `vector is not null` does not exclude NaN, so sampling could pick one; with
    a single partition that left every residual NaN and the index build failed.
    """
    torch = pytest.importorskip("torch")
    from lance.torch.data import LanceDataset as TorchDataset
    from lance.vector import _sample_init_centroids

    # Only the last 8 rows are finite, so any sample that keeps NaN rows seeds
    # the centroid with one.
    mat = np.full((32, 8), np.nan, dtype=np.float32)
    mat[24:] = np.random.randn(8, 8).astype(np.float32)
    dataset = lance.write_dataset(vec_to_table(data=mat), tmp_path)
    assert dataset.to_table()["vector"].null_count == 0

    ds = TorchDataset(dataset, batch_size=1, columns=["vector"], samples=32)
    centroids = _sample_init_centroids(ds, 4, filter_nan=True)
    assert centroids.shape[0] == 4
    assert torch.isfinite(centroids).all()


def test_torch_index_all_nan_rejected(tmp_path):
    pytest.importorskip("torch")
    from lance.torch.data import LanceDataset as TorchDataset
    from lance.vector import _sample_init_centroids

    mat = np.full((16, 8), np.nan, dtype=np.float32)
    dataset = lance.write_dataset(vec_to_table(data=mat), tmp_path)

    ds = TorchDataset(dataset, batch_size=1, columns=["vector"], samples=16)
    with pytest.raises(ValueError, match="all null or non-finite"):
        _sample_init_centroids(ds, 1, filter_nan=True)


def test_index_with_no_centroid_movement(tmp_path):
    torch = pytest.importorskip("torch")

    # this test makes the centroids essentially [1..]
    # this makes sure the early stop condition in the index building code
    # doesn't do divide by zero
    # Torch one-pass PQ emits an 8-bit codebook, which requires 256 rows.
    mat = np.ones((256, 16), dtype=np.float32)

    tbl = vec_to_table(data=mat)

    dataset = lance.write_dataset(tbl, tmp_path)
    dataset = dataset.create_index(
        "vector",
        index_type="IVF_PQ",
        num_partitions=1,
        num_sub_vectors=4,
        max_iters=2,
        accelerator=torch.device("cpu"),
    )
    validate_vector_index(dataset, "vector", sample_size=8)


def test_torch_cosine_ivf_pq_recall(tmp_path):
    """Accelerated cosine IVF_PQ must be as accurate as the CPU build.

    The torch path used to train the PQ codebook with cosine (unit codewords)
    on residuals of unnormalized vectors, while the index searches it as an L2
    codebook over residuals of normalized vectors.
    """
    torch = pytest.importorskip("torch")

    rng = np.random.default_rng(42)
    num_rows, dim = 4096, 32
    centers = rng.standard_normal((32, dim), dtype=np.float32)
    mat = centers[rng.integers(0, 32, num_rows)]
    mat += 0.5 * rng.standard_normal((num_rows, dim), dtype=np.float32)
    # cosine ignores the norm, so give the rows different norms
    mat *= rng.uniform(0.5, 5.0, (num_rows, 1)).astype(np.float32)
    tbl = vec_to_table(data=mat).append_column("id", pa.array(np.arange(num_rows)))

    unit = mat / np.linalg.norm(mat, axis=1, keepdims=True)
    queries = mat[rng.choice(num_rows, 100, replace=False)]
    k = 10

    def recall(accelerator, uri):
        ds = lance.write_dataset(tbl, uri)
        ds = ds.create_index(
            "vector",
            index_type="IVF_PQ",
            metric="cosine",
            num_partitions=4,
            num_sub_vectors=16,
            accelerator=accelerator,
        )
        hits = 0
        for q in queries:
            gt = np.argsort(-(unit @ q))[:k]
            res = ds.to_table(
                columns=["id"],
                nearest={"column": "vector", "q": q, "k": k, "nprobes": 4},
            )
            hits += len(set(gt.tolist()) & set(res["id"].to_pylist()))
        return hits / (len(queries) * k)

    cpu_recall = recall(None, tmp_path / "cpu")
    torch_recall = recall(torch.device("cpu"), tmp_path / "torch")
    assert torch_recall >= cpu_recall - 0.1, (
        f"torch recall {torch_recall} vs cpu recall {cpu_recall}"
    )


def test_torch_dot_ivf_pq_recall(tmp_path):
    """Accelerated dot IVF_PQ must be as accurate as the CPU build.

    The index only uses residuals for l2 and cosine and trains the PQ codebook
    with l2, but the torch path used to encode residuals of the IVF centroids
    with a dot-trained codebook.
    """
    torch = pytest.importorskip("torch")

    rng = np.random.default_rng(42)
    num_rows, dim = 4096, 32
    centers = rng.standard_normal((32, dim), dtype=np.float32)
    mat = centers[rng.integers(0, 32, num_rows)]
    mat += 0.5 * rng.standard_normal((num_rows, dim), dtype=np.float32)
    tbl = vec_to_table(data=mat).append_column("id", pa.array(np.arange(num_rows)))

    queries = mat[rng.choice(num_rows, 100, replace=False)]
    k = 10

    def recall(accelerator, uri):
        ds = lance.write_dataset(tbl, uri)
        ds = ds.create_index(
            "vector",
            index_type="IVF_PQ",
            metric="dot",
            num_partitions=4,
            num_sub_vectors=16,
            accelerator=accelerator,
        )
        hits = 0
        for q in queries:
            gt = np.argsort(-(mat @ q))[:k]
            res = ds.to_table(
                columns=["id"],
                nearest={"column": "vector", "q": q, "k": k, "nprobes": 4},
            )
            hits += len(set(gt.tolist()) & set(res["id"].to_pylist()))
        return hits / (len(queries) * k)

    cpu_recall = recall(None, tmp_path / "cpu")
    torch_recall = recall(torch.device("cpu"), tmp_path / "torch")
    assert torch_recall >= cpu_recall - 0.1, (
        f"torch recall {torch_recall} vs cpu recall {cpu_recall}"
    )


def test_index_with_pq_codebook(tmp_path):
    dim = 16
    rng = np.random.default_rng(42)
    # Eight-bit PQ still requires its 256 centroid training rows even when the
    # initial codebook is supplied; reducing the dimension keeps this fixture small.
    vectors = rng.standard_normal((256, dim), dtype=np.float32)
    tbl = vec_to_table(data=vectors)
    dataset = lance.write_dataset(tbl, tmp_path)
    pq_codebook = rng.standard_normal((4, 256, dim // 4), dtype=np.float32)
    ivf_centroids = rng.standard_normal((1, dim), dtype=np.float32)

    dataset = dataset.create_index(
        "vector",
        index_type="IVF_PQ",
        num_partitions=1,
        num_sub_vectors=4,
        max_iters=2,
        ivf_centroids=ivf_centroids,
        pq_codebook=pq_codebook,
    )
    index = dataset.stats.index_stats("vector_idx")
    assert index["indices"][0]["sub_index"]["nbits"] == 8
    validate_vector_index(
        dataset, "vector", refine_factor=256, sample_size=8, pass_threshold=0.99
    )

    pq_codebook = pa.FixedShapeTensorArray.from_numpy_ndarray(pq_codebook)

    dataset = dataset.create_index(
        "vector",
        index_type="IVF_PQ",
        num_partitions=1,
        num_sub_vectors=4,
        max_iters=2,
        ivf_centroids=ivf_centroids,
        pq_codebook=pq_codebook,
        replace=True,
    )
    validate_vector_index(
        dataset, "vector", refine_factor=256, sample_size=8, pass_threshold=0.99
    )


def test_index_with_4bit_numpy_pq_codebook(tmp_path):
    dim = 32
    rng = np.random.default_rng(42)
    vectors = rng.standard_normal((32, dim), dtype=np.float32)
    tbl = vec_to_table(data=vectors)
    dataset = lance.write_dataset(tbl, tmp_path)
    pq_codebook = rng.standard_normal((4, 16, dim // 4), dtype=np.float32)

    dataset = dataset.create_index(
        "vector",
        index_type="IVF_PQ",
        num_partitions=1,
        num_sub_vectors=4,
        num_bits=4,
        max_iters=2,
        ivf_centroids=rng.standard_normal((1, dim), dtype=np.float32),
        pq_codebook=pq_codebook,
    )

    index = dataset.stats.index_stats("vector_idx")
    assert index["indices"][0]["sub_index"]["nbits"] == 4

    result = dataset.to_table(
        nearest={
            "column": "vector",
            "q": vectors[0],
            "k": 10,
        }
    )
    assert result.num_rows == 10


def test_index_with_pq_codebook_rejects_wrong_num_bits_shape(tmp_path):
    dim = 16
    rng = np.random.default_rng(42)
    tbl = vec_to_table(data=rng.standard_normal((8, dim), dtype=np.float32))
    dataset = lance.write_dataset(tbl, tmp_path)
    pq_codebook = rng.standard_normal((4, 256, dim // 4), dtype=np.float32)

    with pytest.raises(
        ValueError,
        match=r"\(sub_vectors, 16, dim\) for num_bits=4, got \(4, 256, 4\)",
    ):
        dataset.create_index(
            "vector",
            index_type="IVF_PQ",
            num_partitions=1,
            num_sub_vectors=4,
            num_bits=4,
            ivf_centroids=rng.standard_normal((1, dim), dtype=np.float32),
            pq_codebook=pq_codebook,
        )


@pytest.mark.cuda
@pytest.mark.parametrize("nullify", [False, True])
def test_create_index_using_cuda(tmp_path, nullify):
    tbl = create_table(nullify=nullify)
    dataset = lance.write_dataset(tbl, tmp_path)
    dataset = dataset.create_index(
        "vector",
        index_type="IVF_PQ",
        num_partitions=4,
        num_sub_vectors=16,
        accelerator="cuda",
    )
    q = np.random.randn(128)
    expected = dataset.to_table(
        columns=["id"],
        nearest={
            "column": "vector",
            "q": q,
            "k": 10,  # Use non-default k
        },
    )["id"].to_numpy()
    assert len(expected) == 10

    dataset = dataset.create_index(
        "vector",
        index_type="IVF_PQ",
        metric="cosine",
        num_partitions=4,
        num_sub_vectors=16,
        accelerator="cuda",
    )
    q = np.random.randn(128)
    expected = dataset.to_table(
        columns=["id"],
        nearest={
            "column": "vector",
            "q": q,
            "k": 10,  # Use non-default k
        },
    )["id"].to_numpy()
    assert len(expected) == 10


def test_create_index_unsupported_accelerator(tmp_path):
    # Even attempting to use an accelerator will trigger torch import
    # so make sure it's available
    pytest.importorskip("torch")

    tbl = create_table()
    dataset = lance.write_dataset(tbl, tmp_path)
    with pytest.raises(ValueError):
        dataset.create_index(
            "vector",
            index_type="IVF_PQ",
            num_partitions=4,
            num_sub_vectors=16,
            accelerator="no-supported",
        )

    with pytest.raises(ValueError):
        dataset.create_index(
            "vector",
            index_type="IVF_PQ",
            num_partitions=4,
            num_sub_vectors=16,
            accelerator="0cuda",
        )

    with pytest.raises(ValueError):
        dataset.create_index(
            "vector",
            index_type="IVF_PQ",
            num_partitions=4,
            num_sub_vectors=16,
            accelerator="cuda-0",
        )

    with pytest.raises(ValueError):
        dataset.create_index(
            "vector",
            index_type="IVF_PQ",
            num_partitions=4,
            num_sub_vectors=16,
            accelerator="cuda:",
        )

    with pytest.raises(ValueError):
        dataset.create_index(
            "vector",
            index_type="IVF_PQ",
            num_partitions=4,
            num_sub_vectors=16,
            accelerator="cuda:abc",
        )

    with pytest.raises(ValueError):
        dataset.create_index(
            "vector",
            index_type="IVF_PQ",
            num_partitions=4,
            num_sub_vectors=16,
            accelerator="cuvs:0",
        )


@pytest.mark.parametrize("accelerator", ["cuda", "cuvs"])
def test_create_index_accelerator_fallback(tmp_path, caplog, monkeypatch, accelerator):
    monkeypatch.setitem(sys.modules, "lance_cuvs", None)
    tbl = create_table(nvec=64, ndim=32)
    dataset = lance.write_dataset(tbl, tmp_path)

    with caplog.at_level(logging.WARNING):
        dataset = dataset.create_index(
            "vector",
            index_type="IVF_HNSW_SQ",
            num_partitions=1,
            max_iters=2,
            max_level=2,
            m=4,
            ef_construction=16,
            accelerator=accelerator,
        )

    stats = dataset.stats.index_stats("vector_idx")
    assert stats["index_type"] == "IVF_HNSW_SQ"
    assert any(
        "does not support GPU acceleration; falling back to CPU" in record.message
        for record in caplog.records
    )


@pytest.fixture
def cuvs_branch_snapshot(tmp_path):
    table = create_table(nvec=16, ndim=16)
    main = lance.write_dataset(table, tmp_path / "vectors", max_rows_per_file=8)
    branch = main.create_branch(
        "cuvs-training", storage_options={"scheduler_error_mode": "best_effort"}
    )
    lance.write_dataset(table.slice(0, 1), branch, mode="append")
    assert branch.uri != main.uri
    assert branch.version < branch.latest_version
    return branch


def _fake_cuvs_training(num_bits, *, num_partitions=2, num_sub_vectors=4):
    centroids = pa.FixedSizeListArray.from_arrays(
        np.arange(num_partitions * 16, dtype=np.float32), 16
    )
    codebook = pa.FixedSizeListArray.from_arrays(
        np.arange(16 * 2**num_bits, dtype=np.float32), 16 // num_sub_vectors
    )
    return SimpleNamespace(
        ivf_centroids=Mock(return_value=centroids),
        pq_codebook=Mock(return_value=codebook),
    )


@pytest.mark.parametrize(
    ("accelerator", "batch_options", "batch_size", "direct_io"),
    [
        ("cuvs", {}, 131072, False),
        ("CUVS", {"cuvs_batch_size": 4096}, 4096, False),
        # Direct I/O is requested through the dataset URI the backend receives.
        ("cuvs", {"cuvs_direct_io": True}, 131072, True),
        ("cuvs", {"cuvs_direct_io": False}, 131072, False),
        # The bucket buffer size reaches the backend only when it is set.
        ("cuvs", {"cuvs_bucket_buffer_rows": 65536}, 131072, False),
        ("cuvs", {"cuvs_bucket_buffer_rows": None}, 131072, False),
    ],
)
def test_create_index_cuvs_hands_artifact_to_native(
    cuvs_branch_snapshot,
    monkeypatch,
    accelerator,
    batch_options,
    batch_size,
    direct_io,
):
    dataset = cuvs_branch_snapshot
    version = dataset.version
    backend_uri = (
        Path(dataset.uri).as_uri().replace("file:", "file+direct:", 1)
        if direct_io
        else dataset.uri
    )
    training = _fake_cuvs_training(num_bits=4)
    storage_options = {"scheduler_error_mode": "best_effort", "region": "test"}
    train = Mock(return_value=training)
    expected_bucket_options = (
        {"bucket_buffer_rows": batch_options["cuvs_bucket_buffer_rows"]}
        if batch_options.get("cuvs_bucket_buffer_rows") is not None
        else {}
    )

    def write_invalid_artifact(dataset_uri, column, *, artifact_uri, **kwargs):
        output = Path(artifact_uri) / "encoded"
        output.mkdir()
        (output / "manifest.json").write_text("invalid", encoding="utf-8")
        return SimpleNamespace(artifact_uri=str(output))

    build = Mock(side_effect=write_invalid_artifact)
    monkeypatch.setitem(
        sys.modules,
        "lance_cuvs",
        SimpleNamespace(train_ivf_pq=train, build_ivf_pq_artifact=build),
    )
    # The real binding must reach the artifact reader with both trained arrays.
    with pytest.raises(
        RuntimeError, match="invalid partition artifact manifest"
    ) as exc:
        dataset.create_index(
            "vector",
            "IVF_PQ",
            metric="cosine",
            target_partition_size=8,
            num_sub_vectors=4,
            accelerator=accelerator,
            storage_options=storage_options,
            filter_nan=False,
            sample_rate=7,
            max_iters=20,
            num_bits=4,
            **batch_options,
        )

    assert "encoded/manifest.json" in str(exc.value)
    train.assert_called_once_with(
        backend_uri,
        "vector",
        dataset_version=version,
        metric_type="cosine",
        num_partitions=2,
        num_sub_vectors=4,
        sample_rate=7,
        max_iters=20,
        num_bits=4,
        filter_nan=False,
        storage_options=storage_options,
    )
    artifact_dir = build.call_args.kwargs["artifact_uri"]
    build.assert_called_once_with(
        backend_uri,
        "vector",
        dataset_version=version,
        training=training,
        artifact_uri=artifact_dir,
        batch_size=batch_size,
        filter_nan=False,
        storage_options=storage_options,
        **expected_bucket_options,
    )
    assert not Path(artifact_dir).exists()
    assert dataset.version == version


@pytest.mark.parametrize("mutation", ["checkout_latest", "insert"])
def test_create_index_cuvs_rejects_changed_snapshot(
    cuvs_branch_snapshot, monkeypatch, mutation
):
    dataset = cuvs_branch_snapshot
    if mutation == "insert":
        dataset.checkout_latest()
    version = dataset.version
    num_rows = dataset.count_rows()

    def change_snapshot(dataset_uri, column, *, artifact_uri, **kwargs):
        assert kwargs["dataset_version"] == version
        if mutation == "insert":
            dataset.insert(dataset.to_table().slice(0, 1))
        else:
            dataset.checkout_latest()
        return SimpleNamespace(artifact_uri=artifact_uri)

    monkeypatch.setitem(
        sys.modules,
        "lance_cuvs",
        SimpleNamespace(
            train_ivf_pq=Mock(return_value=_fake_cuvs_training(num_bits=8)),
            build_ivf_pq_artifact=change_snapshot,
        ),
    )
    message = (
        r"cuVS index preparation\. Retry create_index"
        if mutation == "insert"
        else f"cuVS index preparation from version {version} to {version + 1}"
    )
    with pytest.raises(RuntimeError, match=message):
        dataset.create_index(
            "vector", "IVF_PQ", accelerator="cuvs", num_partitions=2, num_sub_vectors=4
        )
    assert dataset.version == version + 1
    assert dataset.count_rows() == num_rows + 1
    assert not dataset.has_index


@pytest.mark.parametrize(
    ("model_method", "invalid_array", "error", "message"),
    [
        pytest.param(
            "pq_codebook",
            pa.array(np.zeros(4096, dtype=np.float32)),
            TypeError,
            r"pq_codebook\(\).*FixedSizeListArray",
            id="flat-pq-codebook",
        ),
        pytest.param(
            "pq_codebook",
            pa.FixedSizeListArray.from_arrays(np.zeros(4096, dtype=np.float32), 8),
            ValueError,
            "1024 rows of width 4, got 512 rows of width 8",
            id="pq-codeword-width",
        ),
        pytest.param(
            "ivf_centroids",
            pa.FixedSizeListArray.from_arrays(np.zeros(32, dtype=np.int32), 16),
            TypeError,
            r"ivf_centroids\(\).*floating values",
            id="integer-centroids",
        ),
        pytest.param(
            "ivf_centroids",
            pa.FixedSizeListArray.from_arrays(
                pa.array([None] + [0.0] * 31, type=pa.float32()), 16
            ),
            ValueError,
            r"ivf_centroids\(\).*nulls",
            id="null-centroid-component",
        ),
    ],
)
def test_create_index_cuvs_rejects_invalid_model(
    tmp_path, monkeypatch, model_method, invalid_array, error, message
):
    dataset = lance.write_dataset(create_table(nvec=16, ndim=16), tmp_path)
    training = _fake_cuvs_training(num_bits=8)
    getattr(training, model_method).return_value = invalid_array
    build = Mock()
    monkeypatch.setitem(
        sys.modules,
        "lance_cuvs",
        SimpleNamespace(
            train_ivf_pq=Mock(return_value=training), build_ivf_pq_artifact=build
        ),
    )
    with pytest.raises(error, match=message):
        dataset.create_index(
            "vector", "IVF_PQ", accelerator="cuvs", num_partitions=2, num_sub_vectors=4
        )
    build.assert_not_called()


def test_prepare_global_ivf_pq_delegates_to_cuvs(cuvs_branch_snapshot, monkeypatch):
    dataset = cuvs_branch_snapshot
    training = _fake_cuvs_training(num_bits=4, num_partitions=4, num_sub_vectors=1)
    train = Mock(return_value=training)
    build = Mock()
    monkeypatch.setitem(
        sys.modules,
        "lance_cuvs",
        SimpleNamespace(train_ivf_pq=train, build_ivf_pq_artifact=build),
    )
    builder = IndicesBuilder(dataset, "vector")
    prepared = builder.prepare_global_ivf_pq(
        num_partitions=None,
        num_subvectors=None,
        distance_type="L2",
        accelerator="cuvs",
        sample_rate=7,
        max_iters=20,
        num_bits=4,
    )
    train.assert_called_once_with(
        dataset.uri,
        "vector",
        dataset_version=dataset.version,
        metric_type="l2",
        num_partitions=4,
        num_sub_vectors=1,
        sample_rate=7,
        max_iters=20,
        num_bits=4,
        filter_nan=True,
        storage_options={"scheduler_error_mode": "best_effort"},
    )
    build.assert_not_called()
    assert prepared["ivf_centroids"] is training.ivf_centroids.return_value
    assert prepared["pq_codebook"] is training.pq_codebook.return_value


def test_create_index_requires_pylance_cuvs(tmp_path, monkeypatch):
    dataset = lance.write_dataset(create_table(nvec=16, ndim=16), tmp_path)
    monkeypatch.setitem(sys.modules, "lance_cuvs", None)
    with pytest.raises(
        ModuleNotFoundError, match="Install 'pylance-cuvs' and a matching backend"
    ) as exc:
        dataset.create_index(
            "vector", "IVF_PQ", accelerator="cuvs", num_partitions=2, num_sub_vectors=4
        )
    assert exc.value.name == "lance_cuvs"


@pytest.mark.parametrize("legacy_api", ["train_ivf_pq", "build_ivf_pq_artifact"])
def test_create_index_cuvs_requires_version_aware_backend(
    tmp_path, monkeypatch, legacy_api
):
    dataset = lance.write_dataset(create_table(nvec=16, ndim=16), tmp_path)

    def train_ivf_pq(dataset_uri, column):
        pytest.fail("Legacy backend must never be called without dataset_version")

    def build_ivf_pq_artifact(dataset_uri, column):
        pytest.fail("Legacy backend must never be called without dataset_version")

    legacy_functions = {
        "train_ivf_pq": train_ivf_pq,
        "build_ivf_pq_artifact": build_ivf_pq_artifact,
    }
    backend = SimpleNamespace(
        train_ivf_pq=Mock(return_value=_fake_cuvs_training(num_bits=8)),
        build_ivf_pq_artifact=Mock(),
    )
    setattr(backend, legacy_api, legacy_functions[legacy_api])
    monkeypatch.setitem(sys.modules, "lance_cuvs", backend)
    with pytest.raises(ImportError, match="Upgrade 'pylance-cuvs'.*'dataset_version'"):
        dataset.create_index(
            "vector", "IVF_PQ", accelerator="cuvs", num_partitions=2, num_sub_vectors=4
        )


def test_create_index_cuvs_requires_bucket_buffer_rows_aware_backend(
    tmp_path, monkeypatch
):
    dataset = lance.write_dataset(create_table(nvec=16, ndim=16), tmp_path)

    def build_ivf_pq_artifact(
        dataset_uri,
        column,
        *,
        dataset_version,
        training,
        artifact_uri,
        batch_size,
        filter_nan,
        storage_options,
    ):
        pytest.fail("A backend without bucket_buffer_rows must not be called")

    backend = SimpleNamespace(
        train_ivf_pq=Mock(return_value=_fake_cuvs_training(num_bits=8)),
        build_ivf_pq_artifact=build_ivf_pq_artifact,
    )
    monkeypatch.setitem(sys.modules, "lance_cuvs", backend)
    with pytest.raises(
        ImportError, match="Upgrade 'pylance-cuvs'.*'bucket_buffer_rows'"
    ):
        dataset.create_index(
            "vector",
            "IVF_PQ",
            accelerator="cuvs",
            num_partitions=2,
            num_sub_vectors=4,
            cuvs_bucket_buffer_rows=65536,
        )


def test_cuvs_direct_io_uri(caplog):
    from lance.cuvs import _direct_io_uri

    assert _direct_io_uri("file:///data/ds") == "file+direct:///data/ds"
    assert _direct_io_uri("file+direct:///data/ds") == "file+direct:///data/ds"
    assert _direct_io_uri("/data/ds") == "file+direct:///data/ds"
    # Already escaped file URIs keep their escapes.
    assert _direct_io_uri("file:///data/a%23b") == "file+direct:///data/a%23b"
    # Characters with URI meaning are escaped in plain paths.
    assert _direct_io_uri("/data/vectors#run") == "file+direct:///data/vectors%23run"
    assert _direct_io_uri("/data/vectors?run") == "file+direct:///data/vectors%3Frun"
    assert _direct_io_uri("/data/vectors%41") == "file+direct:///data/vectors%2541"

    # O_DIRECT applies to local datasets only: other URIs pass through.
    with caplog.at_level("WARNING", logger="lance.cuvs"):
        assert _direct_io_uri("s3://bucket/ds") == "s3://bucket/ds"
    assert "ignored for the non-local dataset s3://bucket/ds" in caplog.text


@pytest.mark.parametrize("name", ["vectors#run", "vectors?run", "vectors%41"])
def test_cuvs_direct_io_uri_keeps_dataset_identity(tmp_path, name):
    from lance.cuvs import _direct_io_uri

    # A sibling named like the URI-truncated path must not be read instead.
    sibling = {
        "vectors#run": "vectors",
        "vectors?run": "vectors",
        "vectors%41": "vectorsA",
    }
    lance.write_dataset(pa.table({"id": [99]}), tmp_path / sibling[name])
    source = lance.write_dataset(pa.table({"id": [42]}), tmp_path / name)
    uri = _direct_io_uri(source.uri)
    # file+direct and file share the file provider; buffered reads avoid needing
    # O_DIRECT support from the test filesystem.
    buffered = uri.replace("file+direct:", "file:", 1)
    assert lance.dataset(buffered).to_table()["id"].to_pylist() == [42]


def test_create_index_cuvs_rejects_non_bool_direct_io(tmp_path, monkeypatch):
    dataset = lance.write_dataset(create_table(nvec=16, ndim=16), tmp_path)
    monkeypatch.setitem(sys.modules, "lance_cuvs", None)
    with pytest.raises(TypeError, match="cuvs_direct_io must be a bool, got str"):
        dataset.create_index(
            "vector",
            "IVF_PQ",
            accelerator="cuvs",
            num_partitions=2,
            num_sub_vectors=4,
            cuvs_direct_io="yes",
        )


@pytest.mark.parametrize(
    ("value", "error", "message"),
    [
        (0, ValueError, "cuvs_bucket_buffer_rows must be greater than zero"),
        (-1, ValueError, "cuvs_bucket_buffer_rows must be greater than zero"),
        (True, TypeError, "cuvs_bucket_buffer_rows must be an integer, not bool"),
        ("64", TypeError, "cannot be interpreted as an integer"),
        (1.5, TypeError, "cannot be interpreted as an integer"),
    ],
)
def test_create_index_cuvs_rejects_invalid_bucket_buffer_rows(
    tmp_path, monkeypatch, value, error, message
):
    dataset = lance.write_dataset(create_table(nvec=16, ndim=16), tmp_path)
    monkeypatch.setitem(sys.modules, "lance_cuvs", None)
    with pytest.raises(error, match=message):
        dataset.create_index(
            "vector",
            "IVF_PQ",
            accelerator="cuvs",
            num_partitions=2,
            num_sub_vectors=4,
            cuvs_bucket_buffer_rows=value,
        )


def test_create_index_cuvs_propagates_backend_type_error(tmp_path, monkeypatch):
    dataset = lance.write_dataset(create_table(nvec=16, ndim=16), tmp_path)
    backend_error = TypeError("backend failed while processing training options")
    monkeypatch.setitem(
        sys.modules,
        "lance_cuvs",
        SimpleNamespace(
            train_ivf_pq=Mock(side_effect=backend_error), build_ivf_pq_artifact=Mock()
        ),
    )
    with pytest.raises(TypeError) as exc:
        dataset.create_index(
            "vector", "IVF_PQ", accelerator="cuvs", num_partitions=2, num_sub_vectors=4
        )
    assert exc.value is backend_error


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"fragment_ids": [0]}, "requires a whole-dataset build"),
        ({"train": False}, "requires train=True"),
        ({"index_file_version": "legacy"}, "requires index_file_version='V3'"),
        ({"retrain": True}, "requires retrain=False"),
        ({"precomputed_partition_dataset": "supplied"}, "precomputed inputs"),
        ({"precomputed_partition_artifact_uri": "supplied"}, "precomputed inputs"),
        ({"precomputed_shuffle_buffers": ["supplied"]}, "precomputed inputs"),
    ],
)
def test_create_index_cuvs_rejects_incompatible_inputs(
    tmp_path, monkeypatch, options, message
):
    dataset = lance.write_dataset(create_table(nvec=16, ndim=16), tmp_path)
    monkeypatch.setitem(sys.modules, "lance_cuvs", None)
    with pytest.raises(ValueError, match=message):
        dataset.create_index(
            "vector",
            "IVF_PQ",
            accelerator="cuvs",
            num_partitions=2,
            num_sub_vectors=4,
            **options,
        )


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"retrain": True}, "cannot be used with retrain=true"),
        ({"precomputed_partitions_file": "partitions.lance"}, "are mutually exclusive"),
    ],
)
def test_create_index_rejects_incompatible_partition_artifact(
    tmp_path, options, message
):
    dataset = lance.write_dataset(create_table(nvec=16, ndim=16), tmp_path / "vectors")
    training = _fake_cuvs_training(num_bits=8)
    with pytest.raises(ValueError, match=message):
        dataset.create_index(
            "vector",
            "IVF_PQ",
            num_partitions=2,
            num_sub_vectors=4,
            ivf_centroids=training.ivf_centroids(),
            pq_codebook=training.pq_codebook(),
            precomputed_partition_artifact_uri=str(tmp_path / "artifact"),
            **options,
        )


def test_use_index(dataset, tmp_path):
    ann_ds = lance.write_dataset(dataset.to_table(), tmp_path / "indexed.lance")
    ann_ds = ann_ds.create_index(
        "vector", index_type="IVF_PQ", num_partitions=4, num_sub_vectors=16
    )
    q = np.random.randn(128)
    expected = dataset.to_table(
        columns=["id"],
        nearest={
            "column": "vector",
            "q": q,
            "k": 12,  # Use non-default k
        },
    )["id"].to_numpy()

    actual = ann_ds.to_table(
        columns=["id"],
        nearest={"column": "vector", "q": q, "k": 12, "use_index": False},
    )["id"].to_numpy()

    assert np.all(expected == actual)

    # Can omit k but provide limit
    actual = ann_ds.to_table(
        columns=["id"],
        nearest={"column": "vector", "q": q, "use_index": False},
        limit=12,
    )["id"].to_numpy()
    assert np.all(expected == actual)


def test_nearest_errors(dataset, tmp_path):
    import pandas as pd

    with pytest.raises(ValueError, match="does not match index column size"):
        dataset.to_table(
            columns=["id"],
            nearest={"column": "vector", "q": np.random.randn(127), "k": 10},
        )

    df = pd.DataFrame({"a": [5], "b": [10]})
    ds = lance.write_dataset(pa.Table.from_pandas(df), tmp_path / "dataset.lance")

    with pytest.raises(TypeError, match="must be a vector"):
        ds.to_table(nearest={"column": "a", "q": np.random.randn(128), "k": 10})


def test_has_index(dataset, tmp_path):
    assert not dataset.has_index
    ann_ds = lance.write_dataset(dataset.to_table(), tmp_path / "indexed.lance")
    ann_ds = ann_ds.create_index(
        "vector", index_type="IVF_PQ", num_partitions=4, num_sub_vectors=16
    )
    assert ann_ds.has_index

    assert ann_ds.describe_indices()[0].field_names == ["vector"]


def test_index_type(tmp_path):
    index_cases = [
        ("IVF_PQ", {"num_sub_vectors": 4, "num_bits": 4}),
        (
            "IVF_HNSW_SQ",
            {"max_level": 2, "m": 4, "ef_construction": 16},
        ),
        (
            "IVF_HNSW_PQ",
            {
                "num_sub_vectors": 4,
                "num_bits": 4,
                "max_level": 2,
                "m": 4,
                "ef_construction": 16,
            },
        ),
        (
            "IVF_HNSW_FLAT",
            {"max_level": 2, "m": 4, "ef_construction": 16},
        ),
        (
            "IVF_HNSW_RQ",
            {"num_bits": 5, "max_level": 2, "m": 4, "ef_construction": 16},
        ),
    ]
    rng = np.random.default_rng(42)
    vectors = rng.standard_normal((64, 32), dtype=np.float32)
    table = vec_to_table(data=vectors).append_column("id", pa.array(range(64)))
    ann_ds = lance.write_dataset(table, tmp_path / "replace_index_type")
    assert not ann_ds.has_index

    for case_index, (index_type, index_options) in enumerate(index_cases):
        ann_ds = ann_ds.create_index(
            "vector",
            index_type=index_type,
            num_partitions=1,
            max_iters=2,
            sample_rate=2,
            replace=case_index > 0,
            **index_options,
        )
        stats = ann_ds.stats.index_stats("vector_idx")
        assert stats["index_type"] == index_type
        assert stats["num_indices"] == 1
        indices = ann_ds.describe_indices()
        assert len(indices) == 1
        assert indices[0].field_names == ["vector"]

        nearest = {
            "column": "vector",
            "q": vectors[0],
            "k": 10,
            "nprobes": 1,
            "refine_factor": 4,
        }
        if "HNSW" in index_type:
            nearest["ef"] = 64
        actual = ann_ds.to_table(columns=["id"], nearest=nearest)
        expected = ann_ds.to_table(
            columns=["id"],
            nearest={
                "column": "vector",
                "q": vectors[0],
                "k": 10,
                "use_index": False,
            },
        )
        actual_ids = set(actual["id"].to_pylist())
        expected_ids = set(expected["id"].to_pylist())
        assert actual.num_rows == 10
        assert len(actual_ids) == 10
        assert len(actual_ids & expected_ids) / len(expected_ids) >= 0.5


@pytest.mark.parametrize("approx_mode", ["normal", "accurate"])
def test_ivf_rq_dot_query_scale_invariance(tmp_path, approx_mode):
    rng = np.random.default_rng(20260921)
    vectors = rng.normal(size=(128, 64)).astype(np.float32)
    center = rng.normal(size=64).astype(np.float32)
    vectors[:64] += 2 * center
    vectors[64:] -= 2 * center
    centroids = np.stack([2 * center, -2 * center])
    table = vec_to_table(data=vectors).append_column("id", pa.array(range(128)))
    ds = lance.write_dataset(table, tmp_path / "scale.lance", max_rows_per_file=64)
    ds = ds.create_index(
        "vector",
        "IVF_RQ",
        metric="dot",
        num_bits=5,
        num_partitions=2,
        ivf_centroids=centroids,
    )
    assert len(ds.get_fragments()) == 2
    for q in vectors[[3, 97]]:
        truth = set(np.argsort(-(vectors.astype(np.float64) @ q))[:10])
        for k in [10, len(vectors)]:
            reference = None
            for scale in [1.0, 0.125, 8.0]:
                result = ds.to_table(
                    columns=["id", "_distance"],
                    nearest={
                        "column": "vector",
                        "q": q * scale,
                        "k": k,
                        "metric": "dot",
                        "nprobes": 2,
                        "approx_mode": approx_mode,
                    },
                )
                ids = result["id"].to_numpy()
                distances = result["_distance"].to_numpy()
                assert len(set(ids[:10]) & truth) / 10 >= 0.5
                if reference is None:
                    reference = (ids, distances)
                else:
                    np.testing.assert_array_equal(ids, reference[0])
                    np.testing.assert_allclose(
                        distances,
                        1 + scale * (reference[1] - 1),
                        rtol=2e-4,
                        atol=2e-4,
                    )


def test_create_dot_index(tmp_path):
    rng = np.random.default_rng(42)
    table = vec_to_table(data=rng.standard_normal((64, 32), dtype=np.float32))
    ann_ds = lance.write_dataset(table, tmp_path / "indexed.lance")
    assert not ann_ds.has_index
    ann_ds = ann_ds.create_index(
        "vector",
        index_type="IVF_PQ",
        num_partitions=1,
        num_sub_vectors=4,
        num_bits=4,
        max_iters=2,
        metric="dot",
    )
    assert ann_ds.has_index


def test_create_4bit_ivf_pq_index(tmp_path):
    rng = np.random.default_rng(42)
    table = vec_to_table(data=rng.standard_normal((32, 32), dtype=np.float32))
    ann_ds = lance.write_dataset(table, tmp_path / "indexed.lance")
    assert not ann_ds.has_index
    ann_ds = ann_ds.create_index(
        "vector",
        index_type="IVF_PQ",
        num_partitions=1,
        num_sub_vectors=4,
        num_bits=4,
        max_iters=2,
        metric="l2",
    )
    index = ann_ds.stats.index_stats("vector_idx")
    assert index["indices"][0]["sub_index"]["nbits"] == 4


def test_create_ivf_pq_with_target_partition_size(dataset, tmp_path):
    ann_ds = lance.write_dataset(dataset.to_table(), tmp_path / "indexed.lance")
    ann_ds = ann_ds.create_index(
        "vector",
        index_type="IVF_PQ",
        num_sub_vectors=16,
        target_partition_size=1000,
    )
    assert ann_ds.stats.index_stats("vector_idx")["indices"][0]["num_partitions"] == 1

    ann_ds = ann_ds.create_index(
        "vector",
        index_type="IVF_PQ",
        num_sub_vectors=16,
        target_partition_size=500,
        replace=True,
    )
    assert ann_ds.stats.index_stats("vector_idx")["indices"][0]["num_partitions"] == 2

    # setting both num_partitions and target_partition_size will use num_partitions
    ann_ds = ann_ds.create_index(
        "vector",
        index_type="IVF_PQ",
        num_sub_vectors=16,
        num_partitions=2,
        target_partition_size=1000,
        replace=True,
    )
    assert ann_ds.stats.index_stats("vector_idx")["indices"][0]["num_partitions"] == 2


def test_target_partition_size_to_num_partitions_clamps():
    assert _target_partition_size_to_num_partitions(1000, 1000) == 1
    assert _target_partition_size_to_num_partitions(1000, 500) == 2
    assert _target_partition_size_to_num_partitions(8192 * 5000, 8192) == 4096


def test_index_size_stats(tmp_path: Path):
    num_rows = 512
    dims = 32
    schema = pa.schema([pa.field("a", pa.list_(pa.float32(), dims), False)])
    values = pc.random(num_rows * dims).cast("float32")
    table = pa.Table.from_pydict(
        {"a": pa.FixedSizeListArray.from_arrays(values, dims)}, schema=schema
    )

    base_dir = tmp_path / "test"

    dataset = lance.write_dataset(table, base_dir)

    index_name = "vec_idx"
    dataset.create_index(
        "a", "IVF_PQ", name=index_name, num_partitions=2, num_sub_vectors=1
    )

    # Expect to see non-zero sizes here but all sizes are zero
    stats = dataset.stats.index_stats(index_name)
    stats = stats["indices"][0]
    assert stats["partitions"][0]["size"] + stats["partitions"][1]["size"] == num_rows


def test_ivf_flat_over_binary_vector(tmp_path):
    dim = 128
    nvec = 1000
    data = np.random.randint(0, 256, (nvec, dim // 8)).tolist()
    array = pa.array(data, type=pa.list_(pa.uint8(), dim // 8))
    tbl = pa.Table.from_pydict({"vector": array})
    ds = lance.write_dataset(tbl, tmp_path)
    ds.create_index("vector", index_type="IVF_FLAT", num_partitions=4, metric="hamming")
    stats = ds.stats.index_stats("vector_idx")
    assert stats["indices"][0]["metric_type"] == "hamming"
    assert stats["index_type"] == "IVF_FLAT"

    query = np.random.randint(0, 256, dim // 8).astype(np.uint8)
    ds.to_table(
        nearest={
            "column": "vector",
            "q": query,
            "k": 10,
            "metric": "hamming",
        }
    )


def test_ivf_flat_respects_index_metric_binary(tmp_path):
    # Searching with binary vectors should default to hamming distance
    table = pa.Table.from_pydict(
        {
            "vector": pa.array([[0], [128], [255]], type=pa.list_(pa.uint8(), 1)),
            "id": pa.array([0, 1, 2], type=pa.int32()),
        }
    )

    ds = lance.write_dataset(table, tmp_path)
    ds = ds.create_index(
        "vector",
        index_type="IVF_FLAT",
        num_partitions=1,
        metric="hamming",
    )

    query = np.array([128], dtype=np.uint8)

    # Search should succeed and use the index's Hamming metric.
    indexed = ds.scanner(
        columns=["id"],
        nearest={
            "column": "vector",
            "q": query,
            "k": 3,
        },
    )
    plan = indexed.explain_plan()
    indexed = indexed.to_table()

    # Should succeed even though user asked for L2 (index metric is used).
    assert indexed["id"].to_pylist() == [1, 0, 2]
    assert "metric=Hamming" in plan
    assert "metric=L2" not in plan


def test_bruteforce_uses_user_metric(tmp_path):
    # Even if an index exists, a brute-force scan (use_index=False) should
    # respect the user-specified metric instead of the index metric.
    vectors = np.array(
        [
            [10.0, 10.0],  # Large magnitude, best under dot product
            [-1.0, -1.0],
            [1.0, 1.0],  # Closest under L2
        ],
        dtype=np.float32,
    )
    table = pa.Table.from_pydict(
        {
            "vector": pa.array(vectors.tolist(), type=pa.list_(pa.float32(), 2)),
            "id": pa.array([0, 1, 2], type=pa.int32()),
        }
    )

    ds = lance.write_dataset(table, tmp_path)
    # Build an index with L2 metric.
    ds = ds.create_index(
        "vector",
        index_type="IVF_FLAT",
        num_partitions=1,
        metric="l2",
    )

    query = np.array([1.0, 1.0], dtype=np.float32)

    # Brute-force search should honor the requested dot metric (not the index's L2).
    brute_force = ds.to_table(
        columns=["id"],
        nearest={
            "column": "vector",
            "q": query,
            "k": 3,
            "metric": "dot",
            "use_index": False,
        },
    )

    # Under dot product the largest magnitude vector ranks first; under L2 it is last.
    assert brute_force["id"].to_pylist() == [0, 2, 1]


def test_create_ivf_sq_index(dataset, tmp_path):
    assert not dataset.has_index
    ann_ds = lance.write_dataset(dataset.to_table(), tmp_path / "indexed.lance")
    ann_ds = ann_ds.create_index(
        "vector",
        index_type="IVF_SQ",
        num_partitions=4,
    )
    assert ann_ds.describe_indices()[0].field_names == ["vector"]


@pytest.mark.parametrize("index_type", ["IVF_SQ", "IVF_HNSW_SQ"])
@pytest.mark.parametrize("metric", ["L2", "cosine", "dot"])
@pytest.mark.parametrize("factor", [1, 3])
@pytest.mark.parametrize("exact_refine", [False, True])
def test_sq_quantized_refinement(index_type, metric, factor, exact_refine):
    rng = np.random.default_rng(42)
    mat = rng.standard_normal((64, 8)).astype(np.float32)
    table = vec_to_table(data=mat).append_column("id", pa.array(range(64)))
    ds = lance.write_dataset(table, "memory://", max_rows_per_file=32)
    ds.create_index(
        "vector",
        index_type=index_type,
        metric=metric,
        num_partitions=2,
        max_iters=2,
        m=4,
        ef_construction=16,
    )
    nearest = {
        "column": "vector",
        "q": mat[5],
        "k": 5,
        "metric": metric,
        "nprobes": 2,
        "ef": 64,
    }
    truth = ds.to_table(nearest={**nearest, "use_index": False}, columns=["id"])
    native = ds.to_table(nearest=nearest, columns=["id"])
    options = {**nearest, "quantized_refine_factor": factor}
    if exact_refine:
        options["refine_factor"] = 2
    result = ds.to_table(nearest=options, columns=["id"])
    expected = truth if exact_refine else native
    assert result["id"].to_pylist() == expected["id"].to_pylist()
    np.testing.assert_allclose(result["_distance"], expected["_distance"], atol=1e-6)
    assert len(set(result["id"].to_pylist()) & set(truth["id"].to_pylist())) / 5 >= 0.5

    # SQ bounds and selective filters keep native search semantics.
    lower = result["_distance"][1].as_py()
    bounded = ds.to_table(
        nearest={**options, "distance_range": (lower, None)},
        filter="id % 3 = 0",
        prefilter=True,
        columns=["id"],
    )
    assert all(value >= lower for value in bounded["_distance"].to_pylist())
    assert all(value % 3 == 0 for value in bounded["id"].to_pylist())


@pytest.mark.parametrize("index_type", ["IVF_SQ", "IVF_HNSW_SQ"])
def test_sq_quantized_refinement_invalid_rows_and_fallback(index_type):
    rng = np.random.default_rng(7)
    mat = rng.standard_normal((32, 8)).astype(np.float32)
    vectors = mat.tolist() + [None, [float("nan")] * 8, [float("inf")] * 8]
    table = pa.table(
        {
            "vector": pa.array(vectors, type=pa.list_(pa.float32(), 8)),
            "id": range(len(vectors)),
        }
    )
    ds = lance.write_dataset(table, "memory://", max_rows_per_file=16)
    ds.create_index(
        "vector",
        index_type=index_type,
        num_partitions=2,
        max_iters=2,
        m=4,
        ef_construction=16,
    )
    nearest = {
        "column": "vector",
        "q": mat[0],
        "k": 5,
        "nprobes": 2,
        "quantized_refine_factor": 2,
    }
    result = ds.to_table(nearest=nearest, columns=["id"])
    assert result.num_rows == 5
    assert set(result["id"].to_pylist()).issubset(set(range(32)))
    assert np.isfinite(result["_distance"].to_numpy()).all()
    ds.delete("id = 0")
    assert 0 not in ds.to_table(nearest=nearest, columns=["id"])["id"].to_pylist()

    append = pa.table(
        {
            "vector": pa.array([mat[0].tolist()], type=pa.list_(pa.float32(), 8)),
            "id": [35],
        }
    )
    ds = lance.write_dataset(append, ds, mode="append")
    result = ds.to_table(nearest=nearest, columns=["id"])
    assert result["id"][0].as_py() == 35
    exact = ds.to_table(nearest={**nearest, "refine_factor": 2}, columns=["id"])
    assert exact["id"][0].as_py() == 35
    assert exact["_distance"][0].as_py() == 0.0


@pytest.mark.parametrize("index_type", ["IVF_SQ", "IVF_HNSW_SQ"])
@pytest.mark.parametrize("rows", [[], [None] * 4])
def test_sq_quantized_refinement_empty(index_type, rows):
    ds = lance.write_dataset(
        pa.table({"vector": pa.array(rows, type=pa.list_(pa.float32(), 8))}),
        "memory://",
    )
    ds.create_index("vector", index_type=index_type, num_partitions=1)
    nearest = {
        "column": "vector",
        "q": [0.5] * 8,
        "k": 5,
        "quantized_refine_factor": 2,
    }
    result = ds.to_table(nearest=nearest)
    assert result.num_rows == 0
    segment = ds.describe_indices()[0].segments[0].uuid
    selected = ds.scanner(index_segments=[segment], nearest=nearest).to_table()
    assert selected.num_rows == 0


def test_sq_quantized_refinement_validates_ef():
    mat = np.random.default_rng(42).standard_normal((32, 8)).astype(np.float32)
    ds = lance.write_dataset(vec_to_table(data=mat), "memory://")
    ds.create_index(
        "vector", index_type="IVF_HNSW_SQ", num_partitions=1, m=4, ef_construction=16
    )
    nearest = {
        "column": "vector",
        "q": mat[0],
        "k": 5,
        "quantized_refine_factor": 3,
        "ef": 14,
    }
    with pytest.raises((ValueError, OSError), match="ef=14, candidate_count=15"):
        ds.to_table(nearest=nearest)
    nearest["ef"] = 15
    assert ds.to_table(nearest=nearest).num_rows == 5
    with pytest.raises((ValueError, OSError), match="candidate_count=30"):
        ds.to_table(nearest={**nearest, "refine_factor": 2})


def test_create_ivf_rq_index():
    ds = lance.write_dataset(create_table(), "memory://")
    ds = ds.create_index(
        "vector",
        index_type="IVF_RQ",
        num_partitions=4,
    )
    assert ds.describe_indices()[0].field_names == ["vector"]
    stats = ds.stats.index_stats("vector_idx")
    assert stats["indices"][0]["sub_index"]["num_bits"] == 5
    assert stats["indices"][0]["sub_index"]["packed"] is True

    # An emptied table still takes the index; it carries its settings and
    # covers nothing until there is data to train on.
    ds.delete("id>=0")
    ds = ds.create_index(
        "vector",
        index_type="IVF_RQ",
        num_partitions=4,
        num_bits=1,
        replace=True,
    )
    stats = ds.stats.index_stats("vector_idx")
    assert stats["num_indexed_rows"] == 0
    assert stats["num_unindexed_rows"] == 0

    zero_vectors = np.zeros((1000, 128)).astype(np.float32).tolist()
    tbl = pa.Table.from_pydict(
        {"vector": pa.array(zero_vectors, type=pa.list_(pa.float32(), 128))}
    )
    ds = lance.write_dataset(tbl, "memory://", mode="overwrite")
    ds = ds.create_index(
        "vector",
        index_type="IVF_RQ",
        num_partitions=4,
        num_bits=1,
    )

    res = ds.to_table(
        nearest={
            "column": "vector",
            "q": np.zeros(128),
            "k": 10,
        }
    )
    assert res.num_rows == 10
    assert res["_distance"].to_numpy().min() == 0.0
    assert res["_distance"].to_numpy().max() == 0.0


def test_build_rq_model_default_num_bits():
    from lance.lance import indices

    model = json.loads(indices.build_rq_model(dimension=8))
    assert model["num_bits"] == 5


def test_create_ivf_rq_skip_transpose():
    ds = lance.write_dataset(create_table(), "memory://")
    ds = ds.create_index(
        "vector",
        index_type="IVF_RQ",
        num_partitions=4,
        num_bits=1,
        skip_transpose=True,
    )
    stats = ds.stats.index_stats("vector_idx")
    assert stats["indices"][0]["sub_index"]["packed"] is False


def _assert_recall_at_least(ds, query, metric=None, k=10, recall_requirement=0.5):
    nearest = {"column": "vector", "q": query, "k": k}
    if metric is not None:
        nearest["metric"] = metric

    gt_ids = ds.to_table(nearest=nearest, columns=["id"])["id"].to_numpy()
    create_index_kwargs = {
        "index_type": "IVF_RQ",
        "num_partitions": 4,
        "num_bits": 9,
    }
    if metric is not None:
        create_index_kwargs["metric"] = metric
    indexed = ds.create_index("vector", **create_index_kwargs)
    result_ids = indexed.to_table(nearest=nearest, columns=["id"])["id"].to_numpy()

    assert result_ids.shape[0] == k
    recall = len(set(gt_ids) & set(result_ids)) / k
    assert recall >= recall_requirement, (
        f"recall={recall}, gt={gt_ids}, result={result_ids}"
    )
    return indexed


def test_create_ivf_rq_multi_bit_searches_l2_and_cosine():
    rng = np.random.default_rng(42)
    mat = rng.standard_normal((1000, 128)).astype(np.float32)
    tbl = vec_to_table(data=mat).append_column("id", pa.array(range(len(mat))))

    ds = lance.write_dataset(tbl, "memory://")
    ds = _assert_recall_at_least(ds, mat[0])
    stats = ds.stats.index_stats("vector_idx")
    assert stats["indices"][0]["sub_index"]["num_bits"] == 9
    assert stats["indices"][0]["sub_index"]["query_estimator"] == "raw_query"
    for approx_mode in ["fast", "normal", "accurate"]:
        result = ds.to_table(
            nearest={
                "column": "vector",
                "q": mat[0],
                "k": 10,
                "approx_mode": approx_mode,
            },
            columns=["id"],
        )
        assert result.num_rows == 10

    quantized_refined = ds.to_table(
        nearest={
            "column": "vector",
            "q": mat[0],
            "k": 10,
            "quantized_refine_factor": 4,
        },
        columns=["id"],
    )
    assert quantized_refined.num_rows == 10

    cosine_ds = lance.write_dataset(tbl, "memory://")
    cosine_ds = _assert_recall_at_least(cosine_ds, mat[1], metric="cosine")
    cosine_stats = cosine_ds.stats.index_stats("vector_idx")
    assert cosine_stats["indices"][0]["sub_index"]["num_bits"] == 9
    assert cosine_stats["indices"][0]["sub_index"]["query_estimator"] == "raw_query"


def test_create_ivf_rq_requires_dim_divisible_by_8():
    vectors = np.zeros((1000, 30), dtype=np.float32).tolist()
    tbl = pa.Table.from_pydict(
        {"vector": pa.array(vectors, type=pa.list_(pa.float32(), 30))}
    )
    ds = lance.write_dataset(tbl, "memory://", mode="overwrite")

    with pytest.raises(
        ValueError, match="vector dimension must be divisible by 8 for IVF_RQ"
    ):
        ds.create_index(
            "vector",
            index_type="IVF_RQ",
            num_partitions=4,
            num_bits=1,
        )


def test_create_ivf_rq_mostly_null():
    ndim = 128
    nvec = 100
    nnull = 9900
    vectors = np.random.randn(nvec, ndim).astype(np.float32).tolist()
    vectors += [None] * nnull
    tbl = pa.table(
        {
            "vector": pa.array(vectors, type=pa.list_(pa.float32(), ndim)),
            "id": pa.array(range(nvec + nnull), type=pa.int32()),
        }
    )
    ds = lance.write_dataset(tbl, "memory://")
    ds = ds.create_index(
        "vector",
        index_type="IVF_RQ",
        num_partitions=4,
        num_bits=1,
    )

    q = np.random.randn(ndim).astype(np.float32)
    result = ds.to_table(
        nearest={"column": "vector", "q": q, "k": 10},
    )
    assert result.num_rows == 10


def test_multivec_ann(indexed_multivec_dataset: lance.LanceDataset):
    rng = np.random.default_rng(42)
    query = rng.random((5, 128))
    results = indexed_multivec_dataset.scanner(
        nearest={
            "column": "vector",
            "q": query,
            "k": 100,
            "nprobes": 1,
            "refine_factor": 2,
        }
    ).to_table()
    assert results.num_rows == 100
    assert results["vector"].type == pa.list_(pa.list_(pa.float32(), 128))
    assert len(results["vector"][0]) == 5
    ground_truth = indexed_multivec_dataset.to_table(
        columns=["id"],
        nearest={"column": "vector", "q": query, "k": 100, "use_index": False},
    )
    actual_ids = set(results["id"].to_pylist())
    expected_ids = set(ground_truth["id"].to_pylist())
    assert len(actual_ids & expected_ids) / len(expected_ids) >= 0.5

    # query with single vector also works
    query = rng.random(128)
    results = indexed_multivec_dataset.to_table(
        nearest={"column": "vector", "q": query, "k": 100}
    )
    # we don't verify the number of results here,
    # because for multivector, it's not guaranteed to return k results
    assert results["vector"].type == pa.list_(pa.list_(pa.float32(), 128))
    assert len(results["vector"][0]) == 5

    query = [query, query]
    doubled_results = indexed_multivec_dataset.to_table(
        nearest={"column": "vector", "q": query, "k": 100}
    )
    assert len(results) == len(doubled_results)
    for i in range(len(results)):
        assert (
            results["_distance"][i].as_py() * 2
            == doubled_results["_distance"][i].as_py()
        )

    # query with a vector that dim not match
    query = rng.random(256)
    with pytest.raises(ValueError, match="does not match index column size"):
        indexed_multivec_dataset.to_table(
            nearest={"column": "vector", "q": query, "k": 100}
        )

    # query with a list of vectors that some dim not match
    query = [rng.random(128)] * 5 + [rng.random(256)]
    with pytest.raises(ValueError, match="All query vectors must have the same length"):
        indexed_multivec_dataset.to_table(
            nearest={"column": "vector", "q": query, "k": 100}
        )


def test_multivec_warp(indexed_multivec_dataset: lance.LanceDataset):
    rng = np.random.default_rng(42)
    query = rng.random((5, 128))
    nearest = {"column": "vector", "q": query, "k": 100, "nprobes": 1}
    plan = indexed_multivec_dataset.scanner(nearest=nearest).explain_plan()
    assert "Warp: k=100, nprobes=1, imputation_rank=default" in plan

    nearest["warp_imputation_rank"] = 500
    plan = indexed_multivec_dataset.scanner(nearest=nearest).explain_plan()
    assert "Warp: k=100, nprobes=1, imputation_rank=500" in plan

    results = indexed_multivec_dataset.to_table(columns=["id"], nearest=nearest)
    assert results.num_rows == 100
    ground_truth = indexed_multivec_dataset.to_table(
        columns=["id"],
        nearest={"column": "vector", "q": query, "k": 100, "use_index": False},
    )
    actual_ids = set(results["id"].to_pylist())
    expected_ids = set(ground_truth["id"].to_pylist())
    assert len(actual_ids & expected_ids) / len(expected_ids) >= 0.5


def test_multivec_falls_back_to_xtr(tmp_path: Path, monkeypatch):
    rng = np.random.default_rng(42)
    vector_type = pa.list_(pa.list_(pa.float32(), 8))
    vectors = [rng.random((3, 8)).tolist() for _ in range(300)]
    table = pa.table({"id": range(300), "vector": pa.array(vectors, type=vector_type)})
    dataset = lance.write_dataset(table, tmp_path / "hnsw_multivec.lance")
    dataset.create_index(
        "vector", index_type="IVF_HNSW_SQ", metric="cosine", num_partitions=2
    )
    nearest = {"column": "vector", "q": rng.random((2, 8)), "k": 10}
    assert "Warp:" not in dataset.scanner(nearest=nearest).explain_plan()
    assert dataset.to_table(nearest=nearest).num_rows == 10

    # XTR's per-token routing uses Auto's configuration, including with
    # refinement.
    monkeypatch.setenv("LANCE_AUTO_PROBE_MARGIN", "invalid")
    for refine_factor in (None, 2):
        with pytest.raises(pa.ArrowInvalid, match="LANCE_AUTO_PROBE_MARGIN"):
            dataset.to_table(nearest={**nearest, "refine_factor": refine_factor})


def test_multivec_search_paths(tmp_path: Path):
    vector_type = pa.list_(pa.list_(pa.float32(), 2))
    query = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    uri = tmp_path / "multivec_distance.lance"

    indexed_rows = pa.table(
        {
            "id": pa.array([0, 1], type=pa.int32()),
            "vector": pa.array(
                [
                    [[1.0, 0.0], [0.0, 1.0]],
                    [[1.0, 0.0], [1.0, 0.0]],
                ],
                type=vector_type,
            ),
        }
    )
    dataset = lance.write_dataset(indexed_rows, uri)
    dataset = dataset.create_index(
        "vector",
        index_type="IVF_FLAT",
        metric="cosine",
        num_partitions=1,
    )

    unindexed_rows = pa.table(
        {
            "id": pa.array([2, 3], type=pa.int32()),
            "vector": pa.array(
                [
                    [[1.0, 0.0], [0.0, 1.0]],
                    [[-1.0, 0.0], [0.0, -1.0]],
                ],
                type=vector_type,
            ),
        }
    )
    dataset = lance.write_dataset(unindexed_rows, uri, mode="append")

    nearest = {"column": "vector", "q": query, "k": 4, "metric": "cosine"}
    flat = dataset.to_table(columns=["id"], nearest={**nearest, "use_index": False})
    mixed = dataset.to_table(columns=["id"], nearest=nearest)

    dataset.optimize.optimize_indices()
    fully_indexed = dataset.to_table(columns=["id"], nearest=nearest, fast_search=True)

    for result in [flat, mixed, fully_indexed]:
        assert result["id"].to_pylist() == [0, 2, 1, 3]
        np.testing.assert_allclose(result["_distance"].to_numpy(), [0.0, 0.0, 1.0, 2.0])


def test_pre_populated_ivf_centroids(dataset, tmp_path: Path):
    centroids = np.random.randn(5, 128).astype(np.float32)  # IVF5
    dataset_with_index = dataset.create_index(
        ["vector"],
        index_type="IVF_PQ",
        metric="cosine",
        ivf_centroids=centroids,
        num_partitions=5,
        num_sub_vectors=8,
    )

    q = np.random.randn(128)
    actual = dataset_with_index.to_table(
        columns=["id"],
        nearest={"column": "vector", "q": q, "k": 10, "use_index": False},
    )["id"].to_numpy()
    assert len(actual) == 10

    index_meta = dataset_with_index.describe_indices()[0]
    index_uuid = index_meta.segments[0].uuid
    assert len(index_uuid) == 36
    assert index_meta.segments[0].fragment_ids == {0}

    expected_filepath = str(tmp_path / "_indices" / index_uuid / "index.idx")
    if platform.system() == "Windows":
        expected_filepath = expected_filepath.replace("\\", "/")
    expected_statistics = {
        "index_type": "IVF_PQ",
        "uuid": index_uuid,
        "uri": expected_filepath,
        "metric_type": "cosine",
        "num_partitions": 5,
        "sub_index": {
            "dimension": 128,
            "index_type": "PQ",
            "metric_type": "l2",
            "nbits": 8,
            "num_sub_vectors": 8,
            "transposed": True,
        },
        "index_file_version": IndexFileVersion.V3,
    }

    with pytest.raises(KeyError, match='Index "non-existent_idx" not found'):
        # increase 1 miss of index_cache.metadata_cache
        assert dataset_with_index.stats.index_stats("non-existent_idx")
    with pytest.raises(KeyError, match='Index "" not found'):
        # increase 1 miss of index_cache.metadata_cache
        assert dataset_with_index.stats.index_stats("")
    with pytest.raises(TypeError):
        dataset_with_index.stats.index_stats()

    # increase 1 hit of index_cache.metadata_cache
    actual_statistics = dataset_with_index.stats.index_stats("vector_idx")
    assert actual_statistics["num_indexed_rows"] == 1000
    assert actual_statistics["num_unindexed_rows"] == 0

    idx_stats = actual_statistics["indices"][0]
    partitions = idx_stats.pop("partitions")
    idx_stats.pop("centroids")
    idx_stats.pop("loss")
    assert idx_stats == expected_statistics
    assert len(partitions) == 5
    partition_keys = {"size"}
    assert all([partition_keys == set(p.keys()) for p in partitions])

    # num_partitions is deprecated in favor of target_partition_size, so
    # centroids supplied without it must not be rejected. Seven clusters, so the
    # assertion below tells the new index apart from the five-cluster one above
    # and from the four target_partition_size would have picked.
    new_centroids = np.random.randn(7, 128).astype(np.float32)
    dataset_with_index = dataset.create_index(
        ["vector"],
        index_type="IVF_PQ",
        metric="cosine",
        ivf_centroids=new_centroids,
        # 1000 rows / 250 = 4, so this diverges from the centroid count.
        target_partition_size=250,
        num_sub_vectors=8,
        replace=True,
    )
    stats = dataset_with_index.stats.index_stats("vector_idx")
    assert stats["indices"][0]["num_partitions"] == 7

    # A count that disagrees with an explicitly passed num_partitions is still
    # rejected, and the message now names both numbers.
    with pytest.raises(ValueError, match="but num_partitions=4"):
        dataset.create_index(
            ["vector"],
            index_type="IVF_PQ",
            metric="cosine",
            ivf_centroids=new_centroids,
            num_partitions=4,
            num_sub_vectors=8,
        )

    # A zero-row array passes the 2D check, and the Rust residual step panics on
    # the empty centroid buffer.
    with pytest.raises(ValueError, match="at least one cluster"):
        dataset.create_index(
            ["vector"],
            index_type="IVF_PQ",
            metric="cosine",
            ivf_centroids=np.empty((0, 128), dtype=np.float32),
            num_sub_vectors=8,
            # Otherwise the duplicate-name check intercepts first.
            replace=True,
        )


def test_ivf_centroids_file_num_partitions_mismatch(dataset, tmp_path: Path):
    centroids = np.random.randn(4, 128).astype(np.float32)
    centroids_dir = tmp_path / "centroids"
    centroids_dir.mkdir()
    centroids_file = centroids_dir / "centroids.npy"
    np.save(centroids_file, centroids)

    with pytest.raises(ValueError, match="has 4 clusters, but num_partitions=8"):
        dataset.create_index(
            ["vector"],
            index_type="IVF_PQ",
            ivf_centroids_file=str(centroids_file),
            num_partitions=8,
            num_sub_vectors=8,
        )

    # Omitting num_partitions is the case that shows the file's count is what
    # sets the partition count; with num_partitions=4 the assertion would hold
    # either way.
    indexed = dataset.create_index(
        ["vector"],
        index_type="IVF_PQ",
        ivf_centroids_file=str(centroids_file),
        num_sub_vectors=8,
    )
    stats = indexed.stats.index_stats("vector_idx")
    assert stats["indices"][0]["num_partitions"] == 4


def test_hamming_uint8_numpy_ivf_centroids(tmp_path: Path):
    raw = np.random.default_rng(13005).integers(0, 256, size=(64, 8), dtype=np.uint8)
    vecs = pa.FixedSizeListArray.from_arrays(pa.array(raw.ravel()), 8)
    tbl = pa.table({"id": range(64), "bv": vecs})
    ds_pa = lance.write_dataset(tbl, tmp_path / "pa", max_rows_per_file=32)
    ds_np = lance.write_dataset(tbl, tmp_path / "np", max_rows_per_file=32)
    c_np = np.asfortranarray(raw[:2])
    c_pa = pa.FixedSizeListArray.from_arrays(pa.array(c_np.reshape(-1)), 8)
    ds_pa.create_index("bv", "IVF_FLAT", metric="hamming", ivf_centroids=c_pa)
    ds_np.create_index("bv", "IVF_FLAT", metric="HAMMING", ivf_centroids=c_np)
    nearest = {"column": "bv", "q": raw[10], "k": 10, "nprobes": 1, "metric": "hamming"}
    res_pa = ds_pa.to_table(columns=["id"], nearest=nearest)
    res_np = ds_np.to_table(columns=["id"], nearest=nearest)
    assert res_np.equals(res_pa)
    assert res_np["id"][0].as_py() == 10 and res_np["_distance"][0].as_py() == 0.0
    for bad in (np.int8, np.int32, np.uint16, np.bool_):
        bad_c = c_np.astype(bad)
        with pytest.raises(TypeError, match="IVF centroids must be"):
            ds_np.create_index(
                "bv", "IVF_FLAT", metric="hamming", ivf_centroids=bad_c, replace=True
            )
    ds_f = lance.write_dataset(create_table(nvec=32, ndim=8), tmp_path / "f")
    for metric in ("l2", "cosine", "dot"):
        with pytest.raises(TypeError, match="IVF centroids must be"):
            ds_f.create_index("vector", "IVF_FLAT", metric=metric, ivf_centroids=c_np)


def test_create_ivf_pq_skip_transpose(dataset, tmp_path: Path):
    ds = lance.write_dataset(
        dataset.to_table(), tmp_path / "indexed_skip_transpose.lance"
    )
    ds = ds.create_index(
        "vector",
        index_type="IVF_PQ",
        num_partitions=4,
        num_sub_vectors=16,
        skip_transpose=True,
    )

    stats = ds.stats.index_stats("vector_idx")
    assert stats["indices"][0]["sub_index"]["transposed"] is False


def test_create_ivf_pq_merge_write_pipeline_depth(dataset, tmp_path: Path):
    table = dataset.to_table()
    dim = table["vector"].type.list_size
    rng = np.random.default_rng(0)
    query = rng.random(dim).astype("float32")
    # Supply the model so the two builds cannot differ through random training.
    ivf_centroids = rng.standard_normal((4, dim), dtype=np.float32)
    pq_codebook = rng.standard_normal((16, 256, dim // 16), dtype=np.float32)

    def build(name, **kwargs):
        ds = lance.write_dataset(table, tmp_path / name)
        ds = ds.create_index(
            "vector",
            index_type="IVF_PQ",
            num_partitions=4,
            num_sub_vectors=16,
            ivf_centroids=ivf_centroids,
            pq_codebook=pq_codebook,
            **kwargs,
        )
        return ds.to_table(
            nearest={"column": "vector", "q": query, "k": 20, "nprobes": 4}
        )

    baseline = build("depth0.lance")
    pipelined = build("depth4.lance", merge_write_pipeline_depth=4)
    assert pipelined.equals(baseline)


@pytest.mark.parametrize(
    "value,error",
    [(-1, ValueError), (True, TypeError), ("4", TypeError), (1.5, TypeError)],
)
def test_create_index_rejects_bad_merge_write_pipeline_depth(
    dataset, tmp_path: Path, value, error
):
    ds = lance.write_dataset(dataset.to_table(), tmp_path / "bad_depth.lance")
    with pytest.raises(error):
        ds.create_index(
            "vector",
            index_type="IVF_PQ",
            num_partitions=4,
            num_sub_vectors=16,
            merge_write_pipeline_depth=value,
        )


def test_optimize_index(dataset, tmp_path):
    dataset_uri = tmp_path / "dataset.lance"
    assert not dataset.has_index
    ds = lance.write_dataset(dataset.to_table(), dataset_uri)
    ds = ds.create_index(
        "vector",
        index_type="IVF_PQ",
        num_partitions=4,
        num_sub_vectors=2,
    )

    assert ds.has_index

    # New data
    tbl = create_table(nvec=200)
    ds = lance.write_dataset(tbl, dataset_uri, mode="append")

    assert len(ds) == 1200
    assert ds.has_index

    indices_dir = dataset_uri / "_indices"
    assert len(list(indices_dir.iterdir())) == 1

    ds = ds.optimize.optimize_indices()
    assert len(list(indices_dir.iterdir())) == 2


def test_optimize_index_cosine(dataset, tmp_path):
    dataset_uri = tmp_path / "dataset.lance"
    assert not dataset.has_index
    ds = lance.write_dataset(dataset.to_table(), dataset_uri)
    ds = ds.create_index(
        "vector",
        metric="cosine",
        index_type="IVF_PQ",
        num_partitions=4,
        num_sub_vectors=2,
    )

    assert len(ds) == 1000
    assert ds.has_index

    n_results_before_append = ds.to_table(
        nearest={
            "q": [0.1 for _ in range(128)],
            "column": "vector",
            "k": len(ds),
            "nprobes": 1,
        },
        fast_search=True,
    ).num_rows

    # New data
    tbl = create_table(nvec=200)
    ds = lance.write_dataset(tbl, dataset_uri, mode="append")

    assert len(ds) == 1200
    assert ds.has_index

    indices_dir = dataset_uri / "_indices"
    assert len(list(indices_dir.iterdir())) == 1

    # with fast search the index doesn't contain new data yet
    assert (
        ds.to_table(
            nearest={
                "q": [0.1 for _ in range(128)],
                "column": "vector",
                "k": len(ds),
                "nprobes": 1,
            },
            fast_search=True,
        ).num_rows
        == n_results_before_append
    )

    ds.optimize.optimize_indices()
    assert len(list(indices_dir.iterdir())) == 2

    ds = lance.dataset(dataset_uri)

    assert (
        ds.to_table(
            nearest={
                "q": [0.1 for _ in range(128)],
                "column": "vector",
                "k": len(ds),
                "nprobes": 1,
            },
            fast_search=True,
        ).num_rows
        > n_results_before_append
    )


def test_create_index_dot(dataset, tmp_path):
    dataset_uri = tmp_path / "dataset.lance"
    assert not dataset.has_index
    ds = lance.write_dataset(dataset.to_table(), dataset_uri)
    ds = ds.create_index(
        "vector",
        index_type="IVF_PQ",
        metric="dot",
        num_partitions=4,
        num_sub_vectors=2,
    )

    assert ds.has_index
    assert "dot" == ds.stats.index_stats("vector_idx")["indices"][0]["metric_type"]


def create_uniform_table(min, max, nvec, offset, ndim=8):
    mat = np.random.uniform(min, max, (nvec, ndim))

    tbl = vec_to_table(data=mat)
    tbl = pa.Table.from_pydict(
        {
            "vector": tbl.column(0).chunk(0),
            "filterable": np.arange(offset, offset + nvec),
        }
    )
    return tbl


def test_optimize_index_recall(tmp_path: Path):
    base_dir = tmp_path / "dataset"
    data = create_uniform_table(min=0, max=1, nvec=300, offset=0)

    dataset = lance.write_dataset(data, base_dir, max_rows_per_file=150)
    dataset.create_index(
        "vector", index_type="IVF_PQ", num_partitions=2, num_sub_vectors=2
    )
    assert len(dataset.get_fragments()) == 2

    sample_indices = random.sample(range(300), 50)
    sample_query_indices = sample_indices[0:40]
    sample_delete_indices = sample_indices[40:]
    vecs = data.column("vector").chunk(0)
    sample_queries = [
        {"column": "vector", "q": vecs[i].values, "k": 5} for i in sample_query_indices
    ]
    sample_delete_queries = [
        {"column": "vector", "q": vecs[i].values, "k": 5} for i in sample_delete_indices
    ]

    def has_target(target, results):
        for item in results:
            if item.values == target:
                return True
        return False

    def check_index(has_knn_combined, delete_has_happened):
        for query in sample_queries:
            results = dataset.to_table(nearest=query)
            assert has_target(query["q"], results["vector"])
            plan = dataset.scanner(nearest=query).explain_plan(verbose=True)
            assert ("KNNVectorDistance" in plan) == has_knn_combined
        for query in sample_delete_queries:
            results = dataset.to_table(nearest=query).column("vector")
            assert delete_has_happened != has_target(query["q"], results)

    # Original state is 2 indexed fragments of size 150.  This should not require
    # a combined scan
    check_index(has_knn_combined=False, delete_has_happened=False)

    # Add a new fragment, now a combined scan is required
    extra_data = create_uniform_table(min=1000, max=1001, nvec=100, offset=300)
    dataset = lance.write_dataset(
        extra_data, base_dir, mode="append", max_rows_per_file=100
    )
    check_index(has_knn_combined=True, delete_has_happened=False)

    for row_id in sample_delete_indices:
        dataset.delete(f"filterable == {row_id}")

    # Delete some rows, combined KNN still needed
    check_index(has_knn_combined=True, delete_has_happened=True)

    # Optimize the index, combined KNN should no longer be needed
    dataset.optimize.optimize_indices()
    check_index(has_knn_combined=False, delete_has_happened=True)


def test_knn_with_deletions(tmp_path):
    dims = 5
    values = pa.array(
        [x for val in range(50) for x in [float(val)] * 5], type=pa.float32()
    )
    tbl = pa.Table.from_pydict(
        {
            "vector": pa.FixedSizeListArray.from_arrays(values, dims),
            "filterable": pa.array(range(50)),
        }
    )
    dataset = lance.write_dataset(tbl, tmp_path, max_rows_per_group=10)

    dataset.delete("not (filterable % 5 == 0)")

    # Do KNN with k=100, should return 10 vectors
    expected = [
        [0.0] * 5,
        [5.0] * 5,
        [10.0] * 5,
        [15.0] * 5,
        [20.0] * 5,
        [25.0] * 5,
        [30.0] * 5,
        [35.0] * 5,
        [40.0] * 5,
        [45.0] * 5,
    ]

    results = dataset.to_table(
        nearest={"column": "vector", "q": [0.0] * 5, "k": 100}
    ).column("vector")
    assert len(results) == 10

    assert expected == [r.as_py() for r in results]


def test_create_index_warns_that_index_cache_size_is_ignored(tmp_path):
    # The parameter is accepted for backwards compatibility but never reaches
    # Rust, so the only honest behavior is to say so.
    tbl = create_table(nvec=256, ndim=16)
    dataset = lance.write_dataset(tbl, tmp_path / "test")

    with pytest.warns(DeprecationWarning, match="index_cache_size"):
        dataset.create_index(
            "vector",
            index_type="IVF_PQ",
            num_partitions=2,
            num_sub_vectors=2,
            index_cache_size=10,
        )

    assert len(dataset.describe_indices()) == 1


def test_index_cache_size(tmp_path):
    rng = np.random.default_rng(seed=42)

    def query_index(ds, ntimes, q=None):
        ndim = ds.schema[0].type.list_size
        for _ in range(ntimes):
            ds.to_table(
                nearest={
                    "column": "vector",
                    "q": q if q is not None else rng.standard_normal(ndim),
                    "nprobes": 20,
                },
            )

    # Each of the 128 partitions is trained only when the data can give it a
    # 256-code codebook's worth of vectors.
    tbl = create_table(nvec=128 * 256, ndim=16)
    dataset = lance.write_dataset(tbl, tmp_path / "test")

    dataset.create_index(
        "vector", index_type="IVF_PQ", num_partitions=128, num_sub_vectors=2
    )

    indexed_dataset = lance.dataset(tmp_path / "test", index_cache_size_bytes=0)
    # Zero size index cache means all queries should miss the cache
    assert np.isclose(indexed_dataset._ds.index_cache_hit_rate(), 0.0)
    query_index(indexed_dataset, 1)
    # index cache is size=0, there should be no hit
    assert np.isclose(indexed_dataset._ds.index_cache_hit_rate(), 0.0)

    indexed_dataset = lance.dataset(tmp_path / "test")
    # query using the same vector, we should get a very high hit rate
    # it isn't always exactly 199/200 perhaps because the stats counter
    # is a relaxed atomic counter and may lag behind the true value or perhaps
    # because the cache takes some time to get populated by background threads
    query_index(indexed_dataset, 200, q=rng.standard_normal(16))
    assert indexed_dataset._ds.index_cache_hit_rate() > 0.95

    last_hit_rate = indexed_dataset._ds.index_cache_hit_rate()

    # send a few queries with different vectors, the hit rate should drop
    query_index(indexed_dataset, 128)

    assert last_hit_rate > indexed_dataset._ds.index_cache_hit_rate()


def test_index_cache_size_bytes(tmp_path):
    """Test the new index_cache_size_bytes parameter."""
    rng = np.random.default_rng(seed=42)

    def query_index(ds, ntimes, q=None):
        ndim = ds.schema[0].type.list_size
        for _ in range(ntimes):
            ds.to_table(
                nearest={
                    "column": "vector",
                    "q": q if q is not None else rng.standard_normal(ndim),
                    "minimum_nprobes": 1,
                },
            )

    # Each of the 128 partitions is trained only when the data can give it a
    # 256-code codebook's worth of vectors.
    tbl = create_table(nvec=128 * 256, ndim=16)
    dataset = lance.write_dataset(tbl, tmp_path / "test")

    dataset.create_index(
        "vector", index_type="IVF_PQ", num_partitions=128, num_sub_vectors=2
    )

    # Test with index_cache_size_bytes=0 (no cache)
    indexed_dataset = lance.dataset(tmp_path / "test", index_cache_size_bytes=0)
    assert np.isclose(indexed_dataset._ds.index_cache_hit_rate(), 0.0)
    query_index(indexed_dataset, 1)
    # No cache, so hit rate should be 0
    assert np.isclose(indexed_dataset._ds.index_cache_hit_rate(), 0.0)

    # Test with index_cache_size_bytes=20MB (1 entry equivalent)
    indexed_dataset = lance.dataset(
        tmp_path / "test", index_cache_size_bytes=20 * 1024 * 1024
    )
    # Query using the same vector, we should get a good hit rate
    query_index(indexed_dataset, 200, q=rng.standard_normal(16))
    assert indexed_dataset._ds.index_cache_hit_rate() > 0.8


def test_index_cache_size_deprecation(tmp_path):
    """Test that index_cache_size shows deprecation warning."""
    import warnings

    tbl = create_table(nvec=100, ndim=16)
    lance.write_dataset(tbl, tmp_path / "test")

    # Test deprecation warning
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")

        # This should trigger the deprecation warning
        lance.dataset(tmp_path / "test", index_cache_size=256)

        # Check that a deprecation warning was issued
        assert len(w) == 1
        assert issubclass(w[0].category, DeprecationWarning)
        assert "index_cache_size" in str(w[0].message)
        assert "index_cache_size_bytes" in str(w[0].message)


def test_f16_index(tmp_path: Path):
    DIM = 32
    total = 256
    uri = tmp_path / "f16data.lance"
    rng = np.random.default_rng(42)
    f16_data = rng.uniform(0, 1, total * DIM).astype(np.float16)
    fsl = pa.FixedSizeListArray.from_arrays(f16_data, DIM)
    tbl = pa.Table.from_pydict({"vector": fsl})
    dataset = lance.write_dataset(tbl, uri)
    dataset.create_index(
        "vector",
        index_type="IVF_PQ",
        num_partitions=1,
        num_sub_vectors=4,
        max_iters=2,
    )

    q = rng.uniform(0, 1, DIM).astype(np.float16)
    rst = dataset.to_table(
        nearest={
            "column": "vector",
            "q": q,
            "k": 10,
        }
    )

    assert rst.schema.field("vector").type.value_type == pa.float16()
    assert len(rst) == 10


def test_vector_with_nans(tmp_path: Path):
    DIM = 32
    TOTAL = 320
    rng = np.random.default_rng(42)
    data = rng.uniform(0, 1, TOTAL * DIM).astype(np.float32)

    # Put the 1st vector as NaN.
    np.put(data, range(DIM, 2 * DIM), np.nan)
    fsl = pa.FixedSizeListArray.from_arrays(data, DIM)
    tbl = pa.Table.from_pydict({"vector": fsl})

    dataset = lance.write_dataset(tbl, tmp_path)
    row = dataset._take_rows([1])
    assert row["vector"]

    ds = dataset.create_index(
        "vector",
        index_type="IVF_PQ",
        num_partitions=1,
        num_sub_vectors=4,
        max_iters=2,
        replace=True,
    )
    tbl = ds.to_table(
        nearest={"column": "vector", "q": data[0:DIM], "k": TOTAL, "nprobes": 1},
        with_row_id=True,
    )
    assert len(tbl) == TOTAL - 1
    assert 1 not in tbl["_rowid"].to_numpy(), "Row with ID 1 is not in the index"


def test_validate_vector_index(tmp_path: Path):
    # make sure the sanity check is correctly catchting issues
    ds = lance.write_dataset(create_table(), tmp_path)
    validate_vector_index(ds, "vector", sample_size=100)

    called = False

    def direct_first_call_to_new_table(*args, **kwargs):
        nonlocal called
        if called:
            return ds.to_table(*args, **kwargs)
        called = True
        return create_table()

    # return a new random table so things fail
    ds.sample = direct_first_call_to_new_table
    with pytest.raises(ValueError, match="Vector index failed sanity check"):
        validate_vector_index(ds, "vector", sample_size=100)


def test_dynamic_projection_with_vectors_index(tmp_path: Path):
    ds = lance.write_dataset(create_table(), tmp_path)
    ds = ds.create_index(
        "vector", index_type="IVF_PQ", num_partitions=4, num_sub_vectors=16
    )

    res = ds.to_table(
        nearest={
            "column": "vector",
            "q": np.random.randn(128),
        },
        columns={
            "vec": "vector",
            "vec_f16": "_cast_list_f16(vector)",
        },
    )

    # TODO: _distance shouldn't be returned by default
    assert res.column_names == ["vec", "vec_f16", "_distance"]

    original = np.stack(res["vec"].to_numpy())
    casted = np.stack(res["vec_f16"].to_numpy())

    assert (original.astype(np.float16) == casted).all()


def test_index_cast_centroids(tmp_path):
    torch = pytest.importorskip("torch")

    dim = 16
    rng = np.random.default_rng(42)
    # Torch one-pass PQ emits an 8-bit codebook, which requires 256 rows.
    tbl = vec_to_table(data=rng.standard_normal((256, dim), dtype=np.float32))

    dataset = lance.write_dataset(tbl, tmp_path)
    dataset = dataset.create_index(
        "vector",
        index_type="IVF_PQ",
        num_partitions=2,
        num_sub_vectors=4,
        max_iters=2,
        accelerator=torch.device("cpu"),
    )

    # Get the centroids
    index_name = dataset.describe_indices()[0].name
    index_stats = dataset.stats.index_stats(index_name)
    centroids = index_stats["indices"][0]["centroids"]
    values = pa.array([x for arr in centroids for x in arr], pa.float32())
    centroids = pa.FixedSizeListArray.from_arrays(values, dim)

    # Cast invalidates the attached index; drop it first per the new contract.
    dataset.drop_index(index_name)
    dataset.alter_columns(dict(path="vector", data_type=pa.list_(pa.float16(), dim)))

    # centroids are f32, but the column is now f16
    dataset = dataset.create_index(
        "vector",
        index_type="IVF_PQ",
        num_partitions=2,
        num_sub_vectors=4,
        max_iters=2,
        accelerator=torch.device("cpu"),
        ivf_centroids=centroids,
    )
    stored = np.array(
        dataset.stats.index_stats(index_name)["indices"][0]["centroids"],
        dtype=np.float16,
    )
    np.testing.assert_array_equal(
        stored, np.array(centroids.to_pylist(), dtype=np.float16)
    )


@pytest.fixture
def fragment_vector_dataset(tmp_path):
    table = pa.table(
        {
            "id": range(12),
            "vector": pa.array(
                [[float(i), 0.0, 0.0, 0.0] for i in range(12)],
                type=pa.list_(pa.float32(), 4),
            ),
        }
    )
    dataset = lance.write_dataset(table.slice(0, 8), tmp_path, max_rows_per_file=4)
    dataset = dataset.create_index(
        "vector",
        "IVF_FLAT",
        num_partitions=1,
        ivf_centroids=np.zeros((1, 4), dtype=np.float32),
    )
    segment = str(dataset.describe_indices()[0].segments[0].uuid)
    dataset = lance.write_dataset(table.slice(8), dataset.uri, mode="append")
    return dataset, segment


@pytest.mark.parametrize("as_string", [False, True], ids=["uuid", "string"])
def test_fragment_scan_default_postfilter(fragment_vector_dataset, as_string):
    dataset, segment = fragment_vector_dataset
    # The binding sets fragments before nearest; both filtering flags use defaults.
    scanner = dataset.scanner(
        columns=["id", "_distance"],
        fragments=dataset.get_fragments()[1:],
        index_segments=[segment if as_string else uuid.UUID(segment)],
        nearest={"column": "vector", "q": np.zeros(4, dtype=np.float32), "k": 6},
        filter="id % 2 = 1",
    )
    plan = scanner.explain_plan()
    assert "ANNSubIndex" in plan and "KNNVectorDistance" in plan, plan
    assert "UnionExec" in plan, plan
    result = scanner.to_table()
    ids = result["id"].to_pylist()
    expected_ids = [5, 7, 9]
    assert len(set(ids) & set(expected_ids)) / len(expected_ids) == 1.0, plan
    assert ids == expected_ids, plan
    assert result["_distance"].to_pylist() == [25.0, 49.0, 81.0]


def test_fragment_scan_allowed_on_ann_with_file_scan_prefilter(dataset):
    q = np.random.randn(128)
    scanner = dataset.scanner(
        prefilter=True,
        filter="id>0",
        columns=["id"],
        nearest={
            "column": "vector",
            "q": q,
        },
        fragments=[LanceFragment(dataset, 0)],
    )
    scanner.explain_plan(True)


@pytest.mark.parametrize("hybrid", [False, True])
def test_fragment_ann_with_scoped_scalar_prefilter(tmp_path, hybrid):
    tbl = create_table()
    dataset = lance.write_dataset(
        tbl.slice(0, 500) if hybrid else tbl, tmp_path, max_rows_per_file=250
    )
    dataset.create_scalar_index("id", index_type="BTREE")
    if hybrid:
        dataset = lance.write_dataset(
            tbl.slice(500), tmp_path, mode="append", max_rows_per_file=250
        )
    dataset.create_index("vector", index_type="IVF_FLAT", num_partitions=4)

    assert len(dataset.get_fragments()) == 4

    q = np.random.default_rng(42).standard_normal(128)
    selected = [dataset.get_fragment(1), dataset.get_fragment(2)]
    results = dataset.scanner(
        prefilter=True,
        filter="id > 50",
        columns=["id"],
        nearest={"column": "vector", "q": q, "k": 500, "nprobes": 4},
        fragments=selected,
    ).to_table()

    results_no_scalar_index = dataset.scanner(
        prefilter=True,
        filter="id > 50",
        columns=["id"],
        nearest={"column": "vector", "q": q, "k": 500, "use_index": False},
        fragments=selected,
        use_scalar_index=False,
    ).to_table()

    actual_ids = set(results["id"].to_pylist())
    expected_ids = set(results_no_scalar_index["id"].to_pylist())
    assert actual_ids == expected_ids == set(range(250, 750))
    assert len(results) == len(actual_ids)
    assert len(actual_ids & expected_ids) / len(expected_ids) == 1.0


def test_describe_indices(dataset):
    indices = dataset.describe_indices()
    assert len(indices) == 0

    dataset.create_index(
        "vector", index_type="IVF_PQ", num_partitions=4, num_sub_vectors=16
    )
    indices = dataset.describe_indices()
    assert len(indices) == 1


def test_describe_vector_index(indexed_dataset: LanceDataset):
    info = indexed_dataset.describe_indices()[0]

    assert info.name == "vector_idx"
    assert info.type_url == "/lance.index.pb.VectorIndexDetails"
    assert info.index_type == "IVF_PQ"
    assert info.num_rows_indexed == 1000
    assert info.fields == [0]
    assert info.field_names == ["vector"]
    assert len(info.segments) == 1
    assert info.segments[0].fragment_ids == {0}
    assert info.segments[0].dataset_version_at_last_update == 1
    assert info.segments[0].index_version == 1
    assert info.segments[0].created_at is not None

    details = info.details
    assert details["metric_type"] == "L2"
    assert details["compression"]["type"] == "pq"
    assert details["compression"]["num_bits"] == 8
    assert details["compression"]["num_sub_vectors"] == 16


def test_describe_index_runtime_hints_stored(tmp_path):
    tbl = create_table(nvec=300, ndim=16)
    dataset = lance.write_dataset(tbl, tmp_path)
    dataset = dataset.create_index(
        "vector",
        index_type="IVF_PQ",
        num_partitions=4,
        num_sub_vectors=4,
        max_iters=100,
        sample_rate=512,
    )
    details = dataset.describe_indices()[0].details
    hints = details.get("runtime_hints", {})
    assert hints.get("lance.ivf.max_iters") == "100"
    assert hints.get("lance.ivf.sample_rate") == "512"
    assert hints.get("lance.pq.max_iters") == "100"
    assert hints.get("lance.pq.sample_rate") == "512"


@pytest.mark.parametrize("index_type", ["IVF_SQ", "IVF_HNSW_SQ"])
@pytest.mark.parametrize(
    "options, ivf_rate, sq_rate",
    [
        ({"sample_rate": 8}, 8, 8),
        ({"sample_rate": 8, "sq_sample_rate": None}, 8, 8),
        ({"sq_sample_rate": 1}, 256, 1),
        ({"sample_rate": 8, "sq_sample_rate": 1}, 8, 1),
    ],
)
def test_sq_sample_rate(index_type, options, ivf_rate, sq_rate):
    vectors = np.random.default_rng(42).standard_normal((300, 8)).astype(np.float32)
    table = pa.table(
        {
            "vector": pa.array(
                vectors.tolist() + [None], type=pa.list_(pa.float32(), 8)
            ),
            "id": range(len(vectors) + 1),
        }
    )
    ds = lance.write_dataset(table, "memory://", max_rows_per_file=160)
    ds.create_index("vector", index_type=index_type, num_partitions=2, **options)
    hints = ds.describe_indices()[0].details["runtime_hints"]
    assert hints["lance.ivf.sample_rate"] == str(ivf_rate)
    assert hints["lance.sq.sample_rate"] == str(sq_rate)

    nearest = {"column": "vector", "q": vectors[0], "k": 10, "nprobes": 2}
    truth = ds.to_table(nearest={**nearest, "use_index": False})["id"].to_pylist()
    result = ds.to_table(nearest=nearest)["id"].to_pylist()
    assert len(result) == len(truth) == 10
    assert len(vectors) not in result
    assert len(set(result).intersection(truth)) / 10 >= 0.5


@pytest.mark.parametrize(
    "index_type, rate, error",
    [
        ("IVF_SQ", 0, ValueError),
        ("IVF_SQ", -1, ValueError),
        ("IVF_SQ", True, TypeError),
        ("IVF_FLAT", 1, ValueError),
    ],
)
def test_invalid_sq_sample_rate(index_type, rate, error):
    ds = lance.write_dataset(create_table(nvec=32, ndim=8), "memory://")
    with pytest.raises(error, match="sq_sample_rate"):
        ds.create_index(
            "vector", index_type=index_type, num_partitions=2, sq_sample_rate=rate
        )


def test_optimize_indices(indexed_dataset):
    data = create_table()
    indexed_dataset = lance.write_dataset(data, indexed_dataset.uri, mode="append")
    stats = indexed_dataset.stats.index_stats("vector_idx")
    assert stats["num_indices"] == 1
    indexed_dataset.optimize.optimize_indices(num_indices_to_merge=0)
    stats = indexed_dataset.stats.index_stats("vector_idx")
    assert stats["num_indices"] == 2


@pytest.mark.parametrize(
    "num_indices_to_merge, enable_partition_rebalancing, expect_split, num_indices",
    [
        (1, None, False, 1),
        (1, True, True, 1),
        # An append keeps its delta segment unless a partition needs a split.
        (0, None, False, 2),
        (0, True, True, 1),
    ],
)
def test_optimize_indices_partition_rebalancing_with_merge_count(
    tmp_path,
    num_indices_to_merge,
    enable_partition_rebalancing,
    expect_split,
    num_indices,
):
    rng = np.random.default_rng(42)
    dataset = lance.write_dataset(
        vec_to_table(rng.standard_normal((400, 8), dtype=np.float32)), tmp_path
    )
    # 400 rows at 200 per partition: two partitions, split above 800 rows.
    dataset = dataset.create_index(
        "vector", index_type="IVF_FLAT", target_partition_size=200
    )
    dataset = lance.write_dataset(
        vec_to_table(rng.standard_normal((2000, 8), dtype=np.float32)),
        dataset.uri,
        mode="append",
    )

    dataset.optimize.optimize_indices(
        num_indices_to_merge=num_indices_to_merge,
        enable_partition_rebalancing=enable_partition_rebalancing,
    )
    stats = dataset.stats.index_stats("vector_idx")
    assert stats["num_indices"] == num_indices
    num_partitions = stats["indices"][0]["num_partitions"]
    assert (num_partitions > 2) == expect_split, num_partitions


@pytest.mark.parametrize("enable_stable_row_ids", [False, True])
def test_segment_ownership_filter_precedes_partition_topk(
    tmp_path, enable_stable_row_ids
):
    ndim = 4

    def table(ids, value):
        vectors = np.full((len(ids), ndim), value, dtype=np.float32)
        return pa.table(
            {
                "id": pa.array(ids, type=pa.int64()),
                "vector": pa.FixedSizeListArray.from_arrays(
                    pa.array(vectors.reshape(-1), type=pa.float32()), ndim
                ),
            }
        )

    dataset = lance.write_dataset(
        table(range(20), 1.0),
        tmp_path,
        mode="create",
        enable_stable_row_ids=enable_stable_row_ids,
    )
    dataset = lance.write_dataset(
        table(range(100, 120), 0.0), dataset.uri, mode="append"
    )
    dataset = dataset.create_index(
        "vector", index_type="IVF_FLAT", metric="l2", num_partitions=1
    )

    fragment = dataset.get_fragment(1)
    row_ids = fragment.to_table(columns=["id"], with_row_id=True)["_rowid"].to_pylist()
    update_data = pa.table(
        {
            "_rowid": pa.array(row_ids, type=pa.uint64()),
            "vector": pa.array(
                [[10.0] * ndim] * len(row_ids), type=pa.list_(pa.float32(), ndim)
            ),
        }
    )
    updated_fragment, fields_modified = fragment.update_columns(update_data)
    dataset = lance.LanceDataset.commit(
        dataset.uri,
        lance.LanceOperation.Update(
            updated_fragments=[updated_fragment], fields_modified=fields_modified
        ),
        read_version=dataset.version,
    )
    dataset.optimize.optimize_indices(num_indices_to_merge=0)
    dataset = lance.dataset(dataset.uri)

    def assert_current_nearest_rows():
        result = dataset.to_table(
            columns=["id"],
            nearest={
                "column": "vector",
                "q": np.zeros(ndim, dtype=np.float32),
                "k": 5,
            },
        )

        assert all(row_id < 20 for row_id in result["id"].to_pylist())
        assert result["_distance"].to_pylist() == pytest.approx([4.0] * 5)

    assert_current_nearest_rows()
    dataset.optimize.optimize_indices(num_indices_to_merge=2)
    dataset = lance.dataset(dataset.uri)
    assert_current_nearest_rows()


def test_no_stale_duplicate_after_partial_column_update(tmp_path):
    # Regression test: updating an indexed vector column in place (via the
    # low-level fragment.update_columns API + LanceOperation.Update) and then
    # delta-optimizing the index must not leave a stale copy of the row in the
    # original index segment.
    #
    # Mechanism: update_columns rewrites only the column data file, keeping the
    # fragment id and row address. Committing the Update prunes the fragment
    # from the old index segment's fragment_bitmap, but that segment's index
    # file still physically holds the row's OLD vector. optimize_indices then
    # builds a new delta segment with the NEW vector. Before the fix a KNN query
    # searched both segments and returned the updated row TWICE - once with the
    # stale vector (old segment) and once with the new value (delta segment).
    np.random.seed(42)
    ndim = 16

    # Fragment 0: a "far" cluster bounded to [-1, 1]. No bulk vector is close to
    # the query (all-10.8), so the bulk cannot crowd the stale copy out of top-k.
    n_bulk = 1000
    bulk = np.random.uniform(-1, 1, (n_bulk, ndim)).astype(np.float32)
    table0 = pa.table(
        {
            "id": pa.array(range(n_bulk), type=pa.int64()),
            "vector": pa.FixedSizeListArray.from_arrays(
                pa.array(bulk.reshape(-1), type=pa.float32()), list_size=ndim
            ),
        }
    )
    ds = lance.write_dataset(table0, tmp_path, mode="create")

    # Fragment 1: a single row whose ORIGINAL vector (all 2.0) is closer to the
    # query than any bulk vector, so its stale copy ranks well inside top-k.
    orig = np.full((1, ndim), 2.0, dtype=np.float32)
    table1 = pa.table(
        {
            "id": pa.array([10_000], type=pa.int64()),
            "vector": pa.FixedSizeListArray.from_arrays(
                pa.array(orig.reshape(-1), type=pa.float32()), list_size=ndim
            ),
        }
    )
    ds = lance.write_dataset(table1, tmp_path, mode="append")
    assert len(ds.get_fragments()) == 2

    # One index segment covering BOTH fragments {0, 1}.
    ds = ds.create_index(
        "vector",
        index_type="IVF_PQ",
        metric="l2",
        num_partitions=1,
        num_sub_vectors=ndim,
    )

    # Overwrite fragment 1's vector in place and commit Update(fields_modified).
    new_vec = [10.8] * ndim
    frag = ds.get_fragment(1)
    rowids = frag.to_table(columns=["id"], with_row_id=True)["_rowid"].to_pylist()
    update_data = pa.table(
        {
            "_rowid": pa.array(rowids, type=pa.uint64()),
            "vector": pa.array(
                [new_vec] * len(rowids), type=pa.list_(pa.float32(), ndim)
            ),
        }
    )
    updated_fragment, fields_modified = frag.update_columns(update_data)
    op = lance.LanceOperation.Update(
        updated_fragments=[updated_fragment],
        fields_modified=fields_modified,
    )
    ds = lance.LanceDataset.commit(ds.uri, op, read_version=ds.version)

    # Delta-optimize: appends a new segment for the updated fragment; the old
    # segment is left intact, still physically holding the stale vector.
    ds.optimize.optimize_indices(num_indices_to_merge=0)
    ds = lance.dataset(ds.uri)
    assert ds.stats.index_stats("vector_idx")["num_indices"] == 2

    # KNN near the NEW value via the default vector search (searches all
    # segments). The updated row must appear EXACTLY ONCE.
    #
    # This pins the filtering only. With a single partition the late search
    # returns before the shared budget is consulted, so the accounting half of
    # the fix is pinned by the Rust unit test
    # `test_unowned_row_does_not_fill_the_shared_budget` instead.
    q = np.array(new_vec, dtype=np.float32)
    res = ds.to_table(
        columns=["id"],
        nearest={"column": "vector", "q": q, "k": 10},
        with_row_id=True,
    ).to_pandas()
    dupes = res[res["id"] == 10_000]
    assert len(dupes) == 1, (
        f"updated row id=10000 returned {len(dupes)} times "
        f"(stale index segment not masked); rowids={res['_rowid'].tolist()}"
    )
    # A mask that over-restricts would drop the old segment wholesale and still
    # satisfy the assertion above, so pin the full result set too.
    assert len(res) == 10, f"expected a full top-10, got {len(res)} rows"
    assert res["id"].is_unique, f"duplicate ids in result: {res['id'].tolist()}"


@pytest.mark.parametrize("retrain", [None, False, True])
def test_retrain_indices(tmp_path, retrain):
    rng = np.random.default_rng(42)
    ndim = 16
    initial_vectors = rng.standard_normal((64, ndim), dtype=np.float32)
    appended_vectors = rng.standard_normal((64, ndim), dtype=np.float32) + 100
    old_centroid = np.full((1, ndim), -1000, dtype=np.float32)

    indexed_dataset = lance.write_dataset(vec_to_table(initial_vectors), tmp_path)
    indexed_dataset = indexed_dataset.create_index(
        "vector",
        index_type="IVF_FLAT",
        num_partitions=1,
        ivf_centroids=old_centroid,
        # A retrain sizes partitions from the target the index records. Pin it
        # at the 128 rows the table ends with so the retrain keeps one partition.
        target_partition_size=128,
        index_file_version=IndexFileVersion.V3,
    )
    indexed_dataset = lance.write_dataset(
        vec_to_table(appended_vectors), indexed_dataset.uri, mode="append"
    )

    stats = indexed_dataset.stats.index_stats("vector_idx")
    assert stats["num_indices"] == 1

    indexed_dataset.optimize.optimize_indices(num_indices_to_merge=0)
    stats = indexed_dataset.stats.index_stats("vector_idx")
    assert stats["num_indices"] == 2
    assert all(
        index["centroids"] == old_centroid.tolist() for index in stats["indices"]
    )

    kwargs = {} if retrain is None else {"retrain": retrain}
    indexed_dataset.optimize.optimize_indices(**kwargs)
    stats = indexed_dataset.stats.index_stats("vector_idx")
    centroids = [index["centroids"] for index in stats["indices"]]
    if retrain:
        expected_centroid = np.concatenate([initial_vectors, appended_vectors]).mean(
            axis=0
        )
        assert stats["num_indices"] == 1
        assert np.allclose(centroids[0][0], expected_centroid)
    else:
        assert all(centroid == old_centroid.tolist() for centroid in centroids)


def test_no_include_deleted_rows(indexed_dataset):
    with pytest.raises(ValueError, match="Cannot include deleted rows"):
        indexed_dataset.to_table(
            nearest={
                "column": "vector",
                "q": np.random.randn(128),
                "k": 10,
            },
            with_row_id=True,
            include_deleted_rows=True,
        )


def test_drop_indices(indexed_dataset):
    idx_name = indexed_dataset.describe_indices()[0].name

    indexed_dataset.drop_index(idx_name)
    indices = indexed_dataset.describe_indices()
    assert len(indices) == 0

    test_vec = (
        indexed_dataset.take([0], columns=["vector"]).column("vector").to_pylist()[0]
    )

    # make sure we can still search the column (will do flat search)
    results = indexed_dataset.to_table(
        nearest={
            "column": "vector",
            "q": test_vec,
            "k": 15,
            "nprobes": 1,
        },
    )

    assert len(results) == 15


def test_partition_reader_keeps_index_snapshot(tmp_path):
    points = np.array([[i, 0] for i in range(8)], dtype=np.float32)
    ds = lance.write_dataset(
        vec_to_table(points).append_column("id", pa.array(range(8))),
        tmp_path,
        max_rows_per_file=4,
    )
    ds.create_index("vector", "IVF_FLAT", num_partitions=1, ivf_centroids=points[[0]])
    reader = VectorIndexReader(ds, "vector_idx")
    before = reader.read_partition(0)
    ds.create_index(
        "vector",
        "IVF_FLAT",
        num_partitions=2,
        ivf_centroids=points[[0, 7]],
        replace=True,
    )

    assert reader.num_partitions() == 1
    assert reader.read_partition(0).equals(before)
    fresh = VectorIndexReader(ds, "vector_idx")
    assert fresh.num_partitions() == 2
    assert [fresh.read_partition(i).num_rows for i in range(2)] == [4, 4]
    hits = ds.to_table(
        columns=["id"],
        nearest={"column": "vector", "q": points[0], "k": 2, "nprobes": 2},
    )
    assert set(hits["id"].to_pylist()) == {0, 1}


def test_read_partition(indexed_dataset):
    idx_name = indexed_dataset.describe_indices()[0].name
    reader = VectorIndexReader(indexed_dataset, idx_name)
    assert reader.num_partitions() == 4

    num_rows = indexed_dataset.count_rows()
    row_sum = 0
    for part_id in range(reader.num_partitions()):
        res = reader.read_partition(part_id)
        row_sum += res.num_rows
        assert "_rowid" in res.column_names
    assert row_sum == num_rows

    row_sum = 0
    for part_id in range(reader.num_partitions()):
        res = reader.read_partition(part_id, with_vector=True)
        row_sum += res.num_rows
        pq_column = res["__pq_code"]
        assert "_rowid" in res.column_names
        assert pq_column.type == pa.list_(pa.uint8(), 16)
    assert row_sum == num_rows

    # error tests
    with pytest.raises(IndexError, match="out of range"):
        reader.read_partition(reader.num_partitions() + 1)

    with pytest.raises(ValueError, match="not vector index"):
        indexed_dataset.create_scalar_index("id", index_type="BTREE")
        VectorIndexReader(indexed_dataset, "id_idx")


@pytest.mark.parametrize(
    "stable_row_ids,row_addr_domain",
    [(False, False), (True, False), (True, True)],
    ids=["address_ids", "stable_ids_default", "stable_ids_row_addr_domain"],
)
def test_read_partition_identifiers_translate_to_row_ids(
    tmp_path, stable_row_ids, row_addr_domain
):
    # A partition reports what it physically stores, under a column named for
    # it: `_rowaddr` for an index in the row-address domain, `_rowid`
    # otherwise. `to_row_ids` is the documented adaptation, and is the identity
    # for an index that stores row ids already.
    vectors = np.random.default_rng(7).random((256, 8), dtype=np.float32)
    table = vec_to_table(vectors)
    dataset = lance.write_dataset(
        table,
        tmp_path / "domain.lance",
        max_rows_per_file=64,
        enable_stable_row_ids=stable_row_ids,
    )
    if row_addr_domain:
        dataset.update_config({"lance.vector_index.row_addr_domain": "true"})
    dataset.create_index("vector", "IVF_FLAT", num_partitions=1)
    reader = VectorIndexReader(dataset, "vector_idx")
    # Stable row ids alone keep the index in the row-id domain; only the
    # dataset's opt-in moves it.
    assert reader.results_are_row_addrs == (stable_row_ids and row_addr_domain)

    partition = reader.read_partition(0)
    identity = "_rowaddr" if reader.results_are_row_addrs else "_rowid"
    assert partition.column_names[0] == identity
    stored = partition[identity]
    row_ids = reader.to_row_ids(stored)
    assert row_ids.null_count == 0
    if stable_row_ids:
        assert sorted(row_ids.to_pylist()) == list(range(256))
        if row_addr_domain:
            # Four fragments, so addresses run well past the row count.
            assert max(stored.to_pylist()) >= 1 << 32
        else:
            assert row_ids.to_pylist() == stored.to_pylist()
    else:
        # Without stable row ids a row id is its address: nothing to translate.
        assert max(stored.to_pylist()) >= 1 << 32
        assert row_ids.to_pylist() == stored.to_pylist()

    # The documented follow-on works on the translated ids.
    taken = dataset.take_row_ids(row_ids.to_pylist()[:5], columns=["vector"])
    assert taken.num_rows == 5


def test_read_partition_drops_identifiers_of_deleted_rows(tmp_path):
    # An identifier whose row has been deleted names no live row, and no search
    # would report it either, so `to_row_ids` yields null for it. One deleted
    # row among live neighbours is the case that matters: deleting a whole
    # fragment would pass on missing-fragment handling alone, and the
    # positional conversion underneath resolves a deleted slot to the id it
    # held.
    vectors = np.random.default_rng(11).random((64, 8), dtype=np.float32)
    table = vec_to_table(vectors).append_column("id", pa.array(np.arange(64)))
    dataset = lance.write_dataset(
        table,
        tmp_path / "deleted.lance",
        max_rows_per_file=16,
        enable_stable_row_ids=True,
    )
    dataset.update_config({"lance.vector_index.row_addr_domain": "true"})
    dataset.create_index("vector", "IVF_FLAT", num_partitions=1)
    # Row 20 sits in the middle of the second fragment, which keeps its other
    # 15 rows.
    dataset.delete("id = 20")

    reader = VectorIndexReader(lance.dataset(tmp_path / "deleted.lance"), "vector_idx")
    stored = reader.read_partition(0)["_rowaddr"]
    row_ids = reader.to_row_ids(stored)
    assert len(row_ids) == len(stored)
    assert row_ids.null_count == 1
    live = sorted(row_ids.drop_null().to_pylist())
    assert 20 not in live
    assert live == [row_id for row_id in range(64) if row_id != 20]


def test_read_partition_nested_vector_quoted_field(tmp_path):
    num_rows = 1024
    dimensions = 8
    rng = np.random.default_rng(42)
    values = rng.integers(0, 256, size=num_rows * dimensions, dtype=np.uint8)
    vectors = pa.FixedSizeListArray.from_arrays(pa.array(values), dimensions)
    nested = pa.StructArray.from_arrays([vectors], names=["embedding.v1"])
    dataset = lance.write_dataset(pa.table({"data": nested}), tmp_path)
    # Match nested uint8 pHash indexes without introducing PQ training setup.
    dataset = dataset.create_index(
        "data.`embedding.v1`",
        index_type="IVF_FLAT",
        name="vector_idx",
        metric="hamming",
        num_partitions=4,
    )

    reader = VectorIndexReader(dataset, "vector_idx")
    for with_vector in (False, True):
        partitions = [
            reader.read_partition(partition_id, with_vector=with_vector)
            for partition_id in range(reader.num_partitions())
        ]

        assert all("_rowid" in partition.column_names for partition in partitions)
        assert sum(partition.num_rows for partition in partitions) == num_rows


def test_vector_index_with_prefilter_and_scalar_index(indexed_dataset):
    uri = indexed_dataset.uri
    new_table = create_table()
    ds = lance.write_dataset(new_table, uri, mode="append")
    ds.optimize.optimize_indices(num_indices_to_merge=0)
    ds.create_scalar_index("id", index_type="BTREE")

    raw_table = create_table()
    ds = lance.write_dataset(raw_table, uri, mode="append")
    ds.optimize.optimize_indices(num_indices_to_merge=0, index_names=["vector_idx"])

    res = ds.to_table(
        nearest={
            "column": "vector",
            "q": np.random.randn(128),
            "k": 10,
        },
        filter="id > 0",
        with_row_id=True,
        prefilter=True,
    )
    assert len(res) == 10


@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
@pytest.mark.parametrize("index_type", ["IVF_FLAT", "IVF_RQ"])
@pytest.mark.parametrize(
    "effort,probes_by_metric,bounded_by_metric",
    [
        (0, (1, 1, 1), ((1, 1), (1, 1), (1, 1))),
        (0.1, (2, 1, 1), ((1, 2), (1, 1), (1, 1))),
        (0.25, (3, 2, 2), ((2, 3), (1, 2), (1, 2))),
        (0.5, (4, 4, 4), ((2, 4), (2, 4), (2, 4))),
        (0.75, (8, 8, 8), ((2, 6), (2, 6), (2, 6))),
        (1, (16, 16, 16), ((2, 8), (2, 8), (2, 8))),
    ],
)
def test_vector_search_effort(
    tmp_path,
    monkeypatch,
    metric,
    index_type,
    effort,
    probes_by_metric,
    bounded_by_metric,
):
    metric_position = ("l2", "cosine", "dot").index(metric)
    probes = probes_by_metric[metric_position]
    bounded_probes = bounded_by_metric[metric_position]
    centroids = np.eye(16, dtype=np.float32)
    vectors = np.repeat(centroids, 16, axis=0)
    vectors += (
        np.random.default_rng(2254).normal(0, 0.001, vectors.shape).astype("float32")
    )
    table = vec_to_table(vectors).append_column("id", pa.array(np.arange(len(vectors))))
    table = table.append_column("text", pa.array(["match"] * len(vectors)))
    ds = lance.write_dataset(table, tmp_path / "effort.lance", max_rows_per_file=32)
    ds.create_index(
        "vector",
        index_type,
        metric=metric,
        num_partitions=16,
        ivf_centroids=centroids,
        **({"num_bits": 5} if index_type == "IVF_RQ" else {}),
    )
    monkeypatch.setenv("LANCE_AUTO_PROBE_MARGIN", "0")
    monkeypatch.setenv("LANCE_AUTO_MIN_INITIAL_NPROBES", "4")
    monkeypatch.setenv("LANCE_AUTO_MAX_INITIAL_NPROBES", "4")
    nearest = {"column": "vector", "q": centroids[0], "k": 8, "metric": metric}
    captured = []
    actual = ds.scanner(
        columns=["id"],
        nearest={**nearest, "search_effort": effort},
        scan_stats_callback=captured.append,
    ).to_table()
    assert captured[0].all_counts["partitions_searched"] == probes
    captured.clear()
    overridden = ds.scanner(
        columns=["id"],
        nearest={**nearest, "search_effort": effort, "nprobes": 3},
        scan_stats_callback=captured.append,
    ).to_table()
    assert overridden == actual
    assert captured[0].all_counts["partitions_searched"] == probes
    exact = ds.to_table(columns=["id"], nearest={**nearest, "use_index": False})
    exact_ids = set(exact["id"].to_pylist())
    assert len(set(actual["id"].to_pylist()) & exact_ids) / 8 >= 0.5
    if effort == 0.5:
        assert actual == ds.to_table(columns=["id"], nearest=nearest)
        assert actual == ds.to_table(
            columns=["id"], nearest={**nearest, "search_effort": None}
        )
    if effort == 1:
        assert actual == ds.to_table(columns=["id"], nearest={**nearest, "nprobes": 16})
    # Batch queries use the same effort for every query.
    batch_stats = []
    batch = ds.scanner(
        columns=["id"],
        nearest={
            **nearest,
            "q": [centroids[0], centroids[0]],
            "search_effort": effort,
            "nprobes": 3,
        },
        scan_stats_callback=batch_stats.append,
    ).to_table()
    assert batch["id"].to_pylist() == actual["id"].to_pylist() * 2
    # IVF_FLAT shares one scan across the batch, so the two identical queries
    # load each partition once. Adaptive IVF_RQ searches each query separately.
    shared_scan = index_type == "IVF_FLAT"
    batch_probes = probes if shared_scan else probes * 2
    assert batch_stats[0].all_counts["partitions_searched"] == batch_probes
    if metric == "l2" and index_type == "IVF_FLAT":
        captured.clear()
        ds.create_scalar_index("text", "INVERTED")
        query_filter = VectorSearchQuery(**nearest, search_effort=effort, nprobes=3)
        filtered = ds.scanner(
            columns=["id"],
            filter=query_filter,
            full_text_query=MatchQuery("match", column="text"),
            prefilter=True,
            scan_stats_callback=captured.append,
        ).to_table()
        assert sorted(filtered["id"].to_pylist()) == sorted(actual["id"].to_pylist())
        # The shared counter also includes the inverted index's one partition.
        assert captured[0].all_counts["partitions_searched"] == probes + 1
    if effort in (0, 0.1):
        captured.clear()
        filtered = ds.scanner(
            columns=["id"],
            nearest={**nearest, "search_effort": effort},
            filter="id >= 240",
            prefilter=True,
            scan_stats_callback=captured.append,
        ).to_table()
        assert len(filtered) == 8
        assert min(filtered["id"].to_pylist()) >= 240
        assert captured[0].all_counts["partitions_searched"] > probes
    for maximum, expected_probes in zip((2, 8), bounded_probes):
        captured.clear()
        bounded = ds.scanner(
            columns=["id"],
            nearest={**nearest, "search_effort": effort, "maximum_nprobes": maximum},
            scan_stats_callback=captured.append,
        ).to_table()
        assert captured[0].all_counts["partitions_searched"] == expected_probes
        assert len(set(bounded["id"].to_pylist()) & exact_ids) / 8 >= 0.5
        if effort == 0.5:
            assert bounded == ds.to_table(
                columns=["id"], nearest={**nearest, "maximum_nprobes": maximum}
            )


@pytest.mark.parametrize(
    "effort", [-0.1, 1.1, float("nan"), float("inf"), -float("inf")]
)
def test_vector_search_effort_invalid(indexed_dataset, effort):
    with pytest.raises(ValueError, match="search_effort must be finite and in"):
        indexed_dataset.scanner(
            nearest={
                "column": "vector",
                "q": np.ones(128),
                "k": 10,
                "search_effort": effort,
            }
        )
    with pytest.raises(ValueError, match="search_effort must be finite and in"):
        indexed_dataset.scanner(
            filter=VectorSearchQuery(
                "vector",
                np.ones(128),
                k=10,
                search_effort=effort,
            )
        )


@pytest.mark.parametrize("effort", [None, 0, 0.25, 0.5, 0.75, 1])
def test_vector_search_effort_nprobes_priority(indexed_dataset, effort):
    nearest = {
        "column": "vector",
        "q": np.ones(128),
        "k": 10,
        "nprobes": 2,
        "search_effort": effort,
    }
    plan = indexed_dataset.scanner(nearest=nearest).explain_plan()
    minimum, maximum = (2, "Some(2)") if effort is None else (1, "None")
    assert f"minimum_nprobes={minimum}" in plan
    assert f"maximum_nprobes={maximum}" in plan
    if effort is not None:
        # An ignored fixed-probe value must not contribute validation errors.
        plan = indexed_dataset.scanner(nearest={**nearest, "nprobes": 0}).explain_plan()
        assert "minimum_nprobes=1" in plan
        assert "maximum_nprobes=None" in plan
    plan = indexed_dataset.scanner(
        nearest={**nearest, "minimum_nprobes": 3, "maximum_nprobes": 3}
    ).explain_plan()
    assert "minimum_nprobes=3" in plan
    assert "maximum_nprobes=Some(3)" in plan


def test_vector_index_with_nprobes(indexed_dataset):
    res = indexed_dataset.scanner(
        nearest={
            "column": "vector",
            "q": np.random.randn(128),
            "k": 10,
            "nprobes": 7,
        }
    ).explain_plan()

    assert "minimum_nprobes=7" in res
    assert "maximum_nprobes=Some(7)" in res

    res = indexed_dataset.scanner(
        nearest={
            "column": "vector",
            "q": np.random.randn(128),
            "k": 10,
            "nprobes": 10,
            "minimum_nprobes": 7,
        }
    ).explain_plan()

    assert "minimum_nprobes=7" in res
    assert "maximum_nprobes=Some(10)" in res

    res = indexed_dataset.scanner(
        nearest={
            "column": "vector",
            "q": np.random.randn(128),
            "k": 10,
            "minimum_nprobes": 7,
        }
    ).explain_plan()

    assert "minimum_nprobes=7" in res
    assert "maximum_nprobes=None" in res

    res = indexed_dataset.scanner(
        nearest={
            "column": "vector",
            "q": np.random.randn(128),
            "k": 10,
            "minimum_nprobes": 7,
            "maximum_nprobes": 10,
        }
    ).explain_plan()

    assert "minimum_nprobes=7" in res
    assert "maximum_nprobes=Some(10)" in res

    res = indexed_dataset.scanner(
        nearest={
            "column": "vector",
            "q": np.random.randn(128),
            "k": 10,
            "maximum_nprobes": 30,
        }
    ).analyze_plan()


def test_vector_index_with_query_parallelism(indexed_dataset):
    q = np.random.randn(128)

    sequential = indexed_dataset.to_table(
        nearest={
            "column": "vector",
            "q": q,
            "k": 10,
            "query_parallelism": 0,
        }
    )
    parallel = indexed_dataset.to_table(
        nearest={
            "column": "vector",
            "q": q,
            "k": 10,
            "query_parallelism": -1,
        }
    )

    assert sequential == parallel


def test_vector_index_invalid_query_parallelism(indexed_dataset):
    with pytest.raises(ValueError, match="query_parallelism"):
        indexed_dataset.scanner(
            nearest={
                "column": "vector",
                "q": np.random.randn(128),
                "k": 10,
                "query_parallelism": -2,
            }
        )


def test_vector_index_with_approx_mode(indexed_dataset):
    q = np.random.randn(128)

    for approx_mode in ["fast", "normal", "accurate"]:
        result = indexed_dataset.to_table(
            nearest={
                "column": "vector",
                "q": q,
                "k": 10,
                "approx_mode": approx_mode,
            }
        )
        assert len(result) == 10


def test_vector_index_invalid_approx_mode(indexed_dataset):
    with pytest.raises(ValueError, match="approx_mode"):
        indexed_dataset.scanner(
            nearest={
                "column": "vector",
                "q": np.random.randn(128),
                "k": 10,
                "approx_mode": "hacc",
            }
        )


@pytest.mark.parametrize("rq_graph_scoring", ["multi_bit", "one_bit_rerank"])
def test_ivf_hnsw_rq_graph_scoring(tmp_path, rq_graph_scoring):
    rng = np.random.default_rng(7)
    vectors = rng.standard_normal((256, 32), dtype=np.float32)
    ds = lance.write_dataset(vec_to_table(data=vectors), tmp_path)
    ds = ds.create_index(
        "vector",
        index_type="IVF_HNSW_RQ",
        num_partitions=2,
        num_bits=5,
        max_iters=2,
        sample_rate=2,
    )
    k = 10
    recalls = []
    for q in vectors[:8]:
        expected = np.argsort(np.linalg.norm(vectors - q, axis=1))[:k]
        result = ds.to_table(
            nearest={
                "column": "vector",
                "q": q,
                "k": k,
                "nprobes": 2,
                "rq_graph_scoring": rq_graph_scoring,
            },
            with_row_id=True,
        )
        assert len(result) == k
        found = set(result["_rowid"].to_pylist())
        recalls.append(len(found & set(expected.tolist())) / k)
    assert np.mean(recalls) >= 0.5


def test_vector_index_invalid_rq_graph_scoring(indexed_dataset):
    with pytest.raises(ValueError, match="rq_graph_scoring"):
        indexed_dataset.scanner(
            nearest={
                "column": "vector",
                "q": np.random.randn(128),
                "k": 10,
                "rq_graph_scoring": "two_bit",
            }
        )


def test_vector_index_invalid_quantized_refine_factor(indexed_dataset):
    with pytest.raises(ValueError, match="Quantized refine factor"):
        indexed_dataset.scanner(
            nearest={
                "column": "vector",
                "q": np.random.randn(128),
                "k": 10,
                "quantized_refine_factor": 0,
            }
        )

    with pytest.raises(ValueError, match="IVF_SQ, or IVF_HNSW_SQ"):
        indexed_dataset.to_table(
            nearest={
                "column": "vector",
                "q": np.zeros(128),
                "k": 5,
                "quantized_refine_factor": 2,
            }
        )


def test_nearest_preserves_existing_positional_arguments(dataset):
    query = np.random.default_rng(42).standard_normal(128).astype(np.float32)
    expected = dataset.to_table(
        columns=["id"],
        nearest={
            "column": "vector",
            "q": query,
            "k": 10,
            "use_index": False,
            "query_parallelism": 1,
            "approx_mode": "fast",
        },
    )
    actual = (
        ScannerBuilder(dataset)
        .columns(["id"])
        .nearest(
            "vector",
            query,
            10,
            None,
            None,
            None,
            None,
            None,
            False,
            None,
            1,
            "fast",
            None,
            None,
        )
        .to_scanner()
        .to_table()
    )
    assert actual == expected

    # New options are appended, so positional refinement arguments keep binding.
    parameters = list(inspect.signature(ScannerBuilder.nearest).parameters)
    assert parameters[parameters.index("quantized_refine_factor") :] == [
        "quantized_refine_factor",
        "refine_column",
        "refine_q",
        "refine_metric",
        "warp_imputation_rank",
        "rq_graph_scoring",
    ]


def test_knn_deleted_rows(tmp_path):
    data = create_table()
    ds = lance.write_dataset(data, tmp_path)
    ds.create_index(
        "vector",
        index_type="IVF_PQ",
        metric="cosine",
        num_partitions=4,
        num_sub_vectors=4,
    )
    ds.insert(create_table())

    ds.delete("id = 0")
    assert ds.count_rows() == data.num_rows * 2 - 2
    results = ds.to_table(
        nearest={"column": "vector", "q": data["vector"][0], "k": ds.count_rows()}
    )
    assert 0 not in results["id"]
    assert results.num_rows == ds.count_rows()


def test_nested_field_vector_index(tmp_path):
    """Test IVF_PQ indices on a vector field nested in a struct.

    Cover partition reads, nearest queries, appends, index optimization, and
    cosine distance using the nested field path ``data.embedding``.
    """
    # Create a dataset with nested vector field
    dimensions = 128
    num_rows = 256

    # Generate random vectors
    vectors = np.random.randn(num_rows, dimensions).astype(np.float32)
    vector_array = pa.FixedSizeListArray.from_arrays(
        pa.array(vectors.flatten()), dimensions
    )

    # Create nested structure with vector field
    schema = pa.schema(
        [
            pa.field("id", pa.int64()),
            pa.field(
                "data",
                pa.struct(
                    [
                        pa.field("embedding", pa.list_(pa.float32(), dimensions)),
                        pa.field("label", pa.string()),
                    ]
                ),
            ),
        ]
    )

    # Create struct array
    struct_array = pa.StructArray.from_arrays(
        [vector_array, pa.array([f"label_{i}" for i in range(num_rows)])],
        names=["embedding", "label"],
    )

    data = pa.table({"id": list(range(num_rows)), "data": struct_array}, schema=schema)

    # Create dataset
    uri = tmp_path / "test_nested_vector"
    dataset = lance.write_dataset(data, uri)

    # Verify the schema
    assert "data" in dataset.schema.names
    field = dataset.schema.field("data")
    assert pa.types.is_struct(field.type)

    # Create vector index on nested column
    dataset = dataset.create_index(
        column="data.embedding",
        index_type="IVF_PQ",
        num_partitions=4,
        num_sub_vectors=16,
    )

    # Verify index was created
    indices = dataset.describe_indices()
    assert len(indices) == 1
    assert indices[0].field_names == ["data.embedding"]

    reader = VectorIndexReader(dataset, indices[0].name)
    for with_vector in (False, True):
        partition_rows = sum(
            reader.read_partition(partition_id, with_vector=with_vector).num_rows
            for partition_id in range(reader.num_partitions())
        )
        assert partition_rows == num_rows

    # Test querying with the index
    query_vec = vectors[0]
    result = dataset.to_table(
        nearest={"column": "data.embedding", "q": query_vec, "k": 10, "nprobes": 2}
    )

    # Verify results
    assert len(result) == 10
    assert "data" in result.column_names
    assert "_distance" in result.column_names

    # The first result should be the query vector itself (or very close)
    assert result["id"][0].as_py() == 0
    assert result["_distance"][0].as_py() < 0.01  # Should be nearly zero

    # Write additional data to the dataset
    new_vectors = np.random.randn(50, dimensions).astype(np.float32)
    new_vector_array = pa.FixedSizeListArray.from_arrays(
        pa.array(new_vectors.flatten()), dimensions
    )

    new_struct_array = pa.StructArray.from_arrays(
        [new_vector_array, pa.array([f"new_label_{i}" for i in range(50)])],
        names=["embedding", "label"],
    )

    new_data = pa.table(
        {"id": list(range(num_rows, num_rows + 50)), "data": new_struct_array},
        schema=schema,
    )

    dataset = lance.write_dataset(new_data, uri, mode="append")

    # Verify query still works after appending data
    result = dataset.to_table(
        nearest={"column": "data.embedding", "q": query_vec, "k": 15, "nprobes": 2}
    )

    assert len(result) == 15
    assert "data" in result.column_names

    # Optimize the index to include new data
    dataset.optimize.optimize_indices()

    # Verify query works after optimization
    result = dataset.to_table(
        nearest={"column": "data.embedding", "q": query_vec, "k": 20, "nprobes": 2}
    )

    assert len(result) == 20

    # Test with cosine metric
    dataset = dataset.create_index(
        column="data.embedding",
        index_type="IVF_PQ",
        num_partitions=4,
        num_sub_vectors=16,
        metric="cosine",
        replace=True,
    )

    result = dataset.to_table(
        nearest={"column": "data.embedding", "q": query_vec, "k": 10, "nprobes": 2}
    )

    assert len(result) == 10

    # Verify total row count
    assert dataset.count_rows() == num_rows + 50


def test_prewarm_index(tmp_path):
    tbl = create_table()
    dataset = lance.write_dataset(tbl, tmp_path, data_storage_version="2.1")
    dataset = dataset.create_index(
        "vector",
        name="vector_index",
        index_type="IVF_PQ",
        num_partitions=4,
        num_sub_vectors=16,
    )
    # Prewarm the index
    dataset.prewarm_index("vector_index")

    new_data = create_table(nvec=10)
    dataset = lance.write_dataset(new_data, dataset.uri, mode="append")
    q = new_data["vector"][0].as_py()

    def func(rs: pa.Table):
        if "vector" not in rs:
            return
        assert rs["vector"][0].as_py() == q

    run(dataset, q=np.array(q), assert_func=func)


def test_vector_search_filter_uses_the_index_metric(tmp_path):
    # With no metric given, a VectorSearchQuery filter used to search with L2
    # and skip a cosine index. Rows 0-3 point the query's way but are far away;
    # rows 4-7 are near it in L2 and point elsewhere, so the two metrics pick
    # disjoint top 4s.
    vectors = [[10.0, 1.0]] * 4 + [[0.0, 1.0]] * 4
    ds = lance.write_dataset(
        pa.table(
            {
                "id": pa.array(range(8), pa.int64()),
                "vector": pa.array(vectors, pa.list_(pa.float32(), 2)),
                "text": ["match"] * 8,
            }
        ),
        tmp_path / "ds",
    )
    ds = ds.create_index(
        "vector",
        "IVF_FLAT",
        metric="cosine",
        num_partitions=1,
        ivf_centroids=np.array([[1.0, 0.0]], dtype=np.float32),
    )
    ds.create_scalar_index("text", "INVERTED")
    q = np.array([1.0, 0.0], dtype=np.float32)

    scanner = ds.scanner(
        columns=["id"],
        filter=VectorSearchQuery("vector", q, k=4),
        full_text_query=MatchQuery("match", column="text"),
        prefilter=True,
    )
    assert "ANNSubIndex" in scanner.explain_plan()
    assert sorted(scanner.to_table()["id"].to_pylist()) == [0, 1, 2, 3]


@pytest.mark.parametrize("prefilter", [True, False])
@pytest.mark.parametrize("dtype", ["int8", "uint8", "float16", "float32", "float64"])
def test_vector_search_filter_matches_column_element_type(tmp_path, dtype, prefilter):
    # The query was always sent as float32, which the distance kernels reject for
    # every other element type.
    rng = np.random.default_rng(7)
    query = rng.integers(0, 100, size=8)
    if dtype == "uint8":
        # Each row differs from the query in a different number of bits.
        metric = "hamming"
        distances = rng.permutation(40)
        flipped = np.arange(64) < distances[:, None]
        vectors = np.packbits(flipped, axis=1) ^ query.astype(np.uint8)
    else:
        metric = "l2"
        vectors = rng.integers(0, 100, size=(40, 8)).astype(dtype)
        distances = ((vectors.astype(np.float64) - query) ** 2).sum(axis=1)
    assert len(set(distances)) == 40
    ds = lance.write_dataset(
        pa.table(
            {
                "id": pa.array(range(40), pa.int64()),
                "vector": pa.FixedSizeListArray.from_arrays(
                    pa.array(vectors.reshape(-1)), 8
                ),
                "text": ["match" if i % 2 == 0 else "other" for i in range(40)],
            }
        ),
        tmp_path / "ds",
    )
    ds.create_scalar_index("text", "INVERTED")

    nearest = np.argsort(distances)
    if prefilter:
        # Text search over the 10 nearest rows.
        expected = [i for i in nearest[:10] if i % 2 == 0]
    else:
        # The 10 nearest rows of the text search result.
        expected = [i for i in nearest if i % 2 == 0][:10]

    result = ds.to_table(
        columns=["id"],
        filter=VectorSearchQuery("vector", query, k=10, metric=metric),
        full_text_query=MatchQuery("match", column="text"),
        prefilter=prefilter,
    )
    assert sorted(result["id"].to_pylist()) == sorted(expected)


@pytest.mark.parametrize("prefilter", [True, False])
@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
@pytest.mark.parametrize("shape", ["flat", "numpy", "list", "arrow", "sliced-fsl"])
def test_vector_search_filter_multivector_query(tmp_path, shape, dtype, prefilter):
    # A query of two vectors, flat or 2-D, is valid for a multivector column.
    rng = np.random.default_rng(11)
    docs = [rng.standard_normal((1 + i % 3, 2)).astype(dtype) for i in range(30)]
    query = np.array([[1.0, 0.0], [0.0, 1.0]])
    ds = lance.write_dataset(
        pa.table(
            {
                "id": pa.array(range(30), pa.int64()),
                "vector": pa.array(
                    # PyArrow 14 takes float16 values only as NumPy scalars.
                    [[list(vector) for vector in doc] for doc in docs],
                    pa.list_(pa.list_(pa.from_numpy_dtype(np.dtype(dtype)), 2)),
                ),
                "text": ["match" if i % 2 == 0 else "other" for i in range(30)],
            }
        ),
        tmp_path / "ds",
    )
    ds.create_scalar_index("text", "INVERTED")

    # Sum over the query vectors of the best cosine similarity in each row.
    def score(doc):
        doc = doc.astype(np.float64)
        doc = doc / np.linalg.norm(doc, axis=1, keepdims=True)
        return (query @ doc.T).max(axis=1).sum()

    scores = np.array([score(doc) for doc in docs])
    assert len(set(scores)) == 30
    nearest = np.argsort(-scores)
    if prefilter:
        expected = [i for i in nearest[:5] if i % 2 == 0]
    else:
        expected = [i for i in nearest if i % 2 == 0][:5]

    flat = query.reshape(-1)
    q = {
        "flat": flat,
        "numpy": query,
        "list": query.tolist(),
        "arrow": pa.array(query.tolist()),
        "sliced-fsl": pa.FixedSizeListArray.from_arrays(
            pa.array([9.0, 9.0, *flat], pa.float32()), 2
        )[1:],
    }[shape]
    result = ds.to_table(
        columns=["id"],
        filter=VectorSearchQuery("vector", q, k=5, metric="cosine"),
        full_text_query=MatchQuery("match", column="text"),
        prefilter=prefilter,
    )
    assert sorted(result["id"].to_pylist()) == sorted(expected)


@pytest.mark.parametrize("make_query", [np.array, pa.array, list])
def test_vector_search_filter_multivector_query_keeps_float64(tmp_path, make_query):
    # Float32 cannot tell 1e7 from 1e7 + 0.4, and turns 1e40 into infinity.
    vectors = [[[1e7, 0.0]], [[1e7 + 0.4, 0.0]], [[0.0, 1e40]]]
    ds = lance.write_dataset(
        pa.table(
            {
                "id": [0, 1, 2],
                "text": ["match"] * 3,
                "vector": pa.array(vectors, pa.list_(pa.list_(pa.float64(), 2))),
            }
        ),
        tmp_path / "test.lance",
    )
    ds.create_scalar_index("text", "INVERTED")
    for expected in (1, 2):
        q = make_query(vectors[expected])
        # A cosine similarity ignores the length, so the sizes need the L2 distance.
        nearest = {"column": "vector", "q": q, "k": 1, "metric": "l2"}
        result = ds.to_table(columns=["id"], nearest=nearest)
        filtered = ds.to_table(
            columns=["id"],
            filter=VectorSearchQuery("vector", q, k=1, metric="l2"),
            full_text_query=MatchQuery("match", column="text"),
        )
        assert result["id"].to_pylist() == [expected]
        assert filtered["id"].to_pylist() == [expected]


@pytest.mark.parametrize("prefilter", [True, False])
@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("multivector", [True, False])
def test_vector_search_filter_rejects_unusable_query(
    tmp_path, multivector, dtype, prefilter
):
    vector_type = pa.list_(pa.from_numpy_dtype(np.dtype(dtype)), 2)
    vectors = [np.array(v, dtype=dtype) for v in ([1.0, 0.0], [0.0, 1.0])]
    rows = [[list(v)] for v in vectors] if multivector else [list(v) for v in vectors]
    ds = lance.write_dataset(
        pa.table(
            {
                "id": [0, 1],
                "text": ["match"] * 2,
                "vector": pa.array(
                    rows, pa.list_(vector_type) if multivector else vector_type
                ),
            }
        ),
        tmp_path / "test.lance",
    )
    ds.create_scalar_index("text", "INVERTED")
    pairs = pa.list_(pa.float32())
    queries = [
        (pa.array([1.0, None], pa.float32()), "non-null"),
        (pa.array([[1.0, None], [0.0, 1.0]], pairs), "non-null"),
        (pa.array([[1.0, 0.0], None], pairs), "non-null"),
    ]
    if not multivector:
        # `nearest` runs one search per vector here, which a filter cannot do.
        queries.append((np.eye(2), "single query vector"))
    for query, message in queries:
        if message == "non-null":
            with pytest.raises(ValueError, match=message):
                nearest = {"column": "vector", "q": query, "k": 2}
                ds.to_table(columns=["id"], nearest=nearest)
        with pytest.raises(ValueError, match=message):
            ds.to_table(
                columns=["id"],
                filter=VectorSearchQuery("vector", query, k=2),
                full_text_query=MatchQuery("match", column="text"),
                prefilter=prefilter,
            )


@pytest.mark.parametrize("prefilter", [True, False])
@pytest.mark.parametrize("index_type", [None, "IVF_HNSW_SQ"])
def test_vector_search_filter_rejects_partial_multivector_query(
    tmp_path, index_type, prefilter
):
    # A flat query whose length is not a multiple of the vector width must be
    # rejected, as `nearest` rejects it, instead of dropping the trailing values.
    rng = np.random.default_rng(13)
    docs = [rng.standard_normal((1 + i % 3, 2)).astype("float32") for i in range(300)]
    ds = lance.write_dataset(
        pa.table(
            {
                "id": pa.array(range(300), pa.int64()),
                "vector": pa.array(
                    [doc.tolist() for doc in docs],
                    pa.list_(pa.list_(pa.float32(), 2)),
                ),
                "text": ["match"] * 300,
            }
        ),
        tmp_path / "ds",
    )
    ds.create_scalar_index("text", "INVERTED")
    if index_type is not None:
        ds = ds.create_index("vector", index_type, metric="cosine", num_partitions=2)

    partial = [1.0, 0.0, 999.0]
    # The four values of the last query would fit two vectors of the column.
    for query, nearest_message, message in [
        (partial, "size 3", "positive multiple"),
        ([partial], r"dim\(3\)", "size 3 does not match"),
        ([partial + [0.0]], r"dim\(4\)", "size 4 does not match"),
    ]:
        with pytest.raises(ValueError, match=nearest_message):
            ds.to_table(
                columns=["id"],
                nearest={"column": "vector", "q": query, "k": 5, "metric": "cosine"},
            )
        with pytest.raises(ValueError, match=message):
            ds.to_table(
                columns=["id"],
                filter=VectorSearchQuery("vector", query, k=5, metric="cosine"),
                full_text_query=MatchQuery("match", column="text"),
                prefilter=prefilter,
            )


def test_scanner_rejects_unknown_index_segments(tmp_path):
    tbl = create_table()
    dataset = lance.write_dataset(tbl, tmp_path)
    dataset = dataset.create_index("vector", index_type="IVF_FLAT", num_partitions=4)

    with pytest.raises(
        ValueError, match="with_index_segments referenced unknown index segments"
    ):
        dataset.scanner(
            nearest={
                "column": "vector",
                "q": np.random.randn(128).astype(np.float32),
                "k": 10,
            },
            index_segments=[uuid.uuid4()],
        ).to_table()


def test_scanner_rejects_invalid_index_segment_uuid(fragment_vector_dataset):
    dataset, _ = fragment_vector_dataset
    with pytest.raises(ValueError, match="invalid index segment uuid 'not-a-uuid'"):
        dataset.scanner(
            nearest={"column": "vector", "q": np.zeros(4), "k": 5},
            fragments=dataset.get_fragments()[1:],
            index_segments=["not-a-uuid"],
        ).to_table()


@pytest.mark.parametrize(
    "segments",
    [
        pytest.param(str(uuid.UUID(int=0)), id="single-string"),
        pytest.param(uuid.UUID(int=0), id="single-uuid"),
        pytest.param([123], id="integer-element"),
        pytest.param([None], id="none-element"),
    ],
)
def test_scanner_rejects_index_segment_types(fragment_vector_dataset, segments):
    dataset, _ = fragment_vector_dataset
    with pytest.raises(
        TypeError, match="index_segments must be an iterable of str or uuid.UUID"
    ):
        dataset.scanner(
            nearest={"column": "vector", "q": np.zeros(4), "k": 5},
            fragments=dataset.get_fragments()[1:],
            index_segments=segments,
        ).to_table()


def test_vector_index_distance_range(tmp_path):
    """Ensure vector index honors distance_range."""
    ndim = 128
    rng = np.random.default_rng(seed=42)
    base = rng.standard_normal((509, ndim)).astype(np.float32)
    zero_vec = np.zeros((1, ndim), dtype=np.float32)
    near_vec = np.full((1, ndim), 0.01, dtype=np.float32)
    far_vec = np.full((1, ndim), 500.0, dtype=np.float32)
    matrix = np.concatenate([zero_vec, near_vec, far_vec, base], axis=0)
    tbl = vec_to_table(data=matrix).append_column(
        "id", pa.array(np.arange(matrix.shape[0], dtype=np.int64))
    )
    dataset = lance.write_dataset(tbl, tmp_path / "vrange")
    indexed = dataset.create_index("vector", index_type="IVF_FLAT", num_partitions=4)

    q = zero_vec[0]
    distance_range = (0.0, 0.5)
    nprobes_all = 4

    # Brute force baseline (exact):
    # get full distance distribution and build expected in-range ids.
    all_results = indexed.to_table(
        columns=["id"],
        nearest={
            "column": "vector",
            "q": q,
            "k": matrix.shape[0],
            "use_index": False,
        },
    )
    all_distances = all_results["_distance"].to_numpy()
    assert len(all_distances) == matrix.shape[0]
    assert all_distances.min() == 0.0
    assert (
        all_distances.max() > distance_range[1]
    )  # ensure some values are out of range

    in_range_mask = (all_distances >= distance_range[0]) & (
        all_distances < distance_range[1]
    )
    expected_ids = set(all_results["id"].to_numpy()[in_range_mask].tolist())
    assert len(expected_ids) > 0

    # Compare distance_range results:
    # brute-force vs index path should match exactly for IVF_FLAT
    brute_results = indexed.to_table(
        columns=["id"],
        nearest={
            "column": "vector",
            "q": q,
            "k": matrix.shape[0],
            "distance_range": distance_range,
            "use_index": False,
        },
    )

    index_results = indexed.to_table(
        columns=["id"],
        nearest={
            "column": "vector",
            "q": q,
            "k": matrix.shape[0],
            "distance_range": distance_range,
            "nprobes": nprobes_all,
        },
    )

    brute_ids = brute_results["id"].to_numpy()
    index_ids = index_results["id"].to_numpy()
    brute_distances = brute_results["_distance"].to_numpy()
    index_distances = index_results["_distance"].to_numpy()

    assert set(brute_ids.tolist()).issubset(expected_ids)
    assert set(index_ids.tolist()).issubset(expected_ids)
    assert len(brute_ids) == len(index_ids)
    assert np.array_equal(brute_ids, index_ids)
    assert np.all(brute_distances >= distance_range[0]) and np.all(
        brute_distances < distance_range[1]
    )
    assert np.all(index_distances >= distance_range[0]) and np.all(
        index_distances < distance_range[1]
    )
    assert np.allclose(brute_distances, index_distances, rtol=1e-5, atol=0.0)


# =============================================================================
# Distributed vector index consistency helper
# =============================================================================


def _split_fragments_evenly(fragment_ids, world):
    """Split fragment_ids into `world` contiguous groups for distributed build.

    This keeps groups balanced and deterministic.
    """
    if world <= 0:
        raise ValueError(f"world must be >= 1, got {world}")
    n = len(fragment_ids)
    if n == 0:
        return [[] for _ in range(world)]
    world = min(world, n)
    group_size = n // world
    remainder = n % world
    groups = []
    start = 0
    for rank in range(world):
        extra = 1 if rank < remainder else 0
        end = start + group_size + extra
        groups.append(fragment_ids[start:end])
        start = end
    return groups


def build_distributed_vector_index(
    dataset,
    column,
    *,
    index_type="IVF_PQ",
    num_partitions=None,
    num_sub_vectors=None,
    world=2,
    **index_params,
):
    """Build a distributed vector index over fragment groups and commit."""

    frags = dataset.get_fragments()
    frag_ids = [f.fragment_id for f in frags]
    groups = _split_fragments_evenly(frag_ids, world)
    segments = []

    for g in groups:
        if not g:
            continue
        segments.append(
            dataset.create_index_uncommitted(
                column=column,
                index_type=index_type,
                fragment_ids=g,
                num_partitions=num_partitions,
                num_sub_vectors=num_sub_vectors,
                **index_params,
            )
        )

    return dataset.commit_existing_index_segments(f"{column}_idx", column, segments)


def _commit_segments_helper(
    ds, segments, column: str, index_name: Optional[str] = None
):
    if index_name is None:
        index_name = f"{column}_idx"
    return ds.commit_existing_index_segments(index_name, column, segments)


def _build_segments(
    ds,
    column: str,
    index_type: str,
    fragment_groups,
    *,
    index_name: Optional[str] = None,
    **index_kwargs,
):
    if index_name is None:
        index_name = f"{column}_idx"

    segments = []
    for group in fragment_groups:
        if not group:
            continue
        segments.append(
            ds.create_index_uncommitted(
                column=column,
                index_type=index_type,
                name=index_name,
                fragment_ids=group,
                **index_kwargs,
            )
        )
    return segments


def assert_distributed_vector_consistency(
    data,
    column,
    *,
    index_type="IVF_PQ",
    index_params=None,
    queries=None,
    topk=10,
    world=2,
    tmp_path=None,
    similarity_metric="strict",
    similarity_threshold=1.0,
):
    """Recall-only consistency check between single-machine and distributed indices.

    This helper keeps the original signature for compatibility but ignores
    similarity_metric. It compares recall@K against a ground truth computed via
    exact search (use_index=False), requires both indices to reach at least 0.5
    recall, and bounds their recall difference with similarity_threshold.

    Steps
    -----
    1) Write `data` to two URIs (single, distributed); ensure distributed has >=2
       fragments (rewrite with max_rows_per_file if needed)
    2) Build a single-machine index via `create_index`
    3) Global training (IVF/PQ) using `IndicesBuilder.prepare_global_ivf_pq` when
       appropriate; for IVF_FLAT/SQ variants, train IVF centroids via
       `IndicesBuilder.train_ivf`
    4) Build the distributed index via
       `lance.indices.builder.build_distributed_vector_index`, passing the
       preprocessed artifacts
    5) For each query, compute ground-truth TopK IDs using exact search
       (use_index=False), then compute TopK using single index and the distributed
       index with consistent nearest settings (refine_factor=100; IVF probes all
       fixture partitions)
    6) Compute recall for single and distributed, require each to be >= 0.5,
       and bound their absolute difference with similarity_threshold.
    """
    # Keep signature compatibility but ignore the superseded metric selector.
    _ = similarity_metric

    index_params = index_params or {}

    # Create two datasets: single-machine and distributed builds
    tmp_dir = None
    if tmp_path is not None:
        base = str(tmp_path)
        single_uri = os.path.join(base, "vector_single")
        dist_uri = os.path.join(base, "vector_distributed")
    else:
        tmp_dir = tempfile.mkdtemp(prefix="lance_vec_consistency_")
        base = tmp_dir
        single_uri = os.path.join(base, "vector_single")
        dist_uri = os.path.join(base, "vector_distributed")

    single_ds = lance.write_dataset(data, single_uri)
    dist_ds = lance.write_dataset(data, dist_uri)

    # Ensure distributed dataset has ≥2 fragments by rewriting with small files
    if len(dist_ds.get_fragments()) < 2:
        dist_ds = lance.write_dataset(
            data, dist_uri, mode="overwrite", max_rows_per_file=500
        )

    num_rows = single_ds.count_rows()
    nparts = index_params.get("num_partitions", None)
    is_pq = index_type in {"IVF_PQ", "IVF_HNSW_PQ"}
    # Eight-bit PQ needs at least 256 centroids and sample_rate >= 2.
    sample_rate = 2 if is_pq else min(8, num_rows // max(1, nparts or 1))
    max_iters = index_params.get("max_iters", 5)
    build_params = dict(index_params)
    build_params.setdefault("sample_rate", sample_rate)
    build_params.setdefault("max_iters", max_iters)

    # Build single-machine index
    single_ds = single_ds.create_index(
        column=column,
        index_type=index_type,
        **build_params,
    )

    # Global training / preparation for distributed build
    preprocessed = None
    builder = IndicesBuilder(single_ds, column)
    nsub = index_params.get("num_sub_vectors", None)
    dist_type = index_params.get("metric", "l2")

    if is_pq:
        assert num_rows >= 512, "8-bit PQ training requires at least 512 rows"
        preprocessed = builder.prepare_global_ivf_pq(
            nparts,
            nsub,
            distance_type=dist_type,
            sample_rate=sample_rate,
            max_iters=max_iters,
        )
    elif (
        ("IVF_FLAT" in index_type)
        or ("IVF_SQ" in index_type)
        or ("IVF_HNSW_FLAT" in index_type)
    ):
        ivf_model = builder.train_ivf(
            nparts,
            distance_type=dist_type,
            sample_rate=sample_rate,
            max_iters=max_iters,
        )
        preprocessed = {"ivf_centroids": ivf_model.centroids}

    # Distributed build + merge
    extra = {
        k: v
        for k, v in index_params.items()
        if k not in {"num_partitions", "num_sub_vectors"}
    }
    if preprocessed is not None:
        if (
            "ivf_centroids" in preprocessed
            and preprocessed["ivf_centroids"] is not None
        ):
            extra["ivf_centroids"] = preprocessed["ivf_centroids"]
        if "pq_codebook" in preprocessed and preprocessed["pq_codebook"] is not None:
            extra["pq_codebook"] = preprocessed["pq_codebook"]

    dist_ds = build_distributed_vector_index(
        dist_ds,
        column,
        index_type=index_type,
        num_partitions=index_params.get("num_partitions", None),
        num_sub_vectors=index_params.get("num_sub_vectors", None),
        world=world,
        **extra,
    )

    # Normalize queries into a list of np.ndarray
    dim = single_ds.schema.field(column).type.list_size
    if queries is None:
        queries = [np.random.randn(dim).astype(np.float32)]
    elif isinstance(queries, np.ndarray) and queries.ndim == 1:
        queries = [queries.astype(np.float32)]
    else:
        queries = [np.asarray(q, dtype=np.float32) for q in queries]

    # Collect TopK id lists for ground truth, single, and distributed
    gt_ids = []
    single_ids = []
    dist_ids = []

    for q in queries:
        # Ground truth via exact search
        gt_tbl = single_ds.to_table(
            nearest={"column": column, "q": q, "k": topk, "use_index": False},
            columns=["id"],
        )
        gt_ids.append(np.array(gt_tbl["id"].to_pylist(), dtype=np.int64))

        # Consistent nearest settings for index-based search
        nearest = {"column": column, "q": q, "k": topk, "refine_factor": 100}
        if "IVF" in index_type:
            nearest["nprobes"] = int(index_params.get("num_partitions", 4))
        if "HNSW" in index_type:
            # Ensure ef is large enough even when refine_factor multiplies k for HNSW
            effective_k = topk * int(
                nearest["refine_factor"]
            )  # HNSW uses k * refine_factor
            nearest["ef"] = max(effective_k, 256)

        s_tbl = single_ds.to_table(nearest=nearest, columns=["id"])  # single index
        d_tbl = dist_ds.to_table(nearest=nearest, columns=["id"])  # distributed index
        single_ids.append(np.array(s_tbl["id"].to_pylist(), dtype=np.int64))
        dist_ids.append(np.array(d_tbl["id"].to_pylist(), dtype=np.int64))

    gt_ids = np.array(gt_ids, dtype=object)
    single_ids = np.array(single_ids, dtype=object)
    dist_ids = np.array(dist_ids, dtype=object)

    # User-specified recall computation
    def compute_recall(gt: np.ndarray, result: np.ndarray) -> float:
        recalls = [
            np.isin(rst, gt_vector).sum() / rst.shape[0]
            for (rst, gt_vector) in zip(result, gt)
        ]
        return np.mean(recalls)

    rs = compute_recall(gt_ids, single_ids)
    rd = compute_recall(gt_ids, dist_ids)

    assert rs >= 0.5, (
        f"Single-machine {index_type} recall below 0.5: recall={rs:.3f}, "
        f"num_partitions={nparts}, topk={topk}, queries={len(queries)}"
    )
    assert rd >= 0.5, (
        f"Distributed {index_type} recall below 0.5: recall={rd:.3f}, "
        f"num_partitions={nparts}, topk={topk}, queries={len(queries)}"
    )
    max_recall_difference = 1 - similarity_threshold
    assert abs(rs - rd) <= max_recall_difference, (
        f"Recall difference too large: single={rs:.3f}, distributed={rd:.3f}, "
        f"diff={abs(rs - rd):.3f} (> {max_recall_difference:.3f})"
    )

    # Cleanup temporary directory if used
    if tmp_dir is not None:
        try:
            shutil.rmtree(tmp_dir)
        except Exception as e:
            logging.exception("Failed to remove temporary directory %s: %s", tmp_dir, e)


def _make_sample_dataset_base(
    tmp_path: Path,
    name: str,
    n_rows: int = 1000,
    dim: int = 128,
    max_rows_per_file: int = 500,
):
    """Common helper to construct sample datasets for distributed index tests."""
    mat = np.random.default_rng(42).random((n_rows, dim), dtype=np.float32)
    ids = np.arange(n_rows)
    arr = pa.FixedSizeListArray.from_arrays(pa.array(mat.reshape(-1)), dim)
    tbl = pa.table({"id": ids, "vector": arr})
    return lance.write_dataset(
        tbl, tmp_path / name, max_rows_per_file=max_rows_per_file
    )


@pytest.mark.parametrize(
    "index_type",
    [
        "IVF_FLAT",
        "IVF_PQ",
        "IVF_SQ",
    ],
)
def test_distributed_ivf_two_shard_build_merge_and_search(tmp_path, index_type):
    dim = 32
    num_partitions = 2
    ds = _make_sample_dataset_base(
        tmp_path,
        f"dist_{index_type.lower()}",
        n_rows=640,
        dim=dim,
        max_rows_per_file=320,
    )
    frags = ds.get_fragments()
    assert len(frags) == 2
    fragment_groups = [[fragment.fragment_id] for fragment in frags]
    builder = IndicesBuilder(ds, "vector")
    build_kwargs = {"num_partitions": num_partitions}
    if index_type == "IVF_PQ":
        preprocessed = builder.prepare_global_ivf_pq(
            num_partitions=num_partitions,
            num_subvectors=4,
            distance_type="l2",
            sample_rate=2,
            max_iters=2,
        )
        assert set(preprocessed) == {"ivf_centroids", "pq_codebook"}
        assert len(preprocessed["ivf_centroids"]) == num_partitions
        assert preprocessed["ivf_centroids"].type.list_size == dim
        assert len(preprocessed["pq_codebook"]) > 0
        assert preprocessed["pq_codebook"].type.list_size == dim
        build_kwargs.update(
            num_sub_vectors=4,
            ivf_centroids=preprocessed["ivf_centroids"],
            pq_codebook=preprocessed["pq_codebook"],
        )
    else:
        ivf_model = builder.train_ivf(
            num_partitions=num_partitions,
            distance_type="l2",
            sample_rate=8,
            max_iters=2,
        )
        build_kwargs["ivf_centroids"] = ivf_model.centroids

    segments = _build_segments(
        ds,
        "vector",
        index_type,
        fragment_groups,
        index_name="vector_idx",
        **build_kwargs,
    )
    assert len(segments) == 2
    ds = _commit_segments_helper(ds, segments, column="vector")

    stats = ds.stats.index_stats("vector_idx")
    assert stats["index_type"] == index_type
    q = np.random.default_rng(43).random(dim, dtype=np.float32)
    results = ds.to_table(
        nearest={
            "column": "vector",
            "q": q,
            "k": 5,
            "nprobes": num_partitions,
            "refine_factor": 10,
        }
    )
    assert 0 < len(results) <= 5


def test_commit_existing_index_segments_accepts_index_metadata(tmp_path):
    ds = _make_sample_dataset_base(
        tmp_path, "legacy_metadata_commit", n_rows=512, dim=32, max_rows_per_file=256
    )
    frags = ds.get_fragments()
    assert len(frags) == 2

    ivf_model = IndicesBuilder(ds, "vector").train_ivf(
        num_partitions=2,
        distance_type="l2",
        sample_rate=8,
        max_iters=2,
    )
    base_kwargs = {
        "column": "vector",
        "index_type": "IVF_FLAT",
        "num_partitions": 2,
        "ivf_centroids": ivf_model.centroids,
    }
    first = ds.create_index_uncommitted(
        **base_kwargs,
        fragment_ids=[frags[0].fragment_id],
    )
    second = ds.create_index_uncommitted(
        **base_kwargs,
        fragment_ids=[frags[1].fragment_id],
    )

    merged = ds.merge_existing_index_segments([first, second])
    ds = ds.commit_existing_index_segments("vector_idx", "vector", [merged])

    q = np.random.rand(32).astype(np.float32)
    results = ds.to_table(nearest={"column": "vector", "q": q, "k": 5})
    assert 0 < len(results) <= 5


def test_distributed_ivf_rq_shared_rotation(tmp_path):
    """Two IVF_RQ segments built on separate fragments with one shared RaBitQ rotation
    merge into a single committed, queryable index. The shared ``rabitq_model`` (from
    ``lance.lance.indices.build_rq_model``) is what makes the independently built
    segments mergeable."""
    from lance.lance import indices

    dim = 32
    ds = _make_sample_dataset_base(
        tmp_path, "dist_rq_merge", n_rows=512, dim=dim, max_rows_per_file=256
    )
    frags = ds.get_fragments()
    assert len(frags) == 2

    ivf_model = IndicesBuilder(ds, "vector").train_ivf(
        num_partitions=2,
        distance_type="l2",
        sample_rate=8,
        max_iters=2,
    )
    rabitq_model = indices.build_rq_model(dimension=dim, num_bits=1)
    base_kwargs = {
        "column": "vector",
        "index_type": "IVF_RQ",
        "num_partitions": 2,
        "num_bits": 1,
        "ivf_centroids": ivf_model.centroids,
        "rabitq_model": rabitq_model,
    }
    first = ds.create_index_uncommitted(
        **base_kwargs,
        fragment_ids=[frags[0].fragment_id],
    )
    second = ds.create_index_uncommitted(
        **base_kwargs,
        fragment_ids=[frags[1].fragment_id],
    )

    merged = ds.merge_existing_index_segments([first, second])
    merged_files = {f.path: f for f in (merged.files or [])}
    for name in ("index.idx", "auxiliary.idx"):
        assert name in merged_files
        assert merged_files[name].file_metadata_size_bytes is not None
        assert (
            0
            < merged_files[name].file_metadata_size_bytes
            <= merged_files[name].size_bytes
        )

    ds = ds.commit_existing_index_segments("vector_idx", "vector", [merged])

    reopened = lance.dataset(ds.uri)
    committed_txn = reopened.get_transactions(1)[0]
    assert committed_txn is not None and committed_txn.operation is not None
    committed_indices = [
        idx for idx in committed_txn.operation.new_indices if idx.name == "vector_idx"
    ]
    assert len(committed_indices) == 1
    committed_files = {f.path: f for f in (committed_indices[0].files or [])}
    for name in ("index.idx", "auxiliary.idx"):
        assert name in committed_files
        assert (
            committed_files[name].file_metadata_size_bytes
            == merged_files[name].file_metadata_size_bytes
        )

    q = np.random.rand(dim).astype(np.float32)
    results = reopened.to_table(nearest={"column": "vector", "q": q, "k": 5})
    assert 0 < len(results) <= 5


def test_plan_index_segment_merge_ivf_rq(tmp_path: Path) -> None:
    """Plan disjoint merge tasks, run them, and commit every output at once.

    The plan and results are pickled to mimic the driver/executor boundary,
    and the second round consumes the packed outputs of the first, so IVF_RQ
    merges must compose.
    """
    from lance.lance import indices

    dim = 32
    ds = _make_sample_dataset_base(
        tmp_path, "plan_segment_merge", n_rows=1024, dim=dim, max_rows_per_file=256
    )
    frags = ds.get_fragments()
    assert len(frags) == 4

    ivf_model = IndicesBuilder(ds, "vector").train_ivf(
        num_partitions=2,
        distance_type="l2",
        sample_rate=8,
    )
    rabitq_model = indices.build_rq_model(dimension=dim, num_bits=1)
    base_kwargs = {
        "column": "vector",
        "index_type": "IVF_RQ",
        "num_partitions": 2,
        "num_bits": 1,
        "ivf_centroids": ivf_model.centroids,
        "rabitq_model": rabitq_model,
    }
    segments = [
        ds.create_index_uncommitted(**base_kwargs, fragment_ids=[frag.fragment_id])
        for frag in frags
    ]
    ds = ds.commit_existing_index_segments("vector_idx", "vector", segments)

    with pytest.raises(ValueError, match="segments_per_task"):
        ds.plan_index_segment_merge("vector_idx", 1)

    plan = ds.plan_index_segment_merge("vector_idx", 2)
    assert [len(task["sources"]) for task in plan.tasks] == [2, 2]
    assert plan.index_name == "vector_idx"
    assert plan.read_version == ds.version

    newest = ds.plan_index_segment_merge("vector_idx", 2, max_segments_to_merge=2)
    assert [len(task["sources"]) for task in newest.tasks] == [2]

    plan = pickle.loads(pickle.dumps(plan))
    results = [
        pickle.loads(pickle.dumps(ds.execute_index_merge_task(plan, task_id)))
        for task_id in plan.task_ids
    ]
    assert sorted(result.task_id for result in results) == [0, 1]
    assert len({result.output_id for result in results}) == 2
    ds = ds.commit_index_merge_results(plan, results)

    # Committing the same round again must fail: its sources are gone, so the
    # caller has to re-plan rather than re-derive what to replace.
    with pytest.raises(ValueError, match="Re-plan the merge"):
        ds.commit_index_merge_results(plan, results)

    second_round = ds.plan_index_segment_merge("vector_idx", 2)
    assert [len(task["sources"]) for task in second_round.tasks] == [2]
    final = ds.execute_index_merge_task(second_round, 0)
    ds = ds.commit_index_merge_results(second_round, [final])
    assert ds.plan_index_segment_merge("vector_idx", 2).tasks == []

    q = np.random.rand(dim).astype(np.float32)
    results = ds.to_table(nearest={"column": "vector", "q": q, "k": 5})
    assert 0 < len(results) <= 5


def test_commit_existing_index_segments_accepts_uncommitted_vector_segments(tmp_path):
    dim = 32
    ds = _make_sample_dataset_base(
        tmp_path,
        "segment_commit_ds",
        n_rows=512,
        dim=dim,
        max_rows_per_file=256,
    )
    frags = ds.get_fragments()
    assert len(frags) == 2
    ivf_model = IndicesBuilder(ds, "vector").train_ivf(
        num_partitions=2,
        distance_type="l2",
        sample_rate=8,
        max_iters=2,
    )

    segments = [
        ds.create_index_uncommitted(
            "vector",
            "IVF_FLAT",
            name="vector_idx",
            train=True,
            fragment_ids=[fragment.fragment_id],
            num_partitions=2,
            ivf_centroids=ivf_model.centroids,
        )
        for fragment in frags
    ]

    assert len(segments) == 2
    ds = ds.commit_existing_index_segments("vector_idx", "vector", segments)

    q = np.random.rand(dim).astype(np.float32)
    results = ds.to_table(nearest={"column": "vector", "q": q, "k": 5})
    assert 0 < len(results) <= 5


def test_distributed_ivf_pq_order_invariance(tmp_path: Path):
    """Ensure distributed IVF_PQ build is invariant to shard build order."""
    dim = 32
    ds = _make_sample_dataset_base(
        tmp_path, "dist_ds", n_rows=640, dim=dim, max_rows_per_file=320
    )

    # Global IVF+PQ training once; artifacts are reused across shard orders.
    builder = IndicesBuilder(ds, "vector")
    pre = builder.prepare_global_ivf_pq(
        num_partitions=2,
        num_subvectors=4,
        distance_type="l2",
        sample_rate=2,
        max_iters=2,
    )

    # Copy the dataset twice so index manifests do not clash and we can vary
    # the shard build order independently on identical data.
    ds_order_12 = lance.write_dataset(
        ds.to_table(), tmp_path / "pq_order_node1_node2", max_rows_per_file=320
    )
    ds_order_21 = lance.write_dataset(
        ds.to_table(), tmp_path / "pq_order_node2_node1", max_rows_per_file=320
    )

    # For each copy, derive two shard groups from its own fragments.
    frags_12 = ds_order_12.get_fragments()
    assert len(frags_12) == 2
    mid_12 = len(frags_12) // 2
    node1_12 = [f.fragment_id for f in frags_12[:mid_12]]
    node2_12 = [f.fragment_id for f in frags_12[mid_12:]]
    assert node1_12 and node2_12

    frags_21 = ds_order_21.get_fragments()
    assert len(frags_21) == 2
    mid_21 = len(frags_21) // 2
    node1_21 = [f.fragment_id for f in frags_21[:mid_21]]
    node2_21 = [f.fragment_id for f in frags_21[mid_21:]]
    assert node1_21 and node2_21

    def build_distributed_ivf_pq(ds_copy, shard_order):
        try:
            segments = _build_segments(
                ds_copy,
                "vector",
                "IVF_PQ",
                shard_order,
                index_name="vector_idx",
                num_partitions=2,
                num_sub_vectors=4,
                ivf_centroids=pre["ivf_centroids"],
                pq_codebook=pre["pq_codebook"],
            )
            return _commit_segments_helper(ds_copy, segments, column="vector")
        except ValueError as e:
            raise e

    ds_12 = build_distributed_ivf_pq(ds_order_12, [node1_12, node2_12])
    ds_21 = build_distributed_ivf_pq(ds_order_21, [node2_21, node1_21])

    # Sample queries once from the original dataset and reuse for both index builds
    # to check order invariance under distributed PQ training and merging.
    k = 5
    queries = np.random.default_rng(43).random((3, dim), dtype=np.float32)

    def collect_ids_and_distances(ds_with_index):
        ids_per_query = []
        dists_per_query = []
        for q in queries:
            tbl = ds_with_index.to_table(
                columns=["id", "_distance"],
                nearest={
                    "column": "vector",
                    "q": q,
                    "k": k,
                    "nprobes": 2,
                    "refine_factor": 10,
                },
            )
            ids_per_query.append([int(x) for x in tbl["id"].to_pylist()])
            dists_per_query.append(tbl["_distance"].to_numpy())
        return ids_per_query, dists_per_query

    ids_12, dists_12 = collect_ids_and_distances(ds_12)
    ids_21, dists_21 = collect_ids_and_distances(ds_21)

    # TopK ids must match exactly and distances must be numerically stable across
    # different shard build orders (allow tiny floating error).
    assert ids_12 == ids_21
    for a, b in zip(dists_12, dists_21):
        assert np.allclose(a, b, atol=1e-6)


def test_distributed_ivf_pq_dot_with_prepared_codebook(tmp_path):
    # Dot IVF_PQ encodes raw vectors with their nearest (L2) codewords, so a
    # prepared codebook must be trained without IVF residuals and applied with L2.
    # Data away from the origin makes either mistake drop recall far below the
    # single-node build.
    rng = np.random.default_rng(0)
    data = rng.uniform(0.5, 1.5, (4000, 8)).astype(np.float32)
    queries = rng.uniform(-0.5, 0.5, (20, 8)).astype(np.float32)
    table = pa.table(
        {
            "id": np.arange(len(data)),
            "vector": pa.FixedSizeListArray.from_arrays(pa.array(data.ravel()), 8),
        }
    )
    params = {"metric": "dot", "num_partitions": 4, "num_sub_vectors": 4}

    single = lance.write_dataset(table, tmp_path / "single", max_rows_per_file=1000)
    single.create_index("vector", "IVF_PQ", **params)

    dist = lance.write_dataset(table, tmp_path / "dist", max_rows_per_file=1000)
    pre = IndicesBuilder(dist, "vector").prepare_global_ivf_pq(
        4, 4, distance_type="dot", sample_rate=15
    )
    dist = build_distributed_vector_index(dist, "vector", **pre, **params)

    def recall(ds):
        hits = 0
        for q in queries:
            nearest = {"column": "vector", "q": q, "k": 10, "nprobes": 4}
            ids = ds.to_table(columns=["id"], nearest=nearest)["id"].to_numpy()
            hits += np.isin(ids, np.argsort(-(data @ q))[:10]).sum()
        return hits / (10 * len(queries))

    single_recall, dist_recall = recall(single), recall(dist)
    assert dist_recall >= max(0.5, single_recall - 0.1), (
        f"distributed recall {dist_recall:.3f} vs single-node {single_recall:.3f}"
    )


@pytest.mark.parametrize("prefilter", [True, False])
@pytest.mark.parametrize(
    "index_metric,metric,use_index,expected_ids",
    [
        (None, None, True, [0, 1]),
        ("cosine", None, True, [2, 3]),
        ("dot", None, True, [4, 5]),
        ("cosine", "cosine", True, [2, 3]),
        ("cosine", "l2", True, [0, 1]),
        ("cosine", None, False, [0, 1]),
        ("cosine", "cosine", False, [2, 3]),
    ],
)
def test_vector_search_filter_metric(
    tmp_path, prefilter, index_metric, metric, use_index, expected_ids
):
    # Each metric has a disjoint top two, so an L2 fallback cannot pass by chance.
    vectors = [[1, 0.1], [1, 0.2], [3, 0], [4, 0.01], [10, 4], [9, 5], None]
    table = pa.table(
        {
            "id": range(len(vectors)),
            "vector": pa.array(vectors, type=pa.list_(pa.float32(), 2)),
            "text": ["match"] * len(vectors),
        }
    )
    ds = lance.write_dataset(table, tmp_path, max_rows_per_file=2)
    if index_metric is not None:
        ds.create_index(
            "vector",
            "IVF_FLAT",
            metric=index_metric,
            num_partitions=1,
            ivf_centroids=np.array([[1, 0]], dtype=np.float32),
        )
    ds.create_scalar_index("text", "INVERTED")

    scanner = ds.scanner(
        columns=["id"],
        filter=VectorSearchQuery(
            "vector", [1, 0], k=2, metric=metric, use_index=use_index
        ),
        full_text_query=MatchQuery("match", column="text"),
        prefilter=prefilter,
    )
    uses_ann = (
        prefilter
        and use_index
        and index_metric is not None
        and metric in (None, index_metric)
    )
    assert ("ANNIvf" in scanner.explain_plan()) == uses_ann
    assert sorted(scanner.to_table()["id"].to_pylist()) == expected_ids


@pytest.mark.parametrize("prefilter", [True, False])
def test_fts_filter_binary_default_metric(tmp_path, prefilter):
    ds = lance.write_dataset(
        pa.table(
            {
                "id": [0, 1, 2],
                "vector": pa.array([[128, 0], [3, 0], None], pa.list_(pa.uint8(), 2)),
                "text": ["match"] * 3,
            }
        ),
        tmp_path,
        max_rows_per_file=1,
    )
    ds.create_scalar_index("text", "INVERTED")
    result = ds.to_table(
        columns=["id"],
        nearest={"column": "vector", "q": np.array([0, 0], dtype=np.uint8), "k": 1},
        filter=MatchQuery("match", column="text"),
        prefilter=prefilter,
    )
    assert result["id"].to_pylist() == [0]


def test_fts_filter_vector_search(tmp_path):
    # Create dataset with vector and text columns
    ids = list(range(1, 301))
    vectors = [[float(i)] * 4 for i in ids]

    # Create text data:
    #   "text <i>" for ids 1-255, 299, 300,
    #   "noop <i>" for 256-298,
    texts = []
    for i in ids:
        if i <= 255:
            texts.append(f"text {i}")
        elif i <= 298:
            texts.append(f"noop {i}")
        else:
            texts.append(f"text {i}")

    categories = []
    for i in ids:
        if i % 3 == 1:
            categories.append("literature")
        elif i % 3 == 2:
            categories.append("science")
        else:
            categories.append("geography")

    table = pa.table(
        {
            "id": ids,
            "vector": pa.array(vectors, type=pa.list_(pa.float32(), 4)),
            "text": texts,
            "category": categories,
        }
    )

    # Write dataset and create indices
    dataset = lance.write_dataset(table, tmp_path)
    dataset = dataset.create_index(
        "vector",
        index_type="IVF_PQ",
        num_partitions=2,
        num_sub_vectors=4,
    )
    dataset.create_scalar_index("text", index_type="INVERTED", with_position=True)

    query_vector = [300.0, 300.0, 300.0, 300.0]

    # Case 1: search with prefilter=true, query_filter=match("text")
    scanner = dataset.scanner(
        filter=MatchQuery("text", "text"),
        nearest={"column": "vector", "q": query_vector, "k": 5},
        prefilter=True,
    )

    result = scanner.to_table()
    ids_result = result["id"].to_pylist()
    assert [300, 299, 255, 254, 253] == ids_result

    # Case 2: search with prefilter=true, search_filter=match("text"),
    #         filter="category='geography'"
    scanner = dataset.scanner(
        nearest={"column": "vector", "q": query_vector, "k": 5},
        prefilter=True,
        filter={
            "expr_filter": "category='geography'",
            "search_filter": MatchQuery("text", "text"),
        },
    )

    result = scanner.to_table()
    ids_result = result["id"].to_pylist()
    assert [300, 255, 252, 249, 246] == ids_result

    # Case 3: search with prefilter=false, search_filter=match("text")
    # Refine approximate IVF-PQ scores so the strict distance order is deterministic.
    scanner = dataset.scanner(
        filter=MatchQuery("text", "text"),
        nearest={
            "column": "vector",
            "q": query_vector,
            "k": 5,
            "refine_factor": 1,
        },
        prefilter=False,
    )

    result = scanner.to_table()
    ids_result = result["id"].to_pylist()
    assert [300, 299] == ids_result

    # Case 4: search with prefilter=false, search_filter=match("text"),
    #         filter="category='geography'"
    scanner = dataset.scanner(
        nearest={"column": "vector", "q": query_vector, "k": 5},
        prefilter=False,
        filter={
            "expr_filter": "category='geography'",
            "search_filter": MatchQuery("text", "text"),
        },
    )

    result = scanner.to_table()
    ids_result = result["id"].to_pylist()
    assert [300] == ids_result

    # Case 5: search with prefilter=false, search_filter=phrase("text")
    scanner = dataset.scanner(
        nearest={"column": "vector", "q": query_vector, "k": 5},
        prefilter=False,
        filter=PhraseQuery("text", "text"),
    )

    with pytest.raises(ValueError):
        scanner.to_table()

    # Case 6: search with prefilter=false, search_filter=phrase("text")
    scanner = dataset.scanner(
        nearest={"column": "vector", "q": query_vector, "k": 5},
        prefilter=False,
        filter={
            "expr_filter": "category='geography'",
            "search_filter": PhraseQuery("text", "text"),
        },
    )

    with pytest.raises(ValueError):
        scanner.to_table()


def test_scanner_hnsw_uses_loaded_partition_beam(tmp_path):
    import re
    import subprocess
    import sys

    path = tmp_path / "hnsw.lance"
    values = np.random.default_rng(42).standard_normal((128, 8)).astype("float32")
    vectors = pa.FixedSizeListArray.from_arrays(values.ravel(), 8)
    ds = lance.write_dataset(
        pa.table({"id": range(len(values)), "vector": vectors}), path
    )
    ds.create_index("vector", "IVF_HNSW_SQ", num_partitions=1)
    ds.create_scalar_index("id", "BTREE")

    # Trace the resolved native beam. Results alone can be identical at both beams.
    trace = tmp_path / "trace.json"
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import lance
from lance.tracing import trace_to_chrome

ds = lance.dataset(sys.argv[1])
trace_to_chrome(file=sys.argv[2])
nearest = {"column": "vector", "q": [0.0] * 8, "k": 10, "nprobes": 1}
for options in ({}, {"ef": 32, "search_effort": 1.0}):
    scan = ds.scanner(nearest={**nearest, **options}, filter="id < 64", prefilter=True)
    assert scan.to_table().num_rows == 10
""",
            str(path),
            str(trace),
        ],
        check=True,
        env={**os.environ, "LANCE_TRACING": "debug"},
    )
    searches = [
        event["args"]["params"]
        for event in json.loads(trace.read_text())
        if event.get("cat") == "lance_index::vector::hnsw::builder"
        and event.get("name") == "search"
        and event.get("ph") == "b"
    ]
    # The default beam can hold all 128 graph nodes. Explicit ef wins at any effort.
    beams = [int(re.search(r"\bef: (\d+)", params)[1]) for params in searches]
    assert beams == [128, 32]


def test_hnsw_sparse_filter_bounds_distance_work(tmp_path):
    ids = np.arange(4096)
    values = np.repeat(ids.astype("float32"), 8)
    ds = lance.write_dataset(
        pa.table(
            {
                "id": ids,
                "keep": ids % 32 == 0,
                "vector": pa.FixedSizeListArray.from_arrays(values, 8),
            }
        ),
        tmp_path / "sparse-hnsw.lance",
    )
    ds.create_index("vector", "IVF_HNSW_SQ", num_partitions=1, m=4)
    ds.delete("id = 0")
    passing = np.count_nonzero((ids % 32 == 0) & (ids != 0))

    for mode in ("normal", "fast"):
        stats = []
        scan = ds.scanner(
            columns=["id"],
            nearest={
                "column": "vector",
                "q": [0.0] * 8,
                "k": 4,
                "ef": 8,
                "nprobes": 1,
                "approx_mode": mode,
            },
            filter="keep",
            prefilter=True,
            scan_stats_callback=stats.append,
        )
        assert scan.to_table()["id"].to_pylist() == [32, 64, 96, 128]
        assert stats[0].all_counts["partitions_searched"] == 1
        # The index scores the passing SQ codes and can also score its centroid.
        assert passing <= stats[0].index_comparisons <= passing + 1


def test_index_scan_statistics_candidates_and_snapshot(tmp_path):
    centroids = np.eye(2, dtype=np.float32)
    vectors = np.repeat(centroids, [5, 3], axis=0)
    values = pa.array(vectors.ravel())
    vectors = pa.FixedSizeListArray.from_arrays(
        values, 2, mask=pa.array([False, True, False, False, False, True, False, False])
    )
    table = pa.table({"vector": vectors, "id": np.arange(8)})
    dataset = lance.write_dataset(table, tmp_path, max_rows_per_file=4)
    for metric in ("l2", "cosine"):
        dataset.create_index(
            "vector",
            "IVF_FLAT",
            name=f"vector_{metric}",
            metric=metric,
            num_partitions=2,
            ivf_centroids=centroids,
        )
    prior = lance.dataset(tmp_path, version=dataset.version)
    dataset.delete("id = 0")
    dataset = lance.write_dataset(table.slice(6), dataset.uri, mode="append")

    l2 = dataset.index_scan_statistics("vector_l2")
    cosine = dataset.index_scan_statistics("vector_cosine", include_segment_stats=True)
    assert isinstance(l2, IndexScanStatistics)
    assert l2.dataset_version == cosine.dataset_version == dataset.version
    assert l2.fragment_count == cosine.fragment_count == 3
    assert l2.live_rows == cosine.live_rows == 9
    assert l2.deleted_rows == cosine.deleted_rows == 1
    assert l2.total_data_bytes == cosine.total_data_bytes > 0
    assert l2.coverage.covered_fragment_count == 2
    assert list(l2.coverage.uncovered_fragment_ids) == [2]
    assert l2.coverage.uncovered_fragment_live_rows == 2
    assert cosine.coverage.covered_fragment_live_rows == 7
    assert l2.metric_type == "l2"
    assert cosine.metric_type == "cosine"
    assert l2.segments[0].uuid != cosine.segments[0].uuid
    assert isinstance(uuid.UUID(cosine.segments[0].uuid), uuid.UUID)
    assert l2.segments[0].ivf is None
    assert cosine.segments[0].base_id is None
    assert cosine.segments[0].ivf.num_partitions == 2
    assert cosine.segments[0].ivf.partition_entry_counts == [4, 2]
    assert cosine.segments[0].ivf.indexed_vector_entries == 6
    assert cosine.coverage.missing_live_rows is None

    gaps = dataset.index_scan_statistics("vector_l2", include_coverage_gaps=True)
    assert gaps.coverage.missing_live_rows == 0
    assert gaps.segments[0].ivf is None
    batch = dataset.index_scan_statistics_many(
        ["vector_cosine", "vector_l2", "vector_cosine"],
        include_segment_stats=True,
        include_partition_bytes=True,
        include_coverage_gaps=True,
    )
    assert [stats.index_name for stats in batch] == [
        "vector_cosine",
        "vector_l2",
        "vector_cosine",
    ]
    assert [stats.coverage.missing_live_rows for stats in batch] == [0, 0, 0]

    prior_stats = prior.index_scan_statistics("vector_cosine")
    assert prior_stats.dataset_version == prior.version
    assert prior_stats.live_rows == 8
    assert prior_stats.deleted_rows == 0
    assert len(prior_stats.coverage.uncovered_fragment_ids) == 0
    assert prior_stats.coverage.uncovered_data_bytes == 0
    assert prior_stats.segments[0].uuid == cosine.segments[0].uuid
    assert prior_stats.details == cosine.details
    with pytest.raises(AttributeError):
        setattr(l2, "live_rows", 100)
    with pytest.raises(KeyError, match="missing_index"):
        dataset.index_scan_statistics("missing_index")


def test_index_scan_statistics_hnsw_partitions(tmp_path):
    centroids = np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)
    vectors = np.repeat(centroids, [32, 1, 0], axis=0)
    ds = lance.write_dataset(vec_to_table(data=vectors), tmp_path, max_rows_per_file=16)
    ds.create_index(
        "vector",
        "IVF_HNSW_FLAT",
        num_partitions=3,
        ivf_centroids=centroids,
        m=4,
        ef_construction=16,
    )
    assert ds.index_scan_statistics("vector_idx").segments[0].hnsw is None

    segment = ds.index_scan_statistics("vector_idx", include_hnsw_stats=True).segments[
        0
    ]
    assert segment.ivf is None
    graphs = segment.hnsw.partitions
    assert list(graphs) == [0, 1, 2]
    assert [graph.num_nodes for graph in graphs.values()] == [32, 1, 0]
    assert graphs[0].num_levels > 1
    assert graphs[0].max_level == graphs[0].num_levels - 1
    assert graphs[2].num_levels == 0
    assert graphs[2].max_level is None

    batch = ds.index_scan_statistics_many(
        ["vector_idx", "vector_idx"], include_hnsw_stats=True
    )
    assert len(batch) == 2
    for stats in batch:
        assert [
            graph.num_nodes for graph in stats.segments[0].hnsw.partitions.values()
        ] == [
            32,
            1,
            0,
        ]


@pytest.mark.parametrize(
    ("entry_counts", "colocate", "expect_bytes"),
    [((8, 0), True, True), ((5, 3), True, True), ((5, 3), False, False)],
    ids=["owned_single", "owned_colocated", "shared"],
)
def test_index_scan_statistics_ivf_partition_bytes(
    tmp_path, monkeypatch, entry_counts, colocate, expect_bytes
):
    if colocate:
        monkeypatch.delenv("LANCE_IVF_COLOCATE_PARTITION_PAGES", raising=False)
    else:
        monkeypatch.setenv("LANCE_IVF_COLOCATE_PARTITION_PAGES", "0")
    centroids = np.eye(2, dtype=np.float32)
    vectors = np.repeat(centroids, entry_counts, axis=0)
    dataset = lance.write_dataset(
        vec_to_table(data=vectors), tmp_path, data_storage_version="2.2"
    )
    dataset.create_index(
        "vector", "IVF_FLAT", num_partitions=2, ivf_centroids=centroids
    )
    with pytest.raises(ValueError, match="requires include_segment_stats"):
        dataset.index_scan_statistics("vector_idx", include_partition_bytes=True)
    with pytest.raises(ValueError, match="requires include_segment_stats"):
        dataset.index_scan_statistics_many([], include_partition_bytes=True)

    baseline = dataset.index_scan_statistics("vector_idx", include_segment_stats=True)
    assert baseline.segments[0].ivf.partition_bytes is None
    results = dataset.index_scan_statistics_many(
        ["vector_idx", "vector_idx"],
        include_segment_stats=True,
        include_partition_bytes=True,
    )
    assert len(results) == 2
    for stats in results:
        ivf = stats.segments[0].ivf
        assert ivf.partition_entry_counts == list(entry_counts)
        if expect_bytes:
            assert ivf.partition_bytes[0] > 0
            if entry_counts[1] == 0:
                assert ivf.partition_bytes[1] == 0
            else:
                assert ivf.partition_bytes[1] > 0
        else:
            assert ivf.partition_bytes is None


def test_hnsw_returns_k_rows_with_many_duplicate_vectors(tmp_path):
    # Heavy duplication leaves closed clusters in the level-0 graph, which a
    # search can descend into. It must still return k rows from the partition.
    rng = np.random.default_rng(0)
    distinct = rng.standard_normal((20_000 // 60, 6)).astype(np.float32)
    vectors = distinct[rng.integers(0, len(distinct), 20_000)]
    table = vec_to_table(data=vectors).append_column(
        "id", pa.array(range(len(vectors)))
    )
    dataset = lance.write_dataset(table, tmp_path)
    dataset = dataset.create_index(
        "vector", index_type="IVF_HNSW_FLAT", num_partitions=1
    )

    k = 1000
    for row in rng.choice(len(vectors), 100, replace=False):
        ids = dataset.to_table(
            columns=["id", "_distance"],
            nearest={"column": "vector", "q": vectors[row], "k": k},
        )["id"].to_numpy()
        assert len(ids) == k
        assert len(np.unique(ids)) == k


@pytest.mark.parametrize(
    "element_type", [pa.float32(), pa.float64()], ids=["f32", "f64"]
)
def test_vector_filter_arrow_half_query(tmp_path, element_type):
    table = pa.table(
        {
            "id": range(6),
            "vector": pa.array(
                [[0, 0], [1, 0], [2, 0], [6, 0], None, [8, 0]],
                type=pa.list_(element_type, 2),
            ),
            "text": ["match", "match", "match", "match", None, "other"],
        }
    )
    ds = lance.write_dataset(table, tmp_path, max_rows_per_file=2)
    ds.create_scalar_index("text", "INVERTED")

    query = pa.array(np.array([2, 0], dtype=np.float16))
    result = ds.to_table(
        columns=["id"],
        filter=VectorSearchQuery("vector", query, k=2, metric="l2", use_index=False),
        full_text_query=MatchQuery("match", column="text"),
        prefilter=True,
    )
    assert sorted(result["id"].to_pylist()) == [1, 2]


def test_vector_search_query_reads_one_shot_iterables(tmp_path: Path):
    values = [[0.0, 0.0], [2.0, 3.0]]
    table = pa.table(
        {"id": [0, 1], "vector": pa.array(values, pa.list_(pa.float64(), 2))}
    )
    ds = lance.write_dataset(table, tmp_path)
    query = VectorSearchQuery("vector", iter([2.0, 3.0]), k=1)
    assert query.inner()["q"].to_pylist() == [2.0, 3.0]
    assert query._inner_for_dataset(ds)["q"].to_pylist() == [2.0, 3.0]


@pytest.mark.parametrize("index_type", ["IVF_PQ", "IVF_RQ"])
def test_create_int8_index_from_trained_centroids(tmp_path, index_type):
    # Four groups of vectors whose centers are not integers.
    centers = np.array([-90, -30, 30, 90])[np.arange(256) % 4]
    noise = np.random.default_rng(7).integers(-20, 21, (256, 16))
    vectors = (centers[:, None] + noise).astype(np.int8)
    column = pa.FixedSizeListArray.from_arrays(vectors.reshape(-1), 16)
    ds = lance.write_dataset(pa.table({"id": range(256), "vector": column}), tmp_path)
    models = IndicesBuilder(ds, "vector").prepare_global_ivf_pq(
        4, 4, sample_rate=16, max_iters=2, num_bits=4
    )
    kwargs = {"ivf_centroids": models["ivf_centroids"]}
    if index_type == "IVF_PQ":
        kwargs.update(pq_codebook=models["pq_codebook"], num_sub_vectors=4, num_bits=4)
    ds = ds.create_index("vector", index_type, num_partitions=4, **kwargs)

    # The index keeps the centroids as they are, not rounded to int8.
    stats = ds.stats.index_stats(ds.describe_indices()[0].name)["indices"][0]
    np.testing.assert_allclose(
        np.array(stats["centroids"]),
        np.stack(models["ivf_centroids"].to_numpy(zero_copy_only=False)),
        rtol=1e-6,
    )
    nearest = {"column": "vector", "q": vectors[42], "k": 1}
    nearest.update(nprobes=4, refine_factor=256)
    assert ds.to_table(columns=["id"], nearest=nearest)["id"].to_pylist() == [42]


def _make_named_vector_indices_dataset(tmp_path: Path):
    # Query [2, 0, 0, 0]: id=0 ([1.9, 0.2, 0, 0]) is closest by L2;
    # id=1 ([10, 0, 0, 0]) is closest by Cosine (distance 0).
    vectors = [
        [1.9, 0.2, 0.0, 0.0],
        [10.0, 0.0, 0.0, 0.0],
        *[[0.5, float(i + 1), 0.0, 0.0] for i in range(14)],
    ]
    texts = ["hello" if i % 2 == 0 else "hello world" for i in range(16)]
    table = pa.table(
        {
            "id": pa.array(range(16), type=pa.int32()),
            "vector": pa.array(vectors, type=pa.list_(pa.float32(), 4)),
            "vector2": pa.array(vectors, type=pa.list_(pa.float32(), 4)),
            "text": pa.array(texts, type=pa.string()),
        }
    )
    ds = lance.write_dataset(table, tmp_path / "named_vec", max_rows_per_file=8)
    ds.create_index(
        "vector",
        index_type="IVF_FLAT",
        metric="l2",
        num_partitions=1,
        name="idx_l2_flat",
        replace=False,
    )
    ds.create_index(
        "vector",
        index_type="IVF_SQ",
        metric="l2",
        num_partitions=1,
        name="idx_l2_sq",
        replace=False,
    )
    ds.create_index(
        "vector",
        index_type="IVF_FLAT",
        metric="cosine",
        num_partitions=1,
        name="idx_cos_flat",
        replace=False,
    )
    ds.create_scalar_index("id", "BTREE", name="id_btree", replace=False)
    ds.create_scalar_index("text", "INVERTED", name="text_simple", replace=False)
    return ds


@pytest.mark.parametrize(
    "index_name,expected_top_id,expected_metric",
    [
        ("idx_l2_flat", 0, "L2"),
        ("idx_l2_sq", 0, "L2"),
        ("idx_cos_flat", 1, "Cosine"),
    ],
)
def test_vector_index_name_selection(
    tmp_path: Path, index_name: str, expected_top_id: int, expected_metric: str
):
    ds = _make_named_vector_indices_dataset(tmp_path)
    q = np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float32)

    scanner = ds.scanner(
        columns=["id"],
        nearest={
            "column": "vector",
            "q": q,
            "k": 3,
            "nprobes": 1,
            "index_name": index_name,
        },
    )
    plan = scanner.explain_plan(verbose=False)
    assert f"name={index_name}" in plan
    assert f"metric={expected_metric}" in plan
    assert scanner.to_table()["id"].to_pylist()[0] == expected_top_id

    builder_scanner = (
        ScannerBuilder(ds)
        .columns(["id"])
        .nearest("vector", q, k=3, nprobes=1, index_name=index_name)
        .to_scanner()
    )
    assert f"name={index_name}" in builder_scanner.explain_plan(verbose=False)
    assert builder_scanner.to_table()["id"].to_pylist()[0] == expected_top_id


def test_vector_index_name_coverage_and_fast_search(tmp_path: Path):
    ds = _make_named_vector_indices_dataset(tmp_path)
    ds.create_index(
        "vector",
        index_type="IVF_FLAT",
        metric="cosine",
        num_partitions=1,
        name="idx_cos_untrained",
        replace=False,
        train=False,
    )
    tail = pa.table(
        {
            "id": pa.array([100, 101], type=pa.int32()),
            "vector": pa.array(
                [[20.0, 0.0, 0.0, 0.0], [1.95, 0.05, 0.0, 0.0]],
                type=pa.list_(pa.float32(), 4),
            ),
            "vector2": pa.array(
                [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
                type=pa.list_(pa.float32(), 4),
            ),
            "text": pa.array(["hello", "hello world"], type=pa.string()),
        }
    )
    ds = lance.write_dataset(tail, ds.uri, mode="append")
    tail_frag = ds.get_fragments()[-1]
    q = np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float32)

    # Partial coverage merges unindexed tail unless fast_search=True.
    assert ds.to_table(
        columns=["id"],
        nearest={
            "column": "vector",
            "q": q,
            "k": 1,
            "nprobes": 1,
            "index_name": "idx_l2_flat",
        },
    )["id"].to_pylist() == [101]
    assert ds.to_table(
        columns=["id"],
        nearest={
            "column": "vector",
            "q": q,
            "k": 1,
            "nprobes": 1,
            "index_name": "idx_l2_flat",
        },
        fast_search=True,
    )["id"].to_pylist() == [0]

    # Disjoint fragment scope inherits the selected index's metric on flat KNN.
    assert ds.scanner(
        columns=["id"],
        fragments=[tail_frag],
        nearest={"column": "vector", "q": q, "k": 1, "index_name": "idx_cos_flat"},
    ).to_table()["id"].to_pylist() == [100]
    assert (
        ds.scanner(
            columns=["id"],
            fragments=[tail_frag],
            nearest={"column": "vector", "q": q, "k": 1, "index_name": "idx_cos_flat"},
            fast_search=True,
        )
        .to_table()
        .num_rows
        == 0
    )

    # Untrained index uses Cosine on flat KNN and returns empty under fast_search.
    untrained_ids = ds.to_table(
        columns=["id"],
        nearest={"column": "vector", "q": q, "k": 2, "index_name": "idx_cos_untrained"},
    )["id"].to_pylist()
    assert set(untrained_ids) == {1, 100}
    assert (
        ds.to_table(
            columns=["id"],
            nearest={
                "column": "vector",
                "q": q,
                "k": 2,
                "index_name": "idx_cos_untrained",
            },
            fast_search=True,
        ).num_rows
        == 0
    )


@pytest.mark.parametrize(
    "nearest_extra,expected_match",
    [
        ({"index_name": ""}, "empty"),
        ({"index_name": "missing_idx"}, "missing_idx"),
        ({"index_name": "id_btree"}, "not a vector index"),
        ({"index_name": "text_simple"}, "not a vector index"),
        ({"column": "vector2", "index_name": "idx_cos_flat"}, "idx_cos_flat"),
        ({"metric": "l2", "index_name": "idx_cos_flat"}, "Cosine"),
        ({"use_index": False, "index_name": "idx_cos_flat"}, "use_index=false"),
    ],
)
def test_vector_index_name_errors(
    tmp_path: Path, nearest_extra: dict, expected_match: str
):
    ds = _make_named_vector_indices_dataset(tmp_path)
    q = np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float32)
    nearest = {"column": "vector", "q": q, "k": 2, **nearest_extra}
    with pytest.raises(ValueError, match=expected_match):
        ds.to_table(nearest=nearest, limit=0)


def test_vector_index_name_with_index_segments(tmp_path: Path):
    ds = _make_named_vector_indices_dataset(tmp_path)
    by_name = {idx.name: idx.segments[0].uuid for idx in ds.describe_indices()}
    q = np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float32)

    ok_scanner = ds.scanner(
        columns=["id"],
        index_segments=[by_name["idx_l2_sq"]],
        nearest={"column": "vector", "q": q, "k": 2, "index_name": "idx_l2_sq"},
    )
    assert "name=idx_l2_sq" in ok_scanner.explain_plan(verbose=False)
    assert ok_scanner.to_table().num_rows == 2

    with pytest.raises(ValueError, match="idx_l2_flat"):
        ds.scanner(
            index_segments=[by_name["idx_l2_flat"]],
            nearest={"column": "vector", "q": q, "k": 2, "index_name": "idx_l2_sq"},
        ).to_table()


@pytest.mark.parametrize("prefilter", [True, False])
def test_vector_index_name_vector_filter(tmp_path: Path, prefilter: bool):
    ds = _make_named_vector_indices_dataset(tmp_path)
    q = np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float32)

    # Via VectorSearchQuery(..., index_name=...)
    res = ds.to_table(
        columns=["id"],
        full_text_query={
            "query": MatchQuery("hello", "text"),
            "index_name": "text_simple",
        },
        filter=VectorSearchQuery(
            "vector", q, k=2, nprobes=1, index_name="idx_cos_flat"
        ),
        prefilter=prefilter,
    )
    assert 1 in res["id"].to_pylist()

    # Via dict filter with search_filter + index_name
    res_dict = ds.to_table(
        columns=["id"],
        full_text_query=MatchQuery("hello", "text"),
        filter={
            "search_filter": VectorSearchQuery("vector", q, k=2, nprobes=1),
            "index_name": "idx_cos_flat",
        },
        prefilter=prefilter,
    )
    assert 1 in res_dict["id"].to_pylist()

    # Explicit None in dict must not drop the outer index_name argument.
    res_kw = (
        ScannerBuilder(ds)
        .columns(["id"])
        .full_text_search(MatchQuery("hello", "text"))
        .filter(
            {
                "search_filter": VectorSearchQuery("vector", q, k=2, nprobes=1),
                "index_name": None,
            },
            index_name="idx_cos_flat",
        )
        .prefilter(prefilter)
        .to_scanner()
        .to_table()
    )
    assert 1 in res_kw["id"].to_pylist()

    # Supplying index_name twice is rejected, including when dict carries None.
    with pytest.raises(ValueError, match="only once"):
        ScannerBuilder(ds).filter(
            VectorSearchQuery("vector", q, k=2, index_name="idx_cos_flat"),
            index_name="idx_l2_flat",
        )
    with pytest.raises(ValueError, match="only once"):
        ScannerBuilder(ds).filter(
            {
                "search_filter": VectorSearchQuery(
                    "vector", q, k=2, index_name="idx_cos_flat"
                ),
                "index_name": None,
            },
            index_name="idx_l2_flat",
        )
