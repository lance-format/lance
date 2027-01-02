# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import copy
import multiprocessing
import pickle
import shutil
import weakref
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace

import lance
import numpy as np
import psutil
import pyarrow as pa
import pytest
from lance._dataset.cache import CachedDataset
from lance.sampler import ShardedBatchSampler, ShardedFragmentSampler

torch = pytest.importorskip("torch")
from lance.torch.data import (  # noqa: E402
    LanceDataset,
    SafeLanceDataset,
    TensorDataset,
    _bf16_to_tensor,
    _to_tensor,
)


@pytest.mark.parametrize("columns", [None, ["b", "a"]])
def test_loader_schema_lookups(tmp_path, monkeypatch, columns):
    table = pa.table({"a": [1, 2], "b": [3, 4]}).replace_schema_metadata(
        {"version": "one"}
    )
    dataset = lance.write_dataset(table, tmp_path, max_rows_per_file=1)
    schema_getter = type(dataset).schema.fget
    lookups = 0
    name_exports = 0

    class TrackedSchema:
        def __init__(self, schema):
            self.schema = schema

        def __getattr__(self, attr):
            nonlocal name_exports
            if attr == "names":
                name_exports += 1
            return getattr(self.schema, attr)

    def get_schema(dataset):
        nonlocal lookups
        lookups += 1
        return TrackedSchema(schema_getter(dataset))

    with monkeypatch.context() as patch:
        patch.setattr(type(dataset), "schema", property(get_schema))
        loader = LanceDataset(dataset, batch_size=2, columns=columns, to_tensor_fn=None)
        assert lookups == 1
        expected = table.select(columns) if columns else table
        assert loader.schema.equals(expected.schema, check_metadata=True)
        assert lookups == 2
        # Enumerating the full projection once is enough to check its fields.
        assert name_exports <= 1
    assert pa.Table.from_batches(list(loader)).equals(expected)

    dataset.update_schema_metadata({"version": "two"})
    assert loader.schema.metadata[b"version"] == b"two"


@pytest.mark.parametrize("with_row_id", [False, True])
def test_empty_projection(tmp_path, with_row_id):
    table = pa.table(
        {"id": [1, 2, 3], "blob": lance.blob_array([b"a", b"b", b"c"])},
        metadata={b"source": b"test"},
    )
    ds = lance.write_dataset(table, tmp_path, max_rows_per_file=2)
    loader = LanceDataset(
        ds,
        batch_size=32,
        columns=[],
        with_row_id=with_row_id,
        to_tensor_fn=None,
        auto_detect_rank=False,
    )

    expected = ds.to_table(columns=[], with_row_id=with_row_id)
    actual = pa.Table.from_batches(list(loader))
    assert actual.shape == (3, int(with_row_id))
    assert actual.equals(expected, check_metadata=True)
    assert loader.schema.equals(
        pa.schema([], metadata=ds.schema.metadata), check_metadata=True
    )


@pytest.mark.parametrize("arange", [np.arange, torch.arange], ids=["numpy", "torch"])
def test_tensor_dataset_batches_one_dimensional_input(arange):
    dataset = TensorDataset(arange(5), batch_size=2)
    batches = torch.utils.data.DataLoader(dataset, batch_size=None)
    assert [batch.tolist() for batch in batches] == [[0, 1], [2, 3], [4]]


@pytest.mark.parametrize(
    "row_step,column_step",
    [(-1, 1), (1, -1), (1, 2)],
    ids=["reversed_rows", "reversed_columns", "positive_strides"],
)
@pytest.mark.parametrize("byteorder", ["=", "S"], ids=["native", "swapped"])
def test_tensor_dataset_numpy_strides(row_step, column_step, byteorder):
    dtype = np.dtype(np.int32).newbyteorder(byteorder)
    data = np.arange(20, dtype=dtype).reshape(5, 4)[::row_step, ::column_step]
    dataset = TensorDataset(data, batch_size=2)
    assert [batch.tolist() for batch in dataset] == [
        data[:2].tolist(),
        data[2:4].tolist(),
        data[4:].tolist(),
    ]
    assert dataset[0].dtype == torch.int32
    if data.dtype.isnative and row_step > 0 and column_step > 0:
        assert np.shares_memory(dataset[0].numpy(), data)


def test_sampled_full_scan_is_sharded_across_spawned_workers(tmp_path):
    ds = lance.write_dataset(
        pa.table({"id": range(24)}), tmp_path / "data.lance", max_rows_per_file=3
    )
    loader = torch.utils.data.DataLoader(
        LanceDataset(
            ds,
            batch_size=3,
            columns={"feature": "id * 10"},
            filter="id % 2 = 0",
            samples=24,
            cache=True,
            with_row_id=True,
        ),
        batch_size=None,
        multiprocessing_context="spawn",
        num_workers=2,
        persistent_workers=True,
        generator=torch.Generator().manual_seed(29),
    )
    for _ in range(2):
        actual = sorted(
            (value, row_id)
            for batch in loader
            for value, row_id in zip(
                batch["feature"].tolist(), batch["_rowid"].tolist()
            )
        )
        expected = ds.to_table(
            columns={"feature": "id * 10"}, filter="id % 2 = 0", with_row_id=True
        )
        assert actual == sorted(
            zip(
                expected["feature"].to_pylist(),
                expected["_rowid"].to_pylist(),
                strict=True,
            )
        )


def test_partial_sampling_rejects_spawned_workers(tmp_path):
    ds = lance.write_dataset(pa.table({"id": range(8)}), tmp_path / "data.lance")
    loader = torch.utils.data.DataLoader(
        LanceDataset(ds, batch_size=2, samples=4),
        batch_size=None,
        multiprocessing_context="spawn",
        num_workers=2,
    )
    with pytest.raises(ValueError, match="partial sampling.*multiple shards"):
        next(iter(loader))


@pytest.mark.parametrize("samples", [None, 0, 8, 20])
@pytest.mark.parametrize("granularity", ["batch", "fragment"])
def test_sampling_full_scan_preserves_rank_assignment(tmp_path, samples, granularity):
    ds = lance.write_dataset(
        pa.table({"id": range(8)}), tmp_path / "data.lance", max_rows_per_file=2
    )
    with pytest.warns(DeprecationWarning):
        loaders = [
            LanceDataset(
                ds,
                batch_size=2,
                rank=rank,
                world_size=2,
                samples=samples,
                shard_granularity=granularity,
            )
            for rank in range(2)
        ]
    assert [
        [row for batch in loader for row in batch.tolist()] for loader in loaders
    ] == [
        [0, 1, 4, 5],
        [2, 3, 6, 7],
    ]


def test_sampling_full_scan_pins_the_count_and_reads(tmp_path, monkeypatch):
    uri = tmp_path / "data.lance"
    ds = lance.write_dataset(pa.table({"id": [1, 2, 3]}), uri, max_rows_per_file=1)
    lance.write_dataset(pa.table({"id": [4, 5]}), uri, mode="append")
    original_count_rows = type(ds).count_rows

    def count_rows_then_checkout_latest(snapshot, *args, **kwargs):
        count = original_count_rows(snapshot, *args, **kwargs)
        ds.checkout_latest()
        return count

    monkeypatch.setattr(type(ds), "count_rows", count_rows_then_checkout_latest)
    with pytest.warns(DeprecationWarning):
        loader = LanceDataset(ds, batch_size=2, rank=0, world_size=2, samples=3)
    assert [row for batch in loader for row in batch.tolist()] == [1, 3]
    assert ds.count_rows() == 5


def test_sampling_cannot_bypass_a_custom_sampler(tmp_path):
    ds = lance.write_dataset(pa.table({"id": range(8)}), tmp_path / "data.lance")

    def even_rows(dataset, **kwargs):
        return dataset.to_batches(columns=kwargs["columns"], filter="id % 2 = 0")

    loader = LanceDataset(ds, batch_size=2, sampler=even_rows)
    assert [row for batch in loader for row in batch.tolist()] == [0, 2, 4, 6]
    loader.samples = 6
    with pytest.raises(ValueError, match="samples.*sampler"):
        next(iter(loader))


@pytest.mark.parametrize("auto_detect_rank, rank", [(False, None), (True, 0)])
def test_sampling_requires_automatic_sharding_with_workers(
    tmp_path, monkeypatch, auto_detect_rank, rank
):
    ds = lance.write_dataset(pa.table({"id": range(8)}), tmp_path / "data.lance")
    loader = LanceDataset(
        ds, batch_size=2, samples=8, auto_detect_rank=auto_detect_rank, rank=rank
    )
    monkeypatch.setattr(
        torch.utils.data,
        "get_worker_info",
        lambda: SimpleNamespace(id=0, num_workers=2),
    )
    with pytest.raises(ValueError, match="multiple DataLoader workers requires"):
        next(iter(loader))


def test_sampled_full_scan_rejects_saved_scan_scope_across_shards(tmp_path):
    lance.write_dataset(pa.table({"id": range(8)}), tmp_path / "data.lance")
    scoped = lance.dataset(tmp_path / "data.lance", default_scan_options={"limit": 2})
    with pytest.warns(DeprecationWarning):
        loader = LanceDataset(scoped, batch_size=2, rank=0, world_size=2, samples=8)
    with pytest.raises(ValueError, match="multiple shards requires an unscoped"):
        next(iter(loader))


def test_single_worker_sampling_still_uses_the_sample_budget(tmp_path):
    ds = lance.write_dataset(pa.table({"id": range(20)}), tmp_path / "data.lance")
    loader = LanceDataset(ds, batch_size=2, samples=6)
    state = np.random.get_state()
    try:

        def sample_rows():
            np.random.seed(29)
            return [row for batch in loader for row in batch.tolist()]

        first = sample_rows()
        assert len(set(first)) == 6
        assert first == sample_rows()
    finally:
        np.random.set_state(state)


def test_iter_over_dataset_fixed_shape_tensor(tmp_path):
    data = np.random.random((10240, 32)).astype("f")

    tensor_array = pa.FixedShapeTensorArray.from_numpy_ndarray(data)
    ids = pa.array(range(0, 10240), type=pa.int32())
    tbl = pa.Table.from_arrays([ids, tensor_array], ["ids", "vec"])

    lance.write_dataset(tbl, tmp_path / "data.lance")

    iter_over_dataset(tmp_path)


@pytest.mark.parametrize("permutation", [None, [1, 0]], ids=["row_major", "permuted"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_to_tensor_keeps_fixed_shape_tensor_dimensions(tmp_path, permutation, dtype):
    float_storage = pa.FixedSizeListArray.from_arrays(
        pa.array(np.arange(4 * 6, dtype=np.float32)), 6
    )
    expected = pa.ExtensionArray.from_storage(
        pa.fixed_shape_tensor(pa.float32(), [2, 3], permutation=permutation),
        float_storage,
    ).to_numpy_ndarray()
    if dtype == "bfloat16":
        from lance.arrow import BFloat16Type, bfloat16_array

        value_type = BFloat16Type()
        storage = pa.FixedSizeListArray.from_arrays(
            bfloat16_array([float(i) for i in range(4 * 6)]), 6
        )
    else:
        value_type = pa.float32()
        storage = float_storage
    tensor_type = pa.fixed_shape_tensor(value_type, [2, 3], permutation=permutation)
    tensors = pa.ExtensionArray.from_storage(tensor_type, storage)
    meta = pa.StructArray.from_arrays([tensors], names=["t"])
    ds = lance.write_dataset(
        pa.table({"t": tensors, "meta": meta}), tmp_path / "data.lance"
    )

    for col in ("t", "meta.t"):
        batch = next(iter(LanceDataset(ds, batch_size=4, columns=[col])))
        assert batch.dtype == getattr(torch, dtype)
        assert batch.shape == expected.shape
        assert batch.tolist() == expected.tolist()


def test_iter_over_dataset_fixed_size_lists(tmp_path):
    # 10240 of 32-d vectors.
    data = np.random.random(10240 * 32).astype("f")

    fsl = pa.FixedSizeListArray.from_arrays(data, 32)
    ids = pa.array(range(0, 10240), type=pa.int32())
    tbl = pa.Table.from_arrays([ids, fsl], ["ids", "vec"])

    lance.write_dataset(tbl, tmp_path / "data.lance", max_rows_per_group=32)

    iter_over_dataset(tmp_path)


@pytest.mark.parametrize("storage_version", ["2.1", "2.2"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("shaped_tensor", [False, True], ids=["list", "tensor"])
def test_iter_masks_null_vector_rows_and_elements(
    tmp_path, storage_version, dtype, shaped_tensor
):
    if dtype == "bfloat16":
        from lance.arrow import BFloat16Type, bfloat16_array

        value_type = BFloat16Type()
        values = bfloat16_array([99, 99, 73, 911, 3, None, 0, 0])
    else:
        value_type = pa.float32()
        values = pa.array([99, 99, 73, 911, 3, None, 0, 0], type=pa.float32())
    # Arrow permits non-null child values underneath a null vector.
    vectors = pa.FixedSizeListArray.from_arrays(
        values, 2, mask=pa.array([False, True, False, False])
    )
    if shaped_tensor:
        vectors = pa.ExtensionArray.from_storage(
            pa.fixed_shape_tensor(value_type, [1, 2]), vectors
        )
    ds = lance.write_dataset(
        pa.table({"id": range(4), "vec": vectors}),
        tmp_path,
        data_storage_version=storage_version,
        max_rows_per_file=2,
    )
    options = dict(batch_size=2, filter="id > 0", with_row_id=True)
    raw = pa.Table.from_batches(list(LanceDataset(ds, to_tensor_fn=None, **options)))
    assert raw["vec"].is_null().to_pylist() == [True, False, False]
    row = raw["vec"][1].value if shaped_tensor else raw["vec"][1]
    assert not row.values[1].is_valid
    batches = list(LanceDataset(ds, **options))
    assert torch.cat([b["id"] for b in batches]).tolist() == [1, 2, 3]
    assert (
        torch.cat([b["_rowid"] for b in batches]).tolist() == raw["_rowid"].to_pylist()
    )
    actual = torch.cat([b["vec"] for b in batches])
    assert actual.dtype == getattr(torch, dtype)
    expected = torch.tensor(
        [[torch.nan, torch.nan], [3, torch.nan], [0, 0]], dtype=actual.dtype
    )
    if shaped_tensor:
        expected = expected.reshape(3, 1, 2)
    torch.testing.assert_close(actual, expected, equal_nan=True)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_iter_masks_null_permuted_tensor_at_array_offset(tmp_path, dtype):
    if dtype == "bfloat16":
        from lance.arrow import BFloat16Type, bfloat16_array

        value_type = BFloat16Type()
        values = bfloat16_array([float(i) for i in range(4 * 6)])
    else:
        value_type = pa.float32()
        values = pa.array(np.arange(4 * 6, dtype=np.float32))
    tensor_type = pa.fixed_shape_tensor(value_type, [2, 3], permutation=[1, 0])
    storage = pa.FixedSizeListArray.from_arrays(
        values,
        6,
        mask=pa.array([False, True, False, False]),
    )
    tensors = pa.ExtensionArray.from_storage(tensor_type, storage)
    batch = pa.record_batch({"id": range(4), "vec": tensors})
    ds = lance.write_dataset(batch, tmp_path)

    # Force a nonzero offset into the converter: the first full batch is
    # emitted as-is when the next batch would exceed the batch-size target.
    def sampler(dataset, **kwargs):
        yield batch.slice(1, 2)
        yield batch.slice(3, 1)

    first, second = list(LanceDataset(ds, batch_size=2, sampler=sampler))
    assert first["id"].tolist() == [1, 2]
    assert first["vec"].dtype == getattr(torch, dtype)
    assert first["vec"].shape == (2, 3, 2)
    assert torch.isnan(first["vec"][0]).all()
    assert first["vec"][1].tolist() == [[12, 15], [13, 16], [14, 17]]
    assert second["id"].tolist() == [3]
    assert second["vec"][0].tolist() == [[18, 21], [19, 22], [20, 23]]
    assert [float(x) for x in storage.values.slice(6, 6).to_pylist()] == [
        6,
        7,
        8,
        9,
        10,
        11,
    ]


@pytest.mark.parametrize("shaped_tensor", [False, True], ids=["list", "tensor"])
def test_iter_rejects_null_integer_vector_rows(tmp_path, shaped_tensor):
    large = 2**54 + 1  # Must not silently promote valid integers to floats.
    vectors = pa.FixedSizeListArray.from_arrays(
        pa.array([large, 2, 73, 911], type=pa.int64()),
        2,
        mask=pa.array([False, True]),
    )
    if shaped_tensor:
        vectors = pa.ExtensionArray.from_storage(
            pa.fixed_shape_tensor(pa.int64(), [1, 2]), vectors
        )
    ds = lance.write_dataset(pa.table({"id": [0, 1], "vec": vectors}), tmp_path)
    with pytest.raises(ValueError, match="null rows in integer vectors.*to_tensor_fn"):
        next(iter(LanceDataset(ds, batch_size=2)))

    valid = next(iter(LanceDataset(ds, batch_size=2, filter="id = 0")))["vec"]
    assert valid.dtype == torch.int64
    assert valid.flatten().tolist() == [large, 2]
    raw = list(LanceDataset(ds, batch_size=2, to_tensor_fn=None))
    assert raw[0]["vec"][1].as_py() is None


@pytest.mark.parametrize("layout", ["scalar", "list", "tensor"])
@pytest.mark.parametrize(
    "dtype,value,exact",
    [
        (pa.int64(), 2**53 + 1, False),
        (pa.int64(), -(2**53 + 1), False),
        (pa.int64(), 2**63 - 1, False),
        (pa.uint64(), 2**64 - 1, False),
        (pa.int64(), 2**54, True),
        (pa.int64(), -(2**63), True),
        (pa.uint64(), 2**63, True),
        (pa.int64(), 2**63 - 1024, True),
        (pa.uint64(), 2**64 - 2048, True),
        (pa.int64(), 42, True),
        (pa.int32(), 2**31 - 1, True),
        (pa.uint32(), 2**32 - 1, True),
    ],
)
def test_iter_nullable_integer_precision(tmp_path, layout, dtype, value, exact):
    values = pa.array([value, None, 0, 2], type=dtype)
    arr = values
    if layout != "scalar":
        arr = pa.FixedSizeListArray.from_arrays(values, 2)
        if layout == "tensor":
            arr = pa.ExtensionArray.from_storage(
                pa.fixed_shape_tensor(dtype, [1, 2]), arr
            )
    ds = lance.write_dataset(pa.table({"feature": arr}), tmp_path)
    raw = next(iter(LanceDataset(ds, batch_size=4, to_tensor_fn=None)))
    assert raw["feature"].equals(arr)
    loader = LanceDataset(ds, batch_size=4)
    if exact:
        actual = next(iter(loader)).flatten()
        assert actual.dtype == torch.float64
        assert int(actual[0].item()) == value
        assert torch.isnan(actual[1])
        assert actual[2:].tolist() == [0, 2]
    else:
        with pytest.raises(ValueError, match="integer.*precision.*to_tensor_fn"):
            next(iter(loader))


@pytest.mark.parametrize("dtype", [pa.int64(), pa.uint64()])
def test_iter_nullable_integer_precision_inside_exact_bounds(tmp_path, dtype):
    values = pa.array([2**54, 2**54 + 1, 2**55, None], type=dtype)
    ds = lance.write_dataset(pa.table({"feature": values}), tmp_path)
    with pytest.raises(ValueError, match="integer.*precision.*to_tensor_fn"):
        next(iter(LanceDataset(ds, batch_size=4)))


@pytest.mark.parametrize("shaped_tensor", [False, True], ids=["list", "tensor"])
def test_iter_nullable_integer_precision_respects_slice(tmp_path, shaped_tensor):
    values = pa.array([2**53 + 1, None, 2**54, None, 2**53 + 1, None])
    vectors = pa.FixedSizeListArray.from_arrays(values, 2)
    if shaped_tensor:
        vectors = pa.ExtensionArray.from_storage(
            pa.fixed_shape_tensor(pa.int64(), [1, 2]), vectors
        )
    batch = pa.record_batch({"feature": vectors})
    ds = lance.write_dataset(batch, tmp_path)

    def sampler(dataset, **kwargs):
        yield batch.slice(1, 1)
        yield batch.slice(2, 1)

    it = iter(LanceDataset(ds, batch_size=1, sampler=sampler))
    first = next(it).flatten()
    assert int(first[0].item()) == 2**54
    assert torch.isnan(first[1])
    with pytest.raises(ValueError, match="integer.*precision.*to_tensor_fn"):
        next(it)


@pytest.mark.parametrize("layout", ["scalar", "list"])
def test_iter_integer_precision_without_nulls_and_all_nulls(tmp_path, layout):
    value = 2**53 + 1
    values = pa.array([value, value + 2, None, None], type=pa.int64())
    batch_size = 2
    arr = values
    if layout == "list":
        arr = pa.FixedSizeListArray.from_arrays(values, 2)
        batch_size = 1
    ds = lance.write_dataset(
        pa.table({"feature": arr}), tmp_path, max_rows_per_file=batch_size
    )
    first, second = list(LanceDataset(ds, batch_size=batch_size))
    assert first.dtype == torch.int64
    assert first.flatten().tolist() == [value, value + 2]
    assert second.dtype == torch.float64
    assert torch.isnan(second).all()


def iter_over_dataset(tmp_path):
    ds = lance.dataset(tmp_path / "data.lance")

    # test when sample size is smaller than max_takes
    torch_ds_small = LanceDataset(
        ds, batch_size=256, samples=1024, columns=["ids", "vec"], cache=True
    )

    total_rows = 0
    for batch in torch_ds_small:
        assert set(batch.keys()) == {"ids", "vec"}
        # row groups of 32 can be batched into 256 exactly.
        assert batch["vec"].shape[0] == 256
        total_rows += batch["vec"].shape[0]
        assert batch["ids"].dtype == torch.int32
        assert batch["vec"].shape[1] == 32
    assert total_rows == 1024

    # test when sample size is greater than max_takes
    torch_ds = LanceDataset(
        ds,
        batch_size=256,
        samples=4096,
        columns=["ids", "vec"],
        cache=True,
        batch_readahead=2,
    )

    total_rows = 0
    for batch in torch_ds:
        assert set(batch.keys()) == {"ids", "vec"}
        # row groups of 32 can be batched into 256 exactly.
        assert batch["vec"].shape[0] == 256
        total_rows += batch["vec"].shape[0]
        assert batch["ids"].dtype == torch.int32
        assert batch["vec"].shape[1] == 32
    assert total_rows == 4096

    shutil.rmtree(tmp_path / "data.lance")

    total_rows = 0
    # it should read from cache this time.
    for batch in torch_ds_small:
        assert set(batch.keys()) == {"ids", "vec"}
        assert batch["ids"].dtype == torch.int32
        total_rows += batch["vec"].shape[0]
        assert batch["vec"].shape[1] == 32
    assert total_rows == 1024

    total_rows = 0
    # it should read from cache this time.
    for batch in torch_ds:
        assert set(batch.keys()) == {"ids", "vec"}
        assert batch["ids"].dtype == torch.int32
        total_rows += batch["vec"].shape[0]
        assert batch["vec"].shape[1] == 32
    assert total_rows == 4096


@pytest.mark.parametrize("cache_location", ["temporary", "directory"])
def test_interrupted_cache_fill_restarts(tmp_path, cache_location, monkeypatch):
    source = tmp_path / "source.lance"
    lance.write_dataset(pa.table({"id": range(20)}), source, max_rows_per_file=5)
    cache_base = tmp_path / "cache"
    cache_base.mkdir()
    cache = True if cache_location == "temporary" else str(cache_base)
    cleanup = TemporaryDirectory.cleanup
    new_stream = pa.ipc.new_stream
    retained_writers = []

    def windows_cleanup(directory):
        opened = {Path(file.path).resolve() for file in psutil.Process().open_files()}
        if (Path(directory.name) / "cache.arrow").resolve() in opened:
            raise PermissionError("emulated Windows open-file deletion denial")
        cleanup(directory)

    def retain_writer(sink, schema):
        writer = new_stream(sink, schema)
        retained_writers.append((writer, sink))
        return writer

    monkeypatch.setattr(TemporaryDirectory, "cleanup", windows_cleanup)
    # Retain both objects so garbage collection cannot hide an open sink.
    monkeypatch.setattr(pa.ipc, "new_stream", retain_writer)
    dataset = LanceDataset(str(source), batch_size=1, cache=cache)
    try:
        batches = iter(dataset)
        assert next(batches).item() == 0
        partial = weakref.ref(dataset.cached_ds)
        partial_path = Path(dataset.cached_ds.cache_dir.name)
        batches.close()
        assert not dataset.cached_ds.finished_origin_stream
        assert dataset.cached_ds.cache_dir is None
        assert not partial_path.exists()
        assert retained_writers[0][1].closed

        assert [batch.item() for batch in dataset] == list(range(20))
        assert partial() is None
        completed = dataset.cached_ds
        assert completed.finished_origin_stream
        shutil.rmtree(source)
        batches = iter(dataset)
        assert next(batches).item() == 0
        batches.close()
        assert dataset.cached_ds is completed
        assert all(sink.closed for _, sink in retained_writers)
        assert [batch.item() for batch in dataset] == list(range(20))
        assert dataset.cached_ds is completed
    finally:
        if dataset.cached_ds is not None:
            dataset.cached_ds.close()
    assert list(cache_base.iterdir()) == []


def test_coalesce_projected_batches_across_fragments(tmp_path):
    schema = pa.schema(
        [
            pa.field("id", pa.int64()),
            pa.field("score", pa.int32(), metadata={"unit": "points"}),
        ],
        metadata={"source": "scores"},
    )
    table = pa.Table.from_pydict(
        {"id": range(6), "score": [5, None, 3, 2, None, 1]}, schema=schema
    )
    ds = lance.write_dataset(table, tmp_path, max_rows_per_file=2)
    columns = ["score", "id"]
    loader = LanceDataset(ds, batch_size=4, columns=columns, to_tensor_fn=None)

    batches = list(loader)
    assert [batch.num_rows for batch in batches] == [4, 2]
    assert pa.Table.from_batches(batches).equals(
        table.select(columns), check_metadata=True
    )


def test_empty_cache_replays():
    class EmptyStream:
        def __init__(self):
            self.iterations = 0

        def __iter__(self):
            self.iterations += 1
            return iter(())

    stream = EmptyStream()
    with CachedDataset(stream) as dataset:
        assert list(dataset) == []
        assert dataset.finished_origin_stream
        assert list(dataset) == []
    assert stream.iterations == 1


def test_cache_with_empty_result(tmp_path):
    lance.write_dataset(pa.table({"x": range(8)}), tmp_path / "data.lance")
    torch_ds = LanceDataset(
        tmp_path / "data.lance", batch_size=4, filter="x > 100", cache=True
    )
    assert list(torch_ds) == []
    # A second pass is also empty.
    assert list(torch_ds) == []


def test_iter_filter(tmp_path):
    arr = pa.array(range(1000))
    tbl = pa.Table.from_arrays([arr], ["ids"])

    ds = lance.write_dataset(tbl, tmp_path / "data.lance", max_rows_per_group=32)

    def check(dataset):
        total_rows = 0
        for batch in dataset:
            assert torch.where(batch >= 300, True, False).all()
            total_rows += batch.size(dim=0)
            assert batch.dtype == torch.int64
        assert total_rows == 700

    # No shard_grandularity
    check(
        LanceDataset(
            ds,
            batch_size=10,
            filter="ids >= 300",
            columns=["ids"],
        )
    )

    # shard_grandularity fragment ok
    check(
        LanceDataset(
            ds,
            batch_size=10,
            filter="ids >= 300",
            columns=["ids"],
            sampler=ShardedFragmentSampler(0, 1),
        )
    )

    # sampling with filter
    with pytest.raises(NotImplementedError):
        check(
            LanceDataset(
                ds,
                batch_size=10,
                filter="ids >= 300",
                samples=100,
                columns=["ids"],
            )
        )


@pytest.mark.parametrize("shard_granularity", ["bogus", "Batch"])
def test_invalid_shard_granularity(tmp_path: Path, shard_granularity):
    ds = lance.write_dataset(pa.table({"ids": range(100)}), tmp_path / "data.lance")
    dataset = LanceDataset(ds, batch_size=10, shard_granularity=shard_granularity)
    with pytest.raises(
        ValueError, match=f"Invalid shard_granularity: {shard_granularity}"
    ):
        next(iter(dataset))


def test_sample_fragments(tmp_path: Path):
    arr = pa.array(range(2000))
    tbl = pa.Table.from_arrays([arr], ["ids"])

    # Write 20 files
    lance.write_dataset(tbl, tmp_path, max_rows_per_file=100)

    ds = LanceDataset(
        tmp_path,
        batch_size=25,
        columns=["ids"],
        with_row_id=True,
        sampler=ShardedFragmentSampler(rank=1, world_size=2),
    )

    all_ids = list(chain.from_iterable([batch["ids"].cpu().numpy() for batch in ds]))
    assert all_ids == [i for i in range(2000) if i // 100 % 2 == 1]


def test_sample_batches(tmp_path: Path):
    arr = pa.array(range(2000))
    tbl = pa.Table.from_arrays([arr], ["ids"])

    # Write 20 files
    lance.write_dataset(tbl, tmp_path, max_rows_per_file=100)

    ds = LanceDataset(
        tmp_path,
        batch_size=25,
        columns=["ids"],
        with_row_id=True,
        sampler=ShardedBatchSampler(rank=1, world_size=2),
    )

    batches = list(ds)
    all_ids = list(
        chain.from_iterable([batch["ids"].cpu().numpy() for batch in batches])
    )
    assert all_ids == [i for i in range(2000) if i // 25 % 2 == 1]
    # 100 rows per fragment, so row ID (fragment << 32) + offset.
    row_ids = chain.from_iterable([batch["_rowid"].tolist() for batch in batches])
    assert list(row_ids) == [((i // 100) << 32) + i % 100 for i in all_ids]


@pytest.mark.parametrize("granularity", [None, "batch"])
def test_worker_sharding_includes_distributed_rank(tmp_path, monkeypatch, granularity):
    lance.write_dataset(pa.table({"id": range(8)}), tmp_path, max_rows_per_file=4)
    dataset = LanceDataset(tmp_path, batch_size=4, shard_granularity=granularity)

    # Spawn serializes the dataset in the training process. Only the worker
    # knows its worker ID, and it has no distributed process group of its own.
    with monkeypatch.context() as parent:
        parent.setattr(torch.distributed, "is_initialized", lambda: True)
        parent.setattr(torch.distributed, "get_rank", lambda: 1)
        parent.setattr(torch.distributed, "get_world_size", lambda: 2)
        payload = pickle.dumps(dataset)

    restored = pickle.loads(payload)
    assert torch.cat(list(restored)).tolist() == list(range(8))
    local = pickle.loads(pickle.dumps(restored))
    worker = SimpleNamespace(id=0, num_workers=2)
    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: worker)
    assert torch.cat(list(local)).tolist() == [0, 1, 2, 3]
    # With only two fragments, each rank must still receive one.
    for ds in (restored, copy.copy(restored), copy.deepcopy(restored)):
        assert torch.cat(list(ds)).tolist() == [4, 5, 6, 7]
    worker.id = 1
    assert list(restored) == []


@pytest.mark.parametrize("sampler_cls", [ShardedFragmentSampler, ShardedBatchSampler])
@pytest.mark.parametrize(
    "start_method, sharing_strategy",
    [
        ("spawn", None),
        # A parent on file_system must still reach a worker that starts on its
        # own default strategy (file_descriptor on Linux). forkserver is the
        # Linux default from Python 3.14. fork is left out: forking an
        # initialized lance runtime is unsupported.
        pytest.param(
            "forkserver",
            "file_system",
            marks=pytest.mark.skipif(
                "forkserver" not in multiprocessing.get_all_start_methods(),
                reason="forkserver is not available",
            ),
        ),
    ],
    ids=["spawn", "forkserver-file_system"],
)
def test_set_epoch_reaches_persistent_workers(
    tmp_path: Path, request, sampler_cls, start_method, sharing_strategy
):
    if sharing_strategy is not None:
        previous = torch.multiprocessing.get_sharing_strategy()
        torch.multiprocessing.set_sharing_strategy(sharing_strategy)
        request.addfinalizer(
            lambda: torch.multiprocessing.set_sharing_strategy(previous)
        )
    lance.write_dataset(pa.table({"ids": range(400)}), tmp_path, max_rows_per_file=50)
    # Non-consecutive epochs: workers must see the value set_epoch stored,
    # not a count of how many epochs they have run.
    epochs = [0, 1, 5]

    def epoch_orders(loader, sampler):
        orders = []
        for epoch in epochs:
            sampler.set_epoch(epoch)
            orders.append([i for batch in loader for i in batch.tolist()])
        return orders

    def make(assign_after_init, **loader_kwargs):
        sampler = sampler_cls(rank=0, world_size=1, randomize=True, seed=42)
        if assign_after_init:
            dataset = LanceDataset(tmp_path, batch_size=25, columns=["ids"])
            dataset.sampler = sampler
        else:
            dataset = LanceDataset(
                tmp_path, batch_size=25, columns=["ids"], sampler=sampler
            )
        loader = torch.utils.data.DataLoader(dataset, batch_size=None, **loader_kwargs)
        return loader, sampler

    expected = epoch_orders(*make(False, num_workers=0))
    assert len({tuple(order) for order in expected}) == len(epochs)

    # Assign the sampler after construction so the persistent run also pins
    # that later assignments go through the sharing property setter.
    persistent = epoch_orders(
        *make(
            True,
            num_workers=1,
            persistent_workers=True,
            multiprocessing_context=start_method,
        )
    )
    assert persistent == expected


@pytest.mark.parametrize("sampler_cls", [ShardedFragmentSampler, ShardedBatchSampler])
@pytest.mark.parametrize(
    "context",
    [lambda: torch.device("meta"), torch.inference_mode],
    ids=["meta", "inference"],
)
def test_set_epoch_ignores_torch_construction_context(
    tmp_path: Path, sampler_cls, context
):
    lance.write_dataset(pa.table({"ids": range(10)}), tmp_path)
    sampler = sampler_cls(rank=0, world_size=1, randomize=True)
    sampler.set_epoch(2)
    # Sharing under a default device or inference mode must still give a CPU
    # tensor set_epoch can update, and the epoch already set must survive.
    with context():
        LanceDataset(tmp_path, batch_size=5, sampler=sampler)
    # spawn and forkserver workers would get shared storage from torch's pickler
    # anyway; fork workers only see the epoch because it is shared up front.
    assert sampler._epoch_value.is_shared()
    assert sampler._epoch == 2
    sampler.set_epoch(3)
    assert sampler._epoch == 3
    # Subclasses that assign _epoch directly must update the shared storage too.
    sampler._epoch = 4
    assert sampler._epoch == 4
    assert isinstance(sampler._epoch_value, torch.Tensor)

    # A deep copy holds an unshared tensor; LanceDataset must share it again.
    clone = copy.deepcopy(sampler)
    assert not clone._epoch_value.is_shared()
    dataset = LanceDataset(tmp_path, batch_size=5, sampler=clone)
    assert clone._epoch_value.is_shared()

    # Copying the dataset itself bypasses the sampler setter.
    for copied in (copy.deepcopy(dataset), pickle.loads(pickle.dumps(dataset))):
        assert copied.sampler is not clone
        assert copied.sampler._epoch_value.is_shared()
        assert copied.sampler._epoch == 4
        copied.sampler.set_epoch(5)
        assert copied.sampler._epoch == 5
        assert clone._epoch == 4

    # A copy made inside inference mode must not leave an inference tensor that
    # set_epoch cannot update outside it.
    with torch.inference_mode():
        copied = copy.deepcopy(dataset)
        sampler_copy = copy.deepcopy(sampler)
    copied.sampler.set_epoch(5)
    assert copied.sampler._epoch == 5
    # A sampler copied on its own never passes through LanceDataset.
    sampler_copy.set_epoch(6)
    assert sampler_copy._epoch == 6
    # set_epoch inside inference mode still writes the shared storage.
    with torch.inference_mode():
        sampler.set_epoch(7)
    assert sampler._epoch_value.is_shared()
    sampler.set_epoch(8)
    assert sampler._epoch == 8


def test_set_epoch_keeps_storage_received_from_another_process(
    tmp_path: Path, monkeypatch
):
    # A spawn or forkserver worker unpickles the dataset with the epoch already
    # in shared memory. Sharing it again under a different strategy would move
    # it off the parent's storage. test_set_epoch_reaches_persistent_workers
    # covers this end to end where the strategies differ (Linux); this checks
    # it on platforms with a single strategy too.
    lance.write_dataset(pa.table({"ids": range(10)}), tmp_path)
    sampler = ShardedBatchSampler(rank=0, world_size=1, randomize=True)
    dataset = LanceDataset(tmp_path, batch_size=5, sampler=sampler)
    storage = sampler._epoch_value.data_ptr()
    current = torch.multiprocessing.get_sharing_strategy()
    other = "file_descriptor" if current == "file_system" else "file_system"
    monkeypatch.setattr(torch.multiprocessing, "get_sharing_strategy", lambda: other)
    dataset.sampler = sampler
    assert sampler._epoch_value.data_ptr() == storage


def test_set_epoch_rejects_meta_epoch(tmp_path: Path):
    lance.write_dataset(pa.table({"ids": range(10)}), tmp_path)
    sampler = ShardedBatchSampler(rank=0, world_size=1, randomize=True)
    sampler._epoch_value = torch.empty((), dtype=torch.int64, device="meta")
    with pytest.raises(ValueError, match="meta device"):
        LanceDataset(tmp_path, batch_size=5, sampler=sampler)


_ACCELERATORS = [
    device
    for device, available in (
        ("cuda", torch.cuda.is_available()),
        ("mps", torch.backends.mps.is_available()),
    )
    if available
]


@pytest.mark.skipif(not _ACCELERATORS, reason="needs a CUDA or MPS device")
def test_set_epoch_moves_epoch_loaded_onto_an_accelerator(tmp_path: Path):
    # torch.load(..., map_location="cuda") puts the epoch tensor on the GPU,
    # where share_memory_() does nothing.
    lance.write_dataset(pa.table({"ids": range(10)}), tmp_path)
    sampler = ShardedBatchSampler(rank=0, world_size=1, randomize=True)
    sampler._epoch_value = torch.tensor(3, device=_ACCELERATORS[0])
    LanceDataset(tmp_path, batch_size=5, sampler=sampler)
    assert sampler._epoch_value.device.type == "cpu"
    assert sampler._epoch_value.is_shared()
    assert sampler._epoch == 3


def test_set_epoch_survives_copies_of_subclasses_with_slots(tmp_path: Path):
    # With __slots__ the pickled state is a (__dict__, slots) tuple.
    class SlottedSampler(ShardedBatchSampler):
        __slots__ = ("extra",)

    class SlottedDataset(LanceDataset):
        __slots__ = ("extra",)

    lance.write_dataset(pa.table({"ids": range(10)}), tmp_path)
    sampler = SlottedSampler(rank=0, world_size=1, randomize=True)
    sampler.extra = 1
    dataset = SlottedDataset(tmp_path, batch_size=5, sampler=sampler)
    dataset.extra = 2
    sampler.set_epoch(3)
    for copied in (copy.copy(dataset), copy.deepcopy(dataset)):
        assert copied.extra == 2
        assert copied.sampler.extra == 1
        assert copied.sampler._epoch == 3
        assert copied.sampler._epoch_value.is_shared()


def test_copy_dataset_subclass_without_sampler():
    # A subclass that never runs LanceDataset.__init__ has no sampler to share.
    class BareDataset(LanceDataset):
        def __init__(self, n):
            self.n = n

    for copied in (copy.copy(BareDataset(4)), copy.deepcopy(BareDataset(4))):
        assert copied.n == 4


def test_set_epoch_reads_datasets_pickled_by_earlier_releases(tmp_path: Path):
    # Earlier releases stored LanceDataset.sampler as "sampler" and the sampler's
    # epoch as "_epoch"; both names are now shadowed by properties.
    lance.write_dataset(pa.table({"ids": range(10)}), tmp_path)
    sampler = ShardedFragmentSampler(rank=0, world_size=1, randomize=True)
    dataset = LanceDataset(tmp_path, batch_size=5, sampler=sampler)
    sampler_state = dict(vars(sampler))
    del sampler_state["_epoch_value"]
    sampler_state["_epoch"] = 3
    legacy_sampler = ShardedFragmentSampler.__new__(ShardedFragmentSampler)
    legacy_sampler.__setstate__(sampler_state)
    assert legacy_sampler._epoch == 3
    # Earlier releases also accepted float epochs.
    float_sampler = ShardedFragmentSampler.__new__(ShardedFragmentSampler)
    float_sampler.__setstate__({**sampler_state, "_epoch": 2.0})
    assert float_sampler._epoch == 2

    state = dict(vars(dataset))
    del state["_sampler"]
    state["sampler"] = legacy_sampler
    restored = LanceDataset.__new__(LanceDataset)
    restored.__setstate__(state)
    assert restored.sampler is legacy_sampler
    assert legacy_sampler._epoch == 3
    assert legacy_sampler._epoch_value.is_shared()


def test_set_epoch_normalizes_integer_epochs(tmp_path: Path):
    lance.write_dataset(pa.table({"ids": range(10)}), tmp_path)
    sampler = ShardedBatchSampler(rank=0, world_size=1, randomize=True)
    caller_epoch = torch.tensor(1)
    sampler.set_epoch(caller_epoch)
    sampler.set_epoch(np.int64(2))
    # The caller's tensor is not adopted as the epoch storage.
    assert caller_epoch.item() == 1

    LanceDataset(tmp_path, batch_size=5, sampler=sampler)
    assert sampler._epoch_value.is_shared()
    sampler.set_epoch(np.int64(3))
    assert sampler._epoch == 3

    # Earlier releases accepted float epochs; integral ones are still accepted.
    sampler.set_epoch(4.0)
    assert sampler._epoch == 4
    sampler.set_epoch(np.float64(3))
    assert sampler._epoch == 3

    for invalid in (1.5, float("nan"), None):
        with pytest.raises(TypeError, match="epoch must be an integer"):
            sampler.set_epoch(invalid)
    assert sampler._epoch == 3


def test_filtered_sampling_odd_batch_size(tmp_path: Path):
    tbl = pa.Table.from_pydict(
        {
            "vector": pa.array(
                [[1.0, 2.0, 3.0] for _ in range(10000)], pa.list_(pa.float32(), 3)
            ),
            "filterme": [i % 2 for i in range(10000)],
        }
    )

    lance.write_dataset(tbl, tmp_path, max_rows_per_file=200)

    ds = LanceDataset(
        tmp_path,
        batch_size=38,
        columns=["vector"],
        samples=38 * 256,
        filter="vector is not null",
    )

    x = next(iter(ds))

    assert x.shape[0] == 38
    assert x.shape[1] == 3


def test_sample_batches_with_filter(tmp_path: Path):
    NUM_ROWS = 10000
    tbl = pa.Table.from_pydict(
        {
            "id": range(NUM_ROWS),
            "filterme": [i % 2 for i in range(NUM_ROWS)],
        }
    )

    lance.write_dataset(tbl, tmp_path, max_rows_per_file=2000)

    ds = LanceDataset(
        tmp_path,
        batch_size=25,
        columns=["id"],
        with_row_id=True,
        filter="filterme == 0",
        sampler=ShardedBatchSampler(rank=3, world_size=5),
    )

    # The filtered sequence is 0, 2, 4, ...
    #
    # With rank 3 and world size 5 we should get
    #
    # - - - 6  -
    # - - - 16 -
    # - - - 26 -
    # ...
    batches = list(ds)
    all_ids = list(
        chain.from_iterable([batch["id"].cpu().numpy() for batch in batches])
    )
    row_ids = chain.from_iterable([batch["_rowid"].tolist() for batch in batches])
    assert list(row_ids) == [((i // 2000) << 32) + i % 2000 for i in all_ids]
    # Half of the data is filtered out, divided amongst 5 workers s
    # each should see 1/10th of the data
    assert len(all_ids) == 1000
    assert all_ids == [6 + (10 * i) for i in range(len(all_ids))]

    # Now test with random order
    ds = LanceDataset(
        tmp_path,
        batch_size=25,
        columns=["id"],
        with_row_id=True,
        filter="filterme == 0",
        sampler=ShardedBatchSampler(rank=3, world_size=5, randomize=True),
    )

    randomized_ids = list(
        chain.from_iterable([batch["id"].cpu().numpy() for batch in ds])
    )
    assert randomized_ids != all_ids
    randomized_ids.sort()
    assert randomized_ids == all_ids


@pytest.mark.parametrize(
    "dtype, expected_dtype", [(np.uint8, torch.uint8), (np.int64, torch.int64)]
)
def test_convert_int_tensors(tmp_path: Path, dtype, expected_dtype):
    data = np.random.randint(0, 256, size=128 * 32, dtype=dtype)
    fsl = pa.FixedSizeListArray.from_arrays(data, 32)
    ids = pa.array(range(0, 128), type=pa.int32())
    tbl = pa.Table.from_arrays([ids, fsl], ["ids", "vec"])

    ds = lance.write_dataset(tbl, tmp_path / "data.lance", max_rows_per_group=32)

    torch_ds = LanceDataset(
        ds,
        batch_size=4,
    )
    first = next(iter(torch_ds))
    assert first["vec"].dtype == expected_dtype
    assert first["vec"].shape == (4, 32)


def test_blob_v2_api(tmp_path: Path):
    payloads = [bytes([i]) * 64 for i in range(8)]
    tbl = pa.Table.from_arrays(
        [pa.array(range(8), pa.int64()), lance.blob_array(payloads)],
        schema=pa.schema([pa.field("int", pa.int64()), lance.blob_field("val")]),
    )
    dataset = lance.write_dataset(
        tbl, tmp_path / "data.lance", data_storage_version="2.2"
    )
    dataset = lance.dataset(tmp_path / "data.lance")
    blob_type = dataset.schema.field("val").type
    assert isinstance(blob_type, pa.ExtensionType)
    assert blob_type.extension_name == "lance.blob.v2"

    seen = []

    def to_tensor_fn(batch, *args, **kwargs):
        for blob in batch["val"]:
            assert isinstance(blob, lance.BlobFile)
            seen.append(blob.read())
        return {"int": torch.tensor(batch["int"].to_numpy())}

    torch_ds = LanceDataset(dataset, batch_size=4, to_tensor_fn=to_tensor_fn)
    assert len(list(torch_ds)) == 2
    assert seen == payloads


@pytest.mark.parametrize("filter", [None, "int >= 0"])
def test_blob_api_batch_sharding(tmp_path: Path, filter):
    payloads = [bytes([i]) * 64 for i in range(8)]
    tbl = pa.Table.from_arrays(
        [pa.array(range(8), pa.int64()), lance.blob_array(payloads)],
        schema=pa.schema([pa.field("int", pa.int64()), lance.blob_field("val")]),
    )
    dataset = lance.write_dataset(
        tbl, tmp_path / "data.lance", data_storage_version="2.2"
    )

    seen = {}

    def to_tensor_fn(batch, *args, **kwargs):
        for i, blob in zip(batch["int"].to_pylist(), batch["val"]):
            seen[i] = blob.read()
        return torch.tensor(batch["int"].to_numpy())

    for rank in range(2):
        torch_ds = LanceDataset(
            dataset,
            batch_size=2,
            filter=filter,
            sampler=ShardedBatchSampler(rank=rank, world_size=2),
            to_tensor_fn=to_tensor_fn,
        )
        list(torch_ds)
    assert seen == dict(enumerate(payloads))


@pytest.mark.parametrize("filter", [None, "int >= 0"])
def test_blob_api_batch_sharding_dict_columns(tmp_path: Path, filter):
    payloads = [bytes([i]) * 64 for i in range(8)]
    tbl = pa.Table.from_arrays(
        [pa.array(range(8), pa.int64()), lance.blob_array(payloads)],
        schema=pa.schema([pa.field("int", pa.int64()), lance.blob_field("val")]),
    )
    dataset = lance.write_dataset(
        tbl, tmp_path / "data.lance", data_storage_version="2.2"
    )

    seen = {}

    def to_tensor_fn(batch, *args, **kwargs):
        for i, blob in zip(batch["int"].to_pylist(), batch["blob"]):
            seen[i] = blob.read()
        return torch.tensor(batch["int"].to_numpy())

    # "int" names a stored column, so the expression must not be replaced by
    # the raw values.
    for rank in range(2):
        torch_ds = LanceDataset(
            dataset,
            batch_size=2,
            columns={"int": "int * 2", "blob": "val"},
            filter=filter,
            sampler=ShardedBatchSampler(rank=rank, world_size=2),
            to_tensor_fn=to_tensor_fn,
        )
        list(torch_ds)
    assert seen == {i * 2: payload for i, payload in enumerate(payloads)}


@pytest.mark.parametrize(
    "mode",
    [
        "plain",
        "filtered",
        "row_ids",
        "full",
        "fragment",
        "sampled",
        "cached",
        "rebuild_cache",
    ],
)
def test_blob_v2_reads_same_snapshot_as_training_rows(tmp_path, mode):
    def table(start):
        values = range(start, start + 16)
        return pa.Table.from_arrays(
            [
                pa.array(values, pa.int64()),
                lance.blob_array([bytes([i]) * 64 for i in values]),
            ],
            schema=pa.schema([pa.field("id", pa.int64()), lance.blob_field("blob")]),
        )

    def read_batch(batch):
        return [
            (value, blob.read())
            for value, blob in zip(batch[feature].to_pylist(), batch[blob_column])
        ]

    uri = tmp_path / "data.lance"
    dataset = lance.write_dataset(
        table(0), uri, data_storage_version="2.2", max_rows_per_file=4
    )
    if mode in ("full", "sampled"):
        sampler = None
        offsets = range(16)
    elif mode == "fragment":
        sampler = ShardedFragmentSampler(0, 2)
        offsets = (0, 1, 2, 3, 8, 9, 10, 11)
    else:
        sampler = ShardedBatchSampler(0, 2, materialize_row_ids=mode == "row_ids")
        offsets = (
            range(0, 16, 2)
            if mode in ("filtered", "row_ids")
            else (0, 1, 4, 5, 8, 9, 12, 13)
        )
    computed = mode != "plain"
    feature, blob_column = ("feature", "data") if computed else ("id", "blob")
    torch_ds = LanceDataset(
        dataset,
        batch_size=2,
        columns={"feature": "id * 2", "data": "blob"} if computed else ["id", "blob"],
        sampler=sampler,
        filter="id >= 0" if mode in ("filtered", "row_ids") else None,
        samples=16 if mode == "sampled" else 0,
        cache=mode in ("cached", "rebuild_cache"),
        auto_detect_rank=False,
        to_tensor_fn=None,
    )
    loader = torch.utils.data.DataLoader(torch_ds, batch_size=None)

    def expected(start):
        return [
            ((start + i) * (2 if computed else 1), bytes([start + i]) * 64)
            for i in offsets
        ]

    batches = iter(torch_ds) if mode == "rebuild_cache" else iter(loader)
    assert read_batch(next(batches)) == expected(0)[:2]
    lance.write_dataset(
        table(100),
        uri,
        mode="overwrite",
        data_storage_version="2.2",
        max_rows_per_file=4,
    )
    dataset.checkout_latest()
    if mode == "rebuild_cache":
        batches.close()
    else:
        assert [row for batch in batches for row in read_batch(batch)] == expected(0)[
            2:
        ]

    # Cached row IDs remain pinned to their producer; only a fresh scan moves on.
    next_start = 0 if mode == "cached" else 100
    assert [row for batch in loader for row in read_batch(batch)] == expected(
        next_start
    )


def test_blob_v2_training_keeps_stable_row_ids_in_same_snapshot(tmp_path):
    def table(ids, scores, payloads):
        return pa.Table.from_arrays(
            [
                pa.array(ids, pa.int64()),
                pa.array(scores, pa.int64()),
                lance.blob_array(payloads),
            ],
            schema=pa.schema(
                [
                    pa.field("id", pa.int64()),
                    pa.field("score", pa.int64()),
                    lance.blob_field("blob"),
                ]
            ),
        )

    def read_batch(batch):
        return [
            (row_id, feature, blob.read())
            for row_id, feature, blob in zip(
                batch["id"].to_pylist(), batch["feature"].to_pylist(), batch["data"]
            )
        ]

    ids = range(8)
    before = [(i, i * 2, bytes([i]) * 64) for i in ids]
    dataset = lance.write_dataset(
        table(ids, ids, [row[2] for row in before]),
        tmp_path,
        data_storage_version="2.2",
        enable_stable_row_ids=True,
        max_rows_per_file=4,
    )
    loader = torch.utils.data.DataLoader(
        LanceDataset(
            dataset,
            batch_size=2,
            columns={"id": "id", "feature": "score * 2", "data": "blob"},
            sampler=ShardedBatchSampler(0, 1),
            to_tensor_fn=None,
        ),
        batch_size=None,
    )
    stable_id = dataset.to_table(columns=[], filter="id = 4", with_row_id=True)[
        "_rowid"
    ].to_pylist()
    batches = iter(loader)
    assert read_batch(next(batches)) == before[:2]

    new_payload = b"updated blob"
    (
        dataset.merge_insert("id")
        .when_matched_update_all()
        .execute(table([4], [104], [new_payload]))
    )
    dataset.checkout_latest()
    assert (
        dataset.to_table(columns=[], filter="id = 4", with_row_id=True)[
            "_rowid"
        ].to_pylist()
        == stable_id
    )
    assert [row for batch in batches for row in read_batch(batch)] == before[2:]

    after = before.copy()
    after[4] = (4, 208, new_payload)
    assert sorted(row for batch in loader for row in read_batch(batch)) == after


def test_dict_columns(tmp_path: Path):
    payloads = [bytes([i]) * 64 for i in range(8)]
    tbl = pa.Table.from_arrays(
        [pa.array(range(8), pa.int64()), lance.blob_array(payloads)],
        schema=pa.schema([pa.field("int", pa.int64()), lance.blob_field("val")]),
    )
    dataset = lance.write_dataset(
        tbl, tmp_path / "data.lance", data_storage_version="2.2"
    )

    # Output names that are not dataset columns, computed expressions, and an
    # alias of a blob column.
    columns = {"doubled": "int * 2", "blob": "val"}
    seen = []

    def to_tensor_fn(batch, *args, **kwargs):
        seen.extend(blob.read() for blob in batch["blob"])
        return torch.tensor(batch["doubled"].to_numpy())

    torch_ds = LanceDataset(
        dataset, batch_size=4, columns=columns, to_tensor_fn=to_tensor_fn
    )
    assert torch_ds.schema.field("doubled").type == pa.int64()
    assert torch.cat(list(torch_ds)).tolist() == [i * 2 for i in range(8)]
    assert seen == payloads

    torch_ds = LanceDataset(dataset, batch_size=4, columns={"doubled": "int * 2"})
    assert torch.cat(list(torch_ds)).tolist() == [i * 2 for i in range(8)]

    # Blobs are read by _rowid, so a projection must not replace it.
    with pytest.raises(ValueError, match="_rowid"):
        LanceDataset(
            dataset, batch_size=4, columns={"_rowid": "7 - int", "blob": "val"}
        )

    seen.clear()
    torch_ds = LanceDataset(
        dataset,
        batch_size=4,
        columns={"doubled": "int * 2", "_rowid": "_rowid", "blob": "val"},
        to_tensor_fn=to_tensor_fn,
    )
    assert torch.cat(list(torch_ds)).tolist() == [i * 2 for i in range(8)]
    assert seen == payloads

    # Changing the caller's dict after construction must not change the projection.
    seen.clear()
    columns = {"doubled": "int * 2", "blob": "val"}
    torch_ds = LanceDataset(
        dataset, batch_size=4, columns=columns, to_tensor_fn=to_tensor_fn
    )
    columns["_rowid"] = "7 - int"
    assert torch.cat(list(torch_ds)).tolist() == [i * 2 for i in range(8)]
    assert seen == payloads


def test_blob_api(tmp_path: Path):
    ints = pa.array(range(100), type=pa.int64())
    vals = pa.array([b"0" * 1024 for _ in range(100)], pa.large_binary())
    schema = pa.schema(
        [
            pa.field("int", ints.type),
            pa.field(
                "val", pa.large_binary(), metadata={"lance-encoding:blob": "true"}
            ),
        ]
    )
    tbl = pa.Table.from_arrays([ints, vals], schema=schema)

    uri = tmp_path / "data.lance"
    dataset = lance.write_dataset(tbl, uri, data_storage_version="2.1")

    torch_ds = LanceDataset(
        uri, batch_size=4, dataset_options={"version": dataset.version}
    )
    with pytest.raises(NotImplementedError):
        next(iter(torch_ds))

    def to_tensor_fn(batch, *args, **kwargs):
        ints = torch.tensor(batch["int"].to_numpy())
        vals = []
        for blob in batch["val"]:
            blob.seek(100)
            data = blob.read(100)
            tensor = torch.tensor(np.frombuffer(data, dtype=np.uint8))
            vals.append(tensor)

            # vals.append(torch.tensor(blob))
        vals = torch.stack(vals)
        return {"int": ints, "val": vals}

    torch_ds = LanceDataset(
        dataset,
        batch_size=4,
        to_tensor_fn=to_tensor_fn,
    )
    first = next(iter(torch_ds))
    assert first["int"].dtype == torch.int64
    assert first["int"].shape == (4,)
    assert first["val"].dtype == torch.uint8
    assert first["val"].shape == (4, 100)


def test_iter_over_dataset_bfloat16(tmp_path):
    """Test that bfloat16 vector columns convert to torch.bfloat16 tensors."""
    ml_dtypes = pytest.importorskip("ml_dtypes")
    from lance.arrow import BFloat16Array

    dim = 32
    num_rows = 128
    # Create random bfloat16 vectors via float32 → bfloat16 cast
    f32_data = np.random.random(num_rows * dim).astype("f")
    bf16_data = f32_data.astype(ml_dtypes.bfloat16)

    # Build a FixedSizeList<bf16> column
    inner = BFloat16Array.from_numpy(bf16_data)
    fsl = pa.FixedSizeListArray.from_arrays(inner, dim)
    ids = pa.array(range(num_rows), type=pa.int32())
    tbl = pa.Table.from_arrays([ids, fsl], ["ids", "vec"])

    ds = lance.write_dataset(tbl, tmp_path / "data.lance", max_rows_per_group=32)

    torch_ds = LanceDataset(ds, batch_size=16, columns=["ids", "vec"])

    total_rows = 0
    for batch in torch_ds:
        assert set(batch.keys()) == {"ids", "vec"}
        assert batch["vec"].dtype == torch.bfloat16
        assert batch["vec"].shape[1] == dim
        assert batch["ids"].dtype == torch.int32
        total_rows += batch["vec"].shape[0]
    assert total_rows == num_rows


def test_scalar_bfloat16_column(tmp_path):
    """Test that a scalar bfloat16 column converts to torch.bfloat16 tensor."""
    ml_dtypes = pytest.importorskip("ml_dtypes")
    from lance.arrow import BFloat16Array

    num_rows = 64
    f32_data = np.random.random(num_rows).astype("f")
    bf16_data = f32_data.astype(ml_dtypes.bfloat16)

    arr = BFloat16Array.from_numpy(bf16_data)
    tbl = pa.Table.from_arrays([arr], ["val"])

    ds = lance.write_dataset(tbl, tmp_path / "data.lance")

    torch_ds = LanceDataset(ds, batch_size=16, columns=["val"])

    total_rows = 0
    for batch in torch_ds:
        assert batch.dtype == torch.bfloat16
        total_rows += batch.shape[0]
    assert total_rows == num_rows


def _torch_without_unsigned_dtypes(*rejected_by_from_numpy):
    """PyTorch before 2.3 has no uint16, uint32 or uint64 dtype."""

    def from_numpy(values):
        unsupported = (np.uint16, np.uint32, np.uint64, *rejected_by_from_numpy)
        if values.dtype in unsupported:
            raise TypeError(f"can't convert np.ndarray of type numpy.{values.dtype}")
        return torch.from_numpy(values)

    old_torch = ModuleType("torch")
    old_torch.__dict__.update(torch.__dict__)
    for name in ("uint16", "uint32", "uint64"):
        old_torch.__dict__.pop(name, None)
    old_torch.from_numpy = from_numpy
    return old_torch


@pytest.mark.parametrize("has_frombuffer", [True, False])
def test_default_tensors_without_torch_unsigned_dtypes(monkeypatch, has_frombuffer):
    from lance.arrow import bfloat16_array

    if has_frombuffer:
        # bfloat16 must not fall back to int16 values from NumPy.
        old_torch = _torch_without_unsigned_dtypes(np.int16)
    else:
        old_torch = _torch_without_unsigned_dtypes()
        del old_torch.frombuffer
    monkeypatch.setattr("lance.torch.data.torch", old_torch)
    batch = pa.record_batch(
        {
            "int": pa.array([1, 2], pa.int32()),
            "bool": pa.array([True, False]),
            "row_id": pa.array([1, 2**63], pa.uint64()),
            "bf16": bfloat16_array([-2.5, 1.0]),
        }
    )

    tensors = _to_tensor(batch)

    assert {name: tensor.dtype for name, tensor in tensors.items()} == {
        "int": torch.int32,
        "bool": torch.bool,
        "row_id": torch.int64,
        "bf16": torch.bfloat16,
    }
    assert tensors["row_id"].tolist() == [1, -(2**63)]
    assert tensors["bf16"].tolist() == [-2.5, 1.0]


def test_compute_pq_codes_without_torch_unsigned_dtypes(monkeypatch, tmp_path):
    from lance.torch.kmeans import KMeans
    from lance.vector import compute_pq_codes

    monkeypatch.setattr("lance.torch.data.torch", _torch_without_unsigned_dtypes())
    vectors = pa.array([[0.0, 0.0], [9.0, 9.0], [1.0, 1.0]], pa.list_(pa.float32(), 2))
    rows = pa.table(
        {
            "row_id": pa.array([5, 6, 7], pa.uint64()),
            "partition": pa.array([1, 0, 2**32 - 1], pa.uint32()),
            "__residual_subvec_1": vectors,
        }
    )
    ds = lance.write_dataset(rows, tmp_path / "partitions")
    pq = KMeans(2, centroids=torch.tensor([[0.0, 0.0], [9.0, 9.0]]), device="cpu")

    uri, _ = compute_pq_codes(ds, [pq], dst_dataset_uri=tmp_path / "codes")

    codes = lance.dataset(uri).to_table()
    assert codes.schema.field("__ivf_part_id").type == pa.uint32()
    assert codes.to_pydict() == {
        "row_id": [5, 6, 7],
        "__ivf_part_id": [1, 0, 2**32 - 1],
        "__pq_code": [[0], [1], [0]],
    }


def test_bf16_to_tensor_zero_copy_without_nulls():
    """Non-null bf16 arrays should alias the Arrow data buffer."""
    ml_dtypes = pytest.importorskip("ml_dtypes")
    from lance.arrow import BFloat16Array

    values = np.array([1.0, 2.0, 3.0, 4.0], dtype=ml_dtypes.bfloat16)
    arr = BFloat16Array.from_numpy(values).slice(1, 2)

    tensor = _bf16_to_tensor(arr)

    assert tensor.dtype == torch.bfloat16
    assert torch.equal(
        tensor.to(torch.float32),
        torch.tensor([2.0, 3.0], dtype=torch.float32),
    )
    assert (
        tensor.data_ptr() == arr.storage.buffers()[1].address + arr.storage.offset * 2
    )


def test_bf16_to_tensor_clones_when_nulls_present():
    """Null replacement requires a writable tensor, so the Arrow buffer is cloned."""
    from lance.arrow import bfloat16_array

    arr = bfloat16_array([1.0, None, 3.0])

    tensor = _bf16_to_tensor(arr)

    assert tensor.dtype == torch.bfloat16
    assert (
        tensor.data_ptr() != arr.storage.buffers()[1].address + arr.storage.offset * 2
    )
    assert tensor[0].to(torch.float32).item() == pytest.approx(1.0)
    assert torch.isnan(tensor[1])
    assert tensor[2].to(torch.float32).item() == pytest.approx(3.0)


def test_empty_bfloat16_batches(tmp_path):
    from lance.arrow import BFloat16Type, bfloat16_array

    for arr in (bfloat16_array([]), bfloat16_array([1.0, 2.0]).slice(2, 0)):
        tensor = _bf16_to_tensor(arr)
        assert tensor.dtype == torch.bfloat16
        assert tensor.shape == (0,)

    empty_fsl = pa.FixedSizeListArray.from_arrays(bfloat16_array([]), 6)
    empty_fst = pa.ExtensionArray.from_storage(
        pa.fixed_shape_tensor(BFloat16Type(), [2, 3], permutation=[1, 0]),
        empty_fsl,
    )
    empty_batch = pa.record_batch(
        {
            "scalar": bfloat16_array([]),
            "sliced": bfloat16_array([1.0, 2.0]).slice(2, 0),
            "fsl": empty_fsl,
            "fst": empty_fst,
        }
    )
    ds = lance.write_dataset(pa.table({"id": [0]}), tmp_path)
    (batch,) = list(
        LanceDataset(
            ds, batch_size=2, sampler=lambda dataset, **kw: iter([empty_batch])
        )
    )
    assert batch["scalar"].dtype == torch.bfloat16
    assert batch["scalar"].shape == (0,)
    assert batch["sliced"].dtype == torch.bfloat16
    assert batch["sliced"].shape == (0,)
    assert batch["fsl"].dtype == torch.bfloat16
    assert batch["fsl"].shape == (0, 6)
    assert batch["fst"].dtype == torch.bfloat16
    assert batch["fst"].shape == (0, 3, 2)


def test_safe_lance_dataset_worker_uses_dataset_options(tmp_path: Path):
    """Worker processes must reopen the dataset with dataset_options.

    Regression test for: worker init called lance.dataset(uri) without
    dataset_options, silently dropping version, storage_options, etc.
    """
    tbl_v1 = pa.table({"id": pa.array([1, 2, 3], pa.int64())})
    ds = lance.write_dataset(tbl_v1, tmp_path / "data.lance")
    version_1 = ds.version

    # Write a second version with different data so we can distinguish them.
    tbl_v2 = pa.table({"id": pa.array([10, 20, 30], pa.int64())})
    lance.write_dataset(tbl_v2, tmp_path / "data.lance", mode="overwrite")

    # Pin to version 1 via dataset_options.
    safe_ds = SafeLanceDataset(
        str(tmp_path / "data.lance"),
        dataset_options={"version": version_1},
    )

    # Simulate worker-process state: _ds is None so __getitems__ must reopen.
    safe_ds._ds = None
    rows = safe_ds.__getitems__([0, 1, 2])

    assert [r["id"] for r in rows] == [1, 2, 3], (
        "Worker reopened dataset without dataset_options (got version 2 data)"
    )


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"filter": "id >= 0"},
        {"shard_granularity": "fragment", "rank": 0, "world_size": 1},
        {"shard_granularity": "batch", "rank": 0, "world_size": 1},
        {
            "shard_granularity": "batch",
            "rank": 0,
            "world_size": 1,
            "filter": "id >= 0",
        },
        {"sampler": ShardedBatchSampler(0, 1, materialize_row_ids=True)},
        {"samples": 12},
        {"cache": True},
    ],
)
@pytest.mark.filterwarnings("ignore:rank and world_size:DeprecationWarning")
def test_nested_columns(tmp_path, options):
    values = np.arange(24, dtype=np.float32).reshape(12, 2)
    meta = pa.StructArray.from_arrays(
        [
            pa.FixedSizeListArray.from_arrays(pa.array(values.reshape(-1)), 2),
            pa.array(range(100, 112)),
        ],
        names=["vec", "Score"],
    )
    ds = lance.write_dataset(
        pa.table({"id": range(12), "Top Level": range(12), "meta": meta}),
        tmp_path / "data.lance",
        max_rows_per_file=5,
    )
    columns = ["Top Level", "meta.vec", "meta.Score"]
    dataset = LanceDataset(ds, batch_size=4, columns=columns, **options)
    assert dataset.schema.names == columns
    batches = list(dataset)
    assert all(list(batch) == columns for batch in batches)
    order = torch.cat([batch["Top Level"] for batch in batches]).numpy()
    assert sorted(order) == list(range(12))
    vectors = torch.cat([batch["meta.vec"] for batch in batches]).numpy()
    np.testing.assert_array_equal(vectors, values[order])
    scores = torch.cat([batch["meta.Score"] for batch in batches]).numpy()
    np.testing.assert_array_equal(scores, order + 100)


@pytest.mark.parametrize("granularity", ["fragment", "batch"])
def test_nested_column_names_with_sql_syntax(tmp_path, granularity):
    # Read as SQL, `meta.score-1` is `meta.score` minus 1.
    meta = [
        {"score": 10, "score-1": 42 + i, "a b": 60 + i, "x.y": 80 + i} for i in range(6)
    ]
    ds = lance.write_dataset(
        pa.table({"id": range(6), "meta": meta}),
        tmp_path / "data.lance",
        max_rows_per_file=4,
    )
    columns = ["id", "meta.score-1", "meta.a b", "meta.`x.y`"]
    dataset = LanceDataset(
        ds, batch_size=3, columns=columns, shard_granularity=granularity
    )
    batches = list(dataset)
    for column, start in zip(columns, [0, 42, 60, 80]):
        values = torch.cat([batch[column] for batch in batches]).tolist()
        assert values == list(range(start, start + 6)), column


def test_nested_partial_sample(tmp_path):
    ds = lance.write_dataset(
        pa.table({"meta": [{"a": i, "b": -i} for i in range(20)]}),
        tmp_path / "data.lance",
    )
    dataset = LanceDataset(ds, batch_size=4, columns=["meta.a", "meta.b"], samples=6)
    batches = list(dataset)
    first = torch.cat([batch["meta.a"] for batch in batches])
    assert len(set(first.tolist())) == 6
    assert torch.equal(torch.cat([batch["meta.b"] for batch in batches]), -first)


def test_nested_partial_sample_without_nulls(tmp_path):
    rows = [None if i % 4 == 1 else {"a": None if i % 4 == 2 else i} for i in range(80)]
    ds = lance.write_dataset(pa.table({"meta": rows}), tmp_path / "data.lance")
    options = {"batch_size": 4, "columns": ["meta.a"], "samples": 30}
    dataset = LanceDataset(ds, filter="`meta`.`a` IS NOT NULL", **options)
    values = torch.cat(list(dataset)).tolist()
    assert len(set(values)) == 30
    assert all(value % 4 in (0, 3) for value in values)

    with pytest.raises(NotImplementedError, match="Can't yet run filter"):
        list(LanceDataset(ds, filter="`meta`.`a` > 3", **options))


@pytest.mark.parametrize("granularity", ["fragment", "batch"])
def test_metadata_columns(tmp_path, granularity):
    ds = lance.write_dataset(
        pa.table({"id": range(8)}), tmp_path / "data.lance", max_rows_per_file=3
    )
    expected = ds.to_table(columns=["id", "_rowid", "_rowaddr"]).to_pydict()
    dataset = LanceDataset(
        ds,
        batch_size=4,
        columns=["id", "_rowid", "_rowaddr"],
        shard_granularity=granularity,
    )
    batches = list(dataset)
    for name, values in expected.items():
        assert torch.cat([batch[name] for batch in batches]).tolist() == values


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("version", [1, 2])
def test_blob_column_paths(tmp_path, version, sharded):
    """Blob columns in a struct, or named by a quoted path, are read as files."""
    payloads = [None, *(f"blob-{i}".encode() for i in range(1, 6))]
    if version == 1:
        blobs = pa.array(payloads, pa.large_binary())
        metadata = {"lance-encoding:blob": "true"}
        nested = pa.field("image", pa.large_binary(), metadata=metadata)
        spaced = pa.field("my image", pa.large_binary(), metadata=metadata)
    else:
        blobs = lance.blob_array(payloads)
        nested, spaced = lance.blob_field("image"), lance.blob_field("my image")
    ids = pa.array(range(6))
    meta = pa.StructArray.from_arrays(
        [ids, blobs], fields=[pa.field("x", "int64"), nested]
    )
    table = pa.table(
        [meta, blobs],
        schema=pa.schema([pa.field("meta", meta.type), spaced]),
    )
    ds = lance.write_dataset(
        table, tmp_path, data_storage_version="2.1" if version == 1 else "2.2"
    )

    def read(columns):
        rows = {}
        for batch in LanceDataset(
            ds,
            batch_size=4,
            columns=columns,
            sampler=ShardedBatchSampler(0, 1) if sharded else None,
            to_tensor_fn=lambda batch, **_: batch,
        ):
            for name in columns:
                rows.setdefault(name, []).extend(batch[name])
        return {
            name: [value and value.read() for value in values]
            for name, values in rows.items()
            if name != "meta.x"
        }

    assert read(["meta.x", "meta.image"]) == {"meta.image": payloads}
    assert read(["`my image`"]) == {"`my image`": payloads}
    columns = {"a": "meta.image", "b": "`meta`.`image`", "c": "`my image`"}
    assert read(columns) == dict.fromkeys("abc", payloads)

    # The first value is null, so there is no file in the first place.
    for column in ["meta.image", "my image"]:
        with pytest.raises(NotImplementedError, match="to_tensor_fn"):
            next(iter(LanceDataset(ds, batch_size=4, columns=[column])))


@pytest.mark.parametrize("blob_handling", [None, "all_binary"])
@pytest.mark.parametrize("version", [1, 2])
def test_blob_column_paths_from_saved_projection(tmp_path, version, blob_handling):
    """Saved projections still resolve nested blob paths against the stored schema."""
    payloads = [None, b"blob-1"]
    if version == 1:
        blobs = pa.array(payloads, pa.large_binary())
        nested = pa.field(
            "image", pa.large_binary(), metadata={"lance-encoding:blob": "true"}
        )
    else:
        blobs = lance.blob_array(payloads)
        nested = lance.blob_field("image")
    meta = pa.StructArray.from_arrays([blobs], fields=[nested])
    table = pa.table(
        [pa.array([0, 1]), meta],
        schema=pa.schema([pa.field("id", "int64"), pa.field("meta", meta.type)]),
    )
    lance.write_dataset(
        table, tmp_path, data_storage_version="2.1" if version == 1 else "2.2"
    )
    scan_options = {"columns": ["meta.image"]}
    if blob_handling is not None:
        scan_options["blob_handling"] = blob_handling
    view = lance.dataset(tmp_path, default_scan_options=scan_options)
    (batch,) = LanceDataset(view, batch_size=2, to_tensor_fn=lambda batch, **_: batch)
    assert [value and value.read() for value in batch["meta.image"]] == payloads
    assert all(
        value is None or isinstance(value, lance.BlobFile)
        for value in batch["meta.image"]
    )
    if blob_handling is None:
        empty_view = lance.dataset(tmp_path, default_scan_options={})
        (empty_batch,) = LanceDataset(
            empty_view,
            batch_size=2,
            columns=["meta.image"],
            to_tensor_fn=lambda batch, **_: batch,
        )
        assert [
            value and value.read() for value in empty_batch["meta.image"]
        ] == payloads
        assert all(
            value is None or isinstance(value, lance.BlobFile)
            for value in empty_batch["meta.image"]
        )


def test_blob_column_proxy_without_blob_handling_kwarg(tmp_path):
    """Proxies whose scanner rejects blob_handling still read nested blobs."""
    payloads = [b"a", b"b"]
    blobs = lance.blob_array(payloads)
    meta = pa.StructArray.from_arrays([blobs], fields=[lance.blob_field("image")])
    table = pa.table(
        [pa.array([0, 1]), meta],
        schema=pa.schema([pa.field("id", "int64"), pa.field("meta", meta.type)]),
    )
    ds = lance.write_dataset(table, tmp_path, data_storage_version="2.2")

    class Proxy:
        @property
        def schema(self):
            return ds.schema

        def count_rows(self):
            return ds.count_rows()

        def get_fragments(self):
            return ds.get_fragments()

        def take_blobs(self, *args, **kwargs):
            return ds.take_blobs(*args, **kwargs)

        def take_row_ids(self, *args, **kwargs):
            return ds.take_row_ids(*args, **kwargs)

        def scanner(self, columns=None, with_row_id=False, **kwargs):
            if "blob_handling" in kwargs:
                raise TypeError("unexpected keyword argument 'blob_handling'")
            return ds.scanner(columns=columns, with_row_id=with_row_id, **kwargs)

    proxy = Proxy()
    for columns, key in (
        (["meta.image"], "meta.image"),
        ({"img": "meta.image"}, "img"),
    ):
        (batch,) = LanceDataset(
            proxy,
            batch_size=2,
            columns=columns,
            to_tensor_fn=lambda batch, **_: batch,
        )
        assert all(isinstance(value, lance.BlobFile) for value in batch[key])
        assert [value.read() for value in batch[key]] == payloads


def test_blob_column_name_in_other_case(tmp_path):
    """SQL also finds a column by a name in another case."""
    blobs = lance.blob_array([b"a", b"b"])
    meta = pa.StructArray.from_arrays([blobs], fields=[lance.blob_field("image")])
    fields = [pa.field("Meta", meta.type), lance.blob_field("Image")]
    table = pa.table([meta, blobs], schema=pa.schema(fields))
    ds = lance.write_dataset(table, tmp_path, data_storage_version="2.2")
    (batch,) = LanceDataset(
        ds,
        batch_size=2,
        columns={"a": "meta.image", "b": "IMAGE"},
        to_tensor_fn=lambda batch, **_: batch,
    )
    for name in "ab":
        assert [file.read() for file in batch[name]] == [b"a", b"b"]


def test_blob_column_name_with_backticks(tmp_path):
    names = ["`image`", "image", "a`b", "`id`"]
    blobs = [lance.blob_array([name.encode()]) for name in names]
    fields = [lance.blob_field(name) for name in names]
    schema = pa.schema(
        [*fields, pa.field("id", "int64"), pa.field("`image2`", "int64")]
    )
    schema = schema.append(lance.blob_field("image2"))
    table = pa.table([*blobs, [1], [2], lance.blob_array([b"image2"])], schema=schema)
    ds = lance.write_dataset(table, tmp_path, data_storage_version="2.2")

    def read(columns):
        (batch,) = LanceDataset(
            ds, batch_size=1, columns=columns, to_tensor_fn=lambda batch, **_: batch
        )
        values = {name: batch[name][0] for name in columns}
        return {
            name: value.read().decode() if isinstance(value, lance.BlobFile) else value
            for name, value in values.items()
        }

    assert read(names) == {name: name for name in names}
    # SQL also takes a column of that name first, and then reads the quotes.
    assert read({name: name for name in names}) == {name: name for name in names}
    quoted = {"a": "`IMAGE`", "b": "```image```", "c": "`a``b`", "d": "`image2`"}
    assert read(quoted) == {
        "a": "`image`",
        "b": "`image`",
        "c": "a`b",
        "d": pa.scalar(2),
    }


def test_blob_column_name_like_other_names(tmp_path):
    """Names are resolved as in a scan, which takes the first match in ASCII case."""
    names = ["`foo`", "`FOO`", "foo", "`é`", "É"]
    table = pa.table(
        [lance.blob_array([name.encode()]) for name in names],
        schema=pa.schema([lance.blob_field(name) for name in names]),
    )
    ds = lance.write_dataset(table, tmp_path, data_storage_version="2.2")
    for columns in (["`Foo`", "`É`"], {"`Foo`": "`Foo`", "`É`": "`É`"}):
        (batch,) = LanceDataset(
            ds, batch_size=1, columns=columns, to_tensor_fn=lambda batch, **_: batch
        )
        assert batch["`Foo`"][0].read() == b"`foo`"
        assert batch["`É`"][0].read() == "É".encode()


def test_nested_blob_column_with_filtered_samples(tmp_path):
    blobs = lance.blob_array([b"a", b"b", b"c", b"d"])
    meta = pa.StructArray.from_arrays([blobs], fields=[lance.blob_field("image")])
    schema = pa.schema([pa.field("id", "int64"), pa.field("meta", meta.type)])
    table = pa.table([pa.array([None, None, 2, 3]), meta], schema=schema)
    ds = lance.write_dataset(table, tmp_path, data_storage_version="2.2")
    dataset = LanceDataset(
        ds,
        batch_size=4,
        columns=["id", "meta.image"],
        samples=2,
        filter="id IS NOT NULL",
        to_tensor_fn=lambda batch, **_: batch,
    )
    (batch,) = list(dataset)
    assert sorted(batch["id"].to_pylist()) == [2, 3]
    assert sorted(blob.read() for blob in batch["meta.image"]) == [b"c", b"d"]


def test_sql_expression_named_like_nested_blob_column(tmp_path):
    """``meta.score-1`` is a field path, but a subtraction as an SQL expression."""
    blobs = lance.blob_array([b"a", b"b"])
    names = ["score-1", "score-1 +"]
    meta = pa.StructArray.from_arrays(
        [pa.array([10, 20]), blobs, blobs],
        fields=[pa.field("score", "int64"), *map(lance.blob_field, names)],
    )
    table = pa.table([meta], schema=pa.schema([pa.field("meta", meta.type)]))
    ds = lance.write_dataset(table, tmp_path, data_storage_version="2.2")

    (batch,) = LanceDataset(ds, batch_size=2, columns={"x": "meta.score-1"})
    assert batch.tolist() == [9, 19]
    dataset = LanceDataset(ds, batch_size=2, columns={"x": "meta.score-1 +"})
    with pytest.raises(ValueError, match="score-1"):
        list(dataset)
    for columns in [{"x": "meta.`score-1`"}, ["meta.score-1"]]:
        (batch,) = LanceDataset(
            ds, batch_size=2, columns=columns, to_tensor_fn=lambda b, **_: b
        )
        (files,) = [batch[name] for name in columns]
        assert [file.read() for file in files] == [b"a", b"b"]


def test_empty_blob_batch_needs_to_tensor_fn(tmp_path):
    table = pa.table(
        [lance.blob_array([b"a"])], schema=pa.schema([lance.blob_field("image")])
    )
    ds = lance.write_dataset(table, tmp_path, data_storage_version="2.2")
    empty = pa.record_batch({"_rowid": pa.array([], pa.uint64())})
    dataset = LanceDataset(
        ds, batch_size=1, columns=["image"], sampler=lambda *_, **__: iter([empty])
    )
    with pytest.raises(NotImplementedError, match="to_tensor_fn"):
        list(dataset)


def test_nested_columns_with_blobs(tmp_path):
    payloads = [f"blob-{i}".encode() for i in range(4)]
    ds = lance.write_dataset(
        pa.Table.from_arrays(
            [pa.array([{"x": i} for i in range(4)]), lance.blob_array(payloads)],
            schema=pa.schema(
                [
                    pa.field("meta", pa.struct([pa.field("x", pa.int64())])),
                    lance.blob_field("val"),
                ]
            ),
        ),
        tmp_path / "data.lance",
        data_storage_version="2.2",
    )
    dataset = LanceDataset(
        ds, batch_size=4, columns=["meta.x", "val"], to_tensor_fn=lambda b, **_: b
    )
    (batch,) = list(dataset)
    assert batch["meta.x"].to_pylist() == list(range(4))
    assert [blob.read() for blob in batch["val"]] == payloads


def test_unknown_column_is_rejected_at_construction(tmp_path):
    ds = lance.write_dataset(pa.table({"meta": [{"x": 1}]}), tmp_path / "data.lance")
    for column in ("missing", "meta.missing"):
        with pytest.raises(KeyError, match="missing"):
            LanceDataset(ds, batch_size=4, columns=[column])


@pytest.mark.parametrize("granularity", ["fragment", "batch"])
def test_loader_shards_only_saved_filter(tmp_path, granularity):
    uri = tmp_path / "data.lance"
    lance.write_dataset(pa.table({"id": range(12)}), uri, max_rows_per_file=5)
    view = lance.dataset(uri, default_scan_options={"filter": "id >= 7"})
    batches = LanceDataset(
        view, batch_size=2, columns=["id"], shard_granularity=granularity
    )
    rows = [row for batch in batches for row in batch.tolist()]
    assert rows == [7, 8, 9, 10, 11]


@pytest.mark.filterwarnings("ignore:rank and world_size:DeprecationWarning")
@pytest.mark.parametrize("granularity", [None, "fragment"])
def test_loader_shards_saved_window_by_fragment(tmp_path, granularity):
    uri = tmp_path / "data.lance"
    lance.write_dataset(pa.table({"id": range(12)}), uri, max_rows_per_file=3)
    view = lance.dataset(uri, default_scan_options={"offset": 2, "limit": 7})
    rows = [
        row
        for rank in range(2)
        for batch in LanceDataset(
            view,
            batch_size=2,
            columns=["id"],
            rank=rank,
            world_size=2,
            shard_granularity=granularity,
        )
        for row in batch.tolist()
    ]
    assert sorted(rows) == list(range(2, 9))


@pytest.mark.parametrize("samples", [0, 3, 12])
@pytest.mark.parametrize("scope", ["filter", "fragments", "slices", "empty"])
def test_loader_samples_only_from_saved_scan(tmp_path, scope, samples):
    uri = tmp_path / "data.lance"
    ds = lance.write_dataset(pa.table({"id": range(12)}), uri, max_rows_per_file=2)
    last = ds.get_fragments()[-1]
    options = {
        "filter": {"filter": "id >= 10"},
        "fragments": {"fragments": [last]},
        "slices": {"fragment_slices": [lance.FragmentSlice(last.fragment_id, 0, 1)]},
        "empty": {"fragments": []},
    }[scope]
    view = lance.dataset(uri, default_scan_options=options)
    loader = torch.utils.data.DataLoader(
        LanceDataset(view, batch_size=2, columns=["id"], samples=samples),
        batch_size=None,
    )
    assert sorted(row for batch in loader for row in batch.tolist()) == sorted(
        view.to_table()["id"].to_pylist()
    )
