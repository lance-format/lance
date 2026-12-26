# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import json
import random
import subprocess
import sys
from array import array
from collections import Counter
from itertools import permutations, product
from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
import pytest
from lance._dataset.scanner import serialize_row_addrs
from lance.dataset import ColumnOrdering
from lance.sampler import (
    FullScanSampler,
    ShardedBatchSampler,
    ShardedFixedBatchSampler,
    ShardedFragmentSampler,
    maybe_sample,
)

TEST_CONFIG = {
    "total_rows": 1000,
    "batch_size": 250,
    "world_size": 4,
    "vec_dim": 32,
    "test_port": "29501",
    "master_addr": "127.0.0.1",
    "seed": 42,
    "test_shard_ratio": 0.5,
    "max_takes_factor": 0.1,
}


@pytest.fixture
def sample_dataset_path(tmp_path):
    data = pa.Table.from_arrays(
        [
            pa.array(range(TEST_CONFIG["total_rows"])),
            pa.array(np.random.rand(TEST_CONFIG["total_rows"])),
            pa.array([f"text_{i}" for i in range(TEST_CONFIG["total_rows"])]),
        ],
        names=["id", "value", "text"],
    )

    dataset_path = tmp_path / "test_dataset.lance"
    lance.write_dataset(data, dataset_path)
    return dataset_path


@pytest.fixture
def sample_dataset(sample_dataset_path) -> lance.LanceDataset:
    return lance.dataset(sample_dataset_path)


@pytest.fixture
def preserve_random_state():
    state = random.getstate()
    yield
    random.setstate(state)


@pytest.mark.parametrize("randomize", [False, True])
@pytest.mark.parametrize(
    "total_rows,world_size,batch_size",
    [
        (1000, 4, 250),
        (23, 4, 3),
        (24, 4, 3),
        (5, 4, 2),
        (10, 3, 2),
        (2, 4, 10),
        (0, 4, 0),
        (0, 4, 2),
        (5, 1, 2),
        (4, 2, 1),
    ],
)
def test_consecutive_index_blocks(
    total_rows, world_size, batch_size, randomize, preserve_random_state
):
    seen = set()
    per_rank = (total_rows + world_size - 1) // world_size
    for rank in range(world_size):
        sampler = ShardedFixedBatchSampler(
            rank=rank,
            world_size=world_size,
            total_num_rows=total_rows,
            batch_size=batch_size,
            randomize=randomize,
        )
        batches = list(sampler)
        assert len(sampler) == len(batches) == sum(1 for _ in sampler)
        start = rank * per_rank
        end = min(start + per_rank, total_rows)
        expected = (
            [
                list(range(i, min(i + batch_size, end)))
                for i in range(start, end, batch_size)
            ]
            if start < end
            else []
        )
        assert sorted(batches) == expected
        if not randomize:
            assert batches == expected
        assert all(
            isinstance(batch, list) and 0 < len(batch) <= batch_size
            for batch in batches
        )
        rows = [row for batch in batches for row in batch]
        assert len(rows) == len(set(rows))
        assert seen.isdisjoint(rows)
        seen.update(rows)
    assert seen == set(range(total_rows))


@pytest.mark.parametrize(
    "rank,world_size,batch_size,total_rows,error",
    [
        (0, 0, 2, 5, "world_size"),
        (0, -1, 2, 5, "world_size"),
        (-1, 4, 2, 5, "rank"),
        (4, 4, 2, 5, "rank"),
        (0, 4, 2, -1, "total_num_rows"),
        (0, 4, 0, 5, "batch_size"),
        (0, 4, -1, 5, "batch_size"),
        (0, 4, -1, 0, "batch_size"),
    ],
)
def test_fixed_batch_sampler_invalid_configuration(
    rank, world_size, batch_size, total_rows, error
):
    with pytest.raises(ValueError, match=error):
        ShardedFixedBatchSampler(
            rank, world_size, batch_size=batch_size, total_num_rows=total_rows
        )


@pytest.mark.parametrize("randomize", [False, True])
def test_fixed_batch_sampler_first_batch_is_lazy(
    monkeypatch, randomize, preserve_random_state
):
    row_ranges = []

    def recording_range(*args):
        result = range(*args)
        if result.step == 1:
            row_ranges.append(result)
        return result

    monkeypatch.setattr("lance.sampler.range", recording_range, raising=False)
    sampler = ShardedFixedBatchSampler(
        rank=0,
        world_size=1,
        total_num_rows=1_000_000,
        batch_size=128,
        randomize=randomize,
        seed=42,
    )
    batches = iter(sampler)
    assert row_ranges == []
    first = next(batches)
    assert len(row_ranges) == 1
    assert first == list(row_ranges[0])
    assert len(first) == 128
    second = next(batches)
    assert len(row_ranges) == 2
    assert second == list(row_ranges[1])
    batches.close()
    assert len(row_ranges) == 2


def _distributed_test_worker(rank, world_size, dataset_path):
    import os

    import torch

    os.environ.update(
        {
            "MASTER_ADDR": TEST_CONFIG["master_addr"],
            "MASTER_PORT": TEST_CONFIG["test_port"],
            "CUDA_VISIBLE_DEVICES": ",".join(
                map(str, range(torch.cuda.device_count()))
            ),
        }
    )

    try:
        if torch.cuda.is_available():
            torch.cuda.set_device(rank % torch.cuda.device_count())

        backend = "nccl" if torch.cuda.is_available() else "gloo"
        torch.distributed.init_process_group(
            backend=backend, world_size=world_size, rank=rank
        )

        dataset = lance.dataset(dataset_path)
        assert len(dataset) == TEST_CONFIG["total_rows"]

        sampler = ShardedFixedBatchSampler(
            rank=rank,
            world_size=world_size,
            total_num_rows=TEST_CONFIG["total_rows"],
            batch_size=TEST_CONFIG["batch_size"],
        )

        class DatasetAdapter(torch.utils.data.Dataset):
            def __init__(self, dataset):
                self.dataset = dataset

            def __getitem__(self, index):
                return self.dataset.take([index], ["id", "value"]).to_pylist()[0]

            def __len__(self):
                return len(self.dataset)

        def collate_fn(batch):
            return {
                "ids": torch.tensor([x["id"] for x in batch], dtype=torch.long),
                "values": torch.tensor(
                    [x["value"] for x in batch], dtype=torch.float32
                ),
            }

        dataloader = torch.utils.data.DataLoader(
            DatasetAdapter(dataset),
            batch_sampler=sampler,
            collate_fn=collate_fn,
            num_workers=0,
        )

        total = 0
        for batch_indices, batch_data in zip(sampler, dataloader):
            current_size = batch_data["ids"].size(0)
            assert current_size == TEST_CONFIG["batch_size"]
            assert batch_data["ids"].tolist() == list(batch_indices)
            total += current_size

        expected_total = TEST_CONFIG["total_rows"] // world_size
        assert total == expected_total

    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


@pytest.mark.cuda
def test_pytorch_integration(sample_dataset_path):
    import torch

    test_world_sizes = [1, 2] if torch.cuda.device_count() >= 2 else [1]
    for ws in test_world_sizes:
        torch.multiprocessing.spawn(
            _distributed_test_worker,
            args=(ws, str(sample_dataset_path)),
            nprocs=ws,
            join=True,
        )


def test_data_stream_without_filter(sample_dataset):
    """Validate direct data loading without filters."""
    sampler = ShardedFixedBatchSampler(0, 4)
    batches = list(sampler(sample_dataset, batch_size=250, columns=["id", "value"]))

    # Data integrity checks
    batch = batches[0]
    assert batch.num_rows == 250, "Batch should contain 250 records"
    assert batch.column_names == ["id", "value"], "Should load specified columns"

    # Consecutive ID validation
    ids = batch["id"].to_numpy()
    assert np.array_equal(ids, np.arange(0, 250)), "IDs should be sequential 0-249"


def test_filtered_data_handling(sample_dataset):
    """Test filtered data processing with sharding."""
    # Apply ID filter and load data
    sampler = ShardedFixedBatchSampler(0, 4)
    batches = list(
        sampler(sample_dataset, batch_size=100, filter="id < 500", columns=["id"])
    )

    # Aggregated results validation
    all_ids = []
    for batch in batches:
        all_ids.extend(batch["id"].to_numpy().tolist())

    # Filter and sharding assertions
    assert all(id_val < 500 for id_val in all_ids), "Should respect ID filter"
    assert all(id_val % 4 == 0 for id_val in all_ids), "Should keep rank 0 shard"


@pytest.mark.parametrize("seed", [0, 42])
@pytest.mark.parametrize("epoch", [0, 1, 2])
def test_randomization_effect(seed, epoch, preserve_random_state):
    """Verify epoch-based randomization behavior."""
    for rank in range(4):
        sampler = ShardedFixedBatchSampler(
            rank=rank,
            world_size=4,
            total_num_rows=101,
            batch_size=7,
            randomize=True,
            seed=seed,
        )
        sampler.set_epoch(epoch)
        # Shuffling must not reseed the caller's global generator.
        state = random.getstate()
        assert len(sampler) == sum(1 for _ in sampler)
        # Reproduce the former eager layout and shuffle to pin seeded batch order.
        start, end = rank * 26, min((rank + 1) * 26, 101)
        expected = [list(range(i, min(i + 7, end))) for i in range(start, end, 7)]
        random.Random(seed + epoch).shuffle(expected)
        assert list(sampler) == expected
        assert list(sampler) == expected
        assert random.getstate() == state


@pytest.mark.parametrize("sampler_cls", [ShardedFragmentSampler, ShardedBatchSampler])
def test_set_epoch_reshuffles(tmp_path: Path, sampler_cls, preserve_random_state):
    ds = lance.write_dataset(
        pa.table({"id": range(2000)}), tmp_path / "data.lance", max_rows_per_file=100
    )
    sampler = sampler_cls(rank=0, world_size=2, randomize=True, seed=42)

    def first_ids():
        batches = sampler(ds, columns=["id"], batch_size=100)
        return [batch["id"][0].as_py() for batch in batches]

    state = random.getstate()
    sampler.set_epoch(1)
    epoch1 = first_ids()
    sampler.set_epoch(2)
    epoch2 = first_ids()

    assert epoch1 != epoch2, "Different epochs should produce different orders"
    assert random.getstate() == state


def test_set_epoch_does_not_import_torch():
    # Only LanceDataset moves the epoch into torch shared memory; a sampler used
    # on its own must not pull torch in.
    code = (
        "import sys; "
        "from lance.sampler import ShardedBatchSampler, ShardedFragmentSampler; "
        "[cls(0, 1, randomize=True).set_epoch(1) "
        "for cls in (ShardedBatchSampler, ShardedFragmentSampler)]; "
        "assert 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_sharded_batch_sampler_reads_ranges_on_demand(tmp_path, monkeypatch):
    ds = lance.write_dataset(
        pa.table({"id": range(257)}), tmp_path / "data.lance", max_rows_per_file=128
    )
    visited = []

    def recording_range(*args):
        for start in range(*args):
            visited.append(start)
            yield start

    monkeypatch.setattr("lance.sampler.range", recording_range, raising=False)
    sampler = ShardedBatchSampler(rank=1, world_size=2)
    with sampler(ds, columns=["id"], batch_size=2, batch_readahead=1) as batches:
        assert next(batches)["id"].to_pylist() == [2, 3]
        assert 0 < len(visited) < len(range(2, 257, 4))


@pytest.mark.parametrize("randomize", [False, True])
def test_sharded_batch_sampler_unfiltered_order(
    tmp_path, randomize, preserve_random_state
):
    ds = lance.write_dataset(
        pa.table({"id": range(24)}), tmp_path / "data.lance", max_rows_per_file=6
    )
    ds.delete("id IN (2, 8)")
    ids = ds.to_table()["id"].to_pylist()
    expected = [ids[i : i + 3] for i in range(3, len(ids), 6)]
    sampler = ShardedBatchSampler(rank=1, world_size=2, randomize=randomize, seed=47)
    sampler.set_epoch(2)
    if randomize:
        random.Random(49).shuffle(expected)
    with sampler(ds, columns=["id"], batch_size=3) as batches:
        assert [batch["id"].to_pylist() for batch in batches] == expected


def _rank_batches(ds, world_size, batch_size, **kwargs):
    per_rank = []
    for rank in range(world_size):
        sampler = ShardedBatchSampler(rank, world_size, **kwargs)
        with sampler(ds, columns=["id"], batch_size=batch_size) as batches:
            per_rank.append([batch["id"].to_pylist() for batch in batches])
    return per_rank


def test_sharded_batch_sampler_uneven_batches_by_default(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"id": range(96)}), tmp_path / "data.lance")
    per_rank = _rank_batches(ds, world_size=2, batch_size=32)
    assert [len(batches) for batches in per_rank] == [2, 1]


@pytest.mark.parametrize("randomize", [False, True])
@pytest.mark.parametrize(
    "num_rows, batch_size, world_size",
    [(96, 32, 2), (100, 32, 2), (96, 32, 4), (10, 4, 3), (5, 4, 3)],
)
def test_sharded_batch_sampler_even_batches_false(
    tmp_path: Path, num_rows, batch_size, world_size, randomize
):
    ds = lance.write_dataset(
        pa.table({"id": range(num_rows)}),
        tmp_path / "data.lance",
        max_rows_per_file=40,
    )
    per_rank = _rank_batches(
        ds,
        world_size,
        batch_size,
        randomize=randomize,
        seed=3,
        even_batches=False,
    )

    batches_per_rank = -(-num_rows // batch_size) // world_size
    assert [len(batches) for batches in per_rank] == [batches_per_rank] * world_size
    # Only the trailing batches that do not fill a group of world_size are dropped.
    kept_rows = min(num_rows, batches_per_rank * world_size * batch_size)
    ids = [i for batches in per_rank for batch in batches for i in batch]
    assert sorted(ids) == list(range(kept_rows))


def test_sharded_batch_sampler_even_batches_false_rejects_filter(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"id": range(10)}), tmp_path / "data.lance")
    sampler = ShardedBatchSampler(0, 2, even_batches=False)
    with pytest.raises(ValueError, match="even_batches=False.*filter"):
        sampler(ds, batch_size=2, filter="id >= 0")


@pytest.mark.parametrize("world_size", [3, 4])
def test_sharded_batch_sampler_filter_small_batches(tmp_path: Path, world_size):
    # One scan batch per fragment, each smaller than the world size, so ranks
    # regularly have to skip a whole batch.
    ds = lance.write_dataset(
        pa.table({"id": range(10)}), tmp_path / "data.lance", max_rows_per_file=2
    )
    seen = []
    for rank in range(world_size):
        sampler = ShardedBatchSampler(rank=rank, world_size=world_size)
        batches = sampler(ds, columns=["id"], filter="id >= 0", batch_size=2)
        seen.append([i for b in batches for i in b["id"].to_pylist()])
    assert seen == [list(range(rank, 10, world_size)) for rank in range(world_size)]


def test_filtered_shard_varying_match_counts(tmp_path):
    ds = lance.write_dataset(pa.table({"id": range(24)}), tmp_path, max_rows_per_file=8)
    # The three fragments have 3, 8 and 3 matches, so the index prefix grows
    # and then shrinks while the rank offset carries across fragments.
    sampler = ShardedBatchSampler(rank=1, world_size=2)
    batches = sampler(
        ds, columns=["id"], filter="id < 3 OR id BETWEEN 8 AND 18", batch_size=3
    )
    assert [batch["id"].to_pylist() for batch in batches] == [
        [1, 8, 10],
        [12, 14, 16],
        [18],
    ]


def test_filtered_shard_yields_full_batch_on_demand(tmp_path, monkeypatch):
    lance.write_dataset(pa.table({"id": range(8)}), tmp_path, max_rows_per_file=4)
    ds = lance.dataset(tmp_path, default_scan_options={"batch_size": 1})
    read_ids = []
    to_batches = lance.LanceScanner.to_batches

    def record_batches(scanner):
        for batch in to_batches(scanner):
            read_ids.extend(batch["id"].to_pylist())
            yield batch

    monkeypatch.setattr(lance.LanceScanner, "to_batches", record_batches)
    sampler = ShardedBatchSampler(rank=1, world_size=2)
    batches = sampler(ds, columns=["id"], filter="id >= 0", batch_size=2)
    assert next(batches)["id"].to_pylist() == [1, 3]
    assert read_ids == [0, 1, 2, 3]
    assert [batch["id"].to_pylist() for batch in batches] == [[5, 7]]


@pytest.mark.parametrize("randomize", [False, True])
def test_sharded_batch_sampler_filter_no_match(tmp_path: Path, randomize):
    ds = lance.write_dataset(pa.table({"id": range(10)}), tmp_path / "data.lance")
    sampler = ShardedBatchSampler(rank=0, world_size=2, randomize=randomize)
    assert list(sampler(ds, columns=["id"], filter="id > 100")) == []


@pytest.mark.parametrize("stable_ids", [False, True])
def test_filtered_shuffle_before_sharding(tmp_path, stable_ids):
    ds = lance.write_dataset(
        pa.table({"id": range(32), "keep": [True, True, False, None] * 8}),
        tmp_path,
        max_rows_per_file=5,
        enable_stable_row_ids=stable_ids,
    )
    ds.delete("id = 4")
    columns = {"value": "id * 10"}
    expected = ds.to_table(columns=columns, filter="keep", with_row_id=True)

    def sample(rank, world_size, epoch):
        sampler = ShardedBatchSampler(
            rank, world_size, randomize=True, seed=7, materialize_row_ids=True
        )
        sampler.set_epoch(epoch)
        batches = list(
            sampler(ds, columns=columns, filter="keep", batch_size=3, with_row_id=True)
        )
        assert all(batch.num_rows == 3 for batch in batches[:-1])
        return pa.Table.from_batches(batches)

    numpy_state = _copy_numpy_state()
    full = sample(0, 1, 0)
    assert full.sort_by("_rowid").equals(expected.sort_by("_rowid"))
    assert full.equals(sample(0, 1, 0))
    for rank in range(2):
        shard = sample(rank, 2, 0)
        assert shard.equals(full.take(list(range(rank, len(full), 2))))
        # Shuffling batches after sharding would leave each rank with the
        # same set of examples every epoch.
        assert set(shard["_rowid"].to_pylist()) != set(
            sample(rank, 2, 1)["_rowid"].to_pylist()
        )
    _assert_numpy_state(_copy_numpy_state(), numpy_state)
    assert columns == {"value": "id * 10"}


def test_filtered_materialized_ids_pin_version(tmp_path):
    ds = lance.write_dataset(pa.table({"id": range(8)}), tmp_path, max_rows_per_file=3)
    sampler = ShardedBatchSampler(0, 2, materialize_row_ids=True)
    batches = sampler(ds, columns=["id"], filter="id >= 1", batch_size=2)
    assert next(batches).to_pydict() == {"id": [1, 3]}
    ds.delete("id = 5")
    assert next(batches).to_pydict() == {"id": [5, 7]}
    assert list(batches) == []


def test_filtered_materialized_ids_sparse_shards(tmp_path):
    ds = lance.write_dataset(pa.table({"id": range(4)}), tmp_path)
    for rank in range(2):
        sampler = ShardedBatchSampler(rank, 2, randomize=True, materialize_row_ids=True)
        assert list(sampler(ds, filter="id > 10")) == []
        batches = list(sampler(ds, columns=[], filter="id = 2", with_row_id=True))
        if rank == 0:
            assert pa.Table.from_batches(batches).equals(
                ds.to_table(columns=[], filter="id = 2", with_row_id=True)
            )
        else:
            assert batches == []


def test_filtered_sharded_iterators_keep_seeded_order(
    tmp_path: Path, preserve_random_state
):
    # The filtered shuffle starts yielding after it buffers 256 batches.
    dataset = lance.write_dataset(
        pa.table({"id": range(280)}), tmp_path, max_rows_per_file=140
    )
    sampler = ShardedBatchSampler(rank=0, world_size=1, randomize=True, seed=7)
    sampler.set_epoch(2)

    def ids():
        batches = sampler(dataset, columns=["id"], filter="id >= 0", batch_size=1)
        return (batch["id"][0].as_py() for batch in batches)

    caller_state = random.getstate()
    expected = list(ids())
    assert sorted(expected) == list(range(280))
    assert list(zip(ids(), ids(), strict=True)) == [(row, row) for row in expected]
    assert random.getstate() == caller_state


def test_filtered_shuffle_keeps_mixing_long_shards(tmp_path: Path):
    # The shuffle buffer holds 256 batches. Long shards must keep mixing after
    # it fills instead of drifting back to scan order.
    dataset = lance.write_dataset(pa.table({"id": range(4000)}), tmp_path)
    sampler = ShardedBatchSampler(rank=0, world_size=1, randomize=True, seed=7)
    batches = sampler(dataset, columns=["id"], filter="id >= 0", batch_size=1)
    ids = [batch["id"][0].as_py() for batch in batches]
    assert sorted(ids) == list(range(4000))
    in_scan_order = sum(b == a + 1 for a, b in zip(ids, ids[1:]))
    assert in_scan_order / (len(ids) - 1) < 0.05


def test_sharded_batch_sampler_filter_keeps_global_rng_without_randomize(
    tmp_path: Path, preserve_random_state
):
    ds = lance.write_dataset(pa.table({"id": range(10)}), tmp_path / "data.lance")
    sampler = ShardedBatchSampler(rank=0, world_size=1, randomize=False, seed=7)

    random.seed(123)
    expected = random.Random(123).random()
    batches = list(sampler(ds, columns=["id"], filter="id >= 0", batch_size=4))

    assert [v for b in batches for v in b["id"].to_pylist()] == list(range(10))
    assert random.random() == expected


@pytest.mark.parametrize("randomize", [False, True])
def test_sharded_batch_sampler_filter_sparse_shard(tmp_path: Path, randomize):
    # Three matches spread over six rows: with a world size of four, rank 3 owns
    # no row and rank 0 owns exactly one.
    ds = lance.write_dataset(
        pa.table({"id": range(6), "seg": [f"s{i % 2}" for i in range(6)]}),
        tmp_path / "data.lance",
    )
    filter = "seg = 's1'"

    empty_batches = list(
        ShardedBatchSampler(rank=3, world_size=4, randomize=randomize)(
            ds, columns=["id"], filter=filter
        )
    )
    assert empty_batches == []

    batches = list(
        ShardedBatchSampler(rank=0, world_size=4, randomize=randomize)(
            ds, columns=["id"], filter=filter
        )
    )
    assert all(isinstance(batch, pa.RecordBatch) for batch in batches)
    assert [batch["id"].to_pylist() for batch in batches] == [[1]]


@pytest.mark.parametrize("filter", [None, "id >= 0"])
@pytest.mark.parametrize(
    "columns", [None, ["id"], []], ids=["all-columns", "one-column", "row-id-only"]
)
def test_sharded_batch_sampler_with_row_id(tmp_path: Path, filter, columns):
    ds = lance.write_dataset(
        pa.table({"id": range(12), "value": range(12)}),
        tmp_path / "data.lance",
        max_rows_per_file=5,
    )
    ds.delete("id = 3")
    expected = ds.to_table(columns=columns, with_row_id=True)

    batches = []
    for rank in range(2):
        sampler = ShardedBatchSampler(rank=rank, world_size=2)
        batches.extend(
            sampler(ds, columns=columns, filter=filter, batch_size=2, with_row_id=True)
        )
    actual = pa.Table.from_batches(batches)
    assert actual.sort_by("_rowid").equals(expected.sort_by("_rowid"))


@pytest.mark.parametrize("with_row_id", [False, True])
@pytest.mark.parametrize("filter", [None, "id >= 0"])
def test_sharded_batch_sampler_dict_columns(tmp_path: Path, filter, with_row_id):
    ds = lance.write_dataset(
        pa.table({"id": range(12)}), tmp_path / "data.lance", max_rows_per_file=5
    )
    expected = ds.to_table(columns=["id"], with_row_id=True)
    row_ids = dict(zip(expected["id"].to_pylist(), expected["_rowid"].to_pylist()))

    # The output name is also a stored column, so the expression must not be
    # replaced by the raw column.
    seen = []
    for rank in range(2):
        sampler = ShardedBatchSampler(rank=rank, world_size=2)
        for batch in sampler(
            ds,
            columns={"id": "id * 10"},
            filter=filter,
            batch_size=2,
            with_row_id=with_row_id,
        ):
            if with_row_id:
                assert batch.schema.names == ["id", "_rowid"]
                seen.extend(zip(batch["id"].to_pylist(), batch["_rowid"].to_pylist()))
            else:
                assert batch.schema.names == ["id"]
                seen.extend(batch["id"].to_pylist())
    if with_row_id:
        assert sorted(seen) == sorted((i * 10, r) for i, r in row_ids.items())
    else:
        assert sorted(seen) == [i * 10 for i in range(12)]


def test_sharded_batch_sampler_filter_one_row_fragments(tmp_path: Path):
    # One row per fragment makes every scan batch shorter than the world size, so
    # a rank's initial offset has to carry across several batches.
    ds = lance.write_dataset(
        pa.table({"id": range(8)}), tmp_path / "data.lance", max_rows_per_file=1
    )
    world_size = 4
    shards = {}
    for rank in range(world_size):
        batches = list(
            ShardedBatchSampler(rank=rank, world_size=world_size)(
                ds, columns=["id"], filter="id >= 0", batch_size=1
            )
        )
        assert all(isinstance(batch, pa.RecordBatch) for batch in batches)
        assert all(batch.num_rows > 0 for batch in batches)
        shards[rank] = [i for batch in batches for i in batch["id"].to_pylist()]

    assert shards == {
        rank: list(range(rank, 8, world_size)) for rank in range(world_size)
    }
    # The per-rank shards are disjoint and cover the filtered stream.
    assert sorted(i for ids in shards.values() for i in ids) == list(range(8))


def test_edge_cases():
    """Validate handling of partial batches and data boundaries."""

    sampler = ShardedFixedBatchSampler(
        rank=3, world_size=4, batch_size=250, total_num_rows=1000
    )
    batches = list(sampler)
    assert len(batches) == 1, "Should handle partial batch"
    assert batches[0] == list(range(750, 1000)), "Last rank should get 750-999"

    sampler = ShardedFixedBatchSampler(
        rank=0, world_size=2, batch_size=128, total_num_rows=500
    )
    batches = list(sampler)
    # rank 0: 0~249, rank 1: 250~499
    # rank 0: [0-127], [128-249]
    assert batches[0] == list(range(0, 128))
    assert batches[1] == list(range(128, 250))

    # total_num_rows < batch_size
    sampler = ShardedFixedBatchSampler(
        rank=0, world_size=1, batch_size=250, total_num_rows=100
    )
    batches = list(sampler)
    assert len(batches) == 1
    assert batches[0] == list(range(0, 100))

    # total_num_rows < world_size
    sampler = ShardedFixedBatchSampler(
        rank=2, world_size=4, batch_size=10, total_num_rows=2
    )
    batches = list(sampler)
    assert len(batches) == 0, "No data for this rank"

    # batch_size=1
    sampler = ShardedFixedBatchSampler(
        rank=0, world_size=2, batch_size=1, total_num_rows=4
    )
    batches = list(sampler)
    assert batches == [[0], [1]]

    # world_size=1
    sampler = ShardedFixedBatchSampler(
        rank=0, world_size=1, batch_size=3, total_num_rows=5
    )
    batches = list(sampler)
    assert batches == [list(range(0, 3)), list(range(3, 5))]


# We use + 97 to test case where num_rows and chunk_size aren't exactly aligned.
@pytest.mark.parametrize("nrows", [10, 10240, 10240 + 97, 10240 + 1024])
def test_sample_dataset(tmp_path: Path, nrows: int):
    # nrows of 32-d vectors.
    data = np.random.random(nrows * 32).astype("f")

    fsl = pa.FixedSizeListArray.from_arrays(data, 32)
    tbl = pa.Table.from_arrays([fsl], ["vec"])

    ds = lance.write_dataset(tbl, tmp_path / "data.lance")

    # Simple path
    simple_scan = list(maybe_sample(ds, 128, ["vec"]))
    assert len(simple_scan) == 1
    assert isinstance(simple_scan[0], pa.RecordBatch)
    assert simple_scan[0].schema == pa.schema([pa.field("vec", fsl.type)])
    assert simple_scan[0].num_rows == min(nrows, 128)

    # Random path.
    large_scan = list(maybe_sample(ds, 128, ["vec"], max_takes=32))
    assert len(large_scan) == 1
    assert isinstance(large_scan[0], pa.RecordBatch)
    assert large_scan[0].schema == pa.schema([pa.field("vec", fsl.type)])
    assert large_scan[0].num_rows == min(nrows, 128)


def _copy_numpy_state():
    state = np.random.get_state()
    return state[0], state[1].copy(), *state[2:]


def _assert_numpy_state(actual, expected):
    assert actual[0] == expected[0]
    np.testing.assert_array_equal(actual[1], expected[1])
    assert actual[2:] == expected[2:]


def _current_stratified_batches(rows, n, batch_size, max_takes):
    """Reference proportional counts with all legal stratum windows reachable."""
    chunk_size = (rows + max_takes - 1) // max_takes
    pending, batches, states = [], [], []
    for start in range(0, rows, chunk_size):
        end = min(start + chunk_size, rows)
        local_size = end - start
        local_sample_size = n * end // rows - n * start // rows
        if local_sample_size == 0:
            continue

        offset = start
        if local_sample_size < local_size:
            offset += int(
                np.random.randint(0, local_size - local_sample_size + 1, dtype=np.int64)
            )
        pending.extend(range(offset, offset + local_sample_size))
        if len(pending) >= batch_size:
            batches.append(pending)
            pending = []
            states.append(_copy_numpy_state())
    if pending:
        batches.append(pending)
        states.append(_copy_numpy_state())
    return batches, states


@pytest.fixture
def preserve_numpy_state():
    state = np.random.get_state()
    yield
    np.random.set_state(state)


@pytest.fixture
def write_multifragment_dataset(tmp_path):
    def write(table, name, max_rows_per_file=25):
        dataset = lance.write_dataset(
            table, tmp_path / name, max_rows_per_file=max_rows_per_file
        )
        assert len(dataset.get_fragments()) > 1
        return dataset

    return write


@pytest.mark.parametrize("max_takes", [1, 4, 9])
@pytest.mark.parametrize(
    "n,valid_every",
    [(40, 1), (40, 2), (40, 3), (37, 1), (7, 1), (40, None), (0, 1)],
    ids=[
        "quota-met",
        "exhausted-partial-batch",
        "exhausted-sparse",
        "quota-partial-batch",
        "smaller-than-batch",
        "no-matches",
        "zero-requested",
    ],
)
def test_maybe_sample_filtered(
    write_multifragment_dataset, monkeypatch, max_takes, n, valid_every
):
    values = [
        i if valid_every is not None and i % valid_every == 0 else None
        for i in range(50)
    ]
    dataset = write_multifragment_dataset(
        pa.table({"value": pa.array(values, type=pa.int64())}),
        "filtered.lance",
        max_rows_per_file=10,
    )
    monkeypatch.setattr("lance.sampler.random.shuffle", random.Random(0).shuffle)
    batches = list(
        maybe_sample(
            dataset,
            n,
            ["value"],
            batch_size=10,
            max_takes=max_takes,
            filt="value is not null",
        )
    )

    eligible = {value for value in values if value is not None}
    expected_count = min(n, len(eligible))
    expected_batch_sizes = [10] * (expected_count // 10)
    if expected_count % 10:
        expected_batch_sizes.append(expected_count % 10)
    assert all(isinstance(batch, pa.RecordBatch) for batch in batches)
    assert [batch.num_rows for batch in batches] == expected_batch_sizes
    sampled = [value for batch in batches for value in batch["value"].to_pylist()]
    assert len(sampled) == len(set(sampled)) == expected_count
    assert set(sampled) <= eligible
    if len(eligible) <= n:
        assert set(sampled) == eligible


@pytest.mark.parametrize(
    "rows, expected_container",
    [(47, list), (48, array), (49, array)],
    ids=["below-cutoff", "at-cutoff", "above-cutoff"],
)
def test_filtered_sample_compact_shards_preserves_seeded_order(
    write_multifragment_dataset,
    monkeypatch,
    preserve_random_state,
    rows,
    expected_container,
):
    from lance import sampler

    values = [i if i % 5 else None for i in range(rows)]
    dataset = write_multifragment_dataset(pa.table({"value": values}), "compact.lance")
    monkeypatch.setattr(sampler, "_COMPACT_SHARD_ORDER_MIN", 48, raising=False)
    received = []
    original_shuffle = random.shuffle

    def track_shuffle(shards):
        received.append(type(shards))
        original_shuffle(shards)

    monkeypatch.setattr(random, "shuffle", track_shuffle)

    # One row per shard. Reproduce the previous eager list shuffle with an
    # independent RNG, including consumer draws between output batches.
    reference = random.Random(17)
    shuffled = list(range(rows))
    reference.shuffle(shuffled)
    expected = [i for i in shuffled if values[i] is not None][:9]

    random.seed(17)
    batches = []
    for batch in maybe_sample(
        dataset,
        9,
        ["value"],
        batch_size=4,
        max_takes=9,
        filt="value is not null",
    ):
        batches.append(batch["value"].to_pylist())
        assert random.random() == reference.random()

    assert received == [expected_container]
    assert batches == [expected[:4], expected[4:8], expected[8:]]
    assert random.getstate() == reference.getstate()


@pytest.mark.parametrize("rows, typecode", [(16, "I"), (17, "Q")])
def test_filtered_sample_uses_wider_shard_ids_when_needed(monkeypatch, rows, typecode):
    from lance import sampler

    # Exercise the integer-width decision with a small fixture, not a 2**32
    # element array. The shuffle must still cover every candidate exactly once.
    monkeypatch.setattr(sampler, "_SHARD_UINT_BITS", 4)
    monkeypatch.setattr(sampler, "_COMPACT_SHARD_ORDER_MIN", 1)
    monkeypatch.setattr(sampler.random, "shuffle", random.Random(0).shuffle)
    shards = sampler._shuffled_filtered_shards(rows)
    assert isinstance(shards, array)
    assert shards.typecode == typecode
    assert sorted(shards) == list(range(rows))


def _patch_small_torch_sampler(monkeypatch, max_takes):
    import lance.torch.data as torch_data

    def sample(dataset, n, columns, batch_size=128, filt=None, with_row_id=False):
        return maybe_sample(
            dataset,
            n,
            columns,
            batch_size=batch_size,
            max_takes=max_takes,
            filt=filt,
            with_row_id=with_row_id,
        )

    monkeypatch.setattr(torch_data, "maybe_sample", sample)


@pytest.mark.parametrize("batch_size", [1, 4, 10])
@pytest.mark.parametrize(
    "n,expected",
    [
        (10, [2, 4, 5, 8, 10, 11, 14, 16, 17, 19]),
        (19, list(range(1, 20))),
    ],
    ids=["partial-strata-and-tail", "fully-sampled-strata"],
)
def test_maybe_sample_reaches_final_stratum_rows(
    write_multifragment_dataset, monkeypatch, n, expected, batch_size
):
    dataset = write_multifragment_dataset(
        pa.table({"id": range(20)}), "final_windows.lance", max_rows_per_file=5
    )

    def highest_offset(low, high, dtype):
        assert low == 0
        assert dtype == np.int64
        return high - 1

    monkeypatch.setattr(np.random, "randint", highest_offset)
    batches = list(maybe_sample(dataset, n, ["id"], batch_size=batch_size, max_takes=9))
    sampled = [row for batch in batches for row in batch["id"].to_pylist()]
    assert sampled == expected
    assert len(sampled) == len(set(sampled)) == n
    assert sampled[-1] == 19


@pytest.mark.parametrize("stop_early", [False, True], ids=["full", "early-stop"])
@pytest.mark.parametrize(
    "rows,n,expected_batch_sizes",
    [(101, 17, [6, 7, 4]), (97, 18, [7, 5, 6])],
    ids=["uneven-tail-a", "uneven-tail-b"],
)
def test_maybe_sample_preserves_strata_and_rng(
    rows,
    n,
    expected_batch_sizes,
    stop_early,
    write_multifragment_dataset,
    preserve_numpy_state,
):
    dataset = write_multifragment_dataset(
        pa.table({"id": np.arange(rows, dtype=np.int64)}), "sample.lance"
    )
    batch_size, max_takes, seed = 5, 8, 2718
    np.random.seed(seed)
    expected, expected_states = _current_stratified_batches(
        rows, n, batch_size, max_takes
    )
    np.random.seed(seed)
    sampler = iter(
        maybe_sample(dataset, n, ["id"], batch_size=batch_size, max_takes=max_takes)
    )
    actual, states = [], []
    for batch in sampler:
        actual.append(batch["id"].to_pylist())
        states.append(_copy_numpy_state())
        if stop_early:
            break
    if stop_early:
        sampler.close()
    count = 1 if stop_early else len(expected)
    assert actual == expected[:count]
    assert list(map(len, actual)) == list(map(len, expected[:count]))
    assert list(map(len, expected)) == expected_batch_sizes
    assert sum(map(len, expected)) == n
    assert len(set(row for batch in expected for row in batch)) == n
    for actual_state, expected_state in zip(states, expected_states[:count]):
        _assert_numpy_state(actual_state, expected_state)
    _assert_numpy_state(np.random.get_state(), expected_states[count - 1])


class _RecordingDataset:
    def __init__(self, dataset):
        self.dataset, self.take_sizes = dataset, []

    def __len__(self):
        return len(self.dataset)

    def take(self, indices, columns=None):
        self.take_sizes.append(len(indices))
        return self.dataset.take(indices, columns=columns)


def test_maybe_sample_coalesces_takes_at_8192_rows(
    write_multifragment_dataset, preserve_numpy_state
):
    rows, n = 16385, 8193
    dataset = _RecordingDataset(
        write_multifragment_dataset(
            pa.table({"id": range(rows)}), "take_boundary.lance", max_rows_per_file=8192
        )
    )
    np.random.seed(31415)
    expected, states = _current_stratified_batches(rows, n, n, 1)
    np.random.seed(31415)
    actual = list(maybe_sample(dataset, n, {"row_id": "id"}, batch_size=n, max_takes=1))
    assert actual[0]["row_id"].to_pylist() == expected[0]
    assert actual[0].schema == pa.schema([pa.field("row_id", pa.int64())])
    assert [batch.num_rows for batch in actual] == [n]
    assert dataset.take_sizes == [8192, 1]
    _assert_numpy_state(np.random.get_state(), states[-1])


def test_maybe_sample_coalesces_multiple_strata_per_output_batch(
    write_multifragment_dataset, preserve_numpy_state
):
    rows, n, batch_size, max_takes = 101, 17, 5, 8
    dataset = _RecordingDataset(
        write_multifragment_dataset(
            pa.table({"id": np.arange(rows, dtype=np.int64)}),
            "coalesced_strata.lance",
        )
    )
    np.random.seed(2718)
    expected, _ = _current_stratified_batches(rows, n, batch_size, max_takes)
    np.random.seed(2718)

    actual = list(
        maybe_sample(dataset, n, ["id"], batch_size=batch_size, max_takes=max_takes)
    )

    assert [batch["id"].to_pylist() for batch in actual] == expected
    assert [batch.num_rows for batch in actual] == [6, 7, 4]
    # Three output batches coalesce the eight selected strata into three takes.
    assert dataset.take_sizes == [6, 7, 4]


@pytest.mark.parametrize("stable_ids", [False, True])
@pytest.mark.parametrize(
    "n,columns,filt",
    [
        (2, ["id"], None),
        (4, {"id": "id + 10"}, None),
        (7, ["id"], None),
        (3, ["id"], "id is not null"),
    ],
    ids=["uniform", "stratified", "full", "filtered"],
)
def test_torch_sampled_row_ids(
    tmp_path,
    monkeypatch,
    preserve_numpy_state,
    preserve_random_state,
    stable_ids,
    n,
    columns,
    filt,
):
    pytest.importorskip("torch")
    from lance.torch.data import LanceDataset as TorchDataset

    ds = lance.write_dataset(
        pa.table({"id": [0, 1, None, 3, 4, 5, 6, 7]}),
        tmp_path,
        max_rows_per_file=4,
        enable_stable_row_ids=stable_ids,
    )
    ds.delete("id = 1")
    _patch_small_torch_sampler(monkeypatch, max_takes=3)
    projection = columns.copy()
    reference = ds.to_table(columns=projection, filter=filt, with_row_id=True)
    sample = TorchDataset(
        ds,
        batch_size=2,
        columns=columns,
        filter=filt,
        samples=n,
        with_row_id=True,
        to_tensor_fn=None,
        auto_detect_rank=False,
    )
    rows = pa.Table.from_batches(list(sample))
    assert rows.column_names == ["id", "_rowid"]
    assert rows.num_rows == n
    assert columns == projection
    expected_ids = {r["id"]: r["_rowid"] for r in reference.to_pylist()}
    assert rows["_rowid"].to_pylist() == [
        expected_ids[v] for v in rows["id"].to_pylist()
    ]


@pytest.mark.parametrize("n", [3, 6])
def test_sample_including_deleted_rows(tmp_path, n, preserve_numpy_state):
    ds = lance.write_dataset(pa.table({"id": range(10)}), tmp_path, max_rows_per_file=5)
    ds.delete("id < 4")
    view = lance.dataset(
        tmp_path,
        default_scan_options={"include_deleted_rows": True, "with_row_id": True},
    )
    rows = pa.Table.from_batches(list(maybe_sample(view, n, "id")))
    assert rows.num_rows == n
    assert rows.column_names == ["id", "_rowid"]


def test_filtered_sample_after_deleted_prefix(tmp_path, preserve_random_state):
    ds = lance.write_dataset(
        pa.table({"id": range(20), "value": [None] * 15 + list(range(15, 20))}),
        tmp_path,
    )
    ds.delete("id < 10")
    ds = lance.dataset(
        tmp_path, default_scan_options={"include_deleted_rows": True, "offset": 2}
    )
    expected = ds.to_table(columns=["value"], with_row_id=True).drop_null()
    batches = maybe_sample(ds, 5, "value", filt="value is not null", with_row_id=True)
    actual = pa.Table.from_batches(list(batches), schema=expected.schema)
    assert actual.sort_by("value").equals(expected)


@pytest.mark.parametrize("limit,max_takes", [(3, 1), (3, 100), (0, 1), (None, 100)])
def test_filtered_sample_respects_saved_window(
    tmp_path, limit, max_takes, preserve_random_state
):
    values = [None if i == 8 else i for i in range(20)]
    lance.write_dataset(
        pa.table({"id": range(20), "value": values}), tmp_path, max_rows_per_file=4
    )
    ds = lance.dataset(
        tmp_path,
        default_scan_options={"filter": "id % 2 = 0", "offset": 3, "limit": limit},
    )
    expected = ds.to_table(columns=["value"], with_row_id=True).drop_null()
    batches = maybe_sample(
        ds, 12, "value", max_takes=max_takes, filt="value is not null", with_row_id=True
    )
    actual = pa.Table.from_batches(list(batches), schema=expected.schema)
    assert actual.sort_by("value").equals(expected)


@pytest.mark.parametrize("with_row_id", [False, True])
def test_filtered_sample_preserves_implicit_row_ids(
    tmp_path, preserve_random_state, with_row_id
):
    ds = lance.write_dataset(
        pa.table({"value": [0, 1, None, 3, None, 5]}), tmp_path, max_rows_per_file=3
    )
    ds.delete("value = 0")
    ds = lance.dataset(
        tmp_path,
        default_scan_options={"include_deleted_rows": True, "with_row_id": True},
    )
    batches = maybe_sample(
        ds, 4, ["value"], filt="value is not null", with_row_id=with_row_id
    )
    rows = pa.Table.from_batches(list(batches)).to_pylist()
    assert rows
    assert all(row["value"] is not None and row["_rowid"] is not None for row in rows)


@pytest.mark.parametrize(
    "n,saved,filt",
    [
        (4, {}, None),
        (6, {}, None),
        (3, {"filter": "id >= 2"}, None),
        (4, {}, "id is not null"),
    ],
    ids=["take", "every-row", "saved-filter", "filtered"],
)
def test_samples_without_row_id_ignore_saved_row_id(tmp_path, n, saved, filt):
    lance.write_dataset(pa.table({"id": range(6)}), tmp_path)
    view = lance.dataset(tmp_path, default_scan_options={"with_row_id": True, **saved})

    def names(**kwargs):
        batches = maybe_sample(view, n, ["id"], filt=filt, **kwargs)
        return pa.Table.from_batches(batches).column_names

    assert names() == names(with_row_id=True) == ["id", "_rowid"]
    assert names(with_row_id=False) == ["id"]
    # Any truthy or falsy value works.
    assert names(with_row_id=1) == ["id", "_rowid"]
    assert names(with_row_id=0) == ["id"]

    # The loader's own with_row_id is False by default.
    torch = pytest.importorskip("torch")
    from lance.torch.data import LanceDataset as TorchDataset

    loader = TorchDataset(view, batch_size=8, columns=["id"], samples=n, filter=filt)
    batches = list(loader)
    assert all(isinstance(batch, torch.Tensor) for batch in batches)
    assert sum(map(len, batches)) == n


@pytest.mark.parametrize("n,filt", [(6, None), (4, "id is not null")])
def test_samples_of_dataset_subclass_without_row_id_option(tmp_path, n, filt):
    class Dataset(lance.LanceDataset):
        def to_table(self, columns, offset, limit, batch_size):
            return super().to_table(
                columns, offset=offset, limit=limit, batch_size=batch_size
            )

        def to_batches(self, columns, batch_size, filter):
            return super().to_batches(columns, filter=filter, batch_size=batch_size)

    lance.write_dataset(pa.table({"id": range(6)}), tmp_path)
    batches = maybe_sample(Dataset(tmp_path), n, ["id"], filt=filt, with_row_id=False)
    assert pa.Table.from_batches(batches).num_rows == n


def test_filtered_sample_with_expression_projection(tmp_path):
    ds = lance.write_dataset(
        pa.table({"id": [None, None, 7]}), tmp_path, max_rows_per_file=2
    )
    columns = {"id": "coalesce(id, 0)"}
    filt = "id is not null"
    assert list(maybe_sample(ds, 0, columns, filt=filt)) == []
    with pytest.raises(NotImplementedError, match="requires column names"):
        list(maybe_sample(ds, 2, columns, filt=filt))
    full = pa.Table.from_batches(list(maybe_sample(ds, 3, columns, filt=filt)))
    assert full["id"].to_pylist() == [7]


def test_torch_dataset_preserves_prefetch_rows_and_rng(
    write_multifragment_dataset, preserve_numpy_state, monkeypatch
):
    pytest.importorskip("torch")
    from lance.torch.data import LanceDataset as TorchDataset

    rows, n, batch_size, max_takes = 101, 17, 5, 8
    dataset = write_multifragment_dataset(
        pa.table({"id": np.arange(rows, dtype=np.int64)}), "torch_sample.lance"
    )
    _patch_small_torch_sampler(monkeypatch, max_takes)
    np.random.seed(1618)
    expected, source_states = _current_stratified_batches(
        rows, n, batch_size, max_takes
    )
    np.random.seed(1618)
    batches, states = [], []
    for batch in TorchDataset(
        dataset,
        batch_size=batch_size,
        columns=["id"],
        samples=n,
        auto_detect_rank=False,
    ):
        batches.append(batch.tolist())
        states.append(_copy_numpy_state())
    assert batches == expected and list(map(len, batches)) == [6, 7, 4]
    prefetched_states = [source_states[1], source_states[2], source_states[2]]
    for actual, reference in zip(states, prefetched_states):
        _assert_numpy_state(actual, reference)


def test_sample_init_skips_nonfinite_rows_without_draining_prefetch(
    monkeypatch, preserve_numpy_state, write_multifragment_dataset
):
    pytest.importorskip("torch")
    from lance.torch.data import LanceDataset as TorchDataset
    from lance.vector import _sample_init_centroids

    rows, n, batch_size, max_takes, k = 101, 17, 5, 8, 5
    ids = np.arange(rows, dtype=np.float32)
    vectors = np.column_stack((ids, ids + 1000))
    vectors[:30] = np.nan
    dataset = write_multifragment_dataset(
        pa.table({"vec": pa.FixedSizeListArray.from_arrays(vectors.reshape(-1), 2)}),
        "nonfinite_sample.lance",
    )
    _patch_small_torch_sampler(monkeypatch, max_takes)
    np.random.seed(5772)
    expected, states = _current_stratified_batches(rows, n, batch_size, max_takes)
    valid_ids = [row for batch in expected[:2] for row in batch if row >= 30][:k]
    np.random.seed(5772)
    torch_dataset = TorchDataset(
        dataset,
        batch_size=batch_size,
        columns=["vec"],
        samples=n,
        auto_detect_rank=False,
    )
    centroids = _sample_init_centroids(torch_dataset, k, filter_nan=True)
    np.testing.assert_allclose(centroids.numpy(), vectors[valid_ids])
    assert np.isfinite(centroids.numpy()).all()
    _assert_numpy_state(np.random.get_state(), states[2])


@pytest.mark.parametrize(
    "max_takes,filt",
    [(8, None), (3, None), (3, "id IS NOT NULL")],
    ids=["uniform", "stratified", "filtered"],
)
def test_maybe_sample_preserves_snapshot(
    write_multifragment_dataset,
    preserve_numpy_state,
    preserve_random_state,
    max_takes,
    filt,
):
    ds = write_multifragment_dataset(
        pa.table({"id": range(12)}), "sample.lance", max_rows_per_file=4
    )

    def sample():
        return maybe_sample(ds, 6, "id", batch_size=2, max_takes=max_takes, filt=filt)

    batches = sample()
    first = next(batches)
    ds.update({"id": "id + 100"})
    current = pa.Table.from_batches([first, *batches])["id"].to_pylist()
    fresh = pa.Table.from_batches(list(sample()))["id"].to_pylist()
    assert len(set(current)) == len(set(fresh)) == 6
    assert max(current) < 12
    assert min(fresh) >= 100


def test_maybe_sample_counts_the_same_snapshot(
    write_multifragment_dataset, preserve_numpy_state, monkeypatch
):
    ds = write_multifragment_dataset(
        pa.table({"id": range(12)}), "sample.lance", max_rows_per_file=4
    )
    original_len = lance.LanceDataset.__len__

    def delete_after_count(dataset):
        monkeypatch.setattr(lance.LanceDataset, "__len__", original_len)
        count = original_len(dataset)
        ds.delete("id >= 2")
        return count

    monkeypatch.setattr(lance.LanceDataset, "__len__", delete_after_count)
    batches = list(maybe_sample(ds, 6, "id", batch_size=2, max_takes=3))
    assert len(ds) == 2
    assert pa.Table.from_batches(batches).num_rows == 6


def test_maybe_sample_preserves_projection_nulls_and_deletions(
    write_multifragment_dataset, preserve_numpy_state
):
    rows, n, batch_size, max_takes = 101, 13, 5, 4
    nullable = pa.array([None] * rows, type=pa.int64())
    dataset = write_multifragment_dataset(
        pa.table({"id": np.arange(rows, dtype=np.int64), "nullable": nullable}),
        "deleted_nulls.lance",
        max_rows_per_file=17,
    )
    dataset.delete("id % 7 = 0")
    visible = dataset.to_table(columns=["id", "nullable"])
    visible_ids = visible["id"].to_pylist()
    visible_nullable = visible["nullable"].to_pylist()
    rows = len(dataset)

    np.random.seed(5772)
    expected, states = _current_stratified_batches(rows, n, batch_size, max_takes)
    expected_ids = [[visible_ids[index] for index in batch] for batch in expected]
    expected_nullable = [
        [visible_nullable[index] for index in batch] for batch in expected
    ]

    recorded_dataset = _RecordingDataset(dataset)
    np.random.seed(5772)
    actual = list(
        maybe_sample(
            recorded_dataset,
            n,
            {"sampled_id": "id", "nullable_alias": "nullable"},
            batch_size=batch_size,
            max_takes=max_takes,
        )
    )

    assert [batch["sampled_id"].to_pylist() for batch in actual] == expected_ids
    assert [
        batch["nullable_alias"].to_pylist() for batch in actual
    ] == expected_nullable
    assert [batch.num_rows for batch in actual] == list(map(len, expected))
    assert sum(batch.num_rows for batch in actual) == n
    assert all(value is None for batch in expected_nullable for value in batch)
    assert all(size <= 8192 for size in recorded_dataset.take_sizes)
    _assert_numpy_state(np.random.get_state(), states[-1])


def test_maybe_sample_keeps_small_sample_path_when_max_takes_exceeds_rows(
    write_multifragment_dataset, preserve_numpy_state
):
    rows, n, max_takes, seed = 23, 5, 32, 1618
    dataset = _RecordingDataset(
        write_multifragment_dataset(
            pa.table({"id": np.arange(rows, dtype=np.int64)}),
            "small_sample.lance",
            max_rows_per_file=7,
        )
    )
    np.random.seed(seed)
    expected = list(maybe_sample(dataset, n, ["id"], batch_size=n, max_takes=max_takes))
    expected_state = _copy_numpy_state()
    np.random.seed(seed)

    actual = list(maybe_sample(dataset, n, ["id"], batch_size=n, max_takes=max_takes))

    assert actual == expected
    ids = actual[0]["id"].to_pylist()
    assert len(ids) == len(set(ids)) == n
    assert all(0 <= row < rows for row in ids)
    assert dataset.take_sizes == [n, n]
    _assert_numpy_state(np.random.get_state(), expected_state)


class _VirtualDataset:
    def __init__(self, rows):
        self.rows = rows
        self.take_sizes = []

    def __len__(self):
        return self.rows

    def take(self, indices, columns=None):
        assert columns == ["id"]
        self.take_sizes.append(len(indices))
        return pa.table({"id": pa.array(indices, type=pa.int64())})


@pytest.mark.parametrize(
    "rows", [100, 10_000_000, 2**31 - 1, 2**31, 2**31 + 1, 2**31 + 2]
)
@pytest.mark.parametrize("n,max_takes", [(0, 32), (1, 32), (32, 32), (2, 1)])
def test_maybe_sample_virtual_dataset_windows_width(
    rows, n, max_takes, preserve_numpy_state, monkeypatch
):
    original_randint = np.random.randint

    # Emulate Windows' default integer width on every platform.
    def randint(low, high, dtype=np.int32):
        return original_randint(low, high, dtype=dtype)

    monkeypatch.setattr(np.random, "randint", randint)
    dataset = _VirtualDataset(rows)
    np.random.seed(1618)
    batches = list(maybe_sample(dataset, n, "id", batch_size=7, max_takes=max_takes))
    state = _copy_numpy_state()
    np.random.seed(1618)
    assert (
        list(maybe_sample(dataset, n, "id", batch_size=7, max_takes=max_takes))
        == batches
    )
    _assert_numpy_state(np.random.get_state(), state)

    ids = [row for batch in batches for row in batch["id"].to_pylist()]
    assert len(ids) == len(set(ids)) == n
    assert all(0 <= row < rows for row in ids)
    expected_sizes = [min(7, n - start) for start in range(0, n, 7)]
    assert [batch.num_rows for batch in batches] == expected_sizes
    assert dataset.take_sizes == expected_sizes * 2


def test_maybe_sample_small_uniform_samples(monkeypatch):
    dataset = _VirtualDataset(4)
    counts = Counter()
    # Enumerate every draw, collision, and output order for a two-row sample.
    for first, second, reverse in product(range(3), range(4), (False, True)):
        steps = iter(zip((first, second), (3, 4)))

        def randint(low, high, dtype):
            draw, expected_high = next(steps)
            assert (low, high) == (0, expected_high)
            assert dtype == np.int64
            return draw

        monkeypatch.setattr(np.random, "randint", randint)
        monkeypatch.setattr(
            np.random, "shuffle", lambda values: values.reverse() if reverse else None
        )
        batch = list(maybe_sample(dataset, 2, "id", batch_size=2))[0]
        counts[tuple(batch["id"].to_pylist())] += 1
    assert counts == Counter({sample: 2 for sample in permutations(range(4), 2)})


def test_maybe_sample_rejects_negative_sample_size():
    with pytest.raises(ValueError, match="n must be non-negative, got -1"):
        list(maybe_sample(_VirtualDataset(10), -1, "id"))


@pytest.mark.parametrize("max_takes", [-1, 0])
@pytest.mark.parametrize("n", [0, 3, 10, 11])
@pytest.mark.parametrize("filt", [None, "id is not null"])
def test_maybe_sample_rejects_nonpositive_max_takes(
    write_multifragment_dataset, max_takes, n, filt
):
    dataset = write_multifragment_dataset(
        pa.table({"id": range(10)}), "invalid_max_takes.lance", max_rows_per_file=5
    )
    with pytest.raises(
        ValueError, match=f"max_takes must be positive, got {max_takes}"
    ):
        list(maybe_sample(dataset, n, "id", max_takes=max_takes, filt=filt))


@pytest.mark.parametrize("n", [100, 3000, 4095])
def test_sample_dataset_returns_n_rows(tmp_path: Path, n: int):
    ds = lance.write_dataset(pa.table({"id": range(10000)}), tmp_path / "data.lance")

    batches = list(maybe_sample(ds, n, ["id"], max_takes=32))

    ids = pa.concat_arrays([batch["id"] for batch in batches]).to_pylist()
    assert len(ids) == n
    assert len(set(ids)) == n
    # Samples are spread over the whole dataset, not just its head.
    assert max(ids) >= 10000 - 10000 // 32


@pytest.mark.parametrize("legacy", [False, True], ids=["sampler", "legacy-iterator"])
@pytest.mark.parametrize("computed", [False, True], ids=["plain", "expression"])
def test_batch_shard_preserves_snapshot(tmp_path, legacy, computed):
    ds = lance.write_dataset(pa.table({"id": range(8)}), tmp_path)
    columns = {"id": "id + 0"} if computed else ["id"]
    if legacy:
        from lance._dataset.sharded_batch_iterator import ShardedBatchIterator

        with pytest.warns(UserWarning, match="deprecated"):
            shard = ShardedBatchIterator(
                ds, 0, 2, columns=columns, batch_size=2, granularity="batch"
            )

        def batches():
            return iter(shard)
    else:
        sampler = ShardedBatchSampler(0, 2)

        def batches():
            return sampler(ds, batch_size=2, columns=columns)

    current = batches()
    assert next(current)["id"].to_pylist() == [0, 1]
    ds.update({"id": "id + 100"})
    assert next(current)["id"].to_pylist() == [4, 5]
    assert list(current) == []
    assert pa.Table.from_batches(list(batches()))["id"].to_pylist() == [
        100,
        101,
        104,
        105,
    ]


def test_sample_empty_projection(tmp_path, preserve_numpy_state):
    lance.write_dataset(pa.table({"id": range(10)}), tmp_path)
    view = lance.dataset(tmp_path, default_scan_options={"limit": 5})
    batches = list(maybe_sample(view, 3, [], batch_size=2))
    assert sum(map(len, batches)) == 3
    assert all(batch.num_columns == 0 and len(batch) <= 2 for batch in batches)


@pytest.mark.parametrize("max_takes", [1, 100])
def test_maybe_sample_saved_window(tmp_path, max_takes, preserve_numpy_state):
    uri = tmp_path / "data.lance"
    lance.write_dataset(pa.table({"id": range(50)}), uri, max_rows_per_file=5)
    ds = lance.dataset(
        uri, default_scan_options={"filter": "id % 2 = 0", "offset": 4, "limit": 20}
    )
    eligible = set(ds.to_table()["id"].to_pylist())
    np.random.seed(29)
    batches = list(
        maybe_sample(
            ds,
            8,
            {"feature": "id * 2"},
            max_takes=max_takes,
            batch_size=3,
            with_row_id=True,
        )
    )
    result = pa.Table.from_batches(batches)
    ids = [value // 2 for value in result["feature"].to_pylist()]
    assert len(ids) == len(set(ids)) == 8
    assert set(ids) <= eligible
    assert all(0 < len(batch) <= 3 for batch in batches)
    assert ds.take_row_ids(result["_rowid"], columns=["id"])["id"].to_pylist() == ids


@pytest.mark.parametrize("columns", [["id"], {"id": "id"}])
@pytest.mark.parametrize("randomize", [False, True])
@pytest.mark.parametrize("scope", ["filter", "fragments", "slices", "window", "empty"])
def test_batch_sampler_reads_only_saved_scan(tmp_path, scope, randomize, columns):
    uri = tmp_path / "data.lance"
    ds = lance.write_dataset(pa.table({"id": range(40)}), uri, max_rows_per_file=7)
    ds.delete("id % 5 = 0")
    fragments = ds.get_fragments()
    options = {
        "filter": {"filter": "id >= 11 AND id % 2 = 1"},
        "fragments": {"fragments": [fragments[1], fragments[4]]},
        "slices": {
            "fragment_slices": [lance.FragmentSlice(fragments[2].fragment_id, 1, 5)]
        },
        "window": {"offset": 5, "limit": 17},
        "empty": {"fragments": []},
    }[scope]
    view = lance.dataset(uri, default_scan_options=options)
    selected = view.to_table(columns=["id"])["id"].to_pylist()

    seen = []
    for rank in range(2):
        sampler = ShardedBatchSampler(rank, 2, randomize=randomize, seed=3)
        batches = [
            batch["id"].to_pylist()
            for batch in sampler(view, batch_size=3, columns=columns)
        ]
        # Each batch still holds consecutive rows of the saved scan.
        expected = [
            selected[start : start + 3] for start in range(rank * 3, len(selected), 6)
        ]
        assert sorted(batches) == expected
        seen.extend(row for batch in batches for row in batch)
    assert sorted(seen) == selected


@pytest.mark.parametrize("option", ["row_addr_allowlist", "row_addr_blocklist"])
def test_samplers_read_only_saved_row_addrs(tmp_path, option):
    uri = tmp_path / "data.lance"
    ds = lance.write_dataset(pa.table({"id": range(12)}), uri, max_rows_per_file=5)
    addrs = ds.to_table(columns=["_rowaddr"])["_rowaddr"].to_pylist()
    mask = serialize_row_addrs([addrs[1], addrs[4], addrs[7]])
    view = lance.dataset(uri, default_scan_options={option: mask})
    selected = view.to_table(columns=["id"])["id"].to_pylist()
    assert (selected == [1, 4, 7]) == (option == "row_addr_allowlist")

    batches = ShardedBatchSampler(0, 1)(view, batch_size=2, columns=["id"])
    assert [row for batch in batches for row in batch["id"].to_pylist()] == selected
    for n in (2, 12):
        sample = pa.Table.from_batches(maybe_sample(view, n, ["id"]))
        rows = sample["id"].to_pylist()
        assert len(rows) == min(n, len(selected))
        assert set(rows) <= set(selected)


def test_batch_sampler_saved_scan_even_batches_and_row_ids(tmp_path):
    uri = tmp_path / "data.lance"
    lance.write_dataset(pa.table({"id": range(40)}), uri, max_rows_per_file=7)
    view = lance.dataset(uri, default_scan_options={"filter": "id >= 20"})
    row_ids = view.to_table(columns=["id"], with_row_id=True).to_pydict()

    ranks = []
    for rank in range(2):
        sampler = ShardedBatchSampler(rank, 2, even_batches=False)
        ranks.append(
            list(sampler(view, batch_size=4, columns=["id"], with_row_id=True))
        )
    # 20 rows make 5 batches, so the incomplete last group is dropped.
    assert [len(batches) for batches in ranks] == [2, 2]
    rows = pa.Table.from_batches(ranks[0] + ranks[1]).sort_by("id").to_pydict()
    assert rows == {name: values[:16] for name, values in row_ids.items()}


@pytest.mark.parametrize("rank", [0, 1])
def test_fragment_sampler_shards_only_saved_fragments(tmp_path, rank):
    uri = tmp_path / "data.lance"
    ds = lance.write_dataset(pa.table({"id": range(8)}), uri, max_rows_per_file=2)
    fragments = ds.get_fragments()[1::2]
    view = lance.dataset(uri, default_scan_options={"fragments": fragments})
    sampler = ShardedFragmentSampler(rank, 2)
    assert [
        row
        for batch in sampler(view, columns=["id"])
        for row in batch["id"].to_pylist()
    ] == fragments[rank].to_table()["id"].to_pylist()


@pytest.mark.parametrize(
    "options",
    [
        {"limit": 15},
        {"offset": 25},
        {"filter": "id % 3 != 0", "offset": 4, "limit": 12},
        {"nearest": {"column": "vec", "q": [0.0, 1.0], "k": 5}},
        {"full_text_query": "cat", "limit": 4},
    ],
)
@pytest.mark.parametrize("filter", [None, "id >= 2"])
@pytest.mark.parametrize("world_size", [2, 3])
@pytest.mark.parametrize("randomize", [False, True])
def test_fragment_sampler_shards_saved_window_and_search(
    tmp_path, options, filter, world_size, randomize
):
    uri = tmp_path / "data.lance"
    data = pa.table(
        {
            "id": range(40),
            "vec": pa.FixedSizeListArray.from_arrays(np.arange(80, dtype="float32"), 2),
            "text": ["cat" if i % 3 == 0 else "dog" for i in range(40)],
        }
    )
    ds = lance.write_dataset(data, uri, max_rows_per_file=10)
    ds.create_scalar_index("text", "INVERTED")
    ds.delete("id = 1 OR id = 27")
    view = lance.dataset(uri, default_scan_options=options)
    # A whole-scan read, as with a single rank.
    expected = view.to_table(columns=["id"], filter=filter)

    batches = []
    for rank in range(world_size):
        sampler = ShardedFragmentSampler(rank, world_size, randomize=randomize)
        batches += list(sampler(view, columns=["id"], filter=filter, batch_size=4))
    assert all(batch.schema == expected.schema for batch in batches)
    ids = [i for batch in batches for i in batch["id"].to_pylist()]
    # Every row of the saved scan exactly once, and no other rows.
    assert Counter(ids) == Counter(expected["id"].to_pylist())


def _sharded_ids(view, world_size, randomize=False, **kwargs):
    return [
        i
        for rank in range(world_size)
        for batch in ShardedFragmentSampler(rank, world_size, randomize=randomize)(
            view, **kwargs
        )
        for i in batch["id"].to_pylist()
    ]


def test_fragment_sampler_saved_window_keeps_deleted_rows(tmp_path):
    ds = lance.write_dataset(pa.table({"id": range(8)}), tmp_path, max_rows_per_file=2)
    ds.delete("id IN (1, 5)")
    view = lance.dataset(
        tmp_path, default_scan_options={"offset": 0, "include_deleted_rows": True}
    )
    expected = view.to_table(columns=["id"], with_row_id=True)["id"].to_pylist()
    actual = _sharded_ids(view, 2, columns=["id"], with_row_id=True)
    assert Counter(actual) == Counter(expected)


def test_fragment_sampler_saved_window_ignores_projected_address(tmp_path):
    lance.write_dataset(pa.table({"id": range(8)}), tmp_path, max_rows_per_file=2)
    view = lance.dataset(tmp_path, default_scan_options={"offset": 0})
    columns = {"_rowaddr": "_rowaddr + _rowaddr", "id": "id"}
    expected = view.to_table(columns=columns)["id"].to_pylist()
    actual = _sharded_ids(view, 2, columns=columns)
    assert Counter(actual) == Counter(expected)


def test_fragment_sampler_single_shuffled_rank_keeps_saved_window(tmp_path):
    lance.write_dataset(pa.table({"id": range(8)}), tmp_path, max_rows_per_file=2)
    view = lance.dataset(tmp_path, default_scan_options={"limit": 3})
    expected = view.to_table(columns=["id"])["id"].to_pylist()
    # Seed 0 moves fragment 0 away from the front of the order.
    actual = _sharded_ids(view, 1, randomize=True, columns=["id"])
    assert sorted(actual) == sorted(expected)


@pytest.mark.parametrize("limit", [1, 3, None])
def test_fragment_sampler_saved_window_with_repeated_fragment(tmp_path, limit):
    ds = lance.write_dataset(pa.table({"id": range(8)}), tmp_path, max_rows_per_file=2)
    a, b, c, _ = ds.get_fragments()
    options = {"fragments": [a, a, b, c], "offset": 0}
    if limit is not None:
        options["limit"] = limit
    view = lance.dataset(tmp_path, default_scan_options=options)
    expected = view.to_table(columns=["id"])["id"].to_pylist()
    actual = _sharded_ids(view, 2, columns=["id"])
    assert Counter(actual) == Counter(expected)


@pytest.mark.parametrize("window", [{"limit": 7}, {"offset": 390}])
def test_fragment_sampler_saved_window_of_unordered_scan(tmp_path, window):
    # An unordered legacy scan can pick a different window each time it runs,
    # so the ranks must all read the scan in order to agree on its rows.
    lance.write_dataset(
        pa.table({"id": range(400)}),
        tmp_path,
        max_rows_per_file=40,
        data_storage_version="legacy",
    )
    view = lance.dataset(
        tmp_path, default_scan_options={**window, "scan_in_order": False}
    )
    expected = view.to_table(columns=["id"], scan_in_order=True)["id"].to_pylist()
    for _ in range(20):
        actual = _sharded_ids(view, 3, columns=["id"], batch_size=7)
        assert Counter(actual) == Counter(expected)


@pytest.mark.parametrize("search", ["nearest", "full_text_query", "full_text_search"])
def test_maybe_sample_saved_search(tmp_path, search, preserve_numpy_state):
    data = pa.table(
        {
            "id": range(20),
            "text": ["cat"] * 4 + ["dog"] * 16,
            "vec": pa.FixedSizeListArray.from_arrays(np.arange(40, dtype="float32"), 2),
        }
    )
    dataset = lance.write_dataset(data, tmp_path)
    if search == "nearest":
        query = {"column": "vec", "q": np.array([0, 1], dtype="float32"), "k": 4}
    else:
        dataset.create_scalar_index("text", "INVERTED")
        query = {"query": "cat", "columns": ["text"]}
    view = lance.dataset(tmp_path, default_scan_options={search: query})

    # Fewer matches than requested, but fewer requested than the table contains.
    batches = list(maybe_sample(view, 10, "id", batch_size=2))
    assert sorted(pa.Table.from_batches(batches)["id"].to_pylist()) == [0, 1, 2, 3]


def test_saved_nearest_shards(tmp_path):
    data = pa.table(
        {
            "id": range(20),
            "vec": pa.FixedSizeListArray.from_arrays(np.arange(40, dtype="float32"), 2),
        }
    )
    lance.write_dataset(data, tmp_path)
    query = {"column": "vec", "q": np.array([38, 39], dtype="float32"), "k": 5}
    view = lance.dataset(tmp_path, default_scan_options={"nearest": query})
    ranks = []
    for rank in range(2):
        sampler = ShardedBatchSampler(rank, 2)
        ranks.append(
            [b["id"].to_pylist() for b in sampler(view, columns=["id"], batch_size=2)]
        )
    assert ranks == [[[19, 18], [15]], [[17, 16]]]


@pytest.mark.parametrize("randomize", [False, True])
def test_dataset_sample_reads_only_saved_scan(
    tmp_path, randomize, preserve_random_state, preserve_numpy_state
):
    uri = tmp_path / "data.lance"
    lance.write_dataset(pa.table({"id": range(80)}), uri, max_rows_per_file=7)
    view = lance.dataset(
        uri, default_scan_options={"filter": "id % 2 = 0", "offset": 4, "limit": 20}
    )
    eligible = view.to_table()["id"].to_pylist()

    np.random.seed(7)
    ids = view.sample(8, randomize_order=randomize)["id"].to_pylist()
    assert len(ids) == 8 and len(set(ids)) == 8 and set(ids) <= set(eligible)
    # A sample of the scan, not its first rows.
    assert sorted(ids) != eligible[:8]
    assert (ids == sorted(ids)) != randomize

    # Asking for every row must return the scan, not 20 positions in the table.
    full = view.sample(20, columns={"twice": "id * 2"}, randomize_order=randomize)
    assert full.column_names == ["twice"]
    assert sorted(full["twice"].to_pylist()) == [2 * i for i in eligible]
    if randomize:
        assert full["twice"].to_pylist() != [2 * i for i in eligible]
    else:
        assert view.sample(20, randomize_order=False).equals(view.to_table())


@pytest.mark.parametrize(
    "stable_ids,coverage,binary_kind",
    [
        (False, "none", "binary"),
        (True, "none", "large_binary"),
        (False, "full", "fixed_binary"),
        (True, "full", "binary"),
        (False, "partial", "large_binary"),
        (True, "partial", "fixed_binary"),
    ],
)
def test_dataset_ordered_saved_sample_reads_selected_binary(
    tmp_path, stable_ids, coverage, binary_kind, preserve_numpy_state
):
    rows, width = 128, 32 * 1024
    values = np.random.default_rng(5).integers(
        0, 256, size=(rows, width), dtype=np.uint8
    )
    payload_type = {
        "binary": pa.binary(),
        "large_binary": pa.large_binary(),
        "fixed_binary": pa.binary(width),
    }[binary_kind]
    payload = pa.array(
        [None if i % 11 == 0 else values[i].tobytes() for i in range(rows)],
        type=payload_type,
    )
    schema = pa.schema(
        [
            pa.field("id", pa.int32()),
            pa.field("label", pa.int32()),
            pa.field("payload", payload_type, metadata={b"purpose": b"image"}),
        ],
        metadata={b"dataset": b"annotations"},
    )
    data = pa.Table.from_arrays(
        [
            pa.array(range(rows), type=pa.int32()),
            pa.array(np.arange(rows, dtype=np.int32) % 2),
            payload,
        ],
        schema=schema,
    )
    ds = lance.write_dataset(
        data.slice(0, 64) if coverage == "partial" else data,
        tmp_path,
        max_rows_per_file=32,
        enable_stable_row_ids=stable_ids,
        data_storage_version="2.2",
    )
    if coverage != "none":
        ds.create_scalar_index("label", "BITMAP")
    if coverage == "partial":
        ds = lance.write_dataset(
            data.slice(64), tmp_path, mode="append", max_rows_per_file=32
        )
    ds.delete("id IN (7, 51, 100)")

    view = lance.dataset(
        tmp_path,
        default_scan_options={
            "filter": "label = 1 AND id >= 5",
            "columns": ["id", "payload"],
        },
    )
    view.io_stats_incremental()
    full = view.to_table()
    full_bytes = view.io_stats_incremental().read_bytes
    n = 4
    # Independently choose the smallest seeded random priorities in scan order.
    np.random.seed(7)
    priorities = np.random.random(len(full))
    expected = full.take(np.sort(np.argpartition(priorities, n - 1)[:n]))
    expected_state = _copy_numpy_state()

    np.random.seed(7)
    view.io_stats_incremental()
    sample = view.sample(n, randomize_order=False)
    sample_bytes = view.io_stats_incremental().read_bytes
    assert sample.equals(expected, check_metadata=True)
    _assert_numpy_state(_copy_numpy_state(), expected_state)
    assert sample_bytes * 4 < full_bytes
    assert sample["payload"].null_count > 0

    # Explicit physical columns replace the saved projection without changing it.
    np.random.seed(7)
    reordered = view.sample(n, columns=["payload", "id"], randomize_order=False)
    assert reordered.equals(expected.select(["payload", "id"]), check_metadata=True)
    assert view.to_table().column_names == ["id", "payload"]
    assert view.sample(0, randomize_order=False).schema.equals(
        full.schema, check_metadata=True
    )
    assert view.sample(len(full), randomize_order=False).equals(
        full, check_metadata=True
    )

    # Keep the default shuffled scan and its original batch-dependent ordering.
    np.random.seed(7)
    view.io_stats_incremental()
    shuffled = view.sample(n)
    shuffled_bytes = view.io_stats_incremental().read_bytes
    assert shuffled.sort_by("id").equals(expected, check_metadata=True)
    assert shuffled_bytes > full_bytes // 2

    # A later append must not change the snapshot used to select and fetch rows.
    if stable_ids and coverage == "partial":
        version = view.version
        extra = pa.Table.from_arrays(
            [
                pa.array([rows], type=pa.int32()),
                pa.array([1], type=pa.int32()),
                payload.slice(0, 1),
            ],
            schema=schema,
        )
        newer = lance.write_dataset(extra, tmp_path, mode="append")
        assert newer.version > version
        np.random.seed(7)
        assert view.sample(n, randomize_order=False).equals(
            expected, check_metadata=True
        )


@pytest.mark.parametrize("projection_kind", ["computed", "window", "row_id"])
def test_dataset_ordered_sample_binary_special_scan_fallback(
    tmp_path, projection_kind, preserve_numpy_state
):
    rows, width = 32, 8 * 1024
    values = np.random.default_rng(9).integers(
        0, 256, size=(rows, width), dtype=np.uint8
    )
    data = pa.table(
        {"id": range(rows), "payload": pa.array([v.tobytes() for v in values])}
    )
    lance.write_dataset(data, tmp_path, max_rows_per_file=8)
    defaults = {"filter": "id % 2 = 0"}
    columns = None
    if projection_kind == "computed":
        columns = {"twice": "id * 2", "payload": "payload"}
    elif projection_kind == "window":
        defaults["offset"] = 2
        defaults["limit"] = 8
    else:
        defaults["with_row_id"] = True
    view = lance.dataset(tmp_path, default_scan_options=defaults)
    view.io_stats_incremental()
    full = view.to_table(columns=columns)
    full_bytes = view.io_stats_incremental().read_bytes

    np.random.seed(5)
    priorities = np.random.random(len(full))
    expected = full.take(np.sort(np.argpartition(priorities, 1)[:2]))
    expected_state = _copy_numpy_state()
    np.random.seed(5)
    view.io_stats_incremental()
    actual = view.sample(2, columns=columns, randomize_order=False)
    assert actual.equals(expected, check_metadata=True)
    assert view.io_stats_incremental().read_bytes > full_bytes // 2
    _assert_numpy_state(_copy_numpy_state(), expected_state)


def test_dataset_sample_saved_scan_arguments(tmp_path, preserve_numpy_state):
    lance.write_dataset(pa.table({"id": range(80), "x": range(80)}), tmp_path)
    view = lance.dataset(tmp_path, default_scan_options={"filter": "id < 20"})

    listed = view.sample(3, columns=["id"])
    assert (listed.num_rows, listed.column_names) == (3, ["id"])
    counted = view.sample(3, columns=[], io_parallelism=1)
    assert (counted.num_rows, counted.column_names) == (3, [])
    nothing = view.sample(0)
    assert nothing.num_rows == 0 and nothing.schema == view.schema
    only_id = view.sample(0, columns=["id"])
    assert only_id.num_rows == 0 and only_id.column_names == ["id"]

    for too_many in (21, -1):
        with pytest.raises(ValueError, match="Sample larger than population"):
            view.sample(too_many)
    with pytest.raises(TypeError, match="unexpected keyword argument 'limit'"):
        view.sample(1, limit=1)
    with pytest.raises(ValueError, match="io_parallelism must be greater than 0"):
        view.sample(1, io_parallelism=0)

    # Explicit columns replace saved ones, whichever form each takes.
    twice = {"twice": "id * 2"}
    narrow = lance.dataset(
        tmp_path, default_scan_options={"filter": "id < 20", "columns": ["x"]}
    )
    computed = narrow.sample(20, columns=twice, randomize_order=False)
    assert computed.to_pydict() == {"twice": [2 * i for i in range(20)]}
    empty = narrow.sample(0, columns=twice)
    assert empty.num_rows == 0 and empty.schema == computed.schema
    # The saved options still apply to the caller's dataset.
    assert narrow.to_table().to_pydict() == {"x": list(range(20))}
    saved_dict = lance.dataset(
        tmp_path, default_scan_options={"filter": "id < 20", "columns": twice}
    )
    ids = saved_dict.sample(20, columns=("id",), randomize_order=False)
    assert ids.to_pydict() == {"id": list(range(20))}
    # A replaced scanner is still the one that is sampled.
    narrow.scanner = lance.dataset(tmp_path).scanner
    assert narrow.sample(80, columns=["id"]).num_rows == 80


def test_dataset_sample_saved_search_and_deleted_rows(tmp_path, preserve_numpy_state):
    data = pa.table(
        {
            "id": range(20),
            "vec": pa.FixedSizeListArray.from_arrays(np.arange(40, dtype="float32"), 2),
        }
    )
    dataset = lance.write_dataset(data, tmp_path)
    query = {"column": "vec", "q": np.array([38, 39], dtype="float32"), "k": 5}
    nearest = lance.dataset(tmp_path, default_scan_options={"nearest": query})
    by_distance = [19, 18, 17, 16, 15]
    found = nearest.sample(5, columns=["id"], randomize_order=False)
    assert found["id"].to_pylist() == by_distance
    # Fewer rows than the search returns keep the search order.
    np.random.seed(1)
    some = nearest.sample(3, columns=["id"], randomize_order=False)["id"].to_pylist()
    assert len(some) == 3 and some == [i for i in by_distance if i in some]

    dataset.delete("id < 15")
    deleted = lance.dataset(
        tmp_path,
        default_scan_options={"include_deleted_rows": True, "with_row_id": True},
    )
    # Five rows are live, but the saved scan returns all twenty.
    everything = deleted.sample(20, columns=["id"])
    assert sorted(everything["id"].to_pylist()) == list(range(20))
    assert everything.column_names == ["id", "_rowid"]


_SCANNER_SAMPLERS = ["full", "fragment", "fragment-window", "batch-filter"]


def _scanner_sampler_case(tmp_path, kind, options, **call_kwargs):
    ds = lance.write_dataset(
        pa.table({"id": range(6), "v": range(10, 16)}), tmp_path, max_rows_per_file=2
    )
    ds.delete("id = 1")
    opts = {**options, "limit": 4} if kind == "fragment-window" else options
    view = lance.dataset(tmp_path, default_scan_options=opts)
    filt = "id >= 0" if kind == "batch-filter" else None
    if kind == "full":
        samplers = [FullScanSampler()]
    elif kind == "batch-filter":
        samplers = [ShardedBatchSampler(rank, 2) for rank in range(2)]
    else:
        samplers = [ShardedFragmentSampler(rank, 2) for rank in range(2)]
    batches = [b for s in samplers for b in s(view, filter=filt, **call_kwargs)]
    actual = pa.Table.from_batches(batches).sort_by("id")
    expected = view.to_table(filter=filt, **call_kwargs).sort_by("id")
    return actual, expected


@pytest.mark.parametrize("kind", _SCANNER_SAMPLERS)
def test_samplers_preserve_saved_deleted_rows(tmp_path, kind):
    opts = {"include_deleted_rows": True, "with_row_id": True}
    actual, expected = _scanner_sampler_case(tmp_path, kind, opts)
    assert actual.equals(expected)


@pytest.mark.parametrize("kind", _SCANNER_SAMPLERS)
def test_samplers_keep_saved_row_id(tmp_path, kind):
    opts = {"columns": ["id"], "with_row_id": True}
    actual, expected = _scanner_sampler_case(tmp_path, kind, opts)
    assert actual.equals(expected)


@pytest.mark.parametrize("kind", _SCANNER_SAMPLERS)
def test_samplers_explicit_with_row_id_false_wins(tmp_path, kind):
    opts = {"columns": ["id"], "with_row_id": True}
    actual, expected = _scanner_sampler_case(tmp_path, kind, opts, with_row_id=False)
    assert actual.equals(expected)


@pytest.mark.parametrize("kind", ["unfiltered", "saved-filter", "materialized"])
def test_batch_sampler_saved_columns_and_metadata(tmp_path, kind):
    ds = lance.write_dataset(
        pa.table({"id": range(12), "v": range(100, 112)}),
        tmp_path,
        max_rows_per_file=4,
        enable_stable_row_ids=True,
    )
    ds.delete("id IN (1, 7)")
    base_opts = {"filter": "id >= 2"} if kind == "saved-filter" else {}
    filt = "id >= 2" if kind == "materialized" else None
    materialize = kind == "materialized"

    def collect(view, *, randomize=False, **call_kwargs):
        batches = []
        for rank in range(2):
            sampler = ShardedBatchSampler(
                rank,
                2,
                randomize=randomize,
                seed=7,
                materialize_row_ids=materialize,
            )
            sampler.set_epoch(2)
            batches.extend(sampler(view, filter=filt, batch_size=3, **call_kwargs))
        return batches

    def read_sorted(view, **call_kwargs):
        actual = pa.Table.from_batches(collect(view, **call_kwargs))
        expected = view.to_table(filter=filt, **call_kwargs)
        if actual.num_columns:
            col = "id" if "id" in actual.column_names else actual.column_names[0]
            actual = actual.sort_by(col)
            expected = expected.sort_by(col)
        return actual, expected

    opts = {
        **base_opts,
        "columns": ["id"],
        "with_row_id": True,
        "with_row_address": True,
    }
    view = lance.dataset(tmp_path, default_scan_options=opts)

    for call_kwargs in (
        {},
        {"with_row_id": False},
        {"columns": ["v"]},
        {"columns": []},
    ):
        actual, expected = read_sorted(view, **call_kwargs)
        assert actual.equals(expected)

    expr_actual = pa.Table.from_batches(collect(view, columns={"x": "id * 2"})).sort_by(
        "x"
    )
    expr_expected = (
        lance.dataset(
            tmp_path,
            default_scan_options={k: v for k, v in opts.items() if k != "columns"},
        )
        .to_table(filter=filt, columns={"x": "id * 2"})
        .sort_by("x")
    )
    assert expr_actual.equals(expr_expected)
    assert view._default_scan_options["columns"] == ["id"]

    # Explicit with_row_id=False must not leak _rowid when saved columns is unset.
    all_cols_view = lance.dataset(
        tmp_path,
        default_scan_options={
            **base_opts,
            "with_row_id": True,
            "with_row_address": True,
        },
    )
    actual, expected = read_sorted(all_cols_view, with_row_id=False)
    assert actual.equals(expected)

    # Saved options keep the same order, seeded random choices, and batch sizes.
    plain = lance.dataset(tmp_path, default_scan_options=base_opts) if base_opts else ds
    saved = lance.dataset(
        tmp_path,
        default_scan_options={**base_opts, "columns": ["id"], "with_row_id": True},
    )
    for randomize in (False, True):
        got = collect(saved, randomize=randomize)
        ref = collect(plain, randomize=randomize, columns=["id"], with_row_id=True)
        assert [b.num_rows for b in got] == [b.num_rows for b in ref]
        assert [b.to_pydict() for b in got] == [b.to_pydict() for b in ref]


def test_batch_sampler_materialized_filter_ignores_deleted_rows(tmp_path):
    ds = lance.write_dataset(
        pa.table({"id": range(8), "v": range(10, 18)}), tmp_path, max_rows_per_file=4
    )
    ds.delete("id IN (1, 5)")

    for opts in (
        {"include_deleted_rows": True},
        {"include_deleted_rows": True, "with_row_id": True, "columns": ["id"]},
    ):
        view = lance.dataset(tmp_path, default_scan_options=opts)
        unfiltered = pa.Table.from_batches(
            b
            for rank in range(2)
            for b in ShardedBatchSampler(rank, 2)(view, batch_size=3)
        ).sort_by("id")
        materialized = pa.Table.from_batches(
            b
            for rank in range(2)
            for b in ShardedBatchSampler(rank, 2, materialize_row_ids=True)(
                view, filter="id >= 0", batch_size=3
            )
        ).sort_by("id")
        assert materialized.equals(unfiltered)
        assert materialized["id"].to_pylist() == [0, 2, 3, 4, 6, 7]

    saved = lance.dataset(
        tmp_path,
        default_scan_options={
            "include_deleted_rows": True,
            "with_row_id": True,
            "columns": ["id"],
            "filter": "id >= 2",
        },
    )
    table = pa.Table.from_batches(
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(saved, batch_size=3)
    ).sort_by("id")
    assert table.column_names == ["id", "_rowid"]
    assert table["id"].to_pylist() == [2, 3, 4, 6, 7]


@pytest.mark.parametrize("max_takes", [2, 20], ids=["stratified", "uniform"])
def test_maybe_sample_take_paths_keep_saved_options(
    tmp_path, max_takes, preserve_numpy_state
):
    ds = lance.write_dataset(
        pa.table({"id": range(16), "v": range(100, 116)}),
        tmp_path,
        max_rows_per_file=5,
        enable_stable_row_ids=True,
    )
    ds.delete("id = 1")
    view = lance.dataset(
        tmp_path,
        default_scan_options={
            "columns": ["id"],
            "with_row_id": True,
            "with_row_address": True,
        },
    )
    ref_by_id = {row["id"]: row for row in view.to_table().to_pylist()}

    np.random.seed(42)
    baseline = list(
        maybe_sample(ds, 6, ["id"], batch_size=3, max_takes=max_takes, with_row_id=True)
    )
    np.random.seed(42)
    sampled = list(maybe_sample(view, 6, ["id"], batch_size=3, max_takes=max_takes))
    assert [b.num_rows for b in sampled] == [b.num_rows for b in baseline]
    assert [b["id"].to_pylist() for b in sampled] == [
        b["id"].to_pylist() for b in baseline
    ]
    tbl = pa.Table.from_batches(sampled)
    assert tbl.column_names == ["id", "_rowid", "_rowaddr"]
    assert tbl.to_pylist() == [ref_by_id[i] for i in tbl["id"].to_pylist()]

    override = pa.Table.from_batches(
        list(maybe_sample(view, 6, ["v"], batch_size=3, max_takes=max_takes))
    )
    assert override.column_names == ["v", "_rowid", "_rowaddr"]
    computed = pa.Table.from_batches(
        list(maybe_sample(view, 6, {"x": "id * 2"}, batch_size=3, max_takes=max_takes))
    )
    assert computed.column_names == ["x", "_rowid", "_rowaddr"]


@pytest.mark.parametrize(
    "options",
    [
        pytest.param(
            {"columns": ["id"], "with_row_id": True, "with_row_address": True},
            id="list-and-row-metadata",
        ),
        pytest.param({"columns": ["id"]}, id="list-only"),
        pytest.param({"with_row_id": True}, id="row-id-only"),
        pytest.param({"with_row_address": True}, id="row-address-only"),
        pytest.param({"columns": {"twice": "id * 2"}}, id="dict-only"),
        pytest.param(
            {
                "columns": {"twice": "id * 2"},
                "with_row_id": True,
                "with_row_address": True,
            },
            id="dict-and-row-metadata",
        ),
    ],
)
def test_dataset_sample_whole_dataset_saved_options(
    tmp_path, options, preserve_random_state
):
    ds = lance.write_dataset(
        pa.table({"id": range(12), "v": range(100, 112)}),
        tmp_path,
        max_rows_per_file=4,
        enable_stable_row_ids=True,
    )
    ds.delete("id IN (1, 7)")
    total = len(ds)
    saved_cols = options.get("columns")
    saved_opts = {
        k: dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v
        for k, v in options.items()
    }
    view = lance.dataset(tmp_path, default_scan_options=saved_opts)

    def expected_table(columns=None):
        if isinstance(saved_cols, dict) or (
            isinstance(saved_cols, list) and isinstance(columns, dict)
        ):
            return ds.to_table(
                columns=saved_cols if columns is None else columns,
                with_row_id=bool(options.get("with_row_id")),
                with_row_address=bool(options.get("with_row_address")),
            )
        return view.to_table() if columns is None else view.to_table(columns=columns)

    full_ref = expected_table()
    assert view.sample(total, randomize_order=False).equals(full_ref)

    empty = view.sample(0)
    assert empty.num_rows == 0 and empty.schema.equals(full_ref.schema)

    for randomize_order in (False, True):
        random.seed(42)
        indices = random.sample(range(total), 4)
        if not randomize_order:
            indices = sorted(indices)
        random.seed(42)
        sampled = view.sample(4, randomize_order=randomize_order)
        assert sampled.equals(full_ref.take(indices))

    # Explicit columns override saved columns while keeping saved row metadata.
    for override, ref_cols in (
        (["v"], ["v"]),
        (("v",), ["v"]),
        ([], []),
        ({"x": "id * 2"}, {"x": "id * 2"}),
    ):
        override_ref = expected_table(ref_cols)
        assert view.sample(total, columns=override, randomize_order=False).equals(
            override_ref
        )
        override_empty = view.sample(0, columns=override)
        assert override_empty.num_rows == 0 and override_empty.schema.equals(
            override_ref.schema
        )

    assert view._default_scan_options == options


@pytest.mark.parametrize(
    "options",
    [
        {"with_row_id": True},
        {"with_row_address": True},
        {"with_row_id": True, "with_row_address": True},
    ],
    ids=["with_row_id", "with_row_address", "both"],
)
def test_dataset_sample_whole_dataset_literal_column_names_with_row_metadata(
    tmp_path, options
):
    table = pa.table(
        {
            "a": pa.array([1, 2], type=pa.int64()),
            "`a`": pa.array([10, 20], type=pa.int32()),
            "a`b": pa.array(["x", "y"], type=pa.string()),
            "`_rowaddr`": pa.array([100, 200], type=pa.int32()),
        }
    )
    lance.write_dataset(table, tmp_path, max_rows_per_file=1, max_rows_per_group=1)
    view = lance.dataset(tmp_path, default_scan_options=options)
    expected = view.to_table()
    actual = view.sample(len(view), randomize_order=False)
    assert actual.schema.equals(expected.schema)
    assert actual.equals(expected)


def _substrait_aggregate(table: pa.Table, sql: str) -> bytes:
    from datafusion import SessionContext
    from datafusion.substrait import Plan, Producer

    ctx = SessionContext()
    ctx.register_record_batches("source", [table.to_batches()])
    query = ctx.sql(sql)
    aggregate = query.logical_plan().inputs()[0]
    plan = json.loads(Producer.to_substrait_plan(aggregate, ctx).to_json())
    plan["relations"][0]["root"]["names"] = query.schema().names
    return Plan.from_json(json.dumps(plan)).encode()


def test_dataset_sample_saved_substrait_aggregate(tmp_path, preserve_numpy_state):
    data = pa.table(
        {
            "id": [0, 1, 2, 3, 4, 5],
            "g": [0, 0, 1, 1, 2, 2],
            "value": [10, 20, 30, 40, 50, 60],
        }
    )
    lance.write_dataset(data, tmp_path / "data", max_rows_per_file=2)

    max_agg = _substrait_aggregate(data, "SELECT max(value) AS value FROM source")
    view = lance.dataset(
        tmp_path / "data", default_scan_options={"substrait_aggregate": max_agg}
    )
    expected = view.to_table()
    assert expected.to_pylist() == [{"value": 60}]
    assert view.sample(1).equals(expected)
    assert view.sample(1, randomize_order=False).equals(expected)
    assert view.sample(1, columns=("value",)).equals(expected)
    assert view.sample(1, columns=["value", "value"], randomize_order=False).equals(
        expected
    )
    assert view.sample(1, columns=np.array(["value"]), randomize_order=False).equals(
        expected
    )
    assert view.sample(
        1, columns=np.array(["value", "value"]), randomize_order=False
    ).equals(expected)

    empty_sample = view.sample(0)
    assert empty_sample.num_rows == 0
    assert empty_sample.schema == expected.schema
    for bad_n in (2, -1):
        with pytest.raises(ValueError, match="Sample larger than population"):
            view.sample(bad_n)

    alias_agg = _substrait_aggregate(data, "SELECT max(value) AS total FROM source")
    alias_view = lance.dataset(
        tmp_path / "data", default_scan_options={"substrait_aggregate": alias_agg}
    )
    alias_expected = alias_view.to_table()
    assert alias_view.sample(1).equals(alias_expected)
    assert alias_view.sample(0).schema == alias_expected.schema

    meta_view = lance.dataset(
        tmp_path / "data",
        default_scan_options={
            "substrait_aggregate": max_agg,
            "with_row_id": True,
            "with_row_address": True,
        },
    )
    assert meta_view.sample(1).equals(meta_view.to_table())

    grouped_agg = _substrait_aggregate(
        data, "SELECT g, sum(value) AS total FROM source GROUP BY g"
    )
    grouped_view = lance.dataset(
        tmp_path / "data", default_scan_options={"substrait_aggregate": grouped_agg}
    )
    grouped_expected = grouped_view.to_table().sort_by("g")
    grouped_rows = grouped_expected.to_pylist()
    assert grouped_rows == [
        {"g": 0, "total": 30},
        {"g": 1, "total": 70},
        {"g": 2, "total": 110},
    ]
    partial = grouped_view.sample(2)
    assert partial.num_rows == 2
    assert len({row["g"] for row in partial.to_pylist()}) == 2
    assert all(row in grouped_rows for row in partial.to_pylist())
    assert grouped_view.sample(3).sort_by("g").equals(grouped_expected)
    with pytest.raises(ValueError, match="Sample larger than population"):
        grouped_view.sample(4)

    empty_ds = lance.write_dataset(data.slice(0, 0), tmp_path / "empty")
    cnt_agg = _substrait_aggregate(data, "SELECT count(*) AS value FROM source")
    empty_view = lance.dataset(
        empty_ds.uri, default_scan_options={"substrait_aggregate": cnt_agg}
    )
    assert empty_view.sample(1).to_pylist() == [{"value": 0}]
    assert empty_view.sample(0).num_rows == 0
    assert empty_view.sample(0).schema == empty_view.to_table().schema
    with pytest.raises(ValueError, match="Sample larger than population"):
        empty_view.sample(2)

    class CustomDataset(lance.LanceDataset):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.scanner_calls = 0

        def scanner(self, *args, **kwargs):
            self.scanner_calls += 1
            return super().scanner(*args, **kwargs)

    sub_view = CustomDataset(
        tmp_path / "data", default_scan_options={"substrait_aggregate": max_agg}
    )
    assert sub_view.sample(1).equals(expected)
    assert sub_view.scanner_calls == 1


def test_maybe_sample_saved_substrait_aggregate(tmp_path, preserve_numpy_state):
    data = pa.table(
        {
            "id": [0, 1, 2, 3, 4, 5],
            "g": [0, 0, 1, 1, 2, 2],
            "value": [10, 20, 30, 40, 50, 60],
        }
    )
    lance.write_dataset(data, tmp_path / "data", max_rows_per_file=2)

    max_agg = _substrait_aggregate(data, "SELECT max(value) AS value FROM source")
    view = lance.dataset(
        tmp_path / "data", default_scan_options={"substrait_aggregate": max_agg}
    )
    expected = view.to_table()

    small = pa.Table.from_batches(list(maybe_sample(view, 1, ["value"])))
    assert small.equals(expected)
    assert pa.Table.from_batches(
        list(maybe_sample(view, 1, ["value", "value"]))
    ).equals(expected)
    assert pa.Table.from_batches(list(maybe_sample(view, 1, ("value",)))).equals(
        expected
    )
    assert pa.Table.from_batches(
        list(maybe_sample(view, 1, np.array(["value"])))
    ).equals(expected)
    assert pa.Table.from_batches(
        list(maybe_sample(view, 1, np.array(["value", "value"])))
    ).equals(expected)
    full = pa.Table.from_batches(list(maybe_sample(view, len(data), ["value"])))
    assert full.equals(expected)
    assert list(maybe_sample(view, 0, ["value"])) == []
    assert list(maybe_sample(view, 0, ["value", "value"])) == []

    agg_with_cols = lance.dataset(
        tmp_path / "data",
        default_scan_options={"substrait_aggregate": max_agg, "columns": ["id"]},
    )
    agg_cols_before = dict(agg_with_cols._default_scan_options)
    agg_expr = pa.Table.from_batches(
        list(maybe_sample(agg_with_cols, 1, {"twice": "value * 2"}))
    )
    assert agg_expr.equals(expected)
    assert agg_with_cols._default_scan_options == agg_cols_before
    agg_saved_dict = lance.dataset(
        tmp_path / "data",
        default_scan_options={
            "substrait_aggregate": max_agg,
            "columns": {"twice": "value * 2"},
        },
    )
    agg_dict_before = dict(agg_saved_dict._default_scan_options)
    assert pa.Table.from_batches(
        list(maybe_sample(agg_saved_dict, 1, ["value"]))
    ).equals(expected)
    assert agg_saved_dict._default_scan_options == agg_dict_before
    assert agg_saved_dict.sample(1).to_pylist() == [{"value": 60}]
    assert agg_saved_dict._default_scan_options == agg_dict_before

    alias_agg = _substrait_aggregate(data, "SELECT max(value) AS total FROM source")
    alias_view = lance.dataset(
        tmp_path / "data", default_scan_options={"substrait_aggregate": alias_agg}
    )
    alias_small = pa.Table.from_batches(list(maybe_sample(alias_view, 1, ["value"])))
    assert alias_small.to_pylist() == [{"total": 60}]

    grouped_agg = _substrait_aggregate(
        data, "SELECT g, sum(value) AS total FROM source GROUP BY g"
    )
    grouped_view = lance.dataset(
        tmp_path / "data", default_scan_options={"substrait_aggregate": grouped_agg}
    )
    grouped_expected = grouped_view.to_table().sort_by("g")
    grouped_rows = grouped_expected.to_pylist()
    grouped_small = pa.Table.from_batches(
        list(maybe_sample(grouped_view, 2, ["g", "value"]))
    )
    assert grouped_small.num_rows == 2
    assert len({row["g"] for row in grouped_small.to_pylist()}) == 2
    assert all(row in grouped_rows for row in grouped_small.to_pylist())
    grouped_full = pa.Table.from_batches(
        list(maybe_sample(grouped_view, len(data), ["g", "value"]))
    ).sort_by("g")
    assert grouped_full.equals(grouped_expected)

    empty_ds = lance.write_dataset(data.slice(0, 0), tmp_path / "empty")
    cnt_agg = _substrait_aggregate(data, "SELECT count(*) AS value FROM source")
    empty_view = lance.dataset(
        empty_ds.uri, default_scan_options={"substrait_aggregate": cnt_agg}
    )
    assert list(maybe_sample(empty_view, 0, ["value"])) == []
    empty_one = pa.Table.from_batches(list(maybe_sample(empty_view, 1, ["value"])))
    assert empty_one.to_pylist() == [{"value": 0}]

    # ShardedBatchSampler and ShardedFragmentSampler must keep working when
    # substrait_aggregate is saved (without entering _rowid saved selection).
    batch_tbl = pa.Table.from_batches(
        list(ShardedBatchSampler(0, 1)(view, batch_size=3))
    )
    assert batch_tbl.num_rows == len(data)
    frag_tbl = pa.Table.from_batches(
        list(ShardedFragmentSampler(0, 1)(view, batch_size=3))
    )
    assert frag_tbl.equals(expected)


def test_dataset_sample_saved_order_by(tmp_path, preserve_numpy_state):
    data = pa.table({"id": range(12), "x": [i * 10 for i in range(12)]})
    lance.write_dataset(data, tmp_path / "data", max_rows_per_file=4)
    ordering = [ColumnOrdering("id", ascending=False)]

    view = lance.dataset(tmp_path / "data", default_scan_options={"order_by": ordering})
    np.random.seed(7)
    ordered = view.sample(4, columns=["id"], randomize_order=False)
    ids = ordered["id"].to_pylist()
    assert len(ids) == 4
    assert len(set(ids)) == 4
    assert ids == sorted(ids, reverse=True)

    full = view.sample(len(data), columns=["id"], randomize_order=False)
    assert full["id"].to_pylist() == list(range(11, -1, -1))

    tuple_cols = view.sample(4, columns=("id",), randomize_order=False)
    tuple_ids = tuple_cols["id"].to_pylist()
    assert len(tuple_ids) == 4
    assert tuple_ids == sorted(tuple_ids, reverse=True)

    dup_cols = view.sample(4, columns=["id", "id"], randomize_order=False)
    assert dup_cols.column_names == ["id"]
    dup_ids = dup_cols["id"].to_pylist()
    assert len(dup_ids) == 4
    assert dup_ids == sorted(dup_ids, reverse=True)

    np_cols = view.sample(4, columns=np.array(["id", "id"]), randomize_order=False)
    assert np_cols.column_names == ["id"]
    np_ids = np_cols["id"].to_pylist()
    assert len(np_ids) == 4
    assert np_ids == sorted(np_ids, reverse=True)

    nothing = view.sample(0, randomize_order=False)
    assert nothing.num_rows == 0
    assert nothing.schema == view.schema
    with pytest.raises(ValueError, match="Sample larger than population"):
        view.sample(len(data) + 1, randomize_order=False)

    shuffled = view.sample(4, columns=["id"], randomize_order=True)
    shuffled_ids = shuffled["id"].to_pylist()
    assert len(shuffled_ids) == 4
    assert len(set(shuffled_ids)) == 4
    assert set(shuffled_ids).issubset(set(range(12)))

    narrow = lance.dataset(
        tmp_path / "data",
        default_scan_options={"order_by": ordering, "columns": ["x"]},
    )
    saved_before = dict(narrow._default_scan_options)
    override = narrow.sample(4, columns={"twice": "id * 2"}, randomize_order=False)
    twice_vals = override["twice"].to_pylist()
    assert len(twice_vals) == 4
    assert twice_vals == sorted(twice_vals, reverse=True)
    assert narrow._default_scan_options == saved_before
    assert narrow.to_table().column_names == ["x"]

    meta_view = lance.dataset(
        tmp_path / "data",
        default_scan_options={
            "order_by": ordering,
            "with_row_id": True,
            "with_row_address": True,
        },
    )
    meta_sample = meta_view.sample(4, columns=["id"], randomize_order=False)
    assert meta_sample.column_names == ["id", "_rowid", "_rowaddr"]
    meta_ids = meta_sample["id"].to_pylist()
    assert meta_ids == sorted(meta_ids, reverse=True)

    empty_ds = lance.write_dataset(data.slice(0, 0), tmp_path / "empty")
    empty_view = lance.dataset(
        empty_ds.uri, default_scan_options={"order_by": ordering}
    )
    assert empty_view.sample(0, randomize_order=False).num_rows == 0
    assert empty_view.sample(0, randomize_order=False).schema == empty_view.schema
    with pytest.raises(ValueError, match="Sample larger than population"):
        empty_view.sample(1, randomize_order=False)

    class CustomDataset(lance.LanceDataset):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.scanner_calls = 0

        def scanner(self, *args, **kwargs):
            self.scanner_calls += 1
            return super().scanner(*args, **kwargs)

    sub_view = CustomDataset(
        tmp_path / "data", default_scan_options={"order_by": ordering}
    )
    sub_sample = sub_view.sample(4, columns=["id"], randomize_order=False)
    assert sub_view.scanner_calls == 1
    sub_ids = sub_sample["id"].to_pylist()
    assert len(sub_ids) == 4
    assert sub_ids == sorted(sub_ids, reverse=True)

    sub_calls = []

    class RecordingDataset(lance.LanceDataset):
        def scanner(self, *args, **kwargs):
            sub_calls.append(kwargs.get("columns"))
            return super().scanner(*args, **kwargs)

    sub_narrow = RecordingDataset(
        tmp_path / "data",
        default_scan_options={"order_by": ordering, "columns": ["x"]},
    )
    sub_before = dict(sub_narrow._default_scan_options)
    sub_override = sub_narrow.sample(
        4, columns={"twice": "id * 2"}, randomize_order=False
    )
    assert sub_calls == [{"twice": "id * 2"}]
    sub_twice = sub_override["twice"].to_pylist()
    assert len(sub_twice) == 4
    assert sub_twice == sorted(sub_twice, reverse=True)
    assert sub_narrow._default_scan_options == sub_before

    ordered_saved_dict = lance.dataset(
        tmp_path / "data",
        default_scan_options={"order_by": ordering, "columns": {"twice": "id * 2"}},
    )
    saved_dict_before = dict(ordered_saved_dict._default_scan_options)
    saved_dict_rows = ordered_saved_dict.sample(4, randomize_order=False)
    saved_dict_vals = saved_dict_rows["twice"].to_pylist()
    assert len(saved_dict_vals) == 4
    assert saved_dict_vals == sorted(saved_dict_vals, reverse=True)
    assert ordered_saved_dict.sample(0, randomize_order=False).column_names == ["twice"]
    assert ordered_saved_dict._default_scan_options == saved_dict_before

    sub_saved_dict = RecordingDataset(
        tmp_path / "data",
        default_scan_options={"order_by": ordering, "columns": {"twice": "id * 2"}},
    )
    sub_dict_calls_before = len(sub_calls)
    sub_dict_rows = sub_saved_dict.sample(4, randomize_order=False)
    assert len(sub_calls) == sub_dict_calls_before + 1
    assert sub_dict_rows["twice"].to_pylist() == sorted(
        sub_dict_rows["twice"].to_pylist(), reverse=True
    )

    override_narrow = lance.dataset(
        tmp_path / "data",
        default_scan_options={"order_by": ordering, "columns": ["x"]},
    )
    override_before = dict(override_narrow._default_scan_options)
    ordered_clean = lance.dataset(
        tmp_path / "data", default_scan_options={"order_by": ordering}
    )
    override_calls = 0

    def wrapped_scanner(*args, **kwargs):
        nonlocal override_calls
        override_calls += 1
        # A reentrant scan must still see the caller's saved columns.
        assert override_narrow._default_scan_options == override_before
        assert lance.LanceDataset.scanner(override_narrow).to_table().column_names == [
            "x"
        ]
        return ordered_clean.scanner(*args, **kwargs)

    override_narrow.scanner = wrapped_scanner
    override_result = override_narrow.sample(
        4, columns={"twice": "id * 2"}, randomize_order=False
    )
    assert override_calls == 1
    override_twice = override_result["twice"].to_pylist()
    assert len(override_twice) == 4
    assert override_twice == sorted(override_twice, reverse=True)
    assert override_narrow._default_scan_options == override_before


def test_dataset_sample_subclass_list_override_and_private_slots(tmp_path):
    data = pa.table({"id": range(10), "x": range(10)})
    uri = tmp_path / "data"
    lance.write_dataset(data, uri)

    class PrivateSlotDataset(lance.LanceDataset):
        __slots__ = ("__token",)

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.__token = "t"

        def scanner(self, *args, **kwargs):
            assert self.__token == "t"
            return super().scanner(*args, **kwargs)

    class CountingDataset(lance.LanceDataset):
        calls = 0

        def scanner(self, *args, **kwargs):
            self.calls += 1
            return super().scanner(*args, **kwargs)

    opts = {"filter": "id >= 5", "columns": ["x"]}
    slot_ds = PrivateSlotDataset(uri, default_scan_options=dict(opts))
    assert sorted(slot_ds.sample(5, columns=["id"])["id"].to_pylist()) == [
        5,
        6,
        7,
        8,
        9,
    ]
    assert sorted(slot_ds.sample(5, columns={"y": "id * 2"})["y"].to_pylist()) == [
        10,
        12,
        14,
        16,
        18,
    ]

    cnt_ds = CountingDataset(uri, default_scan_options=dict(opts))
    assert sorted(cnt_ds.sample(5, columns=["id"])["id"].to_pylist()) == [
        5,
        6,
        7,
        8,
        9,
    ]
    assert cnt_ds.calls == 1

    # Underscore-only class names keep double-underscore slots unmangled.
    class _(lance.LanceDataset):
        __slots__ = ("__token",)

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.__token = "u"

        def scanner(self, *args, **kwargs):
            assert self.__token == "u"
            return super().scanner(*args, **kwargs)

    class View(_):
        pass

    u_list_ds = View(uri, default_scan_options=dict(opts))
    assert sorted(u_list_ds.sample(5, columns={"y": "id * 2"})["y"].to_pylist()) == [
        10,
        12,
        14,
        16,
        18,
    ]
    u_dict_opts = {"filter": "id >= 5", "columns": {"y": "id * 2"}}
    u_dict_ds = View(uri, default_scan_options=u_dict_opts)
    assert sorted(u_dict_ds.sample(5, columns=["id"])["id"].to_pylist()) == [
        5,
        6,
        7,
        8,
        9,
    ]


def test_maybe_sample_aggregate_retains_saved_filter(tmp_path):
    # Gatekeeper repro: saved filter keeps even rows (sum 90, not 210).
    data = pa.table({"id": range(6), "value": [10, 20, 30, 40, 50, 60]})
    uri = tmp_path / "gate"
    lance.write_dataset(data, uri, max_rows_per_file=2)
    aggregate = _substrait_aggregate(data, "SELECT sum(value) AS value FROM source")
    view = lance.dataset(
        uri,
        default_scan_options={
            "filter": "id % 2 = 0",
            "columns": {"twice": "value * 2"},
            "substrait_aggregate": aggregate,
        },
    )
    actual = pa.Table.from_batches(
        list(maybe_sample(view, len(data), ["value"], filt="value is not null"))
    )
    assert actual.to_pylist() == [{"value": 90}]

    # Aliased sum, count(*) with null even row, grouped sum, column forms, and comments.
    data2 = pa.table(
        {
            "id": range(6),
            "g": [0, 0, 0, 1, 1, 1],
            "value": [10, 20, None, 40, 50, 60],
        }
    )
    uri2 = tmp_path / "extra"
    lance.write_dataset(data2, uri2, max_rows_per_file=2)
    sum_alias = _substrait_aggregate(
        data2, "SELECT sum(value) AS total, count(*) AS n FROM source"
    )
    for saved_cols in (None, ["id"], {"twice": "value * 2"}):
        opts = {"filter": "id % 2 = 0", "substrait_aggregate": sum_alias}
        if saved_cols is not None:
            opts["columns"] = saved_cols
        v = lance.dataset(uri2, default_scan_options=opts)
        for req_cols in (
            ["value"],
            ("value",),
            np.array(["value"]),
            ["value", "value"],
        ):
            got = pa.Table.from_batches(
                list(maybe_sample(v, len(data2), req_cols, filt="value is not null"))
            )
            assert got.to_pylist() == [{"total": 60, "n": 2}]

    grouped = _substrait_aggregate(
        data2, "SELECT g, sum(value) AS total FROM source GROUP BY g"
    )
    gv = lance.dataset(
        uri2,
        default_scan_options={"filter": "id % 2 = 0", "substrait_aggregate": grouped},
    )
    got_g = pa.Table.from_batches(
        list(maybe_sample(gv, len(data2), ["value"], filt="value is not null"))
    ).sort_by("g")
    assert got_g.to_pylist() == [{"g": 0, "total": 10}, {"g": 1, "total": 50}]

    comment_v = lance.dataset(
        uri2,
        default_scan_options={
            "filter": "id % 2 = 0 -- evens",
            "substrait_aggregate": sum_alias,
        },
    )
    got_c = pa.Table.from_batches(
        list(
            maybe_sample(
                comment_v, len(data2), ["value"], filt="value is not null -- ok"
            )
        )
    )
    assert got_c.to_pylist() == [{"total": 60, "n": 2}]

    import pyarrow.compute as pc

    pa_v = lance.dataset(
        uri2,
        default_scan_options={
            "filter": pc.field("id") >= 2,
            "substrait_aggregate": sum_alias,
        },
    )
    got_pa = pa.Table.from_batches(
        list(
            maybe_sample(pa_v, len(data2), ["value"], filt=pc.field("value").is_valid())
        )
    )
    assert got_pa.to_pylist() == [{"total": 150, "n": 3}]

    # Saved dictionary filter wrappers and trailing SQL semicolons.
    dict_expr_v = lance.dataset(
        uri,
        default_scan_options={
            "filter": {"expr_filter": "id % 2 = 0"},
            "substrait_aggregate": aggregate,
        },
    )
    got_dict_expr = pa.Table.from_batches(
        list(maybe_sample(dict_expr_v, len(data), ("value",), filt="value is not null"))
    )
    assert got_dict_expr.to_pylist() == [{"value": 90}]

    dict_filter_v = lance.dataset(
        uri,
        default_scan_options={
            "filter": {"filter": "id % 2 = 0;"},
            "substrait_aggregate": aggregate,
        },
    )
    got_dict_filter = pa.Table.from_batches(
        list(
            maybe_sample(
                dict_filter_v, len(data), ["value"], filt="value is not null; -- ok"
            )
        )
    )
    assert got_dict_filter.to_pylist() == [{"value": 90}]

    dict_pa_v = lance.dataset(
        uri2,
        default_scan_options={
            "filter": {"expr_filter": pc.field("id") >= 2},
            "substrait_aggregate": sum_alias,
        },
    )
    got_dict_pa = pa.Table.from_batches(
        list(
            maybe_sample(
                dict_pa_v, len(data2), ["value"], filt=pc.field("value").is_valid()
            )
        )
    )
    assert got_dict_pa.to_pylist() == [{"total": 150, "n": 3}]

    semi_v = lance.dataset(
        uri2,
        default_scan_options={
            "filter": "id % 2 = 0;",
            "substrait_aggregate": sum_alias,
        },
    )
    got_semi = pa.Table.from_batches(
        list(
            maybe_sample(
                semi_v, len(data2), ["value"], filt="value is not null;; /* ok */"
            )
        )
    )
    assert got_semi.to_pylist() == [{"total": 60, "n": 2}]

    non_nested_v = lance.dataset(
        uri,
        default_scan_options={
            "filter": "id >= 0 /* /* */ AND id = 2 -- */",
            "substrait_aggregate": aggregate,
        },
    )
    got_non_nested = pa.Table.from_batches(
        list(maybe_sample(non_nested_v, len(data), ["value"], filt="id >= 0"))
    )
    assert got_non_nested.to_pylist() == [{"value": 30}]

    bad_semi_v = lance.dataset(
        uri2,
        default_scan_options={
            "filter": "id % 2 = 0; LIMIT 1",
            "substrait_aggregate": sum_alias,
        },
    )
    with pytest.raises(ValueError, match="Error parsing filter"):
        list(maybe_sample(bad_semi_v, len(data2), ["value"], filt="value is not null"))
