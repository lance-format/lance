# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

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
from lance.indices import IndexConfig
from lance.query import MatchQuery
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


@pytest.mark.parametrize("n", [12, 20], ids=["partial", "full"])
@pytest.mark.parametrize(
    "filt", ["value is not null", "`value` is not null"], ids=["plain", "quoted"]
)
@pytest.mark.parametrize(
    "saved",
    [
        {"filter": "id % 2 = 0"},
        {"offset": 3, "limit": 3},
        {"filter": "id % 2 = 0", "offset": 3, "limit": 3},
    ],
    ids=["filter", "window", "filter-and-window"],
)
def test_full_scan_maybe_sample_respects_saved_filter_and_window(
    tmp_path, n, filt, saved, preserve_random_state
):
    values = [None if i in (4, 5, 8) else i for i in range(20)]
    lance.write_dataset(
        pa.table({"id": range(20), "value": values}), tmp_path, max_rows_per_file=4
    )
    ds = lance.dataset(tmp_path, default_scan_options=saved)
    expected = ds.to_table(columns=["value"], with_row_id=True).drop_null()
    batches = list(
        maybe_sample(ds, n, "value", batch_size=2, filt=filt, with_row_id=True)
    )
    assert all(batch.num_rows > 0 for batch in batches)
    actual = pa.Table.from_batches(batches, schema=expected.schema)
    assert actual.sort_by("value").equals(expected)


@pytest.mark.parametrize("filt", ["value is not null;", "\nvalue is not null ;\n"])
def test_full_scan_maybe_sample_keeps_saved_window_with_terminated_filter(
    tmp_path, filt
):
    lance.write_dataset(
        pa.table({"id": range(4), "value": [None, 11, 12, 13]}), tmp_path
    )
    view = lance.dataset(tmp_path, default_scan_options={"limit": 2})
    actual = pa.Table.from_batches(maybe_sample(view, 4, "value", filt=filt))
    assert actual["value"].to_pylist() == [11]


def test_full_scan_maybe_sample_keeps_deleted_rows_with_null_row_id(
    tmp_path, preserve_random_state
):
    ds = lance.write_dataset(
        pa.table({"id": [0, 1, 2, 3], "value": [0, 1, None, 3]}), tmp_path
    )
    ds.delete("id = 0")
    view = lance.dataset(
        tmp_path,
        default_scan_options={"include_deleted_rows": True, "with_row_id": True},
    )
    expected = view.to_table(columns=["value"], filter="value is not null")
    batches = list(maybe_sample(view, 4, "value", filt="value is not null"))
    actual = pa.Table.from_batches(batches)
    assert (
        sorted(actual["value"].to_pylist())
        == sorted(expected["value"].to_pylist())
        == [0, 1, 3]
    )


def test_full_scan_maybe_sample_keeps_prefilter_and_aggregate_filters_in_scan(
    tmp_path,
):
    from lance.indices import IndexConfig
    from lance.query import MinHashQuery

    minhash_base = "the quick brown fox jumps over the lazy dog and runs away very fast"
    data = pa.table(
        {
            "id": range(20),
            "text": ["hello " + ("a " * (20 - i)) for i in range(20)],
            "minhash_text": [minhash_base for _ in range(20)],
            "value": [None if i < 8 else i for i in range(20)],
            "vec": pa.FixedSizeListArray.from_arrays(
                pa.array(np.repeat(np.arange(20, dtype="float32"), 2)), 2
            ),
        }
    )
    ds = lance.write_dataset(data, tmp_path, max_rows_per_file=7)
    ds.create_scalar_index("text", index_type="INVERTED")
    ds.create_scalar_index(
        "minhash_text",
        IndexConfig(
            index_type="minhashlsh",
            parameters={"num_hashes": 64, "num_bands": 16, "shingle_size": 2},
        ),
    )
    filt = "value is not null"

    for opts in (
        {"nearest": {"column": "vec", "q": [0.0, 0.0], "k": 4}, "prefilter": True},
        {"full_text_query": "hello", "prefilter": True, "limit": 4},
        {
            "minhash_search": MinHashQuery(minhash_base, "minhash_text"),
            "prefilter": True,
            "limit": 2,
        },
    ):
        view = lance.dataset(tmp_path, default_scan_options=opts)
        expected = view.to_table(columns=["value"], filter=filt)
        actual = pa.Table.from_batches(maybe_sample(view, 20, ["value"], filt=filt))
        assert actual.num_rows == expected.num_rows > 0
        assert sorted(actual["value"].to_pylist()) == sorted(
            expected["value"].to_pylist()
        )

    for n, query_filter in ((20, filt), (100, filt), (20, "id > 3")):
        expected = ds.to_table(columns=None, filter=query_filter)
        actual = pa.Table.from_batches(maybe_sample(ds, n, None, filt=query_filter))
        assert actual.schema.names == expected.schema.names
        assert actual.sort_by("id").equals(expected.sort_by("id"))

    limited_view = lance.dataset(tmp_path, default_scan_options={"limit": 12})
    limited_expected = limited_view.to_table(columns=None, filter=filt)
    limited_actual = pa.Table.from_batches(
        maybe_sample(limited_view, 20, None, filt=filt)
    )
    assert limited_actual.schema.names == limited_expected.schema.names
    assert limited_actual.sort_by("id").equals(limited_expected.sort_by("id"))

    datafusion = pytest.importorskip("datafusion")
    import json

    from datafusion.substrait import Plan, Producer

    ctx = datafusion.SessionContext()
    ctx.register_record_batches(
        "source", [data.drop_columns(["vec", "minhash_text"]).to_batches()]
    )
    q = ctx.sql("SELECT max(value) AS total FROM source")
    plan = json.loads(
        Producer.to_substrait_plan(q.logical_plan().inputs()[0], ctx).to_json()
    )
    plan["relations"][0]["root"]["names"] = ["total"]
    agg = Plan.from_json(json.dumps(plan)).encode()

    agg_view = lance.dataset(
        tmp_path,
        default_scan_options={
            "substrait_aggregate": agg,
            "fragments": lance.dataset(tmp_path).get_fragments()[:2],
        },
    )
    agg_expected = agg_view.to_table(columns=["value"], filter=filt)
    agg_actual = pa.Table.from_batches(maybe_sample(agg_view, 20, ["value"], filt=filt))
    assert agg_actual.equals(agg_expected)

    # Saved string filters must be combined with explicit filt across plain,
    # search (prefilter/postfilter), and aggregate scans.
    saved_str = "id % 2 = 1"
    combined_str = f"({saved_str}) AND ({filt})"
    for search_opts in (
        {},
        {"nearest": {"column": "vec", "q": [0.0, 0.0], "k": 4}},
        {"full_text_query": "hello"},
        {"minhash_search": MinHashQuery(minhash_base, "minhash_text")},
    ):
        for pre in (True, False):
            if not search_opts and pre:
                continue
            opts = {"filter": saved_str, **search_opts}
            if search_opts:
                opts["prefilter"] = pre
            view = lance.dataset(tmp_path, default_scan_options=opts)
            for cols in (["value"], ["value", "id"]):
                if not search_opts and len(cols) == 1:
                    continue
                exp = view.to_table(columns=cols, filter=combined_str)
                got = pa.Table.from_batches(
                    maybe_sample(view, 50, cols, filt=filt), schema=exp.schema
                )
                assert got.num_rows == exp.num_rows
                if pre or "nearest" not in search_opts:
                    assert got.num_rows > 0
                assert sorted(got["value"].to_pylist()) == sorted(
                    exp["value"].to_pylist()
                )
                if "id" in cols:
                    assert all(i % 2 == 1 for i in got["id"].to_pylist())
                assert all(v is not None for v in got["value"].to_pylist())

    # Trailing SQL line comments in either filter must remain valid SQL.
    comment_view = lance.dataset(
        tmp_path, default_scan_options={"filter": "id % 2 = 1 -- odd"}
    )
    comment_exp = comment_view.to_table(
        columns=["value", "id"], filter="(id % 2 = 1) AND (value is not null)"
    )
    comment_got = pa.Table.from_batches(
        maybe_sample(comment_view, 50, ["value", "id"], filt="value is not null -- ok")
    )
    assert comment_got.sort_by("id").equals(comment_exp.sort_by("id"))

    # Saved aggregate combines saved and explicit filters.
    sum_data = pa.table(
        {"id": range(20), "value": [None if i < 8 else i for i in range(20)]}
    )
    sum_uri = tmp_path / "sum_ds"
    lance.write_dataset(sum_data, sum_uri, max_rows_per_file=7)
    sum_ctx = datafusion.SessionContext()
    sum_ctx.register_record_batches("source", [sum_data.to_batches()])
    sum_q = sum_ctx.sql("SELECT sum(value) AS total FROM source")
    sum_plan = json.loads(
        Producer.to_substrait_plan(sum_q.logical_plan().inputs()[0], sum_ctx).to_json()
    )
    sum_plan["relations"][0]["root"]["names"] = ["total"]
    sum_agg = Plan.from_json(json.dumps(sum_plan)).encode()
    sum_view = lance.dataset(
        sum_uri,
        default_scan_options={"filter": "id % 2 = 0", "substrait_aggregate": sum_agg},
    )
    expected_even_sum = sum(i for i in range(8, 20) if i % 2 == 0)
    sum_got = pa.Table.from_batches(maybe_sample(sum_view, 50, ["value"], filt=filt))
    assert sum_got.to_pylist() == [{"total": expected_even_sum}]

    # PyArrow expressions combine with &, while mixed string/expression raises
    # only when both filters run in the scan (1-col is not null runs in memory).
    import pyarrow.compute as pc
    from lance.query import MatchQuery

    pa_view = lance.dataset(
        tmp_path, default_scan_options={"filter": pc.field("id") >= 10}
    )
    pa_got = pa.Table.from_batches(
        maybe_sample(pa_view, 50, ["value", "id"], filt=pc.field("value").is_valid())
    )
    pa_exp = ds.to_table(
        columns=["value", "id"],
        filter=(pc.field("id") >= 10) & pc.field("value").is_valid(),
    )
    assert pa_got.sort_by("id").equals(pa_exp.sort_by("id"))

    # 1-column PyArrow expression works with and without a saved filter.
    one_plain = pa.Table.from_batches(
        maybe_sample(ds, 50, ["value"], filt=pc.field("value").is_valid())
    )
    assert sorted(one_plain["value"].to_pylist()) == list(range(8, 20))
    one_pa = pa.Table.from_batches(
        maybe_sample(pa_view, 50, ["value"], filt=pc.field("value").is_valid())
    )
    assert sorted(one_pa["value"].to_pylist()) == list(range(10, 20))

    # Saved PyArrow expression + 1-column SQL null check succeeds in memory.
    one_mixed = pa.Table.from_batches(maybe_sample(pa_view, 50, ["value"], filt=filt))
    assert sorted(one_mixed["value"].to_pylist()) == list(range(10, 20))

    with pytest.raises(
        ValueError, match="cannot specify both a string filter and a substrait filter"
    ):
        list(maybe_sample(pa_view, 50, ["value", "id"], filt=filt))

    # Saved dictionary filter wrappers preserve expr_filter (and search_filter).
    for opts in (
        {"filter": {"expr_filter": "id % 2 = 1"}},
        {"filter": {"filter": "id % 2 = 1"}},
        {
            "nearest": {"column": "vec", "q": [0.0, 0.0], "k": 4},
            "prefilter": True,
            "filter": {
                "expr_filter": "id % 2 = 1",
                "search_filter": MatchQuery("hello", "text"),
            },
        },
    ):
        dv = lance.dataset(tmp_path, default_scan_options=opts)
        d_got = pa.Table.from_batches(maybe_sample(dv, 50, ["value", "id"], filt=filt))
        assert d_got.num_rows > 0
        assert all(i % 2 == 1 for i in d_got["id"].to_pylist())
        assert all(v is not None for v in d_got["value"].to_pylist())
        d_exp = dv.to_table(columns=["value", "id"], filter=combined_str)
        assert d_got.sort_by("id").equals(d_exp.sort_by("id"))

    dv_pa = lance.dataset(
        tmp_path, default_scan_options={"filter": {"expr_filter": pc.field("id") >= 10}}
    )
    dv_pa_got = pa.Table.from_batches(
        maybe_sample(dv_pa, 50, ["value", "id"], filt=pc.field("value").is_valid())
    )
    assert dv_pa_got.sort_by("id").equals(pa_exp.sort_by("id"))

    # Trailing SQL semicolons stay valid; mid-filter semicolons still raise.
    for saved_f, explicit_f, exp_f in (
        ("id > 0;", "id = 1;", "(id > 0) AND (id = 1)"),
        ("id % 2 = 1 -- odd;", "value is not null /* ok */;;", combined_str),
        ("id >= 0", "length($$a--b$$) > 0", "id >= 0"),
        ("text != ';';", "id % 2 = 1;", "(text != ';') AND (id % 2 = 1)"),
        ("id >= 0 /* /* */ AND id = 2 -- */", "id >= 0", "id = 2"),
    ):
        sv = lance.dataset(tmp_path, default_scan_options={"filter": saved_f})
        s_got = pa.Table.from_batches(
            maybe_sample(sv, 50, ["value", "id"], filt=explicit_f),
            schema=ds.to_table(columns=["value", "id"], filter=exp_f).schema,
        )
        s_exp = ds.to_table(columns=["value", "id"], filter=exp_f)
        assert s_got.sort_by("id").equals(s_exp.sort_by("id"))

    bad_sv = lance.dataset(tmp_path, default_scan_options={"filter": "id > 0; LIMIT 1"})
    with pytest.raises(ValueError, match="Error parsing filter"):
        list(maybe_sample(bad_sv, 50, ["value", "id"], filt=filt))

    # Passing a set for columns falls through to the scanner validation error.
    with pytest.raises((TypeError, ValueError), match="list or dict"):
        list(maybe_sample(ds, 50, {"value"}, filt=filt))


def test_full_scan_maybe_sample_preserves_identifier_case(tmp_path):
    lance.write_dataset(
        pa.table({"value": [0, 1, None, 3], "Value": [None, 10, 20, 30]}), tmp_path
    )
    view = lance.dataset(tmp_path, default_scan_options={"offset": 0})
    expected = view.to_table(columns=["value"], filter="`Value` is not null")
    batches = list(maybe_sample(view, 4, ["value"], filt="`Value` is not null"))
    actual = pa.Table.from_batches(batches, schema=expected.schema)
    assert actual["value"].to_pylist() == expected["value"].to_pylist() == [1, None, 3]


def test_full_scan_maybe_sample_subclass_accepts_filter_none(tmp_path):
    class Dataset(lance.LanceDataset):
        def to_batches(self, columns, batch_size, filter):
            return super().to_batches(columns, filter=filter, batch_size=batch_size)

    lance.write_dataset(pa.table({"id": range(6)}), tmp_path)
    view = Dataset(tmp_path, default_scan_options={"offset": 0})
    batches = list(
        maybe_sample(view, 6, ["id"], filt="id is not null", with_row_id=False)
    )
    assert sorted(pa.Table.from_batches(batches)["id"].to_pylist()) == list(range(6))


def test_full_scan_maybe_sample_keeps_sql_expression_filter(tmp_path):
    lance.write_dataset(
        pa.table(
            {
                "start": [1, 2, 3],
                "end": [None, 5, 6],
                "end-start": [10, None, 30],
                "true": [None, 1, 2],
            }
        ),
        tmp_path,
    )
    view = lance.dataset(tmp_path, default_scan_options={"limit": 3})
    expr_expected = view.to_table(
        columns=["end-start"], filter="end-start is not null", with_row_id=True
    )
    expr_batches = list(
        maybe_sample(
            view, 4, ["end-start"], filt="end-start is not null", with_row_id=True
        )
    )
    expr_actual = pa.Table.from_batches(expr_batches, schema=expr_expected.schema)
    assert (
        expr_actual["_rowid"].to_pylist()
        == expr_expected["_rowid"].to_pylist()
        == [1, 2]
    )

    quoted_view = lance.dataset(tmp_path, default_scan_options={"limit": 2})
    quoted_expected = quoted_view.to_table(columns=["end-start"], with_row_id=True)
    quoted_batches = list(
        maybe_sample(
            quoted_view,
            4,
            ["end-start"],
            filt="`end-start` is not null",
            with_row_id=True,
        )
    )
    quoted_actual = pa.Table.from_batches(quoted_batches, schema=quoted_expected.schema)
    assert quoted_actual["_rowid"].to_pylist() == [0]

    kw_expected = view.to_table(
        columns=["true"], filter="true is not null", with_row_id=True
    )
    kw_batches = list(
        maybe_sample(view, 4, ["true"], filt="true is not null", with_row_id=True)
    )
    kw_actual = pa.Table.from_batches(kw_batches, schema=kw_expected.schema)
    assert kw_actual.equals(kw_expected)
    assert kw_actual["true"].to_pylist() == [None, 1, 2]

    kw_window = lance.dataset(tmp_path, default_scan_options={"offset": 0, "limit": 2})
    kw_quoted_batches = list(
        maybe_sample(
            kw_window, 4, ["true"], filt="`true` is not null", with_row_id=True
        )
    )
    kw_quoted_actual = pa.Table.from_batches(
        kw_quoted_batches, schema=kw_expected.schema
    )
    assert kw_quoted_actual["true"].to_pylist() == [1]


@pytest.mark.parametrize(
    "col", ["user", "café", "cost$usd", "हिंदी", "नाम", "किताब", "Ⅳ"]
)
def test_maybe_sample_accepts_valid_unquoted_identifiers(
    tmp_path, col, preserve_random_state
):
    lance.write_dataset(pa.table({col: [1, None, 3]}), tmp_path)
    ds = lance.dataset(tmp_path)
    partial = pa.Table.from_batches(
        list(maybe_sample(ds, 2, [col], filt=f"{col} is not null"))
    )
    assert sorted(partial[col].to_pylist()) == [1, 3]

    window = lance.dataset(tmp_path, default_scan_options={"limit": 2})
    full = pa.Table.from_batches(
        list(maybe_sample(window, 4, [col], filt=f"{col} is not null"))
    )
    assert full[col].to_pylist() == [1]


def test_full_scan_maybe_sample_rejects_non_identifier_unicode(tmp_path):
    lance.write_dataset(pa.table({"a÷b": [1, None, 3]}), tmp_path)
    window = lance.dataset(tmp_path, default_scan_options={"limit": 2})
    with pytest.raises(ValueError, match="Error parsing filter"):
        list(maybe_sample(window, 4, ["a÷b"], filt="a÷b is not null"))


@pytest.mark.parametrize(
    "col",
    [
        "end-start",
        "a÷b",
        "current_date",
        "current_time",
        "current_timestamp",
        "exists",
        "false",
        "interval",
        "not",
        "null",
        "trim",
        "true",
    ],
)
def test_partial_maybe_sample_preserves_existing_unquoted_filters(
    tmp_path, col, preserve_random_state
):
    lance.write_dataset(pa.table({col: [1, None, 3, 4]}), tmp_path)
    ds = lance.dataset(tmp_path)
    actual = pa.Table.from_batches(
        list(maybe_sample(ds, 3, [col], filt=f"{col} is not null"))
    )
    assert sorted(actual[col].to_pylist()) == [1, 3, 4]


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


@pytest.mark.parametrize("kind", _SCANNER_SAMPLERS)
@pytest.mark.parametrize(
    "saved_columns,explicit_columns",
    [
        (["id"], {"x": "id * 2"}),
        ({"x": "id * 2"}, ["id"]),
    ],
    ids=["saved-list-explicit-dict", "saved-dict-explicit-list"],
)
def test_scanner_samplers_override_saved_columns(
    tmp_path, kind, saved_columns, explicit_columns
):
    ds = lance.write_dataset(
        pa.table({"id": range(6), "v": range(10, 16)}), tmp_path, max_rows_per_file=2
    )
    ds.delete("id = 1")
    opts = {"columns": saved_columns}
    if kind == "fragment-window":
        opts["limit"] = 4
    view = lance.dataset(tmp_path, default_scan_options=opts)
    filt = "id >= 0" if kind == "batch-filter" else None
    if kind == "full":
        samplers = [FullScanSampler()]
    elif kind == "batch-filter":
        samplers = [ShardedBatchSampler(rank, 2) for rank in range(2)]
    else:
        samplers = [ShardedFragmentSampler(rank, 2) for rank in range(2)]
    batches = [
        b
        for s in samplers
        for b in s(view, filter=filt, columns=explicit_columns, batch_size=2)
    ]
    sort_col = next(iter(explicit_columns))
    actual = pa.Table.from_batches(batches).sort_by(sort_col)
    expected = (
        lance.dataset(
            tmp_path,
            default_scan_options={k: v for k, v in opts.items() if k != "columns"},
        )
        .to_table(filter=filt, columns=explicit_columns)
        .sort_by(sort_col)
    )
    assert actual.equals(expected)
    assert view._default_scan_options == opts


@pytest.mark.parametrize("case", ["full-scan", "saved-filter"])
@pytest.mark.parametrize(
    "saved_columns,explicit_columns",
    [
        (["id"], {"x": "id * 2"}),
        ({"x": "id * 2"}, ["id"]),
    ],
    ids=["saved-list-explicit-dict", "saved-dict-explicit-list"],
)
def test_maybe_sample_override_saved_columns(
    tmp_path, case, saved_columns, explicit_columns, preserve_numpy_state
):
    ds = lance.write_dataset(
        pa.table({"id": range(10), "v": range(100, 110)}),
        tmp_path,
        max_rows_per_file=3,
    )
    ds.delete("id = 1")
    opts = {"columns": saved_columns}
    n = 10
    if case == "saved-filter":
        opts["filter"] = "id >= 2"
        n = 3
    view = lance.dataset(tmp_path, default_scan_options=opts)
    batches = list(maybe_sample(view, n, explicit_columns, batch_size=2))
    sort_col = next(iter(explicit_columns))
    actual = pa.Table.from_batches(batches).sort_by(sort_col)
    expected = (
        lance.dataset(
            tmp_path,
            default_scan_options={k: v for k, v in opts.items() if k != "columns"},
        )
        .to_table(columns=explicit_columns)
        .sort_by(sort_col)
    )
    assert actual.column_names == expected.column_names
    if case == "full-scan":
        assert actual.equals(expected)
    else:
        assert actual.num_rows == n
        assert set(actual[sort_col].to_pylist()) <= set(expected[sort_col].to_pylist())
    assert view._default_scan_options == opts


def test_maybe_sample_partial_filter_override_saved_columns(
    tmp_path, preserve_numpy_state
):
    st = pa.StructArray.from_arrays(
        [pa.array([None if i % 3 == 0 else i for i in range(12)])], names=["a"]
    )
    lance.write_dataset(
        pa.table({"id": range(12), "st": st}), tmp_path, max_rows_per_file=4
    )
    opts_list = {"columns": ["id"]}
    view_list = lance.dataset(tmp_path, default_scan_options=opts_list)
    nested = pa.Table.from_batches(
        maybe_sample(
            view_list,
            4,
            {"a": "`st`.`a`"},
            batch_size=2,
            filt="`st`.`a` is not null",
        )
    )
    assert nested.column_names == ["a"]
    assert nested.num_rows == 4
    assert set(nested["a"].to_pylist()) <= {i for i in range(12) if i % 3 != 0}
    assert view_list._default_scan_options == opts_list

    opts_dict = {"columns": {"x": "id * 2"}}
    view_dict = lance.dataset(tmp_path, default_scan_options=opts_dict)
    ids = pa.Table.from_batches(
        maybe_sample(view_dict, 4, ["id"], batch_size=2, filt="id is not null")
    )
    assert ids.column_names == ["id"]
    assert ids.num_rows == 4
    assert set(ids["id"].to_pylist()) <= set(range(12))
    assert view_dict._default_scan_options == opts_dict


@pytest.mark.parametrize("kind", ["saved-filter", "materialized"])
@pytest.mark.parametrize(
    "columns",
    [["id"], None],
    ids=["explicit-list", "saved-dict"],
)
def test_batch_sampler_saved_dict_columns(tmp_path, kind, columns):
    ds = lance.write_dataset(
        pa.table({"id": range(12), "v": range(100, 112)}),
        tmp_path,
        max_rows_per_file=4,
        enable_stable_row_ids=True,
    )
    ds.delete("id IN (1, 7)")
    saved_columns = {"x": "id * 2"}
    opts = (
        {"filter": "id >= 2", "columns": saved_columns}
        if kind == "saved-filter"
        else {"columns": saved_columns}
    )
    filt = "id >= 2" if kind == "materialized" else None
    materialize = kind == "materialized"
    view = lance.dataset(tmp_path, default_scan_options=opts)

    batches = [
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2, materialize_row_ids=materialize)(
            view, filter=filt, columns=columns, batch_size=3
        )
    ]
    expected_columns = saved_columns if columns is None else columns
    sort_col = next(iter(expected_columns))
    actual = pa.Table.from_batches(batches).sort_by(sort_col)
    expected = ds.to_table(filter="id >= 2", columns=expected_columns).sort_by(sort_col)
    assert actual.equals(expected)
    assert view._default_scan_options == opts


def test_sampler_preserves_overridden_scanner_and_subclass(tmp_path):
    lance.write_dataset(pa.table({"id": range(6), "v": range(10, 16)}), tmp_path)
    plain = lance.dataset(tmp_path)

    view = lance.dataset(tmp_path, default_scan_options={"columns": ["id"]})
    calls = []

    def custom_scanner(*args, **kwargs):
        calls.append(kwargs.get("columns"))
        return plain.scanner(*args, **kwargs)

    view.scanner = custom_scanner
    batches = list(FullScanSampler()(view, columns=["v"]))
    assert calls == [["v"]]
    assert pa.Table.from_batches(batches)["v"].to_pylist() == list(range(10, 16))

    class SubDataset(lance.LanceDataset):
        def scanner(self, *args, **kwargs):
            calls.append(("sub", kwargs.get("columns")))
            return super().scanner(*args, **kwargs)

    sub = SubDataset(tmp_path, default_scan_options={"columns": ["id"]})
    batches = list(FullScanSampler()(sub, columns=["v"]))
    assert calls[-1] == ("sub", ["v"])
    assert pa.Table.from_batches(batches)["v"].to_pylist() == list(range(10, 16))

    # Instance scanner overrides restricting rows must not be bypassed by
    # snapshot copies in maybe_sample or ShardedBatchSampler.
    limited_plain = lance.dataset(tmp_path, default_scan_options={"filter": "id < 2"})
    restricted_list = lance.dataset(tmp_path, default_scan_options={"columns": ["id"]})
    restricted_list.scanner = lambda *args, **kwargs: limited_plain.scanner(
        *args, **kwargs
    )
    limited_rows = pa.Table.from_batches(
        list(maybe_sample(restricted_list, 6, {"x": "id * 2"}))
    )
    assert limited_rows["x"].to_pylist() == [0, 2]

    limited_with_cols = lance.dataset(
        tmp_path, default_scan_options={"filter": "id < 2", "columns": ["id"]}
    )
    restricted_conflict = lance.dataset(
        tmp_path, default_scan_options={"columns": ["id"]}
    )
    restricted_conflict.scanner = lambda *args, **kwargs: limited_with_cols.scanner(
        *args, **kwargs
    )
    with pytest.raises(ValueError, match="columns_with_transform"):
        list(maybe_sample(restricted_conflict, 6, {"x": "id * 2"}))

    struct_dir = tmp_path / "struct_conflict"
    struct_table = pa.table({"id": range(6), "st": [{"a": i} for i in range(6)]})
    lance.write_dataset(struct_table, struct_dir)
    struct_with_cols = lance.dataset(
        struct_dir, default_scan_options={"columns": ["id"]}
    )
    restricted_partial_conflict = lance.dataset(
        struct_dir, default_scan_options={"columns": ["id"]}
    )
    restricted_partial_conflict.scanner = lambda *args, **kwargs: (
        struct_with_cols.scanner(*args, **kwargs)
    )
    with pytest.raises(ValueError, match="columns_with_transform"):
        list(
            maybe_sample(
                restricted_partial_conflict,
                3,
                {"st.a": "`st`.`a`"},
                filt="`st`.`a` IS NOT NULL",
            )
        )

    restricted_dict = lance.dataset(
        tmp_path, default_scan_options={"filter": "id >= 0", "columns": {"x": "id * 2"}}
    )
    restricted_dict.scanner = lambda *args, **kwargs: limited_plain.scanner(
        *args, **kwargs
    )
    dict_rows = pa.Table.from_batches(
        list(ShardedBatchSampler(0, 1)(restricted_dict, columns=["id"]))
    )
    assert dict_rows["id"].to_pylist() == [0, 1]

    restricted_mat = lance.dataset(
        tmp_path, default_scan_options={"columns": {"x": "id * 2"}}
    )
    mat_calls = []

    def restricted_mat_scanner(*args, **kwargs):
        mat_calls.append(kwargs.get("columns"))
        return plain.scanner(*args, **{**kwargs, "filter": "id < 2"})

    restricted_mat.scanner = restricted_mat_scanner
    mat_rows = pa.Table.from_batches(
        list(
            ShardedBatchSampler(0, 1, materialize_row_ids=True)(
                restricted_mat, filter="id >= 0", columns=["id"]
            )
        )
    )
    assert mat_calls == [[]]
    assert mat_rows["id"].to_pylist() == [0, 1]

    # When the overridden scanner itself holds a conflicting saved dict, the
    # override is preserved and still raises instead of stripping columns.
    limited_dict = lance.dataset(
        tmp_path, default_scan_options={"filter": "id < 2", "columns": {"x": "id * 2"}}
    )
    restricted_dict_conflict = lance.dataset(
        tmp_path, default_scan_options={"filter": "id >= 0", "columns": {"x": "id * 2"}}
    )
    restricted_dict_conflict.scanner = lambda *args, **kwargs: limited_dict.scanner(
        *args, **kwargs
    )
    with pytest.raises(TypeError, match="unexpected keyword argument 'x'"):
        list(ShardedBatchSampler(0, 1)(restricted_dict_conflict, columns=["id"]))


def test_sampler_overridden_scanner_pins_snapshot_version(tmp_path):
    lance.write_dataset(
        pa.table({"id": range(6)}), tmp_path, enable_stable_row_ids=True
    )

    ds_mat = lance.dataset(tmp_path)
    ds_mat.scanner = lambda *args, **kwargs: lance.LanceDataset.scanner(
        ds_mat, *args, **kwargs
    )
    it_mat = ShardedBatchSampler(0, 1, materialize_row_ids=True)(
        ds_mat, filter="id < 6", batch_size=2, columns=["id"]
    )
    batches_mat = [next(it_mat)]
    ds_mat.update({"id": "id + 100"})
    batches_mat.extend(it_mat)
    assert sorted(pa.Table.from_batches(batches_mat)["id"].to_pylist()) == list(
        range(6)
    )

    view_dir = tmp_path / "saved"
    lance.write_dataset(
        pa.table({"id": range(6)}), view_dir, enable_stable_row_ids=True
    )
    view = lance.dataset(view_dir, default_scan_options={"filter": "id < 6"})
    view.scanner = lambda *args, **kwargs: lance.LanceDataset.scanner(
        view, *args, **kwargs
    )
    it_saved = ShardedBatchSampler(0, 1)(view, batch_size=2, columns=["id"])
    batches_saved = [next(it_saved)]
    view.update({"id": "id + 100"})
    batches_saved.extend(it_saved)
    assert sorted(pa.Table.from_batches(batches_saved)["id"].to_pylist()) == list(
        range(6)
    )

    full_dir = tmp_path / "full"
    lance.write_dataset(
        pa.table({"id": range(6)}), full_dir, enable_stable_row_ids=True
    )
    ds_full = lance.dataset(full_dir)
    full_calls = 0

    def full_scanner(*args, **kwargs):
        nonlocal full_calls
        full_calls += 1
        return lance.LanceDataset.scanner(ds_full, *args, **kwargs)

    ds_full.scanner = full_scanner
    it_full = maybe_sample(ds_full, 6, ["id"], batch_size=2)
    full_batches = [next(it_full)]
    assert full_calls == 1
    ds_full.update({"id": "id + 100"})
    full_batches.extend(it_full)
    assert sorted(pa.Table.from_batches(full_batches)["id"].to_pylist()) == list(
        range(6)
    )

    filt_dir = tmp_path / "filt"
    lance.write_dataset(
        pa.table({"id": range(6)}), filt_dir, enable_stable_row_ids=True
    )
    ds_filt = lance.dataset(filt_dir)
    ds_filt.scanner = lambda *args, **kwargs: lance.LanceDataset.scanner(
        ds_filt, *args, **kwargs
    )
    it_filt = maybe_sample(ds_filt, 4, ["id"], batch_size=2, filt="id IS NOT NULL")
    first_filt = next(it_filt)
    assert first_filt.num_rows == 2
    ds_filt.update({"id": "id + 100"})
    filt_batches = [first_filt, *it_filt]
    filt_ids = pa.Table.from_batches(filt_batches)["id"].to_pylist()
    assert len(filt_ids) == 4
    assert all(val < 6 for val in filt_ids)

    maybe_dir = tmp_path / "maybe"
    lance.write_dataset(
        pa.table({"id": range(6)}), maybe_dir, enable_stable_row_ids=True
    )
    ds_maybe = lance.dataset(maybe_dir)
    ds_maybe.scanner = lambda *args, **kwargs: lance.LanceDataset.scanner(
        ds_maybe, *args, **kwargs
    )
    it_maybe = maybe_sample(ds_maybe, 4, ["id"], batch_size=2)
    first_maybe = next(it_maybe)
    assert first_maybe.num_rows == 2
    ds_maybe.update({"id": "id + 100"})
    maybe_batches = [first_maybe, *it_maybe]
    maybe_ids = pa.Table.from_batches(maybe_batches)["id"].to_pylist()
    assert len(maybe_ids) == 4
    assert all(val < 6 for val in maybe_ids)


def test_full_maybe_sample_override_saved_columns_keeps_saved_filter_and_window(
    tmp_path,
):
    values = pa.array([0, None, 2, 3, None, 5, 6, 7])
    ds_dir = tmp_path / "interaction"
    lance.write_dataset(
        pa.table(
            {
                "id": range(8),
                "val": values,
                "st": pa.StructArray.from_arrays([values], names=["a"]),
            }
        ),
        ds_dir,
        max_rows_per_file=2,
    )

    # Gatekeeper reproducer (PR #14063 r5059648523): saved filter + saved list
    # overridden by quoted nested-field dict with IS NOT NULL filter.
    view_dict = lance.dataset(
        ds_dir,
        default_scan_options={"filter": "id % 2 = 0", "columns": ["id"]},
    )
    actual_dict = pa.Table.from_batches(
        maybe_sample(
            view_dict,
            8,
            {"value": "`st`.`a`"},
            batch_size=2,
            filt="`st`.`a` IS NOT NULL",
        )
    )
    assert actual_dict["value"].to_pylist() == [0, 2, 6]

    # Saved computed-column dict + saved filter overridden by explicit list
    # with IS NOT NULL filter.
    view_list = lance.dataset(
        ds_dir,
        default_scan_options={"filter": "id % 2 = 0", "columns": {"x": "id * 2"}},
    )
    actual_list = pa.Table.from_batches(
        maybe_sample(view_list, 8, ["val"], batch_size=2, filt="val IS NOT NULL")
    )
    assert actual_list["val"].to_pylist() == [0, 2, 6]

    # Saved window alone (dict override and list override) applies before
    # dropping nulls.
    view_win_dict = lance.dataset(
        ds_dir,
        default_scan_options={"offset": 1, "limit": 5, "columns": ["id"]},
    )
    actual_win_dict = pa.Table.from_batches(
        maybe_sample(
            view_win_dict,
            8,
            {"value": "`st`.`a`"},
            batch_size=2,
            filt="`st`.`a` IS NOT NULL",
        )
    )
    assert actual_win_dict["value"].to_pylist() == [2, 3, 5]

    view_win_list = lance.dataset(
        ds_dir,
        default_scan_options={
            "offset": 1,
            "limit": 5,
            "columns": {"x": "id * 2"},
        },
    )
    actual_win_list = pa.Table.from_batches(
        maybe_sample(view_win_list, 8, ["val"], batch_size=2, filt="val IS NOT NULL")
    )
    assert actual_win_list["val"].to_pylist() == [2, 3, 5]

    # Saved window combined with saved filter: window selects [2, 4] before
    # dropping nulls, leaving [2] (not [2, 6]).
    view_win_filt_dict = lance.dataset(
        ds_dir,
        default_scan_options={
            "filter": "id % 2 = 0",
            "offset": 1,
            "limit": 2,
            "columns": ["id"],
        },
    )
    actual_win_filt_dict = pa.Table.from_batches(
        maybe_sample(
            view_win_filt_dict,
            8,
            {"value": "`st`.`a`"},
            batch_size=2,
            filt="`st`.`a` IS NOT NULL",
        )
    )
    assert actual_win_filt_dict["value"].to_pylist() == [2]

    view_win_filt_list = lance.dataset(
        ds_dir,
        default_scan_options={
            "filter": "id % 2 = 0",
            "offset": 1,
            "limit": 2,
            "columns": {"x": "id * 2"},
        },
    )
    actual_win_filt_list = pa.Table.from_batches(
        maybe_sample(
            view_win_filt_list, 8, ["val"], batch_size=2, filt="val IS NOT NULL"
        )
    )
    assert actual_win_filt_list["val"].to_pylist() == [2]

    # Non-null explicit predicate combines with saved filter and evaluates
    # explicit dict projection.
    view_combo = lance.dataset(
        ds_dir,
        default_scan_options={"filter": "id % 2 = 0", "columns": ["id"]},
    )
    actual_combo = pa.Table.from_batches(
        maybe_sample(
            view_combo,
            8,
            {"value": "id * 10"},
            batch_size=2,
            filt="id >= 2",
        )
    )
    assert sorted(actual_combo["value"].to_pylist()) == [20, 40, 60]


def test_full_maybe_sample_override_saved_columns_terminated_filter(tmp_path):
    ds_dir = tmp_path / "ds"
    table = pa.table(
        {
            "id": [0, 1, 2, 3, 4, 5, 6, 7],
            "val": [0, None, 2, 3, None, 5, 6, 7],
            "st": [{"a": v} for v in [0, None, 2, 3, None, 5, 6, 7]],
        }
    )
    lance.write_dataset(table, ds_dir)

    view_dict = lance.dataset(
        ds_dir,
        default_scan_options={"offset": 1, "limit": 5, "columns": ["id"]},
    )
    actual_dict = pa.Table.from_batches(
        maybe_sample(
            view_dict,
            8,
            {"value": "`st`.`a`"},
            batch_size=2,
            filt="`st`.`a` IS NOT NULL;",
        )
    )
    assert actual_dict["value"].to_pylist() == [2, 3, 5]

    view_list = lance.dataset(
        ds_dir,
        default_scan_options={"offset": 1, "limit": 5, "columns": {"x": "id * 2"}},
    )
    actual_list = pa.Table.from_batches(
        maybe_sample(
            view_list,
            8,
            ["val"],
            batch_size=2,
            filt="val is not null ;\n",
        )
    )
    assert actual_list["val"].to_pylist() == [2, 3, 5]


def test_partial_maybe_sample_preserves_case_sensitive_filter_with_saved_columns(
    tmp_path,
):
    ds_dir = tmp_path / "ds"
    table = pa.table(
        {
            "id": list(range(40)),
            "value": [None if i % 2 == 0 else i for i in range(40)],
            "Value": [None if i % 2 == 1 else i * 10 for i in range(40)],
        }
    )
    lance.write_dataset(table, ds_dir)

    view = lance.dataset(
        ds_dir,
        default_scan_options={"columns": {"expr": "id + 1"}},
    )
    for bad_filt in ("`Value` IS NOT NULL", "Value IS NOT NULL"):
        with pytest.raises(NotImplementedError, match="Can't yet run filter"):
            list(
                maybe_sample(
                    view,
                    4,
                    ["value"],
                    batch_size=2,
                    filt=bad_filt,
                )
            )

    for good_filt in ("`value` IS NOT NULL", "VALUE IS NOT NULL"):
        actual = pa.Table.from_batches(
            maybe_sample(
                view,
                4,
                ["value"],
                batch_size=2,
                filt=good_filt,
            )
        )
        vals = actual["value"].to_pylist()
        assert len(vals) == 4 and all(v is not None and v % 2 == 1 for v in vals)

    reversed_dir = tmp_path / "ds_reversed"
    lance.write_dataset(
        pa.table(
            {
                "id": list(range(40)),
                "Value": [None if i % 2 == 1 else i * 10 for i in range(40)],
                "value": [None if i % 2 == 0 else i for i in range(40)],
            }
        ),
        reversed_dir,
    )
    reversed_view = lance.dataset(
        reversed_dir,
        default_scan_options={"columns": {"expr": "id + 1"}},
    )
    with pytest.raises(NotImplementedError, match="Can't yet run filter"):
        list(
            maybe_sample(
                reversed_view,
                4,
                ["value"],
                batch_size=2,
                filt="VALUE IS NOT NULL",
            )
        )

    lower_dir = tmp_path / "ds_lower"
    lance.write_dataset(
        pa.table(
            {
                "id": list(range(40)),
                "value": [None if i % 2 == 0 else i for i in range(40)],
            }
        ),
        lower_dir,
    )
    lower_ds = lance.dataset(lower_dir)
    for ok_filt in ("VALUE is not null", "Value IS NOT NULL"):
        actual = pa.Table.from_batches(
            maybe_sample(lower_ds, 4, ["value"], batch_size=2, filt=ok_filt)
        )
        vals = actual["value"].to_pylist()
        assert len(vals) == 4 and all(v is not None and v % 2 == 1 for v in vals)
    with pytest.raises(NotImplementedError, match="Can't yet run filter"):
        list(
            maybe_sample(
                lower_ds, 4, ["value"], batch_size=2, filt="`Value` IS NOT NULL"
            )
        )

    upper_dir = tmp_path / "ds_upper"
    lance.write_dataset(
        pa.table(
            {
                "id": list(range(40)),
                "Value": [None if i % 2 == 1 else i * 10 for i in range(40)],
            }
        ),
        upper_dir,
    )
    upper_ds = lance.dataset(upper_dir)
    actual_upper = pa.Table.from_batches(
        maybe_sample(upper_ds, 4, ["Value"], batch_size=2, filt="value is not null")
    )
    upper_vals = actual_upper["Value"].to_pylist()
    assert len(upper_vals) == 4 and all(
        v is not None and v % 20 == 0 for v in upper_vals
    )

    nested_dir = tmp_path / "ds_nested"
    nested_struct = pa.StructArray.from_arrays(
        [pa.array([None if i % 2 == 0 else i for i in range(40)], type=pa.int64())],
        names=["a"],
    )
    lance.write_dataset(
        pa.table({"id": list(range(40)), "st": nested_struct}), nested_dir
    )
    nested_view = lance.dataset(
        nested_dir, default_scan_options={"columns": {"expr": "id + 1"}}
    )
    actual_nested = pa.Table.from_batches(
        maybe_sample(nested_view, 4, ["st.a"], batch_size=2, filt="ST.a is not null")
    )
    nested_vals = actual_nested["st.a"].to_pylist()
    assert len(nested_vals) == 4 and all(
        v is not None and v % 2 == 1 for v in nested_vals
    )
    for bad_nested_filt in ("st.A is not null", "ST.A IS NOT NULL"):
        with pytest.raises(NotImplementedError, match="Can't yet run filter"):
            list(
                maybe_sample(
                    nested_view,
                    4,
                    ["st.a"],
                    batch_size=2,
                    filt=bad_nested_filt,
                )
            )

    sibling_dir = tmp_path / "ds_nested_sibling"
    upper_struct = pa.StructArray.from_arrays(
        [
            pa.array(
                [None if i % 2 == 1 else i * 10 for i in range(40)], type=pa.int64()
            )
        ],
        names=["a"],
    )
    lance.write_dataset(
        pa.table({"id": list(range(40)), "st": nested_struct, "ST": upper_struct}),
        sibling_dir,
    )
    sibling_view = lance.dataset(
        sibling_dir, default_scan_options={"columns": {"expr": "id + 1"}}
    )
    with pytest.raises(NotImplementedError, match="Can't yet run filter"):
        list(
            maybe_sample(
                sibling_view, 4, ["st.a"], batch_size=2, filt="ST.a is not null"
            )
        )
    actual_sibling = pa.Table.from_batches(
        maybe_sample(sibling_view, 4, ["st.a"], batch_size=2, filt="St.a is not null")
    )
    sibling_vals = actual_sibling["st.a"].to_pylist()
    assert len(sibling_vals) == 4 and all(
        v is not None and v % 2 == 1 for v in sibling_vals
    )

    sibling_rev_dir = tmp_path / "ds_nested_sibling_rev"
    lance.write_dataset(
        pa.table({"id": list(range(40)), "ST": upper_struct, "st": nested_struct}),
        sibling_rev_dir,
    )
    sibling_rev_view = lance.dataset(
        sibling_rev_dir, default_scan_options={"columns": {"expr": "id + 1"}}
    )
    with pytest.raises(NotImplementedError, match="Can't yet run filter"):
        list(
            maybe_sample(
                sibling_rev_view, 4, ["st.a"], batch_size=2, filt="St.a is not null"
            )
        )

    for col_name, filt_expr in (
        ("ST.a", "st.a is not null"),
        ("`st`.`a`", "`ST`.`a` is not null"),
        ("`ST`.`a`", "`st`.`a` is not null"),
        ("`st`.a", "`ST`.a is not null"),
    ):
        actual = pa.Table.from_batches(
            maybe_sample(nested_view, 4, [col_name], batch_size=2, filt=filt_expr)
        )
        vals = actual[col_name].to_pylist()
        assert len(vals) == 4 and all(v is not None and v % 2 == 1 for v in vals)

    for col_name, filt_expr in (
        ("St.a", "st.a is not null"),
        ("`st`.`a`", "`St`.`a` is not null"),
    ):
        actual = pa.Table.from_batches(
            maybe_sample(sibling_view, 4, [col_name], batch_size=2, filt=filt_expr)
        )
        vals = actual[col_name].to_pylist()
        assert len(vals) == 4 and all(v is not None and v % 2 == 1 for v in vals)
    for col_name, filt_expr in (
        ("St.a", "ST.a is not null"),
        ("ST.a", "st.a is not null"),
        ("`st`.`a`", "`ST`.`a` is not null"),
    ):
        with pytest.raises(NotImplementedError, match="Can't yet run filter"):
            list(
                maybe_sample(sibling_view, 4, [col_name], batch_size=2, filt=filt_expr)
            )

    actual_rev_ok = pa.Table.from_batches(
        maybe_sample(
            sibling_rev_view, 4, ["St.a"], batch_size=2, filt="ST.a is not null"
        )
    )
    rev_vals = actual_rev_ok["St.a"].to_pylist()
    assert len(rev_vals) == 4 and all(v is not None and v % 20 == 0 for v in rev_vals)
    for col_name, filt_expr in (
        ("St.a", "st.a is not null"),
        ("`st`.`a`", "`St`.`a` is not null"),
    ):
        with pytest.raises(NotImplementedError, match="Can't yet run filter"):
            list(
                maybe_sample(
                    sibling_rev_view, 4, [col_name], batch_size=2, filt=filt_expr
                )
            )

    actual_sys = pa.Table.from_batches(
        maybe_sample(
            lower_ds, 4, ["_rowaddr"], batch_size=2, filt="_ROWADDR IS NOT NULL"
        )
    )
    sys_vals = actual_sys["_rowaddr"].to_pylist()
    assert len(sys_vals) == 4 and all(v is not None for v in sys_vals)
    with pytest.raises(NotImplementedError, match="Can't yet run filter"):
        list(
            maybe_sample(
                lower_ds, 4, ["_rowaddr"], batch_size=2, filt="`_ROWADDR` IS NOT NULL"
            )
        )

    sys_collide_dir = tmp_path / "ds_sys_collide"
    lance.write_dataset(
        pa.table(
            {
                "id": list(range(40)),
                "_ROWADDR": [None if i % 2 == 0 else i * 10 for i in range(40)],
            }
        ),
        sys_collide_dir,
    )
    sys_collide_view = lance.dataset(
        sys_collide_dir, default_scan_options={"columns": {"expr": "id + 1"}}
    )
    for bad_sys_filt in ("_ROWADDR IS NOT NULL", "_RowAddr IS NOT NULL"):
        with pytest.raises(NotImplementedError, match="Can't yet run filter"):
            list(
                maybe_sample(
                    sys_collide_view,
                    4,
                    ["_rowaddr"],
                    batch_size=2,
                    filt=bad_sys_filt,
                )
            )
    with pytest.raises(NotImplementedError, match="Can't yet run filter"):
        list(
            maybe_sample(
                sys_collide_view,
                4,
                ["_ROWADDR"],
                batch_size=2,
                filt="_rowaddr IS NOT NULL",
            )
        )
    actual_stored_sys = pa.Table.from_batches(
        maybe_sample(
            sys_collide_view,
            4,
            ["_ROWADDR"],
            batch_size=2,
            filt="_RowAddr IS NOT NULL",
        )
    )
    stored_sys_vals = actual_stored_sys["_ROWADDR"].to_pylist()
    assert len(stored_sys_vals) == 4 and all(
        v is not None and v % 20 == 10 for v in stored_sys_vals
    )

    actual_rowoffset = pa.Table.from_batches(
        maybe_sample(
            lower_ds, 4, ["_rowoffset"], batch_size=2, filt="_ROWOFFSET IS NOT NULL"
        )
    )
    rowoffset_vals = actual_rowoffset["_rowoffset"].to_pylist()
    assert len(rowoffset_vals) == 4 and all(v is not None for v in rowoffset_vals)
    with pytest.raises(NotImplementedError, match="Can't yet run filter"):
        list(
            maybe_sample(
                lower_ds,
                4,
                ["_rowoffset"],
                batch_size=2,
                filt="`_ROWOFFSET` IS NOT NULL",
            )
        )

    rowoffset_collide_dir = tmp_path / "ds_rowoffset_collide"
    lance.write_dataset(
        pa.table(
            {
                "id": list(range(40)),
                "_Rowoffset": [None if i % 2 == 0 else i * 10 for i in range(40)],
            }
        ),
        rowoffset_collide_dir,
    )
    rowoffset_collide_view = lance.dataset(
        rowoffset_collide_dir, default_scan_options={"columns": {"expr": "id + 1"}}
    )
    with pytest.raises(NotImplementedError, match="Can't yet run filter"):
        list(
            maybe_sample(
                rowoffset_collide_view,
                4,
                ["_Rowoffset"],
                batch_size=2,
                filt="_rowoffset IS NOT NULL",
            )
        )
    for bad_ro_filt in ("_Rowoffset IS NOT NULL", "_ROWOFFSET IS NOT NULL"):
        with pytest.raises(NotImplementedError, match="Can't yet run filter"):
            list(
                maybe_sample(
                    rowoffset_collide_view,
                    4,
                    ["_rowoffset"],
                    batch_size=2,
                    filt=bad_ro_filt,
                )
            )
    actual_stored_ro = pa.Table.from_batches(
        maybe_sample(
            rowoffset_collide_view,
            4,
            ["_Rowoffset"],
            batch_size=2,
            filt="_ROWOFFSET IS NOT NULL",
        )
    )
    stored_ro_vals = actual_stored_ro["_Rowoffset"].to_pylist()
    assert len(stored_ro_vals) == 4 and all(
        v is not None and v % 20 == 10 for v in stored_ro_vals
    )

    search_dir = tmp_path / "ds_search"
    vecs = pa.array(
        [[float(i), 0.0] for i in range(10)], type=pa.list_(pa.float32(), 2)
    )
    search_ds = lance.write_dataset(
        pa.table(
            {
                "id": list(range(10)),
                "v": vecs,
                "txt": [f"hello world {i}" for i in range(10)],
            }
        ),
        search_dir,
    )
    search_ds.create_scalar_index("txt", index_type="INVERTED")
    v_nn = lance.dataset(
        search_dir,
        default_scan_options={"nearest": {"column": "v", "q": [0.0, 0.0], "k": 5}},
    )
    actual_dist = pa.Table.from_batches(
        maybe_sample(v_nn, 2, ["_distance"], batch_size=2, filt="_DISTANCE IS NOT NULL")
    )
    assert len(actual_dist["_distance"].to_pylist()) == 2
    v_bnn = lance.dataset(
        search_dir,
        default_scan_options={
            "nearest": {"column": "v", "q": [[0.0, 0.0], [1.0, 0.0]], "k": 3}
        },
    )
    actual_qi = pa.Table.from_batches(
        maybe_sample(
            v_bnn, 2, ["query_index"], batch_size=2, filt="QUERY_INDEX IS NOT NULL"
        )
    )
    assert len(actual_qi["query_index"].to_pylist()) == 2
    v_fts = lance.dataset(search_dir, default_scan_options={"full_text_query": "hello"})
    actual_score = pa.Table.from_batches(
        maybe_sample(v_fts, 2, ["_score"], batch_size=2, filt="_SCORE IS NOT NULL")
    )
    assert len(actual_score["_score"].to_pylist()) == 2

    dist_collide_dir = tmp_path / "ds_dist_collide"
    lance.write_dataset(
        pa.table(
            {
                "id": list(range(10)),
                "v": vecs,
                "_DISTANCE": [None if i % 2 == 0 else float(i) for i in range(10)],
            }
        ),
        dist_collide_dir,
    )
    v_dist_collide = lance.dataset(
        dist_collide_dir,
        default_scan_options={"nearest": {"column": "v", "q": [0.0, 0.0], "k": 5}},
    )
    with pytest.raises(NotImplementedError, match="Can't yet run filter"):
        list(
            maybe_sample(
                v_dist_collide,
                2,
                ["_distance"],
                batch_size=2,
                filt="_DISTANCE IS NOT NULL",
            )
        )
    with pytest.raises(NotImplementedError, match="Can't yet run filter"):
        list(
            maybe_sample(
                v_dist_collide,
                2,
                ["_DISTANCE"],
                batch_size=2,
                filt="_distance IS NOT NULL",
            )
        )

    fts_collide_dir = tmp_path / "ds_fts_collide"
    fts_collide_ds = lance.write_dataset(
        pa.table(
            {
                "id": list(range(10)),
                "txt": [f"hello world {i}" for i in range(10)],
                "tags": [["hello world", f"item {i}"] for i in range(10)],
                "_DOC_INDEX": [None if i % 2 == 0 else i * 10 for i in range(10)],
            }
        ),
        fts_collide_dir,
    )
    fts_collide_ds.create_scalar_index("txt", index_type="INVERTED", name="txt_idx")
    fts_collide_ds.create_scalar_index(
        "tags",
        IndexConfig("INVERTED", {"document_granularity": "list_element"}),
        name="tags_idx",
    )
    v_row_fts = lance.dataset(
        fts_collide_dir,
        default_scan_options={"full_text_query": MatchQuery("hello", "txt")},
    )
    actual_doc_stored = pa.Table.from_batches(
        maybe_sample(
            v_row_fts, 2, ["_DOC_INDEX"], batch_size=2, filt="_doc_index IS NOT NULL"
        )
    )
    doc_stored_vals = actual_doc_stored["_DOC_INDEX"].to_pylist()
    assert len(doc_stored_vals) == 2 and all(
        v is not None and v % 20 == 10 for v in doc_stored_vals
    )
    v_list_fts = lance.dataset(
        fts_collide_dir,
        default_scan_options={"full_text_query": MatchQuery("hello", "tags")},
    )
    with pytest.raises(NotImplementedError, match="Can't yet run filter"):
        list(
            maybe_sample(
                v_list_fts,
                2,
                ["_DOC_INDEX"],
                batch_size=2,
                filt="_doc_index IS NOT NULL",
            )
        )
    fts_plain_dir = tmp_path / "ds_fts_plain"
    fts_plain_ds = lance.write_dataset(
        pa.table(
            {
                "id": list(range(10)),
                "tags": [["hello world", f"item {i}"] for i in range(10)],
            }
        ),
        fts_plain_dir,
    )
    fts_plain_ds.create_scalar_index(
        "tags",
        IndexConfig("INVERTED", {"document_granularity": "list_element"}),
        name="tags_idx",
    )
    v_list_fts_plain = lance.dataset(
        fts_plain_dir,
        default_scan_options={"full_text_query": MatchQuery("hello", "tags")},
    )
    actual_doc_virt = pa.Table.from_batches(
        maybe_sample(
            v_list_fts_plain,
            2,
            ["_doc_index"],
            batch_size=2,
            filt="_DOC_INDEX IS NOT NULL",
        )
    )
    assert len(actual_doc_virt["_doc_index"].to_pylist()) == 2

    idx_dir = tmp_path / "ds_index_policy"
    idx_ds = lance.write_dataset(
        pa.table(
            {
                "id": list(range(40)),
                "value": [None if i % 2 == 0 else i for i in range(40)],
            }
        ),
        idx_dir,
    )
    idx_ds.create_scalar_index("id", "BTREE")
    v_req_full = lance.dataset(
        idx_dir,
        default_scan_options={
            "filter": "id >= 0",
            "scalar_index_policy": "require_full",
        },
    )
    actual_req_full = pa.Table.from_batches(
        maybe_sample(v_req_full, 4, ["value"], batch_size=2, filt="VALUE IS NOT NULL")
    )
    req_full_vals = actual_req_full["value"].to_pylist()
    assert len(req_full_vals) == 4 and all(
        v is not None and v % 2 == 1 for v in req_full_vals
    )

    v_ord_req = lance.dataset(
        idx_dir,
        default_scan_options={"ordered_index": "required", "order_by": ["id"]},
    )
    actual_ord_req = pa.Table.from_batches(
        maybe_sample(v_ord_req, 4, ["value"], batch_size=2, filt="VALUE IS NOT NULL")
    )
    ord_req_vals = actual_ord_req["value"].to_pylist()
    assert len(ord_req_vals) == 4 and all(
        v is not None and v % 2 == 1 for v in ord_req_vals
    )

    v_req_unindexed = lance.dataset(
        idx_dir,
        default_scan_options={
            "filter": "value >= 0",
            "scalar_index_policy": "require_full",
        },
    )
    with pytest.raises(ValueError, match="scalar_index_policy=require_full"):
        list(
            maybe_sample(
                v_req_unindexed, 4, ["value"], batch_size=2, filt="VALUE IS NOT NULL"
            )
        )
