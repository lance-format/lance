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
    lance.write_dataset(data, tmp_path, max_rows_per_file=5)
    query = {"column": "vec", "q": np.array([38, 39], dtype="float32"), "k": 5}
    view = lance.dataset(tmp_path, default_scan_options={"nearest": query})
    expected = view.to_table(columns=["id"])
    assert expected.column_names == ["id", "_distance"]

    rank_batches = [
        list(ShardedBatchSampler(rank, 2)(view, columns=["id"], batch_size=2))
        for rank in range(2)
    ]
    assert [[b["id"].to_pylist() for b in batches] for batches in rank_batches] == [
        [[19, 18], [15]],
        [[17, 16]],
    ]
    # Interleaving rank batches reproduces the exact search table including _distance.
    interleaved = [rank_batches[0][0], rank_batches[1][0], rank_batches[0][1]]
    assert pa.Table.from_batches(interleaved).equals(expected)

    # Full default projection matches view.to_table() across ranks.
    full_expected = view.to_table()
    full_batches = [
        b for rank in range(2) for b in ShardedBatchSampler(rank, 2)(view, batch_size=2)
    ]
    assert (
        pa.Table.from_batches(full_batches)
        .sort_by("_distance")
        .equals(full_expected.sort_by("_distance"))
    )

    # Randomized and even_batches=False sharding preserve search columns and counts.
    rand_batches = [
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2, randomize=True, seed=7)(
            view, columns=["id"], batch_size=2
        )
    ]
    assert (
        pa.Table.from_batches(rand_batches)
        .sort_by("_distance")
        .equals(expected.sort_by("_distance"))
    )
    even_ranks = [
        list(
            ShardedBatchSampler(rank, 2, even_batches=False)(
                view, columns=["id"], batch_size=2
            )
        )
        for rank in range(2)
    ]
    assert [len(batches) for batches in even_ranks] == [1, 1]
    assert pa.Table.from_batches(even_ranks[0] + even_ranks[1]).equals(
        expected.slice(0, 4)
    )

    # Multi-query nearest preserves query_index alongside _distance.
    multi_query = {
        "column": "vec",
        "q": np.array([[0, 1], [38, 39]], dtype="float32"),
        "k": 3,
    }
    multi_view = lance.dataset(tmp_path, default_scan_options={"nearest": multi_query})
    multi_expected = multi_view.to_table(columns=["id"])
    assert multi_expected.column_names == ["query_index", "id", "_distance"]
    multi_batches = [
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(multi_view, columns=["id"], batch_size=2)
    ]
    assert (
        pa.Table.from_batches(multi_batches)
        .sort_by([("query_index", "ascending"), ("_distance", "ascending")])
        .equals(
            multi_expected.sort_by(
                [("query_index", "ascending"), ("_distance", "ascending")]
            )
        )
    )

    # Empty search results yield no batches on any rank.
    empty_view = lance.dataset(
        tmp_path, default_scan_options={"nearest": query, "filter": "id < 0"}
    )
    assert [
        list(ShardedBatchSampler(rank, 2)(empty_view, columns=["id"], batch_size=2))
        for rank in range(2)
    ] == [[], []]


def test_saved_nearest_explicit_and_saved_distance_projection(tmp_path):
    data = pa.table(
        {
            "id": range(20),
            "vec": pa.FixedSizeListArray.from_arrays(np.arange(40, dtype="float32"), 2),
        }
    )
    lance.write_dataset(data, tmp_path, max_rows_per_file=5)
    query = {"column": "vec", "q": np.array([38, 39], dtype="float32"), "k": 5}
    view = lance.dataset(tmp_path, default_scan_options={"nearest": query})

    # Explicit _distance projection on a saved nearest view.
    explicit_batches = [
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(
            view, columns=["id", "_distance"], batch_size=2
        )
    ]
    assert (
        pa.Table.from_batches(explicit_batches)
        .sort_by("_distance")
        .equals(view.to_table(columns=["id", "_distance"]).sort_by("_distance"))
    )

    saved_cols_view = lance.dataset(
        tmp_path,
        default_scan_options={
            "nearest": query,
            "columns": ["id", "_distance"],
            "with_row_id": True,
            "with_row_address": True,
        },
    )
    saved_batches = [
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(saved_cols_view, batch_size=2)
    ]
    assert (
        pa.Table.from_batches(saved_batches)
        .sort_by("_distance")
        .equals(saved_cols_view.to_table().sort_by("_distance"))
    )

    # Explicit with_row_id=False overrides saved with_row_id while keeping _rowaddr.
    no_rid_batches = [
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(
            saved_cols_view, batch_size=2, with_row_id=False
        )
    ]
    assert (
        pa.Table.from_batches(no_rid_batches)
        .sort_by("_distance")
        .equals(saved_cols_view.to_table(with_row_id=False).sort_by("_distance"))
    )

    # Explicit computed/empty columns replace saved columns without mutating view.
    expr_cols = {"x": "id * 2", "d": "_distance"}
    expr_batches = [
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(
            saved_cols_view, columns=expr_cols, batch_size=2
        )
    ]
    expr_expected = lance.dataset(
        tmp_path,
        default_scan_options={
            "nearest": query,
            "with_row_id": True,
            "with_row_address": True,
        },
    ).to_table(columns=expr_cols)
    assert (
        pa.Table.from_batches(expr_batches)
        .sort_by("_distance")
        .equals(expr_expected.sort_by("_distance"))
    )
    empty_cols_batches = [
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(saved_cols_view, columns=[], batch_size=2)
    ]
    assert (
        pa.Table.from_batches(empty_cols_batches)
        .sort_by("_distance")
        .equals(saved_cols_view.to_table(columns=[]).sort_by("_distance"))
    )
    assert saved_cols_view._default_scan_options["columns"] == ["id", "_distance"]


@pytest.mark.parametrize("search_key", ["full_text_query", "full_text_search"])
def test_saved_full_text_search_shards(tmp_path, search_key):
    data = pa.table(
        {
            "id": range(20),
            "text": [
                f"{'cat ' * (1 + i // 3)}{'dog ' * (7 - i // 3)}"
                if i % 3 == 0
                else "dog"
                for i in range(20)
            ],
        }
    )
    ds = lance.write_dataset(data, tmp_path, max_rows_per_file=5)
    ds.create_scalar_index("text", "INVERTED")

    query = {"query": "cat", "columns": ["text"]}
    view = lance.dataset(tmp_path, default_scan_options={search_key: query})
    expected = view.to_table(columns=["id"])
    assert expected.column_names == ["id", "_score"]

    rank_batches = [
        list(ShardedBatchSampler(rank, 2)(view, columns=["id"], batch_size=2))
        for rank in range(2)
    ]
    # Rank 0 takes batches 0, 2 (4 rows); rank 1 takes batches 1, 3 (3 rows).
    assert [sum(b.num_rows for b in batches) for batches in rank_batches] == [4, 3]
    actual = pa.Table.from_batches(
        [b for batches in rank_batches for b in batches]
    ).sort_by("id")
    assert actual.equals(expected.sort_by("id"))

    # Explicit and saved _score projections both succeed and match view.to_table.
    explicit_actual = pa.Table.from_batches(
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(
            view, columns=["id", "_score"], batch_size=2
        )
    ).sort_by("id")
    assert explicit_actual.equals(view.to_table(columns=["id", "_score"]).sort_by("id"))

    saved_score_view = lance.dataset(
        tmp_path,
        default_scan_options={search_key: query, "columns": ["id", "_score"]},
    )
    saved_actual = pa.Table.from_batches(
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(saved_score_view, batch_size=2)
    ).sort_by("id")
    assert saved_actual.equals(saved_score_view.to_table().sort_by("id"))

    # Empty full-text search results yield no batches on any rank.
    empty_view = lance.dataset(
        tmp_path,
        default_scan_options={search_key: {"query": "zebra", "columns": ["text"]}},
    )
    assert [
        list(ShardedBatchSampler(rank, 2)(empty_view, columns=["id"], batch_size=2))
        for rank in range(2)
    ] == [[], []]


def test_saved_nearest_edge_cases(tmp_path):
    data = pa.table(
        {
            "id": range(8),
            "vec": pa.FixedSizeListArray.from_arrays(np.arange(16, dtype="float32"), 2),
        }
    )
    lance.write_dataset(data, tmp_path, max_rows_per_file=2)
    query = {"column": "vec", "q": np.array([14, 15], dtype="float32"), "k": 5}

    # Zero-column projection with scoring autoprojection disabled clamps tail slice.
    empty_view = lance.dataset(
        tmp_path,
        default_scan_options={
            "nearest": query,
            "disable_scoring_autoprojection": True,
        },
    )
    empty_batches = [
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(empty_view, columns=[], batch_size=2)
    ]
    assert sum(b.num_rows for b in empty_batches) == 5

    # Tuple columns normalize to a list without raising TypeError.
    view = lance.dataset(tmp_path, default_scan_options={"nearest": query})
    tuple_actual = pa.Table.from_batches(
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(view, columns=("id",), batch_size=2)
    ).sort_by("id")
    assert tuple_actual.equals(view.to_table(columns=["id"]).sort_by("id"))

    # Saved include_deleted_rows=True is overridden to False as before.
    del_view = lance.dataset(
        tmp_path,
        default_scan_options={"nearest": query, "include_deleted_rows": True},
    )
    del_actual = pa.Table.from_batches(
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(del_view, columns=["id"], batch_size=2)
    ).sort_by("id")
    assert del_actual.equals(view.to_table(columns=["id"]).sort_by("id"))

    # Plain subclass with saved list columns and explicit dict override works
    # without mutating the caller's _default_scan_options.
    class PlainDataset(lance.LanceDataset):
        pass

    plain_saved = {"nearest": query, "columns": ["id"]}
    plain_sub = PlainDataset(tmp_path, default_scan_options=dict(plain_saved))
    dict_actual = pa.Table.from_batches(
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(
            plain_sub, columns={"x": "id * 2"}, batch_size=2
        )
    ).sort_by("x")
    assert dict_actual.equals(view.to_table(columns={"x": "id * 2"}).sort_by("x"))
    assert plain_sub._default_scan_options == plain_saved

    # Narrow to_table subclass signature matches the existing sampler contract.
    class NarrowToTableDataset(lance.LanceDataset):
        def to_table(self, columns, offset, limit, batch_size):
            return super().to_table(
                columns, offset=offset, limit=limit, batch_size=batch_size
            )

    narrow_sub = NarrowToTableDataset(tmp_path, default_scan_options={"nearest": query})
    narrow_actual = pa.Table.from_batches(
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(narrow_sub, columns=["id"], batch_size=2)
    ).sort_by("id")
    assert narrow_actual.equals(view.to_table(columns=["id"]).sort_by("id"))

    # Integer with_row_id / with_row_address flags normalize to bool without
    # mutating caller _default_scan_options.
    for flag in (0, 1):
        explicit_flag = pa.Table.from_batches(
            b
            for rank in range(2)
            for b in ShardedBatchSampler(rank, 2)(
                view, columns=["id"], batch_size=2, with_row_id=flag
            )
        ).sort_by("id")
        assert explicit_flag.equals(
            view.to_table(columns=["id"], with_row_id=bool(flag)).sort_by("id")
        )

        saved_opts = {
            "nearest": query,
            "with_row_id": flag,
            "with_row_address": flag,
        }
        saved_flag_view = lance.dataset(tmp_path, default_scan_options=dict(saved_opts))
        saved_flag_actual = pa.Table.from_batches(
            b
            for rank in range(2)
            for b in ShardedBatchSampler(rank, 2)(
                saved_flag_view, columns=["id"], batch_size=2
            )
        ).sort_by("id")
        ref_opts = {
            "nearest": query,
            "with_row_id": bool(flag),
            "with_row_address": bool(flag),
        }
        ref_view = lance.dataset(tmp_path, default_scan_options=ref_opts)
        assert saved_flag_actual.equals(ref_view.to_table(columns=["id"]).sort_by("id"))
        assert saved_flag_view._default_scan_options == saved_opts

    # Duplicate explicit and saved column names collapse to one column.
    dup_explicit = pa.Table.from_batches(
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(view, columns=["id", "id"], batch_size=2)
    ).sort_by("id")
    assert dup_explicit.column_names == ["id", "_distance"]
    assert dup_explicit.num_rows == 5

    dup_saved_opts = {"nearest": query, "columns": ["id", "id"]}
    dup_saved_view = lance.dataset(tmp_path, default_scan_options=dict(dup_saved_opts))
    dup_saved = pa.Table.from_batches(
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(dup_saved_view, batch_size=2)
    ).sort_by("id")
    assert dup_saved.column_names == ["id", "_distance"]
    assert dup_saved.num_rows == 5
    assert dup_saved_view._default_scan_options == dup_saved_opts


def _rechunk_table(table: pa.Table, chunk_size: int) -> list[pa.RecordBatch]:
    if table.num_rows == 0:
        return []
    chunks: list[pa.RecordBatch] = []
    for start in range(0, table.num_rows, chunk_size):
        length = min(chunk_size, table.num_rows - start)
        if table.num_columns == 0:
            batch = pa.RecordBatch.from_arrays([pa.nulls(length)], names=["_"]).select(
                []
            )
            if table.schema.metadata:
                batch = batch.replace_schema_metadata(table.schema.metadata)
            chunks.append(batch)
        else:
            chunks.append(table.slice(start, length).combine_chunks().to_batches()[0])
    return chunks


class _StreamedSearchDataset(lance.LanceDataset):
    """Dataset subclass that streams pre-chunked batches without calling to_table."""

    def __init__(self, uri, batches: list[pa.RecordBatch], **kwargs):
        super().__init__(uri, **kwargs)
        self._stream_batches = batches
        self.consumed = 0

    def to_table(self, *args, **kwargs):
        raise AssertionError("to_table must not be called on streaming path")

    def scanner(self, *args, **kwargs):
        dataset = self

        class _Scanner:
            def to_batches(self):
                for batch in dataset._stream_batches:
                    dataset.consumed += 1
                    yield batch

        return _Scanner()


def test_saved_search_streaming_laziness(tmp_path, monkeypatch):
    data = pa.table(
        {
            "id": range(20),
            "vec": pa.FixedSizeListArray.from_arrays(np.arange(40, dtype="float32"), 2),
        }
    )
    lance.write_dataset(data, tmp_path, max_rows_per_file=5)
    query = {"column": "vec", "q": np.array([38, 39], dtype="float32"), "k": 10}
    view = lance.dataset(tmp_path, default_scan_options={"nearest": query})
    expected = view.to_table(columns=["id"])
    chunks = _rechunk_table(expected, 2)
    assert len(chunks) == 5

    def _forbid_to_table(*args, **kwargs):
        raise AssertionError("to_table must not be called on streaming path")

    monkeypatch.setattr(lance.LanceDataset, "to_table", _forbid_to_table)

    # Real LanceDataset streams via scanner without ever calling to_table().
    real_batches = [
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(view, columns=["id"], batch_size=2)
    ]
    assert (
        pa.Table.from_batches(real_batches)
        .sort_by("_distance")
        .equals(expected.sort_by("_distance"))
    )

    # even_batches=True: rank 0 yields batch 0 after pulling only chunk 0.
    ds = _StreamedSearchDataset(
        tmp_path, chunks, default_scan_options={"nearest": query}
    )
    it0 = iter(ShardedBatchSampler(0, 2)(ds, columns=["id"], batch_size=2))
    first0 = next(it0)
    assert ds.consumed == 1
    assert first0.equals(chunks[0])
    rest0 = list(it0)
    assert ds.consumed == 5
    assert [b["id"].to_pylist() for b in [first0, *rest0]] == [
        chunks[0]["id"].to_pylist(),
        chunks[2]["id"].to_pylist(),
        chunks[4]["id"].to_pylist(),
    ]

    # even_batches=True: rank 1 yields batch 1 after pulling chunks 0 and 1.
    ds.consumed = 0
    it1 = iter(ShardedBatchSampler(1, 2)(ds, columns=["id"], batch_size=2))
    first1 = next(it1)
    assert ds.consumed == 2
    assert first1.equals(chunks[1])

    # even_batches=False: rank 0 yields batch 0 as soon as round 0 completes
    # (chunk 1 starts), before pulling chunks 2..4.
    ds.consumed = 0
    it_even = iter(
        ShardedBatchSampler(0, 2, even_batches=False)(ds, columns=["id"], batch_size=2)
    )
    first_even = next(it_even)
    assert ds.consumed == 2
    assert first_even.equals(chunks[0])
    rest_even = list(it_even)
    assert ds.consumed == 5
    assert len(rest_even) == 1
    assert rest_even[0].equals(chunks[2])

    class _NormalizingSubDataset(lance.LanceDataset):
        def __init__(self, uri, **kwargs):
            super().__init__(uri, **kwargs)
            self.scanner_calls = []

        def scanner(self, *args, **kwargs):
            self.scanner_calls.append(kwargs)
            return super().scanner(*args, **kwargs)

    sub_opts = {
        "nearest": query,
        "columns": ["id", "id"],
        "with_row_id": 1,
        "with_row_address": 1,
    }
    sub = _NormalizingSubDataset(tmp_path, default_scan_options=sub_opts)
    sub_none = list(ShardedBatchSampler(0, 2)(sub, columns=None, batch_size=2))
    assert len(sub.scanner_calls) == 1
    assert sub._default_scan_options == sub_opts
    assert pa.Table.from_batches(sub_none).column_names == [
        "id",
        "_distance",
        "_rowid",
        "_rowaddr",
    ]
    sub_explicit = list(ShardedBatchSampler(0, 2)(sub, columns=["id"], batch_size=2))
    assert len(sub.scanner_calls) == 2
    assert sub._default_scan_options == sub_opts
    assert pa.Table.from_batches(sub_explicit).column_names == [
        "id",
        "_distance",
        "_rowid",
        "_rowaddr",
    ]
    # Explicit dict projection with saved list columns works for subclasses,
    # bound-method instance overrides, and closure instance overrides.
    sub_dict_opts = {
        "nearest": query,
        "columns": ["id"],
        "with_row_id": 1,
        "with_row_address": 1,
    }
    expected_dict = (
        lance.dataset(
            tmp_path,
            default_scan_options={
                "nearest": query,
                "with_row_id": True,
                "with_row_address": True,
            },
        )
        .scanner(columns={"x": "id * 2"})
        .to_table()
    )
    sub_dict = _NormalizingSubDataset(tmp_path, default_scan_options=sub_dict_opts)
    sub_dict_batches = [
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(
            sub_dict, columns={"x": "id * 2"}, batch_size=2
        )
    ]
    assert len(sub_dict.scanner_calls) == 2
    assert sub_dict._default_scan_options == sub_dict_opts
    assert pa.Table.from_batches(sub_dict_batches).column_names == [
        "x",
        "_distance",
        "_rowid",
        "_rowaddr",
    ]
    assert (
        pa.Table.from_batches(sub_dict_batches)
        .sort_by("_distance")
        .equals(expected_dict.sort_by("_distance"))
    )

    import functools
    import inspect
    import random
    import types

    bound_ds = lance.dataset(tmp_path, default_scan_options=dict(sub_dict_opts))
    bound_calls = []

    def _bound_scanner(self, *args, **kwargs):
        bound_calls.append(kwargs)
        return lance.LanceDataset.scanner(self, *args, **kwargs)

    bound_ds.scanner = types.MethodType(_bound_scanner, bound_ds)
    bound_batches = [
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(
            bound_ds, columns={"x": "id * 2"}, batch_size=2
        )
    ]
    assert len(bound_calls) == 2
    assert bound_ds._default_scan_options == sub_dict_opts
    assert (
        pa.Table.from_batches(bound_batches)
        .sort_by("_distance")
        .equals(expected_dict.sort_by("_distance"))
    )

    # Private __slots__, custom __copy__ returning self, and slot-backed MethodType.
    class _SlottedSubDataset(lance.LanceDataset):
        __slots__ = ("__state", "scanner")

        def __init__(self, uri, state, **kwargs):
            super().__init__(uri, **kwargs)
            self.__state = state

        def __copy__(self):
            return self

        def _custom_scan(self, *args, **kwargs):
            self.__state.append(kwargs)
            return lance.LanceDataset.scanner(self, *args, **kwargs)

    slot_state = []
    slot_ds = _SlottedSubDataset(
        tmp_path, slot_state, default_scan_options=dict(sub_dict_opts)
    )
    slot_ds.scanner = types.MethodType(_SlottedSubDataset._custom_scan, slot_ds)
    slot_batches = [
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(
            slot_ds, columns={"x": "id * 2"}, batch_size=2
        )
    ]
    assert len(slot_state) == 2
    assert slot_ds._default_scan_options == sub_dict_opts
    assert (
        pa.Table.from_batches(slot_batches)
        .sort_by("_distance")
        .equals(expected_dict.sort_by("_distance"))
    )

    # functools.partial instance scanner overrides (both dataset arg and bound method).
    partial_calls_1 = []

    def _partial_fn(target, *args, **kwargs):
        partial_calls_1.append(kwargs)
        return lance.LanceDataset.scanner(target, *args, **kwargs)

    partial_ds1 = lance.dataset(tmp_path, default_scan_options=dict(sub_dict_opts))
    partial_ds1.scanner = functools.partial(_partial_fn, partial_ds1)
    partial_batches1 = [
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(
            partial_ds1, columns={"x": "id * 2"}, batch_size=2
        )
    ]
    assert len(partial_calls_1) == 2
    assert partial_ds1._default_scan_options == sub_dict_opts
    assert (
        pa.Table.from_batches(partial_batches1)
        .sort_by("_distance")
        .equals(expected_dict.sort_by("_distance"))
    )

    partial_calls_2 = []

    def _partial_bound(self, *args, **kwargs):
        partial_calls_2.append(kwargs)
        return lance.LanceDataset.scanner(self, *args, **kwargs)

    partial_ds2 = lance.dataset(tmp_path, default_scan_options=dict(sub_dict_opts))
    partial_ds2.scanner = functools.partial(
        types.MethodType(_partial_bound, partial_ds2)
    )
    partial_batches2 = [
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(
            partial_ds2, columns={"x": "id * 2"}, batch_size=2
        )
    ]
    assert len(partial_calls_2) == 2
    assert partial_ds2._default_scan_options == sub_dict_opts
    assert (
        pa.Table.from_batches(partial_batches2)
        .sort_by("_distance")
        .equals(expected_dict.sort_by("_distance"))
    )

    # Opaque closure and callable instance overrides are never bypassed,
    # keeping non-conflicting overrides intact and preserving the underlying
    # scanner's conflict error when default_scan_options also has columns.
    non_conflict_opts = {
        "nearest": query,
        "with_row_id": 1,
        "with_row_address": 1,
    }
    closure_ds = lance.dataset(tmp_path, default_scan_options=dict(non_conflict_opts))
    orig_scanner = closure_ds.scanner
    closure_calls = []

    def _closure(*args, **kwargs):
        closure_calls.append(kwargs)
        return orig_scanner(*args, **kwargs)

    closure_ds.scanner = _closure
    closure_batches = [
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(
            closure_ds, columns={"x": "id * 2"}, batch_size=2
        )
    ]
    assert len(closure_calls) == 2
    assert closure_ds._default_scan_options == non_conflict_opts
    assert (
        pa.Table.from_batches(closure_batches)
        .sort_by("_distance")
        .equals(expected_dict.sort_by("_distance"))
    )

    class _CallableOverride:
        def __init__(self, target):
            self.target = target
            self.calls = []

        def __call__(self, *args, **kwargs):
            self.calls.append(kwargs)
            return lance.LanceDataset.scanner(self.target, *args, **kwargs)

    callable_ds = lance.dataset(tmp_path, default_scan_options=dict(non_conflict_opts))
    callable_override = _CallableOverride(callable_ds)
    callable_ds.scanner = callable_override
    callable_batches = [
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(
            callable_ds, columns={"x": "id * 2"}, batch_size=2
        )
    ]
    assert len(callable_override.calls) == 2
    assert callable_ds._default_scan_options == non_conflict_opts
    assert (
        pa.Table.from_batches(callable_batches)
        .sort_by("_distance")
        .equals(expected_dict.sort_by("_distance"))
    )

    # Multi-batch combine_chunks().to_batches() output preserves every row when
    # even_batches=True and raises instead of breaking equal counts otherwise.
    import types as _types

    split_chunks = _rechunk_table(expected, 1)
    real_from_batches = pa.Table.from_batches

    class _MultiBatchTable:
        def __init__(self, batches):
            self._batches = batches

        def combine_chunks(self):
            return self

        def to_batches(self):
            return self._batches

    def _patched_from_batches(batches, schema=None):
        if len(batches) == 2 and sum(b.num_rows for b in batches) == 2:
            return _MultiBatchTable(list(batches))
        return real_from_batches(batches, schema=schema)

    fake_table = _types.SimpleNamespace(from_batches=_patched_from_batches)
    fake_pa = _types.SimpleNamespace(Table=fake_table)

    split_ds = _StreamedSearchDataset(
        tmp_path, split_chunks[:4], default_scan_options={"nearest": query}
    )
    with monkeypatch.context() as mp:
        mp.setattr(lance.sampler, "pa", fake_pa)
        got_r0 = list(
            ShardedBatchSampler(0, 2, even_batches=True)(
                split_ds, columns=["id"], batch_size=2
            )
        )
        got_r1 = list(
            ShardedBatchSampler(1, 2, even_batches=True)(
                split_ds, columns=["id"], batch_size=2
            )
        )
    assert [b["id"].to_pylist() for b in got_r0] == [
        split_chunks[0]["id"].to_pylist(),
        split_chunks[1]["id"].to_pylist(),
    ]
    assert [b["id"].to_pylist() for b in got_r1] == [
        split_chunks[2]["id"].to_pylist(),
        split_chunks[3]["id"].to_pylist(),
    ]

    for rank in (0, 1):
        with monkeypatch.context() as mp:
            mp.setattr(lance.sampler, "pa", fake_pa)
            with pytest.raises(ValueError, match="equal batch counts"):
                next(
                    iter(
                        ShardedBatchSampler(rank, 2, even_batches=False)(
                            split_ds, columns=["id"], batch_size=2
                        )
                    )
                )

    # Asymmetric complete rounds under even_batches=False reject the round on
    # every rank before any rank yields a batch (both split directions).
    asym_cases = (
        split_chunks[:3],
        [chunks[0], split_chunks[2], split_chunks[3]],
    )
    for asym_chunks in asym_cases:
        asym_ds = _StreamedSearchDataset(
            tmp_path, asym_chunks, default_scan_options={"nearest": query}
        )
        for rank in (0, 1):
            with monkeypatch.context() as mp:
                mp.setattr(lance.sampler, "pa", fake_pa)
                with pytest.raises(ValueError, match="equal batch counts"):
                    next(
                        iter(
                            ShardedBatchSampler(rank, 2, even_batches=False)(
                                asym_ds, columns=["id"], batch_size=2
                            )
                        )
                    )

    # An incomplete trailing round under even_batches=False is discarded on
    # every rank without raising even if its pending batch had multiple chunks.
    short_split_ds = _StreamedSearchDataset(
        tmp_path, split_chunks[:2], default_scan_options={"nearest": query}
    )
    for rank in (0, 1):
        with monkeypatch.context() as mp:
            mp.setattr(lance.sampler, "pa", fake_pa)
            assert (
                list(
                    ShardedBatchSampler(rank, 2, even_batches=False)(
                        short_split_ds, columns=["id"], batch_size=2
                    )
                )
                == []
            )

    # _shuffle_batches preserves seeded drain order (matching rng.shuffle + yield from).
    items = _rechunk_table(expected, 1)
    shuf_sampler = ShardedBatchSampler(0, 1, randomize=True, seed=19)
    shuf_sampler.set_epoch(3)
    got_order = [b["id"].to_pylist() for b in shuf_sampler._shuffle_batches(items)]
    expected_items = list(items)
    random.Random(19 + 3).shuffle(expected_items)
    assert got_order == [b["id"].to_pylist() for b in expected_items]

    # Generator frame drops yielded batch references before pulling the next one.
    for even_flag in (True, False):
        ds.consumed = 0
        it_ref = ShardedBatchSampler(
            0, 2, even_batches=even_flag
        )._iter_saved_search_batches(
            ds, batch_size=2, columns=["id"], batch_readahead=1, with_row_id=None
        )
        first_ref = next(it_ref)
        frame_locals = inspect.getgeneratorlocals(it_ref)
        assert not any(v is first_ref for v in frame_locals.values())
        assert frame_locals.get("my_round_batch") is None
        assert frame_locals.get("holder", []) == []
        assert not frame_locals.get("combined")
        assert frame_locals.get("current_chunks", []) == []
        list(it_ref)


def test_saved_search_streaming_misaligned_and_even_batches(tmp_path):
    data = pa.table(
        {
            "id": range(8),
            "vec": pa.FixedSizeListArray.from_arrays(np.arange(16, dtype="float32"), 2),
        }
    )
    lance.write_dataset(data, tmp_path, max_rows_per_file=2)
    base_query = {"column": "vec", "q": np.array([14, 15], dtype="float32")}
    batch_size = 2

    tables_by_total: dict[int, pa.Table] = {}
    for total in range(8):
        if total == 0:
            opts = {"nearest": {**base_query, "k": 1}, "filter": "id < 0"}
        else:
            opts = {"nearest": {**base_query, "k": total}}
        tables_by_total[total] = lance.dataset(
            tmp_path, default_scan_options=opts
        ).to_table(columns=["id"])
        assert tables_by_total[total].num_rows == total

    empty_batch = tables_by_total[0].schema.empty_table().to_batches()
    empty_zero = (
        empty_batch[0]
        if empty_batch
        else pa.RecordBatch.from_arrays(
            [pa.array([], type=f.type) for f in tables_by_total[0].schema],
            schema=tables_by_total[0].schema,
        )
    )
    stream_ds = _StreamedSearchDataset(
        tmp_path,
        [],
        default_scan_options={"nearest": {**base_query, "k": 1}},
    )

    for total in range(8):
        table = tables_by_total[total]
        for scanner_batch_size in (1, 3, 5):
            raw_chunks = _rechunk_table(table, scanner_batch_size)
            # Interleave empty batches so 0-row chunks never flush pending state.
            chunks = [empty_zero]
            for chunk in raw_chunks:
                chunks.append(chunk)
                chunks.append(empty_zero)
            stream_ds._stream_batches = chunks
            for world_size in (2, 3):
                for even_batches in (True, False):
                    per_rank_counts = []
                    for rank in range(world_size):
                        sampler = ShardedBatchSampler(
                            rank, world_size, even_batches=even_batches
                        )
                        actual = list(
                            sampler(stream_ds, columns=["id"], batch_size=batch_size)
                        )
                        expected_starts = list(sampler._batch_starts(total, batch_size))
                        expected_batches = [
                            table.slice(start, min(batch_size, total - start))
                            .combine_chunks()
                            .to_batches()[0]
                            for start in expected_starts
                        ]
                        assert len(actual) == len(expected_batches)
                        for got, want in zip(actual, expected_batches):
                            assert got.equals(want)
                        per_rank_counts.append(len(actual))
                    if not even_batches:
                        assert len(set(per_rank_counts)) == 1

    # End-to-end check on real LanceDataset for world_size=3 with partial last
    # batch (total=5 -> 3 kept batches, 1-row tail) and dropped tail (total=7).
    for total, expected_kept_rows in ((5, 5), (7, 6)):
        view = lance.dataset(
            tmp_path,
            default_scan_options={"nearest": {**base_query, "k": total}},
        )
        expected = view.to_table(columns=["id"]).slice(0, expected_kept_rows)
        rank_batches = [
            list(
                ShardedBatchSampler(rank, 3, even_batches=False)(
                    view, columns=["id"], batch_size=2
                )
            )
            for rank in range(3)
        ]
        assert [len(batches) for batches in rank_batches] == [1, 1, 1]
        combined = pa.Table.from_batches(
            [rank_batches[0][0], rank_batches[1][0], rank_batches[2][0]]
        )
        assert combined.equals(expected)


def test_saved_search_streaming_zero_columns(tmp_path):
    data = pa.table(
        {
            "id": range(8),
            "vec": pa.FixedSizeListArray.from_arrays(np.arange(16, dtype="float32"), 2),
        }
    )
    lance.write_dataset(data, tmp_path, max_rows_per_file=2)
    base_query = {"column": "vec", "q": np.array([14, 15], dtype="float32")}
    batch_size = 2

    for total in (5, 7):
        opts = {
            "nearest": {**base_query, "k": total},
            "disable_scoring_autoprojection": True,
        }
        view = lance.dataset(tmp_path, default_scan_options=opts)
        table = view.to_table(columns=[])
        assert table.num_columns == 0
        assert table.num_rows == total
        stream_ds = _StreamedSearchDataset(tmp_path, [], default_scan_options=opts)

        for scanner_batch_size in (1, 3, 5):
            stream_ds._stream_batches = _rechunk_table(table, scanner_batch_size)
            for world_size in (2, 3):
                for even_batches in (True, False):
                    for rank in range(world_size):
                        sampler = ShardedBatchSampler(
                            rank, world_size, even_batches=even_batches
                        )
                        actual = list(
                            sampler(stream_ds, columns=[], batch_size=batch_size)
                        )
                        expected_lengths = [
                            min(batch_size, total - start)
                            for start in sampler._batch_starts(total, batch_size)
                        ]
                        assert all(b.num_columns == 0 for b in actual)
                        assert [b.num_rows for b in actual] == expected_lengths

        # End-to-end check on real LanceDataset with even_batches=False.
        even_ranks = [
            list(
                ShardedBatchSampler(rank, 2, even_batches=False)(
                    view, columns=[], batch_size=2
                )
            )
            for rank in range(2)
        ]
        assert len({len(batches) for batches in even_ranks}) == 1
        assert all(b.num_columns == 0 for batches in even_ranks for b in batches)
        expected_rows = min(total, (total // 2 + total % 2) // 2 * 2 * 2)
        assert (
            sum(b.num_rows for batches in even_ranks for b in batches) == expected_rows
        )


def test_saved_search_streaming_randomize(tmp_path):
    data = pa.table(
        {
            "id": range(20),
            "vec": pa.FixedSizeListArray.from_arrays(np.arange(40, dtype="float32"), 2),
        }
    )
    lance.write_dataset(data, tmp_path, max_rows_per_file=5)
    query = {"column": "vec", "q": np.array([38, 39], dtype="float32"), "k": 12}
    view = lance.dataset(tmp_path, default_scan_options={"nearest": query})
    expected = view.to_table(columns=["id"])

    # Determinism for the same seed and epoch, and multiset equality across ranks.
    def collect(epoch: int, even_batches: bool = True, batch_size: int = 1):
        out = []
        for rank in range(2):
            sampler = ShardedBatchSampler(
                rank, 2, randomize=True, seed=7, even_batches=even_batches
            )
            sampler.set_epoch(epoch)
            out.append(list(sampler(view, columns=["id"], batch_size=batch_size)))
        return out

    run_a = collect(epoch=0)
    run_b = collect(epoch=0)
    for rank in range(2):
        assert [b["id"].to_pylist() for b in run_a[rank]] == [
            b["id"].to_pylist() for b in run_b[rank]
        ]
        assert [b["_distance"].to_pylist() for b in run_a[rank]] == [
            b["_distance"].to_pylist() for b in run_b[rank]
        ]

    combined = pa.Table.from_batches([b for batches in run_a for b in batches]).sort_by(
        "_distance"
    )
    assert combined.equals(expected.sort_by("_distance"))

    # Different epochs change shuffle order.
    run_epoch1 = collect(epoch=1)
    assert [b["id"].to_pylist() for b in run_a[0]] != [
        b["id"].to_pylist() for b in run_epoch1[0]
    ]

    # even_batches=False with randomize=True keeps equal batch counts per rank.
    query5 = {"column": "vec", "q": np.array([38, 39], dtype="float32"), "k": 5}
    view5 = lance.dataset(tmp_path, default_scan_options={"nearest": query5})
    expected5 = view5.to_table(columns=["id"]).slice(0, 4)
    even_rand = [
        list(
            ShardedBatchSampler(rank, 2, randomize=True, seed=11, even_batches=False)(
                view5, columns=["id"], batch_size=2
            )
        )
        for rank in range(2)
    ]
    assert [len(batches) for batches in even_rand] == [1, 1]
    assert (
        pa.Table.from_batches([b for batches in even_rand for b in batches])
        .sort_by("_distance")
        .equals(expected5.sort_by("_distance"))
    )

    # Exercises bounded shuffle buffer eviction (> 256 batches per rank) while
    # preserving exact multiset equality and determinism.
    many_rows = pa.table({"id": np.arange(530, dtype=np.int64)})
    many_chunks = _rechunk_table(many_rows, 3)
    ds_many = _StreamedSearchDataset(
        tmp_path, many_chunks, default_scan_options={"nearest": query}
    )
    rank0_a = list(
        ShardedBatchSampler(0, 2, randomize=True, seed=3)(
            ds_many, columns=["id"], batch_size=1
        )
    )
    rank0_b = list(
        ShardedBatchSampler(0, 2, randomize=True, seed=3)(
            ds_many, columns=["id"], batch_size=1
        )
    )
    rank1_a = list(
        ShardedBatchSampler(1, 2, randomize=True, seed=3)(
            ds_many, columns=["id"], batch_size=1
        )
    )
    assert len(rank0_a) == 265
    assert [b["id"].to_pylist() for b in rank0_a] == [
        b["id"].to_pylist() for b in rank0_b
    ]
    assert [b["id"].to_pylist() for b in rank0_a] != [[i] for i in range(0, 530, 2)]
    all_many = pa.Table.from_batches(rank0_a + rank1_a).sort_by("id")
    assert all_many.equals(many_rows)


@pytest.mark.parametrize("data_storage_version", ["2.2", "2.0"])
@pytest.mark.parametrize("enable_stable_row_ids", [False, True])
def test_saved_fts_narrow_scan_bounds_payload_memory(
    tmp_path, data_storage_version, enable_stable_row_ids
):
    n_rows = 2000
    payload_bytes = 4096
    batch_size = 32
    data = pa.table(
        {
            "id": pa.array(range(n_rows), type=pa.int64()),
            "text": pa.array([f"hello world token {i}" for i in range(n_rows)]),
            "payload": pa.array(
                [b"p" * payload_bytes for _ in range(n_rows)], type=pa.binary()
            ),
        }
    )
    ds = lance.write_dataset(
        data,
        tmp_path,
        data_storage_version=data_storage_version,
        enable_stable_row_ids=enable_stable_row_ids,
    )
    ds.create_scalar_index("text", index_type="INVERTED")
    view = lance.dataset(tmp_path, default_scan_options={"full_text_query": "hello"})

    # Confirm the native FTS scanner still emits all hits in one giant batch
    # while the narrow ID/score scan skips LanceRead completely.
    full_first_batch = next(
        view.scanner(batch_size=batch_size, scan_in_order=True).to_batches()
    )
    assert full_first_batch.num_rows == n_rows
    full_bytes = full_first_batch.get_total_buffer_size()
    del full_first_batch

    narrow_scanner = view.scanner(
        columns=["_score"],
        batch_size=batch_size,
        scan_in_order=True,
        include_deleted_rows=False,
        with_row_id=True,
    )
    assert "LanceRead:" not in narrow_scanner.explain_plan(verbose=False)
    narrow_table = narrow_scanner.to_table()
    assert narrow_table.num_rows == n_rows
    narrow_bytes = narrow_table.get_total_buffer_size()
    del narrow_table

    expected = view.to_table(columns=["id", "text", "payload"])
    all_batches = []
    max_batch_bytes = 0
    for rank in range(2):
        for batch in ShardedBatchSampler(rank, 2)(
            view, columns=["id", "text", "payload"], batch_size=batch_size
        ):
            max_batch_bytes = max(max_batch_bytes, batch.get_total_buffer_size())
            all_batches.append(batch)

    assert narrow_bytes + max_batch_bytes < full_bytes * 0.10
    combined = pa.Table.from_batches(all_batches)
    assert combined.num_rows == n_rows
    assert combined.schema.names == expected.schema.names
    assert combined.sort_by([("id", "ascending")]).equals(
        expected.sort_by([("id", "ascending")])
    )


def test_saved_search_narrow_projections_and_alias_collisions(tmp_path):
    n_rows = 40
    data = pa.table(
        {
            "id": pa.array(range(n_rows), type=pa.int64()),
            "text": pa.array([f"hello alpha item {i}" for i in range(n_rows)]),
            "payload": pa.array([f"pay-{i}".encode() for i in range(n_rows)]),
            "s": pa.StructArray.from_arrays(
                [
                    pa.array(range(n_rows)),
                    pa.StructArray.from_arrays(
                        [pa.array([i * 10 for i in range(n_rows)])], ["c"]
                    ),
                ],
                ["b", "sub"],
            ),
            "a`b": pa.array([i + 100 for i in range(n_rows)]),
        },
        metadata={b"custom_meta": b"v1"},
    )
    ds = lance.write_dataset(data, tmp_path, max_rows_per_file=10)
    ds.create_scalar_index("text", index_type="INVERTED")
    view = lance.dataset(tmp_path, default_scan_options={"full_text_query": "hello"})

    cases = [
        {"x": "id * 2", "sc": "_score * 10"},
        {"mix": "id + _score", "payload": "payload"},
        {"_rowid": "_score * 10", "x": "id"},
        {"_rowid": "id * 10", "x": "id"},
        {"_score": "_score * 10", "x": "id"},
        {"_score": "id * 2", "x": "id"},
        ["s.b", "s.sub.c"],
        ["a`b"],
        ["`a``b`"],
        {"s.sub.c": "`s`.`sub`.`c`", "x": "id"},
    ]
    for cols in cases:
        expected = view.to_table(columns=cols)
        batches = [
            b
            for rank in range(2)
            for b in ShardedBatchSampler(rank, 2)(view, columns=cols, batch_size=7)
        ]
        got = pa.Table.from_batches(batches)
        assert got.schema.names == expected.schema.names, f"cols={cols}"
        assert got.schema.metadata == expected.schema.metadata, f"cols={cols}"
        sort_col = "x" if "x" in got.schema.names else got.schema.names[0]
        if sort_col in ("_score", "_rowid") and isinstance(cols, dict):
            sort_keys = [(c, "ascending") for c in got.schema.names]
        else:
            sort_keys = [(sort_col, "ascending")]
        assert got.sort_by(sort_keys).equals(expected.sort_by(sort_keys)), (
            f"cols={cols}"
        )


def test_saved_search_narrow_multi_query_and_flags(tmp_path):
    from lance.dataset import ColumnOrdering

    n_rows = 30
    data = pa.table(
        {
            "id": pa.array(range(n_rows), type=pa.int64()),
            "text": pa.array([f"hello item {i}" for i in range(n_rows)]),
            "vec": pa.FixedSizeListArray.from_arrays(
                pa.array(np.arange(n_rows * 4, dtype=np.float32)), 4
            ),
        }
    )
    ds = lance.write_dataset(data, tmp_path, max_rows_per_file=8)
    ds.create_scalar_index("text", index_type="INVERTED")

    # Multi-query nearest produces duplicate _rowid values across query_index 0 and 1.
    q = np.array([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=np.float32)
    for disable_auto in (False, True):
        for cols in (["id"], ["id", "_distance"]):
            view = lance.dataset(
                tmp_path,
                default_scan_options={
                    "nearest": {"column": "vec", "q": q, "k": 5},
                    "disable_scoring_autoprojection": disable_auto,
                },
            )
            expected = view.to_table(columns=cols)
            batches = [
                b
                for rank in range(2)
                for b in ShardedBatchSampler(rank, 2)(view, columns=cols, batch_size=3)
            ]
            got = pa.Table.from_batches(batches)
            assert got.schema.names == expected.schema.names
            assert got.num_rows == 10
            assert got.sort_by(
                [("query_index", "ascending"), ("id", "ascending")]
            ).equals(
                expected.sort_by([("query_index", "ascending"), ("id", "ascending")])
            )

    # Saved filter, offset, limit, order_by, row flags, and empty hit set.
    fts_opts = {
        "full_text_query": "hello",
        "filter": "id < 20",
        "offset": 3,
        "limit": 10,
        "order_by": [ColumnOrdering("id", ascending=False)],
        "with_row_id": True,
        "with_row_address": True,
    }
    fts_view = lance.dataset(tmp_path, default_scan_options=fts_opts)
    for with_row_id in (None, False, True):
        expected = fts_view.to_table(columns=["id"], with_row_id=with_row_id)
        batches = [
            b
            for rank in range(2)
            for b in ShardedBatchSampler(rank, 2)(
                fts_view, columns=["id"], batch_size=3, with_row_id=with_row_id
            )
        ]
        got = pa.Table.from_batches(batches)
        assert got.schema.names == expected.schema.names
        assert got.equals(expected) or got.sort_by([("id", "descending")]).equals(
            expected.sort_by([("id", "descending")])
        )

    empty_view = lance.dataset(
        tmp_path, default_scan_options={"full_text_query": "nomatchtokenxyz"}
    )
    assert (
        list(ShardedBatchSampler(0, 2)(empty_view, columns=["id"], batch_size=4)) == []
    )

    zero_col_view = lance.dataset(
        tmp_path,
        default_scan_options={
            "full_text_query": "hello",
            "disable_scoring_autoprojection": True,
        },
    )
    zc_batches = [
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(zero_col_view, columns=[], batch_size=7)
    ]
    assert all(b.num_columns == 0 for b in zc_batches)
    assert sum(b.num_rows for b in zc_batches) == n_rows

    # Literal float32 _score column must still resolve to computed FTS _score.
    lit_path = tmp_path / "lit_score"
    lit_ds = lance.write_dataset(
        pa.table(
            {
                "id": [0, 1, 2],
                "text": ["hello a", "hello b", "hello c"],
                "_score": pa.array([100.0, 200.0, 300.0], type=pa.float32()),
            }
        ),
        lit_path,
    )
    lit_ds.create_scalar_index("text", index_type="INVERTED")
    lit_view = lance.dataset(
        lit_path, default_scan_options={"full_text_query": "hello"}
    )
    lit_expected = lit_view.to_table(columns={"sc": "_score * 10", "id": "id"})
    lit_got = pa.Table.from_batches(
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(
            lit_view, columns={"sc": "_score * 10", "id": "id"}, batch_size=2
        )
    )
    assert lit_got.sort_by([("id", "ascending")]).equals(
        lit_expected.sort_by([("id", "ascending")])
    )


def test_saved_search_narrow_full_permutation_and_snapshot_pinning(tmp_path):
    n_rows = 600
    data = pa.table(
        {
            "id": pa.array(range(n_rows), type=pa.int64()),
            "text": pa.array([f"hello doc {i}" for i in range(n_rows)]),
        }
    )
    ds = lance.write_dataset(data, tmp_path, enable_stable_row_ids=True)
    ds.create_scalar_index("text", index_type="INVERTED")
    view = lance.dataset(tmp_path, default_scan_options={"full_text_query": "hello"})

    # With 600 hits, batch_size=1, and 2 ranks (300 batches/rank > 256), the
    # narrow-scan path restores exact full-shard permutation matching _batch_starts.
    full_ids = view.to_table(columns=["id"])["id"].to_pylist()
    sampler = ShardedBatchSampler(0, 2, randomize=True, seed=13)
    sampler.set_epoch(2)
    got_ids = [
        b["id"].to_pylist()[0] for b in sampler(view, columns=["id"], batch_size=1)
    ]
    expected_ids = [full_ids[start] for start in sampler._batch_starts(n_rows, 1)]
    assert len(got_ids) == 300
    assert got_ids == expected_ids

    # Concurrent update() after iteration starts must not affect later batches.
    it = iter(ShardedBatchSampler(0, 2)(view, columns=["id"], batch_size=10))
    first = next(it)
    ds.update({"id": "id + 10000"})
    rest = list(it)
    all_ids = [x for b in [first, *rest] for x in b["id"].to_pylist()]
    assert all(0 <= x < n_rows for x in all_ids)
    assert len(all_ids) == n_rows // 2


def test_saved_search_narrow_quoted_scores_blobs_query_index_and_case_when(tmp_path):
    # 1. Quoted `_score` / `_distance` alongside literal float32 columns must
    # return computed search values (not stored 100.0) without LanceRead on FTS.
    lit_path = tmp_path / "quoted_scores"
    lit_tbl = pa.table(
        {
            "id": [0, 1, 2],
            "text": ["hello a", "hello b", "hello c"],
            "vec": pa.FixedSizeListArray.from_arrays(
                pa.array(np.arange(12, dtype=np.float32)), 4
            ),
            "_score": pa.array([100.0, 200.0, 300.0], type=pa.float32()),
            "_distance": pa.array([100.0, 200.0, 300.0], type=pa.float32()),
        }
    )
    lit_ds = lance.write_dataset(lit_tbl, lit_path)
    lit_ds.create_scalar_index("text", index_type="INVERTED")

    fts_lit = lance.dataset(lit_path, default_scan_options={"full_text_query": "hello"})
    q_score_exp = fts_lit.to_table(columns=["id", "`_score`"])
    q_score_got = pa.Table.from_batches(
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(
            fts_lit, columns=["id", "`_score`"], batch_size=2
        )
    )
    assert "LanceRead:" not in fts_lit.scanner(
        columns=["`_score`"], with_row_id=True, include_deleted_rows=False
    ).explain_plan(verbose=False)
    assert q_score_got.schema.names == q_score_exp.schema.names
    assert all(v < 1.0 for v in q_score_got.column("`_score`").to_pylist())
    assert q_score_got.sort_by([("id", "ascending")]).equals(
        q_score_exp.sort_by([("id", "ascending")])
    )

    nn_lit = lance.dataset(
        lit_path,
        default_scan_options={"nearest": {"column": "vec", "q": [0, 1, 2, 3], "k": 3}},
    )
    q_dist_exp = nn_lit.to_table(columns=["id", "`_distance`"])
    q_dist_got = pa.Table.from_batches(
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(
            nn_lit, columns=["id", "`_distance`"], batch_size=2
        )
    )
    assert q_dist_got.schema.names == q_dist_exp.schema.names
    assert q_dist_got.sort_by([("id", "ascending")]).equals(
        q_dist_exp.sort_by([("id", "ascending")])
    )

    # 2. blob_handling="all_binary" falls back cleanly when take_row_ids returns
    # blob descriptors instead of materialized large_binary bytes.
    blob_path = tmp_path / "blobs"
    blob_schema = pa.schema(
        [
            pa.field("id", pa.int64()),
            pa.field("text", pa.string()),
            pa.field(
                "blob", pa.large_binary(), metadata={"lance-encoding:blob": "true"}
            ),
        ]
    )
    blob_ds = lance.write_dataset(
        pa.table(
            {
                "id": [0, 1, 2],
                "text": ["hello a", "hello b", "hello c"],
                "blob": [b"aaa", b"bbb", b"ccc"],
            },
            schema=blob_schema,
        ),
        blob_path,
    )
    blob_ds.create_scalar_index("text", index_type="INVERTED")
    blob_view = lance.dataset(
        blob_path,
        default_scan_options={
            "full_text_query": "hello",
            "blob_handling": "all_binary",
        },
    )
    blob_exp = blob_view.to_table(columns=["id", "blob"])
    blob_got = pa.Table.from_batches(
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(
            blob_view, columns=["id", "blob"], batch_size=2
        )
    )
    assert pa.types.is_large_binary(blob_got.schema.field("blob").type)
    assert blob_got.sort_by([("id", "ascending")]).equals(
        blob_exp.sort_by([("id", "ascending")])
    )

    # 3. Physical int32 query_index on indexed FTS stays on the narrow path,
    # bounds yielded batch payload bytes, and keeps full-shard permutation.
    qi_path = tmp_path / "phys_query_index"
    n_rows = 520
    payload_bytes = 4096
    qi_ds = lance.write_dataset(
        pa.table(
            {
                "id": pa.array(range(n_rows), type=pa.int64()),
                "text": pa.array([f"hello token {i}" for i in range(n_rows)]),
                "query_index": pa.array(range(n_rows), type=pa.int32()),
                "payload": pa.array(
                    [b"q" * payload_bytes for _ in range(n_rows)], type=pa.binary()
                ),
            }
        ),
        qi_path,
    )
    qi_ds.create_scalar_index("text", index_type="INVERTED")
    qi_view = lance.dataset(qi_path, default_scan_options={"full_text_query": "hello"})
    assert "LanceRead:" not in qi_view.scanner(
        columns=["_score"], with_row_id=True, include_deleted_rows=False
    ).explain_plan(verbose=False)
    full_bytes = next(
        qi_view.scanner(batch_size=16, scan_in_order=True).to_batches()
    ).get_total_buffer_size()
    max_batch_bytes = 0
    qi_batches = []
    for rank in range(2):
        for batch in ShardedBatchSampler(rank, 2)(qi_view, batch_size=16):
            max_batch_bytes = max(max_batch_bytes, batch.get_total_buffer_size())
            qi_batches.append(batch)
    assert max_batch_bytes < full_bytes * 0.15
    qi_got = pa.Table.from_batches(qi_batches)
    qi_exp = qi_view.to_table()
    assert qi_got.sort_by([("id", "ascending")]).equals(
        qi_exp.sort_by([("id", "ascending")])
    )

    qi_ids_order = qi_exp["id"].to_pylist()
    perm_sampler = ShardedBatchSampler(0, 2, randomize=True, seed=5)
    perm_sampler.set_epoch(1)
    perm_ids = [
        b["id"].to_pylist()[0]
        for b in perm_sampler(qi_view, columns=["id"], batch_size=1)
    ]
    assert perm_ids == [
        qi_ids_order[st] for st in perm_sampler._batch_starts(n_rows, 1)
    ]

    # 4. Mixed SQL CASE WHEN expression combining _score and payload matches scan.
    case_cols = {
        "picked": "CASE WHEN _score > 0 THEN payload ELSE NULL END",
        "id": "id",
    }
    case_exp = qi_view.to_table(columns=case_cols)
    case_got = pa.Table.from_batches(
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(qi_view, columns=case_cols, batch_size=16)
    )
    assert case_got.schema.names == case_exp.schema.names
    assert case_got.sort_by([("id", "ascending")]).equals(
        case_exp.sort_by([("id", "ascending")])
    )

    # 5. Physical binary `_distance` column on indexed FTS stays out of the
    # narrow scan and matches to_table().
    dist_path = tmp_path / "fts_phys_distance"
    dist_ds = lance.write_dataset(
        pa.table(
            {
                "id": [0, 1, 2],
                "text": ["hello a", "hello b", "hello c"],
                "_distance": [b"d0", b"d1", b"d2"],
            }
        ),
        dist_path,
    )
    dist_ds.create_scalar_index("text", index_type="INVERTED")
    dist_view = lance.dataset(
        dist_path, default_scan_options={"full_text_query": "hello"}
    )
    assert "LanceRead:" not in dist_view.scanner(
        columns=["_score"], with_row_id=True, include_deleted_rows=False
    ).explain_plan(verbose=False)
    dist_exp = dist_view.to_table()
    dist_got = pa.Table.from_batches(
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(dist_view, batch_size=2)
    )
    assert dist_got.schema.names == dist_exp.schema.names
    assert dist_got.sort_by([("id", "ascending")]).equals(
        dist_exp.sort_by([("id", "ascending")])
    )

    # 6. Physical column literally named "`_score`" stays in take_names while
    # auto-projected computed `_score` retains its search score value.
    bt_path = tmp_path / "fts_backtick_score"
    bt_ds = lance.write_dataset(
        pa.table(
            {
                "id": [0, 1, 2],
                "text": ["hello a", "hello b", "hello c"],
                "`_score`": pa.array([200.0, 201.0, 202.0], type=pa.float32()),
            }
        ),
        bt_path,
    )
    bt_ds.create_scalar_index("text", index_type="INVERTED")
    bt_view = lance.dataset(bt_path, default_scan_options={"full_text_query": "hello"})
    bt_def_exp = bt_view.to_table()
    bt_def_got = pa.Table.from_batches(
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(bt_view, batch_size=2)
    )
    assert bt_def_got.schema.names == bt_def_exp.schema.names
    assert all(v < 1.0 for v in bt_def_got.column("_score").to_pylist())
    assert sorted(bt_def_got.column("`_score`").to_pylist()) == [200.0, 201.0, 202.0]
    assert bt_def_got.sort_by([("id", "ascending")]).equals(
        bt_def_exp.sort_by([("id", "ascending")])
    )
    for bt_cols in (["id", "`_score`"], ["id", "_score"]):
        bt_exp = bt_view.to_table(columns=bt_cols)
        bt_got = pa.Table.from_batches(
            b
            for rank in range(2)
            for b in ShardedBatchSampler(rank, 2)(
                bt_view, columns=bt_cols, batch_size=2
            )
        )
        assert bt_got.schema.names == bt_exp.schema.names
        assert bt_got.sort_by([("id", "ascending")]).equals(
            bt_exp.sort_by([("id", "ascending")])
        )

    # 7. Physical `_score` + 4 KiB binary `raw_score` keeps dict projection
    # `{"raw": "raw_score", "id": "id"}` bounded off the narrow scan while
    # `{"s": "(_score + 1)", "id": "id"}` still evaluates computed `_score`.
    raw_path = tmp_path / "fts_raw_score"
    raw_ds = lance.write_dataset(
        pa.table(
            {
                "id": pa.array(range(n_rows), type=pa.int64()),
                "text": pa.array([f"hello token {i}" for i in range(n_rows)]),
                "_score": pa.array(
                    [100.0 + i for i in range(n_rows)], type=pa.float32()
                ),
                "raw_score": pa.array(
                    [b"r" * payload_bytes for _ in range(n_rows)], type=pa.binary()
                ),
            }
        ),
        raw_path,
    )
    raw_ds.create_scalar_index("text", index_type="INVERTED")
    raw_view = lance.dataset(
        raw_path, default_scan_options={"full_text_query": "hello"}
    )
    raw_cols = {"raw": "raw_score", "id": "id"}
    raw_full_bytes = next(
        raw_view.scanner(
            columns=raw_cols, batch_size=16, scan_in_order=True
        ).to_batches()
    ).get_total_buffer_size()
    raw_plan = ShardedBatchSampler(0, 2)._plan_saved_search_narrow(
        raw_view, 16, raw_cols, 16, {}
    )
    assert raw_plan is not None
    assert "LanceRead:" not in raw_plan[2].explain_plan(verbose=False)
    raw_max_batch = 0
    raw_batches = []
    for rank in range(2):
        for batch in ShardedBatchSampler(rank, 2)(
            raw_view, columns=raw_cols, batch_size=16
        ):
            raw_max_batch = max(raw_max_batch, batch.get_total_buffer_size())
            raw_batches.append(batch)
    assert raw_max_batch < raw_full_bytes * 0.15
    assert (
        pa.Table.from_batches(raw_batches)
        .sort_by([("id", "ascending")])
        .equals(raw_view.to_table(columns=raw_cols).sort_by([("id", "ascending")]))
    )
    expr_cols = {"s": "(_score + 1)", "id": "id"}
    expr_exp = raw_view.to_table(columns=expr_cols)
    expr_got = pa.Table.from_batches(
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(
            raw_view, columns=expr_cols, batch_size=16
        )
    )
    assert all(v < 2.0 for v in expr_got.column("s").to_pylist())
    assert expr_got.sort_by([("id", "ascending")]).equals(
        expr_exp.sort_by([("id", "ascending")])
    )

    # 8. Uppercase physical `_SCORE`, non-nested block comments, and
    # dollar-prefixed `$_score` binary payload stay accurate and bounded.
    up_path = tmp_path / "fts_upper_score"
    up_ds = lance.write_dataset(
        pa.table(
            {
                "id": pa.array(range(n_rows), type=pa.int64()),
                "text": pa.array([f"hello token {i}" for i in range(n_rows)]),
                "_SCORE": pa.array(
                    [150.0 + i for i in range(n_rows)], type=pa.float32()
                ),
                "$_score": pa.array(
                    [b"d" * payload_bytes for _ in range(n_rows)], type=pa.binary()
                ),
            }
        ),
        up_path,
    )
    up_ds.create_scalar_index("text", index_type="INVERTED")
    up_view = lance.dataset(up_path, default_scan_options={"full_text_query": "hello"})
    up_list_exp = up_view.to_table(columns=["id", "_SCORE"])
    up_list_got = pa.Table.from_batches(
        b
        for rank in range(2)
        for b in ShardedBatchSampler(rank, 2)(
            up_view, columns=["id", "_SCORE"], batch_size=16
        )
    )
    assert up_list_got.sort_by([("id", "ascending")]).equals(
        up_list_exp.sort_by([("id", "ascending")])
    )
    for score_expr in ("(_score + 1)", "(1 + /* a /* b */ _score -- */\n)"):
        sc_cols = {"s": score_expr, "id": "id"}
        sc_exp = up_view.to_table(columns=sc_cols)
        sc_got = pa.Table.from_batches(
            b
            for rank in range(2)
            for b in ShardedBatchSampler(rank, 2)(
                up_view, columns=sc_cols, batch_size=16
            )
        )
        assert all(v < 2.0 for v in sc_got.column("s").to_pylist())
        assert sc_got.sort_by([("id", "ascending")]).equals(
            sc_exp.sort_by([("id", "ascending")])
        )
    dollar_cols = {"d": "$_score", "id": "id"}
    dollar_full = next(
        up_view.scanner(
            columns=dollar_cols, batch_size=16, scan_in_order=True
        ).to_batches()
    ).get_total_buffer_size()
    dollar_plan = ShardedBatchSampler(0, 2)._plan_saved_search_narrow(
        up_view, 16, dollar_cols, 16, {}
    )
    assert dollar_plan is not None
    assert "LanceRead:" not in dollar_plan[2].explain_plan(verbose=False)
    dollar_max = 0
    dollar_batches = []
    for rank in range(2):
        for batch in ShardedBatchSampler(rank, 2)(
            up_view, columns=dollar_cols, batch_size=16
        ):
            dollar_max = max(dollar_max, batch.get_total_buffer_size())
            dollar_batches.append(batch)
    assert dollar_max < dollar_full * 0.15
    assert (
        pa.Table.from_batches(dollar_batches)
        .sort_by([("id", "ascending")])
        .equals(up_view.to_table(columns=dollar_cols).sort_by([("id", "ascending")]))
    )

    # 9. Ambiguous comma-space or multiline delimiter-containing physical names
    # alongside `_SCORE` must fail safe to the narrow scan so computed `_score`
    # is returned.
    amb_col = "x], num_fragments=1\ny"
    amb_path = tmp_path / "fts_ambiguous_proj"
    amb_ds = lance.write_dataset(
        pa.table(
            {
                "id": [0, 1, 2],
                "text": ["hello a", "hello b", "hello c"],
                "a": pa.array([1.0, 1.0, 1.0], type=pa.float32()),
                "_SCORE": pa.array([150.0, 160.0, 170.0], type=pa.float32()),
                "a, _SCORE": pa.array([b"x0", b"x1", b"x2"], type=pa.binary()),
                amb_col: pa.array([1.0, 1.0, 1.0], type=pa.float32()),
            }
        ),
        amb_path,
    )
    amb_ds.create_scalar_index("text", index_type="INVERTED")
    amb_view = lance.dataset(
        amb_path, default_scan_options={"full_text_query": "hello"}
    )
    for amb_expr in ("a + _score", f"`{amb_col}` + _score"):
        amb_cols = {"s": amb_expr, "id": "id"}
        amb_exp = amb_view.to_table(columns=amb_cols)
        amb_got = pa.Table.from_batches(
            b
            for rank in range(2)
            for b in ShardedBatchSampler(rank, 2)(
                amb_view, columns=amb_cols, batch_size=2
            )
        )
        assert all(v < 2.0 for v in amb_got.column("s").to_pylist())
        assert amb_got.sort_by([("id", "ascending")]).equals(
            amb_exp.sort_by([("id", "ascending")])
        )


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
