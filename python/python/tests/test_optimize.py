# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors
import json
import multiprocessing
import pickle
import random
import shutil
import uuid
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Optional

import lance
import numpy as np
import pyarrow as pa
import pytest
from lance.commit import CommitConflictError
from lance.dataset import LANCE_COMMIT_MESSAGE_KEY
from lance.file import LanceFileReader
from lance.lance import Compaction
from lance.optimize import (
    CompactionCommitError,
    CompactionOptions,
    CompactionTask,
    OptimizeIndexMerge,
    OptimizeIndexTask,
    OptimizeIndices,
    RewriteResult,
)
from lance.vector import vec_to_table


def test_dataset_optimize(tmp_path: Path):
    base_dir = tmp_path / "dataset"
    data = pa.table({"a": range(1000), "b": range(1000)})

    dataset = lance.write_dataset(data, base_dir, max_rows_per_file=100)
    assert dataset.version == 1
    assert len(dataset.get_fragments()) == 10

    metrics = dataset.optimize.compact_files(
        target_rows_per_fragment=1000,
        materialize_deletions=False,
        num_threads=1,
        # Loose source budgets: all fragments still compact in one run.
        max_source_rows=100_000,
        max_source_bytes=1024 * 1024 * 1024,
    )

    assert metrics.fragments_removed == 10
    assert metrics.fragments_added == 1
    assert metrics.files_removed == 10
    assert metrics.files_added == 1

    assert dataset.version == 3


@pytest.mark.parametrize("large", [False, True])
@pytest.mark.parametrize("in_struct", [False, True])
@pytest.mark.parametrize("batch_size", [None, 1])
def test_compact_deleted_rows_beside_required_list_child(
    tmp_path: Path, batch_size, in_struct, large
):
    # The file with the new child has null lists for the deleted rows, and the stored
    # file still has their items. The live lists line up.
    def lists(name, nullable, values):
        item = pa.struct([pa.field(name, pa.int64(), nullable=nullable)])
        array = pa.array(values, pa.large_list(item) if large else pa.list_(item))
        return pa.StructArray.from_arrays([array], ["l"]) if in_struct else array

    def stored(name):
        values = [None if name == "null" else [{"p": 1}], [{"p": 2}, {"p": 3}], None]
        return pa.table({"id": range(3), "s": lists("p", True, values)})

    for name, new in [("null", [None, None]), ("items", [[{"z": 1}], None])]:
        dataset = lance.write_dataset(
            stored(name), tmp_path / name, data_storage_version="2.2"
        )
        dataset.delete("id = 1")
        dataset.add_columns(pa.table({"s": lists("z", False, new)}).to_reader())
        expected = dataset.to_table()

        options = {} if batch_size is None else {"batch_size": batch_size}
        dataset.optimize.compact_files(**options)
        assert dataset.get_fragments()[0].num_deletions == 0
        assert dataset.to_table() == expected


@pytest.mark.parametrize("nested", [False, True])
def test_compact_deleted_rows_beside_required_struct_child(tmp_path: Path, nested):
    # The new child is stored under a null struct for the deleted row, because the first
    # live row is null. The stored file still has a valid struct there.
    def structs(name, nullable, values):
        fields = [pa.field(name, pa.int64(), nullable=nullable)]
        array = pa.array(values, pa.struct(fields))
        return pa.StructArray.from_arrays([array], ["inner"]) if nested else array

    stored = structs("p", True, [None, {"p": 2}, {"p": 3}])
    dataset = lance.write_dataset(
        pa.table({"id": range(3), "s": stored}), tmp_path, data_storage_version="2.2"
    )
    dataset.delete("id = 1")
    new = structs("z", False, [None, {"z": 3}])
    dataset.add_columns(pa.table({"s": new}).to_reader())
    expected = dataset.to_table()

    dataset.optimize.compact_files()
    assert dataset.get_fragments()[0].num_deletions == 0
    assert dataset.to_table() == expected


def test_compact_deleted_null_struct_after_partial_merge_insert(tmp_path: Path):
    # The update stores its own null flags for the struct, and the deleted row is valid
    # in them. The stored file has a null struct there.
    fields = [pa.field("p", pa.int64(), nullable=False), pa.field("z", pa.int64())]
    values = [{"p": 1, "z": 1}, None, {"p": 3, "z": 3}]
    dataset = lance.write_dataset(
        pa.table({"id": range(3), "s": pa.array(values, pa.struct(fields))}),
        tmp_path,
        data_storage_version="2.2",
    )
    dataset.delete("id = 1")
    updates = pa.table({"id": [0], "s": pa.array([{"z": 10}], pa.struct(fields[1:]))})
    dataset.merge_insert("id").when_matched_update_all().execute(updates)
    expected = dataset.to_table()
    assert expected["s"].to_pylist() == [{"p": 1, "z": 10}, {"p": 3, "z": 3}]

    dataset.optimize.compact_files()
    assert dataset.get_fragments()[0].num_deletions == 0
    assert dataset.to_table() == expected


def test_compaction_options_keys_are_optional():
    assert CompactionOptions.__required_keys__ == frozenset()
    assert "source_budget_mode" in CompactionOptions.__optional_keys__
    assert "data_cache_bytes" in CompactionOptions.__optional_keys__
    assert "reclaim_dead_columns" in CompactionOptions.__optional_keys__
    assert "max_overlays_per_fragment" in CompactionOptions.__optional_keys__


@pytest.mark.parametrize("api", ["plan", "plan_with_budget", "execute", "commit"])
def test_compaction_none_uses_dataset_defaults(tmp_path: Path, api):
    data = pa.table({"a": range(12)})
    dataset = lance.write_dataset(data, tmp_path / "dataset", max_rows_per_file=2)
    configured_options = {
        "target_rows_per_fragment": 4,
        "max_rows_per_group": 2,
        "materialize_deletions": False,
        "materialize_deletions_threshold": 0.25,
        "defer_index_remap": True,
        "max_overlays_per_fragment": 3,
    }
    dataset.update_config(
        {
            f"lance.compaction.{key}": str(value).lower()
            for key, value in configured_options.items()
        }
    )
    options: CompactionOptions = {
        "target_rows_per_fragment": None,
        "max_rows_per_group": None,
        "materialize_deletions": None,
        "materialize_deletions_threshold": None,
        "defer_index_remap": None,
        "max_overlays_per_fragment": None,
    }

    if api in ("plan", "plan_with_budget"):
        if api == "plan":
            plan = Compaction.plan(dataset, options)
        else:
            plan = Compaction.plan_with_budget(dataset, options).plan
        planned_options = json.loads(plan.json())["options"]
        for key, value in configured_options.items():
            assert planned_options[key] == value
        assert len(plan.tasks) == 3
    else:
        if api == "execute":
            metrics = Compaction.execute(dataset, options)
        else:
            tasks = Compaction.plan(dataset, {}).tasks
            metrics = Compaction.commit(
                dataset, [task.execute(dataset) for task in tasks], options
            )
        assert metrics.fragments_removed == 6
        assert metrics.fragments_added == 3
        assert dataset.to_table().sort_by("a") == data


@pytest.mark.parametrize("configured_limit", [None, "none"])
def test_compaction_max_overlays_per_fragment(
    tmp_path: Path, enable_unstable_data_overlay_files, configured_limit
):
    data = pa.table({"id": range(6), "val": range(6)})
    base_dir = tmp_path / "dataset"
    dataset = lance.write_dataset(data, base_dir, max_rows_per_file=3)
    if configured_limit is not None:
        dataset.update_config(
            {"lance.compaction.max_overlays_per_fragment": configured_limit}
        )

    fragment = dataset.get_fragment(0)
    addr = fragment.to_table(with_row_address=True)["_rowaddr"].slice(1, 1)
    with fragment.write_overlay(["val"]) as writer:
        writer.write_batch(
            pa.table({"_rowaddr": addr, "val": pa.array([99], pa.int64())})
        )
        group = writer.finish()
    dataset = lance.LanceDataset.commit(
        dataset,
        lance.LanceOperation.DataOverlay([group]),
        read_version=dataset.version,
    )
    assert len(dataset.get_fragment(0).metadata.overlays) == 1

    # Full-size adjacent fragments: only the overlay trigger can select one.
    base = {"target_rows_per_fragment": 3}
    assert Compaction.plan(dataset, base).num_tasks() == 0
    assert (
        Compaction.plan(dataset, {**base, "max_overlays_per_fragment": 0}).num_tasks()
        == 1
    )

    metrics = dataset.optimize.compact_files(**base, max_overlays_per_fragment=0)
    assert (metrics.fragments_removed, metrics.fragments_added) == (1, 1)

    compacted = lance.dataset(base_dir)
    assert not any(f.metadata.overlays for f in compacted.get_fragments())
    assert compacted.to_table().sort_by("id")["val"].to_pylist() == [
        0,
        99,
        2,
        3,
        4,
        5,
    ]


@pytest.mark.parametrize("api", ["optimizer", "execute", "plan"])
@pytest.mark.parametrize(
    "data_cache_bytes,expected_pages", [(None, 1), (0, 8), (1024, 8)]
)
def test_compaction_data_cache_bytes(
    tmp_path: Path, api, data_cache_bytes, expected_pages
):
    data = pa.table({"a": pa.array(range(2048), type=pa.int64())})
    base_dir = tmp_path / "dataset"
    dataset = lance.write_dataset(
        data, base_dir, max_rows_per_file=1024, data_storage_version="2.2"
    )
    assert len(dataset.get_fragments()) == 2
    options = dict(
        target_rows_per_fragment=2048,
        batch_size=256,
        compaction_mode="reencode",
    )
    if data_cache_bytes is not None:
        options["data_cache_bytes"] = data_cache_bytes

    if api == "optimizer":
        dataset.optimize.compact_files(**options)
    elif api == "execute":
        Compaction.execute(dataset, options)
    else:
        plan = Compaction.plan(dataset, options)
        assert plan.num_tasks() == 1
        task = pickle.loads(pickle.dumps(plan.tasks[0]))
        task_json = json.loads(task.json())
        assert task_json["options"]["data_cache_bytes"] == data_cache_bytes
        if data_cache_bytes is None:
            # Tasks created before this option was added use the Rust default.
            del task_json["options"]["data_cache_bytes"]
            task = CompactionTask.from_json(json.dumps(task_json))
        result = task.execute(dataset)
        Compaction.commit(dataset, [result], options)

    dataset = lance.dataset(base_dir)
    fragments = dataset.get_fragments()
    assert len(fragments) == 1
    file = fragments[0].metadata.files[0]
    reader = LanceFileReader(str(base_dir / "data" / file.path))
    # A 256-row Int64 batch (2 KiB) overflows a 1 KiB cache.
    assert len(reader.metadata().columns[0].pages) == expected_pages
    assert reader.read_all().to_table() == data
    assert dataset.to_table() == data


@pytest.mark.parametrize("api", ["optimizer", "execute", "plan"])
def test_compaction_data_cache_bytes_validation(tmp_path: Path, api):
    dataset = lance.write_dataset(
        pa.table({"a": range(4)}), tmp_path / "dataset", max_rows_per_file=2
    )
    options = dict(target_rows_per_fragment=4, data_cache_bytes=-1)
    with pytest.raises(ValueError, match="data_cache_bytes is out of range: -1"):
        if api == "optimizer":
            dataset.optimize.compact_files(**options)
        elif api == "execute":
            Compaction.execute(dataset, options)
        else:
            Compaction.plan(dataset, options)


@pytest.mark.parametrize(
    "option",
    [
        "target_rows_per_fragment",
        "max_rows_per_group",
        "max_bytes_per_file",
        "min_bytes_per_file",
        "num_threads",
        "batch_size",
        "max_source_fragments",
        "max_overlays_per_fragment",
    ],
)
@pytest.mark.parametrize("value", [-1, 2**128])
def test_compaction_rejects_out_of_range_options(tmp_path: Path, option, value):
    dataset = lance.write_dataset(
        pa.table({"a": range(4)}), tmp_path / "dataset", max_rows_per_file=2
    )
    message = f"^{option} is out of range: {value}$"
    with pytest.raises(ValueError, match=message):
        dataset.optimize.compact_files(**{option: value})
    with pytest.raises(ValueError, match=message):
        Compaction.plan(dataset, {option: value})
    # Options are checked even when there are no results to commit.
    with pytest.raises(ValueError, match=message):
        Compaction.commit(dataset, [], {option: value})


@pytest.mark.parametrize("value", [True, False])
def test_compaction_max_overlays_per_fragment_rejects_bool(tmp_path: Path, value):
    dataset = lance.write_dataset(
        pa.table({"a": range(4)}), tmp_path / "dataset", max_rows_per_file=2
    )
    message = "^max_overlays_per_fragment must be an integer, not bool$"
    with pytest.raises(TypeError, match=message):
        dataset.optimize.compact_files(max_overlays_per_fragment=value)
    with pytest.raises(TypeError, match=message):
        Compaction.plan(dataset, {"max_overlays_per_fragment": value})
    with pytest.raises(TypeError, match=message):
        Compaction.commit(dataset, [], {"max_overlays_per_fragment": value})


def test_compaction_option_wrong_type_raises_type_error(tmp_path: Path):
    dataset = lance.write_dataset(
        pa.table({"a": range(4)}), tmp_path / "dataset", max_rows_per_file=2
    )
    with pytest.raises(TypeError):
        Compaction.plan(dataset, {"num_threads": "invalid"})


@pytest.mark.parametrize(
    "option",
    [
        "target_rows_per_fragment",
        "max_rows_per_group",
        "max_bytes_per_file",
        "min_bytes_per_file",
        "materialize_deletions_threshold",
        "num_threads",
        "batch_size",
        "data_cache_bytes",
        "io_buffer_size",
        "binary_copy_read_batch_bytes",
        "max_source_fragments",
        "max_source_rows",
        "max_source_bytes",
        "max_data_files_per_fragment",
    ],
)
def test_compaction_rejects_bool_numeric_options(tmp_path: Path, option):
    dataset = lance.write_dataset(
        pa.table({"x": [1, 2]}), tmp_path / "dataset", max_rows_per_file=1
    )
    for value in (True, False):
        if option != "io_buffer_size":
            with pytest.raises(TypeError, match=option):
                dataset.optimize.compact_files(**{option: value})
        with pytest.raises(TypeError, match=option):
            Compaction.execute(dataset, {option: value})
        with pytest.raises(TypeError, match=option):
            Compaction.plan(dataset, {option: value})
        with pytest.raises(TypeError, match=option):
            Compaction.plan_with_budget(dataset, {option: value})
        with pytest.raises(TypeError, match=option):
            Compaction.commit(dataset, [], {option: value})


@pytest.mark.parametrize(
    "excluded_fragment_ids",
    [True, False, [True], [False], [0, True], (False,)],
)
def test_compaction_rejects_bool_excluded_fragment_ids(
    tmp_path: Path, excluded_fragment_ids
):
    dataset = lance.write_dataset(
        pa.table({"x": [1, 2]}), tmp_path / "dataset", max_rows_per_file=1
    )
    options = {"excluded_fragment_ids": excluded_fragment_ids}
    with pytest.raises(TypeError, match="excluded_fragment_ids"):
        dataset.optimize.compact_files(**options)
    with pytest.raises(TypeError, match="excluded_fragment_ids"):
        Compaction.execute(dataset, options)
    with pytest.raises(TypeError, match="excluded_fragment_ids"):
        Compaction.plan(dataset, options)
    with pytest.raises(TypeError, match="excluded_fragment_ids"):
        Compaction.plan_with_budget(dataset, options)
    with pytest.raises(TypeError, match="excluded_fragment_ids"):
        Compaction.commit(dataset, [], options)


def test_compaction_explicit_ints_and_bool_flags_still_work(tmp_path: Path):
    dataset = lance.write_dataset(
        pa.table({"x": [1, 2]}), tmp_path / "dataset", max_rows_per_file=1
    )
    with pytest.raises(TypeError, match="max_source_bytes"):
        dataset.optimize.compact_files(max_source_bytes=True)
    assert len(dataset.get_fragments()) == 2

    metrics = dataset.optimize.compact_files(
        max_source_fragments=2,
        max_source_rows=2,
        max_source_bytes=1024 * 1024,
        excluded_fragment_ids=[],
        materialize_deletions=True,
        defer_index_remap=False,
        reclaim_dead_columns=False,
    )
    assert metrics.fragments_removed == 2
    assert len(dataset.get_fragments()) == 1


@pytest.mark.parametrize("mode", ["reencode", "try_binary_copy", "force_binary_copy"])
def test_compact_files_exact_data_storage_version(tmp_path: Path, mode):
    data = pa.table({"id": range(4)})
    dataset = lance.write_dataset(
        data, tmp_path / "dataset", max_rows_per_file=2, data_storage_version="2.1"
    )
    options = dict(
        target_rows_per_fragment=4, data_storage_version="2.2", compaction_mode=mode
    )
    if mode == "force_binary_copy":
        with pytest.raises(OSError, match="target is 2.2.*uses 2.1"):
            dataset.optimize.compact_files(**options)
        assert dataset.version == 1
    else:
        dataset.optimize.compact_files(**options)
        assert {
            (file.file_major_version, file.file_minor_version)
            for fragment in dataset.get_fragments()
            for file in fragment.metadata.files
        } == {(2, 2)}
    assert dataset.to_table() == data
    assert dataset.data_storage_version == "2.1"


@pytest.mark.parametrize("version,expected", [(None, "2.2"), ("2.0", "2.0")])
def test_compaction_version_config_precedence(tmp_path: Path, version, expected):
    dataset = lance.write_dataset(
        pa.table({"id": range(4)}),
        tmp_path / "dataset",
        max_rows_per_file=2,
        data_storage_version="2.1",
    )
    dataset.update_config({"lance.compaction.data_storage_version": "2.2"})
    options = dict(data_storage_version=version)
    plan = Compaction.plan(dataset, options)
    assert json.loads(plan.json())["options"]["data_storage_version"] == expected
    dataset.optimize.compact_files(**options)
    assert {
        f"{file.file_major_version}.{file.file_minor_version}"
        for fragment in dataset.get_fragments()
        for file in fragment.metadata.files
    } == {expected}
    assert dataset.data_storage_version == "2.1"


def test_dataset_optimize_excluded_fragment_ids(tmp_path: Path):
    dataset = lance.write_dataset(
        pa.table({"a": range(800)}),
        tmp_path / "dataset",
        max_rows_per_file=200,
    )
    fragments = dataset.get_fragments()

    metrics = dataset.optimize.compact_files(
        target_rows_per_fragment=400,
        excluded_fragment_ids=[1, 1, 999],
        num_threads=1,
    )

    assert metrics.fragments_removed == 2
    remaining_fragment_ids = {
        fragment.fragment_id for fragment in dataset.get_fragments()
    }
    assert fragments[1].fragment_id in remaining_fragment_ids


def test_compact_files_source_budgets(tmp_path: Path):
    base_dir = tmp_path / "dataset"
    data = pa.table({"a": range(1000), "b": range(1000)})
    dataset = lance.write_dataset(data, base_dir, max_rows_per_file=100)
    assert len(dataset.get_fragments()) == 10

    # A row budget of 250 admits the first two 100-row fragments only, so the
    # run is incremental instead of compacting all 10 at once.
    metrics = dataset.optimize.compact_files(
        target_rows_per_fragment=200,
        num_threads=1,
        max_source_rows=250,
    )
    assert metrics.fragments_removed == 2
    assert metrics.fragments_added == 1

    # The budgets are hard upper bounds: a budget smaller than a single task
    # produces an empty plan and compaction is a no-op.
    version_before = dataset.version
    metrics = dataset.optimize.compact_files(
        target_rows_per_fragment=200,
        num_threads=1,
        max_source_bytes=1,
    )
    assert metrics.fragments_removed == 0
    assert dataset.version == version_before

    # Soft mode admits one indivisible task even though it exceeds the byte
    # budget, then stops before admitting another task.
    metrics = dataset.optimize.compact_files(
        target_rows_per_fragment=200,
        num_threads=1,
        max_source_bytes=1,
        source_budget_mode="soft",
    )
    assert metrics.fragments_removed == 2

    with pytest.raises(OSError, match="must be greater than 0"):
        dataset.optimize.compact_files(max_source_rows=0)

    with pytest.raises(ValueError, match="Invalid source budget mode"):
        dataset.optimize.compact_files(source_budget_mode="invalid")


def test_plan_with_budget_idle_and_blocked(tmp_path):
    ds = lance.write_dataset(
        pa.table({"id": range(8)}), tmp_path / "ds", max_rows_per_file=2
    )
    caps = {"max_source_rows": 1, "max_source_fragments": 1, "max_source_bytes": 1}
    idle = Compaction.plan_with_budget(ds, {**caps, "target_rows_per_fragment": 2})
    blocked = Compaction.plan_with_budget(ds, {**caps, "target_rows_per_fragment": 4})
    assert idle.plan.tasks == blocked.plan.tasks == []
    assert idle.source_budget.candidate_tasks == 0
    assert not idle.source_budget.is_blocked and not idle.source_budget.budget_exhausted
    assert idle.source_budget.limiting_budgets == ()
    assert idle.source_budget.next_task_source_rows is None

    budget = blocked.source_budget
    assert budget.is_blocked and budget.budget_exhausted
    assert (budget.candidate_tasks, budget.selected_tasks) == (2, 0)
    assert (budget.selected_source_rows, budget.selected_source_fragments) == (0, 0)
    assert budget.selected_source_bytes == idle.source_budget.selected_source_bytes == 0
    assert (budget.next_task_source_rows, budget.next_task_source_fragments) == (4, 2)
    assert budget.next_task_source_bytes == sum(
        f.metadata.files[0].file_size_bytes for f in ds.get_fragments()[:2]
    )
    assert budget.limiting_budgets == ("fragments", "rows", "bytes")


@pytest.mark.parametrize("mode", ["hard", "soft"])
def test_plan_with_budget_runs_admitted_tasks(tmp_path, mode):
    data = pa.table({"id": range(8)})
    ds = lance.write_dataset(data, tmp_path / "ds", max_rows_per_file=2)
    options = {"target_rows_per_fragment": 4, "source_budget_mode": mode}
    if mode == "hard":
        options["max_source_rows"] = 4
    else:
        options["max_source_bytes"] = 1
    plan, budget = Compaction.plan_with_budget(ds, options)
    assert plan == Compaction.plan(ds, options)
    assert plan.read_version == ds.version
    assert (budget.selected_tasks, budget.candidate_tasks) == (1, 2)
    assert budget.budget_exhausted and not budget.is_blocked
    assert (budget.selected_source_rows, budget.selected_source_fragments) == (4, 2)
    assert (budget.next_task_source_rows, budget.next_task_source_fragments) == (4, 2)
    assert budget.next_task_source_bytes is None
    if mode == "hard":
        assert budget.limiting_budgets == ("rows",)
        assert budget.selected_source_bytes is None
    else:
        assert budget.limiting_budgets == ("bytes",)
        assert budget.selected_source_bytes > 1

    (task,) = pickle.loads(pickle.dumps(plan)).tasks
    Compaction.commit(ds, [task.execute(ds)])
    assert lance.dataset(ds.uri).to_table().sort_by("id") == data
    remaining = Compaction.plan_with_budget(ds, options)
    assert remaining.source_budget.selected_tasks == 1
    assert not remaining.source_budget.budget_exhausted


def test_plan_with_budget_unrecorded_source_bytes(tmp_path):
    fixture = Path(__file__).resolve().parents[3] / "test_data/v0.7.5/with_deletions"
    ds = lance.dataset(shutil.copytree(fixture, tmp_path / "ds"))
    options = {"max_source_bytes": 1, "materialize_deletions_threshold": 0}
    with pytest.raises(OSError, match="no size recorded"):
        Compaction.plan_with_budget(ds, options)
    _, budget = Compaction.plan_with_budget(
        ds, {**options, "source_budget_mode": "soft"}
    )
    assert (budget.candidate_tasks, budget.selected_tasks) == (1, 1)
    assert budget.selected_source_rows == 90
    assert budget.selected_source_bytes is None
    assert not budget.budget_exhausted and not budget.is_blocked


def test_compact_files_max_source_fragments(tmp_path: Path):
    rows_per_fragment = 256 * 1024
    dataset = lance.write_dataset(
        pa.table({"a": pa.nulls(10 * rows_per_fragment)}),
        tmp_path / "dataset",
        max_rows_per_file=rows_per_fragment,
    )
    assert len(dataset.get_fragments()) == 10

    metrics = dataset.optimize.compact_files(
        max_source_fragments=4,
        num_threads=1,
    )

    assert metrics.fragments_removed == 4
    assert metrics.fragments_added == 1
    assert len(dataset.get_fragments()) == 7


def _backfilled(tmp_path: Path):
    dataset = lance.write_dataset(
        pa.table({"a": range(8), "b": range(8)}),
        tmp_path / "dataset",
        max_rows_per_file=4,
    )
    dataset.add_columns({"c": "a + 1"})
    dataset.add_columns({"d": "a + 2"})
    return dataset


def _files_per_fragment(dataset):
    return [len(fragment.metadata.files) for fragment in dataset.get_fragments()]


def _finish_disjoint_compaction_task(
    writer, old_result, remaining_task, options, newer_first
):
    # Replan only the untouched group after the intervening write.
    target_ids = {f.id for f in remaining_task.fragments}
    excluded = [
        f.fragment_id for f in writer.get_fragments() if f.fragment_id not in target_ids
    ]
    (new_task,) = Compaction.plan(
        writer, {**options, "excluded_fragment_ids": excluded}
    ).tasks
    assert {f.id for f in new_task.fragments} == target_ids
    new_result = new_task.execute(writer)
    assert old_result.read_version < new_result.read_version
    return [new_result, old_result] if newer_first else [old_result, new_result]


@pytest.mark.parametrize("winner", ["append", "delete", "upsert"])
@pytest.mark.parametrize(
    "newer_first", [False, True], ids=["older-first", "newer-first"]
)
def test_compaction_results_from_different_versions(
    tmp_path: Path, winner, newer_first
):
    rows = {i: 10 * i for i in range(8)}
    original = pa.table({"id": list(rows), "value": list(rows.values())})
    base = lance.write_dataset(original, tmp_path, max_rows_per_file=2)
    options: CompactionOptions = {"target_rows_per_fragment": 4, "num_threads": 1}
    # Key 0 is in the first source fragment. Stage its group before the winner.
    old_task, other_task = sorted(
        Compaction.plan(base, options).tasks,
        key=lambda task: min(f.id for f in task.fragments),
    )
    old_result = old_task.execute(base)

    writer = lance.dataset(tmp_path)
    if winner == "append":
        writer.insert(pa.table({"id": [8], "value": [80]}))
        rows[8] = 80
    elif winner == "delete":
        writer.delete("id = 0")
        del rows[0]
    else:
        (
            writer.merge_insert("id")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute(pa.table({"id": [0, 8], "value": [-1, 80]}))
        )
        rows.update({0: -1, 8: 80})

    fragments = writer.get_fragments()
    results = _finish_disjoint_compaction_task(
        writer, old_result, other_task, options, newer_first
    )
    coordinator = lance.dataset(tmp_path)
    if winner == "append":
        metrics = Compaction.commit(coordinator, results, options)
        assert (metrics.fragments_removed, metrics.fragments_added) == (4, 2)
    else:
        with pytest.raises(CompactionCommitError) as err:
            Compaction.commit(coordinator, results, options)
        assert isinstance(err.value.__cause__, CommitConflictError)
        assert err.value.__cause__.retryable
        assert err.value.rewrite.status == "not_published"
    latest = lance.dataset(tmp_path, session=lance.Session())
    after = latest.get_fragments()
    if winner == "append":
        original_ids = {f.fragment_id for f in base.get_fragments()}
        (appended,) = [
            f.metadata for f in fragments if f.fragment_id not in original_ids
        ]
        assert len(after) == 3
        assert appended in [f.metadata for f in after]
    else:
        assert [f.metadata for f in after] == [f.metadata for f in fragments]
    expected = pa.table({"id": list(rows), "value": list(rows.values())})
    assert latest.to_table().sort_by("id") == expected.sort_by("id")
    assert base.to_table().sort_by("id") == original


@pytest.mark.parametrize(
    ("winner", "newer_first"),
    [("partial-delete", False), ("column-update", False), ("column-update", True)],
    ids=["partial-delete", "update-older-first", "update-newer-first"],
)
def test_repack_results_from_different_versions(tmp_path: Path, winner, newer_first):
    base = _backfilled(tmp_path)
    options: CompactionOptions = {
        "scope": "repack_columns",
        "max_data_files_per_fragment": 2,
    }
    old_task, other_task = sorted(
        Compaction.plan(base, options).tasks, key=lambda task: task.fragments[0].id
    )
    # The first fragment contains key 1, and its repack moves columns c and d.
    assert old_task.repack_files == [[2, 3]]
    old_result = old_task.execute(base)
    writer = lance.dataset(base.uri)
    if winner == "partial-delete":
        writer.delete("a = 1")
    else:
        (
            writer.merge_insert("a")
            .when_matched_update_all()
            .write_mode("rewrite_columns")
            .execute(pa.table({"a": [1], "d": [100]}))
        )

    results = _finish_disjoint_compaction_task(
        writer, old_result, other_task, options, newer_first
    )
    coordinator = lance.dataset(base.uri)
    if winner == "partial-delete":
        Compaction.commit(coordinator, results, options)
        assert _files_per_fragment(lance.dataset(base.uri)) == [2, 2]
        keys = [0, 2, 3, 4, 5, 6, 7]
    else:
        with pytest.raises(CompactionCommitError) as err:
            Compaction.commit(coordinator, results, options)
        assert isinstance(err.value.__cause__, CommitConflictError)
        assert err.value.__cause__.retryable
        assert err.value.repack.status == "not_published"
        assert [f.metadata for f in lance.dataset(base.uri).get_fragments()] == [
            f.metadata for f in writer.get_fragments()
        ]
        keys = list(range(8))

    expected = pa.table(
        {
            "a": keys,
            "b": keys,
            "c": [k + 1 for k in keys],
            "d": [100 if k == 1 else k + 2 for k in keys],
        }
    )
    latest = lance.dataset(base.uri, session=lance.Session())
    assert latest.to_table().sort_by("a") == expected


@pytest.mark.parametrize("reset", ["overwrite", "restore"])
@pytest.mark.parametrize("phase", ["rewrite_fragments", "repack_columns"])
def test_distributed_compaction_across_reset(tmp_path: Path, reset, phase):
    dataset = _backfilled(tmp_path)
    before_index = dataset.version
    dataset.create_scalar_index("a", "BTREE", name="at_plan")
    options: CompactionOptions = {
        "scope": phase,
        "target_rows_per_fragment": 16,
        "max_data_files_per_fragment": 2,
        "num_threads": 1,
    }
    tasks = Compaction.plan(dataset, options).tasks
    assert {task.kind for task in tasks} == {phase}
    results = [task.execute(dataset) for task in tasks]
    original = dataset.to_table().sort_by("a")
    if reset == "overwrite":
        winning = original.set_column(1, original.schema.field("b"), pa.array([-1] * 8))
        writer = lance.write_dataset(winning, dataset.uri, mode="overwrite")
    else:
        # The restore returns the same source files and values the workers read.
        writer = lance.dataset(dataset.uri, version=before_index)
        writer.restore()
        winning = original
    tail = pa.table(
        {name: [100] for name in winning.column_names}, schema=winning.schema
    )
    writer.insert(tail)
    before = [f.metadata for f in writer.get_fragments()]
    with pytest.raises(CompactionCommitError) as err:
        Compaction.commit(lance.dataset(dataset.uri), results, options)
    assert isinstance(err.value.__cause__, CommitConflictError)
    assert not err.value.__cause__.retryable
    assert err.value.rewrite.status == err.value.repack.status == "not_published"
    latest = lance.dataset(dataset.uri, session=lance.Session())
    assert [f.metadata for f in latest.get_fragments()] == before
    assert latest.to_table().sort_by("a") == pa.concat_tables([winning, tail])
    assert dataset.to_table().sort_by("a") == original


def test_compact_files_repacks_columns(tmp_path: Path):
    dataset = _backfilled(tmp_path)
    expected = dataset.to_table()
    assert _files_per_fragment(dataset) == [3, 3]
    stats = dataset.stats.column_layout_stats()
    assert [s["fragment_id"] for s in stats] == [0, 1]
    for s in stats:
        assert s["live_file_count"] == 3
        assert s["fields_per_file"] == [2, 1, 1]
        assert all(size is not None for size in s["file_sizes"])
        assert s["dead_slot_ratio"] == 0.0
        assert s["overlay_count"] == 0

    metrics = dataset.optimize.compact_files(
        max_data_files_per_fragment=1, scope="repack_columns"
    )

    assert metrics.files_added == 2
    assert metrics.fragments_added == 0
    assert _files_per_fragment(dataset) == [1, 1]
    stats = dataset.stats.column_layout_stats()
    assert [s["live_file_count"] for s in stats] == [1, 1]
    assert [s["fields_per_file"] for s in stats] == [[4], [4]]
    assert dataset.to_table() == expected
    assert [f.fragment_id for f in dataset.get_fragments()] == [0, 1]


def test_compact_files_reclaims_dead_columns(tmp_path: Path):
    dataset = _backfilled(tmp_path)
    uri = tmp_path / "dataset"
    original_version = dataset.version
    original = dataset.to_table()
    dataset.drop_columns(["b"])
    expected = dataset.to_table()

    fragments = dataset.get_fragments()
    fragment_ids = [f.fragment_id for f in fragments]
    old_paths = [uri / "data" / f.metadata.files[0].path for f in fragments]
    other_files = [f.metadata.files[1:] for f in fragments]
    assert not Compaction.plan(dataset, {"target_rows_per_fragment": 4}).tasks
    opts: CompactionOptions = {"reclaim_dead_columns": True, "scope": "repack_columns"}
    plan = Compaction.plan(dataset, opts)
    reported = Compaction.plan_with_budget(dataset, opts)
    assert reported.plan == plan
    assert (
        reported.source_budget.candidate_tasks
        == reported.source_budget.selected_tasks
        == 2
    )
    assert [task.kind for task in plan.tasks] == ["repack_columns"] * 2
    assert [task.repack_files for task in plan.tasks] == [[[0]]] * 2

    metrics = dataset.optimize.compact_files(
        reclaim_dead_columns=True, scope="repack_columns"
    )
    assert (metrics.files_added, metrics.files_removed) == (2, 2)
    assert (metrics.fragments_added, metrics.fragments_removed) == (0, 0)
    fragments = dataset.get_fragments()
    assert [f.fragment_id for f in fragments] == fragment_ids
    assert [f.metadata.files[:-1] for f in fragments] == other_files
    assert all(path.exists() for path in old_paths)
    assert lance.dataset(uri, version=original_version).to_table() == original
    assert dataset.to_table() == expected

    version = dataset.version
    assert not Compaction.plan(dataset, opts).tasks
    metrics = dataset.optimize.compact_files(
        reclaim_dead_columns=True, scope="repack_columns"
    )
    assert (metrics.files_added, metrics.files_removed) == (0, 0)
    assert dataset.version == version

    dataset.cleanup_old_versions(retain_versions=1)
    assert not any(path.exists() for path in old_paths)
    for files in other_files:
        assert all((uri / "data" / f.path).exists() for f in files)
    assert lance.dataset(uri).to_table() == expected


@pytest.mark.parametrize("api", ["optimizer", "plan", "plan_with_budget"])
@pytest.mark.parametrize(
    "options, message",
    [
        ({"scope": "rewrite_fragments"}, "scope=rewrite_fragments"),
        ({"compaction_mode": "force_binary_copy"}, "compaction_mode=force_binary_copy"),
    ],
)
def test_reclaim_dead_columns_rejects_incompatible_options(
    tmp_path, api, options, message
):
    dataset = _backfilled(tmp_path)
    dataset.drop_columns(["b"])
    version = dataset.version
    data_dir = tmp_path / "dataset" / "data"
    files = set(data_dir.iterdir())
    with pytest.raises(ValueError, match=message):
        if api == "optimizer":
            dataset.optimize.compact_files(reclaim_dead_columns=True, **options)
        else:
            getattr(Compaction, api)(
                dataset, dict(reclaim_dead_columns=True, **options)
            )
    assert dataset.version == version
    assert set(data_dir.iterdir()) == files


def test_distributed_repack(tmp_path: Path):
    dataset = _backfilled(tmp_path)
    expected = dataset.to_table()

    # c and d sit in separate files, so a limit of 2 merges them.
    plan = Compaction.plan(
        dataset, options=dict(max_data_files_per_fragment=2, scope="repack_columns")
    )
    assert [task.kind for task in plan.tasks] == ["repack_columns"] * 2
    # Field ids 2 and 3 are c and d, merged into one file.
    assert [task.repack_files for task in plan.tasks] == [[[2, 3]]] * 2
    results = [
        pickle.loads(pickle.dumps(pickle.loads(pickle.dumps(task)).execute(dataset)))
        for task in plan.tasks
    ]
    Compaction.commit(dataset, results)

    dataset = lance.dataset(dataset.uri)
    assert _files_per_fragment(dataset) == [2, 2]
    assert dataset.to_table() == expected


def test_commit_leaves_dataset_at_the_rewrite_when_the_repack_fails(tmp_path: Path):
    # Fragment 0 is full and spread over three files, so it is repacked;
    # fragments 1 and 2 are small, so they are rewritten into one.
    uri = tmp_path / "dataset"
    dataset = lance.write_dataset(pa.table({"a": range(8), "b": range(8)}), uri)
    dataset.insert(
        pa.table({"a": range(8, 16), "b": range(8, 16)}), max_rows_per_file=4
    )
    dataset.add_columns({"c": "a * 2"})
    dataset.add_columns({"d": "a * 3"})
    plan = Compaction.plan(
        dataset, options=dict(target_rows_per_fragment=8, max_data_files_per_fragment=1)
    )
    assert sorted(task.kind for task in plan.tasks) == [
        "repack_columns",
        "rewrite_fragments",
    ]
    results = [task.execute(dataset) for task in plan.tasks]
    # Dropping c, which the repack of fragment 0 moves, makes the repack
    # commit fail with a retryable conflict; the rewrite of fragments 1 and 2
    # does not conflict with the drop.
    lance.dataset(uri).drop_columns(["c"])
    planned_version = dataset.version

    with pytest.raises(
        CompactionCommitError, match="Retryable commit conflict"
    ) as raised:
        Compaction.commit(dataset, results)

    latest = lance.dataset(uri)
    for error in (raised.value, pickle.loads(pickle.dumps(raised.value))):
        assert isinstance(error, OSError)
        assert isinstance(error.__cause__, CommitConflictError)
        assert error.__cause__.retryable
        assert error.rewrite.status == "published"
        assert error.rewrite.version == latest.version
        assert error.rewrite.metrics.fragments_added == 1
        assert error.rewrite.metrics.fragments_removed == 2
        assert error.repack == ("not_published", None, None)
    assert dataset.version == latest.version > planned_version + 1
    # The rewrite landed and the repack did not.
    fragments = dataset.get_fragments()
    assert len(fragments) == 2
    assert [len(f.metadata.files) for f in fragments if f.fragment_id == 0] == [2]
    assert dataset.to_table() == latest.to_table()
    metrics = Compaction.commit(dataset, [])
    assert metrics.files_added == metrics.fragments_added == 0
    assert lance.dataset(uri).version == latest.version


@pytest.mark.parametrize(
    "config, files",
    [
        ({"lance.compaction.max_data_files_per_fragment": "1"}, [1, 1]),
        ({"lance.compaction.max_data_files_per_fragment": "2"}, [2, 2]),
    ],
)
def test_repack_options_come_from_dataset_config(tmp_path: Path, config, files):
    dataset = _backfilled(tmp_path)
    expected = dataset.to_table()
    dataset.update_config(config)

    dataset.optimize.compact_files(scope="repack_columns")

    assert _files_per_fragment(dataset) == files
    assert dataset.to_table() == expected


def test_repack_options_override_dataset_config(tmp_path: Path):
    dataset = _backfilled(tmp_path)
    dataset.update_config({"lance.compaction.max_data_files_per_fragment": "2"})

    dataset.optimize.compact_files(
        max_data_files_per_fragment=1, scope="repack_columns"
    )

    assert _files_per_fragment(dataset) == [1, 1]


def test_repack_rejects_bad_options(tmp_path: Path):
    dataset = _backfilled(tmp_path)
    with pytest.raises(ValueError, match="Invalid compaction scope"):
        dataset.optimize.compact_files(scope="nonsense")

    # A repack-only run with nothing to trigger a repack.
    with pytest.raises(OSError, match="max_data_files_per_fragment is not set"):
        dataset.optimize.compact_files(scope="repack_columns")

    dataset.update_config({"lance.compaction.max_data_files_per_fragment": "lots"})
    with pytest.raises(ValueError, match="expected a positive integer"):
        dataset.optimize.compact_files(scope="repack_columns")


def test_repack_keeps_vector_index(tmp_path: Path):
    rows, dim = 512, 16
    vectors = np.random.default_rng(0).standard_normal((rows, dim)).astype(np.float32)
    table = vec_to_table(vectors).append_column("id", pa.array(range(rows)))
    dataset = lance.write_dataset(table, tmp_path / "dataset")
    dataset.add_columns({"tag": "id * 2"})
    dataset.create_index("vector", "IVF_PQ", num_partitions=4, num_sub_vectors=4)
    assert _files_per_fragment(dataset) == [2]
    nearest = {"column": "vector", "q": vectors[123], "k": 10}

    def segments(dataset):
        return [
            (segment.uuid, sorted(segment.fragment_ids))
            for index in dataset.describe_indices()
            for segment in index.segments
        ]

    before = segments(dataset)
    assert len(before) == 1 and before[0][1] == [0]
    ids = dataset.to_table(nearest=nearest)["id"].to_pylist()
    addrs = dataset.to_table(columns=["id"], with_row_address=True)

    # Merges the vector column's file with the backfilled one.
    dataset.optimize.compact_files(
        max_data_files_per_fragment=1, scope="repack_columns"
    )

    assert _files_per_fragment(dataset) == [1]
    assert segments(dataset) == before
    assert dataset.to_table(nearest=nearest)["id"].to_pylist() == ids
    assert dataset.to_table(columns=["id"], with_row_address=True) == addrs
    assert "ANNIvfPartition" in dataset.scanner(nearest=nearest).explain_plan(True)


def test_blob_compaction(tmp_path: Path):
    base_dir = tmp_path / "blob_dataset"
    blob_field = pa.field(
        "blob", pa.large_binary(), metadata={"lance-encoding:blob": "true"}
    )
    schema = pa.schema([pa.field("id", pa.int32()), blob_field])
    blobs = [b"\x01\x02", b"\x03\x04\x05"]
    table = pa.table(
        {
            "id": pa.array([0, 1], type=pa.int32()),
            "blob": pa.array(blobs, type=pa.large_binary()),
        },
        schema=schema,
    )

    dataset = lance.write_dataset(
        table,
        base_dir,
        schema=schema,
        max_rows_per_file=1,
        data_storage_version="2.1",
    )
    assert len(dataset.get_fragments()) == 2

    dataset.optimize.compact_files(num_threads=1)
    assert len(dataset.get_fragments()) == 1

    blob_files = dataset.take_blobs("blob", indices=[0, 1])
    contents = [blob_files[0].readall(), blob_files[1].readall()]
    assert contents == blobs


def test_blob_compaction_with_nested_json_sibling(tmp_path: Path):
    dataset_uri = tmp_path / "nested_blob_json"
    info_fields = [lance.blob_field("blob"), pa.field("meta", pa.json_())]
    schema = pa.schema(
        [
            pa.field("id", pa.int64()),
            pa.field("info", pa.struct(info_fields)),
        ]
    )
    for index, row_id in enumerate([1, 2]):
        info = pa.StructArray.from_arrays(
            [
                lance.blob_array([f"blob-{row_id}".encode()]),
                pa.array([json.dumps({"row": row_id})], type=pa.json_()),
            ],
            fields=info_fields,
        )
        lance.write_dataset(
            pa.Table.from_arrays([pa.array([row_id]), info], schema=schema),
            dataset_uri,
            mode="create" if index == 0 else "append",
            data_storage_version="2.2",
        )

    dataset = lance.dataset(dataset_uri)
    dataset.optimize.compact_files(num_threads=1)

    assert len(dataset.get_fragments()) == 1
    assert [data for _, data in dataset.read_blobs("info.blob", indices=[0, 1])] == [
        b"blob-1",
        b"blob-2",
    ]
    assert [
        json.loads(value)
        for value in dataset.to_table(columns=["info.meta"])["info.meta"].to_pylist()
    ] == [{"row": 1}, {"row": 2}]


@pytest.mark.parametrize("storage_version", ["2.0", "2.1", "2.2"])
def test_blob_compaction_preserves_null_empty_and_read_parity(
    tmp_path: Path, storage_version: str
):
    base_dir = tmp_path / f"blob_dataset_{storage_version}"
    if storage_version == "2.2":
        blob_field = lance.blob_field("blob")
    else:
        blob_field = pa.field(
            "blob",
            pa.large_binary(),
            metadata={"lance-encoding:blob": "true"},
        )
    schema = pa.schema([pa.field("id", pa.int64()), blob_field])

    def make_blob_array(values):
        if storage_version == "2.2":
            return lance.blob_array(values)
        return pa.array(values, type=pa.large_binary())

    for index, (ids, values) in enumerate(
        [
            ([1, 2], [b"P1", None]),
            ([3, 4, 5], [b"P3", None, b""]),
        ]
    ):
        lance.write_dataset(
            pa.Table.from_arrays(
                [
                    pa.array(ids, type=pa.int64()),
                    make_blob_array(values),
                ],
                schema=schema,
            ),
            base_dir,
            mode="create" if index == 0 else "append",
            data_storage_version=storage_version,
        )

    dataset = lance.dataset(base_dir)
    dataset.delete("id = 2")
    dataset.optimize.compact_files(num_threads=1)

    expected = {1: b"P1", 3: b"P3", 4: None, 5: b""}
    binary_table = dataset.to_table(columns=["id", "blob"], blob_handling="all_binary")
    scan_values = dict(
        zip(
            binary_table.column("id").to_pylist(),
            binary_table.column("blob").to_pylist(),
        )
    )

    ids = dataset.to_table(columns=["id"]).column("id").to_pylist()
    blob_files = dataset.take_blobs("blob", indices=range(len(ids)))
    take_values = {
        row_id: None if blob_file is None else blob_file.readall()
        for row_id, blob_file in zip(ids, blob_files)
    }

    assert take_values == expected
    assert scan_values == take_values

    descriptor_table = dataset.to_table(columns=["id", "blob"])
    descriptions = dict(
        zip(
            descriptor_table.column("id").to_pylist(),
            descriptor_table.column("blob").to_pylist(),
        )
    )
    if storage_version == "2.0":
        assert descriptions[4] == {"position": 1, "size": 0}
    else:
        assert descriptions[4] is None
    assert descriptions[5] is not None
    assert descriptions[5]["size"] == 0


def test_optimize_max_bytes(tmp_path: Path):
    base_dir = tmp_path / "dataset"
    arr = pa.array(range(4 * 1024 * 1024))
    arr = pa.FixedSizeListArray.from_arrays(arr, 1024)
    data = pa.table({"id": range(len(arr)), "a": arr})

    # Write out 4K rows and 32MB of data
    dataset = lance.write_dataset(
        data, base_dir, max_rows_per_file=2 * 1024, data_storage_version="stable"
    )
    # We get 2 fragments
    assert len(dataset.get_fragments()) == 2

    # Deletions trigger rewriting files that already exceed the byte threshold.
    dataset.delete("id % 1024 = 0")

    # Now run compaction with a small max_bytes_per_file (1000 bytes) to get more
    # fragments.  The exact number is a bit tricky to calculate because we don't
    # split into a new fragment until we've actually written data and that depends
    # on how much the file format chooses to accumulate, but it should be more than 2
    metrics = dataset.optimize.compact_files(
        target_rows_per_fragment=100 * 1024,
        materialize_deletions=True,
        materialize_deletions_threshold=0.0,
        max_bytes_per_file=1000,
        batch_size=128,
    )
    assert dataset.count_rows() == len(arr) - 4
    assert metrics.fragments_removed == 2
    assert metrics.fragments_added > 2
    assert metrics.files_removed == 4  # Two data files and their deletion files
    assert metrics.files_added > 2

    num_frags = len(dataset.get_fragments())
    assert num_frags == metrics.fragments_added

    dataset = lance.write_dataset(
        data,
        base_dir,
        max_rows_per_file=2 * 1024,
        data_storage_version="stable",
        mode="overwrite",
    )

    dataset.delete("id % 1024 = 0")

    # Same writer test but use Compaction.plan
    plan = Compaction.plan(
        dataset,
        options=dict(
            target_rows_per_fragment=100 * 1024,
            max_bytes_per_file=1000,
            batch_size=128,
            materialize_deletions_threshold=0.0,
        ),
    )
    results = [task.execute(dataset) for task in plan.tasks]
    metrics = Compaction.commit(dataset, results)
    assert dataset.count_rows() == len(arr) - 4
    assert metrics.fragments_removed == 2
    assert metrics.fragments_added > 2
    assert metrics.files_removed == 4  # Two data files and their deletion files
    assert metrics.files_added > 2

    dataset = lance.write_dataset(
        data,
        base_dir,
        max_rows_per_file=2 * 1024,
        data_storage_version="stable",
        mode="overwrite",
    )

    dataset.delete("id % 1024 = 0")

    # In this test max_bytes_per_file is still too small but the batch size
    # is so large we read the entire input in a single batch
    metrics = dataset.optimize.compact_files(
        target_rows_per_fragment=100 * 1024,
        materialize_deletions=True,
        materialize_deletions_threshold=0.0,
        max_bytes_per_file=1000,
        batch_size=2 * 1024,
    )

    assert dataset.count_rows() == len(arr) - 4
    assert metrics.fragments_removed == 2
    assert metrics.fragments_added == 2
    assert metrics.files_removed == 4  # Two data files and their deletion files
    assert metrics.files_added == 2

    num_frags = len(dataset.get_fragments())
    assert num_frags == 2


def create_table(min, max, nvec, ndim=8):
    mat = np.random.uniform(min, max, (nvec, ndim))
    tbl = vec_to_table(data=mat)
    # Add id column for filtering
    tbl = pa.Table.from_pydict(
        {
            "vector": tbl.column(0).chunk(0),
            "id": np.arange(0, nvec),
        }
    )
    return tbl


def _append_during_compaction(path):
    writer = lance.write_dataset(pa.table({"id": [2]}), path, mode="append")
    # The rewrite hasn't replaced the two source fragments yet.
    _, _, appended = writer.get_fragments()
    return appended.fragment_id


def test_compact_with_write(tmp_path: Path):
    base = lance.write_dataset(pa.table({"id": [0, 1]}), tmp_path, max_rows_per_file=1)
    reservation_version = base.version + 1
    appended_id = None

    @contextmanager
    def commit_lock(version):
        nonlocal appended_id
        yield
        # The first commit reserves the output ID. Append before the rewrite
        # publishes it, using a separate process to avoid re-entering Lance.
        if version == reservation_version:
            appended_id = pool.apply_async(_append_during_compaction, (tmp_path,)).get(
                timeout=30
            )

    with multiprocessing.get_context("spawn").Pool(1) as pool:
        dataset = lance.dataset(tmp_path, commit_lock=commit_lock)
        dataset.optimize.compact_files()

    dataset = lance.dataset(tmp_path)
    compacted, appended = dataset.get_fragments()
    assert compacted.fragment_id < appended.fragment_id == appended_id
    expected = pa.table({"id": [0, 1, 2]})
    assert dataset.to_table() == expected

    dataset.optimize.compact_files()
    assert len(dataset.get_fragments()) == 1
    assert dataset.to_table() == expected


def test_index_remapping(tmp_path: Path):
    base_dir = tmp_path / "dataset"
    data = create_table(min=0, max=1, nvec=300)

    dataset = lance.write_dataset(data, base_dir, max_rows_per_file=150)
    dataset.create_index(
        "vector", index_type="IVF_PQ", num_partitions=2, num_sub_vectors=2
    )
    assert len(dataset.get_fragments()) == 2

    sample_query_indices = random.sample(range(300), 50)
    vecs = data.column("vector").chunk(0)
    sample_queries = [
        {"column": "vector", "q": vecs[i].values, "k": 5} for i in sample_query_indices
    ]

    def has_target(target, results):
        for item in results:
            if item.values == target:
                return True
        return False

    def check_index(has_knn_combined):
        for query in sample_queries:
            results = dataset.to_table(nearest=query).column("vector")
            assert has_target(query["q"], results)
            plan = dataset.scanner(nearest=query).explain_plan()
            assert ("KNNVectorDistance" in plan) == has_knn_combined

    # Original state is 2 indexed fragments of size 150.  This should not require
    # a combined scan
    check_index(has_knn_combined=False)

    # Compact the 2 fragments into 1.  Combined scan still not needed.
    dataset.optimize.compact_files()
    assert len(dataset.get_fragments()) == 1
    check_index(has_knn_combined=False)

    # Add a new fragment and recalculate the index
    extra_data = create_table(min=1000, max=1001, nvec=100)
    dataset = lance.write_dataset(
        extra_data, base_dir, mode="append", max_rows_per_file=100
    )
    dataset.create_index(
        "vector", index_type="IVF_PQ", num_partitions=2, num_sub_vectors=2, replace=True
    )

    # Combined scan should not be needed
    assert len(dataset.get_fragments()) == 2
    check_index(has_knn_combined=False)

    # Add a new unindexed fragment
    extra_data = create_table(min=1000, max=1001, nvec=100)
    dataset = lance.write_dataset(
        extra_data, base_dir, mode="append", max_rows_per_file=100
    )
    assert len(dataset.get_fragments()) == 3

    # Compaction should not combine the unindexed fragment with the indexed fragment
    dataset.optimize.compact_files()
    assert len(dataset.get_fragments()) == 2

    # Now a combined scan is required
    check_index(has_knn_combined=True)


def test_index_remapping_multiple_rewrite_tasks(tmp_path: Path):
    base_dir = tmp_path / "dataset"
    ds = lance.write_dataset(
        create_table(min=0, max=1, nvec=300), base_dir, max_rows_per_file=150
    )
    ds = ds.create_index(
        "vector",
        index_type="IVF_PQ",
        num_partitions=4,
        num_sub_vectors=2,
    )
    assert ds.has_index
    ds = lance.write_dataset(
        create_table(min=0, max=1, nvec=300),
        base_dir,
        mode="append",
        max_rows_per_file=150,
    )

    ds.delete("id % 4 == 0")
    fragments = list(ds.get_fragments())
    assert len(fragments) == 4

    # We have a dataset with 4 small fragments.  2 are indexed and
    # 2 are not.  The indexed fragments and the non-indexed fragments
    # cannot be combined and so we should end up with 2 fragments after
    # compaction
    ds.optimize.compact_files()

    fragments = list(ds.get_fragments())
    assert len(fragments) == 2

    index = ds.describe_indices()[0]
    index_frag_ids = list(index.segments[0].fragment_ids)
    frag_ids = [frag.fragment_id for frag in fragments]

    assert len(index_frag_ids) == 1
    assert index_frag_ids[0] in frag_ids


@pytest.mark.parametrize(
    ("enable_stable_row_ids", "index_type"),
    [(False, "BTREE"), (True, "ZONEMAP"), (True, "BITMAP"), (True, None)],
)
def test_defer_index_remap(
    tmp_path: Path,
    enable_stable_row_ids: bool,
    index_type: Optional[str],
):
    base_dir = tmp_path / "dataset"
    data = pa.table({"i": range(6_000), "val": range(6_000)})
    dataset = lance.write_dataset(
        data,
        base_dir,
        max_rows_per_file=1_000,
        enable_stable_row_ids=enable_stable_row_ids,
    )
    if index_type is not None:
        dataset.create_scalar_index("i", index_type)
    options = dict(
        target_rows_per_fragment=2_000, defer_index_remap=True, num_threads=1
    )

    dataset.delete("i < 500")
    before = dataset.scanner(
        columns=["i"], with_row_id=True, with_row_address=True
    ).to_table()
    dataset.optimize.compact_files(**options)

    dataset = lance.dataset(base_dir)
    indices = dataset.describe_indices()
    assert any(idx.name == "__lance_frag_reuse" for idx in indices)

    after = dataset.scanner(
        columns=["i"], with_row_id=True, with_row_address=True
    ).to_table()
    new_addrs = dict(zip(after["i"].to_pylist(), after["_rowaddr"].to_pylist()))
    remapped = dataset.remap_row_addrs(
        pa.array(before["_rowaddr"].to_pylist(), pa.uint64())
    ).to_pylist()
    assert remapped == [new_addrs[i] for i in before["i"].to_pylist()]
    if enable_stable_row_ids:
        assert sorted(after["_rowid"].to_pylist()) == sorted(
            before["_rowid"].to_pylist()
        )


@pytest.mark.parametrize("enable_stable_row_ids", [False, True])
@pytest.mark.parametrize("use_commit_options", [True, False])
def test_defer_index_remap_via_commit_options(
    tmp_path: Path,
    use_commit_options: bool,
    enable_stable_row_ids: bool,
):
    """Compaction.commit respects defer_index_remap passed in options.

    When options={"defer_index_remap": True} is supplied to Compaction.commit
    the __lance_frag_reuse system index must appear in describe_indices().
    When the option is omitted (default) no such system index is written,
    unless the tasks were planned with defer_index_remap on stable row ids.
    """
    base_dir = tmp_path / f"dataset_commit_opts_{use_commit_options}"
    data = pa.table({"i": range(6_000), "val": range(6_000)})
    dataset = lance.write_dataset(
        data,
        base_dir,
        max_rows_per_file=1_000,
        enable_stable_row_ids=enable_stable_row_ids,
    )
    dataset.create_scalar_index("i", "ZONEMAP" if enable_stable_row_ids else "BTREE")
    dataset.delete("i < 500")

    plan_options = dict(
        target_rows_per_fragment=2_000,
        num_threads=1,
        defer_index_remap=enable_stable_row_ids,
    )
    plan = Compaction.plan(dataset, options=plan_options)
    rewrites = [task.execute(dataset) for task in plan.tasks]

    if use_commit_options:
        Compaction.commit(dataset, rewrites, options={"defer_index_remap": True})
    else:
        Compaction.commit(dataset, rewrites)

    dataset = lance.dataset(base_dir)
    indices = dataset.describe_indices()
    has_frag_reuse = any(idx.name == "__lance_frag_reuse" for idx in indices)

    if use_commit_options or enable_stable_row_ids:
        assert has_frag_reuse, (
            "expected __lance_frag_reuse system index when defer_index_remap=True "
            "is passed to Compaction.commit or the tasks recorded their moves"
        )
    else:
        assert not has_frag_reuse, (
            "did not expect __lance_frag_reuse system index when options is omitted "
            "from Compaction.commit"
        )


VECTOR_ROW_ADDR_DOMAIN = "lance.vector_index.row_addr_domain"


def test_defer_index_remap_with_stable_row_ids_allows_only_address_indices(
    tmp_path: Path,
):
    base_dir = tmp_path / "dataset"
    vectors = np.random.default_rng(0).random((3_000, 8), dtype=np.float32)
    data = vec_to_table(vectors).append_column("i", pa.array(range(3_000)))
    dataset = lance.write_dataset(
        data, base_dir, max_rows_per_file=1_000, enable_stable_row_ids=True
    )
    # The legacy IVF_PQ writer still stores stable row IDs.
    legacy_ivf_pq = dict(
        num_partitions=1, num_sub_vectors=2, index_file_version="legacy"
    )
    dataset.create_index("vector", "IVF_PQ", **legacy_ivf_pq)
    options = dict(target_rows_per_fragment=3_000, defer_index_remap=True)
    with pytest.raises(OSError, match=r"vector_idx.*stores stable row IDs"):
        dataset.optimize.compact_files(**options)

    dataset.drop_index("vector_idx")
    # Vector builds on stable row IDs store row addresses only once opted in.
    dataset.update_config({VECTOR_ROW_ADDR_DOMAIN: "true"})
    dataset.create_index("vector", "IVF_FLAT", num_partitions=1)
    dataset.optimize.compact_files(**options)
    assert any(idx.name == "__lance_frag_reuse" for idx in dataset.describe_indices())
    with pytest.raises(ValueError, match="would store stable row IDs"):
        dataset.create_index("vector", "IVF_PQ", name="legacy_idx", **legacy_ivf_pq)
    # Without the opt-in a new build would store stable row IDs; the IVF_FLAT
    # already built keeps row addresses.
    dataset.delete_config_keys([VECTOR_ROW_ADDR_DOMAIN])
    with pytest.raises(ValueError, match="would store stable row IDs"):
        dataset.create_index("vector", "IVF_FLAT", name="row_id_idx", num_partitions=1)
    query = vectors[2_500]
    # Compaction left no fragment the opted-in IVF_FLAT was built on, so only
    # an index that applies the history can find the row without a flat
    # fallback.
    nearest = dataset.to_table(
        nearest={"column": "vector", "q": query, "k": 5}, fast_search=True
    )
    assert nearest["i"].to_pylist()[0] == 2_500
    # A BTree stores row addresses, which the history translates.
    dataset.create_scalar_index("i", "BTREE")
    assert "i_idx" in dataset.scanner(filter="i = 7").explain_plan()
    assert dataset.to_table(filter="i = 7")["i"].to_pylist() == [7]


def rows_with_identity(dataset) -> pa.Table:
    return dataset.scanner(
        columns=["i"], with_row_id=True, with_row_address=True
    ).to_table()


def start_recording(base_dir: Path, index_type: str = "ZONEMAP") -> pa.Table:
    """A table with stable row ids and an index of `index_type` that recorded
    one compaction, and its rows before it."""
    data = pa.table({"i": range(4_000)})
    dataset = lance.write_dataset(
        data, base_dir, max_rows_per_file=1_000, enable_stable_row_ids=True
    )
    dataset.create_scalar_index("i", index_type)
    dataset.delete("i < 10 OR i = 2500")
    before = rows_with_identity(dataset)
    options = dict(
        target_rows_per_fragment=2_000,
        defer_index_remap=True,
        # Record the move of fragments 2 and 3 only.
        excluded_fragment_ids=[0, 1],
        num_threads=1,
    )
    dataset.optimize.compact_files(**options)
    return before


def assert_translations_hold(before: pa.Table, base_dir: Path):
    """Every row of `before` translates through the history to the row with
    the same stable row id and value."""
    dataset = lance.dataset(base_dir)
    after = rows_with_identity(dataset)
    now = {
        value: (row_id, addr)
        for value, row_id, addr in zip(
            after["i"].to_pylist(),
            after["_rowid"].to_pylist(),
            after["_rowaddr"].to_pylist(),
        )
    }
    translated = dataset.remap_row_addrs(
        pa.array(before["_rowaddr"].to_pylist(), pa.uint64())
    ).to_pylist()
    for value, row_id, addr in zip(
        before["i"].to_pylist(), before["_rowid"].to_pylist(), translated
    ):
        assert now[value] == (row_id, addr), value


def frag_reuse_uuid(dataset) -> str:
    """The UUID of the fragment reuse entry, which every change to the history
    replaces."""
    (entry,) = [
        idx for idx in dataset.describe_indices() if idx.name == "__lance_frag_reuse"
    ]
    (segment,) = entry.segments
    return segment.uuid


def index_coverage(dataset) -> set:
    (entry,) = [idx for idx in dataset.describe_indices() if idx.name == "i_idx"]
    return {fragment for segment in entry.segments for fragment in segment.fragment_ids}


def assert_rows_keep_their_ids(before: pa.Table, dataset):
    after = rows_with_identity(dataset)
    assert dict(zip(after["i"].to_pylist(), after["_rowid"].to_pylist())) == dict(
        zip(before["i"].to_pylist(), before["_rowid"].to_pylist())
    )


@pytest.mark.parametrize("index_type", ["ZONEMAP", "BLOOMFILTER", "BTREE"])
def test_public_compaction_records_only_when_deferred_with_stable_row_ids(
    tmp_path: Path, index_type: str
):
    base_dir = tmp_path / "dataset"
    before = start_recording(base_dir, index_type)
    dataset = lance.dataset(base_dir)
    history = frag_reuse_uuid(dataset)
    if index_type == "BTREE":
        # Without defer_index_remap a BTree is remapped eagerly, which is
        # refused while the history holds versions.
        with pytest.raises(OSError, match="pending remaps"):
            dataset.optimize.compact_files(
                target_rows_per_fragment=4_000, num_threads=1
            )
        assert frag_reuse_uuid(lance.dataset(base_dir)) == history
    else:
        # Without defer_index_remap it records nothing, also over the recorded
        # output, and the index stops covering what it rewrote.
        metrics = dataset.optimize.compact_files(
            target_rows_per_fragment=4_000, num_threads=1
        )
        assert metrics.fragments_removed == 3
        dataset = lance.dataset(base_dir)
        assert frag_reuse_uuid(dataset) == history
        assert not index_coverage(dataset) & {
            fragment.fragment_id for fragment in dataset.get_fragments()
        }
        assert_rows_keep_their_ids(before, dataset)
        for value in [10, 1_999, 2_700, 3_999]:
            assert dataset.to_table(filter=f"i = {value}")["i"].to_pylist() == [value]

    # Asked to defer, it records again.
    lance.write_dataset(pa.table({"i": range(4_000, 4_010)}), base_dir, mode="append")
    dataset = lance.dataset(base_dir)
    before = rows_with_identity(dataset)
    dataset.optimize.compact_files(
        target_rows_per_fragment=10_000, defer_index_remap=True, num_threads=1
    )
    dataset = lance.dataset(base_dir)
    assert frag_reuse_uuid(dataset) != history
    assert_translations_hold(before, base_dir)
    assert dataset.to_table(filter="i = 4005")["i"].to_pylist() == [4_005]


def test_raw_rewrite_without_recording_falls_back_to_scans_with_stable_row_ids(
    tmp_path: Path,
):
    base_dir = tmp_path / "dataset"
    before = start_recording(base_dir)
    dataset = lance.dataset(base_dir)
    history = frag_reuse_uuid(dataset)
    lance.write_dataset(
        pa.table({"i": range(4_000, 4_010)}),
        base_dir,
        mode="append",
    )
    dataset = lance.dataset(base_dir)
    dataset.optimize.optimize_indices()
    dataset = lance.dataset(base_dir)
    before = rows_with_identity(dataset)
    covered = index_coverage(dataset)
    rewritten = [fragment.fragment_id for fragment in dataset.get_fragments()][-2:]
    plan = Compaction.plan(
        dataset,
        options=dict(
            target_rows_per_fragment=4_000,
            excluded_fragment_ids=[
                fragment.fragment_id
                for fragment in dataset.get_fragments()
                if fragment.fragment_id not in rewritten
            ],
            num_threads=1,
        ),
    )
    (result,) = [task.execute(dataset) for task in plan.tasks]
    group = lance.LanceOperation.RewriteGroup(
        old_fragments=result.original_fragments,
        new_fragments=result.new_fragments,
    )
    operation = lance.LanceOperation.Rewrite(groups=[group], rewritten_indices=[])
    dataset = lance.LanceDataset.commit(
        base_dir, operation, read_version=dataset.version
    )
    assert frag_reuse_uuid(dataset) == history
    assert index_coverage(dataset) == covered - set(rewritten)
    assert_rows_keep_their_ids(before, dataset)
    for value in [10, 2_400, 2_700, 3_999, 4_005]:
        assert dataset.to_table(filter=f"i = {value}")["i"].to_pylist() == [value]


def test_frag_reuse_index_cannot_be_dropped_with_stable_row_ids(tmp_path: Path):
    base_dir = tmp_path / "dataset"
    before = start_recording(base_dir)
    dataset = lance.dataset(base_dir)
    with pytest.raises(ValueError, match="Cannot remove the fragment reuse index"):
        dataset.drop_index("__lance_frag_reuse")
    dataset = lance.dataset(base_dir)
    assert any(idx.name == "__lance_frag_reuse" for idx in dataset.describe_indices())
    assert_translations_hold(before, base_dir)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_describe_indices_matches_list_indices_for_frag_reuse(tmp_path: Path):
    """describe_indices() and list_indices() must agree on the index_type
    string for every index, including the __lance_frag_reuse system index
    that defer_index_remap produces.

    list_indices() is a wrapper over describe_indices(), so the two must stay
    in sync. System indices are identified by name via infer_system_index_type()
    in rust/lance/src/index.rs::IndexDescriptionImpl::try_new.
    """
    base_dir = tmp_path / "dataset"
    data = pa.table({"i": range(6_000), "val": range(6_000)})
    dataset = lance.write_dataset(data, base_dir, max_rows_per_file=1_000)
    dataset.create_scalar_index("i", "BTREE")
    dataset.delete("i < 500")
    dataset.optimize.compact_files(
        target_rows_per_fragment=2_000, defer_index_remap=True, num_threads=1
    )

    dataset = lance.dataset(base_dir)
    described = {d.name: d.index_type for d in dataset.describe_indices()}
    listed = {idx["name"]: idx["type"] for idx in dataset.list_indices()}

    assert "__lance_frag_reuse" in listed, (
        "test precondition: defer_index_remap should produce a frag-reuse index"
    )
    assert described == listed, (
        "describe_indices and list_indices disagree on index_type:\n"
        f"  describe_indices: {described}\n"
        f"  list_indices:     {listed}"
    )


@pytest.mark.parametrize(
    "version", [None, "2.0", "2.1", "2.2", "2.3", "stable", "next"]
)
def test_dataset_distributed_optimize(tmp_path: Path, version):
    base_dir = tmp_path / "dataset"
    data = pa.table({"a": range(8), "b": range(8)})

    dataset = lance.write_dataset(
        data,
        base_dir,
        max_rows_per_file=2,
        data_storage_version="2.1",
    )
    fragments = dataset.get_fragments()
    assert len(fragments) == 4

    plan = Compaction.plan(
        dataset,
        options=dict(
            target_rows_per_fragment=4,
            num_threads=1,
            data_storage_version=version,
        ),
    )
    assert plan.read_version == 1
    assert plan.num_tasks() == 2
    assert plan.tasks[0].fragments == [frag.metadata for frag in fragments[0:2]]
    assert plan.tasks[1].fragments == [frag.metadata for frag in fragments[2:4]]
    assert repr(plan) == "CompactionPlan(read_version=1, tasks=<2 compaction tasks>)"

    excluded_plan = Compaction.plan(
        dataset,
        options=dict(
            target_rows_per_fragment=4,
            excluded_fragment_ids=[1, 1, 999],
            num_threads=1,
        ),
    )
    assert excluded_plan.num_tasks() == 1
    assert excluded_plan.tasks[0].fragments == [
        frag.metadata for frag in fragments[2:4]
    ]
    assert pickle.loads(pickle.dumps(excluded_plan)) == excluded_plan

    none_plan = Compaction.plan(
        dataset,
        options=dict(
            target_rows_per_fragment=4,
            excluded_fragment_ids=None,
            num_threads=1,
            data_storage_version=version,
        ),
    )
    assert none_plan == plan

    # Plan can be pickled
    assert pickle.loads(pickle.dumps(plan)) == plan

    pickled_task = pickle.dumps(plan.tasks[0])
    task = pickle.loads(pickled_task)
    assert task == plan.tasks[0]

    result1 = task.execute(dataset)
    assert result1.metrics.fragments_removed == 2
    assert result1.metrics.fragments_added == 1

    pickled_result = pickle.dumps(result1)
    result = pickle.loads(pickled_result)
    assert isinstance(result, RewriteResult)
    assert result == result1
    exact = {None: "2.1", "stable": "2.2", "next": "2.3"}.get(version, version)
    assert {
        f"{file.file_major_version}.{file.file_minor_version}"
        for fragment in result.new_fragments
        for file in fragment.files
    } == {exact}
    assert repr(result) == (
        f"RewriteResult(read_version=1, new_fragments={result.new_fragments!r}, "
        f"old_fragments={task.fragments!r})"
    )

    metrics = Compaction.commit(dataset, [result])
    assert metrics.fragments_removed == 2
    assert metrics.fragments_added == 1
    # Compaction occurs in two transactions so it increments the version by 2.
    assert dataset.version == 3
    assert dataset.data_storage_version == "2.1"
    assert dataset.to_table().sort_by("a") == data


def test_migration_via_fragment_apis(tmp_path):
    """
    This test is a regression of a case where we were using fragment APIs to migrate
    from v1 to v2 but that left the dataset in a state where it had v2 files but wasn't
    marked with the v2 writer flag.
    """
    data = pa.table({"a": range(800), "b": range(800)})

    # Create v1 dataset
    ds = lance.write_dataset(
        data, tmp_path / "dataset", max_rows_per_file=200, data_storage_version="legacy"
    )

    # Create empty v2 dataset
    lance.write_dataset(
        data_obj=[],
        uri=tmp_path / "dataset2",
        schema=ds.schema,
        data_storage_version="2.0",
    )

    # Add v2 files
    fragments = []
    for frag in ds.get_fragments():
        reader = ds.scanner(fragments=[frag])
        fragments.append(
            lance.LanceFragment.create(
                dataset_uri=tmp_path / "dataset2",
                data=reader,
                fragment_id=frag.fragment_id,
                data_storage_version="2.0",
            )
        )

    # Commit
    operation = lance.LanceOperation.Overwrite(ds.schema, fragments)
    ds2 = lance.LanceDataset.commit(tmp_path / "dataset2", operation)

    # Compact, dataset should still be v2
    ds2.optimize.compact_files()

    ds2 = lance.dataset(tmp_path / "dataset2")

    assert ds2.data_storage_version == "2.0"


def test_optimize_indices_second_call_is_noop(tmp_path: Path):
    """A second optimize_indices call when nothing has changed since the first
    must not write any new files to the dataset directory."""
    base_dir = tmp_path / "dataset"

    def assert_optimize_is_noop(dataset: lance.LanceDataset):
        version_before = dataset.version
        files_before = {
            path.relative_to(base_dir) for path in base_dir.rglob("*") if path.is_file()
        }

        dataset.optimize.optimize_indices()

        files_after = {
            path.relative_to(base_dir) for path in base_dir.rglob("*") if path.is_file()
        }
        assert dataset.version == version_before
        assert files_after == files_before

    n = 1024
    rng = np.random.default_rng(0)
    vectors = rng.standard_normal((n, 8)).astype(np.float32)
    table = pa.table(
        {
            "id": pa.array(range(n), type=pa.int64()),
            "category": pa.array([f"cat{i % 4}" for i in range(n)]),
            "tags": pa.array([[f"t{i % 3}", f"t{(i + 1) % 3}"] for i in range(n)]),
            "doc": pa.array([f"hello world document {i}" for i in range(n)]),
            "name": pa.array([f"name_{i:05d}" for i in range(n)]),
            "value": pa.array(range(n), type=pa.int64()),
            "bloom_val": pa.array(range(n), type=pa.int64()),
            "vector": pa.FixedSizeListArray.from_arrays(
                pa.array(vectors.reshape(-1), type=pa.float32()), 8
            ),
        }
    )
    dataset = lance.write_dataset(table, base_dir)

    dataset.create_scalar_index("id", index_type="BTREE")
    dataset.create_scalar_index("category", index_type="BITMAP")
    dataset.create_scalar_index("tags", index_type="LABEL_LIST")
    dataset.create_scalar_index("doc", index_type="INVERTED")
    dataset.create_scalar_index("name", index_type="NGRAM")
    dataset.create_scalar_index("value", index_type="ZONEMAP")
    dataset.create_scalar_index("bloom_val", index_type="BLOOMFILTER")
    # num_partitions=1 keeps this dataset balanced: the auto-rebalance check
    # in merge_indices only finds join candidates when num_partitions > 1, and
    # 1024 + 128 rows is well below the split threshold. Without this, the
    # rebalance heuristic would keep finding work on the small partitions.
    dataset.create_index(
        "vector", index_type="IVF_PQ", num_partitions=1, num_sub_vectors=2
    )

    extra_rows = 128
    extra_vectors = rng.standard_normal((extra_rows, 8)).astype(np.float32)
    extra = pa.table(
        {
            "id": pa.array(range(n, n + extra_rows), type=pa.int64()),
            "category": pa.array([f"cat{i % 4}" for i in range(extra_rows)]),
            "tags": pa.array([[f"t{i % 3}"] for i in range(extra_rows)]),
            "doc": pa.array([f"goodbye world document {i}" for i in range(extra_rows)]),
            "name": pa.array([f"add_{i:05d}" for i in range(extra_rows)]),
            "value": pa.array(range(n, n + extra_rows), type=pa.int64()),
            "bloom_val": pa.array(range(n, n + extra_rows), type=pa.int64()),
            "vector": pa.FixedSizeListArray.from_arrays(
                pa.array(extra_vectors.reshape(-1), type=pa.float32()), 8
            ),
        }
    )
    dataset = lance.write_dataset(extra, base_dir, mode="append")

    # First optimize: should pull the new fragment into each index.
    dataset.optimize.optimize_indices()
    assert_optimize_is_noop(dataset)

    # Consolidate the vector delta so every fragment has the same physical index
    # coverage; compaction intentionally avoids mixing fragments that do not.
    dataset.optimize.optimize_indices(num_indices_to_merge=10)

    # Compaction invalidates the old fragment coverage, so one optimize is needed
    # to rebuild each index. Further calls must return to the same steady state.
    compaction = dataset.optimize.compact_files(
        target_rows_per_fragment=2 * (n + extra_rows), num_threads=1
    )
    assert compaction.fragments_removed > 0
    dataset.optimize.optimize_indices()
    assert_optimize_is_noop(dataset)


def test_compaction_generates_rewrite_transaction(tmp_path: Path):
    # Create a small dataset with multiple fragments
    base_dir = tmp_path / "rewrite_txn"
    data = pa.table({"a": range(300), "b": range(300)})

    dataset = lance.write_dataset(data, base_dir, max_rows_per_file=100)

    # Run compaction: should perform a rewrite (no deletions materialized)
    dataset.optimize.compact_files(materialize_deletions=False, num_threads=1)

    # Verify at least one transaction is a Rewrite; guard against None entries
    transactions = dataset.get_transactions()
    assert any(
        t is not None and t.operation.__class__.__name__ == "Rewrite"
        for t in transactions
    )


def test_remap_row_addrs(tmp_path: Path):
    # Dataset.remap_row_addrs follows rows across a compaction via the
    # fragment-reuse index: an address valid before the compaction maps to the
    # row's new address after it. None when there is no fragment-reuse index.
    base_dir = tmp_path / "dataset"
    data = pa.table({"id": range(1_000), "v": range(1_000)})
    ds = lance.write_dataset(data, base_dir, max_rows_per_file=100)  # 10 fragments

    # No fragment-reuse index yet -> None (nothing to remap against).
    addrs = pa.array([0, 1 << 32, (5 << 32) | 7], pa.uint64())
    assert ds.remap_row_addrs(addrs) is None

    before = ds.scanner(columns=["id"], with_row_address=True).to_table()
    old = dict(zip(before["id"].to_pylist(), before["_rowaddr"].to_pylist()))

    ds.create_scalar_index("id", "BTREE")

    ds.optimize.compact_files(
        target_rows_per_fragment=1_000, defer_index_remap=True, num_threads=1
    )
    ds = lance.dataset(base_dir)
    assert any(idx.name == "__lance_frag_reuse" for idx in ds.describe_indices())

    after = ds.scanner(columns=["id"], with_row_address=True).to_table()
    new = dict(zip(after["id"].to_pylist(), after["_rowaddr"].to_pylist()))

    sample = [0, 137, 999]
    addresses = [old[i] for i in sample]
    expected = [new[i] for i in sample]
    assert ds.remap_row_addrs(pa.array(addresses, pa.uint64())).to_pylist() == expected
    assert ds.remap_row_addrs(pa.array(addresses)).to_pylist() == expected
    assert ds.remap_row_addrs(addresses).to_pylist() == expected
    chunks = pa.chunked_array([addresses, [None, addresses[0]]])
    assert ds.remap_row_addrs(chunks).to_pylist() == expected + [None, expected[0]]

    with pytest.raises(ValueError):
        ds.remap_row_addrs(pa.array([-1]))
    with pytest.raises(ValueError):
        ds.remap_row_addrs([1 << 64])
    with pytest.raises(TypeError):
        ds.remap_row_addrs([1.5])
    with pytest.raises(TypeError):
        ds.remap_row_addrs(pa.array([1.0]))
    with pytest.raises(ValueError, match="uint64"):
        ds._ds.remap_row_addrs(pa.array(addresses))
    with pytest.raises(ValueError, match="uint64"):
        ds._ds.remap_row_addrs(pa.array([1.0]))

    no_fri_ds = lance.write_dataset(pa.table({"id": [0, 1]}), tmp_path / "no_fri")
    with pytest.raises(ValueError, match="uint64"):
        no_fri_ds._ds.remap_row_addrs(pa.array([0]))


@pytest.mark.parametrize("min_bytes", [None, 1024 * 1024, 0, -1, 1024 * 1024 + 1])
def test_min_bytes_per_file(tmp_path: Path, min_bytes):
    dataset = lance.write_dataset(
        pa.table({"id": range(4)}), tmp_path / "dataset", max_rows_per_file=2
    )
    dataset.update_config({"lance.compaction.min_bytes_per_file": "1"})
    options = dict(max_bytes_per_file=1024 * 1024, min_bytes_per_file=min_bytes)
    if min_bytes is not None and (min_bytes <= 0 or min_bytes > 1024 * 1024):
        error = ValueError if min_bytes < 0 else OSError
        with pytest.raises(error):
            Compaction.plan(dataset, options)
        with pytest.raises(error):
            dataset.optimize.compact_files(**options)
        return

    plan = Compaction.plan(dataset, options)
    assert json.loads(plan.json())["options"]["min_bytes_per_file"] == (
        1 if min_bytes is None else min_bytes
    )
    version = dataset.version
    metrics = dataset.optimize.compact_files(**options)
    if min_bytes is None:
        assert not plan.tasks
        assert metrics.fragments_removed == 0
        assert dataset.version == version
    else:
        assert plan.tasks
        assert metrics.fragments_removed == 2


def test_optimize_indices_upgrade_option(tmp_path: Path):
    """An upgrade reaches every entry point; nothing is behind at minor 0."""
    uri = str(tmp_path / "dataset")
    dataset = lance.write_dataset(pa.table({"id": range(64)}), uri)
    dataset.start_tracking_index_minor_versions()
    dataset.create_scalar_index("id", "BTREE", name="id_idx")
    [segment] = dataset.describe_indices()[0].segments
    assert dataset.stats.index_stats("id_idx")["num_segments_behind"] == 0

    dataset.optimize.optimize_indices(max_rows_to_upgrade=1)
    plan = OptimizeIndices.plan(dataset, {"max_rows_to_upgrade": 1})
    assert not plan.tasks
    assert [s.uuid for s in dataset.describe_indices()[0].segments] == [segment.uuid]


def test_optimize_indices_rejects_unknown_options(tmp_path: Path):
    """An option name optimize_indices does not know must raise. Ignored, a
    misspelled ``index_names`` runs the default optimize over every index."""
    uri = str(tmp_path / "dataset")
    dataset = lance.write_dataset(pa.table({"id": range(64)}), uri)
    dataset.create_scalar_index("id", "BTREE", name="id_idx")
    dataset = lance.write_dataset(pa.table({"id": range(64, 128)}), uri, mode="append")
    version = dataset.version

    with pytest.raises(TypeError, match="index_name"):
        dataset.optimize.optimize_indices(index_name=["id_idx"])
    with pytest.raises(ValueError, match="Invalid optimize_indices option: index_name"):
        dataset._ds.optimize_indices(index_name=["id_idx"])
    with pytest.raises(ValueError, match="Invalid optimize_indices option: index_name"):
        OptimizeIndices.plan(dataset, {"index_name": ["id_idx"]})
    with pytest.raises(ValueError, match="Invalid optimize_indices option: index_name"):
        OptimizeIndices.commit(dataset, [], {"index_name": ["id_idx"]})
    assert dataset.version == version
    assert lance.dataset(uri).version == version

    # A known option set to None is unset, in every entry point alike.
    plan = OptimizeIndices.plan(dataset, {"index_names": None, "retrain": None})
    assert [task.index_name for task in plan.tasks] == ["id_idx"]
    dataset.optimize.optimize_indices(index_names=["id_idx"], retrain=None)
    assert dataset.version == version + 1


def test_optimize_indices_distributed(tmp_path: Path):
    """The plan's tasks and merges travel to worker processes by pickle and
    their results travel back, while the table keeps taking writes."""

    def table(start: int, rows: int) -> pa.Table:
        vectors = np.random.default_rng(start).random((rows, 8), dtype=np.float32)
        return vec_to_table(vectors).append_column(
            "id", pa.array(range(start, start + rows))
        )

    # A vector index and a BTree index over fragment 0 (256 rows), then four
    # unindexed fragments 1..4 of 64 rows each.
    uri = str(tmp_path / "dataset")
    dataset = lance.write_dataset(table(0, 256), uri)
    dataset.create_index(
        "vector", index_type="IVF_FLAT", num_partitions=2, name="vector_idx"
    )
    dataset.create_scalar_index("id", "BTREE", name="id_idx")
    dataset = lance.write_dataset(
        table(256, 256), uri, mode="append", max_rows_per_file=64
    )
    version = dataset.version

    # Two tasks of two fragments per index, each index merged by one merge.
    plan = OptimizeIndices.plan(dataset, {"max_rows_per_task": 128})
    assert {(task.index_name, tuple(task.fragments)) for task in plan.tasks} == {
        ("vector_idx", (1, 2)),
        ("vector_idx", (3, 4)),
        ("id_idx", (1, 2)),
        ("id_idx", (3, 4)),
    }
    assert len(plan.merges) == 2
    segment_plan = OptimizeIndices.plan(dataset, {"max_rows_per_segment": 128})
    assert {
        (task.index_name, tuple(task.fragments)) for task in segment_plan.tasks
    } == {(task.index_name, tuple(task.fragments)) for task in plan.tasks}
    # The task and output bounds pack separately: four 128-row task results
    # become four output segments instead of the two groups above.
    assert sorted(merge.group for merge in segment_plan.merges) == [0, 1, 2, 3]

    # Each worker rebuilds its own dataset handle from the pickled one, as a
    # worker on another machine would; a unit reads the version it was
    # planned from, whatever version the handle is at.
    context = multiprocessing.get_context("spawn")
    with context.Pool(2) as pool:
        built = pool.starmap_async(
            OptimizeIndexTask.execute, [(task, dataset) for task in plan.tasks]
        ).get(timeout=300)
        assert len(built) == 4 and None not in built
        # An append lands after the task results and before the merges: the
        # commit still goes through, and the new fragment waits for the next
        # optimize.
        lance.write_dataset(table(512, 10), uri, mode="append")
        # Every merge may be given every task result.
        merged = pool.starmap_async(
            OptimizeIndexMerge.execute,
            [(merge, dataset, built) for merge in plan.merges],
        ).get(timeout=300)
    assert {result.group for result in merged} == {merge.group for merge in plan.merges}

    # The two-argument form is the original one: the commit takes the
    # defaults, which is all a non-consolidating merge needs.
    OptimizeIndices.commit(dataset, merged)
    assert dataset.version == version + 2
    # The vector tasks appended a segment; the BTree merge absorbed the old one.
    assert dataset.stats.index_stats("vector_idx")["num_indices"] == 2
    assert dataset.stats.index_stats("id_idx")["num_indices"] == 1
    for name in ["vector_idx", "id_idx"]:
        stats = dataset.stats.index_stats(name)
        assert stats["num_indexed_rows"] == 512
        assert stats["num_unindexed_rows"] == 10
    assert dataset.to_table(filter="id = 300")["id"].to_pylist() == [300]
    # Rows of the new fragments find themselves through one partition: the
    # segments the tasks built put them where the reference model says.
    sample = dataset.to_table(
        columns=["id", "vector"], filter="id >= 256 and id < 512 and id % 16 = 0"
    )
    assert sample.num_rows == 16
    hits = 0
    for id_, vector in zip(sample["id"].to_pylist(), sample["vector"].to_pylist()):
        nearest = dataset.to_table(
            columns=["id"],
            nearest={"column": "vector", "q": vector, "k": 1, "nprobes": 1},
        )
        hits += nearest["id"].to_pylist() == [id_]
    assert hits / sample.num_rows == 1.0

    # Only the fragment appended meanwhile is left to plan.
    plan = OptimizeIndices.plan(dataset, {"max_rows_per_task": 128})
    assert {tuple(task.fragments) for task in plan.tasks} == {(5,)}


@pytest.mark.parametrize("distributed", [False, True])
def test_optimize_indices_consolidate(tmp_path: Path, distributed: bool):
    """A consolidation budget merges the newest vector segments that fit it,
    in one process or as a plan committed with the same options."""

    def table(start: int, rows: int) -> pa.Table:
        vectors = np.random.default_rng(start).random((rows, 8), dtype=np.float32)
        return vec_to_table(vectors).append_column(
            "id", pa.array(range(start, start + rows))
        )

    # One segment per fragment: 100 rows over fragment 0, then 50 rows over
    # each of fragments 1 and 2; fragment 3 (50 rows) stays unindexed.
    uri = str(tmp_path / "dataset")
    dataset = lance.write_dataset(table(0, 100), uri)
    dataset.create_index(
        "vector", index_type="IVF_FLAT", num_partitions=2, name="vector_idx"
    )
    for start in (100, 150):
        dataset = lance.write_dataset(table(start, 50), uri, mode="append")
        dataset.optimize.optimize_indices(num_indices_to_merge=0)
    dataset = lance.write_dataset(table(200, 50), uri, mode="append")
    assert dataset.stats.index_stats("vector_idx")["num_indices"] == 3

    options = {"max_rows_to_consolidate": 100}
    if distributed:
        plan = OptimizeIndices.plan(dataset, options)
        assert plan.tasks == [] and len(plan.merges) == 1
        merged = plan.merges[0].execute(dataset, [])
        with pytest.raises(ValueError, match="replace a source twice"):
            OptimizeIndices.commit(dataset, [merged, merged], options)
        OptimizeIndices.commit(dataset, [merged], options)
    else:
        dataset.optimize.optimize_indices(**options)

    # The two 50-row segments fit the budget and merge; the 100-row segment
    # and the unindexed fragment are left alone.
    (index,) = dataset.describe_indices()
    assert {tuple(segment.fragment_ids) for segment in index.segments} == {
        (0,),
        (1, 2),
    }
    assert dataset.stats.index_stats("vector_idx")["num_unindexed_rows"] == 50
    vector = dataset.to_table(columns=["vector"], filter="id = 175")["vector"][0]
    nearest = dataset.to_table(
        columns=["id"], nearest={"column": "vector", "q": vector.as_py(), "k": 1}
    )
    assert nearest["id"].to_pylist() == [175]


def _vector_table(start: int, rows: int) -> pa.Table:
    vectors = np.random.default_rng(start).random((rows, 8), dtype=np.float32)
    return vec_to_table(vectors).append_column(
        "id", pa.array(range(start, start + rows))
    )


@pytest.mark.parametrize("distributed", [False, True])
def test_optimize_indices_consolidate_selected(tmp_path: Path, distributed: bool):
    """A segment selection merges the chosen segments only, in one process or
    as a plan committed with the same options."""

    uri = str(tmp_path / "dataset")
    dataset = lance.write_dataset(_vector_table(0, 100), uri)
    dataset.create_index(
        "vector", index_type="IVF_FLAT", num_partitions=2, name="vector_idx"
    )
    for start in (100, 150):
        dataset = lance.write_dataset(_vector_table(start, 50), uri, mode="append")
        dataset.optimize.optimize_indices(num_indices_to_merge=0)
    (index,) = dataset.describe_indices()
    old = index.segments
    assert [sorted(segment.fragment_ids) for segment in old] == [[0], [1], [2]]

    # Both spellings of a segment id select it; the 100-row segment stays.
    options = {
        "index_names": ["vector_idx"],
        "segments_to_consolidate": [old[1].uuid, uuid.UUID(old[2].uuid)],
    }
    if distributed:
        plan = OptimizeIndices.plan(dataset, options)
        assert len(plan.merges) == 1
        results = [task.execute(dataset) for task in plan.tasks]
        merged = plan.merges[0].execute(dataset, results)
        OptimizeIndices.commit(dataset, [merged], options)
    else:
        dataset.optimize.optimize_indices(**options)

    (index,) = dataset.describe_indices()
    assert {tuple(segment.fragment_ids) for segment in index.segments} == {(0,), (1, 2)}
    assert any(segment.uuid == old[0].uuid for segment in index.segments)
    vector = dataset.to_table(columns=["vector"], filter="id = 175")["vector"][0]
    nearest = dataset.to_table(
        columns=["id"], nearest={"column": "vector", "q": vector.as_py(), "k": 1}
    )
    assert nearest["id"].to_pylist() == [175]


@pytest.mark.parametrize("distributed", [False, True])
def test_optimize_indices_split_selected_segment(tmp_path: Path, distributed: bool):
    """A segment selection with max_rows_per_segment splits a segment larger
    than the limit into several."""

    # One fragment per 50 rows, so one segment covers two fragments.
    uri = str(tmp_path / "dataset")
    dataset = lance.write_dataset(_vector_table(0, 100), uri, max_rows_per_file=50)
    dataset.create_index(
        "vector", index_type="IVF_FLAT", num_partitions=2, name="vector_idx"
    )
    (index,) = dataset.describe_indices()
    (old,) = index.segments
    assert sorted(old.fragment_ids) == [0, 1]

    options = {
        "index_names": ["vector_idx"],
        # Any iterable, not only a list.
        "segments_to_consolidate": (old.uuid,),
        "max_rows_per_segment": 50,
    }
    if distributed:
        plan = OptimizeIndices.plan(dataset, options)
        assert len(plan.merges) == 2
        results = [task.execute(dataset) for task in plan.tasks]
        merged = [merge.execute(dataset, results) for merge in plan.merges]
        OptimizeIndices.commit(dataset, merged, options)
    else:
        dataset.optimize.optimize_indices(**options)

    (index,) = dataset.describe_indices()
    assert [sorted(segment.fragment_ids) for segment in index.segments] == [[0], [1]]
    vector = dataset.to_table(columns=["vector"], filter="id = 25")["vector"][0]
    nearest = dataset.to_table(
        columns=["id"], nearest={"column": "vector", "q": vector.as_py(), "k": 1}
    )
    assert nearest["id"].to_pylist() == [25]


def test_optimize_indices_consolidate_selected_invalid(tmp_path: Path):
    """A selection needs distinct segments of exactly one index, no row budget
    and no other way to pick the work."""

    uri = str(tmp_path / "dataset")
    dataset = lance.write_dataset(_vector_table(0, 100), uri)
    dataset.create_index(
        "vector", index_type="IVF_FLAT", num_partitions=2, name="vector_idx"
    )
    (segment,) = dataset.describe_indices()[0].segments

    for options, error in [
        # Core reports empty, repeated and unnamed selections in one sentence;
        # each condition is matched by the part of it that only it triggers.
        (
            {"index_names": ["vector_idx"], "segments_to_consolidate": []},
            "a segment selection needs",
        ),
        (
            {
                "index_names": ["vector_idx"],
                "segments_to_consolidate": [segment.uuid] * 2,
            },
            "needs distinct segments",
        ),
        # No index name to consolidate.
        ({"segments_to_consolidate": [segment.uuid]}, "exactly one index name"),
        (
            {
                "index_names": ["vector_idx", "other"],
                "segments_to_consolidate": [segment.uuid],
            },
            "exactly one index name",
        ),
        (
            {
                "index_names": ["vector_idx"],
                "segments_to_consolidate": [segment.uuid],
                "max_rows_to_consolidate": 100,
            },
            "takes no row budget",
        ),
        (
            {
                "index_names": ["vector_idx"],
                "segments_to_consolidate": [segment.uuid],
                "num_indices_to_merge": 1,
            },
            "requires positive row limits",
        ),
        (
            {
                "index_names": ["vector_idx"],
                "segments_to_consolidate": [segment.uuid],
                "retrain": True,
            },
            "requires positive row limits",
        ),
        (
            {
                "index_names": ["vector_idx"],
                "segments_to_consolidate": [segment.uuid],
                "enable_partition_rebalancing": True,
            },
            "requires positive row limits",
        ),
    ]:
        # The in-process path reports core input errors as OSError.
        with pytest.raises(OSError, match=error):
            dataset.optimize.optimize_indices(**options)

    # A segment id that is not a uuid fails before the options reach the core.
    with pytest.raises(ValueError, match="invalid index segment uuid"):
        dataset.optimize.optimize_indices(
            index_names=["vector_idx"], segments_to_consolidate=["not-a-uuid"]
        )
    # The plan path classifies the same input errors as ValueError.
    with pytest.raises(ValueError, match="exactly one index name"):
        OptimizeIndices.plan(dataset, {"segments_to_consolidate": [segment.uuid]})

    # A lone id iterates as characters, so both spellings are refused, as is
    # an item that is neither spelling.
    for lone in (segment.uuid, uuid.UUID(segment.uuid), [1]):
        with pytest.raises(TypeError, match="iterable of str or uuid.UUID"):
            dataset.optimize.optimize_indices(
                index_names=["vector_idx"], segments_to_consolidate=lone
            )

    # None, the documented default, selects nothing.
    dataset.optimize.optimize_indices(
        index_names=["vector_idx"], segments_to_consolidate=None
    )


def test_read_transaction_of_a_compaction_that_rewrites_an_index(tmp_path: Path):
    # Compacting a stable-row-id table rewrites its BTREE index; the commit's
    # transaction must read back with every RewrittenIndex field.
    data = pa.table({"id": pa.array(range(64), pa.int64())})
    ds = lance.write_dataset(
        data, tmp_path, enable_stable_row_ids=True, max_rows_per_file=16
    )
    ds.create_scalar_index("id", "BTREE")
    ds.optimize.compact_files(target_rows_per_fragment=64)

    ds = lance.dataset(tmp_path)
    transaction = ds.read_transaction(ds.version)

    assert isinstance(transaction.operation, lance.LanceOperation.Rewrite)
    (rewritten,) = transaction.operation.rewritten_indices
    (index,) = ds.describe_indices()
    assert rewritten.new_id == index.segments[0].uuid
    assert rewritten.new_details_type_url == index.type_url
    assert isinstance(rewritten.new_details_value, bytes)
    assert rewritten.new_index_version == index.segments[0].index_version


def test_compaction_while_the_handle_is_borrowed(tmp_path: Path):
    # Compaction that commits while another call is using the same handle must not
    # raise after the commit has landed. `take_scan` holds the handle while it calls
    # `__iter__` on its argument, so the compaction always commits inside that borrow.
    uri = tmp_path / "data"
    for i in range(4):
        lance.write_dataset(
            pa.table({"a": range(i * 10, i * 10 + 10)}),
            uri,
            mode="append" if i else "create",
        )
    ds = lance.dataset(uri)
    version_before = ds.version
    metrics = []

    class CompactOnIter:
        def __iter__(self):
            metrics.append(ds.optimize.compact_files())
            return iter([])

    ds._ds.take_scan(CompactOnIter())

    assert metrics[0].fragments_removed == 4
    assert ds.version == version_before
    ds.checkout_latest()
    assert ds.version > version_before
    assert len(ds.get_fragments()) == 1
    assert sorted(ds.to_table()["a"].to_pylist()) == list(range(40))


def test_cleanup_frag_reuse_index(tmp_path: Path):
    base_dir = tmp_path / "dataset"
    data = pa.table({"i": range(6_000), "val": range(6_000)})
    dataset = lance.write_dataset(data, base_dir, max_rows_per_file=1_000)
    dataset.create_scalar_index("i", "BTREE")
    dataset.delete("i < 500")
    dataset.optimize.compact_files(
        target_rows_per_fragment=2_000, defer_index_remap=True, num_threads=1
    )
    assert dataset.stats.index_stats("__lance_frag_reuse")["num_versions"] == 1

    # Before indices catch up, cleanup must retain the generation and be a no-op.
    version_before_catchup = dataset.version
    dataset.optimize.cleanup_frag_reuse_index()
    assert dataset.version == version_before_catchup
    assert dataset.stats.index_stats("__lance_frag_reuse")["num_versions"] == 1
    assert dataset.to_table(filter="i = 2500")["i"].to_pylist() == [2500]

    # Catch the scalar index up, then prune obsolete generations.
    dataset.create_scalar_index("i", "BTREE", replace=True)
    assert dataset.stats.index_stats("__lance_frag_reuse")["num_versions"] == 1
    dataset.optimize.cleanup_frag_reuse_index()
    assert dataset.stats.index_stats("__lance_frag_reuse")["num_versions"] == 0
    assert dataset.to_table(filter="i = 2500")["i"].to_pylist() == [2500]

    # Running cleanup again when already at zero versions is a no-op.
    version_after_prune = dataset.version
    dataset.optimize.cleanup_frag_reuse_index()
    assert dataset.version == version_after_prune


def test_cleanup_frag_reuse_index_no_fri_is_noop(tmp_path: Path):
    base_dir = tmp_path / "dataset"
    dataset = lance.write_dataset(pa.table({"i": range(100)}), base_dir)
    version_before = dataset.version

    dataset.optimize.cleanup_frag_reuse_index()

    assert dataset.version == version_before
    assert not any(
        idx.name == "__lance_frag_reuse" for idx in dataset.describe_indices()
    )


def test_cleanup_frag_reuse_index_concurrent_conflict(tmp_path: Path):
    base_dir = tmp_path / "dataset"
    data = pa.table({"i": range(6_000), "val": range(6_000)})
    dataset = lance.write_dataset(data, base_dir, max_rows_per_file=1_000)
    dataset.create_scalar_index("i", "BTREE")
    dataset.optimize.compact_files(
        target_rows_per_fragment=2_000, defer_index_remap=True, num_threads=1
    )
    dataset.create_scalar_index("i", "BTREE", replace=True)
    assert dataset.stats.index_stats("__lance_frag_reuse")["num_versions"] == 1

    stale = lance.dataset(base_dir)
    dataset.optimize.cleanup_frag_reuse_index()
    assert dataset.stats.index_stats("__lance_frag_reuse")["num_versions"] == 0

    with pytest.raises(CommitConflictError) as exc_info:
        stale.optimize.cleanup_frag_reuse_index()
    assert exc_info.value.retryable is True

    stale.checkout_latest()
    version_latest = stale.version
    stale.optimize.cleanup_frag_reuse_index()
    assert stale.version == version_latest


@pytest.mark.parametrize("operation", ["optimize_indices", "compact_files"])
def test_maintenance_commit_conflict_is_typed(tmp_path: Path, operation):
    dataset = lance.write_dataset(
        pa.table({"id": range(2_000), "c": ["a"] * 2_000}),
        tmp_path,
        max_rows_per_file=200,
        enable_stable_row_ids=True,
    )
    dataset.create_scalar_index("id", "BTREE")
    dataset.delete("id % 3 = 0")
    dataset.insert(pa.table({"id": range(2_000, 2_100), "c": ["a"] * 100}))

    stale = lance.dataset(tmp_path)
    options = dict(target_rows_per_fragment=400, num_threads=1)
    if operation == "optimize_indices":
        dataset.optimize.compact_files(**options)
        run = stale.optimize.optimize_indices
    else:
        dataset.update({"c": "'b'"}, where="id < 50")
        run = partial(stale.optimize.compact_files, defer_index_remap=True, **options)

    with pytest.raises(CommitConflictError) as exc_info:
        run()
    assert exc_info.value.retryable is True

    stale.checkout_latest()
    run()


def test_compaction_commit_message(tmp_path: Path):
    # 1. Standard compact_files with commit_message
    ds1 = lance.write_dataset(
        pa.table({"a": range(4)}), tmp_path / "ds1", max_rows_per_file=2
    )
    ds1.optimize.compact_files(
        target_rows_per_fragment=4,
        num_threads=1,
        commit_message="Compact small files",
    )
    reopened1 = lance.dataset(tmp_path / "ds1")
    assert reopened1.read_transaction(reopened1.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Compact small files"
    }

    # 2. commit_message takes precedence over transaction_properties key
    ds2 = lance.write_dataset(
        pa.table({"a": range(4)}), tmp_path / "ds2", max_rows_per_file=2
    )
    ds2.optimize.compact_files(
        target_rows_per_fragment=4,
        num_threads=1,
        commit_message="Preferred message",
        transaction_properties={
            "job_id": "compact-1",
            LANCE_COMMIT_MESSAGE_KEY: "Ignored",
        },
    )
    reopened2 = lance.dataset(tmp_path / "ds2")
    assert reopened2.read_transaction(reopened2.version).transaction_properties == {
        "job_id": "compact-1",
        LANCE_COMMIT_MESSAGE_KEY: "Preferred message",
    }

    # 3. Column repack path
    ds3 = lance.write_dataset(pa.table({"a": range(4)}), tmp_path / "ds3")
    ds3.add_columns({"c1": "a + 1"})
    ds3.add_columns({"c2": "a + 2"})
    ds3.optimize.compact_files(
        max_data_files_per_fragment=1,
        scope="repack_columns",
        num_threads=1,
        commit_message="Repack columns",
    )
    reopened3 = lance.dataset(tmp_path / "ds3")
    assert reopened3.read_transaction(reopened3.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Repack columns"
    }

    # 4. Distributed Compaction.plan + Compaction.commit
    ds4 = lance.write_dataset(
        pa.table({"a": range(4)}), tmp_path / "ds4", max_rows_per_file=2
    )
    plan = Compaction.plan(
        ds4,
        {
            "target_rows_per_fragment": 4,
            "num_threads": 1,
            "commit_message": "Plan option",
        },
    )
    results = [task.execute(ds4) for task in plan.tasks]
    Compaction.commit(
        ds4,
        results,
        options={
            "commit_message": "Distributed compact",
            "transaction_properties": {"worker": "w1"},
        },
    )
    reopened4 = lance.dataset(tmp_path / "ds4")
    assert reopened4.read_transaction(reopened4.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Distributed compact",
        "worker": "w1",
    }

    # 5. Passing None leaves transaction_properties unset
    ds5 = lance.write_dataset(
        pa.table({"a": range(4)}), tmp_path / "ds5", max_rows_per_file=2
    )
    Compaction.execute(
        ds5,
        {
            "target_rows_per_fragment": 4,
            "num_threads": 1,
            "commit_message": None,
            "transaction_properties": None,
        },
    )
    reopened5 = lance.dataset(tmp_path / "ds5")
    assert reopened5.read_transaction(reopened5.version).transaction_properties == {}


def test_optimize_indices_and_cleanup_frag_reuse_commit_message(tmp_path: Path):
    ds = lance.write_dataset(
        pa.table({"i": range(20)}), tmp_path / "ds", max_rows_per_file=10
    )
    ds.create_scalar_index("i", "BTREE")
    lance.write_dataset(pa.table({"i": range(20, 30)}), tmp_path / "ds", mode="append")
    ds.checkout_latest()

    # 1. optimize_indices: commit_message overrides transaction_properties
    ds.optimize.optimize_indices(
        commit_message="Optimize indices",
        transaction_properties={
            "job": "idx-1",
            LANCE_COMMIT_MESSAGE_KEY: "Ignored",
        },
    )
    reopened = lance.dataset(tmp_path / "ds")
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        "job": "idx-1",
        LANCE_COMMIT_MESSAGE_KEY: "Optimize indices",
    }

    # 2. Distributed OptimizeIndices.commit with commit_message
    lance.write_dataset(pa.table({"i": range(30, 40)}), tmp_path / "ds", mode="append")
    ds.checkout_latest()
    plan = OptimizeIndices.plan(ds)
    built = [OptimizeIndexTask.execute(task, ds) for task in plan.tasks]
    merged = [OptimizeIndexMerge.execute(merge, ds, built) for merge in plan.merges]
    OptimizeIndices.commit(
        ds, merged, {"commit_message": "Distributed optimize indices"}
    )
    reopened = lance.dataset(tmp_path / "ds")
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Distributed optimize indices"
    }

    # 3. cleanup_frag_reuse_index with commit_message
    ds.optimize.compact_files(
        target_rows_per_fragment=100,
        defer_index_remap=True,
        num_threads=1,
    )
    ds.create_scalar_index("i", "BTREE", replace=True)
    ds.optimize.cleanup_frag_reuse_index(commit_message="Cleanup frag reuse")
    reopened = lance.dataset(tmp_path / "ds")
    assert reopened.read_transaction(reopened.version).transaction_properties == {
        LANCE_COMMIT_MESSAGE_KEY: "Cleanup frag reuse"
    }

    # No-op cleanup when nothing remains to trim succeeds without error
    ds.optimize.cleanup_frag_reuse_index(commit_message="No-op cleanup")
