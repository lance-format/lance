# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import contextlib
import multiprocessing
import os
import pickle
import shutil
import signal
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path
from threading import Event
from unittest.mock import patch

import lance
import numpy as np
import psutil
import pyarrow as pa
import pytest
from lance_namespace import DescribeTableResponse, LanceNamespace

torch = pytest.importorskip("torch")

import lance.torch.async_dataset as async_module  # noqa: E402
from lance.torch.async_dataset import AsyncDataset, async_dataset  # noqa: E402
from lance.torch.data import SafeLanceDataset, get_safe_loader  # noqa: E402


@pytest.fixture(scope="module")
def temp_lance_dataset(tmp_path_factory):
    """Create temporary Lance dataset for testing"""
    test_dir = tmp_path_factory.mktemp("lance_data")
    dataset_path = test_dir / "test_dataset.lance"

    # Generate test data with batch_size aligned sample count
    num_samples = 96  # 16 samples/batch * 6 batches
    data = pa.table(
        {
            "id": range(num_samples),
            "embedding": [
                np.random.rand(128).astype(np.float32).tobytes()
                for _ in range(num_samples)
            ],
        }
    )

    lance.write_dataset(data, dataset_path)
    yield str(dataset_path)


def test_dataset_initialization(temp_lance_dataset):
    """Verify dataset basic functionality"""
    ds = SafeLanceDataset(temp_lance_dataset)

    # Validate metadata
    assert len(ds) == 96, "Sample count should match configured size"

    # Validate single sample format
    sample = ds[0]
    assert isinstance(sample, dict), "Sample should be dictionary type"
    assert {"id", "embedding"}.issubset(sample.keys()), "Missing required fields"


@pytest.mark.parametrize("num_workers", [0, 2])
def test_multiprocess_loading(temp_lance_dataset, capsys, num_workers):
    """Verify single- and multi-worker data loading"""
    dataset = SafeLanceDataset(temp_lance_dataset)
    loader = get_safe_loader(
        dataset,
        num_workers=num_workers,
        batch_size=16,
        drop_last=False,  # Ensure full batches
    )

    total_samples = 0
    for batch in loader:
        assert batch["id"].shape == (16,), "Batch dimension mismatch"
        total_samples += batch["id"].shape[0]

    # Validate complete dataset loading
    assert total_samples == 96, "Should load all samples"


@pytest.mark.parametrize(
    "num_workers,dataset_options",
    [
        pytest.param(0, None, id="in-process"),
        pytest.param(2, None, id="spawn"),
        pytest.param(0, {"asof": datetime.max}, id="as-of"),
    ],
)
def test_safe_loader_reads_construction_snapshot(
    tmp_path, num_workers, dataset_options
):
    uri = tmp_path / "data.lance"
    lance.write_dataset(pa.table({"id": [0, 1, 2, 3]}), uri)
    dataset = SafeLanceDataset(uri, dataset_options=dataset_options)

    lance.write_dataset(pa.table({"id": [10, 11]}), uri, mode="overwrite")

    loader = get_safe_loader(
        dataset, batch_size=2, num_workers=num_workers, persistent_workers=False
    )
    assert len(dataset) == 4
    assert [value for batch in loader for value in batch["id"].tolist()] == [0, 1, 2, 3]
    fresh = SafeLanceDataset(uri)
    assert len(fresh) == 2
    assert fresh.__getitems__([0, 1]) == [{"id": 10}, {"id": 11}]


class _LocalSnapshotNamespace(LanceNamespace):
    def __init__(self, location):
        self.location = str(location)

    def namespace_id(self):
        return "safe-lance-dataset-snapshot-test"

    def describe_table(self, request):
        return DescribeTableResponse(
            location=self.location, storage_options={"test_credential": "vended"}
        )


@pytest.mark.parametrize("via_namespace", [False, True], ids=["uri", "namespace"])
def test_safe_loader_rejects_recreated_snapshot(tmp_path, via_namespace):
    uri = tmp_path / "data.lance"
    original = lance.write_dataset(pa.table({"id": [0, 1]}), uri)
    version, identity = original.version, original.snapshot_identity
    options = None
    if via_namespace:
        options = {
            "namespace_client": _LocalSnapshotNamespace(uri),
            "table_id": ["training"],
        }
    reader_uri = None if via_namespace else uri
    dataset = SafeLanceDataset(reader_uri, dataset_options=options)

    del original
    shutil.rmtree(uri)
    replacement = lance.write_dataset(pa.table({"id": [10, 11]}), uri)
    assert replacement.version == version
    assert replacement.count_rows() == len(dataset)
    assert identity is not None and replacement.snapshot_identity != identity

    loader = get_safe_loader(
        dataset, batch_size=2, num_workers=1, persistent_workers=False
    )
    with pytest.raises(RuntimeError, match="snapshot identity changed"):
        next(iter(loader))
    assert SafeLanceDataset(reader_uri, dataset_options=options)[0] == {"id": 10}


@pytest.mark.parametrize("via_namespace", [False, True], ids=["uri", "namespace"])
def test_safe_lance_dataset_preserves_tagged_branch_snapshot(tmp_path, via_namespace):
    uri = tmp_path / "data.lance"
    main = lance.write_dataset(pa.table({"id": [0]}), uri)
    branch = main.create_branch("train")
    branch = lance.write_dataset(pa.table({"id": [1]}), branch, mode="overwrite")
    main = lance.write_dataset(pa.table({"id": [2]}), main, mode="overwrite")
    assert main.version == branch.version

    main.tags.create("training-data", ("train", branch.version))
    options = {
        "version": "training-data",
        "storage_options": {"scheduler_error_mode": "fail_fast"},
    }
    if via_namespace:
        options.update(
            namespace_client=_LocalSnapshotNamespace(uri), table_id=["training"]
        )
        uri = None
    dataset = SafeLanceDataset(uri, dataset_options=options)
    main.tags.update("training-data", ("main", main.version))

    assert dataset[0] == {"id": 1}
    assert dataset._ds.initial_storage_options["scheduler_error_mode"] == "fail_fast"
    if via_namespace:
        assert dataset._ds.storage_options_accessor.has_provider()
    assert options["version"] == "training-data"
    assert SafeLanceDataset(uri, dataset_options=options)[0] == {"id": 2}

    # Even if the parent already read from the dataset, spawned workers
    # must open their own handle to the original snapshot.
    restored = pickle.loads(pickle.dumps(dataset))
    assert restored._ds is None
    assert restored[0] == {"id": 1}


def _creator_failure():
    raise ValueError("creator exploded")


def _abrupt_exit():
    os._exit(17)


def _empty_dataset():
    return []


class _FailureDataset(torch.utils.data.IterableDataset):
    def __init__(self, failing=None):
        self.failing = failing

    def __iter__(self):
        yield torch.tensor([17])
        if self.failing is not None:
            self.failing.set()
        raise ValueError("iteration exploded")


class _SerializationFailureDataset(torch.utils.data.IterableDataset):
    def __init__(self, kind, after_item):
        self.kind = kind
        self.after_item = after_item

    def __iter__(self):
        if self.after_item:
            yield torch.tensor([17])
        if self.kind == "unpicklable":
            yield lambda: None
        else:
            yield torch.ones(1, requires_grad=True) * 2


class _EpochDataset(torch.utils.data.IterableDataset):
    def __init__(self):
        self.epoch = 0

    def __iter__(self):
        self.epoch += 1
        yield None
        yield {"epoch": self.epoch, "pid": os.getpid(), "tensor": torch.tensor([1, 2])}


class _FullQueueDataset(torch.utils.data.IterableDataset):
    def __init__(self, ready, cancelled, finish_cleanup):
        self.ready = ready
        self.cancelled = cancelled
        self.finish_cleanup = finish_cleanup

    def __iter__(self):
        try:
            # The first item fills both the queue slot and its feeder's pipe.
            yield bytes(1024 * 1024)
            self.ready.set()
            yield 2
        finally:
            self.cancelled.set()
            self.finish_cleanup.wait()


class _LargeItemDataset(torch.utils.data.IterableDataset):
    def __iter__(self):
        yield bytes(16 * 1024 * 1024)


class _BlockedDataset(torch.utils.data.IterableDataset):
    def __init__(self, ready, release, ignore_termination=False):
        self.ready = ready
        self.release = release
        self.ignore_termination = ignore_termination

    def __iter__(self):
        if self.ignore_termination:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        self.ready.set()
        self.release.wait()
        yield 1


class _CountedItem:
    decoded = 0

    def __init__(self, epoch, index):
        self.epoch = epoch
        self.index = index

    def __setstate__(self, state):
        type(self).decoded += 1
        self.__dict__.update(state)


class _StreamingEpochDataset(torch.utils.data.IterableDataset):
    def __init__(self, first_epoch_rows, limit):
        self.first_epoch_rows = first_epoch_rows
        self.limit = limit
        self.epoch = 0

    def __iter__(self):
        self.epoch += 1
        index = 0
        while self.limit is None or index < self.limit:
            if self.epoch == 1:
                self.first_epoch_rows.value += 1
            yield _CountedItem(self.epoch, index)
            index += 1


class _CleanupDataset(torch.utils.data.IterableDataset):
    def __init__(self, cache_path, ready, release, cleaned):
        self.cache_path = Path(cache_path)
        self.cache_path.mkdir()
        self.ready = ready
        self.release = release
        self.cleaned = cleaned

    def __iter__(self):
        try:
            self.ready.set()
            self.release.wait()
            yield 1
        finally:
            self.cache_path.rmdir()
            self.cleaned.set()


def _async_lifecycle_scenario(scenario, start_method):
    multiprocessing.set_start_method(start_method, force=True)
    # Initial worker readiness uses the supervisor's deadline: fresh interpreters
    # must import PyTorch before entering the worker. Keep the operation-specific
    # deadlines below once the worker is running.
    # Shorten only the grace period to exercise escalation. Keep production reap
    # waits: the OS may need more time to report process exit on a loaded runner.
    shutdown_timeout = (
        0.05 if scenario in ("blocked_user_code", "ignored_termination") else 0.5
    )
    async_module._QUEUE_POLL_SECONDS = 0.01
    if scenario == "unused_context":
        with async_dataset(_creator_failure) as dataset:
            assert not dataset.started
        assert not dataset.started
        dataset.close()
    elif scenario == "start_failure":
        dataset = AsyncDataset(lambda: [])
        with pytest.raises(
            (AttributeError, pickle.PicklingError), match="local object"
        ):
            next(iter(dataset))
        assert not dataset.started
        dataset.close()
    elif scenario in ("creator_failure", "iteration_failure", "abrupt_exit"):
        creator, message = {
            "creator_failure": (_creator_failure, "ValueError: creator exploded"),
            "iteration_failure": (_FailureDataset, "ValueError: iteration exploded"),
            "abrupt_exit": (_abrupt_exit, "exited unexpectedly with exit code 17"),
        }[scenario]
        with async_dataset(creator, queue_size=1) as dataset:
            batches = iter(dataset)
            if scenario == "iteration_failure":
                assert torch.equal(next(batches), torch.tensor([17]))
            with pytest.raises(RuntimeError, match=message) as error:
                next(batches)
            if scenario != "abrupt_exit":
                assert "Traceback" in str(error.value)
            dataset.close()
    elif scenario.startswith(("unpicklable_", "nonleaf_")):
        after_item = scenario.endswith("after_item")
        kind = scenario.split("_", 1)[0]
        creator = partial(_SerializationFailureDataset, kind, after_item)
        message = "local object" if kind == "unpicklable" else "non-leaf tensor"
        with async_dataset(creator, queue_size=1) as dataset:
            batches = iter(dataset)
            if after_item:
                assert torch.equal(next(batches), torch.tensor([17]))
            with pytest.raises(RuntimeError, match=message) as error:
                next(batches)
            assert "Traceback" in str(error.value)
    elif scenario in ("early_exit", "repeated_close"):
        with async_dataset(_EpochDataset, queue_size=1) as dataset:
            batches = iter(dataset)
            assert next(batches) is None
            if scenario == "repeated_close":
                dataset.close()
                dataset.close()
            # Leave the epoch partially consumed when the context exits.
        batches.close()
    elif scenario in (
        "iterator_close",
        "break_epoch",
        "caught_exception",
        "peek_epoch",
        "overlapping_iterators",
    ):
        with async_dataset(_EpochDataset, queue_size=1) as dataset:
            if scenario in ("iterator_close", "overlapping_iterators"):
                batches = iter(dataset)
                assert next(batches) is None
                if scenario == "overlapping_iterators":
                    with pytest.raises(
                        RuntimeError, match="iterator is already active"
                    ):
                        next(iter(dataset))
                batches.close()
            elif scenario == "break_epoch":
                for item in dataset:
                    assert item is None
                    break
            elif scenario == "caught_exception":
                with pytest.raises(ValueError, match="consumer failed"):
                    for _ in dataset:
                        raise ValueError("consumer failed")
            else:
                assert next(iter(dataset)) is None
            worker_pid = dataset.worker.pid
            for epoch in (2, 3):
                batches = list(dataset)
                assert len(batches) == 2
                assert batches[0] is None
                assert batches[1]["epoch"] == epoch
                assert batches[1]["pid"] == worker_pid
                assert torch.equal(batches[1]["tensor"], torch.tensor([1, 2]))
    elif scenario == "discard_failure":
        failing = multiprocessing.Event()
        with async_dataset(partial(_FailureDataset, failing), queue_size=1) as dataset:
            batches = iter(dataset)
            assert torch.equal(next(batches), torch.tensor([17]))
            assert failing.wait(5), "Worker never reached the failure"
            batches.close()
            with pytest.raises(RuntimeError, match="ValueError: iteration exploded"):
                next(iter(dataset))
    elif scenario.startswith("cancel_epoch_"):
        queue_size = int(scenario.rsplit("_", 1)[1])
        limit = None if "endless" in scenario else 1_000_000
        first_epoch_rows = multiprocessing.Value("q", 0, lock=False)
        creator = partial(_StreamingEpochDataset, first_epoch_rows, limit)
        with async_dataset(creator, queue_size=queue_size) as dataset:
            first = next(iter(dataset))
            assert (first.epoch, first.index) == (1, 0)
            worker_pid = dataset.worker.pid
            batches = iter(dataset)
            second = next(batches)
            assert (second.epoch, second.index) == (2, 0)
            assert dataset.worker.pid == worker_pid
            assert first_epoch_rows.value <= queue_size + 2
            assert _CountedItem.decoded <= queue_size + 3
            batches.close()
    elif scenario.startswith("graceful_cleanup_"):
        ready = multiprocessing.Event()
        release = multiprocessing.Event()
        cleaned = multiprocessing.Event()
        join_started = Event()
        expected_timeout = 5.0 if scenario.endswith("default") else 7.5
        options = {} if scenario.endswith("default") else {"shutdown_timeout": 7.5}
        with tempfile.TemporaryDirectory() as base:
            cache_path = Path(base) / "worker-cache"
            creator = partial(_CleanupDataset, cache_path, ready, release, cleaned)
            with async_dataset(creator, queue_size=1, **options) as dataset:
                dataset._start()
                try:
                    assert ready.wait(), "Worker never began the read"
                    assert cache_path.is_dir()
                    native_join = dataset.worker.join
                    exit_codes = []

                    def join_worker(timeout):
                        join_started.set()
                        native_join(timeout=timeout)
                        exit_codes.append(dataset.worker.exitcode)

                    with (
                        patch.object(
                            dataset.worker, "join", side_effect=join_worker
                        ) as join,
                        patch.object(dataset.worker, "terminate") as terminate,
                        patch.object(dataset.worker, "kill") as kill,
                        ThreadPoolExecutor(max_workers=1) as executor,
                    ):
                        closed = executor.submit(dataset.close)
                        assert join_started.wait(5), (
                            "Close never began its grace period"
                        )
                        assert dataset.shutdown.value
                        release.set()
                        closed.result(timeout=10)
                        assert join.call_count == 1
                        assert join.call_args.kwargs == {"timeout": expected_timeout}
                        terminate.assert_not_called()
                        kill.assert_not_called()
                    assert exit_codes == [0]
                    assert cleaned.is_set()
                    assert not cache_path.exists()
                finally:
                    release.set()
    elif scenario.startswith("cached_"):
        from lance.torch.data import LanceDataset

        with tempfile.TemporaryDirectory() as base:
            source = Path(base) / "source.lance"
            lance.write_dataset(
                pa.table({"id": range(100)}), source, max_rows_per_file=20
            )
            cache_base = Path(base) / "cache"
            cache_base.mkdir()
            cache = str(cache_base) if scenario.endswith("path") else True
            creator = partial(LanceDataset, str(source), batch_size=1, cache=cache)
            with async_dataset(creator, queue_size=1) as dataset:
                if scenario == "cached_replay_peek":
                    assert [batch.item() for batch in dataset] == list(range(100))
                    shutil.rmtree(source)
                worker_pid = None
                for _ in range(3):
                    assert next(iter(dataset)).item() == 0
                    if worker_pid is None:
                        worker_pid = dataset.worker.pid
                    assert dataset.worker.pid == worker_pid
                assert [batch.item() for batch in dataset] == list(range(100))
                if source.exists():
                    shutil.rmtree(source)
                assert [batch.item() for batch in dataset] == list(range(100))
                assert dataset.worker.pid == worker_pid
                if scenario.endswith("path"):
                    assert len(list(cache_base.iterdir())) == 1
            assert list(cache_base.iterdir()) == []
    elif scenario in ("partial_transfer", "large_transfer"):
        with async_dataset(_LargeItemDataset, queue_size=1) as dataset:
            if scenario == "partial_transfer":
                dataset._start()
                # With no reader draining it, this frame cannot fit in the pipe.
                assert dataset.queue._reader.poll(None), (
                    "Worker never began the transfer"
                )
                dataset.worker.kill()
                dataset.worker.join(timeout=5)
                assert not dataset.worker.is_alive()
                message = f"exit code {dataset.worker.exitcode}"
                with pytest.raises(RuntimeError, match=message):
                    next(iter(dataset))
            else:
                batches = iter(dataset)
                assert next(batches) == bytes(16 * 1024 * 1024)
                with pytest.raises(StopIteration):
                    next(batches)
    elif scenario in ("blocked_producer", "blocked_user_code", "ignored_termination"):
        ready = multiprocessing.Event()
        if scenario == "blocked_producer":
            cancelled = multiprocessing.Event()
            finish_cleanup = multiprocessing.Event()
            creator = partial(_FullQueueDataset, ready, cancelled, finish_cleanup)
        else:
            creator = partial(
                _BlockedDataset,
                ready,
                multiprocessing.Event(),
                scenario == "ignored_termination",
            )
        dataset = AsyncDataset(creator, queue_size=1, shutdown_timeout=shutdown_timeout)
        try:
            dataset._start()
            assert ready.wait(), "Worker never reached the blocking operation"
            if scenario == "blocked_producer":
                # Prove cancellation while cleanup is deliberately held open.
                # Process teardown may exceed close()'s grace period under load.
                dataset.shutdown.value = True
                assert cancelled.wait(5), (
                    "Full queue prevented cooperative cancellation"
                )
                assert dataset.worker.is_alive()
                finish_cleanup.set()
                dataset.worker.join(timeout=5)
                assert not dataset.worker.is_alive(), "Worker did not finish cleanup"
                assert dataset.worker.exitcode == 0
            exit_codes = []
            native_close = dataset.worker.close

            def record_worker_exit():
                exit_codes.append(dataset.worker.exitcode)
                native_close()

            with (
                patch.object(dataset.worker, "join", wraps=dataset.worker.join) as join,
                patch.object(
                    dataset.worker, "terminate", wraps=dataset.worker.terminate
                ) as terminate,
                patch.object(dataset.worker, "kill", wraps=dataset.worker.kill) as kill,
                patch.object(dataset.worker, "close", side_effect=record_worker_exit),
            ):
                dataset.close()
                assert terminate.call_count == int(scenario != "blocked_producer")
                assert kill.call_count == int(scenario == "ignored_termination")
                assert [call.kwargs["timeout"] for call in join.call_args_list] == [
                    shutdown_timeout
                ] + [async_module._REAP_TIMEOUT_SECONDS] * (
                    terminate.call_count + kill.call_count
                )
                if scenario == "blocked_producer":
                    assert exit_codes == [0]
                elif scenario == "ignored_termination":
                    assert exit_codes == [-signal.SIGKILL]
                else:
                    assert len(exit_codes) == 1
                    assert exit_codes[0] is not None and exit_codes[0] != 0
        finally:
            if scenario == "blocked_producer":
                finish_cleanup.set()
            dataset.close()
        dataset.close()
    elif scenario in ("repeated_epochs", "empty_epochs"):
        creator = _EpochDataset if scenario == "repeated_epochs" else _empty_dataset
        with async_dataset(creator, queue_size=1) as dataset:
            for epoch in range(1, 4):
                batches = list(dataset)
                if scenario == "empty_epochs":
                    assert batches == []
                else:
                    assert batches[0] is None
                    assert len(batches) == 2
                    assert batches[1]["epoch"] == epoch
                    assert batches[1]["pid"] == dataset.worker.pid
                    assert torch.equal(batches[1]["tensor"], torch.tensor([1, 2]))
    else:
        raise AssertionError(f"Unknown lifecycle scenario: {scenario}")
    assert dataset.shutdown.value, "Closing AsyncDataset did not signal cancellation"
    assert not multiprocessing.active_children(), "AsyncDataset leaked a worker"


@pytest.mark.parametrize(
    "scenario,start_method",
    [
        (scenario, "spawn")
        for scenario in (
            "unused_context",
            "start_failure",
            "creator_failure",
            "iteration_failure",
            "unpicklable_empty_epoch",
            "unpicklable_after_item",
            "nonleaf_empty_epoch",
            "nonleaf_after_item",
            "abrupt_exit",
            "partial_transfer",
            "large_transfer",
            "early_exit",
            "iterator_close",
            "break_epoch",
            "caught_exception",
            "peek_epoch",
            "overlapping_iterators",
            "discard_failure",
            "cancel_epoch_endless_1",
            "cancel_epoch_endless_4",
            "cancel_epoch_large_1",
            "cancel_epoch_large_4",
            "graceful_cleanup_default",
            "graceful_cleanup_custom",
            "cached_first_peek",
            "cached_first_peek_path",
            "cached_replay_peek",
            "repeated_close",
            "blocked_producer",
            "blocked_user_code",
            "repeated_epochs",
            "empty_epochs",
        )
    ]
    + ([("ignored_termination", "spawn")] if os.name == "posix" else [])
    + (
        [
            (scenario, "forkserver")
            for scenario in (
                "repeated_epochs",
                "partial_transfer",
                "large_transfer",
                "unpicklable_after_item",
                "nonleaf_after_item",
                "peek_epoch",
                "discard_failure",
                "cancel_epoch_endless_1",
                "graceful_cleanup_custom",
                "cached_first_peek_path",
                "ignored_termination",
            )
        ]
        if "forkserver" in multiprocessing.get_all_start_methods()
        else []
    ),
)
def test_async_dataset_lifecycle(scenario, start_method):
    # A supervisor puts a deadline around the consumer as well as its worker.
    context = multiprocessing.get_context("spawn")
    process = context.Process(
        target=_async_lifecycle_scenario, args=(scenario, start_method)
    )
    process.start()
    try:
        process.join(timeout=15)
        assert not process.is_alive(), (
            f"AsyncDataset hung in {scenario} ({start_method})"
        )
        assert process.exitcode == 0, (
            f"AsyncDataset failed in {scenario} ({start_method})"
        )
    finally:
        if process.is_alive():
            for child in psutil.Process(process.pid).children(recursive=True):
                with contextlib.suppress(psutil.NoSuchProcess):
                    child.kill()
            process.kill()
            process.join(timeout=5)
        process.close()


@pytest.mark.parametrize("factory", [AsyncDataset, async_dataset])
@pytest.mark.parametrize(
    "shutdown_timeout", [-1.0, float("nan"), float("inf"), -float("inf")]
)
def test_async_dataset_invalid_shutdown_timeout(factory, shutdown_timeout):
    with pytest.raises(
        ValueError, match="shutdown_timeout must be finite and non-negative"
    ):
        if factory is AsyncDataset:
            factory(_empty_dataset, shutdown_timeout=shutdown_timeout)
        else:
            with factory(_empty_dataset, shutdown_timeout=shutdown_timeout):
                pass
