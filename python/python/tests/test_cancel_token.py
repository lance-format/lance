# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""lance.CancelToken: stop blocking calls running on worker threads."""

import asyncio
import threading

import lance
import numpy as np
import pyarrow as pa
import pytest
from lance.lance import _bound_cancel_tokens

ROW_COUNT = 2_000
DIM = 4


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    vec = np.random.default_rng(0).random((ROW_COUNT, DIM), dtype=np.float32)
    tbl = pa.table(
        {
            "id": np.arange(ROW_COUNT),
            "vec": pa.FixedSizeListArray.from_arrays(pa.array(vec.ravel()), DIM),
        }
    )
    uri = tmp_path_factory.mktemp("cancel") / "t.lance"
    return lance.write_dataset(tbl, uri, max_rows_per_file=500)


def _is_cancel(exc: BaseException) -> bool:
    # Readers surface it through the Arrow C stream, as an Arrow error.
    return isinstance(exc, lance.QueryCancelledError) or "lance query cancelled" in str(
        exc
    )


def test_token_api():
    token = lance.CancelToken()
    assert not token.cancelled and token.reason is None
    assert repr(token) == "CancelToken(active)"
    assert token.cancel("deadline") is True
    assert token.cancel("again") is False  # first reason wins
    assert token.cancelled and token.reason == "deadline"
    assert issubclass(lance.QueryCancelledError, RuntimeError)


def test_unbound_calls_are_unaffected(dataset):
    token = lance.CancelToken()
    token.cancel()
    # Not bound: a cancelled token has no effect.
    assert dataset.count_rows() == ROW_COUNT
    assert _bound_cancel_tokens() == 0


@pytest.mark.parametrize(
    "call",
    [
        lambda ds: ds.count_rows(),
        lambda ds: ds.count_rows(filter="id > 5"),
        lambda ds: ds.to_table(columns=["id"]),
        lambda ds: ds.take([1, 2, 3]),
        lambda ds: list(ds.to_batches(columns=["id"])),
        lambda ds: ds.to_table(
            columns=["id"],
            nearest={"column": "vec", "q": np.zeros(DIM, np.float32), "k": 5},
        ),
        # A progress callback routes index builds through a different wait loop.
        lambda ds: ds.create_scalar_index("id", "BTREE"),
        lambda ds: ds.create_scalar_index(
            "id", "BTREE", progress_callback=lambda _: None
        ),
    ],
)
def test_cancelled_token_stops_every_call_kind(dataset, call):
    token = lance.CancelToken()
    token.cancel("stop")
    with pytest.raises(Exception) as info:
        with token:
            call(dataset)
    assert _is_cancel(info.value)
    assert "stop" in str(info.value)
    assert _bound_cancel_tokens() == 0


@pytest.mark.parametrize("predicate", [None, "id > 5"])
def test_cancelled_token_stops_fragment_count_rows(dataset, predicate):
    fragment = dataset.get_fragments()[0]
    token = lance.CancelToken()
    token.cancel("stop")
    with token, pytest.raises(lance.QueryCancelledError, match="stop"):
        fragment.count_rows(filter=predicate)


def test_binding_is_scoped_and_survives_exceptions(dataset):
    outer, inner = lance.CancelToken(), lance.CancelToken()
    with outer:
        assert _bound_cancel_tokens() == 1
        with pytest.raises(ValueError):
            with inner:
                assert _bound_cancel_tokens() == 2
                raise ValueError("boom")
        assert _bound_cancel_tokens() == 1
        # The outer token alone does not cancel anything.
        assert dataset.count_rows() == ROW_COUNT
        inner.cancel()
        assert dataset.count_rows() == ROW_COUNT  # inner is no longer bound
        outer.cancel()
        with pytest.raises(lance.QueryCancelledError):
            dataset.count_rows()
    assert _bound_cancel_tokens() == 0


def test_tokens_are_per_thread(dataset):
    token = lance.CancelToken()
    token.cancel()
    seen = {}

    def other_thread():
        seen["rows"] = dataset.count_rows()
        seen["bound"] = _bound_cancel_tokens()

    with token:
        t = threading.Thread(target=other_thread)
        t.start()
        t.join()
    assert seen == {"rows": ROW_COUNT, "bound": 0}


def test_token_propagates_to_asyncio_to_thread(dataset):
    async def run():
        token = lance.CancelToken()
        token.cancel("stop")
        with token:
            with pytest.raises(lance.QueryCancelledError):
                await asyncio.to_thread(dataset.count_rows)
        assert dataset.count_rows() == ROW_COUNT

    asyncio.run(run())


def test_tokens_are_isolated_between_asyncio_tasks(dataset):
    async def run():
        token = lance.CancelToken()
        entered = asyncio.Event()
        release = asyncio.Event()

        async def bound():
            with token:
                entered.set()
                await release.wait()

        async def sibling():
            await entered.wait()
            try:
                token.cancel("stop")
                assert _bound_cancel_tokens() == 0
                assert dataset.count_rows() == ROW_COUNT
            finally:
                release.set()

        await asyncio.gather(bound(), sibling())

    asyncio.run(run())


def test_cancel_from_another_thread_stops_a_running_scan(dataset):
    token = lance.CancelToken()
    first_batch = threading.Event()
    stop = threading.Event()
    result = {}

    def scan():
        try:
            with token:
                while not stop.is_set():
                    for _ in dataset.to_batches(columns=["vec"], batch_size=128):
                        first_batch.set()
            result["outcome"] = "completed"
        except Exception as e:  # noqa: BLE001
            result["outcome"] = "cancelled" if _is_cancel(e) else repr(e)

    t = threading.Thread(target=scan, daemon=True)
    t.start()
    assert first_batch.wait(2)
    token.cancel("test")
    t.join(2)
    stop.set()
    t.join(2)
    assert not t.is_alive()
    assert result["outcome"] == "cancelled"
    # The dataset keeps working after the cancel.
    assert dataset.count_rows() == ROW_COUNT
