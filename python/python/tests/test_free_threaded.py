# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import sys
import sysconfig
import threading
from concurrent.futures import ThreadPoolExecutor

import lance
import pyarrow as pa
import pyarrow.compute as pc
import pytest

FREE_THREADED = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))


@pytest.mark.skipif(not FREE_THREADED, reason="requires a free-threaded CPython")
def test_import_keeps_gil_disabled():
    assert lance.__version__
    assert not sys._is_gil_enabled()


def test_concurrent_reads_share_dataset(tmp_path):
    num_rows = 1_000
    table = pa.table({"id": pa.array(range(num_rows), pa.int64())})
    dataset = lance.write_dataset(table, tmp_path, max_rows_per_file=250)
    assert len(dataset.get_fragments()) == 4

    num_threads = 8
    start = threading.Barrier(num_threads)

    def read(_):
        start.wait(timeout=30)
        return (
            dataset.count_rows(),
            dataset.to_table().num_rows,
            dataset.to_table(filter="id % 2 = 0").num_rows,
            pc.sum(dataset.to_table(columns=["id"], filter="id >= 500")["id"]).as_py(),
        )

    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        results = list(pool.map(read, range(num_threads)))

    expected = (num_rows, num_rows, num_rows // 2, sum(range(500, num_rows)))
    assert results == [expected] * num_threads
    if FREE_THREADED:
        assert not sys._is_gil_enabled()
