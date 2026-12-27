# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import os
import subprocess
import sys

import lance
import numpy as np
import pyarrow as pa
import pytest

BUILD_INDEXES = """
import sys
import lance

ds = lance.dataset(sys.argv[1])
for column, index_type, options in [
    ("text", "NGRAM", {}),
    ("vector", "IVF_PQ", {"num_partitions": 1, "num_sub_vectors": 2}),
]:
    create = ds.create_index if column == "vector" else ds.create_scalar_index
    try:
        create(column, index_type, **options)
        print(index_type, "ok")
    except OSError:
        print(index_type, "OSError")
"""


@pytest.mark.skipif(sys.platform == "win32", reason="Windows does not read TMPDIR")
@pytest.mark.parametrize(
    "temp_dir, expected",
    [("//work", "ok"), ("/work/../work", "ok"), ("/missing", "OSError")],
)
def test_build_index_with_unusual_temp_dir(tmp_path, temp_dir, expected):
    (tmp_path / "work").mkdir()
    values = np.random.default_rng(0).random(256 * 8, np.float32)
    table = pa.table(
        {
            "text": [f"word {i}" for i in range(256)],
            "vector": pa.FixedSizeListArray.from_arrays(values, 8),
        }
    )
    uri = str(tmp_path / "dataset")
    lance.write_dataset(table, uri)

    result = subprocess.run(
        [sys.executable, "-c", BUILD_INDEXES, uri],
        env={**os.environ, "TMPDIR": f"{tmp_path}{temp_dir}"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [f"NGRAM {expected}", f"IVF_PQ {expected}"]
