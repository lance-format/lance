# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Write the unnamed-column regression fixture with pylance 14.0.3."""

from pathlib import Path

import lance
import pyarrow as pa

assert lance.__version__ == "14.0.3"

dataset = lance.write_dataset(
    pa.table(
        {"id": pa.array([1, 2], pa.int32()), "value": pa.array([101, 202], pa.int32())}
    ),
    Path(__file__).with_name("data.lance"),
    data_storage_version="2.2",
    enable_stable_row_ids=True,
    max_rows_per_file=1,
)
dataset.insert(
    pa.table({"id": pa.array([3], pa.int32()), "value": pa.array([303], pa.int32())})
)
dataset.update({"id": "11"}, where="id = 1")
# Rename after the writes so the snapshot retains both insert and update history.
dataset.alter_columns({"path": "value", "name": ""})
assert dataset.schema.names == ["id", ""]
