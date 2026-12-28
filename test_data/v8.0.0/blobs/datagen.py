# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Generate legacy Blob and Blob v2 fixtures with the released pylance 8.0.0 wheel."""

import shutil
from pathlib import Path

import lance
import pyarrow as pa

assert lance.__version__ == "8.0.0"

schema = pa.schema(
    [
        pa.field("id", pa.uint32(), nullable=False),
        pa.field(
            "blob",
            pa.large_binary(),
            metadata={
                "lance-encoding:blob": "true",
                "lance-encoding:blob-inline-size-threshold": "4",
                "lance-encoding:blob-dedicated-size-threshold": "12",
            },
        ),
    ]
)
table = pa.Table.from_pydict(
    {"id": [0, 1, 2], "blob": [b"legacy bytes", None, b""]}, schema=schema
)
for version in ["2.0", "2.1"]:
    dataset_path = Path(__file__).parent / f"v{version}.lance"
    shutil.rmtree(dataset_path, ignore_errors=True)
    dataset = lance.write_dataset(
        table,
        dataset_path,
        data_storage_version=version,
    )
    assert dataset.count_rows() == 3
    assert dataset.schema == schema

# Blob v2 nulls, alone and first in a struct at two depths. The second fragment has
# only nulls.
dataset_path = Path(__file__).parent / "v2.2_nulls.lance"
shutil.rmtree(dataset_path, ignore_errors=True)
for ids, blobs in [
    ([0, 1, 2, 3], [b"abc", None, b"", None]),
    ([4, 5], [None, None]),
]:
    values = pa.array([10 + i for i in ids], pa.int64())
    item = pa.StructArray.from_arrays(
        [lance.blob_array(blobs), values],
        fields=[lance.blob_field("blob"), pa.field("n", pa.int64())],
        mask=pa.array([i == 3 for i in ids]),
    )
    outer = pa.StructArray.from_arrays([item], fields=[pa.field("item", item.type)])
    table = pa.table(
        [pa.array(ids, pa.int64()), lance.blob_array(blobs), item, outer],
        schema=pa.schema(
            [
                pa.field("id", pa.int64()),
                lance.blob_field("blob"),
                pa.field("item", item.type),
                pa.field("outer", outer.type),
            ]
        ),
    )
    lance.write_dataset(table, dataset_path, mode="append", data_storage_version="2.2")
