# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Run with uv run --no-project --with pylance==7.1.0 --with pyarrow==20.0.0 datagen.py."""

from pathlib import Path
from uuid import uuid4

import lance
import pyarrow as pa
from lance.dataset import Index
from lance.indices import IndexConfig

assert lance.__version__ == "7.1.0"

path = Path(__file__).parent / "btree_range.lance"
# Both ranges end in a short page. The duplicate key spans the file boundary.
table = pa.table({"id": pa.array([None, 1, 2, 2, 3, 4], type=pa.int32())})
ds = lance.write_dataset(table, path, max_rows_per_file=3)
index_id = str(uuid4())
for part in (0, 1):
    ds.create_scalar_index(
        "id",
        IndexConfig("btree", {"range_id": part, "zone_size": 2}),
        name="id_idx",
        fragment_ids=[part],
        index_uuid=index_id,
    )

ds.merge_index_metadata(index_id, "BTREE")
index = Index(
    uuid=index_id,
    name="id_idx",
    fields=[0],
    dataset_version=ds.version,
    fragment_ids={0, 1},
    index_version=0,
)
ds = lance.LanceDataset.commit(
    ds.uri,
    lance.LanceOperation.CreateIndex(new_indices=[index], removed_indices=[]),
    read_version=ds.version,
)
assert ds.to_table(filter="id = 2")["id"].to_pylist() == [2, 2]
