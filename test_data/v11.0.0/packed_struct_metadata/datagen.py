# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Generate structs that v11 stored unpacked despite truthy packed metadata."""

import shutil
from pathlib import Path

import lance
import pyarrow as pa

assert lance.__version__ == "11.0.0"

children = [pa.field("a", pa.int32()), pa.field("b", pa.int32())]
ordinary = pa.field("s", pa.struct(children), metadata={"packed": "1"})
schema = pa.schema(
    [
        ordinary,
        pa.field(
            "alias", pa.struct(children), metadata={"lance-encoding:packed": "yes"}
        ),
        pa.field("canonical", pa.struct(children), metadata={"packed": "true"}),
        pa.field("nested", pa.struct([ordinary])),
        pa.field("items", pa.list_(ordinary)),
        pa.field("id", pa.int32()),
    ]
)
rows = []
for i in range(4):
    value = {"a": 11 + i * 12, "b": 97 - i * 14}
    rows.append(
        {
            "s": None if i == 1 else value,
            "alias": None if i == 2 else value,
            "canonical": value,
            "nested": None if i == 1 else {"s": None if i == 2 else value},
            "items": None if i == 1 else ([] if i == 2 else [value, None]),
            "id": i,
        }
    )
table = pa.Table.from_pylist(rows, schema=schema)
with pa.ipc.new_file(Path(__file__).parent / "expected.arrow", schema) as writer:
    writer.write_table(table)
for version in ("2.1", "2.2"):
    path = Path(__file__).parent / f"v{version}.lance"
    shutil.rmtree(path, ignore_errors=True)
    dataset = lance.write_dataset(
        table, path, data_storage_version=version, max_rows_per_file=2
    )
    assert len(dataset.get_fragments()) == 2
    assert dataset.to_table().equals(table)
