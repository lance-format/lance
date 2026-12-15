# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Generate using uv run --no-project --with pylance==15.0.0 datagen.py."""

from pathlib import Path

import lance
import pyarrow as pa
from lance.file import LanceFileWriter
from lance.fragment import DataFile

assert lance.__version__ == "15.0.0", lance.__version__


def batch(values, field_ids=None):
    ids = field_ids if field_ids is not None else [None] * 3

    def field_id(id_):
        return {} if id_ is None else {"lance:field_id": str(id_)}

    children = [
        pa.field(name, pa.int32(), nullable=False, metadata=field_id(id_))
        for name, id_ in zip(("a", "b"), ids[1:])
    ]
    parent = pa.field(
        "s",
        pa.struct(children),
        nullable=False,
        metadata={"packed": "true", **field_id(ids[0])},
    )
    columns = [
        pa.array(values, type=pa.int32()),
        pa.array([value * 10 for value in values], type=pa.int32()),
    ]
    return pa.record_batch(
        [pa.StructArray.from_arrays(columns, fields=children)],
        schema=pa.schema([parent]),
    )


for name, ids in (("colliding", [0, 2, 1]), ("independent", [10, 11, 12])):
    path = Path(__file__).resolve().parent / name
    ds = lance.write_dataset(
        batch([1, 2, 3, 4]), path, max_rows_per_file=2, data_storage_version="2.2"
    )
    replacements = []
    for index, fragment in enumerate(ds.get_fragments()):
        filename = f"replacement-{index}.lance"
        data = batch([index * 2 + 5, index * 2 + 6], ids)
        with LanceFileWriter(
            str(path / "data" / filename), schema=data.schema, version="2.2"
        ) as writer:
            writer.write_batch(data)
        replacements.append(
            lance.LanceOperation.DataReplacementGroup(
                fragment.fragment_id, DataFile.create(ds, filename)
            )
        )

    ds = lance.LanceDataset.commit(
        ds, lance.LanceOperation.DataReplacement(replacements), read_version=1
    )
    assert ds.version == 2
    ds.drop_columns(["s.a"])
    ds.alter_columns({"path": "s.b", "name": "a"})
    assert ds.version == 4
