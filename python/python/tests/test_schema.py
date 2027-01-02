# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import pickle
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import lance
import pyarrow as pa
import pytest
from lance.schema import LanceSchema

if TYPE_CHECKING:
    from typing import assert_type

    from lance.lance.schema import LanceField

    def _check_field_lookup_types(schema: LanceSchema) -> None:
        """Static-only guard: both lookups return an optional field.

        ``LanceField`` exists only as a stub type -- ``lance.lance`` is a
        compiled extension that re-exports ``LanceSchema`` alone -- so these
        assertions cannot run, but ty checks them.
        """
        assert_type(schema.field("x"), Optional[LanceField])
        assert_type(schema.field_case_insensitive("x"), Optional[LanceField])


def test_lance_schema(tmp_path: Path):
    # Include nested fields to test the reconstruction of the schema
    data = pa.table(
        {
            "x": range(2),
            "s": [{"a": 1, "b": "hello"}, {"a": 2, "b": "world"}],
            "y": [[1.0, 2.0], [3.0, 4.0]],
        }
    )
    dataset = lance.write_dataset(data, tmp_path)

    schema = dataset.lance_schema

    assert repr(schema).startswith("Schema {")

    dumped = pickle.dumps(schema)
    loaded = pickle.loads(dumped)
    assert schema == loaded

    assert schema.to_pyarrow() == data.schema
    assert LanceSchema.from_pyarrow(data.schema) == schema

    fields = schema.fields()
    assert len(fields) == 3
    assert fields[0].name() == "x"
    assert fields[0].id() == 0
    assert fields[1].name() == "s"
    assert fields[1].id() == 1

    s_children = fields[1].children()
    assert len(s_children) == 2
    assert s_children[0].name() == "a"
    assert s_children[0].id() == 2
    assert s_children[1].name() == "b"
    assert s_children[1].id() == 3

    assert fields[2].name() == "y"
    assert fields[2].id() == 4

    l_children = fields[2].children()
    assert len(l_children) == 1
    assert l_children[0].name() == "item"
    assert l_children[0].id() == 5

    # Changing column name does not change the id
    dataset.alter_columns({"path": "s.a", "name": "new_name"})
    schema = dataset.lance_schema
    fields = schema.fields()
    s_fields = fields[1].children()
    assert s_fields[0].name() == "new_name"
    assert s_fields[0].id() == 2


def test_lance_schema_arrow_capsule():
    child = pa.field("ts", pa.int64(), nullable=False, metadata={b"unit": b"ms"})
    field = pa.field("event", pa.struct([child]), metadata={b"kind": b"log"})
    expected = pa.schema([field], metadata={b"source": b"events"})
    schema = LanceSchema.from_pyarrow(expected)

    # A consumer can request a second export while the first is still live.
    capsule = schema.__arrow_c_schema__()
    assert pa.schema(schema).equals(expected, check_metadata=True)
    del schema
    imported = pa.Schema._import_from_c_capsule(capsule)
    assert imported.equals(expected, check_metadata=True)


def test_lance_field_arrow_capsule():
    expected = pa.field("id", pa.int32(), nullable=False, metadata={b"key": b"1"})
    field = LanceSchema.from_pyarrow(pa.schema([expected])).fields()[0]
    # PyArrow 14 and 15 can import a field capsule but lack the pa.field shortcut.
    capsule = field.__arrow_c_schema__()
    if pa.__version__ and int(pa.__version__.split(".", 1)[0]) >= 16:
        assert pa.field(field).equals(expected, check_metadata=True)
    del field
    imported = pa.Field._import_from_c_capsule(capsule)
    assert imported.equals(expected, check_metadata=True)


def test_lance_schema_from_protos_rejects_missing_parent():
    # name (field 2): child; id (field 3): 7; parent_id (field 4): 42;
    # logical_type (field 5): int32.
    field_proto = b"\x12\x05child\x18\x07\x20\x2a\x2a\x05int32"

    with pytest.raises(
        ValueError,
        match="Field 'child' \\(id=7\\) references parent id 42",
    ):
        LanceSchema._from_protos("{}", field_proto)


def test_lance_schema_from_pyarrow_keeps_field_id_metadata():
    arrow_schema = pa.schema(
        [
            pa.field("x", pa.int32(), metadata={b"lance:field_id": b"42"}),
            pa.field("y", pa.int32()),
        ]
    )

    schema = LanceSchema.from_pyarrow(arrow_schema)

    assert [field.id() for field in schema.fields()] == [42, 43]


def test_create_through_lance_schema_keeps_supplied_field_ids(tmp_path: Path):
    def field(name, field_id):
        return pa.field(
            name, pa.int32(), metadata={b"lance:field_id": str(field_id).encode()}
        )

    schema = pa.schema([field("a", 1), field("b", 0)])
    table = pa.table({"a": [10, 20], "b": [100, 200]}, schema=schema)
    fragment = lance.fragment.LanceFragment.create(tmp_path, table)

    operation = lance.LanceOperation.Overwrite(
        LanceSchema.from_pyarrow(schema), [fragment]
    )
    dataset = lance.LanceDataset.commit(tmp_path, operation)

    assert dataset.to_table().to_pydict() == {"a": [10, 20], "b": [100, 200]}


def test_lance_schema_field_lookup(tmp_path: Path):
    dataset = lance.write_dataset(
        pa.table({"x": range(2), "s": [{"a": 1}, {"a": 2}]}), tmp_path
    )
    schema = dataset.lance_schema

    field = schema.field("x")
    assert field is not None
    assert field.name() == "x"

    # Dotted paths address nested fields; a miss returns None rather than
    # raising, which is what the Optional return type encodes.
    nested = schema.field("s.a")
    assert nested is not None
    assert nested.name() == "a"
    assert schema.field("does_not_exist") is None


def test_lance_schema_field_case_insensitive(tmp_path: Path):
    dataset = lance.write_dataset(pa.table({"MixedCase": range(2)}), tmp_path)
    schema = dataset.lance_schema

    exact = schema.field_case_insensitive("MixedCase")
    assert exact is not None
    assert exact.name() == "MixedCase"

    # Falls back to a case-insensitive match, preserving the original casing.
    relaxed = schema.field_case_insensitive("mixedcase")
    assert relaxed is not None
    assert relaxed.name() == "MixedCase"

    assert schema.field_case_insensitive("does_not_exist") is None
