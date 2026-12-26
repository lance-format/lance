# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

from enum import Enum
from typing import Annotated, List, Optional

import pyarrow as pa
import pytest

BaseModel = pytest.importorskip("pydantic").BaseModel
Field = pytest.importorskip("pydantic").Field

from lance.pydantic import (  # noqa: E402
    MultiVector,
    Vector,
    _pydantic_table_with_schema,
    is_nullable,
    pydantic_to_schema,
)


def test_scalar_and_optional_and_list_unchanged():
    class Simple(BaseModel):
        name: str
        score: float
        tag: Optional[str] = None
        values: List[int]

    schema = pydantic_to_schema(Simple)
    assert schema == pa.schema(
        [
            pa.field("name", pa.utf8(), False),
            pa.field("score", pa.float64(), False),
            pa.field("tag", pa.utf8(), True),
            pa.field("values", pa.list_(pa.int64()), False),
        ]
    )


@pytest.mark.parametrize("annotation", [tuple[int, float], tuple[float, int]])
def test_mixed_tuple_schema_raises(annotation):
    class Prediction(BaseModel):
        result: annotation

    with pytest.raises(TypeError, match="same type"):
        pydantic_to_schema(Prediction)


def test_homogeneous_tuple_schema():
    class Measurements(BaseModel):
        pair: tuple[int, int]
        samples: tuple[float, ...]

    assert pydantic_to_schema(Measurements).types == [
        pa.list_(pa.int64()),
        pa.list_(pa.float64()),
    ]


def test_nested_model_becomes_struct():
    class Address(BaseModel):
        city: str
        zip_code: str

    class Person(BaseModel):
        name: str
        address: Address

    schema = pydantic_to_schema(Person)
    address_type = pa.struct(
        [
            pa.field("city", pa.utf8(), False),
            pa.field("zip_code", pa.utf8(), False),
        ]
    )
    assert schema == pa.schema(
        [
            pa.field("name", pa.utf8(), False),
            pa.field("address", address_type, False),
        ]
    )


def test_string_enum_is_dictionary_encoded():
    class Color(str, Enum):
        RED = "red"
        GREEN = "green"

    class Item(BaseModel):
        color: Color

    schema = pydantic_to_schema(Item)
    assert schema.field("color").type == pa.dictionary(pa.int32(), pa.utf8())


def test_int_enum_uses_native_type():
    class Priority(int, Enum):
        LOW = 0
        HIGH = 1

    class Task(BaseModel):
        priority: Priority

    schema = pydantic_to_schema(Task)
    assert schema.field("priority").type == pa.int64()


def test_vector_field():
    class Doc(BaseModel):
        id: int
        embedding: Vector(8)

    schema = pydantic_to_schema(Doc)
    assert schema.field("embedding").type == pa.list_(pa.float32(), 8)
    assert schema.field("embedding").nullable is True


def test_vector_field_not_nullable():
    class Doc(BaseModel):
        id: int
        embedding: Vector(8, nullable=False)

    schema = pydantic_to_schema(Doc)
    assert schema.field("embedding").nullable is False


def test_multi_vector_field():
    class Doc(BaseModel):
        id: int
        embeddings: MultiVector(4)

    schema = pydantic_to_schema(Doc)
    assert schema.field("embeddings").type == pa.list_(pa.list_(pa.float32(), 4))


def test_tz_aware_datetime_field():
    from datetime import datetime

    class Event(BaseModel):
        occurred_at: datetime = Field(json_schema_extra={"tz": "UTC"})

    schema = pydantic_to_schema(Event)
    assert schema.field("occurred_at").type == pa.timestamp("us", tz="UTC")


def test_naive_datetime_field():
    from datetime import datetime

    class Event(BaseModel):
        occurred_at: datetime

    schema = pydantic_to_schema(Event)
    assert schema.field("occurred_at").type == pa.timestamp("us", tz=None)


def test_defaulted_non_optional_field_is_not_nullable():
    """A plain default value (without Optional) should not make a field
    nullable -- this matches lancedb's behavior, tightened from lance's
    previous default-implies-nullable inference."""

    class Counter(BaseModel):
        count: int = 0

    schema = pydantic_to_schema(Counter)
    assert schema.field("count").nullable is False

    field_info = Counter.model_fields["count"]
    assert is_nullable(field_info) is False


def test_optional_field_is_nullable():
    class Counter(BaseModel):
        count: Optional[int] = None

    schema = pydantic_to_schema(Counter)
    assert schema.field("count").nullable is True


def test_constrained_type_in_optional_and_list():
    pydantic = pytest.importorskip("pydantic")
    PositiveInt = pydantic.PositiveInt

    class Constrained(BaseModel):
        plain: PositiveInt
        maybe: Optional[PositiveInt] = None
        many: List[PositiveInt]
        many_maybe: List[Optional[PositiveInt]]
        strict: Optional[pydantic.conint(gt=0, strict=True)] = None
        from_field: List[Annotated[int, Field(gt=0)]]
        text: Optional[Annotated[str, pydantic.StringConstraints(max_length=3)]] = None

    schema = pydantic_to_schema(Constrained)
    assert schema == pa.schema(
        [
            pa.field("plain", pa.int64(), False),
            pa.field("maybe", pa.int64(), True),
            pa.field("many", pa.list_(pa.int64()), False),
            pa.field("many_maybe", pa.list_(pa.field("item", pa.int64(), True)), False),
            pa.field("strict", pa.int64(), True),
            pa.field("from_field", pa.list_(pa.int64()), False),
            pa.field("text", pa.utf8(), True),
        ]
    )

    row = Constrained(
        plain=1, maybe=2, many=[3], many_maybe=[4, None], strict=5, from_field=[6]
    ).model_dump()
    assert pa.Table.from_pylist([row], schema=schema).to_pylist() == [row]


def test_nested_type_with_other_metadata_is_rejected():
    pydantic = pytest.importorskip("pydantic")
    Cents = Annotated[
        int, pydantic.PlainSerializer(lambda v: v / 100, return_type=float)
    ]

    class MaybePrice(BaseModel):
        amount: Optional[Cents] = None

    class Prices(BaseModel):
        amounts: List[Cents]

    class Validated(BaseModel):
        amounts: List[Annotated[int, pydantic.BeforeValidator(int)]]

    # 175 is dumped as 1.75; an inferred int64 column would store it as 1.
    assert MaybePrice(amount=175).model_dump() == {"amount": 1.75}
    for model in (MaybePrice, Prices, Validated):
        with pytest.raises(TypeError, match="other than constraints"):
            pydantic_to_schema(model)


def test_constrained_type_with_decorator_serializer_is_rejected():
    pydantic = pytest.importorskip("pydantic")
    PositiveInt = pydantic.PositiveInt

    class FieldSerializer(BaseModel):
        amounts: List[PositiveInt]

        @pydantic.field_serializer("amounts")
        def dollars(self, values):
            return [v / 100 for v in values]

    class WildcardSerializer(BaseModel):
        amounts: List[PositiveInt]

        @pydantic.field_serializer("*")
        def dollars(self, values):
            return [v / 100 for v in values]

    class ModelSerializer(BaseModel):
        amount: Optional[PositiveInt] = None

        @pydantic.model_serializer
        def dollars(self):
            return {"amount": self.amount / 100}

    class Child(BaseModel):
        amount: Optional[PositiveInt] = None

    class ParentSerializer(BaseModel):
        child: Child

        @pydantic.field_serializer("child")
        def dollars(self, child):
            return {"amount": child.amount / 100}

    # [175] is dumped as [1.75]; an inferred list<int64> would store it as [1].
    assert FieldSerializer(amounts=[175]).model_dump() == {"amounts": [1.75]}
    for model in (FieldSerializer, WildcardSerializer, ModelSerializer):
        with pytest.raises(TypeError, match="custom serialization"):
            pydantic_to_schema(model)
    with pytest.raises(TypeError, match="custom serialization"):
        pydantic_to_schema(ParentSerializer)

    # The same holds when the caller supplies the schema.
    floats = pa.schema([pa.field("amounts", pa.list_(pa.float64()), False)])
    with pytest.raises(TypeError, match="custom serialization"):
        _pydantic_table_with_schema(
            FieldSerializer, [FieldSerializer(amounts=[175])], floats
        )
    ints = pydantic_to_schema(Child)
    table = _pydantic_table_with_schema(Child, [Child(amount=175)], ints)
    assert table.to_pylist() == [{"amount": 175}]

    # Any serializer on the model is enough, even one for another field. A
    # model converted afterwards is not affected.
    class Mixed(BaseModel):
        name: str
        amounts: List[PositiveInt]

        @pydantic.field_serializer("name")
        def upper(self, name):
            return name.upper()

    with pytest.raises(TypeError, match="custom serialization"):
        pydantic_to_schema(Mixed)
    assert pydantic_to_schema(Child).field("amount").type == pa.int64()


def test_constrained_type_with_serialization_on_field_path_is_rejected():
    pydantic = pytest.importorskip("pydantic")
    annotated_types = pytest.importorskip("annotated_types")
    PositiveInt = pydantic.PositiveInt
    to_dollars = pydantic.PlainSerializer(lambda v: v / 100, return_type=float)

    # Pydantic moves the metadata of an outer Annotated to the field itself.
    class OuterSerializer(BaseModel):
        amounts: Annotated[
            List[PositiveInt],
            pydantic.PlainSerializer(lambda values: [v / 100 for v in values]),
        ]

    class Child(BaseModel):
        amount: Optional[PositiveInt] = None

    class ParentOuterSerializer(BaseModel):
        child: Annotated[
            Child, pydantic.PlainSerializer(lambda c: {"amount": c.amount / 100})
        ]

    class SubclassFields(BaseModel):
        child: pydantic.SerializeAsAny[Child]

    class Computed(BaseModel):
        amount: Optional[PositiveInt] = None

        @pydantic.computed_field
        @property
        def dollars(self) -> float:
            return self.amount / 100

    assert OuterSerializer(amounts=[175]).model_dump() == {"amounts": [1.75]}
    for model in (OuterSerializer, ParentOuterSerializer, SubclassFields, Computed):
        with pytest.raises(TypeError, match="custom serialization"):
            pydantic_to_schema(model)
    floats = pa.schema([pa.field("amounts", pa.list_(pa.float64()), False)])
    with pytest.raises(TypeError, match="custom serialization"):
        _pydantic_table_with_schema(
            OuterSerializer, [OuterSerializer(amounts=[175])], floats
        )

    # A serializer can also hide inside metadata that looks like a constraint.
    class GtWithHook(annotated_types.Gt):
        def __get_pydantic_core_schema__(self, source, handler):
            return handler(Annotated[source, to_dollars])

    class Grouped(annotated_types.GroupedMetadata):
        def __iter__(self):
            yield to_dollars

    in_field_info = pydantic.fields.FieldInfo.from_annotation(
        Annotated[int, to_dollars]
    )
    for metadata in (GtWithHook(0), Grouped(), in_field_info):

        class Hidden(BaseModel):
            amount: Optional[Annotated[int, metadata]] = None

        assert Hidden(amount=175).model_dump() == {"amount": 1.75}
        with pytest.raises(TypeError, match="other than constraints"):
            pydantic_to_schema(Hidden)


@pytest.mark.filterwarnings("ignore:Pydantic serializer warnings")
def test_constrained_type_with_validator_decorator_is_rejected():
    pydantic = pytest.importorskip("pydantic")
    PositiveInt = pydantic.PositiveInt

    class FieldValidator(BaseModel):
        amounts: List[PositiveInt]

        @pydantic.field_validator("amounts", mode="after")
        @classmethod
        def dollars(cls, values):
            return [v / 100 for v in values]

    class OtherFieldValidator(BaseModel):
        name: str
        amounts: List[PositiveInt]

        @pydantic.field_validator("name")
        @classmethod
        def strip(cls, name):
            return name.strip()

    class ModelValidator(BaseModel):
        amount: Optional[PositiveInt] = None

        @pydantic.model_validator(mode="after")
        def dollars(self):
            return self

    class Child(BaseModel):
        amount: Optional[PositiveInt] = None

    class ParentValidator(BaseModel):
        child: Child

        @pydantic.field_validator("child")
        @classmethod
        def keep(cls, child):
            return child

    class PlainWithValidator(BaseModel):
        amounts: List[int]

        @pydantic.field_validator("amounts")
        @classmethod
        def keep(cls, values):
            return values

    # The validator stores floats, so [175] is dumped as [1.75]; an inferred
    # list<int64> would store it as [1].
    row = FieldValidator(amounts=[175])
    assert row.model_dump() == {"amounts": [1.75]}
    for model in (FieldValidator, OtherFieldValidator, ModelValidator, ParentValidator):
        with pytest.raises(TypeError, match="custom serialization or validators"):
            pydantic_to_schema(model)
    floats = pa.schema([pa.field("amounts", pa.list_(pa.float64()), False)])
    with pytest.raises(TypeError, match="custom serialization or validators"):
        _pydantic_table_with_schema(FieldValidator, [row], floats)

    # A model without a nested constrained type is converted as before.
    schema = pydantic_to_schema(PlainWithValidator)
    assert schema.field("amounts").type == pa.list_(pa.int64())


def test_constrained_non_scalar_type_is_rejected():
    pydantic = pytest.importorskip("pydantic")

    class Child(BaseModel):
        amount: int

        @pydantic.field_serializer("amount")
        def dollars(self, value):
            return value / 100

    class Plain(BaseModel):
        amount: int

    class Level(int, Enum):
        LOW = 1

    class ListOfSerialized(BaseModel):
        children: Optional[pydantic.conlist(Child, min_length=1)] = None

    class ListOfModels(BaseModel):
        children: Optional[pydantic.conlist(Plain, min_length=1)] = None

    class ListOfInts(BaseModel):
        amounts: Optional[pydantic.conlist(int, min_length=1)] = None

    class ConstrainedEnum(BaseModel):
        levels: List[Annotated[Level, Field(ge=1)]]

    # The child serializer dumps 175 as 1.75; an inferred int64 would store 1.
    row = ListOfSerialized(children=[Child(amount=175)])
    assert row.model_dump() == {"children": [{"amount": 1.75}]}
    for model in (ListOfSerialized, ListOfModels, ListOfInts, ConstrainedEnum):
        with pytest.raises(TypeError, match="other than a builtin scalar"):
            pydantic_to_schema(model)
    floats = pa.schema(
        [pa.field("children", pa.list_(pa.struct([("amount", pa.float64())])))]
    )
    with pytest.raises(TypeError, match="other than a builtin scalar"):
        _pydantic_table_with_schema(ListOfSerialized, [row], floats)


def test_v1_style_field_nullable_vector_overrides_allow_none():
    """Simulates a Pydantic v1 ModelField (no `.annotation` attribute; type
    is read off `.outer_type_`, nullability off `.allow_none`) to verify a
    nullable Vector/MultiVector annotation overrides `allow_none=False`
    under v1, matching the v2 behavior tested in test_vector_field above."""

    class FakeV1Field:
        def __init__(self, outer_type_, allow_none):
            self.outer_type_ = outer_type_
            self.allow_none = allow_none

    nullable_vector = Vector(8, nullable=True)
    assert is_nullable(FakeV1Field(nullable_vector, allow_none=False)) is True

    non_nullable_vector = Vector(8, nullable=False)
    assert is_nullable(FakeV1Field(non_nullable_vector, allow_none=False)) is False

    # Plain (non-Vector) types still fall back to `allow_none`.
    assert is_nullable(FakeV1Field(str, allow_none=True)) is True
    assert is_nullable(FakeV1Field(str, allow_none=False)) is False


def test_merge_insert_preserves_aliased_values_with_dataset_schema(tmp_path):
    import lance
    from pydantic import ConfigDict

    class Reading(BaseModel):
        model_config = ConfigDict(serialize_by_alias=True)
        id: int
        score: int | None = Field(serialization_alias="points")

    ds = lance.write_dataset([Reading(id=1, score=7)], tmp_path)
    ds.merge_insert(
        "id"
    ).when_matched_update_all().when_not_matched_insert_all().execute(
        [Reading(id=1, score=9), Reading(id=2, score=10)], schema=ds.schema
    )
    assert ds.to_table().sort_by("id").to_pydict() == {"id": [1, 2], "score": [9, 10]}


@pytest.mark.parametrize("custom_schema", [False, True])
def test_pydantic_explicit_schema_preserves_custom_key(tmp_path, custom_schema):
    from typing import Annotated

    import lance
    from pydantic import ConfigDict, PlainSerializer

    def encode(value, info):
        return value + 1000 if info.by_alias is False else value

    Key = Annotated[int, PlainSerializer(encode, return_type=int)]

    class CustomKey(BaseModel):
        id: int

        @classmethod
        def __get_pydantic_core_schema__(cls, source, handler):
            schema = handler(source)
            schema["schema"]["fields"]["id"]["schema"] = handler.generate_schema(Key)
            return schema

    class AnnotatedKey(BaseModel):
        id: Key

    class Reading(CustomKey if custom_schema else AnnotatedKey):
        model_config = ConfigDict(serialize_by_alias=True)
        score: int | None = Field(serialization_alias="points")

    ds = lance.write_dataset(
        [Reading(id=7, score=9)], tmp_path, schema=pydantic_to_schema(Reading)
    )
    assert ds.to_table()["id"].to_pylist() == [7]
