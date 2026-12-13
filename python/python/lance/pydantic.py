# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors
#
# Pydantic-to-Arrow conversion, ported from
# https://github.com/lancedb/lancedb/blob/f8dc2f78ee3219084d457a647e230b23e2f391b0/python/python/lancedb/pydantic.py
#
# Embedding-function-specific code (LanceModel, parse_embedding_functions,
# EmbeddingFunctionRegistry) is intentionally excluded -- lance has no concept
# of embedding functions, that stays in lancedb. Version detection uses
# hasattr checks against the field/model objects instead of branching on
# pydantic's version number, since pydantic is an optional dependency here.

"""Pydantic (v1 / v2) to Arrow schema conversion"""

from __future__ import annotations

import inspect
import sys
import types
from abc import ABC, abstractmethod
from datetime import date, datetime
from enum import Enum
from functools import partial
from typing import (
    Annotated,
    Any,
    Callable,
    Dict,
    Generator,
    List,
    Literal,
    Type,
    Union,
    _GenericAlias,
    get_args,
    get_origin,
)

import pyarrow as pa
import pyarrow.compute as pc
import pydantic

from .dependencies import _check_for_numpy, _dump_model, _enum_values
from .dependencies import numpy as np

_PYDANTIC_V2 = hasattr(pydantic, "GetCoreSchemaHandler")

try:
    from pydantic_core import CoreSchema, core_schema
except ImportError:
    if _PYDANTIC_V2:
        raise


class FixedSizeListMixin(ABC):
    @staticmethod
    @abstractmethod
    def dim() -> int:
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def value_arrow_type() -> pa.DataType:
        raise NotImplementedError


def Vector(
    dim: int, value_type: pa.DataType = pa.float32(), nullable: bool = True
) -> Type[FixedSizeListMixin]:
    """Pydantic type for a fixed-size-list embedding vector column.

    Examples
    --------
    >>> import pydantic
    >>> from lance.pydantic import Vector
    ...
    >>> class MyModel(pydantic.BaseModel):
    ...     id: int
    ...     embedding: Vector(768)
    """

    class FixedSizeList(list, FixedSizeListMixin):
        def __repr__(self):
            return f"FixedSizeList(dim={dim})"

        @staticmethod
        def nullable() -> bool:
            return nullable

        @staticmethod
        def dim() -> int:
            return dim

        @staticmethod
        def value_arrow_type() -> pa.DataType:
            return value_type

        @classmethod
        def __get_pydantic_core_schema__(
            cls, _source_type: Any, _handler: pydantic.GetCoreSchemaHandler
        ) -> CoreSchema:
            return core_schema.no_info_after_validator_function(
                cls,
                core_schema.list_schema(
                    min_length=dim,
                    max_length=dim,
                    items_schema=core_schema.float_schema(),
                ),
            )

        @classmethod
        def __get_validators__(cls) -> Generator[Callable, None, None]:
            yield cls.validate

        # For pydantic v1
        @classmethod
        def validate(cls, v):
            ok = isinstance(v, (list, range)) or (
                _check_for_numpy(v) and isinstance(v, np.ndarray)
            )
            if not ok or len(v) != dim:
                raise TypeError("A list of numbers or numpy.ndarray is needed")
            return cls(v)

        if not _PYDANTIC_V2:

            @classmethod
            def __modify_schema__(cls, field_schema: Dict[str, Any]):
                field_schema["items"] = {"type": "number"}
                field_schema["maxItems"] = dim
                field_schema["minItems"] = dim

    return FixedSizeList


def MultiVector(
    dim: int, value_type: pa.DataType = pa.float32(), nullable: bool = True
) -> Type[FixedSizeListMixin]:
    """Pydantic type for a list of fixed-size-list embedding vectors.

    Useful for models that produce multiple embeddings per input (e.g.
    ColPali-style multi-vector embeddings).

    Examples
    --------
    >>> import pydantic
    >>> from lance.pydantic import MultiVector
    ...
    >>> class MyModel(pydantic.BaseModel):
    ...     id: int
    ...     embeddings: MultiVector(128)
    """

    class MultiVectorList(list, FixedSizeListMixin):
        def __repr__(self):
            return f"MultiVector(dim={dim})"

        @staticmethod
        def nullable() -> bool:
            return nullable

        @staticmethod
        def dim() -> int:
            return dim

        @staticmethod
        def value_arrow_type() -> pa.DataType:
            return value_type

        @staticmethod
        def is_multi_vector() -> bool:
            return True

        @classmethod
        def __get_pydantic_core_schema__(
            cls, _source_type: Any, _handler: pydantic.GetCoreSchemaHandler
        ) -> CoreSchema:
            return core_schema.no_info_after_validator_function(
                cls,
                core_schema.list_schema(
                    items_schema=core_schema.list_schema(
                        min_length=dim,
                        max_length=dim,
                        items_schema=core_schema.float_schema(),
                    ),
                ),
            )

        @classmethod
        def __get_validators__(cls) -> Generator[Callable, None, None]:
            yield cls.validate

        # For pydantic v1
        @classmethod
        def validate(cls, v):
            if not isinstance(v, (list, range)):
                raise TypeError("A list of vectors is needed")
            for vec in v:
                ok = isinstance(vec, (list, range)) or (
                    _check_for_numpy(vec) and isinstance(vec, np.ndarray)
                )
                if not ok or len(vec) != dim:
                    raise TypeError(f"Each vector must be a list of {dim} numbers")
            return cls(v)

        if not _PYDANTIC_V2:

            @classmethod
            def __modify_schema__(cls, field_schema: Dict[str, Any]):
                field_schema["items"] = {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": dim,
                    "maxItems": dim,
                }

    return MultiVectorList


def _field_annotation(field: Any) -> Any:
    """Get the type annotation off a pydantic v1 ModelField or v2 FieldInfo."""
    if hasattr(field, "annotation"):
        # Pydantic v2 FieldInfo
        return field.annotation
    # Pydantic v1 ModelField -- Optional-ness is tracked via `allow_none`,
    # not folded into `outer_type_`.
    return field.outer_type_


def get_extras(field: Any, key: str) -> Any:
    """Get extra metadata (from `json_schema_extra`) off a pydantic field."""
    if hasattr(field, "json_schema_extra"):
        # Pydantic v2 FieldInfo
        return (field.json_schema_extra or {}).get(key)
    # Pydantic v1 ModelField
    return (field.field_info.extra or {}).get("json_schema_extra", {}).get(key)


def _py_type_to_arrow_type(py_type: Type[Any], field: Any, target=None) -> pa.DataType:
    """Convert a field with native Python type to Arrow data type.

    Raises
    ------
    TypeError
        If the type is not supported.
    """
    if py_type is int:
        return pa.int64()
    elif py_type is float:
        return pa.float64()
    elif py_type is str:
        return pa.utf8()
    elif py_type is bool:
        return pa.bool_()
    elif py_type is bytes:
        return pa.binary()
    elif py_type is date:
        return pa.date32()
    elif py_type is datetime:
        tz = get_extras(field, "tz")
        return pa.timestamp("us", tz=tz)
    elif getattr(py_type, "__origin__", None) in (list, tuple):
        args = getattr(py_type, "__args__", None)
        if not args:
            raise TypeError(
                "Converting Pydantic type to Arrow Type: unsupported type "
                f"{py_type}. Specify the element type, e.g. List[int] instead "
                "of a bare List."
            )
        if args[1:] == (Ellipsis,):
            args = args[:-1]
        list_item = target.value_type if _is_arrow_list(target) else None
        fields = []
        inferred_all = True
        for i, element in enumerate(args):
            name = f"item_{i}"
            child_target = list_item
            if isinstance(target, pa.StructType) and i < len(target):
                index = target.get_field_index(name)
                child_target = target[index if index >= 0 else i].type
            try:
                child = _pydantic_element_field(name, element, field, child_target)
            except TypeError:
                if i == 0 or list_item is None:
                    raise
                # Earlier writers used the first tuple annotation for the whole list.
                child = fields[0].with_name(name)
                inferred_all = False
            fields.append(child)
        if inferred_all and all(f.type == fields[0].type for f in fields[1:]):
            return pa.list_(fields[0].type)
        return pa.struct(fields)
    raise TypeError(
        f"Converting Pydantic type to Arrow Type: unsupported type {py_type}."
    )


def _model_fields(model):
    return model.model_fields if hasattr(model, "model_fields") else model.__fields__


def _is_arrow_list(dtype):
    return isinstance(dtype, (pa.ListType, pa.LargeListType, pa.FixedSizeListType))


def _pydantic_model_to_fields(
    model: Type[pydantic.BaseModel], target=None
) -> List[pa.Field]:
    targets = _field_types(target)
    fields = []
    for name, field in _model_fields(model).items():
        annotation = _element_annotation(_field_annotation(field))
        dtype = _pydantic_type_to_arrow_type(annotation, field, targets.get(name))
        fields.append(pa.field(name, dtype, is_nullable(field)))
    return fields


def _arrow_array(values, dtype, *, safe=False):
    if safe and isinstance(dtype, pa.StructType):
        return _struct_array(values, dtype, {}, safe=True)
    if (
        safe
        and _is_arrow_list(dtype)
        and (
            pa.types.is_integer(dtype.value_type)
            or pa.types.is_nested(dtype.value_type)
        )
    ):
        return _list_array(
            values, partial(_arrow_array, dtype=dtype.value_type, safe=True), dtype
        )
    values = [_enum_values(value) for value in values]
    if safe and pa.types.is_integer(dtype):
        for i, value in enumerate(values):
            if isinstance(value, pa.Scalar):
                values[i] = _checked_cast(value, dtype)
            elif value is not None and not isinstance(value, int):
                integer = pa.scalar(value, type=dtype).as_py()
                if integer != value:
                    raise pa.ArrowInvalid(
                        f"{value!r} would be truncated converting to {dtype}"
                    )
                values[i] = integer
    return pa.array(values, type=dtype)


def _list_array(values, convert, dtype=None):
    offsets, items = [], []
    for value in values:
        offsets.append(None if value is None else len(items))
        if value is not None:
            items.extend(value)
    offsets.append(len(items))
    children = convert(items)
    array = pa.ListArray.from_arrays(offsets, children)
    return (
        array.cast(dtype)
        if dtype is not None
        and array.type != dtype
        and children.type == dtype.value_type
        else array
    )


def _struct_array(
    records, fields, readers, *, positional=None, renames=None, strict=False, safe=False
):
    dtype = pa.struct(fields)
    names = [f.name for f in (positional if positional is not None else fields)]
    records = [_struct_record(v, dtype, names, renames, strict) for v in records]
    arrays, result = [], []
    for field in fields:
        name, binary_name = field.name, field.name.encode()
        values = [
            row.get(name, row.get(binary_name)) if row is not None else None
            for row in records
        ]
        array = (
            readers[name](values)
            if name in readers
            else _arrow_array(values, field.type, safe=safe)
        )
        field = field.with_type(array.type)
        arrays.append(array)
        result.append(field)
    if None in records:
        # Arrow casts require valid non-nullable children even behind a null parent.
        rows = (
            None if row is None else tuple(a[i] for a in arrays)
            for i, row in enumerate(records)
        )
        return pa.array(rows, type=pa.struct(result))
    return pa.StructArray.from_arrays(arrays, fields=result)


def _in_integer_range(value, dtype):
    signed = pa.types.is_signed_integer(dtype)
    limit = 2.0 ** (dtype.bit_width - int(signed))
    return pc.and_(
        pc.greater_equal(value, -limit if signed else 0.0), pc.less(value, limit)
    )


def _check_integer_ranges(value, dtype):
    if value.type == dtype:
        return
    if _is_arrow_list(value.type) and _is_arrow_list(dtype):
        _check_integer_ranges(value.flatten(), dtype.value_type)
    elif isinstance(value.type, pa.StructType) and isinstance(dtype, pa.StructType):
        for field in dtype:
            if value.type.get_field_index(field.name) >= 0:
                _check_integer_ranges(value.field(field.name), field.type)
    elif pa.types.is_floating(value.type) and pa.types.is_integer(dtype):
        # INT64_MAX rounds up to 2**63 as a double, even in Arrow's safe cast.
        if pc.any(pc.invert(_in_integer_range(value, dtype))).as_py():
            raise pa.ArrowInvalid(f"{value} is out of range for {dtype}")


def _checked_cast(value, dtype):
    _check_integer_ranges(value, dtype)
    return value.cast(dtype)


def _cast_serialized(values, source, target, first):
    value = pa.array(values)
    # Numeric offsets count units of the source list, e.g. days for date32.
    temporal = first if first is not None and pa.types.is_temporal(first) else target
    if pa.types.is_temporal(temporal) and (
        pa.types.is_integer(value.type) or pa.types.is_floating(value.type)
    ):
        integer = pa.int32() if temporal.bit_width == 32 else pa.int64()
        value = _checked_cast(value, integer).cast(temporal)
    elif (
        first is not None
        and pa.types.is_temporal(first)
        and pa.types.is_temporal(value.type)
        and value.type != first
        and pa.types.is_integer(target)
    ):
        offset = value.cast(first)
        if not offset.cast(value.type).equals(value):
            raise pa.ArrowInvalid(f"{value} would be truncated converting to {first}")
        value = offset
    elif (
        first is not None
        and pa.types.is_float64(first)
        and (pa.types.is_integer(value.type) or pa.types.is_boolean(value.type))
    ):
        try:
            value = value.cast(first)
        except pa.ArrowInvalid:
            if len(value) > 1:
                raise
    # Keep the model's vector precision and timezone when casting to the requested type.
    if (
        source is not None
        and value.type != source
        and (
            (pa.types.is_floating(value.type) and pa.types.is_floating(source))
            or (pa.types.is_timestamp(value.type) and pa.types.is_timestamp(source))
        )
    ):
        value = value.cast(source)
    if first is not None and (
        pa.types.is_string(target) or pa.types.is_large_string(target)
    ):
        # Keep the old list's spelling when its element type can hold the exact value.
        if pa.types.is_floating(value.type) and pa.types.is_integer(first):
            legacy = value.cast(first, safe=False)
            exact = pc.and_(
                _in_integer_range(value, first),
                pc.equal(legacy.cast(value.type, safe=False), value),
            )
            return pc.if_else(exact, legacy.cast(target), value.cast(target))
        if pa.types.is_timestamp(value.type) and pa.types.is_date(first):
            local = pa.array(
                [
                    v.replace(tzinfo=None) if isinstance(v, datetime) else v
                    for v in values
                ],
                type=pa.timestamp(value.type.unit),
            )
            legacy = local.cast(first)
            exact = pc.equal(legacy.cast(local.type), local)
            return pc.if_else(exact, legacy.cast(target), value.cast(target))
    if pa.types.is_dictionary(target):
        value = _checked_cast(value, target.value_type).dictionary_encode()
    return value if value.type == target else _checked_cast(value, target)


def _cast_items(values, source, target, first):
    if _is_arrow_list(target):
        convert = partial(
            _cast_items,
            source=getattr(source, "value_type", None),
            target=target.value_type,
            first=getattr(first, "value_type", None),
        )
        return _list_array(values, convert).cast(target)
    if pa.types.is_struct(target):
        positional = first if isinstance(first, pa.StructType) else source
        source_fields, first_fields = _field_types(source), _field_types(first)

        readers = {
            f.name: partial(
                _cast_items,
                source=source_fields.get(f.name),
                target=f.type,
                first=first_fields.get(f.name),
            )
            for f in target
        }
        if not isinstance(positional, pa.StructType):
            positional = target
        return _struct_array(values, target, readers, positional=positional)
    values = [_enum_values(v) for v in values]
    try:
        return _cast_serialized(values, source, target, first)
    except (pa.ArrowInvalid, pa.ArrowTypeError, OverflowError):
        if len(values) < 2:
            raise
        # A serializer may produce values with no common lossless Arrow type.
        return pa.concat_arrays(
            [_cast_serialized([v], source, target, first) for v in values]
        )


def _struct_record(value, dtype, names, renames, strict):
    if value is None:
        return None
    if not isinstance(value, dict):
        if (
            not strict
            and isinstance(value, list)
            and (not value or isinstance(value[0], tuple))
        ):
            try:
                return dict(value)
            except (ValueError, TypeError):
                pass
        if (
            not strict
            and isinstance(value, tuple)
            and value
            and isinstance(value[0], tuple)
        ):
            # Nested positional tuples can also look like Arrow's named pairs.
            try:
                return pa.scalar(value, type=dtype).as_py()
            except (pa.ArrowInvalid, pa.ArrowTypeError):
                try:
                    return pa.scalar(list(value), type=dtype).as_py()
                except (pa.ArrowInvalid, pa.ArrowTypeError):
                    pass
        return dict(zip(names, value, strict=True))
    if not strict:
        return value
    record = {}
    for key, item in value.items():
        name = key.decode() if isinstance(key, bytes) else key
        name = renames.get(name, name)
        if name not in names:
            raise ValueError(f"Unexpected field {key!r} for tuple type {dtype}")
        if name in record:
            raise ValueError(f"Duplicate field {name!r} for tuple type {dtype}")
        record[name] = item
    return record


def _list_from_tuples(values, sources, target, converters=None):
    # Combining positions before the cast can round large integers to doubles.
    columns, offsets, indices = [], [], []
    for row in values:
        offsets.append(None if row is None else len(indices))
        if row is not None:
            for i, item in enumerate(row):
                if i == len(columns):
                    columns.append([])
                columns[i].append(item)
                indices.append(i)
    offsets.append(len(indices))
    arrays, starts, count = [], [], 0
    for i, items in enumerate(columns):
        source = sources[i] if i < len(sources) else None
        convert = converters.get(i) if converters else None
        if convert is None:
            convert = partial(
                _cast_items, source=source, target=target.value_type, first=sources[0]
            )
        array = convert(items)
        if array.type != target.value_type:
            array = array.cast(target.value_type)
        arrays.append(array)
        starts.append(count)
        count += len(items)
    for j, position in enumerate(indices):
        indices[j] = starts[position]
        starts[position] += 1
    flat = (
        pa.concat_arrays(arrays).take(pa.array(indices, type=pa.int64()))
        if arrays
        else pa.array([], type=target.value_type)
    )
    return pa.ListArray.from_arrays(offsets, flat).cast(target)


def _field_types(fields):
    if isinstance(fields, (pa.Schema, pa.StructType)):
        return {f.name: f.type for f in fields}
    return {}


def _field_readers(annotations, schema, target, explicit):
    targets = _field_types(target)
    readers = {}
    for field in schema:
        reader = _tuple_reader(
            annotations.get(field.name), field.type, targets.get(field.name), explicit
        )
        if reader:
            readers[field.name] = reader
    return readers


def _model_readers(model, schema, target, explicit):
    fields = _model_fields(model)
    if explicit and getattr(model, "model_config", {}).get("serialize_by_alias"):
        fields = {
            getattr(f, "serialization_alias", None) or name: f
            for name, f in fields.items()
        }
    annotations = {name: _field_annotation(field) for name, field in fields.items()}
    return _field_readers(annotations, schema, target, explicit)


def _tuple_reader(annotation, dtype, target, explicit):
    annotation = _element_annotation(annotation)
    if (
        isinstance(dtype, pa.StructType)
        and isinstance(annotation, type)
        and issubclass(annotation, pydantic.BaseModel)
    ):
        readers = _model_readers(annotation, dtype, target, explicit)
        return (
            partial(_struct_array, fields=dtype, readers=readers) if readers else None
        )
    origin, args = get_origin(annotation), get_args(annotation)
    if origin not in (list, tuple) or not args:
        return None
    if origin is tuple and args[-1] is not Ellipsis and any(t != args[0] for t in args):
        if isinstance(dtype, pa.StructType) or _is_arrow_list(dtype):
            return partial(
                _read_tuple, args=args, dtype=dtype, target=target, explicit=explicit
            )
    elif _is_arrow_list(dtype):
        child = _tuple_reader(
            args[0], dtype.value_type, getattr(target, "value_type", None), explicit
        )
        if child:
            return partial(_list_array, convert=child, dtype=dtype)
    return None


def _read_tuple(values, args, dtype, target, explicit):
    if explicit:
        nested = any(get_origin(_element_annotation(t)) is tuple for t in args)
        if (
            not nested
            or not isinstance(dtype, pa.StructType)
            or all(not pa.types.is_nested(f.type) for f in dtype)
        ):
            try:
                return _arrow_array(values, dtype)
            except (pa.ArrowInvalid, pa.ArrowTypeError, OverflowError):
                pass
    dest = target if target is not None and _is_arrow_list(target) else dtype
    if _is_arrow_list(dest):
        sources = (
            [f.type for f in dtype]
            if isinstance(dtype, pa.StructType)
            else [dtype.value_type] * len(args)
        )
        readers = {}
        if _is_arrow_list(dtype) or _is_arrow_list(dest.value_type):
            for i, (arg, source) in enumerate(zip(args, sources)):
                reader = _tuple_reader(arg, source, dest.value_type, explicit)
                if reader:
                    readers[i] = reader
        if _is_arrow_list(dtype) and not readers:
            try:
                return _arrow_array(values, dtype, safe=not explicit)
            except (pa.ArrowInvalid, pa.ArrowTypeError):
                pass
        return _list_from_tuples(values, sources, dest, readers)

    fields, renames = list(dtype), {}
    if isinstance(target, pa.StructType) and len(target) == len(dtype):
        if all(target.get_field_index(f.name) in (-1, i) for i, f in enumerate(dtype)):
            renames = {f.name: dest.name for f, dest in zip(dtype, target)}
            fields = [f.with_name(renames[f.name]) for f in dtype]
    annotations = {f.name: arg for f, arg in zip(fields, args)}
    readers = _field_readers(annotations, fields, target, explicit)
    return _struct_array(
        values, fields, readers, strict=not explicit, safe=not explicit, renames=renames
    )


def _pydantic_to_batch(model, rows, schema=None, *, cast_to=None) -> pa.RecordBatch:
    """Read against the supplied schema, or infer one before casting to cast_to."""
    explicit = schema is not None
    if not explicit:
        schema = pa.schema(_pydantic_model_to_fields(model, cast_to))
    readers = _model_readers(model, schema, cast_to, explicit)
    records = (_dump_model(row, use_field_names=not explicit) for row in rows)
    if not readers:
        return pa.RecordBatch.from_pylist(
            [_enum_values(row) for row in records], schema=schema
        )
    struct = _struct_array(records, schema, readers)
    if cast_to is not None:
        for field in cast_to:
            if field.name in readers:
                _check_integer_ranges(struct.field(field.name), field.type)
    return pa.RecordBatch.from_struct_array(struct).replace_schema_metadata(
        schema.metadata
    )


def _pydantic_type_to_arrow_type(tp: Any, field: Any, target=None) -> pa.DataType:
    def _safe_issubclass(candidate: Any, base: type) -> bool:
        try:
            return issubclass(candidate, base)
        except TypeError:
            return False

    if inspect.isclass(tp):
        if _safe_issubclass(tp, pydantic.BaseModel):
            # Struct
            fields = _pydantic_model_to_fields(tp, target)
            return pa.struct(fields)
        if _safe_issubclass(tp, FixedSizeListMixin):
            if getattr(tp, "is_multi_vector", lambda: False)():
                return pa.list_(pa.list_(tp.value_arrow_type(), tp.dim()))
            # For regular Vector
            return pa.list_(tp.value_arrow_type(), tp.dim())
        if _safe_issubclass(tp, Enum):
            # Map Enum to the Arrow type of its value.
            # For string-valued enums, use dictionary encoding for efficiency.
            # For integer enums, use the native type.
            # Fall back to utf8 for mixed-type or empty enums.
            value_types = {type(m.value) for m in tp}
            if len(value_types) == 1:
                value_type = value_types.pop()
                if value_type is str:
                    # Use dictionary encoding for string enums
                    return pa.dictionary(pa.int32(), pa.utf8())
                return _py_type_to_arrow_type(value_type, field)
            return pa.utf8()
    return _py_type_to_arrow_type(tp, field, target)


def _pydantic_element_field(
    name: str, element: Any, field: Any, target=None
) -> pa.Field:
    nullable = _unwrap_optional_annotation(element) is not None
    element = _element_annotation(element)
    if get_origin(element) is Literal:
        values = get_args(element)
        nullable |= None in values
        value_types = {type(value) for value in values if value is not None}
        if not value_types:
            element = type(None)
        elif len(value_types) == 1:
            element = value_types.pop()
    if element is None or element is type(None):
        return pa.field(name, pa.null())
    if isinstance(element, type) and not issubclass(element, Enum):
        # Pydantic v1 represents constrained scalars such as PositiveInt as subclasses.
        for base in element.__mro__:
            if base in (bool, int, float, str, bytes, date, datetime):
                element = base
                break
    return pa.field(
        name, _pydantic_type_to_arrow_type(element, field, target), nullable
    )


def _element_annotation(annotation: Any) -> Any:
    annotation = _unwrap_optional_annotation(annotation) or annotation
    return (
        get_args(annotation)[0] if get_origin(annotation) is Annotated else annotation
    )


def _unwrap_optional_annotation(annotation: Any) -> Any | None:
    if get_origin(annotation) is Annotated:
        annotation = get_args(annotation)[0]
    if get_origin(annotation) in (Union, types.UnionType):
        args = get_args(annotation)
        if len(args) == 2 and type(None) in args:
            return next(arg for arg in args if arg is not type(None))
    return None


def is_nullable(field: Any) -> bool:
    """Check if a pydantic field (v1 ModelField or v2 FieldInfo) is nullable.

    Only a true ``Optional``/``Union[..., None]`` annotation (or a nullable
    ``Vector``/``MultiVector``) makes a field nullable -- a field with a
    plain default value but a non-Optional type is not.
    """
    if not hasattr(field, "annotation"):
        # Pydantic v1 ModelField: Optional-ness is tracked via `allow_none`
        # directly, since `outer_type_` already has Optional stripped. A
        # nullable Vector/MultiVector still overrides this, same as v2.
        v1_type = _field_annotation(field)
        if inspect.isclass(v1_type):
            try:
                if issubclass(v1_type, FixedSizeListMixin):
                    return v1_type.nullable()
            except TypeError:
                pass
        return bool(field.allow_none)

    annotation = field.annotation
    if _unwrap_optional_annotation(annotation) is not None:
        return True
    if isinstance(annotation, (_GenericAlias, types.GenericAlias)):
        origin = annotation.__origin__
        args = annotation.__args__
        if origin == Union:
            if any(typ is type(None) for typ in args):
                return True
    elif sys.version_info >= (3, 10) and isinstance(annotation, types.UnionType):
        args = annotation.__args__
        for typ in args:
            if typ is type(None):
                return True
    elif inspect.isclass(annotation):
        try:
            if issubclass(annotation, FixedSizeListMixin):
                return annotation.nullable()
        except TypeError:
            return False
    return False


def pydantic_to_schema(model: Type[pydantic.BaseModel]) -> pa.Schema:
    """Convert a [Pydantic Model][pydantic.BaseModel] to a
       [PyArrow Schema][pyarrow.Schema].

    Supports nested ``BaseModel`` fields (-> struct), ``Enum`` fields
    (string-valued enums are dictionary-encoded), timezone-aware
    ``datetime`` fields (via ``Field(json_schema_extra={"tz": ...})``), and
    the ``Vector``/``MultiVector`` fixed-size-list types, in addition to
    plain scalar/``Optional``/``List`` types. Tuples with a common Arrow
    element type map to lists. A tuple with different element types maps
    to a struct with one field per position. For example, ``tuple[int, float]``
    becomes ``struct<item_0: int64, item_1: double>``.
    To append compatible values to an existing dataset that stores the tuple
    as a list, pass ``schema=dataset.schema`` when writing.

    Parameters
    ----------
    model : Type[pydantic.BaseModel]
        The Pydantic BaseModel to convert to Arrow Schema.

    Returns
    -------
    pyarrow.Schema
        The Arrow Schema

    Examples
    --------

    >>> from typing import List, Optional
    >>> import pydantic
    >>> from lance.pydantic import pydantic_to_schema, Vector
    >>> class FooModel(pydantic.BaseModel):
    ...     id: int
    ...     s: str
    ...     vec: Vector(1536)  # fixed_size_list<item: float32>[1536]
    ...     li: List[int]
    ...
    >>> schema = pydantic_to_schema(FooModel)
    >>> assert schema == pa.schema([
    ...     pa.field("id", pa.int64(), False),
    ...     pa.field("s", pa.utf8(), False),
    ...     pa.field("vec", pa.list_(pa.float32(), 1536)),
    ...     pa.field("li", pa.list_(pa.int64()), False),
    ... ])
    """
    fields = _pydantic_model_to_fields(model)
    return pa.schema(fields)
