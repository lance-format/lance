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
import math
import sys
import types
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from datetime import date, datetime, time, timedelta
from enum import Enum
from numbers import Number
from typing import Any, Callable, Dict, Generator, List, Type, Union, _GenericAlias

import pyarrow as pa
import pydantic

from .dependencies import _check_for_numpy, _dump_model, _enum_values, model_to_dict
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
        extra = field.json_schema_extra
        return extra.get(key) if isinstance(extra, dict) else None
    # Pydantic v1 ModelField
    return (field.field_info.extra or {}).get("json_schema_extra", {}).get(key)


class _MixedTupleInferenceError(TypeError):
    pass


def _is_mixed_tuple(annotation: Any) -> bool:
    args = getattr(annotation, "__args__", ())
    return getattr(annotation, "__origin__", None) is tuple and any(
        arg is not Ellipsis and arg != args[0] for arg in args[1:]
    )


def _py_type_to_arrow_type(py_type: Type[Any], field: Any) -> pa.DataType:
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
        # A bare, unparameterised ``typing.List`` / ``typing.Tuple`` matches
        # this branch (its ``__origin__`` is ``list`` / ``tuple``) but has no
        # ``__args__``, so we cannot infer the element type. Raise a clear
        # ``TypeError`` instead of crashing with an opaque ``AttributeError``.
        args = getattr(py_type, "__args__", None)
        if not args:
            raise TypeError(
                "Converting Pydantic type to Arrow Type: unsupported type "
                f"{py_type}. Specify the element type, e.g. List[int] instead "
                "of a bare List."
            )
        if _is_mixed_tuple(py_type):
            raise _MixedTupleInferenceError(
                f"Cannot infer an Arrow list for {py_type}: all tuple elements must "
                "have the same type. Use a nested BaseModel for named fields or "
                "pass an explicit schema when writing (schema=dataset.schema "
                "for compatible appends)."
            )
        child = args[0]
        return _pydantic_list_child_to_arrow(child, field)
    raise TypeError(
        f"Converting Pydantic type to Arrow Type: unsupported type {py_type}."
    )


def _model_fields(model: Type[pydantic.BaseModel]) -> dict[str, Any]:
    return model.model_fields if hasattr(model, "model_fields") else model.__fields__


def _pydantic_model_to_fields(model: Type[pydantic.BaseModel]) -> List[pa.Field]:
    return [
        _pydantic_to_field(name, field) for name, field in _model_fields(model).items()
    ]


def _pydantic_type_to_arrow_type(tp: Any, field: Any) -> pa.DataType:
    def _safe_issubclass(candidate: Any, base: type) -> bool:
        try:
            return issubclass(candidate, base)
        except TypeError:
            return False

    if inspect.isclass(tp):
        if _safe_issubclass(tp, pydantic.BaseModel):
            # Struct
            fields = _pydantic_model_to_fields(tp)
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
    return _py_type_to_arrow_type(tp, field)


def _pydantic_list_child_to_arrow(child: Any, field: Any) -> pa.DataType:
    unwrapped = _unwrap_optional_annotation(child)
    if unwrapped is not None:
        return pa.list_(
            pa.field("item", _pydantic_type_to_arrow_type(unwrapped, field), True)
        )
    return pa.list_(_pydantic_type_to_arrow_type(child, field))


def _unwrap_optional_annotation(annotation: Any) -> Any | None:
    if isinstance(annotation, (_GenericAlias, types.GenericAlias)):
        origin = annotation.__origin__
        args = annotation.__args__
        if origin == Union:
            non_none = [arg for arg in args if arg is not type(None)]
            if len(non_none) == 1 and len(non_none) != len(args):
                return non_none[0]
    elif sys.version_info >= (3, 10) and isinstance(annotation, types.UnionType):
        args = annotation.__args__
        non_none = [arg for arg in args if arg is not type(None)]
        if len(non_none) == 1 and len(non_none) != len(args):
            return non_none[0]
    return None


def _pydantic_to_arrow_type(field: Any) -> pa.DataType:
    """Convert a pydantic field (v1 ModelField or v2 FieldInfo) to Arrow DataType"""
    annotation = _field_annotation(field)
    unwrapped = _unwrap_optional_annotation(annotation)
    if unwrapped is not None:
        return _pydantic_type_to_arrow_type(unwrapped, field)
    if isinstance(annotation, (_GenericAlias, types.GenericAlias)):
        origin = annotation.__origin__
        args = annotation.__args__

        if origin is list:
            child = args[0]
            return _pydantic_list_child_to_arrow(child, field)
    return _pydantic_type_to_arrow_type(annotation, field)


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


def _pydantic_to_field(name: str, field: Any) -> pa.Field:
    """Convert a pydantic field (v1 ModelField or v2 FieldInfo) to a PyArrow Field."""
    dt = _pydantic_to_arrow_type(field)
    return pa.field(name, dt, is_nullable(field))


def _contains_integer_storage(dtype: pa.DataType) -> bool:
    if isinstance(dtype, pa.BaseExtensionType):
        return _contains_integer_storage(dtype.storage_type)
    if pa.types.is_dictionary(dtype):
        return _contains_integer_storage(dtype.value_type)
    return (
        pa.types.is_integer(dtype)
        or pa.types.is_boolean(dtype)
        or pa.types.is_temporal(dtype)
        or any(
            _contains_integer_storage(dtype.field(i).type)
            for i in range(dtype.num_fields)
        )
    )


def _checked_tuple_value(value, stored, annotation, model_field):
    if not stored.is_valid:
        return None
    dtype = stored.type
    if isinstance(dtype, pa.BaseExtensionType) or pa.types.is_dictionary(dtype):
        return _checked_tuple_value(value, stored.value, annotation, model_field)
    if isinstance(value, pa.Scalar):
        value = value.as_py()
    annotation = _unwrap_optional_annotation(annotation) or annotation
    if pa.types.is_struct(dtype):
        if isinstance(value, (dict, list)):
            names = [field.name for field in dtype]
            row = _model_row(value, names)
            value = (row.get(name) for name in names)
        fields = (
            _model_fields(annotation)
            if inspect.isclass(annotation)
            and issubclass(annotation, pydantic.BaseModel)
            else {}
        )
        items = []
        for i, (item, field) in enumerate(zip(value, dtype, strict=True)):
            child = fields.get(field.name)
            child_type = (
                _field_annotation(child)
                if child is not None
                else _sequence_item_type(annotation, i)
            )
            items.append(
                _checked_tuple_value(
                    item,
                    stored[field.name],
                    child_type,
                    child if child is not None else model_field,
                )
            )
        return tuple(items)
    elif hasattr(stored, "values"):
        if isinstance(value, dict):
            value = value.items()
        return [
            _checked_tuple_value(
                item, result, _sequence_item_type(annotation, i), model_field
            )
            for i, (item, result) in enumerate(zip(value, stored.values, strict=True))
        ]
    elif pa.types.is_date(dtype) and isinstance(value, datetime):
        timestamp = _py_type_to_arrow_type(datetime, model_field)
        return pa.scalar(value, type=timestamp).cast(dtype).as_py()
    elif pa.types.is_temporal(dtype) and (
        isinstance(value, (datetime, time, timedelta))
        or (
            _check_for_numpy(value)
            and isinstance(value, (np.datetime64, np.timedelta64))
        )
    ):
        source = pa.scalar(value)
        if any(
            same_kind(source.type) and same_kind(dtype)
            for same_kind in (
                pa.types.is_timestamp,
                pa.types.is_time,
                pa.types.is_duration,
            )
        ):
            source.cast(dtype)
    elif isinstance(value, Number):
        result = stored.value if pa.types.is_temporal(dtype) else stored.as_py()
        if isinstance(result, int):
            integer = int(value)
            if integer != result or value != integer:
                raise ValueError(
                    f"Tuple element {value!r} cannot be stored as {result!r}"
                )
    return value


def _sequence_item_type(annotation, index):
    args = getattr(annotation, "__args__", ())
    origin = getattr(annotation, "__origin__", None)
    if args and (origin is list or (origin is tuple and args[-1] is Ellipsis)):
        return args[0]
    if origin is tuple and index < len(args):
        return args[index]
    return None


def _model_row(value, fields):
    if isinstance(value, pa.StructScalar):
        value = value.as_py()
    if value is None:
        return None
    if isinstance(value, dict):
        if all(isinstance(key, str) for key in value):
            return value.copy()
        row = {}
        for key, item in value.items():
            name = (
                key.decode("utf-8", errors="surrogateescape")
                if isinstance(key, bytes)
                else key
            )
            row.setdefault(name, item)
        return row
    if isinstance(value, tuple) and (
        not value
        or not all(
            isinstance(item, (list, tuple))
            and len(item) == 2
            and isinstance(item[0], (str, bytes))
            for item in value
        )
    ):
        return dict(zip(fields, value, strict=True))
    # Use indices so Arrow can check the field names without coercing the values.
    positions = pa.scalar(
        [(name, i) for i, (name, _) in enumerate(value)],
        type=pa.struct([(name, pa.int64()) for name in fields]),
    ).as_py()
    return {name: value[i][1] for name, i in positions.items() if i is not None}


def _source_type_for_schema(values, annotation, field, target):
    annotation = _unwrap_optional_annotation(annotation) or annotation
    if _is_mixed_tuple(annotation):
        values = [_enum_values(value, preserve_tuples=True) for value in values]
        if _contains_integer_storage(target):
            # Arrow can truncate Python floats when building an integer array.
            column = pa.array(values, type=target)
            values = [
                _checked_tuple_value(value, scalar, annotation, field)
                for value, scalar in zip(values, column, strict=True)
            ]
        return target, values
    try:
        dtype = _pydantic_type_to_arrow_type(annotation, field)
    except _MixedTupleInferenceError:
        args = getattr(annotation, "__args__", ())
        if (
            args
            and getattr(annotation, "__origin__", None) in (list, tuple)
            and isinstance(
                target, (pa.ListType, pa.LargeListType, pa.FixedSizeListType)
            )
        ):
            rows = [list(row) if row is not None else None for row in values]
            items = (item for row in rows if row is not None for item in row)
            child, prepared = _source_type_for_schema(
                items, args[0], field, target.value_type
            )
            prepared = (
                iter(prepared) if prepared is not None else map(_enum_values, items)
            )
            return pa.list_(child), [
                [next(prepared) for _ in row] if row is not None else None
                for row in rows
            ]
        if (
            inspect.isclass(annotation)
            and issubclass(annotation, pydantic.BaseModel)
            and pa.types.is_struct(target)
        ):
            fields = _model_fields(annotation)
            rows = [_model_row(value, fields) for value in values]
            source_schema = _prepare_pydantic_rows(annotation, rows, pa.schema(target))
            return pa.struct(source_schema), rows
        raise
    return dtype, None


def _prepare_pydantic_rows(model, rows, schema: pa.Schema) -> pa.Schema:
    fields = _model_fields(model)
    source_fields = []
    prepared_columns = {}
    for target in schema:
        field = fields.get(target.name)
        if field is not None:
            values = (
                row[target.name] if row is not None and target.name in row else None
                for row in rows
            )
            source_type, prepared = _source_type_for_schema(
                values, _field_annotation(field), field, target.type
            )
            if prepared is not None:
                prepared_columns[target.name] = prepared
            source_fields.append(pa.field(target.name, source_type, is_nullable(field)))
    for i, row in enumerate(rows):
        if row is not None:
            if prepared_columns:
                rows[i] = {
                    name: prepared_columns[name][i]
                    if name in prepared_columns
                    else _enum_values(row[name])
                    for name in fields
                    if name in row
                }
            else:
                rows[i] = _enum_values(row)
    return pa.schema(source_fields)


def _pydantic_table(model, data, schema, *, match_model_fields=False) -> pa.Table:
    if _has_custom_serialization(model):
        return _serialized_table(model, data, schema)
    if schema is None or not match_model_fields:
        use_names = schema is None or _use_declared_names(model, schema)
        if schema is None:
            schema = pydantic_to_schema(model)
        rows = [model_to_dict(item, use_field_names=use_names) for item in data]
        return pa.Table.from_pylist(rows, schema=schema)

    # from_pydantic_model validates explicit schemas against the model fields.
    fields = _model_fields(model)
    if sorted(fields) != sorted(schema.names):
        raise ValueError(f"Model fields {list(fields)} do not match {schema.names}")
    rows = [_dump_model(item, use_field_names=True) for item in data]
    source_schema = _prepare_pydantic_rows(model, rows, schema)
    return pa.Table.from_pylist(rows, schema=source_schema).cast(schema)


def _has_custom_serialization(model) -> bool:
    if not _PYDANTIC_V2:
        return False

    # Inspect the compiled schema as field metadata can install serializers
    # without decorators, including on nested types and SerializeAsAny fields.
    pending = [model.__pydantic_core_schema__]
    seen = set()
    while pending:
        node = pending.pop()
        if not isinstance(node, (dict, list, tuple)) or id(node) in seen:
            continue
        seen.add(id(node))
        if not isinstance(node, dict):
            pending.extend(node)
            continue
        if not isinstance(node.get("type"), str):
            # A field map can itself have fields named default or metadata.
            pending.extend(node.values())
            continue
        if "serialization" in node:
            return True
        if node["type"] == "model":
            cls = node["cls"]
            decorators = cls.__pydantic_decorators__
            if (
                cls.model_dump is not pydantic.BaseModel.model_dump
                or cls.model_config.get("extra") == "allow"
                or any(
                    "__get_pydantic_core_schema__" in base.__dict__
                    for base in cls.__mro__
                    if base is not pydantic.BaseModel
                )
                or decorators.model_serializers
                or decorators.field_serializers
                or decorators.computed_fields
            ):
                return True
        pending.extend(v for k, v in node.items() if k not in ("metadata", "default"))
    return False


def _dump_names(model, keys, *, dump_overridden=False):
    # An overridden model_dump can select a different mode from model_config.
    # Resolve against the keys actually emitted before consulting the default.
    fields = model.model_fields
    if not any(field.serialization_alias is not None for field in fields.values()):
        return {}
    declared = set()
    aliases = {}
    duplicates = set()
    for name, field in fields.items():
        if field.exclude:
            continue
        declared.add(name)
        alias = field.serialization_alias
        key = name if alias is None else alias
        if key in aliases:
            duplicates.add(key)
        aliases[key] = name
    alias_only = keys & (aliases.keys() - declared)
    name_only = keys & (declared - aliases.keys())
    if alias_only and name_only:
        raise ValueError("Mixed declared and aliased Pydantic fields")
    if name_only:
        return {}
    if not alias_only:
        # A root override can force by_alias recursively. For a cycle, the
        # emitted keys alone cannot tell us which annotation belongs to a tuple.
        if dump_overridden:
            for key, name in aliases.items():
                if key in keys and key != name:
                    raise ValueError(
                        f"Ambiguous aliases in {model.__name__} for {key!r} and "
                        f"{name!r} under an overridden Pydantic model_dump"
                    )
        if not model.model_config.get("serialize_by_alias"):
            return {}
    if duplicates:
        raise ValueError(f"Duplicate serialized Pydantic field {min(duplicates)!r}")
    return aliases


def _serialized_value(value, annotation=None, dtype=None, *, dump_overridden=False):
    if isinstance(value, pa.Scalar):
        if isinstance(value, pa.StructScalar) and value.is_valid:
            fields = dict(value.items())
            if len(fields) != len(value.type):
                raise ValueError("Duplicate names in serialized Pydantic record")
            value = fields
        elif (
            pa.types.is_dictionary(value.type)
            or pa.types.is_union(value.type)
            or pa.types.is_run_end_encoded(value.type)
        ):
            # Follow the selected child without converting nested times to Python.
            return (
                _serialized_value(
                    value.value, annotation, dtype, dump_overridden=dump_overridden
                )
                if value.is_valid
                else None
            )
        elif isinstance(value, (pa.ExtensionScalar, pa.MapScalar)):
            return value
        elif isinstance(value, pa.ListScalar) and value.is_valid:
            if pa.types.is_floating(value.type.value_type):
                value = value.as_py()
            else:
                value = list(value.values)
        elif pa.types.is_temporal(value.type):
            # Python time has only microsecond precision, even inside containers.
            return value
        else:
            value = value.as_py()
    if _check_for_numpy(value) and isinstance(value, (np.ndarray, np.generic)):
        # tolist() turns nanosecond timestamps and durations into integers.
        if value.dtype.kind in "Mm":
            unit, step = np.datetime_data(value.dtype)
            if step != 1 or unit not in ("s", "ms", "us", "ns"):
                raise ValueError(f"Unsupported NumPy temporal dtype {value.dtype}")
            if isinstance(value, np.ma.MaskedArray):
                # Arrow uses the explicit mask instead of detecting NaT as well.
                value = value.filled(value.dtype.type("NaT", unit))
            if value.ndim == 0:
                return pa.array(value.reshape(1))[0]
            if value.ndim == 1:
                return list(pa.array(value))
            return [_serialized_value(child, None) for child in value]
        if value.dtype.names is not None:
            # Structured arrays can contain temporal fields at any depth.
            value = list(value) if value.ndim else tuple(value[()])
        else:
            value = value.tolist()
    if value is None:
        return None
    annotation = _unwrap_optional_annotation(annotation) or annotation
    fields = {}
    positional = False
    if inspect.isclass(annotation) and issubclass(annotation, pydantic.BaseModel):
        fields = annotation.model_fields
        if isinstance(value, tuple):
            # A model serializer may return positional values or name/value pairs.
            if all(
                isinstance(pair, (tuple, list))
                and len(pair) == 2
                and isinstance(pair[0], str)
                for pair in value
            ):
                pairs = dict(value)
                if len(pairs) != len(value):
                    raise ValueError("Duplicate names in serialized Pydantic record")
                value = pairs
            else:
                value = dict(zip(fields, value, strict=True))
                positional = True
    if isinstance(value, tuple) and isinstance(dtype, pa.StructType):
        # Arrow interprets tuples positionally and lists as key/value pairs.
        if len(set(dtype.names)) != len(dtype):
            raise ValueError("Duplicate names in serialized Pydantic struct")
        value = dict(zip(dtype.names, value, strict=True))
    if isinstance(value, Mapping):
        types = (
            {field.name: field.type for field in dtype}
            if isinstance(dtype, (pa.Schema, pa.StructType))
            else {}
        )
        # Prefer dump keys when they fit. A declared-name schema can require
        # renaming a whole cycle of aliases, including keys already in the schema.
        aliases = (
            _dump_names(annotation, value.keys(), dump_overridden=dump_overridden)
            if fields and not positional
            else {}
        )
        use_names = (
            types
            and set(aliases.values()) <= types.keys()
            and not aliases.keys() <= types.keys()
        )
        result = {}
        for key, item in value.items():
            name = aliases.get(key, key)
            target = name if use_names or (key not in types and name in types) else key
            if target in result:
                raise ValueError(f"Duplicate serialized Pydantic field {target!r}")
            field = fields.get(name)
            result[target] = _serialized_value(
                item,
                field.annotation if field is not None else None,
                types.get(target),
                dump_overridden=dump_overridden,
            )
        return result
    if isinstance(value, list) and value and all(type(x) is float for x in value):
        # Keep the dump's precision for bulk validation of dense embeddings.
        return np.asarray(value)
    if isinstance(value, (list, tuple, Iterator)):
        child_type = (
            dtype.value_type
            if isinstance(dtype, (pa.ListType, pa.LargeListType, pa.FixedSizeListType))
            else None
        )
        return [
            _serialized_value(
                item,
                _sequence_item_type(annotation, i),
                child_type,
                dump_overridden=dump_overridden,
            )
            for i, item in enumerate(value)
        ]
    return _enum_values(value)


def _matches_dump(value, stored):
    if isinstance(value, pa.ExtensionScalar) and value.type.storage_type == stored.type:
        return value.value.equals(stored) if value.is_valid else not stored.is_valid
    if isinstance(value, pa.Scalar):
        return value.equals(stored)
    if isinstance(value, np.ndarray):
        if (
            isinstance(stored, pa.ListScalar)
            and stored.is_valid
            and pa.types.is_floating(stored.type.value_type)
            and stored.values.null_count == 0
        ):
            return np.array_equal(
                value, stored.values.to_numpy(zero_copy_only=False), equal_nan=True
            )
        value = value.tolist()
    if (
        isinstance(value, list)
        and isinstance(stored, pa.ListScalar)
        and stored.is_valid
    ):
        stored = stored.values
        return len(value) == len(stored) and all(
            _matches_dump(x, y) for x, y in zip(value, stored)
        )
    if (
        isinstance(value, dict)
        and stored.is_valid
        and isinstance(stored, pa.StructScalar)
    ):
        return all(
            k in stored and _matches_dump(v, stored[k]) for k, v in value.items()
        )
    stored = stored.as_py()
    if isinstance(value, float) and math.isnan(value):
        return isinstance(stored, float) and math.isnan(stored)
    return value == stored


def _dump_fields(model, rows):
    fields = model.model_fields
    names = dict.fromkeys(key for row in rows for key in row)
    aliases = _dump_names(model, names.keys())
    for name in names if rows else (aliases or fields):
        yield name, fields.get(aliases.get(name, name))


def _declared_dump_type(annotation, field, values):
    annotation = _unwrap_optional_annotation(annotation) or annotation
    if inspect.isclass(annotation) and issubclass(annotation, pydantic.BaseModel):
        rows = [v for v in values if isinstance(v, dict)]
        fields = []
        for name, child in _dump_fields(annotation, rows):
            if child is None:
                continue
            dtype = _declared_dump_type(
                child.annotation, child, (row.get(name) for row in rows)
            )
            nullable = (
                pa.types.is_null(dtype)
                or is_nullable(child)
                or any(row.get(name) is None for row in rows)
            )
            fields.append(pa.field(name, dtype, nullable))
        return pa.struct(fields)
    if (
        getattr(annotation, "__origin__", None) in (list, tuple)
        and getattr(annotation, "__args__", ())
        and not _is_mixed_tuple(annotation)
    ):
        items = (item for row in values if isinstance(row, list) for item in row)
        return pa.list_(_declared_dump_type(annotation.__args__[0], field, items))
    try:
        return _pydantic_type_to_arrow_type(annotation, field)
    except (TypeError, ValueError, NotImplementedError):
        # Only this leaf needs inference. Its siblings may still carry vector
        # dimensions, dictionary encodings or a type for an all-null field.
        return pa.null()


def _inferred_column(name, values, dtype):
    try:
        return _serialized_column(name, values, dtype, infer=True)
    except ValueError:
        if dtype is None:
            raise

    # A changed leaf must not erase sibling types or fixed vector dimensions.
    present = [v for v in values if v is not None]
    if pa.types.is_struct(dtype) and all(isinstance(v, dict) for v in present):
        fields = []
        for field in dtype:
            children = [v.get(field.name) for v in present]
            child = _inferred_column(field.name, children, field.type)
            fields.append(
                field.with_type(child.type).with_nullable(
                    field.nullable or child.null_count > 0
                )
            )
        names = set(dtype.names)
        for key in dict.fromkeys(k for v in present for k in v if k not in names):
            child = _serialized_column(key, [v.get(key) for v in present], None)
            fields.append(pa.field(key, child.type))
        dtype = pa.struct(fields)
    elif isinstance(dtype, (pa.ListType, pa.FixedSizeListType)) and all(
        isinstance(v, (list, np.ndarray)) for v in present
    ):
        children = [item for v in present for item in v]
        child = _inferred_column(name, children, dtype.value_type)
        size = dtype.list_size if pa.types.is_fixed_size_list(dtype) else -1
        dtype = pa.list_(child.type, size)
    else:
        dtype = None
    return _serialized_column(name, values, dtype)


def _dense_source_type(values, dtype):
    if not isinstance(dtype, (pa.ListType, pa.FixedSizeListType)):
        return None
    if pa.types.is_floating(dtype.value_type):
        if not all(v is None or isinstance(v, np.ndarray) for v in values):
            return None
        child = pa.float64()
    elif isinstance(dtype.value_type, (pa.ListType, pa.FixedSizeListType)):
        if not all(v is None or isinstance(v, list) for v in values):
            return None
        child = _dense_source_type(
            [item for v in values if v is not None for item in v], dtype.value_type
        )
        if child is None:
            return None
    else:
        return None
    size = dtype.list_size if pa.types.is_fixed_size_list(dtype) else -1
    return pa.list_(child, size)


def _cast_temporal_scalars(value, dtype):
    # Arrow builders require exact scalar types. Convert units with Arrow's
    # safe cast and check the reverse cast for conversions such as date32.
    if isinstance(value, pa.Scalar) and pa.types.is_temporal(dtype):
        # A round trip can restore the same integer after dropping a timezone.
        if pa.types.is_timestamp(dtype):
            compatible = pa.types.is_timestamp(value.type) and value.type.tz == dtype.tz
        else:
            compatible = any(
                kind(value.type) and kind(dtype)
                for kind in (pa.types.is_time, pa.types.is_date, pa.types.is_duration)
            )
        if not compatible:
            raise ValueError(f"Cannot preserve {value.type} as {dtype}")
        converted = value.cast(dtype)
        if not converted.cast(value.type).equals(value):
            raise ValueError(f"Cannot preserve {value.type} as {dtype}")
        return converted
    if isinstance(value, dict) and pa.types.is_struct(dtype):
        return {
            key: _cast_temporal_scalars(item, dtype.field(key).type)
            if key in dtype.names
            else item
            for key, item in value.items()
        }
    if isinstance(value, list) and isinstance(
        dtype, (pa.ListType, pa.LargeListType, pa.FixedSizeListType)
    ):
        return [_cast_temporal_scalars(item, dtype.value_type) for item in value]
    return value


def _serialized_column(name, values, dtype, *, infer=False):
    # Arrow can truncate floats even when constructing a nested integer array.
    try:
        source_type = _dense_source_type(values, dtype)
        if source_type is not None:
            source = pa.array(values, type=source_type)
            column = source.cast(dtype)
            # Casting changes only the floating leaves. Arrow's equals treats
            # two NaNs as unequal, even if both are exactly representable.
            before, after = source, column
            while not pa.types.is_floating(before.type):
                before, after = before.values, after.values
            if np.array_equal(
                before.to_numpy(zero_copy_only=False),
                after.to_numpy(zero_copy_only=False),
                equal_nan=True,
            ):
                return column
            if infer:
                return source
        else:
            try:
                column = pa.array(values, type=dtype)
            except pa.ArrowInvalid:
                if dtype is None:
                    # Arrow cannot infer mixed Python and Arrow scalars when
                    # the first non-null value is an Arrow scalar.
                    first = next((v for v in values if v is not None), None)
                    if not isinstance(first, pa.Scalar) or not pa.types.is_temporal(
                        first.type
                    ):
                        raise
                    dtype = first.type
                values = [_cast_temporal_scalars(v, dtype) for v in values]
                column = pa.array(values, type=dtype)
    except (TypeError, ValueError, OverflowError, NotImplementedError) as exc:
        raise ValueError(
            f"Cannot convert serialized Pydantic field {name!r}: {exc}"
        ) from exc
    for i, (value, scalar) in enumerate(zip(values, column, strict=True)):
        if not _matches_dump(value, scalar):
            raise ValueError(
                f"Cannot preserve serialized Pydantic field {name!r} at row {i} "
                f"as {column.type}"
            )
    return column


def _serialized_table(model, data, schema):
    rows = [
        _serialized_value(
            item.model_dump(),
            model,
            schema,
            dump_overridden=type(item).model_dump is not pydantic.BaseModel.model_dump,
        )
        for item in data
    ]
    if not all(isinstance(row, dict) and row for row in rows):
        raise ValueError("Pydantic serialization must produce nonempty records")
    if schema is not None:
        names = set(schema.names)
        for i, row in enumerate(rows):
            if extra := row.keys() - names:
                raise ValueError(
                    f"Schema omits serialized Pydantic fields {extra} at row {i}"
                )
        columns = [
            _serialized_column(
                field.name, [row.get(field.name) for row in rows], field.type
            )
            for field in schema
        ]
        return pa.Table.from_arrays(columns, schema=schema)

    # Keep declared vector dimensions, dictionary encoding and all-null types
    # when they still describe the dump. Infer changed or additional columns.
    columns = []
    inferred_fields = []
    for name, field in _dump_fields(model, rows):
        values = [row.get(name) for row in rows]
        dtype = (
            _declared_dump_type(field.annotation, field, values)
            if field is not None
            else None
        )
        nullable = True
        column = _inferred_column(name, values, dtype)
        if field is not None and column.type == dtype:
            nullable = is_nullable(field) or column.null_count > 0
        columns.append(column)
        inferred_fields.append(pa.field(name, column.type, nullable=nullable))
    return pa.Table.from_arrays(columns, schema=pa.schema(inferred_fields))


def _use_declared_names(model, schema: pa.Schema) -> bool:
    """Recognize plain scalar models written back with their inferred schema."""
    if not _PYDANTIC_V2 or not model.model_config.get("serialize_by_alias"):
        return False
    fields = model.model_fields
    if schema.names != list(fields):
        return False
    for field in fields.values():
        annotation = _unwrap_optional_annotation(field.annotation) or field.annotation
        if field.metadata or annotation not in (int, float, bool, str, bytes):
            return False
    aliases = [
        field.serialization_alias
        for name, field in fields.items()
        if field.serialization_alias not in (None, name)
    ]
    if not aliases or len(set(aliases)) != len(aliases) or fields.keys() & set(aliases):
        return False
    try:
        return schema.equals(pydantic_to_schema(model))
    except (TypeError, ValueError, NotImplementedError):
        # An explicit schema may support types that cannot be inferred.
        return False


def pydantic_to_schema(model: Type[pydantic.BaseModel]) -> pa.Schema:
    """Convert a [Pydantic Model][pydantic.BaseModel] to a
       [PyArrow Schema][pyarrow.Schema].

    Supports nested ``BaseModel`` fields (-> struct), ``Enum`` fields
    (string-valued enums are dictionary-encoded), timezone-aware
    ``datetime`` fields (via ``Field(json_schema_extra={"tz": ...})``), and
    the ``Vector``/``MultiVector`` fixed-size-list types, in addition to
    plain scalar/``Optional``/``List`` types.

    Parameters
    ----------
    model : Type[pydantic.BaseModel]
        The Pydantic BaseModel to convert to Arrow Schema.

    Returns
    -------
    pyarrow.Schema
        The Arrow Schema

    Raises
    ------
    TypeError
        If a tuple has different element types, Lance cannot infer an Arrow
        list for it. Use a nested ``BaseModel`` for named fields, or pass an
        explicit Arrow schema when writing.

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
