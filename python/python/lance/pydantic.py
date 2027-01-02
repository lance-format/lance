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
from collections.abc import Mapping
from datetime import date, datetime, time, timedelta
from enum import Enum
from numbers import Number
from typing import (
    Annotated,
    Any,
    Callable,
    Dict,
    Generator,
    List,
    Type,
    Union,
    _GenericAlias,
    get_args,
    get_origin,
)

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
            raise TypeError(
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

    # A constrained type nested in Optional or List, such as List[PositiveInt],
    # arrives here as Annotated[int, ...]. The metadata does not change the
    # stored type: values are checked against the destination schema on write.
    while get_origin(tp) is Annotated:
        tp = get_args(tp)[0]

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
        value = dict(value.items())
    if value is None:
        return None
    if isinstance(value, Mapping):
        if all(isinstance(key, str) for key in value):
            return value
        items = value.items()
    elif isinstance(value, tuple) and (
        not value
        or not all(
            isinstance(item, (list, tuple))
            and len(item) == 2
            and isinstance(item[0], (str, bytes))
            for item in value
        )
    ):
        return dict(zip(fields, value, strict=True))
    else:
        # Named pairs can contain serialized aliases outside the declared fields.
        items = value
    row = {}
    for key, item in items:
        if isinstance(key, bytes):
            key = key.decode("utf-8", errors="surrogateescape")
        row.setdefault(key, item)
    return row


_LIST_TYPES = (pa.ListType, pa.LargeListType, pa.FixedSizeListType)


class _DumpNames(Enum):
    DECLARED = "declared"
    DEFAULT = "default"
    # Custom serializers can set by_alias independently for a nested record.
    UNKNOWN = "unknown"


def _record_bindings(model, fields, row, target, names_mode):
    """Map projected columns to emitted keys and declared field names."""
    if names_mode is _DumpNames.DECLARED or (
        names_mode is _DumpNames.DEFAULT
        and not model.model_config.get("serialize_by_alias")
    ):
        return {}
    aliases = {}
    for name, field in fields.items():
        if not field.exclude and field.serialization_alias is not None:
            aliases.setdefault(field.serialization_alias, []).append(name)
    bindings = {}
    projected = set(target.names)
    for name in projected:
        key = name
        if key not in row:
            field = fields.get(name)
            if field is None or field.exclude:
                continue
            key = field.serialization_alias
            # An explicitly projected dump key belongs to its own column.
            if key not in row or key in projected:
                continue
        if key not in aliases:
            continue
        owners = aliases[key]
        if len(owners) != 1 or (key in fields and key != owners[0]):
            raise ValueError(f"Ambiguous aliases in {model.__name__} for {key!r}")
        bindings[name] = (key, owners[0])
    return bindings


def _prepare_record(value, target, model, path, names_mode):
    fields = _model_fields(model) if model else {}
    row = _model_row(value, fields or target.names)
    bindings = {}
    if model and _PYDANTIC_V2:
        decorators = model.__pydantic_decorators__
        if decorators.model_serializers:
            names_mode = _DumpNames.UNKNOWN
        bindings = _record_bindings(model, fields, row, target, names_mode)
    result = {}
    for column in target:
        name = column.name
        key, field_name = bindings.get(name, (name, name))
        if key not in row:
            continue
        field = fields.get(field_name)
        annotation = _field_annotation(field) if field is not None else None
        # A serializer can dump a child with its own by_alias setting.
        child_names = names_mode
        if model and _PYDANTIC_V2 and field is not None:
            if field.metadata or any(
                field_name in serializer.info.fields or "*" in serializer.info.fields
                for serializer in decorators.field_serializers.values()
            ):
                child_names = _DumpNames.UNKNOWN
        result[name] = _prepare_value(
            row[key], column.type, annotation, field, f"{path}.{name}", child_names
        )
    return result


def _check_float_range(values, dtype, path):
    # Arrow allows ordinary rounding but also turns finite numbers into infinity.
    # Use a NumPy double so comparison with float16/32 does not narrow the limit.
    limit = np.float64(np.finfo(dtype.to_pandas_dtype()).max)
    # math.isfinite would narrow a finite longdouble to an infinite double.
    if any(limit < abs(x) < math.inf for x in values):
        raise ValueError(f"Floating-point overflow at {path} for {dtype}")


def _prepare_value(value, dtype, annotation, field, path, names_mode):
    if isinstance(value, np.ndarray) and value.ndim == 0:
        # [()] preserves NumPy temporal units and extended floating-point range.
        # Object arrays can contain another scalar array, including themselves.
        seen = set()
        while isinstance(value, np.ndarray) and value.ndim == 0:
            if id(value) in seen:
                raise ValueError(f"Cyclic scalar array at {path}")
            seen.add(id(value))
            value = value[()]

    # Arrow checks native integer bounds. Only converting other numbers to
    # integers can silently discard a fractional part.
    if value is None or type(value) in (int, bool):
        return value
    # Python floats already fit in a double. Other numbers can have a wider range.
    if type(value) is float and pa.types.is_float64(dtype):
        return value
    if isinstance(value, pa.Scalar):
        if not value.is_valid:
            return None
        if (
            isinstance(value, pa.ExtensionScalar)
            or pa.types.is_dictionary(value.type)
            or pa.types.is_union(value.type)
            or pa.types.is_run_end_encoded(value.type)
        ):
            return _prepare_value(
                value.value, dtype, annotation, field, path, names_mode
            )
        if pa.types.is_temporal(value.type):
            # A round trip preserves the epoch count even when the timezone changes.
            if (
                pa.types.is_timestamp(value.type)
                and pa.types.is_timestamp(dtype)
                and value.type.tz != dtype.tz
            ):
                raise ValueError(f"Cannot preserve {value.type} at {path} as {dtype}")
            converted = value.cast(dtype)
            if not converted.cast(value.type).equals(value):
                raise ValueError(f"Cannot preserve {value.type} at {path} as {dtype}")
            return converted
        if isinstance(value, pa.MapScalar):
            value = [(pair[0], pair[1]) for pair in value.values]
        elif isinstance(value, pa.ListScalar):
            value = value.values
        elif not isinstance(value, pa.StructScalar):
            value = value.as_py()
    if isinstance(dtype, pa.BaseExtensionType):
        dtype = dtype.storage_type
    if pa.types.is_dictionary(dtype):
        dtype = dtype.value_type
    annotation = _unwrap_optional_annotation(annotation) or annotation
    if get_origin(annotation) is Annotated:
        annotation = get_args(annotation)[0]
        names_mode = _DumpNames.UNKNOWN
    if isinstance(dtype, _LIST_TYPES):
        if isinstance(value, Mapping):
            raise ValueError(f"Expected a sequence at {path}, got a mapping")
        child = dtype.value_type
        if (
            pa.types.is_integer(child)
            and isinstance(value, list)
            and all(type(item) is int for item in value)
        ):
            return value
        if (
            pa.types.is_floating(child)
            and isinstance(value, list)
            and all(type(x) is float for x in value)
        ):
            if child.bit_width < 64:
                _check_float_range(value, child, path)
            return value
        return [
            _prepare_value(
                item,
                child,
                _sequence_item_type(annotation, i),
                field,
                f"{path}[{i}]",
                names_mode,
            )
            for i, item in enumerate(value)
        ]
    if pa.types.is_struct(dtype):
        model = (
            annotation
            if inspect.isclass(annotation)
            and issubclass(annotation, pydantic.BaseModel)
            else None
        )
        if not model and isinstance(value, tuple):
            value = dict(zip(dtype.names, value, strict=True))
        return _prepare_record(value, dtype, model, path, names_mode)
    if pa.types.is_map(dtype):
        items = value.items() if isinstance(value, Mapping) else value
        return [
            (
                _prepare_value(
                    k, dtype.key_type, None, field, f"{path}.key", names_mode
                ),
                _prepare_value(
                    v, dtype.item_type, None, field, f"{path}[{k!r}]", names_mode
                ),
            )
            for k, v in items
        ]
    if pa.types.is_floating(dtype) and isinstance(value, Number):
        _check_float_range((value,), dtype, path)
        return value
    if pa.types.is_date(dtype) and isinstance(value, datetime):
        tz = get_extras(field, "tz") if field is not None else None
        return pa.scalar(value, type=pa.timestamp("us", tz=tz)).cast(dtype)
    if pa.types.is_temporal(dtype) and (
        isinstance(value, (datetime, time, timedelta))
        or (
            _check_for_numpy(value)
            and isinstance(value, (np.datetime64, np.timedelta64))
        )
    ):
        # pandas Timestamp and Timedelta expose nanoseconds through asm8.
        # Passing them as Python datetime/timedelta loses that precision.
        value = getattr(value, "asm8", value)
        if _check_for_numpy(value) and np.datetime_data(value.dtype)[1] != 1:
            raise ValueError(
                f"Unsupported NumPy temporal dtype {value.dtype} at {path}"
            )
        return pa.scalar(value).cast(dtype)
    if isinstance(value, Number) and (
        pa.types.is_integer(dtype) or pa.types.is_temporal(dtype)
    ):
        try:
            integer = int(value)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"Cannot store {value!r} at {path} as {dtype}") from exc
        if integer != value:
            raise ValueError(
                f"Cannot write fractional value {value!r} at {path} as {dtype}"
            )
        if pa.types.is_integer(dtype):
            bounds = np.iinfo(dtype.to_pandas_dtype())
            if not bounds.min <= integer <= bounds.max:
                raise ValueError(
                    f"Integer overflow at {path}: {integer} does not fit {dtype}"
                )
        return integer
    return value


def _pydantic_table(model, data, schema, *, match_model_fields=False) -> pa.Table:
    preserve_tuples = match_model_fields and schema is not None
    if schema is None:
        schema = pydantic_to_schema(model)
        use_names = True
    elif match_model_fields:
        fields = _model_fields(model)
        if sorted(fields) != sorted(schema.names):
            raise ValueError(f"Model fields {list(fields)} do not match {schema.names}")
        use_names = True
    else:
        use_names = _use_declared_names(model, schema)
    names_mode = _DumpNames.DECLARED if use_names else _DumpNames.DEFAULT
    if _PYDANTIC_V2 and model.model_dump is not pydantic.BaseModel.model_dump:
        # An override may pass its own by_alias to super(). Bind the keys it emits.
        use_names = False
        names_mode = _DumpNames.UNKNOWN
    rows = []
    for i, item in enumerate(data):
        if preserve_tuples:
            row = _enum_values(
                _dump_model(item, use_field_names=use_names), preserve_tuples=True
            )
        else:
            row = model_to_dict(item, use_field_names=use_names)
        rows.append(_prepare_record(row, schema, model, f"row[{i}]", names_mode))
    return pa.Table.from_pylist(rows, schema=schema)


def _use_declared_names(model, schema: pa.Schema) -> bool:
    """Recognize plain scalar models written back with their inferred schema."""
    if not _PYDANTIC_V2 or not model.model_config.get("serialize_by_alias"):
        return False
    fields = model.model_fields
    decorators = model.__pydantic_decorators__
    # A custom serializer can change values as well as names. Nested models
    # may have their own serialization policy.
    if (
        schema.names != list(fields)
        or model.model_dump is not pydantic.BaseModel.model_dump
        or model.model_config.get("extra") == "allow"
        or any(
            "__get_pydantic_core_schema__" in base.__dict__
            for base in model.__mro__
            if base is not pydantic.BaseModel
        )
        or decorators.model_serializers
        or decorators.field_serializers
        or decorators.computed_fields
    ):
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
