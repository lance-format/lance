# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Python scanner configuration, execution, and blob conversion."""

from __future__ import annotations

import copy
import operator
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Generator,
    Iterable,
    Iterator,
    List,
    Literal,
    Optional,
    Union,
    cast,
)

import pyarrow as pa
import pyarrow.compute as pc
from pyarrow import RecordBatch, Schema

from ..dependencies import _check_for_numpy, _check_for_pandas
from ..dependencies import numpy as np
from ..dependencies import pandas as pd
from ..fragment import FragmentSlice, LanceFragment
from ..lance import (
    PySearchFilter,
    ScanStatistics,
    _AggregateSplitPlan,
    _format_field_path,
    _parse_field_path,
    _scan_partial_state,
    _Scanner,
    _serialize_row_addrs,
)
from ..query import FullTextQuery, MinHashQuery, TotalHits
from ..types import _cast_source, _coerce_source, _WriteSource
from ..util import _normalize_index_segment_ids

if TYPE_CHECKING:
    import uuid

    from ..blob import BlobFile
    from ..dataset import LanceDataset
    from ..lance import _Session as Session

    QueryVectorLike = Union[
        pd.Series,
        pa.Array,
        pa.ChunkedArray,
        pa.Scalar,
        np.ndarray,
        Iterable[Union[float, Iterable[float]]],
    ]

_BLOB_PANDAS_MODE_LAZY = "lazy"
_BLOB_PANDAS_MODE_BYTES = "bytes"
_BLOB_PANDAS_MODE_DESCRIPTIONS = "descriptions"
_BLOB_PANDAS_MODES = frozenset(
    {
        _BLOB_PANDAS_MODE_LAZY,
        _BLOB_PANDAS_MODE_BYTES,
        _BLOB_PANDAS_MODE_DESCRIPTIONS,
    }
)
_BLOB_ROW_ADDR_COLUMN = "_rowaddr"


def _field_metadata_value(field: pa.Field, key: str) -> Optional[bytes]:
    metadata = field.metadata
    if metadata is None:
        return None
    return metadata.get(key.encode("utf-8"))


def _is_blob_field(field: pa.Field) -> bool:
    # PyArrow moves the name of a registered extension type, such as the Blob v2
    # type of a dataset schema, from the field metadata onto the type.
    return (
        _field_metadata_value(field, "lance-encoding:blob") == b"true"
        or _field_metadata_value(field, "ARROW:extension:name") == b"lance.blob.v2"
        or (
            isinstance(field.type, pa.ExtensionType)
            and field.type.extension_name == "lance.blob.v2"
        )
    )


def _field_blob_paths(field: pa.Field, parent: str = "") -> Iterator[str]:
    segment = _format_field_path([field.name])
    field_path = f"{parent}.{segment}" if parent else segment
    if _is_blob_field(field):
        yield field_path
    elif pa.types.is_struct(field.type):
        for i in range(field.type.num_fields):
            yield from _field_blob_paths(field.type.field(i), field_path)


def _blob_paths_in_schema(schema: pa.Schema) -> list[str]:
    return [path for field in schema for path in _field_blob_paths(field)]


def _contains_blob_field(field: pa.Field) -> bool:
    if _is_blob_field(field):
        return True
    data_type = field.type
    if isinstance(data_type, pa.ExtensionType):
        return data_type.extension_name == "lance.blob.v2"
    # A struct, list or map. PyArrow 14 cannot iterate over a type.
    return any(
        _contains_blob_field(data_type.field(i)) for i in range(data_type.num_fields)
    )


def _normalize_blob_pandas_mode(
    blob_mode: str,
) -> Literal["lazy", "bytes", "descriptions"]:
    if blob_mode not in _BLOB_PANDAS_MODES:
        raise ValueError("blob_mode must be one of: 'lazy', 'bytes', 'descriptions'")
    return cast("Literal['lazy', 'bytes', 'descriptions']", blob_mode)


def _sources_from_transforms(
    output_paths: list[str],
    transforms: dict[str, str],
) -> dict[str, str]:
    result = {}
    for path in output_paths:
        segments = _parse_field_path(path)
        source_path = transforms[segments[0]]
        result[path] = (
            source_path
            if not segments[1:]
            else _format_field_path(_parse_field_path(source_path) + segments[1:])
        )
    return result


def _sources_from_direct_projection(
    output_paths: list[str],
    dataset_schema: pa.Schema,
) -> dict[str, str]:
    source_paths = set(_blob_paths_in_schema(dataset_schema))
    result = {}
    for path in output_paths:
        segments = _parse_field_path(path)
        result[path] = (
            segments[0] if len(segments) == 1 and segments[0] in source_paths else path
        )
    return result


def _blob_column_sources(
    schema: pa.Schema,
    snapshot: Dict[str, Any],
    dataset_schema: pa.Schema,
) -> dict[str, str]:
    output_paths = _blob_paths_in_schema(schema)
    transforms = dict(snapshot.get("_columns_with_transform") or ())
    if transforms:
        return _sources_from_transforms(output_paths, transforms)
    return _sources_from_direct_projection(output_paths, dataset_schema)


def _snapshot_scanner_builder(builder: "ScannerBuilder") -> Dict[str, Any]:
    """Capture Python-side scanner config needed to rebuild the scan later.

    The native scanner object does not preserve the original builder arguments.
    We need these values to recreate the same scan when `to_pandas` switches blob
    handling modes or injects `_rowaddr` for lazy blob export.
    """

    def snapshot_value(key: str, value: Any) -> Any:
        if value is None or key == "_scan_stats_callback":
            # A bound callback must still notify the caller's original object.
            return value
        if key == "_fragments":
            return tuple(value)
        if (
            key == "_fragment_slices"
            and type(value) is list
            and all(
                type(span) is tuple
                and len(span) == 3
                and type(span[0]) is type(span[1]) is type(span[2]) is int
                for span in value
            )
        ):
            # The builder stores (fragment_id, row_offset, row_count) triples.
            # Plain integer triples are immutable; only the outer list needs
            # its own copy. Other field types keep the deepcopy fallback below.
            return value.copy()
        try:
            if key == "_nearest":
                # Arrow's deepcopy copies the whole backing buffer of a slice.
                # Give the snapshot its own copy of just the selected vectors.
                memo = {}
                for query in (value["q"], value["refine_q"]):
                    if query is not None and id(query) not in memo:
                        memo[id(query)] = pa.concat_arrays([query])
                return copy.deepcopy(value, memo)
            return copy.deepcopy(value)
        except (TypeError, AttributeError):
            return value

    return {
        key: snapshot_value(key, value)
        for key, value in vars(builder).items()
        if key != "ds"
    }


def _scanner_from_snapshot(
    ds: "LanceDataset", snapshot: Dict[str, Any]
) -> "LanceScanner":
    builder = ScannerBuilder(ds)
    for key, value in snapshot.items():
        if key == "_columns" and value is not None:
            setattr(builder, key, list(value))
        elif key == "_columns_with_transform" and value is not None:
            setattr(builder, key, list(value))
        elif key == "_fragments" and value is not None:
            setattr(builder, key, list(value))
        elif key == "_orderings" and value is not None:
            setattr(builder, key, list(value))
        else:
            setattr(builder, key, value)
    return builder.to_scanner()


def _without_pagination_and_ordering(scanner: Any) -> Any:
    """Drop limit, offset, and ordering from an ordinary scan before counting.

    They shape the output without changing which rows match, and the count
    aggregate rejects them. Search scans keep them because limit can decide
    how many results are ranked.
    """
    if type(scanner) is not LanceScanner or scanner._snapshot is None:
        return scanner
    snapshot = scanner._snapshot
    output_options = ("_limit", "_offset", "_orderings")
    search_options = (
        "_nearest",
        "_minhash_query",
        "_full_text_query",
        "_search_filter",
    )
    if all(snapshot.get(key) is None for key in output_options) or any(
        snapshot.get(key) is not None for key in search_options
    ):
        return scanner
    # Clone the native scan to keep the dataset version it captured; the
    # Python dataset handle may have moved to another version since.
    return LanceScanner(
        scanner._scanner.without_pagination_and_ordering(),
        scanner._ds,
        {**snapshot, **dict.fromkeys(output_options)},
    )


def _is_null_blob_description(description: Any) -> bool:
    if description is None:
        return True
    if not isinstance(description, dict):
        return False
    if description.keys() == {"position", "size"}:
        return description["position"] == 1 and description["size"] == 0
    return False


def _blob_null_mask(table: pa.Table, path: str) -> list[bool]:
    segments = _parse_field_path(path)
    column = table.column(segments[0])
    # V2 descriptors use struct validity instead of a position/size sentinel.
    if (
        len(segments) == 1
        and pa.types.is_struct(column.type)
        and column.type.get_field_index("kind") >= 0
    ):
        return column.is_null().to_pylist()

    values = column.to_pylist()
    for segment in segments[1:]:
        values = [value.get(segment) if value is not None else None for value in values]

    return [_is_null_blob_description(value) for value in values]


def _replace_value_at_path(
    parent: Optional[Dict[str, Any]],
    segments: list[str],
    value: Any,
) -> Optional[Dict[str, Any]]:
    if parent is None:
        return None

    segment = segments[0]
    updated = dict(parent)

    if len(segments) == 1:
        updated[segment] = value
    else:
        updated[segment] = _replace_value_at_path(
            parent[segment],
            segments[1:],
            value,
        )

    return updated


def _replace_in_struct_column(
    dataframe: "pd.DataFrame",
    path: str,
    values: list[Optional[BlobFile]],
) -> None:
    segments = _parse_field_path(path)
    parent_name = segments[0]
    nested_segments = segments[1:]

    parents = dataframe[parent_name].tolist()

    dataframe[parent_name] = [
        _replace_value_at_path(parent, nested_segments, value)
        for parent, value in zip(parents, values)
    ]


def _fetch_blob_files_for_paths(
    dataset: "LanceDataset",
    table: pa.Table,
    blob_paths: list[str],
    blob_sources: dict[str, str],
    row_addrs: list[int],
) -> dict[str, list[Optional[BlobFile]]]:
    blob_files: dict[str, list[Optional[BlobFile]]] = {}
    for path in blob_paths:
        null_mask = _blob_null_mask(table, path)

        non_null_addresses = [
            row_addrs[index] for index, is_null in enumerate(null_mask) if not is_null
        ]

        fetched_blobs = (
            iter(dataset.take_blobs(blob_sources[path], addresses=non_null_addresses))
            if non_null_addresses
            else iter([])
        )

        blobs_for_path = []
        for is_null in null_mask:
            if is_null:
                blobs_for_path.append(None)
            else:
                blobs_for_path.append(next(fetched_blobs))

        blob_files[path] = blobs_for_path

    return blob_files


def _place_blob_files(
    dataframe: "pd.DataFrame",
    blob_files: dict[str, list[Optional[BlobFile]]],
    column_names: list[str],
) -> None:
    top_level: dict[str, list[Optional[BlobFile]]] = {}
    nested: dict[str, list[Optional[BlobFile]]] = {}
    for path, values in blob_files.items():
        segments = _parse_field_path(path)
        if len(segments) == 1:
            top_level[segments[0]] = values
        else:
            nested[path] = values

    for index, name in enumerate(column_names):
        if name in top_level:
            dataframe.insert(index, name, top_level[name])

    for path, values in nested.items():
        _replace_in_struct_column(dataframe, path, values)


@dataclass
class ColumnOrdering:
    """
    This class is used to define the column ordering rules for the `sort` operator.
    It allows users to specify the sorting order (ascending or descending)
    and the position of null values (first or last).
    """

    column_name: str
    ascending: bool = True
    nulls_first: bool = False


def _normalize_orderings(
    orderings: Optional[Iterable[ColumnOrdering | str]],
) -> Optional[list[ColumnOrdering]]:
    if orderings is None:
        return None
    if isinstance(orderings, str):
        raise TypeError("orderings must be a list of column names or ColumnOrdering")
    normalized = []
    for order in orderings:
        if isinstance(order, str):
            order = ColumnOrdering(order)
        if not isinstance(order, ColumnOrdering):
            raise TypeError(
                f"orderings must contain column names or ColumnOrdering. "
                f"Got {type(order)} instead."
            )
        normalized.append(order)
    return normalized


# Lance decodes the user-defined types PyArrow 16 and later use for these
# Arrow types, including inside lists, structs and maps.
_PYARROW_WRITES_ACERO_TYPES = int(pa.__version__.split(".")[0]) >= 16


def _needs_substrait_placeholder(
    t: pa.DataType, nested: bool = False, retry: bool = False
) -> bool:
    """Return True if *t* contains a type that PyArrow's substrait serializer
    or Lance's substrait decoder cannot handle.

    These require a placeholder at any nesting depth:

    * ``fixed_size_list`` — substrait has no equivalent type.
    * ``large_list``, ``duration`` and ``decimal256`` — PyArrow has no
      substrait conversion for them.
    * Arrow extension types (e.g. ``fixed_shape_tensor``) — substrait cannot
      represent them.
    * A struct whose fields carry non-``None`` metadata — substrait rejects
      such structs.  Extension types leave ``metadata={}`` on struct fields
      after a lance round-trip; ``{}`` is non-``None``.
    * ``time64("us")`` — PyArrow writes it as substrait ``time``, which Lance
      cannot decode.

    PyArrow 16 and later write unsigned integers, ``large_string``,
    ``large_binary``, ``date64``, ``time32`` and ``time64("ns")`` as Arrow's
    user-defined types, which Lance decodes at any depth. They write a
    dictionary as its value type, so the value type decides.

    Older PyArrow has no substrait conversion for these types, except for
    unsigned integers outside a list, struct or map. Nor has it one for
    timestamps, unless they are in microseconds without a time zone or in UTC.
    Outside a list, struct or map, these types only need a placeholder if *retry*
    is True. Then the filter must pass the checks in ``_serialize_expression``.
    """
    if (
        pa.types.is_fixed_size_list(t)
        or pa.types.is_large_list(t)
        or pa.types.is_duration(t)
        or pa.types.is_decimal256(t)
        or (pa.types.is_time64(t) and t.unit == "us")
    ):
        return True
    if isinstance(t, pa.lib.BaseExtensionType):
        return True
    if not _PYARROW_WRITES_ACERO_TYPES:
        if (nested or retry) and (
            pa.types.is_unsigned_integer(t)
            or pa.types.is_large_string(t)
            or pa.types.is_large_binary(t)
            or pa.types.is_date64(t)
            or pa.types.is_time32(t)
            or pa.types.is_time64(t)
        ):
            return True
        if retry and (
            pa.types.is_dictionary(t)
            or (
                pa.types.is_timestamp(t)
                and (t.unit != "us" or t.tz not in (None, "UTC"))
            )
        ):
            return True
    if pa.types.is_dictionary(t):
        return _needs_substrait_placeholder(t.value_type, nested, retry)
    if pa.types.is_struct(t):
        for i in range(t.num_fields):
            f = t.field(i)
            if f.metadata is not None:
                return True
            if _needs_substrait_placeholder(f.type, nested=True, retry=retry):
                return True
    if pa.types.is_list(t):
        return _needs_substrait_placeholder(t.value_type, nested=True, retry=retry)
    if pa.types.is_map(t):
        return any(
            _needs_substrait_placeholder(child, nested=True, retry=retry)
            for child in (t.key_type, t.item_type)
        )
    return False


def _bind_for_old_pyarrow(t: pa.DataType) -> pa.DataType:
    """Replace types in *t* that PyArrow before 16 cannot write to substrait with
    ones it can, also inside structs. Lance evaluates the filter with the stored
    column types, so this does not change the result."""
    if pa.types.is_large_string(t):
        return pa.string()
    if pa.types.is_large_binary(t):
        return pa.binary()
    if pa.types.is_timestamp(t):
        return pa.timestamp("us", t.tz)
    if pa.types.is_dictionary(t):
        values = _bind_for_old_pyarrow(t.value_type)
        return pa.dictionary(t.index_type, values, t.ordered)
    if pa.types.is_struct(t):
        fields = [t.field(i) for i in range(t.num_fields)]
        return pa.struct([f.with_type(_bind_for_old_pyarrow(f.type)) for f in fields])
    return t


def _reject_null_large_literal(expression: pa.compute.Expression) -> bool:
    """Raise if *expression* has a null ``large_string`` or ``large_binary``
    literal. PyArrow crashes the process when it casts one to another type, and
    Lance cannot decode one that is not cast.

    Return False if the literals of *expression* cannot be read."""
    # The pickled form is a record batch with a column for each literal. Printing
    # the expression instead can crash before PyArrow 16.
    try:
        pickled = expression.__reduce__()[1][0]
    except pa.ArrowNotImplementedError:
        # Such as a column given by its position
        return False
    for literal in pa.ipc.open_file(pickled).get_batch(0).columns:
        if literal.null_count and (
            pa.types.is_large_string(literal.type)
            or pa.types.is_large_binary(literal.type)
        ):
            raise ValueError(
                f"Filters do not support a null {literal.type} value. "
                "Use is_null() to select nulls."
            )
    return True


def _bind_nanoseconds_as_microseconds(t: pa.DataType) -> pa.DataType:
    """Replace ``timestamp("ns")`` in *t* with ``timestamp("us")``, also inside
    structs."""
    if pa.types.is_timestamp(t) and t.unit == "ns":
        return pa.timestamp("us", t.tz)
    if pa.types.is_struct(t):
        fields = [t.field(i) for i in range(t.num_fields)]
        return pa.struct(
            [f.with_type(_bind_nanoseconds_as_microseconds(f.type)) for f in fields]
        )
    return t


def _bind_dates_as_microseconds(t: pa.DataType) -> pa.DataType:
    """Replace ``date32`` and ``date64`` in *t* with ``timestamp("us")``, also
    inside structs."""
    if pa.types.is_date(t):
        return pa.timestamp("us")
    if pa.types.is_struct(t):
        fields = [t.field(i) for i in range(t.num_fields)]
        return pa.struct(
            [f.with_type(_bind_dates_as_microseconds(f.type)) for f in fields]
        )
    return t


def _widen_for_substrait(
    t: pa.DataType, decode_dictionaries: bool = False
) -> pa.DataType:
    """Return the type to bind a column of type *t* as when PyArrow would
    otherwise cast the column to compare it with a literal.

    The result holds every value of *t*, except for ``uint64`` values above the
    ``int64`` range. That only limits which literals PyArrow accepts, because
    Lance evaluates the filter with the stored column types.

    With *decode_dictionaries*, a dictionary of strings, binary values or
    integers is bound as a plain column of those values, so that comparing it
    with a literal needs no cast. A float column is bound as an empty struct,
    which only a null check accepts.
    """
    if decode_dictionaries and pa.types.is_dictionary(t):
        values = t.value_type
        # Lance cannot plan a comparison on a dictionary of booleans, and floats
        # would need their own checks for NaN and signed zero.
        if (
            pa.types.is_integer(values)
            or pa.types.is_string(values)
            or pa.types.is_large_string(values)
            or pa.types.is_binary(values)
            or pa.types.is_large_binary(values)
        ):
            return _widen_for_substrait(values)
    if decode_dictionaries and pa.types.is_floating(t):
        # Lance orders NaN above every number, so `col > 1.0` selects it, while
        # PyArrow leaves it out.
        return pa.struct([])
    if pa.types.is_integer(t):
        return pa.int64()
    if pa.types.is_float32(t):
        return pa.float64()
    if pa.types.is_fixed_size_binary(t):
        return pa.binary()
    if pa.types.is_struct(t):
        fields = [t.field(i) for i in range(t.num_fields)]
        return pa.struct(
            [
                f.with_type(_widen_for_substrait(f.type, decode_dictionaries))
                for f in fields
            ]
        )
    return t


# Substrait functions that return the same result when a column operand is bound
# as a wider type that holds the same values.
_WIDENING_SAFE_FUNCTIONS = frozenset(
    {
        "and",
        "equal",
        "gt",
        "gte",
        "is_nan",
        "is_not_null",
        "is_null",
        "lt",
        "lte",
        "not",
        "not_equal",
        "or",
    }
)


def _substrait_functions(message: bytes) -> set[str]:
    """Return the names of the functions a Substrait ``ExtendedExpression`` uses.

    PyArrow does not expose the functions of an expression, and Lance does not
    depend on the Substrait protobuf classes, so read the declarations directly.
    """
    # ExtendedExpression.extensions -> SimpleExtensionDeclaration
    # .extension_function -> ExtensionFunction.name
    names = _protobuf_children(message, 2, 3, 3)
    # A name may carry a signature, as in "add:fp32_fp32".
    return {name.decode().split(":")[0] for name in names}


def _substrait_only_calls_functions(message: bytes) -> bool:
    """Return True if a Substrait ``ExtendedExpression`` is made only of columns,
    literals other than floats, and function calls.

    PyArrow writes ``isin`` and ``if_else`` as other kinds of expression, which
    ``_substrait_functions`` does not report.
    """
    # ExtendedExpression.referred_expr -> ExpressionReference.expression
    expressions = _protobuf_children(message, 3, 1)
    if not expressions:
        return False
    while expressions:
        expression = expressions.pop()
        kinds = [number for number, _ in _protobuf_bytes_fields(expression)]
        # Expression.literal, .selection and .scalar_function
        if not kinds or any(kind not in (1, 2, 3) for kind in kinds):
            return False
        # FieldReference.expression: a field of a computed struct, which Lance
        # cannot decode
        if _protobuf_children(expression, 2, 3):
            return False
        # Literal.fp32 and .fp64: Lance also compares a NaN literal differently
        if any(_protobuf_children(expression, 1, number) for number in (10, 11)):
            return False
        # ScalarFunction.arguments -> FunctionArgument.value
        expressions += _protobuf_children(expression, 3, 4, 3)
        # ScalarFunction.args, which FunctionArgument replaced
        expressions += _protobuf_children(expression, 3, 2)
    return True


def _protobuf_children(message: bytes, *path: int) -> list[bytes]:
    """Return the content of every field reached by following the field numbers
    in *path* down from *message*."""
    messages = [message]
    for field_number in path:
        messages = [
            value
            for message in messages
            for number, value in _protobuf_bytes_fields(message)
            if number == field_number
        ]
    return messages


def _protobuf_bytes_fields(message: bytes) -> Iterator[tuple[int, bytes]]:
    """Yield the number and content of each protobuf field that is not a varint."""
    position = 0

    def varint() -> int:
        nonlocal position
        value = shift = 0
        while True:
            byte = message[position]
            position += 1
            value |= (byte & 0x7F) << shift
            if byte < 0x80:
                return value
            shift += 7

    while position < len(message):
        tag = varint()
        wire_type = tag & 7
        if wire_type == 0:
            varint()
            continue
        # fixed64, fixed32 or length-delimited
        size = 8 if wire_type == 1 else 4 if wire_type == 5 else varint()
        yield tag >> 3, message[position : position + size]
        position += size


def _substrait_bindable_field(
    field: pa.Field,
    index: int,
    nested: bool = False,
    named: bool = False,
    retry: bool = False,
) -> pa.Field:
    """Return *field*, or a placeholder in its position, for binding a filter.

    Inside a struct, only the fields that need a placeholder are replaced, so
    filters can still name the other fields of the struct. *nested* is True
    for a field inside a struct.

    A filter cannot refer to a placeholder, unless *named* is True. Then the
    placeholder is an empty struct with the name of the field, which only a null
    check accepts. See ``_needs_substrait_placeholder`` for *retry*.
    """
    if not _needs_substrait_placeholder(field.type, nested, retry):
        return field
    if pa.types.is_struct(field.type):
        # Field metadata does not affect a filter, and Substrait rejects it.
        children = [
            _substrait_bindable_field(
                field.type.field(i).remove_metadata(), i, True, named, retry
            )
            for i in range(field.type.num_fields)
        ]
        struct_type = pa.struct(children)
        if not _needs_substrait_placeholder(struct_type, nested, retry):
            return field.with_type(struct_type)
    if named:
        return pa.field(field.name, pa.struct([]))
    return pa.field(f"__unlikely_name_placeholder_{index}", pa.int8())


def _decoded_schema(fields: Iterable[pa.Field], replace_types: bool) -> pa.Schema:
    """Return the schema that binds dictionaries as their values, and columns that
    need a placeholder as one that a null check accepts. If *replace_types* is True,
    this includes the types that PyArrow before 16 cannot write to substrait."""
    if replace_types:
        fields = [f.with_type(_bind_for_old_pyarrow(f.type)) for f in fields]
    return pa.schema(
        [
            _substrait_bindable_field(
                field.with_type(
                    _widen_for_substrait(
                        _bind_nanoseconds_as_microseconds(field.type),
                        decode_dictionaries=True,
                    )
                ),
                i,
                named=True,
                retry=replace_types,
            )
            for i, field in enumerate(fields)
        ]
    )


def _serialize_expression(
    expression: pa.compute.Expression, schema: pa.Schema
) -> bytes:
    from pyarrow.substrait import serialize_expressions

    literals_checked = _reject_null_large_literal(expression)
    # Keep each field's position so Substrait references still resolve against
    # the stored schema when PyArrow cannot serialize an unrelated field's type.
    scalar_schema = pa.schema(
        [_substrait_bindable_field(field, i) for i, field in enumerate(schema)]
    )
    try:
        serialized = serialize_expressions([expression], ["my_filter"], scalar_schema)
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError) as err:
        # PyArrow converts a literal compared with a timestamp("ns") column to
        # nanoseconds, which it cannot write to Substrait. Bind these columns in
        # microseconds so the literal stays in microseconds. Lance evaluates the
        # filter with the stored column types, so no column value is rounded, and
        # PyArrow still rejects a literal that microseconds cannot hold.
        us_schema = pa.schema(
            [
                field.with_type(_bind_nanoseconds_as_microseconds(field.type))
                for field in scalar_schema
            ]
        )
        # Comparing a column with a literal of a wider type, such as a uint8
        # column with a Python int, makes PyArrow cast the column, and its
        # Substrait serializer rejects that cast. Bind such columns as the wider
        # type so no cast is needed.
        wide_schema = pa.schema(
            [field.with_type(_widen_for_substrait(field.type)) for field in us_schema]
        )
        serialized = None
        if us_schema != scalar_schema:
            try:
                serialized = serialize_expressions(
                    [expression], ["my_filter"], us_schema
                )
            except pa.ArrowException:
                pass
        if serialized is None:
            try:
                serialized = serialize_expressions(
                    [expression], ["my_filter"], wide_schema
                )
            except pa.ArrowException:
                # PyArrow also casts a dictionary column to compare it. A column
                # that needs a placeholder can still be checked for nulls.
                # Without the check for null literals, old PyArrow could crash on
                # a replaced type.
                replace_types = literals_checked and not _PYARROW_WRITES_ACERO_TYPES
                decoded_schema = _decoded_schema(schema, replace_types)
                try:
                    serialized = serialize_expressions(
                        [expression], ["my_filter"], decoded_schema
                    )
                except pa.ArrowException:
                    # PyArrow casts a date column to compare it with a datetime. Try
                    # this last: Lance cannot compare a date with a timestamp outside
                    # the years 1678 to 2261.
                    dates_schema = _decoded_schema(
                        (
                            field.with_type(_bind_dates_as_microseconds(field.type))
                            for field in schema
                        ),
                        replace_types,
                    )
                    if dates_schema == decoded_schema:
                        raise err
                    try:
                        serialized = serialize_expressions(
                            [expression], ["my_filter"], dates_schema
                        )
                    except pa.ArrowException:
                        raise err
                # Lance and PyArrow differ on `isin` with a float list and large
                # integers, on `if_else` with a null condition, and on NaN. Keep
                # rejecting them here, so that a filter does not select, or
                # delete, rows that PyArrow leaves out.
                if not _substrait_only_calls_functions(bytes(serialized)):
                    raise err
            # Wider columns do not change what a comparison returns, but they do
            # change the result of arithmetic: PyArrow would widen the other
            # operand of `float32 + float32` as well.
            if not _substrait_functions(bytes(serialized)) <= _WIDENING_SAFE_FUNCTIONS:
                raise err
    if isinstance(serialized, memoryview):
        return serialized.tobytes()
    try:
        return serialized.to_pybytes()
    except AttributeError:
        raise TypeError(
            f"serialize_expressions returned unexpected type {type(serialized)}"
        )


def serialize_row_addrs(addrs: Iterable[int]) -> bytes:
    """Encode logical row IDs for ``row_addr_allowlist`` or ``row_addr_blocklist``.

    Use ``_rowid`` values from the dataset version being scanned. With stable
    row IDs enabled, these can differ from physical addresses (``_rowaddr``).
    An empty allowlist selects no rows. An empty blocklist excludes no rows.

    >>> import lance
    >>> import pyarrow as pa
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as uri:
    ...     ds = lance.write_dataset(pa.table({"id": [10, 20, 30]}), uri)
    ...     ids = ds.to_table(with_row_id=True)["_rowid"].to_pylist()
    ...     allowed = lance.serialize_row_addrs(ids[::2])
    ...     ds.to_table(row_addr_allowlist=allowed)["id"].to_pylist()
    [10, 30]
    """
    return _serialize_row_addrs(list(addrs))


def scan_partial_state(
    uri: str,
    state: bytes,
    columns: List[str],
    filter: Optional[str] = None,
    *,
    storage_options: Optional[Dict[str, str]] = None,
    base_store_params: Optional[Dict[str, Dict[str, str]]] = None,
    session: Optional[Session] = None,
    batch_size: Optional[int] = None,
    batch_readahead: Optional[int] = None,
    fragment_readahead: Optional[int] = None,
    io_buffer_size: Optional[int] = None,
    late_materialization: Optional[bool | List[str]] = None,
    scan_stats_callback: Optional[Callable[[ScanStatistics], None]] = None,
) -> pa.RecordBatchReader:
    """Read a split encoded by :meth:`LanceDataset.serialize_partial_state`.

    Experimental. The worker reads the encoded snapshot without downloading
    the full manifest and returns the rows that ``fragment_slices=split``
    would return from a scanner with the same columns and filter.

    Known limits:

    - The split does not carry a row ID mask.
    - Filters do not use scalar indices.
    - Tasks that share a ``session`` cache the metadata of data files, as
      full opens of the table do. Deletion files, row ID sequences and the
      partial manifest are not cached.
    - The state is valid only for the same Lance version and is not a stable
      format. The caller must send it to the table it came from.
    - ``_rowoffset`` counts rows in fragments outside the state, so it is
      rejected in ``columns`` and ``filter``.

    Parameters
    ----------
    uri : str
        URI of the table the state came from.
    state : bytes
        Bytes from :meth:`LanceDataset.serialize_partial_state`.
    columns : list of str
        The planning scanner's columns.
    filter : str, optional
        The planning scanner's SQL filter.
    storage_options : dict, optional
        Options for the object store, as in :func:`lance.dataset`.
    base_store_params : dict of str to dict, optional
        Object store parameters for registered bases, as in :func:`lance.dataset`.
    session : lance.Session, optional
        Supplies the object store registry and the data file metadata cache
        shared with other tasks and full opens. Without it, nothing is cached.
    batch_size, batch_readahead, fragment_readahead, io_buffer_size : int, optional
        As in :meth:`LanceDataset.scanner`.
    late_materialization : bool or list of str, optional
        As in :meth:`LanceDataset.scanner`. Column names are resolved against
        the encoded snapshot.
    scan_stats_callback : callable, optional
        Called with the :class:`ScanStatistics` of this scan when it completes.

    Returns
    -------
    reader : pa.RecordBatchReader

    Raises
    ------
    ValueError
        If ``state`` cannot be decoded or comes from another Lance version.
    NotImplementedError
        If ``columns`` or ``filter`` refers to ``_rowoffset``.

    Examples
    --------
    >>> import lance
    >>> import pyarrow as pa
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as uri:
    ...     data = pa.table({"id": range(6), "label": [0, 1, 2] * 2})
    ...     ds = lance.write_dataset(data, uri)
    ...     [split] = ds.scanner(columns=["id"], filter="label = 2").plan_splits()
    ...     state = ds.serialize_partial_state(split)
    ...     # On a worker, without opening the dataset:
    ...     reader = lance.scan_partial_state(
    ...         uri, state, ["id"], "label = 2", batch_size=1024
    ...     )
    ...     reader.read_all()["id"].to_pylist()
    [2, 5]
    """
    return _scan_partial_state(
        uri,
        state,
        columns,
        filter,
        storage_options=storage_options,
        base_store_params=base_store_params,
        session=session,
        batch_size=batch_size,
        batch_readahead=batch_readahead,
        fragment_readahead=fragment_readahead,
        io_buffer_size=io_buffer_size,
        late_materialization=late_materialization,
        scan_stats_callback=scan_stats_callback,
    )


def _cast_list_query_values(
    query: pa.ListArray | pa.LargeListArray, target: pa.DataType
) -> pa.Array:
    # A list slice still references child values before and after its visible rows.
    offsets = query.offsets
    start = offsets[0].as_py()
    values = query.values.slice(start, offsets[-1].as_py() - start)
    return type(query).from_arrays(
        pc.subtract(offsets, offsets[0]),
        _cast_query_array(values, target.value_type),
        type=target,
        mask=query.is_null() if query.null_count else None,
    )


def _cast_query_array(query: pa.Array, target: pa.DataType) -> pa.Array:
    try:
        return query.cast(target)
    except pa.ArrowNotImplementedError:
        # Older Arrow versions lack Float16 widening kernels. Keep all
        # other casts in Arrow, including its checks for integer queries.
        if isinstance(query, (pa.ListArray, pa.LargeListArray)):
            if (
                query.type.value_type != pa.float16()
                or target.value_type != pa.float32()
            ):
                raise
            return _cast_list_query_values(query, target)
        if query.type != pa.float16() or target not in (pa.float32(), pa.float64()):
            raise

    # NumPy represents null Float16 values as NaNs. Restore the Arrow mask
    # rather than treating a valid NaN as a missing coordinate.
    mask = query.is_null().to_numpy(zero_copy_only=False) if query.null_count else None
    with np.errstate(invalid="ignore"):
        dtype = np.float64 if target == pa.float64() else np.float32
        values = query.to_numpy(zero_copy_only=False).astype(dtype)
    return pa.array(values, mask=mask)


def _cast_query_batch(
    query: pa.ListArray | pa.LargeListArray | pa.FixedSizeListArray,
    value_field: pa.Field,
) -> tuple[pa.Array, int]:
    if isinstance(query, pa.FixedSizeListArray):
        dim = query.type.list_size
        if query.type.value_type == value_field.type:
            return query, dim
        # The child array includes values outside the query slice.
        values = query.values.slice(query.offset * dim, len(query) * dim)
        values = _cast_query_array(values, value_field.type)
        null_count = query.null_count
        validity = query.is_valid().buffers()[1] if null_count else None
        result = pa.Array.from_buffers(
            pa.list_(value_field, dim),
            len(query),
            [validity],
            null_count=null_count,
            children=[values],
        )
        return result, dim
    dim = query.offsets[1].as_py() - query.offsets[0].as_py() if len(query) else 0
    query_type = (
        pa.large_list(value_field)
        if isinstance(query, pa.LargeListArray)
        else pa.list_(value_field)
    )
    if pa.types.is_float64(value_field.type) and pa.types.is_integer(
        query.type.value_type
    ):
        return _cast_list_query_values(query, query_type), dim
    return _cast_query_array(query, query_type), dim


def _coerce_query_vector(
    query: QueryVectorLike, *, target_element_type: Optional[pa.DataType] = None
) -> tuple[pa.Array, int]:
    if isinstance(query, pa.ChunkedArray):
        query = query.combine_chunks()
    if isinstance(query, pa.FixedShapeTensorArray) and len(query.type.shape) == 1:
        query = query.storage

    # Int8 vector columns only accept Int8 queries. Their values are cast to Int8
    # from the input's own precision, so that a safe cast rejects a fractional or
    # out-of-range value that rounding to Float32 would hide.
    is_int8_target = target_element_type is not None and pa.types.is_int8(
        target_element_type
    )

    # Keep doubles for Float64 columns: a Float32 query is accepted by the
    # scanner but widening it again cannot recover the original coordinates.
    is_float64_target = target_element_type is not None and pa.types.is_float64(
        target_element_type
    )
    query_float_type = pa.float64() if is_float64_target else pa.float32()

    if isinstance(query, (pa.ListArray, pa.LargeListArray, pa.FixedSizeListArray)):
        value_type = query.type.value_type
        if not (
            pa.types.is_floating(value_type)
            or pa.types.is_integer(value_type)
            or pa.types.is_null(value_type)
        ):
            raise TypeError(f"Query vectors must contain numbers, got {value_type}")
        value_field = query.type.value_field
        if value_type != target_element_type:
            value_field = value_field.with_type(
                target_element_type if is_int8_target else pa.float32()
            )
        try:
            return _cast_query_batch(query, value_field)
        except pa.ArrowInvalid:
            if not (is_float64_target and pa.types.is_integer(value_type)):
                raise
        # Keep compact query snapshots when Float32 can represent every integer.
        # Larger integers may still fit in the Float64 search column.
        return _cast_query_batch(query, value_field.with_type(pa.float64()))

    # Convert nested Python inputs to a ListArray.
    first = None
    if hasattr(query, "__getitem__") and hasattr(query, "__len__") and len(query):
        if _check_for_pandas(query) and isinstance(query, pd.Series):
            first = query.iloc[0]
        else:
            first = query[0]
    if isinstance(first, (list, tuple, pa.Array)) or (
        _check_for_numpy(first) and isinstance(first, np.ndarray)
    ):
        dim = len(first)
        if (
            type(query) is list
            and not is_int8_target
            and dim > 0
            and all(type(row) is list and len(row) == dim for row in query)
        ):
            # Build the list array directly instead of converting each row twice.
            return pa.array(
                query, type=pa.list_(query_float_type), from_pandas=True
            ), dim
        if (
            _check_for_numpy(query)
            and (type(query) is np.ndarray or type(query) is np.memmap)
            and query.ndim == 2
            and (
                query.dtype == np.int8
                if is_int8_target
                else query.dtype in (np.float16, np.float32)
                or (query.dtype == np.float64 and query.flags.c_contiguous)
            )
            and dim > 0
            # The Arrow cast advances its int32 offset once past the last row.
            and query.size + dim <= np.iinfo(np.int32).max
        ):
            if is_int8_target:
                # Already exact. Flatten in row order and own the query data.
                values = pa.array(query.flatten())
            elif query.dtype == np.float64 and not is_float64_target:
                # Narrow in Arrow like a single query. A NumPy cast can raise
                # under strict error settings. Only flatten doubles without a copy.
                values = pa.array(
                    query.reshape(-1), type=query_float_type, from_pandas=True
                )
            else:
                # PyArrow 14 cannot widen float16. Copy even when the dtype is
                # unchanged so later writes cannot change the query.
                dtype = np.float64 if is_float64_target else np.float32
                values = pa.array(
                    query.astype(dtype, order="C").reshape(-1), from_pandas=True
                )
            vectors = pa.FixedSizeListArray.from_arrays(values, dim)
            return vectors.cast(pa.list_(values.type)), dim
        multivector_query = []
        for q in query:
            if len(q) != dim:
                raise ValueError(
                    "All query vectors must have the same length, "
                    f"but got {dim} and {len(q)}"
                )
            multivector_query.append(
                _coerce_query_vector(q, target_element_type=target_element_type)[0]
            )
        value_type = multivector_query[0].type if multivector_query else pa.float32()
        query = pa.array(multivector_query, type=pa.list_(value_type))
        return (query, dim)

    if isinstance(query, pa.Scalar):
        if isinstance(query, pa.ExtensionScalar):
            # If it's an extension scalar then convert to storage
            query = query.value
        if isinstance(
            query.type, (pa.ListType, pa.LargeListType, pa.FixedSizeListType)
        ):
            query = query.values
    elif isinstance(query, (list, tuple)):
        query_type = None if is_int8_target else query_float_type
        query = pa.array(query, type=query_type, from_pandas=True)
    elif _check_for_numpy(query) and isinstance(query, np.ndarray):
        query = np.array(query).astype("float64")  # workaround for GH-608
        query_type = pa.float64() if is_int8_target else query_float_type
        query = pa.FloatingPointArray.from_pandas(query, type=query_type)
    elif not isinstance(query, pa.Array):
        try:
            query = pa.array(query)
        except:  # noqa: E722
            raise TypeError(
                "Query vectors should be an array of floats, "
                f"got {type(query)} which we cannot coerce to a "
                "float array"
            )

    # At this point `query` should be an arrow array
    if not isinstance(query, pa.FloatingPointArray):
        if not pa.types.is_integer(query.type):
            raise TypeError(
                "query vector must be list-like or pa.FloatingPointArray "
                f"but received {query.type}"
            )
        if not is_int8_target:
            query = query.cast(query_float_type)
    elif (
        target_element_type is not None
        and not is_int8_target
        and query.type != target_element_type
    ):
        # Arrow arrays and Series keep their own precision up to here, and the
        # scanner only converts Float32 queries to the column's element type.
        query = _cast_query_array(query, query_float_type)

    if is_int8_target:
        query = query.cast(target_element_type)

    return (query, len(query))


def _cast_query_to_element_type(query: pa.Array, element_type: pa.DataType) -> pa.Array:
    """Cast a single query vector to the exact element type of a vector column.

    ``ScannerBuilder.nearest`` queries get this cast in Rust. Vector search filters
    reach the distance kernels as they are, and those reject any other type.
    """
    if query.type == element_type:
        return query
    if pa.types.is_float16(element_type):
        # Older PyArrow versions cannot cast to float16.
        values = query.to_numpy(zero_copy_only=False).astype(np.float16)
        return pa.array(values, type=element_type)
    if pa.types.is_uint8(element_type):
        # ``nearest`` drops the fraction of a query on a UInt8 column.
        return pc.trunc(query).cast(element_type)
    if pa.types.is_floating(element_type):
        return _cast_query_array(query, element_type)
    return query


def _build_vector_search_query(
    column: str,
    q,
    *,
    dataset: Optional["LanceDataset"] = None,
    k: Optional[int] = None,
    metric: Optional[str] = None,
    nprobes: Optional[int] = None,
    minimum_nprobes: Optional[int] = None,
    maximum_nprobes: Optional[int] = None,
    refine_factor: Optional[int] = None,
    quantized_refine_factor: Optional[int] = None,
    use_index: bool = True,
    ef: Optional[int] = None,
    query_parallelism: Optional[int] = None,
    approx_mode: Literal["fast", "normal", "accurate"] = "normal",
    distance_range: Optional[tuple[Optional[float], Optional[float]]] = None,
    search_effort: Optional[float] = None,
    refine_column: Optional[str] = None,
    refine_q: Optional[QueryVectorLike] = None,
    refine_metric: Optional[str] = None,
    warp_imputation_rank: Optional[int] = None,
    rq_graph_scoring: Literal["multi_bit", "one_bit_rerank"] = "multi_bit",
) -> dict:
    """Configure nearest neighbor search.

    Parameters
    ----------
    column: str
        The name of the vector column to search.
    q: QueryVectorLike
        The query vector. For fixed-size vector columns, this may be a 2-D
        array-like or an Arrow list, large-list, or fixed-size-list array of query
        vectors. Arrow arrays of one-dimensional fixed-shape tensors are also
        accepted. Arrow inputs may be chunked. Arrow and pandas inputs keep a
        matching element type. Mismatched types are cast to Int8 for Int8 columns
        and normally to Float32 for other columns. On Float64 columns, integers
        outside Float32's exact range use a checked Float64 cast.
        Python lists and NumPy arrays retain double precision on Float64 columns.
        Batch queries return up to ``k`` rows per query vector and include a
        non-null Int32 ``query_index`` as the first output column.
        Flattened 1-D inputs whose length is a multiple of the vector dimension are
        rejected. Datasets with an existing ``query_index`` column cannot be used for
        batch search. When ``use_index`` is true and a vector index is available,
        each query vector is searched through the index path; otherwise the flat batch
        path is used.
    k: int, optional
        The number of nearest neighbors to return.
    metric: str, optional
        The distance metric to use (e.g., "L2", "cosine", "dot", "hamming").
    nprobes: int, optional
        The number of partitions to search, setting both the minimum and maximum.
    minimum_nprobes: int, optional
        The minimum number of partitions to search.
    maximum_nprobes: int, optional
        The maximum number of partitions to search per index segment. This bounds
        both initial and later probing without disabling Auto probing.
    refine_factor: int, optional
        The refine factor for the search.
    quantized_refine_factor: int, optional
        Use stored IVF_RQ or SQ8 data without reading indexed original vectors.
        IVF_RQ overfetches this many one-bit candidates per result and reranks
        with its most accurate stored RQ data. IVF_SQ uses its native eight-bit
        scan directly. IVF_HNSW_SQ expands the graph candidate pool and reuses
        graph search distances at the native eight-bit precision. Explicit ``ef``
        must cover ``k * quantized_refine_factor * refine_factor`` (missing factors
        are 1). Its default grows with that budget. The factor must be positive.
        Bounds apply before truncation. Exact refinement remains optional and
        reads original vectors, as do unindexed fragments and stale overlays.
        Legacy indices, other quantizers and multivectors are unsupported.
    use_index: bool, default True
        Whether to use the index for the search.
    ef: int, optional
        Beam width for HNSW search. Defaults to ``1.5 * k * refine_factor``,
        with a partition-size dependent floor, up to 256 for million-row graphs.
        IVF_HNSW_SQ quantized refinement includes ``quantized_refine_factor``
        in the candidate budget before applying the floor.
    query_parallelism: int, optional
        Maximum partition-search concurrency for a single vector query.
        The default is 0. Value 0 uses the automatic policy, which currently
        maps to the single-worker sequential path. Value -1 uses the CPU pool
        size. Value 1 uses the single-worker sequential path. Values >= 2 use
        the partition-parallel path and are clamped to the CPU pool size.
    search_effort: float, optional
        Initial IVF search budget, a finite value in [0, 1]. None resolves
        to 0.5, preserving Auto. Zero starts at the caller minimum (at least one
        available partition); one starts at all available partitions, subject
        to maximum_nprobes. For L2, cosine and dot with k <= 100000, efforts
        0.1, 0.25 and 0.5 target 80%, 90% and 95% mean partition-routing recall,
        respectively. Intermediate budgets interpolate geometrically between
        these anchors. These empirical targets do not guarantee end-to-end
        Recall@k. Larger k extrapolates the float-metric probe budgets.
        Later expansion to find enough candidates is unchanged. This is
        independent of approx_mode, ef and refinement, and is not a recall
        guarantee. When supplied, effort ignores nprobes, including an explicit
        0.5. With None, an explicitly supplied nprobes remains effective.
    approx_mode: {"fast", "normal", "accurate"}, default "normal"
        Controls the speed / accuracy tradeoff for approximate vector search
        when supported by the selected index. This currently affects
        RQ-quantized indexes (such as IVF_RQ) and HNSW sub-index searches
        that exclude rows (for example through a prefilter or deletions),
        where ``fast`` enables the ACORN traversal. Other index types ignore
        this setting. ``fast`` favors lower latency and may reduce recall,
        ``normal`` uses the default balance, and ``accurate`` favors higher
        recall and may increase latency.
    distance_range: tuple[Optional[float], Optional[float]], optional
        A tuple of (lower_bound, upper_bound) to filter results by distance.
        Both bounds are optional. The lower bound is inclusive and the upper
        bound is exclusive, so (0.0, 1.0) keeps distances d where
        0.0 <= d < 1.0, (None, 0.5) keeps d < 0.5, and (0.5, None) keeps d >= 0.5.
        In a cosine multivector query, remove all-zero vectors first. Depending on
        the index, each one adds 1 to the distance or the search returns no rows.

        Without ``refine_factor``, an RQ index (such as IVF_RQ) compares and
        returns estimated distances, which can be negative even for L2 and
        cosine, with or without a range. For these metrics a lower bound of zero
        or less excludes no row of an RQ index, not even one whose estimate is
        below it, because no exact distance is.
    refine_column, refine_q, refine_metric: optional
        Supply all three to rerank ``k * refine_factor`` coarse candidates
        using another Float32 fixed-size vector column. ``refine_q`` must
        match that column's dimension and the number of coarse queries.
        Requires an explicit positive ``refine_factor``. Final ``_distance``
        and ``distance_range`` use ``refine_metric``. With ``use_index=False``,
        coarse TopM still precedes refinement. Query filters are unsupported;
        scalar filters retain their usual prefilter/postfilter behavior.
    warp_imputation_rank: int, optional
        Most callers should leave it unset. Indexed multivector
        (late-interaction) search uses `WARP <https://arxiv.org/abs/2501.17788>`_
        when every index segment supports it (IVF_FLAT, IVF_PQ, IVF_SQ and IVF_RQ,
        but not HNSW sub-indices or the legacy IVF_PQ format) and XTR otherwise,
        which ignores this setting. WARP probes partitions per query token, 32 by
        default, scores every token in them, and estimates the scores of the rest
        from the centroids. ``nprobes``, ``minimum_nprobes``, ``maximum_nprobes``
        and ``search_effort`` set the partitions as for IVF search, except that a
        ``maximum_nprobes`` set alone is the count WARP probes, since it never
        expands its search. More partitions trade latency for recall.

        When none of a document's tokens is in the partitions a query token
        probed, WARP cannot compute that token's similarity to the document, so it
        imputes the similarity of roughly the ``warp_imputation_rank``-th most
        similar token in the whole index, estimated from the centroids and
        partition sizes; 0 imputes 0. The default follows the WARP reference
        implementation: ``floor(sqrt(8 * N) / 1000) * 1000`` for ``N`` indexed
        tokens in up to 65,536 partitions (so 0 below 125,000 tokens), and 50,000,
        or 100,000 when ``k`` exceeds 100, beyond that. It is not a latency knob:
        it reads no extra data. Larger values impute lower similarities, so
        documents that only some query tokens observe rank lower.
    rq_graph_scoring: {"multi_bit", "one_bit_rerank"}, default "multi_bit"
        How an IVF_HNSW_RQ graph search scores the nodes it visits. Other index
        types ignore this setting. ``multi_bit`` scores every visited node with
        the full multi-bit RQ codes. ``one_bit_rerank`` walks the graph with
        the 1-bit sign codes and rescores only the ``ef`` finalists with the
        full codes, which is faster but can lower recall at a given ``ef``.

    Returns
    -------
    ScannerBuilder
        The scanner builder for method chaining.
    """
    vector_type = None
    if dataset is not None:
        lance_field = dataset._ds.lance_schema.field_case_insensitive(column)
        if lance_field is None:
            raise ValueError(f"Embedding column {column} is not in the dataset")

        column_field = lance_field.to_arrow()
        column_type = column_field.type
        if hasattr(column_type, "storage_type"):
            column_type = column_type.storage_type
        if pa.types.is_fixed_size_list(column_type):
            vector_type = column_type
        elif pa.types.is_list(column_type) and pa.types.is_fixed_size_list(
            column_type.value_type
        ):
            vector_type = column_type.value_type
        else:
            raise TypeError(
                f"Query column {column} must be a vector. Got {column_field.type}."
            )

    q, q_dim = _coerce_query_vector(
        q,
        target_element_type=vector_type.value_type if vector_type is not None else None,
    )
    refine_args = (refine_column, refine_q, refine_metric)
    if any(value is not None for value in refine_args):
        if not all(value is not None for value in refine_args):
            raise ValueError(
                "refine_column, refine_q, and refine_metric must be provided together"
            )
        refine_q, _ = _coerce_query_vector(cast("QueryVectorLike", refine_q))

    if (
        vector_type is not None
        # `is_nested` does not know fixed-size lists before PyArrow 16.
        and not (pa.types.is_nested(q.type) or pa.types.is_fixed_size_list(q.type))
        and q_dim != vector_type.list_size
    ):
        raise ValueError(
            f"Query vector size {q_dim} does not match index column size "
            f"{vector_type.list_size}"
        )

    if k is not None and int(k) <= 0:
        raise ValueError(f"Nearest-K must be > 0 but got {k}")
    if search_effort is None and nprobes is not None and int(nprobes) <= 0:
        raise ValueError(f"Nprobes must be > 0 but got {nprobes}")
    if minimum_nprobes is not None and int(minimum_nprobes) < 0:
        raise ValueError(f"Minimum nprobes must be >= 0 but got {minimum_nprobes}")
    if maximum_nprobes is not None and int(maximum_nprobes) < 0:
        raise ValueError(f"Maximum nprobes must be >= 0 but got {maximum_nprobes}")

    if (
        minimum_nprobes is not None
        and maximum_nprobes is not None
        and minimum_nprobes > maximum_nprobes
    ):
        raise ValueError("minimum_nprobes must be <= maximum_nprobes")
    if refine_factor is not None and int(refine_factor) < 1:
        raise ValueError(f"Refine factor must be 1 or more got {refine_factor}")
    if quantized_refine_factor is not None and int(quantized_refine_factor) < 1:
        raise ValueError(
            f"Quantized refine factor must be 1 or more got {quantized_refine_factor}"
        )
    if ef is not None and int(ef) <= 0:
        # `ef` should be >= `k`, but `k` could be None so we can't check it here
        # the rust code will check it
        raise ValueError(f"ef must be > 0 but got {ef}")
    if query_parallelism is not None:
        query_parallelism = operator.index(query_parallelism)

    if query_parallelism is not None and query_parallelism < -1:
        raise ValueError("query_parallelism must be >= -1")

    if approx_mode not in {"fast", "normal", "accurate"}:
        raise ValueError(
            "approx_mode must be one of 'fast', 'normal', or 'accurate', "
            f"got {approx_mode!r}"
        )

    if distance_range is not None:
        if len(distance_range) != 2:
            raise ValueError(
                "distance_range must be a tuple of (lower_bound, upper_bound)"
            )

    return {
        "column": column,
        "q": q,
        "k": k,
        "metric": metric,
        "nprobes": nprobes,
        "minimum_nprobes": minimum_nprobes,
        "maximum_nprobes": maximum_nprobes,
        "refine_factor": refine_factor,
        "quantized_refine_factor": quantized_refine_factor,
        "use_index": use_index,
        "ef": ef,
        "query_parallelism": query_parallelism,
        "approx_mode": approx_mode,
        "rq_graph_scoring": rq_graph_scoring,
        "search_effort": search_effort,
        "distance_range": distance_range,
        "warp_imputation_rank": warp_imputation_rank,
        "refine_column": refine_column,
        "refine_q": refine_q,
        "refine_metric": refine_metric,
    }


def _check_positive(name: str, value: Optional[int]) -> None:
    if value is not None and int(value) <= 0:
        raise ValueError(f"{name} must be greater than 0")


def _check_non_negative(name: str, value: Optional[int]) -> None:
    if value is not None and int(value) < 0:
        raise ValueError(f"{name} must be non-negative")


def _slice_tuples(slices: Iterable[FragmentSlice]) -> list[tuple[int, int, int]]:
    result = []
    for s in slices:
        if not isinstance(s, FragmentSlice):
            raise TypeError(
                f"fragment_slices must be an iterable of FragmentSlice. "
                f"Got {type(s)} instead."
            )
        result.append((s.fragment_id, s.row_offset, s.row_count))
    return result


def _fragment_splits(
    splits: list[list[tuple[int, int, int]]],
) -> list[list[FragmentSlice]]:
    return [[FragmentSlice(*s) for s in split] for split in splits]


class ScannerBuilder:
    def __init__(self, ds: LanceDataset):
        self.ds = ds
        self._limit = None
        self._filter = None
        self._search_filter = None
        self._substrait_filter = None
        self._prefilter = False
        self._row_addr_allowlist: Optional[bytes] = None
        self._row_addr_blocklist: Optional[bytes] = None
        self._late_materialization = None
        self._blob_handling = None
        self._offset = None
        self._columns = None
        self._columns_with_transform = None
        self._nearest = None
        self._minhash_query: Optional[Dict[str, str]] = None
        self._batch_size: Optional[int] = None
        self._batch_size_bytes: Optional[int] = None
        self._io_buffer_size: Optional[int] = None
        self._batch_readahead: Optional[int] = None
        self._fragment_readahead: Optional[int] = None
        self._scan_in_order = True
        self._fragments: Optional[list[LanceFragment]] = None
        self._fragment_slices: Optional[list[tuple[int, int, int]]] = None
        self._index_segments = None
        self._with_row_id = False
        self._with_row_address = False
        self._use_stats = True
        self._fast_search = False
        self._full_text_query = None
        self._use_scalar_index = None
        self._scalar_index_policy = None
        self._ignored_scalar_indices = None
        self._ordered_index = None
        self._include_deleted_rows = None
        self._scan_stats_callback: Optional[Callable[[ScanStatistics], None]] = None
        self._strict_batch_size = False
        self._ordered_results = True
        self._orderings = None
        self._disable_scoring_autoprojection = False
        self._substrait_aggregate = None

    def apply_defaults(self, default_opts: Dict[str, Any]) -> ScannerBuilder:
        for key, value in default_opts.items():
            if key == "fragments":
                self.with_fragments(value)
                continue
            if key == "fragment_slices":
                self.with_fragment_slices(value)
                continue
            if key == "index_segments":
                self.with_index_segments(value)
                continue
            if key == "full_text_query":
                # Match scanner(): None does not set a full-text query.
                if value is None:
                    continue
                key = "full_text_search"
            if key == "nearest" and isinstance(value, MinHashQuery):
                self.minhash_search(value)
                continue
            setter = getattr(self, key, None)
            if setter is None:
                raise ValueError(f"Unknown option {key}")
            if (
                key == "filter"
                and isinstance(value, dict)
                and ("expr_filter" in value or "search_filter" in value)
            ):
                setter(value)
                continue
            if isinstance(value, dict):
                setter(**value)
            else:
                setter(value)
        return self

    def batch_size(self, batch_size: int) -> ScannerBuilder:
        """Set the maximum number of rows per batch.

        If a byte limit is also configured, both limits apply and the one
        reached first determines the batch size.
        """
        _check_positive("batch_size", batch_size)
        self._batch_size = batch_size
        return self

    def batch_size_bytes(self, batch_size_bytes: int) -> ScannerBuilder:
        """Set the target batch size in bytes.

        When set, the scanner will produce batches whose total size in bytes
        is approximately this value. If ``batch_size`` is also set, both
        limits apply and the one reached first determines the batch size.

        This can also be configured at the dataset level via
        ``FileReaderOptions``.  A scanner-level setting takes precedence
        over the dataset-level default.
        """
        _check_non_negative("batch_size_bytes", batch_size_bytes)
        self._batch_size_bytes = batch_size_bytes
        return self

    def io_buffer_size(self, io_buffer_size: int) -> ScannerBuilder:
        """
        Set the I/O buffer size for the Scanner

        This is the amount of RAM that will be reserved for holding I/O received from
        storage before it is processed.  This is used to control the amount of memory
        used by the scanner.  If the buffer is full then the scanner will block until
        the buffer is processed.

        Generally this should scale with the number of concurrent I/O threads.  If
        unset, v2 scans choose a default based on the object store and
        ``LANCE_DEFAULT_IO_BUFFER_SIZE`` can override that default.

        This value is not a hard cap on the amount of RAM the scanner will use.  Some
        space is used for the compute (which can be controlled by the batch size) and
        Lance does not keep track of memory after it is returned to the user.

        This parameter is only used when reading v2 files
        """
        _check_non_negative("io_buffer_size", io_buffer_size)
        self._io_buffer_size = io_buffer_size
        return self

    def batch_readahead(self, nbatches: Optional[int] = None) -> ScannerBuilder:
        """
        Set the maximum number of batches to decode concurrently.

        This parameter must be greater than zero.
        """
        if nbatches is not None and int(nbatches) <= 0:
            raise ValueError("batch_readahead must be greater than 0")
        self._batch_readahead = nbatches
        return self

    def fragment_readahead(self, nfragments: Optional[int] = None) -> ScannerBuilder:
        if nfragments is not None and int(nfragments) < 0:
            raise ValueError("fragment_readahead must be non-negative")
        self._fragment_readahead = nfragments
        return self

    def scan_in_order(self, scan_in_order: bool = True) -> ScannerBuilder:
        """
        Whether to scan the dataset in order of fragments and batches.

        If set to False, the scanner may read fragments concurrently and yield
        batches out of order. This may improve performance since it allows more
        concurrency in the scan, but can also use more memory.

        This parameter is ignored when using v2 files.  In the v2 file format
        there is no penalty to scanning in order and so all scans will scan in
        order.
        """
        self._scan_in_order = scan_in_order
        return self

    def limit(self, n: Optional[int] = None) -> ScannerBuilder:
        if n is not None and int(n) < 0:
            raise ValueError("Limit must be non-negative")
        self._limit = n
        return self

    def offset(self, n: Optional[int] = None) -> ScannerBuilder:
        if n is not None and int(n) < 0:
            raise ValueError("Offset must be non-negative")
        self._offset = n
        return self

    def columns(
        self, cols: Optional[Union[List[str], Dict[str, str]]] = None
    ) -> ScannerBuilder:
        if cols is None:
            self._columns = None
        elif isinstance(cols, dict):
            self._columns_with_transform = list(cols.items())
        elif isinstance(cols, list):
            self._columns = cols
        else:
            raise TypeError(
                f"columns must be a list or dict[name, expression], got {type(cols)}"
            )
        return self

    def filter(
        self,
        filter: Union[
            str, pa.compute.Expression, FullTextQuery, VectorSearchQuery, dict[str, Any]
        ],
        *,
        index_name: Optional[str] = None,
    ) -> ScannerBuilder:
        """
        Add a filter to the scanner.

        :param filter: The filter to apply.  This can be a string, a pyarrow compute
            expression, a FullTextQuery, a VectorSearchQuery, or a dictionary.
        :param index_name: Logical FTS index to use for a FullTextQuery filter.
            A dictionary can supply this alongside ``search_filter``. The named
            index must match every query field and its document granularity.
            Omitting the name uses the default FTS index.

        :return: The scanner builder.
        """
        if index_name is not None and not isinstance(filter, (FullTextQuery, dict)):
            raise ValueError("index_name is only supported for a full-text filter")
        if isinstance(filter, FullTextQuery):
            self._search_filter = PySearchFilter.from_full_text_query(
                filter.inner, index_name=index_name
            )
        elif isinstance(filter, VectorSearchQuery):
            self._search_filter = PySearchFilter.from_vector_search_query(
                filter._inner_for_dataset(self.ds)
            )
        elif isinstance(filter, str):
            self._filter = filter
        elif isinstance(filter, pa.compute.Expression):
            self._substrait_filter = _serialize_expression(filter, self.ds._ds.schema)
        else:
            if index_name is not None and filter.get("index_name") is not None:
                raise ValueError("index_name must be supplied only once")
            index_name = filter.get("index_name", index_name)
            search_filter = filter.get("search_filter")
            if index_name is not None and not isinstance(search_filter, FullTextQuery):
                raise ValueError("index_name is only supported for a full-text filter")
            expr_filter = filter.get("expr_filter")
            if expr_filter is not None:
                self.filter(expr_filter)

            if search_filter is not None:
                self.filter(search_filter, index_name=index_name)

        return self

    def row_addr_prefilter(
        self,
        allowlist: Optional[bytes] = None,
        blocklist: Optional[bytes] = None,
    ) -> ScannerBuilder:
        """Restrict the scan to an externally supplied set of row addresses.

        allowlist / blocklist are serialized roaring treemaps over ``_rowid``
        (``RowAddrTreeMap::serialize_into`` output); passing neither clears the
        mask. Applied before KNN / BM25 ranking, so top-k is computed over the
        surviving rows rather than filtered afterwards.

        Bytes rather than an object so the mask can be produced by a different
        extension module -- nothing Rust-typed crosses the boundary.
        """
        self._row_addr_allowlist = allowlist
        self._row_addr_blocklist = blocklist
        return self

    def prefilter(self, prefilter: bool) -> ScannerBuilder:
        """Choose SQL filtering before vector top-k (True) or after it (False).

        Defaults to False. Postfilter does not replace rejected neighbors; prefilter
        does not guarantee exact ANN results. Fragment scope, deletions, and external
        row masks restrict candidates in either mode. See :meth:`LanceDataset.scanner`.
        """
        self._prefilter = prefilter
        return self

    def with_row_id(self, with_row_id: bool = True) -> ScannerBuilder:
        """Enable returns with row IDs."""
        self._with_row_id = with_row_id
        return self

    def with_row_address(self, with_row_address: bool = True) -> ScannerBuilder:
        """
        Enables returns with row addresses.

        Row addresses are a unique but unstable identifier for each row in the
        dataset that consists of the fragment id (upper 32 bits) and the row
        offset in the fragment (lower 32 bits).  Row IDs are generally preferred
        since they do not change when a row is modified or compacted.  However,
        row addresses may be useful in some advanced use cases.
        """
        self._with_row_address = with_row_address
        return self

    def late_materialization(
        self, late_materialization: bool | List[str]
    ) -> ScannerBuilder:
        self._late_materialization = late_materialization
        return self

    def blob_handling(self, blob_handling: Optional[str]) -> ScannerBuilder:
        if blob_handling is None:
            self._blob_handling = None
            return self

        allowed = {"all_binary", "blobs_descriptions", "all_descriptions"}
        if blob_handling not in allowed:
            raise ValueError(
                f"Invalid blob_handling: {blob_handling}. Expected one of: "
                + ", ".join(sorted(allowed))
            )
        self._blob_handling = blob_handling
        return self

    def use_stats(self, use_stats: bool = True) -> ScannerBuilder:
        """
        Enable use of statistics for query planning.

        Disabling statistics is used for debugging and benchmarking purposes.
        This should be left on for normal use.
        """
        self._use_stats = use_stats
        return self

    def use_scalar_index(self, use_scalar_index: bool = True) -> ScannerBuilder:
        """
        Set whether scalar indices should be used in a query

        Scans will use scalar indices, when available, to optimize queries with filters.
        However, in some corner cases, scalar indices may make performance worse.  This
        parameter allows users to disable scalar indices in these cases.
        """
        self._use_scalar_index = use_scalar_index
        return self

    def scalar_index_policy(self, policy: str) -> ScannerBuilder:
        """Set the index coverage required for a filtered scan.

        The default ``"auto"`` allows fallback scans. Use ``"require_full"`` to
        fail planning with ``ValueError`` if any selected fragment needs a scan,
        a filter recheck or replay of rows changed by an overlay. Reading the
        matching rows can still be expensive.

        This requires an ordinary V2 scan with scalar indices enabled. Searches,
        ordering, pagination, row masks, fragment slices, deleted-row inclusion
        and ``fast_search`` are incompatible with ``"require_full"``.

        For example, ``builder.filter("id = 42").scalar_index_policy("require_full")``.
        """
        self._scalar_index_policy = policy
        return self

    def ignored_scalar_indices(self, index_names: Iterable[str]) -> ScannerBuilder:
        """Ignore named scalar indices from expression-filter planning and ordered
        reads.

        Other scalar indices remain eligible, and the original filter is still
        evaluated. Names that do not identify an available scalar index have no
        effect. This option is ignored when scalar indices are disabled with
        :meth:`use_scalar_index`.

        An ignored index never serves an ordered read for :meth:`order_by`. See
        :meth:`ordered_index`.

        Inverted index names are also honored for expression filters such as
        ``contains_tokens``, which fall back to evaluating the function without
        that index. This does not control vector index segments or explicit
        full-text search queries.

        With :meth:`fast_search`, only a filter plan that still uses an index
        skips unindexed fragments. If ignoring indices removes every index query,
        the scan falls back to evaluating the filter over all selected fragments,
        potentially returning more matching rows. Explicit fragment and row
        selections still apply; use them to preserve a caller-defined scan scope.
        """
        index_names = list(index_names)
        if any(not isinstance(name, str) or not name for name in index_names):
            raise ValueError("ignored_scalar_indices must contain non-empty strings")
        self._ignored_scalar_indices = index_names
        return self

    def ordered_index(self, mode: str) -> ScannerBuilder:
        """
        Set whether a B-tree index may be read in key order to serve ``order_by``

        With ``"auto"``, the default, a scan with a limit that orders by one column
        with a B-tree index reads that index in key order and stops after
        ``offset + limit`` live rows, instead of sorting every row.  This applies
        when the scan has no filter or a filter that the same index answers
        exactly.  An index named in :meth:`ignored_scalar_indices` never serves
        the read.  ``"off"`` always sorts.  ``"required"`` plans as ``"auto"``
        does, but when the scan cannot serve ``order_by`` from an index, it raises
        ``ValueError`` instead of sorting.  The message says why, for example that
        the scan has no limit.  Under ``"auto"`` and ``"off"``,
        ``explain_plan(verbose=True)`` prints the same reason after the plan.
        Under ``"required"``, ``explain_plan`` raises the same ``ValueError`` that
        planning does.  A scan without ``order_by`` is not affected.
        Names are case-insensitive, and the scanner rejects any other name with a
        ``ValueError``.  Other uses of scalar indices are not affected.
        """
        self._ordered_index = mode
        return self

    def with_fragments(
        self, fragments: Optional[Iterable[LanceFragment]]
    ) -> ScannerBuilder:
        """Set the search scope, or clear it with None.

        An empty iterable yields no rows.
        Vector search enforces this scope before candidate selection regardless of
        SQL prefilter placement. Fragments outside selected index coverage use flat
        KNN unless fast search is enabled. This can be called before or after
        :meth:`nearest` and :meth:`with_index_segments`.
        See :meth:`LanceDataset.scanner` for a mixed-search example.
        """
        scope = None if fragments is None else list(fragments)
        for fragment in scope or ():
            if not isinstance(fragment, LanceFragment):
                raise TypeError(
                    f"fragments must be an iterable of LanceFragment. "
                    f"Got {type(fragment)} instead."
                )
        self._fragments = scope
        return self

    def with_fragment_slices(
        self, fragment_slices: Optional[Iterable[FragmentSlice]]
    ) -> ScannerBuilder:
        """Restrict the scan to physical row ranges, or clear them with None.

        An empty iterable yields no rows. See ``fragment_slices`` in
        :meth:`LanceDataset.scanner` for the semantics.
        """
        self._fragment_slices = (
            None if fragment_slices is None else _slice_tuples(fragment_slices)
        )
        return self

    def with_index_segments(
        self, index_segments: Optional[Iterable[Union[str, uuid.UUID]]]
    ) -> ScannerBuilder:
        """Select vector index segments, or restore automatic selection with None.

        With index use enabled, UUIDs must identify existing segments of one logical
        index on the query's vector column. Metric compatibility is checked when
        selected segments overlap the fragment scope. With no overlap, ordinary
        search uses flat KNN with the query metric, or the selected index's metric
        when unset, while fast search returns no rows.
        An empty iterable is invalid, and segment selection is only supported for
        vector search.
        With explicit fragments, uncovered fragments use flat KNN unless fast search
        is enabled. Without fragments, indexed search searches only these segments.
        This controls index use rather than flat scans with ``use_index=False``.
        It can be called before or after :meth:`nearest` and :meth:`with_fragments`.
        See :meth:`LanceDataset.scanner` for a mixed-search example.
        """
        self._index_segments = _normalize_index_segment_ids(index_segments)
        return self

    def nearest(
        self,
        column: str,
        q: QueryVectorLike,
        k: Optional[int] = None,
        metric: Optional[str] = None,
        nprobes: Optional[int] = None,
        minimum_nprobes: Optional[int] = None,
        maximum_nprobes: Optional[int] = None,
        refine_factor: Optional[int] = None,
        use_index: bool = True,
        ef: Optional[int] = None,
        query_parallelism: Optional[int] = None,
        approx_mode: Literal["fast", "normal", "accurate"] = "normal",
        distance_range: Optional[tuple[Optional[float], Optional[float]]] = None,
        search_effort: Optional[float] = None,
        quantized_refine_factor: Optional[int] = None,
        refine_column: Optional[str] = None,
        refine_q: Optional[QueryVectorLike] = None,
        refine_metric: Optional[str] = None,
        warp_imputation_rank: Optional[int] = None,
        rq_graph_scoring: Literal["multi_bit", "one_bit_rerank"] = "multi_bit",
    ) -> ScannerBuilder:
        """Configure nearest neighbor search.

        Fragment and segment selection can be configured before or after this method.
        The fragment scope applies with either SQL prefilter or postfilter. With a
        suitable index, uncovered fragments use flat KNN unless fast search is enabled;
        without an index, ordinary search uses flat KNN. See
        :meth:`LanceDataset.scanner` for a mixed-search example and filtering semantics.

        Parameters
        ----------
        q: QueryVectorLike
            A single query vector or, for fixed-size vector columns, a 2-D array-like
            or list-shaped batch of query vectors. Batch queries return up to ``k`` rows
            per query and include Int32 non-null ``query_index`` as the first output
            column. Flattened 1-D inputs whose length is a multiple of the vector
            dimension are rejected. Datasets with an existing ``query_index`` column
            cannot be used for batch search.
            When ``use_index`` is true and a vector index is available, each query
            vector is searched through the index path; otherwise the flat batch path
            is used.
        ef: int, optional
            Beam width for HNSW search. Defaults to ``1.5 * k * refine_factor``,
            with a partition-size dependent floor, up to 256 for million-row graphs.
            IVF_HNSW_SQ quantized refinement includes ``quantized_refine_factor``
            in the candidate budget before applying the floor.
        query_parallelism: int, optional
            Maximum partition-search concurrency for a single vector query.
            The default is 0. Value 0 uses the automatic policy, which
            currently maps to the single-worker sequential path. Value -1 uses
            the CPU pool size. Value 1 uses the single-worker sequential path.
            Values >= 2 use the partition-parallel path and are clamped to the
            CPU pool size.
        search_effort: float, optional
            Initial IVF search budget, a finite value in [0, 1]. None resolves
            to 0.5, preserving Auto. Zero starts at the caller minimum (at least one
            available partition); one starts at all available partitions, subject
            to maximum_nprobes. For L2, cosine and dot with k <= 100000, efforts
            0.1, 0.25 and 0.5 target 80%, 90% and 95% mean partition-routing recall,
            respectively. Intermediate budgets interpolate geometrically between
            these anchors. These empirical targets do not guarantee end-to-end
            Recall@k. Larger k extrapolates the float-metric probe budgets.
            Later expansion to find enough candidates is unchanged. This is
            independent of approx_mode, ef and refinement, and is not a recall
            guarantee. When supplied, effort ignores nprobes, including an explicit
            0.5. With None, an explicitly supplied nprobes remains effective.
        approx_mode: {"fast", "normal", "accurate"}, default "normal"
            Controls the speed / accuracy tradeoff for approximate vector search
            when supported by the selected index. This currently affects
            RQ-quantized indexes (such as IVF_RQ) and HNSW sub-index searches
            that exclude rows (for example through a prefilter or deletions),
            where ``fast`` enables the ACORN traversal. Other index types ignore
            this setting. ``fast`` favors lower latency and may reduce recall,
            ``normal`` uses the default balance, and ``accurate`` favors higher
            recall and may increase latency.
        quantized_refine_factor: int, optional
            Use stored IVF_RQ or SQ8 data without reading indexed original vectors.
            IVF_RQ overfetches one-bit candidates and reranks with its most accurate
            stored representation. IVF_SQ uses its native eight-bit scan directly.
            IVF_HNSW_SQ expands the graph candidate pool and reuses graph search
            distances at the native eight-bit precision. Explicit ``ef`` must cover
            ``k * quantized_refine_factor * refine_factor`` (missing factors are 1).
            The default grows with that budget. The factor must be positive.
            Bounds apply before truncation. Combining with ``refine_factor`` adds
            final exact refinement and reads original vectors for its candidates.
            Unindexed fragments and stale overlays also read original vectors.
            Other quantizers, legacy indices and multivectors are unsupported.
        refine_column, refine_q, refine_metric: optional
            Supply all three to rerank ``k * refine_factor`` coarse candidates
            using another Float32 fixed-size vector column. ``refine_q`` must
            match that column's dimension and the number of coarse queries.
            Requires an explicit positive ``refine_factor``. Final ``_distance``
            and ``distance_range`` use ``refine_metric``. With ``use_index=False``,
            coarse TopM still precedes refinement. Query filters are unsupported;
            scalar filters retain their usual prefilter/postfilter behavior.
        warp_imputation_rank: int, optional
            Most callers should leave it unset. Indexed multivector
            (late-interaction) search uses `WARP <https://arxiv.org/abs/2501.17788>`_
            when every index segment supports it (IVF_FLAT, IVF_PQ, IVF_SQ and IVF_RQ,
            but not HNSW sub-indices or the legacy IVF_PQ format) and XTR otherwise,
            which ignores this setting. WARP probes partitions per query token, 32 by
            default, scores every token in them, and estimates the scores of the rest
            from the centroids. ``nprobes``, ``minimum_nprobes``, ``maximum_nprobes``
            and ``search_effort`` set the partitions as for IVF search, except that a
            ``maximum_nprobes`` set alone is the count WARP probes, since it never
            expands its search. More partitions trade latency for recall.

            When none of a document's tokens is in the partitions a query token
            probed, WARP cannot compute that token's similarity to the document, so it
            imputes the similarity of roughly the ``warp_imputation_rank``-th most
            similar token in the whole index, estimated from the centroids and
            partition sizes; 0 imputes 0. The default follows the WARP reference
            implementation: ``floor(sqrt(8 * N) / 1000) * 1000`` for ``N`` indexed
            tokens in up to 65,536 partitions (so 0 below 125,000 tokens), and 50,000,
            or 100,000 when ``k`` exceeds 100, beyond that. It is not a latency knob:
            it reads no extra data. Larger values impute lower similarities, so
            documents that only some query tokens observe rank lower.
        rq_graph_scoring: {"multi_bit", "one_bit_rerank"}, default "multi_bit"
            How an IVF_HNSW_RQ graph search scores the nodes it visits. Other index
            types ignore this setting. ``multi_bit`` scores every visited node with
            the full multi-bit RQ codes. ``one_bit_rerank`` walks the graph with
            the 1-bit sign codes and rescores only the ``ef`` finalists with the
            full codes, which is faster but can lower recall at a given ``ef``.

        Examples
        --------
        .. code-block:: python

            builder.nearest(
                "pca128",
                q128,
                k=10,
                refine_factor=2,
                refine_column="embedding",
                refine_q=q1024,
                refine_metric="cosine",
            )
        """
        self._nearest = _build_vector_search_query(
            column,
            q,
            dataset=self.ds,
            k=k,
            metric=metric,
            nprobes=nprobes,
            minimum_nprobes=minimum_nprobes,
            maximum_nprobes=maximum_nprobes,
            refine_factor=refine_factor,
            quantized_refine_factor=quantized_refine_factor,
            use_index=use_index,
            ef=ef,
            query_parallelism=query_parallelism,
            approx_mode=approx_mode,
            search_effort=search_effort,
            distance_range=distance_range,
            warp_imputation_rank=warp_imputation_rank,
            refine_column=refine_column,
            refine_q=refine_q,
            refine_metric=refine_metric,
            rq_graph_scoring=rq_graph_scoring,
        )
        return self

    def fast_search(self, flag: bool) -> ScannerBuilder:
        """Set whether searches use only indexed data (default: False).

        Vector search skips flat fallback outside selected segment coverage and stale
        overlay rows requiring replay. The fragment scope and SQL prefilter placement
        are unchanged. No usable vector index coverage produces an empty result.
        Use :meth:`LanceDataset.create_index` or
        :meth:`DatasetOptimizer.optimize_indices` to index newly appended data.
        See :meth:`LanceDataset.scanner` for a mixed-search example.

        For scalar expression filters, this applies only when the filter plan
        uses an index. If no index query remains, including after
        :meth:`ignored_scalar_indices`, the scan falls back to all selected
        fragments while retaining the original filter and explicit row selections.

        Users can use `Table::optimize()` or `create_index()` to include new data
        in an index, thus making new data searchable.
        """
        self._fast_search = flag
        return self

    def include_deleted_rows(self, flag: bool) -> ScannerBuilder:
        """Include deleted rows

        Rows which have been deleted, but are still present in the fragment, will be
        returned.  These rows will have all columns (except _rowaddr) set to null
        """
        self._include_deleted_rows = flag
        return self

    def full_text_search(
        self,
        query: str | FullTextQuery,
        columns: Optional[List[str]] = None,
        *,
        index_name: Optional[str] = None,
        minimum_should_match: Optional[int] = None,
    ) -> ScannerBuilder:
        """
        Filter rows by full text searching. *Experimental API*,
        may remove it after we support to do this within `filter` SQL-like expression

        Must create inverted index on the given column before searching,

        Parameters
        ----------
        query : str | Query
            If str, the query string to search for, a match query would be performed.
            If Query, the query object to search for,
            and the `columns` parameter will be ignored.
        columns : list of str, optional
            The columns to search in. If None, search in all indexed columns,
            or the named index's field when ``index_name`` is supplied.
        index_name : str, optional
            Select a logical FTS index. All query leaves must target its field
            and use compatible document granularity. A missing or incompatible
            name raises an error. For ordinary FTS retrieval, unindexed rows
            use the selected index's analyzer unless ``fast_search`` is enabled.
            When reranking vector candidates, FTS scans all candidates with
            that analyzer regardless of FTS index coverage or ``fast_search``.
            Omitting the name preserves default selection: the first compatible
            index in snapshot metadata order, including indices with empty
            coverage. Calling this method again replaces the query and name.
        minimum_should_match : int, optional
            For a root BooleanQuery, require this many immediate SHOULD clauses
            to match before ranking. Each nested query counts as one clause.
            MUST and MUST_NOT keep their existing meaning. This uses complete
            clause results and is limited to ordinary row-level lexical searches
            (no combined vector/query filters, cursor pagination or total_hits).

        Examples
        --------
        .. code-block:: python

            builder.full_text_search("hello", index_name="text_raw")
        """
        if (
            isinstance(query, FullTextQuery)
            and index_name is None
            and minimum_should_match is None
        ):
            self._full_text_query = query.inner
        else:
            self._full_text_query = {
                "query": query.inner if isinstance(query, FullTextQuery) else query,
                "columns": None if isinstance(query, FullTextQuery) else columns,
                "index_name": index_name,
            }
            if minimum_should_match is not None:
                self._full_text_query["minimum_should_match"] = minimum_should_match
        return self

    def minhash_search(self, query: MinHashQuery) -> ScannerBuilder:
        """
        Find the rows most similar to ``query.text`` using the MinHash LSH index
        on ``query.column``.

        The number of rows comes from :meth:`limit` (default 10). Results carry
        a ``_distance`` column equal to ``1 - estimated Jaccard similarity`` and
        are ordered by ascending distance. Cannot be combined with
        :meth:`nearest` or :meth:`full_text_search`.

        Rows the index does not cover (fragments appended after the index was
        built, or rows changed by a data overlay) are scored on the fly, which
        costs a scan of those rows per query; run ``optimize_indices`` to index
        them, or enable :meth:`fast_search` to search only the indexed rows.

        Parameters
        ----------
        query : MinHashQuery
            The query text and the column to search.
        """
        if not isinstance(query, MinHashQuery):
            raise TypeError(
                f"minhash_search expects a MinHashQuery, got {type(query).__name__}"
            )
        self._minhash_query = {"column": query.column, "text": query.text}
        return self

    def scan_stats_callback(
        self, callback: Callable[[ScanStatistics], None]
    ) -> ScannerBuilder:
        """
        Set a callback function that will be called with the scan statistics after the
        scan is complete.  Errors raised by the callback will be logged but not
        re-raised.
        """
        self._scan_stats_callback = callback
        return self

    def strict_batch_size(self, strict_batch_size: bool = False) -> ScannerBuilder:
        """
        If True, then all batches except the last batch will have exactly
        `batch_size` rows.
        By default, it is false.
        If this is true then small batches will need to be merged together
        which will require a data copy and incur a (typically very small)
        performance penalty.

        This cannot be combined with ``batch_size_bytes`` because merging
        batches to the strict row count can exceed the byte limit.
        """
        self._strict_batch_size = strict_batch_size
        return self

    def order_by(
        self, orderings: Optional[Iterable[ColumnOrdering | str]]
    ) -> ScannerBuilder:
        self._orderings = _normalize_orderings(orderings)
        return self

    def ordered_results(self, ordered: bool) -> ScannerBuilder:
        """Require score-ordered results for vector or full-text searches."""
        self._ordered_results = ordered
        return self

    def disable_scoring_autoprojection(self, disable: bool = True) -> ScannerBuilder:
        self._disable_scoring_autoprojection = disable
        return self

    def substrait_aggregate(self, aggregate: bytes) -> ScannerBuilder:
        """
        Set a Substrait aggregate expression for the scanner.

        Parameters
        ----------
        aggregate : bytes
            The serialized Substrait Aggregate plan bytes.

        Returns
        -------
        ScannerBuilder
            This builder for method chaining.
        """
        self._substrait_aggregate = aggregate
        return self

    def to_scanner(self) -> LanceScanner:
        # Fragment tags and blob exports must use the same snapshot as the scan.
        dataset = copy.copy(self.ds)
        fragments = (
            None
            if self._fragments is None
            else [fragment._fragment for fragment in self._fragments]
        )
        scanner = dataset._ds.scanner(
            self._columns,
            self._columns_with_transform,
            self._filter,
            self._search_filter,
            self._prefilter,
            self._limit,
            self._offset,
            self._nearest,
            self._batch_size,
            self._batch_size_bytes,
            self._io_buffer_size,
            self._batch_readahead,
            self._fragment_readahead,
            self._scan_in_order,
            fragments,
            self._index_segments,
            self._with_row_id,
            self._with_row_address,
            self._use_stats,
            self._substrait_filter,
            self._fast_search,
            self._full_text_query,
            self._late_materialization,
            self._blob_handling,
            self._use_scalar_index,
            self._ignored_scalar_indices,
            self._include_deleted_rows,
            self._scan_stats_callback,
            self._strict_batch_size,
            self._orderings,
            self._disable_scoring_autoprojection,
            self._substrait_aggregate,
            self._row_addr_allowlist,
            self._row_addr_blocklist,
            self._minhash_query,
            self._ordered_results,
            self._ordered_index,
            self._fragment_slices,
            self._scalar_index_policy,
        )
        return LanceScanner(scanner, dataset, _snapshot_scanner_builder(self))


class AggregateSplitPlan:
    """Coordinator state created by :meth:`LanceScanner.plan_aggregate_splits`.

    Keep this object in the coordinator process. Send workers the dataset URI
    and version, the same scanner options and one entry from :attr:`splits`.
    Workers and coordinator must use the same Lance build.

    Examples
    --------
    For a scanner configured with ``substrait_aggregate``::

        plan = scanner.plan_aggregate_splits(max_rows=100_000)
        batches = (
            batch
            for split in plan.splits
            for batch in scanner.execute_aggregate_split(split)
        )
        result = plan.merge(batches).read_all()
    """

    def __init__(self, plan: _AggregateSplitPlan):
        if not isinstance(plan, _AggregateSplitPlan):
            raise TypeError("Use LanceScanner.plan_aggregate_splits() to create a plan")
        self._plan = plan

    @property
    def splits(self) -> list[list[FragmentSlice]]:
        """Return a copy of the assignments, one list of slices per worker task."""
        return _fragment_splits(self._plan.splits)

    @property
    def partial_schema(self) -> pa.Schema:
        """Physical schema of worker batches, for example for Arrow IPC exchange."""
        return self._plan.partial_schema

    def merge(
        self, partials: pa.RecordBatchReader | Iterable[pa.RecordBatch]
    ) -> pa.RecordBatchReader:
        """Stream partial batches into a single final aggregate.

        Supply every batch from each successful split exactly once, in any
        order. The caller handles retries. Matching schemas cannot detect
        duplicate batches or a different query. Use ``plan.merge([])`` when
        there are no splits, so a global count still produces zero.

        Each call consumes a fresh input in the background. If you pass a
        reader, the merge takes over reading and closing it. Do not reuse or
        close it concurrently. Closing the result cancels the merge, but a
        read in progress may still finish. Input errors can surface while
        reading the result.
        """
        schema = self.partial_schema
        fields = schema.remove_metadata()

        def check_schema(actual: pa.Schema) -> None:
            if not fields.equals(actual.remove_metadata(), check_metadata=True):
                raise ValueError(
                    f"aggregate split state schema mismatch: expected {schema}, "
                    f"got {actual}"
                )

        if isinstance(partials, pa.RecordBatchReader):
            check_schema(partials.schema)
            source = partials
        elif isinstance(partials, (pa.RecordBatch, pa.Table)):
            raise TypeError(
                "Expected a reader or an iterable of partial record batches, "
                f"got {type(partials)}"
            )
        else:
            source = nullcontext(partials)

        def checked_batches() -> Iterator[Optional[pa.RecordBatch]]:
            with source as batches:
                yield None
                for batch in batches:
                    if not isinstance(batch, pa.RecordBatch):
                        raise TypeError(
                            f"Expected a partial RecordBatch, got {type(batch)}"
                        )
                    # An Arrow C stream exposes one schema for all batches.
                    # Check each batch before export can hide a mismatched field.
                    check_schema(batch.schema)
                    yield batch

        # Enter the reader context without fetching data. A generator closed
        # before its first next() would never run the context manager's exit.
        checked = checked_batches()
        next(checked)
        reader = pa.RecordBatchReader.from_batches(schema, checked)
        return self._plan.merge(reader)


class LanceScanner(pa.dataset.Scanner):
    def __init__(
        self,
        scanner: _Scanner,
        dataset: LanceDataset,
        snapshot: Optional[Dict[str, Any]] = None,
    ):
        self._scanner = scanner
        self._ds = dataset
        self._snapshot = snapshot

    def to_table(self) -> pa.Table:
        """
        Read the data into memory and return a pyarrow Table.
        """
        return self.to_reader().read_all()

    def to_reader(self) -> pa.RecordBatchReader:
        return self._scanner.to_pyarrow()

    def to_table_with_total_hits(
        self, *, up_to: int | None = None
    ) -> tuple[pa.Table, TotalHits]:
        """Read the table and the number of matches from the same scan snapshot.

        The total counts visible rows before offset and limit, even when the
        returned table is empty. With no cap the total is exact. For a positive
        ``up_to``, reaching the cap returns its value and relation ``"gte"``;
        smaller totals have relation ``"eq"``.

        Supports scalar scans and simple row-level term or positive OR text
        searches. Unsupported queries, including vector search, raise
        ``NotImplementedError``. Like ``to_table()``, this materializes the
        result rows in memory.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> ds = lance.write_dataset(pa.table({"id": [1, 2, 3]}), "memory://")
        >>> scan = ds.scanner(filter="id >= 2", limit=1)
        >>> page, hits = scan.to_table_with_total_hits()
        >>> page.num_rows, hits.value, hits.relation
        (1, 2, 'eq')
        """
        if up_to is not None:
            if isinstance(up_to, bool):
                raise TypeError("up_to must be a positive integer, not bool")
            up_to = operator.index(up_to)
            if not 0 < up_to < 2**64:
                raise ValueError("up_to must be between 1 and 2**64 - 1")
        reader, value, relation = self._scanner._read_with_total_hits(up_to)
        return reader.read_all(), TotalHits(value, relation)

    def to_page(
        self, page_size: int, *, page_token: str | None = None
    ) -> tuple[pa.Table, str | None]:
        """Read one page from a deterministic scan of a Lance dataset.

        Reuse this scanner or reopen the same dataset version and pass the
        same scan options. A continuation token never changes the snapshot
        the scanner reads. Rows follow the scanner's ordering, with physical
        row address breaking ties in explicit ordering.

        Parameters
        ----------
        page_size : int
            Positive maximum row count for this page.
        page_token : str, optional
            Opaque continuation token from the preceding page. Omit it to
            start at the beginning.

        Returns
        -------
        table : pyarrow.Table
            Rows in this page. An empty result keeps the projected schema.
        next_page_token : str or None
            Pass this token to the next call. None means there are no more rows.

        Notes
        -----
        Cursor pagination cannot be combined with limit, offset, or search.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> ds = lance.write_dataset(pa.table({"id": [2, 0, 1]}), "memory://")
        >>> scan = ds.scanner(order_by=["id"])
        >>> first, token = scan.to_page(2)
        >>> first["id"].to_pylist()
        [0, 1]
        >>> last, token = scan.to_page(2, page_token=token)
        >>> last["id"].to_pylist(), token
        ([2], None)
        """
        if isinstance(page_size, bool):
            raise TypeError("page_size must be an integer, not bool")
        page_size = operator.index(page_size)
        if page_size <= 0:
            raise ValueError("page_size must be positive")
        options = self._snapshot or {}
        if any(
            options.get(key) is not None for key in ("_nearest", "_full_text_query")
        ):
            raise NotImplementedError(
                "to_page does not support vector or full-text search"
            )
        reader, next_token = self._scanner._read_page(page_size, page_token)
        return reader.read_all(), next_token

    def to_batches(self) -> Iterator[RecordBatch]:
        yield from self.to_reader()

    def to_pandas(
        self, *, blob_mode: str = _BLOB_PANDAS_MODE_LAZY, **kwargs: Any
    ) -> "pd.DataFrame":
        """Read the scan results into a :py:class:`pandas.DataFrame`.

        ``blob_mode`` is pandas-specific and does not replace Arrow's
        ``blob_handling`` setting used by :meth:`to_table`.
        """
        blob_mode = _normalize_blob_pandas_mode(blob_mode)
        schema = self.projected_schema
        blob_paths = _blob_paths_in_schema(schema)
        if not blob_paths or blob_mode == _BLOB_PANDAS_MODE_DESCRIPTIONS:
            return self.to_table().to_pandas(**kwargs)

        if self._snapshot is None:
            raise NotImplementedError(
                "blob-aware to_pandas requires a scanner created from the Python API"
            )

        snapshot = dict(self._snapshot)
        if blob_mode == _BLOB_PANDAS_MODE_BYTES:
            snapshot["_blob_handling"] = "all_binary"
            return (
                _scanner_from_snapshot(self._ds, snapshot)
                .to_table()
                .to_pandas(**kwargs)
            )

        blob_sources = _blob_column_sources(schema, self._snapshot, self._ds.schema)
        snapshot["_with_row_address"] = True
        snapshot["_blob_handling"] = "blobs_descriptions"
        table = _scanner_from_snapshot(self._ds, snapshot).to_table()

        requested_rowaddr = bool(self._snapshot.get("_with_row_address", False))
        if _BLOB_ROW_ADDR_COLUMN not in table.schema.names:
            raise RuntimeError("blob-aware to_pandas expected _rowaddr in scan results")

        row_addrs = table.column(_BLOB_ROW_ADDR_COLUMN).to_pylist()
        blob_files = _fetch_blob_files_for_paths(
            self._ds, table, blob_paths, blob_sources, row_addrs
        )

        columns_to_drop = []
        for path in blob_files:
            segments = _parse_field_path(path)
            if len(segments) == 1 and segments[0] in table.schema.names:
                columns_to_drop.append(segments[0])
        if not requested_rowaddr:
            columns_to_drop.append(_BLOB_ROW_ADDR_COLUMN)
        non_blob_table = (
            table.drop_columns(columns_to_drop) if columns_to_drop else table
        )
        non_blob_schema = non_blob_table.schema
        if len(non_blob_schema) == 0:
            dataframe = pd.DataFrame(index=range(table.num_rows))
            if not kwargs.get("ignore_metadata"):
                # Restore only the row range so the blob column labels stay flat.
                try:
                    match non_blob_schema.pandas_metadata:
                        case {"index_columns": [{"kind": "range"} as descriptor]}:
                            index = pd.RangeIndex(
                                descriptor["start"],
                                descriptor["stop"],
                                descriptor["step"],
                                name=descriptor["name"],
                            )
                            if len(index) == table.num_rows:
                                dataframe.index = index
                except (KeyError, TypeError, ValueError, OverflowError):
                    # Blob handles remain readable if pandas cannot restore the range.
                    pass
        else:
            dataframe = non_blob_table.to_pandas(**kwargs)

        column_names = schema.names
        if len(dataframe.columns) < len(non_blob_schema):
            # Arrow moved stored index fields out of the DataFrame's data columns.
            metadata = non_blob_schema.pandas_metadata or {}
            index_fields = {
                name
                for name in metadata.get("index_columns", [])
                if isinstance(name, str) and non_blob_schema.get_field_index(name) >= 0
            }
            column_names = [name for name in column_names if name not in index_fields]
        _place_blob_files(dataframe, blob_files, column_names)
        return dataframe

    @property
    def projected_schema(self) -> Schema:
        return self._scanner.schema

    @staticmethod
    def from_dataset(*args, **kwargs):
        """
        Not implemented
        """
        raise NotImplementedError("from dataset")

    @staticmethod
    def from_fragment(*args, **kwargs):
        """
        Not implemented
        """
        raise NotImplementedError("from fragment")

    @staticmethod
    def from_batches(*args, **kwargs):
        """
        Not implemented
        """
        raise NotImplementedError("from batches")

    @property
    def dataset_schema(self) -> Schema:
        """The schema with which batches will be read from fragments."""
        return self._ds.schema

    def scan_batches(self) -> Generator[pa.dataset.TaggedRecordBatch, None, None]:
        """Stream batches tagged with the fragments that supplied their rows.

        A batch spanning several fragments is split into contiguous runs in
        scan order. Close the iterator to release the reader if stopping early.

        Returns
        -------
        record_batches : iterator of TaggedRecordBatch

        Raises
        ------
        ValueError
            If an explicit fragment scope contains conflicting descriptors for
            the same fragment ID or the dataset's default scope contains
            duplicate fragment IDs.
        NotImplementedError
            If the scan produces aggregate rows without a source fragment.

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> ds = lance.write_dataset(
        ...     pa.table({"id": [1, 2]}), "memory://", max_rows_per_file=1
        ... )
        >>> [tagged.fragment.fragment_id for tagged in ds.scanner().scan_batches()]
        [0, 1]
        """
        fragments: dict[int, LanceFragment] = {}
        for fragment in (self._snapshot or {}).get("_fragments") or ():
            fragment_id = fragment.fragment_id
            previous = fragments.setdefault(fragment_id, fragment)
            if previous is not fragment and (
                previous._ds.uri != fragment._ds.uri
                or previous._ds.version != fragment._ds.version
                or previous.metadata.to_json() != fragment.metadata.to_json()
            ):
                raise ValueError(
                    f"scan_batches received conflicting fragment descriptors for ID "
                    f"{fragment_id}"
                )

        scanner, fragment_id_column = self._scanner._with_fragment_id()
        reader = scanner.to_pyarrow()
        try:
            fragment_id_index = reader.schema.get_field_index(fragment_id_column)
            if fragment_id_index < 0:
                raise RuntimeError("scan_batches expected a source fragment column")
            # PyArrow before 16 has no RecordBatch.remove_column.
            other_columns = [
                i for i in range(len(reader.schema)) if i != fragment_id_index
            ]

            for batch in reader:
                runs = pc.run_end_encode(
                    batch.column(fragment_id_index), run_end_type=pa.int64()
                )
                projected = batch.select(other_columns)
                start = 0
                for end, fragment_id in zip(
                    runs.run_ends.to_pylist(), runs.values.to_pylist()
                ):
                    if fragment_id is None:
                        raise RuntimeError(
                            "scan_batches encountered a null fragment ID"
                        )
                    if fragment_id not in fragments:
                        fragment = self._ds.get_fragment(fragment_id)
                        if fragment is None:
                            raise RuntimeError(
                                f"scan_batches could not find fragment {fragment_id}"
                            )
                        fragments[fragment_id] = fragment
                    yield pa.dataset.TaggedRecordBatch(
                        projected.slice(start, end - start), fragments[fragment_id]
                    )
                    start = end
        finally:
            reader.close()

    def take(self, indices):
        """Select rows of data by their position in the scan results.

        ``indices`` are 0-based positions within this scanner's output — the
        rows that survive the scanner's filter, in scan order. This matches
        ``pyarrow.dataset.Scanner.take()`` and is different from
        :meth:`LanceDataset.take`, which ignores the scanner filter and takes
        rows by absolute dataset row number.

        Parameters
        ----------
        indices : int or array-like
            Positions of the matching rows to select. A large index requires
            scanning through the matching rows up to it, so the cost is
            proportional to the largest index, not to the number of indices.

        Returns
        -------
        Table
        """
        inverse = None
        ordered_unique = (
            isinstance(indices, range) and indices.step > 0 and indices.start >= 0
        )
        if (
            isinstance(indices, (pa.Array, pa.ChunkedArray))
            and pa.types.is_integer(indices.type)
            and not indices.null_count
            and getattr(sys.modules.get("numpy"), "ndarray", None) is not None
        ):
            # Order Arrow positions in NumPy below, before boxing them.
            indices = indices.to_numpy(zero_copy_only=False)
        if isinstance(indices, int):
            indices = [indices]
        elif isinstance(indices, (pa.Array, pa.ChunkedArray)):
            # Iterating over Arrow indices yields Scalar objects.
            indices = indices.to_pylist()
        elif (
            type(indices) is getattr(sys.modules.get("numpy"), "ndarray", None)
            and indices.ndim == 1
            and indices.dtype.kind in "iu"
        ):
            # Keep the inverse permutation in NumPy instead of building a
            # Python set, row lookup and gather list for shuffled positions.
            if indices.size and indices.min() < 0:
                raise ValueError(
                    f"indices must be non-negative integers, got {indices.tolist()}"
                )
            if not np.all(indices[1:] > indices[:-1]):
                indices, inverse = np.unique(indices, return_inverse=True)
            indices = indices.tolist()
            ordered_unique = True
        elif isinstance(indices, getattr(sys.modules.get("numpy"), "integer", ())):
            indices = [operator.index(indices)]
        else:
            indices = list(indices)
        if not indices:
            raise ValueError("take requires at least one index")
        if not ordered_unique and any(
            not (
                isinstance(i, int)
                or (_check_for_numpy(i) and isinstance(i, np.integer))
            )
            or i < 0
            for i in indices
        ):
            raise ValueError(f"indices must be non-negative integers, got {indices}")

        # Collect the rows at the requested filtered-relative positions. Rows
        # are gathered in scan order first and re-ordered to the caller's
        # index order at the end, so repeated and unsorted indices work.
        sorted_unique = (
            indices if ordered_unique else sorted({operator.index(i) for i in indices})
        )
        max_index = sorted_unique[-1]
        # An index beyond the native integer range still needs the scan's row
        # count for the bounds error. An empty native selection only counts rows.
        positions = sorted_unique if max_index < 2**64 else []
        batches, matched = self._scanner.take_sorted_positions(positions)
        if max_index >= matched:
            # The stream ended before covering the largest index, so matched is the
            # full row count of the scan output. (count_rows is unavailable
            # here anyway when the scanner has a limit/offset.)
            raise IndexError(
                f"index {max_index} is out of bounds for a scan with {matched} rows"
            )

        table = pa.Table.from_batches(batches)
        if table.num_columns == 0:
            # Arrow take loses the row count without columns. After bounds
            # checking, only the requested multiplicity and metadata matter.
            return pa.table(
                {"_": pa.nulls(len(inverse) if inverse is not None else len(indices))},
                metadata=table.schema.metadata,
            ).select([])
        if inverse is not None:
            return table.take(inverse)
        # The native scan already gathered these rows in order, one batch at a time.
        if indices == sorted_unique:
            return table
        # rows are in sorted-unique index order; map back to the caller's order.
        row_lookup = {idx: i for i, idx in enumerate(sorted_unique)}
        take_order = [row_lookup[i] for i in indices]
        return table.take(take_order)

    def head(self, num_rows):
        """
        Load the first N rows of the dataset.

        Parameters
        ----------
        num_rows : int
            The number of rows to load.

        Returns
        -------
        Table
        """
        if type(self) is not LanceScanner:
            # Subclasses can customize the table or reader used by head.
            return self.to_table()[:num_rows]
        if num_rows is None:
            return self.to_table()
        stop = operator.index(num_rows)
        if stop < 0:
            return self.to_table()[:stop]
        if stop >= sys.maxsize:
            return self.to_table()
        return self._scanner.to_pyarrow(stop).read_all()

    def count_rows(self) -> int:
        """Count rows matching the scanner filter.

        Returns
        -------
        count : int

        """
        return self._scanner.count_rows()

    def plan_splits(
        self,
        max_rows: Optional[int] = None,
        max_bytes: Optional[int] = None,
        *,
        indexed_max_fragments: Optional[int] = None,
        unindexed_max_fragments: Optional[int] = None,
        unindexed_max_rows: Optional[int] = None,
        unindexed_max_bytes: Optional[int] = None,
    ) -> list[list[FragmentSlice]]:
        """Divide this scan into splits that workers can scan independently.

        Consecutive fragments the filter cannot rule out share a split while
        they fit the caps, and a larger fragment is cut into ranges of physical
        rows. A worker scans a split with ``fragment_slices=split``, at the same
        dataset version and with the same filter and columns as this scanner.
        If the scan uses ``row_addr_allowlist`` or ``row_addr_blocklist``, pass
        the same lists to :meth:`LanceDataset.scanner` or :meth:`LanceDataset.to_table`
        on each worker. The splits do not contain the row ID mask.

        Set any keyword-only cap to group fragments by scalar index coverage.
        A fragment counts as indexed if all indices selected for the scan
        filter cover it. Fragments with overlays, unknown coverage or no
        applicable index use the unindexed caps. Scans with a row ID mask
        also use the unindexed caps because workers filter the masked rows
        without searching the index. Each change in coverage starts a new
        split in manifest order.

        The general caps ``max_rows`` and ``max_bytes`` apply to both groups.
        All caps must be positive integers that fit in an unsigned 64-bit
        integer. With no applicable cap, each nonempty fragment gets its own split.

        Parameters
        ----------
        max_rows : int, optional
            Most physical rows in a split, deleted rows included.
        max_bytes : int, optional
            Cap on each split's share, prorated by physical rows, of the
            sizes of the base data files holding a column the scan projects
            or filters on. The estimate excludes overlay files, deletion
            files and separately stored Blob V2 payloads. Sizes come from
            the manifest without file IO. A split holds at least one row,
            so its estimate can exceed this cap.
        indexed_max_fragments : int, optional
            Maximum number of fragments per indexed split.
        unindexed_max_fragments : int, optional
            Maximum number of fragments per unindexed split.
        unindexed_max_rows : int, optional
            Physical row cap for unindexed splits. Cannot exceed ``max_rows``
            when both are set.
        unindexed_max_bytes : int, optional
            Estimated byte cap for unindexed splits, with the same single-row
            exception as ``max_bytes``. Cannot exceed ``max_bytes`` when both are set.

        Returns
        -------
        splits : list of list of FragmentSlice

        Examples
        --------
        >>> import lance
        >>> import pyarrow as pa
        >>> ds = lance.write_dataset(
        ...     pa.table({"id": range(10)}), "memory://", max_rows_per_file=4
        ... )
        >>> splits = ds.scanner(filter="id > 2").plan_splits(max_rows=6)
        >>> [[s.row_count for s in split] for split in splits]
        [[4], [4, 2]]
        >>> sum(
        ...     ds.to_table(filter="id > 2", fragment_slices=split).num_rows
        ...     for split in splits
        ... )
        7

        Group indexed fragments and split newly appended data into smaller tasks.

        >>> ds.create_scalar_index("id", "BTREE")
        >>> ds = lance.write_dataset(pa.table({"id": [10, 11]}), ds, mode="append")
        >>> splits = ds.scanner(filter="id > 2").plan_splits(
        ...     indexed_max_fragments=3, unindexed_max_rows=1
        ... )
        >>> [[s.row_count for s in split] for split in splits]
        [[4, 4, 2], [1], [1]]
        """
        return _fragment_splits(
            self._scanner.plan_splits(
                max_rows,
                max_bytes,
                indexed_max_fragments=indexed_max_fragments,
                unindexed_max_fragments=unindexed_max_fragments,
                unindexed_max_rows=unindexed_max_rows,
                unindexed_max_bytes=unindexed_max_bytes,
            )
        )

    def plan_aggregate_splits(
        self,
        max_rows: Optional[int] = None,
        max_bytes: Optional[int] = None,
        *,
        indexed_max_fragments: Optional[int] = None,
        unindexed_max_fragments: Optional[int] = None,
        unindexed_max_rows: Optional[int] = None,
        unindexed_max_bytes: Optional[int] = None,
    ) -> AggregateSplitPlan:
        """Plan a distributed aggregate with the caps of :meth:`plan_splits`.

        Configure ``substrait_aggregate`` on :meth:`LanceDataset.scanner`.
        As in :meth:`plan_splits`, give each worker the same row ID mask
        if one is set. Masked scans use the unindexed caps. Filters on
        individual aggregates contribute to the byte estimate but do not
        affect index coverage. The estimate also includes grouping, argument
        and sort columns. The byte cap does not bound aggregate state.

        For example, group indexed fragments and cap unindexed rows per split::

            plan = scanner.plan_aggregate_splits(
                indexed_max_fragments=100, unindexed_max_rows=50_000
            )

        See :class:`AggregateSplitPlan` for execution and merging.

        Unsupported scans, including averages over negative-scale decimals,
        raise ``NotImplementedError`` here. A single scan raises ``ValueError``
        for those averages when opening the reader.
        """
        return AggregateSplitPlan(
            self._scanner.plan_aggregate_splits(
                max_rows,
                max_bytes,
                indexed_max_fragments=indexed_max_fragments,
                unindexed_max_fragments=unindexed_max_fragments,
                unindexed_max_rows=unindexed_max_rows,
                unindexed_max_bytes=unindexed_max_bytes,
            )
        )

    def execute_aggregate_split(
        self, split: Iterable[FragmentSlice]
    ) -> pa.RecordBatchReader:
        """Open a reader of intermediate states for one aggregate split.

        Pass one assignment, for example ``scanner.execute_aggregate_split(split)``,
        on a scanner with the same dataset version and options as the planner.
        Leave ``fragment_slices`` unset. An empty assignment selects no rows.
        Send every batch to :meth:`AggregateSplitPlan.merge`.

        Unsupported scans, including averages over negative-scale decimals,
        raise ``NotImplementedError`` before iteration. The single-scan
        :meth:`to_reader` raises ``ValueError`` for those averages.
        """
        return self._scanner.execute_aggregate_split(_slice_tuples(split))

    def explain_plan(self, verbose=False) -> str:
        """Return the execution plan for this scanner.

        Parameters
        ----------
        verbose : bool, default False
            Use a verbose output format.

        Returns
        -------
        plan : str
        """

        return self._scanner.explain_plan(verbose=verbose)

    def analyze_plan(self, count_rows: bool = False) -> str:
        """Execute the plan for this scanner and display with runtime metrics.

        Full-text-search nodes include the execution-time ``tokenized_query``
        text and positions.

        Parameters
        ----------
        count_rows : bool, default False
            If True, auto-apply a ``COUNT(*)`` aggregate before analyzing so
            the returned plan reflects what :py:meth:`count_rows` would
            execute (including the optimizer's count-pushdown decisions).

        Returns
        -------
        plan : str
        """

        return self._scanner.analyze_plan(count_rows=count_rows)


class VectorSearchQuery:
    """Vector search parameters, including continuous ``search_effort`` in [0, 1].

    For a multivector column, ``q`` holds one or more vectors, as a 2-D input or
    joined into a flat one. For any other column it holds a single vector.

    If metric is omitted and use_index is True, use the column's index metric
    when an index exists. Otherwise, use the default for the vector's element type.

    Effort defaults to None, which resolves to 0.5 (Auto). Explicit effort
    ignores nprobes. See :meth:`ScannerBuilder.nearest` for probe bounds and
    other search parameters.
    """

    _inner: dict

    def __init__(
        self,
        column: str,
        q: QueryVectorLike,
        k: Optional[int] = None,
        metric: Optional[str] = None,
        nprobes: Optional[int] = None,
        minimum_nprobes: Optional[int] = None,
        maximum_nprobes: Optional[int] = None,
        refine_factor: Optional[int] = None,
        use_index: bool = True,
        ef: Optional[int] = None,
        query_parallelism: Optional[int] = None,
        approx_mode: Literal["fast", "normal", "accurate"] = "normal",
        search_effort: Optional[float] = None,
        rq_graph_scoring: Literal["multi_bit", "one_bit_rerank"] = "multi_bit",
    ):
        if isinstance(q, Iterator):
            # The coordinates are read more than once below.
            q = list(q)
        # The column's element type is only known once the query is used with a
        # dataset. Until then also keep the coordinates in float64, which holds
        # every value of the supported element types exactly.
        exact_q, _ = _coerce_query_vector(q, target_element_type=pa.float64())
        self._params: Dict[str, Any] = dict(
            column=column,
            q=exact_q,
            k=k,
            metric=metric,
            nprobes=nprobes,
            minimum_nprobes=minimum_nprobes,
            maximum_nprobes=maximum_nprobes,
            refine_factor=refine_factor,
            use_index=use_index,
            ef=ef,
            query_parallelism=query_parallelism,
            approx_mode=approx_mode,
            search_effort=search_effort,
            rq_graph_scoring=rq_graph_scoring,
        )
        self._inner = _build_vector_search_query(**{**self._params, "q": q})

    def inner(self):
        return self._inner

    def _inner_for_dataset(self, dataset: LanceDataset) -> dict:
        """Return the query with its vector in the column's element type."""
        column = self._params["column"]
        lance_field = dataset._ds.lance_schema.field_case_insensitive(column)
        vector_type = lance_field.to_arrow().type if lance_field is not None else None
        if hasattr(vector_type, "storage_type"):
            vector_type = vector_type.storage_type
        is_multivector = (
            vector_type is not None
            and pa.types.is_list(vector_type)
            and pa.types.is_fixed_size_list(vector_type.value_type)
        )
        params = dict(self._params)
        q = params["q"]
        # `is_nested` does not know fixed-size lists in PyArrow 14.
        is_nested = pa.types.is_nested(q.type) or pa.types.is_fixed_size_list(q.type)
        # Like `nearest`, refuse nulls. Joining the vectors would drop a null one.
        if q.null_count or (is_nested and q.flatten().null_count):
            raise ValueError("Query vector values must be non-null")
        if is_multivector:
            vector_type = vector_type.value_type
            dim = vector_type.list_size
            if is_nested:
                for size in pc.list_value_length(q).to_pylist():
                    if size != dim:
                        raise ValueError(
                            f"Query vector size {size} does not match the "
                            f"multivector column size {dim}"
                        )
                # The search takes the vectors joined into a flat array. Join the
                # exact values: without a dataset a nested query becomes Float32.
                q = params["q"] = q.flatten()
            if len(q) == 0 or len(q) % dim != 0:
                raise ValueError(
                    f"Query vector size {len(q)} is not a positive multiple of "
                    f"the multivector column size {dim}"
                )
        # A flat multivector query may hold several vectors, so the single-vector
        # width check that comes with the dataset only applies to single-vector columns.
        inner = _build_vector_search_query(
            dataset=None if is_multivector else dataset, **params
        )
        if is_nested and not is_multivector:
            raise ValueError(
                f"Column '{column}' holds one vector per row, so a VectorSearchQuery "
                f"on it takes a single query vector, got {q.type}"
            )
        inner["q"] = _cast_query_to_element_type(inner["q"], vector_type.value_type)
        return inner


@_coerce_source.register(LanceScanner)
def _lance_scanner_source(data_obj: LanceScanner, schema=None) -> _WriteSource:
    return _cast_source(_lance_scanner_source_uncast(data_obj, schema), schema)


def _writes_blob_values(data_obj: LanceScanner, requested: Optional[pa.Schema]) -> bool:
    """Whether a write has to read the values of the blobs in this scan.

    By default a scan returns descriptors, which say where the scanned dataset
    stores each blob. They mean nothing in another dataset. A scan that sets
    ``blob_handling``, or a request for the descriptor type, is left alone.
    """
    if data_obj._snapshot is None or data_obj._snapshot["_blob_handling"] is not None:
        return False
    blobs = [
        field for field in data_obj.projected_schema if _contains_blob_field(field)
    ]
    return bool(blobs) and not (
        requested is not None
        and any(
            field.name in requested.names
            and requested.field(field.name).type == field.type
            for field in blobs
        )
    )


def _lance_scanner_source_uncast(
    data_obj: LanceScanner, requested: Optional[pa.Schema]
) -> _WriteSource:
    if type(data_obj) is not LanceScanner:
        return _WriteSource.from_reader(data_obj.to_reader())
    blob_values = _writes_blob_values(data_obj, requested)
    open_reader = (
        data_obj._scanner.to_logical_blobs if blob_values else data_obj.to_reader
    )
    snapshot = data_obj._snapshot
    replayable = False
    if snapshot is not None:
        defaults = vars(ScannerBuilder(data_obj._ds)).copy()
        defaults.pop("ds")
        # These settings preserve source values and order. Expressions, searches,
        # callbacks, and sorting can change results across otherwise valid scans.
        stable_options = {
            "_columns",
            "_limit",
            "_offset",
            "_batch_size",
            "_batch_size_bytes",
            "_io_buffer_size",
            "_batch_readahead",
            "_fragment_readahead",
            "_fragments",
            "_with_row_id",
            "_with_row_address",
            "_use_stats",
            "_use_scalar_index",
            "_include_deleted_rows",
            "_late_materialization",
            "_blob_handling",
            "_strict_batch_size",
            "_row_addr_allowlist",
            "_row_addr_blocklist",
        }
        replayable = snapshot.keys() == defaults.keys() and all(
            key in stable_options or value == defaults[key]
            for key, value in snapshot.items()
        )
    if not replayable:
        return _WriteSource.from_reader(open_reader())
    if blob_values:
        return _WriteSource(data_obj._scanner.logical_blob_schema(), open_reader)
    return _WriteSource(data_obj.projected_schema, open_reader)
