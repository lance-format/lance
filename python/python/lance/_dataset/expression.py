# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Regroup PyArrow filter expressions that are nested too deeply."""

from __future__ import annotations

import ctypes
import struct
from bisect import bisect_left
from dataclasses import dataclass
from itertools import accumulate
from math import isqrt
from typing import Any, NamedTuple

import pyarrow as pa
import pyarrow.compute as pc

# The functions behind `&` and `|`.
_CHAIN_FUNCTIONS = (b"and_kleene", b"or_kleene")

# PyArrow pickles an expression as a list of tokens, in prefix order: a call is
# ("call", name), its arguments, and ("end", name).
_Token = tuple[bytes, bytes]


class _Work(NamedTuple):
    """What PyArrow converts to write an expression to Substrait."""

    # Calls, and fields and literals if they may take as long
    calls: int = 0
    # Units of 64 bytes, of values that are converted one by one, as in `isin`.
    # Values without any bytes, as of the null type, are not counted.
    values: int = 0
    # Units of 64 bytes, of a single value, such as a long string
    content: int = 0

    def total(self) -> int:
        # 64 bytes are up to 64 values, which take less time than 8 calls.
        return self.calls + 8 * (self.values + self.content)


def _call_work(own: int, times: int, arguments: list[_Work]) -> _Work:
    calls, values, content = (times * sum(work) for work in zip(_Work(), *arguments))
    return _Work(own + calls, values, content)


@dataclass
class _Operand:
    """An argument of a call, with limits for the work to write it.

    PyArrow converts the arguments of most calls twice, and those of some, such as
    ``if_else``, once.
    """

    # The tokens, with a list in place of the tokens of each argument of a call
    tokens: list[Any]
    # Counts `&` and `|` only, which convert their arguments twice
    least: _Work
    # As if every call converts its arguments twice
    most: _Work
    # The function and both sides of `&` or `|`
    function: bytes = b""
    sides: tuple[_Operand, ...] = ()


def balance_and_or(expression: pc.Expression) -> pc.Expression:
    """Regroup long chains of ``&`` or ``|`` in *expression* as balanced trees.

    ``a | b | c | d`` is a call inside a call for every operator, and PyArrow
    converts the arguments of these calls to Substrait twice, so the work doubles
    with every level. Grouped as ``(a | b) | (c | d)``, there are only as many levels
    as the logarithm of the length. The operands keep their order, and the result is
    the same, also for nulls.

    A chain is regrouped only if that surely saves work. Other expressions are
    returned as they are.
    """
    # PyArrow has no way to read the operands of an expression, other than its
    # pickled form: a record batch with a column for each literal, and the tokens
    # in the metadata of its schema.
    try:
        deserialize, (pickled,) = expression.__reduce__()
        batch = pa.ipc.open_file(pickled).get_batch(0)
        tokens = _metadata_items(batch.schema)
        balanced = _balance_tokens(tokens, batch)
        if balanced == tokens:
            return expression
        sink = pa.BufferOutputStream()
        schema = batch.schema.with_metadata(pa.KeyValueMetadata(balanced))
        with pa.ipc.new_file(sink, schema) as writer:
            writer.write_batch(batch)
        return deserialize(sink.getvalue())
    except Exception:
        # Some expressions cannot be pickled, such as a column given by its position,
        # and the pickled form is private to PyArrow and may change.
        return expression


def _balance_tokens(tokens: list[_Token], batch: pa.RecordBatch) -> list[_Token]:
    # The arguments so far of each call around the current token
    calls: list[list[_Operand]] = [[]]
    names = []
    fields_left = 0
    for token in tokens:
        key, value = token
        if key == b"call":
            calls.append([])
            names.append(value)
        elif key == b"end":
            if names.pop() != value:
                raise ValueError("unknown form of a call")
            arguments = calls.pop()
            calls[-1].append(_call(value, arguments))
        elif fields_left:
            # A part of the path of a nested field
            calls[-1][-1].tokens.append(token)
            fields_left -= 1
        else:
            values = content = 0
            if key in (b"literal", b"options"):
                literal = batch.column(int(value))
                size = literal.get_total_buffer_size() // 64
                if key == b"options" or pa.types.is_nested(literal.type):
                    values = size
                else:
                    content = size
            elif key == b"nested_field_ref":
                fields_left = int(value)
            least = _Work(0, values, content)
            calls[-1].append(_Operand([token], least, least._replace(calls=1)))

    balanced = []
    # Fails unless every call is closed and one operand is left
    ((root,),) = calls
    remaining: list[Any] = [_balance_chain(root).tokens]
    while remaining:
        item = remaining.pop()
        if isinstance(item, list):
            remaining += reversed(item)
        else:
            balanced.append(item)
    return balanced


def _call(name: bytes, arguments: list[_Operand]) -> _Operand:
    # Other calls of these functions are not written with `&` or `|`.
    if (
        name in _CHAIN_FUNCTIONS
        and len(arguments) == 2
        and arguments[1].tokens[0][0] != b"options"
    ):
        left, right = (
            argument if argument.function == name else _balance_chain(argument)
            for argument in arguments
        )
        return _join(name, left, right)
    operands = [_balance_chain(argument) for argument in arguments]
    return _Operand(
        [(b"call", name), *(operand.tokens for operand in operands), (b"end", name)],
        _call_work(0, 1, [operand.least for operand in operands]),
        _call_work(1, 2, [operand.most for operand in operands]),
    )


def _join(name: bytes, left: _Operand, right: _Operand) -> _Operand:
    return _Operand(
        [(b"call", name), left.tokens, right.tokens, (b"end", name)],
        _call_work(1, 2, [left.least, right.least]),
        _call_work(1, 2, [left.most, right.most]),
        name,
        (left, right),
    )


def _balance_chain(operand: _Operand) -> _Operand:
    """Regroup *operand* if it is a chain, and regrouped takes less work for sure."""
    name = operand.function
    if not name:
        return operand
    chain: list[_Operand] = []
    remaining = [operand]
    while remaining:
        item = remaining.pop()
        if item.function == name:
            remaining += reversed(item.sides)
        else:
            chain.append(item)

    # An operand of four times the work should have one level less, so split where
    # both sides have about the same sum of square roots. The least weight limits
    # the number of levels.
    weights = [isqrt(item.most.total() << 16) for item in chain]
    least_weight = max(weights) // len(chain) + 1
    ends = [0, *accumulate(weight + least_weight for weight in weights)]

    def group(start: int, stop: int) -> _Operand:
        if stop - start == 1:
            return chain[start]
        half = (ends[start] + ends[stop]) // 2
        middle = bisect_left(ends, half, start + 1, stop - 1)
        if middle > start + 1 and half - ends[middle - 1] < ends[middle] - half:
            middle -= 1
        return _join(name, group(start, middle), group(middle, stop))

    balanced = group(0, len(chain))
    before, after = operand.least, balanced.most
    # Either there is no more work of any kind, or the calls that are saved take
    # longer than everything that is left.
    saves_work = after.calls < before.calls and (
        (after.values <= before.values and after.content <= before.content)
        or after.total() < before.calls
    )
    return balanced if saves_work else operand


class _ArrowSchema(ctypes.Structure):
    """The start of ``ArrowSchema`` in the Arrow C data interface."""

    _fields_ = [
        ("format", ctypes.c_char_p),
        ("name", ctypes.c_char_p),
        ("metadata", ctypes.c_void_p),
    ]


_get_capsule_pointer = ctypes.PYFUNCTYPE(
    ctypes.c_void_p, ctypes.py_object, ctypes.c_char_p
)(("PyCapsule_GetPointer", ctypes.pythonapi))


def _metadata_items(schema: pa.Schema) -> list[tuple[bytes, bytes]]:
    """Return the metadata of *schema* with repeated keys, which
    ``schema.metadata`` drops."""
    capsule = schema.__arrow_c_schema__()
    pointer = _get_capsule_pointer(capsule, b"arrow_schema")
    position = _ArrowSchema.from_address(pointer).metadata
    if position is None:
        return []

    def read(size: int) -> bytes:
        nonlocal position
        content = ctypes.string_at(position, size)
        position += size
        return content

    def read_length() -> int:
        return struct.unpack("=i", read(4))[0]

    # The number of items, then the length and content of each key and value
    return [(read(read_length()), read(read_length())) for _ in range(read_length())]
