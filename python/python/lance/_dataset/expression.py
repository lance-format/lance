# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Regroup PyArrow filter expressions that are nested too deeply."""

from __future__ import annotations

import ctypes
import struct
from typing import Optional

import pyarrow as pa
import pyarrow.compute as pc

# Shorter chains are fast to write, so keep them as they are.
_MIN_CHAIN_LENGTH = 9

# The functions behind `&` and `|`.
_CHAIN_FUNCTIONS = (b"and_kleene", b"or_kleene")

# PyArrow pickles an expression as a list of tokens, in prefix order: a call is
# ("call", name), its arguments, and ("end", name).
_Token = tuple[bytes, bytes]


def balance_and_or(expression: pc.Expression) -> pc.Expression:
    """Regroup long chains of ``&`` or ``|`` in *expression* as balanced trees.

    ``a | b | c | d`` is a call inside a call for every operator, and the time that
    PyArrow takes to write an expression to Substrait doubles with every level.
    Grouped as ``(a | b) | (c | d)``, there are only as many levels as the
    logarithm of the length. The operands keep their order, and the result is the
    same, also for nulls. An expression without a long chain is returned as it is.
    """
    # PyArrow has no way to read the operands of an expression, other than its
    # pickled form: a record batch with a column for each literal, and the tokens
    # in the metadata of its schema.
    try:
        deserialize, (pickled,) = expression.__reduce__()
    except pa.ArrowNotImplementedError:
        # Such as a column given by its position
        return expression
    batch = pa.ipc.open_file(pickled).get_batch(0)
    tokens = _balance_tokens(_metadata_items(batch.schema))
    if tokens is None:
        return expression
    sink = pa.BufferOutputStream()
    schema = batch.schema.with_metadata(pa.KeyValueMetadata(tokens))
    with pa.ipc.new_file(sink, schema) as writer:
        writer.write_batch(batch)
    return deserialize(sink.getvalue())


def _balance_tokens(tokens: list[_Token]) -> Optional[list[_Token]]:
    """Return *tokens* with balanced chains, or None if they should stay as they are."""
    found_long_chain = False
    # The calls around the current token, with their arguments. An argument is the
    # function and the operands of a chain, or no function and its own tokens.
    calls: list[tuple[bytes, list[tuple[bytes, list[list[_Token]]]]]] = [(b"", [])]
    fields_left = 0
    for token in tokens:
        key, value = token
        if key == b"call":
            calls.append((value, []))
            continue
        if key != b"end":
            arguments = calls[-1][1]
            if fields_left:
                # A part of the path of a nested field
                arguments[-1][1][0].append(token)
                fields_left -= 1
            else:
                arguments.append((b"", [[token]]))
                if key == b"nested_field_ref":
                    fields_left = int(value)
            continue
        name, arguments = calls.pop()
        if name in _CHAIN_FUNCTIONS:
            if len(arguments) != 2 or any(
                operands[0][0][0] == b"options" for _, operands in arguments
            ):
                # Not written with `&` or `|`
                return None
            chain: list[list[_Token]] = []
            for function, operands in arguments:
                if function == name:
                    chain += operands
                else:
                    chain.append(_balanced_chain(function, operands))
            found_long_chain |= len(chain) >= _MIN_CHAIN_LENGTH
            calls[-1][1].append((name, chain))
        else:
            call = [(b"call", name)]
            for function, operands in arguments:
                call += _balanced_chain(function, operands)
            calls[-1][1].append((b"", [call + [token]]))
    return _balanced_chain(*calls[0][1][0]) if found_long_chain else None


def _balanced_chain(name: bytes, operands: list[list[_Token]]) -> list[_Token]:
    if len(operands) == 1:
        return operands[0]
    middle = len(operands) // 2
    return [
        (b"call", name),
        *_balanced_chain(name, operands[:middle]),
        *_balanced_chain(name, operands[middle:]),
        (b"end", name),
    ]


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
