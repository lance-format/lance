# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Bfloat16 support."""

import operator
import sys
from typing import Any, Optional, Union

import pyarrow as pa

from lance.dependencies import _PANDAS_AVAILABLE
from lance.dependencies import numpy as np

from ..lance import BFloat16
from ..lance import bfloat16_array as bfloat16_array


class BFloat16Array(pa.ExtensionArray):
    """Bfloat16 PyArrow Array."""

    def __repr__(self):
        return "<lance.arrow.BFloat16Array object at 0x%016x>\n%s" % (
            id(self),
            str(self),
        )

    def __str__(self):
        if len(self) < 22:
            return "[\n" + ",\n".join([f"  {v}" for v in self]) + "\n]"
        return (
            "[\n"
            + ",\n".join([f"  {v}" for v in self[:10]])
            + ",\n...\n"
            + ",\n".join([f"  {v}" for v in self[-10:]])
            + "\n]"
        )

    def to_numpy(self, zero_copy_only=False):
        """Convert to a NumPy array.

        This will do a zero-copy conversion.

        The conversion will fail if the array contains null values."""
        if self.null_count > 0:
            raise ValueError("Cannot convert null values to numpy")

        from ml_dtypes import bfloat16

        storage = self.storage
        buffer = storage.buffers()[1]
        array = np.frombuffer(
            buffer, dtype=bfloat16, count=len(storage), offset=storage.offset * 2
        )

        return array

    @classmethod
    def from_numpy(cls, array: np.ndarray):
        """Create a :class:`BFloat16Array` from a NumPy array.

        Can only convert from a NumPy array of dtype ``bfloat16`` from the ``ml_dtypes``
        module.

        Examples
        --------

        >>> import numpy as np
        >>> from ml_dtypes import bfloat16
        >>> from lance.arrow import BFloat16Array
        >>> arr = np.array([1.0, 2.0, 3.0], dtype=bfloat16)
        >>> print(BFloat16Array.from_numpy(arr))
        [
          1,
          2,
          3
        ]
        """
        from ml_dtypes import bfloat16

        if array.dtype != bfloat16:
            raise ValueError("Cannot convert non-bfloat16 values to BFloat16Array")
        if array.ndim != 1:
            raise ValueError("Cannot convert multi-dimensional array to BFloat16Array")
        data = pa.py_buffer(array.tobytes())
        return pa.Array.from_buffers(BFloat16Type(), len(array), [None, data])


class BFloat16Scalar(pa.ExtensionScalar):
    def as_py(self, **kwargs) -> Optional[BFloat16]:
        if self.value is None:
            return None
        else:
            return BFloat16.from_bytes(self.value.as_py(**kwargs))

    def __eq__(self, other: Any):
        if isinstance(other, BFloat16):
            return self.as_py() == other
        elif isinstance(other, BFloat16Scalar):
            return self.as_py() == other.as_py()
        elif isinstance(other, getattr(sys.modules.get("ml_dtypes"), "bfloat16", ())):
            return self.as_py() == BFloat16.from_bytes(other.tobytes())
        else:
            return False


class BFloat16Type(pa.ExtensionType):
    def __init__(self):
        pa.ExtensionType.__init__(self, pa.binary(2), "lance.bfloat16")

    def __arrow_ext_serialize__(self):
        # TODO: encode endianness
        return b""

    @classmethod
    def __arrow_ext_deserialize__(self, storage_type, serialized):
        # TODO: decode endianness
        return BFloat16Type()

    def __arrow_ext_class__(self):
        return BFloat16Array

    def __arrow_ext_scalar_class__(self):
        return BFloat16Scalar

    def to_pandas_dtype(self):
        if not _PANDAS_AVAILABLE:
            raise ModuleNotFoundError(
                "BFloat16Type.to_pandas_dtype requires the 'pandas' module to be "
                "installed"
            )
        return PandasBFloat16Type()


if _PANDAS_AVAILABLE:
    from pandas import NA, DataFrame, Index, Series, isna
    from pandas.api.extensions import (
        ExtensionArray,
        ExtensionDtype,
        no_default,
        register_extension_dtype,
    )
    from pandas.api.indexers import check_array_indexer
    from pandas.api.types import is_integer, is_iterator

    # Define Pandas and register Pandas extensions
    @register_extension_dtype
    class PandasBFloat16Type(ExtensionDtype):
        kind = "f"
        na_value = None
        name = "lance.bfloat16"
        names = None
        type = BFloat16
        _is_numeric = True

        def __from_arrow__(
            self, array: Union[pa.Array, pa.ChunkedArray]
        ) -> ExtensionArray:
            return PandasBFloat16Array(array)

        def construct_array_type(self):
            return PandasBFloat16Array

        @classmethod
        def construct_from_string(cls, string):
            if string == "lance.bfloat16":
                return cls()
            else:
                raise TypeError(f"Cannot construct a '{cls.__name__}' from '{string}'")

    class PandasBFloat16Array(ExtensionArray):
        dtype = PandasBFloat16Type()
        # Above other extension arrays, so that they leave comparisons to this one.
        __pandas_priority__ = 1500

        def __init__(self, data):
            self.data = data

        @classmethod
        def _from_sequence(
            cls, scalars, *, dtype: PandasBFloat16Type, copy: bool = False
        ):
            if is_iterator(scalars):
                # The NA fallback below reads the values more than once.
                scalars = list(scalars)
            try:
                data = bfloat16_array(scalars)
            except TypeError:
                # Nullable pandas columns use NA where the native constructor
                # expects None. A floating NaN is a valid bfloat16 value.
                if not any(value is NA for value in scalars):
                    raise
                data = bfloat16_array(
                    [None if value is NA else value for value in scalars]
                )
            return PandasBFloat16Array(data)

        def __getitem__(self, item):
            if isinstance(item, int) or is_integer(item):
                return self.data[item].as_py()
            if isinstance(item, slice):
                return PandasBFloat16Array(self.data[item])

            item = check_array_indexer(self, item)
            if not isinstance(item, np.ndarray):
                raise NotImplementedError()
            if np.issubdtype(item.dtype, np.bool_):
                return PandasBFloat16Array(self.data.filter(pa.array(item)))
            return self.take(item)

        def __len__(self):
            return len(self.data)

        def __eq__(self, other):
            return self._compare(other, operator.eq)

        def __ne__(self, other):
            return self._compare(other, operator.ne)

        def __lt__(self, other):
            return self._compare(other, operator.lt)

        def __le__(self, other):
            return self._compare(other, operator.le)

        def __gt__(self, other):
            return self._compare(other, operator.gt)

        def __ge__(self, other):
            return self._compare(other, operator.ge)

        def _compare(self, other, op):
            """Compare like a float32 column with the same values, null as NaN."""
            if isinstance(other, (Series, Index, DataFrame)):
                return NotImplemented
            values = Series(self._to_float32(), copy=False)
            result = op(values, self._comparable(other)).values
            # pandas 3 returns a read-only view, but callers may change a mask.
            return result.copy() if isinstance(result, np.ndarray) else result

        @staticmethod
        def _comparable(other):
            """Replace bfloat16 values, which pandas cannot compare with float32."""
            if isinstance(other, np.ndarray) and other.ndim == 0:
                other = other[()]
            if isinstance(other, (pa.Array, pa.ChunkedArray)):
                if isinstance(other.type, BFloat16Type):
                    other = PandasBFloat16Array(other)
            if isinstance(other, PandasBFloat16Array):
                return other._to_float32()
            if type(other) in (int, float):
                # Round to bfloat16, as NumPy rounds a Python number to float32 for
                # a float32 array. A NumPy scalar keeps its exact value.
                other = BFloat16(other)
            if isinstance(other, BFloat16):
                return np.float32(other.as_float())
            if isinstance(other, (np.ndarray, np.generic)):
                if other.dtype.name == "bfloat16":  # from ml_dtypes
                    return other.astype(np.float32)
                if other.dtype != object:
                    return other
            elif not isinstance(other, (list, tuple)):
                return other
            items = np.asarray(other, dtype=object)
            if not any(isinstance(item, BFloat16) for item in items.flat):
                return other
            result = np.empty(items.shape, dtype=object)
            result.flat = [
                item.as_float()
                if isinstance(item, BFloat16)
                else np.nan
                if item is None or item is NA
                else item
                for item in items.flat
            ]
            return result

        def equals(self, other):
            return (
                isinstance(other, PandasBFloat16Array)
                and np.array_equal(self.isna(), other.isna())
                and np.array_equal(
                    self._to_float32(), other._to_float32(), equal_nan=True
                )
            )

        def _to_float32(self):
            """The exact values, with NaN for nulls. Does not need ml_dtypes."""
            data = self.data
            if isinstance(data, pa.ChunkedArray):
                data = data.combine_chunks()
            storage = data.storage
            if len(storage) == 0:
                return np.empty(0, dtype=np.float32)
            bits = np.frombuffer(
                storage.buffers()[1],
                dtype=np.uint16,
                count=len(storage),
                offset=storage.offset * 2,
            )
            # A bfloat16 value is the upper half of the float32 value.
            values = (bits.astype(np.uint32) << 16).view(np.float32)
            if data.null_count:
                values[self.isna()] = np.nan
            return values

        @property
        def nbytes(self):
            return self.data.nbytes

        def take(self, indices, *, allow_fill=False, fill_value=None):
            indices = np.asarray(indices, dtype=np.intp)
            n = len(self)
            minimum = indices.min(initial=0)
            maximum = indices.max(initial=-1)
            if allow_fill:
                if not isna(fill_value):
                    raise ValueError(
                        "PandasBFloat16Array only supports null as fill_value"
                    )
                if minimum < -1:
                    raise ValueError(
                        "Invalid value in 'indices'. Must be all >= -1 "
                        "when allow_fill is True"
                    )
                if maximum >= n:
                    raise IndexError("indices are out-of-bounds")
                mask = indices == -1 if minimum < 0 else None
                take_indices = pa.array(indices, mask=mask)
            else:
                if minimum < -n or maximum >= n:
                    raise IndexError("indices are out-of-bounds")
                if minimum < 0:
                    indices = np.where(indices < 0, indices + n, indices)
                take_indices = pa.array(indices)
            return PandasBFloat16Array(self.data.take(take_indices))

        def copy(self):
            # Arrow arrays are immutable, so sharing the buffers is safe.
            return PandasBFloat16Array(self.data)

        @classmethod
        def _concat_same_type(cls, to_concat):
            chunks = []
            for array in to_concat:
                if isinstance(array.data, pa.ChunkedArray):
                    chunks.extend(array.data.chunks)
                else:
                    chunks.append(array.data)
            return PandasBFloat16Array(pa.chunked_array(chunks, type=BFloat16Type()))

        def isna(self):
            return self.data.is_null().to_numpy(zero_copy_only=False)

        def astype(self, dtype, copy=True):
            if (
                len(self)
                and isinstance(dtype, np.dtype)
                and dtype in (np.float32, np.float64)
            ):
                try:
                    with np.errstate(invalid="ignore"):
                        result = self.to_numpy(dtype=dtype)
                        nans = np.isnan(result)
                        num_nans = np.count_nonzero(nans)
                        if num_nans != self.data.null_count:
                            # Scalar conversion quiets signaling NaNs. Keep the
                            # bulk result for the other feature values.
                            result[nans] = np.fromiter(
                                self[nans], dtype, count=num_nans
                            )
                        return result
                except ImportError:
                    # pandas casts also work without the optional ml_dtypes.
                    pass
            return super().astype(dtype, copy=copy)

        def to_numpy(self, dtype=None, copy=False, na_value=no_default):
            from ml_dtypes import bfloat16

            data = self.data
            if isinstance(data, pa.ChunkedArray):
                # ChunkedArray.to_numpy() returns the raw 2-byte storage values
                # instead of calling BFloat16Array.to_numpy().
                data = data.combine_chunks()
            storage = data.storage
            values = np.frombuffer(
                storage.buffers()[1],
                dtype=bfloat16,
                count=len(storage),
                offset=storage.offset * 2,
            )
            if data.null_count > 0:
                if na_value is no_default:
                    na_value = self.dtype.na_value
                mask = storage.is_null().to_numpy(zero_copy_only=False)
                # For short columns the extra NaN scan costs more than boxing.
                bulk_fill = len(values) >= 1024 and (
                    type(na_value) is int or type(na_value) is float
                )
                if (
                    (na_value is None or bulk_fill)
                    and dtype is not None
                    and np.dtype(dtype) in (np.float32, np.float64)
                ):
                    # Keep NumPy's object-cast behavior for signaling NaNs.
                    with np.errstate(invalid="ignore"):
                        has_nan = np.isnan(values).any()
                    if not has_nan:
                        result = values.astype(dtype)
                        if na_value is None:
                            result[mask] = np.nan
                        else:
                            # Cast the fill once through object to preserve NumPy's
                            # overflow and underflow behavior under strict settings.
                            fill = np.array([na_value], dtype=object)
                            result[mask] = fill.astype(dtype)
                        return result
                values = values.astype(object)
                values[mask] = na_value
                if dtype is None:
                    # A NaN fill fits in bfloat16; anything else (None, pd.NA)
                    # needs an object array, as before.
                    is_nan = isinstance(na_value, float) and np.isnan(na_value)
                    dtype = bfloat16 if is_nan else object
            if dtype is not None:
                return values.astype(dtype, copy=copy)
            if copy:
                values = values.copy()
            return values

        def __arrow_array__(self, type=None):
            return self.data

        @classmethod
        def from_numpy(cls, array):
            inner = BFloat16Array.from_numpy(array)
            return cls(inner)


pa.register_extension_type(BFloat16Type())
