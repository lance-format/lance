# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Extensions to PyArrows."""

import json
import typing
from pathlib import Path
from typing import Callable, Iterable, Optional, Union

import pyarrow as pa
import pyarrow.compute as pc

from ._arrow.bf16 import (  # noqa: F401
    BFloat16,
    BFloat16Array,
    BFloat16Type,
)
from .dependencies import _PANDAS_AVAILABLE
from .dependencies import numpy as np
from .lance import Statistics as Statistics
from .lance import StatisticsAccumulator as StatisticsAccumulator
from .lance import bfloat16_array

__all__ = [
    "BFloat16",
    "BFloat16Array",
    "BFloat16Type",
    "bfloat16_array",
    "cast",
    "EncodedImageType",
    "FixedShapeImageTensorType",
    "ImageArray",
    "ImageScalar",
    "ImageURIArray",
    "ImageURIType",
    "Statistics",
    "StatisticsAccumulator",
]

# pandas is optional, so its bf16 extension array joins the namespace and __all__
# only when it is installed.
if _PANDAS_AVAILABLE:
    from ._arrow.bf16 import PandasBFloat16Array  # noqa: F401

    __all__.append("PandasBFloat16Array")


def _is_pyarrow_string_type(t: pa.DataType) -> bool:
    # TODO: allow string_view once available?
    return pa.types.is_string(t) or pa.types.is_large_string(t)


def _is_pyarrow_binary_type(t: pa.DataType) -> bool:
    # TODO: allow binary_view once available?
    return pa.types.is_binary(t) or pa.types.is_large_binary(t)


def _to_logical_order(
    tensors: pa.FixedShapeTensorArray,
) -> tuple[pa.FixedSizeListArray, list[int]]:
    """Return the storage of permuted tensors in their logical order, and its shape.

    ``shape`` is the physical shape of each tensor, and logical axis ``j`` is the
    physical axis ``permutation[j]``.
    """
    tensor_type = tensors.type
    shape = list(tensor_type.shape)
    permutation = list(tensor_type.permutation)
    storage = tensors.storage
    num_tensors = len(storage)
    list_size = storage.type.list_size
    values = storage.values.slice(storage.offset * list_size, num_tensors * list_size)
    physical_shape = (num_tensors, *shape)
    axes = (0, *(axis + 1 for axis in permutation))
    if pa.types.is_uint8(values.type) and values.null_count == 0:
        # Transpose the bytes directly instead of building a full grid of indices.
        # flatten copies even when moving a singleton axis leaves a contiguous view.
        pixels = values.to_numpy().reshape(physical_shape)
        logical_values = pa.array(pixels.transpose(axes).flatten())
    else:
        indices = np.arange(len(values)).reshape(physical_shape)
        logical_values = values.take(pa.array(indices.transpose(axes).reshape(-1)))
    validity = None
    if storage.null_count:
        validity = storage.is_valid().buffers()[1]
    logical_storage = pa.Array.from_buffers(
        storage.type,
        num_tensors,
        [validity],
        null_count=storage.null_count,
        children=[logical_values],
    )
    return logical_storage, [shape[axis] for axis in permutation]


class ImageURIType(pa.ExtensionType):
    def __init__(self, storage_type: pa.DataType = pa.string()):
        # TODO: allow string_view once available?
        if not _is_pyarrow_string_type(storage_type):
            raise ValueError("storage_type must be a string type")
        pa.ExtensionType.__init__(self, storage_type, "lance.arrow.image_uri")

    def __arrow_ext_serialize__(self):
        return b""

    @classmethod
    def __arrow_ext_deserialize__(cls, storage_type, serialized):
        return ImageURIType(storage_type)

    def __arrow_ext_class__(self):
        return ImageURIArray

    def __arrow_ext_scalar_class__(self):
        return ImageURIScalar

    def __reduce__(self):
        # Workaround to ensure pickle works in earlier versions of PyArrow
        # https://github.com/apache/arrow/issues/35599
        return type(self).__arrow_ext_deserialize__, (
            self.storage_type,
            self.__arrow_ext_serialize__(),
        )


class EncodedImageType(pa.ExtensionType):
    def __init__(self, storage_type: pa.DataType = pa.binary()):
        # TODO: use pa.BinaryView once available?
        if not _is_pyarrow_binary_type(storage_type):
            raise ValueError("storage_type must be a binary type")
        pa.ExtensionType.__init__(self, storage_type, "lance.arrow.encoded_image")

    def __arrow_ext_serialize__(self):
        return b""

    @classmethod
    def __arrow_ext_deserialize__(cls, storage_type, serialized):
        return EncodedImageType(storage_type)

    def __arrow_ext_class__(self):
        return EncodedImageArray

    def __arrow_ext_scalar_class__(self):
        return EncodedImageScalar

    def __reduce__(self):
        # Workaround to ensure pickle works in earlier versions of PyArrow
        # https://github.com/apache/arrow/issues/35599
        return type(self).__arrow_ext_deserialize__, (
            self.storage_type,
            self.__arrow_ext_serialize__(),
        )


class FixedShapeImageTensorType(pa.ExtensionType):
    def __init__(self, arrow_type: pa.DataType, shape):
        self.shape = shape
        self.arrow_type = arrow_type
        assert len(shape) > 0

        length = 1
        for dim in shape:
            length *= dim

        pa.ExtensionType.__init__(
            self,
            pa.list_(arrow_type, length),
            "lance.arrow.fixed_shape_image_tensor",
        )

    def __arrow_ext_serialize__(self):
        serialized = json.dumps({"shape": self.shape}).encode()
        return serialized

    @classmethod
    def __arrow_ext_deserialize__(cls, storage_type, serialized):
        deserialized = json.loads(serialized.decode())
        return FixedShapeImageTensorType(storage_type.value_type, deserialized["shape"])

    def __arrow_ext_class__(self):
        return FixedShapeImageTensorArray

    def __arrow_ext_scalar_class__(self):
        return FixedShapeImageTensorScalar

    def __reduce__(self):
        # Workaround to ensure pickle works in earlier versions of PyArrow
        # https://github.com/apache/arrow/issues/35599
        return type(self).__arrow_ext_deserialize__, (
            self.storage_type,
            self.__arrow_ext_serialize__(),
        )


pa.register_extension_type(ImageURIType())
pa.register_extension_type(EncodedImageType())
pa.register_extension_type(FixedShapeImageTensorType(pa.uint8(), (0,)))


class ImageArray(pa.ExtensionArray):
    def __repr__(self):
        return "<lance.arrow.%s object at 0x%016x>\n%s" % (
            type(self).__name__,
            id(self),
            repr(self.to_pylist()),
        )

    @classmethod
    def from_array(cls, images):
        """
        Create an one of subclasses of ImageArray from input data.

        Parameters
        ----------
        images : Union[pa.StringArray, pa.BinaryArray, pa.FixedShapeTensorArray,
            pa.ChunkedArray, Iterable]

        Returns
        -------
        Union[ImageURIArray, EncodedImageArray, FixedShapeImageTensorArray]
        """
        if isinstance(images, pa.ChunkedArray):
            images = (
                images.combine_chunks()
                if images.chunks
                else pa.nulls(0, type=images.type)
            )

        if isinstance(images, (pa.StringArray, pa.LargeStringArray)):
            return pa.ExtensionArray.from_storage(ImageURIType(images.type), images)
        elif isinstance(images, (pa.BinaryArray, pa.LargeBinaryArray)):
            return pa.ExtensionArray.from_storage(EncodedImageType(images.type), images)
        elif isinstance(images, pa.FixedShapeTensorArray):
            permutation = images.type.permutation
            if permutation is not None and list(permutation) != sorted(permutation):
                # The image type has no permutation, so store each tensor in
                # its logical order rather than reinterpreting the physical one.
                storage, shape = _to_logical_order(images)
            else:
                storage, shape = images.storage, images.type.shape
            value_type = images.type.value_type
            typ = FixedShapeImageTensorType(value_type, shape)
            return pa.ExtensionArray.from_storage(typ, storage)
        elif isinstance(
            images, (ImageURIArray, EncodedImageArray, FixedShapeImageTensorArray)
        ):
            return images
        elif isinstance(images, (list, tuple, Iterable)):
            return pa.ExtensionArray.from_storage(
                ImageURIType(), pa.array(images, type=pa.string())
            )

        else:
            raise TypeError("Cannot build a ImageArray from {}".format(type(images)))


class ImageURIArray(ImageArray):
    """
    Array of image URIs. URIs may represent local files or remote files on the web,
    S3 or GCS if they are accessible by the machine executing this.
    """

    @classmethod
    def from_uris(
        cls,
        uris: Union[
            pa.StringArray,
            pa.LargeStringArray,
            pa.ChunkedArray,
            Iterable[Union[str, Path]],
        ],
    ):
        """
        Create an ImageURIArray from an array or iterable of URIs (such as a list).

        Parameters
        ----------
        uris : Union[pa.StringArray, pa.LargeStringArray, pa.ChunkedArray,
            Iterable[Union[str, Path]]]

        Returns
        -------
        ImageURIArray
            Array of image URIs

        Examples
        --------
        >>> uris = ["file:///tmp/1.png"]
        >>> ImageURIArray.from_uris(uris)
        <lance.arrow.ImageURIArray object at 0x...>
        ['file:///tmp/1.png']
        """
        if isinstance(uris, pa.ChunkedArray):
            uris = uris.combine_chunks() if uris.chunks else pa.nulls(0, type=uris.type)

        storage: pa.Array
        if isinstance(uris, (pa.StringArray, pa.LargeStringArray)):
            storage = uris
        elif isinstance(uris, Iterable):
            unwrapped = (
                uri.as_py() if isinstance(uri, pa.Scalar) else uri for uri in uris
            )
            storage = pa.array(
                (None if uri is None else str(uri) for uri in unwrapped),
                type=pa.string(),
            )
        else:
            raise TypeError("Cannot build a ImageURIArray from {}".format(type(uris)))

        return cls.from_storage(ImageURIType(storage.type), storage)

    def read_uris(self, storage_type=pa.binary()) -> "EncodedImageArray":
        """
        Read the images from the URIs into memory and return an EncodedImageArray

        Parameters
        ----------
        storage_type : pa.DataType, optional
            The storage type to use for the encoded images. Default is pa.binary().
            To support arrays with more than 2GiB of data, use pa.large_binary().

        Returns
        -------
        EncodedImageArray
            Array of encoded images

        Examples
        --------
        >>> import os
        >>> from PIL import Image
        >>> Image.new("RGBA", (1, 1), (42, 42, 42, 255)).save("1.png")
        >>> uris = [os.path.abspath("1.png")]
        >>> uri_array = ImageURIArray.from_uris(uris)
        >>> uri_array.read_uris()
        <lance.arrow.EncodedImageArray object at 0x...>
        ...
        """
        from urllib.error import URLError
        from urllib.parse import urlparse
        from urllib.request import Request, urlopen

        from pyarrow import fs

        def download(url):
            req = Request(url)
            try:
                return urlopen(req).read()
            except URLError as e:
                if hasattr(e, "reason"):
                    print("Failed to reach the server: ", e.reason)
                elif hasattr(e, "code"):
                    print(
                        "The server could not fulfill the request. Error code: ",
                        getattr(e, "code"),
                    )

        images = []
        for uri in self.storage.to_pylist():
            if uri is None:
                images.append(None)
                continue
            parsed_uri = urlparse(uri)
            if parsed_uri.scheme in ("http", "https"):
                images.append(download(uri))
            else:
                filesystem, path = fs.FileSystem.from_uri(uri)
                with filesystem.open_input_stream(path) as f:
                    images.append(f.read())

        return EncodedImageArray.from_storage(
            EncodedImageType(storage_type), pa.array(images, type=storage_type)
        )


class EncodedImageArray(ImageArray):
    """
    Array of encoded images. Images may be encoded in any format. Format is not stored
    by the array but can typically be inferred from the image bytes. Alternatively a
    separate record of encoding can be kept in a separate array outside this library.
    """

    def __repr__(self):
        prefix = f"<lance.arrow.{type(self).__name__} object at 0x{id(self):016x}>"
        if len(self) == 0:
            return f"{prefix}\n[]"
        first_image = self.storage[0].as_py()
        if first_image is None:
            suffix = ", .." if len(self) > 1 else ""
            return f"{prefix}\n[None{suffix}]"

        def pillow_metadata_decoder(image):
            import io

            from PIL import Image

            return Image.open(io.BytesIO(image))

        decoders = (("PIL", pillow_metadata_decoder),)
        decoder = None

        for libname, metadata_decoder in decoders:
            try:
                __import__(libname)
                decoder = metadata_decoder
                break
            except ImportError:
                pass

        metadata = f"\n[{decoder(first_image)!r}, ..]" if decoder else None
        return f"{prefix}{metadata}\n{first_image[:30]!r}"

    def to_tensor(
        self,
        decoder: Optional[
            Callable[
                [Union[pa.BinaryArray, pa.LargeBinaryArray]],
                Union[np.ndarray, pa.FixedShapeTensorArray],
            ]
        ] = None,
    ):
        """
        Decode encoded images and return a FixedShapeImageTensorArray

        Parameters
        ----------
        decoder : Callable[pa.binary()], optional
            A function that takes a binary array and returns a numpy.ndarray
            or pa.fixed_shape_tensor. If not provided, will attempt to use
            pillow.

        Returns
        -------
        FixedShapeImageTensorArray
            Array of images as tensors

        Examples
        --------
        >>> import os
        >>> from PIL import Image
        >>> Image.new("RGBA", (1, 1), (42, 42, 42, 255)).save("1.png")
        >>> uris = [os.path.abspath("1.png")]
        >>> encoded_image_array = ImageURIArray.from_uris(uris).read_uris()
        >>> encoded_image_array.to_tensor()
        <lance.arrow.FixedShapeImageTensorArray object at 0x...>
        [[42, 42, 42, 255]]
        """

        if not hasattr(pa, "FixedShapeTensorType"):
            raise NotImplementedError("This function requires PyArrow >= 12.0.0")

        if not decoder:

            def pillow_decoder(
                images,
            ) -> Union["np.ndarray", pa.FixedShapeTensorArray]:
                import io

                from PIL import Image

                decoded = [
                    None if img is None else np.asarray(Image.open(io.BytesIO(img)))
                    for img in images.to_pylist()
                ]
                present = [pixels for pixels in decoded if pixels is not None]
                if len(present) == len(decoded):
                    return np.stack(present)
                if not present:
                    raise ValueError(
                        "Cannot infer the image shape because every image is null"
                    )
                # Keep null images null: give them zero pixels of the decoded
                # shape and mark their slots invalid.
                filler = np.zeros_like(present[0])
                pixels = np.ascontiguousarray(
                    np.stack([filler if p is None else p for p in decoded])
                )
                shape = list(pixels.shape[1:])
                storage = pa.Array.from_buffers(
                    pa.list_(pa.from_numpy_dtype(pixels.dtype), int(np.prod(shape))),
                    len(decoded),
                    [images.is_valid().buffers()[1]],
                    null_count=len(decoded) - len(present),
                    children=[pa.array(pixels.reshape(-1))],
                )
                tensor_type = pa.fixed_shape_tensor(storage.type.value_type, shape)
                return pa.ExtensionArray.from_storage(tensor_type, storage)

            decoders = [("PIL", pillow_decoder)]
            for libname, decoder_function in decoders:
                try:
                    __import__(libname)
                    decoder = decoder_function
                    break
                except ImportError:
                    pass
            else:
                raise ValueError(
                    "No image decoder available. Please install pillow or pass a "
                    "decoder argument."
                )

        image_array = decoder(self.storage)
        if isinstance(image_array, pa.FixedShapeTensorArray):
            tensor_array = typing.cast("pa.FixedShapeTensorArray", image_array)
            permutation = tensor_array.type.permutation
            if permutation is not None and list(permutation) != sorted(permutation):
                # The image tensor type keeps only the storage, which holds each
                # tensor in its physical order. Reordering the storage itself, rather
                # than converting through NumPy, keeps null images.
                storage, shape = _to_logical_order(tensor_array)
            else:
                storage, shape = tensor_array.storage, list(tensor_array.type.shape)
        else:
            # Building the storage directly keeps the decoder's shape:
            # FixedShapeTensorArray.from_numpy_ndarray may record a singleton axis in
            # a different position, or the physical order of a non-contiguous array.
            pixels = np.ascontiguousarray(image_array)
            shape = list(pixels.shape[1:])
            storage = pa.FixedSizeListArray.from_arrays(
                pa.array(pixels.reshape(-1)), int(np.prod(shape))
            )

        return pa.ExtensionArray.from_storage(
            FixedShapeImageTensorType(storage.type.value_type, shape), storage
        )


# TODO: add VariableShapeImageTensorType once pa.VariableShapeTensorArray is available
class FixedShapeImageTensorArray(ImageArray):
    """
    Array of fixed shape tensors representing image pixels.
    """

    def to_numpy(self):
        """
        Convert FixedShapeImageTensorArray to a numpy.ndarray.

        Returns
        -------
        numpy.ndarray
            Array of images

        Examples
        --------

        >>> import os
        >>> from PIL import Image
        >>> Image.new("RGBA", (1, 1), (42, 42, 42, 255)).save("1.png")
        >>> uris = [os.path.abspath("1.png")]
        >>> tensor_image_array = ImageURIArray.from_uris(uris).read_uris().to_tensor()
        >>> tensor_image_array.to_numpy()
        array([[[[ 42,  42,  42, 255]]]], dtype=uint8)
        """
        ext_type = pa.fixed_shape_tensor(self.storage.type.value_type, self.type.shape)
        tensor_array = pa.ExtensionArray.from_storage(ext_type, self.storage)
        return tensor_array.to_numpy_ndarray()

    def to_encoded(self, encoder=None, storage_type=pa.binary()) -> "EncodedImageArray":
        """
        Encode FixedShapeImageTensorArray to PNG bytes and return an EncodedImageArray.

        Null images stay null.

        Parameters
        ----------
        encoder : Callable[np.ndarray], optional
            A function that takes a numpy.ndarray of images and returns an Arrow array
            with one encoded image each. It receives only the images that are not null.
            The default encoder writes PNG with Pillow and raises ``ValueError``
            for pixel types other than uint8 and uint16, which PNG cannot store
            losslessly. uint16 images must be 2-D; uint8 images can be 2-D or have
            2, 3 or 4 channels. Pass an encoder for other pixel types.
        storage_type : pa.DataType, optional
            The storage type to use for the encoded images. Default is pa.binary().
            To support arrays with more than 2GiB of data, use pa.large_binary().

        Returns
        -------
        EncodedImageArray
            Array of encoded images

        Examples
        --------
        >>> import numpy as np
        >>> arr = np.array([[[[42, 42, 42, 255]]]], dtype=np.uint8)
        >>> arrow_type = pa.from_numpy_dtype(arr.dtype)
        >>> shape = arr.shape[1:]
        >>> tensor_array = pa.FixedShapeTensorArray.from_numpy_ndarray(arr)
        >>> tensor_image_array = FixedShapeImageTensorArray.from_storage(
        ... FixedShapeImageTensorType(arrow_type, shape), tensor_array.storage)
        >>> tensor_image_array.to_encoded()
        <lance.arrow.EncodedImageArray object at 0x...>
        ...
        """

        def pillow_encoder(x):
            import io

            from PIL import Image

            # Pillow before 13 saved int8, int16, int32 and uint32 images as
            # 16-bit PNG and silently rewrote pixels outside [0, 65535].
            if x.dtype not in (np.uint8, np.uint16):
                raise ValueError(
                    f"The default PNG encoder only supports uint8 and uint16 "
                    f"pixels, got {x.dtype}. Pass an encoder argument to encode "
                    f"other pixel types."
                )

            encoded_images = []
            for y in x:
                with io.BytesIO() as buf:
                    Image.fromarray(y).save(buf, format="PNG")
                    encoded_images.append(buf.getvalue())
            return pa.array(encoded_images, type=storage_type)

        if not encoder:
            encoders = (("PIL", pillow_encoder),)
            for libname, encoder_function in encoders:
                try:
                    __import__(libname)
                    encoder = encoder_function
                    break
                except ImportError:
                    pass
            else:
                raise ValueError(
                    "No image encoder available. Please install pillow or pass an "
                    "encoder argument."
                )

        if self.null_count == 0:
            encoded = encoder(self.to_numpy())
        elif self.null_count == len(self):
            encoded = pa.nulls(len(self), storage_type)
        else:
            # A null image has no pixels to encode. Encode the others, then put
            # each one back at its position.
            valid = self.is_valid()
            present = type(self).from_storage(self.type, self.storage.filter(valid))
            mask = valid.to_numpy(zero_copy_only=False)
            positions = pa.array(np.cumsum(mask) - 1, mask=~mask)
            encoded = encoder(present.to_numpy()).take(positions)

        return EncodedImageArray.from_storage(EncodedImageType(storage_type), encoded)


class ImageScalar(pa.ExtensionScalar):
    def as_py(self, **kwargs):
        if self.value is None:
            return None
        return self.value.as_py(**kwargs)


class ImageURIScalar(ImageScalar):
    pass


class EncodedImageScalar(ImageScalar):
    pass


class FixedShapeImageTensorScalar(ImageScalar):
    pass


def _is_bfloat16_target(target_type: Union[pa.DataType, str]) -> bool:
    return isinstance(target_type, BFloat16Type) or target_type in ("bfloat16", "bf16")


# TODO: Deprecate this method once the upstream work (apache/arrow#33103)
# is merged and released.
def cast(
    arr: Union[pa.Array, pa.ChunkedArray],
    target_type: Union[pa.DataType, str],
    *args,
    **kwargs,
) -> Union[pa.Array, pa.ChunkedArray]:
    """Cast an array or chunked array to another data type.

    Extends :meth:`pyarrow.compute.cast` for lance defined extension types.
    In case where the casting can be handled by pyarrow natively, it falls back
    to pyarrow.

    Supported operations:

    - Cast between floating (``float16``, ``float32``, ``float64``) arrays
      and ``bfloat16`` arrays.
    - Cast between FixedSizeListArray of floats (``float16``, ``float32``, ``float64``,
      ``bfloat16``) with the same list size.

    Parameters
    ----------
    arr : pyarrow.Array or pyarrow.ChunkedArray
        Array or chunked array to cast.
    target_type : pyarrow.DataType or str
        Target data type. Accepts anything :meth:`pyarrow.compute.cast` accepts.
        Additionally, accepts strings ``"bfloat16"``, ``"bf16"`` or
        :py:class:`~lance._arrow.bf16.BFloat16Type`.

    """
    is_bf16 = isinstance(arr.type, BFloat16Type)
    to_bf16 = _is_bfloat16_target(target_type)
    is_fsl = (
        pa.types.is_fixed_size_list(arr.type)
        and isinstance(target_type, pa.DataType)
        and pa.types.is_fixed_size_list(target_type)
    )
    if isinstance(arr, pa.ChunkedArray):
        if is_bf16 and to_bf16:
            return arr
        if is_bf16 or to_bf16 or is_fsl:
            if not arr.chunks:
                # A column may have no chunks; cast an empty array to get the type.
                empty = cast(pa.nulls(0, type=arr.type), target_type, *args, **kwargs)
                return pa.chunked_array([], type=empty.type)
            return pa.chunked_array(
                [cast(chunk, target_type, *args, **kwargs) for chunk in arr.chunks]
            )
        return pc.cast(arr, target_type, *args, **kwargs)

    if is_bf16:
        if to_bf16:
            return arr

        from ml_dtypes import bfloat16

        # Casting bf16 to other float types
        float_type = (
            pa.type_for_alias(target_type)
            if isinstance(target_type, str)
            else target_type
        )
        if not pa.types.is_floating(float_type):
            raise ValueError(
                "Only support casting bfloat16 array to floating array,"
                + f"got: {target_type}"
            )
        # Read the values directly so null slots do not make the conversion
        # fail; they are masked out again below.
        storage = arr.storage
        if len(storage) == 0:
            return pa.array([], type=float_type)
        np_arr = np.frombuffer(
            storage.buffers()[1],
            dtype=bfloat16,
            count=len(storage),
            offset=storage.offset * 2,
        )
        float_arr = np_arr.astype(float_type.to_pandas_dtype())
        if not arr.null_count:
            return pa.array(float_arr)
        # Rebase sliced validity bits without unpacking a boolean per row.
        validity = arr.is_valid().buffers()[1]
        return pa.Array.from_buffers(
            float_type,
            len(arr),
            [validity, pa.py_buffer(float_arr)],
            null_count=arr.null_count,
        )
    elif to_bf16:
        from ml_dtypes import bfloat16

        if not pa.types.is_floating(arr.type):
            raise ValueError(
                "Only support casting floating array to bfloat16 array,"
                + f"got: {arr.type}"
            )
        # astype owns the converted values. Keep the read-only snapshot without
        # copying the entire result again in BFloat16Array.from_numpy.
        values = arr.to_numpy(zero_copy_only=False).astype(bfloat16)
        values.setflags(write=False)
        validity = arr.is_valid().buffers()[1] if arr.null_count else None
        return pa.Array.from_buffers(
            BFloat16Type(),
            len(arr),
            [validity, pa.py_buffer(values)],
            null_count=arr.null_count,
        )
    elif is_fsl:
        # Casting fixed size list to fixed size list
        list_type = typing.cast("pa.FixedSizeListType", target_type)
        if arr.type.list_size != list_type.list_size:
            raise ValueError(
                "Only support casting fixed size list to fixed size list "
                f"with the same size, got: {arr.type} to {target_type}"
            )
        # ``arr.values`` ignores the array's offset and length, so slice it.
        list_size = list_type.list_size
        values = arr.values.slice(arr.offset * list_size, len(arr) * list_size)
        values = cast(values, list_type.value_type, *args, **kwargs)
        # Build from buffers so zero-width lists, target child field metadata,
        # and validity bitmaps work across all supported PyArrow versions.
        validity = arr.is_valid().buffers()[1] if arr.null_count else None
        return pa.Array.from_buffers(
            list_type,
            len(arr),
            [validity],
            null_count=arr.null_count,
            children=[values],
        )

    # Fallback to normal cast.
    return pc.cast(arr, target_type, *args, **kwargs)
