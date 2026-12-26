# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import io
from typing import TYPE_CHECKING, Any, Optional, Union

import pyarrow as pa

if TYPE_CHECKING:
    import PIL.Image
    import torch


class HuggingFaceConverter:
    """
    Utility class for from PyArrow RecordBatch to Huggingface internal Type
    """

    def __init__(self, ds_info: dict[str, Any]):
        """Create HuggingFaceConverter from Huggingface dataset info"""
        self.ds_info = ds_info

    def _to_pil_image(
        self, scalar: pa.StructScalar, mode: Optional[str], *, decode: bool
    ) -> Optional["PIL.Image.Image"]:
        import PIL.Image
        import PIL.ImageOps

        row = scalar.as_py()
        if row is None:
            return None
        source = row["path"] if row.get("bytes") is None else io.BytesIO(row["bytes"])
        image = PIL.Image.open(source)
        if mode:
            # Some formats (e.g. ICNS) report their final mode only after loading.
            image.load()
        # Pillow can load all pixels in getexif() for PNG images without an EXIF
        # header. Only inspect metadata already exposed by the decoder, or
        # JPEG files, whose EXIF metadata is available before loading pixels.
        if (
            decode
            and ("exif" in image.info or image.format == "JPEG")
            and image.getexif().get(0x0112, 1) in range(2, 9)
        ):
            with image:
                image = PIL.ImageOps.exif_transpose(image)
        if mode and image.mode != mode:
            with image:
                return image.convert(mode)
        return image

    def to_pytorch(
        self, col: str, array: pa.Array
    ) -> Optional[Union["torch.Tensor", list[Optional["PIL.Image.Image"]]]]:
        try:
            feature = self.ds_info["info"]["features"][col]
        except KeyError:
            # Not covered in the features
            return None
        if feature["_type"] == "Image":
            decode = feature.get("decode", True)
            mode = feature.get("mode") if decode else None
            return [self._to_pil_image(x, mode, decode=decode) for x in array]
        raise NotImplementedError(
            f"Conversion to {feature['_type']} is not implemented"
        )
