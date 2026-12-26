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
        self, scalar: pa.StructScalar, mode: Optional[str]
    ) -> Optional["PIL.Image.Image"]:
        import PIL.Image

        row = scalar.as_py()
        if row is None:
            return None
        source = row["path"] if row.get("bytes") is None else io.BytesIO(row["bytes"])
        image = PIL.Image.open(source)
        if mode:
            # Some formats (e.g. ICNS) report their final mode only after loading.
            image.load()
            if image.mode != mode:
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
            mode = feature.get("mode") if feature.get("decode", True) else None
            return [self._to_pil_image(x, mode) for x in array]
        raise NotImplementedError(
            f"Conversion to {feature['_type']} is not implemented"
        )
