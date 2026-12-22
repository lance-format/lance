# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import struct

import numpy as np
import pytest
from datagen import read_fvecs


def test_read_fvecs(tmp_path):
    path = tmp_path / "vectors.fvecs"
    path.write_bytes(struct.pack("<iffiff", 2, 1, 2, 2, 3, 4))

    np.testing.assert_array_equal(read_fvecs(path, 2, 2), [[1, 2], [3, 4]])
    np.testing.assert_array_equal(read_fvecs(path, 1, 2), [[1, 2]])


@pytest.mark.parametrize(
    "second_record, error",
    [
        (struct.pack("<if", 2, 3), "complete vectors"),
        (struct.pack("<iff", 1, 3, 4), "dimension"),
    ],
)
def test_invalid_fvecs(tmp_path, second_record, error):
    path = tmp_path / "vectors.fvecs"
    path.write_bytes(struct.pack("<iff", 2, 1, 2) + second_record)

    with pytest.raises(ValueError, match=error):
        read_fvecs(path, 2, 2)
