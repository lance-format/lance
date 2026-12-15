# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import lance
import metrics
import numpy as np
import pyarrow as pa
import pytest
from lance.torch.bench_utils import ground_truth


@pytest.mark.parametrize("stable_ids", [False, True])
def test_recall_across_fragments(tmp_path, stable_ids):
    table = pa.table(
        {
            "id": [12, 37],
            "vector": pa.array([[1, 2], [3, 4]], type=pa.list_(pa.float32(), 2)),
        }
    )
    ds = lance.write_dataset(
        table, tmp_path, max_rows_per_file=1, enable_stable_row_ids=stable_ids
    )
    query = np.array([[3, 4]], dtype=np.float32)
    expected = ground_truth(ds, "vector", query, k=1, device="cpu").numpy()

    recall, _ = metrics.test_dataset(tmp_path, query, expected, k=1)
    assert recall == 1.0
