# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Run with uv run --no-project --with pylance==0.38.0 --with numpy --with pyarrow datagen.py."""

import shutil
from pathlib import Path

import lance
import numpy as np
import pyarrow as pa

assert lance.__version__ == "0.38.0"

path = Path(__file__).parent / "ivf_rq4_matrix.lance"
shutil.rmtree(path, ignore_errors=True)

rng = np.random.default_rng(38)
n, dim = 80, 8
vecs = rng.standard_normal((n, dim)).astype(np.float32)
vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

table = pa.table(
    {
        "id": pa.array(np.arange(n, dtype=np.int32)),
        "vec": pa.FixedSizeListArray.from_arrays(
            pa.array(vecs.reshape(-1), type=pa.float32()), dim
        ),
    }
)
ds = lance.write_dataset(table, path, max_rows_per_file=40)
ds.create_index(
    "vec",
    index_type="IVF_RQ",
    metric="L2",
    num_partitions=2,
    num_bits=4,
    name="vec_idx",
)

for idx in (0, 40):
    res = ds.to_table(
        nearest={"column": "vec", "q": vecs[idx], "k": 5, "nprobes": 2}
    )
    print(
        f"q={idx}: ids={res['id'].to_pylist()} dists={[round(x, 6) for x in res['_distance'].to_pylist()]}"
    )
    assert res["id"].to_pylist()[0] == idx
