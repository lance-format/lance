# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors
"""Exercise ordinary indexed search in separate processes for each arm."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import lance
import numpy as np
import pyarrow as pa


def query(path):
    ds = lance.dataset(path)
    q = np.ones(32, dtype=np.float32)
    scan = ds.scanner(columns=["id"], nearest=dict(column="vector", q=q, k=5,
                      nprobes=8, refine_factor=64), prefilter=True, filter="grp = 2")
    return scan.to_table()["id"].to_pylist()


def main():
    with tempfile.TemporaryDirectory() as root:
        for stable in (False, True):
            p = Path(root) / str(stable)
            rng = np.random.default_rng(13)
            ids = np.arange(2048)
            grp = ids % 8
            centers = rng.normal(size=(8, 32)).astype(np.float32) * 30
            vec = (centers[grp] + rng.normal(size=(len(ids), 32))).astype(np.float32)
            tbl = pa.table(dict(id=ids, grp=grp,
                           vector=pa.FixedSizeListArray.from_arrays(pa.array(vec.ravel()), 32)))
            ds = lance.write_dataset(tbl, p, max_rows_per_file=256,
                                     max_rows_per_group=256, enable_stable_row_ids=stable)
            ds.create_index("vector", "IVF_RQ", num_partitions=8, num_bits=5,
                            metric="l2", ivf_centroids=centers)
            ds.create_scalar_index("grp", "BTREE")
            ds.delete("id < 64")
            live = ids[(grp == 2) & (ids >= 64)]
            oracle = live[np.argsort(np.square(vec[live].astype(np.float64) - 1).sum(1))[:5]]
            for toggle in ("0", "1"):
                env = dict(os.environ, LANCE_EXPERIMENT_RESIDENT_EMPTY=toggle,
                           LANCE_RQ_RESIDENT_COLUMNS="true")
                result = subprocess.check_output([sys.executable, __file__, str(p)], env=env)
                assert json.loads(result) == oracle.tolist(), (stable, toggle, result, oracle)
            print(f"stable={stable} equals exact top five after deletes")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        print(json.dumps(query(sys.argv[1])))
    else:
        main()
