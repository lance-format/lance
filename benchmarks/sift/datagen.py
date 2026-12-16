#!/usr/bin/env python3
#
import argparse

import lance
import numpy as np
import pyarrow as pa
from lance.arrow import BFloat16Array
from ml_dtypes import bfloat16


def read_fvecs(path, num_vectors, dimension):
    if num_vectors <= 0 or dimension <= 0:
        raise ValueError(
            f"Expected positive sizes, got {num_vectors=} and {dimension=}"
        )
    record = np.dtype([("dimension", "<i4"), ("vector", "<f4", (dimension,))])
    rows = np.fromfile(path, dtype=record, count=num_vectors)
    if len(rows) != num_vectors:
        raise ValueError(f"Expected {num_vectors} complete vectors, got {len(rows)}")
    if not np.all(rows["dimension"] == dimension):
        raise ValueError(f"Expected dimension {dimension} in every fvecs record")
    return rows["vector"]


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("data", help="input dataset (sift_base.fvecs)", metavar="FILE")
    parser.add_argument("out", help="output directory")
    parser.add_argument(
        "-g",
        "--max-rows-per-group",
        type=int,
        default=8192,
        help="Max number of rows per group",
        metavar="NUM",
    )
    parser.add_argument(
        "-m",
        "--max-rows-per-file",
        type=int,
        default=1024 * 1024,
        help="Max number of records per data file",
        metavar="NUM",
    )
    parser.add_argument(
        "-d",
        "--dimension",
        type=int,
        default=128,
        help="Dimension of the vector",
        metavar="NUM",
    )
    parser.add_argument(
        "-t",
        "--datatype",
        help="data type of the vector column",
        choices=["f32", "f16", "bf16"],
        default="f32",
    )
    parser.add_argument(
        "-n",
        "--num-vectors",
        type=int,
        default=1000000,
        help="Number of vectors to generate",
        metavar="NUM",
    )
    args = parser.parse_args()

    vectors = read_fvecs(args.data, args.num_vectors, args.dimension)
    if args.datatype == "bf16":
        values = BFloat16Array.from_numpy(vectors.astype(bfloat16).ravel())
    else:
        dtype = np.float16 if args.datatype == "f16" else np.float32
        values = pa.array(np.asarray(vectors, dtype=dtype, order="C").ravel())

    schema = pa.schema(
        [
            pa.field("id", pa.uint32(), False),
            pa.field("vector", pa.list_(values.type, args.dimension), False),
        ]
    )
    table = pa.Table.from_arrays(
        [
            pa.array(np.arange(args.num_vectors, dtype=np.uint32)),
            pa.FixedSizeListArray.from_arrays(values, list_size=args.dimension),
        ],
        schema=schema,
    )

    lance.write_dataset(
        table,
        args.out,
        max_rows_per_group=args.max_rows_per_group,
        max_rows_per_file=args.max_rows_per_file,
    )


if __name__ == "__main__":
    main()
