# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors
"""Measure how many partitions of a Hamming IVF index hold the nearest rows.

Usage: measure.py [--bits BITS] [--queries QUERIES.npy] OUTPUT.npz VECTORS.npy...

The files hold packed binary vectors (uint8, rows x bytes); --bits keeps the first
BITS bits, a multiple of 64. Without --queries, 4,000 random rows are held out as
queries and the others are indexed. For every query and k, the output has the
number of nearest rows found in the first 1, 2, ... partitions in probing order.
"""

import argparse
import math
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor

import lance
import numpy as np
import pyarrow as pa
from lance._dataset.index import VectorIndexReader

HELD_OUT = 4_000
ROWS_PER_PARTITION = 4_096
CHUNK = 262_144
# The anchors and the check points of benchmarks/auto-ivf-effort.
K = np.array(
    [1, 2, 5, 10, 11, 20, 50, 100, 101, 150, 200, 201, 300, 500, 501, 750, 1_000]
    + [1_001, 1_500, 2_000, 3_000, 5_000, 7_500, 10_000, 10_001, 15_000, 20_000]
    + [30_000, 50_000, 75_000, 100_000]
)


def build(vectors, directory):
    """Index the vectors and return the centroids and the partition of every row."""
    rows, width = vectors.shape
    column = pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel()), width)
    dataset = lance.write_dataset(
        pa.table({"vector": column}), directory, max_rows_per_file=rows
    )
    partitions = math.ceil(rows / ROWS_PER_PARTITION)
    dataset.create_index(
        "vector", "IVF_FLAT", metric="hamming", num_partitions=partitions
    )
    membership = np.full(rows, -1, dtype=np.int32)
    reader = VectorIndexReader(dataset, "vector_idx")
    for partition in range(reader.num_partitions()):
        # One fragment: the row ids are the positions.
        membership[reader.read_partition(partition)["_rowid"].to_numpy()] = partition
    assert (membership >= 0).all()
    index = dataset.stats.index_stats("vector_idx")["indices"][0]
    return np.array(index["centroids"], dtype=np.uint8), membership


def coverage(query, words, membership, rank):
    """Rows found in each partition, in probing order, for every k.

    Hamming distances are integers with many ties, so every row as near as the
    k-th one counts, up to k of them.
    """
    rows = len(membership)
    distances = np.zeros(rows, dtype=np.uint16)
    for start in range(0, rows, CHUNK):
        part = slice(start, start + CHUNK)
        for word, column in zip(query, words):
            distances[part] += np.bitwise_count(column[part] ^ word)
    smaller = np.cumsum(np.bincount(distances))
    limits = np.searchsorted(smaller, K)
    near = np.flatnonzero(distances <= limits[-1])
    distances, ranks = distances[near], rank[membership[near]]
    found = [
        np.cumsum(np.bincount(ranks[distances <= limit], minlength=len(rank)))
        for limit in limits
    ]
    return np.minimum(found, K[:, None]).astype(np.uint32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int)
    parser.add_argument("--queries")
    parser.add_argument("output")
    parser.add_argument("vectors", nargs="+")
    arguments = parser.parse_args()
    output, width = arguments.output, arguments.bits and arguments.bits // 8
    vectors = np.concatenate([np.load(file)[:, :width] for file in arguments.vectors])
    if arguments.queries:
        queries = np.load(arguments.queries)[:, :width]
    else:
        held_out = np.zeros(len(vectors), dtype=bool)
        chosen = np.random.default_rng(2249).choice(
            len(vectors), HELD_OUT, replace=False
        )
        held_out[chosen] = True
        queries, vectors = vectors[held_out], vectors[~held_out]
    with tempfile.TemporaryDirectory(dir=os.path.dirname(output) or ".") as directory:
        centroids, membership = build(vectors, directory)
    words = np.ascontiguousarray(vectors).view(np.uint64).T.copy()
    del vectors
    queries, centroids = queries.copy().view(np.uint64), centroids.view(np.uint64)
    scores = np.stack(
        [
            np.bitwise_count(query ^ centroids).sum(1, dtype=np.uint16)
            for query in queries
        ]
    )
    order = np.argsort(scores, axis=1, kind="stable")
    rank = np.argsort(order, axis=1)
    with ThreadPoolExecutor() as pool:
        found = list(
            pool.map(
                lambda i: coverage(queries[i], words, membership, rank[i]),
                range(len(queries)),
            )
        )
    np.savez(
        output,
        k=K,
        scores=np.take_along_axis(scores, order, axis=1),
        found=np.array(found),
        rows=np.cumsum(
            np.bincount(membership, minlength=len(centroids))[order], axis=1
        ),
    )


if __name__ == "__main__":
    main()
