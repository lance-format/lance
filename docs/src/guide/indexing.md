---
title: Indexing and Search
description: Choose and maintain scalar, vector, and full-text indexes for Lance datasets.
---

# Indexing and Search

Lance indexes accelerate queries without changing the logical contents of a dataset. They are stored alongside the dataset and participate in its transactional versioning.

Use these guides to choose an index and keep it useful as data changes:

- [Scalar Indexes](scalar_indexing.md): accelerate SQL filters on scalar values and arrays with B-tree, bitmap, label-list, zone-map, and other indexes.
- [Full-Text Search](full_text_search.md): index text and run BM25-ranked keyword, phrase, fuzzy, and multi-column queries.
- [Vector Search](vector_search.md): choose an approximate nearest-neighbor index and tune latency, recall, storage, and filtering.

For logical row identity across updates and compaction, see [Stable Row IDs and Lineage](row_ids.md).

## Index Lifecycle

### Create an Index

Create scalar and full-text indexes with `LanceDataset.create_scalar_index`, and vector indexes with `LanceDataset.create_index`:

```python
# A B-tree index on an ID column
dataset.create_scalar_index("id", "BTREE")

# A BM25 full-text index on a text column
dataset.create_scalar_index("text", "INVERTED", with_position=True)

# An IVF_RQ vector index on a fixed-size vector column
dataset.create_index(
    "vector",
    index_type="IVF_RQ",
    num_partitions=256,
)
```

The default index name is `<column>_idx`. Pass `name=...` to choose a different name, which is useful when one column needs indexes for different query patterns.

### Build IVF_PQ from Precomputed Partition Artifacts

If you already computed IVF partition assignments and packed PQ codes outside Lance, stream Arrow batches into `PartitionArtifactBuilder`, finish the artifact at a fresh root URI, and then create a whole-dataset V3 `IVF_PQ` index using that root URI. Never pass a bucket file path or `manifest.json` as `precomputed_partition_artifact_uri`.

Each batch needs three columns by name: `_rowid` (`UInt64`, from a scan of the same dataset snapshot and vector column), `__ivf_part_id` (`UInt32`, in `[0, num_partitions)`), and `__pq_code` (`FixedSizeList<UInt8, pq_code_width>`, no nulls, row-major before Lance transposition). For 4-bit PQ, pack two codeword IDs per byte with the even sub-vector in the low nibble and the odd sub-vector in the high nibble. Skip deleted, null, and non-finite vectors, and repeat `_rowid` for each eligible child of a multivector row.

Pin the same Lance version, dataset snapshot, column, metric, centroids, and codebook across encoding and finalization. `grouped_partitions=True` groups adjacent partition IDs inside temporary bucket files without changing the manifest or index format. `bucket_buffer_rows` sets the rows staged per bucket before flushing. The default is 32,768, or a smaller value that keeps total staging near 128 MiB when `grouped_partitions=True`; an explicit value overrides either default. Larger values write larger contiguous ranges, so the merge reads fewer, larger ranges, at a staging cost of about `bucket_buffer_rows * min(num_partitions, 256) * (12 + pq_code_width)` bytes. Callers own deleting the scratch directory after index creation finishes or after abandoning an attempt.

In Python, pass `batches` (an iterable of `pyarrow.RecordBatch`), NumPy `centroids` (`[P, D]`) and `codebook` (`[M, 2**bits, D/M]`), and optional `opts` storage options for the artifact store:

```python
from lance.indices import PartitionArtifactBuilder

with PartitionArtifactBuilder(uri, 3, 1, storage_options=opts) as writer:
    for batch in batches:
        writer.append_batch(batch)
    files = writer.finish("metadata.json")

dataset.create_index(
    "vector",
    "IVF_PQ",
    metric="L2",
    num_partitions=3,
    num_sub_vectors=2,
    num_bits=4,
    ivf_centroids=centroids,
    pq_codebook=codebook,
    precomputed_partition_artifact_uri=uri,
    storage_options=opts,
    retrain=False,
)
```

In Java, pass `VectorSchemaRoot` batches and flattened `float[]` arrays in the same order:

```java
try (PartitionArtifactBuilder writer =
    PartitionArtifactBuilder.builder(uri, 3, 1).storageOptions(opts).open()) {
  for (VectorSchemaRoot batch : batches) {
    writer.appendBatch(batch);
  }
  List<String> files = writer.finish("metadata.json");
}

IvfBuildParams ivf =
    new IvfBuildParams.Builder()
        .setNumPartitions(3)
        .setCentroids(centroids)
        .setPrecomputedPartitionArtifactUri(uri)
        .setStorageOptions(opts)
        .build();
PQBuildParams pq =
    new PQBuildParams.Builder().setNumSubVectors(2).setNumBits(4).setCodebook(codebook).build();
IndexParams params =
    IndexParams.builder()
        .setVectorIndexParams(VectorIndexParams.withIvfPqParams(DistanceType.L2, ivf, pq))
        .build();
dataset.createIndex(IndexOptions.builder(List.of("vector"), IndexType.IVF_PQ, params).build());
```

### Inspect Indexes and Index Coverage

Use `describe_indices()` for index names, types, indexed columns, segment UUIDs, and indexed row counts. Use `stats.index_stats(name)` for index-specific details and unindexed fragment/row counts:

```python
for index in dataset.describe_indices():
    print(index.name, index.index_type, index.num_rows_indexed)

stats = dataset.stats.index_stats("text_idx")
print(stats["num_indexed_rows"], stats["num_unindexed_rows"])
```

`index_stats` also returns a `segment_formats` list with one entry per segment, in the same order as `segments`:

| Key                                                | Meaning                                                                                                                                                                                                                                                                                                                                 |
| -------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `uuid`                                             | The UUID of the segment.                                                                                                                                                                                                                                                                                                                |
| `results_are_row_addrs`                            | On datasets with stable row IDs, `True` means the segment stores row addresses (`(fragment_id << 32) \| offset`). This flag does not indicate FRI support. Without stable row IDs, row IDs and addresses coincide, so ignore this flag.                                                                                                 |
| `minor_version`, `current_minor_version`, `behind` | The minor version of the layout the segment was written in, the minor version its index type writes now, and whether the segment is behind. Only a dataset that tracks minor versions (see `start_tracking_index_minor_versions()`) has segments behind; `optimize_indices(max_rows_to_upgrade=...)` rebuilds them within a row budget. |

After an append, `num_segments_behind` can be zero even when `num_unindexed_rows` is positive. With `max_rows_to_upgrade`, Lance skips the usual pass over unindexed fragments. To [index the new rows](#maintain-indexes-after-appends), call `optimize_indices()` separately without this option.

A minor version upgrade preserves the index version. It does not migrate segments from stable row IDs to row addresses.

On a dataset with stable row IDs, [deferred compaction](compaction.md) requires every index to store row addresses and apply the fragment reuse index (FRI). This check covers the first requirement:

```python
for index in dataset.describe_indices():
    stats = dataset.stats.index_stats(index.name)
    if not all(s["results_are_row_addrs"] for s in stats["segment_formats"]):
        print(f"{index.name} does not store row addresses")
```

Even if every segment passes, custom or legacy index plugins without fragment reuse index support (or JSON indices over unsupported target indices) still block deferred compaction on these datasets. See [FRI support for tables with stable row IDs](performance.md#tables-with-stable-row-ids).

To verify that a query uses a scalar index, inspect the execution plan. Scalar-index acceleration appears as `ScalarIndexQuery` or `MaterializeIndex`:

```python
print(dataset.scanner(filter="id >= 100").explain_plan())
```

### Maintain Indexes after Appends

Appending data does not automatically add it to existing indexes. By default, searches combine indexed results with unindexed scans, so newly appended rows remain visible. As unindexed data grows, latency can increase.

Call `optimize_indices()` periodically to index new data. This does not retrain vector models by default:

```python
dataset.insert(new_rows)
dataset.optimize.optimize_indices(index_names=["text_idx", "vector_idx"])
```

Omit `index_names` to optimize all indexes.

To see which fragments still need indexing, check `coverage.uncovered_fragment_ids` before and after optimization. This example creates one fragment and then appends a second.

```python
import lance
import pyarrow as pa

ds = lance.write_dataset(pa.table({"id": [1, 2]}), "memory://index-coverage")
ds.create_scalar_index("id", "BTREE", name="id_idx")
ds.insert(pa.table({"id": [3, 4]}))

coverage = ds.index_scan_statistics("id_idx").coverage
assert coverage is not None
assert list(coverage.uncovered_fragment_ids) == [1]

ds.optimize.optimize_indices(index_names=["id_idx"])
coverage = ds.index_scan_statistics("id_idx").coverage
assert coverage is not None
assert list(coverage.uncovered_fragment_ids) == []
```

If `coverage` is `None`, coverage is unknown. Try `include_segment_stats=True` to resolve cases such as fragment reuse after compaction. This can read index files. An empty `uncovered_fragment_ids` means every fragment is covered, but does not verify individual row membership.

Avoid inferring coverage from `describe_indices()` alone. Its segment `fragment_ids` bitmap is empty when the bitmap is missing.

By default, a scalar or full-text index writes its newest segment again to add the new rows, and a vector index adds one more segment. If you append and optimize often, set `segment_size_ratio` to merge only the small segments. Large segments are then rarely written again, and the number of segments stays small:

```python
dataset.optimize.optimize_indices(segment_size_ratio=1.5)
```

For vector indexes, use `retrain=True` when the data distribution has changed enough that existing IVF centroids or quantizer models no longer provide good recall:

```python
dataset.optimize.optimize_indices(index_names=["vector_idx"], retrain=True)
```

Retraining rebuilds the selected indexes and can be expensive. See [Index Maintenance](vector_search.md#index-maintenance) for the vector-specific tradeoff.

`fast_search=True` limits searches to indexed coverage and can skip recently appended unindexed data. Use it only when lower latency is more important than seeing every newly appended row.

Updates stored in overlay files also affect index visibility. Lance excludes stale index entries in every search mode. The following table describes whether the changed rows are then evaluated using their current values:

| Query                                    | Default search        | `fast_search=True`    |
| ---------------------------------------- | --------------------- | --------------------- |
| Scalar filtering                         | Evaluate changed rows | Evaluate changed rows |
| Vector search, full-text search, MinHash | Evaluate changed rows | Skip changed rows     |

Vector and MinHash searches remain approximate. Full-text search scores need not match a freshly rebuilt index on every query path.

### Compaction and Rebuilding

Physical rewrites can invalidate row addresses used by indexes. Run compaction before rebuilding or optimizing indexes, and let Lance perform the index remap rather than preserving stale row addresses. Stable row IDs preserve logical row identity across updates and compaction, but they do not by themselves eliminate index maintenance: scalar and full-text indexes still store row addresses, while vector indexes store stable row IDs by default. See [Relationship to Indexes and Compaction](row_ids.md#relationship-to-indexes-and-compaction).

See [Table Maintenance](read_and_write.md#table-maintenance), [Compaction Algorithm](compaction.md), and [Performance Guide](performance.md) for compaction, remapping, memory, and cache details.

### Drop or Replace an Index

Drop an index by name:

```python
dataset.drop_index("id_idx")
```

To change tokenizer settings, index type, distance metric, or training parameters, create the index again with `replace=True` and the same name. For scalar indexes, `replace=True` is the default; for vector indexes, pass it explicitly.
