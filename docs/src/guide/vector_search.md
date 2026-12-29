---
title: Vector Search
description: Choose vector indexes, run nearest-neighbor queries, and tune recall, latency, filtering, and index maintenance.
---

# Vector Search

Lance supports exact nearest-neighbor search without an index and approximate nearest-neighbor (ANN) search with vector indexes. Vector columns should use an Arrow fixed-size list or fixed-shape tensor type with a consistent dimension.

This guide covers the Python (`pylance`), Rust (`lance`), and Java (`org.lance:lance-core`) SDKs. For runnable end-to-end examples, see the [Vector Search Quickstart](../quickstart/vector-search.md), [Rust Quickstart](../quickstart/rust.md), and [Java Quickstart](../quickstart/java.md).

## Search without an Index

Configure a nearest-neighbor scan to retrieve the `k` nearest rows. Include `_distance` in projected columns when specifying an explicit column list:

=== "Python"

    ```python
    result = dataset.to_table(
        columns=["id", "category", "_distance"],
        nearest={
            "column": "vector",
            "q": query_vector,
            "k": 10,
        },
    )
    ```

=== "Rust"

    ```rust
    use arrow_array::{Float32Array, RecordBatch};
    use futures::TryStreamExt;

    let query = Float32Array::from(query_vector);
    let batches: Vec<RecordBatch> = dataset
        .scan()
        .project(&["id", "category", "_distance"])?
        .nearest("vector", &query, 10)?
        .try_into_stream()
        .await?
        .try_collect()
        .await?;
    ```

=== "Java"

    ```java
    import org.apache.arrow.vector.ipc.ArrowReader;
    import org.lance.ipc.LanceScanner;
    import org.lance.ipc.Query;
    import org.lance.ipc.ScanOptions;
    import java.util.Arrays;

    ScanOptions options =
        new ScanOptions.Builder()
            .columns(Arrays.asList("id", "category", "_distance"))
            .nearest(
                new Query.Builder()
                    .setColumn("vector")
                    .setKey(queryVector)
                    .setK(10)
                    .build())
            .build();
    try (LanceScanner scanner = dataset.newScan(options);
        ArrowReader reader = scanner.scanBatches()) {
      while (reader.loadNextBatch()) {
        // process reader.getVectorSchemaRoot()
      }
    }
    ```

Without a usable vector index, Lance computes distances against the vectors in the search scope. This is exact and is useful as a correctness baseline. To force exact search even when an index exists, set `nearest["use_index"] = False` (Python), `.use_index(false)` (Rust), or `.setUseIndex(false)` (Java).

Supported distance metrics include:

- `l2` (also `euclidean`): squared Euclidean distance; smaller is closer.
- `cosine`: cosine distance; smaller is closer.
- `dot`: dot-product distance; smaller is closer.

Use the same metric for index creation and querying. Dot-product search may require vector normalization when the intended ranking is cosine-like.

## Choose an Index Type

All `IVF_*` indexes first partition vectors with an inverted-file (IVF) coarse quantizer. At query time, Lance searches selected partitions and then ranks candidates using the index's storage format.

| Index family | Candidate storage | Strengths | Tradeoffs |
|---|---|---|---|
| `IVF_FLAT` | Original vectors | Exact distances within searched partitions; no vector quantizer training | Larger index and more candidate I/O |
| `IVF_PQ` | Product-quantized vectors | Small index and low candidate I/O | Lower recall without enough probes/refinement; requires `num_sub_vectors` |
| `IVF_SQ` | Scalar-quantized vectors | Simple compression with more information per dimension than typical PQ | More storage than PQ |
| `IVF_RQ` | RaBitQ-quantized vectors | Compact quantization with multi-bit distance estimates | Tune `num_bits`; higher bits improve estimates but increase build work and storage |
| `IVF_HNSW_FLAT` | Original vectors plus HNSW graph | Graph navigation within IVF partitions; exact candidate distances | Larger graph and storage overhead |
| `IVF_HNSW_SQ` | Scalar-quantized vectors plus HNSW graph | Graph search with compressed candidate storage | More build parameters and graph overhead |
| `IVF_HNSW_PQ` | Product-quantized vectors plus HNSW graph | Graph search with small candidate storage | Quantization and graph tuning both affect recall |
| `IVF_HNSW_RQ` | RaBitQ-quantized vectors plus HNSW graph | Graph search with compact multi-bit candidate storage | Quantization and graph tuning both affect recall |

**Start with `IVF_RQ` for most vector-search workloads.** It provides compact storage and multi-bit distance estimates without requiring PQ sub-vector configuration. Use `IVF_PQ` when its smaller index footprint or GPU-accelerated training is important, and `IVF_HNSW_*` when graph-based search fits your latency and recall requirements. Validate the choice against measured recall and latency on representative data rather than selecting by index size alone.

See [Performance Guide](performance.md#vector-index) for index-size formulas and training memory estimates.

## Create a Vector Index

Create an `IVF_RQ` index with the default 5-bit RaBitQ configuration:

=== "Python"

    ```python
    dataset.create_index(
        "vector",
        index_type="IVF_RQ",
        metric="l2",
        num_partitions=256,
    )
    ```

=== "Rust"

    ```rust
    use lance::index::vector::VectorIndexParams;
    use lance::index::DatasetIndexExt;
    use lance_index::IndexType;
    use lance_linalg::distance::MetricType;

    let params = VectorIndexParams::ivf_rq(256, 5, MetricType::L2);
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &params, true)
        .await?;
    ```

=== "Java"

    ```java
    import org.lance.index.DistanceType;
    import org.lance.index.IndexOptions;
    import org.lance.index.IndexParams;
    import org.lance.index.IndexType;
    import org.lance.index.vector.VectorIndexParams;
    import java.util.Collections;

    VectorIndexParams vecParams =
        VectorIndexParams.ivfRq(256, (byte) 5, DistanceType.L2);
    dataset.createIndex(
        IndexOptions.builder(
                Collections.singletonList("vector"),
                IndexType.IVF_RQ,
                IndexParams.builder().setVectorIndexParams(vecParams).build())
            .replace(true)
            .build());
    ```

The default `num_bits=5` is a good starting point for recall. Use `num_bits=1` when minimizing index size and build I/O is more important, then measure recall because searches cannot use the multi-bit distance estimate.

Create an `IVF_PQ` or `IVF_HNSW_SQ` index when those alternatives better fit your workload:

=== "Python"

    ```python
    dataset.create_index(
        "vector",
        index_type="IVF_PQ",
        metric="l2",
        num_partitions=256,
        num_sub_vectors=16,
    )

    dataset.create_index(
        "vector",
        index_type="IVF_HNSW_SQ",
        metric="l2",
        num_partitions=256,
        m=20,
        ef_construction=100,
    )
    ```

=== "Rust"

    ```rust
    use lance_index::vector::{
        hnsw::builder::HnswBuildParams, ivf::IvfBuildParams, sq::builder::SQBuildParams,
    };

    let pq_params = VectorIndexParams::ivf_pq(256, 8, 16, MetricType::L2, 50);
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &pq_params, true)
        .await?;

    let hnsw_params = VectorIndexParams::with_ivf_hnsw_sq_params(
        MetricType::L2,
        IvfBuildParams::new(256),
        HnswBuildParams::default().num_edges(20).ef_construction(100),
        SQBuildParams::default(),
    );
    dataset
        .create_index(&["vector"], IndexType::Vector, None, &hnsw_params, true)
        .await?;
    ```

=== "Java"

    ```java
    import org.lance.index.vector.HnswBuildParams;
    import org.lance.index.vector.IvfBuildParams;
    import org.lance.index.vector.SQBuildParams;

    VectorIndexParams pqParams =
        VectorIndexParams.ivfPq(256, 8, 16, DistanceType.L2, 50);
    dataset.createIndex(
        IndexOptions.builder(
                Collections.singletonList("vector"),
                IndexType.IVF_PQ,
                IndexParams.builder().setVectorIndexParams(pqParams).build())
            .replace(true)
            .build());

    VectorIndexParams hnswParams =
        VectorIndexParams.withIvfHnswSqParams(
            DistanceType.L2,
            new IvfBuildParams.Builder().setNumPartitions(256).build(),
            new HnswBuildParams.Builder().setM(20).setEfConstruction(100).build(),
            new SQBuildParams.Builder().build());
    dataset.createIndex(
        IndexOptions.builder(
                Collections.singletonList("vector"),
                IndexType.IVF_HNSW_SQ,
                IndexParams.builder().setVectorIndexParams(hnswParams).build())
            .replace(true)
            .build());
    ```

Important creation parameters:

- `num_partitions`: number of IVF partitions. More partitions reduce work per probe but require more probes for comparable recall.
- `num_sub_vectors`: number of PQ sub-vectors. Required for PQ variants.
- `num_bits`: quantization bit width where supported. RQ defaults to 5 bits; PQ supports 4 or 8 bits.
- `ivf_centroids`, `pq_codebook`: optional pre-trained model artifacts.
- `m`, `max_level`, `ef_construction`: HNSW graph connectivity and build-time search parameters.
- `accelerator="cuda"` or `"mps"`: optional GPU acceleration for IVF_PQ training when the corresponding support is installed.

The default index name is `<column>_idx`. Vector index creation uses `replace=False` by default, so pass `replace=True` explicitly to replace an existing index with the same name.

### Save IVF centroids for a later build in Python

Before a long index build, use the experimental `IndicesBuilder` API to train the IVF model separately. Save it outside the dataset directory so you can retry the build with the same centroids and distance metric.

This example uses a local `vectors.lance` dataset with at least 128 `float32` vectors in the `vector` column. Training samples 32 rows per partition for four partitions.

```python
import lance
from lance.indices import IndicesBuilder

dataset = lance.dataset("vectors.lance")
model = IndicesBuilder(dataset, "vector").train_ivf(
    num_partitions=4, distance_type="l2", sample_rate=32
)
model.save("ivf.lance")
```

In a new Python process, reopen the dataset and load the model from the same directory. Lance infers the partition count from the centroids, skips k-means, and still assigns vectors to partitions and writes the index.

```python
import lance
from lance.indices import IvfModel

dataset = lance.dataset("vectors.lance")
model = IvfModel.load("ivf.lance")
dataset.create_index(
    "vector",
    "IVF_FLAT",
    metric=model.distance_type,
    ivf_centroids=model.centroids,
)
```

`model.save()` writes a Lance file. Pass the loaded centroids to `ivf_centroids` as shown above. The separate `ivf_centroids_file` parameter expects a NumPy `.npy` file of shape `(num_partitions, dimension)`.

## Tune Search Parameters

Use `search_effort` to choose a calibrated partition-routing target without
selecting a fixed number of partitions:

| Search effort | Routing recall target | Use |
| --- | --- | --- |
| `0.1` | 80% mean | Favor lower query cost |
| `0.25` | 90% mean | Balance quality and query cost |
| `0.5` (default) | 95% mean | Preserve the default Auto policy |
| `1.0` | Search all available partitions | Check routing losses; caller maximum still applies |

```python
result = dataset.to_table(
    nearest={
        "column": "vector", "q": query_vector, "k": 10,
        "search_effort": 0.25,
    }
)
```

The calibrated profiles apply to L2, cosine and dot with `k <= 100000`.
For a fixed effort, the probe budget adapts to both the metric and `k` while the
target stays the same.
Targets describe average coverage of the true neighbors' partitions on unfiltered
calibration data. They are not guarantees for each query, dataset, or final Recall@k.
Quantization, refinement, filtering and HNSW search can change final recall.
Measure these settings on representative queries before choosing one.

Effort is continuous in `[0, 1]`; budgets interpolate between the listed anchors.
Zero starts at the caller minimum, with at least one available partition.
For L2, cosine and dot, Auto uses the calibrated profiles through `k=100000`
on unfiltered data. Through `k=10000`, a filter that provides a segment-local
row count raises the initial probe budget as if `k` were divided by the eligible
fraction: when 1% of the rows are eligible, `k=10` uses the budget of `k=1000`.
The budget of `k=100000` is the limit. Above `k=10000`, a filter or deletions
can increase the initial probe budget. When the filter provides a segment-local row count,
Auto uses the eligible fraction to estimate the work needed for additional
matches. With deletions alone, L2 also accounts for the query's centroid
distances. Above `k=100000`, Auto extrapolates the float-metric probe cap
from its last two calibrated endpoints.

An explicit effort overrides `nprobes`. Explicit `minimum_nprobes` and
`maximum_nprobes` still apply. Filters can trigger further probing to fill
the result within those bounds.

Use `nprobes` and `refine_factor` to trade recall for query work:

=== "Python"

    ```python
    result = dataset.to_table(
        nearest={
            "column": "vector",
            "q": query_vector,
            "k": 10,
            "nprobes": 20,
            "refine_factor": 5,
        }
    )
    ```

=== "Rust"

    ```rust
    let batches: Vec<RecordBatch> = dataset
        .scan()
        .nearest("vector", &query, 10)?
        .nprobes(20)
        .refine(5)
        .try_into_stream()
        .await?
        .try_collect()
        .await?;
    ```

=== "Java"

    ```java
    ScanOptions options =
        new ScanOptions.Builder()
            .nearest(
                new Query.Builder()
                    .setColumn("vector")
                    .setKey(queryVector)
                    .setK(10)
                    .setNprobes(20)
                    .setRefineFactor(5)
                    .build())
            .build();
    try (LanceScanner scanner = dataset.newScan(options);
        ArrowReader reader = scanner.scanBatches()) {
      while (reader.loadNextBatch()) {
        // process reader.getVectorSchemaRoot()
      }
    }
    ```

- `nprobes`: number of IVF partitions to search. Higher values usually improve recall and increase latency.
- `refine_factor`: retrieve up to `k * refine_factor` candidates, re-rank them using more accurate distances, and return the top `k`.
- `minimum_nprobes`, `maximum_nprobes`: bounds for adaptive probing.
- `ef`: HNSW search breadth for HNSW-based indexes.

Use `quantized_refine_factor` for refinement from stored index data. For flat
`IVF_RQ`, it overfetches one-bit candidates and reranks them with the most accurate
stored RQ representation. `IVF_SQ` already scans at its full eight-bit precision,
so it uses that scan directly. For `IVF_HNSW_SQ`, the factor expands the graph
candidate pool and reuses distances computed during graph search at the native
eight-bit precision.
An explicit `ef` must be at least `k * quantized_refine_factor * refine_factor`
(missing factors are 1). The default grows with that candidate budget.

=== "Python"

    ```python
    result = dataset.to_table(
        nearest={
            "column": "vector", "q": query_vector, "k": 10,
            "quantized_refine_factor": 4,
        }
    )
    ```

=== "Rust"

    ```rust
    let mut scanner = dataset.scan();
    scanner.nearest("vector", &query_vector, 10)?.quantized_refine(4);
    let result = scanner.try_into_batch().await?;
    ```

=== "Java"

    ```java
    Query query = new Query.Builder()
        .setColumn("vector").setKey(queryVector).setK(10)
        .setQuantizedRefineFactor(4).build();
    ```

The quantized stage scores indexed candidates without reading original vectors.
Projecting original vector columns still reads them. Adding `refine_factor` performs
exact refinement afterward and reads originals for those candidates. Unindexed
fragments and stale overlay rows also read original vectors. Distance bounds
apply before truncation. Other quantizers, legacy indices, and multivectors are
unsupported. Fully indexed queries without filters, fragment subsets, external
masks, or stale overlays can reuse completed partition results within the same
snapshot and session cache budget. Immutable index data is cached independently.

Measure recall against exact search:

```python
exact = dataset.to_table(
    nearest={"column": "vector", "q": query_vector, "k": 10, "use_index": False}
)
approx = dataset.to_table(
    nearest={"column": "vector", "q": query_vector, "k": 10, "nprobes": 20}
)
recall = len(set(exact["id"].to_pylist()) & set(approx["id"].to_pylist())) / 10
```

Use a representative set of query vectors and report average recall, not just a single query. A recall target alone is not sufficient: compare latency under the same data, filter, cache, and storage conditions.

## Batch Queries

Pass several query vectors in one call to search them together. Lance returns up
to `k` rows per query vector and prepends a non-null `query_index` column holding
the zero-based position of the query that produced each row.

=== "Python"

    ```python
    import numpy as np

    queries = np.stack([query_vector_a, query_vector_b])  # shape (num_queries, dim)
    result = dataset.to_table(
        columns=["id", "_distance"],
        nearest={"column": "vector", "q": queries, "k": 10, "nprobes": 20},
    )
    ```

=== "Rust"

    ```rust
    use std::sync::Arc;
    use arrow_array::{FixedSizeListArray, Float32Array};
    use arrow_schema::{DataType, Field};

    // `flat_queries` holds num_queries * dim values, one query after another.
    let queries = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Float32, true)),
        dim,
        Arc::new(Float32Array::from(flat_queries)),
        None,
    )?;
    let batches: Vec<RecordBatch> = dataset
        .scan()
        .project(&["id", "_distance"])?
        .nearest("vector", &queries, 10)?
        .nprobes(20)
        .try_into_stream()
        .await?
        .try_collect()
        .await?;
    ```

=== "Java"

    ```java
    float[][] queries = {queryVectorA, queryVectorB};
    ScanOptions options =
        new ScanOptions.Builder()
            .columns(Arrays.asList("id", "_distance"))
            .nearest(
                new Query.Builder()
                    .setColumn("vector")
                    .setKeys(queries)
                    .setK(10)
                    .setNprobes(20)
                    .build())
            .build();
    ```

A scan-level `limit` or `offset` applies to the combined result, not to each
query. Batch queries need a fixed-size vector column (not a multivector column),
and the dataset must not already have a `query_index` column.

On IVF indexes without HNSW, Lance reads each probed partition once for all the
queries in the batch that probe it, with fixed or adaptive `nprobes`, and each
query still ranks only its own candidates. Lance searches each query separately
instead when:

- the index uses HNSW;
- some target fragments are not covered by the index (unless `fast_search` is
  set), indexed rows have newer vector overlays, or an external row mask is set;
- `minimum_nprobes` is 0;
- `nprobes` is adaptive and `query_parallelism` is -1 or greater than 1, a
  `refine_factor` is set, or the index is `IVF_RQ`;
- a `quantized_refine_factor` is set.

## Filter Vector Search

The `prefilter` scanner option controls when SQL filtering happens relative to top-k selection:

=== "Python"

    ```python
    # Filter candidates before selecting top-k
    result = dataset.scanner(
        nearest={"column": "vector", "q": query_vector, "k": 10},
        filter="category = 'science'",
        prefilter=True,
    ).to_table()
    ```

=== "Rust"

    ```rust
    // Filter candidates before selecting top-k
    let batches: Vec<RecordBatch> = dataset
        .scan()
        .filter("category = 'science'")?
        .prefilter(true)
        .nearest("vector", &query, 10)?
        .try_into_stream()
        .await?
        .try_collect()
        .await?;
    ```

=== "Java"

    ```java
    // Filter candidates before selecting top-k
    ScanOptions options =
        new ScanOptions.Builder()
            .filter("category = 'science'")
            .prefilter(true)
            .nearest(
                new Query.Builder()
                    .setColumn("vector")
                    .setKey(queryVector)
                    .setK(10)
                    .build())
            .build();
    try (LanceScanner scanner = dataset.newScan(options);
        ArrowReader reader = scanner.scanBatches()) {
      while (reader.loadNextBatch()) {
        // process reader.getVectorSchemaRoot()
      }
    }
    ```

- `prefilter=False` (default): select top-k first and then apply the SQL filter. Rejected rows are not replaced, so fewer than `k` rows may be returned.
- `prefilter=True`: restrict candidates to rows matching the SQL filter before selecting top-k. This is usually the desired behavior for metadata-constrained retrieval, although it can be more expensive and does not make an approximate index exact.

A [scalar index](scalar_indexing.md) on the metadata column can accelerate prefiltering. Deletions and explicit fragment scopes restrict candidates regardless of the prefilter setting.

## Combine Full-Text and Vector Search

Use `filter` with `search_filter` and `expr_filter` to combine full-text and vector search in one scanner:

```python
from lance.query import MatchQuery

result = dataset.scanner(
    nearest={"column": "vector", "q": query_vector, "k": 10},
    filter={
        "search_filter": MatchQuery("machine learning", "text"),
        "expr_filter": "category = 'science'",
    },
).to_table()
```

Build the required inverted index on the text column and vector index on the embedding column. See [Full-Text Search](full_text_search.md) for text-index configuration and query types.

## Select a Logical Index by Name

A single vector column can carry multiple vector indices with distinct names—for example, different distance metrics (`l2` and `cosine`) or different index structures with the same metric (such as `IVF_PQ` and `IVF_HNSW_SQ`). Without an explicit name, Lance selects the first metric-compatible vector index in the dataset snapshot's metadata order. Pass an explicit index name to target a specific logical index:

=== "Python"

    ```python
    # Dictionary form via to_table() / scanner()
    result = dataset.to_table(
        nearest={
            "column": "vector",
            "q": query_vector,
            "k": 10,
            "index_name": "vector_hnsw",
        }
    )

    # ScannerBuilder form
    from lance.dataset import ScannerBuilder

    result = (
        ScannerBuilder(dataset)
        .nearest("vector", query_vector, k=10, index_name="vector_hnsw")
        .to_scanner()
        .to_table()
    )

    # Vector query filter on full-text search
    from lance.dataset import VectorSearchQuery
    from lance.query import MatchQuery

    result = dataset.to_table(
        full_text_query=MatchQuery("machine learning", "text"),
        filter=VectorSearchQuery("vector", query_vector, k=20, index_name="vector_hnsw"),
        prefilter=True,
    )
    ```

=== "Rust"

    ```rust
    let mut scanner = dataset.scan();
    scanner.nearest("vector", &query_vector, 10)?;
    scanner.with_vector_index_name("vector_hnsw")?;
    let batch = scanner.try_into_batch().await?;
    ```

=== "Java"

    ```java
    import org.lance.ipc.LanceScanner;
    import org.lance.ipc.Query;
    import org.lance.ipc.ScanOptions;

    ScanOptions options =
        new ScanOptions.Builder()
            .nearest(
                new Query.Builder()
                    .setColumn("vector")
                    .setKey(queryVector)
                    .setK(10)
                    .setIndexName("vector_hnsw")
                    .build())
            .build();
    try (LanceScanner scanner = dataset.newScan(options);
        ArrowReader reader = scanner.scanBatches()) {
      while (reader.loadNextBatch()) {
        // process reader.getVectorSchemaRoot()
      }
    }
    ```

=== "SQL"

    Pass `index_name` inside the `vector_json` argument of `vector_search()` or `hybrid()`:

    ```sql
    SELECT id, _distance
    FROM vector_search(
        'docs',
        '{"column": "vector", "q": [0.1, 0.2], "index_name": "vector_hnsw"}',
        '{"limit": 10}'
    )
    ORDER BY _distance;
    ```

    In `hybrid()`, `vector_json.index_name` selects the vector index independently from `options_json.index_name` (which selects the full-text index).

When `metric` / `distance_metric` is omitted, the search uses the selected index's metric—including for flat fallback over unindexed fragments or rows. Empty names are rejected when configuring the search, and unknown indices, non-vector indices, column mismatches, metric mismatches, `use_index=False`, and explicit `index_segments` UUIDs from another index fail during planning rather than falling back to another index or brute-force search.

An index with empty or partial fragment coverage remains valid: uncovered fragments are scanned with flat KNN using the selected index's metric unless `fast_search` is enabled. Named selection applies to ordinary `Dataset` queries; MemWAL queries do not support this option.

## Index Maintenance

Appending rows does not automatically add them to existing vector indexes. By default, Lance combines index results with exact search over unindexed data, so new rows remain visible while unindexed search cost grows.

Incrementally add new data to an index:

=== "Python"

    ```python
    dataset.optimize.optimize_indices(index_names=["vector_idx"])
    ```

=== "Rust"

    ```rust
    use lance_index::optimize::OptimizeOptions;

    dataset
        .optimize_indices(
            &OptimizeOptions::new().index_names(vec!["vector_idx".to_string()]),
        )
        .await?;
    ```

=== "Java"

    ```java
    import org.lance.index.OptimizeOptions;
    import java.util.Collections;

    dataset.optimizeIndices(
        OptimizeOptions.builder()
            .indexNames(Collections.singletonList("vector_idx"))
            .build());
    ```

By default, this assigns new vectors to the existing IVF partitions and quantizer models without retraining. If the new data has a substantially different distribution, retrain the index:

=== "Python"

    ```python
    dataset.optimize.optimize_indices(index_names=["vector_idx"], retrain=True)
    ```

=== "Rust"

    ```rust
    dataset
        .optimize_indices(
            &OptimizeOptions::retrain().index_names(vec!["vector_idx".to_string()]),
        )
        .await?;
    ```

=== "Java"

    ```java
    dataset.optimizeIndices(
        OptimizeOptions.builder()
            .indexNames(Collections.singletonList("vector_idx"))
            .retrain(true)
            .build());
    ```

Retraining is more expensive but can restore recall when existing centroids or codebooks no longer represent the data well.

Use `fast_search=True` only when it is acceptable to skip recently appended unindexed data. Inspect index coverage before choosing it:

```python
stats = dataset.stats.index_stats("vector_idx")
print(stats["num_unindexed_rows"], stats["num_indexed_rows"])
```

For distributed index builds, see [Distributed Indexing](distributed_indexing.md). For general index inspection, replacement, and compaction, see [Indexing and Search](indexing.md#index-lifecycle).
