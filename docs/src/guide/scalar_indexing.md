---
title: Scalar Indexes
description: Accelerate SQL filters with B-tree, bitmap, label-list, zone-map, n-gram, bloom-filter, and FM indexes.
---

# Scalar Indexes

Scalar indexes accelerate filter pushdown on columns such as IDs, categories, timestamps, text, and arrays of labels. Lance applies the index to produce candidate rows and then evaluates the full filter, so index choice does not change query results.

This page covers exact scalar indexes and substring-oriented indexes. For BM25 text search, see [Full-Text Search](full_text_search.md). For JSON paths, see [JSON Support](json.md#json-indexing).

The workflows below cover the Python (`pylance`), Rust (`lance`), and Java (`org.lance:lance-core`) SDKs.

## Choose an Index Type

| Index type | Typical column or workload | Accelerates | Main limitation |
|---|---|---|---|
| `BTREE` | High-cardinality scalar values, such as IDs and timestamps | Equality, ranges, `IN`, null predicates | Larger than lightweight skipping structures |
| `BITMAP` | Low-cardinality values with many rows per value, such as categories | Equality, small ranges, set membership | Many unique values increase index size and build memory |
| `LABEL_LIST` | List columns whose elements have low cardinality, such as tags | `array_has`, `array_contains`, `array_has_all`, `array_has_any` | Not intended for arbitrary high-cardinality arrays |
| `ZONEMAP` | Approximately sorted columns, such as append-time timestamps | Range predicates by skipping zones | Little benefit when values are randomly distributed |
| `NGRAM` | Substring search in text | `contains(column, 'substring')` | May return candidates that need rechecking; use `INVERTED` for BM25 search |
| `BLOOMFILTER` | Membership-oriented equality checks | Equality and inequality filters | Inexact and limited predicate support |
| `FM` | Exact substring search, including one-character patterns | `contains(column, 'substring')` | Specialized index; use scalar indexes for ordinary comparisons |
| `LISTELEMENT` (experimental) | Fields of the elements of a `list<struct>` column, such as object detections | `any_element(column, 'predicate')`, see [Filtering on elements of a list of structs](read_and_write.md#filtering-on-elements-of-a-list-of-structs) | The predicate must fix the first key |

B-tree is the usual default for scalar columns. Choose bitmap for genuinely low-cardinality columns, and zone maps when data is sorted or nearly sorted. See [Performance Guide](performance.md#indexes) for resource tradeoffs.

## Create Indexes

Create a B-tree index on a high-cardinality ID and a bitmap index on a low-cardinality category:

=== "Python"

    ```python
    import lance
    import pyarrow as pa

    uri = "scalar_indexes.lance"
    table = pa.table(
        {
            "id": pa.array(range(1000), pa.int64()),
            "category": pa.array(["tech", "life"] * 500),
            "created_at": pa.array(range(1000), pa.timestamp("s")),
            "tags": pa.array([["python", "ml"], ["rust"]] * 500),
        }
    )
    dataset = lance.write_dataset(table, uri)

    dataset.create_scalar_index("id", "BTREE")
    dataset.create_scalar_index("category", "BITMAP")
    ```

=== "Rust"

    ```rust
    use lance::index::DatasetIndexExt;
    use lance::Dataset;
    use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
    use lance_index::IndexType;

    let mut dataset = Dataset::open("scalar_indexes.lance").await?;

    dataset
        .create_index(
            &["id"],
            IndexType::Scalar,
            None,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            true,
        )
        .await?;

    dataset
        .create_index(
            &["category"],
            IndexType::Scalar,
            None,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap),
            true,
        )
        .await?;
    ```

=== "Java"

    ```java
    import org.lance.Dataset;
    import org.lance.index.IndexOptions;
    import org.lance.index.IndexParams;
    import org.lance.index.IndexType;
    import org.lance.index.scalar.BTreeIndexParams;
    import org.lance.index.scalar.BitmapIndexParams;
    import java.util.Collections;

    dataset.createIndex(
        IndexOptions.builder(
                Collections.singletonList("id"),
                IndexType.BTREE,
                IndexParams.builder()
                    .setScalarIndexParams(BTreeIndexParams.builder().build())
                    .build())
            .replace(true)
            .build());

    dataset.createIndex(
        IndexOptions.builder(
                Collections.singletonList("category"),
                IndexType.BITMAP,
                IndexParams.builder()
                    .setScalarIndexParams(BitmapIndexParams.builder().build())
                    .build())
            .replace(true)
            .build());
    ```

By default, the index name is `<column>_idx`. In Python `create_scalar_index` replaces an existing index with the same name by default (`replace=True`); in Rust and Java, pass `replace = true` / `.replace(true)` explicitly when replacing an existing index.

For approximately sorted data, a zone map can provide cheap range pruning:

=== "Python"

    ```python
    dataset.create_scalar_index("created_at", "ZONEMAP")
    ```

=== "Rust"

    ```rust
    dataset
        .create_index(
            &["created_at"],
            IndexType::Scalar,
            None,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
            true,
        )
        .await?;
    ```

=== "Java"

    ```java
    import org.lance.index.scalar.ZoneMapIndexParams;

    dataset.createIndex(
        IndexOptions.builder(
                Collections.singletonList("created_at"),
                IndexType.ZONEMAP,
                IndexParams.builder()
                    .setScalarIndexParams(ZoneMapIndexParams.builder().build())
                    .build())
            .replace(true)
            .build());
    ```

A table can set `lance.zone_write_seeds.enabled` (see [Table Configuration](../format/table/table_config.md)) so that writers store zone statistics with each new data file. A zone map created or updated later is built from those statistics instead of rescanning the new data.

!!! warning
    If a table has a nested column with the same name as a top-level column (for example `st.val` and `val`), and the nested column has a zone map index, every client that runs `optimize_indices` on the table must be version 14.0.0 or later before this setting is enabled. Older clients can store wrong zone bounds for the nested column, and queries can then miss rows.

For tag arrays, use a label-list index:

=== "Python"

    ```python
    dataset.create_scalar_index("tags", "LABEL_LIST")
    ```

=== "Rust"

    ```rust
    dataset
        .create_index(
            &["tags"],
            IndexType::Scalar,
            None,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::LabelList),
            true,
        )
        .await?;
    ```

=== "Java"

    ```java
    import org.lance.index.scalar.LabelListIndexParams;

    dataset.createIndex(
        IndexOptions.builder(
                Collections.singletonList("tags"),
                IndexType.LABEL_LIST,
                IndexParams.builder()
                    .setScalarIndexParams(LabelListIndexParams.builder().build())
                    .build())
            .replace(true)
            .build());
    ```

For substring and full-text workloads, create the index that matches the query semantics rather than using a B-tree:

=== "Python"

    ```python
    # Substring filters using contains(text, '...')
    dataset.create_scalar_index("text", "NGRAM", name="text_ngram_idx")

    # BM25-ranked full_text_query searches
    dataset.create_scalar_index("text", "INVERTED", name="text_fts_idx", with_position=True)
    ```

=== "Rust"

    ```rust
    use lance_index::scalar::InvertedIndexParams;

    // Substring filters using contains(text, '...')
    dataset
        .create_index(
            &["text"],
            IndexType::Scalar,
            Some("text_ngram_idx".to_string()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::NGram),
            true,
        )
        .await?;

    // BM25-ranked full-text searches
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_fts_idx".to_string()),
            &InvertedIndexParams::default().with_position(true),
            true,
        )
        .await?;
    ```

=== "Java"

    ```java
    import org.lance.index.scalar.InvertedIndexParams;
    import org.lance.index.scalar.NGramIndexParams;

    // Substring filters using contains(text, '...')
    dataset.createIndex(
        IndexOptions.builder(
                Collections.singletonList("text"),
                IndexType.NGRAM,
                IndexParams.builder()
                    .setScalarIndexParams(NGramIndexParams.builder().build())
                    .build())
            .withIndexName("text_ngram_idx")
            .replace(true)
            .build());

    // BM25-ranked full-text searches
    dataset.createIndex(
        IndexOptions.builder(
                Collections.singletonList("text"),
                IndexType.INVERTED,
                IndexParams.builder()
                    .setScalarIndexParams(
                        InvertedIndexParams.builder().withPosition(true).build())
                    .build())
            .withIndexName("text_fts_idx")
            .replace(true)
            .build());
    ```

## Query with Scalar Indexes

No special query API is required. Lance selects usable indexes automatically from SQL filters:

=== "Python"

    ```python
    result = dataset.to_table(
        columns=["id", "category"],
        filter="category = 'tech' AND id >= 100",
        limit=10,
    )
    ```

=== "Rust"

    ```rust
    use arrow_array::RecordBatch;
    use futures::TryStreamExt;

    let batches: Vec<RecordBatch> = dataset
        .scan()
        .project(&["id", "category"])?
        .filter("category = 'tech' AND id >= 100")?
        .limit(Some(10), None)?
        .try_into_stream()
        .await?
        .try_collect()
        .await?;
    ```

=== "Java"

    ```java
    import org.apache.arrow.vector.ipc.ArrowReader;
    import org.lance.ipc.LanceScanner;
    import org.lance.ipc.ScanOptions;
    import java.util.Arrays;

    ScanOptions options =
        new ScanOptions.Builder()
            .columns(Arrays.asList("id", "category"))
            .filter("category = 'tech' AND id >= 100")
            .limit(10)
            .build();
    try (LanceScanner scanner = dataset.newScan(options);
        ArrowReader reader = scanner.scanBatches()) {
      while (reader.loadNextBatch()) {
        // process reader.getVectorSchemaRoot()
      }
    }
    ```

Array membership filters can use a label-list index:

=== "Python"

    ```python
    result = dataset.to_table(filter="array_has_any(tags, ['python', 'rust'])")
    ```

=== "Rust"

    ```rust
    let batches: Vec<RecordBatch> = dataset
        .scan()
        .filter("array_has_any(tags, ['python', 'rust'])")?
        .try_into_stream()
        .await?
        .try_collect()
        .await?;
    ```

=== "Java"

    ```java
    ScanOptions options =
        new ScanOptions.Builder()
            .filter("array_has_any(tags, ['python', 'rust'])")
            .build();
    try (LanceScanner scanner = dataset.newScan(options);
        ArrowReader reader = scanner.scanBatches()) {
      while (reader.loadNextBatch()) {
        // process reader.getVectorSchemaRoot()
      }
    }
    ```

Scalar indexes support common equality, comparison, range, set-membership, and null predicates. Multiple indexed predicates can be combined with `AND` or `OR`. A predicate such as `id = 1 OR unindexed_column = 2` may not be able to use the index on `id`, because the unindexed branch must also be evaluated. An `OR` whose branches each include an indexed predicate, such as `(id = 1 AND unindexed_column = 2) OR id = 3`, still uses the index: the index finds the candidate rows and the whole filter is applied to them.

Set `use_scalar_index=False` (Python), `.use_scalar_index(false)` (Rust), or `.useScalarIndex(false)` (Java) on a scanner to disable scalar-index acceleration for a specific query.

## Verify Index Usage

Inspect the query plan to confirm that a filter uses an index. `ScalarIndexQuery` or `MaterializeIndex` indicates scalar-index acceleration:

=== "Python"

    ```python
    print(dataset.scanner(filter="id >= 100").explain_plan())
    ```

=== "Rust"

    ```rust
    let plan = dataset.scan().filter("id >= 100")?.explain_plan(false).await?;
    println!("{plan}");
    ```

Inspect index coverage and segment metadata with `describe_indices()`:

```python
for index in dataset.describe_indices():
    print(index.name, index.index_type, index.field_names)
    print(index.num_rows_indexed)
```

For a concise check of unindexed data, use index statistics:

```python
stats = dataset.stats.index_stats("id_idx")
print(stats["num_unindexed_rows"], stats["num_indexed_rows"])
```

## Maintain Indexes

By default, appends leave existing scalar indexes unchanged. Queries still include new rows by scanning unindexed fragments. Run `optimize_indices` periodically to reduce the cost of those scans.

=== "Python"

    ```python
    dataset.optimize.optimize_indices(index_names=["id_idx", "category_idx"])
    ```

=== "Rust"

    ```rust
    use lance_index::optimize::OptimizeOptions;

    dataset
        .optimize_indices(&OptimizeOptions::new().index_names(vec![
            "id_idx".to_string(),
            "category_idx".to_string(),
        ]))
        .await?;
    ```

=== "Java"

    ```java
    import org.lance.index.OptimizeOptions;
    import java.util.Arrays;

    dataset.optimizeIndices(
        OptimizeOptions.builder()
            .indexNames(Arrays.asList("id_idx", "category_idx"))
            .build());
    ```

Omit `index_names` to optimize every index. Use `fast_search=True` only when it is acceptable to skip recently appended unindexed data in exchange for lower latency.

For more on updates, compaction, and replacement, see [Indexing and Search](indexing.md#index-lifecycle).

### Bounded ZoneMap maintenance in Rust

First [create a ZoneMap](#create-indexes) on each column to maintain. Creation can backfill existing fragments without compacting data files. To collect statistics before the first index exists, enable [write-time seeds](../format/table/table_config.md). Set `use_seeds` to `true` on the index to reuse seeds for narrow numeric types as well. The builder combines compatible seeds with scans of missing data.

For recurring appends, opt in on the writer's session. Other sessions and other index types keep their existing behavior.

```rust
use std::sync::Arc;
use lance::dataset::builder::DatasetBuilder;
use lance::index::optimize::ZoneMapMaintenance;
use lance::session::Session;

let policy = ZoneMapMaintenance::default();
let session = Arc::new(Session::default().with_zone_map_maintenance(policy));
let mut dataset = DatasetBuilder::from_uri(uri).with_session(session).load().await?;
dataset.append(batches, None).await?;

// The append returns its own version. Pick up any subsequent index commit.
dataset.checkout_latest().await?;
// Process a remaining batch below the automatic thresholds.
policy.run(&mut dataset).await?;
```

A committed append through `Dataset::append` or `InsertBuilder` checks each existing ZoneMap independently. By default, 8 uncovered fragments trigger a refresh and 8 segments trigger a merge. Set `ZoneMapMaintenance::new(min_fragments, merge_segments, max_rows)` to tune these limits. The first threshold must be positive, a merge needs at least two segments, and the row budget must be positive.

A pass starts with the largest backlog, processes one index at a time, and publishes its results in one index commit. When both thresholds are met, new fragments take priority. When only a merge is due, the newest whole segments take priority. An explicit `run` bypasses the thresholds and returns whether it committed any work.

Each attempt admits up to 1,048,576 physical rows by default and at most 64 fragment inputs across columns. A fragment indexed for two columns counts twice. Merge inputs count even when a merge can reuse zones, since incompatible segments can require a rebuild. A segment without any live fragments costs one input slot. These limits bound the data processed. Planning still examines index metadata, and memory also depends on the column type, zone size and index file sizes.

Queries scan uncovered fragments until a later pass catches up. A single oversized fragment or segment is deferred. The same goes for a segment that Lance before 11.0.0 left without some of the fragments it claims, since indexing those rebuilds the whole segment. Increase the row budget, or use `optimize_indices` for work that cannot fit or needs more than 64 fragments. Reads, including statistics requests, never trigger maintenance. A dropped index stays dropped.

The writer waits for the pass. Concurrent appends in the same session skip the check while one pass is active. The index commit honors the append's `skip_auto_cleanup` setting. After a retryable conflict, Lance replans once on the latest snapshot if the original indices are still present. Automatic failures produce a warning and leave the successful append intact. A later append can try again. Explicit calls return errors to the caller.

### Maintenance Across Lance Versions

On datasets with stable row IDs, newer Lance versions can rebuild legacy scalar index segments using physical row addresses during `optimize_indices()`. The data file version (for example, `2.2`) does not pin the index format. B-tree format version 1 requires Lance 14 or later, and label-list format version 2 requires Lance 15 or later. Older readers skip these segments and scan the data instead.

In Python, `create_scalar_index(..., format_version=...)` controls only the `INVERTED` / `FTS` format. `BTREE` and `LABEL_LIST` ignore this parameter; it does not select their persisted `index_version`. Lance 15 has no creation or maintenance option to force these indexes into formats usable by Lance 11 on a dataset with stable row IDs. Upgrade clients that need to use the maintained indexes. If the indexes are still in the legacy format, keep index maintenance on the older version until those clients are upgraded.

!!! warning

    Upgrade compaction jobs and other writers before maintaining indexes with a newer Lance version. Lance 11 compaction does not enforce the writer feature flags that protect row-address indexes and can silently drop their metadata, even though reads still work. A newer library cannot change the behavior of an already deployed Lance 11 writer. Rebuild indexes that have already been lost with a version that supports their formats.

## Nulls and Empty Collections

Scalar indexes account for null values so SQL three-valued logic remains correct. A filter that evaluates to null is not the same as a filter that evaluates to true. Test queries on data containing null scalar values, null list elements, empty lists, and all-null columns rather than assuming that an index treats them as ordinary values.

To exclude nulls explicitly, add the predicate to the query:

```python
result = dataset.to_table(filter="category IS NOT NULL AND category = 'tech'")
```
