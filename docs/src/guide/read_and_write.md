# Read and Write Data

Lance datasets exchange Apache Arrow batches across the Python (`pylance`), Rust (`lance`), and Java (`org.lance:lance-core`) SDKs. The core read, write, mutation, and maintenance workflows below include examples for all three languages.

For engine-specific workflows, see the [LanceDB documentation](https://docs.lancedb.com/)
or the [Apache Spark user guide](spark/index.md).

## Writing Lance Dataset

Create a new Lance dataset from an Arrow table or record batch reader:

=== "Python"

    ```python
    import lance
    import pyarrow as pa

    table = pa.Table.from_pylist([{"name": "Alice", "age": 20},
                                  {"name": "Bob", "age": 30}])
    ds = lance.write_dataset(table, "./alice_and_bob.lance")
    ```

=== "Rust"

    ```rust
    use std::sync::Arc;
    use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use lance::Dataset;

    let schema = Arc::new(Schema::new(vec![
        Field::new("name", DataType::Utf8, false),
        Field::new("age", DataType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec!["Alice", "Bob"])),
            Arc::new(Int32Array::from(vec![20, 30])),
        ],
    )?;
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let ds = Dataset::write(reader, "./alice_and_bob.lance", None).await?;
    ```

=== "Java"

    ```java
    import org.apache.arrow.memory.BufferAllocator;
    import org.apache.arrow.memory.RootAllocator;
    import org.apache.arrow.vector.ipc.ArrowReader;
    import org.lance.Dataset;
    import org.lance.WriteParams;

    try (BufferAllocator allocator = new RootAllocator();
        Dataset ds =
            Dataset.write()
                .allocator(allocator)
                .reader(reader) // ArrowReader supplying (name: Utf8, age: Int32) batches
                .uri("./alice_and_bob.lance")
                .mode(WriteParams.WriteMode.CREATE)
                .execute()) {
      System.out.println("Rows written: " + ds.countRows());
    }
    ```

If the dataset is too large to fully load into memory, `lance.write_dataset`
also supports streaming an `Iterator` of `pyarrow.RecordBatch`es.
You will need to provide a `pyarrow.Schema` for the dataset in this case.

```python
from typing import Iterator

def producer() -> Iterator[pa.RecordBatch]:
    """An iterator of RecordBatches."""
    yield pa.RecordBatch.from_pylist([{"name": "Alice", "age": 20}])
    yield pa.RecordBatch.from_pylist([{"name": "Bob", "age": 30}])

schema = pa.schema([
    ("name", pa.string()),
    ("age", pa.int32()),
])

ds = lance.write_dataset(producer(),
                         "./alice_and_bob.lance",
                         schema=schema, mode="overwrite")
print(ds.count_rows())  # Output: 2
```

`lance.write_dataset` supports writing `pyarrow.Table`, `pandas.DataFrame`,
`pyarrow.dataset.Dataset`, and `Iterator[pyarrow.RecordBatch]`.

## Adding Rows

Append new batches to an existing dataset without rewriting existing fragments:

=== "Python"

    ```python
    import lance
    import pyarrow as pa

    table = pa.Table.from_pylist([{"name": "Alice", "age": 20},
                                  {"name": "Bob", "age": 30}])
    ds = lance.write_dataset(table, "./insert_example.lance")

    new_table = pa.Table.from_pylist([{"name": "Carla", "age": 37}])
    ds.insert(new_table)

    new_table2 = pa.Table.from_pylist([{"name": "David", "age": 42}])
    ds = lance.write_dataset(new_table2, ds, mode="append")
    ```

=== "Rust"

    ```rust
    use std::sync::Arc;
    use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator, StringArray};
    use lance::Dataset;

    let mut ds = Dataset::open("./alice_and_bob.lance").await?;
    let arrow_schema = Arc::new(arrow_schema::Schema::from(ds.schema()));
    let new_batch = RecordBatch::try_new(
        arrow_schema.clone(),
        vec![
            Arc::new(StringArray::from(vec!["Carla"])),
            Arc::new(Int32Array::from(vec![37])),
        ],
    )?;
    ds.append(RecordBatchIterator::new(vec![Ok(new_batch)], arrow_schema), None)
        .await?;
    ```

=== "Java"

    ```java
    import org.lance.Dataset;
    import org.lance.WriteParams;

    try (Dataset ds =
        Dataset.write()
            .allocator(allocator)
            .reader(newBatchReader)
            .uri("./alice_and_bob.lance")
            .mode(WriteParams.WriteMode.APPEND)
            .execute()) {
      System.out.println("Total rows: " + ds.countRows());
    }
    ```

## Deleting rows

Lance supports deleting rows from a dataset using a SQL filter, as described in [Filter push-down](#filter-push-down).
For example, to delete Bob's row from the dataset above, one could use:

=== "Python"

    ```python
    import lance

    dataset = lance.dataset("./alice_and_bob.lance")
    dataset.delete("name = 'Bob'")
    print(dataset.to_table().to_pandas())
    #     name  age
    # 0  Alice   20
    ```

=== "Rust"

    ```rust
    use lance::Dataset;

    let mut dataset = Dataset::open("./alice_and_bob.lance").await?;
    dataset.delete("name = 'Bob'").await?;
    ```

=== "Java"

    ```java
    import org.lance.Dataset;

    try (Dataset dataset = Dataset.open("./alice_and_bob.lance", allocator)) {
      dataset.delete("name = 'Bob'");
    }
    ```

!!! note

    [Lance Format is immutable](../format/index.md). Every mutation commits a new dataset version:
    in-place methods such as `delete` advance that `dataset` handle to the committed version, whereas operations
    that return a new `Dataset` (such as Rust's `UpdateBuilder` or Java's `Dataset.update`) leave the previous handle
    on its original snapshot. Other open `Dataset` handles also continue reading their pinned snapshot until reopened
    or checked out to the latest version. Rows are removed by marking
    them as deleted in a separate deletion index, rather than rewriting the files. This approach
    is faster and avoids invalidating any indices that reference the files, ensuring that subsequent
    queries do not return the deleted rows.

## Updating rows

Lance supports updating rows based on SQL expressions. For example, if we notice
that Bob's name in our dataset has been sometimes written as `Blob`, we can fix
that with:

=== "Python"

    ```python
    import lance

    dataset = lance.dataset("./alice_and_bob.lance")
    dataset.update({"name": "'Bob'"}, where="name = 'Blob'")
    ```

=== "Rust"

    ```rust
    use std::sync::Arc;
    use lance::dataset::UpdateBuilder;
    use lance::Dataset;

    let dataset = Arc::new(Dataset::open("./alice_and_bob.lance").await?);
    let update_result = UpdateBuilder::new(dataset)
        .update_where("name = 'Blob'")?
        .set("name", "'Bob'")?
        .build()?
        .execute()
        .await?;
    let dataset = update_result.new_dataset;
    ```

=== "Java"

    ```java
    import org.lance.Dataset;
    import org.lance.update.UpdateParams;
    import org.lance.update.UpdateResult;
    import java.util.Map;

    UpdateResult result =
        dataset.update(new UpdateParams(Map.of("name", "'Bob'")).withWhere("name = 'Blob'"));
    try (Dataset updated = result.getDataset()) {
      System.out.println("Updated rows: " + result.getNumRowsUpdated());
    }
    ```

The update values are SQL expressions, which is why `'Bob'` is wrapped in single
quotes. This means we can use complex expressions that reference existing columns if
we wish. For example, if two years have passed and we wish to update the ages
of Alice and Bob in the same example, we could write:

=== "Python"

    ```python
    import lance

    dataset = lance.dataset("./alice_and_bob.lance")
    dataset.update({"age": "age + 2"})
    ```

=== "Rust"

    ```rust
    let update_result = UpdateBuilder::new(dataset)
        .set("age", "age + 2")?
        .build()?
        .execute()
        .await?;
    ```

=== "Java"

    ```java
    UpdateResult result = dataset.update(new UpdateParams(Map.of("age", "age + 2")));
    try (Dataset updated = result.getDataset()) {
      // updated reflects the new dataset version
    }
    ```

If you are trying to update a set of individual rows with new values then it is often
more efficient to use the merge insert operation described below.

```python
import lance

# Change the ages of both Alice and Bob
new_table = pa.Table.from_pylist([{"name": "Alice", "age": 30},
                                  {"name": "Bob", "age": 20}])

# This works, but is inefficient, see below for a better approach
dataset = lance.dataset("./alice_and_bob.lance")
for idx in range(new_table.num_rows):
  name = new_table[0][idx].as_py()
  new_age = new_table[1][idx].as_py()
  dataset.update({"age": str(new_age)}, where=f"name='{name}'")
```

## Merge Insert

Lance supports a merge insert operation. This can be used to add new data in bulk
while also (potentially) matching against existing data. This operation can be used
for a number of different use cases.

### Bulk Update

The `lance.LanceDataset.update` method is useful for updating rows based on
a filter. However, if we want to replace existing rows with new rows then a `lance.LanceDataset.merge_insert`
operation would be more efficient:

```python
import lance

dataset = lance.dataset("./alice_and_bob.lance")
print(dataset.to_table().to_pandas())
#     name  age
# 0  Alice   20
# 1    Bob   30

# Change the ages of both Alice and Bob
new_table = pa.Table.from_pylist([{"name": "Alice", "age": 2},
                                  {"name": "Bob", "age": 3}])
# This will use `name` as the key for matching rows.  Merge insert
# uses a JOIN internally and so you typically want this column to
# be a unique key or id of some kind.
rst = dataset.merge_insert("name") \
       .when_matched_update_all() \
       .execute(new_table)
print(dataset.to_table().to_pandas())
#     name  age
# 0  Alice    2
# 1    Bob    3
```

Note that, similar to the update operation, rows that are modified will
be removed and inserted back into the table, changing their position to
the end. Also, the relative order of these rows could change because we
are using a hash-join operation internally.

### Insert if not Exists

Sometimes we only want to insert data if we haven't already inserted it
before. This can happen, for example, when we have a batch of data but
we don't know which rows we've added previously and we don't want to
create duplicate rows. We can use the merge insert operation to achieve
this:

```python
# Bob is already in the table, but Carla is new
new_table = pa.Table.from_pylist([{"name": "Bob", "age": 30},
                                  {"name": "Carla", "age": 37}])

dataset = lance.dataset("./alice_and_bob.lance")

# This will insert Carla but leave Bob unchanged
_ = dataset.merge_insert("name") \
       .when_not_matched_insert_all() \
       .execute(new_table)
# Verify that Carla was added but Bob remains unchanged
print(dataset.to_table().to_pandas())
#     name  age
# 0  Alice   20
# 1    Bob   30
# 2  Carla   37
```

### Update or Insert (Upsert)

Sometimes we want to combine both of the above behaviors. If a row
already exists we want to update it. If the row does not exist we want
to add it. This operation is sometimes called "upsert". We can use
the merge insert operation to do this as well:

```python
import lance
import pyarrow as pa

# Change Carla's age and insert David
new_table = pa.Table.from_pylist([{"name": "Carla", "age": 27},
                                  {"name": "David", "age": 42}])

dataset = lance.dataset("./alice_and_bob.lance")

# This will update Carla and insert David
_ = dataset.merge_insert("name") \
       .when_matched_update_all() \
       .when_not_matched_insert_all() \
       .execute(new_table)
# Verify the results
print(dataset.to_table().to_pandas())
#     name  age
# 0  Alice   20
# 1    Bob   30
# 2  Carla   27
# 3  David   42
```

### Replace a Portion of Data

A less common, but still useful, behavior can be to replace some region
of existing rows (defined by a filter) with new data. This is similar
to performing both a delete and an insert in a single transaction. For
example:

```python
import lance
import pyarrow as pa

new_table = pa.Table.from_pylist([{"name": "Edgar", "age": 46},
                                  {"name": "Francene", "age": 44}])

dataset = lance.dataset("./alice_and_bob.lance")
print(dataset.to_table().to_pandas())
#       name  age
# 0    Alice   20
# 1      Bob   30
# 2  Charlie   45
# 3    Donna   50

# This will remove anyone above 40 and insert our new data
_ = dataset.merge_insert("name") \
       .when_not_matched_insert_all() \
       .when_not_matched_by_source_delete("age >= 40") \
       .execute(new_table)
# Verify the results - people over 40 replaced with new data
print(dataset.to_table().to_pandas())
#        name  age
# 0     Alice   20
# 1       Bob   30
# 2     Edgar   46
# 3  Francene   44
```

## Reading Lance Dataset

Open an existing Lance dataset from a local path or cloud URI:

=== "Python"

    ```python
    import lance

    ds = lance.dataset("s3://bucket/path/imagenet.lance")
    # Or local path
    ds = lance.dataset("./imagenet.lance")
    ```

=== "Rust"

    ```rust
    use lance::Dataset;

    let ds = Dataset::open("s3://bucket/path/imagenet.lance").await?;
    // Or local path
    let ds = Dataset::open("./imagenet.lance").await?;
    ```

=== "Java"

    ```java
    import org.lance.Dataset;

    try (Dataset ds = Dataset.open("./imagenet.lance", allocator)) {
      // read from ds
    }
    ```

!!! note

    Lance supports local file systems as well as cloud object stores including AWS S3 (`s3://`),
    Google Cloud Storage (`gs://`), Azure Blob Storage (`az://`), and S3-compatible stores.
    Read more in [Object Store Configuration](object_store.md).

The most straightforward approach for reading a Lance dataset is to utilize the `lance.LanceDataset.to_table`
method in order to load the entire dataset into memory.

```python
table = ds.to_table()
```

Due to Lance being a high-performance columnar format, it enables efficient reading of subsets of the dataset by utilizing
**Column (projection)** push-down and **filter (predicates)** push-downs.

=== "Python"

    ```python
    table = ds.to_table(
        columns=["image", "label"],
        filter="label = 2 AND text IS NOT NULL",
        limit=1000,
        offset=3000,
    )
    ```

=== "Rust"

    ```rust
    use arrow_array::RecordBatch;
    use futures::TryStreamExt;

    let batches: Vec<RecordBatch> = ds
        .scan()
        .project(&["image", "label"])?
        .filter("label = 2 AND text IS NOT NULL")?
        .limit(Some(1000), Some(3000))?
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
            .columns(Arrays.asList("image", "label"))
            .filter("label = 2 AND text IS NOT NULL")
            .limit(1000)
            .offset(3000)
            .build();
    try (LanceScanner scanner = ds.newScan(options);
        ArrowReader reader = scanner.scanBatches()) {
      while (reader.loadNextBatch()) {
        // process reader.getVectorSchemaRoot()
      }
    }
    ```

Lance understands the cost of reading heavy columns such as `image`.
Consequently, it employs an optimized query plan to execute the operation efficiently.

### Iterative Read

If the dataset is too large to fit in memory, you can read it in batches
using the `lance.LanceDataset.to_batches` method:

```python
for batch in ds.to_batches(columns=["image"], filter="label = 10"):
    # do something with batch
    compute_on_batch(batch)
```

Unsurprisingly, `lance.LanceDataset.to_batches` takes the same parameters
as `lance.LanceDataset.to_table` function.

#### Read a nested field in Python

Pass the dotted path of a struct field in `columns`. The list form uses the
full path as the output column name. To choose an alias, pass a dictionary
from output names to SQL expressions. A null struct yields a null field value.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import lance
import pyarrow as pa

data = pa.table(
    {
        "metadata": [
            {"quality_score": 90, "source": "web"},
            None,
            {"quality_score": 70, "source": "file"},
        ]
    }
)

with TemporaryDirectory() as directory:
    dataset = lance.write_dataset(data, Path(directory) / "items.lance")

    batches = dataset.to_batches(columns=["metadata.quality_score"])
    print(pa.Table.from_batches(batches).to_pydict())
    # {'metadata.quality_score': [90, None, 70]}

    batches = dataset.to_batches(columns={"quality_score": "metadata.quality_score"})
    print(pa.Table.from_batches(batches).to_pydict())
    # {'quality_score': [90, None, 70]}
```

#### Slice array values

SQL projections and filters accept `items[start:stop]` and
`items[start:stop:stride]`, including slices of nested fields such as
`metadata.items[1:3]`. Bounds are **1-based and inclusive**; negative bounds
count from the end (`-1` is the last element). Both bounds are required.
The stride defaults to `1`; a negative stride traverses in reverse order.
These expressions use the same semantics as DataFusion's `array_slice`.

```python
dataset.to_table(columns={"prefix": "items[1:3]"})
dataset.to_table(columns={"reversed": "items[-1:1:-1]"})
dataset.to_table(filter="array_length(items[2:4]) >= 2")
```

Bounds and strides can also be column expressions, for example
`items[start_pos:end_pos:step]`. NULL inputs or bounds produce NULL; empty
arrays remain empty. List, large-list and fixed-size-list inputs are supported.
Slices return list values, so a slice of a fixed-size list is variable-length.
Out-of-range bounds follow `array_slice` rules, and zero strides are invalid.

### Read fragment slices

To split a large fragment across workers, give each scan a range of physical
row offsets. Offsets are physical: a deleted row keeps its offset and is
omitted from the output unless `include_deleted_rows=True`. Use the slices
with the dataset version they were planned against.

=== "Python"

    ```python
    from lance import FragmentSlice

    fragment_id = ds.get_fragments()[0].fragment_id
    table = ds.to_table(
        filter="label = 2",
        fragment_slices=[FragmentSlice(fragment_id, row_offset=0, row_count=1000)],
    )
    ```

=== "Rust"

    ```rust
    use lance::dataset::scanner::FragmentSlice;

    let mut scan = ds.scan();
    scan.filter("label = 2")?;
    scan.with_fragment_slices(&[FragmentSlice {
        fragment_id: 0,
        row_offset: 0,
        row_count: 1000,
    }])
    .await?;
    let batch = scan.try_into_batch().await?;
    ```

=== "Java"

    ```java
    import org.lance.ipc.FragmentSlice;

    ScanOptions options =
        new ScanOptions.Builder()
            .filter("label = 2")
            .fragmentSlices(Collections.singletonList(new FragmentSlice(0, 0, 1000)))
            .build();
    ```

Overlapping slices return each row once, and rows follow scan order rather
than slice order. A fragment scope is intersected with the slices. Vector,
full-text and MinHash searches are not supported, nor is legacy storage.

### Plan scan splits

To divide a scan among workers, ask the scanner for splits of fragment
slices. Consecutive fragments share a split while they fit the caps, and a
larger fragment is cut into ranges. `max_rows` counts physical rows,
deleted ones included. `max_bytes` caps each split's share, prorated by
physical rows, of the sizes of the base data files that hold a column the
scan projects or filters on. The estimate excludes overlay files, deletion
files and separately stored Blob V2 payloads. A scan that reads such
payloads as binary should be capped with `max_rows`.
Sizes come from the manifest without file IO, and a file with no known
size is an error. A split holds at least one row, so its estimate can
exceed the cap.
Planning prunes fragments with index metadata but evaluates no filter. Each
worker must scan its split at the same dataset version, with the same
filter and columns. Bind values such as `now()` as literals first.

=== "Python"

    ```python
    scanner = ds.scanner(columns=["image"], filter="label = 2")
    for split in scanner.plan_splits(max_rows=1_000_000, max_bytes=256 << 20):
        # On a worker, with the dataset opened at the same version:
        table = ds.to_table(
            columns=["image"], filter="label = 2", fragment_slices=split
        )
    ```

=== "Rust"

    ```rust
    use lance::dataset::scanner::SplitOptions;

    let mut planner = ds.scan();
    planner.project(&["image"])?.filter("label = 2")?;
    let options = SplitOptions {
        max_rows: Some(1_000_000),
        max_bytes: Some(256 << 20),
    };
    let splits = planner.plan_splits(&options).await?;
    ```

=== "Java"

    ```java
    import org.lance.ipc.SplitOptions;

    ScanOptions scan =
        new ScanOptions.Builder()
            .columns(Collections.singletonList("image"))
            .filter("label = 2")
            .build();
    SplitOptions caps =
        SplitOptions.builder().maxRows(1_000_000).maxBytes(256L << 20).build();
    List<List<FragmentSlice>> splits;
    try (LanceScanner planner = dataset.newScan(scan)) {
        splits = planner.planSplits(caps);
    }
    // On a worker, with the dataset opened at the same version:
    ScanOptions task = new ScanOptions.Builder(scan).fragmentSlices(splits.get(0)).build();
    ```

Use `row_addr_allowlist` and `row_addr_blocklist` in Python,
`with_row_id_prefilter` in Rust, or `rowIdAllowlist` and `rowIdBlocklist`
in Java to filter by `_rowid` values from the same dataset version. With
stable row IDs enabled, these values can differ from physical addresses
(`_rowaddr`). An empty allowlist selects no rows. An empty blocklist excludes
no rows. If a row appears in both lists, the blocklist wins.

In Python, `to_table()`, `to_batches()` and `to_pandas()` accept the same
row ID lists as `scanner()`. This example keeps IDs 2 and 7 if they exist
in the snapshot.

```python
import lance

mask = {
    "row_addr_allowlist": lance.serialize_row_addrs([2, 5, 7]),
    "row_addr_blocklist": lance.serialize_row_addrs([5]),
}
table = ds.to_table(**mask)
for split in ds.scanner(**mask).plan_splits(max_rows=100_000):
    part = ds.to_table(fragment_slices=split, **mask)
```

For a [Substrait aggregate](#aggregate-scan-splits-in-python), use
`ds.to_table(substrait_aggregate=aggregate_bytes, **mask)` for a single
read. For distributed aggregation, pass the same arguments to
`ds.scanner()` on the coordinator and every worker.

In Java, serialize the IDs once and reuse the bytes for ordinary reads,
split scans and aggregates. This example keeps IDs 2 and 7 from a candidate
set of 2, 5 and 7.

```java
byte[] allowed = LanceScanner.serializeRowIds(new long[] {2, 5, 7});
byte[] blocked = LanceScanner.serializeRowIds(new long[] {5});
ScanOptions masked = new ScanOptions.Builder(scan)
    .rowIdAllowlist(allowed)
    .rowIdBlocklist(blocked)
    .build();
```

Give every worker the same mask, including for aggregate splits. The
slices carry only physical ranges. Workers intersect those ranges with
the mask and apply the scan filter before aggregating. Split caps do not
limit the size of the mask. Each worker processes the full mask, including
resolving stable row IDs to physical addresses when needed.

Searches, limits, offsets, pagination, ordering, aggregates, existing
physical row selections (including fragment slices) and legacy storage are
not supported. Neither are candidate fragments that share an ID, which
manifests written before 11.0.0 can contain. A plan holds at most
100,000 splits.

### Size splits by scalar index coverage

A recently appended fragment may need a full scan while older fragments
can use a scalar index. Group more indexed fragments per worker and give
the remaining workers smaller tasks.

=== "Python"

    Both `plan_splits` and `plan_aggregate_splits` accept the same
    keyword-only limits. For aggregates, supply a
    [Substrait aggregate](#aggregate-scan-splits-in-python) as well.

    ```python
    predicate = "id LIKE 'abc%'"
    limits = {"indexed_max_fragments": 3_000, "unindexed_max_fragments": 100}
    splits = ds.scanner(filter=predicate).plan_splits(**limits)

    scanner = ds.scanner(filter=predicate, substrait_aggregate=aggregate_bytes)
    plan = scanner.plan_aggregate_splits(**limits)
    ```

=== "Rust"

    ```rust
    use lance::dataset::scanner::{AggregateExpr, IndexSplitPolicy, SplitOptions};

    let mut scan = ds.scan();
    scan.filter("id LIKE 'abc%'")?;
    let options = SplitOptions::default();
    let policy = IndexSplitPolicy::default()
        .with_indexed_max_fragments(3_000)
        .with_unindexed_max_fragments(100);
    let splits = scan.plan_splits_by_index(&options, &policy).await?;

    scan.aggregate(AggregateExpr::builder().count_star().alias("n").build())?;
    let plan = scan.plan_aggregate_splits_by_index(&options, &policy).await?;
    ```

=== "Java"

    Both planners accept the same `SplitOptions`. For the aggregate scan,
    pass a [serialized Substrait aggregate](#aggregate-scan-splits-in-java)
    in a direct `ByteBuffer` named `aggregate`.

    ```java
    ScanOptions scan = new ScanOptions.Builder().filter("id LIKE 'abc%'").build();
    SplitOptions limits = SplitOptions.builder()
        .indexedMaxFragments(3_000)
        .unindexedMaxFragments(100)
        .build();
    try (LanceScanner planner = dataset.newScan(scan)) {
        List<List<FragmentSlice>> splits = planner.planSplits(limits);
    }

    ScanOptions aggregateScan = new ScanOptions.Builder(scan).substraitAggregate(aggregate).build();
    try (LanceScanner planner = dataset.newScan(aggregateScan);
         AggregateSplitPlan plan = planner.planAggregateSplits(limits)) {
        List<List<FragmentSlice>> splits = plan.getSplits();
        // Keep the plan open until the workers' results have been merged.
    }
    ```

For 9,000 consecutive fragments covered by a BTree on `id`, followed by
1,000 uncovered fragments, this produces 3 indexed splits and 10
unindexed splits. A change in coverage starts a new split in manifest
order. Four alternating fragments produce four splits even if they would
fit in one.

The planner uses the indices selected for the scan filter. A fragment
needs known coverage by every selected search to qualify, including for
`OR`. Fragments with overlays, missing coverage or no applicable search
use the unindexed limits. Scans with a row ID mask also use these limits
because workers apply the filter to masked rows without searching the
scalar index. A filter on an individual aggregate has no
effect on coverage. Workers still apply the same scan filter at the same
dataset version.

The general row and byte limits apply to both groups. To limit unindexed
splits further, use `unindexed_max_rows` and `unindexed_max_bytes` in
Python, `with_unindexed_max_rows` and `with_unindexed_max_bytes` in Rust,
or `unindexedMaxRows` and `unindexedMaxBytes` in Java. All limits must be
positive. Unindexed row and byte limits cannot exceed the corresponding
general limits.
A single row can exceed the byte limit, which does not bound aggregate
state.

A group with no limits gets one split per nonempty fragment. Omitting
all four index-specific limits preserves the original split boundaries.

### Scan splits from a partial table state

A worker that opens the dataset reads the full manifest, which grows with
the number of fragments. The experimental `serialize_partial_state`
encodes only the fragments a split names. A worker passes the bytes to
`scan_partial_state` with the table URI, its storage options, and the
columns and filter of the planning scan.

=== "Python"

    `lance.scan_partial_state` takes the storage arguments of
    `lance.dataset` and the read options of `LanceDataset.scanner`, and
    returns a `pyarrow.RecordBatchReader`.

    ```python
    import lance

    # On the coordinator:
    state: bytes = ds.serialize_partial_state(split)

    # On a worker:
    reader = lance.scan_partial_state(
        uri, state, ["image"], "label = 2", storage_options=options, batch_size=1024
    )
    ```

=== "Rust"

    `scan_partial_state` takes a `DatasetBuilder` for the URI and storage
    options and returns a stream. Any version, branch or tag on the builder
    is replaced by the encoded snapshot.

    ```rust
    use lance::dataset::builder::DatasetBuilder;
    use lance::dataset::scanner::scan_partial_state;

    // On the coordinator:
    let state: Vec<u8> = ds.serialize_partial_state(&split)?;

    // On a worker:
    let stream = scan_partial_state(
        DatasetBuilder::from_uri(uri).with_storage_options(options),
        &state,
        &["image"],
        Some("label = 2"),
    )
    .await?;
    ```

    To set read options, pass `PartialScanOptions` to
    `scan_partial_state_with_options`.

    ```rust
    use lance::dataset::scanner::{PartialScanOptions, scan_partial_state_with_options};

    let read_options = PartialScanOptions { batch_size: Some(1024), ..Default::default() };
    let stream = scan_partial_state_with_options(
        DatasetBuilder::from_uri(uri).with_storage_options(options),
        &state,
        &["image"],
        Some("label = 2"),
        &read_options,
    )
    .await?;
    ```

=== "Java"

    `LanceScanner.scanPartialState` takes the storage options, base store
    parameters and session of a `ReadOptions`, and read options in a
    `PartialScanOptions`. It returns an `ArrowReader`. Any version or ref
    on the `ReadOptions` is replaced by the encoded snapshot.

    ```java
    import org.lance.ipc.PartialScanOptions;

    // On the coordinator:
    byte[] state = dataset.serializePartialState(split);

    // On a worker:
    ReadOptions readOptions = new ReadOptions.Builder().setStorageOptions(options).build();
    PartialScanOptions scanOptions = new PartialScanOptions.Builder().batchSize(1024).build();
    try (ArrowReader reader =
        LanceScanner.scanPartialState(
            allocator,
            uri,
            state,
            Collections.singletonList("image"),
            Optional.of("label = 2"),
            readOptions,
            scanOptions)) {
        while (reader.loadNextBatch()) {
            consume(reader.getVectorSchemaRoot());
        }
    }
    ```

The worker sends no request for the manifest file. Filters use no
scalar indices and `_rowoffset` is rejected. Workers that share a session
cache the metadata of data files, as full opens of the table do. Deletion
files, row ID sequences and the partial manifest are not cached.
The bytes are not a stable format: use them only with the same Lance
version and the table they came from. Unpublished datasets and legacy
storage are rejected, and the fragment slice restrictions above apply.
`serialize_partial_state` rejects a slice of a fragment that is not in the
snapshot. It also rejects a slice that ends past its fragment when the
manifest has a trusted physical row count for it, which needs a writer
version; otherwise the worker does.

The batch size, readahead, I/O buffer, late materialization and
statistics callback are never encoded in the bytes, so workers can read
the same state with different settings. Late materialization columns are
named and resolved against the encoded snapshot.

### Aggregate scan splits in Rust

Use `Scanner::plan_aggregate_splits` for `COUNT(*)`, `COUNT(column)`,
`SUM`, `MIN`, `MAX` and `AVG`, with or without `GROUP BY`. The byte cap
counts files needed by the group keys, aggregate inputs, sort keys and
filters. Other scan split restrictions still apply.

These functions accept `ORDER BY` inside the aggregate, including with
`DISTINCT`. For example, `COUNT(price ORDER BY ts)` and `AVG(price ORDER BY ts)`
both include a non-null price even when `ts` is null. As in a single scan,
Lance validates the sort keys but does not sort the inputs. Floating-point
sums and means can still round differently across splits.

For variability across workers, use `VAR_SAMP` or `STDDEV_SAMP` for a sample
and `VAR_POP` or `STDDEV_POP` for a population. Workers exchange a count,
mean and sum of squared deviations per group, not their input rows or
final variances. Nulls do not count: all four return null for no values;
one value gives zero for population measures and null for sample measures.
These split measures do not accept `DISTINCT` or aggregate `ORDER BY`.
Floating-point rounding can differ from a single scan.

To measure relationships between columns, use `CORR(x, y)` (Pearson
correlation), `COVAR_SAMP(x, y)` (sample covariance), and
`COVAR_POP(x, y)` (population covariance). Workers exchange fixed-size
statistical states, not raw pairs. Covariance supports grouping, but split
correlation is only supported without `GROUP BY`. A row contributes only when
both arguments are non-null. With no pairs, all three return null. With one
pair, only population covariance returns zero; correlation also returns null
when either argument is constant. These split measures do not accept
`DISTINCT` or aggregate `ORDER BY`. Floating-point rounding can differ
from a single scan.

`FIRST_VALUE` and `LAST_VALUE` require an `ORDER BY` inside the aggregate.
For example, `FIRST_VALUE(price ORDER BY ts ASC NULLS LAST, id ASC)`
returns the price at the earliest timestamp. A unique `id` breaks ties.
Without a unique final key, any row tied for first or last can win.
Workers send the candidate value and its sort keys, so their batches can
arrive in any order.

`NULLS LAST` places rows with a null timestamp last. A null price on
the winning row still yields null. Use `IGNORE NULLS` in the DataFusion
expression to skip rows with a null price. A measure's `FILTER` applies
before it selects a candidate. If no row qualifies, the result is null.

Split plans for these two functions do not support `DISTINCT` or sort keys
containing Arrow unions. Ordering the whole scan remains unsupported, and
result groups can arrive in any order.

`ARRAY_AGG` and `STRING_AGG` also require an `ORDER BY` inside the aggregate.
For example, `STRING_AGG(tag, ',' ORDER BY ts, id)` can produce `a,b,c`
when one worker reads `a` and `c` and another reads `b` at a timestamp
between them. Workers send values and sort keys so the coordinator can
merge individual rows before joining the strings. Include a unique final
key such as `id` for a repeatable order. Memory and network usage can grow
with every row in a group, even with small splits.

`ARRAY_AGG(tag ORDER BY ts, id)` keeps null elements by default.
Use `IGNORE NULLS` in the DataFusion expression to skip them.
`STRING_AGG` skips nulls, keeps empty strings and requires a literal
delimiter. A null delimiter means an empty separator. Both functions
return null if no values remain. For these ordered functions, Substrait
plans reject function options. Use a measure's `FILTER` to exclude rows.

With `DISTINCT`, order by the value expression alone. For example,
`STRING_AGG(DISTINCT tag, ',' ORDER BY tag DESC)` includes each non-null
tag once across all workers. The delimiter is part of the query and
cannot be checked against the worker batch schema.

Both functions use Arrow lists with 32-bit element offsets internally.
Split plans reject values containing Arrow unions, run-end encoded arrays,
zero-width fixed-size binary or zero-length fixed-size lists. Sort keys
cannot contain Arrow unions.

Each worker opens the same dataset version and configures the same
scanner. It sends every batch from `execute_aggregate_split` to the
coordinator, which calls `merge` once for the whole plan. For example,
a group with values `[2, 4]` on one worker and `[12]` on another has
a total of 18 and a mean of 6. The intermediate batches carry the sum
and count needed to compute that mean.

You can mix ordinary aggregates with `DISTINCT` measures.
For example, if two workers see `[2, 4, 2]` and `[4, 12]` in one group,
`SUM(price)` returns 24. The distinct values are `2`, `4` and `12`, so
`COUNT(DISTINCT price)` returns 3, `SUM(DISTINCT price)` returns 18 and
`AVG(DISTINCT price)` returns 6. Each measure applies its own filter
before deduplication.

`COUNT(DISTINCT shop, customer)` counts each pair once per group across
all workers. A row contributes only if every argument is non-null.
For example, `COUNT(DISTINCT shop, customer) FILTER (WHERE paid)` counts
a pair if at least one of its rows has `paid = true`. Passing a single
struct to `COUNT(DISTINCT ...)` counts a non-null struct even when one of
its fields is null. These rules also apply to single-stage scans.

Use `AggregateExpr::builder().count_distinct_columns("shop", "customer", [])`
for two columns. Pass additional columns in the last argument, for example
`["day"]` to count distinct triples. Tuple keys cannot contain Arrow
unions, `FixedSizeBinary(0)` or fixed-size lists of length zero.

As in a single scan, `DISTINCT` compares values after type conversion.
For example, `AVG` converts integers to `Float64`, so two large integers
above 2^53 can count as one value. `AVG(DISTINCT duration)` and averages
of decimals with a negative scale are unsupported.

For distinct counts, sums and means, workers send unique values to
the coordinator. Memory use and network traffic grow with the number
and size of distinct values or tuples per group and measure. Split caps
only limit the input. `MIN` and `MAX` send just the extrema.

```rust
use futures::{stream, StreamExt, TryStreamExt};
use lance::dataset::scanner::{AggregateExpr, SplitOptions};

let mut scan = ds.scan();
scan.filter("price > 0")?.aggregate(
    AggregateExpr::builder()
        .group_by("category")
        .sum("price").alias("total")
        .avg("price").alias("mean")
        .count_distinct("price").alias("price_count")
        .build(),
)?;
let plan = scan.plan_aggregate_splits(&SplitOptions::default()).await?;

// Run the workers locally for this example.
let partials = stream::iter(plan.splits().to_vec())
    .then(move |split| {
        let worker = scan.clone();
        async move { worker.execute_aggregate_split(&split).await }
    })
    .try_flatten();
let mut results = plan.merge(partials)?;
while let Some(batch) = results.try_next().await? {
    compute_on_batch(batch);
}
```

The engine must deliver each worker batch exactly once and propagate
worker errors. Batches may arrive in any order. Use the same Lance build
on all processes because the intermediate Arrow schema is internal.
If pruning leaves no splits, merge an empty stream. A global `COUNT`
returns zero, other global aggregates return NULL, and a grouped query
returns no rows.

### Aggregate scan splits in Python

Pass the same serialized Substrait aggregate plan to each scanner. For
example, given `aggregate_bytes` for a grouped average, run the workers
locally as follows:

```python
import lance

def run_query(uri, version, aggregate_bytes):
    def open_scan():
        ds = lance.dataset(uri, version=version)
        return ds.scanner(substrait_aggregate=aggregate_bytes)

    plan = open_scan().plan_aggregate_splits(max_rows=100_000)

    def partial_batches():
        for split in plan.splits:
            with open_scan().execute_aggregate_split(split) as reader:
                yield from reader

    with plan.merge(partial_batches()) as result:
        return result.read_all()
```

Keep the plan on the coordinator. To run workers remotely, send each one
a split, the dataset URI and version, and the same scan options. Leave
`fragment_slices` unset. Calling `to_reader()` on a sliced scan would
finalize its local average and lose the counts needed for the global mean.

Return every worker batch exactly once, for example via Arrow IPC with
`plan.partial_schema`. Use the same Lance build on all processes. Pass a
`pyarrow.RecordBatchReader` or an iterable of batches to `plan.merge`.
The merge consumes and closes a supplied reader in the background. Avoid
concurrent reads or closes. Propagate worker errors to the coordinator.
If there are no splits, call `plan.merge([])` to get the empty-input result.

### Aggregate results across languages

A Substrait scanner aggregate can group by any number of keys in a single
grouping set. Plans with multiple grouping sets, such as a regional subtotal
and a grand total from `ROLLUP(region)`, are rejected rather than returning only
the subtotals. This applies to both single scans and distributed scans.

Single-stage scans in Python, Java and Rust share the following rules
with distributed scans in Python and Rust. These rules apply with or without
an aggregate `ORDER BY`. Result schemas are unchanged.
The `MIN` and `MAX` rules apply with or without `DISTINCT`.

- Grouped floating-point `MIN` and `MAX` use Arrow's total order for NaNs,
  infinities and signed zeros. For example, `MIN` over a group of positive
  infinities now returns positive infinity. Earlier versions could return
  the largest finite value.
- `MIN` and `MAX` ignore null structs and compare fields in order, with
  null fields sorting first. Previously, a null field could make the
  result depend on the order of the input rows.
- For durations, `AVG` without `DISTINCT` uses a 128-bit sum with or
  without `GROUP BY`. Averaging two copies of the largest signed 64-bit
  duration returns that same duration without overflowing. The result
  keeps the input unit and truncates fractional units toward zero.
- For decimals with a negative scale, both `AVG(x)` and `AVG(DISTINCT x)`
  fail during planning. In Python, catch `ValueError` when calling
  `to_reader()` or `to_table()` on a single scan. For a distributed scan,
  catch `NotImplementedError` when calling `plan_aggregate_splits()` or
  `execute_aggregate_split()`, before reading any batches.

In Substrait plans, omit function options for `FIRST_VALUE` and `LAST_VALUE`
to use the default `RESPECT NULLS` behavior. This also applies to single
scans in Java using `ScanOptions.Builder.substraitAggregate`. Lance now
rejects options it previously ignored, including an explicit `RESPECT_NULLS`.

To skip null prices in `FIRST_VALUE(price ORDER BY ts, id)`, set
`Measure.filter` to `is_not_null(price)` in the Substrait plan. This gives
the same result as `IGNORE NULLS` and also works for `LAST_VALUE`. Combine
the predicate with any existing measure filter using `AND`. Filtering only
the measure preserves other aggregates and keeps groups where every price
is null.

For ordered `ARRAY_AGG` and `STRING_AGG`, omit function options in
Substrait plans. This also applies to single scans using Python's
`ScannerBuilder.substrait_aggregate` or Java's
`ScanOptions.Builder.substraitAggregate`.

If your planner emits `IGNORE_NULLS` for `ARRAY_AGG(tag ORDER BY ts, id)`,
remove the option and set `Measure.filter` to `is_not_null(tag)`.
Combine this predicate with any existing measure filter using `AND`.
Filtering only the measure preserves other aggregates and keeps groups
where every tag is null.

For `STRING_AGG`, simply remove `IGNORE_NULLS`. The function already
skips null values.

### Aggregate scan splits in Java

Use `planAggregateSplits` on a scanner configured with a serialized
Substrait aggregate. Omit the aggregate input or read the scanned table
without filtering or remapping fields. For `SELECT COUNT(*) FROM source WHERE id < 1`,
pass the plan for `SELECT COUNT(*) FROM source` and set
`ScanOptions.Builder.filter("id < 1")`. A filter on a single measure stays
in the Substrait plan. An embedded input filter causes
`UnsupportedOperationException` when you call `dataset.newScan(scan)`.

Pin the dataset version and send each worker its assignment, the dataset
URI and version, and the same scan options, including any serialized row
ID allowlist and blocklist. The worker applies both before computing partial
aggregates.
Keep the plan on the coordinator and use the same Lance build throughout.

```java
ByteBuffer aggregate = ByteBuffer.allocateDirect(planBytes.length);
aggregate.put(planBytes).flip();
ScanOptions scan = new ScanOptions.Builder().substraitAggregate(aggregate).build();
SplitOptions caps = SplitOptions.builder().maxRows(100_000).build();

try (LanceScanner planner = dataset.newScan(scan);
     AggregateSplitPlan plan = planner.planAggregateSplits(caps)) {
  ArrowReader partials = engine.openPartialReader(plan.getSplits(), plan.getPartialSchema());
  try (ArrowReader result = plan.merge(partials)) {
    while (result.loadNextBatch()) {
      consume(result.getVectorSchemaRoot());
    }
  }
}
```

Here `engine.openPartialReader` and `consume` are application code.
Each worker opens the pinned version and runs the following loop.
The application supplies `sendBatch`, for example using Arrow IPC.

```java
try (LanceScanner worker = snapshot.newScan(scan);
     ArrowReader partials = worker.executeAggregateSplit(split)) {
  while (partials.loadNextBatch()) {
    sendBatch(partials.getVectorSchemaRoot());
  }
}
```

Leave `fragmentSlices` unset. Calling `scanBatches()` on a sliced scanner
would finalize each worker's average and lose the counts needed for the
global mean. Deliver every partial batch exactly once. Propagate worker
errors and use the plan's partial schema even for a reader with no batches.
The engine handles scheduling and retries.

Once export begins, `merge` owns the input reader, even on failure. It
can read it on a background thread. Close the result before closing the
allocator. The result can outlive the plan.

The [aggregate result rules](#aggregate-results-across-languages) also
apply to distributed Java scans. For a decimal with a negative scale,
both `AVG(x)` and `AVG(DISTINCT x)` fail before the first batch. Catch
`UnsupportedOperationException` when calling `scanBatches()`,
`planAggregateSplits()` or `executeAggregateSplit()`.

### Resume a Python scan with a page token

Use `scanner.to_page()` to resume a deterministic scan without increasing
the offset on each request. Pagination works with or without an explicit
`order_by`; if sort keys tie, rows are ordered by physical row address.

```python
import lance

ds = lance.dataset("events.lance")
scan = ds.scanner(
    filter="status = 'ready'",
    columns=["event_id", "event_time"],
    order_by=["event_time"],
)
page, token = scan.to_page(100)
if token is not None:
    next_page, token = scan.to_page(100, page_token=token)
```

Keep the same scanner, or reopen the original dataset version and recreate
the scan with the same options. A token from a different snapshot or query
is rejected. A `None` token marks the final page. Do not combine pagination
with `limit`, `offset`, or search.

### Count matches while reading a page in Python

Use `to_table_with_total_hits()` on a limited scanner when you need both the
result rows and the number of matches in the same dataset snapshot. The total is
independent of the offset and limit: even a page past the end can have matches.

```python
scan = ds.scanner(filter="label = 2", offset=100, limit=20)
page, hits = scan.to_table_with_total_hits(up_to=10_000)
```

Omit `up_to` for an exact count. With a cap, `hits.relation == "eq"` means
`hits.value` is exact, and `"gte"` means at least that many rows matched.
This also works for simple row-level text searches, but not vector search.

### Count matches while reading a page in Rust

Use `Scanner::try_into_stream_with_metadata` when a caller needs both a page
and the number of matching rows. Both refer to the same dataset version.
The count covers distinct visible rows before projection, offset and limit.
For example, a page past the end can be empty and still report a positive total.

```rust
use std::num::NonZeroU64;
use futures::TryStreamExt;
use lance::dataset::scanner::{MetadataRequest, TrackTotalHits};

let cap = NonZeroU64::new(10_000).unwrap();
let request = MetadataRequest::new().track_total_hits(TrackTotalHits::UpTo(cap));
let mut page = ds.scan()
    .filter("label = 2")?
    .limit(Some(20), Some(100))?
    .try_into_stream_with_metadata(request)
    .await?;

while let Some(batch) = page.try_next().await? {
    compute_on_batch(batch);
}
if let Some(hits) = page.metadata()?.total_hits {
    println!("{} {}", hits.relation.as_str(), hits.value);
}
```

With this cap, 9,999 matches produce `eq 9999`. A count of 10,000 or more
produces `gte 10000`. Use `TrackTotalHits::Exact` for a full count. Tracking
defaults to `Off`. Explicit counts support scalar scans with deterministic
filters and single-column row-level full-text term or positive OR searches.
An unsupported query returns `UnsupportedMetadata` when opening the stream.

Batches arrive as the data plan produces them. The final poll drives remaining
count work and can still return an error after the last batch. `metadata()`
returns immediately with `Pending` until successful EOF or a terminal error.
Closing or dropping an unfinished stream cancels remaining work.

### Filter push-down

Lance embraces the utilization of standard SQL expressions as predicates for dataset filtering.
By pushing down the SQL predicates directly to the storage system,
the overall I/O load during a scan is significantly reduced.

Currently, Lance supports a growing list of expressions.

* `>`, `>=`, `<`, `<=`, `=`
* `AND`, `OR`, `NOT`
* `IS NULL`, `IS NOT NULL`
* `IS TRUE`, `IS NOT TRUE`, `IS FALSE`, `IS NOT FALSE`
* `IN`
* `LIKE`, `NOT LIKE`
* `regexp_match(column, pattern)`
* `~`, `~*`, `!~`, `!~*` (regular-expression match, `*` for case-insensitive)
* `any_element(list_column, 'predicate')` (experimental), see [below](#filtering-on-elements-of-a-list-of-structs)
* `CAST`
* `CASE WHEN ... THEN ... [ELSE ...] END` and `CASE value WHEN ... THEN ... [ELSE ...] END`

For example, the following filter string is acceptable:

```sql
((label IN [10, 20]) AND (note['email'] IS NOT NULL))
    OR NOT note['created']
```

A filter is one expression, optionally followed by `;`. Anything after it, such
as `LIMIT 1`, `ORDER BY a` or a second expression, is rejected with an error. To
bound the result, use the scan's `limit` and `offset` options, as shown in
[Reading Lance Dataset](#reading-lance-dataset).

Nested fields can be accessed using the subscripts. Struct fields can be
subscripted using field names, while list fields can be subscripted using
indices.

If your column name contains special characters or is a [SQL Keyword](https://docs.rs/sqlparser/latest/sqlparser/keywords/index.html),
you can use backtick (`` ` ``) to escape it. For nested fields, each segment of the
path must be wrapped in backticks.

```sql
`CUBE` = 10 AND `column name with space` IS NOT NULL
  AND `nested with space`.`inner with space` < 2
```

!!! warning

    Field names containing periods (`.`) are not supported.

Literals for dates, timestamps, and decimals can be written by writing the string
value after the type name. For example

```sql
date_col = date '2021-01-01'
and timestamp_col = timestamp '2021-01-01 00:00:00'
and decimal_col = decimal(8,3) '1.000'
```

A plain string compared with a date or timestamp column, such as
`timestamp_col > '2021-01-01'`, is read as a date or a timestamp to match the
column.

A plain number in a comparison, `BETWEEN` or `IN` with a decimal column, such as
`decimal_col < 0.055`, is compared exactly with the digits as written; it is not
rounded to the column's scale or converted to a float. A number whose digits as
written do not fit a 256-bit decimal, such as `1e-80` or `1e200`, is not
supported. Arithmetic on plain numbers, such as `decimal_col > 0.1 + 0.2`, is
evaluated in floating point first and then compared as the shortest decimal
that rounds to the result.

For timestamp columns, the precision can be specified as a number in the type
parameter. Microsecond precision (6) is the default.

| SQL | Time unit |
|-----|-----------|
| `timestamp(0)` | Seconds |
| `timestamp(3)` | Milliseconds |
| `timestamp(6)` | Microseconds |
| `timestamp(9)` | Nanoseconds |

Lance internally stores data in Arrow format. The mapping from SQL types to Arrow is:

| SQL type | Arrow type |
|----------|------------|
| `boolean` | `Boolean` |
| `tinyint` / `tinyint unsigned` | `Int8` / `UInt8` |
| `smallint` / `smallint unsigned` | `Int16` / `UInt16` |
| `int` or `integer` / `int unsigned` or `integer unsigned` | `Int32` / `UInt32` |
| `bigint` / `bigint unsigned` | `Int64` / `UInt64` |
| `float` | `Float32` |
| `double` | `Float64` |
| `decimal(precision, scale)` | `Decimal128` |
| `date` | `Date32` |
| `timestamp` | `Timestamp` (1) |
| `string` | `Utf8` |
| `binary` | `Binary` |

(1) See precision mapping in previous table.

#### Filtering on elements of a list of structs

!!! warning "Experimental API"

    `any_element` is experimental. Its function name, call syntax, and
    predicate syntax are not finalized and may change incompatibly in future
    releases. Do not rely on the current syntax as a stable API.

`any_element(list_column, 'predicate')` keeps a row when at least one element of
a `list<struct>` column satisfies the predicate, with every condition evaluated
on that same element. For a column `detections: list<struct<label: string, confidence: float>>`:

```sql
any_element(detections, 'label = ''car'' AND confidence > 0.9')
```

matches rows with a car detected above 0.9 confidence, and not rows that have
a car below 0.9 next to another object above it.

The predicate is a string literal that refers to the element's fields by name,
and accepts the same expressions as any other filter. Because it is a string,
single quotes inside it are doubled. It cannot refer to columns outside the
element; combine those with `AND` or `OR` outside the call. It may only call
immutable functions, so functions such as `now()` and `random()` are rejected.

The result follows SQL three-valued logic: NULL for a null list, TRUE if the
predicate is TRUE on some element, otherwise NULL if it is NULL on some element,
otherwise FALSE. An empty list is FALSE.

When simple predicates refer directly to scalar fields of a top-level
list of structs, `any_element` and `count_elements` can read only the required
children if the scan does not otherwise need the full list. Predicates over
packed structs, other expressions, and snapshots with data overlays continue
to read the list value normally.

The same filter can be written as a lambda, which needs no quoting:

```sql
array_any_match(detections, d -> d.label = 'car' AND d.confidence > 0.9)
```

Lance rewrites it to the `any_element` call above, so the two behave the same.
`any_match` is an alias, and fields can also be written `d['label']`. The lambda
has one parameter, and its body may only refer to that parameter's fields.
`array_filter` also accepts an element predicate, as described below. Other
lambda functions and lambdas nested inside a predicate body are not supported.

A `listelement` scalar index on the list column answers `any_element` filters
from the index. Its `keys` name the element fields it indexes, in order:

```python
from lance.indices import IndexConfig

dataset.create_scalar_index(
    "detections",
    IndexConfig(index_type="listelement", parameters={"keys": ["label", "confidence"]}),
)
```

The index is used when the predicate fixes the first key with `=`, `IN` or
`IS NULL`. Conditions on further keys narrow the search: equalities on a prefix
of the keys, then one range on the next key. When the predicate has conditions
the index cannot answer, such as one on a field that is not a key, the rows the
index finds are rechecked with `any_element` itself, so the index never changes
the result. Keys may be booleans, integers, floats, dates, timestamps, strings
or binaries. The index follows its key fields through renames. If a key field
is dropped or changes type, queries stop using the index and scan instead; drop
and recreate it.

!!! warning "Experimental"

    The `listelement` index is an experimental format feature. Its files may
    change incompatibly; after such a change the index must be rebuilt, but the
    data itself is never rewritten.

### Filtering elements within a list

!!! warning "Experimental API"

    `filter_elements` and the `array_filter` lambda syntax are experimental
    and may change incompatibly in future releases.

Use `filter_elements` to keep matching elements inside each `list<struct>` row:

```python
cars = "filter_elements(detections, 'label = ''car'' AND confidence > 0.9')"
table = dataset.to_table(columns={"cars": cars})
```

In row filters, the equivalent lambda form needs no nested quoting:

```sql
array_length(array_filter(detections, d -> d.label = 'car' AND d.confidence > 0.9)) > 0
```

Only TRUE keeps an element; FALSE and NULL discard it. Element order and
duplicates are preserved. A NULL list stays NULL; an empty list or a list
without matches returns an empty list. A NULL struct element reads as NULL in
every field, so `d.label IS NULL` can retain it. Nested struct fields are
supported, including fields below NULL structs.

The predicate follows the same field-scope and immutable-function rules as
`any_element`. List and LargeList retain their type and item metadata.
FixedSizeList returns a variable-length List because filtering changes row
lengths. Primitive element types are not supported.

Filtered lists can be composed and used in row filters or updates:

```python
table = dataset.to_table(filter=f"array_length({cars}) > 0")
dataset.update({"detections": cars}, where="width >= 1920")
```

```sql
filter_elements(filter_elements(detections, 'label = ''car'''), 'confidence > 0.9')
```

Filtering elements evaluates the list values; it does not use a `listelement`
index to construct the returned list.

The lambda rewrite described here applies to row filters. Projection expressions
using DataFusion's native lambda functions retain their existing behavior; use
`filter_elements` in projections and updates for the semantics described above.

Use `transform_elements` to derive new values from each struct element:

```python
labels = "transform_elements(detections, 'upper(label)')"
table = dataset.to_table(columns={"labels": labels})
```

The expression is a non-null SQL string literal over the element fields and may
only call immutable functions. Its result type determines the returned element
type, including numeric, string, boolean, and struct values. For example:

```sql
transform_elements(detections, 'confidence * 100')
transform_elements(
    filter_elements(detections, 'label = ''car'''),
    'named_struct(''label'', upper(label), ''confidence'', confidence)'
)
```

Element order and list lengths are preserved. NULL lists remain NULL, empty
lists remain empty, and NULL struct elements remain NULL even for constant
expressions. Expressions never evaluate backing values under NULL lists or
NULL elements. Fields below nested NULL structs read as NULL; expressions such
as `coalesce` may replace those NULL field values. List returns List, LargeList
returns LargeList, and FixedSizeList returns List. Primitive input elements are
not supported.

The function works in projections, row filters, and updates:

```python
dataset.update({
    "detections": "transform_elements(detections, "
    "'named_struct(''label'', upper(label), ''confidence'', confidence)')"
})
```

`transform_elements` is experimental. It evaluates list values during the scan;
it does not use a `listelement` index or promise a performance improvement.

### Random read

One distinct feature of Lance, as columnar format, is that it allows you to read random samples quickly.

=== "Python"

    ```python
    # Access the 2nd, 101st, and 501st rows
    data = ds.take([1, 100, 500], columns=["image", "label"])
    ```

=== "Rust"

    ```rust
    use lance::dataset::ProjectionRequest;

    // Access the 2nd, 101st, and 501st rows
    let batch = ds
        .take(
            &[1, 100, 500],
            ProjectionRequest::from_columns(["image", "label"], ds.schema()),
        )
        .await?;
    ```

=== "Java"

    ```java
    import org.apache.arrow.vector.ipc.ArrowReader;
    import java.util.Arrays;

    // Access the 2nd, 101st, and 501st rows
    try (ArrowReader reader =
        ds.take(Arrays.asList(1L, 100L, 500L), Arrays.asList("image", "label"))) {
      while (reader.loadNextBatch()) {
        // process reader.getVectorSchemaRoot()
      }
    }
    ```

The ability to achieve fast random access to individual rows plays a crucial role in facilitating various workflows
such as random sampling and shuffling in ML training.
Additionally, it empowers users to construct secondary indices,
enabling swift execution of queries for enhanced performance.

## Table Maintenance

Some operations over time will cause a Lance dataset to have a poor layout. For
example, many small appends will lead to a large number of small fragments. Or
deleting many rows will lead to slower queries due to the need to filter out
deleted rows.

To address this, Lance provides methods for optimizing dataset layout.

### Compact data files

`dataset.optimize.compact_files(...)` can merge adjacent small fragments into
fewer files. The `target_rows_per_fragment` option sets the target row count
for each output fragment.

Each rewrite task preserves the relative order of surviving rows. Rewritten
fragments receive new IDs, so compaction can change row order across the
dataset. See [Compaction Algorithm](compaction.md)
for details on candidate selection, boundary splitting, source budgets, and
re-encode vs. binary copy execution.

!!! note

    Compaction creates a new version of the table, or two when it both
    rewrites fragments and repacks columns (see below). It does not delete the
    old versions of the table and the files referenced by them.

=== "Python"

    Compact after small fragments accumulate so each rewrite can combine several fragments.
    The example uses a target of six rows.

    ```python
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import lance
    import pyarrow as pa

    with TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "events.lance"
        dataset = lance.write_dataset(pa.table({"id": [0, 1]}), path)
        dataset.insert(pa.table({"id": [2, 3]}))
        dataset.insert(pa.table({"id": [4, 5]}))

        print(len(dataset.get_fragments()))  # 3
        dataset.optimize.compact_files(target_rows_per_fragment=6)
        print(len(dataset.get_fragments()))  # 1
        print(dataset.to_table(columns=["id"])["id"].to_pylist())  # [0, 1, 2, 3, 4, 5]
    ```

=== "Rust"

    ```rust
    use lance::dataset::optimize::{compact_files, CompactionOptions};
    use lance::Dataset;

    let mut dataset = Dataset::open("./alice_and_bob.lance").await?;
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 1024 * 1024,
            ..Default::default()
        },
        None,
    )
    .await?;
    ```

=== "Java"

    ```java
    import org.lance.Dataset;
    import org.lance.compaction.CompactionOptions;

    try (Dataset dataset = Dataset.open("./alice_and_bob.lance", allocator)) {
      dataset.compact(
          CompactionOptions.builder()
              .withTargetRowsPerFragment(1024 * 1024L)
              .build());
    }
    ```

During compaction, Lance can also remove deleted rows. Rewritten fragments will
not have deletion files. This can improve scan performance since the soft deleted
rows don't have to be skipped during the scan.

When files are rewritten, the physical row addresses (`_rowaddr`) of the compacted rows change.
Run `compact_files()` before `optimize_indices()` or index rebuilds so Lance can remap or update
secondary indices against the compacted fragments (see [Compaction and Rebuilding](indexing.md#compaction-and-rebuilding)).
If your application needs logical row identifiers that remain constant across updates and compaction,
enable [Stable Row IDs](row_ids.md).

#### Repack columns

Each `add_columns` backfill gives every fragment one more data file, and no
compaction trigger counts data files, so those files pile up and slow down
scans and random reads. Compaction can repack a fragment's columns into
fewer data files instead. A repack moves no rows, so fragment ids, row
addresses, deletions, data overlays and index coverage stay as they are.

Repacking is off by default. Set `max_data_files_per_fragment`, as a
`compact_files` argument or as the table config key
`lance.compaction.max_data_files_per_fragment`, to repack a fragment that holds
its columns in more files than this.

`scope` limits a run to one kind of work: `"rewrite_fragments"`,
`"repack_columns"`, or `"all"` (the default). `scope="repack_columns"` is
available when `max_data_files_per_fragment` is set or `reclaim_dead_columns=True`
and the compaction mode allows re-encoding. Repack tasks come after
the rewrite tasks, so `max_source_fragments`, `max_source_rows` and
`max_source_bytes` reach them only once the rewrites fit; use
`scope="repack_columns"` to budget repacks on their own.

```python
dataset.optimize.compact_files(max_data_files_per_fragment=2)

# Only repack.
dataset.optimize.compact_files(max_data_files_per_fragment=1, scope="repack_columns")

# Per fragment: live data files, file sizes, fields per file, dead-slot ratio,
# overlay count.
dataset.stats.column_layout_stats()
```

A file-count repack only merges files it can empty. Files holding a blob column, a column
only partly present in the fragment, or spilled row lineage stay as they are,
so a fragment can stay above the limit. Fragments with legacy (V1) data files
are not repacked.

To reclaim space after dropping or recomputing a column, set
`reclaim_dead_columns=True`. This repacks up to one eligible primary-storage V2
file per fragment that contains both dead slots and live columns. All those
live columns must fit entirely in that source file. Other live files, such as
one holding a recomputed embedding, keep their paths and column mappings.
Whole-fragment rewrites take precedence. With both triggers enabled, reclamation
takes precedence for each fragment eligible for repacking.

```python
dataset.optimize.compact_files(reclaim_dead_columns=True, scope="repack_columns")

# Keep just the latest version when older versions are no longer needed.
dataset.cleanup_old_versions(retain_versions=1)
```

Repacked files remain readable from retained versions until cleanup removes
their last references. The dead-slot ratio counts slots, so compare actual file
sizes to measure space reclamation.

### Cleanup old versions

Lance is an immutable format — every write creates a new version. The new version
only writes the data that changed, so an insert writes the new rows and an update
rewrites the affected columns for the affected rows. Even a delete creates a
small deletion file. However, old versions still reference the previous data
files, so those files are kept on disk until explicitly removed. Over time this
means storage grows with each operation — inserts, updates, and deletes alike.

Keeping old versions has important benefits: readers that opened an older version
can continue reading it without interference from concurrent writers, providing
snapshot isolation. Old versions also enable time travel queries, letting you
read snapshots from the retained version history.

`cleanup_old_versions` deletes old version metadata and data files no longer
needed by retained versions or descendant branches in the same dataset root,
reclaiming the accumulated storage.

!!! warning "Shallow-clone sources need explicit retention"

    Cleanup cannot discover shallow clones at separate dataset URIs. Cleaning
    their source, including through automatic cleanup, can delete shared files
    and cause not-found errors when reading the clones. Before creating a shallow
    clone, tag the cloned version on the source and keep that tag while the clone
    needs its files. See [Shallow clones and cleanup](tags_and_branches.md#shallow-clones-and-cleanup)
    for the retention workflow and its limits.

!!! warning

    Once old versions are cleaned up, time travel queries to those versions are
    no longer possible. Choose your retention window (`older_than`) accordingly —
    any version removed by cleanup cannot be recovered.

    `lance.dataset(uri, asof=t)` selects the latest retained version created before
    `t`. If the version that was current at `t` has been removed, it can return an
    older retained version, including one kept by a tag or branch. For example,
    if `t` falls between versions 2 and 3 and cleanup removes version 2 but keeps
    version 1, `asof=t` returns version 1. It raises `ValueError` only when no
    retained version predates `t`. Use `version=N` to request a specific snapshot;
    opening that version fails if it has been removed.

```python
import lance

dataset = lance.dataset("./my_dataset.lance")
dataset.cleanup_old_versions()
```

By default, versions older than two weeks are removed. You can override this with
the `older_than` parameter (a `timedelta`):

```python
from datetime import timedelta

dataset.cleanup_old_versions(older_than=timedelta(days=1))
```

For multiple retention windows, pass a `CleanupPolicy` containing ordered `CleanupRule` entries. This example keeps
full recent history, hourly samples between two and seven days, daily samples
between seven and thirty days, and expires everything older than thirty days:

```python
from lance import CleanupPolicy, KeepOne, RemoveAll

dataset.cleanup_old_versions(
    policy=CleanupPolicy(rules=[
        KeepOne(per_interval=timedelta(hours=1), older_than=timedelta(days=2)),
        KeepOne(per_interval=timedelta(days=1), older_than=timedelta(days=7)),
        RemoveAll(older_than=timedelta(days=30)),
    ])
)
```

`KeepOne` and `RemoveAll` implement `CleanupRule`. A `CleanupPolicy` contains
the ordered rules; `CleanupPolicy()` defaults to a single
`RemoveAll(older_than=timedelta(days=14))`, matching existing cleanup behavior.
Ages must strictly increase. Each version uses the oldest matching `KeepOne`
rule, with separate buckets for each band. `RemoveAll` is optional and must be
last; without it, sampled history has no expiration limit. Empty policies,
duplicate thresholds and unsupported rules are rejected. Comparisons are strictly
older-than: a version exactly at a threshold stays in the younger band.

`KeepOne.older_than` must be at least two days. Sampling ages are relative to the
hinted commit timestamp, falling back to this dataset's commit when no hint
exists. The hinted version and every later version are protected from thinning,
even with backwards clocks or `LANCE_USE_VERSION_HINT=0` in the cleaner.
`RemoveAll.older_than` is a wall-clock expiration age and expires sampled versions
too. Each sampling interval aligns to the UTC Unix epoch and selects the newest
eligible commit timestamp, breaking ties by version number.

Tags, current versions and branch dependencies remain protected. `versions` and
`retain_versions` limit which versions either operation can remove. Cleanup also
preserves the data, indices and blobs needed by retained snapshots. The same
`policy` is accepted by `explain_cleanup_old_versions` for a read-only preview.

Retention rules work with both values of `delete_unverified`. By default, cleanup
preserves recent files that no manifest references. With `delete_unverified=True`,
it can remove those files immediately; files needed by retained snapshots remain
protected in either mode.

The existing top-level `older_than` keeps its wall-clock expiration meaning.
Existing cleanup calls and defaults continue to work. The single-window shorthand
`older_than=timedelta(days=7), keep_one=KeepOne(timedelta(days=1), timedelta(days=2))`
is also supported. Do not combine `policy` with `older_than` or `keep_one`.

Rust uses `cleanup::RetentionPolicy::new(Vec<CleanupRule>)` through
`.with_retention_policy(...)`; the old `cleanup::retention::CleanupPolicy`
name remains as a deprecated alias. The dataset-level `cleanup::CleanupPolicy`
remains available for version and file-cleanup filters. Java accepts
`dataset.cleanup(new CleanupPolicy(rules))`, using
`CleanupRule.keepOne(perInterval, olderThan)` and
`CleanupRule.removeAll(olderThan)`. Existing native policy filters still apply.

For automatic cleanup, use the same rules with duration strings:

```python
import json

dataset.update_config({
    "lance.auto_cleanup.interval": None,
    "lance.auto_cleanup.older_than": None,
    "lance.auto_cleanup.policy_interval": "100",
    "lance.auto_cleanup.policy": json.dumps({"rules": [
        {"type": "keep_one", "per_interval": "1h", "older_than": "2days"},
        {"type": "keep_one", "per_interval": "1day", "older_than": "7days"},
        {"type": "remove_all", "older_than": "30days"},
    ]}),
})
```

The policy interval is a version count. Older clients ignore this activation key
and leave automatic retention cleanup disabled. The legacy interval must be
removed atomically when activating either policy form; unsafe combinations are
rejected before publication. Do not combine this policy with
`lance.auto_cleanup.older_than` or the
single-window `lance.auto_cleanup.keep_one.*` settings.

Thinning also supports local filesystems and S3 Express. The hint-relative
two-day minimum provides a retention buffer for delayed hint writes; it does not
make hint updates monotonic. On stores using hints, unreadable or malformed hints
fail cleanup instead of using the wall clock. If explicit expiration has removed
an older hinted manifest, cleanup falls back to the dataset snapshot, as latest
version discovery does when a hint target is missing. A missing current manifest
still fails cleanup.

!!! note

    Tagged versions are exempt from cleanup. See [Tags and Branches](tags_and_branches.md)
    for details.

By default, Lance only removes files that it can **verify** are no longer needed.
A file is verified when Lance can see that it was referenced by an older version
and is no longer referenced by any newer version. However, some orphaned files
cannot be verified this way — for example, files left behind by aborted or failed
commits that were never recorded in any version. These files are
indistinguishable from files being written by an in-progress operation, so their
**age** is the only evidence that no operation still owns them: by default Lance
removes an unverifiable file only if it is at least **7 days** old.

Cleanup will never delete the current (active) version. Passing
`older_than=timedelta(0)` makes historical versions eligible for removal, but
tagged versions and branch dependencies remain protected. If any tagged version
matches the cleanup parameters, the default `error_if_tagged_old_versions=True`
raises an exception; setting it to `False` skips those versions instead.

Choose a retention window that keeps snapshots still in use by readers and
writers. Use `explain_cleanup_old_versions` to preview the removal candidates
without deleting files.

The `delete_unverified` flag enables a more aggressive strategy that will also
delete unverified files regardless of their age:

```python
dataset.cleanup_old_versions(
    older_than=timedelta(hours=2),
    delete_unverified=True,
)
```

!!! danger

    `delete_unverified=True` removes the 7-day age protection entirely: an
    unverifiable file is deleted whatever its age. Age is the only thing that
    distinguishes an abandoned file from one an operation is still writing, so with
    the flag set there is nothing left to make that distinction.

    Only use it when you can guarantee that **no other process is operating on the
    dataset at all**. Any concurrent write may have its files deleted out from under
    it, leaving the dataset corrupted.

Control file deletion throughput with two independent options:

- `delete_concurrency`: maximum concurrent file deletes. If omitted, uses the object
  store's I/O parallelism, configurable via the `LANCE_IO_THREADS` environment variable.
- `delete_rate_limit`: maximum delete requests per second. Unlimited when omitted.

Both values must be positive integers.

```python
dataset.cleanup_old_versions(delete_concurrency=32, delete_rate_limit=100)
```

### Automatic cleanup

Instead of calling `cleanup_old_versions` manually, you can configure Lance to
clean up old versions automatically during writes. When auto cleanup is enabled,
Lance will run cleanup every *N* commits (the **interval**), removing versions
older than a specified duration.

Auto cleanup can be enabled when creating a new dataset:

```python
import lance
import pyarrow as pa
from lance import AutoCleanupConfig

table = pa.table({"id": range(100)})
ds = lance.write_dataset(
    table,
    "./my_dataset.lance",
    auto_cleanup_options=AutoCleanupConfig(
        interval=20,             # run cleanup every 20 commits
        older_than_seconds=3600, # remove versions older than 1 hour
    ),
)
```

Or enabled on an existing dataset:

```python
ds = lance.dataset("./my_dataset.lance")
ds.optimize.enable_auto_cleanup(
    AutoCleanupConfig(
        interval=20,
        older_than_seconds=3600,
    )
)
```

And disabled again:

```python
ds.optimize.disable_auto_cleanup()
```

Auto cleanup parameters can also be set directly via dataset config keys. See the
[Table Config Specification](../format/table/table_config.md) for the full list of
`lance.auto_cleanup.*` keys:

```python
ds.update_config({
    "lance.auto_cleanup.interval": "20",
    "lance.auto_cleanup.older_than": "3600s",
    "lance.auto_cleanup.delete_concurrency": "32",
    "lance.auto_cleanup.delete_rate_limit": "100",
})
```

!!! warning

    The Python `lance.write_dataset` API has no per-write option to skip
    automatic cleanup. If cleanup should run outside your write path, use
    `ds.optimize.disable_auto_cleanup()` to turn it off for the dataset and
    [run cleanup separately](#other-cleanup-strategies).

### Other cleanup strategies

It is common to run cleanup as a periodic background task on a dedicated server
(for example, via a cron job or scheduled workflow). This keeps cleanup off the
write path entirely, avoiding any impact to write latency, but requires setting
up and maintaining additional infrastructure.

## Choosing a data file version

When writing 2.2 files, Lance can try a bounded dictionary for scalar pages
whose sample contains repeats but predicts too many distinct values. This can
reduce the size of interleaved categorical and numeric columns. The writer
limits each extra attempt to 16,384 entries and 512 KiB of distinct value data,
with up to four simultaneous attempts per process. Set
`LANCE_ENCODING_BOUNDED_DICT=0` in each writer process to skip these extra
attempts. Existing files use the encoding selected when they were written.

`data_storage_version` selects the format of newly written data files. For an
existing V2 dataset, an operation can select `"2.0"`, `"2.1"`, `"2.2"`, or `"2.3"`
without rewriting the other files. The dataset's `data_storage_version` property
is the default for writes that omit a target, not a summary of its existing
files. Create and overwrite establish this default; append, update, merge-insert,
and compaction do not change it. V1 and V2 cannot be mixed.

```python
import lance
import pyarrow as pa

data = pa.table({"id": [1, 2], "value": [10, 20]})
ds = lance.write_dataset(data, "./versions.lance", data_storage_version="2.1")
ds.update({"value": "value + 1"}, data_storage_version="2.2")
assert ds.data_storage_version == "2.1"

ds.merge_insert("id").when_not_matched_insert_all().data_storage_version("2.2").execute(
    pa.table({"id": [3], "value": [30]})
)
ds.optimize.compact_files(data_storage_version="2.2")
```

The `"stable"` and `"next"` selectors resolve according to the engine release.
Use exact versions when the output identity must be independent of that release.
V2.3 is currently unstable: files written by one unstable revision may not be
readable by a later revision. Use it only for experimentation.
Compaction plans fix the target before distributing tasks, including when the
target comes from the dataset default. The target survives Python pickle and
Java serialization; workers do not reinterpret it using their own release defaults.

Java update, merge-insert, and compaction options use
`withDataStorageVersion(DataStorageVersion.V2_2)`. The shared `DataStorageVersion`
enum also provides `STABLE` and `NEXT` selectors.

Compaction can convert selected fragments to another supported V2 version.
Binary copy requires every selected file to match the output version, as well
as the usual eligibility checks. In particular, overlays need reencoding to
preserve updated values. `try_binary_copy` falls back to reencoding when inputs
are ineligible; `force_binary_copy` rejects them. A version mismatch error includes
the target version, actual version, and file path. A persistent compaction target
can be set through `lance.compaction.data_storage_version` in the table config;
an explicit operation target takes precedence.

### Upgrading clients before mixed-version writes

Before writing files that differ from the dataset default, upgrade every reader
and writer to a mixed-version-aware release. Drain, restart, or fence writers
that opened the dataset using an older release. The commit automatically sets
the paired mixed-version reader/writer feature flags when needed; there is no
separate activation API. These flags remain set even if compaction later makes
the files homogeneous again.

Older clients that do not recognize the flags reject the resulting snapshots.
The flags cannot retroactively fence an older writer that already read a prior
manifest. Historical homogeneous datasets remain readable by clients that
support their file versions; see [table versioning](../format/table/versioning.md)
for the feature flag contract.

## Checked indexed BM25 candidates

`LanceDataset.checked_indexed_bm25` imports opaque global statistics into an
immutable, process-local context. It supports exact, unboosted row-level
`MatchQuery` over a top-level UTF8 field in current-format qualified indices.
Phrase, fuzzy, prefix, compound and list-element queries are unsupported.
Only committed index segments contribute; unindexed rows are not searched.

The caller must retain the original query, pinned URI/version, immutable snapshot
identity, index name and statistics bytes together. V1 checks structure, supported
profile and corpus metadata; it does **not** authenticate producer query, analyzer,
immutable snapshot provenance or numerical statistics. Matching the supplied
snapshot identity verifies the worker's pinned handle, not the payload's origin.
Historical snapshots without immutable identity are rejected. Treat statistics as
opaque bytes, not a stable public protobuf contract.

The following small example uses application-assigned workers sequentially.
Assignments, trusted transport, accepted attempts and completion remain the
external engine's responsibility. Statistics export requires coordinator access
to the complete named committed index corpus; this is not distributed statistics
aggregation or a built-in scheduler.

```python
import tempfile

import lance
import pyarrow as pa
from lance.query import MatchQuery

with tempfile.TemporaryDirectory() as uri:
    ds = lance.write_dataset(
        pa.table({"text": ["apple banana", "banana", "apple"]}),
        uri,
        enable_stable_row_ids=True,
    )
    ds.create_scalar_index("text", "INVERTED", name="text_idx")
    pinned = lance.dataset(uri, version=ds.version)
    query_spec = {"query": "banana", "column": "text"}
    query = MatchQuery(**query_spec)
    identity = pinned.snapshot_identity
    if identity is None:
        raise ValueError("immutable snapshot identity required")
    payload = pinned.fts_global_statistics(query, index_name="text_idx")
    trusted_request = dict(
        uri=uri, version=pinned.version, identity=identity,
        index="text_idx", query=query_spec, statistics=payload,
    )
    checked = pinned.checked_indexed_bm25(
        query, index_name="text_idx", statistics=payload,
        expected_snapshot_identity=identity,
    )
    order = checked.segment_order  # Native corpus order, never UUID sorting.
    assignments = [order[::2], order[1::2]]
    assigned = [u for group in assignments for u in group]
    if len(assigned) != len(set(assigned)) or set(assigned) != set(order):
        raise ValueError("incomplete or duplicate assignment")

    batches = []
    for group in assignments:
        # In another process, send trusted_request and group, not the context.
        worker = lance.dataset(trusted_request["uri"], version=trusted_request["version"])
        context = worker.checked_indexed_bm25(
            MatchQuery(**trusted_request["query"]),
            index_name=trusted_request["index"],
            statistics=trusted_request["statistics"],
            expected_snapshot_identity=trusted_request["identity"],
        )
        # Uncapped is the reference profile. See finite-prefix conditions below.
        batch = context.search_indexed_segments(group, segment_limit=None)
        meta = batch.schema.metadata
        assert meta[b"lance.fts.snapshot_identity"].decode() == identity
        assert meta[b"lance.fts.dataset_version"].decode() == str(pinned.version)
        assert meta[b"lance.fts.index_name"] == b"text_idx"
        assert meta[b"lance.fts.column"] == b"text"
        assert meta[b"lance.fts.contract"] == b"checked-indexed-match-v1"
        assert all(r["segment_uuid"] in group for r in batch.to_pylist())
        assert all(order[r["segment_ordinal"]] == r["segment_uuid"]
                   for r in batch.to_pylist())
        batches.append(batch)

    # Row expansion is only for this small explanatory example.
    rows = [r for batch in batches for r in batch.to_pylist()]
    policies = {b.schema.metadata[b"lance.fts.rank_policy"] for b in batches}
    if policies == {b"score_rowaddr"}:
        addresses = pinned.get_row_addresses([r["row_id"] for r in rows])
        if addresses.null_count:
            raise ValueError("candidate snapshot/identity inconsistency")
        for row, address in zip(rows, addresses.to_pylist()):
            row["address"] = address
        rows.sort(key=lambda r: (-r["score"], r["address"],
                                 r["segment_ordinal"], r["segment_rank"]))
    elif policies == {b"segment_ordinal_rank"}:
        rows.sort(key=lambda r: (-r["score"], r["segment_ordinal"], r["segment_rank"]))
    else:
        raise ValueError("incompatible ranking policies")
    winners = rows[:2]
    ids = pa.array([r["row_id"] for r in winners], type=pa.uint64())
    materialized = pinned.take_row_ids(
        ids, columns=["_rowid", "text"], missing_row_policy="error",
    )
    assert materialized["_rowid"].to_pylist() == ids.to_pylist()
    result = materialized.append_column(
        "score", pa.array([r["score"] for r in winners], type=pa.float32()),
    )
```

The returned `RecordBatch` has five non-null fields: `row_id: uint64`,
`score: float32`, `segment_uuid: utf8`, `segment_ordinal: uint64` and
`segment_rank: uint64`. Batches concatenate native per-segment results in corpus
ordinal/rank order, including for noncontiguous assignments. Empty assignments
and zero limits return the same typed schema. Duplicate, malformed or foreign
UUIDs are rejected before any selected segment search, even with a zero limit.

Schema metadata uses the `lance.fts.` prefix: `contract`, `snapshot_identity`,
`dataset_version`, `index_name`, `column`, `row_id_mode` (`stable` or `physical`),
`coordinate_domain=row_id`, `score_domain=bm25`, `granularity=row`, `rank_policy`
and `segment_limit` (`null` or decimal). These describe interchange semantics,
not authentication. Full corpus UUID order stays on the context. Native scores
and deletion visibility are preserved. Metadata validation may inspect broader
corpus metadata; only assigned segment postings are searched.

`segment_limit=None` retrieves all matches per segment; zero validates assignments
and returns empty. A positive integer applies independently to **each segment**,
with no worker-wide truncation. For `m` assigned segments the result may contain
up to `m * segment_limit` candidates. Finite per-segment prefixes require runtime
qualification for the native index layout. Global top-k parity additionally
requires identical trusted query/global statistics and pinned snapshot, complete
unique assignment, `segment_limit >= k`, the compatible native comparator, no
post-selection filtering and no global DISTINCT. Do not divide k among workers.
Stable datasets require physical addresses for ties; sorting logical IDs changes
the native policy. Native cutoff completion may internally retrieve more rows.

The engine must accept every assigned contributor exactly once, including empty
results, reject duplicate attempts and preserve native occurrences rather than
silently deduplicating row IDs. There is no unindexed-tail completion or residual
execution here. Existing `take_row_ids` preserves requested order and duplicates;
strict missing-row handling protects score/row alignment. `get_row_addresses`
and `take_row_addrs` remain available for address-based consumers.

Contexts cannot be pickled or retargeted by later Dataset checkout. Workers
reconstruct them from trusted bytes/context. Arrow results own their buffers and
outlive the context. The default 64 MiB import budget limits encoded bytes and
native reconstruction checks, not total heap, candidate batches or tie replay.
## Assigned scalar index evaluation

External engines can evaluate a SQL predicate over explicitly assigned segments
of one logical scalar index without executing a complete scan. The supported
families are B-tree, Bitmap, LabelList, ZoneMap, BloomFilter, NGram, Fm, and
RTree. B-tree, Bitmap, and LabelList require a complete exact native index plan;
ZoneMap, BloomFilter, and NGram return conservative pruning bounds (and exact
standalone `IS NULL`, plus ZoneMap `IS NOT NULL`, when a null bitmap is stored,
and exact-empty for absent NGram trigrams). Fm supports exact positive
`contains` for nonempty patterns without NUL or ASCII space and conservative
candidates for space-containing patterns. RTree supports positive spatial
relations as bounding-box candidates requiring residual evaluation and exact
standalone `geometry IS NULL`. Segment assignment
and output fragment scope are
separate: disjoint UUID lists do not establish disjoint row ownership, and every
contributor to an evaluated fragment may be required.

RTree supports the positive relations `ST_Intersects`, `ST_Contains`, `ST_Within`,
`ST_Touches`, `ST_Crosses`, `ST_Overlaps`, `ST_Covers` and `ST_CoveredBy` through
bounding-box intersection candidates. All spatial bounds are conservative
`AtMost`, even when empty: geometric residual evaluation is required. Standalone
`geometry IS NULL` can be exact with complete evaluated coverage. Non-NULL empty
geometries are not NULL matches. Spatial negation, `IS NOT NULL`, distance and
KNN are not supported by this checked index path.

```python
import struct
import tempfile
import lance
import pyarrow as pa

with tempfile.TemporaryDirectory() as uri:
    # Plain WKB: a diagonal line, a point, and SQL NULL.
    ds = lance.write_dataset(pa.table({
        "id": [0, 1, 2],
        "geometry": pa.array([
            struct.pack("<BII4d", 1, 2, 2, 0.0, 0.0, 2.0, 2.0),
            struct.pack("<BIdd", 1, 1, 5.0, 5.0),
            None,
        ], type=pa.binary()),
    }), uri, max_rows_per_file=2, enable_stable_row_ids=True)
    ds.create_scalar_index("geometry", "RTREE", name="geometry_idx")
    identity = ds.snapshot_identity
    assert identity is not None
    description = next(d for d in ds.describe_indices() if d.name == "geometry_idx")
    request = dict(
        index_name="geometry_idx", expected_snapshot_identity=identity,
        scope_fragments=ds.fragment_ids(),
        assigned_segments=[s.uuid for s in description.segments],
    )
    nulls = ds.evaluate_assigned_scalar_filter("geometry IS NULL", **request)
    assert nulls.bounds_are_exact and not nulls.requires_residual
    ids = []
    for addresses in nulls.iter_row_addresses():
        ids.extend(ds.take_row_addrs(addresses, columns=["id"])["id"].to_pylist())
    assert ids == [2]

    sql = "ST_Intersects(geometry, ST_GeomFromText('POINT (0 2)'))"
    candidates = ds.evaluate_assigned_scalar_filter(sql, **request)
    assert candidates.evaluated_fragments == candidates.scope_fragments
    assert not candidates.bounds_are_exact and candidates.requires_residual
    bounds = candidates.to_arrow()  # Compact TwoMask control records.
    # The diagonal's bbox intersects the point; the diagonal itself does not.
    # An external consumer must evaluate the original geometry predicate.
```

`iter_row_addresses` refuses conservative results; Python currently has no
general upper-bound candidate iterator. Keep the original predicate and pinned
snapshot with the masks for a compatible native consumer or residual reads.
RTree retains existing planar XY semantics, without CRS reprojection or geographic
distance guarantees. Native version-aware loading accepts supported v0 and v1
segments and finalizes physical addresses, including authentic historical stable
logical IDs; incompatible mixed domains are rejected. Historical Python handles
without an immutable snapshot identity remain rejected. Address-compatible tagged
fragment reuse remaps candidates and NULL maps; omitted overlapping contributors
prevent complete evaluated coverage. Identity contributors remain usable, while
unsupported history and incompatible stable-ID v0 fragment reuse retain existing
safeguards.

```python
import tempfile
import lance
import pyarrow as pa

with tempfile.TemporaryDirectory() as uri:
    ds = lance.write_dataset(
        pa.table({"id": range(4), "value": [1, 2, None, 3]}), uri,
        max_rows_per_file=2, enable_stable_row_ids=True,
    )
    ds.create_scalar_index("value", "BTREE", name="value_idx")
    pinned = lance.dataset(uri, version=ds.version)
    identity = pinned.snapshot_identity
    assert identity is not None
    description = next(d for d in pinned.describe_indices() if d.name == "value_idx")
    result = pinned.evaluate_assigned_scalar_filter(
        "value >= 2", index_name="value_idx", expected_snapshot_identity=identity,
        scope_fragments=pinned.fragment_ids(),
        assigned_segments=[s.uuid for s in description.segments],
    )
    assert result.bounds_are_exact and not result.requires_residual
    assert result.evaluated_fragments == result.scope_fragments
    bounds = result.to_arrow()
    assert bounds.num_rows == 2  # Control records, not two matching rows.
    for addresses in result.iter_row_addresses(batch_size=1024):
        rows = pinned.take_row_addrs(
            addresses, columns=["id", "value"], missing_row_policy="error"
        )
        assert rows["value"].to_pylist() == [2, 3]
```

Keep the original deterministic SQL, URI, version, immutable snapshot identity,
scope and assignments together. Numeric version alone is not immutable identity.
Snapshots without an immutable identity are rejected. Resolve query-local values
such as `now()` to literals on the coordinator before distributing work; stable
and volatile functions are rejected before constant folding.

Bitmap uses the same API and exact-result contract. For example:

```python
import tempfile
import lance
import pyarrow as pa

with tempfile.TemporaryDirectory() as uri:
    ds = lance.write_dataset(
        pa.table({"id": range(6), "category": [1, 2, None, 1, 3, 2]}),
        uri, max_rows_per_file=2,
    )
    ds.create_scalar_index("category", "BITMAP", name="category_idx")
    pinned = lance.dataset(uri, version=ds.version)
    identity = pinned.snapshot_identity
    assert identity is not None
    description = next(d for d in pinned.describe_indices() if d.name == "category_idx")
    result = pinned.evaluate_assigned_scalar_filter(
        "category IN (1, 2)", index_name="category_idx",
        expected_snapshot_identity=identity,
        scope_fragments=pinned.fragment_ids(),
        assigned_segments=[s.uuid for s in description.segments],
    )
    assert result.bounds_are_exact and not result.requires_residual
    assert result.evaluated_fragments == result.scope_fragments
    ids = []
    for addresses in result.iter_row_addresses(batch_size=2):
        rows = pinned.take_row_addrs(
            addresses, columns=["id"], missing_row_policy="error"
        )
        ids.extend(rows["id"].to_pylist())
    assert ids == [0, 1, 3, 5]
```

Bitmap predicates still need a complete exact native plan over the named index.
Scalar equality, ranges, non-NULL literal `IN`, NULL tests and fully indexable
Boolean combinations reuse the native planner. Unsupported expressions, partial
coverage and omitted contributors require external residual completion; a
missing match in a fully evaluated scope is instead an exact-empty result.
LabelList uses the same API and exact-result contract for supported membership
predicates over compatible segments (format version 1 or newer, which carry
list-null metadata; legacy version 0 segments are rejected):

```python
import tempfile
import lance
import pyarrow as pa

with tempfile.TemporaryDirectory() as uri:
    ds = lance.write_dataset(
        pa.table({
            "id": range(6),
            "labels": [["a", "b"], ["b"], [], None, ["a", None], [None]],
        }),
        uri, max_rows_per_file=2,
    )
    ds.create_scalar_index("labels", "LABEL_LIST", name="labels_idx")
    pinned = lance.dataset(uri, version=ds.version)
    identity = pinned.snapshot_identity
    assert identity is not None
    description = next(d for d in pinned.describe_indices() if d.name == "labels_idx")
    result = pinned.evaluate_assigned_scalar_filter(
        "NOT array_has(labels, 'a')", index_name="labels_idx",
        expected_snapshot_identity=identity,
        scope_fragments=pinned.fragment_ids(),
        assigned_segments=[s.uuid for s in description.segments],
    )
    assert result.bounds_are_exact and not result.requires_residual
    assert result.evaluated_fragments == result.scope_fragments
    ids = []
    for addresses in result.iter_row_addresses(batch_size=2):
        rows = pinned.take_row_addrs(
            addresses, columns=["id"], missing_row_policy="error"
        )
        ids.extend(rows["id"].to_pylist())
    assert ids == [1, 2, 5]
```

Supported LabelList predicates are non-empty, non-NULL literal `array_has`
(including `array_contains`), `array_has_any`, `array_has_all`, and exact
Boolean combinations (`AND`, `OR`, `NOT`) over non-nested `List` or
`LargeList` item types. Whole-list equality, NULL literals, empty query arrays,
and unsupported expressions return conservative unknown bounds requiring
residual evaluation. Partial contributor assignments likewise remain unknown.

ZoneMap, BloomFilter, and NGram use the same API and return pruned `AtMost`
candidate bounds with `evaluated_fragments == scope_fragments` and
`requires_residual == True` when contributor coverage and overlays are valid.
When an index stores a null bitmap, standalone `IS NULL` (and ZoneMap
`IS NOT NULL`) predicates return exact bounds; absent NGram trigrams return
exact-empty; mixed conjuncts with unindexed filters clamp to `AtMost` so
unverified rows are never returned as exact matches; external engines must
recheck the full predicate against the candidate rows to filter out false
positives. Unsupported predicates (such as ranges on BloomFilter, needles
shorter than three characters on NGram, disjunctions with unindexed filters, and
`NOT` over non-exact predicates) return conservative unknown bounds
(`evaluated_fragments` empty). Other conservative scalar families remain
unsupported by this operation.

NGram uses the existing trigram parser for `contains`, supported `regexp_like`
patterns, and `LIKE` patterns with usable literal runs. Postings have no
positions: independent grams and case/ASCII folding can admit false positives,
so candidate rows require the original, case-sensitive predicate recheck.
Empty or shorter-than-three-character needles, unusable regex patterns,
`IS NULL`, equality, and negated approximate predicates remain unknown.
A tokenless needle (for example `---` or non-ASCII text that produces no
indexable grams) cannot prove absence and retains the full candidate scope.
Only a required missing trigram can prove exact-empty; a residual conjunct
still clamps that result to conservative bounds.

Current writers use NGram v1 physical row addresses on stable-row-ID datasets;
non-stable datasets retain the v0 label because row IDs equal addresses.
The existing reader also accepts historical v0 logical-row-ID postings and
converts their masks to physical addresses. This contribution does not extend
legacy readers or qualify historical stable-row-ID v0 fixtures. Shared fragment
reuse validation rejects incompatible logical-row-ID indices on stable-row-ID
datasets, and mixed assigned coordinate domains remain invalid.

Fm uses the same checked API for positive `contains` on text columns, including
one-character and Unicode patterns. A nonempty pattern without NUL or ASCII space
returns exact live matches when contributor coverage is complete. A pattern with
spaces returns conservative candidates: indexing replaces NUL with space, so the
original predicate must be rechecked. Empty/NUL patterns, negation, and unsupported
predicate forms retain unknown bounds. An absent safe pattern can return exact
empty; incomplete assignments cannot use that absence as a proof.

Fm results use physical row addresses even on stable-row-ID datasets. Fm cannot
translate postings through tagged fragment-reuse transitions. Translated segments
are excluded by the existing query planner; insufficient requested coverage stays
unknown, or the call fails if no named query-visible index remains. Untouched
identity segments remain usable within their own fully covered scope.

```python
import tempfile
import lance
import pyarrow as pa

with tempfile.TemporaryDirectory() as uri:
    ds = lance.write_dataset(
        pa.table({"id": [0, 1, 2, 3], "text": ["alpha", "xalpha", None, "a b"]}),
        uri, max_rows_per_file=2,
    )
    ds.create_scalar_index("text", "FM", name="text_idx")
    pinned = lance.dataset(uri, version=ds.version)
    description = next(d for d in pinned.describe_indices() if d.name == "text_idx")
    result = pinned.evaluate_assigned_scalar_filter(
        "contains(text, 'alpha')", index_name="text_idx",
        expected_snapshot_identity=pinned.snapshot_identity,
        scope_fragments=pinned.fragment_ids(),
        assigned_segments=[s.uuid for s in description.segments],
    )
    assert result.bounds_are_exact and not result.requires_residual
    ids = [
        row_id
        for addresses in result.iter_row_addresses()
        for row_id in pinned.take_row_addrs(
            addresses, columns=["id"], missing_row_policy="error"
        )["id"].to_pylist()
    ]
    assert ids == [0, 1]
```

`ScalarIndexEvaluation` retains native lower/upper membership bounds and index
evaluation coverage. Its `Bitmap` scope/coverage properties are independent COW
handles. Exact empty membership with complete coverage means no matches. Unknown
membership with empty evaluation coverage means the scope was not safely
evaluated. Incomplete contributors, partial index coverage or a full predicate
needing residual evaluation can make the entire requested scope unknown. Empty
assignments with a nonempty scope never mean exact-empty.

`to_arrow()` uses the existing tagged TwoMask layout: two control rows with
`mask_domain`, `lower`, `upper`, and `fragments_covered` columns. It preserves
allow/block polarity, compact Full markers and exact-upper omission. Request
metadata uses the `lance.scalar.` prefix for `contract`, `snapshot_identity`,
`dataset_version`, `index_name`, `filter`, `assigned_segments` (JSON UUID array),
and `scope_fragments` (`roaring-hex:` followed by the hex-encoded existing Roaring
payload). Use compatible native readers; this is not producer authentication or
an arbitrary cross-release wire-compatibility guarantee. Arrow IPC retains the
owned bounds and metadata after the producing handle is destroyed.

The exact address iterator is available only with exact bounds and complete
evaluation coverage. It yields ascending, non-null UInt64 arrays bounded by the
requested batch size and the pinned fragments' physical row counts. It does not
materialize data or expand an entire unknown universe. Even when stable row IDs
are enabled, these are **physical `_rowaddr`**, not logical `_rowid`. Materialize
against the same immutable snapshot with `take_row_addrs`; do not pass them to
`take_row_ids`, `get_row_addresses`, or the Scanner's logical row-ID mask path.

The caller owns fragment/output ownership, contributor-complete assignments,
accepted attempts, global composition and residual completion. For an unknown
B-tree or Bitmap result, apply the full original predicate to the unresolved scope
using existing fragment reads, without rediscovering unassigned index payloads:

```python
# Given a pinned dataset and a result requiring residual evaluation:
if result.requires_residual:
    for fragment in pinned.get_fragments():
        if fragment.fragment_id in result.scope_fragments:
            for batch in fragment.to_batches(
                columns=["id", "value"], filter="value >= 2",
                use_scalar_index=False, with_row_address=True,
            ):
                # The external engine accepts and combines each owned scope once.
                assert batch["_rowaddr"].null_count == 0
```

Evaluation coverage is not a distributed task completion ledger. Do not compute
SQL `NOT` by complementing post-WHERE TRUE rows: NULL information has already
been removed. Keep full predicate semantics in Lance. Metadata discovery can
inspect unassigned segments; assigned execution is not a universal zero-metadata-
I/O promise. No scheduling, task serialization or generic residual executor is
provided by this index API.
