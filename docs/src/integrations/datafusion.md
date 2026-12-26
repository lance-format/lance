# Apache DataFusion Integration

Lance datasets can be queried with [Apache Datafusion](https://datafusion.apache.org/), 
an extensible query engine written in Rust that uses Apache Arrow as its in-memory format. 
This means you can write complex SQL queries to analyze your data in Lance.

The integration allows users to pass down column selections and basic filters to Lance, 
reducing the amount of scanned data when executing your query. 
Additionally, the integration allows streaming data from Lance datasets,
which allows users to do aggregation larger-than-memory.

## Vector search on a dataset

Use `vector_search` in a `Dataset.sql` query to find the nearest rows in the
selected dataset version. For a two-dimensional `embedding` column, this
query finds up to ten neighbors among rows with a positive `id`.

```sql
SELECT id, _distance
FROM vector_search(
    'dataset',
    '{"column":"embedding","q":[0.1,0.2]}',
    '{"limit":10,"filter":"id > 0"}'
)
ORDER BY _distance, id
```

The three arguments are string literals. The first is the table name
(`dataset` by default). The second names a fixed-size list column and
supplies a query vector of the same dimension. The third requires a positive
`limit` and accepts an optional SQL `filter` and `"with_row_id":true` to
include `_rowid`. Lance uses the same index selection and distance metric as
its nearest-neighbor scanner. Smaller distances indicate closer matches.

The `filter` restricts candidates before the search. Moving `id > 0` to
an outer `WHERE` instead would discard nonmatching rows from the ten hits
without looking for replacements. Use `ORDER BY` to specify the output order.

## Hybrid search on a dataset

Rust, Python and Java callers can run the following SQL through `Dataset.sql`.
The two searches use the selected dataset version and fuse their candidates,
by default with reciprocal rank fusion. The four arguments are string
literals. The first names the dataset registered by the SQL builder, which
defaults to `dataset`.

```sql
SELECT id, _relevance_score
FROM hybrid(
    'dataset',
    '{"column":"embedding","q":[0.1,0.2]}',
    '{"match":{"column":"text","terms":"lakehouse"}}',
    '{"vector_candidates":100,"fts_candidates":100,"limit":10}'
)
ORDER BY _relevance_score DESC, id
```

The options object's `fusion` selects how the candidate sets combine. The
default `"rrf"` sums `1 / (rrf_k + rank)` over each row's appearances, with
`rrf_k` defaulting to 60. `"weighted"` instead min-max normalizes the finite
candidate distances and full-text scores within each branch so the best
candidate maps to 1 and the worst to 0; smaller distances and larger full-text
scores are better. If all finite values in a branch are equal, each finite
candidate maps to 0.5. Null and non-finite values contribute nothing. The
normalized vector and full-text values are weighted by `alpha` and `1 - alpha`
(default 0.5). Each row's relevance is the sum of these weighted values over
the branches in which it appears, so larger `alpha` values favor vector
similarity. An `alpha` of 0 or 1 does not drop a branch: rows found only by the
zero-weighted branch still appear with a relevance of 0 and can fill the
remaining `limit` slots, ordered by row ID among other rows scored 0:

```sql
SELECT id, _relevance_score
FROM hybrid(
    'dataset',
    '{"column":"embedding","q":[0.1,0.2]}',
    '{"match":{"column":"text","terms":"lakehouse"}}',
    '{"vector_candidates":100,"fts_candidates":100,"limit":10,"fusion":"weighted","alpha":0.7}'
)
ORDER BY _relevance_score DESC, id
```

Use the options object's `filter` to restrict both candidate searches. This
filter sees Blob descriptors, so it can use fields such as `payload['size']`.
An outer `WHERE` filters the fused winners. The SQL builder's Blob and batch
settings apply when reading winner payloads.

## Rust

Lance includes a DataFusion table provider `lance::datafusion::LanceTableProvider`.
Users can register a Lance dataset as a table in DataFusion and run SQL with it:

### Simple SQL

```rust
use datafusion::prelude::SessionContext;
use lance::datafusion::LanceTableProvider;

let ctx = SessionContext::new();

ctx.register_table("dataset",
    Arc::new(LanceTableProvider::new(
    Arc::new(dataset.clone()),
    /* with_row_id */ false,
    /* with_row_addr */ false,
    )))?;

let df = ctx.sql("SELECT * FROM dataset LIMIT 10").await?;
let result = df.collect().await?;
```

### Join 2 Tables

```rust
use datafusion::prelude::SessionContext;
use lance::datafusion::LanceTableProvider;

let ctx = SessionContext::new();

ctx.register_table("orders",
    Arc::new(LanceTableProvider::new(
    Arc::new(orders_dataset.clone()),
    /* with_row_id */ false,
    /* with_row_addr */ false,
    )))?;

ctx.register_table("customers",
    Arc::new(LanceTableProvider::new(
    Arc::new(customers_dataset.clone()),
    /* with_row_id */ false,
    /* with_row_addr */ false,
    )))?;

let df = ctx.sql("
    SELECT o.order_id, o.amount, c.customer_name 
    FROM orders o 
    JOIN customers c ON o.customer_id = c.customer_id
    LIMIT 10
").await?;

let result = df.collect().await?;
```

### Register UDF
Lance provides some built-in UDFs, which users can manually register and use in queries.
The following example demonstrates how to register and use ```contains_tokens```.

```rust
use datafusion::prelude::SessionContext;
use lance::datafusion::LanceTableProvider;
use lance_datafusion::udf::register_functions;

let ctx = SessionContext::new();

// Register built-in UDFs
register_functions(&ctx);

ctx.register_table("dataset",
    Arc::new(LanceTableProvider::new(
    Arc::new(dataset.clone()),
    /* with_row_id */ false,
    /* with_row_addr */ false,
    )))?;

let df = ctx.sql("SELECT * FROM dataset WHERE contains_tokens(text, 'cat')").await?;
let result = df.collect().await?;
```

### JSON Functions

Lance provides comprehensive JSON support through a set of built-in UDFs that are automatically registered when you use `register_functions()`. These functions enable you to query and filter JSON data efficiently.

For a complete guide to JSON functions including:
- `json_extract` - Extract values using JSONPath
- `json_extract_string`, `json_extract_int`, `json_extract_float`, `json_extract_bool` - Typed value extraction using JSONPath
- `json_get`, `json_get_string`, `json_get_int`, `json_get_float`, `json_get_bool` - Type-safe value extraction
- `json_exists` - Check if a path exists
- `json_array_contains`, `json_array_length` - Array operations

See the [JSON Support Guide](../guide/json.md) for detailed documentation and examples.

**Example: Querying JSON in SQL**
```rust
// After registering functions as shown above
let df = ctx.sql("
    SELECT * FROM dataset 
    WHERE json_get_string(metadata, 'category') = 'electronics'
    AND json_array_contains(metadata, '$.tags', 'featured')
").await?;
```

## Python

In Python, this integration is done via [Datafusion FFI](https://docs.rs/datafusion-ffi/latest/datafusion_ffi/).
An FFI table provider `FFILanceTableProvider` is included in `pylance`.
For example, if I want to query `my_lance_dataset`:

```python
from datafusion import SessionContext # pip install datafusion
from lance import FFILanceTableProvider

ctx = SessionContext()

table1 = FFILanceTableProvider(
    my_lance_dataset, with_row_id=True, with_row_addr=True
)
ctx.register_table("table1", table1)
ctx.table("table1")
ctx.sql("SELECT * FROM table1 LIMIT 10")
```
