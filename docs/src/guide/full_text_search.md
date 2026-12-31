---
title: Full-Text Search
description: Build inverted indexes and run BM25-ranked keyword, phrase, fuzzy, and multi-column text searches.
---

# Full-Text Search

Lance full-text search uses an inverted index and BM25 relevance scoring. It supports token matching, boolean queries, exact phrases, fuzzy matching, and searches across multiple text columns.

For ordinary substring filters, use an [N-gram or FM scalar index](scalar_indexing.md#choose-an-index-type). Those indexes accelerate `contains(...)` filters but do not provide BM25 ranking.

This guide covers the Python (`pylance`), Rust (`lance`), and Java (`org.lance:lance-core`) SDKs.

## Create a Full-Text Index

Create an `INVERTED` index on a text column:

=== "Python"

    ```python
    import lance
    import pyarrow as pa

    uri = "full_text_search.lance"
    table = pa.table(
        {
            "id": [1, 2, 3],
            "title": ["Lance guide", "Cooking ramen", "Evening train"],
            "body": [
                "A columnar format for multimodal data",
                "Simmer the ramen broth for three hours",
                "The train leaves for Boston in the evening",
            ],
            "category": ["docs", "food", "travel"],
        }
    )
    dataset = lance.write_dataset(table, uri)
    dataset.create_scalar_index("body", "INVERTED")
    ```

=== "Rust"

    ```rust
    use lance::index::DatasetIndexExt;
    use lance::Dataset;
    use lance_index::scalar::InvertedIndexParams;
    use lance_index::IndexType;

    let mut dataset = Dataset::open("full_text_search.lance").await?;
    dataset
        .create_index(
            &["body"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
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
    import org.lance.index.scalar.InvertedIndexParams;
    import java.util.Collections;

    dataset.createIndex(
        IndexOptions.builder(
                Collections.singletonList("body"),
                IndexType.INVERTED,
                IndexParams.builder()
                    .setScalarIndexParams(InvertedIndexParams.builder().build())
                    .build())
            .replace(true)
            .build());
    ```

The default index name is `<column>_idx`. Use a custom `name=...` when a column needs more than one index, such as both an inverted index and an N-gram index.

Use `with_position=True` when phrase queries are required. Positions increase index size but do not affect non-phrase query performance:

=== "Python"

    ```python
    dataset.create_scalar_index("body", "INVERTED", with_position=True)
    ```

=== "Rust"

    ```rust
    dataset
        .create_index(
            &["body"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default().with_position(true),
            true,
        )
        .await?;
    ```

=== "Java"

    ```java
    dataset.createIndex(
        IndexOptions.builder(
                Collections.singletonList("body"),
                IndexType.INVERTED,
                IndexParams.builder()
                    .setScalarIndexParams(
                        InvertedIndexParams.builder().withPosition(true).build())
                    .build())
            .replace(true)
            .build());
    ```

Common analyzer options include:

- `base_tokenizer`: controls tokenization, such as `simple`, `whitespace`, `raw`, `icu`, or language-specific tokenizers.
- `lower_case`, `stem`, `remove_stop_words`, `ascii_folding`: control case normalization, stemming, stop-word removal, and accent folding.
- `language`: selects the language for stemming and default stop words.
- `max_token_length`: an exclusive UTF-8 byte limit; tokens whose encoded length is at least the limit are removed.
- `analyzer="code"`: enables the code-analysis profile and its identifier/operator options. Older writers can remove a code index, so [upgrade every writer](migration.md#upgrade-writers-before-using-newer-indices) first.

See [Tokenizers](tokenizer.md) for language models, code analysis, and token inspection with `lance.tokenize`.

### Return identifiers from the index

Use `covering_columns` when a row-level search regularly returns a few fields
such as an external ID. The index stores those values alongside the postings.
A search that needs only covered fields, the score, and optionally the row ID
can skip fetching the winning rows from the data files.

```python
from lance.query import MatchQuery

dataset.create_scalar_index("body", "FTS", covering_columns=["id", "category"])
hits = dataset.to_table(
    full_text_query=MatchQuery("format", "body"),
    columns=["id", "_score"],
    limit=10,
)
```

Choose top-level scalar fields, including strings, integers, and binary IDs.
Each field adds storage and build work. Queries load values for the fields they
request. Small fields can stay in the session's index cache. A field that
exceeds the available cache budget can still serve individual hits from the
index when its pages support bounded point reads. Other page encodings,
additional projected columns, postfilters, and rows outside index coverage
can require reads from the table.

With a finite DataFusion query memory pool, Lance can use a covered field
only if the session's metadata cache already contains a verified binding for
that field ID, the index's source snapshot, and the current table manifest.
If a read-only session starts without that binding and always uses a finite
pool, even a query projecting a single covered ID uses `Take` to fetch it
from the table. Repeated queries still read the table, including after
`prewarm_index` or with a larger index cache.

Enabling `covering_columns` activates independent covering metadata for the
dataset snapshot. Lance v14.0.3 and earlier releases that lack this feature
cannot open that snapshot, even for an ordinary table scan. Before enabling
it, upgrade every reader and writer that needs to open the new version.
Earlier snapshots retain their original feature flags.

On datasets with stable row IDs, a newly built FTS index stores physical row
addresses (index version 4). Lance v15 can open a covered dataset version and
answer searches by scanning the table. Current readers rank and fetch hits by
physical row address and return stable row IDs when the query projects `_rowid`.

## Run Keyword Searches

Results are ranked by BM25, with higher `_score` values indicating stronger matches. In Python and Rust, passing a query string searches all indexed text columns:

=== "Python"

    ```python
    result = dataset.to_table(full_text_query="train Boston")
    ```

=== "Rust"

    ```rust
    use arrow_array::RecordBatch;
    use futures::TryStreamExt;
    use lance_index::scalar::FullTextSearchQuery;

    let batches: Vec<RecordBatch> = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new("train Boston".to_string()))?
        .try_into_stream()
        .await?
        .try_collect()
        .await?;
    ```

A string query uses the dataset's searchable text configuration. To select a column and control matching explicitly, use `MatchQuery`:

=== "Python"

    ```python
    from lance.query import FullTextOperator, MatchQuery

    # Both terms must be present
    query = MatchQuery("train Boston", "body", operator=FullTextOperator.AND)
    result = dataset.to_table(full_text_query=query)

    # Either term may be present
    query = MatchQuery("ramen broth", "body", operator=FullTextOperator.OR)
    result = dataset.to_table(full_text_query=query)
    ```

=== "Rust"

    ```rust
    use lance_index::scalar::inverted::query::{MatchQuery, Operator};

    // Both terms must be present
    let query = MatchQuery::new("train Boston".to_string())
        .with_column(Some("body".to_string()))
        .with_operator(Operator::And);
    let batches: Vec<RecordBatch> = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new_query(query.into()))?
        .try_into_stream()
        .await?
        .try_collect()
        .await?;
    ```

=== "Java"

    ```java
    import org.apache.arrow.vector.ipc.ArrowReader;
    import org.lance.ipc.FullTextQuery;
    import org.lance.ipc.LanceScanner;
    import org.lance.ipc.ScanOptions;
    import java.util.Optional;

    // Both terms must be present
    ScanOptions options =
        new ScanOptions.Builder()
            .fullTextQuery(
                FullTextQuery.match(
                    "train Boston",
                    "body",
                    1.0f,
                    Optional.empty(),
                    50,
                    FullTextQuery.Operator.AND,
                    0))
            .build();
    try (LanceScanner scanner = dataset.newScan(options);
        ArrowReader reader = scanner.scanBatches()) {
      while (reader.loadNextBatch()) {
        // process reader.getVectorSchemaRoot()
      }
    }
    ```

Combine metadata filtering in the same scan:

=== "Python"

    ```python
    result = dataset.to_table(
        full_text_query=MatchQuery("train", "body"),
        filter="category = 'travel'",
    )
    ```

=== "Rust"

    ```rust
    let query = MatchQuery::new("train".to_string()).with_column(Some("body".to_string()));
    let batches: Vec<RecordBatch> = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new_query(query.into()))?
        .filter("category = 'travel'")?
        .try_into_stream()
        .await?
        .try_collect()
        .await?;
    ```

=== "Java"

    ```java
    ScanOptions options =
        new ScanOptions.Builder()
            .fullTextQuery(FullTextQuery.match("train", "body"))
            .filter("category = 'travel'")
            .build();
    try (LanceScanner scanner = dataset.newScan(options);
        ArrowReader reader = scanner.scanBatches()) {
      while (reader.loadNextBatch()) {
        // process reader.getVectorSchemaRoot()
      }
    }
    ```

## Select a Named Index

A column can have several FTS indices with different analyzers or fragment coverage. Pin a logical index by name to choose which configuration the query uses. The name is a scan option shared by every query clause:

=== "Python"

    ```python
    # The selected index supplies the field for a string query.
    result = dataset.to_table(
        full_text_query={"query": "train Boston", "index_name": "body_idx"}
    )

    # Typed queries use the same dictionary option.
    result = dataset.to_table(
        full_text_query={
            "query": MatchQuery("train Boston", "body"),
            "index_name": "body_idx",
        }
    )
    ```

=== "Rust"

    ```rust
    let mut scanner = dataset.scan();
    scanner.full_text_search(FullTextSearchQuery::new("train Boston".to_string()))?;
    scanner.with_fts_index_name("body_idx")?;
    let batches: Vec<RecordBatch> = scanner
        .try_into_stream()
        .await?
        .try_collect()
        .await?;
    ```

=== "Java"

    ```java
    import org.lance.ipc.FtsGlobalStatistics;
    import org.lance.ipc.FtsQueryOptions;

    FullTextQuery query = FullTextQuery.match("train Boston", "body");
    FtsQueryOptions ftsOptions = FtsQueryOptions.builder().indexName("body_idx").build();
    ScanOptions options = new ScanOptions.Builder().fullTextQuery(query, ftsOptions).build();
    try (LanceScanner scanner = dataset.newScan(options);
        ArrowReader reader = scanner.scanBatches()) {
      while (reader.loadNextBatch()) {
        // process reader.getVectorSchemaRoot()
      }
    }

    // Collect statistics for all committed segments of the same logical index.
    FtsGlobalStatistics statistics = dataset.getFtsGlobalStatistics(query, ftsOptions);
    ```

    Calling `fullTextQuery(query)` clears a previous name on the builder. Copying `ScanOptions` preserves the name. The same options work with `AsyncScanner`.

=== "SQL"

    When `FtsQueryUDTF` is registered as `fts` and the dataset is registered with it as `articles`, pass the name in the options JSON:

    ```sql
    SELECT * FROM fts(
        'articles',
        '{"match": {"column": "body", "terms": "train Boston"}}',
        '{"index_name": "body_idx"}'
    );
    ```

    `HybridQueryUDTF` accepts the same `index_name` option for its FTS branch.

All clauses must resolve to the selected index's single canonical field. Omitted fields and document granularity are inferred from the index; explicit values must agree. Empty names, missing indices, non-FTS indices, incompatible fields or granularity, and phrase queries without indexed positions or `allow_text_fallback` fail with an error. Explicit FTS segment UUIDs must also belong to the selected logical index.

An index with empty or partial fragment coverage is valid. Ordinary FTS retrieval scans unindexed rows with the selected index's analyzer; `fast_search` skips that fallback. Existing behavior for combined searches is preserved: FTS reranking of vector candidates evaluates their text directly, including candidates outside the selected FTS index's coverage.

Without a name, Lance preserves its existing selection: the first compatible index in the dataset snapshot's metadata order, including indices with empty coverage. There is no preference for newer indices or greater coverage. Named selection applies to ordinary `Dataset` queries; MemWAL queries do not support this option.

### Search MemWAL tables from Java

For a table with an unenforced primary key, MemWAL initialized, a maintained
inverted index on `name`, a live writer, and a matching input reader, flush
before opening a separate reader (in the same or another process):

```java
writer.put(inputReader);
writer.flush();
try (Dataset reader = Dataset.open().allocator(allocator).uri(path).build();
    LsmScanner scan = LsmScanner.latest(reader);
    ArrowReader hits =
        scan.fullTextSearch(FullTextQuery.match("ocean", "name")).scanBatches()) {
  while (hits.loadNextBatch()) {
    consume(hits.getVectorSchemaRoot());
  }
}
```

Here `consume` stands for application code. To reuse discovered snapshots
across multiple scans or planners on the same dataset version, call
`LsmScanner.fromSnapshots(reader, ShardSnapshot.discover(reader))`.

### Export global BM25 statistics

Unlike ordinary FTS retrieval, global BM25 statistics in Python and Java cover
only the committed segments of the selected index, not unindexed rows. In
Python, use a typed query and pass the logical index name explicitly:

```python
from lance.query import MatchQuery

query = MatchQuery("train Boston", "body")
exported = {
    "query": query,
    "version": dataset.version,
    "snapshot_identity": dataset.snapshot_identity,
    "payload": dataset.fts_global_statistics(query, index_name="body_idx"),
}
```

The payload is opaque bytes. Keep it associated with the original query,
dataset version, and snapshot identity when passing it between processes.
Exporting statistics does not run a distributed search.

### Reconstruct indexed searches across processes

Pin the same snapshot on the coordinator and executors. With stable row IDs,
the first row of a second fragment might have logical ID `4` and physical
address `4294967296` (fragment `1`, offset `0`). Treating one as the other
can silently discard a match.

When rebuilding a Rust FTS plan, preserve the scalar mask's `mask_domain` tag
and the identity column names of filtered batches. Pass dataset row IDs to
`with_external_mask` and `with_overlay_block`. Indexed search nodes return
scores with physical `_rowaddr` values. Leave those addresses intact so the
scanner can derive `_rowid` on request. See the
[FTS execution contract](https://github.com/lance-format/lance/blob/main/rust/lance/src/io/exec/fts.rs)
for per-input rules and rolling upgrades.

## Phrase Queries

Phrase queries require an index built with `with_position=True`:

=== "Python"

    ```python
    from lance.query import PhraseQuery

    result = dataset.to_table(full_text_query=PhraseQuery("ramen broth", "body"))
    ```

=== "Rust"

    ```rust
    use lance_index::scalar::inverted::query::PhraseQuery;

    let phrase = PhraseQuery::new("ramen broth".to_string())
        .with_column(Some("body".to_string()));
    let batches: Vec<RecordBatch> = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new_query(phrase.into()))?
        .try_into_stream()
        .await?
        .try_collect()
        .await?;
    ```

=== "Java"

    ```java
    ScanOptions options =
        new ScanOptions.Builder()
            .fullTextQuery(FullTextQuery.phrase("ramen broth", "body"))
            .build();
    try (LanceScanner scanner = dataset.newScan(options);
        ArrowReader reader = scanner.scanBatches()) {
      while (reader.loadNextBatch()) {
        // process reader.getVectorSchemaRoot()
      }
    }
    ```

For an occasional phrase query on an index without positions, set `allow_text_fallback=True` on the `PhraseQuery` (`with_allow_text_fallback(true)` in Rust, the `allowTextFallback` argument of `FullTextQuery.phrase` in Java). Lance then confirms the phrase on the text of each candidate row, which finds the same matches but is much slower. A phrase query inside a Boolean or Boost query always requires positions, and so do list-element documents and the ngram and JSON tokenizers.

Stop words affect phrase positions. If phrases must contain stop words, build the index with `remove_stop_words=False`; otherwise those words are absent from the indexed positions and the exact phrase may not match.

## Boolean and Fuzzy Queries

Use `BooleanQuery` and `Occur` when some clauses are required and others are forbidden:

=== "Python"

    ```python
    from lance.query import BooleanQuery, MatchQuery, Occur

    query = BooleanQuery(
        [
            (Occur.MUST, MatchQuery("train", "body")),
            (Occur.MUST_NOT, MatchQuery("Boston", "body")),
        ]
    )
    result = dataset.to_table(full_text_query=query)
    ```

=== "Rust"

    ```rust
    use lance_index::scalar::inverted::query::{BooleanQuery, FtsQuery, Occur};

    let boolean_query = BooleanQuery::new([
        (
            Occur::Must,
            FtsQuery::Match(
                MatchQuery::new("train".to_string()).with_column(Some("body".to_string())),
            ),
        ),
        (
            Occur::MustNot,
            FtsQuery::Match(
                MatchQuery::new("Boston".to_string()).with_column(Some("body".to_string())),
            ),
        ),
    ]);
    let batches: Vec<RecordBatch> = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new_query(boolean_query.into()))?
        .try_into_stream()
        .await?
        .try_collect()
        .await?;
    ```

=== "Java"

    ```java
    import java.util.Arrays;

    FullTextQuery booleanQuery =
        FullTextQuery.booleanQuery(
            Arrays.asList(
                new FullTextQuery.BooleanClause(
                    FullTextQuery.Occur.MUST, FullTextQuery.match("train", "body")),
                new FullTextQuery.BooleanClause(
                    FullTextQuery.Occur.MUST_NOT, FullTextQuery.match("Boston", "body"))));
    try (LanceScanner scanner =
            dataset.newScan(new ScanOptions.Builder().fullTextQuery(booleanQuery).build());
        ArrowReader reader = scanner.scanBatches()) {
      while (reader.loadNextBatch()) {
        // process reader.getVectorSchemaRoot()
      }
    }
    ```

`MatchQuery` also supports fuzzy matching with Levenshtein edit distance:

=== "Python"

    ```python
    query = MatchQuery(
        "ramen",  # matches "ramen" in the document body
        "body",
        fuzziness=1,
        max_expansions=50,
    )
    result = dataset.to_table(full_text_query=query)
    ```

=== "Rust"

    ```rust
    let fuzzy = MatchQuery::new("ramen".to_string())
        .with_column(Some("body".to_string()))
        .with_fuzziness(Some(1))
        .with_max_expansions(50);
    let batches: Vec<RecordBatch> = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new_query(fuzzy.into()))?
        .try_into_stream()
        .await?
        .try_collect()
        .await?;
    ```

=== "Java"

    ```java
    FullTextQuery fuzzy =
        FullTextQuery.match(
            "ramen", "body", 1.0f, Optional.of(1), 50, FullTextQuery.Operator.OR, 0);
    try (LanceScanner scanner =
            dataset.newScan(new ScanOptions.Builder().fullTextQuery(fuzzy).build());
        ArrowReader reader = scanner.scanBatches()) {
      while (reader.loadNextBatch()) {
        // process reader.getVectorSchemaRoot()
      }
    }
    ```

Match queries use exact term matching by default. To request it explicitly, pass
`fuzziness=0` in Python or `Optional.of(0)` in Java. For an edit distance based
on each analyzed term's length, pass `fuzziness=None` in Python or
`Optional.empty()` in Java. Use `prefix_length` to require an exact prefix
before edits are allowed.

`max_expansions` bounds the total number of alternatives selected for one
`MatchQuery`. A fuzzy `AND` with multiple required groups gives each group one
alternative per round, starting with an exact term when one is present. For
example, `get user name` needs at least three slots to match all three groups.
Additional spellings of `get` can use slots left over by the other groups.


### Minimum optional-clause matches

For catalog search or long keyword queries, requiring all terms may be too
restrictive, while a single matching term may be too permissive. Require a
minimum number of the immediate SHOULD clauses of a root Boolean query to match.
For example, require "headphones" and at least two of "wireless",
"noise cancelling" and "over ear".

=== "Python"

    ```python
    from lance.query import BooleanQuery, MatchQuery, Occur, PhraseQuery

    query = BooleanQuery([
        (Occur.MUST, MatchQuery("headphones", "body")),
        (Occur.SHOULD, MatchQuery("wireless", "body")),
        (Occur.SHOULD, PhraseQuery("noise cancelling", "body")),
        (Occur.SHOULD, PhraseQuery("over ear", "body")),
    ])
    result = dataset.to_table(
        full_text_query={"query": query, "minimum_should_match": 2},
        limit=10,
    )
    ```

=== "Rust"

    ```rust
    use lance_index::scalar::FullTextSearchQuery;
    use lance_index::scalar::inverted::query::{
        BooleanQuery, MatchQuery, Occur, PhraseQuery,
    };

    let query = BooleanQuery::new([
        (Occur::Must, MatchQuery::new("headphones".into()).with_column(Some("body".into())).into()),
        (Occur::Should, MatchQuery::new("wireless".into()).with_column(Some("body".into())).into()),
        (Occur::Should, PhraseQuery::new("noise cancelling".into()).with_column(Some("body".into())).into()),
        (Occur::Should, PhraseQuery::new("over ear".into()).with_column(Some("body".into())).into()),
    ]);
    let result = dataset.scan()
        .full_text_search(FullTextSearchQuery::new_query(query.into()))?
        .with_minimum_should_match(Some(2))
        .limit(Some(10), None)?
        .try_into_batch()
        .await?;
    ```

Nested SHOULD children contribute one match each, including those with zero
score. Scores are still summed in Boolean-clause order, and eligibility is
evaluated before ranking and limiting. This option works with row-level lexical
searches and ordinary scalar filters. It uses complete child results rather than
bounded compound top-k scoring. Combined search queries, cursor pagination,
total-hit metadata and list-element document granularity are not supported.

## Search Multiple Columns

Use `MultiMatchQuery` when the best score from any column should win:

=== "Python"

    ```python
    from lance.query import MultiMatchQuery

    query = MultiMatchQuery(
        "columnar guide",
        ["title", "body"],
        boosts=[2.0, 1.0],  # title matches count more
    )
    result = dataset.to_table(full_text_query=query)
    ```

=== "Rust"

    ```rust
    use lance_index::scalar::inverted::query::MultiMatchQuery;

    let multi = MultiMatchQuery::try_new(
        "columnar guide".to_string(),
        vec!["title".to_string(), "body".to_string()],
    )?
    .try_with_boosts(vec![2.0, 1.0])?;
    let batches: Vec<RecordBatch> = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new_query(multi.into()))?
        .try_into_stream()
        .await?
        .try_collect()
        .await?;
    ```

=== "Java"

    ```java
    FullTextQuery multi =
        FullTextQuery.multiMatch(
            "columnar guide",
            Arrays.asList("title", "body"),
            Arrays.asList(2.0f, 1.0f),
            FullTextQuery.Operator.OR);
    try (LanceScanner scanner =
            dataset.newScan(new ScanOptions.Builder().fullTextQuery(multi).build());
        ArrowReader reader = scanner.scanBatches()) {
      while (reader.loadNextBatch()) {
        // process reader.getVectorSchemaRoot()
      }
    }
    ```

Use `CombinedFieldsQuery` (BM25F) when terms may be spread across columns and their corpus statistics should be combined:

=== "Python"

    ```python
    from lance.query import CombinedFieldsQuery, FullTextOperator

    query = CombinedFieldsQuery(
        "Lance multimodal",
        ["title", "body"],
        operator=FullTextOperator.AND,
    )
    result = dataset.to_table(full_text_query=query)
    ```

=== "Rust"

    ```rust
    use lance_index::scalar::inverted::query::CombinedFieldsQuery;

    let combined = CombinedFieldsQuery::try_new(
        "Lance multimodal".to_string(),
        vec!["title".to_string(), "body".to_string()],
    )?
    .with_operator(Operator::And);
    let batches: Vec<RecordBatch> = dataset
        .scan()
        .full_text_search(FullTextSearchQuery::new_query(combined.into()))?
        .try_into_stream()
        .await?
        .try_collect()
        .await?;
    ```

=== "Java"

    ```java
    FullTextQuery combined =
        FullTextQuery.combinedFields(
            "Lance multimodal",
            Arrays.asList("title", "body"),
            null,
            FullTextQuery.Operator.AND);
    try (LanceScanner scanner =
            dataset.newScan(new ScanOptions.Builder().fullTextQuery(combined).build());
        ArrowReader reader = scanner.scanBatches()) {
      while (reader.loadNextBatch()) {
        // process reader.getVectorSchemaRoot()
      }
    }
    ```

Columns in a combined-fields query must use the same tokenizer and index configuration.

## Inspect Common Indexed Terms

To see which normalized terms occur in the most indexed documents, without having to guess the terms or tokenize the source text again:

```python
for entry in dataset.index_top_terms("body_idx", 10):
    print(entry.term, entry.document_frequency)
```

Each indexed document contributes once per term, no matter how many times it repeats that term. If the index treats each list element as a document, the counts are per element rather than per row. Results combine all index segments before ranking; ties use ascending term order. These are **stored index counts**, so they can include stale entries and exclude rows not yet indexed. For an exact lookup of terms you already know, use `dataset.index_term_statistics("body_idx", terms)` instead.

## Maintain Full-Text Indexes

Appended rows remain searchable: Lance combines indexed search with unindexed scans. As unindexed data grows, periodically add new fragments to the index:

=== "Python"

    ```python
    dataset.insert(new_rows)
    dataset.optimize.optimize_indices(index_names=["body_idx"])

    stats = dataset.stats.index_stats("body_idx")
    print(stats["num_unindexed_rows"], stats["num_indexed_rows"])
    ```

=== "Rust"

    ```rust
    use lance_index::optimize::OptimizeOptions;

    dataset.append(new_rows_reader, None).await?;
    dataset
        .optimize_indices(
            &OptimizeOptions::new().index_names(vec!["body_idx".to_string()]),
        )
        .await?;
    ```

=== "Java"

    ```java
    import org.lance.index.OptimizeOptions;
    import java.util.Collections;

    dataset.optimizeIndices(
        OptimizeOptions.builder()
            .indexNames(Collections.singletonList("body_idx"))
            .build());
    ```

After changing tokenizer or analyzer settings, rebuild the index with `create_scalar_index(..., replace=True)` so the entire dataset uses the new configuration. `optimize_indices()` adds new data to existing indexes; it does not change their analyzer settings.

Upgrading Lance can also change the built-in stop words (such as the list that `icu` and `icu/split` use) or the built-in stemmer.

* **Built-in stop words**: If an index removes stop words with a built-in list (`remove_stop_words` is on and `custom_stop_words` is unset), rebuild it after such an upgrade even though its settings have not changed: call `create_scalar_index(column, "INVERTED", name=index_name, replace=True, ...)` with the same options the index was created with. `optimize_indices()` keeps the existing postings, and `retrain=True` applies only to vector indices. Until the index is rebuilt, rows indexed before the upgrade cannot be found through a word the new list no longer removes, while rows indexed after the upgrade and rows not yet indexed can. An AND or phrase query that contains such a word matches none of the older rows.
* **Pre-11.0.0 stemmed indexes (`rust-stemmers` → `frostem`)**: Lance 11.0.0 switched stemming from Snowball 2 (`rust-stemmers`) to Snowball 3 (`frostem`), changing stems for some common words (such as English `university`, `international`, `organic`, and `added`). Untouched pre-11.0.0 stemmed FTS indexes emit a runtime warning when queried and are automatically rebuilt atomically from table rows when you run ordinary `optimize_indices()`. You can also rebuild manually with `create_scalar_index(..., replace=True)`. Pre-11.0.0 stemmed indexes that were already remapped or optimized on Lance 11.0.0–16.x cannot be auto-detected and must be rebuilt manually with `replace=True`.
* **Modern Lance 11+ `frostem` `1.20260804.x` → `1.20260821.8` updates**: Tightening `frostem` to `~1.20260821.8` changes French `z'` elision (affecting French stemmed indexes whose tokenizer preserves apostrophes, such as `raw` or `whitespace`, e.g., `z'animaux`) and Tamil stemming while leaving the remaining 16 supported languages, including English, unchanged. Because Lance 11+ indexes already record `posting_format_version`, they remain outside the pre-11.0.0 automatic rebuild boundary; rebuild affected French (`raw`/`whitespace`) or Tamil stemmed indexes manually with `create_scalar_index(..., replace=True)`.

For large builds, `num_workers` and `memory_limit` control build parallelism and memory. See [Performance Guide](performance.md#indexes) and the [FTS format specification](../format/index/scalar/fts.md) for resource and compatibility details.

## Full-Text and Vector Search

A scanner can combine full-text relevance and vector similarity. See [Combine Full-Text and Vector Search](vector_search.md#combine-full-text-and-vector-search) for the query form and filtering behavior.

For a runnable tutorial, see the [Full-Text Search Quickstart](../quickstart/full-text-search.md).
