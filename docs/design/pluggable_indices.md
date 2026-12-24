# Pluggable indices

Status: proposal for discussion. Nothing here is implemented in Lance.

## Proposal

Every index type, built in or third party, implements one small trait. An index can answer three kinds of question:

- **Filter:** which rows match this predicate?
- **Ordered:** what are the rows in key order?
- **Ranked:** what are the top k rows by score?

Lance owns the query plan for each kind. The index says whether it can help, then answers for one segment at a time. It never sees a DataFusion plan, a manifest or another segment.

This works because of one rule: **an index accelerates a function, but does not define it.** Lance has to answer queries over fragments that no index covers, so `st_intersects` or `bm25` must work without an index. A crate therefore registers its functions separately from its index types. If an index is missing or declines, the query gets slower, not wrong.

The proposal needs no table format change.

## Decisions needed

1. **Should Lance own the query plan?** The [plugin roadmap](https://github.com/lance-format/lance/pull/11710) expects each index to act as a query optimizer, with one shared optimizer for scalar indices. I suggest extending the shared one to ranked queries and making per-index optimizers the exception.
2. **Should the interface crate have its own release schedule?** I suggest yes. Otherwise every plugin has to be updated for every Lance release.
3. **What should happen when an index can't be used?** I suggest scanning, as the format specifies today, but with a warning and a setting to return an error instead. On a large table, a silent scan can look like an outage.

## Why the current interfaces don't get us there

- There are three plugin mechanisms: `IndexPluginRegistry` for scalar indices, `IndexExtension` for vector indices (partly unimplemented), and `MemIndexPlugin` for in-memory indices.
- `ScalarIndexPlugin` has 37 methods. `VectorIndex` has 45, and many assume an IVF structure.
- Built-in vector indices skip the registry. `index/loading.rs` matches on strings such as `"IVF_RQ"`.
- `lance` downcasts to concrete index types about 48 times in 24 files. RTREE has its own crate, but `lance` still refers to it by name.

## The interface

```rust
pub trait IndexPlugin: Send + Sync {
    /// Name, type URLs, and the versions and flags supported for each.
    fn descriptor(&self) -> IndexDescriptor;

    // Planning: synchronous, no I/O. `None` means "I can't help".
    fn operators(&self, seg: &SegmentMeta) -> Result<Vec<OperatorPattern>>;
    fn plan_filter(&self, seg: &SegmentMeta, clauses: &[Clause]) -> Result<Option<FilterPlan>>;
    fn plan_ordered(&self, seg: &SegmentMeta) -> Result<bool>;
    fn plan_rank(&self, seg: &SegmentMeta, clause: &Clause) -> Result<Option<RankPlan>>;

    // Building
    fn plan_build(&self, spec: &BuildSpec) -> Result<BuildPlan>;
    async fn train(&self, plan: &BuildPlan, sample: BatchStream) -> Result<Bytes>;
    async fn build(&self, plan: &BuildPlan, model: Option<Bytes>, data: BatchStream,
                   out: Arc<dyn SegmentWriter>) -> Result<SegmentMeta>;
    async fn merge(&self, inputs: Vec<MergeInput>, new_data: Option<BatchStream>,
                   out: Arc<dyn SegmentWriter>) -> Result<SegmentMeta>;

    async fn open(&self, seg: &SegmentMeta, files: Arc<dyn SegmentReader>)
        -> Result<Arc<dyn IndexSegment>>;
}

pub trait IndexSegment: Send + Sync {
    async fn filter(&self, query: Bytes) -> Result<FilterResult>;  // matching rows, NULL rows
    async fn ordered(&self) -> Result<BatchStream>;                // (value, row address)
    async fn rank_state(&self, query: Bytes) -> Result<Option<Bytes>>;
    async fn rank(&self, req: RankRequest) -> Result<BatchStream>; // (row address, score)
}
```

Only `descriptor`, `plan_build`, `build` and `open` are required. The rest default to "not supported". (`#[async_trait]` is omitted here.)

A `Clause` is a function name, the position of the indexed column, and the constant arguments. `SegmentMeta` is the type URL, details, version and flags from the manifest. The plans are plain data with an opaque `query` that Lance hands back at execution, so they can be serialized.

| | BTREE | RTREE | IVF_RQ | FTS |
|---|---|---|---|---|
| Questions | filter, ordered | filter | ranked | ranked, filter |
| Result | exact | superset, needs recheck | approximate, needs rescoring | exact |
| Accelerates | `=`, `<`, `IN`, `IS NULL` | `st_*` | vector distance | `bm25`, `contains_tokens` |
| Functions its crate supplies | none | `st_*` | none; distance is in core | BM25, tokenizers |
| Training | none | none | centroids and rotation | none |
| Build input | sorted by value | any order | any order | by row address |
| Merge | merge sorted runs | rebuild the tree | only if models match | merge postings |

## Querying

1. Lance splits the filter into clauses and offers each segment the ones it declared in `operators`.
2. The plugin returns a plan or declines.
3. Lance builds one of three generic nodes: `IndexFilterExec`, `OrderedIndexScanExec` or `IndexRankExec`.

Those nodes handle deleted rows, uncovered fragments, rechecking, rescoring and merging across segments, so no index has to.

Ranked queries need three more rules:

- **The index receives the row mask.** Filtering after a top-k search can return fewer than k rows.
- **Statistics come before scores.** BM25 depends on counts over the whole table. Lance collects `rank_state` from each segment, computes the same for uncovered rows, merges them and passes the total to `rank`. FTS already does a version of this in `SharedFtsScorerExec`.
- **Defaults apply to every row.** If the query names no metric, the index's metric is used for uncovered rows too, as Lance does today. If that index can't be read, its default is unknown, so the query must fail and ask for a metric.

**Escape hatch.** Some queries won't fit, such as FTS across several columns. For these, a plugin can supply DataFusion optimizer rules through a separate Rust trait. That trait is unstable, must be compiled with the same Lance version, and isn't available over FFI.

## Training and building

The plugin declares what data it needs, and Lance supplies it.

1. `plan_build` states the training sample size, if any, and the order the build input must be in.
2. `train` runs once and returns an opaque model.
3. `build` runs for each group of fragments, possibly on different machines, with the same model. Each run writes one segment.
4. `merge` combines segments, adds new rows and rewrites moved row addresses. If the plugin can't merge, Lance rebuilds.

Lance keeps control of scanning, sorting, memory limits and scratch space, and it alone commits. Today vector training reads directly from `Dataset`, which is what keeps vector building inside the `lance` crate.

## Table format and index format

| The table format and Lance decide | The index format and plugin decide |
|---|---|
| Which columns and fragments are covered | What the segment's files contain |
| Commits, conflicts and garbage collection | What the details, versions and flags mean |
| Deleted, updated and moved rows | How to build, search and merge |
| When to optimize or fall back to a scan | Whether it can help with a query |

Three rules keep the two apart:

- **An index sees row addresses exactly as it wrote them.** When rows move, Lance translates masks going in and results coming out. Older segments that store stable row IDs are still recognised by their version.
- **The details message is enough to plan with.** Settings such as the metric and tokenizer belong there, so planning never opens a file.
- **Lance can always drop coverage.** After compaction it can translate addresses, call `merge`, or stop using the segment for those fragments. The last always works, so remapping is optional for plugins.

## Versioning

| What changes | Version | Checked by | On mismatch |
|---|---|---|---|
| Segment files | Type URL, `index_version`, `index_feature_flags` | Lance, using the descriptor | Skip the segment |
| Rust trait | Semver of the interface crate | Cargo | Compile error |
| C ABI | Major, minor, struct size | Lance, at registration | Major: refuse. Minor: use defaults |
| Plugin code | Writer name and version, in the segment's `metadata` map | Nobody by default | Find segments from a buggy release |

The first row is already in the format. The last can use an existing field, but filling it sets a writer feature flag that locks out older writers, so it should start as opt-in. Two things change for the first row: plugins declare what they support so Lance can check it in one place, and Lance compares the whole type URL. Today it compares only the last part, so two vendors' `BTreeIndexDetails` would collide.

- **Changing a file format:** ship the reader first, and keep writing the old version for at least one stable release. A new layout gets a new type URL, and the old reader stays in the same crate.
- **Changing the interface:** add optional methods that default to "not supported".
- **Optional methods may affect speed, never answers.** An older plugin without `rank_state` would silently skew BM25 scores. So a ranking function declares that it needs statistics, and Lance scans any segment that can't supply them.
- **Unknown indices:** Lance skips them, keeps them in the manifest and never rewrites them. Users can always drop them.

## Crates

```
lance-index-api          traits and plain data; Arrow, but no DataFusion
├── lance-index-btree
├── lance-index-ivf      IVF_RQ and the other IVF types, which share a details message
├── lance-index-fts      also registers BM25 and tokenizers
├── lance-geo            RTREE; also registers st_* functions
├── lance-index-ffi      C ABI adapters, both directions
└── lance-index-testkit  conformance tests
lance                    registry, planning, generic nodes; names no index type
pylance, lance-jni       choose the default plugins
```

The registry belongs to the `Session`, so sessions can use different plugins.

## FFI

The C ABI is generated from the same traits by one generic adapter. A Rust author implements `IndexPlugin` and calls a macro. Lance sees a foreign plugin as just another `IndexPlugin`.

It follows the conventions in `lance-io-ffi`: versioned headers, optional function pointers, completion callbacks, and separate runtimes and allocators. In addition:

- Data crosses as Arrow C Data Interface batches, and planning calls as small protobuf messages.
- A row mask crosses once per query, as a serialized bitmap. There are no per-row calls.
- DataFusion types never cross.
- The application must register each plugin. Opening a dataset never loads code. Plugins run in process and are fully trusted.

## Lessons from other systems

| System | Lesson |
|---|---|
| Postgres | One table of functions can serve B-tree, GiST, GIN and extensions, with operators declared separately and a recheck flag. But its layout changes between major versions, so pgvector needs `#if` blocks for each. **Ours is append-only.** |
| pgvector | It can't decline a plan, so it reports an infinite cost. It also filtered after searching and had to add iterative scans. **Ours can decline, and takes the mask.** |
| ParadeDB | Full-text search outgrew the Postgres index interface and needed custom scan nodes. **Ranked search is built in, with an escape hatch.** |
| SQLite | `xBestIndex` returns an opaque plan that SQLite hands back to `xFilter`. **Our `query` works the same way.** |
| Lucene | Segments name their codec, and old codecs are kept for reading. **A new layout gets a new type URL.** |
| DuckDB | Its vector extension matches and rewrites plan shapes. Its main branch is adding a way for indices to declare the functions they support. **We start with declarations.** |

## Alternatives

**Each index is an optimizer.** This is the most flexible option. But every index would have to handle deleted rows, coverage and fallback correctly, and the interface would include DataFusion's plan types, which rules out a stable ABI. I'd keep it only as the escape hatch.

**C ABI first, used by built-in indices too.** This would test the ABI early, but freeze it before FTS and IVF_RQ had shaped it.

## Migration

1. Add `lance-index-api`, the session registry, whole-URL matching and the conformance tests. Adapt existing scalar plugins to the new trait.
2. Move RTREE, then BTREE.
3. Move IVF_RQ, then FTS, keeping the current fast paths until benchmarks match. Try the FTS statistics exchange early, since it is the riskiest part.
4. Release the C ABI as experimental. Call it stable once a plugin outside this repository has shipped.

## What has been tested, and what hasn't

I built a throwaway prototype of about 650 lines (not committed). It has toy versions of all four indices, a host that names none of them, and the C ABI adapter. Filters, ordering and BM25 scores matched brute force, and IVF_RQ reached at least 90% recall when probing every partition. This held for direct calls, the in-process C ABI and a `dlopen`ed library.

Still open:

- **Performance.** Nothing was benchmarked. Segments search independently, so sharing the current k-th best score between them would need an addition to `RankRequest`.
- **Untested behaviour.** Cancellation, concurrency, remote storage, covering columns, moved rows, and merging through the C ABI.
- **Deleted rows in BM25 statistics.** Deleting rows after building shifts scores slightly compared with a scan. The function's contract has to allow this.
- **Out of scope for now.** JSON-path and list-element indices, which are really indices on expressions, and in-memory indices for MemWAL.
