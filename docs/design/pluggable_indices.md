# Pluggable indices

Status: proposal for discussion. This branch has a [prototype](#what-has-been-tested-and-what-hasnt) that runs BTREE, RTREE, IVF_RQ and FTS inside Lance through these traits. It is off by default and not meant to be merged.

This is meant as input to the training and query stages of the [index plugin plan](https://github.com/westonpace/lance-index-plugins) led by Weston Pace. It keeps the plan's goals and order of work, and challenges a few of its choices. Comparisons are with the [roadmap](https://github.com/westonpace/lance-index-plugins/blob/main/ROADMAP.md) as of 2026-12-11.

## Proposal

Every index type, built in or third party, implements the same small traits. An index can answer three kinds of question:

- **Filter:** which rows match this predicate?
- **Ordered:** what are the rows in key order?
- **Ranked:** what are the top k rows by score?

The work is split like this:

- **Lance owns the table.** It decides which rows an index can answer for, and combines the results.
- **A query crate owns brute force.** It answers the same questions over any rows, without an index.
- **The index owns the indexed part.** It plans and runs the query over the rows it covers. It never sees a manifest, a DataFusion plan or an unindexed row.

This works because of one rule: **an index accelerates a function, but does not define it.** `st_intersects` and `bm25` must also work on rows that no index covers. The brute-force version defines the operation, and an index is a faster way to run it. If an index is missing or declines, the query gets slower, not wrong.

The proposal needs no table format change.

## Where this challenges the plan

1. **Lance splits the query, not the index.** In the plan, an index receives the query plan and returns a rewritten one, and the row-filtering code (`PreFilter`) moves out of `lance`. Every optimizer would then need to know about coverage, deleted rows and changed rows. Lance's scanner already handles all three, so I would leave them there. The cost is that `lance` calls the query traits directly and depends on the crate that defines them.
2. **The traits avoid DataFusion types.** The plan puts them in `lance-index-datafusion`. If they use `Expr` or DataFusion streams, a plugin can't implement them over a stable C ABI, which the plan wants eventually.
3. **The traits have their own versions, and older ones stay supported.** Otherwise every plugin needs an update for every Lance release. They need their own crate, because `lance-index-core` depends on other Lance crates.
4. **Builds are made of stages.** The plan doesn't mention distributed builds. One `train` step followed by `build` is too rigid for them.
5. **Lance passes file access with each call.** In the plan, a plugin gets an index UUID and finds the files through a factory. How it finds the directory is [still open](https://github.com/westonpace/lance-index-plugins/issues/14). Passing access in avoids the question and suits a C ABI, but reopens [a decision already made](https://github.com/westonpace/lance-index-plugins/issues/10).
6. **Brute force and indexed search go to different places.** The plan moves full-text and vector execution out of `lance` as one thing. I would put brute force in a query crate, and only the indexed path in plugins. Otherwise `lance` can't score a new row without naming the inverted index crate.

The rest matches the plan: `lance` names no index type, the final binary registers them, and storage, training and query are separate traits.

## The interface

```rust
pub trait IndexStorage: Send + Sync {
    /// Name, plugin version, type URLs, and the versions and flags supported for each.
    fn descriptor(&self) -> IndexDescriptor;
}

pub trait IndexPlugin: IndexStorage {
    fn as_query(&self) -> Option<&dyn QueryIndex> { None }
    fn as_build(&self) -> Option<&dyn BuildIndex> { None }
}

pub trait QueryIndex: Send + Sync {
    // Planning: synchronous, no I/O. `None` means "I can't help".
    fn operators(&self, seg: &SegmentMeta) -> Result<Vec<OperatorPattern>>;
    fn plan_filter(&self, seg: &SegmentMeta, clauses: &[Clause]) -> Result<Option<FilterPlan>>;
    fn plan_ordered(&self, seg: &SegmentMeta) -> Result<bool>;
    fn plan_rank(&self, seg: &SegmentMeta, clause: &Clause, hints: &Hints)
        -> Result<Option<RankPlan>>;

    /// `context` holds this segment's files, and cache space lent by Lance.
    async fn open(&self, seg: &SegmentMeta, context: OpenContext)
        -> Result<Arc<dyn IndexSegment>>;
}

pub trait IndexSegment: Send + Sync {
    async fn filter(&self, query: Bytes) -> Result<FilterResult>;  // matching rows, NULL rows
    async fn ordered(&self, req: OrderedRequest) -> Result<BatchStream>; // (value, row)
    async fn rank_state(&self, query: Bytes) -> Result<Bytes>;
    async fn rank(&self, req: RankRequest) -> Result<BatchStream>;       // (row, score)
}

pub trait BuildIndex: Send + Sync {
    /// The next stage, given what has finished. `None` means the job is done.
    fn next_stage(&self, job: &BuildJob, done: &[Finished]) -> Result<Option<Stage>>;
    /// Runs one task, on any machine. Returns metadata if the stage writes segments.
    async fn run_task(&self, task: &Task, input: TaskInput, out: Arc<dyn SegmentWriter>)
        -> Result<Option<SegmentMeta>>;
}
```

The planning and segment methods default to "not supported". (`#[async_trait]` is omitted here.)

A `Clause` is a function name, the position of the indexed column, and the constant arguments. `SegmentMeta` is the type URL, details, version and flags from the manifest. Plans are plain data, so they can be sent to another machine. Each carries an opaque `query` that comes back at execution. `Hints` are tuning settings such as the number of partitions to probe. They may change speed or recall, never the meaning of the query, so a plugin ignores the ones it doesn't know.

| | BTREE | RTREE | IVF_RQ | FTS |
|---|---|---|---|---|
| Questions | filter, ordered | filter | ranked | ranked, filter |
| Result | exact | superset, needs recheck | approximate, needs rescoring | exact |
| Accelerates | `=`, `<`, `IN`, `IS NULL` | `st_*` | vector distance | `bm25`, `contains_tokens` |
| Brute-force version | DataFusion comparison | `st_*` functions | exact distance | flat BM25 |
| Shared build stages | none | none | centroids and rotation | none |
| Build input | sorted by value | any order | any order | by row address |
| Merge | merge sorted runs | rebuild the tree | only if models match | merge postings |

## Querying

```
                 query
                   │  Lance splits the rows
        ┌──────────┴──────────┐
 covered by an index    everything else
        │                     │
  the index's plan        brute force
        └──────────┬──────────┘
      Lance combines, sorts and limits
```

"Everything else" is more than unindexed fragments. It also includes rows changed since the index was built, segments Lance can't read, and segments whose plugin declined. The scanner already splits vector search, FTS and filters this way.

For the covered part, Lance offers each segment the clauses it declared in `operators`, and the plugin returns a plan or declines. Lance then runs a generic node for that kind of question, which rechecks or rescores results if the plan asks for it.

Three things have to cross the split:

- **Lance gives the index a row mask.** It covers deleted rows, changed rows and any filter. Filtering after a top-k search could return fewer than k rows.
- **The index gives back its settings.** If the query names no metric, the index's metric applies to scanned rows too, as it does today. The tokenizer works the same way. Otherwise the two sets of scores can't be compared.
- **Statistics go both ways.** BM25 depends on counts over the whole table. Lance collects `rank_state` from each segment, computes the same for scanned rows, merges them, and passes the total to `rank`. FTS already does a version of this in `SharedFtsScorerExec`. The encoding of those counts is therefore part of the contract, not private to the plugin.

**Escape hatch.** Some queries won't fit, such as FTS across several columns. For these, a plugin can supply its own optimizer, as in the plan, but it receives only the covered part. It uses DataFusion types, so it must be compiled with the same Lance version and isn't available over FFI.

### Where brute force lives

Brute force needs its own crate, here called `lance-query`. It takes rows and settings, and needs no index and no `Dataset`. Lance uses it for unindexed rows, for missing or declining plugins, and for unflushed mem-WAL rows that have no in-memory index.

- **Vector search is close.** `KNNVectorDistanceExec` doesn't use a dataset today.
- **FTS needs work first.** Flat BM25 is part of the inverted index module, and its execution node opens the index to get the tokenizer. Both should be separated before that index moves to its own crate.
- **Both paths need some of the same code**, so it has to sit below both and avoid DataFusion. Distances (`lance-linalg`) and tokenizers (`lance-tokenizer`) are already separate. BM25 scoring and tokenizer settings aren't.
- **A crate that adds a new function also supplies its brute-force version**, and registers it separately from its index types.

Brute force is also the reference for testing: a plugin must return what it returns, within the plugin's stated guarantee.

### When an index can't be used

Lance mostly scans and warns already:

| Situation | Today |
|---|---|
| Unknown index type or unsupported version | Scans. Warns once per manifest load |
| Query metric matches no vector index | Scans. Warns on every query |
| No vector index | Scans. Warns above about 1 GiB of vectors |
| No FTS index | Scans. No warning |
| 1 million or more rows outside a scalar index | Scans those rows. Warns |
| An index read for ordering can't be opened | Sorts instead. Warns |
| A vector or filter index can't be opened | Error |
| Phrase query on an FTS index without positions | Error |

I would keep this, with three additions:

- Lance warns whenever it has to scan many rows, including for FTS and when a plugin declines.
- The existing `scalar_index_policy="require_full"` setting, which returns an error instead of scanning, should also cover vector search and FTS.
- If the query relies on the default metric of an index that can't be read, it fails and asks for a metric. Guessing could return wrong results.

## Building

A build is a series of stages. The plugin says what comes next, and Lance or the caller runs the tasks. For IVF_PQ:

| Stage | Tasks | Reads | Writes |
|---|---|---|---|
| `centroids` | one | a sample | shared files |
| `codebook` | one | a sample, `centroids` | shared files |
| `encode` | one per group of fragments | its rows, `centroids`, `codebook` | one segment each |

This is today's distributed build: shared steps first, then workers in parallel. To produce one large segment instead, `encode` writes shared files and two stages follow:

| Stage | Tasks | Reads | Writes |
|---|---|---|---|
| `partitions` | a fixed number, each taking some partitions | `encode` | shared files |
| `finish` | one | `partitions` | one segment |

A stage divides its work in one of three ways: once, by rows (the caller picks the groups), or into a fixed number of tasks. It also says whether it needs rows, a sample or neither, and in what order. Lance does the scanning and sorting.

**Handing work off.** A `Task` is plain data. A worker needs the task, access to storage, and the same plugin version, which Lance checks. `next_stage` depends only on its arguments, so a coordinator can save its state and restart. Each attempt writes to its own directory, so retries are safe. As today, Lance has no scheduler of its own, and only Lance commits.

**Supplying a stage's output.** A caller can provide a stage's files and mark it finished. Today this takes a separate parameter each time: `centroids`, `codebook`, `rabitq_model`, `precomputed_partitions_file`, `precomputed_shuffle_buffers` and `precomputed_partition_artifact_uri`. Here they are all the same thing, so GPU training needs no special case. The plugin must document the file format of any output it accepts this way.

**Merging.** A merge is a job that starts from existing segments, chosen by the caller, plus any new rows. It uses the same stages, so large merges can run in parallel too. For IVF_PQ it skips training, encodes any new rows, and continues from `partitions`.

**Separate models.** Workers can still train their own models by running separate jobs. Those segments can be searched together but not merged. The plugin refuses the merge before any task runs, and `optimize` can then choose to rebuild.

## Table format and index format

| The table format and Lance decide | The index format and plugin decide |
|---|---|
| Which columns and rows are covered | What the segment's files contain |
| Commits, conflicts and garbage collection | What the details, versions and flags mean |
| Deleted, changed and moved rows | How to build, search and merge |
| When to optimize, and scanning the rest | Whether it can help with a query |

Three rules keep the two apart:

- **An index sees row addresses exactly as it wrote them.** When rows move, Lance translates masks going in and results coming out. Older segments that store stable row IDs are still recognised by their version.
- **The details message is enough to plan with.** Settings such as the metric and tokenizer belong there, so planning never opens a file.
- **Lance can always drop coverage.** After compaction it can translate addresses, merge, or scan those fragments instead. The last always works, so remapping is optional for plugins.

## Versioning

| What changes | Version | Checked by | On mismatch |
|---|---|---|---|
| Segment files | Type URL, `index_version`, `index_feature_flags` | Lance, using the descriptor | Scan instead, and keep the index |
| Rust traits | Semver of their crate | Cargo | Minor: use defaults. Major: use the adapter, or fail to compile |
| C ABI | Major, minor, struct size | Lance, at registration | Minor: use defaults. Major: use the adapter, or refuse |
| Tasks and shared build files | Plugin version | Lance, on each worker | The worker refuses the task |

The first row is already in the format, with two changes. Plugins declare what they support, so Lance can check it in one place. And Lance compares the whole type URL: today it compares only the last part, so two vendors' `BTreeIndexDetails` would collide.

- **Changing a file format:** ship the reader first, and keep writing the old version for at least one stable release. A new layout gets a new type URL, and the old reader stays in the same crate.
- **Small interface changes:** add optional methods that default to "not supported". Structs need constructors and `#[non_exhaustive]`, because in Rust a new public field is otherwise a breaking change.
- **Breaking interface changes:** the new major version ships an adapter that runs plugins written for the previous one. If a change only affects speed, the adapter hides it. If it affects the answer, the adapter declines for the old plugin, and Lance scans.
- **How long:** I would support at least the previous major version. Each one costs an adapter, probably a few hundred lines.
- **Functions never change meaning.** A new meaning gets a new name, as a new file layout does.
- **Optional methods may affect speed, never answers.** An older plugin without `rank_state` would silently skew BM25 scores. So a ranking function declares that it needs statistics, and Lance scans any segment that can't supply them.
- **Arrow releases:** the Rust traits use Arrow types, so a breaking Arrow release forces a new major version. The adapter can bridge it through the Arrow C Data Interface, at the cost of compiling in both Arrow versions. DataFusion types have no such interface. The C ABI is unaffected.

## Crates

Changes to the plan's layout are marked with `+`.

```
+ lance-index-api         the traits and plain data; Arrow only, own versions, adapters for older ones
+ lance-query             brute force: exact distance, flat BM25, st_*; no index and no Dataset
lance-index-core          what lance needs to manage tables
lance-index-utils         helpers shared between indices
lance-index-datafusion    interface and helpers for custom optimizers
├── lance-index-btree
├── lance-index-vector    IVF_RQ and the other vector types, which share a details message
├── lance-index-inverted  FTS
└── lance-geo             RTREE
+ lance-index-ffi         C ABI adapters, both directions
+ lance-index-testkit     conformance tests
lance                     table side: splitting, combining, generic nodes, running builds, commits
                          depends on lance-index-core, + lance-index-api and + lance-query
pylance, lance-jni        choose the plugins
```

## FFI

One generic adapter exposes the same traits over a C ABI. A Rust author implements the traits and calls a macro. Lance sees a foreign plugin as just another `IndexPlugin`, so it can take part in distributed builds too.

It follows the conventions in `lance-io-ffi`: versioned headers, optional function pointers, completion callbacks, and separate runtimes and allocators. In addition:

- Data crosses as Arrow C Data Interface batches, and planning calls as small protobuf messages.
- A row mask crosses once per query, as a serialized bitmap. There are no per-row calls.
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

## Next steps

- **Storage stage (now):** decide where the first trait lives and how it is versioned, before plugins implement it. File access is the other open point.
- **Training stage:** start from `BuildIndex`. Express today's distributed IVF_PQ build as stages, including the parallel merge into one segment.
- **Query stage:** move brute force to its own crate first. Then start from `QueryIndex`, and keep the current fast paths for vector search and FTS until benchmarks match.
- **Afterwards:** release the C ABI as experimental. Call it stable once a plugin outside this repository has shipped.

## What has been tested, and what hasn't

**In Lance.** The prototype on this branch has the traits (`rust/lance-index-api`), plugins that wrap the real BTREE, RTREE, IVF_RQ and FTS code (`rust/lance-index-plugins`), and the table side (`rust/lance/src/index/plugin`). Queries go through the normal scanner. The test tables are small (150 rows) and have unindexed, deleted and updated rows.

| Tested | Result |
|---|---|
| BTREE and RTREE filters, BTREE ordered reads | Same rows as a scan |
| IVF_RQ search, with filters and refine | Same rows and distances as Lance's parallel search mode |
| FTS `match` queries | Same rows as the built-in index. Scores match a table where every row is indexed |
| FTS queries the plugin declines (phrase, fuzzy, some boolean) | Lance answers them as it does today |
| Staged builds of all four, with a separate session per task and one lost attempt per stage | Queries give the expected rows. Lance without the plugin reads the BTREE, RTREE and IVF_RQ files and gets the same answers |
| Centroids supplied by the caller | That stage is skipped |

**In a throwaway prototype outside Lance**, with toy indices: the C ABI, both in process and as a `dlopen`ed library. Also builds where each task was its own process, a crashed worker was retried, one segment was built in parallel, and chosen segments were merged. The Lance prototype has no C ABI and no merging yet.

**Also outside Lance, contract versions:** a toy plugin written for version 1 of `lance-index-api`, on Arrow 58, ran in a host that only knew version 2, on Arrow 59. The adapter took about 230 lines for storage and queries. It hid a change that only affected speed, and declined for one that affected the answer. Without the adapter, the plugin failed to compile. Builds and the C ABI weren't tried.

What putting it in Lance taught us:

- **Filters and ordered reads were easy.** Two small hooks were enough. The boolean, coverage and merge logic didn't change.
- **FTS was the hardest.** Its execution nodes open the inverted index directly, and score sharing is tied to specific node types. The prototype needed hooks in two planner paths and the scan node.
- **Opening and building an IVF_RQ segment doesn't need a dataset**, although that code is in `lance` today. It could move to an index crate.
- **Lance's choice of how many partitions to probe belongs with the index.** It lives in an execution node, but uses only the index's centroids and the row mask. The plugin had to call it to match Lance's recall.
- **An index needs cache space from Lance.** Otherwise each plugin would have its own memory budget. The toy version missed this.

Still open:

- **Performance.** Nothing was benchmarked. Segments search independently, so sharing the current k-th best score between them would need an addition to `RankRequest`.
- **Row identity.** A segment stores either row addresses or stable row IDs, and Lance works out which from a list of known index types. A plugin's type isn't on the list, so the segment's metadata should record it.
- **Brute force.** It hasn't been moved. The prototype uses it where it is.
- **Tokenizers.** Lance still reads the tokenizer from its own FTS details message. For a full-text index from another vendor, the plugin has to report its tokenizer settings through the contract.
- **Large builds.** `finish` still writes the whole segment on one machine. Fixed tasks aren't balanced by size. Shared files add I/O to local builds.
- **BM25 statistics.** Deleting or changing rows after building shifts scores slightly compared with a scan, and the function's contract has to allow this. Fuzzy and prefix queries also draw terms from fragments outside the search, which I haven't modelled.
- **Untested behaviour.** Cancellation, concurrent commits, remote storage and covering columns.
- **Not covered.** Rows moved by compaction, indices on expressions such as JSON paths and list elements, in-memory indices, and build progress reporting.
