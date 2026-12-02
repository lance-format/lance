# Index plugin roadmap

Lance indexes are becoming plugins. The target shape:

- `lance-index-core` holds every trait and type an index implementation needs,
  and nothing specific to any one index.
- Each index family lives in its own crate (`lance-index-btree`,
  `lance-index-inverted`, `lance-index-vector`, ...) that depends only on
  `lance-index-core`.
- `lance` depends only on `lance-index-core`. It never names a concrete index.
- Concrete index crates are named only at the final compilation root — the
  Python extension, the JNI library, or a user's own binary — which builds an
  `IndexPluginRegistry` and hands it to the `Session`.

The last point is the one that makes the rest worth doing. Once `lance` only
talks to traits, an index can be added, removed, or replaced without touching
the core, and a future version can load one dynamically behind a stable ABI.

This document records the decisions that shape the migration so each PR does not
re-argue them. It describes a destination, not current behavior.

## Where things stand

`lance-index-core` already holds `Index`, `IndexType`, the metrics and remapping
traits, and most of the scalar surface (`ScalarIndex`, `IndexStore`, `AnyQuery`,
`SearchResult`). `ScalarIndexPlugin` and `IndexPluginRegistry` exist in
`lance-index`, but the registry hard-codes its builtins, the plugin trait lives
next to the implementations it abstracts, and `lance` reaches past the traits
into concrete index internals in roughly thirty files. Vector indexes have no
plugin trait at all.

## Decisions

**Storage first, training second, query execution last.** Three stages, not two.
Storage comes first: how an index is written, read, remapped, and described on
disk. Training follows: how an index is built and optimized from data. Query
execution comes last.
Full-text and vector *execution* still live in `lance` (`io/exec/fts/`,
`dataset/scanner/fts*`, `dataset/udtf/hybrid.rs`) and keep a direct dependency on
the index crate that backs them. Moving execution behind plugin-provided planners
is the final phase of this effort, not an abandoned goal — but it needs its own
design round, and doing it last means the trait surface is informed by every
index that already went through the migration.

The shape that phase is aiming at: an index participates in a query as an
*optimizer*. It receives the query plan, decides whether it can improve it, and
returns either a rewritten plan or the plan unchanged. Most indexes answer that
question the same way — the scalar indexes especially — so the expectation is a
single general-purpose scalar index query optimizer rather than one
implementation per index, living in a DataFusion-specific crate outside `lance`.
Capability questions that exist only to choose an index for a query, such as
`provides_exact_answer`, belong to that optimizer, and the scalar plugin trait
may well follow them there. This is why index *selection* is out of scope until
then: `IndexCriteria` and the `IndexDescription` surface in
`lance-index/src/traits.rs` answer "which index should serve this query", not
"how is an index stored", so they stay where they are while storage and training
move.

**`lance-index` survives as a facade.** It keeps its name and re-exports the
plugin crates, so out-of-repo code that depends on it keeps compiling. Every
in-repo consumer — `lance`, `python`, `java/lance-jni`, `lance-geo`,
`lance-namespace-impls`, `rust/examples` — moves to the specific crates it needs,
so our own builds stop compiling the facade and we notice immediately if `lance`
regains a dependency it should not have.

**The root populates the registry; `lance` does not.** The requirement is about
dependency direction, not about where the registry lives: `lance` must have no
compile-time dependency on any concrete index crate, so the set of available
indexes is chosen by whoever links the final binary.

A process-global registry satisfies that requirement perfectly well, as long as
the root is what fills it — `lance-index` already has
`register_scalar_index_plugin` and a freeze-on-first-use registration table built
on exactly that idea. What has to go is not the global, but the hard-coded
builtin table inside it.

Passing the registry through `Session` instead buys three things a global cannot:
two tests, or two datasets in one process, can use different plugin sets;
there is no static-initialization-order hazard between registration and first
use; and a future dynamic-loading mode can scope a plugin set to the dataset that
needs it. It costs plumbing through the APIs that open indexes. Which of the two
to adopt is still open — the extraction work is the same either way, and the
choice only has to be settled before the registration move itself.

**`lance-index-core` should not depend on DataFusion.** The plugin contract ought
to be expressible without pulling in a query engine, which matters most for the
eventual stable ABI. It does not hold today: `scalar.rs` uses `ScalarValue`,
`Expr`, and `SendableRecordBatchStream`, so the crate depends on
`datafusion-common`, `datafusion-expr`, and `datafusion-execution`. Removing
those is part of the work, not a property to preserve.

`lance-index-utils` may depend on DataFusion in the meantime, but as an optional
feature that only the index implementations wanting it turn on.

**Order: scalar, then vector, then inverted.** The small scalar indexes prove the
crate template on a surface where a mistake is cheap to correct. Vector comes
next because it needs a new plugin trait and will reshape the core. Inverted is
last: it is the largest index by a wide margin and has the deepest execution
coupling, so it benefits most from a settled template.

## Sequence

Shared scalar infrastructure moves out of `lance-index` before any index does,
but it does not all move to the same place. Two crates, with a sharp test
between them:

- `lance-index-core` — used by concrete indexes **and** by `lance`. This is the
  plugin contract, and it stays small.
- `lance-index-utils` — helper code shared by several index implementations but
  never imported by `lance`. Nothing here is part of the contract.

So `expression`, `eval`, `lance_format`, `registry`, `seed`, `tuple`, and `zoned`
are not a single batch to relocate; each is sorted by that test. `zoned` looks
like utils rather than core. The index-agnostic modules `optimize`, `progress`,
and `prefilter` are core: `lance` uses them directly, and they already depend on
nothing but `lance-core` and `lance-select`.

Extraction order then follows the dependency graph between indexes. Only
`btree`, `ngram`, `zonemap`, `bloomfilter`, and `fm` depend on no sibling index.
`btree` goes first, because three other indexes reach into it.

`bitmap` and `listelement` depend on `btree`, but for different reasons, and the
difference decides how each is handled. `bitmap` borrows two general-purpose
helpers, `OrderableScalarValue` and `filter_keeps_nothing`, which are not
btree-specific; lifting them out of `btree` is an early prerequisite and leaves
`bitmap` independent. They belong in `lance-index-utils`, not the core —
`OrderableScalarValue` wraps a DataFusion `ScalarValue`, and the core is meant to
shed DataFusion entirely (see below). `listelement` genuinely composes a
btree — it trains and loads through `BTreeIndexPlugin` and merges through
`BTreeIndex::merge_segments` — so it stays downstream of `btree` and the extracted
`lance-index-listelement` depends on `lance-index-btree`. Plugin crates may
depend on each other; only `lance` may not depend on any of them.

`labellist` needs `bitmap`, and `btree` in its tests. `json` needs `bitmap`,
`btree`, `ngram`, and `inverted`; `minhashlsh` needs `inverted`. So those last
two wait for the inverted extraction despite being small.

Read these edges from the imports, not from the module paths. Several are written
as `super::{..., btree::{...}}`, which a search for `scalar::btree` does not find.

Vector is split into its shared machinery (quantization, k-means, storage, graph)
and then the index families built on it.

Registration moves out last, once there is something to register.

## Conventions for each extraction

A crate extraction is a move, not a rewrite. File moves, re-exports, and
dependency edits belong in one PR; behavior changes belong in another. A PR that
does both is not reviewable as either.

Each index crate owns its own protobuf details message, its plugin
implementation, and its tests. It registers itself through a constructor the
embedder calls — the core registry has no table of known index names.
