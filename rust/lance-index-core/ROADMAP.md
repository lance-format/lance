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

**Storage and training first; query execution later.** The plugin traits grow to
cover index build, load, remap, optimize, and statistics before anything moves.
Full-text and vector *execution* still live in `lance` (`io/exec/fts/`,
`dataset/scanner/fts*`, `dataset/udtf/hybrid.rs`) and keep a direct dependency on
the index crate that backs them. Moving execution behind plugin-provided planners
is the final phase of this effort, not an abandoned goal — but it needs its own
design round, and doing it last means the trait surface is informed by every
index that already went through the migration.

**`lance-index` survives as a facade.** It keeps its name and re-exports the
plugin crates, so out-of-repo code that depends on it keeps compiling. Every
in-repo consumer — `lance`, `python`, `java/lance-jni`, `lance-geo`,
`lance-namespace-impls`, `rust/examples` — moves to the specific crates it needs,
so our own builds stop compiling the facade and we notice immediately if `lance`
regains a dependency it should not have.

**The registry is injected, not global.** `lance` reads the registry from the
`Session` rather than a process-global `LazyLock`. A `Session` with no registry
can open a dataset and read its manifest, but cannot load an index — which is the
honest behavior for a crate that no longer knows what indexes exist. The
convenience of "all builtins registered" belongs to the embedder.

**Order: scalar, then vector, then inverted.** The small scalar indexes prove the
crate template on a surface where a mistake is cheap to correct. Vector comes
next because it needs a new plugin trait and will reshape the core. Inverted is
last: it is the largest index by a wide margin and has the deepest execution
coupling, so it benefits most from a settled template.

## Sequence

Shared scalar infrastructure (`expression`, `eval`, `lance_format`, `registry`,
`seed`, `tuple`, `zoned`) moves into `lance-index-core` before any index does;
every index depends on some of it.

Extraction order then follows the dependency graph between indexes. Only
`btree`, `ngram`, `zonemap`, `bloomfilter`, and `fm` depend on no sibling index.
`btree` goes first, because three other indexes reach into it.

`bitmap` and `listelement` depend on `btree`, but for different reasons, and the
difference decides how each is handled. `bitmap` borrows two general-purpose
helpers, `OrderableScalarValue` and `filter_keeps_nothing`, which are not
btree-specific and belong in `lance-index-core`; lifting them there is a Phase 1
prerequisite and leaves `bitmap` independent. `listelement` genuinely composes a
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
