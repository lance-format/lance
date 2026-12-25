# Bounded scalar index builds in Rust

Use `IndexBuildOptions` to set the memory and temporary spill allowance for a
BTree or Bitmap build. The limits apply to one invocation, including its
training reads, sort, index files, and publication. If the process has an
`IndexBuildCoordinatorConfig`, the invocation waits for its grant before
starting the build.

```rust
use lance::{Dataset, IndexBuildOptions};
use lance::index::DatasetIndexExt;
use lance_index::{IndexType, scalar::{BuiltinIndexType, ScalarIndexParams}};

async fn build(dataset: &mut Dataset) -> lance::Result<()> {
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    dataset
        .create_index_builder(&["category"], IndexType::BTree, &params)
        .with_index_build_options(IndexBuildOptions {
            memory_limit_bytes: Some(64 * 1024 * 1024),
            spill_limit_bytes: Some(256 * 1024 * 1024),
        })
        .await?;
    Ok(())
}
```

These options also apply to uncommitted builds, independent fragment segments,
and local unsplit scalar maintenance through
`OptimizeOptions::with_index_build_options`. The table must use native local
storage, one storage base, and the main version history. Data files must use
the Lance v2.2 layout and the selected column must use a codec supported by the
admitted flat decoder. Disable automatic version cleanup for the invocation.
Legacy fragment-reuse history, external training streams, distributed
maintenance, and split maintenance are outside the supported routes. Bounded
optimize requires direct fragment coverage.

Committed builds and optimize require complete manifest fragment metadata and
a version history read directly from storage. The built-in local commit
handlers support staged publication. Custom commit handlers must opt in to
staged local manifest publication.

The memory limit includes 64 KiB of runtime headroom. Catalog decoding and
publication each reserve at least 1 MiB when needed. The remainder depends on
the selected columns, the retained file metadata, the width of the values, and
the BTree page or Bitmap posting being built. Start with a budget that fits a
complete BTree page or the largest Bitmap posting plus its encoding workspace.
Both explicit limits must be positive. When the build cannot fit within
the limits, it returns an error.

A build reads one table snapshot. Publication can advance over concurrent
appends and fragment-ID reservations after checking their history. Other
concurrent changes can require a fresh build. If publication status is
uncertain, complete files are retained for the table's lifecycle cleanup.

A Rust caller that needs admission before preparing its own request can call
`Dataset::acquire_index_build_resources` and pass the result to
`CreateIndexBuilder::with_index_build_resources` with matching options. A context
can run one invocation. Its statistics report admitted memory and scratch
usage. Session read scheduling remains a separate allowance.
