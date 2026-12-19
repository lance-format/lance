# Integration tests for `lance`

## Test suites moved out of the lib-test unit

Unit tests compile into the `lance` lib-test unit, whose peak memory grows
with the amount of code in it (see #13036 and #12109). Large suites live here
as integration targets instead, one directory per area:

```text
tests/
├── dataset_suite/        # formerly src/dataset/tests
│   ├── main.rs           # declares the area's modules
│   └── <module>.rs
├── maintenance_suite/    # compaction, commit and fragment tests, formerly
│   ├── main.rs           # under src/dataset/optimize, src/io/commit and
│   ├── commit/           # src/dataset/fragment
│   ├── fragment/
│   └── optimize/
└── <area>_suite/         # one target per area, same layout
```

- Each `tests/<area>_suite/main.rs` is its own binary, and every binary links
  all of `lance`. Add new areas as sibling targets; do not create one target
  per file, and do not grow one target to hold every suite.
- Tests reach `lance` through its public API plus the `test-util` feature.
  `Cargo.toml` turns that feature on for every test target through a
  self dev-dependency, so a plain `cargo test -p lance` builds and runs these
  suites; no `required-features` is involved.
- Test-support code in `src/` is gated with
  `#[cfg(any(test, feature = "test-util"))]` and `#[doc(hidden)]`.
  Shared helpers live in `lance::utils::test`, which also re-exports helpers
  whose home module is private (for example `lance::utils::test::blob`).
  Fixtures next to the code they exercise stay there when their module is
  public (`lance::dataset::scanner::test_dataset`,
  `lance::index::frag_reuse_reader::test_util`).
- `test-util` builds the library as its unit tests see it: production test
  hooks (mock clock, small inline-transaction threshold, probes) use
  `#[cfg(any(test, feature = "test-util"))]`. Never enable it outside tests.
- To reach a crate-private item from a moved test, in order of preference:
  1. Use an existing public API, or the public origin of a re-export
     (`lance_table_runtime::...`).
  2. Use `lance::utils::test::internals`, which collects the crate-private
     surface tests need: `pub use` for `pub` items in private modules,
     forwarding functions for `pub(crate)` functions, and `*Internals` traits
     that forward `pub(crate)` methods under the same name. Rust skips
     inaccessible inherent methods, so importing the trait keeps the call
     syntax unchanged.
  3. For a private field, add a `#[doc(hidden)]` accessor behind
     `#[cfg(feature = "test-util")]` named after the field (`table_state()`,
     `table_state_mut()`).
  4. Leave that test in `src/` as a unit test, keeping its original module
     path (see `src/dataset/tests`).

  Do not widen the real public API.

## Memory and IO usage tests

### Debugging memory usage

Once you've identified a test that is using too much memory, you can use
bytehound to find the source of the memory usage. (Note: we need to run
bytehound on the binary, not on cargo, so we have to extract the test binary path.)

The `RUST_ALLOC_TIMINGS` environment variable tells the tracking allocator
to logs the start and end of each allocation tracking session, which makes it
easier to correlate the bytehound output with the code.

```shell
TEST_BINARY=$(cargo test --test resource_tests --no-run 2>&1 | tail -n1 | sed -n 's/.*(\([^)]*\)).*/\1/p')
LD_PRELOAD=/usr/local/lib/libbytehound.so \
    RUST_ALLOC_TIMINGS=true \
    $TEST_BINARY resource_test::write::test_memory_usage_write \
bytehound server memory-profiling_*.dat
```
