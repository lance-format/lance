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
- To reach a crate-private item from a moved test, in order of preference:
  use an existing public API; add a narrow `#[doc(hidden)]` accessor behind
  `#[cfg(feature = "test-util")]` (for example `Dataset::table_state`); or
  leave that test in `src/` as a unit test. Do not widen the real public API.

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
