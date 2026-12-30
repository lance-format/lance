# Rust Guidelines

Also see [root AGENTS.md](../AGENTS.md) for cross-language standards.

## Code Style

- Use `Vec::with_capacity()` when size is known or estimable — prefer over-estimating capacity to multiple reallocations.
- Wrap large or expensive-to-clone struct fields (maps, protobuf metadata, schemas) in `Arc<T>` to avoid deep copies.
- Use `Box::pin(...)` or `.boxed()` but never both — `.boxed()` already returns `Pin<Box<...>>`.
- Remove dead code instead of adding `#[allow(dead_code)]`. Delete unused constants instead of reducing visibility.
- Use `column_by_name()` for `RecordBatch` column access in production code; use `batch["column_name"]` in tests.
- Use `PrimitiveArray::<T>::from(vec)` (zero-copy) instead of `from_iter_values(vec)` for Vec-to-PrimitiveArray conversion.
- Implement `Default` trait on config/options structs instead of standalone `default_*()` helpers.
- Place `#[cfg(test)] mod tests` as a single block at the bottom of each file — no production code after it.
- Place `use` imports at the top of the file, not inline within function bodies.
- Extract substantial new logic (bin packing, scheduling) into dedicated submodules instead of inlining into large files.
- Delete obsolete internal (`pub(crate)` / private) methods in the same PR that introduces their replacements. For public API methods, follow the deprecation path in root AGENTS.md instead.
- Choose log levels by audience: `debug!` for routine/high-frequency ops, `info!` for infrequent operator-visible state changes, `warn!` for unexpected conditions.

## Concurrency

- The closure passed to `spawn_cpu()` must only consume CPU and return — it must **never** wait on anything: **no channels** (blocking send/recv), **no I/O**, **no locks**, and no `block_on`/`.blocking_*`. The CPU pool can collapse to a single worker in resource-constrained environments (a 1-vCPU machine, or `LANCE_CPU_THREADS=1`), so a parked closure can deadlock the whole pool with a silent 0% hang. Keep the waiting in surrounding async code and hand only the pure-CPU work to `spawn_cpu()`. Only dispatch substantial work (rule of thumb: ~100µs+ of CPU); below that the pool overhead outweighs the benefit and the work is better left inline. See the doc comment on `spawn_cpu` for the rationale.

## Compile Time

rustc caches the proof that a future is `Send` only when no where-clauses or lifetime bounds are in scope. In a large async function, redoing that proof can add seconds to every build.

- Use `lance_derive::async_trait`, not `async_trait::async_trait`, on trait impls. Trait definitions can use either.
- Don't use `#[async_recursion]` on large functions. Write a plain `fn` that returns `BoxFuture<'a, _>` and calls `Box::pin(self.foo_impl(..))`, with the body in an `async fn foo_impl`. See `vector_search` in `rust/lance/src/dataset/scanner/vector.rs`.
- Keep large async bodies out of functions with generic or `impl Trait` arguments. Convert the argument first, then call a non-generic boxed function.
- Leave out lifetime bounds that the argument types already imply, such as `'index: 'call`.

## API Design

- Use `with_`-prefixed builder methods for optional config (e.g., `MyStruct::new(required).with_option(v)`) — don't create separate constructor variants.
- For public APIs, prefer `Into<T>` or `AsRef<T>` trait bounds for flexible inputs.
- Prefer `pub(crate)` over `pub` for crate-internal items. Use `pub use` re-exports for the actual public API surface.
- Use enums instead of magic numbers for format versions, variant types, and discriminators — leverage exhaustive `match`.
- Use strongly-typed structs instead of `HashMap<String, String>` in APIs — convert to strings only at serialization boundaries.
- Keep `RowAddr` (physical fragment+offset) and `RowId` (stable logical identifier) as distinct types — never raw `u64` for both.
- Use `RowAddress` from `lance-core/src/utils/address.rs` instead of raw bitwise operations on row addresses.
- Use `RowAddrTreeMap`/`RoaringBitmap` instead of `Vec<Range<u64>>` for physical row selections.
- Use logical row counts (`num_rows()`) instead of `physical_rows` for user-facing metrics — subtract deletions.
- Keep traits minimal — only core abstraction methods. Move helpers to standalone functions and config to struct fields.
- Get column/field types from schema metadata — never materialize data rows just to inspect types.
- Use stable, versioned serialization formats for persistent storage (e.g., index files) — avoid unstable cross-version formats.
- Use Arrow's type-safe access (`ArrayAccessor` trait bounds, `as_*_array` helpers) instead of `arrow::compute::cast` + `downcast_ref`. Prefer `_opt` variants (e.g., `as_string_opt`) unless the data type has already been verified.
- In `lance-io/`, use single-syscall writes for local filesystem I/O — don't reuse cloud multipart upload machinery.

## Error Handling

- Never use `.unwrap()`, `.expect()`, `panic!()`, or `assert!()` in library code for fallible operations — use `?` with `Result` and proper error types. Reserve `.unwrap()` for tests only.
- Avoid bare `.unwrap()`; use `if let`, `match`, `let ... else`, `?`, or combinators. Never `.is_none()` followed by `.unwrap()`. If unavoidable, use `.expect("reason")`.
- Return `LanceError::NotSupported` instead of `todo!()` or `unimplemented!()` for unsupported code paths. Test with `Result::Err` assertions, not `#[should_panic]`.
- Match `Error` variant to root cause: `Error::invalid_input` for caller data issues, `Error::corrupt_file` for format/integrity issues, `Error::not_found` for missing resources, `Error::io` for I/O failures.
- Include full context in error messages — variable names, values, sizes, types, indices. Not generic messages like `"Invalid chunk size"`.
- Use `checked_add`/`checked_mul` instead of `wrapping_add`/`wrapping_mul` for counters and IDs — return an error on overflow.
- Prefer `debug_assert!` over `assert!` for non-safety invariants; reserve `assert!` for conditions preventing data corruption. Always include descriptive messages.
- Don't silently guard against impossible conditions — use `debug_assert!`, return an explicit error, or remove the check.
- Log warnings on best-effort/cleanup failures instead of silently swallowing or propagating errors.
- Log warnings for silent no-ops (skipped operations); omit warnings before errors since the error message is sufficient.
- Avoid `unwrap_or(default)` on map lookups for required config params — use `.ok_or_else(|| Error::...)` and verify key names match between serialization and deserialization.
- Advance all parallel iterators before any `continue` branches — early exits that skip `.next()` calls cause misalignment.
- Bind `iter.next()` with `let Some(x) = iter.next() else { ... }` — never call `.next()` twice to check-then-use.

## Naming

- Reserve `_`-prefixed names for truly unused bindings — if a variable is read, drop the underscore.
- Prefix boolean variables with `is_` or `has_` instead of ambiguous `with_` or bare adjectives.
- Name booleans so `false` (zero/`Default::default()`) is the desired default — use `disable_*` instead of `enable_*` when the feature should be on by default.
- Name functions to match their actual scope — e.g., `handle_partition_system_columns` not `handle_system_columns` if only a subset is handled.
- Name new query plan metrics by how they are stored: `_time` for a DataFusion `Time`, which carries its own unit (`index_read_response_time`), and `_time_ns` for a duration held in a gauge or count (`index_read_max_time_ns`). Put `max_` before the quantity it describes, and name counts with a plural noun (`fragments_scanned`).

## Testing

- Use `record_batch!()` from `arrow_array` to construct `RecordBatch` in tests instead of manual Schema/Arc/try_new boilerplate.
- Use `gen_batch()` builder API (`.col()`, `.into_reader_rows()`) for test data setup instead of manual Arrow construction.
- Use `.try_into_batch()` instead of `.try_into_stream().try_collect()` for scanner results in tests.
- Use plain `"memory://"` URIs in tests — no atomic counters or unique suffixes needed.
- Assert on both error variant (`assert!(matches!(error, ErrorType::Variant { .. }))`) and message content — don't just check `is_err()`.

## Arrow and DataFusion upgrades

- Lance follows Arrow Rust's ordering (IEEE `totalOrder` for floats, byte-wise for strings, nulls first ascending for index training) rather than defining its own. `rust/lance/tests/arrow_ordering.rs` pins that order with hand-written fixtures across every production comparison path (sort kernels, `make_comparator`, `ArrowNativeTypeOp::compare`, `RowConverter`, the `arrow_row` encoding behind `ArrowScalar`, `StatisticsAccumulator` extrema, `ScalarValue`, `SortExec` with and without a fetch, and `SortPreservingMergeExec`).
- The fixtures are an integration test of the `lance` crate, the leaf of the workspace graph, so one file can reach every path that relies on the contract across queries, indices and statistics; the versions under test are declared once in the workspace `Cargo.toml`. The target is `test = false`, so it is excluded from the default test run and the clippy job lints it explicitly because `--all-targets` skips it. Run it with `cargo test -p lance --test arrow_ordering`.
- CI runs them from the `arrow-ordering-compat` job when a PR changes an `arrow*`, `datafusion*` or `half` version in `Cargo.lock`, or touches the fixture file, `rust/lance/Cargo.toml`, the job, the detector, `rust/lance-arrow/src/scalar*` or `rust/lance-arrow/src/stats*`. The job runs the base branch's fixture file first and then the PR's, so refreshing expectations in the same PR does not pass on its own; a reviewed change is admitted by applying the `arrow-ordering-reviewed` label and re-running the job.
- When bumping `arrow*`, `datafusion*` or `half`, read the upstream release notes for sorting, comparison and row-encoding changes, run the fixtures, and report any difference and the Lance paths it affects in the PR.
- A failure there is a finding, not a fixture to refresh. Before changing an expectation, record in the PR whether it is an upstream contract change, an upstream bug fix, or a change in how Lance calls the API; which Lance behaviours depend on it; and whether persisted btree pages, zone map or bloom filter extrema need compatibility handling. Add regression cases for any new edge case.
- Passing fixtures show the covered cases are unchanged, not that every input orders identically.

## Documentation

- Add doc comments to public API elements that convey semantic meaning, valid values, and effects — don't restate type signatures.
- Document enum variant doc comments with behavioral semantics, not just labels. For numeric parameters, state whether it's an id, count, index, etc.
- Add doc comments to magic constants, thresholds, and non-obvious transformation functions — explain what the value represents and why it was chosen.
- Comment fallback/guard code paths with when they trigger and why they exist.
- Ensure doc comments match actual semantics — distinguish mutates-in-place (`&mut self`) from returns-new-value.
- Use explicit forward-looking language (`TODO`, `FIXME`) in comments to distinguish current behavior from planned changes.
- Document the semantic meaning of both present and absent states for `Option<T>` fields.
- Use precise domain terminology — avoid ambiguous abbreviations (e.g., "FIXED" vs "fixed-width") or incorrect terms (e.g., "fields" when meaning "fragments").

## lance-encoding

Performance-critical encoding/decoding paths have additional requirements:

- Hoist loop-invariant conditionals out of hot loops — branch once outside, then use separate loop bodies or monomorphized variants.
- Pre-allocate single contiguous buffers. Default to `buf.resize(len, 0)` for safe initialization; reserve `Vec::with_capacity` + `unsafe { set_len() }` for measured hot paths only, with a `// SAFETY:` comment explaining why the buffer will be fully initialized before read (e.g., immediately followed by `read_exact`).
- Use `spawn_cpu()` only at the async-to-CPU boundary (e.g., FSST, decompression, batch materialization) — never nest redundant `spawn_cpu()` calls.
- Use `expect_next()` and similar utility methods instead of inlining `None`-checks with error returns.
