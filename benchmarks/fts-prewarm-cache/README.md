# FTS Prewarm Cache-Size Regression Coverage

This directory documents the deterministic CI tests and 10M-scale benchmark
workflow that guard no-position full-text search (FTS) prewarm memory against
silent regressions on rare-token workloads.

## Background

Functional FTS tests verify query correctness and scoring parity, not in-memory
cache footprint. On rare-token corpora (many unique `df = 1` terms), small
changes in posting-list grouping or in-memory materialization can multiply
resident `LanceCache` bytes by an order of magnitude at 10M+ scale.

Historical `P-OSS-309` reference points (10M rows, 1 unique `df = 1` token per
row, `with_position = false`):

| Milestone | Cache Entries | On-Disk Bytes | Accounted Cache Bytes | Cache / Disk Ratio | Notes |
|---|---:|---:|---:|---:|---|
| Original unoptimized baseline (`P-OSS-309`) | `39,051` | `239,992,565` | `2,762,943,595` | **`11.51x`** | Materialized postings (~276 B/token) |
| Packed Arrow groups (`#7720` / `#12182`) | `~18,000` | — | `871,092,560` (`~830.74 MiB`, postings + metadata) | — | `PackedPostingListGroup` (~73–79 B/token posting group) |
| Compact singleton groups (`#14376`, 32 KiB source-only) | `17,781` (`17,720` groups) | `779,538,693` (`743.43 MiB`) | `276,340,518` (`263.54 MiB`) | **`0.354x`** | `CompactPostingListGroup` (`6.62 B/token` posting group, `27.63 B/token` total cache) |
| Adaptive dual-cap grouping (`OSS-1410`, current 10M V3/V2) | `4,491` (`4,430` groups) | `779,538,693` (`743.43 MiB`) | `271,607,558` (`259.03 MiB`) | **`0.348x`** | 32 KiB retained / 128 KiB source cap (`6.16 B/token` posting group, `27.16 B/token` total cache, `-75.0%` / `4.00x` fewer groups) |

### Current Calibrated Baseline Breakdown (10M V3/V2, 10 Partitions)

Measured via `cargo bench -p lance-index --bench fts_prewarm_cache_size -- --tokens 10000000 --partitions 10 --format v3 --check` (`4 GiB` `LanceCache`, `with_position = false`):

| Cache Type | Entries | Accounted Bytes | Share |
|---|---:|---:|---:|
| `PartitionPostingMetadata` | `10` | `80,000,800` (`76.29 MiB`) | `29.5%` |
| `DocRowIds` | `10` | `80,000,400` (`76.29 MiB`) | `29.5%` |
| `PostingListGroup` | `4,430` | `61,559,360` (`58.71 MiB`) | `22.7%` |
| `DocLengths` | `10` | `40,001,120` (`38.15 MiB`) | `14.7%` |
| `FtsPhysicalIndex` | `1` | `10,024,598` (`9.56 MiB`) | `3.7%` |
| `PostingGroupBoundaries` | `10` | `18,640` (`0.02 MiB`) | `0.0%` |
| `PartitionAddressProjection` | `10` | `2,160` | `0.0%` |
| `PartitionReverseLookup` | `10` | `480` | `0.0%` |

Default 10M `--check` bounds: `cache_to_disk_ratio <= 0.46x`, `PostingListGroup <= 8.0 B/token`, `PostingListGroup entries <= 6,500` (`650` per 1M tokens), `PostingList == 0`, `Position == 0`, `fully_resident == true`.

Small CI 4,096-token V3/V2 baseline: `9` cache entries (`2` `PostingListGroup` entries), `310,012 B` on disk, `114,444 B` accounted cache (`27.94 B/token`, `6.17 B/token` posting group, `0.369x` ratio). Default CI bounds: `<= 4` groups, `<= 8.5 B/token` posting group (`<= 12.0 B/token` under `SyntheticFixed(128)`), `<= 36.0 B/token` total cache, `<= 0.50x` ratio.

## What Is Guarded

1. **Small deterministic CI tests** (`rust/lance-index/src/scalar/inverted/index/tests/prewarm_cache_size.rs`):
   - Runs automatically in ordinary PR CI (`cargo test -p lance-index --lib prewarm_cache_size`).
   - Covers V3 and V2 4,096-token rare `df = 1` workloads loaded through
     `InvertedIndexPlugin::load_index_partitions` (full physical-cache
     accounting), standalone `PostingGrouping::SyntheticFixed { group_size: 128 }`
     exact entry counts, a mixed rare (`df = 1`) + multi-doc (`df = 32`)
     held-back workload, and a deterministic sensitivity check verifying that
     `CompactPostingListGroup` remains at least `4x` smaller than
     `PackedPostingListGroup` on pure `df = 1` rare postings.
   - Asserts `fully_resident == true`, zero per-token `PostingList` or
     `Position` entries, exact per-partition `PostingGroupBoundaries` and
     `PartitionPostingMetadata` entry counts, bounded `PostingListGroup` entry
     counts and accounted bytes/token, bounded total `index_cache` bytes and
     cache-to-disk ratio, and zero additional cache `write_attempts` during
     warm spot queries.

2. **10M-scale benchmark path** (`rust/lance-index/benches/fts_prewarm_cache_size.rs`):
   - Runs in the dedicated `FTSPrewarmCacheSize` job of
     `.github/workflows/rust-benchmark.yml` on daily `schedule`, manual
     `workflow_dispatch`, and PRs touching the workflow or benchmark source.
   - Scope: deterministic local synthetic cache-accounting regression check
     (not an S3 query-latency benchmark).
   - Builds 10,000,000 unique `df = 1` rare tokens across 10 partitions one
     partition at a time, loads through `InvertedIndexPlugin::load_index_partitions`
     into a 4 GiB `LanceCache`, verifies full residency and warm spot-query
     parity, writes a structured JSON report and Markdown step summary before
     checking exit status, and enforces `--check` regression thresholds.
   - Note on accounting units: `LanceCache` metrics report Moka accounted cache
     weights (reconciled across `diagnostics_by_type(CacheSnapshotMode::Refreshed)`
     tagged types plus untagged entries; Moka rounds weights to 2-byte units at
     4 GiB capacity). Linux `VmRSS` / `RssAnon` / `VmHWM` are printed strictly
     as informational, non-gating telemetry.

## How to Run

### Small CI regression tests

```bash
cargo test -p lance-index --lib prewarm_cache_size
```

### Fast local smoke run of the benchmark binary

```bash
cargo bench -p lance-index --bench fts_prewarm_cache_size -- \
  --tokens 100000 --partitions 2 --format v3 --check
```

### Full 10M-scale benchmark (matches `.github/workflows/rust-benchmark.yml`)

```bash
cargo bench -p lance-index --bench fts_prewarm_cache_size -- \
  --tokens 10000000 --partitions 10 --format v3 --check \
  --json fts-prewarm-cache-size-10m.json
```

You can also trigger the 10M check on GitHub Actions via **Actions -> Rust
Benchmark -> Run workflow** (`workflow_dispatch`).

> **Environment note:** Default threshold checks fail fast if
> `LANCE_FTS_POSTING_GROUP_MAX_BYTES` or `LANCE_FTS_POSTING_GROUP_MAX_TOKENS`
> is set in the environment, unless explicit `--max-*` CLI overrides are passed.

## When to Update Thresholds After Intentional Layout Changes

Threshold constants live in:
- `rust/lance-index/src/scalar/inverted/index/tests/prewarm_cache_size.rs`
- `rust/lance-index/benches/fts_prewarm_cache_size.rs`

### Valid reasons to update thresholds

- **Intentional in-memory layout or caching change** (for example, changing
  `CompactPostingListGroup` / `PackedPostingListGroup` encoding, changing
  `DEFAULT_POSTING_GROUP_BYTES`, or changing which docset/metadata structures
  are admitted into `LanceCache` during prewarm).
- **Intentional on-disk FTS format change** that materially alters
  `total_on_disk_bytes` (the denominator of `cache_to_disk_ratio`), such as
  better on-disk compression reducing `invert.lance` or `tokens.lance` size.
- **Accounting accuracy fix** in `DeepSizeOf` or `LanceCache` weight tracking
  that captures previously uncounted retained memory.
- **Memory reduction wins**: whenever an optimization materially reduces
  prewarm cache bytes, **tighten** the upper bounds after measuring so future
  changes cannot silently regress back toward the old footprint.

### Invalid reasons to raise thresholds

- Do **not** raise thresholds to silence an unexplained failure, a silent
  fallback from `CompactPostingListGroup` to `PackedPostingListGroup` or
  materialized lists, or accidental admission of per-token `PostingList` or
  `Position` entries on a no-position index.
- Do **not** weaken the `fully_resident == true` assertion or lower cache
  capacity to mask growth via eviction.

### Required PR checklist when updating thresholds

1. Run the 10M benchmark (`--tokens 10000000 --partitions 10 --format v3 --json ...`)
   before and after the change on the same base revision.
2. Include the before/after `by_type` cache breakdown (`PostingListGroup`,
   `PartitionPostingMetadata`, `PostingGroupBoundaries`, docset entries, and
   `cache_to_disk_ratio`) in the PR description and explain which component
   changed and why the byte delta matches the intentional design.
3. Update the thresholds in **both**
   `rust/lance-index/src/scalar/inverted/index/tests/prewarm_cache_size.rs` and
   `rust/lance-index/benches/fts_prewarm_cache_size.rs`, and refresh the
   measured baseline table in this README in the same PR.
4. Keep enough headroom (~25–35% above measured post-change values) to absorb
   minor 64-bit platform/padding differences while staying well below a packed
   or materialized fallback.
