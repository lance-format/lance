// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Scanning a large per-value-compressed string column allocates a fresh
//! decode output buffer for the whole scan and faults every page of it in
//! on first touch. On a column of a few hundred thousand large strings that
//! fault-handling cost can rival the decompression itself (see issue
//! #10529). This benchmark reproduces that shape: wide JSON-like strings,
//! zstd per-value compression, a single scan over the whole column.
//!
//! Configure the row count and string size with `DHP_BENCH_ROWS` (default
//! 2,000) and `DHP_BENCH_STRING_LEN` (default 180,000, matching the
//! originally reported workload).
//!
//! `lance_core::memory::advise_huge_pages` is opt-in (see
//! `LANCE_DECODE_HUGE_PAGES` in `lance-core/src/memory/mod.rs`): run once
//! without it set for the baseline, and once with it set to compare.
//!
//! ```
//! cargo bench --bench decode_huge_pages
//! LANCE_DECODE_HUGE_PAGES=1 cargo bench --bench decode_huge_pages
//! ```

#![allow(clippy::print_stdout)]

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{RecordBatch, RecordBatchIterator, StringArray};
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use criterion::{Criterion, criterion_group, criterion_main};
use futures::stream::TryStreamExt;
use rand::{Rng, SeedableRng, rngs::StdRng};
use tokio::runtime::Runtime;

use lance::dataset::{Dataset, WriteParams};
use lance_core::utils::tempfile::TempStrDir;
use lance_file::version::LanceFileVersion;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

/// A JSON-object-shaped string long enough to need several decode buffer
/// pages, with per-row variation so it doesn't compress to almost nothing.
fn generate_json_value(rng: &mut StdRng, target_len: usize) -> String {
    let mut value = String::with_capacity(target_len + 32);
    value.push_str("{\"id\":");
    value.push_str(&rng.random::<u64>().to_string());
    value.push_str(",\"payload\":\"");
    while value.len() < target_len {
        // Bounded alphabet keeps the string compressible, like real JSON
        // field values, while per-row randomness still varies per row.
        value.push((b'a' + (rng.random::<u8>() % 26)) as char);
    }
    value.push_str("\"}");
    value
}

async fn setup_dataset(num_rows: usize, string_len: usize) -> (Dataset, TempStrDir) {
    let mut metadata = HashMap::new();
    metadata.insert("lance-encoding:compression".to_string(), "zstd".to_string());
    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("body", DataType::Utf8, false).with_metadata(metadata),
    ]));

    let mut rng = StdRng::seed_from_u64(2026);
    let values: Vec<String> = (0..num_rows)
        .map(|_| generate_json_value(&mut rng, string_len))
        .collect();
    let array = StringArray::from(values);
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(array)]).unwrap();

    let dir = TempStrDir::default();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        dir.as_str(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    (dataset, dir)
}

/// The process's current minor page fault count, via `getrusage`. Minor
/// faults aren't subject to the CPU-scheduling noise that wall-clock timing
/// is, so they isolate the effect this benchmark is actually about: how many
/// pages the decode buffer forces the kernel to fault in, not how fast the
/// CPU happened to be while doing it.
fn minor_page_faults() -> i64 {
    // SAFETY: `usage` is a valid, exclusively-owned `rusage` for the
    // duration of the call; `RUSAGE_SELF` reports this process's own usage.
    unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &mut usage);
        usage.ru_minflt
    }
}

/// Prints the minor page faults a single scan costs, averaged over a few
/// scans, before the criterion run reports wall-clock time. Both numbers
/// are from the same scans; this one just isn't affected by CPU contention
/// from anything else running on the machine.
fn report_minor_page_faults(runtime: &Runtime, dataset: &Dataset, iterations: usize) {
    let mut total_faults = 0i64;
    for _ in 0..iterations {
        let before = minor_page_faults();
        runtime.block_on(async {
            let batches = dataset
                .scan()
                .try_into_stream()
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            assert!(!batches.is_empty());
        });
        total_faults += minor_page_faults() - before;
    }
    println!(
        "decode_huge_pages: {} minor page faults/scan, averaged over {iterations} scans",
        total_faults / iterations as i64
    );
}

fn bench_decode_huge_pages(c: &mut Criterion) {
    let num_rows = env_usize("DHP_BENCH_ROWS", 2_000);
    let string_len = env_usize("DHP_BENCH_STRING_LEN", 180_000);

    let runtime = Runtime::new().unwrap();
    let (dataset, _dir) = runtime.block_on(setup_dataset(num_rows, string_len));

    report_minor_page_faults(&runtime, &dataset, 10);

    c.bench_function("decode_huge_pages/scan_large_per_value_zstd_column", |b| {
        b.to_async(&runtime).iter(|| async {
            let batches = dataset
                .scan()
                .try_into_stream()
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            assert!(!batches.is_empty());
        })
    });
}

criterion_group!(benches, bench_decode_huge_pages);
criterion_main!(benches);
