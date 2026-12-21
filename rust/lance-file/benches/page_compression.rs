// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Encode throughput for columns that flush one page per batch.
//!
//! Compressing a page's values is a pure CPU task, so a page that fans out over
//! the CPU pool costs a fraction of the wall time of the same page compressed by
//! a single task. Whether that fan-out happens depends on the page size, which the
//! writer derives from `data_cache_bytes` and the batch shape. These cases pin that
//! behaviour across page sizes, value widths and column counts:
//!
//! * one wide column per page, 1 MiB / 2 MiB / 8 MiB, Zstd and uncompressed;
//! * one narrow (mini-block) column per page, 1 MiB, Zstd;
//! * four columns of 256 KiB each per page, Zstd.
//!
//! The last case already encodes one task per column, so it shows what a page
//! budget that fans out looks like. Run the same bench on the base commit and on
//! the change under test to get a before/after comparison.
//!
//! Run with `cargo bench --profile release-with-debug -p lance-file --bench page_compression`.

use std::{collections::HashMap, sync::Arc, time::Duration};

use arrow_array::{ArrayRef, LargeBinaryArray, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use lance_encoding::constants::COMPRESSION_META_KEY;
use lance_file::{
    version::ConcreteFileVersion, versions::create_writer, writer::FileWriterOptions,
};
use lance_io::object_store::ObjectStore;
use object_store::path::Path;
use tokio::runtime::Runtime;

/// Bytes written per measurement. Large enough that the encode dominates the
/// writer's bookkeeping, and large enough for criterion's 10 ms sample floor.
const TOTAL_BYTES: usize = 32 * 1024 * 1024;

/// Cache budget per cache-owning field encoder. It is small enough that every
/// batch overflows the cache and flushes as its own page.
const PAGE_CACHE_BYTES: u64 = 512 * 1024;

struct Case {
    name: &'static str,
    columns: usize,
    rows: usize,
    value_bytes: usize,
    zstd: bool,
}

const CASES: &[Case] = &[
    Case {
        name: "wide_1mib_zstd",
        columns: 1,
        rows: 1024,
        value_bytes: 1024,
        zstd: true,
    },
    Case {
        name: "wide_1mib_uncompressed",
        columns: 1,
        rows: 1024,
        value_bytes: 1024,
        zstd: false,
    },
    Case {
        name: "wide_2mib_zstd",
        columns: 1,
        rows: 2048,
        value_bytes: 1024,
        zstd: true,
    },
    Case {
        name: "wide_8mib_zstd",
        columns: 1,
        rows: 8192,
        value_bytes: 1024,
        zstd: true,
    },
    Case {
        name: "miniblock_1mib_zstd",
        columns: 1,
        rows: 8192,
        value_bytes: 128,
        zstd: true,
    },
    Case {
        name: "four_columns_1mib_zstd",
        columns: 4,
        rows: 1024,
        value_bytes: 256,
        zstd: true,
    },
];

/// Deterministic values with a mix of repeated text and incompressible bytes, so
/// Zstd does real work without the page collapsing to a trivial ratio.
fn value_bytes(width: usize, row: usize) -> Vec<u8> {
    const PREFIX: &[u8] = b"the quick brown fox jumps over the lazy dog ";
    let mut out = Vec::with_capacity(width);
    let mut state = (row as u64)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(0xdead_beef);
    while out.len() < width {
        if state & 3 == 0 {
            out.extend_from_slice(PREFIX);
        } else {
            out.push(b'a' + (state % 26) as u8);
        }
        state = state
            .rotate_left(13)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1);
    }
    out.truncate(width);
    out
}

fn make_batch(case: &Case) -> RecordBatch {
    let mut fields = Vec::with_capacity(case.columns);
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(case.columns);
    for column in 0..case.columns {
        let mut field = Field::new(format!("c{column}"), DataType::LargeBinary, false);
        if case.zstd {
            field = field.with_metadata(HashMap::from([(
                COMPRESSION_META_KEY.to_string(),
                "zstd".to_string(),
            )]));
        }
        fields.push(field);
        let values = (0..case.rows).map(|row| value_bytes(case.value_bytes, row));
        arrays.push(Arc::new(LargeBinaryArray::from_iter_values(values)) as ArrayRef);
    }
    RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).unwrap()
}

async fn write_file(store: &ObjectStore, path: &Path, batch: &RecordBatch, batches: usize) {
    let options = FileWriterOptions {
        data_cache_bytes: Some(PAGE_CACHE_BYTES),
        keep_original_array: Some(true),
        ..Default::default()
    };
    let mut writer = create_writer(
        ConcreteFileVersion::V2_3,
        store.create(path).await.unwrap(),
        batch.schema().as_ref().try_into().unwrap(),
        options,
    )
    .unwrap();
    for _ in 0..batches {
        writer.write_batch(batch).await.unwrap();
    }
    writer.finish().await.unwrap();
}

fn bench_page_compression(c: &mut Criterion) {
    let rt = Runtime::new().unwrap();
    let store = Arc::new(ObjectStore::memory());
    let path = Path::from("page_compression.lance");

    for case in CASES {
        let batch = make_batch(case);
        let batch_bytes = case.columns * case.value_bytes * case.rows;
        let batches = (TOTAL_BYTES / batch_bytes).max(1);
        let mut group = c.benchmark_group(format!("page_compression/{}", case.name));
        group
            .sample_size(10)
            .warm_up_time(Duration::from_secs(1))
            .measurement_time(Duration::from_secs(5));
        group.throughput(Throughput::Bytes((batch_bytes * batches) as u64));
        group.bench_function(BenchmarkId::new("v2_3", batches), |b| {
            b.iter(|| rt.block_on(write_file(&store, &path, &batch, batches)));
        });
        group.finish();
    }
}

criterion_group!(benches, bench_page_compression);
criterion_main!(benches);
