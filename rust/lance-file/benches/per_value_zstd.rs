// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compare full-zip Zstd levels with the production Lance 2.3 writer.
//! Run with `cargo bench --profile release-with-debug -p lance-file --bench per_value_zstd`.
//! Inputs are generated once. Timings cover writing and finishing one in-memory
//! file. Each benchmark ID reports its complete file size in bytes.
//! The JSON sizes follow the values reported in issue #10527. Binary fixtures
//! cover partially compressible records and uniformly random bytes.

use std::collections::HashMap;
use std::fmt::Write;
use std::sync::Arc;
use std::time::Duration;

use arrow_array::{
    ArrayRef, BinaryArray, FixedSizeListArray, Int16Array, RecordBatch, StringArray,
};
use arrow_schema::{DataType, Field, Schema};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use lance_encoding::constants::{
    AXIS_DELTA_META_KEY, COMPRESSION_LEVEL_META_KEY, COMPRESSION_META_KEY,
    STRUCTURAL_ENCODING_FULLZIP, STRUCTURAL_ENCODING_META_KEY,
};
use lance_encoding::decoder::{DecoderPlugins, PageEncoding};
use lance_encoding::format::metadata::{
    CompressionScheme, compressive_encoding::Compression, page_layout::Layout,
};
use lance_file::reader::{FileReader, FileReaderOptions};
use lance_file::testing::test_cache;
use lance_file::version::ConcreteFileVersion;
use lance_file::versions::create_writer;
use lance_file::writer::FileWriterOptions;
use lance_io::object_store::ObjectStore;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::utils::CachedFileSize;
use object_store::path::Path;
use rand::{Rng, SeedableRng, rngs::StdRng};

const ROWS: usize = 128;
const SEED: u64 = 10527;

fn json_documents(target_bytes: usize) -> (ArrayRef, u64) {
    let mut rng = StdRng::seed_from_u64(SEED);
    let mut input_bytes = 0;
    let docs = StringArray::from_iter_values((0..ROWS).map(|row| {
        let mut doc = format!(r#"{{"run":{row},"samples":["#);
        while doc.len() < target_bytes {
            write!(
                doc,
                r#"{{"sensor":{},"reading":{},"state":"{}"}},"#,
                rng.random_range(0..64),
                rng.random_range(0..1_000_000),
                ["idle", "running", "complete"][rng.random_range(0..3)]
            )
            .unwrap();
        }
        doc.pop();
        doc.push_str("]}");
        input_bytes += doc.len() as u64;
        doc
    }));
    (Arc::new(docs), input_bytes)
}

fn binary_blobs(structured: bool) -> (ArrayRef, u64) {
    const WIDTH: usize = 64 * 1024;
    let mut rng = StdRng::seed_from_u64(SEED);
    let blobs = BinaryArray::from_iter_values((0..ROWS).map(|_| {
        let mut value = vec![0_u8; WIDTH];
        rng.fill(value.as_mut_slice());
        if structured {
            // Fixed-size records with a random payload and reserved zero bytes.
            for record in value.as_chunks_mut::<32>().0 {
                record[12..].fill(0);
            }
        }
        value
    }));
    (Arc::new(blobs), (ROWS * WIDTH) as u64)
}

fn integer_vectors() -> (ArrayRef, u64) {
    const DIM: usize = 16 * 1024;
    let mut rng = StdRng::seed_from_u64(SEED);
    let values = Int16Array::from_iter_values((0..ROWS * DIM).map(|_| rng.random_range(-128..128)));
    let vectors = FixedSizeListArray::new(
        Arc::new(Field::new("item", DataType::Int16, false)),
        DIM as i32,
        Arc::new(values),
        None,
    );
    (Arc::new(vectors), (ROWS * DIM * size_of::<i16>()) as u64)
}

async fn write_file(store: &ObjectStore, path: &Path, batch: &RecordBatch) -> u64 {
    let mut writer = create_writer(
        ConcreteFileVersion::V2_3,
        store.create(path).await.unwrap(),
        batch.schema().as_ref().try_into().unwrap(),
        FileWriterOptions::default(),
    )
    .unwrap();
    writer.write_batch(batch).await.unwrap();
    writer.finish().await.unwrap().size_bytes
}

async fn verify_encoding(store: Arc<ObjectStore>, path: &Path, level: i32, size: u64) {
    let scheduler = ScanScheduler::new(store, SchedulerConfig::default_for_testing());
    let file = scheduler
        .open_file(path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let reader = FileReader::try_open(
        file,
        None,
        Arc::<DecoderPlugins>::default(),
        &test_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let metadata = reader.metadata();
    assert_eq!(metadata.num_rows, ROWS as u64);
    assert_eq!(metadata.file_size_bytes, size);
    let pages = &metadata.column_infos[0].page_infos;
    assert!(!pages.is_empty());
    for page in pages.iter() {
        let PageEncoding::Planar(planar) = &page.encoding else {
            panic!("expected Lance 2.3");
        };
        let Some(Layout::FullZipLayout(layout)) = planar.dense_execution_layout().unwrap().layout
        else {
            panic!("expected full-zip");
        };
        let Some(Compression::General(general)) = layout.value_compression.unwrap().compression
        else {
            panic!("expected per-value general compression");
        };
        let codec = general.compression.unwrap();
        assert_eq!(codec.scheme(), CompressionScheme::CompressionAlgorithmZstd);
        assert_eq!(codec.level, Some(level));
    }
}

fn bench_per_value_zstd(c: &mut Criterion) {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let store = Arc::new(ObjectStore::memory());
    let path = Path::from("benchmark.lance");
    for (name, (values, input_bytes)) in [
        ("json_38kib", json_documents(38 * 1024)),
        ("json_180kib", json_documents(180 * 1024)),
        ("binary_records", binary_blobs(true)),
        ("binary_random", binary_blobs(false)),
        ("vector_i16", integer_vectors()),
    ] {
        let mut group = c.benchmark_group(format!("per_value_zstd/{name}"));
        group
            .sample_size(10)
            .warm_up_time(Duration::from_secs(1))
            .measurement_time(Duration::from_secs(3));
        group.throughput(Throughput::Bytes(input_bytes));
        for level in [1, 3] {
            let mut options = HashMap::from([
                (
                    STRUCTURAL_ENCODING_META_KEY.into(),
                    STRUCTURAL_ENCODING_FULLZIP.into(),
                ),
                (COMPRESSION_META_KEY.into(), "zstd".into()),
                (COMPRESSION_LEVEL_META_KEY.into(), level.to_string()),
            ]);
            if matches!(values.data_type(), DataType::FixedSizeList(_, _)) {
                // Compare Zstd alone on integer vectors, without a delta predictor.
                options.insert(AXIS_DELTA_META_KEY.into(), "off".into());
            }
            let field =
                Field::new("value", values.data_type().clone(), false).with_metadata(options);
            let batch =
                RecordBatch::try_new(Arc::new(Schema::new(vec![field])), vec![values.clone()])
                    .unwrap();
            let size = rt.block_on(write_file(&store, &path, &batch));
            rt.block_on(verify_encoding(store.clone(), &path, level, size));
            group.bench_function(BenchmarkId::new(format!("level_{level}"), size), |b| {
                b.iter(|| rt.block_on(write_file(&store, &path, &batch)));
            });
        }
        group.finish();
    }
}

criterion_group!(benches, bench_per_value_zstd);
criterion_main!(benches);
