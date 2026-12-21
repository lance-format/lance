// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{
    FixedSizeListArray, Float32Array, RecordBatch, RecordBatchIterator, cast::as_primitive_array,
};
use arrow_schema::{DataType, Field, FieldRef, Schema as ArrowSchema};
use criterion::{Criterion, criterion_group, criterion_main};
use futures::TryStreamExt;
#[cfg(target_os = "linux")]
use lance_testing::pprof::{Output, PProfProfiler};
use rand::Rng;

use lance::dataset::{Dataset, WriteParams, builder::DatasetBuilder};
use lance::index::DatasetIndexExt;
use lance::index::vector::VectorIndexParams;
use lance_arrow::{FixedSizeListArrayExt, as_fixed_size_list_array};
use lance_index::{
    IndexType,
    vector::{ivf::IvfBuildParams, pq::PQBuildParams},
};
use lance_linalg::distance::MetricType;

const NUM_ROWS: usize = 100_000;
const BATCH_SIZE: usize = 10_000;
const DIMENSION: i32 = 128;
const K: usize = 10;

fn bench_ivf_pq_index(c: &mut Criterion) {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vec_data.lance");
    let uri = path.to_str().unwrap();
    rt.block_on(create_file(uri));
    let dataset = rt.block_on(Dataset::open(uri)).unwrap();
    assert_eq!(rt.block_on(dataset.count_rows(None)).unwrap(), NUM_ROWS);
    let first_batch = rt.block_on(async {
        dataset
            .scan()
            .try_into_stream()
            .await
            .unwrap()
            .try_next()
            .await
            .unwrap()
            .unwrap()
    });

    let mut rng = rand::rng();
    let vector_column = first_batch.column_by_name("vector").unwrap();
    let value =
        as_fixed_size_list_array(&vector_column).value(rng.random_range(0..vector_column.len()));
    let q: &Float32Array = as_primitive_array(&value);

    let uncached = rt
        .block_on(
            DatasetBuilder::from_uri(uri)
                .with_index_cache_size_bytes(0)
                .load(),
        )
        .unwrap();

    for (case, dataset, probes, refine) in [
        ("Flat", &dataset, None, None),
        ("Ivf_PQ_Refine", &dataset, Some(10), Some(2)),
        ("Ivf_PQ_NoCache", &uncached, Some(32), None),
    ] {
        let scan = || {
            let mut scan = dataset.scan();
            scan.nearest("vector", q, K).unwrap();
            if let Some(n) = probes {
                scan.nprobes(n);
            } else {
                scan.use_index(false);
            }
            if let Some(factor) = refine {
                scan.refine(factor);
            }
            scan
        };
        let plan = rt.block_on(scan().explain_plan(false)).unwrap();
        assert_eq!(plan.contains("ANNIvf"), probes.is_some(), "{plan}");
        if probes.is_none() {
            assert!(plan.contains("KNNVectorDistance"), "{plan}");
        }

        let mut params = format!("rows={NUM_ROWS},d={DIMENSION},top_k={K}");
        if let Some(n) = probes {
            params.push_str(&format!(",nprobes={n}"));
        }
        if let Some(factor) = refine {
            params.push_str(&format!(",refine={factor}"));
        }
        let name = format!("{case}({params})");
        c.bench_function(&name, |b| {
            b.to_async(&rt).iter(|| async {
                let results = scan().try_into_batch().await.unwrap();
                assert_eq!(results.num_rows(), K);
            })
        });
    }
}

async fn create_file(test_uri: &str) {
    let schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "vector",
        DataType::FixedSizeList(
            FieldRef::new(Field::new("item", DataType::Float32, true)),
            DIMENSION,
        ),
        false,
    )]));

    let batch_schema = schema.clone();
    let batches = (0..NUM_ROWS).step_by(BATCH_SIZE).map(move |start| {
        let rows = BATCH_SIZE.min(NUM_ROWS - start);
        let vectors = FixedSizeListArray::try_new_from_values(
            create_float32_array(rows * DIMENSION as usize),
            DIMENSION,
        )
        .unwrap();
        RecordBatch::try_new(batch_schema.clone(), vec![Arc::new(vectors)])
    });
    let write_params = WriteParams {
        max_rows_per_file: NUM_ROWS,
        max_rows_per_group: BATCH_SIZE,
        ..Default::default()
    };
    let reader = RecordBatchIterator::new(batches, schema);
    let mut dataset = Dataset::write(reader, test_uri, Some(write_params))
        .await
        .unwrap();
    let ivf_params = IvfBuildParams {
        num_partitions: Some(32),
        ..Default::default()
    };
    let pq_params = PQBuildParams {
        num_bits: 8,
        num_sub_vectors: 16,
        ..Default::default()
    };
    let m_type = MetricType::L2;
    let params = VectorIndexParams::with_ivf_pq_params(m_type, ivf_params, pq_params);
    dataset
        .create_index(
            vec!["vector"].as_slice(),
            IndexType::Vector,
            Some("ivf_pq_index".to_string()),
            &params,
            true,
        )
        .await
        .unwrap();
}

fn create_float32_array(num_elements: usize) -> Float32Array {
    let mut rng = rand::rng();
    let mut values = Vec::with_capacity(num_elements);
    for _ in 0..num_elements {
        values.push(rng.random_range(0.0..1.0));
    }
    Float32Array::from(values)
}

#[cfg(target_os = "linux")]
criterion_group!(
    name=benches;
    config = Criterion::default().significance_level(0.1).sample_size(10)
        .with_profiler(PProfProfiler::new(100, Output::Flamegraph(None)));
    targets = bench_ivf_pq_index);

// Non-linux version does not support pprof.
#[cfg(not(target_os = "linux"))]
criterion_group!(
    name=benches;
    config = Criterion::default().significance_level(0.1).sample_size(10);
    targets = bench_ivf_pq_index);
criterion_main!(benches);
