// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! This test has its own integration binary because logging and the warning
//! limits are process-wide.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Int32Type};
use arrow_array::{FixedSizeListArray, Float32Array, RecordBatch, RecordBatchIterator};
use arrow_schema::DataType;
use lance::dataset::scanner::Scanner;
use lance::dataset::{Dataset, WriteParams};
use lance::index::DatasetIndexExt;
use lance_arrow::FixedSizeListArrayExt;
use lance_index::IndexType;
use lance_index::scalar::minhash_lsh::MinHashQuery;
use lance_index::scalar::{
    BuiltinIndexType, FullTextSearchQuery, InvertedIndexParams, ScalarIndexParams,
};

const SCANNER_TARGET: &str = "lance::dataset::scanner::plan";
const TEXT: &str = "lance stores vector search data";

struct WarningCapture {
    enabled: AtomicBool,
    messages: Mutex<Vec<String>>,
}

impl log::Log for WarningCapture {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        self.enabled.load(Ordering::Relaxed)
            && metadata.level() == log::Level::Warn
            && metadata.target() == SCANNER_TARGET
    }

    fn log(&self, record: &log::Record<'_>) {
        if self.enabled(record.metadata()) {
            self.messages
                .lock()
                .unwrap()
                .push(record.args().to_string());
        }
    }

    fn flush(&self) {}
}

static CAPTURE: WarningCapture = WarningCapture {
    enabled: AtomicBool::new(false),
    messages: Mutex::new(Vec::new()),
};

async fn search_dataset() -> Dataset {
    let batch = arrow_array::record_batch!(
        ("id", Int32, [0, 1, 2]),
        (
            "text",
            Utf8,
            [
                TEXT,
                "apples bananas pears oranges",
                "carrots celery peppers"
            ]
        )
    )
    .unwrap();
    let vectors = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![0., 0., 2., 0., 5., 0.]),
        2,
    )
    .unwrap();
    let mut columns = batch.columns().to_vec();
    columns.push(Arc::new(vectors));
    let batch = RecordBatch::try_from_iter(["id", "text", "vec"].into_iter().zip(columns)).unwrap();
    let schema = batch.schema();
    let reader = RecordBatchIterator::new([Ok(batch)], schema);
    let mut dataset = Dataset::write(
        reader,
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("fts".into()),
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::MinHashLsh,
            Some("minhash".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::MinHashLsh),
            false,
        )
        .await
        .unwrap();
    dataset
}

async fn check_projection_and_run_concurrently(scan: &Scanner, score: &str) -> RecordBatch {
    let implicit = scan.try_into_batch().await.unwrap();
    assert!(implicit.schema().field_with_name(score).is_ok());

    let mut legacy = scan.clone();
    legacy.project(&["text", "id"]).unwrap();
    let mut explicit = scan.clone();
    explicit.project(&["text", "id", score]).unwrap();
    let mut opted_out = legacy.clone();
    opted_out.disable_scoring_autoprojection();

    let expected = explicit.try_into_batch().await.unwrap();
    assert_eq!(expected.schema().field(0).name(), "text");
    assert_eq!(expected.schema().field(1).name(), "id");
    assert_eq!(expected.schema().field(2).name(), score);
    assert_eq!(expected.schema().field(2).data_type(), &DataType::Float32);
    assert_eq!(
        opted_out.try_into_batch().await.unwrap(),
        expected.project(&[0, 1]).unwrap()
    );
    assert!(CAPTURE.messages.lock().unwrap().is_empty());

    // Filtering the target must leave the warning available for an enabled request.
    CAPTURE.enabled.store(false, Ordering::Relaxed);
    assert_eq!(legacy.try_into_batch().await.unwrap(), expected);
    CAPTURE.enabled.store(true, Ordering::Relaxed);

    let other = legacy.clone();
    let barrier = Arc::new(tokio::sync::Barrier::new(2));
    let other_barrier = barrier.clone();
    let concurrent = tokio::spawn(async move {
        other_barrier.wait().await;
        other.try_into_batch().await.unwrap()
    });
    barrier.wait().await;
    assert_eq!(legacy.try_into_batch().await.unwrap(), expected);
    assert_eq!(concurrent.await.unwrap(), expected);
    assert_eq!(legacy.try_into_batch().await.unwrap(), expected);
    expected
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scoring_autoprojection_warns_once_per_kind() {
    log::set_logger(&CAPTURE).unwrap();
    log::set_max_level(log::LevelFilter::Warn);
    CAPTURE.enabled.store(true, Ordering::Relaxed);
    let dataset = search_dataset().await;

    let mut vector = dataset.scan();
    vector
        .nearest("vec", &Float32Array::from(vec![0., 0.]), 2)
        .unwrap();
    let batch = check_projection_and_run_concurrently(&vector, "_distance").await;
    assert_eq!(batch["id"].as_primitive::<Int32Type>().values(), &[0, 1]);
    assert_eq!(
        batch["_distance"].as_primitive::<Float32Type>().values(),
        &[0., 4.]
    );

    let distance_messages = std::mem::take(&mut *CAPTURE.messages.lock().unwrap());

    let mut fts = dataset.scan();
    fts.full_text_search(FullTextSearchQuery::new("lance".into()))
        .unwrap();
    let batch = check_projection_and_run_concurrently(&fts, "_score").await;
    assert_eq!(batch["id"].as_primitive::<Int32Type>().values(), &[0]);
    assert!(batch["_score"].as_primitive::<Float32Type>().value(0) > 0.);

    let mut combined = vector.clone();
    combined
        .full_text_search(FullTextSearchQuery::new("lance".into()))
        .unwrap();
    let error = combined.try_into_batch().await.unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Cannot have both nearest and full text search")
    );

    let queries =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0., 0., 5., 0.]), 2)
            .unwrap();
    let mut batch_nearest = dataset.scan();
    batch_nearest
        .nearest("vec", &queries, 1)
        .unwrap()
        .project(&["id"])
        .unwrap();
    let batch = batch_nearest.try_into_batch().await.unwrap();
    assert_eq!(batch.schema().field(0).name(), "query_index");
    assert_eq!(
        batch["query_index"].as_primitive::<Int32Type>().values(),
        &[0, 1]
    );
    assert_eq!(batch["id"].as_primitive::<Int32Type>().values(), &[0, 2]);
    assert_eq!(
        batch["_distance"].as_primitive::<Float32Type>().values(),
        &[0., 0.]
    );

    let mut minhash = dataset.scan();
    minhash
        .minhash_search(MinHashQuery::new(TEXT, "text"))
        .unwrap()
        .limit(Some(1), None)
        .unwrap()
        .project(&["id"])
        .unwrap();
    let batch = minhash.try_into_batch().await.unwrap();
    assert_eq!(batch["id"].as_primitive::<Int32Type>().values(), &[0]);
    assert_eq!(
        batch["_distance"].as_primitive::<Float32Type>().values(),
        &[0.]
    );

    let score_messages = CAPTURE.messages.lock().unwrap();
    for (messages, score) in [
        (&distance_messages, "_distance"),
        (&*score_messages, "_score"),
    ] {
        assert_eq!(
            messages.len(),
            1,
            "expected one {score} WARN, got {messages:?}"
        );
        assert!(messages[0].contains(&format!("did not include `{score}`")));
        assert!(messages[0].contains("Call `disable_scoring_autoprojection`"));
    }
}
