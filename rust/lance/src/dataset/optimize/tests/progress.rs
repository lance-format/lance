// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use std::sync::Mutex;

#[tokio::test]
async fn test_compaction_reports_task_progress() {
    let dir = TempStrDir::default();
    let data = sample_data();
    let reader = RecordBatchIterator::new(vec![Ok(data.clone())], data.schema());
    let write_params = WriteParams {
        max_rows_per_file: 500,
        ..Default::default()
    };
    let mut dataset = Dataset::write(reader, &dir, Some(write_params))
        .await
        .unwrap();
    let options = CompactionOptions {
        target_rows_per_fragment: 2000,
        num_threads: Some(3),
        ..Default::default()
    };
    let plan = plan_compaction(&dataset, &options).await.unwrap();
    let total = plan.tasks.len();
    assert!(total > 1);
    let events = Arc::new(Mutex::new(Vec::new()));
    let sink = events.clone();
    let callback = move |event| sink.lock().unwrap().push(event);
    compact_files_with_progress(&mut dataset, options, None, &callback)
        .await
        .unwrap();
    let expected: Vec<_> = (0..=total)
        .map(|completed_tasks| CompactionProgress {
            completed_tasks,
            total_tasks: total,
        })
        .collect();
    assert_eq!(*events.lock().unwrap(), expected);
    assert_eq!(dataset.count_rows(None).await.unwrap(), data.num_rows());
}

#[tokio::test]
async fn test_compaction_reports_empty_plan() {
    let dir = TempStrDir::default();
    let data = sample_data();
    let reader = RecordBatchIterator::new(vec![Ok(data.clone())], data.schema());
    let mut dataset = Dataset::write(reader, &dir, None).await.unwrap();
    let version = dataset.manifest.version;
    let events = Arc::new(Mutex::new(Vec::new()));
    let sink = events.clone();
    let callback = move |event| sink.lock().unwrap().push(event);
    compact_files_with_progress(&mut dataset, Default::default(), None, &callback)
        .await
        .unwrap();
    assert_eq!(
        *events.lock().unwrap(),
        vec![CompactionProgress {
            completed_tasks: 0,
            total_tasks: 0,
        }]
    );
    assert_eq!(dataset.manifest.version, version);
}
