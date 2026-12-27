// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! B-10: staged transactions are refused on a B-layout table, before any
//! staged state or file is created. L0 staged behavior is covered by the rest
//! of this suite.

use super::*;
use crate::dataset::ColumnGroupMode;
use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};

async fn grouped_dataset(uri: &str) -> Dataset {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("a", DataType::Int32, true),
        ArrowField::new("b", DataType::Int32, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..4)) as ArrayRef,
            Arc::new(Int32Array::from_iter_values(10..14)) as ArrayRef,
        ],
    )
    .unwrap();
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        uri,
        Some(WriteParams {
            column_groups: ColumnGroupMode::Fixed(2),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

fn object_count(root: &std::path::Path) -> usize {
    fn walk(path: &std::path::Path, count: &mut usize) {
        let Ok(entries) = std::fs::read_dir(path) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, count);
            } else {
                *count += 1;
            }
        }
    }
    let mut count = 0;
    walk(root, &mut count);
    count
}

#[tokio::test]
async fn staged_transactions_are_rejected_on_a_grouped_dataset() {
    let dir = TempStrDir::default();
    let dataset = grouped_dataset(dir.as_str()).await;
    assert!(
        dataset.manifest.has_column_groups(),
        "fixture must be a B-layout table"
    );
    let before = object_count(std::path::Path::new(dir.as_str()));

    let error = dataset
        .begin_experimental_transaction()
        .await
        .err()
        .expect("a B-layout table refuses staged transactions");
    assert!(matches!(error, Error::NotSupported { .. }), "{error}");
    assert!(error.to_string().contains("column-group"), "{error}");

    // Refused before loading indices, staging anything or writing a file.
    assert_eq!(object_count(std::path::Path::new(dir.as_str())), before);
    assert!(!std::path::Path::new(dir.as_str()).join("_staged").exists());
}
