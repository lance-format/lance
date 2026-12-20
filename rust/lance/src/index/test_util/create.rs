// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Create test fixtures shared by unit tests and the `index_suite`
//! integration target.

use std::sync::Arc;

use arrow_array::{Int32Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};

pub fn create_text_batch(start: i32, end: i32) -> RecordBatch {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("text", DataType::Utf8, false),
    ]));
    let texts = (start..end)
        .map(|i| match i % 3 {
            0 => format!("document {} with some text content", i),
            1 => format!("another document {} containing different words", i),
            _ => format!("text sample {} for testing inverted index", i),
        })
        .collect::<Vec<_>>();

    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from_iter_values(start..end)),
            Arc::new(StringArray::from_iter_values(texts)),
        ],
    )
    .unwrap()
}
