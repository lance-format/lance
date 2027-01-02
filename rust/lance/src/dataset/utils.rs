// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_schema::{Schema as ArrowSchema, SchemaRef as ArrowSchemaRef};
use datafusion::physical_plan::SendableRecordBatchStream as DataFusionRecordBatchStream;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter as DataFusionStreamAdapter;
use futures::{StreamExt, TryStreamExt};
use lance_arrow::dictionary::{DictionaryDeduplicator, holds_dictionary, trim_batch_dictionaries};
use lance_arrow::json::{convert_lance_json_to_arrow, has_json_fields, lance_json_to_arrow_json};
pub use lance_table_runtime::rowids::{CapturedRowIds, capture_unordered_rowids};
pub use lance_table_runtime::write::SchemaAdapter;

/// Drop the dictionary entries that the keys of a caller's batches do not address.
///
/// A join and the writer rebuild the rows, and arrow panics on a dictionary with
/// such entries.
pub fn trim_source_dictionaries(
    stream: DataFusionRecordBatchStream,
) -> DataFusionRecordBatchStream {
    let schema = stream.schema();
    let trimmed = stream.map_ok(trim_batch_dictionaries);
    Box::pin(DataFusionStreamAdapter::new(schema, trimmed))
}

fn requires_logical_conversion(schema: &ArrowSchemaRef) -> bool {
    schema.fields().iter().any(|field| has_json_fields(field))
}

/// Drop the dictionary entries that repeat another one, which older files store and which
/// operators that combine batches, such as a sort, add.
fn dedup_stream_dictionaries(stream: DataFusionRecordBatchStream) -> DataFusionRecordBatchStream {
    let schema = stream.schema();
    let mut fields = schema.fields().iter();
    if !fields.any(|field| holds_dictionary(field.data_type())) {
        return stream;
    }
    let mut dictionaries = DictionaryDeduplicator::default();
    let deduplicated = stream.map_ok(move |batch| dictionaries.dedup_batch(batch));
    Box::pin(DataFusionStreamAdapter::new(schema, deduplicated))
}

/// Convert a physical stream into a logical stream.
pub fn to_logical_stream(stream: DataFusionRecordBatchStream) -> DataFusionRecordBatchStream {
    let stream = dedup_stream_dictionaries(stream);
    if !requires_logical_conversion(&stream.schema()) {
        return stream;
    }

    let arrow_schema = stream.schema();
    let mut new_fields = Vec::with_capacity(arrow_schema.fields().len());
    for field in arrow_schema.fields() {
        if has_json_fields(field) {
            new_fields.push(lance_json_to_arrow_json(field));
        } else {
            new_fields.push(field.as_ref().clone());
        }
    }
    let converted_schema = Arc::new(ArrowSchema::new_with_metadata(
        new_fields,
        arrow_schema.metadata().clone(),
    ));

    let converted_stream = stream.map(move |batch_result| {
        batch_result.and_then(|batch| {
            convert_lance_json_to_arrow(&batch).map_err(|e| {
                datafusion::error::DataFusionError::ArrowError(
                    Box::new(arrow_schema::ArrowError::InvalidArgumentError(
                        e.to_string(),
                    )),
                    None,
                )
            })
        })
    });

    Box::pin(DataFusionStreamAdapter::new(
        converted_schema,
        converted_stream,
    ))
}
