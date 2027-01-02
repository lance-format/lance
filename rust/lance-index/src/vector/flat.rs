// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Flat Vector Index.
//!

use std::sync::Arc;

use arrow::{array::AsArray, buffer::NullBuffer};
use arrow_array::{Array, ArrayRef, Float32Array, RecordBatch, make_array};
use arrow_schema::{DataType, Field as ArrowField};
use lance_arrow::*;
use lance_core::{Error, ROW_ID, Result};
use lance_linalg::distance::DistanceType;
use tracing::instrument;

use super::DIST_COL;

pub mod index;
pub(crate) mod pairwise;
pub mod storage;
pub mod transform;

fn distance_field() -> ArrowField {
    ArrowField::new(DIST_COL, DataType::Float32, true)
}

/// Get a column from a RecordBatch, supporting nested field paths.
///
/// This function handles:
/// - Simple column names: "column"
/// - Nested paths: "parent.child" or "parent.child.grandchild"
/// - Backtick-escaped field names: "parent.`field.with.dots`"
fn get_column_from_batch(
    batch: &RecordBatch,
    column: &str,
) -> Result<(ArrayRef, Option<NullBuffer>)> {
    // Try to get the column directly first (fast path for simple columns)
    if let Some(col) = batch.column_by_name(column) {
        return Ok((col.clone(), None));
    }

    // Parse the field path using Lance's field path parsing logic
    // This properly handles backtick-escaped field names
    let parts = lance_core::datatypes::parse_field_path(column)
        .map_err(|e| Error::schema(format!("Failed to parse field path '{}': {}", column, e)))?;

    if parts.is_empty() {
        return Err(Error::schema(format!(
            "Invalid empty field path: {}",
            column
        )));
    }

    // Get the root column
    let mut current_array: ArrayRef = batch
        .column_by_name(&parts[0])
        .ok_or_else(|| {
            Error::schema(format!(
                "Column '{}' does not exist in batch (looking for root field '{}')",
                column, parts[0]
            ))
        })?
        .clone();

    // Preserve nulls from every ancestor, since a null struct may contain
    // physically valid child values.
    let mut parent_validity = None;
    for part in &parts[1..] {
        let struct_array = current_array
            .as_any()
            .downcast_ref::<arrow_array::StructArray>()
            .ok_or_else(|| {
                Error::schema(format!(
                    "Cannot access nested field '{}' in column '{}': parent is not a struct",
                    part, column
                ))
            })?;

        parent_validity = NullBuffer::union(parent_validity.as_ref(), struct_array.nulls());
        current_array = struct_array
            .column_by_name(part)
            .ok_or_else(|| {
                Error::schema(format!(
                    "Nested field '{}' does not exist in column '{}'",
                    part, column
                ))
            })?
            .clone();
    }

    Ok((current_array, parent_validity))
}

#[instrument(level = "debug", skip_all)]
pub async fn compute_distance(
    key: ArrayRef,
    dt: DistanceType,
    column: &str,
    mut batch: RecordBatch,
) -> Result<RecordBatch> {
    if batch.column_by_name(DIST_COL).is_some() {
        // Ignore the distance calculated from inner vector index.
        batch = batch.drop_column(DIST_COL)?;
    }

    let (vectors, parent_validity) = get_column_from_batch(&batch, column)?;

    let validity_buffer = NullBuffer::union(parent_validity.as_ref(), vectors.nulls());
    let validity_buffer = if let Some(rowids) = batch.column_by_name(ROW_ID) {
        NullBuffer::union(rowids.nulls(), validity_buffer.as_ref())
    } else {
        validity_buffer
    };

    tokio::task::spawn_blocking(move || {
        // A selection vector may have been applied to _rowid column, so we need to
        // push that onto vectors if possible.

        let vectors = vectors
            .into_data()
            .into_builder()
            .nulls(validity_buffer)
            .build()
            .map(make_array)?;
        let distances = match vectors.data_type() {
            DataType::FixedSizeList(_, _) => {
                let vectors = vectors.as_fixed_size_list();
                Arc::new(dt.batch(key.as_ref(), vectors)?) as ArrayRef
            }
            DataType::List(_) => {
                let vectors = vectors.as_list();
                let dists = dt.multivec(key.as_ref(), vectors)?;
                Arc::new(Float32Array::from(dists))
            }
            _ => {
                unreachable!()
            }
        };

        batch
            .try_with_column(distance_field(), distances)
            .map_err(|e| Error::execution(format!("Failed to adding distance column: {}", e)))
    })
    .await?
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::buffer::OffsetBuffer;
    use arrow_array::types::{Float32Type, UInt8Type};
    use arrow_array::{FixedSizeListArray, ListArray, StructArray, UInt8Array, UInt64Array};

    #[tokio::test]
    async fn nested_vector_distance_respects_ancestor_nulls() {
        let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            [
                Some([Some(8.0), Some(8.0)]),
                Some([Some(0.0), Some(0.0)]),
                Some([Some(0.0), Some(0.0)]),
                None,
                Some([Some(0.0), Some(0.0)]),
                Some([Some(1.0), Some(2.0)]),
                Some([Some(8.0), Some(8.0)]),
            ],
            2,
        );
        for multivector in [false, true] {
            let vectors: ArrayRef = if multivector {
                Arc::new(ListArray::new(
                    Arc::new(ArrowField::new("item", vectors.data_type().clone(), true)),
                    OffsetBuffer::from_lengths([1; 7]),
                    Arc::new(vectors.clone()),
                    vectors.nulls().cloned(),
                ))
            } else {
                Arc::new(vectors.clone())
            };
            let inner = StructArray::new(
                vec![Arc::new(ArrowField::new(
                    "vector",
                    vectors.data_type().clone(),
                    true,
                ))]
                .into(),
                vec![vectors],
                Some(NullBuffer::from(vec![
                    true, true, false, true, true, true, true,
                ])),
            );
            let outer = StructArray::new(
                vec![Arc::new(ArrowField::new(
                    "inner",
                    inner.data_type().clone(),
                    true,
                ))]
                .into(),
                vec![Arc::new(inner)],
                Some(NullBuffer::from(vec![
                    true, false, true, true, true, true, true,
                ])),
            );
            let batch = RecordBatch::try_from_iter([
                ("outer", Arc::new(outer) as ArrayRef),
                (
                    ROW_ID,
                    Arc::new(UInt64Array::from(vec![
                        Some(0),
                        Some(1),
                        Some(2),
                        Some(3),
                        None,
                        Some(5),
                        Some(6),
                    ])) as ArrayRef,
                ),
            ])
            .unwrap()
            .slice(1, 5);

            let result = compute_distance(
                Arc::new(Float32Array::from(vec![0.0, 0.0])),
                DistanceType::L2,
                "outer.inner.vector",
                batch,
            )
            .await
            .unwrap();
            let distances = result[DIST_COL].as_primitive::<Float32Type>();
            if multivector {
                assert_eq!(distances.null_count(), 0);
                assert!(distances.values()[..4].iter().all(|value| value.is_nan()));
                assert_eq!(distances.value(4), 5.0);
            } else {
                assert_eq!(
                    distances.iter().collect::<Vec<_>>(),
                    vec![None, None, None, None, Some(5.0)]
                );
            }
        }
    }

    #[tokio::test]
    async fn hamming_distance_keeps_sliced_vector_validity() {
        let vectors = FixedSizeListArray::from_iter_primitive::<UInt8Type, _, _>(
            [
                Some([Some(255); 8]),
                None,
                Some([Some(0); 8]),
                Some([Some(128); 8]),
                None,
                Some([Some(255); 8]),
                Some([Some(1); 8]),
            ],
            8,
        );
        for masked in [false, true] {
            let row_ids = UInt64Array::from_iter(
                (0..7).map(|id| if masked && id == 5 { None } else { Some(id) }),
            );
            let batch = RecordBatch::try_from_iter([
                ("vector", Arc::new(vectors.clone()) as ArrayRef),
                (ROW_ID, Arc::new(row_ids) as ArrayRef),
            ])
            .unwrap()
            .slice(1, 6);
            let result = compute_distance(
                Arc::new(UInt8Array::from(vec![0; 8])),
                DistanceType::Hamming,
                "vector",
                batch,
            )
            .await
            .unwrap();

            let hits: Vec<_> = result[ROW_ID]
                .as_primitive::<arrow_array::types::UInt64Type>()
                .iter()
                .zip(
                    result[DIST_COL]
                        .as_primitive::<arrow_array::types::Float32Type>()
                        .iter(),
                )
                .filter_map(|(id, distance)| id.zip(distance))
                .collect();
            let mut expected = vec![(2, 0.0), (3, 8.0)];
            if !masked {
                expected.push((5, 64.0));
            }
            expected.push((6, 8.0));
            assert_eq!(hits, expected);
        }
    }
}
