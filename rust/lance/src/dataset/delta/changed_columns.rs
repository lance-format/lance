// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::{BooleanArray, RecordBatch, UInt32Array, UInt64Array};
use arrow_schema::DataType;
use datafusion::error::DataFusionError;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::TryStreamExt;
use lance_core::datatypes::format_field_path_minimal;
use lance_core::{Error, ROW_ID};
use lance_io::stream::RecordBatchStream;

use super::{DatasetDelta, DeltaScanOptions, RowChange};
use crate::Result;
use crate::dataset::{MissingRowPolicy, ProjectionRequest, scanner::DatasetRecordBatchStream};

impl DatasetDelta {
    /// Filter updated-row candidates by net changes to selected column values.
    /// Unlike selecting output columns, the comparison reads the same columns
    /// at both endpoints by stable row id. Updates reverted by the end of the
    /// range are omitted; candidates absent at the beginning are retained.
    /// This filters the ordinary updated-row feed, not inserts or deletions.
    /// Comparison columns must be nonempty, distinct top-level user columns
    /// with matching scalar types at both endpoints (numeric, boolean, or
    /// string/binary); Blob columns are not supported. Equality is null-safe and follows Arrow comparison
    /// semantics, including total ordering of floats. Output projection is
    /// independent. Comparison takes read only selected values in each batch.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use lance::dataset::delta::DeltaScanOptions;
    /// # async fn example(dataset: &Dataset, previous_version: u64) -> Result<()> {
    /// let delta = dataset.delta().compared_against_version(previous_version).build()?;
    /// let options = DeltaScanOptions::default().with_columns(["id", "text"]);
    /// let changed = delta.get_updated_rows_with_changed_columns(&["text"], &options).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn get_updated_rows_with_changed_columns(
        &self,
        changed_columns: &[impl AsRef<str>],
        options: &DeltaScanOptions,
    ) -> Result<DatasetRecordBatchStream> {
        let (begin_version, end_version) = self.resolve_range().await?;
        let candidates = self
            .scan_rows_in_range(RowChange::Updated, options, begin_version, end_version)
            .await?;
        let end = Arc::new(
            if end_version == 0 || end_version == self.base_dataset.version().version {
                self.base_dataset.clone()
            } else {
                self.base_dataset.checkout_version(end_version).await?
            },
        );
        let begin = if begin_version == 0 {
            None
        } else if begin_version == end_version {
            Some(end.clone())
        } else {
            Some(Arc::new(
                self.base_dataset.checkout_version(begin_version).await?,
            ))
        };
        if changed_columns.is_empty() {
            return Err(Error::invalid_input("changed columns must not be empty"));
        }
        let mut names = HashSet::with_capacity(changed_columns.len());
        let mut columns = Vec::with_capacity(changed_columns.len());
        for column in changed_columns {
            let name = column.as_ref();
            if !names.insert(name) {
                return Err(Error::invalid_input(format!(
                    "duplicate changed column: {name}"
                )));
            }
            let field = end
                .schema()
                .fields
                .iter()
                .find(|f| f.name == name)
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "changed column {name:?} is not a top-level field at version {end_version}"
                    ))
                })?;
            let ty = field.data_type();
            // Takes return descriptors, not contents, for Blob columns.
            if field.is_blob()
                || !(ty.is_numeric()
                    || matches!(
                        ty,
                        DataType::Boolean
                            | DataType::Utf8
                            | DataType::LargeUtf8
                            | DataType::Binary
                            | DataType::LargeBinary
                            | DataType::FixedSizeBinary(_)
                    ))
            {
                return Err(Error::invalid_input(format!(
                    "unsupported changed column {name:?} type {ty}"
                )));
            }
            if let Some(begin) = &begin {
                let old = begin.schema().fields.iter().find(|f| f.name == name);
                if !old.is_some_and(|f| f.data_type() == ty && !f.is_blob()) {
                    return Err(Error::invalid_input(format!(
                        "changed column {name:?} must have type {ty} at version {begin_version}"
                    )));
                }
            }
            columns.push(name.to_owned());
        }
        let Some(begin) = begin else {
            return Ok(candidates);
        };
        // Projections parse field paths, so quote the literal names.
        let mut take_columns = columns
            .iter()
            .map(|name| format_field_path_minimal(&[name]))
            .collect::<Vec<_>>();
        take_columns.push(ROW_ID.to_owned());
        let before = ProjectionRequest::try_from_columns(&take_columns, begin.schema())?;
        let after = ProjectionRequest::try_from_columns(&take_columns, end.schema())?;
        let schema = candidates.schema();
        let stream = candidates
            .and_then(move |batch| {
                let begin = begin.clone();
                let end = end.clone();
                let before = before.clone();
                let after = after.clone();
                let columns = columns.clone();
                async move {
                    if batch.num_rows() == 0 {
                        return Ok(batch);
                    }
                    let ids = batch_row_ids(&batch)?;
                    let (old, new) =
                        tokio::try_join!(begin.take_rows(ids.values(), before), async {
                            end.take_builder(ids.values(), after)?
                                .with_missing_row_policy(MissingRowPolicy::Error)
                                .execute()
                                .await
                        },)?;
                    let mask = changed_mask(&old, &new, ids, &columns)?;
                    Ok(arrow_select::filter::filter_record_batch(&batch, &mask)?)
                }
            })
            .map_err(DataFusionError::from);
        Ok(DatasetRecordBatchStream::new(Box::pin(
            RecordBatchStreamAdapter::new(schema, stream),
        )))
    }
}

fn batch_row_ids(batch: &RecordBatch) -> Result<&UInt64Array> {
    batch
        .column_by_name(ROW_ID)
        .and_then(|ids| ids.as_any().downcast_ref::<UInt64Array>())
        .ok_or_else(|| Error::internal("updated-row comparison is missing stable row ids"))
}

fn changed_mask(
    old: &RecordBatch,
    new: &RecordBatch,
    ids: &UInt64Array,
    columns: &[String],
) -> Result<BooleanArray> {
    let old_ids = batch_row_ids(old)?;
    let positions: HashMap<_, _> = old_ids
        .values()
        .iter()
        .enumerate()
        .map(|(index, id)| (*id, index))
        .collect();
    let indices = UInt32Array::from(
        ids.values()
            .iter()
            .map(|id| positions.get(id).map(|pos| u32::try_from(*pos)).transpose())
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| Error::internal("changed-column batch exceeds u32 row count"))?,
    );
    let mut changed = BooleanArray::from(
        ids.values()
            .iter()
            .map(|id| !positions.contains_key(id))
            .collect::<Vec<_>>(),
    );
    for column in columns {
        let old_column = old.column_by_name(column).ok_or_else(|| {
            Error::internal(format!("missing beginning comparison column {column}"))
        })?;
        let new_column = new
            .column_by_name(column)
            .ok_or_else(|| Error::internal(format!("missing ending comparison column {column}")))?;
        let aligned = arrow_select::take::take(old_column.as_ref(), &indices, None)?;
        let distinct = arrow_ord::cmp::distinct(&aligned, new_column)?;
        changed = arrow::compute::or(&changed, &distinct)?;
    }
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::record_batch;

    #[test]
    fn test_compare_missing_null_and_multiple_columns() {
        let old = record_batch!(
            ("_rowid", UInt64, [3, 1, 4, 2]),
            ("text", Utf8, [Some("old"), None, Some("equal"), None]),
            ("flag", Boolean, [false, true, false, true])
        )
        .unwrap();
        let new = record_batch!(
            ("_rowid", UInt64, [1, 2, 3, 4, 5]),
            (
                "text",
                Utf8,
                [None, Some("new"), Some("old"), Some("equal"), None]
            ),
            ("flag", Boolean, [true, true, true, false, false])
        )
        .unwrap();
        let mask = changed_mask(
            &old,
            &new,
            batch_row_ids(&new).unwrap(),
            &["text".into(), "flag".into()],
        )
        .unwrap();
        assert_eq!(
            mask,
            BooleanArray::from(vec![false, true, true, false, true])
        );
    }
}
