// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! HashJoiner

use std::sync::Arc;

use crate::{Dataset, Error, Result};
use arrow_array::ArrayRef;
use arrow_array::{Array, RecordBatch, RecordBatchReader, new_null_array};
use arrow_buffer::NullBuffer;
use arrow_cast::display::{ArrayFormatter, FormatOptions};
use arrow_row::{OwnedRow, RowConverter, Rows, SortField};
use arrow_schema::{DataType as ArrowDataType, SchemaRef};
use arrow_select::interleave::interleave;
use dashmap::{DashMap, ReadOnlyView};
use futures::{StreamExt, TryStreamExt};
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use tokio::task;

/// `HashJoiner` does hash join on two datasets.
pub struct HashJoiner {
    index_map: ReadOnlyView<OwnedRow, (usize, usize)>,

    index_type: ArrowDataType,

    batches: Vec<RecordBatch>,

    out_schema: SchemaRef,

    /// Right-hand null masks per output column, computed once by [`Self::with_skip_null`].
    /// Empty when nulls overwrite left values; otherwise `None` for a column without
    /// right-hand nulls, else one entry per right batch (`None` if that batch has no nulls).
    skip_null_masks: Vec<Option<Arc<[Option<NullBuffer>]>>>,
}

/// Returns the top-level (logical) null mask of `array`, or `None` if it has no nulls.
pub(super) fn null_mask(array: &dyn Array) -> Option<NullBuffer> {
    array.logical_nulls().filter(|nulls| nulls.null_count() > 0)
}

/// Redirects every interleave index that selects a null source value to the same output row of
/// the fallback source, which must hold one row per output row.
///
/// `null_masks` holds one entry per source; the fallback source's entry is ignored.
pub(super) fn skip_null_indices(
    indices: &[(usize, usize)],
    fallback_index: usize,
    null_masks: &[Option<NullBuffer>],
) -> Vec<(usize, usize)> {
    indices
        .iter()
        .enumerate()
        .map(|(output_row, &(source_i, row_i))| {
            let is_null = source_i != fallback_index
                && null_masks[source_i]
                    .as_ref()
                    .is_some_and(|nulls| nulls.is_null(row_i));
            if is_null {
                (fallback_index, output_row)
            } else {
                (source_i, row_i)
            }
        })
        .collect()
}

/// Returns, per output row, whether `indices` selects a source other than the fallback, i.e.
/// whether the row is updated.
pub(super) fn updated_rows(indices: &[(usize, usize)], fallback_index: usize) -> Vec<bool> {
    indices
        .iter()
        .map(|&(source_i, _)| source_i != fallback_index)
        .collect()
}

fn column_to_rows(column: ArrayRef) -> Result<Rows> {
    let row_converter = RowConverter::new(vec![SortField::new(column.data_type().clone())])?;
    let rows = row_converter.convert_columns(&[column])?;
    Ok(rows)
}

impl HashJoiner {
    /// Create a new `HashJoiner`, building the hash index.
    ///
    /// Will run in parallel over batches using all available cores.
    /// Returns an input error if the right-side join column contains duplicate keys,
    /// including duplicate nulls.
    pub async fn try_new(reader: Box<dyn RecordBatchReader + Send>, on: &str) -> Result<Self> {
        Self::try_new_impl(reader, on, true).await
    }

    /// Create a new `HashJoiner` that permits duplicate right-side keys.
    ///
    /// When a key occurs more than once, which matching row is selected is
    /// undefined. This is used by the fragment update path, whose low-level
    /// contract permits duplicates; merge-insert keeps the stricter
    /// [`Self::try_new`] behavior.
    pub(crate) async fn try_new_allow_duplicates(
        reader: Box<dyn RecordBatchReader + Send>,
        on: &str,
    ) -> Result<Self> {
        Self::try_new_impl(reader, on, false).await
    }

    async fn try_new_impl(
        reader: Box<dyn RecordBatchReader + Send>,
        on: &str,
        reject_duplicates: bool,
    ) -> Result<Self> {
        // Check column exist
        let schema = reader.schema();
        schema.field_with_name(on)?;
        let keep_indices: Vec<usize> = schema
            .fields()
            .iter()
            .enumerate()
            .filter_map(|(i, field)| if field.name() == on { None } else { Some(i) })
            .collect();
        if keep_indices.is_empty() {
            return Err(Error::invalid_input(format!(
                "The right side has no columns besides the join key '{on}', so there is nothing to merge"
            )));
        }

        // Hold all data in memory for simple implementation. Can do external sort later.
        // This is a blocking operation, so we'll run it in a separate thread.
        let batches = tokio::task::spawn_blocking(|| {
            reader.collect::<std::result::Result<Vec<RecordBatch>, _>>()
        })
        .await
        .unwrap()?;
        if batches.is_empty() {
            return Err(Error::invalid_input("HashJoiner: No data".to_string()));
        };

        let map = DashMap::new();

        let out_schema: Arc<arrow_schema::Schema> = Arc::new(schema.project(&keep_indices)?);
        let right_batches = batches
            .iter()
            .map(|batch| {
                let mut columns = Vec::with_capacity(keep_indices.len());
                for i in &keep_indices {
                    columns.push(batch.column(*i).clone());
                }
                RecordBatch::try_new(out_schema.clone(), columns).unwrap()
            })
            .collect::<Vec<_>>();

        let map = Arc::new(map);

        futures::stream::iter(batches.iter().enumerate().map(Ok::<_, Error>))
            .try_for_each_concurrent(get_num_compute_intensive_cpus(), |(batch_i, batch)| {
                // A clone of map we can send to a new thread
                let map = map.clone();
                async move {
                    let column = batch[on].clone();
                    let on = on.to_owned();
                    let task_result = task::spawn_blocking(move || {
                        let rows = column_to_rows(column.clone())?;
                        for (row_i, row) in rows.iter().enumerate() {
                            if map.insert(row.owned(), (batch_i, row_i)).is_some()
                                && reject_duplicates
                            {
                                let options = FormatOptions::default().with_null("NULL");
                                let formatter = ArrayFormatter::try_new(column.as_ref(), &options)?;
                                let key = formatter.value(row_i);
                                return Err(Error::invalid_input(format!(
                                    "Duplicate right-side join key in column '{on}': {key} \
                                     (batch {batch_i}, row {row_i}). Right-side join keys must be unique."
                                )));
                            }
                        }
                        Ok(())
                    })
                    .await;
                    match task_result {
                        Ok(Ok(_)) => Ok(()),
                        Ok(Err(err)) => Err(err),
                        Err(err) => Err(Error::invalid_input(format!("HashJoiner: {}", err))),
                    }
                }
            })
            .await?;

        let map = Arc::try_unwrap(map)
            .expect("HashJoiner: No remaining tasks should still be referencing map.");
        let index_type = batches[0]
            .schema()
            .field_with_name(on)
            .unwrap()
            .data_type()
            .clone();
        Ok(Self {
            index_map: map.into_read_only(),
            index_type,
            batches: right_batches,
            out_schema,
            skip_null_masks: Vec::new(),
        })
    }

    /// Makes [`Self::collect_with_fallback`] keep the left value for a matched row whose
    /// right-hand value is null. Only top-level (logical) nulls are considered.
    pub(super) fn with_skip_null(mut self, skip_null: bool) -> Self {
        // The right side never changes, so the masks are computed once instead of per left batch.
        self.skip_null_masks = if skip_null {
            (0..self.out_schema.fields().len())
                .map(|column_i| {
                    let masks = self
                        .batches
                        .iter()
                        .map(|batch| null_mask(batch.column(column_i)))
                        .collect::<Arc<[_]>>();
                    masks.iter().any(Option::is_some).then_some(masks)
                })
                .collect()
        } else {
            Vec::new()
        };
        self
    }

    /// Returns the schema of data yielded by `collect()`.
    ///
    /// This excludes the index column on the right-hand side.
    pub fn out_schema(&self) -> &SchemaRef {
        &self.out_schema
    }

    /// Collecting the data using the index column from left table.
    ///
    /// Will run in parallel over columns using all available cores.
    pub(super) async fn collect(
        &self,
        dataset: &Dataset,
        index_column: ArrayRef,
    ) -> Result<RecordBatch> {
        if index_column.data_type() != &self.index_type {
            return Err(Error::invalid_input(format!(
                "Index column type mismatch: expected {}, got {}",
                self.index_type,
                index_column.data_type()
            )));
        }

        // Index to use for null values
        let null_index = self.batches.len();

        // Indices are a pair of (batch_i, row_i). We'll add a null batch at the
        // end with one null element, and that's what we resolve when no match is
        // found.
        let indices = column_to_rows(index_column)?
            .into_iter()
            .map(|row| {
                self.index_map
                    .get(&row.owned())
                    .map(|(batch_i, row_i)| (*batch_i, *row_i))
                    .unwrap_or((null_index, 0))
            })
            .collect::<Vec<_>>();
        let indices = Arc::new(indices);

        // Do this in parallel over the columns
        let columns = futures::stream::iter(0..self.batches[0].num_columns())
            .map(|column_i| {
                // Use interleave to get the data
                // https://docs.rs/arrow/40.0.0/arrow/compute/kernels/interleave/fn.interleave.html
                // To handle nulls, we'll add an extra null array at the end
                let mut arrays = Vec::with_capacity(self.batches.len() + 1);
                for batch in &self.batches {
                    arrays.push(batch.column(column_i).clone());
                }
                arrays.push(Arc::new(new_null_array(arrays[0].data_type(), 1)));

                let column_name = self.batches[0].schema().field(column_i).name().clone();

                // Clone of indices we can send to a new thread
                let indices = indices.clone();

                async move {
                    let task_result = task::spawn_blocking(move || {
                        let array_refs = arrays.iter().map(|x| x.as_ref()).collect::<Vec<_>>();
                        interleave(array_refs.as_ref(), indices.as_ref())
                            .map_err(|err| Error::invalid_input(format!("HashJoiner: {}", err)))
                    })
                    .await;
                    match task_result {
                        Ok(Ok(array)) => {
                            Self::check_lance_support_null(&column_name, &array, dataset)?;
                            Ok(array)
                        }
                        Ok(Err(err)) => Err(err),
                        Err(err) => Err(Error::io(format!("HashJoiner: {}", err))),
                    }
                }
            })
            .buffered(get_num_compute_intensive_cpus())
            .try_collect::<Vec<_>>()
            .await?;

        Ok(RecordBatch::try_new(self.batches[0].schema(), columns)?)
    }

    pub fn check_lance_support_null(
        column_name: &str,
        array: &ArrayRef,
        dataset: &Dataset,
    ) -> Result<()> {
        super::versions::validate_nulls(
            dataset.manifest().data_storage_format.lance_file_format(),
            column_name,
            array.data_type(),
            array.null_count() > 0,
        )
    }

    /// Collecting the data using the index column from left table,
    /// invalid join column values in left table will be filled with origin values in left table
    ///
    /// With [`Self::with_skip_null`], a matched row whose right-hand value is null also keeps
    /// the left value.
    ///
    /// Also returns the rows updated in each column. `None` means every matched row is updated
    /// in every column. Otherwise there is one entry per column: `Some(rows)` marks the rows that
    /// take a right-hand value, and `None` means the column updates every matched row.
    ///
    /// Will run in parallel over columns using all available cores.
    pub(super) async fn collect_with_fallback(
        &self,
        left_batch: &RecordBatch,
        index_column: ArrayRef,
        dataset: &Dataset,
    ) -> Result<(RecordBatch, Option<Vec<Option<Vec<bool>>>>)> {
        if index_column.data_type() != &self.index_type {
            return Err(Error::invalid_input(format!(
                "Index column type mismatch: expected {}, got {}",
                self.index_type,
                index_column.data_type()
            )));
        }
        // Index to use for fall back to left table values
        let left_batch_index = self.batches.len();
        // Indices are a pair of (batch_i, row_i). We'll add values in the left table at the end,
        // and when no match is found we fall back to left table values.
        let indices = column_to_rows(index_column)?
            .into_iter()
            .enumerate()
            .map(|(left_rowi, row)| {
                self.index_map
                    .get(&row.owned())
                    .map(|(batch_i, row_i)| (*batch_i, *row_i))
                    .unwrap_or((left_batch_index, left_rowi))
            })
            .collect::<Vec<_>>();
        let indices = Arc::new(indices);
        // Do this in parallel over the columns
        let columns = futures::stream::iter(0..self.batches[0].num_columns())
            .map(|column_i| {
                // Use interleave to get the data
                // https://docs.rs/arrow/40.0.0/arrow/compute/kernels/interleave/fn.interleave.html
                // To handle nulls, we'll add an extra null array at the end
                let mut arrays = Vec::with_capacity(self.batches.len() + 1);
                for batch in &self.batches {
                    arrays.push(batch.column(column_i).clone());
                }
                arrays.push(left_batch.column(column_i).clone());
                let column_name = self.batches[0].schema().field(column_i).name().clone();
                // Only columns with right-hand nulls need their own indices; the rest share `indices`.
                let null_masks = self.skip_null_masks.get(column_i).cloned().flatten();
                // Clone of indices we can send to a new thread
                let indices = indices.clone();
                async move {
                    let task_result = task::spawn_blocking(move || {
                        // Selecting the left row in the indices materializes each column once,
                        // instead of interleaving nulls and patching them afterwards.
                        let column_indices = null_masks.map(|null_masks| {
                            skip_null_indices(&indices, left_batch_index, &null_masks)
                        });
                        let array_refs = arrays.iter().map(|x| x.as_ref()).collect::<Vec<_>>();
                        let array = interleave(
                            array_refs.as_ref(),
                            column_indices.as_deref().unwrap_or(&indices),
                        )
                        .map_err(|err| Error::invalid_input(format!("HashJoiner: {}", err)))?;
                        let column_updated_rows = column_indices
                            .map(|column_indices| updated_rows(&column_indices, left_batch_index));
                        Ok((array, column_updated_rows))
                    })
                    .await;
                    match task_result {
                        Ok(Ok((array, column_updated_rows))) => {
                            Self::check_lance_support_null(&column_name, &array, dataset)?;
                            Ok((array, column_updated_rows))
                        }
                        Ok(Err(err)) => Err(err),
                        Err(err) => Err(Error::invalid_input(format!("HashJoiner: {}", err))),
                    }
                }
            })
            .buffered(get_num_compute_intensive_cpus())
            .try_collect::<Vec<_>>()
            .await?;
        let (columns, updated_rows_each_column): (Vec<_>, Vec<_>) = columns.into_iter().unzip();
        let updated_rows_each_column = updated_rows_each_column
            .iter()
            .any(Option::is_some)
            .then_some(updated_rows_each_column);
        Ok((
            RecordBatch::try_new(self.batches[0].schema(), columns)?,
            updated_rows_each_column,
        ))
    }

    /// Returns `true` for each row where [collect_with_fallback] would take values from the
    /// right-hand stream (hash hit); `false` where it falls back to the left batch row.
    pub(super) fn matched_join_rows(&self, index_column: ArrayRef) -> Result<Vec<bool>> {
        let rows = column_to_rows(index_column)?;
        Ok(rows
            .iter()
            .map(|row| self.index_map.get(&row.owned()).is_some())
            .collect())
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    use arrow_array::{Int32Array, RecordBatchIterator, StringArray, UInt32Array};
    use arrow_schema::{DataType, Field, Schema};
    use lance_core::utils::tempfile::TempDir;

    async fn create_dataset() -> Dataset {
        let uri = TempDir::default().path_str();
        let schema = Arc::new(Schema::new(vec![Field::new("i", DataType::Int32, true)]));
        let batches = RecordBatchIterator::new(std::iter::empty().map(Ok), schema.clone());
        Dataset::write(batches, &uri, None).await.unwrap();

        Dataset::open(&uri).await.unwrap()
    }

    #[test]
    fn test_null_validation_is_selected_by_exact_version() {
        use lance_file::version::ConcreteFileVersion;

        assert!(
            super::super::versions::validate_nulls(
                ConcreteFileVersion::V1,
                "i",
                &DataType::Int32,
                true,
            )
            .is_err()
        );
        assert!(
            super::super::versions::validate_nulls(
                ConcreteFileVersion::V1,
                "s",
                &DataType::Utf8,
                true,
            )
            .is_ok()
        );
        assert!(
            super::super::versions::validate_nulls(
                ConcreteFileVersion::V2_0,
                "st",
                &DataType::Struct(arrow_schema::Fields::empty()),
                true,
            )
            .is_err()
        );
        assert!(
            super::super::versions::validate_nulls(
                ConcreteFileVersion::V2_1,
                "st",
                &DataType::Struct(arrow_schema::Fields::empty()),
                true,
            )
            .is_ok()
        );
        assert!(
            super::super::versions::validate_nulls(
                ConcreteFileVersion::V1,
                "i",
                &DataType::Int32,
                false,
            )
            .is_ok()
        );
    }

    #[tokio::test]
    async fn test_joiner_collect() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("i", DataType::Int32, true),
            Field::new("s", DataType::Utf8, true),
        ]));

        let batches: Vec<RecordBatch> = (0..5)
            .map(|v| {
                let values = (v * 10..v * 10 + 10).collect::<Vec<_>>();
                RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(Int32Array::from_iter(values.iter().copied())),
                        Arc::new(StringArray::from_iter_values(
                            values.iter().map(|v| format!("str_{}", v)),
                        )),
                    ],
                )
                .unwrap()
            })
            .collect();
        let batches: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(
            batches.into_iter().map(Ok),
            schema.clone(),
        ));
        let joiner = HashJoiner::try_new(batches, "i").await.unwrap();

        let dataset = create_dataset().await;

        let indices = Arc::new(Int32Array::from_iter(&[
            Some(15),
            None,
            Some(10),
            Some(0),
            None,
            None,
            Some(22),
            Some(11111), // not found
        ]));
        let results = joiner.collect(&dataset, indices).await.unwrap();

        assert_eq!(
            results.column_by_name("s").unwrap().as_ref(),
            &StringArray::from(vec![
                Some("str_15"),
                None,
                Some("str_10"),
                Some("str_0"),
                None,
                None,
                Some("str_22"),
                None // 11111 not found
            ])
        );

        assert_eq!(results.num_columns(), 1);
    }

    #[tokio::test]
    async fn test_matched_join_rows() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("i", DataType::Int32, true),
            Field::new("s", DataType::Utf8, true),
        ]));

        let batches: Vec<RecordBatch> = (0..2)
            .map(|v| {
                let values = (v * 10..v * 10 + 10).collect::<Vec<_>>();
                RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(Int32Array::from_iter(values.iter().copied())),
                        Arc::new(StringArray::from_iter_values(
                            values.iter().map(|val| format!("str_{}", val)),
                        )),
                    ],
                )
                .unwrap()
            })
            .collect();
        let reader: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(
            batches.into_iter().map(Ok),
            schema,
        ));
        let joiner = HashJoiner::try_new(reader, "i").await.unwrap();

        let index = Arc::new(Int32Array::from(vec![
            Some(5),  // present in first RHS batch
            Some(15), // present in second RHS batch
            Some(99), // absent from RHS
            None,     // null join key — no RHS entry
        ]));
        let matched = joiner.matched_join_rows(index).unwrap();
        assert_eq!(matched, vec![true, true, false, false]);
    }

    #[tokio::test]
    async fn test_reject_invalid() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("i", DataType::Int32, true),
            Field::new("s", DataType::Utf8, true),
        ]));

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(StringArray::from(vec!["a", "b"])),
            ],
        )
        .unwrap();
        let batches: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(
            vec![batch].into_iter().map(Ok),
            schema.clone(),
        ));

        let joiner = HashJoiner::try_new(batches, "i").await.unwrap();

        let dataset = create_dataset().await;

        // Wrong type: was Int32, passing UInt32.
        let indices = Arc::new(UInt32Array::from_iter(&[Some(15)]));
        let result = joiner.collect(&dataset, indices).await;
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("Index column type mismatch: expected Int32, got UInt32")
        );
    }
}
