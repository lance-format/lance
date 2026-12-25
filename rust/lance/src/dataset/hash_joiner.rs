// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! HashJoiner

use std::sync::Arc;

use super::update_join::skip_null::{interleave_column_skipping_nulls, null_mask};
use crate::{Dataset, Error, Result};
use arrow_array::ArrayRef;
use arrow_array::{Array, RecordBatch, RecordBatchReader, new_null_array};
use arrow_buffer::NullBuffer;
use arrow_cast::display::{ArrayFormatter, FormatOptions};
use arrow_row::{RowConverter, Rows, SortField};
use arrow_schema::{DataType as ArrowDataType, SchemaRef};
use arrow_select::interleave::interleave;
use dashmap::{DashMap, ReadOnlyView};
use datafusion::execution::memory_pool::MemoryReservation;
use futures::{StreamExt, TryStreamExt};
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use tokio::task::{self, JoinError};

/// `HashJoiner` does hash join on two datasets.
pub struct HashJoiner {
    index_map: ReadOnlyView<Box<[u8]>, (usize, usize)>,

    index_type: ArrowDataType,

    batches: Vec<RecordBatch>,

    out_schema: SchemaRef,

    /// Right-hand null masks per output column, computed once by [`Self::with_skip_null`].
    /// Empty when nulls overwrite left values; otherwise `None` for a column without
    /// right-hand nulls, else one entry per right batch (`None` if that batch has no nulls).
    skip_null_masks: Vec<Option<Arc<[Option<NullBuffer>]>>>,

    /// Declared last so the joiner drops its right-side data before its reservation.
    reservation: Option<Arc<MemoryReservation>>,
}

/// A cancelled caller can leave a blocking task running. Pair its output with a reservation
/// handle so even an unclaimed result stays charged until the task drops it.
async fn spawn_blocking_reserved<T: Send + 'static>(
    reservation: Option<Arc<MemoryReservation>>,
    work: impl FnOnce() -> T + Send + 'static,
) -> std::result::Result<T, JoinError> {
    let (output, _reservation) = task::spawn_blocking(move || (work(), reservation)).await?;
    Ok(output)
}

fn column_to_rows(column: ArrayRef) -> Result<Rows> {
    let column = super::merge_join::compact_key_dictionaries(column)?;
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
        Self::try_new_impl(reader, on, true, None).await
    }

    /// Create a new `HashJoiner` that permits duplicate right-side keys.
    ///
    /// When a key occurs more than once, which matching row is selected is
    /// undefined. This is used by the fragment update path, whose low-level
    /// contract permits duplicates; merge-insert keeps the stricter
    /// [`Self::try_new`] behavior.
    ///
    /// When supplied, `reservation` is shared by the joiner and its blocking workers.
    pub(crate) async fn try_new_allow_duplicates(
        reader: Box<dyn RecordBatchReader + Send>,
        on: &str,
        reservation: Option<Arc<MemoryReservation>>,
    ) -> Result<Self> {
        Self::try_new_impl(reader, on, false, reservation).await
    }

    async fn try_new_impl(
        reader: Box<dyn RecordBatchReader + Send>,
        on: &str,
        reject_duplicates: bool,
        reservation: Option<Arc<MemoryReservation>>,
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

        let batches = spawn_blocking_reserved(reservation.clone(), || {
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
                let map = map.clone();
                let reservation = reservation.clone();
                async move {
                    let column = batch[on].clone();
                    let on = on.to_owned();
                    let task_result = spawn_blocking_reserved(reservation, move || {
                        let rows = column_to_rows(column.clone())?;
                        for (row_i, row) in rows.iter().enumerate() {
                            if map.insert(row.as_ref().into(), (batch_i, row_i)).is_some()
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
            reservation,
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

    /// Returns the projected right-hand batches retained by this joiner.
    pub(super) fn batches(&self) -> &[RecordBatch] {
        &self.batches
    }

    /// Resolve each row in `index_column` to `(batch_i, row_i)` in [`Self::batches`], or
    /// `(self.batches().len(), 0)` when no matching RHS key exists.
    pub(super) fn lookup_indices(&self, index_column: ArrayRef) -> Result<Vec<(usize, usize)>> {
        if index_column.data_type() != &self.index_type {
            return Err(Error::invalid_input(format!(
                "Index column type mismatch: expected {}, got {}",
                self.index_type,
                index_column.data_type()
            )));
        }

        let null_index = self.batches.len();
        Ok(column_to_rows(index_column)?
            .into_iter()
            .map(|row| {
                self.index_map
                    .get(row.as_ref())
                    .map(|(batch_i, row_i)| (*batch_i, *row_i))
                    .unwrap_or((null_index, 0))
            })
            .collect())
    }

    /// Materialize a batch of output rows from resolved `(batch_i, row_i)` pairs,
    /// where `batch_i == self.batches().len()` resolves to a null row.
    pub(super) async fn collect_indices(
        &self,
        dataset: &Dataset,
        indices: Arc<Vec<(usize, usize)>>,
    ) -> Result<RecordBatch> {
        let num_columns = self.batches[0].num_columns();
        if num_columns == 1 {
            // Single-column interleave gains no cross-column parallelism from spawning across
            // the blocking pool and avoids scattering large allocations across many glibc arenas.
            let mut arrays = Vec::with_capacity(self.batches.len() + 1);
            for batch in &self.batches {
                arrays.push(batch.column(0).clone());
            }
            arrays.push(Arc::new(new_null_array(arrays[0].data_type(), 1)));
            let array_refs = arrays.iter().map(|x| x.as_ref()).collect::<Vec<_>>();
            let array = interleave(array_refs.as_ref(), indices.as_ref())
                .map_err(|err| Error::invalid_input(format!("HashJoiner: {}", err)))?;
            let schema = self.batches[0].schema();
            let column_name = schema.field(0).name();
            Self::check_lance_support_null(column_name, &array, dataset)?;
            return Ok(RecordBatch::try_new(schema, vec![array])?);
        }

        let columns = futures::stream::iter(0..num_columns)
            .map(|column_i| {
                let mut arrays = Vec::with_capacity(self.batches.len() + 1);
                for batch in &self.batches {
                    arrays.push(batch.column(column_i).clone());
                }
                arrays.push(Arc::new(new_null_array(arrays[0].data_type(), 1)));

                let column_name = self.batches[0].schema().field(column_i).name().clone();
                let indices = indices.clone();
                let reservation = self.reservation.clone();

                async move {
                    let task_result = spawn_blocking_reserved(reservation, move || {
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

    /// Collecting the data using the index column from left table.
    ///
    /// Will run in parallel over columns using all available cores.
    pub(super) async fn collect(
        &self,
        dataset: &Dataset,
        index_column: ArrayRef,
    ) -> Result<RecordBatch> {
        let indices = Arc::new(self.lookup_indices(index_column)?);
        self.collect_indices(dataset, indices).await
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
                    .get(row.as_ref())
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
                let reservation = self.reservation.clone();
                async move {
                    let task_result = spawn_blocking_reserved(reservation, move || {
                        let array_refs = arrays.iter().map(|x| x.as_ref()).collect::<Vec<_>>();
                        interleave_column_skipping_nulls(
                            &array_refs,
                            &indices,
                            left_batch_index,
                            null_masks.as_deref(),
                        )
                        .map_err(|err| Error::invalid_input(format!("HashJoiner: {}", err)))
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
    #[cfg(test)]
    pub(super) fn matched_join_rows(&self, index_column: ArrayRef) -> Result<Vec<bool>> {
        let rows = column_to_rows(index_column)?;
        Ok(rows
            .iter()
            .map(|row| self.index_map.get(row.as_ref()).is_some())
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

    #[tokio::test]
    async fn test_lookup_and_collect_with_fallback_i64_and_utf8() {
        use arrow_array::Int64Array;

        let dataset = create_dataset().await;

        // Int64 join keys across two RHS batches, with a null RHS payload to exercise skip_null.
        let i64_schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, true),
            Field::new("v", DataType::Utf8, true),
        ]));
        let rhs_i64 = vec![
            RecordBatch::try_new(
                i64_schema.clone(),
                vec![
                    Arc::new(Int64Array::from(vec![Some(10), Some(20)])),
                    Arc::new(StringArray::from(vec![Some("r10"), None])),
                ],
            )
            .unwrap(),
            RecordBatch::try_new(
                i64_schema.clone(),
                vec![
                    Arc::new(Int64Array::from(vec![Some(30), None])),
                    Arc::new(StringArray::from(vec![Some("r30"), Some("rnull")])),
                ],
            )
            .unwrap(),
        ];
        let reader: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(
            rhs_i64.into_iter().map(Ok),
            i64_schema,
        ));
        let joiner = HashJoiner::try_new(reader, "k")
            .await
            .unwrap()
            .with_skip_null(true);

        let left_keys: ArrayRef = Arc::new(Int64Array::from(vec![
            Some(30),
            Some(10),
            Some(20), // matches RHS row with null payload -> keep left under skip_null
            Some(99), // missing -> fallback to left
            None,     // matches RHS null key
        ]));
        assert_eq!(
            joiner.lookup_indices(left_keys.clone()).unwrap(),
            vec![(1, 0), (0, 0), (0, 1), (2, 0), (1, 1)]
        );
        assert_eq!(
            joiner.matched_join_rows(left_keys.clone()).unwrap(),
            vec![true, true, true, false, true]
        );

        let left_payload_schema =
            Arc::new(Schema::new(vec![Field::new("v", DataType::Utf8, true)]));
        let left_batch = RecordBatch::try_new(
            left_payload_schema.clone(),
            vec![Arc::new(StringArray::from(vec![
                Some("l30"),
                Some("l10"),
                Some("l20"),
                Some("l99"),
                Some("lnull"),
            ]))],
        )
        .unwrap();
        let (out, updated) = joiner
            .collect_with_fallback(&left_batch, left_keys, &dataset)
            .await
            .unwrap();
        assert_eq!(
            out.column_by_name("v").unwrap().as_ref(),
            &StringArray::from(vec![
                Some("r30"),
                Some("r10"),
                Some("l20"),
                Some("l99"),
                Some("rnull"),
            ])
        );
        assert_eq!(
            updated,
            Some(vec![Some(vec![true, true, false, false, true])])
        );

        // Empty left batch.
        let empty_keys: ArrayRef = Arc::new(Int64Array::from(Vec::<Option<i64>>::new()));
        assert!(
            joiner
                .lookup_indices(empty_keys.clone())
                .unwrap()
                .is_empty()
        );
        let empty_left = RecordBatch::new_empty(left_payload_schema.clone());
        let (empty_out, _) = joiner
            .collect_with_fallback(&empty_left, empty_keys, &dataset)
            .await
            .unwrap();
        assert_eq!(empty_out.num_rows(), 0);

        // Duplicate right-side keys: rejected by try_new, accepted by try_new_allow_duplicates.
        let dup_schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Utf8, true),
            Field::new("v", DataType::Utf8, true),
        ]));
        let dup_batch = RecordBatch::try_new(
            dup_schema.clone(),
            vec![
                Arc::new(StringArray::from(vec![Some("a"), Some("a")])),
                Arc::new(StringArray::from(vec![Some("v1"), Some("v2")])),
            ],
        )
        .unwrap();
        let dup_reader: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(
            vec![dup_batch.clone()].into_iter().map(Ok),
            dup_schema.clone(),
        ));
        assert!(HashJoiner::try_new(dup_reader, "k").await.is_err());
        let dup_reader_ok: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(
            vec![dup_batch].into_iter().map(Ok),
            dup_schema.clone(),
        ));
        let dup_joiner = HashJoiner::try_new_allow_duplicates(dup_reader_ok, "k", None)
            .await
            .unwrap();
        let utf8_keys: ArrayRef = Arc::new(StringArray::from(vec![Some("a"), Some("missing")]));
        let matched = dup_joiner.matched_join_rows(utf8_keys.clone()).unwrap();
        assert_eq!(matched, vec![true, false]);
        let idx = dup_joiner.lookup_indices(utf8_keys).unwrap();
        assert_eq!(idx[0].0, 0);
        assert_eq!(idx[1], (1, 0));

        // Utf8 join keys exact round-trip.
        let utf8_rhs = RecordBatch::try_new(
            dup_schema.clone(),
            vec![
                Arc::new(StringArray::from(vec![Some("alpha"), Some("beta"), None])),
                Arc::new(StringArray::from(vec![Some("1"), Some("2"), Some("3")])),
            ],
        )
        .unwrap();
        let utf8_reader: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(
            vec![utf8_rhs].into_iter().map(Ok),
            dup_schema,
        ));
        let utf8_joiner = HashJoiner::try_new(utf8_reader, "k").await.unwrap();
        let probe: ArrayRef = Arc::new(StringArray::from(vec![
            Some("beta"),
            Some("gamma"),
            Some("alpha"),
            None,
        ]));
        assert_eq!(
            utf8_joiner.lookup_indices(probe.clone()).unwrap(),
            vec![(0, 1), (1, 0), (0, 0), (0, 2)]
        );
        let probe_left = RecordBatch::try_new(
            left_payload_schema,
            vec![Arc::new(StringArray::from(vec![
                Some("lb"),
                Some("lg"),
                Some("la"),
                Some("ln"),
            ]))],
        )
        .unwrap();
        let (utf8_out, _) = utf8_joiner
            .collect_with_fallback(&probe_left, probe, &dataset)
            .await
            .unwrap();
        assert_eq!(
            utf8_out.column_by_name("v").unwrap().as_ref(),
            &StringArray::from(vec![Some("2"), Some("lg"), Some("1"), Some("3")])
        );
    }
}
