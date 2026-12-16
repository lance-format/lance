// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Lance extensions for [DataFrame].

use std::ops::Range;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use arrow_array::RecordBatch;
use arrow_ord::partition::partition;
use arrow_schema::Schema;
use datafusion::dataframe::DataFrame;
use datafusion::error::{DataFusionError, Result as DFResult};
use datafusion::physical_plan::SendableRecordBatchStream;
use datafusion::scalar::ScalarValue;
use futures::{Stream, StreamExt};

#[lance_derive::async_trait]
pub trait DataFrameExt {
    /// Execute the query and return as a grouped stream.
    ///
    /// The data must already be sorted by all partition columns. Keys are returned
    /// in the requested column order, with NULL keys grouped together. Partition
    /// columns are removed from the output batches. The current group and one
    /// input batch are buffered; a large group may still require substantial memory.
    ///
    /// ```
    /// # use datafusion::dataframe::DataFrame;
    /// # use datafusion::error::Result;
    /// # use lance_datafusion::dataframe::DataFrameExt;
    /// # async fn example(sorted: DataFrame) -> Result<()> {
    /// let groups = sorted.group_by_stream(&["country", "category"]).await?;
    /// # Ok(())
    /// # }
    /// ```
    async fn group_by_stream(self, partition_columns: &[&str]) -> DFResult<BatchStreamGrouper>;
}

#[lance_derive::async_trait]
impl DataFrameExt for DataFrame {
    async fn group_by_stream(self, partition_columns: &[&str]) -> DFResult<BatchStreamGrouper> {
        BatchStreamGrouper::validate_columns(self.schema().as_arrow(), partition_columns)?;
        BatchStreamGrouper::try_new(self.execute_stream().await?, partition_columns)
    }
}

type GroupRange = (Vec<ScalarValue>, Range<usize>);

/// A stream of record batch groups.
///
/// The stream works by pulling batches from the input stream and buffering them
/// into `buffer`. Once a new partition value is pulled from the input stream,
/// the buffered batches are grouped by the partition value and returned.
///
/// The partition columns are removed from the schema as they are pulled from
/// `input`.
pub struct BatchStreamGrouper {
    /// The input stream.
    input: SendableRecordBatchStream,
    /// The partition columns.
    partition_columns: Vec<String>,
    /// Input column positions retained in the output.
    projection: Vec<usize>,
    /// The output schema. This is computed as the input schema minus the
    /// partition columns.
    schema: Arc<Schema>,
    /// The buffer containing the batches to be grouped for the current partition.
    buffer: Vec<RecordBatch>,
    current_partition: Option<Vec<ScalarValue>>,
    /// Data that has been pulled from the input stream but not yet processed
    /// into a group.
    unprocessed: Option<(Vec<GroupRange>, RecordBatch)>,
    is_done: bool,
}

impl std::fmt::Debug for BatchStreamGrouper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchStreamGrouper")
            .field("input", &"...")
            .field("partition_columns", &self.partition_columns)
            .field("schema", &self.schema)
            .field("buffer", &self.buffer)
            .field("current_partition", &self.current_partition)
            .field("unprocessed", &self.unprocessed)
            .finish()
    }
}

impl BatchStreamGrouper {
    /// Group a sorted stream by one column.
    ///
    /// For validated, multi-column grouping, use [`Self::try_new`].
    pub fn new(input: SendableRecordBatchStream, partition_column: String) -> Self {
        Self::from_columns(input, vec![partition_column])
    }

    /// Group a stream sorted by a nonempty, unique set of column names.
    ///
    /// Keys follow `partition_columns` order. NULL keys compare equal. Output
    /// batches omit these columns and retain schema metadata and row counts,
    /// even when every column is a partition column. Empty batches are skipped.
    /// An input or grouping error terminates the stream, discarding the unfinished
    /// group. This method does not sort or verify the ordering of the input.
    ///
    /// ```
    /// # use datafusion::physical_plan::SendableRecordBatchStream;
    /// # use datafusion::error::Result;
    /// # use lance_datafusion::dataframe::BatchStreamGrouper;
    /// # fn example(input: SendableRecordBatchStream) -> Result<()> {
    /// let groups = BatchStreamGrouper::try_new(input, &["country", "category"])?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn try_new(input: SendableRecordBatchStream, partition_columns: &[&str]) -> DFResult<Self> {
        Self::validate_columns(input.schema().as_ref(), partition_columns)?;
        Ok(Self::from_columns(
            input,
            partition_columns
                .iter()
                .map(|name| (*name).into())
                .collect(),
        ))
    }

    fn validate_columns(schema: &Schema, partition_columns: &[&str]) -> DFResult<()> {
        if partition_columns.is_empty() {
            return Err(DataFusionError::Execution(
                "No partition columns specified".into(),
            ));
        }
        for (index, name) in partition_columns.iter().enumerate() {
            if partition_columns[..index].contains(name) {
                return Err(DataFusionError::Execution(format!(
                    "Duplicate partition column '{name}'"
                )));
            }
            let count = schema
                .fields()
                .iter()
                .filter(|field| field.name().as_str() == *name)
                .count();
            if count != 1 {
                return Err(DataFusionError::Execution(format!(
                    "Partition column '{name}' must match exactly one field, found {count}"
                )));
            }
        }
        Ok(())
    }

    fn from_columns(input: SendableRecordBatchStream, partition_columns: Vec<String>) -> Self {
        let input_schema = input.schema();
        let projection: Vec<_> = input_schema
            .fields()
            .iter()
            .enumerate()
            .filter_map(|(index, field)| {
                (!partition_columns.contains(field.name())).then_some(index)
            })
            .collect();
        let schema = Arc::new(Schema::new_with_metadata(
            projection
                .iter()
                .map(|index| input_schema.fields()[*index].clone())
                .collect::<Vec<_>>(),
            input_schema.metadata().clone(),
        ));
        Self {
            input,
            partition_columns,
            projection,
            schema,
            buffer: vec![],
            current_partition: None,
            unprocessed: None,
            is_done: false,
        }
    }

    /// Get the output schema of the stream.
    pub fn schema(&self) -> &Arc<Schema> {
        &self.schema
    }

    /// Given a record batch, find the distinct ranges of partition values.
    ///
    /// Returns the values in reverse order, so that we can pop them off the
    /// end of the vector one-by-one.
    fn compute_ranges(&self, batch: &RecordBatch) -> DFResult<Vec<GroupRange>> {
        let columns = self
            .partition_columns
            .iter()
            .map(|name| {
                batch.column_by_name(name).cloned().ok_or_else(|| {
                    DataFusionError::Execution(format!("Partition column '{name}' not found"))
                })
            })
            .collect::<DFResult<Vec<_>>>()?;
        let ranges = partition(&columns)?.ranges();
        ranges
            .into_iter()
            .rev()
            .map(|r| {
                let key = columns
                    .iter()
                    .map(|column| ScalarValue::try_from_array(column, r.start))
                    .collect::<DFResult<Vec<_>>>()?;
                Ok((key, r))
            })
            .collect::<DFResult<Vec<_>>>()
    }

    /// Fill the buffer with data from `unprocessed`.
    ///
    /// If we encounter data from a new partition, returns the current batch.
    ///
    /// If we exhaust the unprocessed data, returns None.
    fn fill_buffer(&mut self) -> Option<(Vec<ScalarValue>, Vec<RecordBatch>)> {
        // If there is data in the unprocessed buffer that matches, bring it
        // into the buffer
        if self.unprocessed.is_some() {
            let unprocessed_value = self.peek_unprocessed_value();
            match (&mut self.current_partition, unprocessed_value) {
                (Some(current), Some(next)) if current == &next => {
                    if let Some(batch) = self.pop_next_unprocessed() {
                        self.buffer.push(batch);
                    }
                }
                (None, Some(next)) => {
                    self.current_partition = Some(next);
                    if let Some(batch) = self.pop_next_unprocessed() {
                        self.buffer.push(batch);
                    }
                }
                _ => {}
            }
        }

        if self.unprocessed.is_some() && self.current_partition.is_some() {
            // If there is remaining data in the unprocessed buffer, we have reached
            // end of group, so we should return the current.
            Some((
                self.current_partition.take().unwrap(),
                std::mem::take(&mut self.buffer),
            ))
        } else {
            // If there is no data in the unprocessed buffer, return None as we aren't finished.
            None
        }
    }

    /// Peek at the next partition value in the unprocessed buffer.
    fn peek_unprocessed_value(&self) -> Option<Vec<ScalarValue>> {
        self.unprocessed
            .as_ref()
            .map(|data| data.0.last().unwrap().0.clone())
    }

    /// Get the next unprocessed slice of data with constant partition value.
    fn pop_next_unprocessed(&mut self) -> Option<RecordBatch> {
        if let Some(data) = &mut self.unprocessed {
            if data.0.is_empty() {
                self.unprocessed = None;
                return None;
            }
            let (_part, range) = data.0.pop().unwrap();
            let batch = data.1.slice(range.start, range.end - range.start);
            if data.0.is_empty() {
                self.unprocessed = None;
            }
            Some(batch)
        } else {
            None
        }
    }
}

impl Stream for BatchStreamGrouper {
    type Item = DFResult<(Vec<ScalarValue>, Vec<RecordBatch>)>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.is_done {
            return Poll::Ready(None);
        }
        loop {
            if let Some(ready_data) = self.fill_buffer() {
                return Poll::Ready(Some(Ok(ready_data)));
            }
            debug_assert!(
                self.unprocessed.is_none(),
                "Something went wrong with state: {:?}",
                self
            );

            match self.input.poll_next_unpin(cx) {
                Poll::Ready(Some(Ok(batch))) => {
                    if batch.num_rows() == 0 {
                        continue;
                    }
                    let data = self
                        .compute_ranges(&batch)
                        .and_then(|ranges| Ok((ranges, batch.project(&self.projection)?)));
                    match data {
                        Ok(data) => self.unprocessed = Some(data),
                        Err(error) => {
                            self.is_done = true;
                            self.buffer.clear();
                            self.current_partition = None;
                            return Poll::Ready(Some(Err(error)));
                        }
                    }
                }
                Poll::Ready(Some(Err(e))) => {
                    self.is_done = true;
                    self.buffer.clear();
                    self.current_partition = None;
                    return Poll::Ready(Some(Err(e)));
                }
                Poll::Ready(None) => {
                    self.is_done = true;
                    if self.current_partition.is_some() {
                        let batches = std::mem::take(&mut self.buffer);
                        let partition = self.current_partition.take().unwrap();
                        return Poll::Ready(Some(Ok((partition, batches))));
                    } else {
                        return Poll::Ready(None);
                    }
                }
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::{Int32Array, record_batch};
    use arrow_schema::{DataType, Field};
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use datafusion::{datasource::MemTable, execution::context::SessionContext};
    use futures::TryStreamExt;
    use rstest::rstest;

    use super::*;

    #[tokio::test]
    async fn test_group_by_stream() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5, 6, 7, 8])),
                Arc::new(Int32Array::from(vec![1, 1, 2, 2, 2, 3, 3, 4])),
            ],
        )
        .unwrap();
        let batches = vec![
            batch.slice(0, 3), // a = [1, 2, 3], b = [1, 1, 2]
            batch.slice(3, 2), // a = [4, 5], b = [2, 2]
            batch.slice(5, 3), // a = [6, 7, 8], b = [3, 3, 4]
        ];

        let table = MemTable::try_new(schema, vec![batches]).unwrap();
        let ctx = SessionContext::new();
        let df = ctx.read_table(Arc::new(table)).unwrap();
        let actual = df
            .group_by_stream(&["b"])
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();

        let expected_batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)])),
            vec![batch["a"].clone()],
        )
        .unwrap();
        let expected = vec![
            (
                vec![ScalarValue::Int32(Some(1))],
                vec![expected_batch.slice(0, 2)],
            ),
            (
                vec![ScalarValue::Int32(Some(2))],
                vec![expected_batch.slice(2, 1), expected_batch.slice(3, 2)],
            ),
            (
                vec![ScalarValue::Int32(Some(3))],
                vec![expected_batch.slice(5, 2)],
            ),
            (
                vec![ScalarValue::Int32(Some(4))],
                vec![expected_batch.slice(7, 1)],
            ),
        ];

        assert_eq!(expected, actual);
    }

    #[rstest]
    #[case::single_batch(7)]
    #[case::every_row(1)]
    #[case::split_groups(2)]
    #[tokio::test]
    async fn test_multi_column_groups(#[case] batch_size: usize) {
        let batch = record_batch!(
            (
                "region",
                Utf8,
                [None, None, None, Some("a"), Some("a"), Some("a"), Some("b")]
            ),
            (
                "category",
                Int32,
                [None, None, Some(1), None, Some(1), Some(1), Some(1)]
            ),
            ("value", Int32, [0, 1, 2, 3, 4, 5, 6])
        )
        .unwrap();
        let mut metadata = std::collections::HashMap::new();
        metadata.insert("source".into(), "grouping-test".into());
        let schema = Arc::new(
            batch
                .schema()
                .as_ref()
                .clone()
                .with_metadata(metadata.clone()),
        );
        let batch = RecordBatch::try_new(schema.clone(), batch.columns().to_vec()).unwrap();
        let mut batches = vec![RecordBatch::new_empty(schema.clone())];
        for start in (0..batch.num_rows()).step_by(batch_size) {
            batches.push(batch.slice(start, batch_size.min(batch.num_rows() - start)));
            batches.push(RecordBatch::new_empty(schema.clone()));
        }
        let table = MemTable::try_new(schema, vec![batches]).unwrap();
        let df = SessionContext::new().read_table(Arc::new(table)).unwrap();
        // Request key order different from the input column order.
        let mut groups = df.group_by_stream(&["category", "region"]).await.unwrap();
        assert_eq!(groups.schema().metadata(), &metadata);
        assert_eq!(groups.schema().fields().len(), 1);
        let expected = [
            (None, None, 0..2),
            (Some(1), None, 2..3),
            (None, Some("a"), 3..4),
            (Some(1), Some("a"), 4..6),
            (Some(1), Some("b"), 6..7),
        ];
        for (category, region, range) in expected {
            let (key, batches) = groups.try_next().await.unwrap().unwrap();
            assert_eq!(
                key,
                vec![
                    ScalarValue::Int32(category),
                    ScalarValue::Utf8(region.map(str::to_owned)),
                ]
            );
            let combined = arrow_select::concat::concat_batches(groups.schema(), &batches).unwrap();
            assert_eq!(
                combined,
                batch.project(&[2]).unwrap().slice(range.start, range.len())
            );
            for output in batches {
                // Projection and slicing must retain the value buffer.
                assert_eq!(
                    output["value"].to_data().buffers()[0].data_ptr(),
                    batch["value"].to_data().buffers()[0].data_ptr()
                );
            }
        }
        assert!(groups.next().await.is_none());
        assert!(groups.next().await.is_none());
    }

    #[tokio::test]
    async fn test_all_columns_are_keys() {
        let batch = record_batch!(("a", Int32, [1, 1, 2]), ("b", Utf8, ["x", "x", "y"])).unwrap();
        let input =
            RecordBatchStreamAdapter::new(batch.schema(), futures::stream::iter(vec![Ok(batch)]));
        let mut groups = BatchStreamGrouper::try_new(Box::pin(input), &["a", "b"]).unwrap();
        assert!(groups.schema().fields().is_empty());
        for expected_rows in [2, 1] {
            let (_, batches) = groups.try_next().await.unwrap().unwrap();
            assert_eq!(
                batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
                expected_rows
            );
            assert!(batches.iter().all(|batch| batch.num_columns() == 0));
        }
        assert!(groups.next().await.is_none());
    }

    #[rstest]
    #[case::no_batches(false)]
    #[case::empty_batches(true)]
    #[tokio::test]
    async fn test_empty_group_stream(#[case] has_empty_batch: bool) {
        let batch = record_batch!(("a", Int32, [1]), ("b", Int32, [2])).unwrap();
        let batches = if has_empty_batch {
            vec![Ok(batch.slice(0, 0))]
        } else {
            vec![]
        };
        let input = RecordBatchStreamAdapter::new(batch.schema(), futures::stream::iter(batches));
        let mut groups = BatchStreamGrouper::try_new(Box::pin(input), &["a", "b"]).unwrap();
        assert!(groups.next().await.is_none());
        assert!(groups.next().await.is_none());
    }

    #[rstest]
    #[case::empty(vec![], "No partition columns")]
    #[case::duplicate(vec!["a", "a"], "Duplicate partition column 'a'")]
    #[case::missing(vec!["a", "missing"], "Partition column 'missing'")]
    #[tokio::test]
    async fn test_invalid_partition_columns(#[case] columns: Vec<&str>, #[case] message: &str) {
        let batch = record_batch!(("a", Int32, [1]), ("b", Int32, [2])).unwrap();
        let table = MemTable::try_new(batch.schema(), vec![vec![batch.clone()]]).unwrap();
        let df = SessionContext::new().read_table(Arc::new(table)).unwrap();
        let error = df.group_by_stream(&columns).await.unwrap_err();
        assert!(matches!(error, DataFusionError::Execution(_)));
        assert!(error.to_string().contains(message), "{error}");
        let input =
            RecordBatchStreamAdapter::new(batch.schema(), futures::stream::iter(vec![Ok(batch)]));
        let error = BatchStreamGrouper::try_new(Box::pin(input), &columns).unwrap_err();
        assert!(matches!(error, DataFusionError::Execution(_)));
        assert!(error.to_string().contains(message), "{error}");
    }

    #[tokio::test]
    async fn test_group_error_discards_incomplete_group() {
        let batch = record_batch!(("a", Int32, [1]), ("b", Int32, [2])).unwrap();
        let input = RecordBatchStreamAdapter::new(
            batch.schema(),
            futures::stream::iter(vec![
                Ok(batch.clone()),
                Err(DataFusionError::Execution("input failed".into())),
                Ok(batch),
            ]),
        );
        let mut groups = BatchStreamGrouper::try_new(Box::pin(input), &["a", "b"]).unwrap();
        let error = groups.try_next().await.unwrap_err();
        assert!(matches!(error, DataFusionError::Execution(_)));
        assert!(error.to_string().contains("input failed"));
        assert!(groups.buffer.is_empty());
        assert!(groups.next().await.is_none());
    }

    #[rstest]
    #[case::single_batch(6)]
    #[case::split_keys(1)]
    #[tokio::test]
    async fn test_float_keys_across_pending_batches(#[case] batch_size: usize) {
        let batch = record_batch!(
            ("a", Float64, [-0.0, -0.0, 0.0, 0.0, f64::NAN, f64::NAN]),
            ("b", Int32, [1, 1, 1, 1, 1, 1])
        )
        .unwrap();
        let batches = (0..batch.num_rows())
            .step_by(batch_size)
            .map(|start| batch.slice(start, batch_size))
            .collect::<Vec<_>>();
        let input = RecordBatchStreamAdapter::new(
            batch.schema(),
            futures::stream::iter(batches).then(|batch| async {
                tokio::task::yield_now().await;
                Ok(batch)
            }),
        );
        let mut groups = BatchStreamGrouper::try_new(Box::pin(input), &["a", "b"]).unwrap();
        for value in [-0.0, 0.0, f64::NAN] {
            let (key, batches) = groups.try_next().await.unwrap().unwrap();
            assert_eq!(
                key,
                vec![
                    ScalarValue::Float64(Some(value)),
                    ScalarValue::Int32(Some(1))
                ]
            );
            assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
        }
        assert!(groups.next().await.is_none());
    }

    #[test]
    fn test_ambiguous_partition_column() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("a", DataType::Int32, false),
        ]));
        let input = RecordBatchStreamAdapter::new(schema, futures::stream::empty());
        let error = BatchStreamGrouper::try_new(Box::pin(input), &["a"]).unwrap_err();
        assert!(matches!(error, DataFusionError::Execution(_)));
        assert!(
            error
                .to_string()
                .contains("Partition column 'a' must match exactly one field, found 2")
        );
    }

    #[tokio::test]
    async fn test_single_column_constructor_missing_column() {
        let batch = record_batch!(("value", Int32, [1])).unwrap();
        let input =
            RecordBatchStreamAdapter::new(batch.schema(), futures::stream::iter(vec![Ok(batch)]));
        let mut groups = BatchStreamGrouper::new(Box::pin(input), "missing".into());
        let error = groups.try_next().await.unwrap_err();
        assert!(matches!(error, DataFusionError::Execution(_)));
        assert!(
            error
                .to_string()
                .contains("Partition column 'missing' not found")
        );
        assert!(groups.next().await.is_none());
    }
}
