// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::RecordBatch;
use lance_core::{Result, datatypes::Schema};
use lance_table::format::Fragment;
use lance_table_runtime::fragment::Updater as RuntimeUpdater;
use std::sync::Arc;

use super::{Dataset, FileFragment};

/// Update or insert a new column.
///
/// To use, call [`Updater::next`] to get the next [`RecordBatch`] as input,
/// then call [`Updater::update`] to update the batch. Repeat until
/// [`Updater::next`] returns `None`.
///
/// `write_schema` dictates the schema of the new file, while `final_schema` is
/// the schema of the full fragment after the update. These are optional and if
/// not specified, the updater will infer the write schema from the first batch
/// of results and will append them to the current schema to get the final schema.
pub struct Updater {
    fragment: FileFragment,
    inner: RuntimeUpdater,
}

impl Updater {
    pub(super) fn from_runtime(fragment: FileFragment, inner: RuntimeUpdater) -> Self {
        Self { fragment, inner }
    }

    pub fn fragment(&self) -> &FileFragment {
        &self.fragment
    }

    pub fn dataset(&self) -> &Dataset {
        self.fragment.dataset()
    }

    /// Returns the next [`RecordBatch`] as input for updater.
    ///
    /// Every batch this hands out must be passed back to [`Self::update`] before the
    /// next call: the deletion restorer advances there, so skipping it would leave
    /// deleted rows unaccounted for and fail the stream at its end.
    pub async fn next(&mut self) -> Result<Option<&RecordBatch>> {
        Box::pin(self.inner.next()).await
    }

    #[allow(clippy::type_complexity)]
    pub(super) async fn map_batches(
        &mut self,
        mapper: Arc<dyn Fn(&RecordBatch) -> Result<RecordBatch> + Send + Sync>,
        concurrency: usize,
    ) -> Result<()> {
        Box::pin(self.inner.map_batches(mapper, concurrency)).await
    }

    pub(super) fn allow_external_blob_outside_bases(&mut self) {
        self.inner.allow_external_blob_outside_bases();
    }

    pub(super) fn set_file_writer_options(
        &mut self,
        options: lance_file::writer::FileWriterOptions,
    ) {
        self.inner.set_file_writer_options(options);
    }

    /// Update one batch.
    ///
    /// An error leaves the updater in an unspecified state: the deletion restorer may
    /// already have advanced past this batch's deleted rows, so retrying the same batch
    /// would count them twice. After an error, drop the updater and start over rather
    /// than calling `update` or `finish` again.
    pub async fn update(&mut self, batch: RecordBatch) -> Result<()> {
        Box::pin(self.inner.update(batch)).await
    }

    /// Update one input batch with output split across several batches.
    ///
    /// The batches together must have as many rows as the batch returned by
    /// [`Self::next`], and must share column types. They reach the writer without
    /// being concatenated, so the output for one input batch may hold more
    /// variable-width data than one array with 32-bit offsets can address. Legacy
    /// files are the exception: each restored batch has to reproduce a row group, so
    /// their batches are concatenated first.
    ///
    /// Errors leave the updater in the same unspecified state as [`Self::update`].
    pub async fn update_batches(&mut self, batches: Vec<RecordBatch>) -> Result<()> {
        Box::pin(self.inner.update_batches(batches)).await
    }

    /// Finish updating this fragment and return its new metadata.
    pub async fn finish(&mut self) -> Result<Fragment> {
        let fragment = Box::pin(self.inner.finish()).await?;
        *self.fragment.metadata_mut() = fragment.clone();
        Ok(fragment)
    }

    pub(super) async fn cleanup_unfinished_writer(&mut self) {
        Box::pin(self.inner.cleanup_unfinished_writer()).await;
    }

    pub(super) fn is_legacy_v1(&self) -> bool {
        self.inner.is_legacy_v1()
    }

    pub(super) fn peek_next_deleted_count(&mut self, num_live_rows: u32) -> Result<u32> {
        self.inner.peek_next_deleted_count(num_live_rows)
    }

    pub(super) fn estimate_blank_row_bytes(&self, sample_batch: &RecordBatch) -> Result<usize> {
        self.inner.estimate_blank_row_bytes(sample_batch)
    }

    pub(super) async fn write_batch_chunk_bounded(
        &mut self,
        chunk: RecordBatch,
        max_restored_bytes: usize,
    ) -> Result<()> {
        Box::pin(
            self.inner
                .write_batch_chunk_bounded(chunk, max_restored_bytes),
        )
        .await
    }

    pub(super) async fn finish_batch_chunks(&mut self, max_restored_bytes: usize) -> Result<()> {
        Box::pin(self.inner.finish_batch_chunks(max_restored_bytes)).await
    }

    /// Get the final schema of the fragment after the update.
    ///
    /// This may be None if the schema is not known. This can happen if it was
    /// not specified up front and the first batch of results has not yet been
    /// processed.
    pub fn schema(&self) -> Option<&Schema> {
        self.inner.schema()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use arrow_array::cast::AsArray;
    use arrow_array::types::Int32Type;
    use arrow_array::{ArrayRef, Int32Array, RecordBatch, RecordBatchIterator, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use lance_file::version::LanceFileVersion;

    use crate::Error;
    use crate::dataset::fragment::FileFragment;
    use crate::dataset::{Dataset, WriteParams};

    fn batch_of(field: Field, array: ArrayRef) -> RecordBatch {
        RecordBatch::try_new(Arc::new(Schema::new(vec![field])), vec![array]).unwrap()
    }

    async fn int_dataset(
        uri: &str,
        rows: i32,
        version: LanceFileVersion,
        max_rows_per_group: usize,
    ) -> Dataset {
        let schema = Arc::new(Schema::new(vec![Field::new("i", DataType::Int32, false)]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..rows))],
        )
        .unwrap();
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            uri,
            Some(WriteParams {
                data_storage_version: Some(version),
                max_rows_per_group,
                ..Default::default()
            }),
        )
        .await
        .unwrap()
    }

    fn int_output(name: &str, values: impl IntoIterator<Item = i32>) -> RecordBatch {
        batch_of(
            Field::new(name, DataType::Int32, false),
            Arc::new(Int32Array::from_iter_values(values)),
        )
    }

    #[tokio::test]
    async fn test_parallel_mapping_preserves_batches_and_deletions() {
        let mut dataset = int_dataset("memory://", 8, LanceFileVersion::Stable, 1024).await;
        dataset.delete("i >= 2 AND i < 4").await.unwrap();
        let fragment = dataset.get_fragment(0).unwrap();
        let mut updater = fragment
            .updater::<String>(None, None, Some(2), None)
            .await
            .unwrap();
        let started = Arc::new(AtomicUsize::new(0));
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let rendezvous = Arc::new((std::sync::Mutex::new(0), std::sync::Condvar::new()));
        let mapper = {
            let (started, active, peak) = (started.clone(), active.clone(), peak.clone());
            Arc::new(move |batch: &RecordBatch| {
                let count = active.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(count, Ordering::SeqCst);
                if started.fetch_add(1, Ordering::SeqCst) < 2 {
                    let (lock, ready) = rendezvous.as_ref();
                    let mut count = lock.lock().unwrap();
                    *count += 1;
                    ready.notify_all();
                    let (_guard, timeout) = ready
                        .wait_timeout_while(count, std::time::Duration::from_secs(2), |count| {
                            *count < 2
                        })
                        .unwrap();
                    assert!(!timeout.timed_out(), "mappers did not run concurrently");
                }
                let output = int_output(
                    "o",
                    batch["i"]
                        .as_primitive::<Int32Type>()
                        .values()
                        .iter()
                        .map(|i| i + 100),
                );
                active.fetch_sub(1, Ordering::SeqCst);
                Ok(output)
            })
        };
        updater.map_batches(mapper, 2).await.unwrap();
        assert_eq!(started.load(Ordering::SeqCst), 4);
        assert_eq!(peak.load(Ordering::SeqCst), 2);
        let updated_schema = updater.schema().unwrap().clone();
        let updated = updater.finish().await.unwrap();
        Arc::make_mut(&mut dataset.manifest).schema = updated_schema;
        let fragment = FileFragment::new(Arc::new(dataset), updated);
        let output = fragment.scan().try_into_batch().await.unwrap();
        assert_eq!(
            output["i"].as_primitive::<Int32Type>().values(),
            &[0, 1, 4, 5, 6, 7]
        );
        assert_eq!(
            output["o"].as_primitive::<Int32Type>().values(),
            &[100, 101, 104, 105, 106, 107]
        );
    }

    #[tokio::test]
    async fn test_parallel_mapping_joins_workers_after_error() {
        let dataset = int_dataset("memory://", 8, LanceFileVersion::Stable, 1024).await;
        let fragment = dataset.get_fragment(0).unwrap();
        let mut updater = fragment
            .updater::<String>(None, None, Some(2), None)
            .await
            .unwrap();
        let completed = Arc::new(AtomicUsize::new(0));
        let calls = completed.clone();
        let mapper = Arc::new(move |_batch: &RecordBatch| {
            calls.fetch_add(1, Ordering::SeqCst);
            Err(Error::invalid_input("injected mapping failure"))
        });
        let error = updater.map_batches(mapper, 2).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("injected mapping failure"));
        assert_eq!(completed.load(Ordering::SeqCst), 2);
        updater.cleanup_unfinished_writer().await;
    }

    #[tokio::test]
    async fn test_update_batches_rejects_mismatched_batches() {
        let dataset = int_dataset(
            "memory://update-batches-mismatch",
            4,
            LanceFileVersion::V2_2,
            1024,
        )
        .await;
        let fragment = dataset.get_fragment(0).unwrap();
        let mut updater = fragment
            .updater::<String>(None, None, None, None)
            .await
            .unwrap();
        updater.next().await.unwrap().unwrap();

        let error = updater.update_batches(vec![]).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("empty batch list"), "{error}");

        let output = int_output("o", 0..4);
        let error = updater
            .update_batches(vec![output.slice(0, 1), output.slice(1, 1)])
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("4 != 2"), "{error}");

        let strings = batch_of(
            Field::new("o", DataType::Utf8, false),
            Arc::new(StringArray::from(vec!["a", "b"])),
        );
        let error = updater
            .update_batches(vec![output.slice(0, 2), strings])
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("column types"), "{error}");
    }

    /// Each restored legacy batch must match the file's row group size. Restoring the
    /// two halves of the first row group separately would fail that check, since the
    /// deleted row 7 keeps the restorer from treating either half as the last batch.
    #[tokio::test]
    async fn test_update_batches_concatenates_legacy_row_groups() {
        let mut dataset = int_dataset(
            "memory://update-batches-legacy",
            8,
            LanceFileVersion::Legacy,
            4,
        )
        .await;
        dataset.delete("i = 7").await.unwrap();
        let fragment = dataset.get_fragment(0).unwrap();
        let mut updater = fragment
            .updater::<String>(None, None, None, None)
            .await
            .unwrap();

        assert_eq!(updater.next().await.unwrap().unwrap().num_rows(), 4);
        let output = int_output("o", 0..4);
        updater
            .update_batches(vec![output.slice(0, 2), output.slice(2, 2)])
            .await
            .unwrap();

        assert_eq!(updater.next().await.unwrap().unwrap().num_rows(), 3);
        updater.update(int_output("o", 4..7)).await.unwrap();
        assert!(updater.next().await.unwrap().is_none());

        let updated = updater.finish().await.unwrap();
        assert_eq!(updated.files.len(), 2);
    }
}
