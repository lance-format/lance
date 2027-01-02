// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::dataset::rowids::get_row_id_index;
use crate::dataset::scanner::ExprFilter;
use crate::{
    Dataset,
    dataset::transaction::{Operation, Transaction, TransactionBuilder},
    dataset::utils::capture_unordered_rowids,
};
use datafusion::logical_expr::Expr;
use datafusion::scalar::ScalarValue;
use futures::{StreamExt, TryStreamExt};
use lance_core::memory::{ObservedOperation, OperationScope};
use lance_core::{Error, ROW_ID, Result};
use lance_select::RowAddrTreeMap;
use lance_table::format::{Fragment, is_detached_version};
use lance_table_runtime::write::{
    AppliedDeletions, DeletionArtifacts, DeletionWriteOptions, write_deletions,
};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use super::retry::{RetryConfig, RetryExecutor, execute_with_retry};
use super::{CommitArtifacts, CommitBuilder};

/// Result of a delete operation.
#[derive(Debug, Clone)]
pub struct DeleteResult {
    /// The new dataset after the delete operation.
    pub new_dataset: Arc<Dataset>,
    /// The number of rows this commit removed.
    ///
    /// Rows a concurrent delete had already removed are not counted, so a delete
    /// that overlaps another one reports only the rows it actually removed, and a
    /// fully overlapping delete reports zero.
    pub num_deleted_rows: u64,
}

/// Result of a staged delete operation.
///
/// The returned transaction can be committed later with [`CommitBuilder`].
/// Pass `affected_rows` to [`CommitBuilder::with_affected_rows`] when present
/// to preserve row-level conflict resolution for concurrent deletes and updates.
#[derive(Debug, Clone)]
pub struct UncommittedDelete {
    /// The transaction to commit.
    pub transaction: Transaction,
    /// The row addresses affected by the delete, if available.
    pub affected_rows: Option<RowAddrTreeMap>,
    /// The number of rows the predicate selected in the snapshot this was staged
    /// from. Rows a concurrent delete later removes are still included; the
    /// committed [`DeleteResult::num_deleted_rows`] excludes them.
    pub num_deleted_rows: u64,
}

/// Builder for configuring delete operations with retry support
///
/// This operation is similar to SQL's DELETE statement. It allows you to remove
/// rows from a dataset based on a filter predicate with automatic retry support
/// for handling concurrent write conflicts.
///
/// Use the [DeleteBuilder] to construct a delete operation. For example:
///
/// ```
/// # use lance::{Dataset, Result};
/// # use lance::dataset::DeleteBuilder;
/// # use std::{collections::HashMap, sync::Arc};
/// # async fn example(dataset: Arc<Dataset>) -> Result<()> {
/// let result = DeleteBuilder::new(dataset, "age > 65")
///     .conflict_retries(5)
///     .with_transaction_properties(HashMap::from([("reason".into(), "retention".into())]))
///     .execute()
///     .await?;
/// println!("Deleted {} rows", result.num_deleted_rows);
/// # Ok(())
/// # }
/// ```
///
#[derive(Debug, Clone)]
pub struct DeleteBuilder {
    dataset: Arc<Dataset>,
    filter: ExprFilter,
    conflict_retries: u32,
    retry_timeout: Duration,
    deletion_options: DeletionWriteOptions,
    transaction_properties: Option<Arc<HashMap<String, String>>>,
}

impl DeleteBuilder {
    /// Create a new DeleteBuilder with a SQL predicate string
    pub fn new(dataset: Arc<Dataset>, predicate: impl Into<String>) -> Self {
        Self {
            dataset,
            filter: ExprFilter::Sql(predicate.into()),
            conflict_retries: 10,
            retry_timeout: Duration::from_secs(30),
            deletion_options: DeletionWriteOptions::default(),
            transaction_properties: None,
        }
    }

    /// Create a new DeleteBuilder with a DataFusion expression filter
    pub fn from_expr(dataset: Arc<Dataset>, expr: Expr) -> Self {
        Self {
            dataset,
            filter: ExprFilter::Datafusion(expr),
            conflict_retries: 10,
            retry_timeout: Duration::from_secs(30),
            deletion_options: DeletionWriteOptions::default(),
            transaction_properties: None,
        }
    }

    /// Set the number of retries for conflict resolution
    pub fn conflict_retries(mut self, retries: u32) -> Self {
        self.conflict_retries = retries;
        self
    }

    /// Set the timeout for retry operations.
    ///
    /// A commit that has already started finishes even if this timeout expires.
    pub fn retry_timeout(mut self, timeout: Duration) -> Self {
        self.retry_timeout = timeout;
        self
    }

    /// Set the properties stored on the committed or staged delete transaction.
    pub fn with_transaction_properties(mut self, properties: HashMap<String, String>) -> Self {
        self.transaction_properties = Some(Arc::new(properties));
        self
    }

    /// Configure how deletion artifacts for target fragments are written.
    pub(crate) fn with_deletion_options(mut self, deletion_options: DeletionWriteOptions) -> Self {
        self.deletion_options = deletion_options;
        self
    }

    fn into_job(self) -> DeleteJob {
        DeleteJob {
            dataset: self.dataset,
            filter: self.filter,
            deletion_options: self.deletion_options,
            transaction_properties: self.transaction_properties,
        }
    }

    /// Execute the delete operation.
    ///
    /// A scan that matches no rows returns the checked snapshot without publishing
    /// a version. Constant predicates (including `false` for migrations) and
    /// deletes with explicit transaction properties still commit.
    pub async fn execute(self) -> Result<DeleteResult> {
        let scope = OperationScope::start(ObservedOperation::Delete, || None)?;
        let dataset = self.dataset.clone();
        let config = RetryConfig {
            max_retries: self.conflict_retries,
            retry_timeout: self.retry_timeout,
        };
        let job = self.into_job();

        let result = execute_with_retry(job, dataset, config, &scope.stages()).await?;
        scope.finish();
        Ok(result)
    }

    /// Execute the delete operation without committing the transaction.
    ///
    /// Use [`CommitBuilder`] to commit the returned transaction.
    ///
    /// # Example: Delete rows from a dataset
    ///
    /// ```rust
    /// use lance::dataset::{CommitBuilder, DeleteBuilder};
    ///
    /// # use std::sync::Arc;
    /// # use lance::Result;
    /// # use lance::dataset::Dataset;
    /// # async fn example(dataset: Arc<Dataset>) -> Result<()> {
    /// let staged_delete = DeleteBuilder::new(dataset.clone(), "age > 65")
    ///     .execute_uncommitted()
    ///     .await?;
    /// let mut commit_builder = CommitBuilder::new(dataset);
    /// if let Some(affected_rows) = staged_delete.affected_rows {
    ///     commit_builder = commit_builder.with_affected_rows(affected_rows);
    /// }
    /// commit_builder
    ///     .execute(staged_delete.transaction)
    ///     .await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn execute_uncommitted(self) -> Result<UncommittedDelete> {
        let scope = OperationScope::start(ObservedOperation::Delete, || None)?;
        let job = self.into_job();
        let stage = scope.stages().start("execute");
        let data = job.execute_impl().await?;
        stage.complete();
        let DeleteData {
            deletions,
            affected_rows,
            num_deleted_rows,
            ..
        } = data;
        let AppliedDeletions {
            updated_fragments,
            removed_fragment_ids,
        } = deletions.into_applied_deletions(job.dataset.table_view())?;
        let transaction = job.build_transaction(
            job.dataset.as_ref(),
            updated_fragments,
            removed_fragment_ids,
        );
        scope.finish();
        Ok(UncommittedDelete {
            transaction,
            affected_rows,
            num_deleted_rows,
        })
    }

    /// Execute the delete operation physically and return raw [`DeletionArtifacts`]
    /// without wrapping them in a legacy [`Transaction`].
    pub(crate) async fn execute_uncommitted_artifacts(self) -> Result<(DeletionArtifacts, u64)> {
        let scope = OperationScope::start(ObservedOperation::Delete, || None)?;
        let job = self.into_job();
        let stage = scope.stages().start("execute");
        let data = job.execute_impl().await?;
        stage.complete();
        scope.finish();
        Ok((data.deletions, data.num_deleted_rows))
    }
}

/// Job that executes the delete operation
#[derive(Debug, Clone)]
struct DeleteJob {
    dataset: Arc<Dataset>,
    filter: ExprFilter,
    deletion_options: DeletionWriteOptions,
    transaction_properties: Option<Arc<HashMap<String, String>>>,
}

/// Data returned by delete operation
struct DeleteData {
    empty_scan: bool,
    deletions: DeletionArtifacts,
    affected_rows: Option<RowAddrTreeMap>,
    num_deleted_rows: u64,
}

impl DeleteJob {
    fn build_transaction(
        &self,
        dataset: &Dataset,
        updated_fragments: Vec<Fragment>,
        deleted_fragment_ids: Vec<u64>,
    ) -> Transaction {
        let predicate = match &self.filter {
            ExprFilter::Sql(s) => s.clone(),
            ExprFilter::Datafusion(expr) => expr.to_string(),
            ExprFilter::Substrait(_) => {
                unreachable!("Substrait filters are not supported in DeleteBuilder")
            }
        };
        let operation = Operation::Delete {
            updated_fragments,
            deleted_fragment_ids,
            predicate,
        };
        TransactionBuilder::new(dataset.manifest.version, operation)
            .transaction_properties(self.transaction_properties.clone())
            .build()
    }
}

impl RetryExecutor<Dataset> for DeleteJob {
    type Data = DeleteData;
    type Result = DeleteResult;

    async fn execute_impl(&self) -> Result<Self::Data> {
        // Create a single scanner for the entire dataset
        let mut scanner = self.dataset.scan();
        scanner.with_row_id().project(&[ROW_ID])?;
        match &self.filter {
            ExprFilter::Sql(s) => {
                scanner.filter(s)?;
            }
            ExprFilter::Datafusion(expr) => {
                scanner.filter_expr(expr.clone());
            }
            ExprFilter::Substrait(_) => {
                unreachable!("Substrait filters are not supported in DeleteBuilder")
            }
        }

        let mut empty_scan = false;
        // Check if the filter optimized to true (delete everything) or false (delete nothing)
        let (deletions, affected_rows, num_deleted_rows) = if let Some(filter_expr) =
            scanner.get_expr_filter()?
        {
            if matches!(
                filter_expr,
                Expr::Literal(ScalarValue::Boolean(Some(false)), _)
            ) {
                // Predicate evaluated to false - no deletions
                (DeletionArtifacts::default(), Some(RowAddrTreeMap::new()), 0)
            } else if matches!(
                filter_expr,
                Expr::Literal(ScalarValue::Boolean(Some(true)), _)
            ) {
                // Predicate evaluated to true - delete all fragments
                let fragments = self.dataset.load_file_fragments().await?;
                let trust_metadata = self.dataset.manifest.writer_version.is_some();
                let mut deleted_fragment_ids = Vec::with_capacity(fragments.len());
                let mut num_deleted_rows = 0_u64;
                let mut fragments_to_count = Vec::new();
                for fragment in fragments {
                    deleted_fragment_ids.push(fragment.id() as u64);
                    if trust_metadata && let Some(rows) = fragment.metadata().num_rows() {
                        num_deleted_rows += rows as u64;
                    } else {
                        fragments_to_count.push(fragment);
                    }
                }

                // Resolve missing or untrustworthy counts before preparing the transaction.
                if !fragments_to_count.is_empty() {
                    num_deleted_rows = futures::stream::iter(fragments_to_count)
                        .map(|fragment| async move { fragment.count_rows(None).await })
                        .buffer_unordered(16)
                        .try_fold(num_deleted_rows, |total, rows| async move {
                            Ok(total + rows as u64)
                        })
                        .await?;
                }

                // When deleting everything, we don't have specific row addresses,
                // so better not to emit affected rows.
                (
                    DeletionArtifacts::new(Vec::new(), deleted_fragment_ids),
                    None,
                    num_deleted_rows,
                )
            } else {
                // Regular predicate - scan and collect row addresses to delete
                let stream = Box::pin(scanner.try_into_stream().await?);
                let (stream, row_id_rx) =
                    capture_unordered_rowids(stream, self.dataset.manifest.uses_stable_row_ids())?;

                // Process the stream to capture row addresses
                // We need to consume the stream to trigger the capture
                futures::pin_mut!(stream);
                while let Some(_batch) = stream.try_next().await? {
                    // The row addresses are captured automatically by capture_unordered_rowids
                }

                // Extract the row addresses from the receiver
                let removed_row_ids = row_id_rx.try_recv().map_err(|err| {
                    Error::internal(format!("Failed to receive row ids: {}", err))
                })?;
                let row_id_index = get_row_id_index(&self.dataset).await?;
                let removed_row_addrs = removed_row_ids.row_addrs(row_id_index.as_deref())?;

                let deletions = write_deletions(
                    self.dataset.table_view(),
                    &removed_row_addrs,
                    &self.deletion_options,
                )
                .await?;
                let num_deleted_rows = removed_row_addrs.len();
                empty_scan = num_deleted_rows == 0;
                let affected_rows = RowAddrTreeMap::from(removed_row_addrs.as_ref().clone());
                (deletions, Some(affected_rows), num_deleted_rows)
            }
        } else {
            // No filter was applied - this shouldn't happen but treat as delete nothing
            (DeletionArtifacts::default(), Some(RowAddrTreeMap::new()), 0)
        };

        Ok(DeleteData {
            empty_scan,
            deletions,
            affected_rows,
            num_deleted_rows,
        })
    }

    async fn commit(&self, dataset: Arc<Dataset>, data: Self::Data) -> Result<Self::Result> {
        let DeleteData {
            deletions,
            affected_rows,
            num_deleted_rows,
            empty_scan,
        } = data;
        if empty_scan
            && deletions.is_empty()
            && self.transaction_properties.is_none()
            && !is_detached_version(dataset.version_id())
        {
            // A compatible append can advance the snapshot, while an overwrite
            // must still conflict. Use the same history check as a rebased delete.
            dataset.commit_handler().check_can_commit()?;
            dataset.table_view().ensure_branch_exists().await?;
            let transaction = self.build_transaction(&dataset, Vec::new(), Vec::new());
            let checked = Box::pin(crate::io::commit::check_versions_since_read(
                &dataset,
                &transaction,
                &Default::default(),
            ))
            .await?;
            checked.table_view().ensure_branch_exists().await?;
            return Ok(DeleteResult {
                new_dataset: Arc::new(checked),
                num_deleted_rows: 0,
            });
        }
        let deletion_files = deletions.external_relative_paths();
        let AppliedDeletions {
            updated_fragments,
            removed_fragment_ids,
        } = deletions.into_applied_deletions(dataset.table_view())?;
        let transaction =
            self.build_transaction(dataset.as_ref(), updated_fragments, removed_fragment_ids);

        let mut builder = CommitBuilder::new(dataset);

        if let Some(affected_rows) = affected_rows {
            builder = builder.with_affected_rows(affected_rows);
        }
        if !deletion_files.is_empty() {
            builder =
                builder.with_artifacts(CommitArtifacts::new().with_deletion_files(deletion_files));
        }

        let (new_dataset, stats) = builder.execute_with_stats(transaction).await?;
        Ok(DeleteResult {
            new_dataset: Arc::new(new_dataset),
            // The resolver reports the rows this commit actually removed; a
            // commit that did not rebase leaves the scanned count in place.
            num_deleted_rows: stats.newly_deleted_rows.unwrap_or(num_deleted_rows),
        })
    }

    fn update_dataset(&mut self, dataset: Arc<Dataset>) {
        self.dataset = dataset;
    }
}

/// Legacy delete function.
///
/// Uses [`DeleteBuilder`]'s default retry settings. On a retryable commit
/// conflict, the delete re-evaluates the predicate on the latest version of the
/// same branch.
pub async fn delete(ds: &mut Dataset, predicate: &str) -> Result<DeleteResult> {
    let dataset = Arc::new(ds.clone());
    let result = DeleteBuilder::new(dataset, predicate).execute().await?;

    // Update the dataset in place
    *ds = Arc::try_unwrap(result.new_dataset.clone()).unwrap_or_else(|arc| (*arc).clone());
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use crate::dataset::{InsertBuilder, UpdateBuilder};
    use crate::dataset::{WriteMode, WriteParams};
    use crate::index::DatasetIndexExt;
    use crate::utils::test::{TestDatasetGenerator, copy_test_data_to_tmp};
    use arrow::array::AsArray;
    use arrow::datatypes::{Int32Type, UInt32Type};
    use arrow_array::{RecordBatch, UInt32Array, record_batch};
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use futures::TryStreamExt;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_file::version::LanceFileVersion;
    use lance_index::{IndexType, scalar::ScalarIndexParams};
    use lance_table::feature_flags::FLAG_DELETION_FILES;
    use lance_table::io::deletion::relative_deletion_file_path;
    use lance_table::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
    use rstest::rstest;
    use std::collections::HashSet;
    use std::ops::Range;
    use std::sync::Arc;

    #[tokio::test]
    async fn test_delete_true_legacy_fixture() {
        let tmp_dir = copy_test_data_to_tmp("v0.7.5/with_deletions").unwrap();
        let mut dataset = Dataset::open(&tmp_dir.path_str()).await.unwrap();
        assert_eq!(dataset.count_rows(None).await.unwrap(), 90);

        let result = dataset.delete("true").await.unwrap();
        assert_eq!(dataset.count_rows(None).await.unwrap(), 0);
        assert_eq!(dataset.delete("true").await.unwrap().num_deleted_rows, 0);
        assert_eq!(result.num_deleted_rows, 90);
    }

    #[rstest]
    #[case::missing_physical_count(None, Some(1), true)]
    #[case::missing_deletion_count(Some(3), None, true)]
    #[case::untrusted_physical_count(Some(2), Some(1), false)]
    #[tokio::test]
    async fn test_delete_true_staged_fragment_count(
        #[case] physical_rows: Option<usize>,
        #[case] num_deleted_rows: Option<usize>,
        #[case] has_writer_version: bool,
    ) {
        let mut dataset = InsertBuilder::new("memory://")
            .execute(vec![record_batch!(("i", Int32, [1, 2, 3])).unwrap()])
            .await
            .unwrap();
        assert_eq!(dataset.delete("i = 1").await.unwrap().num_deleted_rows, 1);
        let manifest = Arc::make_mut(&mut dataset.manifest);
        if !has_writer_version {
            manifest.writer_version = None;
        }
        let fragment = &mut Arc::make_mut(&mut manifest.fragments)[0];
        fragment.physical_rows = physical_rows;
        fragment.deletion_file.as_mut().unwrap().num_deleted_rows = num_deleted_rows;

        let version = dataset.version().version;
        let staged = DeleteBuilder::new(Arc::new(dataset), "true")
            .execute_uncommitted()
            .await
            .unwrap();
        assert_eq!(staged.num_deleted_rows, 2);
        assert!(staged.affected_rows.is_none());
        assert_eq!(staged.transaction.read_version, version);
        assert!(matches!(
            staged.transaction.operation,
            Operation::Delete { updated_fragments, deleted_fragment_ids, predicate }
                if updated_fragments.is_empty() && deleted_fragment_ids == [0] && predicate == "true"
        ));
    }

    #[tokio::test]
    async fn test_delete_true_count_error_does_not_commit() {
        let tmp_dir = copy_test_data_to_tmp("v0.7.5/with_deletions").unwrap();
        let mut dataset = Dataset::open(&tmp_dir.path_str()).await.unwrap();
        let version = dataset.version().version;
        let fragment = &dataset.fragments()[0];
        let relative_path =
            relative_deletion_file_path(fragment.id, fragment.deletion_file.as_ref().unwrap());
        std::fs::remove_file(tmp_dir.std_path().join(&relative_path)).unwrap();

        let error = dataset.delete("true").await.unwrap_err();
        assert!(error.is_not_found(), "{error}");
        assert!(error.to_string().contains(&relative_path), "{error}");
        assert_eq!(dataset.latest_version_id().await.unwrap(), version);
    }

    #[rstest]
    #[case::missing_physical_count(None)]
    #[case::contradictory_manifest_counts(Some(3))]
    #[tokio::test]
    async fn test_delete_true_invalid_fragment_counts_do_not_commit(
        #[case] physical_rows: Option<usize>,
    ) {
        let tmp_dir = TempStrDir::default();
        let mut dataset = InsertBuilder::new(tmp_dir.as_str())
            .execute(vec![record_batch!(("i", Int32, [1, 2, 3])).unwrap()])
            .await
            .unwrap();
        dataset.delete("i = 1").await.unwrap();
        let version = dataset.version().version;
        let manifest = Arc::make_mut(&mut dataset.manifest);
        let fragment = &mut Arc::make_mut(&mut manifest.fragments)[0];
        fragment.physical_rows = physical_rows;
        fragment.deletion_file.as_mut().unwrap().num_deleted_rows = Some(4);

        let staged_error = DeleteBuilder::new(Arc::new(dataset.clone()), "true")
            .execute_uncommitted()
            .await
            .unwrap_err();
        let committed_error = dataset.delete("true").await.unwrap_err();
        for error in [staged_error, committed_error] {
            assert!(matches!(error, Error::CorruptFile { .. }), "{error}");
            assert!(
                error
                    .to_string()
                    .contains("Fragment 0 has 4 deleted rows but only 3 physical rows"),
                "{error}"
            );
        }
        let reopened = Dataset::open(tmp_dir.as_str()).await.unwrap();
        assert_eq!(reopened.version().version, version);
        assert_eq!(reopened.count_rows(None).await.unwrap(), 2);
    }

    #[tokio::test]
    async fn test_delete_true_counts_fileless_fragments_in_u64() {
        let mut dataset = InsertBuilder::new("memory://")
            .execute(vec![record_batch!(("i", Int32, [1])).unwrap()])
            .await
            .unwrap();
        // Only stage the delete so this tests aggregation without materializing
        // the rows or computing fragment offsets for a new manifest.
        Arc::make_mut(&mut dataset.manifest).fragments = Arc::new(
            [0, 1 << 31, 1 << 31]
                .into_iter()
                .enumerate()
                .map(|(id, rows)| {
                    let mut fragment = Fragment::new(id as u64);
                    fragment.physical_rows = Some(rows);
                    fragment
                })
                .collect(),
        );

        let staged = DeleteBuilder::new(Arc::new(dataset), "true")
            .execute_uncommitted()
            .await
            .unwrap();
        assert_eq!(staged.num_deleted_rows, 1_u64 << 32);
    }

    #[rstest]
    #[tokio::test]
    async fn test_delete_with_partial_scalar_index(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)] version: LanceFileVersion,
        #[values(false, true)] enable_stable_row_ids: bool,
    ) {
        let batch = record_batch!(("i", UInt32, (0..30).collect::<Vec<_>>())).unwrap();
        let mut dataset = InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                max_rows_per_file: 10,
                data_storage_version: Some(version),
                enable_stable_row_ids,
                ..Default::default()
            })
            .execute(vec![batch])
            .await
            .unwrap();
        // The index leaves out the middle fragment, so the scan reads that one apart
        // from its neighbours and the matched rows arrive out of address order.
        let segment = dataset
            .create_index_builder(&["i"], IndexType::BTree, &ScalarIndexParams::default())
            .fragments(vec![0, 2])
            .execute_uncommitted()
            .await
            .unwrap();
        dataset
            .commit_existing_index_segments("i_idx", "i", vec![segment])
            .await
            .unwrap();

        let result = dataset.delete("i >= 5").await.unwrap();
        assert_eq!(result.num_deleted_rows, 25);
        dataset.validate().await.unwrap();
        let remaining = dataset.scan().try_into_batch().await.unwrap();
        assert_eq!(
            remaining["i"].as_primitive::<UInt32Type>().values(),
            &[0, 1, 2, 3, 4]
        );
    }

    #[rstest]
    #[tokio::test]
    async fn test_delete(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
        #[values(false, true)] with_scalar_index: bool,
    ) {
        fn sequence_data(range: Range<u32>) -> RecordBatch {
            let schema = Arc::new(ArrowSchema::new(vec![
                ArrowField::new("i", DataType::UInt32, false),
                ArrowField::new("x", DataType::UInt32, false),
            ]));
            RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(UInt32Array::from_iter_values(range.clone())),
                    Arc::new(UInt32Array::from_iter_values(range.map(|v| v * 2))),
                ],
            )
            .unwrap()
        }
        // Write a dataset
        let tmp_dir = TempStrDir::default();
        let tmp_path = tmp_dir.as_str().to_string();
        let data = sequence_data(0..100);
        // Split over two files.
        let batches = vec![data.slice(0, 50), data.slice(50, 50)];
        let mut dataset = TestDatasetGenerator::new(batches, data_storage_version)
            .make_hostile(&tmp_path)
            .await;

        if with_scalar_index {
            dataset
                .create_index(
                    &["i"],
                    IndexType::Scalar,
                    Some("scalar_index".to_string()),
                    &ScalarIndexParams::default(),
                    false,
                )
                .await
                .unwrap();
        }

        // Delete nothing
        let result = dataset.delete("i < 0").await.unwrap();
        assert_eq!(result.num_deleted_rows, 0);
        dataset.validate().await.unwrap();

        // We should not have any deletion file still
        let fragments = dataset.get_fragments();
        assert_eq!(fragments.len(), 2);
        assert_eq!(dataset.count_fragments(), 2);
        assert_eq!(dataset.count_deleted_rows().await.unwrap(), 0);
        assert_eq!(dataset.manifest.max_fragment_id(), Some(1));
        assert!(fragments[0].metadata().deletion_file.is_none());
        assert!(fragments[1].metadata().deletion_file.is_none());

        // Delete rows
        let result = dataset.delete("i < 10 OR i >= 90").await.unwrap();
        assert_eq!(result.num_deleted_rows, 20);
        dataset.validate().await.unwrap();

        // Verify result:
        // There should be a deletion file in the metadata
        let fragments = dataset.get_fragments();
        assert_eq!(fragments.len(), 2);
        assert_eq!(dataset.count_fragments(), 2);
        assert!(fragments[0].metadata().deletion_file.is_some());
        assert!(fragments[1].metadata().deletion_file.is_some());
        assert_eq!(
            fragments[0]
                .metadata()
                .deletion_file
                .as_ref()
                .unwrap()
                .num_deleted_rows,
            Some(10)
        );
        assert_eq!(
            fragments[1]
                .metadata()
                .deletion_file
                .as_ref()
                .unwrap()
                .num_deleted_rows,
            Some(10)
        );

        // The deletion file should contain 20 rows
        assert_eq!(dataset.count_deleted_rows().await.unwrap(), 20);
        // First fragment has 0..10 deleted
        let deletion_vector = fragments[0].get_deletion_vector().await.unwrap().unwrap();
        assert_eq!(deletion_vector.len(), 10);
        assert_eq!(
            deletion_vector.iter().collect::<HashSet<_>>(),
            (0..10).collect::<HashSet<_>>()
        );
        // Second fragment has 90..100 deleted
        let deletion_vector = fragments[1].get_deletion_vector().await.unwrap().unwrap();
        assert_eq!(deletion_vector.len(), 10);
        // The second fragment starts at 50, so 90..100 becomes 40..50 in local row ids.
        assert_eq!(
            deletion_vector.iter().collect::<HashSet<_>>(),
            (40..50).collect::<HashSet<_>>()
        );
        let second_deletion_file = fragments[1].metadata().deletion_file.clone().unwrap();

        // Delete more rows (only 10 new rows since 0..10 already deleted)
        let result = dataset.delete("i < 20").await.unwrap();
        assert_eq!(result.num_deleted_rows, 10);
        dataset.validate().await.unwrap();

        // Verify result
        assert_eq!(dataset.count_deleted_rows().await.unwrap(), 30);
        let fragments = dataset.get_fragments();
        assert_eq!(fragments.len(), 2);
        assert!(fragments[0].metadata().deletion_file.is_some());
        let deletion_vector = fragments[0].get_deletion_vector().await.unwrap().unwrap();
        assert_eq!(deletion_vector.len(), 20);
        assert_eq!(
            deletion_vector.iter().collect::<HashSet<_>>(),
            (0..20).collect::<HashSet<_>>()
        );
        // Second deletion vector was not rewritten
        assert_eq!(
            fragments[1].metadata().deletion_file.as_ref().unwrap(),
            &second_deletion_file
        );

        // Delete full fragment (50 rows remaining in fragment 1, 10 already deleted)
        let result = dataset.delete("i >= 50").await.unwrap();
        assert_eq!(result.num_deleted_rows, 40);
        dataset.validate().await.unwrap();

        // Verify second fragment is fully gone
        let fragments = dataset.get_fragments();
        assert_eq!(fragments.len(), 1);
        assert_eq!(dataset.count_fragments(), 1);
        assert_eq!(fragments[0].id(), 0);

        // Verify the count_deleted_rows only contains the rows from the first fragment
        // i.e. - deleted_rows from the fragment that has been deleted are not counted
        assert_eq!(dataset.count_deleted_rows().await.unwrap(), 20);

        // Append after delete
        let data = sequence_data(0..100);
        let write_params = WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        };
        let dataset = InsertBuilder::new(Arc::new(dataset))
            .with_params(&write_params)
            .execute(vec![data])
            .await
            .unwrap();

        dataset.validate().await.unwrap();

        let fragments = dataset.get_fragments();
        assert_eq!(fragments.len(), 2);
        assert_eq!(dataset.count_fragments(), 2);
        // Fragment id picks up where we left off
        assert_eq!(fragments[0].id(), 0);
        assert_eq!(fragments[1].id(), 2);
        assert_eq!(dataset.manifest.max_fragment_id(), Some(2));
    }

    #[tokio::test]
    async fn test_delete_with_single_scanner() {
        fn sequence_data(range: Range<u32>) -> RecordBatch {
            let schema = Arc::new(ArrowSchema::new(vec![
                ArrowField::new("i", DataType::UInt32, false),
                ArrowField::new("x", DataType::UInt32, false),
            ]));
            RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(UInt32Array::from_iter_values(range.clone())),
                    Arc::new(UInt32Array::from_iter_values(range.map(|v| v * 2))),
                ],
            )
            .unwrap()
        }

        // Create dataset with multiple fragments
        let tmp_dir = TempStrDir::default();
        let tmp_path = tmp_dir.as_str().to_string();

        // Create 5 fragments with 100 rows each
        let mut batches = Vec::new();
        for i in 0..5 {
            let start = i * 100;
            let end = (i + 1) * 100;
            let data = sequence_data(start..end);
            batches.push(data);
        }

        let mut dataset = TestDatasetGenerator::new(batches, LanceFileVersion::Stable)
            .make_hostile(&tmp_path)
            .await;

        // Delete rows across multiple fragments using the new scanner-based implementation
        let predicate = "i >= 50 AND i < 150";
        dataset.delete(predicate).await.unwrap();

        // Verify the deletion worked correctly
        let mut scanner = dataset.scan();
        scanner.filter(predicate).unwrap();
        let count = scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_fold(0, |acc, batch| async move { Ok(acc + batch.num_rows()) })
            .await
            .unwrap();

        assert_eq!(
            count, 0,
            "All rows matching the predicate should be deleted"
        );

        // Verify that rows outside the predicate still exist
        let mut remaining_scanner = dataset.scan();
        remaining_scanner.filter("i < 50 OR i >= 150").unwrap();
        let remaining_count = remaining_scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_fold(0, |acc, batch| async move { Ok(acc + batch.num_rows()) })
            .await
            .unwrap();

        assert_eq!(
            remaining_count, 400,
            "400 rows should remain after deletion"
        );

        // Check that fragments were handled correctly
        let fragments = dataset.get_fragments();
        assert!(fragments.len() == 5, "All fragments should still exist");

        // Fragment 0 (rows 0-99) should have 50 deletions (50-99)
        let frag0_dv = fragments[0].get_deletion_vector().await.unwrap().unwrap();
        assert_eq!(frag0_dv.len(), 50);

        // Fragment 1 (rows 100-199) should be fully deleted or have 50 deletions (100-149)
        let frag1_dv = fragments[1].get_deletion_vector().await.unwrap().unwrap();
        assert_eq!(frag1_dv.len(), 50);
    }

    #[tokio::test]
    async fn test_delete_false_predicate_still_commits() {
        fn sequence_data(range: Range<u32>) -> RecordBatch {
            let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                "i",
                DataType::UInt32,
                false,
            )]));
            RecordBatch::try_new(schema, vec![Arc::new(UInt32Array::from_iter_values(range))])
                .unwrap()
        }

        let tmp_dir = TempStrDir::default();
        let tmp_path = tmp_dir.as_str().to_string();

        let data = sequence_data(0..100);
        let mut dataset = TestDatasetGenerator::new(vec![data], LanceFileVersion::Stable)
            .make_hostile(&tmp_path)
            .await;

        let initial_version = dataset.version().version;

        // Delete with false predicate - should still commit but not delete anything
        let result = dataset.delete("false").await.unwrap();
        assert_eq!(result.num_deleted_rows, 0);

        // Verify version incremented (commit happened)
        assert_eq!(dataset.version().version, initial_version + 1);

        // Verify no rows were deleted
        assert_eq!(dataset.count_rows(None).await.unwrap(), 100);
        let fragments = dataset.get_fragments();
        assert_eq!(fragments.len(), 1);
        assert!(fragments[0].metadata().deletion_file.is_none());
    }

    #[rstest]
    #[case::disjoint(2)]
    #[case::overlap_first_fragment(1)]
    #[case::overlap_second_fragment(5)]
    #[tokio::test]
    async fn staged_delete_across_two_commits(
        #[case] moved: u32,
        #[values(false, true)] update_first: bool,
        #[values(false, true)] stable_ids: bool,
    ) {
        async fn values(dataset: &Dataset) -> Vec<u32> {
            let batch = dataset.scan().try_into_batch().await.unwrap();
            let mut rows = batch["i"].as_primitive::<UInt32Type>().values().to_vec();
            rows.sort_unstable();
            rows
        }

        let dir = TempStrDir::default();
        let data = record_batch!(("i", UInt32, (0..8).collect::<Vec<u32>>())).unwrap();
        let base = InsertBuilder::new(dir.as_str())
            .with_params(&WriteParams {
                max_rows_per_file: 4,
                enable_stable_row_ids: stable_ids,
                ..Default::default()
            })
            .execute(vec![data])
            .await
            .unwrap();
        assert_eq!(base.fragments().len(), 2);
        let pending = DeleteBuilder::new(Arc::new(base.clone()), "i IN (1, 5)")
            .execute_uncommitted()
            .await
            .unwrap();
        let move_row = async |dataset: Arc<Dataset>| {
            UpdateBuilder::new(dataset)
                .update_where(&format!("i = {moved}"))
                .unwrap()
                .set("i", "i + 100")
                .unwrap()
                .build()
                .unwrap()
                .execute()
                .await
                .unwrap()
                .new_dataset
        };
        let delete_zero = async |dataset| {
            DeleteBuilder::new(dataset, "i = 0")
                .execute()
                .await
                .unwrap()
                .new_dataset
        };
        let current = Arc::new(base.clone());
        let winner = if update_first {
            delete_zero(move_row(current).await).await
        } else {
            move_row(delete_zero(current).await).await
        };
        let result = CommitBuilder::new(dir.as_str())
            .with_max_retries(0)
            .with_affected_rows(pending.affected_rows.unwrap())
            .execute(pending.transaction)
            .await;
        let head = Dataset::open(dir.as_str()).await.unwrap();
        let overlaps = moved == 1 || moved == 5;
        if overlaps {
            let error = result.unwrap_err();
            assert!(
                matches!(error, Error::RetryableCommitConflict { .. }),
                "{error}"
            );
            assert_eq!(head.version_id(), winner.version_id());
            assert_eq!(
                head.read_transaction().await.unwrap().unwrap().uuid,
                winner.read_transaction().await.unwrap().unwrap().uuid
            );
        } else {
            assert_eq!(result.unwrap().version_id(), winner.version_id() + 1);
            assert_eq!(head.version_id(), winner.version_id() + 1);
        }
        let mut expected = (1..8)
            .filter(|&i| i != moved && (overlaps || (i != 1 && i != 5)))
            .collect::<Vec<_>>();
        expected.push(moved + 100);
        assert_eq!(values(&head).await, expected);
        assert_eq!(values(&base).await, (0..8).collect::<Vec<_>>());
    }

    #[tokio::test]
    async fn test_delete_execute_uncommitted_preserves_affected_rows_for_rebase() {
        fn sequence_data(range: Range<u32>) -> RecordBatch {
            let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                "i",
                DataType::UInt32,
                false,
            )]));
            RecordBatch::try_new(schema, vec![Arc::new(UInt32Array::from_iter_values(range))])
                .unwrap()
        }

        let tmp_dir = TempStrDir::default();
        let tmp_path = tmp_dir.as_str().to_string();

        let dataset = InsertBuilder::new(&tmp_path)
            .execute(vec![sequence_data(0..100)])
            .await
            .unwrap();
        let initial_version = dataset.version().version;

        let staged_delete = DeleteBuilder::new(Arc::new(dataset.clone()), "i < 10")
            .execute_uncommitted()
            .await
            .unwrap();

        let dataset_before_commit = Dataset::open(&tmp_path).await.unwrap();
        assert_eq!(dataset_before_commit.version().version, initial_version);
        assert_eq!(dataset_before_commit.count_rows(None).await.unwrap(), 100);

        assert_eq!(staged_delete.num_deleted_rows, 10);
        assert!(staged_delete.affected_rows.is_some());
        assert_eq!(staged_delete.transaction.read_version, initial_version);
        match &staged_delete.transaction.operation {
            Operation::Delete {
                updated_fragments,
                deleted_fragment_ids,
                predicate,
            } => {
                assert_eq!(predicate, "i < 10");
                assert_eq!(updated_fragments.len(), 1);
                assert!(deleted_fragment_ids.is_empty());
            }
            other => panic!("expected delete transaction, got {other:?}"),
        }

        DeleteBuilder::new(Arc::new(dataset.clone()), "i >= 10 AND i < 20")
            .execute()
            .await
            .unwrap();

        let mut commit_builder = CommitBuilder::new(&tmp_path);
        if let Some(affected_rows) = staged_delete.affected_rows {
            commit_builder = commit_builder.with_affected_rows(affected_rows);
        }
        let committed = commit_builder
            .execute(staged_delete.transaction)
            .await
            .unwrap();
        assert_eq!(committed.version().version, initial_version + 2);
        assert_eq!(committed.count_rows(None).await.unwrap(), 80);
    }

    #[tokio::test]
    async fn test_concurrent_delete_with_retries() {
        use futures::future::try_join_all;
        use tokio::sync::Barrier;

        fn sequence_data(range: Range<u32>) -> RecordBatch {
            let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                "i",
                DataType::UInt32,
                false,
            )]));
            RecordBatch::try_new(schema, vec![Arc::new(UInt32Array::from_iter_values(range))])
                .unwrap()
        }

        let tmp_dir = TempStrDir::default();
        let tmp_path = tmp_dir.as_str().to_string();

        let data = sequence_data(0..100);
        let dataset = TestDatasetGenerator::new(vec![data], LanceFileVersion::Stable)
            .make_hostile(&tmp_path)
            .await;

        let concurrency = 3;
        let barrier = Arc::new(Barrier::new(concurrency as usize));
        let mut handles = Vec::new();

        // Create multiple concurrent delete operations targeting the same overlapping range
        // All tasks try to delete the same set of rows (0-49), creating maximum conflict
        for _i in 0..concurrency {
            let dataset_ref = Arc::new(dataset.clone());
            let barrier_ref = barrier.clone();

            let handle = tokio::spawn(async move {
                barrier_ref.wait().await;

                DeleteBuilder::new(dataset_ref, "i < 50") // All tasks delete the same rows
                    .conflict_retries(5)
                    .execute()
                    .await
            });
            handles.push(handle);
        }

        // All tasks should complete successfully with retry-based conflict resolution
        let results = try_join_all(handles).await.unwrap();

        // All delete operations should succeed
        for result in &results {
            assert!(
                result.is_ok(),
                "Delete operation should succeed with retries"
            );
        }

        // Get the final dataset from any successful result
        let final_result = results.into_iter().find_map(|r| r.ok()).unwrap();
        let final_dataset = final_result.new_dataset;

        // Rows 0-49 should be deleted, rows 50-99 should remain
        assert_eq!(final_dataset.count_rows(None).await.unwrap(), 50);

        // Verify the remaining data is rows 50-99
        let data = final_dataset.scan().try_into_batch().await.unwrap();
        let remaining_values: Vec<u32> = data["i"].as_primitive::<UInt32Type>().values().to_vec();
        let expected: Vec<u32> = (50..100).collect();
        assert_eq!(remaining_values, expected);

        // Check that we have the expected fragment structure
        let fragments = final_dataset.get_fragments();
        assert_eq!(
            fragments.len(),
            1,
            "Should have one fragment with deletion vector"
        );

        // The fragment should have a deletion vector with 50 deleted rows
        let deletion_vector = fragments[0].get_deletion_vector().await.unwrap().unwrap();
        assert_eq!(deletion_vector.len(), 50, "Should have 50 deleted rows");

        // Check that the deletion vector contains rows 0-49
        let mut deleted_rows: Vec<u32> = deletion_vector.iter().collect();
        deleted_rows.sort();
        let expected_deleted: Vec<u32> = (0..50).collect();
        assert_eq!(deleted_rows, expected_deleted);
    }

    /// A delete that overlaps rows a concurrent delete already removed rebases
    /// without a retryable conflict: the two deletion vectors union, and deleting
    /// an already-deleted row is a no-op. See #6149.
    #[rstest]
    #[tokio::test]
    async fn test_overlapping_delete_rebases_without_retry(
        #[values(false, true)] enable_stable_row_ids: bool,
    ) {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "i",
            DataType::UInt32,
            false,
        )]));
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(UInt32Array::from_iter_values(0..10))])
                .unwrap();
        let dataset = InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                enable_stable_row_ids,
                ..Default::default()
            })
            .execute(vec![batch.clone()])
            .await
            .unwrap();
        assert_eq!(dataset.get_fragments().len(), 1);

        let mut base = dataset.clone();
        let stale = dataset.clone();
        base.delete("i < 3").await.unwrap();

        // Rows 0..3 are already gone and 3..5 are still live, so the stale delete
        // covers both an overlapping and a new range.
        let result = DeleteBuilder::new(Arc::new(stale), "i < 5")
            .conflict_retries(0)
            .execute()
            .await
            .unwrap();
        // Only 3..5 are newly removed; 0..3 were already deleted.
        assert_eq!(result.num_deleted_rows, 2);
        assert_eq!(result.new_dataset.version().version, 3);
        assert_eq!(result.new_dataset.count_rows(None).await.unwrap(), 5);

        let remaining = result.new_dataset.scan().try_into_batch().await.unwrap();
        assert_eq!(
            remaining["i"].as_primitive::<UInt32Type>().values(),
            &(5..10).collect::<Vec<u32>>()[..]
        );

        // A delete whose rows a single concurrent delete already removed also
        // commits, and reports that it removed nothing. (With more than one
        // concurrent delete in between, the row-history check still retries on
        // the intermediate mask; that case is not covered here.)
        let dataset = InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                enable_stable_row_ids,
                ..Default::default()
            })
            .execute(vec![batch])
            .await
            .unwrap();
        let mut base = dataset.clone();
        let fully_stale = dataset.clone();
        base.delete("i < 3").await.unwrap();
        let fully_overlapped = DeleteBuilder::new(Arc::new(fully_stale), "i < 3")
            .conflict_retries(0)
            .execute()
            .await
            .unwrap();
        assert_eq!(fully_overlapped.num_deleted_rows, 0);
        assert_eq!(fully_overlapped.new_dataset.version().version, 3);
        assert_eq!(
            fully_overlapped.new_dataset.count_rows(None).await.unwrap(),
            7
        );
    }

    #[tokio::test]
    #[rstest]
    async fn test_delete_concurrency(#[values(false, true)] enable_stable_row_ids: bool) {
        use crate::{
            dataset::{InsertBuilder, ReadParams, WriteParams, builder::DatasetBuilder},
            session::Session,
            utils::test::ThrottledStoreWrapper,
        };
        use futures::future::try_join_all;
        use lance_io::storage::StorageParams;
        use lance_io::utils::testing::DelayConfig;
        use tokio::sync::Barrier;

        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::UInt32,
            false,
        )]));
        let concurrency = 3;
        let initial_data = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(UInt32Array::from_iter_values(
                0..(concurrency * 10),
            ))],
        )
        .unwrap();

        // Increase likelihood of contention by throttling the store
        let throttled = Arc::new(ThrottledStoreWrapper {
            config: DelayConfig {
                wait_list_per_call: Duration::from_millis(1),
                wait_get_per_call: Duration::from_millis(1),
                ..Default::default()
            },
        });
        let session = Arc::new(Session::default());

        let mut dataset = InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                store_params: Some(StorageParams {
                    backend_wrappers: vec![throttled.clone()],
                    ..Default::default()
                }),
                session: Some(session.clone()),
                enable_stable_row_ids,
                ..Default::default()
            })
            .execute(vec![initial_data])
            .await
            .unwrap();

        let barrier = Arc::new(Barrier::new(concurrency as usize));
        let mut handles = Vec::new();
        for i in 0..concurrency {
            let session_ref = session.clone();
            let barrier_ref = barrier.clone();
            let throttled_ref = throttled.clone();
            let handle = tokio::task::spawn(async move {
                let dataset = DatasetBuilder::from_uri("memory://")
                    .with_read_params(ReadParams {
                        store_params: Some(StorageParams {
                            backend_wrappers: vec![throttled_ref.clone()],
                            ..Default::default()
                        }),
                        session: Some(session_ref.clone()),
                        ..Default::default()
                    })
                    .load()
                    .await
                    .unwrap();

                barrier_ref.wait().await;

                // Each task deletes a different range of rows to avoid complete overlap
                let start = i * 10;
                let end = (i + 1) * 10;
                DeleteBuilder::new(
                    Arc::new(dataset),
                    format!("id >= {} AND id < {}", start, end),
                )
                .conflict_retries(5)
                .execute()
                .await
                .unwrap()
            });
            handles.push(handle);
        }

        try_join_all(handles).await.unwrap();

        dataset.checkout_latest().await.unwrap();

        // All rows should be deleted since each task deleted a non-overlapping range
        let remaining_count = dataset.count_rows(None).await.unwrap();
        assert_eq!(remaining_count, 0, "All rows should be deleted");

        // Verify no fragments remain or they are all empty
        let fragments = dataset.get_fragments();
        if !fragments.is_empty() {
            // If fragments exist, they should all have deletion vectors covering all rows
            for fragment in &fragments {
                let deletion_vector = fragment.get_deletion_vector().await.unwrap();
                assert!(
                    deletion_vector.is_some(),
                    "Fragment should have deletion vector if any rows remain"
                );
            }
        }
    }

    #[tokio::test]
    #[rstest]
    async fn test_delete_true_update_conflict(#[values(false, true)] enable_stable_row_ids: bool) {
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::UInt32, false),
            ArrowField::new("value", DataType::UInt32, false),
        ]));

        // Create two batches to ensure multiple fragments
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt32Array::from_iter_values(0..100)),
                Arc::new(UInt32Array::from_iter_values(std::iter::repeat_n(100, 100))),
            ],
        )
        .unwrap();

        let dataset = InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                enable_stable_row_ids,
                max_rows_per_file: 50,
                ..Default::default()
            })
            .execute(vec![batch])
            .await
            .unwrap();

        // Verify we have 2 fragments initially
        assert_eq!(dataset.get_fragments().len(), 2);
        assert_eq!(dataset.count_rows(None).await.unwrap(), 100);

        let dataset_arc = Arc::new(dataset);
        let delete_job = DeleteJob {
            dataset: dataset_arc.clone(),
            filter: ExprFilter::Sql("true".to_string()),
            deletion_options: DeletionWriteOptions::default(),
            transaction_properties: None,
        };
        let delete_data = delete_job.execute_impl().await.unwrap();

        // Verify delete preparation captured all fragments for deletion
        assert_eq!(delete_data.deletions.removed_fragment_ids.len(), 2);
        assert!(delete_data.deletions.updated.is_empty());

        // Run a concurrent update operation that commits
        let update_job = UpdateBuilder::new(dataset_arc.clone())
            .update_where("id < 25")
            .unwrap() // Update first 25 rows
            .set("value", "value + 1000")
            .unwrap()
            .build()
            .unwrap();
        let update_result = update_job.execute().await.unwrap();
        assert_eq!(
            update_result.new_dataset.count_rows(None).await.unwrap(),
            100
        );

        // Now try to commit the delete operation using the stale dataset reference
        // This should fail because the delete was planning to delete fragments that
        // have been modified by the update
        let result = delete_job.commit(dataset_arc.clone(), delete_data).await;

        // When deleting everything with delete("true"), the operation should succeed
        // but it might not delete all rows if concurrent updates moved some rows
        assert!(
            matches!(&result, Err(Error::RetryableCommitConflict { .. })),
            "Expected retryable conflict due to concurrent update, got {:?}",
            result
        );

        // Also verify with the retry mechanism that it works correctly
        let final_result = DeleteBuilder::new(dataset_arc, "true")
            .conflict_retries(5)
            .execute()
            .await
            .unwrap();
        // All rows should be deleted, including the updated ones
        assert_eq!(final_result.num_deleted_rows, 100);
        assert_eq!(final_result.new_dataset.count_rows(None).await.unwrap(), 0);
    }

    #[rstest]
    #[case::literal_lower(
        "ts BETWEEN TIMESTAMP '1970-01-01 00:00:00.5' AND upper_bound",
        &[3, 4], &[5], &[0, 1, 2, 5],
    )]
    #[case::literal_upper_negated(
        "ts NOT BETWEEN lower_bound AND TIMESTAMP '1969-12-31 23:59:59.5'",
        &[0, 2, 3, 4], &[1, 5], &[1, 5],
    )]
    #[case::literal_probe(
        "TIMESTAMP '1969-12-31 23:59:59.5' BETWEEN ts AND upper_bound",
        &[0, 1], &[5], &[2, 3, 4, 5],
    )]
    #[tokio::test]
    async fn test_delete_with_mixed_timestamp_bounds(
        #[case] predicate: &str,
        #[case] selected_ids: &[u32],
        #[case] unknown_ids: &[u32],
        #[case] surviving_ids: &[u32],
    ) {
        fn ids(batch: &RecordBatch) -> &[u32] {
            batch["id"].as_primitive::<UInt32Type>().values().as_ref()
        }

        let timestamps = vec![Some(-2), Some(-1), Some(0), Some(1), Some(2), None];
        let ts = arrow_array::TimestampSecondArray::from(timestamps);
        // Under NOT BETWEEN, a NULL lower bound gives UNKNOWN at -1 second
        // and TRUE at zero when the upper bound is -0.5 seconds.
        let lower_bound = arrow_array::TimestampMicrosecondArray::from(vec![
            Some(-1_000_000),
            None,
            None,
            Some(-3_000_000),
            Some(-3_000_000),
            Some(-3_000_000),
        ]);
        let upper_bound = arrow_array::TimestampMicrosecondArray::from(vec![3_000_000; 6]);
        let ids_array: arrow_array::ArrayRef = Arc::new(UInt32Array::from_iter_values(0..6));
        let batch = RecordBatch::try_from_iter([
            ("id", ids_array),
            ("ts", Arc::new(ts)),
            ("lower_bound", Arc::new(lower_bound)),
            ("upper_bound", Arc::new(upper_bound)),
        ])
        .unwrap();
        let params = WriteParams {
            max_rows_per_file: 3,
            ..Default::default()
        };
        let mut dataset = InsertBuilder::new("memory://")
            .with_params(&params)
            .execute(vec![batch])
            .await
            .unwrap();
        assert_eq!(dataset.count_fragments(), 2);

        let mut scan = dataset.scan();
        scan.project(&["id"]).unwrap();
        let selected = scan
            .filter(predicate)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let count = dataset
            .count_rows(Some(predicate.to_owned()))
            .await
            .unwrap();
        let unknown = scan
            .filter(&format!("({predicate}) IS NULL"))
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        dataset.delete(predicate).await.unwrap();
        let surviving = dataset
            .scan()
            .project(&["id"])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();

        assert_eq!(
            (ids(&selected), count, ids(&unknown), ids(&surviving)),
            (selected_ids, selected_ids.len(), unknown_ids, surviving_ids)
        );
    }

    #[tokio::test]
    async fn test_delete_with_expr_filter() {
        use datafusion::prelude::{col, lit};

        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "i",
            DataType::UInt32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(UInt32Array::from_iter_values(0..100u32))],
        )
        .unwrap();

        let mut dataset = InsertBuilder::new("memory://")
            .execute(vec![batch])
            .await
            .unwrap();

        // Delete rows where i < 10 using an Expr filter
        let expr = col("i").lt(lit(10u32));
        let result = DeleteBuilder::from_expr(Arc::new(dataset.clone()), expr)
            .execute()
            .await
            .unwrap();

        assert_eq!(result.num_deleted_rows, 10);

        dataset.checkout_latest().await.unwrap();
        assert_eq!(dataset.count_rows(None).await.unwrap(), 90);
    }

    /// A compound item of an `IN` list on an `Int8` struct field keeps numeric
    /// promotion, so the delete removes only the row that matches: `100 + 100`
    /// is not the -56 it wraps to as `Int8`, and `x + 128` adds as `Int64`.
    #[rstest]
    #[case::constant_sum("s.q IN (100 + 100, 44)", 2)]
    #[case::column_sum("s.q IN (x + 128)", 3)]
    #[tokio::test]
    async fn test_delete_in_list_compound_items_on_int8_field(
        #[case] predicate: &str,
        #[case] deleted: i64,
    ) {
        use arrow_array::{ArrayRef, Int8Array, Int64Array, StructArray};

        let q = StructArray::from(vec![(
            Arc::new(ArrowField::new("q", DataType::Int8, true)),
            Arc::new(Int8Array::from(vec![0, -56, 44, 1, 4])) as ArrayRef,
        )]);
        let batch = RecordBatch::try_from_iter([
            (
                "id",
                Arc::new(Int64Array::from_iter_values(0..5)) as ArrayRef,
            ),
            (
                "x",
                Arc::new(Int64Array::from(vec![0, 0, 0, -127, 0])) as ArrayRef,
            ),
            ("s", Arc::new(q) as ArrayRef),
        ])
        .unwrap();
        let dir = TempStrDir::default();
        let mut dataset = InsertBuilder::new(dir.as_str())
            .execute(vec![batch])
            .await
            .unwrap();
        dataset.delete(predicate).await.unwrap();

        let batch = Dataset::open(dir.as_str())
            .await
            .unwrap()
            .scan()
            .try_into_batch()
            .await
            .unwrap();
        let mut ids = batch["id"]
            .as_primitive::<arrow::datatypes::Int64Type>()
            .values()
            .to_vec();
        ids.sort();
        let expected = (0..5).filter(|id| *id != deleted).collect::<Vec<_>>();
        assert_eq!(ids, expected, "{predicate}");
    }

    #[tokio::test]
    async fn delete_reclaims_external_deletion_files_on_confirmed_conflict() {
        let dir = TempStrDir::default();
        let batch = record_batch!(("id", Int32, [0, 1, 2, 3])).unwrap();
        let mut dataset = InsertBuilder::new(dir.as_str())
            .with_params(&WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_1),
                ..Default::default()
            })
            .execute(vec![batch.clone()])
            .await
            .unwrap();
        dataset
            .update_config(HashMap::from([(
                "lance.deletions.inline_max_bytes".to_string(),
                "0".to_string(),
            )]))
            .await
            .unwrap();

        let dataset = Arc::new(dataset);
        let delete_job = DeleteJob {
            dataset: dataset.clone(),
            filter: ExprFilter::Sql("id = 1".to_string()),
            deletion_options: DeletionWriteOptions::default(),
            transaction_properties: None,
        };
        let delete_data = delete_job.execute_impl().await.unwrap();
        let deletion_rel_paths = delete_data.deletions.external_relative_paths();
        assert_eq!(deletion_rel_paths.len(), 1);
        let deletion_file = std::path::Path::new(dir.as_str()).join(&deletion_rel_paths[0]);
        assert!(deletion_file.exists());

        // Overwrite concurrently so the partial delete fails with a definitive conflict.
        InsertBuilder::new(dir.as_str())
            .with_params(&WriteParams {
                mode: WriteMode::Overwrite,
                ..Default::default()
            })
            .execute(vec![batch])
            .await
            .unwrap();

        let err = delete_job
            .commit(dataset, delete_data)
            .await
            .expect_err("partial delete against overwritten dataset must conflict");
        assert!(
            matches!(err, Error::IncompatibleTransaction { .. }),
            "unexpected error: {err:?}"
        );
        assert!(
            !deletion_file.exists(),
            "reclaimed deletion file should not exist on disk"
        );
    }

    #[rstest]
    #[case::without_index(false)]
    #[case::with_btree_index(true)]
    #[tokio::test]
    async fn test_delete_all_then_append_preserves_unset_max_fragment_id_zero(
        #[case] with_index: bool,
    ) {
        let dir = TempStrDir::default();
        let batch = record_batch!(("id", Int32, [0, 1, 2])).unwrap();
        let mut ds = InsertBuilder::new(dir.as_str())
            .execute(vec![batch.clone()])
            .await
            .unwrap();
        if with_index {
            ds.create_index(
                &["id"],
                IndexType::BTree,
                Some("id_btree".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        }
        // Simulate a manifest written before 0.31.0 where max_fragment_id was omitted when 0.
        let mut legacy = (*ds.manifest).clone();
        legacy.version += 1;
        legacy.max_fragment_id = None;
        let indices = ds.load_indices().await.unwrap().as_ref().clone();
        ds.commit_handler()
            .commit(
                &mut legacy,
                (!indices.is_empty()).then_some(indices),
                &ds.table_state.base,
                &ds.table_state.storage,
                lance_table::io::commit::write_manifest_file_to_path,
                ds.manifest_location().naming_scheme,
                None,
            )
            .await
            .unwrap();

        let mut ds = Dataset::open(dir.as_str()).await.unwrap();
        assert_eq!(ds.manifest.max_fragment_id, None);
        assert_eq!(ds.delete("id >= 0").await.unwrap().num_deleted_rows, 3);
        assert_eq!(ds.manifest.max_fragment_id, Some(0));

        let appended = InsertBuilder::new(Arc::new(ds))
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            })
            .execute(vec![batch])
            .await
            .unwrap();
        assert_eq!(
            appended
                .manifest
                .fragments
                .iter()
                .map(|f| f.id)
                .collect::<Vec<_>>(),
            vec![1]
        );
        assert_eq!(appended.manifest.max_fragment_id, Some(1));
        assert_eq!(appended.count_rows(None).await.unwrap(), 3);
    }

    async fn sorted_id_val_pairs(ds: &Dataset) -> Vec<(i32, i32)> {
        let batch = ds.scan().try_into_batch().await.unwrap();
        let ids = batch["id"].as_primitive::<Int32Type>().values();
        let vals = batch["val"].as_primitive::<Int32Type>().values();
        let mut pairs: Vec<(i32, i32)> = ids
            .iter()
            .zip(vals.iter())
            .map(|(&id, &val)| (id, val))
            .collect();
        pairs.sort_unstable();
        pairs
    }

    fn make_id_val_batch(pairs: &[(i32, i32)]) -> RecordBatch {
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("val", DataType::Int32, false),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(arrow_array::Int32Array::from_iter_values(
                    pairs.iter().map(|(id, _)| *id),
                )),
                Arc::new(arrow_array::Int32Array::from_iter_values(
                    pairs.iter().map(|(_, val)| *val),
                )),
            ],
        )
        .unwrap()
    }

    async fn append_pairs(ds: Dataset, params: &WriteParams, pairs: &[(i32, i32)]) -> Dataset {
        InsertBuilder::new(Arc::new(ds))
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                ..params.clone()
            })
            .execute(vec![make_id_val_batch(pairs)])
            .await
            .unwrap()
    }

    fn frag_ids(ds: &Dataset) -> Vec<u64> {
        ds.manifest.fragments.iter().map(|f| f.id).collect()
    }

    #[tokio::test]
    async fn test_empty_delete_checks_concurrent_versions() {
        let dir = TempStrDir::default();
        let v1 = InsertBuilder::new(dir.as_str())
            .execute(vec![make_id_val_batch(&[(0, 10)])])
            .await
            .unwrap();
        let stale = DeleteBuilder::new(Arc::new(v1.clone()), "id = 1");
        let v2 = append_pairs(v1, &WriteParams::default(), &[(1, 20)]).await;

        // Append is compatible. Do not reapply the predicate to newly appended rows.
        let result = stale.clone().execute().await.unwrap();
        assert_eq!(result.num_deleted_rows, 0);
        assert_eq!(result.new_dataset.version_id(), v2.version_id());
        assert_eq!(
            sorted_id_val_pairs(&result.new_dataset).await,
            vec![(0, 10), (1, 20)]
        );

        InsertBuilder::new(Arc::new(v2))
            .with_params(&WriteParams {
                mode: WriteMode::Overwrite,
                ..Default::default()
            })
            .execute(vec![make_id_val_batch(&[(1, 30)])])
            .await
            .unwrap();
        let error = stale.execute().await.unwrap_err();
        assert!(
            matches!(error, Error::IncompatibleTransaction { .. }),
            "{error}"
        );
    }

    #[tokio::test]
    async fn test_empty_delete_rejects_recreated_branch() {
        let dir = TempStrDir::default();
        let mut main = InsertBuilder::new(dir.as_str())
            .execute(vec![make_id_val_batch(&[(0, 10)])])
            .await
            .unwrap();
        let old = main.create_branch("exp", 1, None).await.unwrap();
        let job = DeleteBuilder::new(Arc::new(old), "id = 1").into_job();
        let data = job.execute_impl().await.unwrap();
        main.delete_branch("exp").await.unwrap();
        main.create_branch("exp", 1, None).await.unwrap();
        let error = job.commit(job.dataset.clone(), data).await.unwrap_err();
        assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
    }

    #[tokio::test]
    async fn test_empty_delete_explicit_transactions() {
        let dir = TempStrDir::default();
        let ds = Arc::new(
            InsertBuilder::new(dir.as_str())
                .execute(vec![make_id_val_batch(&[(0, 10)])])
                .await
                .unwrap(),
        );
        let properties = HashMap::from([("reason".into(), "retention".into())]);
        let result = DeleteBuilder::new(ds, "id = 1")
            .with_transaction_properties(properties.clone())
            .execute()
            .await
            .unwrap();
        let ds = result.new_dataset;
        assert_eq!(ds.version_id(), 2);
        let tx = ds.read_transaction().await.unwrap().unwrap();
        assert_eq!(tx.transaction_properties.as_deref(), Some(&properties));

        let staged = DeleteBuilder::new(ds.clone(), "id = 1")
            .execute_uncommitted()
            .await
            .unwrap();
        let committed = CommitBuilder::new(ds)
            .execute(staged.transaction)
            .await
            .unwrap();
        assert_eq!(committed.version_id(), 3);
    }

    #[rstest]
    #[case::remaining_match("val = 10", 1, 3, vec![(1, 99), (2, 20), (3, 30)])]
    #[case::empty_retry("id = 1 AND val = 10", 0, 2, vec![(0, 10), (1, 99), (2, 20), (3, 30)])]
    #[tokio::test]
    async fn test_delete_conflicts_with_concurrent_update_on_predicate_rows(
        #[case] predicate: &str,
        #[case] deleted: u64,
        #[case] version: u64,
        #[case] expected: Vec<(i32, i32)>,
    ) {
        let dir = TempStrDir::default();
        let v1 = InsertBuilder::new(dir.as_str())
            .execute(vec![make_id_val_batch(&[
                (0, 10),
                (1, 10),
                (2, 20),
                (3, 30),
            ])])
            .await
            .unwrap();

        let stale_job = DeleteJob {
            dataset: Arc::new(v1.clone()),
            filter: ExprFilter::Sql(predicate.into()),
            deletion_options: DeletionWriteOptions::default(),
            transaction_properties: None,
        };
        let staged_data = stale_job.execute_impl().await.unwrap();

        let v2 = UpdateBuilder::new(Arc::new(v1.clone()))
            .update_where("id = 1")
            .unwrap()
            .set("val", "99")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset;
        assert_eq!(v2.manifest.version, 2);

        let conflict = stale_job.commit(Arc::new(v1.clone()), staged_data).await;
        assert!(
            matches!(conflict, Err(Error::RetryableCommitConflict { .. })),
            "{conflict:?}"
        );

        let res = DeleteBuilder::new(Arc::new(v1), predicate)
            .execute()
            .await
            .unwrap();
        assert_eq!(
            (res.num_deleted_rows, res.new_dataset.manifest.version),
            (deleted, version)
        );
        let reopened = Dataset::open(dir.as_str()).await.unwrap();
        assert_eq!(sorted_id_val_pairs(&reopened).await, expected);
    }

    #[rstest]
    #[tokio::test]
    async fn test_delete_comprehensive_modes_indices_and_frag_reuse(
        #[values(false, true)] enable_stable_row_ids: bool,
    ) {
        let dir = TempStrDir::default();
        let params = WriteParams {
            enable_stable_row_ids,
            data_storage_version: Some(LanceFileVersion::V2_1),
            ..Default::default()
        };
        let mut ds = InsertBuilder::new(dir.as_str())
            .with_params(&params)
            .execute(vec![make_id_val_batch(&[(0, 10), (1, 11), (2, 12)])])
            .await
            .unwrap();
        ds = append_pairs(ds, &params, &[(10, 20), (11, 21), (12, 22)]).await;
        ds = append_pairs(ds, &params, &[(20, 30), (21, 31), (22, 32)]).await;
        assert_eq!(frag_ids(&ds), vec![0, 1, 2]);
        let initial_nri = ds.manifest.next_row_id;

        ds.create_index(
            &["id"],
            IndexType::BTree,
            Some("id_btree".into()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
        ds = append_pairs(ds, &params, &[(30, 40), (31, 41), (32, 42)]).await;
        ds.optimize_indices(&lance_index::optimize::OptimizeOptions::append())
            .await
            .unwrap();
        async fn btree_segs(d: &Dataset) -> Vec<lance_table::format::IndexMetadata> {
            d.load_indices()
                .await
                .unwrap()
                .iter()
                .filter(|i| i.name == "id_btree")
                .cloned()
                .collect()
        }
        assert_eq!(btree_segs(&ds).await.len(), 2);
        let (pre_max, pre_nri) = (ds.manifest.max_fragment_id, ds.manifest.next_row_id);
        assert!(!enable_stable_row_ids || pre_nri > initial_nri);

        // 1. Only the explicit migration advances the version.
        let before = ds.version_id();
        assert_eq!(ds.delete("false").await.unwrap().num_deleted_rows, 0);
        assert_eq!(ds.version_id(), before + 1);
        for _ in 0..2 {
            assert_eq!(ds.delete("id = 999").await.unwrap().num_deleted_rows, 0);
            assert_eq!(ds.version_id(), before + 1);
        }
        assert_eq!(
            Dataset::open(dir.as_str()).await.unwrap().version_id(),
            before + 1
        );

        // 2. Partial deletion across fragments 0 and 2.
        assert_eq!(
            ds.delete("id IN (1, 21)").await.unwrap().num_deleted_rows,
            2
        );
        assert_eq!(
            (ds.manifest.max_fragment_id, ds.manifest.next_row_id),
            (pre_max, pre_nri)
        );
        for fid in [0, 2] {
            let f = ds.manifest.fragments.iter().find(|f| f.id == fid).unwrap();
            assert_eq!(
                f.deletion_file.as_ref().and_then(|d| d.num_deleted_rows),
                Some(1)
            );
        }

        // 3. Whole-fragment removal of fragment 3 prunes empty second BTree segment.
        assert_eq!(ds.delete("id >= 30").await.unwrap().num_deleted_rows, 3);
        assert_eq!(
            (
                frag_ids(&ds),
                ds.manifest.max_fragment_id,
                ds.manifest.next_row_id
            ),
            (vec![0, 1, 2], pre_max, pre_nri)
        );
        let segs = btree_segs(&ds).await;
        assert_eq!(segs.len(), 1);
        assert_eq!(
            segs[0]
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(
            ds.scan()
                .filter("id = 11")
                .unwrap()
                .try_into_batch()
                .await
                .unwrap()
                .num_rows(),
            1
        );
        assert_eq!(
            sorted_id_val_pairs(&ds).await,
            vec![
                (0, 10),
                (2, 12),
                (10, 20),
                (11, 21),
                (12, 22),
                (20, 30),
                (22, 32)
            ]
        );

        // 4. Deferred compaction + delete preserves FRI and indexed queries.
        compact_files(
            &mut ds,
            CompactionOptions {
                defer_index_remap: true,
                target_rows_per_fragment: 100,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        async fn fri_uuid(d: &Dataset) -> Option<uuid::Uuid> {
            d.load_indices()
                .await
                .unwrap()
                .iter()
                .find(|i| i.name == FRAG_REUSE_INDEX_NAME)
                .map(|i| i.uuid)
        }
        let fri_before = fri_uuid(&ds).await;
        assert_eq!(ds.delete("id = 10").await.unwrap().num_deleted_rows, 1);
        assert_eq!(fri_uuid(&ds).await, fri_before);

        let reopened = Dataset::open(dir.as_str()).await.unwrap();
        assert_eq!(
            sorted_id_val_pairs(&reopened).await,
            vec![(0, 10), (2, 12), (11, 21), (12, 22), (20, 30), (22, 32)]
        );
        assert_eq!(
            reopened
                .scan()
                .filter("id = 10")
                .unwrap()
                .try_into_batch()
                .await
                .unwrap()
                .num_rows(),
            0
        );
        assert_eq!(
            reopened
                .scan()
                .filter("id = 11")
                .unwrap()
                .try_into_batch()
                .await
                .unwrap()
                .num_rows(),
            1
        );
    }

    #[rstest]
    #[tokio::test]
    async fn test_delete_cold_reopen_historical_snapshots_and_compaction(
        #[values(false, true)] enable_stable_row_ids: bool,
    ) {
        let dir = TempStrDir::default();
        let params = WriteParams {
            enable_stable_row_ids,
            data_storage_version: Some(LanceFileVersion::V2_1),
            ..Default::default()
        };
        let mut ds = InsertBuilder::new(dir.as_str())
            .with_params(&params)
            .execute(vec![make_id_val_batch(&[(0, 1), (1, 2), (2, 3)])])
            .await
            .unwrap();
        ds = append_pairs(ds, &params, &[(10, 11), (11, 12), (12, 13)]).await;
        ds = append_pairs(ds, &params, &[(20, 21), (21, 22), (22, 23)]).await;
        let ver_initial = ds.manifest.version;

        ds.delete("id = 1").await.unwrap();
        let ver_partial = ds.manifest.version;

        let mut ds = Dataset::open(dir.as_str()).await.unwrap();
        ds.delete("id >= 10 AND id < 20").await.unwrap();
        let ver_whole = ds.manifest.version;

        let mut ds = Dataset::open(dir.as_str()).await.unwrap();
        compact_files(
            &mut ds,
            CompactionOptions {
                target_rows_per_fragment: 100,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        let ver_compacted = ds.manifest.version;

        let latest = Dataset::open(dir.as_str()).await.unwrap();
        assert_eq!(latest.manifest.version, ver_compacted);
        assert!(
            latest
                .manifest
                .fragments
                .iter()
                .all(|f| f.deletion_file.is_none())
        );
        assert_eq!(
            latest.manifest.reader_feature_flags & FLAG_DELETION_FILES,
            0
        );
        assert_eq!(
            sorted_id_val_pairs(&latest).await,
            vec![(0, 1), (2, 3), (20, 21), (21, 22), (22, 23)]
        );

        for (ver, expected_frags, expected_rows) in [
            (
                ver_initial,
                vec![0, 1, 2],
                vec![
                    (0, 1),
                    (1, 2),
                    (2, 3),
                    (10, 11),
                    (11, 12),
                    (12, 13),
                    (20, 21),
                    (21, 22),
                    (22, 23),
                ],
            ),
            (
                ver_partial,
                vec![0, 1, 2],
                vec![
                    (0, 1),
                    (2, 3),
                    (10, 11),
                    (11, 12),
                    (12, 13),
                    (20, 21),
                    (21, 22),
                    (22, 23),
                ],
            ),
            (
                ver_whole,
                vec![0, 2],
                vec![(0, 1), (2, 3), (20, 21), (21, 22), (22, 23)],
            ),
        ] {
            let snap = latest.checkout_version(ver).await.unwrap();
            assert_eq!(frag_ids(&snap), expected_frags);
            if ver == ver_partial {
                assert_eq!(
                    snap.manifest.fragments[0]
                        .deletion_file
                        .as_ref()
                        .and_then(|d| d.num_deleted_rows),
                    Some(1)
                );
            }
            assert_eq!(sorted_id_val_pairs(&snap).await, expected_rows);
        }
    }
}
