// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::{Arc, OnceLock};

use arrow_schema::DataType;
use lance_file::version::ConcreteFileVersion;
use lance_table_runtime::commit::conflict_resolver::TransactionRebase;

use super::{CommitBuilder, cleanup_data_fragments};
use crate::dataset::transaction::{Operation, Transaction};
use crate::io::commit::ConcurrentVersion;
use crate::{Dataset, Error, Result};

pub(super) const FRAGMENT_GROUP_COLUMN: &str = "_fragment_id";

/// The patch writer groups on a temporary column and projects top-level names.
pub(super) fn can_patch_field_name(name: &str) -> bool {
    !name.eq_ignore_ascii_case(FRAGMENT_GROUP_COLUMN) && !name.contains('.')
}

/// Only stage narrow, fixed-size scalar columns on a table where the
/// omitted data is likely to repay the cost of finding the matched rows.
pub(super) fn narrow_scalar_width(data_type: &DataType) -> Option<usize> {
    match data_type {
        DataType::Boolean => Some(1),
        data_type => data_type.primitive_width().filter(|width| *width <= 8),
    }
}

pub(super) fn wide_omitted_field(field: &lance_core::datatypes::Field) -> bool {
    field.is_blob()
        || field.is_blob_v2()
        || matches!(
            field.data_type(),
            DataType::FixedSizeList(item, length)
                if item.data_type().primitive_width().is_some_and(|width| {
                    usize::try_from(length).unwrap_or_default().saturating_mul(width) >= 128
                })
        )
}

pub(super) fn can_patch(dataset: &Dataset, version: ConcreteFileVersion) -> bool {
    version != ConcreteFileVersion::V1
        && dataset.supports_physical_row_selection()
        && dataset.fragments().iter().all(|fragment| {
            fragment.overlays.is_empty()
                && fragment.physical_rows.is_some()
                && fragment.referenced_lance_files().all(|file| {
                    file.file_version()
                        .is_ok_and(|version| version != ConcreteFileVersion::V1)
                })
        })
}

/// Once a patch loses its commit fence, remember the original snapshot and
/// intent so each replay checks the history through its own read version.
#[derive(Debug, Default)]
pub(super) struct PatchReplay {
    lost: OnceLock<(Arc<Dataset>, Transaction)>,
}

impl PatchReplay {
    pub(super) async fn check(&self, refreshed: &Dataset) -> Result<bool> {
        let Some((read, transaction)) = self.lost.get() else {
            return Ok(false);
        };
        refreshed.table_view().ensure_branch_exists().await?;
        let mut rebase =
            TransactionRebase::try_new(&read.table_view().to_table(), transaction.clone(), None)
                .await?;
        for version in transaction.read_version + 1..=refreshed.version_id() {
            let committed = refreshed
                .read_transaction_by_version(version)
                .await?
                .ok_or_else(|| {
                    Error::commit_conflict_source(
                        version,
                        "The transaction required to check a column patch retry is missing".into(),
                    )
                })?;
            // A retryable conflict rejects the staged output. It does not
            // allow replay over a later incompatible replacement of the table.
            match rebase.check_txn(&committed, version) {
                Ok(()) | Err(Error::RetryableCommitConflict { .. }) => {}
                Err(error) => return Err(error),
            }
        }
        Ok(true)
    }

    pub(super) async fn commit(
        &self,
        read: Arc<Dataset>,
        builder: CommitBuilder<'_>,
        transaction: Transaction,
    ) -> Result<Dataset> {
        let result = builder
            .with_expected_latest_version(transaction.read_version)
            .execute(transaction.clone())
            .await;
        match result {
            Err(error) if ConcurrentVersion::caused(&error) => {
                if let Operation::Update {
                    updated_fragments, ..
                } = &transaction.operation
                {
                    let mut written = updated_fragments.clone();
                    for fragment in &mut written {
                        let original = read.manifest.find_present_fragment(fragment.id);
                        fragment.files.retain(|file| {
                            file.base_id.is_none()
                                && original.is_some_and(|original| {
                                    !original.files.iter().any(|existing| {
                                        existing.base_id == file.base_id
                                            && existing.path == file.path
                                    })
                                })
                        });
                    }
                    cleanup_data_fragments(
                        &read.table_state.object_store,
                        &read.table_state.base,
                        None,
                        &written,
                    )
                    .await;
                }
                let _ = self.lost.set((read, transaction));
                Err(error)
            }
            Err(error @ Error::RetryableCommitConflict { version, .. }) => {
                // Conditional commit also uses the retryable error for a
                // timed-out PUT. Its manifest might still be published.
                Err(Error::commit_status_unknown_source(
                    version,
                    Box::new(error),
                ))
            }
            other => other,
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    use arrow_array::cast::AsArray;
    use arrow_array::types::{Float32Type, Int32Type, UInt64Type};
    use arrow_array::{
        Array, ArrayRef, FixedSizeListArray, Int32Array, LargeBinaryArray, RecordBatch,
        RecordBatchIterator,
    };
    use lance_file::version::LanceFileVersion;
    use lance_index::IndexType;
    use lance_index::scalar::ScalarIndexParams;

    use crate::dataset::transaction::UpdateMode::{self, RewriteColumns, RewriteRows};
    use crate::dataset::{
        MergeInsertBuilder, UpdateBuilder, WhenMatched, WhenNotMatched, WriteParams,
    };
    use crate::index::DatasetIndexExt;

    const ROWS: i32 = 2048;
    const DIMS: i32 = 64;

    fn flag(id: i32) -> i32 {
        (id as u32).wrapping_mul(0x9e37_79b9) as i32
    }

    pub(in crate::dataset::write) async fn dataset(
        stable_ids: bool,
        scalar_indices: bool,
    ) -> Dataset {
        dataset_with_scalar("flag", stable_ids, scalar_indices).await
    }

    async fn dataset_with_scalar(scalar: &str, stable_ids: bool, scalar_indices: bool) -> Dataset {
        let vector = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            (0..ROWS).map(|id| Some((0..DIMS).map(move |i| Some(flag(id * DIMS + i) as f32)))),
            DIMS,
        );
        let batch = RecordBatch::try_from_iter([
            (
                "id",
                Arc::new(Int32Array::from_iter_values(0..ROWS)) as ArrayRef,
            ),
            (
                scalar,
                Arc::new(Int32Array::from_iter_values((0..ROWS).map(flag))) as ArrayRef,
            ),
            ("vector", Arc::new(vector) as ArrayRef),
        ])
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                max_rows_per_file: (ROWS / 2) as usize,
                enable_stable_row_ids: stable_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset.delete("id < 7").await.unwrap();
        if scalar_indices {
            for column in ["id", scalar] {
                dataset
                    .create_index(
                        &[column],
                        IndexType::BTree,
                        None,
                        &ScalarIndexParams::default(),
                        false,
                    )
                    .await
                    .unwrap();
            }
        }
        dataset
    }

    async fn flags(dataset: &Dataset, filter: Option<&str>) -> Vec<(i32, i32, u64)> {
        let mut scanner = dataset.scan();
        scanner.project(&["id", "flag"]).unwrap().with_row_id();
        if let Some(filter) = filter {
            scanner.filter(filter).unwrap();
        }
        let result = scanner.try_into_batch().await.unwrap();
        let ids = result["id"].as_primitive::<Int32Type>();
        let flags = result["flag"].as_primitive::<Int32Type>();
        let row_ids = result["_rowid"].as_primitive::<UInt64Type>();
        let mut rows = ids
            .values()
            .iter()
            .copied()
            .zip(flags.values().iter().copied())
            .zip(row_ids.values().iter().copied())
            .map(|((id, flag), row_id)| (id, flag, row_id))
            .collect::<Vec<_>>();
        rows.sort_unstable();
        rows
    }

    async fn mode(dataset: &Dataset) -> UpdateMode {
        match dataset.read_transaction().await.unwrap().unwrap().operation {
            Operation::Update {
                update_mode: Some(mode),
                ..
            } => mode,
            other => panic!("unexpected operation {other:?}"),
        }
    }

    #[rstest::rstest]
    #[case::fragment("_fragment_id")]
    #[case::fragment_upper("_FRAGMENT_ID")]
    #[tokio::test]
    async fn narrow_update_preserves_literal_column_names(#[case] name: &str) {
        let old = Arc::new(dataset_with_scalar(name, false, false).await);
        let result = UpdateBuilder::new(old)
            .set(format!("`{name}`"), "23")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(result.rows_updated, (ROWS - 7) as u64);
        let batch = result.new_dataset.scan().try_into_batch().await.unwrap();
        assert_eq!(batch.num_rows(), (ROWS - 7) as usize);
        assert!(
            batch[name]
                .as_primitive::<Int32Type>()
                .iter()
                .all(|value| value == Some(23))
        );
    }

    #[rstest::rstest]
    #[case::fragment("_fragment_id", 7..1500)]
    #[case::fragment_sparse("_fragment_id", 9..10)]
    #[tokio::test]
    async fn unindexed_merge_preserves_literal_column_names(
        #[case] name: &str,
        #[case] ids: std::ops::Range<i32>,
    ) {
        let old = Arc::new(dataset_with_scalar(name, false, false).await);
        let merge = MergeInsertBuilder::try_new(old, vec!["id".into()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::DoNothing)
            .try_build()
            .unwrap();
        let batch = RecordBatch::try_from_iter([
            (
                "id",
                Arc::new(Int32Array::from_iter_values(ids.clone())) as ArrayRef,
            ),
            (
                name,
                Arc::new(Int32Array::from_iter_values(ids.clone().map(|id| id * 5))) as ArrayRef,
            ),
        ])
        .unwrap();

        let (updated, stats) = merge.execute_batches(vec![batch]).await.unwrap();
        assert_eq!(stats.num_updated_rows, ids.len() as u64);
        let batch = updated.scan().try_into_batch().await.unwrap();
        assert_eq!(batch.num_rows(), (ROWS - 7) as usize);
        for (id, value) in batch["id"]
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .zip(batch[name].as_primitive::<Int32Type>().values())
        {
            assert_eq!(*value, if ids.contains(id) { id * 5 } else { flag(*id) });
        }
    }

    #[rstest::rstest]
    #[case::action("__action")]
    #[case::sentinel("__merge_source_sentinel")]
    #[tokio::test]
    async fn unindexed_auto_does_not_silently_drop_merge_columns(#[case] name: &str) {
        let old = Arc::new(dataset_with_scalar(name, false, false).await);
        let batch = RecordBatch::try_from_iter([
            (
                "id",
                Arc::new(Int32Array::from_iter_values(7..1500)) as ArrayRef,
            ),
            (
                name,
                Arc::new(Int32Array::from_iter_values(7..1500)) as ArrayRef,
            ),
        ])
        .unwrap();
        let mut builder = MergeInsertBuilder::try_new(old, vec!["id".into()]).unwrap();
        builder
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::DoNothing);
        let auto = builder
            .try_build()
            .unwrap()
            .execute_batches(vec![batch.clone()])
            .await;
        let rows = builder
            .write_mode(crate::dataset::MergeInsertWriteMode::RewriteRows)
            .try_build()
            .unwrap()
            .execute_batches(vec![batch])
            .await;
        assert_eq!(auto.unwrap_err().to_string(), rows.unwrap_err().to_string());
    }

    #[tokio::test]
    async fn narrow_update_reads_blob_v2_in_logical_layout() {
        use crate::{BlobArrayBuilder, blob_field};
        use arrow_schema::{Field, Schema};

        let mut blobs = BlobArrayBuilder::new(ROWS as usize);
        for id in 0..ROWS {
            blobs.push_bytes(id.to_le_bytes()).unwrap();
        }
        let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            (0..ROWS).map(|id| Some((0..DIMS).map(move |i| Some(flag(id * DIMS + i) as f32)))),
            DIMS,
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("flag", DataType::Int32, false),
            blob_field("payload", true),
            Field::new("vector", vectors.data_type().clone(), true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values((0..ROWS).map(flag))),
                blobs.finish().unwrap(),
                Arc::new(vectors),
            ],
        )
        .unwrap();
        let dir = lance_core::utils::tempfile::TempStrDir::default();
        let old = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            &dir,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let result = UpdateBuilder::new(Arc::new(old))
            .set("flag", "CASE WHEN payload.uri IS NULL THEN 9 ELSE 4 END")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(result.rows_updated, ROWS as u64);
        let mut scanner = result.new_dataset.scan();
        scanner.project(&["flag"]).unwrap();
        let batch = scanner.try_into_batch().await.unwrap();
        assert!(
            batch["flag"]
                .as_primitive::<Int32Type>()
                .iter()
                .all(|value| value == Some(9))
        );
    }

    #[tokio::test]
    async fn narrow_patch_reads_legacy_blob_inputs_as_binary() {
        use arrow_schema::{Field, Schema};
        use lance_arrow::BLOB_META_KEY;

        let blobs = LargeBinaryArray::from_iter_values(
            (0..ROWS).map(|id| if id % 2 == 0 { b"foo" } else { b"bar" }),
        );
        let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            (0..ROWS).map(|id| Some((0..DIMS).map(move |i| Some(flag(id * DIMS + i) as f32)))),
            DIMS,
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("flag", DataType::Int32, false),
            Field::new("payload", DataType::LargeBinary, true)
                .with_metadata([(BLOB_META_KEY.into(), "true".into())].into()),
            Field::new("vector", vectors.data_type().clone(), true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..ROWS)),
                Arc::new(Int32Array::from_iter_values((0..ROWS).map(flag))),
                Arc::new(blobs),
                Arc::new(vectors),
            ],
        )
        .unwrap();
        let dataset = Arc::new(
            Dataset::write(
                RecordBatchIterator::new([Ok(batch)], schema),
                "memory://",
                Some(WriteParams {
                    data_storage_version: Some(LanceFileVersion::V2_1),
                    ..Default::default()
                }),
            )
            .await
            .unwrap(),
        );

        let result = UpdateBuilder::new(dataset)
            .update_where(&format!("id < {}", ROWS / 2))
            .unwrap()
            .set(
                "flag",
                "CASE WHEN payload = arrow_cast('foo', 'LargeBinary') THEN 17 ELSE 91 END",
            )
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(result.rows_updated, ROWS as u64 / 2);
        assert_eq!(mode(&result.new_dataset).await, RewriteColumns);
        for (id, value, _) in flags(&result.new_dataset, None).await {
            let expected = match (id < ROWS / 2, id % 2 == 0) {
                (true, true) => 17,
                (true, false) => 91,
                (false, _) => flag(id),
            };
            assert_eq!(value, expected);
        }
    }

    #[rstest::rstest]
    #[case::full(None, false)]
    #[case::filtered(Some("id < 1500"), true)]
    #[tokio::test]
    async fn narrow_update_preserves_rows_and_indices(
        #[case] predicate: Option<&str>,
        #[case] stable_ids: bool,
    ) {
        let old = Arc::new(dataset(stable_ids, true).await);
        let mut builder = UpdateBuilder::new(old.clone());
        if let Some(filter) = predicate {
            builder = builder.update_where(filter).unwrap();
        }
        let properties = std::collections::HashMap::from([("note".into(), "column patch".into())]);
        let result = builder
            .with_transaction_properties(properties.clone())
            .set("flag", "id * 5")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        let updated = result.new_dataset;
        assert_eq!(mode(&updated).await, RewriteColumns);
        let transaction = updated.read_transaction().await.unwrap().unwrap();
        assert_eq!(
            transaction.transaction_properties.as_deref(),
            Some(&properties)
        );
        let limit = if predicate.is_some() { 1500 } else { ROWS };
        assert_eq!(result.rows_updated, (limit - 7) as u64);
        let before = flags(&old, None).await;
        let expected = before
            .iter()
            .map(|&(id, value, row_id)| (id, if id < limit { id * 5 } else { value }, row_id))
            .collect::<Vec<_>>();
        assert_eq!(flags(&updated, None).await, expected);
        assert_eq!(flags(&old, None).await, before);
        let expected_match = expected.iter().copied().find(|row| row.0 == 9).unwrap();
        assert_eq!(flags(&updated, Some("id = 9")).await, vec![expected_match]);
        assert_eq!(
            flags(&updated, Some("flag = 45")).await,
            vec![expected_match]
        );
        assert!(
            flags(&updated, Some(&format!("flag = {}", flag(9))))
                .await
                .is_empty()
        );
        let before_indices = old.load_indices().await.unwrap();
        let after_indices = updated.load_indices().await.unwrap();
        let id_field = old.schema().field("id").unwrap().id;
        let before_id = before_indices
            .iter()
            .find(|index| index.fields == [id_field])
            .unwrap();
        let after_id = after_indices
            .iter()
            .find(|index| index.fields == [id_field])
            .unwrap();
        assert_eq!(after_id.uuid, before_id.uuid);
        assert_eq!(after_id.fragment_bitmap, before_id.fragment_bitmap);

        if stable_ids {
            use lance_core::{ROW_CREATED_AT_VERSION, ROW_LAST_UPDATED_AT_VERSION};
            let version_columns = [ROW_CREATED_AT_VERSION, ROW_LAST_UPDATED_AT_VERSION];
            let old_stamp = old
                .scan()
                .project(&version_columns)
                .unwrap()
                .filter("id = 17")
                .unwrap()
                .try_into_batch()
                .await
                .unwrap();
            let new_stamp = updated
                .scan()
                .project(&version_columns)
                .unwrap()
                .filter("id = 17")
                .unwrap()
                .try_into_batch()
                .await
                .unwrap();
            assert_eq!(
                old_stamp[ROW_CREATED_AT_VERSION]
                    .as_primitive::<UInt64Type>()
                    .values(),
                new_stamp[ROW_CREATED_AT_VERSION]
                    .as_primitive::<UInt64Type>()
                    .values()
            );
            assert_eq!(
                new_stamp[ROW_LAST_UPDATED_AT_VERSION]
                    .as_primitive::<UInt64Type>()
                    .value(0),
                updated.version_id()
            );
            let untouched = updated
                .scan()
                .project(&version_columns)
                .unwrap()
                .filter("id = 2000")
                .unwrap()
                .try_into_batch()
                .await
                .unwrap();
            assert!(
                untouched[ROW_LAST_UPDATED_AT_VERSION]
                    .as_primitive::<UInt64Type>()
                    .value(0)
                    < updated.version_id()
            );
        }
        assert_eq!(old.fragments().len(), updated.fragments().len());
        for (before, after) in old.fragments().iter().zip(updated.fragments().iter()) {
            assert_eq!(before.id, after.id);
            assert_eq!(before.deletion_file, after.deletion_file);
            assert_eq!(before.row_id_meta, after.row_id_meta);
        }
    }

    #[tokio::test]
    async fn narrow_sparse_update_moves_only_match() {
        let old = Arc::new(dataset(false, false).await);
        let result = UpdateBuilder::new(old.clone())
            .update_where("id = 9")
            .unwrap()
            .set("flag", "42")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(mode(&result.new_dataset).await, RewriteRows);
        assert_eq!(result.rows_updated, 1);
        let actual = flags(&result.new_dataset, None).await;
        let before = flags(&old, None).await;
        assert_eq!(actual.len(), before.len());
        for (&(id, value, _), &(old_id, old_value, _)) in actual.iter().zip(&before) {
            assert_eq!(id, old_id);
            assert_eq!(value, if id == 9 { 42 } else { old_value });
        }
    }

    #[derive(Debug)]
    struct PendingManifest {
        manifest: lance_table::format::Manifest,
        indices: Option<Vec<lance_table::format::IndexMetadata>>,
        base: object_store::path::Path,
        store: lance_io::object_store::ObjectStore,
        writer: lance_table::io::commit::ManifestWriter,
        naming: lance_table::io::commit::ManifestNamingScheme,
        transaction: Option<lance_table::format::Transaction>,
    }

    #[derive(Debug, Default)]
    struct TimedOutPatch {
        pending: std::sync::Mutex<Option<PendingManifest>>,
        attempts: std::sync::atomic::AtomicUsize,
    }

    #[lance_derive::async_trait]
    impl lance_table::io::commit::CommitHandler for TimedOutPatch {
        fn is_version_not_found_definitive(&self) -> bool {
            true
        }

        fn is_manifest_write_once(&self) -> bool {
            true
        }

        async fn commit(
            &self,
            manifest: &mut lance_table::format::Manifest,
            indices: Option<Vec<lance_table::format::IndexMetadata>>,
            base: &object_store::path::Path,
            store: &lance_io::object_store::ObjectStore,
            writer: lance_table::io::commit::ManifestWriter,
            naming: lance_table::io::commit::ManifestNamingScheme,
            transaction: Option<lance_table::format::Transaction>,
        ) -> std::result::Result<
            lance_table::io::commit::ManifestLocation,
            lance_table::io::commit::CommitError,
        > {
            self.attempts
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.pending.lock().unwrap().replace(PendingManifest {
                manifest: manifest.clone(),
                indices,
                base: base.clone(),
                store: store.clone(),
                writer,
                naming,
                transaction,
            });
            Err(lance_table::io::commit::CommitError::OtherError(Error::io(
                "the conditional manifest PUT timed out",
            )))
        }
    }

    #[rstest::rstest]
    #[case::update_late_commit(false, true)]
    #[case::merge_late_commit(true, true)]
    #[case::update_outage(false, false)]
    #[tokio::test]
    async fn ambiguous_column_patch_terminates_without_replay(
        #[case] merge: bool,
        #[case] publish_late: bool,
    ) {
        use lance_table::io::commit::{CommitHandler, ConditionalPutCommitHandler};

        let dataset = dataset(false, false).await;
        let mut target = dataset.clone();
        let handler = Arc::new(TimedOutPatch::default());
        target.table_state.commit_handler = handler.clone();
        let target = Arc::new(target);
        let error = if merge {
            let ids: Vec<_> = (7..ROWS).collect();
            let flags = ids.iter().map(|id| flag(*id) + 1).collect::<Vec<_>>();
            let batch =
                arrow_array::record_batch!(("id", Int32, ids), ("flag", Int32, flags)).unwrap();
            MergeInsertBuilder::try_new(target, vec!["id".into()])
                .unwrap()
                .when_matched(WhenMatched::UpdateAll)
                .when_not_matched(WhenNotMatched::DoNothing)
                .try_build()
                .unwrap()
                .execute_batches(vec![batch])
                .await
                .unwrap_err()
        } else {
            UpdateBuilder::new(target)
                .set("flag", "flag + 1")
                .unwrap()
                .build()
                .unwrap()
                .execute()
                .await
                .expect_err("the manifest write is unconfirmed")
        };
        assert!(error.is_commit_status_unknown(), "{error:?}");
        assert_eq!(
            handler.attempts.load(std::sync::atomic::Ordering::SeqCst),
            1
        );
        let mut pending = handler.pending.lock().unwrap().take().unwrap();
        let mut latest = dataset.clone();
        latest.checkout_latest().await.unwrap();
        assert_eq!(dataset.version_id(), latest.version_id());

        if publish_late {
            ConditionalPutCommitHandler
                .commit(
                    &mut pending.manifest,
                    pending.indices,
                    &pending.base,
                    &pending.store,
                    pending.writer,
                    pending.naming,
                    pending.transaction,
                )
                .await
                .unwrap();
            latest.checkout_latest().await.unwrap();
            assert_eq!(latest.version_id(), dataset.version_id() + 1);
            let before = flags(&dataset, Some("id = 9")).await;
            let after = flags(&latest, Some("id = 9")).await;
            assert_eq!(after, vec![(9, before[0].1 + 1, before[0].2)]);
        }
    }

    #[rstest::rstest]
    #[case::ordinary(false, false)]
    #[case::overwrite(true, false)]
    #[case::restore(false, true)]
    #[tokio::test]
    async fn patch_replay_checks_past_an_earlier_retryable_conflict(
        #[case] overwrite: bool,
        #[case] restore: bool,
    ) {
        use crate::dataset::{InsertBuilder, WriteMode};

        let read = Arc::new(dataset(false, false).await);
        let result = UpdateBuilder::new(read.clone())
            .set("flag", "id * 5")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        let transaction = result
            .new_dataset
            .read_transaction()
            .await
            .unwrap()
            .unwrap();
        assert_eq!(mode(&result.new_dataset).await, RewriteColumns);
        let guard = PatchReplay::default();
        guard.lost.set((read.clone(), transaction)).unwrap();
        assert!(guard.check(&result.new_dataset).await.unwrap());

        let latest = if overwrite {
            let batches = result
                .new_dataset
                .scan()
                .limit(Some(2), None)
                .unwrap()
                .try_into_batch()
                .await
                .unwrap();
            InsertBuilder::new(result.new_dataset)
                .with_params(&WriteParams {
                    mode: WriteMode::Overwrite,
                    ..Default::default()
                })
                .execute(vec![batches])
                .await
                .unwrap()
        } else if restore {
            let mut target = (*read).clone();
            target.restore().await.unwrap();
            target
        } else {
            let mut target = (*result.new_dataset).clone();
            target.delete("id = 17").await.unwrap();
            target
        };

        if overwrite || restore {
            assert!(matches!(
                guard.check(&latest).await,
                Err(Error::IncompatibleTransaction { .. })
            ));
        } else {
            assert!(guard.check(&latest).await.unwrap());
        }
    }

    #[rstest::rstest]
    #[case::dense(7..1500, RewriteColumns)]
    #[case::sparse(9..10, RewriteRows)]
    #[tokio::test]
    async fn unindexed_v2_auto_rewrites_only_the_cheaper_unit(
        #[case] ids: std::ops::Range<i32>,
        #[case] expected: UpdateMode,
    ) {
        let old = Arc::new(dataset(false, false).await);
        let merge = MergeInsertBuilder::try_new(old.clone(), vec!["id".into()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::DoNothing)
            .try_build()
            .unwrap();
        let source_flags = ids.clone().map(|id| id * 5).collect::<Vec<_>>();
        let source_ids = ids.clone().collect::<Vec<_>>();
        let batch =
            arrow_array::record_batch!(("id", Int32, source_ids), ("flag", Int32, source_flags))
                .unwrap();

        let (updated, stats) = merge
            .clone()
            .execute_batches(vec![batch.clone()])
            .await
            .unwrap();
        assert_eq!(mode(&updated).await, expected);
        assert_eq!(stats.num_updated_rows, ids.len() as u64);
        let before = flags(&old, None).await;
        let after = flags(&updated, None).await;
        assert_eq!(before.len(), after.len());
        for ((id, old_flag, old_row_id), (new_id, new_flag, new_row_id)) in
            before.into_iter().zip(after)
        {
            assert_eq!(id, new_id);
            assert_eq!(new_flag, if ids.contains(&id) { id * 5 } else { old_flag });
            if expected == RewriteColumns || !ids.contains(&id) {
                assert_eq!(old_row_id, new_row_id);
            }
        }

        if expected == RewriteColumns {
            let staged = merge
                .execute_uncommitted_batches(vec![batch])
                .await
                .unwrap();
            assert!(matches!(
                staged.transaction.operation,
                Operation::Update {
                    update_mode: Some(RewriteRows),
                    ..
                }
            ));
        }
    }
}
