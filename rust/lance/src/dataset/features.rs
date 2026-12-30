// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Reading and changing the features of a table.

use std::sync::Arc;

use futures::{StreamExt, TryStreamExt, stream};
use lance_table::feature_flags::{
    DisableRule, FEATURES_URL, Feature, FeatureChange, FeatureSet, changes_table, is_feature_in_use,
};
use lance_table::io::manifest::read_manifest_indexes;
use lance_table::transaction::{Operation, Transaction, UpdateMap};

use super::{CommitBuilder, Dataset, fix_schema};
use crate::{Error, Result};

impl Dataset {
    /// The features this version of the table has enabled.
    ///
    /// It is shown relative to its edition:
    ///
    /// ```
    /// # async fn example(dataset: &lance::Dataset) {
    /// assert_eq!(dataset.features().to_string(), "17 +stable_row_ids");
    /// assert_eq!(dataset.features().min_lance_version().as_deref(), Some("17.0"));
    /// # }
    /// ```
    pub fn features(&self) -> FeatureSet {
        *self.manifest.feature_set()
    }

    /// Move the table to an edition, or enable and disable single features.
    ///
    /// This makes at most one commit, and none when the table already has the features.
    /// Other ways to change them are an overwrite with [`WriteParams::features`] and
    /// the options and operations that need one feature and enable it.
    ///
    /// [`WriteParams::features`]: crate::dataset::WriteParams::features
    ///
    /// Enabling a feature can stop older versions of Lance from reading or writing
    /// the table; see [`FeatureSet::min_lance_version`]. Upgrade every client
    /// first.
    ///
    /// Moving to an edition also raises the data file version of new files. Existing
    /// files are never rewritten.
    ///
    /// Enabling `stable_row_ids` conflicts with every concurrent write, and so does the
    /// repair of duplicate field IDs that some old releases wrote. This does not retry;
    /// call it again. The change applies to the latest version of the table, which
    /// this handle then points to.
    ///
    /// Fails if a feature to disable is still used, or can never be disabled.
    ///
    /// ```
    /// use lance::dataset::FeatureChange;
    ///
    /// # async fn example(dataset: &mut lance::Dataset) -> lance::Result<()> {
    /// let none: &[&str] = &[];
    /// let change = FeatureChange::parse(Some("17"), &["stable_row_ids"], none)?;
    /// dataset.update_features(&change).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn update_features(&mut self, change: &FeatureChange) -> Result<()> {
        // An outdated handle does not know what the table has enabled.
        let mut latest = self.clone();
        latest.checkout_latest().await?;
        latest
            .update_features_from_this_version(change, false)
            .await?;
        *self = latest;
        Ok(())
    }

    /// Like [`Self::update_features`], but starts from the version that this handle has.
    /// With `refuse_concurrent_writes`, any write since then makes this fail. Assigning
    /// row IDs or repairing field IDs always does that.
    pub(super) async fn update_features_from_this_version(
        &mut self,
        change: &FeatureChange,
        refuse_concurrent_writes: bool,
    ) -> Result<()> {
        let before = *self.manifest.feature_set();
        let after = change.apply(before)?;
        if !changes_table(&self.manifest, change)? {
            return Ok(());
        }
        self.ensure_unused_in_history(&before, &after).await?;

        let is_added = |feature: Feature| after.is_enabled(feature) && !before.is_enabled(feature);
        let assigns_row_ids = is_added(Feature::StableRowIds);
        // Old releases could give two fields of a fragment the same ID.
        let mut manifest = self.manifest.as_ref().clone();
        let fixes_field_ids = is_added(Feature::NonReusableFieldIds) && {
            fix_schema(&mut manifest)?;
            manifest.fragments != self.manifest.fragments
        };

        let mut builder = CommitBuilder::new(Arc::new(self.clone()))
            .with_checked_feature_change(change.clone(), self.manifest.version);
        let operation = if refuse_concurrent_writes || assigns_row_ids || fixes_field_ids {
            // `Merge` conflicts with every operation that modifies data, so a
            // successful commit means that no concurrent write was missed.
            builder = builder.with_max_retries(0);
            let mut fragments = manifest.fragments.as_ref().clone();
            if assigns_row_ids {
                // Restore carries the high-water mark forward across a version that
                // predates activation, so a re-migration must allocate above it rather
                // than reissue ids the earlier versions still hold.
                let next_row_id = Self::assign_stable_row_ids_for_migration(
                    &mut fragments,
                    manifest.next_row_id,
                )?;
                builder = builder.with_stable_row_id_migration_activation(next_row_id);
            }
            Operation::Merge {
                fragments,
                schema: manifest.schema,
                preserves_nullability: true,
            }
        } else {
            // The change itself travels with the commit rather than the operation.
            Operation::UpdateConfig {
                config_updates: Some(UpdateMap {
                    update_entries: Vec::new(),
                    replace: false,
                }),
                table_metadata_updates: None,
                schema_metadata_updates: None,
                field_metadata_updates: Default::default(),
            }
        };
        *self = builder
            .execute(Transaction::new(self.manifest.version, operation, None))
            .await?;
        Ok(())
    }

    /// Refuse to drop a feature that an earlier version still needs. The commit is
    /// refused if a version is added after this check.
    async fn ensure_unused_in_history(
        &self,
        before: &FeatureSet,
        after: &FeatureSet,
    ) -> Result<()> {
        let dropped: Vec<_> = before
            .known()
            .filter(|f| f.disable_rule() == DisableRule::WhenUnusedInHistory)
            .filter(|f| !after.is_enabled(*f))
            .collect();
        if dropped.is_empty() {
            return Ok(());
        }
        let dropped = dropped.as_slice();
        let store = self.storage(None).await?;
        let store = store.as_ref();
        stream::iter(self.version_refs().await?)
            .map(|version| async move {
                let dataset = match self.checkout_version(version.version).await {
                    Ok(dataset) => dataset,
                    // Cleaned up since it was listed.
                    Err(Error::NotFound { .. } | Error::DatasetNotFound { .. }) => return Ok(()),
                    Err(error) => return Err(error),
                };
                // The other features show in the manifest itself.
                let indices = if dropped.contains(&Feature::FragmentReuseIndex) {
                    read_manifest_indexes(store, dataset.manifest_location(), &dataset.manifest)
                        .await?
                } else {
                    Vec::new()
                };
                for feature in dropped {
                    if is_feature_in_use(&dataset.manifest, &indices, *feature)? {
                        return Err(Error::invalid_input(format!(
                            "Feature '{}' cannot be disabled because version {} of the table \
                             uses it. Remove that version with cleanup first. See {FEATURES_URL}",
                            feature.name(),
                            version.version
                        )));
                    }
                }
                Ok(())
            })
            .buffer_unordered(store.io_parallelism())
            .try_collect::<()>()
            .await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{LargeBinaryArray, RecordBatch, RecordBatchIterator, record_batch};
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use lance_core::utils::tempfile::TempStrDir;
    use lance_file::version::{ConcreteFileVersion, LanceFileVersion};
    use lance_index::IndexType;
    use lance_table::transaction::action::{Action, CompositeOperation, ConfigUpdate, UserStep};
    use mock_instant::thread_local::MockClock;
    use rstest::rstest;

    use super::*;
    use crate::dataset::{InsertBuilder, WriteMode, WriteParams};
    use crate::index::DatasetIndexExt;

    fn change(edition: Option<&str>, enable: &[&str], disable: &[&str]) -> FeatureChange {
        FeatureChange::parse(edition, enable, disable).unwrap()
    }

    /// A commit that changes nothing but what its builder asks for.
    fn empty_commit() -> Transaction {
        let operation = Operation::UpdateConfig {
            config_updates: None,
            table_metadata_updates: None,
            schema_metadata_updates: None,
            field_metadata_updates: Default::default(),
        };
        Transaction::new(1, operation, None)
    }

    fn batch() -> RecordBatch {
        record_batch!(("id", Int32, [1, 2, 3]), ("value", Int32, [4, 5, 6])).unwrap()
    }

    async fn create(features: FeatureChange) -> Dataset {
        InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                features,
                ..Default::default()
            })
            .execute(vec![batch()])
            .await
            .unwrap()
    }

    #[rstest]
    #[case::default(None, &[], "no edition", LanceFileVersion::Stable)]
    #[case::edition(Some("17"), &[], "17", LanceFileVersion::V2_2)]
    #[case::extras(
        Some("17"),
        &["stable_row_ids"],
        "17 +stable_row_ids",
        LanceFileVersion::V2_2
    )]
    #[case::single(
        None,
        &["object_metadata", "non_reusable_field_ids"],
        "no edition +non_reusable_field_ids +object_metadata +pinned_features",
        LanceFileVersion::Stable
    )]
    #[case::table_uuid(None, &["table_uuid"], "no edition +table_uuid", LanceFileVersion::Stable)]
    #[tokio::test]
    async fn test_create_with_features(
        #[case] edition: Option<&str>,
        #[case] features: &[&str],
        #[case] expected: &str,
        #[case] file_version: LanceFileVersion,
    ) {
        let dataset = create(change(edition, features, &[])).await;
        assert_eq!(dataset.features().to_string(), expected);
        assert_eq!(
            dataset.manifest.data_storage_format.lance_file_format(),
            file_version.resolve()
        );
        assert_eq!(
            dataset.fragments()[0].files[0].file_version().unwrap(),
            file_version.resolve()
        );
        let has_uuid = features.contains(&"table_uuid");
        assert_eq!(dataset.manifest.table_uuid.is_some(), has_uuid);
        assert_eq!(dataset.count_rows(None).await.unwrap(), 3);
        dataset.validate().await.unwrap();
    }

    /// File version 2.2 refuses legacy blob columns, so plain appends would fail.
    #[tokio::test]
    async fn test_legacy_blob_table_keeps_its_file_version_in_an_edition() {
        let blob = ArrowField::new("blob", DataType::LargeBinary, true)
            .with_metadata([(lance_arrow::BLOB_META_KEY.to_string(), "true".to_string())].into());
        let schema = Arc::new(ArrowSchema::new(vec![blob]));
        let values = Arc::new(LargeBinaryArray::from(vec![Some(b"a".as_slice())]));
        let batch = RecordBatch::try_new(schema.clone(), vec![values]).unwrap();
        let rows = || RecordBatchIterator::new([Ok(batch.clone())], schema.clone());
        let params = WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_1),
            ..Default::default()
        };
        let mut dataset = Dataset::write(rows(), "memory://", Some(params))
            .await
            .unwrap();

        dataset
            .update_features(&change(Some("17"), &[], &[]))
            .await
            .unwrap();
        assert_eq!(dataset.features().to_string(), "17");
        dataset.append(rows(), None).await.unwrap();
        assert_eq!(dataset.count_rows(None).await.unwrap(), 2);
        assert_eq!(
            dataset.manifest().data_storage_format.lance_file_format(),
            ConcreteFileVersion::V2_1
        );
    }

    /// Legacy files cannot be mixed with others, but an overwrite leaves none to mix.
    #[tokio::test]
    async fn test_overwriting_with_legacy_files_drops_mixed_file_versions() {
        let dataset = create(change(None, &["mixed_data_file_versions"], &[])).await;
        let dataset = InsertBuilder::new(Arc::new(dataset))
            .with_params(&WriteParams {
                mode: WriteMode::Overwrite,
                data_storage_version: Some(LanceFileVersion::Legacy),
                ..Default::default()
            })
            .execute(vec![batch()])
            .await
            .unwrap();
        assert_eq!(dataset.features().to_string(), "no edition");
        assert_eq!(dataset.count_rows(None).await.unwrap(), 3);
    }

    #[tokio::test]
    async fn test_overwriting_with_an_edition() {
        let dataset = create(FeatureChange::default()).await;
        let mut dataset = InsertBuilder::new(Arc::new(dataset))
            .with_params(&WriteParams {
                mode: WriteMode::Overwrite,
                features: change(Some("17"), &[], &[]),
                ..Default::default()
            })
            .execute(vec![batch()])
            .await
            .unwrap();
        assert_eq!(dataset.features().to_string(), "17");
        dataset.delete("id = 2").await.unwrap();
        dataset.validate().await.unwrap();
        assert_eq!(dataset.count_rows(None).await.unwrap(), 2);
    }

    #[tokio::test]
    async fn test_explicit_file_version_overrides_edition() {
        let dataset = InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                features: change(Some("17"), &[], &[]),
                data_storage_version: Some(LanceFileVersion::V2_1),
                ..Default::default()
            })
            .execute(vec![batch()])
            .await
            .unwrap();
        assert_eq!(dataset.features().to_string(), "17");
        assert_eq!(
            dataset.manifest.data_storage_format.lance_file_format(),
            LanceFileVersion::V2_1.resolve()
        );
    }

    #[rstest]
    #[case::edition(Some("17"), &[], "17")]
    #[case::metadata(
        None,
        &["inline_deletions"],
        "no edition +inline_deletions +pinned_features"
    )]
    #[case::row_ids(None, &["stable_row_ids"], "no edition +stable_row_ids")]
    #[case::field_ids(
        None,
        &["non_reusable_field_ids"],
        "no edition +non_reusable_field_ids"
    )]
    #[case::everything(Some("17"), &["stable_row_ids"], "17 +stable_row_ids")]
    #[tokio::test]
    async fn test_update_features_is_one_commit(
        #[case] edition: Option<&str>,
        #[case] enable: &[&str],
        #[case] expected: &str,
    ) {
        let mut dataset = create(FeatureChange::default()).await;
        let change = change(edition, enable, &[]);
        dataset.update_features(&change).await.unwrap();
        assert_eq!(dataset.features().to_string(), expected);
        assert_eq!(dataset.version_id(), 2);
        dataset.validate().await.unwrap();

        // Asking again changes nothing.
        dataset.update_features(&change).await.unwrap();
        assert_eq!(dataset.version_id(), 2);

        // Features stay enabled through writes that do not use them.
        dataset.delete("id = 2").await.unwrap();
        let reloaded = dataset.checkout_version(3).await.unwrap();
        assert_eq!(reloaded.features().to_string(), expected);
        assert_eq!(reloaded.count_rows(None).await.unwrap(), 2);
    }

    #[tokio::test]
    async fn test_enabling_metadata_features_survives_a_concurrent_append() {
        let stale = create(FeatureChange::default()).await;
        InsertBuilder::new(Arc::new(stale.clone()))
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            })
            .execute(vec![batch()])
            .await
            .unwrap();
        // This handle does not see the append, so the commit has to rebase over it.
        let stale = CommitBuilder::new(Arc::new(stale))
            .with_feature_change(change(Some("17"), &[], &[]))
            .execute(empty_commit())
            .await
            .unwrap();
        assert_eq!(stale.features().to_string(), "17");
        assert_eq!(stale.count_rows(None).await.unwrap(), 6);

        // A migration has to see the appended rows too.
        let mut stale = stale.checkout_version(1).await.unwrap();
        stale
            .update_features(&change(None, &["stable_row_ids"], &[]))
            .await
            .unwrap();
        assert_eq!(stale.features().to_string(), "17 +stable_row_ids");
        assert_eq!(stale.count_rows(None).await.unwrap(), 6);
        stale.validate().await.unwrap();
    }

    #[tokio::test]
    async fn test_outdated_handle_does_not_skip_the_change() {
        let mut dataset = create(change(None, &["inline_deletions"], &[])).await;
        let mut outdated = dataset.clone();
        dataset
            .update_features(&change(None, &[], &["inline_deletions"]))
            .await
            .unwrap();
        assert_eq!(
            dataset.features().to_string(),
            "no edition +pinned_features"
        );
        outdated
            .update_features(&change(None, &["inline_deletions"], &[]))
            .await
            .unwrap();
        assert_eq!(outdated.version_id(), 3);
        assert_eq!(
            outdated.features().to_string(),
            "no edition +inline_deletions +pinned_features"
        );
    }

    #[tokio::test]
    async fn test_disable_checks_the_version_it_lands_on() {
        let mut dataset = create(change(None, &["inline_deletions"], &[])).await;
        let stale = dataset.clone();
        dataset
            .update_config([("lance.deletions.inline_max_bytes", "1024")])
            .await
            .unwrap();
        dataset.delete("id = 2").await.unwrap();
        assert!(
            dataset.fragments()[0]
                .deletion_file
                .as_ref()
                .unwrap()
                .is_inline()
        );

        // The handle does not see the inline deletions, but the commit does.
        let error = CommitBuilder::new(Arc::new(stale))
            .with_feature_change(change(None, &[], &["inline_deletions"]))
            .execute(empty_commit())
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("'inline_deletions' cannot be"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn test_disable_looks_at_every_retained_version() {
        let schema = ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, true),
            ArrowField::new("price", DataType::Decimal32(9, 2), true),
        ]);
        let batch = RecordBatch::new_empty(Arc::new(schema));
        let mut dataset = InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_3),
                ..Default::default()
            })
            .execute(vec![batch])
            .await
            .unwrap();
        assert_eq!(
            dataset.features().to_string(),
            "no edition +decimal32_and_decimal64"
        );
        let disable = change(None, &[], &["decimal32_and_decimal64"]);
        dataset.drop_columns(&["price"]).await.unwrap();
        let error = dataset.update_features(&disable).await.unwrap_err();
        assert!(
            error.to_string().contains("because version 1 of the table"),
            "{error}"
        );
        // Other commits cannot skip that check.
        let error = CommitBuilder::new(Arc::new(dataset.clone()))
            .with_feature_change(disable.clone())
            .execute(empty_commit())
            .await
            .unwrap_err();
        assert!(error.to_string().contains("Use update_features"), "{error}");
        // Neither can a check that missed a version.
        let error = CommitBuilder::new(Arc::new(dataset.clone()))
            .with_checked_feature_change(disable.clone(), 1)
            .execute(empty_commit())
            .await
            .unwrap_err();
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error}"
        );

        MockClock::advance_system_time(std::time::Duration::from_secs(1));
        dataset
            .cleanup_old_versions(chrono::TimeDelta::zero(), Some(true), None)
            .await
            .unwrap();
        dataset.update_features(&disable).await.unwrap();
        assert_eq!(dataset.features().to_string(), "no edition");
    }

    /// A refused request must not cost the caller a full write first.
    #[tokio::test]
    async fn test_refusals_come_before_the_data_is_written() {
        let dir = TempStrDir::default();
        let dataset = InsertBuilder::new(dir.as_str())
            .with_params(&WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_1),
                ..Default::default()
            })
            .execute(vec![batch()])
            .await
            .unwrap();
        let files = || {
            std::fs::read_dir(std::path::Path::new(dir.as_str()).join("data"))
                .unwrap()
                .count()
        };
        let before = files();
        let overwrite = |features: FeatureChange| WriteParams {
            mode: WriteMode::Overwrite,
            features,
            ..Default::default()
        };

        let table = Arc::new(dataset.clone());
        let error = InsertBuilder::new(table.clone())
            .with_params(&overwrite(change(None, &["stable_row_ids"], &[])))
            .execute(vec![batch()])
            .await
            .unwrap_err();
        assert!(error.to_string().contains("Use update_features"), "{error}");
        let error = InsertBuilder::new(table)
            .with_params(&overwrite(change(Some("17"), &[], &[])))
            .execute_uncommitted(vec![batch()])
            .await
            .unwrap_err();
        assert!(error.to_string().contains("with_feature_change"), "{error}");
        assert!(error.to_string().contains("update_features"), "{error}");

        assert_eq!(files(), before);

        // The table accepts the same overwrite when the features can be enabled.
        let dataset = InsertBuilder::new(Arc::new(dataset))
            .with_params(&overwrite(change(Some("17"), &[], &[])))
            .execute(vec![batch()])
            .await
            .unwrap();
        assert_eq!(dataset.features().to_string(), "17");
        assert_eq!(
            dataset.manifest.data_storage_format.lance_file_format(),
            LanceFileVersion::V2_2.resolve()
        );
    }

    #[tokio::test]
    async fn test_moving_to_an_edition_raises_the_version_of_new_files() {
        let mut dataset = InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_0),
                ..Default::default()
            })
            .execute(vec![batch()])
            .await
            .unwrap();
        dataset
            .update_features(&change(Some("17"), &[], &[]))
            .await
            .unwrap();
        let dataset = InsertBuilder::new(Arc::new(dataset))
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            })
            .execute(vec![batch()])
            .await
            .unwrap();
        let versions: Vec<_> = dataset
            .fragments()
            .iter()
            .map(|fragment| fragment.files[0].file_version().unwrap())
            .collect();
        assert_eq!(
            versions,
            [
                LanceFileVersion::V2_0.resolve(),
                LanceFileVersion::V2_2.resolve()
            ]
        );
        assert_eq!(dataset.features().to_string(), "17");
        assert_eq!(dataset.count_rows(None).await.unwrap(), 6);
        dataset.validate().await.unwrap();
    }

    #[tokio::test]
    async fn test_restore_does_not_change_features() {
        let dataset = create(FeatureChange::default()).await;
        let restore = Transaction::new(1, Operation::Restore { version: 1 }, None);
        let error = CommitBuilder::new(Arc::new(dataset))
            .with_feature_change(change(Some("17"), &[], &[]))
            .execute(restore)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("a restore cannot"), "{error}");
    }

    #[tokio::test]
    async fn test_append_does_not_change_features() {
        let dataset = create(FeatureChange::default()).await;
        let error = InsertBuilder::new(Arc::new(dataset))
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                features: change(Some("17"), &[], &[]),
                ..Default::default()
            })
            .execute(vec![batch()])
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("update_features"), "{error}");
    }

    /// Enabling a feature either lasts or fails.
    #[rstest]
    #[case::unpinned(&["inline_deletions"], &["pinned_features"], None)]
    #[case::not_pinned_by_name(&["frag_reuse_with_stable_row_ids"], &[], None)]
    #[case::pinned(
        &["inline_deletions"],
        &[],
        Some("no edition +inline_deletions +pinned_features")
    )]
    #[tokio::test]
    async fn test_enabled_feature_is_kept_or_refused(
        #[case] enable: &[&str],
        #[case] disable: &[&str],
        #[case] expected: Option<&str>,
    ) {
        let mut dataset = create(FeatureChange::default()).await;
        let result = dataset
            .update_features(&change(None, enable, disable))
            .await;
        if let Some(expected) = expected {
            result.unwrap();
            assert_eq!(dataset.features().to_string(), expected);
            dataset.delete("id = 1").await.unwrap();
            assert_eq!(dataset.features().to_string(), expected);
        } else {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            assert!(error.to_string().contains("pinned_features"), "{error}");
            assert_eq!(dataset.version_id(), 1);
        }
    }

    /// The migrations promise to conflict with writes that the handle has not seen, even
    /// if they have nothing to prepare.
    #[tokio::test]
    async fn test_field_id_migration_conflicts_on_stale_handle() {
        let mut dataset = create(FeatureChange::default()).await;
        let mut stale = dataset.clone();
        dataset.delete("id = 1").await.unwrap();
        let error = stale.migrate_to_non_reusable_field_ids().await.unwrap_err();
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error}"
        );

        stale.checkout_latest().await.unwrap();
        stale.migrate_to_non_reusable_field_ids().await.unwrap();
        assert_eq!(stale.version_id(), dataset.version_id() + 1);
        assert!(stale.manifest.uses_non_reusable_field_ids());
    }

    #[rstest]
    #[case::pinned_table(true, FeatureChange::default())]
    #[case::overwrite_with_edition(false, change(Some("17"), &[], &[]))]
    #[case::overwrite_with_feature(false, change(None, &["mixed_data_file_versions"], &[]))]
    #[tokio::test]
    async fn test_pinned_table_refuses_legacy_overwrite(
        #[case] is_pinned: bool,
        #[case] requested: FeatureChange,
    ) {
        let edition = is_pinned.then_some("17");
        let dataset = create(change(edition, &[], &[])).await;
        let before = dataset.features().to_string();
        let error = InsertBuilder::new(Arc::new(dataset.clone()))
            .with_params(&WriteParams {
                mode: WriteMode::Overwrite,
                data_storage_version: Some(LanceFileVersion::Legacy),
                features: requested,
                ..Default::default()
            })
            .execute(vec![batch()])
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("mixed_data_file_versions"),
            "{error}"
        );
        let mut latest = dataset;
        latest.checkout_latest().await.unwrap();
        assert_eq!(latest.version_id(), 1);
        assert_eq!(latest.features().to_string(), before);
    }

    #[tokio::test]
    async fn test_creating_with_legacy_files_and_an_edition_writes_nothing() {
        let dir = TempStrDir::default();
        let error = InsertBuilder::new(dir.as_str())
            .with_params(&WriteParams {
                data_storage_version: Some(LanceFileVersion::Legacy),
                features: change(Some("17"), &[], &[]),
                ..Default::default()
            })
            .execute(vec![batch()])
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(!std::path::Path::new(dir.as_str()).join("data").exists());
    }

    #[tokio::test]
    async fn test_composite_operation_refuses_a_feature_change() {
        let dataset = Arc::new(create(FeatureChange::default()).await);
        let composite = || {
            let update = ConfigUpdate::default().with_config(UpdateMap {
                update_entries: vec![("observed", "yes").into()],
                replace: false,
            });
            let step = UserStep::new("set", vec![Action::ConfigUpdate(update)]);
            let operation = Operation::CompositeOperation(CompositeOperation::new(vec![step]));
            Transaction::new(1, operation, None)
        };
        let builder =
            || CommitBuilder::new(dataset.clone()).with_experimental_composite_operations(true);
        let error = builder()
            .with_feature_change(change(Some("17"), &[], &[]))
            .execute(composite())
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("update_features"), "{error}");
        let committed = builder().execute(composite()).await.unwrap();
        assert_eq!(committed.version_id(), 2);
    }

    /// Whichever way a version is written, it has the features of the one before it.
    #[rstest]
    #[tokio::test]
    async fn test_every_kind_of_write_keeps_the_features(
        #[values(true, false)] is_pinned: bool,
        #[values(
            "append",
            "overwrite",
            "compact",
            "restore",
            "shallow_clone",
            "deep_clone",
            "config",
            "detached",
            "drop_index"
        )]
        write: &str,
    ) {
        let features = if is_pinned {
            change(Some("17"), &["stable_row_ids"], &[])
        } else {
            FeatureChange::default()
        };
        let dir = TempStrDir::default();
        let uri = format!("{}/table", dir.as_str());
        let clone_uri = format!("{}/clone", dir.as_str());
        let params = |mode| WriteParams {
            mode,
            ..Default::default()
        };
        let mut dataset = InsertBuilder::new(&uri)
            .with_params(&WriteParams {
                features,
                ..Default::default()
            })
            .execute(vec![batch()])
            .await
            .unwrap();
        let before = dataset.features();
        let mut written = uri.clone();
        match write {
            "append" | "overwrite" => {
                let mode = if write == "append" {
                    WriteMode::Append
                } else {
                    WriteMode::Overwrite
                };
                InsertBuilder::new(Arc::new(dataset))
                    .with_params(&params(mode))
                    .execute(vec![batch()])
                    .await
                    .unwrap();
            }
            "compact" => {
                let mut dataset = InsertBuilder::new(Arc::new(dataset))
                    .with_params(&params(WriteMode::Append))
                    .execute(vec![batch()])
                    .await
                    .unwrap();
                let metrics =
                    crate::dataset::optimize::compact_files(&mut dataset, Default::default(), None)
                        .await
                        .unwrap();
                assert_eq!(metrics.fragments_removed, 2);
            }
            "restore" => {
                dataset.update_config([("a", "b")]).await.unwrap();
                let mut first = dataset.checkout_version(1).await.unwrap();
                first.restore().await.unwrap();
            }
            "shallow_clone" => {
                dataset.shallow_clone(&clone_uri, 1, None).await.unwrap();
                written = clone_uri;
            }
            "deep_clone" => {
                dataset.deep_clone(&clone_uri, 1, None).await.unwrap();
                written = clone_uri;
            }
            "config" => {
                dataset.update_config([("a", "b")]).await.unwrap();
            }
            "detached" => {
                let detached = CommitBuilder::new(Arc::new(dataset))
                    .with_detached(true)
                    .execute(empty_commit())
                    .await
                    .unwrap();
                assert_eq!(detached.features(), before);
            }
            "drop_index" => {
                let index = lance_index::scalar::ScalarIndexParams::default();
                dataset
                    .create_index(&["id"], IndexType::BTree, None, &index, true)
                    .await
                    .unwrap();
                dataset.drop_index("id_idx").await.unwrap();
            }
            _ => unreachable!(),
        }
        let reopened = Dataset::open(&written).await.unwrap();
        // Compared by name: a clone and a config change also set baseline flags.
        assert_eq!(reopened.features().to_string(), before.to_string());
        reopened.validate().await.unwrap();
    }
}
