// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Reading and changing the features of a table.

use std::sync::Arc;

use futures::{StreamExt, TryStreamExt, stream};
use lance_table::feature_flags::{
    DisableRule, FEATURES_URL, Feature, FeatureChange, FeatureSet, TableFeatures, changes_table,
    is_feature_in_use,
};
use lance_table::io::manifest::read_manifest_indexes;
use lance_table::transaction::{Operation, Transaction, UpdateMap};

use super::{CommitBuilder, Dataset, fix_schema};
use crate::{Error, Result};

impl Dataset {
    /// The features this version of the table has enabled.
    ///
    /// It is shown relative to the nearest edition:
    ///
    /// ```
    /// # async fn example(dataset: &lance::Dataset) {
    /// assert_eq!(dataset.features().to_string(), "15 +stable_row_ids");
    /// assert_eq!(dataset.features().min_lance_version().as_deref(), Some("15.0"));
    /// # }
    /// ```
    pub fn features(&self) -> TableFeatures {
        self.manifest.table_features()
    }

    /// Move the table to another edition, or enable and disable single features.
    ///
    /// This makes at most one commit, and none when the table already has the features.
    /// Other ways to change them are an overwrite with [`WriteParams::features`] and
    /// the options and operations that need one feature and enable it.
    ///
    /// [`WriteParams::features`]: crate::dataset::WriteParams::features
    ///
    /// Enabling a feature can stop older versions of Lance from reading or writing
    /// the table; see [`TableFeatures::min_lance_version`]. Upgrade every client
    /// first.
    ///
    /// Moving to an edition also changes the data file version of new files, unless the
    /// table already writes a newer one. Existing files are never rewritten, so a table
    /// with older files needs `mixed_data_file_versions`, which edition 12 and later have.
    ///
    /// Features that the rows or the schema have to be prepared for, such as
    /// `stable_row_ids`, conflict with every concurrent write. This does not retry;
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
    /// let change = FeatureChange::parse(Some("15"), &["stable_row_ids"], none)?;
    /// dataset.update_features(&change).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn update_features(&mut self, change: &FeatureChange) -> Result<()> {
        // An outdated handle does not know what the table has enabled.
        let mut latest = self.clone();
        latest.checkout_latest().await?;
        latest.update_features_from_this_version(change).await?;
        *self = latest;
        Ok(())
    }

    /// Like [`Self::update_features`], but preparing rows or the schema conflicts
    /// with writes that this handle has not seen.
    pub(super) async fn update_features_from_this_version(
        &mut self,
        change: &FeatureChange,
    ) -> Result<()> {
        let before = *self.manifest.feature_set();
        let after = change.apply(before)?;
        if !changes_table(&self.manifest, change)? {
            return Ok(());
        }
        self.ensure_unused_in_history(&before, &after).await?;

        let is_added = |feature: Feature| after.is_enabled(feature) && !before.is_enabled(feature);
        let assigns_row_ids = is_added(Feature::StableRowIds);
        let fixes_field_ids = is_added(Feature::NonReusableFieldIds);

        let mut builder = CommitBuilder::new(Arc::new(self.clone()))
            .with_checked_feature_change(change.clone(), self.manifest.version);
        let operation = if assigns_row_ids || fixes_field_ids {
            // `Merge` conflicts with every operation that modifies data, so a
            // successful commit means that no concurrent write was missed.
            builder = builder.with_max_retries(0);
            let mut manifest = self.manifest.as_ref().clone();
            if fixes_field_ids {
                fix_schema(&mut manifest)?;
                builder = builder.with_non_reusable_field_id_migration_activation();
            }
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
        let store = self.object_store(None).await?;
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
    use lance_file::version::{ConcreteFileVersion, LanceFileVersion};
    use rstest::rstest;

    use super::*;
    use crate::dataset::{InsertBuilder, WriteMode, WriteParams};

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
    #[case::default(None, &[], "12", LanceFileVersion::Stable)]
    #[case::oldest(Some("1"), &[], "1", LanceFileVersion::V2_0)]
    #[case::newer_files(Some("6"), &[], "6", LanceFileVersion::V2_1)]
    #[case::same_as_default(Some("12"), &[], "12", LanceFileVersion::V2_2)]
    #[case::newer(Some("15"), &[], "15", LanceFileVersion::V2_2)]
    #[case::extras(
        Some("15"),
        &["stable_row_ids", "non_reusable_field_ids"],
        "15 +stable_row_ids +non_reusable_field_ids",
        LanceFileVersion::V2_2
    )]
    #[case::table_uuid(None, &["table_uuid"], "12 +table_uuid", LanceFileVersion::Stable)]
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
    async fn test_legacy_blob_table_keeps_its_file_version_in_newer_editions() {
        let blob = ArrowField::new("blob", DataType::LargeBinary, true)
            .with_metadata([(lance_arrow::BLOB_META_KEY.to_string(), "true".to_string())].into());
        let schema = Arc::new(ArrowSchema::new(vec![blob]));
        let values = Arc::new(LargeBinaryArray::from(vec![Some(b"a".as_slice())]));
        let batch = RecordBatch::try_new(schema.clone(), vec![values]).unwrap();
        let rows = || RecordBatchIterator::new([Ok(batch.clone())], schema.clone());
        let params = WriteParams {
            features: change(Some("6"), &[], &[]),
            ..Default::default()
        };
        let mut dataset = Dataset::write(rows(), "memory://", Some(params))
            .await
            .unwrap();

        dataset
            .update_features(&change(Some("12"), &[], &[]))
            .await
            .unwrap();
        assert_eq!(dataset.features().to_string(), "12");
        dataset.append(rows(), None).await.unwrap();
        assert_eq!(dataset.count_rows(None).await.unwrap(), 2);
        assert_eq!(
            dataset.manifest().data_storage_format.lance_file_format(),
            ConcreteFileVersion::V2_1
        );
    }

    /// Legacy files cannot be mixed with others, but an overwrite leaves none to mix.
    #[rstest]
    #[case(None, "1 +covered_index_metadata")]
    #[case(Some("6"), "1")]
    #[tokio::test]
    async fn test_overwriting_with_legacy_files_drops_mixed_file_versions(
        #[case] edition: Option<&str>,
        #[case] expected: &str,
    ) {
        let params = WriteParams {
            features: change(edition, &[], &[]),
            ..Default::default()
        };
        let dataset = InsertBuilder::new("memory://")
            .with_params(&params)
            .execute(vec![batch()])
            .await
            .unwrap();
        let dataset = InsertBuilder::new(Arc::new(dataset))
            .with_params(&WriteParams {
                mode: WriteMode::Overwrite,
                data_storage_version: Some(LanceFileVersion::Legacy),
                ..Default::default()
            })
            .execute(vec![batch()])
            .await
            .unwrap();
        assert_eq!(dataset.features().to_string(), expected);
        assert_eq!(dataset.count_rows(None).await.unwrap(), 3);
    }

    #[tokio::test]
    async fn test_explicit_file_version_overrides_edition() {
        let dataset = InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                features: change(Some("15"), &[], &[]),
                data_storage_version: Some(LanceFileVersion::V2_1),
                ..Default::default()
            })
            .execute(vec![batch()])
            .await
            .unwrap();
        assert_eq!(dataset.features().to_string(), "15");
        assert_eq!(
            dataset.manifest.data_storage_format.lance_file_format(),
            LanceFileVersion::V2_1.resolve()
        );
    }

    #[rstest]
    #[case::newer_edition(Some("15"), &[], "15")]
    #[case::metadata(None, &["inline_deletions"], "12 +inline_deletions")]
    #[case::row_ids(None, &["stable_row_ids"], "12 +stable_row_ids +row_addr_indices")]
    #[case::field_ids(None, &["non_reusable_field_ids"], "12 +non_reusable_field_ids")]
    #[case::everything(
        Some("15"),
        &["stable_row_ids", "non_reusable_field_ids"],
        "15 +stable_row_ids +non_reusable_field_ids"
    )]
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
        let mut stale = create(FeatureChange::default()).await;
        InsertBuilder::new(Arc::new(stale.clone()))
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            })
            .execute(vec![batch()])
            .await
            .unwrap();
        stale
            .update_features(&change(Some("15"), &[], &[]))
            .await
            .unwrap();
        assert_eq!(stale.features().to_string(), "15");
        assert_eq!(stale.count_rows(None).await.unwrap(), 6);

        // A migration has to see the appended rows too.
        let mut stale = stale.checkout_version(1).await.unwrap();
        stale
            .update_features(&change(None, &["stable_row_ids"], &[]))
            .await
            .unwrap();
        assert_eq!(stale.features().to_string(), "15 +stable_row_ids");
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
        outdated
            .update_features(&change(None, &["inline_deletions"], &[]))
            .await
            .unwrap();
        assert_eq!(outdated.version_id(), 3);
        assert_eq!(outdated.features().to_string(), "12 +inline_deletions");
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
        let schema = arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("id", arrow_schema::DataType::Int32, true),
            arrow_schema::Field::new("price", arrow_schema::DataType::Decimal32(9, 2), true),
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
            "12 +decimal32_and_decimal64"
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

        dataset
            .cleanup_old_versions(chrono::TimeDelta::zero(), Some(true), None)
            .await
            .unwrap();
        dataset.update_features(&disable).await.unwrap();
        assert_eq!(dataset.features().to_string(), "12");
    }

    #[tokio::test]
    async fn test_leaving_an_edition_keeps_what_cannot_be_disabled() {
        let mut dataset = create(change(Some("15"), &[], &[])).await;
        let error = dataset
            .update_features(&change(Some("12"), &[], &[]))
            .await
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Keep it with enable=[\"zone_write_seeds\"]"),
            "{error}"
        );
        dataset
            .update_features(&change(Some("12"), &["zone_write_seeds"], &[]))
            .await
            .unwrap();
        assert_eq!(dataset.features().to_string(), "12 +zone_write_seeds");
    }

    /// A refused request must not cost the caller a full write first.
    #[tokio::test]
    async fn test_refusals_come_before_the_data_is_written() {
        let dir = lance_core::utils::tempfile::TempStrDir::default();
        let mut dataset = InsertBuilder::new(dir.as_str())
            .with_params(&WriteParams {
                features: change(Some("6"), &[], &[]),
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
        let mixed = "needs feature mixed_data_file_versions";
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
        let error = InsertBuilder::new(table.clone())
            .with_params(&overwrite(change(Some("15"), &[], &[])))
            .execute_uncommitted(vec![batch()])
            .await
            .unwrap_err();
        assert!(error.to_string().contains("with_feature_change"), "{error}");

        let error = crate::dataset::UpdateBuilder::new(table)
            .set("value", "0")
            .unwrap()
            .data_storage_version(LanceFileVersion::V2_2)
            .build()
            .err()
            .unwrap();
        assert!(error.to_string().contains(mixed), "{error}");
        let options = crate::dataset::optimize::CompactionOptions {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        };
        let error = crate::dataset::optimize::compact_files(&mut dataset, options, None)
            .await
            .unwrap_err();
        assert!(error.to_string().contains(mixed), "{error}");

        let decimal = crate::dataset::NewColumnTransform::SqlExpressions(vec![(
            "price".into(),
            "arrow_cast(id, 'Decimal32(9, 2)')".into(),
        )]);
        let error = dataset.add_columns(decimal, None, None).await.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("needs feature decimal32_and_decimal64"),
            "{error}"
        );
        // No edition has the feature.
        assert!(
            error
                .to_string()
                .contains("Enable it with update_features(enable=[\"decimal32_and_decimal64\"])"),
            "{error}"
        );
        assert_eq!(files(), before);

        // The table accepts the same overwrite when the features can be enabled.
        let dataset = InsertBuilder::new(Arc::new(dataset))
            .with_params(&overwrite(change(Some("15"), &[], &[])))
            .execute(vec![batch()])
            .await
            .unwrap();
        assert_eq!(dataset.features().to_string(), "15");
        assert_eq!(
            dataset.manifest.data_storage_format.lance_file_format(),
            LanceFileVersion::V2_2.resolve()
        );
    }

    /// Edition 12 can store blobs but lacks the feature, so naming it differs from
    /// leaving the edition out.
    #[tokio::test]
    async fn test_named_edition_decides_whether_blobs_are_managed() {
        let schema = Arc::new(arrow_schema::Schema::new(vec![crate::blob::blob_field(
            "blob", true,
        )]));
        for (edition, expected) in [
            (None, "12 +managed_blobs"),
            (Some("12"), "12"),
            (Some("15"), "15"),
        ] {
            let dataset = InsertBuilder::new("memory://")
                .with_params(&WriteParams {
                    features: change(edition, &[], &[]),
                    data_storage_version: Some(LanceFileVersion::V2_2),
                    ..Default::default()
                })
                .execute(vec![RecordBatch::new_empty(schema.clone())])
                .await
                .unwrap();
            assert_eq!(dataset.features().to_string(), expected);
        }
    }

    /// Stable row IDs from before editions come without `row_addr_indices`.
    #[tokio::test]
    async fn test_older_stable_row_id_table_needs_row_addr_indices_for_new_indices() {
        let mut dataset = create(change(None, &["stable_row_ids"], &["row_addr_indices"])).await;
        assert_eq!(dataset.features().to_string(), "12 +stable_row_ids");
        let params = lance_index::scalar::ScalarIndexParams::default();
        let mut index = dataset.create_index_builder(&["id"], IndexType::BTree, &params);
        let error = index.execute_uncommitted().await.unwrap_err();
        assert!(
            error.to_string().contains(
                "Creating a BTree index on a table with stable row IDs needs feature \
                 row_addr_indices"
            ),
            "{error}"
        );
        dataset
            .update_features(&change(None, &["row_addr_indices"], &[]))
            .await
            .unwrap();
        dataset
            .create_index(&["id"], IndexType::BTree, None, &params, false)
            .await
            .unwrap();
        let error = dataset
            .update_features(&change(None, &[], &["row_addr_indices"]))
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("because the table uses it"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn test_moving_editions_changes_the_version_of_new_files() {
        let mut dataset = create(change(Some("1"), &[], &[])).await;
        let error = dataset
            .update_features(&change(Some("6"), &[], &[]))
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("Move to edition 12 or later"),
            "{error}"
        );
        assert_eq!(dataset.version_id(), 1);

        dataset
            .update_features(&change(Some("12"), &[], &[]))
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
        assert_eq!(dataset.features().to_string(), "12");
        assert_eq!(dataset.count_rows(None).await.unwrap(), 6);
        dataset.validate().await.unwrap();
    }

    #[tokio::test]
    async fn test_restore_does_not_change_features() {
        let dataset = create(FeatureChange::default()).await;
        let restore = Transaction::new(1, Operation::Restore { version: 1 }, None);
        let error = CommitBuilder::new(Arc::new(dataset))
            .with_feature_change(change(Some("15"), &[], &[]))
            .execute(restore)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("a restore cannot"), "{error}");
    }

    #[tokio::test]
    async fn test_append_does_not_change_features() {
        let dataset = Arc::new(create(change(Some("1"), &[], &[])).await);
        let append = |params: WriteParams| {
            let dataset = dataset.clone();
            async move {
                InsertBuilder::new(dataset)
                    .with_params(&params)
                    .execute(vec![batch()])
                    .await
                    .unwrap_err()
            }
        };
        let error = append(WriteParams {
            mode: WriteMode::Append,
            features: change(Some("15"), &[], &[]),
            ..Default::default()
        })
        .await;
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("update_features"), "{error}");

        let error = append(WriteParams {
            mode: WriteMode::Append,
            data_storage_version: Some(LanceFileVersion::V2_1),
            ..Default::default()
        })
        .await;
        assert!(
            error
                .to_string()
                .contains("needs feature mixed_data_file_versions"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn test_refusal_names_every_missing_feature() {
        let mut dataset = create(FeatureChange::default()).await;
        let texts = record_batch!(("text", Utf8, ["a", "b", "c"]), ("id", Int32, [1, 2, 3]));
        let schema = texts.as_ref().unwrap().schema();
        let reader = arrow_array::RecordBatchIterator::new([texts], schema);
        dataset.merge(reader, "id", "id").await.unwrap();
        let params = InvertedIndexParams::default().with_covering_columns(vec!["value".into()]);
        let error = dataset
            .create_index(&["text"], IndexType::Inverted, None, &params, false)
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains(
                "Creating a full-text index with covering columns needs features \
                 independent_covering_fields and object_metadata, which this table has not \
                 enabled. Move the table to edition 15 with update_features(edition=\"15\"), \
                 or enable only these features with \
                 update_features(enable=[\"independent_covering_fields\", \"object_metadata\"])"
            ),
            "{error}"
        );
        assert!(dataset.load_indices().await.unwrap().is_empty());
    }
}
