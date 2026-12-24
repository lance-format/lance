// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Reading and changing the features of a table.

use std::sync::Arc;

use futures::{StreamExt, TryStreamExt, stream};
use lance_table::feature_flags::{
    DisableRule, FEATURES_URL, Feature, FeatureChange, FeatureSet, is_feature_in_use,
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
    /// assert_eq!(dataset.features().to_string(), "16 +stable_row_ids");
    /// assert_eq!(dataset.features().min_lance_version().as_deref(), Some("16.0"));
    /// # }
    /// ```
    pub fn features(&self) -> &FeatureSet {
        self.manifest.feature_set()
    }

    /// Move the table to another edition, or enable and disable single features.
    ///
    /// This is the only way the features of an existing table change, other than the
    /// options and operations that ask for one feature by name. It makes at most one
    /// commit, and none when the table already has the features.
    ///
    /// Enabling a feature can stop older versions of Lance from reading or writing
    /// the table; see [`FeatureSet::min_lance_version`]. Upgrade every client
    /// first. Moving to an edition does not change the table's data file version.
    ///
    /// Features that the rows or the schema have to be prepared for, such as
    /// `stable_row_ids`, conflict with every concurrent write. This does not retry;
    /// check out the latest version and call it again.
    ///
    /// Fails if a feature to disable is still used, or can never be disabled.
    ///
    /// ```
    /// use lance::dataset::FeatureChange;
    ///
    /// # async fn example(dataset: &mut lance::Dataset) -> lance::Result<()> {
    /// let none: &[&str] = &[];
    /// let change = FeatureChange::parse(Some("16"), &["stable_row_ids"], none)?;
    /// dataset.update_features(&change).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn update_features(&mut self, change: &FeatureChange) -> Result<()> {
        let before = *self.features();
        let after = change.apply(before)?;
        if after == before {
            return Ok(());
        }
        self.ensure_unused_in_history(&before, &after).await?;

        let is_added = |feature: Feature| after.is_enabled(feature) && !before.is_enabled(feature);
        let assigns_row_ids = is_added(Feature::StableRowIds);
        let fixes_field_ids = is_added(Feature::NonReusableFieldIds);

        let mut builder =
            CommitBuilder::new(Arc::new(self.clone())).with_feature_change(change.clone());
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

    /// Refuse to drop a feature that an earlier version still needs. The commit only
    /// checks the version it replaces.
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
                let indices =
                    read_manifest_indexes(store, dataset.manifest_location(), &dataset.manifest)
                        .await?;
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

    use arrow_array::{RecordBatch, record_batch};
    use lance_file::version::LanceFileVersion;
    use lance_index::{IndexType, scalar::InvertedIndexParams};
    use mock_instant::thread_local::MockClock;
    use rstest::rstest;

    use super::*;
    use crate::dataset::{InsertBuilder, WriteMode, WriteParams};
    use crate::index::DatasetIndexExt;

    fn change(edition: Option<&str>, enable: &[&str], disable: &[&str]) -> FeatureChange {
        FeatureChange::parse(edition, enable, disable).unwrap()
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
    #[case::default(None, &[], "14", LanceFileVersion::Stable)]
    #[case::oldest(Some("14"), &[], "14", LanceFileVersion::V2_1)]
    #[case::newer(Some("16"), &[], "16", LanceFileVersion::V2_2)]
    #[case::extras(
        Some("16"),
        &["stable_row_ids", "non_reusable_field_ids"],
        "16 +stable_row_ids +non_reusable_field_ids",
        LanceFileVersion::V2_2
    )]
    #[case::table_uuid(None, &["table_uuid"], "14 +table_uuid", LanceFileVersion::Stable)]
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

    #[tokio::test]
    async fn test_explicit_file_version_overrides_edition() {
        let dataset = InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                features: change(Some("16"), &[], &[]),
                data_storage_version: Some(LanceFileVersion::V2_1),
                ..Default::default()
            })
            .execute(vec![batch()])
            .await
            .unwrap();
        assert_eq!(dataset.features().to_string(), "16");
        assert_eq!(
            dataset.manifest.data_storage_format.lance_file_format(),
            LanceFileVersion::V2_1.resolve()
        );
    }

    #[rstest]
    #[case::newer_edition(Some("16"), &[], "16")]
    #[case::metadata(None, &["inline_deletions"], "14 +inline_deletions")]
    #[case::row_ids(None, &["stable_row_ids"], "14 +stable_row_ids")]
    #[case::field_ids(None, &["non_reusable_field_ids"], "14 +non_reusable_field_ids")]
    #[case::everything(
        Some("16"),
        &["stable_row_ids", "non_reusable_field_ids"],
        "16 +stable_row_ids +non_reusable_field_ids"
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
            .update_features(&change(Some("16"), &[], &[]))
            .await
            .unwrap();
        assert_eq!(stale.features().to_string(), "16");
        assert_eq!(stale.count_rows(None).await.unwrap(), 6);

        // A migration would miss the appended rows, so it is refused instead.
        let mut stale = stale.checkout_version(1).await.unwrap();
        let error = stale
            .update_features(&change(None, &["stable_row_ids"], &[]))
            .await
            .unwrap_err();
        assert!(
            matches!(
                error,
                Error::RetryableCommitConflict { .. }
                    | Error::CommitConflict { .. }
                    | Error::TooMuchWriteContention { .. }
            ),
            "{error}"
        );
    }

    #[tokio::test]
    async fn test_disable_checks_the_version_it_lands_on() {
        let mut dataset = create(change(Some("16"), &[], &[])).await;
        let mut stale = dataset.clone();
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
        let error = stale
            .update_features(&change(Some("14"), &["zone_write_seeds"], &[]))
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
            "14 +decimal32_and_decimal64"
        );
        let disable = change(None, &[], &["decimal32_and_decimal64"]);
        dataset.drop_columns(&["price"]).await.unwrap();
        let error = dataset.update_features(&disable).await.unwrap_err();
        assert!(
            error.to_string().contains("because version 1 of the table"),
            "{error}"
        );

        MockClock::advance_system_time(std::time::Duration::from_secs(1));
        dataset
            .cleanup_old_versions(chrono::TimeDelta::zero(), Some(true), None)
            .await
            .unwrap();
        dataset.update_features(&disable).await.unwrap();
        assert_eq!(dataset.features().to_string(), "14");
    }

    #[tokio::test]
    async fn test_append_does_not_change_features() {
        let dataset = Arc::new(create(FeatureChange::default()).await);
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
            features: change(Some("16"), &[], &[]),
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
                 enabled. Enable them with \
                 update_features(enable=[\"independent_covering_fields\", \"object_metadata\"])"
            ),
            "{error}"
        );
        assert!(dataset.load_indices().await.unwrap().is_empty());
    }
}
