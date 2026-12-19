// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use crate::dataset::transaction::{Operation, TransactionBuilder, UpdateMap, UpdateMapEntry};

use super::Dataset;
use crate::Result;
use futures::future::BoxFuture;
use lance_core::datatypes::FieldId;
use lance_core::datatypes::FieldRef;
use lance_core::datatypes::Schema;

/// Execute a metadata update operation on a dataset.
/// This is moved from Dataset::update_op to keep metadata logic in this module.
pub async fn execute_metadata_update(dataset: &mut Dataset, operation: Operation) -> Result<()> {
    execute_metadata_update_with_properties(dataset, operation, None).await
}

async fn execute_metadata_update_with_properties(
    dataset: &mut Dataset,
    operation: Operation,
    transaction_properties: Option<Arc<HashMap<String, String>>>,
) -> Result<()> {
    let transaction = TransactionBuilder::new(dataset.manifest.version, operation)
        .transaction_properties(transaction_properties)
        .build();
    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await?;
    Ok(())
}

/// Builder for metadata update operations that supports optional replace semantics.
/// This provides backward compatibility while adding new functionality.
pub struct UpdateMetadataBuilder<'a> {
    dataset: &'a mut Dataset,
    values: Vec<UpdateMapEntry>,
    replace: bool,
    metadata_type: MetadataType,
    transaction_properties: Option<Arc<HashMap<String, String>>>,
}

/// Type of metadata being updated
pub enum MetadataType {
    Config,
    TableMetadata,
    SchemaMetadata,
}

impl<'a> UpdateMetadataBuilder<'a> {
    pub fn new(
        dataset: &'a mut Dataset,
        values: impl IntoIterator<Item = impl Into<UpdateMapEntry>>,
        metadata_type: MetadataType,
    ) -> Self {
        Self {
            dataset,
            values: values.into_iter().map(Into::into).collect(),
            replace: false,
            metadata_type,
            transaction_properties: None,
        }
    }

    /// Set the replace flag to true, causing the entire metadata map to be replaced
    /// instead of merged.
    pub fn replace(mut self) -> Self {
        self.replace = true;
        self
    }

    /// Attach transaction properties to the metadata update commit.
    pub fn with_transaction_properties(mut self, properties: HashMap<String, String>) -> Self {
        self.transaction_properties = Some(Arc::new(properties));
        self
    }

    fn create_update_map(values: Vec<UpdateMapEntry>, replace: bool) -> UpdateMap {
        UpdateMap {
            update_entries: values,
            replace,
        }
    }
}

impl<'a> std::future::IntoFuture for UpdateMetadataBuilder<'a> {
    type Output = Result<HashMap<String, String>>;
    type IntoFuture = BoxFuture<'a, Self::Output>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(async move {
            let update_map = Self::create_update_map(self.values, self.replace);

            let operation = match self.metadata_type {
                MetadataType::Config => Operation::UpdateConfig {
                    config_updates: Some(update_map),
                    table_metadata_updates: None,
                    schema_metadata_updates: None,
                    field_metadata_updates: HashMap::new(),
                },
                MetadataType::TableMetadata => Operation::UpdateConfig {
                    config_updates: None,
                    table_metadata_updates: Some(update_map),
                    schema_metadata_updates: None,
                    field_metadata_updates: HashMap::new(),
                },
                MetadataType::SchemaMetadata => Operation::UpdateConfig {
                    config_updates: None,
                    table_metadata_updates: None,
                    schema_metadata_updates: Some(update_map),
                    field_metadata_updates: HashMap::new(),
                },
            };

            execute_metadata_update_with_properties(
                self.dataset,
                operation,
                self.transaction_properties,
            )
            .await?;

            // Get result after the update
            let result = match self.metadata_type {
                MetadataType::Config => self.dataset.manifest.config.clone(),
                MetadataType::TableMetadata => self.dataset.manifest.table_metadata.clone(),
                MetadataType::SchemaMetadata => self.dataset.manifest.schema.metadata.clone(),
            };

            Ok(result)
        })
    }
}

/// `earlier` followed by an update() of `later` on the same map, as one update.
fn chain_update(earlier: UpdateMap, later: Vec<UpdateMapEntry>) -> UpdateMap {
    let mut update_entries = earlier.update_entries;
    if !earlier.replace {
        update_entries.extend(later);
        return UpdateMap {
            update_entries,
            replace: false,
        };
    }
    // A replace ignores entries without a value, so a later deletion has to
    // drop the key from the replacement rather than be appended to it.
    for entry in later {
        update_entries.retain(|existing| existing.key != entry.key);
        if entry.value.is_some() {
            update_entries.push(entry);
        }
    }
    UpdateMap {
        update_entries,
        replace: true,
    }
}

#[derive(Debug)]
pub struct UpdateFieldMetadataBuilder<'a> {
    dataset: &'a mut Dataset,
    field_metadata_updates: HashMap<FieldId, UpdateMap>,
    expected_latest_version: Option<u64>,
    transaction_properties: Option<Arc<HashMap<String, String>>>,
}

impl<'a> UpdateFieldMetadataBuilder<'a> {
    pub fn new(dataset: &'a mut Dataset) -> Self {
        Self {
            dataset,
            field_metadata_updates: HashMap::new(),
            expected_latest_version: None,
            transaction_properties: None,
        }
    }

    fn apply<'b>(
        mut self,
        field: impl Into<FieldRef<'b>> + 'b,
        values: impl IntoIterator<Item = impl Into<UpdateMapEntry>>,
        replace: bool,
    ) -> Result<Self> {
        let field_id = field.into().into_id(self.dataset.schema())?;
        let entries = values.into_iter().map(Into::into).collect();
        // Calls for the same field combine in order into their net effect on
        // the field's metadata. A replace() discards whatever came before it.
        let update = match self.field_metadata_updates.remove(&field_id) {
            Some(earlier) if !replace => chain_update(earlier, entries),
            _ => UpdateMap {
                update_entries: entries,
                replace,
            },
        };
        self.field_metadata_updates.insert(field_id, update);
        Ok(self)
    }
    pub fn update<'b>(
        self,
        field: impl Into<FieldRef<'b>> + 'b,
        values: impl IntoIterator<Item = impl Into<UpdateMapEntry>>,
    ) -> Result<Self> {
        self.apply(field, values, false)
    }

    /// Replace the whole metadata map of `field` with `values`: keys that are
    /// not restated are removed.
    ///
    /// Restate every annotation needed to decode or interpret the values the
    /// field already holds: the packed keys (`packed`,
    /// `lance-encoding:packed`), the blob key (`lance-encoding:blob`), and
    /// extension-type metadata (`ARROW:extension:name`,
    /// `ARROW:extension:metadata`), with their values unchanged. The update is
    /// refused if it changes, adds or drops a packed or blob key, or the
    /// extension name of a Blob v2 field. Other extension-type metadata is
    /// not checked, and dropping it makes readers return the values as their
    /// storage type.
    pub fn replace<'b>(
        self,
        field: impl Into<FieldRef<'b>> + 'b,
        values: impl IntoIterator<Item = impl Into<UpdateMapEntry>>,
    ) -> Result<Self> {
        self.apply(field, values, true)
    }

    /// Require `expected_latest_version` to still be latest when the metadata
    /// commit lands. This uses Lance's conditional commit path: the commit
    /// gets one attempt at `expected_latest_version + 1` and fails on any
    /// intervening manifest, such as a Restore.
    ///
    /// ```
    /// # use lance::Dataset;
    /// # async fn update(mut dataset: Dataset) -> lance::Result<()> {
    /// let expected = dataset.version_id();
    /// dataset
    ///     .update_field_metadata()
    ///     .update("column", [("key", "value")])?
    ///     .with_expected_latest_version(expected)
    ///     .await?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_expected_latest_version(mut self, expected_latest_version: u64) -> Self {
        self.expected_latest_version = Some(expected_latest_version);
        self
    }

    /// Attach transaction properties to the field metadata update commit.
    pub fn with_transaction_properties(mut self, properties: HashMap<String, String>) -> Self {
        self.transaction_properties = Some(Arc::new(properties));
        self
    }
}

impl<'a> std::future::IntoFuture for UpdateFieldMetadataBuilder<'a> {
    type Output = Result<&'a Schema>;
    type IntoFuture = BoxFuture<'a, Self::Output>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(async move {
            let operation = Operation::UpdateConfig {
                config_updates: None,
                table_metadata_updates: None,
                schema_metadata_updates: None,
                field_metadata_updates: self.field_metadata_updates,
            };
            if let Some(expected_latest_version) = self.expected_latest_version {
                let transaction = TransactionBuilder::new(self.dataset.manifest.version, operation)
                    .transaction_properties(self.transaction_properties)
                    .build();
                self.dataset
                    .apply_commit_with_expected_latest_version(
                        transaction,
                        &Default::default(),
                        &Default::default(),
                        Some(expected_latest_version),
                    )
                    .await?;
            } else {
                execute_metadata_update_with_properties(
                    self.dataset,
                    operation,
                    self.transaction_properties,
                )
                .await?;
            }
            Ok(self.dataset.schema())
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    use lance_core::Error;
    use lance_datagen::{BatchCount, RowCount, array, gen_batch};
    use lance_derive::async_trait;
    use lance_io::object_store::ObjectStore;
    use lance_table::format::{IndexMetadata, Manifest, Transaction as ManifestTransaction};
    use lance_table::io::commit::{
        CommitError, CommitHandler, ManifestLocation, ManifestNamingScheme, ManifestWriter,
        RenameCommitHandler,
    };
    use object_store::path::Path as ObjectPath;
    use rstest::rstest;

    use super::*;
    use crate::blob::{BlobArrayBuilder, blob_field};
    use crate::dataset::WriteParams;
    use crate::dataset::builder::DatasetBuilder;
    use arrow_array::cast::AsArray;
    use arrow_array::{
        ArrayRef, Int32Array, RecordBatch, RecordBatchIterator, UInt32Array, types::Int32Type,
    };
    use arrow_schema::{DataType, Field as ArrowField, Fields, Schema as ArrowSchema};
    use lance_arrow::RecordBatchExt;
    use lance_file::version::LanceFileVersion;

    struct AppendBeforeCommit {
        inner: Arc<dyn CommitHandler>,
        append: Mutex<Option<Dataset>>,
        triggered: AtomicBool,
    }

    impl std::fmt::Debug for AppendBeforeCommit {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("AppendBeforeCommit").finish_non_exhaustive()
        }
    }

    #[async_trait]
    impl CommitHandler for AppendBeforeCommit {
        fn is_manifest_write_once(&self) -> bool {
            self.inner.is_manifest_write_once()
        }

        async fn commit(
            &self,
            manifest: &mut Manifest,
            indices: Option<Vec<IndexMetadata>>,
            base_path: &ObjectPath,
            object_store: &ObjectStore,
            manifest_writer: ManifestWriter,
            naming_scheme: ManifestNamingScheme,
            transaction: Option<ManifestTransaction>,
        ) -> std::result::Result<ManifestLocation, CommitError> {
            if !self.triggered.swap(true, Ordering::SeqCst) {
                let mut append = self
                    .append
                    .lock()
                    .unwrap()
                    .take()
                    .expect("append fixture is available once");
                let data = gen_batch()
                    .col("i", array::step::<Int32Type>())
                    .into_reader_rows(RowCount::from(4), BatchCount::from(1));
                append
                    .append(data, None)
                    .await
                    .map_err(CommitError::OtherError)?;
            }
            self.inner
                .commit(
                    manifest,
                    indices,
                    base_path,
                    object_store,
                    manifest_writer,
                    naming_scheme,
                    transaction,
                )
                .await
        }
    }

    /// A dataset whose columns are all **non-nullable**, so a primary key can be
    /// installed on one. `gen_batch` produces nullable columns, and a primary
    /// key column must not be nullable.
    async fn dataset_with_non_nullable_columns(uri: &str, names: &[&str]) -> Dataset {
        let schema = Arc::new(ArrowSchema::new(
            names
                .iter()
                .map(|name| ArrowField::new(*name, DataType::Int32, false))
                .collect::<Vec<_>>(),
        ));
        let columns: Vec<ArrayRef> = names
            .iter()
            .map(|_| Arc::new(Int32Array::from((0..10).collect::<Vec<i32>>())) as ArrayRef)
            .collect();
        let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        Dataset::write(reader, uri, None).await.unwrap()
    }

    #[rstest]
    #[tokio::test]
    async fn test_update_config() {
        let data = gen_batch()
            .col("i", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(100), BatchCount::from(1));
        let mut dataset = Dataset::write(data, "memory://", None).await.unwrap();

        // Insert
        let mut desired_config = dataset.manifest.config.clone();
        desired_config.insert("lance.test".to_string(), "value".to_string());
        desired_config.insert("other-key".to_string(), "other-value".to_string());

        dataset
            .update_config([("lance.test", "value"), ("other-key", "other-value")])
            .await
            .unwrap();
        assert_eq!(dataset.manifest.config, desired_config);
        assert_eq!(dataset.config(), &desired_config);

        // Update and delete
        let mut desired_config = dataset.manifest.config.clone();
        desired_config.insert("other-key".to_string(), "new-value".to_string());
        desired_config.remove("lance.test");

        dataset
            .update_config([("other-key", Some("new-value")), ("lance.test", None)])
            .await
            .unwrap();

        // Replace
        let desired_config = HashMap::from_iter([
            ("k1".to_string(), "v1".to_string()),
            ("k2".to_string(), "v2".to_string()),
        ]);
        dataset
            .update_config([("k1", "v1"), ("k2", "v2")])
            .replace()
            .await
            .unwrap();
        assert_eq!(dataset.config(), &desired_config);

        // Clear
        dataset
            .update_config([] as [UpdateMapEntry; 0])
            .replace()
            .await
            .unwrap();
        assert!(dataset.config().is_empty());
    }

    #[tokio::test]
    async fn test_update_config_rejects_policy_with_legacy_filters() {
        let data = gen_batch()
            .col("i", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(100), BatchCount::from(1));
        let mut dataset = Dataset::write(data, "memory://", None).await.unwrap();
        let error = dataset
            .update_config([
                ("lance.auto_cleanup.policy_interval", "1"),
                (
                    "lance.auto_cleanup.policy",
                    r#"{"rules":[{"type":"remove_all","older_than":"30days"}]}"#,
                ),
                ("lance.auto_cleanup.older_than", "7days"),
            ])
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("cannot be combined"));
        assert_eq!(dataset.version_id(), 1);
    }

    #[tokio::test]
    async fn field_metadata_expected_latest_version_commits_when_current() {
        let mut dataset = test_dataset_nested().await;
        let expected_latest_version = dataset.version_id();

        let schema = dataset
            .update_field_metadata()
            .update("name", [("fixture.freshness", "committed")])
            .unwrap()
            .with_expected_latest_version(expected_latest_version)
            .await
            .unwrap();

        assert_eq!(
            schema
                .field("name")
                .unwrap()
                .metadata
                .get("fixture.freshness"),
            Some(&"committed".to_string())
        );
        assert_eq!(dataset.version_id(), expected_latest_version + 1);
        assert_eq!(
            dataset
                .schema()
                .field("name")
                .unwrap()
                .metadata
                .get("fixture.freshness"),
            Some(&"committed".to_string())
        );
    }

    #[tokio::test]
    async fn field_metadata_expected_latest_version_rejects_restore_race() {
        let data = gen_batch()
            .col("i", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(8), BatchCount::from(1));
        let mut dataset = Dataset::write(data, "memory://", None).await.unwrap();
        dataset
            .update_config([("fixture.version", "2")])
            .await
            .unwrap();
        let expected_latest_version = dataset.version_id();
        let mut restore = dataset.checkout_version(1).await.unwrap();
        let update = dataset
            .update_field_metadata()
            .update("i", [("fixture.freshness", "must-not-land")])
            .unwrap()
            .with_expected_latest_version(expected_latest_version);

        restore.restore_from(expected_latest_version).await.unwrap();

        let error = update.await.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("latest version advanced from the expected"),
            "{error}"
        );
        let mut latest = dataset.clone();
        latest.checkout_latest().await.unwrap();
        assert!(
            !latest
                .schema()
                .field("i")
                .unwrap()
                .metadata
                .contains_key("fixture.freshness")
        );
    }

    /// The append lands from the commit handler after the version precheck.
    /// The default path retries and rebases; the version fence must not retry.
    #[rstest]
    #[case::default_retries_compatible_append(false)]
    #[case::expected_version_rejects_after_cas(true)]
    #[tokio::test]
    async fn field_metadata_append_before_commit_respects_expected_version(#[case] fenced: bool) {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let data = gen_batch()
            .col("i", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(4), BatchCount::from(1));
        let dataset = Dataset::write(data, uri, None).await.unwrap();
        let expected_latest_version = dataset.version_id();

        let handler = Arc::new(AppendBeforeCommit {
            inner: Arc::new(RenameCommitHandler),
            append: Mutex::new(Some(dataset)),
            triggered: AtomicBool::new(false),
        });
        let mut guarded = DatasetBuilder::from_uri(uri)
            .with_commit_handler(handler.clone())
            .load()
            .await
            .unwrap();
        let update = guarded
            .update_field_metadata()
            .update("i", [("fixture.freshness", "committed")])
            .unwrap();
        if fenced {
            let error = update
                .with_expected_latest_version(expected_latest_version)
                .await
                .unwrap_err();
            assert!(
                matches!(error, Error::RetryableCommitConflict { .. }),
                "{error}"
            );
        } else {
            update.await.unwrap();
        }

        assert!(handler.triggered.load(Ordering::SeqCst));
        guarded.checkout_latest().await.unwrap();
        assert_eq!(
            guarded.version_id(),
            expected_latest_version + if fenced { 1 } else { 2 }
        );
        assert_eq!(guarded.count_rows(None).await.unwrap(), 8);
        assert_eq!(
            guarded
                .schema()
                .field("i")
                .unwrap()
                .metadata
                .contains_key("fixture.freshness"),
            !fenced
        );
    }

    #[tokio::test]
    async fn test_update_table_metadata() {
        let data = gen_batch()
            .col("i", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(100), BatchCount::from(1));
        let mut dataset = Dataset::write(data, "memory://", None).await.unwrap();

        // Insert
        let mut desired_table_meta = dataset.manifest.table_metadata.clone();
        desired_table_meta.insert("lance.table".to_string(), "value".to_string());
        desired_table_meta.insert(
            "other-table-key".to_string(),
            "other-table-value".to_string(),
        );

        dataset
            .update_metadata([
                ("lance.table", "value"),
                ("other-table-key", "other-table-value"),
            ])
            .await
            .unwrap();
        assert_eq!(dataset.manifest.table_metadata, desired_table_meta);

        // Update and delete
        let mut desired_table_meta = dataset.manifest.table_metadata.clone();
        desired_table_meta.insert("other-table-key".to_string(), "new-table-value".to_string());
        desired_table_meta.remove("lance.table");

        dataset
            .update_metadata([
                ("other-table-key", Some("new-table-value")),
                ("lance.table", None),
            ])
            .await
            .unwrap();

        // Replace
        let desired_table_meta = HashMap::from_iter([
            ("k1".to_string(), "v1".to_string()),
            ("k2".to_string(), "v2".to_string()),
        ]);
        dataset
            .update_metadata([("k1", "v1"), ("k2", "v2")])
            .replace()
            .await
            .unwrap();
        assert_eq!(dataset.manifest.table_metadata, desired_table_meta);

        // Clear
        dataset
            .update_metadata([] as [UpdateMapEntry; 0])
            .replace()
            .await
            .unwrap();
        assert!(dataset.manifest.table_metadata.is_empty());
    }

    #[rstest]
    #[case::different_keys("key_b", Some("value_b"), false, false, false)]
    #[case::delete_different_key("key_b", None, false, false, false)]
    #[case::same_key("key_a", Some("value_b"), false, false, true)]
    #[case::delete_same_key("key_a", None, false, false, true)]
    #[case::first_replaces("key_b", Some("value_b"), true, false, true)]
    #[case::second_replaces("key_b", Some("value_b"), false, true, true)]
    #[tokio::test]
    async fn test_concurrent_schema_metadata_updates(
        #[case] second_key: &str,
        #[case] second_value: Option<&str>,
        #[case] first_replaces: bool,
        #[case] second_replaces: bool,
        #[case] expected_conflict: bool,
    ) {
        let data = gen_batch()
            .col("i", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(2), BatchCount::from(1));
        let params = WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        };
        let mut first = Dataset::write(data, "memory://", Some(params))
            .await
            .unwrap();
        let initial_metadata = [("untouched", "preserved"), ("key_b", "old_value")];
        first
            .update_schema_metadata(initial_metadata)
            .await
            .unwrap();
        let fragments = first.manifest.fragments.clone();
        assert_eq!(fragments.len(), 2);
        let mut second = first.clone();
        let read_version = first.version_id();

        let update = first.update_schema_metadata([("key_a", "value_a")]);
        let update = if first_replaces {
            update.replace()
        } else {
            update
        };
        update.await.unwrap();

        let update = second.update_schema_metadata([(second_key, second_value)]);
        let update = if second_replaces {
            update.replace()
        } else {
            update
        };
        let result = update.await;
        let mut expected_metadata = if first_replaces {
            HashMap::new()
        } else {
            HashMap::from(initial_metadata.map(|(key, value)| (key.to_string(), value.to_string())))
        };
        expected_metadata.insert("key_a".to_string(), "value_a".to_string());
        if expected_conflict {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::IncompatibleTransaction { .. }));
            assert!(error.to_string().contains(
                "This UpdateConfig transaction is incompatible with concurrent transaction UpdateConfig"
            ));
        } else {
            assert!(result.is_ok(), "{result:?}");
            if let Some(value) = second_value {
                expected_metadata.insert(second_key.to_string(), value.to_string());
            } else {
                expected_metadata.remove(second_key);
            }
            assert_eq!(second.schema().metadata, expected_metadata);
            assert_eq!(second.version_id(), read_version + 2);
        }

        first.checkout_latest().await.unwrap();
        assert_eq!(first.schema().metadata, expected_metadata);
        assert_eq!(first.manifest.fragments, fragments);
        assert_eq!(first.count_rows(None).await.unwrap(), 2);
        assert_eq!(
            first.version_id(),
            read_version + if expected_conflict { 1 } else { 2 }
        );
    }

    /// Concurrent field metadata updates on the same field conflict only when
    /// they write the same key or either replaces the field's metadata, the
    /// same per-key rule schema and table metadata follow.
    #[rstest]
    #[case::different_keys("key_b", Some("value_b"), false, false, false)]
    #[case::delete_different_key("key_b", None, false, false, false)]
    #[case::same_key("key_a", Some("value_b"), false, false, true)]
    #[case::delete_same_key("key_a", None, false, false, true)]
    #[case::first_replaces("key_b", Some("value_b"), true, false, true)]
    #[case::second_replaces("key_b", Some("value_b"), false, true, true)]
    #[tokio::test]
    async fn test_concurrent_field_metadata_updates(
        #[case] second_key: &str,
        #[case] second_value: Option<&str>,
        #[case] first_replaces: bool,
        #[case] second_replaces: bool,
        #[case] expected_conflict: bool,
    ) {
        let data = gen_batch()
            .col("i", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(2), BatchCount::from(1));
        let mut first = Dataset::write(data, "memory://", None).await.unwrap();
        let initial_metadata = [("untouched", "preserved"), ("key_b", "old_value")];
        first
            .update_field_metadata()
            .update("i", initial_metadata)
            .unwrap()
            .await
            .unwrap();
        let mut second = first.clone();
        let read_version = first.version_id();

        let builder = first.update_field_metadata();
        let builder = if first_replaces {
            builder.replace("i", [("key_a", "value_a")])
        } else {
            builder.update("i", [("key_a", "value_a")])
        };
        builder.unwrap().await.unwrap();

        let builder = second.update_field_metadata();
        let builder = if second_replaces {
            builder.replace("i", [(second_key, second_value)])
        } else {
            builder.update("i", [(second_key, second_value)])
        };
        let result = builder.unwrap().await.map(|_| ());

        let mut expected_metadata = if first_replaces {
            HashMap::new()
        } else {
            HashMap::from(initial_metadata.map(|(key, value)| (key.to_string(), value.to_string())))
        };
        expected_metadata.insert("key_a".to_string(), "value_a".to_string());
        if expected_conflict {
            let error = result.unwrap_err();
            assert!(
                matches!(error, Error::IncompatibleTransaction { .. }),
                "{error}"
            );
        } else {
            assert!(result.is_ok(), "{result:?}");
            if let Some(value) = second_value {
                expected_metadata.insert(second_key.to_string(), value.to_string());
            } else {
                expected_metadata.remove(second_key);
            }
            assert_eq!(second.version_id(), read_version + 2);
        }

        first.checkout_latest().await.unwrap();
        assert_eq!(
            first.schema().field("i").unwrap().metadata,
            expected_metadata
        );
        assert_eq!(
            first.version_id(),
            read_version + if expected_conflict { 1 } else { 2 }
        );
    }

    #[rstest]
    #[tokio::test]
    async fn test_replace_schema_metadata_preserves_fragments() {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "i",
            DataType::UInt32,
            false,
        )]));

        let data = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(UInt32Array::from_iter_values(0..100))],
        );

        let reader = RecordBatchIterator::new(vec![data.unwrap()].into_iter().map(Ok), schema);
        let mut dataset = Dataset::write(reader, "memory://", None).await.unwrap();

        let manifest_before = dataset.manifest.clone();

        let mut new_schema_meta = HashMap::new();
        new_schema_meta.insert("new_key".to_string(), "new_value".to_string());
        #[allow(deprecated)]
        dataset
            .replace_schema_metadata(new_schema_meta.clone())
            .await
            .unwrap();

        let manifest_after = dataset.manifest.clone();

        assert_eq!(manifest_before.fragments, manifest_after.fragments);
    }

    #[rstest]
    #[tokio::test]
    async fn test_replace_fragment_metadata_preserves_fragments() {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "i",
            DataType::UInt32,
            false,
        )]));

        let data = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(UInt32Array::from_iter_values(0..100))],
        );

        let reader = RecordBatchIterator::new(vec![data.unwrap()].into_iter().map(Ok), schema);
        let mut dataset = Dataset::write(reader, "memory://", None).await.unwrap();

        let manifest_before = dataset.manifest.clone();

        let mut new_field_meta = HashMap::new();
        new_field_meta.insert("new_key".to_string(), "new_value".to_string());
        dataset
            .replace_field_metadata(vec![(FieldId::from(0), new_field_meta.clone())])
            .await
            .unwrap();

        let manifest_after = dataset.manifest.clone();

        assert_eq!(manifest_before.fragments, manifest_after.fragments);
    }

    async fn test_dataset_nested() -> Dataset {
        let schema = Arc::new(ArrowSchema::new_with_metadata(
            vec![
                ArrowField::new("id", DataType::Int32, false),
                ArrowField::new("name", DataType::Utf8, true),
                ArrowField::new(
                    "nested",
                    DataType::Struct(Fields::from(vec![
                        ArrowField::new("sub_field", DataType::Int32, true),
                        ArrowField::new("another_field", DataType::Float32, false),
                    ])),
                    true,
                ),
            ],
            std::collections::HashMap::new(),
        ));

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(arrow_array::StringArray::from(vec!["a", "b", "c"])),
                Arc::new(arrow_array::StructArray::from(vec![
                    (
                        Arc::new(ArrowField::new("sub_field", DataType::Int32, true)),
                        Arc::new(Int32Array::from(vec![Some(1), None, Some(3)])) as ArrayRef,
                    ),
                    (
                        Arc::new(ArrowField::new("another_field", DataType::Float32, false)),
                        Arc::new(arrow_array::Float32Array::from(vec![1.0, 2.0, 3.0])) as ArrayRef,
                    ),
                ])),
            ],
        )
        .unwrap();

        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
            "memory://test",
            None,
        )
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn test_update_field_metadata_by_path() {
        let mut dataset = test_dataset_nested().await;

        // Test updating metadata by field path
        dataset
            .update_field_metadata()
            .update("name", [("key1", "value1"), ("key2", "value2")])
            .unwrap()
            .await
            .unwrap();

        // Verify metadata was updated
        let field = dataset.schema().field("name").unwrap();
        assert_eq!(field.metadata.get("key1"), Some(&"value1".to_string()));
        assert_eq!(field.metadata.get("key2"), Some(&"value2".to_string()));

        // Test updating nested field by path
        dataset
            .update_field_metadata()
            .update("nested.sub_field", [("nested_key", "nested_value")])
            .unwrap()
            .await
            .unwrap();

        let nested_field = dataset.schema().field("nested.sub_field").unwrap();
        assert_eq!(
            nested_field.metadata.get("nested_key"),
            Some(&"nested_value".to_string())
        );
    }

    /// Chained calls for one field, by path or by id, apply in order.
    #[rstest]
    #[case::update_then_update(false, false, &[("k0", "base"), ("k1", "a"), ("k2", "b")])]
    #[case::replace_then_update(true, false, &[("k1", "a"), ("k2", "b")])]
    #[case::update_then_replace(false, true, &[("k2", "b")])]
    #[case::replace_then_replace(true, true, &[("k2", "b")])]
    #[tokio::test]
    async fn test_update_field_metadata_chained_on_one_field(
        #[case] first_replaces: bool,
        #[case] second_replaces: bool,
        #[case] expected: &[(&str, &str)],
    ) {
        let mut dataset = test_dataset_nested().await;
        dataset
            .update_field_metadata()
            .update("name", [("k0", "base"), ("gone", "x")])
            .unwrap()
            .await
            .unwrap();
        let name_id = dataset.schema().field("name").unwrap().id;

        let first = [("k1", Some("a")), ("gone", None)];
        let second = [("k2", Some("b")), ("k1", None), ("k1", Some("a"))];
        let builder = dataset.update_field_metadata();
        let builder = if first_replaces {
            builder.replace("name", first)
        } else {
            builder.update("name", first)
        }
        .unwrap();
        let builder = if second_replaces {
            builder.replace(name_id, [("k2", "b")])
        } else {
            builder.update(name_id, second)
        }
        .unwrap();
        builder.await.unwrap();

        let metadata = &dataset.schema().field("name").unwrap().metadata;
        let expected: HashMap<String, String> = expected
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        assert_eq!(metadata, &expected);
    }

    /// A deletion chained after a replace() removes the key it replaced in.
    #[tokio::test]
    async fn test_update_field_metadata_deletes_after_a_replace() {
        let mut dataset = test_dataset_nested().await;
        dataset
            .update_field_metadata()
            .replace("name", [("k1", "a"), ("k2", "b")])
            .unwrap()
            .update("name", [("k1", None::<&str>)])
            .unwrap()
            .await
            .unwrap();
        let metadata = &dataset.schema().field("name").unwrap().metadata;
        assert_eq!(
            metadata,
            &HashMap::from([("k2".to_string(), "b".to_string())])
        );
    }

    #[tokio::test]
    async fn test_update_field_metadata_by_id() {
        let mut dataset = test_dataset_nested().await;

        // Get field IDs first
        let id_field_id = dataset.schema().field("id").unwrap().id;
        let name_field_id = dataset.schema().field("name").unwrap().id;

        // Test updating metadata by field ID
        dataset
            .update_field_metadata()
            .update(id_field_id, [("id_key", "id_value")])
            .unwrap()
            .await
            .unwrap();

        let field = dataset.schema().field_by_id(id_field_id).unwrap();
        assert_eq!(field.metadata.get("id_key"), Some(&"id_value".to_string()));

        // Update another field by ID
        dataset
            .update_field_metadata()
            .update(name_field_id, [("val_key", "val_value")])
            .unwrap()
            .await
            .unwrap();

        let field = dataset.schema().field_by_id(name_field_id).unwrap();
        assert_eq!(
            field.metadata.get("val_key"),
            Some(&"val_value".to_string())
        );
    }

    #[tokio::test]
    async fn test_update_field_metadata_replace() {
        let mut dataset = test_dataset_nested().await;

        // First, add some metadata using update
        dataset
            .update_field_metadata()
            .update("id", [("key1", "value1"), ("key2", "value2")])
            .unwrap()
            .await
            .unwrap();

        let field = dataset.schema().field("id").unwrap();
        assert_eq!(field.metadata.get("key1"), Some(&"value1".to_string()));
        assert_eq!(field.metadata.get("key2"), Some(&"value2".to_string()));

        // Now replace the metadata
        dataset
            .update_field_metadata()
            .replace("id", [("new_key", "new_value")])
            .unwrap()
            .await
            .unwrap();

        let field = dataset.schema().field("id").unwrap();
        // Old keys should be gone
        assert_eq!(field.metadata.get("key1"), None);
        assert_eq!(field.metadata.get("key2"), None);
        // New key should be present
        assert_eq!(
            field.metadata.get("new_key"),
            Some(&"new_value".to_string())
        );

        // Test clearing metadata completely by replacing with empty array
        dataset
            .update_field_metadata()
            .replace("id", [] as [(&str, &str); 0])
            .unwrap()
            .await
            .unwrap();

        let field = dataset.schema().field("id").unwrap();
        assert!(field.metadata.is_empty());
    }

    #[tokio::test]
    async fn test_update_field_metadata_invalid_path() {
        let mut dataset = test_dataset_nested().await;

        // Test updating non-existent field by path
        let result = dataset
            .update_field_metadata()
            .update("non_existent_field", [("key", "value")]);

        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(matches!(err, Error::FieldNotFound { .. }));
        assert!(
            err.to_string()
                .contains("Field 'non_existent_field' not found"),
            "Expected error message to contain field name, got: {}",
            err
        );
    }

    #[tokio::test]
    async fn test_update_field_metadata_syncs_unenforced_primary_key_position() {
        // Installing the unenforced primary key via field metadata must keep
        // the cached `unenforced_primary_key_position` in sync with the
        // metadata HashMap, otherwise the next commit drops the marker because
        // the protobuf is encoded from the cached option.
        use lance_core::datatypes::LANCE_UNENFORCED_PRIMARY_KEY_POSITION;

        let tmp_dir = lance_core::utils::tempfile::TempStrDir::default();
        let uri = tmp_dir.as_str();
        let mut dataset = dataset_with_non_nullable_columns(uri, &["a"]).await;
        assert!(dataset.schema().unenforced_primary_key().is_empty());

        dataset
            .update_field_metadata()
            .update("a", [(LANCE_UNENFORCED_PRIMARY_KEY_POSITION, "1")])
            .unwrap()
            .await
            .unwrap();
        let a_field = dataset.schema().field("a").unwrap();
        assert_eq!(a_field.unenforced_primary_key_position, Some(1));

        // The marker is encoded from the cached option, so it must round-trip
        // through reopen.
        let reopened = Dataset::open(uri).await.unwrap();
        let pk = reopened.schema().unenforced_primary_key();
        assert_eq!(pk.len(), 1);
        assert_eq!(pk[0].name, "a");
    }

    #[tokio::test]
    async fn test_update_field_metadata_unenforced_primary_key_legacy_flag() {
        // The legacy boolean-flag form installs the primary key and syncs the
        // cached option; all accepted truthy spellings are recognized.
        use lance_core::datatypes::LANCE_UNENFORCED_PRIMARY_KEY;

        for truthy in ["true", "1", "yes", "TRUE", "Yes"] {
            let mut dataset = dataset_with_non_nullable_columns("memory://", &["a"]).await;
            dataset
                .update_field_metadata()
                .replace("a", [(LANCE_UNENFORCED_PRIMARY_KEY, truthy)])
                .unwrap()
                .await
                .unwrap();
            let a_field = dataset.schema().field("a").unwrap();
            assert_eq!(
                a_field.unenforced_primary_key_position,
                Some(0),
                "value {:?} should be treated as a PK marker",
                truthy
            );
        }
    }

    #[tokio::test]
    async fn test_update_field_metadata_unenforced_primary_key_non_numeric_position() {
        // A non-numeric position value falls back to the boolean-flag path
        // rather than panicking on parse.
        use lance_core::datatypes::{
            LANCE_UNENFORCED_PRIMARY_KEY, LANCE_UNENFORCED_PRIMARY_KEY_POSITION,
        };

        let mut dataset = dataset_with_non_nullable_columns("memory://", &["a"]).await;
        dataset
            .update_field_metadata()
            .replace(
                "a",
                [
                    (LANCE_UNENFORCED_PRIMARY_KEY_POSITION, "not-a-number"),
                    (LANCE_UNENFORCED_PRIMARY_KEY, "true"),
                ],
            )
            .unwrap()
            .await
            .unwrap();
        let a_field = dataset.schema().field("a").unwrap();
        assert_eq!(a_field.unenforced_primary_key_position, Some(0));
    }

    #[tokio::test]
    async fn test_unenforced_primary_key_is_immutable() {
        // Once set, the unenforced primary key cannot be changed, re-set, or
        // removed: any commit that writes its reserved metadata keys, or that
        // alters the set of primary key columns, is rejected.
        use lance_core::datatypes::LANCE_UNENFORCED_PRIMARY_KEY_POSITION;

        let mut dataset = dataset_with_non_nullable_columns("memory://", &["a", "b"]).await;

        // The first install of the primary key is allowed.
        dataset
            .update_field_metadata()
            .update("a", [(LANCE_UNENFORCED_PRIMARY_KEY_POSITION, "1")])
            .unwrap()
            .await
            .unwrap();
        assert_eq!(dataset.schema().unenforced_primary_key().len(), 1);

        // Re-applying the primary key, even to the identical column, is
        // rejected: the reserved key cannot be written once a key is set.
        let err = dataset
            .update_field_metadata()
            .update("a", [(LANCE_UNENFORCED_PRIMARY_KEY_POSITION, "1")])
            .unwrap()
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "got {:?}", err);

        // Adding a second primary key column is rejected.
        let err = dataset
            .update_field_metadata()
            .update("b", [(LANCE_UNENFORCED_PRIMARY_KEY_POSITION, "2")])
            .unwrap()
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "got {:?}", err);

        // Removing the primary key is rejected.
        let err = dataset
            .update_field_metadata()
            .replace("a", [] as [UpdateMapEntry; 0])
            .unwrap()
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "got {:?}", err);

        // The primary key is unchanged after the rejected commits.
        let pk = dataset.schema().unenforced_primary_key();
        assert_eq!(pk.len(), 1);
        assert_eq!(pk[0].name, "a");
    }

    /// Installing the key by field metadata skips the Arrow-schema conversion
    /// that validates one, so a nullable target must be rejected here.
    #[tokio::test]
    async fn test_unenforced_primary_key_rejects_a_nullable_column() {
        use lance_core::datatypes::LANCE_UNENFORCED_PRIMARY_KEY_POSITION;

        // `gen_batch` columns are nullable.
        let data = gen_batch()
            .col("a", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(10), BatchCount::from(1));
        let mut dataset = Dataset::write(data, "memory://", None).await.unwrap();

        let err = dataset
            .update_field_metadata()
            .update("a", [(LANCE_UNENFORCED_PRIMARY_KEY_POSITION, "1")])
            .unwrap()
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("must not be nullable"),
            "got {err:?}"
        );
        assert!(dataset.schema().unenforced_primary_key().is_empty());
    }

    #[tokio::test]
    async fn test_unenforced_primary_key_rejects_invalid_marker() {
        // Writing a reserved primary key metadata key with a value that is not
        // a valid marker (e.g. a non-truthy flag) is rejected rather than
        // silently ignored.
        use lance_core::datatypes::LANCE_UNENFORCED_PRIMARY_KEY;

        let mut dataset = dataset_with_non_nullable_columns("memory://", &["a"]).await;

        for invalid in ["no", "false", "0", "anything-else"] {
            let err = dataset
                .update_field_metadata()
                .replace("a", [(LANCE_UNENFORCED_PRIMARY_KEY, invalid)])
                .unwrap()
                .await
                .unwrap_err();
            assert!(
                matches!(err, Error::InvalidInput { .. }),
                "value {:?}: got {:?}",
                invalid,
                err
            );
            assert!(dataset.schema().unenforced_primary_key().is_empty());
        }
    }

    #[tokio::test]
    async fn test_update_field_metadata_invalid_id() {
        let mut dataset = test_dataset_nested().await;

        // Test updating with invalid field ID
        // Use an ID that's definitely invalid
        let invalid_id = 99999;

        // Create a builder and try to execute - this should eventually fail somewhere
        let result = async {
            dataset
                .update_field_metadata()
                .update(invalid_id, [("key", "value")])?
                .await
        }
        .await;

        assert!(matches!(result, Err(Error::InvalidInput { .. })));
    }

    #[tokio::test]
    async fn test_update_field_metadata_syncs_unenforced_clustering_key_position() {
        // Installing the unenforced clustering key via field metadata must keep
        // the cached `unenforced_clustering_key_position` in sync with the
        // metadata HashMap, otherwise the next commit drops the marker because
        // the protobuf is encoded from the cached option.
        use lance_core::datatypes::LANCE_UNENFORCED_CLUSTERING_KEY_POSITION;

        let tmp_dir = lance_core::utils::tempfile::TempStrDir::default();
        let uri = tmp_dir.as_str();
        let mut dataset = dataset_with_non_nullable_columns(uri, &["a"]).await;
        assert!(dataset.schema().unenforced_clustering_key().is_empty());

        dataset
            .update_field_metadata()
            .update("a", [(LANCE_UNENFORCED_CLUSTERING_KEY_POSITION, "1")])
            .unwrap()
            .await
            .unwrap();
        let a_field = dataset.schema().field("a").unwrap();
        assert_eq!(a_field.unenforced_clustering_key_position, Some(1));

        // The marker is encoded from the cached option, so it must round-trip
        // through reopen.
        let reopened = Dataset::open(uri).await.unwrap();
        let ck = reopened.schema().unenforced_clustering_key();
        assert_eq!(ck.len(), 1);
        assert_eq!(ck[0].name, "a");
    }

    #[tokio::test]
    async fn test_update_field_metadata_unenforced_clustering_key_compound() {
        // A compound clustering key installs all of its columns, ordered by
        // position, and round-trips through reopen.
        use lance_core::datatypes::LANCE_UNENFORCED_CLUSTERING_KEY_POSITION;

        let tmp_dir = lance_core::utils::tempfile::TempStrDir::default();
        let uri = tmp_dir.as_str();
        let data = gen_batch()
            .col("a", array::step::<Int32Type>())
            .col("b", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(10), BatchCount::from(1));
        let mut dataset = Dataset::write(data, uri, None).await.unwrap();

        dataset
            .update_field_metadata()
            .update("b", [(LANCE_UNENFORCED_CLUSTERING_KEY_POSITION, "1")])
            .unwrap()
            .update("a", [(LANCE_UNENFORCED_CLUSTERING_KEY_POSITION, "2")])
            .unwrap()
            .await
            .unwrap();

        let reopened = Dataset::open(uri).await.unwrap();
        let ck = reopened.schema().unenforced_clustering_key();
        assert_eq!(ck.len(), 2);
        assert_eq!(ck[0].name, "b");
        assert_eq!(ck[1].name, "a");
    }

    #[tokio::test]
    async fn test_unenforced_clustering_key_is_immutable() {
        // Once set, the unenforced clustering key cannot be changed, re-set, or
        // removed: any commit that writes its reserved metadata key, or that
        // alters the set of clustering key columns, is rejected.
        use lance_core::datatypes::LANCE_UNENFORCED_CLUSTERING_KEY_POSITION;

        let data = gen_batch()
            .col("a", array::step::<Int32Type>())
            .col("b", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(10), BatchCount::from(1));
        let mut dataset = Dataset::write(data, "memory://", None).await.unwrap();

        // The first install of the clustering key is allowed.
        dataset
            .update_field_metadata()
            .update("a", [(LANCE_UNENFORCED_CLUSTERING_KEY_POSITION, "1")])
            .unwrap()
            .await
            .unwrap();
        assert_eq!(dataset.schema().unenforced_clustering_key().len(), 1);

        // Re-applying the clustering key, even to the identical column, is
        // rejected: the reserved key cannot be written once a key is set.
        let err = dataset
            .update_field_metadata()
            .update("a", [(LANCE_UNENFORCED_CLUSTERING_KEY_POSITION, "1")])
            .unwrap()
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "got {:?}", err);

        // Adding a second clustering key column is rejected.
        let err = dataset
            .update_field_metadata()
            .update("b", [(LANCE_UNENFORCED_CLUSTERING_KEY_POSITION, "2")])
            .unwrap()
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "got {:?}", err);

        // Removing the clustering key is rejected.
        let err = dataset
            .update_field_metadata()
            .replace("a", [] as [UpdateMapEntry; 0])
            .unwrap()
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "got {:?}", err);

        // The clustering key is unchanged after the rejected commits.
        let ck = dataset.schema().unenforced_clustering_key();
        assert_eq!(ck.len(), 1);
        assert_eq!(ck[0].name, "a");
    }

    #[tokio::test]
    async fn test_unenforced_clustering_key_rejects_invalid_marker() {
        // Writing the reserved clustering key metadata key with a value that is
        // not a valid position is rejected rather than silently ignored.
        use lance_core::datatypes::LANCE_UNENFORCED_CLUSTERING_KEY_POSITION;

        let mut dataset = dataset_with_non_nullable_columns("memory://", &["a"]).await;

        for invalid in ["not-a-number", "", "1.5"] {
            let err = dataset
                .update_field_metadata()
                .replace("a", [(LANCE_UNENFORCED_CLUSTERING_KEY_POSITION, invalid)])
                .unwrap()
                .await
                .unwrap_err();
            assert!(
                matches!(err, Error::InvalidInput { .. }),
                "value {:?}: got {:?}",
                invalid,
                err
            );
            assert!(dataset.schema().unenforced_clustering_key().is_empty());
        }
    }

    /// A table that already carries a nullable primary key must stay writable,
    /// including through the delete that repairs it.
    ///
    /// Released versions could install a key on a nullable column through this
    /// metadata path, so such tables exist. Validating every manifest write
    /// would make them read-only on upgrade and leave a full overwrite as the
    /// only repair.
    #[tokio::test]
    async fn nullable_primary_key_stays_repairable() {
        let test_dir = lance_core::utils::tempfile::TempStrDir::default();
        let uri: &str = &test_dir;

        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            true,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![Some(1), None]))],
        )
        .unwrap();
        let mut dataset = Dataset::write(RecordBatchIterator::new([Ok(batch)], schema), uri, None)
            .await
            .unwrap();

        // Forge the state a released version could persist: a key on a
        // nullable column, without passing the checks that now prevent it.
        {
            let manifest = Arc::make_mut(&mut dataset.manifest);
            let field = manifest
                .schema
                .fields
                .iter_mut()
                .find(|f| f.name == "id")
                .unwrap();
            field.unenforced_primary_key_position = Some(1);
        }

        // Unrelated writes must still go through.
        dataset
            .update_config([("unrelated".to_string(), "value".to_string())])
            .await
            .expect("an unrelated write must not be blocked by a pre-existing bad key");

        // And so must the delete that removes the offending rows -- without it
        // there is no way to tighten the column afterwards.
        dataset
            .delete("id IS NULL")
            .await
            .expect("the repairing delete must not be blocked");
        assert_eq!(dataset.count_rows(None).await.unwrap(), 1);
    }

    /// A dataset of `num_rows` rows across fragments of two. `s` is a struct,
    /// `l` a list, `n` a struct nesting a struct, and `bin` a binary column;
    /// `packed` and `blob` choose whether `s` and `bin` are written with the
    /// encoding that field metadata selects.
    async fn dataset_with_encoded_columns(
        version: LanceFileVersion,
        packed: bool,
        blob: bool,
        num_rows: usize,
    ) -> Dataset {
        let struct_fields = Fields::from(vec![
            ArrowField::new("a", DataType::Int32, true),
            ArrowField::new("b", DataType::Int32, true),
        ]);
        let mut s = ArrowField::new("s", DataType::Struct(struct_fields.clone()), true);
        if packed {
            s = s.with_metadata(HashMap::from([("packed".to_string(), "true".to_string())]));
        }
        let inner_fields = Fields::from(vec![ArrowField::new("x", DataType::Int32, true)]);
        let inner = ArrowField::new("inner", DataType::Struct(inner_fields.clone()), true);
        let mut bin = ArrowField::new("bin", DataType::LargeBinary, true);
        if blob {
            bin = bin.with_metadata(HashMap::from([(
                lance_arrow::BLOB_META_KEY.to_string(),
                "true".to_string(),
            )]));
        }
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            s,
            ArrowField::new_list("l", ArrowField::new_list_field(DataType::Int32, true), true),
            ArrowField::new("n", DataType::Struct(vec![inner.clone()].into()), true),
            bin,
        ]));
        let ids = (0..num_rows as i32).collect::<Vec<_>>();
        let inner_array = arrow_array::StructArray::new(
            inner_fields,
            vec![Arc::new(Int32Array::from(ids.clone())) as ArrayRef],
            None,
        );
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids.clone())),
                Arc::new(arrow_array::StructArray::new(
                    struct_fields,
                    vec![
                        Arc::new(Int32Array::from(ids.clone())) as ArrayRef,
                        Arc::new(Int32Array::from_iter_values(ids.iter().map(|i| i * 10))),
                    ],
                    None,
                )),
                Arc::new(
                    arrow_array::ListArray::from_iter_primitive::<Int32Type, _, _>(
                        ids.iter().map(|i| Some(vec![Some(*i), Some(i + 1)])),
                    ),
                ),
                Arc::new(arrow_array::StructArray::new(
                    vec![inner].into(),
                    vec![Arc::new(inner_array) as ArrayRef],
                    None,
                )),
                Arc::new(arrow_array::LargeBinaryArray::from_iter_values(
                    ids.iter().map(|i| format!("payload-{i}").into_bytes()),
                )),
            ],
        )
        .unwrap();
        let params = WriteParams {
            data_storage_version: Some(version),
            max_rows_per_file: 2,
            ..Default::default()
        };
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            "memory://",
            Some(params),
        )
        .await
        .unwrap()
    }

    /// The values of every column but `bin`, and the `bin` payloads, read the
    /// way a user reads them.
    async fn read_encoded_columns(dataset: &Dataset) -> (Vec<ArrayRef>, Vec<Vec<u8>>) {
        let batch = dataset
            .scan()
            .project(&["id", "s", "l", "n"])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let num_rows = batch.num_rows() as u64;
        let payloads = if dataset.schema().field("bin").unwrap().is_blob() {
            let blobs = Arc::new(dataset.clone())
                .take_blobs_by_indices(&(0..num_rows).collect::<Vec<_>>(), "bin")
                .await
                .unwrap();
            let mut payloads = Vec::with_capacity(blobs.len());
            for blob in blobs {
                payloads.push(blob.unwrap().read().await.unwrap().to_vec());
            }
            payloads
        } else {
            let bins = dataset
                .scan()
                .project(&["bin"])
                .unwrap()
                .try_into_batch()
                .await
                .unwrap();
            let bin = bins["bin"].as_binary::<i64>();
            bin.iter().map(|v| v.unwrap().to_vec()).collect()
        };
        (batch.columns().to_vec(), payloads)
    }

    /// A field metadata update must not change how a field's data decodes:
    /// data files keep the layout they were written with, so such an update
    /// makes reads of the column fail or silently return it as nulls. Which
    /// values count as a change is covered by the unit tests of the check.
    #[rstest]
    #[case::mark_struct_packed(false, false, "s", Some(("packed", "true")))]
    #[case::mark_list_packed(false, false, "l", Some(("packed", "true")))]
    #[case::replace_drops_packed(true, false, "s", None)]
    #[case::mark_binary_blob(false, false, "bin", Some((lance_arrow::BLOB_META_KEY, "true")))]
    #[tokio::test]
    async fn test_update_field_metadata_rejects_decoding_change(
        #[values(LanceFileVersion::V2_0, LanceFileVersion::V2_1, LanceFileVersion::V2_2)]
        version: LanceFileVersion,
        #[case] packed: bool,
        #[case] blob: bool,
        #[case] column: &str,
        #[case] update: Option<(&str, &str)>,
    ) {
        let mut dataset = dataset_with_encoded_columns(version, packed, blob, 5).await;
        let expected = read_encoded_columns(&dataset).await;
        let version_before = dataset.version_id();

        let builder = dataset.update_field_metadata();
        let builder = match update {
            Some(entry) => builder.update(column, [entry]),
            None => builder.replace(column, [("description", "a column")]),
        }
        .unwrap();
        let err = builder.await.unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        let message = err.to_string();
        assert!(message.contains(&format!("field '{column}'")), "{message}");
        assert!(message.contains("read back wrong"), "{message}");

        assert_eq!(dataset.version_id(), version_before);
        assert_eq!(dataset.latest_version_id().await.unwrap(), version_before);
        assert_eq!(read_encoded_columns(&dataset).await, expected);
    }

    /// The change is refused before any data is written too: a concurrent
    /// writer that read the old schema can still commit a file in the old
    /// layout, so whether data exists when the update lands proves nothing.
    #[tokio::test]
    async fn test_update_field_metadata_rejects_decoding_change_without_data() {
        let mut dataset =
            dataset_with_encoded_columns(LanceFileVersion::V2_1, false, false, 0).await;
        assert_eq!(dataset.count_rows(None).await.unwrap(), 0);

        let err = dataset
            .update_field_metadata()
            .update("n.inner", [("packed", "true")])
            .unwrap()
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(err.to_string().contains("field 'n.inner'"), "{err}");
    }

    /// Updates that leave a field's decoding keys alone still apply to packed
    /// and blob columns: other keys, and a replace that restates them.
    #[rstest]
    #[tokio::test]
    async fn test_update_field_metadata_keeps_decoding_when_allowed(
        #[values(LanceFileVersion::V2_0, LanceFileVersion::V2_1, LanceFileVersion::V2_2)]
        version: LanceFileVersion,
    ) {
        let mut dataset = dataset_with_encoded_columns(version, true, true, 5).await;
        let expected = read_encoded_columns(&dataset).await;
        dataset
            .update_field_metadata()
            .update("s", [("description", "a struct")])
            .unwrap()
            .update("bin", [("description", "a blob")])
            .unwrap()
            .await
            .unwrap();
        dataset
            .update_field_metadata()
            .replace("s", [("packed", "true"), ("description", "replaced")])
            .unwrap()
            .await
            .unwrap();
        assert!(dataset.schema().field("s").unwrap().is_packed_struct());
        assert!(dataset.schema().field("bin").unwrap().is_blob());
        assert_eq!(read_encoded_columns(&dataset).await, expected);
    }

    /// Replacing a Blob v2 column's metadata cannot drop its extension name.
    #[tokio::test]
    async fn test_update_field_metadata_rejects_dropping_blob_v2() {
        let schema = Arc::new(ArrowSchema::new(vec![blob_field("blob", true)]));
        let mut blobs = BlobArrayBuilder::new(2);
        blobs.push_bytes(b"first").unwrap();
        blobs.push_bytes(b"second").unwrap();
        let batch = RecordBatch::try_new(schema.clone(), vec![blobs.finish().unwrap()]).unwrap();
        let params = WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        };
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            "memory://",
            Some(params),
        )
        .await
        .unwrap();
        let version_before = dataset.version_id();

        let err = dataset
            .update_field_metadata()
            .replace("blob", [("description", "a blob")])
            .unwrap()
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(
            err.to_string().contains(lance_arrow::ARROW_EXT_NAME_KEY),
            "{err}"
        );
        assert_eq!(dataset.latest_version_id().await.unwrap(), version_before);
        assert!(dataset.schema().field("blob").unwrap().is_blob_v2());
    }

    /// `rows` of an `id` column and a struct `s`, `s` carrying `metadata`.
    fn struct_batch(metadata: &[(&str, &str)], rows: std::ops::Range<i32>) -> RecordBatch {
        let s_fields = Fields::from(vec![
            ArrowField::new("a", DataType::Int32, true),
            ArrowField::new("b", DataType::Int32, true),
        ]);
        let s = ArrowField::new("s", DataType::Struct(s_fields.clone()), true).with_metadata(
            metadata
                .iter()
                .map(|(key, value)| (key.to_string(), value.to_string()))
                .collect::<std::collections::HashMap<_, _>>(),
        );
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            s,
        ]));
        let ids = rows.collect::<Vec<_>>();
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(ids.clone())),
                Arc::new(arrow_array::StructArray::new(
                    s_fields,
                    vec![
                        Arc::new(Int32Array::from(ids.clone())) as ArrayRef,
                        Arc::new(Int32Array::from_iter_values(ids.iter().map(|i| i * 10))),
                    ],
                    None,
                )),
            ],
        )
        .unwrap()
    }

    /// Edits that keep a packed struct's packed key keep how appends lay it
    /// out, so rows appended after them read back with the rows written before
    /// them, from a reopened dataset. Changes to the raw encoding metadata
    /// are still refused, even when the parsed configuration is equivalent.
    #[rstest]
    #[tokio::test]
    async fn test_packed_struct_edits_keep_appends_readable(
        #[values(LanceFileVersion::V2_0, LanceFileVersion::V2_1, LanceFileVersion::V2_2)]
        version: LanceFileVersion,
        #[values("packed", "lance-encoding:packed")] key: &str,
    ) {
        let tmp_dir = lance_core::utils::tempfile::TempStrDir::default();
        let uri = tmp_dir.as_str();
        let first = struct_batch(&[(key, "true")], 0..4);
        let schema = first.schema();
        let params = WriteParams {
            data_storage_version: Some(version),
            max_rows_per_file: 2,
            ..Default::default()
        };
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(first)], schema),
            uri,
            Some(params),
        )
        .await
        .unwrap();

        dataset
            .update_field_metadata()
            .update("s", [("description", "a packed struct")])
            .unwrap()
            .await
            .unwrap();
        dataset
            .update_field_metadata()
            .replace("s", [(key, "true")])
            .unwrap()
            .await
            .unwrap();
        let version_after_edits = dataset.version_id();
        let other_key = if key == "packed" {
            "lance-encoding:packed"
        } else {
            "packed"
        };
        for refused in [(other_key, "true"), ("packed", "false")] {
            let err = dataset
                .update_field_metadata()
                .update("s", [refused])
                .unwrap()
                .await
                .unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
            assert!(err.to_string().contains("field 's'"), "{err}");
        }
        assert_eq!(
            dataset.latest_version_id().await.unwrap(),
            version_after_edits
        );

        let second = struct_batch(&[(key, "true")], 4..8);
        let schema = second.schema();
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(second)], schema),
            uri,
            Some(WriteParams {
                mode: crate::dataset::WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let dataset = DatasetBuilder::from_uri(uri).load().await.unwrap();
        assert!(dataset.schema().field("s").unwrap().is_packed_struct());
        let batch = dataset
            .scan()
            .project(&["s"])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let expected = struct_batch(&[], 0..8);
        assert_eq!(batch["s"].as_ref(), expected["s"].as_ref());
    }

    #[rstest]
    #[case::unpacked(&[], false)]
    #[case::legacy_one(&[("packed", "1")], true)]
    #[case::legacy_yes(&[("packed", "yes")], true)]
    #[case::namespaced_one(&[("lance-encoding:packed", "1")], true)]
    #[case::namespaced_yes(&[("lance-encoding:packed", "YES")], true)]
    #[case::legacy_false(&[("packed", "false")], false)]
    #[case::namespaced_false(&[("lance-encoding:packed", "false")], false)]
    #[case::namespaced_unknown(&[("lance-encoding:packed", "unknown")], false)]
    #[case::legacy_truthy(&[("packed", "yes"), ("lance-encoding:packed", "false")], true)]
    #[case::namespaced_truthy(&[("packed", "false"), ("lance-encoding:packed", "true")], true)]
    #[case::both_false(&[("packed", "false"), ("lance-encoding:packed", "false")], false)]
    #[tokio::test]
    async fn test_struct_encoding_metadata_round_trip(
        #[case] metadata: &[(&str, &str)],
        #[case] is_packed: bool,
        #[values(
            LanceFileVersion::V2_0,
            LanceFileVersion::V2_1,
            LanceFileVersion::V2_2,
            LanceFileVersion::V2_3
        )]
        version: LanceFileVersion,
    ) {
        let tmp_dir = lance_core::utils::tempfile::TempStrDir::default();
        let uri = tmp_dir.as_str();
        let input = struct_batch(metadata, 0..4);
        let schema = input.schema();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(input.clone())], schema),
            uri,
            Some(WriteParams {
                data_storage_version: Some(version),
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);
        let dataset = DatasetBuilder::from_uri(uri).load().await.unwrap();
        assert_eq!(
            dataset.schema().field("s").unwrap().is_packed_struct(),
            is_packed
        );
        let actual = dataset.scan().try_into_batch().await.unwrap();
        assert_eq!(actual["id"].as_ref(), input["id"].as_ref());
        assert_eq!(actual["s"].as_ref(), input["s"].as_ref());

        let projection = Arc::new(dataset.schema().project(&["s.b"]).unwrap());
        let expected = input
            .project_by_schema(&ArrowSchema::from(projection.as_ref()))
            .unwrap();
        let actual = dataset
            .scan()
            .project_with_schema(&projection)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(actual, expected);

        let actual = dataset.take(&[3, 0, 1], projection).await.unwrap();
        let expected = expected.take(&UInt32Array::from(vec![3, 0, 1])).unwrap();
        assert_eq!(actual, expected);
    }

    #[tokio::test]
    async fn test_metadata_updates_with_transaction_properties() {
        let input = gen_batch()
            .col("id", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(4), BatchCount::from(1));
        let mut dataset = Dataset::write(input, "memory://metadata_txn_props", None)
            .await
            .unwrap();

        let cfg_props = HashMap::from([("reason".to_string(), "set-config".to_string())]);
        dataset
            .update_config([("k1", "v1")])
            .with_transaction_properties(cfg_props.clone())
            .await
            .unwrap();
        let txn = dataset.read_transaction().await.unwrap().unwrap();
        assert_eq!(txn.transaction_properties.as_deref(), Some(&cfg_props));

        let table_props = HashMap::from([("reason".to_string(), "replace-meta".to_string())]);
        dataset
            .update_metadata([("author", "lance")])
            .replace()
            .with_transaction_properties(table_props.clone())
            .await
            .unwrap();
        let txn = dataset.read_transaction().await.unwrap().unwrap();
        assert_eq!(txn.transaction_properties.as_deref(), Some(&table_props));

        let schema_props = HashMap::from([("reason".to_string(), "schema-meta".to_string())]);
        dataset
            .update_schema_metadata([("owner", "team")])
            .with_transaction_properties(schema_props.clone())
            .await
            .unwrap();
        let txn = dataset.read_transaction().await.unwrap().unwrap();
        assert_eq!(txn.transaction_properties.as_deref(), Some(&schema_props));

        let field_props = HashMap::from([("reason".to_string(), "field-meta".to_string())]);
        dataset
            .update_field_metadata()
            .update("id", [("desc", "row id")])
            .unwrap()
            .with_transaction_properties(field_props.clone())
            .await
            .unwrap();
        let txn = dataset.read_transaction().await.unwrap().unwrap();
        assert_eq!(txn.transaction_properties.as_deref(), Some(&field_props));

        let expected_version = dataset.version().version;
        let fenced_props = HashMap::from([("reason".to_string(), "fenced-field-meta".to_string())]);
        dataset
            .update_field_metadata()
            .update("id", [("desc", "fenced")])
            .unwrap()
            .with_expected_latest_version(expected_version)
            .with_transaction_properties(fenced_props.clone())
            .await
            .unwrap();
        let txn = dataset.read_transaction().await.unwrap().unwrap();
        assert_eq!(txn.transaction_properties.as_deref(), Some(&fenced_props));
    }
}
