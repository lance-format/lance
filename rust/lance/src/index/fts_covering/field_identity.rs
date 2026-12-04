// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{borrow::Cow, collections::HashSet};

use lance_core::cache::CacheKey;
use lance_core::datatypes::Schema;
use lance_index::scalar::{IndexStore, inverted::COVERING_SOURCE, lance_format::LanceIndexStore};
use lance_table::format::{IndexMetadata, is_detached_version};
use lance_table::transaction::{Operation, action::Action};
use lance_table_runtime::caches::ManifestTransactionKey;

use crate::{Dataset, Error, Result, dataset::index::LanceIndexStoreExt};

/// A version number alone can also refer to an independently written branch.
pub(in crate::index) async fn source_snapshot(dataset: &Dataset) -> Result<Option<String>> {
    Ok(dataset
        .read_transaction()
        .await?
        .filter(|tx| !tx.uuid.is_empty())
        .map(|tx| format!("{}/{}", dataset.manifest.version, tx.uuid)))
}

struct FieldBindingKey(String);

impl CacheKey for FieldBindingKey {
    type ValueType = bool;
    fn key(&self) -> Cow<'_, str> {
        Cow::Borrowed(&self.0)
    }
    fn type_name() -> &'static str {
        "FtsCoveringFieldBinding"
    }
}

/// Consult the source that supplied the values, even if promotion advanced dataset_version.
/// Cache the result under the held manifest's publication, independently of the payload cache.
pub(super) async fn fields_survived(
    dataset: &Dataset,
    source: &str,
    ids: &[i32],
    cache_only: bool,
) -> Result<bool> {
    let Some((version, uuid)) = source.split_once('/') else {
        return Ok(false);
    };
    let Ok(version) = version.parse::<u64>() else {
        return Ok(false);
    };
    let current = dataset.manifest.version;
    if version == 0
        || version > current
        || uuid.is_empty()
        || ids
            .iter()
            .any(|id| dataset.schema().field_by_id(*id).is_none())
    {
        return Ok(false);
    }
    let verify = || verify_lineage(dataset, version, uuid, ids);
    let state = &dataset.table_state;
    if let Some(landing) =
        ManifestTransactionKey::new(&state.object_store, dataset.manifest_location())
    {
        let key = FieldBindingKey(format!("{}/{source}/{ids:?}", landing.key()));
        if cache_only {
            return Ok(state
                .metadata_cache
                .get_with_key(&key)
                .await
                .is_some_and(|valid| *valid));
        }
        return Ok(*state
            .metadata_cache
            .get_or_insert_with_key(key, verify)
            .await?);
    }
    if cache_only {
        return Ok(false);
    }
    verify().await
}

fn same_types(schema: &Schema, current: &Schema, ids: &[i32]) -> bool {
    ids.iter().all(|id| {
        schema
            .field_by_id(*id)
            .zip(current.field_by_id(*id))
            .is_some_and(|(a, b)| a.parent_id == b.parent_id && a.logical_type == b.logical_type)
    })
}

async fn verify_lineage(dataset: &Dataset, source: u64, uuid: &str, ids: &[i32]) -> Result<bool> {
    let mut cursor = dataset.manifest.version;
    let Some(mut transaction) = dataset.read_transaction().await? else {
        return Ok(false);
    };
    if cursor == source {
        return Ok(transaction.uuid == uuid);
    }
    if is_detached_version(cursor) || is_detached_version(source) {
        return Ok(false);
    }
    let built = match dataset.checkout_version(source).await {
        Ok(snapshot) => snapshot,
        Err(e) if e.is_not_found() || matches!(e, Error::DatasetNotFound { .. }) => {
            return Ok(false);
        }
        Err(e) => return Err(e),
    };
    if !same_types(built.schema(), dataset.schema(), ids)
        || !built
            .read_transaction()
            .await?
            .is_some_and(|tx| tx.uuid == uuid)
    {
        return Ok(false);
    }
    if built.manifest.uses_non_reusable_field_ids()
        && dataset.manifest.uses_non_reusable_field_ids()
    {
        return Ok(true);
    }
    loop {
        cursor = match &transaction.operation {
            // Restore inherits the target's schema, skipping the discarded history.
            Operation::Restore { version } if *version < cursor => *version,
            Operation::Merge { schema, .. } | Operation::Project { schema, .. }
                if same_types(schema, dataset.schema(), ids) =>
            {
                cursor - 1
            }
            Operation::CompositeOperation(op)
                if op.iter_actions().all(|action| match action {
                    Action::ResetTable(_) => false,
                    Action::DropField(drop) => {
                        drop.field.committed().is_none_or(|id| !ids.contains(&id))
                    }
                    _ => true,
                }) =>
            {
                cursor - 1
            }
            Operation::Append { .. }
            | Operation::Delete { .. }
            | Operation::CreateIndex { .. }
            | Operation::Rewrite { .. }
            | Operation::DataReplacement { .. }
            | Operation::DataOverlay { .. }
            | Operation::ReserveFragments { .. }
            | Operation::Update { .. }
            | Operation::UpdateConfig { .. }
            | Operation::UpdateMemWalState { .. }
            | Operation::UpdateBases { .. } => cursor - 1,
            // Overwrite replaces every field, even with an identical legacy schema.
            _ => return Ok(false),
        };
        if cursor <= source {
            return Ok(cursor == source);
        }
        transaction = match dataset.read_transaction_by_version(cursor).await {
            Ok(Some(tx)) => tx,
            Ok(None) => return Ok(false),
            Err(e) if e.is_not_found() || matches!(e, Error::DatasetNotFound { .. }) => {
                return Ok(false);
            }
            Err(e) => return Err(e),
        };
    }
}

pub(in crate::index) async fn validate_staged_fields(
    dataset: &Dataset,
    segment: &IndexMetadata,
) -> Result<()> {
    if super::stored_fields(segment).is_none() {
        return Ok(());
    }
    let unverified = || {
        Error::invalid_input(format!(
            "Cannot establish field identity for staged FTS segment {} at version {}; rebuild the segment",
            segment.uuid, dataset.manifest.version
        ))
    };
    let ids = segment.dependency_fields();
    if let Some(source) = segment.metadata.get(COVERING_SOURCE) {
        if fields_survived(dataset, source, &ids, false).await? {
            return Ok(());
        }
        return Err(unverified());
    }

    // A third-party descriptor can advance dataset_version during promotion or omit
    // the build hint. Check the keyed field at its declared build version and each
    // distinct snapshot that actually supplied a document file.
    let built = dataset.checkout_version(segment.dataset_version).await?;
    let mut sources = HashSet::from([source_snapshot(&built).await?.ok_or_else(unverified)?]);
    let store = LanceIndexStore::from_dataset_for_existing(dataset, segment).await?;
    for file in store.list_files_with_sizes().await? {
        if file.path.ends_with("_docs.lance") {
            let docs = store.open_index_file(&file.path).await?;
            if docs.schema().metadata.contains_key("covering_field_ids") {
                sources.insert(
                    docs.schema()
                        .metadata
                        .get(COVERING_SOURCE)
                        .ok_or_else(unverified)?
                        .clone(),
                );
            }
        }
    }
    for source in sources {
        if !fields_survived(dataset, &source, &ids, false).await? {
            return Err(unverified());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate::dataset::{WriteMode, WriteParams};
    use arrow_array::{RecordBatchIterator, record_batch};

    #[tokio::test]
    async fn activating_non_reusable_ids_after_a_legacy_overwrite_does_not_bind_old_values()
    -> Result<()> {
        let batch = record_batch!(("id", Int32, [42]))?;
        let rows = || RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
        let original = Dataset::write(rows(), "memory://", None).await?;
        let id = original.schema().field("id").unwrap().id;
        let old_source = source_snapshot(&original).await?.unwrap();
        let mut replacement = Dataset::write(
            rows(),
            Arc::new(original),
            Some(WriteParams {
                mode: WriteMode::Overwrite,
                ..Default::default()
            }),
        )
        .await?;
        assert_eq!(replacement.schema().field("id").unwrap().id, id);
        assert!(!fields_survived(&replacement, &old_source, &[id], false).await?);
        let replacement_source = source_snapshot(&replacement).await?.unwrap();
        replacement.migrate_to_non_reusable_field_ids().await?;
        assert!(!fields_survived(&replacement, &old_source, &[id], false).await?);
        assert!(fields_survived(&replacement, &replacement_source, &[id], false).await?);
        Ok(())
    }
}
