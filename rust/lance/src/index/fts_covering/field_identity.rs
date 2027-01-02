// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{borrow::Cow, collections::HashSet, sync::Arc};

use lance_core::cache::CacheKey;
use lance_core::datatypes::Schema;
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_index::scalar::{IndexStore, inverted::COVERING_SOURCE, lance_format::LanceIndexStore};
use lance_table::format::{IndexMetadata, is_detached_version};
use lance_table::transaction::{Operation, Transaction, action::Action};
use lance_table_runtime::caches::ManifestTransactionKey;

use roaring::RoaringBitmap;

use crate::{
    Dataset, Error, Result, dataset::index::LanceIndexStoreExt,
    index::provenance::verified_field_fragments,
};

/// A version number alone can also refer to an independently written branch.
pub(in crate::index) async fn source_snapshot(dataset: &Dataset) -> Result<Option<String>> {
    Ok(dataset
        .read_transaction()
        .await?
        .filter(|tx| !tx.uuid.is_empty())
        .map(|tx| format!("{}/{}", dataset.manifest.version, tx.uuid)))
}

pub(super) enum FieldBinding {
    Unverified,
    Verified { verified_fragments: RoaringBitmap },
}

impl FieldBinding {
    pub(super) fn covers(&self, segment: &IndexMetadata) -> bool {
        matches!(self, Self::Verified { verified_fragments } if segment.fragment_bitmap.as_ref()
            .is_some_and(|fragments| fragments.is_subset(verified_fragments)))
    }
}

impl DeepSizeOf for FieldBinding {
    fn deep_size_of_children(&self, _: &mut Context) -> usize {
        match self {
            Self::Unverified => 0,
            Self::Verified { verified_fragments } => verified_fragments.serialized_size(),
        }
    }
}

struct FieldBindingKey(String);

impl CacheKey for FieldBindingKey {
    type ValueType = FieldBinding;
    fn key(&self) -> Cow<'_, str> {
        Cow::Borrowed(&self.0)
    }
    fn type_name() -> &'static str {
        "FtsCoveringFieldBinding"
    }
}

/// Consult the source that supplied the values, even if promotion advanced dataset_version.
/// Cache the result under the held manifest's publication, independently of the payload cache.
pub(super) async fn field_binding(
    dataset: &Dataset,
    source: &str,
    ids: &[i32],
    cache_only: bool,
    overlay_watermark: Option<u64>,
) -> Result<Arc<FieldBinding>> {
    let Some((version, uuid)) = source.split_once('/') else {
        return Ok(Arc::new(FieldBinding::Unverified));
    };
    let Ok(version) = version.parse::<u64>() else {
        return Ok(Arc::new(FieldBinding::Unverified));
    };
    let current = dataset.manifest.version;
    if version == 0
        || version > current
        || uuid.is_empty()
        || ids
            .iter()
            .any(|id| dataset.schema().field_by_id(*id).is_none())
    {
        return Ok(Arc::new(FieldBinding::Unverified));
    }
    let verify = || verify_lineage(dataset, version, uuid, ids, overlay_watermark);
    let state = &dataset.table_state;
    if let Some(landing) = ManifestTransactionKey::new(&state.storage, dataset.manifest_location())
    {
        let key = FieldBindingKey(format!(
            "{}/{source}/{ids:?}/{overlay_watermark:?}",
            landing.key()
        ));
        if cache_only {
            return Ok(state
                .metadata_cache
                .get_with_key(&key)
                .await
                .unwrap_or_else(|| Arc::new(FieldBinding::Unverified)));
        }
        return state
            .metadata_cache
            .get_or_insert_with_key(key, verify)
            .await;
    }
    if cache_only {
        return Ok(Arc::new(FieldBinding::Unverified));
    }
    verify().await.map(Arc::new)
}

fn same_types(schema: &Schema, current: &Schema, ids: &[i32]) -> bool {
    ids.iter().all(|id| {
        schema
            .field_by_id(*id)
            .zip(current.field_by_id(*id))
            .is_some_and(|(a, b)| a.parent_id == b.parent_id && a.logical_type == b.logical_type)
    })
}

async fn verify_lineage(
    dataset: &Dataset,
    source: u64,
    uuid: &str,
    ids: &[i32],
    overlay_watermark: Option<u64>,
) -> Result<FieldBinding> {
    let cursor = dataset.manifest.version;
    let Some(transaction) = dataset.read_transaction().await? else {
        return Ok(FieldBinding::Unverified);
    };
    if cursor == source {
        return Ok(if transaction.uuid == uuid {
            FieldBinding::Verified {
                verified_fragments: dataset.load_fragment_bitmap().await?.into_owned(),
            }
        } else {
            FieldBinding::Unverified
        });
    }
    if is_detached_version(cursor) || is_detached_version(source) {
        return Ok(FieldBinding::Unverified);
    }
    let built = match dataset.checkout_version(source).await {
        Ok(snapshot) => snapshot,
        Err(e)
            if e.is_not_found()
                || matches!(
                    e,
                    Error::DatasetNotFound { .. } | Error::VersionNotFound { .. }
                ) =>
        {
            return Ok(FieldBinding::Unverified);
        }
        Err(e) => return Err(e),
    };
    if !same_types(built.schema(), dataset.schema(), ids)
        || !built
            .read_transaction()
            .await?
            .is_some_and(|tx| tx.uuid == uuid)
    {
        return Ok(FieldBinding::Unverified);
    }
    let non_reusable = built.manifest.uses_non_reusable_field_ids()
        && dataset.manifest.uses_non_reusable_field_ids();
    if !non_reusable && !legacy_fields_survived(dataset, source, transaction, ids).await? {
        return Ok(FieldBinding::Unverified);
    }
    Ok(FieldBinding::Verified {
        verified_fragments: verified_field_fragments(&built, dataset, ids, overlay_watermark)
            .await?,
    })
}

async fn legacy_fields_survived(
    dataset: &Dataset,
    source: u64,
    mut transaction: Transaction,
    ids: &[i32],
) -> Result<bool> {
    let mut cursor = dataset.manifest.version;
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
                        drop.field().committed().is_none_or(|id| !ids.contains(&id))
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

pub(in crate::index) async fn reconcile_staged_fields(
    dataset: &Dataset,
    segment: &mut IndexMetadata,
    overlay_watermark: Option<u64>,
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
    let ids = segment.dependency_fields().into_owned();
    let sources = if let Some(source) = segment.metadata.get(COVERING_SOURCE) {
        HashSet::from([source.clone()])
    } else {
        // A publisher can advance dataset_version or omit the build hint.
        // Check every snapshot that supplied a physical documents file.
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
        sources
    };
    for source in sources {
        let binding = field_binding(dataset, &source, &ids, false, overlay_watermark).await?;
        let FieldBinding::Verified { verified_fragments } = binding.as_ref() else {
            return Err(unverified());
        };
        if let Some(fragments) = &mut segment.fragment_bitmap {
            *fragments &= verified_fragments;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert!(matches!(
            field_binding(&replacement, &old_source, &[id], false, None)
                .await?
                .as_ref(),
            FieldBinding::Unverified
        ));
        let replacement_source = source_snapshot(&replacement).await?.unwrap();
        replacement.migrate_to_non_reusable_field_ids().await?;
        assert!(matches!(
            field_binding(&replacement, &old_source, &[id], false, None)
                .await?
                .as_ref(),
            FieldBinding::Unverified
        ));
        assert!(matches!(
            field_binding(&replacement, &replacement_source, &[id], false, None)
                .await?
                .as_ref(),
            FieldBinding::Verified { .. }
        ));
        Ok(())
    }
}
