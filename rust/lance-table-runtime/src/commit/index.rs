// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::collections::{BTreeSet, HashSet};
use std::sync::Arc;

use arrow_schema::DataType;
use lance_core::cache::{CacheKey, CacheKeySchema, KeyBuilder};
use lance_core::{Error, Result};
use lance_file::reader::{BufferDescriptor, FileReader};
use lance_io::scheduler::{FileScheduler, ScanScheduler, SchedulerConfig};
use lance_io::utils::CachedFileSize;
use lance_table::format::{IndexMetadata, Manifest, PADDED_RQ_INDEX_VERSION};
use lance_table::io::manifest::read_manifest_indexes;
use lance_table::system_index::frag_reuse::{
    CompactFragReuseIndex, FRAG_REUSE_INDEX_NAME, metadata::is_tagged,
};
use lance_table::system_index::is_system_index;
use lance_table::transaction::{Operation, action::Action};

use crate::Table;
use crate::caches::{DerivedIndexListingKey, FragReuseIndexKey, IndexMetadataKey};
use crate::frag_reuse::{load_frag_reuse_index_details, v0_cache_identity};

use super::CommitIndexHook;

impl Table {
    /// Read every index entry stored in this snapshot's manifest, including
    /// entries for unknown index implementations and opaque system metadata.
    ///
    /// This listing retains the stored coverage. A legacy fragment-reuse
    /// history can translate that coverage to different fragment IDs.
    pub async fn load_index_metadata(&self) -> Result<Arc<Vec<IndexMetadata>>> {
        let load = || async {
            let indices = read_manifest_indexes(
                &self.state.object_store,
                &self.state.manifest_location,
                &self.manifest,
            )
            .await?;
            self.state
                .session
                .observe_index_metadata(&self.manifest, &indices);
            Ok(indices)
        };
        if self.state.manifest_location.e_tag.is_some() {
            self.index_cache()
                .get_or_insert_with_key(self.index_metadata_key(), load)
                .await
        } else {
            Ok(Arc::new(load().await?))
        }
    }

    pub(crate) fn index_metadata_key(&self) -> IndexMetadataKey<'_> {
        IndexMetadataKey {
            version: self.manifest.version,
            store_identity: &self.state.object_store.store_prefix,
            e_tag: self.state.manifest_location.e_tag.as_deref(),
        }
    }
}

struct InferredIndexListingKey<'a> {
    snapshot: DerivedIndexListingKey<'a>,
    namespace: &'static str,
}

impl CacheKey for InferredIndexListingKey<'_> {
    type ValueType = Vec<IndexMetadata>;

    fn key(&self) -> Cow<'_, str> {
        Cow::Owned(format!("{}/{}", self.namespace, self.snapshot.key()))
    }

    fn type_name() -> &'static str {
        "InferredIndexListing"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.index.inferred-listing", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_str(self.namespace);
        self.snapshot.write_key(builder);
    }
}

/// The complete index listing for commit bookkeeping. Version-zero FRI
/// coverage is translated, and tagged histories retain their stored provenance.
/// Query-time filters and coverage projections must never seed a commit.
pub async fn load_all_indices(
    table: &Table,
    hook: Option<&dyn CommitIndexHook>,
) -> Result<Arc<Vec<IndexMetadata>>> {
    let raw = table.load_index_metadata().await?;
    load_all_indices_from_metadata(table, raw, hook).await
}

/// Derive the commit listing from raw metadata already loaded for this table snapshot.
pub async fn load_all_indices_from_metadata(
    table: &Table,
    raw: Arc<Vec<IndexMetadata>>,
    hook: Option<&dyn CommitIndexHook>,
) -> Result<Arc<Vec<IndexMetadata>>> {
    let metadata_key = table.index_metadata_key();
    let key = DerivedIndexListingKey {
        version: metadata_key.version,
        store_identity: metadata_key.store_identity,
        e_tag: metadata_key.e_tag,
    };
    let mut indices = listing_with_v0_coverage(table, raw, key).await?;
    if let Some(hook) = hook
        && indices
            .iter()
            .any(|index| hook.needs_legacy_details(table, index))
    {
        let inferred_key = hook
            .legacy_details_cache_namespace()
            .filter(|_| key.e_tag.is_some())
            .map(|namespace| InferredIndexListingKey {
                snapshot: key,
                namespace,
            });
        if let Some(key) = &inferred_key
            && let Some(cached) = table.index_cache().get_with_key(key).await
        {
            indices = cached;
            if !indices
                .iter()
                .any(|index| hook.needs_legacy_details(table, index))
            {
                return Ok(indices);
            }
        }
        let mut inferred = indices.as_ref().clone();
        hook.infer_legacy_details(table, &mut inferred).await;
        if inferred != *indices {
            indices = Arc::new(inferred);
            // Keep partial results while retrying unreadable entries on the
            // next read. The raw listing retains the manifest's original Any.
            if let Some(key) = inferred_key {
                table
                    .index_cache()
                    .insert_with_key(&key, indices.clone())
                    .await;
            }
        }
    }
    Ok(indices)
}

pub async fn open_v0_frag_reuse_index(
    table: &Table,
    entry: &IndexMetadata,
) -> Result<Arc<CompactFragReuseIndex>> {
    let identity = v0_cache_identity(&table.manifest, entry);
    table
        .index_cache()
        .get_or_insert_with_key(FragReuseIndexKey { uuid: &identity }, || async {
            let details = load_frag_reuse_index_details(table, entry).await?;
            CompactFragReuseIndex::try_new(entry.uuid, Arc::unwrap_or_clone(details))
        })
        .await
}

async fn listing_with_v0_coverage(
    table: &Table,
    raw: Arc<Vec<IndexMetadata>>,
    key: DerivedIndexListingKey<'_>,
) -> Result<Arc<Vec<IndexMetadata>>> {
    let mut entries = raw
        .iter()
        .filter(|index| index.name == FRAG_REUSE_INDEX_NAME);
    let Some(fri) = entries.next() else {
        return Ok(raw);
    };
    if is_tagged(fri) || entries.clone().any(is_tagged) {
        if entries.next().is_some() {
            return Err(Error::corrupt_file_named(
                "FRI metadata",
                "tagged history requires a single FRI entry",
            ));
        }
        return Ok(raw);
    }
    if key.e_tag.is_some()
        && let Some(cached) = table.index_cache().get_with_key(&key).await
    {
        return Ok(cached);
    }
    let history = open_v0_frag_reuse_index(table, fri).await?;
    let mut remapped = raw.as_ref().clone();
    for index in &mut remapped {
        if let Some(bitmap) = &mut index.fragment_bitmap {
            history.remap_fragment_bitmap(bitmap)?;
        }
    }
    let remapped = Arc::new(remapped);
    if key.e_tag.is_some() {
        table
            .index_cache()
            .insert_with_key(&key, remapped.clone())
            .await;
    }
    Ok(remapped)
}

/// Metadata-only operations can publish the original entries when no user
/// index implementation is present. Coverage-sensitive operations still use
/// the version-zero FRI projection.
pub(super) async fn load_attempt_indices(
    table: &Table,
    operation: &Operation,
    hook: Option<&dyn CommitIndexHook>,
) -> Result<Arc<Vec<IndexMetadata>>> {
    if hook.is_none()
        && matches!(
            operation,
            Operation::Append { .. }
                | Operation::ReserveFragments { .. }
                | Operation::UpdateConfig { .. }
                | Operation::UpdateBases { .. }
                | Operation::UpdateMemWalState { .. }
        )
    {
        table.load_index_metadata().await
    } else {
        load_all_indices(table, hook).await
    }
}

pub fn index_usability(hook: Option<&dyn CommitIndexHook>) -> fn(&IndexMetadata) -> bool {
    // Every segment's provenance can pin history. Without an index reader,
    // no user segment can prove direct coverage that releases that history.
    hook.map_or(is_system_index, |hook| hook.usability_predicate())
}

pub(super) async fn validate_new_segments(
    hook: Option<&dyn CommitIndexHook>,
    table: &Table,
    operation: &Operation,
    candidate: &Manifest,
    indices: &[IndexMetadata],
) -> Result<()> {
    if let Some(hook) = hook {
        return hook
            .validate_new_segments(table, operation, candidate, indices)
            .await;
    }
    let published: HashSet<_> = match operation {
        Operation::CreateIndex { new_indices, .. } => {
            new_indices.iter().map(|index| index.uuid).collect()
        }
        Operation::CompositeOperation(composite) => composite
            .iter_actions()
            .filter_map(|action| match action {
                Action::AddIndexSegment(index) => Some(index.uuid),
                _ => None,
            })
            .collect(),
        Operation::Rewrite {
            rewritten_indices, ..
        } => rewritten_indices.iter().map(|index| index.new_id).collect(),
        _ => return Ok(()),
    };
    if published.is_empty() {
        return Ok(());
    }
    let mut added_names = BTreeSet::new();
    // A composite may register a new base for the segment in the same transaction.
    let proposed = (candidate.base_paths != table.manifest.base_paths)
        .then(|| table.with_manifest_view(Arc::new(candidate.clone())));
    let table = proposed.as_ref().unwrap_or(table);
    for index in indices
        .iter()
        .filter(|index| published.contains(&index.uuid))
    {
        validate_standalone_rq_file(table, index).await?;
        if !is_system_index(index) {
            added_names.insert(index.name.as_str());
        }
    }
    let rewriting = matches!(operation, Operation::Rewrite { .. });
    for name in added_names {
        let mut segments = indices
            .iter()
            .filter(|index| index.name == name && (!rewriting || published.contains(&index.uuid)));
        IndexMetadata::validate_vector_row_domains(segments.clone())?;
        if segments.clone().any(|index| {
            index.index_version == PADDED_RQ_INDEX_VERSION as i32 && index.declares_rabit_padding()
        }) {
            return Err(Error::not_supported(format!(
                "Cannot validate the padding of index '{name}' without a commit index hook"
            )));
        }
        if !rewriting
            && segments.clone().count() > 1
            && segments.any(|index| {
                index
                    .fields
                    .first()
                    .and_then(|&id| candidate.schema.field_by_id(id))
                    .is_some_and(|field| match field.data_type() {
                        DataType::FixedSizeList(_, _) => true,
                        DataType::List(inner) => {
                            matches!(inner.data_type(), DataType::FixedSizeList(_, _))
                        }
                        _ => false,
                    })
            })
        {
            return Err(Error::not_supported(format!(
                "Cannot validate the files of multiple segments of index '{name}' without a commit index hook"
            )));
        }
    }
    Ok(())
}

/// Open a staged current-format Lance index root independently of its manifest
/// file list. Scalar and extension indices may omit this object, or use a
/// private format for it. Legacy Lance roots predate padded RQ.
pub async fn read_index_root(
    scheduler: &Arc<ScanScheduler>,
    path: &object_store::path::Path,
) -> Result<
    Option<(
        FileScheduler,
        lance_core::datatypes::Schema,
        Vec<BufferDescriptor>,
    )>,
> {
    let file = match scheduler.open_file(path, &CachedFileSize::unknown()).await {
        Ok(file) => file,
        Err(error) if error.is_not_found() => return Ok(None),
        Err(error) => return Err(error),
    };
    let (schema, buffers) = match FileReader::read_schema_and_global_buffers(&file).await {
        Ok(metadata) => metadata,
        Err(Error::VersionConflict {
            major_version: 0,
            minor_version: 0..=2,
            ..
        }) => return Ok(None),
        Err(error @ Error::CorruptFile { .. }) => {
            // Extension roots have no prescribed layout, including ones named index.idx.
            // A current Lance root must be readable in order to classify its codec.
            let size = file.reader().size().await?;
            if size < 4
                || file.reader().get_range(size - 4..size).await?.as_ref()
                    != lance_file::format::MAGIC
            {
                return Ok(None);
            }
            return Err(error);
        }
        Err(error) => return Err(error),
    };
    Ok(Some((file, schema, buffers)))
}

/// Without an index codec the runtime can still distinguish a physical RQ root
/// from a scalar/extension file. A modern RQ root stores its logical input width
/// in the IVF centroid tensor, even when the manifest points at a different key.
async fn validate_standalone_rq_file(table: &Table, index: &IndexMetadata) -> Result<()> {
    let store = table.object_store(index.base_id).await?;
    let path = table
        .view()
        .indice_files_dir(index)?
        .join(index.uuid.to_string())
        .join("index.idx");
    let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
    let Some((file, schema, buffers)) = read_index_root(&scheduler, &path).await? else {
        return Ok(());
    };
    let Some(raw) = schema.metadata.get("lance:index") else {
        return Ok(());
    };
    let metadata: serde_json::Value = serde_json::from_str(raw)?;
    if !matches!(metadata["type"].as_str(), Some("IVF_RQ" | "IVF_HNSW_RQ")) {
        return Ok(());
    }
    let need_hook = || {
        Error::not_supported(format!(
            "Publishing index '{}' with a padded or unverified RQ layout requires a commit index hook",
            index.name,
        ))
    };
    if schema.metadata.contains_key("lance:pca") {
        return if index.index_version < PADDED_RQ_INDEX_VERSION as i32
            || index.declares_rabit_padding()
        {
            Err(need_hook())
        } else {
            Ok(())
        };
    }
    let ivf = schema
        .metadata
        .get("lance:ivf")
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&position| position > 0)
        .and_then(|position| buffers.get(position))
        .ok_or_else(need_hook)?;
    let dimension = super::ivf_shape::rq_input_dimension(&file, ivf).await?;
    if dimension.is_some_and(|width| width > 0 && width.is_multiple_of(8)) {
        Ok(())
    } else {
        Err(need_hook())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TableBuilder;

    #[rstest::rstest]
    #[case::raw(false)]
    #[case::derived(true)]
    #[tokio::test]
    async fn index_listing_does_not_reuse_cache_without_generation(#[case] is_derived: bool) {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../test_data/fri_straddle_pre_6610/fri_straddle_dataset");
        let mut table = TableBuilder::from_uri(path.to_str().unwrap())
            .load()
            .await
            .unwrap();
        table.state.manifest_location.e_tag = None;
        let raw = table.load_index_metadata().await.unwrap();
        assert!(
            raw.iter()
                .any(|index| { index.name == FRAG_REUSE_INDEX_NAME && index.index_version == 0 })
        );
        // An earlier incarnation at this URI/version left an empty listing.
        let actual = if is_derived {
            let key = DerivedIndexListingKey {
                version: table.version_id(),
                store_identity: &table.state.object_store.store_prefix,
                e_tag: None,
            };
            table
                .index_cache()
                .insert_with_key(&key, Arc::new(Vec::new()))
                .await;
            listing_with_v0_coverage(&table, raw.clone(), key)
                .await
                .unwrap()
        } else {
            table
                .index_cache()
                .insert_with_key(&table.index_metadata_key(), Arc::new(Vec::new()))
                .await;
            table.load_index_metadata().await.unwrap()
        };
        assert_eq!(actual.len(), raw.len());
        assert!(
            actual
                .iter()
                .any(|index| index.name == FRAG_REUSE_INDEX_NAME)
        );
    }
}
