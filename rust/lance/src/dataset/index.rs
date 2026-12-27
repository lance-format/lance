// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

mod compaction;
pub mod frag_reuse;
use compaction::rewrite_connected_segments;
pub(crate) use compaction::{
    constrain_candidate_windows, is_merge_candidate, vector_segment_merge_groups_for_compaction,
};
use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_index::scalar::RowAddrTranslator;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::Dataset;
use crate::dataset::optimize::RemappedIndex;
use crate::dataset::optimize::remapping::RemapResult;
use crate::index::DatasetIndexExt;
use crate::index::remap::remap_index;
use crate::index::scalar::{IndexDetails, infer_scalar_index_details};
use arrow_schema::DataType;
use futures::{StreamExt, TryStreamExt};
use lance_core::{Error, Result};
use lance_derive::async_trait;
use lance_file::version::ConcreteFileVersion;
use lance_index::pb::VectorIndexDetails;
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::{INDEX_AUXILIARY_FILE_NAME, INDEX_FILE_NAME, is_system_index};
use lance_io::storage::Storage;
use lance_table::format::{IndexMetadata, digest_index_files};
use lance_table::transaction::RewriteGroup;
use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex, Semaphore};
use uuid::Uuid;

/// Byte budget (24 MiB) for concurrently opened and remapped vector index
/// segments in `remap_and_merge_vector_segments`.
const COMPACTION_REMAP_BUDGET_KIB: usize = 24 * 1024;
const COMPACTION_REMAP_MAX_CONCURRENCY: usize = 8;
const COMPACTION_REMAP_UNKNOWN_SEGMENT_KIB: usize = 8 * 1024;

fn compaction_remap_concurrency_for_limit(
    io_parallelism: usize,
    memory_limit: Option<u64>,
) -> usize {
    if lance_core::memory::constrained_cgroup_limit_bytes(memory_limit).is_some() {
        // Match `IvfIndexBuilder::remap_with_stream_threshold`: under a
        // constrained cgroup (< 2 GiB), remap segments sequentially so
        // concurrent decoded partitions and remapped output buffers cannot
        // multiply peak memory beyond the single-segment bound.
        1
    } else {
        io_parallelism.clamp(1, COMPACTION_REMAP_MAX_CONCURRENCY)
    }
}

fn estimate_remap_segment_kib(segment: &IndexMetadata) -> usize {
    let Some(files) = segment.files.as_ref() else {
        return COMPACTION_REMAP_UNKNOWN_SEGMENT_KIB.clamp(1, COMPACTION_REMAP_BUDGET_KIB);
    };
    let mut index_bytes: u64 = 0;
    let mut aux_bytes: u64 = 0;
    let mut other_bytes: u64 = 0;
    for file in files {
        if file.path == INDEX_FILE_NAME {
            index_bytes = index_bytes.saturating_add(file.size_bytes);
        } else if file.path == INDEX_AUXILIARY_FILE_NAME {
            aux_bytes = aux_bytes.saturating_add(file.size_bytes);
        } else {
            other_bytes = other_bytes.saturating_add(file.size_bytes);
        }
    }
    // Account for both IVF metadata (`index.idx`) and vector payload
    // (`auxiliary.idx`, 2x for decoded input + remapped output working set).
    let known_bytes = index_bytes
        .saturating_add(aux_bytes.saturating_mul(2))
        .saturating_add(other_bytes);
    let mut kib = if known_bytes > 0 {
        usize::try_from(known_bytes.div_ceil(1024)).unwrap_or(usize::MAX)
    } else {
        COMPACTION_REMAP_UNKNOWN_SEGMENT_KIB
    };
    if aux_bytes == 0 {
        // If auxiliary payload size is absent from manifest metadata, charge a
        // conservative fallback so unknown payload-heavy segments stay bounded.
        kib = kib.saturating_add(COMPACTION_REMAP_UNKNOWN_SEGMENT_KIB);
    }
    kib.clamp(1, COMPACTION_REMAP_BUDGET_KIB)
}

use super::optimize::{IndexRemapper, IndexRemapperOptions};
use super::versions;

#[derive(Debug, Default, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetIndexRemapperOptions {}

/// Loads index metadata when compaction has at least one index to remap.
///
/// Returns all usable index metadata, including system indices, so the remapper
/// uses a consistent snapshot. Returns `None` when there are no usable
/// non-system indices.
pub(crate) async fn load_indices_for_remapping(
    dataset: &Dataset,
) -> Result<Option<Arc<Vec<IndexMetadata>>>> {
    if dataset.manifest.index_section.is_none() {
        return Ok(None);
    }

    let indices = dataset.load_indices().await?;
    let has_remappable_index = indices.iter().any(|index| !is_system_index(index));
    Ok(has_remappable_index.then_some(indices))
}

#[async_trait]
impl IndexRemapperOptions for DatasetIndexRemapperOptions {
    fn supports_vector_segment_replacement(&self) -> bool {
        true
    }

    async fn create_remapper(&self, dataset: &Dataset) -> Result<Option<Box<dyn IndexRemapper>>> {
        let Some(indices) = load_indices_for_remapping(dataset).await? else {
            return Ok(None);
        };
        if !needs_index_remap(dataset, &indices) {
            return Ok(None);
        }

        Ok(Some(Box::new(DatasetIndexRemapper {
            dataset: Arc::new(dataset.clone()),
            indices,
        })))
    }
}

/// Whether any non-system index may need remapping, using metadata only.
/// Check the whole table to avoid duplicating task coverage logic here.
/// Unsupported indices retain their stored bitmap, as on the Drop path;
/// retired fragments are excluded from their effective coverage.
fn needs_index_remap(dataset: &Dataset, indices: &[IndexMetadata]) -> bool {
    for index in indices.iter().filter(|index| !is_system_index(index)) {
        // Preserve remap_index's handling of multi-field or invalid declarations.
        let [field_id] = index.fields.as_slice() else {
            return true;
        };
        if !index.covering_fields.is_empty() || dataset.schema().field_by_id(*field_id).is_none() {
            return true;
        }
        // Legacy details require file inspection. Vectors and failed plugin
        // lookups also retain the existing path and its error handling.
        let Some(details) = &index.index_details else {
            return true;
        };
        let capability = IndexDetails(details.clone())
            .get_plugin()
            .and_then(|plugin| plugin.can_remap(details.as_ref()));
        if !matches!(capability, Ok(false)) {
            return true;
        }
    }
    false
}

struct DatasetIndexRemapper {
    dataset: Arc<Dataset>,
    indices: Arc<Vec<IndexMetadata>>,
}

impl DatasetIndexRemapper {
    async fn remap_index(
        &self,
        index: &IndexMetadata,
        mapping: &RowAddrTranslator,
    ) -> Result<RemapResult> {
        remap_index(&self.dataset, &index.uuid, mapping, None).await
    }

    async fn remapped_index_from_result(
        &self,
        index: &IndexMetadata,
        remap_result: RemapResult,
    ) -> Result<Option<RemappedIndex>> {
        match remap_result {
            RemapResult::Drop => Ok(None),
            RemapResult::Keep(id) => {
                let index_details = match &index.index_details {
                    Some(index_details) => index_details.as_ref().clone(),
                    None => {
                        // Migration path, if we didn't store details before then use the
                        // default details. This only supports a single keyed field, not a
                        // composite index.
                        let Some(field) = index.keyed_field() else {
                            return Err(Error::index(format!(
                                "Index {} has fields {:?} (carried fields {:?}); the \
                                 legacy index-details migration path only supports a \
                                 single keyed field",
                                index.uuid, index.fields, index.covering_fields
                            )));
                        };
                        let field = self.dataset.schema().field_by_id(field).ok_or_else(|| {
                            Error::internal(format!(
                                "Index {} references field {} which does not exist",
                                index.uuid, field
                            ))
                        })?;

                        if matches!(field.data_type(), DataType::FixedSizeList(..)) {
                            prost_types::Any::from_msg(&VectorIndexDetails::default())?
                        } else {
                            infer_scalar_index_details(&self.dataset, &field.name, index)
                                .await?
                                .as_ref()
                                .clone()
                        }
                    }
                };
                Ok(Some(RemappedIndex {
                    old_id: id,
                    new_id: id,
                    index_details,
                    index_version: index.index_version as u32,
                    files: index.files.clone(),
                    minor_version: index.minor_version,
                }))
            }
            RemapResult::Remapped(remapped_index) => Ok(Some(remapped_index)),
        }
    }

    async fn remap_and_merge_vector_segments(
        &self,
        segments: &[&IndexMetadata],
        mapping: &RowAddrTranslator,
    ) -> Result<Option<Vec<RemappedIndex>>> {
        if segments.len() < 2
            || segments.iter().any(|segment| {
                !segment
                    .index_details
                    .as_ref()
                    .is_some_and(|details| details.type_url.ends_with("VectorIndexDetails"))
                    || segment.fragment_bitmap.is_none()
            })
        {
            return Ok(None);
        }

        // Every segment of one logical index must live on the same writable
        // base; the merged result keeps that placement. A true dataset-root
        // base (branch/shallow-clone source) is treated like the root: fresh
        // files go into this dataset's own index directory and the merged
        // metadata carries no base stamp, matching upstream clone semantics.
        let placement_base = |base_id: Option<u32>| {
            base_id.filter(|base_id| {
                self.dataset
                    .manifest
                    .base_paths
                    .get(base_id)
                    .is_some_and(|base| !base.is_dataset_root)
            })
        };
        let target_base = placement_base(segments[0].base_id);
        if segments
            .iter()
            .any(|segment| placement_base(segment.base_id) != target_base)
        {
            return Err(Error::not_supported(
                "remapping and merging vector index segments stored on different bases is \
                 not supported; keep all segments of a logical index on the same base",
            ));
        }
        let mut remap_dataset = (*self.dataset).clone();
        if let Some(base_id) = target_base {
            self.dataset.ensure_writable_group_base(base_id)?;
            let store = self.dataset.storage(Some(base_id)).await?;
            let dir = self.dataset.index_dir_for_base(Some(base_id))?;
            remap_dataset.index_write_target = Some((base_id, store, dir));
        }
        let dataset = Arc::new(remap_dataset);

        let cleanup_concurrency = self
            .dataset
            .table_state
            .storage
            .io_parallelism()
            .clamp(1, COMPACTION_REMAP_MAX_CONCURRENCY);
        let memory_limit = lance_core::memory::cgroup_memory_limit_bytes();
        let remap_concurrency =
            compaction_remap_concurrency_for_limit(cleanup_concurrency, memory_limit);
        let budget = Arc::new(Semaphore::new(COMPACTION_REMAP_BUDGET_KIB));
        let shared_decoded_budget = Arc::new(
            crate::index::vector::bounded_partition_stream::SharedDecodedBudget::for_memory_limit(
                memory_limit,
                remap_concurrency,
            ),
        );
        let remap_inputs: Vec<_> = segments
            .iter()
            .enumerate()
            .map(|(orig_idx, segment)| {
                (
                    orig_idx,
                    segment.uuid,
                    estimate_remap_segment_kib(segment) as u32,
                    segment.fragment_bitmap.clone(),
                )
            })
            .collect();
        let mut indexed_results = futures::stream::iter(remap_inputs)
            .map(|(orig_idx, uuid, permits, owned_fragments)| {
                let budget = Arc::clone(&budget);
                let shared_decoded_budget = Arc::clone(&shared_decoded_budget);
                let dataset = Arc::clone(&dataset);
                async move {
                    let _permit = budget
                        .acquire_many_owned(permits)
                        .await
                        .map_err(|_| Error::internal("remap memory budget semaphore closed"))?;
                    // See the call-site note in `remap_indices` about boxing this future.
                    let result = Box::pin(crate::index::remap::remap_index_with_budget(
                        &dataset,
                        &uuid,
                        mapping,
                        owned_fragments.as_ref(),
                        Some(shared_decoded_budget),
                    ))
                    .await?;
                    Ok::<_, Error>((orig_idx, result))
                }
            })
            .buffer_unordered(remap_concurrency)
            .try_collect::<Vec<_>>()
            .await?;
        indexed_results.sort_unstable_by_key(|(orig_idx, _)| *orig_idx);
        let segment_results: Vec<(&IndexMetadata, RemapResult)> = indexed_results
            .into_iter()
            .map(|(orig_idx, result)| (segments[orig_idx], result))
            .collect();

        if segment_results
            .iter()
            .any(|(_, result)| !matches!(result, RemapResult::Remapped(_)))
        {
            let mut remapped = Vec::with_capacity(segment_results.len());
            for (segment, result) in segment_results {
                if let Some(remapped_index) =
                    self.remapped_index_from_result(segment, result).await?
                {
                    remapped.push(remapped_index);
                }
            }
            return Ok(Some(remapped));
        }

        let mut remapped_segments = Vec::with_capacity(segments.len());
        let mut remapped_results = Vec::with_capacity(segments.len());
        for (segment, result) in segment_results {
            let RemapResult::Remapped(remapped) = result else {
                unreachable!("non-remapped results returned above")
            };
            let mut metadata = (*segment).clone();
            metadata.uuid = remapped.new_id;
            metadata.index_details = Some(Arc::new(remapped.index_details.clone()));
            metadata.index_version = remapped.index_version as i32;
            metadata.base_id = target_base;
            metadata.files = remapped.files.clone();
            remapped_segments.push(metadata);
            remapped_results.push(remapped);
        }

        let mut merged =
            crate::index::vector::ivf::merge_remapped_segments(&dataset, remapped_segments).await?;
        if dataset.manifest.has_column_groups() {
            // The merged vector segment is a new UUID; read its fresh files
            // back and record per-file digests so the rewrite commit can pin
            // the merged segment's content_digest.
            let mut files = merged.files.take().unwrap_or_default();
            let (store, dir) = dataset.new_index_location(merged.uuid);
            digest_index_files(store.as_ref(), &dir, &mut files).await?;
            merged.files = Some(files);
        }
        let merged_details = merged.index_details.as_ref().ok_or_else(|| {
            Error::internal(format!(
                "Merged vector index {} is missing index details",
                merged.uuid
            ))
        })?;
        let merged_version = u32::try_from(merged.index_version).map_err(|_| {
            Error::internal(format!(
                "Merged vector index {} has invalid version {}",
                merged.uuid, merged.index_version
            ))
        })?;

        let (cleanup_store, cleanup_dir) = match &dataset.index_write_target {
            Some((_, store, dir)) => (store.clone(), dir.clone()),
            None => (
                self.dataset.table_state.storage.clone(),
                self.dataset.indices_dir(),
            ),
        };
        futures::stream::iter(&remapped_results)
            .for_each_concurrent(cleanup_concurrency, |remapped| {
                let cleanup_store = cleanup_store.clone();
                let cleanup_dir = cleanup_dir.clone();
                async move {
                    let intermediate_dir = cleanup_dir.join(remapped.new_id.to_string());
                    if let Err(error) = cleanup_store.remove_dir_all(intermediate_dir).await {
                        log::warn!(
                            "Failed to remove intermediate remapped index {}: {}",
                            remapped.new_id,
                            error
                        );
                    }
                }
            })
            .await;

        let minor_version = crate::index::segment::merged_minor_version(segments.iter().copied());
        Ok(Some(
            segments
                .iter()
                .map(|segment| RemappedIndex {
                    old_id: segment.uuid,
                    new_id: merged.uuid,
                    index_details: merged_details.as_ref().clone(),
                    index_version: merged_version,
                    files: merged.files.clone(),
                    minor_version,
                })
                .collect(),
        ))
    }
}

#[async_trait]
impl IndexRemapper for DatasetIndexRemapper {
    fn creates_fresh_index_ids(&self) -> bool {
        true
    }

    async fn remap_indices(
        &self,
        mapping: RowAddrRemap,
        affected_fragment_ids: &[u64],
    ) -> Result<Vec<RemappedIndex>> {
        self.remap_indices_with_context(mapping, affected_fragment_ids, &[])
            .await
    }

    async fn remap_indices_with_context(
        &self,
        mapping: RowAddrRemap,
        affected_fragment_ids: &[u64],
        rewrite_groups: &[RewriteGroup],
    ) -> Result<Vec<RemappedIndex>> {
        let affected_frag_ids = HashSet::<u64>::from_iter(affected_fragment_ids.iter().copied());
        // The compaction remap is fully materialized: one shared synchronous
        // translator serves every index.
        let mapping = RowAddrTranslator::sync(mapping);
        // On a stable-row-id table a row-id-domain index's ids survive the
        // rewrite untouched; translating them through an address map would
        // corrupt them. Of the address-domain indices, only a type that
        // supports an eager remap is worth opening here: ZoneMap and BloomFilter
        // report `RemapResult::Drop` below, so opening one
        // only to immediately discard it would be wasted I/O; their fragment
        // bitmaps are fixed up from manifest metadata alone instead (see
        // `manifest_build.rs`'s stable-row-id `Operation::Rewrite` handler).
        let uses_stable_row_ids = self.dataset.manifest.uses_stable_row_ids();
        let mut affected_by_name = HashMap::<&str, Vec<&IndexMetadata>>::new();
        for index in self.indices.iter() {
            let needs_remapped = !is_system_index(index)
                && (!uses_stable_row_ids || index.supports_eager_remap())
                && match &index.fragment_bitmap {
                    None => true,
                    Some(fragment_bitmap) => fragment_bitmap
                        .iter()
                        .any(|frag_idx| affected_frag_ids.contains(&(frag_idx as u64))),
                };
            if needs_remapped {
                affected_by_name
                    .entry(index.name.as_str())
                    .or_default()
                    .push(index);
            }
        }

        let mut remapped = Vec::with_capacity(self.indices.len());
        let mut visited_names = HashSet::new();
        for index in self.indices.iter() {
            let Some(segments) = affected_by_name.get(index.name.as_str()) else {
                continue;
            };
            if !visited_names.insert(index.name.as_str()) {
                continue;
            }

            let mut merge_groups = Vec::new();
            for component in rewrite_connected_segments(segments, rewrite_groups) {
                for compatible in
                    vector_segment_merge_groups_for_compaction(&self.dataset, &component).await
                {
                    // Recompute connectivity within the exact model: an incompatible
                    // segment must not connect two otherwise independent sources.
                    merge_groups.extend(rewrite_connected_segments(&compatible, rewrite_groups));
                }
            }
            for merge_group in merge_groups {
                if let Some(merged) = self
                    .remap_and_merge_vector_segments(&merge_group, &mapping)
                    .await?
                {
                    remapped.extend(merged);
                    continue;
                }

                for segment in merge_group {
                    // Box the remap future at the call site: inlining `remap_index` into this
                    // loop's async layout otherwise exceeds rustc's depth limit. It has to be
                    // boxed here, not inside `remap_index` — boxing internally turns the
                    // future's `Send` check into a `Box<Future>: Send` trait obligation that
                    // overflows the solver through the cache types (E0275 downstream).
                    let remap_result = Box::pin(self.remap_index(segment, &mapping)).await?;
                    if let Some(remapped_index) = self
                        .remapped_index_from_result(segment, remap_result)
                        .await?
                    {
                        remapped.push(remapped_index);
                    }
                }
            }
        }
        Ok(remapped)
    }
}

#[async_trait]
pub trait LanceIndexStoreExt {
    /// Create an index store for a new index (will always be absolute with no base id)
    fn from_dataset_for_new(dataset: &Dataset, uuid: &Uuid) -> Result<Self>
    where
        Self: Sized;

    /// Open an index store for an existing index (might be relative or absolute)
    async fn from_dataset_for_existing(dataset: &Dataset, index: &IndexMetadata) -> Result<Self>
    where
        Self: Sized;
}

/// Select the exact file version used for index files in this dataset version.
///
/// Index files should never use the legacy format. If the dataset uses legacy
/// format, V2_0 is selected explicitly by the dataset composition table.
pub(crate) fn dataset_format_version(dataset: &Dataset) -> ConcreteFileVersion {
    versions::index_file_version(dataset.manifest.data_storage_format.lance_file_format())
}

#[async_trait]
impl LanceIndexStoreExt for LanceIndexStore {
    fn from_dataset_for_new(dataset: &Dataset, uuid: &Uuid) -> Result<Self> {
        let (store, index_dir) = if let Some((_, store, dir)) = &dataset.index_write_target {
            (store.clone(), dir.clone().join(uuid.to_string()))
        } else {
            (
                dataset.table_state.storage.clone(),
                dataset.indices_dir().join(uuid.to_string()),
            )
        };
        let cache = dataset
            .table_state
            .metadata_cache
            .file_metadata_cache(&index_dir);
        let format_version = dataset_format_version(dataset);
        Ok(Self::with_format_version(
            store,
            index_dir,
            Arc::new(cache),
            format_version,
        ))
    }

    async fn from_dataset_for_existing(dataset: &Dataset, index: &IndexMetadata) -> Result<Self> {
        open_index_store(dataset, index, None).await
    }
}

/// The read schedulers shared by the segments of a single pruning predicate.
#[derive(Default)]
pub(crate) struct IndexReadSchedulers {
    stores: Mutex<Vec<(Arc<Storage>, LanceIndexStore)>>,
}

pub(crate) async fn open_index_store(
    dataset: &Dataset,
    index: &IndexMetadata,
    shared: Option<&IndexReadSchedulers>,
) -> Result<LanceIndexStore> {
    let index_dir = dataset
        .indice_files_dir(index)?
        .join(index.uuid.to_string());
    let cache = Arc::new(
        dataset
            .table_state
            .metadata_cache
            .file_metadata_cache(&index_dir),
    );
    let format_version = dataset_format_version(dataset);
    let storage = dataset.storage_for_index(index).await?;
    let store = if let Some(shared) = shared {
        // Base IDs can resolve to the same store. Compare the resolved bindings so
        // separately configured stores each keep their own I/O settings.
        let mut stores = shared.stores.lock().await;
        if let Some((_, index_store)) = stores
            .iter()
            .find(|(store, _)| Arc::ptr_eq(store, &storage))
        {
            index_store.for_index_dir(index_dir, cache)
        } else {
            let index_store = LanceIndexStore::with_format_version(
                storage.clone(),
                index_dir,
                cache,
                format_version,
            );
            stores.push((storage, index_store.clone()));
            index_store
        }
    } else {
        LanceIndexStore::with_format_version(storage, index_dir, cache, format_version)
    };
    Ok(store
        .with_file_sizes(index.file_size_map())
        .with_file_metadata_sizes(index.file_metadata_size_map()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::WriteParams;
    use crate::dataset::transaction::{Operation, Transaction};
    use crate::index::frag_reuse::build_frag_reuse_index_metadata;
    use crate::index::vector::VectorIndexParams;
    use crate::index::{DatasetIndexExt, IntoIndexSegment, loading::DatasetIndexInternalExt};
    use futures::TryStreamExt;
    use lance_datagen::{BatchCount, RowCount, array};
    use lance_index::IndexType;
    use lance_index::frag_reuse::{FRAG_REUSE_INDEX_NAME, FragReuseIndexDetails};
    use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
    use lance_linalg::distance::MetricType;
    use rstest::rstest;
    use std::collections::HashMap;
    use uuid::Uuid;

    #[tokio::test]
    async fn test_remapper_not_created_without_remappable_indices() {
        let reader = lance_datagen::gen_batch()
            .col("id", array::step::<arrow_array::types::Int32Type>())
            .into_reader_rows(RowCount::from(1), BatchCount::from(1));
        let mut dataset = Dataset::write(reader, "memory://", None).await.unwrap();
        let options = DatasetIndexRemapperOptions::default();

        assert!(options.create_remapper(&dataset).await.unwrap().is_none());

        let frag_reuse_index = build_frag_reuse_index_metadata(
            &dataset,
            None,
            FragReuseIndexDetails {
                versions: Vec::new(),
            },
            std::iter::once(0_u32).collect(),
        )
        .await
        .unwrap();
        let transaction = Transaction::new(
            dataset.manifest.version,
            Operation::CreateIndex {
                new_indices: vec![frag_reuse_index],
                removed_indices: Vec::new(),
            },
            None,
        );
        dataset
            .apply_commit(transaction, &Default::default(), &Default::default())
            .await
            .unwrap();

        let indices = dataset.load_indices().await.unwrap();
        assert_eq!(indices.len(), 1);
        assert_eq!(indices[0].name, FRAG_REUSE_INDEX_NAME);
        assert_eq!(
            indices[0].fragment_bitmap.as_ref().unwrap().len(),
            1,
            "the regression requires a bitmap-bearing system index"
        );

        let descriptions = dataset.describe_indices(None).await.unwrap();
        assert_eq!(descriptions.len(), 1);
        assert_eq!(descriptions[0].name(), FRAG_REUSE_INDEX_NAME);
        assert_eq!(descriptions[0].details().unwrap(), "{}");
        assert!(
            descriptions[0].fragment_coverage().is_none(),
            "fragment-reuse metadata does not represent data-index coverage"
        );
        assert!(options.create_remapper(&dataset).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn test_remapper_not_created_for_unknown_index_type() {
        let reader = lance_datagen::gen_batch()
            .col("id", array::step::<arrow_array::types::Int32Type>())
            .into_reader_rows(RowCount::from(1), BatchCount::from(1));
        let mut dataset = Dataset::write(reader, "memory://", None).await.unwrap();
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("id_idx".to_string()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
                false,
            )
            .await
            .unwrap();

        let current = dataset.load_indices().await.unwrap();
        let unknown = IndexMetadata {
            index_details: Some(Arc::new(prost_types::Any {
                type_url: "type.googleapis.com/example.ForeignIndexDetails".to_string(),
                value: Vec::new(),
            })),
            fragment_bitmap: None,
            ..current[0].clone()
        };
        let transaction = Transaction::new(
            dataset.manifest.version,
            Operation::CreateIndex {
                new_indices: vec![unknown],
                removed_indices: current.to_vec(),
            },
            None,
        );
        dataset
            .apply_commit(transaction, &Default::default(), &Default::default())
            .await
            .unwrap();

        assert!(dataset.load_indices().await.unwrap().is_empty());
        assert!(
            DatasetIndexRemapperOptions::default()
                .create_remapper(&dataset)
                .await
                .unwrap()
                .is_none(),
            "compaction must not migrate an index type this build cannot open"
        );
    }

    #[tokio::test]
    async fn test_remapper_only_touches_segments_with_affected_fragments() {
        let test_dir = tempfile::tempdir().unwrap();
        let test_uri = test_dir.path().to_str().unwrap();

        let reader = lance_datagen::gen_batch()
            .col("id", array::step::<arrow_array::types::Int32Type>())
            .col(
                "vector",
                array::rand_vec::<arrow_array::types::Float32Type>(16.into()),
            )
            .into_reader_rows(RowCount::from(40), BatchCount::from(2));

        let mut dataset = Dataset::write(
            reader,
            test_uri,
            Some(WriteParams {
                max_rows_per_file: 20,
                max_rows_per_group: 20,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let fragments = dataset.get_fragments();
        assert!(
            fragments.len() >= 2,
            "expected at least two fragments for this test"
        );
        let target_fragments = fragments.iter().take(2).collect::<Vec<_>>();

        let params = VectorIndexParams::ivf_flat(2, MetricType::L2);
        let first_segment_uuid = Uuid::new_v4();
        let second_segment_uuid = Uuid::new_v4();
        let built_index = dataset
            .create_index_builder(&["vector"], IndexType::Vector, &params)
            .name("vector_idx".to_string())
            .index_uuid(first_segment_uuid)
            .execute_uncommitted()
            .await
            .unwrap();
        let first_segment_dir = dataset.indices_dir().join(first_segment_uuid.to_string());
        let second_segment_dir = dataset.indices_dir().join(second_segment_uuid.to_string());
        for file_name in ["index.idx", "auxiliary.idx"] {
            dataset
                .table_state
                .storage
                .as_ref()
                .copy(
                    &first_segment_dir.clone().join(file_name),
                    &second_segment_dir.clone().join(file_name),
                )
                .await
                .unwrap();
        }

        let segments = [
            IndexMetadata {
                uuid: first_segment_uuid,
                fragment_bitmap: Some(std::iter::once(target_fragments[0].id() as u32).collect()),
                ..built_index.clone()
            },
            IndexMetadata {
                uuid: second_segment_uuid,
                fragment_bitmap: Some(std::iter::once(target_fragments[1].id() as u32).collect()),
                ..built_index
            },
        ];

        let segments = segments
            .iter()
            .map(|segment| {
                segment
                    .clone()
                    .into_index_segment()
                    .expect("test segment metadata should convert to an index segment")
            })
            .collect::<Vec<_>>();

        dataset
            .commit_existing_index_segments("vector_idx", "vector", segments)
            .await
            .unwrap();
        let committed = dataset.load_indices_by_name("vector_idx").await.unwrap();
        let committed_ids = committed
            .iter()
            .map(|segment| segment.uuid)
            .collect::<Vec<_>>();
        let unaffected_segment_id = committed
            .iter()
            .find(|segment| {
                segment
                    .fragment_bitmap
                    .as_ref()
                    .is_some_and(|bitmap| bitmap.contains(target_fragments[1].id() as u32))
            })
            .map(|segment| segment.uuid)
            .expect("expected one committed segment to cover the unaffected fragment");

        // Both files store all fragments, but metadata assigns each only one.
        // Independent remaps retain stored rows; staging remaps enforce ownership.
        for owned_fragments in [None, committed[0].fragment_bitmap.as_ref()] {
            let result = crate::index::remap::remap_index(
                &dataset,
                &committed[0].uuid,
                &RowAddrTranslator::sync(RowAddrRemap::empty()),
                owned_fragments,
            )
            .await
            .unwrap();
            let RemapResult::Remapped(remapped) = result else {
                panic!("expected a remapped segment");
            };
            let mut metadata = committed[0].clone();
            metadata.uuid = remapped.new_id;
            metadata.files = remapped.files;
            metadata.base_id = None;
            let index = dataset
                .open_vector_index_from_metadata(
                    "vector",
                    &metadata,
                    &lance_index::metrics::NoOpMetricsCollector,
                )
                .await
                .unwrap();
            let mut rows = 0;
            for partition in 0..index.ivf_model().num_partitions() {
                let mut batches = index
                    .partition_reader(
                        partition,
                        false,
                        &lance_index::metrics::NoOpMetricsCollector,
                    )
                    .await
                    .unwrap();
                while let Some(batch) = batches.try_next().await.unwrap() {
                    rows += batch.num_rows();
                }
            }
            assert_eq!(rows, if owned_fragments.is_some() { 20 } else { 80 });
        }

        let remapper = DatasetIndexRemapperOptions::default()
            .create_remapper(&dataset)
            .await
            .unwrap()
            .expect("vector index should require a remapper");
        let remapped = remapper
            .remap_indices(RowAddrRemap::empty(), &[target_fragments[0].id() as u64])
            .await
            .unwrap();

        assert_eq!(remapped.len(), 1);
        assert!(committed_ids.contains(&remapped[0].old_id));
        assert_ne!(remapped[0].old_id, unaffected_segment_id);
        assert_ne!(remapped[0].new_id, unaffected_segment_id);
    }

    /// A covered index must be withdrawn from remapping rather than remapped.
    /// No index type carries the declared payload through a remap, so a
    /// replacement would republish a covering claim its storage does not back.
    /// Withdrawal also means the legacy `index_details: None` migration path is
    /// never reached for such an index, so it cannot panic there either.
    #[tokio::test]
    async fn test_remapper_migration_path_withdraws_covered_index() {
        let reader = lance_datagen::gen_batch()
            .col("a", array::step::<arrow_array::types::Int32Type>())
            .col("b", array::step::<arrow_array::types::Int32Type>())
            .into_reader_rows(RowCount::from(20), BatchCount::from(1));
        let mut dataset = Dataset::write(reader, "memory://", None).await.unwrap();
        dataset
            .create_index(
                &["a"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
                false,
            )
            .await
            .unwrap();

        let a_id = dataset.schema().field("a").unwrap().id;
        let b_id = dataset.schema().field("b").unwrap().id;
        let current = dataset.load_indices().await.unwrap();
        let mut legacy_covered = current[0].clone();
        legacy_covered.fields = vec![a_id, b_id];
        legacy_covered.covering_fields = vec![b_id];
        // Force the legacy migration path this fix touches. A real
        // `index_details: None` entry predates every version bump too (it was
        // written before `index_details` existed at all), so `index_version`
        // must go back to 0 along with it -- otherwise `unsupported_index_version`
        // reads it as a too-new version of an unrecognized type and hides it.
        legacy_covered.index_details = None;
        legacy_covered.index_version = 0;

        let transaction = Transaction::new(
            dataset.manifest.version,
            Operation::CreateIndex {
                new_indices: vec![legacy_covered],
                removed_indices: current.to_vec(),
            },
            None,
        );
        dataset
            .apply_commit(transaction, &Default::default(), &Default::default())
            .await
            .unwrap();

        let index_uuid = dataset.load_indices().await.unwrap()[0].uuid;

        // Fully delete every row so `remap_index` returns `RemapResult::Keep`,
        // landing in the `index_details: None` migration branch this fix touches.
        let remap_to_empty = (0..dataset.count_all_rows().await.unwrap())
            .map(|i| (i as u64, None))
            .collect::<HashMap<_, _>>();
        let remapper = DatasetIndexRemapperOptions::default()
            .create_remapper(&dataset)
            .await
            .unwrap()
            .expect("a real index should require a remapper");
        let remapped = remapper
            .remap_indices(RowAddrRemap::direct(remap_to_empty), &[0])
            .await
            .unwrap();

        // Withdrawn, not remapped: no index type carries the declared payload
        // through a remap, so producing a replacement would republish a covering
        // claim its storage does not back. The original entry stays in the
        // manifest and simply stops covering the rewritten fragments.
        assert!(
            remapped.is_empty(),
            "a covered index must be withdrawn from remapping, got {remapped:?}"
        );
        let _ = index_uuid;
    }

    // Seed the cache directly: normal commits and manifest decoding already
    // reject malformed covering fields. Even an unremappable index must reach
    // the existing validation instead of being silently skipped.
    #[rstest]
    #[case::legacy_btree(BuiltinIndexType::BTree, false)]
    #[case::zonemap(BuiltinIndexType::ZoneMap, true)]
    #[tokio::test]
    async fn test_remapper_rejects_malformed_covering_fields(
        #[case] index_type: BuiltinIndexType,
        #[case] has_details: bool,
    ) {
        let reader = lance_datagen::gen_batch()
            .col("a", array::step::<arrow_array::types::Int32Type>())
            .into_reader_rows(RowCount::from(20), BatchCount::from(1));
        let mut dataset = Dataset::write(reader, "memory://", None).await.unwrap();
        dataset
            .create_index(
                &["a"],
                IndexType::Scalar,
                None,
                &ScalarIndexParams::for_builtin(index_type),
                false,
            )
            .await
            .unwrap();

        let mut indices = dataset.load_indices().await.unwrap().as_ref().clone();
        assert_eq!(indices.len(), 1);
        let index = &mut indices[0];
        if !has_details {
            // Missing details predate versioned indices; preserve that
            // legacy case alongside the current ZoneMap case.
            index.index_details = None;
            index.index_version = 0;
        }
        index.covering_fields = vec![999, 999];
        dataset.index_cache.clear().await;
        let metadata_key = crate::session::index_caches::IndexMetadataKey {
            version: dataset.version().version,
            store_identity: &dataset.table_state.storage.store_prefix,
            e_tag: dataset.table_state.manifest_location.e_tag.as_deref(),
        };
        dataset
            .index_cache
            .insert_with_key(&metadata_key, Arc::new(indices))
            .await;

        let remap_to_empty = (0..dataset.count_all_rows().await.unwrap())
            .map(|i| (i as u64, None))
            .collect::<HashMap<_, _>>();
        let remapper = DatasetIndexRemapperOptions::default()
            .create_remapper(&dataset)
            .await
            .unwrap()
            .expect("a real index should require a remapper");
        let error = remapper
            .remap_indices(RowAddrRemap::direct(remap_to_empty), &[0])
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("more than once"),
            "malformed covering must fail closed via the validator, not be \
             withdrawn as an ordinary covered index; got: {error}"
        );
    }

    #[tokio::test]
    async fn test_scalar_indices_persist_file_metadata_size_bytes() {
        use arrow_array::{Int64Array, RecordBatch, RecordBatchIterator, StringArray};
        use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
        use lance_index::scalar::InvertedIndexParams;

        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int64, false),
            ArrowField::new("text", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from((0..128i64).collect::<Vec<_>>())),
                Arc::new(StringArray::from(
                    (0..128)
                        .map(|i| format!("lance document alpha beta token{i}"))
                        .collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let mut dataset = Dataset::write(reader, "memory://scalar_meta_persist", None)
            .await
            .unwrap();

        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                Some("id_btree".to_string()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
                false,
            )
            .await
            .unwrap();
        dataset
            .create_index(
                &["id"],
                IndexType::ZoneMap,
                Some("id_zonemap".to_string()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
                false,
            )
            .await
            .unwrap();
        dataset
            .create_index(
                &["id"],
                IndexType::BloomFilter,
                Some("id_bloom".to_string()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter),
                false,
            )
            .await
            .unwrap();
        dataset
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some("text_fts".to_string()),
                &InvertedIndexParams::default(),
                false,
            )
            .await
            .unwrap();

        let indices = dataset.load_indices().await.unwrap();
        for name in ["id_btree", "id_zonemap", "id_bloom", "text_fts"] {
            let idx = indices
                .iter()
                .find(|i| i.name == name)
                .unwrap_or_else(|| panic!("missing index {name}"));
            let files = idx
                .files
                .as_ref()
                .unwrap_or_else(|| panic!("index {name} missing files"));
            assert!(!files.is_empty(), "index {name} has empty files");
            for f in files {
                let meta_size = f
                    .file_metadata_size_bytes
                    .unwrap_or_else(|| {
                        panic!(
                            "index {name} file {} missing file_metadata_size_bytes",
                            f.path
                        )
                    })
                    .get();
                assert!(
                    meta_size >= lance_file::reader::FOOTER_LEN as u64 && meta_size <= f.size_bytes,
                    "index {name} file {} invalid meta_size {meta_size} for size {}",
                    f.path,
                    f.size_bytes
                );
            }
        }
    }

    #[tokio::test]
    async fn test_fts_covering_commit_rebuild_and_single_segment_promotion_preserve_metadata_size()
    {
        use arrow_array::{Int64Array, RecordBatch, RecordBatchIterator, StringArray};
        use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
        use lance_index::progress::noop_progress;
        use lance_index::scalar::InvertedIndexParams;

        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int64, false),
            ArrowField::new("text", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from((0..64i64).collect::<Vec<_>>())),
                Arc::new(StringArray::from(
                    (0..64)
                        .map(|i| format!("covering fts document number {i}"))
                        .collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let mut dataset = Dataset::write(reader, "memory://fts_covering_meta_hints", None)
            .await
            .unwrap();

        let fts_params =
            InvertedIndexParams::default().with_covering_columns(vec!["id".to_string()]);

        let staged = dataset
            .create_index_builder(&["text"], IndexType::Inverted, &fts_params)
            .name("fts_direct".to_string())
            .fragments(vec![0])
            .execute_uncommitted()
            .await
            .unwrap();
        let staged_docs = staged
            .files
            .as_ref()
            .unwrap()
            .iter()
            .find(|f| f.path.ends_with("_docs.lance"))
            .expect("the build must emit a docs file");
        let staged_docs_hint = staged_docs
            .file_metadata_size_bytes
            .expect("staged docs file must record file_metadata_size_bytes");

        dataset
            .commit_existing_index_segments("fts_direct", "text", vec![staged])
            .await
            .unwrap();
        let direct_idx = dataset
            .load_index_by_name("fts_direct")
            .await
            .unwrap()
            .expect("fts_direct committed");
        let direct_docs = direct_idx
            .files
            .as_ref()
            .unwrap()
            .iter()
            .find(|f| f.path.starts_with("part_") && f.path.ends_with("_docs.lance"))
            .expect("direct commit must produce final part_*_docs.lance");
        assert_eq!(
            direct_docs.file_metadata_size_bytes,
            Some(staged_docs_hint),
            "direct commit must preserve the docs metadata size hint"
        );

        let rebuilt = crate::index::fts_covering::rebuild_segment(
            &dataset,
            &direct_idx,
            &[&direct_idx],
            roaring::RoaringBitmap::from_iter([0]),
            noop_progress(),
        )
        .await
        .unwrap();
        let rebuilt_docs = rebuilt
            .files
            .as_ref()
            .unwrap()
            .iter()
            .find(|f| f.path.starts_with("part_") && f.path.ends_with("_docs.lance"))
            .expect("covering rebuild must produce final part_*_docs.lance");
        let rebuilt_docs_hint = rebuilt_docs
            .file_metadata_size_bytes
            .expect("covering rebuild must preserve docs file_metadata_size_bytes");
        assert!(rebuilt_docs_hint.get() <= rebuilt_docs.size_bytes);

        let staged_single = dataset
            .create_index_builder(&["text"], IndexType::Inverted, &fts_params)
            .name("fts_promoted".to_string())
            .fragments(vec![0])
            .execute_uncommitted()
            .await
            .unwrap();
        let promoted = dataset
            .merge_existing_index_segments(vec![staged_single])
            .await
            .unwrap();
        let promoted_docs = promoted
            .files
            .as_ref()
            .unwrap()
            .iter()
            .find(|f| f.path.starts_with("part_") && f.path.ends_with("_docs.lance"))
            .expect("promoted segment must contain final part_*_docs.lance");
        let promoted_docs_hint = promoted_docs
            .file_metadata_size_bytes
            .expect("single-segment promotion must preserve docs file_metadata_size_bytes");
        for f in promoted.files.as_ref().unwrap() {
            assert!(
                f.file_metadata_size_bytes.is_some(),
                "promoted file {} should preserve file_metadata_size_bytes",
                f.path
            );
        }
        dataset
            .commit_existing_index_segments("fts_promoted", "text", vec![promoted.clone()])
            .await
            .unwrap();
        let committed_promoted = dataset
            .load_index_by_name("fts_promoted")
            .await
            .unwrap()
            .expect("fts_promoted committed");
        let committed_docs = committed_promoted
            .files
            .as_ref()
            .unwrap()
            .iter()
            .find(|f| f.path == promoted_docs.path)
            .expect("committed manifest must include promoted docs file");
        assert_eq!(
            committed_docs.file_metadata_size_bytes,
            Some(promoted_docs_hint)
        );

        let mut stripped = dataset
            .merge_existing_index_segments(vec![promoted.clone()])
            .await
            .unwrap();
        assert_eq!(stripped.files, promoted.files);

        // A listing cannot recover metadata sizes absent from the input.
        if let Some(files) = stripped.files.as_mut() {
            for f in files {
                f.file_metadata_size_bytes = None;
            }
        }
        let promoted_stripped = dataset
            .merge_existing_index_segments(vec![stripped])
            .await
            .unwrap();
        for f in promoted_stripped.files.as_ref().unwrap() {
            assert_eq!(
                f.file_metadata_size_bytes, None,
                "list-only promoted file {} without input hint must remain None",
                f.path
            );
        }

        // Commit takes the file size from storage, ignoring a stale input hint.
        let mut stale_staged = dataset
            .create_index_builder(&["text"], IndexType::Inverted, &fts_params)
            .name("fts_stale_size".to_string())
            .fragments(vec![0])
            .execute_uncommitted()
            .await
            .unwrap();
        let meta_entry = stale_staged
            .files
            .as_mut()
            .unwrap()
            .iter_mut()
            .find(|f| f.path == lance_index::scalar::inverted::METADATA_FILE)
            .expect("the build must emit metadata.lance");
        let actual_size = meta_entry.size_bytes;
        meta_entry.size_bytes -= 1;
        dataset
            .commit_existing_index_segments("fts_stale_size", "text", vec![stale_staged])
            .await
            .unwrap();
        let stale_committed = dataset
            .load_index_by_name("fts_stale_size")
            .await
            .unwrap()
            .expect("fts_stale_size committed despite stale staged size_bytes");
        let files = stale_committed.files.unwrap();
        assert!(files.iter().any(|f| f.path.ends_with("_docs.lance")));
        let metadata = files
            .iter()
            .find(|f| f.path == lance_index::scalar::inverted::METADATA_FILE)
            .unwrap();
        assert_eq!(metadata.size_bytes, actual_size);
    }

    #[test]
    fn test_compaction_remap_concurrency_and_payload_budget() {
        use lance_table::format::IndexFile;

        // Under constrained cgroups (< 2 GiB), segment remap must stay sequential (1)
        // regardless of object-store io_parallelism.
        assert_eq!(
            compaction_remap_concurrency_for_limit(64, Some(192 * 1024 * 1024)),
            1
        );
        assert_eq!(
            compaction_remap_concurrency_for_limit(64, Some(1024 * 1024 * 1024)),
            1
        );
        // Under unconstrained memory (>= 2 GiB or no cgroup cap), honor bounded parallelism.
        assert_eq!(
            compaction_remap_concurrency_for_limit(64, None),
            COMPACTION_REMAP_MAX_CONCURRENCY
        );
        assert_eq!(
            compaction_remap_concurrency_for_limit(64, Some(4 * 1024 * 1024 * 1024)),
            COMPACTION_REMAP_MAX_CONCURRENCY
        );
        assert_eq!(compaction_remap_concurrency_for_limit(2, None), 2);

        let make_seg = |files: Option<Vec<IndexFile>>| IndexMetadata {
            uuid: Uuid::new_v4(),
            name: "vec_idx".to_string(),
            fields: vec![1],
            dataset_version: 1,
            fragment_bitmap: None,
            index_details: None,
            index_version: 0,
            created_at: None,
            base_id: None,
            files,
            minor_version: 0,
            local_fragment_aliases: Default::default(),
            covering_fields: vec![],
            clustering_id: None,
            metadata: Default::default(),
            column_group_id: None,
            content_digest: None,
        };

        // Payload-heavy segment: tiny index.idx (16 KiB) + large auxiliary.idx (32 MiB)
        // must clamp to the entire semaphore budget so remaps run exclusively.
        let payload_heavy = make_seg(Some(vec![
            IndexFile {
                path: INDEX_FILE_NAME.to_string(),
                size_bytes: 16 * 1024,
                file_metadata_size_bytes: None,
                digest: None,
            },
            IndexFile {
                path: INDEX_AUXILIARY_FILE_NAME.to_string(),
                size_bytes: 32 * 1024 * 1024,
                file_metadata_size_bytes: None,
                digest: None,
            },
        ]));
        assert_eq!(
            estimate_remap_segment_kib(&payload_heavy),
            COMPACTION_REMAP_BUDGET_KIB
        );

        // Small segment: index.idx (786 KiB) + auxiliary.idx (55 KiB) -> 896 KiB,
        // allowing full 8-way concurrency under the 24 MiB budget.
        let small = make_seg(Some(vec![
            IndexFile {
                path: INDEX_FILE_NAME.to_string(),
                size_bytes: 786 * 1024,
                file_metadata_size_bytes: None,
                digest: None,
            },
            IndexFile {
                path: INDEX_AUXILIARY_FILE_NAME.to_string(),
                size_bytes: 55 * 1024,
                file_metadata_size_bytes: None,
                digest: None,
            },
        ]));
        assert_eq!(estimate_remap_segment_kib(&small), 786 + 2 * 55);

        // Missing files or missing auxiliary.idx falls back conservatively.
        let unknown_all = make_seg(None);
        assert_eq!(
            estimate_remap_segment_kib(&unknown_all),
            COMPACTION_REMAP_UNKNOWN_SEGMENT_KIB
        );
        let missing_aux = make_seg(Some(vec![IndexFile {
            path: INDEX_FILE_NAME.to_string(),
            size_bytes: 16 * 1024,
            file_metadata_size_bytes: None,
            digest: None,
        }]));
        assert_eq!(
            estimate_remap_segment_kib(&missing_aux),
            16 + COMPACTION_REMAP_UNKNOWN_SEGMENT_KIB
        );
    }
}
