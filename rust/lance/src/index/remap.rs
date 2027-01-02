// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Streaming remapping of one committed index during data rewrites.

// These helpers stay crate-visible so callers do not depend on private parameter types.
#![allow(clippy::redundant_pub_crate)]

use super::field_dependencies::input_field_ids;

use std::sync::Arc;

use arrow_array::RecordBatch;
use datafusion::error::DataFusionError;
use datafusion_physical_plan::SendableRecordBatchStream;
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use lance_core::ROW_ADDR;
use lance_core::utils::address::RowAddress;
use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_index::pbold::InvertedIndexDetails;
use lance_index::scalar::inverted::{
    INVERTED_ROW_ADDR_DOMAIN_VERSION, InvertedIndexPlugin, is_inverted_details_type,
};
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::registry::{TrainingCriteria, TrainingOrdering};
use lance_index::scalar::{RowAddrTranslator, materialize_remap};
use lance_index::{IndexType, metrics::NoOpMetricsCollector, progress::NoopIndexBuildProgress};
use prost::Message;
use roaring::RoaringBitmap;
use uuid::Uuid;

use crate::dataset::index::LanceIndexStoreExt;
use crate::dataset::optimize::RemappedIndex;
use crate::dataset::optimize::remapping::RemapResult;
use crate::index::DatasetIndexExt;
use crate::index::frag_reuse;
use crate::index::local_fragment_aliases::prepend_fragment_aliases;
use crate::index::scalar::{
    IndexDetails, TrainingScanOptions, fetch_index_details, load_training_data,
};
use crate::index::vector::bounded_partition_stream::SharedDecodedBudget;
use crate::index::vector::details::vector_index_details_default;
use crate::index::vector::remap_vector_index_with_opened_and_budget;
use crate::{Dataset, Error, Result};

/// Rewrite a training scan's `_rowaddr` column through `mapping`, dropping the
/// rows it deletes.
///
/// A rebuild during a rewrite scans the dataset as it stands *before* the
/// commit, so its addresses are the ones the rewrite is about to retire.
/// Training on them directly would publish an index whose postings point at
/// fragments the commit removes -- queries would find nothing and report no
/// error. `mapping` is the same old-to-new address map the in-place remap
/// path applies, so running the scan through it puts the rebuilt segment in
/// the committed snapshot's address space.
fn remap_training_stream(
    stream: SendableRecordBatchStream,
    mapping: Arc<RowAddrRemap>,
) -> SendableRecordBatchStream {
    use arrow_array::cast::AsArray;
    use arrow_array::types::UInt64Type;
    use arrow_array::{BooleanArray, UInt64Array};
    use futures::StreamExt;

    let schema = stream.schema();
    let mapped = stream.map(move |batch| {
        let batch = batch?;
        let Some(column) = batch.column_by_name(ROW_ADDR) else {
            return Err(DataFusionError::Execution(format!(
                "a rebuild during a rewrite needs `{ROW_ADDR}` to translate its scan, but the \
                 training data does not carry it"
            )));
        };
        let mut addrs = column
            .as_primitive_opt::<UInt64Type>()
            .ok_or_else(|| DataFusionError::Execution(format!("`{ROW_ADDR}` is not a u64 column")))?
            .iter()
            .collect::<Vec<_>>();
        mapping.remap_in_place(&mut addrs);
        let keep = BooleanArray::from_iter(addrs.iter().map(|addr| Some(addr.is_some())));
        let translated: UInt64Array = addrs.into_iter().flatten().collect();
        let batch = arrow::compute::filter_record_batch(&batch, &keep)?;
        let index = batch.schema().index_of(ROW_ADDR)?;
        let mut columns = batch.columns().to_vec();
        columns[index] = Arc::new(translated);
        Ok(RecordBatch::try_new(batch.schema(), columns)?)
    });
    Box::pin(RecordBatchStreamAdapter::new(schema, mapped))
}

/// Addresses checked per translation while deciding whether a remap deletes
/// every indexed row; the check stops at the first surviving row.
const REMAP_DELETE_CHECK_BATCH: u32 = 64 * 1024;

async fn remap_deletes_all_indexed_rows(
    dataset: &Dataset,
    indexed_fragments: &RoaringBitmap,
    row_id_map: &RowAddrTranslator,
) -> Result<bool> {
    for fragment_id in indexed_fragments.iter() {
        let Some(fragment) = dataset.load_file_fragment(fragment_id as usize).await? else {
            return Ok(false);
        };
        let Some(physical_rows) = fragment.metadata().physical_rows else {
            // Legacy fragments may not record their physical row count, so the
            // remap cannot prove that every possible address was deleted.
            return Ok(false);
        };
        let Ok(physical_rows) = u32::try_from(physical_rows) else {
            return Ok(false);
        };
        for start in (0..physical_rows).step_by(REMAP_DELETE_CHECK_BATCH as usize) {
            let end = start
                .saturating_add(REMAP_DELETE_CHECK_BATCH)
                .min(physical_rows);
            let addrs: Vec<u64> = (start..end)
                .map(|offset| u64::from(RowAddress::new_from_parts(fragment_id, offset)))
                .collect();
            if row_id_map
                .remap_row_addrs(&addrs)
                .await?
                .iter()
                .any(|row| row.is_some())
            {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Restrict rows to `owned_fragments` only for sources of a staging merge,
/// before translating their addresses. Independent and deferred remaps pass None.
pub(crate) async fn remap_index(
    dataset: &Dataset,
    index_id: &Uuid,
    row_id_map: &RowAddrTranslator,
    owned_fragments: Option<&RoaringBitmap>,
) -> Result<RemapResult> {
    remap_index_with_budget(dataset, index_id, row_id_map, owned_fragments, None).await
}

pub(crate) async fn remap_index_with_budget(
    dataset: &Dataset,
    index_id: &Uuid,
    row_id_map: &RowAddrTranslator,
    owned_fragments: Option<&RoaringBitmap>,
    shared_budget: Option<Arc<SharedDecodedBudget>>,
) -> Result<RemapResult> {
    lance_index::resources::admission::check_unscoped_index_build("index remap")?;
    // A remap is maintenance: a segment the tagged reader excludes from the
    // listing is still reachable here (its caller decided whether to touch
    // it), so the metadata comes from the maintenance lookup.
    let matched = dataset
        .load_index_with_purpose(index_id, frag_reuse::OpenPurpose::Maintenance)
        .await?
        .ok_or_else(|| Error::index(format!("Index with id {} does not exist", index_id)))?;
    let matched = &matched;

    // Corrupt metadata fails closed before anything else: a declaration that
    // breaks the covering rules cannot be reasoned about at all, and the
    // withdrawal below would otherwise swallow it as an ordinary covered index.
    matched.validate_covering_fields()?;

    // A remap can preserve stored values only for index layouts that define
    // how the surviving row selection applies to their physical columns.
    if !matched.covering_fields.is_empty() && super::fts_covering::stored_fields(matched).is_none()
    {
        log::warn!(
            "Index '{}' cannot carry fields {:?} through a remap",
            matched.name,
            matched.covering_fields
        );
        return Ok(RemapResult::Drop);
    }

    // Additional dependency fields do not make an index composite. Remapping
    // still requires one operational input after resolving the plugin declaration.
    // A declaration that does not resolve is withdrawn like an index that cannot
    // be opened below, rather than blocking compaction of the whole table.
    let input_fields = match input_field_ids(matched) {
        Ok(fields) => fields,
        Err(error) => {
            log::warn!(
                "Index '{}' cannot be used: {error}, so it is not remapped. Rebuild the index.",
                matched.name,
            );
            return Ok(RemapResult::Drop);
        }
    };
    if input_fields.len() > 1 {
        return Err(Error::index(format!(
            "Remapping index '{}' is not supported: it has {} keyed fields {:?}; \
             only one keyed field is supported",
            matched.name,
            input_fields.len(),
            input_fields,
        )));
    }

    // `matched` omits full-text coverage that could not be verified for queries.
    // The rewrite moves the claim as listed, so its rows decide whether any
    // postings still need new addresses.
    let listed = dataset.load_indices().await?;
    let claimed_fragments = listed
        .iter()
        .find(|index| index.uuid == *index_id)
        .unwrap_or(matched)
        .fragment_bitmap
        .as_ref();
    if let Some(fragments) = claimed_fragments
        && remap_deletes_all_indexed_rows(dataset, fragments, row_id_map).await?
    {
        // If remap deleted all rows, we can just return the same index ID.
        // This can happen if there is a bug where the index is covering empty
        // fragment that haven't been cleaned up. They should be cleaned up
        // outside of this function.
        return Ok(RemapResult::Keep(*index_id));
    }

    let field_id = matched
        .fields
        .first()
        .expect("An index existed with no fields");
    let field_path = dataset.schema().field_path(*field_id)?;

    let new_id = Uuid::new_v4();

    let created_index = if dataset.is_vector_index_segment(matched).await? {
        // Open once without admitting IVF state, partitions, or file metadata
        // into foreground query caches (and without promoting disk-tier cache
        // entries), so remapping many segments stays bounded in memory.
        let old_index = match dataset
            .open_vector_index_without_cache_admission(&field_path, matched, &NoOpMetricsCollector)
            .await
        {
            Ok(index) => index,
            Err(e @ Error::NotSupported { .. }) => {
                log::warn!(
                    "Cannot open index '{}' on '{}': {}, so it is not remapped. Rebuild the index.",
                    index_id,
                    field_path,
                    e
                );
                return Ok(RemapResult::Drop);
            }
            Err(e) => return Err(e),
        };
        let index_version = u32::try_from(matched.index_version).map_err(|_| {
            Error::index(format!(
                "Invalid vector index version {} on index {}",
                matched.index_version, matched.name
            ))
        })?;
        let files = remap_vector_index_with_opened_and_budget(
            Arc::new(dataset.clone()),
            &field_path,
            index_id,
            &new_id,
            matched,
            old_index,
            row_id_map,
            owned_fragments,
            shared_budget,
        )
        .await?;

        (
            // A remap keeps the IVF model, quantizer and sub-index; only row
            // addresses change, so the details carry over.
            matched
                .index_details
                .as_deref()
                .cloned()
                .unwrap_or_else(vector_index_details_default),
            index_version,
            files,
        )
    } else {
        // Open once without admitting scalar partitions or dictionaries into
        // foreground query caches, avoiding redundant double opens and keeping
        // multi-segment remap bounded in memory.
        let scalar_index = match super::scalar::open_scalar_index_without_cache_admission(
            dataset,
            &field_path,
            matched,
            &NoOpMetricsCollector,
        )
        .await
        {
            Ok(index) => index,
            Err(e @ Error::NotSupported { .. }) => {
                log::warn!(
                    "Cannot open index '{}' on '{}': {}, so it is not remapped. Rebuild the index.",
                    index_id,
                    field_path,
                    e
                );
                return Ok(RemapResult::Drop);
            }
            Err(e) => return Err(e),
        };

        match scalar_index.index_type() {
            it if it.is_scalar() => {
                let new_store = LanceIndexStore::from_dataset_for_new(dataset, &new_id)?;

                // Keep the deprecated instance-level check for external indexes
                // written before ScalarIndexPlugin::can_remap existed. The plugin
                // capability below covers built-ins and new implementations.
                #[allow(deprecated)]
                if !scalar_index.can_remap() {
                    return Ok(RemapResult::Drop);
                }
                let details = fetch_index_details(dataset, &field_path, matched).await?;
                if !IndexDetails(details.clone())
                    .get_plugin()?
                    .can_remap(details.as_ref())?
                {
                    return Ok(RemapResult::Drop);
                }

                let created = match scalar_index.index_type() {
                    IndexType::Inverted => {
                        let inverted_index = scalar_index
                            .as_any()
                            .downcast_ref::<lance_index::scalar::inverted::InvertedIndex>()
                            .ok_or(Error::index("expected inverted index".to_string()))?;
                        if inverted_index.is_legacy() && !matched.covering_fields.is_empty() {
                            // Legacy documents have no physical carried-column contract.
                            return Ok(RemapResult::Drop);
                        }
                        if inverted_index.is_legacy() {
                            log::warn!(
                                "reindex because of legacy format, index_type: {}, index_id: {}, field: {}",
                                scalar_index.index_type(),
                                index_id,
                                field_path
                            );
                            // An FTS segment trains from row addresses whatever
                            // domain it is committed in, so the scan has to carry
                            // them -- without this the rebuilt segment would have
                            // no identity column at all. The version follows the
                            // dataset the same way `build_scalar_index` picks it:
                            // row-address domain under stable row ids, and
                            // otherwise the pre-migration version, where a row id
                            // and a row address are the same value.
                            let index_version = if dataset.manifest.uses_stable_row_ids() {
                                INVERTED_ROW_ADDR_DOMAIN_VERSION
                            } else {
                                InvertedIndexPlugin::legacy_index_version(inverted_index.params())
                            };
                            let training_data = load_training_data(
                                dataset,
                                &field_path,
                                &TrainingCriteria::new(TrainingOrdering::None).with_row_addr(),
                                None,
                                true, // Legacy reindexing should always train
                                None,
                                TrainingScanOptions::default(),
                            )
                            .await?;
                            // The scan above reads the dataset this rewrite is
                            // about to replace, so its addresses have to be moved
                            // into the committed snapshot's space before they are
                            // indexed (see `remap_training_stream`).
                            let mapping = match row_id_map {
                                RowAddrTranslator::Sync(mapping) => mapping.clone(),
                                RowAddrTranslator::Batch(remapper) => Arc::new(
                                    materialize_remap(
                                        remapper.as_ref(),
                                        scalar_index.stored_fragments().as_ref(),
                                    )
                                    .await?,
                                ),
                                other => {
                                    return Err(Error::index(format!(
                                        "rebuilding a legacy full-text index during a rewrite does \
                                         not support the {other:?} translator; rebuild the index"
                                    )));
                                }
                            };
                            let training_data = remap_training_stream(training_data, mapping);
                            InvertedIndexPlugin::train_inverted_index_at_version(
                                training_data,
                                &new_store,
                                inverted_index.params().clone(),
                                Arc::new(NoopIndexBuildProgress),
                                index_version,
                            )
                            .await?
                        } else {
                            let source_missing_pfv =
                                super::scalar::inverted::raw_inverted_details_missing_posting_format_version(
                                    matched,
                                )?;
                            if super::scalar::inverted::is_legacy_pre_frostem_stemmed_segment(
                                dataset,
                                &field_path,
                                matched,
                            )
                            .await?
                            {
                                log::warn!(
                                    "Remapping pre-Lance-11 (rust-stemmers / Snowball 2) stemmed \
                                     FTS index '{}' (segment {}, column '{}') without \
                                     re-tokenizing postings; run optimize_indices() or \
                                     create_index(..., replace=True) to rebuild with frostem \
                                     (Snowball 3).",
                                    matched.name,
                                    matched.uuid,
                                    field_path,
                                );
                            }
                            let row_id_map =
                                prepend_fragment_aliases(dataset, matched, row_id_map).await?;
                            let mut created = inverted_index
                                .remap_with_columns(
                                    row_id_map.as_ref().as_ref(),
                                    &new_store,
                                    &matched.covering_fields,
                                )
                                .await?;
                            if source_missing_pfv
                                && is_inverted_details_type(&created.index_details.type_url)
                            {
                                let mut details = InvertedIndexDetails::decode(
                                    created.index_details.value.as_slice(),
                                )
                                .map_err(|err| {
                                    Error::io(format!(
                                        "failed to decode remapped InvertedIndexDetails payload: {err}"
                                    ))
                                })?;
                                super::scalar::inverted::maybe_preserve_legacy_posting_format_provenance(
                                    source_missing_pfv,
                                    created.index_version as i32,
                                    &mut details,
                                );
                                created.index_details = prost_types::Any::from_msg(&details)
                                    .map_err(|err| {
                                        Error::io(format!(
                                            "failed to encode remapped InvertedIndexDetails payload: {err}"
                                        ))
                                    })?;
                            }
                            created
                        }
                    }
                    // BitmapIndex::remap_index_map (also used by LabelList),
                    // FMIndexScalarIndex::remap_partition (via row_addresses),
                    // and MinHashLshIndex::remap_with (via RowIdTransform::apply)
                    // all read rows through the remapper installed at open
                    // (including local_fragment_aliases). Unwrap JsonIndex so
                    // JSON-wrapped targets get the same single-application rule.
                    _ if matches!(
                        scalar_index
                            .as_any()
                            .downcast_ref::<lance_index::scalar::json::JsonIndex>()
                            .map_or_else(
                                || scalar_index.index_type(),
                                |json| json.target_index().index_type(),
                            ),
                        IndexType::Bitmap
                            | IndexType::LabelList
                            | IndexType::Fm
                            | IndexType::MinHashLsh
                    ) =>
                    {
                        scalar_index.remap_streaming(row_id_map, &new_store).await?
                    }
                    _ => {
                        let row_id_map =
                            prepend_fragment_aliases(dataset, matched, row_id_map).await?;
                        scalar_index
                            .remap_streaming(row_id_map.as_ref(), &new_store)
                            .await?
                    }
                };
                (
                    created.index_details,
                    created.index_version,
                    new_store.enrich_table_index_files(created.files),
                )
            }
            _ => {
                return Err(Error::index(format!(
                    "Index type {} is not supported",
                    scalar_index.index_type()
                )));
            }
        }
    };

    let (index_details, index_version, files) = created_index;
    Ok(RemapResult::Remapped(RemappedIndex {
        old_id: *index_id,
        new_id,
        index_details,
        index_version,
        files: Some(files),
        minor_version: super::segment::merged_minor_version([matched]),
    }))
}

#[cfg(test)]
mod tests;
