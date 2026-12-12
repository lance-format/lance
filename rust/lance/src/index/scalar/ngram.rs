// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use datafusion::physical_plan::SendableRecordBatchStream;
use lance_index::frag_reuse::CompactFragReuseIndexHandle;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::pb::{JsonIndexDetails, JsonTargetDataType};
use lance_index::progress::NoopIndexBuildProgress;
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::ngram::{NGramIndex, ngram_ascii_folding_policy_for_version};
use lance_index::scalar::{
    BuiltinIndexType, CreatedIndex, IndexStore, OldIndexDataFilter, RowIdRemapper,
    ScalarIndexParams,
};
use lance_table::format::{IndexDetailsType, IndexMetadata};
use lance_tokenizer::AsciiFoldingPolicy;
use prost::Message;
use uuid::Uuid;

use super::segment_merge::SegmentMerge;
use crate::{
    Dataset, Error, Result, dataset::index::LanceIndexStoreExt,
    index::loading::DatasetIndexInternalExt,
};

async fn collect_ngram_segment_stores(
    dataset: &Dataset,
    segments: &[IndexMetadata],
) -> Result<Vec<Arc<dyn IndexStore>>> {
    let mut stores: Vec<Arc<dyn IndexStore>> = Vec::with_capacity(segments.len());
    for segment in segments {
        let store = LanceIndexStore::from_dataset_for_existing(dataset, segment).await?;
        stores.push(Arc::new(store));
    }
    Ok(stores)
}

/// The ASCII folding algorithm an NGram segment, or the NGram target of a
/// JSON segment, folds with: the one its format version selects (for a JSON
/// segment, its target's version).
fn segment_ascii_folding_policy(segment: &IndexMetadata) -> Result<AsciiFoldingPolicy> {
    if let Some(details) = segment.index_details.as_deref()
        && IndexDetailsType::from_url(&details.type_url) == Some(IndexDetailsType::Json)
    {
        let json = JsonIndexDetails::decode(details.value.as_slice())?;
        return Ok(ngram_ascii_folding_policy_for_version(
            json.target_index_version
                .unwrap_or(lance_index::scalar::ngram::NGRAM_ROW_ID_DOMAIN_VERSION),
        ));
    }
    Ok(ngram_ascii_folding_policy_for_version(
        u32::try_from(segment.index_version).unwrap_or(0),
    ))
}

/// The ASCII folding algorithm every one of `segments` shares. Segments at
/// versions that select different algorithms hold different trigrams for the
/// same text, so a merge of them is refused rather than mixing the two.
fn shared_segment_ascii_folding_policy(segments: &[&IndexMetadata]) -> Result<AsciiFoldingPolicy> {
    let mut shared = None;
    for segment in segments {
        let policy = segment_ascii_folding_policy(segment)?;
        match shared {
            None => shared = Some((policy, segment)),
            Some((first, first_segment)) if first != policy => {
                return Err(Error::invalid_input(format!(
                    "NGram segments {} and {} fold with different ASCII folding algorithms \
                     (their format versions differ) and cannot be merged",
                    first_segment.uuid, segment.uuid,
                )));
            }
            Some(_) => {}
        }
    }
    Ok(shared.map_or(AsciiFoldingPolicy::Historical, |(policy, _)| policy))
}

/// Merge one caller-defined group of source NGram segments into a single segment.
///
/// Also returns whether the segment was built from the dataset's rows.
pub(in crate::index) async fn merge_segments(
    dataset: &Dataset,
    segments: Vec<IndexMetadata>,
    staged: Option<&crate::index::frag_reuse::StagedRemappingPlans>,
) -> Result<(IndexMetadata, bool)> {
    let merge = SegmentMerge::new(dataset, "NGram", &segments)?;
    let field_path = merge.field_path();
    let json_details = segments[0].index_details.as_deref().filter(|details| {
        IndexDetailsType::from_url(&details.type_url) == Some(IndexDetailsType::Json)
    });

    // The segments share one folding algorithm, so any of their versions
    // selects it for the rebuilt segment.
    shared_segment_ascii_folding_policy(merge.segments())?;
    let compatible_index_version = merge.segments()[0].index_version as u32;
    let frag_reuse_index = dataset.open_frag_reuse_index(&NoOpMetricsCollector).await?;
    let has_retired_coverage = merge.segments().iter().any(|segment| {
        segment
            .deleted_fragment_bitmap(&dataset.table_state.fragment_bitmap)
            .is_some_and(|retired| !retired.is_empty())
    });
    let requires_rebuild = frag_reuse_index.as_ref().is_some_and(|frag_reuse_index| {
        crate::index::append::fragment_reuse_affects_segments(
            frag_reuse_index,
            merge.segments().iter().copied(),
        )
    });
    if has_retired_coverage && !requires_rebuild {
        return Err(Error::invalid_input(
            "NGram merge_segments: source segments cover retired fragments but no applicable \
             fragment-reuse mapping is available; rebuild the affected segments from the current \
             dataset"
                .to_string(),
        ));
    }
    let (new_uuid, created_index, dataset_version, fragment_bitmap) = if requires_rebuild {
        let mut fragment_bitmap = merge.stored_coverage_union()?;
        frag_reuse_index
            .as_ref()
            .expect("requires_rebuild implies a fragment-reuse index")
            .remap_fragment_bitmap(&mut fragment_bitmap)?;
        fragment_bitmap &= dataset.table_state.fragment_bitmap.as_ref();
        let new_uuid = Uuid::new_v4();
        let params = if let Some(details) = json_details {
            let details = JsonIndexDetails::decode(details.value.as_slice())?;
            // NGram has no persisted training parameters; a JSON target
            // keeps the historical folding algorithm. JSON strings
            // train it as Utf8, including wrappers that predate the type field.
            if !matches!(
                JsonTargetDataType::try_from(details.target_data_type),
                Ok(JsonTargetDataType::Unspecified | JsonTargetDataType::Utf8)
            ) {
                return Err(Error::invalid_input(format!(
                    "Cannot rebuild JSON NGram segment {} for path '{}': unexpected target type {}",
                    segments[0].uuid, details.path, details.target_data_type,
                )));
            }
            ScalarIndexParams::new("json".into()).with_params(&serde_json::json!({
                "path": details.path,
                "target_index_type": "ngram",
                "target_data_type": "Utf8",
            }))
        } else {
            // The rebuilt segment is told the version of the segments it
            // replaces, so it keeps their folding algorithm.
            ScalarIndexParams::for_builtin(BuiltinIndexType::NGram)
        };
        (
            new_uuid,
            super::build_scalar_index(
                dataset,
                field_path,
                new_uuid,
                &params,
                true,
                Some(fragment_bitmap.iter().collect()),
                None,
                Arc::new(NoopIndexBuildProgress),
                Some(compatible_index_version),
            )
            .await?,
            dataset.manifest.version,
            fragment_bitmap,
        )
    } else {
        // `open_and_merge_segments` refuses a row-id-domain segment on a
        // stable-row-id dataset, and without stable row ids the two domains
        // coincide, so the filters can always be address-domain.
        let (fragment_bitmap, old_data_filters) =
            merge.per_segment_filters(dataset, staged, true).await?;
        let (new_uuid, new_store) = merge.new_store(dataset)?;
        let created = if json_details.is_some() {
            super::json::open_and_merge_segments(
                dataset,
                field_path,
                merge.segments(),
                None,
                &new_store,
                &old_data_filters,
                staged,
            )
            .await?
        } else {
            open_and_merge_segments(
                dataset,
                merge.segments(),
                None,
                &new_store,
                &old_data_filters,
                staged,
            )
            .await?
        };
        (
            new_uuid,
            super::BuiltScalarIndex::from_created(created, &new_store),
            merge.dataset_version(),
            fragment_bitmap,
        )
    };

    Ok((
        merge.build_metadata(new_uuid, dataset_version, fragment_bitmap, created_index),
        requires_rebuild,
    ))
}

/// Merge the given NGram segments with optional newly appended data into a single
/// canonical segment. Pass `None` for `new_data` for a pure consolidation.
pub(in crate::index) async fn open_and_merge_segments(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    new_data: Option<SendableRecordBatchStream>,
    new_store: &LanceIndexStore,
    old_data_filters: &[Option<OldIndexDataFilter>],
    staged: Option<&crate::index::frag_reuse::StagedRemappingPlans>,
) -> Result<CreatedIndex> {
    // The NGram merge reads its sources' spill files directly and translates
    // them through the synchronous v0 remapper only; a tagged history has no
    // such remapper, so a segment whose rows need translation would be merged
    // with stale addresses against filters expressed in the translated
    // domain. Refuse instead of silently emptying the merge; the segment
    // keeps translating at query time and a rebuild catches it up.
    if crate::index::append::tagged_segment_coverage(dataset, segments, staged)
        .await?
        .is_some()
        && let Some(segment) = segments.iter().find(|segment| {
            use crate::index::frag_reuse::SegmentRemappingPlan;
            match staged.and_then(|plans| plans.get(&segment.uuid)) {
                // A staged segment's bitmap already holds its planned live
                // coverage; the plan says whether its rows translate.
                Some(SegmentRemappingPlan::Translate { .. }) => true,
                Some(_) => false,
                None => segment.fragment_bitmap.as_ref().is_none_or(|bitmap| {
                    !bitmap.is_subset(dataset.table_state.fragment_bitmap.as_ref())
                }),
            }
        })
    {
        return Err(Error::not_supported(format!(
            "NGram segment {} needs address translation under the tagged fragment reuse \
             history and cannot be merged; rebuild the index instead",
            segment.uuid
        )));
    }
    let results_are_row_addresses = super::shared_segment_domain(dataset, "NGram", segments)?;
    let ascii_folding_policy = shared_segment_ascii_folding_policy(segments)?;
    let segments = segments.iter().map(|&s| s.clone()).collect::<Vec<_>>();
    let segment_stores = collect_ngram_segment_stores(dataset, &segments).await?;
    let frag_reuse_index = dataset.open_frag_reuse_index(&NoOpMetricsCollector).await?;
    let frag_reuse_index = frag_reuse_index
        .map(|index| Arc::new(CompactFragReuseIndexHandle(index)) as Arc<dyn RowIdRemapper>);
    let remappers = segments
        .iter()
        .map(|segment| {
            crate::index::local_fragment_aliases::LocalFragmentRemapper::compose(
                segment,
                frag_reuse_index.clone(),
            )
        })
        .collect::<Vec<_>>();
    NGramIndex::merge_segments_with_remappers(
        &segment_stores,
        new_data,
        new_store,
        old_data_filters,
        &remappers,
        results_are_row_addresses,
        ascii_folding_policy,
    )
    .await
}
