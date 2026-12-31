// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

#[cfg(test)]
use std::collections::HashMap;
use std::sync::Arc;
#[cfg(test)]
use std::sync::{LazyLock, Mutex};

use futures::{StreamExt, stream};
use lance_core::{Error, Result};
use lance_index::{metrics::NoOpMetricsCollector, optimize::OptimizeOptions, vector::VectorIndex};
use lance_table::format::IndexMetadata;
use uuid::Uuid;

use crate::{
    Dataset,
    index::{
        frag_reuse::{
            CompatibilityFriSession, OpenPurpose, fri_cache_id, open_row_id_remapping_with_session,
        },
        loading::LegacyVectorIndexCacheKey,
        vector::ivf::{
            IVFIndex, PlanningModelByteBudget, SteadyStateRebalance,
            SteadyStateRebalanceAccumulator, VectorQuerySummary, VectorSegmentCompatibility,
            VectorSegmentModelRef, check_legacy_segment_readable,
            inspect_vector_segment_planning_model, inspect_vector_segment_query_summary,
            validate_vector_query_summary_against_first, vector_models_match,
            vector_models_share_merge_model,
        },
    },
};

#[cfg(test)]
static FALLBACK_INSPECTION_OPENS: LazyLock<Mutex<HashMap<Uuid, usize>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

#[cfg(test)]
pub(super) fn fallback_inspection_opens_for_uuid(uuid: &Uuid) -> usize {
    FALLBACK_INSPECTION_OPENS
        .lock()
        .unwrap()
        .get(uuid)
        .copied()
        .unwrap_or(0)
}

/// Validate per-segment maintenance metadata preconditions (no provisional
/// fragment aliases and valid FRI maintenance remapping plan) without opening
/// any physical vector index files, returning the resolved v0 FRI cache ID
/// (if any) so legacy cache probes use the exact FRI-scoped key.
///
/// Callers inspecting multiple segments on the same snapshot should pass a
/// shared [`CompatibilityFriSession`] so a cold v1 FRI snapshot builds its
/// snapshot-wide plan once without admitting into `dataset.index_cache`.
pub(super) async fn validate_maintenance_segment_metadata(
    dataset: &Dataset,
    segment: &IndexMetadata,
    fri_session: Option<&CompatibilityFriSession>,
) -> Result<Option<Uuid>> {
    if !segment.local_fragment_aliases.is_empty() {
        return Err(Error::not_supported(format!(
            "Vector segment {} stores provisional fragment ids",
            segment.uuid
        )));
    }
    let resolved = dataset
        .index_cache
        .without_admission(open_row_id_remapping_with_session(
            dataset,
            segment,
            None,
            OpenPurpose::Maintenance,
            &NoOpMetricsCollector,
            fri_session,
        ))
        .await?;
    Ok(fri_cache_id(&resolved).copied())
}

/// Open a single vector segment for throwaway Tier-2 fallback inspection
/// without admitting into `index_cache` or `metadata_cache` and without
/// promoting entries from a persistent/tiered cache backend.
///
/// Reuses an already RAM-resident legacy index entry (exact FRI-scoped key) to
/// avoid redundant store reads when warm, and delegates all cold or modern
/// fallback opens to
/// [`Dataset::open_vector_index_from_metadata_for_inspection_in_session`].
pub(super) async fn open_vector_segment_for_fallback_inspection(
    dataset: &Dataset,
    field_path: &str,
    metadata: &IndexMetadata,
    frag_reuse_uuid: Option<&Uuid>,
    fri_session: Option<&CompatibilityFriSession>,
) -> Result<Arc<dyn VectorIndex>> {
    #[cfg(test)]
    {
        *FALLBACK_INSPECTION_OPENS
            .lock()
            .unwrap()
            .entry(metadata.uuid)
            .or_insert(0) += 1;
    }
    if !metadata.local_fragment_aliases.is_empty() {
        return Err(Error::not_supported(format!(
            "Vector segment {} stores provisional fragment ids",
            metadata.uuid
        )));
    }
    let legacy_key = LegacyVectorIndexCacheKey::new(&metadata.uuid, frag_reuse_uuid);
    if let Some(cached) = dataset.index_cache.get_resident_with_key(&legacy_key).await {
        return Ok(cached.0.clone());
    }
    dataset
        .open_vector_index_from_metadata_for_inspection_in_session(
            field_path,
            metadata,
            None,
            OpenPurpose::Maintenance,
            fri_session,
        )
        .await
}

fn record_legacy_readability(
    check_readability: bool,
    first_err: &mut Option<Error>,
    index: &dyn VectorIndex,
) {
    if check_readability
        && first_err.is_none()
        && let Err(err) = check_legacy_segment_readable(index)
    {
        *first_err = Some(err);
    }
}

pub(super) enum VectorWritePlan {
    NoOp,
    Append {
        reference_metadata: Box<IndexMetadata>,
        reference_index: Option<Arc<dyn VectorIndex>>,
    },
    SingleSegmentRebalance {
        selected_segment_id: Uuid,
    },
    Merge {
        merge_start: usize,
        opened_suffix: Vec<(IndexMetadata, Arc<dyn VectorIndex>)>,
    },
}

/// Plan a vector index maintenance write (append, explicit merge(k),
/// rebalancing append, or default optimize) using bounded header/model
/// inspection so unselected segments and large centroid/quantizer tensors are
/// never retained across all segments simultaneously.
pub(super) async fn plan_vector_index_write(
    dataset: &Arc<Dataset>,
    logical_index_name: &str,
    field_path: &str,
    selected_metadatas: &[IndexMetadata],
    has_unindexed: bool,
    options: &OptimizeOptions,
) -> Result<VectorWritePlan> {
    let num_selected = selected_metadatas.len();
    let explicit_append = options.num_indices_to_merge == Some(0);
    let check_legacy_readability = has_unindexed;
    // Bound concurrent header-only metadata/footer inspection to match
    // object-store parallelism without accumulating heavy segment
    // handles (legacy fallbacks still open serially one at a time).
    let io_concurrency = dataset.table_state.storage.io_parallelism().clamp(1, 32);
    const COMPAT_OP: &str = "optimizing logical vector index";

    // Scoped planning branches guarantee every compact model snapshot
    // (centroids/quantizers) and non-write segment handle is dropped
    // before any write `.await` begins.
    if explicit_append && !options.enable_partition_rebalancing {
        let mut first_summary: Option<VectorQuerySummary> = None;
        let mut first_legacy_unreadable: Option<Error> = None;
        let prefix_len = if !has_unindexed {
            num_selected
        } else {
            num_selected.saturating_sub(1)
        };

        {
            let model_budget = Arc::new(PlanningModelByteBudget::default());
            let fri_session = Arc::new(CompatibilityFriSession::default());
            let mut prefix_stream = stream::iter((0..prefix_len).map(|idx| {
                let ds = dataset.clone();
                let fp = field_path.to_string();
                let metadata = selected_metadatas[idx].clone();
                let budget = model_budget.clone();
                let fri_session = fri_session.clone();
                async move {
                    let frag_reuse_uuid = validate_maintenance_segment_metadata(
                        ds.as_ref(),
                        &metadata,
                        Some(fri_session.as_ref()),
                    )
                    .await?;
                    let summary = inspect_vector_segment_query_summary(
                        ds.as_ref(),
                        &fp,
                        &metadata,
                        true,
                        Some(&budget),
                        frag_reuse_uuid.as_ref(),
                    )
                    .await?;
                    Ok::<_, Error>((idx, metadata, frag_reuse_uuid, summary))
                }
            }))
            .buffered(io_concurrency);

            while let Some(item) = prefix_stream.next().await {
                let (idx, metadata, frag_reuse_uuid, summary) = item?;
                if let Some(summary) = summary {
                    if let Some(first) = &first_summary {
                        validate_vector_query_summary_against_first(
                            first, idx, &summary, COMPAT_OP,
                        )?;
                    } else {
                        first_summary = Some(summary);
                    }
                } else {
                    let index = open_vector_segment_for_fallback_inspection(
                        dataset,
                        field_path,
                        &metadata,
                        frag_reuse_uuid.as_ref(),
                        Some(fri_session.as_ref()),
                    )
                    .await?;
                    let summary = VectorQuerySummary::of_index(index.as_ref());
                    if let Some(first) = &first_summary {
                        validate_vector_query_summary_against_first(
                            first, idx, &summary, COMPAT_OP,
                        )?;
                    } else {
                        first_summary = Some(summary);
                    }
                    record_legacy_readability(
                        check_legacy_readability,
                        &mut first_legacy_unreadable,
                        index.as_ref(),
                    );
                    drop(index);
                }
            }
        }

        let reference_handle = if has_unindexed {
            let idx = num_selected - 1;
            let metadata = &selected_metadatas[idx];
            let index = dataset
                .open_vector_index_from_metadata_with_purpose(
                    field_path,
                    metadata,
                    &NoOpMetricsCollector,
                    OpenPurpose::Maintenance,
                )
                .await?;
            let summary = VectorQuerySummary::of_index(index.as_ref());
            if let Some(first) = &first_summary {
                validate_vector_query_summary_against_first(first, idx, &summary, COMPAT_OP)?;
            }
            record_legacy_readability(
                check_legacy_readability,
                &mut first_legacy_unreadable,
                index.as_ref(),
            );
            Some(index)
        } else {
            None
        };

        if let Some(err) = first_legacy_unreadable {
            return Err(err);
        }
        if !has_unindexed {
            Ok(VectorWritePlan::NoOp)
        } else {
            let reference_metadata = selected_metadatas.last().cloned().ok_or_else(|| {
                Error::index(format!(
                    "Optimize vector index: logical index '{}' has no physical segments",
                    logical_index_name
                ))
            })?;
            let reference_index = reference_handle.ok_or_else(|| {
                Error::index(format!(
                    "Optimize vector index: logical index '{}' has no physical segments",
                    logical_index_name
                ))
            })?;
            Ok(VectorWritePlan::Append {
                reference_metadata: Box::new(reference_metadata),
                reference_index: Some(reference_index),
            })
        }
    } else if let Some(num_to_merge) = options.num_indices_to_merge
        && num_to_merge > 0
    {
        let num_segments_to_merge = num_to_merge.min(num_selected);
        let merge_start = num_selected.saturating_sub(num_segments_to_merge);
        let mut first_summary: Option<VectorQuerySummary> = None;
        let mut first_legacy_unreadable: Option<Error> = None;
        let mut opened_suffix = Vec::with_capacity(num_segments_to_merge);

        {
            let model_budget = Arc::new(PlanningModelByteBudget::default());
            let fri_session = Arc::new(CompatibilityFriSession::default());
            let mut prefix_stream = stream::iter((0..merge_start).map(|idx| {
                let ds = dataset.clone();
                let fp = field_path.to_string();
                let metadata = selected_metadatas[idx].clone();
                let budget = model_budget.clone();
                let fri_session = fri_session.clone();
                async move {
                    let frag_reuse_uuid = validate_maintenance_segment_metadata(
                        ds.as_ref(),
                        &metadata,
                        Some(fri_session.as_ref()),
                    )
                    .await?;
                    let summary = inspect_vector_segment_query_summary(
                        ds.as_ref(),
                        &fp,
                        &metadata,
                        true,
                        Some(&budget),
                        frag_reuse_uuid.as_ref(),
                    )
                    .await?;
                    Ok::<_, Error>((idx, metadata, frag_reuse_uuid, summary))
                }
            }))
            .buffered(io_concurrency);

            while let Some(item) = prefix_stream.next().await {
                let (idx, metadata, frag_reuse_uuid, summary) = item?;
                if let Some(summary) = summary {
                    if let Some(first) = &first_summary {
                        validate_vector_query_summary_against_first(
                            first, idx, &summary, COMPAT_OP,
                        )?;
                    } else {
                        first_summary = Some(summary);
                    }
                } else {
                    let index = open_vector_segment_for_fallback_inspection(
                        dataset,
                        field_path,
                        &metadata,
                        frag_reuse_uuid.as_ref(),
                        Some(fri_session.as_ref()),
                    )
                    .await?;
                    let summary = VectorQuerySummary::of_index(index.as_ref());
                    if let Some(first) = &first_summary {
                        validate_vector_query_summary_against_first(
                            first, idx, &summary, COMPAT_OP,
                        )?;
                    } else {
                        first_summary = Some(summary);
                    }
                    record_legacy_readability(
                        check_legacy_readability,
                        &mut first_legacy_unreadable,
                        index.as_ref(),
                    );
                    drop(index);
                }
            }
        }

        let meta_cache: &lance_core::cache::LanceCache =
            dataset.table_state.metadata_cache.as_ref();
        dataset
            .index_cache
            .without_admission(meta_cache.without_admission(Box::pin(async {
                let mut suffix_stream = stream::iter((merge_start..num_selected).map(|idx| {
                    let ds = dataset.clone();
                    let fp = field_path.to_string();
                    let metadata = selected_metadatas[idx].clone();
                    async move {
                        let index = ds
                            .open_vector_index_from_metadata_with_purpose(
                                &fp,
                                &metadata,
                                &NoOpMetricsCollector,
                                OpenPurpose::Maintenance,
                            )
                            .await?;
                        Ok::<_, Error>((idx, metadata, index))
                    }
                }))
                .buffered(io_concurrency);

                while let Some(item) = suffix_stream.next().await {
                    let (idx, metadata, index) = item?;
                    let summary = VectorQuerySummary::of_index(index.as_ref());
                    if let Some(first) = &first_summary {
                        validate_vector_query_summary_against_first(
                            first, idx, &summary, COMPAT_OP,
                        )?;
                    } else {
                        first_summary = Some(summary);
                    }
                    record_legacy_readability(
                        check_legacy_readability,
                        &mut first_legacy_unreadable,
                        index.as_ref(),
                    );
                    opened_suffix.push((metadata, index));
                }
                Ok::<_, Error>(())
            })))
            .await?;

        if let Some(err) = first_legacy_unreadable {
            return Err(err);
        }
        Ok(VectorWritePlan::Merge {
            merge_start,
            opened_suffix,
        })
    } else if explicit_append && options.enable_partition_rebalancing {
        let mut first_summary: Option<VectorQuerySummary> = None;
        let mut prev_model: Option<VectorSegmentModelRef> = None;
        let mut current_run_len = 0usize;
        let mut first_legacy_unreadable: Option<Error> = None;

        {
            let model_budget = Arc::new(PlanningModelByteBudget::default());
            let fri_session = Arc::new(CompatibilityFriSession::default());
            let mut plan_stream = stream::iter((0..num_selected).map(|idx| {
                let ds = dataset.clone();
                let fp = field_path.to_string();
                let metadata = selected_metadatas[idx].clone();
                let budget = model_budget.clone();
                let fri_session = fri_session.clone();
                async move {
                    let frag_reuse_uuid = validate_maintenance_segment_metadata(
                        ds.as_ref(),
                        &metadata,
                        Some(fri_session.as_ref()),
                    )
                    .await?;
                    let info = inspect_vector_segment_planning_model(
                        ds.as_ref(),
                        &fp,
                        &metadata,
                        &budget,
                        frag_reuse_uuid.as_ref(),
                    )
                    .await?;
                    Ok::<_, Error>((idx, metadata, frag_reuse_uuid, info))
                }
            }))
            .buffered(io_concurrency);

            while let Some(item) = plan_stream.next().await {
                let (idx, metadata, frag_reuse_uuid, info) = item?;
                let model = if let Some(info) = info {
                    info.model
                } else {
                    let index = open_vector_segment_for_fallback_inspection(
                        dataset,
                        field_path,
                        &metadata,
                        frag_reuse_uuid.as_ref(),
                        Some(fri_session.as_ref()),
                    )
                    .await?;
                    record_legacy_readability(
                        check_legacy_readability,
                        &mut first_legacy_unreadable,
                        index.as_ref(),
                    );
                    let model = VectorSegmentModelRef::of_index(&metadata, index.as_ref());
                    drop(index);
                    model
                };
                if let Some(first) = &first_summary {
                    validate_vector_query_summary_against_first(
                        first,
                        idx,
                        &model.query,
                        COMPAT_OP,
                    )?;
                } else {
                    first_summary = Some(model.query);
                }
                if model.is_legacy {
                    current_run_len = 0;
                    prev_model = Some(model);
                } else if let Some(prev) = &prev_model
                    && !prev.is_legacy
                    && vector_models_share_merge_model(prev, &model)
                {
                    current_run_len += 1;
                } else {
                    current_run_len = 1;
                    prev_model = Some(model);
                }
            }
        }
        if let Some(err) = first_legacy_unreadable {
            return Err(err);
        }
        if !has_unindexed {
            Ok(VectorWritePlan::NoOp)
        } else if current_run_len == 0 {
            let reference_metadata = selected_metadatas.last().cloned().ok_or_else(|| {
                Error::index(format!(
                    "Optimize vector index: logical index '{}' has no physical segments",
                    logical_index_name
                ))
            })?;
            Ok(VectorWritePlan::Append {
                reference_metadata: Box::new(reference_metadata),
                reference_index: None,
            })
        } else {
            let num_segments_to_merge = current_run_len.min(num_selected);
            let merge_start = num_selected.saturating_sub(num_segments_to_merge);
            Ok(VectorWritePlan::Merge {
                merge_start,
                opened_suffix: Vec::new(),
            })
        }
    } else {
        // Default optimize (`options.num_indices_to_merge.is_none()`):
        // inspect headers concurrently in deterministic segment order
        // with exact physical model comparison and streaming
        // steady-state rebalance accumulation, using header+IVF+quantizer
        // inspection on modern v2 segments to avoid loading resident
        // columns or double-opening merge sources under zero/bounded caches.
        let mut first_model: Option<VectorSegmentModelRef> = None;
        let mut compatibility = VectorSegmentCompatibility::SharedModel;
        let mut has_legacy_segment = false;
        let mut first_legacy_unreadable: Option<Error> = None;
        let mut rebalance_acc = (!has_unindexed).then(SteadyStateRebalanceAccumulator::new);

        {
            let model_budget = Arc::new(PlanningModelByteBudget::default());
            let fri_session = Arc::new(CompatibilityFriSession::default());
            let mut plan_stream = stream::iter((0..num_selected).map(|idx| {
                let ds = dataset.clone();
                let fp = field_path.to_string();
                let metadata = selected_metadatas[idx].clone();
                let budget = model_budget.clone();
                let fri_session = fri_session.clone();
                async move {
                    let frag_reuse_uuid = validate_maintenance_segment_metadata(
                        ds.as_ref(),
                        &metadata,
                        Some(fri_session.as_ref()),
                    )
                    .await?;
                    let info = inspect_vector_segment_planning_model(
                        ds.as_ref(),
                        &fp,
                        &metadata,
                        &budget,
                        frag_reuse_uuid.as_ref(),
                    )
                    .await?;
                    Ok::<_, Error>((idx, metadata, frag_reuse_uuid, info))
                }
            }))
            .buffered(io_concurrency);

            while let Some(item) = plan_stream.next().await {
                let (idx, metadata, frag_reuse_uuid, info) = item?;
                let model = if let Some(info) = info {
                    if let Some(acc) = rebalance_acc.as_mut() {
                        acc.observe_parts(
                            &metadata,
                            info.model.query.index_type(),
                            info.num_partitions,
                            &info.partition_lengths,
                        );
                    }
                    info.model
                } else {
                    let index = open_vector_segment_for_fallback_inspection(
                        dataset,
                        field_path,
                        &metadata,
                        frag_reuse_uuid.as_ref(),
                        Some(fri_session.as_ref()),
                    )
                    .await?;
                    record_legacy_readability(
                        check_legacy_readability,
                        &mut first_legacy_unreadable,
                        index.as_ref(),
                    );
                    has_legacy_segment |= index.as_any().is::<IVFIndex>();
                    if let Some(acc) = rebalance_acc.as_mut() {
                        acc.observe(&metadata, index.as_ref())?;
                    }
                    let model = VectorSegmentModelRef::of_index(&metadata, index.as_ref());
                    drop(index);
                    model
                };
                if let Some(first) = &first_model {
                    validate_vector_query_summary_against_first(
                        &first.query,
                        idx,
                        &model.query,
                        COMPAT_OP,
                    )?;
                    if compatibility == VectorSegmentCompatibility::SharedModel
                        && !vector_models_match(first, &model)
                    {
                        compatibility = VectorSegmentCompatibility::QueryCompatibleModelsDiffer;
                    }
                } else {
                    first_model = Some(model);
                }
            }
        }
        if let Some(err) = first_legacy_unreadable {
            return Err(err);
        }
        let default_append_for_heterogeneous_models =
            compatibility == VectorSegmentCompatibility::QueryCompatibleModelsDiffer;
        // A legacy merge cannot drop the postings of rows an update moved
        // under their stable row ids (see `optimize_vector_indices`).
        let default_append_for_legacy_stable_row_ids =
            dataset.manifest.uses_stable_row_ids() && has_legacy_segment;

        if has_unindexed
            && (default_append_for_heterogeneous_models || default_append_for_legacy_stable_row_ids)
        {
            let reference_metadata = selected_metadatas.last().cloned().ok_or_else(|| {
                Error::index(format!(
                    "Optimize vector index: logical index '{}' has no physical segments",
                    logical_index_name
                ))
            })?;
            Ok(VectorWritePlan::Append {
                reference_metadata: Box::new(reference_metadata),
                reference_index: None,
            })
        } else if !has_unindexed {
            let Some(rebalance) = rebalance_acc.and_then(|acc| acc.finish(compatibility)) else {
                return Ok(VectorWritePlan::NoOp);
            };
            match rebalance {
                SteadyStateRebalance::Segment(selected_segment_id) if num_selected > 1 => {
                    Ok(VectorWritePlan::SingleSegmentRebalance {
                        selected_segment_id,
                    })
                }
                SteadyStateRebalance::Segment(_) | SteadyStateRebalance::MergeAll => {
                    Ok(VectorWritePlan::Merge {
                        merge_start: 0,
                        opened_suffix: Vec::new(),
                    })
                }
            }
        } else {
            Ok(VectorWritePlan::Merge {
                merge_start: 0,
                opened_suffix: Vec::new(),
            })
        }
    }
}
