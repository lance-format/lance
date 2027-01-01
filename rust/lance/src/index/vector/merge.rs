// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Refresh vector merges whose source watermarks cannot be collapsed safely.

use lance_index::metrics::NoOpMetricsCollector;
use lance_index::optimize::OptimizeOptions;
use lance_table::format::IndexMetadata;
use lance_table::format::overlay::staleness::overlay_affects_index;
use roaring::RoaringBitmap;

use super::ivf::{IVFIndex, validate_shared_vector_model};
use crate::index::append::append_vector_segment;
use crate::index::frag_reuse::{self, OpenPurpose};
use crate::{Dataset, Error, Result};

/// Whether collapsing these sources' watermarks requires current vector values.
pub(in crate::index) async fn needs_overlay_refresh(
    dataset: &Dataset,
    sources: &[IndexMetadata],
    coverage: &RoaringBitmap,
) -> Result<bool> {
    let Some(reference) = sources.last() else {
        return Ok(false);
    };
    let oldest = sources
        .iter()
        .map(|source| source.dataset_version)
        .min()
        .unwrap_or(dataset.version_id());
    let fields = reference.dependency_fields();
    Ok(dataset.load_all_fragments().await?.iter().any(|fragment| {
        coverage.contains(fragment.id as u32)
            && fragment
                .overlays
                .iter()
                .any(|overlay| overlay_affects_index(overlay, &fields, oldest, dataset.schema()))
    }))
}

/// Re-encode current vectors with the source model when keeping the oldest
/// watermark would mask an overlay already incorporated by another source.
///
/// Refresh the entire output coverage: advancing the watermark requires both
/// current values and current row references, including in unaffected fragments.
/// Merges without relevant overlays can continue copying the source payloads.
pub(in crate::index) async fn refresh_merge(
    dataset: &Dataset,
    sources: &[IndexMetadata],
    coverage: &RoaringBitmap,
    options: &OptimizeOptions,
) -> Result<Option<IndexMetadata>> {
    let reference = sources.last().ok_or_else(|| {
        Error::invalid_input("Vector overlay merge requires at least one source".to_string())
    })?;
    if !needs_overlay_refresh(dataset, sources, coverage).await? {
        return Ok(None);
    }
    if let Some(aliased) = sources
        .iter()
        .find(|s| !s.local_fragment_aliases.is_empty())
    {
        return Err(Error::not_supported(format!(
            "Vector index segment '{}' carries local_fragment_aliases, which IVF merge does not support yet",
            aliased.uuid
        )));
    }
    super::vector_segments_are_address_domain(sources.iter())?;
    let field_id = reference.fields.first().ok_or_else(|| {
        Error::invalid_input(format!(
            "Vector merge source '{}' is missing field ids",
            reference.uuid
        ))
    })?;
    let field_path = dataset.schema().field_path(*field_id)?;
    dataset
        .without_foreground_cache_admission(Box::pin(async move {
            let plans = frag_reuse::plan_staged_segments(dataset, sources).await?;
            let mut indices = Vec::with_capacity(sources.len());
            for source in sources {
                indices.push(
                    dataset
                        .open_vector_index_from_metadata_with_plan(
                            &field_path,
                            source,
                            plans.as_ref().and_then(|plans| plans.get(&source.uuid)),
                            OpenPurpose::Maintenance,
                            &NoOpMetricsCollector,
                        )
                        .await?,
                );
            }
            // Legacy payloads keep their existing maintenance behavior. This refresh
            // uses the current vector writer and its reusable trained models.
            if indices.iter().any(|index| index.as_any().is::<IVFIndex>()) {
                return Ok(None);
            }
            validate_shared_vector_model(&indices, "merging vector index overlays")?;
            let fragments = dataset
                .load_all_fragments()
                .await?
                .iter()
                .filter(|fragment| coverage.contains(fragment.id as u32))
                .cloned()
                .collect::<Vec<_>>();
            let column = dataset.schema().field(&field_path).ok_or_else(|| {
                Error::invalid_input(format!("Vector merge field '{field_path}' is missing"))
            })?;
            let rebuilt = append_vector_segment(
                dataset,
                &field_path,
                column.nullable,
                reference,
                &indices[indices.len() - 1],
                &fragments,
                options,
            )
            .await?;
            Ok(Some(rebuilt.into_metadata(reference)))
        }))
        .await
}
