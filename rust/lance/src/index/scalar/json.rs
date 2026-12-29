// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! JSON path extraction around the existing scalar segment mergers.

use std::borrow::Cow;
use std::sync::Arc;

use lance_core::error::LanceOptionExt;
use lance_index::IndexType;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::pb::{JsonIndexDetails, JsonTargetDataType};
use lance_index::scalar::json::JsonIndex;
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::{CreatedIndex, ScalarIndex};
use lance_table::format::{Fragment, IndexDetailsType, IndexMetadata};
use prost::Message;
use roaring::RoaringBitmap;

use super::maintenance::TrainingPlan;
use super::merge::{RefreshScope, RowMergePlan};
use super::segment_merge::empty_value_row_addr_stream;
use super::{TrainingRows, TrainingScanOptions, scan_training_data};
use crate::index::frag_reuse::{OpenPurpose, StagedRemappingPlans};
use crate::index::loading::DatasetIndexInternalExt;
use crate::{Dataset, Error, Result};

/// Inspect only newly indexed rows before expanding a JSON rebuild's coverage.
async fn rebuild_target_type(
    dataset: &Dataset,
    field_path: &str,
    index: &dyn ScalarIndex,
    fragments: &[Fragment],
    overlay_sources: &[&IndexMetadata],
) -> Result<Option<JsonTargetDataType>> {
    let Some(json) = index
        .as_any()
        .downcast_ref::<JsonIndex>()
        .filter(|json| json.needs_type_inference())
    else {
        return Ok(None);
    };
    let rows = if overlay_sources.is_empty() {
        TrainingRows::Fragments(fragments.to_vec())
    } else {
        // An overlay may supply the first non-null value of this path.
        let live =
            crate::index::append::tagged_segment_coverage(dataset, overlay_sources, None).await?;
        RefreshScope::from_segments(
            dataset,
            overlay_sources,
            live.as_ref(),
            RoaringBitmap::new(),
        )?
        .training_rows(dataset, fragments)
    };
    let data = scan_training_data(
        dataset,
        field_path,
        &index.update_criteria().data_criteria,
        Some(rows),
        TrainingScanOptions::default(),
    )
    .await?;
    json.rebuild_target_type(data).await
}

/// Only the task's parameter template changes. The UUID still locates the
/// original target files and the manifest continues to describe those files.
fn typed_reference(
    reference: &IndexMetadata,
    target_type: JsonTargetDataType,
) -> Result<IndexMetadata> {
    let mut reference = reference.clone();
    let details = Arc::make_mut(reference.index_details.as_mut().expect_ok()?);
    let mut json = JsonIndexDetails::decode(details.value.as_slice())?;
    json.target_data_type = target_type as i32;
    details.value = json.encode_to_vec();
    Ok(reference)
}

/// An all-null source normally asks its builder to infer a type. On a worker
/// the assigned fragments might all be null, so use the planner's type.
pub(in crate::index) fn rebuild_reference(
    reference: &IndexMetadata,
    index: Arc<dyn ScalarIndex>,
) -> Result<Arc<dyn ScalarIndex>> {
    let Some(json) = index
        .as_any()
        .downcast_ref::<JsonIndex>()
        .filter(|j| j.needs_type_inference())
    else {
        return Ok(index);
    };
    let details = reference.index_details.as_deref().expect_ok()?;
    let planned = JsonIndexDetails::decode(details.value.as_slice())?;
    // For an older wrapper the opened target can still supply the type.
    // Reconstructing the wrapper disables inference for this build only.
    Ok(Arc::new(
        JsonIndex::new(json.target_index().clone(), planned.path)
            .with_target_data_type(planned.target_data_type),
    ))
}

/// Resolve one definition before any source can be discarded, rewritten, or
/// split off. Independent builds may have recorded Utf8 for a null-only shard
/// while another shard learned the actual type. Only a proven fallback may
/// change type. A real disagreement between learned types must be reported.
pub(in crate::index) async fn training_reference<'a>(
    dataset: &Dataset,
    field_path: &str,
    segments: &[&'a IndexMetadata],
    fragments: &[Fragment],
) -> Result<TrainingPlan<'a>> {
    let details = segments
        .iter()
        .map(|s| {
            let details = s.index_details.as_deref().expect_ok()?;
            JsonIndexDetails::decode(details.value.as_slice()).map_err(Error::from)
        })
        .collect::<Result<Vec<_>>>()?;
    validate_definition(&details)?;
    let preferred = *segments.last().expect_ok()?;
    let mut learned = None;
    let mut fallback = false;
    let mut fallback_index = None;
    for (&candidate, definition) in segments.iter().zip(&details).rev() {
        let recorded = definition.recorded_target_data_type();
        if let Some((_, data_type)) = &learned
            && recorded.is_some()
            && &recorded == data_type
        {
            continue;
        }
        let index = dataset
            .open_scalar_index_for_maintenance(field_path, &candidate.uuid, &NoOpMetricsCollector)
            .await?;
        let json = index.as_any().downcast_ref::<JsonIndex>().expect_ok()?;
        if json.needs_type_inference() {
            fallback = true;
            if candidate.uuid == preferred.uuid {
                fallback_index = Some(index);
            }
            continue;
        }
        let data_type = recorded.or_else(|| json.training_data_type());
        if let Some((_, expected)) = &learned {
            if expected != &data_type {
                return Err(Error::invalid_input(format!(
                    "JSON segments for path '{}' have different target data types: {expected:?} and {data_type:?}",
                    definition.path,
                )));
            }
        } else {
            learned = Some((candidate, data_type));
        }
    }
    if let Some((reference, data_type)) = learned {
        // Even an append must repair the incompatible null-only siblings.
        return Ok(
            if fallback && data_type != Some(arrow_schema::DataType::Utf8) {
                TrainingPlan::Rebuild(Box::new(Cow::Borrowed(reference)))
            } else {
                TrainingPlan::Incremental(reference)
            },
        );
    }
    let index = fallback_index.expect_ok()?;
    match rebuild_target_type(dataset, field_path, index.as_ref(), fragments, segments).await? {
        Some(target) => {
            let template = typed_reference(preferred, target)?;
            Ok(TrainingPlan::Rebuild(Box::new(Cow::Owned(template))))
        }
        None => Ok(TrainingPlan::Incremental(preferred)),
    }
}

/// Only targets with an incremental N:1 merge participate in the split plan.
pub(in crate::index) fn merge_target_type(details: &prost_types::Any) -> Option<IndexType> {
    if IndexDetailsType::from_url(&details.type_url) != Some(IndexDetailsType::Json) {
        return None;
    }
    match IndexDetailsType::backing_type(details)? {
        IndexDetailsType::BTree => Some(IndexType::BTree),
        IndexDetailsType::Bitmap => Some(IndexType::Bitmap),
        IndexDetailsType::NGram => Some(IndexType::NGram),
        _ => None,
    }
}

/// Check that target payloads can share one physical segment.
pub(in crate::index) fn validate_merge_segments(segments: &[&prost_types::Any]) -> Result<()> {
    let details = segments
        .iter()
        .map(|details| JsonIndexDetails::decode(details.value.as_slice()).map_err(Error::from))
        .collect::<Result<Vec<_>>>()?;
    validate_definition(&details)?;
    let Some(first) = details.first() else {
        return Ok(());
    };
    let mut recorded_type = None;
    let mut has_unspecified = false;
    for details in &details {
        // Older wrappers did not record the type. The native mergers still
        // validate the actual key schemas when they open the sources.
        if details.target_data_type == JsonTargetDataType::Unspecified as i32 {
            has_unspecified = true;
        } else {
            let expected = *recorded_type.get_or_insert(details.target_data_type);
            if details.target_data_type != expected {
                return Err(Error::invalid_input(format!(
                    "JSON segments for path '{}' have different target data types: {} and {}",
                    first.path, expected, details.target_data_type,
                )));
            }
        }
    }
    // The result uses the first source's metadata, so an unspecified first
    // source could discard an unknown type recorded by another source.
    if has_unspecified
        && let Some(recorded_type) = recorded_type
        && JsonTargetDataType::try_from(recorded_type).is_err()
    {
        return Err(Error::invalid_input(format!(
            "JSON segments for path '{}' mix an unspecified target data type with unknown target data type {}",
            first.path, recorded_type,
        )));
    }
    Ok(())
}

/// A rebuild cannot resolve different paths or target configurations by
/// silently choosing whichever segment was packed first.
fn validate_definition(details: &[JsonIndexDetails]) -> Result<()> {
    let Some(first) = details.first() else {
        return Ok(());
    };
    let target = first.target_details.as_ref().expect_ok()?;
    let mut targets = Vec::with_capacity(details.len());
    for details in details {
        let other = details.target_details.as_ref().expect_ok()?;
        if details.path != first.path
            || !super::index_details_type_matches(&other.type_url, &target.type_url)
        {
            return Err(Error::invalid_input(format!(
                "JSON segments must share a path and target index type: expected path '{}' and {}, got '{}' and {}",
                first.path, target.type_url, details.path, other.type_url,
            )));
        }
        targets.push(other);
    }
    super::SCALAR_INDEX_PLUGIN_REGISTRY
        .get_plugin_by_details(target)?
        .validate_new_segments_against_existing(&[], &targets)
}

pub(in crate::index) async fn open_and_merge_segments(
    dataset: &Dataset,
    field_path: &str,
    segments: &[&IndexMetadata],
    plan: &mut RowMergePlan,
    new_store: &LanceIndexStore,
    staged: Option<&StagedRemappingPlans>,
) -> Result<CreatedIndex> {
    let reference = segments
        .first()
        .ok_or_else(|| Error::invalid_input("JSON merge requires at least one segment"))?;
    let details = segments
        .iter()
        .map(|segment| {
            segment.index_details.as_deref().ok_or_else(|| {
                Error::invalid_input(format!(
                    "JSON segment {} has no index details",
                    segment.uuid
                ))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    validate_merge_segments(&details)?;
    let index = super::open_scalar_index_with_plan(
        dataset,
        field_path,
        reference,
        staged.and_then(|plans| plans.get(&reference.uuid)),
        OpenPurpose::Maintenance,
        &NoOpMetricsCollector,
    )
    .await?;
    let new_data = plan
        .take_training_stream(dataset, field_path, &index.update_criteria().data_criteria)
        .await?;
    let old_data_filters = &plan.source_filters;
    let json = index.as_any().downcast_ref::<JsonIndex>().ok_or_else(|| {
        Error::invalid_input(format!(
            "JSON merge expected a JSON segment, got {}",
            reference.uuid
        ))
    })?;
    let target_type = reference
        .index_details
        .as_deref()
        .and_then(merge_target_type);
    if target_type == Some(IndexType::NGram) {
        // Preserve NGram's absent-data input: pure consolidation must not
        // start the tokenizer pipeline or require a value conversion.
        let new_data = match new_data {
            Some(data) => Some(json.prepare_update_data(data).await?),
            None => None,
        };
        let created = super::ngram::open_and_merge_segments(
            dataset,
            segments,
            new_data,
            new_store,
            old_data_filters,
            staged,
        )
        .await?;
        return json.wrap_target(created);
    }
    let new_data = match new_data {
        Some(data) => json.prepare_update_data(data).await?,
        None => {
            let value_type = json.target_index().training_data_type().ok_or_else(|| {
                Error::index(format!(
                    "JSON merge cannot determine the key type of source segment {}",
                    reference.uuid,
                ))
            })?;
            empty_value_row_addr_stream(value_type)
        }
    };
    let created = match target_type {
        Some(IndexType::BTree) => {
            super::btree::open_and_merge_segments(
                dataset,
                field_path,
                segments,
                new_data,
                new_store,
                old_data_filters,
                staged,
            )
            .await?
        }
        Some(IndexType::Bitmap) => {
            super::bitmap::open_and_merge_segments(
                dataset,
                field_path,
                segments,
                new_data,
                new_store,
                old_data_filters,
                staged,
            )
            .await?
        }
        target => {
            return Err(Error::not_supported(format!(
                "JSON segment merge does not support target {target:?}"
            )));
        }
    };
    json.wrap_target(created)
}

#[cfg(test)]
mod tests {
    use super::*;

    const INT64: i32 = JsonTargetDataType::Int64 as i32;
    const UNSPECIFIED: i32 = JsonTargetDataType::Unspecified as i32;
    const UNKNOWN: i32 = 99;

    #[rstest::rstest]
    #[case::path(
        "other",
        [INT64; 2],
        false,
        "path and target index type"
    )]
    #[case::value_type(
        "x",
        [INT64, JsonTargetDataType::Utf8 as i32],
        false,
        "different target data types"
    )]
    #[case::target_type(
        "x",
        [INT64; 2],
        true,
        "path and target index type"
    )]
    #[case::unspecified_then_unknown(
        "x",
        [UNSPECIFIED, UNKNOWN],
        false,
        "mix an unspecified target data type with unknown target data type 99"
    )]
    #[case::unknown_then_unspecified(
        "x",
        [UNKNOWN, UNSPECIFIED],
        false,
        "mix an unspecified target data type with unknown target data type 99"
    )]
    fn test_json_rejects_incompatible_segments(
        #[case] path: &str,
        #[case] data_types: [i32; 2],
        #[case] bitmap: bool,
        #[case] message: &str,
    ) {
        let first = lance_index::pb::JsonIndexDetails {
            path: "x".into(),
            target_data_type: data_types[0],
            target_details: Some(
                prost_types::Any::from_msg(&lance_index::pbold::BTreeIndexDetails::default())
                    .unwrap(),
            ),
            target_index_version: Some(0),
        };
        let mut other = first.clone();
        other.path = path.into();
        other.target_data_type = data_types[1];
        if bitmap {
            other.target_details = Some(
                prost_types::Any::from_msg(&lance_index::pbold::BitmapIndexDetails::default())
                    .unwrap(),
            );
        }
        let first = prost_types::Any::from_msg(&first).unwrap();
        let other = prost_types::Any::from_msg(&other).unwrap();
        let error = validate_merge_segments(&[&first, &other]).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(message), "{error}");
    }
}
