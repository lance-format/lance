// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! JSON path extraction around the existing scalar segment mergers.

use std::collections::HashSet;
use std::sync::Arc;

use lance_core::error::LanceOptionExt;
use lance_index::IndexType;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::pb::{JsonIndexDetails, JsonTargetDataType};
use lance_index::scalar::json::{JsonIndex, JsonIndexPlugin};
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::{CreatedIndex, ScalarIndex, ScalarIndexParams};
use lance_select::RowSetOps;
use lance_table::format::{Fragment, IndexDetailsType, IndexMetadata};
use prost::Message;
use roaring::RoaringBitmap;
use uuid::Uuid;

use super::merge::{RowMergePlan, overlay_rows, training_rows};
use super::segment_merge::empty_value_row_addr_stream;
use super::{TrainingScanOptions, scan_training_data};
use crate::index::frag_reuse::{OpenPurpose, StagedRemappingPlans};
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::segment::unsupported_index_version;
use crate::{Dataset, Error, Result};

/// All segments of a named index must answer in one value domain. Only
/// sources whose physical keys differ from that domain need to migrate.
pub(in crate::index) struct TypePlan {
    pub target_type: JsonTargetDataType,
    pub must_replace: HashSet<Uuid>,
}

impl TypePlan {
    /// A task carries the resolved type in its training template. Keep the
    /// physical source and its target options local to the work unit.
    pub fn bind(&self, reference: &mut IndexMetadata) -> Result<()> {
        let mut details = json_details(reference)?;
        if details.target_data_type != self.target_type as i32 {
            details.target_data_type = self.target_type as i32;
            reference.index_details = Some(Arc::new(prost_types::Any::from_msg(&details)?));
        }
        Ok(())
    }
}

pub(in crate::index) fn json_details(segment: &IndexMetadata) -> Result<JsonIndexDetails> {
    let details = segment
        .index_details
        .as_deref()
        .filter(|d| IndexDetailsType::from_url(&d.type_url) == Some(IndexDetailsType::Json))
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "JSON merge expected JSON details for segment {}",
                segment.uuid
            ))
        })?;
    Ok(JsonIndexDetails::decode(details.value.as_slice())?)
}

fn validate_definition(details: &[JsonIndexDetails]) -> Result<()> {
    let Some(first) = details.first() else {
        return Ok(());
    };
    let target = first.target_details.as_ref().expect_ok()?;
    for segment in &details[1..] {
        let other = segment.target_details.as_ref().expect_ok()?;
        if segment.path != first.path
            || !super::index_details_type_matches(&other.type_url, &target.type_url)
        {
            return Err(Error::invalid_input(format!(
                "JSON segments must share a path and target index type: expected path '{}' and {}, got '{}' and {}",
                first.path, target.type_url, segment.path, other.type_url,
            )));
        }
    }
    Ok(())
}

pub(in crate::index) fn training_params(
    index: &dyn ScalarIndex,
    reference: &IndexMetadata,
) -> Result<ScalarIndexParams> {
    let Some(json) = index.as_any().downcast_ref::<JsonIndex>() else {
        return index.derive_index_params();
    };
    json.derive_update_params(json_details(reference)?.target_data_type())
}

pub(in crate::index) fn is_json(segment: &IndexMetadata) -> bool {
    segment.index_details.as_ref().is_some_and(|details| {
        IndexDetailsType::from_url(&details.type_url) == Some(IndexDetailsType::Json)
    })
}

/// The protobuf accessor maps unknown values to Unspecified, which would
/// incorrectly allow type recovery from the physical index.
fn recorded_target_type(details: &JsonIndexDetails) -> Result<JsonTargetDataType> {
    JsonTargetDataType::try_from(details.target_data_type).map_err(|_| {
        Error::not_supported(format!(
            "JSON path '{}' has unknown target data type {}",
            details.path, details.target_data_type
        ))
    })
}

/// A pure merge can carry existing keys verbatim. Optimizations may fall
/// back to a rebuild, and a refresh needs to encode new path values.
#[derive(Clone, Copy)]
pub(in crate::index) enum Maintenance {
    Reuse,
    Train,
}

/// Check every source before dispatch. Some mergers read the target files
/// directly, without ever opening the JSON wrapper of a non-reference source.
fn maintenance_target(segment: &IndexMetadata, operation: Maintenance) -> Result<JsonIndexDetails> {
    if segment.index_version < 0 || unsupported_index_version(segment).is_some() {
        return Err(Error::not_supported(format!(
            "JSON segment {} has unsupported wrapper version {}",
            segment.uuid, segment.index_version
        )));
    }
    let details = json_details(segment)?;
    validate_target(&details, operation)?;
    Ok(details)
}

fn validate_target(details: &JsonIndexDetails, operation: Maintenance) -> Result<u32> {
    let Some((target, plugin)) = details.resolve_target(&super::SCALAR_INDEX_PLUGIN_REGISTRY)?
    else {
        let target = details.target_details.as_ref().expect_ok()?;
        return Err(Error::not_supported(format!(
            "JSON path '{}' has no reader for target '{}' at version {}",
            details.path,
            target.type_url,
            details.effective_target_version(target)
        )));
    };
    if !plugin.supports_optimization() {
        return Err(Error::not_supported(format!(
            "JSON path '{}' has an externally maintained target '{}'",
            details.path, target.type_url
        )));
    }
    if matches!(operation, Maintenance::Train) {
        let data_type = recorded_target_type(details)?;
        JsonIndexPlugin::target_trainer(plugin, &details.path, data_type)
            .map_err(|err| Error::not_supported(err.to_string()))?;
    }
    Ok(plugin.version())
}

// Only an omitted type permits recovery. A legacy row index may reveal a
// read-only type on open, even though its metadata passed the initial check.
fn resolve_training_type(
    json: &JsonIndex,
    details: &mut JsonIndexDetails,
) -> Result<JsonTargetDataType> {
    if details.target_data_type == JsonTargetDataType::Unspecified as i32 {
        details.target_data_type = json.target_type()? as i32;
        validate_target(details, Maintenance::Train)?;
    }
    recorded_target_type(details)
}

/// The planner owns the set of source rows available for type inference.
pub(in crate::index) enum TypeInputs<'a> {
    Optimize(&'a [Fragment]),
    Upgrade(&'a RoaringBitmap),
}

/// Inspect all physical keys, but defer if resolving the logical type
/// requires a data scan outside the admitted upgrade coverage.
pub(in crate::index) async fn plan_type(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    inputs: TypeInputs<'_>,
) -> Result<Option<TypePlan>> {
    // Once work is admitted, every sibling can participate in a type
    // migration. Check all of them before opening any physical source.
    let mut details = segments
        .iter()
        .map(|s| maintenance_target(s, Maintenance::Train))
        .collect::<Result<Vec<_>>>()?;
    validate_definition(&details)?;
    let (field_path, _) = crate::index::append::index_field_path(dataset, segments[0]).await?;
    let mut learned = None;
    let mut fallback = None;
    let mut untyped = Vec::new();
    for (&segment, details) in segments.iter().zip(&mut details) {
        let mut data_type = recorded_target_type(details)?;
        // Only Utf8 can be the all-null fallback. A legacy row index can
        // also recover its key type from the target itself.
        if data_type == JsonTargetDataType::Unspecified
            || (data_type == JsonTargetDataType::Utf8 && learned != Some(JsonTargetDataType::Utf8))
        {
            let index = dataset
                .open_scalar_index_for_maintenance(
                    &field_path,
                    &segment.uuid,
                    &NoOpMetricsCollector,
                )
                .await?;
            let json = index.as_any().downcast_ref::<JsonIndex>().expect_ok()?;
            data_type = resolve_training_type(json, details)?;
            if json.needs_type_inference() {
                fallback = Some(index);
                continue;
            }
            if data_type == JsonTargetDataType::Unspecified {
                untyped.push(segment);
                fallback = Some(index);
                continue;
            }
        }
        if let Some(expected) = learned
            && expected != data_type
        {
            return Err(Error::invalid_input(format!(
                "JSON segments for path '{}' have different target data types: {expected:?} and {data_type:?}",
                details.path
            )));
        }
        learned = Some(data_type);
    }
    let target_type = if let Some(data_type) = learned {
        data_type
    } else {
        // Only new rows, overlays and old segments with unrecoverable keys can
        // supply the first value. An upgrade leaves unindexed fragments alone.
        let live = crate::index::append::tagged_segment_coverage(dataset, segments, None).await?;
        let mut fragments = match &live {
            Some(coverage) => untyped
                .iter()
                .filter_map(|s| coverage.get(&s.uuid))
                .fold(RoaringBitmap::new(), |all, fragments| all | fragments),
            None => {
                crate::index::append::split_segment_coverage(dataset, untyped.iter().copied()).0
            }
        };
        // Inference depends on the first non-null value in row order.
        // A target's physical refresh granularity must not change that order.
        let rows = overlay_rows(dataset, segments, live.as_ref())?;
        match inputs {
            TypeInputs::Optimize(unindexed) => {
                fragments.extend(unindexed.iter().map(|f| f.id as u32));
            }
            TypeInputs::Upgrade(admitted) => {
                if !fragments.is_subset(admitted)
                    || rows.iter().any(|(id, _)| !admitted.contains(*id))
                {
                    return Ok(None);
                }
            }
        }
        if fragments.is_empty() && rows.is_empty() {
            JsonTargetDataType::Utf8
        } else {
            let index = fallback.expect_ok()?;
            let json = index.as_any().downcast_ref::<JsonIndex>().expect_ok()?;
            let data = scan_training_data(
                dataset,
                &field_path,
                &index.update_criteria().data_criteria,
                Some(training_rows(dataset, rows, fragments)?),
                TrainingScanOptions::default(),
            )
            .await?;
            json.infer_target_type(data)
                .await?
                .unwrap_or(JsonTargetDataType::Utf8)
        }
    };
    let must_replace = segments
        .iter()
        .zip(&details)
        .filter(|(_, source)| source.target_data_type != target_type as i32)
        .map(|(segment, _)| segment.uuid)
        .collect();
    Ok(Some(TypePlan {
        target_type,
        must_replace,
    }))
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
        IndexDetailsType::ZoneMap => Some(IndexType::ZoneMap),
        IndexDetailsType::BloomFilter => Some(IndexType::BloomFilter),
        _ => None,
    }
}

pub(in crate::index) fn summary_target_type(segment: &IndexMetadata) -> Option<IndexType> {
    segment
        .index_details
        .as_deref()
        .and_then(merge_target_type)
        .filter(|target| matches!(target, IndexType::ZoneMap | IndexType::BloomFilter))
}

pub(in crate::index) fn validate_merge_sources(
    segments: &[&IndexMetadata],
    operation: Maintenance,
) -> Result<JsonIndexDetails> {
    let details = segments
        .iter()
        .map(|segment| maintenance_target(segment, operation))
        .collect::<Result<Vec<_>>>()?;
    validate_merge_segments(&details)?;
    details.into_iter().next().expect_ok()
}

async fn physical_type(
    dataset: &Dataset,
    segment: &IndexMetadata,
    details: &JsonIndexDetails,
) -> Result<i32> {
    if details.target_data_type != JsonTargetDataType::Unspecified as i32 {
        return Ok(details.target_data_type);
    }
    let (field_path, _) = crate::index::append::index_field_path(dataset, segment).await?;
    let index = dataset
        .open_scalar_index_for_maintenance(&field_path, &segment.uuid, &NoOpMetricsCollector)
        .await?;
    let json = index.as_any().downcast_ref::<JsonIndex>().expect_ok()?;
    Ok(json.target_type()? as i32)
}

/// An upgrade can be committed with only some of its results, or after a
/// concurrent append. Check the actual survivors before publishing new keys.
pub(in crate::index) async fn validate_upgrade<'a>(
    dataset: &Dataset,
    incoming: &'a [IndexMetadata],
    retained: impl Iterator<Item = &'a IndexMetadata>,
) -> Result<()> {
    let Some(first) = incoming.first().filter(|segment| is_json(segment)) else {
        return Ok(());
    };
    let expected = json_details(first)?.target_data_type;
    for segment in incoming.iter().skip(1).chain(retained) {
        let details = json_details(segment)?;
        if physical_type(dataset, segment, &details).await? != expected {
            return Err(Error::invalid_input(format!(
                "JSON upgrade of '{}' must replace all segments with incompatible key types, including {}",
                first.name, segment.uuid
            )));
        }
    }
    Ok(())
}

/// An incremental merge can use its first input to convert values only when
/// every source has the planned key type, including legacy row indices.
pub(in crate::index) async fn can_merge(
    dataset: &Dataset,
    target_type: JsonTargetDataType,
    segments: &[&IndexMetadata],
) -> Result<bool> {
    let Some(&reference) = segments.first() else {
        return Ok(true);
    };
    let summary = summary_target_type(reference);
    for segment in segments {
        let details = json_details(segment)?;
        if summary.is_some() {
            let current = validate_target(&details, Maintenance::Reuse)?;
            if !segment.local_fragment_aliases.is_empty()
                || summary_requires_rebuild(&details, current)?
            {
                return Ok(false);
            }
        }
        let actual = physical_type(dataset, segment, &details).await?;
        if actual != target_type as i32 {
            return Ok(false);
        }
    }
    compatible_merge_parameters(dataset, segments).await
}

// Compare the original sources, including those whose zones will all be
// refreshed. Filtering zones must not change the output's build parameters.
pub(in crate::index) async fn compatible_merge_parameters(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
) -> Result<bool> {
    let Some(&reference) = segments.first() else {
        return Ok(true);
    };
    match summary_target_type(reference) {
        Some(IndexType::ZoneMap) => {
            super::zonemap::same_merge_parameters(dataset, reference, segments).await
        }
        Some(IndexType::BloomFilter) => {
            super::bloomfilter::segments_merge_by_zones(dataset, reference, segments).await
        }
        _ => Ok(true),
    }
}

// Only readable older layouts and missing key types can be repaired by
// rebuilding. A newer target must never be replaced by the current writer.
fn summary_requires_rebuild(details: &JsonIndexDetails, current: u32) -> Result<bool> {
    let target = details.target_details.as_ref().expect_ok()?;
    Ok(
        recorded_target_type(details)? == JsonTargetDataType::Unspecified
            || details.effective_target_version(target) < current,
    )
}

/// Check that target payloads can share one physical segment.
fn validate_merge_segments(details: &[JsonIndexDetails]) -> Result<()> {
    validate_definition(details)?;
    let Some(first) = details.first() else {
        return Ok(());
    };
    let target = first.target_details.as_ref().expect_ok()?;
    let plugin = super::SCALAR_INDEX_PLUGIN_REGISTRY.get_plugin_by_details(target)?;
    let summary = matches!(
        IndexDetailsType::from_url(&target.type_url),
        Some(IndexDetailsType::ZoneMap | IndexDetailsType::BloomFilter)
    );
    let mut targets = Vec::with_capacity(details.len());
    let mut recorded_type = None;
    let mut has_unspecified = false;
    for details in details {
        let other = details.target_details.as_ref().expect_ok()?;
        if summary && summary_requires_rebuild(details, plugin.version())? {
            return Err(Error::not_supported(format!(
                "JSON summary for path '{}' requires rebuilding: target data type {}, target version {:?}, current version {}",
                details.path,
                details.target_data_type,
                details.target_index_version,
                plugin.version()
            )));
        }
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
        targets.push(other);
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
    plugin.validate_new_segments_against_existing(&[], &targets)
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
    let operation = if plan.new_data.is_some() {
        Maintenance::Train
    } else {
        Maintenance::Reuse
    };
    let mut details = validate_merge_sources(segments, operation)?;
    let index = super::open_scalar_index_with_plan(
        dataset,
        field_path,
        reference,
        staged.and_then(|plans| plans.get(&reference.uuid)),
        OpenPurpose::Maintenance,
        &NoOpMetricsCollector,
    )
    .await?;
    let json = index.as_any().downcast_ref::<JsonIndex>().ok_or_else(|| {
        Error::invalid_input(format!(
            "JSON merge expected a JSON segment, got {}",
            reference.uuid
        ))
    })?;
    if plan.new_data.is_some() {
        resolve_training_type(json, &mut details)?;
    }
    let new_data = plan
        .take_training_stream(dataset, field_path, &index.update_criteria().data_criteria)
        .await?;
    let old_data_filters = &plan.source_filters;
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

    #[test]
    fn test_summary_rebuild_requires_a_readable_target() -> Result<()> {
        let mut details = JsonIndexDetails {
            path: "x".into(),
            target_data_type: INT64,
            target_details: Some(prost_types::Any::from_msg(
                &lance_index::pbold::ZoneMapIndexDetails::default(),
            )?),
            target_index_version: None,
        };
        // A missing version denotes the original ZoneMap layout.
        let current = validate_target(&details, Maintenance::Reuse)?;
        assert!(summary_requires_rebuild(&details, current)?);
        details.target_index_version = Some(99);
        let error = validate_target(&details, Maintenance::Reuse).unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
        assert!(error.to_string().contains("version 99"), "{error}");
        Ok(())
    }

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
        let error = validate_merge_segments(&[first, other]).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(message), "{error}");
    }
}
