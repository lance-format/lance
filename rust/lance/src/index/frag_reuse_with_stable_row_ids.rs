// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Readers apply the fragment reuse index to every index they load, which would
//! rewrite stable row ids as if they were addresses. So on a stable-row-id table
//! it may only coexist with indices proven to store row addresses.

use lance_core::{Error, Result};
use lance_index::mem_wal::MEM_WAL_INDEX_NAME;
use lance_index::registry::display_type_from_url;
use lance_index::scalar::registry::ScalarIndexPlugin;
use lance_table::format::{IndexDetailsType, IndexMetadata, Manifest, pb as table_pb};
use lance_table::system_index::frag_reuse::is_frag_reuse_index_entry;
use prost::{Message, Name};
use prost_types::Any;

use super::scalar::IndexDetails;
use super::segment::{index_details_have_reader, index_is_usable, unsupported_index_version};
use super::vector::VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY;
use crate::Dataset;

pub mod history;

fn details_type_name(details: &Any) -> &str {
    details
        .type_url
        .rsplit_once('/')
        .map_or(details.type_url.as_str(), |(_, name)| name)
}

fn is_mem_wal_index_entry(index: &IndexMetadata) -> bool {
    index.name == MEM_WAL_INDEX_NAME
        && index.index_details.as_ref().is_some_and(|details| {
            details_type_name(details)
                .eq_ignore_ascii_case(&table_pb::MemWalIndexDetails::full_name())
        })
}

#[cfg(test)]
use lance_table::feature_flags::FLAG_FRAG_REUSE_WITH_STABLE_ROW_IDS;
#[cfg(test)]
pub use lance_table_runtime::frag_reuse::apply_frag_reuse_with_stable_row_ids_flag;
pub use lance_table_runtime::frag_reuse::has_frag_reuse_with_stable_row_ids;

pub(super) enum JsonTargetSupport {
    /// Decodable non-nested scalar target with a known reader and supported version.
    Supported {
        target: Any,
        target_supports_batch: bool,
        target_is_row_addrs: bool,
    },
    /// Undecodable protobuf or missing `target_details`.
    Corrupt(String),
    /// Nested JSON, vector, inverted, unknown reader, or newer target version.
    Unsupported(String),
}

pub(super) fn inspect_json_target(details: &Any) -> JsonTargetSupport {
    let Ok(json) = lance_index::pb::JsonIndexDetails::decode(details.value.as_slice()) else {
        return JsonTargetSupport::Corrupt("a JSON index whose details cannot be decoded".into());
    };
    let Some(target) = json.target_details.as_ref() else {
        return JsonTargetSupport::Corrupt("a JSON index without target index details".into());
    };
    let target_type_name = details_type_name(target);
    let target_display = display_type_from_url(&target.type_url);
    match IndexDetailsType::from_url(&target.type_url) {
        Some(IndexDetailsType::Json) => {
            return JsonTargetSupport::Unsupported(
                "a JSON index wrapping a nested JSON index, which does not apply the fragment \
                 reuse index"
                    .into(),
            );
        }
        Some(IndexDetailsType::Vector) => {
            return JsonTargetSupport::Unsupported(
                "a JSON index wrapping a vector index, which is not supported".into(),
            );
        }
        Some(IndexDetailsType::Inverted) => {
            return JsonTargetSupport::Unsupported(
                "a JSON index wrapping an inverted index, which is not supported".into(),
            );
        }
        _ => {}
    }
    if !index_details_have_reader(&target.type_url) {
        return JsonTargetSupport::Unsupported(format!(
            "a JSON index wrapping `{target_type_name}`, which is not known to this build of Lance"
        ));
    }
    let Ok(target_plugin) =
        super::scalar::SCALAR_INDEX_PLUGIN_REGISTRY.get_plugin_by_details(target)
    else {
        return JsonTargetSupport::Unsupported(format!(
            "a JSON index wrapping `{target_type_name}`, which has no scalar plugin in this build \
             of Lance"
        ));
    };
    let target_version = json.effective_target_version(target);
    if target_version > target_plugin.version() {
        return JsonTargetSupport::Unsupported(format!(
            "a JSON index wrapping a {target_display} index at version {target_version}, which is \
             not known to this build of Lance (it supports up to version {})",
            target_plugin.version()
        ));
    }
    let target_is_row_addrs =
        lance_table::format::index_details_are_row_addrs(target, target_version as i32);
    JsonTargetSupport::Supported {
        target: target.clone(),
        target_supports_batch: target_plugin.supports_batch_row_id_remapping(),
        target_is_row_addrs,
    }
}

pub(super) fn scalar_details_support_batch_remapping(
    details: &Any,
    plugin: &dyn ScalarIndexPlugin,
) -> bool {
    if IndexDetailsType::from_url(&details.type_url) == Some(IndexDetailsType::Json) {
        matches!(
            inspect_json_target(details),
            JsonTargetSupport::Supported {
                target_supports_batch: true,
                ..
            }
        )
    } else {
        plugin.supports_batch_row_id_remapping()
    }
}

pub(super) fn index_effective_results_are_row_addrs(index: &IndexMetadata) -> bool {
    if !index.results_are_row_addrs() {
        return false;
    }
    let Some(details) = index.index_details.as_deref() else {
        return false;
    };
    if IndexDetailsType::from_url(&details.type_url) == Some(IndexDetailsType::Json) {
        matches!(
            inspect_json_target(details),
            JsonTargetSupport::Supported {
                target_is_row_addrs: true,
                ..
            }
        )
    } else {
        true
    }
}

/// `supports_batch_row_id_remapping` is only a proxy for applying the legacy
/// fragment reuse index on load, so every admitted type needs a query test on
/// that path.
fn address_index_incompatibility(index: &IndexMetadata) -> Option<String> {
    let Some(details) = index.index_details.as_ref() else {
        return Some("a legacy index without type details, which stores stable row IDs".into());
    };
    let type_name = details_type_name(details);
    let display_type = display_type_from_url(&details.type_url);
    if !index_details_have_reader(&details.type_url) {
        return Some(format!(
            "an index of type `{type_name}`, which is not known to this build of Lance"
        ));
    }
    if let Some(max_supported_version) = unsupported_index_version(index) {
        return Some(format!(
            "a {display_type} index at version {}, which is not known to this build of Lance \
             (it supports up to version {max_supported_version})",
            index.index_version
        ));
    }
    if !index.results_are_row_addrs() {
        return Some(format!(
            "a {display_type} index, which stores stable row IDs"
        ));
    }
    if IndexDetailsType::from_url(&details.type_url) == Some(IndexDetailsType::Json) {
        return match inspect_json_target(details) {
            JsonTargetSupport::Corrupt(reason) | JsonTargetSupport::Unsupported(reason) => {
                Some(reason)
            }
            JsonTargetSupport::Supported {
                target,
                target_supports_batch,
                target_is_row_addrs,
            } => {
                let target_display = display_type_from_url(&target.type_url);
                if !target_is_row_addrs {
                    Some(format!(
                        "a JSON index wrapping a {target_display} index, which stores stable row IDs"
                    ))
                } else if !target_supports_batch {
                    Some(format!(
                        "a JSON index wrapping a {target_display} index, which does not apply the \
                         fragment reuse index"
                    ))
                } else {
                    None
                }
            }
        };
    }
    // Vector indices have no scalar plugin; the IVF loader applies the
    // fragment reuse index to every vector subtype it opens.
    let index_details = IndexDetails(details.clone());
    let applies_frag_reuse = index_details.is_vector()
        || index_details
            .get_plugin()
            .is_ok_and(|plugin| plugin.supports_batch_row_id_remapping());
    if !applies_frag_reuse {
        return Some(format!(
            "a {display_type} index, which does not apply the fragment reuse index"
        ));
    }
    None
}

fn ordinary_index_incompatibility(index: &IndexMetadata) -> Option<String> {
    if is_frag_reuse_index_entry(index) || is_mem_wal_index_entry(index) {
        return None;
    }
    address_index_incompatibility(index)
}

fn incompatible_indices(indices: &[IndexMetadata]) -> Vec<(&IndexMetadata, String)> {
    indices
        .iter()
        .filter_map(|index| ordinary_index_incompatibility(index).map(|reason| (index, reason)))
        .collect()
}

fn list_incompatible(incompatible: &[(&IndexMetadata, String)]) -> String {
    incompatible
        .iter()
        .map(|(index, reason)| format!("`{}` ({}): {reason}", index.name, index.uuid))
        .collect::<Vec<_>>()
        .join("; ")
}

/// The publication check as `publish_manifest` composes it: table shape, then user indices.
#[cfg(test)]
fn validate_frag_reuse_with_stable_row_ids(
    manifest: &Manifest,
    indices: &[IndexMetadata],
) -> Result<()> {
    if !lance_table_runtime::frag_reuse::validate_stable_row_id_fri_shape(manifest, indices)? {
        return Ok(());
    }
    validate_stable_row_id_user_indices(manifest, indices)
}

pub fn validate_stable_row_id_user_indices(
    manifest: &Manifest,
    indices: &[IndexMetadata],
) -> Result<()> {
    let version = manifest.version;
    let incompatible = incompatible_indices(indices);
    if incompatible.is_empty() {
        return Ok(());
    }
    let listed = list_incompatible(&incompatible);
    let vector_hint = if incompatible.iter().any(|(index, _)| {
        !index.results_are_row_addrs()
            && index
                .index_details
                .as_ref()
                .is_some_and(|details| IndexDetails(details.clone()).is_vector())
    }) {
        format!(
            " For fresh vector builds, set `{VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY}` to \
             \"true\" and use a non-legacy index file version without precomputed IVF \
             partitions, shuffle buffers or partition artifacts to store row addresses."
        )
    } else {
        String::new()
    };
    Err(Error::invalid_input(format!(
        "Cannot commit version {version}: the dataset uses stable row IDs and carries a \
         fragment reuse index, which is applied to every index as row-address moves, so each \
         index must be one this build of Lance can confirm stores row addresses and applies \
         the fragment reuse index. These indices cannot be confirmed: {listed}.{vector_hint}"
    )))
}

/// The recording check as compaction planning composes it: table format, then indices.
///
/// Returns `Ok(())` immediately on manifests that do not use stable row IDs.
pub fn ensure_frag_reuse_recording_allowed(
    manifest: &Manifest,
    indices: &[IndexMetadata],
) -> Result<()> {
    if !manifest.uses_stable_row_ids() {
        return Ok(());
    }
    lance_table_runtime::frag_reuse::validate_stable_row_id_recording_format(manifest, indices)?;
    validate_compaction_index_recording(indices)
}

pub fn validate_compaction_index_recording(indices: &[IndexMetadata]) -> Result<()> {
    let incompatible = incompatible_indices(indices);
    if incompatible.is_empty() {
        return Ok(());
    }
    let listed = list_incompatible(&incompatible);
    Err(Error::invalid_input(format!(
        "Cannot compact with defer_index_remap: on a dataset with stable row IDs, every \
         index must store row addresses and apply the fragment reuse index. These indices \
         cannot be confirmed: {listed}. For index types without fragment reuse support, \
         use defer_index_remap=false only if there are no pending remaps from an earlier \
         compaction."
    )))
}

pub fn ensure_index_allowed_with_frag_reuse(
    manifest: &Manifest,
    existing_indices: &[IndexMetadata],
    index: &IndexMetadata,
) -> Result<()> {
    if !has_frag_reuse_with_stable_row_ids(manifest, existing_indices) {
        return Ok(());
    }
    match ordinary_index_incompatibility(index) {
        None => Ok(()),
        Some(reason) => Err(Error::invalid_input(format!(
            "Cannot create index `{}`: the dataset uses stable row IDs and carries a fragment \
             reuse index, which would be applied to this index as row-address moves, and it \
             is {reason}. On such a dataset only indices that store row addresses and apply \
             the fragment reuse index can be created",
            index.name
        ))),
    }
}

/// Refuses, before training, a vector build that would store stable row IDs.
/// The caller supplies the effective domain, including any inherited from a segment.
/// Metadata is loaded only for a row-ID build on a dataset with stable row IDs.
/// The built index is checked again by [`ensure_index_allowed_with_frag_reuse`].
pub async fn ensure_vector_build_allowed_with_frag_reuse_for_dataset(
    dataset: &Dataset,
    stores_row_addrs: bool,
    column: &str,
) -> Result<()> {
    if !dataset.manifest.uses_stable_row_ids() || stores_row_addrs {
        return Ok(());
    }
    let existing_indices = super::loading::load_all_indices(dataset).await?;
    if !has_frag_reuse_with_stable_row_ids(&dataset.manifest, &existing_indices) {
        return Ok(());
    }
    Err(Error::invalid_input(format!(
        "Cannot create a vector index on column `{column}`: the dataset uses stable row IDs \
         and carries a fragment reuse index, which would be applied to the index as \
         row-address moves, and this vector build would store stable row IDs (vector builds \
         on stable row IDs do unless `{VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY}` is set to \
         \"true\", and the legacy index file version and precomputed IVF partitions, shuffle \
         buffers or partition artifacts always do even when it is set). On such a dataset \
         only indices that store row addresses and apply the fragment reuse index can be \
         created"
    )))
}

/// Only meaningful where [`has_frag_reuse_with_stable_row_ids`] holds.
pub fn is_hidden_by_frag_reuse(index: &IndexMetadata) -> bool {
    ordinary_index_incompatibility(index).is_some()
}

pub fn warn_about_indices_hidden_by_frag_reuse(manifest: &Manifest, indices: &[IndexMetadata]) {
    if !has_frag_reuse_with_stable_row_ids(manifest, indices) {
        return;
    }
    for (index, reason) in incompatible_indices(indices) {
        // Unreadable indices are already reported by `warn_about_unsupported_indices`.
        if index_is_usable(index) {
            log::warn!(
                "Index {} is not used: the dataset uses stable row IDs and carries a fragment \
                 reuse index, and the index is {reason}",
                index.name,
            );
        }
    }
}

/// Backstop for callers that load an index from the full list, not the usable
/// view that already hides incompatible indices.
pub fn ensure_frag_reuse_applies(
    manifest: &Manifest,
    indices: &[IndexMetadata],
    index: &IndexMetadata,
) -> Result<()> {
    if !has_frag_reuse_with_stable_row_ids(manifest, indices) {
        return Ok(());
    }
    match ordinary_index_incompatibility(index) {
        None => Ok(()),
        Some(reason) => Err(Error::invalid_input(format!(
            "Refusing to apply the fragment reuse index to index `{}` ({}): the dataset uses \
             stable row IDs and the index is {reason}",
            index.name, index.uuid
        ))),
    }
}

#[cfg(test)]
pub mod tests {
    use lance_core::datatypes::FieldId;
    use std::collections::HashMap;
    use std::sync::Arc;

    use arrow_array::types::{Float32Type, Int32Type};
    use arrow_array::{Array, Float32Array, Int32Array, RecordBatchIterator};
    use lance_core::ROW_ADDR;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_datagen::{Dimension, array, gen_batch};
    use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::optimize::OptimizeOptions;
    use lance_index::progress::IndexBuildProgress;
    use lance_index::scalar::btree::BTREE_INDEX_VERSION;
    use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
    use lance_index::vector::ivf::IvfBuildParams;
    use lance_index::{IndexType, VECTOR_ROW_ADDR_DOMAIN_VERSION, pb, pbold};
    use lance_linalg::distance::MetricType;
    use lance_table::feature_flags::{FLAG_FRAGMENT_REUSE_INDEX, FLAG_STABLE_ROW_IDS};
    use lance_table::format::DataStorageFormat;
    use lance_table::io::commit::write_manifest_file_to_path;
    use lance_table::system_index::frag_reuse::{
        FragDigest, FragReuseGroup, FragReuseIndexDetails, FragReuseVersion,
    };
    use prost_types::Any;
    use roaring::{RoaringBitmap, RoaringTreemap};
    use rstest::rstest;

    use super::*;
    use crate::Dataset;
    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use crate::dataset::transaction::{Operation, TransactionBuilder};
    use crate::dataset::{CommitBuilder, WriteParams};
    use crate::index::frag_reuse::build_frag_reuse_index_metadata;
    use crate::index::vector::{
        IndexFileVersion, VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY, VectorIndexParams,
    };
    use crate::index::{
        DatasetIndexExt,
        loading::{DatasetIndexInternalExt, load_all_indices},
    };
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

    lance_testing::define_stage_event_progress!(RecordingProgress, IndexBuildProgress, Result<()>);

    fn index_with(name: &str, details: Option<Any>, index_version: i32) -> IndexMetadata {
        IndexMetadata {
            uuid: uuid::Uuid::new_v4(),
            name: name.to_string(),
            fields: vec![FieldId::from(0)],
            covering_fields: vec![],
            dataset_version: 1,
            fragment_bitmap: Some(RoaringBitmap::from_iter([0])),
            index_details: details.map(Arc::new),
            index_version,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        }
    }

    fn details<M: prost::Name>(message: &M) -> Option<Any> {
        Some(Any::from_msg(message).unwrap())
    }

    /// What a list-element index records today: a B-tree target at its
    /// current version, with Arrow row key encoding.
    fn list_element_details() -> Option<Any> {
        details(&pb::ListElementIndexDetails {
            key_field_ids: vec![2, 3],
            keys: vec!["label".to_string(), "confidence".to_string()],
            key_types: vec!["string".to_string(), "float".to_string()],
            key_encoding: pb::ListElementKeyEncoding::ArrowRowV1.into(),
            target_details: details(&pbold::BTreeIndexDetails::default()),
            target_index_version: BTREE_INDEX_VERSION,
        })
    }

    fn foreign(type_name: &str) -> Option<Any> {
        Some(Any {
            type_url: format!("type.googleapis.com/{type_name}"),
            value: vec![],
        })
    }

    fn json_over(target: Option<Any>) -> Option<Any> {
        json_over_version(target, None)
    }

    fn json_over_version(target: Option<Any>, target_index_version: Option<u32>) -> Option<Any> {
        details(&pb::JsonIndexDetails {
            path: "x".to_string(),
            target_details: target,
            target_data_type: pb::JsonTargetDataType::Unspecified as i32,
            target_index_version,
        })
    }

    fn undecodable_json() -> Option<Any> {
        details(&pb::JsonIndexDetails::default()).map(|details| Any {
            type_url: details.type_url,
            value: vec![0xff; 4],
        })
    }

    fn newer_than_supported<M: prost::Name>(message: &M) -> i32 {
        let details = IndexDetails(Arc::new(Any::from_msg(message).unwrap()));
        details.index_version().unwrap() as i32 + 1
    }

    #[rstest]
    #[case::zone_map(details(&pbold::ZoneMapIndexDetails::default()), 0, true)]
    #[case::bloom_filter(details(&pb::BloomFilterIndexDetails::default()), 0, true)]
    #[case::btree(details(&pbold::BTreeIndexDetails::default()), 1, true)]
    #[case::legacy_btree(details(&pbold::BTreeIndexDetails::default()), 0, false)]
    #[case::list_element(list_element_details(), 0, true)]
    #[case::bitmap(details(&pbold::BitmapIndexDetails::default()), 0, false)]
    #[case::label_list(details(&pbold::LabelListIndexDetails::default()), 0, false)]
    #[case::ngram(details(&pbold::NGramIndexDetails::default()), 0, false)]
    #[case::ngram_address_domain(details(&pbold::NGramIndexDetails::default()), 1, true)]
    #[case::rtree(details(&pb::RTreeIndexDetails::default()), 0, false)]
    #[case::rtree_address_domain(details(&pb::RTreeIndexDetails::default()), 1, true)]
    #[case::inverted(details(&pbold::InvertedIndexDetails::default()), 0, false)]
    #[case::inverted_address_domain(details(&pbold::InvertedIndexDetails::default()), 4, true)]
    #[case::vector(
        details(&pb::VectorIndexDetails::default()),
        VECTOR_ROW_ADDR_DOMAIN_VERSION as i32,
        true
    )]
    #[case::legacy_vector(
        details(&pb::VectorIndexDetails::default()),
        VECTOR_ROW_ADDR_DOMAIN_VERSION as i32 - 1,
        false
    )]
    #[case::fm(details(&pb::FmIndexDetails::default()), 0, true)]
    #[case::min_hash(details(&pb::MinHashLshIndexDetails::default()), 0, false)]
    #[case::min_hash_address_domain(details(&pb::MinHashLshIndexDetails::default()), 1, true)]
    #[case::json(details(&pb::JsonIndexDetails::default()), 0, false)]
    #[case::json_v1_missing_target(details(&pb::JsonIndexDetails::default()), 1, false)]
    #[case::json_v0_over_zone_map(
        json_over(details(&pbold::ZoneMapIndexDetails::default())),
        0,
        false
    )]
    #[case::json_v1_over_zone_map(
        json_over_version(details(&pbold::ZoneMapIndexDetails::default()), Some(0)),
        1,
        true
    )]
    #[case::json_v1_over_bloom_filter(
        json_over_version(details(&pb::BloomFilterIndexDetails::default()), Some(0)),
        1,
        true
    )]
    #[case::json_v1_over_fm(
        json_over_version(details(&pb::FmIndexDetails::default()), Some(0)),
        1,
        true
    )]
    #[case::json_v0_over_btree(json_over(details(&pbold::BTreeIndexDetails::default())), 0, false)]
    #[case::json_v1_over_legacy_btree_none(
        json_over(details(&pbold::BTreeIndexDetails::default())),
        1,
        false
    )]
    #[case::json_v1_over_legacy_btree_v0(
        json_over_version(details(&pbold::BTreeIndexDetails::default()), Some(0)),
        1,
        false
    )]
    #[case::json_v1_over_address_domain_btree(
        json_over_version(details(&pbold::BTreeIndexDetails::default()), Some(1)),
        1,
        true
    )]
    #[case::json_v1_over_bitmap_v0(
        json_over_version(details(&pbold::BitmapIndexDetails::default()), Some(0)),
        1,
        false
    )]
    #[case::json_v1_over_bitmap_v1(
        json_over_version(details(&pbold::BitmapIndexDetails::default()), Some(1)),
        1,
        true
    )]
    #[case::json_v1_over_label_list_v1(
        json_over_version(details(&pbold::LabelListIndexDetails::default()), Some(1)),
        1,
        false
    )]
    #[case::json_v1_over_label_list_v2(
        json_over_version(details(&pbold::LabelListIndexDetails::default()), Some(2)),
        1,
        true
    )]
    #[case::json_v1_over_ngram_v0(
        json_over_version(details(&pbold::NGramIndexDetails::default()), Some(0)),
        1,
        false
    )]
    #[case::json_v1_over_ngram_v1(
        json_over_version(details(&pbold::NGramIndexDetails::default()), Some(1)),
        1,
        true
    )]
    #[case::json_v1_over_rtree_v0(
        json_over_version(details(&pb::RTreeIndexDetails::default()), Some(0)),
        1,
        false
    )]
    #[case::json_v1_over_rtree_v1(
        json_over_version(details(&pb::RTreeIndexDetails::default()), Some(1)),
        1,
        true
    )]
    #[case::json_v1_over_minhash_v0(
        json_over_version(details(&pb::MinHashLshIndexDetails::default()), Some(0)),
        1,
        false
    )]
    #[case::json_v1_over_minhash_v1(
        json_over_version(details(&pb::MinHashLshIndexDetails::default()), Some(1)),
        1,
        true
    )]
    #[case::json_v1_over_nested_json(
        json_over_version(
            json_over_version(details(&pbold::BTreeIndexDetails::default()), Some(1)),
            Some(1)
        ),
        1,
        false
    )]
    #[case::json_v1_over_vector(
        json_over_version(
            details(&pb::VectorIndexDetails::default()),
            Some(VECTOR_ROW_ADDR_DOMAIN_VERSION)
        ),
        1,
        false
    )]
    #[case::json_v1_over_inverted(
        json_over_version(details(&pbold::InvertedIndexDetails::default()), Some(4)),
        1,
        false
    )]
    #[case::json_v1_over_unknown_target(
        json_over_version(foreign("example.ForeignIndexDetails"), Some(0)),
        1,
        false
    )]
    #[case::json_v1_over_future_target_version(
        json_over_version(
            details(&pbold::BTreeIndexDetails::default()),
            Some(newer_than_supported(&pbold::BTreeIndexDetails::default()) as u32)
        ),
        1,
        false
    )]
    #[case::json_v1_over_legacy_no_batch(
        json_over_version(
            details(&crate::index::scalar::legacy_no_batch_test::LegacyNoBatchTestIndexDetails {}),
            Some(0)
        ),
        1,
        false
    )]
    #[case::undecodable_json(undecodable_json(), 0, false)]
    #[case::undecodable_json_v1(undecodable_json(), 1, false)]
    #[case::legacy_without_details(None, 0, false)]
    #[case::unknown_type(foreign("example.ForeignIndexDetails"), 0, false)]
    #[case::zone_map_look_alike(foreign("example.ZoneMapIndexDetails"), 0, false)]
    #[case::zone_map_from_a_newer_build(
        details(&pbold::ZoneMapIndexDetails::default()),
        newer_than_supported(&pbold::ZoneMapIndexDetails::default()),
        false
    )]
    fn test_only_proven_address_indices_are_compatible(
        #[case] index_details: Option<Any>,
        #[case] index_version: i32,
        #[case] is_compatible: bool,
    ) {
        let index = index_with("idx", index_details, index_version);
        assert_eq!(
            address_index_incompatibility(&index).is_none(),
            is_compatible
        );
        assert_eq!(is_hidden_by_frag_reuse(&index), !is_compatible);
    }

    #[test]
    fn test_system_indices_are_recognized_by_name_and_type() {
        let frag_reuse = index_with(
            FRAG_REUSE_INDEX_NAME,
            details(&table_pb::FragmentReuseIndexDetails::default()),
            0,
        );
        let mem_wal = index_with(
            MEM_WAL_INDEX_NAME,
            details(&table_pb::MemWalIndexDetails::default()),
            0,
        );
        assert!(is_frag_reuse_index_entry(&frag_reuse));
        assert!(!is_hidden_by_frag_reuse(&frag_reuse));
        assert!(!is_hidden_by_frag_reuse(&mem_wal));

        let btree = details(&pbold::BTreeIndexDetails::default());
        for borrowed in [
            index_with(FRAG_REUSE_INDEX_NAME, btree.clone(), 0),
            index_with(MEM_WAL_INDEX_NAME, btree, 0),
            index_with(FRAG_REUSE_INDEX_NAME, None, 0),
            index_with(MEM_WAL_INDEX_NAME, None, 0),
        ] {
            assert!(!is_frag_reuse_index_entry(&borrowed), "{borrowed:?}");
            assert!(is_hidden_by_frag_reuse(&borrowed), "{borrowed:?}");
        }
    }

    fn stable_row_id_manifest() -> Manifest {
        let arrow_schema = arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "i",
            arrow_schema::DataType::Int32,
            false,
        )]);
        let mut manifest = Manifest::new(
            lance_core::datatypes::Schema::try_from(&arrow_schema).unwrap(),
            Arc::new(vec![]),
            DataStorageFormat::default(),
            HashMap::new(),
        );
        manifest.reader_feature_flags |= FLAG_STABLE_ROW_IDS;
        manifest.writer_feature_flags |= FLAG_STABLE_ROW_IDS;
        manifest
    }

    fn frag_reuse_entry(index_version: i32) -> IndexMetadata {
        index_with(
            FRAG_REUSE_INDEX_NAME,
            details(&table_pb::FragmentReuseIndexDetails::default()),
            index_version,
        )
    }

    #[test]
    fn test_publication_policy_and_invariant() {
        let manifest = stable_row_id_manifest();
        let zone_map = index_with(
            "zone_map",
            details(&pbold::ZoneMapIndexDetails::default()),
            0,
        );
        let valid = vec![frag_reuse_entry(0), zone_map.clone()];
        validate_frag_reuse_with_stable_row_ids(&manifest, &valid).unwrap();

        let mut without_stable_row_ids = manifest.clone();
        without_stable_row_ids.reader_feature_flags = 0;
        without_stable_row_ids.writer_feature_flags = 0;
        let bitmap = index_with("bitmap", details(&pbold::BitmapIndexDetails::default()), 0);
        validate_frag_reuse_with_stable_row_ids(
            &without_stable_row_ids,
            &[frag_reuse_entry(0), bitmap.clone()],
        )
        .unwrap();
        validate_frag_reuse_with_stable_row_ids(&manifest, std::slice::from_ref(&bitmap)).unwrap();

        // A tagged history is allowed beside indices storing row addresses.
        validate_frag_reuse_with_stable_row_ids(
            &manifest,
            &[frag_reuse_entry(1), zone_map.clone()],
        )
        .unwrap();

        for (indices, expected) in [
            (
                vec![frag_reuse_entry(0), frag_reuse_entry(0)],
                "exactly one is allowed",
            ),
            (vec![frag_reuse_entry(2)], "index_version 2"),
            (vec![frag_reuse_entry(0), zone_map, bitmap], "`bitmap`"),
            (
                vec![
                    frag_reuse_entry(0),
                    index_with(
                        "vec_idx",
                        details(&pb::VectorIndexDetails::default()),
                        VECTOR_ROW_ADDR_DOMAIN_VERSION as i32 - 1,
                    ),
                ],
                VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY,
            ),
        ] {
            let error = validate_frag_reuse_with_stable_row_ids(&manifest, &indices).unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            let message = error.to_string();
            assert!(message.contains(expected), "{message}");
            for advice in ["retry", "drain", "delete"] {
                assert!(!message.to_lowercase().contains(advice), "{message}");
            }
        }
    }

    #[test]
    fn test_recording_policy() {
        let zone_map = index_with(
            "zone_map",
            details(&pbold::ZoneMapIndexDetails::default()),
            0,
        );
        let bitmap = index_with("bitmap", details(&pbold::BitmapIndexDetails::default()), 0);
        let manifest = stable_row_id_manifest();
        ensure_frag_reuse_recording_allowed(&manifest, &[frag_reuse_entry(0), zone_map.clone()])
            .unwrap();

        let mut flagged = manifest.clone();
        flagged.reader_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
        flagged.writer_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
        for (manifest, indices) in [(&flagged, vec![]), (&manifest, vec![frag_reuse_entry(1)])] {
            let error = ensure_frag_reuse_recording_allowed(manifest, &indices).unwrap_err();
            assert!(matches!(error, Error::NotSupported { .. }), "{error}");
            assert!(error.to_string().contains("tagged"), "{error}");
        }

        let result =
            ensure_frag_reuse_recording_allowed(&manifest, &[zone_map.clone(), bitmap.clone()]);
        assert!(
            !result
                .as_ref()
                .unwrap_err()
                .to_string()
                .contains("`zone_map`")
        );
        assert_rejected(result, "`bitmap`");

        // Non-SRID manifests always pass regardless of sticky tagged-FRI flag,
        // tagged entry, or legacy row-ID indices.
        let mut non_srid_flagged = flagged;
        non_srid_flagged.reader_feature_flags &= !FLAG_STABLE_ROW_IDS;
        non_srid_flagged.writer_feature_flags &= !FLAG_STABLE_ROW_IDS;
        ensure_frag_reuse_recording_allowed(
            &non_srid_flagged,
            &[frag_reuse_entry(1), zone_map, bitmap],
        )
        .unwrap();

        // Field dependencies are maintained by ordinary schema commits. The
        // recording gate only needs to establish row-address compatibility.
        let mut list_index = index_with("detections_idx", list_element_details(), 0);
        list_index
            .fields
            .extend([FieldId::from(2), FieldId::from(3)]);
        assert!(address_index_incompatibility(&list_index).is_none());
        ensure_frag_reuse_recording_allowed(&manifest, std::slice::from_ref(&list_index)).unwrap();
    }

    #[test]
    fn test_deferred_compaction_reports_address_indices_without_remap_support() {
        let btree = details(&pbold::BTreeIndexDetails::default());
        let compatible = [
            index_with("id_idx", btree.clone(), 1),
            index_with("doc_idx", json_over_version(btree.clone(), Some(1)), 1),
            index_with("text_idx", details(&pb::FmIndexDetails::default()), 0),
            index_with(
                "hash_idx",
                details(&pb::MinHashLshIndexDetails::default()),
                1,
            ),
        ];
        assert!(compatible.iter().all(IndexMetadata::results_are_row_addrs));
        ensure_frag_reuse_recording_allowed(&stable_row_id_manifest(), &compatible).unwrap();

        // Incompatible JSON targets and legacy/unsupported plugins still fail closed.
        let incompatible = [
            index_with("id_idx", btree.clone(), 1),
            index_with(
                "bad_json_target",
                json_over_version(details(&pbold::LabelListIndexDetails::default()), Some(1)),
                1,
            ),
            index_with(
                "nested_json",
                json_over_version(json_over_version(btree.clone(), Some(1)), Some(1)),
                1,
            ),
            index_with(
                "legacy_plugin",
                details(
                    &crate::index::scalar::legacy_no_batch_test::LegacyNoBatchTestIndexDetails {},
                ),
                0,
            ),
        ];
        let error = ensure_frag_reuse_recording_allowed(&stable_row_id_manifest(), &incompatible)
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        let message = error.to_string();
        assert!(!message.contains("`id_idx`"), "{message}");
        for name in ["bad_json_target", "nested_json", "legacy_plugin"] {
            assert!(message.contains(&format!("`{name}`")), "{message}");
        }
        assert!(message.contains("defer_index_remap=false"), "{message}");
        assert!(message.contains("no pending remaps"), "{message}");
    }

    async fn stable_row_id_dataset(uri: &str) -> Dataset {
        gen_batch()
            .col("i", array::step::<Int32Type>())
            .col(
                "category",
                array::cycle_utf8_literals(&["a", "b", "c", "d"]),
            )
            .col("vec", array::rand_vec::<Float32Type>(Dimension::from(4)))
            .into_dataset_with_params(
                uri,
                FragmentCount::from(3),
                FragmentRowCount::from(20),
                Some(WriteParams {
                    enable_stable_row_ids: true,
                    max_rows_per_file: 20,
                    ..Default::default()
                }),
            )
            .await
            .unwrap()
    }

    async fn empty_frag_reuse_index(dataset: &Dataset, bitmap: RoaringBitmap) -> IndexMetadata {
        build_frag_reuse_index_metadata(
            dataset,
            None,
            FragReuseIndexDetails { versions: vec![] },
            bitmap,
        )
        .await
        .unwrap()
    }

    async fn commit_new_indices(
        dataset: &mut Dataset,
        new_indices: Vec<IndexMetadata>,
    ) -> Result<()> {
        let transaction = TransactionBuilder::new(
            dataset.manifest.version,
            Operation::CreateIndex {
                new_indices,
                removed_indices: vec![],
            },
        )
        .build();
        dataset
            .apply_commit(transaction, &Default::default(), &Default::default())
            .await
    }

    /// Publishes below `write_manifest_file`'s checks, as another writer could.
    pub async fn plant(dataset: &mut Dataset, indices: Vec<IndexMetadata>) {
        let mut manifest = dataset.manifest.as_ref().clone();
        manifest.version += 1;
        manifest.transaction_file = None;
        manifest.transaction_section = None;
        apply_frag_reuse_with_stable_row_ids_flag(&mut manifest, &indices);
        let location = dataset
            .table_state
            .commit_handler
            .commit(
                &mut manifest,
                Some(indices),
                &dataset.table_state.base,
                &dataset.table_state.storage,
                write_manifest_file_to_path,
                dataset.table_state.manifest_location.naming_scheme,
                None,
            )
            .await
            .unwrap();
        *dataset = dataset.checkout_version(location.version).await.unwrap();
    }

    fn has_flag(dataset: &Dataset) -> bool {
        let flag = FLAG_FRAG_REUSE_WITH_STABLE_ROW_IDS;
        let in_reader = dataset.manifest.reader_feature_flags & flag != 0;
        let in_writer = dataset.manifest.writer_feature_flags & flag != 0;
        assert_eq!(in_reader, in_writer, "the flag must be set in both words");
        in_reader
    }

    async fn create_index(
        dataset: &mut Dataset,
        column: &str,
        index_type: IndexType,
        params: &dyn lance_index::IndexParams,
    ) -> Result<()> {
        dataset
            .create_index_builder(&[column], index_type, params)
            .name(format!("{column}_idx"))
            .await
            .map(|_| ())
    }

    fn assert_rejected(result: Result<()>, expected: &str) {
        let error = result.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        let message = error.to_string();
        assert!(message.contains(expected), "{message}");
        for advice in ["retry", "drain", "delete"] {
            assert!(!message.to_lowercase().contains(advice), "{message}");
        }
    }

    #[tokio::test]
    async fn test_flag_is_derived_for_every_version() {
        let dir = TempStrDir::default();
        let uri = format!("{}/source", dir.as_str());
        let mut dataset = stable_row_id_dataset(&uri).await;
        create_index(
            &mut dataset,
            "i",
            IndexType::ZoneMap,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
        )
        .await
        .unwrap();
        assert!(!has_flag(&dataset));
        let without_entry = dataset.version().version;

        let frag_reuse = empty_frag_reuse_index(&dataset, RoaringBitmap::new()).await;
        commit_new_indices(&mut dataset, vec![frag_reuse])
            .await
            .unwrap();
        assert!(has_flag(&dataset));

        dataset.append(five_rows(), None).await.unwrap();
        assert!(has_flag(&dataset));
        dataset.delete("i < 3").await.unwrap();
        assert!(has_flag(&dataset));

        let version = dataset.version().version;
        let shallow = dataset
            .shallow_clone(&format!("{}/shallow", dir.as_str()), version, None)
            .await
            .unwrap();
        assert!(shallow.manifest.uses_stable_row_ids());
        assert!(has_flag(&shallow));
        let deep = dataset
            .deep_clone(&format!("{}/deep", dir.as_str()), version, None)
            .await
            .unwrap();
        assert!(deep.manifest.uses_stable_row_ids());
        assert!(has_flag(&deep));

        let error = dataset.drop_index(FRAG_REUSE_INDEX_NAME).await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(has_flag(&dataset));
        let mut restored = dataset.checkout_version(without_entry).await.unwrap();
        restored.restore().await.unwrap();
        assert!(!has_flag(&restored));
    }

    #[tokio::test]
    async fn test_flag_is_not_set_without_stable_row_ids() {
        let mut dataset = gen_batch()
            .col("i", array::step::<Int32Type>())
            .col("category", array::cycle_utf8_literals(&["a", "b"]))
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(10))
            .await
            .unwrap();
        create_index(
            &mut dataset,
            "category",
            IndexType::Bitmap,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap),
        )
        .await
        .unwrap();
        let frag_reuse = empty_frag_reuse_index(&dataset, RoaringBitmap::new()).await;
        commit_new_indices(&mut dataset, vec![frag_reuse])
            .await
            .unwrap();
        assert!(dataset.frag_reuse_index().await.unwrap().is_some());
        assert!(!has_flag(&dataset));
    }

    #[derive(Clone, Copy, Debug)]
    enum Publication {
        Create,
        DetachedCreate,
        Rewrite,
    }

    #[rstest]
    #[case::create_index(Publication::Create)]
    #[case::detached_create_index(Publication::DetachedCreate)]
    #[case::rewrite_carrying_frag_reuse_index(Publication::Rewrite)]
    #[tokio::test]
    async fn test_publication_rejects_an_incompatible_index(#[case] publication: Publication) {
        let mut dataset = stable_row_id_dataset("memory://").await;
        // A fresh Inverted index always trains in row-address domain, so a
        // row-id-domain one (the incompatible case this test exercises) is
        // simulated by relabeling a freshly built segment's `index_version`
        // down -- the same trick `results_are_row_addrs` itself relies on to
        // tell the two apart.
        let segment = dataset
            .create_index_builder(
                &["category"],
                IndexType::Inverted,
                &ScalarIndexParams::for_builtin(BuiltinIndexType::Inverted),
            )
            .name("category_idx".to_string())
            .train(false)
            .execute_uncommitted()
            .await
            .unwrap();
        let legacy_segment = crate::utils::test::as_legacy_row_id_segment(segment);
        dataset
            .commit_existing_index_segments("category_idx", "category", vec![legacy_segment])
            .await
            .unwrap();
        let version = dataset.version().version;
        let frag_reuse = empty_frag_reuse_index(&dataset, RoaringBitmap::new()).await;
        let result = match publication {
            Publication::Create => commit_new_indices(&mut dataset, vec![frag_reuse]).await,
            Publication::DetachedCreate => {
                let transaction = TransactionBuilder::new(
                    version,
                    Operation::CreateIndex {
                        new_indices: vec![frag_reuse],
                        removed_indices: vec![],
                    },
                )
                .build();
                CommitBuilder::new(Arc::new(dataset.clone()))
                    .with_detached(true)
                    .execute(transaction)
                    .await
                    .map(|_| ())
            }
            Publication::Rewrite => {
                let transaction = TransactionBuilder::new(
                    version,
                    Operation::Rewrite {
                        groups: vec![],
                        rewritten_indices: vec![],
                        frag_reuse_index: Some(frag_reuse),
                    },
                )
                .build();
                dataset
                    .apply_commit(transaction, &Default::default(), &Default::default())
                    .await
            }
        };
        assert_rejected(result, "`category_idx`");
        dataset.checkout_latest().await.unwrap();
        assert_eq!(dataset.version().version, version);
    }

    /// Typed requests ignore the params' index type; generic ones resolve it.
    #[rstest]
    #[case::typed_zone_map("i", IndexType::ZoneMap, ScalarIndexParams::default(), None)]
    #[case::generic_zone_map(
        "i",
        IndexType::Scalar,
        ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
        None
    )]
    // BTree always stores row addresses now, so it applies the fragment
    // reuse index like ZoneMap/Bitmap and is no longer rejected here.
    #[case::generic_default_btree("i", IndexType::Scalar, ScalarIndexParams::default(), None)]
    #[case::typed_btree_with_zone_map_params(
        "i",
        IndexType::BTree,
        ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
        None
    )]
    // Bitmap also always stores row addresses now, so it is no longer rejected
    // here either -- see the generic_default_btree case above.
    #[case::typed_bitmap("i", IndexType::Bitmap, ScalarIndexParams::default(), None)]
    // NGram also stores row addresses now; it needs a text column, hence the
    // different column here.
    #[case::typed_ngram("category", IndexType::NGram, ScalarIndexParams::default(), None)]
    // Inverted also always stores row addresses now, so it is no longer
    // rejected here either -- see the generic_default_btree case above.
    #[case::typed_inverted(
        "category",
        IndexType::Inverted,
        ScalarIndexParams::for_builtin(BuiltinIndexType::Inverted),
        None
    )]
    // FM and MinHash LSH now store row addresses and apply the fragment reuse
    // index, so creating them under FRI succeeds.
    #[case::typed_fm(
        "category",
        IndexType::Fm,
        ScalarIndexParams::for_builtin(BuiltinIndexType::Fm),
        None
    )]
    #[case::typed_minhash_lsh(
        "category",
        IndexType::MinHashLsh,
        ScalarIndexParams::default(),
        None
    )]
    // Custom plugins without batch row-id remapping are still refused.
    #[case::legacy_no_batch(
        "category",
        IndexType::Scalar,
        ScalarIndexParams::new("LegacyNoBatchTest".to_string()),
        Some("LegacyNoBatchTest")
    )]
    #[tokio::test]
    async fn test_create_scalar_index_under_frag_reuse(
        #[case] column: &str,
        #[case] index_type: IndexType,
        #[case] params: ScalarIndexParams,
        #[case] rejected_type: Option<&str>,
    ) {
        let mut dataset = stable_row_id_dataset("memory://").await;
        let frag_reuse = empty_frag_reuse_index(&dataset, RoaringBitmap::new()).await;
        commit_new_indices(&mut dataset, vec![frag_reuse])
            .await
            .unwrap();
        let version = dataset.version().version;

        let result = create_index(&mut dataset, column, index_type, &params).await;
        match rejected_type {
            None => result.unwrap(),
            Some(type_name) => {
                let message = result.as_ref().unwrap_err().to_string();
                assert!(
                    message.contains(&format!("Cannot create index `{column}_idx`")),
                    "{message}"
                );
                assert_rejected(result, type_name);
                dataset.checkout_latest().await.unwrap();
                assert_eq!(dataset.version().version, version);
            }
        }
    }

    fn legacy_ivf_pq() -> VectorIndexParams {
        let mut params = VectorIndexParams::ivf_pq(1, 8, 2, MetricType::L2, 50);
        params.version(IndexFileVersion::Legacy);
        params
    }

    async fn opt_into_row_addr_domain(dataset: &mut Dataset) {
        dataset
            .update_config([(VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY, "true")])
            .await
            .unwrap();
    }

    fn ivf_flat_with(precompute: impl FnOnce(&mut IvfBuildParams)) -> VectorIndexParams {
        let mut ivf = IvfBuildParams::new(1);
        precompute(&mut ivf);
        VectorIndexParams::with_ivf_flat_params(MetricType::L2, ivf)
    }

    /// Without the row-address-domain opt-in every vector build stores row
    /// IDs. With it, the legacy writer and precomputed inputs still do. The
    /// precomputed inputs don't exist, so a build that got past the refusal
    /// would fail with a different error.
    #[rstest]
    #[case::not_opted_in(
        IndexType::IvfFlat,
        VectorIndexParams::ivf_flat(1, MetricType::L2),
        false
    )]
    #[case::legacy_writer(IndexType::IvfPq, legacy_ivf_pq(), true)]
    #[case::precomputed_partitions(
        IndexType::IvfFlat,
        ivf_flat_with(|ivf| ivf.precomputed_partitions_file = Some("memory://missing".into())),
        true
    )]
    #[case::precomputed_shuffle_buffers(
        IndexType::IvfFlat,
        ivf_flat_with(|ivf| {
            ivf.precomputed_shuffle_buffers = Some(("missing".into(), vec!["buffer".into()]))
        }),
        true
    )]
    #[case::precomputed_partition_artifact(
        IndexType::IvfFlat,
        ivf_flat_with(|ivf| {
            ivf.precomputed_partition_artifact_uri = Some("memory://missing".into())
        }),
        true
    )]
    #[tokio::test]
    async fn test_row_id_vector_builds_are_refused_before_training(
        #[case] index_type: IndexType,
        #[case] params: VectorIndexParams,
        #[case] is_opted_in: bool,
        #[values(false, true)] segment_build: bool,
    ) {
        let mut dataset = stable_row_id_dataset("memory://").await;
        if is_opted_in {
            opt_into_row_addr_domain(&mut dataset).await;
        }
        let frag_reuse = empty_frag_reuse_index(&dataset, RoaringBitmap::new()).await;
        commit_new_indices(&mut dataset, vec![frag_reuse])
            .await
            .unwrap();

        let result = if segment_build {
            crate::index::IndexSegmentBuilder::new(&dataset, &["vec"], index_type, &params)
                .execute()
                .await
                .map(|_| ())
        } else {
            create_index(&mut dataset, "vec", index_type, &params).await
        };
        let message = result.as_ref().unwrap_err().to_string();
        assert!(
            message.contains(VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY),
            "{message}"
        );
        assert_rejected(result, "Cannot create a vector index on column `vec`");
    }

    #[rstest]
    #[tokio::test]
    async fn test_vector_definition_training_preserves_domain_under_frag_reuse(
        #[values(None, Some(20))] max_rows_per_task: Option<u64>,
        #[values(None, Some(20))] max_rows_per_segment: Option<u64>,
    ) {
        let mut dataset = stable_row_id_dataset("memory://").await;
        opt_into_row_addr_domain(&mut dataset).await;
        dataset
            .create_index_builder(
                &["vec"],
                IndexType::IvfFlat,
                &VectorIndexParams::ivf_flat(1, MetricType::L2),
            )
            .name("vec_idx".to_string())
            .train(false)
            .await
            .unwrap();
        let frag_reuse = empty_frag_reuse_index(&dataset, RoaringBitmap::new()).await;
        commit_new_indices(&mut dataset, vec![frag_reuse])
            .await
            .unwrap();
        dataset
            .update_config([(VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY, "false")])
            .await
            .unwrap();

        let progress = Arc::new(RecordingProgress::default());
        let options = OptimizeOptions::default()
            .max_rows_per_task(max_rows_per_task)
            .max_rows_per_segment(max_rows_per_segment)
            .progress(progress.clone());
        dataset.optimize_indices(&options).await.unwrap();
        assert!(!progress.recorded_events().is_empty());
        let segments = dataset.load_indices_by_name("vec_idx").await.unwrap();
        assert!(!segments.is_empty());
        assert!(segments.iter().all(|index| index.results_are_row_addrs()));
        assert!(
            dataset
                .unindexed_fragments("vec_idx")
                .await
                .unwrap()
                .is_empty()
        );
    }

    #[rstest]
    #[tokio::test]
    async fn test_vector_definition_with_too_few_vectors_stays_noop_under_frag_reuse(
        #[values(None, Some(20))] max_rows_per_task: Option<u64>,
        #[values(None, Some(20))] max_rows_per_segment: Option<u64>,
    ) {
        let mut dataset = gen_batch()
            .col("i", array::step::<Int32Type>())
            .col("category", array::cycle_utf8_literals(&["a", "b"]))
            .col("vec", array::rand_vec::<Float32Type>(Dimension::from(4)))
            .into_dataset_with_params(
                "memory://",
                FragmentCount::from(1),
                FragmentRowCount::from(5),
                Some(WriteParams {
                    enable_stable_row_ids: true,
                    max_rows_per_file: 5,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        opt_into_row_addr_domain(&mut dataset).await;
        dataset
            .create_index_builder(
                &["vec"],
                IndexType::IvfPq,
                &VectorIndexParams::ivf_pq(2, 8, 2, MetricType::L2, 50),
            )
            .name("vec_idx".to_string())
            .train(false)
            .await
            .unwrap();
        let frag_reuse = empty_frag_reuse_index(&dataset, RoaringBitmap::new()).await;
        commit_new_indices(&mut dataset, vec![frag_reuse])
            .await
            .unwrap();
        dataset
            .update_config([(VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY, "false")])
            .await
            .unwrap();

        let version = dataset.version().version;
        let progress = Arc::new(RecordingProgress::default());
        let options = OptimizeOptions::default()
            .max_rows_per_task(max_rows_per_task)
            .max_rows_per_segment(max_rows_per_segment)
            .progress(progress.clone());
        dataset.optimize_indices(&options).await.unwrap();
        assert!(progress.recorded_events().is_empty());
        assert_eq!(dataset.version().version, version);
    }

    #[tokio::test]
    async fn test_vector_index_segment_builder_is_refused_before_training_under_frag_reuse() {
        let mut dataset = stable_row_id_dataset("memory://").await;
        let frag_reuse = empty_frag_reuse_index(&dataset, RoaringBitmap::new()).await;
        commit_new_indices(&mut dataset, vec![frag_reuse])
            .await
            .unwrap();

        let progress = Arc::new(RecordingProgress::default());
        let params = VectorIndexParams::ivf_flat(1, MetricType::L2);
        let result = dataset
            .index_segment_builder(&["vec"], IndexType::IvfFlat, &params)
            .progress(progress.clone())
            .execute()
            .await
            .map(|_| ());
        assert!(
            progress.recorded_events().is_empty(),
            "an incompatible segment build must be rejected before training starts"
        );
        let message = result.as_ref().unwrap_err().to_string();
        assert!(
            message.contains(VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY),
            "{message}"
        );
        assert_rejected(result, "Cannot create a vector index on column `vec`");
    }

    #[tokio::test]
    async fn test_initialize_vector_index_is_refused_before_building_under_frag_reuse() {
        let source_dir = TempStrDir::default();
        let target_dir = TempStrDir::default();
        let mut source = stable_row_id_dataset(source_dir.as_str()).await;
        opt_into_row_addr_domain(&mut source).await;
        create_ivf_flat(&mut source).await;

        let mut target = stable_row_id_dataset(target_dir.as_str()).await;
        let frag_reuse = empty_frag_reuse_index(&target, RoaringBitmap::new()).await;
        commit_new_indices(&mut target, vec![frag_reuse])
            .await
            .unwrap();
        let version = target.version().version;
        let before_indices = load_all_indices(&target).await.unwrap();
        let indices_path = std::path::Path::new(target_dir.as_str()).join("_indices");
        let list_index_dirs = || -> Vec<String> {
            let mut entries = std::fs::read_dir(&indices_path)
                .map(|dir| {
                    dir.filter_map(|e| e.ok())
                        .map(|e| e.file_name().to_string_lossy().into_owned())
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            entries.sort();
            entries
        };
        let before_dirs = list_index_dirs();

        let result = target.initialize_index(&source, "vec_idx").await;
        let message = result.as_ref().unwrap_err().to_string();
        assert!(
            message.contains(VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY),
            "{message}"
        );
        assert_rejected(result, "Cannot create a vector index on column `vec`");
        target.checkout_latest().await.unwrap();
        assert_eq!(target.version().version, version);
        assert_eq!(
            load_all_indices(&target).await.unwrap().len(),
            before_indices.len()
        );
        assert_eq!(list_index_dirs(), before_dirs);
    }

    #[derive(Clone, Copy, Debug)]
    enum Republish {
        Append,
        Restore,
        ShallowClone,
        DeepClone,
    }

    fn five_rows() -> impl arrow_array::RecordBatchReader + Send + 'static {
        let batch = gen_batch()
            .col("i", array::step_custom::<Int32Type>(1000, 1))
            .col("category", array::cycle_utf8_literals(&["a"]))
            .col("vec", array::rand_vec::<Float32Type>(Dimension::from(4)))
            .into_batch_rows(lance_datagen::RowCount::from(5))
            .unwrap();
        let schema = batch.schema();
        RecordBatchIterator::new(vec![Ok(batch)], schema)
    }

    #[rstest]
    #[case::append(Republish::Append)]
    #[case::restore(Republish::Restore)]
    #[case::shallow_clone(Republish::ShallowClone)]
    #[case::deep_clone(Republish::DeepClone)]
    #[tokio::test]
    async fn test_planted_incompatible_state_cannot_be_republished(#[case] operation: Republish) {
        let dir = TempStrDir::default();
        let uri = format!("{}/source", dir.as_str());
        let mut dataset = stable_row_id_dataset(&uri).await;
        // A fresh Inverted index always trains in row-address domain, so a
        // row-id-domain one (the incompatible case this test plants) is
        // simulated by relabeling a freshly built segment's `index_version`
        // down -- the same trick `results_are_row_addrs` itself relies on to
        // tell the two apart.
        let segment = dataset
            .create_index_builder(
                &["category"],
                IndexType::Inverted,
                &ScalarIndexParams::for_builtin(BuiltinIndexType::Inverted),
            )
            .name("category_idx".to_string())
            .train(false)
            .execute_uncommitted()
            .await
            .unwrap();
        let legacy_segment = crate::utils::test::as_legacy_row_id_segment(segment);
        dataset
            .commit_existing_index_segments("category_idx", "category", vec![legacy_segment])
            .await
            .unwrap();
        let mut indices = load_all_indices(&dataset).await.unwrap().as_ref().clone();
        indices.push(empty_frag_reuse_index(&dataset, RoaringBitmap::new()).await);
        plant(&mut dataset, indices).await;
        let planted_version = dataset.version().version;
        let clone_uri = format!("{}/clone", dir.as_str());

        let (result, latest_version) = match operation {
            Republish::Append => (dataset.append(five_rows(), None).await, planted_version),
            Republish::Restore => {
                dataset.drop_index("category_idx").await.unwrap();
                let mut planted = dataset.checkout_version(planted_version).await.unwrap();
                (planted.restore().await, planted_version + 1)
            }
            Republish::ShallowClone => (
                dataset
                    .shallow_clone(&clone_uri, planted_version, None)
                    .await
                    .map(|_| ()),
                planted_version,
            ),
            Republish::DeepClone => (
                dataset
                    .deep_clone(&clone_uri, planted_version, None)
                    .await
                    .map(|_| ()),
                planted_version,
            ),
        };
        assert_rejected(result, "`category_idx`");
        let latest = Dataset::open(&uri).await.unwrap();
        assert_eq!(latest.version().version, latest_version);
        assert!(Dataset::open(&clone_uri).await.is_err());
    }

    #[rstest]
    #[case::append(false)]
    #[case::delete(true)]
    #[tokio::test]
    async fn test_index_from_a_newer_build_blocks_writes(#[case] is_delete: bool) {
        let mut dataset = stable_row_id_dataset("memory://").await;
        create_index(
            &mut dataset,
            "i",
            IndexType::ZoneMap,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
        )
        .await
        .unwrap();
        let mut indices = load_all_indices(&dataset).await.unwrap().as_ref().clone();
        for index in indices.iter_mut() {
            index.index_version += 1;
        }
        indices.push(empty_frag_reuse_index(&dataset, RoaringBitmap::new()).await);
        plant(&mut dataset, indices).await;
        let version = dataset.version().version;

        let result = if is_delete {
            dataset.delete("i < 3").await.map(|_| ())
        } else {
            dataset.append(five_rows(), None).await
        };
        let message = result.as_ref().unwrap_err().to_string();
        assert!(
            message.contains("not known to this build of Lance"),
            "{message}"
        );
        assert_rejected(result, "`i_idx`");
        dataset.checkout_latest().await.unwrap();
        assert_eq!(dataset.version().version, version);
    }

    async fn query_i(dataset: &Dataset, filter: &str, use_scalar_index: bool) -> Vec<i32> {
        let batch = dataset
            .scan()
            .filter(filter)
            .unwrap()
            .use_scalar_index(use_scalar_index)
            .try_into_batch()
            .await
            .unwrap();
        let mut values = batch["i"]
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values()
            .to_vec();
        values.sort_unstable();
        values
    }

    /// The Inverted index's stable row ids collide with compacted fragment 0's old
    /// addresses, so applying the fragment reuse index to it would lose rows.
    #[tokio::test]
    async fn test_incompatible_indices_are_hidden_from_readers() {
        let mut dataset = stable_row_id_dataset("memory://").await;
        let segment = dataset
            .create_index_builder(
                &["category"],
                IndexType::Inverted,
                &ScalarIndexParams::for_builtin(BuiltinIndexType::Inverted),
            )
            .execute_uncommitted()
            .await
            .unwrap();
        let legacy_segment = crate::utils::test::as_legacy_row_id_segment(segment);
        let name = legacy_segment.name.clone();
        dataset
            .commit_existing_index_segments(&name, "category", vec![legacy_segment])
            .await
            .unwrap();
        // The legacy IVF_PQ writer still stores row IDs.
        create_index(&mut dataset, "vec", IndexType::IvfPq, &legacy_ivf_pq())
            .await
            .unwrap();
        dataset.delete("i < 5").await.unwrap();
        let expected = query_i(&dataset, "category = 'a'", false).await;

        // The fragment reuse index this compaction would have recorded.
        let old_fragments = dataset.manifest.fragments.as_ref().clone();
        let batch = dataset
            .scan()
            .with_row_address()
            .try_into_batch()
            .await
            .unwrap();
        let old_addresses: RoaringTreemap = batch[ROW_ADDR]
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .unwrap()
            .values()
            .iter()
            .copied()
            .collect();
        let read_version = dataset.version().version;
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 1_000,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        let new_fragments = dataset.manifest.fragments.as_ref().clone();
        let mut changed_row_addrs = Vec::new();
        old_addresses
            .serialize_into(&mut changed_row_addrs)
            .unwrap();
        let details = FragReuseIndexDetails {
            versions: vec![FragReuseVersion {
                dataset_version: read_version,
                groups: vec![FragReuseGroup {
                    changed_row_addrs,
                    old_frags: old_fragments.iter().map(FragDigest::from).collect(),
                    new_frags: new_fragments.iter().map(FragDigest::from).collect(),
                }],
            }],
        };
        let new_bitmap = new_fragments.iter().map(|f| f.id as u32).collect();
        let frag_reuse = build_frag_reuse_index_metadata(&dataset, None, details, new_bitmap)
            .await
            .unwrap();
        let mut indices = load_all_indices(&dataset).await.unwrap().as_ref().clone();
        indices.push(frag_reuse);
        plant(&mut dataset, indices).await;

        assert_eq!(query_i(&dataset, "category = 'a'", true).await, expected);
        let query = Float32Array::from(vec![0.5; 4]);
        let nearest = |use_index: bool| {
            let dataset = dataset.clone();
            let query = query.clone();
            async move {
                let batch = dataset
                    .scan()
                    .nearest("vec", &query, 5)
                    .unwrap()
                    .use_index(use_index)
                    .try_into_batch()
                    .await
                    .unwrap();
                batch["i"]
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            }
        };
        assert_eq!(nearest(true).await, nearest(false).await);

        let visible = dataset.load_indices().await.unwrap();
        assert!(
            visible
                .iter()
                .all(|index| index.name != "category_idx" && index.name != "vec_idx"),
            "{visible:?}"
        );
        assert!(
            dataset
                .load_index_by_name("category_idx")
                .await
                .unwrap()
                .is_none()
        );
        let all_indices = load_all_indices(&dataset).await.unwrap();
        let hidden = |name: &str| {
            all_indices
                .iter()
                .find(|index| index.name == name)
                .unwrap()
                .clone()
        };
        let bitmap = hidden("category_idx");
        let error = dataset
            .open_scalar_index("category", &bitmap.uuid, &NoOpMetricsCollector)
            .await
            .err()
            .unwrap();
        assert!(error.to_string().contains("does not exist"), "{error}");

        // Metadata from the full list reaches the remapper's backstop.
        let error = crate::index::scalar::open_scalar_index(
            &dataset,
            "category",
            &bitmap,
            &NoOpMetricsCollector,
        )
        .await
        .err()
        .unwrap();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("Refusing to apply the fragment reuse index to index `category_idx`"),
            "{error}"
        );
        let error = crate::index::frag_reuse::open_row_id_remapping(
            &dataset,
            &hidden("vec_idx"),
            &NoOpMetricsCollector,
        )
        .await
        .err()
        .unwrap();
        assert!(
            error
                .to_string()
                .contains("Refusing to apply the fragment reuse index to index `vec_idx`"),
            "{error}"
        );
    }

    async fn create_ivf_flat(dataset: &mut Dataset) {
        create_index(
            dataset,
            "vec",
            IndexType::IvfFlat,
            &VectorIndexParams::ivf_flat(1, MetricType::L2),
        )
        .await
        .unwrap();
    }

    /// Rows of later fragments have stable row IDs that differ from their
    /// addresses, so a vector index read in the wrong domain would lose them.
    /// An index built under the fragment reuse index trains through it, and a
    /// deletion after the compaction is masked in the address domain.
    #[rstest]
    #[case::built_before_compaction(false)]
    #[case::built_after_compaction(true)]
    #[tokio::test]
    async fn test_address_vector_index_applies_frag_reuse(
        #[case] is_built_after_compaction: bool,
        #[values(None, Some(20))] max_rows_per_task: Option<u64>,
        #[values(None, Some(20))] max_rows_per_segment: Option<u64>,
    ) {
        let mut dataset = stable_row_id_dataset("memory://").await;
        opt_into_row_addr_domain(&mut dataset).await;
        if !is_built_after_compaction {
            create_ivf_flat(&mut dataset).await;
        }
        let segment_uuids = |indices: &[IndexMetadata]| {
            indices
                .iter()
                .filter(|index| index.name == "vec_idx")
                .map(|index| index.uuid)
                .collect::<Vec<_>>()
        };
        let before = dataset.load_indices().await.unwrap();
        dataset.delete("i % 7 = 0").await.unwrap();

        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 1_000,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(dataset.manifest.fragments.len(), 1);
        assert!(dataset.frag_reuse_index().await.unwrap().is_some());
        if is_built_after_compaction {
            create_ivf_flat(&mut dataset).await;
        } else {
            let after = dataset.load_indices().await.unwrap();
            assert_eq!(segment_uuids(&after), segment_uuids(&before));
        }
        let indices = dataset.load_indices().await.unwrap();
        let vector_segments = indices
            .iter()
            .filter(|index| index.name == "vec_idx")
            .collect::<Vec<_>>();
        assert!(!vector_segments.is_empty());
        assert!(
            vector_segments
                .iter()
                .all(|index| index.results_are_row_addrs())
        );

        dataset
            .update_config([(VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY, "false")])
            .await
            .unwrap();
        let version = dataset.version().version;
        let progress = Arc::new(RecordingProgress::default());
        let options = OptimizeOptions::retrain()
            .max_rows_per_task(max_rows_per_task)
            .max_rows_per_segment(max_rows_per_segment)
            .progress(progress.clone());
        let result = dataset.optimize_indices(&options).await;
        assert!(
            progress.recorded_events().is_empty(),
            "an incompatible retrain must be rejected before training starts"
        );
        let message = result.as_ref().unwrap_err().to_string();
        assert!(
            message.contains(VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY),
            "{message}"
        );
        assert_rejected(result, "Cannot create a vector index on column `vec`");
        dataset.checkout_latest().await.unwrap();
        assert_eq!(dataset.version().version, version);
        assert_eq!(
            segment_uuids(&dataset.load_indices().await.unwrap()),
            segment_uuids(&indices)
        );

        dataset.delete("i = 41").await.unwrap();

        // k exceeds the 50 live rows (60 minus the 10 deleted), so both scans
        // return every row.
        let query = Float32Array::from(vec![0.5; 4]);
        let nearest = |dataset: Dataset, use_index: bool| {
            let query = query.clone();
            async move {
                let mut scanner = dataset.scan();
                scanner
                    .nearest("vec", &query, 60)
                    .unwrap()
                    .use_index(use_index)
                    .with_row_id();
                // Only the index answers, so a row it loses stays lost.
                if use_index {
                    scanner.fast_search();
                }
                let batch = scanner.try_into_batch().await.unwrap();
                let i = batch["i"].as_any().downcast_ref::<Int32Array>().unwrap();
                let row_id = batch[lance_core::ROW_ID]
                    .as_any()
                    .downcast_ref::<arrow_array::UInt64Array>()
                    .unwrap();
                i.values()
                    .iter()
                    .copied()
                    .zip(row_id.values().iter().copied())
                    .collect::<Vec<_>>()
            }
        };
        let flat = nearest(dataset.clone(), false).await;
        assert_eq!(flat.len(), 50);
        assert!(flat.iter().any(|(i, _)| *i >= 40), "{flat:?}");
        assert!(flat.iter().all(|(i, _)| *i != 41), "{flat:?}");
        assert_eq!(nearest(dataset.clone(), true).await, flat);

        opt_into_row_addr_domain(&mut dataset).await;
        dataset.optimize_indices(&options).await.unwrap();
        assert!(
            dataset
                .load_indices_by_name("vec_idx")
                .await
                .unwrap()
                .iter()
                .all(|index| index.results_are_row_addrs())
        );
        assert_eq!(nearest(dataset.clone(), true).await, flat);
    }

    #[tokio::test]
    async fn test_vector_optimize_preserves_retrain_false_and_non_fri_retrain() {
        // Counterexample 1: with pending FRI and the config key turned off,
        // delta optimization (`retrain=False`) preserves the existing address
        // domain and succeeds.
        let mut dataset = stable_row_id_dataset("memory://").await;
        opt_into_row_addr_domain(&mut dataset).await;
        create_ivf_flat(&mut dataset).await;
        dataset.delete("i % 7 = 0").await.unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 1_000,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        dataset
            .update_config([(VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY, "false")])
            .await
            .unwrap();
        dataset.append(five_rows(), None).await.unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        assert!(
            dataset
                .load_indices_by_name("vec_idx")
                .await
                .unwrap()
                .iter()
                .all(|index| index.results_are_row_addrs())
        );
        let query = Float32Array::from(vec![0.5; 4]);
        let nearest = |dataset: Dataset, use_index: bool| {
            let query = query.clone();
            async move {
                let mut scanner = dataset.scan();
                scanner
                    .nearest("vec", &query, 60)
                    .unwrap()
                    .use_index(use_index)
                    .with_row_id();
                if use_index {
                    scanner.fast_search();
                }
                let batch = scanner.try_into_batch().await.unwrap();
                let i = batch["i"].as_any().downcast_ref::<Int32Array>().unwrap();
                let row_id = batch[lance_core::ROW_ID]
                    .as_any()
                    .downcast_ref::<arrow_array::UInt64Array>()
                    .unwrap();
                i.values()
                    .iter()
                    .copied()
                    .zip(row_id.values().iter().copied())
                    .collect::<Vec<_>>()
            }
        };
        let flat = nearest(dataset.clone(), false).await;
        assert_eq!(flat.len(), 56);
        assert!(flat.iter().any(|(i, _)| *i >= 1000), "{flat:?}");
        assert_eq!(nearest(dataset.clone(), true).await, flat);

        // Counterexample 2: without a pending FRI, `retrain=True` with the
        // config key off is not rejected.
        let mut no_fri = stable_row_id_dataset("memory://").await;
        opt_into_row_addr_domain(&mut no_fri).await;
        create_ivf_flat(&mut no_fri).await;
        no_fri
            .update_config([(VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY, "false")])
            .await
            .unwrap();
        no_fri
            .optimize_indices(&OptimizeOptions::retrain())
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn test_rewrite_skips_the_frag_reuse_index_bitmap() {
        let mut dataset = stable_row_id_dataset("memory://").await;
        let frag_reuse = empty_frag_reuse_index(&dataset, RoaringBitmap::from_iter([1])).await;
        commit_new_indices(&mut dataset, vec![frag_reuse])
            .await
            .unwrap();

        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 1_000,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(dataset.manifest.fragments.len(), 1);
        assert!(dataset.frag_reuse_index().await.unwrap().is_some());
        assert!(has_flag(&dataset));
    }

    #[tokio::test]
    async fn test_empty_frag_reuse_index_is_still_present() {
        let mut dataset = stable_row_id_dataset("memory://").await;
        let frag_reuse = empty_frag_reuse_index(&dataset, RoaringBitmap::new()).await;
        commit_new_indices(&mut dataset, vec![frag_reuse])
            .await
            .unwrap();
        assert!(has_flag(&dataset));
        let frag_reuse = dataset.frag_reuse_index().await.unwrap().unwrap();
        assert!(frag_reuse.is_empty());
        let addresses = arrow_array::UInt64Array::from(vec![0_u64, 7, 1 << 32]);
        assert_eq!(
            frag_reuse.remap_row_ids_array(Arc::new(addresses.clone())),
            addresses
        );

        opt_into_row_addr_domain(&mut dataset).await;
        create_ivf_flat(&mut dataset).await;
        let bitmap = index_with(
            "category_idx",
            details(&pbold::BitmapIndexDetails::default()),
            0,
        );
        assert_rejected(
            commit_new_indices(&mut dataset, vec![bitmap]).await,
            "`category_idx`",
        );
        create_index(
            &mut dataset,
            "i",
            IndexType::ZoneMap,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
        )
        .await
        .unwrap();
    }

    #[rstest]
    #[case::frag_reuse_index_first(true)]
    #[case::inverted_first(false)]
    #[tokio::test]
    async fn test_racing_index_creation_is_rejected_after_rebase(#[case] frag_reuse_first: bool) {
        let dir = TempStrDir::default();
        let mut dataset = stable_row_id_dataset(dir.as_str()).await;
        let mut other = Dataset::open(dir.as_str()).await.unwrap();
        let frag_reuse = empty_frag_reuse_index(&dataset, RoaringBitmap::new()).await;
        let inverted_index = other
            .create_index_builder(
                &["category"],
                IndexType::Inverted,
                &ScalarIndexParams::for_builtin(BuiltinIndexType::Inverted),
            )
            .name("category_idx".to_string())
            .train(false)
            .execute_uncommitted()
            .await
            .unwrap();
        let inverted_index = crate::utils::test::as_legacy_row_id_segment(inverted_index);

        let result = if frag_reuse_first {
            commit_new_indices(&mut dataset, vec![frag_reuse])
                .await
                .unwrap();
            commit_new_indices(&mut other, vec![inverted_index]).await
        } else {
            commit_new_indices(&mut other, vec![inverted_index])
                .await
                .unwrap();
            commit_new_indices(&mut dataset, vec![frag_reuse]).await
        };
        assert_rejected(result, "`category_idx`");
        let latest = Dataset::open(dir.as_str()).await.unwrap();
        let winner_index = if frag_reuse_first {
            FRAG_REUSE_INDEX_NAME
        } else {
            "category_idx"
        };
        let latest_names: Vec<_> = load_all_indices(&latest)
            .await
            .unwrap()
            .iter()
            .map(|index| index.name.clone())
            .collect();
        assert_eq!(latest_names, vec![winner_index.to_string()]);
    }

    fn json_srid_batch(ids: std::ops::Range<i32>) -> arrow_array::RecordBatch {
        let mut json_meta = HashMap::new();
        json_meta.insert(
            lance_arrow::ARROW_EXT_NAME_KEY.to_string(),
            lance_arrow::json::ARROW_JSON_EXT_NAME.to_string(),
        );
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("i", arrow_schema::DataType::Int32, false),
            arrow_schema::Field::new("text", arrow_schema::DataType::Utf8, false),
            arrow_schema::Field::new("doc", arrow_schema::DataType::Utf8, false),
            arrow_schema::Field::new("json", arrow_schema::DataType::Utf8, false)
                .with_metadata(json_meta),
        ]));
        let texts: Vec<String> = ids
            .clone()
            .map(|i| format!("token_{i:03} common"))
            .collect();
        let docs: Vec<String> = ids
            .clone()
            .map(|i| {
                format!(
                    "row {i} cluster{} alpha beta gamma delta epsilon zeta eta theta iota kappa",
                    i % 4
                )
            })
            .collect();
        let jsons: Vec<String> = ids
            .clone()
            .map(|i| format!(r#"{{"v": {i}, "s": "tok_{i:03}"}}"#))
            .collect();
        arrow_array::RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from_iter_values(ids)),
                Arc::new(arrow_array::StringArray::from(texts)),
                Arc::new(arrow_array::StringArray::from(docs)),
                Arc::new(arrow_array::StringArray::from(jsons)),
            ],
        )
        .unwrap()
    }

    /// End-to-end v1 tagged FRI integration test covering FM, MinHash LSH, and JSON
    /// (over BTree, Bitmap, ZoneMap, BloomFilter, NGram, FM), plus SRID tagged-FRI
    /// exclusion and eager SRID remap verification:
    /// - StablePartition with >9 contiguous blocks under low-capacity LanceCache for FM;
    /// - warm & cold Scanner parity (including MinHashSearchExec);
    /// - distinct v1 fingerprint cache isolation;
    /// - `remap_column_index` -> `Remapped`;
    /// - negative check preserving SRID tagged-FRI exclusion (`frag_reuse_entry_appending`).
    #[tokio::test]
    async fn test_v1_tagged_fri_fm_minhash_json_and_cache_isolation_and_srid_exclusion() {
        use crate::dataset::builder::DatasetBuilder;
        use crate::dataset::optimize::remapping::remap_column_index;
        use crate::index::frag_reuse::frag_reuse_entry_appending;
        use crate::index::frag_reuse_reader::tests::prepare_partition;
        use crate::session::Session;
        use lance_index::scalar::json::JsonIndexParameters;
        use lance_index::scalar::minhash_lsh::MinHashQuery;
        use lance_table::transaction::{Operation, RewriteGroup, Transaction};

        let dir = TempStrDir::default();
        let uri = dir.as_str();
        // 30 rows across 10 fragments of 3 rows each -> stable partition produces >9 blocks.
        let batch = json_srid_batch(0..30);
        let schema = batch.schema();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            uri,
            Some(WriteParams {
                enable_stable_row_ids: false,
                max_rows_per_file: 3,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.fragments().len(), 10);

        // Create FM, MinHash LSH, and JSON over BTree, Bitmap, ZoneMap, BloomFilter, NGram, FM.
        dataset
            .create_index(
                &["text"],
                IndexType::Fm,
                Some("fm_idx".into()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::Fm),
                false,
            )
            .await
            .unwrap();
        let mh_params = ScalarIndexParams::for_builtin(BuiltinIndexType::MinHashLsh)
            .with_params(&serde_json::json!({"num_hashes": 32, "num_bands": 8}));
        dataset
            .create_index(
                &["doc"],
                IndexType::MinHashLsh,
                Some("mh_idx".into()),
                &mh_params,
                false,
            )
            .await
            .unwrap();

        let json_specs: &[(&str, &str, BuiltinIndexType)] = &[
            ("json_btree", "v", BuiltinIndexType::BTree),
            ("json_bitmap", "v", BuiltinIndexType::Bitmap),
            ("json_zonemap", "v", BuiltinIndexType::ZoneMap),
            ("json_bloom", "v", BuiltinIndexType::BloomFilter),
            ("json_ngram", "s", BuiltinIndexType::NGram),
            ("json_fm", "s", BuiltinIndexType::Fm),
        ];
        for &(name, path, ref target) in json_specs {
            let params: ScalarIndexParams =
                JsonIndexParameters::new(path, ScalarIndexParams::for_builtin(target.clone()))
                    .into();
            dataset
                .create_index(
                    &["json"],
                    IndexType::Scalar,
                    Some(name.into()),
                    &params,
                    false,
                )
                .await
                .unwrap();
        }

        // Delete a few rows so offsets shift inside compacted destinations.
        dataset.delete("i IN (2, 7, 14, 21)").await.unwrap();

        // Commit a v1 tagged StablePartition over all 10 source fragments into 2 destinations.
        dataset
            .apply_commit(
                Transaction::new(
                    dataset.manifest.version,
                    Operation::ReserveFragments { num_fragments: 20 },
                    None,
                ),
                &Default::default(),
                &Default::default(),
            )
            .await
            .unwrap();
        let old_fragments = dataset.fragments().to_vec();
        let source_ids: Vec<u64> = old_fragments.iter().map(|f| f.id).collect();
        let (transition, new_fragments) = prepare_partition(&dataset, &source_ids, 20).await;
        let fri = frag_reuse_entry_appending(&dataset, vec![transition])
            .await
            .unwrap();
        assert_eq!(fri.index_version, 1);
        let read_version = dataset.manifest.version;
        dataset = CommitBuilder::new(Arc::new(dataset))
            .execute(Transaction::new(
                read_version,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments,
                        new_fragments,
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index: Some(fri),
                },
                None,
            ))
            .await
            .unwrap();

        // Verify warm + cold (with low-capacity LanceCache) Scanner parity for FM, MinHash, and JSON.
        let low_cache_session = Arc::new(Session::new(
            64 * 1024, // 64 KiB index cache to force eviction/re-reads under StablePartition
            1024 * 1024,
            Default::default(),
        ));
        let cold = DatasetBuilder::from_uri(uri)
            .with_session(low_cache_session)
            .load()
            .await
            .unwrap();

        for handle in [&dataset, &cold] {
            // FM substring query
            assert_eq!(
                query_i(handle, "contains(text, 'token_019')", true).await,
                query_i(handle, "contains(text, 'token_019')", false).await
            );
            assert_eq!(
                query_i(handle, "contains(text, 'token_019')", true).await,
                vec![19]
            );
            assert_eq!(
                query_i(handle, "contains(text, 'token_014')", true).await,
                Vec::<i32>::new()
            );

            // MinHash search via MinHashSearchExec
            let mut scan = handle.scan();
            scan.minhash_search(MinHashQuery::new(
                "row 19 cluster3 alpha beta gamma delta epsilon zeta eta theta iota kappa",
                "doc",
            ))
            .unwrap()
            .limit(Some(1), None)
            .unwrap()
            .project(&["i"])
            .unwrap();
            let batch = scan.try_into_batch().await.unwrap();
            assert_eq!(
                batch["i"]
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values(),
                &[19]
            );

            // JSON queries (int path -> BTree/Bitmap/ZoneMap/BloomFilter, string path -> NGram/FM)
            for pred in [
                "json_get_int(json, 'v') = 19",
                "json_get_int(json, 'v') >= 15 AND json_get_int(json, 'v') <= 22",
                "contains(json_get_string(json, 's'), 'tok_019')",
            ] {
                assert_eq!(
                    query_i(handle, pred, true).await,
                    query_i(handle, pred, false).await,
                    "{pred}"
                );
            }
        }

        // Second StablePartition (distinct v1 fingerprint) on the same warm session proves
        // cache isolation across fingerprints.
        let old_fragments_2 = dataset.fragments().to_vec();
        let source_ids_2: Vec<u64> = old_fragments_2.iter().map(|f| f.id).collect();
        let (transition_2, new_fragments_2) = prepare_partition(&dataset, &source_ids_2, 25).await;
        let fri_2 = frag_reuse_entry_appending(&dataset, vec![transition_2])
            .await
            .unwrap();
        let read_version_2 = dataset.manifest.version;
        dataset = CommitBuilder::new(Arc::new(dataset))
            .execute(Transaction::new(
                read_version_2,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments: old_fragments_2,
                        new_fragments: new_fragments_2,
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index: Some(fri_2),
                },
                None,
            ))
            .await
            .unwrap();
        assert_eq!(
            query_i(&dataset, "contains(text, 'token_019')", true).await,
            vec![19]
        );
        assert_eq!(
            query_i(&dataset, "json_get_int(json, 'v') = 19", true).await,
            vec![19]
        );

        // `remap_column_index` succeeds (Remapped) for FM, MinHash LSH, and JSON, and
        // `local_fragment_aliases` + `remap_index` does NOT double-translate addresses.
        remap_column_index(&mut dataset, &["text"], Some("fm_idx".into()))
            .await
            .unwrap();
        remap_column_index(&mut dataset, &["doc"], Some("mh_idx".into()))
            .await
            .unwrap();
        for &(name, _, _) in json_specs {
            remap_column_index(&mut dataset, &["json"], Some(name.into()))
                .await
                .unwrap();
        }
        assert_eq!(
            query_i(&dataset, "contains(text, 'token_019')", true).await,
            vec![19]
        );
        assert_eq!(
            query_i(&dataset, "json_get_int(json, 'v') = 19", true).await,
            vec![19]
        );

        // Negative check: tagged v1 FRI histories remain excluded on SRID datasets,
        // while eager compaction on SRID cleanly remaps FM & JSON without double-remapping.
        let mut aliased_ds = Dataset::write(
            RecordBatchIterator::new(
                vec![Ok(json_srid_batch(0..8))],
                json_srid_batch(0..1).schema(),
            ),
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 4,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let srid_sources: Vec<u64> = aliased_ds.fragments().iter().map(|f| f.id).collect();
        let (srid_transition, _) = prepare_partition(&aliased_ds, &srid_sources, 10).await;
        let tagged_err = frag_reuse_entry_appending(&aliased_ds, vec![srid_transition])
            .await
            .unwrap_err();
        assert!(
            matches!(tagged_err, Error::NotSupported { .. }),
            "{tagged_err}"
        );
        assert!(
            tagged_err
                .to_string()
                .contains("Tagged fragment reuse histories"),
            "{tagged_err}"
        );
        aliased_ds
            .create_index(
                &["text"],
                IndexType::Fm,
                Some("fm_idx".into()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::Fm),
                false,
            )
            .await
            .unwrap();
        let params: ScalarIndexParams =
            JsonIndexParameters::new("v", ScalarIndexParams::for_builtin(BuiltinIndexType::BTree))
                .into();
        aliased_ds
            .create_index(
                &["json"],
                IndexType::Scalar,
                Some("json_idx".into()),
                &params,
                false,
            )
            .await
            .unwrap();
        // Compact fragment 0 + 1 into fragment 2 eagerly -> exercises remap without FRI.
        compact_files(
            &mut aliased_ds,
            CompactionOptions {
                target_rows_per_fragment: 100,
                defer_index_remap: false,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            query_i(&aliased_ds, "contains(text, 'token_005')", true).await,
            vec![5]
        );
        assert_eq!(
            query_i(&aliased_ds, "json_get_int(json, 'v') = 5", true).await,
            vec![5]
        );
    }

    /// Gate-1 Mandatory Verification #2:
    /// On a non-SRID table with a tagged FRI (`V1Translate`), consecutive JSON queries
    /// (covering `Json` v0 over `Fm`, `BTree`, `Bitmap`, `ZoneMap`, and snapshot-backed lazy
    /// `BloomFilter`) genuinely exercise `V1Translate` AND a warm cache handle hit; for
    /// snapshot-backed lazy `BloomFilter`, retaining the first live handle hits the warm
    /// fast path and releasing it exercises rebind cleanly.
    #[tokio::test]
    async fn test_non_srid_tagged_fri_json_warm_cache_hit_and_lazy_bloomfilter_rebind() {
        use crate::index::frag_reuse::{
            ResolvedRemapping, frag_reuse_entry_appending, open_row_id_remapping,
        };
        use crate::index::frag_reuse_reader::tests::prepare_partition;
        use crate::index::scalar::open_scalar_index;
        use lance_index::metrics::LocalMetricsCollector;
        use lance_index::scalar::json::JsonIndexParameters;
        use lance_table::transaction::{Operation, RewriteGroup, Transaction};

        let dir = TempStrDir::default();
        let batch = json_srid_batch(0..12);
        let schema = batch.schema();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            dir.as_str(),
            Some(WriteParams {
                enable_stable_row_ids: false,
                max_rows_per_file: 4,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let specs: &[(&str, &str, BuiltinIndexType)] = &[
            ("json_fm", "s", BuiltinIndexType::Fm),
            ("json_btree", "v", BuiltinIndexType::BTree),
            ("json_bitmap", "v", BuiltinIndexType::Bitmap),
            ("json_zonemap", "v", BuiltinIndexType::ZoneMap),
            ("json_bloom", "v", BuiltinIndexType::BloomFilter),
        ];
        for &(name, path, ref target) in specs {
            let params: ScalarIndexParams =
                JsonIndexParameters::new(path, ScalarIndexParams::for_builtin(target.clone()))
                    .into();
            dataset
                .create_index(
                    &["json"],
                    IndexType::Scalar,
                    Some(name.into()),
                    &params,
                    false,
                )
                .await
                .unwrap();
        }
        // Without stable row IDs, JSON segments stay at v0 (`JSON_ROW_ID_DOMAIN_VERSION`).
        for &(name, _, _) in specs {
            let seg = dataset.load_index_by_name(name).await.unwrap().unwrap();
            assert_eq!(seg.index_version, 0, "{name} should be v0 on non-SRID");
        }

        // Install a v1 tagged StablePartition over all fragments so every segment resolves
        // to `ResolvedRemapping::V1Translate`.
        dataset
            .apply_commit(
                Transaction::new(
                    dataset.manifest.version,
                    Operation::ReserveFragments { num_fragments: 10 },
                    None,
                ),
                &Default::default(),
                &Default::default(),
            )
            .await
            .unwrap();
        let old_fragments = dataset.fragments().to_vec();
        let source_ids: Vec<u64> = old_fragments.iter().map(|f| f.id).collect();
        let (transition, new_fragments) = prepare_partition(&dataset, &source_ids, 10).await;
        let fri = frag_reuse_entry_appending(&dataset, vec![transition])
            .await
            .unwrap();
        let read_version = dataset.manifest.version;
        dataset = CommitBuilder::new(Arc::new(dataset))
            .execute(Transaction::new(
                read_version,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments,
                        new_fragments,
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index: Some(fri),
                },
                None,
            ))
            .await
            .unwrap();

        dataset.index_cache.clear().await;
        for &(name, _, ref target) in specs {
            let seg = dataset.load_index_by_name(name).await.unwrap().unwrap();
            let resolved = open_row_id_remapping(&dataset, &seg, &NoOpMetricsCollector)
                .await
                .unwrap();
            assert!(
                matches!(resolved, Some((_, ResolvedRemapping::V1Translate { .. }))),
                "{name}: expected V1Translate, got {resolved:?}"
            );

            // First open: cold load (`index_loads == 1`).
            let cold_metrics = LocalMetricsCollector::default();
            let first = open_scalar_index(&dataset, "json", &seg, &cold_metrics)
                .await
                .unwrap();
            assert_eq!(
                cold_metrics
                    .index_loads
                    .load(std::sync::atomic::Ordering::Relaxed),
                1,
                "{name}: first open should be a cold load"
            );

            // Second open while retaining `first`: non-Bloom JSON targets reuse the
            // cached live `Arc<dyn ScalarIndex>`, while lazy BloomFilter targets
            // rebind per request from the cached snapshot without reloading from
            // storage so deferred reads stay bound to the caller's scheduler.
            let warm_metrics = LocalMetricsCollector::default();
            let second = open_scalar_index(&dataset, "json", &seg, &warm_metrics)
                .await
                .unwrap();
            assert_eq!(
                warm_metrics
                    .index_loads
                    .load(std::sync::atomic::Ordering::Relaxed),
                0,
                "{name}: second open must hit warm index cache without reloading"
            );
            if matches!(target, BuiltinIndexType::BloomFilter) {
                assert!(
                    !Arc::ptr_eq(&first, &second),
                    "{name}: warm hit must rebind lazy BloomFilter per request"
                );
            } else {
                assert!(
                    Arc::ptr_eq(&first, &second),
                    "{name}: warm hit should reuse the cached Arc<dyn ScalarIndex>"
                );
            }

            // Release both live handles, then open again to confirm post-release warm/rebind works
            // without triggering a cold reload.
            drop((first, second));
            let after_drop_metrics = LocalMetricsCollector::default();
            let _third = open_scalar_index(&dataset, "json", &seg, &after_drop_metrics)
                .await
                .unwrap();
            assert_eq!(
                after_drop_metrics
                    .index_loads
                    .load(std::sync::atomic::Ordering::Relaxed),
                0,
                "{name}: post-drop open must reuse warm/rebind cache without cold reload"
            );
        }

        // Verify consecutive Scanner queries return exact parity on the warm handle.
        for pred in [
            "contains(json_get_string(json, 's'), 'tok_007')",
            "json_get_int(json, 'v') = 7",
        ] {
            let expected = query_i(&dataset, pred, false).await;
            assert_eq!(expected, vec![7]);
            assert_eq!(query_i(&dataset, pred, true).await, expected);
            assert_eq!(query_i(&dataset, pred, true).await, expected);
        }
    }
}
