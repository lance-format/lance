// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Validation and capability rules for physical index segments.
//!
//! These predicates describe the persisted `IndexMetadata` contract. They do
//! not execute index algorithms; the concrete readers and mergers live under
//! their index-type modules.

// These helpers stay crate-visible so callers do not depend on private parameter types.
#![allow(clippy::redundant_pub_crate)]

use std::collections::HashSet;
use std::sync::Arc;

use lance_index::registry::{
    plugin_name_from_details_url, scalar_index_details_are_known, scalar_index_version,
};
use lance_index::scalar::btree::BTREE_LOOKUP_NAME;
use lance_index::scalar::inverted::is_inverted_details_type;
use lance_index::{INDEX_FILE_NAME, IndexType};
use lance_table::feature_flags::tracks_index_minor_versions;
use lance_table::format::{IndexDetailsType, IndexMetadata, Manifest};
use lance_table::system_index::is_system_index;
use roaring::RoaringBitmap;

use crate::index::scalar::{IndexDetails, index_details_type_matches};
use crate::{Error, Result};

/// Validate the segments and return the union of their stored fragment bitmaps.
pub(crate) fn validate_segment_metadata(
    index_name: &str,
    segments: &[IndexMetadata],
) -> Result<RoaringBitmap> {
    if segments.is_empty() {
        return Err(Error::invalid_input(
            "CreateIndex: at least one index segment is required".to_string(),
        ));
    }

    let mut seen_segment_ids = HashSet::with_capacity(segments.len());
    let mut covered_fragments = RoaringBitmap::new();
    for segment in segments {
        if !seen_segment_ids.insert(segment.uuid) {
            return Err(Error::invalid_input(format!(
                "CreateIndex: duplicate segment uuid {} for index '{}'",
                segment.uuid, index_name
            )));
        }
        let fragment_bitmap = segment.fragment_bitmap.as_ref().ok_or_else(|| {
            Error::invalid_input(format!(
                "CreateIndex: segment {} is missing fragment coverage",
                segment.uuid
            ))
        })?;
        if !covered_fragments.is_disjoint(fragment_bitmap) {
            return Err(Error::invalid_input(format!(
                "CreateIndex: overlapping fragment coverage in segment set for index '{}'",
                index_name
            )));
        }
        covered_fragments |= fragment_bitmap;
    }

    Ok(covered_fragments)
}

/// Ask the scalar index plugin whether the parameters of `incoming` segments
/// let them join `existing` ones (for example, MinHash signatures are only
/// comparable across segments built with the same hashing parameters).
/// Complements [`validate_segment_index_details`], which only checks that
/// segments share a details type. Vector indices and details without a plugin
/// are not checked.
pub(crate) fn validate_segment_params_compatible(
    existing: &[IndexMetadata],
    incoming: &[IndexMetadata],
) -> Result<()> {
    let Some(reference) = incoming
        .iter()
        .chain(existing.iter())
        .find_map(|segment| segment.index_details.as_ref())
    else {
        return Ok(());
    };
    let details = IndexDetails(reference.clone());
    let Ok(plugin) = details.get_plugin() else {
        return Ok(());
    };
    let existing_details: Vec<&prost_types::Any> = existing
        .iter()
        .filter_map(|segment| segment.index_details.as_deref())
        .collect();
    let incoming_details: Vec<&prost_types::Any> = incoming
        .iter()
        .filter_map(|segment| segment.index_details.as_deref())
        .collect();
    plugin.validate_new_segments_against_existing(&existing_details, &incoming_details)
}

/// Every segment of one commit must carry index details of the same type;
/// whether their parameters are compatible is the plugin's call, see
/// [`validate_segment_params_compatible`].
pub(crate) fn validate_segment_index_details(
    index_name: &str,
    segments: &[IndexMetadata],
) -> Result<()> {
    let mut type_url = None::<&str>;
    for segment in segments {
        let segment_type_url = segment.index_details.as_ref().ok_or_else(|| {
            Error::invalid_input(format!(
                "CreateIndex: segment {} is missing index details",
                segment.uuid
            ))
        })?;
        match type_url {
            Some(expected) if !index_details_type_matches(expected, &segment_type_url.type_url) => {
                return Err(Error::invalid_input(format!(
                    "CreateIndex: segment set for index '{}' mixes incompatible index detail types",
                    index_name
                )));
            }
            None => type_url = Some(segment_type_url.type_url.as_str()),
            Some(_) => {}
        }
    }

    Ok(())
}

/// Whether optimize can fold several segments of this kind into one without
/// rescanning the table. Delegates scalar merge support to [`ScalarIndexPlugin::supports_merge`],
/// plus legacy details-less BTree and JSON path wrappers over mergeable targets.
pub(crate) fn segment_has_merge_primitive(segment: &IndexMetadata) -> bool {
    segment_has_vector_details(segment)
        || segment_has_btree_details(segment)
        || segment.index_details.as_deref().is_some_and(|details| {
            super::scalar::SCALAR_INDEX_PLUGIN_REGISTRY
                .get_plugin_by_details(details)
                .is_ok_and(|plugin| plugin.supports_merge())
                || super::scalar::json::merge_target_type(details).is_some()
        })
}

/// Detect vector segments while preserving the legacy pre-details fallback.
///
/// Older vector segments may not have `VectorIndexDetails` in the manifest, so
/// we also recognize them by the legacy monolithic index file name.
#[doc(hidden)]
pub fn segment_has_vector_details(segment: &IndexMetadata) -> bool {
    segment.index_details.as_ref().map_or_else(
        || {
            segment
                .files
                .as_ref()
                .is_some_and(|files| files.iter().any(|file| file.path == INDEX_FILE_NAME))
        },
        |details| super::vector::details::is_vector_details_type(&details.type_url),
    )
}

/// A vector search can try legacy segments without type details.
#[doc(hidden)]
pub fn segment_may_be_vector(segment: &IndexMetadata) -> bool {
    segment.index_details.is_none() || segment_has_vector_details(segment)
}

/// Whether this build has a reader for the index's declared type.
///
/// Segments without details predate type URLs and remain readable through the
/// legacy file-based detection in the index open paths.
#[doc(hidden)]
pub fn index_type_is_known(index: &IndexMetadata) -> bool {
    is_system_index(index)
        || index
            .index_details
            .as_ref()
            .is_none_or(|details| index_details_have_reader(&details.type_url))
}

/// Whether this build has a reader for the complete declared type name.
#[doc(hidden)]
pub fn index_details_have_reader(type_url: &str) -> bool {
    if super::vector::details::is_vector_details_type(type_url) {
        return true;
    }
    if scalar_index_details_are_known(type_url) {
        return true;
    }
    #[cfg(feature = "geo")]
    if IndexDetailsType::from_url(type_url) == Some(IndexDetailsType::RTree) {
        return true;
    }
    #[cfg(test)]
    if super::scalar::legacy_no_batch_test::is_legacy_no_batch_test_details_type(type_url) {
        return true;
    }
    false
}

/// Detect FTS / inverted segments from manifest details.
///
/// Unlike vector, inverted segment support was added after index details were
/// part of the segment contract, so there is no legacy file-name fallback here.
pub(crate) fn segment_has_inverted_details(segment: &IndexMetadata) -> bool {
    segment
        .index_details
        .as_ref()
        .is_some_and(|details| is_inverted_details_type(&details.type_url))
}

/// Whether deletions alone can require rewriting this segment on a stable-row-ID table.
pub(super) fn needs_deletion_cleanup(segment: &IndexMetadata) -> bool {
    // A stable row ID can point to a replacement row. Addresses name the
    // deleted copy and are masked at query time. FTS also needs to remove
    // deleted documents from the persisted BM25 corpus statistics.
    !segment.results_are_row_addrs() || segment_has_inverted_details(segment)
}

pub(crate) fn segment_has_bitmap_details(segment: &IndexMetadata) -> bool {
    segment
        .index_details
        .as_ref()
        .is_some_and(|details| details.type_url.ends_with("BitmapIndexDetails"))
}

pub(crate) fn segment_has_bloomfilter_details(segment: &IndexMetadata) -> bool {
    segment
        .index_details
        .as_ref()
        .is_some_and(|details| details.type_url.ends_with("BloomFilterIndexDetails"))
}

/// Detect BTree segments, preserving a legacy pre-details fallback.
pub(crate) fn segment_has_btree_details(segment: &IndexMetadata) -> bool {
    segment.index_details.as_ref().map_or_else(
        || {
            segment
                .files
                .as_ref()
                .is_some_and(|files| files.iter().any(|file| file.path == BTREE_LOOKUP_NAME))
        },
        |details| IndexDetailsType::from_url(&details.type_url) == Some(IndexDetailsType::BTree),
    )
}

pub(crate) fn segment_has_zonemap_details(segment: &IndexMetadata) -> bool {
    segment
        .index_details
        .as_ref()
        .is_some_and(|details| details.type_url.ends_with("ZoneMapIndexDetails"))
}

pub(crate) fn segment_has_fmindex_details(segment: &IndexMetadata) -> bool {
    segment
        .index_details
        .as_ref()
        .is_some_and(|details| details.type_url.ends_with("FMIndexDetails"))
}

pub(crate) fn segment_has_label_list_details(segment: &IndexMetadata) -> bool {
    segment
        .index_details
        .as_ref()
        .is_some_and(|details| details.type_url.ends_with("LabelListIndexDetails"))
}

pub(crate) fn segment_has_rtree_details(segment: &IndexMetadata) -> bool {
    segment
        .index_details
        .as_ref()
        .is_some_and(|details| details.type_url.ends_with("RTreeIndexDetails"))
}

pub(crate) fn segment_has_minhashlsh_details(segment: &IndexMetadata) -> bool {
    segment.index_details.as_ref().is_some_and(|details| {
        lance_index::scalar::minhash_lsh::is_minhash_details_type(&details.type_url)
    })
}

pub(crate) fn segment_has_ngram_details(segment: &IndexMetadata) -> bool {
    segment
        .index_details
        .as_ref()
        .is_some_and(|details| details.type_url.ends_with("NGramIndexDetails"))
}

/// The [`IndexType`] that a reader of this segment reports, if its details name
/// a built-in scalar index.
///
/// `None` for segments without details, for external plugins and for vector
/// indices, whose details do not name the subtype: opening the segment is the
/// only way to learn its type. The complete details name has to match, so an
/// external type that ends in a built-in name is not mistaken for it.
pub(crate) fn declared_scalar_index_type(segment: &IndexMetadata) -> Option<IndexType> {
    let details = segment.index_details.as_ref()?;
    Some(match IndexDetailsType::from_url(&details.type_url)? {
        IndexDetailsType::BTree => IndexType::BTree,
        IndexDetailsType::Bitmap => IndexType::Bitmap,
        IndexDetailsType::LabelList => IndexType::LabelList,
        IndexDetailsType::NGram => IndexType::NGram,
        IndexDetailsType::RTree => IndexType::RTree,
        IndexDetailsType::MinHashLsh => IndexType::MinHashLsh,
        IndexDetailsType::ZoneMap => IndexType::ZoneMap,
        IndexDetailsType::BloomFilter => IndexType::BloomFilter,
        IndexDetailsType::Fm => IndexType::Fm,
        IndexDetailsType::Inverted => IndexType::Inverted,
        // Wrappers report the generic type whatever their target is.
        IndexDetailsType::Json | IndexDetailsType::ListElement => IndexType::Scalar,
        IndexDetailsType::Vector => return None,
    })
}

/// `None` when this build supports the index's version, otherwise the highest
/// version it does support.
///
/// Only a version bump of a type this build already has a plugin for is caught.
/// Reader availability is checked separately by [`index_is_usable`], because
/// an unknown type has no meaningful maximum version in this build.
pub(crate) fn unsupported_index_version(index: &IndexMetadata) -> Option<u32> {
    let max_supported_version = index
        .index_details
        .as_ref()
        .map(|details| details_index_version(&details.type_url).unwrap_or(i32::MAX as u32))
        .unwrap_or_default();
    (index.index_version > max_supported_version as i32).then_some(max_supported_version)
}

fn details_index_version(type_url: &str) -> Option<u32> {
    // The details do not include the vector subtype, so use the highest
    // supported version of any vector index.
    if super::vector::details::is_vector_details_type(type_url) {
        return Some(IndexType::max_vector_version());
    }
    let plugin_name = plugin_name_from_details_url(type_url);
    let version = scalar_index_version(&plugin_name);
    #[cfg(feature = "geo")]
    if plugin_name == "rtree" {
        return Some(lance_geo::rtree::RTREE_ROW_ADDR_DOMAIN_VERSION);
    }
    #[cfg(test)]
    if super::scalar::legacy_no_batch_test::is_legacy_no_batch_test_details_type(type_url) {
        return Some(0);
    }
    version
}

pub(crate) fn index_has_supported_field_dependencies(index: &IndexMetadata) -> bool {
    is_system_index(index)
        || index
            .fields
            .iter()
            .chain(&index.covering_fields)
            .all(|field_id| *field_id >= 0)
}

/// Whether this build may expose an index through the usable-index view.
///
/// System indices have dedicated readers rather than scalar plugins. Ordinary
/// indices need both a reader for their exact declared type and a supported
/// format version. Their field dependencies must belong to the user schema:
/// reserved negative IDs require dedicated support, not schema lookups.
pub(crate) fn index_is_usable(index: &IndexMetadata) -> bool {
    index_type_is_known(index)
        && unsupported_index_version(index).is_none()
        && index_has_supported_field_dependencies(index)
}

/// The latest minor version this build writes for a segment of `segment`'s
/// index at its `index_version`, or `None` if this build does not write that
/// version or has no plugin for the type.
///
/// A scalar type answers through
/// [`ScalarIndexPlugin::current_minor_version`](lance_index::scalar::registry::ScalarIndexPlugin::current_minor_version);
/// vector indices are at minor version 0.
pub fn current_minor_version(segment: &IndexMetadata) -> Option<u32> {
    #[cfg(test)]
    if let Some(minor_version) = test_minor_version::get(segment) {
        return Some(minor_version);
    }
    let index_version = u32::try_from(segment.index_version).unwrap_or_default();
    match &segment.index_details {
        Some(details) => current_minor_version_for_details(index_version, details),
        // BTree segments from before details were recorded.
        None if segment_has_btree_details(segment) => {
            let details = Arc::new(
                prost_types::Any::from_msg(&lance_index::pbold::BTreeIndexDetails::default())
                    .expect("an empty message encodes"),
            );
            current_minor_version_for_details(index_version, &details)
        }
        None if segment_has_vector_details(segment) => {
            Some(vector_minor_version(index_version, None))
        }
        None => Some(0),
    }
}

fn current_minor_version_for_details(
    index_version: u32,
    details: &Arc<prost_types::Any>,
) -> Option<u32> {
    if super::vector::details::is_vector_details_type(&details.type_url) {
        Some(vector_minor_version(index_version, Some(details)))
    } else {
        IndexDetails(details.clone())
            .get_plugin()
            .ok()
            .and_then(|plugin| plugin.current_minor_version(index_version, details))
    }
}

/// The minor version to record on a segment this build just wrote.
pub(crate) fn written_minor_version(segment: &IndexMetadata) -> u32 {
    current_minor_version(segment).unwrap_or_default()
}

/// The minor version to record on an uncommitted segment this build just wrote.
pub(crate) fn written_minor_version_for_segment(
    index_version: i32,
    details: &Arc<prost_types::Any>,
) -> u32 {
    #[cfg(test)]
    if let Some(minor_version) = test_minor_version::get_version(index_version) {
        return minor_version;
    }
    let index_version = u32::try_from(index_version).unwrap_or_default();
    current_minor_version_for_details(index_version, details).unwrap_or_default()
}

/// The minor version of a vector segment, by how it stores its vectors. The
/// match has no catch-all, so a new kind does not compile until it is given
/// one. A segment that does not record its kind is behind once any kind is.
/// A raise applies only to the `index_version` that kind writes now.
fn vector_minor_version(_index_version: u32, details: Option<&prost_types::Any>) -> u32 {
    use lance_index::pb::vector_index_details::Compression;
    const FLAT: u32 = 0;
    const PQ: u32 = 0;
    const SQ: u32 = 0;
    const RQ: u32 = 0;
    let compression = details
        .and_then(|details| super::vector::details::decode_vector_details(details).ok())
        .flatten()
        .and_then(|details| details.compression);
    match compression {
        None => [FLAT, PQ, SQ, RQ].into_iter().max().unwrap_or(0),
        Some(Compression::Flat(_)) => FLAT,
        Some(Compression::Pq(_)) => PQ,
        Some(Compression::Sq(_)) => SQ,
        Some(Compression::Rq(_)) => RQ,
    }
}

/// Whether the current writer would produce a newer layout for `segment` at
/// its `index_version`. Always false on a table that does not track minor
/// versions: there they are not recorded.
pub fn segment_is_behind(manifest: &Manifest, segment: &IndexMetadata) -> bool {
    tracks_index_minor_versions(manifest)
        && !rebuild_changes_index_version(manifest, segment)
        && current_minor_version(segment).is_some_and(|latest| segment.minor_version < latest)
}

/// Whether rebuilding `segment` here would write another `index_version`: one
/// that stores row ids on a table with stable row ids is rebuilt in the row
/// address domain, which older readers may not support.
pub(crate) fn rebuild_changes_index_version(manifest: &Manifest, segment: &IndexMetadata) -> bool {
    manifest.uses_stable_row_ids()
        && (super::optimize::stores_legacy_row_ids(segment)
            || (!segment.results_are_row_addrs()
                && (segment_has_inverted_details(segment)
                    || segment
                        .index_details
                        .as_deref()
                        .is_some_and(lance_index::scalar::json::wraps_row_addr_domain_target))))
}

/// The minor version of a segment that copies the contents of `sources`: the
/// lowest among them, and no more than this build writes for each version it
/// writes.
pub(crate) fn merged_minor_version<'a>(
    sources: impl IntoIterator<Item = &'a IndexMetadata>,
) -> u32 {
    sources
        .into_iter()
        .map(copied_minor_version)
        .min()
        .unwrap_or_default()
}

pub(super) fn copied_minor_version(source: &IndexMetadata) -> u32 {
    current_minor_version(source).map_or(source.minor_version, |latest| {
        source.minor_version.min(latest)
    })
}

/// Lets a test advance the minor version its own thread writes.
#[cfg(test)]
pub(crate) mod test_minor_version {
    use std::cell::Cell;

    thread_local! {
        static MINOR_VERSION: Cell<Option<u32>> = const { Cell::new(None) };
        static VERSIONED: Cell<Option<(i32, u32)>> = const { Cell::new(None) };
    }

    pub(crate) fn set(minor_version: u32) {
        MINOR_VERSION.set(Some(minor_version));
    }

    /// As [`set`], for segments of one `index_version` only.
    pub(crate) fn set_for_version(index_version: i32, minor_version: u32) {
        VERSIONED.set(Some((index_version, minor_version)));
    }

    pub(super) fn get(segment: &lance_table::format::IndexMetadata) -> Option<u32> {
        get_version(segment.index_version)
    }

    pub(super) fn get_version(index_version: i32) -> Option<u32> {
        match VERSIONED.get() {
            Some((version, minor_version)) if version == index_version => Some(minor_version),
            _ => MINOR_VERSION.get(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::scalar::SCALAR_INDEX_PLUGIN_REGISTRY;
    use lance_index::pb::RTreeIndexDetails;

    #[test]
    fn test_index_details_reader_matches_complete_type_name_case_insensitively() {
        for type_url in [
            "/lance.index.pb.VectorIndexDetails",
            "type.googleapis.com/LANCE.INDEX.PB.VECTORINDEXDETAILS",
            "type.googleapis.com/lance.index.VectorIndexDetails",
            "type.googleapis.com/LANCE.TABLE.BTREEINDEXDETAILS",
            "type.googleapis.com/lance.index.pb.BTreeIndexDetails",
        ] {
            assert!(
                index_details_have_reader(type_url),
                "expected a reader for {type_url}"
            );
        }

        for type_url in [
            "type.googleapis.com/example.MyVectorIndexDetails",
            "type.googleapis.com/example.BTreeIndexDetails",
            "VectorIndexDetails",
        ] {
            assert!(
                !index_details_have_reader(type_url),
                "unexpected reader for {type_url}"
            );
        }
    }

    #[test]
    fn test_rtree_manifest_metadata_matches_registry() {
        let details = prost_types::Any::from_msg(&RTreeIndexDetails::default()).unwrap();
        let registry = &*SCALAR_INDEX_PLUGIN_REGISTRY;
        assert_eq!(
            index_details_have_reader(&details.type_url),
            cfg!(feature = "geo")
        );
        assert_eq!(
            details_index_version(&details.type_url),
            registry
                .get_plugin_by_details(&details)
                .ok()
                .map(|plugin| plugin.version()),
        );
    }

    #[test]
    fn test_only_segments_this_build_writes_can_be_behind() {
        let mut segment = lance_table::format::IndexMetadata {
            uuid: uuid::Uuid::new_v4(),
            fields: vec![0],
            covering_fields: vec![],
            name: "idx".to_string(),
            dataset_version: 1,
            fragment_bitmap: None,
            index_details: Some(std::sync::Arc::new(
                prost_types::Any::from_msg(&lance_index::pbold::BTreeIndexDetails::default())
                    .unwrap(),
            )),
            index_version: 0,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        };
        let mut manifest = lance_table::format::Manifest::new(
            lance_core::datatypes::Schema::default(),
            std::sync::Arc::new(vec![]),
            lance_table::format::DataStorageFormat::default(),
            Default::default(),
        );
        assert_eq!(current_minor_version(&segment), Some(0));
        test_minor_version::set(2);
        // Not tracked: never behind.
        assert!(!segment_is_behind(&manifest, &segment));
        manifest.writer_feature_flags |= lance_table::feature_flags::FLAG_INDEX_MINOR_VERSIONS;
        assert!(segment_is_behind(&manifest, &segment));
        segment.minor_version = 1;
        assert_eq!(merged_minor_version([&segment]), 1);
        // Written by a newer build: not behind, and a copy is no newer than
        // what this build writes.
        segment.minor_version = 3;
        assert!(!segment_is_behind(&manifest, &segment));
        assert_eq!(merged_minor_version([&segment]), 2);
    }
}
