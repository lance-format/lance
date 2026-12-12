// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Index descriptions and serialized index statistics.

use super::field_dependencies::described_field_ids;
use super::numeric_field_ids;

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use lance_core::datatypes::FieldId;
use lance_core::utils::parse::parse_env_as_bool;
use lance_index::frag_reuse::CompactFragReuseIndexHandle;
use lance_index::mem_wal::MemWalIndexHandle;
use lance_index::registry::display_type_from_url;
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::{
    Index, IndexDescription, IndexFragmentCoverage, IndexType, is_system_index,
    metrics::NoOpMetricsCollector,
};
use lance_table::format::{Fragment, IndexMetadata};
use roaring::RoaringBitmap;
use serde_json::json;

use crate::dataset::index::LanceIndexStoreExt;
use crate::index::api::{DatasetIndexExt, IndexSegmentStatistics};
use crate::index::loading::{DatasetIndexInternalExt, find_frag_reuse_index_meta};
use crate::index::scalar::{self, IndexDetails};
use crate::index::segment::{current_minor_version, segment_has_vector_details, segment_is_behind};
use crate::index::vector::details::{derive_vector_index_type, vector_details_as_json};
use crate::index::vector::ivf::statistics::try_write_ivf_statistics_json;
use crate::{Dataset, Error, Result};

fn sum_indexed_rows_per_delta(indexed_fragments_per_delta: &[Vec<Fragment>]) -> Result<Vec<usize>> {
    let mut rows_per_delta = Vec::with_capacity(indexed_fragments_per_delta.len());
    for frags in indexed_fragments_per_delta {
        let mut sum = 0usize;
        for frag in frags {
            sum += frag.num_rows().ok_or_else(|| {
                Error::internal(
                    "Fragment should have row counts, please upgrade lance and \
                                  trigger a single write to fix this"
                        .to_string(),
                )
            })?;
        }
        rows_per_delta.push(sum);
    }
    Ok(rows_per_delta)
}

fn unique_indexed_fragment_count(indexed_fragments_per_delta: &[Vec<Fragment>]) -> Option<usize> {
    let mut fragment_ids = HashSet::new();
    for frags in indexed_fragments_per_delta {
        for frag in frags {
            if !fragment_ids.insert(frag.id) {
                return None;
            }
        }
    }
    Some(fragment_ids.len())
}

// Whether to auto-migrate a dataset when we encounter corruption.
fn auto_migrate_corruption() -> bool {
    static LANCE_AUTO_MIGRATION: OnceLock<bool> = OnceLock::new();
    *LANCE_AUTO_MIGRATION.get_or_init(|| parse_env_as_bool("LANCE_AUTO_MIGRATION", true))
}

/// Derive a friendly (but not necessarily unique) type name from a type URL.
/// Extract a human-friendly type name from a type URL.
///
/// Strips prefixes like `type.googleapis.com/` and package names, then removes
/// trailing `IndexDetails` / `Index` so callers get a concise display name.
fn type_name_from_uri(index_uri: &str) -> String {
    let type_name = index_uri.rsplit('/').next().unwrap_or(index_uri);
    let type_name = type_name.rsplit('.').next().unwrap_or(type_name);
    type_name.trim_end_matches("IndexDetails").to_string()
}

/// Legacy mapping from type URL to the old IndexType string for backwards compatibility.
/// Legacy mapping from type URL to the old IndexType string for backwards compatibility.
///
/// If `index_type_hint` is provided (e.g. parsed from the index statistics of a concrete
/// index instance), it takes precedence so callers can surface the exact index type even
/// when the type URL alone is too generic (such as VectorIndexDetails).
fn legacy_type_name(index_uri: &str, index_type_hint: Option<&str>) -> String {
    if let Some(hint) = index_type_hint {
        return hint.to_string();
    }

    let base = type_name_from_uri(index_uri);

    match base.as_str() {
        "BTree" => IndexType::BTree.to_string(),
        "Bitmap" => IndexType::Bitmap.to_string(),
        "LabelList" => IndexType::LabelList.to_string(),
        "NGram" => IndexType::NGram.to_string(),
        "ZoneMap" => IndexType::ZoneMap.to_string(),
        "BloomFilter" => IndexType::BloomFilter.to_string(),
        "RTree" => IndexType::RTree.to_string(),
        "Inverted" => IndexType::Inverted.to_string(),
        "FMIndex" | "FM" => IndexType::Fm.to_string(),
        "MinHashLsh" => IndexType::MinHashLsh.to_string(),
        "Json" => IndexType::Scalar.to_string(),
        "Flat" | "Vector" => IndexType::Vector.to_string(),
        other if other.contains("Vector") => IndexType::Vector.to_string(),
        _ => scalar::SCALAR_INDEX_PLUGIN_REGISTRY
            .get_plugin_by_details(&prost_types::Any {
                type_url: index_uri.to_string(),
                value: Vec::new(),
            })
            .map(|plugin| plugin.name().to_string())
            .unwrap_or_else(|_| "N/A".to_string()),
    }
}

pub(super) struct IndexDescriptionImpl {
    name: String,
    field_ids: Vec<FieldId>,
    segments: Vec<IndexMetadata>,
    index_type: String,
    /// Index details, or `None` for indices created before details were
    /// persisted in the manifest. Such indices are still described on a
    /// best-effort basis rather than rejected.
    details: Option<IndexDetails>,
    rows_indexed: u64,
    fragment_coverage: Option<IndexFragmentCoverage>,
}

fn is_externally_maintained_index(metadata: &IndexMetadata) -> bool {
    metadata.index_details.as_ref().is_some_and(|details| {
        scalar::SCALAR_INDEX_PLUGIN_REGISTRY
            .get_plugin_by_details(details)
            .is_ok_and(|plugin| !plugin.supports_optimization())
    })
}

pub(super) fn empty_fragment_bitmap_has_unknown_coverage(metadata: &IndexMetadata) -> bool {
    let Some(details) = metadata.index_details.as_ref() else {
        // Preserve best-effort behavior for legacy descriptions without details.
        return false;
    };
    if segment_has_vector_details(metadata) {
        return false;
    }
    match scalar::SCALAR_INDEX_PLUGIN_REGISTRY.get_plugin_by_details(details) {
        Ok(plugin) => !plugin.supports_optimization(),
        // A description can still use a type URL whose plugin is unavailable.
        // In that case an empty bitmap is not evidence of known-zero coverage.
        Err(_) => true,
    }
}

impl IndexDescriptionImpl {
    pub(super) async fn try_new(segments: Vec<IndexMetadata>, dataset: &Dataset) -> Result<Self> {
        if segments.is_empty() {
            return Err(Error::index("Index metadata is empty".to_string()));
        }

        // We assume the type URL and details are the same for all segments
        let example_metadata = &segments[0];

        let name = example_metadata.name.clone();
        if !segments.iter().all(|shard| shard.name == name) {
            return Err(Error::index(
                "Index name should be identical across all segments".to_string(),
            ));
        }

        if let Some(mismatched) = segments
            .iter()
            .find(|shard| !shard.declares_same_fields(example_metadata))
        {
            return Err(Error::index(format!(
                "Index '{}' segments should declare identical keyed and carried fields, but \
                 segment {} declares fields {:?} (carried {:?}) and segment {} declares \
                 fields {:?} (carried {:?})",
                name,
                example_metadata.uuid,
                numeric_field_ids(&example_metadata.fields),
                numeric_field_ids(&example_metadata.covering_fields),
                mismatched.uuid,
                numeric_field_ids(&mismatched.fields),
                numeric_field_ids(&mismatched.covering_fields),
            )));
        }
        // Only the query inputs. `fields` can also list additional dependencies
        // and carried columns, which it cannot be searched on, and this list is what
        // every binding advertises as the index's columns -- Python's
        // `_default_vector_index_for_column` matches on membership of it, so
        // including a carried column here would hand back the keyed column's IVF
        // model for a query about the carried one.
        let field_ids_vec: Vec<FieldId> = described_field_ids(example_metadata).into_owned();

        // Index details may be absent on indices created before details were
        // persisted in the manifest. We describe such indices on a best-effort
        // basis rather than erroring, so callers can still see they exist.
        let mut details = example_metadata.index_details.clone().map(IndexDetails);
        if details.is_some()
            && !segments
                .iter()
                .all(|shard| shard.declares_same_type(example_metadata))
        {
            return Err(Error::index(
                "Index type should be present and identical across all segments".to_string(),
            ));
        }
        if details
            .as_ref()
            .is_some_and(|d| scalar::inverted::has_blank_inverted_details(&d.0))
            && let Some(path) = example_metadata
                .keyed_field()
                .and_then(|id| dataset.schema().field_path(id).ok())
        {
            match scalar::fetch_index_details(dataset, &path, example_metadata).await {
                Ok(resolved) => details = Some(IndexDetails(resolved)),
                Err(err) => tracing::warn!(
                    "Could not infer inverted index details for {}: {err}",
                    example_metadata.name
                ),
            }
        }

        let index_type =
            if let Some(system_type) = lance_index::infer_system_index_type(example_metadata) {
                // System indices (frag-reuse, mem-wal) are identified by name, not
                // by index details, so this must be checked before the plugin lookup.
                system_type.to_string()
            } else if let Some(details) = details.as_ref() {
                if details.is_vector() {
                    derive_vector_index_type(&details.0)
                } else {
                    // Fall back to a name derived from the type URL when no plugin
                    // is registered, so a known type URL is never reported as the
                    // opaque "Unknown".
                    details
                        .get_plugin()
                        .map(|p| p.name().to_string())
                        .unwrap_or_else(|_| {
                            display_type_from_url(details.0.type_url.as_str()).to_string()
                        })
                }
            } else if segment_has_vector_details(example_metadata) {
                // Legacy vector indices predate VectorIndexDetails and are
                // recognized by their monolithic index file name.
                "Vector".to_string()
            } else {
                "Unknown".to_string()
            };

        let fragments = dataset.load_all_fragments().await?;
        let mut fragment_rows = HashMap::with_capacity(fragments.len());
        for fragment in fragments.iter() {
            fragment_rows.insert(
                fragment.id as u32,
                fragment_logical_rows_from_metadata(fragment)?,
            );
        }
        let mut rows_indexed = 0;
        let mut indexed_fragment_refs = 0u64;
        let mut missing_fragment_refs = 0u64;
        let mut indexed_fragments = RoaringBitmap::new();
        let mut fragment_bitmap_size_bytes = 0u64;
        let mut fragment_coverage_unknown = false;
        // System-index bitmaps have index-specific meanings (for example,
        // fragment-reuse participation), not data-index coverage.
        let reports_fragment_coverage = !is_system_index(example_metadata);

        for shard in &segments {
            let Some(fragment_bitmap) = shard.fragment_bitmap.as_ref() else {
                // A system index (e.g. __mem_wal) indexes no fragments, so a
                // missing bitmap means zero indexed rows. For a data index it
                // means unknown coverage — reject rather than fabricate a count.
                if is_system_index(shard) {
                    continue;
                }
                return Err(Error::index("Fragment bitmap is required for index description.  This index must be retrained to support this method.".to_string()));
            };

            if reports_fragment_coverage {
                // Externally maintained indices can keep coverage in their own
                // payload and deliberately declare an empty bitmap. A genuinely
                // empty built-in index still has known zero coverage.
                if fragment_bitmap.is_empty() && empty_fragment_bitmap_has_unknown_coverage(shard) {
                    fragment_coverage_unknown = true;
                }
                indexed_fragments |= fragment_bitmap;
                let serialized_size = shard.fragment_bitmap_serialized_size().ok_or_else(|| {
                    Error::index("Fragment bitmap disappeared while describing index".to_string())
                })?;
                let serialized_size = u64::try_from(serialized_size)
                    .map_err(|_| Error::index("Fragment bitmap size overflow".to_string()))?;
                fragment_bitmap_size_bytes = fragment_bitmap_size_bytes
                    .checked_add(serialized_size)
                    .ok_or_else(|| Error::index("Fragment bitmap size overflow".to_string()))?;
            }
            indexed_fragment_refs += fragment_bitmap.len();
            for fragment_id in fragment_bitmap.iter() {
                if let Some(fragment_rows) = fragment_rows.get(&fragment_id) {
                    rows_indexed += *fragment_rows;
                } else {
                    missing_fragment_refs += 1;
                }
            }
        }
        tracing::debug!(
            index_name = name.as_str(),
            index_type = index_type.as_str(),
            segment_count = segments.len(),
            dataset_fragment_count = fragment_rows.len(),
            indexed_fragment_refs,
            missing_fragment_refs,
            rows_indexed,
            "described index row coverage from fragment metadata"
        );

        let fragment_coverage = if reports_fragment_coverage && !fragment_coverage_unknown {
            let current_fragments = fragment_rows.keys().copied().collect::<RoaringBitmap>();
            Some(IndexFragmentCoverage {
                covered_fragment_count: indexed_fragments.intersection_len(&current_fragments),
                current_fragment_count: current_fragments.len(),
                missing_fragment_count: current_fragments.difference_len(&indexed_fragments),
                stale_fragment_count: indexed_fragments.difference_len(&current_fragments),
                fragment_bitmap_size_bytes,
            })
        } else {
            None
        };

        Ok(Self {
            name,
            field_ids: field_ids_vec,
            index_type,
            segments,
            details,
            rows_indexed,
            fragment_coverage,
        })
    }
}

fn fragment_logical_rows_from_metadata(fragment: &Fragment) -> Result<u64> {
    fragment.num_rows().map(|rows| rows as u64).ok_or_else(|| {
        Error::internal(format!(
            "Index description requires physical row count and deletion count in fragment metadata. To add this, make a write to this dataset using this library version. Fragment id: {}",
            fragment.id
        ))
    })
}

impl IndexDescription for IndexDescriptionImpl {
    fn name(&self) -> &str {
        &self.name
    }

    fn field_ids(&self) -> &[FieldId] {
        &self.field_ids
    }

    fn index_type(&self) -> &str {
        &self.index_type
    }

    fn metadata(&self) -> &[IndexMetadata] {
        &self.segments
    }

    fn type_url(&self) -> &str {
        self.details
            .as_ref()
            .map(|d| d.0.type_url.as_str())
            .unwrap_or("")
    }

    fn rows_indexed(&self) -> u64 {
        self.rows_indexed
    }

    fn details(&self) -> Result<String> {
        // System index metadata is internal and has no scalar index plugin.
        if is_system_index(&self.segments[0]) {
            return Ok("{}".to_string());
        }
        let Some(details) = self.details.as_ref() else {
            return Ok("{}".to_string());
        };
        if details.is_vector() {
            vector_details_as_json(&details.0)
        } else {
            let plugin = details.get_plugin()?;
            plugin.details_as_json(&details.0).map(|v| v.to_string())
        }
    }

    fn total_size_bytes(&self) -> Option<u64> {
        let mut total = 0u64;
        for segment in &self.segments {
            // If any segment is missing file info, return None for backward compatibility
            let files = segment.files.as_ref()?;
            for file in files {
                total += file.size_bytes;
            }
        }
        Some(total)
    }

    fn fragment_coverage(&self) -> Option<&IndexFragmentCoverage> {
        self.fragment_coverage.as_ref()
    }
}

fn serialize_index_statistics(stats: &serde_json::Value) -> Result<String> {
    serde_json::to_string(stats)
        .map_err(|e| Error::index(format!("Failed to serialize index statistics: {}", e)))
}

async fn migrate_and_recompute_index_statistics(ds: &Dataset, index_name: &str) -> Result<String> {
    let mut ds = ds.clone();
    log::warn!(
        "Detecting out-dated fragment metadata, migrating dataset. \
                        To disable migration, set LANCE_AUTO_MIGRATION=false"
    );
    ds.delete("false").await.map(|_| ()).map_err(|err| {
        Error::execution(format!(
            "Failed to migrate dataset while calculating index statistics. \
                        To disable migration, set LANCE_AUTO_MIGRATION=false. Original error: {}",
            err
        ))
    })?;
    ds.index_statistics(index_name).await
}

pub(super) async fn index_statistics_frag_reuse(ds: &Dataset) -> Result<String> {
    if let Some(fri) = find_frag_reuse_index_meta(ds).await?
        && fri.index_version != 0
    {
        return Err(Error::not_supported(
            "FRI index_version 1 statistics are not implemented. Please upgrade to a supporting version",
        ));
    }
    let index = ds
        .open_frag_reuse_index(&NoOpMetricsCollector)
        .await?
        .expect("FragmentReuse index does not exist");
    serialize_index_statistics(&CompactFragReuseIndexHandle(index).statistics()?)
}

pub(super) async fn index_statistics_mem_wal(ds: &Dataset) -> Result<String> {
    let index = ds
        .open_mem_wal_index(&NoOpMetricsCollector)
        .await?
        .expect("MemWal index does not exist");
    serialize_index_statistics(&MemWalIndexHandle(index).statistics()?)
}

struct OuterStatisticsParts {
    prefix: Vec<u8>,
    mid: Vec<u8>,
    suffix: Vec<u8>,
}

/// Build the outer index statistics JSON wrapper split around the `"indices"`
/// and `"segments"` array slots.
///
/// Inserting keys in the exact original declaration order into a
/// `serde_json::Map` preserves runtime key ordering under both default
/// (`BTreeMap`, alphabetical) and `serde_json/preserve_order` (`IndexMap`,
/// insertion order) builds. In both orderings `"indices"` precedes `"segments"`.
#[allow(clippy::too_many_arguments)]
fn build_outer_statistics_parts(
    index_type: &str,
    index_name: &str,
    num_indices: usize,
    segment_formats: Vec<serde_json::Value>,
    num_segments_behind: usize,
    num_indexed_fragments: usize,
    num_indexed_rows: usize,
    num_unindexed_fragments: usize,
    num_unindexed_rows: usize,
    num_indexed_rows_per_delta: Vec<usize>,
    updated_at: Option<u64>,
) -> Result<OuterStatisticsParts> {
    let map_err = |e: serde_json::Error| Error::index(format!("Error serializing statistics: {e}"));

    let mut skeleton = serde_json::Map::with_capacity(14);
    skeleton.insert(
        "index_type".to_string(),
        serde_json::Value::String(index_type.to_string()),
    );
    skeleton.insert(
        "name".to_string(),
        serde_json::Value::String(index_name.to_string()),
    );
    skeleton.insert(
        "num_indices".to_string(),
        serde_json::to_value(num_indices).map_err(map_err)?,
    );
    skeleton.insert(
        "num_segments".to_string(),
        serde_json::to_value(num_indices).map_err(map_err)?,
    );
    skeleton.insert("indices".to_string(), serde_json::Value::Null);
    skeleton.insert("segments".to_string(), serde_json::Value::Null);
    skeleton.insert(
        "segment_formats".to_string(),
        serde_json::Value::Array(segment_formats),
    );
    skeleton.insert(
        "num_segments_behind".to_string(),
        serde_json::to_value(num_segments_behind).map_err(map_err)?,
    );
    skeleton.insert(
        "num_indexed_fragments".to_string(),
        serde_json::to_value(num_indexed_fragments).map_err(map_err)?,
    );
    skeleton.insert(
        "num_indexed_rows".to_string(),
        serde_json::to_value(num_indexed_rows).map_err(map_err)?,
    );
    skeleton.insert(
        "num_unindexed_fragments".to_string(),
        serde_json::to_value(num_unindexed_fragments).map_err(map_err)?,
    );
    skeleton.insert(
        "num_unindexed_rows".to_string(),
        serde_json::to_value(num_unindexed_rows).map_err(map_err)?,
    );
    skeleton.insert(
        "num_indexed_rows_per_delta".to_string(),
        serde_json::to_value(num_indexed_rows_per_delta).map_err(map_err)?,
    );
    skeleton.insert(
        "updated_at_timestamp_ms".to_string(),
        serde_json::to_value(updated_at).map_err(map_err)?,
    );

    let mut prefix = Vec::with_capacity(128);
    let mut mid = Vec::with_capacity(256);
    let mut suffix = Vec::with_capacity(256);
    prefix.push(b'{');
    let mut stage = 0u8;

    for (idx, (key, value)) in skeleton.into_iter().enumerate() {
        let buf = match stage {
            0 => &mut prefix,
            1 => &mut mid,
            _ => &mut suffix,
        };
        if idx > 0 {
            buf.push(b',');
        }
        serde_json::to_writer(&mut *buf, &key).map_err(map_err)?;
        buf.push(b':');
        if key == "indices" {
            debug_assert_eq!(stage, 0);
            stage = 1;
        } else if key == "segments" {
            debug_assert_eq!(stage, 1);
            stage = 2;
        } else {
            serde_json::to_writer(&mut *buf, &value).map_err(map_err)?;
        }
    }
    debug_assert_eq!(stage, 2);
    suffix.push(b'}');

    Ok(OuterStatisticsParts {
        prefix,
        mid,
        suffix,
    })
}

async fn collect_segment_formats(
    ds: &Dataset,
    metadatas: &[IndexMetadata],
) -> Result<(Vec<serde_json::Value>, usize)> {
    // Kept apart from each segment's statistics, which belong to its plugin.
    let mut segment_formats = Vec::with_capacity(metadatas.len());
    // Under a tagged history a stored bitmap is not coverage, so it cannot
    // show that a segment has nothing left to rebuild.
    let tagged = crate::index::loading::load_all_indices(ds)
        .await?
        .iter()
        .any(lance_table::system_index::frag_reuse::metadata::is_tagged);
    let live = ds.load_fragment_bitmap().await?;
    let mut num_segments_behind = 0;
    for metadata in metadatas {
        // A segment without live coverage has nothing to rebuild.
        let behind = segment_is_behind(&ds.manifest, metadata)
            && (tagged
                || metadata
                    .effective_fragment_bitmap(&live)
                    .is_none_or(|coverage| !coverage.is_empty()));
        num_segments_behind += behind as usize;
        segment_formats.push(json!({
            "uuid": metadata.uuid.to_string(),
            "minor_version": metadata.minor_version,
            "current_minor_version": current_minor_version(metadata),
            "behind": behind,
            // Which numbering system this segment's stored identifiers are in.
            // A caller that reads them directly -- `read_index_partition`, say
            // -- needs it to know whether to translate before reporting a row
            // id or taking a row.
            "results_are_row_addrs": metadata.results_are_row_addrs(),
        }));
    }
    Ok((segment_formats, num_segments_behind))
}

fn assemble_outer_statistics_in_place(
    parts: OuterStatisticsParts,
    mut out: Vec<u8>,
) -> Result<String> {
    let indices_len = out.len();
    let total_len =
        parts.prefix.len() + indices_len + parts.mid.len() + indices_len + parts.suffix.len();
    out.reserve_exact(total_len - indices_len);
    out.resize(parts.prefix.len() + indices_len, 0);
    out.copy_within(0..indices_len, parts.prefix.len());
    out[..parts.prefix.len()].copy_from_slice(&parts.prefix);
    out.extend_from_slice(&parts.mid);
    out.extend_from_within(parts.prefix.len()..parts.prefix.len() + indices_len);
    out.extend_from_slice(&parts.suffix);
    String::from_utf8(out).map_err(|e| Error::index(format!("Error serializing statistics: {e}")))
}

pub(super) async fn index_statistics_scalar(
    ds: &Dataset,
    index_name: &str,
    metadatas: Vec<IndexMetadata>,
) -> Result<String> {
    let field_id = metadatas[0].fields[0];
    let field_path = ds.schema().field_path(field_id)?;

    let mut out = Vec::new();
    out.push(b'[');
    let mut index_uri = None;
    let mut first_index_type_hint = None;

    for (idx, metadata) in metadatas.iter().enumerate() {
        if idx > 0 {
            out.push(b',');
        }
        let (segment_type_uri, segment_type_hint) =
            stream_index_segment_statistics(ds, metadata, &field_path, idx == 0, &mut out).await?;
        if !segment_type_uri.is_empty() {
            index_uri.get_or_insert(segment_type_uri);
        }
        if idx == 0 {
            first_index_type_hint = segment_type_hint;
        }
    }
    out.push(b']');

    // Preserve duplicate-UUID rejection after all segment collection succeeds.
    let mut seen_uuids = HashSet::with_capacity(metadatas.len());
    for metadata in &metadatas {
        if !seen_uuids.insert(metadata.uuid) {
            return Err(Error::invalid_input(format!(
                "Duplicate segment statistics for index {index_name}"
            )));
        }
    }

    let (segment_formats, num_segments_behind) = collect_segment_formats(ds, &metadatas).await?;
    let index_uri = index_uri.unwrap_or_else(|| "unknown".to_string());
    let index_type = legacy_type_name(&index_uri, first_index_type_hint.as_deref());

    let Some((
        num_indexed_rows_per_delta,
        num_indexed_fragments,
        num_unindexed_fragments,
        num_indexed_rows,
        num_unindexed_rows,
    )) = gather_fragment_statistics(ds, index_name).await?
    else {
        drop(out);
        return migrate_and_recompute_index_statistics(ds, index_name).await;
    };

    let num_indices = metadatas.len();
    let updated_at = metadatas
        .iter()
        .filter_map(|metadata| metadata.created_at)
        .max()
        .map(|timestamp| timestamp.timestamp_millis() as u64);

    let parts = build_outer_statistics_parts(
        &index_type,
        index_name,
        num_indices,
        segment_formats,
        num_segments_behind,
        num_indexed_fragments,
        num_indexed_rows,
        num_unindexed_fragments,
        num_unindexed_rows,
        num_indexed_rows_per_delta,
        updated_at,
    )?;

    assemble_outer_statistics_in_place(parts, out)
}

pub(super) async fn serialize_regular_index_statistics(
    ds: &Dataset,
    index_name: &str,
    metadatas: &[IndexMetadata],
    segment_statistics: Vec<IndexSegmentStatistics>,
) -> Result<Option<String>> {
    if segment_statistics.len() != metadatas.len() {
        return Err(Error::invalid_input(format!(
            "Expected {} segment statistics for index {index_name}, got {}",
            metadatas.len(),
            segment_statistics.len()
        )));
    }
    let expected_uuids: HashSet<_> = metadatas.iter().map(|metadata| metadata.uuid).collect();
    let mut statistics_by_uuid = HashMap::with_capacity(segment_statistics.len());
    for statistics in segment_statistics {
        if statistics.read_version != ds.manifest.version {
            return Err(Error::invalid_input(format!(
                "Index segment {} statistics are from dataset version {}, expected {}",
                statistics.index_uuid, statistics.read_version, ds.manifest.version
            )));
        }
        if !expected_uuids.contains(&statistics.index_uuid) {
            return Err(Error::invalid_input(format!(
                "Segment {} does not belong to index {index_name} at this snapshot",
                statistics.index_uuid
            )));
        }
        if statistics_by_uuid
            .insert(statistics.index_uuid, statistics)
            .is_some()
        {
            return Err(Error::invalid_input(format!(
                "Duplicate segment statistics for index {index_name}"
            )));
        }
    }
    let mut indices_stats = Vec::with_capacity(metadatas.len());
    let mut index_uri = None;
    for metadata in metadatas {
        let statistics = statistics_by_uuid.remove(&metadata.uuid).ok_or_else(|| {
            Error::invalid_input(format!(
                "Missing statistics for index segment {}",
                metadata.uuid
            ))
        })?;
        if !statistics.index_type_uri.is_empty() {
            index_uri.get_or_insert(statistics.index_type_uri);
        }
        indices_stats.push(statistics.statistics);
    }
    let (segment_formats, num_segments_behind) = collect_segment_formats(ds, metadatas).await?;
    let index_uri = index_uri.unwrap_or_else(|| "unknown".to_string());

    let index_type_hint = indices_stats
        .first()
        .and_then(|stats| stats.get("index_type"))
        .and_then(|v| v.as_str());
    let index_type = legacy_type_name(&index_uri, index_type_hint);

    let Some((
        num_indexed_rows_per_delta,
        num_indexed_fragments,
        num_unindexed_fragments,
        num_indexed_rows,
        num_unindexed_rows,
    )) = gather_fragment_statistics(ds, index_name).await?
    else {
        return Ok(None);
    };

    let num_indices = metadatas.len();
    let updated_at = metadatas
        .iter()
        .filter_map(|metadata| metadata.created_at)
        .max()
        .map(|timestamp| timestamp.timestamp_millis() as u64);

    let parts = build_outer_statistics_parts(
        &index_type,
        index_name,
        num_indices,
        segment_formats,
        num_segments_behind,
        num_indexed_fragments,
        num_indexed_rows,
        num_unindexed_fragments,
        num_unindexed_rows,
        num_indexed_rows_per_delta,
        updated_at,
    )?;

    let mut out = parts.prefix;
    let indices_start = out.len();
    out.push(b'[');
    for (idx, value) in indices_stats.into_iter().enumerate() {
        if idx > 0 {
            out.push(b',');
        }
        serde_json::to_writer(&mut out, &value)
            .map_err(|e| Error::index(format!("Error serializing statistics: {e}")))?;
    }
    out.push(b']');
    let indices_end = out.len();
    let indices_len = indices_end - indices_start;

    out.reserve_exact(parts.mid.len() + indices_len + parts.suffix.len());
    out.extend_from_slice(&parts.mid);
    out.extend_from_within(indices_start..indices_end);
    out.extend_from_slice(&parts.suffix);

    String::from_utf8(out)
        .map(Some)
        .map_err(|e| Error::index(format!("Error serializing statistics: {e}")))
}

async fn stream_index_segment_statistics(
    ds: &Dataset,
    metadata: &IndexMetadata,
    field_path: &str,
    capture_type_hint: bool,
    out: &mut Vec<u8>,
) -> Result<(String, Option<String>)> {
    // Externally maintained indices can keep coverage in their own payload and
    // deliberately declare an empty bitmap. Other empty indices carry only a
    // definition until there is enough data to train them.
    if !is_externally_maintained_index(metadata)
        && metadata
            .fragment_bitmap
            .as_ref()
            .is_some_and(RoaringBitmap::is_empty)
    {
        out.extend_from_slice(b"{}");
        return Ok((String::new(), None));
    }
    let index_store = Arc::new(LanceIndexStore::from_dataset_for_existing(ds, metadata).await?);
    let index_details = scalar::fetch_index_details(ds, field_path, metadata).await?;
    let index_details_wrapper = scalar::IndexDetails(index_details.clone());
    let stored_statistics = match index_details_wrapper.get_plugin() {
        Ok(plugin) => {
            plugin
                .load_statistics(index_store, index_details.as_ref())
                .await?
        }
        Err(_) => None,
    };
    let type_hint = match stored_statistics {
        Some(statistics) => {
            let hint = capture_type_hint.then(|| {
                statistics
                    .get("index_type")
                    .and_then(|v| v.as_str())
                    .map(str::to_owned)
            });
            serde_json::to_writer(&mut *out, &statistics)
                .map_err(|e| Error::index(format!("Error serializing statistics: {e}")))?;
            hint.flatten()
        }
        None => {
            let index = ds
                .open_generic_index(field_path, &metadata.uuid, &NoOpMetricsCollector)
                .await?;
            match try_write_ivf_statistics_json(index.as_ref(), out)? {
                Some(ivf_type) => capture_type_hint.then_some(ivf_type),
                None => {
                    let statistics = index.statistics()?;
                    let hint = capture_type_hint.then(|| {
                        statistics
                            .get("index_type")
                            .and_then(|v| v.as_str())
                            .map(str::to_owned)
                    });
                    serde_json::to_writer(&mut *out, &statistics)
                        .map_err(|e| Error::index(format!("Error serializing statistics: {e}")))?;
                    hint.flatten()
                }
            }
        }
    };
    Ok((index_details.type_url.clone(), type_hint))
}

pub(super) async fn collect_index_segment_statistics(
    ds: &Dataset,
    metadata: &IndexMetadata,
    field_path: &str,
) -> Result<IndexSegmentStatistics> {
    // Externally maintained indices can keep coverage in their own payload and
    // deliberately declare an empty bitmap. Other empty indices carry only a
    // definition until there is enough data to train them.
    if !is_externally_maintained_index(metadata)
        && metadata
            .fragment_bitmap
            .as_ref()
            .is_some_and(RoaringBitmap::is_empty)
    {
        return Ok(IndexSegmentStatistics {
            read_version: ds.manifest.version,
            index_uuid: metadata.uuid,
            index_type_uri: String::new(),
            statistics: json!({}),
        });
    }
    let index_store = Arc::new(LanceIndexStore::from_dataset_for_existing(ds, metadata).await?);
    let index_details = scalar::fetch_index_details(ds, field_path, metadata).await?;
    let index_details_wrapper = scalar::IndexDetails(index_details.clone());
    let stored_statistics = match index_details_wrapper.get_plugin() {
        Ok(plugin) => {
            plugin
                .load_statistics(index_store, index_details.as_ref())
                .await?
        }
        Err(_) => None,
    };
    let statistics = match stored_statistics {
        Some(statistics) => statistics,
        None => {
            let index = ds
                .open_generic_index(field_path, &metadata.uuid, &NoOpMetricsCollector)
                .await?;
            index.statistics()?
        }
    };
    Ok(IndexSegmentStatistics {
        read_version: ds.manifest.version,
        index_uuid: metadata.uuid,
        index_type_uri: index_details.type_url.clone(),
        statistics,
    })
}

async fn gather_fragment_statistics(
    ds: &Dataset,
    index_name: &str,
) -> Result<Option<(Vec<usize>, usize, usize, usize, usize)>> {
    let indexed_fragments_per_delta = ds.indexed_fragments(index_name).await?;

    let num_indexed_rows_per_delta = match sum_indexed_rows_per_delta(&indexed_fragments_per_delta)
    {
        Ok(rows) => rows,
        Err(Error::Internal { message, .. })
            if auto_migrate_corruption() && message.contains("trigger a single write") =>
        {
            return Ok(None);
        }
        Err(e) => return Err(e),
    };

    let Some(num_indexed_fragments) = unique_indexed_fragment_count(&indexed_fragments_per_delta)
    else {
        if auto_migrate_corruption() {
            return Ok(None);
        }
        return Err(Error::internal(
            "Overlap in indexed fragments. Please upgrade to lance >= 0.23.0 \
                              and trigger a single write to fix this"
                .to_string(),
        ));
    };

    let num_unindexed_fragments = ds.count_fragments() - num_indexed_fragments;
    let num_indexed_rows: usize = num_indexed_rows_per_delta.iter().sum();

    drop(indexed_fragments_per_delta);
    let total_rows = ds.count_rows(None).await?;
    let num_unindexed_rows = total_rows - num_indexed_rows;

    Ok(Some((
        num_indexed_rows_per_delta,
        num_indexed_fragments,
        num_unindexed_fragments,
        num_indexed_rows,
        num_unindexed_rows,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{
        FixedSizeListArray, Float16Array, Int32Array, Int64Array, RecordBatch, RecordBatchIterator,
        UInt8Array,
    };
    use arrow_schema::{DataType, Field, Schema};
    use half::f16;
    use lance_arrow::FixedSizeListArrayExt;
    use lance_index::scalar::ScalarIndexParams;
    use lance_index::vector::bq::RQBuildParams;
    use lance_index::vector::hnsw::builder::HnswBuildParams;
    use lance_index::vector::ivf::IvfBuildParams;
    use lance_index::vector::sq::builder::SQBuildParams;
    use lance_linalg::distance::MetricType;
    use lance_testing::datagen::generate_random_array;

    use crate::index::vector::VectorIndexParams;
    use crate::index::vector::ivf::LANCE_INCLUDE_VECTOR_CENTROIDS_ENV;
    use crate::utils::test::{copy_test_data_to_tmp, rerun_in_child_process};
    use rstest::rstest;

    /// Independent original-output oracle matching the pre-optimization
    /// `json!({ ..., "indices": indices_stats.clone(), "segments": indices_stats, ... })`
    /// serialization under the active `serde_json` feature set.
    #[allow(clippy::too_many_arguments)]
    fn original_outer_oracle_json(
        index_type: &str,
        index_name: &str,
        indices_stats: Vec<serde_json::Value>,
        segment_formats: Vec<serde_json::Value>,
        num_segments_behind: usize,
        num_indexed_fragments: usize,
        num_indexed_rows: usize,
        num_unindexed_fragments: usize,
        num_unindexed_rows: usize,
        num_indexed_rows_per_delta: Vec<usize>,
        updated_at: Option<u64>,
    ) -> String {
        let num_indices = indices_stats.len();
        let stats = json!({
            "index_type": index_type,
            "name": index_name,
            "num_indices": num_indices,
            "num_segments": num_indices,
            "indices": indices_stats.clone(),
            "segments": indices_stats,
            "segment_formats": segment_formats,
            "num_segments_behind": num_segments_behind,
            "num_indexed_fragments": num_indexed_fragments,
            "num_indexed_rows": num_indexed_rows,
            "num_unindexed_fragments": num_unindexed_fragments,
            "num_unindexed_rows": num_unindexed_rows,
            "num_indexed_rows_per_delta": num_indexed_rows_per_delta,
            "updated_at_timestamp_ms": updated_at,
        });
        serde_json::to_string(&stats).unwrap()
    }

    #[test]
    fn test_outer_statistics_parts_byte_parity_against_original_oracle() {
        for updated_at in [Some(1_700_000_000_123_u64), None] {
            let seg0 = json!({"index_type": "IVF_PQ", "centroids": [[0.1, -0.0, null]], "num_partitions": 1});
            let seg1 = json!({});
            let indices = vec![seg0.clone(), seg1.clone()];
            let formats = vec![
                json!({"uuid": "u0", "minor_version": 0, "current_minor_version": 0, "behind": false, "results_are_row_addrs": true}),
                json!({"uuid": "u1", "minor_version": 0, "current_minor_version": 1, "behind": true, "results_are_row_addrs": false}),
            ];
            let expected = original_outer_oracle_json(
                "IVF_PQ",
                "vec\"idx\\1",
                indices.clone(),
                formats.clone(),
                1,
                3,
                500,
                2,
                100,
                vec![300, 200],
                updated_at,
            );
            let parts = build_outer_statistics_parts(
                "IVF_PQ",
                "vec\"idx\\1",
                indices.len(),
                formats,
                1,
                3,
                500,
                2,
                100,
                vec![300, 200],
                updated_at,
            )
            .unwrap();
            let indices_bytes = serde_json::to_vec(&indices).unwrap();
            let actual = assemble_outer_statistics_in_place(parts, indices_bytes).unwrap();
            assert_eq!(actual, expected);
        }
    }

    async fn assert_dataset_stats_parity_with_oracle(ds: &Dataset, index_name: &str) {
        let direct = ds.index_statistics(index_name).await.unwrap();
        let metadatas = ds.load_indices_by_name(index_name).await.unwrap();
        let uuids: Vec<_> = metadatas.iter().map(|m| m.uuid).collect();
        let segments = ds
            .index_segment_statistics(index_name, &uuids)
            .await
            .unwrap();
        let from_segments = ds
            .index_statistics_from_segments(index_name, segments.clone())
            .await
            .unwrap();
        assert_eq!(
            direct, from_segments,
            "index_statistics and index_statistics_from_segments must match byte-for-byte for {index_name}"
        );

        let (segment_formats, num_segments_behind) =
            collect_segment_formats(ds, &metadatas).await.unwrap();
        let mut index_uri = None;
        let mut indices_stats = Vec::with_capacity(segments.len());
        for seg in segments {
            if !seg.index_type_uri.is_empty() {
                index_uri.get_or_insert(seg.index_type_uri);
            }
            indices_stats.push(seg.statistics);
        }
        let index_uri = index_uri.unwrap_or_else(|| "unknown".to_string());
        let index_type_hint = indices_stats
            .first()
            .and_then(|s| s.get("index_type"))
            .and_then(|v| v.as_str());
        let index_type = legacy_type_name(&index_uri, index_type_hint);
        let (
            num_indexed_rows_per_delta,
            num_indexed_fragments,
            num_unindexed_fragments,
            num_indexed_rows,
            num_unindexed_rows,
        ) = gather_fragment_statistics(ds, index_name)
            .await
            .unwrap()
            .unwrap();
        let updated_at = metadatas
            .iter()
            .filter_map(|m| m.created_at)
            .max()
            .map(|t| t.timestamp_millis() as u64);

        let oracle = original_outer_oracle_json(
            &index_type,
            index_name,
            indices_stats,
            segment_formats,
            num_segments_behind,
            num_indexed_fragments,
            num_indexed_rows,
            num_unindexed_fragments,
            num_unindexed_rows,
            num_indexed_rows_per_delta,
            updated_at,
        );
        assert_eq!(
            direct, oracle,
            "index_statistics must match original json! oracle byte-for-byte for {index_name}"
        );
    }

    #[tokio::test]
    async fn test_dataset_index_statistics_byte_parity_across_index_types() {
        let dim = 16;
        let num_rows = 300;
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vec_f32",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    dim as i32,
                ),
                false,
            ),
            Field::new(
                "vec_f16",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float16, true)),
                    dim as i32,
                ),
                false,
            ),
            Field::new(
                "vec_u8",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::UInt8, true)),
                    dim as i32,
                ),
                false,
            ),
        ]));

        let make_batch = |start: i32, rows: usize| {
            let f32_vals = generate_random_array(dim * rows);
            let f16_vals = Float16Array::from_iter_values(
                (0..dim * rows).map(|i| f16::from_f32((i % 97) as f32 * 0.1)),
            );
            let u8_vals = UInt8Array::from_iter_values((0..dim * rows).map(|i| (i % 251) as u8));
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from_iter_values(start..start + rows as i32)),
                    Arc::new(
                        FixedSizeListArray::try_new_from_values(f32_vals, dim as i32).unwrap(),
                    ),
                    Arc::new(
                        FixedSizeListArray::try_new_from_values(f16_vals, dim as i32).unwrap(),
                    ),
                    Arc::new(FixedSizeListArray::try_new_from_values(u8_vals, dim as i32).unwrap()),
                ],
            )
            .unwrap()
        };

        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(make_batch(0, num_rows))], schema.clone()),
            "memory://stats-parity",
            None,
        )
        .await
        .unwrap();

        // Multi-segment IVF_PQ (2 segments) + unindexed tail
        let pq_params = VectorIndexParams::ivf_pq(2, 8, 2, MetricType::L2, 2);
        ds.create_index(
            &["vec_f32"],
            IndexType::Vector,
            Some("ivf_pq_idx".to_string()),
            &pq_params,
            false,
        )
        .await
        .unwrap();
        ds.append(
            RecordBatchIterator::new(vec![Ok(make_batch(num_rows as i32, 32))], schema.clone()),
            None,
        )
        .await
        .unwrap();
        ds.optimize_indices(&lance_index::optimize::OptimizeOptions::append())
            .await
            .unwrap();
        ds.append(
            RecordBatchIterator::new(
                vec![Ok(make_batch((num_rows + 32) as i32, 16))],
                schema.clone(),
            ),
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            ds.load_indices_by_name("ivf_pq_idx").await.unwrap().len(),
            2
        );
        assert_dataset_stats_parity_with_oracle(&ds, "ivf_pq_idx").await;

        // IVF_RQ
        let rq_params = VectorIndexParams::with_ivf_rq_params(
            MetricType::L2,
            IvfBuildParams::new(2),
            RQBuildParams::new(1),
        );
        ds.create_index(
            &["vec_f32"],
            IndexType::Vector,
            Some("ivf_rq_idx".to_string()),
            &rq_params,
            true,
        )
        .await
        .unwrap();
        assert_dataset_stats_parity_with_oracle(&ds, "ivf_rq_idx").await;

        // IVF_FLAT (Float16) and IVF_FLAT (UInt8 / Hamming)
        let flat_params = VectorIndexParams::ivf_flat(2, MetricType::L2);
        ds.create_index(
            &["vec_f16"],
            IndexType::Vector,
            Some("ivf_flat_f16_idx".to_string()),
            &flat_params,
            true,
        )
        .await
        .unwrap();
        assert_dataset_stats_parity_with_oracle(&ds, "ivf_flat_f16_idx").await;

        let hamming_params = VectorIndexParams::ivf_flat(2, MetricType::Hamming);
        ds.create_index(
            &["vec_u8"],
            IndexType::Vector,
            Some("ivf_flat_u8_idx".to_string()),
            &hamming_params,
            true,
        )
        .await
        .unwrap();
        assert_dataset_stats_parity_with_oracle(&ds, "ivf_flat_u8_idx").await;

        // IVF_HNSW_SQ
        let hnsw_sq_params = VectorIndexParams::with_ivf_hnsw_sq_params(
            MetricType::L2,
            IvfBuildParams::new(2),
            HnswBuildParams::default(),
            SQBuildParams::default(),
        );
        ds.create_index(
            &["vec_f32"],
            IndexType::Vector,
            Some("ivf_hnsw_sq_idx".to_string()),
            &hnsw_sq_params,
            true,
        )
        .await
        .unwrap();
        assert_dataset_stats_parity_with_oracle(&ds, "ivf_hnsw_sq_idx").await;

        // Scalar BTree & Bitmap
        ds.create_index(
            &["id"],
            IndexType::Scalar,
            Some("btree_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
        assert_dataset_stats_parity_with_oracle(&ds, "btree_idx").await;

        ds.create_index(
            &["id"],
            IndexType::Bitmap,
            Some("bitmap_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
        assert_dataset_stats_parity_with_oracle(&ds, "bitmap_idx").await;

        // Empty definition-only vector index
        let empty_ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(RecordBatch::new_empty(schema.clone()))], schema),
            "memory://stats-parity-empty",
            None,
        )
        .await
        .unwrap();
        let mut empty_ds = empty_ds;
        empty_ds
            .create_index(
                &["vec_f32"],
                IndexType::Vector,
                Some("empty_vec_idx".to_string()),
                &flat_params,
                true,
            )
            .await
            .unwrap();
        assert_dataset_stats_parity_with_oracle(&empty_ds, "empty_vec_idx").await;
    }

    #[rstest]
    #[case::unset(None, true)]
    #[case::true_val(Some("true"), true)]
    #[case::false_val(Some("false"), false)]
    #[tokio::test]
    async fn test_dataset_index_statistics_centroids_env_unset_true_false(
        #[case] value: Option<&str>,
        #[case] expected_included: bool,
    ) {
        if rerun_in_child_process(&[(LANCE_INCLUDE_VECTOR_CENTROIDS_ENV, value)]) {
            return;
        }

        let dim = 8;
        let num_rows = 64;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
            ),
            false,
        )]));
        let f32_vals = generate_random_array(dim * num_rows);
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(
                FixedSizeListArray::try_new_from_values(f32_vals, dim as i32).unwrap(),
            )],
        )
        .unwrap();
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            "memory://stats-env-child",
            None,
        )
        .await
        .unwrap();
        let flat_params = VectorIndexParams::ivf_flat(2, MetricType::L2);
        ds.create_index(
            &["vec"],
            IndexType::Vector,
            Some("vec_idx".to_string()),
            &flat_params,
            true,
        )
        .await
        .unwrap();
        assert_dataset_stats_parity_with_oracle(&ds, "vec_idx").await;
        let parsed: serde_json::Value =
            serde_json::from_str(&ds.index_statistics("vec_idx").await.unwrap()).unwrap();
        assert_eq!(
            parsed["indices"][0].get("centroids").is_some(),
            expected_included
        );
    }

    /// 0.36 wrote its scalar details under another protobuf package, so an
    /// index it built and a later release extended has two type URLs.
    #[tokio::test]
    async fn test_describe_index_with_v036_and_current_segments() {
        let test_dir = copy_test_data_to_tmp("0.36.0/btree_in_index_pkg.lance").unwrap();
        let mut dataset = Dataset::open(&test_dir.path_str()).await.unwrap();
        let schema = Arc::new(Schema::from(dataset.schema()));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from_iter_values(1000..1010))],
        )
        .unwrap();
        dataset
            .append(RecordBatchIterator::new([Ok(batch)], schema), None)
            .await
            .unwrap();
        dataset
            .optimize_indices(&lance_index::optimize::OptimizeOptions::append())
            .await
            .unwrap();

        let type_urls = dataset
            .load_indices()
            .await
            .unwrap()
            .iter()
            .map(|index| index.index_details.as_ref().unwrap().type_url.clone())
            .collect::<HashSet<_>>();
        assert_eq!(type_urls.len(), 2, "{type_urls:?}");

        let described = dataset.describe_indices(None).await.unwrap();
        assert_eq!(described.len(), 1);
        assert_eq!(described[0].index_type(), "BTree");
        assert_eq!(described[0].segments().len(), 2);
        assert_eq!(described[0].rows_indexed(), 1010);
    }
}
