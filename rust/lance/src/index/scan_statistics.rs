// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt::Display;
use std::sync::Arc;

use chrono::{DateTime, Utc};
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::datatypes::FieldId;
use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use lance_index::pb::JsonIndexDetails;
use lance_index::pbold::{BTreeIndexDetails, InvertedIndexDetails, ZoneMapIndexDetails};
use lance_index::scalar::registry::{QueryDomain, ScalarIndexPlugin};
use lance_index::scalar::{
    bitmap::BITMAP_LOOKUP_NAME,
    bloomfilter::BLOOMFILTER_FILENAME,
    btree::BTREE_LOOKUP_NAME,
    inverted::{INVERT_LIST_FILE, METADATA_FILE},
    ngram::POSTINGS_FILENAME,
    zonemap::ZONEMAP_INDEX_FILENAME,
};
use lance_index::{INDEX_FILE_NAME, Index, IndexType, metrics::NoOpMetricsCollector};
use lance_io::storage::Path;
use lance_io::storage::Storage;
use lance_linalg::distance::DistanceType;
use lance_table::format::overlay::staleness::{
    collect_overlay_stale_rows_for_segment, overlaid_fragments,
};
use lance_table::format::{DataFile, Fragment, IndexMetadata};
use lance_table::system_index::is_system_index;
use lance_table_runtime::commit::load_all_indices_from_metadata;
use prost::Message;
use roaring::RoaringBitmap;
use serde_json::Value;
use uuid::Uuid;

use super::append::is_definition_only_segment;
use super::field_dependencies::described_field_ids;
use super::lifecycle::DerivedIndexListing;
use super::loading::DatasetIndexInternalExt;
use super::loading::recover_scalar_query_domain;
use super::provenance::{
    legacy_row_id_coverage_requires_verification, legacy_row_id_has_suspect_fragments,
    plain_fts_coverage_requires_verification, plain_fts_rewrite_candidates,
};
use super::scalar::{IndexDetails, SCALAR_INDEX_PLUGIN_REGISTRY};
use super::segment::{
    index_is_usable, index_type_is_known, segment_has_vector_details, unsupported_index_version,
};
use super::statistics::empty_fragment_bitmap_has_unknown_coverage;
use super::vector::details::{
    decode_vector_details, decoded_vector_index_type, recorded_vector_metric, vector_details_value,
};
use super::vector::hnsw_statistics::{IndexScanHnswStatistics, inspect_hnsw};
use super::vector::ivf::IVFIndex;
use super::vector::utils::infer_vector_element_type;
use crate::{Dataset, Error, Result};

mod coverage_gaps;
mod physical;

use physical::collect_physical_statistics;
pub use physical::{
    IndexLabelStatistics, IndexNGramStatistics, IndexScanEntryCount, IndexScanEntryUnit,
    IndexScanFtsStatistics, IndexScanScalarStatistics, IndexTermStatistics,
};

/// Controls how much storage inspection is allowed when collecting index scan statistics.
///
/// See [Dataset::index_scan_statistics] for an example.
#[derive(Debug, Clone, Copy, Default)]
pub struct IndexScanStatisticsOptions {
    include_segment_stats: bool,
    include_partition_bytes: bool,
    resolve_data_file_sizes: bool,
    include_scalar_stats: bool,
    include_fts_stats: bool,
    include_hnsw_stats: bool,
    include_coverage_gaps: bool,
}

impl IndexScanStatisticsOptions {
    /// Allow fragment-reuse resolution, FTS, legacy JSON, v0 ZoneMap,
    /// BloomFilter, and legacy vector coverage verification, and IVF model
    /// inspection.
    ///
    /// This may read index files and open a handle per eligible segment.
    /// The layout occupies space proportional to the sum of their partition counts.
    pub fn with_segment_stats(mut self, include_segment_stats: bool) -> Self {
        self.include_segment_stats = include_segment_stats;
        self
    }

    /// Include exact IVF partition payload bytes where the file layout permits.
    ///
    /// Requires [Self::with_segment_stats] to be enabled. Only metadata is
    /// used to determine the encoded byte ranges.
    pub fn with_partition_bytes(mut self, include_partition_bytes: bool) -> Self {
        self.include_partition_bytes = include_partition_bytes;
        self
    }

    /// Resolve file sizes missing from the manifest using object metadata requests.
    /// Each distinct file is resolved at most once per call.
    pub fn with_data_file_size_resolution(mut self, resolve_data_file_sizes: bool) -> Self {
        self.resolve_data_file_sizes = resolve_data_file_sizes;
        self
    }

    /// Inspect scalar lookups, summaries, file footers, and projected key
    /// dictionaries for stored structure and exact entry counts where supported.
    /// Use the keyed lookup methods to read individual posting values.
    pub fn with_scalar_stats(mut self, include_scalar_stats: bool) -> Self {
        self.include_scalar_stats = include_scalar_stats;
        self
    }

    /// Inspect native FTS document footers, token dictionaries, and posting
    /// length metadata for physical corpus statistics.
    pub fn with_fts_stats(mut self, include_fts_stats: bool) -> Self {
        self.include_fts_stats = include_fts_stats;
        self
    }

    /// Read graph metadata from the root file of supported IVF-HNSW segments.
    ///
    /// This reads file and partition metadata without opening graph partitions
    /// or resolving query coverage.
    pub fn with_hnsw_stats(mut self, include_hnsw_stats: bool) -> Self {
        self.include_hnsw_stats = include_hnsw_stats;
        self
    }

    /// Count live eligible rows missing from supported IVF indices.
    ///
    /// This scans the vector column of covered fragments and the index row-ID
    /// columns. It can also read deletion and row-ID mapping metadata.
    pub fn with_coverage_gaps(mut self, include_coverage_gaps: bool) -> Self {
        self.include_coverage_gaps = include_coverage_gaps;
        self
    }
}

/// Recorded facts about one named index and the dataset snapshot containing it.
///
/// See [Dataset::index_scan_statistics] for an example.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct IndexScanStatistics {
    /// Version of the dataset handle used for the inspection.
    pub dataset_version: u64,
    /// Number of current fragments.
    pub fragment_count: u64,
    /// Live rows in all current fragments, if their counts are known.
    pub live_rows: Option<u64>,
    /// Deleted slots in current fragments, if their counts are known.
    pub deleted_rows: Option<u64>,
    /// Whole-file bytes for unique base and overlay files in current fragments, if known.
    pub total_data_bytes: Option<u64>,
    /// Logical index name.
    pub index_name: String,
    /// Field IDs the index searches on, in key order.
    pub keyed_field_ids: Vec<FieldId>,
    /// Field IDs whose values the index carries.
    pub covering_field_ids: Vec<FieldId>,
    /// Persisted details type URL, when present and shared by every segment.
    pub type_url: Option<String>,
    /// Recorded index type, when known and shared by every segment.
    pub index_type: Option<String>,
    /// Recorded vector metric, when known and shared by every segment.
    pub metric_type: Option<DistanceType>,
    /// Recorded configuration, when known and shared by every segment.
    pub details: Option<Value>,
    /// Whole-file bytes for all registered segments, if their file lists are known.
    pub total_index_bytes: Option<u64>,
    /// Current whole-fragment coverage, if interpretable for every segment.
    pub coverage: Option<IndexScanCoverage>,
    /// Exact stored entries across all materialized segments, when measured in a common unit.
    pub index_entry_count: Option<IndexScanEntryCount>,
    /// All registered segments in manifest order.
    pub segments: Vec<IndexScanSegmentStatistics>,
}

/// Whole-fragment coverage and overlay replay for one index scan.
///
/// See [Dataset::index_scan_statistics] for an example.
#[cfg_attr(test, derive(PartialEq))]
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct IndexScanCoverage {
    /// Number of distinct current fragments referenced by the segments.
    pub covered_fragment_count: u64,
    /// Current fragments outside the union of segment coverage.
    pub uncovered_fragment_ids: RoaringBitmap,
    /// Live rows in the covered fragment union, if their counts are known.
    pub covered_fragment_live_rows: Option<u64>,
    /// Live rows in uncovered fragments, if their counts are known.
    pub uncovered_fragment_live_rows: Option<u64>,
    /// Whole-file bytes for unique base and overlay files in covered fragments, if known.
    pub covered_data_bytes: Option<u64>,
    /// Whole-file bytes for unique base and overlay files in uncovered fragments, if known.
    /// A file shared with a covered fragment also contributes to covered bytes.
    pub uncovered_data_bytes: Option<u64>,
    /// Fraction of live rows in covered fragments, if known. Zero for a known empty dataset.
    pub covered_live_row_ratio: Option<f64>,
    /// Distinct physical slots requiring overlay replay in covered fragments, including deleted slots.
    pub overlay_stale_row_slots: u64,
    /// Eligible live rows in covered fragments absent from every covering
    /// segment. Overlay replay rows are counted separately. Absent unless
    /// requested and all required row memberships can be verified.
    pub missing_live_rows: Option<u64>,
}

/// Statistics for one registered segment of a logical index.
///
/// See [Dataset::index_scan_statistics] for an example.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct IndexScanSegmentStatistics {
    /// Segment identity.
    pub uuid: Uuid,
    /// Segment format version.
    pub index_version: i32,
    /// Recorded segment creation time, if present.
    pub created_at: Option<DateTime<Utc>>,
    /// Explicit storage base ID, if set.
    pub base_id: Option<u32>,
    /// Dataset version recorded as the segment's maintenance watermark.
    pub dataset_version_at_last_update: u64,
    /// Recorded whole-file bytes, if the segment has a file list.
    pub size_bytes: Option<u64>,
    /// Recorded index type, if known.
    pub index_type: Option<String>,
    /// Recorded vector metric, if known.
    pub metric_type: Option<DistanceType>,
    /// Recorded configuration, if understood by the reader.
    pub details: Option<Value>,
    /// Current fragment membership. An empty bitmap means known zero coverage.
    /// `None` means coverage is unavailable.
    pub covered_fragment_ids: Option<RoaringBitmap>,
    /// Live rows in those fragments, if known. Segments may overlap.
    pub covered_fragment_live_rows: Option<u64>,
    /// Deleted slots in those fragments, if known. Segments may overlap.
    pub covered_fragment_deleted_rows: Option<u64>,
    /// Exact stored entries, when requested and available from the supported reader.
    pub index_entry_count: Option<IndexScanEntryCount>,
    /// Physical scalar structure, when requested and available.
    pub scalar: Option<IndexScanScalarStatistics>,
    /// Physical FTS corpus statistics, when requested and available.
    pub fts: Option<IndexScanFtsStatistics>,
    /// Physical IVF layout, when requested and available.
    pub ivf: Option<IndexScanIvfStatistics>,
    /// Physical HNSW graph summaries, when requested and available.
    pub hnsw: Option<IndexScanHnswStatistics>,
}

/// Physical entry counts from a materialized IVF segment.
///
/// See [Dataset::index_scan_statistics] for an example.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct IndexScanIvfStatistics {
    /// Stored vector entries, which can include deleted rows or multiple entries per row.
    pub indexed_vector_entries: u64,
    /// Number of partitions in the segment.
    pub num_partitions: u64,
    /// Stored vector entries per partition in partition-ID order.
    pub partition_entry_counts: Vec<u64>,
    /// Encoded payload bytes per partition, in the same order as
    /// [Self::partition_entry_counts]. Absent unless requested and every
    /// required payload range can be attributed. File-wide metadata is excluded.
    pub partition_bytes: Option<Vec<u64>>,
}

impl Dataset {
    /// Inspect all registered segments of a named data index at this snapshot.
    ///
    /// By default, only the pinned manifest may be read. Missing facts remain
    /// absent. This includes current coverage on fragment-reuse snapshots,
    /// some legacy JSON indices, v0 ZoneMap and BloomFilter indices on
    /// stable-row-ID tables, and legacy vector segments with overlapping
    /// declared coverage. Coverage for overlapping legacy vector segments
    /// that store stable row IDs also remains unavailable in detailed mode.
    /// [IndexScanStatisticsOptions::with_segment_stats] permits additional
    /// query-visible metadata and index reads, including partition reads to
    /// verify legacy vector coverage. Inspection is read-only. Each data byte
    /// total counts a file once by storage base and path.
    /// [IndexScanStatisticsOptions::with_data_file_size_resolution] permits HEAD
    /// requests for missing sizes. Scalar and FTS inspection read only the
    /// auxiliary files described by their options and preserve coverage semantics.
    /// [IndexScanStatisticsOptions::with_hnsw_stats] independently permits
    /// reading the root graph index file's metadata.
    /// Use [IndexScanStatisticsOptions::with_partition_bytes] with segment
    /// statistics to include exact IVF payload sizes where available.
    /// [IndexScanStatisticsOptions::with_coverage_gaps] scans live vectors and
    /// stored row IDs for supported IVF indices.
    /// JSON details include `target_index_type` and, when recorded,
    /// `target_index_version` for each resolved wrapper.
    ///
    /// # Examples
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// use lance::index::{IndexScanStatistics, IndexScanStatisticsOptions};
    ///
    /// async fn inspect(dataset: &Dataset, name: &str) -> Result<IndexScanStatistics> {
    ///     dataset
    ///         .index_scan_statistics(
    ///             name,
    ///             IndexScanStatisticsOptions::default()
    ///                 .with_segment_stats(true)
    ///                 .with_partition_bytes(true),
    ///         )
    ///         .await
    /// }
    /// ```
    pub async fn index_scan_statistics(
        &self,
        index_name: &str,
        options: IndexScanStatisticsOptions,
    ) -> Result<IndexScanStatistics> {
        let mut results = self
            .collect_index_scan_statistics(&[index_name], options)
            .await?;
        results
            .pop()
            .ok_or_else(|| Error::index_not_found(format!("name={index_name}")))
    }

    /// Inspect named indices at this snapshot in input order.
    ///
    /// Repeated names share inspection work. An empty list requires no reads.
    /// See [Self::index_scan_statistics] for the available read options.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use lance::index::{IndexScanStatistics, IndexScanStatisticsOptions};
    /// # async fn inspect(dataset: &Dataset) -> Result<Vec<IndexScanStatistics>> {
    /// let names = vec!["embedding_idx".to_owned(), "category_idx".to_owned()];
    /// dataset.index_scan_statistics_many(&names, IndexScanStatisticsOptions::default()).await
    /// # }
    /// ```
    pub async fn index_scan_statistics_many(
        &self,
        index_names: &[String],
        options: IndexScanStatisticsOptions,
    ) -> Result<Vec<IndexScanStatistics>> {
        let names = index_names.iter().map(String::as_str).collect::<Vec<_>>();
        self.collect_index_scan_statistics(&names, options).await
    }

    async fn collect_index_scan_statistics(
        &self,
        names: &[&str],
        options: IndexScanStatisticsOptions,
    ) -> Result<Vec<IndexScanStatistics>> {
        if options.include_partition_bytes && !options.include_segment_stats {
            return Err(Error::invalid_input(
                "include_partition_bytes requires include_segment_stats",
            ));
        }
        if names.is_empty() {
            return Ok(Vec::new());
        }
        let table = self.table_view().to_table();
        let registered = table.load_index_metadata().await?;
        let groups = group_registered_indices(&registered, names)?;
        let has_reuse = registered
            .iter()
            .any(|segment| segment.name == FRAG_REUSE_INDEX_NAME);
        let listing =
            if (options.include_segment_stats || options.include_coverage_gaps) && has_reuse {
                let hook = crate::io::commit::LanceCommitHook::new(self.session.clone());
                let indices =
                    load_all_indices_from_metadata(&table, registered.clone(), Some(&hook)).await?;
                Some(self.derive_index_listing(indices).await?)
            } else {
                None
            };
        let query_groups = listing
            .as_ref()
            .map(|listing| group_indices(&listing.indices, names));
        let fragments = self.load_all_fragments().await?;
        let snapshot =
            SnapshotFacts::new(self, &fragments, options.resolve_data_file_sizes).await?;
        let mut statistics: HashMap<&str, usize> = HashMap::with_capacity(groups.len());
        let mut results: Vec<IndexScanStatistics> = Vec::with_capacity(names.len());
        for &name in names {
            if let Some(&position) = statistics.get(name) {
                results.push(results[position].clone());
            } else {
                let stats = self
                    .collect_named_scan_statistics(
                        &groups[name],
                        &snapshot,
                        has_reuse,
                        listing
                            .as_ref()
                            .zip(query_groups.as_ref().map(|groups| groups[name].as_slice())),
                        options,
                    )
                    .await?;
                statistics.insert(name, results.len());
                results.push(stats);
            }
        }
        Ok(results)
    }

    async fn collect_named_scan_statistics(
        &self,
        segments: &[&IndexMetadata],
        snapshot: &SnapshotFacts<'_>,
        has_reuse: bool,
        listing: Option<(&DerivedIndexListing, &[&IndexMetadata])>,
        options: IndexScanStatisticsOptions,
    ) -> Result<IndexScanStatistics> {
        let first = segments[0];
        let index_name = first.name.as_str();
        let version = self.manifest().version;
        let context = format!("snapshot {version}, index '{index_name}'");
        validate_scan_group(segments, &context)?;

        let mut query_segments = HashMap::with_capacity(segments.len());
        if let Some((_, segments)) = listing {
            query_segments.extend(
                segments
                    .iter()
                    .copied()
                    .map(|segment| (segment.uuid, segment)),
            );
        } else if options.include_segment_stats && !has_reuse {
            query_segments.extend(
                segments
                    .iter()
                    .copied()
                    .filter(|segment| index_is_usable(segment))
                    .map(|segment| (segment.uuid, segment)),
            );
        }

        // Fragment reuse requires its own coverage derivation. An empty map
        // for a reuse snapshot leaves all current coverage unknown.
        let no_coverage = HashMap::new();
        let reuse_coverage = has_reuse.then(|| {
            let verified = listing
                .map(|(listing, _)| listing)
                .filter(|listing| !listing.unverifiable.contains(index_name));
            ReuseCoverage {
                segments: if verified.is_some() {
                    &query_segments
                } else {
                    &no_coverage
                },
                empty_segments: verified.map(|listing| &listing.empty_segments),
            }
        });
        let mut legacy_vector_coverage = if !has_reuse {
            overlapping_legacy_vector_segments(self, segments, &snapshot.live_fragments)
        } else {
            HashMap::new()
        };
        let mut layouts = if options.include_segment_stats {
            inspect_ivf(
                self,
                index_name,
                segments.iter().filter_map(|stored| {
                    // Legacy inference can fill a name's query metadata. Keep
                    // the persisted reader and family authoritative when present.
                    if stored.index_details.is_some()
                        && (!index_is_usable(stored) || !segment_has_vector_details(stored))
                    {
                        return None;
                    }
                    query_segments
                        .get(&stored.uuid)
                        .map(|query| (*stored, *query))
                }),
                &mut legacy_vector_coverage,
                options.include_partition_bytes,
            )
            .await?
        } else {
            HashMap::new()
        };
        let mut stats = collect_manifest_statistics(
            self,
            segments,
            snapshot,
            reuse_coverage,
            &legacy_vector_coverage,
            options,
            &context,
        )
        .await?;
        for (stored, segment) in segments.iter().copied().zip(&mut stats.segments) {
            segment.ivf = layouts.remove(&segment.uuid);
            if options.include_hnsw_stats
                && matches!(
                    segment.index_type.as_deref(),
                    Some("IVF_HNSW_FLAT" | "IVF_HNSW_PQ" | "IVF_HNSW_SQ" | "IVF_HNSW_RQ")
                )
                && index_is_usable(stored)
                && !is_definition_only_segment(stored)
            {
                segment.hnsw = inspect_hnsw(self, stored).await.map_err(|error| {
                    Error::index(format!(
                        "{context}, segment {}, {INDEX_FILE_NAME}: {error}",
                        stored.uuid
                    ))
                })?;
            }
        }
        if options.include_scalar_stats || options.include_fts_stats {
            collect_physical_statistics(self, segments, options, &mut stats, &context).await?;
        }
        Ok(stats)
    }
}

fn validate_scan_group(segments: &[&IndexMetadata], context: &str) -> Result<()> {
    let first = segments[0];
    let mut uuids = HashSet::with_capacity(segments.len());
    for segment in segments {
        if !uuids.insert(segment.uuid) {
            return Err(Error::index(format!(
                "{context}: duplicate segment {}",
                segment.uuid
            )));
        }
        if !first.declares_same_fields(segment) {
            return Err(Error::index(format!(
                "{context}: segments {} and {} declare different keyed or carried fields",
                first.uuid, segment.uuid
            )));
        }
    }
    Ok(())
}

fn group_registered_indices<'a, 'n>(
    registered: &'a [IndexMetadata],
    names: &[&'n str],
) -> Result<HashMap<&'n str, Vec<&'a IndexMetadata>>> {
    let groups = group_indices(registered, names);
    for &name in names {
        let first = groups[name]
            .first()
            .ok_or_else(|| Error::index_not_found(format!("name={name}")))?;
        if is_system_index(first) {
            return Err(Error::not_supported(format!(
                "Index scan statistics are unavailable for system index '{name}'"
            )));
        }
    }
    Ok(groups)
}

fn group_indices<'a, 'n>(
    registered: &'a [IndexMetadata],
    names: &[&'n str],
) -> HashMap<&'n str, Vec<&'a IndexMetadata>> {
    let mut groups: HashMap<_, Vec<_>> = names.iter().map(|&name| (name, Vec::new())).collect();
    for segment in registered {
        if let Some(group) = groups.get_mut(segment.name.as_str()) {
            group.push(segment);
        }
    }
    groups
}

fn overlapping_legacy_vector_segments(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    live_fragments: &RoaringBitmap,
) -> HashMap<Uuid, Option<RoaringBitmap>> {
    // Pre-details manifests can omit both the type marker and the file list.
    // A vector-typed key is only a hint. Detailed inspection checks the files
    // and verifies membership using the legacy IVF-PQ reader.
    let may_be_vector = |segment: &IndexMetadata| {
        segment_has_vector_details(segment)
            || (segment.index_details.is_none()
                && segment.files.is_none()
                && indexes_vector_column(dataset, segment))
    };
    if segments.len() < 2
        || !segments
            .iter()
            .any(|segment| segment.index_version == 0 && may_be_vector(segment))
    {
        return HashMap::new();
    }
    let declared = || {
        segments
            .iter()
            .filter(|segment| may_be_vector(segment))
            .filter_map(|segment| {
                segment
                    .fragment_bitmap
                    .as_ref()
                    .map(|bitmap| (segment, bitmap))
            })
    };
    // Historical delta writers could copy the preceding segment's bitmap.
    // Only overlaps that could still affect this snapshot need verification.
    let mut seen = RoaringBitmap::new();
    let mut overlapping = RoaringBitmap::new();
    for (_, bitmap) in declared() {
        overlapping |= &seen & bitmap;
        seen |= bitmap;
    }
    overlapping &= live_fragments;
    declared()
        .filter(|(segment, bitmap)| segment.index_version == 0 && !bitmap.is_disjoint(&overlapping))
        .map(|(segment, _)| (segment.uuid, None))
        .collect()
}

struct ReuseCoverage<'a> {
    segments: &'a HashMap<Uuid, &'a IndexMetadata>,
    empty_segments: Option<&'a HashSet<Uuid>>,
}

async fn collect_manifest_statistics(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    snapshot: &SnapshotFacts<'_>,
    reuse_coverage: Option<ReuseCoverage<'_>>,
    legacy_vector_coverage: &HashMap<Uuid, Option<RoaringBitmap>>,
    options: IndexScanStatisticsOptions,
    context: &str,
) -> Result<IndexScanStatistics> {
    let version = dataset.manifest().version;
    let first = segments[0];
    let index_name = &first.name;
    let fragments = &snapshot.fragments;
    let overlaid = &snapshot.overlaid;
    let mut result_segments = Vec::with_capacity(segments.len());
    let mut identities = Vec::with_capacity(segments.len());
    let mut json_domains = Vec::with_capacity(segments.len());
    let mut has_json = false;
    let mut covered = RoaringBitmap::new();
    let mut stale = HashMap::new();
    let check_plain_fts = dataset.manifest().uses_stable_row_ids();
    let fts_withdrawals = if check_plain_fts
        && (options.include_segment_stats
            || (options.include_coverage_gaps && reuse_coverage.is_some()))
        && segments
            .iter()
            .any(|segment| plain_fts_coverage_requires_verification(segment))
    {
        Some(dataset.fts_withdrawals(index_name).await?)
    } else {
        None
    };
    let legacy_row_id_staleness = if check_plain_fts
        && (options.include_segment_stats
            || (options.include_coverage_gaps && reuse_coverage.is_some()))
        && segments
            .iter()
            .any(|segment| legacy_row_id_coverage_requires_verification(segment))
    {
        Some(dataset.legacy_row_id_scalar_staleness(index_name).await?)
    } else {
        None
    };
    let current = snapshot.live_fragments.as_ref();
    for stored in segments {
        let segment_context = format!("{context}, segment {}", stored.uuid);
        let configuration = recorded_configuration(stored)
            .map_err(|error| Error::index(format!("{segment_context}: {error}")))?;
        let is_json = matches!(
            configuration.identity,
            Some(ConfigurationIdentity::Json(..))
        );
        identities.push(configuration.identity);
        let mut json_domain = configuration.json_domain;
        let derived_empty = reuse_coverage
            .as_ref()
            .and_then(|reuse| reuse.empty_segments)
            .is_some_and(|empty| empty.contains(&stored.uuid));
        let coverage_metadata = match reuse_coverage.as_ref() {
            None => Some(*stored),
            Some(_) if derived_empty => Some(*stored),
            Some(reuse) if stored.index_details.is_none() || index_is_usable(stored) => {
                reuse.segments.get(&stored.uuid).copied()
            }
            Some(_) => None,
        };
        let coverage_metadata = coverage_metadata.filter(|metadata| {
            !configuration.coverage_blocked
                && index_is_usable(metadata)
                && metadata.fragment_bitmap.as_ref().is_some_and(|bitmap| {
                    !bitmap.is_empty()
                        || ((derived_empty || metadata.index_details.is_some())
                            && !empty_fragment_bitmap_has_unknown_coverage(metadata))
                })
        });
        let registered = coverage_metadata.and_then(|segment| {
            if derived_empty {
                Some(RoaringBitmap::new())
            } else {
                segment.effective_fragment_bitmap(current)
            }
        });
        // The scanner checks domains before verifying legacy JSON coverage.
        let participates_in_domain_agreement =
            registered.as_ref().is_some_and(|bitmap| !bitmap.is_empty());
        let needs_type_recovery =
            is_json && json_domain.is_none() && participates_in_domain_agreement;
        if options.include_segment_stats
            && needs_type_recovery
            && let Some(details) = &stored.index_details
        {
            let details = IndexDetails(details.clone());
            let plugin = details.get_plugin()?;
            match recover_scalar_query_domain(dataset, stored, &details, plugin).await {
                Ok(recovered) => json_domain = recovered.map(|(_, domain)| domain),
                Err(error) => {
                    log::warn!("Could not verify the value type of {segment_context}: {error}")
                }
            }
        }
        let bitmap = if let Some(verified) = legacy_vector_coverage.get(&stored.uuid) {
            registered
                .zip(verified.as_ref())
                .map(|(mut bitmap, verified)| {
                    bitmap &= verified;
                    bitmap
                })
        } else if let Some(removed) = fts_withdrawals
            .as_ref()
            .and_then(|withdrawals| withdrawals.get(&stored.uuid))
        {
            registered.map(|coverage| coverage - removed)
        } else if (needs_type_recovery && json_domain.is_none())
            || (check_plain_fts
                && fts_withdrawals.is_none()
                && !plain_fts_rewrite_candidates(dataset, stored)
                    .await?
                    .is_empty())
        {
            None
        } else if dataset.manifest().uses_stable_row_ids()
            && stored.legacy_json_coverage_requires_verification()
            && participates_in_domain_agreement
        {
            if options.include_segment_stats && reuse_coverage.is_none() {
                dataset.verified_legacy_json_query_fragments(stored).await
            } else {
                None
            }
        } else if dataset.manifest().uses_stable_row_ids()
            && stored.zone_coverage_requires_verification()
            && participates_in_domain_agreement
        {
            if reuse_coverage.is_some() {
                registered
            } else if options.include_segment_stats {
                let (verified, unverifiable, _) =
                    Box::pin(dataset.verify_zone_coverage_in_listing(
                        Arc::new(vec![(**stored).clone()]),
                        None,
                        None,
                    ))
                    .await?;
                unverifiable
                    .is_empty()
                    .then(|| verified[0].effective_fragment_bitmap(current))
                    .flatten()
            } else {
                None
            }
        } else {
            registered
        };
        let bitmap = if let Some(staleness) = legacy_row_id_staleness
            .as_ref()
            .and_then(|map| map.get(&stored.uuid))
        {
            bitmap.map(|coverage| coverage - &staleness.withdrawn_fragments)
        } else if check_plain_fts
            && legacy_row_id_staleness.is_none()
            && legacy_row_id_has_suspect_fragments(dataset, stored).await?
        {
            None
        } else {
            bitmap
        };
        if participates_in_domain_agreement {
            has_json |= is_json;
            json_domains.push(json_domain);
        }
        let counts = if let (Some(metadata), Some(bitmap)) = (coverage_metadata, &bitmap) {
            covered |= bitmap;
            if !bitmap.is_empty() {
                if !overlaid.is_empty() {
                    let scoped_metadata;
                    let metadata = if metadata.fragment_bitmap.as_ref() == Some(bitmap) {
                        metadata
                    } else {
                        scoped_metadata = IndexMetadata {
                            fragment_bitmap: Some(bitmap.clone()),
                            ..metadata.clone()
                        };
                        &scoped_metadata
                    };
                    collect_overlay_stale_rows_for_segment(
                        metadata,
                        overlaid,
                        &mut stale,
                        dataset.schema(),
                    )?;
                }
                if let Some(seg_staleness) = legacy_row_id_staleness
                    .as_ref()
                    .and_then(|map| map.get(&stored.uuid))
                {
                    for (&frag_id, offsets) in &seg_staleness.stale_rows {
                        if bitmap.contains(frag_id) {
                            *stale.entry(frag_id).or_default() |= offsets;
                        }
                    }
                }
            }
            Some(fragments.sum_rows(bitmap, &segment_context)?)
        } else {
            None
        };
        let size_bytes = stored
            .files
            .as_ref()
            .map(|files| {
                checked_sum(
                    files.iter().map(|file| Some(file.size_bytes)),
                    &segment_context,
                    "index bytes",
                )
            })
            .transpose()?
            .flatten();
        // The manifest stores millisecond precision. A commit cache may retain
        // the writer's sub-millisecond value, so narrow it here to report the
        // same timestamp a reopened snapshot would.
        let created_at = stored
            .created_at
            .and_then(|created_at| DateTime::from_timestamp_millis(created_at.timestamp_millis()));
        result_segments.push(IndexScanSegmentStatistics {
            uuid: stored.uuid,
            index_version: stored.index_version,
            created_at,
            base_id: stored.base_id,
            dataset_version_at_last_update: stored.dataset_version,
            size_bytes,
            index_type: configuration.index_type,
            metric_type: configuration.metric_type,
            details: configuration.details,
            covered_fragment_ids: bitmap,
            covered_fragment_live_rows: counts.and_then(|counts| counts.live),
            covered_fragment_deleted_rows: counts.and_then(|counts| counts.deleted),
            index_entry_count: None,
            scalar: None,
            fts: None,
            ivf: None,
            hnsw: None,
        });
    }

    let totals = snapshot.rows;
    // All scanner candidates must prove one query domain.
    let agrees_on_json_domain = !has_json
        || json_domains.len() <= 1
        || common_value(json_domains.iter().map(Option::as_ref)).is_some();
    let coverage = if agrees_on_json_domain
        && result_segments
            .iter()
            .all(|segment| segment.covered_fragment_ids.is_some())
    {
        let uncovered = current - &covered;
        let covered_live = fragments.sum_live(&covered, context)?;
        let missing_live_rows = if options.include_coverage_gaps {
            let contributors =
                segments
                    .iter()
                    .zip(&result_segments)
                    .filter_map(|(&stored, result)| {
                        let bitmap = result
                            .covered_fragment_ids
                            .as_ref()
                            .filter(|bitmap| !bitmap.is_empty())?;
                        let metadata = reuse_coverage.as_ref().map_or(Some(stored), |reuse| {
                            reuse.segments.get(&stored.uuid).copied()
                        })?;
                        Some((metadata, result, bitmap))
                    });
            coverage_gaps::count_missing_live_rows(dataset, first, contributors, &covered, &stale)
                .await
                .map_err(|error| Error::index(format!("{context}, coverage gaps: {error}")))?
        } else {
            None
        };
        Some(IndexScanCoverage {
            covered_fragment_count: covered.len(),
            covered_fragment_live_rows: covered_live,
            uncovered_fragment_live_rows: fragments.sum_live(&uncovered, context)?,
            covered_data_bytes: fragments.sum_bytes(
                &covered,
                snapshot.resolved_sizes.as_ref(),
                context,
            )?,
            uncovered_data_bytes: fragments.sum_bytes(
                &uncovered,
                snapshot.resolved_sizes.as_ref(),
                context,
            )?,
            uncovered_fragment_ids: uncovered,
            covered_live_row_ratio: covered_live.zip(totals.live).map(|(covered, total)| {
                if total == 0 {
                    0.0
                } else {
                    covered as f64 / total as f64
                }
            }),
            overlay_stale_row_slots: checked_sum(
                stale.values().map(|bitmap| Some(bitmap.len())),
                context,
                "stale row slots",
            )?
            .unwrap_or_default(),
            missing_live_rows,
        })
    } else {
        None
    };

    let type_url = common_value(segments.iter().map(|segment| {
        segment
            .index_details
            .as_ref()
            .map(|details| &details.type_url)
    }))
    .cloned();
    let details = common_value(identities.iter().map(Option::as_ref)).and_then(|_| {
        common_value(
            result_segments
                .iter()
                .map(|segment| segment.details.as_ref()),
        )
        .cloned()
    });
    Ok(IndexScanStatistics {
        dataset_version: version,
        fragment_count: current.len(),
        live_rows: totals.live,
        deleted_rows: totals.deleted,
        total_data_bytes: snapshot.data_bytes,
        index_name: index_name.to_string(),
        keyed_field_ids: described_field_ids(first).into_owned(),
        covering_field_ids: first.covering_fields.clone(),
        type_url,
        index_type: common_value(
            result_segments
                .iter()
                .map(|segment| segment.index_type.as_ref()),
        )
        .cloned(),
        metric_type: common_value(
            result_segments
                .iter()
                .map(|segment| segment.metric_type.as_ref()),
        )
        .copied(),
        details,
        total_index_bytes: checked_sum(
            result_segments.iter().map(|segment| segment.size_bytes),
            context,
            "index bytes",
        )?,
        coverage,
        index_entry_count: None,
        segments: result_segments,
    })
}

fn common_value<'a, T: PartialEq>(
    mut values: impl Iterator<Item = Option<&'a T>>,
) -> Option<&'a T> {
    let first = values.next().flatten()?;
    values.all(|value| value == Some(first)).then_some(first)
}

#[derive(Default)]
struct RecordedConfiguration {
    index_type: Option<String>,
    metric_type: Option<DistanceType>,
    details: Option<Value>,
    identity: Option<ConfigurationIdentity>,
    coverage_blocked: bool,
    json_domain: Option<QueryDomain>,
}

#[derive(PartialEq)]
enum ConfigurationIdentity {
    Vector,
    Scalar(String, Vec<u8>),
    Json(Option<u32>, Box<Self>),
}

fn recorded_configuration(segment: &IndexMetadata) -> Result<RecordedConfiguration> {
    let Some(details) = segment.index_details.clone().map(IndexDetails) else {
        return Ok(RecordedConfiguration::default());
    };
    if !index_type_is_known(segment) {
        return Ok(RecordedConfiguration::default());
    }
    if details.is_vector() {
        let decoded = decode_vector_details(&details.0);
        if unsupported_index_version(segment).is_some() {
            return Ok(RecordedConfiguration {
                metric_type: decoded
                    .ok()
                    .flatten()
                    .as_ref()
                    .and_then(recorded_vector_metric),
                ..Default::default()
            });
        }
        let Some(decoded) = decoded? else {
            return Ok(RecordedConfiguration {
                index_type: Some("Vector".to_string()),
                ..Default::default()
            });
        };
        Ok(RecordedConfiguration {
            index_type: Some(decoded_vector_index_type(&decoded)),
            metric_type: recorded_vector_metric(&decoded),
            details: Some(vector_details_value(decoded)?),
            identity: Some(ConfigurationIdentity::Vector),
            ..Default::default()
        })
    } else {
        let plugin = details.get_plugin()?;
        let index_type = Some(plugin.name().to_string());
        if unsupported_index_version(segment).is_some() {
            return Ok(RecordedConfiguration {
                index_type,
                ..Default::default()
            });
        }
        let mut recorded = RecordedConfiguration {
            index_type,
            ..Default::default()
        };
        if let Some(configuration) = scalar_configuration(
            &details.0,
            plugin,
            segment.index_version as u32,
            &segment.name,
        )? {
            recorded.identity = Some(configuration.identity);
            recorded.details = Some(configuration.details);
            recorded.coverage_blocked = configuration.coverage_blocked;
            recorded.json_domain = configuration.json_domain;
        } else {
            recorded.coverage_blocked = true;
        }
        Ok(recorded)
    }
}

struct ScalarConfiguration {
    identity: ConfigurationIdentity,
    details: Value,
    coverage_blocked: bool,
    json_domain: Option<QueryDomain>,
}

fn scalar_configuration(
    details: &prost_types::Any,
    plugin: &dyn ScalarIndexPlugin,
    index_version: u32,
    index_name: &str,
) -> Result<Option<ScalarConfiguration>> {
    let payload = details.value.as_slice();
    // The registry resolves aliases by message name. Distinct registered
    // messages can expose the same display name.
    let message_name = details
        .type_url
        .rsplit('.')
        .next()
        .unwrap_or(&details.type_url)
        .to_ascii_lowercase();
    let (identity, json) = match message_name.as_str() {
        "jsonindexdetails" => {
            let wrapper = JsonIndexDetails::decode(payload)?;
            let Some((target, target_plugin)) =
                wrapper.resolve_target(&SCALAR_INDEX_PLUGIN_REGISTRY)?
            else {
                return Ok(None);
            };
            let Some(configuration) = scalar_configuration(
                target,
                target_plugin,
                wrapper.effective_target_version(target),
                index_name,
            )?
            else {
                return Ok(None);
            };
            // A nested wrapper may itself need recovery before the outer
            // parser can establish a domain.
            let nested_needs_recovery =
                matches!(configuration.identity, ConfigurationIdentity::Json(..))
                    && configuration.json_domain.is_none();
            let coverage_blocked = configuration.coverage_blocked
                || !wrapper.target_allows_query(index_name, target, target_plugin);
            let json_domain = (!coverage_blocked && !nested_needs_recovery)
                .then(|| {
                    wrapper.recorded_domain(target, &SCALAR_INDEX_PLUGIN_REGISTRY, index_version)
                })
                .flatten();
            let mut details = wrapper.render_details(configuration.details);
            details["target_index_type"] = Value::from(target_plugin.name());
            if let Some(version) = wrapper.target_index_version {
                details["target_index_version"] = Value::from(version);
            }
            return Ok(Some(ScalarConfiguration {
                identity: ConfigurationIdentity::Json(
                    wrapper.target_index_version,
                    Box::new(configuration.identity),
                ),
                details,
                coverage_blocked,
                json_domain,
            }));
        }
        "zonemapindexdetails" => {
            let settings = ZoneMapIndexDetails::decode(payload)?;
            let mut json = serde_json::Map::new();
            for (key, value) in [
                ("rows_per_zone", settings.rows_per_zone.map(Value::from)),
                ("use_seeds", settings.use_seeds.map(Value::from)),
                ("has_null_bitmap", settings.has_null_bitmap.map(Value::from)),
            ] {
                if let Some(value) = value {
                    json.insert(key.to_string(), value);
                }
            }
            (
                ConfigurationIdentity::Scalar(message_name, settings.encode_to_vec()),
                Value::Object(json),
            )
        }
        name => {
            // Decode settings with known schemas. A display renderer can omit
            // settings, so opaque plugin payloads must also match byte for byte.
            let normalized = match name {
                "btreeindexdetails" => BTreeIndexDetails::decode(payload)?.encode_to_vec(),
                "invertedindexdetails" => InvertedIndexDetails::decode(payload)?.encode_to_vec(),
                _ => {
                    <()>::decode(payload)?;
                    payload.to_vec()
                }
            };
            (
                ConfigurationIdentity::Scalar(message_name, normalized),
                plugin.details_as_json(details)?,
            )
        }
    };
    Ok(Some(ScalarConfiguration {
        identity,
        details: json,
        coverage_blocked: false,
        json_domain: None,
    }))
}

async fn inspect_ivf<'a>(
    dataset: &Dataset,
    name: &str,
    metadata: impl Iterator<Item = (&'a IndexMetadata, &'a IndexMetadata)>,
    legacy_vector_coverage: &mut HashMap<Uuid, Option<RoaringBitmap>>,
    include_partition_bytes: bool,
) -> Result<HashMap<Uuid, IndexScanIvfStatistics>> {
    let mut layouts = HashMap::with_capacity(metadata.size_hint().0);
    for (stored, query) in metadata {
        if !index_is_usable(query) || is_definition_only_segment(stored) {
            continue;
        }
        let open_error =
            |error| Error::index(format!("Index '{name}', segment {}: {error}", stored.uuid));
        let is_vector = if stored.index_details.is_some() || stored.files.is_some() {
            segment_has_vector_details(stored)
        } else {
            legacy_segment_is_vector(dataset, stored)
                .await
                .map_err(open_error)?
        };
        if !is_vector {
            continue;
        }
        let field = stored.keyed_field().ok_or_else(|| {
            Error::index(format!(
                "Index '{name}', segment {}: expected a single keyed vector field",
                stored.uuid
            ))
        })?;
        let column = dataset.schema().field_path(field).map_err(open_error)?;
        let handle = dataset
            .open_vector_index_from_metadata(&column, query, &NoOpMetricsCollector)
            .await
            .map_err(open_error)?;
        // The legacy PQ reader derives fragment IDs from physical addresses.
        if !dataset.manifest().uses_stable_row_ids()
            && let Some(coverage) = legacy_vector_coverage.get_mut(&stored.uuid)
            && let Some(index) = handle.as_any().downcast_ref::<IVFIndex>()
            && index.index_type() == IndexType::IvfPq
        {
            match index.calculate_included_frags().await {
                Ok(included) => *coverage = Some(included),
                Err(error) => log::warn!(
                    "Could not verify coverage for index '{name}', segment {}: {error}",
                    stored.uuid
                ),
            }
        }
        let Some(partition_entry_counts) =
            handle.ivf_partition_entry_counts().map_err(open_error)?
        else {
            continue;
        };
        let indexed_vector_entries =
            partition_entry_counts
                .iter()
                .try_fold(0u64, |total, &count| {
                    total.checked_add(count).ok_or_else(|| {
                        Error::index(format!(
                            "Index '{name}', segment {}: stored vector entry count exceeds u64",
                            stored.uuid
                        ))
                    })
                })?;
        let partition_bytes = if include_partition_bytes {
            handle.ivf_partition_payload_bytes().map_err(|error| {
                Error::index(format!(
                    "snapshot {}, index '{name}', segment {}: {error}",
                    dataset.manifest.version, stored.uuid
                ))
            })?
        } else {
            None
        };
        layouts.insert(
            stored.uuid,
            IndexScanIvfStatistics {
                indexed_vector_entries,
                num_partitions: partition_entry_counts.len() as u64,
                partition_entry_counts,
                partition_bytes,
            },
        );
    }
    Ok(layouts)
}

async fn legacy_segment_is_vector(dataset: &Dataset, segment: &IndexMetadata) -> Result<bool> {
    if dataset
        .legacy_index_has_file(segment, &[INDEX_FILE_NAME])
        .await?
    {
        return Ok(true);
    }
    if !indexes_vector_column(dataset, segment) {
        return Ok(false);
    }
    // An unavailable vector file is ambiguous. Only a positive scalar marker
    // can rule out IVF on a vector column without attempting the query open.
    Ok(!dataset
        .legacy_index_has_file(
            segment,
            &[
                BTREE_LOOKUP_NAME,
                BITMAP_LOOKUP_NAME,
                ZONEMAP_INDEX_FILENAME,
                BLOOMFILTER_FILENAME,
                INVERT_LIST_FILE,
                METADATA_FILE,
                POSTINGS_FILENAME,
            ],
        )
        .await?)
}

fn indexes_vector_column(dataset: &Dataset, segment: &IndexMetadata) -> bool {
    segment
        .keyed_field()
        .and_then(|field_id| dataset.schema().field_by_id(field_id))
        .is_some_and(|field| infer_vector_element_type(&field.data_type()).is_ok())
}

#[derive(Clone, Copy)]
struct Rows {
    live: Option<u64>,
    deleted: Option<u64>,
}

type DataFileKey<'a> = (Option<u32>, &'a str);
type DataFiles<'a> = HashMap<DataFileKey<'a>, (&'a DataFile, Option<u64>)>;

struct SnapshotFacts<'a> {
    fragments: FragmentFacts<'a>,
    live_fragments: Cow<'a, RoaringBitmap>,
    overlaid: HashMap<u32, &'a Fragment>,
    rows: Rows,
    data_bytes: Option<u64>,
    resolved_sizes: Option<DataFiles<'a>>,
}

impl<'a> SnapshotFacts<'a> {
    async fn new(
        dataset: &'a Dataset,
        all_fragments: &'a [Fragment],
        resolve_sizes: bool,
    ) -> Result<Self> {
        let fragments = FragmentFacts::new(dataset, all_fragments)?;
        let current = dataset.load_fragment_bitmap().await?;
        let context = format!("snapshot {}", dataset.manifest().version);
        let rows = fragments.sum_rows(&current, &context)?;
        let mut files = fragments.data_files(&current, &context)?;
        if resolve_sizes {
            resolve_missing_sizes(dataset, &mut files, &context).await?;
        }
        let data_bytes = checked_sum(
            files.values().map(|(_, size)| *size),
            &context,
            "data bytes",
        )?;
        Ok(Self {
            fragments,
            live_fragments: current,
            overlaid: overlaid_fragments(all_fragments),
            rows,
            data_bytes,
            resolved_sizes: resolve_sizes.then_some(files),
        })
    }
}

async fn resolve_missing_sizes<'a>(
    dataset: &Dataset,
    files: &mut DataFiles<'a>,
    context: &str,
) -> Result<()> {
    type Requests = HashMap<usize, (Arc<Storage>, Vec<(usize, Path)>)>;
    let mut groups = Requests::new();
    let mut keys = Vec::new();
    for (&key, (file, size)) in files.iter() {
        if size.is_none() {
            let (store, path) =
                dataset
                    .resolve_data_file_location(file)
                    .await
                    .map_err(|error| {
                        Error::io(format!(
                            "{context}, data file '{}' at base {:?}: {error}",
                            key.1, key.0
                        ))
                    })?;
            let request_id = keys.len();
            keys.push(key);
            groups
                .entry(Arc::as_ptr(&store) as usize)
                .or_insert_with(|| (store, Vec::new()))
                .1
                .push((request_id, path));
        }
    }
    let requests = stream::iter(groups.into_values().map(|(store, files)| {
        let parallelism = store.io_parallelism().max(1);
        stream::iter(files)
            .map(move |(request_id, path)| {
                let store = store.clone();
                async move {
                    let size = store.size(&path).await.map_err(|error| {
                        Error::io(format!("{context}, data file '{path}': {error}"))
                    })?;
                    Ok::<_, Error>((request_id, size))
                }
            })
            .buffer_unordered(parallelism)
    }))
    .flatten_unordered(None);
    futures::pin_mut!(requests);
    while let Some((request_id, size)) = requests.try_next().await? {
        if let Some((_, recorded)) = files.get_mut(&keys[request_id]) {
            *recorded = Some(size);
        }
    }
    Ok(())
}

struct FragmentFact<'a> {
    rows: Rows,
    fragment: &'a Fragment,
}

struct FragmentFacts<'a> {
    by_id: HashMap<u32, FragmentFact<'a>>,
}

impl<'a> FragmentFacts<'a> {
    fn new(dataset: &Dataset, fragments: &'a [Fragment]) -> Result<Self> {
        let manifest = dataset.manifest();
        let trust_rows = manifest.writer_version.is_some();
        let mut by_id = HashMap::with_capacity(fragments.len());
        for fragment in fragments {
            let version = manifest.version;
            let id = fragment.id;
            let fragment_id = u32::try_from(id).map_err(|_| {
                Error::index(format!("snapshot {version}: fragment ID {id} exceeds u32"))
            })?;
            let deleted = fragment
                .deletion_file
                .as_ref()
                .map_or(Some(0), |file| file.num_deleted_rows)
                .map(|rows| rows as u64);
            let physical = fragment
                .physical_rows
                .filter(|_| trust_rows)
                .map(|rows| rows as u64);
            let live = physical
                .zip(deleted)
                .map(|(physical, deleted)| {
                    physical.checked_sub(deleted).ok_or_else(|| {
                        Error::index(format!(
                            "snapshot {version}, fragment {id}: deleted rows ({deleted}) exceed physical rows ({physical})"
                        ))
                    })
                })
                .transpose()?;
            by_id.insert(
                fragment_id,
                FragmentFact {
                    rows: Rows { live, deleted },
                    fragment,
                },
            );
        }
        Ok(Self { by_id })
    }

    fn sum_rows(&self, ids: &RoaringBitmap, context: &str) -> Result<Rows> {
        Ok(Rows {
            live: self.sum_live(ids, context)?,
            deleted: checked_sum(
                ids.iter().map(|id| self.by_id[&id].rows.deleted),
                context,
                "deleted rows",
            )?,
        })
    }

    fn sum_live(&self, ids: &RoaringBitmap, context: &str) -> Result<Option<u64>> {
        checked_sum(
            ids.iter().map(|id| self.by_id[&id].rows.live),
            context,
            "live rows",
        )
    }

    fn data_files(&self, ids: &RoaringBitmap, context: &str) -> Result<DataFiles<'a>> {
        let mut files = HashMap::new();
        for file in ids
            .iter()
            .flat_map(|id| self.by_id[&id].fragment.referenced_lance_files())
        {
            let size = file.file_size_bytes.get().map(u64::from);
            let existing = files
                .entry((file.base_id, file.path.as_str()))
                .or_insert((file, size));
            if let (Some(previous), Some(size)) = (existing.1, size)
                && previous != size
            {
                return Err(Error::index(format!(
                    "{context}: inconsistent recorded sizes ({previous} and {size}) for file '{}' at base {:?}",
                    file.path, file.base_id
                )));
            }
            existing.1 = existing.1.or(size);
        }
        Ok(files)
    }

    fn sum_bytes(
        &self,
        ids: &RoaringBitmap,
        resolved_sizes: Option<&DataFiles<'_>>,
        context: &str,
    ) -> Result<Option<u64>> {
        let files = self.data_files(ids, context)?;
        checked_sum(
            files.into_iter().map(|(key, (_, size))| {
                size.or_else(|| {
                    resolved_sizes.and_then(|sizes| sizes.get(&key).and_then(|(_, size)| *size))
                })
            }),
            context,
            "data bytes",
        )
    }
}

fn checked_sum(
    values: impl IntoIterator<Item = Option<u64>>,
    context: impl Display,
    units: &str,
) -> Result<Option<u64>> {
    let mut total = 0u64;
    let mut complete = true;
    for value in values {
        if let Some(value) = value {
            total = total.checked_add(value).ok_or_else(|| {
                Error::index(format!(
                    "{context}: overflow summing {units} ({total} + {value})"
                ))
            })?;
        } else {
            complete = false;
        }
    }
    Ok(complete.then_some(total))
}
