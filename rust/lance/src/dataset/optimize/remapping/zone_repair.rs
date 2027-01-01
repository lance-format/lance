// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Physical repair and SSOT inspection of fragment-scoped ZoneMap and BloomFilter summaries.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use arrow_schema::DataType;
use datafusion::physical_plan::SendableRecordBatchStream;
use lance_core::cache::LanceCache;
use lance_core::datatypes::Schema;
use lance_core::utils::bloomfilter::sbbf::Sbbf;
use lance_index::frag_reuse::{
    CompactFragReuseIndex, FRAG_REUSE_INDEX_NAME, FragReuseIndexDetails,
};
use lance_index::optimize::OptimizeOptions;
use lance_index::pbold::ZoneMapIndexDetails;
use lance_index::scalar::bloomfilter::{
    BloomFilterIndex, BloomFilterScanSummary, merge_bloomfilter_indices,
    merge_bloomfilter_indices_with_new_data, read_bloomfilter_file_info,
    read_bloomfilter_scan_summary,
};
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::zonemap::{
    ReusedZones, ZONEMAP_INDEX_FILENAME, ZoneMapIndex, ZoneMapIndexVersion, ZoneMapSegmentBase,
    build_zonemap_segment, merge_zonemap_indices_with_filters,
};
use lance_index::scalar::{
    BuiltinIndexType, CreatedIndex, IndexStore, ScalarIndex, ScalarIndexParams, TrainingCriteria,
    TrainingOrdering,
};
use lance_index::{Index, IndexType};
use lance_table::format::overlay::staleness::remove_overlay_stale_frags;
use lance_table::format::{IndexDetailsType, IndexMetadata};
use lance_table::system_index::frag_reuse::ledger::FragReuseLedger;
use prost::Message as _;
use roaring::RoaringBitmap;
use uuid::Uuid;

use crate::dataset::CommitBuilder;
use crate::dataset::index::LanceIndexStoreExt;
use crate::dataset::transaction::{Operation, TransactionBuilder};
use crate::index::DatasetIndexExt;
use crate::index::frag_reuse::{CompositionPlanner, TaggedHistory, decode_frag_reuse_ledger};
use crate::index::loading::load_all_indices_by_name;
use crate::index::optimize::OptimizeIndexTask;
use crate::index::scalar::merge::{
    MAX_SUMMARY_REMAP_TRANSLATED_ROWS, SummaryRemapEligibility, SummaryRemapOutcome,
    inspect_v0_summary_remap_eligibility, try_summary_remap_segment_verified,
    v0_summary_remap_preconditions_met,
};
use crate::index::scalar::{
    SCALAR_INDEX_PLUGIN_REGISTRY, TrainingRows, TrainingScanOptions, scan_training_data,
};
use crate::index::segment::index_is_usable;
use crate::{Dataset, Error, Result};

use super::{V0BitmapRemap, effective_provenance, project_v0_bitmap_remap, rewind_legacy_bitmap};

// Keep one pass small enough for an index worker. A fragment is indivisible.
pub(super) const MAX_TRAINING_ROWS: u64 = 2_000_000;
pub const MAX_SOURCE_INDEX_BYTES: u64 = 256 * 1024 * 1024;
const MAX_SOURCE_WORKING_BYTES: u64 = 1024 * 1024 * 1024;
pub const MAX_NEW_SUMMARY_BYTES: u64 = 128 * 1024 * 1024;
const MAX_TRAINING_INPUT_BYTES: u64 = 256 * 1024 * 1024;
const COARSE_ZONEMAP_MIN_ROWS_PER_ZONE: u64 = 1_000_000;

/// Conservative byte-cost model for Enterprise worker bin-packing of zoned scalar indexes.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZonedIndexCost {
    pub rows_per_zone: u64,
    /// Conservative observed-max bytes per zone for worker bin-packing
    /// (`(37 + 2 * key_bytes).max(observed)` for ZoneMap;
    /// `(29 + training_width).max(observed)` for BloomFilter).
    pub bytes_per_zone: u64,
    /// Estimated bytes needed for optional null membership per physical row
    /// (`4` if nullable, `0` otherwise).
    pub null_bytes_per_row: u64,
    /// Fixed width of the decoded key.
    pub key_bytes: u64,
}

impl ZonedIndexCost {
    /// Conservative worker sizing input charge (`key_bytes + 9` per row).
    #[doc(hidden)]
    pub fn input_bytes(self, physical_rows: u64) -> u64 {
        physical_rows.saturating_mul(self.key_bytes.saturating_add(9))
    }

    /// Per-fragment rounded summary bytes
    /// (`div_ceil(rows_per_zone) * bytes_per_zone + rows * null_bytes_per_row`).
    #[doc(hidden)]
    pub fn fragment_bytes(self, physical_rows: u64) -> u64 {
        let zones = physical_rows.div_ceil(self.rows_per_zone.max(1));
        zones
            .saturating_mul(self.bytes_per_zone)
            .saturating_add(physical_rows.saturating_mul(self.null_bytes_per_row))
    }
}

/// Verified sizing model and exact persisted parameters across all segments of a zoned index.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct ZonedIndexInspection {
    pub index_type: IndexType,
    pub cost: ZonedIndexCost,
    /// Exact persisted build parameters verified identical across all segments of `name`
    /// (BloomFilter `(number_of_items, probability)` or ZoneMap `(rows_per_zone,
    /// store_null_bitmap, use_seeds)`), so callers can verify exact parameter identity even
    /// when distinct probabilities yield the same SBBF byte width.
    pub params: ScalarIndexParams,
}

/// Scheduling and health evidence for fragment-aware zoned index repair.
#[doc(hidden)]
#[derive(Debug, Clone, Default)]
pub struct ZonedRepairStatus {
    direct: RoaringBitmap,
    destinations: RoaringBitmap,
    legacy: BTreeSet<Uuid>,
    legacy_ready: bool,
    target: Option<(String, IndexType)>,
}

impl ZonedRepairStatus {
    #[doc(hidden)]
    pub fn has_work(&self) -> bool {
        !self.destinations.is_empty() || self.legacy_ready
    }

    #[doc(hidden)]
    pub fn continued_after(&self, before: &Self) -> bool {
        self.has_work()
            && (!before.destinations.is_disjoint(&self.direct)
                || before.legacy.iter().any(|uuid| !self.legacy.contains(uuid)))
    }

    #[doc(hidden)]
    pub fn covers_directly(&self, fragments: usize) -> bool {
        self.direct.len() == fragments as u64 && self.legacy.is_empty()
    }

    /// Schema path and type of a named index with an admissible repair.
    #[doc(hidden)]
    pub fn target(&self) -> Option<(&str, IndexType)> {
        self.target
            .as_ref()
            .map(|(path, kind)| (path.as_str(), *kind))
    }

    #[cfg(test)]
    pub(super) fn is_legacy_ready(&self) -> bool {
        self.legacy_ready
    }

    #[cfg(test)]
    pub(super) fn destinations(&self) -> &RoaringBitmap {
        &self.destinations
    }
}

fn zoned_type(segment: &IndexMetadata) -> Option<IndexType> {
    if !index_is_usable(segment) {
        return None;
    }
    match segment
        .index_details
        .as_ref()
        .and_then(|details| IndexDetailsType::from_url(&details.type_url))
    {
        Some(IndexDetailsType::ZoneMap) => Some(IndexType::ZoneMap),
        Some(IndexDetailsType::BloomFilter) => Some(IndexType::BloomFilter),
        _ => None,
    }
}

pub fn supports_repair(segment: &IndexMetadata) -> bool {
    segment.covering_fields.is_empty()
        && segment.fields.len() == 1
        && segment.local_fragment_aliases.is_empty()
        && segment.fragment_bitmap.is_some()
        && zoned_type(segment).is_some()
}

fn fixed_width(data_type: &DataType) -> Option<u64> {
    match data_type {
        DataType::Boolean | DataType::Null => Some(1),
        DataType::FixedSizeBinary(width) => u64::try_from(*width).ok(),
        data_type => data_type.primitive_width().map(|width| width as u64),
    }
}

fn zonemap_source_fits(encoded_bytes: u64, num_zones: u64, schema: &Schema) -> bool {
    // Use the file's actual field types, including both endpoints. Reserve for
    // decoded arrays, owned endpoint copies, and writer intermediates.
    let decoded_bytes_per_zone = schema.fields.iter().try_fold(0u64, |total, field| {
        Some(total.saturating_add(fixed_width(&field.data_type())?.saturating_add(1)))
    });
    decoded_bytes_per_zone
        .is_some_and(|decoded| source_working_fits(encoded_bytes, num_zones, decoded))
}

fn source_working_fits(encoded_bytes: u64, zones: u64, decoded_bytes_per_zone: u64) -> bool {
    // Allow for decoded buffers, their copies, and per-zone bookkeeping.
    // Count the encoded data and sidecars twice.
    let working = decoded_bytes_per_zone.saturating_mul(4).saturating_add(512);
    encoded_bytes
        .saturating_mul(2)
        .saturating_add(zones.saturating_mul(working))
        <= MAX_SOURCE_WORKING_BYTES
}

pub struct BloomFilterGeometry {
    pub rows_per_zone: u64,
    pub probability: f64,
    pub source_bytes: u64,
    pub training_bytes: u64,
}

impl BloomFilterGeometry {
    /// Conservative summary cost per destination fragment using the upper-bound
    /// persisted filter block width (`source_bytes >= training_bytes`).
    pub fn source_summary_cost(&self, nullable: bool) -> ZonedIndexCost {
        ZonedIndexCost {
            rows_per_zone: self.rows_per_zone,
            bytes_per_zone: 29u64.saturating_add(self.source_bytes),
            null_bytes_per_row: if nullable { 4 } else { 0 },
            key_bytes: 0,
        }
    }
}

/// Total estimated summary bytes across `fragments` using `ZonedIndexCost::fragment_bytes`.
/// Returns `None` if any fragment lacks `physical_rows` or the sum overflows `u64`.
pub fn total_summary_bytes(
    dataset: &Dataset,
    fragments: &RoaringBitmap,
    cost: ZonedIndexCost,
) -> Option<u64> {
    fragments.iter().try_fold(0u64, |total, frag_id| {
        let rows = dataset
            .get_fragment(frag_id as usize)
            .and_then(|fragment| fragment.metadata().physical_rows)
            .map(|rows| rows as u64)?;
        total.checked_add(cost.fragment_bytes(rows))
    })
}

pub fn bloom_filter_geometry(summary: &BloomFilterScanSummary) -> Option<BloomFilterGeometry> {
    let rows_per_zone = summary.expected_items_per_block.filter(|rows| *rows > 0)?;
    let probability = summary.target_false_positive_probability?;
    let (source_bytes, training_bytes) = bloom_filter_widths(rows_per_zone, probability)?;
    Some(BloomFilterGeometry {
        rows_per_zone,
        probability,
        source_bytes,
        training_bytes,
    })
}

fn bloom_filter_widths(rows_per_zone: u64, probability: f64) -> Option<(u64, u64)> {
    if rows_per_zone == 0 || !(0.0 < probability && probability < 1.0) {
        return None;
    }
    let training = Sbbf::estimated_size_bytes(rows_per_zone, probability).ok()? as u64;
    // Before the corrected SBBF formula (#4734), writers used the
    // independent-hash estimate. Updates can mix the two widths in one file,
    // because they retain old blocks and train new blocks with the same
    // parameters. The persisted settings bound both without reading payloads.
    let legacy_bits = -8.0 * rows_per_zone as f64 / (1.0 - probability.powf(0.125)).ln();
    let legacy = ((legacy_bits as u64) / 8)
        .clamp(32, 128 * 1024 * 1024)
        .next_power_of_two();
    Some((legacy.max(training), training))
}

fn bloom_filter_source_fits(summary: &BloomFilterScanSummary, encoded_bytes: u64) -> bool {
    // The loader opens a lazy handle. Retaining its summary can
    // materialize the blocks if the streaming merge cannot run.
    summary.num_blocks == 0
        || bloom_filter_geometry(summary).is_some_and(|geometry| {
            source_working_fits(
                encoded_bytes,
                summary.num_blocks,
                29 + geometry.source_bytes,
            )
        })
}

fn zonemap_bytes_per_zone(key_bytes: u64, total_size_bytes: Option<u64>, zones: u64) -> u64 {
    let observed = total_size_bytes.unwrap_or(0).div_ceil(zones.max(1));
    // Three address fields, three counters, and endpoint validity.
    (37 + 2 * key_bytes).max(observed)
}

/// Derive the null bitmap policy recorded by the manifest for a ZoneMap segment.
fn zonemap_null_bitmap_policy(
    has_null_bitmap: Option<bool>,
    index_version: i32,
    rows_per_zone: u64,
) -> Option<bool> {
    const V0: i32 = ZoneMapIndexVersion::V0 as i32;
    const V1: i32 = ZoneMapIndexVersion::V1 as i32;
    match (has_null_bitmap, index_version) {
        (None | Some(true), _) => Some(true),
        (Some(false), V0) if rows_per_zone >= COARSE_ZONEMAP_MIN_ROWS_PER_ZONE => None,
        (Some(false), V0) => Some(true),
        (Some(false), V1) => Some(false),
        (Some(false), _) => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum ZonedSegmentParams {
    ZoneMap {
        rows_per_zone: u64,
        store_null_bitmap: bool,
        use_seeds: bool,
    },
    BloomFilter {
        number_of_items: u64,
        probability: f64,
    },
}

impl ZonedSegmentParams {
    fn to_scalar_index_params(self) -> ScalarIndexParams {
        match self {
            Self::ZoneMap {
                rows_per_zone,
                store_null_bitmap,
                use_seeds,
            } => ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap).with_params(
                &serde_json::json!({
                    "rows_per_zone": rows_per_zone,
                    "use_seeds": use_seeds,
                    "store_null_bitmap": store_null_bitmap,
                }),
            ),
            Self::BloomFilter {
                number_of_items,
                probability,
            } => ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter).with_params(
                &serde_json::json!({
                    "number_of_items": number_of_items,
                    "probability": probability,
                }),
            ),
        }
    }
}

fn zonemap_manifest_params(segment: &IndexMetadata) -> Option<ZonedSegmentParams> {
    let details = segment.index_details.as_deref()?;
    if IndexDetailsType::from_url(&details.type_url) != Some(IndexDetailsType::ZoneMap) {
        return None;
    }
    let decoded = ZoneMapIndexDetails::decode(details.value.as_slice()).ok()?;
    let rows_per_zone = decoded.rows_per_zone.filter(|rows| *rows > 0)?;
    let store_null_bitmap = zonemap_null_bitmap_policy(
        decoded.has_null_bitmap,
        segment.index_version,
        rows_per_zone,
    )?;
    Some(ZonedSegmentParams::ZoneMap {
        rows_per_zone,
        store_null_bitmap,
        // Absent predates seeds, which Lance reads as off.
        use_seeds: decoded.use_seeds.unwrap_or(false),
    })
}

#[derive(Debug, Clone, Copy)]
struct NativeTrainingSpec {
    rows_per_zone: u64,
    bytes_per_zone: u64,
    nullable: bool,
    key_bytes: u64,
}

impl NativeTrainingSpec {
    fn for_zonemap(
        rows_per_zone: u64,
        total_size_bytes: Option<u64>,
        zones: u64,
        nullable: bool,
        key_bytes: u64,
    ) -> Option<Self> {
        (rows_per_zone > 0).then(|| Self {
            rows_per_zone,
            bytes_per_zone: zonemap_bytes_per_zone(key_bytes, total_size_bytes, zones),
            nullable,
            key_bytes,
        })
    }

    fn for_bloom_filter(geometry: &BloomFilterGeometry, nullable: bool, key_bytes: u64) -> Self {
        Self {
            rows_per_zone: geometry.rows_per_zone,
            bytes_per_zone: 29 + geometry.training_bytes,
            nullable,
            key_bytes,
        }
    }

    fn into_budget(self, max_rows: u64) -> TrainingBudget {
        TrainingBudget::for_width(
            self.rows_per_zone,
            self.bytes_per_zone,
            self.nullable,
            self.key_bytes,
            max_rows,
        )
    }
}

#[derive(Debug, Clone, Copy)]
struct ZonedSegmentSpec {
    params: Option<ZonedSegmentParams>,
    training: NativeTrainingSpec,
    sizing_bytes_per_zone: u64,
    zones: u64,
    source_fits: bool,
}

async fn inspect_segment_spec(
    dataset: &Dataset,
    metadata: &IndexMetadata,
    index_type: IndexType,
) -> Result<Option<ZonedSegmentSpec>> {
    let Some(encoded_bytes) = metadata.total_size_bytes() else {
        return Ok(None);
    };
    let Some(field) = metadata
        .keyed_field()
        .and_then(|id| dataset.schema().field_by_id(id))
    else {
        return Ok(None);
    };
    let Some(key_bytes) = fixed_width(&field.data_type()) else {
        return Ok(None);
    };
    let store = LanceIndexStore::from_dataset_for_existing(dataset, metadata).await?;
    match index_type {
        IndexType::ZoneMap => {
            let (file_rows_per_zone, file_null_policy) =
                ZoneMapIndex::load_merge_parameters(&store).await?;
            let file = store.open_index_file(ZONEMAP_INDEX_FILENAME).await?;
            let zones = file.num_rows() as u64;
            let Some(training) = NativeTrainingSpec::for_zonemap(
                file_rows_per_zone,
                Some(encoded_bytes),
                zones,
                field.nullable,
                key_bytes,
            ) else {
                return Ok(None);
            };
            let params = zonemap_manifest_params(metadata).filter(|params| {
                matches!(
                    *params,
                    ZonedSegmentParams::ZoneMap {
                        rows_per_zone,
                        store_null_bitmap,
                        ..
                    } if rows_per_zone == file_rows_per_zone
                        && store_null_bitmap == file_null_policy
                )
            });
            let source_fits = encoded_bytes <= MAX_SOURCE_INDEX_BYTES
                && zonemap_source_fits(encoded_bytes, zones, file.schema());
            Ok(Some(ZonedSegmentSpec {
                params,
                training,
                sizing_bytes_per_zone: training.bytes_per_zone,
                zones,
                source_fits,
            }))
        }
        IndexType::BloomFilter => {
            let summary = read_bloomfilter_scan_summary(&store).await?;
            let Some(geometry) = bloom_filter_geometry(&summary) else {
                return Ok(None);
            };
            let zones = summary.num_blocks;
            let training =
                NativeTrainingSpec::for_bloom_filter(&geometry, field.nullable, key_bytes);
            let source_fits = encoded_bytes <= MAX_SOURCE_INDEX_BYTES
                && bloom_filter_source_fits(&summary, encoded_bytes);
            let observed = encoded_bytes.div_ceil(zones.max(1));
            Ok(Some(ZonedSegmentSpec {
                params: Some(ZonedSegmentParams::BloomFilter {
                    number_of_items: geometry.rows_per_zone,
                    probability: geometry.probability,
                }),
                training,
                sizing_bytes_per_zone: training.bytes_per_zone.max(observed),
                zones,
                source_fits,
            }))
        }
        _ => Ok(None),
    }
}

struct CompatibleZonedSummary {
    index_type: IndexType,
    params: ZonedSegmentParams,
    cost: ZonedIndexCost,
    reference_budget: TrainingBudget,
    specs: HashMap<Uuid, ZonedSegmentSpec>,
}

async fn inspect_compatible_segments(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    require_source_fits: bool,
    require_nonempty_zones: bool,
) -> Result<Option<CompatibleZonedSummary>> {
    let Some(reference) = segments.first() else {
        return Ok(None);
    };
    let Some(index_type) = zoned_type(reference) else {
        return Ok(None);
    };
    if segments.iter().any(|segment| {
        zoned_type(segment) != Some(index_type)
            || segment.fields != reference.fields
            || segment.fields.len() != 1
            || !segment.covering_fields.is_empty()
    }) {
        return Ok(None);
    }

    let mut shared_params = None::<ZonedSegmentParams>;
    let mut last_training = None::<NativeTrainingSpec>;
    let mut max_sizing_bytes_per_zone = 0u64;
    let mut nullable = false;
    let mut specs = HashMap::with_capacity(segments.len());

    for segment in segments {
        let Some(spec) = Box::pin(inspect_segment_spec(dataset, segment, index_type)).await? else {
            return Ok(None);
        };
        if (require_source_fits && !spec.source_fits) || (require_nonempty_zones && spec.zones == 0)
        {
            return Ok(None);
        }
        let Some(params) = spec.params else {
            return Ok(None);
        };
        if *shared_params.get_or_insert(params) != params {
            return Ok(None);
        }
        max_sizing_bytes_per_zone = max_sizing_bytes_per_zone.max(spec.sizing_bytes_per_zone);
        nullable |= spec.training.nullable;
        last_training = Some(spec.training);
        specs.insert(segment.uuid, spec);
    }

    let (Some(params), Some(reference_training)) = (shared_params, last_training) else {
        return Ok(None);
    };
    let cost = ZonedIndexCost {
        rows_per_zone: reference_training.rows_per_zone,
        bytes_per_zone: max_sizing_bytes_per_zone,
        null_bytes_per_row: if nullable { 4 } else { 0 },
        key_bytes: reference_training.key_bytes,
    };
    let reference_budget = reference_training.into_budget(MAX_TRAINING_ROWS);
    Ok(Some(CompatibleZonedSummary {
        index_type,
        params,
        cost,
        reference_budget,
        specs,
    }))
}

/// Inspect a named ZoneMap or BloomFilter index across all its segments,
/// verifying exact persisted parameter identity and returning its worker
/// sizing cost model and build parameters.
#[doc(hidden)]
pub async fn inspect_zoned_index(
    dataset: &Dataset,
    name: &str,
) -> Result<Option<ZonedIndexInspection>> {
    let metadata = dataset
        .table_state
        .read_index_metadata(&dataset.manifest)
        .await?;
    let segments: Vec<_> = metadata
        .iter()
        .filter(|segment| segment.name == name)
        .collect();
    let Some(summary) = inspect_compatible_segments(dataset, &segments, false, true).await? else {
        return Ok(None);
    };
    Ok(Some(ZonedIndexInspection {
        index_type: summary.index_type,
        cost: summary.cost,
        params: summary.params.to_scalar_index_params(),
    }))
}

type RepairTransition = (Option<u64>, RoaringBitmap, RoaringBitmap);

fn legacy_transitions(details: &FragReuseIndexDetails) -> Vec<RepairTransition> {
    details
        .versions
        .iter()
        .flat_map(|version| {
            version.groups.iter().map(move |group| {
                (
                    Some(version.dataset_version),
                    group
                        .old_frags
                        .iter()
                        .map(|fragment| fragment.id as u32)
                        .collect(),
                    group
                        .new_frags
                        .iter()
                        .map(|fragment| fragment.id as u32)
                        .collect(),
                )
            })
        })
        .collect()
}

fn repair_transitions(ledger: &FragReuseLedger) -> Vec<RepairTransition> {
    ledger
        .transitions()
        .iter()
        .map(|transition| {
            let sources = transition
                .sources()
                .iter()
                .map(|frag| frag.id as u32)
                .collect::<RoaringBitmap>();
            let destinations = transition
                .destinations()
                .iter()
                .map(|frag| frag.id as u32)
                .collect::<RoaringBitmap>();
            (transition.legacy_dataset_version(), sources, destinations)
        })
        .collect()
}

fn collect_empty_fragments(
    dataset: &Dataset,
    ledger: Option<&FragReuseLedger>,
    loaded_v0: Option<&FragReuseIndexDetails>,
) -> Option<RoaringBitmap> {
    if !dataset.manifest.uses_stable_row_ids() {
        return None;
    }
    let mut empty: RoaringBitmap = dataset
        .manifest
        .fragments
        .iter()
        .filter(|fragment| fragment.num_rows() == Some(0))
        .map(|fragment| fragment.id as u32)
        .collect();
    if let Some(ledger) = ledger {
        empty.extend(
            ledger
                .transitions()
                .iter()
                .flat_map(|transition| transition.sources())
                .filter(|source| source.physical_rows <= source.num_deleted_rows)
                .map(|source| source.id as u32),
        );
    } else if let Some(details) = loaded_v0 {
        empty.extend(
            details
                .versions
                .iter()
                .flat_map(|version| &version.groups)
                .flat_map(|group| &group.old_frags)
                .filter(|old| old.physical_rows <= old.num_deleted_rows)
                .map(|old| old.id as u32),
        );
    }
    Some(empty)
}

struct VerifiedZoneFragments {
    raw_stored: RoaringBitmap,
    with_empty: RoaringBitmap,
    read_failed: bool,
}

async fn verified_physical_fragments(
    dataset: &Dataset,
    index: &IndexMetadata,
    empty_frags: Option<&RoaringBitmap>,
) -> Option<VerifiedZoneFragments> {
    let empty_frags = empty_frags?;
    if !index.zone_coverage_requires_verification() {
        return None;
    }
    match dataset.cached_zone_stored_fragment_bitmap(index).await {
        Ok(raw_stored) => {
            let with_empty = &raw_stored | empty_frags;
            Some(VerifiedZoneFragments {
                raw_stored,
                with_empty,
                read_failed: false,
            })
        }
        Err(error) => {
            log::warn!(
                "Could not verify coverage of index '{}' ({}): {error}",
                index.name,
                index.uuid,
            );
            Some(VerifiedZoneFragments {
                raw_stored: RoaringBitmap::new(),
                with_empty: RoaringBitmap::new(),
                read_failed: true,
            })
        }
    }
}

/// A v0 segment can use bounded fragment-scoped repair only when every live
/// fragment missing from the physical index file is a rewrite destination of
/// the segment's pending FRI history. Otherwise `remap_index_v0_with_snapshot`
/// falls back to rebuilding the segment's full coverage without `TrainingBudget`.
fn v0_fragment_scoped_repair_eligible(
    live_coverage: &RoaringBitmap,
    physical: &RoaringBitmap,
    destinations: &RoaringBitmap,
) -> bool {
    (live_coverage - physical).is_subset(destinations)
}

/// Whole-index execution disposition for a single segment visited by
/// `remapping::remap_column_index`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SegmentRepairDisposition {
    /// No rewrite touches this segment.
    Unchanged,
    /// Native zoned repair intercepts this segment and safely defers it in
    /// place without triggering an unbounded rebuild.
    SafeDefer,
    /// Native zoned repair replaces this segment within `TrainingBudget`.
    BoundedRepair,
    /// `remap_column_index` would fall back to an unbounded full rebuild or
    /// abort with an error on this segment, disqualifying bounded admission
    /// for the entire named index.
    FullRebuildOrAbort,
}

fn repair_lineage(
    groups: &[RepairTransition],
    dataset_version: u64,
    rewound_physical: &RoaringBitmap,
    verified_physical: Option<&RoaringBitmap>,
) -> (RoaringBitmap, RoaringBitmap, RoaringBitmap) {
    let physical = match verified_physical {
        Some(verified) => rewound_physical & verified,
        None => rewound_physical.clone(),
    };
    let mut covered = physical.clone();
    let mut tagged = RoaringBitmap::new();
    let mut legacy = RoaringBitmap::new();
    for (stamp, sources, destinations) in groups {
        if sources.is_disjoint(&covered) {
            continue;
        }
        let owes_legacy =
            stamp.is_some_and(|stamp| dataset_version <= stamp && !sources.is_disjoint(&physical));
        let carries_legacy = !sources.is_disjoint(&legacy);
        let carries_tagged = !sources.is_disjoint(&tagged);
        covered -= sources;
        covered |= destinations;
        tagged -= sources;
        legacy -= sources;
        if owes_legacy || carries_legacy {
            legacy |= destinations;
        }
        if stamp.is_none() || carries_tagged {
            tagged |= destinations;
        }
    }
    (physical, tagged, legacy)
}

struct InspectedRepairSegment<'a> {
    metadata: &'a IndexMetadata,
    verified: Option<VerifiedZoneFragments>,
    rewound_physical: RoaringBitmap,
}

async fn plan_v0_exact_summary_remap_disposition(
    dataset: &Dataset,
    source: &IndexMetadata,
    live_coverage: &RoaringBitmap,
    destinations: &RoaringBitmap,
    v0_frag_reuse_index: &mut Option<Option<Arc<CompactFragReuseIndex>>>,
) -> SegmentRepairDisposition {
    if !v0_summary_remap_preconditions_met(dataset, source, live_coverage) {
        return SegmentRepairDisposition::SafeDefer;
    }
    dataset
        .index_cache
        .without_admission(async {
            if v0_frag_reuse_index.is_none() {
                match dataset.frag_reuse_index().await {
                    Ok(fri) => *v0_frag_reuse_index = Some(fri),
                    Err(error) => {
                        log::warn!(
                            "Could not load fragment reuse index for zoned repair admission of '{}' ({}): {}",
                            source.name,
                            source.uuid,
                            error
                        );
                        return SegmentRepairDisposition::FullRebuildOrAbort;
                    }
                }
            }
            let Some(fri) = v0_frag_reuse_index.as_ref().and_then(Option::as_ref) else {
                return SegmentRepairDisposition::SafeDefer;
            };
            match Box::pin(inspect_v0_summary_remap_eligibility(
                dataset,
                source,
                live_coverage,
                fri.as_ref(),
                destinations,
                MAX_SUMMARY_REMAP_TRANSLATED_ROWS,
                MAX_NEW_SUMMARY_BYTES,
            ))
            .await
            {
                Ok(SummaryRemapEligibility::Eligible) => SegmentRepairDisposition::BoundedRepair,
                Ok(SummaryRemapEligibility::StaleClaim) => {
                    SegmentRepairDisposition::FullRebuildOrAbort
                }
                Ok(SummaryRemapEligibility::FallbackToFragmentRepair) => {
                    SegmentRepairDisposition::SafeDefer
                }
                Err(error) => {
                    log::warn!(
                        "Could not verify exact v0 summary remap admission for index '{}' ({}): {}",
                        source.name,
                        source.uuid,
                        error
                    );
                    SegmentRepairDisposition::FullRebuildOrAbort
                }
            }
        })
        .await
}

async fn plan_v0_segment_disposition(
    dataset: &Dataset,
    segment: &InspectedRepairSegment<'_>,
    index_type: IndexType,
    groups: &[RepairTransition],
    live: &RoaringBitmap,
    v0_frag_reuse_index: &mut Option<Option<Arc<CompactFragReuseIndex>>>,
) -> SegmentRepairDisposition {
    let source = segment.metadata;
    let stored = source.fragment_bitmap.as_ref().expect("verified bitmap");
    let (bitmap_after_remap, destinations) = match project_v0_bitmap_remap(
        source.dataset_version,
        stored,
        groups
            .iter()
            .map(|(stamp, sources, dests)| (*stamp, sources.iter(), dests.iter(), ())),
    ) {
        V0BitmapRemap::Unchanged => return SegmentRepairDisposition::Unchanged,
        V0BitmapRemap::SplitRewriteGroup(()) => {
            return SegmentRepairDisposition::FullRebuildOrAbort;
        }
        V0BitmapRemap::Remap {
            bitmap_after_remap,
            destinations,
        } => (bitmap_after_remap, destinations),
    };
    // Matches `open_raw`: missing or oversized size metadata returns Ok(None)
    // before any file read, so `repair_v0_segment` returns Ok(true) and defers
    // cleanly without falling back to an unbounded rebuild.
    if !source
        .total_size_bytes()
        .is_some_and(|bytes| bytes <= MAX_SOURCE_INDEX_BYTES)
    {
        return SegmentRepairDisposition::SafeDefer;
    }
    if segment.verified.as_ref().is_some_and(|v| v.read_failed) {
        return SegmentRepairDisposition::FullRebuildOrAbort;
    }
    let live_coverage = &bitmap_after_remap & live;
    let physical = match segment.verified.as_ref() {
        Some(verified) => &verified.raw_stored,
        None => &segment.rewound_physical,
    };
    let spec = match Box::pin(inspect_segment_spec(dataset, source, index_type)).await {
        Ok(Some(spec)) => spec,
        Ok(None) => {
            if index_type == IndexType::BloomFilter {
                if !v0_fragment_scoped_repair_eligible(&live_coverage, physical, &destinations) {
                    return SegmentRepairDisposition::FullRebuildOrAbort;
                }
                return plan_v0_exact_summary_remap_disposition(
                    dataset,
                    source,
                    &live_coverage,
                    &destinations,
                    v0_frag_reuse_index,
                )
                .await;
            }
            return SegmentRepairDisposition::SafeDefer;
        }
        Err(error) => {
            log::warn!(
                "Could not verify zoned repair admission for index '{}' ({}): {}",
                source.name,
                source.uuid,
                error
            );
            return SegmentRepairDisposition::FullRebuildOrAbort;
        }
    };
    if !spec.source_fits {
        return SegmentRepairDisposition::SafeDefer;
    }
    if !v0_fragment_scoped_repair_eligible(&live_coverage, physical, &destinations) {
        return SegmentRepairDisposition::FullRebuildOrAbort;
    }
    let mut kept = &live_coverage & physical;
    remove_overlay_stale_frags(
        &mut kept,
        &dataset.manifest.fragments,
        source,
        dataset.schema(),
    );
    let refreshed = &live_coverage - physical;
    if kept.is_empty() && refreshed.is_empty() {
        return SegmentRepairDisposition::SafeDefer;
    }
    if refreshed.is_empty() {
        return SegmentRepairDisposition::BoundedRepair;
    }
    let mut budget = spec.training.into_budget(MAX_TRAINING_ROWS);
    if refreshed.iter().all(|id| budget.admit(dataset, id)) {
        SegmentRepairDisposition::BoundedRepair
    } else {
        plan_v0_exact_summary_remap_disposition(
            dataset,
            source,
            &live_coverage,
            &destinations,
            v0_frag_reuse_index,
        )
        .await
    }
}

struct LiftedRepairScope {
    kept: RoaringBitmap,
    refresh: RoaringBitmap,
}

/// Compute the exact `(kept, refresh)` scope for a lifted segment using the
/// reader's `CompositionPlanner` rules. Returns `None` when any segment is
/// excluded from reader coverage, when replacing `source` would require
/// scanning non-legacy descendants (`!refresh.is_subset(descendants)`), or
/// when both `kept` and `refresh` are empty.
fn plan_lifted_segment_scope(
    dataset: &Dataset,
    source: &IndexMetadata,
    segments: &[&IndexMetadata],
    planner: &CompositionPlanner,
    physical: &RoaringBitmap,
    provenance: &RoaringBitmap,
    descendants: &RoaringBitmap,
) -> Option<LiftedRepairScope> {
    if segments
        .iter()
        .any(|segment| planner.exclusion(segment).is_some())
    {
        return None;
    }
    let mut kept = (physical & provenance) & dataset.fragment_bitmap().as_ref();
    remove_overlay_stale_frags(
        &mut kept,
        &dataset.manifest.fragments,
        source,
        dataset.schema(),
    );
    let coverage = |group: &[&IndexMetadata]| {
        planner
            .coverage(group)
            .into_iter()
            .fold(RoaringBitmap::new(), |union, coverage| union | coverage)
    };
    let siblings: Vec<_> = segments
        .iter()
        .copied()
        .filter(|segment| segment.uuid != source.uuid)
        .collect();
    let sibling_coverage = coverage(&siblings);
    kept -= &sibling_coverage;
    let refresh = coverage(segments) - sibling_coverage - &kept;
    // Only descendants of the legacy rewrite may need a table scan. Leave
    // unrelated lineage in place if replacing this source would lose it.
    if !refresh.is_subset(descendants) || (kept.is_empty() && refresh.is_empty()) {
        return None;
    }
    Some(LiftedRepairScope { kept, refresh })
}

async fn plan_lifted_segment_disposition(
    dataset: &Dataset,
    segment: &InspectedRepairSegment<'_>,
    segments: &[&IndexMetadata],
    planner: &CompositionPlanner,
    descendants: &RoaringBitmap,
    index_type: IndexType,
    inspected_specs: &HashMap<Uuid, ZonedSegmentSpec>,
) -> SegmentRepairDisposition {
    let source = segment.metadata;
    if descendants.is_empty() {
        return SegmentRepairDisposition::Unchanged;
    }
    // Matches `open_raw`: missing or oversized size metadata returns Ok(None)
    // before any file read, so `repair_lifted_segment` defers cleanly.
    if !source
        .total_size_bytes()
        .is_some_and(|bytes| bytes <= MAX_SOURCE_INDEX_BYTES)
    {
        return SegmentRepairDisposition::SafeDefer;
    }
    if segment.verified.as_ref().is_some_and(|v| v.read_failed) {
        return SegmentRepairDisposition::FullRebuildOrAbort;
    }
    let spec = if let Some(spec) = inspected_specs.get(&source.uuid).copied() {
        spec
    } else {
        match Box::pin(inspect_segment_spec(dataset, source, index_type)).await {
            Ok(Some(spec)) => spec,
            Ok(None) => return SegmentRepairDisposition::SafeDefer,
            Err(error) => {
                log::warn!(
                    "Could not verify lifted zoned repair admission for index '{}' ({}): {}",
                    source.name,
                    source.uuid,
                    error
                );
                return SegmentRepairDisposition::FullRebuildOrAbort;
            }
        }
    };
    if !spec.source_fits {
        return SegmentRepairDisposition::SafeDefer;
    }
    let physical = match segment.verified.as_ref() {
        Some(verified) => Cow::Borrowed(&verified.raw_stored),
        None => match dataset.cached_zone_stored_fragment_bitmap(source).await {
            Ok(raw_stored) => Cow::Owned(raw_stored),
            Err(error) => {
                log::warn!(
                    "Could not read physical fragments of lifted index '{}' ({}): {}",
                    source.name,
                    source.uuid,
                    error
                );
                return SegmentRepairDisposition::FullRebuildOrAbort;
            }
        },
    };
    let Some(scope) = plan_lifted_segment_scope(
        dataset,
        source,
        segments,
        planner,
        physical.as_ref(),
        &segment.rewound_physical,
        descendants,
    ) else {
        return SegmentRepairDisposition::SafeDefer;
    };
    if scope.refresh.is_empty() {
        return SegmentRepairDisposition::BoundedRepair;
    }
    let mut budget = spec.training.into_budget(MAX_TRAINING_ROWS);
    if scope.refresh.iter().all(|id| budget.admit(dataset, id)) {
        SegmentRepairDisposition::BoundedRepair
    } else {
        SegmentRepairDisposition::SafeDefer
    }
}

/// Inspect fragment-aware zoned repair scheduling and direct-coverage health
/// status from the manifest, fragment-reuse history, and persisted build
/// parameters using the exact native admission bounds of `zone_repair`.
#[doc(hidden)]
pub async fn inspect_zoned_repair_status(
    dataset: &Dataset,
    admit_repair: bool,
    loaded_v0: Option<&FragReuseIndexDetails>,
) -> Result<HashMap<String, ZonedRepairStatus>> {
    dataset
        .index_cache
        .without_admission(inspect_zoned_repair_status_inner(
            dataset,
            admit_repair,
            loaded_v0,
        ))
        .await
}

async fn inspect_zoned_repair_status_inner(
    dataset: &Dataset,
    admit_repair: bool,
    loaded_v0: Option<&FragReuseIndexDetails>,
) -> Result<HashMap<String, ZonedRepairStatus>> {
    let metadata = dataset
        .table_state
        .read_index_metadata(&dataset.manifest)
        .await?;
    let Some(entry) = metadata
        .iter()
        .find(|idx| idx.name == FRAG_REUSE_INDEX_NAME)
    else {
        return Ok(HashMap::new());
    };
    let Some(details) = entry.index_details.as_deref() else {
        return Ok(HashMap::new());
    };
    let loaded_v0 = loaded_v0.filter(|_| entry.index_version == 0);
    let ledger = if admit_repair || loaded_v0.is_none() {
        FragReuseLedger::decode_inline(entry.index_version, details)?
    } else {
        None
    };
    let (groups, admit_repair) = if let Some(ledger) = ledger.as_ref() {
        if ledger.has_unsupported_transitions() {
            return Ok(HashMap::new());
        }
        (repair_transitions(ledger), admit_repair)
    } else if let Some(details) = loaded_v0 {
        // The caller already resolved v0 details, including sidecars.
        // Use them for direct-coverage health evidence without admitting work
        // the inline runner cannot yet verify.
        (legacy_transitions(details), false)
    } else {
        return Ok(HashMap::new());
    };

    let empty_frags = collect_empty_fragments(dataset, ledger.as_ref(), loaded_v0);
    let live = dataset.fragment_bitmap();
    let mut indexes = HashMap::<_, Vec<_>>::new();
    for index in &metadata {
        indexes.entry(index.name.as_str()).or_default().push(index);
    }

    let mut v0_frag_reuse_index: Option<Option<Arc<CompactFragReuseIndex>>> = None;
    let mut tagged_history: Option<Option<TaggedHistory>> = None;
    let mut states = HashMap::new();
    for (name, segments) in indexes {
        let reference = segments[0];
        let Some(index_type) = zoned_type(reference) else {
            continue;
        };
        if segments.iter().any(|index| {
            !supports_repair(index)
                || zoned_type(index) != Some(index_type)
                || index.fields != reference.fields
        }) {
            continue;
        }
        let mut status = ZonedRepairStatus::default();
        let mut destinations = RoaringBitmap::new();
        let mut inspected_segments = Vec::with_capacity(segments.len());
        for index in &segments {
            let stored = index.fragment_bitmap.as_ref().expect("verified bitmap");
            let verified = verified_physical_fragments(dataset, index, empty_frags.as_ref()).await;
            let rewound_physical = rewind_legacy_bitmap(
                groups.iter().map(|(stamp, sources, dests)| {
                    (*stamp, Cow::Borrowed(sources), Cow::Borrowed(dests))
                }),
                index.dataset_version,
                stored,
            );
            let (physical, tagged_owed, legacy_owed) = repair_lineage(
                &groups,
                index.dataset_version,
                &rewound_physical,
                verified.as_ref().map(|v| &v.with_empty),
            );
            let mut direct = &physical & live.as_ref();
            remove_overlay_stale_frags(
                &mut direct,
                &dataset.manifest.fragments,
                index,
                dataset.schema(),
            );
            status.direct |= direct;
            destinations |= tagged_owed;
            if !legacy_owed.is_empty() {
                status.legacy.insert(index.uuid);
            }
            inspected_segments.push(InspectedRepairSegment {
                metadata: index,
                verified,
                rewound_physical,
            });
        }
        destinations &= live.as_ref();
        destinations -= &status.direct;
        if !admit_repair || (destinations.is_empty() && status.legacy.is_empty()) {
            states.insert(name.to_owned(), status);
            continue;
        }
        let Ok(field_path) = dataset.schema().field_path(reference.fields[0]) else {
            states.insert(name.to_owned(), status);
            continue;
        };

        if entry.index_version == 0 {
            // `remap_column_index` visits every segment of the named index on v0
            // FRI. Admit the named index only when no visited segment triggers an
            // unbounded rebuild fallback or aborts, while at least one segment
            // executes a bounded fragment-scoped repair.
            let mut has_bounded_repair = false;
            let mut has_full_rebuild_or_abort = false;
            for segment in &inspected_segments {
                match plan_v0_segment_disposition(
                    dataset,
                    segment,
                    index_type,
                    &groups,
                    live.as_ref(),
                    &mut v0_frag_reuse_index,
                )
                .await
                {
                    SegmentRepairDisposition::Unchanged | SegmentRepairDisposition::SafeDefer => {}
                    SegmentRepairDisposition::BoundedRepair => {
                        has_bounded_repair = true;
                    }
                    SegmentRepairDisposition::FullRebuildOrAbort => {
                        has_full_rebuild_or_abort = true;
                        break;
                    }
                }
            }
            status.legacy_ready = has_bounded_repair && !has_full_rebuild_or_abort;
        } else {
            // Tagged FRI routes every zoned segment through `repair_lifted_segment`
            // (never falling back to an unbounded rebuild) and then builds
            // compatible tagged destinations via `repair_tagged_destinations`.
            let mut inspected_specs = HashMap::<Uuid, ZonedSegmentSpec>::new();
            let mut destinations_read_failed = false;
            if !destinations.is_empty()
                && segments.iter().all(|index| {
                    index
                        .total_size_bytes()
                        .is_some_and(|bytes| bytes <= MAX_SOURCE_INDEX_BYTES)
                })
            {
                match inspect_compatible_segments(dataset, &segments, true, false).await {
                    Ok(Some(summary)) => {
                        status.destinations = destinations
                            .iter()
                            .filter(|&id| {
                                let mut budget = summary.reference_budget;
                                budget.admit(dataset, id)
                            })
                            .collect();
                        inspected_specs = summary.specs;
                    }
                    Ok(None) => {}
                    Err(error) => {
                        destinations_read_failed = true;
                        log::warn!(
                            "Could not verify tagged zoned repair admission for index '{}': {}",
                            name,
                            error
                        );
                    }
                }
            }

            let ledger = ledger
                .as_ref()
                .expect("admit_repair requires inline ledger");
            let lifted_targets: Vec<RoaringBitmap> = inspected_segments
                .iter()
                .map(|segment| {
                    lifted_descendants(ledger, segment.metadata, &segment.rewound_physical)
                })
                .collect();
            if lifted_targets
                .iter()
                .any(|descendants| !descendants.is_empty())
            {
                if tagged_history.is_none() {
                    tagged_history = Some(TaggedHistory::find(dataset).await?);
                }
                if let Some(history) = tagged_history.as_mut().and_then(Option::as_mut) {
                    let planner = history.planner(dataset).await?;
                    planner.classify(dataset, &segments).await;
                    let mut has_lifted_repair = false;
                    let mut has_lifted_abort = destinations_read_failed;
                    for (segment, descendants) in inspected_segments.iter().zip(&lifted_targets) {
                        match plan_lifted_segment_disposition(
                            dataset,
                            segment,
                            &segments,
                            planner,
                            descendants,
                            index_type,
                            &inspected_specs,
                        )
                        .await
                        {
                            SegmentRepairDisposition::Unchanged
                            | SegmentRepairDisposition::SafeDefer => {}
                            SegmentRepairDisposition::BoundedRepair => {
                                has_lifted_repair = true;
                            }
                            SegmentRepairDisposition::FullRebuildOrAbort => {
                                has_lifted_abort = true;
                                break;
                            }
                        }
                    }
                    if has_lifted_abort {
                        status.legacy_ready = false;
                        status.destinations.clear();
                    } else {
                        status.legacy_ready = has_lifted_repair;
                    }
                }
            }
        }
        if status.has_work() {
            status.target = Some((field_path, index_type));
        }
        states.insert(name.to_owned(), status);
    }
    Ok(states)
}

pub async fn open_budgeted_source_store_for_inspection(
    dataset: &Dataset,
    segment: &IndexMetadata,
) -> Result<Option<Arc<LanceIndexStore>>> {
    if !supports_repair(segment) {
        return Ok(None);
    }
    let Some(encoded_bytes) = segment
        .total_size_bytes()
        .filter(|bytes| *bytes <= MAX_SOURCE_INDEX_BYTES)
    else {
        return Ok(None);
    };
    let details = segment
        .index_details
        .as_deref()
        .expect("validated index details");
    let store = LanceIndexStore::from_dataset_for_existing(dataset, segment).await?;
    let fits = match IndexDetailsType::from_url(&details.type_url) {
        Some(IndexDetailsType::ZoneMap) => {
            // Inspect the schema and row count before decoding the endpoints.
            let reader = store.open_index_file(ZONEMAP_INDEX_FILENAME).await?;
            zonemap_source_fits(encoded_bytes, reader.num_rows() as u64, reader.schema())
        }
        Some(IndexDetailsType::BloomFilter) => {
            let summary = read_bloomfilter_scan_summary(&store).await?;
            bloom_filter_source_fits(&summary, encoded_bytes)
        }
        _ => false,
    };
    if !fits {
        return Ok(None);
    }
    Ok(Some(Arc::new(store)))
}

pub async fn open_budgeted_source_store(
    dataset: &Dataset,
    segment: &IndexMetadata,
) -> Result<Option<Arc<LanceIndexStore>>> {
    if !supports_repair(segment)
        || !segment
            .total_size_bytes()
            .is_some_and(|bytes| bytes <= MAX_SOURCE_INDEX_BYTES)
    {
        return Ok(None);
    }
    // The generic remapper checks process admission before source reads.
    lance_index::resources::admission::check_unscoped_index_build("index remap")?;
    open_budgeted_source_store_for_inspection(dataset, segment).await
}

async fn load_raw_from_store(
    store: Arc<LanceIndexStore>,
    segment: &IndexMetadata,
) -> Result<Arc<dyn ScalarIndex>> {
    let details = segment
        .index_details
        .as_deref()
        .expect("validated index details");
    let plugin = SCALAR_INDEX_PLUGIN_REGISTRY.get_plugin_by_details(details)?;
    plugin
        .load_index(
            store,
            details,
            segment.index_version as u32,
            None,
            &LanceCache::no_cache(),
        )
        .await
}

async fn open_raw(
    dataset: &Dataset,
    segment: &IndexMetadata,
) -> Result<Option<Arc<dyn ScalarIndex>>> {
    let Some(store) = open_budgeted_source_store(dataset, segment).await? else {
        return Ok(None);
    };
    Ok(Some(load_raw_from_store(store, segment).await?))
}

#[derive(Debug, Clone, Copy)]
struct TrainingBudget {
    rows_per_zone: u64,
    bytes_per_zone: u64,
    nullable: bool,
    input_bytes_per_row: u64,
    rows_left: u64,
    summary_bytes_left: u64,
    input_bytes_left: u64,
}

impl TrainingBudget {
    async fn new(
        dataset: &Dataset,
        reference: &IndexMetadata,
        raw: &dyn ScalarIndex,
        max_rows: u64,
    ) -> Result<Option<Self>> {
        let Some(field) = dataset.schema().field_by_id(reference.fields[0]) else {
            return Ok(None);
        };
        // The trainer retains decoded input slices across zones and splits.
        // An old file's size cannot bound newly scanned variable-width values.
        let Some(key_bytes) = fixed_width(&field.data_type()) else {
            return Ok(None);
        };
        let spec = if let Some(zones) = raw.as_any().downcast_ref::<ZoneMapIndex>() {
            let count = raw.statistics()?["num_zones"].as_u64().unwrap_or(1).max(1);
            NativeTrainingSpec::for_zonemap(
                zones.rows_per_zone(),
                reference.total_size_bytes(),
                count,
                field.nullable,
                key_bytes,
            )
        } else {
            let store = LanceIndexStore::from_dataset_for_existing(dataset, reference).await?;
            let summary = read_bloomfilter_scan_summary(&store).await?;
            bloom_filter_geometry(&summary).map(|geometry| {
                NativeTrainingSpec::for_bloom_filter(&geometry, field.nullable, key_bytes)
            })
        };
        Ok(spec.map(|spec| spec.into_budget(max_rows)))
    }

    fn for_width(
        rows_per_zone: u64,
        bytes_per_zone: u64,
        nullable: bool,
        key_bytes: u64,
        max_rows: u64,
    ) -> Self {
        Self {
            rows_per_zone,
            bytes_per_zone,
            nullable,
            // Include the address column and round up the value validity bits.
            input_bytes_per_row: key_bytes.saturating_add(8 + u64::from(nullable)),
            rows_left: max_rows,
            summary_bytes_left: MAX_NEW_SUMMARY_BYTES,
            input_bytes_left: MAX_TRAINING_INPUT_BYTES,
        }
    }

    fn admit(&mut self, dataset: &Dataset, id: u32) -> bool {
        let Some(rows) = dataset
            .get_fragment(id as usize)
            .and_then(|fragment| fragment.metadata().physical_rows)
            .map(|rows| rows as u64)
        else {
            return false;
        };
        self.admit_rows(rows)
    }

    fn admit_rows(&mut self, rows: u64) -> bool {
        let summary_bytes = ZonedIndexCost {
            rows_per_zone: self.rows_per_zone,
            bytes_per_zone: self.bytes_per_zone,
            null_bytes_per_row: if self.nullable { 4 } else { 0 },
            key_bytes: 0,
        }
        .fragment_bytes(rows);
        // Charge the entire selected input. Concurrent splits and the
        // assembler share slices of these buffers however the work is split.
        let input_bytes = rows.saturating_mul(self.input_bytes_per_row);
        if rows > self.rows_left
            || summary_bytes > self.summary_bytes_left
            || input_bytes > self.input_bytes_left
        {
            return false;
        }
        self.rows_left -= rows;
        self.summary_bytes_left -= summary_bytes;
        self.input_bytes_left -= input_bytes;
        true
    }
}

async fn train(
    dataset: &Dataset,
    reference: &IndexMetadata,
    index_type: IndexType,
    params: &ScalarIndexParams,
    fragments: &RoaringBitmap,
    progress: Option<Arc<dyn lance_index::progress::IndexBuildProgress>>,
) -> Result<IndexMetadata> {
    let column = dataset.schema().field_path(reference.fields[0])?;
    let mut dataset = dataset.clone();
    let columns = [column.as_str()];
    let mut builder = dataset
        .create_index_builder(&columns, index_type, params)
        .name(reference.name.clone())
        .replace(true)
        .fragments(fragments.iter().collect());
    if let Some(progress) = progress {
        builder = builder.progress(progress);
    }
    let mut segment = builder.execute_uncommitted().await?;
    segment.created_at = reference.created_at;
    Ok(segment)
}

/// Rewrite the stored summaries for a strict subset of a physical file. The
/// raw loader applies no FRI or aliases, so this copies original zone bounds
/// and restricts the stored null positions to the identical address domain.
async fn retain(
    dataset: &Dataset,
    reference: &IndexMetadata,
    raw: &dyn ScalarIndex,
    fragments: RoaringBitmap,
) -> Result<IndexMetadata> {
    let uuid = Uuid::new_v4();
    let store = LanceIndexStore::from_dataset_for_new(dataset, &uuid)?;
    let created = if let Some(zones) = raw.as_any().downcast_ref::<ZoneMapIndex>() {
        merge_zonemap_indices_with_filters(&[(zones, &fragments)], &store).await?
    } else if let Some(filters) = raw.as_any().downcast_ref::<BloomFilterIndex>() {
        merge_bloomfilter_indices(&[(filters, &fragments)], &store).await?
    } else {
        return Err(Error::internal("Expected a ZoneMap or BloomFilter index"));
    };
    Ok(replacement_metadata(
        dataset, reference, uuid, &store, fragments, created,
    ))
}

fn replacement_metadata(
    dataset: &Dataset,
    reference: &IndexMetadata,
    uuid: Uuid,
    store: &LanceIndexStore,
    fragments: RoaringBitmap,
    created: CreatedIndex,
) -> IndexMetadata {
    IndexMetadata {
        uuid,
        dataset_version: dataset.version_id(),
        fragment_bitmap: Some(fragments),
        index_details: Some(Arc::new(created.index_details)),
        index_version: created.index_version as i32,
        base_id: None,
        files: Some(store.enrich_table_index_files(created.files)),
        local_fragment_aliases: Default::default(),
        ..reference.clone()
    }
}

async fn scan_replacement_fragments(
    dataset: &Dataset,
    column: &str,
    refreshed: &RoaringBitmap,
) -> Result<(SendableRecordBatchStream, HashMap<u64, u64>)> {
    let fragments = refreshed
        .iter()
        .map(|id| {
            dataset
                .get_fragment(id as usize)
                .map(|fragment| fragment.metadata().clone())
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| Error::internal("Missing zoned repair fragment"))?;
    let physical_rows = fragments
        .iter()
        .map(|fragment| {
            fragment
                .physical_rows
                .map(|rows| (fragment.id, rows as u64))
        })
        .collect::<Option<HashMap<_, _>>>()
        .ok_or_else(|| Error::internal("Missing physical row count for zoned repair"))?;
    let scan = scan_training_data(
        dataset,
        column,
        &TrainingCriteria::new(TrainingOrdering::Addresses).with_row_addr(),
        Some(TrainingRows::Fragments(fragments)),
        TrainingScanOptions::with_expected_rows(physical_rows.values().sum()),
    )
    .await?;
    Ok((scan, physical_rows))
}

/// A current ZoneMap can write the retained zones and the repaired fragments
/// as one file, preserving the cold-open fanout of the replaced segment.
async fn repair_current_zonemap(
    dataset: &Dataset,
    reference: &IndexMetadata,
    zones: &ZoneMapIndex,
    kept: &RoaringBitmap,
    refreshed: &RoaringBitmap,
) -> Result<IndexMetadata> {
    let field = dataset
        .schema()
        .field_by_id(reference.fields[0])
        .ok_or_else(|| Error::internal("Missing ZoneMap repair field"))?;
    let column = dataset.schema().field_path(field.id)?;
    let replaced: Vec<_> = (zones.calculate_included_frags().await? - kept)
        .into_iter()
        .map(u64::from)
        .collect();
    let (scan, physical_rows) = scan_replacement_fragments(dataset, &column, refreshed).await?;
    let base = ZoneMapSegmentBase::Update(zones);
    let reused = ReusedZones::new(base.keeps_null_positions());
    let uuid = Uuid::new_v4();
    let store = LanceIndexStore::from_dataset_for_new(dataset, &uuid)?;
    let created = build_zonemap_segment(
        base,
        &field.data_type(),
        reused,
        Some(scan),
        &physical_rows,
        &replaced,
        &store,
    )
    .await?;
    Ok(replacement_metadata(
        dataset,
        reference,
        uuid,
        &store,
        kept | refreshed,
        created,
    ))
}

/// Keep repaired Bloom filters in their source segment's replacement. A
/// separate tail file adds cold opens and divides warm probing across handles.
async fn repair_current_bloom_filter(
    dataset: &Dataset,
    reference: &IndexMetadata,
    filters: &BloomFilterIndex,
    kept: &RoaringBitmap,
    refreshed: &RoaringBitmap,
    added_summary_bytes: u64,
) -> Result<Option<IndexMetadata>> {
    if !reference
        .total_size_bytes()
        .is_some_and(|size| size.saturating_add(added_summary_bytes) <= MAX_SOURCE_INDEX_BYTES)
    {
        return Ok(None);
    }
    let source = LanceIndexStore::from_dataset_for_existing(dataset, reference).await?;
    if !read_bloomfilter_file_info(&source).await?.has_null_rows {
        // Keep newly trained exact null membership distinct from legacy zones.
        return Ok(None);
    }
    let column = dataset.schema().field_path(reference.fields[0])?;
    let (scan, _) = scan_replacement_fragments(dataset, &column, refreshed).await?;
    let uuid = Uuid::new_v4();
    let store = LanceIndexStore::from_dataset_for_new(dataset, &uuid)?;
    let created = merge_bloomfilter_indices_with_new_data(&[(filters, kept)], scan, &store).await?;
    Ok(Some(replacement_metadata(
        dataset,
        reference,
        uuid,
        &store,
        kept | refreshed,
        created,
    )))
}

/// Publish from the snapshot used to derive coverage. In particular, a drop
/// and same-name recreation cannot adopt these segments during a rebase.
async fn publish(
    dataset: &mut Dataset,
    new_indices: Vec<IndexMetadata>,
    removed_indices: Vec<IndexMetadata>,
    transaction_properties: Option<Arc<HashMap<String, String>>>,
) -> Result<()> {
    let version = dataset.version_id();
    let builder = CommitBuilder::new(Arc::new(dataset.clone()))
        .with_expected_latest_version(version)
        .with_local_built_indices(new_indices.clone());
    let transaction = TransactionBuilder::new(
        version,
        Operation::CreateIndex {
            new_indices,
            removed_indices,
        },
    )
    .transaction_properties(transaction_properties)
    .build();
    *dataset = builder.execute(transaction).await?;
    Ok(())
}

/// Outputs staged from the snapshot whose ordinary append task admitted them.
pub struct StagedZonemapRepairAndAppend {
    read_version: u64,
    incoming: Vec<IndexMetadata>,
    removed: Vec<IndexMetadata>,
}

impl StagedZonemapRepairAndAppend {
    pub async fn commit(self, dataset: &mut Dataset, options: &OptimizeOptions) -> Result<()> {
        if dataset.version_id() != self.read_version {
            return Err(Error::internal(
                "ZoneMap append snapshot changed during staging",
            ));
        }
        publish(
            dataset,
            self.incoming,
            self.removed,
            options.transaction_properties.clone(),
        )
        .await
    }
}

struct ZonemapRepairScope<'a> {
    source: &'a IndexMetadata,
    kept: RoaringBitmap,
    refreshed: RoaringBitmap,
}

struct PlannedZonemapRepairs<'a> {
    repairs: Vec<ZonemapRepairScope<'a>>,
    append: RoaringBitmap,
    params: ScalarIndexParams,
}

/// Project either physical or stored coverage through complete legacy groups.
/// Stored coverage may already name an output while the raw file names its input.
fn project_zonemap_coverage(
    ledger: &FragReuseLedger,
    mut coverage: RoaringBitmap,
    build_version: u64,
) -> Option<(RoaringBitmap, bool)> {
    let mut moved = false;
    for transition in ledger.transitions() {
        let stamp = transition.legacy_dataset_version()?;
        let sources: RoaringBitmap = transition.sources().iter().map(|f| f.id as u32).collect();
        if coverage.is_disjoint(&sources) {
            continue;
        }
        if stamp < build_version || !sources.is_subset(&coverage) {
            return None;
        }
        coverage -= &sources;
        let destinations: RoaringBitmap = transition
            .destinations()
            .iter()
            .map(|f| f.id as u32)
            .collect();
        if !coverage.is_disjoint(&destinations) {
            return None;
        }
        coverage |= destinations;
        moved = true;
    }
    Some((coverage, moved))
}

async fn check_zonemap_append_eligibility<'a>(
    dataset: &Dataset,
    indices: &'a [IndexMetadata],
    task: &OptimizeIndexTask,
    options: &OptimizeOptions,
) -> Result<Option<(Vec<&'a IndexMetadata>, FragReuseLedger)>> {
    let Some([name]) = options.index_names.as_deref() else {
        return Ok(None);
    };
    if options.num_indices_to_merge != Some(0)
        || options.retrain
        || options.enable_partition_rebalancing
        || options.max_rows_per_task.is_some()
        || options.max_rows_per_segment.is_some()
        || options.max_rows_to_consolidate.is_some()
        || options.segments_to_consolidate.is_some()
        || options.max_rows_to_upgrade.is_some()
        || task.rebuild
        || &task.reference.name != name
        || task.fragments.is_empty()
    {
        return Ok(None);
    }
    let Some(fri) = indices
        .iter()
        .find(|index| index.name == FRAG_REUSE_INDEX_NAME)
    else {
        return Ok(None);
    };
    if fri.index_version != 0
        || indices
            .iter()
            .any(|index| index.name == lance_index::mem_wal::MEM_WAL_INDEX_NAME)
        || dataset
            .fragments()
            .iter()
            .any(|fragment| !fragment.overlays.is_empty())
        || !task
            .reference
            .index_details
            .as_ref()
            .is_some_and(|details| {
                IndexDetailsType::from_url(&details.type_url) == Some(IndexDetailsType::ZoneMap)
            })
    {
        return Ok(None);
    }
    let members: Vec<_> = indices.iter().filter(|index| &index.name == name).collect();
    if members.len() != task.old_segments.len()
        || members.iter().any(|member| {
            !supports_repair(member)
                || member.fields != task.reference.fields
                || member.index_version != task.reference.index_version
                || member.index_details != task.reference.index_details
                || member.clustering_id.is_some()
                || !member.metadata.is_empty()
                || !task
                    .old_segments
                    .iter()
                    .any(|planned| planned.uuid == member.uuid)
        })
    {
        return Ok(None);
    }
    let ledger = decode_frag_reuse_ledger(dataset, fri).await?;
    if ledger.has_unsupported_transitions() || ledger.transitions().is_empty() {
        return Ok(None);
    }
    let any_member_may_need_repair = members.iter().any(|source| {
        let Some(stored) = source.fragment_bitmap.as_ref() else {
            return false;
        };
        ledger.transitions().iter().any(|transition| {
            transition
                .legacy_dataset_version()
                .is_some_and(|stamp| stamp >= source.dataset_version)
                && transition
                    .sources()
                    .iter()
                    .chain(transition.destinations().iter())
                    .any(|frag| {
                        u32::try_from(frag.id)
                            .ok()
                            .is_some_and(|id| stored.contains(id))
                    })
        })
    });
    if !any_member_may_need_repair {
        return Ok(None);
    }
    Ok(Some((members, ledger)))
}

async fn plan_zonemap_repairs<'a>(
    dataset: &Dataset,
    members: Vec<&'a IndexMetadata>,
    ledger: &FragReuseLedger,
    task: &OptimizeIndexTask,
) -> Result<Option<PlannedZonemapRepairs<'a>>> {
    let live = dataset.fragment_bitmap();
    let append: RoaringBitmap = task.fragments.iter().copied().collect();
    let mut covered = RoaringBitmap::new();
    let mut repairs = Vec::new();
    let mut geometry = None;
    let mut budget = None::<TrainingBudget>;
    let mut append_params = None;
    for source in members {
        let Some(raw) = open_raw(dataset, source).await? else {
            return Ok(None);
        };
        let Some(zones) = raw.as_any().downcast_ref::<ZoneMapIndex>() else {
            return Ok(None);
        };
        if zones.version() != ZoneMapIndexVersion::CURRENT
            || zones.store_null_bitmap() != zones.has_null_bitmap()
        {
            return Ok(None);
        }
        let settings = (zones.rows_per_zone(), zones.store_null_bitmap());
        if *geometry.get_or_insert(settings) != settings {
            return Ok(None);
        }
        let physical = raw.calculate_included_frags().await?;
        let Some((projected, moved)) =
            project_zonemap_coverage(ledger, physical.clone(), source.dataset_version)
        else {
            return Ok(None);
        };
        let Some((stored, _)) = project_zonemap_coverage(
            ledger,
            source.fragment_bitmap.clone().expect("validated bitmap"),
            source.dataset_version,
        ) else {
            return Ok(None);
        };
        let projected = projected & live.as_ref();
        if projected != stored & live.as_ref() || !covered.is_disjoint(&projected) {
            return Ok(None);
        }
        covered |= &projected;
        let refreshed = &projected - &physical;
        if moved {
            if refreshed.is_empty() {
                return Ok(None);
            }
            repairs.push(ZonemapRepairScope {
                source,
                kept: &projected & &physical,
                refreshed,
            });
        }
        let Some(source_budget) = Box::pin(TrainingBudget::new(
            dataset,
            source,
            raw.as_ref(),
            MAX_TRAINING_ROWS,
        ))
        .await?
        else {
            return Ok(None);
        };
        let bytes_per_zone = source_budget.bytes_per_zone;
        let budget = budget.get_or_insert(source_budget);
        budget.bytes_per_zone = budget.bytes_per_zone.max(bytes_per_zone);
        if source.uuid == task.reference.uuid {
            append_params = Some(raw.derive_index_params()?);
        }
    }
    let (Some(mut budget), Some(params)) = (budget, append_params) else {
        return Ok(None);
    };
    if repairs.is_empty()
        || append != live.as_ref() - &covered
        || !repairs
            .iter()
            .flat_map(|scope| scope.refreshed.iter())
            .chain(append.iter())
            .all(|id| budget.admit(dataset, id))
    {
        return Ok(None);
    }
    Ok(Some(PlannedZonemapRepairs {
        repairs,
        append,
        params,
    }))
}

async fn execute_staged_zonemap_repair_and_append(
    dataset: &Dataset,
    task: &OptimizeIndexTask,
    options: &OptimizeOptions,
    plan: PlannedZonemapRepairs<'_>,
) -> Result<StagedZonemapRepairAndAppend> {
    let mut incoming = Vec::with_capacity(plan.repairs.len() + 1);
    let mut removed = Vec::with_capacity(plan.repairs.len());
    let stage = "repair_zonemap";
    options
        .progress
        .stage_start(stage, Some(plan.repairs.len() as u64), "segments")
        .await?;
    for scope in plan.repairs {
        let raw = open_raw(dataset, scope.source)
            .await?
            .ok_or_else(|| Error::internal("ZoneMap source no longer fits the staged repair"))?;
        let zones = raw
            .as_any()
            .downcast_ref::<ZoneMapIndex>()
            .ok_or_else(|| Error::internal("ZoneMap source changed type during staging"))?;
        incoming.push(
            Box::pin(repair_current_zonemap(
                dataset,
                scope.source,
                zones,
                &scope.kept,
                &scope.refreshed,
            ))
            .await?,
        );
        removed.push(scope.source.clone());
        options
            .progress
            .stage_progress(stage, removed.len() as u64)
            .await?;
    }
    options.progress.stage_complete(stage).await?;
    incoming.push(
        train(
            dataset,
            &task.reference,
            IndexType::ZoneMap,
            &plan.params,
            &plan.append,
            Some(options.progress.clone()),
        )
        .await?,
    );
    Ok(StagedZonemapRepairAndAppend {
        read_version: dataset.version_id(),
        incoming,
        removed,
    })
}

/// Try the combined publication only after the ordinary planner has produced
/// a single, unbounded append task with a definite scope.
pub async fn stage_zonemap_repair_and_append(
    dataset: &Dataset,
    indices: &[IndexMetadata],
    task: &OptimizeIndexTask,
    options: &OptimizeOptions,
) -> Result<Option<StagedZonemapRepairAndAppend>> {
    let Some((members, ledger)) =
        check_zonemap_append_eligibility(dataset, indices, task, options).await?
    else {
        return Ok(None);
    };
    let Some(plan) = plan_zonemap_repairs(dataset, members, &ledger, task).await? else {
        return Ok(None);
    };
    Ok(Some(
        execute_staged_zonemap_repair_and_append(dataset, task, options, plan).await?,
    ))
}

/// Shared admission and execution outcome for bounded untagged-v0 zoned repair.
/// Keeps `SafeDefer` distinct from `RequireFullRebuild` across both direct
/// `remap_column_index` and `optimize_indices()` deferred catch-up so an
/// out-of-budget repair retains the existing segment and history instead of
/// falling back to an unbounded full rebuild.
pub(super) enum V0ZonedRepairOutcome {
    /// Replacement segment(s) built within `TrainingBudget`.
    Replaced(Vec<IndexMetadata>),
    /// Bounded repair safely deferred in place; caller must retain existing
    /// segment and fragment-reuse history.
    SafeDefer,
    /// Stale/damaged physical coverage outside rewrite destinations; caller
    /// must fall back to a full rebuild (`zone_has_stale_claim = true`).
    RequireFullRebuild,
}

/// Build bounded replacement segment(s) for a single untagged-v0 `ZoneMap` or
/// `BloomFilter` segment without committing. Each rewrite's destinations are
/// fresh table fragments, so untouched zones are preserved without reading old
/// table data or a row map.
pub(super) async fn build_v0_segment_repair(
    dataset: &Dataset,
    source: &IndexMetadata,
    coverage: &RoaringBitmap,
    frag_reuse_index: &CompactFragReuseIndex,
    destinations: &RoaringBitmap,
) -> Result<V0ZonedRepairOutcome> {
    let Some(store) = open_budgeted_source_store(dataset, source).await? else {
        return Ok(V0ZonedRepairOutcome::SafeDefer);
    };
    // Exact v0 summary remap translates persisted summaries in memory without
    // scanning or training on table data, bounded by
    // `MAX_SUMMARY_REMAP_TRANSLATED_ROWS` and `MAX_NEW_SUMMARY_BYTES`. Only the
    // fallback fragment-scoped repair path trains destination fragments and is
    // bounded by `MAX_TRAINING_ROWS`.
    if v0_summary_remap_preconditions_met(dataset, source, coverage) {
        match Box::pin(try_summary_remap_segment_verified(
            dataset,
            source,
            coverage,
            frag_reuse_index,
            destinations,
            store.as_ref(),
            MAX_SUMMARY_REMAP_TRANSLATED_ROWS,
            MAX_NEW_SUMMARY_BYTES,
        ))
        .await?
        {
            SummaryRemapOutcome::Remapped(merged) => {
                return Ok(V0ZonedRepairOutcome::Replaced(vec![*merged]));
            }
            SummaryRemapOutcome::StaleClaim => {
                return Ok(V0ZonedRepairOutcome::RequireFullRebuild);
            }
            SummaryRemapOutcome::FallbackToFragmentRepair => {}
        }
    }
    let raw = load_raw_from_store(store, source).await?;
    let physical = raw.calculate_included_frags().await?;
    let mut kept = coverage & &physical;
    remove_overlay_stale_frags(
        &mut kept,
        &dataset.manifest.fragments,
        source,
        dataset.schema(),
    );
    // Use only new fragment IDs for training. If a current source has a
    // stale summary, it must remain outside the published coverage.
    if !v0_fragment_scoped_repair_eligible(coverage, &physical, destinations) {
        return Ok(V0ZonedRepairOutcome::RequireFullRebuild);
    }
    let refreshed = coverage - &physical;
    match build_replacement_segments(dataset, source, raw, kept, refreshed).await? {
        Some(incoming) => Ok(V0ZonedRepairOutcome::Replaced(incoming)),
        None => Ok(V0ZonedRepairOutcome::SafeDefer),
    }
}

/// Each rewrite's destinations are fresh table fragments. Preserving valid
/// untouched zones requires neither reading old table data nor a row map.
/// Returns false only when the existing maintenance path must handle this
/// layout. An out-of-budget repair leaves its segment and history in place.
pub(super) async fn repair_v0_segment(
    dataset: &mut Dataset,
    source: &IndexMetadata,
    coverage: &RoaringBitmap,
    frag_reuse_index: &CompactFragReuseIndex,
    destinations: &RoaringBitmap,
) -> Result<bool> {
    match build_v0_segment_repair(dataset, source, coverage, frag_reuse_index, destinations).await?
    {
        V0ZonedRepairOutcome::Replaced(incoming) => {
            publish(dataset, incoming, vec![source.clone()], None).await?;
            Ok(true)
        }
        V0ZonedRepairOutcome::SafeDefer => Ok(true),
        V0ZonedRepairOutcome::RequireFullRebuild => Ok(false),
    }
}

async fn build_replacement_segments(
    dataset: &Dataset,
    source: &IndexMetadata,
    raw: Arc<dyn ScalarIndex>,
    kept: RoaringBitmap,
    refreshed: RoaringBitmap,
) -> Result<Option<Vec<IndexMetadata>>> {
    if kept.is_empty() && refreshed.is_empty() {
        return Ok(None);
    }
    let added_summary_bytes = if refreshed.is_empty() {
        0
    } else {
        let budget = Box::pin(TrainingBudget::new(
            dataset,
            source,
            raw.as_ref(),
            MAX_TRAINING_ROWS,
        ))
        .await?;
        let Some(budget) = budget.and_then(|mut budget| {
            refreshed
                .iter()
                .all(|id| budget.admit(dataset, id))
                .then_some(budget)
        }) else {
            log::debug!(
                "Zoned repair cannot bound this training scope for {}",
                source.uuid
            );
            return Ok(None);
        };
        MAX_NEW_SUMMARY_BYTES - budget.summary_bytes_left
    };
    // Retained metadata can describe a clustering scope. Keep repaired
    // descendants separate when the old segment has such annotations.
    let single_file = if source.clustering_id.is_none()
        && source.metadata.is_empty()
        && !kept.is_empty()
        && !refreshed.is_empty()
    {
        if let Some(zones) = raw.as_any().downcast_ref::<ZoneMapIndex>()
            && zones.version() == ZoneMapIndexVersion::CURRENT
        {
            Some(
                Box::pin(repair_current_zonemap(
                    dataset, source, zones, &kept, &refreshed,
                ))
                .await?,
            )
        } else if let Some(filters) = raw.as_any().downcast_ref::<BloomFilterIndex>() {
            Box::pin(repair_current_bloom_filter(
                dataset,
                source,
                filters,
                &kept,
                &refreshed,
                added_summary_bytes,
            ))
            .await?
        } else {
            None
        }
    } else {
        None
    };
    let incoming = if let Some(repaired) = single_file {
        drop(raw);
        vec![repaired]
    } else {
        let index_type = raw.index_type();
        let params = (!refreshed.is_empty())
            .then(|| raw.derive_index_params())
            .transpose()?;
        let retained = if kept.is_empty() {
            None
        } else {
            Some(retain(dataset, source, raw.as_ref(), kept).await?)
        };
        drop(raw);
        let mut incoming = Vec::new();
        if let Some(params) = params {
            incoming.push(train(dataset, source, index_type, &params, &refreshed, None).await?);
        }
        incoming.extend(retained);
        incoming
    };
    Ok(Some(incoming))
}

async fn replace_segment(
    dataset: &mut Dataset,
    source: &IndexMetadata,
    raw: Arc<dyn ScalarIndex>,
    kept: RoaringBitmap,
    refreshed: RoaringBitmap,
    tagged_snapshot: Option<&[IndexMetadata]>,
) -> Result<()> {
    let Some(incoming) = build_replacement_segments(dataset, source, raw, kept, refreshed).await?
    else {
        return Ok(());
    };
    let removed = vec![source.clone()];
    if let Some(existing) = tagged_snapshot {
        crate::index::validate_tagged_repair_coverage(dataset, existing, &incoming, &removed)
            .await?;
    }
    publish(dataset, incoming, removed, None).await
}

fn lifted_descendants(
    ledger: &FragReuseLedger,
    source: &IndexMetadata,
    provenance: &RoaringBitmap,
) -> RoaringBitmap {
    let mut descendants = RoaringBitmap::new();
    for transition in ledger.transitions() {
        let sources: RoaringBitmap = transition
            .sources()
            .iter()
            .map(|fragment| fragment.id as u32)
            .collect();
        let owes_lifted = transition.legacy_dataset_version().is_some_and(|stamp| {
            source.dataset_version <= stamp && !sources.is_disjoint(provenance)
        });
        if owes_lifted || !sources.is_disjoint(&descendants) {
            descendants -= &sources;
            descendants.extend(
                transition
                    .destinations()
                    .iter()
                    .map(|fragment| fragment.id as u32),
            );
        }
    }
    descendants
}

/// Lifted v0 records use per-segment retention, even when another file has
/// already settled every destination of the legacy rewrite.
pub(super) async fn repair_lifted_segment(
    dataset: &mut Dataset,
    source: &IndexMetadata,
    ledger: &FragReuseLedger,
    existing: &[IndexMetadata],
) -> Result<()> {
    if !existing.iter().all(index_is_usable) {
        return Ok(());
    }
    let Some(stored) = source.fragment_bitmap.as_ref() else {
        return Ok(());
    };
    let provenance = effective_provenance(ledger, stored, source.dataset_version);
    let descendants = lifted_descendants(ledger, source, &provenance);
    if descendants.is_empty() {
        return Ok(());
    }
    let Some(raw) = open_raw(dataset, source).await? else {
        return Ok(());
    };
    let physical = raw.calculate_included_frags().await?;
    let Some(mut history) = TaggedHistory::find(dataset).await? else {
        return Ok(());
    };
    let planner = history.planner(dataset).await?;
    let segments: Vec<_> = existing.iter().collect();
    planner.classify(dataset, &segments).await;
    let Some(scope) = plan_lifted_segment_scope(
        dataset,
        source,
        &segments,
        planner,
        &physical,
        &provenance,
        &descendants,
    ) else {
        return Ok(());
    };
    replace_segment(
        dataset,
        source,
        raw,
        scope.kept,
        scope.refresh,
        Some(existing),
    )
    .await
}

/// A tagged partition may take rows from several physical index segments.
/// Build a complete destination from the current table even if no individual
/// source can be physically remapped through the partition.
pub(super) async fn repair_tagged_destinations(
    dataset: &mut Dataset,
    name: &str,
    max_training_rows: u64,
) -> Result<()> {
    let Some(entry) = dataset
        .load_index_by_name(FRAG_REUSE_INDEX_NAME)
        .await?
        .filter(|meta| meta.index_version != 0)
    else {
        return Ok(());
    };
    let ledger = decode_frag_reuse_ledger(dataset, &entry).await?;
    if ledger.has_unsupported_transitions() {
        return Ok(());
    }
    let existing = load_all_indices_by_name(dataset, name).await?;
    let Some(reference) = existing.last() else {
        return Ok(());
    };
    let mut provenance = RoaringBitmap::new();
    let mut direct = RoaringBitmap::new();
    let live = dataset.fragment_bitmap();
    let empty_frags = collect_empty_fragments(dataset, Some(&ledger), None);
    if empty_frags.is_some()
        && existing
            .iter()
            .any(|segment| segment.zone_coverage_requires_verification())
    {
        lance_index::resources::admission::check_unscoped_index_build("index remap")?;
    }
    for segment in &existing {
        if !supports_repair(segment) || segment.fields != reference.fields {
            return Ok(());
        }
        let stored = segment.fragment_bitmap.as_ref().expect("verified bitmap");
        let mut physical = effective_provenance(&ledger, stored, segment.dataset_version);
        if let Some(verified) =
            verified_physical_fragments(dataset, segment, empty_frags.as_ref()).await
        {
            physical &= &verified.with_empty;
        }
        let mut live_direct = &physical & live.as_ref();
        remove_overlay_stale_frags(
            &mut live_direct,
            &dataset.manifest.fragments,
            segment,
            dataset.schema(),
        );
        direct |= live_direct;
        provenance |= physical;
    }
    let mut owed = RoaringBitmap::new();
    for transition in ledger.transitions() {
        let sources: RoaringBitmap = transition
            .sources()
            .iter()
            .map(|fragment| fragment.id as u32)
            .collect();
        if sources.is_disjoint(&provenance) {
            continue;
        }
        let destinations: RoaringBitmap = transition
            .destinations()
            .iter()
            .map(|fragment| fragment.id as u32)
            .collect();
        provenance -= &sources;
        provenance |= &destinations;
        owed -= &sources;
        if transition.legacy_dataset_version().is_none() {
            owed |= destinations;
        }
    }
    owed &= live.as_ref();
    owed -= direct;
    if owed.is_empty() {
        return Ok(());
    }

    let Some(raw) = open_raw(dataset, reference).await? else {
        return Ok(());
    };
    let Some(mut budget) = Box::pin(TrainingBudget::new(
        dataset,
        reference,
        raw.as_ref(),
        max_training_rows,
    ))
    .await?
    else {
        return Ok(());
    };
    let scope: RoaringBitmap = owed
        .into_iter()
        .filter(|id| budget.admit(dataset, *id))
        .collect();
    if scope.is_empty() {
        return Ok(());
    }
    let params = raw.derive_index_params()?;
    let index_type = raw.index_type();
    drop(raw);
    for sibling in &existing[..existing.len() - 1] {
        let Some(sibling) = open_raw(dataset, sibling).await? else {
            return Ok(());
        };
        if sibling.index_type() != index_type
            || sibling.derive_index_params()?.params != params.params
        {
            return Ok(());
        }
    }
    let incoming = vec![train(dataset, reference, index_type, &params, &scope, None).await?];
    crate::index::validate_tagged_repair_coverage(dataset, &existing, &incoming, &[]).await?;
    publish(dataset, incoming, Vec::new(), None).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{
        BinaryArray, BooleanArray, Int32Array, RecordBatch, RecordBatchIterator, StringArray,
        UInt64Array, record_batch,
    };
    use arrow_schema::{Field, Schema as ArrowSchema};
    use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
    use lance_index::scalar::bloomfilter::BLOOMFILTER_FILENAME;
    use lance_index::scalar::zonemap::ZoneMapIndexBuilderParams;

    use crate::dataset::builder::DatasetBuilder;
    use crate::dataset::index::frag_reuse::cleanup_frag_reuse_index;
    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use crate::dataset::{WriteMode, WriteParams};
    use crate::index::DatasetIndexExt;
    use crate::index::frag_reuse::load_frag_reuse_index_details;
    use crate::session::Session;

    #[test]
    fn training_budget_bounds_input_across_zones_and_concurrent_splits() {
        let mut budget =
            TrainingBudget::for_width(1_000_000, 37 + 2 * 8192, false, 8192, MAX_TRAINING_ROWS);
        assert!(!budget.admit_rows(1_000_000));
        assert!(budget.admit_rows(15_000));
        assert!(budget.admit_rows(15_000));
        assert!(!budget.admit_rows(15_000));
    }

    #[test]
    fn native_training_budget_and_worker_cost_separate_nullable_charge() {
        // Non-nullable FixedSizeBinary(128) with 1,970,000 rows fits native
        // training input (136 B/row = 267,920,000 <= 256 MiB), while
        // conservative worker sizing charges 137 B/row (269,890,000 > 256 MiB).
        let mut native =
            TrainingBudget::for_width(8192, 37 + 2 * 128, false, 128, MAX_TRAINING_ROWS);
        assert!(native.admit_rows(1_970_000));

        let worker_cost = ZonedIndexCost {
            rows_per_zone: 8192,
            bytes_per_zone: 37 + 2 * 128,
            null_bytes_per_row: 0,
            key_bytes: 128,
        };
        assert_eq!(worker_cost.input_bytes(1_970_000), 1_970_000 * 137);
        assert!(worker_cost.input_bytes(1_970_000) > MAX_TRAINING_INPUT_BYTES);
        assert_eq!(worker_cost.fragment_bytes(8193), 2 * (37 + 2 * 128));

        let nullable_cost = ZonedIndexCost {
            null_bytes_per_row: 4,
            ..worker_cost
        };
        assert_eq!(
            nullable_cost.fragment_bytes(8193),
            2 * (37 + 2 * 128) + 8193 * 4
        );
    }

    #[test]
    fn bloom_source_budget_accounts_for_compressed_bitsets() {
        let encoded_bytes = 4 * 1024 * 1024;
        let bytes_per_block = 32 * 1024 + 29;
        assert!(source_working_fits(encoded_bytes, 3_000, bytes_per_block));
        assert!(!source_working_fits(encoded_bytes, 10_000, bytes_per_block));
    }

    #[test]
    fn bloom_budget_accounts_for_mixed_writer_widths() {
        let (source, training) = bloom_filter_widths(8192, 0.001).unwrap();
        assert_eq!((source, training), (32 * 1024, 32 * 1024));
        let encoded = 220 * 1024 * 1024;
        assert!(source_working_fits(encoded, 7000, 16 * 1024 + 29));
        assert!(!source_working_fits(encoded, 7000, source + 29));
        for (items, probability) in [(128, 0.4), (8192, 0.00057), (1_000_000, 0.01)] {
            let filter = Sbbf::with_ndv_fpp(items, probability).unwrap();
            assert_eq!(
                bloom_filter_widths(items, probability).unwrap().1,
                filter.size_bytes() as u64
            );
        }
        // Repair admission rejects zero items or boundary probabilities even
        // though Sbbf::estimated_size_bytes accepts ndv == 0 and fpp == 0.0.
        assert!(bloom_filter_widths(0, 0.01).is_none());
        assert!(bloom_filter_widths(100, 0.0).is_none());
        assert!(bloom_filter_widths(100, 1.0).is_none());
        assert!(bloom_filter_widths(100, f64::NAN).is_none());
    }

    #[tokio::test]
    async fn inspect_zoned_index_checks_exact_bloom_params_and_rejects_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("bloom.lance");
        let uri = uri.to_str().unwrap();
        let batch = record_batch!(("k", Int64, [1, 2, 3, 4])).unwrap();
        let batches = || RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
        let mut dataset = Dataset::write(batches(), uri, None).await.unwrap();
        let params = serde_json::json!({"number_of_items": 512, "probability": 0.02});
        let bloom = |params: &serde_json::Value| {
            ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter).with_params(params)
        };
        dataset
            .create_index(
                &["k"],
                IndexType::BloomFilter,
                Some("bloom".into()),
                &bloom(&params),
                true,
            )
            .await
            .unwrap();
        let inspected = inspect_zoned_index(&dataset, "bloom")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(inspected.index_type, IndexType::BloomFilter);
        assert_eq!(inspected.cost.rows_per_zone, 512);
        assert_eq!(inspected.params.params, bloom(&params).params);

        // Append a second segment with a different probability (0.005) that
        // rounds to the exact same 1,024-byte SBBF width as 0.02.
        assert_eq!(
            Sbbf::estimated_size_bytes(512, 0.02).unwrap(),
            Sbbf::estimated_size_bytes(512, 0.005).unwrap()
        );
        let mut dataset = Dataset::write(
            batches(),
            uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let fragment = dataset.manifest().fragments.last().unwrap().id as u32;
        let incompatible = serde_json::json!({"number_of_items": 512, "probability": 0.005});
        let segment = dataset
            .create_index_builder(&["k"], IndexType::BloomFilter, &bloom(&incompatible))
            .name("bloom".into())
            .replace(true)
            .fragments(vec![fragment])
            .execute_uncommitted()
            .await
            .unwrap();
        dataset
            .commit_existing_index_segments("bloom", "k", vec![segment])
            .await
            .unwrap();
        assert!(
            inspect_zoned_index(&dataset, "bloom")
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn inspect_zoned_index_preserves_zonemap_use_seeds_and_checks_segment_parity() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("zonemap.lance");
        let uri = uri.to_str().unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("s", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(arrow_array::Int64Array::from_iter_values(0..8)),
                Arc::new(StringArray::from_iter_values(
                    (0..8).map(|i| format!("v{i}")),
                )),
            ],
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], schema.clone()),
            uri,
            Some(WriteParams {
                max_rows_per_file: 4,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        // Variable-width keys return None.
        dataset
            .create_index(
                &["s"],
                IndexType::ZoneMap,
                Some("s_zm".into()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        assert!(
            inspect_zoned_index(&dataset, "s_zm")
                .await
                .unwrap()
                .is_none()
        );

        let zm_params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap).with_params(
            &serde_json::json!({
                "rows_per_zone": 4,
                "use_seeds": false,
                "store_null_bitmap": false,
            }),
        );
        dataset
            .create_index(
                &["k"],
                IndexType::ZoneMap,
                Some("k_zm".into()),
                &zm_params,
                true,
            )
            .await
            .unwrap();
        let inspected = inspect_zoned_index(&dataset, "k_zm")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(inspected.index_type, IndexType::ZoneMap);
        assert_eq!(inspected.cost.rows_per_zone, 4);
        assert_eq!(inspected.cost.null_bytes_per_row, 0);
        assert_eq!(inspected.cost.key_bytes, 8);
        let parsed: ZoneMapIndexBuilderParams =
            serde_json::from_str(inspected.params.params.as_deref().unwrap()).unwrap();
        assert_eq!(parsed.rows_per_zone(), 4);
        assert!(!parsed.store_null_bitmap());
        assert!(!parsed.use_seeds_for(&DataType::Utf8));

        // Simulate legacy manifest metadata omitting `use_seeds`: must resolve to false.
        let mut indices = dataset
            .table_state
            .read_index_metadata(&dataset.manifest)
            .await
            .unwrap();
        let k_meta = indices
            .iter_mut()
            .find(|index| index.name == "k_zm")
            .unwrap();
        let mut details =
            ZoneMapIndexDetails::decode(k_meta.index_details.as_ref().unwrap().value.as_slice())
                .unwrap();
        details.use_seeds = None;
        k_meta.index_details = Some(Arc::new(prost_types::Any::from_msg(&details).unwrap()));
        crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, indices).await;
        let legacy_inspected = inspect_zoned_index(&dataset, "k_zm")
            .await
            .unwrap()
            .unwrap();
        let legacy_parsed: ZoneMapIndexBuilderParams =
            serde_json::from_str(legacy_inspected.params.params.as_deref().unwrap()).unwrap();
        assert!(!legacy_parsed.use_seeds_for(&DataType::Utf8));

        // Append a second segment with `use_seeds: true` and confirm mismatch refusal.
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let fragment = dataset.manifest().fragments.last().unwrap().id as u32;
        let seeded_params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap).with_params(
            &serde_json::json!({
                "rows_per_zone": 4,
                "use_seeds": true,
                "store_null_bitmap": false,
            }),
        );
        let segment = dataset
            .create_index_builder(&["k"], IndexType::ZoneMap, &seeded_params)
            .name("k_zm".into())
            .replace(true)
            .fragments(vec![fragment])
            .execute_uncommitted()
            .await
            .unwrap();
        dataset
            .commit_existing_index_segments("k_zm", "k", vec![segment])
            .await
            .unwrap();
        assert!(
            inspect_zoned_index(&dataset, "k_zm")
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn inspect_zoned_repair_status_admits_v0_repair_and_supports_direct_only_mode() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("repair_status.lance");
        let uri = uri.to_str().unwrap();
        let batch = record_batch!(("key", Int32, [0, 1, 2, 3, 4, 5, 6, 7])).unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            uri,
            Some(WriteParams {
                max_rows_per_file: 4,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .append(
                RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                Some(WriteParams {
                    max_rows_per_file: 2,
                    max_rows_per_group: 2,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        dataset
            .create_index(
                &["key"],
                IndexType::BloomFilter,
                Some("key_bf".into()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter),
                true,
            )
            .await
            .unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 4,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        let before_map = inspect_zoned_repair_status(&dataset, true, None)
            .await
            .unwrap();
        let before = before_map.get("key_bf").unwrap();
        assert!(before.has_work());
        assert_eq!(before.target(), Some(("key", IndexType::BloomFilter)));
        assert!(!before.covers_directly(dataset.fragments().len()));

        // Direct-only mode with resolved v0 details never admits work.
        let fri = dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .unwrap();
        let v0_details = load_frag_reuse_index_details(&dataset, &fri).await.unwrap();
        let health_only = inspect_zoned_repair_status(&dataset, false, Some(v0_details.as_ref()))
            .await
            .unwrap();
        let health = health_only.get("key_bf").unwrap();
        assert!(!health.has_work());
        assert_eq!(health.target(), None);
        assert!(!health.covers_directly(dataset.fragments().len()));

        // Repairing settles the legacy segment; no further work remains.
        Box::pin(super::super::remap_column_index(
            &mut dataset,
            &["key"],
            Some("key_bf".into()),
        ))
        .await
        .unwrap();
        let after_map = inspect_zoned_repair_status(&dataset, true, None)
            .await
            .unwrap();
        let after = after_map.get("key_bf").unwrap();
        assert!(!after.has_work());
        assert!(!after.continued_after(before));
        assert!(after.covers_directly(dataset.fragments().len()));
    }

    #[tokio::test]
    async fn inspect_zoned_index_rejects_missing_size_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("missing_size.lance");
        let uri = uri.to_str().unwrap();
        let batch = record_batch!(("k", Int64, [1, 2, 3, 4])).unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            uri,
            None,
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["k"],
                IndexType::ZoneMap,
                Some("k_zm".into()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
                true,
            )
            .await
            .unwrap();
        assert!(
            inspect_zoned_index(&dataset, "k_zm")
                .await
                .unwrap()
                .is_some()
        );

        let mut indices = dataset
            .table_state
            .read_index_metadata(&dataset.manifest)
            .await
            .unwrap();
        let k_meta = indices
            .iter_mut()
            .find(|index| index.name == "k_zm")
            .unwrap();
        k_meta.files = None;
        crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, indices).await;
        assert!(
            inspect_zoned_index(&dataset, "k_zm")
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn inspect_zoned_repair_status_admits_small_legacy_segment_beside_oversized_sibling() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("mixed_size_siblings.lance");
        let uri = uri.to_str().unwrap();
        let batch4 = record_batch!(("key", Int32, [0, 1, 2, 3])).unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch4.clone())], batch4.schema()),
            uri,
            Some(WriteParams {
                max_rows_per_file: 4,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let bf_params = ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter);
        dataset
            .create_index(
                &["key"],
                IndexType::BloomFilter,
                Some("key_bf".into()),
                &bf_params,
                true,
            )
            .await
            .unwrap();
        let base_uuid = dataset
            .load_indices_by_name("key_bf")
            .await
            .unwrap()
            .remove(0)
            .uuid;

        dataset
            .append(
                RecordBatchIterator::new([Ok(batch4.clone())], batch4.schema()),
                Some(WriteParams {
                    max_rows_per_file: 2,
                    max_rows_per_group: 2,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        let small_seg = dataset
            .create_index_builder(&["key"], IndexType::BloomFilter, &bf_params)
            .name("key_bf".into())
            .replace(true)
            .fragments(vec![1, 2])
            .execute_uncommitted()
            .await
            .unwrap();
        let small_uuid = small_seg.uuid;
        dataset
            .commit_existing_index_segments("key_bf", "key", vec![small_seg])
            .await
            .unwrap();

        // Mark the untouched base segment larger than MAX_SOURCE_INDEX_BYTES.
        let mut indices = dataset
            .table_state
            .read_index_metadata(&dataset.manifest)
            .await
            .unwrap();
        let base_meta = indices
            .iter_mut()
            .find(|index| index.uuid == base_uuid)
            .unwrap();
        base_meta.files.as_mut().unwrap()[0].size_bytes = MAX_SOURCE_INDEX_BYTES + 1;
        crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, indices).await;

        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 4,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(dataset.fragments().len(), 2);

        let before_map = inspect_zoned_repair_status(&dataset, true, None)
            .await
            .unwrap();
        let before = before_map.get("key_bf").unwrap();
        assert!(before.has_work());
        assert_eq!(before.target(), Some(("key", IndexType::BloomFilter)));
        assert!(!before.covers_directly(dataset.fragments().len()));

        // Native remap repairs only the small legacy segment while keeping the
        // oversized untouched base segment in place.
        Box::pin(super::super::remap_column_index(
            &mut dataset,
            &["key"],
            Some("key_bf".into()),
        ))
        .await
        .unwrap();
        let live_uuids: BTreeSet<Uuid> = dataset
            .load_indices_by_name("key_bf")
            .await
            .unwrap()
            .into_iter()
            .map(|seg| seg.uuid)
            .collect();
        assert!(live_uuids.contains(&base_uuid));
        assert!(!live_uuids.contains(&small_uuid));

        let after_map = inspect_zoned_repair_status(&dataset, true, None)
            .await
            .unwrap();
        let after = after_map.get("key_bf").unwrap();
        assert!(!after.has_work());
        assert!(after.covers_directly(dataset.fragments().len()));
    }

    #[tokio::test]
    async fn inspect_zoned_repair_status_verifies_damaged_v0_coverage_and_unreadable_files() {
        for (index_type, builtin) in [
            (IndexType::ZoneMap, BuiltinIndexType::ZoneMap),
            (IndexType::BloomFilter, BuiltinIndexType::BloomFilter),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let uri = dir.path().join("damaged_v0.lance");
            let uri = uri.to_str().unwrap();
            let batch4 = record_batch!(("key", Int32, [0, 1, 2, 3])).unwrap();
            let mut dataset = Dataset::write(
                RecordBatchIterator::new([Ok(batch4.clone())], batch4.schema()),
                uri,
                Some(WriteParams {
                    max_rows_per_file: 4,
                    enable_stable_row_ids: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            dataset
                .append(
                    RecordBatchIterator::new([Ok(batch4.clone())], batch4.schema()),
                    Some(WriteParams {
                        max_rows_per_file: 2,
                        max_rows_per_group: 2,
                        ..Default::default()
                    }),
                )
                .await
                .unwrap();
            dataset
                .create_index(
                    &["key"],
                    index_type,
                    Some("key_idx".into()),
                    &ScalarIndexParams::for_builtin(builtin),
                    true,
                )
                .await
                .unwrap();
            // Fragment 3 is written after index creation and never indexed.
            dataset
                .append(
                    RecordBatchIterator::new([Ok(batch4.clone())], batch4.schema()),
                    Some(WriteParams {
                        max_rows_per_file: 4,
                        ..Default::default()
                    }),
                )
                .await
                .unwrap();
            // Compact fragments 1 and 2 into fragment 4, leaving live {0, 3, 4}.
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 4,
                    defer_index_remap: true,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            let live_count = dataset.fragments().len();
            assert_eq!(live_count, 3);
            let fri = dataset
                .load_index_by_name(FRAG_REUSE_INDEX_NAME)
                .await
                .unwrap()
                .unwrap();
            let v0_details = load_frag_reuse_index_details(&dataset, &fri).await.unwrap();
            let base_indices = dataset
                .table_state
                .read_index_metadata(&dataset.manifest)
                .await
                .unwrap();

            // Sub-case A: pre-11.0 damaged update extends bitmap to unindexed fragment 3.
            // Native v0 repair declines fragment-scoped repair (`refreshed = {3, 4}` is
            // not a subset of FRI destination `{4}`) and would fall back to an unbounded
            // full rebuild, so inspection must NOT admit it for bounded repair.
            let mut update_damaged = base_indices.clone();
            let seg = update_damaged
                .iter_mut()
                .find(|index| index.name == "key_idx")
                .unwrap();
            seg.index_version = 0;
            seg.fragment_bitmap = Some(RoaringBitmap::from_iter([0, 1, 2, 3]));
            let damaged_seg = seg.clone();
            crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, update_damaged)
                .await;
            let mut cold = Dataset::open(uri).await.unwrap();
            for (admit, details) in [(true, None), (false, Some(v0_details.as_ref()))] {
                let status = inspect_zoned_repair_status(&cold, admit, details)
                    .await
                    .unwrap();
                let entry = status.get("key_idx").unwrap();
                assert_eq!(entry.direct, RoaringBitmap::from_iter([0]));
                assert!(!entry.covers_directly(live_count));
                assert!(!entry.has_work());
                assert_eq!(entry.target(), None);
            }
            let compact_fri =
                CompactFragReuseIndex::try_new(fri.uuid, v0_details.as_ref().clone()).unwrap();
            assert!(
                !Box::pin(repair_v0_segment(
                    &mut cold,
                    &damaged_seg,
                    &RoaringBitmap::from_iter([0, 3, 4]),
                    &compact_fri,
                    &RoaringBitmap::from_iter([4]),
                ))
                .await
                .unwrap()
            );

            // Sub-case B: pre-11.0 damaged eager compaction claims all live fragments {0, 3, 4}.
            let mut compact_damaged = base_indices.clone();
            let seg = compact_damaged
                .iter_mut()
                .find(|index| index.name == "key_idx")
                .unwrap();
            seg.index_version = 0;
            seg.dataset_version = dataset.version_id();
            seg.fragment_bitmap = Some(RoaringBitmap::from_iter([0, 3, 4]));
            crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, compact_damaged)
                .await;
            let cold = Dataset::open(uri).await.unwrap();
            for (admit, details) in [(true, None), (false, Some(v0_details.as_ref()))] {
                let status = inspect_zoned_repair_status(&cold, admit, details)
                    .await
                    .unwrap();
                let entry = status.get("key_idx").unwrap();
                assert_eq!(entry.direct, RoaringBitmap::from_iter([0]));
                assert!(!entry.covers_directly(live_count));
                assert!(!entry.has_work());
                assert_eq!(entry.target(), None);
            }

            // Sub-case C: unreadable v0 index file conservatively withholds direct coverage.
            let mut unreadable = base_indices.clone();
            let seg = unreadable
                .iter_mut()
                .find(|index| index.name == "key_idx")
                .unwrap();
            seg.index_version = 0;
            seg.dataset_version = dataset.version_id();
            seg.uuid = Uuid::new_v4();
            seg.fragment_bitmap = Some(RoaringBitmap::from_iter([0, 3, 4]));
            crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, unreadable).await;
            let cold = Dataset::open(uri).await.unwrap();
            for (admit, details) in [(true, None), (false, Some(v0_details.as_ref()))] {
                let status = inspect_zoned_repair_status(&cold, admit, details)
                    .await
                    .unwrap();
                let entry = status.get("key_idx").unwrap();
                assert!(entry.direct.is_empty());
                assert!(!entry.covers_directly(live_count));
                assert!(!entry.has_work());
            }

            // Sub-case D: restoring the healthy v0 manifest bitmap ({0, 1, 2}) admits
            // bounded repair and verifies that native remap scans only destination
            // fragment 4 without reading untouched fragment 0's data file.
            let mut healthy = base_indices;
            let seg = healthy
                .iter_mut()
                .find(|index| index.name == "key_idx")
                .unwrap();
            seg.index_version = 0;
            crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, healthy).await;
            let mut healthy_cold = Dataset::open(uri).await.unwrap();
            let before = inspect_zoned_repair_status(&healthy_cold, true, None)
                .await
                .unwrap();
            let before_entry = before.get("key_idx").unwrap();
            assert_eq!(before_entry.direct, RoaringBitmap::from_iter([0]));
            assert!(before_entry.has_work());
            assert_eq!(before_entry.target(), Some(("key", index_type)));

            let untouched_data = healthy_cold.get_fragment(0).unwrap().metadata().files[0]
                .path
                .clone();
            let destination_data = healthy_cold.get_fragment(4).unwrap().metadata().files[0]
                .path
                .clone();
            healthy_cold.table_state.storage.io_stats_incremental();
            Box::pin(super::super::remap_column_index(
                &mut healthy_cold,
                &["key"],
                Some("key_idx".into()),
            ))
            .await
            .unwrap();
            let io = healthy_cold.table_state.storage.io_stats_incremental();
            assert!(
                !io.requests
                    .iter()
                    .any(|request| request.path.as_ref().ends_with(&untouched_data)),
                "bounded repair must not rescan untouched fragment 0"
            );
            let scanned_destination = io
                .requests
                .iter()
                .any(|request| request.path.as_ref().ends_with(&destination_data));
            if index_type == IndexType::ZoneMap {
                // Sub-case D explicitly pins seg.index_version = 0 (legacy ZoneMap V0 != CURRENT V1),
                // so ZoneMap falls back from summary remap to destination-only fragment repair.
                assert!(
                    scanned_destination,
                    "legacy V0 ZoneMap repair must scan compacted destination fragment 4"
                );
            } else {
                assert!(
                    !scanned_destination,
                    "exact v0 BloomFilter summary remap must not scan compacted destination fragment 4"
                );
            }
            let after = inspect_zoned_repair_status(&healthy_cold, true, None)
                .await
                .unwrap();
            let after_entry = after.get("key_idx").unwrap();
            assert_eq!(after_entry.direct, RoaringBitmap::from_iter([0, 4]));
            assert!(!after_entry.has_work());
            assert!(!after_entry.covers_directly(live_count));
        }
    }

    #[tokio::test]
    async fn inspect_zoned_repair_status_rejects_named_index_when_damaged_v0_sibling_would_fallback()
     {
        for (index_type, builtin) in [
            (IndexType::ZoneMap, BuiltinIndexType::ZoneMap),
            (IndexType::BloomFilter, BuiltinIndexType::BloomFilter),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let uri = dir.path().join("mixed_damaged_healthy.lance");
            let uri = uri.to_str().unwrap();
            let batch4 = record_batch!(("key", Int32, [0, 1, 2, 3])).unwrap();
            // Fragment 0 (4 rows, untouched) + fragments 1, 2 (2 rows each).
            let mut dataset = Dataset::write(
                RecordBatchIterator::new([Ok(batch4.clone())], batch4.schema()),
                uri,
                Some(WriteParams {
                    max_rows_per_file: 4,
                    enable_stable_row_ids: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            dataset
                .append(
                    RecordBatchIterator::new([Ok(batch4.clone())], batch4.schema()),
                    Some(WriteParams {
                        max_rows_per_file: 2,
                        max_rows_per_group: 2,
                        ..Default::default()
                    }),
                )
                .await
                .unwrap();
            let params = ScalarIndexParams::for_builtin(builtin);
            // Segment A covers {0, 1, 2}.
            dataset
                .create_index(&["key"], index_type, Some("key_idx".into()), &params, true)
                .await
                .unwrap();
            let seg_a_uuid = dataset
                .load_indices_by_name("key_idx")
                .await
                .unwrap()
                .remove(0)
                .uuid;
            // Fragment 3 (4 rows, unindexed).
            dataset
                .append(
                    RecordBatchIterator::new([Ok(batch4.clone())], batch4.schema()),
                    Some(WriteParams {
                        max_rows_per_file: 4,
                        ..Default::default()
                    }),
                )
                .await
                .unwrap();
            // Fragments 4, 5 (2 rows each), covered by healthy Segment B.
            dataset
                .append(
                    RecordBatchIterator::new([Ok(batch4.clone())], batch4.schema()),
                    Some(WriteParams {
                        max_rows_per_file: 2,
                        max_rows_per_group: 2,
                        ..Default::default()
                    }),
                )
                .await
                .unwrap();
            let seg_b = dataset
                .create_index_builder(&["key"], index_type, &params)
                .name("key_idx".into())
                .replace(true)
                .fragments(vec![4, 5])
                .execute_uncommitted()
                .await
                .unwrap();
            let seg_b_uuid = seg_b.uuid;
            dataset
                .commit_existing_index_segments("key_idx", "key", vec![seg_b])
                .await
                .unwrap();

            // Compact {1, 2} -> {6} and {4, 5} -> {7}, leaving live {0, 3, 6, 7}.
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 4,
                    defer_index_remap: true,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            assert_eq!(dataset.fragments().len(), 4);

            // Corrupt Segment A to a pre-11.0 v0 stale claim including unindexed fragment 3.
            let base_indices = dataset
                .table_state
                .read_index_metadata(&dataset.manifest)
                .await
                .unwrap();
            let mut damaged_a = base_indices.clone();
            let meta_a = damaged_a
                .iter_mut()
                .find(|index| index.uuid == seg_a_uuid)
                .unwrap();
            meta_a.index_version = 0;
            meta_a.fragment_bitmap = Some(RoaringBitmap::from_iter([0, 1, 2, 3]));
            crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, damaged_a).await;

            // Whole-index admission must refuse because `remap_column_index` visits
            // both Segment A (FullRebuildOrAbort) and Segment B (BoundedRepair).
            let cold = Dataset::open(uri).await.unwrap();
            let status = inspect_zoned_repair_status(&cold, true, None)
                .await
                .unwrap();
            let entry = status.get("key_idx").unwrap();
            assert_eq!(entry.direct, RoaringBitmap::from_iter([0]));
            assert!(!entry.covers_directly(4));
            assert!(!entry.has_work());
            assert_eq!(entry.target(), None);

            // If Segment A is oversized (> MAX_SOURCE_INDEX_BYTES), `open_raw` defers
            // Segment A safely (SafeDefer) instead of falling back to an unbounded
            // rebuild, so bounded admission succeeds for healthy Segment B without
            // scanning untouched fragment 0.
            let mut oversized_a = base_indices;
            let meta_a = oversized_a
                .iter_mut()
                .find(|index| index.uuid == seg_a_uuid)
                .unwrap();
            meta_a.index_version = 0;
            meta_a.fragment_bitmap = Some(RoaringBitmap::from_iter([0, 1, 2, 3]));
            meta_a.files.as_mut().unwrap()[0].size_bytes = MAX_SOURCE_INDEX_BYTES + 1;
            crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, oversized_a)
                .await;

            let mut cold = Dataset::open(uri).await.unwrap();
            let before = inspect_zoned_repair_status(&cold, true, None)
                .await
                .unwrap();
            let before_entry = before.get("key_idx").unwrap();
            assert!(before_entry.has_work());
            assert_eq!(before_entry.target(), Some(("key", index_type)));

            let untouched_data = cold.get_fragment(0).unwrap().metadata().files[0]
                .path
                .clone();
            cold.table_state.storage.io_stats_incremental();
            Box::pin(super::super::remap_column_index(
                &mut cold,
                &["key"],
                Some("key_idx".into()),
            ))
            .await
            .unwrap();
            let io = cold.table_state.storage.io_stats_incremental();
            assert!(
                !io.requests
                    .iter()
                    .any(|request| request.path.as_ref().ends_with(&untouched_data)),
                "safe-deferred oversized Segment A must not scan untouched fragment 0"
            );
            let live_segments = cold.load_indices_by_name("key_idx").await.unwrap();
            let live_uuids: BTreeSet<Uuid> = live_segments.iter().map(|seg| seg.uuid).collect();
            assert!(live_uuids.contains(&seg_a_uuid));
            assert!(!live_uuids.contains(&seg_b_uuid));
            let repaired_b = live_segments
                .iter()
                .find(|seg| seg.uuid != seg_a_uuid)
                .expect("repaired Segment B");
            let dest_b_id = repaired_b
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .iter()
                .next()
                .expect("Segment B destination fragment");
            let dest_b_data = cold
                .get_fragment(dest_b_id as usize)
                .unwrap()
                .metadata()
                .files[0]
                .path
                .clone();
            assert!(
                !io.requests
                    .iter()
                    .any(|request| request.path.as_ref().ends_with(&dest_b_data)),
                "exact v0 summary remap must not scan healthy Segment B destination fragment"
            );
        }
    }

    #[tokio::test]
    async fn mixed_width_bloom_budget_refusal_keeps_the_segment_and_history() {
        let directory = tempfile::tempdir().unwrap();
        let uri = directory.path().to_str().unwrap();
        let data_schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "key",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            data_schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..4500))],
        )
        .unwrap();
        Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], data_schema.clone()),
            uri,
            Some(WriteParams {
                max_rows_per_file: 4500,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], data_schema),
            uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                max_rows_per_file: 2250,
                max_rows_per_group: 2250,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = ScalarIndexParams::default()
            .with_params(&serde_json::json!({"number_of_items": 8192, "probability": 0.001}));
        let mut segment = dataset
            .create_index_builder(&["key"], IndexType::BloomFilter, &params)
            .name("key_idx".into())
            .execute_uncommitted()
            .await
            .unwrap();
        segment.uuid = Uuid::new_v4();
        let store = LanceIndexStore::from_dataset_for_new(&dataset, &segment.uuid).unwrap();
        let summary_schema = Arc::new(
            ArrowSchema::new(vec![
                Field::new("fragment_id", DataType::UInt64, false),
                Field::new("zone_start", DataType::UInt64, false),
                Field::new("zone_length", DataType::UInt64, false),
                Field::new("has_null", DataType::Boolean, false),
                Field::new("bloom_filter_data", DataType::Binary, false).with_metadata(
                    HashMap::from([("lance-encoding:compression".into(), "zstd".into())]),
                ),
            ])
            .with_metadata(HashMap::from([
                ("bloomfilter_item".into(), "8192".into()),
                ("bloomfilter_probability".into(), "0.001".into()),
            ])),
        );
        let mut writer = store
            .new_index_file(BLOOMFILTER_FILENAME, summary_schema.clone())
            .await
            .unwrap();
        // Fully set filters can report false positives for every value. They
        // keep the test data compressible while exercising both legal widths.
        let bits = vec![u8::MAX; 32 * 1024];
        for fragment in dataset.fragments().iter() {
            let rows = fragment.physical_rows.unwrap();
            for start in (0..rows).step_by(64) {
                let end = (start + 64).min(rows);
                let length = end - start;
                let bitsets = BinaryArray::from_iter_values((start..end).map(|row| {
                    if fragment.id == 0 && row == 0 {
                        &bits[..16 * 1024]
                    } else {
                        bits.as_slice()
                    }
                }));
                let batch = RecordBatch::try_new(
                    summary_schema.clone(),
                    vec![
                        Arc::new(UInt64Array::from(vec![fragment.id; length])),
                        Arc::new(UInt64Array::from_iter_values(start as u64..end as u64)),
                        Arc::new(UInt64Array::from(vec![1; length])),
                        Arc::new(BooleanArray::from(vec![false; length])),
                        Arc::new(bitsets),
                    ],
                )
                .unwrap();
                writer.write_record_batch(batch).await.unwrap();
            }
        }
        let file = writer.finish().await.unwrap();
        assert!(file.size_bytes < MAX_SOURCE_INDEX_BYTES);
        assert!(source_working_fits(file.size_bytes, 9000, 16 * 1024 + 29));
        assert!(!source_working_fits(file.size_bytes, 9000, 32 * 1024 + 29));
        let uuid = segment.uuid;
        segment.files = Some(store.enrich_table_index_files(vec![file]));
        dataset
            .commit_existing_index_segments("key_idx", "key", vec![segment])
            .await
            .unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 4500,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(dataset.fragments().len(), 2);
        let history = dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(history.index_version, 0);

        Box::pin(super::super::remap_column_index(
            &mut dataset,
            &["key"],
            None,
        ))
        .await
        .unwrap();
        cleanup_frag_reuse_index(&mut dataset).await.unwrap();
        assert_eq!(
            dataset
                .load_index_by_name("key_idx")
                .await
                .unwrap()
                .unwrap()
                .uuid,
            uuid
        );
        assert_eq!(
            dataset
                .load_index_by_name(FRAG_REUSE_INDEX_NAME)
                .await
                .unwrap()
                .unwrap()
                .uuid,
            history.uuid
        );
    }

    #[test]
    fn zonemap_source_budget_accounts_for_compressed_endpoint_payloads() {
        let schema = |key: DataType| {
            Schema::try_from(&ArrowSchema::new(vec![
                Field::new("min", key.clone(), true),
                Field::new("max", key, true),
                Field::new("zone_start", DataType::UInt64, false),
            ]))
            .unwrap()
        };
        let encoded_bytes = 4 * 1024 * 1024;
        assert!(encoded_bytes < MAX_SOURCE_INDEX_BYTES);
        assert!(zonemap_source_fits(
            encoded_bytes,
            1_000,
            &schema(DataType::FixedSizeBinary(8192))
        ));
        assert!(!zonemap_source_fits(
            encoded_bytes,
            220_000,
            &schema(DataType::FixedSizeBinary(8192))
        ));
        assert!(zonemap_source_fits(
            encoded_bytes,
            220_000,
            &schema(DataType::Int64)
        ));
        assert!(!zonemap_source_fits(
            encoded_bytes,
            1,
            &schema(DataType::Utf8)
        ));
    }

    async fn write_four_int32_fragments(uri: &str, rows_per_fragment: i32) -> Dataset {
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "key",
            DataType::Int32,
            false,
        )]));
        let mut dataset = None;
        for frag in 0..4i32 {
            let start = frag * rows_per_fragment;
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int32Array::from_iter_values(
                    start..start + rows_per_fragment,
                ))],
            )
            .unwrap();
            let mode = if dataset.is_none() {
                WriteMode::Create
            } else {
                WriteMode::Append
            };
            dataset = Some(
                Dataset::write(
                    RecordBatchIterator::new([Ok(batch)], schema.clone()),
                    uri,
                    Some(WriteParams {
                        mode,
                        max_rows_per_file: rows_per_fragment as usize,
                        enable_stable_row_ids: true,
                        ..Default::default()
                    }),
                )
                .await
                .unwrap(),
            );
        }
        dataset.unwrap()
    }

    #[tokio::test]
    async fn repair_v0_exact_compaction_remaps_without_reading_data_files() {
        for index_type in [IndexType::ZoneMap, IndexType::BloomFilter] {
            let dir = tempfile::tempdir().unwrap();
            let uri = dir.path().to_str().unwrap();
            let mut dataset = write_four_int32_fragments(uri, 100).await;
            dataset
                .create_index(
                    &["key"],
                    index_type,
                    Some("key_idx".to_string()),
                    &ScalarIndexParams::default(),
                    true,
                )
                .await
                .unwrap();
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 200,
                    defer_index_remap: true,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            assert_eq!(dataset.fragments().len(), 2);

            // Cold dataset with isolated empty index_cache: remap must read zero data files
            // (neither untouched nor destination) and must not admit the opened scalar segment
            // container into dataset.index_cache.
            let mut cold = DatasetBuilder::from_uri(uri)
                .with_session(Arc::new(Session::default()))
                .load()
                .await
                .unwrap();
            let old_uuid = cold
                .load_index_by_name("key_idx")
                .await
                .unwrap()
                .unwrap()
                .uuid;
            let pre_remap = cold.clone();
            assert!(
                crate::index::scalar::cached_scalar_index_container(&pre_remap, &old_uuid)
                    .await
                    .is_none()
            );
            let data_paths: Vec<String> = cold
                .fragments()
                .iter()
                .flat_map(|f| f.files.iter().map(|df| df.path.clone()))
                .collect();
            cold.table_state.storage.io_stats_incremental();
            Box::pin(super::super::remap_column_index(
                &mut cold,
                &["key"],
                Some("key_idx".to_string()),
            ))
            .await
            .unwrap();
            let reads = cold.table_state.storage.io_stats_incremental();
            let data_reads: Vec<_> = reads
                .requests
                .iter()
                .filter(|req| data_paths.iter().any(|p| req.path.as_ref().ends_with(p)))
                .collect();
            assert!(
                data_reads.is_empty(),
                "{index_type:?}: exact v0 summary remap must not read table data files, got {data_reads:?}"
            );
            assert!(
                crate::index::scalar::cached_scalar_index_container(&pre_remap, &old_uuid)
                    .await
                    .is_none(),
                "{index_type:?}: cold summary remap must not admit opened segment into dataset.index_cache"
            );

            cleanup_frag_reuse_index(&mut cold).await.unwrap();
            let fri_meta = cold
                .load_index_by_name(FRAG_REUSE_INDEX_NAME)
                .await
                .unwrap()
                .unwrap();
            assert!(
                load_frag_reuse_index_details(&cold, &fri_meta)
                    .await
                    .unwrap()
                    .versions
                    .is_empty(),
                "{index_type:?}: FRI versions must trim to empty after exact v0 summary remap"
            );

            // Verify exact query results across both compacted fragments.
            for probe in [0, 150, 299, 399] {
                let mut scan = cold.scan();
                scan.filter(&format!("key = {probe}")).unwrap();
                let batch = scan.try_into_batch().await.unwrap();
                assert_eq!(batch.num_rows(), 1, "{index_type:?} missing key {probe}");
            }
        }
    }

    #[tokio::test]
    async fn repair_v0_hot_bloomfilter_reuses_resident_cache_without_rereading_payload() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let mut dataset = write_four_int32_fragments(uri, 500).await;
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter).with_params(
            &serde_json::json!({
                "number_of_items": 100,
                "probability": 0.0001
            }),
        );
        dataset
            .create_index(&["key"], IndexType::BloomFilter, None, &params, true)
            .await
            .unwrap();
        let before = dataset
            .load_index_by_name("key_idx")
            .await
            .unwrap()
            .unwrap();
        let before_size = before.total_size_bytes().unwrap();
        assert!(before_size > 8 * 1024, "expected non-trivial bloom payload");

        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 1000,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        // Open with an isolated session and warm dataset.index_cache by running an
        // indexed query before maintenance.
        let mut dataset = DatasetBuilder::from_uri(uri)
            .with_session(Arc::new(Session::default()))
            .load()
            .await
            .unwrap();
        let mut warm_scan = dataset.scan();
        warm_scan.filter("key = 42").unwrap();
        assert_eq!(warm_scan.try_into_batch().await.unwrap().num_rows(), 1);

        let before_uuid = before.uuid.to_string();
        let data_paths: Vec<String> = dataset
            .fragments()
            .iter()
            .flat_map(|f| f.files.iter().map(|df| df.path.clone()))
            .collect();
        dataset.table_state.storage.io_stats_incremental();
        Box::pin(super::super::remap_column_index(
            &mut dataset,
            &["key"],
            None,
        ))
        .await
        .unwrap();
        let stats = dataset.table_state.storage.io_stats_incremental();
        let data_reads: Vec<_> = stats
            .requests
            .iter()
            .filter(|req| data_paths.iter().any(|p| req.path.as_ref().ends_with(p)))
            .collect();
        assert!(
            data_reads.is_empty(),
            "hot bloom summary remap must not read data files: {data_reads:?}"
        );
        let old_bloom_get_ranges: Vec<_> = stats
            .requests
            .iter()
            .filter(|req| {
                req.method != "head"
                    && req.path.as_ref().contains(&before_uuid)
                    && req.path.as_ref().ends_with(BLOOMFILTER_FILENAME)
            })
            .collect();
        let old_bloom_reads: u64 = old_bloom_get_ranges
            .iter()
            .map(|req| {
                req.range
                    .as_ref()
                    .map(|r| r.end.saturating_sub(r.start))
                    .unwrap_or(before_size)
            })
            .sum();
        assert!(
            stats.read_bytes < before_size / 2 && old_bloom_reads < before_size / 2,
            "hot bloom summary remap must reuse resident slab instead of rereading payload \
             (total read {} B, bloom read {} B vs file size {} B; requests={:?})",
            stats.read_bytes,
            old_bloom_reads,
            before_size,
            old_bloom_get_ranges
        );

        let after = dataset
            .load_index_by_name("key_idx")
            .await
            .unwrap()
            .unwrap();
        assert_ne!(
            after.uuid, before.uuid,
            "hot bloom summary remap must publish a new segment"
        );
        cleanup_frag_reuse_index(&mut dataset).await.unwrap();
        let fri_meta = dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .unwrap();
        assert!(
            load_frag_reuse_index_details(&dataset, &fri_meta)
                .await
                .unwrap()
                .versions
                .is_empty(),
            "FRI versions must trim to empty after hot bloom summary remap"
        );
    }

    #[tokio::test]
    async fn repair_v0_inexact_zonemap_compaction_falls_back_to_destination_only_repair() {
        use arrow_array::Float64Array;

        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "key",
            DataType::Float64,
            false,
        )]));
        // Fragment 0 has 200 rows (already at target_rows_per_fragment so it stays untouched);
        // fragments 1 and 2 have 100 rows each and compact together into fragment 3.
        let batch0 = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Float64Array::from_iter_values(
                (0..200).map(|v| v as f64),
            ))],
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch0)], schema.clone()),
            uri,
            Some(WriteParams {
                mode: WriteMode::Create,
                max_rows_per_file: 200,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        for start in [200i32, 300i32] {
            let values = (start..start + 100).map(|v| {
                // Plant a NaN inside fragment 1's first zone so partial deletion
                // makes inherited ZoneMap V1 NaN counts inexact and triggers
                // fallback to destination-only fragment-scoped repair.
                if v == 225 { f64::NAN } else { v as f64 }
            });
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Float64Array::from_iter_values(values))],
            )
            .unwrap();
            dataset = Dataset::write(
                RecordBatchIterator::new([Ok(batch)], schema.clone()),
                uri,
                Some(WriteParams {
                    mode: WriteMode::Append,
                    max_rows_per_file: 100,
                    enable_stable_row_ids: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        }
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
            .with_params(&ZoneMapIndexBuilderParams::new(50));
        dataset
            .create_index(&["key"], IndexType::ZoneMap, None, &params, true)
            .await
            .unwrap();

        // Delete a subset of rows in fragment 1's NaN-bearing zone so compacting
        // fragments 1+2 produces an inexact ZoneMap V1 remap that falls back to
        // fragment-scoped repair of only the compacted destination fragment.
        dataset
            .delete("key >= 200.0 AND key < 210.0")
            .await
            .unwrap();
        let untouched_paths: Vec<String> = dataset.fragments()[0]
            .files
            .iter()
            .map(|f| f.path.clone())
            .collect();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 200,
                defer_index_remap: true,
                materialize_deletions: true,
                materialize_deletions_threshold: 0.0,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(dataset.fragments().len(), 2);

        let dest_paths: Vec<String> = dataset.fragments()[1]
            .files
            .iter()
            .map(|f| f.path.clone())
            .collect();
        dataset.table_state.storage.io_stats_incremental();
        Box::pin(super::super::remap_column_index(
            &mut dataset,
            &["key"],
            None,
        ))
        .await
        .unwrap();
        let stats = dataset.table_state.storage.io_stats_incremental();
        let untouched_reads: Vec<_> = stats
            .requests
            .iter()
            .filter(|req| {
                untouched_paths
                    .iter()
                    .any(|p| req.path.as_ref().ends_with(p))
            })
            .collect();
        assert!(
            untouched_reads.is_empty(),
            "inexact ZoneMap fallback must not read untouched fragment data: {untouched_reads:?}"
        );
        let dest_reads: Vec<_> = stats
            .requests
            .iter()
            .filter(|req| dest_paths.iter().any(|p| req.path.as_ref().ends_with(p)))
            .collect();
        assert!(
            !dest_reads.is_empty(),
            "inexact ZoneMap fallback must scan compacted destination fragment"
        );

        cleanup_frag_reuse_index(&mut dataset).await.unwrap();
        let fri_meta = dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .unwrap();
        assert!(
            load_frag_reuse_index_details(&dataset, &fri_meta)
                .await
                .unwrap()
                .versions
                .is_empty(),
            "FRI versions must trim to empty after inexact ZoneMap fallback repair"
        );
        for (probe, expected) in [(5.0, 1), (205.0, 0), (250.0, 1), (350.0, 1)] {
            let mut scan = dataset.scan();
            scan.filter(&format!("key = {probe}")).unwrap();
            let batch = scan.try_into_batch().await.unwrap();
            assert_eq!(
                batch.num_rows(),
                expected,
                "unexpected count for key {probe}"
            );
        }
    }

    #[tokio::test]
    async fn repair_v0_partial_physical_rewrite_group_falls_back_without_dropping_rows() {
        for index_type in [IndexType::BloomFilter, IndexType::ZoneMap] {
            let dir = tempfile::tempdir().unwrap();
            let uri = dir.path().to_str().unwrap();
            let schema = Arc::new(ArrowSchema::new(vec![Field::new(
                "key",
                DataType::Int32,
                false,
            )]));

            // Fragment 0 has 200 rows (untouched by target=200 compaction).
            // Fragments 1 and 2 have 100 rows each and compact into fragment 3.
            let write_range = |start: i32, end: i32, mode: WriteMode| {
                let schema = schema.clone();
                let uri = uri.to_string();
                async move {
                    let batch = RecordBatch::try_new(
                        schema.clone(),
                        vec![Arc::new(Int32Array::from_iter_values(start..end))],
                    )
                    .unwrap();
                    Dataset::write(
                        RecordBatchIterator::new([Ok(batch)], schema),
                        &uri,
                        Some(WriteParams {
                            mode,
                            max_rows_per_file: (end - start) as usize,
                            enable_stable_row_ids: true,
                            ..Default::default()
                        }),
                    )
                    .await
                    .unwrap()
                }
            };

            let _ = write_range(0, 200, WriteMode::Create).await;
            let mut dataset = write_range(200, 300, WriteMode::Append).await;
            dataset
                .create_index(
                    &["key"],
                    index_type,
                    Some("key_idx".to_string()),
                    &ScalarIndexParams::default(),
                    true,
                )
                .await
                .unwrap();

            // Append fragment 2 without indexing it, then simulate a damaged
            // legacy manifest claiming {0, 1, 2} while the physical file only
            // stores zones for {0, 1}.
            let mut dataset = write_range(300, 400, WriteMode::Append).await;
            let mut damaged = dataset
                .table_state
                .read_index_metadata(&dataset.manifest)
                .await
                .unwrap();
            let seg = damaged
                .iter_mut()
                .find(|index| index.name == "key_idx")
                .unwrap();
            seg.fragment_bitmap = Some(RoaringBitmap::from_iter([0, 1, 2]));
            crate::index::frag_reuse_reader::tests::persist_fixture(&mut dataset, damaged).await;

            let untouched_paths: Vec<String> = dataset.fragments()[0]
                .files
                .iter()
                .map(|f| f.path.clone())
                .collect();
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 200,
                    defer_index_remap: true,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            assert_eq!(dataset.fragments().len(), 2);
            let dest_paths: Vec<String> = dataset.fragments()[1]
                .files
                .iter()
                .map(|f| f.path.clone())
                .collect();

            let mut cold = DatasetBuilder::from_uri(uri)
                .with_session(Arc::new(Session::default()))
                .load()
                .await
                .unwrap();
            cold.table_state.storage.io_stats_incremental();
            Box::pin(super::super::remap_column_index(
                &mut cold,
                &["key"],
                Some("key_idx".to_string()),
            ))
            .await
            .unwrap();
            let stats = cold.table_state.storage.io_stats_incremental();
            let untouched_reads: Vec<_> = stats
                .requests
                .iter()
                .filter(|req| {
                    untouched_paths
                        .iter()
                        .any(|p| req.path.as_ref().ends_with(p))
                })
                .collect();
            assert!(
                untouched_reads.is_empty(),
                "{index_type:?}: fallback repair must keep untouched fragment 0 without reading data: {untouched_reads:?}"
            );
            let dest_reads: Vec<_> = stats
                .requests
                .iter()
                .filter(|req| dest_paths.iter().any(|p| req.path.as_ref().ends_with(p)))
                .collect();
            assert!(
                !dest_reads.is_empty(),
                "{index_type:?}: partial physical rewrite group must not claim summary remap without scanning destination fragment"
            );

            cleanup_frag_reuse_index(&mut cold).await.unwrap();
            let fri_meta = cold
                .load_index_by_name(FRAG_REUSE_INDEX_NAME)
                .await
                .unwrap()
                .unwrap();
            assert!(
                load_frag_reuse_index_details(&cold, &fri_meta)
                    .await
                    .unwrap()
                    .versions
                    .is_empty(),
                "{index_type:?}: FRI versions must trim to empty after fallback repair"
            );

            // Every row from untouched fragment 0 (0..200), indexed fragment 1
            // (200..300), and physically missing fragment 2 (300..400) must match
            // a flat scan.
            for probe in [0, 199, 200, 299, 300, 350, 399] {
                let mut indexed = cold.scan();
                indexed.filter(&format!("key = {probe}")).unwrap();
                let indexed_rows = indexed.try_into_batch().await.unwrap().num_rows();

                let mut flat = cold.scan();
                flat.use_scalar_index(false);
                flat.filter(&format!("key = {probe}")).unwrap();
                let flat_rows = flat.try_into_batch().await.unwrap().num_rows();
                assert_eq!(
                    indexed_rows, flat_rows,
                    "{index_type:?}: indexed vs flat scan mismatch for key {probe}"
                );
                assert_eq!(indexed_rows, 1, "{index_type:?}: missing key {probe}");
            }
        }
    }

    #[tokio::test]
    async fn repair_v0_translated_row_budget_rejects_oversized_summary_remap() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let mut dataset = write_four_int32_fragments(uri, 100).await;
        dataset
            .create_index(
                &["key"],
                IndexType::BloomFilter,
                Some("key_idx".to_string()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 200,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        let cold = DatasetBuilder::from_uri(uri)
            .with_session(Arc::new(Session::default()))
            .load()
            .await
            .unwrap();
        let segment = cold.load_index_by_name("key_idx").await.unwrap().unwrap();
        let fri = cold.frag_reuse_index().await.unwrap().unwrap();
        let store = LanceIndexStore::from_dataset_for_existing(&cold, &segment)
            .await
            .unwrap();
        let stored_physical = RoaringBitmap::from_iter([0, 1, 2, 3]);
        assert_eq!(
            crate::index::scalar::merge::summary_remap_translated_rows(
                &cold,
                &stored_physical,
                fri.as_ref(),
            ),
            Some(400)
        );
        // Unknown fragment IDs must fail closed.
        let with_unknown = RoaringBitmap::from_iter([0, 1, 2, 3, 999]);
        assert_eq!(
            crate::index::scalar::merge::summary_remap_translated_rows(
                &cold,
                &with_unknown,
                fri.as_ref(),
            ),
            None
        );

        let coverage = RoaringBitmap::from_iter([4, 5]);
        let destinations = RoaringBitmap::from_iter([4, 5]);
        let outcome = try_summary_remap_segment_verified(
            &cold,
            &segment,
            &coverage,
            fri.as_ref(),
            &destinations,
            &store,
            399,
            MAX_NEW_SUMMARY_BYTES,
        )
        .await
        .unwrap();
        assert!(
            matches!(outcome, SummaryRemapOutcome::FallbackToFragmentRepair),
            "segment whose stored physical rows exceed translated-row budget must fall back to fragment repair"
        );
    }

    #[tokio::test]
    async fn repair_v0_exact_zonemap_remap_above_training_row_budget() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        // 4 x 524,288 = 2,097,152 rows (> MAX_TRAINING_ROWS = 2,000,000,
        // <= MAX_SUMMARY_REMAP_TRANSLATED_ROWS = 33,554,432). Exact v0 summary
        // remap requires no training and must advance the segment without
        // reading destination data files or stalling in SafeDefer.
        let mut dataset = write_four_int32_fragments(uri, 524_288).await;
        dataset
            .create_index(
                &["key"],
                IndexType::ZoneMap,
                Some("key_idx".to_string()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 1_048_576,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(dataset.fragments().len(), 2);

        let before = dataset
            .load_index_by_name("key_idx")
            .await
            .unwrap()
            .unwrap();
        let mut cold = DatasetBuilder::from_uri(uri)
            .with_session(Arc::new(Session::default()))
            .load()
            .await
            .unwrap();
        let data_paths: Vec<String> = cold
            .fragments()
            .iter()
            .flat_map(|f| f.files.iter().map(|df| df.path.clone()))
            .collect();
        let cache_size_before = cold.index_cache.size().await;
        let cache_bytes_before = cold.index_cache.size_bytes().await;
        cold.table_state.storage.io_stats_incremental();
        let status = inspect_zoned_repair_status(&cold, true, None)
            .await
            .unwrap();
        assert_eq!(
            cold.index_cache.size().await,
            cache_size_before,
            "cold inspect_zoned_repair_status must not admit FRI or ZoneMap entries into dataset.index_cache"
        );
        assert_eq!(
            cold.index_cache.size_bytes().await,
            cache_bytes_before,
            "cold inspect_zoned_repair_status must not grow dataset.index_cache bytes"
        );
        assert!(
            crate::index::scalar::cached_scalar_index_container(&cold, &before.uuid)
                .await
                .is_none(),
            "cold inspect_zoned_repair_status must not admit ZoneMap container into dataset.index_cache"
        );
        let entry = status.get("key_idx").unwrap();
        assert!(
            entry.has_work(),
            "inspect_zoned_repair_status must admit exact v0 ZoneMap summary remap above MAX_TRAINING_ROWS"
        );
        assert_eq!(entry.target(), Some(("key", IndexType::ZoneMap)));
        Box::pin(super::super::remap_column_index(
            &mut cold,
            &["key"],
            Some("key_idx".to_string()),
        ))
        .await
        .unwrap();
        let reads = cold.table_state.storage.io_stats_incremental();
        let data_reads: Vec<_> = reads
            .requests
            .iter()
            .filter(|req| data_paths.iter().any(|p| req.path.as_ref().ends_with(p)))
            .collect();
        assert!(
            data_reads.is_empty(),
            "exact v0 ZoneMap summary remap above MAX_TRAINING_ROWS must not read destination data files: {data_reads:?}"
        );

        let after = cold.load_index_by_name("key_idx").await.unwrap().unwrap();
        assert_ne!(
            after.uuid, before.uuid,
            "exact v0 ZoneMap summary remap above MAX_TRAINING_ROWS must advance segment instead of returning SafeDefer"
        );
        assert_eq!(
            after.fragment_bitmap,
            Some(RoaringBitmap::from_iter([4, 5])),
            "remapped ZoneMap segment must cover compacted destinations [4, 5]"
        );

        cleanup_frag_reuse_index(&mut cold).await.unwrap();
        let fri_meta = cold
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .unwrap();
        assert!(
            load_frag_reuse_index_details(&cold, &fri_meta)
                .await
                .unwrap()
                .versions
                .is_empty(),
            "FRI history must trim to empty after >MAX_TRAINING_ROWS exact v0 summary remap"
        );
        let indexed = cold
            .scan()
            .filter("key = 1048576")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let flat = cold
            .scan()
            .filter("key = 1048576")
            .unwrap()
            .use_scalar_index(false)
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(indexed.num_rows(), 1);
        assert_eq!(indexed, flat);
    }

    #[tokio::test]
    async fn inspect_zoned_repair_status_defers_inexact_zonemap_above_training_row_budget() {
        use arrow_array::Float64Array;

        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "key",
            DataType::Float64,
            false,
        )]));
        // 4 x 524,288 = 2,097,152 rows (> MAX_TRAINING_ROWS = 2,000,000).
        // Plant a NaN inside fragment 0's first zone and delete one row in that
        // zone before compacting so ZoneMap V1 summary remap is inexact and
        // fallback training exceeds MAX_TRAINING_ROWS. Both inspection and
        // execution must safely defer without reading data files.
        let mut dataset = None;
        for frag in 0..4u32 {
            let start = frag as usize * 524_288;
            let values =
                (start..start + 524_288).map(|v| if v == 10 { f64::NAN } else { v as f64 });
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Float64Array::from_iter_values(values))],
            )
            .unwrap();
            let mode = if frag == 0 {
                WriteMode::Create
            } else {
                WriteMode::Append
            };
            dataset = Some(
                Dataset::write(
                    RecordBatchIterator::new([Ok(batch)], schema.clone()),
                    uri,
                    Some(WriteParams {
                        mode,
                        max_rows_per_file: 524_288,
                        enable_stable_row_ids: true,
                        ..Default::default()
                    }),
                )
                .await
                .unwrap(),
            );
        }
        let mut dataset = dataset.unwrap();
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
            .with_params(&ZoneMapIndexBuilderParams::new(65_536));
        dataset
            .create_index(
                &["key"],
                IndexType::ZoneMap,
                Some("key_idx".to_string()),
                &params,
                true,
            )
            .await
            .unwrap();
        dataset.delete("key = 0.0").await.unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 1_048_575,
                defer_index_remap: true,
                materialize_deletions: true,
                materialize_deletions_threshold: 0.0,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(dataset.fragments().len(), 2);
        assert_eq!(dataset.count_rows(None).await.unwrap(), 2_097_151);

        let before = dataset
            .load_index_by_name("key_idx")
            .await
            .unwrap()
            .unwrap();
        let mut cold = DatasetBuilder::from_uri(uri)
            .with_session(Arc::new(Session::default()))
            .load()
            .await
            .unwrap();
        let data_paths: Vec<String> = cold
            .fragments()
            .iter()
            .flat_map(|f| f.files.iter().map(|df| df.path.clone()))
            .collect();
        let cache_size_before = cold.index_cache.size().await;
        let cache_bytes_before = cold.index_cache.size_bytes().await;
        cold.table_state.storage.io_stats_incremental();
        let status = inspect_zoned_repair_status(&cold, true, None)
            .await
            .unwrap();
        assert_eq!(
            cold.index_cache.size().await,
            cache_size_before,
            "cold inspect_zoned_repair_status must not admit FRI or ZoneMap entries on inexact deferral"
        );
        assert_eq!(
            cold.index_cache.size_bytes().await,
            cache_bytes_before,
            "cold inspect_zoned_repair_status must not grow dataset.index_cache bytes on inexact deferral"
        );
        assert!(
            crate::index::scalar::cached_scalar_index_container(&cold, &before.uuid)
                .await
                .is_none(),
            "cold inspect_zoned_repair_status must not admit ZoneMap container on inexact deferral"
        );
        let entry = status.get("key_idx").unwrap();
        assert!(
            !entry.has_work(),
            "inexact >MAX_TRAINING_ROWS ZoneMap compaction must not be admitted by inspect_zoned_repair_status"
        );
        assert_eq!(entry.target(), None);

        Box::pin(super::super::remap_column_index(
            &mut cold,
            &["key"],
            Some("key_idx".to_string()),
        ))
        .await
        .unwrap();
        let reads = cold.table_state.storage.io_stats_incremental();
        let data_reads: Vec<_> = reads
            .requests
            .iter()
            .filter(|req| data_paths.iter().any(|p| req.path.as_ref().ends_with(p)))
            .collect();
        assert!(
            data_reads.is_empty(),
            "deferred inexact >MAX_TRAINING_ROWS ZoneMap repair must not read destination data files: {data_reads:?}"
        );
        let after = cold.load_index_by_name("key_idx").await.unwrap().unwrap();
        assert_eq!(after.uuid, before.uuid);
    }

    #[tokio::test]
    async fn repair_v0_bloom_filter_split_destinations_rejects_oversized_summary_remap() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "key",
            DataType::Int32,
            false,
        )]));
        // Single fragment of 400 rows with a coarse 2,097,152-row Bloom zone
        // (~4-8 MiB SBBF per block). Deleting 10% and compacting into 10-row
        // fragments produces 36 destination fragments whose cloned filter
        // payloads exceed MAX_NEW_SUMMARY_BYTES (128 MiB) while keeping row
        // counts well below MAX_TRAINING_ROWS and MAX_SUMMARY_REMAP_TRANSLATED_ROWS.
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..400))],
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            uri,
            Some(WriteParams {
                mode: WriteMode::Create,
                max_rows_per_file: 400,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter).with_params(
            &serde_json::json!({
                "number_of_items": 2_097_152u64,
                "probability": 0.00057f64,
            }),
        );
        dataset
            .create_index(
                &["key"],
                IndexType::BloomFilter,
                Some("key_idx".to_string()),
                &params,
                true,
            )
            .await
            .unwrap();
        let before_uuid = dataset
            .load_index_by_name("key_idx")
            .await
            .unwrap()
            .unwrap()
            .uuid;

        dataset.delete("key < 40").await.unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 10,
                materialize_deletions: true,
                materialize_deletions_threshold: 0.01,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert!(
            dataset.fragments().len() >= 36,
            "expected coarse zone to split into >= 36 destination fragments, got {}",
            dataset.fragments().len()
        );

        let mut cold = DatasetBuilder::from_uri(uri)
            .with_session(Arc::new(Session::default()))
            .load()
            .await
            .unwrap();

        // 1. Inspection planner classifies this split expansion as SafeDefer.
        let statuses = inspect_zoned_repair_status(&cold, true, None)
            .await
            .unwrap();
        let status = statuses.get("key_idx").expect("key_idx status");
        assert!(
            !status.has_work(),
            "inspection planner must classify oversized BloomFilter split as SafeDefer"
        );

        // 2. Both verified repair and catch-up summary remap reject expansion
        //    before cloning SBBFs across destination fragments.
        let segment = cold.load_index_by_name("key_idx").await.unwrap().unwrap();
        let fri = cold.frag_reuse_index().await.unwrap().unwrap();
        let store = open_budgeted_source_store(&cold, &segment)
            .await
            .unwrap()
            .expect("single-block source segment fits source budget");
        let coverage = cold.fragment_bitmap().as_ref().clone();
        let outcome = try_summary_remap_segment_verified(
            &cold,
            &segment,
            &coverage,
            fri.as_ref(),
            &coverage,
            store.as_ref(),
            MAX_SUMMARY_REMAP_TRANSLATED_ROWS,
            MAX_NEW_SUMMARY_BYTES,
        )
        .await
        .unwrap();
        assert!(
            matches!(outcome, SummaryRemapOutcome::FallbackToFragmentRepair),
            "verified summary remap must reject BloomFilter destination expansion above budget"
        );

        let catchup = crate::index::scalar::merge::try_summary_remap_segment(
            &cold,
            &segment,
            &coverage,
            fri.as_ref(),
            false,
        )
        .await
        .unwrap();
        assert!(
            catchup.is_none(),
            "catch-up try_summary_remap_segment must enforce the same BloomFilter expansion budget"
        );

        // 3. `optimize_indices()` deferred catch-up preserves SafeDefer: zero
        //    destination data scans, unchanged segment UUID/coverage, FRI
        //    history retained in place, and exact indexed vs flat parity.
        let dest_paths: Vec<String> = cold
            .fragments()
            .iter()
            .flat_map(|frag| frag.files.iter().map(|f| f.path.clone()))
            .collect();
        let before_bitmap = segment.fragment_bitmap.clone();
        cold.table_state.storage.io_stats_incremental();
        cold.optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        let opt_stats = cold.table_state.storage.io_stats_incremental();
        let opt_dest_reads: Vec<_> = opt_stats
            .requests
            .iter()
            .filter(|req| dest_paths.iter().any(|p| req.path.as_ref().ends_with(p)))
            .collect();
        assert!(
            opt_dest_reads.is_empty(),
            "optimize_indices() catch-up must preserve SafeDefer without scanning destination fragments: {opt_dest_reads:?}"
        );
        let after_opt = cold.load_index_by_name("key_idx").await.unwrap().unwrap();
        assert_eq!(
            after_opt.uuid, before_uuid,
            "optimize_indices() catch-up must keep oversized BloomFilter split deferred in place"
        );
        assert_eq!(
            after_opt.fragment_bitmap, before_bitmap,
            "optimize_indices() catch-up must preserve unchanged segment coverage on SafeDefer"
        );
        let fri_after_opt = cold
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .unwrap();
        assert!(
            !load_frag_reuse_index_details(&cold, &fri_after_opt)
                .await
                .unwrap()
                .versions
                .is_empty(),
            "optimize_indices() SafeDefer must retain FRI history for the deferred segment"
        );

        // 4. Direct `remap_column_index()` also defers cleanly in place.
        cold.table_state.storage.io_stats_incremental();
        Box::pin(super::super::remap_column_index(
            &mut cold,
            &["key"],
            Some("key_idx".to_string()),
        ))
        .await
        .unwrap();
        let stats = cold.table_state.storage.io_stats_incremental();
        let dest_reads: Vec<_> = stats
            .requests
            .iter()
            .filter(|req| dest_paths.iter().any(|p| req.path.as_ref().ends_with(p)))
            .collect();
        assert!(
            dest_reads.is_empty(),
            "SafeDefer segment must not scan destination fragments: {dest_reads:?}"
        );
        let after_remap = cold.load_index_by_name("key_idx").await.unwrap().unwrap();
        assert_eq!(
            after_remap.uuid, before_uuid,
            "oversized BloomFilter split must remain deferred in place"
        );
        assert_eq!(
            after_remap.fragment_bitmap, before_bitmap,
            "remap_column_index() must preserve unchanged segment coverage on SafeDefer"
        );

        // 5. Appending a new unindexed fragment and running default or merge
        //    `optimize_indices()` must safely defer the oversized v0 segment
        //    (zero compacted-destination scans, unchanged UUID/coverage, FRI
        //    retained) while indexing the appended fragment into its own delta
        //    segment instead of aborting with NotSupported or rebuilding.
        let append_schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "key",
            DataType::Int32,
            false,
        )]));
        let append_batch = RecordBatch::try_new(
            append_schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(1000..1010))],
        )
        .unwrap();
        cold.append(
            RecordBatchIterator::new([Ok(append_batch)], append_schema),
            Some(WriteParams {
                mode: WriteMode::Append,
                max_rows_per_file: 10,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let appended_frag_id = cold.fragments().last().expect("appended fragment").id as u32;

        cold.table_state.storage.io_stats_incremental();
        cold.optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        let append_opt_stats = cold.table_state.storage.io_stats_incremental();
        let append_dest_reads: Vec<_> = append_opt_stats
            .requests
            .iter()
            .filter(|req| dest_paths.iter().any(|p| req.path.as_ref().ends_with(p)))
            .collect();
        assert!(
            append_dest_reads.is_empty(),
            "optimize_indices() with unindexed append must not scan deferred destination fragments: {append_dest_reads:?}"
        );
        let segments_after_append = load_all_indices_by_name(&cold, "key_idx").await.unwrap();
        assert_eq!(
            segments_after_append.len(),
            2,
            "expected deferred v0 segment plus fresh delta segment for appended fragment"
        );
        let deferred_seg = segments_after_append
            .iter()
            .find(|s| s.uuid == before_uuid)
            .expect("deferred v0 segment must stay untouched");
        assert_eq!(deferred_seg.fragment_bitmap, before_bitmap);
        let delta_seg = segments_after_append
            .iter()
            .find(|s| s.uuid != before_uuid)
            .expect("fresh delta segment for appended fragment");
        assert_eq!(
            delta_seg.fragment_bitmap,
            Some(RoaringBitmap::from_iter([appended_frag_id])),
            "fresh delta segment must cover only the newly appended fragment"
        );
        let fri_after_append = cold
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .unwrap();
        assert!(
            !load_frag_reuse_index_details(&cold, &fri_after_append)
                .await
                .unwrap()
                .versions
                .is_empty(),
            "FRI history must stay retained for the deferred segment after delta append"
        );

        // Repeat default and explicit 2-segment merge optimize: both must stay
        // clean no-ops without aborting or rescanning destination fragments.
        let version_before_noop = cold.manifest.version;
        cold.table_state.storage.io_stats_incremental();
        cold.optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        cold.optimize_indices(&OptimizeOptions::merge(2))
            .await
            .unwrap();
        let noop_stats = cold.table_state.storage.io_stats_incremental();
        let noop_dest_reads: Vec<_> = noop_stats
            .requests
            .iter()
            .filter(|req| dest_paths.iter().any(|p| req.path.as_ref().ends_with(p)))
            .collect();
        assert!(
            noop_dest_reads.is_empty(),
            "repeated optimize_indices() must not scan deferred destination fragments: {noop_dest_reads:?}"
        );
        assert_eq!(
            cold.manifest.version, version_before_noop,
            "repeated default and merge(2) optimize_indices() must be no-ops"
        );

        // 6. Queries through deferred segment + FRI + delta segment match flat scans.
        for probe in [0, 39, 40, 200, 399, 500, 1000, 1009, 1010] {
            let mut indexed = cold.scan();
            indexed.filter(&format!("key = {probe}")).unwrap();
            let indexed_rows = indexed.try_into_batch().await.unwrap().num_rows();

            let mut flat = cold.scan();
            flat.use_scalar_index(false);
            flat.filter(&format!("key = {probe}")).unwrap();
            let flat_rows = flat.try_into_batch().await.unwrap().num_rows();
            assert_eq!(indexed_rows, flat_rows, "mismatch for key {probe}");
        }
    }
}
