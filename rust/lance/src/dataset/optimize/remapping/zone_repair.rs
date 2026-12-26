// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Physical repair of fragment-scoped ZoneMap and BloomFilter summaries.

use std::{collections::HashMap, sync::Arc};

use arrow_schema::DataType;
use datafusion::physical_plan::SendableRecordBatchStream;
use lance_core::cache::LanceCache;
use lance_core::datatypes::Schema;
use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use lance_index::optimize::OptimizeOptions;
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
    CreatedIndex, IndexStore, ScalarIndex, ScalarIndexParams, TrainingCriteria, TrainingOrdering,
};
use lance_index::{Index, IndexType};
use lance_table::format::overlay::staleness::remove_overlay_stale_frags;
use lance_table::format::{IndexDetailsType, IndexMetadata};
use lance_table::system_index::frag_reuse::ledger::FragReuseLedger;
use roaring::RoaringBitmap;
use uuid::Uuid;

use crate::dataset::CommitBuilder;
use crate::dataset::index::LanceIndexStoreExt;
use crate::dataset::transaction::{Operation, TransactionBuilder};
use crate::index::DatasetIndexExt;
use crate::index::frag_reuse::{TaggedHistory, decode_frag_reuse_ledger};
use crate::index::loading::load_all_indices_by_name;
use crate::index::optimize::OptimizeIndexTask;
use crate::index::scalar::{
    SCALAR_INDEX_PLUGIN_REGISTRY, TrainingRows, TrainingScanOptions, scan_training_data,
};
use crate::index::segment::index_is_usable;
use crate::{Dataset, Error, Result};

use super::effective_provenance;

// Keep one pass small enough for an index worker. A fragment is indivisible.
pub(super) const MAX_TRAINING_ROWS: u64 = 2_000_000;
const MAX_SOURCE_INDEX_BYTES: u64 = 256 * 1024 * 1024;
const MAX_SOURCE_WORKING_BYTES: u64 = 1024 * 1024 * 1024;
const MAX_NEW_SUMMARY_BYTES: u64 = 128 * 1024 * 1024;
const MAX_TRAINING_INPUT_BYTES: u64 = 256 * 1024 * 1024;

pub(super) fn supports_repair(segment: &IndexMetadata) -> bool {
    segment.covering_fields.is_empty()
        && segment.fields.len() == 1
        && segment.local_fragment_aliases.is_empty()
        && segment.fragment_bitmap.is_some()
        && matches!(
            segment
                .index_details
                .as_ref()
                .and_then(|details| IndexDetailsType::from_url(&details.type_url)),
            Some(IndexDetailsType::ZoneMap | IndexDetailsType::BloomFilter)
        )
        && index_is_usable(segment)
}

async fn open_raw(
    dataset: &Dataset,
    segment: &IndexMetadata,
) -> Result<Option<Arc<dyn ScalarIndex>>> {
    if !supports_repair(segment) {
        return Ok(None);
    }
    let Some(encoded_bytes) = segment
        .total_size_bytes()
        .filter(|bytes| *bytes <= MAX_SOURCE_INDEX_BYTES)
    else {
        return Ok(None);
    };
    // The generic remapper checks process admission before source reads.
    lance_index::resources::admission::check_unscoped_index_build("index remap")?;
    let details = segment
        .index_details
        .as_deref()
        .expect("validated index details");
    let plugin = SCALAR_INDEX_PLUGIN_REGISTRY.get_plugin_by_details(details)?;
    let store = LanceIndexStore::from_dataset_for_existing(dataset, segment).await?;
    let fits = match IndexDetailsType::from_url(&details.type_url) {
        Some(IndexDetailsType::ZoneMap) => {
            // Inspect the schema and row count before decoding the endpoints.
            let reader = store.open_index_file(ZONEMAP_INDEX_FILENAME).await?;
            zonemap_source_fits(encoded_bytes, reader.num_rows() as u64, reader.schema())
        }
        Some(IndexDetailsType::BloomFilter) => {
            let summary = read_bloomfilter_scan_summary(&store).await?;
            // The loader opens a lazy handle. Retaining its summary can
            // materialize the blocks if the streaming merge cannot run.
            summary.num_blocks == 0
                || bloom_filter_geometry(&summary).is_some_and(|geometry| {
                    source_working_fits(
                        encoded_bytes,
                        summary.num_blocks,
                        29 + geometry.source_bytes,
                    )
                })
        }
        _ => false,
    };
    if !fits {
        return Ok(None);
    }
    let raw = plugin
        .load_index(
            Arc::new(store),
            details,
            segment.index_version as u32,
            None,
            &LanceCache::no_cache(),
        )
        .await?;
    Ok(Some(raw))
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

struct BloomFilterGeometry {
    rows_per_zone: u64,
    source_bytes: u64,
    training_bytes: u64,
}

fn bloom_filter_geometry(summary: &BloomFilterScanSummary) -> Option<BloomFilterGeometry> {
    let rows_per_zone = summary.expected_items_per_block.filter(|rows| *rows > 0)?;
    let probability = summary.target_false_positive_probability?;
    let (source_bytes, training_bytes) = bloom_filter_widths(rows_per_zone, probability)?;
    Some(BloomFilterGeometry {
        rows_per_zone,
        source_bytes,
        training_bytes,
    })
}

fn bloom_filter_widths(rows_per_zone: u64, probability: f64) -> Option<(u64, u64)> {
    if rows_per_zone == 0 || !(0.0 < probability && probability < 1.0) {
        return None;
    }
    let training = 1 << bloom_filter_log2_bytes(rows_per_zone, probability);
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

// Match the current Sbbf sizing calculation without allocating a filter.
fn bloom_filter_log2_bytes(items: u64, probability: f64) -> u32 {
    let (mut low, mut high) = (0, 64);
    while high > low + 1 {
        let midpoint = (low + high) / 2;
        let bits = (1u64 << midpoint) as f64 * 8.0;
        let false_positive_rate = if items as f64 / bits > 2.0 {
            1.0
        } else {
            let lambda = 256.0 / (bits / items as f64);
            let log_lambda = lambda.ln();
            (0..750)
                .rev()
                .map(|count| {
                    let log_probability =
                        f64::from(count) * log_lambda - lambda - libm::lgamma(f64::from(count + 1));
                    let log_collision = 8.0 * (1.0 - (1.0f64 - 1.0 / 32.0).powi(count)).ln();
                    (log_probability + log_collision).exp()
                })
                .sum::<f64>()
                .min(1.0)
        };
        if false_positive_rate <= probability {
            high = midpoint;
        } else {
            low = midpoint;
        }
    }
    high.clamp(5, 27)
}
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
        let (rows_per_zone, bytes_per_zone) =
            if let Some(zones) = raw.as_any().downcast_ref::<ZoneMapIndex>() {
                let count = raw.statistics()?["num_zones"].as_u64().unwrap_or(1).max(1);
                let observed = reference.total_size_bytes().unwrap_or(0).div_ceil(count);
                // Three address fields, three counters, and endpoint validity.
                (zones.rows_per_zone(), (37 + 2 * key_bytes).max(observed))
            } else {
                let store = LanceIndexStore::from_dataset_for_existing(dataset, reference).await?;
                let summary = read_bloomfilter_scan_summary(&store).await?;
                let Some(geometry) = bloom_filter_geometry(&summary) else {
                    return Ok(None);
                };
                (geometry.rows_per_zone, 29 + geometry.training_bytes)
            };
        Ok((rows_per_zone > 0).then(|| {
            Self::for_width(
                rows_per_zone,
                bytes_per_zone,
                field.nullable,
                key_bytes,
                max_rows,
            )
        }))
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
        let summary_bytes = rows
            .div_ceil(self.rows_per_zone)
            .saturating_mul(self.bytes_per_zone)
            .saturating_add(rows.saturating_mul(if self.nullable { 4 } else { 0 }));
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
    pub(crate) async fn commit(
        self,
        dataset: &mut Dataset,
        options: &OptimizeOptions,
    ) -> Result<()> {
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

/// Try the combined publication only after the ordinary planner has produced
/// a single, unbounded append task with a definite scope.
pub async fn stage_zonemap_repair_and_append(
    dataset: &Dataset,
    indices: &[IndexMetadata],
    task: &OptimizeIndexTask,
    options: &OptimizeOptions,
) -> Result<Option<StagedZonemapRepairAndAppend>> {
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
            project_zonemap_coverage(&ledger, physical.clone(), source.dataset_version)
        else {
            return Ok(None);
        };
        let Some((stored, _)) = project_zonemap_coverage(
            &ledger,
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
        let Some(source_budget) =
            TrainingBudget::new(dataset, source, raw.as_ref(), MAX_TRAINING_ROWS).await?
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

    let mut incoming = Vec::with_capacity(repairs.len() + 1);
    let mut removed = Vec::with_capacity(repairs.len());
    let stage = "repair_zonemap";
    options
        .progress
        .stage_start(stage, Some(repairs.len() as u64), "segments")
        .await?;
    for scope in repairs {
        let raw = open_raw(dataset, scope.source)
            .await?
            .ok_or_else(|| Error::internal("ZoneMap source no longer fits the staged repair"))?;
        let zones = raw
            .as_any()
            .downcast_ref::<ZoneMapIndex>()
            .ok_or_else(|| Error::internal("ZoneMap source changed type during staging"))?;
        incoming.push(
            repair_current_zonemap(dataset, scope.source, zones, &scope.kept, &scope.refreshed)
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
            &params,
            &append,
            Some(options.progress.clone()),
        )
        .await?,
    );
    Ok(Some(StagedZonemapRepairAndAppend {
        read_version: dataset.version_id(),
        incoming,
        removed,
    }))
}

/// Each rewrite's destinations are fresh table fragments. Preserving valid
/// untouched zones requires neither reading old table data nor a row map.
/// Returns false only when the existing maintenance path must handle this
/// layout. An out-of-budget repair leaves its segment and history in place.
pub(super) async fn repair_v0_segment(
    dataset: &mut Dataset,
    source: &IndexMetadata,
    coverage: &RoaringBitmap,
    destinations: &RoaringBitmap,
) -> Result<bool> {
    let Some(raw) = open_raw(dataset, source).await? else {
        return Ok(true);
    };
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
    let refreshed = coverage - &physical;
    if !refreshed.is_subset(destinations) {
        return Ok(false);
    }
    replace_segment(dataset, source, raw, kept, refreshed, None).await?;
    Ok(true)
}

async fn replace_segment(
    dataset: &mut Dataset,
    source: &IndexMetadata,
    raw: Arc<dyn ScalarIndex>,
    kept: RoaringBitmap,
    refreshed: RoaringBitmap,
    tagged_snapshot: Option<&[IndexMetadata]>,
) -> Result<()> {
    if kept.is_empty() && refreshed.is_empty() {
        return Ok(());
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
            return Ok(());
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
    let mut kept = &physical & &provenance & dataset.fragment_bitmap().as_ref();
    remove_overlay_stale_frags(
        &mut kept,
        &dataset.manifest.fragments,
        source,
        dataset.schema(),
    );

    let Some(mut history) = TaggedHistory::find(dataset).await? else {
        return Ok(());
    };
    let planner = history.planner(dataset).await?;
    let segments: Vec<_> = existing.iter().collect();
    planner.classify(dataset, &segments).await;
    if segments
        .iter()
        .any(|segment| planner.exclusion(segment).is_some())
    {
        return Ok(());
    }
    let coverage = |segments: &[&IndexMetadata]| {
        planner
            .coverage(segments)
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
    let refresh = coverage(&segments) - sibling_coverage - &kept;
    // Only descendants of the legacy rewrite may need a table scan. Leave
    // unrelated lineage in place if replacing this source would lose it.
    if !refresh.is_subset(&descendants) {
        return Ok(());
    }
    replace_segment(dataset, source, raw, kept, refresh, Some(existing)).await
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
        .load_index_by_name(lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME)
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
    for segment in &existing {
        if !supports_repair(segment) || segment.fields != reference.fields {
            return Ok(());
        }
        let stored = segment.fragment_bitmap.as_ref().expect("verified bitmap");
        let physical = effective_provenance(&ledger, stored, segment.dataset_version);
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
        BinaryArray, BooleanArray, Int32Array, RecordBatch, RecordBatchIterator, UInt64Array,
    };
    use arrow_schema::{Field, Schema as ArrowSchema};
    use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
    use lance_index::scalar::bloomfilter::BLOOMFILTER_FILENAME;

    use crate::dataset::index::frag_reuse::cleanup_frag_reuse_index;
    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use crate::dataset::{WriteMode, WriteParams};
    use crate::index::DatasetIndexExt;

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
            let filter =
                lance_core::utils::bloomfilter::sbbf::Sbbf::with_ndv_fpp(items, probability)
                    .unwrap();
            assert_eq!(
                bloom_filter_widths(items, probability).unwrap().1,
                filter.size_bytes() as u64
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
}
