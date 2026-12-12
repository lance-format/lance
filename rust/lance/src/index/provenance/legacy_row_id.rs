// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Query-time provenance verification and row-level staleness extraction for
//! legacy row-ID-domain scalar/FTS indexes on stable-row-ID (SRID) tables.
//!
//! Historical Lance Core 12 (`v12.0.0`) and Core 14 (`v14.0.3`) writers ran
//! `assign_row_ids` before `collect_pure_rewrite_row_update_frags_ids`, causing
//! Spark `MERGE INTO` (`Operation::Update(RewriteRows)`) to register newly
//! inserted fragments into `fragment_bitmap` of every `can_follow_stable_row_ids`
//! index. Legacy Spark `UPDATE` writers also passed an empty
//! `fields_for_preserving_frag_bitmap`, silently preserving coverage even when
//! an indexed column was modified. Eager compaction (`Operation::Rewrite`) then
//! carried those false claims forward into compacted fragments while preserving
//! exact per-row `created_at_version_meta` and `last_updated_at_version_meta`
//! RLE sequences.
//!
//! This module verifies legacy row-ID-domain segments lazily and caches results
//! per dataset snapshot:
//! - Healthy v1/v2+ address-domain indexes and non-SRID tables are skipped in O(1).
//! - Healthy unmutated legacy v0 indexes pass on inline manifest metadata alone
//!   with zero storage I/O.
//! - Suspect fragments recover legitimate Core 12/14 `min()` merge watermarks
//!   (capped at `tx.read_version`, never `V_pub - 1`) and healthy unrelated-column
//!   updates when retained history proves them safe.
//! - Unverified / 100%-stale / >25%-stale / legacy-FTS-stale fragments are
//!   withdrawn from query coverage (without mutating `load_indices()`).
//! - Bounded partially stale scalar fragments (`0 < stale <= 25%`) remain in
//!   coverage and expose exact physical stale offsets to `IndexVisibility` and
//!   `LookupIndex` so indexed reads stay fast while returning 100% exact results.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use futures::future::BoxFuture;
use lance_core::FieldId;
use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use lance_table::format::overlay::DataOverlayFile;
use lance_table::format::overlay::staleness::field_affects_index;
use lance_table::format::{
    Fragment, IndexMetadata, RowDatasetVersionMeta, RowDatasetVersionSequence,
};
use lance_table::system_index::is_system_index;
use lance_table::transaction::action::Action;
use roaring::RoaringBitmap;
use tokio::sync::{Mutex, OnceCell};
use uuid::Uuid;

use crate::dataset::transaction::{Operation, Transaction, UpdateMode};
use crate::index::DatasetIndexExt;
use crate::index::segment::{
    index_is_usable, segment_has_inverted_details, segment_has_vector_details,
};
use crate::io::deletion::read_dataset_deletion_file;
use crate::{Dataset, Error, Result};

use super::fts::local_build_version;
use super::row_id_moves::rewrite_rows_source_fragment_ids;

const MAX_PUBLICATION_SCAN: usize = 64;
const MAX_HISTORY_CHECK: u64 = 64;
const MAX_SAFE_UPDATE_LOOKUPS: usize = 64;
const MAX_DIRECT_UNSAFE_PROBES: usize = 16;
const MAX_PREDECESSOR_SAFE_PROBES: usize = 16;

pub(crate) type LegacyRowIdIndexStaleness = HashMap<Uuid, LegacyRowIdSegmentStaleness>;

#[derive(Default, Debug, Clone)]
pub(crate) struct LegacyRowIdSegmentStaleness {
    /// Fragments withdrawn from query-time coverage (100% stale, >25% stale,
    /// missing/spilled/truncated version metadata, or unverified).
    pub(crate) withdrawn_fragments: RoaringBitmap,
    /// Covered fragments with bounded partial staleness (0 < stale <= 25% of
    /// physical_rows, complete inline version metadata). Maps fragment_id ->
    /// exact stale physical row offsets for `IndexVisibility` / `overlay_block`
    /// and `LookupIndex`. Empty for legacy Inverted v0..v3 (whose stale
    /// fragments go into `withdrawn_fragments`).
    pub(crate) stale_rows: HashMap<u32, RoaringBitmap>,
    /// Whether this segment has positive evidence of real index corruption
    /// (rows created after the segment's watermark inside a claimed fragment,
    /// or a verified unsafe mutation in `(watermark, last_updated_at]`), as
    /// opposed to purely conservative query fallback from an exhausted history
    /// budget, pruned transaction history, or missing inline row lineage.
    ///
    /// Automatic 0-new-row `optimize_indices()` rebuilds only fire when
    /// `confirmed_damaged` is `true`, so unverified healthy legacy segments do
    /// not unnecessarily upgrade to the row-address domain and fence older
    /// Spark writers (`FLAG_ROW_ADDR_INDICES`).
    pub(crate) confirmed_damaged: bool,
}

impl LegacyRowIdSegmentStaleness {
    pub(crate) fn is_clean(&self) -> bool {
        self.withdrawn_fragments.is_empty() && self.stale_rows.is_empty()
    }
}

type GroupStaleness = Arc<OnceCell<Arc<LegacyRowIdIndexStaleness>>>;

/// Snapshot-scoped cache of legacy row-ID-domain scalar/FTS staleness per
/// logical index name. Unrelated indexes never block on each other's reads.
#[derive(Default)]
pub(crate) struct LegacyRowIdCoverageCache {
    groups: Mutex<HashMap<String, GroupStaleness>>,
}

/// Whether a segment is a legacy row-ID-domain non-vector index whose coverage
/// requires verification on stable-row-ID tables.
///
/// Address-domain v1/v2+ segments return `false` in O(1) via
/// `!index.can_follow_stable_row_ids()`.
pub(crate) fn legacy_row_id_coverage_requires_verification(index: &IndexMetadata) -> bool {
    index_is_usable(index)
        && !is_system_index(index)
        && !segment_has_vector_details(index)
        && index.can_follow_stable_row_ids()
        && index
            .fragment_bitmap
            .as_ref()
            .is_some_and(|bitmap| !bitmap.is_empty())
}

/// Zero-I/O manifest-only check for whether a legacy row-ID segment has any
/// claimed fragment that cannot be proven clean from inline version metadata
/// alone. Used by `ScalarIndexPlanning::MetadataOnly` and metadata-only stats.
pub(crate) async fn legacy_row_id_has_suspect_fragments(
    dataset: &Dataset,
    index: &IndexMetadata,
) -> Result<bool> {
    if !dataset.manifest.uses_stable_row_ids()
        || !legacy_row_id_coverage_requires_verification(index)
    {
        return Ok(false);
    }
    let live = dataset.load_fragment_bitmap().await?;
    let Some(claimed) = index.effective_fragment_bitmap(&live) else {
        return Ok(false);
    };
    if claimed.is_empty() {
        return Ok(false);
    }
    let Some(build_version) = local_build_version(dataset, index) else {
        return Ok(true);
    };
    let fragments = dataset.load_all_fragments().await?;
    Ok(claimed.iter().any(|id| {
        fragments
            .binary_search_by_key(&u64::from(id), |fragment| fragment.id)
            .is_ok_and(|pos| !fragment_is_clean_at_watermark(&fragments[pos], build_version))
    }))
}

impl Dataset {
    /// Cached per-segment staleness for a named legacy row-ID index on this
    /// snapshot. Returns an empty map immediately on non-SRID tables or when no
    /// segment matches [`legacy_row_id_coverage_requires_verification`].
    pub(crate) async fn legacy_row_id_scalar_staleness(
        &self,
        name: &str,
    ) -> Result<Arc<LegacyRowIdIndexStaleness>> {
        if !self.manifest.uses_stable_row_ids() {
            return Ok(Arc::default());
        }
        let base = self
            .staged_indices
            .as_ref()
            .map_or(self, |staged| staged.base.as_ref());
        let cell = {
            let mut groups = base.legacy_row_id_coverage.groups.lock().await;
            if let Some(cell) = groups.get(name) {
                cell.clone()
            } else {
                groups.entry(name.to_owned()).or_default().clone()
            }
        };
        cell.get_or_try_init(|| async {
            Box::pin(compute_legacy_row_id_staleness(base, name))
                .await
                .map(Arc::new)
        })
        .await
        .cloned()
    }

    async fn apply_legacy_row_id_withdrawals_inner(
        &self,
        segments: &mut [IndexMetadata],
        confirmed_only: bool,
    ) -> Result<RoaringBitmap> {
        let mut withdrawn = RoaringBitmap::new();
        if !self.manifest.uses_stable_row_ids() {
            return Ok(withdrawn);
        }
        for segment in segments {
            if !legacy_row_id_coverage_requires_verification(segment) {
                continue;
            }
            let staleness = self.legacy_row_id_scalar_staleness(&segment.name).await?;
            if let Some(seg_staleness) = staleness.get(&segment.uuid)
                && (!confirmed_only || seg_staleness.confirmed_damaged)
                && !seg_staleness.withdrawn_fragments.is_empty()
                && let Some(coverage) = &mut segment.fragment_bitmap
            {
                withdrawn |= &*coverage & &seg_staleness.withdrawn_fragments;
                *coverage -= &seg_staleness.withdrawn_fragments;
            }
        }
        Ok(withdrawn)
    }

    /// Subtract query-time withdrawn fragments from any eligible legacy
    /// row-ID-domain segment in `segments` and return the union of removed
    /// fragment IDs. Does not mutate cached `load_indices()` listings.
    pub(crate) async fn apply_legacy_row_id_withdrawals(
        &self,
        segments: &mut [IndexMetadata],
    ) -> Result<RoaringBitmap> {
        self.apply_legacy_row_id_withdrawals_inner(segments, false)
            .await
    }

    /// Subtract withdrawn fragments ONLY for legacy row-ID-domain segments with
    /// positive evidence of damage (`confirmed_damaged`), so maintenance
    /// planning (`OptimizeOptions::merge(1)`, etc.) never converts healthy or
    /// unverified v0 segments into bit-18 address-domain segments.
    pub(crate) async fn apply_confirmed_legacy_row_id_withdrawals(
        &self,
        segments: &mut [IndexMetadata],
    ) -> Result<RoaringBitmap> {
        self.apply_legacy_row_id_withdrawals_inner(segments, true)
            .await
    }

    /// Return the subset of `segments` that are legacy row-ID-domain segments
    /// with positive evidence of index damage (`confirmed_damaged`), eligible
    /// for automatic 0-new-row `optimize_indices()` repair.
    pub(crate) async fn legacy_row_id_stale_segments<'a>(
        &self,
        name: &str,
        segments: &[&'a IndexMetadata],
    ) -> Result<Vec<&'a IndexMetadata>> {
        if !self.manifest.uses_stable_row_ids()
            || !segments
                .iter()
                .any(|segment| legacy_row_id_coverage_requires_verification(segment))
        {
            return Ok(Vec::new());
        }
        let staleness = self.legacy_row_id_scalar_staleness(name).await?;
        Ok(segments
            .iter()
            .copied()
            .filter(|segment| {
                legacy_row_id_coverage_requires_verification(segment)
                    && staleness
                        .get(&segment.uuid)
                        .is_some_and(|seg_staleness| seg_staleness.confirmed_damaged)
            })
            .collect())
    }
}

fn load_complete_inline_versions(
    meta: &Option<RowDatasetVersionMeta>,
    physical_rows: usize,
) -> Option<RowDatasetVersionSequence> {
    let Some(meta @ RowDatasetVersionMeta::Inline(_)) = meta else {
        return None;
    };
    let sequence = meta.load_sequence().ok()?;
    (sequence.len() == physical_rows as u64).then_some(sequence)
}

fn fragment_is_clean_at_watermark(fragment: &Fragment, watermark: u64) -> bool {
    let Some(physical_rows) = fragment.physical_rows else {
        return false;
    };
    if physical_rows == 0 {
        return true;
    }
    let (Some(created), Some(updated)) = (
        load_complete_inline_versions(&fragment.created_at_version_meta, physical_rows),
        load_complete_inline_versions(&fragment.last_updated_at_version_meta, physical_rows),
    ) else {
        return false;
    };
    created.runs.iter().all(|run| run.version() <= watermark)
        && updated.runs.iter().all(|run| run.version() <= watermark)
}

struct HistoryLookupCache {
    transactions: HashMap<u64, Option<Transaction>>,
    snapshots: HashMap<u64, Option<Dataset>>,
}

impl HistoryLookupCache {
    fn new() -> Self {
        Self {
            transactions: HashMap::new(),
            snapshots: HashMap::new(),
        }
    }

    async fn read_transaction(
        &mut self,
        dataset: &Dataset,
        version: u64,
    ) -> Result<Option<&Transaction>> {
        if let Entry::Vacant(entry) = self.transactions.entry(version) {
            let tx = match dataset.read_transaction_by_version(version).await {
                Ok(tx) => tx,
                Err(error) if is_missing_history_error(&error) => None,
                Err(error) => return Err(error),
            };
            entry.insert(tx);
        }
        Ok(self.transactions.get(&version).and_then(Option::as_ref))
    }

    async fn checkout_snapshot(
        &mut self,
        dataset: &Dataset,
        version: u64,
    ) -> Result<Option<&Dataset>> {
        if let Entry::Vacant(entry) = self.snapshots.entry(version) {
            let snapshot = match dataset.checkout_version(version).await {
                Ok(ds) => Some(ds),
                Err(error) if is_missing_history_error(&error) => None,
                Err(error) => return Err(error),
            };
            entry.insert(snapshot);
        }
        Ok(self.snapshots.get(&version).and_then(Option::as_ref))
    }
}

fn is_missing_history_error(error: &Error) -> bool {
    matches!(
        error.find_root(),
        Error::NotFound { .. } | Error::DatasetNotFound { .. } | Error::VersionNotFound { .. }
    )
}

fn field_list_affects_index(
    field_ids: &[FieldId],
    index: &IndexMetadata,
    dataset_schema: &lance_core::datatypes::Schema,
    prev_schema: Option<&lance_core::datatypes::Schema>,
) -> bool {
    if index.fields.is_empty() {
        return true;
    }
    field_ids.iter().any(|&fid| {
        if !fid.is_schema() {
            return true;
        }
        if field_affects_index(fid, &index.fields, dataset_schema) {
            return true;
        }
        prev_schema.is_some_and(|schema| field_affects_index(fid, &index.fields, schema))
    })
}

async fn merge_affects_index(
    prev_dataset: &Dataset,
    next_fragments: &[Fragment],
    next_schema: &lance_core::datatypes::Schema,
    index: &IndexMetadata,
    require_no_new_fragments: bool,
) -> Result<bool> {
    if index.fields.is_empty() {
        return Ok(true);
    }
    let prev_schema = prev_dataset.schema();
    // Every indexed field must survive unchanged in schema.
    for &indexed_fid in &index.fields {
        let (Some(prev_field), Some(next_field)) = (
            prev_schema.field_by_id(indexed_fid),
            next_schema.field_by_id(indexed_fid),
        ) else {
            return Ok(true);
        };
        if prev_field.data_type() != next_field.data_type() {
            return Ok(true);
        }
    }
    let prev_fragments = prev_dataset.load_all_fragments().await?;
    let prev_frags_by_id: HashMap<u64, &Fragment> = prev_fragments
        .iter()
        .map(|fragment| (fragment.id, fragment))
        .collect();
    if require_no_new_fragments
        && (next_fragments.len() != prev_frags_by_id.len()
            || next_fragments
                .iter()
                .any(|fragment| !prev_frags_by_id.contains_key(&fragment.id)))
    {
        return Ok(true);
    }

    // Check that for every pre-existing fragment present in `next_fragments`,
    // the physical data files storing any field affecting `index` are unchanged.
    for next_frag in next_fragments {
        if let Some(prev_frag) = prev_frags_by_id.get(&next_frag.id)
            && affecting_files(prev_frag, prev_schema, index)
                != affecting_files(next_frag, next_schema, index)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

type AffectingFileFingerprint<'a> = (Option<u32>, &'a str, Vec<(FieldId, Option<i32>)>, u32, u32);

fn affecting_files<'a>(
    fragment: &'a Fragment,
    schema: &lance_core::datatypes::Schema,
    index: &IndexMetadata,
) -> Vec<AffectingFileFingerprint<'a>> {
    let mut files: Vec<AffectingFileFingerprint<'a>> = fragment
        .files
        .iter()
        .filter_map(|file| {
            let matching: Vec<(FieldId, Option<i32>)> = file
                .fields
                .iter()
                .enumerate()
                .filter(|&(_, &fid)| field_affects_index(fid, &index.fields, schema))
                .map(|(pos, &fid)| (fid, file.column_indices.get(pos).copied()))
                .collect();
            if matching.is_empty() {
                None
            } else {
                Some((
                    file.base_id,
                    file.path.as_str(),
                    matching,
                    file.file_major_version,
                    file.file_minor_version,
                ))
            }
        })
        .collect();
    files.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    files
}

/// Whether commit `version` strictly inside `(build_version, V_pub)` is proven
/// unable to introduce unindexed rows or stale values into `segment`'s coverage.
async fn is_step4_history_commit_clean(
    dataset: &Dataset,
    segment: &IndexMetadata,
    version: u64,
    tx: &Transaction,
    cache: &mut HistoryLookupCache,
) -> Result<bool> {
    match &tx.operation {
        Operation::Append { .. }
        | Operation::Delete { .. }
        | Operation::CreateIndex { .. }
        | Operation::Rewrite { .. }
        | Operation::UpdateConfig { .. }
        | Operation::ReserveFragments { .. }
        | Operation::Clone { .. }
        | Operation::UpdateBases { .. }
        | Operation::UpdateMemWalState { .. } => Ok(true),
        Operation::DataReplacement {
            data_change: false, ..
        } => Ok(true),
        Operation::DataReplacement {
            replacements,
            data_change: true,
        } => {
            if segment.fields.is_empty() {
                return Ok(false);
            }
            let prev_schema = if version > 0 {
                cache
                    .checkout_snapshot(dataset, version - 1)
                    .await?
                    .map(|ds| ds.schema().clone())
            } else {
                None
            };
            let touches_index = replacements.iter().any(|group| {
                group.1.fields.iter().any(|&fid| {
                    field_affects_index(fid, &segment.fields, dataset.schema())
                        || prev_schema
                            .as_ref()
                            .is_some_and(|schema| field_affects_index(fid, &segment.fields, schema))
                })
            });
            Ok(!touches_index)
        }
        // NEVER admit RewriteRows with `!new_fragments.is_empty()` in Step 4:
        // Core 12/14 ran `assign_row_ids` before collecting pure rewrite frags,
        // so newly inserted rows in `new_fragments` could falsely enter
        // `fragment_bitmap`. Genuine unrelated-column rewritten rows have
        // `c_ver <= build_version` and are still exonerated by Step 5 + Step 6.
        // Also require `fields_modified` disjoint from `segment.fields` since
        // proto3 decodes pre-UpdateMode horizontal updates as RewriteRows.
        Operation::Update {
            update_mode: None | Some(UpdateMode::RewriteRows),
            new_fragments,
            fields_modified,
            ..
        } => {
            if !new_fragments.is_empty() {
                return Ok(false);
            }
            let prev_schema = if version > 0 {
                cache
                    .checkout_snapshot(dataset, version - 1)
                    .await?
                    .map(|ds| ds.schema().clone())
            } else {
                None
            };
            Ok(!field_list_affects_index(
                fields_modified,
                segment,
                dataset.schema(),
                prev_schema.as_ref(),
            ))
        }
        Operation::Update {
            update_mode: Some(UpdateMode::RewriteColumns),
            new_fragments,
            fields_for_preserving_frag_bitmap,
            fields_modified,
            ..
        } => {
            if !new_fragments.is_empty() || fields_modified.is_empty() {
                return Ok(false);
            }
            let prev_schema = if version > 0 {
                cache
                    .checkout_snapshot(dataset, version - 1)
                    .await?
                    .map(|ds| ds.schema().clone())
            } else {
                None
            };
            Ok(!field_list_affects_index(
                fields_modified,
                segment,
                dataset.schema(),
                prev_schema.as_ref(),
            ) && !field_list_affects_index(
                fields_for_preserving_frag_bitmap,
                segment,
                dataset.schema(),
                prev_schema.as_ref(),
            ))
        }
        Operation::Merge {
            fragments, schema, ..
        } => {
            if version == 0 {
                return Ok(false);
            }
            let Some(prev) = cache.checkout_snapshot(dataset, version - 1).await? else {
                return Ok(false);
            };
            Ok(!merge_affects_index(prev, fragments, schema, segment, true).await?)
        }
        Operation::Project { schema, .. } => {
            if version == 0 {
                return Ok(false);
            }
            let Some(prev) = cache.checkout_snapshot(dataset, version - 1).await? else {
                return Ok(false);
            };
            Ok(project_preserves_index(prev.schema(), schema, segment))
        }
        Operation::Overwrite { .. }
        | Operation::Restore { .. }
        | Operation::DataOverlay { .. }
        | Operation::CompositeOperation(_)
        | Operation::Unknown { .. } => Ok(false),
    }
}

fn project_preserves_index(
    prev_schema: &lance_core::datatypes::Schema,
    next_schema: &lance_core::datatypes::Schema,
    segment: &IndexMetadata,
) -> bool {
    if segment.fields.is_empty() {
        return false;
    }
    segment.fields.iter().all(|&indexed_fid| {
        let (Some(prev_field), Some(next_field)) = (
            prev_schema.field_by_id(indexed_fid),
            next_schema.field_by_id(indexed_fid),
        ) else {
            return false;
        };
        prev_field.data_type() == next_field.data_type()
    })
}

fn overlays_affect_index<'a>(
    overlays: impl IntoIterator<Item = &'a DataOverlayFile>,
    segment: &IndexMetadata,
    dataset_schema: &lance_core::datatypes::Schema,
    prev_schema: Option<&lance_core::datatypes::Schema>,
) -> bool {
    if segment.fields.is_empty() {
        return true;
    }
    overlays.into_iter().any(|overlay| {
        overlay.data_file.fields.iter().any(|&fid| {
            fid.is_schema()
                && (field_affects_index(fid, &segment.fields, dataset_schema)
                    || prev_schema
                        .is_some_and(|schema| field_affects_index(fid, &segment.fields, schema)))
        })
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step5VersionClass {
    /// Proven unrelated-column `Update` / `Merge` that cannot alter `segment`'s
    /// indexed values on existing rows (`c_ver <= watermark`). Safe to keep
    /// walking AND safe to exonerate rows stamped with `last_updated_at == v`,
    /// provided no earlier indexed-field `DataOverlay` could have been
    /// materialized into a rewritten fragment.
    SafeUnrelatedUpdate,
    /// `DataOverlay` commit whose overlaid fields do not affect `segment`.
    /// Appends overlay files without moving rows or altering indexed columns.
    SafeUnrelatedOverlay,
    /// `DataOverlay` commit touching at least one field affecting `segment`.
    /// Does not modify base files or move rows; rows stamped at `v` are
    /// natively masked by Lance's overlay staleness / FTS stats subtraction so
    /// long as the live fragment still carries a live (non-tombstoned) overlay
    /// with `committed_version == v` covering those physical offsets.
    LiveDataOverlay,
    /// Non-updating commit (`Append`, `Delete`, `CreateIndex`, unrelated
    /// `Project`, etc.) that cannot alter `segment`'s indexed values or strip
    /// `fragment.overlays`.
    SafeNonUpdating,
    /// `Operation::Rewrite` (compaction): does not alter `segment`'s indexed
    /// values on its own, so safe to walk past before any indexed
    /// `DataOverlay`, but materializes/strips `fragment.overlays` so stops the
    /// walk once an indexed `DataOverlay` has been seen.
    Rewrite,
    /// History is missing/pruned or the commit is an operation whose safety
    /// could not be proven (`Restore`, `Overwrite`, legacy Spark `RewriteRows`
    /// updates with empty field lists, `Unknown`, non-overlay
    /// `CompositeOperation`, unverified `Project`/`Update`/`Merge`). Stops the
    /// prefix walk so reads fail closed conservatively, WITHOUT providing
    /// positive evidence of indexed-value damage for automatic repair.
    Unverified,
    /// Commit whose read transaction positively proves an indexed-value
    /// mutation (`fields_modified` / `fields_for_preserving_frag_bitmap`
    /// explicitly naming an indexed field, `DataReplacement(data_change=true)`
    /// touching an indexed field, or `Merge` changing indexed data files/types).
    /// Stops the prefix walk immediately AND records `v` as confirmed damaging
    /// for live rows in claimed fragments whose `last_updated_at == v`.
    ConfirmedDamaging,
}

/// Classify commit `version` for Step 5 prefix-monotonic safe-update proof.
async fn classify_step5_version(
    dataset: &Dataset,
    segment: &IndexMetadata,
    version: u64,
    cache: &mut HistoryLookupCache,
) -> Result<Step5VersionClass> {
    let Some(tx) = cache.read_transaction(dataset, version).await?.cloned() else {
        return Ok(Step5VersionClass::Unverified);
    };
    match &tx.operation {
        Operation::Append { .. }
        | Operation::Delete { .. }
        | Operation::CreateIndex { .. }
        | Operation::UpdateConfig { .. }
        | Operation::ReserveFragments { .. }
        | Operation::Clone { .. }
        | Operation::UpdateBases { .. }
        | Operation::UpdateMemWalState { .. }
        | Operation::DataReplacement {
            data_change: false, ..
        } => Ok(Step5VersionClass::SafeNonUpdating),
        Operation::Rewrite { .. } => Ok(Step5VersionClass::Rewrite),
        Operation::Project { schema, .. } => {
            if version == 0 {
                return Ok(Step5VersionClass::Unverified);
            }
            let Some(prev) = cache.checkout_snapshot(dataset, version - 1).await? else {
                return Ok(Step5VersionClass::Unverified);
            };
            Ok(if project_preserves_index(prev.schema(), schema, segment) {
                Step5VersionClass::SafeNonUpdating
            } else {
                Step5VersionClass::Unverified
            })
        }
        Operation::DataOverlay { groups } => {
            let prev_schema = if version > 0 {
                cache
                    .checkout_snapshot(dataset, version - 1)
                    .await?
                    .map(|ds| ds.schema().clone())
            } else {
                None
            };
            let affects = overlays_affect_index(
                groups.iter().flat_map(|group| group.overlays.iter()),
                segment,
                dataset.schema(),
                prev_schema.as_ref(),
            );
            Ok(if affects {
                Step5VersionClass::LiveDataOverlay
            } else {
                Step5VersionClass::SafeUnrelatedOverlay
            })
        }
        Operation::CompositeOperation(composite) => {
            let mut add_overlays = Vec::new();
            for action in composite.iter_actions() {
                let Action::AddOverlays(add) = action else {
                    return Ok(Step5VersionClass::Unverified);
                };
                add_overlays.push(add);
            }
            if add_overlays.is_empty() {
                return Ok(Step5VersionClass::SafeNonUpdating);
            }
            let prev_schema = if version > 0 {
                cache
                    .checkout_snapshot(dataset, version - 1)
                    .await?
                    .map(|ds| ds.schema().clone())
            } else {
                None
            };
            let affects = overlays_affect_index(
                add_overlays.iter().flat_map(|add| add.overlays().iter()),
                segment,
                dataset.schema(),
                prev_schema.as_ref(),
            );
            Ok(if affects {
                Step5VersionClass::LiveDataOverlay
            } else {
                Step5VersionClass::SafeUnrelatedOverlay
            })
        }
        Operation::DataReplacement {
            replacements,
            data_change: true,
        } => {
            if segment.fields.is_empty() {
                return Ok(Step5VersionClass::Unverified);
            }
            let prev_schema = if version > 0 {
                cache
                    .checkout_snapshot(dataset, version - 1)
                    .await?
                    .map(|ds| ds.schema().clone())
            } else {
                None
            };
            let touches_index = replacements.iter().any(|group| {
                group.1.fields.iter().any(|&fid| {
                    field_affects_index(fid, &segment.fields, dataset.schema())
                        || prev_schema
                            .as_ref()
                            .is_some_and(|schema| field_affects_index(fid, &segment.fields, schema))
                })
            });
            Ok(if touches_index {
                Step5VersionClass::ConfirmedDamaging
            } else {
                Step5VersionClass::SafeNonUpdating
            })
        }
        Operation::Update {
            update_mode: None | Some(UpdateMode::RewriteRows),
            fields_for_preserving_frag_bitmap,
            fields_modified,
            ..
        } => {
            let prev_schema = if version > 0 {
                cache
                    .checkout_snapshot(dataset, version - 1)
                    .await?
                    .map(|ds| ds.schema().clone())
            } else {
                None
            };
            let affects = field_list_affects_index(
                fields_for_preserving_frag_bitmap,
                segment,
                dataset.schema(),
                prev_schema.as_ref(),
            ) || field_list_affects_index(
                fields_modified,
                segment,
                dataset.schema(),
                prev_schema.as_ref(),
            );
            if affects {
                return Ok(Step5VersionClass::ConfirmedDamaging);
            }
            if fields_for_preserving_frag_bitmap.is_empty() {
                // Legacy Spark 0.8.0/0.9.0 position-delta UPDATE statements omit both
                // `fields_modified` and `fields_for_preserving_frag_bitmap`
                // even for unrelated-column updates. Fail closed on reads
                // without declaring positive indexed-column damage (avoiding
                // an unnecessary bit-18 writer fence against active Spark
                // writers).
                return Ok(Step5VersionClass::Unverified);
            }
            Ok(Step5VersionClass::SafeUnrelatedUpdate)
        }
        Operation::Update {
            update_mode: Some(UpdateMode::RewriteColumns),
            new_fragments,
            fields_for_preserving_frag_bitmap,
            fields_modified,
            ..
        } => {
            let prev_schema = if version > 0 {
                cache
                    .checkout_snapshot(dataset, version - 1)
                    .await?
                    .map(|ds| ds.schema().clone())
            } else {
                None
            };
            let affects = field_list_affects_index(
                fields_modified,
                segment,
                dataset.schema(),
                prev_schema.as_ref(),
            ) || field_list_affects_index(
                fields_for_preserving_frag_bitmap,
                segment,
                dataset.schema(),
                prev_schema.as_ref(),
            );
            if affects {
                return Ok(Step5VersionClass::ConfirmedDamaging);
            }
            if !new_fragments.is_empty() || fields_modified.is_empty() {
                return Ok(Step5VersionClass::Unverified);
            }
            Ok(Step5VersionClass::SafeUnrelatedUpdate)
        }
        Operation::Merge {
            fragments, schema, ..
        } => {
            if version == 0 {
                return Ok(Step5VersionClass::Unverified);
            }
            let Some(prev) = cache.checkout_snapshot(dataset, version - 1).await? else {
                return Ok(Step5VersionClass::Unverified);
            };
            Ok(
                if !merge_affects_index(prev, fragments, schema, segment, false).await? {
                    Step5VersionClass::SafeUnrelatedUpdate
                } else {
                    Step5VersionClass::ConfirmedDamaging
                },
            )
        }
        _ => Ok(Step5VersionClass::Unverified),
    }
}

struct RecoveredWatermark {
    segment_watermark: u64,
    /// Uncompacted fragments freshly scanned at `V_pub` that retain
    /// `pub_watermark` (`tx.read_version`) even when `(build_version, V_pub)`
    /// could not be proven globally clean.
    freshly_scanned_pub_watermark: Option<(u64, RoaringBitmap)>,
    /// Upper-bound creation version above which `c_ver > confirmed_damage_watermark`
    /// is positive evidence of false `fragment_bitmap` coverage for automatic
    /// repair. Set to `u64::MAX` whenever the publication watermark could not
    /// be resolved from retained history (e.g. a healthy Core 12 `min()` merge
    /// whose publication fell outside `MAX_PUBLICATION_SCAN`), so queries still
    /// fail closed without needlessly rebuilding healthy legacy indexes.
    confirmed_damage_watermark: u64,
}

async fn recover_min_merge_watermark(
    dataset: &Dataset,
    segment: &IndexMetadata,
    build_version: u64,
    has_v0_fri: bool,
    cache: &mut HistoryLookupCache,
) -> Result<RecoveredWatermark> {
    let unresolved = RecoveredWatermark {
        segment_watermark: build_version,
        freshly_scanned_pub_watermark: None,
        confirmed_damage_watermark: u64::MAX,
    };
    let resolved_exact = RecoveredWatermark {
        segment_watermark: build_version,
        freshly_scanned_pub_watermark: None,
        confirmed_damage_watermark: build_version,
    };
    let current_version = dataset.manifest.version;
    if build_version >= current_version {
        return Ok(resolved_exact);
    }

    // Fast check: if `segment.uuid` was published directly at `build_version + 1`
    // with `read_version == build_version`, it was not a Core 12/14 `min()` merge.
    if let Some(tx) = cache.read_transaction(dataset, build_version + 1).await?
        && tx.read_version == build_version
        && let Operation::CreateIndex { new_indices, .. } = &tx.operation
        && new_indices.iter().any(|idx| idx.uuid == segment.uuid)
    {
        return Ok(resolved_exact);
    }

    // Search backward from `current_version` down to `build_version + 1` for
    // the CreateIndex commit `V_pub` that published `segment.uuid`.
    let mut found: Option<(u64, u64, RoaringBitmap)> = None;
    let mut scanned = 0usize;
    let mut v = current_version;
    while v > build_version && scanned < MAX_PUBLICATION_SCAN {
        scanned += 1;
        if let Some(tx) = cache.read_transaction(dataset, v).await?
            && let Operation::CreateIndex {
                new_indices,
                removed_indices,
            } = &tx.operation
            && let Some(published) = new_indices.iter().find(|idx| idx.uuid == segment.uuid)
        {
            if tx.read_version < build_version || tx.read_version >= v {
                return Ok(unresolved);
            }
            let mut n_pub = published.fragment_bitmap.clone().unwrap_or_default();
            for removed in removed_indices
                .iter()
                .filter(|r| r.name == segment.name && r.fields == segment.fields)
            {
                if let Some(removed_bm) = &removed.fragment_bitmap {
                    n_pub -= removed_bm;
                }
            }
            found = Some((v, tx.read_version, n_pub));
            break;
        }
        v -= 1;
    }

    let Some((v_pub, pub_watermark, n_pub)) = found else {
        return Ok(unresolved);
    };
    if pub_watermark <= build_version {
        return Ok(resolved_exact);
    }

    // Check whether `(build_version, V_pub)` has complete retained history and
    // zero potentially corrupting commits for `segment`.
    let span = v_pub.saturating_sub(build_version).saturating_sub(1);
    let mut history_clean = span <= MAX_HISTORY_CHECK;
    if history_clean {
        for u in (build_version + 1)..v_pub {
            let Some(tx) = cache.read_transaction(dataset, u).await?.cloned() else {
                history_clean = false;
                break;
            };
            if !is_step4_history_commit_clean(dataset, segment, u, &tx, cache).await? {
                history_clean = false;
                break;
            }
        }
    }

    if history_clean {
        return Ok(RecoveredWatermark {
            segment_watermark: pub_watermark,
            freshly_scanned_pub_watermark: None,
            confirmed_damage_watermark: pub_watermark,
        });
    }

    // `(build_version, V_pub)` is not globally clean. Without a v0 FRI, we can
    // still safely grant `pub_watermark` to live fragments in `N_pub` that were
    // freshly scanned at `V_pub` and remain uncompacted/unrewritten since `V_pub`.
    let mut uncompacted_n_pub = RoaringBitmap::new();
    if !has_v0_fri
        && !n_pub.is_empty()
        && let Some(pub_snapshot) = cache.checkout_snapshot(dataset, v_pub).await?
    {
        let live_fragments = dataset.load_all_fragments().await?;
        for frag_id in n_pub.iter() {
            let id_u64 = u64::from(frag_id);
            let Ok(pos) = live_fragments.binary_search_by_key(&id_u64, |fragment| fragment.id)
            else {
                continue;
            };
            let live_frag = &live_fragments[pos];
            if let Some(pub_frag) = pub_snapshot.load_fragment(id_u64).await?
                && pub_frag.physical_rows == live_frag.physical_rows
                && pub_frag.created_at_version_meta == live_frag.created_at_version_meta
            {
                uncompacted_n_pub.insert(frag_id);
            }
        }
    }

    Ok(RecoveredWatermark {
        segment_watermark: build_version,
        freshly_scanned_pub_watermark: (!uncompacted_n_pub.is_empty())
            .then_some((pub_watermark, uncompacted_n_pub)),
        confirmed_damage_watermark: pub_watermark,
    })
}

/// For each version `v` in `live_overlay_versions`, compute the physical row
/// offsets in `fragment` covered by at least one live (non-tombstoned) overlay
/// field committed at `v` and not covered by any tombstoned overlay field
/// committed at `v`.
fn live_overlay_offsets_by_version(
    fragment: &Fragment,
    live_overlay_versions: &HashSet<u64>,
) -> HashMap<u64, RoaringBitmap> {
    let mut covered_by_version: HashMap<u64, RoaringBitmap> = HashMap::new();
    if live_overlay_versions.is_empty() || fragment.overlays.is_empty() {
        return covered_by_version;
    }
    let mut tombstoned_by_version: HashMap<u64, RoaringBitmap> = HashMap::new();
    let mut invalid_versions: HashSet<u64> = HashSet::new();
    for overlay in &fragment.overlays {
        let v = overlay.committed_version;
        if !live_overlay_versions.contains(&v) || invalid_versions.contains(&v) {
            continue;
        }
        for (pos, &fid) in overlay.data_file.fields.iter().enumerate() {
            let Ok(bitmap) = overlay.coverage_for_field(pos) else {
                invalid_versions.insert(v);
                covered_by_version.remove(&v);
                break;
            };
            if !fid.is_schema() {
                *tombstoned_by_version.entry(v).or_default() |= bitmap.as_ref();
            } else {
                *covered_by_version.entry(v).or_default() |= bitmap.as_ref();
            }
        }
    }
    for (v, tombstoned) in tombstoned_by_version {
        if let Some(covered) = covered_by_version.get_mut(&v) {
            *covered -= &tombstoned;
            if covered.is_empty() {
                covered_by_version.remove(&v);
            }
        }
    }
    covered_by_version
}

#[derive(Default)]
struct Step5Outcome {
    safe_updates: HashSet<u64>,
    live_overlays: HashSet<u64>,
    /// Update versions `v > wm` proven to reflect a surviving
    /// `ConfirmedDamaging` commit (either `v` itself is `ConfirmedDamaging`,
    /// or an earlier `ConfirmedDamaging` commit in `(wm, v)` survived to `v`
    /// with every intervening commit verified not to be `Restore`, `Overwrite`,
    /// or missing/unverified history).
    confirmed_unsafe_versions: HashSet<u64>,
}

impl Step5Outcome {
    fn is_confirmed_unsafe_update(&self, u_ver: u64) -> bool {
        self.confirmed_unsafe_versions.contains(&u_ver)
    }
}

fn collect_stale_offsets(
    created: &RowDatasetVersionSequence,
    updated: &RowDatasetVersionSequence,
    watermark: u64,
    confirmed_damage_watermark: u64,
    step5: &Step5Outcome,
    live_overlay_offsets: &HashMap<u64, RoaringBitmap>,
) -> (RoaringBitmap, RoaringBitmap) {
    let mut stale = RoaringBitmap::new();
    let mut confirmed_damaged_offsets = RoaringBitmap::new();
    let mut ci = 0usize;
    let mut ui = 0usize;
    let mut c_rem = created.runs.first().map_or(0, |run| run.len());
    let mut u_rem = updated.runs.first().map_or(0, |run| run.len());
    let mut pos = 0u32;

    while ci < created.runs.len() && ui < updated.runs.len() {
        if c_rem == 0 {
            ci += 1;
            if let Some(run) = created.runs.get(ci) {
                c_rem = run.len();
            }
            continue;
        }
        if u_rem == 0 {
            ui += 1;
            if let Some(run) = updated.runs.get(ui) {
                u_rem = run.len();
            }
            continue;
        }
        let step = c_rem.min(u_rem);
        let c_ver = created.runs[ci].version();
        let u_ver = updated.runs[ui].version();
        let end = pos.saturating_add(step as u32);
        if c_ver > watermark {
            stale.insert_range(pos..end);
            if c_ver > confirmed_damage_watermark {
                confirmed_damaged_offsets.insert_range(pos..end);
            }
        } else if u_ver > watermark && !step5.safe_updates.contains(&u_ver) {
            if let Some(overlay_offsets) = live_overlay_offsets.get(&u_ver) {
                let mut run_offsets = RoaringBitmap::new();
                run_offsets.insert_range(pos..end);
                run_offsets -= overlay_offsets;
                if !run_offsets.is_empty() {
                    if step5.is_confirmed_unsafe_update(u_ver) {
                        confirmed_damaged_offsets |= &run_offsets;
                    }
                    stale |= run_offsets;
                }
            } else {
                stale.insert_range(pos..end);
                if step5.is_confirmed_unsafe_update(u_ver) {
                    confirmed_damaged_offsets.insert_range(pos..end);
                }
            }
        }
        pos = end;
        c_rem -= step;
        u_rem -= step;
    }

    (stale, confirmed_damaged_offsets)
}

async fn extract_predecessor_source_fragment_ids(
    operation: &Operation,
    prev: &Dataset,
) -> Result<Option<Vec<u32>>> {
    match operation {
        Operation::Update {
            update_mode: None | Some(UpdateMode::RewriteRows),
            removed_fragment_ids,
            updated_fragments,
            ..
        } => {
            let ids = rewrite_rows_source_fragment_ids(removed_fragment_ids, updated_fragments);
            Ok((!ids.is_empty()).then_some(ids))
        }
        Operation::Update {
            update_mode: Some(UpdateMode::RewriteColumns),
            updated_fragments,
            new_fragments,
            ..
        } => {
            if !new_fragments.is_empty() || updated_fragments.is_empty() {
                return Ok(None);
            }
            let mut seen = HashSet::with_capacity(updated_fragments.len());
            let ids: Vec<u32> = updated_fragments
                .iter()
                .map(|frag| frag.id as u32)
                .filter(|id| seen.insert(*id))
                .collect();
            Ok((!ids.is_empty()).then_some(ids))
        }
        Operation::Merge { fragments, .. } => {
            let mut seen = HashSet::new();
            let mut ids = Vec::new();
            let prev_ids: Vec<u64> = fragments.iter().map(|frag| frag.id).collect();
            let prev_frags = prev.load_fragments(&prev_ids).await?;
            for (next_frag, prev_frag) in fragments.iter().zip(prev_frags) {
                let Some(prev_frag) = prev_frag else {
                    continue;
                };
                if (prev_frag.files != next_frag.files
                    || prev_frag.last_updated_at_version_meta
                        != next_frag.last_updated_at_version_meta)
                    && seen.insert(next_frag.id as u32)
                {
                    ids.push(next_frag.id as u32);
                }
            }
            Ok((!ids.is_empty()).then_some(ids))
        }
        Operation::DataOverlay { groups } => {
            let mut seen = HashSet::with_capacity(groups.len());
            let ids: Vec<u32> = groups
                .iter()
                .map(|group| group.fragment_id as u32)
                .filter(|id| seen.insert(*id))
                .collect();
            Ok((!ids.is_empty()).then_some(ids))
        }
        Operation::CompositeOperation(composite) => {
            let mut seen = HashSet::new();
            let mut ids = Vec::new();
            for action in composite.iter_actions() {
                let Action::AddOverlays(add) = action else {
                    return Ok(None);
                };
                let Some(frag_id) = add.fragment().committed() else {
                    return Ok(None);
                };
                let frag_id = frag_id as u32;
                if seen.insert(frag_id) {
                    ids.push(frag_id);
                }
            }
            Ok((!ids.is_empty()).then_some(ids))
        }
        _ => Ok(None),
    }
}

/// Prove that a `SafeUnrelatedUpdate` / `SafeUnrelatedOverlay` at `u_ver`
/// cannot mask an earlier indexed-column corruption even when older versions
/// between `wm` and `u_ver - 1` were pruned (or exceed `MAX_SAFE_UPDATE_LOOKUPS`),
/// by checking the immediate predecessor snapshot `u_ver - 1`:
/// 1. `segment.uuid` existed in `prev.load_indices()` and covered every source
///    fragment touched by `tx(u_ver)`.
/// 2. Every source fragment in `prev` has `overlays.is_empty()`, complete
///    inline `created_at` (`<= wm`) and `last_updated_at` (`<= wm`, or already
///    in `outcome.safe_updates`, or recursively proven safe with strict
///    monotonicity `v < u_ver` within the shared probe budget).
#[allow(clippy::too_many_arguments)]
fn prove_safe_update_from_predecessor<'a>(
    dataset: &'a Dataset,
    segment: &'a IndexMetadata,
    wm: u64,
    segment_watermark: u64,
    freshly_scanned_pub_watermark: Option<&'a (u64, RoaringBitmap)>,
    u_ver: u64,
    outcome: &'a mut Step5Outcome,
    failed_versions: &'a mut HashSet<u64>,
    cache: &'a mut HistoryLookupCache,
    remaining_budget: &'a mut usize,
) -> BoxFuture<'a, Result<bool>> {
    Box::pin(async move {
        if u_ver <= wm || outcome.safe_updates.contains(&u_ver) {
            return Ok(true);
        }
        if u_ver == 0
            || outcome.confirmed_unsafe_versions.contains(&u_ver)
            || failed_versions.contains(&u_ver)
            || *remaining_budget == 0
        {
            return Ok(false);
        }
        *remaining_budget -= 1;

        match classify_step5_version(dataset, segment, u_ver, cache).await? {
            Step5VersionClass::ConfirmedDamaging => {
                outcome.confirmed_unsafe_versions.insert(u_ver);
                failed_versions.insert(u_ver);
                return Ok(false);
            }
            Step5VersionClass::SafeUnrelatedUpdate | Step5VersionClass::SafeUnrelatedOverlay => {}
            _ => {
                failed_versions.insert(u_ver);
                return Ok(false);
            }
        }

        let Some(tx) = cache.read_transaction(dataset, u_ver).await?.cloned() else {
            failed_versions.insert(u_ver);
            return Ok(false);
        };
        let Some(prev) = cache.checkout_snapshot(dataset, u_ver - 1).await?.cloned() else {
            failed_versions.insert(u_ver);
            return Ok(false);
        };
        let Some(source_ids) =
            extract_predecessor_source_fragment_ids(&tx.operation, &prev).await?
        else {
            failed_versions.insert(u_ver);
            return Ok(false);
        };

        let prev_indices = prev.load_indices().await?;
        let prev_bitmap = prev.load_fragment_bitmap().await?;
        let Some(prev_coverage) = prev_indices
            .iter()
            .find(|idx| idx.uuid == segment.uuid)
            .and_then(|idx| idx.effective_fragment_bitmap(prev_bitmap.as_ref()))
        else {
            failed_versions.insert(u_ver);
            return Ok(false);
        };

        let mut dep_versions = Vec::new();
        let src_ids_u64: Vec<u64> = source_ids.iter().copied().map(u64::from).collect();
        let prev_frags = prev.load_fragments(&src_ids_u64).await?;
        for (&src_id, prev_frag) in source_ids.iter().zip(prev_frags) {
            if !prev_coverage.contains(src_id) {
                failed_versions.insert(u_ver);
                return Ok(false);
            }
            if wm != segment_watermark {
                let src_wm = match freshly_scanned_pub_watermark {
                    Some((pub_wm, n_pub)) if n_pub.contains(src_id) => *pub_wm,
                    _ => segment_watermark,
                };
                if src_wm < wm {
                    failed_versions.insert(u_ver);
                    return Ok(false);
                }
            }
            let Some(prev_frag) = prev_frag else {
                failed_versions.insert(u_ver);
                return Ok(false);
            };
            if !prev_frag.overlays.is_empty() {
                failed_versions.insert(u_ver);
                return Ok(false);
            }
            let Some(physical_rows) = prev_frag.physical_rows else {
                failed_versions.insert(u_ver);
                return Ok(false);
            };
            if physical_rows == 0 {
                continue;
            }
            let (Some(created), Some(updated)) = (
                load_complete_inline_versions(&prev_frag.created_at_version_meta, physical_rows),
                load_complete_inline_versions(
                    &prev_frag.last_updated_at_version_meta,
                    physical_rows,
                ),
            ) else {
                failed_versions.insert(u_ver);
                return Ok(false);
            };
            if created.runs.iter().any(|run| run.version() > wm) {
                failed_versions.insert(u_ver);
                return Ok(false);
            }
            for run in &updated.runs {
                let v = run.version();
                if v >= u_ver {
                    failed_versions.insert(u_ver);
                    return Ok(false);
                }
                if v > wm {
                    dep_versions.push(v);
                }
            }
        }

        dep_versions.sort_unstable();
        dep_versions.dedup();
        for dep_v in dep_versions {
            if !prove_safe_update_from_predecessor(
                dataset,
                segment,
                wm,
                segment_watermark,
                freshly_scanned_pub_watermark,
                dep_v,
                outcome,
                failed_versions,
                cache,
                remaining_budget,
            )
            .await?
            {
                failed_versions.insert(u_ver);
                return Ok(false);
            }
        }

        outcome.safe_updates.insert(u_ver);
        Ok(true)
    })
}

async fn compute_legacy_row_id_staleness(
    dataset: &Dataset,
    name: &str,
) -> Result<LegacyRowIdIndexStaleness> {
    // Step 1: Inspect the derived listing (`load_indices()` already applies v0
    // FRI remapping so `fragment_bitmap` matches the exact live fragments
    // served to queries).
    let indices = dataset.load_indices().await?;
    let has_v0_fri = indices
        .iter()
        .any(|idx| idx.name == FRAG_REUSE_INDEX_NAME && idx.index_version == 0);
    let group: Vec<&IndexMetadata> = indices
        .iter()
        .filter(|idx| idx.name == name && legacy_row_id_coverage_requires_verification(idx))
        .collect();
    if group.is_empty() {
        return Ok(HashMap::new());
    }

    let live_fragments = dataset.load_all_fragments().await?;
    let live = dataset.load_fragment_bitmap().await?;
    let mut cache = HistoryLookupCache::new();
    let mut result = HashMap::new();

    for segment in group {
        let Some(claimed) = segment.effective_fragment_bitmap(&live) else {
            continue;
        };
        if claimed.is_empty() {
            continue;
        }

        // Step 2: Local build version check (fail closed on reads if remote/future;
        // do not mark `confirmed_damaged` without positive corruption evidence).
        let Some(build_version) = local_build_version(dataset, segment) else {
            result.insert(
                segment.uuid,
                LegacyRowIdSegmentStaleness {
                    withdrawn_fragments: claimed,
                    stale_rows: HashMap::new(),
                    confirmed_damaged: false,
                },
            );
            continue;
        };

        // Step 3: Zero-I/O fast path over inline manifest metadata.
        let mut incomplete_frags = Vec::new();
        let mut suspect_complete_frags = Vec::new();
        for id in claimed.iter() {
            let Ok(pos) =
                live_fragments.binary_search_by_key(&u64::from(id), |fragment| fragment.id)
            else {
                continue;
            };
            let fragment = &live_fragments[pos];
            let Some(physical_rows) = fragment.physical_rows else {
                incomplete_frags.push(id);
                continue;
            };
            if physical_rows == 0 {
                continue;
            }
            if u32::try_from(physical_rows).is_err() {
                incomplete_frags.push(id);
                continue;
            }
            let (Some(created), Some(updated)) = (
                load_complete_inline_versions(&fragment.created_at_version_meta, physical_rows),
                load_complete_inline_versions(
                    &fragment.last_updated_at_version_meta,
                    physical_rows,
                ),
            ) else {
                incomplete_frags.push(id);
                continue;
            };
            let clean = created
                .runs
                .iter()
                .all(|run| run.version() <= build_version)
                && updated
                    .runs
                    .iter()
                    .all(|run| run.version() <= build_version);
            if !clean {
                suspect_complete_frags.push((id, fragment, physical_rows, created, updated));
            }
        }

        if incomplete_frags.is_empty() && suspect_complete_frags.is_empty() {
            continue;
        }

        // Step 4: Core 12/14 `optimize_indices` `min()` watermark recovery.
        let recovered = if !suspect_complete_frags.is_empty() {
            recover_min_merge_watermark(dataset, segment, build_version, has_v0_fri, &mut cache)
                .await?
        } else {
            RecoveredWatermark {
                segment_watermark: build_version,
                freshly_scanned_pub_watermark: None,
                confirmed_damage_watermark: u64::MAX,
            }
        };

        let frag_watermark = |frag_id: u32| -> u64 {
            if let Some((pub_wm, ref n_pub)) = recovered.freshly_scanned_pub_watermark
                && n_pub.contains(frag_id)
            {
                pub_wm
            } else {
                recovered.segment_watermark
            }
        };

        // Step 5: Prefix-monotonic unrelated-column update and live overlay
        // proof per distinct watermark `wm`. Because `last_updated_at` stores
        // only the *latest* update version for a row, a later unrelated-column
        // `Update` at `v2` would overwrite an earlier indexed-column corruption
        // at `v1` (`wm < v1 < v2`). Walking ascending from `wm + 1` and
        // breaking at the first unsafe commit guarantees no earlier corruption
        // is masked.
        let mut observed_u_vers_by_wm: HashMap<u64, Vec<u64>> = HashMap::new();
        for (frag_id, _, _, _, updated) in &suspect_complete_frags {
            let wm = frag_watermark(*frag_id);
            let entry = observed_u_vers_by_wm.entry(wm).or_default();
            for run in &updated.runs {
                let v = run.version();
                if v > wm {
                    entry.push(v);
                }
            }
        }
        let mut step5_by_wm: HashMap<u64, Step5Outcome> = HashMap::new();
        for (wm, mut observed_u_vers) in observed_u_vers_by_wm {
            observed_u_vers.sort_unstable();
            observed_u_vers.dedup();
            let Some(&max_u_ver) = observed_u_vers.last() else {
                continue;
            };
            let end_v = max_u_ver.min(wm.saturating_add(MAX_SAFE_UPDATE_LOOKUPS as u64));
            let mut outcome = Step5Outcome::default();
            let mut seen_indexed_overlay = false;
            let mut stopped_early = false;
            let mut stopped_at = end_v;
            for v in (wm + 1)..=end_v {
                let class = classify_step5_version(dataset, segment, v, &mut cache).await?;
                match class {
                    Step5VersionClass::SafeUnrelatedUpdate => {
                        if seen_indexed_overlay {
                            stopped_early = true;
                            stopped_at = v;
                            break;
                        }
                        outcome.safe_updates.insert(v);
                    }
                    Step5VersionClass::SafeUnrelatedOverlay => {
                        if seen_indexed_overlay {
                            outcome.live_overlays.insert(v);
                        } else {
                            outcome.safe_updates.insert(v);
                        }
                    }
                    Step5VersionClass::LiveDataOverlay => {
                        seen_indexed_overlay = true;
                        outcome.live_overlays.insert(v);
                    }
                    Step5VersionClass::SafeNonUpdating => {}
                    Step5VersionClass::Rewrite => {
                        if seen_indexed_overlay {
                            stopped_early = true;
                            stopped_at = v;
                            break;
                        }
                    }
                    Step5VersionClass::Unverified => {
                        stopped_early = true;
                        stopped_at = v;
                        break;
                    }
                    Step5VersionClass::ConfirmedDamaging => {
                        outcome.confirmed_unsafe_versions.insert(v);
                        stopped_early = true;
                        stopped_at = v;
                        break;
                    }
                }
            }
            // Directly probe observed `u_ver > stopped_at` (either after a
            // stopped safety prefix or beyond the lookup budget) for per-commit
            // positive `ConfirmedDamaging` evidence, without propagating an
            // earlier damaging commit onto unrelated rows touched by later
            // commits. Keep this probe budget independent of predecessor proofs.
            if max_u_ver > stopped_at {
                for &u_ver in observed_u_vers
                    .iter()
                    .filter(|&&v| v > stopped_at)
                    .take(MAX_DIRECT_UNSAFE_PROBES)
                {
                    if classify_step5_version(dataset, segment, u_ver, &mut cache).await?
                        == Step5VersionClass::ConfirmedDamaging
                    {
                        outcome.confirmed_unsafe_versions.insert(u_ver);
                    }
                }
            }
            // When the ascending prefix stopped (e.g., older history pruned by
            // `cleanup_old_versions` or > `MAX_SAFE_UPDATE_LOOKUPS` commits),
            // attempt bounded predecessor-snapshot proofs for remaining
            // unrelated updates using `u_ver - 1` inline row lineage.
            if stopped_early || max_u_ver > end_v {
                let mut remaining_budget = MAX_PREDECESSOR_SAFE_PROBES;
                let mut failed_versions = HashSet::new();
                for &u_ver in observed_u_vers.iter().filter(|&&v| {
                    if stopped_early {
                        v >= stopped_at
                    } else {
                        v > end_v
                    }
                }) {
                    if remaining_budget == 0 {
                        break;
                    }
                    prove_safe_update_from_predecessor(
                        dataset,
                        segment,
                        wm,
                        recovered.segment_watermark,
                        recovered.freshly_scanned_pub_watermark.as_ref(),
                        u_ver,
                        &mut outcome,
                        &mut failed_versions,
                        &mut cache,
                        &mut remaining_budget,
                    )
                    .await?;
                }
            }
            step5_by_wm.insert(wm, outcome);
        }

        // Step 6: Exact per-row physical offset extraction & classification.
        let mut seg_staleness = LegacyRowIdSegmentStaleness::default();
        for id in incomplete_frags {
            seg_staleness.withdrawn_fragments.insert(id);
        }
        let empty_outcome = Step5Outcome::default();
        let is_legacy_fts = segment_has_inverted_details(segment);
        for (frag_id, fragment, physical_rows, created, updated) in suspect_complete_frags {
            let wm = frag_watermark(frag_id);
            let outcome = step5_by_wm.get(&wm).unwrap_or(&empty_outcome);
            let live_overlay_offsets =
                live_overlay_offsets_by_version(fragment, &outcome.live_overlays);
            let (stale_offsets, confirmed_damaged_offsets) = collect_stale_offsets(
                &created,
                &updated,
                wm,
                recovered.confirmed_damage_watermark,
                outcome,
                &live_overlay_offsets,
            );
            if stale_offsets.is_empty() {
                continue;
            }
            if !seg_staleness.confirmed_damaged && !confirmed_damaged_offsets.is_empty() {
                let has_live_damaged_row = if let Some(deletion_file) = &fragment.deletion_file {
                    let deleted =
                        read_dataset_deletion_file(dataset, fragment.id, deletion_file).await?;
                    confirmed_damaged_offsets
                        .iter()
                        .any(|offset| !deleted.contains(offset))
                } else {
                    true
                };
                seg_staleness.confirmed_damaged |= has_live_damaged_row;
            }
            let stale_len = stale_offsets.len();
            let physical_u64 = physical_rows as u64;
            if is_legacy_fts
                || stale_len == physical_u64
                || stale_len.saturating_mul(4) > physical_u64
            {
                seg_staleness.withdrawn_fragments.insert(frag_id);
            } else {
                seg_staleness.stale_rows.insert(frag_id, stale_offsets);
            }
        }

        if !seg_staleness.is_clean() {
            result.insert(segment.uuid, seg_staleness);
        }
    }

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_table::rowids::segment::U64Segment;
    use lance_table::rowids::version::RowDatasetVersionRun;

    fn seq_from_runs(runs: &[(u64, u64)]) -> RowDatasetVersionSequence {
        let mut out = Vec::new();
        let mut start = 0u64;
        for &(len, version) in runs {
            out.push(RowDatasetVersionRun {
                span: U64Segment::Range(start..start + len),
                version,
            });
            start += len;
        }
        RowDatasetVersionSequence { runs: out }
    }

    #[test]
    fn test_collect_stale_offsets_aligned_rle() {
        // 12 rows:
        // [0..3): created=1, updated=1 (clean at w=2)
        // [3..5): created=1, updated=4 (safe unrelated update v=4 -> clean)
        // [5..7): created=1, updated=5 (unsafe update v=5 -> stale & confirmed_damaged)
        // [7..9): created=1, updated=6 (live overlay v=6 covers offset 7 only -> 7 clean, 8 stale)
        // [9..12): created=4, updated=6 (inserted at v=4 > w=2 -> stale & confirmed_damaged even if 6 has live overlay!)
        let created = seq_from_runs(&[(9, 1), (3, 4)]);
        let updated = seq_from_runs(&[(3, 1), (2, 4), (2, 5), (5, 6)]);
        let outcome = Step5Outcome {
            safe_updates: [4].into_iter().collect(),
            live_overlays: [6].into_iter().collect(),
            confirmed_unsafe_versions: [5, 6].into_iter().collect(),
        };
        let mut live_overlays = HashMap::new();
        live_overlays.insert(6u64, RoaringBitmap::from_iter([7u32, 9u32, 10u32]));

        let (stale, confirmed) =
            collect_stale_offsets(&created, &updated, 2, 2, &outcome, &live_overlays);
        let expected: RoaringBitmap = [5u32, 6, 8, 9, 10, 11].into_iter().collect();
        assert_eq!(stale, expected);
        assert_eq!(confirmed, expected);

        // Unverified update beyond budget (c_ver <= w, no confirmed unsafe commit):
        // query still marks stale (fail closed), but `confirmed_damaged_offsets` stays empty!
        let unverified_created = seq_from_runs(&[(4, 1)]);
        let unverified_updated = seq_from_runs(&[(2, 1), (2, 99)]);
        let unverified_outcome = Step5Outcome::default();
        let (unverified_stale, unverified_confirmed) = collect_stale_offsets(
            &unverified_created,
            &unverified_updated,
            2,
            2,
            &unverified_outcome,
            &HashMap::new(),
        );
        assert_eq!(unverified_stale, RoaringBitmap::from_iter([2u32, 3]));
        assert!(unverified_confirmed.is_empty());

        // Unresolved publication watermark (`confirmed_damage_watermark == u64::MAX`):
        // rows with `c_ver > watermark` fail closed on reads without setting
        // `confirmed_damaged_offsets`.
        let unresolved_created = seq_from_runs(&[(2, 1), (2, 4)]);
        let unresolved_updated = seq_from_runs(&[(2, 1), (2, 4)]);
        let (unresolved_stale, unresolved_confirmed) = collect_stale_offsets(
            &unresolved_created,
            &unresolved_updated,
            2,
            u64::MAX,
            &unverified_outcome,
            &HashMap::new(),
        );
        assert_eq!(unresolved_stale, RoaringBitmap::from_iter([2u32, 3]));
        assert!(unresolved_confirmed.is_empty());
    }
}
