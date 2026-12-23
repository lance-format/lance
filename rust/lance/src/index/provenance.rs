// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Build provenance and freshness checks for committed index coverage.
//!
//! This module owns how a segment's stored fragment coverage is traced to the
//! current snapshot, including staged replays, overlays, row revival, and
//! fragment-reuse remapping. Query-time masking lives in `segment_coverage`.

// These helpers stay crate-visible so callers do not depend on private parameter types.
#![allow(clippy::redundant_pub_crate)]

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use futures::{StreamExt, TryStreamExt, stream};
use lance_core::datatypes::{Field, Schema as LanceSchema};
use lance_core::utils::deletion::DeletionVector;
use lance_index::frag_reuse::{CompactFragReuseIndex, FragReuseIndexDetails, FragReuseVersion};
use lance_index::metrics::NoOpMetricsCollector;
use lance_table::format::overlay::DataOverlayFile;
use lance_table::format::overlay::staleness::{field_affects_index, overlay_affects_index};
use lance_table::format::{
    DataFile, DeletionFile, Fragment, IndexFile, IndexMetadata, Manifest, ROW_ID_FIELD_ID,
    RowIdMeta, is_detached_version,
};
use roaring::RoaringBitmap;
use uuid::Uuid;

use crate::dataset::transaction::{Operation, Transaction};
use crate::index::api::IndexSegment;
use crate::index::append;
use crate::index::frag_reuse::{self, SegmentRemappingPlan};
use crate::index::loading::{DatasetIndexInternalExt, load_all_indices};
use crate::index::segment::{
    index_has_supported_field_dependencies, segment_has_btree_details,
    segment_has_inverted_details, segment_has_zonemap_details,
};
use crate::io::deletion::read_dataset_deletion_file;
use crate::{Error, Result, dataset::Dataset};

mod fts;
pub(crate) use fts::FtsCoverageCache;
mod receipt;
mod row_id_moves;
mod staged_v0;

pub(super) use fts::{
    is_plain_address_fts, plain_fts_coverage_requires_verification,
    plain_fts_merge_source_coverage, plain_fts_rewrite_candidates,
};
pub(crate) use receipt::record_written_coverage;
use receipt::{
    CoverageComparison, StagedCoverageRecord, check_staged_coverage_record, local_built_coverage,
    read_staged_coverage_record, validate_staged_coverage_record,
};
pub(super) use receipt::{
    STAGED_COVERAGE_FILE, in_local_optimize_scope, record_built_coverage,
    record_built_segment_coverage, with_local_optimize_coverage,
};

use row_id_moves::{
    CachedRowIdMoves, RowIdFragmentMove, collect_row_id_moves_by_version,
    operation_can_produce_row_id_moves,
};
pub(super) use staged_v0::restore_staged_v0_sources;

/// Move a caller-defined segment group's coverage into the current fragment space.
///
/// A deferred compaction can combine several independently built segments into one
/// new fragment. Remapping each segment bitmap separately would treat every segment
/// as only partially covering the rewrite group and drop the new fragment. The
/// merge owns the whole caller-defined group, so remap its union and use that
/// representable group coverage while materializing every source.
///
/// Returns the fragments the remap added beyond the segments' own coverage (on
/// a tagged history, beyond their provenance), or `None` when the coverage was
/// left as staged. Coverage only moves with the row addresses the reuse index
/// maps, and is kept only on fragments whose indexed data is shown unchanged
/// since the segments were built, compacted or not; other rows fall back to a
/// flat scan.
pub(super) async fn remap_merged_segment_coverage(
    dataset: &Dataset,
    index_name: &str,
    segments: &mut [IndexMetadata],
    staged: Option<&frag_reuse::StagedRemappingPlans>,
    local_built_indices: &[IndexMetadata],
) -> Result<Option<RoaringBitmap>> {
    // Under a tagged history the merge opens each source through the
    // translating loader with its staged plan, so the merged files hold live
    // addresses; the coverage moves with them to the live fragments the group
    // serves, as derived by the reader's own planning of the group. Nothing
    // is claimed that the group cannot serve: a destination the group only
    // partly covers is absent from that coverage and stays scanned, and a
    // provenance bitmap left in place would be pruned to nothing at commit.
    // The v0 handle is never consulted on a tagged table.
    if let Some(plans) = staged {
        let mut claimed = RoaringBitmap::new();
        let mut provenance = RoaringBitmap::new();
        for segment in segments.iter_mut() {
            if let Some(bitmap) = &segment.fragment_bitmap {
                provenance |= bitmap;
            }
            let coverage = match plans.get(&segment.uuid) {
                Some(SegmentRemappingPlan::Translate { coverage, .. }) => coverage.clone(),
                Some(SegmentRemappingPlan::Identity) => segment
                    .fragment_bitmap
                    .as_ref()
                    .map(|bitmap| bitmap & dataset.table_state.fragment_bitmap.as_ref())
                    .unwrap_or_default(),
                Some(SegmentRemappingPlan::V0Merge(_)) => {
                    return Err(Error::internal(
                        "Found a v0 merge plan in tagged staged coverage",
                    ));
                }
                Some(SegmentRemappingPlan::MissingCoverage(_)) | None => {
                    return Err(Error::not_supported(format!(
                        "FRI query coverage is unavailable for staged segment {}",
                        segment.uuid
                    )));
                }
            };
            claimed |= &coverage;
            segment.fragment_bitmap = Some(coverage);
        }
        if claimed.is_empty() {
            tracing::warn!(
                index_name,
                "Merged index covers no rows under the tagged fragment reuse history: its \
                 segments together cover no rewrite destination completely, so nothing is \
                 claimed and those rows stay on the scan path. Rebuild the index to cover them."
            );
        }
        return Ok(Some(&claimed - &provenance));
    }
    let staged_coverage = segments
        .iter()
        .map(|segment| {
            segment.fragment_bitmap.as_ref().cloned().ok_or_else(|| {
                Error::invalid_input(format!(
                    "CreateIndex: segment {} is missing fragment coverage",
                    segment.uuid
                ))
            })
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .fold(RoaringBitmap::new(), |coverage, segment| coverage | segment);

    let frag_reuse_index = dataset.open_frag_reuse_index(&NoOpMetricsCollector).await?;
    let has_fragment_reuse_index = frag_reuse_index.is_some();
    // Partly retired counts as stale: the retired half is about to be
    // intersected away, which drops its rows from the merged index.
    let coverage_is_stale = !staged_coverage.is_subset(&dataset.table_state.fragment_bitmap);
    let Some(frag_reuse_index) = frag_reuse_index
        .filter(|index| append::fragment_reuse_affects_segments(index, segments.iter()))
    else {
        // Nothing to remap through, so the retired fragments are intersected away
        // and the merged index will not cover their rows. It cannot claim them
        // either: moving coverage without the row addresses, which
        // `open_scalar_index` derives from the dataset's own mapping, would leave
        // an index asserting coverage it cannot serve and suppress the scan
        // fallback those rows need. So report and let the coverage shrink.
        if coverage_is_stale {
            tracing::warn!(
                index_name,
                staged_fragments = staged_coverage.len(),
                has_fragment_reuse_index,
                "Merging index segments over retired fragments with no applicable reuse \
                 mapping: the merged index will not cover their rows, which fall back to \
                 a flat scan. Rebuild the index to cover them."
            );
        }
        normalize_staged_coverage_with_built(dataset, segments, local_built_indices).await?;
        return Ok(None);
    };

    let fresh = staged_v0::fresh_fragments_with_build_receipts(
        dataset,
        &frag_reuse_index,
        segments,
        local_built_indices,
    )
    .await?;
    let merged_coverage = carry_coverage(
        dataset,
        index_name,
        &frag_reuse_index,
        &staged_coverage,
        &fresh,
    )?;

    // Fragments the remap added: compaction created them after the segments were built.
    let introduced = &merged_coverage - &staged_coverage;

    for segment in segments {
        if let Some(coverage) = &mut segment.fragment_bitmap {
            // A group can have several contributing segments. Each segment
            // reaches the shared destination, but only the union decides
            // whether that destination is covered at all.
            for version in &frag_reuse_index.details.versions {
                for group in &version.groups {
                    let mut contributes = false;
                    for fragment in &group.old_frags {
                        contributes |= coverage.remove(fragment.id as u32);
                    }
                    if contributes {
                        coverage.extend(group.new_frags.iter().map(|fragment| fragment.id as u32));
                    }
                }
            }
            *coverage &= &merged_coverage;
        }
    }
    Ok(Some(introduced))
}

/// `staged_coverage` moved through `frag_reuse_index` onto `dataset`'s
/// fragments. Coverage is kept, through compactions or not, only on fragments
/// whose indexed data is shown unchanged since the segments were built.
fn carry_coverage<T: TableVersion>(
    dataset: &T,
    index_name: &str,
    frag_reuse_index: &CompactFragReuseIndex,
    staged_coverage: &RoaringBitmap,
    fresh: &RoaringBitmap,
) -> Result<RoaringBitmap> {
    let live = dataset
        .manifest()
        .fragments
        .iter()
        .map(|fragment| fragment.id as u32)
        .collect::<RoaringBitmap>();

    let mut merged_coverage = staged_coverage.clone();
    frag_reuse_index.remap_fragment_bitmap_for_index(&mut merged_coverage, index_name)?;

    // An applicable mapping can still be short of what these segments need.
    // Fragments compacted more than once need every link in the chain, and a trim
    // that dropped an earlier link leaves the remap on an intermediate fragment
    // the dataset no longer has. The intersect below would remove it silently.
    let unmapped = &merged_coverage - &live;
    if !unmapped.is_empty() {
        tracing::warn!(
            index_name,
            unmapped_fragments = unmapped.len(),
            "Merged index will not cover rows whose fragments the reuse history only \
             partly maps: a link in their rewrite chain is missing. Rebuild the index \
             to cover those rows."
        );
    }

    merged_coverage &= &live;

    let unverified = &merged_coverage - fresh;
    if !unverified.is_empty() {
        merged_coverage -= &unverified;
        tracing::warn!(
            index_name,
            unverified_fragments = unverified.len(),
            "Merged index will not cover fragments whose indexed data changed since the \
             segments were built, or whose history to show otherwise has been cleaned up: \
             those rows fall back to a flat scan. Rebuild the index to cover them."
        );
    }
    if merged_coverage.is_empty() {
        tracing::warn!(
            index_name,
            staged_fragments = staged_coverage.len(),
            "Merged index covers no rows: none of the fragments its segments cover could \
             be carried to the current version (see the warnings above, or the remapper's \
             report of a rewrite group the segments only partly cover)."
        );
    }

    Ok(merged_coverage)
}

fn collect_subtree_field_ids(field: &Field, field_ids: &mut HashSet<i32>) {
    field_ids.insert(field.id);
    for child in &field.children {
        collect_subtree_field_ids(child, field_ids);
    }
}

/// Stable identity fields for a physical data file.
///
/// This mirrors transaction rewrite validation, additionally resolves a
/// registered base to its physical binding, and deliberately excludes
/// `file_size_bytes`, which is a mutable cache rather than file identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PhysicalBaseBinding<'a> {
    Primary,
    Registered {
        path: &'a str,
        is_dataset_root: bool,
    },
}

impl<'a> PhysicalBaseBinding<'a> {
    fn resolve(manifest: &'a Manifest, base_id: Option<u32>) -> Option<Self> {
        match base_id {
            Some(base_id) => {
                let base = manifest.base_paths.get(&base_id)?;
                Some(Self::Registered {
                    path: &base.path,
                    is_dataset_root: base.is_dataset_root,
                })
            }
            None => Some(Self::Primary),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PhysicalDataFileIdentity<'a> {
    base_id: Option<u32>,
    base_binding: PhysicalBaseBinding<'a>,
    path: &'a str,
    /// The column holding the field this identity is for.
    column_index: Option<i32>,
    file_major_version: u32,
    file_minor_version: u32,
}

impl<'a> PhysicalDataFileIdentity<'a> {
    fn try_new(manifest: &'a Manifest, file: &'a DataFile, field_position: usize) -> Option<Self> {
        Some(Self {
            base_id: file.base_id,
            base_binding: PhysicalBaseBinding::resolve(manifest, file.base_id)?,
            path: &file.path,
            column_index: file.column_indices.get(field_position).copied(),
            file_major_version: file.file_major_version,
            file_minor_version: file.file_minor_version,
        })
    }
}

fn row_id_column_identity<'a>(
    manifest: &'a Manifest,
    fragment: &'a Fragment,
) -> Result<Option<PhysicalDataFileIdentity<'a>>> {
    Ok(fragment
        .row_lineage_file(ROW_ID_FIELD_ID)?
        .and_then(|file| {
            let position = file.fields.iter().position(|id| *id == ROW_ID_FIELD_ID)?;
            PhysicalDataFileIdentity::try_new(manifest, file, position)
        }))
}

/// Where each field `indexed_field_ids` depend on is stored in `fragment`:
/// the indexed fields themselves, and a packed struct holding one. Other
/// fields sharing a file do not matter.
fn fragment_field_files<'a>(
    manifest: &'a Manifest,
    fragment: &'a Fragment,
    indexed: &[i32],
) -> Option<HashMap<i32, PhysicalDataFileIdentity<'a>>> {
    fragment
        .files
        .iter()
        .flat_map(|file| {
            file.fields
                .iter()
                .enumerate()
                .filter(|(_, field_id)| field_affects_index(**field_id, indexed, &manifest.schema))
                .map(|(position, field_id)| {
                    PhysicalDataFileIdentity::try_new(manifest, file, position)
                        .map(|identity| (*field_id, identity))
                })
        })
        .collect()
}

/// Whether `fragment` has an overlay on an `indexed` field committed after `version`.
fn has_overlay_newer_than(
    fragment: &Fragment,
    version: u64,
    indexed: &[i32],
    schema: &LanceSchema,
) -> bool {
    fragment
        .overlays
        .iter()
        .any(|overlay| overlay_affects_index(overlay, indexed, version, schema))
}

/// One version of the table, as the coverage check reads it. A [`Dataset`]
/// reads its history from storage; unit tests describe one in memory.
pub(crate) trait TableVersion: Clone {
    fn manifest(&self) -> &Manifest;

    /// Every version the table still lists, ascending.
    async fn retained_versions(&self) -> Result<Vec<u64>>;

    /// The table at `version`, which [`Self::retained_versions`] lists.
    async fn checkout(&self, version: u64) -> Result<Self>;

    /// The fragments written by the rewrite committed at `version`, or `None`
    /// when that commit is not a rewrite.
    async fn rewrite_outputs(&self, version: u64) -> Result<Option<HashSet<u32>>>;

    /// The rows of `fragment` that `deletion_file`, as this version names it, deletes.
    async fn deleted_rows(
        &self,
        fragment: &Fragment,
        deletion_file: &DeletionFile,
    ) -> Result<Arc<DeletionVector>>;

    /// Committed `Operation` at `version` when it can produce row-id-domain
    /// fragment moves (`Rewrite` or `Update` in `RewriteRows` mode), or `None`
    /// when the commit cannot produce such moves or its transaction file is
    /// unavailable.
    async fn row_id_move_operation(&self, _version: u64) -> Result<Option<Operation>> {
        Ok(None)
    }
}

impl TableVersion for Dataset {
    fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    async fn retained_versions(&self) -> Result<Vec<u64>> {
        Ok(self
            .version_refs()
            .await?
            .iter()
            .map(|version| version.version)
            .collect())
    }

    async fn checkout(&self, version: u64) -> Result<Self> {
        self.checkout_version(version).await
    }

    async fn rewrite_outputs(&self, version: u64) -> Result<Option<HashSet<u32>>> {
        let Some(transaction) = self.read_transaction_by_version(version).await? else {
            return Ok(None);
        };
        let Operation::Rewrite { groups, .. } = &transaction.operation else {
            return Ok(None);
        };
        Ok(Some(
            groups
                .iter()
                .flat_map(|group| group.new_fragments.iter())
                .map(|fragment| fragment.id as u32)
                .collect(),
        ))
    }

    async fn deleted_rows(
        &self,
        fragment: &Fragment,
        deletion_file: &DeletionFile,
    ) -> Result<Arc<DeletionVector>> {
        read_dataset_deletion_file(self, fragment.id, deletion_file).await
    }

    async fn row_id_move_operation(&self, version: u64) -> Result<Option<Operation>> {
        let transaction = match self.read_transaction_by_version(version).await {
            Ok(Some(tx)) => tx,
            Ok(None) => return Ok(None),
            Err(error)
                if error.is_not_found()
                    || matches!(
                        error,
                        Error::DatasetNotFound { .. } | Error::VersionNotFound { .. }
                    ) =>
            {
                return Ok(None);
            }
            Err(error) => return Err(error),
        };
        Ok(operation_can_produce_row_id_moves(&transaction.operation)
            .then_some(transaction.operation))
    }
}

/// A table version with its fragments indexed by id.
struct Snapshot<T> {
    table: T,
    fragments: HashMap<u32, usize>,
}

impl<T: TableVersion> Snapshot<T> {
    fn new(table: T) -> Self {
        let fragments = table
            .manifest()
            .fragments
            .iter()
            .enumerate()
            .map(|(position, fragment)| (fragment.id as u32, position))
            .collect();
        Self { table, fragments }
    }

    fn manifest(&self) -> &Manifest {
        self.table.manifest()
    }

    fn fragment(&self, id: u32) -> Option<&Fragment> {
        self.fragments
            .get(&id)
            .map(|position| &self.manifest().fragments[*position])
    }
}

/// Table versions read by the coverage check, each opened once.
///
/// A version is gone only if the table no longer lists it; any other read
/// failure is an error, so a transient fault cannot drop coverage for good.
struct History<'a, T> {
    table: &'a T,
    /// Every version the table still lists, ascending.
    retained: Vec<u64>,
    snapshots: HashMap<u64, Arc<Snapshot<T>>>,
    /// Unfiltered row-id-domain fragment moves extracted per commit version.
    row_id_moves: HashMap<u64, Option<CachedRowIdMoves>>,
    #[cfg(test)]
    peak_snapshots: usize,
}

impl<'a, T: TableVersion> History<'a, T> {
    async fn new(table: &'a T) -> Result<Self> {
        // Ids only; manifests are opened on demand.
        let retained = table.retained_versions().await?;
        let mut snapshots = HashMap::new();
        snapshots.insert(
            table.manifest().version,
            Arc::new(Snapshot::new(table.clone())),
        );
        Ok(Self {
            table,
            retained,
            #[cfg(test)]
            peak_snapshots: snapshots.len(),
            snapshots,
            row_id_moves: HashMap::new(),
        })
    }

    fn current(&self) -> Arc<Snapshot<T>> {
        self.snapshots[&self.table.manifest().version].clone()
    }

    /// The table at `version`, or `None` once cleanup has removed it.
    async fn at(&mut self, version: u64) -> Result<Option<Arc<Snapshot<T>>>> {
        if let Some(snapshot) = self.snapshots.get(&version) {
            return Ok(Some(snapshot.clone()));
        }
        if self.retained.binary_search(&version).is_err() {
            return Ok(None);
        }
        let table = self.table.checkout(version).await.map_err(|error| {
            Error::io(format!(
                "merge_existing_index_segments: cannot read dataset version {version} to \
                 check merged index coverage: {error}"
            ))
        })?;
        let snapshot = Arc::new(Snapshot::new(table));
        self.snapshots.insert(version, snapshot.clone());
        #[cfg(test)]
        {
            self.peak_snapshots = self.peak_snapshots.max(self.snapshots.len());
        }
        Ok(Some(snapshot))
    }

    /// The version that committed the compaction the reuse index records at
    /// `recorded`, or `None` unless that commit is a rewrite that produced
    /// `produced`. The commit is `recorded + 1` because conflict resolution
    /// restamps the record on every attempt; a record that was not restamped
    /// fails the check and costs only coverage.
    async fn rewrite_commit(
        &self,
        recorded: u64,
        mut produced: impl Iterator<Item = u32>,
    ) -> Result<Option<u64>> {
        let committed = recorded + 1;
        if self.retained.binary_search(&committed).is_err() {
            return Ok(None);
        }
        let Some(written) = self.table.rewrite_outputs(committed).await? else {
            return Ok(None);
        };
        Ok(produced
            .all(|fragment| written.contains(&fragment))
            .then_some(committed))
    }
}

/// Keep the order and cell coverage of overlays affecting the requested fields.
fn indexed_overlays<'a>(
    manifest: &'a Manifest,
    fragment: &'a Fragment,
    fields: &'a [i32],
) -> impl Iterator<Item = &'a DataOverlayFile> {
    fragment.overlays.iter().filter(move |overlay| {
        overlay
            .data_file
            .fields
            .iter()
            .any(|&id| id >= 0 && field_affects_index(id, fields, &manifest.schema))
    })
}

/// Compare physical inputs to a covering field, independently of a publisher's
/// segment version. Appends usually share their existing files and base bindings.
fn same_field_files(
    before: &Manifest,
    then: &Fragment,
    after: &Manifest,
    now: &Fragment,
    fields: &[i32],
) -> bool {
    if then.files == now.files && then.files.iter().all(|file| file.base_id.is_none()) {
        return true;
    }
    let old = fragment_field_files(before, then, fields);
    old.is_some() && old == fragment_field_files(after, now, fields)
}

/// A staged BTree can mask overlays newer than its watermark. Each older
/// input must still be present, in order, with the same cells and base path.
/// A covering payload needs an exact match, so its caller passes no watermark.
fn same_field_inputs(
    before: &Manifest,
    then: &Fragment,
    after: &Manifest,
    now: &Fragment,
    fields: &[i32],
    overlay_watermark: Option<u64>,
) -> Result<bool> {
    if then.row_id_meta != now.row_id_meta || then.physical_rows != now.physical_rows {
        return Ok(false);
    }
    if matches!(then.row_id_meta, Some(RowIdMeta::Column)) {
        let row_ids = row_id_column_identity(before, then)?;
        if row_ids.is_none() || row_ids != row_id_column_identity(after, now)? {
            return Ok(false);
        }
    }
    if !same_field_files(before, then, after, now, fields) {
        return Ok(false);
    }
    let mut old = indexed_overlays(before, then, fields).peekable();
    for overlay in indexed_overlays(after, now, fields) {
        let base_id = overlay.data_file.base_id;
        let Some(base) = PhysicalBaseBinding::resolve(after, base_id) else {
            return Ok(false);
        };
        if old.peek() == Some(&overlay) {
            if Some(base) != PhysicalBaseBinding::resolve(before, base_id) {
                return Ok(false);
            }
            old.next();
        } else if overlay_watermark.is_none_or(|watermark| overlay.committed_version <= watermark) {
            return Ok(false);
        }
    }
    Ok(old.next().is_none())
}

/// The physical field inputs must still match on fragments that kept their
/// IDs. A remap may also address a fragment under an intermediate or new ID;
/// only a recorded, value-preserving rewrite can establish that connection.
pub(super) async fn verified_field_fragments(
    built: &Dataset,
    current: &Dataset,
    fields: &[i32],
) -> Result<RoaringBitmap> {
    let old_ids = built.fragment_bitmap();
    let new_ids = current.fragment_bitmap();
    let mut verified = old_ids.as_ref() & new_ids.as_ref();
    for (pos, then) in built.fragments().iter().enumerate() {
        let id = then.id as u32;
        if !verified.contains(id) {
            continue;
        }
        let now = current
            .fragments()
            .get(pos)
            .filter(|f| f.id == then.id)
            .or_else(|| current.find_fragment(then.id));
        if let Some(now) = now
            && same_field_inputs(&built.manifest, then, &current.manifest, now, fields, None)?
        {
            continue;
        }
        verified.remove(id);
    }

    // Append-only changes need no history walk. New fragments are outside
    // the physical file's build population until a rewrite traces them to it.
    if !old_ids.is_subset(new_ids) && !new_ids.is_subset(old_ids) {
        verified |= verified_rewrite_chain(built, current).await?;
    }
    Ok(verified)
}

/// A rewrite preserves its input rows' values and records their new fragment
/// IDs. Keep the intermediate IDs too: deferred remaps can still name them.
/// If a restore, value-changing write or missing transaction interrupts the
/// proof, the caller can still use directly matching physical fragments.
async fn verified_rewrite_chain(built: &Dataset, current: &Dataset) -> Result<RoaringBitmap> {
    let mut live = built.fragment_bitmap().as_ref().clone();
    let mut remapped = RoaringBitmap::new();
    for version in built.manifest.version + 1..=current.manifest.version {
        let tx = match current.read_transaction_by_version(version).await {
            Ok(Some(tx)) => tx,
            Ok(None) => return Ok(RoaringBitmap::new()),
            Err(e) if e.is_not_found() || matches!(e, Error::DatasetNotFound { .. }) => {
                return Ok(RoaringBitmap::new());
            }
            Err(e) => return Err(e),
        };
        match tx.operation {
            Operation::Rewrite { groups, .. } => {
                for group in groups {
                    // Staged segments from different snapshots can each supply
                    // part of a rewrite group. Keep their proven input IDs so
                    // the merge can test the union for complete coverage.
                    let mut complete = !group.old_fragments.is_empty();
                    for old in group.old_fragments {
                        let id = old.id as u32;
                        if live.remove(id) {
                            remapped.insert(id);
                        } else {
                            complete = false;
                        }
                    }
                    if complete {
                        for new in group.new_fragments {
                            live.insert(new.id as u32);
                            remapped.insert(new.id as u32);
                        }
                    }
                }
            }
            Operation::Append { .. }
            | Operation::CreateIndex { .. }
            | Operation::Delete { .. }
            | Operation::Project { .. }
            | Operation::ReserveFragments { .. }
            | Operation::UpdateConfig { .. }
            | Operation::DataReplacement {
                data_change: false, ..
            } => {}
            _ => return Ok(RoaringBitmap::new()),
        }
    }
    Ok(remapped)
}

async fn revives_rows<T: TableVersion>(
    before: &T,
    after: &T,
    then: &Fragment,
    now: &Fragment,
) -> Result<bool> {
    lance_table_runtime::io::deletion::revives_rows(
        then,
        now,
        |deletion| before.deleted_rows(then, deletion),
        |deletion| after.deleted_rows(now, deletion),
    )
    .await
}

/// Whether `fragment`'s indexed data differs between `before` and `after`: a
/// different file or overlay set for the indexed fields, or a revived row.
async fn indexed_data_differs<T: TableVersion>(
    before: &Snapshot<T>,
    after: &Snapshot<T>,
    fragment: u32,
    indexed: &HashSet<i32>,
    overlay_watermark: Option<u64>,
) -> Result<bool> {
    let (Some(then), Some(now)) = (before.fragment(fragment), after.fragment(fragment)) else {
        return Ok(true);
    };
    let fields = indexed.iter().copied().collect::<Vec<_>>();
    if indexed_inputs_differ(
        before.manifest(),
        then,
        after.manifest(),
        now,
        &fields,
        overlay_watermark,
    )? {
        return Ok(true);
    }
    revives_rows(&before.table, &after.table, then, now).await
}

fn indexed_inputs_differ(
    before: &Manifest,
    then: &Fragment,
    after: &Manifest,
    now: &Fragment,
    fields: &[i32],
    overlay_watermark: Option<u64>,
) -> Result<bool> {
    if !same_field_inputs(before, then, after, now, fields, overlay_watermark)? {
        return Ok(true);
    }
    if let Some(deletion) = then.deletion_file.as_ref()
        && deletion.inline.is_none()
        && Some(deletion) == now.deletion_file.as_ref()
    {
        let base = PhysicalBaseBinding::resolve(before, deletion.base_id);
        return Ok(base.is_none() || base != PhysicalBaseBinding::resolve(after, deletion.base_id));
    }
    Ok(false)
}

/// Cap the storage work done speculatively by the ordered-scan planner.
const MAX_ORDERED_BUILD_SNAPSHOTS: usize = 8;
const MAX_ORDERED_DELETION_READS: usize = 32;

struct OrderedBuild {
    snapshot: Snapshot<Dataset>,
    published: HashMap<Uuid, IndexMetadata>,
}

/// Build history shared by the ordered index candidates in one scan plan.
/// Older writers could extend an address index's bitmap to rewritten fragments
/// without updating their index entries (#10351).
pub(crate) struct OrderedCoverageVerifier {
    current: Snapshot<Dataset>,
    builds: HashMap<u64, Option<OrderedBuild>>,
    remaining_deletion_reads: usize,
}

impl OrderedCoverageVerifier {
    pub(crate) fn new(dataset: &Dataset) -> Self {
        Self {
            current: Snapshot::new(dataset.clone()),
            builds: HashMap::new(),
            remaining_deletion_reads: MAX_ORDERED_DELETION_READS,
        }
    }

    pub(crate) async fn matches_builds(
        &mut self,
        segments: &[IndexMetadata],
        scope: &RoaringBitmap,
    ) -> Result<bool> {
        let current = &self.current.table;
        if current.manifest.branch.is_some() || is_detached_version(current.version_id()) {
            return Ok(false);
        }
        let mut by_build = BTreeMap::<u64, Vec<_>>::new();
        for segment in segments {
            // The next commit must have published the segment for this lineage.
            if segment.base_id.is_some()
                || is_detached_version(segment.dataset_version)
                || segment.dataset_version >= current.version_id()
            {
                return Ok(false);
            }
            let Some(claimed) = segment.effective_fragment_bitmap(scope) else {
                return Ok(false);
            };
            by_build
                .entry(segment.dataset_version)
                .or_default()
                .push((segment, claimed));
        }

        let mut loads = Vec::new();
        for &version in by_build.keys() {
            if !self.builds.contains_key(&version) {
                if self.builds.len() + loads.len() == MAX_ORDERED_BUILD_SNAPSHOTS {
                    return Ok(false);
                }
                loads.push(async move {
                    read_ordered_build(current, version)
                        .await
                        .map(|build| (version, build))
                });
            }
        }
        let io_parallelism = current.table_state.object_store.io_parallelism();
        let loaded: Vec<_> = stream::iter(loads)
            .buffer_unordered(io_parallelism)
            .try_collect()
            .await?;
        self.builds.extend(loaded);

        let mut checks = Vec::new();
        let mut remaining_reads = self.remaining_deletion_reads;
        for (version, segments) in by_build {
            let Some(build) = self.builds[&version].as_ref() else {
                return Ok(false);
            };
            for (segment, claimed) in segments {
                let Some(original) = build.published.get(&segment.uuid) else {
                    return Ok(false);
                };
                if !same_index_storage(original, segment)
                    || original.keyed_fields() != segment.keyed_fields()
                    || !original
                        .fragment_bitmap
                        .as_ref()
                        .is_some_and(|coverage| claimed.is_subset(coverage))
                {
                    return Ok(false);
                }
                let indexed: Vec<_> =
                    indexed_field_ids(current.schema(), segment.keyed_fields(), &[])?
                        .into_iter()
                        .collect();
                for fragment in &claimed {
                    let (Some(then), Some(now)) = (
                        build.snapshot.fragment(fragment),
                        self.current.fragment(fragment),
                    ) else {
                        return Ok(false);
                    };
                    if indexed_inputs_differ(
                        build.snapshot.manifest(),
                        then,
                        self.current.manifest(),
                        now,
                        &indexed,
                        None,
                    )? {
                        return Ok(false);
                    }
                    let Some(previous) = &then.deletion_file else {
                        continue;
                    };
                    let Some(latest) = &now.deletion_file else {
                        return Ok(false);
                    };
                    if previous == latest {
                        continue;
                    }
                    // A changed pair may require two object reads. Fall back
                    // before issuing any of them if the candidate is too costly.
                    let reads = usize::from(previous.inline.is_none())
                        + usize::from(latest.inline.is_none());
                    let Some(remaining) = remaining_reads.checked_sub(reads) else {
                        return Ok(false);
                    };
                    remaining_reads = remaining;
                    checks.push(revives_rows(&build.snapshot.table, current, then, now));
                }
            }
        }
        self.remaining_deletion_reads = remaining_reads;

        // Each changed pair may read the two deletion vectors concurrently.
        let mut differences = stream::iter(checks).buffer_unordered((io_parallelism / 2).max(1));
        while let Some(differs) = differences.try_next().await? {
            if differs {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// Segments published directly on their build snapshot by a CreateIndex commit.
async fn read_index_publication(
    current: &Dataset,
    version: u64,
) -> Result<Option<Vec<IndexMetadata>>> {
    let transaction = match current.read_transaction_by_version(version + 1).await {
        Ok(transaction) => transaction,
        Err(
            Error::DatasetNotFound { .. } | Error::NotFound { .. } | Error::VersionNotFound { .. },
        ) => return Ok(None),
        Err(error) => return Err(error),
    };
    let Some(Transaction {
        read_version,
        operation: Operation::CreateIndex { new_indices, .. },
        ..
    }) = transaction
    else {
        return Ok(None);
    };
    Ok((read_version == version).then_some(new_indices))
}

async fn read_ordered_build(current: &Dataset, version: u64) -> Result<Option<OrderedBuild>> {
    let Some(new_indices) = read_index_publication(current, version).await? else {
        return Ok(None);
    };
    let built = match current.checkout_version(version).await {
        Ok(built) => built,
        Err(
            Error::DatasetNotFound { .. } | Error::NotFound { .. } | Error::VersionNotFound { .. },
        ) => return Ok(None),
        Err(error) => return Err(error),
    };
    Ok(Some(OrderedBuild {
        snapshot: Snapshot::new(built),
        published: new_indices
            .into_iter()
            .map(|index| (index.uuid, index))
            .collect(),
    }))
}

/// Live coverage of a staged segment that cannot be verified. A listing can
/// name an FRI rewrite destination, and a merge can contain data built later
/// than the oldest input version it reports.
pub(crate) async fn unverified_staged_coverage(
    dataset: &Dataset,
    segment: &IndexMetadata,
) -> Result<RoaringBitmap> {
    unverified_coverage_at_commit(dataset, segment, None, None, &[], None).await
}

/// With `walks`, a retry of the same commit continues the history walk of its
/// previous attempt instead of starting again from the build.
pub(crate) async fn unverified_coverage_at_commit(
    dataset: &Dataset,
    segment: &IndexMetadata,
    read_dataset: Option<&Dataset>,
    rebased_from: Option<u64>,
    local_built_indices: &[IndexMetadata],
    walks: Option<&CoverageWalks>,
) -> Result<RoaringBitmap> {
    unverified_coverage(
        dataset,
        segment,
        read_dataset,
        rebased_from,
        local_built_indices,
        false,
        walks,
    )
    .await
}

/// Check physical source coverage before an SRID+FRI commit or merge can
/// project it onto live fragments. A merged segment's declared version can
/// belong to its oldest input, even when its files came from a detached build.
/// Raw publication also checks the destinations claimed through the published
/// v0 history. Merges check freshness when they compute the merged coverage.
pub(crate) async fn validate_srid_fri_staged_coverage(
    dataset: &Dataset,
    segment: &IndexMetadata,
    registered: &[IndexMetadata],
    published_v0: Option<&IndexMetadata>,
    local_built_indices: &[IndexMetadata],
) -> Result<()> {
    let Some(coverage) = &segment.fragment_bitmap else {
        return Ok(());
    };
    let mut claimed = coverage.clone();
    if let Some(stored) = registered
        .iter()
        .find(|stored| same_physical_segment(stored, segment))
        && let Some(direct) = &stored.fragment_bitmap
    {
        claimed -= direct;
    }
    if let Some(built) = local_built_coverage(local_built_indices, segment) {
        claimed -= built;
    }
    if claimed.is_empty() {
        return Ok(());
    }

    let record = read_staged_coverage_record(dataset, segment).await?;
    let version = dataset.version_id();
    let other_detached = |origin| is_detached_version(origin) && origin != version;
    if other_detached(segment.dataset_version)
        || record
            .as_ref()
            .is_some_and(|(record, _)| other_detached(record.snapshot_version))
    {
        return Err(Error::invalid_input(format!(
            "Cannot use index segment {} from a different detached snapshot. Rebuild it from version {version}",
            segment.uuid
        )));
    }
    let live = &claimed & dataset.fragment_bitmap().as_ref();
    let retired_sources = &claimed - &live;
    let has_newer_receipt = record
        .as_ref()
        .is_some_and(|(rec, _)| rec.snapshot_version > segment.dataset_version);
    let build = if !retired_sources.is_empty()
        && (staged_v0::uses_build_receipt(segment) || has_newer_receipt)
    {
        staged_v0::validate_build(dataset, segment, record.clone()).await?
    } else {
        None
    };
    if segment_has_btree_details(segment)
        && !retired_sources.is_empty()
        && !build
            .as_ref()
            .is_some_and(|build| retired_sources.is_subset(&build.physical))
        && (published_v0.is_some()
            || dataset
                .open_frag_reuse_index(&NoOpMetricsCollector)
                .await?
                .is_some())
    {
        // The oldest input's version can match the restored data even when
        // the files contain values from an intervening write.
        return Err(Error::invalid_input(format!(
            "Cannot use index segment {}: retired source coverage {retired_sources:?} has no verified build snapshot. Rebuild it from version {version}",
            segment.uuid
        )));
    }
    if segment_has_zonemap_details(segment) {
        let unproven = build.as_ref().map_or_else(
            || retired_sources.clone(),
            |build| &retired_sources - &build.physical,
        );
        verify_srid_fri_zonemap_source(dataset, segment, live, unproven, record.clone()).await?;
    }
    if let Some(entry) = published_v0
        && !retired_sources.is_empty()
    {
        let details = frag_reuse::load_frag_reuse_index_details(dataset, entry).await?;
        let reuse = frag_reuse::open_frag_reuse_index(entry.uuid, &details).await?;
        let mut projected = coverage.clone();
        reuse.remap_fragment_bitmap_for_index(&mut projected, &segment.name)?;

        // A segment may describe its source snapshot correctly while a later
        // compaction moves rows whose indexed values have since changed.
        let mut source = segment.clone();
        source.fragment_bitmap = Some(retired_sources);
        let mut history = History::new(dataset).await?;
        let mut builds = Vec::with_capacity(2);
        let mut unverified = RoaringBitmap::new();
        if let Some((record, snapshot)) = record
            && record.snapshot_version < source.dataset_version
        {
            staged_v0::add_restamped_build_sources(
                dataset,
                source,
                record,
                snapshot,
                &mut builds,
                &mut unverified,
            )
            .await?;
        } else if has_newer_receipt && build.is_none() {
            if let Some(coverage) = source.fragment_bitmap.take() {
                unverified |= coverage;
            }
            source.fragment_bitmap = Some(RoaringBitmap::new());
            builds.push(source);
        } else {
            staged_v0::add_build_sources(source, build, &mut builds, &mut unverified);
        }
        let stale = fragments_with_freshness(
            &mut history,
            &reuse,
            &builds,
            unverified,
            Freshness::Unverified,
        )
        .await?;
        let unverified = projected & stale;
        if !unverified.is_empty() {
            return Err(Error::invalid_input(format!(
                "Cannot publish index segment {}: retired source coverage maps to unverified fragments {unverified:?}. Rebuild it from version {version}",
                segment.uuid
            )));
        }
    }
    Ok(())
}

/// Verify ZoneMap statistics and null positions when coverage lacks file-bound proof.
async fn verify_srid_fri_zonemap_source(
    dataset: &Dataset,
    segment: &IndexMetadata,
    mut live: RoaringBitmap,
    mut retired: RoaringBitmap,
    record: Option<(StagedCoverageRecord, Option<Arc<Dataset>>)>,
) -> Result<()> {
    let version = dataset.version_id();
    if !live.is_empty()
        && let Some(record) = record
    {
        let indexed =
            indexed_field_ids(dataset.schema(), &segment.fields, &segment.covering_fields)?;
        live -= check_staged_coverage_record(
            dataset,
            segment,
            &live,
            &indexed,
            record,
            None,
            CoverageComparison::Endpoints {
                overlay_watermark: None,
            },
        )
        .await?;
    }
    if !live.is_empty() {
        live -= super::scalar::zonemap::verify_staged_coverage(dataset, segment, &live).await?;
    }
    if !retired.is_empty() && segment.dataset_version < version {
        match dataset.checkout_version(segment.dataset_version).await {
            Ok(source) => {
                retired -=
                    super::scalar::zonemap::verify_staged_coverage(&source, segment, &retired)
                        .await?;
            }
            Err(
                Error::DatasetNotFound { .. }
                | Error::NotFound { .. }
                | Error::VersionNotFound { .. },
            ) => {}
            Err(error) => return Err(error),
        }
    }
    let unverified = live | retired;
    if !unverified.is_empty() {
        return Err(Error::invalid_input(format!(
            "Cannot use unverified coverage {unverified:?} for ZoneMap segment {}. Rebuild it from version {version}",
            segment.uuid
        )));
    }
    Ok(())
}

pub(super) async fn validate_srid_merge_sources(
    dataset: &Dataset,
    sources: &mut [IndexMetadata],
    registered: &[IndexMetadata],
    local_built_indices: &[IndexMetadata],
    prove_btree_coverage: bool,
) -> Result<RoaringBitmap> {
    let v0 = dataset.open_frag_reuse_index(&NoOpMetricsCollector).await?;
    let mut historical_sources = vec![None; sources.len()];
    if let Some(reuse) = &v0 {
        staged_v0::restore_v0_merge_coverage(
            dataset,
            sources,
            registered,
            reuse,
            &mut historical_sources,
        )
        .await?;
    }
    for (source, historical) in sources.iter().zip(&historical_sources) {
        // A matching historical entry proves the recovered file coverage just
        // as a current entry does. The merge still checks its freshness.
        let known = historical
            .as_ref()
            .map(std::slice::from_ref)
            .unwrap_or(registered);
        validate_srid_fri_staged_coverage(dataset, source, known, None, local_built_indices)
            .await?;
    }
    if v0.is_some() {
        // The caller's bitmaps can be disjoint in different fragment spaces
        // but resolve to overlapping physical rows.
        super::segment::validate_segment_metadata("uncommitted", sources)?;
    }
    let mut without_build_proof = RoaringBitmap::new();
    if !prove_btree_coverage {
        return Ok(without_build_proof);
    }
    let same_snapshot = sources
        .iter()
        .all(|source| source.dataset_version == dataset.manifest.version);
    for (source, historical) in sources.iter_mut().zip(historical_sources) {
        // Attached history cannot prove the origin of copied postings from
        // an earlier receiptless merge built on a detached snapshot.
        let Some(coverage) = &source.fragment_bitmap else {
            continue;
        };
        let mut unproven = coverage & dataset.fragment_bitmap().as_ref();
        if unproven.is_empty() {
            continue;
        }
        let registered = historical.as_ref().or_else(|| {
            registered
                .iter()
                .find(|stored| matches_merge_source(stored, source))
        });
        if let Some(physical) = registered.and_then(|stored| stored.fragment_bitmap.as_ref()) {
            unproven -= physical;
        }
        if source.dataset_version == dataset.manifest.version
            && let Some(built) = local_built_coverage(local_built_indices, source)
        {
            unproven -= built;
        }
        if !unproven.is_empty()
            && let Some(build) = staged_v0::validate_build(
                dataset,
                source,
                read_staged_coverage_record(dataset, source).await?,
            )
            .await?
        {
            unproven -= &build.physical;
        }
        if v0.is_none() && same_snapshot {
            // Receiptless builds are usable on tables without FRI when all
            // inputs belong to this snapshot. Preserve their coverage without
            // certifying it for a later v0 rewrite.
            without_build_proof |= &unproven;
        } else {
            withdraw_unverified_coverage(source, &unproven);
        }
    }
    Ok(without_build_proof)
}

/// Whether every source is proven built on `dataset`'s snapshot, by this call's
/// own build or by a coverage record bound to exactly this snapshot. A stamped
/// version is not proof: a merge carries its oldest input's version but can hold
/// values written after it.
pub(super) async fn sources_built_on_snapshot(
    dataset: &Dataset,
    sources: &[IndexMetadata],
    local_built_indices: &[IndexMetadata],
) -> Result<bool> {
    let version = dataset.manifest.version;
    for source in sources {
        if source.dataset_version != version {
            return Ok(false);
        }
        let Some(coverage) = &source.fragment_bitmap else {
            return Ok(false);
        };
        let mut unproven = coverage & dataset.fragment_bitmap().as_ref();
        if let Some(built) = local_built_coverage(local_built_indices, source) {
            unproven -= built;
        }
        if unproven.is_empty() {
            continue;
        }
        let Some(record) = read_staged_coverage_record(dataset, source)
            .await?
            .filter(|(record, _)| record.snapshot_version == version)
        else {
            return Ok(false);
        };
        match staged_v0::validate_build(dataset, source, Some(record)).await? {
            Some(build) if unproven.is_subset(&build.physical) => {}
            _ => return Ok(false),
        }
    }
    Ok(true)
}

async fn unverified_coverage(
    dataset: &Dataset,
    segment: &IndexMetadata,
    read_dataset: Option<&Dataset>,
    rebased_from: Option<u64>,
    local_built_indices: &[IndexMetadata],
    merging: bool,
    walks: Option<&CoverageWalks>,
) -> Result<RoaringBitmap> {
    let Some(coverage) = &segment.fragment_bitmap else {
        return Ok(RoaringBitmap::new());
    };
    let mut coverage = coverage & dataset.fragment_bitmap().as_ref();
    if coverage.is_empty() {
        return Ok(coverage);
    }
    let rebased_build = rebased_from == Some(segment.dataset_version);
    if (rebased_build || segment.dataset_version == dataset.manifest.version)
        && let Some(built) = local_built_coverage(local_built_indices, segment)
    {
        coverage -= built;
    }
    if coverage.is_empty() {
        return Ok(coverage);
    }
    let table = dataset.table_view().to_table();
    let registered = table.load_index_metadata().await?;
    let preserve_opaque = !merging && !index_has_supported_field_dependencies(segment);
    if let Some(stored) = registered.iter().find(|stored| {
        same_physical_segment(stored, segment)
            // An opaque legacy index can retain the coverage its files
            // already had, even if this reader cannot resolve its fields.
            || (preserve_opaque && same_index_storage(stored, segment))
    }) && let Some(physical) = &stored.fragment_bitmap
    {
        coverage -= physical;
    }
    if coverage.is_empty() {
        return Ok(coverage);
    }
    let other_detached = |origin| is_detached_version(origin) && origin != dataset.manifest.version;
    if other_detached(segment.dataset_version) {
        return Ok(coverage);
    }
    let record = read_staged_coverage_record(dataset, segment).await?;
    let has_record = record.is_some();
    if record
        .as_ref()
        .is_some_and(|(record, _)| other_detached(record.snapshot_version))
    {
        return Ok(coverage);
    }
    if segment.dataset_version >= dataset.manifest.version {
        let matches_snapshot = match &record {
            None => true,
            Some((record, _)) if record.snapshot_version == segment.dataset_version => true,
            Some((record, _)) if merging => {
                staged_v0::tagged_zoned_merge_will_refuse(dataset, segment, &coverage, record)
                    .await?
            }
            Some(_) => false,
        };
        if matches_snapshot {
            return Ok(RoaringBitmap::new());
        }
    }

    let standalone_btree = !merging && segment_has_btree_details(segment);
    if let Some(record) = record
        && (record.0.snapshot_version != segment.dataset_version
            || rebased_build
            || standalone_btree
            || segment_has_inverted_details(segment))
    {
        let direct_build = record.0.snapshot_version == segment.dataset_version;
        let comparison = if direct_build && rebased_build {
            CoverageComparison::Rebased
        } else {
            CoverageComparison::Endpoints {
                overlay_watermark: (direct_build && standalone_btree)
                    .then_some(segment.dataset_version),
            }
        };
        let covering = if !merging
            && segment.dataset_version >= dataset.manifest.version
            && segment_has_inverted_details(segment)
        {
            // Query-time covering projection verifies COVERING_SOURCE in *_docs.lance
            // independently of segment.dataset_version; staged publication reconciles
            // covering_fields in replay_staged_segments before commit.
            &[][..]
        } else {
            &segment.covering_fields
        };
        let indexed = indexed_field_ids(dataset.schema(), &segment.fields, covering)?;
        coverage -= check_staged_coverage_record(
            dataset,
            segment,
            &coverage,
            &indexed,
            record,
            read_dataset,
            comparison,
        )
        .await?;
        if !direct_build || coverage.is_empty() {
            return Ok(coverage);
        }
    }

    let cached = walks
        .and_then(|walks| walks.get(&segment.uuid))
        .filter(|walk| {
            walk.inputs.built_at == segment.dataset_version
                && walk.inputs.branch == dataset.manifest.branch
                && walk.walked_to <= dataset.manifest.version
        });
    let built = match &cached {
        Some(walk) => walk.built.clone(),
        None => {
            match read_dataset.filter(|read| read.manifest.version == segment.dataset_version) {
                Some(read) => Some(Arc::new(Snapshot::new(read.clone()))),
                None => match dataset.checkout_version(segment.dataset_version).await {
                    Ok(built) => Some(Arc::new(Snapshot::new(built))),
                    Err(Error::DatasetNotFound { .. } | Error::NotFound { .. }) => None,
                    Err(error) => return Err(error),
                },
            }
        }
    };
    if preserve_opaque && let Some(built) = &built {
        // Unreadable legacy fields retain direct coverage for maintenance
        // because query planning cannot use the segment to answer queries.
        // A bitmap bit outside that snapshot still needs independent proof.
        coverage -= built.table.fragment_bitmap().as_ref();
    }
    if coverage.is_empty() {
        return Ok(coverage);
    }

    // An unstamped index published by a newer transaction needs a freshness
    // check even if all its fragment IDs existed at the build version.
    // A restore can hide an intervening value change from endpoint checks.
    // A standalone BTree masks overlays committed after its build. A restore
    // can reintroduce an older overlay, and a merge can lose per-input bounds.
    let overlay_watermark = standalone_btree.then_some(segment.dataset_version);
    let indexed = indexed_field_ids(dataset.schema(), &segment.fields, &segment.covering_fields)?;
    let inputs = CoverageWalkInputs::new(dataset, segment, &indexed, overlay_watermark);
    // Each fragment is judged on its own, so a walk over more coverage also
    // answers for this coverage.
    let resumed = cached.filter(|walk| walk.inputs == inputs && coverage.is_subset(&walk.domain));
    if resumed.is_none() {
        // The walk below reads every version since the build, which is slow
        // on a busy table; a record written with the segment avoids it.
        tracing::warn!(
            index_uuid = %segment.uuid,
            built_version = segment.dataset_version,
            current_version = dataset.manifest.version,
            reason = if has_record {
                "coverage record did not settle all coverage"
            } else {
                "no coverage record"
            },
            "Verifying index coverage by reading every table version since the segment was built"
        );
    }
    let walk = walk_coverage(
        dataset, segment, &coverage, &indexed, inputs, built, resumed,
    )
    .await?;
    if walk
        .last
        .as_ref()
        .is_some_and(|last| last.manifest().version == dataset.manifest.version)
    {
        coverage -= &walk.verified;
    }
    if let Some(walks) = walks {
        walks.insert(segment.uuid, walk);
    }
    if !coverage.is_empty() && segment_has_zonemap_details(segment) {
        coverage -=
            super::scalar::zonemap::verify_staged_coverage(dataset, segment, &coverage).await?;
    }
    Ok(coverage)
}

/// The most table versions the coverage walk reads ahead at once.
const VERSION_READ_CONCURRENCY: usize = 8;

/// Coverage walks done by one commit, kept across its retry attempts so a
/// retry reads only the versions committed since its previous attempt.
#[derive(Default)]
pub(crate) struct CoverageWalks(std::sync::Mutex<HashMap<Uuid, Arc<CoverageWalk>>>);

impl CoverageWalks {
    fn get(&self, segment: &Uuid) -> Option<Arc<CoverageWalk>> {
        self.0.lock().unwrap().get(segment).cloned()
    }

    fn insert(&self, segment: Uuid, walk: CoverageWalk) {
        self.0.lock().unwrap().insert(segment, Arc::new(walk));
    }
}

/// What a segment's coverage walk depends on besides the coverage itself.
#[derive(PartialEq)]
struct CoverageWalkInputs {
    built_at: u64,
    base_id: Option<u32>,
    files: Option<Vec<IndexFile>>,
    branch: Option<String>,
    indexed: Vec<i32>,
    overlay_watermark: Option<u64>,
}

impl CoverageWalkInputs {
    fn new(
        dataset: &Dataset,
        segment: &IndexMetadata,
        indexed: &HashSet<i32>,
        overlay_watermark: Option<u64>,
    ) -> Self {
        let mut indexed = indexed.iter().copied().collect::<Vec<_>>();
        indexed.sort_unstable();
        Self {
            built_at: segment.dataset_version,
            base_id: segment.base_id,
            files: segment.files.clone(),
            branch: dataset.manifest.branch.clone(),
            indexed,
            overlay_watermark,
        }
    }
}

/// A coverage walk from a segment's build through `walked_to`. Committed
/// versions do not change, so a later walk can continue from here.
struct CoverageWalk {
    inputs: CoverageWalkInputs,
    built: Option<Arc<Snapshot<Dataset>>>,
    /// The coverage walked.
    domain: RoaringBitmap,
    walked_to: u64,
    /// The snapshot at `walked_to`, or `None` if that version was removed.
    last: Option<Arc<Snapshot<Dataset>>>,
    /// Fragments unchanged from the build, or appended, through `last`.
    verified: RoaringBitmap,
    /// Fragments of `domain` present in some walked version.
    seen: RoaringBitmap,
}

/// `dataset` at `version`, or `None` once cleanup has removed it. A version
/// in `listed` is expected to exist, so failing to read it is an error.
async fn walked_version(
    dataset: &Dataset,
    version: u64,
    listed: bool,
) -> Result<Option<Arc<Snapshot<Dataset>>>> {
    if version == dataset.manifest.version {
        return Ok(Some(Arc::new(Snapshot::new(dataset.clone()))));
    }
    match dataset.checkout_version(version).await {
        Ok(table) => Ok(Some(Arc::new(Snapshot::new(table)))),
        Err(error)
            if !listed
                && (error.is_not_found()
                    || matches!(
                        error,
                        Error::DatasetNotFound { .. } | Error::VersionNotFound { .. }
                    )) =>
        {
            Ok(None)
        }
        Err(error) => Err(Error::io(format!(
            "cannot read dataset version {version} to check index coverage: {error}"
        ))),
    }
}

/// Walks every version after the build, or after `resumed`'s position, up to
/// `dataset`'s, tracking which fragments of `coverage` keep their indexed data.
async fn walk_coverage(
    dataset: &Dataset,
    segment: &IndexMetadata,
    coverage: &RoaringBitmap,
    indexed: &HashSet<i32>,
    inputs: CoverageWalkInputs,
    built: Option<Arc<Snapshot<Dataset>>>,
    resumed: Option<Arc<CoverageWalk>>,
) -> Result<CoverageWalk> {
    let current = dataset.manifest.version;
    let overlay_watermark = inputs.overlay_watermark;
    let (versions, listed, mut walked_to, mut previous, mut verified, mut seen) = match resumed {
        Some(walk) => (
            (walk.walked_to + 1..=current).collect::<Vec<_>>(),
            false,
            walk.walked_to,
            walk.last.clone(),
            &walk.verified & coverage,
            &walk.seen & coverage,
        ),
        None => {
            let versions = dataset
                .retained_versions()
                .await?
                .into_iter()
                .filter(|&version| version > segment.dataset_version && version <= current)
                .collect();
            let verified = built.as_ref().map_or_else(RoaringBitmap::new, |built| {
                coverage & built.table.fragment_bitmap().as_ref()
            });
            (
                versions,
                true,
                segment.dataset_version,
                built.clone(),
                verified.clone(),
                verified,
            )
        }
    };
    let concurrency = VERSION_READ_CONCURRENCY
        .min(dataset.table_state.object_store.io_parallelism())
        .max(1);
    // Reads up to `concurrency` versions ahead; each step compares adjacent ones.
    let mut snapshots = stream::iter(versions)
        .map(|version| async move { (version, walked_version(dataset, version, listed).await) })
        .buffered(concurrency);
    while let Some((version, snapshot)) = snapshots.next().await {
        walked_to = version;
        let Some(snapshot) = snapshot? else {
            verified.clear();
            previous = None;
            continue;
        };
        if let Some(before) = &previous
            && before.manifest().version + 1 == version
        {
            for id in std::mem::take(&mut verified) {
                if !indexed_data_differs(before, &snapshot, id, indexed, overlay_watermark).await? {
                    verified.insert(id);
                }
            }
        } else {
            verified.clear();
        }
        let introduced: RoaringBitmap = (coverage - &seen)
            .into_iter()
            .filter(|&id| snapshot.fragment(id).is_some())
            .collect();
        if !introduced.is_empty() {
            // Append creates new rows. A derived FRI bitmap cannot contain a
            // fragment from this operation. Use the committed IDs, not the
            // provisional IDs serialized in the append transaction.
            if let Some(before) = &previous
                && before.manifest().version + 1 == version
                && let Some(transaction) = dataset.read_transaction_by_version(version).await?
            {
                match transaction.operation {
                    Operation::Append { .. } => {
                        verified |= &introduced;
                    }
                    Operation::Rewrite {
                        rewritten_indices, ..
                    } if rewritten_indices
                        .iter()
                        .any(|rewrite| rewrite.new_id == segment.uuid) =>
                    {
                        let stored = snapshot
                            .table
                            .table_view()
                            .to_table()
                            .load_index_metadata()
                            .await?;
                        if let Some(rewritten) = stored.iter().find(|index| {
                            index.uuid == segment.uuid
                                && index.base_id == segment.base_id
                                && index.files == segment.files
                        }) && let Some(direct) = &rewritten.fragment_bitmap
                        {
                            verified |= &introduced & direct;
                        }
                    }
                    _ => {}
                }
            }
            seen |= introduced;
        }
        previous = Some(snapshot);
    }
    Ok(CoverageWalk {
        inputs,
        built,
        domain: coverage.clone(),
        walked_to,
        last: previous,
        verified,
        seen,
    })
}

fn matches_merge_source(stored: &IndexMetadata, source: &IndexMetadata) -> bool {
    same_physical_segment(stored, source)
        && stored.local_fragment_aliases == source.local_fragment_aliases
        && stored.minor_version == source.minor_version
}

fn same_physical_segment(stored: &IndexMetadata, segment: &IndexMetadata) -> bool {
    same_index_storage(stored, segment)
        && stored.fields == segment.fields
        && stored.covering_fields == segment.covering_fields
}

fn same_index_storage(stored: &IndexMetadata, segment: &IndexMetadata) -> bool {
    stored.uuid == segment.uuid
        && stored.base_id == segment.base_id
        && stored.index_details == segment.index_details
        && stored.index_version == segment.index_version
        && stored.dataset_version == segment.dataset_version
        && (stored.files == segment.files || stored.file_size_map() == segment.file_size_map())
}

pub(crate) async fn normalize_staged_coverage(
    dataset: &Dataset,
    segments: &mut [IndexMetadata],
) -> Result<()> {
    normalize_staged_coverage_with_built(dataset, segments, &[]).await?;
    Ok(())
}

pub(crate) async fn normalize_staged_coverage_with_built(
    dataset: &Dataset,
    segments: &mut [IndexMetadata],
    local_built_indices: &[IndexMetadata],
) -> Result<bool> {
    let mut withdrawn = false;
    for segment in segments {
        let unverified = unverified_coverage(
            dataset,
            segment,
            None,
            None,
            local_built_indices,
            true,
            None,
        )
        .await?;
        withdrawn |= !unverified.is_empty();
        withdraw_unverified_coverage(segment, &unverified);
    }
    Ok(withdrawn)
}

/// Re-register a legacy listing as source coverage when the same physical
/// segment was registered before the rewrite and its sources still translate.
pub(super) async fn normalize_staged_publication(
    dataset: &Dataset,
    segments: &mut [IndexMetadata],
) -> Result<Option<Arc<CompactFragReuseIndex>>> {
    let mut recovered = None;
    for segment in segments {
        // An unchanged snapshot proves row coverage, but the FTS files may
        // have been removed or replaced between the build and publication.
        if segment.dataset_version == dataset.manifest.version
            && segment_has_inverted_details(segment)
            && let Some((record, snapshot)) = read_staged_coverage_record(dataset, segment).await?
        {
            validate_staged_coverage_record(dataset, segment, &record, snapshot, Some(dataset))
                .await?;
        }
        let mut unverified = unverified_staged_coverage(dataset, segment).await?;
        if unverified.is_empty() {
            continue;
        }
        if let Some(reuse) = dataset.open_frag_reuse_index(&NoOpMetricsCollector).await?
            && let Some((sources, destinations)) =
                find_registered_v0_sources(dataset, segment, &reuse, &unverified).await?
            && let Some(bitmap) = segment.fragment_bitmap.as_mut()
        {
            *bitmap -= &destinations;
            *bitmap |= sources;
            unverified -= destinations;
            recovered = Some(reuse);
        }
        withdraw_unverified_coverage(segment, &unverified);
    }
    Ok(recovered)
}

async fn find_registered_v0_sources(
    dataset: &Dataset,
    segment: &IndexMetadata,
    reuse: &CompactFragReuseIndex,
    unverified: &RoaringBitmap,
) -> Result<Option<(RoaringBitmap, RoaringBitmap)>> {
    let mut history = History::new(dataset).await?;
    for version in &reuse.details.versions {
        if version.dataset_version < segment.dataset_version {
            continue;
        }
        let Some(prior) = history.at(version.dataset_version).await? else {
            continue;
        };
        let stored = prior
            .table
            .table_view()
            .to_table()
            .load_index_metadata()
            .await?;
        let Some(original) = stored.iter().find(|original| {
            original.base_id.is_none() && same_physical_segment(original, segment)
        }) else {
            continue;
        };
        let Some(physical) = &original.fragment_bitmap else {
            continue;
        };
        let sources = physical - dataset.fragment_bitmap().as_ref();
        let mut destinations = sources.clone();
        reuse.remap_fragment_bitmap_for_index(&mut destinations, &segment.name)?;
        destinations &= dataset.fragment_bitmap().as_ref();
        if destinations.is_empty() || !destinations.is_subset(unverified) {
            continue;
        }
        let fresh = staged_v0::fresh_fragments_with_build_receipts(
            dataset,
            reuse,
            std::slice::from_ref(original),
            &[],
        )
        .await?;
        if destinations.is_subset(&fresh) {
            return Ok(Some((sources, destinations)));
        }
    }
    Ok(None)
}

/// A task serializes the creation time at manifest precision. A writer's
/// cached listing may still carry the sub-millisecond timestamp. All other
/// metadata, including the raw coverage bitmap, must match the snapshot.
fn same_optimize_source_metadata(stored: &IndexMetadata, source: &IndexMetadata) -> bool {
    if stored.uuid != source.uuid {
        return false;
    }
    if stored.created_at == source.created_at {
        return stored == source;
    }
    if stored.created_at.map(|time| time.timestamp_millis())
        != source.created_at.map(|time| time.timestamp_millis())
    {
        return false;
    }
    let mut source = source.clone();
    source.created_at = stored.created_at;
    stored == &source
}

/// Optimize opens committed sources in the planned snapshot. Its listing
/// supplies their bounds, including FRI remapping and coverage whose build
/// snapshot has been cleaned up. Other inputs need independent evidence.
pub(super) async fn normalize_optimize_source_coverage(
    dataset: &Dataset,
    segments: &mut [IndexMetadata],
) -> Result<()> {
    let listing = load_all_indices(dataset).await?;
    for segment in segments {
        let in_listing = if dataset.staged_indices.is_none() {
            listing
                .iter()
                .any(|stored| same_optimize_source_metadata(stored, segment))
        } else {
            listing.contains(segment)
        };
        if !in_listing {
            let unverified =
                unverified_coverage(dataset, segment, None, None, &[], true, None).await?;
            withdraw_unverified_coverage(segment, &unverified);
        }
    }
    Ok(())
}

fn withdraw_unverified_coverage(segment: &mut IndexMetadata, unverified: &RoaringBitmap) {
    if !unverified.is_empty()
        && let Some(coverage) = &mut segment.fragment_bitmap
    {
        tracing::warn!(
            index = segment.name,
            segment = %segment.uuid,
            fragments = ?unverified,
            "Staged index coverage could not be verified; these fragments will be scanned",
        );
        *coverage -= unverified;
    }
}

/// The fragments of a segment's build snapshot that the recorded rewrites
/// chained into `fragment`, which compaction produced after the build at
/// `version`: each source the snapshot does not hold is followed back to the
/// group, recorded at or after `version`, that produced it. `None` when a link
/// is missing, a source neither the snapshot holds nor a recorded group
/// produced, so the segment's rows there cannot be traced to the build.
///
/// A group that produced several fragments gives them the same sources, so
/// repeated compactions reach a fragment along many paths: each fragment is
/// followed once, which keeps the work within the fragments the history names.
fn sources_at_build(
    versions: &[FragReuseVersion],
    version: u64,
    fragment: u32,
    is_built: impl Fn(u32) -> bool,
) -> Option<Vec<u32>> {
    let mut sources = Vec::new();
    let mut visited = RoaringBitmap::new();
    let mut pending = vec![fragment];
    while let Some(fragment) = pending.pop() {
        if !visited.insert(fragment) {
            continue;
        }
        if is_built(fragment) {
            sources.push(fragment);
            continue;
        }
        let group = versions
            .iter()
            .filter(|reuse| reuse.dataset_version >= version)
            .flat_map(|reuse| reuse.groups.iter())
            .find(|group| {
                group
                    .new_frags
                    .iter()
                    .any(|produced| produced.id as u32 == fragment)
            })?;
        pending.extend(group.old_frags.iter().map(|source| source.id as u32));
    }
    Some(sources)
}

/// Like [`sources_at_build`], also following committed row-id-domain fragment
/// moves (`Rewrite` and pure `RewriteRows` `Update`) when `row_id_moves` is
/// supplied for a row-id-domain segment on a stable-row-id table.
fn sources_at_build_with_moves(
    versions: &[FragReuseVersion],
    row_id_moves: Option<&BTreeMap<u64, Vec<RowIdFragmentMove>>>,
    version: u64,
    fragment: u32,
    is_built: impl Fn(u32) -> bool,
) -> Option<Vec<u32>> {
    let mut sources = Vec::new();
    let mut visited = RoaringBitmap::new();
    let mut pending = vec![fragment];
    while let Some(fragment) = pending.pop() {
        if !visited.insert(fragment) {
            continue;
        }
        if is_built(fragment) {
            sources.push(fragment);
            continue;
        }
        if let Some(group) = versions
            .iter()
            .filter(|reuse| reuse.dataset_version >= version)
            .flat_map(|reuse| reuse.groups.iter())
            .find(|group| {
                group
                    .new_frags
                    .iter()
                    .any(|produced| produced.id as u32 == fragment)
            })
        {
            pending.extend(group.old_frags.iter().map(|source| source.id as u32));
            continue;
        }
        let mv = row_id_moves?
            .range((version + 1)..)
            .flat_map(|(_, moves)| moves.iter())
            .find(|mv| mv.new_frags.contains(&fragment))?;
        pending.extend(mv.old_frags.iter().copied());
    }
    Some(sources)
}

/// The versions each covered fragment's index entries describe: its segments'
/// versions, or for a fragment compactions or row-id-domain moves produced
/// after the build, the fragments of the segment's version that supplied its
/// rows through every recorded move in between. Every contributing build must
/// be checked, since they may have indexed different data. `None` records a
/// contribution whose build version has been cleaned up, or whose chain of
/// moves is not fully recorded.
///
/// Also returns `auxiliary_sources`: fragments pulled into provenance solely
/// as inputs to a traced move (not directly listed in any segment's bitmap),
/// so a surviving source of an `Update` move never leaks into the caller's
/// `fresh` set if the segment did not cover it directly.
async fn build_provenance<T: TableVersion>(
    history: &mut History<'_, T>,
    frag_reuse_index: &CompactFragReuseIndex,
    row_id_moves: &BTreeMap<u64, Vec<RowIdFragmentMove>>,
    segments: &[IndexMetadata],
) -> Result<(HashMap<u32, Vec<Option<u64>>>, HashSet<u32>)> {
    let uses_stable_row_ids = history.table.manifest().uses_stable_row_ids();
    let mut direct_fragments = RoaringBitmap::new();
    for segment in segments {
        if let Some(bitmap) = &segment.fragment_bitmap {
            direct_fragments |= bitmap;
        }
    }
    let mut provenance = HashMap::new();
    let mut auxiliary_sources = HashSet::new();
    for segment in segments {
        let version = segment.dataset_version;
        let built_at = history.at(version).await?;
        let segment_moves = (uses_stable_row_ids
            && segment.can_follow_stable_row_ids()
            && !row_id_moves.is_empty())
        .then_some(row_id_moves);
        for fragment in segment.fragment_bitmap.iter().flatten() {
            let Some(built_at) = &built_at else {
                provenance
                    .entry(fragment)
                    .or_insert_with(|| Vec::with_capacity(1))
                    .push(None);
                continue;
            };
            let sources = sources_at_build_with_moves(
                &frag_reuse_index.details.versions,
                segment_moves,
                version,
                fragment,
                |id| built_at.fragment(id).is_some(),
            );
            match sources {
                Some(sources) => {
                    for source in sources {
                        if !direct_fragments.contains(source) {
                            auxiliary_sources.insert(source);
                        }
                        provenance
                            .entry(source)
                            .or_insert_with(|| Vec::with_capacity(1))
                            .push(Some(version));
                    }
                }
                None => {
                    provenance
                        .entry(fragment)
                        .or_insert_with(|| Vec::with_capacity(1))
                        .push(None);
                }
            }
        }
    }
    for versions in provenance.values_mut() {
        versions.sort_unstable();
        versions.dedup();
    }
    Ok((provenance, auxiliary_sources))
}

/// The current fragments holding rows the segments indexed whose indexed data
/// is shown unchanged since, following each covered fragment through the
/// compactions (and, for row-id-domain segments on stable-row-id tables,
/// non-deferred rewrites and pure `RewriteRows` updates) that moved its rows.
/// Every move's inputs and the final fragments must each match the version
/// their entries describe ([`indexed_data_differs`]). A changed input, or a
/// manifest the comparison needs that was cleaned up, leaves out every
/// fragment its move produced.
pub(crate) async fn fresh_fragments<T: TableVersion>(
    dataset: &T,
    frag_reuse_index: &CompactFragReuseIndex,
    segments: &[IndexMetadata],
) -> Result<RoaringBitmap> {
    let mut history = History::new(dataset).await?;
    fresh_fragments_in_history(&mut history, frag_reuse_index, segments).await
}

fn remove_followed(
    following: &mut HashMap<u32, Vec<Option<u64>>>,
    version_refs: &mut HashMap<u64, usize>,
    fragment: u32,
) -> Option<Vec<Option<u64>>> {
    let recorded_versions = following.remove(&fragment)?;
    for version in recorded_versions.iter().flatten() {
        if let Some(count) = version_refs.get_mut(version) {
            *count -= 1;
            if *count == 0 {
                version_refs.remove(version);
            }
        }
    }
    Some(recorded_versions)
}

fn record_followed(
    following: &mut HashMap<u32, Vec<Option<u64>>>,
    version_refs: &mut HashMap<u64, usize>,
    fragment: u32,
    recorded: Option<u64>,
) {
    let recorded_versions = following
        .entry(fragment)
        .or_insert_with(|| Vec::with_capacity(1));
    if !recorded_versions.contains(&recorded) {
        recorded_versions.push(recorded);
        if let Some(version) = recorded {
            *version_refs.entry(version).or_insert(0) += 1;
        }
    }
}

async fn fresh_fragments_in_history<T: TableVersion>(
    history: &mut History<'_, T>,
    frag_reuse_index: &CompactFragReuseIndex,
    segments: &[IndexMetadata],
) -> Result<RoaringBitmap> {
    fragments_with_freshness(
        history,
        frag_reuse_index,
        segments,
        RoaringBitmap::new(),
        Freshness::Verified,
    )
    .await
}

#[derive(PartialEq, Eq)]
enum Freshness {
    Verified,
    Unverified,
}

/// Select live fragments reached by these sources according to the freshness
/// of their contributing builds.
async fn fragments_with_freshness<T: TableVersion>(
    history: &mut History<'_, T>,
    frag_reuse_index: &CompactFragReuseIndex,
    segments: &[IndexMetadata],
    unverified_sources: RoaringBitmap,
    required: Freshness,
) -> Result<RoaringBitmap> {
    let pinned_snapshots: HashSet<u64> = history.snapshots.keys().copied().collect();
    let mut indexed = HashSet::new();
    for segment in segments {
        indexed.extend(indexed_field_ids(
            &history.table.manifest().schema,
            &segment.fields,
            &segment.covering_fields,
        )?);
    }
    let indexed_vec: Vec<i32> = indexed.iter().copied().collect();

    // Only walk committed transactions for row-id-domain moves when a
    // row-id-domain segment on a stable-row-id table has a fragment absent
    // from its build snapshot and not already traced by `frag_reuse_index`.
    let current_version = history.table.manifest().version;
    let uses_stable_row_ids = history.table.manifest().uses_stable_row_ids();
    let mut min_row_id_build_version: Option<u64> = None;
    if uses_stable_row_ids {
        for segment in segments {
            if !segment.can_follow_stable_row_ids() || segment.dataset_version >= current_version {
                continue;
            }
            let Some(built_at) = history.at(segment.dataset_version).await? else {
                continue;
            };
            let has_untraced_fragment = segment.fragment_bitmap.iter().flatten().any(|fragment| {
                sources_at_build(
                    &frag_reuse_index.details.versions,
                    segment.dataset_version,
                    fragment,
                    |id| built_at.fragment(id).is_some(),
                )
                .is_none()
            });
            if has_untraced_fragment {
                min_row_id_build_version = Some(
                    min_row_id_build_version.map_or(segment.dataset_version, |min| {
                        min.min(segment.dataset_version)
                    }),
                );
            }
        }
    }
    let row_id_moves = match min_row_id_build_version {
        Some(min_version) => {
            collect_row_id_moves_by_version(history, min_version, &indexed_vec).await?
        }
        None => BTreeMap::new(),
    };

    // Every followed fragment's contributing versions; a `None` contribution
    // prevents it from being shown fresh.
    let (mut following, mut auxiliary_sources) =
        build_provenance(history, frag_reuse_index, &row_id_moves, segments).await?;
    for source in unverified_sources {
        auxiliary_sources.remove(&source);
        following.entry(source).or_default().push(None);
    }
    let mut version_refs: HashMap<u64, usize> = HashMap::new();
    for version in following.values().flatten().flatten() {
        *version_refs.entry(*version).or_insert(0) += 1;
    }

    let mut fri_by_commit: BTreeMap<u64, Vec<&FragReuseVersion>> = BTreeMap::new();
    for version in &frag_reuse_index.details.versions {
        fri_by_commit
            .entry(version.dataset_version.saturating_add(1))
            .or_default()
            .push(version);
    }

    let mut all_commit_versions: Vec<u64> = fri_by_commit
        .keys()
        .chain(row_id_moves.keys())
        .copied()
        .collect();
    all_commit_versions.sort_unstable();
    all_commit_versions.dedup();

    for commit_version in all_commit_versions {
        let mut fri_produced: HashSet<u32> = HashSet::new();
        if let Some(fri_versions) = fri_by_commit.get(&commit_version) {
            for version in fri_versions {
                let ours = version
                    .groups
                    .iter()
                    .filter(|group| {
                        group
                            .old_frags
                            .iter()
                            .any(|fragment| following.contains_key(&(fragment.id as u32)))
                    })
                    .collect::<Vec<_>>();
                if ours.is_empty() {
                    continue;
                }
                let before_commit = history.at(version.dataset_version).await?;
                let produced = ours
                    .iter()
                    .flat_map(|group| group.new_frags.iter())
                    .map(|fragment| fragment.id as u32);
                let committed = match before_commit {
                    Some(_) => {
                        history
                            .rewrite_commit(version.dataset_version, produced)
                            .await?
                    }
                    None => None,
                };
                for group in ours {
                    let mut stale = committed.is_none();
                    for old in &group.old_frags {
                        let old = old.id as u32;
                        let (Some(recorded_versions), Some(before_commit)) = (
                            remove_followed(&mut following, &mut version_refs, old),
                            &before_commit,
                        ) else {
                            continue;
                        };
                        for recorded in recorded_versions {
                            stale |= match recorded {
                                None => true,
                                Some(recorded) => match history.at(recorded).await? {
                                    None => true,
                                    Some(against) => {
                                        indexed_data_differs(
                                            &against,
                                            before_commit,
                                            old,
                                            &indexed,
                                            None,
                                        )
                                        .await?
                                    }
                                },
                            };
                        }
                    }
                    for new in &group.new_frags {
                        let new = new.id as u32;
                        fri_produced.insert(new);
                        auxiliary_sources.remove(&new);
                        // The merge can retain both directly indexed entries and entries
                        // remapped from older inputs. Neither contribution can vouch for
                        // the other's freshness, including when either is undated.
                        let recorded = committed.filter(|_| !stale);
                        record_followed(&mut following, &mut version_refs, new, recorded);
                    }
                }
            }
        }

        if let Some(moves) = row_id_moves.get(&commit_version) {
            for mv in moves {
                if mv.retires_old_frags && mv.new_frags.iter().all(|id| fri_produced.contains(id)) {
                    continue;
                }
                if !mv.old_frags.iter().all(|old| following.contains_key(old)) {
                    continue;
                }
                let after_retained = history.retained.binary_search(&commit_version).is_ok();
                let before_commit = history.at(commit_version - 1).await?;
                let mut stale = before_commit.is_none() || !after_retained;
                for &old in &mv.old_frags {
                    let recorded_versions = if mv.retires_old_frags {
                        remove_followed(&mut following, &mut version_refs, old)
                    } else {
                        following.get(&old).cloned()
                    };
                    let (Some(recorded_versions), Some(before_commit)) =
                        (recorded_versions, &before_commit)
                    else {
                        stale = true;
                        continue;
                    };
                    for recorded in recorded_versions {
                        stale |= match recorded {
                            None => true,
                            Some(recorded) => match history.at(recorded).await? {
                                None => true,
                                Some(against) => {
                                    indexed_data_differs(
                                        &against,
                                        before_commit,
                                        old,
                                        &indexed,
                                        None,
                                    )
                                    .await?
                                }
                            },
                        };
                    }
                }
                for &new in &mv.new_frags {
                    auxiliary_sources.remove(&new);
                    let recorded = (!stale).then_some(commit_version);
                    record_followed(&mut following, &mut version_refs, new, recorded);
                }
            }
        }

        // Release snapshots opened during replay once no future hop or
        // remaining entry in `following` can reference them.
        history.snapshots.retain(|&version, _| {
            version >= commit_version
                || pinned_snapshots.contains(&version)
                || version_refs.contains_key(&version)
        });
    }

    let current = history.current();
    let mut candidates = RoaringBitmap::new();
    let mut by_version: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
    let mut reached = RoaringBitmap::new();
    for (fragment, recorded_versions) in following {
        // A fragment no longer in the manifest is dropped from coverage anyway,
        // and a surviving source pulled in only to validate an Update move must
        // not be emitted as fresh unless the segment actually covered it.
        if current.fragment(fragment).is_none() || auxiliary_sources.contains(&fragment) {
            continue;
        }
        if required == Freshness::Unverified {
            reached.insert(fragment);
        }
        if recorded_versions.iter().any(Option::is_none) {
            continue;
        }
        candidates.insert(fragment);
        for recorded in recorded_versions.into_iter().flatten() {
            by_version.entry(recorded).or_default().push(fragment);
        }
    }

    // Release replay snapshots not referenced by final validation before
    // opening each surviving output version's snapshot one at a time.
    history.snapshots.retain(|version, _| {
        pinned_snapshots.contains(version) || by_version.contains_key(version)
    });

    for (recorded, fragments) in by_version {
        let against = history.at(recorded).await?;
        for fragment in fragments {
            if !candidates.contains(fragment) {
                continue;
            }
            let differs = match &against {
                None => true,
                Some(against) => {
                    indexed_data_differs(against, &current, fragment, &indexed, None).await?
                }
            };
            if differs {
                candidates.remove(fragment);
            }
        }
        drop(against);
        if !pinned_snapshots.contains(&recorded) {
            history.snapshots.remove(&recorded);
        }
    }
    history
        .snapshots
        .retain(|version, _| pinned_snapshots.contains(version));
    match required {
        Freshness::Verified => Ok(candidates),
        Freshness::Unverified => Ok(reached - candidates),
    }
}

/// Resolve the field ids a segment's staleness check must consider: the subtree of
/// every field the segment declares, keyed and carried alike (see
/// [`IndexSegment::fields`] and [`IndexSegment::covering_fields`]). A covered
/// segment's carried columns can go stale independently of its keyed column, so
/// checking only the keyed subtree would leave a fragment covered after a carried
/// column was rewritten, and the segment would answer with the obsolete value.
fn indexed_field_ids(
    schema: &LanceSchema,
    fields: &[i32],
    carried: &[i32],
) -> Result<HashSet<i32>> {
    let mut indexed_field_ids = HashSet::new();
    for field_id in fields.iter().chain(carried) {
        let field = schema.field_by_id(*field_id).ok_or_else(|| {
            Error::invalid_input(format!(
                "CreateIndex: field id {field_id} does not exist in the current schema"
            ))
        })?;
        collect_subtree_field_ids(field, &mut indexed_field_ids);
    }
    Ok(indexed_field_ids)
}

/// Drops from each segment's coverage the fragments whose indexed data changed
/// since it was built. `historically_missing_exempt` names fragments compaction
/// created after the segments were built, whose absence from a segment's
/// history is expected rather than stale.
pub(crate) async fn prune_stale_segment_coverage(
    dataset: &Dataset,
    segments: &mut [IndexSegment],
    prune_historically_missing: bool,
    historically_missing_exempt: &RoaringBitmap,
    prune_newer_overlays: bool,
) -> Result<()> {
    let current_fragments = dataset
        .fragments()
        .iter()
        .map(|fragment| (fragment.id as u32, fragment))
        .collect::<HashMap<_, _>>();
    // Under a tagged fragment reuse history a segment's bitmap is provenance:
    // a fragment it names that a recorded transition retired is not stale,
    // its rows translate to the transition's destinations when the segment
    // is opened. Such a fragment is on the entry's lineage (the sources and
    // destinations of every transition); a retired fragment off the lineage
    // (a bare rewrite of uncovered data, a whole-fragment delete) holds
    // nothing the segment can reach and is pruned as before.
    let lineage = load_all_indices(dataset)
        .await?
        .iter()
        .find(|index| lance_table::system_index::frag_reuse::metadata::is_tagged(index))
        .and_then(|entry| entry.fragment_bitmap.clone());
    let historical_versions = segments
        .iter()
        .map(IndexSegment::dataset_version)
        .filter(|version| *version < dataset.manifest.version)
        .collect::<HashSet<_>>();

    let mut shared_reuse: Option<Arc<CompactFragReuseIndex>> = None;
    let mut shared_history: Option<History<'_, Dataset>> = None;

    for version in historical_versions {
        let historical = match dataset.checkout_version(version).await {
            Ok(historical) => historical,
            // Cleaned up: nothing the segments built there cover can be shown
            // unchanged, so they cover nothing and those rows are scanned.
            Err(Error::DatasetNotFound { .. } | Error::NotFound { .. }) => {
                for segment in segments
                    .iter_mut()
                    .filter(|segment| segment.dataset_version() == version)
                {
                    segment.fragment_bitmap_mut().clear();
                }
                continue;
            }
            Err(error) => {
                return Err(Error::invalid_input(format!(
                    "CreateIndex: cannot validate segment coverage built at dataset version \
                     {version}: {error}"
                )));
            }
        };
        let historical_fragments = historical
            .fragments()
            .iter()
            .map(|fragment| (fragment.id as u32, fragment))
            .collect::<HashMap<_, _>>();

        for segment in segments
            .iter_mut()
            .filter(|segment| segment.dataset_version() == version)
        {
            let row_id_fresh = if prune_historically_missing
                && dataset.manifest.uses_stable_row_ids()
            {
                let segment_meta = segment.clone().into_metadata("");
                let has_live_missing = segment_meta.can_follow_stable_row_ids()
                    && segment.fragment_bitmap().iter().any(|fragment_id| {
                        !historical_fragments.contains_key(&fragment_id)
                            && !historically_missing_exempt.contains(fragment_id)
                            && current_fragments.contains_key(&fragment_id)
                    });
                if has_live_missing {
                    let reuse = match &shared_reuse {
                        Some(reuse) => reuse,
                        None => {
                            let loaded =
                                match dataset.open_frag_reuse_index(&NoOpMetricsCollector).await? {
                                    Some(reuse) => reuse,
                                    None => Arc::new(CompactFragReuseIndex::try_new(
                                        Uuid::nil(),
                                        FragReuseIndexDetails { versions: vec![] },
                                    )?),
                                };
                            shared_reuse.insert(loaded)
                        }
                    };
                    let history = match &mut shared_history {
                        Some(history) => history,
                        None => shared_history.insert(History::new(dataset).await?),
                    };
                    history
                        .snapshots
                        .entry(version)
                        .or_insert_with(|| Arc::new(Snapshot::new(historical.clone())));
                    Some(
                        fresh_fragments_in_history(
                            history,
                            reuse.as_ref(),
                            std::slice::from_ref(&segment_meta),
                        )
                        .await?,
                    )
                } else {
                    None
                }
            } else {
                None
            };
            let indexed_field_ids = indexed_field_ids(
                dataset.schema(),
                segment.fields(),
                segment.covering_fields(),
            )?
            .into_iter()
            .collect::<Vec<_>>();
            let mut stale_fragments = Vec::new();
            for fragment_id in segment.fragment_bitmap().iter() {
                let historical_fragment = historical_fragments.get(&fragment_id);
                if historical_fragment.is_none()
                    && !historically_missing_exempt.contains(fragment_id)
                {
                    if prune_historically_missing
                        && !row_id_fresh
                            .as_ref()
                            .is_some_and(|fresh| fresh.contains(fragment_id))
                    {
                        stale_fragments.push(fragment_id);
                    }
                    continue;
                }
                let Some(current_fragment) = current_fragments.get(&fragment_id) else {
                    if !lineage
                        .as_ref()
                        .is_some_and(|lineage| lineage.contains(fragment_id))
                    {
                        stale_fragments.push(fragment_id);
                    }
                    continue;
                };
                // A fragment the remap added may have no counterpart at
                // this version to compare; the overlay check still applies.
                let changed_files = historical_fragment.is_some_and(|historical_fragment| {
                    !same_field_files(
                        &historical.manifest,
                        historical_fragment,
                        &dataset.manifest,
                        current_fragment,
                        &indexed_field_ids,
                    )
                });
                let changed_overlays = prune_newer_overlays
                    && has_overlay_newer_than(
                        current_fragment,
                        version,
                        &indexed_field_ids,
                        dataset.schema(),
                    );
                if changed_files || changed_overlays {
                    stale_fragments.push(fragment_id);
                    continue;
                }
                if let Some(historical_fragment) = historical_fragment
                    && revives_rows(&historical, dataset, historical_fragment, current_fragment)
                        .await?
                {
                    stale_fragments.push(fragment_id);
                }
            }
            for fragment_id in stale_fragments {
                segment.fragment_bitmap_mut().remove(fragment_id);
            }
        }
        if let Some(history) = &mut shared_history
            && version != dataset.manifest.version
        {
            history.snapshots.remove(&version);
        }
    }
    Ok(())
}

/// Validate staged (uncommitted) segments against the current snapshot on a
/// table with a tagged fragment reuse history.
///
/// A staged segment was built at its own dataset version; every commit
/// since then may have moved its rows (a rewrite recording a transition:
/// the provenance stays and translates) or rewritten an indexed column in
/// place (the values it holds are stale: the transition's coverage is
/// withdrawn). Those are the conflict resolver's own rules for an index
/// committed from an old read version, so the segments are replayed through
/// it: a CreateIndex of the segments at the oldest build version, checked
/// against every transaction up to this snapshot. The returned segments
/// carry the corrected bitmaps; their addresses are still the ones they
/// were built with, which the merge translates. A rewrite the rules cannot
/// carry the segment across (a bare compaction of a fragment it covers, or a
/// group it covers only partly) means the segment must be rebuilt, as does a
/// version in the window that can no longer be read. The cost is
/// proportional to the commits crossed. On a table without a tagged history
/// nothing is replayed: coverage is reconciled when the segments commit.
pub(crate) async fn replay_staged_segments(
    dataset: &Dataset,
    mut segments: Vec<IndexMetadata>,
) -> Result<Vec<IndexMetadata>> {
    for segment in &mut segments {
        super::fts_covering::reconcile_staged_fields(dataset, segment).await?;
    }
    let tagged = load_all_indices(dataset)
        .await?
        .iter()
        .any(lance_table::system_index::frag_reuse::metadata::is_tagged);
    if !tagged {
        return Ok(segments);
    }
    // One replay per build version: a segment is carried across the commits
    // it did not see, so a segment built after a rewrite is not withdrawn for
    // it again.
    let mut by_build_version: BTreeMap<u64, Vec<IndexMetadata>> = BTreeMap::new();
    for segment in segments {
        by_build_version
            .entry(segment.dataset_version)
            .or_default()
            .push(segment);
    }
    let mut validated = Vec::new();
    for (read_version, group) in by_build_version {
        if read_version >= dataset.manifest.version {
            validated.extend(group);
        } else {
            validated.extend(replay_staged_segments_from(dataset, read_version, group).await?);
        }
    }
    Ok(validated)
}

async fn replay_staged_segments_from(
    dataset: &Dataset,
    read_version: u64,
    segments: Vec<IndexMetadata>,
) -> Result<Vec<IndexMetadata>> {
    let rebuild = |version: u64, error: &Error| {
        Error::invalid_input(format!(
            "staged index segments built at dataset version {read_version} cannot be carried \
             across version {version}: {error}. Rebuild the segments from the current dataset"
        ))
    };
    let read_dataset = dataset
        .checkout_version(read_version)
        .await
        .map_err(|error| rebuild(read_version, &error))?;
    let transaction = Transaction::new(
        read_version,
        Operation::CreateIndex {
            new_indices: segments,
            removed_indices: vec![],
        },
        None,
    );
    let mut rebase = crate::io::commit::conflict_resolver::TransactionRebase::try_new(
        &read_dataset,
        transaction,
        None,
    )
    .await?
    .for_staged_replay();
    rebase.load_current_lineage(dataset).await?;
    let (_, transactions) = crate::io::commit::load_and_sort_new_transactions(
        &read_dataset,
        crate::io::commit::TransactionReadSource::SessionCache,
    )
    .await
    .map_err(|error| rebuild(read_version, &error))?;
    let snapshot = dataset.manifest.version;
    let window: Vec<_> = transactions
        .into_iter()
        .filter(|(version, _)| *version <= snapshot)
        .collect();
    // The listing only knows the manifests that still exist. A version
    // cleaned up between the build and the snapshot leaves no trace in it,
    // and whatever that commit did to the indexed columns cannot be
    // replayed: the history has to be complete, one manifest per version.
    let gone = || {
        Error::invalid_input(
            "its manifest is gone (cleaned up), so the commits since the build cannot be replayed",
        )
    };
    let mut expected = read_version + 1;
    for (version, _) in &window {
        if *version != expected {
            return Err(rebuild(expected, &gone()));
        }
        expected += 1;
    }
    if expected != snapshot + 1 {
        return Err(rebuild(expected, &gone()));
    }
    for (version, transaction) in &window {
        rebase
            .check_txn(transaction, *version)
            .map_err(|error| match error {
                Error::RetryableCommitConflict { .. } | Error::CommitConflict { .. } => {
                    rebuild(*version, &error)
                }
                other => other,
            })?;
    }
    match rebase.finish(dataset).await?.operation {
        Operation::CreateIndex { new_indices, .. } => Ok(new_indices),
        _ => unreachable!("a CreateIndex rebase yields a CreateIndex"),
    }
}

#[cfg(test)]
mod tests;
