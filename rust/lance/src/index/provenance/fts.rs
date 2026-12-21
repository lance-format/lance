// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::Arc;

use arrow_schema::DataType;
use futures::FutureExt;
use futures::future::BoxFuture;
use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use lance_index::metrics::NoOpMetricsCollector;
use lance_table::format::overlay::staleness::remove_overlay_stale_frags;
use lance_table::format::{Fragment, IndexMetadata, RowDatasetVersionMeta};
use roaring::RoaringBitmap;
use tokio::sync::{Mutex, OnceCell};
use uuid::Uuid;

use crate::dataset::transaction::{
    Operation, RewriteGroup, RewrittenIndex, Transaction, UpdateMode,
};
use crate::index::DatasetIndexInternalExt;
use crate::index::frag_reuse_reader::FragmentReuseIndex;
use crate::index::loading::load_all_indices;
use crate::index::scalar::inverted::{FtsDocumentProofBudget, prove_fts_document_coverage};
use crate::index::segment::{index_is_usable, segment_has_inverted_details};
use crate::{Dataset, Error, Result};

use super::{read_index_publication, same_optimize_source_metadata, same_physical_segment};

pub(in crate::index) fn is_plain_address_fts(index: &IndexMetadata) -> bool {
    index.covering_fields.is_empty()
        && index.results_are_row_addrs()
        && segment_has_inverted_details(index)
        && index_is_usable(index)
}

pub(in crate::index) fn plain_fts_coverage_requires_verification(index: &IndexMetadata) -> bool {
    is_plain_address_fts(index)
        && index
            .fragment_bitmap
            .as_ref()
            .is_some_and(|bitmap| !bitmap.is_empty())
}

/// Copyable source coverage and the fragments to rebuild on one optimize snapshot.
pub(in crate::index) struct PlainFtsMergeCoverage {
    pub(in crate::index) copyable: HashMap<Uuid, RoaringBitmap>,
    pub(in crate::index) missing: RoaringBitmap,
}

impl PlainFtsMergeCoverage {
    pub(in crate::index) fn missing_fragments(&self, dataset: &Dataset) -> Vec<Fragment> {
        dataset
            .fragments()
            .iter()
            .filter(|fragment| self.missing.contains(fragment.id as u32))
            .cloned()
            .collect()
    }
}

/// The live coverage a merge can copy from each committed plain FTS input.
/// Other inputs keep their existing merge path and build watermark.
pub(in crate::index) async fn plain_fts_merge_source_coverage(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
) -> Result<Option<PlainFtsMergeCoverage>> {
    let Some(reference) = segments.first() else {
        return Ok(None);
    };
    if !dataset.manifest.uses_stable_row_ids()
        || dataset.staged_indices.is_some()
        || segments
            .iter()
            .any(|index| index.name != reference.name || !is_plain_address_fts(index))
    {
        return Ok(None);
    }
    let stored = load_all_indices(dataset).await?;
    let mut committed_group = stored.iter().filter(|index| index.name == reference.name);
    if stored
        .iter()
        .any(lance_table::system_index::frag_reuse::metadata::is_tagged)
        || committed_group.clone().count() != segments.len()
        || !committed_group.all(|stored| {
            segments
                .iter()
                .any(|source| same_optimize_source_metadata(stored, source))
        })
    {
        return Ok(None);
    }
    let withdrawals = dataset.fts_withdrawals(&reference.name).await?;
    let listing = dataset.derive_index_listing(stored).await?;
    let has_overlays = dataset
        .fragments()
        .iter()
        .any(|fragment| !fragment.overlays.is_empty());
    let mut copyable = HashMap::with_capacity(segments.len());
    let mut missing = dataset.fragment_bitmap().as_ref().clone();
    for &source in segments {
        let Some(mut coverage) = listing
            .indices
            .iter()
            .find(|index| index.uuid == source.uuid)
            .and_then(|index| index.effective_fragment_bitmap(dataset.fragment_bitmap()))
        else {
            return Ok(None);
        };
        if let Some(removed) = withdrawals.get(&source.uuid) {
            coverage -= removed;
        }
        if has_overlays && !coverage.is_empty() {
            // Address remapping does not incorporate overlays. Use the source
            // watermark, treating every committed overlay as newer when the
            // source version is foreign or otherwise incomparable.
            let mut overlay_reference = Cow::Borrowed(source);
            if local_build_version(dataset, source).is_none() {
                overlay_reference.to_mut().dataset_version = 0;
            }
            remove_overlay_stale_frags(
                &mut coverage,
                dataset.fragments(),
                overlay_reference.as_ref(),
                dataset.schema(),
            );
        }
        missing -= &coverage;
        copyable.insert(source.uuid, coverage);
    }
    Ok(Some(PlainFtsMergeCoverage { copyable, missing }))
}

fn local_build_version(dataset: &Dataset, index: &IndexMetadata) -> Option<u64> {
    (index.base_id.is_none() && index.dataset_version <= dataset.manifest.version)
        .then_some(index.dataset_version)
}

fn rewrite_candidates(
    dataset: &Dataset,
    index: &IndexMetadata,
    claimed: &RoaringBitmap,
) -> RoaringBitmap {
    let fragments = dataset.fragments();
    let build_version = local_build_version(dataset, index);
    claimed
        .iter()
        .filter(|&id| {
            fragments
                .binary_search_by_key(&u64::from(id), |fragment| fragment.id)
                .is_ok_and(|position| {
                    !can_rule_out_late_row_rewrite(&fragments[position], build_version)
                })
        })
        .collect()
}

/// Fragment claims that cannot be ruled out as late row moves from metadata alone.
pub(in crate::index) fn plain_fts_rewrite_candidates(
    dataset: &Dataset,
    index: &IndexMetadata,
) -> RoaringBitmap {
    if plain_fts_coverage_requires_verification(index)
        && let Some(claimed) = &index.fragment_bitmap
    {
        rewrite_candidates(dataset, index, claimed)
    } else {
        RoaringBitmap::new()
    }
}

/// Identify local fragments whose physical addresses were allocated by this
/// update and whose files and rows still match that immediate output.
async fn unchanged_row_rewrite_outputs(dataset: &Dataset, version: u64) -> Result<RoaringBitmap> {
    let outputs: Result<RoaringBitmap> = async {
        let after = dataset.checkout_version(version).await?;
        let transaction = after.read_transaction_by_version(version).await?;
        if !transaction.is_some_and(|transaction| {
            matches!(
                transaction.operation,
                Operation::Update {
                    update_mode: Some(UpdateMode::RewriteRows),
                    ..
                }
            )
        }) {
            return Ok(RoaringBitmap::new());
        }
        let before = dataset.checkout_version(version - 1).await?;
        let new_fragments = after.fragment_bitmap().as_ref() - before.fragment_bitmap().as_ref();
        Ok(new_fragments
            .into_iter()
            .filter(|&id| {
                let id = u64::from(id);
                after.find_fragment(id) == dataset.find_fragment(id)
            })
            .collect())
    }
    .await;
    match outputs {
        Err(error)
            if matches!(
                error.find_root(),
                lance_core::Error::NotFound { .. }
                    | lance_core::Error::DatasetNotFound { .. }
                    | lance_core::Error::VersionNotFound { .. }
            ) =>
        {
            Ok(RoaringBitmap::new())
        }
        result => result,
    }
}

/// Older optimizers could keep the oldest watermark after indexing a moved
/// fragment into a new segment. Require a complete physical document set for
/// unmodified rewrite outputs. A document count, an old receipt, or the
/// later merge transaction's own bitmap cannot prove that set.
async fn prove_older_fts_merge(
    dataset: &Dataset,
    index: &IndexMetadata,
    build_version: u64,
    candidates: &RoaringBitmap,
    rewrite_outputs: &mut HashMap<u64, RoaringBitmap>,
    budget: &mut FtsDocumentProofBudget,
) -> Result<RoaringBitmap> {
    let [field] = index.fields.as_slice() else {
        return Ok(RoaringBitmap::new());
    };
    if !index.local_fragment_aliases.is_empty()
        || !dataset.schema().field_by_id(*field).is_some_and(|field| {
            matches!(
                field.data_type(),
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
            )
        })
    {
        return Ok(RoaringBitmap::new());
    }

    // Each distinct update can require reading its manifest, transaction, and
    // predecessor. Preserve the ordinary residual path beyond this budget.
    const MAX_REWRITE_VERSIONS: usize = 8;
    let mut fragments = HashMap::new();
    let mut remaining_rows = budget.rows;
    for id in candidates {
        let Some(fragment) = dataset.find_fragment(u64::from(id)) else {
            continue;
        };
        if fragment.deletion_file.is_some()
            || !fragment.overlays.is_empty()
            || fragment.files.iter().any(|file| file.base_id.is_some())
        {
            continue;
        }
        let Some(rows) = fragment
            .physical_rows
            .filter(|&rows| rows != 0 && rows <= remaining_rows)
        else {
            continue;
        };
        let Some(updated @ RowDatasetVersionMeta::Inline(_)) =
            &fragment.last_updated_at_version_meta
        else {
            continue;
        };
        let Ok(versions) = updated.load_sequence() else {
            continue;
        };
        let [run] = versions.runs.as_slice() else {
            continue;
        };
        let version = run.version();
        if version <= build_version
            || version > dataset.version_id()
            || versions.len() != rows as u64
        {
            continue;
        }
        let allow_lookup = rewrite_outputs.len() < MAX_REWRITE_VERSIONS;
        let outputs = match rewrite_outputs.entry(version) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) if allow_lookup => {
                entry.insert(unchanged_row_rewrite_outputs(dataset, version).await?)
            }
            Entry::Vacant(_) => continue,
        };
        if outputs.contains(id) {
            remaining_rows -= rows;
            fragments.insert(id, rows as u32);
        }
    }
    prove_fts_document_coverage(dataset, index, fragments, budget).await
}

type Withdrawals = HashMap<Uuid, RoaringBitmap>;
type GroupProof = Arc<OnceCell<Arc<Withdrawals>>>;

/// Tagged siblings must agree about destinations, but unrelated indices must
/// never depend on one another's publication reads.
#[derive(Default)]
pub(crate) struct FtsCoverageCache {
    groups: Mutex<HashMap<String, GroupProof>>,
}

impl Dataset {
    pub(in crate::index) async fn fts_withdrawals(&self, name: &str) -> Result<Arc<Withdrawals>> {
        let base = self
            .staged_indices
            .as_ref()
            .map_or(self, |staged| staged.base.as_ref());
        let proof = {
            let mut groups = base.fts_coverage_withdrawals.groups.lock().await;
            if let Some(proof) = groups.get(name) {
                proof.clone()
            } else {
                groups.entry(name.to_owned()).or_default().clone()
            }
        };
        proof
            .get_or_try_init(|| async {
                let stored = load_all_indices(base).await?;
                let proofs = RemapProofs::default();
                Box::pin(unverified_plain_fts_coverage(
                    base, &stored, name, 0, &proofs,
                ))
                .await
                .map(Arc::new)
            })
            .await
            .cloned()
    }

    /// Apply the proof to query metadata only. Keep the definition and its
    /// tokenizer even when all fragments move to the residual scan.
    pub(crate) async fn verify_fts_coverage(&self, segments: &mut [IndexMetadata]) -> Result<()> {
        if self.manifest.uses_stable_row_ids() {
            for segment in segments {
                if plain_fts_coverage_requires_verification(segment)
                    && let Some(removed) = self
                        .fts_withdrawals(&segment.name)
                        .await?
                        .get(&segment.uuid)
                    && let Some(coverage) = &mut segment.fragment_bitmap
                {
                    *coverage -= removed;
                }
            }
        }
        Ok(())
    }
}

/// Find live fragments that must be scanned despite a plain FTS segment's claim.
/// Old writers granted coverage to the outputs of stable-ID row updates. An
/// eager compaction can then merge those rows with indexed rows, carrying the
/// claim forward without adding the missing documents. Compaction preserves
/// row update versions and the earliest input segment's build watermark.
///
/// The usual case needs only manifest metadata. For a suspect fragment, one
/// CreateIndex record per build version can prove which fragments supplied
/// the same physical segment. A bounded document-address check can also prove
/// coverage for an older merged segment with a different UUID. Otherwise the
/// fragment stays on the residual scan path.
async fn unverified_plain_fts_coverage(
    dataset: &Dataset,
    indices: &[IndexMetadata],
    name: &str,
    depth: usize,
    proofs: &RemapProofs,
) -> Result<Withdrawals> {
    let fri = indices
        .iter()
        .find(|index| index.name == FRAG_REUSE_INDEX_NAME);
    let tagged = match fri.filter(|index| index.index_version == 1) {
        Some(fri) => Some(FragmentReuseIndex::open(dataset, fri).await?),
        None => None,
    };
    let mut group = Vec::new();
    for index in indices
        .iter()
        .filter(|index| index.name == name && plain_fts_coverage_requires_verification(index))
    {
        let Some(claimed) = &index.fragment_bitmap else {
            continue;
        };
        let candidates = match &tagged {
            // Consider each segment's possible destinations independently of
            // format-marker reads, which may fail and be retried between calls.
            Some(tagged) => {
                let ownership = tagged.segment_ownership(claimed);
                rewrite_candidates(
                    dataset,
                    index,
                    &(&ownership.stored | &ownership.descendants),
                )
            }
            None => rewrite_candidates(dataset, index, claimed),
        };
        if tagged.is_some() || !candidates.is_empty() {
            group.push((index, candidates));
        }
    }
    if group.iter().all(|(_, candidates)| candidates.is_empty()) {
        return Ok(HashMap::new());
    }
    let legacy = if fri.is_some_and(|index| index.index_version == 0) {
        dataset.open_frag_reuse_index(&NoOpMetricsCollector).await?
    } else {
        None
    };
    let mut publications = HashMap::new();
    let mut rewrite_outputs = HashMap::new();
    let mut doc_budget = FtsDocumentProofBudget::default();
    let mut unverified = HashMap::new();

    let mut earliest: Option<Option<Dataset>> = None;
    let mut proven_coverage = Vec::with_capacity(group.len());
    for (index, candidates) in &group {
        let mut proven = RoaringBitmap::new();
        if index.base_id.is_some() && tagged.is_none() && legacy.is_none() {
            if earliest.is_none() {
                // Boxed as a trait object: checking out a version nests deep
                // enough to overflow `Send` proofs in callers' crates.
                earliest = Some(earliest_local_snapshot(dataset).boxed().await?);
            }
            if let Some(Some(baseline)) = &earliest {
                proven = prove_inherited_fts_coverage(baseline, index, candidates)
                    .boxed()
                    .await?;
            }
        } else if let Some(version) = local_build_version(dataset, index)
            .filter(|&version| version < dataset.manifest.version)
        {
            let published = match publications.entry(version) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    entry.insert(read_index_publication(dataset, version).await?)
                }
            };
            if let Some(published) = published.as_ref() {
                let built = published.iter().find(|built| {
                    same_physical_segment(built, index)
                        && built.local_fragment_aliases == index.local_fragment_aliases
                });
                if let Some(built) = built {
                    if let Some(bitmap) = &built.fragment_bitmap {
                        proven = bitmap.clone();
                        if let Some(legacy) = &legacy {
                            legacy.remap_fragment_bitmap(&mut proven)?;
                        } else if tagged.is_some()
                            && let Some(claimed) = &index.fragment_bitmap
                        {
                            // Retain withdrawals before translating source provenance.
                            proven &= claimed;
                        }
                    }
                } else if fri.is_none()
                    && published.iter().any(|built| {
                        built.name == index.name
                            && built.fields == index.fields
                            && is_plain_address_fts(built)
                    })
                {
                    proven = prove_older_fts_merge(
                        dataset,
                        index,
                        version,
                        candidates,
                        &mut rewrite_outputs,
                        &mut doc_budget,
                    )
                    .await?;
                }
            }
        }
        if tagged.is_none()
            && legacy.is_none()
            && index.base_id.is_none()
            && depth < MAX_REMAP_DEPTH
            && !(candidates - &proven).is_empty()
        {
            proven |=
                prove_remapped_fts_coverage(dataset, index, depth, proofs).await? & candidates;
        }
        proven_coverage.push(proven);
    }
    if let Some(tagged) = &tagged {
        let proven = tagged.segment_coverage(&proven_coverage);
        let mut incomplete = RoaringBitmap::new();
        for ((_, candidates), proven) in group.iter().zip(proven) {
            incomplete |= candidates - &proven;
        }
        // A tagged destination can need postings from several siblings.
        // Withdrawing any contribution makes the fragment residual for the
        // entire logical index, including siblings that hold other rows.
        if !incomplete.is_empty() {
            for (index, _) in group {
                unverified.insert(index.uuid, incomplete.clone());
            }
        }
    } else {
        for ((index, mut candidates), proven) in group.into_iter().zip(proven_coverage) {
            candidates -= &proven;
            if !candidates.is_empty() {
                unverified.insert(index.uuid, candidates);
            }
        }
    }
    Ok(unverified)
}

/// Remapped segments traced back per proof, which bounds the snapshots one
/// proof can open.
const MAX_REMAP_DEPTH: usize = 4;

type RewriteRecord = Arc<(Vec<RewriteGroup>, Vec<RewrittenIndex>)>;
/// A checked-out version and its index metadata; `None` when not held.
type HeldSnapshot = Option<(Dataset, Arc<Vec<IndexMetadata>>)>;

/// Reads and proofs shared by the remap proofs of one index name, so each
/// version is read once and each earlier snapshot is proven once per depth.
#[derive(Default)]
struct RemapProofs {
    snapshots: Mutex<HashMap<u64, HeldSnapshot>>,
    rewrites: Mutex<HashMap<u64, Option<RewriteRecord>>>,
    withdrawals: Mutex<HashMap<(u64, usize), Arc<Withdrawals>>>,
}

impl RemapProofs {
    async fn snapshot(&self, dataset: &Dataset, version: u64) -> Result<HeldSnapshot> {
        let cached = self.snapshots.lock().await.get(&version).cloned();
        if let Some(cached) = cached {
            return Ok(cached);
        }
        let loaded = match checkout_if_present(dataset, version).await? {
            Some(snapshot) => {
                let indices = load_all_indices(&snapshot).await?;
                Some((snapshot, indices))
            }
            None => None,
        };
        self.snapshots.lock().await.insert(version, loaded.clone());
        Ok(loaded)
    }

    async fn rewrite(&self, dataset: &Dataset, version: u64) -> Result<Option<RewriteRecord>> {
        let cached = self.rewrites.lock().await.get(&version).cloned();
        if let Some(cached) = cached {
            return Ok(cached);
        }
        let rewrite = match dataset.read_transaction_by_version(version).await? {
            Some(Transaction {
                operation:
                    Operation::Rewrite {
                        groups,
                        rewritten_indices,
                        ..
                    },
                ..
            }) => Some(Arc::new((groups, rewritten_indices))),
            _ => None,
        };
        self.rewrites.lock().await.insert(version, rewrite.clone());
        Ok(rewrite)
    }
}

/// Prove a segment that an eager compaction remap published under a new uuid,
/// which no index publication names. Find the rewrite that published it,
/// prove its source segments on the snapshot just before, and carry that
/// coverage through the rewrite groups: a fragment the rewrite kept is the
/// same fragment, and a fragment it wrote holds only rows of its group.
// Boxed: the proof of the earlier snapshot recurses into this one.
fn prove_remapped_fts_coverage<'a>(
    dataset: &'a Dataset,
    index: &'a IndexMetadata,
    depth: usize,
    proofs: &'a RemapProofs,
) -> BoxFuture<'a, Result<RoaringBitmap>> {
    async move {
        let Some(version) = remap_version(dataset, index, proofs).await? else {
            return Ok(RoaringBitmap::new());
        };
        let Some(rewrite) = proofs.rewrite(dataset, version).await? else {
            return Ok(RoaringBitmap::new());
        };
        let (groups, rewritten_indices) = rewrite.as_ref();
        let sources: Vec<Uuid> = rewritten_indices
            .iter()
            .filter(|rewritten| rewritten.new_id == index.uuid)
            .map(|rewritten| rewritten.old_id)
            .collect();
        if sources.is_empty() {
            return Ok(RoaringBitmap::new());
        }
        let Some((before, indices)) = proofs.snapshot(dataset, version - 1).await? else {
            return Ok(RoaringBitmap::new());
        };
        let key = (version - 1, depth + 1);
        let cached = proofs.withdrawals.lock().await.get(&key).cloned();
        let withdrawals = match cached {
            Some(withdrawals) => withdrawals,
            None => {
                let withdrawals = Arc::new(
                    unverified_plain_fts_coverage(
                        &before,
                        &indices,
                        &index.name,
                        depth + 1,
                        proofs,
                    )
                    .await?,
                );
                proofs
                    .withdrawals
                    .lock()
                    .await
                    .insert(key, withdrawals.clone());
                withdrawals
            }
        };
        let mut covered = RoaringBitmap::new();
        for source in &sources {
            let Some(bitmap) = indices
                .iter()
                .find(|segment| segment.uuid == *source && segment.name == index.name)
                .and_then(|segment| segment.fragment_bitmap.as_ref())
            else {
                return Ok(RoaringBitmap::new());
            };
            covered |= withdrawals
                .get(source)
                .map_or_else(|| bitmap.clone(), |removed| bitmap - removed);
        }
        Ok(carry_through_rewrite(&covered, groups))
    }
    .boxed()
}

/// The version whose commit added `index`, found by bisecting the versions
/// after its build watermark. `None` when that commit is no longer held.
async fn remap_version(
    dataset: &Dataset,
    index: &IndexMetadata,
    proofs: &RemapProofs,
) -> Result<Option<u64>> {
    let mut low = index.dataset_version + 1;
    let mut high = dataset.manifest.version;
    if low > high {
        return Ok(None);
    }
    while low < high {
        let middle = low + (high - low) / 2;
        let present = proofs
            .snapshot(dataset, middle)
            .await?
            .is_some_and(|(_, indices)| indices.iter().any(|segment| segment.uuid == index.uuid));
        if present {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    Ok(Some(low))
}

async fn checkout_if_present(dataset: &Dataset, version: u64) -> Result<Option<Dataset>> {
    match dataset.checkout_version(version).await {
        Ok(snapshot) => Ok(Some(snapshot)),
        Err(
            Error::DatasetNotFound { .. } | Error::NotFound { .. } | Error::VersionNotFound { .. },
        ) => Ok(None),
        Err(error) => Err(error),
    }
}

/// Coverage after a rewrite: an output fragment is covered only when every
/// fragment of its group was.
fn carry_through_rewrite(covered: &RoaringBitmap, groups: &[RewriteGroup]) -> RoaringBitmap {
    let mut carried = covered.clone();
    for group in groups {
        let complete = !group.old_fragments.is_empty()
            && group
                .old_fragments
                .iter()
                .all(|fragment| covered.contains(fragment.id as u32));
        for fragment in &group.old_fragments {
            carried.remove(fragment.id as u32);
        }
        if complete {
            carried.extend(
                group
                    .new_fragments
                    .iter()
                    .map(|fragment| fragment.id as u32),
            );
        }
    }
    carried
}

/// The earliest version this dataset still holds, when it predates `dataset`.
async fn earliest_local_snapshot(dataset: &Dataset) -> Result<Option<Dataset>> {
    let Some(earliest) = dataset
        .versions_with_options(0, Some(1), false)
        .await?
        .into_iter()
        .next()
        .filter(|earliest| earliest.version < dataset.manifest.version)
    else {
        return Ok(None);
    };
    // Cleaned up since the listing: nothing to prove against.
    checkout_if_present(dataset, earliest.version).await
}

/// Prove the claims of a segment a shallow clone inherited from its source,
/// whose build publication is not in this dataset's history. A candidate is
/// proven when `baseline`, an earlier local snapshot, already held a fragment
/// of the same id that the same segment claimed and that no row move had
/// written: row moves and compactions write their rows to new fragment ids, so
/// every later change to that fragment (an overlay, a column replacement, a
/// delete) happened in place and left the indexed documents where they were.
async fn prove_inherited_fts_coverage(
    baseline: &Dataset,
    index: &IndexMetadata,
    candidates: &RoaringBitmap,
) -> Result<RoaringBitmap> {
    let baseline_indices = load_all_indices(baseline).await?;
    let Some(claimed) = baseline_indices
        .iter()
        .find(|segment| segment.uuid == index.uuid)
        .and_then(|segment| segment.fragment_bitmap.as_ref())
    else {
        return Ok(RoaringBitmap::new());
    };
    let fragments = baseline.fragments();
    Ok(candidates
        .iter()
        .filter(|&id| {
            claimed.contains(id)
                && fragments
                    .binary_search_by_key(&u64::from(id), |fragment| fragment.id)
                    .is_ok_and(|position| can_rule_out_late_row_rewrite(&fragments[position], None))
        })
        .collect())
}

fn can_rule_out_late_row_rewrite(fragment: &Fragment, build_version: Option<u64>) -> bool {
    let Some(updated @ RowDatasetVersionMeta::Inline(_)) = &fragment.last_updated_at_version_meta
    else {
        return false;
    };
    let Ok(versions) = updated.load_sequence() else {
        return false;
    };
    if fragment.physical_rows.map(|count| count as u64) != Some(versions.len()) {
        return false;
    }
    // A row move changes the update stamp and preserves the earlier creation
    // stamp. Check every run, since compaction may have combined old and moved
    // rows and the first physical row can predate the build.
    fragment.created_at_version_meta.as_ref() == Some(updated)
        || build_version
            .is_some_and(|version| versions.runs.iter().all(|run| run.version() <= version))
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_table::format::RowDatasetVersionSequence;

    #[test]
    fn incomplete_lineage_does_not_prove_fts_coverage() {
        let mut fragment = Fragment::new(0);
        fragment.physical_rows = Some(2);
        assert!(!can_rule_out_late_row_rewrite(&fragment, Some(1)));

        let versions = RowDatasetVersionSequence::from_uniform_row_count(1, 1);
        let partial = RowDatasetVersionMeta::from_sequence(&versions).unwrap();
        fragment.created_at_version_meta = Some(partial.clone());
        fragment.last_updated_at_version_meta = Some(partial);
        assert!(!can_rule_out_late_row_rewrite(&fragment, Some(1)));
    }
}
