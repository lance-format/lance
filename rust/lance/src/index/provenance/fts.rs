// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::Arc;

use arrow_schema::DataType;
use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use lance_index::metrics::NoOpMetricsCollector;
use lance_table::format::{Fragment, IndexMetadata, RowDatasetVersionMeta};
use roaring::RoaringBitmap;
use tokio::sync::{Mutex, OnceCell};
use uuid::Uuid;

use crate::dataset::transaction::{Operation, UpdateMode};
use crate::index::DatasetIndexInternalExt;
use crate::index::frag_reuse_reader::FragmentReuseIndex;
use crate::index::loading::load_all_indices;
use crate::index::scalar::inverted::{FtsDocumentProofBudget, prove_fts_document_coverage};
use crate::index::segment::{index_is_usable, segment_has_inverted_details};
use crate::{Dataset, Result};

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

/// Proof of document coverage. An overlay can invalidate individual postings
/// without invalidating our evidence that the source indexed the other rows.
pub(in crate::index) struct PlainFtsMergeCoverage {
    pub(in crate::index) copyable: HashMap<Uuid, RoaringBitmap>,
    pub(in crate::index) missing: RoaringBitmap,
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
    let live = dataset.load_fragment_bitmap().await?;
    let mut copyable = HashMap::with_capacity(segments.len());
    let mut missing = live.as_ref().clone();
    for &source in segments {
        let Some(mut coverage) = listing
            .indices
            .iter()
            .find(|index| index.uuid == source.uuid)
            .and_then(|index| index.effective_fragment_bitmap(&live))
        else {
            return Ok(None);
        };
        if let Some(removed) = withdrawals.get(&source.uuid) {
            coverage -= removed;
        }
        missing -= &coverage;
        copyable.insert(source.uuid, coverage);
    }
    Ok(Some(PlainFtsMergeCoverage { copyable, missing }))
}

pub(in crate::index) fn local_build_version(
    dataset: &Dataset,
    index: &IndexMetadata,
) -> Option<u64> {
    (index.base_id.is_none() && index.dataset_version <= dataset.manifest.version)
        .then_some(index.dataset_version)
}

fn rewrite_candidates(
    dataset: &Dataset,
    fragments: &[Fragment],
    index: &IndexMetadata,
    claimed: &RoaringBitmap,
) -> RoaringBitmap {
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
pub(in crate::index) async fn plain_fts_rewrite_candidates(
    dataset: &Dataset,
    index: &IndexMetadata,
) -> Result<RoaringBitmap> {
    if plain_fts_coverage_requires_verification(index)
        && let Some(claimed) = &index.fragment_bitmap
    {
        let fragments = dataset.load_all_fragments().await?;
        Ok(rewrite_candidates(dataset, &fragments, index, claimed))
    } else {
        Ok(RoaringBitmap::new())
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
        let new_fragments = after.load_fragment_bitmap().await?.as_ref()
            - before.load_fragment_bitmap().await?.as_ref();
        let ids: Vec<u64> = new_fragments.iter().map(u64::from).collect();
        let written = after.load_fragments(&ids).await?;
        let current = dataset.load_fragments(&ids).await?;
        Ok(new_fragments
            .into_iter()
            .zip(written.iter().zip(&current))
            .filter(|(_, (written, current))| written == current)
            .map(|(id, _)| id)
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
    let ids: Vec<u64> = candidates.iter().map(u64::from).collect();
    let loaded = dataset.load_fragments(&ids).await?;
    for (id, fragment) in candidates.into_iter().zip(loaded) {
        let Some(fragment) = fragment else {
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
                Box::pin(unverified_plain_fts_coverage(base, &stored, name))
                    .await
                    .map(Arc::new)
            })
            .await
            .cloned()
    }

    async fn verify_fts_coverage_inner(
        &self,
        segments: &mut [IndexMetadata],
        confirmed_legacy_only: bool,
    ) -> Result<RoaringBitmap> {
        let mut withdrawn = RoaringBitmap::new();
        if self.manifest.uses_stable_row_ids() {
            for segment in segments.iter_mut() {
                if plain_fts_coverage_requires_verification(segment)
                    && let Some(removed) = self
                        .fts_withdrawals(&segment.name)
                        .await?
                        .get(&segment.uuid)
                    && let Some(coverage) = &mut segment.fragment_bitmap
                {
                    withdrawn |= &*coverage & removed;
                    *coverage -= removed;
                } else if segment_has_inverted_details(segment) {
                    withdrawn |= if confirmed_legacy_only {
                        self.apply_confirmed_legacy_row_id_withdrawals(std::slice::from_mut(
                            segment,
                        ))
                        .await?
                    } else {
                        self.apply_legacy_row_id_withdrawals(std::slice::from_mut(segment))
                            .await?
                    };
                }
            }
        }
        Ok(withdrawn)
    }

    /// Restrict claims to verified coverage and return the fragments that need a scan.
    /// Keep the definition and tokenizer even if no postings can be reused.
    pub(crate) async fn verify_fts_coverage(
        &self,
        segments: &mut [IndexMetadata],
    ) -> Result<RoaringBitmap> {
        self.verify_fts_coverage_inner(segments, false).await
    }

    /// Maintenance-time FTS coverage verification: preserves address-domain FTS
    /// withdrawals while restricting legacy row-ID-domain Inverted withdrawals
    /// to `confirmed_damaged` segments so `OptimizeOptions::merge(1)` never
    /// triggers a false bit-18 writer fence on healthy/unverified v0..v3 FTS.
    pub(crate) async fn verify_fts_maintenance_coverage(
        &self,
        segments: &mut [IndexMetadata],
    ) -> Result<RoaringBitmap> {
        self.verify_fts_coverage_inner(segments, true).await
    }

    /// Returns `true` if any legacy row-ID-domain FTS segment in `segments`
    /// has query-time withdrawn fragments whose stale postings or immutable
    /// corpus statistics may still reside on disk.
    pub(crate) async fn fts_segments_have_legacy_withdrawals(
        &self,
        segments: &[IndexMetadata],
    ) -> Result<bool> {
        if !self.manifest.uses_stable_row_ids() {
            return Ok(false);
        }
        for segment in segments {
            if !segment.can_follow_stable_row_ids() {
                continue;
            }
            let staleness = self.legacy_row_id_scalar_staleness(&segment.name).await?;
            if staleness
                .get(&segment.uuid)
                .is_some_and(|s| !s.withdrawn_fragments.is_empty())
            {
                return Ok(true);
            }
        }
        Ok(false)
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
) -> Result<Withdrawals> {
    let fri = indices
        .iter()
        .find(|index| index.name == FRAG_REUSE_INDEX_NAME);
    let tagged = match fri.filter(|index| index.index_version == 1) {
        Some(fri) => Some(FragmentReuseIndex::open(dataset, fri).await?),
        None => None,
    };
    let fragments = dataset.load_all_fragments().await?;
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
                    &fragments,
                    index,
                    &(&ownership.stored | &ownership.descendants),
                )
            }
            None => rewrite_candidates(dataset, &fragments, index, claimed),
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

    let mut proven_coverage = Vec::with_capacity(group.len());
    for (index, candidates) in &group {
        let mut proven = RoaringBitmap::new();
        if let Some(version) = local_build_version(dataset, index)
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
                            legacy.remap_fragment_bitmap_for_index(&mut proven, &index.name)?;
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
