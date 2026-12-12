// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};

use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use lance_table::format::{Fragment, IndexMetadata, RowDatasetVersionMeta};
use roaring::RoaringBitmap;
use uuid::Uuid;

use crate::index::frag_reuse_reader::FragmentReuseIndex;
use crate::index::segment::{index_is_usable, segment_has_inverted_details};
use crate::{Dataset, Result};

use super::{read_index_publication, same_physical_segment};

pub(in crate::index) fn plain_fts_coverage_requires_verification(index: &IndexMetadata) -> bool {
    index.covering_fields.is_empty()
        && index.results_are_row_addrs()
        && segment_has_inverted_details(index)
        && index_is_usable(index)
        && index
            .fragment_bitmap
            .as_ref()
            .is_some_and(|bitmap| !bitmap.is_empty())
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

/// Find live fragments that must be scanned despite a plain FTS segment's claim.
/// Old writers granted coverage to the outputs of stable-ID row updates. An
/// eager compaction can then merge those rows with indexed rows, carrying the
/// claim forward without adding the missing documents. Compaction preserves
/// row update versions and the earliest input segment's build watermark.
///
/// The usual case needs only manifest metadata. For a suspect fragment, one
/// CreateIndex record per build version can prove which fragments supplied
/// the same physical segment. If the record is unavailable or insufficient,
/// scan the unproven fragment. The existence of some documents in a fragment
/// does not establish whole-fragment coverage.
pub(in crate::index) async fn unverified_plain_fts_coverage(
    dataset: &Dataset,
    indices: &[IndexMetadata],
) -> Result<HashMap<Uuid, RoaringBitmap>> {
    let fri = indices
        .iter()
        .find(|index| index.name == FRAG_REUSE_INDEX_NAME);
    let tagged = match fri.filter(|index| index.index_version == 1) {
        Some(fri) => Some(FragmentReuseIndex::open(dataset, fri).await?),
        None => None,
    };
    let mut groups: BTreeMap<&str, Vec<_>> = BTreeMap::new();
    for index in indices
        .iter()
        .filter(|index| plain_fts_coverage_requires_verification(index))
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
            groups
                .entry(&index.name)
                .or_default()
                .push((index, candidates));
        }
    }
    if !groups
        .values()
        .flatten()
        .any(|(_, candidates)| !candidates.is_empty())
    {
        return Ok(HashMap::new());
    }
    let legacy = match fri.filter(|index| index.index_version == 0) {
        Some(fri) => {
            let table = dataset.table_view().to_table();
            Some(lance_table_runtime::commit::open_v0_frag_reuse_index(&table, fri).await?)
        }
        None => None,
    };
    let mut publications = HashMap::new();
    let mut unverified = HashMap::new();
    for group in groups.into_values() {
        if group.iter().all(|(_, candidates)| candidates.is_empty()) {
            continue;
        }
        let mut proven_coverage = Vec::with_capacity(group.len());
        for (index, _) in &group {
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
                if let Some(built) = published.as_ref().and_then(|indices| {
                    indices.iter().find(|built| {
                        same_physical_segment(built, index)
                            && built.local_fragment_aliases == index.local_fragment_aliases
                    })
                }) && let Some(bitmap) = &built.fragment_bitmap
                {
                    proven = bitmap.clone();
                    if let Some(legacy) = &legacy {
                        legacy.remap_fragment_bitmap(&mut proven)?;
                    } else if tagged.is_some()
                        && let Some(claimed) = &index.fragment_bitmap
                    {
                        // Tagged bitmaps are source provenance. Retain withdrawals
                        // before deciding whether the group covers a destination.
                        proven &= claimed;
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
