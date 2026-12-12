// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::hash_map::Entry;
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use lance_table::format::{Fragment, IndexMetadata, RowDatasetVersionMeta};
use roaring::RoaringBitmap;
use uuid::Uuid;

use crate::Dataset;
use crate::index::scalar::inverted::fragments_with_fts_documents;
use crate::index::segment::{index_is_usable, segment_has_inverted_details};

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

/// Fragment claims that cannot be ruled out as late row moves from metadata alone.
pub(in crate::index) fn plain_fts_rewrite_candidates(
    dataset: &Dataset,
    index: &IndexMetadata,
    has_fragment_reuse: bool,
) -> RoaringBitmap {
    let build_version = local_build_version(dataset, index);
    if build_version == Some(dataset.manifest.version)
        || !plain_fts_coverage_requires_verification(index)
    {
        return RoaringBitmap::new();
    }
    let fragments = dataset.fragments();
    index
        .fragment_bitmap
        .iter()
        .flatten()
        .filter(|&id| {
            match fragments.binary_search_by_key(&u64::from(id), |fragment| fragment.id) {
                Ok(position) => !can_rule_out_late_row_rewrite(&fragments[position], build_version),
                // Only a reuse mapping could make retired provenance live.
                Err(_) => has_fragment_reuse,
            }
        })
        .collect()
}

/// Restrict the stored coverage of plain FTS segments before deriving any
/// fragment-reuse destinations. Writers that did not recognize the address
/// domain granted coverage to new fragments on stable-ID updates, even though
/// the files they kept still address only the old fragments.
pub(in crate::index) async fn verify_plain_fts_coverage<'a>(
    dataset: &Dataset,
    indices: impl IntoIterator<Item = &'a IndexMetadata>,
    has_fragment_reuse: bool,
) -> (HashMap<Uuid, RoaringBitmap>, BTreeSet<String>) {
    let mut corrected = HashMap::new();
    let mut unverifiable = BTreeSet::new();
    let mut published_indices = HashMap::new();
    let mut build_fragments: HashMap<u64, Option<Arc<RoaringBitmap>>> = HashMap::new();
    for index in indices {
        let Some(claimed) = &index.fragment_bitmap else {
            continue;
        };
        let mut candidates = plain_fts_rewrite_candidates(dataset, index, has_fragment_reuse);
        if candidates.is_empty() {
            continue;
        }
        let build_version = local_build_version(dataset, index);
        let published = if let Some(build_version) = build_version {
            match published_indices.entry(build_version) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => entry.insert(
                    read_index_publication(dataset, build_version)
                        .await
                        .ok()
                        .flatten(),
                ),
            }
            .as_ref()
            .and_then(|indices| {
                indices.iter().find(|published| {
                    same_physical_segment(published, index)
                        && published.local_fragment_aliases == index.local_fragment_aliases
                })
            })
            .and_then(|segment| segment.fragment_bitmap.as_ref())
        } else {
            None
        };
        if let Some(published) = published {
            // A normal build already recorded which fragments supplied these
            // files. Use that evidence without reading the index itself.
            candidates -= published;
        } else {
            if let Some(build_version) = build_version {
                // A later in-place change can advance the row stamp without
                // moving addresses. The build snapshot proves that fragment
                // existed, even if it contained only NULL text.
                let built = match build_fragments.entry(build_version) {
                    Entry::Occupied(entry) => entry.into_mut(),
                    Entry::Vacant(entry) => {
                        let built = dataset.checkout_version(build_version).await.ok();
                        entry.insert(built.map(|built| built.fragment_bitmap().clone()))
                    }
                };
                if let Some(built) = built {
                    candidates -= built.as_ref();
                }
            }
            if !candidates.is_empty() {
                match fragments_with_fts_documents(dataset, index, &candidates).await {
                    Ok(found) => candidates -= &found,
                    Err(error) => {
                        log::warn!(
                            "Could not verify coverage of FTS index '{}' ({}): {error}",
                            index.name,
                            index.uuid,
                        );
                        unverifiable.insert(index.name.clone());
                    }
                }
            }
        }
        if !candidates.is_empty() {
            corrected.insert(index.uuid, claimed - &candidates);
        }
    }
    (corrected, unverifiable)
}

/// A pure row rewrite preserves creation versions and stamps every new
/// physical row with the update version. Equal creation and update version
/// sequences prove no such rewrite. An older stamp on the first physical row
/// proves there was no row rewrite after this segment's build.
fn can_rule_out_late_row_rewrite(fragment: &Fragment, local_build_version: Option<u64>) -> bool {
    let Some(last_updated @ RowDatasetVersionMeta::Inline(_)) =
        &fragment.last_updated_at_version_meta
    else {
        return false;
    };
    fragment.created_at_version_meta.as_ref() == Some(last_updated)
        || local_build_version.is_some_and(|build_version| {
            last_updated
                .load_sequence()
                .ok()
                .and_then(|versions| versions.version_at(0))
                .is_some_and(|version| version <= build_version)
        })
}
