// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The legacy (`index_version` 0) history on a table without stable row ids.
//!
//! A version is needed when an index overlapping its reach was built before
//! it, or straddles one of its rewrite groups. A needed version keeps every
//! version downstream of it: an index committed from a pre-compaction
//! snapshot can still hold source addresses that must translate through
//! every later hop to reach a live fragment. Unrelated versions are trimmed.

use std::collections::VecDeque;

use lance_core::Error;

use super::FriImpl;
use crate::format::IndexMetadata;
use crate::system_index::frag_reuse::FragReuseVersion;
use crate::system_index::frag_reuse::history::{
    HistoryFormat, Record, RetentionContext, StoredRecord,
};
use crate::system_index::frag_reuse::retention::{ReuseVersionReachIndex, index_postdates_rewrite};
use crate::system_index::is_system_index;

#[derive(Debug)]
pub(in crate::system_index::frag_reuse) struct LegacyHistory {
    records: Vec<StoredRecord>,
}

impl LegacyHistory {
    pub fn new(records: Vec<StoredRecord>) -> Self {
        Self { records }
    }
}

impl FriImpl for LegacyHistory {
    fn format(&self) -> HistoryFormat {
        HistoryFormat::Legacy
    }

    fn records(&self) -> &[StoredRecord] {
        &self.records
    }

    fn retention(&self, context: &RetentionContext) -> Vec<bool> {
        compute_v0_retention(&legacy_versions(&self.records), context.indices)
    }
}

/// The versions of a legacy history. Its records are all compaction
/// versions: decoding refuses a transition in a legacy history, and the
/// public type refuses to judge an uninterpretable record.
pub(super) fn legacy_versions(records: &[StoredRecord]) -> Vec<&FragReuseVersion> {
    records
        .iter()
        .filter_map(|stored| match stored.record() {
            Record::LegacyVersion(version) => Some(version),
            _ => None,
        })
        .collect()
}

/// Which versions are still required by `indices`, aligned with input
/// positions.
///
/// Seeds are computed per version against each version's own reach. A
/// version is seeded whenever an overlapping index is behind it or straddles
/// one of its rewrite groups (`InvalidInput` from [`index_postdates_rewrite`]),
/// because the load path tolerates and recovers straddling groups. Final
/// retention is the forward closure of all seeds along producer-to-consumer
/// edges (`new_frags` -> `old_frags`) in `dataset_version` order, at
/// whole-version granularity.
pub(in crate::system_index::frag_reuse) fn compute_v0_retention(
    versions: &[&FragReuseVersion],
    indices: &[IndexMetadata],
) -> Vec<bool> {
    if versions.is_empty() {
        return Vec::new();
    }

    let reach_index = ReuseVersionReachIndex::new(versions.iter().copied());
    let mut retained = vec![false; versions.len()];

    // Evaluate each index via boolean reach propagation without materializing
    // per-version suffix bitmaps across long chains.
    for index in indices {
        if is_system_index(index) {
            continue;
        }
        let overlaps = index
            .fragment_bitmap
            .as_ref()
            .map(|bitmap| reach_index.versions_overlapping_bitmap(bitmap));
        for (idx, version) in versions.iter().enumerate() {
            if retained[idx] {
                continue;
            }
            if overlaps.as_ref().is_some_and(|hits| !hits[idx]) {
                continue;
            }
            match index_postdates_rewrite(version, index) {
                Ok(true) => {}
                // A straddling index is tolerated and recovered on load, so
                // keep the reuse version rather than dropping history that
                // this or another index may still need.
                Ok(false) | Err(Error::InvalidInput { .. }) => retained[idx] = true,
                Err(_) => unreachable!("index_postdates_rewrite only returns InvalidInput"),
            }
        }
    }

    let mut queue: VecDeque<usize> = retained
        .iter()
        .enumerate()
        .filter_map(|(idx, &keep)| keep.then_some(idx))
        .collect();
    while let Some(idx) = queue.pop_front() {
        let prod_rank = reach_index.rank_of[idx];
        for group in &versions[idx].groups {
            for new_frag in &group.new_frags {
                let Some(consumers) = reach_index.consumers_by_old_frag.get(&new_frag.id) else {
                    continue;
                };
                let start = consumers.partition_point(|&(r, _)| r <= prod_rank);
                for &(consumer_rank, _) in &consumers[start..] {
                    let consumer_idx = reach_index.order[consumer_rank];
                    if !retained[consumer_idx] {
                        retained[consumer_idx] = true;
                        queue.push_back(consumer_idx);
                    }
                }
            }
        }
    }

    retained
}
