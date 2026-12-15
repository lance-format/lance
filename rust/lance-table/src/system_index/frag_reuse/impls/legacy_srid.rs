// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The legacy (`index_version` 0) history on a table with stable row ids.
//!
//! Indices that store row addresses translate them through every version
//! recorded after the one they were built behind, so the kept versions must
//! stay a complete suffix of the history. A trim removes only the oldest
//! versions, up to the first one an index still needs (including one whose
//! rewrite group an index straddles, where [`index_postdates_rewrite`]
//! cannot decide).

use super::FriImpl;
use super::legacy::legacy_versions;
use crate::format::IndexMetadata;
use crate::system_index::frag_reuse::FragReuseVersion;
use crate::system_index::frag_reuse::history::{HistoryFormat, RetentionContext, StoredRecord};
use crate::system_index::frag_reuse::retention::{ReuseVersionReachIndex, index_postdates_rewrite};
use crate::system_index::is_system_index;

#[derive(Debug)]
pub(in crate::system_index::frag_reuse) struct LegacyStableRowIdHistory {
    records: Vec<StoredRecord>,
}

impl LegacyStableRowIdHistory {
    pub fn new(records: Vec<StoredRecord>) -> Self {
        Self { records }
    }
}

impl FriImpl for LegacyStableRowIdHistory {
    fn format(&self) -> HistoryFormat {
        HistoryFormat::LegacyStableRowIds
    }

    fn records(&self) -> &[StoredRecord] {
        &self.records
    }

    fn retention(&self, context: &RetentionContext) -> Vec<bool> {
        stable_row_id_retention(&legacy_versions(&self.records), context.indices)
    }
}

/// Which `versions` some index of `indices` still needs: every version from
/// the first one an index needs onwards.
pub(in crate::system_index::frag_reuse) fn stable_row_id_retention(
    versions: &[&FragReuseVersion],
    indices: &[IndexMetadata],
) -> Vec<bool> {
    let trimmed = trimmable_versions(versions, indices);
    (0..versions.len()).map(|pos| pos >= trimmed).collect()
}

/// How many of the oldest versions no index in `indices` needs: those before
/// the first version an index overlapping its reach is behind or straddles.
fn trimmable_versions(versions: &[&FragReuseVersion], indices: &[IndexMetadata]) -> usize {
    if versions.is_empty() {
        return 0;
    }
    let reach_index = ReuseVersionReachIndex::new(versions.iter().copied());
    let mut first_needed = versions.len();
    for index in indices {
        if is_system_index(index) {
            continue;
        }
        let overlaps = index
            .fragment_bitmap
            .as_ref()
            .map(|bitmap| reach_index.versions_overlapping_bitmap(bitmap));
        if let Some(pos) = (0..first_needed).find(|&pos| {
            overlaps.as_ref().is_none_or(|hits| hits[pos])
                && !matches!(index_postdates_rewrite(versions[pos], index), Ok(true))
        }) {
            first_needed = pos;
            if first_needed == 0 {
                break;
            }
        }
    }
    first_needed
}
