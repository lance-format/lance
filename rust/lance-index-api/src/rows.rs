// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use roaring::{RoaringBitmap, RoaringTreemap};

/// A set of 64-bit row identities.
///
/// `blocks` names the upper halves whose rows are all in the set. Masks often
/// cover whole fragments of unknown size, which a bitmap of single rows cannot
/// express cheaply.
///
/// ```
/// use lance_index_api::RowSet;
///
/// let set = RowSet {
///     blocks: [3].into_iter().collect(),
///     rows: [7].into_iter().collect(),
/// };
/// assert!(set.contains(7) && set.contains((3 << 32) + 1_000));
/// assert!(!set.contains(8));
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RowSet {
    pub blocks: RoaringBitmap,
    pub rows: RoaringTreemap,
}

impl RowSet {
    pub fn contains(&self, row: u64) -> bool {
        self.rows.contains(row) || self.blocks.contains((row >> 32) as u32)
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty() && self.rows.is_empty()
    }
}

impl From<RoaringTreemap> for RowSet {
    fn from(rows: RoaringTreemap) -> Self {
        Self {
            blocks: RoaringBitmap::new(),
            rows,
        }
    }
}

/// The rows a search may return. Rows may be named that the segment never held.
#[derive(Debug, Clone, PartialEq)]
pub enum RowMask {
    All,
    Allow(Arc<RowSet>),
    Block(Arc<RowSet>),
}

impl RowMask {
    pub fn selects(&self, row: u64) -> bool {
        match self {
            Self::All => true,
            Self::Allow(rows) => rows.contains(row),
            Self::Block(rows) => !rows.contains(row),
        }
    }
}
