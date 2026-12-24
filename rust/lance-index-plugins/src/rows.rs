// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Converts between the contract's row sets and Lance's.

use std::sync::Arc;

use async_trait::async_trait;
use lance_core::Result as LanceResult;
use lance_index::prefilter::PreFilter;
use lance_index_api::{RowMask, RowSet};
use lance_select::{RowAddrMask, RowAddrSelection, RowAddrTreeMap};
use roaring::RoaringBitmap;

pub fn to_row_set(rows: &RowAddrTreeMap) -> RowSet {
    let mut set = RowSet::default();
    for (block, selection) in rows.iter() {
        match selection {
            RowAddrSelection::Full => {
                set.blocks.insert(*block);
            }
            RowAddrSelection::Partial(offsets) => insert(&mut set, *block, offsets),
        }
    }
    set
}

fn insert(set: &mut RowSet, block: u32, offsets: &RoaringBitmap) {
    let base = u64::from(block) << 32;
    set.rows
        .extend(offsets.iter().map(|offset| base | u64::from(offset)));
}

fn from_row_set(set: &RowSet) -> RowAddrTreeMap {
    let mut rows = RowAddrTreeMap::default();
    for (block, offsets) in set.rows.bitmaps() {
        rows.insert_bitmap(block, offsets.clone());
    }
    // Last, because a whole block replaces any of its rows.
    for block in &set.blocks {
        rows.insert_fragment(block);
    }
    rows
}

pub fn from_row_mask(mask: &RowMask) -> RowAddrMask {
    match mask {
        RowMask::All => RowAddrMask::all_rows(),
        RowMask::Allow(rows) => RowAddrMask::from_allowed(from_row_set(rows)),
        RowMask::Block(rows) => RowAddrMask::from_block(from_row_set(rows)),
    }
}

/// A mask that is ready from the start.
pub struct MaskFilter(pub Arc<RowAddrMask>);

#[async_trait]
impl PreFilter for MaskFilter {
    async fn wait_for_ready(&self) -> LanceResult<()> {
        Ok(())
    }

    fn is_empty(&self) -> bool {
        self.0.is_select_all()
    }

    fn mask(&self) -> Arc<RowAddrMask> {
        self.0.clone()
    }

    fn is_mask_equivalent(&self) -> bool {
        true
    }

    fn filter_row_ids<'a>(&self, row_ids: Box<dyn Iterator<Item = &'a u64> + 'a>) -> Vec<u64> {
        self.0.selected_indices(row_ids)
    }
}
