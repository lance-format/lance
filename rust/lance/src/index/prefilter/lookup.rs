// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::BTreeMap;
use std::sync::Arc;

use lance_core::utils::address::RowAddress;
use lance_select::{RowAddrMask, RowAddrSelection};
use roaring::RoaringBitmap;

use crate::dataset::rowids::bitmap_builder::PortableRoaring;

const MAX_DENSE_EXPANSION: u64 = 16;
const MAX_SMALL_DENSE_BYTES: u64 = 128 * 1024;
const EXTRA_DENSE_BUDGET: u64 = 4 * 1024 * 1024;
const MAX_TOTAL_DENSE_BYTES: u64 = 8 * 1024 * 1024;
const MAX_PREPARATION_WORDS_PER_PROBE_ROW: u64 = 16;

pub struct PreparedRowAddrMask {
    allow: bool,
    roaring: Option<Arc<RowAddrMask>>,
    fragments: BTreeMap<u32, FragmentSelection>,
}

enum FragmentSelection {
    Full,
    Range { min: u32, max: u32 },
    Sparse(RoaringBitmap),
    Dense { base: u32, words: Vec<u64> },
}

fn optimize_sparse_bitmap(bitmap: &RoaringBitmap) -> RoaringBitmap {
    let mut cloned = bitmap.clone();
    if !cloned.is_full() {
        let stats = cloned.statistics();
        let expanded_bytes = (u64::from(stats.n_run_containers) * 8192)
            .min(u64::from(stats.n_values_run_containers) * 2);
        if expanded_bytes <= stats.n_bytes_run_containers * 4 {
            cloned.remove_run_compression();
        }
    }
    cloned
}

impl FragmentSelection {
    fn prepare(
        selection: &RowAddrSelection,
        extra_dense_budget: &mut u64,
        scratch: &mut Vec<u8>,
    ) -> Self {
        let bitmap = match selection {
            RowAddrSelection::Full => return Self::Full,
            RowAddrSelection::Partial(bitmap) if bitmap.is_full() => return Self::Full,
            RowAddrSelection::Partial(bitmap) => bitmap,
        };
        let Some((min, max)) = bitmap.min().zip(bitmap.max()) else {
            return Self::Sparse(bitmap.clone());
        };
        if bitmap.len() == u64::from(max) - u64::from(min) + 1 {
            return Self::Range { min, max };
        }
        let base = min / 64 * 64;
        let num_words = (u64::from(max) - u64::from(base)) / 64 + 1;
        let dense_bytes = num_words * 8;
        if dense_bytes > bitmap.serialized_size() as u64 * MAX_DENSE_EXPANSION {
            if dense_bytes > MAX_SMALL_DENSE_BYTES
                || dense_bytes > *extra_dense_budget
                || bitmap.len() > (u64::from(max) - u64::from(min)).div_ceil(2)
            {
                return Self::Sparse(optimize_sparse_bitmap(bitmap));
            }
            *extra_dense_budget -= dense_bytes;
        }
        let mut words = vec![0u64; num_words as usize];
        let portable = PortableRoaring::parse(bitmap, scratch);
        portable.copy_into_dense_words(bitmap, base, &mut words);
        Self::Dense { base, words }
    }

    fn contains(&self, row: u32) -> bool {
        match self {
            Self::Full => true,
            Self::Range { min, max } => (*min..=*max).contains(&row),
            Self::Sparse(bitmap) => bitmap.contains(row),
            Self::Dense { base, words } => row
                .checked_sub(*base)
                .and_then(|offset| words.get(offset as usize / 64))
                .is_some_and(|word| word & (1u64 << (row % 64)) != 0),
        }
    }
}

impl PreparedRowAddrMask {
    pub(crate) fn for_probe_rows(mask: Arc<RowAddrMask>, probe_rows: usize) -> Self {
        let rows = match mask.as_ref() {
            RowAddrMask::AllowList(rows) | RowAddrMask::BlockList(rows) => rows,
        };
        let word_budget = (probe_rows as u64).saturating_mul(MAX_PREPARATION_WORDS_PER_PROBE_ROW);
        let mut work_words = 0_u64;
        let mut total_dense_bytes = 0_u64;
        let mut extra_dense_budget = EXTRA_DENSE_BUDGET;
        for (_, selection) in rows.iter() {
            let (frag_words, frag_dense_bytes) = match selection {
                RowAddrSelection::Full => (1u64, 0u64),
                RowAddrSelection::Partial(bitmap) if bitmap.is_full() => (1u64, 0u64),
                RowAddrSelection::Partial(bitmap) => {
                    if let Some((min, max)) = bitmap.min().zip(bitmap.max()) {
                        if bitmap.len() == u64::from(max) - u64::from(min) + 1 {
                            (1u64, 0u64)
                        } else {
                            let base = min / 64 * 64;
                            let num_words = (u64::from(max) - u64::from(base)) / 64 + 1;
                            let dense_bytes = num_words * 8;
                            let serialized = bitmap.serialized_size() as u64;
                            let use_dense = if dense_bytes <= serialized * MAX_DENSE_EXPANSION {
                                true
                            } else if dense_bytes <= MAX_SMALL_DENSE_BYTES
                                && dense_bytes <= extra_dense_budget
                                && bitmap.len() <= (u64::from(max) - u64::from(min)).div_ceil(2)
                            {
                                extra_dense_budget -= dense_bytes;
                                true
                            } else {
                                false
                            };
                            if use_dense {
                                (num_words.saturating_add(1), dense_bytes)
                            } else {
                                (serialized.div_ceil(8).saturating_add(1), 0u64)
                            }
                        }
                    } else {
                        (1u64, 0u64)
                    }
                }
            };
            work_words = work_words.saturating_add(frag_words);
            total_dense_bytes = total_dense_bytes.saturating_add(frag_dense_bytes);
            if work_words > word_budget || total_dense_bytes > MAX_TOTAL_DENSE_BYTES {
                return Self {
                    allow: false,
                    roaring: Some(mask.clone()),
                    fragments: BTreeMap::new(),
                };
            }
        }
        Self::new(&mask)
    }

    #[cfg(test)]
    pub(crate) fn original_mask(&self) -> Option<&Arc<RowAddrMask>> {
        self.roaring.as_ref()
    }

    fn new(mask: &RowAddrMask) -> Self {
        let (rows, allow) = match mask {
            RowAddrMask::AllowList(rows) => (rows, true),
            RowAddrMask::BlockList(rows) => (rows, false),
        };
        let mut extra_dense_budget = EXTRA_DENSE_BUDGET;
        let mut scratch = Vec::new();
        Self {
            allow,
            roaring: None,
            fragments: rows
                .iter()
                .map(|(&fragment, selection)| {
                    (
                        fragment,
                        FragmentSelection::prepare(
                            selection,
                            &mut extra_dense_budget,
                            &mut scratch,
                        ),
                    )
                })
                .collect(),
        }
    }

    fn selection<'a>(
        &self,
        rows: impl Iterator<Item = &'a u64>,
        reject_tombstone: bool,
    ) -> impl Iterator<Item = bool> {
        let mut fragment = None;
        let mut selection = None;
        rows.map(move |&row| {
            if reject_tombstone && row == RowAddress::TOMBSTONE_ROW {
                return false;
            }
            let address = RowAddress::new_from_u64(row);
            let fragment_id = address.fragment_id();
            if fragment != Some(fragment_id) {
                fragment = Some(fragment_id);
                selection = self.fragments.get(&fragment_id);
            }
            selection.is_some_and(|selection| selection.contains(address.row_offset()))
                == self.allow
        })
    }

    pub(crate) fn acceptance<'a>(&self, rows: impl Iterator<Item = &'a u64>) -> Vec<bool> {
        if let Some(mask) = &self.roaring {
            return rows
                .map(|&row| row != RowAddress::TOMBSTONE_ROW && mask.selected(row))
                .collect();
        }
        self.selection(rows, true).collect()
    }

    pub(crate) fn selected_indices<'a>(
        &self,
        rows: impl Iterator<Item = &'a u64> + 'a,
    ) -> Vec<u64> {
        if let Some(mask) = &self.roaring {
            return mask.selected_indices(rows);
        }
        self.selection(rows, false)
            .enumerate()
            .filter_map(|(offset, selected)| selected.then_some(offset as u64))
            .collect()
    }

    pub(crate) fn selected_offsets_into(&self, rows: &[u64], out: &mut Vec<u32>) {
        if let Some(mask) = &self.roaring {
            mask.selected_offsets_into(rows.iter(), out);
            return;
        }
        out.clear();
        let mut start = 0;
        while start < rows.len() {
            let fragment = RowAddress::new_from_u64(rows[start]).fragment_id();
            let end = start
                + 1
                + rows[start + 1..]
                    .iter()
                    .position(|&row| RowAddress::new_from_u64(row).fragment_id() != fragment)
                    .unwrap_or(rows.len() - start - 1);
            let run = &rows[start..end];
            match self.fragments.get(&fragment) {
                None => {
                    if !self.allow {
                        out.extend((start..end).map(|offset| offset as u32));
                    }
                }
                Some(FragmentSelection::Full) => {
                    if self.allow {
                        out.extend((start..end).map(|offset| offset as u32));
                    }
                }
                Some(FragmentSelection::Range { min, max }) => {
                    self.extend_offsets(run, start, out, |row| (*min..=*max).contains(&row));
                }
                Some(FragmentSelection::Sparse(bitmap)) => {
                    self.extend_offsets(run, start, out, |row| bitmap.contains(row));
                }
                Some(FragmentSelection::Dense { base, words }) => {
                    self.extend_offsets(run, start, out, |row| {
                        row.checked_sub(*base)
                            .and_then(|offset| words.get(offset as usize / 64))
                            .is_some_and(|word| word & (1u64 << (row % 64)) != 0)
                    });
                }
            }
            start = end;
        }
    }

    fn extend_offsets(
        &self,
        run: &[u64],
        start: usize,
        out: &mut Vec<u32>,
        contains: impl Fn(u32) -> bool,
    ) {
        if self.allow {
            for (offset, &row) in run.iter().enumerate() {
                if contains(RowAddress::new_from_u64(row).row_offset()) {
                    out.push((start + offset) as u32);
                }
            }
        } else {
            for (offset, &row) in run.iter().enumerate() {
                if !contains(RowAddress::new_from_u64(row).row_offset()) {
                    out.push((start + offset) as u32);
                }
            }
        }
    }
}

#[cfg(test)]
pub mod tests;
