// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Derived UInt64 lookup representations. Persistent BTree pages stay unchanged.

use arrow_array::{Array, RecordBatch, UInt32Array, UInt64Array, cast::AsArray, types::UInt64Type};
use lance_core::utils::address::RowAddress;

/// One page's positions in the shared, value-sorted input permutation.
#[derive(Clone, Copy, Debug)]
pub(super) struct LookupPage {
    pub(super) page_id: u32,
    /// `None` keeps the general path for overlapping or irregular ranges.
    pub(super) key_range: Option<(usize, usize)>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct RegularU64Pages {
    first: u64,
    last: u64,
    width: u64,
    start: usize,
}

impl RegularU64Pages {
    pub(super) fn try_new(batch: &RecordBatch, start: usize) -> Option<Self> {
        let mins = batch
            .column_by_name("min")?
            .as_primitive_opt::<UInt64Type>()?;
        let maxs = batch
            .column_by_name("max")?
            .as_primitive_opt::<UInt64Type>()?;
        if start >= batch.num_rows() || mins.is_null(start) || maxs.is_null(start) {
            return None;
        }
        let first = mins.value(start);
        let width = maxs.value(start).checked_sub(first)?.checked_add(1)?;
        for row in start..batch.num_rows() {
            if mins.is_null(row) || maxs.is_null(row) {
                return None;
            }
            let expected_min = first.checked_add(width.checked_mul((row - start) as u64)?)?;
            let expected_max = expected_min.checked_add(width - 1)?;
            let max = maxs.value(row);
            if mins.value(row) != expected_min
                || max < expected_min
                || max > expected_max
                || (row + 1 != batch.num_rows() && max != expected_max)
            {
                return None;
            }
        }
        Some(Self {
            first,
            last: maxs.value(batch.num_rows() - 1),
            width,
            start,
        })
    }

    pub(super) fn group_keys(
        &self,
        keys: &UInt64Array,
        order: &[u32],
        page_ids: &[u32],
    ) -> Vec<LookupPage> {
        let mut pages: Vec<LookupPage> = Vec::with_capacity(order.len().min(page_ids.len()));
        for (position, &ordinal) in order.iter().enumerate() {
            let key = keys.value(ordinal as usize);
            if key < self.first {
                continue;
            }
            if key > self.last {
                break;
            }
            let page_id = page_ids[self.start + ((key - self.first) / self.width) as usize];
            if let Some(last) = pages.last_mut()
                && last.page_id == page_id
                && let Some((_, end)) = &mut last.key_range
            {
                *end = position + 1;
            } else {
                pages.push(LookupPage {
                    page_id,
                    key_range: Some((position, position + 1)),
                });
            }
        }
        pages.sort_unstable_by_key(|page| page.page_id);
        // Repeated physical page IDs must still be evaluated once. Their
        // disjoint input slices use the general lookup rather than losing keys.
        pages.dedup_by(|later, earlier| {
            if later.page_id == earlier.page_id {
                earlier.key_range = None;
                true
            } else {
                false
            }
        });
        pages
    }

    /// Bucket a large query by page without sorting its values. The scratch
    /// directory is bounded by the request size, never the dataset size.
    pub(super) fn group_unsorted_keys(
        &self,
        keys: &UInt64Array,
        page_ids: &[u32],
    ) -> Option<(UInt32Array, Vec<LookupPage>)> {
        let page_ids = page_ids.get(self.start..)?;
        if page_ids.len() > keys.len() - keys.null_count()
            || !page_ids
                .windows(2)
                .all(|pair| pair[0].checked_add(1) == Some(pair[1]))
        {
            return None;
        }
        let mut offsets = vec![0_usize; page_ids.len()];
        let mut candidates = Vec::with_capacity(keys.len() - keys.null_count());
        let first = self.first;
        let last = self.last;
        let width = self.width;
        if keys.null_count() == 0 {
            if width.is_power_of_two() {
                let shift = width.trailing_zeros();
                for (position, &key) in keys.values().iter().enumerate() {
                    if key >= first && key <= last {
                        let page = ((key - first) >> shift) as usize;
                        offsets[page] = offsets[page].checked_add(1)?;
                        candidates.push((page, position as u32));
                    }
                }
            } else {
                for (position, &key) in keys.values().iter().enumerate() {
                    if key >= first && key <= last {
                        let page = ((key - first) / width) as usize;
                        offsets[page] = offsets[page].checked_add(1)?;
                        candidates.push((page, position as u32));
                    }
                }
            }
        } else if width.is_power_of_two() {
            let shift = width.trailing_zeros();
            for (position, key) in keys.iter().enumerate() {
                if let Some(key) = key
                    && key >= first
                    && key <= last
                {
                    let page = ((key - first) >> shift) as usize;
                    offsets[page] = offsets[page].checked_add(1)?;
                    candidates.push((page, position as u32));
                }
            }
        } else {
            for (position, key) in keys.iter().enumerate() {
                if let Some(key) = key
                    && key >= first
                    && key <= last
                {
                    let page = ((key - first) / width) as usize;
                    offsets[page] = offsets[page].checked_add(1)?;
                    candidates.push((page, position as u32));
                }
            }
        }
        let mut end = 0_usize;
        for offset in &mut offsets {
            end = end.checked_add(*offset)?;
            *offset = end;
        }
        let mut order = vec![0_u32; candidates.len()];
        // Consuming each bucket backwards turns cumulative ends into starts.
        for (page, position) in candidates.into_iter().rev() {
            offsets[page] -= 1;
            order[offsets[page]] = position;
        }
        let mut pages = Vec::with_capacity(page_ids.len());
        for (page, &page_id) in page_ids.iter().enumerate() {
            let start = offsets[page];
            let end = offsets.get(page + 1).copied().unwrap_or(order.len());
            if start != end {
                pages.push(LookupPage {
                    page_id,
                    key_range: Some((start, end)),
                });
            }
        }
        Some((order.into(), pages))
    }
}

#[derive(Debug)]
enum U64Positions {
    Range {
        first_address: u64,
    },
    Dense(UInt32Array),
    Sparse {
        words: Box<[u64]>,
        ranks: Box<[u32]>,
        positions: UInt32Array,
    },
}

#[derive(Debug)]
pub(super) struct U64Lookup {
    first: u64,
    last: u64,
    positions: U64Positions,
}

impl U64Lookup {
    /// Charge the maximum bitmap/rank allocation before lazy initialization.
    /// The position array shares the existing value-order buffer.
    pub(super) fn extra_size(rows: usize) -> usize {
        // The mapping is shared with an in-flight lookup after its page handle
        // is released, so include the allocation and Arc reference counters.
        std::mem::size_of::<Self>()
            + 2 * std::mem::size_of::<usize>()
            + rows.saturating_mul(2).div_ceil(64)
                * (std::mem::size_of::<u64>() + std::mem::size_of::<u32>())
    }

    pub(super) fn try_new(
        values: &UInt64Array,
        addresses: &UInt64Array,
        positions: UInt32Array,
    ) -> Option<Self> {
        let order = positions.values();
        let first = values.value(*order.first()? as usize);
        let last = values.value(*order.last()? as usize);
        // A duplicate key must retain every candidate, including stale addresses.
        // Those pages continue through the generic multi-match lookup.
        if !order
            .windows(2)
            .all(|pair| values.value(pair[0] as usize) < values.value(pair[1] as usize))
        {
            return None;
        }
        let span = last.checked_sub(first)?.checked_add(1)?;
        let positions = if span == order.len() as u64 {
            let first_address = addresses.value(order[0] as usize);
            let base = RowAddress::from(first_address);
            let consecutive = base
                .row_offset()
                .checked_add((order.len() - 1) as u32)
                .is_some()
                && order.iter().enumerate().all(|(offset, &position)| {
                    first_address.checked_add(offset as u64)
                        == Some(addresses.value(position as usize))
                });
            if consecutive {
                U64Positions::Range { first_address }
            } else {
                U64Positions::Dense(positions)
            }
        } else if span <= (order.len() as u64).saturating_mul(2) {
            // Bound memory by row count, never by an arbitrary UInt64 key span.
            let mut words = vec![0_u64; (span as usize).div_ceil(64)].into_boxed_slice();
            for &position in order {
                let offset = (values.value(position as usize) - first) as usize;
                words[offset / 64] |= 1_u64 << (offset % 64);
            }
            let mut rank = 0;
            let ranks = words
                .iter()
                .map(|word| {
                    let before = rank;
                    rank += word.count_ones();
                    before
                })
                .collect();
            U64Positions::Sparse {
                words,
                ranks,
                positions,
            }
        } else {
            return None;
        };
        Some(Self {
            first,
            last,
            positions,
        })
    }

    pub(super) fn first(&self) -> u64 {
        self.first
    }

    pub(super) fn last(&self) -> u64 {
        self.last
    }

    pub(super) fn get(&self, key: u64, addresses: &UInt64Array) -> Option<u64> {
        if key < self.first || key > self.last {
            return None;
        }
        let offset = key - self.first;
        let position = match &self.positions {
            U64Positions::Range { first_address } => return first_address.checked_add(offset),
            U64Positions::Dense(positions) => positions.value(offset as usize),
            U64Positions::Sparse {
                words,
                ranks,
                positions,
            } => {
                let word_index = (offset / 64) as usize;
                let bit = 1_u64 << (offset % 64);
                let word = words[word_index];
                if word & bit == 0 {
                    return None;
                }
                let rank = ranks[word_index] + (word & (bit - 1)).count_ones();
                positions.value(rank as usize)
            }
        };
        Some(addresses.value(position as usize))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn oracle_group_unsorted_keys(
        pages_meta: &RegularU64Pages,
        keys: &UInt64Array,
        page_ids: &[u32],
    ) -> Option<(UInt32Array, Vec<LookupPage>)> {
        let page_ids = page_ids.get(pages_meta.start..)?;
        if page_ids.len() > keys.len() - keys.null_count()
            || !page_ids
                .windows(2)
                .all(|pair| pair[0].checked_add(1) == Some(pair[1]))
        {
            return None;
        }
        let mut offsets = vec![0_usize; page_ids.len()];
        let mut candidates = Vec::with_capacity(keys.len() - keys.null_count());
        for (position, key) in keys.iter().enumerate() {
            if let Some(key) = key
                && key >= pages_meta.first
                && key <= pages_meta.last
            {
                let page = ((key - pages_meta.first) / pages_meta.width) as usize;
                offsets[page] = offsets[page].checked_add(1)?;
                candidates.push((page, position as u32));
            }
        }
        let mut end = 0_usize;
        for offset in &mut offsets {
            end = end.checked_add(*offset)?;
            *offset = end;
        }
        let mut order = vec![0_u32; candidates.len()];
        for (page, position) in candidates.into_iter().rev() {
            offsets[page] -= 1;
            order[offsets[page]] = position;
        }
        let mut pages = Vec::with_capacity(page_ids.len());
        for (page, &page_id) in page_ids.iter().enumerate() {
            let start = offsets[page];
            let end = offsets.get(page + 1).copied().unwrap_or(order.len());
            if start != end {
                pages.push(LookupPage {
                    page_id,
                    key_range: Some((start, end)),
                });
            }
        }
        Some((order.into(), pages))
    }

    fn assert_matches_oracle(pages_meta: &RegularU64Pages, keys: &UInt64Array, page_ids: &[u32]) {
        let actual = pages_meta.group_unsorted_keys(keys, page_ids);
        let expected = oracle_group_unsorted_keys(pages_meta, keys, page_ids);
        match (actual, expected) {
            (None, None) => {}
            (Some((a_order, a_pages)), Some((e_order, e_pages))) => {
                assert_eq!(a_order, e_order);
                assert_eq!(a_pages.len(), e_pages.len());
                for (a, e) in a_pages.iter().zip(e_pages.iter()) {
                    assert_eq!(a.page_id, e.page_id);
                    assert_eq!(a.key_range, e.key_range);
                }
            }
            (a, e) => panic!("mismatch: actual={a:?}, expected={e:?}"),
        }
    }

    #[test]
    fn test_group_unsorted_keys_matches_oracle_edge_cases() {
        let configs: &[(u64, u64, u64, &[u32])] = &[
            (100, 100, 1, &[0]),
            (100, 103, 1, &[0, 1, 2, 3]),
            (100, 107, 2, &[10, 11, 12, 13]),
            (1_000, 5_095, 1024, &[0, 1, 2, 3]),
            (100, 111, 3, &[5, 6, 7, 8]),
            (100, 127, 7, &[0, 1, 2, 3]),
            (100, 4_099, 1000, &[0, 1, 2, 3]),
            (0, u64::MAX - 1, u64::MAX, &[0]),
            (u64::MAX - 10, u64::MAX, 3, &[0, 1, 2, 3]),
        ];

        for &(first, last, width, page_ids) in configs {
            let meta = RegularU64Pages {
                first,
                last,
                width,
                start: 0,
            };

            let mut boundary_keys = vec![
                first.saturating_sub(1),
                first,
                first.saturating_add(1),
                last.saturating_sub(1),
                last,
                last.saturating_add(1),
                0,
                u64::MAX,
            ];
            if width > 1 && first.checked_add(width).is_some() {
                boundary_keys.push(first + width - 1);
                boundary_keys.push(first + width);
            }
            let non_null = UInt64Array::from(boundary_keys.clone());
            assert_matches_oracle(&meta, &non_null, page_ids);

            let with_nulls = UInt64Array::from(
                boundary_keys
                    .iter()
                    .enumerate()
                    .map(|(i, &k)| if i % 3 == 0 { None } else { Some(k) })
                    .collect::<Vec<_>>(),
            );
            assert_matches_oracle(&meta, &with_nulls, page_ids);

            // Empty input
            let empty = UInt64Array::from(Vec::<u64>::new());
            assert_matches_oracle(&meta, &empty, page_ids);

            // All out of range (when possible)
            if first > 0 {
                let below = UInt64Array::from(vec![first - 1; page_ids.len() + 1]);
                assert_matches_oracle(&meta, &below, page_ids);
            }
            if last < u64::MAX {
                let above = UInt64Array::from(vec![last + 1; page_ids.len() + 1]);
                assert_matches_oracle(&meta, &above, page_ids);
            }
        }
    }

    #[test]
    fn test_group_unsorted_keys_matches_oracle_fuzz() {
        let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for &width in &[1_u64, 2, 3, 7, 64, 1000, 1024] {
            let num_pages = 16_usize;
            let first = 10_000_u64;
            let last = first + width * num_pages as u64 - 1;
            let page_ids: Vec<u32> = (100..100 + num_pages as u32).collect();
            let meta = RegularU64Pages {
                first,
                last,
                width,
                start: 0,
            };

            let span = (last - first + 1).saturating_add(width);
            let base = first.saturating_sub(width / 2);
            let non_null_vals: Vec<u64> = (0..128).map(|_| base + (next_u64() % span)).collect();
            assert_matches_oracle(&meta, &UInt64Array::from(non_null_vals.clone()), &page_ids);

            let null_vals: Vec<Option<u64>> = non_null_vals
                .into_iter()
                .map(|v| if next_u64() % 5 == 0 { None } else { Some(v) })
                .collect();
            assert_matches_oracle(&meta, &UInt64Array::from(null_vals), &page_ids);
        }
    }
}
