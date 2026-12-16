// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ops::Range;

use lance_core::{Error, Result};
use lance_table::rowids::{RowIdSequence, segment::U64Segment};

/// A large, dense, strictly increasing carrier can be decoded as one range
/// and its missing positions, using much less staging than its full UInt64s.
pub(super) const MIN_ORDERED_ROWS: usize = 128 * 1024;
const MAX_HOLES: usize = 1024 * 1024;

pub(super) struct RowIdBuffer {
    values: Values,
    file_rows: usize,
    last: Option<u64>,
    duplicate: Option<u64>,
    unordered: bool,
}

enum Values {
    Ordered(OrderedRange),
    Raw(Vec<u64>),
}

#[derive(Default)]
struct OrderedRange {
    range: Range<u64>,
    holes: Vec<u32>,
}

impl RowIdBuffer {
    pub(super) fn new(file_rows: usize) -> Self {
        Self {
            values: Values::Ordered(OrderedRange::default()),
            file_rows,
            last: None,
            duplicate: None,
            unordered: false,
        }
    }

    pub(super) fn append(&mut self, batch: &[u64], rows_read: usize) {
        if batch.is_empty() {
            return;
        }
        if !self.unordered {
            for &id in batch {
                if let Some(previous) = self.last {
                    if previous > id {
                        self.unordered = true;
                        break;
                    }
                    if previous == id {
                        self.duplicate.get_or_insert(id);
                    }
                }
                self.last = Some(id);
            }
        }

        self.values = match std::mem::replace(&mut self.values, Values::Raw(Vec::new())) {
            Values::Ordered(mut ordered) => {
                let hole_limit = MAX_HOLES.min(self.file_rows / 8);
                if self.duplicate.is_none()
                    && !self.unordered
                    && ordered.append(batch, rows_read, hole_limit)
                {
                    Values::Ordered(ordered)
                } else {
                    tracing::debug!(
                        physical_rows = self.file_rows,
                        prefix_rows = rows_read - batch.len(),
                        span = ordered.range.end - ordered.range.start,
                        holes = ordered.holes.len(),
                        "falling back to raw spilled row IDs"
                    );
                    let mut values = ordered.into_raw(self.file_rows);
                    values.extend_from_slice(batch);
                    Values::Raw(values)
                }
            }
            Values::Raw(mut values) => {
                values.extend_from_slice(batch);
                Values::Raw(values)
            }
        };
    }

    pub(super) fn finish(self, file_path: &str) -> Result<RowIdSequence> {
        match self.values {
            Values::Ordered(ordered) => {
                let span = ordered.range.end - ordered.range.start;
                let holes = ordered.holes.len();
                let mut sequence = RowIdSequence::from(ordered.range);
                sequence.mask(ordered.holes)?;
                tracing::debug!(
                    physical_rows = self.file_rows,
                    span,
                    holes,
                    bitmap = matches!(sequence.segments(), [U64Segment::RangeWithBitmap { .. }]),
                    "encoded ordered spilled row IDs"
                );
                Ok(sequence)
            }
            Values::Raw(values) => {
                if !self.unordered
                    && let Some(duplicate) = self.duplicate
                {
                    let corrupt = || {
                        Error::corrupt_file_named(
                            file_path,
                            format!(
                                "spilled stable row id {duplicate} has multiple physical positions in a range encoding"
                            ),
                        )
                    };
                    // The infallible slice constructor assumes uniqueness.
                    // Guard its hole-count subtraction before asking it which
                    // encoding it would use for the persisted values.
                    if let (Some(&first), Some(&last)) = (values.first(), values.last())
                        && u128::from(last) - u128::from(first) + 1 < values.len() as u128
                    {
                        return Err(corrupt());
                    }
                    let sequence = RowIdSequence::from(values.as_slice());
                    if !matches!(sequence.segments(), [U64Segment::SortedArray(_)]) {
                        return Err(corrupt());
                    }
                    return Ok(sequence);
                }
                Ok(RowIdSequence::from(values.as_slice()))
            }
        }
    }
}

impl OrderedRange {
    fn append(&mut self, batch: &[u64], rows_read: usize, hole_limit: usize) -> bool {
        let first = if self.range.is_empty() {
            batch[0]
        } else {
            self.range.start
        };
        let Some(end) = batch.last().and_then(|last| last.checked_add(1)) else {
            return false;
        };
        let Some(span) = end.checked_sub(first) else {
            return false;
        };
        let Ok(span) = u32::try_from(span) else {
            return false;
        };
        let Some(hole_count) = (span as usize).checked_sub(rows_read) else {
            return false;
        };
        if hole_count > hole_limit {
            return false;
        }

        if hole_count > self.holes.capacity() {
            let target = hole_count.next_power_of_two().min(hole_limit);
            self.holes.reserve_exact(target - self.holes.len());
        }
        let mut next = if self.range.is_empty() {
            0
        } else {
            (self.range.end - first) as u32
        };
        for &id in batch {
            let offset = (id - first) as u32;
            if next < offset {
                self.holes.extend(next..offset);
            }
            next = offset + 1;
        }
        self.range = first..end;
        true
    }

    fn into_raw(self, capacity: usize) -> Vec<u64> {
        let mut values = Vec::with_capacity(capacity);
        let mut next = self.range.start;
        for offset in self.holes {
            let hole = self.range.start + u64::from(offset);
            values.extend(next..hole);
            next = hole + 1;
        }
        values.extend(next..self.range.end);
        values
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_table::rowids::write_row_ids;

    #[test]
    fn ordered_staging_matches_slice_and_replays_late_fallbacks() {
        const ROWS: u64 = 3 * 65_536;
        let dense: Vec<_> = (0..ROWS).filter(|id| id % 11 != 0).collect();
        let mut inverted = dense.clone();
        let len = inverted.len();
        inverted.swap(len - 2, len - 1);
        let mut sparse_gap = dense.clone();
        *sparse_gap.last_mut().unwrap() = u64::from(u32::MAX) + dense[0];
        let mut max_id = dense.clone();
        *max_id.last_mut().unwrap() = u64::MAX;
        for (ids, ordered) in [
            (dense, true),
            (inverted, false),
            (sparse_gap, false),
            (max_id, false),
        ] {
            let mut buffer = RowIdBuffer::new(ids.len());
            let mut rows_read = 0;
            for batch in ids.chunks(65_536) {
                rows_read += batch.len();
                buffer.append(batch, rows_read);
            }
            assert_eq!(matches!(&buffer.values, Values::Ordered(_)), ordered);
            let encoded = buffer.finish("row-ids.lance").unwrap();
            assert!(encoded.iter().eq(ids.iter().copied()));
            let expected = RowIdSequence::from(ids.as_slice());
            assert_eq!(write_row_ids(&encoded), write_row_ids(&expected));
        }
    }
}
