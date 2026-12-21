// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

// At most this many physical rows can contribute ranges to an in-flight
// window, regardless of how fragmented the caller's selection is.
const WINDOW_ROWS: u64 = 64 * 1024;

#[derive(Clone)]
pub(super) struct PhysicalReadWindows {
    selection: Arc<RowAddrTreeMap>,
    fragment_id: u32,
    deleted: Option<Arc<DeletionVector>>,
    next: u64,
    end: u64,
}

impl PhysicalReadWindows {
    pub(super) fn new(
        selection: Arc<RowAddrTreeMap>,
        fragment_id: u32,
        physical_rows: u64,
        deleted: Option<Arc<DeletionVector>>,
    ) -> Self {
        let (next, end) = match selection.get(&fragment_id) {
            Some(RowAddrSelection::Full) => (0, physical_rows),
            Some(RowAddrSelection::Partial(bitmap)) => bitmap
                .min()
                .zip(bitmap.max())
                .map_or((0, 0), |(first, last)| {
                    (u64::from(first), u64::from(last) + 1)
                }),
            None => (0, 0),
        };
        Self {
            selection,
            fragment_id,
            deleted: deleted.filter(|deleted| !deleted.is_empty()),
            next,
            end: end.min(physical_rows),
        }
    }
}

impl Iterator for PhysicalReadWindows {
    type Item = Vec<Range<u64>>;

    fn next(&mut self) -> Option<Self::Item> {
        let selection = self.selection.get(&self.fragment_id)?;
        while self.next < self.end {
            let start = self.next;
            self.next = (start + WINDOW_ROWS).min(self.end);
            let offsets = start as u32..=(self.next - 1) as u32;
            if self.deleted.as_ref().is_some_and(|deleted| {
                deleted.len() as u64 >= self.next - start
                    && u32::try_from(self.next)
                        .is_ok_and(|end| deleted.contains_range(start as u32..end))
            }) {
                continue;
            }
            if self.deleted.is_none()
                && match selection {
                    RowAddrSelection::Full => true,
                    RowAddrSelection::Partial(bitmap) => bitmap.contains_range(offsets.clone()),
                }
            {
                return Some(std::iter::once(start..self.next).collect());
            }
            let mut ranges: Vec<Range<u64>> = Vec::new();
            let mut add = |offset| {
                if self
                    .deleted
                    .as_ref()
                    .is_some_and(|deleted| deleted.contains(offset))
                {
                    return;
                }
                let offset = u64::from(offset);
                if let Some(previous) = ranges.last_mut().filter(|range| range.end == offset) {
                    previous.end += 1;
                } else {
                    ranges.push(offset..offset + 1);
                }
            };
            match selection {
                RowAddrSelection::Full => offsets.for_each(&mut add),
                RowAddrSelection::Partial(bitmap) => bitmap.range(offsets).for_each(add),
            }
            if !ranges.is_empty() {
                return Some(ranges);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fragmented_physical_selection_is_windowed_after_deletions() {
        let rows = WINDOW_ROWS * 5;
        let deletion_start = WINDOW_ROWS * 2 + 4;
        let requested = (0..rows)
            .step_by(5)
            .map(|offset| offset as u32)
            .collect::<RoaringBitmap>();
        let mut selection = RowAddrTreeMap::new();
        selection.insert_bitmap(7, requested);
        let mut deleted = RoaringBitmap::new();
        deleted.insert_range(deletion_start as u32..rows as u32);
        let windows: Vec<_> = PhysicalReadWindows::new(
            Arc::new(selection),
            7,
            rows,
            Some(Arc::new(DeletionVector::Bitmap(deleted))),
        )
        .collect();
        assert_eq!(windows.len(), 3);
        assert!(
            windows
                .iter()
                .all(|ranges| ranges.last().unwrap().end - ranges[0].start <= WINDOW_ROWS)
        );
        assert_eq!(
            windows.into_iter().flatten().flatten().collect::<Vec<_>>(),
            (0..deletion_start).step_by(5).collect::<Vec<_>>(),
        );
    }

    #[test]
    fn fully_deleted_physical_selection_has_no_read_windows() {
        let rows = WINDOW_ROWS * 8;
        let deleted_range = WINDOW_ROWS as u32..(WINDOW_ROWS * 5) as u32;
        let mut deleted = RoaringBitmap::new();
        deleted.insert_range(deleted_range.clone());
        for step in [1, 5] {
            let mut selection = RowAddrTreeMap::new();
            selection.insert_bitmap(7, deleted_range.clone().step_by(step).collect());
            let windows = PhysicalReadWindows::new(
                Arc::new(selection),
                7,
                rows,
                Some(Arc::new(DeletionVector::Bitmap(deleted.clone()))),
            );
            assert_eq!(windows.count(), 0);
        }
    }
}
