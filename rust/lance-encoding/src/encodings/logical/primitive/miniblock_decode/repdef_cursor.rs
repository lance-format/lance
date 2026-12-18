// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ops::Range;

use lance_core::Result;

use super::{DecodeMiniBlockTask, PreambleAction};

#[derive(Debug, Clone, Copy)]
struct ReadyCursor {
    /// Index of the first element with `rep[i] == max_rep` (start of row 0 after preamble).
    first_row_start: usize,
    /// Count of visible items (`def <= max_visible_def`, or all levels when `def` is `None`)
    /// strictly before `first_row_start`.
    items_in_preamble: u64,
    /// Current 0-based row index (after preamble) corresponding to `(level_idx, item_idx)`.
    current_row: u64,
    /// Current index into `rep` (and `def` when present).
    /// Either `level_idx < rep.len()` with `rep[level_idx] == max_rep`, or
    /// `level_idx == rep.len()` once the cursor has advanced past the last row.
    level_idx: usize,
    /// Count of visible items in `0..level_idx`.
    item_idx: u64,
}

impl ReadyCursor {
    /// Advances `(current_row, level_idx, item_idx)` forward from `current_row` to the start
    /// of `target_row`, or to the end of the chunk (`level_idx == rep.len()`) if fewer than
    /// `target_row` rows exist.
    ///
    /// Preconditions:
    /// - `target_row > self.current_row`
    /// - `self.level_idx < rep.len()`
    /// - `def.is_none_or(|d| d.len() == rep.len())`
    #[inline]
    fn advance_to(
        &mut self,
        rep: &[u16],
        def: Option<&[u16]>,
        max_rep: u16,
        max_visible_def: u16,
        target_row: u64,
    ) {
        debug_assert!(target_row > self.current_row);
        debug_assert!(self.level_idx < rep.len());

        let mut row = self.current_row;
        let scan_start = self.level_idx + 1;

        if let Some(def) = def {
            debug_assert_eq!(def.len(), rep.len());
            // Consume the first level of `current_row`; its `rep == max_rep` marks the
            // start of `current_row` rather than the next row boundary.
            let mut items = self.item_idx + u64::from(def[self.level_idx] <= max_visible_def);
            for (offset, (&r, &d)) in rep[scan_start..].iter().zip(&def[scan_start..]).enumerate() {
                if r == max_rep {
                    row += 1;
                    if row == target_row {
                        self.current_row = row;
                        self.level_idx = scan_start + offset;
                        self.item_idx = items;
                        return;
                    }
                }
                items += u64::from(d <= max_visible_def);
            }
            self.current_row = row + 1;
            self.level_idx = rep.len();
            self.item_idx = items;
        } else {
            for (offset, &r) in rep[scan_start..].iter().enumerate() {
                if r == max_rep {
                    row += 1;
                    if row == target_row {
                        let next_level = scan_start + offset;
                        self.current_row = row;
                        self.level_idx = next_level;
                        self.item_idx = next_level as u64;
                        return;
                    }
                }
            }
            self.current_row = row + 1;
            self.level_idx = rep.len();
            self.item_idx = rep.len() as u64;
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum CursorState {
    Uninitialized,
    Ready(ReadyCursor),
    /// Chunk cannot use the monotonic streaming fast path (e.g., empty `rep`, all-preamble,
    /// or mismatched `rep`/`def`/`total_items`); always delegate to
    /// [`DecodeMiniBlockTask::map_range`].
    FallbackOnly,
}

/// Zero-allocation monotonic streaming cursor over a single mini-block chunk's decoded
/// repetition/definition levels.
///
/// Parses the chunk preamble at most once and advances linearly in O(L + K) time across
/// monotonically ascending non-overlapping row selections within the chunk, instead of
/// rescanning from level 0 on every selection (O(K * L)).
///
/// Any `PreambleAction::Take`, non-monotonic selection (`range.start < current_row`),
/// reversed range, out-of-bounds row start, or structurally irregular chunk safely falls
/// back to [`DecodeMiniBlockTask::map_range`], preserving bit-identical output.
///
/// Callers must pass the same chunk's `(rep, def)` slices across all calls on a cursor.
#[derive(Debug, Clone, Copy)]
pub(super) struct ChunkRepDefCursor {
    max_rep: u16,
    max_visible_def: u16,
    total_items: u64,
    state: CursorState,
}

impl ChunkRepDefCursor {
    pub(super) fn new(max_rep: u16, max_visible_def: u16, total_items: u64) -> Self {
        Self {
            max_rep,
            max_visible_def,
            total_items,
            state: CursorState::Uninitialized,
        }
    }

    pub(super) fn map_range(
        &mut self,
        range: Range<u64>,
        rep: Option<&[u16]>,
        def: Option<&[u16]>,
        preamble_action: PreambleAction,
    ) -> Result<(Range<u64>, Range<u64>)> {
        let Some(rep) = rep else {
            return Ok((range.clone(), range));
        };

        let fallback = || {
            DecodeMiniBlockTask::map_range(
                range.clone(),
                Some(&rep),
                def.as_ref(),
                self.max_rep,
                self.max_visible_def,
                self.total_items,
                preamble_action,
            )
        };

        // `PreambleAction::Take` happens at most once per chunk (when continuing a prior
        // chunk's trailer) and covers all-preamble chunks; delegate directly to `map_range`
        // without initializing or disturbing cursor position for subsequent `Skip` ranges.
        if preamble_action == PreambleAction::Take {
            return fallback();
        }

        if matches!(self.state, CursorState::Uninitialized) {
            self.state = self.init_state(rep, def);
        }

        let CursorState::Ready(ready) = &mut self.state else {
            return fallback();
        };

        // Guard against `PreambleAction::Absent` on a chunk that actually starts with a
        // preamble so debug assertions and behavior match `map_range`.
        if preamble_action == PreambleAction::Absent && ready.first_row_start != 0 {
            return fallback();
        }

        // Empty row ranges return the preamble boundary directly without advancing the
        // cursor, matching `DecodeMiniBlockTask::map_range`.
        if range.start == range.end {
            debug_assert!(ready.items_in_preamble <= self.total_items);
            return Ok((
                ready.items_in_preamble..ready.items_in_preamble,
                ready.first_row_start as u64..ready.first_row_start as u64,
            ));
        }

        // Fall back on reversed, non-monotonic, or already-exhausted cursor positions.
        if range.start > range.end
            || range.start < ready.current_row
            || ready.level_idx >= rep.len()
        {
            return fallback();
        }

        if range.start > ready.current_row {
            ready.advance_to(rep, def, self.max_rep, self.max_visible_def, range.start);
            // If `range.start` lies at or beyond the end of the chunk's rows, delegate to
            // `map_range` to preserve exact behavior on corrupt selections.
            if ready.level_idx >= rep.len() {
                return fallback();
            }
        }

        let start_item = ready.item_idx;
        let start_level = ready.level_idx as u64;

        if def.is_none() && range.end >= self.total_items {
            // Without definition levels, `rep.len() == total_items >= num_rows_in_chunk`,
            // so `range.end >= total_items` always reaches the end of the chunk.
            ready.level_idx = rep.len();
            ready.item_idx = rep.len() as u64;
        } else {
            ready.advance_to(rep, def, self.max_rep, self.max_visible_def, range.end);
        }

        let end_item = ready.item_idx;
        let end_level = ready.level_idx as u64;

        debug_assert!(end_item <= self.total_items);
        Ok((start_item..end_item, start_level..end_level))
    }

    fn init_state(&self, rep: &[u16], def: Option<&[u16]>) -> CursorState {
        if rep.is_empty()
            || def.is_some_and(|d| d.len() != rep.len())
            || (def.is_none() && rep.len() as u64 != self.total_items)
        {
            return CursorState::FallbackOnly;
        }

        let (first_row_start, items_in_preamble) = if let Some(def) = def {
            let mut items = 0_u64;
            let mut first = None;
            for (idx, (&r, &d)) in rep.iter().zip(def).enumerate() {
                if r == self.max_rep {
                    first = Some(idx);
                    break;
                }
                items += u64::from(d <= self.max_visible_def);
            }
            (first, items)
        } else {
            let first = rep.iter().position(|&r| r == self.max_rep);
            let items = first.unwrap_or(rep.len()) as u64;
            (first, items)
        };

        let Some(first_row_start) = first_row_start else {
            return CursorState::FallbackOnly;
        };

        CursorState::Ready(ReadyCursor {
            first_row_start,
            items_in_preamble,
            current_row: 0,
            level_idx: first_row_start,
            item_idx: items_in_preamble,
        })
    }
}
