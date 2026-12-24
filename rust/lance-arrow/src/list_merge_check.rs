// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Checking that the lists of two tables merge, one batch at a time.
//!
//! This module is internal to Lance. It is public only because the fragment
//! updater, which lives in another crate, uses it, and it may change without
//! notice.

mod required;

use std::collections::BTreeMap;

use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, GenericListArray, OffsetSizeTrait, RecordBatch,
    StructArray, cast::AsArray,
};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Fields};

use self::required::{first_unfilled_row, list_items_type};
use crate::{adjust_child_validity, hide_items_revealed_by, holds_struct, trim_list};

/// Two lists that [`RecordBatchExt::merge`](crate::RecordBatchExt::merge) cannot
/// merge, found by a [`ListMergeCheck`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListMismatch {
    /// The field names from the column down to the list, joined with dots.
    pub path: String,
    /// The length of the left list.
    pub left_len: usize,
    /// The length of the right list in the same place.
    pub right_len: usize,
}

/// What the batches seen so far say about one list that both sides hold.
#[derive(Default)]
struct ListLevel {
    /// The lengths of the first two lists that differ.
    mismatch: Option<(usize, usize)>,
    /// Whether a list is valid on the left, or on the right, in any row.
    left_valid: bool,
    right_valid: bool,
    /// The lengths of the first two lists that fail the merge if the left side, or
    /// the right one, is null in every row. See [`first_unfilled_row`].
    left_unfilled: Option<(usize, usize)>,
    right_unfilled: Option<(usize, usize)>,
}

impl ListLevel {
    /// A side that is null in every row stands in for values it does not have
    /// and takes the lengths of the other side.
    fn has_placeholder(&self) -> bool {
        !(self.left_valid && self.right_valid)
    }

    /// The lengths of the first two lists that fail the merge at this level. The
    /// merge looks for a null left side first.
    fn failure(&self) -> Option<(usize, usize)> {
        if !self.left_valid {
            self.left_unfilled
        } else if !self.right_valid {
            self.right_unfilled
        } else {
            self.mismatch
        }
    }
}

/// Tells whether [`RecordBatchExt::merge`](crate::RecordBatchExt::merge) can
/// merge two tables whose lists hold different struct fields, with each table
/// taken as one batch, while seeing them only a batch at a time.
///
/// The merge needs the same list lengths on both sides, unless one side is null
/// in every row of the batch, in which case that side takes the lengths of the
/// other. Its own fields are then null in those items, which fails if one of them is
/// required. A slice can merge when the whole does not: a slice where one side
/// happens to be all null can pass. A slice of two tables that merge as a whole
/// always merges. The answer for the whole is therefore the one that holds for
/// every way of slicing the rows.
///
/// Two lists are compared even when both sides have the same Arrow type, a
/// case in which the merge keeps the left column without a look at the right.
/// A side that was read through a projection can have the type of the other and
/// still come from another file.
///
/// Pass every pair of batches to [`Self::observe`], then read
/// [`Self::mismatch`]. Memory use does not grow with the number of rows. The
/// lists of a column are compared in one pass over the batch, however its
/// deleted rows are spread. A list inside the items of a list is walked once
/// for each run of live rows.
///
/// Internal to Lance, see the [module documentation](self).
#[derive(Default)]
pub struct ListMergeCheck {
    /// All fields of the left table, if the batches hold only some of them.
    left_fields: Option<Fields>,
    levels: BTreeMap<Vec<String>, ListLevel>,
}

/// Whether `data_type` is or holds a list that the check compares: a
/// variable-size list with a struct somewhere below it.
fn holds_struct_list(data_type: &DataType) -> bool {
    match data_type {
        DataType::List(item) | DataType::LargeList(item) => holds_struct(item.data_type()),
        DataType::Struct(fields) => {
            let mut types = fields.iter().map(|field| field.data_type());
            types.any(holds_struct_list)
        }
        DataType::FixedSizeList(item, _) => holds_struct_list(item.data_type()),
        _ => false,
    }
}

impl ListMergeCheck {
    /// A check for left batches that hold only some of `left_fields`, the fields of
    /// the left table. One leaf of a list is enough to compare its lengths, but a
    /// left list that is null in every row lacks a value for every required field.
    pub fn with_left_fields(left_fields: Fields) -> Self {
        Self {
            left_fields: Some(left_fields),
            levels: BTreeMap::new(),
        }
    }

    /// Take in the same rows of the left and the right table.
    ///
    /// A row that is null in `live` is a deleted row, whose lists never reach
    /// the merge with different lengths: a fragment reader empties the lists of
    /// a deleted row where its files disagree, and nulls a struct or a fixed
    /// size list that only some of them have. Such a row is not compared, but a
    /// valid list in it still keeps its side from standing in as all null. That
    /// covers the lists of the row down to the first list on each path. The items
    /// of a deleted row's list are not read, so the lists inside them are not
    /// counted, and neither is a required field that a side which is all null
    /// lacks there. The caller therefore has to pass rows in which such a list is
    /// empty or null on both sides, or has another length on each side, which is
    /// what a fragment holds after an update. Without `live` every row is merged
    /// as it is.
    pub fn observe(&mut self, left: &RecordBatch, right: &RecordBatch, live: Option<&NullBuffer>) {
        debug_assert_eq!(left.num_rows(), right.num_rows());
        debug_assert!(live.is_none_or(|live| live.len() == left.num_rows()));
        self.walk_struct(
            &mut Vec::new(),
            &StructArray::from(left.clone()),
            &StructArray::from(right.clone()),
            live,
        );
    }

    /// The first pair of lists that fails the merge of everything observed.
    pub fn mismatch(&self) -> Option<ListMismatch> {
        self.levels.iter().find_map(|(path, level)| {
            let (left_len, right_len) = level.failure()?;
            // Below a placeholder the merge has only one side to read.
            let reached = self
                .levels
                .iter()
                .filter(|(above, _)| above.len() < path.len() && path.starts_with(above))
                .all(|(_, level)| !level.has_placeholder());
            reached.then(|| ListMismatch {
                path: path.join("."),
                left_len,
                right_len,
            })
        })
    }

    fn walk_struct(
        &mut self,
        path: &mut Vec<String>,
        left: &StructArray,
        right: &StructArray,
        live: Option<&NullBuffer>,
    ) {
        for (left_field, left_column) in left.fields().iter().zip(left.columns()) {
            let Some((index, right_field)) = right.fields().find(left_field.name()) else {
                continue;
            };
            path.push(left_field.name().clone());
            self.walk_field(
                path,
                (left_column, left.nulls()),
                (right.column(index), right.nulls()),
                left_field.is_nullable() && right_field.is_nullable(),
                live,
            );
            path.pop();
        }
    }

    /// Visit a field that both sides have, each with the validity of its parent.
    /// The rows that are null in `live` are deleted rows.
    fn walk_field(
        &mut self,
        path: &mut Vec<String>,
        (left, left_parent): (&ArrayRef, Option<&NullBuffer>),
        (right, right_parent): (&ArrayRef, Option<&NullBuffer>),
        nullable: bool,
        live: Option<&NullBuffer>,
    ) {
        let is_list = match (left.data_type(), right.data_type()) {
            (DataType::Struct(_), DataType::Struct(_)) => false,
            (
                DataType::FixedSizeList(left_item, left_size),
                DataType::FixedSizeList(right_item, right_size),
            ) if left_size == right_size
                && holds_struct(left_item.data_type())
                && holds_struct(right_item.data_type()) =>
            {
                false
            }
            (DataType::List(left_item), DataType::List(right_item))
            | (DataType::LargeList(left_item), DataType::LargeList(right_item))
                if holds_struct(left_item.data_type()) && holds_struct(right_item.data_type()) =>
            {
                true
            }
            // The merge keeps the left column of anything else.
            _ => return,
        };
        let mut left = adjust_child_validity(left, left_parent);
        let mut right = adjust_child_validity(right, right_parent);
        if let Some(live) = live.filter(|_| nullable && !is_list)
            && let Some(either) = NullBuffer::union(left.nulls(), right.nulls())
        {
            // In a deleted row the reader nulls what either side lacks. A live
            // row keeps the validity of its own side.
            let either = NullBuffer::new(either.inner() | live.inner());
            left = adjust_child_validity(&left, Some(&either));
            right = adjust_child_validity(&right, Some(&either));
        }
        match left.data_type() {
            DataType::Struct(_) => {
                self.walk_struct(path, left.as_struct(), right.as_struct(), live)
            }
            DataType::List(_) => self.walk_list::<i32>(path, left.as_list(), right.as_list(), live),
            DataType::LargeList(_) => {
                self.walk_list::<i64>(path, left.as_list(), right.as_list(), live)
            }
            DataType::FixedSizeList(_, _) => self.walk_fixed_size_list(
                path,
                left.as_fixed_size_list(),
                right.as_fixed_size_list(),
                live,
            ),
            _ => unreachable!(),
        }
    }

    fn walk_list<T: OffsetSizeTrait>(
        &mut self,
        path: &mut Vec<String>,
        left: &GenericListArray<T>,
        right: &GenericListArray<T>,
        live: Option<&NullBuffer>,
    ) {
        let level = self.levels.entry(path.clone()).or_default();
        level.left_valid |= left.null_count() < left.len();
        level.right_valid |= right.null_count() < right.len();
        // The live rows, as runs. The lists of a deleted row are not compared.
        let rows = left.len().min(right.len());
        let runs = match live {
            Some(live) => {
                let runs = live.valid_slices();
                runs.map(|(start, end)| (start.min(rows), end.min(rows)))
                    .collect()
            }
            None => vec![(0, rows)],
        };
        // The lengths are read from the offsets where they are: one pass over
        // the rows, however many runs the deleted rows cut the batch into.
        let length = |offsets: &[T], row: usize| (offsets[row + 1] - offsets[row]).as_usize();
        let (left_offsets, right_offsets) = (left.value_offsets(), right.value_offsets());
        let mismatch = runs.iter().find_map(|&(start, end)| {
            (start..end)
                .map(|row| (length(left_offsets, row), length(right_offsets, row)))
                .find(|(left, right)| left != right)
        });
        let (DataType::List(left_item) | DataType::LargeList(left_item)) = left.data_type() else {
            unreachable!()
        };
        let (DataType::List(right_item) | DataType::LargeList(right_item)) = right.data_type()
        else {
            unreachable!()
        };
        // A side that is null here may be null in every row, and then stands in.
        let lengths_at = |row| (length(left_offsets, row), length(right_offsets, row));
        if level.left_unfilled.is_none() && left.null_count() == left.len() {
            let all_fields = self.left_fields.as_ref();
            let absent = all_fields.and_then(|fields| list_items_type(fields, path));
            let absent = absent.unwrap_or(left_item.data_type());
            level.left_unfilled = first_unfilled_row(absent, right, &runs).map(lengths_at);
        }
        if level.right_unfilled.is_none() && right.null_count() == right.len() {
            level.right_unfilled =
                first_unfilled_row(right_item.data_type(), left, &runs).map(lengths_at);
        }
        let mismatch = mismatch.or_else(|| {
            (left.len() != right.len()).then(|| {
                let (left, right) = (trim_list(left), trim_list(right));
                (left.values().len(), right.values().len())
            })
        });
        if let Some(mismatch) = mismatch {
            // Whatever the lists hold below is not merged: either this list is
            // refused, or one side of it is a placeholder.
            level.mismatch.get_or_insert(mismatch);
            return;
        }
        // Only a list further down has anything to record. The items of the
        // deleted rows differ between the sides, so each run is walked on its own.
        if !holds_struct_list(left_item.data_type()) || !holds_struct_list(right_item.data_type()) {
            return;
        }
        for (start, end) in runs {
            let left = trim_list(&left.slice(start, end - start));
            let right = trim_list(&right.slice(start, end - start));
            self.walk_items(
                path,
                left_item.name(),
                &hide_items_revealed_by(&left, right.nulls()),
                &hide_items_revealed_by(&right, left.nulls()),
                left_item.is_nullable() && right_item.is_nullable(),
                None,
            );
        }
    }

    /// A null row of a fixed size list keeps its item slots, so the two sides
    /// always line up and neither can be a placeholder.
    fn walk_fixed_size_list(
        &mut self,
        path: &mut Vec<String>,
        left: &FixedSizeListArray,
        right: &FixedSizeListArray,
        live: Option<&NullBuffer>,
    ) {
        let (DataType::FixedSizeList(left_item, size), DataType::FixedSizeList(right_item, _)) =
            (left.data_type(), right.data_type())
        else {
            unreachable!()
        };
        if left.len() != right.len() {
            return;
        }
        let hidden_items = |list: &FixedSizeListArray| {
            let nulls = list.nulls().map(|nulls| nulls.expand(*size as usize));
            adjust_child_validity(list.values(), nulls.as_ref())
        };
        // Every item of a row is live or deleted with its row.
        let live = live.map(|live| live.expand(*size as usize));
        self.walk_items(
            path,
            left_item.name(),
            &hidden_items(left),
            &hidden_items(right),
            left_item.is_nullable() && right_item.is_nullable(),
            live.as_ref(),
        );
    }

    /// Visit the items of a list. Struct items keep the path of their list, a
    /// list of lists adds the name of the item field.
    fn walk_items(
        &mut self,
        path: &mut Vec<String>,
        item_name: &str,
        left: &ArrayRef,
        right: &ArrayRef,
        nullable: bool,
        live: Option<&NullBuffer>,
    ) {
        let nested = !matches!(left.data_type(), DataType::Struct(_));
        if nested {
            path.push(item_name.to_string());
        }
        self.walk_field(path, (left, None), (right, None), nullable, live);
        if nested {
            path.pop();
        }
    }
}

#[cfg(test)]
mod tests;
