// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Checking that the lists and structs of two tables merge, one batch at a time.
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

use self::required::{first_unfilled_row, holds_required_field, list_items_type, struct_fields};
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

/// A required field that has no value in a row of the merged table, found by a
/// [`ListMergeCheck`]. The struct that holds it is null on the side that has the
/// field, and valid on the other.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingValue {
    /// The field names from the column down to the required field. The items of a
    /// list are not named if they are structs.
    pub path: Vec<String>,
    /// The row, counted over everything observed.
    pub row: usize,
    /// Whether the field is on the left side, whose struct is then null.
    pub on_left: bool,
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
/// The merge also fails where a struct, or an item of a list, is null on one side
/// and valid on the other, if the null side has a required field of its own. That
/// is a matter of one row, so no way of slicing the rows changes the answer.
///
/// Two lists are compared even when both sides have the same Arrow type, a
/// case in which the merge keeps the left column without a look at the right.
/// A side that was read through a projection can have the type of the other and
/// still come from another file.
///
/// Pass every pair of batches to [`Self::observe`], then read [`Self::mismatch`]
/// and [`Self::missing_value`]. The tables merge if both are `None`. Memory use does
/// not grow with the number of rows. The lists of a column are compared in one pass
/// over the batch, however its deleted rows are spread. The items of a list are
/// walked once for each run of live rows, if they hold another list or a required
/// field.
///
/// Internal to Lance, see the [module documentation](self).
#[derive(Default)]
pub struct ListMergeCheck {
    /// All fields of the left and the right table, if the batches hold only some.
    left_fields: Option<Fields>,
    right_fields: Option<Fields>,
    levels: BTreeMap<Vec<String>, ListLevel>,
    /// The number of rows observed.
    rows: usize,
    /// The first row in which a required field has no value.
    missing: Option<MissingValue>,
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
    /// A check for batches that hold only some of the fields of their tables, which
    /// are `left_fields` and `right_fields`. One leaf of a list is enough to compare
    /// its lengths, but a null list or struct lacks a value for every required field
    /// that the other table does not have.
    pub fn with_fields(left_fields: Fields, right_fields: Fields) -> Self {
        Self {
            left_fields: Some(left_fields),
            right_fields: Some(right_fields),
            ..Default::default()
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
    /// what a fragment holds after an update. A struct that only one side has in a
    /// deleted row is not a [`MissingValue`] either. Without `live` every row is
    /// merged as it is.
    pub fn observe(&mut self, left: &RecordBatch, right: &RecordBatch, live: Option<&NullBuffer>) {
        debug_assert_eq!(left.num_rows(), right.num_rows());
        debug_assert!(live.is_none_or(|live| live.len() == left.num_rows()));
        let (left, right) = (
            &StructArray::from(left.clone()),
            &StructArray::from(right.clone()),
        );
        let found_before = self.missing.is_some();
        self.walk_struct(&mut Vec::new(), left, right, live);
        if !found_before && self.missing.is_some() {
            // Below a list the walk sees items and not rows, so look at the rows of
            // this batch one by one. This happens once, for a table that is refused.
            let missing_in = |row: usize| {
                let mut check = Self {
                    left_fields: self.left_fields.clone(),
                    right_fields: self.right_fields.clone(),
                    rows: self.rows + row,
                    ..Default::default()
                };
                let live = live.map(|live| live.slice(row, 1));
                let (left, right) = (left.slice(row, 1), right.slice(row, 1));
                check.walk_struct(&mut Vec::new(), &left, &right, live.as_ref());
                check.missing
            };
            let first = (0..left.len()).find_map(missing_in);
            debug_assert!(first.is_some());
            self.missing = first.or(self.missing.take());
        }
        self.rows += left.len();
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

    /// The first row in which a required field has no value in the merged table.
    ///
    /// A side without a single valid list is reported by [`Self::mismatch`], also
    /// if the merge would fail for a required field.
    pub fn missing_value(&self) -> Option<&MissingValue> {
        self.missing.as_ref()
    }

    /// Look for a live row in which one side's struct is null, the other's is valid,
    /// and the null side has a required field that the other side does not have.
    fn find_missing_value(
        &mut self,
        path: &[String],
        left: &StructArray,
        right: &StructArray,
        live: Option<&NullBuffer>,
    ) {
        if self.missing.is_some() {
            return;
        }
        let shown_by_other = |nulls: Option<&NullBuffer>, other: Option<&NullBuffer>| {
            let Some(nulls) = nulls.filter(|nulls| nulls.null_count() > 0) else {
                return false;
            };
            let mut shown = !nulls.inner();
            for valid in [other, live].into_iter().flatten() {
                shown = &shown & valid.inner();
            }
            shown.count_set_bits() > 0
        };
        // A field with the same name on both sides is merged further down, or written
        // again on the right.
        let required = |fields: &Fields, other: &Fields| {
            let mut fields = fields.iter().filter(|field| !field.is_nullable());
            fields
                .find(|field| other.find(field.name()).is_none())
                .map(|field| field.name().clone())
        };
        let (all_left, all_right) = (self.left_fields.as_ref(), self.right_fields.as_ref());
        let left_fields = all_left
            .and_then(|fields| struct_fields(fields, path))
            .unwrap_or(left.fields());
        let right_fields = all_right
            .and_then(|fields| struct_fields(fields, path))
            .unwrap_or(right.fields());
        let (field, on_left) = if shown_by_other(left.nulls(), right.nulls())
            && let Some(field) = required(left_fields, right_fields)
        {
            (field, true)
        } else if shown_by_other(right.nulls(), left.nulls())
            && let Some(field) = required(right_fields, left_fields)
        {
            (field, false)
        } else {
            return;
        };
        self.missing = Some(MissingValue {
            path: [path, &[field]].concat(),
            row: self.rows,
            on_left,
        });
    }

    fn walk_struct(
        &mut self,
        path: &mut Vec<String>,
        left: &StructArray,
        right: &StructArray,
        live: Option<&NullBuffer>,
    ) {
        self.find_missing_value(path, left, right, live);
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
        let all_left = self.left_fields.as_ref();
        let left_items_type = all_left
            .and_then(|fields| list_items_type(fields, path))
            .unwrap_or(left_item.data_type());
        // A side that is null here may be null in every row, and then stands in.
        let lengths_at = |row| (length(left_offsets, row), length(right_offsets, row));
        if level.left_unfilled.is_none() && left.null_count() == left.len() {
            level.left_unfilled = first_unfilled_row(left_items_type, right, &runs).map(lengths_at);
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
        // Only a list further down or a required field has anything to record. The
        // items of the deleted rows differ between the sides, so each run is walked
        // on its own.
        let holds_lists =
            holds_struct_list(left_item.data_type()) && holds_struct_list(right_item.data_type());
        if !holds_lists
            && !holds_required_field(left_items_type)
            && !holds_required_field(right_item.data_type())
        {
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
