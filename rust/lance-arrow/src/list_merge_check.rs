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
mod tests {
    use std::sync::Arc;

    use arrow_array::{Int32Array, LargeListArray, ListArray};
    use arrow_buffer::{BooleanBuffer, OffsetBuffer};
    use arrow_schema::{Field, Fields};

    use super::*;
    use crate::merge;

    /// One side of a random table. Both sides of a case share `seed`, which sets
    /// the list lengths, and differ in the rest.
    struct Side {
        seed: u64,
        side: u64,
        /// How many of eight lists, items and parents are null.
        nulls: u64,
        /// How many of sixteen lists get another length than the other side's.
        noise: u64,
        /// Whether a null list keeps its items, as only an array built in
        /// memory can.
        null_lists_keep_items: bool,
        /// Whether the items hold a second list of structs.
        nested: bool,
        /// Whether the lists are large lists.
        large: bool,
        /// Whether the leaves are required. The items then have no nulls: the merge
        /// also fails where one side has an item that the other hides, and the check
        /// does not look for that.
        required: bool,
    }

    fn mix(values: &[u64]) -> u64 {
        values.iter().fold(0x9E37_79B9_7F4A_7C15, |hash, value| {
            let hash = (hash ^ value).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            hash ^ (hash >> 29)
        })
    }

    impl Side {
        fn draw(&self, what: u64, depth: u64, entry: &[u64]) -> u64 {
            mix(&[&[self.seed, what, depth], entry].concat())
        }

        fn validity(&self, what: u64, depth: u64, entries: &[Vec<u64>]) -> Option<NullBuffer> {
            let valid = entries
                .iter()
                .map(|entry| self.draw(what + self.side, depth, entry) % 8 >= self.nulls);
            Some(NullBuffer::new(BooleanBuffer::from_iter(valid)))
        }

        /// A list of structs with one entry for each of `entries`.
        fn list(&self, depth: u64, entries: &[Vec<u64>]) -> ArrayRef {
            let nulls = self.validity(10, depth, entries);
            let mut items = Vec::new();
            let lengths = entries.iter().enumerate().map(|(index, entry)| {
                let mut length = self.draw(0, depth, entry) % 3;
                if self.draw(20 + self.side, depth, entry) % 16 < self.noise {
                    length += 1;
                }
                if nulls.as_ref().unwrap().is_null(index) && !self.null_lists_keep_items {
                    length = 0;
                }
                items.extend((0..length).map(|item| [entry.as_slice(), &[item]].concat()));
                length as usize
            });
            let lengths = lengths.collect::<Vec<_>>();
            let leaf = Arc::new(Int32Array::from_iter_values(0..items.len() as i32)) as ArrayRef;
            let leaf_name = format!("leaf{}", self.side);
            let mut fields = vec![Field::new(leaf_name, DataType::Int32, !self.required)];
            let mut columns = vec![leaf];
            if self.nested && depth == 0 {
                let inner = self.list(1, &items);
                fields.push(Field::new("inner", inner.data_type().clone(), true));
                columns.push(inner);
            }
            let structs = StructArray::new(
                Fields::from(fields),
                columns,
                self.validity(30, depth, &items).filter(|_| !self.required),
            );
            self.list_of(Arc::new(structs), lengths, nulls)
        }

        fn list_of(
            &self,
            items: ArrayRef,
            lengths: Vec<usize>,
            nulls: Option<NullBuffer>,
        ) -> ArrayRef {
            let field = Arc::new(Field::new("item", items.data_type().clone(), true));
            if self.large {
                let offsets = OffsetBuffer::<i64>::from_lengths(lengths);
                Arc::new(LargeListArray::new(field, offsets, items, nulls))
            } else {
                let offsets = OffsetBuffer::<i32>::from_lengths(lengths);
                Arc::new(ListArray::new(field, offsets, items, nulls))
            }
        }

        /// A table with the list in a column, in a struct, in a fixed size list or
        /// in another list.
        fn table(&self, rows: u64, container: u64) -> StructArray {
            let entries = |per_row: u64| {
                (0..rows)
                    .flat_map(|row| (0..per_row).map(move |slot| vec![row, slot]))
                    .collect::<Vec<_>>()
            };
            let column = match container {
                0 => self.list(0, &entries(1)),
                3 => {
                    let outer = entries(1);
                    let nulls = self.validity(60, 0, &outer);
                    let mut inner = Vec::new();
                    let lengths = outer.iter().enumerate().map(|(index, entry)| {
                        let mut length = self.draw(1, 0, entry) % 3;
                        if nulls.as_ref().unwrap().is_null(index) && !self.null_lists_keep_items {
                            length = 0;
                        }
                        inner.extend((0..length).map(|slot| vec![entry[0], slot]));
                        length as usize
                    });
                    let lengths = lengths.collect::<Vec<_>>();
                    self.list_of(self.list(0, &inner), lengths, nulls)
                }
                _ => {
                    let per_row = if container == 1 { 1 } else { 2 };
                    let list = self.list(0, &entries(per_row));
                    let parent = StructArray::new(
                        Fields::from(vec![Field::new("s", list.data_type().clone(), true)]),
                        vec![list],
                        self.validity(40, 0, &entries(per_row)),
                    );
                    if container == 1 {
                        Arc::new(parent) as ArrayRef
                    } else {
                        Arc::new(FixedSizeListArray::new(
                            Arc::new(Field::new("item", parent.data_type().clone(), true)),
                            2,
                            Arc::new(parent),
                            self.validity(50, 0, &entries(1)),
                        ))
                    }
                }
            };
            StructArray::new(
                Fields::from(vec![Field::new("c", column.data_type().clone(), true)]),
                vec![column],
                None,
            )
        }
    }

    fn check_of(left: &StructArray, right: &StructArray, slice: usize) -> Option<ListMismatch> {
        let mut check = ListMergeCheck::default();
        for start in (0..left.len()).step_by(slice) {
            let length = slice.min(left.len() - start);
            check.observe(
                &RecordBatch::from(left.slice(start, length)),
                &RecordBatch::from(right.slice(start, length)),
                None,
            );
        }
        check.mismatch()
    }

    /// Two random tables with the same rows, in one of four containers.
    fn random_tables(seed: u64) -> (StructArray, StructArray) {
        let pick = |what: u64, of: u64| mix(&[seed, 99, what]) % of;
        let required = pick(10, 3) == 0;
        let side = |side: u64| Side {
            seed,
            side,
            nulls: if required {
                [0, 8][pick(side, 2) as usize]
            } else {
                [0, 0, 2, 8][pick(side, 4) as usize]
            },
            noise: [0, 0, 1][pick(2 + side, 3) as usize],
            null_lists_keep_items: pick(4, 2) == 0,
            nested: pick(5 + side, 3) > 0,
            large: pick(9, 2) == 0,
            required,
        };
        let (rows, container) = (1 + pick(7, 7), pick(8, 4));
        (
            side(0).table(rows, container),
            side(1).table(rows, container),
        )
    }

    /// The check is a second reading of the rule in `merge`, so hold it to what
    /// `merge` says about the whole table, however the rows are sliced.
    #[test]
    fn test_list_merge_check_agrees_with_merging_the_whole() {
        let (mut refused, mut unfilled) = (0, 0);
        for seed in 0..4000 {
            let (left, right) = random_tables(seed);

            let whole = merge(&left, &right);
            if let Err(error) = &whole {
                let error = error.to_string();
                let required = error.contains("Cannot merge non-nullable field 'leaf");
                assert!(
                    required || error.contains("different offsets"),
                    "seed {seed}: {error}"
                );
                refused += 1;
                unfilled += usize::from(required);
            }
            for slice in [left.len(), 1, 2, 3] {
                assert_eq!(
                    check_of(&left, &right, slice).is_some(),
                    whole.is_err(),
                    "seed {seed}, slices of {slice}"
                );
                for start in (0..left.len()).step_by(slice).filter(|_| whole.is_ok()) {
                    let length = slice.min(left.len() - start);
                    merge(&left.slice(start, length), &right.slice(start, length))
                        .unwrap_or_else(|error| panic!("seed {seed}, slices of {slice}: {error}"));
                }
            }
        }
        // Both answers have to be common, or the test says little.
        assert!((400..3600).contains(&refused), "{refused} refused");
        assert!(unfilled > 200, "{unfilled} refused for a required field");
    }

    /// Deleted rows marked in a batch count as they do when every row is
    /// observed on its own, wherever they sit in the batch.
    #[test]
    fn test_list_merge_check_takes_deleted_rows_anywhere_in_a_batch() {
        let mut refused = 0;
        for seed in 0..4000 {
            let (left, right) = random_tables(seed);
            let live = (0..left.len()).map(|row| mix(&[seed, 77, row as u64]) % 3 < 2);
            let live = NullBuffer::from(live.collect::<Vec<_>>());
            let deleted = NullBuffer::new_null(1);

            let mut row_by_row = ListMergeCheck::default();
            for row in 0..left.len() {
                row_by_row.observe(
                    &RecordBatch::from(left.slice(row, 1)),
                    &RecordBatch::from(right.slice(row, 1)),
                    live.is_null(row).then_some(&deleted),
                );
            }
            refused += usize::from(row_by_row.mismatch().is_some());
            for slice in [left.len(), 2] {
                let mut check = ListMergeCheck::default();
                for start in (0..left.len()).step_by(slice) {
                    let length = slice.min(left.len() - start);
                    check.observe(
                        &RecordBatch::from(left.slice(start, length)),
                        &RecordBatch::from(right.slice(start, length)),
                        Some(&live.slice(start, length)),
                    );
                }
                assert_eq!(
                    check.mismatch(),
                    row_by_row.mismatch(),
                    "seed {seed}, slices of {slice}"
                );
            }
        }
        // Both answers have to be common, or the test says little.
        assert!((100..3900).contains(&refused), "{refused} refused");
    }

    /// A list of structs with one int leaf, with the given lengths and validity.
    fn lists(lengths: [usize; 2], valid: [bool; 2], leaf: &str) -> ArrayRef {
        let items = Int32Array::from_iter_values(0..lengths.iter().sum::<usize>() as i32);
        let structs = StructArray::new(
            Fields::from(vec![Field::new(leaf, DataType::Int32, true)]),
            vec![Arc::new(items)],
            None,
        );
        Arc::new(ListArray::new(
            Arc::new(Field::new("item", structs.data_type().clone(), true)),
            OffsetBuffer::<i32>::from_lengths(lengths),
            Arc::new(structs),
            Some(NullBuffer::from(valid.to_vec())),
        ))
    }

    /// A table with `column` as its only column, `c`.
    fn table_of(column: ArrayRef) -> RecordBatch {
        let field = Field::new("c", column.data_type().clone(), true);
        RecordBatch::from(StructArray::new(
            Fields::from(vec![field]),
            vec![column],
            None,
        ))
    }

    #[test]
    fn test_list_merge_check_counts_deleted_rows_for_validity_only() {
        // The left side is null wherever it is merged, so it takes the right
        // side's lengths.
        let mut check = ListMergeCheck::default();
        check.observe(
            &table_of(lists([0, 0], [false, false], "a")),
            &table_of(lists([1, 2], [true, true], "b")),
            None,
        );
        assert_eq!(check.mismatch(), None);
        // A deleted row with other lengths does not fail the merge, but its
        // valid left list ends the stand-in.
        check.observe(
            &table_of(lists([3, 0], [true, false], "a")),
            &table_of(lists([0, 0], [false, false], "b")),
            Some(&NullBuffer::new_null(2)),
        );
        assert_eq!(
            check.mismatch(),
            Some(ListMismatch {
                path: "c".to_string(),
                left_len: 0,
                right_len: 1,
            })
        );
    }

    /// One list of one item, or a null list, with `child` in the items.
    fn one_list(child: Field, valid: bool) -> RecordBatch {
        let length = usize::from(valid);
        let values = arrow_array::new_null_array(child.data_type(), length);
        let values = match child.data_type() {
            DataType::Int32 => Arc::new(Int32Array::from(vec![1; length])) as ArrayRef,
            _ => values,
        };
        let items = StructArray::new(Fields::from(vec![child]), vec![values], None);
        let item = Arc::new(Field::new("item", items.data_type().clone(), true));
        table_of(Arc::new(ListArray::new(
            item,
            OffsetBuffer::<i32>::from_lengths([length]),
            Arc::new(items),
            Some(NullBuffer::from(vec![valid])),
        )))
    }

    #[test]
    fn test_list_merge_check_knows_left_fields_that_are_not_in_the_batch() {
        let int = |name: &str, nullable| Field::new(name, DataType::Int32, nullable);
        let left_table = |fields: Vec<Field>| {
            let item = Field::new("item", DataType::Struct(Fields::from(fields)), true);
            let list = DataType::List(Arc::new(item));
            Fields::from(vec![Field::new("c", list, true)])
        };
        let mismatch = |left_fields: Vec<Field>, right: &RecordBatch| {
            let mut check = ListMergeCheck::with_left_fields(left_table(left_fields));
            check.observe(&one_list(int("a", true), false), right, None);
            check
                .mismatch()
                .map(|lists| (lists.left_len, lists.right_len))
        };
        let in_struct = |child| Field::new("s", DataType::Struct(Fields::from(vec![child])), true);

        let right = one_list(int("b", true), true);
        assert_eq!(mismatch(vec![int("a", true), int("d", true)], &right), None);
        // `d` is not in the left batch, and has no value beside the right item.
        let with_required = vec![int("a", true), int("d", false)];
        assert_eq!(mismatch(with_required.clone(), &right), Some((0, 1)));
        let no_items = one_list(int("b", true), false);
        assert_eq!(mismatch(with_required, &no_items), None);
        // A struct that only the left side has, or that is null on the right, is null.
        let in_left_struct = vec![int("a", true), in_struct(int("d", false))];
        assert_eq!(mismatch(in_left_struct.clone(), &right), None);
        let null_struct = one_list(in_struct(int("b", true)), true);
        assert_eq!(mismatch(in_left_struct, &null_struct), None);
    }

    #[test]
    fn test_list_merge_check_hides_a_deleted_row_below_a_struct_one_side_lacks() {
        let in_struct = |list: ArrayRef, valid: [bool; 2]| {
            let fields = Fields::from(vec![Field::new("s", list.data_type().clone(), true)]);
            let nulls = Some(NullBuffer::from(valid.to_vec()));
            table_of(Arc::new(StructArray::new(fields, vec![list], nulls)))
        };
        // The left lists are null wherever they are merged.
        let mut check = ListMergeCheck::default();
        check.observe(
            &in_struct(lists([0, 0], [false, false], "a"), [true, true]),
            &in_struct(lists([1, 2], [true, true], "b"), [true, true]),
            None,
        );
        assert_eq!(check.mismatch(), None);
        // In a deleted row the reader nulls a struct that the right side lacks,
        // and the left list in it, so the left side still stands in.
        check.observe(
            &in_struct(lists([3, 0], [true, false], "a"), [true, true]),
            &in_struct(lists([0, 0], [false, false], "b"), [false, true]),
            Some(&NullBuffer::new_null(2)),
        );
        assert_eq!(check.mismatch(), None);
    }

    #[test]
    fn test_list_merge_check_skips_a_deleted_row_below_a_fixed_size_list() {
        let in_fixed_size_list = |list: ArrayRef| {
            let item = Arc::new(Field::new("item", list.data_type().clone(), true));
            table_of(Arc::new(FixedSizeListArray::new(item, 1, list, None)))
        };
        let left = in_fixed_size_list(lists([3, 1], [true, true], "a"));
        let right = in_fixed_size_list(lists([0, 1], [true, true], "b"));
        // The lists differ in the first row only, which is deleted.
        let mut check = ListMergeCheck::default();
        check.observe(&left, &right, Some(&NullBuffer::from(vec![false, true])));
        assert_eq!(check.mismatch(), None);
        // As a live row it fails the merge.
        let mut check = ListMergeCheck::default();
        check.observe(&left, &right, None);
        assert!(check.mismatch().is_some());
    }
}
