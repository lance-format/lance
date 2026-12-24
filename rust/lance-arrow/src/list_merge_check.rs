// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Checking that the lists of two tables merge, one batch at a time.
//!
//! This module is internal to Lance. It is public only because the fragment
//! updater, which lives in another crate, uses it, and it may change without
//! notice.

use std::collections::BTreeMap;

use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, GenericListArray, OffsetSizeTrait, RecordBatch,
    StructArray, cast::AsArray,
};
use arrow_buffer::NullBuffer;
use arrow_schema::DataType;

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

/// How the rows of a pair of batches reach the merge.
#[derive(Clone, Copy, PartialEq)]
enum Rows {
    /// The rows are merged as they are.
    Merged,
    /// The reader empties the lists of these rows where the sides differ, so
    /// only their validity counts.
    Emptied,
}

/// What the batches seen so far say about one list that both sides hold.
#[derive(Default)]
struct ListLevel {
    /// The lengths of the first two lists that differ.
    mismatch: Option<(usize, usize)>,
    /// Whether a list is valid on the left, or on the right, in any row.
    left_valid: bool,
    right_valid: bool,
}

impl ListLevel {
    /// A side that is null in every row stands in for values it does not have
    /// and takes the lengths of the other side.
    fn has_placeholder(&self) -> bool {
        !(self.left_valid && self.right_valid)
    }
}

/// Tells whether [`RecordBatchExt::merge`](crate::RecordBatchExt::merge) can
/// merge two tables whose lists hold different struct fields, with each table
/// taken as one batch, while seeing them only a batch at a time.
///
/// The merge needs the same list lengths on both sides, unless one side is null
/// in every row of the batch, in which case that side takes the lengths of the
/// other. So a slice can merge when the whole does not: a slice where one side
/// happens to be all null passes. A slice of two tables that merge as a whole
/// always merges. The answer for the whole is therefore the one that holds for
/// every way of slicing the rows.
///
/// Two lists are compared even when both sides have the same Arrow type, a
/// case in which the merge keeps the left column without a look at the right.
/// A side that was read through a projection can have the type of the other and
/// still come from another file.
///
/// Pass every pair of batches to [`Self::observe`], then read
/// [`Self::mismatch`]. Memory use does not grow with the number of rows.
///
/// Internal to Lance, see the [module documentation](self).
#[derive(Default)]
pub struct ListMergeCheck {
    levels: BTreeMap<Vec<String>, ListLevel>,
}

impl ListMergeCheck {
    /// Take in the same rows of the left and the right table.
    pub fn observe(&mut self, left: &RecordBatch, right: &RecordBatch) {
        self.walk_struct(
            &mut Vec::new(),
            &StructArray::from(left.clone()),
            &StructArray::from(right.clone()),
            Rows::Merged,
        );
    }

    /// Take in rows whose lists never reach the merge with different lengths.
    ///
    /// A fragment reader empties the lists of a deleted row where its files
    /// disagree, and nulls a struct or a fixed size list that only some of them
    /// have. Such a row cannot fail the merge, but a valid list in it still
    /// keeps its side from standing in as all null.
    pub fn observe_emptied(&mut self, left: &RecordBatch, right: &RecordBatch) {
        self.walk_struct(
            &mut Vec::new(),
            &StructArray::from(left.clone()),
            &StructArray::from(right.clone()),
            Rows::Emptied,
        );
    }

    /// The first pair of lists that fails the merge of everything observed.
    pub fn mismatch(&self) -> Option<ListMismatch> {
        self.levels.iter().find_map(|(path, level)| {
            let (left_len, right_len) = level.mismatch?;
            // Below a placeholder the merge has only one side to read.
            let reached = self
                .levels
                .iter()
                .filter(|(above, _)| path.starts_with(above))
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
        rows: Rows,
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
                rows,
            );
            path.pop();
        }
    }

    /// Visit a field that both sides have, each with the validity of its parent.
    fn walk_field(
        &mut self,
        path: &mut Vec<String>,
        (left, left_parent): (&ArrayRef, Option<&NullBuffer>),
        (right, right_parent): (&ArrayRef, Option<&NullBuffer>),
        nullable: bool,
        rows: Rows,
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
        if rows == Rows::Emptied && nullable && !is_list {
            let either = NullBuffer::union(left.nulls(), right.nulls());
            left = adjust_child_validity(&left, either.as_ref());
            right = adjust_child_validity(&right, either.as_ref());
        }
        match left.data_type() {
            DataType::Struct(_) => {
                self.walk_struct(path, left.as_struct(), right.as_struct(), rows)
            }
            DataType::List(_) => self.walk_list::<i32>(path, left.as_list(), right.as_list(), rows),
            DataType::LargeList(_) => {
                self.walk_list::<i64>(path, left.as_list(), right.as_list(), rows)
            }
            DataType::FixedSizeList(_, _) => self.walk_fixed_size_list(
                path,
                left.as_fixed_size_list(),
                right.as_fixed_size_list(),
                rows,
            ),
            _ => unreachable!(),
        }
    }

    fn walk_list<T: OffsetSizeTrait>(
        &mut self,
        path: &mut Vec<String>,
        left: &GenericListArray<T>,
        right: &GenericListArray<T>,
        rows: Rows,
    ) {
        let level = self.levels.entry(path.clone()).or_default();
        level.left_valid |= left.null_count() < left.len();
        level.right_valid |= right.null_count() < right.len();
        if rows == Rows::Emptied {
            return;
        }
        let (left, right) = (trim_list(left), trim_list(right));
        if left.offsets().inner() != right.offsets().inner() {
            // Whatever the lists hold below is not merged: either this list is
            // refused, or one side of it is a placeholder.
            level.mismatch.get_or_insert_with(|| {
                let mut lengths = left.offsets().lengths().zip(right.offsets().lengths());
                lengths
                    .find(|(left, right)| left != right)
                    .unwrap_or((left.values().len(), right.values().len()))
            });
            return;
        }
        let (DataType::List(left_item) | DataType::LargeList(left_item)) = left.data_type() else {
            unreachable!()
        };
        let (DataType::List(right_item) | DataType::LargeList(right_item)) = right.data_type()
        else {
            unreachable!()
        };
        self.walk_items(
            path,
            left_item.name(),
            &hide_items_revealed_by(&left, right.nulls()),
            &hide_items_revealed_by(&right, left.nulls()),
            left_item.is_nullable() && right_item.is_nullable(),
            Rows::Merged,
        );
    }

    /// A null row of a fixed size list keeps its item slots, so the two sides
    /// always line up and neither can be a placeholder.
    fn walk_fixed_size_list(
        &mut self,
        path: &mut Vec<String>,
        left: &FixedSizeListArray,
        right: &FixedSizeListArray,
        rows: Rows,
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
        self.walk_items(
            path,
            left_item.name(),
            &hidden_items(left),
            &hidden_items(right),
            left_item.is_nullable() && right_item.is_nullable(),
            rows,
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
        rows: Rows,
    ) {
        let nested = !matches!(left.data_type(), DataType::Struct(_));
        if nested {
            path.push(item_name.to_string());
        }
        self.walk_field(path, (left, None), (right, None), nullable, rows);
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
            let mut fields = vec![Field::new(leaf_name, DataType::Int32, true)];
            let mut columns = vec![leaf];
            if self.nested && depth == 0 {
                let inner = self.list(1, &items);
                fields.push(Field::new("inner", inner.data_type().clone(), true));
                columns.push(inner);
            }
            let structs = StructArray::new(
                Fields::from(fields),
                columns,
                self.validity(30, depth, &items),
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
            );
        }
        check.mismatch()
    }

    /// The check is a second reading of the rule in `merge`, so hold it to what
    /// `merge` says about the whole table, however the rows are sliced.
    #[test]
    fn test_list_merge_check_agrees_with_merging_the_whole() {
        let mut refused = 0;
        for seed in 0..4000 {
            let pick = |what: u64, of: u64| mix(&[seed, 99, what]) % of;
            let side = |side: u64| Side {
                seed,
                side,
                nulls: [0, 0, 2, 8][pick(side, 4) as usize],
                noise: [0, 0, 1][pick(2 + side, 3) as usize],
                null_lists_keep_items: pick(4, 2) == 0,
                nested: pick(5 + side, 3) > 0,
                large: pick(9, 2) == 0,
            };
            let (rows, container) = (1 + pick(7, 7), pick(8, 4));
            let left = side(0).table(rows, container);
            let right = side(1).table(rows, container);

            let whole = merge(&left, &right);
            if let Err(error) = &whole {
                let error = error.to_string();
                assert!(error.contains("different offsets"), "seed {seed}: {error}");
                refused += 1;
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
    }

    #[test]
    fn test_list_merge_check_counts_emptied_rows_for_validity_only() {
        let list = |lengths: [usize; 2], valid: [bool; 2], leaf: &str| {
            let items = Int32Array::from_iter_values(0..lengths.iter().sum::<usize>() as i32);
            let structs = StructArray::new(
                Fields::from(vec![Field::new(leaf, DataType::Int32, true)]),
                vec![Arc::new(items)],
                None,
            );
            let list = ListArray::new(
                Arc::new(Field::new("item", structs.data_type().clone(), true)),
                OffsetBuffer::<i32>::from_lengths(lengths),
                Arc::new(structs),
                Some(NullBuffer::from(valid.to_vec())),
            );
            let field = Field::new("c", list.data_type().clone(), true);
            RecordBatch::from(StructArray::new(
                Fields::from(vec![field]),
                vec![Arc::new(list)],
                None,
            ))
        };
        // The left side is null wherever it is merged, so it takes the right
        // side's lengths.
        let mut check = ListMergeCheck::default();
        check.observe(
            &list([0, 0], [false, false], "a"),
            &list([1, 2], [true, true], "b"),
        );
        assert_eq!(check.mismatch(), None);
        // A deleted row with other lengths does not fail the merge, but its
        // valid left list ends the stand-in.
        check.observe_emptied(
            &list([3, 0], [true, false], "a"),
            &list([0, 0], [false, false], "b"),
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
}
