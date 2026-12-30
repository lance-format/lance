// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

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
    /// How many of eight lists and parents are null.
    nulls: u64,
    /// How many of eight items are null.
    item_nulls: u64,
    /// How many of sixteen lists get another length than the other side's.
    noise: u64,
    /// Whether a null list, or a list in a null struct, keeps its items, as only
    /// an array built in memory can.
    null_lists_keep_items: bool,
    /// Whether the items hold a second list of structs.
    nested: bool,
    /// Whether the lists are large lists.
    large: bool,
    /// Whether the leaves are required.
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

    /// Entries of which `nulls` of eight are null.
    fn validity(
        &self,
        nulls: u64,
        what: u64,
        depth: u64,
        entries: &[Vec<u64>],
    ) -> Option<NullBuffer> {
        let valid = entries
            .iter()
            .map(|entry| self.draw(what + self.side, depth, entry) % 8 >= nulls);
        Some(NullBuffer::new(BooleanBuffer::from_iter(valid)))
    }

    /// A leaf that only this side has.
    fn leaf(&self, rows: usize) -> (Field, ArrayRef) {
        let name = format!("leaf{}", self.side);
        let values = Int32Array::from_iter_values(0..rows as i32);
        (
            Field::new(name, DataType::Int32, !self.required),
            Arc::new(values),
        )
    }

    /// A list of structs with one entry for each of `entries`, in a struct that is
    /// null where `holder` is.
    fn list(&self, depth: u64, entries: &[Vec<u64>], holder: Option<&NullBuffer>) -> ArrayRef {
        let nulls = self.validity(self.nulls, 10, depth, entries);
        let mut items = Vec::new();
        let lengths = entries.iter().enumerate().map(|(index, entry)| {
            let mut length = self.draw(0, depth, entry) % 3;
            if self.draw(20 + self.side, depth, entry) % 16 < self.noise {
                length += 1;
            }
            let hidden = nulls.as_ref().unwrap().is_null(index)
                || holder.is_some_and(|holder| holder.is_null(index));
            if hidden && !self.null_lists_keep_items {
                length = 0;
            }
            items.extend((0..length).map(|item| [entry.as_slice(), &[item]].concat()));
            length as usize
        });
        let lengths = lengths.collect::<Vec<_>>();
        let (field, leaf) = self.leaf(items.len());
        let (mut fields, mut columns) = (vec![field], vec![leaf]);
        let item_nulls = self.validity(self.item_nulls, 30, depth, &items);
        if self.nested && depth == 0 {
            let inner = self.list(1, &items, item_nulls.as_ref());
            fields.push(Field::new("inner", inner.data_type().clone(), true));
            columns.push(inner);
        }
        let structs = StructArray::new(Fields::from(fields), columns, item_nulls);
        self.list_of(Arc::new(structs), lengths, nulls)
    }

    fn list_of(&self, items: ArrayRef, lengths: Vec<usize>, nulls: Option<NullBuffer>) -> ArrayRef {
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
            0 => self.list(0, &entries(1), None),
            3 => {
                let outer = entries(1);
                let nulls = self.validity(self.nulls, 60, 0, &outer);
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
                self.list_of(self.list(0, &inner, None), lengths, nulls)
            }
            _ => {
                let per_row = if container == 1 { 1 } else { 2 };
                let nulls = self.validity(self.nulls, 40, 0, &entries(per_row));
                let row_nulls = self.validity(self.nulls, 50, 0, &entries(1));
                let item_nulls = row_nulls.as_ref().filter(|_| container != 1);
                let item_nulls = item_nulls.map(|nulls| nulls.expand(per_row as usize));
                let holder = NullBuffer::union(nulls.as_ref(), item_nulls.as_ref());
                let list = self.list(0, &entries(per_row), holder.as_ref());
                let (field, leaf) = self.leaf(list.len());
                let list_field = Field::new("s", list.data_type().clone(), true);
                let parent = StructArray::new(
                    Fields::from(vec![field, list_field]),
                    vec![leaf, list],
                    nulls,
                );
                if container == 1 {
                    Arc::new(parent) as ArrayRef
                } else {
                    Arc::new(FixedSizeListArray::new(
                        Arc::new(Field::new("item", parent.data_type().clone(), true)),
                        2,
                        Arc::new(parent),
                        row_nulls,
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

/// What a check says: lists that differ, or else a field without a value.
type Answer = (Option<ListMismatch>, Option<MissingValue>);

fn answer(check: &ListMergeCheck) -> Answer {
    match check.mismatch() {
        Some(lists) => (Some(lists), None),
        None => (None, check.missing_value().cloned()),
    }
}

fn check_of(left: &StructArray, right: &StructArray, slice: usize) -> Answer {
    let mut check = ListMergeCheck::default();
    for start in (0..left.len()).step_by(slice) {
        let length = slice.min(left.len() - start);
        check.observe(
            &RecordBatch::from(left.slice(start, length)),
            &RecordBatch::from(right.slice(start, length)),
            None,
        );
    }
    answer(&check)
}

/// Two random tables with the same rows, in one of four containers.
fn random_tables(seed: u64) -> (StructArray, StructArray) {
    let pick = |what: u64, of: u64| mix(&[seed, 99, what]) % of;
    let required = pick(10, 3) == 0;
    let null_lists_keep_items = pick(4, 2) == 0;
    // Items kept under a null list, which no file has, count for the merge if every
    // list of the batch is null. With required leaves the answer then depends on
    // the batches, unless a side has only null lists or none.
    let all_or_none = required && null_lists_keep_items;
    let side = |side: u64| Side {
        seed,
        side,
        nulls: if all_or_none {
            [0, 8][pick(side, 2) as usize]
        } else {
            [0, 0, 2, 8][pick(side, 4) as usize]
        },
        item_nulls: if all_or_none {
            0
        } else {
            [0, 1, 2, 8][pick(11 + side, 4) as usize]
        },
        noise: [0, 0, 1][pick(2 + side, 3) as usize],
        null_lists_keep_items,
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
    let (mut refused, mut unfilled, mut missing) = (0, 0, 0);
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
        let first = check_of(&left, &right, 1);
        missing += usize::from(first.1.is_some());
        for slice in [left.len(), 1, 2, 3] {
            let answer = check_of(&left, &right, slice);
            assert_eq!(
                answer != (None, None),
                whole.is_err(),
                "seed {seed}, slices of {slice}"
            );
            assert_eq!(answer.1, first.1, "seed {seed}, slices of {slice}");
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
    assert!(missing > 50, "{missing} refused for a null struct");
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
        refused += usize::from(answer(&row_by_row) != (None, None));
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
                answer(&check),
                answer(&row_by_row),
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
        let right_fields = right.schema().fields().clone();
        let mut check = ListMergeCheck::with_fields(left_table(left_fields), right_fields);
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

/// A struct with one int leaf and the given validity.
fn structs(leaf: Field, valid: &[bool]) -> ArrayRef {
    let values = Int32Array::from_iter_values(0..valid.len() as i32);
    Arc::new(StructArray::new(
        Fields::from(vec![leaf]),
        vec![Arc::new(values)],
        Some(NullBuffer::from(valid.to_vec())),
    ))
}

#[test]
fn test_list_merge_check_names_the_first_row_without_a_value() {
    let int = |name: &str, nullable| Field::new(name, DataType::Int32, nullable);
    let missing = |path: &[&str], row, on_left| {
        let path = path.iter().map(|name| name.to_string()).collect();
        Some(MissingValue { path, row, on_left })
    };
    // Two rows that merge, then a batch with the deleted row 2 and the rows 3 to 5.
    let rows = [
        table_of(structs(int("a", true), &[true, false])),
        table_of(structs(int("a", true), &[false, false, false, true])),
    ];
    let others = [
        table_of(structs(int("b", true), &[true, false])),
        table_of(structs(int("b", true), &[true, false, true, true])),
    ];
    let live = NullBuffer::from(vec![false, true, true, true]);
    // `sibling` is a left field that is not in the batches.
    let observe = |sibling: Field, live: &NullBuffer| {
        let c = DataType::Struct(Fields::from(vec![int("a", true), sibling]));
        let fields = Fields::from(vec![Field::new("c", c, true)]);
        let right_fields = others[0].schema().fields().clone();
        let mut check = ListMergeCheck::with_fields(fields, right_fields);
        check.observe(&rows[0], &others[0], None);
        check.observe(&rows[1], &others[1], Some(live));
        assert_eq!(check.mismatch(), None);
        check.missing_value().cloned()
    };
    let list = DataType::new_list(DataType::Int32, true);
    assert_eq!(observe(int("d", true), &live), None);
    assert_eq!(
        observe(int("d", false), &live),
        missing(&["c", "d"], 4, true)
    );
    let required_list = Field::new("d", list, false);
    assert_eq!(observe(required_list, &live), missing(&["c", "d"], 4, true));
    // Only the deleted rows lack a value.
    let live = NullBuffer::from(vec![false, true, false, true]);
    assert_eq!(observe(int("d", false), &live), None);

    // The field is on the right, in the third item of the third list.
    let items = |leaf: Field, valid: &[bool]| {
        let items = structs(leaf, valid);
        let item = Arc::new(Field::new("item", items.data_type().clone(), true));
        let offsets = OffsetBuffer::<i32>::from_lengths([2, 1, 3]);
        table_of(Arc::new(ListArray::new(item, offsets, items, None)))
    };
    let mut check = ListMergeCheck::default();
    check.observe(
        &items(int("a", true), &[true; 6]),
        &items(int("b", false), &[true, true, false, true, true, false]),
        Some(&NullBuffer::from(vec![true, false, true])),
    );
    assert_eq!(check.mismatch(), None);
    assert_eq!(
        check.missing_value().cloned(),
        missing(&["c", "b"], 2, false)
    );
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
