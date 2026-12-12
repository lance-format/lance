// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Checks takes by stable row ID against a brute-force model of the table.
//!
//! Everything goes through `Table::take_with_options`, so these tests hold for any resolver
//! behind it.

use std::ops::Range;

use arrow_array::{ArrayRef, UInt64Array};
use lance_core::{FieldId, Result};
use lance_table::format::ROW_ID_FIELD_ID;

use super::*;

/// One fragment: the stable row ID of each physical row, and the deleted offsets.
struct FragmentRows {
    row_ids: RowIdSequence,
    deleted: Vec<u32>,
    /// Store the IDs in a data file column instead of the manifest.
    spilled: bool,
}

impl FragmentRows {
    fn new(row_ids: impl Into<RowIdSequence>) -> Self {
        Self {
            row_ids: row_ids.into(),
            deleted: Vec::new(),
            spilled: false,
        }
    }

    fn deleting(mut self, deleted: impl IntoIterator<Item = u32>) -> Self {
        self.deleted = deleted.into_iter().collect();
        self
    }

    fn spilled(mut self) -> Self {
        self.spilled = true;
        self
    }

    /// Where a take must find `row_id`, reading the sequence one row at a time.
    fn live_offset(&self, row_id: u64) -> Option<u32> {
        self.row_ids
            .iter()
            .enumerate()
            .map(|(offset, id)| (offset as u32, id))
            .find(|(offset, id)| *id == row_id && !self.deleted.contains(offset))
            .map(|(offset, _)| offset)
    }
}

/// `count` IDs of `range` in an order that no range or sorted encoding can represent.
fn shuffled(range: Range<u64>) -> RowIdSequence {
    let len = range.end - range.start;
    let step = (len / 2 + 1..).find(|step| gcd(*step, len) == 1).unwrap();
    let ids = (0..len)
        .map(|i| range.start + i * step % len)
        .collect::<Vec<_>>();
    RowIdSequence::from(ids.as_slice())
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

struct RowIdTable {
    _dir: TempDir,
    table: Table,
    fragments: Vec<FragmentRows>,
    next_row_id: u64,
}

impl RowIdTable {
    /// Write a table whose `i` column holds `fragment * 100_000 + offset`.
    async fn write(fragments: Vec<FragmentRows>, next_row_id: u64) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let base = Path::from_absolute_path(dir.path()).unwrap();
        let store = Storage::local();
        let version = ConcreteFileVersion::V2_1;
        let mut described = Vec::with_capacity(fragments.len());
        for (slot, rows) in fragments.iter().enumerate() {
            let len = rows.row_ids.len() as i32;
            let values = (0..len)
                .map(|offset| slot as i32 * 100_000 + offset)
                .collect::<Vec<_>>();
            let mut batch = record_batch!(("i", Int32, values)).unwrap();
            if rows.spilled {
                let ids = Arc::new(UInt64Array::from_iter_values(rows.row_ids.iter())) as ArrayRef;
                batch =
                    RecordBatch::try_from_iter([("i", batch["i"].clone()), ("ids", ids)]).unwrap();
            }
            let mut file =
                write_file(&store, &base, &format!("{slot}.lance"), &batch, version).await;
            let row_id_meta = if rows.spilled {
                file.fields = vec![FieldId::from(0), ROW_ID_FIELD_ID].into();
                RowIdMeta::Column
            } else {
                RowIdMeta::Inline(write_row_ids(&rows.row_ids).into())
            };
            let deletion_file = write_deletion_file(
                &base,
                slot as u64,
                1,
                &DeletionVector::from_iter(rows.deleted.iter().copied()),
                &store,
                0,
            )
            .await
            .unwrap();
            described.push(Fragment {
                files: vec![file],
                physical_rows: Some(len as usize),
                row_id_meta: Some(row_id_meta),
                deletion_file,
                ..Fragment::new(slot as u64)
            });
        }
        let schema_batch = record_batch!(("i", Int32, [0])).unwrap();
        let mut manifest = Manifest::new(
            Schema::try_from(schema_batch.schema_ref().as_ref()).unwrap(),
            Arc::new(described),
            DataStorageFormat::new(version),
            Default::default(),
        );
        manifest.next_row_id = next_row_id;
        publish_manifest(&store, &base, &mut manifest).await;
        let table = Table::open(dir.path().to_str().unwrap()).await.unwrap();
        Self {
            _dir: dir,
            table,
            fragments,
            next_row_id,
        }
    }

    fn live_address(&self, row_id: u64) -> Option<(u32, u32)> {
        let mut live = self
            .fragments
            .iter()
            .enumerate()
            .filter_map(|(slot, rows)| {
                rows.live_offset(row_id).map(|offset| (slot as u32, offset))
            });
        let address = live.next();
        assert_eq!(live.next(), None, "the fixture has two live rows {row_id}");
        address
    }

    /// Take `row_ids` and compare the rows, their order and their addresses to the model.
    async fn check(&self, table: &Table, row_ids: &[u64], context: &str) {
        let expected = row_ids
            .iter()
            .filter_map(|id| self.live_address(*id))
            .collect::<Vec<_>>();
        let batch = take_ids(table, row_ids, TakeOptions::default())
            .await
            .unwrap();
        let addresses = expected
            .iter()
            .map(|&(slot, offset)| u64::from(RowAddress::new_from_parts(slot, offset)))
            .collect::<Vec<_>>();
        assert_eq!(
            batch[ROW_ADDR].as_primitive::<UInt64Type>().values(),
            &addresses,
            "{context}: addresses of {} IDs",
            row_ids.len()
        );
        let rows = expected
            .iter()
            .map(|&(slot, offset)| slot as i32 * 100_000 + offset as i32)
            .collect::<Vec<_>>();
        assert_eq!(values(&batch), rows, "{context}: {} IDs", row_ids.len());
    }
}

async fn take_ids(table: &Table, row_ids: &[u64], options: TakeOptions) -> Result<RecordBatch> {
    let projection = TakeProjection::try_new(Arc::new(table.clone()), table.schema()).unwrap();
    table
        .take_with_options(
            TakeSelection::RowIds(row_ids),
            &projection,
            TakeOptions {
                with_row_address: true,
                ..options
            },
        )
        .await
}

fn contiguous() -> Vec<FragmentRows> {
    vec![
        FragmentRows::new(0..10),
        FragmentRows::new(10..20).deleting([0, 9]),
        FragmentRows::new(20..30),
    ]
}

/// One fragment per encoding, in ranges that do not overlap: a range with a hole list, a range
/// with a bitmap, a sorted array and an unsorted array.
///
/// The IDs stay small enough for the takes below to ask for every one, missing ones included.
fn every_encoding() -> Vec<FragmentRows> {
    // More than one hole in so few IDs would be stored as a bitmap.
    let hole = (0..40).filter(|id| *id != 13).collect::<Vec<_>>();
    let half = (40..80).filter(|id| id % 2 == 0).collect::<Vec<_>>();
    let sparse = [80, 90, 91, 200, 400];
    vec![
        FragmentRows::new(hole.as_slice()).deleting([3]),
        FragmentRows::new(half.as_slice()),
        FragmentRows::new(sparse.as_slice()).deleting([1]),
        FragmentRows::new(shuffled(401..440)).deleting([0, 38]),
    ]
}

/// Updated rows keep their ID, so the ID is in the old fragment, deleted, and in the new one.
fn moved_rows() -> Vec<FragmentRows> {
    vec![
        FragmentRows::new(0..10).deleting([2, 5]),
        FragmentRows::new(10..20).deleting([0]),
        FragmentRows::new([5, 10, 2].as_slice()).deleting([1]),
        FragmentRows::new([10].as_slice()),
    ]
}

/// Moved rows again, but every fragment holds one contiguous range.
fn moved_ranges() -> Vec<FragmentRows> {
    vec![
        FragmentRows::new(0..10).deleting([2, 5, 9]),
        FragmentRows::new(100..110).deleting([0, 9]),
        FragmentRows::new(5..6),
        FragmentRows::new(9..12).deleting([2]),
    ]
}

/// Every fragment's ID range covers the whole table, as after a clustering rewrite.
fn interleaved(fragments: u64, rows: u64, spilled: bool) -> Vec<FragmentRows> {
    let len = fragments * rows;
    let ids = shuffled(0..len).iter().collect::<Vec<_>>();
    ids.chunks(rows as usize)
        .enumerate()
        .map(|(slot, ids)| {
            let rows = FragmentRows::new(ids).deleting((slot % 3 == 0).then_some(1));
            if spilled { rows.spilled() } else { rows }
        })
        .collect()
}

fn inline_beside_spilled() -> Vec<FragmentRows> {
    vec![
        FragmentRows::new(shuffled(0..50))
            .deleting([0, 7])
            .spilled(),
        FragmentRows::new(50..100).deleting([49]),
        FragmentRows::new(shuffled(100..150)),
        FragmentRows::new(150..200).spilled(),
    ]
}

#[rstest]
#[case::contiguous(contiguous())]
#[case::every_encoding(every_encoding())]
#[case::moved_rows(moved_rows())]
#[case::moved_ranges(moved_ranges())]
#[case::interleaved_inline(interleaved(4, 40, false))]
#[case::interleaved_spilled(interleaved(4, 40, true))]
#[case::many_interleaved_spilled(interleaved(70, 8, true))]
#[case::inline_beside_spilled(inline_beside_spilled())]
#[case::large_inline(vec![
    FragmentRows::new(shuffled(0..12_000)).deleting([17]),
    FragmentRows::new(12_000..12_010),
])]
#[tokio::test]
async fn takes_by_row_id_match_the_model(#[case] fragments: Vec<FragmentRows>) {
    let max_id = fragments
        .iter()
        .flat_map(|rows| rows.row_ids.iter())
        .max()
        .unwrap();
    // A gap below next_row_id: allocated IDs that no fragment holds.
    let fixture = RowIdTable::write(fragments, max_id + 5).await;

    let stride = (max_id / 600 + 1) as usize;
    let sample = (0..max_id + 5).step_by(stride).collect::<Vec<_>>();
    let mut backwards = sample.iter().rev().copied().collect::<Vec<_>>();
    backwards.push(u64::MAX);
    let scattered = shuffled(0..sample.len() as u64)
        .iter()
        .map(|index| sample[index as usize])
        .collect::<Vec<_>>();
    let few = [scattered[1], max_id, scattered[1], scattered[2], u64::MAX];
    let absent = [max_id + 1, fixture.next_row_id, fixture.next_row_id + 1];
    let batches: [(&str, &[u64]); 6] = [
        ("few", &few),
        ("sorted", &sample),
        ("backwards", &backwards),
        ("scattered", &scattered),
        ("absent", &absent),
        ("empty", &[]),
    ];

    // Before any batch: a batch may cache an index that also answers single IDs.
    let singles = scattered.iter().step_by(scattered.len() / 50 + 1);
    for row_id in singles.clone().chain(&absent) {
        fixture.check(&fixture.table, &[*row_id], "one ID").await;
    }

    // Each batch is answered cold, then again from a table that has answered the others.
    let warm = fixture.table.clone();
    for (name, row_ids) in batches {
        let cold = Table::open(fixture.table.uri()).await.unwrap();
        fixture.check(&cold, row_ids, &format!("cold {name}")).await;
        fixture
            .check(&cold, row_ids, &format!("repeated {name}"))
            .await;
        fixture.check(&warm, row_ids, &format!("warm {name}")).await;
    }
    for row_id in singles {
        fixture.check(&warm, &[*row_id], "warm one ID").await;
    }
}

#[rstest]
#[case::contiguous(contiguous())]
#[case::moved_rows(moved_rows())]
#[case::inline_beside_spilled(inline_beside_spilled())]
#[tokio::test]
async fn strict_takes_fail_only_when_a_row_is_missing(#[case] fragments: Vec<FragmentRows>) {
    let max_id = fragments
        .iter()
        .flat_map(|rows| rows.row_ids.iter())
        .max()
        .unwrap();
    let fixture = RowIdTable::write(fragments, max_id + 1).await;
    let strict = TakeOptions {
        missing_row_policy: MissingRowPolicy::Error,
        ..Default::default()
    };
    let (live, missing): (Vec<_>, Vec<_>) =
        (0..=max_id + 1).partition(|id| fixture.live_address(*id).is_some());
    let batch = take_ids(&fixture.table, &live, strict).await.unwrap();
    assert_eq!(batch.num_rows(), live.len());
    for row_id in missing {
        for request in [vec![row_id], vec![live[0], row_id, live[1]]] {
            let error = take_ids(&fixture.table, &request, strict)
                .await
                .unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
            assert!(error.to_string().contains(&row_id.to_string()), "{error}");
        }
    }
}

/// Ignoring deletions returns a deleted row, unless another live row now has its ID.
#[tokio::test]
async fn ignoring_deletions_returns_deleted_rows_but_prefers_a_live_copy() {
    let fixture = RowIdTable::write(
        vec![
            FragmentRows::new(0..10).deleting([2, 5]),
            FragmentRows::new(100..110).deleting([0, 9]),
            FragmentRows::new([5, 2].as_slice()),
        ],
        110,
    )
    .await;
    let ignore = TakeOptions {
        ignore_deletions: true,
        ..Default::default()
    };
    for (row_ids, expected) in [
        (&[100][..], &[100_000][..]),
        (
            &[109, 2, 100, 5, 0],
            &[100_009, 200_001, 100_000, 200_000, 0],
        ),
        (&[2], &[200_001]),
        (&[110, 50], &[]),
    ] {
        let batch = take_ids(&fixture.table, row_ids, ignore).await.unwrap();
        assert_eq!(values(&batch), expected, "{row_ids:?}");
    }
}

#[tokio::test]
async fn ignoring_deletions_on_contiguous_ranges_prefers_a_live_copy() {
    let fixture = RowIdTable::write(moved_ranges(), 110).await;
    let ignore = TakeOptions {
        ignore_deletions: true,
        ..Default::default()
    };
    // incidental: safe to change, update deliberately. Rows 2 and 11 have no other copy,
    // but their fragments' ranges overlap another, so deletions apply anyway.
    for (row_id, expected) in [
        (100, Some(100_000)),
        (109, Some(100_009)),
        (5, Some(200_000)),
        (2, None),
        (11, None),
    ] {
        let batch = take_ids(&fixture.table, &[row_id], ignore).await.unwrap();
        assert_eq!(values(&batch), expected.as_slice(), "{row_id}");
    }
}

/// Two live rows with one ID means the table is corrupt; picking either would hide it.
#[rstest]
#[case::ranges([0..4, 3..10].map(FragmentRows::new))]
#[case::inline([[0, 7, 3], [4, 3, 9]].map(|ids| FragmentRows::new(ids.as_slice())))]
#[case::spilled([[0, 7, 3], [4, 3, 9]].map(|ids| FragmentRows::new(ids.as_slice()).spilled()))]
#[tokio::test]
async fn an_id_live_in_two_fragments_is_an_error(#[case] fragments: [FragmentRows; 2]) {
    let fragments = fragments.into();
    let fixture = RowIdTable::write(fragments, 10).await;
    for request in [&[3][..], &[0, 3, 9]] {
        let error = take_ids(&fixture.table, request, TakeOptions::default())
            .await
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("row id index corrupt: stable row id 3 is live in multiple fragments"),
            "{request:?}: {error}"
        );
    }
}

#[tokio::test]
async fn a_small_take_ignores_a_duplicate_id_it_did_not_request() {
    let fragments = [[0, 3, 7], [3, 4, 9]].map(|ids| FragmentRows::new(ids.as_slice()));
    let fixture = RowIdTable::write(fragments.into(), 10).await;

    fixture
        .check(&fixture.table, &[0, 9], "3 is live twice")
        .await;
    let error = take_ids(&fixture.table, &[0, 3], TakeOptions::default())
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("stable row id 3 is live in multiple fragments"),
        "{error}"
    );
}
