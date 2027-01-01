// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::record_batch;
use arrow_array::types::UInt64Type;
use lance_core::datatypes::Schema;
use lance_core::utils::address::RowAddress;
use lance_core::{Error, ROW_ADDR, Result};
use lance_file::version::ConcreteFileVersion;
use lance_io::storage::{Path, Storage};
use lance_table::format::{DataStorageFormat, Fragment, Manifest};
use lance_table::transaction::{Operation, Transaction};
use rstest::rstest;
use tempfile::TempDir;

use super::{number_table, values};
use crate::take::{TakeOptions, TakeProjection, TakeSelection};
use crate::test_util::{publish_manifest, write_file};
use crate::{CommitBuilder, Table, TableView};

fn row_addrs(pairs: &[(u32, u32)]) -> Vec<u64> {
    pairs
        .iter()
        .map(|&(fragment_id, offset)| u64::from(RowAddress::new_from_parts(fragment_id, offset)))
        .collect()
}

async fn write_fragment_batch(
    store: &Storage,
    base: &Path,
    file_name: &str,
    fragment_id: u64,
    rows: &[i32],
) -> Fragment {
    let batch = record_batch!(("i", Int32, rows.to_vec())).unwrap();
    let data_file = write_file(store, base, file_name, &batch, ConcreteFileVersion::V2_1).await;
    Fragment {
        files: vec![data_file],
        physical_rows: Some(rows.len()),
        ..Fragment::new(fragment_id)
    }
}

async fn custom_fragment_table(specs: &[(u64, &[i32])]) -> (TempDir, Table) {
    let dir = tempfile::tempdir().unwrap();
    let base = Path::from_absolute_path(dir.path()).unwrap();
    let store = Storage::local();
    let mut fragments = Vec::with_capacity(specs.len());
    for (slot, &(fragment_id, rows)) in specs.iter().enumerate() {
        fragments.push(
            write_fragment_batch(&store, &base, &format!("{slot}.lance"), fragment_id, rows).await,
        );
    }
    let schema_batch = record_batch!(("i", Int32, [0])).unwrap();
    let mut manifest = Manifest::new(
        Schema::try_from(schema_batch.schema_ref().as_ref()).unwrap(),
        Arc::new(fragments),
        DataStorageFormat::new(ConcreteFileVersion::V2_1),
        Default::default(),
    );
    publish_manifest(&store, &base, &mut manifest).await;
    let table = Table::open(dir.path().to_str().unwrap()).await.unwrap();
    (dir, table)
}

async fn assert_lookup_parity(
    view: TableView<'_>,
    request: &[u64],
    expected_slots: &[Option<usize>],
) {
    let fragments = &view.manifest().fragments;
    let loaded = view.load_fragments(request).await.unwrap();
    assert_eq!(loaded.len(), request.len());

    let u32_ids: Vec<u32> = request
        .iter()
        .filter_map(|&id| u32::try_from(id).ok())
        .collect();
    let mut sync_iter = view.find_fragments(&u32_ids);

    for ((&id, entry), &expected_slot) in request.iter().zip(&loaded).zip(expected_slots) {
        let single_loaded = view.load_fragment(id).await.unwrap();
        let single_sync = view.find_fragment(id);
        let batch_sync = u32::try_from(id).ok().map(|_| sync_iter.next().unwrap());

        match expected_slot {
            Some(slot) => {
                let expected = &fragments[slot];
                let entry = entry.as_ref().expect("expected fragment in load_fragments");
                let single = single_loaded
                    .as_ref()
                    .expect("expected fragment in load_fragment");
                assert!(matches!(entry, Cow::Borrowed(_)));
                assert!(matches!(single, Cow::Borrowed(_)));
                assert!(std::ptr::eq(entry.as_ref(), expected));
                assert!(std::ptr::eq(single.as_ref(), expected));
                assert!(std::ptr::eq(single_sync.unwrap(), expected));
                assert!(std::ptr::eq(batch_sync.unwrap().unwrap(), expected));
                assert_eq!(entry.files, expected.files);
            }
            None => {
                assert!(entry.is_none());
                assert!(single_loaded.is_none());
                assert!(single_sync.is_none());
                assert!(batch_sync.is_none_or(|opt| opt.is_none()));
            }
        }
    }
}

async fn take_addrs(
    view: TableView<'_>,
    projection: &TakeProjection,
    pairs: &[(u32, u32)],
    options: TakeOptions,
) -> Result<arrow_array::RecordBatch> {
    view.take_with_options_with_io_stats(
        TakeSelection::RowAddresses(&row_addrs(pairs)),
        projection,
        options,
        None,
    )
    .await
}

#[tokio::test]
async fn test_table_view_load_fragment_and_batch_borrowed_zero_copy() {
    let (_dir, table) =
        custom_fragment_table(&[(0, &[0, 1]), (2, &[20, 21]), (5, &[50, 51]), (9, &[90, 91])])
            .await;
    let view = table.view();

    assert!(view.load_fragments(&[]).await.unwrap().is_empty());
    assert_lookup_parity(
        view,
        &[9, 2, 999, 2, 0, u64::from(u32::MAX), u64::MAX, 5, 1, 3, 10],
        &[
            Some(3),
            Some(1),
            None,
            Some(1),
            Some(0),
            None,
            None,
            Some(2),
            None,
            None,
            None,
        ],
    )
    .await;
}

#[tokio::test]
async fn test_table_view_load_and_take_legacy_unsorted_and_duplicate_manifests() {
    // 1. Legacy unsorted unique manifest (Lance <= 0.10): [10, 2, 7]
    let (_dir, unsorted) =
        custom_fragment_table(&[(10, &[100, 101]), (2, &[20, 21]), (7, &[70, 71])]).await;
    assert_lookup_parity(
        unsorted.view(),
        &[7, 10, 5, 2, 10],
        &[Some(2), Some(0), None, Some(1), Some(0)],
    )
    .await;
    let proj = TakeProjection::try_new(Arc::new(unsorted.clone()), unsorted.schema()).unwrap();
    for (pairs, expected) in [
        (&[(10, 0), (10, 1)][..], &[100, 101][..]),
        (&[(2, 1), (7, 0), (10, 1)][..], &[21, 70, 101][..]),
        (
            &[(10, 1), (2, 0), (10, 1), (7, 1)][..],
            &[101, 20, 101, 71][..],
        ),
    ] {
        let batch = take_addrs(unsorted.view(), &proj, pairs, TakeOptions::default())
            .await
            .unwrap();
        assert_eq!(values(&batch), expected);
    }

    // 2. Legacy sorted duplicate manifest (Lance <= 0.16): [1, 4(first), 4(second), 8]
    let (_dir, sorted_dup) = custom_fragment_table(&[
        (1, &[10, 11]),
        (4, &[40, 41]),
        (4, &[400, 401]),
        (8, &[80, 81]),
    ])
    .await;
    assert_lookup_parity(
        sorted_dup.view(),
        &[8, 4, 3, 4, 1],
        &[Some(3), Some(1), None, Some(1), Some(0)],
    )
    .await;

    // 3. Legacy unsorted duplicate manifest: [4(first), 4(second), 1]
    // Guards against a bitmap rank shortcut landing on the second duplicate at index 1.
    let (_dir, unsorted_dup) =
        custom_fragment_table(&[(4, &[40, 41]), (4, &[400, 401]), (1, &[10, 11])]).await;
    assert_lookup_parity(
        unsorted_dup.view(),
        &[4, 1, 4, 9],
        &[Some(0), Some(2), Some(0), None],
    )
    .await;

    let udup_proj =
        TakeProjection::try_new(Arc::new(unsorted_dup.clone()), unsorted_dup.schema()).unwrap();
    for (pairs, expected) in [
        (&[(4, 0), (4, 1)][..], &[40, 41][..]),
        (&[(1, 1), (4, 0), (4, 0)][..], &[11, 40, 40][..]),
        (&[(4, 1), (1, 0), (4, 1)][..], &[41, 10, 41][..]),
    ] {
        let batch = take_addrs(
            unsorted_dup.view(),
            &udup_proj,
            pairs,
            TakeOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(values(&batch), expected);
    }
}

#[rstest]
#[case::single_row_contiguous(&[(2, 1)], &[9])]
#[case::multi_row_contiguous(&[(1, 1), (1, 2), (1, 3)], &[5, 6, 7])]
#[case::sorted_same_fragment_non_contiguous(&[(1, 0), (1, 3)], &[4, 7])]
#[case::sorted_same_fragment_duplicates(&[(1, 2), (1, 2), (1, 3)], &[6, 6, 7])]
#[case::sorted_multi_fragment(&[(0, 1), (0, 3), (2, 0), (3, 2)], &[1, 3, 8, 14])]
#[case::sorted_multi_fragment_duplicates(&[(0, 2), (0, 2), (2, 1), (2, 1), (3, 0)], &[2, 2, 9, 9, 12])]
#[case::unsorted_single_fragment(&[(2, 3), (2, 0), (2, 3)], &[11, 8, 11])]
#[case::unsorted_multi_fragment_repeated_frags(
    &[(3, 1), (0, 2), (3, 1), (1, 3), (0, 0), (3, 0)],
    &[13, 2, 13, 7, 0, 12]
)]
#[tokio::test]
async fn test_take_row_addresses_ordering_and_duplicates(
    #[case] pairs: &[(u32, u32)],
    #[case] expected: &[i32],
    #[values(false, true)] with_row_address: bool,
) {
    let (_dir, table) = number_table(None, &[&[], &[], &[], &[]]).await;
    let projection = TakeProjection::try_new(Arc::new(table.clone()), table.schema()).unwrap();
    let batch = take_addrs(
        table.view(),
        &projection,
        pairs,
        TakeOptions {
            with_row_address,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(values(&batch), expected);
    if with_row_address {
        assert_eq!(
            batch[ROW_ADDR].as_primitive::<UInt64Type>().values(),
            row_addrs(pairs).as_slice()
        );
    } else {
        assert!(batch.column_by_name(ROW_ADDR).is_none());
    }
}

#[rstest]
#[case::contiguous(&[(1, 0), (1, 1), (1, 2)], &[5], &[4, 5, 6])]
#[case::sorted_multi_fragment(&[(0, 1), (0, 2), (1, 0), (1, 1), (2, 3)], &[2, 5], &[1, 2, 4, 5, 11])]
#[case::unsorted_reordered_with_duplicates(
    &[(2, 3), (1, 0), (0, 2), (1, 1), (1, 0), (0, 1), (0, 2)],
    &[2, 5, 2],
    &[11, 4, 2, 5, 4, 1, 2]
)]
#[tokio::test]
async fn test_take_row_addresses_deletions(
    #[case] pairs: &[(u32, u32)],
    #[case] expected_live: &[i32],
    #[case] expected_ignored: &[i32],
) {
    let (_dir, table) = number_table(None, &[&[1], &[0, 2], &[3]]).await;
    let projection = TakeProjection::try_new(Arc::new(table.clone()), table.schema()).unwrap();

    for (ignore_deletions, expected) in [(false, expected_live), (true, expected_ignored)] {
        let batch = take_addrs(
            table.view(),
            &projection,
            pairs,
            TakeOptions {
                ignore_deletions,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(values(&batch), expected);
    }
}

enum ExpectedMissingError {
    Contiguous(u32, u32),
    Sorted(u32, u32),
    Reordered(u32),
}

#[rstest]
#[case::contiguous_single(&[(2, 0)], ExpectedMissingError::Contiguous(2, 0))]
#[case::contiguous_range(&[(2, 1), (2, 2)], ExpectedMissingError::Contiguous(2, 1))]
#[case::sorted_same_fragment_non_contiguous(&[(2, 0), (2, 2)], ExpectedMissingError::Sorted(2, 0))]
#[case::sorted_same_fragment_duplicates(&[(2, 1), (2, 1)], ExpectedMissingError::Sorted(2, 1))]
#[case::sorted_multi_fragment_partial(&[(0, 0), (2, 3)], ExpectedMissingError::Sorted(2, 3))]
#[case::sorted_multi_fragment_all_missing(&[(2, 1), (5, 0)], ExpectedMissingError::Sorted(2, 1))]
#[case::reordered_partial_missing(&[(2, 0), (1, 0)], ExpectedMissingError::Reordered(2))]
#[case::reordered_all_missing_with_duplicates(&[(5, 0), (2, 3), (5, 0)], ExpectedMissingError::Reordered(2))]
#[case::reordered_single_fragment_missing(&[(2, 3), (2, 0)], ExpectedMissingError::Reordered(2))]
#[tokio::test]
async fn test_take_row_addresses_missing_fragment_exact_errors(
    #[case] pairs: &[(u32, u32)],
    #[case] expected: ExpectedMissingError,
) {
    let (_dir, table) = number_table(None, &[&[], &[]]).await;
    let projection = TakeProjection::try_new(Arc::new(table.clone()), table.schema()).unwrap();

    let error = take_addrs(table.view(), &projection, pairs, TakeOptions::default())
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    let message = error.to_string();
    match expected {
        ExpectedMissingError::Contiguous(frag, offset) => {
            let addr = u64::from(RowAddress::new_from_parts(frag, offset));
            let expected =
                format!("rowaddr start: {addr} belongs to non-existent fragment: {frag}");
            assert!(message.contains(&expected), "got {message:?}");
        }
        ExpectedMissingError::Sorted(frag, offset) => {
            let addr = u64::from(RowAddress::new_from_parts(frag, offset));
            let expected = format!("rowaddr {addr} belongs to non-existent fragment: {frag}");
            assert!(message.contains(&expected), "got {message:?}");
            assert!(!message.contains("rowaddr start:"), "got {message:?}");
        }
        ExpectedMissingError::Reordered(frag) => {
            let expected = format!(
                "Unknown fragment id {frag} in fragment filter; not part of the current dataset version"
            );
            assert!(message.contains(&expected), "got {message:?}");
        }
    }
}

#[rstest]
#[case::contiguous(&[(0, 99)])]
#[case::sorted(&[(0, 0), (1, 99)])]
#[case::reordered(&[(1, 99), (0, 0)])]
#[tokio::test]
async fn test_take_row_addresses_out_of_bounds_offset_errors(#[case] pairs: &[(u32, u32)]) {
    let (_dir, table) = number_table(None, &[&[], &[]]).await;
    let projection = TakeProjection::try_new(Arc::new(table.clone()), table.schema()).unwrap();

    let error = take_addrs(table.view(), &projection, pairs, TakeOptions::default())
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(error.to_string().contains("Invalid read params"), "{error}");
}

#[tokio::test]
async fn test_fragment_lookup_sorted_walk_and_unsorted_fallback_shapes() {
    // 1. Sorted with gaps: dense sorted, sparse sorted, duplicates, missing, single-ID, unsorted.
    let (_dir, gapped) =
        custom_fragment_table(&[(2, &[20]), (5, &[50]), (11, &[110]), (25, &[250])]).await;
    let view = gapped.view();
    assert_lookup_parity(
        view,
        &[2, 2, 5, 7, 11, 11, 25, 99],
        &[
            Some(0),
            Some(0),
            Some(1),
            None,
            Some(2),
            Some(2),
            Some(3),
            None,
        ],
    )
    .await;
    assert_lookup_parity(
        view,
        &[25, 2, 99, 11, 2, 5],
        &[Some(3), Some(0), None, Some(2), Some(0), Some(1)],
    )
    .await;
    assert_lookup_parity(view, &[11], &[Some(2)]).await;
    assert_lookup_parity(view, &[12], &[None]).await;

    // 2. Unsorted + duplicate legacy manifest: preserve Manifest::find_present_fragment
    //    selection semantics consistently across single and batch lookups (attached and detached).
    let (_legacy_dir, legacy) =
        custom_fragment_table(&[(10, &[100]), (5, &[50]), (10, &[999]), (20, &[200])]).await;
    let detached_manifest = Arc::new((*legacy.manifest).clone());
    for legacy_view in [
        legacy.view(),
        TableView::new(&legacy.state, &detached_manifest, &legacy.refs),
    ] {
        assert_lookup_parity(
            legacy_view,
            &[5, 10, 10, 15, 20],
            &[Some(1), Some(2), Some(2), None, Some(3)],
        )
        .await;
        assert_lookup_parity(
            legacy_view,
            &[20, 10, 5, 10, 99],
            &[Some(3), Some(2), Some(1), Some(2), None],
        )
        .await;
        assert_lookup_parity(legacy_view, &[10], &[Some(2)]).await;
        assert_lookup_parity(legacy_view, &[99], &[None]).await;
    }
}

#[tokio::test]
async fn gate_review_detached_legacy_take_consistency() {
    let (_dir, table) =
        custom_fragment_table(&[(10, &[100]), (5, &[50]), (10, &[999]), (20, &[200])]).await;
    let manifest = Arc::new((*table.manifest).clone());
    let view = TableView::new(&table.state, &manifest, &table.refs);
    let projection = TakeProjection::try_new(Arc::new(table.clone()), table.schema()).unwrap();
    let single = take_addrs(view, &projection, &[(10, 0)], TakeOptions::default())
        .await
        .unwrap();
    let batch = take_addrs(
        view,
        &projection,
        &[(10, 0), (20, 0)],
        TakeOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(values(&single), vec![999]);
    assert_eq!(
        values(&batch),
        vec![999, 200],
        "adding another fragment must not change fragment 10's row"
    );
}

#[tokio::test]
async fn test_take_snapshot_isolation_manifest_view_detached_and_concurrent_advance() {
    let (_dir, v1) = number_table(None, &[&[], &[]]).await;
    let store = &v1.state.storage;
    let base = &v1.state.base;

    // 1. Concurrent attached version advance: append fragment 2 onto v1 -> v2.
    let v2_frag =
        write_fragment_batch(store, base, "v2_extra.lance", 0, &[200, 201, 202, 203]).await;
    let v2 = CommitBuilder::new(v1.clone())
        .execute(Transaction::new(
            v1.version_id(),
            Operation::Append {
                fragments: vec![v2_frag],
            },
            None,
        ))
        .await
        .unwrap();
    assert_eq!(v2.version_id(), 2);

    // 2. Detached snapshot committed from v1 with its own fragment 2 data.
    let detached_frag = write_fragment_batch(
        store,
        base,
        "detached_extra.lance",
        0,
        &[900, 901, 902, 903],
    )
    .await;
    let detached = CommitBuilder::new(v1.clone())
        .with_detached(true)
        .execute(Transaction::new(
            v1.version_id(),
            Operation::Append {
                fragments: vec![detached_frag],
            },
            None,
        ))
        .await
        .unwrap();
    assert!(lance_table::format::is_detached_version(
        detached.version_id()
    ));

    let proj_v1 = TakeProjection::try_new(Arc::new(v1.clone()), v1.schema()).unwrap();
    let proj_v2 = TakeProjection::try_new(Arc::new(v2.clone()), v2.schema()).unwrap();
    let proj_det = TakeProjection::try_new(Arc::new(detached.clone()), detached.schema()).unwrap();

    assert_lookup_parity(v1.view(), &[0, 1, 2], &[Some(0), Some(1), None]).await;
    let err = take_addrs(v1.view(), &proj_v1, &[(2, 0)], TakeOptions::default())
        .await
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(
        err.to_string()
            .contains("belongs to non-existent fragment: 2"),
        "{err}"
    );
    assert_eq!(
        values(
            &take_addrs(
                v1.view(),
                &proj_v1,
                &[(1, 2), (0, 1)],
                TakeOptions::default()
            )
            .await
            .unwrap()
        ),
        [6, 1]
    );
    assert_eq!(
        values(
            &take_addrs(
                v2.view(),
                &proj_v2,
                &[(2, 1), (0, 0)],
                TakeOptions::default()
            )
            .await
            .unwrap()
        ),
        [201, 0]
    );
    assert_eq!(
        values(
            &take_addrs(
                detached.view(),
                &proj_det,
                &[(2, 1), (0, 0)],
                TakeOptions::default()
            )
            .await
            .unwrap()
        ),
        [901, 0]
    );

    // 3. `with_manifest_view` isolation: restrict view to only fragment 1.
    let mut only_frag1_manifest = (*v2.manifest).clone();
    only_frag1_manifest.fragments = Arc::new(vec![v2.manifest().fragments[1].clone()]);
    let view_table = v2.with_manifest_view(Arc::new(only_frag1_manifest));
    assert_lookup_parity(view_table.view(), &[0, 1, 2], &[None, Some(0), None]).await;
    let proj_view =
        TakeProjection::try_new(Arc::new(view_table.clone()), view_table.schema()).unwrap();
    assert_eq!(
        values(
            &take_addrs(
                view_table.view(),
                &proj_view,
                &[(1, 0), (1, 1)],
                TakeOptions::default()
            )
            .await
            .unwrap()
        ),
        [4, 5]
    );
    let err = take_addrs(
        view_table.view(),
        &proj_view,
        &[(2, 0), (1, 0)],
        TakeOptions::default(),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(err.to_string().contains("Unknown fragment id 2"), "{err}");
    assert!(v2.view().load_fragment(2).await.unwrap().is_some());

    // 4. Detached `TableView::new` where `state.fragment_bitmap` diverges from `manifest`:
    // (a) `v1.state` has bitmap {0, 1} while `v2.manifest` has {0, 1, 2}
    let detached_view = TableView::new(&v1.state, &v2.manifest, &v1.refs);
    let detached_all = detached_view.load_all_fragments().await.unwrap();
    assert!(Arc::ptr_eq(&detached_all, &v2.manifest.fragments));
    assert_lookup_parity(detached_view, &[0, 2, 99], &[Some(0), Some(2), None]).await;
    assert_eq!(
        values(
            &take_addrs(
                detached_view,
                &proj_v2,
                &[(2, 2), (2, 3)],
                TakeOptions::default()
            )
            .await
            .unwrap()
        ),
        [202, 203]
    );

    // (b) `v2.state` has bitmap {0, 1, 2} while `v1.manifest` has {0, 1}
    let stale_bitmap_view = TableView::new(&v2.state, &v1.manifest, &v2.refs);
    let stale_all = stale_bitmap_view.load_all_fragments().await.unwrap();
    assert!(Arc::ptr_eq(&stale_all, &v1.manifest.fragments));
    assert_lookup_parity(stale_bitmap_view, &[0, 1, 2], &[Some(0), Some(1), None]).await;
    let err = take_addrs(
        stale_bitmap_view,
        &proj_v1,
        &[(0, 0), (2, 0)],
        TakeOptions::default(),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(
        err.to_string()
            .contains("belongs to non-existent fragment: 2"),
        "{err}"
    );
}

#[tokio::test]
async fn test_current_fragment_bitmap_swaps_clones_and_in_place_edits() {
    use roaring::RoaringBitmap;

    let (_dir, v1) = number_table(None, &[&[], &[]]).await;
    let store = &v1.state.storage;
    let base = &v1.state.base;

    // 1. Normal open borrows TableState.fragment_bitmap directly without allocating.
    assert!(matches!(
        v1.view().current_fragment_bitmap(),
        Cow::Borrowed(bm) if std::ptr::eq(bm, v1.state.fragment_bitmap.as_ref())
    ));
    assert_eq!(
        *v1.view().current_fragment_bitmap(),
        RoaringBitmap::from_iter([0_u32, 1])
    );

    let v2_frag = write_fragment_batch(store, base, "bm_v2.lance", 0, &[10, 11]).await;
    let v2 = CommitBuilder::new(v1.clone())
        .execute(Transaction::new(
            v1.version_id(),
            Operation::Append {
                fragments: vec![v2_frag],
            },
            None,
        ))
        .await
        .unwrap();
    let v3_frag = write_fragment_batch(store, base, "bm_v3.lance", 0, &[20, 21]).await;
    let v3 = CommitBuilder::new(v2.clone())
        .execute(Transaction::new(
            v2.version_id(),
            Operation::Append {
                fragments: vec![v3_frag],
            },
            None,
        ))
        .await
        .unwrap();

    // 2. Direct manifest swaps reflect the active manifest without mutating state.
    let mut handle = v1.clone();
    handle.manifest = v2.manifest.clone();
    assert_eq!(
        *handle.view().current_fragment_bitmap(),
        RoaringBitmap::from_iter([0_u32, 1, 2])
    );
    handle.manifest = v3.manifest.clone();
    assert_eq!(
        *handle.view().current_fragment_bitmap(),
        RoaringBitmap::from_iter([0_u32, 1, 2, 3])
    );
    assert_eq!(
        *v1.view().current_fragment_bitmap(),
        RoaringBitmap::from_iter([0_u32, 1])
    );

    // 3. Unique-owner Arc::make_mut twice with a read before each edit stays accurate.
    let (_mut_dir, mut mutated) = number_table(None, &[&[], &[]]).await;
    assert_eq!(
        *mutated.view().current_fragment_bitmap(),
        RoaringBitmap::from_iter([0_u32, 1])
    );
    let mut frag_a = mutated.manifest.fragments[0].clone();
    frag_a.id = 10;
    Arc::make_mut(&mut Arc::make_mut(&mut mutated.manifest).fragments).push(frag_a);
    assert_eq!(
        *mutated.view().current_fragment_bitmap(),
        RoaringBitmap::from_iter([0_u32, 1, 10])
    );
    let mut frag_b = mutated.manifest.fragments[0].clone();
    frag_b.id = 20;
    Arc::make_mut(&mut Arc::make_mut(&mut mutated.manifest).fragments).push(frag_b);
    assert_eq!(
        *mutated.view().current_fragment_bitmap(),
        RoaringBitmap::from_iter([0_u32, 1, 10, 20])
    );

    // 4. Detached TableView reflects its manifest.
    let detached = TableView::new(&v1.state, &v2.manifest, &v1.refs);
    assert_eq!(
        *detached.current_fragment_bitmap(),
        RoaringBitmap::from_iter([0_u32, 1, 2])
    );

    // 5. Stress repeated swaps and verify swapped-out manifests and the handle drop cleanly.
    let mut weak_swapped = Vec::new();
    let mut swap_handle = v1.clone();
    for i in 0..128_u64 {
        let mut next = (*v1.manifest).clone();
        let mut extra = next.fragments[0].clone();
        extra.id = 100 + i;
        Arc::make_mut(&mut next.fragments).push(extra);
        let next = Arc::new(next);
        weak_swapped.push(Arc::downgrade(&next));
        swap_handle.manifest = next;
        assert_eq!(
            *swap_handle.view().current_fragment_bitmap(),
            RoaringBitmap::from_iter([0_u32, 1, (100 + i) as u32])
        );
    }
    drop(swap_handle);
    assert!(weak_swapped.iter().all(|w| w.strong_count() == 0));
}
