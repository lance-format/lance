// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::record_batch;
use lance_core::datatypes::Schema;
use lance_core::utils::address::RowAddress;
use lance_core::{Error, Result};
use lance_file::version::ConcreteFileVersion;
use lance_io::storage::{Path, Storage};
use lance_table::format::{DataStorageFormat, Fragment, Manifest};
use lance_table::transaction::{Operation, Transaction};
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

fn assert_sync_lookup_slots(
    view: TableView<'_>,
    request: &[u32],
    expected_slots: &[Option<usize>],
) {
    let fragments = &view.manifest().fragments;
    let batch: Vec<_> = view.find_fragments(request).collect();
    assert_eq!(batch.len(), request.len());
    for ((&id, entry), &expected_slot) in request.iter().zip(batch).zip(expected_slots) {
        let single = view.find_fragment(u64::from(id));
        match expected_slot {
            Some(slot) => {
                let expected = &fragments[slot];
                assert!(std::ptr::eq(single.unwrap(), expected));
                assert!(std::ptr::eq(entry.unwrap(), expected));
            }
            None => {
                assert!(single.is_none());
                assert!(entry.is_none());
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
async fn test_find_fragments_matches_find_fragment_on_legacy_unsorted_and_duplicate_manifests() {
    // Unsorted unique manifest (Lance <= 0.10): [10, 2, 7]
    let (_dir, unsorted) =
        custom_fragment_table(&[(10, &[100, 101]), (2, &[20, 21]), (7, &[70, 71])]).await;
    assert_sync_lookup_slots(
        unsorted.view(),
        &[7, 10, 5, 2, 10],
        &[Some(2), Some(0), None, Some(1), Some(0)],
    );

    // Sorted duplicate manifest (Lance <= 0.16): [1, 4(first), 4(second), 8]
    let (_dir, sorted_dup) = custom_fragment_table(&[
        (1, &[10, 11]),
        (4, &[40, 41]),
        (4, &[400, 401]),
        (8, &[80, 81]),
    ])
    .await;
    assert_sync_lookup_slots(
        sorted_dup.view(),
        &[8, 4, 3, 4, 1],
        &[Some(3), Some(1), None, Some(1), Some(0)],
    );

    // Unsorted duplicate manifest: [4(first), 4(second), 1]
    // Guards against a bitmap rank shortcut landing on the second duplicate at index 1.
    let (_dir, unsorted_dup) =
        custom_fragment_table(&[(4, &[40, 41]), (4, &[400, 401]), (1, &[10, 11])]).await;
    assert_sync_lookup_slots(
        unsorted_dup.view(),
        &[4, 1, 4, 9],
        &[Some(0), Some(2), Some(0), None],
    );
}

#[tokio::test]
async fn test_detached_table_view_ignores_stale_fragment_bitmap() {
    let (_dir, v1) = number_table(None, &[&[], &[]]).await;
    let v2_frag = write_fragment_batch(
        &v1.state.storage,
        &v1.state.base,
        "v2_extra.lance",
        0,
        &[200, 201, 202, 203],
    )
    .await;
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

    let proj_v1 = TakeProjection::try_new(Arc::new(v1.clone()), v1.schema()).unwrap();
    let proj_v2 = TakeProjection::try_new(Arc::new(v2.clone()), v2.schema()).unwrap();

    // (a) `v1.state` has bitmap {0, 1} while `v2.manifest` has {0, 1, 2}
    let detached_view = TableView::new(&v1.state, &v2.manifest, &v1.refs);
    assert_sync_lookup_slots(detached_view, &[0, 2, 99], &[Some(0), Some(2), None]);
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
    assert_sync_lookup_slots(stale_bitmap_view, &[0, 1, 2], &[Some(0), Some(1), None]);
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
