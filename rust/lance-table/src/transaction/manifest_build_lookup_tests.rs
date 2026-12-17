// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Fragment lookup coverage for `Transaction::build_manifest` on
//! `Operation::DataReplacement` and partial `Operation::Update`
//! (`UpdateMode::RewriteColumns` with `updated_fragment_offsets`).

use std::collections::HashMap;
use std::sync::Arc;

use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use lance_core::Error;
use lance_core::datatypes::Schema as LanceSchema;
use lance_file::version::ConcreteFileVersion;
use roaring::RoaringBitmap;
use rstest::rstest;

use crate::feature_flags::FLAG_STABLE_ROW_IDS;
use crate::format::{
    DataFile, DataStorageFormat, Fragment, Manifest, RowDatasetVersionMeta,
    RowDatasetVersionSequence, RowIdMeta,
};
use crate::rowids::{RowIdSequence, write_row_ids};
use crate::transaction::test_support::default_build_config;
use crate::transaction::{
    DataReplacementGroup, Operation, Transaction, UpdateMode, UpdatedFragmentOffsets,
};

fn data_file(path: impl Into<String>, field_id: i32) -> DataFile {
    DataFile::new(
        path,
        vec![field_id],
        vec![0],
        ConcreteFileVersion::V2_0,
        None,
        None,
    )
}

fn two_col_manifest(num_fragments: u64, physical_rows: usize, stable_row_ids: bool) -> Manifest {
    let schema = ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("val", DataType::Int32, false),
    ]);
    let lance_schema = LanceSchema::try_from(&schema).unwrap();
    let version_meta = RowDatasetVersionMeta::from_sequence(
        &RowDatasetVersionSequence::from_uniform_row_count(physical_rows as u64, 1),
    )
    .unwrap();

    let fragments: Vec<Fragment> = (0..num_fragments)
        .map(|i| {
            // Non-contiguous IDs ensure lookups use fragment.id, not slice index.
            let id = i * 3 + 1;
            let mut frag = Fragment::new(id).with_physical_rows(physical_rows);
            frag.files = vec![
                data_file(format!("f{id}_c0.lance"), 0),
                data_file(format!("f{id}_c1.lance"), 1),
            ];
            if stable_row_ids {
                let start = i * physical_rows as u64;
                let row_ids = RowIdSequence::from(start..(start + physical_rows as u64));
                frag.row_id_meta = Some(RowIdMeta::Inline(write_row_ids(&row_ids).into()));
                frag.last_updated_at_version_meta = Some(version_meta.clone());
            }
            frag
        })
        .collect();

    let mut manifest = Manifest::new(
        lance_schema,
        Arc::new(fragments),
        DataStorageFormat::new(ConcreteFileVersion::V2_0),
        HashMap::new(),
    );
    manifest.version = 1;
    if stable_row_ids {
        manifest.reader_feature_flags = FLAG_STABLE_ROW_IDS;
        manifest.next_row_id = num_fragments * physical_rows as u64;
    }
    manifest
}

#[rstest]
#[case::without_row_counts(false)]
#[case::with_row_counts(true)]
fn test_data_replacement_many_fragments(#[case] with_row_counts: bool) {
    let num_fragments = 2_000u64;
    let rows_per_frag = 10usize;
    let manifest = two_col_manifest(num_fragments, rows_per_frag, false);

    // Replace 1,500 fragments in reverse transaction order; give every 10th
    // replaced fragment two groups (replacing both columns) to confirm multiple
    // groups per fragment apply in order while 500 fragments stay untouched.
    let mut replacements = Vec::with_capacity(1_650);
    for i in (0..1_500u64).rev() {
        let id = i * 3 + 1;
        replacements.push(DataReplacementGroup(
            id,
            data_file(format!("f{id}_c1_new.lance"), 1),
        ));
        if i.is_multiple_of(10) {
            replacements.push(DataReplacementGroup(
                id,
                data_file(format!("f{id}_c0_new.lance"), 0),
            ));
        }
    }

    let mut config = default_build_config();
    if with_row_counts {
        config = config.with_replacement_rows(vec![rows_per_frag as u64; replacements.len()]);
    }

    let txn = Transaction::new(
        manifest.version,
        Operation::DataReplacement {
            replacements,
            data_change: false,
        },
        None,
    );
    let (out, _) = txn
        .build_manifest(Some(&manifest), vec![], "txn", &config)
        .unwrap();

    assert_eq!(out.fragments.len(), num_fragments as usize);
    for (idx, frag) in out.fragments.iter().enumerate() {
        let i = idx as u64;
        let expected_id = i * 3 + 1;
        assert_eq!(frag.id, expected_id);
        let paths: Vec<&str> = frag.files.iter().map(|f| f.path.as_str()).collect();
        let expected_c0 = if i < 1_500 && i.is_multiple_of(10) {
            format!("f{expected_id}_c0_new.lance")
        } else {
            format!("f{expected_id}_c0.lance")
        };
        let expected_c1 = if i < 1_500 {
            format!("f{expected_id}_c1_new.lance")
        } else {
            format!("f{expected_id}_c1.lance")
        };
        assert_eq!(paths, [expected_c0.as_str(), expected_c1.as_str()]);
    }
}

#[test]
fn test_data_replacement_error_precedence_and_messages() {
    let manifest = two_col_manifest(4, 10, false);

    // 1. Missing replacement row counts takes precedence over per-file checks.
    let txn = Transaction::new(
        manifest.version,
        Operation::DataReplacement {
            replacements: vec![
                DataReplacementGroup(999, data_file("missing.lance", 1)),
                DataReplacementGroup(1, data_file("bad.lance", 1)),
            ],
            data_change: false,
        },
        None,
    );
    let err = txn
        .build_manifest(
            Some(&manifest),
            vec![],
            "txn",
            &default_build_config().with_replacement_rows(vec![10]),
        )
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "expected InvalidInput, got {err:?}"
    );
    assert!(
        err.to_string()
            .contains("Missing replacement file row counts")
    );

    // 2. With replacement_rows, mismatches are checked in transaction order
    //    (fragment 999 before fragment 1), not BTreeMap key order.
    let err = txn
        .build_manifest(
            Some(&manifest),
            vec![],
            "txn",
            &default_build_config().with_replacement_rows(vec![10, 9]),
        )
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "expected InvalidInput, got {err:?}"
    );
    assert!(
        err.to_string()
            .contains("Replacement file missing.lance has 10 physical_rows, fragment 999 has None"),
        "unexpected error: {err}"
    );

    // 3. Existing fragment row-count mismatch reports Some(expected).
    let mismatch_txn = Transaction::new(
        manifest.version,
        Operation::DataReplacement {
            replacements: vec![DataReplacementGroup(1, data_file("bad.lance", 1))],
            data_change: false,
        },
        None,
    );
    let err = mismatch_txn
        .build_manifest(
            Some(&manifest),
            vec![],
            "txn",
            &default_build_config().with_replacement_rows(vec![9]),
        )
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "expected InvalidInput, got {err:?}"
    );
    assert!(
        err.to_string()
            .contains("Replacement file bad.lance has 9 physical_rows, fragment 1 has Some(10)"),
        "unexpected error: {err}"
    );

    // 4. Without replacement_rows, missing fragment reports the fragment-not-found error.
    let err = txn
        .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "expected InvalidInput, got {err:?}"
    );
    assert!(
        err.to_string()
            .contains("Fragment being replaced not found in existing fragments"),
        "unexpected error: {err}"
    );
}

#[test]
fn test_update_rewrite_columns_partial_offsets_many_fragments() {
    let num_fragments = 2_000u64;
    let rows_per_frag = 5usize;
    let manifest = two_col_manifest(num_fragments, rows_per_frag, true);

    let staged_meta = RowDatasetVersionMeta::from_sequence(
        &RowDatasetVersionSequence::from_uniform_row_count(rows_per_frag as u64, 99),
    )
    .unwrap();

    // Update 1,500 fragments with bogus staged version metadata (version 99);
    // build_manifest must restore each fragment's committed lineage (version 1)
    // and only stamp the matched offsets [1, 3] with the new version.
    let mut updated_fragments = Vec::with_capacity(1_500);
    let mut off_map = HashMap::with_capacity(1_500);
    for i in 0..1_500u64 {
        let mut frag = manifest.fragments[i as usize].clone();
        frag.last_updated_at_version_meta = Some(staged_meta.clone());
        let id = frag.id;
        updated_fragments.push(frag);
        if i == 0 {
            // Empty bitmap must be skipped.
            off_map.insert(id, RoaringBitmap::new());
        } else {
            off_map.insert(id, RoaringBitmap::from_iter([1u32, 3]));
        }
    }

    let txn = Transaction::new(
        manifest.version,
        Operation::Update {
            removed_fragment_ids: vec![],
            updated_fragments,
            new_fragments: vec![],
            fields_modified: vec![1],
            compacted_sstables: vec![],
            mem_wal_dir_id: None,
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: Some(UpdateMode::RewriteColumns),
            inserted_rows_filter: None,
            updated_fragment_offsets: Some(UpdatedFragmentOffsets(off_map)),
        },
        None,
    );

    let (out, _) = txn
        .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
        .unwrap();

    assert_eq!(out.fragments.len(), num_fragments as usize);
    let new_ver = out.version;

    // Spot-check updated fragments with non-empty offsets across the range.
    for idx in [1usize, 750, 1_499] {
        let stamps = out.fragments[idx]
            .last_updated_at_version_meta
            .as_ref()
            .unwrap()
            .load_sequence()
            .unwrap();
        assert_eq!(
            stamps.versions().collect::<Vec<_>>(),
            [1, new_ver, 1, new_ver, 1],
            "fragment at index {idx} should preserve committed version 1 on untouched rows"
        );
    }

    // Fragment 0 had an empty bitmap so its staged stamp was not rewritten.
    let frag0_stamps = out.fragments[0]
        .last_updated_at_version_meta
        .as_ref()
        .unwrap()
        .load_sequence()
        .unwrap();
    assert_eq!(frag0_stamps.versions().collect::<Vec<_>>(), [99; 5]);

    // Untouched fragments keep committed version 1.
    let untouched_stamps = out.fragments[1_999]
        .last_updated_at_version_meta
        .as_ref()
        .unwrap()
        .load_sequence()
        .unwrap();
    assert_eq!(untouched_stamps.versions().collect::<Vec<_>>(), [1; 5]);

    // Out-of-bounds offset still returns the same InvalidInput error.
    let bad_frag = manifest.fragments[1].clone();
    let bad_id = bad_frag.id;
    let bad_txn = Transaction::new(
        manifest.version,
        Operation::Update {
            removed_fragment_ids: vec![],
            updated_fragments: vec![bad_frag],
            new_fragments: vec![],
            fields_modified: vec![1],
            compacted_sstables: vec![],
            mem_wal_dir_id: None,
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: Some(UpdateMode::RewriteColumns),
            inserted_rows_filter: None,
            updated_fragment_offsets: Some(UpdatedFragmentOffsets(HashMap::from([(
                bad_id,
                RoaringBitmap::from_iter([5u32]),
            )]))),
        },
        None,
    );
    let err = bad_txn
        .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "expected InvalidInput, got {err:?}"
    );
    assert!(
        err.to_string().contains(&format!(
            "updatedFragmentOffsets max offset 5 exceeds fragment {bad_id} limit 5"
        )),
        "unexpected error: {err}"
    );
}
