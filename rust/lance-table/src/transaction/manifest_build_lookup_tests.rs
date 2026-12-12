// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;

use lance_core::{Error, FieldId};
use lance_file::version::ConcreteFileVersion;
use roaring::RoaringBitmap;
use rstest::rstest;

use crate::format::{
    DataFile, Fragment, Manifest, RowDatasetVersionMeta, RowDatasetVersionSequence, RowIdMeta,
};
use crate::rowids::{RowIdSequence, write_row_ids};
use crate::transaction::test_support::{
    default_build_config, make_stable_row_id_manifest, sample_manifest,
};
use crate::transaction::{
    DataReplacementGroup as Group, Operation, Transaction, UpdateMode, UpdatedFragmentOffsets,
};

fn df(path: &str) -> DataFile {
    let v = ConcreteFileVersion::V2_0;
    DataFile::new(path, vec![FieldId::from(0)], vec![0], v, None, None)
}

fn ver_meta(ver: u64) -> RowDatasetVersionMeta {
    let seq = RowDatasetVersionSequence::from_uniform_row_count(3, ver);
    RowDatasetVersionMeta::from_sequence(&seq).unwrap()
}

fn sparse_manifest() -> Manifest {
    let frags = [1u64, 4, 7, 10, 13]
        .into_iter()
        .enumerate()
        .map(|(i, id)| {
            let s = (i * 3) as u64;
            let ids = write_row_ids(&RowIdSequence::from(s..s + 3)).into();
            let mut f = Fragment::new(id).with_physical_rows(3);
            f.files = vec![df(&format!("f{id}"))];
            f.row_id_meta = Some(RowIdMeta::Inline(ids));
            f.last_updated_at_version_meta = Some(ver_meta((i + 1) as u64));
            f
        })
        .collect();
    make_stable_row_id_manifest(frags)
}

fn apply(m: &Manifest, op: Operation, rows: Option<Vec<u64>>) -> lance_core::Result<Manifest> {
    let mut cfg = default_build_config();
    if let Some(r) = rows {
        cfg = cfg.with_replacement_rows(r);
    }
    let txn = Transaction::new(m.version, op, None);
    Ok(txn.build_manifest(Some(m), vec![], "t", &cfg)?.0)
}

#[rstest]
#[case::without_counts(false)]
#[case::with_counts(true)]
fn test_data_replacement_sparse_interleaved(#[case] with_counts: bool) {
    let m = sparse_manifest();
    let replacements = vec![
        Group(13, df("f13_n")),
        Group(7, df("f7_1")),
        Group(7, df("f7_2")),
        Group(1, df("f1_n")),
    ];
    let rows = with_counts.then(|| vec![3; replacements.len()]);
    let op = Operation::DataReplacement {
        replacements,
        data_change: false,
    };
    let out = apply(&m, op, rows).unwrap();
    let ids: Vec<u64> = out.fragments.iter().map(|f| f.id).collect();
    let paths: Vec<&str> = out
        .fragments
        .iter()
        .map(|f| f.files[0].path.as_str())
        .collect();
    assert_eq!(ids, [1, 4, 7, 10, 13]);
    assert_eq!(paths, ["f1_n", "f4", "f7_2", "f10", "f13_n"]);
}

#[rstest]
#[case::length_mismatch(Some(vec![3]), "Missing replacement file row counts")]
#[case::tx_order_missing(
    Some(vec![3, 2]),
    "Replacement file m has 3 physical_rows, fragment 99 has None"
)]
#[case::missing_without_counts(None, "Fragment being replaced not found in existing fragments")]
fn test_data_replacement_errors_and_precedence(
    #[case] rows: Option<Vec<u64>>,
    #[case] needle: &str,
) {
    let m = sparse_manifest();
    let op = Operation::DataReplacement {
        replacements: vec![Group(99, df("m")), Group(1, df("b"))],
        data_change: false,
    };
    let err = apply(&m, op, rows).unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
    assert!(err.to_string().contains(needle), "{err}");
}

#[test]
fn test_update_rewrite_columns_distinct_committed_lineage() {
    let m = sparse_manifest();
    let mut updated_fragments: Vec<_> = [0, 2, 4].map(|i| m.fragments[i].clone()).into();
    for f in &mut updated_fragments {
        f.last_updated_at_version_meta = Some(ver_meta(99));
    }
    let off_map = HashMap::from([
        (1, RoaringBitmap::new()),
        (7, RoaringBitmap::from_iter([1])),
        (13, RoaringBitmap::from_iter([0, 2])),
    ]);
    let op = Operation::Update {
        removed_fragment_ids: vec![],
        updated_fragments,
        new_fragments: vec![],
        fields_modified: vec![FieldId::from(0)],
        compacted_sstables: vec![],
        mem_wal_dir_id: None,
        fields_for_preserving_frag_bitmap: vec![],
        update_mode: Some(UpdateMode::RewriteColumns),
        inserted_rows_filter: None,
        updated_fragment_offsets: Some(UpdatedFragmentOffsets(off_map)),
    };
    let out = apply(&m, op, None).unwrap();
    let v = out.version;
    let stamps: Vec<Vec<u64>> = out
        .fragments
        .iter()
        .map(|f| {
            let meta = f.last_updated_at_version_meta.as_ref().unwrap();
            meta.load_sequence().unwrap().versions().collect()
        })
        .collect();
    assert_eq!(stamps, [[99; 3], [2; 3], [3, v, 3], [4; 3], [v, 5, v]]);
}

#[test]
fn test_delete_highest_fragment_keeps_inferred_max_fragment_id_on_next_append() {
    let mut base = sample_manifest();
    base.fragments =
        std::sync::Arc::new(vec![Fragment::new(0), Fragment::new(1), Fragment::new(2)]);
    base.max_fragment_id = None;
    let cfg = default_build_config();

    let (after_delete, _) = Transaction::new(
        base.version,
        Operation::Delete {
            updated_fragments: vec![],
            deleted_fragment_ids: vec![2],
            predicate: "id >= 2".into(),
        },
        None,
    )
    .build_manifest(Some(&base), vec![], "del2.txn", &cfg)
    .unwrap();
    let (after_append, _) = Transaction::new(
        after_delete.version,
        Operation::Append {
            fragments: vec![Fragment::new(0)],
        },
        None,
    )
    .build_manifest(Some(&after_delete), vec![], "app3.txn", &cfg)
    .unwrap();
    assert_eq!(after_delete.max_fragment_id, Some(2));
    assert_eq!(
        after_append
            .fragments
            .iter()
            .map(|f| f.id)
            .collect::<Vec<_>>(),
        vec![0, 1, 3]
    );
    assert_eq!(after_append.max_fragment_id, Some(3));
}
