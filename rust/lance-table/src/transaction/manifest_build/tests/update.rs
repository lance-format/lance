// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::feature_flags::{FLAG_DELETION_FILES, FLAG_STABLE_ROW_IDS};
use crate::transaction::UpdateMode::{RewriteColumns, RewriteRows};

fn base_update_manifest(stable_row_ids: bool) -> Manifest {
    let schema = LanceSchema::try_from(&ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("val", DataType::Int32, true),
    ]))
    .unwrap();
    let frags: Vec<Fragment> = (0u64..4)
        .map(|id| {
            let mut f = Fragment::new(id).with_physical_rows(3);
            f.add_file(
                format!("f{id}.lance"),
                vec![FieldId::from(0), FieldId::from(1)],
                vec![0, 1],
                ConcreteFileVersion::V2_0,
                NonZero::new(512),
            );
            if stable_row_ids {
                let start = id * 10;
                f.row_id_meta = Some(RowIdMeta::Inline(
                    write_row_ids(&RowIdSequence::from(start..start + 3)).into(),
                ));
                let ver = Some(
                    RowDatasetVersionMeta::from_sequence(
                        &RowDatasetVersionSequence::from_uniform_row_count(3, 1),
                    )
                    .unwrap(),
                );
                f.created_at_version_meta = ver.clone();
                f.last_updated_at_version_meta = ver;
            }
            f
        })
        .collect();
    let mut manifest = Manifest::new(
        schema,
        Arc::new(frags),
        DataStorageFormat::new(ConcreteFileVersion::V2_0),
        HashMap::new(),
    );
    manifest.version = 2;
    manifest.update_max_fragment_id();
    if stable_row_ids {
        manifest.reader_feature_flags |= FLAG_STABLE_ROW_IDS;
        manifest.writer_feature_flags |= FLAG_STABLE_ROW_IDS;
        manifest.next_row_id = 40;
    }
    manifest
}

#[rstest]
#[tokio::test]
async fn test_update_build_manifest_modes_and_encoded_reuse(
    #[values(false, true)] stable_row_ids: bool,
) {
    let cfg = default_build_config().with_use_stable_row_ids(stable_row_ids);

    // 1. RewriteRows: remove frag 0, partially delete frag 1, emit one pure-rewrite
    //    frag and one pure-insert frag; untouched frags 2 & 3 reuse encoded bytes.
    let mut base = base_update_manifest(stable_row_ids);
    write_manifest_message(&mut base).await;
    let mut upd1 = base.fragments[1].clone();
    upd1.deletion_file = Some(DeletionFile {
        read_version: 2,
        id: 1,
        file_type: DeletionFileType::Bitmap,
        num_deleted_rows: Some(1),
        base_id: None,
        path: None,
        inline: None,
    });
    let mut moved = Fragment::new(0).with_physical_rows(2);
    moved.add_file(
        "moved.lance",
        vec![FieldId::from(0), FieldId::from(1)],
        vec![0, 1],
        ConcreteFileVersion::V2_0,
        NonZero::new(256),
    );
    if stable_row_ids {
        moved.row_id_meta = Some(RowIdMeta::Inline(
            write_row_ids(&RowIdSequence::from(0u64..2)).into(),
        ));
    }
    let mut inserted = Fragment::new(0).with_physical_rows(2);
    inserted.add_file(
        "inserted.lance",
        vec![FieldId::from(0), FieldId::from(1)],
        vec![0, 1],
        ConcreteFileVersion::V2_0,
        NonZero::new(256),
    );

    let mut id_idx = sample_index_metadata("id_idx");
    id_idx.fields = vec![FieldId::from(0)];
    id_idx.fragment_bitmap = Some(RoaringBitmap::from_iter([0, 1, 2, 3]));
    let (v3, v3_indices) = Transaction::new(
        base.version,
        Operation::Update {
            removed_fragment_ids: vec![0],
            updated_fragments: vec![upd1],
            new_fragments: vec![moved, inserted],
            fields_modified: vec![],
            mem_wal_dir_id: None,
            compacted_sstables: Vec::new(),
            fields_for_preserving_frag_bitmap: vec![FieldId::from(1)],
            update_mode: Some(RewriteRows),
            inserted_rows_filter: None,
            updated_fragment_offsets: None,
        },
        None,
    )
    .build_manifest(Some(&base), vec![id_idx], "u1.txn", &cfg)
    .unwrap();

    assert_eq!(
        v3.fragments.iter().map(|f| f.id).collect::<Vec<_>>(),
        vec![1, 2, 3, 4, 5]
    );
    assert_eq!(cached_fragment_ids(&v3), vec![2, 3]);
    assert_eq!(v3.max_fragment_id, Some(5));
    assert_ne!(v3.reader_feature_flags & FLAG_DELETION_FILES, 0);
    if stable_row_ids {
        assert_eq!(v3.next_row_id, 42);
        assert_eq!(created_at_versions(&v3, 4), vec![1, 1]);
        assert_eq!(last_updated_at_versions(&v3, 4), vec![3, 3]);
        assert_eq!(created_at_versions(&v3, 5), vec![3, 3]);
        assert!(v3_indices[0].fragment_bitmap.as_ref().unwrap().contains(4));
        assert!(!v3_indices[0].fragment_bitmap.as_ref().unwrap().contains(5));
    } else {
        assert_eq!(v3.next_row_id, 0);
        assert!(!v3_indices[0].fragment_bitmap.as_ref().unwrap().contains(4));
    }

    // 2. RewriteColumns: rewrite field 1 on frag 2 with partial offsets, tombstoning
    //    field-1 overlay while preserving committed metadata and reusing frags 0, 1, 3.
    let mut col_base = base_update_manifest(stable_row_ids);
    {
        let f2 = &mut Arc::make_mut(&mut col_base.fragments)[2];
        let mut ov = overlay_with_field(1, 2);
        ov.data_file.file_size_bytes = CachedFileSize::new(64);
        f2.overlays = vec![ov];
        f2.metadata = HashMap::from([("k".into(), "committed".into())]);
    }
    write_manifest_message(&mut col_base).await;
    assert_eq!(cached_fragment_ids(&col_base), vec![0, 1, 2, 3]);
    let mut staged2 = col_base.fragments[2].clone();
    staged2.metadata = HashMap::from([("k".into(), "stale".into())]);
    let offsets = UpdatedFragmentOffsets(HashMap::from([(2u64, RoaringBitmap::from_iter([0, 2]))]));
    let (v_col, _) = Transaction::new(
        col_base.version,
        Operation::Update {
            removed_fragment_ids: vec![],
            updated_fragments: vec![staged2],
            new_fragments: vec![],
            fields_modified: vec![FieldId::from(1)],
            mem_wal_dir_id: None,
            compacted_sstables: Vec::new(),
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: Some(RewriteColumns),
            inserted_rows_filter: None,
            updated_fragment_offsets: Some(offsets),
        },
        None,
    )
    .build_manifest(Some(&col_base), vec![], "u2.txn", &cfg)
    .unwrap();

    assert_eq!(
        v_col.fragments.iter().map(|f| f.id).collect::<Vec<_>>(),
        vec![0, 1, 2, 3]
    );
    assert_eq!(cached_fragment_ids(&v_col), vec![0, 1, 3]);
    assert!(v_col.fragments[2].overlays.is_empty());
    assert_eq!(
        v_col.fragments[2].metadata.get("k").map(String::as_str),
        Some("committed")
    );
    if stable_row_ids {
        assert_eq!(last_updated_at_versions(&v_col, 2), vec![3, 1, 3]);
        assert_eq!(v_col.next_row_id, 40);
    }

    // 3. Pure insert via Update (no removed, no updated) + whole-fragment removal only.
    let mut pure_ins = Fragment::new(0).with_physical_rows(2);
    pure_ins.add_file(
        "ins.lance",
        vec![FieldId::from(0), FieldId::from(1)],
        vec![0, 1],
        ConcreteFileVersion::V2_0,
        NonZero::new(128),
    );
    let (v_ins, _) = Transaction::new(
        col_base.version,
        Operation::Update {
            removed_fragment_ids: vec![],
            updated_fragments: vec![],
            new_fragments: vec![pure_ins],
            fields_modified: vec![],
            mem_wal_dir_id: None,
            compacted_sstables: Vec::new(),
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: Some(RewriteRows),
            inserted_rows_filter: None,
            updated_fragment_offsets: None,
        },
        None,
    )
    .build_manifest(Some(&col_base), vec![], "u3.txn", &cfg)
    .unwrap();
    assert_eq!(
        v_ins.fragments.iter().map(|f| f.id).collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4]
    );
    assert_eq!(cached_fragment_ids(&v_ins), vec![0, 1, 2, 3]);
    assert_eq!(v_ins.max_fragment_id, Some(4));
    if stable_row_ids {
        assert_eq!(v_ins.next_row_id, 42);
        assert_eq!(created_at_versions(&v_ins, 4), vec![3, 3]);
    }
}
