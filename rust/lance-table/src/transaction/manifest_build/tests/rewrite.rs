// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::feature_flags::{FLAG_OBJECT_METADATA, FLAG_STABLE_ROW_IDS};
use crate::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME;

/// Exercises `ParentFragmentLookup::Unsorted` on legacy out-of-order parents
/// (past-the-end source replacement + stale-index claimed output validation).
#[test]
fn test_rewrite_build_manifest_unsorted_unique_parent() {
    let mut base = sample_manifest();
    base.fragments = Arc::new(vec![
        Fragment::new(3),
        Fragment::new(1),
        Fragment::new(0),
        Fragment::new(2),
    ]);
    base.max_fragment_id = Some(3);
    let txn = Transaction::new(
        base.version,
        Operation::Rewrite {
            groups: vec![RewriteGroup {
                old_fragments: vec![Fragment::new(3), Fragment::new(0)],
                new_fragments: vec![Fragment::new(10)],
            }],
            rewritten_indices: vec![],
            frag_reuse_index: None,
        },
        None,
    );
    let (mut next, _) = txn
        .build_manifest(Some(&base), vec![], "past_end.txn", &default_build_config())
        .unwrap();
    assert_eq!(
        next.fragments.iter().map(|f| f.id).collect::<Vec<_>>(),
        vec![1, 2, 10]
    );
    assert_eq!(next.max_fragment_id, Some(10));
    crate::transaction::seal_manifest_after_migration(&base, &mut next, &txn.operation).unwrap();

    // Unsorted unique `[2, 0, 1]` with contested claimed id 7 rejected via single HashSet.
    let mut small = sample_manifest();
    small.fragments = Arc::new(vec![Fragment::new(2), Fragment::new(0), Fragment::new(1)]);
    small.max_fragment_id = Some(2);
    let mut idx = sample_index_metadata("stale_idx");
    idx.fragment_bitmap = Some(RoaringBitmap::from_iter([0, 1, 2, 7]));
    let err = Transaction::new(
        small.version,
        Operation::Rewrite {
            groups: vec![RewriteGroup {
                old_fragments: vec![Fragment::new(2)],
                new_fragments: vec![Fragment::new(7)],
            }],
            rewritten_indices: vec![],
            frag_reuse_index: None,
        },
        None,
    )
    .build_manifest(
        Some(&small),
        vec![idx],
        "stale.txn",
        &default_build_config(),
    )
    .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
    assert!(err.to_string().contains("Cannot claim fragment id 7"));
}

/// Proves `prepare_rewrite` + `build_manifest` (with populated `encoded_fragments`)
/// never panics on duplicate-ID parents and `seal_manifest_after_migration` refuses them.
#[rstest]
#[case::pair(&[(0, "a.lance"), (0, "b.lance")], 0, &[0])]
#[case::middle_dup(&[(1, "f1.lance"), (4, "f4a.lance"), (4, "f4b.lance"), (7, "f7.lance")], 4, &[1, 4])]
#[case::middle_untouched(&[(1, "f1.lance"), (4, "f4a.lance"), (4, "f4b.lance"), (7, "f7.lance")], 4, &[1])]
#[case::unsorted_dup(&[(0, "a.lance"), (1, "b.lance"), (0, "c.lance")], 0, &[1])]
#[tokio::test]
async fn test_rewrite_on_duplicate_parent_never_panics_and_seal_refuses(
    #[case] parent_spec: &[(u64, &str)],
    #[case] dup_id: u64,
    #[case] single_copy_old_ids: &[u64],
) {
    let schema = LanceSchema::try_from(&ArrowSchema::new(vec![ArrowField::new(
        "id",
        DataType::Int32,
        false,
    )]))
    .unwrap();
    let mk = |id: u64, file: &str| {
        let mut f = Fragment::new(id).with_physical_rows(5);
        f.add_file(
            file,
            vec![FieldId::from(0)],
            vec![0],
            ConcreteFileVersion::V2_0,
            NonZero::new(512),
        );
        f
    };
    let frags: Vec<Fragment> = parent_spec.iter().map(|&(id, f)| mk(id, f)).collect();
    let mut base = Manifest::new(
        schema,
        Arc::new(frags.clone()),
        DataStorageFormat::new(ConcreteFileVersion::V2_0),
        HashMap::new(),
    );
    base.update_max_fragment_id();
    write_manifest_message(&mut base).await;

    // Listing both copies of `dup_id` fails cleanly with CommitConflict.
    let both: Vec<Fragment> = frags.iter().filter(|f| f.id == dup_id).cloned().collect();
    let err = Transaction::new(
        base.version,
        Operation::Rewrite {
            groups: vec![RewriteGroup {
                old_fragments: both,
                new_fragments: vec![mk(10, "n.lance")],
            }],
            rewritten_indices: vec![],
            frag_reuse_index: None,
        },
        None,
    )
    .build_manifest(Some(&base), vec![], "dup.txn", &default_build_config())
    .unwrap_err();
    assert!(matches!(err, Error::CommitConflict { .. }), "{err:?}");
    assert!(
        err.to_string()
            .contains(&format!("replace fragment id={dup_id} more than once"))
    );

    // Listing unique old IDs builds without panicking and is refused by seal.
    let old_frags: Vec<Fragment> = single_copy_old_ids
        .iter()
        .map(|&id| frags.iter().find(|f| f.id == id).unwrap().clone())
        .collect();
    let op = Operation::Rewrite {
        groups: vec![RewriteGroup {
            old_fragments: old_frags,
            new_fragments: vec![mk(10, "n.lance")],
        }],
        rewritten_indices: vec![],
        frag_reuse_index: None,
    };
    let (mut next, _) = Transaction::new(base.version, op.clone(), None)
        .build_manifest(Some(&base), vec![], "single.txn", &default_build_config())
        .unwrap();
    let seal_err =
        crate::transaction::seal_manifest_after_migration(&base, &mut next, &op).unwrap_err();
    assert!(
        matches!(seal_err, Error::InvalidInput { .. }),
        "{seal_err:?}"
    );
    assert!(
        seal_err
            .to_string()
            .contains(&format!("already contains two fragments with id {dup_id}"))
    );
}

/// Pre-reserved output fragment ID colliding with an untouched live fragment (id 5)
/// is refused by `seal_manifest_after_migration`.
#[test]
fn test_rewrite_prereserved_collides_with_untouched_live_fragment() {
    let mut base = sample_manifest();
    base.fragments = Arc::new(vec![Fragment::new(0), Fragment::new(1), Fragment::new(5)]);
    base.max_fragment_id = Some(5);
    let mut idx = sample_index_metadata("id_idx");
    idx.fragment_bitmap = Some(RoaringBitmap::from_iter([0, 1, 5]));

    let op = Operation::Rewrite {
        groups: vec![RewriteGroup {
            old_fragments: vec![Fragment::new(0), Fragment::new(1)],
            new_fragments: vec![Fragment::new(5)],
        }],
        rewritten_indices: vec![],
        frag_reuse_index: None,
    };
    let (mut next, _) = Transaction::new(base.version, op.clone(), None)
        .build_manifest(
            Some(&base),
            vec![idx],
            "collide.txn",
            &default_build_config(),
        )
        .unwrap();
    assert_eq!(
        next.fragments.iter().map(|f| f.id).collect::<Vec<_>>(),
        vec![5, 5]
    );
    let err = crate::transaction::seal_manifest_after_migration(&base, &mut next, &op).unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
    assert!(
        err.to_string()
            .contains("would produce two fragments with id 5"),
        "{err}"
    );
}

#[tokio::test]
async fn test_rewrite_build_manifest_reuses_encoded_fragments_and_clears_deletion_flag() {
    let schema = LanceSchema::try_from(&ArrowSchema::new(vec![ArrowField::new(
        "id",
        DataType::Int32,
        false,
    )]))
    .unwrap();
    let mk = |id: u64, tombstone: bool, deleted: bool| {
        let mut f = Fragment::new(id).with_physical_rows(4);
        f.add_file(
            format!("f{id}.lance"),
            vec![FieldId::from(0)],
            vec![0],
            ConcreteFileVersion::V2_0,
            NonZero::new(1024),
        );
        if tombstone {
            f.add_file(
                format!("dead{id}.lance"),
                vec![FieldId::TOMBSTONE],
                vec![0],
                ConcreteFileVersion::V2_0,
                NonZero::new(128),
            );
        }
        if deleted {
            f.deletion_file = Some(DeletionFile {
                read_version: 1,
                id: 1,
                file_type: DeletionFileType::Bitmap,
                num_deleted_rows: Some(1),
                base_id: None,
                path: None,
                inline: None,
            });
        }
        f
    };
    let mut base = Manifest::new(
        schema,
        Arc::new(vec![
            mk(0, false, false),
            mk(1, false, true),
            mk(2, true, false),
            mk(3, false, false),
        ]),
        DataStorageFormat::new(ConcreteFileVersion::V2_0),
        HashMap::new(),
    );
    base.reader_feature_flags = crate::feature_flags::FLAG_DELETION_FILES;
    base.writer_feature_flags = crate::feature_flags::FLAG_DELETION_FILES;
    base.update_max_fragment_id();
    write_manifest_message(&mut base).await;

    let (next, _) = Transaction::new(
        base.version,
        Operation::Rewrite {
            groups: vec![RewriteGroup {
                old_fragments: vec![base.fragments[1].clone()],
                new_fragments: vec![mk(4, false, false)],
            }],
            rewritten_indices: vec![],
            frag_reuse_index: None,
        },
        None,
    )
    .build_manifest(Some(&base), vec![], "compact.txn", &default_build_config())
    .unwrap();
    assert_eq!(
        next.fragments.iter().map(|f| f.id).collect::<Vec<_>>(),
        vec![0, 2, 3, 4]
    );
    assert_eq!(cached_fragment_ids(&next), vec![0, 3]);
    assert_eq!(next.fragments[1].files.len(), 1);
    assert_eq!(
        next.reader_feature_flags & crate::feature_flags::FLAG_DELETION_FILES,
        0
    );
    assert_eq!(
        next.writer_feature_flags & crate::feature_flags::FLAG_DELETION_FILES,
        0
    );
}

#[test]
fn test_rewrite_build_manifest_blob_v2_promotion_only_checks_surviving_parent_fragments() {
    let mut blob = ArrowField::new("blob", DataType::LargeBinary, true);
    blob.set_metadata(HashMap::from([(
        lance_arrow::BLOB_META_KEY.into(),
        "true".into(),
    )]));
    let schema = LanceSchema::try_from(&ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        blob,
    ]))
    .unwrap();
    let mk = |id: u64, ver: ConcreteFileVersion| {
        let mut f = Fragment::new(id).with_physical_rows(2);
        f.add_file(
            format!("f{id}.lance"),
            vec![FieldId::from(0), FieldId::from(1)],
            vec![0, 1],
            ver,
            None,
        );
        f
    };
    let (f0_v22, f1_v20, f2_v20) = (
        mk(0, ConcreteFileVersion::V2_2),
        mk(1, ConcreteFileVersion::V2_0),
        mk(2, ConcreteFileVersion::V2_0),
    );
    let mut base = Manifest::new(
        schema,
        Arc::new(vec![f0_v22.clone(), f1_v20.clone()]),
        DataStorageFormat::new(ConcreteFileVersion::V2_0),
        HashMap::new(),
    );
    base.update_max_fragment_id();

    let run = |old: Fragment| {
        Transaction::new(
            base.version,
            Operation::Rewrite {
                groups: vec![RewriteGroup {
                    old_fragments: vec![old],
                    new_fragments: vec![f2_v20.clone()],
                }],
                rewritten_indices: vec![],
                frag_reuse_index: None,
            },
            None,
        )
        .build_manifest(Some(&base), vec![], "blob.txn", &default_build_config())
        .unwrap()
        .0
    };
    assert!(!run(f0_v22).schema.field("blob").unwrap().is_blob_v2());
    assert!(run(f1_v20).schema.field("blob").unwrap().is_blob_v2());
}

#[tokio::test]
async fn test_rewrite_build_manifest_combined_features_parity() {
    let mut blob = ArrowField::new("blob", DataType::LargeBinary, true);
    blob.set_metadata(HashMap::from([(
        lance_arrow::BLOB_META_KEY.into(),
        "true".into(),
    )]));
    let schema = LanceSchema::try_from(&ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        blob,
    ]))
    .unwrap();
    let mk_parent = |id: u64, tombstone: bool| {
        let mut f = Fragment::new(id).with_physical_rows(4);
        f.add_file(
            format!("p{id}.lance"),
            vec![FieldId::from(0), FieldId::from(1)],
            vec![0, 1],
            ConcreteFileVersion::V2_0,
            NonZero::new(1024),
        );
        if tombstone {
            f.add_file(
                format!("d{id}.lance"),
                vec![FieldId::TOMBSTONE],
                vec![0],
                ConcreteFileVersion::V2_0,
                NonZero::new(64),
            );
        }
        f.row_id_meta = Some(RowIdMeta::Inline(
            write_row_ids(&RowIdSequence::from((id * 4)..((id + 1) * 4))).into(),
        ));
        f
    };
    let mut base = Manifest::new(
        schema,
        Arc::new(vec![
            mk_parent(0, false),
            mk_parent(1, false),
            mk_parent(2, true),
            mk_parent(3, false),
        ]),
        DataStorageFormat::new(ConcreteFileVersion::V2_0),
        HashMap::new(),
    );
    base.reader_feature_flags = FLAG_STABLE_ROW_IDS | FLAG_FRAGMENT_REUSE_INDEX;
    base.writer_feature_flags =
        FLAG_STABLE_ROW_IDS | FLAG_FRAGMENT_REUSE_INDEX | FLAG_OBJECT_METADATA;
    base.next_row_id = 16;
    base.clustering = vec![crate::format::ClusteringDefinition {
        id: 2,
        columns: vec![FieldId::from(0)],
        provider: "org.example.cluster".into(),
        version: 1,
    }];
    base.max_clustering_id = 2;
    base.config
        .insert(RANGE_SEGMENTS_CONFIG_KEY.into(), "true".into());
    base.update_max_fragment_id();
    write_manifest_message(&mut base).await;

    let mut old1 = base.fragments[1].clone();
    old1.overlays.push(overlay_with_field(0, 5));
    let mut idx = sample_index_metadata("id_btree_v0");
    idx.fields = vec![FieldId::from(0)];
    idx.index_version = 0;
    idx.dataset_version = 1;
    idx.minor_version = 4;
    idx.fragment_bitmap = Some(RoaringBitmap::from_iter([0, 1, 2, 3]));
    idx.index_details = Some(Arc::new(prost_types::Any {
        type_url: "type.googleapis.com/lance.table.BTreeIndexDetails".into(),
        value: vec![],
    }));

    let mut prev_fri = tagged_entry(&[(&[9], &[0])]);
    prev_fri.dataset_version = 1;
    let mut next_fri = tagged_entry(&[(&[9], &[0]), (&[1], &[5])]);
    next_fri.dataset_version = 2;
    next_fri.clustering_id = Some(2);

    let mut gapped = RowIdSequence::from(4u64..8);
    gapped.extend(RowIdSequence::from(1_000_000u64..1_000_004));
    let orig_bytes = write_row_ids(&gapped);
    let mut new_frag = Fragment::new(5).with_physical_rows(8);
    new_frag.add_file(
        "new.lance",
        vec![FieldId::from(0), FieldId::from(1)],
        vec![0, 1],
        ConcreteFileVersion::V2_2,
        NonZero::new(2048),
    );
    new_frag.row_id_meta = Some(RowIdMeta::Inline(orig_bytes.clone().into()));
    new_frag.clustering_id = Some(2);

    let txn = Transaction::new(
        base.version,
        Operation::Rewrite {
            groups: vec![RewriteGroup {
                old_fragments: vec![old1],
                new_fragments: vec![new_frag],
            }],
            rewritten_indices: vec![],
            frag_reuse_index: None,
        },
        None,
    );
    let assembly = Arc::new(crate::transaction::TaggedRewriteAssembly {
        entry: next_fri.clone(),
        base_entry_version: Some(1),
        reordered_sources: RoaringBitmap::new(),
        undeferrable_segments: vec![],
    });
    let prepared = txn
        .prepare_indices(
            Some(&base),
            vec![idx, prev_fri],
            &default_build_config(),
            None,
            FragReuseUpdate::Rewrite(assembly),
        )
        .unwrap();
    let (next, out_indices) = txn
        .build_manifest_prepared(
            Some(&base),
            prepared,
            "combined.txn",
            &default_build_config(),
            None,
        )
        .unwrap();

    assert_eq!(
        next.fragments.iter().map(|f| f.id).collect::<Vec<_>>(),
        vec![0, 2, 3, 5]
    );
    assert_eq!(cached_fragment_ids(&next), vec![0, 3]);
    assert_eq!(next.fragments[1].files.len(), 1);
    assert!(next.schema.field("blob").unwrap().is_blob_v2());
    assert_ne!(
        next.fragments[3].row_id_meta,
        Some(RowIdMeta::Inline(orig_bytes.into()))
    );
    assert_eq!(LAST_CLUSTERING_VISITS.with(|c| c.get()), 2);
    let out_idx = out_indices
        .iter()
        .find(|i| i.name == "id_btree_v0")
        .unwrap();
    assert_eq!(
        out_idx
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .iter()
            .collect::<Vec<_>>(),
        vec![0, 2, 3]
    );
    assert_eq!(out_idx.minor_version, 0);
    assert!(
        out_indices
            .iter()
            .any(|i| i.name == FRAG_REUSE_INDEX_NAME && i.uuid == next_fri.uuid)
    );
    assert_ne!(next.writer_feature_flags & FLAG_OBJECT_METADATA, 0);
}
