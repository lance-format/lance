// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::feature_flags::{FLAG_DELETION_FILES, FLAG_INLINE_DELETIONS, FLAG_STABLE_ROW_IDS};

fn uniform_ver(rows: u64, version: u64) -> Option<RowDatasetVersionMeta> {
    Some(
        RowDatasetVersionMeta::from_sequence(&RowDatasetVersionSequence::from_uniform_row_count(
            rows, version,
        ))
        .unwrap(),
    )
}

#[test]
fn test_delete_build_manifest_applies_deletion_to_current_fragment() {
    let mut manifest = sample_manifest_with_fragments(0..5);
    manifest.version = 2;
    manifest.reader_feature_flags |= FLAG_STABLE_ROW_IDS;
    manifest.writer_feature_flags |= FLAG_STABLE_ROW_IDS;
    manifest.next_row_id = 500;
    manifest.clustering = vec![crate::format::ClusteringDefinition {
        id: 7,
        columns: vec![FieldId::from(0)],
        provider: "org.example.cluster".into(),
        version: 1,
    }];
    manifest.max_clustering_id = 7;
    for (i, frag) in Arc::make_mut(&mut manifest.fragments)
        .iter_mut()
        .enumerate()
    {
        let start = (i as u64) * 50;
        frag.row_id_meta = Some(RowIdMeta::Inline(
            write_row_ids(&RowIdSequence::from(start..start + 42)).into(),
        ));
    }

    let projected_file =
        DataFile::new_legacy_from_fields("projected.lance", vec![FieldId::from(0)], Some(3));
    let current_row_id_meta = Some(RowIdMeta::Inline(
        write_row_ids(&RowIdSequence::from(100u64..142)).into(),
    ));
    let current_metadata = HashMap::from([("owner".into(), "current-v2".into())]);
    let f2 = &mut Arc::make_mut(&mut manifest.fragments)[2];
    f2.files = vec![projected_file.clone()];
    f2.physical_rows = Some(42);
    f2.overlays = vec![overlay_with_field(0, 2)];
    f2.row_id_meta = current_row_id_meta.clone();
    f2.created_at_version_meta = uniform_ver(42, 1);
    f2.last_updated_at_version_meta = uniform_ver(42, 2);
    f2.clustering_id = Some(7);
    f2.metadata = current_metadata.clone();

    // Delete staged at v1 with stale data files, base_id, physical_rows, overlays,
    // row_id_meta, version metadata, clustering_id, and metadata.
    let deletion_file = DeletionFile {
        read_version: 1,
        id: 10,
        file_type: DeletionFileType::Array,
        num_deleted_rows: Some(1),
        base_id: Some(3),
        path: None,
        inline: None,
    };
    let mut updated2 = Fragment::new(2).with_physical_rows(99);
    updated2.files = vec![
        DataFile::new_legacy_from_fields("projected.lance", vec![FieldId::from(0)], Some(99)),
        DataFile::new_legacy_from_fields("dropped.lance", vec![FieldId::from(1)], None),
    ];
    updated2.row_id_meta = Some(RowIdMeta::Inline(
        write_row_ids(&RowIdSequence::from(900u64..999)).into(),
    ));
    updated2.created_at_version_meta = uniform_ver(99, 99);
    updated2.last_updated_at_version_meta = uniform_ver(99, 99);
    updated2.metadata = HashMap::from([("owner".into(), "stale-v1".into())]);
    updated2.deletion_file = Some(deletion_file.clone());

    let (next, _) = Transaction::new(
        1,
        Operation::Delete {
            updated_fragments: vec![updated2],
            deleted_fragment_ids: vec![1, 3],
            predicate: "id > 0".into(),
        },
        None,
    )
    .build_manifest(Some(&manifest), vec![], "txn", &default_build_config())
    .unwrap();

    assert_eq!(
        next.fragments.iter().map(|f| f.id).collect::<Vec<_>>(),
        vec![0, 2, 4]
    );
    let f2 = next.fragments.iter().find(|f| f.id == 2).unwrap();
    assert_eq!(f2.files, vec![projected_file]);
    assert_eq!(f2.deletion_file, Some(deletion_file));
    assert_eq!(
        (f2.overlays.len(), f2.overlays[0].committed_version),
        (1, 2)
    );
    assert_eq!((f2.physical_rows, f2.clustering_id), (Some(42), Some(7)));
    assert_eq!(
        (&f2.row_id_meta, &f2.metadata),
        (&current_row_id_meta, &current_metadata)
    );
    assert_eq!(
        (
            next.max_field_id().get(),
            next.max_fragment_id,
            next.next_row_id
        ),
        (0, Some(4), 500)
    );
    assert_eq!(created_at_versions(&next, 2), vec![1; 42]);
    assert_eq!(last_updated_at_versions(&next, 2), vec![2; 42]);
    assert_eq!(LAST_CLUSTERING_VISITS.with(|c| c.get()), 0);
}

#[rstest]
#[case::single_deleted_without_stored_max(&[0], None, &[0], Some(0))]
#[case::highest_deleted_without_stored_max(&[0, 1, 2], None, &[2], Some(2))]
#[case::empty_without_stored_max(&[], None, &[], None)]
#[case::stored_max_preserved(&[0, 1], Some(5), &[1], Some(5))]
fn test_delete_build_manifest_preserves_inferred_max_fragment_id_without_stored_max(
    #[case] parent_ids: &[u64],
    #[case] stored_max: Option<u32>,
    #[case] deleted_ids: &[u64],
    #[case] expected_max: Option<u32>,
) {
    let mut base = sample_manifest();
    base.fragments = Arc::new(parent_ids.iter().copied().map(Fragment::new).collect());
    base.max_fragment_id = stored_max;

    let mut from_previous = Manifest::new_from_previous(
        &base,
        base.schema.clone(),
        Arc::new(
            base.fragments
                .iter()
                .filter(|f| !deleted_ids.contains(&f.id))
                .cloned()
                .collect(),
        ),
    );
    from_previous.update_max_fragment_id();
    assert_eq!(from_previous.max_fragment_id, expected_max);

    let (next, _) = Transaction::new(
        base.version,
        Operation::Delete {
            updated_fragments: vec![],
            deleted_fragment_ids: deleted_ids.to_vec(),
            predicate: "true".into(),
        },
        None,
    )
    .build_manifest(Some(&base), vec![], "del.txn", &default_build_config())
    .unwrap();
    assert_eq!(next.max_fragment_id, from_previous.max_fragment_id);
}

#[tokio::test]
async fn test_delete_build_manifest_reuse_encoded_fragments_flags_and_multi_segment_indices() {
    let schema = LanceSchema::try_from(&ArrowSchema::new(vec![ArrowField::new(
        "id",
        DataType::Int32,
        false,
    )]))
    .unwrap();
    let make_frag = |id: u64, tombstone: bool| {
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
                NonZero::new(64),
            );
        }
        f
    };

    let mut base = Manifest::new(
        schema,
        Arc::new(vec![
            make_frag(0, false),
            make_frag(1, false),
            make_frag(2, true),
            make_frag(3, false),
        ]),
        DataStorageFormat::new(ConcreteFileVersion::V2_0),
        HashMap::new(),
    );
    base.update_max_fragment_id();
    write_manifest_message(&mut base).await;
    assert_eq!(cached_fragment_ids(&base), vec![0, 1, 2, 3]);

    let mut seg_a = sample_index_metadata("id_multi");
    seg_a.fields = vec![FieldId::from(0)];
    seg_a.fragment_bitmap = Some(RoaringBitmap::from_iter([3]));
    let mut seg_b = sample_index_metadata("id_multi");
    seg_b.fields = vec![FieldId::from(0)];
    seg_b.fragment_bitmap = Some(RoaringBitmap::from_iter([0, 1, 2]));

    let mut updated1 = Fragment::new(1);
    updated1.deletion_file = Some(DeletionFile {
        read_version: 1,
        id: 1,
        file_type: DeletionFileType::Bitmap,
        num_deleted_rows: Some(1),
        base_id: None,
        path: None,
        inline: Some(bytes::Bytes::from_static(&[1, 2, 3])),
    });
    let (mut v2, v2_indices) = Transaction::new(
        base.version,
        Operation::Delete {
            updated_fragments: vec![updated1],
            deleted_fragment_ids: vec![3],
            predicate: "id >= 4".into(),
        },
        None,
    )
    .build_manifest(
        Some(&base),
        vec![seg_a, seg_b.clone()],
        "del_v2.txn",
        &default_build_config(),
    )
    .unwrap();

    assert_eq!(
        v2.fragments.iter().map(|f| f.id).collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
    assert_eq!(
        (
            cached_fragment_ids(&v2),
            v2.fragments[2].files.len(),
            v2.max_fragment_id
        ),
        (vec![0], 1, Some(3))
    );
    assert_ne!(
        v2.reader_feature_flags & (FLAG_DELETION_FILES | FLAG_INLINE_DELETIONS),
        0
    );
    assert_eq!(
        v2_indices.iter().map(|i| i.uuid).collect::<Vec<_>>(),
        vec![seg_b.uuid]
    );
    assert_eq!(LAST_CLUSTERING_VISITS.with(|c| c.get()), 0);

    write_manifest_message(&mut v2).await;
    let (v3, v3_indices) = Transaction::new(
        v2.version,
        Operation::Delete {
            updated_fragments: vec![],
            deleted_fragment_ids: vec![1],
            predicate: "id >= 4".into(),
        },
        None,
    )
    .build_manifest(Some(&v2), v2_indices, "del_v3.txn", &default_build_config())
    .unwrap();
    assert_eq!(
        v3.fragments.iter().map(|f| f.id).collect::<Vec<_>>(),
        vec![0, 2]
    );
    assert_eq!(
        (
            cached_fragment_ids(&v3),
            v3.max_fragment_id,
            v3_indices.len()
        ),
        (vec![0, 2], Some(3), 1)
    );
    assert_eq!(
        v3.reader_feature_flags & (FLAG_DELETION_FILES | FLAG_INLINE_DELETIONS),
        0
    );
}
