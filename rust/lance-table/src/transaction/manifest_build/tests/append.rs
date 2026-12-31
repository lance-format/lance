// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::feature_flags::Feature;

#[test]
fn append_pre_reserved_existing_id_and_legacy_unsorted_or_duplicate_manifests() {
    let config = default_build_config();

    // 1. Legacy out-of-order manifest with max_fragment_id = None.
    let mut unsorted = sample_manifest();
    unsorted.fragments = Arc::new(vec![Fragment::new(5), Fragment::new(2), Fragment::new(0)]);
    unsorted.max_fragment_id = None;
    let mut idx = sample_index_metadata("id_idx");
    idx.fragment_bitmap = Some(RoaringBitmap::from_iter([0, 2, 3, 5]));

    let (mut next, _) = Transaction::new(
        unsorted.version,
        Operation::Append {
            fragments: vec![Fragment::new(0)],
        },
        None,
    )
    .build_manifest(Some(&unsorted), vec![idx.clone()], "auto.txn", &config)
    .unwrap();
    assert_eq!(
        next.fragments.iter().map(|f| f.id).collect::<Vec<_>>(),
        vec![0, 2, 5, 6]
    );
    assert_eq!(next.max_fragment_id, Some(6));
    crate::transaction::seal_manifest_after_migration(
        &unsorted,
        &mut next,
        &Operation::Append {
            fragments: vec![Fragment::new(0)],
        },
    )
    .unwrap();

    let (mut dup_out, _) = Transaction::new(
        unsorted.version,
        Operation::Append {
            fragments: vec![Fragment::new(2)],
        },
        None,
    )
    .build_manifest(Some(&unsorted), vec![idx.clone()], "dup.txn", &config)
    .unwrap();
    assert_eq!(
        dup_out.fragments.iter().map(|f| f.id).collect::<Vec<_>>(),
        vec![0, 2, 2, 5]
    );
    let seal_err = crate::transaction::seal_manifest_after_migration(
        &unsorted,
        &mut dup_out,
        &Operation::Append {
            fragments: vec![Fragment::new(2)],
        },
    )
    .unwrap_err();
    assert!(
        matches!(seal_err, Error::InvalidInput { .. }),
        "{seal_err:?}"
    );
    assert!(
        seal_err
            .to_string()
            .contains("would produce two fragments with id 2"),
        "{seal_err}"
    );

    let claim_err = Transaction::new(
        unsorted.version,
        Operation::Append {
            fragments: vec![Fragment::new(3)],
        },
        None,
    )
    .build_manifest(Some(&unsorted), vec![idx.clone()], "stale.txn", &config)
    .unwrap_err();
    assert!(
        matches!(claim_err, Error::InvalidInput { .. }),
        "{claim_err:?}"
    );
    assert!(
        claim_err.to_string().contains(&format!(
            "Cannot claim fragment id 3: index id_idx (segment {}) still records \
             coverage for that id. Reserve a fresh fragment id",
            idx.uuid
        )),
        "{claim_err}"
    );

    let (mut reserved_out, _) = Transaction::new(
        unsorted.version,
        Operation::Append {
            fragments: vec![Fragment::new(4)],
        },
        None,
    )
    .build_manifest(Some(&unsorted), vec![idx], "res.txn", &config)
    .unwrap();
    assert_eq!(
        reserved_out
            .fragments
            .iter()
            .map(|f| f.id)
            .collect::<Vec<_>>(),
        vec![0, 2, 4, 5]
    );
    crate::transaction::check_fragment_ids(&reserved_out).unwrap();
    reserved_out.update_max_fragment_id();
    assert_eq!(reserved_out.max_fragment_id, Some(5));

    // 2. Legacy duplicate-fragment manifest preserves build_manifest + seal behavior.
    let mut legacy_dup = sample_manifest();
    legacy_dup.fragments = Arc::new(vec![Fragment::new(0), Fragment::new(2), Fragment::new(2)]);
    legacy_dup.max_fragment_id = None;
    let (mut dup_next, _) = Transaction::new(
        legacy_dup.version,
        Operation::Append {
            fragments: vec![Fragment::new(0)],
        },
        None,
    )
    .build_manifest(Some(&legacy_dup), vec![], "dup_parent.txn", &config)
    .unwrap();
    assert_eq!(
        dup_next.fragments.iter().map(|f| f.id).collect::<Vec<_>>(),
        vec![0, 2, 2, 3]
    );
    let err = crate::transaction::seal_manifest_after_migration(
        &legacy_dup,
        &mut dup_next,
        &Operation::Append {
            fragments: vec![Fragment::new(0)],
        },
    )
    .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
    assert!(
        err.to_string()
            .contains("already contains two fragments with id 2"),
        "{err}"
    );
}

#[test]
fn append_retry_and_rebase_idempotency() {
    let mut f0 = Fragment::new(0).with_physical_rows(2);
    f0.row_id_meta = Some(RowIdMeta::Inline(
        write_row_ids(&RowIdSequence::from(0u64..2)).into(),
    ));
    let mut base_v1 = make_stable_row_id_manifest(vec![f0]);
    base_v1.version = 1;
    base_v1.next_row_id = 100;
    base_v1.update_max_fragment_id();

    let config = ManifestBuildConfig::default().with_timestamp_nanos(42);
    let append_txn = Transaction::new(
        base_v1.version,
        Operation::Append {
            fragments: vec![Fragment::new(0).with_physical_rows(3)],
        },
        None,
    );

    let (attempt_1a, _) = append_txn
        .build_manifest(Some(&base_v1), vec![], "a.txn", &config)
        .unwrap();
    let (attempt_1b, _) = append_txn
        .build_manifest(Some(&base_v1), vec![], "a.txn", &config)
        .unwrap();
    assert_eq!(attempt_1a, attempt_1b);
    assert_eq!(attempt_1a.version, 2);
    assert_eq!(attempt_1a.next_row_id, 103);
    assert_eq!(created_at_versions(&attempt_1a, 1), vec![2, 2, 2]);
    assert_eq!(last_updated_at_versions(&attempt_1a, 1), vec![2, 2, 2]);

    let (base_v2, _) = Transaction::new(
        base_v1.version,
        Operation::Append {
            fragments: vec![Fragment::new(0).with_physical_rows(5)],
        },
        None,
    )
    .build_manifest(Some(&base_v1), vec![], "other.txn", &config)
    .unwrap();
    assert_eq!(base_v2.version, 2);
    assert_eq!(base_v2.max_fragment_id, Some(1));
    assert_eq!(base_v2.next_row_id, 105);

    let (rebased, _) = append_txn
        .build_manifest(Some(&base_v2), vec![], "a.txn", &config)
        .unwrap();
    assert_eq!(rebased.version, 3);
    assert_eq!(
        rebased.fragments.iter().map(|f| f.id).collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
    assert_eq!(rebased.next_row_id, 108);
    let row_ids = match rebased.fragments[2].row_id_meta.as_ref().unwrap() {
        RowIdMeta::Inline(bytes) => read_row_ids(bytes).unwrap().iter().collect::<Vec<_>>(),
        RowIdMeta::Column => panic!("expected inline row ids"),
    };
    assert_eq!(row_ids, vec![105, 106, 107]);
    assert_eq!(created_at_versions(&rebased, 2), vec![3, 3, 3]);
    assert_eq!(last_updated_at_versions(&rebased, 2), vec![3, 3, 3]);
}

#[tokio::test]
async fn test_append_reuse_encoded_fragments_pre_reserved_empty_and_tombstoned_parent() {
    let mut manifest = manifest_with_sized_fragments(0..6);
    Arc::make_mut(&mut manifest.fragments).retain(|f| matches!(f.id, 0 | 1 | 4 | 5));
    manifest.max_fragment_id = Some(5);
    write_manifest_message(&mut manifest).await;
    assert_eq!(cached_fragment_ids(&manifest), vec![0, 1, 4, 5]);

    let next = apply_and_check(
        &manifest,
        Operation::Append {
            fragments: vec![sized_fragment(2), sized_fragment(0)],
        },
        &[0, 1, 4, 5],
    )
    .await;
    assert_eq!(
        next.fragments.iter().map(|f| f.id).collect::<Vec<_>>(),
        vec![0, 1, 2, 4, 5, 6]
    );
    assert_eq!(cached_fragment_ids(&next), vec![0, 1, 2, 4, 5, 6]);

    let empty = apply_and_check(
        &next,
        Operation::Append { fragments: vec![] },
        &[0, 1, 2, 4, 5, 6],
    )
    .await;
    assert_eq!(cached_fragment_ids(&empty), vec![0, 1, 2, 4, 5, 6]);

    let mut with_tombstone = manifest_with_sized_fragments(0..3);
    let mut frags = with_tombstone.fragments.as_ref().clone();
    frags[1].files[1].fields = vec![-2].into();
    with_tombstone.fragments = Arc::new(frags);
    write_manifest_message(&mut with_tombstone).await;
    assert_eq!(cached_fragment_ids(&with_tombstone), vec![0, 1, 2]);

    let cleaned = apply_and_check(
        &with_tombstone,
        Operation::Append {
            fragments: vec![sized_fragment(0)],
        },
        &[0, 2],
    )
    .await;
    assert_eq!(cleaned.fragments[1].files.len(), 1);
    assert_eq!(
        cleaned.fragments.iter().map(|f| f.id).collect::<Vec<_>>(),
        vec![0, 1, 2, 3]
    );
}

#[test]
fn append_row_id_error_precedence_and_manual_feature_flags_parity() {
    let base = sample_manifest();
    let mut aliased_idx = sample_index_metadata("btree_idx");
    aliased_idx.index_version = 0;
    aliased_idx.index_details = Some(Arc::new(prost_types::Any {
        type_url: "type.googleapis.com/lance.table.BTreeIndexDetails".to_string(),
        value: Vec::new(),
    }));
    aliased_idx.local_fragment_aliases = BTreeMap::from([(0, 0)]);

    let mut frag_with_ids = Fragment::new(0).with_physical_rows(2);
    frag_with_ids.row_id_meta = Some(RowIdMeta::Inline(
        write_row_ids(&RowIdSequence::from(0u64..2)).into(),
    ));
    let err = Transaction::new(
        base.version,
        Operation::Append {
            fragments: vec![frag_with_ids],
        },
        None,
    )
    .build_manifest(
        Some(&base),
        vec![aliased_idx.clone()],
        "txn",
        &default_build_config(),
    )
    .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
    assert!(
        err.to_string().contains("All fragments must have row ids"),
        "{err}"
    );

    let mut f0 = Fragment::new(0).with_physical_rows(2);
    f0.row_id_meta = Some(RowIdMeta::Inline(
        write_row_ids(&RowIdSequence::from(0u64..2)).into(),
    ));
    let mut stable_base = make_stable_row_id_manifest(vec![f0]);
    *stable_base.reader_feature_word_mut() = Feature::StableRowIds.mask();
    *stable_base.writer_feature_word_mut() = Feature::StableRowIds.mask();
    stable_base.update_max_fragment_id();

    let mut row_addr_idx = sample_index_metadata("row_addr_idx");
    row_addr_idx.index_version = 1;
    row_addr_idx.index_details = Some(Arc::new(prost_types::Any {
        type_url: "type.googleapis.com/lance.table.BTreeIndexDetails".to_string(),
        value: Vec::new(),
    }));
    assert!(row_addr_idx.results_are_row_addrs());
    let (manual_manifest, _) = Transaction::new(
        stable_base.version,
        Operation::Append {
            fragments: vec![Fragment::new(0).with_physical_rows(2)],
        },
        None,
    )
    .build_manifest(
        Some(&stable_base),
        vec![row_addr_idx, aliased_idx],
        "txn",
        &default_build_config().with_auto_set_feature_flags(false),
    )
    .unwrap();
    assert_eq!(
        manual_manifest.reader_feature_word() & Feature::StableRowIds.mask(),
        0
    );
    assert_eq!(
        manual_manifest.writer_feature_word() & Feature::RowAddrIndices.mask(),
        0
    );
    assert_ne!(
        manual_manifest.reader_feature_word() & Feature::LocalFragmentAliases.mask(),
        0
    );
    assert_ne!(
        manual_manifest.writer_feature_word() & Feature::LocalFragmentAliases.mask(),
        0
    );
}

#[tokio::test]
async fn append_combined_indices_blob_v2_range_segments_clustering_and_cache() {
    let mut blob_field = ArrowField::new("blob", DataType::LargeBinary, true);
    blob_field.set_metadata(HashMap::from([(
        lance_arrow::BLOB_META_KEY.to_string(),
        "true".to_string(),
    )]));
    let arrow_schema = ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        blob_field,
    ]);
    let schema = LanceSchema::try_from(&arrow_schema).unwrap();

    let make_parent_frag = |id: u64, with_tombstone: bool| {
        let mut f = Fragment::new(id).with_physical_rows(4);
        f.add_file(
            format!("p{id}.lance"),
            vec![0, 1],
            vec![0, 1],
            ConcreteFileVersion::V2_0,
            NonZero::new(1000 + id),
        );
        if with_tombstone {
            f.add_file(
                format!("p{id}_dead.lance"),
                vec![-2],
                vec![0],
                ConcreteFileVersion::V2_0,
                NonZero::new(500),
            );
        }
        f.row_id_meta = Some(RowIdMeta::Inline(
            write_row_ids(&RowIdSequence::from(id * 4..id * 4 + 4)).into(),
        ));
        f
    };

    let mut base = Manifest::new(
        schema,
        Arc::new(vec![
            make_parent_frag(0, false),
            make_parent_frag(1, true),
            make_parent_frag(2, false),
        ]),
        DataStorageFormat::new(ConcreteFileVersion::V2_0),
        HashMap::new(),
    );
    *base.reader_feature_word_mut() =
        Feature::StableRowIds.mask() | Feature::FragmentReuseIndex.mask();
    *base.writer_feature_word_mut() = Feature::StableRowIds.mask()
        | Feature::FragmentReuseIndex.mask()
        | Feature::ObjectMetadata.mask();
    base.next_row_id = 12;
    base.clustering = vec![crate::format::ClusteringDefinition {
        id: 2,
        columns: vec![0],
        provider: "org.example.cluster".into(),
        version: 1,
    }];
    base.max_clustering_id = 2;
    base.config
        .insert(RANGE_SEGMENTS_CONFIG_KEY.to_string(), "true".to_string());
    base.update_max_fragment_id();
    write_manifest_message(&mut base).await;
    assert_eq!(cached_fragment_ids(&base), vec![0, 1, 2]);

    let mut covering_idx = sample_index_metadata("cov_idx");
    covering_idx.fields = vec![0, 1];
    covering_idx.covering_fields = vec![1];
    covering_idx.minor_version = 3;

    let mut row_addr_idx = sample_index_metadata("btree_v1");
    row_addr_idx.index_version = 1;
    row_addr_idx.index_details = Some(Arc::new(prost_types::Any {
        type_url: "type.googleapis.com/lance.table.BTreeIndexDetails".to_string(),
        value: Vec::new(),
    }));
    row_addr_idx.minor_version = 5;
    assert!(row_addr_idx.results_are_row_addrs());

    let fri = tagged_entry(&[(&[9], &[0])]);

    let mut gapped = RowIdSequence::from(12u64..16);
    gapped.extend(RowIdSequence::from(1_000_000u64..1_000_004));
    let original_row_id_bytes = write_row_ids(&gapped);

    let mut new_frag = Fragment::new(0).with_physical_rows(8);
    new_frag.add_file(
        "new_blob22.lance",
        vec![0, 1],
        vec![0, 1],
        ConcreteFileVersion::V2_2,
        NonZero::new(2048),
    );
    new_frag.row_id_meta = Some(RowIdMeta::Inline(original_row_id_bytes.clone().into()));
    new_frag.clustering_id = Some(2);

    let txn = Transaction::new(
        base.version,
        Operation::Append {
            fragments: vec![new_frag],
        },
        None,
    );
    let (next, out_indices) = txn
        .build_manifest(
            Some(&base),
            vec![covering_idx, row_addr_idx, fri],
            "combined.txn",
            &default_build_config(),
        )
        .unwrap();

    assert_eq!(next.version, 2);
    assert_eq!(next.max_fragment_id, Some(3));
    assert_eq!(
        next.fragments.iter().map(|f| f.id).collect::<Vec<_>>(),
        vec![0, 1, 2, 3]
    );
    assert_eq!(cached_fragment_ids(&next), vec![0, 2]);
    assert_eq!(next.fragments[1].files.len(), 1);
    assert!(next.schema.field("blob").unwrap().is_blob_v2());
    assert_ne!(
        next.fragments[3].row_id_meta,
        Some(RowIdMeta::Inline(original_row_id_bytes.into()))
    );
    assert_eq!(LAST_CLUSTERING_VISITS.with(|cell| cell.get()), 1);
    assert!(out_indices.iter().all(|idx| idx.minor_version == 0));
    for flag in [
        Feature::StableRowIds.mask(),
        Feature::CoveredIndexMetadata.mask(),
        Feature::FragmentReuseIndex.mask(),
    ] {
        assert_ne!(
            next.reader_feature_word() & flag,
            0,
            "reader flag {flag:#x}"
        );
        assert_ne!(
            next.writer_feature_word() & flag,
            0,
            "writer flag {flag:#x}"
        );
    }
    assert_ne!(
        next.writer_feature_word() & Feature::RowAddrIndices.mask(),
        0
    );
    assert_ne!(
        next.writer_feature_word() & Feature::ObjectMetadata.mask(),
        0
    );
}
