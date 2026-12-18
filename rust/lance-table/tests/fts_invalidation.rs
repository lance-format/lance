// SPDX-License-Identifier: Apache-2.0
use lance_table::format::fts_invalidation::FtsInvalidation;
use lance_table::format::{IndexMetadata, pb};
use proptest::prelude::*;
use roaring::RoaringBitmap;
use std::sync::Arc;
use uuid::Uuid;

#[test]
fn segment_metadata_replacement_preserves_unknown_fields_and_roundtrips() {
    let mut metadata = IndexMetadata::try_from(pb::IndexMetadata {
        uuid: Some((&Uuid::new_v4()).into()),
        name: "fts".to_owned(),
        ..Default::default()
    })
    .unwrap();
    metadata.fragment_bitmap = Some(RoaringBitmap::from_iter([0, 1]));
    // Field 1 (tokenizer) and unknown field 100 must remain byte-identical.
    let original_details = vec![10, 3, b'r', b'a', b'w', 0xa0, 6, 42];
    metadata.index_details = Some(Arc::new(prost_types::Any {
        type_url: "type.googleapis.com/lance.table.InvertedIndexDetails".to_owned(),
        value: original_details.clone(),
    }));
    let mut invalidation = FtsInvalidation::default();
    invalidation.invalidate(0, &RoaringBitmap::from_iter([1]));
    metadata.set_fts_invalidation(&invalidation).unwrap();
    let first = metadata.index_details.clone();
    metadata.set_fts_invalidation(&invalidation).unwrap();
    assert_eq!(
        metadata.index_details, first,
        "replacement must not accumulate fields"
    );
    let reopened = IndexMetadata::try_from(pb::IndexMetadata::from(&metadata)).unwrap();
    assert_eq!(reopened.fts_invalidation().unwrap(), invalidation);
    metadata
        .set_fts_invalidation(&FtsInvalidation::default())
        .unwrap();
    assert_eq!(
        metadata.index_details.as_ref().unwrap().value,
        original_details
    );
    invalidation.invalidate(2, &RoaringBitmap::from_iter([1]));
    assert!(metadata.set_fts_invalidation(&invalidation).is_err());
}

#[test]
fn exact_rows_roundtrip_and_repeated_updates_are_unique() {
    let mut invalidation = FtsInvalidation::default();
    invalidation.invalidate(0, &RoaringBitmap::from_iter([1, 2]));
    invalidation.invalidate(0, &RoaringBitmap::from_iter([2, 3]));
    invalidation.invalidate(1, &RoaringBitmap::from_iter([1]));
    invalidation.invalidate(2, &RoaringBitmap::new());
    assert_eq!(invalidation.len(), 4);
    assert_eq!(invalidation.rows().len(), 2);
    let encoded = invalidation.encode().unwrap();
    assert_eq!(FtsInvalidation::decode(&encoded).unwrap(), invalidation);
    assert_eq!(invalidation.encode().unwrap(), encoded);
    let empty = FtsInvalidation::default();
    assert_eq!(
        FtsInvalidation::decode(&empty.encode().unwrap()).unwrap(),
        empty
    );
}

#[test]
fn invalidation_addresses_reject_missing_fragments_and_out_of_bounds_offsets() {
    let mut fragment = lance_table::format::Fragment::new(2);
    fragment.physical_rows = Some(3);
    let mut invalidation = FtsInvalidation::default();
    invalidation.invalidate(2, &RoaringBitmap::from_iter([2]));
    invalidation
        .validate_addresses(std::slice::from_ref(&fragment), None)
        .unwrap();
    invalidation.invalidate(2, &RoaringBitmap::from_iter([3]));
    let error = invalidation
        .validate_addresses(std::slice::from_ref(&fragment), None)
        .unwrap_err();
    assert!(error.to_string().contains("offset exceeds"), "{error}");
    let error = invalidation.validate_addresses(&[], None).unwrap_err();
    assert!(error.to_string().contains("missing fragment"), "{error}");
}

#[test]
fn tagged_live_masks_roundtrip_without_rewriting_source_provenance() {
    let mut metadata = IndexMetadata::try_from(pb::IndexMetadata {
        uuid: Some((&Uuid::new_v4()).into()),
        name: "fts".to_owned(),
        ..Default::default()
    })
    .unwrap();
    metadata.fragment_bitmap = Some(RoaringBitmap::from_iter([0, 1]));
    metadata.index_details = Some(Arc::new(prost_types::Any {
        type_url: "/lance.table.InvertedIndexDetails".to_owned(),
        value: Vec::new(),
    }));
    let mut mask = FtsInvalidation::default();
    mask.invalidate(2, &RoaringBitmap::from_iter([1, 4]));
    metadata.set_fts_invalidation_after_remap(&mask).unwrap();
    let mut reopened = IndexMetadata::try_from(pb::IndexMetadata::from(&metadata)).unwrap();
    reopened
        .retain_fts_invalidation_live_rows(&RoaringBitmap::from_iter([2]))
        .unwrap();
    assert_eq!(reopened.fts_invalidation().unwrap(), mask);
    assert_eq!(reopened.fragment_bitmap, metadata.fragment_bitmap);
    reopened
        .retain_fts_invalidation_live_rows(&RoaringBitmap::from_iter([3]))
        .unwrap();
    assert!(reopened.fts_invalidation().unwrap().is_empty());
}

#[rstest::rstest]
#[case::ordinary_outside_segment(false, 2, false)]
#[case::tagged_live_destination(true, 2, true)]
#[case::tagged_missing_destination(true, 3, false)]
#[tokio::test]
async fn manifest_reader_validates_mask_address_domain(
    #[case] tagged: bool,
    #[case] mask_fragment: u32,
    #[case] accepted: bool,
) {
    use lance_table::format::{DataStorageFormat, Fragment, Manifest};
    use lance_table::io::commit::{
        CommitHandler, ConditionalPutCommitHandler, ManifestNamingScheme,
        write_manifest_file_to_path,
    };
    let store = lance_io::object_store::ObjectStore::memory();
    let schema = arrow_schema::Schema::new(vec![arrow_schema::Field::new(
        "text",
        arrow_schema::DataType::Utf8,
        true,
    )]);
    let mut manifest = Manifest::new(
        lance_core::datatypes::Schema::try_from(&schema).unwrap(),
        Arc::new(vec![Fragment::new(2)]),
        DataStorageFormat::default(),
        Default::default(),
    );
    let mut metadata = IndexMetadata::try_from(pb::IndexMetadata {
        uuid: Some((&Uuid::new_v4()).into()),
        name: "fts".to_owned(),
        ..Default::default()
    })
    .unwrap();
    metadata.fragment_bitmap = Some(RoaringBitmap::from_iter([0]));
    metadata.index_details = Some(Arc::new(prost_types::Any {
        type_url: "/lance.table.InvertedIndexDetails".to_owned(),
        value: Vec::new(),
    }));
    let mut mask = FtsInvalidation::default();
    mask.invalidate(mask_fragment, &RoaringBitmap::from_iter([1]));
    metadata.set_fts_invalidation_after_remap(&mask).unwrap();
    let mut indices = vec![metadata.clone()];
    manifest.reader_feature_flags |= lance_table::feature_flags::FLAG_FTS_ROW_INVALIDATION;
    manifest.writer_feature_flags |= lance_table::feature_flags::FLAG_FTS_ROW_INVALIDATION;
    if tagged {
        let mut fri = metadata;
        fri.uuid = Uuid::new_v4();
        fri.name = lance_table::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME.to_owned();
        fri.index_version = 1;
        fri.index_details = Some(Arc::new(prost_types::Any {
            type_url: "/lance.table.FragmentReuseIndexDetails".to_owned(),
            value: vec![10, 0],
        }));
        indices.push(fri);
        manifest.reader_feature_flags |= lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX;
        manifest.writer_feature_flags |= lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX;
    }
    let location = ConditionalPutCommitHandler
        .commit(
            &mut manifest,
            Some(indices),
            &object_store::path::Path::from("table"),
            &store,
            write_manifest_file_to_path,
            ManifestNamingScheme::V1,
            None,
        )
        .await
        .unwrap();
    let result =
        lance_table::io::manifest::read_manifest_indexes(&store, &location, &manifest).await;
    if accepted {
        assert_eq!(result.unwrap()[0].fts_invalidation().unwrap(), mask);
    } else {
        let error = result.unwrap_err();
        assert!(
            matches!(error, lance_core::Error::InvalidInput { .. }),
            "{error}"
        );
        assert!(
            error.to_string().contains("outside manifest row coverage"),
            "{error}"
        );
    }
}

#[test]
fn physical_rewrite_cannot_omit_invalidated_segment_metadata() {
    use lance_table::format::Fragment;
    use lance_table::transaction::{FragReuseUpdate, Operation, RewriteGroup, Transaction};

    let mut metadata = IndexMetadata::try_from(pb::IndexMetadata {
        uuid: Some((&Uuid::new_v4()).into()),
        name: "fts".to_owned(),
        ..Default::default()
    })
    .unwrap();
    metadata.fragment_bitmap = Some(RoaringBitmap::from_iter([0]));
    metadata.index_details = Some(Arc::new(prost_types::Any {
        type_url: "type.googleapis.com/lance.table.InvertedIndexDetails".to_owned(),
        value: Vec::new(),
    }));
    let mut mask = FtsInvalidation::default();
    mask.invalidate(0, &RoaringBitmap::from_iter([1]));
    metadata.set_fts_invalidation(&mask).unwrap();
    let transaction = Transaction::new(
        1,
        Operation::Rewrite {
            groups: vec![RewriteGroup {
                old_fragments: vec![Fragment::new(0)],
                new_fragments: vec![Fragment::new(2)],
            }],
            rewritten_indices: Vec::new(),
            frag_reuse_index: None,
        },
        None,
    );
    let result = transaction.prepare_indices(
        None,
        vec![metadata],
        &lance_table::format::ManifestBuildConfig {
            auto_set_feature_flags: true,
            timestamp_nanos: 0,
            use_stable_row_ids: false,
            use_legacy_format: None,
            storage_format: None,
            disable_transaction_file: false,
            migration_next_row_id: None,
            activate_non_reusable_field_ids: false,
            spilled_row_lineage: Default::default(),
        },
        None,
        FragReuseUpdate::default(),
    );
    let error = result.unwrap_err();
    assert!(
        error.to_string().contains("requires remapped metadata"),
        "{error}"
    );
}

#[test]
fn remapping_moves_exact_addresses_and_drops_deleted_rows() {
    let mut invalidation = FtsInvalidation::default();
    invalidation.invalidate(4, &RoaringBitmap::from_iter([1, 3, 7]));
    let mapping = lance_core::utils::row_addr_remap::RowAddrRemap::direct(
        [
            ((4_u64 << 32) | 1, Some((9_u64 << 32) | 2)),
            ((4_u64 << 32) | 3, None),
        ]
        .into(),
    );
    let remapped = invalidation.remap(&mapping);
    assert_eq!(remapped.len(), 2);
    assert_eq!(
        remapped.rows().get(&9).unwrap(),
        &RoaringBitmap::from_iter([2])
    );
    assert_eq!(
        remapped.rows().get(&4).unwrap(),
        &RoaringBitmap::from_iter([7]),
        "an address outside the rewrite map remains unchanged"
    );
}

#[test]
fn malformed_payloads_are_rejected() {
    let mut invalidation = FtsInvalidation::default();
    invalidation.invalidate(7, &RoaringBitmap::from_iter([1, 500]));
    let encoded = invalidation.encode().unwrap();
    for end in 0..encoded.len() {
        assert!(
            FtsInvalidation::decode(&encoded[..end]).is_err(),
            "accepted prefix {end}"
        );
    }
    let mut unknown = encoded.clone();
    unknown[7] = b'2';
    assert!(FtsInvalidation::decode(&unknown).is_err());
    let mut trailing = encoded.clone();
    trailing.push(0);
    assert!(FtsInvalidation::decode(&trailing).is_err());
    let mut excessive = encoded.clone();
    excessive[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(FtsInvalidation::decode(&excessive).is_err());
    let mut duplicate = encoded.clone();
    duplicate[8..12].copy_from_slice(&2_u32.to_le_bytes());
    duplicate.extend_from_slice(&encoded[12..]);
    assert!(FtsInvalidation::decode(&duplicate).is_err());
    let mut excessive_size = encoded.clone();
    excessive_size[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(FtsInvalidation::decode(&excessive_size).is_err());

    let mut empty_bitmap = b"LFTSINV1".to_vec();
    empty_bitmap.extend_from_slice(&1_u32.to_le_bytes());
    empty_bitmap.extend_from_slice(&7_u32.to_le_bytes());
    let mut bitmap = Vec::new();
    RoaringBitmap::new().serialize_into(&mut bitmap).unwrap();
    empty_bitmap.extend_from_slice(&(bitmap.len() as u32).to_le_bytes());
    empty_bitmap.extend_from_slice(&bitmap);
    assert!(FtsInvalidation::decode(&empty_bitmap).is_err());
}

#[test]
fn metadata_scale_roundtrips() {
    let mut measurements = Vec::new();
    for (name, fragments, rows_per_fragment, stride) in [
        ("sparse_many_fragments", 10_000_u32, 1_u32, 1_u32),
        ("dense_million_rows", 100, 10_000, 1),
        ("one_percent_million_rows", 100, 10_000, 100),
        ("ten_percent_million_rows", 100, 10_000, 10),
    ] {
        let mut invalidation = FtsInvalidation::default();
        for fragment in 0..fragments {
            let rows = (0..rows_per_fragment).step_by(stride as usize).collect();
            invalidation.invalidate(fragment, &rows);
        }
        let started = std::time::Instant::now();
        let encoded = invalidation.encode().unwrap();
        let encode_micros = started.elapsed().as_micros();
        let started = std::time::Instant::now();
        let decoded = FtsInvalidation::decode(&encoded).unwrap();
        let decode_micros = started.elapsed().as_micros();
        assert_eq!(decoded, invalidation);
        assert_eq!(
            decoded.len(),
            u64::from(fragments) * u64::from(rows_per_fragment.div_ceil(stride))
        );
        measurements.push(serde_json::json!({
            "case": name,
            "fragments": fragments,
            "invalidated_rows": decoded.len(),
            "serialized_bytes_per_segment": encoded.len(),
            "encode_debug_micros": encode_micros,
            "decode_debug_micros": decode_micros,
        }));
    }
    if let Ok(path) = std::env::var("LANCE_FTS_CODEC_MEASUREMENTS") {
        std::fs::write(path, serde_json::to_vec_pretty(&measurements).unwrap()).unwrap();
    }
}

proptest! {
    #[test]
    fn randomized_rows_roundtrip(
        updates in prop::collection::vec((any::<u32>(), any::<u32>()), 0..200)
    ) {
        let mut invalidation = FtsInvalidation::default();
        let mut expected = std::collections::BTreeSet::new();
        for (fragment, offset) in updates {
            invalidation.invalidate(fragment, &RoaringBitmap::from_iter([offset]));
            expected.insert((fragment, offset));
        }
        prop_assert_eq!(invalidation.len(), expected.len() as u64);
        let encoded = invalidation.encode().unwrap();
        let decoded = FtsInvalidation::decode(&encoded).unwrap();
        prop_assert_eq!(&decoded, &invalidation);
        prop_assert_eq!(decoded.encode().unwrap(), encoded);
    }

    #[test]
    fn arbitrary_payloads_do_not_panic(bytes in prop::collection::vec(any::<u8>(), 0..1024)) {
        if let Ok(decoded) = FtsInvalidation::decode(&bytes) {
            prop_assert_eq!(decoded.encode().unwrap(), bytes);
        }
    }
}
