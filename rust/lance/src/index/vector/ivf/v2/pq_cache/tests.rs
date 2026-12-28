// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::{UInt8Array, UInt64Array};
use arrow_schema::{Field, Schema};
use lance_core::cache::{CacheEntry, QuickCacheBackend, QuickCacheShardPolicy};
use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_index::vector::PQ_CODE_COLUMN;
use rstest::rstest;

use super::*;

fn quantizer(bits: u32, dimension: usize, distance: DistanceType) -> ProductQuantizer {
    let values = Float32Array::from_iter_values(
        (0..(1 << bits) * dimension).map(|i| (i % 127) as f32 / 127.0),
    );
    let codebook = FixedSizeListArray::try_new_from_values(values, (dimension / 4) as i32).unwrap();
    ProductQuantizer::new(4, bits, dimension, codebook, distance)
}

fn storage(pq: &ProductQuantizer, rows: usize, transposed: bool) -> ProductQuantizationStorage {
    let width = if pq.num_bits == 4 { 2 } else { 4 };
    let codes = UInt8Array::from_iter_values((0..rows * width).map(|i| (i % 16) as u8));
    let codes = FixedSizeListArray::try_new_from_values(codes, width as i32).unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new(ROW_ID, DataType::UInt64, false),
        Field::new(PQ_CODE_COLUMN, codes.data_type().clone(), false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(UInt64Array::from_iter_values(0..rows as u64)),
            Arc::new(codes),
        ],
    )
    .unwrap();
    let mut metadata = pq.metadata(None);
    metadata.transposed = transposed;
    ProductQuantizationStorage::try_from_batch_with_quantizer(
        batch,
        &Quantizer::Product(pq.clone()),
        &metadata,
        pq.distance_type,
        None,
    )
    .unwrap()
}

#[rstest]
#[case::pq4_l2(4, DistanceType::L2)]
#[case::pq4_dot(4, DistanceType::Dot)]
#[case::pq8_l2(8, DistanceType::L2)]
#[case::pq8_dot(8, DistanceType::Dot)]
fn pq_cache_codec_preserves_storage_and_metadata(
    #[case] bits: u32,
    #[case] distance: DistanceType,
    #[values(false, true)] transposed: bool,
    #[values(0, 19)] rows: usize,
) {
    let pq = quantizer(bits, 32, distance);
    let original = storage(&pq, rows, transposed);
    let data = PqPartitionData::from_entry(PartitionEntry::<FlatIndex, ProductQuantizer>::new(
        FlatIndex::default(),
        original.clone(),
    ))
    .unwrap();
    let size = data.deep_size_of();
    let codec = CacheCodec::from_impl::<PqPartitionData<FlatIndex>>();
    let mut bytes = Vec::new();
    codec
        .serialize(&(Arc::new(data) as CacheEntry), &mut bytes)
        .unwrap();
    let decoded = codec
        .deserialize(&bytes::Bytes::from(bytes))
        .hit()
        .unwrap()
        .downcast::<PqPartitionData<FlatIndex>>()
        .unwrap();
    assert_eq!(decoded.as_ref().deep_size_of(), size);
    let entry = decoded
        .attach::<ProductQuantizer>(
            &pq.metadata(None),
            &Quantizer::Product(pq.clone()),
            distance,
        )
        .unwrap();
    assert!(!entry.cache_whole_partition);
    assert!(entry.storage.metadata().codebook.is_some());
    assert!(entry.storage.metadata().extra_metadata().unwrap().is_some());
    assert_eq!(entry.storage, original);
    assert_eq!(entry.size_bytes(), entry.deep_size_of());
    let rebuilt = ProductQuantizationStorage::try_from_batch(
        entry.storage.batch().clone(),
        entry.storage.metadata(),
        distance,
        None,
    )
    .unwrap();
    assert_eq!(rebuilt, original);
    if rows != 0 {
        let query: ArrayRef = Arc::new(Float32Array::from(vec![0.25; 32]));
        assert_eq!(
            entry
                .storage
                .dist_calculator(query.clone(), 0.0)
                .distance_all(rows),
            original.dist_calculator(query, 0.0).distance_all(rows)
        );
    }
}

#[tokio::test]
async fn pq_cache_weight_does_not_grow_with_codebook_and_survives_quantizer_drop() {
    let backend = Arc::new(QuickCacheBackend::with_shard_policy(
        1 << 20,
        QuickCacheShardPolicy::Single,
    ));
    let cache = LanceCache::with_backend(backend);
    let pq = quantizer(8, 32, DistanceType::L2);
    let weak = Arc::downgrade(pq.codebook.values());
    let original = storage(&pq, 19, false);
    let data = PqPartitionData::from_entry(PartitionEntry::<FlatIndex, ProductQuantizer>::new(
        FlatIndex::default(),
        original,
    ))
    .unwrap();
    let expected = data.deep_size_of();
    cache
        .insert_with_key(&PqPartitionKey::<FlatIndex>::new(0), Arc::new(data))
        .await;
    let larger = quantizer(8, 128, DistanceType::L2);
    let data = PqPartitionData::from_entry(PartitionEntry::<FlatIndex, ProductQuantizer>::new(
        FlatIndex::default(),
        storage(&larger, 19, false),
    ))
    .unwrap();
    assert_eq!(data.deep_size_of(), expected);
    cache
        .insert_with_key(&PqPartitionKey::<FlatIndex>::new(1), Arc::new(data))
        .await;
    assert_eq!(
        cache.size_bytes().await,
        2 * (expected + 2 * std::mem::size_of::<AtomicUsize>() + 16)
    );
    drop(pq);
    assert!(
        weak.upgrade().is_none(),
        "cached partition data must not retain the old codebook"
    );
    let data = cache
        .get_with_key(&PqPartitionKey::<FlatIndex>::new(0))
        .await
        .unwrap();
    let attached = data
        .attach::<ProductQuantizer>(
            &larger.metadata(None),
            &Quantizer::Product(larger.clone()),
            DistanceType::L2,
        )
        .unwrap();
    assert_eq!(attached.storage.codebook(), &larger.codebook);
    assert_eq!(attached.size_bytes(), attached.deep_size_of());
    cache.set_capacity(0).unwrap();
    assert_eq!(cache.size_bytes().await, 0);
    assert_eq!(attached.storage.len(), 19);
}

#[test]
fn pq_cache_codec_rejects_invalid_batch_as_a_miss() {
    let codec = CacheCodec::from_impl::<PqPartitionData<FlatIndex>>();
    let malformed = PqPartitionData {
        index: FlatIndex::default(),
        batch: RecordBatch::try_from_iter(vec![(
            ROW_ID,
            Arc::new(UInt64Array::from(vec![1])) as ArrayRef,
        )])
        .unwrap(),
        index_bytes: OnceLock::new(),
    };
    let mut bytes = Vec::new();
    codec
        .serialize(&(Arc::new(malformed) as CacheEntry), &mut bytes)
        .unwrap();
    assert!(
        codec
            .deserialize(&bytes::Bytes::from(bytes))
            .hit()
            .is_none()
    );
}

#[test]
fn pq_cache_canonicalizes_field_metadata_and_uses_retained_inline_codebook() {
    let pq = quantizer(8, 32, DistanceType::L2);
    let original = storage(&pq, 19, false);
    let metadata = std::collections::HashMap::from([(
        "inline-codebook".to_owned(),
        "do-not-cache".to_owned(),
    )]);
    let codes = original.batch()[PQ_CODE_COLUMN].as_fixed_size_list();
    let codes = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::UInt8, true).with_metadata(metadata.clone())),
        codes.value_length(),
        codes.values().clone(),
        None,
    )
    .unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new(ROW_ID, DataType::UInt64, false).with_metadata(metadata.clone()),
        Field::new(PQ_CODE_COLUMN, codes.data_type().clone(), false).with_metadata(metadata),
    ]));
    let data = PqPartitionData {
        index: FlatIndex::default(),
        batch: RecordBatch::try_new(
            schema,
            vec![original.batch()[ROW_ID].clone(), Arc::new(codes)],
        )
        .unwrap(),
        index_bytes: OnceLock::new(),
    };
    assert!(PqPartitionData::<FlatIndex>::validate_batch(&data.batch).is_err());
    let mut inline = pq.metadata(None);
    inline.codebook = None;
    inline.codebook_tensor = vec![0xff; 1024];
    let attached = data
        .attach::<ProductQuantizer>(&inline, &Quantizer::Product(pq.clone()), DistanceType::L2)
        .unwrap();
    assert_eq!(attached.storage.codebook(), &pq.codebook);
    let data = PqPartitionData::from_entry(attached).unwrap();
    PqPartitionData::<FlatIndex>::validate_batch(&data.batch).unwrap();
    assert!(
        data.batch
            .schema()
            .fields()
            .iter()
            .all(|field| field.metadata().is_empty())
    );
    assert!(
        matches!(data.batch.schema().field_with_name(PQ_CODE_COLUMN).unwrap().data_type(),
        DataType::FixedSizeList(item, _) if item.metadata().is_empty())
    );
}

#[test]
fn pq_cache_codec_rejects_null_addresses_and_codes() {
    let pq = quantizer(8, 32, DistanceType::L2);
    let source = storage(&pq, 19, false);
    let row_ids: ArrayRef = Arc::new(UInt64Array::from(vec![None; 19]));
    let batch = RecordBatch::try_from_iter(vec![
        (ROW_ID, row_ids),
        (PQ_CODE_COLUMN, source.batch()[PQ_CODE_COLUMN].clone()),
    ])
    .unwrap();
    assert!(PqPartitionData::<FlatIndex>::validate_batch(&batch).is_err());
    let codes =
        FixedSizeListArray::try_new_from_values(UInt8Array::from(vec![None; 19 * 4]), 4).unwrap();
    let batch = source
        .batch()
        .replace_column_by_name(PQ_CODE_COLUMN, Arc::new(codes))
        .unwrap();
    assert!(PqPartitionData::<FlatIndex>::validate_batch(&batch).is_err());
}

#[test]
fn pq_cache_preserves_post_remap_transposed_codes() {
    let pq = quantizer(8, 32, DistanceType::L2);
    let original = storage(&pq, 19, false);
    let mapping = RowAddrRemap::direct(
        [(0, Some(100)), (1, None), (5, Some(105))]
            .into_iter()
            .collect(),
    );
    let remapped = original.remap(&mapping).unwrap();
    let data = PqPartitionData::from_entry(PartitionEntry::<FlatIndex, ProductQuantizer>::new(
        FlatIndex::default(),
        remapped.clone(),
    ))
    .unwrap();
    let attached = data
        .attach::<ProductQuantizer>(
            &pq.metadata(None),
            &Quantizer::Product(pq),
            DistanceType::L2,
        )
        .unwrap();
    assert_eq!(attached.storage, remapped);
    assert_eq!(
        attached.storage.row_ids().copied().collect::<Vec<_>>(),
        vec![
            100, 2, 3, 4, 105, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18
        ]
    );
}
