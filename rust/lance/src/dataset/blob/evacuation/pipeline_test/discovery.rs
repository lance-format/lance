// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

#[tokio::test]
async fn evacuation_serializes_reference_lists_at_io_limit_one() {
    let dir = TempStrDir::default();
    build_multi_fragment_sparse_dataset(&dir, std::path::Path::new(dir.as_ref()), 2, false, None)
        .await;
    let probe = PhaseProbe::new(1);
    let mut ds = DatasetBuilder::from_uri(dir.as_ref())
        .with_read_params(ReadParams {
            store_options: Some(ObjectStoreParams {
                io_parallelism: Some(1),
                object_store_wrapper: Some(Arc::new(PhaseProbeWrapper(probe.clone()))),
                ..Default::default()
            }),
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    probe.start();
    let metrics = ds
        .evacuate_blob_packs(PackEvacuationOptions::default())
        .await
        .unwrap();
    assert_eq!(metrics.objects_evacuated, 2);
    assert!(probe.reference_lists.total() >= 2);
    assert_eq!(probe.reference_lists.peak(), 1);
}

#[tokio::test]
async fn evacuation_parallel_matches_serial_parity() {
    let run_case = |io_parallelism: usize| async move {
        let dir = TempStrDir::default();
        let (ds, _) = build_multi_fragment_sparse_dataset(
            &dir,
            std::path::Path::new(dir.as_ref()),
            4,
            true,
            None,
        )
        .await;
        ds.tags().create("pinned", ds.version_id()).await.unwrap();
        // Add two fresh fragments with tied unpinned packs (8 KiB live / 24 KiB dead each)
        // to test `apply_budget` tie-breaking and multi-pack ordering parity.
        let mut a = BlobDescriptorArrayBuilder::for_field(&blob_field("a", true)).unwrap();
        let mut b = BlobDescriptorArrayBuilder::for_field(&blob_field("b", true)).unwrap();
        let mut ids = Vec::new();
        for (frag_idx, (pack_name, seed)) in [("fresh.blob", 0x71_u8), ("fresh_b.blob", 0x72_u8)]
            .into_iter()
            .enumerate()
        {
            let _ = write_sparse_pack(
                std::path::Path::new(dir.as_ref()),
                pack_name,
                32 * 1024,
                seed,
            );
            let uri = format!("_blobs/{pack_name}");
            let base_id = 100 + (frag_idx * 4) as i32;
            ids.extend(base_id..base_id + 4);
            a.push(BlobDescriptor::Inline {
                data: b"inline".to_vec().into(),
            })
            .unwrap();
            a.push_null().unwrap();
            a.push(BlobDescriptor::Managed {
                base_id: None,
                uri: uri.clone(),
                offset: 0,
                size: 4096,
            })
            .unwrap();
            a.push(BlobDescriptor::Managed {
                base_id: None,
                uri: uri.clone(),
                offset: 4096,
                size: 4096,
            })
            .unwrap();
            for idx in 0..4_u64 {
                b.push(BlobDescriptor::Managed {
                    base_id: None,
                    uri: uri.clone(),
                    offset: idx * 2048,
                    size: 2048,
                })
                .unwrap();
            }
        }
        let ids = Arc::new(Int32Array::from(ids)) as ArrayRef;
        let (a_field, a_arr) = a.finish().unwrap().into_parts();
        let (b_field, b_arr) = b.finish().unwrap().into_parts();
        let schema = Arc::new(managed_blob_schema(vec![
            Field::new("id", DataType::Int32, false),
            a_field,
            b_field,
        ]));
        let batch = RecordBatch::try_new(schema.clone(), vec![ids, a_arr, b_arr]).unwrap();
        InsertBuilder::new(&dir)
            .with_params(&WriteParams {
                mode: crate::dataset::WriteMode::Append,
                max_rows_per_file: 4,
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            })
            .execute_stream(RecordBatchIterator::new([Ok(batch)], schema))
            .await
            .unwrap();

        let mut ds = DatasetBuilder::from_uri(dir.as_ref())
            .with_read_params(ReadParams {
                store_options: Some(ObjectStoreParams {
                    io_parallelism: Some(io_parallelism),
                    block_size: Some(64 * 1024),
                    ..Default::default()
                }),
                ..Default::default()
            })
            .load()
            .await
            .unwrap();
        let metrics = ds
            .evacuate_blob_packs(PackEvacuationOptions {
                max_bytes_to_rewrite: Some(12 * 1024),
                ..Default::default()
            })
            .await
            .unwrap();
        let ds = Arc::new(Dataset::open(dir.as_ref()).await.unwrap());
        let a_rows = read_all_blobs(ds.clone(), "a").await;
        let b_rows = read_all_blobs(ds, "b").await;
        (metrics, a_rows, b_rows)
    };

    let (serial_metrics, serial_a, serial_b) = run_case(1).await;
    let (par_metrics, par_a, par_b) = run_case(8).await;
    assert_eq!(par_metrics.objects_evacuated, 1);
    assert_eq!(par_metrics.live_bytes_rewritten, 8 * 1024);
    assert_eq!(par_metrics, serial_metrics);
    assert_eq!(par_a, serial_a);
    assert_eq!(par_b, serial_b);
}

#[tokio::test]
async fn mixed_store_prefetch_shares_primary_budget_with_pack_rotation() {
    let primary = TempStrDir::default();
    let base = TempStrDir::default();
    let base_uri = format!("file://{}", base.as_ref());
    let mut field = blob_field("blob", false);
    let mut metadata = field.metadata().clone();
    metadata.insert(BLOB_PACK_FILE_SIZE_THRESHOLD_META_KEY.into(), "4096".into());
    field = field.with_metadata(metadata);
    let mut values = BlobDescriptorArrayBuilder::for_field(&field).unwrap();
    // A faster registered source expands the read window. Every live range
    // fills a destination pack, so the next range forces a primary PUT.
    for i in 0..8 {
        let name = format!("pack-{i}.blob");
        let (dir, base_id) = if i == 0 {
            (&base, Some(7))
        } else {
            (&primary, None)
        };
        let _ = write_sparse_pack(std::path::Path::new(dir.as_ref()), &name, 8192, i);
        values
            .push(BlobDescriptor::Managed {
                base_id,
                uri: format!("_blobs/{name}"),
                offset: 0,
                size: 4096,
            })
            .unwrap();
    }
    write_dataset(
        &primary,
        vec![values.finish().unwrap().into_parts()],
        WriteParams {
            initial_bases: Some(vec![BasePath::new(7, base_uri.clone(), None, true)]),
            ..Default::default()
        },
    )
    .await;
    let probe = PhaseProbe::new(1);
    let base_probe = PhaseProbe::new(1);
    let mut ds = DatasetBuilder::from_uri(primary.as_ref())
        .with_read_params(ReadParams {
            store_options: Some(ObjectStoreParams {
                io_parallelism: Some(1),
                object_store_wrapper: Some(Arc::new(PhaseProbeWrapper(probe.clone()))),
                ..Default::default()
            }),
            ..Default::default()
        })
        .with_base_store_params(
            &base_uri,
            ObjectStoreParams {
                io_parallelism: Some(4),
                object_store_wrapper: Some(Arc::new(PhaseProbeWrapper(base_probe.clone()))),
                ..Default::default()
            },
        )
        .load()
        .await
        .unwrap();
    probe.start();
    base_probe.start();
    let metrics = ds.evacuate_blob_packs(Default::default()).await.unwrap();
    assert_eq!(metrics.packs_written, 8);
    assert!(base_probe.blob_gets.total() > 0);
    assert!(probe.blob_gets.total() > 0);
    assert!(probe.blob_io.total() > probe.blob_gets.total());
    assert_eq!(probe.blob_io.peak(), 1);
}
