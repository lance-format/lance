// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{collections::HashMap, sync::Arc};

use arrow_array::{
    Array, Int32Array, RecordBatch, RecordBatchIterator, StringArray, cast::AsArray,
    types::UInt64Type,
};
use arrow_schema::{DataType, Field, Schema};
use lance::{
    Dataset, Result,
    dataset::{
        Utf8ViewReader, ViewPrefetch, WriteParams,
        optimize::{CompactionOptions, compact_files},
    },
    index::DatasetIndexExt,
};
use lance_core::{ROW_ADDR, utils::address::RowAddress};
use lance_encoding::constants::{
    COMPRESSION_META_KEY, STRUCTURAL_ENCODING_FULLZIP, STRUCTURAL_ENCODING_META_KEY,
};
use lance_index::{IndexType, scalar::ScalarIndexParams};

fn batch(texts: &[Option<&str>], codec: &str) -> RecordBatch {
    let field = Field::new("text", DataType::Utf8, true).with_metadata(HashMap::from([
        (COMPRESSION_META_KEY.into(), codec.into()),
        (
            STRUCTURAL_ENCODING_META_KEY.into(),
            STRUCTURAL_ENCODING_FULLZIP.into(),
        ),
    ]));
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        field,
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from_iter_values(0..texts.len() as i32)),
            Arc::new(StringArray::from(texts.to_vec())),
        ],
    )
    .unwrap()
}

async fn write(path: &str, batch: RecordBatch) -> Result<Dataset> {
    let schema = batch.schema();
    Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        path,
        Some(WriteParams {
            max_rows_per_file: 4,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
}

fn reader(ds: &Dataset) -> Utf8ViewReader {
    // SAFETY: this test owns an isolated dataset and never mutates files in place.
    unsafe { Utf8ViewReader::try_new(Arc::new(ds.clone()), "text").unwrap() }
}

#[tokio::test]
async fn indexed_sparse_views_retain_the_original_frames_across_compaction() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let long = "Αβγ 日本語 🦀\n".repeat(8192);
    let other = "a different file\n".repeat(4096);
    let texts = [
        Some("short"),
        Some(long.as_str()),
        None,
        Some(""),
        Some(other.as_str()),
        Some("last"),
    ];
    let mut ds = write(dir.path().to_str().unwrap(), batch(&texts, "none")).await?;
    assert_eq!(ds.fragments().len(), 2);
    ds.create_index(
        &["id"],
        IndexType::BTree,
        None,
        &ScalarIndexParams::default(),
        false,
    )
    .await?;
    let mut scan = ds.scan();
    scan.empty_project()?
        .with_row_address()
        .filter("id IN (1, 4)")?;
    let plan = scan.explain_plan(false).await?;
    assert!(plan.contains("ScalarIndex"), "{plan}");
    let candidates = scan.try_into_batch().await?;
    let addresses = candidates
        .column_by_name(ROW_ADDR)
        .unwrap()
        .as_primitive::<UInt64Type>()
        .values();
    let old = reader(&ds);
    let result = old.take(addresses).await?;
    assert_eq!(result.iter().collect::<Vec<_>>(), [texts[1], texts[4]]);
    let again = old.take(&[addresses[0], addresses[0]]).await?;
    assert_eq!(result.value(0).as_ptr(), again.value(1).as_ptr());
    // Each block is a slice of the original encoded page, excluding
    // length prefixes and bytes belonging to unselected rows.
    assert_eq!(result.data_buffers().len(), 2);
    for (i, block) in result.data_buffers().iter().enumerate() {
        assert!(block.ptr_offset() >= 4);
        assert_eq!(block.as_ptr(), result.value(i).as_ptr());
        assert_eq!(block.as_slice(), result.value(i).as_bytes());
    }
    let addresses = [4, 1, 0, 3, 2, 1].map(|i| u64::from(RowAddress::new_from_parts(i / 4, i % 4)));
    let reordered = old.take(&addresses).await?;
    let ordinary = Arc::new(ds.clone())
        .take_by_addresses_builder(&addresses, ds.schema().project(&["text"])?)?
        .execute()
        .await?;
    assert!(
        reordered
            .iter()
            .eq(ordinary.column(0).as_string::<i32>().iter())
    );
    assert!(old.take(&[]).await?.is_empty());
    assert!(
        old.take(&[u64::from(RowAddress::new_from_parts(0, 100))])
            .await
            .is_err()
    );
    ds.delete("id = 1").await?;
    let current = reader(&ds);
    assert_eq!(
        current.take(&addresses).await?.iter().collect::<Vec<_>>(),
        [texts[4], texts[0], texts[3], None]
    );
    assert_eq!(old.take(&addresses).await?.len(), 6);
    compact_files(&mut ds, CompactionOptions::default(), None).await?;
    assert_eq!(ds.fragments().len(), 1);
    let compacted = reader(&ds)
        .take(
            &[0, 1, 2, 3, 4]
                .map(|i| u64::from(RowAddress::new_from_parts(ds.fragments()[0].id as u32, i))),
        )
        .await?;
    assert_eq!(
        compacted.iter().collect::<Vec<_>>(),
        [texts[0], texts[2], texts[3], texts[4], texts[5]]
    );
    drop((old, current, again, reordered, ds));
    assert_eq!(result.value(0), long);
    assert_eq!(result.value(1), other);
    Ok(())
}

#[tokio::test]
async fn remote_and_compressed_pages_use_ordinary_take() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let long = "this is not mapped".repeat(8192);
    let texts = [Some(long.as_str()), None, Some("")];
    for (path, codec) in [
        ("memory://", "none"),
        (dir.path().to_str().unwrap(), "zstd"),
    ] {
        let ds = write(path, batch(&texts, codec)).await?;
        let reader = reader(&ds);
        let result = reader.take(&[2, 0, 1, 0]).await?;
        let raw = reader.take_bytes(&[2, 0, 1, 0]).await?;
        assert_eq!(raw, result.clone().to_binary_view());
        assert_eq!(
            result.iter().collect::<Vec<_>>(),
            [texts[2], texts[0], None, texts[0]]
        );
    }
    Ok(())
}

#[tokio::test]
async fn single_value_tail_does_not_materialize_other_fragments() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let long = "one long file".repeat(4096);
    let tail = "a constant tail".repeat(2048);
    let texts = [
        Some(long.as_str()),
        Some("other"),
        None,
        Some(""),
        Some(tail.as_str()),
    ];
    let ds = write(dir.path().to_str().unwrap(), batch(&texts, "none")).await?;
    let reader = reader(&ds);
    let head = reader.take(&[0]).await?;
    let last = u64::from(RowAddress::new_from_parts(1, 0));
    let mixed = reader.take(&[0, last, last, 0]).await?;
    assert_eq!(
        mixed.iter().collect::<Vec<_>>(),
        [texts[0], texts[4], texts[4], texts[0]]
    );
    assert_eq!(mixed.value(0).as_ptr(), head.value(0).as_ptr());
    assert_eq!(mixed.value(3).as_ptr(), head.value(0).as_ptr());
    Ok(())
}

#[tokio::test]
async fn read_a_utf8_span_from_a_large_mapped_value() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let long = "🦀".repeat(512 * 1024);
    let texts = [Some(long.as_str()), None, Some(""), Some("other")];
    let ds = write(dir.path().to_str().unwrap(), batch(&texts, "none")).await?;
    let reader = reader(&ds);
    let raw = reader
        .take_bytes_with_prefetch(
            &[0, 1, 2, 0],
            ViewPrefetch::Ranges(vec![1024 * 1024..1024 * 1024 + 200, 0..0, 500..600, 0..16]),
        )
        .await?;
    let checked = reader.take(&[0]).await?;
    assert_eq!(raw.value(0).as_ptr(), checked.value(0).as_ptr());
    assert_eq!(raw.value(3).as_ptr(), checked.value(0).as_ptr());
    assert!(raw.is_null(1));
    assert!(raw.value(2).is_empty());
    drop((checked, reader, ds));
    let bytes = raw.value(0);
    let start = 1024 * 1024;
    assert_eq!(
        std::str::from_utf8(&bytes[start..start + 200]),
        Ok(&long[start..start + 200])
    );
    assert!(std::str::from_utf8(&bytes[start + 1..start + 200]).is_err());
    assert!(bytes.get(start..bytes.len() + 1).is_none());
    Ok(())
}

#[tokio::test]
async fn mixed_overlay_batches_duplicate_reads_and_skips_deleted_rows() -> Result<()> {
    use arrow_array::UInt64Array;
    use lance::dataset::transaction::Operation;
    use lance::session::Session;
    let dir = tempfile::tempdir()?;
    let owned = (0..8)
        .map(|i| format!("row {i} {}", "immutable payload ".repeat(4096)))
        .collect::<Vec<_>>();
    let texts = owned.iter().map(|s| Some(s.as_str())).collect::<Vec<_>>();
    let ds = write(dir.path().to_str().unwrap(), batch(&texts, "none")).await?;
    let mut overlay = ds
        .get_fragment(1)
        .unwrap()
        .write_overlay(&ds.schema().project_by_ids(&[1], true))
        .await?;
    let row4 = u64::from(RowAddress::new_from_parts(1, 0));
    let replacement = "replacement immutable payload ".repeat(2048);
    let other = "other replacement payload ".repeat(2048);
    let data = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new(ROW_ADDR, DataType::UInt64, false),
            Field::new("text", DataType::Utf8, true),
        ])),
        vec![
            Arc::new(UInt64Array::from(vec![row4, row4 + 1])),
            Arc::new(StringArray::from(vec![
                replacement.as_str(),
                other.as_str(),
            ])),
        ],
    )?;
    overlay.write_batch(&data).await?;
    let group = overlay.finish().await?.unwrap();
    let version = ds.version().version;
    let mut after = Dataset::commit(
        Arc::new(ds),
        Operation::DataOverlay {
            groups: vec![group],
        },
        Some(version),
        None,
        None,
        Arc::new(Session::default()),
        false,
    )
    .await?;
    let views = reader(&after);
    let warm = views.take(&[0, row4]).await?;
    let store = after.storage(None).await?;
    let addresses = std::iter::repeat_n([0, row4], 64)
        .flatten()
        .collect::<Vec<_>>();
    store.io_stats_incremental();
    let result = views.take(&addresses).await?;
    let mixed = store.io_stats_incremental();
    assert_eq!(result.len(), addresses.len());
    for i in 0..result.len() {
        assert_eq!(
            result.value(i),
            if i % 2 == 0 { &owned[0] } else { &replacement }
        );
    }
    let ordinary = Arc::new(after.clone())
        .take_by_addresses_builder(&addresses, after.schema().project(&["text"])?)?
        .execute()
        .await?;
    assert_eq!(ordinary.num_rows(), addresses.len());
    let batched = store.io_stats_incremental();
    assert!(
        mixed.read_iops <= batched.read_iops * 2 + 4,
        "mixed {} reads / {} bytes; batched {} reads / {} bytes",
        mixed.read_iops,
        mixed.read_bytes,
        batched.read_iops,
        batched.read_bytes
    );
    assert_eq!(result.value(0).as_ptr(), warm.value(0).as_ptr());
    assert_eq!(result.value(1).as_ptr(), result.value(3).as_ptr());
    after.delete("id IN (1, 5)").await?;
    let updated = reader(&after);
    let mixed = updated
        .take_bytes_with_prefetch(
            &[row4 + 1, 0, row4, 1, row4 + 2, 0, row4 + 1, row4],
            ViewPrefetch::Ranges(vec![100..300; 8]),
        )
        .await?;
    let expected = [&owned[0], &replacement, &owned[6], &owned[0], &replacement];
    assert!(mixed.iter().eq(expected.map(|s| Some(s.as_bytes()))));
    assert!(updated.take(&[row4 + 1, 1, row4 + 1]).await?.is_empty());
    Ok(())
}

#[tokio::test]
async fn read_ahead_keeps_request_order_across_windows_and_fallback() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let long = "多言語".repeat(8192);
    let tail = "tail".repeat(256);
    let texts = [
        Some(long.as_str()),
        None,
        Some(""),
        Some("other"),
        Some(tail.as_str()),
    ];
    let ds = write(dir.path().to_str().unwrap(), batch(&texts, "none")).await?;
    let reader = reader(&ds);
    let last = u64::from(RowAddress::new_from_parts(1, 0));
    // Cross a row window with repeated addresses. Only the single-value
    // tail uses the ordinary take path.
    let addresses: Vec<_> = std::iter::repeat_n([last, 3, 2, 1, 0, 0], 800)
        .flatten()
        .collect();
    let baseline = reader
        .take_bytes_with_prefetch(&addresses, ViewPrefetch::Disabled)
        .await?;
    assert_eq!(baseline.len(), addresses.len());
    for (&addr, value) in addresses.iter().zip(baseline.iter()) {
        let expected = if addr == last {
            texts[4]
        } else {
            texts[addr as usize]
        };
        assert_eq!(value, expected.map(str::as_bytes));
    }
    let ranges = addresses
        .iter()
        .map(|&addr| {
            if addr == 0 {
                1024..1400
            } else {
                usize::MAX - 1..usize::MAX
            }
        })
        .collect();
    for hints in [
        ViewPrefetch::Full,
        ViewPrefetch::Ranges(ranges),
        ViewPrefetch::Headers,
    ] {
        let result = reader.take_bytes_with_prefetch(&addresses, hints).await?;
        assert_eq!(result, baseline);
        assert_eq!(result.value(4).as_ptr(), baseline.value(4).as_ptr());
    }
    let err = reader
        .take_bytes_with_prefetch(&addresses, ViewPrefetch::Ranges(Vec::new()))
        .await
        .unwrap_err();
    assert!(matches!(err, lance::Error::InvalidInput { .. }));
    assert!(err.to_string().contains("0 ranges for 4800 addresses"));
    Ok(())
}
