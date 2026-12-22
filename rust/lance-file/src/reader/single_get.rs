// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Internal single-GET contiguous range reader for exact page-aligned Lance
//! structural files (zero disk format changes, zero new public API).

use std::ops::Range;
use std::sync::Arc;

use arrow_schema::DataType;
use bytes::Bytes;
use futures::FutureExt;
use futures::future::BoxFuture;
use lance_core::datatypes::Schema;
use lance_core::{Error, Result};
use lance_encoding::decoder::{ColumnInfo, PageEncoding};
use lance_encoding::format::metadata::page_layout::Layout;
use lance_encoding::{EncodingsIo, SubmittedIoRequest};

/// Default maximum gap bytes tolerated when coalescing a partition's aligned
/// single-page column buffers into one Range GET.
pub(super) const SINGLE_GET_MAX_WASTE_BYTES: u64 = 64 * 1024;

/// Hard upper bound on a single-GET span so skewed partitions still stream in chunks.
pub(super) const SINGLE_GET_HARD_MAX_SPAN_BYTES: u64 = 16 * 1024 * 1024;

/// Enabled by default; set `LANCE_FILE_SINGLE_GET_RANGE=0` to disable.
pub(super) fn single_get_range_enabled() -> bool {
    match std::env::var("LANCE_FILE_SINGLE_GET_RANGE") {
        Ok(value) => !matches!(
            value.trim(),
            "0" | "false" | "FALSE" | "no" | "NO" | "off" | "OFF"
        ),
        Err(_) => true,
    }
}

/// Returns true only when every projected top-level field maps 1:1 to a single
/// physical column whose page row counts are in top-level row units (flat
/// non-nested types or single-level `FixedSizeList` of a flat non-nested child).
/// Nested types such as `Struct`, `List`, `Map`, `Union`, or
/// `FixedSizeList<Struct, N>` return `false` and fall back to the normal reader.
pub(super) fn is_supported_single_get_schema(
    projected_schema: &Schema,
    column_indices: &[u32],
) -> bool {
    if projected_schema.fields.is_empty() || projected_schema.fields.len() != column_indices.len() {
        return false;
    }
    projected_schema.fields.iter().all(|field| {
        let dt = field.data_type();
        if !dt.is_nested() {
            true
        } else if let DataType::FixedSizeList(inner, _) = dt {
            !inner.data_type().is_nested()
        } else {
            false
        }
    })
}

#[derive(Debug)]
struct IndexedColumnPages {
    /// Sorted start row of each page in this column.
    page_starts: Vec<u64>,
    /// End row (`start + num_rows`) of each page.
    page_ends: Vec<u64>,
    /// Buffer `(offset, size)` pairs for each page.
    page_buffers: Vec<Arc<[(u64, u64)]>>,
}

/// Precomputed per-`CachedProjectionPlan` index enabling `O(cols * log(pages))`
/// page lookup + `O(B log B)` buffer-range sorting for exact single-page range
/// reads. Built once when a projection plan is created and reused across all
/// reads against that plan.
#[derive(Debug)]
pub(super) struct SingleGetIndex {
    file_num_rows: u64,
    columns: Vec<IndexedColumnPages>,
}

impl SingleGetIndex {
    /// Validates eligibility once per projection plan and builds sorted page
    /// offsets for each projected column. Returns `None` if the projection or
    /// any projected column is ineligible (nested schema, column-wide buffers,
    /// `BlobLayout` pages, or `sum(page.num_rows) != file_num_rows`).
    pub(super) fn try_build(
        projected_schema: &Schema,
        column_infos: &[Arc<ColumnInfo>],
        column_indices: &[u32],
        file_num_rows: u64,
    ) -> Option<Self> {
        if file_num_rows == 0 || !is_supported_single_get_schema(projected_schema, column_indices) {
            return None;
        }

        let mut columns = Vec::with_capacity(column_indices.len());
        for &col_idx in column_indices {
            let col = column_infos.get(col_idx as usize)?;
            if col
                .buffer_offsets_and_sizes
                .iter()
                .any(|&(_, size)| size > 0)
            {
                return None;
            }

            let num_pages = col.page_infos.len();
            let mut page_starts = Vec::with_capacity(num_pages);
            let mut page_ends = Vec::with_capacity(num_pages);
            let mut page_buffers = Vec::with_capacity(num_pages);

            let mut row = 0u64;
            for page in col.page_infos.iter() {
                if matches!(
                    &page.encoding,
                    PageEncoding::Structural(layout)
                        if matches!(layout.layout, Some(Layout::BlobLayout(_)))
                ) {
                    return None;
                }
                let page_end = row.checked_add(page.num_rows)?;
                page_starts.push(row);
                page_ends.push(page_end);
                page_buffers.push(page.buffer_offsets_and_sizes.clone());
                row = page_end;
            }

            // Reject any column whose pages count multiplied child rows instead
            // of top-level file rows.
            if row != file_num_rows {
                return None;
            }

            columns.push(IndexedColumnPages {
                page_starts,
                page_ends,
                page_buffers,
            });
        }

        Some(Self {
            file_num_rows,
            columns,
        })
    }

    /// Plans a single contiguous byte span covering `row_range` if and only if
    /// EVERY projected column has **exactly one page** matching
    /// `row_range.start..row_range.end`, total span is `<= max_span_bytes`, and
    /// non-buffer gap waste is `<= max_waste_bytes`.
    ///
    /// Page lookup performs one binary search per column (`O(cols * log(pages))`),
    /// followed by sorting the `B` non-empty buffer ranges from those matched
    /// pages (`O(B log B)`).
    pub(super) fn plan_span(
        &self,
        row_range: Range<u64>,
        max_span_bytes: u64,
        max_waste_bytes: u64,
    ) -> Option<Range<u64>> {
        if row_range.start >= row_range.end
            || row_range.end > self.file_num_rows
            || max_span_bytes == 0
        {
            return None;
        }

        let mut ranges: Vec<(u64, u64)> = Vec::with_capacity(self.columns.len() * 2);
        for col in &self.columns {
            // Strict single-page-per-column match: exactly one page must start at
            // `row_range.start` and end at `row_range.end`.
            let page_idx = col.page_starts.binary_search(&row_range.start).ok()?;
            if col.page_ends[page_idx] != row_range.end {
                return None;
            }
            for &(offset, size) in col.page_buffers[page_idx].iter() {
                if size == 0 {
                    continue;
                }
                let end = offset.checked_add(size)?;
                ranges.push((offset, end));
            }
        }

        if ranges.is_empty() {
            return None;
        }

        ranges.sort_unstable();
        let min_start = ranges[0].0;
        let mut max_end = ranges[0].1;
        let mut unique_useful_bytes = 0u64;
        let mut cur_start = ranges[0].0;
        let mut cur_end = ranges[0].1;
        for &(start, end) in ranges.iter().skip(1) {
            if end > max_end {
                max_end = end;
            }
            if start <= cur_end {
                cur_end = cur_end.max(end);
            } else {
                unique_useful_bytes += cur_end - cur_start;
                cur_start = start;
                cur_end = end;
            }
        }
        unique_useful_bytes += cur_end - cur_start;

        let span = max_end.checked_sub(min_start)?;
        if span == 0 || span > max_span_bytes {
            return None;
        }
        let waste = span.checked_sub(unique_useful_bytes)?;
        if waste > max_waste_bytes {
            return None;
        }
        Some(min_start..max_end)
    }
}

/// In-memory zero-I/O `EncodingsIo` serving sub-ranges from a single already
/// fetched contiguous file slice `[base_offset, base_offset + data.len())`.
///
/// Sub-ranges strictly smaller than the fetched span are detached via
/// `Bytes::copy_from_slice` so small long-lived cached buffers (such as FullZip
/// repetition indexes stored in `LanceCache`) never pin the full multi-column
/// single-GET allocation.
#[derive(Debug)]
pub(super) struct SliceEncodingsIo {
    base_offset: u64,
    data: Bytes,
}

impl SliceEncodingsIo {
    pub(super) fn new(base_offset: u64, data: Bytes) -> Self {
        Self { base_offset, data }
    }

    fn slice_ranges(&self, ranges: &[Range<u64>]) -> Result<Vec<Bytes>> {
        let span_end = self
            .base_offset
            .checked_add(self.data.len() as u64)
            .ok_or_else(|| Error::internal("SliceEncodingsIo base_offset overflow".to_string()))?;
        let mut out = Vec::with_capacity(ranges.len());
        for range in ranges {
            if range.start > range.end {
                return Err(Error::invalid_input(format!(
                    "Invalid read range {}..{}: start is after end",
                    range.start, range.end
                )));
            }
            if range.start == range.end {
                out.push(Bytes::new());
                continue;
            }
            if range.start < self.base_offset || range.end > span_end {
                return Err(Error::internal(format!(
                    "SliceEncodingsIo range {:?} outside fetched span {}..{}",
                    range, self.base_offset, span_end
                )));
            }
            let rel_start = (range.start - self.base_offset) as usize;
            let rel_end = (range.end - self.base_offset) as usize;
            if rel_start == 0 && rel_end == self.data.len() {
                out.push(self.data.clone());
            } else {
                out.push(Bytes::copy_from_slice(&self.data[rel_start..rel_end]));
            }
        }
        Ok(out)
    }
}

impl EncodingsIo for SliceEncodingsIo {
    fn submit_request_or_sync(
        &self,
        ranges: Vec<Range<u64>>,
        _priority: u64,
    ) -> SubmittedIoRequest {
        SubmittedIoRequest::Ready(self.slice_ranges(&ranges), None)
    }

    fn submit_request(
        &self,
        ranges: Vec<Range<u64>>,
        _priority: u64,
    ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
        futures::future::ready(self.slice_ranges(&ranges)).boxed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use arrow_array::{
        ArrayRef, FixedSizeListArray, Int32Array, RecordBatch, StringArray, StructArray,
        UInt64Array,
    };
    use arrow_schema::{Field as ArrowField, Fields as ArrowFields, Schema as ArrowSchema};
    use futures::TryStreamExt;
    use lance_core::cache::LanceCache;
    use lance_core::utils::tempfile::TempStdDir;
    use lance_encoding::decoder::{DecoderPlugins, FilterExpression};
    use lance_encoding::format::metadata::{MiniBlockLayout, PageLayout};
    use lance_encoding::format::pb;
    use lance_io::ReadBatchParams;
    use lance_io::object_store::ObjectStore;
    use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
    use lance_io::utils::CachedFileSize;
    use object_store::path::Path as ObjPath;

    use crate::reader::{FileReader, FileReaderOptions, ProjectedFileReader, ReaderProjection};
    use crate::version::ConcreteFileVersion;
    use crate::writer::FileWriterOptions;

    static ENV_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    fn make_flat_schema(num_cols: usize) -> Schema {
        let fields: Vec<ArrowField> = (0..num_cols)
            .map(|i| ArrowField::new(format!("c{i}"), DataType::UInt64, false))
            .collect();
        Schema::try_from(&ArrowSchema::new(fields)).unwrap()
    }

    fn make_page(num_rows: u64, buffers: &[(u64, u64)]) -> lance_encoding::decoder::PageInfo {
        lance_encoding::decoder::PageInfo {
            num_rows,
            encoding: PageEncoding::Structural(Box::new(PageLayout {
                layout: Some(Layout::MiniBlockLayout(MiniBlockLayout::default())),
            })),
            buffer_offsets_and_sizes: Arc::from(buffers.to_vec()),
            priority: 0,
        }
    }

    fn make_col(index: u32, pages: Vec<lance_encoding::decoder::PageInfo>) -> Arc<ColumnInfo> {
        Arc::new(ColumnInfo::new(
            index,
            Arc::from(pages),
            Vec::new(),
            pb::ColumnEncoding::default(),
        ))
    }

    struct DropTrackedBytes {
        inner: Bytes,
        dropped: Arc<AtomicBool>,
    }

    impl AsRef<[u8]> for DropTrackedBytes {
        fn as_ref(&self) -> &[u8] {
            self.inner.as_ref()
        }
    }

    impl Drop for DropTrackedBytes {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    #[derive(Debug)]
    struct TrackingEncodingsIo {
        inner: Arc<dyn EncodingsIo>,
        submissions: Arc<AtomicUsize>,
        dropped_flags: Arc<std::sync::Mutex<Vec<Arc<AtomicBool>>>>,
    }

    impl EncodingsIo for TrackingEncodingsIo {
        fn submit_request(
            &self,
            ranges: Vec<Range<u64>>,
            priority: u64,
        ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
            self.submissions.fetch_add(1, Ordering::SeqCst);
            let fut = self.inner.submit_request(ranges, priority);
            let dropped_flags = self.dropped_flags.clone();
            async move {
                let bufs = fut.await?;
                let mut wrapped = Vec::with_capacity(bufs.len());
                let mut flags = dropped_flags.lock().unwrap();
                for b in bufs {
                    let flag = Arc::new(AtomicBool::new(false));
                    flags.push(flag.clone());
                    wrapped.push(Bytes::from_owner(DropTrackedBytes {
                        inner: b,
                        dropped: flag,
                    }));
                }
                Ok(wrapped)
            }
            .boxed()
        }
    }

    #[test]
    fn test_single_get_index_exact_colocated() {
        let schema = make_flat_schema(2);
        let cols = vec![
            make_col(
                0,
                vec![make_page(100, &[(0, 800)]), make_page(100, &[(4096, 800)])],
            ),
            make_col(
                1,
                vec![
                    make_page(100, &[(832, 3200)]),
                    make_page(100, &[(4928, 3200)]),
                ],
            ),
        ];
        let index = SingleGetIndex::try_build(&schema, &cols, &[0, 1], 200).unwrap();
        // Partition 0 (rows 0..100): exact single-page match, 32 B gap -> 0..4032.
        assert_eq!(
            index.plan_span(0..100, 16 * 1024 * 1024, 64 * 1024),
            Some(0..4032)
        );
        // Partition 1 (rows 100..200): exact single-page match -> 4096..8128.
        assert_eq!(
            index.plan_span(100..200, 16 * 1024 * 1024, 64 * 1024),
            Some(4096..8128)
        );
        // Multi-page span (0..200) must be rejected under strict single-page-per-column rule.
        assert_eq!(index.plan_span(0..200, 16 * 1024 * 1024, 64 * 1024), None);
    }

    #[test]
    fn test_single_get_index_rejects_multi_partition_page() {
        let schema = make_flat_schema(2);
        let cols = vec![
            make_col(0, vec![make_page(500, &[(0, 4000)])]),
            make_col(1, vec![make_page(500, &[(4096, 64000)])]),
        ];
        let index = SingleGetIndex::try_build(&schema, &cols, &[0, 1], 500).unwrap();
        assert_eq!(index.plan_span(100..200, 16 * 1024 * 1024, 64 * 1024), None);
    }

    #[test]
    fn test_single_get_index_respects_max_span_and_gap() {
        let schema2 = make_flat_schema(2);
        let schema1 = make_flat_schema(1);
        let cols = vec![
            make_col(0, vec![make_page(100, &[(0, 800)])]),
            make_col(1, vec![make_page(100, &[(100_000, 3200)])]),
        ];
        let idx2 = SingleGetIndex::try_build(&schema2, &cols, &[0, 1], 100).unwrap();
        assert_eq!(idx2.plan_span(0..100, 16 * 1024 * 1024, 64 * 1024), None);

        let big = vec![make_col(0, vec![make_page(100, &[(0, 2000)])])];
        let idx1 = SingleGetIndex::try_build(&schema1, &big, &[0], 100).unwrap();
        assert_eq!(idx1.plan_span(0..100, 1024, 64 * 1024), None);
    }

    #[test]
    fn test_slice_encodings_io_detaches_subranges_and_bounds() {
        let dropped = Arc::new(AtomicBool::new(false));
        let tracked = Bytes::from_owner(DropTrackedBytes {
            inner: Bytes::from_static(b"abcdefghij"),
            dropped: dropped.clone(),
        });
        let io = SliceEncodingsIo::new(100, tracked);
        let res = io.slice_ranges(&[102..105, 105..105, 108..110]).unwrap();
        assert_eq!(res[0], Bytes::from_static(b"cde"));
        assert_eq!(res[1], Bytes::new());
        assert_eq!(res[2], Bytes::from_static(b"ij"));
        assert!(io.slice_ranges(&[99..102]).is_err());
        assert!(io.slice_ranges(&[105..111]).is_err());

        // Dropping SliceEncodingsIo must release the large parent allocation even
        // while the sliced sub-range `res` buffers stay alive.
        drop(io);
        assert!(
            dropped.load(Ordering::SeqCst),
            "detached subranges must not pin SliceEncodingsIo's parent allocation"
        );
        assert_eq!(res[0], Bytes::from_static(b"cde"));
    }

    /// Gate 2 regression: v2.2 `FixedSizeList<Struct, 2>` with two 64-top-level-row
    /// (128-child-row) pages must be declined by single-GET and decode all 128
    /// top-level rows cleanly.
    #[tokio::test]
    async fn test_fixed_size_list_struct_two_pages_falls_back_cleanly() {
        let _guard = ENV_LOCK.lock().await;
        let dir = TempStdDir::default();
        let file_path = dir.join("fsl_struct_v22.lance");
        let obj_path = ObjPath::from(file_path.to_str().unwrap());
        let store = Arc::new(ObjectStore::local());

        let struct_fields = ArrowFields::from(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new("b", DataType::Int32, false),
        ]);
        let item_field = Arc::new(ArrowField::new(
            "item",
            DataType::Struct(struct_fields.clone()),
            false,
        ));
        let arrow_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "fsl_struct",
            DataType::FixedSizeList(item_field.clone(), 2),
            false,
        )]));
        let lance_schema = Schema::try_from(arrow_schema.as_ref()).unwrap();

        let make_batch = |start: i32, num_rows: usize| -> RecordBatch {
            let child_len = num_rows * 2;
            let a_vals: Vec<i32> = (0..child_len).map(|i| start + i as i32).collect();
            let b_vals: Vec<i32> = (0..child_len).map(|i| (start + i as i32) * 10).collect();
            let struct_arr = StructArray::new(
                struct_fields.clone(),
                vec![
                    Arc::new(Int32Array::from(a_vals)) as ArrayRef,
                    Arc::new(Int32Array::from(b_vals)) as ArrayRef,
                ],
                None,
            );
            let fsl = FixedSizeListArray::try_new(
                item_field.clone(),
                2,
                Arc::new(struct_arr) as ArrayRef,
                None,
            )
            .unwrap();
            RecordBatch::try_new(arrow_schema.clone(), vec![Arc::new(fsl) as ArrayRef]).unwrap()
        };

        let b0 = make_batch(0, 64);
        let b1 = make_batch(128, 64);

        let writer_io = store.create(&obj_path).await.unwrap();
        let mut writer = crate::versions::create_writer(
            ConcreteFileVersion::V2_2,
            writer_io,
            lance_schema.clone(),
            FileWriterOptions {
                data_cache_bytes: Some(1),
                ..Default::default()
            },
        )
        .unwrap();
        writer.write_batch(&b0).await.unwrap();
        writer.write_batch(&b1).await.unwrap();
        writer.finish().await.unwrap();

        let file_size = store.size(&obj_path).await.unwrap();
        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
        let reader = FileReader::try_open(
            scheduler
                .open_file(&obj_path, &CachedFileSize::new(file_size))
                .await
                .unwrap(),
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        let meta = reader.metadata();
        assert_eq!(meta.num_rows, 128);
        assert!(
            meta.column_metadatas
                .iter()
                .all(|cm| cm.pages.len() == 2 && cm.pages.iter().all(|p| p.length == 128))
        );
        let col_indices: Vec<u32> = (0..meta.column_metadatas.len() as u32).collect();
        assert!(!is_supported_single_get_schema(&lance_schema, &col_indices));

        // SAFETY: Serialized via ENV_LOCK in this test module.
        unsafe {
            std::env::set_var("LANCE_FILE_SINGLE_GET_RANGE", "1");
        }
        let stream = reader
            .read_stream(
                ReadBatchParams::Range(0..128),
                128,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        // SAFETY: Serialized via ENV_LOCK in this test module.
        unsafe {
            std::env::remove_var("LANCE_FILE_SINGLE_GET_RANGE");
        }

        let got = arrow_select::concat::concat_batches(&arrow_schema, &batches).unwrap();
        let expected = arrow_select::concat::concat_batches(&arrow_schema, &[b0, b1]).unwrap();
        assert_eq!(got, expected);
    }

    /// Gate 1 r3 Mandatory Item #2: read a colocated v2.2 file with a flat
    /// variable-width FullZip `Utf8` column through `FileReader` + live
    /// `LanceCache`, assert 1 single-GET submission, drop batches & stream, and
    /// prove via drop observer that the large multi-column allocation HAS been
    /// freed while the FullZip repetition-index cache entry REMAINS LIVE in
    /// `LanceCache`.
    #[tokio::test]
    async fn test_fullzip_cache_does_not_pin_single_get_allocation() {
        let _guard = ENV_LOCK.lock().await;
        let dir = TempStdDir::default();
        let file_path = dir.join("fullzip_utf8_v22.lance");
        let obj_path = ObjPath::from(file_path.to_str().unwrap());
        let store = Arc::new(ObjectStore::local());

        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::UInt64, false),
            ArrowField::new("text", DataType::Utf8, false),
        ]));
        let lance_schema = Schema::try_from(arrow_schema.as_ref()).unwrap();

        // Large (~4 KiB) strings trigger FullZipLayout with a cached repetition index.
        let make_part = |base: u64, rows: usize| -> RecordBatch {
            let ids = UInt64Array::from_iter_values(base..base + rows as u64);
            let texts: Vec<String> = (0..rows)
                .map(|i| format!("row-{}-{}", base + i as u64, "x".repeat(4096)))
                .collect();
            RecordBatch::try_new(
                arrow_schema.clone(),
                vec![
                    Arc::new(ids) as ArrayRef,
                    Arc::new(StringArray::from(texts)) as ArrayRef,
                ],
            )
            .unwrap()
        };

        let p0 = make_part(0, 32);
        let p1 = make_part(32, 32);
        let mut writer = crate::versions::create_writer(
            ConcreteFileVersion::V2_2,
            store.create(&obj_path).await.unwrap(),
            lance_schema.clone(),
            FileWriterOptions::default(),
        )
        .unwrap();
        writer.prepare_for_flush();
        writer.write_batch(&p0).await.unwrap();
        writer.prepare_for_flush();
        writer.write_batch(&p1).await.unwrap();
        writer.finish().await.unwrap();

        let file_size = store.size(&obj_path).await.unwrap();
        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
        let file_cache = LanceCache::with_capacity(64 * 1024 * 1024);
        let reader_options = FileReaderOptions {
            decoder_config: lance_encoding::decoder::DecoderConfig {
                cache_repetition_index: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut reader = FileReader::try_open(
            scheduler
                .open_file(&obj_path, &CachedFileSize::new(file_size))
                .await
                .unwrap(),
            None,
            Arc::<DecoderPlugins>::default(),
            &file_cache,
            reader_options,
        )
        .await
        .unwrap();

        // Verify the `text` column actually uses FullZipLayout with a repetition index!
        let text_col_info = &reader.metadata().column_infos[1];
        assert_eq!(text_col_info.page_infos.len(), 2);
        assert!(
            matches!(
                &text_col_info.page_infos[0].encoding,
                PageEncoding::Structural(layout)
                    if matches!(layout.layout, Some(Layout::FullZipLayout(_)))
            ),
            "expected text column page 0 to use FullZipLayout, got {:?}",
            text_col_info.page_infos[0].encoding
        );

        // Replace core.scheduler with our drop-tracking wrapper after open.
        let submissions = Arc::new(AtomicUsize::new(0));
        let dropped_flags = Arc::new(std::sync::Mutex::new(Vec::<Arc<AtomicBool>>::new()));
        let tracked = Arc::new(TrackingEncodingsIo {
            inner: reader.core.scheduler.clone(),
            submissions: submissions.clone(),
            dropped_flags: dropped_flags.clone(),
        });
        reader.core.scheduler = tracked;

        // Clear any open-time metadata entries so we observe the FullZip cache insert cleanly.
        file_cache.clear().await;
        assert_eq!(file_cache.size().await, 0);
        let rep_index_key = lance_encoding::encodings::logical::primitive::PageDataCacheKey {
            column_index: 1,
            page_index: 0,
            view: lance_encoding::encodings::logical::primitive::PageCacheView::Native,
            target_data_type_tag: format!("{:?}", DataType::Utf8).into(),
        };
        assert!(
            reader
                .core
                .cache
                .get_with_key(&rep_index_key)
                .await
                .is_none(),
            "repetition-index cache entry must not exist before read"
        );

        // SAFETY: Serialized via ENV_LOCK in this test module.
        unsafe {
            std::env::set_var("LANCE_FILE_SINGLE_GET_RANGE", "1");
        }
        {
            let stream = reader
                .read_stream(
                    ReadBatchParams::Range(0..32),
                    32,
                    1,
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap();
            let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
            let got = arrow_select::concat::concat_batches(&arrow_schema, &batches).unwrap();
            assert_eq!(got, p0);
            // Drop `batches` and `stream` at end of scope.
        }
        // SAFETY: Serialized via ENV_LOCK in this test module.
        unsafe {
            std::env::remove_var("LANCE_FILE_SINGLE_GET_RANGE");
        }

        // Single-GET must have issued exactly 1 submission for the whole 2-column partition.
        assert_eq!(
            submissions.load(Ordering::SeqCst),
            1,
            "expected exactly 1 single-GET submission for colocated FullZip partition"
        );
        // The exact FullZip repetition-index `PageDataCacheKey` entry for the `text` column
        // page 0 MUST have been populated and MUST stay live after stream & batches drop.
        let cached_rep_index = reader.core.cache.get_with_key(&rep_index_key).await;
        assert!(
            cached_rep_index.is_some(),
            "expected FullZip repetition-index PageDataCacheKey entry for text col page 0 to remain live"
        );
        // Meanwhile, the large multi-column allocation fetched by the single GET MUST be dropped
        // even while `cached_rep_index` and `reader` stay alive!
        let flags = dropped_flags.lock().unwrap();
        assert_eq!(flags.len(), 1);
        assert!(
            flags[0].load(Ordering::SeqCst),
            "multi-column single-GET allocation was still pinned after stream & batches dropped"
        );
        drop(cached_rep_index);
    }

    /// Gate 1 r1/r2 `#12141` verification: non-first-column projections work
    /// identically across both full metadata and indexed on-demand metadata
    /// (`FileMetadataIndex`), covering both direct and task decode paths, and
    /// v2.0 files fall back cleanly.
    #[tokio::test]
    async fn test_non_first_column_projection_full_and_indexed_metadata() {
        let _guard = ENV_LOCK.lock().await;
        let dir = TempStdDir::default();
        let file_path = dir.join("proj_remap_v22.lance");
        let obj_path = ObjPath::from(file_path.to_str().unwrap());
        let store = Arc::new(ObjectStore::local());

        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("c0", DataType::UInt64, false),
            ArrowField::new("c1", DataType::Int32, false),
            ArrowField::new("c2", DataType::UInt64, false),
        ]));
        let lance_schema = Schema::try_from(arrow_schema.as_ref()).unwrap();

        let make_part = |base: u64, rows: usize| -> RecordBatch {
            RecordBatch::try_new(
                arrow_schema.clone(),
                vec![
                    Arc::new(UInt64Array::from_iter_values(base..base + rows as u64)) as ArrayRef,
                    Arc::new(Int32Array::from_iter_values(
                        (0..rows).map(|i| (base as i32 + i as i32) * 3),
                    )) as ArrayRef,
                    Arc::new(UInt64Array::from_iter_values(
                        (0..rows).map(|i| (base + i as u64) * 100),
                    )) as ArrayRef,
                ],
            )
            .unwrap()
        };

        let p0 = make_part(0, 64);
        let p1 = make_part(64, 64);
        let mut writer = crate::versions::create_writer(
            ConcreteFileVersion::V2_2,
            store.create(&obj_path).await.unwrap(),
            lance_schema.clone(),
            FileWriterOptions::default(),
        )
        .unwrap();
        writer.prepare_for_flush();
        writer.write_batch(&p0).await.unwrap();
        writer.prepare_for_flush();
        writer.write_batch(&p1).await.unwrap();
        writer.finish().await.unwrap();

        // Project ONLY non-first column `c2` (physical column index 2).
        let proj_schema = lance_schema.project(&["c2"]).unwrap();
        let proj = ReaderProjection {
            schema: Arc::new(proj_schema.clone()),
            column_indices: vec![2],
        };
        assert_eq!(proj.column_indices, vec![2]);

        let file_size = store.size(&obj_path).await.unwrap();
        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));

        // 1. Full metadata FileReader (both direct decode batch_size=64 and task decode batch_size=16).
        let full_reader = FileReader::try_open(
            scheduler
                .open_file(&obj_path, &CachedFileSize::new(file_size))
                .await
                .unwrap(),
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        // SAFETY: Serialized via ENV_LOCK in this test module.
        unsafe {
            std::env::set_var("LANCE_FILE_SINGLE_GET_RANGE", "1");
        }
        for batch_size in [64u32, 16u32] {
            let st = full_reader
                .read_stream_projected(
                    ReadBatchParams::Range(64..128),
                    batch_size,
                    2,
                    proj.clone(),
                    FilterExpression::no_filter(),
                )
                .await
                .unwrap();
            let got = arrow_select::concat::concat_batches(
                &Arc::new(ArrowSchema::from(&proj_schema)),
                &st.try_collect::<Vec<_>>().await.unwrap(),
            )
            .unwrap();
            let got_c2 = got
                .column(0)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();
            let expected: Vec<u64> = (64..128).map(|i| i * 100).collect();
            assert_eq!(got_c2.values().as_ref(), expected.as_slice());
        }

        // 2. Indexed on-demand metadata reader (`ProjectedFileReader::try_open`).
        let indexed_reader = ProjectedFileReader::try_open(
            scheduler
                .open_file(&obj_path, &CachedFileSize::new(file_size))
                .await
                .unwrap(),
            Some(proj.clone()),
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        assert!(indexed_reader.metadata_index().is_some());
        for batch_size in [64u32, 16u32] {
            let st = indexed_reader
                .core
                .read_stream_for_projection(
                    ReadBatchParams::Range(0..64),
                    batch_size,
                    2,
                    None,
                    FilterExpression::no_filter(),
                    false,
                )
                .await
                .unwrap();
            let got = arrow_select::concat::concat_batches(
                &Arc::new(ArrowSchema::from(&proj_schema)),
                &st.try_collect::<Vec<_>>().await.unwrap(),
            )
            .unwrap();
            let got_c2 = got
                .column(0)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();
            let expected: Vec<u64> = (0..64).map(|i| i * 100).collect();
            assert_eq!(got_c2.values().as_ref(), expected.as_slice());
        }

        // 3. v2.0 legacy file safely declines single-GET and decodes cleanly.
        let v20_path = ObjPath::from(dir.join("legacy_v20.lance").to_str().unwrap());
        let mut v20_writer = crate::versions::create_writer(
            ConcreteFileVersion::V2_0,
            store.create(&v20_path).await.unwrap(),
            lance_schema.clone(),
            FileWriterOptions::default(),
        )
        .unwrap();
        v20_writer.write_batch(&p0).await.unwrap();
        v20_writer.finish().await.unwrap();
        let v20_size = store.size(&v20_path).await.unwrap();
        let v20_reader = FileReader::try_open(
            scheduler
                .open_file(&v20_path, &CachedFileSize::new(v20_size))
                .await
                .unwrap(),
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();
        let v20_batches: Vec<RecordBatch> = v20_reader
            .read_stream(
                ReadBatchParams::Range(0..64),
                64,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            arrow_select::concat::concat_batches(&arrow_schema, &v20_batches).unwrap(),
            p0
        );
        // SAFETY: Serialized via ENV_LOCK in this test module.
        unsafe {
            std::env::remove_var("LANCE_FILE_SINGLE_GET_RANGE");
        }
    }

    #[test]
    fn test_single_get_index_rejects_blob_column_buffer_and_struct() {
        let flat_schema = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            "a",
            DataType::UInt64,
            false,
        )]))
        .unwrap();

        // 1. BlobLayout page must be rejected.
        let blob_page = lance_encoding::decoder::PageInfo {
            num_rows: 64,
            priority: 0,
            encoding: PageEncoding::Structural(Box::new(PageLayout {
                layout: Some(Layout::BlobLayout(Box::default())),
            })),
            buffer_offsets_and_sizes: Arc::from([(0u64, 512u64)]),
        };
        let blob_col = Arc::new(ColumnInfo::new(
            0,
            Arc::from([blob_page]),
            vec![],
            pb::ColumnEncoding::default(),
        ));
        assert!(SingleGetIndex::try_build(&flat_schema, &[blob_col], &[0], 64).is_none());

        // 2. Column-wide non-empty buffer must be rejected.
        let col_buf_col = Arc::new(ColumnInfo::new(
            0,
            Arc::from([make_page(64, &[(1024, 512)])]),
            vec![(0, 128)],
            pb::ColumnEncoding::default(),
        ));
        assert!(SingleGetIndex::try_build(&flat_schema, &[col_buf_col], &[0], 64).is_none());

        // 3. Nested Struct (including packed struct) must be rejected.
        let struct_schema = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            "s",
            DataType::Struct(ArrowFields::from(vec![
                ArrowField::new("x", DataType::UInt64, false),
                ArrowField::new("y", DataType::UInt64, false),
            ])),
            false,
        )]))
        .unwrap();
        let plain_col = Arc::new(ColumnInfo::new(
            0,
            Arc::from([make_page(64, &[(0, 512)])]),
            vec![],
            pb::ColumnEncoding::default(),
        ));
        assert!(SingleGetIndex::try_build(&struct_schema, &[plain_col], &[0], 64).is_none());
    }

    /// Gate 1 / Gate 2 near-cap footer verification: write an 8-column RQ-shaped
    /// colocated V2_2 file right at the `MAX_COLOCATED_AUX_PAGES = 65_536` cap
    /// (`8_192` partitions x `8` columns = `65_536` pages), verify exact page
    /// count, bounded `file_metadata_size_bytes`, and 1-IOP single-GET read at
    /// the midpoint.
    #[tokio::test]
    async fn test_near_cap_65536_colocated_footer_and_page_count() {
        let _guard = ENV_LOCK.lock().await;
        let dir = TempStdDir::default();
        let file_path = dir.join("near_cap_65536.lance");
        let obj_path = ObjPath::from(file_path.to_str().unwrap());
        let store = Arc::new(ObjectStore::local());

        // 8 storage columns mirroring IVF_RQ's auxiliary.idx layout.
        let fields: Vec<ArrowField> = (0..8)
            .map(|i| ArrowField::new(format!("col_{i}"), DataType::UInt64, false))
            .collect();
        let arrow_schema = Arc::new(ArrowSchema::new(fields));
        let lance_schema = Schema::try_from(arrow_schema.as_ref()).unwrap();

        let num_partitions = 8_192usize;
        let mut writer = crate::versions::create_writer(
            ConcreteFileVersion::V2_2,
            store.create(&obj_path).await.unwrap(),
            lance_schema,
            FileWriterOptions::default(),
        )
        .unwrap();

        for p in 0..num_partitions {
            let base = (p as u64) * 32;
            let cols: Vec<ArrayRef> = (0..8u64)
                .map(|c| Arc::new(UInt64Array::from(vec![base + c, base + c + 1000])) as ArrayRef)
                .collect();
            let batch = RecordBatch::try_new(arrow_schema.clone(), cols).unwrap();
            writer.prepare_for_flush();
            writer.write_batch_deferred(&batch, 4).await.unwrap();
        }
        writer.write_pending().await.unwrap();
        let write_result = writer.finish_with_metadata_size().await.unwrap();

        let meta_bytes = write_result.metadata_size_bytes().get();
        assert_eq!(write_result.summary().num_rows, (num_partitions as u64) * 2);
        // At 65,536 pages (the default-on cap), footer metadata must stay bounded (< 16 MiB).
        assert!(
            meta_bytes > 0 && meta_bytes < 16 * 1024 * 1024,
            "unexpected near-cap metadata_size_bytes={meta_bytes}"
        );

        let file_size = store.size(&obj_path).await.unwrap();
        let sched = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
        let reader = FileReader::try_open(
            sched
                .open_file(&obj_path, &CachedFileSize::new(file_size))
                .await
                .unwrap(),
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
        .unwrap();

        let total_pages: usize = reader
            .metadata()
            .column_metadatas
            .iter()
            .map(|cm| cm.pages.len())
            .sum();
        assert_eq!(total_pages, 65_536);

        let _ = store.io_stats_incremental();
        // SAFETY: Serialized via ENV_LOCK in this test module.
        unsafe {
            std::env::set_var("LANCE_FILE_SINGLE_GET_RANGE", "1");
        }
        let batches: Vec<RecordBatch> = reader
            .read_stream(
                ReadBatchParams::Range(8190..8192),
                2,
                1,
                FilterExpression::no_filter(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let stats = store.io_stats_incremental();
        // SAFETY: Serialized via ENV_LOCK in this test module.
        unsafe {
            std::env::remove_var("LANCE_FILE_SINGLE_GET_RANGE");
        }

        assert_eq!(stats.read_iops, 1);
        assert_eq!(batches.len(), 1);
        let col0 = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        assert_eq!(col0.values().as_ref(), &[4095 * 32, 4095 * 32 + 1000]);
    }
}
