// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{ops::Range, sync::Arc};

use bytes::Bytes;
use futures::{FutureExt, future::BoxFuture};
use lance_core::utils::io_stats::IoStatsRecorder;
use lance_core::{Error, Result, cache::LanceCache, deepsize::DeepSizeOf};
use lance_encoding::{
    EncodingsIo,
    decoder::PageEncoding,
    format::{metadata::page_layout::Layout, pb23::value_plane::Codec},
};
use lance_file::{
    LanceEncodingsIo,
    reader::{CachedFileMetadata, FileReader, FileReaderOptions},
    versions,
};
use lance_io::scheduler::{FileScheduler, ScanScheduler};
use lance_io::storage::Path;

use super::{CurrentIndexReader, IndexReader};

mod point;
pub use point::CoveringPoints;

pub struct CoveringFile {
    pub(super) path: Path,
    pub(super) file: FileScheduler,
    pub(super) scheduler: Arc<ScanScheduler>,
    pub(super) metadata: Arc<CachedFileMetadata>,
}

pub struct ColumnBuffers {
    ranges: Vec<Range<u64>>,
    bytes: usize,
    miniblock_only: bool,
}

impl ColumnBuffers {
    /// The bounded point reader cannot serve any winner from an all-MiniBlock column.
    pub fn miniblock_only(&self) -> bool {
        self.miniblock_only
    }

    pub fn size(&self) -> usize {
        self.bytes
    }
}

impl CoveringFile {
    /// Use independently addressable standard pages for newly written payload
    /// fields. Other producers can use any Lance encoding and retain table fallback.
    pub fn stored_field(name: String, ty: arrow_schema::DataType) -> arrow_schema::Field {
        use lance_encoding::constants::{
            COMPRESSION_META_KEY, DICT_DIVISOR_META_KEY, STRUCTURAL_ENCODING_FULLZIP,
            STRUCTURAL_ENCODING_META_KEY,
        };
        arrow_schema::Field::new(name, ty, true).with_metadata(
            [
                (
                    STRUCTURAL_ENCODING_META_KEY.into(),
                    STRUCTURAL_ENCODING_FULLZIP.into(),
                ),
                (COMPRESSION_META_KEY.into(), "none".into()),
                // A page cannot reach this minimum cardinality; never choose a dictionary.
                (DICT_DIVISOR_META_KEY.into(), u64::MAX.to_string()),
            ]
            .into(),
        )
    }

    pub fn schema(&self) -> &lance_core::datatypes::Schema {
        &self.metadata.file_schema
    }

    pub fn points(&self) -> CoveringPoints {
        CoveringPoints::new(
            self.metadata.clone(),
            Arc::new(LanceEncodingsIo::new(self.file.clone())),
        )
    }

    pub async fn point_reader(&self) -> Result<Arc<dyn IndexReader>> {
        Ok(self
            .reader(Arc::new(LanceEncodingsIo::new(self.file.clone())))
            .await?)
    }

    async fn reader(&self, io: Arc<dyn EncodingsIo>) -> Result<Arc<CurrentIndexReader>> {
        let reader = FileReader::try_open_with_file_metadata(
            io,
            self.path.clone(),
            None,
            Arc::default(),
            self.metadata.clone(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await?;
        Ok(Arc::new(CurrentIndexReader(reader, 0, false, 0)))
    }

    /// Collect only the encoded buffers of this field, independent of compression
    /// ratio. Bound the descriptor count as well as the byte ranges before any I/O.
    pub fn column_buffers(&self, name: &str) -> Result<Option<ColumnBuffers>> {
        let projection = versions::reader_projection_from_column_names(
            self.metadata.version(),
            self.schema(),
            &[name],
        )?;
        let mut ranges = Vec::new();
        let mut bytes = 0usize;
        let mut miniblock_only = true;
        for index in projection.column_indices {
            let column = self
                .metadata
                .column_infos
                .get(index as usize)
                .ok_or_else(|| Error::corrupt_file(self.path.clone(), "missing column metadata"))?;
            miniblock_only &= column.page_infos.iter().all(|page| match &page.encoding {
                PageEncoding::Structural(layout) => {
                    matches!(layout.layout, Some(Layout::MiniBlockLayout(_)))
                }
                PageEncoding::Planar(layout) => matches!(
                    layout
                        .values
                        .as_ref()
                        .and_then(|plane| plane.codec.as_ref()),
                    Some(Codec::Chunked(_))
                ),
                _ => false,
            });
            let buffers = column.buffer_offsets_and_sizes.iter().chain(
                column
                    .page_infos
                    .iter()
                    .flat_map(|p| p.buffer_offsets_and_sizes.iter()),
            );
            for &(start, size) in buffers.filter(|(_, size)| *size > 0) {
                if ranges.len() == 4096 {
                    return Ok(None);
                }
                let end = start
                    .checked_add(size)
                    .filter(|&end| end <= self.metadata.file_size())
                    .ok_or_else(|| {
                        Error::corrupt_file(self.path.clone(), "column buffer outside file")
                    })?;
                let Some(total) = usize::try_from(size)
                    .ok()
                    .and_then(|size| bytes.checked_add(size))
                else {
                    return Ok(None);
                };
                bytes = total;
                ranges.push(start..end);
            }
        }
        ranges.sort_unstable_by_key(|r| r.start);
        if ranges.is_empty() || ranges.windows(2).any(|pair| pair[0].end > pair[1].start) {
            return Ok(None);
        }
        Ok(Some(ColumnBuffers {
            ranges,
            bytes,
            miniblock_only,
        }))
    }

    pub async fn buffer_column(&self, buffers: ColumnBuffers) -> Result<BufferedIndexColumn> {
        let fallback: Arc<dyn EncodingsIo> = Arc::new(LanceEncodingsIo::new(self.file.clone()));
        let io = fallback
            .with_coalesce_gap(0)
            .unwrap_or_else(|| fallback.clone());
        let bytes = io.submit_request(buffers.ranges.clone(), 0).await?;
        let mut ranges = Vec::with_capacity(bytes.len());
        for (range, bytes) in buffers.ranges.into_iter().zip(bytes) {
            if bytes.len() as u64 != range.end - range.start {
                return Err(Error::corrupt_file(
                    self.path.clone(),
                    "short covering column read",
                ));
            }
            // Detach any coalesced or backend-owned allocation before cache weighing.
            ranges.push((range.start, Bytes::copy_from_slice(&bytes)));
        }
        let weight = buffers
            .bytes
            .saturating_add(ranges.capacity() * size_of::<(u64, Bytes)>());
        let io = Arc::new(ColumnIo {
            ranges: Arc::new(ranges),
            io_stats: None,
            // A small-file reader may already own the entire object. Keep only
            // the scheduler so that an unrelated column cannot stay resident.
            scheduler: self.scheduler.clone(),
            path: self.path.clone(),
            file_size: self.metadata.file_size(),
        });
        Ok(BufferedIndexColumn {
            points: CoveringPoints::new(self.metadata.clone(), io.clone()),
            reader: self.reader(io).await?,
            encoded_bytes: buffers.bytes,
            weight,
        })
    }
}

#[derive(Clone, Debug)]
struct ColumnIo {
    ranges: Arc<Vec<(u64, Bytes)>>,
    io_stats: Option<Arc<dyn IoStatsRecorder>>,
    scheduler: Arc<ScanScheduler>,
    path: Path,
    file_size: u64,
}

impl EncodingsIo for ColumnIo {
    fn supports_whole_page_reads(&self) -> bool {
        self.scheduler.supports_whole_page_reads()
    }

    fn max_iop_size(&self) -> Option<u64> {
        Some(self.scheduler.max_iop_size())
    }

    fn scoped_io_stats(&self) -> Option<Arc<dyn IoStatsRecorder>> {
        self.io_stats.clone()
    }

    fn with_io_stats(&self, stats: Arc<dyn IoStatsRecorder>) -> Option<Arc<dyn EncodingsIo>> {
        Some(Arc::new(Self {
            io_stats: Some(stats),
            ..self.clone()
        }))
    }

    fn submit_request(
        &self,
        ranges: Vec<Range<u64>>,
        priority: u64,
    ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
        let mut output = vec![Bytes::new(); ranges.len()];
        let mut missing = Vec::new();
        let mut indices = Vec::new();
        for (index, range) in ranges.into_iter().enumerate() {
            if range.start > range.end || range.end > self.file_size {
                return futures::future::ready(Err(Error::corrupt_file(
                    self.path.clone(),
                    "invalid covering read range",
                )))
                .boxed();
            }
            if range.is_empty() {
                continue;
            }
            let end = self
                .ranges
                .partition_point(|(start, _)| *start <= range.start);
            if let Some((start, data)) = end.checked_sub(1).map(|i| &self.ranges[i])
                && range.end - start <= data.len() as u64
            {
                output[index] =
                    data.slice((range.start - start) as usize..(range.end - start) as usize);
            } else {
                // Indirect encodings can also reference file-global buffers.
                indices.push(index);
                missing.push(range);
            }
        }
        if missing.is_empty() {
            return futures::future::ready(Ok(output)).boxed();
        }
        let scheduler = self.scheduler.clone();
        let path = self.path.clone();
        let io_stats = self.io_stats.clone();
        async move {
            let file = scheduler.open_file_for_ranges(&path).await?;
            let file = match io_stats {
                Some(stats) => file.with_io_stats(stats),
                None => file,
            };
            let values = LanceEncodingsIo::new(file)
                .submit_request(missing, priority)
                .await?;
            for (i, value) in indices.into_iter().zip(values) {
                output[i] = value;
            }
            Ok(output)
        }
        .boxed()
    }
}

pub struct BufferedIndexColumn {
    encoded_bytes: usize,
    points: CoveringPoints,
    reader: Arc<CurrentIndexReader>,
    weight: usize,
}

impl BufferedIndexColumn {
    pub fn encoded_bytes(&self) -> usize {
        self.encoded_bytes
    }

    pub fn points(&self) -> CoveringPoints {
        self.points.clone()
    }

    pub fn reader(&self) -> Arc<dyn IndexReader> {
        self.reader.clone()
    }
}

impl DeepSizeOf for BufferedIndexColumn {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.weight
            .saturating_add(self.reader.0.metadata().deep_size_of_children(context))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
    use lance_io::storage::Storage;

    #[tokio::test]
    async fn column_io_forwards_whole_page_capabilities() {
        for whole_page in [false, true] {
            let store = Arc::new(
                Storage::local()
                    .with_whole_page_reads_for_test(whole_page)
                    .with_max_iop_size_for_test(64 * 1024 * 1024),
            );
            let scheduler = ScanScheduler::new(store, SchedulerConfig::default_for_testing());
            let io = ColumnIo {
                ranges: Arc::new(Vec::new()),
                io_stats: None,
                scheduler,
                path: Path::from("test"),
                file_size: 0,
            };
            assert_eq!(io.supports_whole_page_reads(), whole_page);
            assert_eq!(io.max_iop_size(), Some(64 * 1024 * 1024));
        }
    }
}
