// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{num::NonZero, sync::Arc};

use arrow_array::{ArrayRef, RecordBatch};
use bytes::Bytes;
use lance_core::{Error, Result, datatypes::Schema};
use lance_encoding::decoder::{ColumnInfo, PageEncoding};
use lance_io::spill::SpillStore;
use lance_io::storage::Path;
use lance_io::storage::Storage;
use prost::Message;
use prost_types::Any;

use crate::{format::pbfile, versions};

mod field_types;
mod page_metadata;
mod resources;
pub use resources::{EncodingResources, ResourceFileWriter};
pub(crate) mod structural;

pub(crate) use field_types::ExpectedTypes;
pub use field_types::FieldTypeMismatch;

/// Page buffers in current Lance files are aligned to 64 bytes.
pub(crate) const PAGE_BUFFER_ALIGNMENT: usize =
    lance_encoding::encoder::DEFAULT_PAGE_BUFFER_ALIGNMENT as usize;
pub(crate) const ENV_LANCE_FILE_WRITER_MAX_PAGE_BYTES: &str = "LANCE_FILE_WRITER_MAX_PAGE_BYTES";
pub(crate) const MAX_PAGE_BYTES: usize = 32 * 1024 * 1024;

pub(crate) fn parse_max_page_bytes(raw: &str) -> u64 {
    lance_core::utils::parse::parse_env_int(ENV_LANCE_FILE_WRITER_MAX_PAGE_BYTES, raw, 1)
        .unwrap_or_else(|error| {
            log::warn!("{error}, using default");
            MAX_PAGE_BYTES as u64
        })
}

/// Page size limit a file writer uses when [`FileWriterOptions::max_page_bytes`] is unset.
///
/// Reads `LANCE_FILE_WRITER_MAX_PAGE_BYTES`. An unset, unparsable, or zero value gives 32 MiB.
///
/// ```
/// use lance_file::writer::{FileWriterOptions, read_env_max_page_bytes};
///
/// // Cap pages at 1 MiB without raising a smaller configured default.
/// let options = FileWriterOptions {
///     max_page_bytes: Some(read_env_max_page_bytes().min(1024 * 1024)),
///     ..Default::default()
/// };
/// assert!(options.max_page_bytes.unwrap() <= 1024 * 1024);
/// ```
pub fn read_env_max_page_bytes() -> u64 {
    std::env::var(ENV_LANCE_FILE_WRITER_MAX_PAGE_BYTES)
        .map(|value| parse_max_page_bytes(&value))
        .unwrap_or(MAX_PAGE_BYTES as u64)
}

/// Summary of a completed Lance file write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileWriteSummary {
    /// The number of rows written to the file.
    pub num_rows: u64,
    /// The final size of the file in bytes.
    pub size_bytes: u64,
}

/// Result of a completed current-format Lance file write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileWriteResult {
    summary: FileWriteSummary,
    metadata_size_bytes: NonZero<u64>,
}

impl FileWriteResult {
    /// Return the row count and total file size.
    pub fn summary(&self) -> FileWriteSummary {
        self.summary
    }

    /// Return the exact number of bytes from the file descriptor through EOF.
    pub fn metadata_size_bytes(&self) -> NonZero<u64> {
        self.metadata_size_bytes
    }

    pub(crate) fn try_new(summary: FileWriteSummary, metadata_start: u64) -> Result<Self> {
        let metadata_size_bytes = summary
            .size_bytes
            .checked_sub(metadata_start)
            .and_then(NonZero::new)
            .ok_or_else(|| {
                Error::internal(format!(
                    "invalid metadata suffix: metadata_start={metadata_start}, file_size={}",
                    summary.size_bytes
                ))
            })?;
        Ok(Self {
            summary,
            metadata_size_bytes,
        })
    }
}

/// Runtime options shared by all current-format writers.
///
/// These options control buffering and execution only. Select the file grammar
/// by constructing a writer under [`crate::versions`].
#[derive(Debug, Clone, Default)]
pub struct FileWriterOptions {
    /// How many bytes to use for buffering column data.
    ///
    /// This is an aggregate budget divided evenly across the cache-owning field
    /// encoders, including encoders nested inside structs, lists, and maps.
    /// The default is 8 MiB per cache owner.
    pub data_cache_bytes: Option<u64>,
    /// Best-effort target page size in bytes. The 2.0 writer estimates page count
    /// from the in-memory Arrow buffer size when flushing a single array. In 2.1 and
    /// later, this option plans splits by uncompressed value bytes for eligible wide
    /// variable-width values only.
    pub max_page_bytes: Option<u64>,
    /// Keep input arrays instead of copying buffered slices.
    ///
    /// Do not enable this for arrays arriving through the Arrow C data
    /// interface because a small child array can keep an entire batch alive.
    pub keep_original_array: Option<bool>,
}

impl FileWriterOptions {
    pub(crate) fn validate(&self) -> Result<()> {
        if self.max_page_bytes == Some(0) {
            return Err(Error::invalid_input(
                "max_page_bytes must be greater than 0, got 0",
            ));
        }
        Ok(())
    }
}

/// A type-erased current-format file writer.
///
/// This enum exists for callers that select a concrete file version at
/// runtime. Each variant owns the complete implementation for exactly one file
/// grammar; this type only forwards operations without adding format policy.
pub enum FileWriter {
    V2_0(Box<versions::v2_0::Writer>),
    V2_1(Box<versions::v2_1::Writer>),
    V2_2(Box<versions::v2_2::Writer>),
    V2_3(Box<versions::v2_3::Writer>),
}

fn encode_any_envelope<M: prost::Name>(msg: &M) -> Result<Vec<u8>> {
    let type_url = M::type_url();
    let value_len = msg.encoded_len();
    let total_len = prost::encoding::string::encoded_len(1, &type_url)
        + prost::encoding::key_len(2)
        + prost::encoding::encoded_len_varint(value_len as u64)
        + value_len;
    let mut buf = Vec::with_capacity(total_len);
    prost::encoding::string::encode(1, &type_url, &mut buf);
    prost::encoding::encode_key(2, prost::encoding::WireType::LengthDelimited, &mut buf);
    prost::encoding::encode_varint(value_len as u64, &mut buf);
    msg.encode(&mut buf)?;
    Ok(buf)
}

/// Serialize an execution description using its format's wire grammar.
pub(crate) fn encode_page_encoding(encoding: &PageEncoding) -> Result<Vec<u8>> {
    match encoding {
        PageEncoding::Legacy(layout) => encode_any_envelope(layout),
        PageEncoding::Structural(layout) => {
            let layout =
                lance_encoding::format::pb21::PageLayout::try_from(layout.as_ref().clone())?;
            encode_any_envelope(&layout)
        }
        PageEncoding::Planar(layout) => encode_any_envelope(layout.as_ref()),
    }
}

fn column_info_to_metadata(column: &ColumnInfo) -> Result<pbfile::ColumnMetadata> {
    let pages = column
        .page_infos
        .iter()
        .map(|page| {
            let encoding = encode_page_encoding(&page.encoding)?;
            let (buffer_offsets, buffer_sizes) =
                page.buffer_offsets_and_sizes.iter().copied().unzip();
            Ok(pbfile::column_metadata::Page {
                buffer_offsets,
                buffer_sizes,
                encoding: Some(pbfile::Encoding {
                    location: Some(pbfile::encoding::Location::Direct(pbfile::DirectEncoding {
                        encoding,
                    })),
                }),
                length: page.num_rows,
                priority: page.priority,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let (buffer_offsets, buffer_sizes) = column.buffer_offsets_and_sizes.iter().copied().unzip();
    let encoding = Any::from_msg(&column.encoding)?.encode_to_vec();
    Ok(pbfile::ColumnMetadata {
        pages,
        buffer_offsets,
        buffer_sizes,
        encoding: Some(pbfile::Encoding {
            location: Some(pbfile::encoding::Location::Direct(pbfile::DirectEncoding {
                encoding,
            })),
        }),
    })
}

impl From<versions::v2_0::Writer> for FileWriter {
    fn from(writer: versions::v2_0::Writer) -> Self {
        Self::V2_0(Box::new(writer))
    }
}

impl From<versions::v2_1::Writer> for FileWriter {
    fn from(writer: versions::v2_1::Writer) -> Self {
        Self::V2_1(Box::new(writer))
    }
}

impl From<versions::v2_2::Writer> for FileWriter {
    fn from(writer: versions::v2_2::Writer) -> Self {
        Self::V2_2(Box::new(writer))
    }
}

impl From<versions::v2_3::Writer> for FileWriter {
    fn from(writer: versions::v2_3::Writer) -> Self {
        Self::V2_3(Box::new(writer))
    }
}

impl FileWriter {
    /// Spill page metadata to a sidecar file.
    pub fn with_page_metadata_spill(self, storage: Arc<Storage>, path: Path) -> Self {
        match self {
            Self::V2_0(writer) => {
                Self::V2_0(Box::new((*writer).with_page_metadata_spill(storage, path)))
            }
            Self::V2_1(writer) => {
                Self::V2_1(Box::new((*writer).with_page_metadata_spill(storage, path)))
            }
            Self::V2_2(writer) => {
                Self::V2_2(Box::new((*writer).with_page_metadata_spill(storage, path)))
            }
            Self::V2_3(writer) => {
                Self::V2_3(Box::new((*writer).with_page_metadata_spill(storage, path)))
            }
        }
    }

    /// Flush buffered page metadata into `spill_store` once in-memory page
    /// metadata reaches the spill threshold (256 KiB).
    #[doc(hidden)]
    pub async fn spill_page_metadata_if_needed(
        &mut self,
        spill_store: &dyn SpillStore,
    ) -> Result<()> {
        match self {
            Self::V2_0(writer) => writer.spill_page_metadata_if_needed(spill_store).await,
            Self::V2_1(writer) => writer.spill_page_metadata_if_needed(spill_store).await,
            Self::V2_2(writer) => writer.spill_page_metadata_if_needed(spill_store).await,
            Self::V2_3(writer) => writer.spill_page_metadata_if_needed(spill_store).await,
        }
    }

    /// Schedule batches of data to be written to the file.
    pub async fn write_batches(
        &mut self,
        batches: impl Iterator<Item = &RecordBatch>,
    ) -> Result<()> {
        for batch in batches {
            self.write_batch(batch).await?;
        }
        Ok(())
    }

    /// Schedule a batch of data to be written to the file.
    pub async fn write_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        match self {
            Self::V2_0(writer) => writer.write_batch(batch).await,
            Self::V2_1(writer) => writer.write_batch(batch).await,
            Self::V2_2(writer) => writer.write_batch(batch).await,
            Self::V2_3(writer) => writer.write_batch(batch).await,
        }
    }

    /// Schedule a batch of data and defer writing its pages.
    ///
    /// Page encoding of up to `max_pending` batches overlaps with the in-order
    /// writes of earlier ones, which helps when a caller writes many batches in
    /// sequence and encoding and writing are both significant. The file written
    /// is identical to one produced by [`Self::write_batch`]. Pending batches are
    /// written by [`Self::write_pending`] or by any other operation on the writer
    /// (including [`Self::write_batch`] and [`Self::finish`]).
    ///
    /// A batch whose encoding needs out-of-line buffers (for example blob columns)
    /// cannot be deferred while earlier batches are unwritten and returns an error;
    /// the writer should be abandoned in that case. Use [`Self::write_batch`] for
    /// such schemas.
    ///
    /// ```
    /// # use arrow_array::RecordBatch;
    /// # use lance_core::Result;
    /// # use lance_file::writer::FileWriter;
    /// # async fn example(writer: &mut FileWriter, batches: &[RecordBatch]) -> Result<()> {
    /// for batch in batches {
    ///     writer.write_batch_deferred(batch, 4).await?;
    /// }
    /// writer.write_pending().await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn write_batch_deferred(
        &mut self,
        batch: &RecordBatch,
        max_pending: usize,
    ) -> Result<()> {
        match self {
            Self::V2_0(writer) => writer.write_batch_deferred(batch, max_pending).await,
            Self::V2_1(writer) => writer.write_batch_deferred(batch, max_pending).await,
            Self::V2_2(writer) => writer.write_batch_deferred(batch, max_pending).await,
            Self::V2_3(writer) => writer.write_batch_deferred(batch, max_pending).await,
        }
    }

    /// Write every batch deferred by [`Self::write_batch_deferred`].
    pub async fn write_pending(&mut self) -> Result<()> {
        match self {
            Self::V2_0(writer) => writer.write_pending().await,
            Self::V2_1(writer) => writer.write_pending().await,
            Self::V2_2(writer) => writer.write_pending().await,
            Self::V2_3(writer) => writer.write_pending().await,
        }
    }

    /// Mark the next batch as ending the current file page.
    pub fn prepare_for_flush(&mut self) {
        match self {
            Self::V2_0(writer) => writer.prepare_for_flush(),
            Self::V2_1(writer) => writer.prepare_for_flush(),
            Self::V2_2(writer) => writer.prepare_for_flush(),
            Self::V2_3(writer) => writer.prepare_for_flush(),
        }
    }

    /// Write one top-level column.
    pub async fn write_column(&mut self, column_index: usize, array: ArrayRef) -> Result<()> {
        match self {
            Self::V2_0(writer) => writer.write_column(column_index, array).await,
            Self::V2_1(writer) => writer.write_column(column_index, array).await,
            Self::V2_2(writer) => writer.write_column(column_index, array).await,
            Self::V2_3(writer) => writer.write_column(column_index, array).await,
        }
    }

    /// Append a buffer whose page or column metadata is supplied externally.
    pub async fn write_external_buffer(&mut self, bytes: &[u8]) -> Result<(u64, u64)> {
        match self {
            Self::V2_0(writer) => writer.write_external_buffer(bytes).await,
            Self::V2_1(writer) => writer.write_external_buffer(bytes).await,
            Self::V2_2(writer) => writer.write_external_buffer(bytes).await,
            Self::V2_3(writer) => writer.write_external_buffer(bytes).await,
        }
    }

    /// Finalize a Blob v2 file with a complete reference index and return its metadata size.
    /// Empty summaries are omitted. Only include fields observed in every batch.
    ///
    /// ```
    /// # async fn example(writer: &mut lance_file::writer::FileWriter, summary: &lance_file::blob_ref_summary::FieldIdBlobRefSummary) -> lance_core::Result<()> {
    /// let result = writer.finish_with_managed_blob_ref_summary(summary).await?;
    /// # Ok(()) }
    /// ```
    pub async fn finish_with_managed_blob_ref_summary(
        &mut self,
        summary: &crate::blob_ref_summary::FieldIdBlobRefSummary,
    ) -> Result<FileWriteResult> {
        if let Some(bytes) = crate::blob_ref_summary::encode(summary) {
            match self {
                Self::V2_2(writer) => {
                    let index = writer.add_global_buffer(bytes).await?;
                    writer.set_blob_ref_summary_index(index);
                }
                Self::V2_3(writer) => {
                    let index = writer.add_global_buffer(bytes).await?;
                    writer.set_blob_ref_summary_index(index);
                }
                Self::V2_0(_) | Self::V2_1(_) => {
                    return Err(Error::not_supported(
                        "Managed Blob summaries require Lance v2.2 or later",
                    ));
                }
            }
        }
        self.finish_with_metadata_size().await
    }

    /// Add a metadata entry to the schema. File-local Blob summary keys are reserved.
    pub fn add_schema_metadata(&mut self, key: impl Into<String>, value: impl Into<String>) {
        let key = key.into();
        let value = value.into();
        match self {
            Self::V2_0(writer) => writer.add_schema_metadata(key, value),
            Self::V2_1(writer) => writer.add_schema_metadata(key, value),
            Self::V2_2(writer) => writer.add_schema_metadata(key, value),
            Self::V2_3(writer) => writer.add_schema_metadata(key, value),
        }
    }

    /// Prepare a writer from encoded columns whose buffers were produced externally.
    pub fn initialize_with_external_columns(
        &mut self,
        schema: Schema,
        columns: &[Arc<ColumnInfo>],
        rows_written: u64,
    ) -> Result<()> {
        let column_metadata = columns
            .iter()
            .map(|column| column_info_to_metadata(column))
            .collect::<Result<Vec<_>>>()?;
        match self {
            Self::V2_0(writer) => {
                writer.initialize_with_external_metadata(schema, column_metadata, rows_written)
            }
            Self::V2_1(writer) => {
                writer.initialize_with_external_metadata(schema, column_metadata, rows_written)
            }
            Self::V2_2(writer) => {
                writer.initialize_with_external_metadata(schema, column_metadata, rows_written)
            }
            Self::V2_3(writer) => {
                writer.initialize_with_external_metadata(schema, column_metadata, rows_written)
            }
        }
        Ok(())
    }

    /// Add an arbitrary global buffer and return its one-based index.
    pub async fn add_global_buffer(&mut self, buffer: Bytes) -> Result<u32> {
        match self {
            Self::V2_0(writer) => writer.add_global_buffer(buffer).await,
            Self::V2_1(writer) => writer.add_global_buffer(buffer).await,
            Self::V2_2(writer) => writer.add_global_buffer(buffer).await,
            Self::V2_3(writer) => writer.add_global_buffer(buffer).await,
        }
    }

    /// Queue a global buffer to be written 64-byte-aligned inside the file's
    /// metadata tail (between `FileDescriptor` `GBO[0]` and column metadata)
    /// and return its deterministic one-based global buffer index (`u32`).
    ///
    /// Tail global buffers are held in memory until [`Self::finish`] or
    /// [`Self::finish_with_metadata_size`] writes the metadata suffix, where
    /// [`FileWriteResult::metadata_size_bytes`] automatically covers them.
    ///
    /// Requires Lance file format v2.1+; returns `NotSupported` for v2.0.
    pub fn add_tail_global_buffer(&mut self, buffer: Bytes) -> Result<u32> {
        match self {
            Self::V2_0(_) => Err(Error::not_supported_source(
                "add_tail_global_buffer requires Lance file format v2.1+".into(),
            )),
            Self::V2_1(writer) => writer.add_tail_global_buffer(buffer),
            Self::V2_2(writer) => writer.add_tail_global_buffer(buffer),
            Self::V2_3(writer) => writer.add_tail_global_buffer(buffer),
        }
    }

    /// Begin streaming a 64-byte-aligned global buffer directly to the
    /// underlying writer and return its starting **file byte offset (`u64`)**.
    ///
    /// Note that this returns the byte position in the file (`u64`), whereas
    /// [`Self::finish_global_buffer_stream`] returns the one-based global
    /// buffer index (`u32`) used by readers. While a global buffer stream is
    /// open, batch/column writes, other global buffer registrations, and
    /// `finish` fail without mutating writer state until the stream is closed.
    ///
    /// ```no_run
    /// # async fn example(writer: &mut lance_file::writer::FileWriter) -> lance_core::Result<()> {
    /// use bytes::Bytes;
    /// let file_offset: u64 = writer.begin_global_buffer_stream().await?;
    /// writer.write_global_buffer_chunk(b"payload bytes").await?;
    /// let slab_gbo_index: u32 = writer.finish_global_buffer_stream().await?;
    /// let dir_gbo_index: u32 = writer.add_tail_global_buffer(Bytes::from_static(b"dir"))?;
    /// let _ = (file_offset, slab_gbo_index, dir_gbo_index);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// Requires Lance file format v2.1+; returns `NotSupported` for v2.0.
    pub async fn begin_global_buffer_stream(&mut self) -> Result<u64> {
        match self {
            Self::V2_0(_) => Err(Error::not_supported_source(
                "begin_global_buffer_stream requires Lance file format v2.1+".into(),
            )),
            Self::V2_1(writer) => writer.begin_global_buffer_stream().await,
            Self::V2_2(writer) => writer.begin_global_buffer_stream().await,
            Self::V2_3(writer) => writer.begin_global_buffer_stream().await,
        }
    }

    /// Append raw bytes to the currently open streamed global buffer.
    ///
    /// Requires an active stream started by [`Self::begin_global_buffer_stream`]
    /// and Lance file format v2.1+.
    pub async fn write_global_buffer_chunk(&mut self, bytes: &[u8]) -> Result<()> {
        match self {
            Self::V2_0(_) => Err(Error::not_supported_source(
                "write_global_buffer_chunk requires Lance file format v2.1+".into(),
            )),
            Self::V2_1(writer) => writer.write_global_buffer_chunk(bytes).await,
            Self::V2_2(writer) => writer.write_global_buffer_chunk(bytes).await,
            Self::V2_3(writer) => writer.write_global_buffer_chunk(bytes).await,
        }
    }

    /// Finish the currently open streamed global buffer and return its
    /// one-based global buffer index (`u32`).
    ///
    /// Unlike [`Self::begin_global_buffer_stream`], which returns the starting
    /// file byte offset (`u64`), this returns the global buffer table index
    /// passed to [`crate::raw_section::RawSectionReader`] or
    /// [`crate::reader::FileReader::read_global_buffer`].
    ///
    /// Requires Lance file format v2.1+; returns `NotSupported` for v2.0.
    pub async fn finish_global_buffer_stream(&mut self) -> Result<u32> {
        match self {
            Self::V2_0(_) => Err(Error::not_supported_source(
                "finish_global_buffer_stream requires Lance file format v2.1+".into(),
            )),
            Self::V2_1(writer) => writer.finish_global_buffer_stream().await,
            Self::V2_2(writer) => writer.finish_global_buffer_stream().await,
            Self::V2_3(writer) => writer.finish_global_buffer_stream().await,
        }
    }

    /// Finish the file and close its object writer.
    pub async fn finish(&mut self) -> Result<FileWriteSummary> {
        Ok(self.finish_with_metadata_size().await?.summary())
    }

    /// Finish the file and return the exact metadata suffix size.
    pub async fn finish_with_metadata_size(&mut self) -> Result<FileWriteResult> {
        match self {
            Self::V2_0(writer) => writer.finish_with_metadata_size().await,
            Self::V2_1(writer) => writer.finish_with_metadata_size().await,
            Self::V2_2(writer) => writer.finish_with_metadata_size().await,
            Self::V2_3(writer) => writer.finish_with_metadata_size().await,
        }
    }

    /// Abandon the file write.
    pub async fn abort(&mut self) {
        match self {
            Self::V2_0(writer) => writer.abort().await,
            Self::V2_1(writer) => writer.abort().await,
            Self::V2_2(writer) => writer.abort().await,
            Self::V2_3(writer) => writer.abort().await,
        }
    }

    /// Return the current object-writer position.
    pub async fn tell(&mut self) -> Result<u64> {
        match self {
            Self::V2_0(writer) => writer.tell().await,
            Self::V2_1(writer) => writer.tell().await,
            Self::V2_2(writer) => writer.tell().await,
            Self::V2_3(writer) => writer.tell().await,
        }
    }

    /// Return the encoded bytes still pending at a position returned by [`Self::tell`].
    ///
    /// Fragment size limits include deferred page buffers and their alignment.
    #[doc(hidden)]
    pub fn pending_encoded_bytes(&self, position: u64) -> u64 {
        match self {
            Self::V2_3(writer) => writer.pending_encoded_bytes(position),
            _ => 0,
        }
    }

    /// Return the field-id to physical-column mapping.
    pub fn field_id_to_column_indices(&self) -> &[(u32, u32)] {
        match self {
            Self::V2_0(writer) => writer.field_id_to_column_indices(),
            Self::V2_1(writer) => writer.field_id_to_column_indices(),
            Self::V2_2(writer) => writer.field_id_to_column_indices(),
            Self::V2_3(writer) => writer.field_id_to_column_indices(),
        }
    }
}

#[cfg(test)]
#[path = "writer_tests.rs"]
pub(crate) mod writer_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_max_page_bytes() {
        assert_eq!(parse_max_page_bytes("2097152"), 2_097_152);
        assert_eq!(parse_max_page_bytes(" 4096\n"), 4_096);
        assert_eq!(parse_max_page_bytes("0"), MAX_PAGE_BYTES as u64);
        assert_eq!(parse_max_page_bytes(" 0 "), MAX_PAGE_BYTES as u64);
        assert_eq!(parse_max_page_bytes("not-a-number"), MAX_PAGE_BYTES as u64);
    }
}
