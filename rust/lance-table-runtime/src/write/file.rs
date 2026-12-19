// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::num::NonZero;
use std::ops::Range;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, ready};

use arrow_array::{ArrayRef, RecordBatch};
use bytes::Bytes;
use futures::future::BoxFuture;
use lance_core::{
    Error, Result,
    datatypes::{Field, Schema},
};
use lance_file::versions::v1::writer::{
    FileWriter as V1FileWriter, ManifestProvider as V1ManifestProvider,
};
use lance_file::{reader::FileReader, version::ConcreteFileVersion};
use lance_file::{
    versions as file_versions,
    writer::{
        self as current_writer, FileWriteResult, FileWriteSummary, FileWriter, FileWriterOptions,
    },
};
use lance_io::object_store::{ObjectStore, ObjectStoreParams, ObjectStoreRegistry};
use lance_io::object_writer::{PendingSinglePutCollector, WriteResult};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::traits::Writer;
use lance_io::utils::CachedFileSize;
use lance_table::{
    feature_flags::{MANAGED_BLOBS_META_KEY, managed_blobs_enabled},
    format::DataFile,
    io::manifest::ManifestDescribing,
};
use object_store::ObjectStoreExt;
use object_store::path::Path;
use prost::encoding::{DecodeContext, WireType, decode_key, decode_varint, skip_field};

use tokio::io::AsyncWrite;

use super::bases::{PRIMARY_BASE_ID, TargetBaseInfo, blob_v2_external_base_resolver};
use super::schema::validate_decimal32_and_decimal64;
use super::schema_adapter::SchemaAdapter;
use super::{ExternalBlobMode, WriteParams};
use crate::Table;
use crate::blob::{
    BlobPayloadInventory, BlobPreprocessor, BlobWriteSources, ExternalBaseResolver, SidecarRewrite,
};
use crate::fragment::write::generate_random_filename;
use crate::paths::DATA_DIR;

#[lance_derive::async_trait]
pub trait GenericWriter: Send {
    /// Write the given batches to the file
    async fn write(&mut self, batches: &[RecordBatch]) -> Result<()>;

    #[doc(hidden)]
    async fn write_with_blob_sources(
        &mut self,
        batch: &RecordBatch,
        _root: &Path,
        sources: &BlobWriteSources,
    ) -> Result<()> {
        if !sources.is_empty() {
            return Err(Error::not_supported(
                "This writer does not accept Blob sources",
            ));
        }
        self.write(std::slice::from_ref(batch)).await
    }

    /// Mark the next batch as ending the current file page.
    fn prepare_for_flush(&mut self) {}
    /// Get the file path and base ID for the data file being written.
    fn data_file_path(&self) -> (&str, Option<u32>);
    /// Get the current position in the file.
    async fn tell(&mut self) -> Result<u64>;

    /// Get the encoded bytes still pending at a position returned by [`Self::tell`].
    #[doc(hidden)]
    fn pending_encoded_bytes(&self, _position: u64) -> u64 {
        0
    }

    /// Finish writing the file (flush the remaining data and write footer)
    async fn finish(&mut self) -> Result<(u32, DataFile)>;

    /// Append `array` to a single top-level column, leaving the others where
    /// they are.
    ///
    /// `column_index` is the column's position in the writer's schema. Columns
    /// advance independently, so a file written this way can end with a
    /// different number of rows in each column, and the row count
    /// [`finish`](Self::finish) reports is then the longest column rather than a
    /// count every column shares. That raggedness is the point: it is what lets
    /// an overlay carry a different subset of cells per field. Callers that want
    /// every column to stay aligned should use [`Self::write`] instead.
    ///
    /// Only supported on V2 files without blob preprocessing. This is a
    /// defaulted method rather than a required one so that the writers which
    /// cannot offer it -- and any implementor outside this crate -- keep
    /// compiling and reject it at runtime instead.
    async fn write_column(&mut self, _column_index: usize, _array: ArrayRef) -> Result<()> {
        Err(Error::not_supported(
            "writing a single column: this writer only accepts whole batches",
        ))
    }

    /// Add a global buffer to the current file. Returns the 1-based buffer index.
    /// Must be called before `finish`. No-op on legacy (V1) files (returns `Ok(1)`).
    async fn add_global_buffer(&mut self, _buffer: Bytes) -> Result<u32> {
        Ok(1)
    }

    /// Add a key-value pair to the file's schema metadata.
    /// Must be called before `finish`. No-op on legacy (V1) files.
    fn add_schema_metadata(&mut self, _key: String, _value: String) {}
}

struct V1WriterAdapter<M>
where
    M: V1ManifestProvider + Send + Sync,
{
    writer: V1FileWriter<M>,
    path: String,
    base_id: Option<u32>,
}

#[lance_derive::async_trait]
impl<M> GenericWriter for V1WriterAdapter<M>
where
    M: V1ManifestProvider + Send + Sync,
{
    async fn write(&mut self, batches: &[RecordBatch]) -> Result<()> {
        self.writer.write(batches).await
    }
    fn data_file_path(&self) -> (&str, Option<u32>) {
        (&self.path, self.base_id)
    }
    async fn tell(&mut self) -> Result<u64> {
        Ok(self.writer.tell().await? as u64)
    }
    async fn finish(&mut self) -> Result<(u32, DataFile)> {
        let summary = self.writer.finish().await?;
        Ok((
            u32::try_from(summary.num_rows).map_err(|_| {
                Error::internal(format!(
                    "data file has {} rows, exceeding the fragment capacity of {} rows",
                    summary.num_rows,
                    u32::MAX
                ))
            })?,
            DataFile::new_legacy(
                self.path.clone(),
                self.writer.schema(),
                NonZero::new(summary.size_bytes),
                self.base_id,
            ),
        ))
    }
}

/// Writes dataset data files in the current (V2) file formats.
///
/// Every current-format data file a dataset writes goes through this type, so
/// it is the single write boundary: each batch is converted from the
/// representation the caller supplied to the one Lance stores (Arrow JSON to
/// Lance JSONB, view arrays to offset arrays) before blob
/// preprocessing and encoding. The file writer then rejects any array that
/// still differs from the file schema.
pub(super) struct V2WriterAdapter {
    writer: current_writer::FileWriter,
    data_file: Option<DataFile>,
    preprocessor: Option<BlobPreprocessor>,
    promotion: Option<FilePromotion>,
}

pub(super) struct FilePromotion {
    object_store: ObjectStore,
    staging_path: Path,
    final_path: Path,
}

impl FilePromotion {
    async fn promote(&self, written: FileWriteResult) -> Result<()> {
        match self
            .object_store
            .copy_if_not_exists(&self.staging_path, &self.final_path)
            .await
        {
            Ok(()) => {}
            Err(
                object_store::Error::AlreadyExists { .. }
                | object_store::Error::Precondition { .. },
            ) => {
                self.verify_existing_file(written).await?;
            }
            Err(error) => return Err(error.into()),
        }
        self.object_store
            .inner
            .delete(&self.staging_path)
            .await
            .map_err(|error| Error::io(error.to_string()))?;
        Ok(())
    }

    // The staged mapping and metadata size describe the winner only when the
    // files differ at most in the serialization order of descriptor maps.
    async fn verify_existing_file(&self, written: FileWriteResult) -> Result<()> {
        let size = written.summary().size_bytes;
        let descriptor_start = size - written.metadata_size_bytes().get();
        let conflict = || {
            Error::invalid_input_source(Box::new(object_store::Error::AlreadyExists {
                path: self.final_path.to_string(),
                source: format!(
                    "reserved data file {} differs from staged file {}",
                    self.final_path, self.staging_path
                )
                .into(),
            }))
        };
        if self.object_store.size(&self.final_path).await? != size
            || !self.range_matches(0..descriptor_start).await?
        {
            return Err(conflict());
        }
        if self.range_matches(descriptor_start..size).await? {
            return Ok(());
        }

        let scheduler = ScanScheduler::new(
            Arc::new(self.object_store.clone()),
            SchedulerConfig::max_bandwidth(&self.object_store),
        );
        let staged = scheduler
            .open_file(&self.staging_path, &CachedFileSize::new(size))
            .await?;
        let metadata = FileReader::read_all_metadata(&staged).await?;
        let descriptor = metadata.file_buffers.first().ok_or_else(conflict)?;
        if descriptor.position != descriptor_start {
            return Err(conflict());
        }
        let descriptor_end = descriptor.position + descriptor.size;
        if !self.range_matches(descriptor_end..size).await? {
            return Err(conflict());
        }
        let descriptor_range = descriptor_start..descriptor_end;
        let staged = self
            .object_store
            .read_range(&self.staging_path, descriptor_range.clone())
            .await?;
        let existing = self
            .object_store
            .read_range(&self.final_path, descriptor_range)
            .await?;
        if !file_descriptors_match(&staged, &existing) {
            return Err(conflict());
        }
        Ok(())
    }

    async fn range_matches(&self, range: Range<u64>) -> Result<bool> {
        const CHUNK_SIZE: u64 = 4 * 1024 * 1024;
        let mut start = range.start;
        while start < range.end {
            let end = range.end.min(start.saturating_add(CHUNK_SIZE));
            let staged = self
                .object_store
                .read_range(&self.staging_path, start..end)
                .await?;
            let existing = self
                .object_store
                .read_range(&self.final_path, start..end)
                .await?;
            if staged != existing {
                return Ok(false);
            }
            start = end;
        }
        Ok(true)
    }

    async fn abort(&self) {
        let _ = self.object_store.inner.delete(&self.staging_path).await;
    }
}

#[derive(Clone, Copy)]
enum DescriptorMessage {
    File,
    Schema,
    Field,
}

fn file_descriptors_match(staged: &[u8], existing: &[u8]) -> bool {
    let mut staged_fields = Vec::new();
    let mut existing_fields = Vec::new();
    descriptor_fields(staged, DescriptorMessage::File, &mut staged_fields).is_some()
        && descriptor_fields(existing, DescriptorMessage::File, &mut existing_fields).is_some()
        && staged_fields == existing_fields
}

// Keep the original wire bytes, including fields a protobuf decoder would
// discard. Only contiguous metadata map entries may appear in a different
// order. The staged writer emits one entry per key.
fn descriptor_fields<'a>(
    mut input: &'a [u8],
    message: DescriptorMessage,
    fields: &mut Vec<&'a [u8]>,
) -> Option<()> {
    use DescriptorMessage::{Field, File, Schema};

    let mut map_start = None;
    while !input.is_empty() {
        let before_key = input;
        let (tag, wire_type) = decode_key(&mut input).ok()?;
        let before_value = input;
        skip_field(wire_type, tag, &mut input, DecodeContext::default()).ok()?;
        let raw_field = &before_key[..before_key.len() - input.len()];

        let is_metadata = matches!((message, tag), (Schema, 5) | (Field, 10));
        if wire_type == WireType::LengthDelimited && is_metadata {
            map_start.get_or_insert(fields.len());
            fields.push(raw_field);
            continue;
        }
        if let Some(start) = map_start.take() {
            fields[start..].sort_unstable();
        }
        let nested = match (wire_type, message, tag) {
            (WireType::LengthDelimited, File, 1) => Some(Schema),
            (WireType::LengthDelimited, Schema, 1) => Some(Field),
            _ => None,
        };
        if let Some(nested) = nested {
            let mut payload = before_value;
            let size = usize::try_from(decode_varint(&mut payload).ok()?).ok()?;
            let header = before_key.len() - payload.len();
            fields.push(&raw_field[..header]);
            descriptor_fields(payload.get(..size)?, nested, fields)?;
        } else {
            fields.push(raw_field);
        }
    }
    if let Some(start) = map_start {
        fields[start..].sort_unstable();
    }
    Some(())
}

impl V2WriterAdapter {
    /// `data_file` describes the file being written and is completed by
    /// [`GenericWriter::finish`]. Writers that describe their output
    /// themselves pass `None` and use [`Self::finish_file`].
    pub(crate) fn new(
        writer: current_writer::FileWriter,
        data_file: Option<DataFile>,
        preprocessor: Option<BlobPreprocessor>,
        promotion: Option<FilePromotion>,
    ) -> Self {
        Self {
            writer,
            data_file,
            preprocessor,
            promotion,
        }
    }

    pub(crate) async fn write_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        self.write_batch_with_sources(batch, None).await
    }

    pub(super) async fn write_batch_with_sources(
        &mut self,
        batch: &RecordBatch,
        sources: Option<(&Path, &BlobWriteSources)>,
    ) -> Result<()> {
        let batch = SchemaAdapter::new(batch.schema()).to_physical_batch(batch.clone())?;
        let batch = match self.preprocessor.as_mut() {
            Some(pre) => pre.preprocess_batch_with_sources(&batch, sources).await?,
            None if sources.is_some_and(|(_, sources)| !sources.is_empty()) => {
                return Err(Error::invalid_input("Blob sources require a Blob v2 field"));
            }
            None => batch,
        };
        self.writer.write_batch(&batch).await
    }

    /// Finish the blob sidecars and the data file.
    pub(crate) async fn finish_file(&mut self) -> Result<FileWriteSummary> {
        Ok(self.finish_file_with_metadata_size().await?.summary())
    }

    async fn finish_file_with_metadata_size(&mut self) -> Result<FileWriteResult> {
        let result = async {
            let summary = if let Some(pre) = self.preprocessor.as_mut() {
                pre.finish().await?;
                pre.take_ref_summary()
            } else {
                None
            };
            let write_result = match summary {
                Some(summary) => {
                    self.writer
                        .finish_with_managed_blob_ref_summary(&summary)
                        .await?
                }
                None => self.writer.finish_with_metadata_size().await?,
            };
            if let Some(promotion) = &self.promotion {
                promotion.promote(write_result).await?;
            }
            Ok(write_result)
        }
        .await;
        if result.is_err()
            && let Some(promotion) = &self.promotion
        {
            promotion.abort().await;
        }
        result
    }

    /// Abandon the data file and any blob sidecars in progress.
    pub(crate) async fn abort(&mut self) {
        self.writer.abort().await;
        if let Some(pre) = self.preprocessor.as_mut() {
            pre.abort();
        }
        if let Some(promotion) = &self.promotion {
            promotion.abort().await;
        }
    }
}

#[lance_derive::async_trait]
impl GenericWriter for V2WriterAdapter {
    async fn write(&mut self, batches: &[RecordBatch]) -> Result<()> {
        for batch in batches {
            self.write_batch(batch).await?;
        }
        Ok(())
    }

    async fn write_with_blob_sources(
        &mut self,
        batch: &RecordBatch,
        root: &Path,
        sources: &BlobWriteSources,
    ) -> Result<()> {
        self.write_batch_with_sources(batch, Some((root, sources)))
            .await
    }

    fn prepare_for_flush(&mut self) {
        self.writer.prepare_for_flush();
    }
    async fn write_column(&mut self, column_index: usize, array: ArrayRef) -> Result<()> {
        if self.preprocessor.is_some() {
            // The preprocessor rewrites a batch as a whole, splitting blob
            // values out to a sidecar and replacing them with descriptions; it
            // has no meaning applied to one column in isolation.
            return Err(Error::not_supported(
                "writing a single column: this file stores blob data in a sidecar",
            ));
        }
        self.writer.write_column(column_index, array).await
    }
    fn data_file_path(&self) -> (&str, Option<u32>) {
        self.data_file
            .as_ref()
            .map(|data_file| (data_file.path.as_str(), data_file.base_id))
            .unwrap_or(("", None))
    }
    async fn tell(&mut self) -> Result<u64> {
        Ok(self.writer.tell().await?)
    }
    fn pending_encoded_bytes(&self, position: u64) -> u64 {
        self.writer.pending_encoded_bytes(position)
    }
    async fn finish(&mut self) -> Result<(u32, DataFile)> {
        let field_ids = self
            .writer
            .field_id_to_column_indices()
            .iter()
            .map(|(field_id, _)| *field_id as i32)
            .collect::<Vec<_>>();
        let column_indices = self
            .writer
            .field_id_to_column_indices()
            .iter()
            .map(|(_, column_index)| *column_index as i32)
            .collect::<Vec<_>>();
        let write_result = self.finish_file_with_metadata_size().await?;
        let write_summary = write_result.summary();
        let num_rows = u32::try_from(write_summary.num_rows).map_err(|_| {
            Error::internal(format!(
                "data file has {} rows, exceeding the fragment capacity of {} rows",
                write_summary.num_rows,
                u32::MAX
            ))
        })?;
        let mut data_file = self
            .data_file
            .take()
            .ok_or_else(|| Error::internal("current writer was already finished"))?;
        data_file.fields = field_ids.into();
        data_file.column_indices = column_indices.into();
        data_file.file_size_bytes = NonZero::new(write_summary.size_bytes).into();
        data_file.file_metadata_size_bytes = Some(write_result.metadata_size_bytes());
        Ok((num_rows, data_file))
    }

    async fn add_global_buffer(&mut self, buffer: Bytes) -> Result<u32> {
        self.writer.add_global_buffer(buffer).await
    }

    fn add_schema_metadata(&mut self, key: String, value: String) {
        self.writer.add_schema_metadata(key, value);
    }
}

#[derive(Clone, Default)]
pub struct WriterOptions {
    pub(super) add_data_dir: bool,
    pub(super) base_id: Option<u32>,
    pub(super) preassigned_data_file_name: Option<Arc<String>>,
    pub(super) external_base_resolver: Option<Arc<ExternalBaseResolver>>,
    pub(super) allow_external_blob_outside_bases: bool,
    pub(super) external_blob_mode: ExternalBlobMode,
    pub(super) source_store_registry: Arc<ObjectStoreRegistry>,
    pub(super) source_store_params: ObjectStoreParams,
    pub(super) blob_pack_file_size_threshold: Option<usize>,
    pub(super) file_writer_options: FileWriterOptions,
    pub(super) created_blob_payloads: Option<BlobPayloadInventory>,
    pub(super) sidecar_rewrite: Option<Arc<SidecarRewrite>>,
    pub(super) pending_single_puts: Option<PendingSinglePutCollector>,
}

impl WriterOptions {
    pub(super) fn update(
        source_store_registry: Arc<ObjectStoreRegistry>,
        external_base_resolver: Option<Arc<ExternalBaseResolver>>,
        allow_external_blob_outside_bases: bool,
        file_writer_options: FileWriterOptions,
    ) -> Self {
        Self {
            add_data_dir: true,
            external_base_resolver,
            allow_external_blob_outside_bases,
            source_store_registry,
            file_writer_options,
            ..Default::default()
        }
    }

    /// Options for data files written from `params`, under the base's `data/`
    /// directory. Writes into a registered base override `add_data_dir` and
    /// `base_id`; dataset writes override the source store registry.
    pub(crate) fn from_params(
        params: &WriteParams,
        external_base_resolver: Option<Arc<ExternalBaseResolver>>,
    ) -> Self {
        Self {
            add_data_dir: true,
            external_base_resolver,
            allow_external_blob_outside_bases: params.allow_external_blob_outside_bases,
            external_blob_mode: params.external_blob_mode,
            source_store_registry: params.store_registry(),
            source_store_params: params.store_params.clone().unwrap_or_default(),
            blob_pack_file_size_threshold: params.blob_pack_file_size_threshold,
            file_writer_options: params.file_writer_options.clone().unwrap_or_default(),
            ..Default::default()
        }
    }
}

pub(super) async fn open_v1_writer(
    object_store: &ObjectStore,
    schema: &Schema,
    base_dir: &Path,
    options: WriterOptions,
) -> Result<Box<dyn GenericWriter>> {
    let WriterOptions {
        add_data_dir,
        base_id,
        preassigned_data_file_name,
        ..
    } = options;
    let (_data_file_key, filename, _data_dir, full_path) = prepare_data_file_path(
        base_dir,
        add_data_dir,
        preassigned_data_file_name.as_deref().map(String::as_str),
    );
    Ok(Box::new(V1WriterAdapter {
        writer: V1FileWriter::<ManifestDescribing>::try_new(
            object_store,
            &full_path,
            schema.clone(),
            &Default::default(),
        )
        .await?,
        path: filename,
        base_id,
    }))
}

pub(super) async fn open_current_writer<F>(
    create_file_writer: F,
    object_store: &ObjectStore,
    schema: &Schema,
    base_dir: &Path,
    options: WriterOptions,
) -> Result<Box<dyn GenericWriter>>
where
    F: FnOnce(
        Box<dyn Writer>,
        Schema,
        String,
        Option<u32>,
        FileWriterOptions,
    ) -> Result<(current_writer::FileWriter, DataFile)>,
{
    let WriterOptions {
        add_data_dir,
        base_id,
        preassigned_data_file_name,
        file_writer_options,
        pending_single_puts,
        ..
    } = options;
    let (_data_file_key, filename, data_dir, final_path) = prepare_data_file_path(
        base_dir,
        add_data_dir,
        preassigned_data_file_name.as_deref().map(String::as_str),
    );
    let (writer_path, promotion_target) =
        staged_writer_path(data_dir, final_path, preassigned_data_file_name.is_some());
    let writer = if promotion_target.is_none() {
        object_store
            .create_new_data_file_with_pending_collector(&writer_path, pending_single_puts)
            .await?
    } else {
        object_store.create(&writer_path).await?
    };
    let promotion = promotion_target.map(|final_path| FilePromotion {
        object_store: object_store.clone(),
        staging_path: writer_path,
        final_path,
    });
    let (file_writer, data_file) = create_file_writer(
        writer,
        schema.clone(),
        filename,
        base_id,
        file_writer_options,
    )?;
    Ok(Box::new(V2WriterAdapter::new(
        file_writer,
        Some(data_file),
        None,
        promotion,
    )))
}

// A nested data base can receive External descriptors, but the first batch
// might instead bind a Managed payload to it. Delay even local temporary file
// creation until preprocessing has accepted the batch.
enum DeferredBlobWriter {
    Opening(BoxFuture<'static, Result<Box<dyn Writer>>>),
    Open(Box<dyn Writer>),
    Failed,
}

impl DeferredBlobWriter {
    fn poll_open(&mut self, cx: &mut Context<'_>) -> Poll<std::io::Result<Pin<&mut dyn Writer>>> {
        if let Self::Opening(open) = self {
            *self = match ready!(open.as_mut().poll(cx)) {
                Ok(writer) => Self::Open(writer),
                Err(error) => {
                    *self = Self::Failed;
                    return Poll::Ready(Err(std::io::Error::other(error)));
                }
            };
        }
        let Self::Open(writer) = self else {
            return Poll::Ready(Err(std::io::Error::other("Data file creation failed")));
        };
        Poll::Ready(Ok(Pin::new(writer.as_mut())))
    }
}

impl AsyncWrite for DeferredBlobWriter {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        ready!(self.poll_open(cx))?.poll_write(cx, buf)
    }
    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        ready!(self.poll_open(cx))?.poll_flush(cx)
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        ready!(self.poll_open(cx))?.poll_shutdown(cx)
    }
}

#[lance_derive::async_trait]
impl Writer for DeferredBlobWriter {
    async fn tell(&mut self) -> Result<usize> {
        match self {
            Self::Opening(_) => Ok(0),
            Self::Open(writer) => writer.tell().await,
            Self::Failed => Err(Error::io("Data file creation failed")),
        }
    }
    async fn shutdown(&mut self) -> Result<WriteResult> {
        std::future::poll_fn(|cx| self.poll_open(cx).map_ok(|_| ())).await?;
        let Self::Open(writer) = self else {
            unreachable!()
        };
        writer.shutdown().await
    }
    fn needs_batch_flush(&self) -> bool {
        matches!(self, Self::Open(writer) if writer.needs_batch_flush())
    }
}

pub(super) async fn create_blob_data_writer(
    store: &ObjectStore,
    path: &Path,
    resolver: Option<&ExternalBaseResolver>,
) -> Result<Box<dyn Writer>> {
    if resolver.is_some_and(|resolver| !resolver.nested_managed_bases.is_empty()) {
        let store = store.clone();
        let path = path.clone();
        Ok(Box::new(DeferredBlobWriter::Opening(Box::pin(
            async move { store.create(&path).await },
        ))))
    } else {
        store.create(path).await
    }
}

pub(super) async fn open_current_blob_v2_writer<F>(
    version: ConcreteFileVersion,
    create_file_writer: F,
    object_store: &ObjectStore,
    schema: &Schema,
    base_dir: &Path,
    options: WriterOptions,
) -> Result<Box<dyn GenericWriter>>
where
    F: FnOnce(
        Box<dyn Writer>,
        Schema,
        String,
        Option<u32>,
        FileWriterOptions,
    ) -> Result<(current_writer::FileWriter, DataFile)>,
{
    let WriterOptions {
        add_data_dir,
        base_id,
        preassigned_data_file_name,
        external_base_resolver,
        allow_external_blob_outside_bases,
        external_blob_mode,
        source_store_registry,
        source_store_params,
        blob_pack_file_size_threshold,
        file_writer_options,
        created_blob_payloads,
        sidecar_rewrite,
        pending_single_puts: _,
    } = options;
    let (data_file_key, filename, data_dir, final_path) = prepare_data_file_path(
        base_dir,
        add_data_dir,
        preassigned_data_file_name.as_deref().map(String::as_str),
    );
    let (writer_path, promotion_target) = staged_writer_path(
        data_dir.clone(),
        final_path,
        preassigned_data_file_name.is_some(),
    );
    let writer = create_blob_data_writer(
        object_store,
        &writer_path,
        external_base_resolver.as_deref(),
    )
    .await?;
    let promotion = promotion_target.map(|final_path| FilePromotion {
        object_store: object_store.clone(),
        staging_path: writer_path,
        final_path,
    });
    let (file_writer, data_file) = create_file_writer(
        writer,
        schema.clone(),
        filename,
        base_id,
        file_writer_options,
    )?;
    let mut preprocessor = BlobPreprocessor::new(
        object_store.clone(),
        data_dir,
        data_file_key,
        schema,
        external_base_resolver,
        allow_external_blob_outside_bases,
        external_blob_mode,
        source_store_registry,
        source_store_params,
        blob_pack_file_size_threshold,
    )?;
    preprocessor = preprocessor.with_sidecar_rewrite(sidecar_rewrite);
    if managed_blobs_enabled(schema)?
        && matches!(
            version,
            ConcreteFileVersion::V2_2 | ConcreteFileVersion::V2_3
        )
    {
        preprocessor = preprocessor
            .with_managed_base(base_id, base_dir.clone())
            .with_created_payloads(created_blob_payloads);
    }
    if preassigned_data_file_name.is_some() {
        preprocessor = preprocessor.with_preassigned_data_file();
    }
    Ok(Box::new(V2WriterAdapter::new(
        file_writer,
        Some(data_file),
        Some(preprocessor),
        promotion,
    )))
}

fn prepare_data_file_path(
    base_dir: &Path,
    add_data_dir: bool,
    preassigned_data_file_name: Option<&str>,
) -> (String, String, Path, Path) {
    let filename = preassigned_data_file_name
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format!("{}.lance", generate_random_filename()));
    let data_file_key = filename
        .strip_suffix(".lance")
        .unwrap_or(filename.as_str())
        .to_string();
    let data_dir = if add_data_dir {
        base_dir.clone().join(DATA_DIR)
    } else {
        base_dir.clone()
    };
    let full_path = data_dir.clone().join(filename.as_str());
    (data_file_key, filename, data_dir, full_path)
}

fn staged_writer_path(data_dir: Path, final_path: Path, stage: bool) -> (Path, Option<Path>) {
    if !stage {
        return (final_path, None);
    }
    let staging_path = data_dir.join(format!("{}.lance-stage", generate_random_filename()));
    (staging_path, Some(final_path))
}

fn create_current_file_writer(
    version: ConcreteFileVersion,
    object_writer: Box<dyn Writer>,
    schema: Schema,
    filename: String,
    base_id: Option<u32>,
    options: FileWriterOptions,
) -> Result<(FileWriter, DataFile)> {
    let writer = file_versions::create_writer(version, object_writer, schema, options)?;
    let mut data_file = DataFile::new_unstarted(filename, version);
    data_file.base_id = base_id;
    Ok((writer, data_file))
}

pub async fn open_writer(
    version: ConcreteFileVersion,
    object_store: &ObjectStore,
    schema: &Schema,
    base_dir: &Path,
    options: WriterOptions,
) -> Result<Box<dyn GenericWriter>> {
    validate_decimal32_and_decimal64(schema, version)?;
    match version {
        ConcreteFileVersion::V1 => open_v1_writer(object_store, schema, base_dir, options).await,
        ConcreteFileVersion::V2_0 | ConcreteFileVersion::V2_1 => {
            open_current_writer(
                move |object_writer, schema, filename, base_id, options| {
                    create_current_file_writer(
                        version,
                        object_writer,
                        schema,
                        filename,
                        base_id,
                        options,
                    )
                },
                object_store,
                schema,
                base_dir,
                options,
            )
            .await
        }
        ConcreteFileVersion::V2_2 | ConcreteFileVersion::V2_3 => {
            let create_file_writer = move |object_writer, schema, filename, base_id, options| {
                create_current_file_writer(
                    version,
                    object_writer,
                    schema,
                    filename,
                    base_id,
                    options,
                )
            };
            if schema.fields_pre_order().any(Field::is_blob_v2) {
                open_current_blob_v2_writer(
                    version,
                    create_file_writer,
                    object_store,
                    schema,
                    base_dir,
                    options,
                )
                .await
            } else {
                open_current_writer(create_file_writer, object_store, schema, base_dir, options)
                    .await
            }
        }
    }
}

pub async fn open_update_writer(
    version: ConcreteFileVersion,
    dataset: &Table,
    schema: &Schema,
    allow_external_blob_outside_bases: bool,
) -> Result<Box<dyn GenericWriter>> {
    open_update_writer_with_options(
        version,
        dataset,
        schema,
        allow_external_blob_outside_bases,
        FileWriterOptions::default(),
    )
    .await
}

pub async fn open_update_writer_with_options(
    version: ConcreteFileVersion,
    dataset: &Table,
    schema: &Schema,
    allow_external_blob_outside_bases: bool,
    file_writer_options: FileWriterOptions,
) -> Result<Box<dyn GenericWriter>> {
    open_update_writer_in_base_with_options(
        version,
        dataset,
        schema,
        allow_external_blob_outside_bases,
        file_writer_options,
        None,
    )
    .await
}

/// Open a data file writer for updating or repacking columns of an existing
/// fragment, optionally targeting a registered non-primary base.
pub async fn open_update_writer_in_base_with_options(
    version: ConcreteFileVersion,
    dataset: &Table,
    schema: &Schema,
    allow_external_blob_outside_bases: bool,
    file_writer_options: FileWriterOptions,
    target_base: Option<&TargetBaseInfo>,
) -> Result<Box<dyn GenericWriter>> {
    if let Some(base_info) = target_base {
        if version == ConcreteFileVersion::V1 {
            return Err(Error::not_supported_source(
                format!(
                    "Writing column files to registered base ID {} requires a V2 file version",
                    base_info.base_id
                )
                .into(),
            ));
        }
        if schema
            .fields_pre_order()
            .any(|field| field.is_blob() || field.is_blob_v2())
        {
            return Err(Error::not_supported_source(
                format!(
                    "Writing Blob columns to registered base ID {} is unsupported",
                    base_info.base_id
                )
                .into(),
            ));
        }
    }
    // Blob v1 columns are stored as Blob v2 from 2.2 on, as `Dataset::write`
    // does. The promoted children take ids above the table's so the file's
    // schema reuses none of them; the commit assigns the manifest's own.
    // On unflagged tables, force `lance.blob.managed` to match the committed
    // table schema so update/column writers cannot stage Managed payloads that
    // cleanup would miss. On already-flagged tables, inherit the table setting
    // when omitted while allowing explicit overrides (such as deep-clone
    // rebinding of existing Managed descriptors after an opt-out).
    let needs_promotion = writes_blob_v2(version)
        && schema
            .fields_pre_order()
            .any(|field| field.is_blob() && !field.is_blob_v2());
    let dataset_managed = dataset.schema().metadata.get(MANAGED_BLOBS_META_KEY);
    let sync_managed_policy = if dataset.manifest.has_managed_blobs() {
        !schema.metadata.contains_key(MANAGED_BLOBS_META_KEY) && dataset_managed.is_some()
    } else {
        schema.metadata.get(MANAGED_BLOBS_META_KEY) != dataset_managed
    };
    let adjusted;
    let schema = if needs_promotion || sync_managed_policy {
        let mut schema = schema.clone();
        if needs_promotion {
            for field in &mut schema.fields {
                field.promote_blob_v2()?;
            }
            schema.try_set_field_id(Some(dataset.manifest.max_field_id()))?;
        }
        if sync_managed_policy {
            match dataset_managed {
                Some(value) => {
                    schema
                        .metadata
                        .insert(MANAGED_BLOBS_META_KEY.to_string(), value.clone());
                }
                None => {
                    schema.metadata.remove(MANAGED_BLOBS_META_KEY);
                }
            }
        }
        adjusted = schema;
        &adjusted
    } else {
        schema
    };
    let external_base_resolver = match version {
        ConcreteFileVersion::V2_2 | ConcreteFileVersion::V2_3 => {
            blob_v2_external_base_resolver(Some(dataset), &WriteParams::default(), schema).await?
        }
        ConcreteFileVersion::V1 | ConcreteFileVersion::V2_0 | ConcreteFileVersion::V2_1 => None,
    };
    let mut options = WriterOptions::update(
        dataset.session().store_registry(),
        external_base_resolver,
        allow_external_blob_outside_bases,
        file_writer_options,
    );
    if let Some(base_info) = target_base {
        options.add_data_dir = base_info.is_dataset_root;
        options.base_id = (base_info.base_id != PRIMARY_BASE_ID).then_some(base_info.base_id);
        open_writer(
            version,
            &base_info.object_store,
            schema,
            &base_info.base_dir,
            options,
        )
        .await
    } else {
        open_writer(
            version,
            &dataset.state.object_store,
            schema,
            &dataset.state.base,
            options,
        )
        .await
    }
}

/// Whether `version` writes blob columns in the Blob v2 layout. Earlier
/// versions only have the legacy layout; 2.2 reads both but writes v2.
pub fn writes_blob_v2(version: ConcreteFileVersion) -> bool {
    match version {
        ConcreteFileVersion::V1 | ConcreteFileVersion::V2_0 | ConcreteFileVersion::V2_1 => false,
        ConcreteFileVersion::V2_2 | ConcreteFileVersion::V2_3 => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::Int32Array;
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use lance_file::format::pb;
    use prost::Message;

    #[tokio::test]
    async fn reserved_file_promotion_checks_data_and_allows_descriptor_map_order() {
        let store = ObjectStore::memory();
        let staging_path = Path::from("staging");
        let final_path = Path::from("reserved");
        let promotion = FilePromotion {
            object_store: store.clone(),
            staging_path: staging_path.clone(),
            final_path: final_path.clone(),
        };
        let field = ArrowField::new("id", DataType::Int32, false).with_metadata(
            [
                ("codec_a".to_string(), "first".to_string()),
                ("codec_b".to_string(), "second".to_string()),
            ]
            .into(),
        );
        let schema = Arc::new(ArrowSchema::new(vec![field]));
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(vec![1, 2]))])
                .unwrap();
        let mut writer = FileWriter::from(
            file_versions::v2_2::Writer::try_new(
                store.create(&staging_path).await.unwrap(),
                Schema::try_from(schema.as_ref()).unwrap(),
                FileWriterOptions::default(),
            )
            .unwrap(),
        );
        // Place a payload byte after the first comparison chunk.
        writer
            .add_global_buffer(Bytes::from(vec![1; 4 * 1024 * 1024 + 1]))
            .await
            .unwrap();
        writer.write_batch(&batch).await.unwrap();
        let written = writer.finish_with_metadata_size().await.unwrap();
        let original = store.read_one_all(&staging_path).await.unwrap();
        promotion.promote(written).await.unwrap();
        store.put(&staging_path, &original).await.unwrap();
        promotion.promote(written).await.unwrap();

        let entry = |key: &str, value: &str| {
            pb::Field {
                metadata: [(key.to_owned(), value.as_bytes().to_vec())].into(),
                ..Default::default()
            }
            .encode_to_vec()
        };
        let first = entry("codec_a", "first");
        let second = entry("codec_b", "second");
        let find = |entry: &[u8]| {
            original
                .windows(entry.len())
                .position(|bytes| bytes == entry)
                .unwrap()
        };
        let first_offset = find(&first);
        let second_offset = find(&second);
        let (start, first_len, end) = if first_offset < second_offset {
            assert_eq!(first_offset + first.len(), second_offset);
            (first_offset, first.len(), second_offset + second.len())
        } else {
            assert_eq!(second_offset + second.len(), first_offset);
            (second_offset, second.len(), first_offset + first.len())
        };
        let mut reordered = original.to_vec();
        reordered[start..end].rotate_left(first_len);
        store.put(&final_path, &reordered).await.unwrap();
        store.put(&staging_path, &original).await.unwrap();
        promotion.promote(written).await.unwrap();
        assert_eq!(
            store.read_one_all(&final_path).await.unwrap().as_ref(),
            reordered
        );

        let value_offset = first_offset + first.len() - 1;
        for offset in [4 * 1024 * 1024, value_offset, original.len() - 1] {
            let mut different = original.to_vec();
            different[offset] ^= 1;
            store.put(&final_path, &different).await.unwrap();
            store.put(&staging_path, &original).await.unwrap();
            let error = promotion.promote(written).await.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            assert_eq!(
                store.read_one_all(&final_path).await.unwrap().as_ref(),
                different
            );
        }
    }

    #[test]
    fn descriptor_comparison_preserves_unknown_fields_and_varint_encoding() {
        let descriptor = |field: Vec<u8>| {
            let mut schema = Vec::new();
            prost::encoding::bytes::encode(1, &field, &mut schema);
            let mut descriptor = Vec::new();
            prost::encoding::bytes::encode(1, &schema, &mut descriptor);
            descriptor
        };
        let staged = descriptor(
            pb::Field {
                parent_id: -1,
                ..Default::default()
            }
            .encode_to_vec(),
        );
        // Prost accepts the shorter int32 representation of -1. The
        // extra field consumes the five bytes that shortened representation
        // saved, so decoded equality plus equal length is insufficient.
        let existing = descriptor(vec![0x20, 0xff, 0xff, 0xff, 0xff, 0x0f, 0xf2, 1, 2, 1, 2]);
        assert_eq!(staged.len(), existing.len());
        assert_eq!(
            pb::FileDescriptor::decode(staged.as_slice()).unwrap(),
            pb::FileDescriptor::decode(existing.as_slice()).unwrap()
        );
        assert!(!file_descriptors_match(&staged, &existing));
    }
}
