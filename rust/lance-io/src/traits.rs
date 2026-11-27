// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{ops::Range, sync::Arc};

use crate::object_store::copy_diagnostics::{CopyDiagnostics, CopyOperation};
use bytes::Bytes;
use futures::{FutureExt, StreamExt, future::BoxFuture, stream::BoxStream};
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::io_stats::IoStatsRecorder;
use lance_derive::async_trait;
use object_store::path::Path;
use prost::Message;
use tokio::io::{AsyncWrite, AsyncWriteExt};

use lance_core::Result;

use crate::object_writer::WriteResult;

pub trait ProtoStruct {
    type Proto: Message;
}

pub type ByteStream = BoxStream<'static, object_store::Result<Bytes>>;

pub(crate) fn checked_usize(value: u64) -> object_store::Result<usize> {
    usize::try_from(value).map_err(|_| object_store::Error::Generic {
        store: "Reader",
        source: format!("byte offset or size {value} exceeds usize::MAX").into(),
    })
}

pub(crate) fn range_length(range: &Range<u64>) -> object_store::Result<u64> {
    range
        .end
        .checked_sub(range.start)
        .ok_or_else(|| object_store::Error::Generic {
            store: "Reader",
            source: format!("invalid byte range {range:?}: start exceeds end").into(),
        })
}

fn usize_range(range: Range<u64>) -> object_store::Result<Range<usize>> {
    Ok(checked_usize(range.start)?..checked_usize(range.end)?)
}

/// A contiguous allocation is limited by isize::MAX even on a 64-bit host.
pub(crate) fn buffer_length(range: &Range<u64>) -> object_store::Result<usize> {
    let len = range_length(range)?;
    isize::try_from(len)
        .map(|len| len as usize)
        .map_err(|_| object_store::Error::Generic {
            store: "Reader",
            source: format!("byte range {range:?} cannot be read into a single buffer").into(),
        })
}

/// A trait for writing to a file on local file system or object store.
#[async_trait]
pub trait Writer: AsyncWrite + Unpin + Send {
    /// Tell the current offset.
    async fn tell(&mut self) -> Result<usize>;

    /// Flush all buffered data and finalize the write, returning metadata about
    /// the written object.
    async fn shutdown(&mut self) -> Result<WriteResult>;

    /// Whether callers should flush the writer after each batch to surface
    /// asynchronous upload errors promptly.
    ///
    /// Cloud multipart writers return `true` so failed background uploads are
    /// attributed to the batch that triggered them. Local buffered writers
    /// return `false` to avoid forcing a blocking `write(2)` syscall on every
    /// batch before [`Self::shutdown`].
    fn needs_batch_flush(&self) -> bool {
        true
    }
}

#[async_trait]
impl Writer for Box<dyn Writer> {
    async fn tell(&mut self) -> Result<usize> {
        self.as_mut().tell().await
    }

    async fn shutdown(&mut self) -> Result<WriteResult> {
        self.as_mut().shutdown().await
    }

    fn needs_batch_flush(&self) -> bool {
        self.as_ref().needs_batch_flush()
    }
}

/// Lance Write Extension.
#[async_trait]
pub trait WriteExt {
    /// Write a Protobuf message to the [Writer], and returns the file position
    /// where the protobuf is written.
    async fn write_protobuf(&mut self, msg: &impl Message) -> Result<usize>;

    async fn write_struct<
        'b,
        M: Message + From<&'b T>,
        T: ProtoStruct<Proto = M> + Send + Sync + 'b,
    >(
        &mut self,
        obj: &'b T,
    ) -> Result<usize> {
        let msg: M = M::from(obj);
        self.write_protobuf(&msg).await
    }
    /// Write magics to the tail of a file before closing the file.
    async fn write_magics(
        &mut self,
        pos: usize,
        major_version: i16,
        minor_version: i16,
        magic: &[u8],
    ) -> Result<()>;

    async fn copy_from_reader(&mut self, reader: &dyn Reader) -> Result<usize>;

    #[deprecated(note = "Use `copy_range_from_reader_u64` for 64-bit file positions and sizes")]
    async fn copy_range_from_reader(
        &mut self,
        reader: &dyn Reader,
        range: Range<usize>,
    ) -> Result<usize>;

    /// Stream a half-open file range into this writer and return the number of bytes copied.
    /// The start, end and cumulative count can exceed the platform's address space.
    #[allow(
        deprecated,
        reason = "Adapt existing implementations of the pointer-sized API"
    )]
    async fn copy_range_from_reader_u64(
        &mut self,
        reader: &dyn Reader,
        range: Range<u64>,
    ) -> Result<u64> {
        range_length(&range)?;
        Ok(self
            .copy_range_from_reader(reader, usize_range(range)?)
            .await? as u64)
    }
}

#[async_trait]
impl<W: Writer + ?Sized> WriteExt for W {
    async fn write_protobuf(&mut self, msg: &impl Message) -> Result<usize> {
        let offset = self.tell().await?;

        let buf = msg.encode_to_vec();

        self.write_u32_le(buf.len() as u32).await?;
        self.write_all(&buf).await?;

        Ok(offset)
    }

    async fn write_magics(
        &mut self,
        pos: usize,
        major_version: i16,
        minor_version: i16,
        magic: &[u8],
    ) -> Result<()> {
        self.write_i64_le(pos as i64).await?;
        self.write_i16_le(major_version).await?;
        self.write_i16_le(minor_version).await?;
        self.write_all(magic).await?;
        Ok(())
    }

    async fn copy_from_reader(&mut self, reader: &dyn Reader) -> Result<usize> {
        copy_reader_with_progress(self, reader, &CopyDiagnostics::default(), |_| {}).await
    }

    async fn copy_range_from_reader(
        &mut self,
        reader: &dyn Reader,
        range: Range<usize>,
    ) -> Result<usize> {
        Ok(checked_usize(
            self.copy_range_from_reader_u64(reader, range.start as u64..range.end as u64)
                .await?,
        )?)
    }

    async fn copy_range_from_reader_u64(
        &mut self,
        reader: &dyn Reader,
        range: Range<u64>,
    ) -> Result<u64> {
        range_length(&range)?;
        let mut stream = reader.get_range_stream_u64(range).await?;
        let mut copied = 0u64;
        while let Some(chunk) = stream.next().await {
            let bytes = chunk?;
            copied = copied
                .checked_add(bytes.len() as u64)
                .ok_or_else(|| lance_core::Error::io("reader byte count exceeds u64::MAX"))?;
            self.write_all(&bytes).await?;
        }
        Ok(copied)
    }
}

pub(crate) async fn copy_reader_with_progress<W: Writer + ?Sized>(
    writer: &mut W,
    reader: &dyn Reader,
    diagnostics: &CopyDiagnostics,
    mut accepted: impl FnMut(usize) + Send,
) -> Result<usize> {
    let mut stream = diagnostics
        .run(CopyOperation::OpenStream, reader.get_stream())
        .await?;
    let mut copied = 0usize;
    while let Some(bytes) = diagnostics
        .run(CopyOperation::ReadStream { offset: copied }, async {
            stream.next().await.transpose()
        })
        .await?
    {
        let next = copied
            .checked_add(bytes.len())
            .ok_or_else(|| lance_core::Error::io("copied byte count exceeds usize::MAX"))?;
        diagnostics
            .run(
                CopyOperation::Write { offset: copied },
                writer.write_all(&bytes),
            )
            .await?;
        copied = next;
        accepted(copied);
    }
    Ok(copied)
}

pub trait Reader: std::fmt::Debug + Send + Sync + DeepSizeOf {
    /// The pool admitting this reader's raw buffers, if configured. Callers
    /// should share it for reassembly and decode workspace instead of creating
    /// another allowance. This does not imply decoded arrays are accounted.
    #[doc(hidden)]
    fn memory_reserver(
        &self,
    ) -> Option<std::sync::Arc<dyn lance_core::utils::memory::MemoryReserver>> {
        None
    }

    /// Admit read buffers before allocation and retain their reservations with
    /// returned bytes and detached I/O. Configure once before submitting reads.
    /// Unsupported readers fail explicitly instead of wrapping an unaccounted read.
    #[doc(hidden)]
    fn configure_memory_reserver(
        &mut self,
        _pool: std::sync::Arc<dyn lance_core::utils::memory::MemoryReserver>,
    ) -> Result<()> {
        Err(lance_core::Error::not_supported(format!(
            "reader {} does not support resource-aware I/O",
            std::any::type_name::<Self>(),
        )))
    }

    fn path(&self) -> &Path;

    /// Suggest optimal I/O size per storage device.
    fn block_size(&self) -> usize;

    /// Suggest optimal I/O parallelism per storage device.
    fn io_parallelism(&self) -> usize;

    /// Object/File Size.
    #[deprecated(note = "Use `size_u64` for 64-bit file positions and sizes")]
    fn size(&self) -> BoxFuture<'_, object_store::Result<usize>>;

    /// Read a range of bytes from the object.
    ///
    /// TODO: change to read_at()?
    #[deprecated(note = "Use `get_range_u64` for 64-bit file positions and sizes")]
    fn get_range(&self, range: Range<usize>) -> BoxFuture<'static, object_store::Result<Bytes>>;

    /// Read a range while reporting Lance-visible transport attempts.
    ///
    /// Readers without transport-level visibility keep the default behavior.
    #[deprecated(note = "Use `get_range_with_stats_u64` for 64-bit file positions and sizes")]
    fn get_range_with_stats(
        &self,
        range: Range<usize>,
        _stats: Arc<dyn IoStatsRecorder>,
    ) -> BoxFuture<'static, object_store::Result<Bytes>> {
        self.get_range_u64(range.start as u64..range.end as u64)
    }

    /// Return the object length in bytes, including objects larger than the address space.
    #[allow(
        deprecated,
        reason = "Adapt existing implementations of the pointer-sized API"
    )]
    fn size_u64(&self) -> BoxFuture<'_, object_store::Result<u64>> {
        self.size()
            .map(|result| result.map(|size| size as u64))
            .boxed()
    }

    /// Read a half-open byte range. Only the returned buffer needs to fit in memory.
    ///
    /// ```
    /// # use lance_io::traits::Reader;
    /// # async fn example(reader: &dyn Reader) -> object_store::Result<()> {
    /// let offset = 1u64 << 32;
    /// let bytes = reader.get_range_u64(offset..offset + 16).await?;
    /// # Ok(()) }
    /// ```
    #[allow(
        deprecated,
        reason = "Adapt existing implementations of the pointer-sized API"
    )]
    fn get_range_u64(&self, range: Range<u64>) -> BoxFuture<'static, object_store::Result<Bytes>> {
        match buffer_length(&range).and_then(|_| usize_range(range)) {
            Ok(range) => self.get_range(range),
            Err(error) => futures::future::ready(Err(error)).boxed(),
        }
    }

    /// Attempt to read a half-open byte range synchronously without entering
    /// the async I/O scheduler or blocking thread pool.
    ///
    /// Returns `Some(result)` when the bytes can be served immediately (for
    /// example from an in-memory store or a Linux page-cache hit via
    /// `preadv2(RWF_NOWAIT)`), and `None` when the caller should fall back to
    /// asynchronous I/O.
    fn try_get_range_sync(&self, _range: Range<u64>) -> Option<object_store::Result<Bytes>> {
        None
    }

    /// Async fallback for [`Self::get_range_u64`] after the caller already
    /// probed [`Self::try_get_range_sync`] for `range` and observed `None`.
    ///
    /// Readers whose [`Self::get_range_u64`] starts with a synchronous cache
    /// probe can override this to skip repeating that probe on a miss.
    fn get_range_after_sync_miss_u64(
        &self,
        range: Range<u64>,
    ) -> BoxFuture<'static, object_store::Result<Bytes>> {
        self.get_range_u64(range)
    }

    /// Async fallback for [`Self::get_range_with_stats_u64`] after the caller
    /// already probed [`Self::try_get_range_sync`] for `range` and observed `None`.
    fn get_range_with_stats_after_sync_miss_u64(
        &self,
        range: Range<u64>,
        stats: Arc<dyn IoStatsRecorder>,
    ) -> BoxFuture<'static, object_store::Result<Bytes>> {
        self.get_range_with_stats_u64(range, stats)
    }

    /// Read a file range while reporting transport attempts to the supplied recorder.
    #[allow(
        deprecated,
        reason = "Adapt existing implementations of the pointer-sized API"
    )]
    fn get_range_with_stats_u64(
        &self,
        range: Range<u64>,
        stats: Arc<dyn IoStatsRecorder>,
    ) -> BoxFuture<'static, object_store::Result<Bytes>> {
        if let Err(error) = buffer_length(&range) {
            return futures::future::ready(Err(error)).boxed();
        }
        if let Ok(narrow) = usize_range(range.clone()) {
            self.get_range_with_stats(narrow, stats)
        } else {
            self.get_range_u64(range)
        }
    }

    /// Stream a half-open file range with 64-bit endpoints.
    /// Existing readers retain their streaming behavior for representable endpoints.
    #[allow(
        deprecated,
        reason = "Adapt existing implementations of the pointer-sized API"
    )]
    fn get_range_stream_u64(
        &self,
        range: Range<u64>,
    ) -> BoxFuture<'_, object_store::Result<ByteStream>> {
        if let Err(error) = range_length(&range) {
            return futures::future::ready(Err(error)).boxed();
        }
        match usize_range(range.clone()) {
            Ok(narrow) => self.get_range_stream(narrow),
            Err(_) => Box::pin(async move {
                let bytes = self.get_range_u64(range).await?;
                Ok(futures::stream::once(async move { Ok(bytes) }).boxed())
            }),
        }
    }

    /// Read all bytes from the object.
    ///
    /// By default this reads the size in a separate IOP but some implementations
    /// may not need the size beforehand.
    fn get_all(&self) -> BoxFuture<'_, object_store::Result<Bytes>>;

    /// Read the entire object as a byte stream.
    ///
    /// [`CloudObjectReader`](crate::object_reader::CloudObjectReader) uses its
    /// configured download retry budget for request and body failures. A failed
    /// body resumes at the first undelivered byte, pinned to the initial ETag or
    /// object version using a condition supported by the provider. Without a
    /// supported condition and identifier, the original body error propagates
    /// instead of risking a read that combines different objects.
    fn get_stream(&self) -> BoxFuture<'_, object_store::Result<ByteStream>> {
        Box::pin(async move {
            let bytes = self.get_all().await?;
            Ok(futures::stream::once(async move { Ok(bytes) }).boxed())
        })
    }

    /// Read a byte range as a byte stream.
    ///
    /// Cloud readers use the same retry behavior as [`Self::get_stream`], with
    /// resumed requests bounded by the original response range.
    #[deprecated(note = "Use `get_range_stream_u64` for 64-bit file positions and sizes")]
    fn get_range_stream(
        &self,
        range: Range<usize>,
    ) -> BoxFuture<'_, object_store::Result<ByteStream>> {
        Box::pin(async move {
            let bytes = self
                .get_range_u64(range.start as u64..range.end as u64)
                .await?;
            Ok(futures::stream::once(async move { Ok(bytes) }).boxed())
        })
    }
}
