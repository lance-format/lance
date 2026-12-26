// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{ops::Range, sync::Arc};

use crate::storage::copy_diagnostics::{CopyDiagnostics, CopyOperation};
use crate::storage::{Error as StorageError, Path, Result as StorageResult};
use bytes::Bytes;
use futures::{FutureExt, StreamExt, future::BoxFuture, stream::BoxStream};
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::io_stats::IoStatsRecorder;
use lance_derive::async_trait;
use prost::Message;
use tokio::io::{AsyncWrite, AsyncWriteExt};

use lance_core::Result;

use crate::object_writer::WriteResult;

pub trait ProtoStruct {
    type Proto: Message;
}

pub type ByteStream = BoxStream<'static, StorageResult<Bytes>>;

/// Default chunk size for bounded streaming reads.
pub const DEFAULT_BOUNDED_STREAM_CHUNK_SIZE: usize = 4 * 1024 * 1024;

/// Stream `range` from `reader` in bounded sequential chunks.
///
/// At most one chunk is in flight at a time. Each chunk is validated against
/// the requested length; a short or oversized read terminates the stream with
/// an error.
pub fn stream_reader_range_u64(
    reader: Arc<dyn Reader>,
    range: Range<u64>,
    chunk_size: usize,
) -> StorageResult<ByteStream> {
    if chunk_size == 0 {
        return Err(StorageError::InvalidInput {
            source: Box::new(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "chunk_size must be greater than 0",
            )),
        });
    }
    if range.start > range.end {
        return Err(StorageError::InvalidInput {
            source: Box::new(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("invalid byte range {range:?}: start exceeds end"),
            )),
        });
    }
    if range.is_empty() {
        return Ok(futures::stream::empty::<StorageResult<Bytes>>().boxed());
    }
    let chunk_size = chunk_size as u64;
    Ok(futures::stream::try_unfold(
        (reader, range.start, range.end),
        move |(reader, start, end)| async move {
            if start >= end {
                return Ok(None);
            }
            let next = start.saturating_add(chunk_size).min(end);
            let bytes = reader.get_range_u64(start..next).await?;
            let expected = next - start;
            if bytes.len() as u64 != expected {
                return Err(StorageError::Generic {
                    store: "stream_reader_range_u64",
                    source: Box::new(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        format!(
                            "short or mismatched read for range {start}..{next}: expected {expected} bytes, got {}",
                            bytes.len()
                        ),
                    )),
                });
            }
            Ok(Some((bytes, (reader, next, end))))
        },
    )
    .boxed())
}

pub(crate) fn checked_usize(value: u64) -> StorageResult<usize> {
    usize::try_from(value).map_err(|_| StorageError::Generic {
        store: "Reader",
        source: format!("byte offset or size {value} exceeds usize::MAX").into(),
    })
}

pub(crate) fn range_length(range: &Range<u64>) -> StorageResult<u64> {
    range
        .end
        .checked_sub(range.start)
        .ok_or_else(|| StorageError::Generic {
            store: "Reader",
            source: format!("invalid byte range {range:?}: start exceeds end").into(),
        })
}

fn usize_range(range: Range<u64>) -> StorageResult<Range<usize>> {
    Ok(checked_usize(range.start)?..checked_usize(range.end)?)
}

/// A contiguous allocation is limited by isize::MAX even on a 64-bit host.
pub(crate) fn buffer_length(range: &Range<u64>) -> StorageResult<usize> {
    let len = range_length(range)?;
    isize::try_from(len)
        .map(|len| len as usize)
        .map_err(|_| StorageError::Generic {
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
    fn path(&self) -> &Path;

    /// Suggest optimal I/O size per storage device.
    fn block_size(&self) -> usize;

    /// Suggest optimal I/O parallelism per storage device.
    fn io_parallelism(&self) -> usize;

    /// Object/File Size.
    #[deprecated(note = "Use `size_u64` for 64-bit file positions and sizes")]
    fn size(&self) -> BoxFuture<'_, StorageResult<usize>>;

    /// Read a range of bytes from the object.
    ///
    /// TODO: change to read_at()?
    #[deprecated(note = "Use `get_range_u64` for 64-bit file positions and sizes")]
    fn get_range(&self, range: Range<usize>) -> BoxFuture<'static, StorageResult<Bytes>>;

    /// Read a range while reporting Lance-visible transport attempts.
    ///
    /// Readers without transport-level visibility keep the default behavior.
    #[deprecated(note = "Use `get_range_with_stats_u64` for 64-bit file positions and sizes")]
    fn get_range_with_stats(
        &self,
        range: Range<usize>,
        _stats: Arc<dyn IoStatsRecorder>,
    ) -> BoxFuture<'static, StorageResult<Bytes>> {
        self.get_range_u64(range.start as u64..range.end as u64)
    }

    /// Return the object length in bytes, including objects larger than the address space.
    #[allow(
        deprecated,
        reason = "Adapt existing implementations of the pointer-sized API"
    )]
    fn size_u64(&self) -> BoxFuture<'_, StorageResult<u64>> {
        self.size()
            .map(|result| result.map(|size| size as u64))
            .boxed()
    }

    /// Read a half-open byte range. Only the returned buffer needs to fit in memory.
    ///
    /// ```
    /// # use lance_io::traits::Reader;
    /// # async fn example(reader: &dyn Reader) -> lance_io::storage::Result<()> {
    /// let offset = 1u64 << 32;
    /// let bytes = reader.get_range_u64(offset..offset + 16).await?;
    /// # Ok(()) }
    /// ```
    #[allow(
        deprecated,
        reason = "Adapt existing implementations of the pointer-sized API"
    )]
    fn get_range_u64(&self, range: Range<u64>) -> BoxFuture<'static, StorageResult<Bytes>> {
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
    fn try_get_range_sync(&self, _range: Range<u64>) -> Option<StorageResult<Bytes>> {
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
    ) -> BoxFuture<'static, StorageResult<Bytes>> {
        self.get_range_u64(range)
    }

    /// Async fallback for [`Self::get_range_with_stats_u64`] after the caller
    /// already probed [`Self::try_get_range_sync`] for `range` and observed `None`.
    fn get_range_with_stats_after_sync_miss_u64(
        &self,
        range: Range<u64>,
        stats: Arc<dyn IoStatsRecorder>,
    ) -> BoxFuture<'static, StorageResult<Bytes>> {
        self.get_range_with_stats_u64(range, stats)
    }

    /// Maximum number of ranges a single [`Self::get_ranges_u64`] call may combine.
    ///
    /// The default of `1` keeps the scheduler on the single-range path, so
    /// existing readers keep their batching, statistics, and concurrency counts.
    fn max_batched_ranges(&self) -> usize {
        1
    }

    /// Maximum total bytes a single batched read call may carry.
    ///
    /// A single range larger than this value is submitted as its own batch.
    fn max_batched_read_bytes(&self) -> u64 {
        u64::MAX
    }

    /// Read multiple half-open byte ranges in order, returning one buffer per range.
    ///
    /// Implementations must return a `'static` future that does not borrow
    /// `&self`. Empty ranges (`start == end`) yield [`Bytes::new()`]. Success
    /// requires `out.len() == ranges.len()` and `out[i].len()` equal to the
    /// corresponding range length. Any sub-read failure fails the whole batch
    /// and returns its first error.
    fn get_ranges_u64(
        &self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'static, StorageResult<Vec<Bytes>>> {
        if ranges.is_empty() {
            return futures::future::ready(Ok(Vec::new())).boxed();
        }
        let futures: Vec<_> = ranges
            .into_iter()
            .map(|range| {
                if range.start == range.end {
                    futures::future::Either::Left(futures::future::ready(Ok(Bytes::new())))
                } else {
                    futures::future::Either::Right(self.get_range_u64(range))
                }
            })
            .collect();
        Box::pin(futures::future::try_join_all(futures))
    }

    /// Batched fallback after the caller already probed [`Self::try_get_range_sync`]
    /// for `ranges[0]` and observed `None`.
    ///
    /// The default implementation skips the probe only for `ranges[0]`. A
    /// caller whose skipped element is not first must split that element into
    /// its own batch or use an interface that carries the skip index.
    fn get_ranges_after_sync_miss_u64(
        &self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'static, StorageResult<Vec<Bytes>>> {
        if ranges.is_empty() {
            return futures::future::ready(Ok(Vec::new())).boxed();
        }
        let mut iter = ranges.into_iter();
        let first = iter.next().unwrap();
        let first_fut = if first.start == first.end {
            futures::future::Either::Left(futures::future::ready(Ok(Bytes::new())))
        } else {
            futures::future::Either::Right(self.get_range_after_sync_miss_u64(first))
        };
        let rest_futs: Vec<_> = iter
            .map(|range| {
                if range.start == range.end {
                    futures::future::Either::Left(futures::future::ready(Ok(Bytes::new())))
                } else {
                    futures::future::Either::Right(self.get_range_u64(range))
                }
            })
            .collect();
        Box::pin(async move {
            let (first_bytes, mut rest_bytes) =
                futures::future::try_join(first_fut, futures::future::try_join_all(rest_futs))
                    .await?;
            let mut out = Vec::with_capacity(1 + rest_bytes.len());
            out.push(first_bytes);
            out.append(&mut rest_bytes);
            Ok(out)
        })
    }

    /// Batched read that forwards transport-attempt statistics to `stats`.
    fn get_ranges_with_stats_u64(
        &self,
        ranges: Vec<Range<u64>>,
        stats: Arc<dyn IoStatsRecorder>,
    ) -> BoxFuture<'static, StorageResult<Vec<Bytes>>> {
        if ranges.is_empty() {
            return futures::future::ready(Ok(Vec::new())).boxed();
        }
        let futures: Vec<_> = ranges
            .into_iter()
            .map(|range| {
                if range.start == range.end {
                    futures::future::Either::Left(futures::future::ready(Ok(Bytes::new())))
                } else {
                    futures::future::Either::Right(
                        self.get_range_with_stats_u64(range, Arc::clone(&stats)),
                    )
                }
            })
            .collect();
        Box::pin(futures::future::try_join_all(futures))
    }

    /// Batched fallback after the caller already probed [`Self::try_get_range_sync`]
    /// for `ranges[0]` and observed `None`, forwarding transport statistics.
    fn get_ranges_with_stats_after_sync_miss_u64(
        &self,
        ranges: Vec<Range<u64>>,
        stats: Arc<dyn IoStatsRecorder>,
    ) -> BoxFuture<'static, StorageResult<Vec<Bytes>>> {
        if ranges.is_empty() {
            return futures::future::ready(Ok(Vec::new())).boxed();
        }
        let mut iter = ranges.into_iter();
        let first = iter.next().unwrap();
        let first_fut = if first.start == first.end {
            futures::future::Either::Left(futures::future::ready(Ok(Bytes::new())))
        } else {
            futures::future::Either::Right(
                self.get_range_with_stats_after_sync_miss_u64(first, Arc::clone(&stats)),
            )
        };
        let rest_futs: Vec<_> = iter
            .map(|range| {
                if range.start == range.end {
                    futures::future::Either::Left(futures::future::ready(Ok(Bytes::new())))
                } else {
                    futures::future::Either::Right(
                        self.get_range_with_stats_u64(range, Arc::clone(&stats)),
                    )
                }
            })
            .collect();
        Box::pin(async move {
            let (first_bytes, mut rest_bytes) =
                futures::future::try_join(first_fut, futures::future::try_join_all(rest_futs))
                    .await?;
            let mut out = Vec::with_capacity(1 + rest_bytes.len());
            out.push(first_bytes);
            out.append(&mut rest_bytes);
            Ok(out)
        })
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
    ) -> BoxFuture<'static, StorageResult<Bytes>> {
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
    fn get_range_stream_u64(&self, range: Range<u64>) -> BoxFuture<'_, StorageResult<ByteStream>> {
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
    fn get_all(&self) -> BoxFuture<'_, StorageResult<Bytes>>;

    /// Read the entire object as a byte stream.
    ///
    /// [`CloudObjectReader`](crate::object_reader::CloudObjectReader) uses its
    /// configured download retry budget for request and body failures. A failed
    /// body resumes at the first undelivered byte, pinned to the initial ETag or
    /// object version using a condition supported by the provider. Without a
    /// supported condition and identifier, the original body error propagates
    /// instead of risking a read that combines different objects.
    fn get_stream(&self) -> BoxFuture<'_, StorageResult<ByteStream>> {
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
    fn get_range_stream(&self, range: Range<usize>) -> BoxFuture<'_, StorageResult<ByteStream>> {
        Box::pin(async move {
            let bytes = self
                .get_range_u64(range.start as u64..range.end as u64)
                .await?;
            Ok(futures::stream::once(async move { Ok(bytes) }).boxed())
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use futures::StreamExt;
    use lance_core::deepsize::DeepSizeOf;

    use super::*;

    type RecordedRequests = Arc<Mutex<Vec<Range<u64>>>>;

    #[derive(Debug)]
    struct RecordingReader {
        path: Path,
        data: Bytes,
        requests: RecordedRequests,
        fail_mode: Option<(u64, &'static str)>,
    }

    impl DeepSizeOf for RecordingReader {
        fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
            self.data.len()
        }
    }

    #[allow(deprecated)]
    impl Reader for RecordingReader {
        fn path(&self) -> &Path {
            &self.path
        }
        fn block_size(&self) -> usize {
            self.data.len().max(1)
        }
        fn io_parallelism(&self) -> usize {
            1
        }
        fn size(&self) -> BoxFuture<'_, StorageResult<usize>> {
            Box::pin(async move { Ok(self.data.len()) })
        }
        fn size_u64(&self) -> BoxFuture<'_, StorageResult<u64>> {
            Box::pin(async move { Ok(self.data.len() as u64) })
        }
        fn get_range(&self, range: Range<usize>) -> BoxFuture<'static, StorageResult<Bytes>> {
            let data = self.data.clone();
            Box::pin(async move { Ok(data.slice(range)) })
        }
        fn get_range_u64(&self, range: Range<u64>) -> BoxFuture<'static, StorageResult<Bytes>> {
            self.requests.lock().unwrap().push(range.clone());
            let data = self.data.clone();
            let fail_mode = self.fail_mode;
            Box::pin(async move {
                if let Some((offset, mode)) = fail_mode
                    && range.start == offset
                {
                    return Ok(match mode {
                        "short" => data.slice(range.start as usize..range.end as usize - 1),
                        "zero" => Bytes::new(),
                        "long" => Bytes::from(vec![0u8; (range.end - range.start + 1) as usize]),
                        _ => unreachable!(),
                    });
                }
                Ok(data.slice(range.start as usize..range.end as usize))
            })
        }
        fn get_all(&self) -> BoxFuture<'_, StorageResult<Bytes>> {
            Box::pin(async move { Ok(self.data.clone()) })
        }
    }

    fn reader(
        data: &[u8],
        fail_mode: Option<(u64, &'static str)>,
    ) -> (Arc<dyn Reader>, RecordedRequests) {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let r = RecordingReader {
            path: Path::from("test"),
            data: Bytes::copy_from_slice(data),
            requests: requests.clone(),
            fail_mode,
        };
        (Arc::new(r), requests)
    }

    #[tokio::test]
    async fn test_stream_reader_range_u64_validation() {
        let (r, _) = reader(b"abcdefgh", None);
        let err = stream_reader_range_u64(r.clone(), 0..4, 0).err().unwrap();
        assert!(matches!(err, StorageError::InvalidInput { .. }));
        let err = stream_reader_range_u64(r.clone(), Range { start: 5, end: 4 }, 2)
            .err()
            .unwrap();
        assert!(matches!(err, StorageError::InvalidInput { .. }));
        let mut stream = stream_reader_range_u64(r, 3..3, 2).unwrap();
        assert!(stream.next().await.is_none());
    }

    #[tokio::test]
    async fn test_stream_reader_range_u64_chunks_and_reassembles() {
        let data: Vec<u8> = (0..25u8).collect();
        let (r, requests) = reader(&data, None);
        let mut stream = stream_reader_range_u64(r, 3..23, 7).unwrap();
        let mut out = Vec::new();
        while let Some(chunk) = stream.next().await {
            out.extend_from_slice(&chunk.unwrap());
        }
        assert_eq!(out, data[3..23]);
        assert_eq!(*requests.lock().unwrap(), vec![3..10, 10..17, 17..23]);
    }

    #[tokio::test]
    async fn test_stream_reader_range_u64_rejects_short_zero_and_long() {
        for (mode, offset) in [("short", 0u64), ("zero", 0), ("long", 0)] {
            let (r, requests) = reader(b"abcdefgh", Some((offset, mode)));
            let mut stream = stream_reader_range_u64(r, 0..8, 4).unwrap();
            let first = stream.next().await.unwrap();
            assert!(first.is_err(), "mode {mode} must fail the stream");
            assert_eq!(requests.lock().unwrap().len(), 1);
        }
        // A failure in a later chunk is also reported.
        let (r, _) = reader(b"abcdefgh", Some((4, "short")));
        let mut stream = stream_reader_range_u64(r, 0..8, 4).unwrap();
        assert!(stream.next().await.unwrap().is_ok());
        assert!(stream.next().await.unwrap().is_err());
    }

    #[derive(Debug, Default)]
    struct MethodLog {
        plain: Mutex<Vec<Range<u64>>>,
        after_miss: Mutex<Vec<Range<u64>>>,
        stats: Mutex<Vec<Range<u64>>>,
        stats_after_miss: Mutex<Vec<Range<u64>>>,
    }

    #[derive(Debug)]
    struct MethodProbeReader {
        path: Path,
        data: Bytes,
        log: Arc<MethodLog>,
    }

    impl DeepSizeOf for MethodProbeReader {
        fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
            self.data.len()
        }
    }

    impl MethodProbeReader {
        fn slice(&self, range: &Range<u64>) -> StorageResult<Bytes> {
            if range.start > range.end || range.end > self.data.len() as u64 {
                return Err(StorageError::Generic {
                    store: "MethodProbeReader",
                    source: format!("invalid range {range:?} for {} bytes", self.data.len()).into(),
                });
            }
            Ok(self.data.slice(range.start as usize..range.end as usize))
        }
    }

    #[allow(deprecated)]
    impl Reader for MethodProbeReader {
        fn path(&self) -> &Path {
            &self.path
        }
        fn block_size(&self) -> usize {
            self.data.len().max(1)
        }
        fn io_parallelism(&self) -> usize {
            1
        }
        fn size(&self) -> BoxFuture<'_, StorageResult<usize>> {
            Box::pin(async move { Ok(self.data.len()) })
        }
        fn size_u64(&self) -> BoxFuture<'_, StorageResult<u64>> {
            Box::pin(async move { Ok(self.data.len() as u64) })
        }
        fn get_range(&self, range: Range<usize>) -> BoxFuture<'static, StorageResult<Bytes>> {
            self.get_range_u64(range.start as u64..range.end as u64)
        }
        fn get_range_u64(&self, range: Range<u64>) -> BoxFuture<'static, StorageResult<Bytes>> {
            self.log.plain.lock().unwrap().push(range.clone());
            let result = self.slice(&range);
            Box::pin(async move { result })
        }
        fn get_range_after_sync_miss_u64(
            &self,
            range: Range<u64>,
        ) -> BoxFuture<'static, StorageResult<Bytes>> {
            self.log.after_miss.lock().unwrap().push(range.clone());
            let result = self.slice(&range);
            Box::pin(async move { result })
        }
        fn get_range_with_stats_u64(
            &self,
            range: Range<u64>,
            stats: Arc<dyn IoStatsRecorder>,
        ) -> BoxFuture<'static, StorageResult<Bytes>> {
            self.log.stats.lock().unwrap().push(range.clone());
            stats.record_request(std::slice::from_ref(&range));
            let result = self.slice(&range);
            Box::pin(async move { result })
        }
        fn get_range_with_stats_after_sync_miss_u64(
            &self,
            range: Range<u64>,
            stats: Arc<dyn IoStatsRecorder>,
        ) -> BoxFuture<'static, StorageResult<Bytes>> {
            self.log
                .stats_after_miss
                .lock()
                .unwrap()
                .push(range.clone());
            stats.record_request(std::slice::from_ref(&range));
            let result = self.slice(&range);
            Box::pin(async move { result })
        }
        fn get_all(&self) -> BoxFuture<'_, StorageResult<Bytes>> {
            Box::pin(async move { Ok(self.data.clone()) })
        }
    }

    #[derive(Debug, Default)]
    struct CountingStats(AtomicUsize);

    impl IoStatsRecorder for CountingStats {
        fn record_request(&self, _ranges: &[Range<u64>]) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn method_probe_reader() -> (MethodProbeReader, Arc<MethodLog>) {
        let log = Arc::new(MethodLog::default());
        (
            MethodProbeReader {
                path: Path::from("method-probe"),
                data: Bytes::from_static(b"abcdefghijkl"),
                log: log.clone(),
            },
            log,
        )
    }

    #[tokio::test]
    async fn default_batch_readers_preserve_order_empties_and_method_selection() {
        let (reader, log) = method_probe_reader();
        assert_eq!(reader.max_batched_ranges(), 1);
        assert_eq!(reader.max_batched_read_bytes(), u64::MAX);
        assert!(reader.get_ranges_u64(vec![]).await.unwrap().is_empty());

        let out = reader
            .get_ranges_u64(vec![1..3, 5..5, 8..11, 0..2])
            .await
            .unwrap();
        assert_eq!(
            out,
            vec![
                Bytes::from_static(b"bc"),
                Bytes::new(),
                Bytes::from_static(b"ijk"),
                Bytes::from_static(b"ab"),
            ]
        );
        assert_eq!(*log.plain.lock().unwrap(), vec![1..3, 8..11, 0..2]);

        log.plain.lock().unwrap().clear();
        let out = reader
            .get_ranges_after_sync_miss_u64(vec![2..4, 6..6, 6..8])
            .await
            .unwrap();
        assert_eq!(
            out,
            vec![
                Bytes::from_static(b"cd"),
                Bytes::new(),
                Bytes::from_static(b"gh"),
            ]
        );
        assert_eq!(*log.after_miss.lock().unwrap(), vec![2..4]);
        assert_eq!(*log.plain.lock().unwrap(), vec![6..8]);

        // An empty first range has no probe to skip.
        log.after_miss.lock().unwrap().clear();
        log.plain.lock().unwrap().clear();
        let out = reader
            .get_ranges_after_sync_miss_u64(vec![4..4, 1..2])
            .await
            .unwrap();
        assert_eq!(out, vec![Bytes::new(), Bytes::from_static(b"b")]);
        assert!(log.after_miss.lock().unwrap().is_empty());
        assert_eq!(*log.plain.lock().unwrap(), vec![1..2]);

        let stats = Arc::new(CountingStats::default());
        let out = reader
            .get_ranges_with_stats_u64(vec![0..2, 3..3, 4..6], stats.clone())
            .await
            .unwrap();
        assert_eq!(
            out,
            vec![
                Bytes::from_static(b"ab"),
                Bytes::new(),
                Bytes::from_static(b"ef"),
            ]
        );
        assert_eq!(*log.stats.lock().unwrap(), vec![0..2, 4..6]);
        assert_eq!(stats.0.load(Ordering::Relaxed), 2);

        log.stats.lock().unwrap().clear();
        let stats = Arc::new(CountingStats::default());
        let out = reader
            .get_ranges_with_stats_after_sync_miss_u64(vec![5..7, 8..10], stats.clone())
            .await
            .unwrap();
        assert_eq!(
            out,
            vec![Bytes::from_static(b"fg"), Bytes::from_static(b"ij")]
        );
        assert_eq!(*log.stats_after_miss.lock().unwrap(), vec![5..7]);
        assert_eq!(*log.stats.lock().unwrap(), vec![8..10]);
        assert_eq!(stats.0.load(Ordering::Relaxed), 2);

        let stats = Arc::new(CountingStats::default());
        assert!(
            reader
                .get_ranges_with_stats_after_sync_miss_u64(vec![], stats.clone())
                .await
                .unwrap()
                .is_empty()
        );
        assert_eq!(stats.0.load(Ordering::Relaxed), 0);
    }
}
