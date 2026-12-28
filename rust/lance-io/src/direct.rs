// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Local file reads with `O_DIRECT` (Linux only).
//!
//! Enabled by opening a dataset or file with the `file+direct://` URI scheme
//! instead of `file://`. Reads bypass the OS page cache: data goes straight
//! from the device into an aligned buffer owned by the returned [`Bytes`],
//! with no copy out of the page cache and no page-cache insertion.
//!
//! Buffered reads of large files at high concurrency spend most of their
//! kernel time spinning on page-cache locks (the memcg LRU lock and each
//! file's page-cache lock, taken for every folio readahead inserts). Direct
//! reads avoid both, and a single large `pread` is submitted to the block
//! layer all at once rather than one readahead window at a time.
//!
//! Trade-offs: nothing is cached, so re-reading a file always goes to the
//! device, and a warm page cache does not help. Reads of a file that has
//! dirty cached pages force those pages to be written back first, so use
//! this scheme for data that is not being written concurrently. Writes
//! through a `file+direct://` store are ordinary buffered writes.
//!
//! `O_DIRECT` requires the file offset, length and buffer address to be
//! aligned to the alignment the kernel and file system require. On Linux 6.1+
//! the reader probes this per file with `statx(STATX_DIOALIGN)`, so 512-byte
//! devices are not widened to 4 KiB and 16 KiB/64 KiB page kernels use larger
//! alignments; [`DIRECT_IO_ALIGN`] is the fallback when the kernel does not
//! report it. Each read is widened to the offset alignment boundaries, and the
//! requested range is returned as a slice of the aligned buffer. If the file
//! system rejects `O_DIRECT` (e.g. tmpfs) or `statx` reports that `O_DIRECT`
//! is unsupported on the file, the reader falls back to buffered reads with a
//! one-time warning.

use std::alloc::{Layout, alloc, dealloc};
use std::fs::{File, OpenOptions};
use std::io::ErrorKind;
use std::ops::Range;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::storage::{Path, Result as StorageResult};
use bytes::Bytes;
use futures::future::BoxFuture;
use futures::stream::{self, StreamExt};
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::allocation_extent::{ExtentRegistration, MAX_READ_PADDING, register_extent};
use lance_core::{Error, Result};
use tokio::sync::OnceCell;
use tracing::instrument;

use crate::local::{LocalObjectReader, join_local_io, to_local_path};
use crate::storage::DIRECT_IO_MIN_IOP_SIZE;
use crate::traits::{ByteStream, Reader, buffer_length, checked_usize, range_length};
use crate::utils::tracking_store::IOTracker;

/// Fallback alignment for direct reads when the kernel does not report a
/// per-file alignment via `STATX_DIOALIGN`: file offsets, lengths and buffer
/// addresses are multiples of this. 4 KiB satisfies devices with 512-byte and
/// 4 KiB logical blocks.
pub const DIRECT_IO_ALIGN: usize = 4096;

// `MAX_READ_PADDING` is the padding of a read widened to the fallback alignment (two
// units), plus the spare bytes of a pool block that had to be over-allocated to align it
// (one unit).
const _: () = assert!(MAX_READ_PADDING == 3 * DIRECT_IO_ALIGN);

/// Minimum alignment of the buffer allocated for a direct read.
///
/// Matches the 64-byte Arrow/Lance buffer alignment so the allocation base
/// never drops below it when `STATX_DIOALIGN` reports a small
/// `stx_dio_mem_align` (e.g. 4). The returned slice's final alignment still
/// depends on `range.start - aligned.start`.
const MIN_DIRECT_BUF_ALIGN: usize = 64;

/// Minimum chunk size for streaming `O_DIRECT` reads (`get_stream` /
/// `get_range_stream_u64`), bounding per-stream buffer allocations while
/// amortizing blocking-pool dispatch.
const DIRECT_STREAM_MIN_CHUNK_SIZE: usize = 4 * 1024 * 1024;

/// Maximum chunk size for streaming `O_DIRECT` reads, matching
/// [`DIRECT_IO_MIN_IOP_SIZE`] so oversized `block_size` hints (e.g.
/// `usize::MAX`) neither overflow alignment rounding nor cause unbounded
/// single-chunk allocations.
const DIRECT_STREAM_MAX_CHUNK_SIZE: usize = DIRECT_IO_MIN_IOP_SIZE as usize;

const _: () = {
    assert!(DIRECT_STREAM_MIN_CHUNK_SIZE > 0);
    assert!(DIRECT_STREAM_MIN_CHUNK_SIZE <= DIRECT_STREAM_MAX_CHUNK_SIZE);
    assert!(DIRECT_STREAM_MIN_CHUNK_SIZE.is_multiple_of(DIRECT_IO_ALIGN));
    assert!(DIRECT_STREAM_MAX_CHUNK_SIZE.is_multiple_of(DIRECT_IO_ALIGN));
    assert!(MIN_DIRECT_BUF_ALIGN.is_power_of_two());
    assert!(MIN_DIRECT_BUF_ALIGN <= DIRECT_IO_ALIGN);
};

static FALLBACK_WARNED: AtomicBool = AtomicBool::new(false);

/// Alignment required for `O_DIRECT` reads of a file, probed once when the
/// reader is opened so the read path issues no extra syscalls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DioAlign {
    /// Required alignment of the buffer address.
    mem_align: usize,
    /// Required alignment of the file offset and read length.
    offset_align: usize,
}

/// Alignment used when the kernel does not support `STATX_DIOALIGN` or the
/// `statx` call fails.
///
/// Rounds the system page size up to [`DIRECT_IO_ALIGN`] and applies it to
/// both memory and offsets: it is the conservative bound on kernels without
/// `STATX_DIOALIGN`, and equals [`DIRECT_IO_ALIGN`] on 4 KiB page kernels.
fn fallback_dio_align() -> DioAlign {
    // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions and only returns the
    // page size, or -1 on error.
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page_size = usize::try_from(page_size)
        .ok()
        .filter(|&size| size.is_power_of_two() && size <= DIRECT_STREAM_MAX_CHUNK_SIZE);
    let align = page_size.map_or(DIRECT_IO_ALIGN, |size| size.max(DIRECT_IO_ALIGN));
    DioAlign {
        mem_align: align,
        offset_align: align,
    }
}

/// Resolve the `O_DIRECT` alignment from `statx` fields.
///
/// Returns `Some(fallback())` when `STATX_DIOALIGN` is not reported by the
/// kernel, and `None` when the kernel reports `O_DIRECT` is unsupported for
/// the file or an unusable alignment, so the caller can fall back to buffered
/// reads.
fn resolve_statx_dio_align(
    mask: u32,
    raw_mem_align: u32,
    raw_offset_align: u32,
    fallback: impl FnOnce() -> DioAlign,
) -> Option<DioAlign> {
    if mask & libc::STATX_DIOALIGN == 0 {
        return Some(fallback());
    }
    if raw_mem_align == 0 || raw_offset_align == 0 {
        // The kernel explicitly reports that O_DIRECT is not supported here.
        return None;
    }
    let mem_align = usize::try_from(raw_mem_align).ok()?;
    let offset_align = usize::try_from(raw_offset_align).ok()?;
    let is_valid = |align: usize| align.is_power_of_two() && align <= DIRECT_STREAM_MAX_CHUNK_SIZE;
    if !is_valid(mem_align) || !is_valid(offset_align) {
        return None;
    }
    Some(DioAlign {
        mem_align,
        offset_align,
    })
}

/// Probes the `O_DIRECT` alignment of an open file with
/// `statx(STATX_DIOALIGN)`.
///
/// Returns `None` when the kernel reports `O_DIRECT` is unsupported on the
/// file or an unusable alignment, and the fallback alignment when the kernel
/// does not support `STATX_DIOALIGN` or the `statx` call fails (e.g. `ENOSYS`
/// or a seccomp sandbox).
fn probe_dio_align(file: &File) -> Option<DioAlign> {
    // SAFETY: `MaybeUninit::zeroed()` is valid storage for `statx`; the kernel
    // writes the struct when the call returns 0, and we only read it after
    // checking the return value.
    let mut stx = std::mem::MaybeUninit::<libc::statx>::zeroed();
    // SAFETY: `file.as_raw_fd()` is a valid open fd, `c""` is a valid NUL-
    // terminated empty path with `AT_EMPTY_PATH`, and `stx` points to a
    // writable `libc::statx`.
    let ret = unsafe {
        libc::statx(
            file.as_raw_fd(),
            c"".as_ptr(),
            libc::AT_EMPTY_PATH,
            libc::STATX_DIOALIGN,
            stx.as_mut_ptr(),
        )
    };
    if ret != 0 {
        return Some(fallback_dio_align());
    }
    // SAFETY: `statx` returned 0, so it initialized the buffer.
    let stx = unsafe { stx.assume_init() };
    resolve_statx_dio_align(
        stx.stx_mask,
        stx.stx_dio_mem_align,
        stx.stx_dio_offset_align,
        fallback_dio_align,
    )
}

/// `range` widened outward to multiples of `align` (a power of two).
fn aligned_range(range: &Range<u64>, align: u64) -> Range<u64> {
    let start = range.start & !(align - 1);
    let end = range.end.div_ceil(align) * align;
    start..end
}

/// A heap buffer aligned to `mem_align`, owned by the [`Bytes`] it is wrapped
/// in.
struct AlignedBuf {
    ptr: NonNull<u8>,
    layout: Layout,
    /// Size of the allocation behind `ptr`: the layout's for a heap buffer, the size the
    /// pool reported for a loan (which can be larger than `layout`), or `None` for a loan
    /// whose pool did not report it.
    capacity: Option<usize>,
    /// Bytes written so far; only this prefix is exposed through `AsRef`.
    filled: usize,
    /// Set when the memory came from the pool installed through
    /// [`crate::buffer_pool`]; called instead of freeing with `layout`.
    release: Option<Box<dyn FnOnce() + Send + Sync>>,
    /// Set by [`Self::record_extent`] for reads whose padding is
    /// within [`MAX_READ_PADDING`]. Dropped before the memory is released, in [`Drop`].
    extent: Option<ExtentRegistration>,
}

// SAFETY: `AlignedBuf` exclusively owns its allocation; nothing else aliases
// it, so moving it to another thread is sound.
unsafe impl Send for AlignedBuf {}
// SAFETY: shared access only reads the filled prefix (through `AsRef`); writes
// need `&mut self`.
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    fn new(len: usize, mem_align: usize) -> std::io::Result<Self> {
        let buf_align = mem_align.max(MIN_DIRECT_BUF_ALIGN);
        let layout = Layout::from_size_align(len, buf_align)
            .map_err(|err| std::io::Error::new(ErrorKind::InvalidInput, err))?;
        // `len` is non-zero: callers return early for empty ranges.
        debug_assert!(len > 0);
        // The pool only guarantees 4096-byte alignment, which satisfies every
        // validated power-of-two `buf_align` up to `DIRECT_IO_ALIGN`.
        if buf_align <= DIRECT_IO_ALIGN
            && let Some(pooled) = crate::buffer_pool::try_alloc(len)
        {
            if pooled.capacity.is_none_or(|capacity| capacity >= len) {
                return Ok(Self {
                    ptr: pooled.ptr,
                    layout,
                    capacity: pooled.capacity,
                    filled: 0,
                    release: Some(pooled.release),
                    extent: None,
                });
            }
            // The loan reports less than was asked for, which breaks the allocator's
            // contract. Give it back and read into the heap instead.
            (pooled.release)();
        }
        // SAFETY: `layout` has a non-zero size.
        let ptr = unsafe { alloc(layout) };
        let ptr = NonNull::new(ptr).ok_or_else(|| {
            std::io::Error::new(
                ErrorKind::OutOfMemory,
                format!("failed to allocate {len} bytes for a direct read"),
            )
        })?;
        Ok(Self {
            ptr,
            layout,
            capacity: Some(layout.size()),
            filled: 0,
            release: None,
            extent: None,
        })
    }

    /// Records the extent of this allocation until the buffer is dropped, so a
    /// consumer that keeps a slice of it can see how much memory it retains: the layout's
    /// size for a heap buffer, the size the pool reported for a loan. A loan of unknown
    /// size stays unregistered, so consumers copy out of it.
    fn record_extent(&mut self) {
        if let Some(capacity) = self.capacity {
            self.extent = Some(register_extent(self.ptr.as_ptr(), capacity));
        }
    }

    /// Reads from `file` at `offset` into the not-yet-filled tail of the buffer
    /// and returns the number of bytes read (0 at end of file). Does not
    /// advance `filled`.
    fn pread_tail(&mut self, file: &File, offset: u64) -> std::io::Result<usize> {
        let offset = libc::off_t::try_from(offset).map_err(|_| {
            std::io::Error::new(ErrorKind::InvalidInput, "file offset exceeds off_t::MAX")
        })?;
        let len = self.layout.size() - self.filled;
        // SAFETY: `file` is open for the duration of the call. The destination
        // starts `filled` bytes into the allocation and `len` bytes reach its
        // end, so `pread` writes only inside it. The destination is a raw
        // pointer: no reference to the possibly uninitialized tail is created.
        let n = unsafe {
            libc::pread(
                file.as_raw_fd(),
                self.ptr.as_ptr().add(self.filled).cast(),
                len,
                offset,
            )
        };
        if n < 0 {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(n as usize)
        }
    }
}

impl AsRef<[u8]> for AlignedBuf {
    fn as_ref(&self) -> &[u8] {
        // SAFETY: the first `filled` bytes were written by `pread`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.filled) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        // Unregister first: the address can be reused as soon as the memory is released.
        drop(self.extent.take());
        if let Some(release) = self.release.take() {
            release();
            return;
        }
        // SAFETY: allocated in `new` with this layout.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

/// Reads `range` from a file opened with `O_DIRECT`. Reads the enclosing
/// aligned range into a buffer aligned to [`DioAlign`] and returns `range` as
/// a zero-copy slice of it.
fn read_direct(file: &File, range: Range<u64>, align: DioAlign) -> std::io::Result<Bytes> {
    if range.is_empty() {
        return Ok(Bytes::new());
    }
    let aligned = aligned_range(&range, align.offset_align as u64);
    let aligned_len = usize::try_from(aligned.end - aligned.start).map_err(|_| {
        std::io::Error::new(
            ErrorKind::InvalidInput,
            format!("direct read of {range:?} is too large for one buffer"),
        )
    })?;
    let mut buf = AlignedBuf::new(aligned_len, align.mem_align)?;
    // The padding of the widened read is under one alignment unit at each end. Register
    // the buffer only if that fits the limit consumers rely on; a device that needs
    // coarser alignment keeps its buffers unregistered, and consumers copy them.
    if align.offset_align.saturating_mul(2) <= MAX_READ_PADDING {
        buf.record_extent();
    }
    while buf.filled < aligned_len {
        let offset = aligned.start + buf.filled as u64;
        match buf.pread_tail(file, offset) {
            // End of file: the aligned range may extend past it.
            Ok(0) => break,
            Ok(n) => {
                buf.filled += n;
                // A read that stops short of an alignment boundary ended at
                // end of file. Stop here: another read would start at an
                // unaligned offset, which O_DIRECT rejects with EINVAL.
                if buf.filled % align.offset_align != 0 {
                    break;
                }
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
    let filled = buf.filled as u64;
    let needed = range.end - aligned.start;
    if filled < needed {
        return Err(std::io::Error::new(
            ErrorKind::UnexpectedEof,
            format!(
                "direct read of {range:?} reached end of file after {} bytes",
                (aligned.start + filled).saturating_sub(range.start)
            ),
        ));
    }
    // Both fit in `usize`: the offset is below the alignment and the length
    // is at most the aligned length checked above.
    let offset = (range.start - aligned.start) as usize;
    let len = (range.end - range.start) as usize;
    Ok(Bytes::from_owner(buf).slice(offset..offset + len))
}

/// Chunk size for streaming `O_DIRECT` reads given a `block_size` hint and the
/// file's offset alignment.
///
/// Clamping before alignment rounding keeps `block_size = usize::MAX` from
/// overflowing `next_multiple_of`, and bounds memory even when the caller asks
/// for larger blocks (such as a "read the whole file" hint). `offset_align` is
/// a validated power of two no larger than [`DIRECT_STREAM_MAX_CHUNK_SIZE`],
/// so it divides the maximum chunk size and rounding up stays within the cap.
fn stream_chunk_size(block_size: usize, offset_align: usize) -> usize {
    debug_assert!(
        offset_align > 0 && offset_align.is_power_of_two(),
        "offset_align must be a power of two, got {offset_align}"
    );
    debug_assert!(
        offset_align <= DIRECT_STREAM_MAX_CHUNK_SIZE,
        "offset_align {offset_align} exceeds max chunk size"
    );
    let min_chunk = DIRECT_STREAM_MIN_CHUNK_SIZE.max(offset_align);
    block_size
        .clamp(min_chunk, DIRECT_STREAM_MAX_CHUNK_SIZE)
        .next_multiple_of(offset_align)
}

/// Stream `range` as bounded `read_direct` chunks.
///
/// `chunk_size` must be a non-zero multiple of `align.offset_align` so that,
/// after the first (possibly unaligned) chunk, every chunk starts on an aligned
/// chunk boundary and consecutive reads do not overlap at offset alignment
/// boundaries.
fn stream_direct_range(
    file: Arc<File>,
    path: Path,
    io_tracker: Arc<IOTracker>,
    range: Range<u64>,
    align: DioAlign,
    chunk_size: usize,
) -> ByteStream {
    debug_assert!(
        chunk_size > 0 && chunk_size.is_multiple_of(align.offset_align),
        "chunk_size {chunk_size} must be a non-zero multiple of offset_align {}",
        align.offset_align
    );
    let chunk_u64 = chunk_size as u64;
    stream::try_unfold(
        (file, path, io_tracker, range.start, range.end),
        move |state| async move {
            let (file, path, io_tracker, start, end) = state;
            if start >= end {
                return Ok(None);
            }

            let step = chunk_u64 - (start % chunk_u64);
            let next = start.saturating_add(step).min(end);
            let num_bytes = next - start;

            let file_clone = file.clone();
            let path_clone = path.clone();
            let metrics = io_tracker.begin_io("get");
            let result = join_local_io(tokio::task::spawn_blocking(move || {
                read_direct(&file_clone, start..next, align)
            }))
            .await;
            metrics.record(&result, num_bytes);
            let bytes = result?;

            io_tracker.record_read("get_range_stream", path_clone, num_bytes, Some(start..next));

            Ok(Some((bytes, (file, path, io_tracker, next, end))))
        },
    )
    .boxed()
}

/// Object reader for local files opened with `O_DIRECT`. See the module docs.
#[derive(Debug)]
pub struct DirectObjectReader {
    file: Arc<File>,
    path: Path,
    size: OnceCell<u64>,
    block_size: usize,
    io_parallelism: usize,
    io_tracker: Arc<IOTracker>,
    align: DioAlign,
}

impl DeepSizeOf for DirectObjectReader {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        // Skipping `file` as it should just be a file handle
        self.path.as_ref().deep_size_of_children(context)
    }
}

impl DirectObjectReader {
    /// Opens `path` with `O_DIRECT`, or falls back to a buffered
    /// [`LocalObjectReader`] if the file system does not support it.
    #[instrument(level = "debug")]
    pub(crate) async fn open_with_tracker(
        path: &Path,
        block_size: usize,
        known_size: Option<u64>,
        io_tracker: Arc<IOTracker>,
        io_parallelism: usize,
    ) -> Result<Box<dyn Reader>> {
        let local_path = to_local_path(path);
        let not_found_path = path.clone();
        let opened = tokio::task::spawn_blocking(move || {
            let file = match OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECT)
                .open(&local_path)
            {
                Ok(file) => file,
                // The file system does not support O_DIRECT.
                Err(err) if err.raw_os_error() == Some(libc::EINVAL) => return Ok(None),
                Err(err) if err.kind() == ErrorKind::NotFound => {
                    return Err(Error::not_found(not_found_path.to_string()));
                }
                Err(err) => return Err(err.into()),
            };
            Ok(probe_dio_align(&file).map(|align| (file, align)))
        })
        .await??;

        let Some((file, align)) = opened else {
            if !FALLBACK_WARNED.swap(true, Ordering::Relaxed) {
                log::warn!(
                    "file+direct: the file system does not support O_DIRECT for {path}; \
                     falling back to buffered reads"
                );
            }
            return LocalObjectReader::open_with_tracker(
                path,
                block_size,
                known_size,
                io_tracker,
                io_parallelism,
                None,
            )
            .await;
        };
        Ok(Box::new(Self {
            file: Arc::new(file),
            path: path.clone(),
            size: OnceCell::new_with(known_size),
            block_size,
            io_parallelism,
            io_tracker,
            align,
        }))
    }
}

impl Reader for DirectObjectReader {
    fn path(&self) -> &Path {
        &self.path
    }

    fn block_size(&self) -> usize {
        self.block_size
    }

    fn io_parallelism(&self) -> usize {
        self.io_parallelism
    }

    fn size(&self) -> BoxFuture<'_, StorageResult<usize>> {
        Box::pin(async move { checked_usize(self.size_u64().await?) })
    }

    fn size_u64(&self) -> BoxFuture<'_, StorageResult<u64>> {
        Box::pin(async move {
            let file = self.file.clone();
            self.size
                .get_or_try_init(|| async move {
                    let metrics = self.io_tracker.begin_io("head");
                    let result =
                        join_local_io(tokio::task::spawn_blocking(move || file.metadata())).await;
                    metrics.record(&result, 0);
                    Ok(result?.len())
                })
                .await
                .cloned()
        })
    }

    fn get_range(&self, range: Range<usize>) -> BoxFuture<'static, StorageResult<Bytes>> {
        self.get_range_u64(range.start as u64..range.end as u64)
    }

    #[instrument(level = "debug", skip(self))]
    fn get_range_u64(&self, range: Range<u64>) -> BoxFuture<'static, StorageResult<Bytes>> {
        let file = self.file.clone();
        let io_tracker = self.io_tracker.clone();
        let path = self.path.clone();
        let align = self.align;

        Box::pin(async move {
            let num_bytes = buffer_length(&range)? as u64;
            let metrics = io_tracker.begin_io("get");
            let recorded_range = range.clone();
            let result = join_local_io(tokio::task::spawn_blocking(move || {
                read_direct(&file, range, align)
            }))
            .await;
            metrics.record(&result, num_bytes);
            if result.is_ok() {
                io_tracker.record_read("get_range", path, num_bytes, Some(recorded_range));
            }
            result
        })
    }

    fn get_stream(&self) -> BoxFuture<'_, StorageResult<ByteStream>> {
        let file = self.file.clone();
        let path = self.path.clone();
        let io_tracker = self.io_tracker.clone();
        let align = self.align;
        let chunk_size = stream_chunk_size(self.block_size, align.offset_align);
        Box::pin(async move {
            let size = self.size_u64().await?;
            Ok(stream_direct_range(
                file,
                path,
                io_tracker,
                0..size,
                align,
                chunk_size,
            ))
        })
    }

    fn get_range_stream(&self, range: Range<usize>) -> BoxFuture<'_, StorageResult<ByteStream>> {
        self.get_range_stream_u64(range.start as u64..range.end as u64)
    }

    fn get_range_stream_u64(&self, range: Range<u64>) -> BoxFuture<'_, StorageResult<ByteStream>> {
        let file = self.file.clone();
        let path = self.path.clone();
        let io_tracker = self.io_tracker.clone();
        let align = self.align;
        let chunk_size = stream_chunk_size(self.block_size, align.offset_align);
        Box::pin(async move {
            range_length(&range)?;
            Ok(stream_direct_range(
                file, path, io_tracker, range, align, chunk_size,
            ))
        })
    }

    #[instrument(level = "debug", skip(self))]
    fn get_all(&self) -> BoxFuture<'_, StorageResult<Bytes>> {
        Box::pin(async move {
            let size = self.size_u64().await?;

            let file = self.file.clone();
            let align = self.align;
            let metrics = self.io_tracker.begin_io("get");
            let result = join_local_io(tokio::task::spawn_blocking(move || {
                read_direct(&file, 0..size, align)
            }))
            .await;
            let num_bytes = result.as_ref().map_or(0, |bytes| bytes.len() as u64);
            metrics.record(&result, num_bytes);
            if let Ok(bytes) = &result {
                self.io_tracker
                    .record_read("get_all", self.path.clone(), bytes.len() as u64, None);
            }
            result
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::providers::local::FileStoreProvider;
    use crate::storage::{Storage, StorageParams, StorageRegistry};
    use futures::TryStreamExt;
    use rstest::rstest;
    use std::io::Write;
    use std::sync::atomic::AtomicUsize;

    async fn collect_stream(mut stream: ByteStream) -> StorageResult<Vec<u8>> {
        let mut out = Vec::new();
        while let Some(chunk) = stream.try_next().await? {
            out.extend_from_slice(&chunk);
        }
        Ok(out)
    }

    #[rstest]
    #[case::first_byte(0..1, 0..4096)]
    #[case::one_block(0..4096, 0..4096)]
    #[case::straddles_boundary(1..4097, 0..8192)]
    #[case::aligned_second_block(4096..8192, 4096..8192)]
    #[case::inside_second_block(5000..5001, 4096..8192)]
    fn test_aligned_range(#[case] range: Range<u64>, #[case] expected: Range<u64>) {
        assert_eq!(aligned_range(&range, 4096), expected);
    }

    const DEFAULT_ALIGN: DioAlign = DioAlign {
        mem_align: DIRECT_IO_ALIGN,
        offset_align: DIRECT_IO_ALIGN,
    };

    const TEST_FILE_SIZE: usize = 3 * DIRECT_IO_ALIGN + 123;

    /// A file of `size` bytes with a position-dependent pattern, in a temp dir
    /// under the current directory (often a disk file system that supports
    /// `O_DIRECT`, unlike a tmpfs `/tmp`).
    fn create_test_file(size: usize) -> (tempfile::TempDir, std::path::PathBuf, Vec<u8>) {
        let dir = tempfile::tempdir_in(".").unwrap();
        let path = dir.path().join("data.bin");
        let data: Vec<u8> = (0..size).map(|i| (i % 251) as u8).collect();
        let mut file = File::create(&path).unwrap();
        file.write_all(&data).unwrap();
        file.sync_all().unwrap();
        (dir, path, data)
    }

    fn open_direct(path: &std::path::Path) -> Option<File> {
        match OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
        {
            Ok(file) => Some(file),
            Err(err) if err.raw_os_error() == Some(libc::EINVAL) => None,
            Err(err) => panic!("open failed: {err}"),
        }
    }

    // Skipped (returns early) where the file system rejects O_DIRECT; the
    // reader falls back to buffered reads there, covered by the scheme test.
    #[rstest]
    #[case::whole_file(0..TEST_FILE_SIZE)]
    #[case::first_byte(0..1)]
    #[case::straddles_boundary(1..4097)]
    #[case::aligned_block(4096..8192)]
    #[case::to_end_of_file(100..TEST_FILE_SIZE)]
    #[case::last_byte(TEST_FILE_SIZE - 1..TEST_FILE_SIZE)]
    #[case::inside_one_block(4000..4200)]
    #[case::empty(5..5)]
    fn test_read_direct_range(#[case] range: Range<usize>) {
        let (_dir, path, data) = create_test_file(TEST_FILE_SIZE);
        let Some(file) = open_direct(&path) else {
            return;
        };
        let bytes =
            read_direct(&file, range.start as u64..range.end as u64, DEFAULT_ALIGN).unwrap();
        assert_eq!(bytes.as_ref(), &data[range]);
    }

    // The extent of a direct read buffer is visible through any view of it, and
    // is gone once the last view is dropped.
    #[test]
    fn test_read_direct_registers_its_allocation_extent() {
        use lance_core::utils::allocation_extent::extent_containing;

        let (_dir, path, data) = create_test_file(TEST_FILE_SIZE);
        let Some(file) = open_direct(&path) else {
            return;
        };
        let bytes = read_direct(&file, 5000..5100, DEFAULT_ALIGN).unwrap();
        assert_eq!(bytes.as_ref(), &data[5000..5100]);

        // The read is widened to the enclosing 4096-byte block.
        let extent = extent_containing(bytes.as_ptr()).expect("registered");
        assert_eq!(extent.len, DIRECT_IO_ALIGN);
        assert_eq!(bytes.as_ptr() as usize - extent.start, 5000 - 4096);
        let view = bytes.slice(10..20);
        assert_eq!(extent_containing(view.as_ptr()), Some(extent));

        drop(bytes);
        assert_eq!(extent_containing(view.as_ptr()), Some(extent));
        drop(view);
        assert_eq!(extent_containing(extent.start as *const u8), None);
    }

    // A device that needs coarser alignment than the registered padding limit allows
    // keeps its buffers unregistered, so consumers copy them.
    #[test]
    fn test_read_direct_does_not_register_coarse_alignment() {
        use lance_core::utils::allocation_extent::extent_containing;

        let (_dir, path, data) = create_test_file(TEST_FILE_SIZE);
        let Some(file) = open_direct(&path) else {
            return;
        };
        let coarse = DioAlign {
            mem_align: DIRECT_IO_ALIGN,
            offset_align: 2 * DIRECT_IO_ALIGN,
        };
        let bytes = read_direct(&file, 100..200, coarse).unwrap();
        assert_eq!(bytes.as_ref(), &data[100..200]);
        assert_eq!(extent_containing(bytes.as_ptr()), None);
    }

    #[test]
    fn test_read_direct_past_eof_fails() {
        let size = DIRECT_IO_ALIGN + 10;
        let (_dir, path, _data) = create_test_file(size);
        let Some(file) = open_direct(&path) else {
            return;
        };
        let err = read_direct(&file, 0..size as u64 + 1, DEFAULT_ALIGN).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::UnexpectedEof);
    }

    #[tokio::test]
    async fn test_file_direct_scheme_matches_data() {
        let size = 5 * DIRECT_IO_ALIGN + 777;
        let (_dir, path, data) = create_test_file(size);
        let uri = format!("file+direct://{}", path.canonicalize().unwrap().display());
        // `file+direct` is opt-in: it is not in the default registry.
        assert!(Storage::from_uri(&uri).await.is_err());
        let registry = Arc::new(StorageRegistry::default());
        registry.insert("file+direct", Arc::new(FileStoreProvider));
        let (store, object_path) =
            Storage::from_uri_and_params(registry, &uri, &StorageParams::default())
                .await
                .unwrap();
        assert!(store.is_local());

        let reader = store.open(&object_path).await.unwrap();
        assert_eq!(reader.size_u64().await.unwrap(), size as u64);
        assert_eq!(reader.get_all().await.unwrap().as_ref(), data.as_slice());
        for range in [0..10, 4095..4097, 1000..size, size - 5..size] {
            let bytes = reader
                .get_range_u64(range.start as u64..range.end as u64)
                .await
                .unwrap();
            assert_eq!(bytes.as_ref(), &data[range.clone()], "range {range:?}");
        }

        let reader = store
            .open_with_size_u64(&object_path, size as u64)
            .await
            .unwrap();
        let bytes = reader.get_range_u64(123..size as u64 - 1).await.unwrap();
        assert_eq!(bytes.as_ref(), &data[123..size - 1]);
    }

    #[rstest]
    #[case::zero(0, DIRECT_STREAM_MIN_CHUNK_SIZE)]
    #[case::min(DIRECT_STREAM_MIN_CHUNK_SIZE, DIRECT_STREAM_MIN_CHUNK_SIZE)]
    #[case::unaligned_mid(
        5 * 1024 * 1024 + 123,
        5 * 1024 * 1024 + DIRECT_IO_ALIGN
    )]
    #[case::max_bound(DIRECT_STREAM_MAX_CHUNK_SIZE, DIRECT_STREAM_MAX_CHUNK_SIZE)]
    #[case::huge(usize::MAX, DIRECT_STREAM_MAX_CHUNK_SIZE)]
    #[case::huge_minus_one(usize::MAX - 1, DIRECT_STREAM_MAX_CHUNK_SIZE)]
    fn test_stream_chunk_size(#[case] block_size: usize, #[case] expected: usize) {
        let chunk_size = stream_chunk_size(block_size, DIRECT_IO_ALIGN);
        assert_eq!(chunk_size, expected);
        assert!(chunk_size > 0 && chunk_size.is_multiple_of(DIRECT_IO_ALIGN));
    }

    #[tokio::test]
    async fn test_stream_direct_range_small_chunks() {
        let size = 5 * DIRECT_IO_ALIGN + 123;
        let (_dir, path, data) = create_test_file(size);
        let Some(file) = open_direct(&path) else {
            return;
        };
        let tracker = IOTracker::default();
        let start = 123u64;
        let end = size as u64 - 19;
        let stream = stream_direct_range(
            Arc::new(file),
            Path::from("test"),
            Arc::new(tracker.clone()),
            start..end,
            DEFAULT_ALIGN,
            2 * DIRECT_IO_ALIGN,
        );
        let bytes = collect_stream(stream).await.unwrap();
        assert_eq!(bytes, data[start as usize..end as usize]);
        let stats = tracker.incremental_stats();
        assert_eq!(stats.read_iops, 3);
        assert_eq!(stats.read_bytes, end - start);
    }

    #[tokio::test]
    async fn test_direct_stream_reader_chunks_and_tracker() {
        let size = 2 * DIRECT_STREAM_MIN_CHUNK_SIZE + 777;
        let (_dir, path, data) = create_test_file(size);
        if open_direct(&path).is_none() {
            return;
        }
        let uri = format!("file+direct://{}", path.canonicalize().unwrap().display());
        let registry = Arc::new(StorageRegistry::default());
        registry.insert("file+direct", Arc::new(FileStoreProvider));
        let (store, object_path) =
            Storage::from_uri_and_params(registry, &uri, &StorageParams::default())
                .await
                .unwrap();
        let reader = store.open(&object_path).await.unwrap();

        let _ = store.io_tracker().incremental_stats();
        let stream = reader.get_stream().await.unwrap();
        let bytes = collect_stream(stream).await.unwrap();
        assert_eq!(bytes, data);
        let stats = store.io_tracker().incremental_stats();
        assert!(stats.read_iops >= 3, "{stats:?}");
        assert_eq!(stats.read_bytes, size as u64);
        #[cfg(feature = "test-util")]
        assert!(
            stats
                .requests
                .iter()
                .all(|r| r.method == "get_range_stream"),
            "{stats:?}"
        );

        let start = 123u64;
        let end = size as u64 - 19;
        let _ = store.io_tracker().incremental_stats();
        let stream = reader.get_range_stream_u64(start..end).await.unwrap();
        let bytes = collect_stream(stream).await.unwrap();
        assert_eq!(bytes, data[start as usize..end as usize]);
        let stats = store.io_tracker().incremental_stats();
        assert!(stats.read_iops >= 3, "{stats:?}");
        assert_eq!(stats.read_bytes, end - start);
        #[cfg(feature = "test-util")]
        assert!(
            stats
                .requests
                .iter()
                .all(|r| r.method == "get_range_stream"),
            "{stats:?}"
        );

        let _ = store.io_tracker().incremental_stats();
        let stream = reader.get_range_stream_u64(500..500).await.unwrap();
        let bytes = collect_stream(stream).await.unwrap();
        assert!(bytes.is_empty());
        let stats = store.io_tracker().incremental_stats();
        assert_eq!(stats.read_iops, 0);
        assert_eq!(stats.read_bytes, 0);

        let _ = store.io_tracker().incremental_stats();
        let stream = reader
            .get_range_stream_u64(0..size as u64 + 1)
            .await
            .unwrap();
        let err = collect_stream(stream).await.unwrap_err();
        let source = match err {
            crate::storage::Error::Generic { source, .. } => source,
            other => panic!("unexpected error: {other}"),
        };
        let io_err = source
            .downcast_ref::<std::io::Error>()
            .expect("stream error should wrap the io::Error");
        assert_eq!(io_err.kind(), ErrorKind::UnexpectedEof);
    }

    #[tokio::test]
    async fn test_direct_stream_reader_large_block_size_hint() {
        let size = DIRECT_IO_ALIGN + 10;
        let (_dir, path, data) = create_test_file(size);
        if open_direct(&path).is_none() {
            return;
        }
        let uri = format!("file+direct://{}", path.canonicalize().unwrap().display());
        let registry = Arc::new(StorageRegistry::default());
        registry.insert("file+direct", Arc::new(FileStoreProvider));
        let params = StorageParams {
            block_size: Some(usize::MAX),
            ..Default::default()
        };
        let (store, object_path) = Storage::from_uri_and_params(registry, &uri, &params)
            .await
            .unwrap();
        let reader = store.open(&object_path).await.unwrap();
        assert_eq!(reader.block_size(), usize::MAX);

        let _ = store.io_tracker().incremental_stats();
        let stream = reader.get_range_stream_u64(10..11).await.unwrap();
        let bytes = collect_stream(stream).await.unwrap();
        assert_eq!(bytes, &data[10..11]);
        let stats = store.io_tracker().incremental_stats();
        assert_eq!(stats.read_iops, 1, "{stats:?}");
        assert_eq!(stats.read_bytes, 1);

        let _ = store.io_tracker().incremental_stats();
        let stream = reader.get_stream().await.unwrap();
        let bytes = collect_stream(stream).await.unwrap();
        assert_eq!(bytes, data);
        let stats = store.io_tracker().incremental_stats();
        assert_eq!(stats.read_iops, 1, "{stats:?}");
        assert_eq!(stats.read_bytes, size as u64);
    }

    const DIOALIGN: u32 = libc::STATX_DIOALIGN;
    const OVERSIZED_ALIGN: u32 = (DIRECT_STREAM_MAX_CHUNK_SIZE * 2) as u32;
    const MAX_ALIGN_U32: u32 = DIRECT_STREAM_MAX_CHUNK_SIZE as u32;
    const FALLBACK_16K: DioAlign = DioAlign {
        mem_align: 16384,
        offset_align: 16384,
    };
    const DIOALIGN_512: DioAlign = DioAlign {
        mem_align: 512,
        offset_align: 512,
    };
    const DIOALIGN_64K_16K: DioAlign = DioAlign {
        mem_align: 65536,
        offset_align: 16384,
    };

    #[rstest]
    #[case::no_statx_dioalign(0, 0, 0, DEFAULT_ALIGN, Some(DEFAULT_ALIGN))]
    #[case::no_statx_dioalign_16k_page(
        libc::STATX_BASIC_STATS,
        0,
        0,
        FALLBACK_16K,
        Some(FALLBACK_16K)
    )]
    #[case::dio_unsupported_zero_zero(DIOALIGN, 0, 0, DEFAULT_ALIGN, None)]
    #[case::dio_unsupported_zero_offset(DIOALIGN, 4096, 0, DEFAULT_ALIGN, None)]
    #[case::dio_unsupported_zero_mem(DIOALIGN, 0, 512, DEFAULT_ALIGN, None)]
    #[case::sector_512(DIOALIGN, 512, 512, DEFAULT_ALIGN, Some(DIOALIGN_512))]
    #[case::page_64k_offset_16k(DIOALIGN, 65536, 16384, DEFAULT_ALIGN, Some(DIOALIGN_64K_16K))]
    #[case::non_power_of_two_mem(DIOALIGN, 3000, 4096, DEFAULT_ALIGN, None)]
    #[case::non_power_of_two_offset(DIOALIGN, 4096, 3000, DEFAULT_ALIGN, None)]
    #[case::oversized_mem(DIOALIGN, OVERSIZED_ALIGN, 4096, DEFAULT_ALIGN, None)]
    #[case::oversized_offset(DIOALIGN, 4096, OVERSIZED_ALIGN, DEFAULT_ALIGN, None)]
    #[case::max_chunk_alignment(
        DIOALIGN,
        MAX_ALIGN_U32,
        MAX_ALIGN_U32,
        DEFAULT_ALIGN,
        Some(DioAlign {
            mem_align: DIRECT_STREAM_MAX_CHUNK_SIZE,
            offset_align: DIRECT_STREAM_MAX_CHUNK_SIZE,
        })
    )]
    fn test_resolve_statx_dio_align(
        #[case] mask: u32,
        #[case] raw_mem_align: u32,
        #[case] raw_offset_align: u32,
        #[case] fallback: DioAlign,
        #[case] expected: Option<DioAlign>,
    ) {
        assert_eq!(
            resolve_statx_dio_align(mask, raw_mem_align, raw_offset_align, || fallback),
            expected
        );
    }

    #[test]
    fn test_resolve_statx_dio_align_fallback_is_lazy() {
        assert_eq!(
            resolve_statx_dio_align(libc::STATX_DIOALIGN, 512, 512, || panic!(
                "fallback should not be called"
            )),
            Some(DIOALIGN_512)
        );
        assert_eq!(
            resolve_statx_dio_align(libc::STATX_DIOALIGN, 0, 0, || panic!(
                "fallback should not be called"
            )),
            None
        );
        assert_eq!(
            resolve_statx_dio_align(0, 0, 0, || DEFAULT_ALIGN),
            Some(DEFAULT_ALIGN)
        );
    }

    #[test]
    fn test_aligned_buf_minimum_mem_alignment() {
        let buf = AlignedBuf::new(512, 4).unwrap();
        assert_eq!(buf.layout.align(), MIN_DIRECT_BUF_ALIGN);
        assert_eq!(buf.ptr.as_ptr() as usize % MIN_DIRECT_BUF_ALIGN, 0);
    }

    #[rstest]
    #[case::align_512_zero_block(0, 512, DIRECT_STREAM_MIN_CHUNK_SIZE)]
    #[case::align_512_below_min(1234, 512, DIRECT_STREAM_MIN_CHUNK_SIZE)]
    #[case::align_512_unaligned(5 * 1024 * 1024 + 123, 512, 5 * 1024 * 1024 + 512)]
    #[case::align_512_max(usize::MAX, 512, DIRECT_STREAM_MAX_CHUNK_SIZE)]
    #[case::align_4096_zero_block(0, 4096, DIRECT_STREAM_MIN_CHUNK_SIZE)]
    #[case::align_4096_unaligned(5 * 1024 * 1024 + 123, 4096, 5 * 1024 * 1024 + 4096)]
    #[case::align_4096_max(usize::MAX, 4096, DIRECT_STREAM_MAX_CHUNK_SIZE)]
    #[case::align_16384_zero_block(0, 16384, DIRECT_STREAM_MIN_CHUNK_SIZE)]
    #[case::align_16384_unaligned(5 * 1024 * 1024 + 123, 16384, 5 * 1024 * 1024 + 16384)]
    #[case::align_16384_max(usize::MAX, 16384, DIRECT_STREAM_MAX_CHUNK_SIZE)]
    #[case::align_65536_zero_block(0, 65536, DIRECT_STREAM_MIN_CHUNK_SIZE)]
    #[case::align_65536_unaligned(5 * 1024 * 1024 + 123, 65536, 5 * 1024 * 1024 + 65536)]
    #[case::align_65536_max(usize::MAX, 65536, DIRECT_STREAM_MAX_CHUNK_SIZE)]
    #[case::align_max_zero_block(0, DIRECT_STREAM_MAX_CHUNK_SIZE, DIRECT_STREAM_MAX_CHUNK_SIZE)]
    #[case::align_max_unaligned(
        5 * 1024 * 1024 + 123,
        DIRECT_STREAM_MAX_CHUNK_SIZE,
        DIRECT_STREAM_MAX_CHUNK_SIZE
    )]
    #[case::align_max_max(usize::MAX, DIRECT_STREAM_MAX_CHUNK_SIZE, DIRECT_STREAM_MAX_CHUNK_SIZE)]
    fn test_stream_chunk_size_with_custom_alignments(
        #[case] block_size: usize,
        #[case] offset_align: usize,
        #[case] expected: usize,
    ) {
        let chunk_size = stream_chunk_size(block_size, offset_align);
        assert_eq!(chunk_size, expected);
        assert!(chunk_size > 0 && chunk_size.is_multiple_of(offset_align));
        assert!(chunk_size <= DIRECT_STREAM_MAX_CHUNK_SIZE);
    }

    struct CountingAllocator {
        calls: Arc<AtomicUsize>,
        tracked_lengths: Vec<usize>,
    }

    // SAFETY: never returns a buffer.
    unsafe impl crate::buffer_pool::DirectBufAllocator for CountingAllocator {
        fn alloc(&self, len: usize) -> Option<crate::buffer_pool::PoolBuf> {
            if self.tracked_lengths.contains(&len) {
                self.calls.fetch_add(1, Ordering::SeqCst);
            }
            None
        }
    }

    struct UninstallAllocator;

    impl Drop for UninstallAllocator {
        fn drop(&mut self) {
            crate::buffer_pool::set_direct_buf_allocator(None);
        }
    }

    /// Lends 4096-aligned blocks of a fixed size, or of the requested length rounded up to
    /// 4096 when `block` is `None`, and reports the block size as the loan's capacity.
    struct SizedPoolAllocator {
        // The pool is global, but only this thread's synchronous read should borrow from it.
        test_thread: std::thread::ThreadId,
        block: Option<usize>,
        /// Whether to report the capacity (`with_capacity`) or not (`new`).
        report: bool,
        releases: Arc<AtomicUsize>,
    }

    // SAFETY: each loan is a fresh, exclusive, 4096-aligned allocation of the reported
    // capacity, which covers every `len` the test asks for, and stays valid until `release`.
    unsafe impl crate::buffer_pool::DirectBufAllocator for SizedPoolAllocator {
        fn alloc(&self, len: usize) -> Option<crate::buffer_pool::PoolBuf> {
            if std::thread::current().id() != self.test_thread {
                return None;
            }
            let capacity = self.block.unwrap_or(len.next_multiple_of(4096));
            if len > capacity {
                return None;
            }
            let layout = std::alloc::Layout::from_size_align(capacity, 4096).unwrap();
            // SAFETY: the layout has a non-zero size.
            let ptr = std::ptr::NonNull::new(unsafe { std::alloc::alloc(layout) })?;
            let addr = ptr.as_ptr() as usize;
            let releases = self.releases.clone();
            let release = Box::new(move || {
                // SAFETY: allocated above with this layout, freed only here.
                unsafe { std::alloc::dealloc(addr as *mut u8, layout) };
                releases.fetch_add(1, Ordering::SeqCst);
            });
            // SAFETY: ownership of the whole allocation moves to the loan; `release` runs
            // once, after the last use, and frees it.
            Some(unsafe {
                if self.report {
                    crate::buffer_pool::PoolBuf::with_capacity(ptr, capacity, release)
                } else {
                    crate::buffer_pool::PoolBuf::new(ptr, release)
                }
            })
        }
    }

    /// Reads just over 1 MiB (where the pool is consulted) through a pool that lends
    /// `block`-byte blocks, reporting their capacity or not, and returns the registered extent of the result, after checking
    /// the loan is released only when the bytes are dropped.
    fn pool_read_extent(
        block: Option<usize>,
        report: bool,
    ) -> Option<lance_core::utils::allocation_extent::AllocationExtent> {
        use lance_core::utils::allocation_extent::extent_containing;

        let size = 1024 * 1024 + 123;
        let (_dir, path, data) = create_test_file(size);
        let file = open_direct(&path)?;
        let releases = Arc::new(AtomicUsize::new(0));
        let _serial = crate::buffer_pool::TEST_ALLOCATOR_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        crate::buffer_pool::set_direct_buf_allocator(Some(Arc::new(SizedPoolAllocator {
            test_thread: std::thread::current().id(),
            block,
            report,
            releases: releases.clone(),
        })));
        let _uninstall = UninstallAllocator;

        let bytes = read_direct(&file, 0..size as u64, DEFAULT_ALIGN).unwrap();
        assert_eq!(bytes.as_ref(), data.as_slice());
        // The buffer came from the pool: it is still on loan until the bytes are dropped.
        assert_eq!(releases.load(Ordering::SeqCst), 0);
        let extent = extent_containing(bytes.as_ptr());
        drop(bytes);
        assert_eq!(releases.load(Ordering::SeqCst), 1);
        extent
    }

    // A pool loan is registered with the size the pool reports, so a consumer can tell a
    // tight loan from an oversized one.
    #[test]
    fn test_read_direct_registers_reported_pool_loan_capacity() {
        let size: usize = 1024 * 1024 + 123;
        let Some(tight) = pool_read_extent(None, true) else {
            return;
        };
        assert_eq!(tight.len, size.next_multiple_of(4096));

        // A pool that over-allocates by one alignment unit to align its blocks reports the
        // extra unit, and the buffer is still within the limit consumers rely on.
        let padded =
            pool_read_extent(Some(size.next_multiple_of(4096) + 4096), true).expect("registered");
        assert_eq!(padded.len, size.next_multiple_of(4096) + 4096);

        let oversized = pool_read_extent(Some(4 * 1024 * 1024), true).expect("registered");
        assert_eq!(oversized.len, 4 * 1024 * 1024);

        // A pool that does not report its capacity (`PoolBuf::new`) stays unregistered,
        // whatever the size of its blocks.
        assert_eq!(pool_read_extent(None, false), None);
        assert_eq!(pool_read_extent(Some(4 * 1024 * 1024), false), None);
    }

    #[test]
    fn test_read_and_stream_direct_large_alignment() {
        // 64 KiB memory alignment and 16 KiB offset alignment are both valid
        // strict alignments on 4 KiB filesystems (multiples of 4 KiB).
        const LARGE_ALIGN: DioAlign = DioAlign {
            mem_align: 65536,
            offset_align: 16384,
        };
        // Crosses the 1 MiB threshold where the buffer pool would be consulted
        // and ends at an offset that is not aligned to `offset_align`.
        let size = 1024 * 1024 + 123;
        let (_dir, path, data) = create_test_file(size);
        let Some(file) = open_direct(&path) else {
            return;
        };
        let file = Arc::new(file);

        let aligned_len = size.next_multiple_of(LARGE_ALIGN.offset_align);
        let pool_calls = Arc::new(AtomicUsize::new(0));
        let _serial = crate::buffer_pool::TEST_ALLOCATOR_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        crate::buffer_pool::set_direct_buf_allocator(Some(Arc::new(CountingAllocator {
            calls: pool_calls.clone(),
            // Lengths allocated when reading the whole file directly and when
            // streaming it in 1 MiB chunks.
            tracked_lengths: vec![aligned_len, 1024 * 1024],
        })));
        let _uninstall = UninstallAllocator;

        // Large allocation with `mem_align > DIRECT_IO_ALIGN` bypasses the
        // 4 KiB-aligned buffer pool and is freed by `Drop`.
        let buf = AlignedBuf::new(size, LARGE_ALIGN.mem_align).unwrap();
        assert_eq!(buf.ptr.as_ptr() as usize % LARGE_ALIGN.mem_align, 0);
        assert!(buf.release.is_none());
        drop(buf);

        for _ in 0..2 {
            let bytes = read_direct(&file, 0..size as u64, LARGE_ALIGN).unwrap();
            assert_eq!(bytes.as_ref(), data.as_slice());
        }

        for range in [1..1025, 16383..16385, 17_000..70_000, size - 1..size] {
            let bytes =
                read_direct(&file, range.start as u64..range.end as u64, LARGE_ALIGN).unwrap();
            assert_eq!(bytes.as_ref(), &data[range.clone()], "range {range:?}");
        }
        let bytes = read_direct(&file, 5..5, LARGE_ALIGN).unwrap();
        assert!(bytes.is_empty());
        let err = read_direct(&file, 0..size as u64 + 1, LARGE_ALIGN).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::UnexpectedEof);

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let start = 123u64;
            let end = size as u64 - 19;
            let chunk_size = 2 * LARGE_ALIGN.offset_align;
            let tracker = IOTracker::default();
            let stream = stream_direct_range(
                file.clone(),
                Path::from("test"),
                Arc::new(tracker.clone()),
                start..end,
                LARGE_ALIGN,
                chunk_size,
            );
            let bytes = collect_stream(stream).await.unwrap();
            assert_eq!(bytes, data[start as usize..end as usize]);
            let stats = tracker.incremental_stats();
            let expected_chunks = (end - 1) / chunk_size as u64 - start / chunk_size as u64 + 1;
            assert_eq!(stats.read_iops, expected_chunks);
            assert_eq!(stats.read_bytes, end - start);

            let tracker = IOTracker::default();
            let stream = stream_direct_range(
                file.clone(),
                Path::from("test"),
                Arc::new(tracker.clone()),
                0..size as u64,
                LARGE_ALIGN,
                1024 * 1024,
            );
            let bytes = collect_stream(stream).await.unwrap();
            assert_eq!(bytes, data);
            let stats = tracker.incremental_stats();
            assert_eq!(stats.read_iops, 2);
            assert_eq!(stats.read_bytes, size as u64);
        });

        assert_eq!(pool_calls.load(Ordering::SeqCst), 0);
    }
}
