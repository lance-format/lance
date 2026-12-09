// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Thread-local io_uring implementation for current-thread runtimes.
//!
//! This implementation creates a thread-local IoUring instance per thread
//! and directly processes completions during future polling, eliminating
//! the need for background threads and MPSC channels.

use super::requests::{IoRequest, PendingRequests, RequestState};
use super::{DEFAULT_URING_BLOCK_SIZE, DEFAULT_URING_IO_PARALLELISM, URING_BLOCK_SIZE};
use crate::local::open_reader_file;
use crate::object_store::rooted_local::RootedLocal;
use crate::traits::{ByteStream, Reader, buffer_length, checked_usize};
use crate::utils::tracking_store::IOTracker;
use bytes::{Bytes, BytesMut};
use futures::FutureExt;
use futures::future::BoxFuture;
use io_uring::{IoUring, opcode, types};
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};
use object_store::path::Path;

use std::cell::{LazyCell, RefCell};
use std::fs::File;
use std::future::Future;
use std::io::{self, ErrorKind};
use std::ops::Range;
use std::os::unix::io::AsRawFd;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tracing::instrument;

// Re-use file handle types from reader.rs
use super::reader::UringFileHandle;

/// Global counter for generating unique user_data values
static USER_DATA_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Keep unit-test rings small enough for low-memlock CI hosts. Queue capacity does not participate
/// in the request-lifetime behavior these tests exercise.
#[cfg(test)]
pub(super) const DEFAULT_THREAD_LOCAL_QUEUE_DEPTH: usize = 2;

#[cfg(not(test))]
const DEFAULT_THREAD_LOCAL_QUEUE_DEPTH: usize = super::DEFAULT_URING_QUEUE_DEPTH;

/// Thread-local io_uring instance with pending requests
struct ThreadLocalUring {
    ring: IoUring,
    pending: PendingRequests,
}

impl Drop for ThreadLocalUring {
    fn drop(&mut self) {
        // The owning thread is exiting. Wait for the reads still in `pending` so that their
        // requests can be freed; if waiting fails, dropping `pending` leaks whatever is left.
        while !self.pending.is_empty() {
            match self.ring.submit_and_wait(1) {
                Ok(_) => {}
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => return,
            }
            for cqe in self.ring.completion() {
                self.pending.remove(&cqe.user_data());
            }
        }
    }
}

thread_local! {
    static URING: LazyCell<RefCell<ThreadLocalUring>> = LazyCell::new(|| {
        let queue_depth = std::env::var("LANCE_URING_QUEUE_DEPTH")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(DEFAULT_THREAD_LOCAL_QUEUE_DEPTH);

        let ring = IoUring::builder()
            // Ensures work is only done in submit_and_wait
            .setup_defer_taskrun()
            // Enable perf. optimization when there is only one issuer thread
            .setup_single_issuer()
            .build(queue_depth as u32)
            .expect("Failed to create io_uring");

        log::debug!(
            "Created thread-local io_uring with queue depth {}",
            queue_depth
        );

        RefCell::new(ThreadLocalUring {
            ring,
            pending: PendingRequests::default(),
        })
    });
}

/// Push request to thread-local submission queue
pub(super) fn push_request(request: Arc<IoRequest>) -> io::Result<()> {
    URING.with(|cell| {
        let mut uring = cell.borrow_mut();

        // Generate unique user_data
        let user_data = USER_DATA_COUNTER.fetch_add(1, Ordering::Relaxed);

        // Get buffer pointer, adjusting for any bytes already read (short read retry)
        let (buffer_ptr, read_offset, read_length) = {
            let mut state = request.state.lock().unwrap();
            let br = state.bytes_read;
            (
                state.buffer[br..].as_mut_ptr(),
                request.offset + br as u64,
                u32::try_from(request.length - br).unwrap_or(u32::MAX),
            )
        };

        // Prepare read operation
        let read_op =
            opcode::Read::new(types::Fd(request.file.as_raw_fd()), buffer_ptr, read_length)
                .offset(read_offset);

        // Get submission queue
        let mut sq = uring.ring.submission();

        // Check if SQ has space
        if sq.is_full() {
            drop(sq);
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "io_uring submission queue full",
            ));
        }

        // Push to SQ
        // SAFETY: the read writes into `request`'s buffer from the file that `request` keeps open.
        // `pending` keeps `request` alive until this read's completion is reaped, and leaks it if
        // the ring goes away first. Nothing resizes or takes the buffer before that reap: a future
        // takes it only on success, and after a failure it returns the error once (`get_range` and
        // `get_all` wrap it in `map`, which panics if polled again).
        unsafe {
            sq.push(&read_op.build().user_data(user_data))
                .map_err(|_| io::Error::other("Failed to push to SQ"))?;
        }
        drop(sq);

        // Track request in pending map
        uring.pending.insert(user_data, request);

        // Don't submit here - let the future handle submission

        Ok(())
    })
}

/// Process completions from thread-local IoUring
pub(super) fn process_thread_local_completions() -> io::Result<usize> {
    URING.with(|cell| {
        let mut uring = cell.borrow_mut();
        let mut completed = 0;
        let mut retries: Vec<Arc<IoRequest>> = Vec::new();

        // Collect completions first to avoid borrowing ring and pending simultaneously
        let cqes: Vec<_> = uring
            .ring
            .completion()
            .map(|cqe| (cqe.user_data(), cqe.result()))
            .collect();

        for (user_data, result) in cqes {
            if let Some(request) = uring.pending.remove(&user_data) {
                let mut state = request.state.lock().unwrap();

                if result < 0 {
                    // Kernel error
                    state.err = Some(io::Error::from_raw_os_error(-result));
                    state.completed = true;
                } else if result == 0 {
                    // EOF before full read completed
                    let br = state.bytes_read;
                    state.err = Some(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!("unexpected EOF: read {} of {} bytes", br, request.length),
                    ));
                    state.buffer.truncate(br);
                    state.completed = true;
                } else {
                    // Positive result: n bytes read
                    let n = result as usize;
                    state.bytes_read += n;
                    let br = state.bytes_read;

                    if br >= request.length {
                        // Full read complete
                        state.buffer.truncate(br);
                        state.completed = true;
                    } else {
                        // Short read — need retry; don't mark completed or wake
                        drop(state);
                        retries.push(request);

                        continue;
                    }
                }

                // Wake waiting future
                if let Some(waker) = state.waker.take() {
                    drop(state);
                    waker.wake();
                }

                completed += 1;
            } else {
                log::warn!("Received completion for unknown user_data: {}", user_data);
            }
        }

        // Resubmit short-read retries
        for request in retries {
            // Generate unique user_data
            let user_data = USER_DATA_COUNTER.fetch_add(1, Ordering::Relaxed);

            let (buffer_ptr, read_offset, read_length) = {
                let mut state = request.state.lock().unwrap();
                let br = state.bytes_read;
                (
                    state.buffer[br..].as_mut_ptr(),
                    request.offset + br as u64,
                    u32::try_from(request.length - br).unwrap_or(u32::MAX),
                )
            };

            let read_op =
                opcode::Read::new(types::Fd(request.file.as_raw_fd()), buffer_ptr, read_length)
                    .offset(read_offset);

            let mut sq = uring.ring.submission();
            if sq.is_full() {
                drop(sq);
                request.fail(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    "io_uring submission queue full during retry",
                ));
                continue;
            }

            // SAFETY: as in `push_request`: `request` keeps its file open, `pending` keeps
            // `request` alive until this read's completion is reaped (leaking it if the ring
            // goes away first), and nothing takes the buffer before then.
            unsafe {
                if sq.push(&read_op.build().user_data(user_data)).is_err() {
                    request.fail(io::Error::other("Failed to push short-read retry to SQ"));
                    continue;
                }
            }
            drop(sq);

            uring.pending.insert(user_data, request);
        }

        if completed > 0 {
            log::trace!("Processed {} completions", completed);
        }

        Ok(completed)
    })
}

/// Submit all pending requests and wait with timeout 0 (non-blocking)
pub(super) fn submit_and_wait_thread_local() -> io::Result<()> {
    URING.with(|cell| {
        let uring = cell.borrow_mut();
        // Submit with wait=1 (do at least some work)
        uring.ring.submit_and_wait(1)?;
        Ok(())
    })
}

/// Thread-local io_uring-based reader for current-thread runtimes
#[derive(Clone, Debug)]
pub struct UringCurrentThreadReader {
    /// File handle
    handle: Arc<UringFileHandle>,

    /// Block size for I/O operations
    block_size: usize,
    /// Store override; `None` keeps the io_uring environment setting or default.
    io_parallelism: Option<usize>,

    /// File size (determined at open time)
    size: u64,

    /// I/O tracker for monitoring operations
    io_tracker: Arc<IOTracker>,
}

impl DeepSizeOf for UringCurrentThreadReader {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        // Skip file handle (just a system resource)
        // Only count the path's deep size
        self.handle.path.as_ref().deep_size_of_children(context)
    }
}

impl UringCurrentThreadReader {
    /// Open a file with thread-local io_uring
    #[instrument(level = "debug")]
    pub(crate) async fn open(
        path: &Path,
        block_size: usize,
        known_size: Option<u64>,
        io_tracker: Arc<IOTracker>,
        io_parallelism: Option<usize>,
        root: Option<Arc<RootedLocal>>,
    ) -> Result<Box<dyn Reader>> {
        // Determine block size with environment variable override
        let block_size = URING_BLOCK_SIZE.unwrap_or(block_size.max(DEFAULT_URING_BLOCK_SIZE));

        let path_clone = path.clone();
        tokio::task::spawn_blocking(move || {
            let file =
                open_reader_file(&path_clone, root.as_deref(), false).map_err(|e| {
                    match e.kind() {
                        ErrorKind::NotFound => Error::not_found(path_clone.to_string()),
                        _ => e.into(),
                    }
                })?;

            // Get size from known_size or file metadata
            let size = match known_size {
                Some(s) => s,
                None => file.metadata()?.len(),
            };

            Ok(Box::new(Self {
                handle: Arc::new(UringFileHandle::new(file, path_clone)),
                block_size,
                io_parallelism,
                size,
                io_tracker,
            }) as Box<dyn Reader>)
        })
        .await?
    }

    /// Submit a read request and return a future
    fn submit_read(
        &self,
        offset: u64,
        length: usize,
    ) -> Pin<Box<dyn Future<Output = object_store::Result<Bytes>> + Send>> {
        if length == 0 {
            return futures::future::ready(Ok(Bytes::new())).boxed();
        }
        let mut buffer = BytesMut::with_capacity(length);
        // SAFETY: the capacity covers `length`. `set_len` also asks for initialized bytes, and
        // these stay uninitialized until the kernel writes them, but nothing reads them before
        // that: callers only ever get the first `bytes_read`, all written by the kernel.
        unsafe {
            buffer.set_len(length);
        }

        let request = Arc::new(IoRequest {
            file: Arc::clone(&self.handle.file),
            offset,
            length,
            thread_id: std::thread::current().id(),
            state: Mutex::new(RequestState {
                completed: false,
                waker: None,
                err: None,
                buffer,
                bytes_read: 0,
            }),
        });

        match push_request(request.clone()) {
            Ok(()) => Box::pin(super::current_thread_future::UringCurrentThreadFuture::new(
                request,
            )),
            Err(e) => Box::pin(async move {
                Err(object_store::Error::Generic {
                    store: "io_uring_ct",
                    source: Box::new(e),
                })
            }),
        }
    }
}

impl Reader for UringCurrentThreadReader {
    fn path(&self) -> &Path {
        &self.handle.path
    }

    fn block_size(&self) -> usize {
        self.block_size
    }

    fn io_parallelism(&self) -> usize {
        self.io_parallelism.unwrap_or_else(|| {
            std::env::var("LANCE_URING_IO_PARALLELISM")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(DEFAULT_URING_IO_PARALLELISM)
        })
    }

    /// Returns the file size
    fn size(&self) -> BoxFuture<'_, object_store::Result<usize>> {
        Box::pin(async move { checked_usize(self.size) })
    }

    fn size_u64(&self) -> BoxFuture<'_, object_store::Result<u64>> {
        Box::pin(async move { Ok(self.size) })
    }

    /// Read a range of bytes using thread-local io_uring
    fn get_range(&self, range: Range<usize>) -> BoxFuture<'static, object_store::Result<Bytes>> {
        self.get_range_u64(range.start as u64..range.end as u64)
    }

    #[instrument(level = "debug", skip(self))]
    fn get_range_u64(&self, range: Range<u64>) -> BoxFuture<'static, object_store::Result<Bytes>> {
        let io_tracker = self.io_tracker.clone();
        let path = self.handle.path.clone();
        let len = match buffer_length(&range) {
            Ok(len) => len,
            Err(error) => return futures::future::ready(Err(error)).boxed(),
        };
        let num_bytes = len as u64;

        let metrics = self.io_tracker.begin_io("get");
        self.submit_read(range.start, len)
            .map(move |result| {
                metrics.record(&result, num_bytes);
                if result.is_ok() {
                    io_tracker.record_read("get_range", path, num_bytes, Some(range));
                }
                result
            })
            .boxed()
    }

    fn get_stream(&self) -> BoxFuture<'_, object_store::Result<ByteStream>> {
        self.get_range_stream_u64(0..self.size)
    }

    fn get_range_stream_u64(
        &self,
        range: Range<u64>,
    ) -> BoxFuture<'_, object_store::Result<ByteStream>> {
        super::stream_range(self.clone(), range)
    }

    /// Read the entire file using thread-local io_uring
    #[instrument(level = "debug", skip(self))]
    fn get_all(&self) -> BoxFuture<'static, object_store::Result<Bytes>> {
        let size = match buffer_length(&(0..self.size)) {
            Ok(size) => size,
            Err(error) => return futures::future::ready(Err(error)).boxed(),
        };
        let io_tracker = self.io_tracker.clone();
        let path = self.handle.path.clone();

        let metrics = self.io_tracker.begin_io("get");
        self.submit_read(0, size)
            .map(move |result| {
                let num_bytes = result.as_ref().map_or(0, |bytes| bytes.len() as u64);
                metrics.record(&result, num_bytes);
                if result.is_ok() {
                    io_tracker.record_read("get_all", path, num_bytes, None);
                }
                result
            })
            .boxed()
    }
}
