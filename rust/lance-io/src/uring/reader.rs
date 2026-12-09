// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! UringReader implementation.

use super::future::UringReadFuture;
use super::requests::IoRequest;
use super::thread::{QueuedRequest, THREAD_SELECTOR, URING_THREADS};
use super::{DEFAULT_URING_BLOCK_SIZE, DEFAULT_URING_IO_PARALLELISM, URING_BLOCK_SIZE};
use crate::local::open_reader_file;
use crate::object_store::rooted_local::RootedLocal;
use crate::traits::{ByteStream, Reader, buffer_length, checked_usize};
use crate::uring::requests::RequestState;
use crate::utils::tracking_store::IOTracker;
use bytes::{Bytes, BytesMut};
use futures::FutureExt;
use futures::future::BoxFuture;
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};
use object_store::path::Path;
use std::fs::File;
use std::future::Future;
use std::io::{self, ErrorKind};
use std::ops::Range;
use std::pin::Pin;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use tracing::instrument;

/// File handle for io_uring operations.
///
/// Keeps the file open; each read request issued against it holds the file too.
/// The file closes when the reader and its outstanding reads are dropped.
#[derive(Debug)]
pub(super) struct UringFileHandle {
    /// The file to read from
    pub(super) file: Arc<File>,

    /// Object store path
    pub(super) path: Path,
}

impl UringFileHandle {
    pub(super) fn new(file: File, path: Path) -> Self {
        Self {
            file: Arc::new(file),
            path,
        }
    }
}

/// io_uring-based reader for local files.
///
/// This reader uses a dedicated process-wide thread running an io_uring event loop
/// for high-performance asynchronous I/O.
#[derive(Clone, Debug)]
pub struct UringReader {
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

impl DeepSizeOf for UringReader {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        // Skip file handle (just a system resource)
        // Only count the path's deep size
        self.handle.path.as_ref().deep_size_of_children(context)
    }
}

impl UringReader {
    /// Open a file with io_uring.
    ///
    /// This is the internal constructor used by ObjectStore.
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

    /// Submit a read request to the io_uring thread via channel and return a future.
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

        // Create IoRequest with all data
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

        if URING_THREADS.threads.is_empty() {
            let initialization_errors = if URING_THREADS.initialization_errors.is_empty() {
                "LANCE_URING_THREAD_COUNT is 0".to_owned()
            } else {
                URING_THREADS.initialization_errors.join("; ")
            };
            return Box::pin(async move {
                Err(object_store::Error::Generic {
                    store: "UringReader",
                    source: Box::new(io::Error::other(format!(
                        "no io_uring worker threads are available: {initialization_errors}"
                    ))),
                })
            });
        }

        // Select thread in round-robin fashion
        let thread_idx = (THREAD_SELECTOR.fetch_add(1, Ordering::Relaxed) as usize)
            % URING_THREADS.threads.len();
        let thread = &URING_THREADS.threads[thread_idx];

        if !thread.is_alive.load(Ordering::Acquire) {
            return Box::pin(async move {
                Err(object_store::Error::Generic {
                    store: "UringReader",
                    source: Box::new(io::Error::new(
                        io::ErrorKind::BrokenPipe,
                        "io_uring thread died",
                    )),
                })
            });
        }

        // Send to selected thread via channel
        match thread
            .request_tx
            .send(QueuedRequest::new(Arc::clone(&request)))
        {
            Ok(()) => Box::pin(UringReadFuture { request }),
            Err(_) => Box::pin(async move {
                Err(object_store::Error::Generic {
                    store: "UringReader",
                    source: Box::new(io::Error::new(
                        io::ErrorKind::BrokenPipe,
                        "io_uring thread died",
                    )),
                })
            }),
        }
    }
}

impl Reader for UringReader {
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

    /// Returns the file size.
    fn size(&self) -> BoxFuture<'_, object_store::Result<usize>> {
        Box::pin(async move { checked_usize(self.size) })
    }

    fn size_u64(&self) -> BoxFuture<'_, object_store::Result<u64>> {
        Box::pin(async move { Ok(self.size) })
    }

    /// Read a range of bytes using io_uring.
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

    /// Read the entire file using io_uring.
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
