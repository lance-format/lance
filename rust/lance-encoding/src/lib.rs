// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors
#![cfg_attr(coverage, feature(coverage_attribute))]
#![warn(clippy::undocumented_unsafe_blocks)]

//! Encoding and decoding for the Lance file format.
//!
//! # Reader error contract
//!
//! Decoders read bytes that may come from a damaged file, a foreign writer, or a
//! concurrent writer that crashed mid-write. Two kinds of failure are kept
//! apart, and neither is reported by panicking:
//!
//! - **Corruption.** The bytes are not a valid encoding of what the page
//!   metadata declares: a buffer is too short, a count disagrees with the
//!   payload length, a buffer range overflows, a required child is missing, or a
//!   field holds a value outside its declared domain. Report these with
//!   [`Error::corrupt_file_named`](lance_core::Error::corrupt_file_named), naming
//!   the encoding and the offending value or size.
//! - **Caller error.** The request, not the file, is wrong: an empty decode
//!   input where values were expected, or a requested schema or type that does
//!   not match what the encoder declared. Report these with
//!   [`Error::invalid_input`](lance_core::Error::invalid_input).
//!
//! A decoder must never panic, abort, or return partially initialized data for
//! any input bytes. Reachable panics are bugs, not error handling: `unwrap`,
//! `expect`, indexing, slicing, and integer arithmetic on file-supplied values
//! all need a checked form that produces one of the errors above.

use std::{ops::Range, sync::Arc};

use bytes::Bytes;
use futures::{FutureExt, TryFutureExt, future::BoxFuture};

use lance_core::Result;

mod array_encoding;
pub mod buffer;
pub mod compression;
pub mod compression_config;
pub mod constants;
pub mod data;
pub mod decoder;
pub mod encoder;
pub mod encodings;
pub mod format;
pub mod output_pool;
pub mod repdef;
pub mod statistics;
#[cfg(test)]
pub mod testing;
pub mod utils;

// We can definitely add support for big-endian machines someday.  However, it's not a priority and
// would involve extensive testing (probably through emulation) to ensure that the encodings are
// correct.
#[cfg(not(target_endian = "little"))]
compile_error!("Lance encodings only support little-endian systems.");

/// Result of attempting to fulfill an I/O request synchronously via
/// [`EncodingsIo::submit_request_or_sync`].
pub enum SubmittedIoRequest {
    /// Every range was served synchronously. The optional guard holds any
    /// scheduler backpressure reservation and must stay alive until the
    /// returned bytes are consumed or cancelled.
    Ready(Result<Vec<Bytes>>, Option<Arc<dyn Send + Sync>>),
    /// At least one range could not be served synchronously (or backpressure
    /// prevented synchronous admission).
    Pending(BoxFuture<'static, Result<Vec<Bytes>>>),
}

/// A trait for an I/O service
///
/// This represents the I/O API that the encoders and decoders need in order to operate.
/// We specify this as a trait so that lance-encodings does not need to depend on lance-io
///
/// In general, it is assumed that this trait will be implemented by some kind of "file reader"
/// or "file scheduler".  The encodings here are all limited to accessing a single file.
pub trait EncodingsIo: std::fmt::Debug + Send + Sync {
    /// Whether each submission reserves its raw buffers before I/O. A wrapper
    /// must preserve the reservation if it copies those buffers.
    #[doc(hidden)]
    fn has_payload_read_budget(&self) -> bool {
        false
    }

    /// Whether this I/O service supports whole-page reads without the default
    /// chunk split and tail parallel-read split.
    fn supports_whole_page_reads(&self) -> bool {
        false
    }

    /// Maximum single range read size configured for the underlying storage,
    /// when known.
    fn max_iop_size(&self) -> Option<u64> {
        None
    }

    /// An optional reservation that the caller already acquired for the
    /// decoded output and decoder workspace of this read.
    ///
    /// Readers must retain the owner in started decode tasks and their output.
    /// Providing an owner does not establish the allocation bound. The caller
    /// must size and admit all relevant operations before starting the read.
    #[doc(hidden)]
    fn decode_reservation(&self) -> Option<Arc<dyn Send + Sync>> {
        None
    }

    /// Reserve a caller-sized decode budget from the same pool as this file's reads.
    #[doc(hidden)]
    fn with_decode_budget(&self, _bytes: u64) -> lance_core::Result<Option<Arc<dyn EncodingsIo>>> {
        Ok(None)
    }

    /// Reserve workspace from this file's hard pool without changing the I/O scope.
    #[doc(hidden)]
    fn reserve_payload_workspace(
        &self,
        bytes: u64,
    ) -> lance_core::Result<Option<Arc<dyn Send + Sync>>> {
        Ok(self
            .with_decode_budget(bytes)?
            .and_then(|io| io.decode_reservation()))
    }

    /// Keep the read-wide lease and acquire scratch and retained leases for
    /// reads with per-batch accounting, before draining or assembling a batch.
    #[doc(hidden)]
    fn reserve_decode_batch(
        &self,
        _inputs: usize,
    ) -> lance_core::Result<decoder::BatchDecodeReservation> {
        Ok(decoder::BatchDecodeReservation::read_only(
            self.decode_reservation(),
        ))
    }

    /// The optional recorder attached by [`Self::with_io_stats`]. A decoder can
    /// charge intermediate buffers without retaining the I/O scheduler.
    fn scoped_io_stats(&self) -> Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>> {
        None
    }

    /// Submit an I/O request
    ///
    /// The response must contain a `Bytes` object for each range requested even if the underlying
    /// I/O was coalesced into fewer actual requests.
    ///
    /// # Arguments
    ///
    /// * `ranges` - the byte ranges to request
    /// * `priority` - the priority of the request
    ///
    /// Priority should be set to the lowest row number that this request is delivering data for.
    /// This is important in cases where indirect I/O causes high priority requests to be submitted
    /// after low priority requests.  We want to fulfill the indirect I/O more quickly so that we
    /// can decode as quickly as possible.
    ///
    /// The implementation should be able to handle empty ranges, and should return an empty
    /// byte buffer for each empty range.
    fn submit_request(
        &self,
        range: Vec<Range<u64>>,
        priority: u64,
    ) -> BoxFuture<'static, Result<Vec<Bytes>>>;

    /// Attempt to fulfill an I/O request synchronously without entering the
    /// async scheduler or allocating a future, falling back to asynchronous
    /// submission when any range misses or backpressure prevents synchronous
    /// admission.
    fn submit_request_or_sync(&self, ranges: Vec<Range<u64>>, priority: u64) -> SubmittedIoRequest {
        SubmittedIoRequest::Pending(self.submit_request(ranges, priority))
    }

    /// Submit an I/O request with a single range
    ///
    /// This is just a utitliy function that wraps [`EncodingsIo::submit_request`] for the common
    /// case of a single range request.
    fn submit_single(
        &self,
        range: std::ops::Range<u64>,
        priority: u64,
    ) -> BoxFuture<'static, lance_core::Result<bytes::Bytes>> {
        self.submit_request(vec![range], priority)
            .map_ok(|mut v| v.pop().unwrap())
            .boxed()
    }

    /// Returns a version of this I/O service that bypasses backpressure for all requests.
    ///
    /// This is intended for indirect I/O (e.g. fetching items after decoding offsets) where
    /// blocking on backpressure could cause deadlocks or excessive latency.
    ///
    /// Returns `None` if this implementation does not support bypass (e.g. in-memory or test
    /// schedulers), in which case the caller should fall back to using self.
    fn with_bypass_backpressure(&self) -> Option<Arc<dyn EncodingsIo>> {
        None
    }

    /// Returns a version of this I/O service that additionally records the I/O it
    /// performs into `stats`, on top of any global accounting.  This is the seam
    /// used to measure exact per-scope (e.g. per-query) I/O without re-opening
    /// files: wrap a reader's I/O service, perform the reads, then inspect the
    /// recorder.
    ///
    /// Returns `None` if this implementation does not support per-scope I/O
    /// statistics (e.g. in-memory or test schedulers), in which case the caller
    /// should fall back to using self (and no statistics are recorded).
    fn with_io_stats(
        &self,
        _stats: Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>,
    ) -> Option<Arc<dyn EncodingsIo>> {
        None
    }

    /// Returns a version of this I/O service that merges the ranges of a
    /// request that are at most `gap` bytes apart into one read, in place of
    /// its own coalescing rule. Every range still receives exactly its bytes,
    /// so decoded data is unchanged; only the number and size of the reads
    /// differ.
    ///
    /// Returns `None` if this implementation does not coalesce requests (e.g.
    /// in-memory or test schedulers), in which case the caller should fall
    /// back to using self.
    fn with_coalesce_gap(&self, _gap: u64) -> Option<Arc<dyn EncodingsIo>> {
        None
    }

    /// Returns a version of this I/O service that turns the ranges of each
    /// request into the reads `planner` plans, in place of its own coalescing
    /// rule. Every range still receives exactly its bytes, so decoded data is
    /// unchanged; only the number and size of the reads differ.
    ///
    /// Returns `None` if this implementation does not coalesce requests (e.g.
    /// in-memory or test schedulers), in which case the caller should fall
    /// back to using self.
    fn with_request_planner(
        &self,
        _planner: Arc<lance_core::utils::request_planner::RequestPlanner>,
    ) -> Option<Arc<dyn EncodingsIo>> {
        None
    }

    /// Returns a version of this I/O service that allows guarded secondary
    /// coalescing for multi-wave cloud bursts.
    ///
    /// Intended only for decoded tabular page-data reads whose returned buffers
    /// are decoded and dropped immediately, not for cached page initialization
    /// or raw slice APIs that retain `Bytes::slice` handles.
    #[doc(hidden)]
    fn with_cloud_burst_coalescing(&self) -> Option<Arc<dyn EncodingsIo>> {
        None
    }

    /// How many bytes the scan behind this I/O service reads ahead of the
    /// decoder before it waits for the decoder to consume them (the scan's
    /// `io_buffer_size`): `Some(0)` if it never waits, and `None` if this
    /// implementation has no such budget. A service from
    /// [`Self::with_bypass_backpressure`] reports the same budget, although its
    /// own reads never wait on it.
    fn io_buffer_size(&self) -> Option<u64> {
        None
    }

    /// Maximum size of a speculative single-range read that fits the I/O
    /// budget and is submitted without splitting. `None` if unsupported.
    fn max_single_prefetch_size(&self) -> Option<u64> {
        None
    }

    /// The ranges of one request at most this many bytes apart are read
    /// together, including the bytes between them. 0 when the implementation
    /// reads every range on its own.
    fn coalesce_gap(&self) -> u64 {
        0
    }
}

/// An implementation of EncodingsIo that serves data from an in-memory buffer
#[derive(Debug)]
pub struct BufferScheduler {
    data: Bytes,
}

impl BufferScheduler {
    pub fn new(data: Bytes) -> Self {
        Self { data }
    }

    fn satisfy_request(&self, req: Range<u64>) -> Bytes {
        self.data.slice(req.start as usize..req.end as usize)
    }
}

impl EncodingsIo for BufferScheduler {
    fn submit_request_or_sync(
        &self,
        ranges: Vec<Range<u64>>,
        _priority: u64,
    ) -> SubmittedIoRequest {
        SubmittedIoRequest::Ready(
            Ok(ranges
                .into_iter()
                .map(|range| self.satisfy_request(range))
                .collect()),
            None,
        )
    }

    fn submit_request(
        &self,
        ranges: Vec<Range<u64>>,
        _priority: u64,
    ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
        std::future::ready(Ok(ranges
            .into_iter()
            .map(|range| self.satisfy_request(range))
            .collect::<Vec<_>>()))
        .boxed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_scheduler_keeps_whole_page_defaults() {
        let io = BufferScheduler::new(bytes::Bytes::from_static(b"abcd"));
        assert!(!io.has_payload_read_budget());
        assert!(!io.supports_whole_page_reads());
        assert_eq!(io.max_iop_size(), None);
    }
}
