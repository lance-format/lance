// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Timing of the reads that open a vector index.

use std::ops::Range;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use lance_core::utils::io_stats::IoStatsRecorder;

/// Reports how long the reads that open a vector index take to the query that
/// opens it.
///
/// The opened index is cached with the readers this is attached to, and serves
/// other queries. [`Self::close`] it before sharing the index, or their reads
/// would report to the query that opened it.
///
/// It reports no counts: the query adds those from the open's scheduler.
#[derive(Debug)]
pub struct OpenReadTimings {
    /// The opening query's recorder, or `None` once the index is open.
    query: Mutex<Option<Arc<dyn IoStatsRecorder>>>,
}

impl OpenReadTimings {
    pub fn new(query: Arc<dyn IoStatsRecorder>) -> Self {
        Self {
            query: Mutex::new(Some(query)),
        }
    }

    /// Stop reporting, and release the opening query's recorder.
    pub fn close(&self) {
        self.query.lock().unwrap_or_else(|e| e.into_inner()).take();
    }

    fn query(&self) -> Option<Arc<dyn IoStatsRecorder>> {
        self.query.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

impl IoStatsRecorder for OpenReadTimings {
    fn record_request(&self, _ranges: &[Range<u64>]) {}

    fn records_cloud_reader_attempts(&self) -> bool {
        self.query()
            .is_some_and(|query| query.records_cloud_reader_attempts())
    }

    fn record_cloud_read_timing(
        &self,
        response_time: Duration,
        body_time: Duration,
        longest_gap: Duration,
    ) {
        if let Some(query) = self.query() {
            query.record_cloud_read_timing(response_time, body_time, longest_gap);
        }
    }
}
