// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::any::Any;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::RecordBatch;
use async_trait::async_trait;
use bytes::Bytes;
use futures::stream::BoxStream;

use crate::{Error, Result, RowMask, RowSet};

pub type BatchStream = BoxStream<'static, Result<RecordBatch>>;

/// The files of one segment, or of one build task's inputs, by relative name.
///
/// Where they live, how they are authorized and how reads are scheduled is the
/// host's business.
#[async_trait]
pub trait SegmentReader: Send + Sync {
    /// The size of a file, or [`Error::NotFound`].
    async fn size(&self, file: &str) -> Result<u64>;

    /// Read byte ranges of one file, in the order given.
    async fn read(&self, file: &str, ranges: &[Range<u64>]) -> Result<Vec<Bytes>>;
}

/// Memory the host lends to one open segment, counted against its own budget.
///
/// An entry can disappear at any time.
#[async_trait]
pub trait SegmentCache: Send + Sync {
    async fn get(&self, key: &[u8]) -> Option<Arc<dyn Any + Send + Sync>>;

    async fn insert(&self, key: &[u8], value: Arc<dyn Any + Send + Sync>, bytes: usize);
}

/// What the host provides while a segment is open.
#[derive(Clone)]
pub struct OpenContext {
    pub files: Arc<dyn SegmentReader>,
    pub cache: Arc<dyn SegmentCache>,
}

/// The answer to a filter.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FilterResult {
    /// Rows that match, or may match if the plan promised a superset.
    pub rows: RowSet,
    /// Rows for which the predicate is NULL, so that Lance can negate it.
    pub nulls: RowSet,
}

/// How to walk a segment in key order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OrderedRequest {
    /// Return only the rows an exact [`FilterPlan`](crate::FilterPlan) on this
    /// column selects. `None` returns every row, null keys included.
    pub filter: Option<Bytes>,
    pub descending: bool,
    pub nulls_first: bool,
}

/// One top-k search of one segment, or of a group.
#[derive(Debug, Clone)]
pub struct RankRequest {
    /// From [`RankPlan::query`](crate::RankPlan::query).
    pub query: Bytes,
    /// `None` returns every match.
    pub k: Option<usize>,
    /// The rows each segment may answer for, in the order the segments were
    /// opened. Applied during the search, so that k rows survive it.
    ///
    /// Segments differ because one may still hold old entries for rows that
    /// another has since taken over.
    pub masks: Vec<RowMask>,
    /// The merged result of every [`IndexSegment::rank_state`], plus the same
    /// counts for rows outside the index. Set if the plan needs it.
    pub state: Option<Bytes>,
}

/// An open segment, or a group opened as one. Implement the methods the
/// plugin's planning promises.
#[async_trait]
pub trait IndexSegment: Send + Sync {
    /// Answer a planned filter.
    async fn filter(&self, _query: Bytes) -> Result<FilterResult> {
        not_supported("filter")
    }

    /// Batches of ([`VALUE`](crate::VALUE), [`ROW`](crate::ROW)) in key order.
    async fn ordered(&self, _request: OrderedRequest) -> Result<BatchStream> {
        not_supported("ordered")
    }

    /// This segment's share of the counts that scores depend on, such as
    /// [`bm25`](crate::bm25).
    async fn rank_state(&self, _query: Bytes) -> Result<Bytes> {
        not_supported("rank_state")
    }

    /// The k best rows, as batches of ([`ROW`](crate::ROW),
    /// [`SCORE`](crate::SCORE)) in any order.
    ///
    /// A score is the value of [`RankQuery::score`](crate::RankQuery::score), or
    /// close to it: Lance merges it with exact scores of the rows outside the
    /// index.
    async fn rank(&self, _request: RankRequest) -> Result<BatchStream> {
        not_supported("rank")
    }
}

fn not_supported<T>(method: &str) -> Result<T> {
    Err(Error::NotSupported(format!(
        "this segment does not implement `{method}`"
    )))
}
