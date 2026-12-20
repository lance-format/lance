// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Per-execution metadata. Only the stream owns producers; a retained handle
//! can observe the outcome without keeping the dataset or a producer alive.

use std::fmt;
use std::num::NonZeroU64;
use std::pin::Pin;
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll, ready};

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use datafusion::common::tree_node::TreeNode;
use datafusion::execution::TaskContext;
use datafusion::logical_expr::{Expr, Volatility};
use futures::{FutureExt, Stream, StreamExt, TryStreamExt, future::BoxFuture};
use lance_datafusion::exec::{execute_plan_with_context, get_session_context, get_task_context};
use lance_index::scalar::inverted::{DOC_INDEX_COL, SCORE_COL};
use lance_io::stream::RecordBatchStream;

use super::{DatasetRecordBatchStream, Scanner};
use crate::dataset::mem_wal::DatasetMemWalExt;
use crate::{Error, Result};

/// Precision requested for the number of distinct visible matches before paging.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TrackTotalHits {
    /// Omit the total and use the ordinary data stream.
    #[default]
    Off,
    /// Account for every match.
    Exact,
    /// Return an exact count below the cap. Once enough distinct rows are
    /// certified, report the cap with [`HitRelation::GreaterThanOrEqual`].
    /// The cap may be any positive `u64`, including [`u64::MAX`].
    UpTo(NonZeroU64),
}

/// How the reported value relates to the full cardinality.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum HitRelation {
    /// The value equals the full cardinality.
    Exact,
    /// At least this many rows matched.
    GreaterThanOrEqual,
}

impl HitRelation {
    /// The canonical spelling returned by the language bindings.
    ///
    /// ```
    /// use lance::dataset::scanner::HitRelation;
    /// assert_eq!(HitRelation::Exact.as_str(), "eq");
    /// assert_eq!(HitRelation::GreaterThanOrEqual.as_str(), "gte");
    /// ```
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "eq",
            Self::GreaterThanOrEqual => "gte",
        }
    }
}

/// A count of distinct matching rows in this execution's dataset snapshot.
/// Projection, ordering, offset, and limit do not change the match domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
// This package's integration tests build expected values with struct literals.
#[cfg_attr(not(feature = "test-util"), non_exhaustive)]
pub struct TotalHits {
    /// Cardinality or threshold.
    pub value: u64,
    /// Precision of the value.
    pub relation: HitRelation,
}

impl TrackTotalHits {
    pub(super) fn summarize(self, count: u64) -> TotalHits {
        if let Self::UpTo(cap) = self
            && count >= cap.get()
        {
            return TotalHits {
                value: cap.get(),
                relation: HitRelation::GreaterThanOrEqual,
            };
        }
        TotalHits {
            value: count,
            relation: HitRelation::Exact,
        }
    }
}

/// Metadata fields to compute for one execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
// This package's integration tests build expected values with struct literals.
#[cfg_attr(not(feature = "test-util"), non_exhaustive)]
pub struct MetadataRequest {
    /// How to track the total.
    pub total_hits: TrackTotalHits,
}

impl MetadataRequest {
    /// Request an ordinary stream with no additional fields.
    pub fn new() -> Self {
        Self::default()
    }

    /// Request an exact or thresholded match count.
    #[must_use]
    pub fn track_total_hits(mut self, mode: TrackTotalHits) -> Self {
        self.total_hits = mode;
        self
    }
}

/// Published on successful end-of-stream, including an empty result page.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct QueryMetadata {
    /// Requested match count. Absent when tracking was off.
    pub total_hits: Option<TotalHits>,
    /// Opaque continuation token for cursor-paginated scans. Absent on EOF or
    /// when pagination was not requested.
    pub next_page_token: Option<String>,
}

/// Outcome of submitting a scanner with a metadata request.
#[derive(Debug)]
#[non_exhaustive]
pub enum MetadataExecutionError {
    /// No certified count exists for this query shape.
    UnsupportedMetadata(String),
    /// Cursor pagination rejected the token, snapshot, or query shape.
    Pagination(super::pagination::PaginationError),
    /// The data plan or metadata producer could not be prepared.
    Execution(Error),
}

impl fmt::Display for MetadataExecutionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedMetadata(reason) => write!(f, "UnsupportedMetadata: {reason}"),
            Self::Pagination(error) => error.fmt(f),
            Self::Execution(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for MetadataExecutionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Pagination(error) => Some(error),
            Self::Execution(error) => Some(error),
            _ => None,
        }
    }
}

impl From<Error> for MetadataExecutionError {
    fn from(error: Error) -> Self {
        Self::Execution(error)
    }
}

/// Why final metadata is unavailable.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum MetadataAccessError {
    /// The consumer has not yet observed EOF.
    Pending,
    /// The stream was closed or dropped before EOF.
    Cancelled,
    /// The stream or count producer failed.
    Failed(Arc<Error>),
}

impl fmt::Display for MetadataAccessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pending => f.write_str("query metadata is pending"),
            Self::Cancelled => f.write_str("query was cancelled before EOF"),
            Self::Failed(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for MetadataAccessError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Failed(error) => Some(error.as_ref()),
            _ => None,
        }
    }
}

/// A nonblocking observer of one result stream's completion.
#[derive(Clone, Debug)]
pub struct MetadataHandle(Arc<OnceLock<std::result::Result<QueryMetadata, MetadataAccessError>>>);

impl MetadataHandle {
    /// Return the final metadata or the current pending/terminal state.
    pub fn metadata(&self) -> std::result::Result<&QueryMetadata, MetadataAccessError> {
        self.0
            .get()
            .ok_or(MetadataAccessError::Pending)?
            .as_ref()
            .map_err(Clone::clone)
    }
}

type HitCounter = BoxFuture<'static, Result<TotalHits>>;

pub(super) enum CountSource {
    /// With no page boundary every returned scalar row passed the predicate.
    OutputBatches {
        mode: TrackTotalHits,
        count: u64,
    },
    Deferred(HitCounter),
}

/// A single streaming execution. Drop or close it to cancel both producers.
#[must_use = "poll or finish the result to drive the query"]
pub struct QueryResult {
    data: Option<DatasetRecordBatchStream>,
    schema: SchemaRef,
    counter: Option<CountSource>,
    page_token: Option<Arc<OnceLock<Option<String>>>>,
    completion: MetadataHandle,
}

impl QueryResult {
    fn new(data: DatasetRecordBatchStream, counter: Option<CountSource>) -> Self {
        Self {
            schema: data.schema(),
            data: Some(data),
            counter,
            page_token: None,
            completion: MetadataHandle(Arc::new(OnceLock::new())),
        }
    }

    pub(super) fn new_with_page_token(
        data: DatasetRecordBatchStream,
        counter: Option<CountSource>,
        page_token: Arc<OnceLock<Option<String>>>,
    ) -> Self {
        Self {
            schema: data.schema(),
            data: Some(data),
            counter,
            page_token: Some(page_token),
            completion: MetadataHandle(Arc::new(OnceLock::new())),
        }
    }

    /// Return the schema even if the execution is empty or has already completed.
    pub fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    /// Observe this execution independently from the stream owner.
    pub fn metadata_handle(&self) -> MetadataHandle {
        self.completion.clone()
    }

    /// Return immediately with the final metadata or the current state.
    pub fn metadata(&self) -> std::result::Result<&QueryMetadata, MetadataAccessError> {
        self.completion.metadata()
    }

    /// Cancel remaining work. Repeated calls preserve the first terminal outcome.
    pub fn close(&mut self) {
        self.data = None;
        self.counter = None;
        self.page_token = None;
        let _ = self.completion.0.set(Err(MetadataAccessError::Cancelled));
    }

    /// Drain remaining batches and return the final metadata.
    pub async fn finish(mut self) -> Result<QueryMetadata> {
        while self.try_next().await?.is_some() {}
        self.metadata().cloned().map_err(|error| match error {
            MetadataAccessError::Failed(source) => Error::Shared { source },
            other => Error::wrapped(Box::new(other)),
        })
    }

    fn fail(&mut self, error: Error) -> Poll<Option<Result<RecordBatch>>> {
        let source = Arc::new(error);
        self.data = None;
        self.counter = None;
        self.page_token = None;
        let _ = self
            .completion
            .0
            .set(Err(MetadataAccessError::Failed(source.clone())));
        Poll::Ready(Some(Err(Error::Shared { source })))
    }
}

impl Drop for QueryResult {
    fn drop(&mut self) {
        self.close();
    }
}

impl Stream for QueryResult {
    type Item = Result<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if let Some(data) = self.data.as_mut() {
            match ready!(data.poll_next_unpin(cx)) {
                Some(Ok(batch)) => {
                    if let Some(CountSource::OutputBatches { mode, count }) = &mut self.counter {
                        *count = mode
                            .summarize(count.saturating_add(batch.num_rows() as u64))
                            .value;
                    }
                    return Poll::Ready(Some(Ok(batch)));
                }
                Some(Err(error)) => return self.fail(error),
                None => self.data = None,
            }
        } else if self.counter.is_none() {
            return Poll::Ready(None);
        }
        let total_hits = match &mut self.counter {
            Some(CountSource::Deferred(counter)) => match ready!(counter.as_mut().poll(cx)) {
                Ok(hits) => Some(hits),
                Err(error) => return self.fail(error),
            },
            Some(CountSource::OutputBatches { mode, count }) => Some(mode.summarize(*count)),
            None => None,
        };
        self.counter = None;
        let next_page_token = self
            .page_token
            .take()
            .and_then(|slot| slot.get().cloned().flatten());
        let _ = self.completion.0.set(Ok(QueryMetadata {
            total_hits,
            next_page_token,
        }));
        Poll::Ready(None)
    }
}

impl RecordBatchStream for QueryResult {
    fn schema(&self) -> SchemaRef {
        self.schema()
    }
}

impl Scanner {
    /// Open one data stream and its final metadata on the scanner's pinned dataset.
    /// Returns batches as the ordinary scan produces them. The EOF poll drives
    /// any remaining count work. [`QueryResult::metadata`] returns
    /// [`MetadataAccessError::Pending`] until that poll completes. Use
    /// [`QueryResult::close`] or drop the stream to cancel even if a caller
    /// still holds its [`MetadataHandle`].
    ///
    /// Explicit counting supports visible scalar scans with deterministic
    /// predicates and single-column, row-level term and positive OR searches.
    /// Unsupported plans return [`MetadataExecutionError::UnsupportedMetadata`]
    /// before yielding a batch. With [`TrackTotalHits::Off`], the scanner opens
    /// its ordinary data stream and the result reports an absent total.
    ///
    /// ```
    /// # use lance::Dataset;
    /// use lance::dataset::scanner::{MetadataRequest, TrackTotalHits};
    /// # async fn example(dataset: &Dataset) -> Result<(), Box<dyn std::error::Error>> {
    /// let result = dataset.scan().limit(Some(1), None)?
    ///     .try_into_stream_with_metadata(MetadataRequest::new().track_total_hits(TrackTotalHits::Exact))
    ///     .await?;
    /// let metadata = result.finish().await?;
    /// assert!(metadata.total_hits.is_some());
    /// # Ok(())
    /// # }
    /// ```
    pub async fn try_into_stream_with_metadata(
        &self,
        request: MetadataRequest,
    ) -> std::result::Result<QueryResult, MetadataExecutionError> {
        // Route cursor pagination BEFORE the TrackTotalHits::Off shortcut so
        // `next_page_token` is always computed and published at clean EOF.
        // Box the paginated execution future so its nested FTS/keyset state
        // machines stay erased behind `BoxFuture`, avoiding stack bloat and
        // preventing rustc's HRTB `Send is not general enough` failure in
        // downstream `#[async_trait]` callers (e.g. LanceDB `NativeTable`).
        if let Some(page_req) = &self.pagination {
            return self
                .execute_paginated_with_metadata(page_req, request)
                .boxed()
                .await;
        }
        if request.total_hits == TrackTotalHits::Off {
            return Ok(QueryResult::new(self.try_into_stream().await?, None));
        }
        if self.nearest.is_some()
            || self.minhash_query.is_some()
            || self.aggregate.is_some()
            || self.fast_search
            || self.include_deleted_rows
            || self.filter.query_filter.is_some()
        {
            return Err(MetadataExecutionError::UnsupportedMetadata(
                "total_hits requires a visible row-level scalar or simple lexical scan".into(),
            ));
        }
        if self.dataset.mem_wal_index_details().await?.is_some() {
            return Err(MetadataExecutionError::UnsupportedMetadata(
                "total_hits on MemWAL requires a fenced overlay view".into(),
            ));
        }
        if let Some(fragments) = &self.fragments {
            let mut seen = std::collections::HashSet::new();
            for fragment in fragments {
                if !seen.insert(fragment.id)
                    || self.dataset.find_fragment(fragment.id) != Some(fragment)
                {
                    return Err(MetadataExecutionError::UnsupportedMetadata(
                        "fragment scope must contain unique fragments from this read view".into(),
                    ));
                }
            }
        }

        let mut scanner = self.clone();
        if let Some(expr) = self.get_expr_filter()? {
            if self.full_text_query.is_some()
                && expr
                    .column_refs()
                    .iter()
                    .any(|column| matches!(column.name.as_str(), SCORE_COL | DOC_INDEX_COL))
            {
                return Err(MetadataExecutionError::UnsupportedMetadata(
                    "total_hits cannot apply an FTS result column as a row prefilter".into(),
                ));
            }
            // Freeze the resolved predicate once for data and count. Bind-time
            // constants (for example a folded timestamp) cannot drift at EOF.
            let unsupported = expr
                .exists(|node| {
                    Ok(match node {
                        Expr::ScalarFunction(f) => {
                            f.func.signature().volatility != Volatility::Immutable
                        }
                        Expr::HigherOrderFunction(f) => {
                            f.func.signature().volatility != Volatility::Immutable
                        }
                        Expr::ScalarVariable(..)
                        | Expr::Exists(_)
                        | Expr::ScalarSubquery(_)
                        | Expr::InSubquery(_)
                        | Expr::SetComparison(_)
                        | Expr::OuterReferenceColumn(..) => true,
                        _ => false,
                    })
                })
                .map_err(Error::from)?;
            if unsupported {
                return Err(MetadataExecutionError::UnsupportedMetadata(
                    "total_hits requires a deterministic row predicate".into(),
                ));
            }
            scanner.filter_expr(expr);
        }
        let options = scanner.execution_options();
        let context = get_task_context(&get_session_context(&options), &options)?;
        let counter = if scanner.full_text_query.is_some() {
            CountSource::Deferred(
                scanner
                    .fts_hit_counter(request.total_hits, context.clone())
                    .await?,
            )
        } else if !scanner.filter.is_none()
            && scanner.limit.is_none()
            && scanner.offset.unwrap_or(0) == 0
        {
            CountSource::OutputBatches {
                mode: request.total_hits,
                count: 0,
            }
        } else {
            CountSource::Deferred(scanner.scalar_hit_counter(request.total_hits, context.clone())?)
        };
        let plan = scanner.create_plan().await?;
        let data =
            DatasetRecordBatchStream::new(execute_plan_with_context(plan, options, context)?);
        Ok(QueryResult::new(data, Some(counter)))
    }

    pub(super) fn scalar_hit_counter(
        &self,
        mode: TrackTotalHits,
        context: Arc<TaskContext>,
    ) -> Result<HitCounter> {
        let mut scope = self.clone();
        if scope.filter.is_none()
            && scope.external_row_mask.is_none()
            && scope.physical_row_addr_prefilter.is_none()
        {
            return Ok(async move {
                let fragments = scope
                    .fragments
                    .as_deref()
                    .unwrap_or(scope.dataset.fragments());
                let mut count = 0;
                for fragment in fragments {
                    count += match fragment.num_rows() {
                        Some(rows) => rows,
                        None => {
                            scope
                                .dataset
                                .count_rows_in_fragments(&[fragment.id as u32])
                                .await?
                        }
                    } as u64;
                    if matches!(mode, TrackTotalHits::UpTo(cap) if count >= cap.get()) {
                        break;
                    }
                }
                Ok(mode.summarize(count))
            }
            .boxed());
        }

        // This count-only branch shares the data task context and read view. A
        // page's projection, order, offset, and size never restrict its domain.
        scope.legacy_with_row_addr = false;
        scope.legacy_with_row_id = false;
        scope.fragment_id_column = None;
        scope.empty_project()?.with_row_address();
        scope.ordering = None;
        scope.offset = None;
        scope.limit = match mode {
            TrackTotalHits::UpTo(cap) => i64::try_from(cap.get()).ok(),
            _ => None,
        };
        scope.scan_stats_callback = None;
        scope.strict_batch_size = false;
        Ok(async move {
            let plan = scope.create_plan().await?;
            let mut stream = execute_plan_with_context(plan, scope.execution_options(), context)?;
            let mut count = 0;
            while let Some(batch) = stream.try_next().await? {
                count += batch.num_rows() as u64;
                if matches!(mode, TrackTotalHits::UpTo(cap) if count >= cap.get()) {
                    break;
                }
            }
            Ok(mode.summarize(count))
        }
        .boxed())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow_array::{Int32Array, RecordBatchIterator};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use futures::stream;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_index::{IndexType, scalar::ScalarIndexParams};
    use rstest::rstest;

    use crate::Dataset;
    use crate::dataset::WriteParams;
    use crate::index::DatasetIndexExt;

    fn rows(values: &[Option<i32>]) -> impl arrow_array::RecordBatchReader + Send + 'static {
        let schema = Arc::new(Schema::new(vec![Field::new("n", DataType::Int32, true)]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(values.to_vec()))],
        )
        .unwrap();
        RecordBatchIterator::new([Ok(batch)], schema)
    }

    #[rstest]
    #[case::physical_row_ids(false)]
    #[case::stable_row_ids(true)]
    #[tokio::test]
    async fn scalar_metadata_oracle(#[case] stable: bool) {
        let dir = TempStrDir::default();
        let base = [Some(0), None, Some(2), Some(3)];
        let tail = [Some(4), None, Some(6)];
        let params = WriteParams {
            enable_stable_row_ids: stable,
            max_rows_per_file: 2,
            max_rows_per_group: 2,
            ..Default::default()
        };
        let mut ds = Dataset::write(rows(&base), &dir, Some(params))
            .await
            .unwrap();
        ds.create_index(
            &["n"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
        ds.append(rows(&tail), None).await.unwrap();
        ds.delete("n = 2").await.unwrap();

        let expected = base
            .into_iter()
            .chain(tail)
            .filter(|n| n.is_some_and(|n| n != 2 && n >= 1))
            .count() as u64;
        let mut builder = ds.scan();
        builder
            .filter("n >= 1")
            .unwrap()
            .limit(Some(1), None)
            .unwrap();
        let request = MetadataRequest::new().track_total_hits(TrackTotalHits::Exact);
        let mut result = builder
            .try_into_stream_with_metadata(request)
            .await
            .unwrap();
        let handle = result.metadata_handle();
        assert!(matches!(
            handle.metadata(),
            Err(MetadataAccessError::Pending)
        ));
        assert_eq!(result.try_next().await.unwrap().unwrap().num_rows(), 1);
        // Concurrent writer commits a new manifest after data and before the count.
        ds.append(rows(&[Some(500)]), None).await.unwrap();
        assert!(matches!(
            handle.metadata(),
            Err(MetadataAccessError::Pending)
        ));
        assert!(result.try_next().await.unwrap().is_none());
        result.close();
        assert_eq!(
            handle.metadata().unwrap().total_hits,
            Some(TotalHits {
                value: expected,
                relation: HitRelation::Exact
            })
        );

        for (cap, relation) in [
            (expected - 1, HitRelation::GreaterThanOrEqual),
            (expected, HitRelation::GreaterThanOrEqual),
            (expected + 1, HitRelation::Exact),
            (u64::MAX, HitRelation::Exact),
        ] {
            let request = MetadataRequest::new()
                .track_total_hits(TrackTotalHits::UpTo(NonZeroU64::new(cap).unwrap()));
            let metadata = builder
                .try_into_stream_with_metadata(request)
                .await
                .unwrap()
                .finish()
                .await
                .unwrap();
            assert_eq!(
                metadata.total_hits,
                Some(TotalHits {
                    value: cap.min(expected),
                    relation
                })
            );
        }

        for (limit, offset) in [(0, None), (1, Some(1000))] {
            builder.limit(Some(limit), offset).unwrap();
            let mut result = builder
                .try_into_stream_with_metadata(request)
                .await
                .unwrap();
            while let Some(batch) = result.try_next().await.unwrap() {
                assert_eq!(batch.num_rows(), 0);
            }
            assert_eq!(
                result.metadata().unwrap().total_hits.unwrap().value,
                expected
            );
        }
        let mut new_version = ds.scan();
        new_version.filter("n >= 1").unwrap();
        assert_eq!(
            new_version
                .try_into_stream_with_metadata(request)
                .await
                .unwrap()
                .finish()
                .await
                .unwrap()
                .total_hits
                .unwrap()
                .value,
            expected + 1
        );
    }

    // Exercise full-width arithmetic without constructing a dataset with 2^64 rows.
    #[rstest]
    #[case::below_max(TrackTotalHits::UpTo(NonZeroU64::MAX), u64::MAX - 1, u64::MAX - 1, HitRelation::Exact)]
    #[case::at_max(
        TrackTotalHits::UpTo(NonZeroU64::MAX),
        u64::MAX,
        u64::MAX,
        HitRelation::GreaterThanOrEqual
    )]
    #[case::above_cap(
        TrackTotalHits::UpTo(NonZeroU64::MIN),
        u64::MAX,
        1,
        HitRelation::GreaterThanOrEqual
    )]
    #[case::exact_max(TrackTotalHits::Exact, u64::MAX, u64::MAX, HitRelation::Exact)]
    fn total_hits_at_u64_boundaries(
        #[case] mode: TrackTotalHits,
        #[case] cardinality: u64,
        #[case] value: u64,
        #[case] relation: HitRelation,
    ) {
        assert_eq!(mode.summarize(cardinality), TotalHits { value, relation });
    }

    #[tokio::test]
    async fn scalar_fragment_scope_and_visibility() {
        let dir = TempStrDir::default();
        let params = WriteParams {
            max_rows_per_file: 2,
            max_rows_per_group: 2,
            ..Default::default()
        };
        let mut ds = Dataset::write(rows(&[Some(1), Some(2), None, Some(4)]), &dir, Some(params))
            .await
            .unwrap();
        ds.delete("n = 4").await.unwrap();
        let request = MetadataRequest::new().track_total_hits(TrackTotalHits::Exact);
        let last = ds.fragments().last().unwrap().clone();
        let mut scanner = ds.scan();
        scanner
            .with_fragments(vec![last.clone()])
            .limit(Some(0), None)
            .unwrap();
        let metadata = scanner
            .try_into_stream_with_metadata(request)
            .await
            .unwrap()
            .finish()
            .await
            .unwrap();
        assert_eq!(metadata.total_hits.unwrap().value, 1);
        scanner.filter("n = 4").unwrap();
        let metadata = scanner
            .try_into_stream_with_metadata(request)
            .await
            .unwrap()
            .finish()
            .await
            .unwrap();
        assert_eq!(metadata.total_hits.unwrap().value, 0);
        scanner.with_fragments(vec![last.clone(), last]);
        assert!(matches!(
            scanner.try_into_stream_with_metadata(request).await,
            Err(MetadataExecutionError::UnsupportedMetadata(_))
        ));
    }

    #[tokio::test]
    async fn reject_volatile_predicate_before_yielding_rows() {
        let dir = TempStrDir::default();
        let ds = Dataset::write(rows(&[Some(1)]), &dir, None).await.unwrap();
        let mut scan = ds.scan();
        scan.filter("random() > 0.5").unwrap();
        let request = MetadataRequest::new().track_total_hits(TrackTotalHits::Exact);
        assert!(matches!(
            scan.try_into_stream_with_metadata(request).await,
            Err(MetadataExecutionError::UnsupportedMetadata(_))
        ));
    }

    #[tokio::test]
    async fn scalar_metadata_preserves_data_batches_and_callback() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::dataset::scanner::FragmentSlice;

        let dir = TempStrDir::default();
        let ds = Dataset::write(rows(&(0..10).map(Some).collect::<Vec<_>>()), &dir, None)
            .await
            .unwrap();
        let mut scan = ds.scan();
        let fragment_id = ds.fragments()[0].id as u32;
        scan.with_fragment_slices(&[FragmentSlice {
            fragment_id,
            row_offset: 2,
            row_count: 6,
        }])
        .await
        .unwrap();
        let completions = Arc::new(AtomicUsize::new(0));
        let observed = completions.clone();
        scan.scan_stats_callback(Arc::new(move |_| {
            observed.fetch_add(1, Ordering::Relaxed);
        }))
        .filter("n >= 3")
        .unwrap()
        .project_with_transform(&[("doubled", "n * 2")])
        .unwrap()
        .batch_size(2)
        .strict_batch_size(true)
        .limit(Some(3), Some(1))
        .unwrap();
        let baseline: Vec<_> = scan
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(completions.load(Ordering::Relaxed), 1);
        assert_eq!(
            baseline
                .iter()
                .map(RecordBatch::num_rows)
                .collect::<Vec<_>>(),
            vec![2, 1]
        );
        let mut result = scan
            .try_into_stream_with_metadata(
                MetadataRequest::new().track_total_hits(TrackTotalHits::Exact),
            )
            .await
            .unwrap();
        let batches = result.by_ref().try_collect::<Vec<_>>().await.unwrap();
        assert_eq!(batches, baseline);
        assert_eq!(result.metadata().unwrap().total_hits.unwrap().value, 5);
        assert_eq!(completions.load(Ordering::Relaxed), 2);
    }

    #[tokio::test]
    async fn scalar_metadata_empty_and_off() {
        let dir = TempStrDir::default();
        let ds = Dataset::write(rows(&[]), &dir, None).await.unwrap();
        for mode in [TrackTotalHits::Off, TrackTotalHits::Exact] {
            let scan = ds
                .scan()
                .try_into_stream_with_metadata(MetadataRequest::new().track_total_hits(mode))
                .await
                .unwrap();
            let metadata = scan.finish().await.unwrap();
            assert_eq!(
                metadata.total_hits,
                (mode != TrackTotalHits::Off).then_some(TotalHits {
                    value: 0,
                    relation: HitRelation::Exact
                })
            );
        }
    }

    fn test_stream(
        batches: Vec<datafusion::error::Result<RecordBatch>>,
    ) -> DatasetRecordBatchStream {
        let schema = Arc::new(Schema::empty());
        DatasetRecordBatchStream::new(Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::iter(batches),
        )))
    }

    #[rstest]
    #[case::close(true)]
    #[case::drop(false)]
    #[tokio::test]
    async fn metadata_cancel_releases_deferred_producer(#[case] close: bool) {
        let resource = Arc::new(());
        let observer = Arc::downgrade(&resource);
        let counter = async move {
            let _resource = resource;
            futures::future::pending().await
        }
        .boxed();
        let mut result = QueryResult::new(
            test_stream(vec![Ok(RecordBatch::new_empty(Arc::new(Schema::empty())))]),
            Some(CountSource::Deferred(counter)),
        );
        let handle = result.metadata_handle();
        assert!(result.try_next().await.unwrap().is_some());
        assert!(result.next().now_or_never().is_none());
        if close {
            result.close();
        }
        drop(result);
        assert!(observer.upgrade().is_none());
        assert!(matches!(
            handle.metadata(),
            Err(MetadataAccessError::Cancelled)
        ));
    }

    #[rstest]
    #[case::ranking(true)]
    #[case::counter(false)]
    #[tokio::test]
    async fn metadata_failure_after_first_batch(#[case] data_fails: bool) {
        let mut batches = vec![Ok(RecordBatch::new_empty(Arc::new(Schema::empty())))];
        if data_fails {
            batches.push(Err(datafusion::error::DataFusionError::Execution(
                "ranking failed".into(),
            )));
        }
        let counter = async move {
            if data_fails {
                panic!("deferred producer ran after a data error");
            }
            Err(Error::io("count failed"))
        }
        .boxed();
        let mut result =
            QueryResult::new(test_stream(batches), Some(CountSource::Deferred(counter)));
        assert!(result.try_next().await.unwrap().is_some());
        let error = result.try_next().await.unwrap_err();
        match result.metadata() {
            Err(MetadataAccessError::Failed(source)) => {
                assert_eq!(source.to_string(), error.to_string());
            }
            _ => panic!("missing terminal failure"),
        }
        assert!(result.next().await.is_none());
    }

    #[test]
    fn try_into_stream_with_metadata_is_general_send_in_async_trait() {
        #[lance_derive::async_trait]
        trait DownstreamTable: Send + Sync {
            async fn query_with_metadata(
                &self,
                dataset: &Dataset,
                fields: MetadataRequest,
            ) -> std::result::Result<QueryResult, MetadataExecutionError>;
        }

        struct Wrapper;

        #[lance_derive::async_trait]
        impl DownstreamTable for Wrapper {
            async fn query_with_metadata(
                &self,
                dataset: &Dataset,
                fields: MetadataRequest,
            ) -> std::result::Result<QueryResult, MetadataExecutionError> {
                let deadline =
                    Some(tokio::time::Instant::now() + std::time::Duration::from_secs(1));
                let execute_fut = async {
                    let scanner = dataset.scan();
                    scanner.try_into_stream_with_metadata(fields).await
                };
                match deadline {
                    Some(instant) => tokio::time::timeout_at(instant, execute_fut).await.unwrap(),
                    None => execute_fut.await,
                }
            }
        }

        fn assert_impl<T: DownstreamTable>() {
            let _ = T::query_with_metadata;
        }
        assert_impl::<Wrapper>();
    }
}
