// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Two-level demand-driven adaptive fragment readahead for unindexed filtered
//! `LIMIT`/`OFFSET` scans (`scan_range_after_filter`).
//!
//! Avoids eager multi-fragment and whole-fragment speculative reads when a
//! broad filter satisfies `LIMIT` in the first fragment, while expanding
//! cleanly (`1 -> (max_readahead / 2).max(2) -> max_readahead` after Fragment 0
//! completes) when the logical probe window `W_0` does not satisfy `LIMIT`.

use std::future::Future;
use std::ops::Range;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::task::{Context, Poll};

use futures::stream::{BoxStream, FuturesOrdered};
use futures::{Stream, StreamExt};
use lance_core::Result;
use lance_select::RowAddrSelection;
use tokio::sync::Notify;
use tokio::sync::futures::OwnedNotified;

use super::{FilteredReadOptions, FilteredReadThreadingMode, ScopedFragmentRead, read_budget};

/// Extract a prefix of up to `max_rows` rows from sorted non-overlapping
/// `ranges`, leaving the exact remaining suffix in `ranges`.
pub(super) fn split_prefix_ranges(ranges: &mut Vec<Range<u64>>, max_rows: u64) -> Vec<Range<u64>> {
    if max_rows == 0 || ranges.is_empty() {
        return Vec::new();
    }
    let total = read_budget::range_rows(ranges);
    if max_rows >= total {
        return std::mem::take(ranges);
    }

    let mut prefix = Vec::new();
    let mut remaining = max_rows;
    let mut consumed = 0usize;

    for range in ranges.iter_mut() {
        let len = range.end.saturating_sub(range.start);
        if len == 0 {
            consumed += 1;
            continue;
        }
        if len <= remaining {
            prefix.push(range.clone());
            remaining -= len;
            consumed += 1;
            if remaining == 0 {
                break;
            }
        } else {
            let split_at = range.start + remaining;
            prefix.push(range.start..split_at);
            range.start = split_at;
            break;
        }
    }

    if consumed > 0 {
        ranges.drain(..consumed);
    }
    prefix
}

/// RAII lifetime guard for the logical probe window `W_0`.
///
/// Created *before* fallible `opener.open()` on Fragment 0, cloned onto every
/// physical batch / `UnitSplitter` sub-unit belonging to `W_0`, and
/// relinquished by `W_0`'s producing stream *before* awaiting
/// `wait_probe_released()`. When the final `Arc<ProbeGuard>` drops,
/// `finalize_probe(true)` runs idempotently so errors, cancellations,
/// all-deleted fragments, and `apply_soft_limit` partial-probe truncations can
/// never deadlock or leak Fragment 1 opens.
pub(super) struct ProbeGuard {
    state: Arc<AdaptiveReadaheadState>,
}

impl ProbeGuard {
    pub(super) fn mark_error(&self) {
        self.state.probe_had_error.store(true, Ordering::Release);
    }

    pub(super) fn mark_stream_exhausted(&self) {
        self.state
            .probe_stream_exhausted
            .store(true, Ordering::Release);
    }

    pub(super) fn record_batch(&self, scanned: u64, matched: u64) {
        self.state.record_probe_batch(scanned, matched);
    }
}

impl Drop for ProbeGuard {
    fn drop(&mut self) {
        self.state.finalize_probe(true);
    }
}

/// Stream wrapper for the logical probe window `W_0` that marks the stream as
/// cleanly exhausted and relinquishes the stream's own `Arc<ProbeGuard>` clone
/// immediately when `inner` returns `Poll::Ready(None)` — before any chained
/// tail stream awaits `wait_probe_released()`.
///
/// On stream error, marks `probe_had_error = true`. On early drop
/// (cancellation before `None`), drops the guard *without* marking exhausted.
pub(super) struct ProbeWindowStream<T> {
    inner: Option<BoxStream<'static, Result<T>>>,
    guard: Option<Arc<ProbeGuard>>,
}

impl<T> ProbeWindowStream<T> {
    pub(super) fn new(inner: BoxStream<'static, Result<T>>, guard: Arc<ProbeGuard>) -> Self {
        Self {
            inner: Some(inner),
            guard: Some(guard),
        }
    }
}

impl<T: Unpin> Stream for ProbeWindowStream<T> {
    type Item = Result<T>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        let Some(inner) = this.inner.as_mut() else {
            return Poll::Ready(None);
        };
        match inner.poll_next_unpin(cx) {
            Poll::Ready(Some(Ok(item))) => Poll::Ready(Some(Ok(item))),
            Poll::Ready(Some(Err(err))) => {
                if let Some(guard) = &this.guard {
                    guard.mark_error();
                }
                Poll::Ready(Some(Err(err)))
            }
            Poll::Ready(None) => {
                // Drop `inner` first so any `Arc<ProbeGuard>` captured inside
                // `inner`'s combinators is released before we mark exhausted
                // and drop our own handle.
                this.inner = None;
                if let Some(guard) = this.guard.take() {
                    guard.mark_stream_exhausted();
                    drop(guard);
                }
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

/// Shared lock-free scheduling state for one adaptive filtered `LIMIT` scan.
///
/// Uses a clean 2-stage policy:
/// 1. **Probing**: activates only when Fragment 0's probe window `W_0` can
///    potentially satisfy `limit_end`, admitting only Fragment 0 and reading
///    its logical probe prefix `W_0`.
/// 2. **Resolved**: if `W_0` produces `>= limit_end` matches without error,
///    admission closes permanently (Fragment 0's tail and Fragments `1..N` are
///    never opened); otherwise `target_readahead` expands to `max_readahead`.
///    While Fragment 0's tail is still draining, `AdaptiveFlattenBuffered`
///    polls Fragment 0 first and paces speculative prefetch to half of
///    `max_readahead` (at least 2) before opening the full `max_readahead`
///    window once Fragment 0 completes.
pub(super) struct AdaptiveReadaheadState {
    limit_end: u64,
    max_readahead: usize,
    probe_target_rows: AtomicU64,
    probe_released: AtomicBool,
    probe_finalized: AtomicBool,
    probe_stream_exhausted: AtomicBool,
    probe_had_error: AtomicBool,
    probe_satisfied: AtomicBool,
    limit_reached: AtomicBool,
    target_readahead: AtomicUsize,
    probe_scanned: AtomicU64,
    probe_matched: AtomicU64,
    ordered_matched_rows: AtomicU64,
    notify: Arc<Notify>,
}

impl AdaptiveReadaheadState {
    /// Construct adaptive readahead state when all activation invariants hold,
    /// including that there are multiple fragments (`num_fragments > 1`) and
    /// Fragment 0's actual probe window `W_0` can mathematically satisfy
    /// `limit_end`. Single-fragment scans, multi-fragment limits/deep offsets
    /// (`F_min > 1`), and limits larger than `W_0` return `None` so they take
    /// the baseline path without serializing an unwinnable probe.
    pub(super) fn try_new(
        options: &FilteredReadOptions,
        env_override: Option<usize>,
        indexed_scan: bool,
        scan_range_after_filter: Option<&Range<u64>>,
        scoped_fragments: &[ScopedFragmentRead],
        max_readahead: usize,
    ) -> Option<Arc<Self>> {
        if !matches!(
            options.threading_mode,
            FilteredReadThreadingMode::OnePartitionMultipleThreads(_)
        ) {
            return None;
        }
        let range = scan_range_after_filter?;
        if range.end <= range.start || indexed_scan || scoped_fragments.len() <= 1 {
            return None;
        }
        if options.fragment_readahead.is_some() || env_override.is_some() {
            return None;
        }

        let first_live_rows = Self::compute_first_fragment_live_rows(&scoped_fragments[0]);
        Self::from_first_fragment_live_rows(
            range.end,
            first_live_rows,
            scoped_fragments[0].batch_size,
            scoped_fragments.len(),
            max_readahead,
        )
    }

    pub(super) fn from_first_fragment_live_rows(
        limit_end: u64,
        first_fragment_live_rows: Option<u64>,
        first_fragment_batch_size: u32,
        num_fragments: usize,
        max_readahead: usize,
    ) -> Option<Arc<Self>> {
        if limit_end == 0 || num_fragments <= 1 {
            return None;
        }
        let probe_rows = u64::from(first_fragment_batch_size).max(1);
        let max_w0_rows = match first_fragment_live_rows {
            Some(live) if live <= probe_rows.saturating_mul(2) => live,
            Some(_) | None => probe_rows,
        };
        if max_w0_rows < limit_end {
            return None;
        }
        let max_bound = max_readahead.max(1).min(num_fragments);

        Some(Arc::new(Self {
            limit_end,
            max_readahead: max_bound,
            probe_target_rows: AtomicU64::new(0),
            probe_released: AtomicBool::new(false),
            probe_finalized: AtomicBool::new(false),
            probe_stream_exhausted: AtomicBool::new(false),
            probe_had_error: AtomicBool::new(false),
            probe_satisfied: AtomicBool::new(false),
            limit_reached: AtomicBool::new(false),
            target_readahead: AtomicUsize::new(1),
            probe_scanned: AtomicU64::new(0),
            probe_matched: AtomicU64::new(0),
            ordered_matched_rows: AtomicU64::new(0),
            notify: Arc::new(Notify::new()),
        }))
    }

    fn compute_first_fragment_live_rows(scoped: &ScopedFragmentRead) -> Option<u64> {
        let meta = scoped.fragment.metadata();
        let manifest_live = meta.num_rows().or(meta.physical_rows).map(|r| r as u64);
        if scoped.all_live_rows {
            return manifest_live;
        }
        if let Some(selection) = &scoped.physical_selection {
            let fragment_id = scoped.fragment.id() as u32;
            return match selection.get(&fragment_id) {
                Some(RowAddrSelection::Partial(bm)) => Some(bm.len()),
                Some(RowAddrSelection::Full) => manifest_live,
                None => Some(0),
            };
        }
        Some(read_budget::range_rows(&scoped.ranges))
    }

    pub(super) fn limit_end(&self) -> u64 {
        self.limit_end
    }

    pub(super) fn should_probe_boundary(&self) -> bool {
        true
    }

    pub(super) fn initial_readahead(&self) -> usize {
        1
    }

    pub(super) fn target_readahead(&self) -> usize {
        self.target_readahead.load(Ordering::Acquire)
    }

    pub(super) fn is_probe_released(&self) -> bool {
        self.probe_released.load(Ordering::Acquire)
    }

    pub(super) fn is_probe_satisfied(&self) -> bool {
        self.probe_satisfied.load(Ordering::Acquire)
    }

    pub(super) fn is_limit_reached(&self) -> bool {
        self.limit_reached.load(Ordering::Acquire)
    }

    /// Whether new fragment/tail admission is closed (strictly ordered output
    /// reached `limit_end`, the entire logical probe `W_0` succeeded with
    /// `>= limit_end` matches, or the probe encountered a fatal error).
    pub(super) fn is_admission_closed(&self) -> bool {
        self.is_limit_reached()
            || self.is_probe_satisfied()
            || self.probe_had_error.load(Ordering::Acquire)
    }

    /// Create an `Arc<ProbeGuard>` before fallible `opener.open()` on Fragment 0.
    pub(super) fn create_probe_guard(self: &Arc<Self>) -> Arc<ProbeGuard> {
        Arc::new(ProbeGuard {
            state: self.clone(),
        })
    }

    /// Record the exact live rows sliced into `W_0` (`w0_rows`).
    pub(super) fn set_probe_target_rows(&self, w0_rows: u64) {
        self.probe_target_rows.store(w0_rows, Ordering::Release);
    }

    /// Race-free wait until the logical probe `W_0` is released (or scan ends).
    pub(super) async fn wait_probe_released(&self) {
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.probe_released.load(Ordering::Acquire) {
                return;
            }
            notified.await;
        }
    }

    pub(super) fn notified_owned(&self) -> OwnedNotified {
        self.notify.clone().notified_owned()
    }

    /// Strictly in-order matched row accounting called exclusively inside
    /// `apply_hard_range` after `.try_buffered(num_threads)` re-ordering.
    pub(super) fn record_ordered_matched(&self, rows: u64) {
        if rows == 0 {
            return;
        }
        let total = self.ordered_matched_rows.fetch_add(rows, Ordering::AcqRel) + rows;
        if total >= self.limit_end {
            self.limit_reached.store(true, Ordering::Release);
            self.probe_released.store(true, Ordering::Release);
            self.notify.notify_waiters();
        }
    }

    /// Record one physical batch belonging to the logical probe window `W_0`.
    /// Does NOT jump concurrency on incomplete physical splits (e.g., 128-row
    /// `INITIAL_BYTE_ESTIMATE_ROWS` or `UnitSplitter` measurement probes).
    pub(super) fn record_probe_batch(&self, scanned: u64, matched: u64) {
        let probe_scanned = self.probe_scanned.fetch_add(scanned, Ordering::AcqRel) + scanned;
        self.probe_matched.fetch_add(matched, Ordering::AcqRel);

        let target_rows = self.probe_target_rows.load(Ordering::Acquire);
        if target_rows > 0
            && probe_scanned >= target_rows
            && !self.probe_had_error.load(Ordering::Acquire)
        {
            self.finalize_probe(false);
        }
    }

    /// Finalize the logical probe `W_0` at most once.
    pub(super) fn finalize_probe(&self, is_final_guard_drop: bool) {
        if self.probe_finalized.swap(true, Ordering::AcqRel) {
            return;
        }

        let had_error = self.probe_had_error.load(Ordering::Acquire);
        let scanned = self.probe_scanned.load(Ordering::Acquire);
        let matched = self.probe_matched.load(Ordering::Acquire);
        let target_rows = self.probe_target_rows.load(Ordering::Acquire);
        let stream_exhausted = self.probe_stream_exhausted.load(Ordering::Acquire);

        let full_probe_succeeded = target_rows > 0 && scanned >= target_rows;
        let truncated_probe_succeeded = is_final_guard_drop && stream_exhausted;
        if !had_error
            && scanned > 0
            && matched >= self.limit_end
            && (full_probe_succeeded || truncated_probe_succeeded)
        {
            // Store `probe_satisfied` BEFORE `probe_released` with Release so
            // any Acquire observer seeing `probe_released` also observes
            // `probe_satisfied == true` and closes fragment admission.
            self.probe_satisfied.store(true, Ordering::Release);
            self.probe_released.store(true, Ordering::Release);
            self.notify.notify_waiters();
            return;
        }

        if !had_error {
            self.target_readahead
                .fetch_max(self.max_readahead, Ordering::AcqRel);
        }

        self.probe_released.store(true, Ordering::Release);
        self.notify.notify_waiters();
    }
}

/// Fused dynamic-window ordered buffered + try-flatten stream combinator.
///
/// Generic over any asynchronous `upstream` stream. Polls an active `current`
/// fragment stream before admitting new fragments so Fragment 0's tail submits
/// its priority-0 I/O before speculative fragments spawn; caps post-probe
/// readahead to `(max_readahead / 2).max(2).min(max_readahead)` while
/// Fragment 0 is still draining, then opens the full `max_readahead` window
/// once Fragment 0 completes. Never blocks on upstream `Pending` when admitted
/// work exists, immediately loops back to fill after `current` finishes
/// (preventing stalls when `max_readahead == 1`), closes admission when
/// `probe_satisfied` or `limit_reached`, and wakes mid-fragment via
/// `OwnedNotified` whenever `target_readahead` increases.
pub(super) struct AdaptiveFlattenBuffered<St, F, Fut: Future, Item> {
    upstream: St,
    upstream_done: bool,
    make_fut: F,
    in_progress: FuturesOrdered<Fut>,
    current: Option<BoxStream<'static, Result<Item>>>,
    first_fragment_completed: bool,
    state: Arc<AdaptiveReadaheadState>,
    notified: Pin<Box<OwnedNotified>>,
}

impl<St, F, Fut, Item> AdaptiveFlattenBuffered<St, F, Fut, Item>
where
    St: Stream + Unpin,
    F: FnMut(St::Item) -> Fut + Unpin,
    Fut: Future<Output = Result<BoxStream<'static, Result<Item>>>>,
{
    pub(super) fn new(upstream: St, make_fut: F, state: Arc<AdaptiveReadaheadState>) -> Self {
        let mut notified = Box::pin(state.notified_owned());
        notified.as_mut().enable();
        Self {
            upstream,
            upstream_done: false,
            make_fut,
            in_progress: FuturesOrdered::new(),
            current: None,
            first_fragment_completed: false,
            state,
            notified,
        }
    }

    fn effective_limit(&self) -> usize {
        if self.state.is_admission_closed() {
            0
        } else if !self.state.is_probe_released() {
            self.state.initial_readahead()
        } else {
            let target = self.state.target_readahead();
            if self.first_fragment_completed {
                target
            } else {
                // While Fragment 0's tail is still draining after a probe miss,
                // pace speculative prefetch to half of `max_readahead` (at least
                // 2, bounded by `target`) to avoid a synchronized head-of-line
                // memory burst behind Fragment 0's tail and cut wasted prefetch
                // when Fragment 0's tail satisfies LIMIT.
                (target / 2).max(2).min(target)
            }
        }
    }

    fn fill_admission(&mut self, cx: &mut Context<'_>, limit: usize) -> bool {
        let mut upstream_pending = false;
        while !self.upstream_done
            && limit > 0
            && self.in_progress.len() + usize::from(self.current.is_some()) < limit
        {
            match self.upstream.poll_next_unpin(cx) {
                Poll::Ready(Some(item)) => {
                    let fut = (self.make_fut)(item);
                    self.in_progress.push_back(fut);
                }
                Poll::Ready(None) => {
                    self.upstream_done = true;
                    break;
                }
                Poll::Pending => {
                    upstream_pending = true;
                    break;
                }
            }
        }
        upstream_pending
    }

    fn poll_notify_and_rearm(&mut self, cx: &mut Context<'_>) -> bool {
        if self.notified.as_mut().poll(cx).is_ready() {
            let mut next = Box::pin(self.state.notified_owned());
            next.as_mut().enable();
            self.notified = next;
            true
        } else {
            false
        }
    }
}

impl<St, F, Fut, Item> Stream for AdaptiveFlattenBuffered<St, F, Fut, Item>
where
    St: Stream + Unpin,
    F: FnMut(St::Item) -> Fut + Unpin,
    Fut: Future<Output = Result<BoxStream<'static, Result<Item>>>>,
{
    type Item = Result<Item>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        loop {
            if this.state.is_limit_reached() {
                this.current = None;
                this.in_progress.clear();
                return Poll::Ready(None);
            }

            if let Some(current) = this.current.as_mut() {
                match current.poll_next_unpin(cx) {
                    Poll::Ready(Some(item)) => {
                        let limit = this.effective_limit();
                        this.fill_admission(cx, limit);
                        return Poll::Ready(Some(item));
                    }
                    Poll::Ready(None) => {
                        this.current = None;
                        this.first_fragment_completed = true;
                        continue;
                    }
                    Poll::Pending => {
                        let limit = this.effective_limit();
                        this.fill_admission(cx, limit);
                        if this.poll_notify_and_rearm(cx) {
                            continue;
                        }
                        return Poll::Pending;
                    }
                }
            }

            let limit = this.effective_limit();
            let upstream_pending = this.fill_admission(cx, limit);

            match this.in_progress.poll_next_unpin(cx) {
                Poll::Ready(Some(Ok(stream))) => {
                    this.current = Some(stream);
                    continue;
                }
                Poll::Ready(Some(Err(err))) => return Poll::Ready(Some(Err(err))),
                Poll::Ready(None) => {
                    if this.upstream_done || this.state.is_admission_closed() {
                        return Poll::Ready(None);
                    }
                    if !upstream_pending && this.effective_limit() > 0 {
                        continue;
                    }
                    if this.poll_notify_and_rearm(cx) {
                        continue;
                    }
                    return Poll::Pending;
                }
                Poll::Pending => {
                    if this.poll_notify_and_rearm(cx) {
                        continue;
                    }
                    return Poll::Pending;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn split_prefix_ranges_preserves_exact_partition() {
        let mut ranges = vec![0..5, 10..20, 30..35];
        let prefix = split_prefix_ranges(&mut ranges, 8);
        assert_eq!(prefix, vec![0..5, 10..13]);
        assert_eq!(ranges, vec![13..20, 30..35]);

        let prefix2 = split_prefix_ranges(&mut ranges, 7);
        assert_eq!(prefix2, vec![13..20]);
        assert_eq!(ranges, vec![30..35]);

        let prefix3 = split_prefix_ranges(&mut ranges, 100);
        assert_eq!(prefix3, vec![30..35]);
        assert!(ranges.is_empty());
    }

    #[test]
    fn split_prefix_ranges_handles_zero_and_empty() {
        let mut ranges = vec![0..10];
        assert!(split_prefix_ranges(&mut ranges, 0).is_empty());
        assert_eq!(ranges, vec![0..10]);

        let mut empty: Vec<Range<u64>> = Vec::new();
        assert!(split_prefix_ranges(&mut empty, 5).is_empty());
    }

    #[test]
    fn activation_handles_deletions_unknowns_and_large_limits() {
        // Broad limit satisfied in Fragment 0 W_0 -> activates with boundary probe
        let state = AdaptiveReadaheadState::from_first_fragment_live_rows(
            101,
            Some(395_833),
            16_384,
            24,
            24,
        )
        .expect("must activate when Fragment 0 W_0 can satisfy limit_end");
        assert_eq!(state.initial_readahead(), 1);
        assert!(state.should_probe_boundary());
        assert!(!state.is_probe_released());

        // Medium limit exceeding W_0 probe window (50_000 > 16_384 on large fragment)
        // cannot possibly be satisfied by W_0 -> bypasses adaptive to avoid a guaranteed wasted RTT
        assert!(
            AdaptiveReadaheadState::from_first_fragment_live_rows(
                50_000,
                Some(395_833),
                16_384,
                24,
                24,
            )
            .is_none()
        );

        // Small unsplit Fragment 0 (live <= 2 * batch_size) where W_0 covers the whole fragment
        let small_frag = AdaptiveReadaheadState::from_first_fragment_live_rows(
            20_000,
            Some(25_000),
            16_384,
            4,
            4,
        )
        .expect("must activate when unsplit small Fragment 0 can satisfy limit_end");
        assert_eq!(small_frag.initial_readahead(), 1);

        // Deep offset limit_end = 500_101 > Fragment 0 live rows -> bypasses adaptive
        assert!(
            AdaptiveReadaheadState::from_first_fragment_live_rows(
                500_101,
                Some(395_833),
                16_384,
                24,
                24,
            )
            .is_none()
        );

        // Leading known-empty Fragment 0 -> bypasses adaptive
        assert!(
            AdaptiveReadaheadState::from_first_fragment_live_rows(101, Some(0), 16_384, 4, 16)
                .is_none()
        );

        // Unknown live count on Fragment 0 with limit <= batch_size -> safely activates
        let state = AdaptiveReadaheadState::from_first_fragment_live_rows(101, None, 16_384, 8, 16)
            .expect("must activate when Fragment 0 live row count is unknown and limit <= W_0");
        assert_eq!(state.initial_readahead(), 1);
        assert!(state.should_probe_boundary());

        // Unknown live count on Fragment 0 with limit > batch_size -> bypasses adaptive
        assert!(
            AdaptiveReadaheadState::from_first_fragment_live_rows(50_000, None, 16_384, 8, 16)
                .is_none()
        );

        // Single fragment scan -> bypasses adaptive to avoid selective intra-fragment RTT risk
        assert!(
            AdaptiveReadaheadState::from_first_fragment_live_rows(
                101,
                Some(395_833),
                16_384,
                1,
                16,
            )
            .is_none()
        );
    }

    #[test]
    fn two_stage_probe_jumps_immediately_on_miss_and_closes_on_hit() {
        // Zero matches in W_0 -> immediate jump to max_readahead
        let zero =
            AdaptiveReadaheadState::from_first_fragment_live_rows(101, Some(395_833), 8192, 24, 24)
                .unwrap();
        zero.set_probe_target_rows(8192);
        {
            let guard = zero.create_probe_guard();
            guard.record_batch(8192, 0);
            guard.mark_stream_exhausted();
        }
        assert!(zero.is_probe_released());
        assert!(!zero.is_probe_satisfied());
        assert_eq!(zero.target_readahead(), 24);

        // Partial matches (100 < 101, e.g. clustered drought) -> immediate jump to max_readahead
        let partial =
            AdaptiveReadaheadState::from_first_fragment_live_rows(101, Some(395_833), 8192, 24, 24)
                .unwrap();
        partial.set_probe_target_rows(8192);
        {
            let guard = partial.create_probe_guard();
            guard.record_batch(8192, 100);
            guard.mark_stream_exhausted();
        }
        assert!(partial.is_probe_released());
        assert!(!partial.is_probe_satisfied());
        assert_eq!(partial.target_readahead(), 24);

        // All-deleted empty Fragment 0 (0 rows scanned) -> immediate jump to max_readahead
        let empty =
            AdaptiveReadaheadState::from_first_fragment_live_rows(101, None, 8192, 24, 24).unwrap();
        {
            let guard = empty.create_probe_guard();
            guard.mark_stream_exhausted();
        }
        assert!(empty.is_probe_released());
        assert!(!empty.is_probe_satisfied());
        assert_eq!(empty.target_readahead(), 24);

        // Satisfied probe (101 >= 101) -> closes admission permanently without raising readahead
        let hit =
            AdaptiveReadaheadState::from_first_fragment_live_rows(101, Some(395_833), 8192, 24, 24)
                .unwrap();
        hit.set_probe_target_rows(8192);
        {
            let guard = hit.create_probe_guard();
            guard.record_batch(8192, 101);
            guard.mark_stream_exhausted();
        }
        assert!(hit.is_probe_released());
        assert!(hit.is_probe_satisfied());
        assert!(hit.is_admission_closed());
        assert_eq!(hit.target_readahead(), 1);
    }

    #[test]
    fn partial_probe_soft_limit_truncation_closes_admission_without_error_leak() {
        // Delayed b0 (0 matches) + b1 (200 matches >= 101), b2 skipped by soft_limit
        let state =
            AdaptiveReadaheadState::from_first_fragment_live_rows(101, Some(395_833), 8192, 4, 4)
                .unwrap();
        state.set_probe_target_rows(8192);
        let g_stream = state.create_probe_guard();
        let g_b0 = g_stream.clone();
        let g_b1 = g_stream.clone();
        g_stream.mark_stream_exhausted();
        drop(g_stream);

        // b1 completes first with >= limit_end matches; b0 is still delayed
        g_b1.record_batch(4096, 200);
        drop(g_b1);
        assert!(!state.is_probe_released());
        assert!(!state.is_probe_satisfied());

        // b0 completes cleanly with 0 matches -> last guard drops -> closes admission
        g_b0.record_batch(128, 0);
        drop(g_b0);
        assert!(state.is_probe_released());
        assert!(state.is_probe_satisfied());
        assert!(state.is_admission_closed());

        // Now verify injected b0 error prevents probe_satisfied
        let err_state =
            AdaptiveReadaheadState::from_first_fragment_live_rows(101, Some(395_833), 8192, 4, 4)
                .unwrap();
        err_state.set_probe_target_rows(8192);
        let g_stream = err_state.create_probe_guard();
        let g_b0 = g_stream.clone();
        let g_b1 = g_stream.clone();
        g_stream.mark_stream_exhausted();
        drop(g_stream);

        g_b1.record_batch(4096, 200);
        drop(g_b1);
        g_b0.mark_error();
        drop(g_b0);
        assert!(err_state.is_probe_released());
        assert!(!err_state.is_probe_satisfied());
    }

    #[tokio::test]
    async fn adaptive_flatten_buffered_advances_when_max_readahead_is_one() {
        let state = AdaptiveReadaheadState::from_first_fragment_live_rows(50, Some(100), 100, 2, 1)
            .unwrap();
        state.finalize_probe(true);
        let upstream = futures::stream::iter(vec![0usize, 1usize]);
        let stream = AdaptiveFlattenBuffered::new(
            upstream,
            |frag| async move {
                Ok(futures::stream::iter(vec![Ok(frag * 10), Ok(frag * 10 + 1)]).boxed())
            },
            state,
        );
        let items: Vec<usize> = tokio::time::timeout(
            Duration::from_secs(2),
            stream.collect::<Vec<Result<usize>>>(),
        )
        .await
        .expect("max_readahead=1 stream must not stall")
        .into_iter()
        .collect::<Result<Vec<_>>>()
        .unwrap();
        assert_eq!(items, vec![0, 1, 10, 11]);
    }

    #[tokio::test]
    async fn adaptive_flatten_buffered_handles_pending_upstream_and_mid_fragment_wake() {
        let state =
            AdaptiveReadaheadState::from_first_fragment_live_rows(101, Some(395_833), 8192, 4, 4)
                .unwrap();
        state.set_probe_target_rows(8192);
        let guard = state.create_probe_guard();

        let (tx, rx) = async_channel::bounded::<usize>(4);
        let spawned = Arc::new(AtomicUsize::new(0));
        let spawned_clone = spawned.clone();
        let state_for_frag0 = state.clone();

        let upstream = futures::stream::unfold(rx, |rx| async move {
            let item = rx.recv().await.ok()?;
            Some((item, rx))
        });

        let mut stream = AdaptiveFlattenBuffered::new(
            Box::pin(upstream),
            move |frag| {
                let spawned = spawned_clone.clone();
                let state = state_for_frag0.clone();
                async move {
                    spawned.fetch_add(1, Ordering::AcqRel);
                    if frag == 0 {
                        let s = futures::stream::once(async move { Ok(0usize) })
                            .chain(futures::stream::once(async move {
                                state.wait_probe_released().await;
                                Ok(1usize)
                            }))
                            .boxed();
                        Ok(s)
                    } else {
                        Ok(futures::stream::iter(vec![Ok(frag * 10)]).boxed())
                    }
                }
            },
            state.clone(),
        );

        // Send frag 0 only; upstream will return Pending before EOF
        tx.send(0).await.unwrap();
        assert_eq!(stream.next().await.unwrap().unwrap(), 0);
        assert_eq!(spawned.load(Ordering::Acquire), 1);

        // Queue frags 1..3 and close channel, then poll into Pending while
        // frag 0 is blocked on `wait_probe_released()`.
        tx.send(1).await.unwrap();
        tx.send(2).await.unwrap();
        tx.send(3).await.unwrap();
        drop(tx);

        let waker = futures::task::noop_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(matches!(
            Pin::new(&mut stream).poll_next(&mut cx),
            Poll::Pending
        ));
        assert_eq!(
            spawned.load(Ordering::Acquire),
            1,
            "frags 1..3 must not be admitted while target_readahead == 1"
        );

        // Resolve probe with 0 matches -> jumps target_readahead to 4 and wakes mid-fragment
        guard.record_batch(8192, 0);
        guard.mark_stream_exhausted();
        drop(guard);

        let rest: Vec<usize> = tokio::time::timeout(
            Duration::from_secs(2),
            stream.collect::<Vec<Result<usize>>>(),
        )
        .await
        .expect("stream must wake and drain")
        .into_iter()
        .collect::<Result<Vec<_>>>()
        .unwrap();
        assert_eq!(rest, vec![1, 10, 20, 30]);
        assert_eq!(spawned.load(Ordering::Acquire), 4);
    }

    #[tokio::test]
    async fn adaptive_flatten_buffered_no_starvation_when_upstream_pending_with_open_slots() {
        // After probe misses, target_readahead jumps to 4 so open slots exist
        // while upstream is pending.
        let state =
            AdaptiveReadaheadState::from_first_fragment_live_rows(101, Some(500), 500, 4, 4)
                .unwrap();
        state.finalize_probe(true);
        assert_eq!(state.target_readahead(), 4);

        let (tx, rx) = async_channel::bounded::<usize>(4);
        let spawned = Arc::new(AtomicUsize::new(0));
        let spawned_clone = spawned.clone();
        let upstream = futures::stream::unfold(rx, |rx| async move {
            let item = rx.recv().await.ok()?;
            Some((item, rx))
        });

        let mut stream = AdaptiveFlattenBuffered::new(
            Box::pin(upstream),
            move |frag| {
                let spawned = spawned_clone.clone();
                async move {
                    spawned.fetch_add(1, Ordering::AcqRel);
                    Ok(futures::stream::iter(vec![Ok(frag * 10), Ok(frag * 10 + 1)]).boxed())
                }
            },
            state,
        );

        // Send ONLY frag 0 and keep `tx` open: slots 2..4 are available, so polling
        // `upstream` returns `Poll::Pending`. `AdaptiveFlattenBuffered` must
        // still immediately yield frag 0's ready items instead of starving.
        tx.send(0).await.unwrap();
        let first = tokio::time::timeout(Duration::from_millis(500), stream.next())
            .await
            .expect("ready item from frag 0 must not starve behind pending upstream")
            .unwrap()
            .unwrap();
        let second = tokio::time::timeout(Duration::from_millis(500), stream.next())
            .await
            .expect("second ready item from frag 0 must not starve behind pending upstream")
            .unwrap()
            .unwrap();
        assert_eq!((first, second), (0, 1));
        assert_eq!(spawned.load(Ordering::Acquire), 1);

        // With frag 0 exhausted and `tx` still open, polling must return Pending.
        let waker = futures::task::noop_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(matches!(
            Pin::new(&mut stream).poll_next(&mut cx),
            Poll::Pending
        ));

        // Send frag 1 while keeping `tx` open (upstream again returns Pending
        // for open slots), verify frag 1 yields without waiting for upstream EOF.
        tx.send(1).await.unwrap();
        let third = tokio::time::timeout(Duration::from_millis(500), stream.next())
            .await
            .expect("frag 1 must yield while upstream remains open and pending")
            .unwrap()
            .unwrap();
        let fourth = tokio::time::timeout(Duration::from_millis(500), stream.next())
            .await
            .expect("frag 1 second item must yield while upstream remains open")
            .unwrap()
            .unwrap();
        assert_eq!((third, fourth), (10, 11));
        assert_eq!(spawned.load(Ordering::Acquire), 2);

        // Close upstream and confirm clean EOF.
        drop(tx);
        assert!(stream.next().await.is_none());
    }

    #[tokio::test]
    async fn adaptive_flatten_buffered_polls_frag0_tail_before_spawning_and_paces_half_window() {
        let state =
            AdaptiveReadaheadState::from_first_fragment_live_rows(101, Some(395_833), 8192, 24, 16)
                .unwrap();
        state.set_probe_target_rows(8192);
        let guard = state.create_probe_guard();

        let events = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let tail_gate = Arc::new(Notify::new());
        let events_for_make = events.clone();
        let state_for_make = state.clone();
        let tail_gate_for_make = tail_gate.clone();

        let mut stream = AdaptiveFlattenBuffered::new(
            futures::stream::iter(0usize..20),
            move |frag| {
                let events = events_for_make.clone();
                let state = state_for_make.clone();
                let tail_gate = tail_gate_for_make.clone();
                events.lock().unwrap().push(format!("spawn:{frag}"));
                async move {
                    if frag == 0 {
                        let s = futures::stream::once(async move { Ok(0usize) })
                            .chain(futures::stream::once(async move {
                                state.wait_probe_released().await;
                                events.lock().unwrap().push("frag0_tail_poll".to_string());
                                tail_gate.notified().await;
                                Ok(1usize)
                            }))
                            .boxed();
                        Ok(s)
                    } else {
                        Ok(futures::stream::iter(vec![Ok(frag * 10)]).boxed())
                    }
                }
            },
            state.clone(),
        );

        // Emit Fragment 0 W_0 item; only Fragment 0 should be spawned.
        assert_eq!(stream.next().await.unwrap().unwrap(), 0);
        assert_eq!(*events.lock().unwrap(), vec!["spawn:0"]);

        // Poll into Pending while waiting on probe release.
        let waker = futures::task::noop_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(matches!(
            Pin::new(&mut stream).poll_next(&mut cx),
            Poll::Pending
        ));
        assert_eq!(*events.lock().unwrap(), vec!["spawn:0"]);

        // Release probe with 0 matches (max_readahead = 16).
        guard.record_batch(8192, 0);
        guard.mark_stream_exhausted();
        drop(guard);

        // First poll after probe release must wake Fragment 0's tail BEFORE
        // spawning speculative fragments, and cap total in-flight fragments
        // to half of max_readahead (8 = frag 0 + frags 1..7).
        assert!(matches!(
            Pin::new(&mut stream).poll_next(&mut cx),
            Poll::Pending
        ));
        let snapshot = events.lock().unwrap().clone();
        assert_eq!(snapshot[0], "spawn:0");
        assert_eq!(
            snapshot[1], "frag0_tail_poll",
            "Fragment 0 tail must be polled before speculative fragments spawn"
        );
        assert_eq!(
            snapshot.len(),
            1 + 1 + 7,
            "while Fragment 0 drains, only half-window (frags 1..7) should spawn: {snapshot:?}"
        );
        assert_eq!(snapshot[2], "spawn:1");
        assert_eq!(snapshot[8], "spawn:7");

        // Complete Fragment 0's tail and advance to Fragment 1 -> must expand
        // to full max_readahead (16 total: frag 1 current + frags 2..16).
        tail_gate.notify_one();
        assert_eq!(stream.next().await.unwrap().unwrap(), 1);
        assert_eq!(stream.next().await.unwrap().unwrap(), 10);
        let after_frag0 = events.lock().unwrap().clone();
        let spawned_after_frag0: Vec<_> = after_frag0
            .iter()
            .filter(|e| e.starts_with("spawn:"))
            .collect();
        assert_eq!(
            spawned_after_frag0.len(),
            17,
            "after Fragment 0 completes, full max_readahead=16 window (frag 1 + frags 2..16 = 17 total spawned) must open: {spawned_after_frag0:?}"
        );

        let rest: Vec<usize> = stream
            .collect::<Vec<Result<usize>>>()
            .await
            .into_iter()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(rest.len(), 18);
    }
}
