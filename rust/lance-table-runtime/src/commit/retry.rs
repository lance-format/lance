// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use futures::{FutureExt, TryFutureExt, future::Either};
use lance_core::memory::{OperationScope, StageReporter};
use lance_core::utils::backoff::SlotBackoff;
use lance_core::{Error, Result};
use tokio::time::Instant;

/// Reload a write operation's snapshot before retrying a conflict.
pub trait RetrySnapshot: Clone {
    /// Advance the snapshot to the latest version on its branch.
    fn checkout_latest(&mut self) -> impl Future<Output = Result<()>> + Send;
}

impl RetrySnapshot for crate::Table {
    async fn checkout_latest(&mut self) -> Result<()> {
        self.checkout_latest().await
    }
}

/// Wall-clock budget for conflict retry backoff when callers do not override it.
/// It starts once the commit has caught up with the versions committed since
/// its read version, so how far behind the writer started does not count. The
/// retries share it equally, so that none is left over when it ends.
pub const DEFAULT_COMMIT_RETRY_TIMEOUT: Duration = Duration::from_secs(30);

/// Env var overriding [`DEFAULT_COMMIT_RETRY_TIMEOUT`] process-wide, in
/// (possibly fractional) seconds: the operational escape hatch for callers
/// that have no explicit-timeout API of their own.
const COMMIT_RETRY_TIMEOUT_ENV: &str = "LANCE_COMMIT_RETRY_TIMEOUT_SECS";

/// The commit conflict-retry budget used when the caller does not set one:
/// `LANCE_COMMIT_RETRY_TIMEOUT_SECS` if set to a valid positive number of seconds,
/// otherwise [`DEFAULT_COMMIT_RETRY_TIMEOUT`]. Read once per process.
pub fn default_commit_retry_timeout() -> Duration {
    static TIMEOUT: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *TIMEOUT.get_or_init(|| {
        parse_commit_retry_timeout(std::env::var(COMMIT_RETRY_TIMEOUT_ENV).ok().as_deref())
    })
}

/// Parse `LANCE_COMMIT_RETRY_TIMEOUT_SECS`'s value; `None` means unset. Invalid,
/// non-positive or out-of-range values warn and fall back to [`DEFAULT_COMMIT_RETRY_TIMEOUT`].
fn parse_commit_retry_timeout(raw: Option<&str>) -> Duration {
    let Some(raw) = raw else {
        return DEFAULT_COMMIT_RETRY_TIMEOUT;
    };
    if let Ok(secs) = raw.trim().parse::<f64>()
        && secs > 0.0
        && let Ok(timeout) = Duration::try_from_secs_f64(secs)
    {
        return timeout;
    }
    log::warn!(
        "ignoring invalid {COMMIT_RETRY_TIMEOUT_ENV}={raw:?}; using the {}s default",
        DEFAULT_COMMIT_RETRY_TIMEOUT.as_secs()
    );
    DEFAULT_COMMIT_RETRY_TIMEOUT
}

pub(crate) fn timeout_error(retry_timeout: Duration, attempts: u32) -> Error {
    Error::too_much_write_contention(format!(
        "Attempted {} times, but failed on retry_timeout of {:.3} seconds.",
        attempts,
        retry_timeout.as_secs_f32()
    ))
}

/// Derive slot width in milliseconds, leaving room for competing writes to finish.
pub(crate) fn slot_backoff_unit(first_attempt: Duration) -> u32 {
    // A sub-millisecond attempt must still leave distinct slots to choose from.
    u32::try_from((first_attempt.as_millis() * 11 / 10).max(1)).unwrap_or(u32::MAX)
}

pub(crate) fn maybe_timeout<T>(
    attempt: u32,
    start: Instant,
    retry_timeout: Duration,
    future: impl Future<Output = T>,
) -> impl Future<Output = Result<T>> {
    if attempt == 0 {
        // The first attempt establishes the observed latency used by SlotBackoff.
        Either::Left(future.map(Ok))
    } else {
        let remaining = retry_timeout.saturating_sub(start.elapsed());
        Either::Right(
            tokio::time::timeout(remaining, future)
                .map_err(move |_| timeout_error(retry_timeout, attempt + 1)),
        )
    }
}

/// Configuration for retry behavior
#[derive(Debug, Clone)]
pub struct RetryConfig {
    pub max_retries: u32,
    pub retry_timeout: Duration,
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_retries: 10,
            retry_timeout: Duration::from_secs(30),
        }
    }
}

/// Trait for operations that can be retried on commit conflicts
pub trait RetryExecutor<S: RetrySnapshot>: Clone {
    type Data;
    type Result;

    /// Execute the operation logic without committing
    fn execute_impl(&self) -> impl Future<Output = Result<Self::Data>> + Send;

    /// Commit the operation data
    fn commit(
        &self,
        dataset: Arc<S>,
        data: Self::Data,
    ) -> impl Future<Output = Result<Self::Result>> + Send;

    /// Update the dataset reference for retry attempts
    fn update_dataset(&mut self, dataset: Arc<S>);
}

/// Execute an operation with retry logic for commit conflicts
pub async fn execute_with_retry<S: RetrySnapshot, E: RetryExecutor<S>>(
    executor: E,
    dataset: Arc<S>,
    config: RetryConfig,
) -> Result<E::Result> {
    execute_with_retry_and_stages(
        executor,
        dataset,
        config,
        &OperationScope::unobserved().stages(),
    )
    .await
}

/// Execute an operation and report each attempt's execution and commit to its caller.
#[doc(hidden)]
pub async fn execute_with_retry_and_stages<S: RetrySnapshot, E: RetryExecutor<S>>(
    executor: E,
    dataset: Arc<S>,
    config: RetryConfig,
    stages: &StageReporter,
) -> Result<E::Result> {
    let start = Instant::now();
    let mut dataset_ref = dataset;
    let mut backoff = SlotBackoff::default();

    while backoff.attempt() <= config.max_retries {
        let mut attempt_executor = executor.clone();
        attempt_executor.update_dataset(dataset_ref.clone());

        let execute_stage = stages.start("execute");
        let execute_fut = attempt_executor.execute_impl();
        let execute_fut =
            maybe_timeout(backoff.attempt(), start, config.retry_timeout, execute_fut);
        let data = execute_fut.await??;
        execute_stage.complete();

        // The deadline is checked before the commit starts, never around it.
        // Cancelling a commit after its manifest is written would report a
        // committed write as failed, and callers retrying a non-idempotent
        // operation would apply it twice. The commit is still bounded by its
        // own retry limits.
        if backoff.attempt() > 0 && start.elapsed() > config.retry_timeout {
            return Err(timeout_error(config.retry_timeout, backoff.attempt() + 1));
        }

        let commit_stage = stages.start("commit");
        match attempt_executor.commit(dataset_ref.clone(), data).await {
            Ok(result) => {
                commit_stage.complete();
                return Ok(result);
            }
            Err(Error::RetryableCommitConflict { .. }) => {
                // Check whether we have exhausted our retries *before* we sleep.
                if backoff.attempt() >= config.max_retries {
                    break;
                }
                if start.elapsed() > config.retry_timeout {
                    return Err(timeout_error(config.retry_timeout, backoff.attempt() + 1));
                }
                if backoff.attempt() == 0 {
                    // We add 10% buffer here, to allow concurrent writes to complete.
                    // We pass the first attempt's time to the backoff so it's used
                    // as the unit for backoff time slots.
                    // See SlotBackoff implementation for more details on how this works.
                    backoff = backoff.with_unit(slot_backoff_unit(start.elapsed()));
                }

                let sleep_fut = tokio::time::sleep(backoff.next_backoff_within(
                    config.retry_timeout.saturating_sub(start.elapsed()),
                    config.max_retries - backoff.attempt(),
                ));
                let sleep_fut =
                    maybe_timeout(backoff.attempt(), start, config.retry_timeout, sleep_fut);
                sleep_fut.await?;

                let mut ds = dataset_ref.as_ref().clone();
                maybe_timeout(
                    backoff.attempt(),
                    start,
                    config.retry_timeout,
                    ds.checkout_latest(),
                )
                .await??;
                dataset_ref = Arc::new(ds);
                continue;
            }
            Err(e) => return Err(e),
        }
    }

    Err(Error::too_much_write_contention(format!(
        "Attempted {} retries.",
        config.max_retries
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[rstest::rstest]
    #[case::unset(None, DEFAULT_COMMIT_RETRY_TIMEOUT)]
    #[case::whole_seconds(Some("600"), Duration::from_secs(600))]
    #[case::fractional_and_padded(Some(" 2.5 "), Duration::from_secs_f64(2.5))]
    #[case::empty(Some(""), DEFAULT_COMMIT_RETRY_TIMEOUT)]
    #[case::not_a_number(Some("abc"), DEFAULT_COMMIT_RETRY_TIMEOUT)]
    #[case::zero(Some("0"), DEFAULT_COMMIT_RETRY_TIMEOUT)]
    #[case::negative(Some("-5"), DEFAULT_COMMIT_RETRY_TIMEOUT)]
    #[case::infinite(Some("inf"), DEFAULT_COMMIT_RETRY_TIMEOUT)]
    #[case::nan(Some("NaN"), DEFAULT_COMMIT_RETRY_TIMEOUT)]
    #[case::nanosecond(Some("0.000000001"), Duration::from_nanos(1))]
    #[case::largest_whole_seconds(Some("18446744073709549568"), Duration::from_secs(u64::MAX - 2047))]
    #[case::out_of_range(Some("18446744073709551616"), DEFAULT_COMMIT_RETRY_TIMEOUT)]
    fn test_parse_commit_retry_timeout(#[case] raw: Option<&str>, #[case] expected: Duration) {
        assert_eq!(parse_commit_retry_timeout(raw), expected);
    }

    #[derive(Clone)]
    struct Snapshot(u64);

    impl RetrySnapshot for Snapshot {
        async fn checkout_latest(&mut self) -> Result<()> {
            self.0 = 2;
            Ok(())
        }
    }

    #[derive(Clone)]
    struct WriteAt {
        snapshot: Arc<Snapshot>,
    }

    impl RetryExecutor<Snapshot> for WriteAt {
        type Data = u64;
        type Result = (u64, u64, u64);

        async fn execute_impl(&self) -> Result<u64> {
            Ok(self.snapshot.0)
        }

        async fn commit(&self, dataset: Arc<Snapshot>, prepared_at: u64) -> Result<Self::Result> {
            if dataset.0 == 1 {
                return Err(Error::retryable_commit_conflict_source(
                    2,
                    "another writer committed".into(),
                ));
            }
            Ok((prepared_at, self.snapshot.0, dataset.0))
        }

        fn update_dataset(&mut self, dataset: Arc<Snapshot>) {
            self.snapshot = dataset;
        }
    }

    #[rstest::rstest]
    #[case::current(2)]
    #[case::after_refresh(1)]
    #[tokio::test]
    async fn commit_uses_the_executor_that_prepared_the_attempt(#[case] read_version: u64) {
        let original = Arc::new(Snapshot(read_version));
        let write = WriteAt {
            snapshot: original.clone(),
        };
        let config = RetryConfig {
            max_retries: 1,
            ..Default::default()
        };
        let versions = execute_with_retry(write, original.clone(), config)
            .await
            .unwrap();
        assert_eq!(versions, (2, 2, 2));
        assert_eq!(original.0, read_version);
    }

    #[rstest::rstest]
    #[case::zero(Duration::ZERO, 1)]
    #[case::sub_millisecond(Duration::from_micros(999), 1)]
    #[case::one_millisecond(Duration::from_millis(1), 1)]
    #[case::contention_buffer(Duration::from_millis(10), 11)]
    #[case::saturated(Duration::MAX, u32::MAX)]
    fn test_slot_backoff_unit(#[case] elapsed: Duration, #[case] expected: u32) {
        assert_eq!(slot_backoff_unit(elapsed), expected);
    }

    #[derive(Clone)]
    struct Refresh {
        stalled: bool,
        calls: Arc<AtomicUsize>,
    }

    impl RetrySnapshot for Refresh {
        async fn checkout_latest(&mut self) -> Result<()> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.stalled {
                return std::future::pending().await;
            }
            Err(Error::io("failed to read the latest snapshot"))
        }
    }

    #[derive(Clone, Default)]
    struct ConflictingWrite {
        executions: Arc<AtomicUsize>,
        latency: Duration,
    }

    impl<S: RetrySnapshot + Send + Sync> RetryExecutor<S> for ConflictingWrite {
        type Data = ();
        type Result = ();

        async fn execute_impl(&self) -> Result<()> {
            self.executions.fetch_add(1, Ordering::SeqCst);
            tokio::time::sleep(self.latency).await;
            Ok(())
        }

        async fn commit(&self, _: Arc<S>, _: ()) -> Result<()> {
            Err(Error::retryable_commit_conflict_source(
                2,
                "another writer committed".into(),
            ))
        }

        fn update_dataset(&mut self, _: Arc<S>) {}
    }

    #[rstest::rstest]
    #[case::stalled(true)]
    #[case::storage_error(false)]
    #[tokio::test(start_paused = true)]
    async fn retry_deadline_bounds_snapshot_refresh(#[case] stalled: bool) {
        let snapshot = Arc::new(Refresh {
            stalled,
            calls: Arc::default(),
        });
        let write = ConflictingWrite::default();
        let budget = Duration::from_secs(5);
        let config = RetryConfig {
            max_retries: 2,
            retry_timeout: budget,
        };
        let operation = execute_with_retry(write.clone(), snapshot.clone(), config);
        let err = tokio::time::timeout(budget + Duration::from_secs(1), operation)
            .await
            .expect("snapshot refresh outlived the operation's retry budget")
            .unwrap_err();
        if stalled {
            assert!(matches!(err, Error::TooMuchWriteContention { .. }), "{err}");
        } else {
            assert!(matches!(err, Error::IO { .. }), "{err}");
            assert!(
                err.to_string()
                    .contains("failed to read the latest snapshot")
            );
        }
        assert_eq!(snapshot.calls.load(Ordering::SeqCst), 1);
        assert_eq!(write.executions.load(Ordering::SeqCst), 1);
    }

    /// Waits that double until the deadline would leave most retries unused.
    #[tokio::test(start_paused = true)]
    async fn every_retry_gets_a_share_of_the_time() {
        let write = ConflictingWrite {
            latency: Duration::from_millis(500),
            ..Default::default()
        };
        let config = RetryConfig::default();
        let err = execute_with_retry(write.clone(), Arc::new(Snapshot(1)), config.clone())
            .await
            .unwrap_err();
        assert!(err.to_string().contains("Attempted 10 retries"), "{err}");
        assert_eq!(
            write.executions.load(Ordering::SeqCst),
            config.max_retries as usize + 1
        );
    }
}
