// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::transaction::Transaction;
use crate::Dataset;
use crate::Result;
use crate::dataset::fragment::FileFragment;
use crate::dataset::rowids::load_row_id_sequence;
use crate::dataset::scanner::{
    BATCH_SIZE_FALLBACK, DatasetRecordBatchStream, Scanner, get_default_batch_size,
};
use arrow_array::{ArrayRef, RecordBatch, UInt64Array};
use arrow_schema::Schema as ArrowSchema;
use arrow_schema::SortOptions;
use chrono::{DateTime, TimeDelta, Utc};
use datafusion::common::{Column as LogicalColumn, NullEquality};
use datafusion::error::DataFusionError;
use datafusion::logical_expr::{Expr, JoinType};
use datafusion::physical_expr::{LexOrdering, PhysicalSortExpr};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::SendableRecordBatchStream;
use datafusion::physical_plan::joins::SortMergeJoinExec;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion_functions::core::expr_ext::FieldAccessor;
use datafusion_physical_expr::expressions::Column;
use futures::Stream;
use futures::stream::{self, StreamExt, TryStreamExt};
use lance_core::Error;
use lance_core::ROW_ADDR;
use lance_core::ROW_CREATED_AT_VERSION;
use lance_core::ROW_ID;
use lance_core::ROW_ID_FIELD;
use lance_core::ROW_LAST_UPDATED_AT_VERSION;
use lance_core::WILDCARD;
use lance_core::utils::deletion::DeletionVector;
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_datafusion::exec::{LanceExecutionOptions, OneShotExec, execute_plan};
use lance_datafusion::projection::{OutputColumn, ProjectionPlan};
use lance_table::format::Fragment;
use lance_table::rowids::RowIdSequence;
use lance_table::rowids::segment::U64Segment;
use lance_table::rowids::version::{RowDatasetVersionMeta, read_dataset_versions};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use tracing::warn;

mod changed_columns;
mod counts;
mod restored_rows;
pub use counts::DeltaChangeCounts;

/// Rows per batch of [`DatasetDelta::get_deleted_row_ids`], taken from the
/// scanner so it matches the sibling readers.
fn deleted_row_id_batch_rows() -> usize {
    batch_rows(get_default_batch_size())
}

/// The largest batch this reader will emit whatever the configuration says:
/// the batch is the unit of buffering, so an unbounded setting would defeat
/// the chunking.
const DELETED_ROW_ID_BATCH_CAP: usize = 64 * 1024;

/// A configured size of zero would mean no bound at all, so it is refused in
/// favour of the default; an oversized one is clamped to the cap.
fn batch_rows(configured: Option<usize>) -> usize {
    configured
        .filter(|rows| *rows > 0)
        .unwrap_or(BATCH_SIZE_FALLBACK)
        .min(DELETED_ROW_ID_BATCH_CAP)
}

/// Builder for creating a [`DatasetDelta`] to explore changes between dataset versions.
///
/// # Example
///
/// ```
/// # use lance::{Dataset, Result};
/// # use lance::dataset::delta::DatasetDeltaBuilder;
/// # async fn example(dataset: &Dataset) -> Result<()> {
/// // Compare against a specific version
/// let delta = DatasetDeltaBuilder::new(dataset.clone())
///     .compared_against_version(5)
///     .build()?;
///
/// // Or specify explicit version range
/// let delta = DatasetDeltaBuilder::new(dataset.clone())
///     .with_begin_version(3)
///     .with_end_version(7)
///     .build()?;
///
/// // Or specify explicit time range
/// let delta = DatasetDeltaBuilder::new(dataset.clone())
///     .with_begin_date(chrono::Utc::now())
///     .with_end_date(chrono::Utc::now())
///     .build()?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct DatasetDeltaBuilder {
    dataset: Dataset,
    compared_against_version: Option<u64>,
    begin_version: Option<u64>,
    end_version: Option<u64>,
    begin_timestamp: Option<DateTime<Utc>>,
    end_timestamp: Option<DateTime<Utc>>,
    /// Caller bounds from a microsecond-precision binding, before that binding
    /// expands the bucket. Chronology uses these. The scan uses
    /// [`Self::begin_timestamp`] and [`Self::end_timestamp`].
    caller_begin_timestamp: Option<DateTime<Utc>>,
    caller_end_timestamp: Option<DateTime<Utc>>,
    expected_begin_version: Option<u64>,
    expected_end_version: Option<u64>,
}

impl DatasetDeltaBuilder {
    /// Create a new builder for the given dataset.
    pub fn new(dataset: Dataset) -> Self {
        Self {
            dataset,
            compared_against_version: None,
            begin_version: None,
            end_version: None,
            begin_timestamp: None,
            end_timestamp: None,
            caller_begin_timestamp: None,
            caller_end_timestamp: None,
            expected_begin_version: None,
            expected_end_version: None,
        }
    }

    /// Compare the current dataset version against the specified version.
    ///
    /// The delta automatically orders the versions so that `begin_version` <= `end_version`.
    /// Cannot be used together with explicit `with_begin_version` and `with_end_version`.
    pub fn compared_against_version(mut self, version: u64) -> Self {
        self.compared_against_version = Some(version);
        self
    }

    /// Set the beginning version for the delta (exclusive).
    ///
    /// Must be used together with `with_end_version`.
    /// Cannot be used together with `compared_against_version`.
    pub fn with_begin_version(mut self, version: u64) -> Self {
        self.begin_version = Some(version);
        self
    }

    /// Set the ending version for the delta (inclusive).
    ///
    /// Must be used together with `with_begin_version`.
    /// Cannot be used together with `compared_against_version`.
    pub fn with_end_version(mut self, version: u64) -> Self {
        self.end_version = Some(version);
        self
    }

    /// Set the beginning timestamp for the delta (exclusive).
    ///
    /// The boundary is the latest version whose commit time is strictly before
    /// `timestamp`. Comparison uses the full [`DateTime<Utc>`], including
    /// sub-microsecond digits stored on the manifest.
    ///
    /// Omit `with_end_date` to read through the latest version. Use
    /// [`Self::with_expected_begin_version`] to check a saved boundary.
    /// Cannot be used together with `compared_against_version` or explicit version range.
    pub fn with_begin_date(mut self, timestamp: DateTime<Utc>) -> Self {
        self.begin_timestamp = Some(timestamp);
        self
    }

    /// Set the ending timestamp for the delta (inclusive).
    ///
    /// The boundary is the latest version whose commit time is at or before
    /// `timestamp`, compared at full [`DateTime<Utc>`] precision.
    ///
    /// Must be used together with `with_begin_date`.
    /// Cannot be used together with `compared_against_version` or explicit version range.
    pub fn with_end_date(mut self, timestamp: DateTime<Utc>) -> Self {
        self.end_timestamp = Some(timestamp);
        self
    }

    /// Require the date window's excluded baseline to resolve to `version`.
    ///
    /// A date-only query searches retained history. After expiry the same date
    /// may select an older baseline and replay changes. Use the version saved
    /// with the date to detect this on each read. Zero denotes the empty
    /// baseline. This checks version numbers, not table identity.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # async fn resume(ds: &Dataset, start: chrono::DateTime<chrono::Utc>, version: u64) -> Result<()> {
    /// let delta = ds.delta().with_begin_date(start)
    ///     .with_expected_begin_version(version).build()?;
    /// let changes = delta.get_inserted_rows().await?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_expected_begin_version(mut self, version: u64) -> Self {
        self.expected_begin_version = Some(version);
        self
    }

    /// Require the inclusive [end date](Self::with_end_date) to resolve to
    /// `version` on each read. Zero denotes an end before the first commit.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # fn window(ds: &Dataset, start: chrono::DateTime<chrono::Utc>, end: chrono::DateTime<chrono::Utc>) -> Result<()> {
    /// let delta = ds.delta().with_begin_date(start).with_end_date(end)
    ///     .with_expected_end_version(5).build()?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_expected_end_version(mut self, version: u64) -> Self {
        self.expected_end_version = Some(version);
        self
    }

    /// Record the caller's begin date, before a binding expands it.
    ///
    /// Python datetimes are microseconds. The binding stores the expanded
    /// cutoff with [`Self::with_begin_date`] and the original instant here, so
    /// [`DatasetDelta`] can reject a reversed window on the caller's values.
    /// Equal dates stay ordered: expanding them first would make the exclusive
    /// begin one nanosecond past the inclusive end.
    #[doc(hidden)]
    pub fn with_caller_begin_date(mut self, timestamp: DateTime<Utc>) -> Self {
        self.caller_begin_timestamp = Some(timestamp);
        self
    }

    /// Record the caller's end date, before a binding expands it.
    ///
    /// Pair with [`Self::with_caller_begin_date`].
    #[doc(hidden)]
    pub fn with_caller_end_date(mut self, timestamp: DateTime<Utc>) -> Self {
        self.caller_end_timestamp = Some(timestamp);
        self
    }

    /// Build the [`DatasetDelta`].
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - Both `compared_against_version` and explicit version range are specified
    /// - No comparison, version range or date window is specified
    /// - An expected version is given without its corresponding date
    /// - Only one of `with_begin_version` or `with_end_version` is specified
    /// - The dataset is an uncommitted staged dataset
    pub fn build(self) -> Result<DatasetDelta> {
        self.dataset.ensure_published()?;
        if self.expected_begin_version.is_some() && self.begin_timestamp.is_none() {
            return Err(Error::invalid_input(
                "expected_begin_version requires begin_date",
            ));
        }
        if self.expected_end_version.is_some() && self.end_timestamp.is_none() {
            return Err(Error::invalid_input(
                "expected_end_version requires end_date",
            ));
        }
        // Validate incompatible combinations
        if self.compared_against_version.is_some()
            && (self.begin_version.is_some()
                || self.end_version.is_some()
                || self.begin_timestamp.is_some()
                || self.end_timestamp.is_some())
        {
            return Err(Error::invalid_input(
                "Cannot combine compared_against_version with explicit begin/end versions or dates",
            ));
        }

        // Resolve parameters and construct DatasetDelta. For date ranges, defer mapping to versions.
        let (begin_version, end_version, begin_ts, end_ts) = match (
            self.compared_against_version,
            self.begin_version,
            self.end_version,
            self.begin_timestamp,
            self.end_timestamp,
        ) {
            (Some(compared), None, None, None, None) => {
                let current_version = self.dataset.version().version;
                if current_version > compared {
                    (compared, current_version, None, None)
                } else {
                    (current_version, compared, None, None)
                }
            }
            (None, Some(begin), Some(end), None, None) => (begin, end, None, None),
            (None, None, None, Some(begin_ts), Some(end_ts)) => {
                (0, 0, Some(begin_ts), Some(end_ts))
            }
            (None, Some(_), None, None, None) | (None, None, Some(_), None, None) => {
                return Err(Error::invalid_input(
                    "Must specify both with_begin_version and with_end_version",
                ));
            }
            (None, None, None, Some(begin_ts), None) => (0, 0, Some(begin_ts), None),
            (None, None, None, None, Some(_)) => {
                return Err(Error::invalid_input(
                    "Must specify with_begin_date when with_end_date is provided",
                ));
            }
            (None, None, None, None, None) => {
                return Err(Error::invalid_input(
                    "Must specify either compared_against_version or both with_begin_version and with_end_version",
                ));
            }
            _ => {
                return Err(Error::invalid_input(
                    "Invalid combination of parameters for DatasetDeltaBuilder",
                ));
            }
        };

        Ok(DatasetDelta {
            begin_version,
            end_version,
            base_dataset: self.dataset,
            begin_timestamp: begin_ts,
            end_timestamp: end_ts,
            caller_begin_timestamp: self.caller_begin_timestamp,
            caller_end_timestamp: self.caller_end_timestamp,
            expected_begin_version: self.expected_begin_version,
            expected_end_version: self.expected_end_version,
        })
    }
}

/// Floor to the microsecond a Python `datetime` can store.
fn floor_to_microsecond(ts: DateTime<Utc>) -> DateTime<Utc> {
    let remainder_ns = i64::from(ts.timestamp_subsec_nanos() % 1_000);
    ts - TimeDelta::nanoseconds(remainder_ns)
}

/// Exclusive-begin bound for a microsecond-precision caller.
///
/// [`DatasetDelta`] compares full nanosecond timestamps and does not call this.
/// Python `datetime` only has microseconds, and `versions()` / `get_version()`
/// floor the manifest time to that. One microsecond past the floored value is
/// strictly after every commit in the bucket, so the resolver's strictly-before
/// comparison selects the later of those commits and the exclusive start drops
/// the whole bucket.
#[doc(hidden)]
pub fn exclusive_begin_for_microsecond(timestamp: DateTime<Utc>) -> DateTime<Utc> {
    floor_to_microsecond(timestamp)
        .checked_add_signed(TimeDelta::microseconds(1))
        .expect("microsecond bucket stays inside DateTime<Utc>")
}

/// Inclusive-end bound for a microsecond-precision caller.
///
/// [`DatasetDelta`] compares full nanosecond timestamps and does not call this.
/// One nanosecond before the next microsecond includes every commit in this
/// one and excludes a commit that lands on the following microsecond.
#[doc(hidden)]
pub fn inclusive_end_for_microsecond(timestamp: DateTime<Utc>) -> DateTime<Utc> {
    exclusive_begin_for_microsecond(timestamp)
        .checked_sub_signed(TimeDelta::nanoseconds(1))
        .expect("one nanosecond before the next microsecond stays in range")
}

/// APIs for exploring changes between two versions of a dataset.
///
/// Accessors reject reversed version or date ranges.
///
/// Incremental consumers should pin an explicit end version and checkpoint it
/// after applying all changes. Row-version columns describe the original writes;
/// after a restore, they can precede the beginning of the range and must not be
/// used as delta checkpoints or to filter the returned rows. Revived row IDs
/// count as inserted rows.
pub struct DatasetDelta {
    /// The base version number for comparison.
    pub(crate) begin_version: u64,
    /// The end version number for comparison
    pub(crate) end_version: u64,
    /// The Lance dataset to compute delta
    pub(crate) base_dataset: Dataset,
    pub(crate) begin_timestamp: Option<DateTime<Utc>>,
    pub(crate) end_timestamp: Option<DateTime<Utc>>,
    caller_begin_timestamp: Option<DateTime<Utc>>,
    caller_end_timestamp: Option<DateTime<Utc>>,
    expected_begin_version: Option<u64>,
    expected_end_version: Option<u64>,
}

/// Options for one row scan on a [`DatasetDelta`].
///
/// By default the scan returns all user columns and the three system columns.
///
/// ```
/// # use lance::dataset::delta::DeltaScanOptions;
/// let options = DeltaScanOptions::default().with_columns(["id", "embedding"]);
/// ```
#[derive(Clone, Debug, Default)]
pub struct DeltaScanOptions {
    columns: Option<Vec<String>>,
}

impl DeltaScanOptions {
    /// Select user columns from the snapshot this reader reads, in the requested order.
    /// Exact top-level names take precedence over interpreted field paths.
    /// An empty selection returns only `_rowid`, `_row_created_at_version`,
    /// and `_row_last_updated_at_version`.
    ///
    /// ```
    /// # use lance::dataset::delta::DeltaScanOptions;
    /// let options = DeltaScanOptions::default().with_columns(["id"]);
    /// ```
    pub fn with_columns(mut self, columns: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.columns = Some(columns.into_iter().map(Into::into).collect());
        self
    }
}

#[derive(Clone, Copy, Debug)]
enum RowChange {
    Inserted,
    Updated,
    Upserted,
}

impl DatasetDelta {
    /// Resolve the effective version range for this delta.
    ///
    /// If a date window is set (`begin_timestamp` and `end_timestamp` provided), this lazily
    /// maps timestamps to version ids by scanning dataset versions. Both comparisons use the
    /// full timestamp, including sub-microsecond digits. Commit times and a direct
    /// [`DateTime<Utc>`] bound are not floored here. A binding may record the
    /// caller's original dates; those are compared for chronology before this
    /// scan, and the stored cutoffs are not checked again:
    /// - Begin is exclusive: pick the greatest version with `timestamp < begin_timestamp`.
    /// - End is inclusive:  pick the greatest version with `timestamp <= end_timestamp`.
    ///
    /// If no date window is set, returns the explicit `begin_version`/`end_version` stored on
    /// the struct.
    async fn resolve_range(&self) -> Result<(u64, u64)> {
        // A microsecond binding expands equal caller dates to
        // (t + 1000ns, t + 999ns). Compare the original pair first so that
        // window is empty, and so a reversed pair names the caller's dates.
        if let (Some(begin_ts), Some(end_ts)) =
            (self.caller_begin_timestamp, self.caller_end_timestamp)
            && begin_ts > end_ts
        {
            return Err(Error::invalid_input(format!(
                "begin date {begin_ts} is newer than end date {end_ts}"
            )));
        }
        let dates = (self.begin_timestamp, self.end_timestamp);
        let (begin_version, end_version) = if let (Some(begin_ts), Some(end_ts)) = dates {
            // Direct `DateTime<Utc>` callers have no pre-expansion pair.
            // Skip this once caller bounds were accepted: their expanded
            // cutoffs can be one nanosecond out of order.
            if self.caller_begin_timestamp.is_none()
                && self.caller_end_timestamp.is_none()
                && begin_ts > end_ts
            {
                return Err(Error::invalid_input(format!(
                    "begin date {begin_ts} is newer than end date {end_ts}"
                )));
            }
            // Load all dataset versions and fold them to a version interval matching the date window.
            let versions = self.base_dataset.versions().await?;
            let mut begin_version: u64 = 0;
            let mut end_version: u64 = 0;
            for v in &versions {
                // Exclusive begin: track the largest version strictly before begin_ts
                if v.timestamp < begin_ts && v.version > begin_version {
                    begin_version = v.version;
                }
                // Inclusive end: track the largest version at or before end_ts
                if v.timestamp <= end_ts && v.version > end_version {
                    end_version = v.version;
                }
            }
            (begin_version, end_version)
        } else if let (Some(begin_ts), None) = dates {
            // Open-ended range: use latest version as end
            let versions = self.base_dataset.versions().await?;
            let mut begin_version: u64 = 0;
            for v in &versions {
                if v.timestamp < begin_ts && v.version > begin_version {
                    begin_version = v.version;
                }
            }
            let end_version = self.base_dataset.latest_version_id().await?;
            (begin_version, end_version)
        } else {
            // No date window: use the pre-resolved version interval
            (self.begin_version, self.end_version)
        };
        if begin_version > end_version {
            return Err(Error::invalid_input(format!(
                "begin version {begin_version} is newer than end version {end_version}"
            )));
        }
        for (boundary, expected, resolved) in [
            ("begin", self.expected_begin_version, begin_version),
            ("end", self.expected_end_version, end_version),
        ] {
            if let Some(expected) = expected
                && expected != resolved
            {
                return Err(Error::invalid_input(format!(
                    "{boundary} date resolved to version {resolved}, expected {expected}"
                )));
            }
        }
        Ok((begin_version, end_version))
    }

    /// Listing the transactions between two versions.
    pub async fn list_transactions(&self) -> Result<Vec<Transaction>> {
        let (begin_version, end_version) = self.resolve_range().await?;
        if begin_version == end_version {
            return Ok(Vec::new());
        }
        stream::iter((begin_version + 1)..=end_version)
            .map(|version| {
                let base_dataset = self.base_dataset.clone();
                async move {
                    let current_ds = match base_dataset.checkout_version(version).await {
                        Ok(ds) => ds,
                        Err(err) => {
                            if matches!(err, Error::DatasetNotFound { .. }) {
                                return Err(Error::VersionNotFound {
                                    message: format!(
                                        "Can not find version {}, please check if it has been cleanup.",
                                        version
                                    ),
                                });
                            } else {
                                return Err(err);
                            }
                        }
                    };
                    current_ds.read_transaction().await
                }
            })
            .buffered(get_num_compute_intensive_cpus())
            .try_filter_map(|result| async move { Ok(result) })
            .try_collect()
            .await
    }

    /// The stable row ids live at the begin version and absent at the end
    /// version, as a stream of batches carrying a single [`ROW_ID`] column.
    /// Rows in a fragment the range removed outright count as deleted.
    ///
    /// Requires stable row ids at both endpoints and an ordered range;
    /// version 0 is the empty snapshot. Runs in bounded memory: subtracting
    /// the still-live ids is a sort-merge anti join that spills past the
    /// session memory pool.
    ///
    /// # Example
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use futures::TryStreamExt;
    /// # async fn example(dataset: &Dataset, previous_version: u64) -> Result<()> {
    /// let delta = dataset
    ///     .delta()
    ///     .compared_against_version(previous_version)
    ///     .build()?;
    /// let mut deleted = delta.get_deleted_row_ids().await?;
    /// while let Some(batch) = deleted.try_next().await? {
    ///     // Each batch holds a `_rowid` column of deleted ids.
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub async fn get_deleted_row_ids(&self) -> Result<DatasetRecordBatchStream> {
        let (begin_version, end_version) = self.resolve_range().await?;
        // Version 0 is the empty snapshot: nothing is live at it, so nothing
        // is deleted relative to it.
        if begin_version == 0 {
            return Ok(DatasetRecordBatchStream::new(Box::pin(
                RecordBatchStreamAdapter::new(deleted_id_schema(), stream::empty()),
            )));
        }
        let begin = Arc::new(self.base_dataset.checkout_version(begin_version).await?);
        let end = Arc::new(self.base_dataset.checkout_version(end_version).await?);
        check_deleted_endpoints(&begin, &end)?;
        let (ids, _) = deleted_id_stream(begin, end)?;
        Ok(DatasetRecordBatchStream::new(ids))
    }

    /// Get the rows deleted between the two versions, read as of the begin
    /// version.
    ///
    /// The begin-version image of a deleted row is no longer present at the
    /// end snapshot, so a CDC sink that keys on business columns cannot
    /// recover it from the other delta readers. This reader returns those
    /// columns from the begin snapshot, together with `_rowid`,
    /// `_row_created_at_version` and `_row_last_updated_at_version` from that
    /// same snapshot. It always reports the same row ids as
    /// [`Self::get_deleted_row_ids`].
    ///
    /// Requires stable row ids at both endpoints and an ordered range, and the
    /// begin snapshot must still be retained while the stream is read.
    /// Runs in bounded memory: the id stream is a spilling sort-merge anti
    /// join, and the row-stream take reads a bounded number of id batches at
    /// a time.
    ///
    /// # Example
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use futures::TryStreamExt;
    /// # async fn example(dataset: &Dataset, previous_version: u64) -> Result<()> {
    /// let delta = dataset
    ///     .delta()
    ///     .compared_against_version(previous_version)
    ///     .build()?;
    /// let mut deleted = delta.get_deleted_rows().await?;
    /// while let Some(batch) = deleted.try_next().await? {
    ///     // Business columns here are the begin-version values.
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub async fn get_deleted_rows(&self) -> Result<DatasetRecordBatchStream> {
        self.get_deleted_rows_with_options(&DeltaScanOptions::default())
            .await
    }

    /// Like [`Self::get_deleted_rows`], with [`DeltaScanOptions`] applied to
    /// the begin snapshot.
    ///
    /// The selected user columns come first in the requested order, followed
    /// by the three system columns. `None` reads all user columns; an empty
    /// selection reads only the system columns. An unknown or duplicate column
    /// is rejected when the reader is created.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # async fn example(dataset: &Dataset, previous_version: u64) -> Result<()> {
    /// let delta = dataset.delta().compared_against_version(previous_version).build()?;
    /// let options = lance::dataset::delta::DeltaScanOptions::default().with_columns(["id"]);
    /// let rows = delta.get_deleted_rows_with_options(&options).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn get_deleted_rows_with_options(
        &self,
        options: &DeltaScanOptions,
    ) -> Result<DatasetRecordBatchStream> {
        let (begin_version, end_version) = self.resolve_range().await?;
        // Version 0 is the empty snapshot, so its columns resolve against the
        // end snapshot and nothing is deleted relative to it.
        let end = Arc::new(self.base_dataset.checkout_version(end_version).await?);
        let (dataset, ids, scope): (Arc<Dataset>, SendableRecordBatchStream, Vec<Fragment>) =
            if begin_version == 0 {
                let empty = Box::pin(RecordBatchStreamAdapter::new(
                    deleted_id_schema(),
                    stream::empty(),
                ));
                (end.clone(), empty, Vec::new())
            } else {
                let begin = Arc::new(self.base_dataset.checkout_version(begin_version).await?);
                check_deleted_endpoints(&begin, &end)?;
                let (ids, scope) = deleted_id_stream(begin.clone(), end.clone())?;
                (begin, ids, scope)
            };
        let projection = delta_projection(&dataset, options, dataset.manifest.version)?;
        take_snapshot_rows(dataset, ids, projection, Some(scope))
    }

    /// Get inserted rows between the two versions.
    ///
    /// Requires stable row ids at both nonzero endpoints; version 0 is the empty snapshot.
    ///
    /// Without a restore, this returns rows where `_row_created_at_version` is greater
    /// than `begin_version` and less than or equal to `end_version`. Across a restore,
    /// this returns end-snapshot rows whose stable row ids are not live at the beginning,
    /// including rows revived with their original creation versions.
    /// Rows and their values are read as of the resolved end version.
    /// Inline row-version metadata prunes fragments when version filters apply.
    ///
    /// The result always includes:
    /// - `_row_created_at_version`: Version when the row was created
    /// - `_row_last_updated_at_version`: Version when the row was last updated
    /// - `_rowid`: Row ID
    /// - All other columns from the dataset
    ///
    /// # Returns
    ///
    /// A stream of record batches containing the inserted rows.
    ///
    /// # Example
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use futures::TryStreamExt;
    /// # async fn example(dataset: &Dataset, previous_version: u64) -> Result<()> {
    /// let delta = dataset.delta()
    ///     .compared_against_version(previous_version)
    ///     .build()?;
    /// let mut inserted = delta.get_inserted_rows().await?;
    /// while let Some(batch) = inserted.try_next().await? {
    ///     // Process batch...
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub async fn get_inserted_rows(&self) -> Result<DatasetRecordBatchStream> {
        self.get_inserted_rows_with_options(&DeltaScanOptions::default())
            .await
    }

    /// Like [`Self::get_inserted_rows`], with [`DeltaScanOptions`] applied only to this read.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # async fn example(dataset: &Dataset, previous_version: u64) -> Result<()> {
    /// let delta = dataset.delta().compared_against_version(previous_version).build()?;
    /// let options = lance::dataset::delta::DeltaScanOptions::default().with_columns(["id"]);
    /// let rows = delta.get_inserted_rows_with_options(&options).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn get_inserted_rows_with_options(
        &self,
        options: &DeltaScanOptions,
    ) -> Result<DatasetRecordBatchStream> {
        self.scan_rows(RowChange::Inserted, options).await
    }

    /// Get updated rows between the two versions.
    ///
    /// Requires stable row ids at both nonzero endpoints; version 0 is the empty snapshot.
    ///
    /// This returns rows where `_row_last_updated_at_version` is greater than `begin_version`
    /// and less than or equal to `end_version`, but `_row_created_at_version` is less than
    /// or equal to `begin_version` (to exclude newly inserted rows).
    /// Across a restore, this instead compares the endpoints: a row must be live at
    /// both and have different `_row_last_updated_at_version` values, even when the
    /// end value is older. Rows revived by the restore count as inserted.
    /// Rows and their values are read as of the resolved end version.
    /// Inline row-version metadata prunes fragments when version filters apply.
    ///
    /// The result always includes:
    /// - `_row_created_at_version`: Version when the row was created
    /// - `_row_last_updated_at_version`: Version when the row was last updated
    /// - `_rowid`: Row ID
    /// - All other columns from the dataset
    ///
    /// # Returns
    ///
    /// A stream of record batches containing the updated rows.
    ///
    /// # Example
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use futures::TryStreamExt;
    /// # async fn example(dataset: &Dataset, previous_version: u64) -> Result<()> {
    /// let delta = dataset.delta()
    ///     .compared_against_version(previous_version)
    ///     .build()?;
    /// let mut updated = delta.get_updated_rows().await?;
    /// while let Some(batch) = updated.try_next().await? {
    ///     // Process batch...
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub async fn get_updated_rows(&self) -> Result<DatasetRecordBatchStream> {
        self.get_updated_rows_with_options(&DeltaScanOptions::default())
            .await
    }

    /// Like [`Self::get_updated_rows`], with [`DeltaScanOptions`] applied only to this read.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # async fn example(dataset: &Dataset, previous_version: u64) -> Result<()> {
    /// let delta = dataset.delta().compared_against_version(previous_version).build()?;
    /// let options = lance::dataset::delta::DeltaScanOptions::default().with_columns(["id"]);
    /// let rows = delta.get_updated_rows_with_options(&options).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn get_updated_rows_with_options(
        &self,
        options: &DeltaScanOptions,
    ) -> Result<DatasetRecordBatchStream> {
        self.scan_rows(RowChange::Updated, options).await
    }

    /// Get upserted rows between the two versions.
    ///
    /// Requires stable row ids at both nonzero endpoints; version 0 is the empty snapshot.
    ///
    /// This returns rows meet following conditions:
    /// Condition 1:
    ///     `_row_last_updated_at_version` is greater than `begin_version`
    ///     and less than or equal to `end_version`, but `_row_created_at_version` is less than
    ///     or equal to `begin_version` (to exclude newly inserted rows).
    /// Condition 2:
    ///     This returns rows where `_row_created_at_version` is greater than `begin_version`
    ///     and less than or equal to `end_version`.
    /// Across a restore, this returns the union of [`Self::get_inserted_rows`] and
    /// [`Self::get_updated_rows`] using the endpoint snapshots.
    /// Rows and their values are read as of the resolved end version.
    /// Inline row-version metadata prunes fragments when version filters apply.
    ///
    /// The result always includes:
    /// - `_row_created_at_version`: Version when the row was created
    /// - `_row_last_updated_at_version`: Version when the row was last updated
    /// - `_rowid`: Row ID
    /// - All other columns from the dataset
    ///
    /// # Returns
    ///
    /// A stream of record batches containing the updated and inserted rows.
    ///
    /// # Example
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use futures::TryStreamExt;
    /// # async fn example(dataset: &Dataset, previous_version: u64) -> Result<()> {
    /// let delta = dataset.delta()
    ///     .compared_against_version(previous_version)
    ///     .build()?;
    /// let mut updated = delta.get_upserted_rows().await?;
    /// while let Some(batch) = updated.try_next().await? {
    ///     // Process batch...
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub async fn get_upserted_rows(&self) -> Result<DatasetRecordBatchStream> {
        self.get_upserted_rows_with_options(&DeltaScanOptions::default())
            .await
    }

    /// Like [`Self::get_upserted_rows`], with [`DeltaScanOptions`] applied only to this read.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # async fn example(dataset: &Dataset, previous_version: u64) -> Result<()> {
    /// let delta = dataset.delta().compared_against_version(previous_version).build()?;
    /// let options = lance::dataset::delta::DeltaScanOptions::default().with_columns(["id"]);
    /// let rows = delta.get_upserted_rows_with_options(&options).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn get_upserted_rows_with_options(
        &self,
        options: &DeltaScanOptions,
    ) -> Result<DatasetRecordBatchStream> {
        self.scan_rows(RowChange::Upserted, options).await
    }

    async fn scan_rows(
        &self,
        change: RowChange,
        options: &DeltaScanOptions,
    ) -> Result<DatasetRecordBatchStream> {
        let (begin_version, end_version) = self.resolve_range().await?;
        self.scan_rows_in_range(change, options, begin_version, end_version)
            .await
    }

    async fn scan_rows_in_range(
        &self,
        change: RowChange,
        options: &DeltaScanOptions,
        begin_version: u64,
        end_version: u64,
    ) -> Result<DatasetRecordBatchStream> {
        self.scan_rows_with_comparison(change, options, begin_version, end_version)
            .await
            .map(|(rows, _)| rows)
    }

    // Return the comparison endpoint as well so counts can classify revived rows
    // without resolving the range or inspecting transaction history again.
    async fn scan_rows_with_comparison(
        &self,
        change: RowChange,
        options: &DeltaScanOptions,
        begin_version: u64,
        end_version: u64,
    ) -> Result<(DatasetRecordBatchStream, Option<Arc<Dataset>>)> {
        // Version 0 is the empty snapshot and has no manifest to check out.
        let dataset = if end_version == 0 || end_version == self.base_dataset.version().version {
            self.base_dataset.clone()
        } else {
            self.base_dataset.checkout_version(end_version).await?
        };
        let begin = if begin_version != 0 && begin_version != end_version {
            let begin = if begin_version == self.base_dataset.version().version {
                self.base_dataset.clone()
            } else {
                self.base_dataset.checkout_version(begin_version).await?
            };
            if !begin.manifest.uses_stable_row_ids() {
                return Err(Error::invalid_input(format!(
                    "row changes require stable row ids, version {begin_version} does not use them"
                )));
            }
            Some(Arc::new(begin))
        } else {
            None
        };
        if end_version != 0 && !dataset.manifest.uses_stable_row_ids() {
            return Err(Error::invalid_input(format!(
                "row changes require stable row ids, version {end_version} does not use them"
            )));
        }
        let comparison_begin = if let Some(begin) = begin
            && restored_rows::requires_snapshot_comparison(&begin, end_version).await?
        {
            Some(begin)
        } else {
            None
        };
        let inserted_filter = || {
            format!(
                "{ROW_CREATED_AT_VERSION} > {begin_version} AND {ROW_CREATED_AT_VERSION} <= {end_version}"
            )
        };
        let updated_filter = || {
            format!(
                "{ROW_CREATED_AT_VERSION} <= {begin_version} AND {ROW_LAST_UPDATED_AT_VERSION} > {begin_version} AND {ROW_LAST_UPDATED_AT_VERSION} <= {end_version}"
            )
        };
        let filter = match change {
            RowChange::Inserted => inserted_filter(),
            RowChange::Updated => updated_filter(),
            RowChange::Upserted => format!("({}) OR ({})", inserted_filter(), updated_filter()),
        };

        let fragments = pruned_fragments(&dataset.manifest.fragments, |fragment| {
            if let Some(begin) = &comparison_begin {
                // Identical fragments have the same live ids and row versions.
                return begin
                    .manifest
                    .fragments
                    .binary_search_by_key(&fragment.id, |fragment| fragment.id)
                    .ok()
                    .is_none_or(|index| begin.manifest.fragments[index] != *fragment)
                    // Rows created after the beginning cannot be updates, even across restores.
                    && (!matches!(change, RowChange::Updated)
                        || version_meta_may_match(
                            fragment.id,
                            ROW_CREATED_AT_VERSION,
                            fragment.created_at_version_meta.as_ref(),
                            |version| version <= begin_version,
                        ));
            }
            let in_range = |version| version > begin_version && version <= end_version;
            let may_have_inserts = || {
                version_meta_may_match(
                    fragment.id,
                    ROW_CREATED_AT_VERSION,
                    fragment.created_at_version_meta.as_ref(),
                    in_range,
                )
            };
            let may_have_updates = || {
                version_meta_may_match(
                    fragment.id,
                    ROW_LAST_UPDATED_AT_VERSION,
                    fragment.last_updated_at_version_meta.as_ref(),
                    in_range,
                ) && version_meta_may_match(
                    fragment.id,
                    ROW_CREATED_AT_VERSION,
                    fragment.created_at_version_meta.as_ref(),
                    |version| version <= begin_version,
                )
            };
            match change {
                RowChange::Inserted => may_have_inserts(),
                RowChange::Updated => may_have_updates(),
                RowChange::Upserted => may_have_inserts() || may_have_updates(),
            }
        });

        let dataset = Arc::new(dataset);
        let mut scanner = Scanner::new(dataset.clone());
        if let Some(fragments) = fragments {
            scanner.with_fragments(fragments);
        }
        let projection = delta_projection(&dataset, options, end_version)?;

        let rows = if let Some(begin) = &comparison_begin {
            scanner.project(&[
                ROW_ID,
                ROW_CREATED_AT_VERSION,
                ROW_LAST_UPDATED_AT_VERSION,
                ROW_ADDR,
            ])?;
            restored_rows::compare_snapshot_rows(
                begin.clone(),
                dataset,
                scanner.try_into_stream().await?,
                projection,
                change,
            )?
        } else {
            // Fragment pruning is conservative; the row filter determines the exact result.
            scanner.set_projection_plan(projection);
            scanner.filter(&filter)?;
            scanner.try_into_stream().await?
        };
        Ok((rows, comparison_begin))
    }
}

fn pruned_fragments(
    fragments: &[Fragment],
    may_match: impl Fn(&Fragment) -> bool,
) -> Option<Vec<Fragment>> {
    // Reuse the manifest's shared list unless pruning excludes a fragment.
    let mut remaining = fragments.iter();
    let first_excluded = remaining.position(|fragment| !may_match(fragment))?;
    let mut surviving = Vec::with_capacity(first_excluded);
    surviving.extend(fragments[..first_excluded].iter().cloned());
    surviving.extend(remaining.filter(|fragment| may_match(fragment)).cloned());
    Some(surviving)
}

fn version_meta_may_match(
    fragment_id: u64,
    column: &str,
    meta: Option<&RowDatasetVersionMeta>,
    predicate: impl Fn(u64) -> bool,
) -> bool {
    // Missing or column-spilled metadata cannot safely rule out a match.
    let Some(RowDatasetVersionMeta::Inline(data)) = meta else {
        return true;
    };
    let sequence = match read_dataset_versions(data) {
        Ok(sequence) => sequence,
        Err(error) => {
            warn!(
                fragment_id,
                column,
                metadata_bytes = data.len(),
                error = %error,
                "Cannot decode row-version metadata; skipping pruning for this column"
            );
            return true;
        }
    };
    sequence.runs.is_empty() || sequence.runs.iter().any(|run| predicate(run.version))
}

/// A fragment's deletion vector at this version, empty where it has none.
async fn deletion_offsets(
    dataset: Arc<Dataset>,
    fragment: &Fragment,
) -> Result<Arc<DeletionVector>> {
    let fragment = FileFragment::new(dataset, fragment.clone());
    Ok(fragment.get_deletion_vector().await?.unwrap_or_default())
}

/// The fragment-level shape of a version range, from metadata alone: a
/// shared fragment whose deletion file is unchanged has neither lost nor
/// regained a row, so nothing else costs any I/O. Each entry carries the
/// fragment metadata it names, so readers never look ids up in a manifest.
struct FragmentDelta {
    /// Fragments only the end version holds: every live row is newly live.
    added: Vec<Fragment>,
    /// Shared fragments whose deletion vector changed, as (begin, end)
    /// metadata: only rows a shrink revived are newly live.
    changed: Vec<(Fragment, Fragment)>,
    /// Begin fragments that can have lost rows, with their end-version
    /// metadata where they survive: vanished, or a changed deletion vector.
    candidates: Vec<(Fragment, Option<Fragment>)>,
}

fn fragment_delta<'a>(
    begin: impl Iterator<Item = &'a Fragment>,
    end: impl Iterator<Item = &'a Fragment>,
) -> FragmentDelta {
    let begin_meta: HashMap<u64, &Fragment> = begin.map(|f| (f.id, f)).collect();
    let mut added = Vec::new();
    let mut changed = Vec::new();
    let mut end_meta = HashMap::new();
    for fragment in end {
        end_meta.insert(fragment.id, fragment);
        match begin_meta.get(&fragment.id) {
            None => added.push(fragment.clone()),
            Some(before) if before.deletion_file != fragment.deletion_file => {
                changed.push(((*before).clone(), fragment.clone()));
            }
            Some(_) => {}
        }
    }
    let candidates = begin_meta
        .into_values()
        .filter_map(|before| match end_meta.get(&before.id) {
            None => Some((before.clone(), None)),
            Some(after) if after.deletion_file != before.deletion_file => {
                Some((before.clone(), Some((*after).clone())))
            }
            Some(_) => None,
        })
        .collect();
    FragmentDelta {
        added,
        changed,
        candidates,
    }
}

/// The ids one begin-version fragment lost by the end version, a batch at a
/// time. The offsets are iterated straight off the deletion vectors, so a
/// fragment's deletions are never held whole.
async fn deleted_batches_in_fragment(
    begin: Arc<Dataset>,
    end: Arc<Dataset>,
    before: Fragment,
    after: Option<Fragment>,
    schema: Arc<ArrowSchema>,
) -> Result<impl Stream<Item = Result<RecordBatch>> + Send> {
    let before_dv = deletion_offsets(begin.clone(), &before).await?;
    let emit = if let Some(after) = after {
        // The rows it lost are the offsets its deletion vector gained.
        let after_dv = deletion_offsets(end, &after).await?;
        let before_dv = before_dv.clone();
        let gained: Box<dyn Iterator<Item = u32> + Send> = Box::new(
            DeletionVector::clone(&after_dv)
                .into_sorted_iter()
                .filter(move |offset| !before_dv.contains(*offset)),
        );
        Emit::At(gained.peekable())
    } else {
        // Gone: every row it still held at the begin version left with it.
        Emit::Skipping(before_dv)
    };

    let sequence = load_row_id_sequence(&begin, &before).await?;
    Ok(id_batches(SequenceCursor::new(sequence, emit), schema))
}

/// Batches of the ids newly live at the end version: every live row of a
/// fragment the range created, and the rows a shrunk deletion vector
/// revived in a shared one. A growth-only change revives nothing and feeds
/// nothing.
fn live_id_batches(
    begin: Arc<Dataset>,
    end: Arc<Dataset>,
    added: Vec<Fragment>,
    changed: Vec<(Fragment, Fragment)>,
    schema: Arc<ArrowSchema>,
) -> SendableRecordBatchStream {
    // Paired with the begin-version metadata for a shared fragment; a
    // fragment the range created has none.
    let fragments: Vec<(Fragment, Option<Fragment>)> = added
        .into_iter()
        .map(|f| (f, None))
        .chain(
            changed
                .into_iter()
                .map(|(before, after)| (after, Some(before))),
        )
        .collect();
    let batches = stream::iter(fragments)
        .map(move |(fragment, before)| {
            let (begin, end, schema) = (begin.clone(), end.clone(), schema.clone());
            async move {
                let end_dv = deletion_offsets(end.clone(), &fragment).await?;
                let sequence = load_row_id_sequence(&end, &fragment).await?;
                let emit = match before {
                    None => Emit::Skipping(end_dv),
                    Some(before) => {
                        let begin_dv = deletion_offsets(begin.clone(), &before).await?;
                        // Lazy: a mass restore revives offsets without ever
                        // holding them whole.
                        let revived: Box<dyn Iterator<Item = u32> + Send> = Box::new(
                            DeletionVector::clone(&begin_dv)
                                .into_sorted_iter()
                                .filter(move |offset| !end_dv.contains(*offset)),
                        );
                        Emit::At(revived.peekable())
                    }
                };
                Ok::<_, Error>(id_batches(SequenceCursor::new(sequence, emit), schema))
            }
        })
        .buffered(get_num_compute_intensive_cpus())
        .try_flatten()
        .map_err(DataFusionError::from);
    let schema = Arc::new(ArrowSchema::new(vec![ROW_ID_FIELD.clone()]));
    Box::pin(RecordBatchStreamAdapter::new(schema, batches))
}

/// One forward traversal of a row id sequence, resumable across batches.
/// The cursor keeps only positions and reads storage through the shared
/// sequence each round, so nothing is cloned, and resuming re-walks no
/// prefix.
struct SequenceCursor {
    sequence: Arc<RowIdSequence>,
    segment: usize,
    /// Length of the current segment, computed once on entry: encoded
    /// cardinality is not constant-time.
    segment_len: Option<usize>,
    /// Rows of the current segment already consumed.
    consumed: usize,
    /// Global offset of the next unconsumed row.
    offset: u32,
    /// Value resume point for the sorted range-backed encodings; the
    /// array-backed ones resume by element through `consumed`.
    next_value: u64,
    emit: Emit,
}

/// Which of the traversed ids to emit.
enum Emit {
    /// Every offset the deletion vector does not hold.
    Skipping(Arc<DeletionVector>),
    /// Exactly these offsets, ascending.
    At(std::iter::Peekable<Box<dyn Iterator<Item = u32> + Send>>),
}

/// A segment's ids from a resume point, without cloning storage or
/// re-walking what came before.
fn segment_ids<'a>(
    segment: &'a U64Segment,
    consumed: usize,
    next_value: u64,
) -> Box<dyn Iterator<Item = u64> + 'a> {
    match segment {
        U64Segment::Range(range) => Box::new(next_value.max(range.start)..range.end),
        U64Segment::RangeWithHoles { range, holes } => {
            let start = next_value.max(range.start);
            Box::new((start..range.end).filter(move |&v| holes.binary_search(v).is_err()))
        }
        U64Segment::RangeWithBitmap { range, bitmap } => {
            let (base, start) = (range.start, next_value.max(range.start));
            Box::new((start..range.end).filter(move |&v| bitmap.get((v - base) as usize)))
        }
        U64Segment::Ranges { range, runs } => {
            let (base, start) = (range.start, next_value.max(range.start));
            // Walk the present ranges, clipping the one the resume point falls in.
            Box::new(
                runs.present_ranges()
                    .filter_map(move |present| {
                        let first = (base + present.start as u64).max(start);
                        let end = base + present.end as u64;
                        (first < end).then_some(first..end)
                    })
                    .flatten(),
            )
        }
        U64Segment::SortedArray(array) | U64Segment::Array(array) => {
            Box::new((consumed..array.len()).filter_map(move |i| array.get(i)))
        }
    }
}

impl SequenceCursor {
    fn new(sequence: Arc<RowIdSequence>, emit: Emit) -> Self {
        Self {
            sequence,
            segment: 0,
            segment_len: None,
            consumed: 0,
            offset: 0,
            next_value: 0,
            emit,
        }
    }

    /// Append up to `cap` emitted ids to `out`, stopping early when the
    /// traversal is exhausted.
    fn fill(&mut self, out: &mut Vec<u64>, cap: usize) {
        while out.len() < cap {
            let Some(segment) = self.sequence.segments().get(self.segment) else {
                return;
            };
            let segment_len = *self.segment_len.get_or_insert_with(|| segment.len());
            let remaining = segment_len - self.consumed;
            if remaining == 0 {
                self.segment += 1;
                self.segment_len = None;
                self.consumed = 0;
                self.next_value = 0;
                continue;
            }
            // Hop the rest of a segment with no wanted offset in it without
            // touching its encoding.
            if let Emit::At(wanted) = &mut self.emit {
                let Some(target) = wanted.peek().copied() else {
                    return;
                };
                if (target - self.offset) as usize >= remaining {
                    self.offset += remaining as u32;
                    self.segment += 1;
                    self.segment_len = None;
                    self.consumed = 0;
                    self.next_value = 0;
                    continue;
                }
            }
            let mut ids = segment_ids(segment, self.consumed, self.next_value);
            match &mut self.emit {
                Emit::Skipping(dv) => {
                    let take = remaining.min(cap - out.len());
                    for _ in 0..take {
                        let Some(id) = ids.next() else {
                            debug_assert!(false, "sequence shorter than segment lengths");
                            return;
                        };
                        if !dv.contains(self.offset) {
                            out.push(id);
                        }
                        self.offset += 1;
                        self.consumed += 1;
                        self.next_value = id.saturating_add(1);
                    }
                }
                Emit::At(wanted) => {
                    while out.len() < cap {
                        let Some(target) = wanted.peek().copied() else {
                            return;
                        };
                        let skip = (target - self.offset) as usize;
                        if skip >= segment_len - self.consumed {
                            break;
                        }
                        let Some(id) = ids.nth(skip) else {
                            debug_assert!(false, "sequence shorter than segment lengths");
                            return;
                        };
                        out.push(id);
                        wanted.next();
                        self.consumed += skip + 1;
                        self.offset = target + 1;
                        self.next_value = id.saturating_add(1);
                    }
                }
            }
        }
    }
}

/// The cursor's ids, batched.
fn id_batches(
    cursor: SequenceCursor,
    schema: Arc<ArrowSchema>,
) -> impl Stream<Item = Result<RecordBatch>> + Send {
    let rows = deleted_row_id_batch_rows();
    stream::try_unfold(cursor, move |mut cursor| {
        let schema = schema.clone();
        async move {
            let mut ids: Vec<u64> = Vec::with_capacity(rows);
            cursor.fill(&mut ids, rows);
            if ids.is_empty() {
                return Ok(None);
            }
            let batch =
                RecordBatch::try_new(schema, vec![Arc::new(UInt64Array::from(ids)) as ArrayRef])?;
            Ok(Some((batch, cursor)))
        }
    })
}

/// Candidates minus the live ids, streamed. Sort-merge rather than hash:
/// the sorts spill past the memory pool where a hash build cannot, so a
/// delta of any size runs in bounded memory.
fn anti_join(
    candidates: SendableRecordBatchStream,
    live: SendableRecordBatchStream,
    options: LanceExecutionOptions,
) -> Result<SendableRecordBatchStream> {
    let sorted = |stream: SendableRecordBatchStream| -> Result<Arc<dyn ExecutionPlan>> {
        let key = Column::new_with_schema(ROW_ID, stream.schema().as_ref())?;
        let ordering = LexOrdering::new(vec![PhysicalSortExpr::new(
            Arc::new(key),
            SortOptions::default(),
        )])
        .expect("one sort key");
        Ok(Arc::new(SortExec::new(
            ordering,
            Arc::new(OneShotExec::new(stream)),
        )))
    };
    let candidate_key = Column::new_with_schema(ROW_ID, candidates.schema().as_ref())?;
    let live_key = Column::new_with_schema(ROW_ID, live.schema().as_ref())?;
    let joined = Arc::new(SortMergeJoinExec::try_new(
        sorted(candidates)?,
        sorted(live)?,
        vec![(Arc::new(candidate_key), Arc::new(live_key))],
        None,
        JoinType::LeftAnti,
        vec![SortOptions::default()],
        NullEquality::NullEqualsNothing,
    )?);
    execute_plan(joined, options)
}

fn deleted_id_schema() -> Arc<ArrowSchema> {
    Arc::new(ArrowSchema::new(vec![ROW_ID_FIELD.clone()]))
}

/// Both endpoints: a restore can leave later versions without them.
fn check_deleted_endpoints(begin: &Arc<Dataset>, end: &Arc<Dataset>) -> Result<()> {
    for endpoint in [begin, end] {
        if !endpoint.manifest.uses_stable_row_ids() {
            return Err(Error::invalid_input(format!(
                "deleted row ids require stable row ids, version {} does not use them",
                endpoint.manifest.version
            )));
        }
    }
    Ok(())
}

/// Stable row ids live at the begin version and absent at the end version, as
/// a bounded stream of batches carrying a single [`ROW_ID`] column. Shared by
/// the id reader and the begin-version image reader so both report the same
/// rows. The begin fragments that can hold them come back with the stream: a
/// take keyed on these logical ids only needs their row-id sequences.
fn deleted_id_stream(
    begin: Arc<Dataset>,
    end: Arc<Dataset>,
) -> Result<(SendableRecordBatchStream, Vec<Fragment>)> {
    let schema = deleted_id_schema();
    let begin_frags = begin.get_fragments();
    let end_frags = end.get_fragments();
    let delta = fragment_delta(
        begin_frags.iter().map(|f| f.metadata()),
        end_frags.iter().map(|f| f.metadata()),
    );
    let candidate_fragments = delta
        .candidates
        .iter()
        .map(|(before, _)| before.clone())
        .collect();
    let candidate_end = end.clone();
    let candidate_begin = begin.clone();
    let batches = stream::iter(delta.candidates)
        .map(move |(before, after)| {
            deleted_batches_in_fragment(
                candidate_begin.clone(),
                candidate_end.clone(),
                before,
                after,
                schema.clone(),
            )
        })
        .buffered(get_num_compute_intensive_cpus())
        .try_flatten()
        .map_err(DataFusionError::from)
        .try_filter(|batch| std::future::ready(batch.num_rows() > 0));
    let candidates: SendableRecordBatchStream =
        Box::pin(RecordBatchStreamAdapter::new(deleted_id_schema(), batches));
    if delta.added.is_empty() && delta.changed.is_empty() {
        return Ok((candidates, candidate_fragments));
    }

    // A candidate is only deleted if it is live nowhere at end: a moved
    // row lands in a fragment the range created, a restored one where a
    // deletion vector shrank. Subtracting those newly live ids is an
    // anti join, run the way merge_insert runs its joins: sorted with
    // spilling past the memory pool, so a delta of any size is bounded.
    let live = live_id_batches(begin, end, delta.added, delta.changed, deleted_id_schema());
    let ids = anti_join(
        candidates,
        live,
        LanceExecutionOptions {
            use_spilling: true,
            ..Default::default()
        },
    )?;
    Ok((ids, candidate_fragments))
}

/// User columns in the requested order plus the three system columns, read
/// from `dataset`'s snapshot. Shared by the end-snapshot change readers and
/// the begin-snapshot deleted reader so nested paths, literals, duplicates
/// and unknown columns behave identically.
fn delta_projection(
    dataset: &Arc<Dataset>,
    options: &DeltaScanOptions,
    version: u64,
) -> Result<ProjectionPlan> {
    if let Some(columns) = &options.columns {
        let system_columns = [ROW_ID, ROW_CREATED_AT_VERSION, ROW_LAST_UPDATED_AT_VERSION];
        let schema = dataset.schema();
        let mut names = HashSet::with_capacity(columns.len());
        let mut field_ids = Vec::with_capacity(columns.len());
        let mut output = Vec::with_capacity(columns.len() + system_columns.len());
        for column in columns {
            let fields = schema
                .fields
                .iter()
                .find(|field| field.name == *column)
                .map(|field| vec![field])
                .or_else(|| schema.resolve(column));
            let Some([root, children @ ..]) = fields.as_deref() else {
                return Err(Error::invalid_input(format!(
                    "Column '{column}' not found in dataset version {version}"
                )));
            };
            if !names.insert(column.as_str()) {
                return Err(Error::invalid_input(format!(
                    "Duplicate column name: {column}"
                )));
            }
            field_ids.push(children.last().unwrap_or(root).id);
            let expr = children.iter().fold(
                Expr::Column(LogicalColumn::from_name(&root.name)),
                |expr, field| expr.field(field.name.as_str()),
            );
            output.push(OutputColumn {
                expr,
                name: column.clone(),
            });
        }
        let projection = dataset
            .empty_projection()
            .union_schema(&schema.project_by_ids(&field_ids, true))
            .with_row_id()
            .with_row_created_at_version()
            .with_row_last_updated_at_version();
        output.extend(system_columns.map(|column| OutputColumn {
            expr: Expr::Column(LogicalColumn::from_name(column)),
            name: column.to_owned(),
        }));
        Ok(ProjectionPlan::from_physical_projection(projection, output))
    } else {
        // Stable snapshots can contain field names that cannot be parsed as paths.
        ProjectionPlan::from_expressions(
            dataset.clone(),
            &[
                (WILDCARD, WILDCARD),
                (ROW_ID, ROW_ID),
                (ROW_CREATED_AT_VERSION, ROW_CREATED_AT_VERSION),
                (ROW_LAST_UPDATED_AT_VERSION, ROW_LAST_UPDATED_AT_VERSION),
            ],
        )
    }
}

/// Read the projected columns for the row ids in `ids` from `dataset`, one
/// bounded batch at a time. The restore comparison and the begin-version
/// image reader share this row-stream take.
///
/// `fragments` scopes a logical-id take to the fragments that can hold the
/// ids. Without it the row-stream read collects a row-id sequence for every
/// fragment in the snapshot and keeps them for the stream's lifetime, so a
/// sparse delete poll pays table-wide lineage I/O and memory for one row.
fn take_snapshot_rows(
    dataset: Arc<Dataset>,
    ids: SendableRecordBatchStream,
    projection: ProjectionPlan,
    fragments: Option<Vec<Fragment>>,
) -> Result<DatasetRecordBatchStream> {
    let input = Arc::new(OneShotExec::new(ids));
    let physical_projection = projection.physical_projection.clone();
    let mut scanner = Scanner::new(dataset);
    if let Some(fragments) = fragments {
        scanner.with_fragments(fragments);
    }
    scanner.set_projection_plan(projection);
    let plan = scanner.take(input, physical_projection)?;
    let output = scanner.calculate_final_projection(plan.schema().as_ref())?;
    let plan = Arc::new(ProjectionExec::try_new(output, plan)?);
    Ok(DatasetRecordBatchStream::new(execute_plan(
        plan,
        LanceExecutionOptions::default(),
    )?))
}

#[cfg(test)]
mod tests {

    async fn collect_deleted(delta: &super::DatasetDelta) -> Vec<u64> {
        let mut ids = Vec::new();
        let mut stream = delta.get_deleted_row_ids().await.unwrap();
        while let Some(batch) = stream.try_next().await.unwrap() {
            ids.extend(
                batch[ROW_ID]
                    .as_primitive::<UInt64Type>()
                    .values()
                    .iter()
                    .copied(),
            );
        }
        ids.sort_unstable();
        ids
    }

    /// Ids and begin-version keys of the deleted-row image reader, for the
    /// same options the other change readers accept.
    async fn collect_deleted_image(
        delta: &super::DatasetDelta,
        options: &super::DeltaScanOptions,
    ) -> (Vec<u64>, Vec<i32>) {
        let mut stream = delta.get_deleted_rows_with_options(options).await.unwrap();
        let mut ids = Vec::new();
        let mut keys = Vec::new();
        while let Some(batch) = stream.try_next().await.unwrap() {
            ids.extend(
                batch[ROW_ID]
                    .as_primitive::<UInt64Type>()
                    .values()
                    .iter()
                    .copied(),
            );
            if let Some(column) = batch.column_by_name("key") {
                keys.extend(column.as_primitive::<Int32Type>().values().iter().copied());
            }
        }
        ids.sort_unstable();
        keys.sort_unstable();
        (ids, keys)
    }

    use crate::dataset::transaction::Operation;
    use crate::dataset::{Dataset, WriteParams};
    use arrow_array::cast::AsArray;
    use arrow_array::types::Int32Type;
    use arrow_array::types::UInt64Type;
    use arrow_schema::{DataType, Field};
    use chrono::Duration;
    use futures::TryStreamExt;
    use lance_arrow::SchemaExt;
    use lance_core::{ROW_CREATED_AT_VERSION, ROW_ID, ROW_LAST_UPDATED_AT_VERSION, WILDCARD};
    use lance_datagen::{BatchCount, RowCount, array};
    use lance_io::stream::RecordBatchStream;
    use lance_table::feature_flags::FLAG_STABLE_ROW_IDS;
    use lance_table::io::commit::write_manifest_file_to_path;
    use lance_table::rowids::version::{
        RowDatasetVersionMeta, RowDatasetVersionRun, RowDatasetVersionSequence,
    };
    use mock_instant::thread_local::MockClock;
    use rstest::rstest;
    use std::cell::RefCell;
    use std::collections::BTreeSet;
    use std::sync::Arc;
    use tempfile::NamedTempFile;
    use tracing::Level;

    use super::{
        DatasetDelta, DeltaScanOptions, RowChange, pruned_fragments, version_meta_may_match,
    };
    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use crate::utils::test::copy_test_data_to_tmp;

    async fn create_test_dataset(
        rows: usize,
        batches: usize,
        value: &str,
        stable_row_ids: bool,
    ) -> Dataset {
        let data = lance_datagen::gen_batch()
            .col("key", array::step::<Int32Type>())
            .col("value", array::fill_utf8(value.to_string()))
            .into_reader_rows(
                RowCount::from(rows as u64),
                BatchCount::from(batches as u32),
            );

        let write_params = WriteParams {
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        };
        Dataset::write(data, "memory://", Some(write_params))
            .await
            .unwrap()
    }

    async fn write_dataset_temp(
        dir: &lance_core::utils::tempfile::TempStrDir,
        start_key: i32,
        rows: usize,
        batches: usize,
        value: &str,
        stable_row_ids: bool,
        append: bool,
    ) -> Dataset {
        let data = lance_datagen::gen_batch()
            .col("key", array::step_custom::<Int32Type>(start_key, 1))
            .col("value", array::fill_utf8(value.to_string()))
            .into_reader_rows(
                RowCount::from(rows as u64),
                BatchCount::from(batches as u32),
            );

        let write_params = WriteParams {
            enable_stable_row_ids: stable_row_ids,
            mode: if append {
                crate::dataset::WriteMode::Append
            } else {
                crate::dataset::WriteMode::Create
            },
            ..Default::default()
        };
        Dataset::write(data, dir, Some(write_params)).await.unwrap()
    }

    async fn update_where<T: Into<Arc<Dataset>>>(ds: T, predicate: &str, value: &str) -> Dataset {
        let updated = crate::dataset::UpdateBuilder::new(ds.into())
            .update_where(predicate)
            .unwrap()
            .set("value", &format!("'{}'", value))
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        Arc::try_unwrap(updated.new_dataset).unwrap_or_else(|arc| arc.as_ref().clone())
    }

    async fn scan_project_filter(
        ds: &Dataset,
        cols: &[&str],
        filter: Option<&str>,
    ) -> arrow_array::RecordBatch {
        let mut scanner = ds.scan();
        scanner.project(cols).unwrap();
        if let Some(f) = filter {
            scanner.filter(f).unwrap();
        }
        scanner.try_into_batch().await.unwrap()
    }

    // Optional: collect a stream of RecordBatch into a single batch
    async fn collect_stream(
        stream: crate::dataset::scanner::DatasetRecordBatchStream,
    ) -> arrow_array::RecordBatch {
        let schema = stream.schema();
        let batches: Vec<_> = stream.try_collect().await.unwrap();
        arrow_select::concat::concat_batches(&schema, &batches).unwrap()
    }

    #[rstest]
    #[case::inserted(RowChange::Inserted, vec![(2, 303)])]
    #[case::updated(RowChange::Updated, vec![(0, 101)])]
    #[case::upserted(RowChange::Upserted, vec![(0, 101), (2, 303)])]
    #[tokio::test]
    async fn test_delta_default_projection_preserves_unnamed_column(
        #[case] change: RowChange,
        #[case] expected: Vec<(u64, i32)>,
        #[values(false, true)] is_wide_range: bool,
    ) {
        let dir = copy_test_data_to_tmp("v14.0.3/empty_column_name/data.lance").unwrap();
        let mut dataset = Dataset::open(&dir.path_str()).await.unwrap();
        if is_wide_range {
            for _ in 0..33 {
                dataset.delete("false").await.unwrap();
            }
        }
        let delta = dataset.delta().compared_against_version(1).build().unwrap();
        let stream = match change {
            RowChange::Inserted => delta.get_inserted_rows().await,
            RowChange::Updated => delta.get_updated_rows().await,
            RowChange::Upserted => delta.get_upserted_rows().await,
        }
        .unwrap();
        let batch = collect_stream(stream).await;
        let schema = batch.schema();
        let names: Vec<_> = schema
            .fields()
            .iter()
            .map(|field| field.name().as_str())
            .collect();
        assert_eq!(
            names,
            [
                "id",
                "",
                ROW_ID,
                ROW_CREATED_AT_VERSION,
                ROW_LAST_UPDATED_AT_VERSION
            ]
        );
        let row_ids = batch[ROW_ID].as_primitive::<UInt64Type>().values();
        let values = batch[""].as_primitive::<Int32Type>().values();
        let mut actual: Vec<_> = row_ids
            .iter()
            .copied()
            .zip(values.iter().copied())
            .collect();
        actual.sort_unstable();
        assert_eq!(actual, expected);
    }

    #[rstest]
    #[case::empty(vec![], None)]
    #[case::all_kept(vec![true, true, true], None)]
    #[case::first_excluded(vec![false, true, true], Some(vec![1, 2]))]
    #[case::middle_excluded(vec![true, false, true], Some(vec![0, 2]))]
    #[case::last_excluded(vec![true, true, false], Some(vec![0, 1]))]
    #[case::all_excluded(vec![false, false, false], Some(vec![]))]
    fn test_pruned_fragments(#[case] matches: Vec<bool>, #[case] expected: Option<Vec<u64>>) {
        let fragments: Vec<_> = (0..matches.len())
            .map(|id| super::Fragment::new(id as u64))
            .collect();
        let visited = RefCell::new(Vec::new());
        let actual = pruned_fragments(&fragments, |fragment| {
            visited.borrow_mut().push(fragment.id);
            matches[fragment.id as usize]
        });
        assert_eq!(
            actual.map(|fragments| fragments.into_iter().map(|fragment| fragment.id).collect()),
            expected
        );
        assert_eq!(
            visited.into_inner(),
            fragments
                .iter()
                .map(|fragment| fragment.id)
                .collect::<Vec<_>>()
        );
    }

    #[rstest]
    #[case::before(vec![1], 2, 4, false)]
    #[case::at_begin(vec![2], 2, 4, false)]
    #[case::at_end(vec![4], 2, 4, true)]
    #[case::after(vec![5], 2, 4, false)]
    #[case::mixed(vec![5, 1, 3], 2, 4, true)]
    #[case::gap(vec![1, 5], 2, 4, false)]
    #[case::empty_range(vec![2], 2, 2, false)]
    #[case::reversed_range(vec![2], 3, 1, false)]
    #[case::max_version(vec![u64::MAX], u64::MAX - 1, u64::MAX, true)]
    fn test_version_meta_pruning(
        #[case] versions: Vec<u64>,
        #[case] begin: u64,
        #[case] end: u64,
        #[case] expected: bool,
    ) {
        let sequence = RowDatasetVersionSequence {
            runs: versions
                .into_iter()
                .enumerate()
                .map(|(offset, version)| RowDatasetVersionRun {
                    span: super::U64Segment::Range(offset as u64..offset as u64 + 1),
                    version,
                })
                .collect(),
        };
        let meta = RowDatasetVersionMeta::from_sequence(&sequence).unwrap();
        assert_eq!(
            version_meta_may_match(42, ROW_CREATED_AT_VERSION, Some(&meta), |version| {
                version > begin && version <= end
            }),
            expected
        );
    }

    #[rstest]
    #[case::missing(None, false)]
    #[case::undecodable(Some(RowDatasetVersionMeta::Inline(Arc::from([0xff]))), true)]
    #[case::column(Some(RowDatasetVersionMeta::Column), false)]
    #[case::empty(Some(RowDatasetVersionMeta::from_sequence(&RowDatasetVersionSequence::new()).unwrap()), false)]
    fn test_version_meta_pruning_unknown(
        #[case] meta: Option<RowDatasetVersionMeta>,
        #[case] has_warning: bool,
        #[values(ROW_CREATED_AT_VERSION, ROW_LAST_UPDATED_AT_VERSION)] column: &str,
    ) {
        let log = NamedTempFile::new().unwrap();
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(Level::WARN)
            .with_ansi(false)
            .without_time()
            .with_writer(log.reopen().unwrap())
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            assert!(version_meta_may_match(42, column, meta.as_ref(), |_| false));
        });
        let output = std::fs::read_to_string(log.path()).unwrap();
        if has_warning {
            assert!(output.contains("WARN"));
            assert!(output.contains("fragment_id=42"));
            assert!(output.contains(column));
            assert!(output.contains("metadata_bytes=1"));
            assert!(output.contains("Failed to decode RowDatasetVersionSequence"));
            assert_eq!(
                output
                    .matches("Cannot decode row-version metadata; skipping pruning for this column")
                    .count(),
                1
            );
        } else {
            assert!(output.is_empty(), "Unexpected warning: {output}");
        }
    }

    #[rstest]
    #[case::inserted(
        RowChange::Inserted,
        "_row_created_at_version > 1 AND _row_created_at_version <= 3",
        vec![12, 13, 14, 15]
    )]
    #[case::updated(
        RowChange::Updated,
        "_row_created_at_version <= 1 AND _row_last_updated_at_version > 1 AND _row_last_updated_at_version <= 3",
        vec![1]
    )]
    #[case::upserted(
        RowChange::Upserted,
        "(_row_created_at_version > 1 AND _row_created_at_version <= 3) OR (_row_created_at_version <= 1 AND _row_last_updated_at_version > 1 AND _row_last_updated_at_version <= 3)",
        vec![1, 12, 13, 14, 15]
    )]
    #[tokio::test]
    async fn test_delta_prunes_version_fragments(
        #[case] change: RowChange,
        #[case] filter: &str,
        #[case] expected_keys: Vec<i32>,
    ) {
        let dir = lance_core::utils::tempfile::TempStrDir::default();
        let data = |start_key, batches: u32, value: &str| {
            lance_datagen::gen_batch()
                .col("key", array::step_custom::<Int32Type>(start_key, 1))
                .col("*", array::step_custom::<Int32Type>(100 + start_key, 1))
                .col("`*`", array::step_custom::<Int32Type>(200 + start_key, 1))
                .col("value", array::fill_utf8(value.into()))
                .into_reader_rows(RowCount::from(4), BatchCount::from(batches))
        };
        let mut dataset = Dataset::write(
            data(0, 3, "initial"),
            dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 4,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 3);

        dataset.append(data(12, 1, "inserted"), None).await.unwrap();
        let inserted_file = dataset.manifest.fragments.last().unwrap().files[0]
            .path
            .clone();
        dataset = update_where(dataset, "key = 1", "updated").await;
        let updated_file = dataset.manifest.fragments.last().unwrap().files[0]
            .path
            .clone();

        let columns = &[
            WILDCARD,
            ROW_ID,
            ROW_CREATED_AT_VERSION,
            ROW_LAST_UPDATED_AT_VERSION,
        ];
        let build_delta =
            |dataset: &Dataset| dataset.delta().compared_against_version(1).build().unwrap();
        let collect_changes = async |delta: &DatasetDelta| {
            let stream = match change {
                RowChange::Inserted => delta.get_inserted_rows().await,
                RowChange::Updated => delta.get_updated_rows().await,
                RowChange::Upserted => delta.get_upserted_rows().await,
            }
            .unwrap();
            collect_stream(stream).await
        };
        let take_read_data_files = |dataset: &Dataset| -> BTreeSet<String> {
            dataset
                .table_state
                .storage
                .io_stats_incremental()
                .requests
                .iter()
                .filter_map(|request| request.path.filename())
                .filter(|filename| filename.ends_with(".lance"))
                .map(str::to_owned)
                .collect()
        };
        dataset.session().file_metadata_cache().clear().await;
        dataset.table_state.storage.io_stats_incremental();
        let expected = scan_project_filter(&dataset, columns, Some(filter)).await;
        let full_scan_files = take_read_data_files(&dataset);
        assert_eq!(full_scan_files.len(), dataset.get_fragments().len());
        // Tiny files can cache inline pages with their metadata, hiding file reads.
        dataset.session().file_metadata_cache().clear().await;
        let delta = build_delta(&dataset);
        let actual = collect_changes(&delta).await;
        assert_eq!(actual, expected);
        let mut keys = actual["key"].as_primitive::<Int32Type>().values().to_vec();
        keys.sort_unstable();
        assert_eq!(keys, expected_keys);

        let read_files = take_read_data_files(&dataset);
        let expected_files = match change {
            RowChange::Inserted => BTreeSet::from([inserted_file]),
            RowChange::Updated => BTreeSet::from([updated_file]),
            RowChange::Upserted => BTreeSet::from([inserted_file, updated_file]),
        };
        assert_eq!(read_files, expected_files);
        assert!(read_files.len() < full_scan_files.len());

        dataset.session().file_metadata_cache().clear().await;
        let options = DeltaScanOptions::default().with_columns(["*"]);
        let projected = match change {
            RowChange::Inserted => delta.get_inserted_rows_with_options(&options).await,
            RowChange::Updated => delta.get_updated_rows_with_options(&options).await,
            RowChange::Upserted => delta.get_upserted_rows_with_options(&options).await,
        }
        .unwrap();
        assert_eq!(
            collect_stream(projected).await,
            expected.project(&[1, 4, 5, 6]).unwrap()
        );
        assert_eq!(take_read_data_files(&dataset), expected_files);
        assert_eq!(collect_changes(&delta).await, expected);

        for column in [ROW_CREATED_AT_VERSION, ROW_LAST_UPDATED_AT_VERSION] {
            let mut unknown_dataset = dataset.clone();
            let manifest = Arc::make_mut(&mut unknown_dataset.manifest);
            for fragment in Arc::make_mut(&mut manifest.fragments) {
                if column == ROW_CREATED_AT_VERSION {
                    fragment.created_at_version_meta = None;
                } else {
                    fragment.last_updated_at_version_meta = None;
                }
            }
            let expected = scan_project_filter(&unknown_dataset, columns, Some(filter)).await;
            assert_eq!(
                collect_changes(&build_delta(&unknown_dataset)).await,
                expected,
                "Pruning changed results for {change:?} with missing {column} metadata"
            );
        }

        let metrics = compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 100,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert!(metrics.fragments_removed > 0);
        assert_eq!(dataset.get_fragments().len(), 1);
        let sequence = dataset.manifest.fragments[0]
            .created_at_version_meta
            .as_ref()
            .unwrap()
            .load_sequence()
            .unwrap();
        assert!(sequence.runs.len() > 1);
        let expected = scan_project_filter(&dataset, columns, Some(filter)).await;
        assert_eq!(collect_changes(&build_delta(&dataset)).await, expected);
    }

    #[rstest]
    #[case::empty_snapshot(0, 0)]
    #[case::same_version(1, 1)]
    #[case::unchanged_range(2, 3)]
    #[tokio::test]
    async fn test_delta_pruning_empty(#[case] begin: u64, #[case] end: u64) {
        let mut dataset = create_test_dataset(4, 1, "value", true).await;
        for _ in 0..2 {
            dataset.delete("false").await.unwrap();
        }
        dataset.table_state.storage.io_stats_incremental();
        let delta = dataset
            .delta()
            .with_begin_version(begin)
            .with_end_version(end)
            .build()
            .unwrap();
        assert_eq!(
            delta.list_transactions().await.unwrap().len() as u64,
            end - begin
        );
        assert!(collect_deleted(&delta).await.is_empty());
        for stream in [
            delta.get_inserted_rows().await.unwrap(),
            delta.get_updated_rows().await.unwrap(),
            delta.get_upserted_rows().await.unwrap(),
        ] {
            let batch = collect_stream(stream).await;
            assert_eq!(batch.num_rows(), 0);
            for column in [
                "key",
                "value",
                ROW_ID,
                ROW_CREATED_AT_VERSION,
                ROW_LAST_UPDATED_AT_VERSION,
            ] {
                assert!(batch.column_by_name(column).is_some());
            }
        }
        // Endpoint validation can read manifests, but pruning must avoid data files.
        assert!(
            dataset
                .table_state
                .storage
                .io_stats_incremental()
                .requests
                .iter()
                .all(|request| !request
                    .path
                    .filename()
                    .is_some_and(|filename| filename.ends_with(".lance")))
        );
    }

    #[rstest]
    #[case::inserted(RowChange::Inserted)]
    #[case::updated(RowChange::Updated)]
    #[case::upserted(RowChange::Upserted)]
    #[tokio::test]
    async fn test_delta_rows_missing_end_version(#[case] change: RowChange) {
        let dataset = create_test_dataset(4, 1, "value", true).await;
        let delta = dataset
            .delta()
            .with_begin_version(4)
            .with_end_version(5)
            .build()
            .unwrap();
        let error = match change {
            RowChange::Inserted => delta.get_inserted_rows().await,
            RowChange::Updated => delta.get_updated_rows().await,
            RowChange::Upserted => delta.get_upserted_rows().await,
        }
        .err()
        .unwrap();
        assert!(matches!(error, lance_core::Error::DatasetNotFound { .. }));
        assert!(error.to_string().contains("_versions/5.manifest"));
    }

    #[tokio::test]
    async fn test_delta_pruning_preserves_default_versions() {
        let mut dataset = create_test_dataset(4, 1, "value", true).await;
        let manifest = Arc::make_mut(&mut dataset.manifest);
        for fragment in Arc::make_mut(&mut manifest.fragments) {
            fragment.created_at_version_meta = None;
            fragment.last_updated_at_version_meta = None;
        }
        let delta = dataset
            .delta()
            .with_begin_version(0)
            .with_end_version(1)
            .build()
            .unwrap();
        for stream in [
            delta.get_inserted_rows().await.unwrap(),
            delta.get_upserted_rows().await.unwrap(),
        ] {
            let batch = collect_stream(stream).await;
            assert_eq!(batch.num_rows(), 4);
            for column in [ROW_CREATED_AT_VERSION, ROW_LAST_UPDATED_AT_VERSION] {
                assert_eq!(
                    batch[column].as_primitive::<UInt64Type>().values().as_ref(),
                    &[1; 4]
                );
            }
        }
        assert_eq!(
            collect_stream(delta.get_updated_rows().await.unwrap())
                .await
                .num_rows(),
            0
        );
    }

    #[tokio::test]
    async fn test_list_no_transaction() {
        let ds = create_test_dataset(2, 1, "value", false).await;
        let delta = ds.delta().compared_against_version(1).build().unwrap();
        assert!(delta.list_transactions().await.unwrap().is_empty());

        let delta = ds
            .delta()
            .with_begin_version(u64::MAX)
            .with_end_version(u64::MAX)
            .build()
            .unwrap();
        assert!(delta.list_transactions().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn test_list_single_transaction() {
        let mut ds = create_test_dataset(1_000, 10, "value", false).await;
        ds.delete("key = 5").await.unwrap();

        let delta_struct = ds
            .delta()
            .with_begin_version(1)
            .with_end_version(ds.version().version)
            .build()
            .unwrap();
        let txs = delta_struct.list_transactions().await.unwrap();
        assert_eq!(txs.len(), 1);
        assert!(matches!(txs[0].operation, Operation::Delete { .. }));
    }

    #[tokio::test]
    async fn test_list_multiple_transactions() {
        let mut ds = create_test_dataset(1_000, 10, "value", false).await;
        ds.delete("key = 5").await.unwrap();
        ds.delete("key = 6").await.unwrap();

        let delta_struct = ds
            .delta()
            .with_begin_version(1)
            .with_end_version(ds.version().version)
            .build()
            .unwrap();
        let txs = delta_struct.list_transactions().await.unwrap();
        assert_eq!(txs.len(), 2);
    }

    #[tokio::test]
    async fn test_list_contains_deleted_transaction() {
        MockClock::set_system_time(std::time::Duration::from_secs(1));

        let mut ds = create_test_dataset(1_000, 10, "value", false).await;

        MockClock::set_system_time(std::time::Duration::from_secs(2));

        ds.delete("key = 5").await.unwrap();
        ds.delete("key = 6").await.unwrap();
        ds.delete("key = 7").await.unwrap();

        MockClock::set_system_time(std::time::Duration::from_secs(3));

        let end_version = ds.version().version;
        let base_dataset = ds.clone();

        MockClock::set_system_time(std::time::Duration::from_secs(4));

        ds.cleanup_old_versions(Duration::seconds(1), Some(true), None)
            .await
            .expect("Cleanup old versions failed");

        MockClock::set_system_time(std::time::Duration::from_secs(5));

        let delta_struct = base_dataset
            .delta()
            .with_begin_version(1)
            .with_end_version(end_version)
            .build()
            .unwrap();

        let result = delta_struct.list_transactions().await;
        match result {
            Err(lance_core::Error::VersionNotFound { message }) => {
                assert!(message.contains("Can not find version"));
            }
            other => panic!("Expected VersionNotFound error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn test_row_created_at_version_basic() {
        // Create dataset with stable row IDs enabled
        let ds = create_test_dataset(100, 1, "value", true).await;

        assert_eq!(ds.version().version, 1);

        // Scan with _row_created_at_version
        let result = scan_project_filter(&ds, &["key", ROW_CREATED_AT_VERSION], None).await;

        // All rows should have _row_created_at_version = 1
        let created_at = result[ROW_CREATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();

        assert_eq!(result.num_rows(), 100);
        for version in created_at.iter() {
            assert_eq!(*version, 1);
        }
    }

    #[tokio::test]
    async fn test_row_last_updated_at_version_basic() {
        // Create dataset with stable row IDs enabled
        let ds = create_test_dataset(100, 1, "value", true).await;

        assert_eq!(ds.version().version, 1);

        // Update some rows (version 2)
        let ds = update_where(ds, "key < 30", "updated_v2").await;
        assert_eq!(ds.version().version, 2);

        // Update different rows (version 3)
        let ds = update_where(ds, "key >= 30 AND key < 50", "updated_v3").await;
        assert_eq!(ds.version().version, 3);

        // Update some rows again (version 4) - these rows were updated in v2
        let ds = update_where(ds, "key >= 10 AND key < 20", "updated_v4").await;
        assert_eq!(ds.version().version, 4);

        // Scan with _row_last_updated_at_version
        let result = scan_project_filter(&ds, &["key", ROW_LAST_UPDATED_AT_VERSION], None).await;

        let updated_at = result[ROW_LAST_UPDATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let keys = result["key"].as_primitive::<Int32Type>().values();

        assert_eq!(result.num_rows(), 100);

        for i in 0..result.num_rows() {
            let key = keys[i];
            if (10..20).contains(&key) {
                // Updated in v2, then again in v4 - should show v4
                assert_eq!(updated_at[i], 4);
            } else if key < 30 {
                // Updated only in v2 (but not in the 10-20 range)
                assert_eq!(updated_at[i], 2);
            } else if (30..50).contains(&key) {
                // Updated only in v3
                assert_eq!(updated_at[i], 3);
            } else {
                // Never updated - still at v1
                assert_eq!(updated_at[i], 1);
            }
        }
    }

    #[tokio::test]
    async fn test_row_version_metadata_after_update() {
        // Create dataset with stable row IDs enabled
        let ds = create_test_dataset(100, 1, "value", true).await;

        assert_eq!(ds.version().version, 1);

        // Update some rows (version 2)
        let ds = update_where(ds, "key < 10", "updated_v2").await;
        assert_eq!(ds.version().version, 2);

        // Update different rows (version 3)
        let ds = update_where(ds, "key >= 20 AND key < 30", "updated_v3").await;
        assert_eq!(ds.version().version, 3);

        // Update some of the same rows again (version 4)
        let ds = update_where(ds, "key >= 5 AND key < 15", "updated_v4").await;
        assert_eq!(ds.version().version, 4);

        // Scan with both version metadata columns
        let result = scan_project_filter(
            &ds,
            &["key", ROW_CREATED_AT_VERSION, ROW_LAST_UPDATED_AT_VERSION],
            None,
        )
        .await;

        let created_at = result[ROW_CREATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let updated_at = result[ROW_LAST_UPDATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let keys = result["key"].as_primitive::<Int32Type>().values();

        assert_eq!(result.num_rows(), 100);

        for i in 0..result.num_rows() {
            let key = keys[i];
            // All rows were created at version 1
            assert_eq!(created_at[i], 1);

            if (5..15).contains(&key) {
                // Updated in v4 (some also updated in v2)
                assert_eq!(updated_at[i], 4);
            } else if key < 10 {
                // Updated in v2 only (keys 0-4)
                assert_eq!(updated_at[i], 2);
            } else if (20..30).contains(&key) {
                // Updated in v3 only
                assert_eq!(updated_at[i], 3);
            } else {
                // Never updated - still at v1
                assert_eq!(updated_at[i], 1);
            }
        }
    }

    #[tokio::test]
    async fn test_row_version_metadata_after_append() {
        // Create initial dataset
        let temp_dir = lance_core::utils::tempfile::TempStrDir::default();
        let ds = write_dataset_temp(&temp_dir, 0, 50, 1, "value", true, false).await;

        assert_eq!(ds.version().version, 1);

        // Append more data
        let ds = write_dataset_temp(&temp_dir, 50, 50, 1, "appended", true, true).await;

        assert_eq!(ds.version().version, 2);

        // Scan with both version metadata columns
        let result = scan_project_filter(
            &ds,
            &["key", ROW_CREATED_AT_VERSION, ROW_LAST_UPDATED_AT_VERSION],
            None,
        )
        .await;

        let created_at = result[ROW_CREATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let updated_at = result[ROW_LAST_UPDATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let keys = result["key"].as_primitive::<Int32Type>().values();

        assert_eq!(result.num_rows(), 100);

        for i in 0..result.num_rows() {
            let key = keys[i];
            if key < 50 {
                // Original rows created at version 1
                assert_eq!(created_at[i], 1);
                assert_eq!(updated_at[i], 1);
            } else {
                // Appended rows created at version 2
                assert_eq!(created_at[i], 2);
                assert_eq!(updated_at[i], 2);
            }
        }
    }

    #[tokio::test]
    async fn test_row_version_metadata_after_delete() {
        // Create dataset with stable row IDs enabled
        let mut ds = create_test_dataset(100, 1, "value", true).await;

        assert_eq!(ds.version().version, 1);

        // Delete some rows
        ds.delete("key < 10").await.unwrap();
        assert_eq!(ds.version().version, 2);

        // Scan with both version metadata columns
        let result = scan_project_filter(
            &ds,
            &["key", ROW_CREATED_AT_VERSION, ROW_LAST_UPDATED_AT_VERSION],
            None,
        )
        .await;

        let created_at = result[ROW_CREATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let updated_at = result[ROW_LAST_UPDATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let keys = result["key"].as_primitive::<Int32Type>().values();

        // Should have 90 rows remaining (100 - 10 deleted)
        assert_eq!(result.num_rows(), 90);

        for i in 0..result.num_rows() {
            let key = keys[i];
            // All remaining rows should be key >= 10
            assert!(key >= 10);
            // All rows were created at version 1
            assert_eq!(created_at[i], 1);
            // All rows still have last_updated at version 1 (delete doesn't update rows)
            assert_eq!(updated_at[i], 1);
        }
    }

    #[tokio::test]
    async fn test_row_version_metadata_combined() {
        // Create dataset with stable row IDs enabled
        let data = lance_datagen::gen_batch()
            .col("key", array::step::<Int32Type>())
            .col("value", array::fill_utf8("value".to_string()))
            .into_reader_rows(RowCount::from(100), BatchCount::from(1));

        let write_params = WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        };
        let ds = Dataset::write(data, "memory://", Some(write_params))
            .await
            .unwrap();

        // Version 1: Initial write
        assert_eq!(ds.version().version, 1);

        // Version 2: Update some rows
        let updated = crate::dataset::UpdateBuilder::new(Arc::new(ds))
            .update_where("key >= 40 AND key < 50")
            .unwrap()
            .set("value", "'updated1'")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        let ds = updated.new_dataset;

        // Version 3: Update different rows
        let updated = crate::dataset::UpdateBuilder::new(ds)
            .update_where("key >= 50 AND key < 60")
            .unwrap()
            .set("value", "'updated2'")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        let mut ds = Arc::try_unwrap(updated.new_dataset).expect("no other Arc references");

        // Version 4: Delete some rows
        ds.delete("key < 10").await.unwrap();

        assert_eq!(ds.version().version, 4);

        // Scan with all metadata columns
        let result = ds
            .scan()
            .with_row_id()
            .project(&["key", ROW_CREATED_AT_VERSION, ROW_LAST_UPDATED_AT_VERSION])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();

        let row_ids = result[ROW_ID].as_primitive::<UInt64Type>().values();
        let created_at = result[ROW_CREATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let updated_at = result[ROW_LAST_UPDATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let keys = result["key"].as_primitive::<Int32Type>().values();

        // Should have 90 rows (100 - 10 deleted)
        assert_eq!(result.num_rows(), 90);

        for i in 0..result.num_rows() {
            let key = keys[i];
            let _row_id = row_ids[i];

            // All rows were created at version 1
            assert_eq!(created_at[i], 1);

            // Check last_updated_at_version based on key range
            if (40..50).contains(&key) {
                // Updated at version 2
                assert_eq!(updated_at[i], 2);
            } else if (50..60).contains(&key) {
                // Updated at version 3
                assert_eq!(updated_at[i], 3);
            } else {
                // Not updated, still at version 1
                assert_eq!(updated_at[i], 1);
            }
        }
    }

    #[tokio::test]
    async fn test_filter_by_row_created_at_version() {
        // Create initial dataset
        let temp_dir = lance_core::utils::tempfile::TempStrDir::default();
        let ds = write_dataset_temp(&temp_dir, 0, 50, 1, "value", true, false).await;

        assert_eq!(ds.version().version, 1);

        // Append more data (version 2)
        let ds = write_dataset_temp(&temp_dir, 50, 50, 1, "appended", true, true).await;

        assert_eq!(ds.version().version, 2);

        // Test 1: Filter for rows created at version 1
        let result = scan_project_filter(
            &ds,
            &["key", ROW_CREATED_AT_VERSION],
            Some("_row_created_at_version = 1"),
        )
        .await;

        assert_eq!(result.num_rows(), 50);
        let created_at = result[ROW_CREATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let keys = result["key"].as_primitive::<Int32Type>().values();

        for i in 0..result.num_rows() {
            assert_eq!(created_at[i], 1);
            assert!(keys[i] < 50);
        }

        // Test 2: Filter for rows created at version 2
        let result = scan_project_filter(
            &ds,
            &["key", ROW_CREATED_AT_VERSION],
            Some("_row_created_at_version = 2"),
        )
        .await;

        assert_eq!(result.num_rows(), 50);
        let created_at = result[ROW_CREATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let keys = result["key"].as_primitive::<Int32Type>().values();

        for i in 0..result.num_rows() {
            assert_eq!(created_at[i], 2);
            assert!(keys[i] >= 50);
        }

        // Test 3: Filter for rows created at version >= 2
        let result = scan_project_filter(
            &ds,
            &["key", ROW_CREATED_AT_VERSION],
            Some("_row_created_at_version >= 2"),
        )
        .await;

        assert_eq!(result.num_rows(), 50);
        for i in 0..result.num_rows() {
            let created_at_val = result[ROW_CREATED_AT_VERSION]
                .as_primitive::<UInt64Type>()
                .value(i);
            assert!(created_at_val >= 2);
        }
    }

    #[tokio::test]
    async fn test_filter_by_row_last_updated_at_version() {
        // Create dataset with stable row IDs enabled
        let data = lance_datagen::gen_batch()
            .col("key", array::step::<Int32Type>())
            .col("value", array::fill_utf8("value".to_string()))
            .into_reader_rows(RowCount::from(100), BatchCount::from(1));

        let write_params = WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        };
        let ds = Dataset::write(data, "memory://", Some(write_params))
            .await
            .unwrap();

        assert_eq!(ds.version().version, 1);

        // Update some rows (version 2)
        let updated = crate::dataset::UpdateBuilder::new(Arc::new(ds))
            .update_where("key < 30")
            .unwrap()
            .set("value", "'updated_v2'")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        let ds = updated.new_dataset;
        assert_eq!(ds.version().version, 2);

        // Update different rows (version 3)
        let updated = crate::dataset::UpdateBuilder::new(ds)
            .update_where("key >= 30 AND key < 50")
            .unwrap()
            .set("value", "'updated_v3'")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        let ds = updated.new_dataset;
        assert_eq!(ds.version().version, 3);

        // Test 1: Filter for rows last updated at version 1
        let result = ds
            .scan()
            .project(&["key", ROW_LAST_UPDATED_AT_VERSION])
            .unwrap()
            .filter("_row_last_updated_at_version = 1")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();

        // Should have 50 rows (keys 50-99 that were never updated)
        assert_eq!(result.num_rows(), 50);
        let updated_at = result[ROW_LAST_UPDATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let keys = result["key"].as_primitive::<Int32Type>().values();

        for i in 0..result.num_rows() {
            assert_eq!(updated_at[i], 1);
            assert!(keys[i] >= 50);
        }

        // Test 2: Filter for rows last updated at version 2
        let result = ds
            .scan()
            .project(&["key", ROW_LAST_UPDATED_AT_VERSION])
            .unwrap()
            .filter("_row_last_updated_at_version = 2")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();

        // Should have 30 rows (keys 0-29)
        assert_eq!(result.num_rows(), 30);
        let updated_at = result[ROW_LAST_UPDATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let keys = result["key"].as_primitive::<Int32Type>().values();

        for i in 0..result.num_rows() {
            assert_eq!(updated_at[i], 2);
            assert!(keys[i] < 30);
        }

        // Test 3: Filter for rows last updated at version 3
        let result = ds
            .scan()
            .project(&["key", ROW_LAST_UPDATED_AT_VERSION])
            .unwrap()
            .filter("_row_last_updated_at_version = 3")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();

        // Should have 20 rows (keys 30-49)
        assert_eq!(result.num_rows(), 20);
        let updated_at = result[ROW_LAST_UPDATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let keys = result["key"].as_primitive::<Int32Type>().values();

        for i in 0..result.num_rows() {
            assert_eq!(updated_at[i], 3);
            assert!(keys[i] >= 30 && keys[i] < 50);
        }

        // Test 4: Filter for rows last updated at version > 1
        let result = ds
            .scan()
            .project(&["key", ROW_LAST_UPDATED_AT_VERSION])
            .unwrap()
            .filter("_row_last_updated_at_version > 1")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();

        // Should have 50 rows (30 from v2 + 20 from v3)
        assert_eq!(result.num_rows(), 50);
        for i in 0..result.num_rows() {
            let updated_at_val = result[ROW_LAST_UPDATED_AT_VERSION]
                .as_primitive::<UInt64Type>()
                .value(i);
            assert!(updated_at_val > 1);
        }
    }

    #[tokio::test]
    async fn test_filter_by_combined_version_columns() {
        // Create initial dataset
        let temp_dir = lance_core::utils::tempfile::TempStrDir::default();
        let ds = write_dataset_temp(&temp_dir, 0, 50, 1, "value", true, false).await;

        assert_eq!(ds.version().version, 1);

        // Append more data (version 2)
        let ds = write_dataset_temp(&temp_dir, 50, 50, 1, "appended", true, true).await;

        assert_eq!(ds.version().version, 2);

        // Update some of the original rows (version 3)
        let ds = update_where(ds, "key >= 20 AND key < 30", "updated_v3").await;
        assert_eq!(ds.version().version, 3);

        // Test 1: Filter for rows created at v1 AND last updated at v1
        // (Original rows that were never updated)
        let result = scan_project_filter(
            &ds,
            &["key", ROW_CREATED_AT_VERSION, ROW_LAST_UPDATED_AT_VERSION],
            Some("_row_created_at_version = 1 AND _row_last_updated_at_version = 1"),
        )
        .await;

        // Should have 40 rows (keys 0-19 and 30-49)
        assert_eq!(result.num_rows(), 40);
        let created_at = result[ROW_CREATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let updated_at = result[ROW_LAST_UPDATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let keys = result["key"].as_primitive::<Int32Type>().values();

        for i in 0..result.num_rows() {
            assert_eq!(created_at[i], 1);
            assert_eq!(updated_at[i], 1);
            assert!(keys[i] < 50);
            assert!(keys[i] < 20 || keys[i] >= 30);
        }

        // Test 2: Filter for rows created at v1 AND last updated at v3
        // (Original rows that were updated in v3)
        let result = scan_project_filter(
            &ds,
            &["key", ROW_CREATED_AT_VERSION, ROW_LAST_UPDATED_AT_VERSION],
            Some("_row_created_at_version = 1 AND _row_last_updated_at_version = 3"),
        )
        .await;

        // Should have 10 rows (keys 20-29)
        assert_eq!(result.num_rows(), 10);
        let created_at = result[ROW_CREATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let updated_at = result[ROW_LAST_UPDATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let keys = result["key"].as_primitive::<Int32Type>().values();

        for i in 0..result.num_rows() {
            assert_eq!(created_at[i], 1);
            assert_eq!(updated_at[i], 3);
            assert!(keys[i] >= 20 && keys[i] < 30);
        }

        // Test 3: Filter for rows where created_at = last_updated_at
        // (Rows that were never updated after creation)
        let result = scan_project_filter(
            &ds,
            &["key", ROW_CREATED_AT_VERSION, ROW_LAST_UPDATED_AT_VERSION],
            Some("_row_created_at_version = _row_last_updated_at_version"),
        )
        .await;

        // Should have 90 rows (40 from v1 that weren't updated + 50 from v2)
        assert_eq!(result.num_rows(), 90);
        let created_at = result[ROW_CREATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let updated_at = result[ROW_LAST_UPDATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();

        for i in 0..result.num_rows() {
            assert_eq!(created_at[i], updated_at[i]);
        }

        // Test 4: Filter for rows where created_at != last_updated_at
        // (Rows that were updated after creation)
        let result = scan_project_filter(
            &ds,
            &["key", ROW_CREATED_AT_VERSION, ROW_LAST_UPDATED_AT_VERSION],
            Some("_row_created_at_version != _row_last_updated_at_version"),
        )
        .await;

        // Should have 10 rows (keys 20-29 that were updated)
        assert_eq!(result.num_rows(), 10);
        let created_at = result[ROW_CREATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let updated_at = result[ROW_LAST_UPDATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let keys = result["key"].as_primitive::<Int32Type>().values();

        for i in 0..result.num_rows() {
            assert_ne!(created_at[i], updated_at[i]);
            assert_eq!(created_at[i], 1);
            assert_eq!(updated_at[i], 3);
            assert!(keys[i] >= 20 && keys[i] < 30);
        }
    }

    #[tokio::test]
    async fn test_filter_version_columns_with_other_columns() {
        // Create dataset
        let ds = create_test_dataset(100, 1, "value", true).await;

        // Update some rows (version 2)
        let ds = update_where(ds, "key >= 30 AND key < 60", "updated").await;

        // Test: Combine version filter with regular column filter
        // Find rows where key < 50 AND last_updated_at_version = 2
        let result = scan_project_filter(
            &ds,
            &["key", "value", ROW_LAST_UPDATED_AT_VERSION],
            Some("key < 50 AND _row_last_updated_at_version = 2"),
        )
        .await;

        // Should have 20 rows (keys 30-49 that were updated in v2)
        assert_eq!(result.num_rows(), 20);
        let updated_at = result[ROW_LAST_UPDATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let keys = result["key"].as_primitive::<Int32Type>().values();

        for i in 0..result.num_rows() {
            assert_eq!(updated_at[i], 2);
            assert!(keys[i] >= 30 && keys[i] < 50);
        }
    }

    #[rstest]
    #[case::inserted(RowChange::Inserted, vec![(4, "inserted", 2, 2, 4)])]
    #[case::updated(RowChange::Updated, vec![(0, "updated", 1, 3, 0)])]
    #[case::upserted(RowChange::Upserted, vec![(0, "updated", 1, 3, 0), (4, "inserted", 2, 2, 4)])]
    #[tokio::test]
    async fn test_delta_rows_at_end_version(
        #[case] change: RowChange,
        #[case] expected: Vec<(i32, &str, u64, u64, u64)>,
        #[values(1, 3, 5)] handle_version: u64,
    ) {
        let dir = lance_core::utils::tempfile::TempStrDir::default();
        MockClock::set_system_time(std::time::Duration::from_secs(10));
        let dataset = write_dataset_temp(&dir, 0, 2, 2, "initial", true, false).await;
        assert_eq!(dataset.version().version, 1);
        MockClock::set_system_time(std::time::Duration::from_secs(20));
        let dataset = write_dataset_temp(&dir, 4, 1, 1, "inserted", true, true).await;
        assert_eq!(dataset.get_fragments().len(), 2);
        MockClock::set_system_time(std::time::Duration::from_secs(30));
        let dataset = update_where(dataset, "key = 0", "updated").await;
        MockClock::set_system_time(std::time::Duration::from_secs(40));
        let mut dataset = update_where(dataset, "key = 0", "later").await;
        MockClock::set_system_time(std::time::Duration::from_secs(50));
        dataset.delete("key = 4").await.unwrap();
        assert_eq!(dataset.version().version, 5);
        let dataset = dataset.checkout_version(handle_version).await.unwrap();

        let mut builders = vec![
            dataset.delta().with_begin_version(1).with_end_version(3),
            dataset
                .delta()
                .with_begin_date(chrono::DateTime::from_timestamp(15, 0).unwrap())
                .with_end_date(chrono::DateTime::from_timestamp(35, 0).unwrap()),
        ];
        if handle_version == 1 {
            builders.push(dataset.delta().compared_against_version(3));
        } else if handle_version == 3 {
            builders.push(dataset.delta().compared_against_version(1));
        }

        for builder in builders {
            let delta = builder.build().unwrap();
            assert_eq!(delta.list_transactions().await.unwrap().len(), 2);
            let stream = match change {
                RowChange::Inserted => delta.get_inserted_rows().await,
                RowChange::Updated => delta.get_updated_rows().await,
                RowChange::Upserted => delta.get_upserted_rows().await,
            }
            .unwrap();
            let batch = collect_stream(stream).await;
            let keys = batch["key"].as_primitive::<Int32Type>();
            let values = batch["value"].as_string::<i32>();
            let created = batch[ROW_CREATED_AT_VERSION].as_primitive::<UInt64Type>();
            let updated = batch[ROW_LAST_UPDATED_AT_VERSION].as_primitive::<UInt64Type>();
            let ids = batch[ROW_ID].as_primitive::<UInt64Type>();
            let mut actual = (0..batch.num_rows())
                .map(|i| {
                    (
                        keys.value(i),
                        values.value(i),
                        created.value(i),
                        updated.value(i),
                        ids.value(i),
                    )
                })
                .collect::<Vec<_>>();
            actual.sort_unstable();
            assert_eq!(actual, expected, "{change:?} on version {handle_version}");
        }
        assert_eq!(dataset.version().version, handle_version);
    }

    #[tokio::test]
    async fn test_get_inserted_rows() {
        // Create initial dataset (version 1)
        let temp_dir = lance_core::utils::tempfile::TempStrDir::default();
        let ds = write_dataset_temp(&temp_dir, 0, 50, 1, "value", true, false).await;

        assert_eq!(ds.version().version, 1);

        // Append more data (version 2)
        let ds = write_dataset_temp(&temp_dir, 50, 30, 1, "appended_v2", true, true).await;

        assert_eq!(ds.version().version, 2);

        // Append more data (version 3)
        let ds = write_dataset_temp(&temp_dir, 80, 20, 1, "appended_v3", true, true).await;

        assert_eq!(ds.version().version, 3);

        // Test 1: Get all inserted rows between version 0 and 3
        let delta = ds
            .delta()
            .with_begin_version(0)
            .with_end_version(3)
            .build()
            .unwrap();

        let stream = delta.get_inserted_rows().await.unwrap();
        let result = collect_stream(stream).await;

        // Should have all 100 rows
        assert_eq!(result.num_rows(), 100);
        assert!(result.column_by_name(ROW_ID).is_some());
        assert!(result.column_by_name(ROW_CREATED_AT_VERSION).is_some());
        assert!(result.column_by_name(ROW_LAST_UPDATED_AT_VERSION).is_some());

        // Test 2: Get inserted rows between version 1 and 2
        let delta = ds
            .delta()
            .with_begin_version(1)
            .with_end_version(2)
            .build()
            .unwrap();

        let stream = delta.get_inserted_rows().await.unwrap();
        let result = collect_stream(stream).await;

        // Should have 30 rows (inserted in version 2)
        assert_eq!(result.num_rows(), 30);
        let created_at = result[ROW_CREATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let keys = result["key"].as_primitive::<Int32Type>().values();

        for i in 0..result.num_rows() {
            assert_eq!(created_at[i], 2);
            assert!(keys[i] >= 50 && keys[i] < 80);
        }

        // Test 3: Get inserted rows between version 2 and 3
        let delta = ds
            .delta()
            .with_begin_version(2)
            .with_end_version(3)
            .build()
            .unwrap();

        let stream = delta.get_inserted_rows().await.unwrap();
        let result = collect_stream(stream).await;

        // Should have 20 rows (inserted in version 3)
        assert_eq!(result.num_rows(), 20);
        let created_at = result[ROW_CREATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let keys = result["key"].as_primitive::<Int32Type>().values();

        for i in 0..result.num_rows() {
            assert_eq!(created_at[i], 3);
            assert!(keys[i] >= 80 && keys[i] < 100);
        }
    }

    /// One deleted row must not drag the fragment's survivors through the
    /// join: a growth-only change revives nothing.
    #[tokio::test]
    async fn test_one_row_deletion_on_a_large_fragment() {
        let mut dataset = create_test_dataset(200_000, 1, "value", true).await;
        let begin = dataset.manifest.version;
        dataset.delete("key = 123456").await.unwrap();
        let delta = dataset
            .delta()
            .compared_against_version(begin)
            .build()
            .unwrap();
        assert_eq!(collect_deleted(&delta).await, vec![123456]);
    }

    /// The cursor walks a many-segment sequence once, with either a skip
    /// set or a wanted list; a naive per-offset read is its oracle. The
    /// sequence covers every segment encoding, asserted below.
    #[test]
    fn test_sequence_cursor_matches_naive_reads() {
        use lance_core::utils::deletion::DeletionVector;
        use lance_table::rowids::RowIdSequence;
        use lance_table::rowids::segment::U64Segment;

        let mut sequence = RowIdSequence::from(100..200);
        sequence.extend(RowIdSequence::try_from_iter([5, 900, 42]).unwrap());
        sequence.extend(RowIdSequence::from(300..350));
        sequence.extend(RowIdSequence::try_from_iter((20_000..26_000).step_by(2)).unwrap());
        sequence.extend(
            RowIdSequence::try_from_iter((50_000..53_000).filter(|v| v % 997 != 0)).unwrap(),
        );
        // Large enough to span many bounded batches during the resume loops.
        sequence.extend(RowIdSequence::try_from_iter((100_000..500_000).step_by(4)).unwrap());
        sequence.extend(
            RowIdSequence::try_from_iter((600_000..700_000).filter(|v| v % 9973 != 0)).unwrap(),
        );
        let sequence = Arc::new(sequence);
        for expected in [
            |s: &U64Segment| matches!(s, U64Segment::Range(_)),
            |s: &U64Segment| matches!(s, U64Segment::Array(_) | U64Segment::SortedArray(_)),
            |s: &U64Segment| matches!(s, U64Segment::RangeWithBitmap { .. }),
            |s: &U64Segment| matches!(s, U64Segment::RangeWithHoles { .. }),
        ] {
            assert!(sequence.segments().iter().any(expected), "encoding missing");
        }
        let len = sequence.len() as u32;
        let dv = Arc::new(DeletionVector::from_iter(
            (0..len).step_by(97).chain([3u32, 101, 152]),
        ));

        let mut skipped: Vec<u64> = Vec::new();
        super::SequenceCursor::new(sequence.clone(), super::Emit::Skipping(dv.clone()))
            .fill(&mut skipped, usize::MAX);
        let naive: Vec<u64> = sequence
            .iter()
            .enumerate()
            .filter(|(offset, _)| !dv.contains(*offset as u32))
            .map(|(_, id)| id)
            .collect();
        assert_eq!(skipped, naive);

        // A tiny cap forces many resumes, covering the position keeping
        // across batches.
        let mut resumed: Vec<u64> = Vec::new();
        let mut cursor = super::SequenceCursor::new(sequence.clone(), super::Emit::Skipping(dv));
        loop {
            let before = resumed.len();
            cursor.fill(&mut resumed, before + 3);
            if resumed.len() == before {
                break;
            }
        }
        assert_eq!(resumed, naive);

        // The second list leaves whole segments and a consumed tail
        // unwanted, covering the hops.
        for wanted in [
            vec![
                0u32, 99, 100, 102, 152, 153, 154, 500, 3152, 3153, 4000, 6149,
            ],
            vec![5u32, 200, 6000, 6150, 106_000, 206_139],
        ] {
            let lazy: Box<dyn Iterator<Item = u32> + Send> = Box::new(wanted.clone().into_iter());
            let mut at: Vec<u64> = Vec::new();
            let mut cursor =
                super::SequenceCursor::new(sequence.clone(), super::Emit::At(lazy.peekable()));
            loop {
                let before = at.len();
                cursor.fill(&mut at, before + 1);
                if at.len() == before {
                    break;
                }
            }
            let naive: Vec<u64> = wanted
                .iter()
                .filter_map(|offset| sequence.get(*offset as usize))
                .collect();
            assert_eq!(at, naive);
        }
    }

    #[rstest]
    #[tokio::test]
    async fn test_row_changes_require_stable_row_ids(
        #[values(RowChange::Inserted, RowChange::Updated, RowChange::Upserted)] change: RowChange,
        #[values(0, 1, 2)] begin_version: u64,
    ) {
        let dir = lance_core::utils::tempfile::TempStrDir::default();
        write_dataset_temp(&dir, 0, 1, 1, "v1", false, false).await;
        let dataset = write_dataset_temp(&dir, 1, 1, 1, "v2", false, true).await;
        assert_eq!(dataset.get_fragments().len(), 2);
        let delta = dataset
            .delta()
            .with_begin_version(begin_version)
            .with_end_version(2)
            .build()
            .unwrap();

        assert_eq!(
            delta.list_transactions().await.unwrap().len() as u64,
            2 - begin_version
        );
        let err = delta
            .scan_rows(change, &DeltaScanOptions::default())
            .await
            .err()
            .unwrap();
        assert!(matches!(err, lance_core::Error::InvalidInput { .. }));
        let unsupported_version = if begin_version == 0 { 2 } else { begin_version };
        assert!(
            err.to_string().contains("require stable row ids")
                && err
                    .to_string()
                    .contains(&format!("version {unsupported_version} does not use them")),
            "{err}"
        );
    }

    /// Both endpoint manifests must advertise stable row ids.
    #[rstest]
    #[case::begin(false)]
    #[case::end(true)]
    #[tokio::test]
    async fn test_mixed_stable_id_endpoints_are_rejected(
        #[case] has_unsupported_end: bool,
        #[values(false, true)] has_historical_handle: bool,
    ) {
        let dir = lance_core::utils::tempfile::TempStrDir::default();
        let mut dataset = write_dataset_temp(&dir, 0, 2, 1, "v1", false, false).await;
        dataset.migrate_to_stable_row_ids().await.unwrap();

        let (begin_version, unsupported_version) = if has_unsupported_end {
            let stable_version = dataset.manifest.version;
            dataset.delete("false").await.unwrap();
            // Current writers forbid disabling stable ids. Persist the test flag so
            // endpoint checkouts also see it when the commit handler reloads the manifest.
            let manifest = Arc::make_mut(&mut dataset.manifest);
            manifest.reader_feature_flags &= !FLAG_STABLE_ROW_IDS;
            write_manifest_file_to_path(
                dataset.table_state.storage.as_ref(),
                manifest,
                None,
                &dataset.table_state.manifest_location.path,
                None,
            )
            .await
            .unwrap();
            dataset = Dataset::open(&dir).await.unwrap();
            (stable_version, dataset.manifest.version)
        } else {
            (1, 1)
        };
        let end_version = dataset.manifest.version;
        if has_historical_handle {
            dataset = dataset.checkout_version(1).await.unwrap();
        }
        let delta = dataset
            .delta()
            .with_begin_version(begin_version)
            .with_end_version(end_version)
            .build()
            .unwrap();
        for result in [
            delta.get_deleted_row_ids().await,
            delta.get_deleted_rows().await,
            delta.get_inserted_rows().await,
            delta.get_updated_rows().await,
            delta.get_upserted_rows().await,
        ] {
            let err = result.err().unwrap();
            assert!(matches!(err, lance_core::Error::InvalidInput { .. }));
            assert!(
                err.to_string().contains("require stable row ids")
                    && err
                        .to_string()
                        .contains(&format!("version {unsupported_version} does not use them")),
                "{err}"
            );
        }
    }

    /// One deletion per fragment across many fragments.
    #[tokio::test]
    async fn test_deletes_across_many_fragments_are_reported() {
        let data = lance_datagen::gen_batch()
            .col("key", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(160), BatchCount::from(1));
        let params = WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 10,
            ..Default::default()
        };
        let mut dataset = Dataset::write(data, "memory://", Some(params))
            .await
            .unwrap();
        assert_eq!(dataset.get_fragments().len(), 16);
        let begin = dataset.manifest.version;

        dataset.delete("key % 10 = 3").await.unwrap();

        let delta = dataset
            .delta()
            .compared_against_version(begin)
            .build()
            .unwrap();
        let expected: Vec<u64> = (0..16).map(|i| i * 10 + 3).collect();
        assert_eq!(collect_deleted(&delta).await, expected);
    }

    /// An append neither removes nor moves a row: the stream is empty.
    #[tokio::test]
    async fn test_appends_report_no_deleted_row_ids() {
        let dir = lance_core::utils::tempfile::TempStrDir::default();
        write_dataset_temp(&dir, 0, 10, 1, "v1", true, false).await;
        let ds = write_dataset_temp(&dir, 10, 10, 1, "v2", true, true).await;
        let delta = ds.delta().compared_against_version(1).build().unwrap();
        let deleted = collect_deleted(&delta).await;
        assert!(deleted.is_empty(), "an append deletes nothing: {deleted:?}");
    }

    /// Deletes on both sides of a merging compaction are all reported.
    #[tokio::test]
    async fn test_deletes_after_a_merging_compaction_are_reported() {
        use crate::dataset::optimize::{CompactionOptions, compact_files};

        let dir = lance_core::utils::tempfile::TempStrDir::default();
        write_dataset_temp(&dir, 0, 100, 1, "v1", true, false).await;
        let mut dataset = write_dataset_temp(&dir, 100, 100, 1, "v2", true, true).await;
        let begin = dataset.manifest.version;

        dataset.delete("key = 0 OR key = 100").await.unwrap();
        let options = CompactionOptions {
            materialize_deletions_threshold: 0.0,
            ..Default::default()
        };
        compact_files(&mut dataset, options, None).await.unwrap();
        dataset.delete("key = 150").await.unwrap();

        let delta = dataset
            .delta()
            .compared_against_version(begin)
            .build()
            .unwrap();
        let deleted = collect_deleted(&delta).await;
        assert_eq!(deleted, vec![0, 100, 150], "one id per deleted row");
    }

    /// Repeated partial updates leave fully tombstoned outputs; the result
    /// stays exact regardless.
    #[tokio::test]
    async fn test_repeated_updates_report_no_deleted_row_ids() {
        let mut dataset = create_test_dataset(100, 1, "value", true).await;
        for round in 0..4 {
            dataset = update_where(dataset, "key < 75", &format!("round {round}")).await;
        }
        let delta = dataset.delta().compared_against_version(1).build().unwrap();
        let deleted = collect_deleted(&delta).await;
        assert!(deleted.is_empty(), "updates delete nothing: {deleted:?}");
    }

    /// The anti join must stay correct when its build side exceeds the
    /// memory pool and spills.
    #[tokio::test]
    async fn test_anti_join_is_exact_under_a_tiny_memory_pool() {
        use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
        use lance_core::ROW_ID_FIELD;
        use lance_datafusion::exec::LanceExecutionOptions;

        let schema = Arc::new(arrow_schema::Schema::new(vec![ROW_ID_FIELD.clone()]));
        // ~8 MB of candidates against a 2 MB pool: the sorts must spill,
        // and the pool still clears DataFusion's fixed merge reservations.
        let candidate_ids: Vec<u64> = (0..1_000_000).collect();
        let live_ids: Vec<u64> = (0..1_000_000).filter(|id| id % 3 == 0).collect();
        let expected = candidate_ids.len() - live_ids.len();
        let as_stream = |ids: Vec<u64>| -> datafusion::physical_plan::SendableRecordBatchStream {
            let batches: Vec<_> = ids
                .chunks(8192)
                .map(|chunk| {
                    Ok(arrow_array::RecordBatch::try_new(
                        schema.clone(),
                        vec![Arc::new(arrow_array::UInt64Array::from(chunk.to_vec())) as _],
                    )
                    .unwrap())
                })
                .collect();
            Box::pin(RecordBatchStreamAdapter::new(
                schema.clone(),
                futures::stream::iter(batches),
            ))
        };
        let stream = super::anti_join(
            as_stream(candidate_ids),
            as_stream(live_ids),
            LanceExecutionOptions {
                use_spilling: true,
                mem_pool_size: Some(2 * 1024 * 1024),
                ..Default::default()
            },
        )
        .unwrap();
        let batches: Vec<_> = stream.try_collect().await.unwrap();
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, expected, "anti join dropped or kept the wrong ids");
    }

    /// Interleaved updates leave every row live; none may read as deleted.
    #[tokio::test]
    async fn test_interleaved_updates_are_not_reported_as_deleted() {
        let dataset = create_test_dataset(100, 2, "value", true).await;
        let begin = dataset.manifest.version;
        let dataset = update_where(dataset, "key % 2 = 0", "even").await;
        let dataset = update_where(dataset, "key % 2 = 1", "odd").await;

        let delta = dataset
            .delta()
            .compared_against_version(begin)
            .build()
            .unwrap();
        let deleted = collect_deleted(&delta).await;
        assert!(
            deleted.is_empty(),
            "every updated row is live at end: {deleted:?}"
        );
    }

    /// A restore must not rewind the row-id high-water mark, or the next
    /// append reuses old ids.
    #[tokio::test]
    async fn test_restore_preserves_the_row_id_high_water_mark() {
        let dir = lance_core::utils::tempfile::TempStrDir::default();
        write_dataset_temp(&dir, 0, 1, 1, "v1", true, false).await;
        // v2: append row A, taking the next stable id.
        let a = write_dataset_temp(&dir, 1, 1, 1, "v2", true, true).await;
        let begin = a.manifest.version;
        // v3: restore v1, dropping row A.
        let mut dataset = a.checkout_version(1).await.unwrap();
        dataset.restore().await.unwrap();
        // v4: append row B, which must not reuse A's id.
        let dataset = write_dataset_temp(&dir, 2, 1, 1, "v4", true, true).await;

        let delta = dataset
            .delta()
            .with_begin_version(begin)
            .with_end_version(dataset.manifest.version)
            .build()
            .unwrap();
        let deleted = collect_deleted(&delta).await;
        assert_eq!(
            deleted,
            vec![1],
            "row A's id is gone, not reused: {deleted:?}"
        );
    }

    /// A mass delete-and-restore revives every row; the revived offsets are
    /// streamed, and the result is exact at scale.
    #[tokio::test]
    async fn test_mass_restore_reports_no_deleted_row_ids() {
        let mut dataset = create_test_dataset(50_000, 1, "value", true).await;
        dataset.delete("key >= 0").await.unwrap();
        let begin = dataset.manifest.version;
        let mut restored = dataset.checkout_version(1).await.unwrap();
        restored.restore().await.unwrap();

        let delta = restored
            .delta()
            .with_begin_version(begin)
            .with_end_version(restored.manifest.version)
            .build()
            .unwrap();
        let deleted = collect_deleted(&delta).await;
        assert!(
            deleted.is_empty(),
            "every row revived: {} ids",
            deleted.len()
        );
    }

    /// A restore drops the deletion vector an update left behind, so the
    /// updated row is live at both endpoints in a fragment both hold.
    #[tokio::test]
    async fn test_restored_updated_rows_are_not_reported_as_deleted() {
        let dataset = create_test_dataset(100, 2, "value", true).await;
        let updated = update_where(dataset, "key = 0", "changed").await;

        let mut restored = updated.checkout_version(1).await.unwrap();
        restored.restore().await.unwrap();
        let delta = restored
            .delta()
            .with_begin_version(2)
            .with_end_version(3)
            .build()
            .unwrap();
        let deleted = collect_deleted(&delta).await;
        assert!(
            deleted.is_empty(),
            "a restored row is live at both endpoints: {deleted:?}"
        );
    }

    #[rstest]
    #[case::before_restore(1, 3, vec![], vec![1], vec![2])]
    #[case::restored(3, 4, vec![2], vec![1], vec![])]
    #[case::after_restore(3, 6, vec![2], vec![0, 1], vec![3])]
    #[case::long_history(3, 39, vec![2], vec![0, 1], vec![3])]
    #[case::same_snapshot(1, 4, vec![], vec![], vec![])]
    #[case::same_version(4, 4, vec![], vec![], vec![])]
    #[case::empty_begin(0, 4, vec![0, 1, 2, 3], vec![], vec![])]
    #[tokio::test]
    async fn test_row_changes_across_restore(
        #[case] begin_version: u64,
        #[case] end_version: u64,
        #[case] inserted: Vec<i32>,
        #[case] updated: Vec<i32>,
        #[case] deleted: Vec<u64>,
        #[values(false, true)] has_missing_history: bool,
    ) {
        let data = lance_datagen::gen_batch()
            .col("key", array::step::<Int32Type>())
            .col("value", array::fill_utf8("a".to_owned()))
            .into_reader_rows(RowCount::from(4), BatchCount::from(1));
        let dataset = Dataset::write(
            data,
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);
        let mut dataset = update_where(dataset, "key = 1", "b").await;
        dataset.delete("key = 2").await.unwrap();
        let mut dataset = dataset.checkout_version(1).await.unwrap();
        dataset.restore().await.unwrap();
        let mut dataset = update_where(dataset, "key = 0 OR key = 2", "c").await;
        dataset.delete("key = 3").await.unwrap();
        while dataset.version().version < end_version {
            dataset.delete("false").await.unwrap();
        }
        if has_missing_history {
            let removed_version = if end_version > 4 { 4 } else { 2 };
            let removed = dataset.checkout_version(removed_version).await.unwrap();
            dataset
                .table_state
                .storage
                .delete(&removed.table_state.manifest_location.path)
                .await
                .unwrap();
        }
        // Resolve both endpoints from a handle older than the restore.
        let dataset = dataset.checkout_version(1).await.unwrap();
        let delta = dataset
            .delta()
            .with_begin_version(begin_version)
            .with_end_version(end_version)
            .build()
            .unwrap();
        let mut upserted = inserted.clone();
        upserted.extend(&updated);
        upserted.sort_unstable();
        for (change, expected) in [
            (RowChange::Inserted, &inserted),
            (RowChange::Updated, &updated),
            (RowChange::Upserted, &upserted),
        ] {
            for options in [
                DeltaScanOptions::default(),
                DeltaScanOptions::default().with_columns(["key"]),
                DeltaScanOptions::default().with_columns(["value", "key"]),
            ] {
                let batch = collect_stream(delta.scan_rows(change, &options).await.unwrap()).await;
                let mut names = options
                    .columns
                    .clone()
                    .unwrap_or_else(|| vec!["key".to_owned(), "value".to_owned()]);
                names.extend(
                    [ROW_ID, ROW_CREATED_AT_VERSION, ROW_LAST_UPDATED_AT_VERSION]
                        .map(str::to_owned),
                );
                assert_eq!(
                    batch.schema().field_names(),
                    names.iter().collect::<Vec<_>>()
                );
                let mut keys = batch["key"].as_primitive::<Int32Type>().values().to_vec();
                keys.sort_unstable();
                assert_eq!(keys, *expected, "{change:?}");
                assert!(batch.column_by_name(ROW_ID).is_some());
                assert!(batch.column_by_name(ROW_CREATED_AT_VERSION).is_some());
                assert!(batch.column_by_name(ROW_LAST_UPDATED_AT_VERSION).is_some());
                assert!(
                    batch[ROW_CREATED_AT_VERSION]
                        .as_primitive::<UInt64Type>()
                        .iter()
                        .all(|version| version == Some(1))
                );
                if let Some(values) = batch.column_by_name("value") {
                    for (key, value) in batch["key"]
                        .as_primitive::<Int32Type>()
                        .values()
                        .iter()
                        .zip(values.as_string::<i32>().iter())
                    {
                        let expected = if end_version == 3 && *key == 1 {
                            "b"
                        } else if end_version >= 6 && (*key == 0 || *key == 2) {
                            "c"
                        } else {
                            "a"
                        };
                        assert_eq!(value, Some(expected));
                    }
                }
            }
        }
        assert_eq!(collect_deleted(&delta).await, deleted);
        // The begin-version image reports exactly those ids, and reads its
        // business columns from the same resolved begin snapshot.
        let expected_keys: Vec<i32> = deleted.iter().map(|id| *id as i32).collect();
        for options in [
            DeltaScanOptions::default(),
            DeltaScanOptions::default().with_columns(["key"]),
            DeltaScanOptions::default().with_columns(["value", "key"]),
        ] {
            let (ids, keys) = collect_deleted_image(&delta, &options).await;
            assert_eq!(ids, deleted, "begin-image ids must match the id reader");
            assert_eq!(keys, expected_keys);
        }
        dataset.session().file_metadata_cache().clear().await;
        dataset.table_state.storage.io_stats_incremental();
        assert_eq!(
            delta.change_counts().await.unwrap(),
            super::DeltaChangeCounts {
                inserted: inserted.len() as u64,
                updated: updated.len() as u64,
                deleted: deleted.len() as u64,
            }
        );
        assert!(
            dataset
                .table_state
                .storage
                .io_stats_incremental()
                .requests
                .iter()
                .all(|request| request
                    .path
                    .filename()
                    .is_none_or(|name| !name.ends_with(".lance"))),
            "change counts must not read user data files"
        );
    }

    #[tokio::test]
    async fn test_restored_rows_preserve_nested_projection() {
        let data = lance_datagen::gen_batch()
            .col("key", array::step::<Int32Type>())
            .col(
                "meta",
                array::rand_struct(vec![Field::new("inner", DataType::Int32, true)].into()),
            )
            .into_reader_rows(RowCount::from(4), BatchCount::from(1));
        let mut dataset = Dataset::write(
            data,
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset.delete("key = 1").await.unwrap();
        let mut dataset = dataset.checkout_version(1).await.unwrap();
        dataset.restore().await.unwrap();
        let delta = dataset.delta().compared_against_version(2).build().unwrap();
        let options = DeltaScanOptions::default().with_columns(["meta.inner", "key"]);
        let batch = collect_stream(
            delta
                .get_inserted_rows_with_options(&options)
                .await
                .unwrap(),
        )
        .await;
        let expected = scan_project_filter(
            &dataset,
            &[
                "meta.inner",
                "key",
                ROW_ID,
                ROW_CREATED_AT_VERSION,
                ROW_LAST_UPDATED_AT_VERSION,
            ],
            Some("key = 1"),
        )
        .await;
        assert_eq!(batch.num_rows(), 1);
        assert_eq!(batch, expected);
    }

    #[rstest]
    #[tokio::test]
    async fn test_row_changes_do_not_read_long_history(#[values(33, 65)] span: u64) {
        let mut dataset = create_test_dataset(1, 1, "a", true).await;
        for _ in 0..span {
            dataset.delete("false").await.unwrap();
        }
        dataset.session().file_metadata_cache().clear().await;
        dataset.table_state.storage.io_stats_incremental();
        let delta = dataset
            .delta()
            .with_begin_version(1)
            .with_end_version(span + 1)
            .build()
            .unwrap();
        let batch = collect_stream(delta.get_upserted_rows().await.unwrap()).await;
        assert_eq!(batch.num_rows(), 0);
        let stats = dataset.table_state.storage.io_stats_incremental();
        let manifests: BTreeSet<_> = stats
            .requests
            .iter()
            .filter(|request| {
                request
                    .path
                    .filename()
                    .is_some_and(|name| name.ends_with(".manifest"))
            })
            .map(|request| request.path.to_string())
            .collect();
        assert!(
            manifests.len() <= 2,
            "unchanged wide deltas should read only endpoint manifests: {manifests:?}"
        );
        assert!(stats.requests.iter().all(|request| {
            request
                .path
                .filename()
                .is_none_or(|name| !name.ends_with(".lance"))
        }));
    }

    #[rstest]
    #[case::appends(false, RowChange::Updated)]
    #[case::compaction(true, RowChange::Upserted)]
    #[tokio::test]
    async fn test_wide_delta_does_not_read_unchanged_data(
        #[case] is_compacted: bool,
        #[case] change: RowChange,
    ) {
        let data = || {
            lance_datagen::gen_batch()
                .col("key", array::step::<Int32Type>())
                .col(
                    "value",
                    array::rand_utf8(lance_datagen::ByteCount::from(256), false),
                )
                .into_reader_rows(RowCount::from(4), BatchCount::from(1))
        };
        let mut dataset = Dataset::write(
            data(),
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);
        if is_compacted {
            let metrics = compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 100,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            assert_eq!(metrics.fragments_removed, 2);
            assert_eq!(dataset.get_fragments().len(), 1);
            while dataset.version().version < 34 {
                dataset.delete("false").await.unwrap();
            }
        } else {
            for _ in 0..33 {
                dataset.append(data(), None).await.unwrap();
            }
            assert!(dataset.get_fragments().len() >= 35);
        }
        assert_eq!(dataset.version().version, 34);

        dataset.session().file_metadata_cache().clear().await;
        dataset.table_state.storage.io_stats_incremental();
        let delta = dataset
            .delta()
            .with_begin_version(1)
            .with_end_version(34)
            .build()
            .unwrap();
        let batch = collect_stream(
            delta
                .scan_rows(change, &DeltaScanOptions::default())
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(batch.num_rows(), 0);
        let stats = dataset.table_state.storage.io_stats_incremental();
        let data_files: Vec<_> = stats
            .requests
            .iter()
            .filter_map(|request| request.path.filename())
            .filter(|name| name.ends_with(".lance"))
            .collect();
        assert!(
            data_files.is_empty(),
            "an empty wide delta must not read user data files: {data_files:?}"
        );
    }

    #[rstest]
    #[case::versions(false, "begin version 2 is newer than end version 1")]
    #[case::dates(
        true,
        "begin date 1970-01-01 00:00:15 UTC is newer than end date 1970-01-01 00:00:14 UTC"
    )]
    #[tokio::test]
    async fn test_delta_rejects_reversed_ranges(#[case] by_date: bool, #[case] message: &str) {
        let dir = lance_core::utils::tempfile::TempStrDir::default();
        MockClock::set_system_time(std::time::Duration::from_secs(10));
        write_dataset_temp(&dir, 0, 2, 1, "v1", true, false).await;
        MockClock::set_system_time(std::time::Duration::from_secs(20));
        let ds = write_dataset_temp(&dir, 2, 2, 1, "v2", true, true).await;
        let builder = if by_date {
            // Both timestamps map to v1. The date order still matters.
            ds.delta()
                .with_begin_date(chrono::DateTime::from_timestamp(15, 0).unwrap())
                .with_end_date(chrono::DateTime::from_timestamp(14, 0).unwrap())
        } else {
            ds.delta().with_begin_version(2).with_end_version(1)
        };
        let delta = builder.build().unwrap();
        for result in [
            delta.list_transactions().await.map(drop),
            delta.get_inserted_rows().await.map(drop),
            delta.get_updated_rows().await.map(drop),
            delta.get_upserted_rows().await.map(drop),
            delta.get_deleted_row_ids().await.map(drop),
        ] {
            let err = result.expect_err("a reversed range must be rejected");
            assert!(matches!(err, lance_core::Error::InvalidInput { .. }));
            assert!(err.to_string().contains(message), "{err}");
        }
    }

    /// Equal Python dates expand to a one-nanosecond reversal. Chronology uses
    /// the original pair, so the window is empty and `build` does not fail.
    #[tokio::test]
    async fn test_equal_caller_dates_are_empty_after_microsecond_expansion() {
        let dataset = create_test_dataset(1, 1, "v1", true).await;
        let caller = chrono::DateTime::<chrono::Utc>::from_timestamp(10, 0).unwrap();
        let expanded_begin = super::exclusive_begin_for_microsecond(caller);
        let expanded_end = super::inclusive_end_for_microsecond(caller);
        assert!(expanded_begin > expanded_end);

        let delta = dataset
            .delta()
            .with_caller_begin_date(caller)
            .with_caller_end_date(caller)
            .with_begin_date(expanded_begin)
            .with_end_date(expanded_end)
            .build()
            .unwrap();
        assert!(delta.list_transactions().await.unwrap().is_empty());
        let upserted = collect_stream(delta.get_upserted_rows().await.unwrap()).await;
        assert_eq!(upserted.num_rows(), 0);
        assert!(collect_deleted(&delta).await.is_empty());

        let begin = caller + chrono::Duration::microseconds(1);
        let reversed = dataset
            .delta()
            .with_caller_begin_date(begin)
            .with_caller_end_date(caller)
            .with_begin_date(super::exclusive_begin_for_microsecond(begin))
            .with_end_date(expanded_end)
            .build()
            .unwrap();
        let err = reversed.list_transactions().await.unwrap_err();
        assert!(
            err.to_string().contains(&format!(
                "begin date {begin} is newer than end date {caller}"
            )),
            "{err}"
        );
    }

    /// A window opening before v1 resolves begin to the version-0 sentinel:
    /// the empty snapshot, relative to which nothing is deleted.
    #[tokio::test]
    async fn test_deleted_row_ids_accepts_the_zero_version_sentinel() {
        MockClock::set_system_time(std::time::Duration::from_secs(100));
        let mut dataset = create_test_dataset(10, 1, "v1", true).await;
        MockClock::set_system_time(std::time::Duration::from_secs(200));
        dataset.delete("key = 0").await.unwrap();

        let delta = dataset
            .delta()
            .with_begin_date(chrono::DateTime::<chrono::Utc>::from_timestamp(50, 0).unwrap())
            .with_end_date(chrono::DateTime::<chrono::Utc>::from_timestamp(250, 0).unwrap())
            .build()
            .unwrap();
        let deleted = collect_deleted(&delta).await;
        assert!(
            deleted.is_empty(),
            "nothing is deleted relative to the empty snapshot: {deleted:?}"
        );
        let image = collect_stream(delta.get_deleted_rows().await.unwrap()).await;
        assert_eq!(image.num_rows(), 0);
        assert!(image.schema().field_with_name("key").is_ok());
    }

    /// Full-precision bounds follow the manifest timestamp, nanoseconds
    /// included. An exclusive begin at v2's own timestamp selects v1, and an
    /// inclusive end at v3's own timestamp keeps the delete. Version 4 stays
    /// past that end. 187ns and 297ns are remainders a floored comparison
    /// would have discarded.
    #[tokio::test]
    async fn test_full_precision_timestamp_bounds_select_the_version_range() {
        let dir = lance_core::utils::tempfile::TempStrDir::default();
        MockClock::set_system_time(std::time::Duration::new(1_700_000_000, 187));
        let data = lance_datagen::gen_batch()
            .col("key", array::cycle::<Int32Type>(vec![1, 9]))
            .col("value", array::fill_utf8("v1".to_string()))
            .into_reader_rows(RowCount::from(2), BatchCount::from(1));
        let ds = Dataset::write(
            data,
            &dir,
            Some(WriteParams {
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(ds.version().version, 1);

        MockClock::set_system_time(std::time::Duration::new(1_700_000_001, 297));
        let mut ds = write_dataset_temp(&dir, 2, 1, 1, "v2", true, true).await;
        assert_eq!(ds.version().version, 2);
        let live = ds.scan().with_row_id().try_into_batch().await.unwrap();
        let keys = live["key"].as_primitive::<Int32Type>().values();
        let row_ids = live[ROW_ID].as_primitive::<UInt64Type>().values();
        let row_of_9 = keys
            .iter()
            .zip(row_ids)
            .find(|(key, _)| **key == 9)
            .map(|(_, row_id)| *row_id);
        // Rows are written as key 1 then key 9, so the deleted key is row id 1.
        assert_eq!(row_of_9, Some(1));

        MockClock::set_system_time(std::time::Duration::new(1_700_000_002, 50));
        ds.delete("key = 9").await.unwrap();
        assert_eq!(ds.version().version, 3);

        // A commit after the inclusive end. Its key must not leak through.
        MockClock::set_system_time(std::time::Duration::new(1_700_000_003, 10));
        let ds = write_dataset_temp(&dir, 3, 1, 1, "v4", true, true).await;
        assert_eq!(ds.version().version, 4);

        let versions = ds.versions().await.unwrap();
        assert_eq!(versions[0].timestamp.timestamp_subsec_nanos(), 187);
        assert_eq!(versions[1].timestamp.timestamp_subsec_nanos(), 297);
        assert_eq!(versions[2].timestamp.timestamp_subsec_nanos(), 50);
        // v2's own timestamp is strictly after v1, so the exclusive start is v1.
        let begin = versions[1].timestamp;
        let end = versions[2].timestamp;

        let delta = ds
            .delta()
            .with_begin_date(begin)
            .with_end_date(end)
            .build()
            .unwrap();
        assert_eq!(delta.list_transactions().await.unwrap().len(), 2);
        let inserted = collect_stream(delta.get_inserted_rows().await.unwrap()).await;
        assert_eq!(
            inserted["key"].as_primitive::<Int32Type>().values(),
            &[2],
            "version 1 must not leak, and version 4 must stay past the end"
        );
        assert_eq!(
            collect_deleted(&delta).await,
            vec![1],
            "version 1 is the exclusive start, so its deleted row is reported"
        );
    }

    /// v1 at 10s+100ns and v2 at 10s+900ns share a microsecond. A full
    /// `DateTime<Utc>` bound between them splits the commits. The microsecond
    /// bucket Python passes still groups them.
    #[tokio::test]
    async fn test_submicrosecond_midpoint_splits_commits_python_groups() {
        let dir = lance_core::utils::tempfile::TempStrDir::default();
        MockClock::set_system_time(std::time::Duration::new(10, 100));
        let _v1 = write_dataset_temp(&dir, 1, 1, 1, "v1", true, false).await;
        MockClock::set_system_time(std::time::Duration::new(10, 900));
        let _v2 = write_dataset_temp(&dir, 2, 1, 1, "v2", true, true).await;
        MockClock::set_system_time(std::time::Duration::new(11, 0));
        let ds = write_dataset_temp(&dir, 3, 1, 1, "v3", true, true).await;
        assert_eq!(ds.version().version, 3);

        let versions = ds.versions().await.unwrap();
        assert_eq!(versions[0].timestamp.timestamp_subsec_nanos(), 100);
        assert_eq!(versions[1].timestamp.timestamp_subsec_nanos(), 900);
        assert_eq!(versions[2].timestamp.timestamp_subsec_nanos(), 0);

        let keys_of = |delta: super::DatasetDelta| async move {
            let batch = collect_stream(delta.get_inserted_rows().await.unwrap()).await;
            let mut keys = batch["key"].as_primitive::<Int32Type>().values().to_vec();
            keys.sort_unstable();
            keys
        };

        let before = chrono::DateTime::<chrono::Utc>::from_timestamp(9, 0).unwrap();
        let midpoint = chrono::DateTime::<chrono::Utc>::from_timestamp(10, 500).unwrap();
        let v2_at = versions[1].timestamp;

        // Inclusive end at 10s+500ns is after v1 and before v2.
        let ended = ds
            .delta()
            .with_begin_date(before)
            .with_expected_begin_version(0)
            .with_end_date(midpoint)
            .with_expected_end_version(1)
            .build()
            .unwrap();
        assert_eq!(
            keys_of(ended).await,
            vec![1],
            "inclusive end at 10s+500ns returns only v1"
        );

        // Exclusive start at 10s+500ns is after v1, so v2 stays in the window.
        let started = ds
            .delta()
            .with_begin_date(midpoint)
            .with_end_date(v2_at)
            .build()
            .unwrap();
        assert_eq!(
            keys_of(started).await,
            vec![2],
            "exclusive start at 10s+500ns includes v2"
        );

        // The datetime Python would pass for this shared microsecond.
        let shared = chrono::DateTime::<chrono::Utc>::from_timestamp(10, 0).unwrap();
        let after = chrono::DateTime::<chrono::Utc>::from_timestamp(11, 0).unwrap();
        let skipped = ds
            .delta()
            .with_begin_date(super::exclusive_begin_for_microsecond(shared))
            .with_expected_begin_version(2)
            .with_end_date(super::inclusive_end_for_microsecond(after))
            .build()
            .unwrap();
        assert_eq!(
            keys_of(skipped).await,
            vec![3],
            "a microsecond begin skips both commits in that microsecond"
        );
        let kept = ds
            .delta()
            .with_begin_date(super::exclusive_begin_for_microsecond(before))
            .with_end_date(super::inclusive_end_for_microsecond(shared))
            .build()
            .unwrap();
        assert_eq!(
            keys_of(kept).await,
            vec![1, 2],
            "a microsecond end keeps both commits in that microsecond"
        );
    }

    /// Unchanged shared fragments appear nowhere; changed ones on both
    /// sides; vanished as candidates; added as probed.
    #[test]
    fn test_fragment_delta_classifies_by_metadata() {
        use lance_table::format::{DeletionFile, DeletionFileType, Fragment};

        let deletion_file = |read_version| DeletionFile {
            read_version,
            id: 7,
            file_type: DeletionFileType::Bitmap,
            num_deleted_rows: Some(1),
            base_id: None,
            path: None,
            inline: None,
        };
        let dv_version = |f: &Fragment| f.deletion_file.as_ref().unwrap().read_version;
        let unchanged = Fragment::new(1);
        let mut changed_before = Fragment::new(2);
        changed_before.deletion_file = Some(deletion_file(1));
        let mut changed_after = changed_before.clone();
        changed_after.deletion_file = Some(deletion_file(2));
        let vanished = Fragment::new(3);
        let added = Fragment::new(4);

        let begin = [unchanged.clone(), changed_before, vanished];
        let end = [unchanged, changed_after, added];
        let delta = super::fragment_delta(begin.iter(), end.iter());

        let added: Vec<u64> = delta.added.iter().map(|f| f.id).collect();
        assert_eq!(added, vec![4], "only the new fragment is added");
        let changed: Vec<(u64, u64, u64)> = delta
            .changed
            .iter()
            .map(|(b, a)| (b.id, dv_version(b), dv_version(a)))
            .collect();
        assert_eq!(
            changed,
            vec![(2, 1, 2)],
            "the changed pair carries each side's metadata"
        );
        let mut candidates: Vec<(u64, Option<u64>)> = delta
            .candidates
            .iter()
            .map(|(b, a)| (b.id, a.as_ref().map(dv_version)))
            .collect();
        candidates.sort_unstable();
        assert_eq!(
            candidates,
            vec![(2, Some(2)), (3, None)],
            "changed and vanished bear candidates, with end metadata where it survives"
        );
    }

    /// A configured batch size of zero would leave the stream unbounded.
    #[test]
    fn test_batch_rows_refuses_a_nonpositive_configuration() {
        use super::{BATCH_SIZE_FALLBACK, DELETED_ROW_ID_BATCH_CAP, batch_rows};
        assert_eq!(batch_rows(Some(0)), BATCH_SIZE_FALLBACK);
        assert_eq!(batch_rows(None), BATCH_SIZE_FALLBACK);
        assert_eq!(batch_rows(Some(64)), 64);
        assert_eq!(batch_rows(Some(usize::MAX)), DELETED_ROW_ID_BATCH_CAP);
    }

    /// An update rewrites a row under the same stable id, so the old
    /// fragment gains a deletion offset for a row that still exists.
    #[tokio::test]
    async fn test_updated_rows_are_not_reported_as_deleted() {
        let dataset = create_test_dataset(100, 2, "value", true).await;
        let begin = dataset.manifest.version;

        let dataset = update_where(dataset, "key >= 10 AND key < 20", "changed").await;

        let delta = dataset
            .delta()
            .compared_against_version(begin)
            .build()
            .unwrap();
        let deleted = collect_deleted(&delta).await;
        assert!(
            deleted.is_empty(),
            "an update is not a deletion: {deleted:?}"
        );
    }

    /// A fragment's deletions can outnumber one batch.
    #[tokio::test]
    async fn test_deleted_row_ids_arrive_in_bounded_batches() {
        let rows = super::deleted_row_id_batch_rows() * 2 + 100;
        let mut dataset = create_test_dataset(rows, 1, "value", true).await;
        let begin = dataset.manifest.version;
        dataset.delete("true").await.unwrap();

        let delta = dataset
            .delta()
            .compared_against_version(begin)
            .build()
            .unwrap();
        let mut stream = delta.get_deleted_row_ids().await.unwrap();
        let mut sizes = Vec::new();
        while let Some(batch) = stream.try_next().await.unwrap() {
            sizes.push(batch.num_rows());
        }
        assert_eq!(sizes.iter().sum::<usize>(), rows, "{sizes:?}");
        assert!(
            sizes
                .iter()
                .all(|n| *n <= super::deleted_row_id_batch_rows()),
            "a batch exceeded the bound: {sizes:?}"
        );

        // The image reader consumes the same bounded id stream; its projected
        // output must stay batched rather than materializing every deleted row.
        let options = super::DeltaScanOptions::default().with_columns(["key"]);
        let mut stream = delta.get_deleted_rows_with_options(&options).await.unwrap();
        let mut image_sizes = Vec::new();
        while let Some(batch) = stream.try_next().await.unwrap() {
            image_sizes.push(batch.num_rows());
        }
        assert_eq!(image_sizes.iter().sum::<usize>(), rows, "{image_sizes:?}");
        assert!(
            image_sizes
                .iter()
                .all(|n| *n <= super::deleted_row_id_batch_rows()),
            "an image batch exceeded the bound: {image_sizes:?}"
        );
    }

    /// Deleted ids are recoverable even though the rows cannot be scanned,
    /// and a compaction in the range is not mistaken for deletion.
    #[tokio::test]
    async fn test_get_deleted_row_ids() {
        use crate::dataset::optimize::{CompactionOptions, compact_files};

        let mut dataset = create_test_dataset(100, 2, "value", true).await;
        let begin = dataset.manifest.version;

        dataset.delete("key >= 10 AND key < 20").await.unwrap();
        let delta = dataset
            .delta()
            .compared_against_version(begin)
            .build()
            .unwrap();
        let deleted = collect_deleted(&delta).await;
        assert_eq!(deleted.len(), 10, "one id per deleted row: {deleted:?}");

        // Compaction rewrites the surviving rows into new fragments; their
        // ids are unchanged, so the deleted set must not grow.
        // Materializing the deletions rewrites the fragment under a new id.
        let options = CompactionOptions {
            materialize_deletions_threshold: 0.0,
            ..Default::default()
        };
        let metrics = compact_files(&mut dataset, options, None).await.unwrap();
        assert!(
            metrics.fragments_removed > 0,
            "the compaction case is vacuous unless fragments were actually rewritten"
        );
        let delta = dataset
            .delta()
            .compared_against_version(begin)
            .build()
            .unwrap();
        let after_compaction = collect_deleted(&delta).await;
        assert_eq!(
            after_compaction, deleted,
            "compaction moved live rows; only the deleted ids may be reported"
        );

        // A row deleted after its fragment was compacted away is still
        // addressable, so surviving an address lookup does not prove it lives.
        let mut dataset = update_where(dataset, "key = 25", "changed").await;
        dataset.delete("key >= 20 AND key < 30").await.unwrap();
        let delta = dataset
            .delta()
            .compared_against_version(begin)
            .build()
            .unwrap();
        let after_delete = collect_deleted(&delta).await;
        assert_eq!(
            after_delete.len(),
            20,
            "deletes on both sides of the compaction must be reported: {after_delete:?}"
        );

        // The begin image spans both sides of the compaction and multiple
        // fragments. Key 25 was updated inside the range, so its begin value
        // is the original one, not the later value.
        let options = DeltaScanOptions::default().with_columns(["key", "value"]);
        let image =
            collect_stream(delta.get_deleted_rows_with_options(&options).await.unwrap()).await;
        let mut keys = image["key"].as_primitive::<Int32Type>().values().to_vec();
        keys.sort_unstable();
        assert_eq!(keys, (10..30).collect::<Vec<i32>>());
        for (key, value) in image["key"]
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .zip(image["value"].as_string::<i32>().iter())
        {
            assert_eq!(value, Some("value"), "begin image of key {key}");
        }
    }

    #[tokio::test]
    async fn test_updated_rows_with_changed_columns() {
        let ds = create_test_dataset(10, 2, "original", true).await;
        let ds = update_where(ds, "key < 3", "changed").await;
        let ds = update_where(ds, "key = 0", "original").await;
        let delta = ds.delta().compared_against_version(1).build().unwrap();
        let options = DeltaScanOptions::default().with_columns(["key"]);
        let rows = collect_stream(
            delta
                .get_updated_rows_with_changed_columns(&["value"], &options)
                .await
                .unwrap(),
        )
        .await;
        let keys: BTreeSet<_> = rows["key"]
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .copied()
            .collect();
        assert_eq!(keys, BTreeSet::from([1, 2]));
        assert!(rows.column_by_name("value").is_none());
        assert!(rows.column_by_name(ROW_ID).is_some());
        let rows = collect_stream(
            delta
                .get_updated_rows_with_changed_columns(&["key"], &options)
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(rows.num_rows(), 0);
        let ordinary =
            collect_stream(delta.get_updated_rows_with_options(&options).await.unwrap()).await;
        assert_eq!(ordinary.num_rows(), 3);
        for columns in [&["absent"][..], &["key", "key"][..], &[][..]] {
            let result = delta
                .get_updated_rows_with_changed_columns(columns, &options)
                .await;
            assert!(matches!(
                result,
                Err(lance_core::Error::InvalidInput { .. })
            ));
        }
    }

    #[tokio::test]
    async fn test_changed_columns_match_literal_names() {
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("a", arrow_schema::DataType::Utf8, false),
            arrow_schema::Field::new("`a`", arrow_schema::DataType::Utf8, false),
        ]));
        let batch = arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(arrow_array::StringArray::from(vec!["x", "y"])),
                Arc::new(arrow_array::StringArray::from(vec!["x", "y"])),
            ],
        )
        .unwrap();
        let ds = Dataset::write(
            arrow_array::RecordBatchIterator::new(vec![Ok(batch)], schema),
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let updated = crate::dataset::UpdateBuilder::new(Arc::new(ds))
            .update_where("a = 'x'")
            .unwrap()
            .set("a", "'z'")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        let delta = updated
            .new_dataset
            .delta()
            .compared_against_version(1)
            .build()
            .unwrap();
        let options = DeltaScanOptions::default();
        for (column, expected) in [("`a`", 0), ("a", 1)] {
            let rows = collect_stream(
                delta
                    .get_updated_rows_with_changed_columns(&[column], &options)
                    .await
                    .unwrap(),
            )
            .await;
            assert_eq!(rows.num_rows(), expected, "{column}");
        }
    }

    #[tokio::test]
    async fn test_changed_columns_reject_legacy_blob() {
        let blob = arrow_schema::Field::new("blob", arrow_schema::DataType::LargeBinary, true)
            .with_metadata(std::collections::HashMap::from([(
                lance_arrow::BLOB_META_KEY.to_string(),
                "true".to_string(),
            )]));
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("id", arrow_schema::DataType::Int32, false),
            blob,
        ]));
        let batch = arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(arrow_array::Int32Array::from(vec![1])),
                Arc::new(arrow_array::LargeBinaryArray::from(vec![Some(&b"x"[..])])),
            ],
        )
        .unwrap();
        let ds = Dataset::write(
            arrow_array::RecordBatchIterator::new(vec![Ok(batch)], schema),
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids: true,
                data_storage_version: Some(lance_file::version::LanceFileVersion::V2_1),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let delta = ds.delta().compared_against_version(1).build().unwrap();
        let result = delta
            .get_updated_rows_with_changed_columns(&["blob"], &DeltaScanOptions::default())
            .await;
        assert!(
            matches!(result, Err(lance_core::Error::InvalidInput { .. })),
            "{:?}",
            result.err()
        );
    }

    #[tokio::test]
    async fn test_get_updated_rows() {
        // Create initial dataset (version 1)
        let ds = create_test_dataset(100, 1, "value", true).await;

        assert_eq!(ds.version().version, 1);

        // Update some rows (version 2)
        let ds = update_where(ds, "key < 30", "updated_v2").await;
        assert_eq!(ds.version().version, 2);

        // Update different rows (version 3)
        let ds = update_where(ds, "key >= 50 AND key < 70", "updated_v3").await;
        assert_eq!(ds.version().version, 3);

        // Update some rows again (version 4)
        let ds = update_where(ds, "key >= 10 AND key < 20", "updated_v4").await;
        assert_eq!(ds.version().version, 4);

        // Test 1: Get updated rows between version 1 and 2
        let delta = ds
            .delta()
            .with_begin_version(1)
            .with_end_version(2)
            .build()
            .unwrap();

        let stream = delta.get_updated_rows().await.unwrap();
        let result = collect_stream(stream).await;

        // All 30 rows are returned as of version 2, including those updated again in version 4.
        assert_eq!(result.num_rows(), 30);
        assert!(result.column_by_name(ROW_ID).is_some());
        assert!(result.column_by_name(ROW_CREATED_AT_VERSION).is_some());
        assert!(result.column_by_name(ROW_LAST_UPDATED_AT_VERSION).is_some());

        let created_at = result[ROW_CREATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let updated_at = result[ROW_LAST_UPDATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let keys = result["key"].as_primitive::<Int32Type>().values();

        for i in 0..result.num_rows() {
            assert_eq!(created_at[i], 1); // Created at version 1
            assert_eq!(updated_at[i], 2); // Updated at version 2
            assert!(keys[i] < 30);
        }

        // Test 2: Get updated rows between version 2 and 3
        let delta = ds
            .delta()
            .with_begin_version(2)
            .with_end_version(3)
            .build()
            .unwrap();

        let stream = delta.get_updated_rows().await.unwrap();
        let result = collect_stream(stream).await;

        // Should have 20 rows (keys 50-69)
        assert_eq!(result.num_rows(), 20);
        let updated_at = result[ROW_LAST_UPDATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let keys = result["key"].as_primitive::<Int32Type>().values();

        for i in 0..result.num_rows() {
            assert_eq!(updated_at[i], 3);
            assert!(keys[i] >= 50 && keys[i] < 70);
        }

        // Test 3: Get updated rows between version 1 and 4 (includes all updates)
        let delta = ds
            .delta()
            .with_begin_version(1)
            .with_end_version(4)
            .build()
            .unwrap();

        let stream = delta.get_updated_rows().await.unwrap();
        let result = collect_stream(stream).await;

        // Should have 50 rows total (30 from v2, 20 from v3, 10 from v4)
        // But some rows were updated twice, so we get unique rows
        assert_eq!(result.num_rows(), 50);
        let created_at = result[ROW_CREATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();

        for i in 0..result.num_rows() {
            assert_eq!(created_at[i], 1); // All created at version 1
        }
    }

    #[tokio::test]
    async fn test_get_upsert_rows() {
        // Create initial dataset (version 1)
        let temp_dir = lance_core::utils::tempfile::TempStrDir::default();
        let ds = write_dataset_temp(&temp_dir, 0, 50, 1, "value", true, false).await;

        assert_eq!(ds.version().version, 1);

        // Append inserted rows (version 2)
        let ds = write_dataset_temp(&temp_dir, 50, 20, 1, "appended_v2", true, true).await;
        assert_eq!(ds.version().version, 2);

        // Update some existing rows (version 3)
        let ds = update_where(ds, "key < 10", "updated_v3").await;
        assert_eq!(ds.version().version, 3);

        // An insertion still belongs to the range if it was updated after the range.
        let ds = update_where(ds, "key = 50", "updated_v4").await;
        assert_eq!(ds.version().version, 4);

        // Get upserted rows between version 1 and 3
        let delta = ds
            .delta()
            .with_begin_version(1)
            .with_end_version(3)
            .build()
            .unwrap();

        let stream = delta.get_upserted_rows().await.unwrap();
        let result = collect_stream(stream).await;

        // Should include 20 inserted rows (keys 50-69) and 10 updated rows (keys 0-9)
        assert_eq!(result.num_rows(), 30);
        assert!(result.column_by_name(ROW_ID).is_some());
        assert!(result.column_by_name(ROW_CREATED_AT_VERSION).is_some());
        assert!(result.column_by_name(ROW_LAST_UPDATED_AT_VERSION).is_some());

        let created_at = result[ROW_CREATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let updated_at = result[ROW_LAST_UPDATED_AT_VERSION]
            .as_primitive::<UInt64Type>()
            .values();
        let keys = result["key"].as_primitive::<Int32Type>().values();

        for i in 0..result.num_rows() {
            let key = keys[i];
            if key < 10 {
                // Updated rows from version 3
                assert_eq!(created_at[i], 1);
                assert_eq!(updated_at[i], 3);
            } else {
                // Inserted rows from version 2
                assert!((50..70).contains(&key));
                assert_eq!(created_at[i], 2);
                assert_eq!(updated_at[i], 2);
            }
        }
    }

    #[tokio::test]
    async fn test_build_with_date_window_basic() {
        MockClock::set_system_time(std::time::Duration::from_secs(10));
        let ds = create_test_dataset(50, 1, "v1", true).await;
        assert_eq!(ds.version().version, 1);

        MockClock::set_system_time(std::time::Duration::from_secs(20));
        let ds = update_where(ds, "key < 10", "v2").await;
        assert_eq!(ds.version().version, 2);

        MockClock::set_system_time(std::time::Duration::from_secs(30));
        let ds = update_where(ds, "key >= 10 AND key < 20", "v3").await;
        assert_eq!(ds.version().version, 3);

        let begin_ts = chrono::DateTime::<chrono::Utc>::from_timestamp(15, 0).unwrap();
        let end_ts = chrono::DateTime::<chrono::Utc>::from_timestamp(25, 0).unwrap();

        let delta = ds
            .delta()
            .with_begin_date(begin_ts)
            .with_end_date(end_ts)
            .build()
            .unwrap();

        let txs = delta.list_transactions().await.unwrap();
        assert_eq!(txs.len(), 1);

        assert_eq!(
            collect_stream(delta.get_inserted_rows().await.unwrap())
                .await
                .num_rows(),
            0
        );
        for stream in [
            delta.get_updated_rows().await.unwrap(),
            delta.get_upserted_rows().await.unwrap(),
        ] {
            let batch = collect_stream(stream).await;
            assert_eq!(batch.num_rows(), 10);
            let mut keys = batch["key"].as_primitive::<Int32Type>().values().to_vec();
            keys.sort_unstable();
            assert_eq!(keys, (0..10).collect::<Vec<_>>());
        }
    }

    #[tokio::test]
    async fn test_build_with_date_window_edges() {
        MockClock::set_system_time(std::time::Duration::from_secs(100));
        let ds = create_test_dataset(10, 1, "v1", true).await;
        assert_eq!(ds.version().version, 1);

        MockClock::set_system_time(std::time::Duration::from_secs(200));
        let ds = update_where(ds, "key < 5", "v2").await;
        assert_eq!(ds.version().version, 2);

        let begin_ts = chrono::DateTime::<chrono::Utc>::from_timestamp(50, 0).unwrap();
        let end_ts = chrono::DateTime::<chrono::Utc>::from_timestamp(250, 0).unwrap();

        let delta = ds
            .delta()
            .with_begin_date(begin_ts)
            .with_end_date(end_ts)
            .build()
            .unwrap();

        let txs = delta.list_transactions().await.unwrap();
        assert_eq!(txs.len(), 2);
    }

    #[tokio::test]
    async fn test_build_with_date_open_end_uses_latest() {
        MockClock::set_system_time(std::time::Duration::from_secs(10));
        let ds = create_test_dataset(20, 1, "v1", true).await;
        assert_eq!(ds.version().version, 1);

        MockClock::set_system_time(std::time::Duration::from_secs(20));
        let ds = update_where(ds, "key < 5", "v2").await;
        assert_eq!(ds.version().version, 2);

        MockClock::set_system_time(std::time::Duration::from_secs(30));
        let ds = update_where(ds, "key >= 5 AND key < 10", "v3").await;
        assert_eq!(ds.version().version, 3);

        let begin_ts = chrono::DateTime::<chrono::Utc>::from_timestamp(15, 0).unwrap();

        let ds = ds.checkout_version(1).await.unwrap();
        let delta = ds.delta().with_begin_date(begin_ts).build().unwrap();

        let txs = delta.list_transactions().await.unwrap();
        // Should include transactions at v2 and v3
        assert_eq!(txs.len(), 2);
        let batch = collect_stream(delta.get_updated_rows().await.unwrap()).await;
        let mut keys = batch["key"].as_primitive::<Int32Type>().values().to_vec();
        keys.sort_unstable();
        assert_eq!(keys, (0..10).collect::<Vec<_>>());
    }

    #[rstest]
    #[case::pinned(1)]
    #[case::latest_only(0)]
    #[tokio::test]
    async fn test_delta_date_checkpoint_expiry(#[case] retained: u64) {
        let dir = lance_core::utils::tempfile::TempStrDir::default();
        for version in 1..=4 {
            MockClock::set_system_time(std::time::Duration::from_secs(version * 10));
            write_dataset_temp(&dir, version as i32, 1, 1, "row", true, version > 1).await;
        }
        MockClock::set_system_time(std::time::Duration::from_secs(50));
        let ds = write_dataset_temp(&dir, 5, 1, 1, "row", true, true).await;
        if retained == 1 {
            ds.tags().create("keep", 1).await.unwrap();
        }
        let date = |s| chrono::DateTime::from_timestamp(s, 0).unwrap();
        let window = ds.delta().with_begin_date(date(31));
        let checked = window.clone().with_expected_begin_version(3);
        let open = checked.clone().build().unwrap();
        let closed = checked
            .with_end_date(date(50))
            .with_expected_end_version(5)
            .build()
            .unwrap();
        assert_eq!(open.change_counts().await.unwrap().inserted, 2);
        assert_eq!(closed.list_transactions().await.unwrap().len(), 2);

        MockClock::set_system_time(std::time::Duration::from_secs(60));
        ds.cleanup_old_versions(Duration::seconds(1), Some(true), Some(false))
            .await
            .unwrap();

        // The default is deliberately a query on the retained history.
        let unchecked = window.build().unwrap();
        assert_eq!(
            unchecked.change_counts().await.unwrap().inserted,
            5 - retained
        );
        for delta in [open, closed] {
            let expected = format!("begin date resolved to version {retained}, expected 3");
            for error in [
                delta.get_inserted_rows().await.err().unwrap(),
                delta.get_deleted_row_ids().await.err().unwrap(),
                delta.change_counts().await.unwrap_err(),
                delta.list_transactions().await.unwrap_err(),
            ] {
                assert!(
                    matches!(error, lance_core::Error::InvalidInput { .. }),
                    "{error}"
                );
                assert!(error.to_string().contains(&expected), "{error}");
            }
        }

        // Both dates now map to the same version. Check the end before
        // short-circuiting the apparent empty range.
        let start = ds
            .delta()
            .with_begin_date(date(11))
            .with_expected_begin_version(retained);
        let shortened = start
            .clone()
            .with_end_date(date(30))
            .with_expected_end_version(3)
            .build()
            .unwrap();
        let error = shortened.list_transactions().await.unwrap_err();
        assert!(
            error.to_string().contains(&format!(
                "end date resolved to version {retained}, expected 3"
            )),
            "{error}"
        );

        // Retained endpoints don't require intermediate transaction history.
        let valid = start
            .with_end_date(date(50))
            .with_expected_end_version(5)
            .build()
            .unwrap();
        assert_eq!(valid.change_counts().await.unwrap().inserted, 5 - retained);
    }

    #[tokio::test]
    async fn test_open_ended_date_delta_reads_other_writers_rows() {
        MockClock::set_system_time(std::time::Duration::from_secs(10));
        let dir = lance_core::utils::tempfile::TempStrDir::default();
        let original = write_dataset_temp(&dir, 0, 1, 1, "v1", true, false).await;
        assert_eq!(original.version().version, 1);

        MockClock::set_system_time(std::time::Duration::from_secs(20));
        let begin_ts = chrono::DateTime::<chrono::Utc>::from_timestamp(15, 0).unwrap();
        let writer = write_dataset_temp(&dir, 100, 1, 1, "v2", true, true).await;
        assert_eq!(writer.version().version, 2);
        assert_eq!(original.version().version, 1);

        let delta = original
            .delta()
            .with_begin_date(begin_ts)
            .with_expected_begin_version(1)
            .build()
            .unwrap();
        assert_eq!(delta.list_transactions().await.unwrap().len(), 1);
        let batch = collect_stream(delta.get_upserted_rows().await.unwrap()).await;
        let keys = batch["key"].as_primitive::<Int32Type>().values().to_vec();
        assert_eq!(keys, vec![100]);
    }
}
