// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Filtered reads under a session read memory budget: the read units a
//! scan's partitions share, and the streams that admit them before reading.

use std::panic::AssertUnwindSafe;

use super::*;

/// Rows sampled to estimate what a row-stream read loads per row.
const SAMPLED_ROWS: u64 = 64;

pub(super) type FragmentUnit = (Arc<OpenedFragmentRead>, ReadUnit);
pub(super) type FragmentUnitStream = BoxStream<'static, Result<FragmentUnit>>;

/// The units of a budgeted read, which its partitions take from a bounded
/// channel, so a partition whose consumer stops polling holds no lock the
/// others need.
pub(super) struct SharedUnits {
    units: async_channel::Receiver<Result<FragmentUnit>>,
    /// Shared with every partition's stream, which may outlive the plan.
    producer: Arc<SpawnedTask<()>>,
    scan_budget: ScanBudget,
    /// Units each partition reads ahead: the scan's read-ahead split among
    /// its partitions.
    readahead: usize,
}

impl SharedUnits {
    fn new(
        mut units: FragmentUnitStream,
        readahead: usize,
        partitions: usize,
        scan_budget: ScanBudget,
    ) -> Self {
        let (sender, receiver) = async_channel::bounded(readahead.max(1));
        let producer = SpawnedTask::spawn(capture_compute_concurrency(async move {
            loop {
                // A panic would otherwise close the channel, which partitions
                // take as the end of the read.
                let (unit, last) = match AssertUnwindSafe(units.next()).catch_unwind().await {
                    Ok(Some(unit)) => (unit, false),
                    Ok(None) => return,
                    Err(_) => (
                        Err(Error::internal("producing read units panicked".to_string())),
                        true,
                    ),
                };
                if sender.send(unit).await.is_err() || last {
                    return;
                }
            }
        }));
        Self {
            units: receiver,
            producer: Arc::new(producer),
            scan_budget,
            readahead: readahead.div_ceil(partitions.max(1)),
        }
    }
}

impl FilteredReadStream {
    /// The read's tasks under a read memory limit. With several partitions, the
    /// partitions take the units from the returned [`SharedUnits`] instead
    /// and the task stream is empty.
    pub(super) fn budgeted_streams(
        opener: FragmentOpener,
        scoped_fragments: Vec<ScopedFragmentRead>,
        readahead: usize,
        threading_mode: FilteredReadThreadingMode,
        scan_budget: ScanBudget,
    ) -> (
        BoxStream<'static, Result<MaterializedReadBatchesFut>>,
        Option<SharedUnits>,
    ) {
        if scan_budget.is_whole_read() {
            let tasks =
                Self::budgeted_whole_read_stream(opener, scoped_fragments, readahead, scan_budget);
            return (tasks, None);
        }
        let units =
            Self::budgeted_unit_stream(opener, scoped_fragments, readahead, scan_budget.clone());
        match threading_mode {
            FilteredReadThreadingMode::OnePartitionMultipleThreads(_) => (
                Self::budgeted_task_stream(units, readahead, scan_budget),
                None,
            ),
            FilteredReadThreadingMode::MultiplePartitions(partitions) => {
                let shared = SharedUnits::new(units, readahead, partitions, scan_budget);
                (futures::stream::empty().boxed(), Some(shared))
            }
        }
    }

    /// Opens the fragments and splits each one's ranges into units of about
    /// one of `scan`'s units of memory.
    fn budgeted_unit_stream(
        opener: FragmentOpener,
        scoped_fragments: Vec<ScopedFragmentRead>,
        readahead: usize,
        scan: ScanBudget,
    ) -> FragmentUnitStream {
        futures::stream::iter(scoped_fragments)
            .map(move |scoped_fragment| {
                let scan = scan.clone();
                let opener = opener.clone();
                SpawnedTask::spawn(capture_compute_concurrency(
                    async move {
                        let fragment = opener.open(scoped_fragment).await?;
                        let units = fragment.plan_units(&scan).await?;
                        Ok::<_, Error>(futures::stream::iter(
                            units
                                .into_iter()
                                .map(move |unit| Ok((fragment.clone(), unit))),
                        ))
                    }
                    .in_current_span(),
                ))
                .map(|thread_result| thread_result.unwrap())
            })
            .buffered(readahead)
            .try_flatten()
            .boxed()
    }

    /// Reads a unit once the budget admits it, in its own task so units are
    /// set up in parallel.
    fn read_budgeted_unit(
        admission: UnitAdmission,
        unit: Result<FragmentUnit>,
    ) -> impl Future<Output = Result<BoxStream<'static, Result<MaterializedReadBatchesFut>>>> {
        let read = async move {
            let (fragment, mut unit) = unit?;
            if fragment.reached_soft_limit() {
                return Ok::<_, Error>(futures::stream::empty().boxed());
            }
            let unit_reservation = admission.reserve_unit(&mut unit).await;
            // The limit may have been reached while the unit waited.
            if fragment.reached_soft_limit() {
                return Ok(futures::stream::empty().boxed());
            }
            fragment
                .read_ranges(unit.ranges, Some(unit_reservation))
                .await
        };
        SpawnedTask::spawn(capture_compute_concurrency(read.in_current_span()))
            .map(|thread_result| thread_result.unwrap())
    }

    /// Reads the units with up to `readahead` of them admitted ahead, taking
    /// admissions in the order the scan consumes the units.
    fn budgeted_task_stream(
        units: FragmentUnitStream,
        readahead: usize,
        scan_budget: ScanBudget,
    ) -> BoxStream<'static, Result<MaterializedReadBatchesFut>> {
        Self::split_units(units, scan_budget.clone())
            .map(move |unit| Self::read_budgeted_unit(scan_budget.admission(), unit))
            .buffered(readahead)
            .try_flatten()
            .boxed()
    }

    /// A reader's units split again in its order; see [`UnitSplitter`].
    fn split_units(units: FragmentUnitStream, scan: ScanBudget) -> FragmentUnitStream {
        units
            .map_ok(move |(fragment, unit)| {
                let scan = scan.clone();
                let splitter = fragment.unit_splitter(unit);
                futures::stream::try_unfold(splitter, move |mut splitter| {
                    let fragment = fragment.clone();
                    let scan = scan.clone();
                    async move {
                        let unit = fragment.next_unit(&mut splitter, &scan).await?;
                        Ok(unit.map(|unit| ((fragment, unit), splitter)))
                    }
                })
            })
            .try_flatten()
            .boxed()
    }

    /// One partition's tasks from the shared units, admitted with its own
    /// reader since partitions are consumed independently.
    pub(super) fn partition_task_stream(
        shared: &SharedUnits,
    ) -> BoxStream<'static, Result<MaterializedReadBatchesFut>> {
        let scan_budget = shared.scan_budget.sibling();
        let units = (shared.units.clone(), shared.producer.clone());
        let units = futures::stream::unfold(units, |(units, producer)| async move {
            let unit = units.recv().await.ok()?;
            Some((unit, (units, producer)))
        })
        .boxed();
        Self::split_units(units, scan_budget.clone())
            .map(move |unit| Self::read_budgeted_unit(scan_budget.admission(), unit))
            .buffered(shared.readahead.max(1))
            .try_flatten()
            .boxed()
    }

    /// Reads the fragments under one reservation for the whole read, taken
    /// before any of their pages are requested.
    fn budgeted_whole_read_stream(
        opener: FragmentOpener,
        scoped_fragments: Vec<ScopedFragmentRead>,
        readahead: usize,
        scan_budget: ScanBudget,
    ) -> BoxStream<'static, Result<MaterializedReadBatchesFut>> {
        let admission = scan_budget.admission();
        futures::stream::once(async move {
            let fragments: Vec<Arc<OpenedFragmentRead>> = futures::stream::iter(scoped_fragments)
                .map(|scoped_fragment| opener.open(scoped_fragment))
                .buffered(readahead)
                .try_collect()
                .await?;
            let (mut rows, mut estimate) = (0, ReadEstimate::default());
            for fragment in &fragments {
                let (fragment_rows, fragment_estimate) = fragment.estimate_all().await?;
                rows += fragment_rows;
                estimate = estimate + fragment_estimate;
            }
            let unit_reservation = admission.reserve(rows, estimate).await;
            let reads = futures::future::try_join_all(
                fragments
                    .iter()
                    .map(|fragment| fragment.read_all(Some(unit_reservation.clone()))),
            )
            .await?;
            Ok::<_, Error>(futures::stream::iter(reads).flatten())
        })
        .try_flatten()
        .boxed()
    }
}

impl RowStreamRead {
    /// Under a read memory limit, the rows per batch that keep one batch's
    /// read to about one unit, estimated from single rows spread over the
    /// first fragment. Falls back to `batch_rows`, with a debug log, if the
    /// estimate fails.
    pub(super) async fn budgeted_batch_rows(&self, batch_rows: usize) -> usize {
        let Some(scan_budget) = &self.scan_budget else {
            return batch_rows;
        };
        if batch_rows == 0 {
            return batch_rows;
        }
        let Some((fragment, physical_rows)) =
            self.dataset
                .get_fragments()
                .into_iter()
                .find_map(|fragment| {
                    let rows = fragment.metadata().physical_rows.unwrap_or(0) as u64;
                    (rows > 0).then_some((fragment, rows))
                })
        else {
            return batch_rows;
        };
        let schema = crate::dataset::blob::blob_v2_descriptor_schema(
            &self.source.read_options.projection.to_bare_schema(),
        );
        let reader = match fragment.open(&schema, FragReadConfig::default()).await {
            Ok(reader) => reader,
            Err(err) => {
                log::debug!("Row-stream batch sizing kept {batch_rows} rows: {err}");
                return batch_rows;
            }
        };
        let step = (physical_rows / SAMPLED_ROWS).max(1);
        let sample: Vec<Range<u64>> = (0..physical_rows)
            .step_by(step as usize)
            .map(|row| row..row + 1)
            .collect();
        let rows = sample.len() as u64;
        let estimate = match reader.estimate_read(sample.into()).await {
            Ok(estimate) => estimate,
            Err(err) => {
                log::debug!("Row-stream batch sizing kept {batch_rows} rows: {err}");
                return batch_rows;
            }
        };
        let memory_per_row = (scan_budget.memory(estimate, rows) / rows as f64).max(1.0);
        (scan_budget.unit_bytes() as f64 / memory_per_row).clamp(1.0, batch_rows as f64) as usize
    }
}
