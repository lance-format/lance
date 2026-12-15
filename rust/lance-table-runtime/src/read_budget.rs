// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Reading fragments under a session's read memory budget.
//!
//! A budgeted scan splits each fragment's ranges into units and reserves a
//! unit's pages and decoded size before requesting the pages. Each output
//! batch takes its share of that reservation until the scan emits it; the
//! rest is released once the unit is decoded. Units are admitted in the
//! order the scan consumes them.
//!
//! Page metadata gives the decoded size of fixed-width pages. Complete-file
//! measurements and caller hints can size the other pages' first reservation.
//! Each reader still starts with a probe for those pages, then the scan sizes
//! units from decoded batches, per byte read and per row.

use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use arrow_array::RecordBatch;
use arrow_schema::DataType;
use datafusion_execution::memory_pool::MemoryReservation;
use lance_core::datatypes::{Field, Schema};
use lance_core::utils::io_stats::IoStatsRecorder;
use lance_core::{Error, Result, utils::memory::MemoryReserver};
use lance_datafusion_exec::resources::{
    DataFusionMemoryReserver, flat_batch_allowance, retain_batch_backing,
};
use lance_encoding::decoder::DecodeResources;
use lance_file::reader::{ReadEstimate, ReadEstimates};
use lance_io::read_budget::{Admission, BudgetReader, Reservation};

use crate::FragmentReader;

/// How far one smaller batch moves a scan's learned decoded size toward its
/// own. A larger batch replaces it at once, since under-reserving can overrun
/// the limit.
const DECODED_FALL_WEIGHT: f64 = 0.25;

/// Decoded bytes per byte on disk a scan assumes for pages whose decoded size
/// the metadata does not give, until it has decoded a batch. Compressed pages
/// decode to a few times their size on disk.
const UNMEASURED_DECODED_PER_RAW: f64 = 4.0;

/// Rows in the unit a reader measures first when its decoded size is unknown.
/// It is admitted on the assumed ratio, so it is kept small: data that decodes
/// to far more than its size on disk passes the limit by only those rows.
pub const PROBE_UNIT_ROWS: u64 = 128;

/// A reader's first unit of unknown decoded size is measured whole, not cut
/// to [`PROBE_UNIT_ROWS`], when its expected memory is this many times under
/// the unit target: decoding to that many times the assumed ratio still keeps
/// it within one unit, and a short scan is spared a second round of requests.
const WHOLE_PROBE_HEADROOM: f64 = 16.0;

/// Identity of the projected field whose Arrow bytes a width describes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct WidthProjection {
    /// Physical field IDs in projection order, including the root.
    pub(crate) field_ids: Vec<i32>,
    pub(crate) layout: DataType,
}

impl WidthProjection {
    pub(crate) fn new(field: &Field) -> Self {
        fn append_ids(field: &Field, ids: &mut Vec<i32>) {
            ids.push(field.id);
            for child in &field.children {
                append_ids(child, ids);
            }
        }

        let mut field_ids = Vec::new();
        append_ids(field, &mut field_ids);
        Self {
            field_ids,
            layout: field.data_type(),
        }
    }
}

/// Estimates of Arrow bytes per row for top-level fields of one dataset.
///
/// A read budget uses these estimates before it has decode feedback, where
/// page metadata leaves the size unknown and the file has no measured width.
/// A hint matches the ordered field IDs and Arrow layout of the supplied field.
#[derive(Clone, Debug, Default)]
pub struct DecodedColumnWidths(BTreeMap<i32, (WidthProjection, f64)>);

impl DecodedColumnWidths {
    /// Supply or replace an estimate for a projected field of this dataset.
    /// `bytes_per_row` must be finite and positive.
    ///
    /// ```
    /// # use lance_core::{Result, datatypes::Field};
    /// # use lance_table_runtime::read_budget::DecodedColumnWidths;
    /// # fn example(field: &Field) -> Result<()> {
    /// let mut widths = DecodedColumnWidths::default();
    /// widths.insert(field, 1024.0)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn insert(&mut self, field: &Field, bytes_per_row: f64) -> Result<()> {
        if !bytes_per_row.is_finite() || bytes_per_row <= 0.0 || bytes_per_row >= u64::MAX as f64 {
            return Err(Error::invalid_input(format!(
                "Decoded width for field '{}' must be positive and fit in u64 bytes per row, got {bytes_per_row}",
                field.name
            )));
        }
        self.insert_projection(WidthProjection::new(field), bytes_per_row);
        Ok(())
    }

    pub(crate) fn insert_projection(&mut self, projection: WidthProjection, bytes_per_row: f64) {
        self.0
            .insert(projection.field_ids[0], (projection, bytes_per_row));
    }

    /// Returns true when no fields have a width.
    ///
    /// ```
    /// # use lance_table_runtime::read_budget::DecodedColumnWidths;
    /// assert!(DecodedColumnWidths::default().is_empty());
    /// ```
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Returns the bytes per row for this exact field projection, if known.
    ///
    /// ```
    /// # use lance_core::{Result, datatypes::Field};
    /// # use lance_table_runtime::read_budget::DecodedColumnWidths;
    /// # fn example(field: &Field) -> Result<()> {
    /// let mut widths = DecodedColumnWidths::default();
    /// assert_eq!(widths.get(field), None);
    /// widths.insert(field, 128.0)?;
    /// assert_eq!(widths.get(field), Some(128.0));
    /// # Ok(())
    /// # }
    /// ```
    pub fn get(&self, field: &Field) -> Option<f64> {
        let (projection, width) = self.0.get(&field.id)?;
        (*projection == WidthProjection::new(field)).then_some(*width)
    }

    pub(crate) fn for_projection(&self, schema: &Schema) -> BTreeMap<i32, f64> {
        schema
            .fields
            .iter()
            .filter_map(|field| self.get(field).map(|width| (field.id, width)))
            .collect()
    }
}

/// Ranges of one fragment that a budgeted scan admits and reads together.
pub struct ReadUnit {
    pub ranges: Vec<Range<u64>>,
    pub estimate: ReadEstimate,
    with_widths: Option<ReadEstimate>,
    /// Set if this is the unit its reader's start gate let through to be
    /// measured.
    probe: Option<GateProbe>,
}

impl ReadUnit {
    pub fn new(ranges: Vec<Range<u64>>, estimate: ReadEstimate) -> Self {
        Self::with_estimates(ranges, estimate.into(), None)
    }

    fn with_estimates(
        ranges: Vec<Range<u64>>,
        estimates: ReadEstimates,
        probe: Option<GateProbe>,
    ) -> Self {
        Self {
            ranges,
            estimate: estimates.baseline,
            with_widths: estimates.with_widths,
            probe,
        }
    }

    fn estimates(&self) -> ReadEstimates {
        ReadEstimates {
            baseline: self.estimate,
            with_widths: self.with_widths,
        }
    }

    pub fn rows(&self) -> u64 {
        range_rows(&self.ranges)
    }
}

/// The rows, or bytes, that `ranges` cover.
pub fn range_rows(ranges: &[Range<u64>]) -> u64 {
    ranges.iter().map(|range| range.end - range.start).sum()
}

/// Takes the first `rows` rows of sorted `ranges` off its front.
fn take_rows(ranges: &mut VecDeque<Range<u64>>, mut rows: u64) -> Vec<Range<u64>> {
    let mut taken = Vec::new();
    while rows > 0
        && let Some(range) = ranges.front_mut()
    {
        let end = range.end.min(range.start + rows);
        if end > range.start {
            taken.push(range.start..end);
            rows -= end - range.start;
        }
        range.start = end;
        if range.is_empty() {
            ranges.pop_front();
        }
    }
    taken
}

/// The rows of a unit for `rows` rows expected to take `memory` bytes, assuming
/// each row takes an even share.
fn rows_per_unit_for_memory(rows: u64, memory: f64, batch_size: u64, unit_bytes: u64) -> u64 {
    let units = (memory / unit_bytes as f64).ceil();
    let rows_per_unit = rows.div_ceil((units as u64).max(1));
    // Whole batches avoid short batches at unit ends, but a unit smaller than
    // one batch is decoded as its own smaller batch rather than rounded up past
    // the target.
    if rows_per_unit >= batch_size {
        rows_per_unit.next_multiple_of(batch_size)
    } else {
        rows_per_unit
    }
}

/// The rows of a unit of about one of `scan`'s units of memory, for a read of
/// `rows` rows loading `estimate`, assuming each row takes an even share.
fn rows_per_unit(rows: u64, estimate: ReadEstimates, batch_size: u64, scan: &ScanBudget) -> u64 {
    rows_per_unit_for_memory(
        rows,
        scan.memory(estimate, rows),
        batch_size,
        scan.unit_bytes(),
    )
}

/// Splits sorted `ranges` of `reader` into units of about one of `scan`'s
/// units of memory each, with what the scan has learned so far.
///
/// Before the scan has measured a batch of unknown decoded size, units are
/// planned with the 1× decoded lower bound (`bytes + decoded_bytes`) rather
/// than the assumed 4× ratio, so uncompressed wide-column fragments are not
/// permanently over-split ahead of [`UnitSplitter`]'s conservative probe.
pub async fn plan_units(
    reader: &FragmentReader,
    ranges: &[Range<u64>],
    batch_size: u32,
    scan: &ScanBudget,
) -> Result<Vec<ReadUnit>> {
    let estimates = scan.estimate_read(reader, ranges.to_vec().into()).await?;
    let rows = range_rows(ranges);
    let baseline = estimates.baseline;
    let planning_memory = if !scan.is_measured() && baseline.unknown_bytes > 0 {
        baseline.bytes as f64 + baseline.decoded_bytes as f64
    } else {
        scan.memory(baseline, rows)
    };
    let rows_per_unit = rows_per_unit_for_memory(
        rows,
        planning_memory,
        (batch_size as u64).max(1),
        scan.unit_bytes(),
    );
    if rows_per_unit >= rows {
        return Ok(vec![ReadUnit::with_estimates(
            ranges.to_vec(),
            estimates,
            None,
        )]);
    }
    let mut remaining = VecDeque::from(ranges.to_vec());
    let mut units = Vec::new();
    while !remaining.is_empty() {
        units.push(take_rows(&mut remaining, rows_per_unit));
    }
    futures::future::try_join_all(units.into_iter().map(|ranges| async move {
        let estimates = scan.estimate_read(reader, ranges.clone().into()).await?;
        Ok(ReadUnit::with_estimates(ranges, estimates, None))
    }))
    .await
}

/// Splits a reader's planned units again, in the order it admits them, once
/// the scan has learned how large their data decodes.
///
/// Units are planned ahead with an assumed ratio for data of unknown decoded
/// size. A reader's first such unit is measured: cut down to a few rows
/// first, unless it is small already. Its next ones wait until one is
/// measured (or dropped) and are then split to the target with the learned
/// ratio.
pub struct UnitSplitter {
    remaining: VecDeque<Range<u64>>,
    remaining_rows: u64,
    rows: u64,
    estimates: ReadEstimates,
    batch_size: u64,
}

impl UnitSplitter {
    pub fn new(unit: ReadUnit, batch_size: u32) -> Self {
        let rows = unit.rows();
        let estimates = unit.estimates();
        Self {
            remaining: unit.ranges.into(),
            remaining_rows: rows,
            rows,
            estimates,
            batch_size: (batch_size as u64).max(1),
        }
    }

    /// The next unit, or `None` once every row is in a unit.
    pub async fn next_unit(
        &mut self,
        reader: &FragmentReader,
        scan: &ScanBudget,
    ) -> Result<Option<ReadUnit>> {
        if self.remaining_rows == 0 {
            return Ok(None);
        }
        let mut probe = None;
        if self.estimates.baseline.unknown_bytes > 0 {
            probe = scan.probe_or_wait().await;
        }
        let conservative = rows_per_unit(self.rows, self.estimates, self.batch_size, scan);
        let rows = if probe.is_some() && scan.should_cut_probe(self.estimates, self.rows) {
            scan.mark_probe_cut();
            PROBE_UNIT_ROWS.min(conservative)
        } else {
            conservative
        }
        .min(self.remaining_rows);
        // A hard reservation is transferred to exactly one decoded batch.
        let rows = match &scan.resources {
            Some(resources) => rows.min(resources.batch_size as u64),
            None => rows,
        };
        let ranges = take_rows(&mut self.remaining, rows);
        self.remaining_rows -= rows;
        let estimates = if rows == self.rows {
            self.estimates
        } else {
            scan.estimate_read(reader, ranges.clone().into()).await?
        };
        Ok(Some(ReadUnit::with_estimates(ranges, estimates, probe)))
    }
}

/// Where a reader adds the time it waited for the budget, such as a query's
/// metrics. Does nothing when empty.
#[derive(Clone, Default)]
pub struct WaitTime(Option<Arc<dyn Fn(std::time::Duration) + Send + Sync>>);

impl WaitTime {
    pub fn new(record: impl Fn(std::time::Duration) + Send + Sync + 'static) -> Self {
        Self(Some(Arc::new(record)))
    }

    fn timer(&self) -> WaitTimer<'_> {
        WaitTimer {
            wait_time: self,
            started: std::time::Instant::now(),
        }
    }
}

struct WaitTimer<'a> {
    wait_time: &'a WaitTime,
    started: std::time::Instant,
}

impl Drop for WaitTimer<'_> {
    fn drop(&mut self) {
        if let Some(record) = &self.wait_time.0 {
            record(self.started.elapsed());
        }
    }
}

/// How large a scan's data decodes, learned from its decoded batches: per
/// byte read for the bytes whose decoded size the metadata does not give, and
/// per row.
struct DecodedRatio {
    /// NaN until a batch has been decoded.
    decoded_per_raw: AtomicU64,
    /// Decoded bytes per row; NaN until a batch has been decoded. A small
    /// read loads whole chunks and dictionaries, so its decoded size per byte
    /// read understates a larger read's; its size per row does not.
    decoded_per_row: AtomicU64,
    /// Encoded input bytes per row; NaN until observed.
    requested_per_row: AtomicU64,
    /// Whether a batch with bytes of unknown decoded size has been measured.
    measured: AtomicBool,
}

impl DecodedRatio {
    fn new() -> Self {
        Self {
            decoded_per_raw: AtomicU64::new(f64::NAN.to_bits()),
            decoded_per_row: AtomicU64::new(f64::NAN.to_bits()),
            requested_per_row: AtomicU64::new(f64::NAN.to_bits()),
            measured: AtomicBool::new(false),
        }
    }

    fn measured(&self) -> bool {
        self.measured.load(Ordering::Acquire)
    }

    fn learned(&self) -> Option<f64> {
        let ratio = f64::from_bits(self.decoded_per_raw.load(Ordering::Relaxed));
        (!ratio.is_nan()).then_some(ratio)
    }

    fn decoded_per_row(&self) -> Option<f64> {
        let bytes = f64::from_bits(self.decoded_per_row.load(Ordering::Relaxed));
        (!bytes.is_nan()).then_some(bytes)
    }

    fn requested_per_row(&self) -> Option<f64> {
        let bytes = f64::from_bits(self.requested_per_row.load(Ordering::Relaxed));
        (!bytes.is_nan()).then_some(bytes)
    }

    fn learn_requested(&self, per_row: f64) {
        rise_at_once_fall_slowly(&self.requested_per_row, per_row);
    }

    fn per_raw(&self) -> f64 {
        self.learned().unwrap_or(UNMEASURED_DECODED_PER_RAW)
    }

    /// What `rows` loading `estimate` decode to: the metadata's figure where
    /// it knows and the learned or assumed ratio for the rest, or the learned
    /// size per row if that is more.
    fn expected(&self, estimate: ReadEstimate, rows: u64) -> f64 {
        let per_raw =
            estimate.known_decoded_bytes() as f64 + estimate.unknown_bytes as f64 * self.per_raw();
        let per_row = f64::from_bits(self.decoded_per_row.load(Ordering::Relaxed));
        if per_row.is_nan() {
            per_raw
        } else {
            per_raw.max(rows as f64 * per_row)
        }
    }

    /// What to reserve for `estimate`'s decoded data. Until a batch is
    /// decoded, the assumed ratio may raise it only up to `unit_bytes` in
    /// all, so a read larger than one unit, such as a take's whole batch,
    /// does not reserve several times its size.
    fn decoded(&self, estimate: ReadEstimate, rows: u64, unit_bytes: u64) -> u64 {
        if self.learned().is_some() {
            return self.expected(estimate, rows).round() as u64;
        }
        let known = estimate.known_decoded_bytes() as f64;
        let unknown = estimate.unknown_bytes as f64;
        let room = unit_bytes as f64 - estimate.bytes as f64 - known;
        (known
            + (unknown * UNMEASURED_DECODED_PER_RAW)
                .min(room)
                .max(unknown)) as u64
    }

    fn learn(&self, per_raw: f64, per_row: f64) {
        rise_at_once_fall_slowly(&self.decoded_per_raw, per_raw);
        rise_at_once_fall_slowly(&self.decoded_per_row, per_row);
    }
}

/// Moves the ratio in `cell` toward `observed`: at once when it is larger,
/// since under-reserving can overrun the limit, and slowly when smaller.
fn rise_at_once_fall_slowly(cell: &AtomicU64, observed: f64) {
    let _ = cell.try_update(Ordering::Relaxed, Ordering::Relaxed, |bits| {
        let current = f64::from_bits(bits);
        let next = if current.is_nan() || observed >= current {
            observed
        } else {
            current + (observed - current) * DECODED_FALL_WEIGHT
        };
        Some(next.to_bits())
    });
}

/// Holds back a reader's units of unknown decoded size while one of them is
/// being measured, until the scan has measured one.
///
/// Before then a unit reserves an assumed ratio, and data that decodes to many
/// times its size on disk, such as compressed text, would let the reader admit
/// far more than the limit at once. The gate is checked only in the reader's
/// line, so the unit being measured is always ahead of the units it holds
/// back, and its consumer reads it first.
#[derive(Debug, Default)]
struct StartGate {
    probing: AtomicBool,
    /// Wakes a [`UnitSplitter`] waiting for the probe.
    opened: tokio::sync::Notify,
    /// Whether the reader has cut a unit down to measure it. It does so once:
    /// a unit whose rows are all deleted measures nothing, and cutting every
    /// unit after it would read the fragment a few rows at a time.
    probe_cut: AtomicBool,
}

impl StartGate {
    /// Lets the caller's unit through to be measured, unless another unit
    /// already is.
    fn try_probe(self: &Arc<Self>, reader: &BudgetReader) -> Option<GateProbe> {
        self.probing
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
            .then(|| GateProbe {
                gate: self.clone(),
                reader: reader.clone(),
            })
    }

    /// Lets the caller's unit through to be measured, or waits until the scan
    /// has measured one and returns `None`.
    async fn probe_or_wait(
        self: &Arc<Self>,
        reader: &BudgetReader,
        decoded: &DecodedRatio,
    ) -> Option<GateProbe> {
        loop {
            let opened = self.opened.notified();
            tokio::pin!(opened);
            opened.as_mut().enable();
            if decoded.measured() {
                return None;
            }
            if let Some(probe) = self.try_probe(reader) {
                return Some(probe);
            }
            opened.await;
        }
    }
}

/// The unit the scan's start gate let through to be measured. Opens the gate
/// for the reader's next unit when dropped: once measured, or if the unit is
/// dropped first.
#[derive(Debug)]
pub struct GateProbe {
    gate: Arc<StartGate>,
    reader: BudgetReader,
}

impl Drop for GateProbe {
    fn drop(&mut self) {
        self.gate.probing.store(false, Ordering::Release);
        self.gate.opened.notify_waiters();
        self.reader.wake();
    }
}

/// One scan's use of the read memory budget. A clone is the same reader;
/// another independently consumed stream takes a [`Self::sibling`].
/// The operation's DataFusion pool and the batch shape it accounts.
#[derive(Clone)]
struct AccountedScan {
    pool: Arc<DataFusionMemoryReserver>,
    schema: arrow_schema::SchemaRef,
    batch_size: usize,
}

#[derive(Clone)]
pub struct ScanBudget {
    resources: Option<AccountedScan>,
    reader: BudgetReader,
    whole_read: bool,
    decoded_widths: Option<Arc<DecodedColumnWidths>>,
    decoded: Arc<DecodedRatio>,
    gate: Arc<StartGate>,
    /// Where the scan's reads add the time they waited for the budget.
    wait_time: WaitTime,
}

impl ScanBudget {
    pub fn new(reader: BudgetReader, wait_time: WaitTime) -> Self {
        Self {
            resources: None,
            reader,
            whole_read: false,
            decoded_widths: None,
            decoded: Arc::new(DecodedRatio::new()),
            gate: Arc::default(),
            wait_time,
        }
    }

    /// A budget that reserves a whole read at once: its consumer collects all
    /// of the read before using any, so reserving it in units would make it
    /// wait for itself.
    pub fn whole_read(reader: BudgetReader, wait_time: WaitTime) -> Self {
        Self {
            whole_read: true,
            ..Self::new(reader, wait_time)
        }
    }

    /// Account decoded backing in the operation's hard DataFusion pool.
    pub fn with_resources(
        mut self,
        pool: Arc<DataFusionMemoryReserver>,
        schema: arrow_schema::SchemaRef,
        batch_size: usize,
    ) -> Result<Self> {
        flat_batch_allowance(&schema, 0)?;
        if batch_size == 0 {
            return Err(Error::invalid_input(
                "accounted scan batch_size must be greater than zero",
            ));
        }
        self.resources = Some(AccountedScan {
            pool,
            schema,
            batch_size,
        });
        Ok(self)
    }

    /// The operation's hard pool, when this scan accounts decoded backing.
    pub fn memory_reserver(&self) -> Option<Arc<dyn MemoryReserver>> {
        self.resources
            .as_ref()
            .map(|resources| resources.pool.clone() as _)
    }

    /// The scan's budget for another independently consumed stream, such as a
    /// partition. It shares what the scan learns about decoded sizes.
    pub fn sibling(&self) -> Self {
        Self {
            resources: self.resources.clone(),
            reader: self.reader.sibling(),
            whole_read: self.whole_read,
            decoded_widths: self.decoded_widths.clone(),
            decoded: self.decoded.clone(),
            gate: Arc::default(),
            wait_time: self.wait_time.clone(),
        }
    }

    /// Supply caller widths for initial reservations of this scan's readers.
    #[doc(hidden)]
    pub fn with_decoded_column_widths(mut self, widths: Option<Arc<DecodedColumnWidths>>) -> Self {
        self.decoded_widths = widths;
        self
    }

    /// Combine this scan's width information with the fragment's read estimate.
    #[doc(hidden)]
    pub async fn estimate_read(
        &self,
        reader: &FragmentReader,
        ranges: Arc<[Range<u64>]>,
    ) -> Result<ReadEstimates> {
        let widths = self
            .decoded_widths
            .as_deref()
            .filter(|_| !self.is_measured());
        reader
            .estimate_read_with_decoded_widths(ranges, widths)
            .await
    }

    pub fn is_whole_read(&self) -> bool {
        self.whole_read
    }

    /// Charges memory the scan adds after reading, such as copies of
    /// repeated rows, without waiting.
    pub fn charge(&self, bytes: u64) -> Reservation {
        self.reader.charge(bytes)
    }

    /// A reader for blob payloads the scan reads after their descriptors.
    pub fn payload_reader(&self) -> BudgetReader {
        self.reader.sibling()
    }

    /// The memory, pages plus decoded data, that the scan's units aim for.
    pub fn unit_bytes(&self) -> u64 {
        self.reader.unit_bytes()
    }

    /// The memory a read of `rows` loading `estimate` is expected to take:
    /// its pages and their decoded data.
    pub fn memory(&self, estimates: impl Into<ReadEstimates>, rows: u64) -> f64 {
        let estimates = estimates.into();
        estimates.baseline.bytes as f64 + self.decoded_expected(estimates, rows)
    }

    /// Expected decoded bytes for splitting a read of `rows`. An initial width
    /// can shrink a probe, while the metadata baseline bounds the probe even
    /// when a file mean underestimates the selected rows.
    pub fn decoded_expected(&self, estimates: impl Into<ReadEstimates>, rows: u64) -> f64 {
        let estimates = estimates.into();
        let baseline = self.decoded.expected(estimates.baseline, rows);
        if let Some(with_widths) = estimates.with_widths
            && !self.is_measured()
        {
            baseline.max(self.decoded.expected(with_widths, rows))
        } else {
            baseline
        }
    }

    /// Whether the scan has measured a batch of unknown decoded size.
    pub fn is_measured(&self) -> bool {
        self.decoded.measured()
    }

    /// Learned decoded bytes per row, once a batch has been observed.
    pub fn decoded_per_row(&self) -> Option<f64> {
        self.decoded.decoded_per_row()
    }

    /// Learned encoded input bytes per row, once a batch has been observed.
    pub fn requested_per_row(&self) -> Option<f64> {
        self.decoded.requested_per_row()
    }

    /// Whether a reader's first unmeasured probe of `rows` loading `estimate`
    /// should be cut down to [`PROBE_UNIT_ROWS`], without consuming the
    /// one-shot probe-cut flag.
    pub fn should_cut_probe(&self, estimate: impl Into<ReadEstimates>, rows: u64) -> bool {
        let small = self.memory(estimate, rows) * WHOLE_PROBE_HEADROOM <= self.unit_bytes() as f64;
        !small && !self.gate.probe_cut.load(Ordering::Relaxed)
    }

    /// Records that the reader has cut a live unmeasured probe unit.
    pub fn mark_probe_cut(&self) {
        self.gate.probe_cut.store(true, Ordering::Relaxed);
    }

    /// Lets the caller's unit through to be measured, or waits until the scan
    /// has measured one and returns `None`. The wait counts as waiting for
    /// the budget.
    pub async fn probe_or_wait(&self) -> Option<GateProbe> {
        let _waiting = self.wait_time.timer();
        self.gate.probe_or_wait(&self.reader, &self.decoded).await
    }

    /// The next unit's place in line. Call in the order the scan consumes
    /// its units.
    pub fn admission(&self) -> UnitAdmission {
        UnitAdmission {
            admission: self.reader.admission(),
            scan: self.clone(),
        }
    }
}

pub struct UnitAdmission {
    admission: Admission,
    scan: ScanBudget,
}

impl UnitAdmission {
    /// Waits until `rows` loading `estimate` may be read and reserves their
    /// pages and decoded data, which are in memory at once.
    pub async fn reserve(
        self,
        rows: u64,
        estimates: impl Into<ReadEstimates>,
    ) -> Result<Arc<UnitReservation>> {
        self.reserve_with_probe(rows, estimates, None).await
    }

    /// Reserves `unit`, which may be the unit its reader's gate let through.
    pub async fn reserve_unit(self, unit: &mut ReadUnit) -> Result<Arc<UnitReservation>> {
        self.reserve_with_probe(unit.rows(), unit.estimates(), unit.probe.take())
            .await
    }

    pub async fn reserve_with_probe(
        self,
        rows: u64,
        estimates: impl Into<ReadEstimates>,
        mut probe: Option<GateProbe>,
    ) -> Result<Arc<UnitReservation>> {
        let scan = self.scan;
        let estimates = estimates.into();
        let baseline = estimates.baseline;
        let mut has_unknown_at_admission = false;
        let reservation = {
            let _waiting = scan.wait_time.timer();
            let (decoded, gate, reader) = (&scan.decoded, &scan.gate, &scan.reader);
            let unit_bytes = scan.unit_bytes();
            self.admission
                .reserve_when(|| {
                    let measured = decoded.measured();
                    if baseline.unknown_bytes > 0 && !measured && probe.is_none() {
                        probe = Some(gate.try_probe(reader)?);
                    }
                    // Use feedback available at admission, including for units
                    // whose estimates were prepared before the probe decoded.
                    let estimate = if measured {
                        baseline
                    } else {
                        estimates.initial()
                    };
                    has_unknown_at_admission = estimate.unknown_bytes > 0;
                    Some(estimate.bytes + decoded.decoded(estimate, rows, unit_bytes))
                })
                .await
        };
        let hard_backing = scan
            .resources
            .as_ref()
            .map(|resources| {
                let rows = usize::try_from(rows)
                    .map_err(|_| Error::invalid_input("scan row count exceeds usize"))?;
                if rows > resources.batch_size {
                    return Err(Error::internal(format!(
                        "accounted unit rows {rows} exceed batch_size {}",
                        resources.batch_size
                    )));
                }
                let allowance = flat_batch_allowance(&resources.schema, rows)?
                    .checked_add(512)
                    .ok_or_else(|| {
                        Error::invalid_input("scan decoded backing allowance overflow")
                    })?;
                let lease = resources
                    .pool
                    .reserve_backing("strict scan decoded backing", allowance)?;
                Ok(DecodedBacking {
                    pool: resources.pool.clone(),
                    lease: Arc::new(Mutex::new(Some(lease))),
                })
            })
            .transpose()?;
        Ok(Arc::new(UnitReservation {
            hard_backing,
            reservation,
            scan,
            estimate: baseline,
            rows,
            loaded: Mutex::new(UnitLoad {
                measured: false,
                requested: 0,
                reserved_pages: baseline.bytes,
                has_unknown_at_admission,
                probe,
            }),
        }))
    }
}

struct DecodedBacking {
    pool: Arc<DataFusionMemoryReserver>,
    lease: Arc<Mutex<Option<MemoryReservation>>>,
}

/// The memory reserved for decoding one unit: its pages and decoded data,
/// released once the unit is decoded. Its output batches move their share
/// out with [`UnitReservation::charge_output`] and keep it until emitted.
///
/// The estimate splits a page's bytes evenly over its rows, so a unit whose
/// rows hold most of a page's bytes, such as the only non-null rows of a
/// mostly-null page, requests more than estimated. The unit records its
/// requests as they are submitted, before their data arrives, and grows its
/// reservation to cover them.
pub struct UnitReservation {
    hard_backing: Option<DecodedBacking>,
    reservation: Reservation,
    scan: ScanBudget,
    estimate: ReadEstimate,
    rows: u64,
    /// Held while the reservation is resized, so no batch moves its share out
    /// of a reservation that is about to be replaced.
    loaded: Mutex<UnitLoad>,
}

impl std::fmt::Debug for UnitReservation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UnitReservation")
            .field("estimate", &self.estimate)
            .field("rows", &self.rows)
            .field("loaded", &self.loaded)
            .finish()
    }
}

/// What a unit has requested and reserved for its pages so far.
#[derive(Debug)]
struct UnitLoad {
    /// Whether the first batch has resized the reservation.
    measured: bool,
    /// Encoded bytes loaded into the unit from storage or shared pages.
    requested: u64,
    /// Bytes of the reservation that are for pages: the estimate, or what was
    /// requested once that is more.
    reserved_pages: u64,
    /// Whether the admitted estimate used a raw-to-decoded ratio.
    has_unknown_at_admission: bool,
    /// Set if this is the unit its reader's start gate let through to be
    /// measured; dropped once it is.
    probe: Option<GateProbe>,
}

impl UnitReservation {
    /// Charges an output batch of the unit until the batch is dropped, taken
    /// from the unit's decoded share so it is not counted twice. Never waits.
    pub fn charge_output(&self, bytes: u64) -> Reservation {
        // Held through the split, so a request recorded meanwhile cannot
        // raise the page share after it was read.
        let loaded = self.loaded.lock().unwrap();
        self.reservation.split_off(bytes, loaded.reserved_pages)
    }

    /// The operation pool and an owner that keeps the unit's backing charge
    /// alive through a detached native decode task.
    pub fn decode_resources(&self) -> Option<DecodeResources> {
        self.hard_backing
            .as_ref()
            .map(|backing| DecodeResources::new(backing.pool.clone(), backing.lease.clone()))
    }

    /// Attach the unit's pre-admitted backing owner to the decoded batch so
    /// the hard pool charge follows the batch through its last slice.
    pub fn retain_output(&self, batch: RecordBatch) -> Result<RecordBatch> {
        let Some(backing) = &self.hard_backing else {
            return Ok(batch);
        };
        if u64::try_from(batch.num_rows()).ok() != Some(self.rows) {
            return Err(Error::internal(format!(
                "accounted unit of {} rows decoded a batch of {} rows",
                self.rows,
                batch.num_rows()
            )));
        }
        let lease = backing
            .lease
            .lock()
            .map_err(|_| Error::internal("scan backing lease poisoned"))?
            .take()
            .ok_or_else(|| Error::internal("scan backing lease was already transferred"))?;
        retain_batch_backing(lease, batch)
    }

    /// A reader for the blob payloads of the unit's batches, which are
    /// admitted after the unit itself.
    pub fn payload_reader(&self) -> BudgetReader {
        self.scan.payload_reader()
    }

    /// Resizes the reservation from the unit's first decoded batch, and
    /// teaches the scan's decoded size from every batch.
    pub fn observe_decoded(&self, batch: &RecordBatch) {
        // Files without page metadata (v1) estimate nothing to correct.
        if batch.num_rows() == 0 || self.estimate.bytes == 0 {
            return;
        }
        let (row_bytes, dict_bytes) = crate::blob::split_and_dictionary_memory_size(batch);
        let decoded =
            row_bytes as f64 * self.rows as f64 / batch.num_rows() as f64 + dict_bytes as f64;
        let mut loaded = self.loaded.lock().unwrap();
        let first = !std::mem::replace(&mut loaded.measured, true);
        if first {
            self.reservation
                .resize(loaded.reserved_pages + decoded as u64);
        }
        if self.rows > 0 && loaded.requested > 0 {
            self.scan
                .decoded
                .learn_requested(loaded.requested as f64 / self.rows as f64);
        }
        if self.estimate.unknown_bytes > 0 {
            // Learned per byte actually read, so a misplaced estimate of a
            // page's bytes does not skew it. Until the unit's requests cover
            // its unknown bytes, its estimate of them stands in.
            let known_bytes = self.estimate.bytes - self.estimate.unknown_bytes;
            let unknown_read = if loaded.requested > known_bytes {
                loaded.requested - known_bytes
            } else {
                self.estimate.unknown_bytes
            };
            let unknown = (decoded - self.estimate.known_decoded_bytes() as f64).max(0.0);
            let per_row = row_bytes as f64 / batch.num_rows() as f64;
            self.scan
                .decoded
                .learn(unknown / unknown_read as f64, per_row);
            if first {
                self.scan.decoded.measured.store(true, Ordering::Release);
            }
        }
        // Opened only after the ratio is learned, so the units it held back
        // are sized with it.
        if first {
            loaded.probe = None;
        }
    }
}

impl IoStatsRecorder for UnitReservation {
    fn reserve_intermediate(&self, bytes: u64) -> Option<Box<dyn std::fmt::Debug + Send + Sync>> {
        // Keep all page and output bytes in the parent. A separate charge
        // survives output transfers and first-batch resizing, and shares
        // the unit's overdraft even if cancellation drops the unit first.
        Some(Box::new(self.reservation.reserve_intermediate(bytes)))
    }

    /// Grows the reservation once the unit has requested more than it
    /// reserved for its pages, with their expected decoded size until the
    /// first batch has measured it. Never waits: the requests are already
    /// submitted.
    fn record_request(&self, ranges: &[Range<u64>]) {
        self.record_loaded(range_rows(ranges));
    }

    fn record_cached_bytes(&self, bytes: u64) {
        self.record_loaded(bytes);
    }
}

impl UnitReservation {
    // Learn the decode ratio from all encoded inputs. Counting only misses
    // makes cache hits look like a higher compression ratio and shrinks units.
    fn record_loaded(&self, bytes: u64) {
        let mut loaded = self.loaded.lock().unwrap();
        loaded.requested += bytes;
        let extra = loaded.requested.saturating_sub(loaded.reserved_pages);
        if extra == 0 {
            return;
        }
        loaded.reserved_pages = loaded.requested;
        let decoded = if loaded.measured || !loaded.has_unknown_at_admission {
            0
        } else {
            (extra as f64 * self.scan.decoded.per_raw()) as u64
        };
        self.reservation.grow(extra + decoded);
    }
}

#[cfg(test)]
mod tests {
    use arrow_schema::{Field as ArrowField, Schema as ArrowSchema};
    use lance_io::read_budget::{QueryId, ReadMemoryBudget};

    use super::*;

    /// `bytes` on disk, of which `unknown` have a decoded size the metadata
    /// does not give, and the rest decode to `known`.
    fn estimate(bytes: u64, known: u64, unknown: u64) -> ReadEstimate {
        ReadEstimate {
            bytes,
            decoded_bytes: known + unknown,
            unknown_bytes: unknown,
        }
    }

    /// Waits until at least `count` admissions wait for memory.
    async fn wait_for_waiters(budget: &ReadMemoryBudget, count: usize) {
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while budget.waiting_readers() < count {
                tokio::time::sleep(std::time::Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("admissions did not start waiting");
    }

    fn scan_budget() -> (Arc<ReadMemoryBudget>, ScanBudget) {
        let budget = Arc::new(ReadMemoryBudget::new(1 << 30));
        let scan = ScanBudget::new(budget.reader(QueryId::unique()), WaitTime::default());
        (budget, scan)
    }

    /// The first reservation uses widths wherever supplied. Decode feedback
    /// sizes later admissions even for units planned before the probe.
    #[rstest::rstest]
    #[case::no_width(None, 1100 + 4 * 500)]
    #[case::low_width(Some((1, 0)), 1100 + 1)]
    #[case::high_width(Some((128 * 1024, 0)), 1100 + 128 * 1024)]
    #[case::mixed_widths(Some((1024, 250)), 1100 + 1024 + 4 * 250)]
    #[tokio::test]
    async fn test_unit_reservation_learns_decoded_size(
        #[case] widths: Option<(u64, u64)>,
        #[case] initial_reservation: u64,
    ) {
        let (budget, scan) = scan_budget();
        let estimates = ReadEstimates {
            baseline: estimate(1000, 100, 500),
            with_widths: widths.map(|(known, unknown)| estimate(1000, 100 + known, unknown)),
        };
        let unit = scan.admission().reserve(100, estimates).await.unwrap();
        // A sibling can probe independently before either reader measures.
        let unused = scan
            .sibling()
            .admission()
            .reserve(100, estimates)
            .await
            .unwrap();
        assert_eq!(budget.reserved_bytes(), 2 * initial_reservation);
        drop(unused);
        // Exactly what the metadata says when it knows every byte, and nothing
        // is learned from it.
        let known = scan
            .admission()
            .reserve(100, estimate(1000, 100, 0))
            .await
            .unwrap();
        assert_eq!(budget.reserved_bytes(), initial_reservation + 1100);
        drop(known);
        let batch =
            arrow_array::record_batch!(("x", Int32, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])).unwrap();
        let decoded = (batch.get_array_memory_size() as f64 * 10.0) as u64;
        unit.observe_decoded(&batch);
        assert_eq!(budget.reserved_bytes(), 1000 + decoded);
        // The next unit keeps the known 100 and learns the rest per unknown
        // byte.
        let per_unknown = (decoded as f64 - 100.0) / 500.0;
        assert_eq!(scan.decoded.learned(), Some(per_unknown));
        assert_eq!(scan.memory(estimates, 100).round() as u64, 1000 + decoded);
        let _next = scan.admission().reserve(100, estimates).await.unwrap();
        assert_eq!(budget.reserved_bytes(), 2 * (1000 + decoded));
    }

    #[tokio::test]
    async fn intermediate_blocks_read_ahead_until_released() {
        let budget = Arc::new(ReadMemoryBudget::new(1024));
        let scan = ScanBudget::new(budget.reader(QueryId::unique()), WaitTime::default());
        let unit = scan
            .admission()
            .reserve(3, estimate(32, 32, 0))
            .await
            .unwrap();
        let scratch = unit.reserve_intermediate(1024).unwrap();
        let batch = small_batch();
        unit.observe_decoded(&batch);
        let decoded = batch.get_array_memory_size() as u64;
        let output = unit.charge_output(decoded);
        assert_eq!(budget.reserved_bytes(), 32 + decoded + 1024);
        let next = scan.admission().reserve(3, estimate(32, 32, 0));
        tokio::pin!(next);
        assert!(futures::poll!(&mut next).is_pending());
        drop(scratch);
        let second = tokio::time::timeout(std::time::Duration::from_secs(1), next)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(budget.reserved_bytes(), 32 + decoded + 64);
        drop((unit, output, second));
        assert_eq!(budget.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn intermediate_keeps_overdraft_after_unit_cancellation() {
        let budget = Arc::new(ReadMemoryBudget::new(1));
        let scan = ScanBudget::new(budget.reader(QueryId::unique()), WaitTime::default());
        let unit = scan
            .admission()
            .reserve(1, estimate(2, 0, 0))
            .await
            .unwrap();
        let scratch = unit.reserve_intermediate(16).unwrap();
        drop(unit);
        assert_eq!(budget.reserved_bytes(), 16);
        let other = budget.reader(QueryId::unique());
        let next = other.admission().reserve(2);
        tokio::pin!(next);
        assert!(futures::poll!(&mut next).is_pending());
        drop(scratch);
        let admitted = tokio::time::timeout(std::time::Duration::from_secs(1), next)
            .await
            .unwrap();
        assert_eq!(budget.reserved_bytes(), 2);
        drop(admitted);
        assert_eq!(budget.reserved_bytes(), 0);
        assert_eq!(budget.waiting_readers(), 0);
    }

    fn small_batch() -> RecordBatch {
        arrow_array::record_batch!(("x", Int32, [1, 2, 3])).unwrap()
    }

    /// Until the scan has measured a batch, a reader admits one unit of
    /// unknown decoded size at a time, the next in its line, whatever order
    /// the units ask in; units the metadata sizes fully are not held back.
    #[tokio::test]
    async fn test_start_gate() {
        let (budget, scan) = scan_budget();
        let unknown = estimate(1000, 0, 1000);
        let admissions: Vec<_> = (0..3).map(|_| scan.admission()).collect();
        // Asked for last first, as units set up in their own tasks may.
        let mut pending: Vec<_> = admissions
            .into_iter()
            .map(|admission| tokio::spawn(admission.reserve(10, unknown)))
            .collect();
        let third = pending.pop().unwrap();
        let second = pending.pop().unwrap();
        let first = pending.pop().unwrap().await.unwrap().unwrap();
        wait_for_waiters(&budget, 2).await;
        assert!(!second.is_finished() && !third.is_finished());

        // Measuring the first lets the rest through at the measured size.
        first.observe_decoded(&small_batch());
        let second = second.await.unwrap().unwrap();
        let third = third.await.unwrap().unwrap();
        assert!(scan.decoded.measured());
        drop((first, second, third));
        assert_eq!(budget.reserved_bytes(), 0);

        // A fully sized unit is never held back.
        let (_, scan) = scan_budget();
        let _probe = scan.admission().reserve(10, unknown).await.unwrap();
        let _known = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            scan.admission().reserve(10, estimate(1000, 1000, 0)),
        )
        .await
        .unwrap()
        .unwrap();
    }

    /// A unit dropped before it is measured lets the next one through.
    #[tokio::test]
    async fn test_start_gate_opens_when_its_unit_is_dropped() {
        let (budget, scan) = scan_budget();
        let unknown = estimate(1000, 0, 1000);
        let first = scan.admission().reserve(10, unknown).await.unwrap();
        let second = tokio::spawn(scan.admission().reserve(10, unknown));
        wait_for_waiters(&budget, 1).await;
        assert!(!second.is_finished());
        drop(first);
        let second = second.await.unwrap().unwrap();
        // Still unmeasured: the next unit waits for this one.
        let third = tokio::spawn(scan.admission().reserve(10, unknown));
        wait_for_waiters(&budget, 1).await;
        assert!(!third.is_finished());
        second.observe_decoded(&small_batch());
        third.await.unwrap().unwrap();
    }

    /// A scan counts as measured only once it has learned a ratio, even when
    /// the unit's requests so far are all for pages of known size.
    #[tokio::test]
    async fn test_measured_scan_has_learned_a_ratio() {
        let (_, scan) = scan_budget();
        let unit = scan
            .admission()
            .reserve(10, estimate(1000, 100, 500))
            .await
            .unwrap();
        // Only the 500 bytes of known size were requested.
        unit.record_request(&[0..500]);
        let batch = small_batch();
        unit.observe_decoded(&batch);
        let decoded = batch.get_array_memory_size() as f64 * 10.0 / 3.0;
        assert!(scan.decoded.measured());
        assert_eq!(scan.decoded.learned(), Some((decoded - 100.0) / 500.0));
    }

    async fn within_5s<T>(task: tokio::task::JoinHandle<T>) -> T {
        tokio::time::timeout(std::time::Duration::from_secs(5), task)
            .await
            .expect("the waiter was not woken")
            .unwrap()
    }

    /// A splitter waiting on the gate counts the wait, takes no probe once
    /// the scan is measured, and becomes the probe if the probe is dropped
    /// unmeasured.
    #[tokio::test]
    async fn test_splitter_waits_for_the_probe() {
        let budget = Arc::new(ReadMemoryBudget::new(1 << 30));
        let waited = Arc::new(AtomicU64::new(0));
        let wait_time = {
            let waited = waited.clone();
            WaitTime::new(move |wait| {
                waited.fetch_add(wait.as_nanos() as u64, Ordering::Relaxed);
            })
        };
        let scan = ScanBudget::new(budget.reader(QueryId::unique()), wait_time);
        let wait =
            |scan: ScanBudget| tokio::spawn(async move { scan.probe_or_wait().await.is_some() });
        let probe = scan.probe_or_wait().await;
        assert!(probe.is_some());
        let waiting = wait(scan.clone());
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        assert!(!waiting.is_finished());
        drop(probe);
        assert!(within_5s(waiting).await, "the waiter became the probe");
        assert!(
            waited.load(Ordering::Relaxed) >= 20_000_000,
            "the wait for the probe was not counted"
        );

        let (_, scan) = scan_budget();
        let probe = scan.gate.try_probe(&scan.reader);
        let waiting = wait(scan.clone());
        scan.decoded.learn(2.0, 1.0);
        scan.decoded.measured.store(true, Ordering::Release);
        drop(probe);
        assert!(!within_5s(waiting).await, "a measured scan needs no probe");
    }

    #[test]
    fn decoded_width_matches_field_id_and_layout() {
        let layout = DataType::Struct(
            vec![
                ArrowField::new("text", DataType::Utf8, false),
                ArrowField::new("id", DataType::Int32, false),
            ]
            .into(),
        );
        let schema = Schema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("payload", layout.clone(), false),
            ArrowField::new("other", layout.clone(), false),
        ]))
        .unwrap();
        let payload = schema.field("payload").unwrap();
        let mut widths = DecodedColumnWidths::default();
        let error = widths.insert(payload, f64::NAN).unwrap_err();
        assert!(matches!(&error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("payload"));
        widths.insert(payload, 1024.0).unwrap();

        assert_eq!(
            widths.for_projection(&schema),
            BTreeMap::from([(payload.id, 1024.0)])
        );
        let subset = schema.project(&["payload.text"]).unwrap();
        assert_eq!(subset.field("payload").unwrap().id, payload.id);
        assert!(widths.for_projection(&subset).is_empty());

        let mut reassigned = schema.project(&["payload"]).unwrap();
        reassigned.fields[0].children[0].id = schema.field("other.text").unwrap().id;
        assert_eq!(reassigned.fields[0].data_type(), layout);
        assert!(widths.for_projection(&reassigned).is_empty());
    }

    /// Growth covers extra I/O. Its decoded share grows only if the admission
    /// sized unknown bytes from I/O. Feedback always uses the metadata baseline.
    #[rstest::rstest]
    #[case::raw_ratio(None, 3100, 1500)]
    #[case::width(Some(2048), 3048, 300)]
    #[tokio::test]
    async fn test_unit_reservation_grows_to_what_it_requests(
        #[case] width: Option<u64>,
        #[case] initial_reservation: u64,
        #[case] grown: u64,
        #[values(false, true)] from_cache: bool,
    ) {
        let (budget, scan) = scan_budget();
        let estimates = ReadEstimates {
            baseline: estimate(1000, 100, 500),
            with_widths: width.map(|width| estimate(1000, width, 0)),
        };
        let unit = scan.admission().reserve(100, estimates).await.unwrap();
        unit.record_request(&[0..400, 400..1000]);
        assert_eq!(budget.reserved_bytes(), initial_reservation);
        if from_cache {
            unit.record_cached_bytes(300);
        } else {
            unit.record_request(&[1000..1300]);
        }
        assert_eq!(budget.reserved_bytes(), initial_reservation + grown);
        assert_eq!(budget.stats().grown_bytes, grown);

        let batch =
            arrow_array::record_batch!(("x", Int32, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])).unwrap();
        let decoded = (batch.get_array_memory_size() as f64 * 10.0) as u64;
        unit.observe_decoded(&batch);
        assert_eq!(budget.reserved_bytes(), 1300 + decoded);
        assert_eq!(scan.requested_per_row(), Some(13.0));
        // 1300 input bytes, of which the 500 of known pages decode to 100.
        let per_unknown = (decoded as f64 - 100.0) / 800.0;
        assert_eq!(scan.decoded.learned(), Some(per_unknown));
        // Once measured, later requests add only their bytes.
        unit.record_request(&[2000..2100]);
        assert_eq!(budget.reserved_bytes(), 1300 + decoded + 100);
        drop(unit);
        assert_eq!(budget.reserved_bytes(), 0);
    }

    /// Output is taken from its unit's decoded share and charged until
    /// dropped; past that share it is charged on top, since the unit still
    /// holds its pages.
    #[rstest::rstest]
    #[case::within_the_decoded_share(400, 1500)]
    #[case::past_the_decoded_share(2000, 3000)]
    #[tokio::test]
    async fn test_charge_output(#[case] output: u64, #[case] reserved: u64) {
        let (budget, scan) = scan_budget();
        let unit = scan
            .admission()
            .reserve(100, estimate(1000, 500, 0))
            .await
            .unwrap();
        let output = unit.charge_output(output);
        assert_eq!(budget.reserved_bytes(), reserved);
        drop(unit);
        assert_eq!(budget.reserved_bytes(), output.bytes());
        drop(output);
        assert_eq!(budget.reserved_bytes(), 0);
    }

    /// Output charged while the unit's requests grow its page share never
    /// takes page bytes the unit still holds.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_charge_output_keeps_pages_requested_meanwhile() {
        let (_budget, scan) = scan_budget();
        for _ in 0..1000 {
            let unit = scan
                .admission()
                .reserve(100, estimate(1000, 1000, 0))
                .await
                .unwrap();
            let requests = {
                let unit = unit.clone();
                std::thread::spawn(move || {
                    for offset in 0..200 {
                        unit.record_request(&[1000 + offset * 10..1000 + (offset + 1) * 10]);
                    }
                })
            };
            let outputs: Vec<_> = (0..200).map(|_| unit.charge_output(10)).collect();
            requests.join().unwrap();
            drop(outputs);
            let pages = unit.loaded.lock().unwrap().reserved_pages;
            assert!(
                unit.reservation.bytes() >= pages,
                "the unit holds {} bytes for {pages} bytes of pages",
                unit.reservation.bytes()
            );
        }
    }

    /// A larger decoded size replaces the learned one at once; a smaller one
    /// moves it only part of the way.
    #[test]
    fn test_decoded_size_rises_at_once_and_falls_slowly() {
        let decoded = DecodedRatio::new();
        assert_eq!(decoded.per_raw(), UNMEASURED_DECODED_PER_RAW);
        decoded.learn(4.0, 4.0);
        assert_eq!(decoded.per_raw(), 4.0);
        decoded.learn(8.0, 8.0);
        assert_eq!(decoded.per_raw(), 8.0);
        decoded.learn(0.0, 0.0);
        assert_eq!(decoded.per_raw(), 8.0 * (1.0 - DECODED_FALL_WEIGHT));
    }

    /// A read is expected to decode to the more of its bytes times the
    /// learned ratio and its rows times the learned size per row.
    #[test]
    fn test_expected_decoded_size_takes_the_larger_estimate() {
        let decoded = DecodedRatio::new();
        decoded.learn(2.0, 50.0);
        assert_eq!(decoded.expected(estimate(100, 0, 100), 10), 500.0);
        assert_eq!(decoded.expected(estimate(1000, 0, 1000), 10), 2000.0);
    }

    #[test]
    fn test_take_rows() {
        let mut ranges = VecDeque::from([0..3, 5..6, 6..6, 10..15]);
        assert_eq!(take_rows(&mut ranges, 4), vec![0..3, 5..6]);
        // A range can span units.
        assert_eq!(take_rows(&mut ranges, 2), vec![10..12]);
        assert_eq!(take_rows(&mut ranges, 9), vec![12..15]);
        assert!(ranges.is_empty());
        assert!(take_rows(&mut ranges, 1).is_empty());
    }

    /// Before measuring, `plan_units` uses the 1× decoded lower bound so
    /// uncompressed wide columns are not over-split, while `UnitSplitter`'s
    /// probe stays bounded by both `PROBE_UNIT_ROWS` and the conservative 4×
    /// target.
    #[test]
    fn test_unmeasured_planning_and_conservative_probe_cap() {
        let budget = Arc::new(ReadMemoryBudget::new(64 << 20)); // unit_bytes = 4 MiB
        let scan = ScanBudget::new(budget.reader(QueryId::unique()), WaitTime::default());
        assert_eq!(scan.unit_bytes(), 4 << 20);

        // 1,024 rows × 32 KiB unknown = 32 MiB raw.
        let whole_rows = 1024;
        let whole_est = estimate(whole_rows * (32 << 10), 0, whole_rows * (32 << 10));
        // Unmeasured 1× planning memory = 64 MiB -> 16 units of 64 rows.
        let planned_rows = rows_per_unit_for_memory(
            whole_rows,
            whole_est.bytes as f64 + whole_est.decoded_bytes as f64,
            512,
            scan.unit_bytes(),
        );
        assert_eq!(planned_rows, 64);

        // Inside UnitSplitter for the 64-row unit (2 MiB raw, 4× assumed = 10 MiB):
        // conservative rows_per_unit = ceil(64 / ceil(10 / 4)) = ceil(64 / 3) = 22.
        let baseline = estimate(planned_rows * (32 << 10), 0, planned_rows * (32 << 10));
        let unit_est = ReadEstimates::from(baseline);
        let narrow = ReadEstimates {
            baseline,
            with_widths: Some(estimate(baseline.bytes, planned_rows, 0)),
        };
        let wide = ReadEstimates {
            baseline,
            with_widths: Some(estimate(baseline.bytes, planned_rows << 20, 0)),
        };
        let conservative = rows_per_unit(planned_rows, unit_est, 512, &scan);
        assert_eq!(conservative, 22);
        assert_eq!(rows_per_unit(planned_rows, narrow, 512, &scan), 22);
        assert_eq!(rows_per_unit(planned_rows, wide, 512, &scan), 4);

        // Once measured as 1× uncompressed (32 KiB/row), the 64-row unit stays whole.
        scan.decoded.learn(1.0, (32 << 10) as f64);
        scan.decoded.measured.store(true, Ordering::Release);
        assert_eq!(rows_per_unit(planned_rows, wide, 512, &scan), 64);

        // If instead measured as 32× compressed (1 MiB/row), units shrink to 4 rows.
        scan.decoded.learn(32.0, (1 << 20) as f64);
        assert!(rows_per_unit(planned_rows, unit_est, 512, &scan) <= 4);
    }
}
