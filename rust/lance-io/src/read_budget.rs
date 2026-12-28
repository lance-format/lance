// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! A memory budget for the data that a session's queries read.
//!
//! A reader reserves the bytes a unit of work loads before requesting it and
//! releases them once the unit is decoded. A reader's units are admitted in
//! order, each once it fits under the limit. Read-ahead may use only 7/8 of the
//! limit; the rest is for readers' first units and for small readers.
//!
//! A reader that holds nothing is admitted even when its unit does not fit, by
//! taking the overdraft. Only one query holds the overdraft at a time, and all
//! of its readers share it, since a downstream reader cannot wait for its own
//! upstream to drain. Output decoded from an overdrawn unit keeps the overdraft
//! until it is released.
//!
//! A reader is stuck when it has no bytes reserved and its next unit is
//! waiting for memory. The oldest stuck reader that can be admitted takes
//! priority over read-ahead. The overdraft holder bypasses this queue
//! because stuck readers may need it to release the overdraft.
//!
//! Every wait ends once consumers take what was read. A query whose consumer
//! stops while it holds the overdraft therefore holds up other queries'
//! readers whose first unit does not fit.

use std::any::Any;
use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use tokio::sync::Notify;

/// Identifies the query a reader belongs to. It holds the object that
/// identifies the query, so no other query can take its place while a reader
/// of it is alive. Internal to Lance's readers; not part of the stable API.
///
/// DataFusion plan executions may attach an `Arc<QueryId>` to a per-query
/// `TaskContext`'s `SessionConfig` extensions so derived `TaskContext`s
/// constructed during execution inherit the same overdraft identity. Prefer
/// [`QueryId::unique`] on root `TaskContext`s so derived contexts and
/// reservations do not retain parent `TaskContext` allocations unnecessarily.
/// Attach a `QueryId` only to a single query's context, never to a
/// `SessionContext` shared across concurrent or independent queries. When no
/// extension is set, Lance's DataFusion readers fall back to
/// `QueryId::of(task_context)`.
#[doc(hidden)]
#[derive(Clone)]
pub struct QueryId(Arc<dyn Any + Send + Sync>);

impl QueryId {
    /// The query identified by `owner`, an object that lives exactly as long
    /// as one execution (for example its task context).
    pub fn of<T: Any + Send + Sync>(owner: &Arc<T>) -> Self {
        Self(owner.clone())
    }

    /// A fresh identity for a read that is not part of a plan execution.
    pub fn unique() -> Self {
        Self::of(&Arc::new(()))
    }

    fn addr(&self) -> *const () {
        Arc::as_ptr(&self.0) as *const ()
    }
}

impl PartialEq for QueryId {
    fn eq(&self, other: &Self) -> bool {
        self.addr() == other.addr()
    }
}

impl Eq for QueryId {}

impl std::fmt::Debug for QueryId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "QueryId({:p})", self.addr())
    }
}

/// Read-ahead may use all but `1 / SMALL_READ_SHARE` of the limit; the rest is
/// for readers' first units and for readers holding no more than it.
const SMALL_READ_SHARE: u64 = 8;

/// Reads are split into units of about `1 / DEFAULT_UNITS_PER_LIMIT` of the
/// limit, so many readers can read ahead at once and the overdraft is small.
const DEFAULT_UNITS_PER_LIMIT: u64 = 16;

/// Units are at least this large by default, since each costs an estimate and
/// a task. Under a smaller limit, every unit is admitted through the overdraft.
pub const DEFAULT_MIN_UNIT_BYTES: u64 = 1024 * 1024;

/// A read that waits this long logs what holds the budget, once.
const LONG_WAIT: std::time::Duration = std::time::Duration::from_secs(30);

/// A memory limit shared by every reader of a session.
pub struct ReadMemoryBudget {
    limit: u64,
    units_per_limit: u64,
    min_unit_bytes: u64,
    state: Mutex<BudgetState>,
    notify: Notify,
    /// Wakes execution owners when a query acquires the overdraft.
    overdraft_acquired: Notify,
    /// Total time admissions spent waiting for memory, in nanoseconds.
    waited_nanos: AtomicU64,
    /// Bytes reservations grew by after they were admitted.
    grown_bytes: AtomicU64,
    /// Bytes admitted over the limit through the overdraft.
    overdrawn_bytes: AtomicU64,
}

/// What a [`ReadMemoryBudget`] has seen, for callers that report or size from it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReadBudgetStats {
    /// The most bytes reserved at once since the budget was created or since
    /// [`ReadMemoryBudget::reset_peak`].
    pub peak_reserved_bytes: u64,
    /// Time admissions waited for memory, summed over readers, so it can
    /// exceed the elapsed time.
    pub waited: std::time::Duration,
    /// Bytes reservations grew by after they were admitted, without waiting:
    /// extra page bytes, decoded output, and intermediate allocations.
    pub grown_bytes: u64,
    /// Bytes admitted over the limit through the overdraft.
    pub overdrawn_bytes: u64,
}

impl std::fmt::Debug for ReadMemoryBudget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReadMemoryBudget")
            .field("limit", &self.limit)
            .field("units_per_limit", &self.units_per_limit)
            .finish()
    }
}

/// Where the budget's reserved bytes are counted. The admission rules read
/// the total and add or remove bytes only through it, under the budget's lock,
/// so another counter, such as one shared with a query engine's memory pool,
/// can stand in without changing the rules. A shared counter must also wake
/// the budget's waiters when memory it shares with others is freed.
trait ByteCounter: Send {
    fn total(&self) -> u64;
    fn add(&mut self, bytes: u64);
    fn remove(&mut self, bytes: u64);
}

/// Counts the bytes reserved under this budget alone.
#[derive(Default)]
struct LocalCounter {
    bytes: u64,
}

impl ByteCounter for LocalCounter {
    fn total(&self) -> u64 {
        self.bytes
    }

    fn add(&mut self, bytes: u64) {
        self.bytes += bytes;
    }

    fn remove(&mut self, bytes: u64) {
        self.bytes -= bytes;
    }
}

struct BudgetState {
    counter: Box<dyn ByteCounter>,
    peak_reserved: u64,
    cached_pages: u64,
    /// The query holding the overdraft and the number of its reservations it covers.
    overdraft: Option<ActiveOverdraft>,
    /// Readers in the order they became stuck.
    stuck: VecDeque<StuckReader>,
    next_stuck_id: u64,
    /// Admissions waiting for a release, so a release wakes them only if
    /// there are any.
    waiters: usize,
}

impl Default for BudgetState {
    fn default() -> Self {
        Self {
            counter: Box::new(LocalCounter::default()),
            peak_reserved: 0,
            cached_pages: 0,
            overdraft: None,
            stuck: VecDeque::new(),
            next_stuck_id: 0,
            waiters: 0,
        }
    }
}

struct ActiveOverdraft {
    query: QueryId,
    reservations: usize,
    hold: ReadOverdraft,
}

/// One entry in the snapshot from [`ReadMemoryBudget::stuck_readers`].
/// This internal API may change.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct StuckReader {
    id: u64,
    /// The reader's query. This ID retains the owner passed to [`QueryId::of`].
    pub query: QueryId,
    /// Bytes requested for the unit at the last admission check.
    pub bytes: u64,
    /// When the reader joined the stuck queue. Revising the requested size
    /// leaves this timestamp unchanged.
    pub since: std::time::Instant,
}

impl BudgetState {
    /// Whether a unit of `bytes` of `query`'s reader holding nothing can be
    /// admitted now: under the limit, or through the overdraft.
    fn admits_first_unit(&self, limit: u64, query: &QueryId, bytes: u64) -> bool {
        self.reserved().saturating_add(bytes) <= limit
            || self
                .overdraft
                .as_ref()
                .is_none_or(|overdraft| overdraft.query == *query)
    }

    /// The oldest stuck reader that can be admitted now, which freed memory
    /// goes to before any other reader holding nothing.
    fn next_stuck(&self, limit: u64) -> Option<u64> {
        self.stuck
            .iter()
            .find(|stuck| self.admits_first_unit(limit, &stuck.query, stuck.bytes))
            .map(|stuck| stuck.id)
    }

    fn unstick(&mut self, id: u64) {
        self.stuck.retain(|stuck| stuck.id != id);
    }

    /// Records the size a stuck reader's unit has now. Returns whether it
    /// changed, which can change who freed memory goes to.
    fn resize_stuck(&mut self, id: u64, bytes: u64) -> bool {
        match self.stuck.iter_mut().find(|stuck| stuck.id == id) {
            Some(stuck) if stuck.bytes != bytes => {
                stuck.bytes = bytes;
                true
            }
            _ => false,
        }
    }

    fn holds_overdraft(&self, query: &QueryId) -> bool {
        matches!(&self.overdraft, Some(overdraft) if overdraft.query == *query)
    }

    /// Whether a first unit of `query`'s reader, stuck as `own` if at all,
    /// must leave freed memory to an older stuck reader that can be admitted.
    /// The overdraft holder's readers never wait for stuck readers, even older
    /// ones that fit, since those may be waiting for it to release the
    /// overdraft.
    fn yields_to_stuck(&self, limit: u64, query: &QueryId, own: Option<u64>) -> bool {
        !self.holds_overdraft(query) && self.next_stuck(limit).is_some_and(|id| own != Some(id))
    }

    /// Whether read-ahead of `query` must leave freed memory to stuck readers:
    /// those whose unit fits under the limit once enough is freed. A unit
    /// larger than the limit waits only for the overdraft.
    fn holds_back(&self, limit: u64, query: &QueryId) -> bool {
        self.stuck.iter().any(|stuck| stuck.bytes <= limit) && !self.holds_overdraft(query)
    }

    /// Counts one more reservation of `query` under the overdraft.
    fn cover_overdraft(&mut self, query: &QueryId) {
        let overdraft = self.overdraft.get_or_insert_with(|| ActiveOverdraft {
            query: query.clone(),
            reservations: 0,
            hold: ReadOverdraft(Arc::default()),
        });
        debug_assert_eq!(&overdraft.query, query);
        overdraft.reservations += 1;
    }

    fn reserved(&self) -> u64 {
        self.counter.total()
    }

    fn add(&mut self, bytes: u64) {
        self.counter.add(bytes);
        self.peak_reserved = self.peak_reserved.max(self.reserved());
    }

    fn remove(&mut self, bytes: u64) {
        self.counter.remove(bytes);
    }
}

impl ReadMemoryBudget {
    pub fn new(limit: u64) -> Self {
        Self {
            limit,
            units_per_limit: DEFAULT_UNITS_PER_LIMIT,
            min_unit_bytes: DEFAULT_MIN_UNIT_BYTES,
            state: Mutex::default(),
            notify: Notify::new(),
            overdraft_acquired: Notify::new(),
            waited_nanos: AtomicU64::new(0),
            grown_bytes: AtomicU64::new(0),
            overdrawn_bytes: AtomicU64::new(0),
        }
    }

    /// Wait until `query` holds the overdraft and observe that individual hold.
    ///
    /// A stream owner can watch this while delivering results and cancel its
    /// own stalled execution. Dropping the stream lets its reads and buffered
    /// batches release their reservations. The overdraft stays held for as
    /// long as any reservation from it is still live.
    ///
    /// ```
    /// # use lance_io::read_budget::{QueryId, ReadMemoryBudget};
    /// # async fn example(budget: &ReadMemoryBudget, query: &QueryId) {
    /// let hold = budget.wait_for_overdraft(query).await;
    /// hold.released().await;
    /// # }
    /// ```
    pub async fn wait_for_overdraft(&self, query: &QueryId) -> ReadOverdraft {
        loop {
            let acquired = self.overdraft_acquired.notified();
            if let Some(overdraft) = self
                .state
                .lock()
                .unwrap()
                .overdraft
                .as_ref()
                .filter(|overdraft| overdraft.query == *query)
            {
                return overdraft.hold.clone();
            }
            acquired.await;
        }
    }

    /// The peak reserved bytes, the total time admissions waited, and what
    /// was reserved past estimates and over the limit.
    pub fn stats(&self) -> ReadBudgetStats {
        ReadBudgetStats {
            peak_reserved_bytes: self.state.lock().unwrap().peak_reserved,
            waited: std::time::Duration::from_nanos(self.waited_nanos.load(Ordering::Relaxed)),
            grown_bytes: self.grown_bytes.load(Ordering::Relaxed),
            overdrawn_bytes: self.overdrawn_bytes.load(Ordering::Relaxed),
        }
    }

    /// Starts a new peak from what is reserved now, so a caller can measure
    /// the peak of one stretch of work.
    pub fn reset_peak(&self) {
        let mut state = self.state.lock().unwrap();
        state.peak_reserved = state.reserved();
    }

    /// Splits reads into units of about `1 / units_per_limit` of the limit
    /// (default 16, each at least [`Self::with_min_unit_bytes`]). Fewer units
    /// suit rows that are large next to the limit; more let more readers read
    /// ahead at once.
    ///
    /// Returns an error if `units_per_limit` is 0.
    pub fn with_units_per_limit(self, units_per_limit: u64) -> lance_core::Result<Self> {
        if units_per_limit == 0 {
            return Err(lance_core::Error::invalid_input(
                "units_per_limit must be at least 1, got 0",
            ));
        }
        Ok(Self {
            units_per_limit,
            ..self
        })
    }

    /// Keeps units at least `min_unit_bytes` (default
    /// [`DEFAULT_MIN_UNIT_BYTES`]). Smaller units cost more estimates and
    /// tasks per byte read; they let a small limit split reads that would
    /// otherwise each overdraw it whole.
    ///
    /// ```
    /// # use lance_io::read_budget::ReadMemoryBudget;
    /// // Sixteen 64 KiB units rather than one unit of the whole limit.
    /// let budget = ReadMemoryBudget::new(1024 * 1024)
    ///     .with_min_unit_bytes(64 * 1024)
    ///     .unwrap();
    /// ```
    ///
    /// Returns an error if `min_unit_bytes` is 0.
    pub fn with_min_unit_bytes(self, min_unit_bytes: u64) -> lance_core::Result<Self> {
        if min_unit_bytes == 0 {
            return Err(lance_core::Error::invalid_input(
                "min_unit_bytes must be at least 1, got 0",
            ));
        }
        Ok(Self {
            min_unit_bytes,
            ..self
        })
    }

    /// Admissions not yet granted: waiting for memory, for their turn in
    /// their reader's order, or for their scan's first measured batch. 0 once
    /// every read has finished or been dropped.
    #[doc(hidden)]
    pub fn waiting_readers(&self) -> usize {
        self.state.lock().unwrap().waiters
    }

    pub fn limit(&self) -> u64 {
        self.limit
    }

    /// The size reads are split into, counting what they load and decode.
    #[doc(hidden)]
    pub fn unit_bytes(&self) -> u64 {
        (self.limit / self.units_per_limit).max(self.min_unit_bytes)
    }

    /// Bytes currently reserved by readers.
    #[doc(hidden)]
    pub fn reserved_bytes(&self) -> u64 {
        self.state.lock().unwrap().reserved()
    }

    /// Snapshot of readers that were waiting for memory with no bytes reserved
    /// at their last admission check, oldest first. [`Self::waiting_readers`]
    /// also counts read-ahead and units waiting for their turn or a size estimate.
    ///
    /// One query can have several stuck readers and still make progress on others.
    ///
    /// ```
    /// # use lance_io::read_budget::{QueryId, ReadMemoryBudget};
    /// # fn example(budget: &ReadMemoryBudget, query: &QueryId) {
    /// let longest_wait = budget.stuck_readers()
    ///     .iter()
    ///     .find(|reader| &reader.query == query)
    ///     .map(|reader| reader.since.elapsed());
    /// # }
    /// ```
    #[doc(hidden)]
    pub fn stuck_readers(&self) -> Vec<StuckReader> {
        self.state.lock().unwrap().stuck.iter().cloned().collect()
    }

    /// Opportunistically retain encoded pages across units. Never wait behind
    /// a unit that may itself be waiting for these pages. All readers together
    /// may cache at most one normal unit, leaving headroom for first reads.
    #[doc(hidden)]
    pub fn try_reserve_pages(self: &Arc<Self>, bytes: u64) -> Option<PageReservation> {
        let mut state = self.state.lock().unwrap();
        if state.cached_pages.checked_add(bytes)? > self.limit / DEFAULT_UNITS_PER_LIMIT
            || state.reserved().checked_add(bytes)? > self.limit - self.limit / SMALL_READ_SHARE
            || !state.stuck.is_empty()
        {
            return None;
        }
        // Charging the unit's reader would keep its queue nonempty even
        // when it has no batches left to drain, preventing the overdraft.
        state.add(bytes);
        state.cached_pages += bytes;
        Some(PageReservation {
            budget: self.clone(),
            bytes,
        })
    }

    /// A reader of `query`. Each independent stream of reads (for example one
    /// scan) needs its own reader.
    #[doc(hidden)]
    pub fn reader(self: &Arc<Self>, query: QueryId) -> BudgetReader {
        BudgetReader(Arc::new(ReaderState {
            budget: self.clone(),
            query,
            queue: Mutex::default(),
            turn: Notify::new(),
        }))
    }
}

/// Session-owned bytes that can outlive any one unit or partition.
#[doc(hidden)]
#[derive(Debug)]
pub struct PageReservation {
    budget: Arc<ReadMemoryBudget>,
    bytes: u64,
}

impl Drop for PageReservation {
    fn drop(&mut self) {
        let mut state = self.budget.state.lock().unwrap();
        state.remove(self.bytes);
        state.cached_pages -= self.bytes;
        let waiting = state.waiters > 0;
        drop(state);
        if waiting {
            self.budget.notify.notify_waiters();
        }
    }
}

/// Observation of one query's overdraft hold. Keeping or dropping this handle
/// does not affect admission, the overdraft, or the reserved bytes.
#[derive(Clone)]
pub struct ReadOverdraft(Arc<OverdraftRelease>);

#[derive(Default)]
struct OverdraftRelease {
    released: AtomicBool,
    notify: Notify,
}

impl ReadOverdraft {
    /// Whether any reservation from this hold is still live.
    pub fn is_held(&self) -> bool {
        !self.0.released.load(Ordering::Acquire)
    }

    /// Wait until the last reservation from this hold is dropped. A subsequent
    /// overdraft acquired by the same query is a separate hold.
    pub async fn released(&self) {
        loop {
            let released = self.0.notify.notified();
            if !self.is_held() {
                return;
            }
            released.await;
        }
    }
}

struct ReaderState {
    budget: Arc<ReadMemoryBudget>,
    query: QueryId,
    // Locked after the budget's state.
    queue: Mutex<ReaderQueue>,
    /// Wakes the reader's admissions when its line moves. Only the admission
    /// at the head of the line can be granted, so the others wait on this
    /// rather than on every release.
    turn: Notify,
}

/// A reader's own admissions, served strictly in order: if a later unit were
/// admitted first, the reader would hold memory it cannot release until the
/// earlier unit is admitted, and could wait on itself forever.
#[derive(Default)]
struct ReaderQueue {
    held: u64,
    next_ticket: u64,
    serving_ticket: u64,
    /// Tickets that left the queue before their turn.
    skipped_tickets: HashSet<u64>,
}

impl ReaderQueue {
    fn advance_past(&mut self, ticket: u64) {
        if ticket == self.serving_ticket {
            self.serving_ticket += 1;
        } else if ticket > self.serving_ticket {
            self.skipped_tickets.insert(ticket);
        }
        while self.skipped_tickets.remove(&self.serving_ticket) {
            self.serving_ticket += 1;
        }
    }
}

/// One stream of reads drawing on a [`ReadMemoryBudget`]. Internal to Lance's
/// readers; not part of the stable API.
#[doc(hidden)]
#[derive(Clone)]
pub struct BudgetReader(Arc<ReaderState>);

impl std::fmt::Debug for BudgetReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BudgetReader")
            .field("query", &self.0.query)
            .finish_non_exhaustive()
    }
}

impl BudgetReader {
    /// The unit size of the budget this reader draws on.
    pub fn unit_bytes(&self) -> u64 {
        self.0.budget.unit_bytes()
    }

    /// Another reader for the same query, with its own line. Use one per
    /// independently consumed stream: a reader's units wait for the ones
    /// before them, so streams sharing a reader could wait for each other.
    pub fn sibling(&self) -> Self {
        self.0.budget.reader(self.0.query.clone())
    }

    /// Reserves `bytes` the reader already holds, without waiting: memory that
    /// exists before it could be admitted, such as a decoded batch waiting to
    /// be emitted. It counts against the limit like any reservation.
    pub fn charge(&self, bytes: u64) -> Reservation {
        let mut state = self.0.budget.state.lock().unwrap();
        let mut queue = self.0.queue.lock().unwrap();
        self.reserve_locked(&mut state, &mut queue, bytes, false)
    }

    fn reserve_locked(
        &self,
        state: &mut BudgetState,
        queue: &mut ReaderQueue,
        bytes: u64,
        overdraft: bool,
    ) -> Reservation {
        state.add(bytes);
        queue.held += bytes;
        if overdraft {
            state.cover_overdraft(&self.0.query);
        }
        Reservation {
            reader: self.clone(),
            bytes: AtomicU64::new(bytes),
            overdraft,
        }
    }

    /// Wakes the unit at the head of the reader's line, after a condition it
    /// is held back on (see [`Admission::reserve_when`]) has changed.
    pub fn wake(&self) {
        let waiting = self.0.budget.state.lock().unwrap().waiters > 0;
        if waiting {
            self.0.budget.notify.notify_waiters();
        }
    }

    /// Takes the reader's next place in line. A reader's units are admitted in
    /// the order their admissions are created, so create them in the order the
    /// reader consumes the units.
    pub fn admission(&self) -> Admission {
        let mut queue = self.0.queue.lock().unwrap();
        let ticket = queue.next_ticket;
        queue.next_ticket += 1;
        Admission {
            reader: self.clone(),
            ticket,
            queued: true,
            stuck: None,
            waiting_since: None,
        }
    }
}

/// A queued request for a unit of work's memory. Internal to Lance's readers;
/// not part of the stable API.
///
/// The reader's later admissions wait behind it, so poll it until it is
/// granted or drop it; dropping it gives up its place.
#[doc(hidden)]
pub struct Admission {
    reader: BudgetReader,
    ticket: u64,
    queued: bool,
    /// Its place among the budget's stuck readers, while it is stuck.
    stuck: Option<u64>,
    /// When it started waiting; the wait is added to the budget's stats when
    /// it is admitted or dropped.
    waiting_since: Option<std::time::Instant>,
}

impl Admission {
    /// Waits until `bytes` may be loaded and reserves them.
    pub async fn reserve(self, bytes: u64) -> Reservation {
        self.reserve_when(|| Some(bytes)).await
    }

    /// Waits until it is this unit's turn and `size` gives its size, then
    /// reserves it as [`Self::reserve`] does. `size` is called only in turn,
    /// under the budget's lock, so it must not panic or take the budget's
    /// locks; a caller holding a unit back on a condition of its own reader
    /// calls [`BudgetReader::wake`] once the condition may have changed.
    pub async fn reserve_when(mut self, mut size: impl FnMut() -> Option<u64>) -> Reservation {
        let reader = self.reader.0.clone();
        let budget = &reader.budget;
        let mut logged_long_wait = false;
        let mut bytes = 0;
        loop {
            // Created before checking so a release between the check and the
            // wait still wakes us.
            let notified = budget.notify.notified();
            let turn = reader.turn.notified();
            let in_turn;
            {
                let mut state = budget.state.lock().unwrap();
                let mut queue = reader.queue.lock().unwrap();
                in_turn = self.ticket == queue.serving_ticket;
                let sized = if in_turn { size() } else { None };
                if let Some(sized) = sized {
                    bytes = sized;
                }
                let total = state.reserved().saturating_add(bytes);
                let grant = if sized.is_none() {
                    None
                } else if queue.held == 0 {
                    // The reader's first unit: under the limit or through the
                    // overdraft, after any older stuck reader that can go.
                    (!state.yields_to_stuck(budget.limit, &reader.query, self.stuck)
                        && state.admits_first_unit(budget.limit, &reader.query, bytes))
                    .then_some(total > budget.limit)
                } else {
                    // Read-ahead leaves the last share of the limit to first
                    // units and small readers.
                    let small_share = budget.limit / SMALL_READ_SHARE;
                    let limit = if queue.held + bytes <= small_share {
                        budget.limit
                    } else {
                        budget.limit - small_share
                    };
                    (total <= limit && !state.holds_back(budget.limit, &reader.query))
                        .then_some(false)
                };
                if let Some(overdraft) = grant {
                    let acquired_overdraft = overdraft && state.overdraft.is_none();
                    if overdraft {
                        budget.overdrawn_bytes.fetch_add(bytes, Ordering::Relaxed);
                    }
                    let reservation = self
                        .reader
                        .reserve_locked(&mut state, &mut queue, bytes, overdraft);
                    self.stop_waiting(&mut state);
                    queue.advance_past(self.ticket);
                    self.queued = false;
                    let was_stuck = self.stuck.is_some();
                    if let Some(id) = self.stuck.take() {
                        state.unstick(id);
                    }
                    let waiting = state.waiters > 0;
                    drop(queue);
                    drop(state);
                    if acquired_overdraft {
                        budget.overdraft_acquired.notify_waiters();
                    }
                    // The reader's next admission is now first in its line.
                    reader.turn.notify_waiters();
                    // Readers that left freed memory to this one while it was
                    // stuck may go now.
                    if waiting && was_stuck {
                        budget.notify.notify_waiters();
                    }
                    return reservation;
                }
                let stuck = sized.is_some() && queue.held == 0;
                match self.stuck {
                    None if stuck => {
                        let id = state.next_stuck_id;
                        state.next_stuck_id += 1;
                        state.stuck.push_back(StuckReader {
                            id,
                            query: reader.query.clone(),
                            bytes,
                            since: std::time::Instant::now(),
                        });
                        self.stuck = Some(id);
                    }
                    Some(id) if !stuck => {
                        state.unstick(id);
                        self.stuck = None;
                        budget.notify.notify_waiters();
                    }
                    Some(id) if state.resize_stuck(id, bytes) => {
                        budget.notify.notify_waiters();
                    }
                    _ => {}
                }
                if self.waiting_since.is_none() {
                    self.waiting_since = Some(std::time::Instant::now());
                    state.waiters += 1;
                }
            }
            let since = self.waiting_since.unwrap_or_else(std::time::Instant::now);
            if !in_turn {
                turn.await;
            } else if logged_long_wait {
                notified.await;
            } else if tokio::time::timeout(LONG_WAIT.saturating_sub(since.elapsed()), notified)
                .await
                .is_err()
            {
                logged_long_wait = true;
                let state = budget.state.lock().unwrap();
                let held = reader.queue.lock().unwrap().held;
                log::warn!(
                    "A read of {bytes} bytes has waited {:?} for the read memory budget: \
                     {} of {} bytes reserved, this reader holds {held}, {} readers holding \
                     nothing are waiting, overdraft held by {}",
                    since.elapsed(),
                    state.reserved(),
                    budget.limit,
                    state.stuck.len(),
                    match &state.overdraft {
                        None => "no query",
                        Some(overdraft) if overdraft.query == reader.query => "this query",
                        Some(_) => "another query",
                    },
                );
            }
        }
    }
}

impl Admission {
    /// Adds the time this admission waited to the budget's stats, once.
    fn stop_waiting(&mut self, state: &mut BudgetState) {
        if let Some(since) = self.waiting_since.take() {
            state.waiters -= 1;
            self.reader
                .0
                .budget
                .waited_nanos
                .fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
}

impl Drop for Admission {
    fn drop(&mut self) {
        if !self.queued {
            return;
        }
        let reader = self.reader.0.clone();
        let mut state = reader.budget.state.lock().unwrap();
        // A cancelled wait still counts as time spent waiting.
        self.stop_waiting(&mut state);
        if let Some(id) = self.stuck {
            state.unstick(id);
        }
        reader.queue.lock().unwrap().advance_past(self.ticket);
        let waiting = state.waiters > 0;
        drop(state);
        reader.turn.notify_waiters();
        if waiting {
            reader.budget.notify.notify_waiters();
        }
    }
}

/// Memory reserved by a reader; released when dropped. Internal to Lance's
/// readers; not part of the stable API.
#[doc(hidden)]
pub struct Reservation {
    reader: BudgetReader,
    // Only changed under the budget's state lock.
    bytes: AtomicU64,
    overdraft: bool,
}

impl std::fmt::Debug for Reservation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Reservation")
            .field("bytes", &self.bytes())
            .finish_non_exhaustive()
    }
}

impl Reservation {
    pub fn bytes(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }

    /// Reserve additional scratch for work already admitted. Waiting here
    /// could block the very decoder that must release the parent reservation.
    /// Both reservations share the same overdraft but can drop independently.
    ///
    /// ```
    /// # use lance_io::read_budget::Reservation;
    /// # fn example(unit: &Reservation) {
    /// let scratch = unit.reserve_intermediate(1024);
    /// assert_eq!(scratch.bytes(), 1024);
    /// drop(scratch);
    /// # }
    /// ```
    pub fn reserve_intermediate(&self, bytes: u64) -> Self {
        let reader = &self.reader.0;
        let mut state = reader.budget.state.lock().unwrap();
        let mut queue = reader.queue.lock().unwrap();
        reader
            .budget
            .grown_bytes
            .fetch_add(bytes, Ordering::Relaxed);
        self.reader
            .reserve_locked(&mut state, &mut queue, bytes, self.overdraft)
    }

    /// A reservation of `bytes`, such as an output batch decoded from this
    /// unit, taken from this one as far as it holds more than `keep` and
    /// charged without waiting for the rest. It keeps this one's overdraft.
    pub fn split_off(&self, bytes: u64, keep: u64) -> Self {
        let reader = &self.reader;
        let mut state = reader.0.budget.state.lock().unwrap();
        let mut queue = reader.0.queue.lock().unwrap();
        let moved = self.bytes().saturating_sub(keep).min(bytes);
        self.bytes.fetch_sub(moved, Ordering::Relaxed);
        state.remove(moved);
        queue.held -= moved;
        reader.reserve_locked(&mut state, &mut queue, bytes, self.overdraft)
    }

    /// Changes the reservation to `bytes` without waiting, once the actual
    /// size of the unit is known.
    pub fn resize(&self, bytes: u64) {
        let reader = &self.reader.0;
        let mut state = reader.budget.state.lock().unwrap();
        let mut queue = reader.queue.lock().unwrap();
        let old = self.bytes.swap(bytes, Ordering::Relaxed);
        state.remove(old);
        state.add(bytes);
        queue.held = queue.held - old + bytes;
        if bytes > old {
            reader
                .budget
                .grown_bytes
                .fetch_add(bytes - old, Ordering::Relaxed);
        }
        let wake = bytes < old && state.waiters > 0;
        drop(queue);
        drop(state);
        if wake {
            reader.budget.notify.notify_waiters();
        }
    }

    /// Adds `bytes` without waiting, once the unit is known to need more than
    /// it reserved.
    pub fn grow(&self, bytes: u64) {
        let reader = &self.reader.0;
        let mut state = reader.budget.state.lock().unwrap();
        let mut queue = reader.queue.lock().unwrap();
        self.bytes.fetch_add(bytes, Ordering::Relaxed);
        state.add(bytes);
        queue.held += bytes;
        reader
            .budget
            .grown_bytes
            .fetch_add(bytes, Ordering::Relaxed);
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        let reader = &self.reader.0;
        let mut state = reader.budget.state.lock().unwrap();
        let bytes = self.bytes.load(Ordering::Relaxed);
        state.remove(bytes);
        reader.queue.lock().unwrap().held -= bytes;
        let mut released = None;
        if self.overdraft {
            match state.overdraft.as_mut() {
                Some(overdraft) if overdraft.reservations > 1 => {
                    overdraft.reservations -= 1;
                }
                Some(overdraft) => {
                    overdraft.hold.0.released.store(true, Ordering::Release);
                    released = state.overdraft.take();
                }
                None => debug_assert!(false, "overdrawn reservation without an active overdraft"),
            }
        }
        let waiting = state.waiters > 0;
        drop(state);
        if let Some(overdraft) = released {
            overdraft.hold.0.notify.notify_waiters();
        }
        if waiting {
            reader.budget.notify.notify_waiters();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use futures::FutureExt;
    use rand::{Rng, SeedableRng};

    use super::*;

    const WAIT: Duration = Duration::from_millis(50);

    fn budget(limit: u64) -> Arc<ReadMemoryBudget> {
        Arc::new(ReadMemoryBudget::new(limit))
    }

    /// Waits until at least `count` admissions wait for memory.
    async fn wait_for_waiters(budget: &ReadMemoryBudget, count: usize) {
        tokio::time::timeout(Duration::from_secs(5), async {
            while budget.waiting_readers() < count {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("admissions did not start waiting");
    }

    /// Asserts that `reserve` waits: it is counted as waiting, and still is a
    /// while later.
    async fn assert_waits(
        admission: Admission,
        bytes: u64,
    ) -> tokio::task::JoinHandle<Reservation> {
        let budget = admission.reader.0.budget.clone();
        let waiting = budget.waiting_readers();
        let handle = tokio::spawn(admission.reserve(bytes));
        wait_for_waiters(&budget, waiting + 1).await;
        tokio::time::sleep(WAIT).await;
        assert!(!handle.is_finished(), "{bytes} bytes should wait");
        handle
    }

    /// A query's identity is not reused while it is held, even after its
    /// owner is dropped.
    #[test]
    fn test_query_id_outlives_its_owner() {
        let owner = Arc::new(0u64);
        let query = QueryId::of(&owner);
        assert_eq!(query, QueryId::of(&owner));
        drop(owner);
        let others: Vec<_> = (0..64).map(|_| Arc::new(0u64)).collect();
        assert!(others.iter().all(|other| QueryId::of(other) != query));
        assert_ne!(QueryId::unique(), QueryId::unique());
    }

    #[tokio::test]
    async fn cached_pages_are_bounded_and_do_not_block_the_next_unit() {
        let budget = budget(1024);
        let reader = budget.reader(QueryId::unique());
        let pages = budget.try_reserve_pages(64).unwrap();
        assert_eq!(budget.stats().peak_reserved_bytes, 64);
        assert!(budget.try_reserve_pages(1).is_none());
        let unit = reader.admission().reserve(1024).now_or_never().unwrap();
        assert_eq!(budget.reserved_bytes(), 1088);
        drop(pages);
        assert!(budget.try_reserve_pages(1).is_none());
        drop(unit);
        assert_eq!(budget.reserved_bytes(), 0);
    }

    #[test]
    fn test_unit_bytes() {
        assert_eq!(ReadMemoryBudget::new(64 << 20).unit_bytes(), 4 << 20);
        let budget = ReadMemoryBudget::new(64 << 20)
            .with_units_per_limit(4)
            .unwrap();
        assert_eq!(budget.unit_bytes(), 16 << 20);
        assert_eq!(ReadMemoryBudget::new(4 << 20).unit_bytes(), 1 << 20);
        let error = ReadMemoryBudget::new(64 << 20)
            .with_units_per_limit(0)
            .unwrap_err();
        assert!(error.to_string().contains("units_per_limit"), "{error}");
        let budget = ReadMemoryBudget::new(1)
            .with_min_unit_bytes(64 << 10)
            .unwrap();
        assert_eq!(budget.unit_bytes(), 64 << 10);
        let budget = ReadMemoryBudget::new(64 << 20)
            .with_min_unit_bytes(64 << 10)
            .unwrap();
        assert_eq!(budget.unit_bytes(), 4 << 20);
        let error = ReadMemoryBudget::new(1).with_min_unit_bytes(0).unwrap_err();
        assert!(error.to_string().contains("min_unit_bytes"), "{error}");
    }

    /// The budget reports the most it held and how long reads waited.
    #[tokio::test]
    async fn test_stats_report_the_peak_and_time_waited() {
        let budget = budget(1000);
        let reader = budget.reader(QueryId::unique());
        let first = reader.admission().reserve(500).await;
        let second = reader.admission().reserve(300).await;
        assert_eq!(budget.stats().peak_reserved_bytes, 800);
        assert_eq!(budget.stats().waited, Duration::ZERO);
        drop(second);
        budget.reset_peak();
        assert_eq!(budget.stats().peak_reserved_bytes, 500);

        // Another reader's read-ahead waits for room, and its wait is counted.
        let other = budget.reader(QueryId::unique());
        let _other_first = other.admission().reserve(1).await;
        let waiting = assert_waits(other.admission(), 400).await;
        drop(first);
        let _admitted = waiting.await.unwrap();
        assert!(budget.stats().waited > Duration::ZERO);
    }

    #[tokio::test]
    async fn test_read_ahead_waits_for_release() {
        let budget = budget(100);
        let reader = budget.reader(QueryId::unique());
        let first = reader.admission().reserve(80).await;
        let waiting = assert_waits(reader.admission(), 40).await;
        drop(first);
        let second = waiting.await.unwrap();
        assert_eq!(second.bytes(), 40);
        assert_eq!(budget.reserved_bytes(), 40);
    }

    #[tokio::test]
    async fn test_read_ahead_leaves_room_for_first_units() {
        let budget = budget(800);
        let heavy = budget.reader(QueryId::unique());
        let _held = heavy.admission().reserve(650).await;
        // Read-ahead may not go past 7/8 of the limit (700 bytes)...
        let read_ahead = assert_waits(heavy.admission(), 100).await;
        // ...but another reader's first unit still fits under the full limit.
        budget
            .reader(QueryId::unique())
            .admission()
            .reserve(100)
            .now_or_never()
            .expect("a first unit uses the room read-ahead leaves");
        read_ahead.abort();
        // A reader holding little keeps reading ahead into that room.
        let small = budget.reader(QueryId::unique());
        let _first = small.admission().reserve(40).await;
        small
            .admission()
            .reserve(40)
            .now_or_never()
            .expect("a small reader reads ahead into the room large ones leave");
    }

    /// `reader` takes the overdraft and then holds `bytes` of it, so another
    /// query's reader holding nothing whose unit does not fit must wait.
    async fn hold_overdraft(reader: &BudgetReader, bytes: u64) -> Reservation {
        let overdraft = reader
            .admission()
            .reserve(reader.0.budget.limit() + 1)
            .await;
        overdraft.resize(bytes);
        overdraft
    }

    /// Memory freed while a reader holding nothing waits goes to it, not to
    /// another reader's read-ahead, even read-ahead that fits; a stuck reader
    /// that gives up stops holding read-ahead back.
    #[rstest::rstest]
    #[tokio::test]
    async fn test_stuck_reader_goes_before_read_ahead(#[values(false, true)] gives_up: bool) {
        let budget = budget(1000);
        let _overdraft = hold_overdraft(&budget.reader(QueryId::unique()), 1).await;
        let heavy = budget.reader(QueryId::unique());
        let held = heavy.admission().reserve(500).await;
        let other = budget.reader(QueryId::unique());
        let _other_held = other.admission().reserve(1).await;
        let stuck = assert_waits(budget.reader(QueryId::unique()).admission(), 600).await;
        // 10 bytes fit, but a reader holding nothing is waiting.
        let read_ahead = assert_waits(other.admission(), 10).await;
        if gives_up {
            stuck.abort();
            assert!(stuck.await.unwrap_err().is_cancelled());
        } else {
            drop(held);
            stuck.await.unwrap();
        }
        tokio::time::timeout(Duration::from_secs(10), read_ahead)
            .await
            .expect("read-ahead stayed held back")
            .unwrap();
        assert!(budget.stuck_readers().is_empty());
    }

    /// The snapshot lists all stuck readers in arrival order. Admission skips
    /// an oversized unit until the overdraft is free, and stuck readers do
    /// not block the overdraft holder's read-ahead.
    #[tokio::test]
    async fn test_stuck_readers_served_oldest_first() {
        let budget = budget(1000);
        let holder = budget.reader(QueryId::unique());
        let _overdraft = hold_overdraft(&holder, 500).await;
        let large_query = QueryId::unique();
        let large_reader = budget.reader(large_query.clone());
        let start = Instant::now();
        let _needs_overdraft = assert_waits(large_reader.admission(), 1001).await;
        let between = Instant::now();
        let fits_reader = budget.reader(QueryId::unique());
        let fits = fits_reader
            .admission()
            .reserve(300)
            .now_or_never()
            .expect("a unit that fits waited behind one that cannot be admitted");
        let _read_ahead = fits_reader
            .admission()
            .reserve(10)
            .now_or_never()
            .expect("a unit larger than the limit held back read-ahead");
        let older_query = QueryId::unique();
        let older = assert_waits(budget.reader(older_query.clone()).admission(), 300).await;
        let both_waiting = Instant::now();
        let held_back = assert_waits(fits_reader.admission(), 10).await;

        // Read-ahead and the unit behind the oversized request wait without being stuck.
        let mut queued = Box::pin(large_reader.admission().reserve(1));
        assert!(futures::poll!(&mut queued).is_pending());
        assert_eq!(budget.waiting_readers(), 4);
        let [first, second]: [_; 2] = budget.stuck_readers().try_into().unwrap();
        assert_eq!((first.query, first.bytes), (large_query, 1001));
        assert_eq!((second.query, second.bytes), (older_query, 300));
        assert!((start..=between).contains(&first.since));
        assert!((between..=both_waiting).contains(&second.since));

        holder
            .admission()
            .reserve(10)
            .now_or_never()
            .expect("the overdraft holder was held back");
        drop(fits);
        // The freed memory fits a newcomer too, but the older reader is first.
        let newcomer = budget.reader(QueryId::unique()).admission().reserve(300);
        assert!(newcomer.now_or_never().is_none(), "a newcomer went first");
        let _older = older.await.unwrap();
        held_back.abort();
    }

    #[tokio::test]
    async fn test_reader_holding_nothing_overdraws() {
        let budget = budget(100);
        let other = budget
            .reader(QueryId::unique())
            .admission()
            .reserve(90)
            .await;
        // Does not fit, but the reader holds nothing: it takes the overdraft.
        let reader = budget.reader(QueryId::unique());
        let overdrawn = reader.admission().reserve(500).await;
        assert_eq!(budget.reserved_bytes(), 590);
        assert_eq!(budget.stats().overdrawn_bytes, 500);
        drop((other, overdrawn));
        assert_eq!(budget.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn test_split_off() {
        let budget = budget(1000);
        let unit = budget.reader(QueryId::unique()).charge(500);
        // Moved out of the unit, not added to it.
        let output = unit.split_off(50, 0);
        assert_eq!((unit.bytes(), budget.reserved_bytes()), (450, 500));
        // The unit keeps 100; the other 150 is charged.
        let more = unit.split_off(500, 100);
        assert_eq!((unit.bytes(), budget.reserved_bytes()), (100, 650));
        drop((unit, output, more));
        assert_eq!(budget.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn test_one_overdraft_at_a_time() {
        let budget = budget(100);
        let query = QueryId::unique();
        let next_query = QueryId::unique();
        let acquired = budget.wait_for_overdraft(&query);
        let next_acquired = budget.wait_for_overdraft(&next_query);
        tokio::pin!(acquired, next_acquired);
        assert!(futures::poll!(&mut acquired).is_pending());

        let first = budget.reader(query.clone()).admission().reserve(500).await;
        let hold = acquired.await;
        // Output split off an overdrawn unit keeps both its bytes and the hold.
        let output = first.split_off(50, 0);
        drop(first);
        assert_eq!(budget.reserved_bytes(), 50);
        assert!(hold.is_held());
        let released = hold.released();
        tokio::pin!(released);
        assert!(futures::poll!(&mut released).is_pending());
        assert!(futures::poll!(&mut next_acquired).is_pending());

        let waiting = budget.reader(next_query.clone()).admission().reserve(200);
        tokio::pin!(waiting);
        assert!(futures::poll!(&mut waiting).is_pending());
        drop(output);
        released.await;
        assert!(!hold.is_held());
        let _second = waiting.await;
        assert!(next_acquired.await.is_held());
        assert_eq!(budget.reserved_bytes(), 200);
    }

    #[tokio::test]
    async fn test_query_shares_its_overdraft() {
        let budget = budget(100);
        let query = QueryId::unique();
        let upstream = budget.reader(query.clone()).admission().reserve(500).await;
        // A downstream reader of the same query cannot wait for its upstream.
        let downstream = budget
            .reader(query)
            .admission()
            .reserve(300)
            .now_or_never()
            .expect("the query's own reader shares the overdraft");
        drop(upstream);
        // Still held by the downstream reservation.
        let waiting = assert_waits(budget.reader(QueryId::unique()).admission(), 200).await;
        drop(downstream);
        waiting.await.unwrap();
    }

    /// A stuck reader whose unit grows while it waits for another query's
    /// overdraft does not hold back that query's own readers, which are what
    /// release the overdraft.
    #[tokio::test]
    async fn test_grown_stuck_reader_does_not_block_the_overdraft_query() {
        let budget = budget(1000);
        let query = QueryId::unique();
        let upstream = budget.reader(query.clone()).admission().reserve(1001).await;
        let size = Arc::new(AtomicU64::new(100));
        let stuck = {
            let size = size.clone();
            let admission = budget.reader(QueryId::unique()).admission();
            tokio::spawn(admission.reserve_when(move || Some(size.load(Ordering::Relaxed))))
        };
        // Stuck at its first size, as the overdraft is held by another query.
        wait_for_waiters(&budget, 1).await;
        // The stuck unit grows past the room the overdraft holder leaves.
        size.store(200, Ordering::Relaxed);
        upstream.resize(850);
        tokio::time::sleep(WAIT).await;
        assert!(!stuck.is_finished(), "200 bytes do not fit beside 850");
        let downstream = tokio::time::timeout(
            Duration::from_secs(5),
            budget.reader(query).admission().reserve(200),
        )
        .await
        .expect("the overdraft holder's reader waited behind a reader that cannot go");
        drop((upstream, downstream));
        // Admitted at the size it has when admitted.
        assert_eq!(stuck.await.unwrap().bytes(), 200);
    }

    /// A stuck reader's unit that grows past the limit waits only for the
    /// overdraft, so other readers' read-ahead stops leaving room for it.
    #[tokio::test]
    async fn test_stuck_reader_is_resized_while_it_waits() {
        let budget = budget(1000);
        let holder = budget
            .reader(QueryId::unique())
            .admission()
            .reserve(1001)
            .await;
        let size = Arc::new(AtomicU64::new(800));
        let stuck = {
            let size = size.clone();
            let admission = budget.reader(QueryId::unique()).admission();
            tokio::spawn(admission.reserve_when(move || Some(size.load(Ordering::Relaxed))))
        };
        wait_for_waiters(&budget, 1).await;
        let [initial]: [_; 1] = budget.stuck_readers().try_into().unwrap();
        assert_eq!(initial.bytes, 800);
        size.store(1500, Ordering::Relaxed);
        holder.resize(300);
        let reader = budget.reader(QueryId::unique());
        let _first = reader.admission().reserve(100).await;
        tokio::time::timeout(Duration::from_secs(5), reader.admission().reserve(100))
            .await
            .expect("read-ahead left room for a unit larger than the limit");
        assert!(!stuck.is_finished(), "another query holds the overdraft");
        let [resized]: [_; 1] = budget.stuck_readers().try_into().unwrap();
        assert_eq!((resized.bytes, resized.since), (1500, initial.since));
        drop(holder);
        stuck.await.unwrap();
    }

    /// The overdraft holder's readers never wait for a stuck reader, even one
    /// whose consumer stopped polling it and so never takes the room it waits for.
    #[tokio::test]
    async fn test_overdraft_query_does_not_wait_for_an_unpolled_stuck_reader() {
        let budget = budget(1000);
        let query = QueryId::unique();
        let upstream = budget.reader(query.clone()).admission().reserve(1001).await;
        let mut stuck = Box::pin(budget.reader(QueryId::unique()).admission().reserve(100));
        assert!(futures::poll!(&mut stuck).is_pending());
        upstream.resize(850);
        tokio::time::timeout(
            Duration::from_secs(5),
            budget.reader(query).admission().reserve(100),
        )
        .await
        .expect("the overdraft holder's reader waited for a reader that is not polled");
    }

    #[tokio::test]
    async fn test_reader_admits_in_order() {
        let budget = budget(100);
        let reader = budget.reader(QueryId::unique());
        let held = reader.admission().reserve(50).await;
        let first = reader.admission();
        let second = reader.admission();
        // The second unit fits but must not overtake the first, which does not.
        let second = tokio::spawn(second.reserve(10));
        let first = assert_waits(first, 80).await;
        assert!(!second.is_finished());
        drop(held);
        first.await.unwrap();
        second.await.unwrap();
    }

    #[tokio::test]
    async fn test_dropped_admission_frees_its_turn() {
        let budget = budget(100);
        let reader = budget.reader(QueryId::unique());
        let held = reader.admission().reserve(70).await;
        let cancelled = reader.admission();
        let next = reader.admission();
        let cancelled = tokio::spawn(cancelled.reserve(50));
        // Already waiting behind it, the next unit is woken to take its place.
        let next = tokio::spawn(next.reserve(10));
        wait_for_waiters(&budget, 2).await;
        cancelled.abort();
        let _ = cancelled.await;
        tokio::time::timeout(Duration::from_secs(5), next)
            .await
            .expect("the next unit is first in line")
            .unwrap();
        drop(held);
    }

    #[tokio::test]
    async fn test_resize() {
        let budget = budget(100);
        let reader = budget.reader(QueryId::unique());
        let held = reader.admission().reserve(90).await;
        let waiting = assert_waits(reader.admission(), 50).await;
        held.resize(30);
        let _admitted = waiting.await.unwrap();
        held.resize(200);
        assert_eq!(budget.reserved_bytes(), 250);
        assert_eq!(budget.stats().grown_bytes, 170);
    }

    /// A wait that is cancelled still counts toward the time waited.
    #[tokio::test]
    async fn test_cancelled_wait_is_counted() {
        let budget = budget(100);
        let _held = budget
            .reader(QueryId::unique())
            .admission()
            .reserve(90)
            .await;
        let other = budget.reader(QueryId::unique());
        let _first = other.admission().reserve(1).await;
        let waiting = assert_waits(other.admission(), 50).await;
        waiting.abort();
        assert!(waiting.await.is_err());
        assert!(budget.stats().waited > Duration::ZERO);
        // The cancelled admission no longer counts as waiting.
        assert_eq!(budget.state.lock().unwrap().waiters, 0);
    }

    /// Growing never waits, even past the limit, and the growth is released
    /// with the reservation and makes later units wait.
    #[tokio::test]
    async fn test_grow() {
        let budget = budget(100);
        let reader = budget.reader(QueryId::unique());
        let held = reader.admission().reserve(50).await;
        held.grow(80);
        assert_eq!(held.bytes(), 130);
        assert_eq!(budget.reserved_bytes(), 130);
        assert_eq!(budget.stats().peak_reserved_bytes, 130);
        assert_eq!(budget.stats().grown_bytes, 80);
        let waiting = assert_waits(reader.admission(), 10).await;
        drop(held);
        let _admitted = waiting.await.unwrap();
        assert_eq!(budget.reserved_bytes(), 10);
    }

    /// Many queries with chained readers and units of every size, including
    /// units larger than the whole budget, all finish.
    #[rstest::rstest]
    #[tokio::test(flavor = "multi_thread", worker_threads = 8)]
    async fn test_concurrent_readers_never_deadlock(#[values(42, 7, 2026)] seed: u64) {
        const LIMIT: u64 = 1000;
        let budget = budget(LIMIT);
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let mut queries = Vec::new();
        for _ in 0..64 {
            let query = QueryId::unique();
            let readers: Vec<_> = (0..rng.random_range(1..=3))
                .map(|_| budget.reader(query.clone()))
                .collect();
            let units: Vec<Vec<u64>> = readers
                .iter()
                .map(|_| {
                    (0..rng.random_range(1..20))
                        .map(|_| match rng.random_range(0..10) {
                            0 => rng.random_range(LIMIT..3 * LIMIT),
                            _ => rng.random_range(1..LIMIT / 4),
                        })
                        .collect()
                })
                .collect();
            let consume_seed = rng.random();
            queries.push(tokio::spawn(run_chained_readers(
                readers,
                units,
                consume_seed,
            )));
        }
        tokio::time::timeout(
            Duration::from_secs(60),
            futures::future::try_join_all(queries),
        )
        .await
        .expect("readers deadlocked")
        .unwrap();
        assert_eq!(budget.reserved_bytes(), 0);
    }

    /// Readers chained like operators of one plan. Each step admits a unit
    /// for every reader, upstream first, and each upstream unit stays held
    /// until its downstream reader has admitted its own unit. The units are
    /// then consumed after a random delay while the next step reads ahead.
    async fn run_chained_readers(readers: Vec<BudgetReader>, units: Vec<Vec<u64>>, seed: u64) {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let max_len = units.iter().map(Vec::len).max().unwrap();
        let mut consumers = Vec::new();
        for step in 0..max_len {
            let mut step_units = Vec::new();
            for (reader, units) in readers.iter().zip(&units) {
                if let Some(&bytes) = units.get(step) {
                    step_units.push(reader.admission().reserve(bytes).await);
                }
            }
            let consume_after = Duration::from_micros(rng.random_range(0..2000));
            consumers.push(tokio::spawn(async move {
                tokio::time::sleep(consume_after).await;
                drop(step_units);
            }));
        }
        futures::future::try_join_all(consumers).await.unwrap();
    }
}
