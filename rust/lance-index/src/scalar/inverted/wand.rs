// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

#[cfg(test)]
use std::cell::Cell;
use std::cell::OnceCell;
use std::collections::BinaryHeap;
use std::fmt::Debug;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, OnceLock};

use datafusion_execution::memory_pool::MemoryReservation;
use itertools::Itertools;
use lance_core::Result;
use lance_core::utils::cpu::{Dispatch, Kernel};
use lance_core::utils::tokio::CpuCancellation;
use smallvec::SmallVec;

use crate::metrics::MetricsCollector;

use super::QueryPosting;
use super::builder::{BLOCK_SIZE, ScoredDoc};
use super::encoding::MAX_POSTING_BLOCK_SIZE;
use super::index::dequantize_doc_length;
use super::query::{FtsSearchParams, Operator};
use super::scorer::Scorer;
use super::search_memory::{FtsSearchMemory, reserve_bytes, reserve_vec};

mod bounds;
mod bulk_conjunction;
mod collector;
mod conjunction;
mod cursor;
mod disjunction;
mod doc_source;
mod intersection;
mod maxscore;
mod phrase;
mod posting;
mod posting_reuse;
pub(super) mod reqopt;
mod wide_window;

pub(super) use bounds::{
    CompetitiveFloorMode, outward_f32_upper_bound, score_sum_upper_bound,
    score_sum_upper_bound_factor,
};
pub(super) use cursor::{SingleTermCursor, WandCursor};
pub use doc_source::DocCandidate;
pub use phrase::PhraseTextMatcher;
// The pre-split `wand::` paths for these two stay valid (issue #10060) even
// though only `doc_source` itself and the tests name them, so a plain lib build
// sees no use for the restricted re-export.
#[allow(unused_imports)]
pub(super) use doc_source::{AllModernDocuments, ModernVisibility};
pub(super) use doc_source::{
    FlatDocuments, LegacyWandDocuments, ModernWandDocuments, WandDocuments,
};
#[cfg(test)]
pub(super) use posting::MemberSplit;
pub use posting::PostingIterator;
pub(super) use posting::{
    GroupedTermScorer, ModernPostingValidator, PostingSeed, validate_modern_posting_doc_ids,
    validate_modern_query_posting_doc_ids,
};

use bounds::{ScoreContribution, score_contributions_in_query_order};
use bulk_conjunction::MAX_WINDOW_GROUP_MEMBERS;
pub use collector::SearchAfterConfig;
#[cfg(test)]
pub(super) use collector::SidecarOverflowReason;
use collector::TopKCollector;
pub(super) use collector::{
    DeferredTieConfig, DeferredWandSummary, SPARSE_TIE_SIDECAR_MAX_ENTRIES, unboosted_floor,
};

const TERMINATED_DOC_ID: u64 = u64::MAX;

type NormKCache<'a> = (&'a [u8], Arc<[f32; 256]>);

/// Norm-code BM25 denominator addends (Lucene's norm cache) computed once for
/// every partition a query searches with the same scorer. Each partition
/// otherwise rebuilds the same 256 entries for its first scored window.
///
/// Every [`Wand`] given one instance must use a scorer with identical
/// [`Scorer::doc_norm`] results; the first search to need the table fills it.
#[derive(Clone, Default)]
pub struct SharedNormAddends(Arc<OnceLock<Option<Arc<[f32; 256]>>>>);

fn norm_addends<S: Scorer + ?Sized>(scorer: &S) -> Option<Arc<[f32; 256]>> {
    let mut addends = [0f32; 256];
    for (code, slot) in addends.iter_mut().enumerate() {
        *slot = scorer.doc_norm(dequantize_doc_length(code as u8))?;
    }
    Some(Arc::new(addends))
}

pub static FLAT_SEARCH_PERCENT_THRESHOLD: LazyLock<u64> = LazyLock::new(|| {
    std::env::var("LANCE_FLAT_SEARCH_PERCENT_THRESHOLD")
        .unwrap_or_else(|_| "10".to_string())
        .parse::<u64>()
        .unwrap_or(10)
});

// Bulk MAXSCORE path for top-k disjunctions (Lucene MaxScoreBulkScorer
// style). Default on: with right-sized partitions it wins by a wide margin
// (Lucene-parity latency) and its results are score-identical to the classic
// WAND loop. LANCE_FTS_MAXSCORE=0 opts back into the classic loop.
static USE_MAXSCORE_SEARCH: LazyLock<bool> =
    LazyLock::new(|| std::env::var("LANCE_FTS_MAXSCORE").as_deref() != Ok("0"));

// Bulk conjunction path for top-k AND / phrase queries: block-max window
// skipping plus a slice-level merge over decompressed blocks, replacing the
// per-doc `next()` leapfrog. Results are identical to the classic AND loop.
// LANCE_FTS_BULK_AND accepts auto (default), on/1, or off/0. Auto enables the
// bulk path for two and three clauses and for wider current-format conjunctions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum BulkAndMode {
    #[default]
    Auto,
    On,
    Off,
}

impl BulkAndMode {
    fn parse(value: &str) -> Option<Self> {
        let value = value.trim();
        if value.eq_ignore_ascii_case("auto") {
            Some(Self::Auto)
        } else if value.eq_ignore_ascii_case("on") || value == "1" {
            Some(Self::On)
        } else if value.eq_ignore_ascii_case("off") || value == "0" {
            Some(Self::Off)
        } else {
            None
        }
    }

    const fn enabled_for(self, num_clauses: usize) -> bool {
        match self {
            Self::Auto => matches!(num_clauses, 2 | 3),
            Self::On => true,
            Self::Off => false,
        }
    }
}

fn parse_tri_state_env<T: Copy + Debug>(
    var_name: &str,
    default: T,
    parse: fn(&str) -> Option<T>,
) -> T {
    match std::env::var(var_name) {
        Ok(value) => parse(&value).unwrap_or_else(|| {
            log::warn!(
                "Invalid {var_name} value {value:?}; expected auto, on/1, or off/0; \
                 falling back to {default:?}"
            );
            default
        }),
        Err(std::env::VarError::NotPresent) => default,
        Err(std::env::VarError::NotUnicode(value)) => {
            log::warn!(
                "Invalid non-Unicode {var_name} value {value:?}; expected auto, on/1, \
                 or off/0; falling back to {default:?}"
            );
            default
        }
    }
}

static BULK_AND_MODE: LazyLock<BulkAndMode> = LazyLock::new(|| {
    parse_tri_state_env("LANCE_FTS_BULK_AND", BulkAndMode::Auto, BulkAndMode::parse)
});

// Wide-window routing for bulk AND / phrase conjunctions.
//
// `LANCE_FTS_WIDE_WINDOW` is the single process-wide migration switch and
// accepts `auto` (default), `on`/`1`, or `off`/`0`:
// - `auto`: opens wide windows whenever the densest physical follower has at
//   least 4x the lead's postings and a lead block spans multiple follower
//   blocks (`wide_auto_gate`).
// - `off`/`0`: single-parameter legacy narrow-window fallback; disables wide
//   windows for all queries so callers can roll back without code changes.
// - `on`/`1`: opens wide windows for every wide-eligible query while preserving
//   every safety boundary (`2..=16` logical clauses with `>= 2` distinct
//   physical postings, no `search_after` pagination, no memory reservation, no
//   grouped terms, and compressed postings only). Ineligible queries stay on
//   the legacy narrow path.
//
// Migration and cleanup plan (1-2 releases):
// 1. Ship `LANCE_FTS_WIDE_WINDOW` with default `auto` while wide-window
//    performance on near-density queries closes the gap to legacy narrow.
// 2. Once wide windows meet parity across balanced and skewed workloads, flip
//    the default to `on` and retain `LANCE_FTS_WIDE_WINDOW=off` for 1-2
//    releases as the rollback fallback without deleting legacy narrow code.
// 3. After a clean release cycle with no rollback demand, remove legacy narrow
//    routing for wide-eligible queries (retaining narrow only for ineligible
//    queries: `>16` clauses, `search_after`, memory reservation, and groups)
//    and deprecate `LANCE_FTS_WIDE_WINDOW`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum WideWindowMode {
    Off,
    #[default]
    Auto,
    On,
}

impl WideWindowMode {
    fn parse(value: &str) -> Option<Self> {
        let value = value.trim();
        if value.eq_ignore_ascii_case("auto") {
            Some(Self::Auto)
        } else if value.eq_ignore_ascii_case("on") || value == "1" {
            Some(Self::On)
        } else if value.eq_ignore_ascii_case("off") || value == "0" {
            Some(Self::Off)
        } else {
            None
        }
    }
}

static WIDE_WINDOW_MODE: LazyLock<WideWindowMode> = LazyLock::new(|| {
    parse_tri_state_env(
        "LANCE_FTS_WIDE_WINDOW",
        WideWindowMode::Auto,
        WideWindowMode::parse,
    )
});

/// Test-only override of the bulk conjunction's wide window: `Off` never
/// opens it, `Always` opens it for every window, `Auto` follows the gate.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum WideOverride {
    Off,
    #[default]
    Auto,
    Always,
}

struct HeadPosting {
    // Iterators that are already positioned on or after the next candidate doc.
    // The heap is ordered by smallest doc id so the top element determines
    // the next target doc to consider.
    doc_id: u64,
    posting: Box<PostingIterator>,
}

impl HeadPosting {
    fn new(posting: Box<PostingIterator>) -> Self {
        let doc_id = posting.current_doc_id().unwrap_or(TERMINATED_DOC_ID);
        Self { doc_id, posting }
    }

    fn doc_id(&self) -> u64 {
        self.doc_id
    }
}

impl PartialEq for HeadPosting {
    fn eq(&self, other: &Self) -> bool {
        self.doc_id == other.doc_id
            && self.posting.approximate_upper_bound().to_bits()
                == other.posting.approximate_upper_bound().to_bits()
            && self.posting.token_id == other.posting.token_id
            && self.posting.position == other.posting.position
    }
}

impl Eq for HeadPosting {}

impl PartialOrd for HeadPosting {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeadPosting {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .doc_id
            .cmp(&self.doc_id)
            .then_with(|| {
                self.posting
                    .approximate_upper_bound()
                    .total_cmp(&other.posting.approximate_upper_bound())
            })
            .then_with(|| self.posting.token_id.cmp(&other.posting.token_id))
            .then_with(|| self.posting.position.cmp(&other.posting.position))
    }
}

struct TailPosting {
    // Iterators that lag behind the current target doc but may still help the
    // target beat the threshold if advanced to that doc.
    upper_bound: f32,
    // Used as a tie-breaker when upper bounds are equal. Lower-cost iterators
    // are cheaper to advance, so they are preferred.
    cost: usize,
    posting: Box<PostingIterator>,
}

impl TailPosting {
    fn new(upper_bound: f32, cost: usize, posting: Box<PostingIterator>) -> Self {
        Self {
            upper_bound,
            cost,
            posting,
        }
    }
}

impl PartialEq for TailPosting {
    fn eq(&self, other: &Self) -> bool {
        self.upper_bound.to_bits() == other.upper_bound.to_bits()
            && self.cost == other.cost
            && self.posting.token_id == other.posting.token_id
            && self.posting.position == other.posting.position
    }
}

#[cfg(test)]
#[derive(Default)]
struct AndWindowStats {
    windows_wide: usize,
    windows_narrow: usize,
    windows_skipped: usize,
    range_blocks_scanned: usize,
    candidates_returned: usize,
    score_first_rejections: usize,
    pairwise_intersections: usize,
    windows_sliced: usize,
    windows_frequency_pruned: usize,
    windows_with_non_essential_members: usize,
    per_document_rejections: usize,
    // Candidates on which split groups brought their non-essential members up.
    member_catch_ups: usize,
    // Groups whose members a window read for a split, past the zero-bound test.
    groups_read_for_a_split: usize,
    // Bulk windows a group's split skipped for want of an essential document.
    group_windows_without_essential: usize,
    // Members a group window moved to the shared documents instead of reading.
    group_members_probed: usize,
    // Members a group window's split left unread, summed over the windows.
    group_members_non_essential: usize,
    // Documents a group window's pass B took up.
    group_window_documents: usize,
    // Group windows under a floor that skipped the split test, and how many
    // had when the first window split.
    group_windows_split_test_skipped: usize,
    split_tests_skipped_before_a_split: Option<usize>,
    // Bulk windows a group's union ended early at one block's worth.
    group_union_cuts: usize,
    // Bulk windows under a floor that are ineligible for frequency pruning
    // (e.g., grouped lead or unsplit single-clause window).
    windows_floor_unpruned: usize,
    wide_windows: usize,
    // Gated windows whose narrow end already reaches the lead block end.
    wide_fit_windows: usize,
    // Follower blocks skipped because no candidate in them can compete.
    wide_blocks_skipped: usize,
    wide_lead_freq_decodes: usize,
}

impl Eq for TailPosting {}

impl PartialOrd for TailPosting {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TailPosting {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.upper_bound
            .total_cmp(&other.upper_bound)
            .then_with(|| other.cost.cmp(&self.cost))
            .then_with(|| other.posting.token_id.cmp(&self.posting.token_id))
            .then_with(|| other.posting.position.cmp(&self.posting.position))
    }
}

pub struct Wand<'a, S: Scorer, D: WandDocuments> {
    threshold: f32, // multiple of factor and the minimum score of the top-k documents
    /// The floor comparison in force right now. Equals `requested_floor_mode`
    /// except while the pruning threshold is held up by a *sibling* partition's
    /// floor rather than this partition's own k-th, when it goes inclusive.
    floor_mode: CompetitiveFloorMode,
    /// The mode the caller asked for, restored whenever the local cutoff
    /// overtakes the shared floor again.
    requested_floor_mode: CompetitiveFloorMode,
    operator: Operator,
    num_terms: usize,
    // Whether a clause of this search can report more than one (term,
    // frequency) pair per candidate (`PostingIterator::current_term_freqs`).
    // Fixed when the search is built, so a search without such a clause
    // collects one pair per clause with no per-clause test.
    has_grouped_terms: bool,
    // Posting iterators whose current doc id is >= the next target doc.
    // The heap top gives the smallest current doc id.
    head: BinaryHeap<HeadPosting>,
    #[allow(clippy::vec_box)]
    // Posting iterators that already match the current target doc.
    // Only these iterators participate in scoring / phrase checks for the
    // current candidate.
    lead: Vec<Box<PostingIterator>>,
    // Posting iterators that are behind the current target doc but still kept
    // in play because their score upper bound could affect the decision for the
    // current candidate.
    tail: BinaryHeap<TailPosting>,
    // Conservatively rounded sum of upper bounds for all iterators in `tail`.
    // It is maintained in f64 so candidate checks stay O(1) without allowing
    // repeated f32 add/subtract rounding to underestimate the remaining score.
    tail_max_score: f64,
    // Block-max scores are valid for all candidate docs up to this doc id.
    // `None` means the window has not been initialized yet and the next
    // candidate must refresh block-max state before making pruning decisions.
    up_to: Option<u64>,
    // First unchecked disjunction doc. Head postings may jump beyond this
    // while a clause stays parked in tail under a window-local bound.
    or_next_target: u64,
    // For conjunctions, this is the maximum attainable score for the current
    // block-max window `[target, up_to]`.
    and_max_score: f32,
    // Last conjunction doc returned to the caller. The next conjunction search
    // resumes strictly after this doc, like Lucene's `nextDoc()/advance()`.
    and_last_doc: Option<u64>,
    // Exact query-order score computed while progressively confirming a
    // conjunction candidate. This is valid only for `and_last_doc`.
    and_candidate_score: Option<f32>,
    // Score-first conjunction pruning is restricted to the current impact
    // format and scorers that expose the BM25 denominator contract.
    score_first_and_enabled: bool,
    #[cfg(test)]
    disable_score_first_and: bool,
    // Whether a group is split in the current conjunction window.
    is_member_split_active: bool,
    // Whether some group may be split in this search, decided in `new`.
    has_splittable_groups: bool,
    // The clauses' block bounds in the current window, one slot per clause,
    // for the split; empty when no group may be split.
    and_clause_bounds: Box<[f32]>,
    // Suffix sums of clause bounds for the current conjunction window. Entry
    // `i` bounds clauses `[i, num_terms)`, without subtracting prior bounds.
    score_first_and_suffix_bounds: SmallVec<[f64; 8]>,
    score_first_and_bounds_up_to: Option<u64>,
    // Inclusive candidate range where every current posting block is dense.
    // This selects score-first scheduling only; membership is still checked.
    score_first_and_dense_range: Option<(u64, u64)>,
    // Initialized only by a certified score-first candidate; cached `None`
    // avoids retrying unsupported norm tables on later candidates.
    score_first_and_norm_k: OnceCell<Option<NormKCache<'a>>>,
    #[cfg(test)]
    and_window_stats: AndWindowStats,
    // Test-only override for comparing bulk and classic conjunctions without
    // mutating the process-wide environment.
    bulk_and_mode_override: Option<BulkAndMode>,
    // Resolved once at `Wand::new` from `WIDE_WINDOW_MODE` so hot window loops
    // never touch the process environment.
    wide_window_mode: WideWindowMode,
    // Test-only override for comparing MaxScore and classic disjunction WAND
    // without mutating the process-wide environment.
    use_maxscore_override: Option<bool>,
    #[cfg(test)]
    portable_merge_kernels: bool,
    #[cfg(test)]
    bulk_and_searches: usize,
    #[cfg(test)]
    maxscore_single_essential_windows: usize,
    #[cfg(test)]
    maxscore_general_windows: usize,
    #[cfg(test)]
    maxscore_essential_blocks_skipped: usize,
    // How many windows took the top2-gap shortcut (wand.rs top2 branch),
    // as opposed to the plain single-essential path. Test-only: like the
    // counters beside it, nothing in a release build reads it.
    #[cfg(test)]
    maxscore_top2_gap_windows: usize,
    // How many times the top2-gap shortcut was declined because its span was
    // empty or sat below the window floor (GUARD 2). Test-only.
    #[cfg(test)]
    maxscore_top2_gap_empty_span: usize,
    #[cfg(test)]
    phrase_position_checks: Cell<usize>,
    documents: &'a D,
    scorer: S,
    // Shared cross-partition top-k floor. Each partition publishes its local
    // k-th score (`atomic_store_max_f32`) and prunes against the running value
    // -- a lower bound on the global k-th, so it never drops a real top-k doc.
    shared_threshold: Option<Arc<AtomicU32>>,
    initial_floor: Option<(f32, CompetitiveFloorMode)>,
    shared_norm_addends: Option<SharedNormAddends>,
    search_after: Option<SearchAfterConfig<'a>>,
    deferred_tie: Option<DeferredTieConfig>,
    deferred_summary: Option<DeferredWandSummary>,
    tiebreak_coordinates: &'a [arrow_array::UInt32Array],
    min_doc_id: u64,
    max_doc_id_exclusive: Option<u64>,
    cursor_tie_kth_row_addr: Option<Arc<AtomicU64>>,
    strict_prefix_of_cursor: bool,
    partition_min_row_addr: Option<u64>,
    local_cursor_tier_saturated: bool,
    memory: Option<&'a FtsSearchMemory>,
    candidate_memory: Option<&'a MemoryReservation>,
    scratch: Option<MemoryReservation>,
    // Checked once per scored window or, where there are no windows, per
    // candidate, so a search nobody waits for stops early.
    cancellation: CpuCancellation,
}

/// Monotonically raise an f32 stored in an `AtomicU32` to `val`. CAS loop (not a
/// bit-max) so it stays correct for negative scores -- BM25 idf can go negative.
pub(in crate::scalar::inverted) fn atomic_store_max_f32(slot: &AtomicU32, val: f32) {
    if !val.is_finite() {
        return;
    }
    let mut cur = slot.load(Ordering::Relaxed);
    while val > f32::from_bits(cur) {
        match slot.compare_exchange_weak(cur, val.to_bits(), Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
}

/// Exact upper bound on the transient heap allocations made inside `Wand::new`
/// while consuming `num_postings` from an incoming `Vec<PostingIterator>`
/// (before `Wand::with_memory_handoff` takes ownership and shrinks away the
/// consumed `Vec` reservation).
pub(in crate::scalar::inverted) fn wand_conversion_overlap_bytes(
    operator: Operator,
    num_postings: usize,
) -> usize {
    let boxed_iterators = num_postings.saturating_mul(size_of::<PostingIterator>());
    let container_slots = match operator {
        Operator::And => num_postings
            .saturating_mul(size_of::<Box<PostingIterator>>().saturating_add(size_of::<f32>())),
        Operator::Or => num_postings.saturating_mul(size_of::<HeadPosting>()),
    };
    boxed_iterators.saturating_add(container_slots)
}

// we were using row id as doc id in the past, which is u64,
// but now we are using the index as doc id, which is u32.
// so here WAND is a generic struct that can be used for both u32 and u64 doc ids.
impl<'a, S: Scorer, D: WandDocuments> Wand<'a, S, D> {
    pub(crate) fn new(
        operator: Operator,
        postings: impl Iterator<Item = PostingIterator>,
        documents: &'a D,
        scorer: S,
    ) -> Self {
        let cap = postings.size_hint().0;
        let mut head = if operator == Operator::Or {
            BinaryHeap::with_capacity(cap)
        } else {
            BinaryHeap::new()
        };
        let mut lead = if operator == Operator::And {
            Vec::with_capacity(cap)
        } else {
            Vec::new()
        };
        let mut has_grouped_terms = false;
        for posting in postings {
            if posting.current_doc_id().is_none() {
                continue;
            }
            has_grouped_terms |= posting.has_grouped_terms();
            let posting = Box::new(posting);
            if operator == Operator::And {
                lead.push(posting);
            } else {
                head.push(HeadPosting::new(posting));
            }
        }
        if operator == Operator::And {
            lead.sort_unstable_by_key(|posting| posting.cost());
        }
        // `lead` keeps this order for the search, so the shortest clause (a
        // group counted whole) is known here and each group's split decided once.
        let mut has_splittable_groups = false;
        if operator == Operator::And && has_grouped_terms && lead.len() >= 2 {
            let shortest_clause_cost = lead.first().map_or(0, |posting| posting.cost());
            for posting in &mut lead {
                has_splittable_groups |= posting.allow_member_split(|least_member_cost| {
                    conjunction::member_split_may_shorten(least_member_cost, shortest_clause_cost)
                });
            }
        }
        // Allocated once, so no window allocates, and charged in `with_memory`.
        let and_clause_bounds = if has_splittable_groups {
            vec![0.0; lead.len()].into_boxed_slice()
        } else {
            Box::default()
        };

        let score_first_and_enabled = operator == Operator::And
            && matches!(lead.len(), 4 | 5)
            && lead.iter().enumerate().all(|(index, posting)| {
                lead[..index]
                    .iter()
                    .all(|prior| prior.token_id != posting.token_id)
            })
            && lead.iter().all(|posting| {
                !posting.has_grouped_terms()
                    && !posting.use_scorer_upper_bound
                    && posting.query_weight.is_finite()
                    && posting.query_weight >= 0.0
                    && match &posting.list {
                        QueryPosting::Compressed(list) => {
                            list.block_size == MAX_POSTING_BLOCK_SIZE && list.impacts.is_some()
                        }
                        QueryPosting::Singleton(singleton) => {
                            singleton.block_size == MAX_POSTING_BLOCK_SIZE
                                && singleton.impact_norm.is_some()
                        }
                        QueryPosting::Plain(_) => false,
                    }
            })
            && scorer
                .doc_norm(1)
                .is_some_and(|norm| norm.is_finite() && norm >= 0.0);

        Self {
            // Standalone leaf top-k keeps its established exclusive floor.
            // Composable cursors switch to an inclusive floor because their
            // downstream collector applies the final document-key tie-breaker.
            threshold: 0.0,
            floor_mode: CompetitiveFloorMode::Exclusive,
            requested_floor_mode: CompetitiveFloorMode::Exclusive,
            operator,
            num_terms: if operator == Operator::And {
                lead.len()
            } else {
                head.len()
            },
            has_grouped_terms,
            head,
            lead,
            tail: BinaryHeap::new(),
            tail_max_score: 0.0,
            up_to: None,
            or_next_target: 0,
            and_max_score: f32::INFINITY,
            and_last_doc: None,
            and_candidate_score: None,
            score_first_and_enabled,
            #[cfg(test)]
            disable_score_first_and: false,
            is_member_split_active: false,
            has_splittable_groups,
            and_clause_bounds,
            score_first_and_suffix_bounds: SmallVec::new(),
            score_first_and_bounds_up_to: None,
            score_first_and_dense_range: None,
            score_first_and_norm_k: OnceCell::new(),
            #[cfg(test)]
            and_window_stats: AndWindowStats::default(),
            bulk_and_mode_override: None,
            wide_window_mode: *WIDE_WINDOW_MODE,
            use_maxscore_override: None,
            #[cfg(test)]
            portable_merge_kernels: false,
            #[cfg(test)]
            bulk_and_searches: 0,
            #[cfg(test)]
            maxscore_single_essential_windows: 0,
            #[cfg(test)]
            maxscore_general_windows: 0,
            #[cfg(test)]
            maxscore_essential_blocks_skipped: 0,
            #[cfg(test)]
            maxscore_top2_gap_windows: 0,
            #[cfg(test)]
            maxscore_top2_gap_empty_span: 0,
            #[cfg(test)]
            phrase_position_checks: Cell::new(0),
            documents,
            scorer,
            shared_threshold: None,
            initial_floor: None,
            shared_norm_addends: None,
            search_after: None,
            deferred_tie: None,
            deferred_summary: None,
            tiebreak_coordinates: &[],
            min_doc_id: 0,
            max_doc_id_exclusive: None,
            cursor_tie_kth_row_addr: None,
            strict_prefix_of_cursor: false,
            partition_min_row_addr: None,
            local_cursor_tier_saturated: false,
            memory: None,
            candidate_memory: None,
            scratch: None,
            cancellation: CpuCancellation::current(),
        }
    }

    #[cfg(test)]
    pub(super) fn with_memory(
        self,
        memory: Option<&'a FtsSearchMemory>,
        candidates: Option<&'a MemoryReservation>,
    ) -> Result<Self> {
        self.with_memory_handoff(memory, candidates, None)
    }

    pub(super) fn with_memory_handoff(
        mut self,
        memory: Option<&'a FtsSearchMemory>,
        candidates: Option<&'a MemoryReservation>,
        handoff: Option<MemoryReservation>,
    ) -> Result<Self> {
        if let Some(memory) = memory {
            let actual_bytes = self.head.capacity() * size_of::<HeadPosting>()
                + self.lead.capacity() * size_of::<Box<PostingIterator>>()
                + self.num_terms * size_of::<PostingIterator>()
                + self.and_clause_bounds.len() * size_of::<f32>();
            let scratch = match handoff {
                Some(reservation) => {
                    let current = reservation.size();
                    if actual_bytes > current {
                        reserve_bytes(Some(&reservation), actual_bytes - current)?;
                    } else if current > actual_bytes {
                        reservation.shrink(current - actual_bytes);
                    }
                    reservation
                }
                None => {
                    let scratch = memory.reservation();
                    reserve_bytes(Some(&scratch), actual_bytes)?;
                    scratch
                }
            };
            self.scratch = Some(scratch);
        }
        self.memory = memory;
        self.candidate_memory = candidates;
        Ok(self)
    }

    // Classic disjunction moves each boxed posting among these three buffers.
    // Reserve their full term capacity only when this path is selected.
    fn prepare_disjunction(&mut self) -> Result<()> {
        if self.operator == Operator::Or
            && let Some(scratch) = self.scratch.as_ref()
        {
            let lead_growth = self.num_terms.saturating_sub(self.lead.capacity());
            let tail_growth = self.num_terms.saturating_sub(self.tail.capacity());
            reserve_bytes(
                Some(scratch),
                lead_growth * size_of::<Box<PostingIterator>>()
                    + tail_growth * size_of::<TailPosting>(),
            )?;
            self.lead
                .reserve_exact(self.num_terms.saturating_sub(self.lead.len()));
            self.tail
                .reserve_exact(self.num_terms.saturating_sub(self.tail.len()));
        }
        Ok(())
    }

    /// Test hook: force one conjunction mode so parity tests can compare bulk
    /// and classic search within one process.
    #[cfg(test)]
    fn with_bulk_and_mode(mut self, mode: BulkAndMode) -> Self {
        self.bulk_and_mode_override = Some(mode);
        self
    }

    /// Test hook: force the bulk conjunction's wide window on or off.
    #[cfg(test)]
    fn with_bulk_and_wide(mut self, wide: WideOverride) -> Self {
        self.wide_window_mode = match wide {
            WideOverride::Off => WideWindowMode::Off,
            WideOverride::Auto => WideWindowMode::Auto,
            WideOverride::Always => WideWindowMode::On,
        };
        self
    }

    /// Test hook: configure the production `WideWindowMode` without mutating
    /// process-wide environment variables.
    #[cfg(test)]
    fn with_wide_window_mode(mut self, mode: WideWindowMode) -> Self {
        self.wide_window_mode = mode;
        self
    }

    /// Test hook: force MaxScore on or off so parity tests can compare MaxScore
    /// and classic WAND disjunctions within one process.
    #[cfg(test)]
    fn with_use_maxscore(mut self, enabled: bool) -> Self {
        self.use_maxscore_override = Some(enabled);
        self
    }

    /// Test hook: run the bulk-AND merges with their portable kernels, which
    /// an AVX2 host would otherwise never select.
    #[cfg(test)]
    fn with_portable_merge_kernels(mut self) -> Self {
        self.portable_merge_kernels = true;
        self
    }

    /// The bulk-AND merge kernel `dispatch` selects for this host, or its
    /// portable kernel when a test asks for it.
    #[inline(always)]
    fn merge_kernel<F: Copy>(&self, dispatch: &'static Dispatch<F>) -> Kernel<F> {
        #[cfg(test)]
        if self.portable_merge_kernels {
            return dispatch
                .candidates()
                .last()
                .and_then(|portable| portable.kernel())
                .expect("the last candidate needs no CPU features");
        }
        dispatch.get()
    }

    /// Test hook for old/new score-first parity in one process.
    #[cfg(test)]
    fn with_score_first_and(mut self, enabled: bool) -> Self {
        self.disable_score_first_and = !enabled;
        self
    }

    fn with_floor_mode(mut self, mode: CompetitiveFloorMode) -> Self {
        self.floor_mode = mode;
        self.requested_floor_mode = mode;
        self
    }

    /// Configure exact `(score DESC, _rowaddr ASC)` search-after pagination,
    /// forcing [`CompetitiveFloorMode::Inclusive`] so equal-score ties are
    /// never pruned by WAND, MaxScore, or BulkConjunction kernels.
    #[cfg(test)]
    pub(crate) fn with_search_after(self, config: SearchAfterConfig<'a>) -> Self {
        self.with_search_after_monotonic(config, false)
    }

    /// Configure exact `(score DESC, rank_key ASC)` search, allowing local
    /// [`CompetitiveFloorMode::Exclusive`] pruning when `monotonic_local_rank_key`
    /// proves that ascending `doc_id` implies strictly increasing final rank key
    /// within this partition. Cross-partition sibling floors remain
    /// [`CompetitiveFloorMode::Inclusive`] via `update_threshold` and
    /// `raise_to_shared_floor`.
    pub(crate) fn with_search_after_monotonic(
        mut self,
        config: SearchAfterConfig<'a>,
        monotonic_local_rank_key: bool,
    ) -> Self {
        let mode = if monotonic_local_rank_key {
            CompetitiveFloorMode::Exclusive
        } else {
            CompetitiveFloorMode::Inclusive
        };
        self.search_after = Some(config);
        self.floor_mode = mode;
        self.requested_floor_mode = mode;
        self
    }

    /// Configure deferred tie-preserving top-k collection with bounded sidecar
    /// + local `Overflow-to-Exclusive` pruning, keeping sibling floors Inclusive.
    pub(in crate::scalar::inverted) fn with_deferred_tie(
        mut self,
        config: DeferredTieConfig,
    ) -> Self {
        self.deferred_tie = Some(config);
        self.floor_mode = CompetitiveFloorMode::Inclusive;
        self.requested_floor_mode = CompetitiveFloorMode::Inclusive;
        self
    }

    pub(in crate::scalar::inverted) fn take_deferred_summary(&mut self) -> DeferredWandSummary {
        self.deferred_summary.take().unwrap_or_default()
    }

    fn new_collector(&self, limit: usize, initial_capacity: usize) -> TopKCollector<'a> {
        TopKCollector::new_with_options(
            limit,
            initial_capacity,
            self.search_after,
            self.deferred_tie,
            self.tiebreak_coordinates,
            self.memory,
            self.candidate_memory,
        )
    }

    fn finish_collector(
        &mut self,
        candidates: TopKCollector<'a>,
    ) -> Result<Vec<DocCandidate<D::Candidate>>> {
        let (hits, summary) = candidates
            .into_candidates_with_summary(|key| self.documents.candidate_from_key(key))?;
        self.deferred_summary = summary;
        Ok(hits)
    }

    pub(crate) fn with_tiebreak_coordinates(
        mut self,
        coordinates: &'a [arrow_array::UInt32Array],
    ) -> Self {
        self.tiebreak_coordinates = coordinates;
        self
    }

    /// Share one cross-partition top-k floor across a query's partitions.
    pub(crate) fn with_shared_threshold(mut self, shared: Arc<AtomicU32>) -> Self {
        self.shared_threshold = Some(shared);
        self
    }

    /// Seed an initial competitive floor `(floor, mode)` from previously
    /// scanned monotonic runs in the same partition.
    ///
    /// Must be called after `with_search_after_monotonic` so `self.floor_mode`
    /// starts at `mode`. Non-positive, subnormal, or non-finite floors are
    /// ignored conservatively.
    pub(crate) fn with_initial_floor(mut self, floor: f32, mode: CompetitiveFloorMode) -> Self {
        if floor.is_finite() && floor > 0.0 && !floor.is_subnormal() {
            self.initial_floor = Some((floor, mode));
            self.threshold = floor;
            self.floor_mode = mode;
        }
        self
    }

    /// Share one norm addend table across a query's partitions. The caller
    /// must pass the same table only to searches whose scorers agree on
    /// [`Scorer::doc_norm`].
    pub(crate) fn with_shared_norm_addends(mut self, shared: SharedNormAddends) -> Self {
        self.shared_norm_addends = Some(shared);
        self
    }

    /// Restrict this search to local document IDs in `[min_doc_id, max_doc_id_exclusive)`.
    ///
    /// Callers setting `min_doc_id > 0` must have already sought all postings to
    /// `min_doc_id` before constructing `Wand`. `max_doc_id_exclusive` is enforced
    /// directly by every search kernel (`Wand::search`, `flat_search`,
    /// `maxscore_search`, `and_bulk_search`, and `and_group_window_search`).
    pub(crate) fn with_doc_id_range(
        mut self,
        min_doc_id: u64,
        max_doc_id_exclusive: Option<u64>,
    ) -> Self {
        self.min_doc_id = min_doc_id;
        self.max_doc_id_exclusive = max_doc_id_exclusive;
        self
    }

    /// Attach cross-partition cursor-tie saturation pruning for monotonic
    /// `_rowaddr`-domain search-after queries.
    pub(crate) fn with_cursor_tie_pruning(
        mut self,
        shared_kth_row_addr: Arc<AtomicU64>,
        strict_prefix_of_cursor: bool,
        partition_min_row_addr: Option<u64>,
    ) -> Self {
        self.cursor_tie_kth_row_addr = Some(shared_kth_row_addr);
        self.strict_prefix_of_cursor = strict_prefix_of_cursor;
        self.partition_min_row_addr = partition_min_row_addr;
        self
    }

    /// Whether this search filled its bounded top-k heap at the exact exclusive
    /// cursor score tier under a strictly monotonic local `_rowaddr` order,
    /// proving no later document in this partition (and no prefix document with
    /// `_rowaddr <= cursor.row_addr`) can displace any collected candidate.
    pub(crate) fn local_cursor_tier_saturated(&self) -> bool {
        self.local_cursor_tier_saturated
    }

    /// Return `true` if a sibling partition has already saturated the bounded
    /// top-k heap at the exact cursor score tier with `_rowaddr`s strictly
    /// dominating every remaining document in this search.
    #[inline]
    pub(super) fn cursor_tie_prunes_remaining(&self) -> bool {
        let Some(shared) = self.cursor_tie_kth_row_addr.as_ref() else {
            return false;
        };
        let shared_kth = shared.load(Ordering::Acquire);
        if shared_kth == u64::MAX {
            return false;
        }
        self.strict_prefix_of_cursor
            || self
                .partition_min_row_addr
                .is_some_and(|min_addr| min_addr > shared_kth)
    }

    /// Centralized post-insert threshold & cursor-tie saturation update shared
    /// across all five search kernels.
    ///
    /// Returns `true` when the local search has provably saturated its bounded
    /// top-k heap at the exact cursor score tier under a strictly monotonic
    /// local rank-key order and should break out immediately.
    #[inline]
    fn on_candidate_inserted(&mut self, candidates: &TopKCollector<'_>, wand_factor: f32) -> bool {
        if let Some(update) = candidates.threshold_update(self.requested_floor_mode) {
            self.update_threshold_with_shared(
                update.local_kth,
                update.shared_kth,
                update.local_mode,
                wand_factor,
            );
        }
        if self.requested_floor_mode == CompetitiveFloorMode::Exclusive
            && let Some(kth_row_addr) = candidates.kth_cursor_tie_row_addr()
        {
            if let Some(shared) = self.cursor_tie_kth_row_addr.as_ref() {
                shared.fetch_min(kth_row_addr, Ordering::AcqRel);
            }
            self.local_cursor_tier_saturated = true;
            return true;
        }
        false
    }

    /// Whether a conjunction window upper bound is below the active floor.
    ///
    /// Ordinary queries preserve the historical `max_score < self.threshold`
    /// check so wide-window and frequency-prune entry on exact equality stay
    /// unchanged. Under `search_after` or `deferred_tie`, respect `self.floor_mode`
    /// so monotonic/overflow exclusive pruning rejects equal-score windows once
    /// `threshold` is set.
    #[inline]
    pub(super) fn and_window_upper_bound_rejected(&self, max_score: f32) -> bool {
        if self.search_after.is_some() || self.deferred_tie.is_some() {
            self.threshold > 0.0
                && self
                    .floor_mode
                    .rejects_upper_bound(f64::from(max_score), self.threshold)
        } else {
            max_score < self.threshold
        }
    }

    /// Per-search norm→BM25-denominator cache (Lucene's norm cache): the doc
    /// byte-norm slab plus the 256 possible denominator addends. Available
    /// when the DocSet scores quantized (256-document-block partitions) and the scorer
    /// factors `doc_weight` as `(K1+1)*freq/(freq + addend)`. Scoring through
    /// the cache is bit-identical to `scorer.doc_weight`, because both
    /// evaluate the same expressions on the same quantized lengths.
    fn norm_k_cache(&self) -> Option<NormKCache<'a>> {
        let norms = self.documents.scoring_norms()?;
        let addends = match &self.shared_norm_addends {
            Some(shared) => shared
                .0
                .get_or_init(|| norm_addends(&self.scorer))
                .clone()?,
            None => norm_addends(&self.scorer)?,
        };
        Some((norms, addends))
    }

    /// Set the pruning threshold from this partition's k-th best, raised to the
    /// shared cross-partition floor when one is attached.
    ///
    /// A threshold standing at this partition's own k-th prunes exclusively: a
    /// candidate tying it arrives later in doc id order and so loses to the
    /// incumbent under `(score DESC, doc id ASC)`. A threshold held up by a
    /// *sibling's* floor cannot say that. The sibling only proves some other
    /// partition holds k candidates at that score, and whether a tie beats them
    /// is decided by partition ordinal in the cross-partition merge -- which
    /// never gets the chance if the candidate is pruned before it is scored.
    /// So the floor goes inclusive for exactly as long as a sibling is holding
    /// it up, and reverts the moment the local cutoff overtakes it.
    #[cfg(test)]
    fn update_threshold(&mut self, local_kth: f32, wand_factor: f32) {
        self.update_threshold_with_shared(
            local_kth,
            local_kth,
            self.requested_floor_mode,
            wand_factor,
        );
    }

    fn update_threshold_with_shared(
        &mut self,
        local_kth: f32,
        shared_kth: f32,
        local_mode: CompetitiveFloorMode,
        wand_factor: f32,
    ) {
        let mut t = local_kth * wand_factor;
        self.floor_mode = local_mode;
        if let Some((init_t, init_mode)) = self.initial_floor {
            if init_t > t {
                t = init_t;
                self.floor_mode = init_mode;
            } else if init_t == t && init_mode == CompetitiveFloorMode::Exclusive {
                self.floor_mode = CompetitiveFloorMode::Exclusive;
            }
        }
        if let Some(shared) = self.shared_threshold.as_ref() {
            atomic_store_max_f32(shared, shared_kth);
            let g = f32::from_bits(shared.load(Ordering::Relaxed)) * wand_factor;
            if g > t {
                t = g;
                // Held up by a sibling, not by our own k-th: admit equal scores
                // so the merge can rank them on the partition ordinal.
                self.floor_mode = CompetitiveFloorMode::Inclusive;
            }
        }
        if self.score_first_and_enabled && self.threshold <= 0.0 && t > 0.0 {
            // A zero-floor window did not prepare block bounds. Force the next
            // conjunction candidate to establish a score-first window.
            self.up_to = None;
            self.invalidate_score_first_and_window();
        }
        self.threshold = t;
    }

    /// Raise the local threshold to the shared cross-partition floor, picking up
    /// updates published by sibling partitions.
    fn raise_to_shared_floor(&mut self, wand_factor: f32) {
        if let Some(shared) = self.shared_threshold.as_ref() {
            let g = f32::from_bits(shared.load(Ordering::Relaxed)) * wand_factor;
            if g > self.threshold {
                if self.score_first_and_enabled && self.threshold <= 0.0 && g > 0.0 {
                    self.up_to = None;
                    self.invalidate_score_first_and_window();
                }
                self.threshold = g;
                // This floor is a sibling's, so it cannot rule out a tie here;
                // see `update_threshold`.
                self.floor_mode = CompetitiveFloorMode::Inclusive;
            }
        }
    }

    // search the top-k documents that contain the query
    // returns the row_id, frequency and doc length
    pub(crate) fn search(
        &mut self,
        params: &FtsSearchParams,
        metrics: &dyn MetricsCollector,
    ) -> Result<Vec<DocCandidate<D::Candidate>>> {
        let limit = params.limit.unwrap_or(usize::MAX);
        if limit == 0 || self.max_doc_id_exclusive == Some(0) || self.cursor_tie_prunes_remaining()
        {
            return Ok(vec![]);
        }

        if params.phrase_slop.is_some() {
            self.invalidate_score_first_and_window();
            self.score_first_and_enabled = false;
        }

        if self.operator == Operator::Or
            && let Some((num_docs_selected, documents)) = self
                .documents
                .sorted_flat_documents_in_range(self.min_doc_id, self.max_doc_id_exclusive)
            && num_docs_selected.saturating_mul(100)
                <= (*FLAT_SEARCH_PERCENT_THRESHOLD as usize).saturating_mul(self.documents.len())
        {
            return self.flat_search_sorted(params, documents, metrics);
        }

        if self.operator == Operator::Or
            && let Some((num_docs_selected, documents)) = self.documents.flat_documents()
            && num_docs_selected.saturating_mul(100)
                <= (*FLAT_SEARCH_PERCENT_THRESHOLD as usize).saturating_mul(self.documents.len())
        {
            return self.flat_search(params, documents, metrics);
        }

        // Top-k disjunctions over compressed lists can opt into the bulk
        // MAXSCORE path (Lucene MaxScoreBulkScorer style): it streams whole
        // blocks of the essential clauses into a window accumulator instead of
        // advancing doc-at-a-time through a heap.
        if self.use_maxscore_override.unwrap_or(*USE_MAXSCORE_SEARCH)
            && self.operator == Operator::Or
            && params.phrase_slop.is_none()
            && !self.head.is_empty()
            && self.head.iter().all(|posting| {
                posting.posting.is_compressed() && !posting.posting.has_grouped_terms()
            })
        {
            return self.maxscore_search(params, metrics);
        }

        // Top-k conjunctions (AND and phrase) over compressed lists use the
        // bulk path: the same block-max window pruning, but candidates come
        // from a slice-level merge over decompressed blocks instead of per-doc
        // `next()` leapfrogging through boxed iterators. An AND or a phrase
        // may hold one same-position group of two members beside other clauses
        // (an identifier and its subword under `preserve_original`, or a fuzzy
        // term with two expansions), which the bulk path reads through its
        // members.
        // An AND of same-position groups only, such as fuzzy terms or
        // identifiers under `preserve_original`, streams each group's members
        // into a window accumulator instead. Its window skip rejects only
        // documents the per-document rule rejects when no member weighs below
        // zero (an idf from drifted statistics can).
        let is_group_window = self.operator == Operator::And
            && params.phrase_slop.is_none()
            && self.lead.len() >= 2
            && self.lead.iter().all(|posting| {
                posting.is_compressed()
                    && (2..=MAX_WINDOW_GROUP_MEMBERS).contains(&posting.group_members().len())
                    && (posting.group_members().iter()).all(|member| member.query_weight >= 0.0)
            });
        if self.operator == Operator::And
            && !self.lead.is_empty()
            && self.lead.iter().all(|posting| {
                posting.is_compressed()
                    && (!posting.has_grouped_terms()
                        || posting.group_members().len() == 2
                        || is_group_window)
            })
            && (!self.has_grouped_terms
                || is_group_window
                || (self.lead.len() >= 2
                    && self
                        .lead
                        .iter()
                        .filter(|posting| posting.has_grouped_terms())
                        .count()
                        == 1))
            && {
                let mode = self
                    .bulk_and_mode_override
                    .unwrap_or_else(|| *BULK_AND_MODE);
                mode.enabled_for(self.lead.len())
                    || (mode == BulkAndMode::Auto
                        && self.lead.len() >= 4
                        && self.lead.iter().all(|posting| posting.has_impacts()))
            }
        {
            #[cfg(test)]
            {
                self.bulk_and_searches += 1;
            }
            if is_group_window {
                return self.and_group_window_search(params, metrics);
            }
            return self.and_bulk_search(params, metrics);
        }

        self.prepare_disjunction()?;
        let mut candidates = self.new_collector(limit, std::cmp::min(limit, BLOCK_SIZE * 10));
        let mut num_comparisons = 0;
        loop {
            self.raise_to_shared_floor(params.wand_factor);
            if self.cursor_tie_prunes_remaining() {
                break;
            }
            let Some((doc, and_score)) = self.next()? else {
                break;
            };
            if self
                .max_doc_id_exclusive
                .is_some_and(|max| doc.doc_id() >= max)
            {
                break;
            }
            num_comparisons += 1;

            let posting_doc_id = doc.doc_id();
            let Some(document_key) = self.documents.document_key(&doc) else {
                if self.operator == Operator::Or {
                    self.push_back_leads(doc.doc_id() + 1);
                }
                continue;
            };

            let doc_length = self.documents.doc_length(&doc);

            let score = if self.operator == Operator::Or {
                self.advance_all_tail(doc.doc_id(), None, None);
                if let Some(slop) = params.phrase_slop {
                    // Only front-load the BM25 total when a floor exists: with
                    // no floor the skip cannot fire, and scoring before
                    // position confirmation would make every position-failing
                    // candidate pay for a score it never uses.
                    let early_score =
                        (self.threshold > 0.0).then(|| self.score_in_query_order(doc_length));
                    if early_score
                        .is_some_and(|score| self.exclusive_score_cannot_beat_floor(score))
                    {
                        self.push_back_leads(doc.doc_id() + 1);
                        continue;
                    }
                    if !self.check_positions(slop)? {
                        self.push_back_leads(doc.doc_id() + 1);
                        continue;
                    }
                    early_score.unwrap_or_else(|| self.score_in_query_order(doc_length))
                } else {
                    self.score_in_query_order(doc_length)
                }
            } else {
                self.advance_all_tail(doc.doc_id(), None, None);
                if let Some(slop) = params.phrase_slop {
                    // Only front-load the BM25 total when a floor exists: with
                    // no floor the skip cannot fire, and scoring before
                    // position confirmation would make every position-failing
                    // candidate pay for a score it never uses.
                    let early_score = (self.threshold > 0.0).then(|| {
                        if self.and_candidate_score.is_some() {
                            and_score
                        } else {
                            self.score_in_query_order(doc_length)
                        }
                    });
                    if early_score
                        .is_some_and(|score| self.exclusive_score_cannot_beat_floor(score))
                    {
                        continue;
                    }
                    if !self.check_positions(slop)? {
                        continue;
                    }
                    early_score.unwrap_or_else(|| {
                        if self.and_candidate_score.is_some() {
                            and_score
                        } else {
                            self.score_in_query_order(doc_length)
                        }
                    })
                } else if self.and_candidate_score.is_some() {
                    and_score
                } else {
                    self.score_in_query_order(doc_length)
                }
            };

            if self.insert_candidate(
                &mut candidates,
                ScoredDoc::new(document_key, score),
                doc_length,
                posting_doc_id,
            )? && self.on_candidate_inserted(&candidates, params.wand_factor)
            {
                break;
            }
            if self.operator == Operator::Or {
                self.push_back_leads(doc.doc_id() + 1);
            }
        }
        metrics.record_comparisons(num_comparisons);

        self.finish_collector(candidates)
    }

    fn flat_search(
        &mut self,
        params: &FtsSearchParams,
        documents: Box<dyn Iterator<Item = (u64, u64)> + '_>,
        metrics: &dyn MetricsCollector,
    ) -> Result<Vec<DocCandidate<D::Candidate>>> {
        let limit = params.limit.unwrap_or(usize::MAX);
        if limit == 0 || self.max_doc_id_exclusive == Some(0) || self.cursor_tie_prunes_remaining()
        {
            return Ok(vec![]);
        }

        // Posting iterators are forward-only, so selected DocIds are sorted
        // before driving the sparse executor.
        let min_doc_id = self.min_doc_id;
        let max_doc_id_exclusive = self.max_doc_id_exclusive;
        let in_range = |doc_id: u64| {
            doc_id >= min_doc_id && max_doc_id_exclusive.is_none_or(|max| doc_id < max)
        };
        let selected_memory = self.memory.map(FtsSearchMemory::reservation);
        let documents = if selected_memory.is_some() {
            let mut selected = Vec::new();
            for document in documents {
                if !in_range(document.0) {
                    continue;
                }
                reserve_vec(&mut selected, 1, selected_memory.as_ref())?;
                selected.push(document);
            }
            selected.sort_unstable();
            selected
        } else {
            documents
                .filter(|(doc_id, _)| in_range(*doc_id))
                .sorted_unstable()
                .collect::<Vec<_>>()
        };
        self.flat_search_sorted(params, documents, metrics)
    }

    fn flat_search_sorted(
        &mut self,
        params: &FtsSearchParams,
        documents: impl IntoIterator<Item = (u64, u64)>,
        metrics: &dyn MetricsCollector,
    ) -> Result<Vec<DocCandidate<D::Candidate>>> {
        let limit = params.limit.unwrap_or(usize::MAX);
        if limit == 0 || self.max_doc_id_exclusive == Some(0) || self.cursor_tie_prunes_remaining()
        {
            return Ok(vec![]);
        }

        self.prepare_disjunction()?;
        let is_compressed = self
            .head
            .peek()
            .map(|posting| {
                matches!(
                    posting.posting.list,
                    QueryPosting::Compressed(_) | QueryPosting::Singleton(_)
                )
            })
            .or_else(|| {
                self.lead.first().map(|posting| {
                    matches!(
                        posting.list,
                        QueryPosting::Compressed(_) | QueryPosting::Singleton(_)
                    )
                })
            })
            .unwrap_or(false);

        let mut num_comparisons = 0;
        let mut candidates = self.new_collector(limit, 0);
        for (doc_id, document_key) in documents {
            self.cancellation.check()?;
            if self.search_after.is_some() || self.deferred_tie.is_some() {
                self.raise_to_shared_floor(params.wand_factor);
                if self.cursor_tie_prunes_remaining() {
                    break;
                }
            }
            num_comparisons += 1;
            self.move_head_before_target_to_tail(doc_id);
            self.move_head_doc_to_lead(doc_id);

            if self.lead.is_empty() && self.tail.is_empty() {
                continue;
            }

            if !self.can_target_beat_threshold(doc_id) {
                self.advance_tail_and_lead_to_head(doc_id + 1);
                continue;
            }

            self.collect_tail_matches(doc_id);

            if self.operator == Operator::And && self.lead.len() < self.num_terms {
                self.advance_lead_to_head(doc_id + 1);
                continue;
            }

            // score the doc
            let doc_length = self
                .documents
                .flat_doc_length(doc_id, document_key, is_compressed);
            if self.operator == Operator::Or && !self.refine_or_candidate(doc_id, doc_length) {
                // `flat_search` evaluates an explicit allow-list of doc ids. Unlike the
                // regular WAND path, skipping to the next block boundary is unsafe here
                // because later doc ids from the same block may still be present in the
                // allow-list and need to be evaluated individually.
                self.advance_tail_and_lead_to_head(doc_id + 1);
                continue;
            }

            self.collect_tail_matches(doc_id);
            // Only front-load the BM25 total when a floor exists: with no floor
            // the skip cannot fire, and scoring before position confirmation
            // would make every position-failing candidate pay for a score it
            // never uses.
            let early_score = (self.threshold > 0.0).then(|| self.score_in_query_order(doc_length));
            if let Some(slop) = params.phrase_slop {
                if early_score.is_some_and(|score| self.exclusive_score_cannot_beat_floor(score)) {
                    self.advance_lead_to_head(doc_id + 1);
                    continue;
                }
                if !self.check_positions(slop)? {
                    self.advance_lead_to_head(doc_id + 1);
                    continue;
                }
            }
            let score = early_score.unwrap_or_else(|| self.score_in_query_order(doc_length));

            if self.insert_candidate(
                &mut candidates,
                ScoredDoc::new(document_key, score),
                doc_length,
                doc_id,
            )? && self.on_candidate_inserted(&candidates, params.wand_factor)
            {
                break;
            }

            self.advance_lead_to_head(doc_id + 1);
        }
        metrics.record_comparisons(num_comparisons);

        self.finish_collector(candidates)
    }

    /// Exclusive top-k floor: a finite complete score at or below `threshold`
    /// cannot enter the heap, so phrase confirmation is wasted work.
    ///
    /// The score is the same query-order f32 the heap compares, so this uses
    /// `accepts_score` rather than the inflated partial-sum bound. Fail-closed:
    /// `threshold == 0` (heap not full) never skips.
    #[inline]
    fn exclusive_score_cannot_beat_floor(&self, score: f32) -> bool {
        self.threshold > 0.0
            && score.is_finite()
            && !self.floor_mode.accepts_score(score, self.threshold)
    }

    /// Calculate the current document's score in query order.
    ///
    /// WAND deliberately reorders postings by doc id, cost, and score bound.
    /// Floating-point addition is not associative, so that execution order
    /// must not leak into the public score or top-k tie boundary.
    fn score_in_query_order(&self, doc_length: u32) -> f32 {
        if self.lead.windows(2).all(|window| {
            (window[0].position, window[0].token_id) <= (window[1].position, window[1].token_id)
        }) {
            return self.lead.iter().fold(0.0_f32, |score, posting| {
                score
                    + posting.doc().map_or(0.0, |doc| {
                        posting.score(&self.scorer, doc.frequency(), doc_length)
                    })
            });
        }
        let contributions = self
            .lead
            .iter()
            .filter_map(|posting| {
                posting.doc().map(|doc| {
                    (
                        (posting.position, posting.token_id),
                        posting.score(&self.scorer, doc.frequency(), doc_length),
                    )
                })
            })
            .collect::<SmallVec<[ScoreContribution; 8]>>();
        score_contributions_in_query_order(contributions)
    }

    // Only a grouped clause reports more than one pair, so a search without one
    // keeps the single-pair iterator and its smaller top-k insert.
    fn insert_candidate(
        &self,
        candidates: &mut TopKCollector<'_>,
        doc: ScoredDoc,
        doc_length: u32,
        posting_doc_id: u64,
    ) -> Result<bool> {
        if self.has_grouped_terms {
            let pairs = self
                .lead
                .iter()
                .flat_map(|posting| posting.current_term_freqs());
            candidates.insert(doc, doc_length, posting_doc_id, pairs)
        } else {
            candidates.insert(doc, doc_length, posting_doc_id, self.iter_term_freqs())
        }
    }

    // iterate over all the preceding terms and collect the term index and frequency
    fn iter_term_freqs(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.lead.iter().filter_map(|posting| {
            posting
                .doc()
                .map(|doc| (posting.term_index(), doc.frequency()))
        })
    }
}

#[cfg(test)]
mod tests;
