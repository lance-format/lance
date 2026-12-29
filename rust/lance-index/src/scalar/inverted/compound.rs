// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

mod folded_match;
mod leaf_prepare;
mod reqopt_bulk;
mod should_maxscore;

use std::cell::RefCell;
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering as AtomicOrdering};

use datafusion_execution::memory_pool::{MemoryConsumer, MemoryPool};
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::utils::tokio::{get_num_compute_intensive_cpus, spawn_cpu};
use lance_core::{Error, Result};
use lance_select::RowAddrMask;

use super::{
    InvertedIndex, PreparedBm25Query,
    documents::{
        AddressKeyedDocuments, CachedRowAddressOrder, DocId, DocLengths, DocVisibility,
        OrderedRowAddressProjection, PartitionDocuments, ResidentAddressProjection,
        RowAddressProjectionOrderError,
    },
    index::{DocSet, InvertedPartition},
    query::{
        FtsQuery, FtsSearchParams, FtsStableRowIdFn, FtsStableRowIdResolver, MatchQuery, Operator,
        PhraseQuery, Tokens, try_collect_query_tokens,
    },
    scorer::MemBM25Scorer,
    search_memory::reserve_bytes,
    wand::{
        FLAT_SEARCH_PERCENT_THRESHOLD, LegacyWandDocuments, ModernWandDocuments, PostingIterator,
        SingleTermCursor, WandCursor, WandDocuments, score_sum_upper_bound_factor,
    },
};
use crate::{metrics::MetricsCollector, prefilter::PreFilter};

use self::should_maxscore::ShouldMaxScoreScorer;

const DEFAULT_BLOCK_SIZE: usize = 128;
const SCORE_FLOOR_RESOLUTION_BATCH_SIZE: usize = DEFAULT_BLOCK_SIZE;

/// One exact FTS result in a compound collector's candidate domain.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct ScoredRow<K = u64> {
    pub row_id: K,
    pub score: f32,
}

#[cfg(test)]
impl ScoredRow<u64> {
    pub(super) fn new(row_id: u64, score: f32) -> Result<Self> {
        if !score.is_finite() {
            return Err(Error::invalid_input(format!(
                "FTS score for row_id={row_id} must be finite, got {score}"
            )));
        }
        Ok(Self { row_id, score })
    }
}

/// Conservative score bounds for a document range.
///
/// The lower bound is needed by signed compositions such as [`BoostScorer`].
/// Arithmetic widens both sides by one representable `f32` so nested
/// operations cannot round an upper bound below an exact score.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct ScoreBounds {
    lower: f32,
    upper: f32,
}

impl ScoreBounds {
    pub(super) const ZERO: Self = Self {
        lower: 0.0,
        upper: 0.0,
    };
    pub(super) const UNBOUNDED: Self = Self {
        lower: f32::NEG_INFINITY,
        upper: f32::INFINITY,
    };

    pub(super) fn try_new(lower: f32, upper: f32) -> Result<Self> {
        let bounds = Self { lower, upper };
        if !bounds.is_valid_for_finite_scores() {
            return Err(Error::invalid_input(format!(
                "FTS score bounds require an ordered interval that can contain finite scores, got [{lower}, {upper}]"
            )));
        }
        Ok(bounds)
    }

    #[cfg(test)]
    pub(super) fn lower(self) -> f32 {
        self.lower
    }

    #[cfg(test)]
    pub(super) fn upper(self) -> f32 {
        self.upper
    }

    fn is_valid_for_finite_scores(self) -> bool {
        !self.lower.is_nan()
            && !self.upper.is_nan()
            && self.lower <= self.upper
            && self.lower != f32::INFINITY
            && self.upper != f32::NEG_INFINITY
    }

    pub(super) fn contains(self, score: f32) -> bool {
        score.is_finite() && self.lower <= score && score <= self.upper
    }

    fn point(score: f32) -> Result<Self> {
        if !score.is_finite() {
            return Err(Error::invalid_input(format!(
                "FTS score bounds require a finite score, got {score}"
            )));
        }
        Ok(Self {
            lower: score,
            upper: score,
        })
    }

    fn scale_non_negative(self, factor: f32) -> Self {
        debug_assert!(factor.is_finite() && factor >= 0.0);
        if factor == 0.0 {
            return Self::ZERO;
        }
        if !self.lower.is_finite() || !self.upper.is_finite() {
            return Self::UNBOUNDED;
        }
        Self {
            lower: next_down(self.lower * factor),
            upper: next_up(self.upper * factor),
        }
    }

    fn include_zero(self) -> Self {
        Self {
            lower: self.lower.min(0.0),
            upper: self.upper.max(0.0),
        }
    }

    fn add(self, other: Self) -> Self {
        if !self.lower.is_finite()
            || !self.upper.is_finite()
            || !other.lower.is_finite()
            || !other.upper.is_finite()
        {
            return Self::UNBOUNDED;
        }
        Self {
            lower: next_down(self.lower + other.lower),
            upper: next_up(self.upper + other.upper),
        }
    }

    fn subtract_scaled(self, other: Self, factor: f32) -> Self {
        let penalty = other.scale_non_negative(factor);
        if !self.lower.is_finite()
            || !self.upper.is_finite()
            || !penalty.lower.is_finite()
            || !penalty.upper.is_finite()
        {
            return Self::UNBOUNDED;
        }
        Self {
            lower: next_down(self.lower - penalty.upper),
            upper: next_up(self.upper - penalty.lower),
        }
    }
}

fn next_up(value: f32) -> f32 {
    if !value.is_finite() {
        return value;
    }
    if value == 0.0 {
        return f32::from_bits(1);
    }
    let bits = value.to_bits();
    if value > 0.0 {
        f32::from_bits(bits + 1)
    } else {
        f32::from_bits(bits - 1)
    }
}

fn next_down(value: f32) -> f32 {
    if !value.is_finite() {
        return value;
    }
    if value == 0.0 {
        return f32::from_bits((1_u32 << 31) | 1);
    }
    let bits = value.to_bits();
    if value > 0.0 {
        f32::from_bits(bits - 1)
    } else {
        f32::from_bits(bits + 1)
    }
}

/// Find the greatest finite non-negative raw score whose actual `f32`
/// multiplication remains strictly below an inclusive scaled score floor.
///
/// Non-negative finite `f32` values have the same order as their bit patterns,
/// and multiplication by a finite positive factor is monotonic. Binary search
/// therefore proves the returned exclusive child floor cannot discard a raw
/// score whose scaled value is equal to `scaled_score_floor`.
#[doc(hidden)]
pub fn exclusive_scaled_score_floor(scaled_score_floor: f32, factor: f32) -> Option<f32> {
    if !scaled_score_floor.is_finite()
        || scaled_score_floor <= 0.0
        || !factor.is_finite()
        || factor <= 0.0
    {
        return None;
    }

    let mut lower_bits = 0_u32;
    let mut upper_bits = f32::MAX.to_bits();
    while lower_bits < upper_bits {
        let midpoint = lower_bits + (upper_bits - lower_bits).div_ceil(2);
        let raw_score = f32::from_bits(midpoint);
        if raw_score * factor < scaled_score_floor {
            lower_bits = midpoint;
        } else {
            upper_bits = midpoint - 1;
        }
    }
    Some(f32::from_bits(lower_bits))
}

/// Find the first non-negative `f32` child score whose conservative sum
/// with `other_upper_f64` reaches `total_floor`. A score equal to the floor
/// remains competitive. Return `None` if zero already meets the bound or
/// the inputs are invalid.
///
/// Uses `score_sum_upper_bound_factor(num_terms)` so any `f32` summation order
/// of the `num_terms` non-negative values remains conservatively bounded.
pub(super) fn residual_competitive_score_floor(
    total_floor: f32,
    other_upper_f64: f64,
    num_terms: usize,
) -> Option<f32> {
    if !total_floor.is_finite()
        || total_floor <= 0.0
        || !other_upper_f64.is_finite()
        || other_upper_f64 < 0.0
        || num_terms < 2
    {
        return None;
    }
    let factor = score_sum_upper_bound_factor(num_terms);
    // The outward-rounded upper bound is the least f32 at least as large
    // as the wide sum. It is below total_floor exactly when the wide sum
    // is at most the f32 predecessor of total_floor.
    let upper_limit = f64::from(next_down(total_floor));
    let strictly_below = |score: f32| (f64::from(score) + other_upper_f64) * factor <= upper_limit;
    if !strictly_below(0.0) {
        return None;
    }

    // Invert the bound for an estimate, then verify both adjacent values.
    let estimate = (((upper_limit / factor) - other_upper_f64) as f32).clamp(0.0, total_floor);
    if strictly_below(estimate) {
        let successor = next_up(estimate);
        if !strictly_below(successor) {
            return Some(successor);
        }
    } else if strictly_below(next_down(estimate)) {
        return Some(estimate);
    }

    // Binary search over non-negative finite `f32` bit patterns for the
    // greatest `limit` whose conservative sum with `other_upper_f64` stays
    // strictly below `total_floor`. Every score `< next_up(limit)` is `<= limit`
    // and therefore cannot compete for `total_floor`.
    let mut lower_bits = 0_u32;
    let mut upper_bits = total_floor.to_bits();
    while lower_bits < upper_bits {
        let midpoint = lower_bits + (upper_bits - lower_bits).div_ceil(2);
        if strictly_below(f32::from_bits(midpoint)) {
            lower_bits = midpoint;
        } else {
            upper_bits = midpoint - 1;
        }
    }
    Some(next_up(f32::from_bits(lower_bits)))
}

#[cold]
#[inline(never)]
fn non_finite_score_error(score: f32, context: &str) -> Error {
    Error::invalid_input(format!(
        "{context} produced a non-finite FTS score: {score}"
    ))
}

#[inline]
pub(super) fn checked_score(score: f32, context: &str) -> Result<f32> {
    if score.is_finite() {
        Ok(score)
    } else {
        Err(non_finite_score_error(score, context))
    }
}

/// Internal document-at-a-time scorer protocol for compound FTS.
///
/// Implementations iterate matching partition-local document ids in ascending
/// order and expose the corresponding candidate key separately. A collector
/// may shallow-advance independently of the exact iterator, inspect a
/// conservative range bound, and monotonically raise the competitive score.
/// `matches` is the optional two-phase confirmation hook: cheap approximations
/// return a candidate from `next` / `advance` and defer expensive checks such
/// as phrase positions until confirmation.
pub(super) trait ComposableScorer: Send {
    fn doc(&self) -> Option<u64>;
    fn document_key(&self) -> Option<u64> {
        self.doc()
    }
    fn next(&mut self) -> Result<Option<u64>>;
    fn advance(&mut self, target: u64) -> Result<Option<u64>>;
    fn cost(&self) -> usize;
    fn score(&mut self) -> Result<f32>;
    fn advance_shallow(&mut self, target: u64) -> Result<u64>;
    fn score_bounds(&mut self, up_to: u64) -> Result<ScoreBounds>;
    /// Conservative list-wide score upper bound, independent of iterator
    /// position. `None` keeps the scorer on exact eager composition paths.
    fn global_score_upper_bound(&self) -> Option<f32> {
        None
    }
    fn set_min_competitive_score(&mut self, min_score: f32) -> Result<()>;

    /// Conservative score upper bound for the current approximation without
    /// running two-phase confirmation. `None` disables doc-local pruning.
    fn current_score_upper_bound(&mut self) -> Result<Option<f32>> {
        Ok(None)
    }

    fn supports_doc_local_confirmation_pruning(&self) -> bool {
        false
    }

    fn matches(&mut self) -> Result<bool> {
        Ok(true)
    }

    /// Estimated relative cost of [`Self::matches`], stable for this scorer's
    /// lifetime. `None` means no ordering hint, not that confirmation may be skipped.
    fn match_cost(&self) -> Option<f32> {
        None
    }

    fn scores_non_negative(&self) -> bool {
        false
    }
}

pub(super) type BoxScorer<'a> = Box<dyn ComposableScorer + 'a>;

fn sum_global_score_upper_bounds(children: &[BoxScorer<'_>]) -> Option<f32> {
    children.iter().try_fold(0.0, |upper, child| {
        let child_upper = child.global_score_upper_bound()?;
        if !child_upper.is_finite() || child_upper < 0.0 {
            return None;
        }
        let combined = ScoreBounds { lower: 0.0, upper }
            .add(ScoreBounds {
                lower: 0.0,
                upper: child_upper,
            })
            .upper;
        combined.is_finite().then_some(combined)
    })
}

/// Posting-payload-independent metadata for one semantic leaf in a staged
/// search task.
///
/// Bounds describe the unboosted leaf score. [`CompoundScorerPlan`] applies
/// the `MatchQuery` boost recorded in its leaf node while composing the root
/// interval. An impossible leaf contributes neither candidates nor score.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct CompoundLeafPlanInput {
    pub(super) possible: bool,
    pub(super) cost: usize,
    pub(super) bounds: ScoreBounds,
}

impl CompoundLeafPlanInput {
    pub(super) fn new(possible: bool, cost: usize, bounds: ScoreBounds) -> Self {
        Self {
            possible,
            cost,
            bounds,
        }
    }
}

/// Pure metadata analysis used before staged source I/O begins.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct CompoundPlanAnalysis {
    pub(super) possible: bool,
    pub(super) bounds: ScoreBounds,
    pub(super) generator_cost: usize,
    pub(super) generator_leaves: Vec<usize>,
}

#[derive(Debug)]
struct NodePlanAnalysis {
    possible: bool,
    bounds: ScoreBounds,
    generator_cost: usize,
    generator_leaves: Vec<usize>,
}

impl NodePlanAnalysis {
    fn impossible() -> Self {
        Self {
            possible: false,
            bounds: ScoreBounds::ZERO,
            generator_cost: 0,
            generator_leaves: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub(super) enum CompoundScorerPlan {
    Leaf {
        index: usize,
        boost: f32,
    },
    Boost {
        positive: Box<Self>,
        negative: Box<Self>,
        negative_boost: f32,
    },
    MultiMatch(Vec<Self>),
    Boolean {
        should: Vec<Self>,
        must: Vec<Self>,
        must_not: Vec<Self>,
    },
}

impl CompoundScorerPlan {
    pub(super) fn leaf_count(&self) -> usize {
        match self {
            Self::Leaf { .. } => 1,
            Self::Boost {
                positive, negative, ..
            } => positive.leaf_count().saturating_add(negative.leaf_count()),
            Self::MultiMatch(children) => children
                .iter()
                .fold(0, |count, child| count.saturating_add(child.leaf_count())),
            Self::Boolean {
                should,
                must,
                must_not,
            } => should
                .iter()
                .chain(must)
                .chain(must_not)
                .fold(0, |count, child| count.saturating_add(child.leaf_count())),
        }
    }

    /// Select a complete positive generator cover and compose conservative
    /// root score bounds without constructing or loading any scorer.
    pub(super) fn analyze_leaves(
        &self,
        leaves: &[CompoundLeafPlanInput],
    ) -> Result<CompoundPlanAnalysis> {
        let leaf_count = self.leaf_count();
        if leaves.len() != leaf_count {
            return Err(Error::internal(format!(
                "compound FTS plan has {leaf_count} leaves but received {} staged leaf inputs",
                leaves.len()
            )));
        }
        for (index, leaf) in leaves.iter().enumerate() {
            if !leaf.bounds.is_valid_for_finite_scores() {
                return Err(Error::internal(format!(
                    "compound FTS staged leaf {index} reported invalid score bounds [{}, {}]",
                    leaf.bounds.lower, leaf.bounds.upper
                )));
            }
        }

        let mut seen = vec![false; leaf_count];
        self.validate_leaf_indices(&mut seen)?;
        if let Some(missing) = seen.iter().position(|seen| !*seen) {
            return Err(Error::internal(format!(
                "compound FTS plan does not reference staged leaf {missing}"
            )));
        }

        let mut node = self.analyze_node(leaves)?;
        node.generator_leaves.sort_unstable();
        node.generator_leaves.dedup();
        Ok(CompoundPlanAnalysis {
            possible: node.possible,
            bounds: node.bounds,
            generator_cost: node.generator_cost,
            generator_leaves: node.generator_leaves,
        })
    }

    fn validate_leaf_indices(&self, seen: &mut [bool]) -> Result<()> {
        match self {
            Self::Leaf { index, .. } => {
                let slot_count = seen.len();
                let slot = seen.get_mut(*index).ok_or_else(|| {
                    Error::internal(format!(
                        "compound FTS plan references staged leaf {index}, but only {} slots exist",
                        slot_count
                    ))
                })?;
                if *slot {
                    return Err(Error::internal(format!(
                        "compound FTS plan references staged leaf {index} more than once"
                    )));
                }
                *slot = true;
                Ok(())
            }
            Self::Boost {
                positive, negative, ..
            } => {
                positive.validate_leaf_indices(seen)?;
                negative.validate_leaf_indices(seen)
            }
            Self::MultiMatch(children) => {
                for child in children {
                    child.validate_leaf_indices(seen)?;
                }
                Ok(())
            }
            Self::Boolean {
                should,
                must,
                must_not,
            } => {
                for child in should.iter().chain(must).chain(must_not) {
                    child.validate_leaf_indices(seen)?;
                }
                Ok(())
            }
        }
    }

    fn analyze_node(&self, leaves: &[CompoundLeafPlanInput]) -> Result<NodePlanAnalysis> {
        match self {
            Self::Leaf { index, boost } => {
                if !boost.is_finite() || *boost < 0.0 {
                    return Err(Error::invalid_input(format!(
                        "MatchQuery boost must be finite and non-negative, got {boost}"
                    )));
                }
                let leaf = leaves.get(*index).ok_or_else(|| {
                    Error::internal(format!(
                        "compound FTS plan references missing staged leaf {index}"
                    ))
                })?;
                if !leaf.possible {
                    return Ok(NodePlanAnalysis::impossible());
                }
                Ok(NodePlanAnalysis {
                    possible: true,
                    bounds: leaf.bounds.scale_non_negative(*boost),
                    generator_cost: leaf.cost,
                    generator_leaves: vec![*index],
                })
            }
            Self::Boost {
                positive,
                negative,
                negative_boost,
            } => {
                if !negative_boost.is_finite() || *negative_boost < 0.0 {
                    return Err(Error::invalid_input(format!(
                        "BoostQuery negative_boost must be finite and non-negative, got {negative_boost}"
                    )));
                }
                let positive = positive.analyze_node(leaves)?;
                let negative = negative.analyze_node(leaves)?;
                if !positive.possible {
                    return Ok(NodePlanAnalysis::impossible());
                }
                let bounds = if negative.possible {
                    positive
                        .bounds
                        .subtract_scaled(negative.bounds.include_zero(), *negative_boost)
                } else {
                    positive.bounds
                };
                Ok(NodePlanAnalysis {
                    possible: true,
                    bounds,
                    generator_cost: positive.generator_cost,
                    generator_leaves: positive.generator_leaves,
                })
            }
            Self::MultiMatch(children) => {
                let children = children
                    .iter()
                    .map(|child| child.analyze_node(leaves))
                    .collect::<Result<Vec<_>>>()?;
                let mut possible = children.iter().filter(|child| child.possible);
                let Some(first) = possible.next() else {
                    return Ok(NodePlanAnalysis::impossible());
                };
                let mut bounds = first.bounds;
                for child in possible {
                    bounds.lower = bounds.lower.min(child.bounds.lower);
                    bounds.upper = bounds.upper.max(child.bounds.upper);
                }
                let mut generator_cost = 0_usize;
                let mut generator_leaves = Vec::new();
                for child in children.into_iter().filter(|child| child.possible) {
                    generator_cost = generator_cost.saturating_add(child.generator_cost);
                    generator_leaves.extend(child.generator_leaves);
                }
                Ok(NodePlanAnalysis {
                    possible: true,
                    bounds,
                    generator_cost,
                    generator_leaves,
                })
            }
            Self::Boolean {
                should,
                must,
                must_not,
            } => {
                let should = should
                    .iter()
                    .map(|child| child.analyze_node(leaves))
                    .collect::<Result<Vec<_>>>()?;
                let must = must
                    .iter()
                    .map(|child| child.analyze_node(leaves))
                    .collect::<Result<Vec<_>>>()?;
                for child in must_not {
                    child.analyze_node(leaves)?;
                }

                if !must.is_empty() {
                    if must.iter().any(|child| !child.possible) {
                        return Ok(NodePlanAnalysis::impossible());
                    }
                    let mut bounds = ScoreBounds::ZERO;
                    for child in &must {
                        bounds = bounds.add(child.bounds);
                    }
                    for child in should.iter().filter(|child| child.possible) {
                        bounds = bounds.add(child.bounds.include_zero());
                    }
                    let mut must = must.into_iter();
                    let mut generator = must.next().ok_or_else(|| {
                        Error::internal("compound FTS Boolean MUST analysis lost its generator")
                    })?;
                    for child in must {
                        if child.generator_cost < generator.generator_cost {
                            generator = child;
                        }
                    }
                    return Ok(NodePlanAnalysis {
                        possible: true,
                        bounds,
                        generator_cost: generator.generator_cost,
                        generator_leaves: generator.generator_leaves,
                    });
                }

                let possible_should = should
                    .into_iter()
                    .filter(|child| child.possible)
                    .collect::<Vec<_>>();
                if possible_should.is_empty() {
                    return Ok(NodePlanAnalysis::impossible());
                }
                let mut bounds = ScoreBounds::ZERO;
                let mut generator_cost = 0_usize;
                let mut generator_leaves = Vec::new();
                for child in possible_should {
                    bounds = bounds.add(child.bounds.include_zero());
                    generator_cost = generator_cost.saturating_add(child.generator_cost);
                    generator_leaves.extend(child.generator_leaves);
                }
                Ok(NodePlanAnalysis {
                    possible: true,
                    bounds,
                    generator_cost,
                    generator_leaves,
                })
            }
        }
    }

    pub(super) fn from_query(query: &FtsQuery, num_leaves: &mut usize) -> Result<Self> {
        match query {
            FtsQuery::Match(query) => {
                let index = *num_leaves;
                *num_leaves += 1;
                Ok(Self::Leaf {
                    index,
                    boost: query.boost,
                })
            }
            FtsQuery::Phrase(_) => {
                let index = *num_leaves;
                *num_leaves += 1;
                Ok(Self::Leaf { index, boost: 1.0 })
            }
            FtsQuery::Boost(query) => Ok(Self::Boost {
                positive: Box::new(Self::from_query(&query.positive, num_leaves)?),
                negative: Box::new(Self::from_query(&query.negative, num_leaves)?),
                negative_boost: query.negative_boost,
            }),
            FtsQuery::MultiMatch(query) => Ok(Self::MultiMatch(
                query
                    .match_queries
                    .iter()
                    .map(|query| Self::from_query(&FtsQuery::Match(query.clone()), num_leaves))
                    .collect::<Result<Vec<_>>>()?,
            )),
            FtsQuery::Boolean(query) => Ok(Self::Boolean {
                should: query
                    .should
                    .iter()
                    .map(|query| Self::from_query(query, num_leaves))
                    .collect::<Result<Vec<_>>>()?,
                must: query
                    .must
                    .iter()
                    .map(|query| Self::from_query(query, num_leaves))
                    .collect::<Result<Vec<_>>>()?,
                must_not: query
                    .must_not
                    .iter()
                    .map(|query| Self::from_query(query, num_leaves))
                    .collect::<Result<Vec<_>>>()?,
            }),
            FtsQuery::CombinedFields(_) => Err(combined_fields_unsupported()),
        }
    }

    pub(super) fn build<'a>(&self, leaves: &mut [Option<BoxScorer<'a>>]) -> Result<BoxScorer<'a>> {
        match self {
            Self::Leaf { index, boost } => {
                let leaf = leaves
                    .get_mut(*index)
                    .and_then(Option::take)
                    .ok_or_else(|| {
                        Error::internal(format!(
                            "compound FTS scorer references missing leaf index {index}"
                        ))
                    })?;
                if boost.to_bits() == 1.0_f32.to_bits() {
                    Ok(leaf)
                } else {
                    Ok(Box::new(ScaleScorer::try_new(leaf, *boost)?))
                }
            }
            Self::Boost {
                positive,
                negative,
                negative_boost,
            } => Ok(Box::new(BoostScorer::try_new(
                positive.build(leaves)?,
                negative.build(leaves)?,
                *negative_boost,
            )?)),
            Self::MultiMatch(children) => Ok(Box::new(DisjunctionScorer::try_new(
                children
                    .iter()
                    .map(|child| child.build(leaves))
                    .collect::<Result<Vec<_>>>()?,
                DisjunctionScore::Max,
            )?)),
            Self::Boolean {
                should,
                must,
                must_not,
            } => Ok(Box::new(BooleanScorer::try_new(
                should
                    .iter()
                    .map(|child| child.build(leaves))
                    .collect::<Result<Vec<_>>>()?,
                must.iter()
                    .map(|child| child.build(leaves))
                    .collect::<Result<Vec<_>>>()?,
                must_not
                    .iter()
                    .map(|child| child.build(leaves))
                    .collect::<Result<Vec<_>>>()?,
            )?)),
        }
    }
}

impl<D: WandDocuments + Sync> ComposableScorer for SingleTermCursor<'_, D> {
    fn doc(&self) -> Option<u64> {
        self.doc()
    }

    fn document_key(&self) -> Option<u64> {
        self.document_key()
    }

    fn next(&mut self) -> Result<Option<u64>> {
        self.next()
    }

    fn advance(&mut self, target: u64) -> Result<Option<u64>> {
        self.advance(target)
    }

    fn cost(&self) -> usize {
        self.cost()
    }

    fn score(&mut self) -> Result<f32> {
        self.current_score()
    }

    fn advance_shallow(&mut self, target: u64) -> Result<u64> {
        self.advance_shallow(target)
    }

    fn score_bounds(&mut self, up_to: u64) -> Result<ScoreBounds> {
        Ok(ScoreBounds {
            lower: 0.0,
            upper: self.score_upper_bound(up_to)?,
        })
    }

    fn global_score_upper_bound(&self) -> Option<f32> {
        SingleTermCursor::global_score_upper_bound(self)
    }

    fn set_min_competitive_score(&mut self, min_score: f32) -> Result<()> {
        self.set_min_competitive_score(min_score)
    }

    fn current_score_upper_bound(&mut self) -> Result<Option<f32>> {
        self.current_score().map(Some)
    }

    fn scores_non_negative(&self) -> bool {
        true
    }
}

pub(super) fn build_leaf_scorer<'a, D: WandDocuments + Sync>(
    operator: Operator,
    mut postings: Vec<PostingIterator>,
    documents: &'a D,
    scorer: Arc<MemBM25Scorer>,
    params: &FtsSearchParams,
    metrics: &'a dyn MetricsCollector,
) -> BoxScorer<'a> {
    if postings.len() == 1 && params.phrase_slop.is_none() && !postings[0].has_grouped_terms() {
        let posting = postings.pop().expect("checked length == 1");
        Box::new(SingleTermCursor::new(
            posting, documents, scorer, params, metrics,
        ))
    } else {
        Box::new(WandCursor::new(
            operator, postings, documents, scorer, params, metrics,
        ))
    }
}

impl<D: WandDocuments + Sync> ComposableScorer for WandCursor<'_, D> {
    fn doc(&self) -> Option<u64> {
        self.doc()
    }

    fn document_key(&self) -> Option<u64> {
        self.document_key()
    }

    fn next(&mut self) -> Result<Option<u64>> {
        self.next()
    }

    fn advance(&mut self, target: u64) -> Result<Option<u64>> {
        self.advance(target)
    }

    fn cost(&self) -> usize {
        self.cost()
    }

    fn score(&mut self) -> Result<f32> {
        self.current_score()
    }

    fn advance_shallow(&mut self, target: u64) -> Result<u64> {
        self.advance_shallow(target)
    }

    fn score_bounds(&mut self, up_to: u64) -> Result<ScoreBounds> {
        Ok(ScoreBounds {
            lower: 0.0,
            upper: self.score_upper_bound(up_to)?,
        })
    }

    fn global_score_upper_bound(&self) -> Option<f32> {
        WandCursor::global_score_upper_bound(self)
    }

    fn set_min_competitive_score(&mut self, min_score: f32) -> Result<()> {
        self.set_min_competitive_score(min_score)
    }

    fn current_score_upper_bound(&mut self) -> Result<Option<f32>> {
        self.current_score().map(Some)
    }

    fn supports_doc_local_confirmation_pruning(&self) -> bool {
        self.match_cost().is_some()
    }

    fn matches(&mut self) -> Result<bool> {
        self.matches()
    }

    fn match_cost(&self) -> Option<f32> {
        self.match_cost()
    }

    fn scores_non_negative(&self) -> bool {
        true
    }
}

#[derive(Debug, Clone, Copy)]
struct ShallowRange {
    target: u64,
    up_to: u64,
    block_index: Option<usize>,
}

/// Exact in-memory scorer used for unordered-address fallbacks and unit tests.
pub(super) struct MaterializedScorer {
    rows: Vec<ScoredRow>,
    block_size: usize,
    block_bounds: Box<[ScoreBounds]>,
    global_score_upper_bound: f32,
    index: Option<usize>,
    /// Keeps `index == None` after the last row distinct from the initial state,
    /// so later calls cannot restart from the first row.
    exhausted: bool,
    shallow: Option<ShallowRange>,
    min_competitive_score: f32,
    scores_non_negative: bool,
    #[cfg(test)]
    bound_score_visits: usize,
}

impl MaterializedScorer {
    pub(super) fn try_new(mut rows: Vec<ScoredRow>) -> Result<Self> {
        rows.sort_unstable_by_key(|row| row.row_id);
        for row in &rows {
            ScoreBounds::point(row.score)?;
        }
        for pair in rows.windows(2) {
            if pair[0].row_id == pair[1].row_id {
                return Err(Error::internal(format!(
                    "FTS leaf scorer produced duplicate row_id={}",
                    pair[0].row_id
                )));
            }
        }
        let block_size = DEFAULT_BLOCK_SIZE;
        let block_bounds = Self::build_block_bounds(&rows, block_size);
        let global_score_upper_bound = Self::global_upper_bound(&block_bounds);
        let scores_non_negative = rows.iter().all(|row| row.score >= 0.0);
        #[cfg(test)]
        let bound_score_visits = rows.len();
        Ok(Self {
            rows,
            block_size,
            block_bounds,
            global_score_upper_bound,
            index: None,
            exhausted: false,
            shallow: None,
            min_competitive_score: f32::NEG_INFINITY,
            scores_non_negative,
            #[cfg(test)]
            bound_score_visits,
        })
    }

    #[cfg(test)]
    fn with_block_size(mut self, block_size: usize) -> Self {
        assert!(block_size > 0);
        self.block_size = block_size;
        self.block_bounds = Self::build_block_bounds(&self.rows, block_size);
        self.global_score_upper_bound = Self::global_upper_bound(&self.block_bounds);
        self.bound_score_visits = self.rows.len();
        self
    }

    fn build_block_bounds(rows: &[ScoredRow], block_size: usize) -> Box<[ScoreBounds]> {
        debug_assert!(block_size > 0);
        rows.chunks(block_size)
            .map(|block| {
                let first = block[0].score;
                let mut bounds = ScoreBounds {
                    lower: first,
                    upper: first,
                };
                for row in &block[1..] {
                    bounds.lower = bounds.lower.min(row.score);
                    bounds.upper = bounds.upper.max(row.score);
                }
                bounds
            })
            .collect()
    }

    fn global_upper_bound(block_bounds: &[ScoreBounds]) -> f32 {
        block_bounds
            .iter()
            .map(|bounds| bounds.upper)
            .max_by(f32::total_cmp)
            .unwrap_or(0.0)
    }

    fn block_bounds_at(&self, block_index: usize) -> Result<ScoreBounds> {
        self.block_bounds.get(block_index).copied().ok_or_else(|| {
            Error::internal(format!(
                "materialized FTS scorer has no score bounds for block {block_index}"
            ))
        })
    }

    #[cfg(test)]
    fn bound_score_visits(&self) -> usize {
        self.bound_score_visits
    }

    #[cfg(test)]
    fn num_bound_blocks(&self) -> usize {
        self.block_bounds.len()
    }

    fn block_end(&self, block_index: usize) -> usize {
        (block_index + 1)
            .saturating_mul(self.block_size)
            .min(self.rows.len())
    }

    fn block_index(&self, row_index: usize) -> usize {
        row_index / self.block_size
    }

    fn skip_non_competitive_block(&self, row_index: usize) -> Result<Option<usize>> {
        let block_index = self.block_index(row_index);
        if self.block_bounds_at(block_index)?.upper < self.min_competitive_score {
            Ok(Some(self.block_end(block_index)))
        } else {
            Ok(None)
        }
    }

    fn position_at(&mut self, mut index: usize) -> Result<Option<u64>> {
        while index < self.rows.len() {
            if let Some(next_index) = self.skip_non_competitive_block(index)? {
                index = next_index;
                continue;
            }
            self.index = Some(index);
            self.shallow = None;
            return Ok(Some(self.rows[index].row_id));
        }
        self.index = None;
        self.exhausted = true;
        self.shallow = None;
        Ok(None)
    }
}

impl ComposableScorer for MaterializedScorer {
    fn doc(&self) -> Option<u64> {
        self.index.map(|index| self.rows[index].row_id)
    }

    fn next(&mut self) -> Result<Option<u64>> {
        if self.exhausted {
            return Ok(None);
        }
        self.position_at(self.index.map_or(0, |index| index + 1))
    }

    fn advance(&mut self, target: u64) -> Result<Option<u64>> {
        if self.exhausted {
            return Ok(None);
        }
        if self.doc().is_some_and(|doc| doc >= target) {
            return Ok(self.doc());
        }
        let start = self.index.map_or(0, |index| index + 1);
        let offset = self.rows[start..].partition_point(|row| row.row_id < target);
        self.position_at(start + offset)
    }

    fn cost(&self) -> usize {
        self.rows.len()
    }

    fn score(&mut self) -> Result<f32> {
        self.index
            .map(|index| self.rows[index].score)
            .ok_or_else(|| Error::internal("FTS scorer is not positioned on a document"))
    }

    fn advance_shallow(&mut self, target: u64) -> Result<u64> {
        let start = self.rows.partition_point(|row| row.row_id < target);
        if start == self.rows.len() {
            self.shallow = Some(ShallowRange {
                target,
                up_to: u64::MAX,
                block_index: None,
            });
            return Ok(u64::MAX);
        }
        let block_index = self.block_index(start);
        let end = self.block_end(block_index);
        let up_to = self
            .rows
            .get(end)
            .map(|next| next.row_id.saturating_sub(1))
            .unwrap_or(u64::MAX);
        self.shallow = Some(ShallowRange {
            target,
            up_to,
            block_index: Some(block_index),
        });
        Ok(up_to)
    }

    fn score_bounds(&mut self, up_to: u64) -> Result<ScoreBounds> {
        let shallow = self.shallow.ok_or_else(|| {
            Error::internal("score_bounds requires advance_shallow on the FTS scorer")
        })?;
        if up_to < shallow.target || up_to > shallow.up_to {
            return Err(Error::internal(format!(
                "FTS score bound up_to={up_to} is outside shallow range [{}, {}]",
                shallow.target, shallow.up_to
            )));
        }
        shallow
            .block_index
            .map_or(Ok(ScoreBounds::ZERO), |block_index| {
                self.block_bounds_at(block_index)
            })
    }

    fn global_score_upper_bound(&self) -> Option<f32> {
        Some(self.global_score_upper_bound)
    }

    fn set_min_competitive_score(&mut self, min_score: f32) -> Result<()> {
        if min_score.is_nan() {
            return Err(Error::invalid_input(
                "minimum competitive FTS score cannot be NaN",
            ));
        }
        if min_score > self.min_competitive_score {
            self.min_competitive_score = min_score;
        }
        Ok(())
    }

    fn current_score_upper_bound(&mut self) -> Result<Option<f32>> {
        self.score().map(Some)
    }

    fn scores_non_negative(&self) -> bool {
        self.scores_non_negative
    }
}

#[derive(Debug, Clone, Copy)]
struct MappedShallowRange {
    target: u64,
    up_to: u64,
    source_target: u64,
    source_up_to: u64,
    has_source_docs: bool,
}

/// Project a strictly ordered partition-local scorer into the shared physical
/// row-address domain.
struct RowAddressScorer<'a> {
    source: BoxScorer<'a>,
    projection: OrderedRowAddressProjection,
    current: Option<u64>,
    exhausted: bool,
    shallow: Option<MappedShallowRange>,
}

impl<'a> RowAddressScorer<'a> {
    fn new(source: BoxScorer<'a>, projection: OrderedRowAddressProjection) -> Self {
        Self {
            source,
            projection,
            current: None,
            exhausted: false,
            shallow: None,
        }
    }

    fn set_source_position(&mut self, source_doc: Option<u64>) -> Result<Option<u64>> {
        self.shallow = None;
        let Some(source_doc) = source_doc else {
            self.current = None;
            self.exhausted = true;
            return Ok(None);
        };
        if self.source.doc() != Some(source_doc) {
            return Err(Error::internal(format!(
                "FTS source returned local document {source_doc} but reported position {:?}",
                self.source.doc()
            )));
        }
        let row_address = self.projection.address(source_doc).ok_or_else(|| {
            Error::internal(format!(
                "FTS source returned non-live or out-of-range local document {source_doc} for a projection with {} slots",
                self.projection.len()
            ))
        })?;
        if self.current.is_some_and(|current| row_address <= current) {
            return Err(Error::internal(format!(
                "FTS row-address projection moved from {:?} to non-increasing address {row_address}",
                self.current
            )));
        }
        self.current = Some(row_address);
        Ok(self.current)
    }

    fn ensure_positioned(&self) -> Result<()> {
        if self.current.is_none() {
            Err(Error::internal(
                "row-address FTS scorer is not positioned on a document",
            ))
        } else {
            Ok(())
        }
    }

    fn local_upper_bound(&self, global_up_to: u64, shallow: MappedShallowRange) -> Option<u64> {
        if global_up_to >= shallow.up_to {
            return Some(shallow.source_up_to);
        }
        let next_global = global_up_to.checked_add(1)?;
        match self.projection.lower_bound(next_global) {
            Some(next_local) => next_local
                .checked_sub(1)
                .map(|local| local.min(shallow.source_up_to)),
            None => Some(shallow.source_up_to),
        }
    }
}

impl ComposableScorer for RowAddressScorer<'_> {
    fn doc(&self) -> Option<u64> {
        self.current
    }

    fn document_key(&self) -> Option<u64> {
        self.current
    }

    fn next(&mut self) -> Result<Option<u64>> {
        if self.exhausted {
            return Ok(None);
        }
        let source_doc = self.source.next()?;
        self.set_source_position(source_doc)
    }

    fn advance(&mut self, target: u64) -> Result<Option<u64>> {
        if self.current.is_some_and(|current| current >= target) {
            return Ok(self.current);
        }
        if self.exhausted {
            return Ok(None);
        }
        let Some(source_target) = self.projection.lower_bound(target) else {
            self.current = None;
            self.exhausted = true;
            self.shallow = None;
            return Ok(None);
        };
        let source_doc = self.source.advance(source_target)?;
        if source_doc.is_some_and(|doc| doc < source_target) {
            return Err(Error::internal(format!(
                "FTS source advanced to local document {:?} before target {source_target}",
                source_doc
            )));
        }
        let row_address = self.set_source_position(source_doc)?;
        if row_address.is_some_and(|address| address < target) {
            return Err(Error::internal(format!(
                "FTS projection advanced to row address {:?} before target {target}",
                row_address
            )));
        }
        Ok(row_address)
    }

    fn cost(&self) -> usize {
        self.source.cost().min(self.projection.live_len())
    }

    fn score(&mut self) -> Result<f32> {
        self.ensure_positioned()?;
        self.source.score()
    }

    fn advance_shallow(&mut self, target: u64) -> Result<u64> {
        if self.exhausted {
            self.shallow = Some(MappedShallowRange {
                target,
                up_to: u64::MAX,
                source_target: 0,
                source_up_to: 0,
                has_source_docs: false,
            });
            return Ok(u64::MAX);
        }
        let Some(source_target) = self.projection.lower_bound(target) else {
            self.shallow = Some(MappedShallowRange {
                target,
                up_to: u64::MAX,
                source_target: 0,
                source_up_to: 0,
                has_source_docs: false,
            });
            return Ok(u64::MAX);
        };
        let source_target = self
            .source
            .doc()
            .map_or(source_target, |doc| source_target.max(doc));
        let source_up_to = self.source.advance_shallow(source_target)?;
        if source_up_to < source_target {
            return Err(Error::internal(format!(
                "FTS source returned shallow range ending at local document {source_up_to} before target {source_target}"
            )));
        }
        let up_to = self
            .projection
            .next_address(source_up_to)
            .map(|next| next.saturating_sub(1))
            .unwrap_or(u64::MAX);
        if up_to < target {
            return Err(Error::internal(format!(
                "FTS projection mapped local shallow end {source_up_to} to row address {up_to} before target {target}"
            )));
        }
        self.shallow = Some(MappedShallowRange {
            target,
            up_to,
            source_target,
            source_up_to,
            has_source_docs: true,
        });
        Ok(up_to)
    }

    fn score_bounds(&mut self, up_to: u64) -> Result<ScoreBounds> {
        let shallow = self.shallow.ok_or_else(|| {
            Error::internal("score_bounds requires advance_shallow on the row-address FTS scorer")
        })?;
        if up_to < shallow.target || up_to > shallow.up_to {
            return Err(Error::internal(format!(
                "FTS row-address score bound up_to={up_to} is outside shallow range [{}, {}]",
                shallow.target, shallow.up_to
            )));
        }
        if !shallow.has_source_docs {
            return Ok(ScoreBounds::ZERO);
        }
        let Some(source_up_to) = self.local_upper_bound(up_to, shallow) else {
            return Ok(ScoreBounds::ZERO);
        };
        if source_up_to < shallow.source_target {
            return Ok(ScoreBounds::ZERO);
        }
        self.source.score_bounds(source_up_to)
    }

    fn global_score_upper_bound(&self) -> Option<f32> {
        self.source.global_score_upper_bound()
    }

    fn set_min_competitive_score(&mut self, min_score: f32) -> Result<()> {
        self.source.set_min_competitive_score(min_score)
    }

    fn current_score_upper_bound(&mut self) -> Result<Option<f32>> {
        self.ensure_positioned()?;
        self.source.current_score_upper_bound()
    }

    fn supports_doc_local_confirmation_pruning(&self) -> bool {
        self.source.supports_doc_local_confirmation_pruning()
    }

    fn matches(&mut self) -> Result<bool> {
        self.ensure_positioned()?;
        self.source.matches()
    }

    fn match_cost(&self) -> Option<f32> {
        self.source.match_cost()
    }

    fn scores_non_negative(&self) -> bool {
        self.source.scores_non_negative()
    }
}

fn projected_address(projection: &ResidentAddressProjection, source_doc: u64) -> Result<u64> {
    let source_doc = u32::try_from(source_doc).map_err(|_| {
        Error::index(format!(
            "FTS local document {source_doc} exceeds the modern u32 domain"
        ))
    })?;
    projection.address(DocId::new(source_doc)).ok_or_else(|| {
        Error::internal(format!(
            "FTS source returned non-live local document {source_doc} while materializing row addresses"
        ))
    })
}

fn materialize_row_address_scorer<'a>(
    source: BoxScorer<'a>,
    projection: &ResidentAddressProjection,
    collisions: &MaterializedProjectionCollisions,
) -> Result<Option<RowAddressSource<'a>>> {
    let mut mapped_documents = Vec::with_capacity(source.cost().min(DEFAULT_BLOCK_SIZE));
    let scorer = materialize_mapped_scorer(source, |local_doc| {
        let row_address = projected_address(projection, local_doc)?;
        mapped_documents.push((row_address, local_doc));
        Ok(row_address)
    })?;

    // Constructing the materialized scorer first preserves its more local
    // duplicate diagnostic when one leaf produces both colliding documents.
    // Only a valid leaf is then published to the source-wide tracker.
    collisions.register(&mapped_documents)?;
    Ok(scorer)
}

fn materialize_mapped_scorer<'a>(
    mut source: BoxScorer<'a>,
    mut map_document: impl FnMut(u64) -> Result<u64>,
) -> Result<Option<RowAddressSource<'a>>> {
    let mut rows = Vec::with_capacity(source.cost().min(DEFAULT_BLOCK_SIZE));
    let mut source_doc = source.next()?;
    while let Some(doc) = source_doc {
        if source.matches()? {
            rows.push(ScoredRow {
                row_id: map_document(doc)?,
                score: checked_score(source.score()?, "materialized row-address FTS scorer")?,
            });
        }
        source_doc = source.next()?;
    }
    let scorer = MaterializedScorer::try_new(rows)?;
    let min_possible_row_address = scorer.rows.first().map(|row| row.row_id);
    Ok(
        min_possible_row_address.map(|min_possible_row_address| RowAddressSource {
            min_possible_row_address,
            scorer: Box::new(scorer),
        }),
    )
}

#[derive(Debug, Default)]
struct MaterializedProjectionCollisions {
    local_doc_by_address: RefCell<std::collections::HashMap<u64, u64>>,
}

impl MaterializedProjectionCollisions {
    fn register(&self, mapped_documents: &[(u64, u64)]) -> Result<()> {
        let mut local_doc_by_address =
            self.local_doc_by_address.try_borrow_mut().map_err(|_| {
                Error::internal(
                    "materialized FTS row-address collision tracker is already borrowed",
                )
            })?;

        for &(row_address, local_doc) in mapped_documents {
            if let Some(&existing_local_doc) = local_doc_by_address.get(&row_address)
                && existing_local_doc != local_doc
            {
                return Err(Error::index(format!(
                    "FTS row address {row_address} maps to distinct local documents {existing_local_doc} and {local_doc} in one physical source"
                )));
            }
        }
        for &(row_address, local_doc) in mapped_documents {
            local_doc_by_address.insert(row_address, local_doc);
        }
        Ok(())
    }
}

/// Query-scoped projection state shared by every leaf from one physical
/// source. Preparation is O(1); ordered validation is triggered lazily only
/// when a dense source makes streaming cheaper than candidate materialization.
#[derive(Debug)]
pub(super) struct PreparedRowAddressProjection {
    projection: ResidentAddressProjection,
    collisions: MaterializedProjectionCollisions,
}

pub(super) fn prepare_row_address_projection(
    projection: &ResidentAddressProjection,
) -> PreparedRowAddressProjection {
    PreparedRowAddressProjection {
        projection: projection.clone(),
        collisions: MaterializedProjectionCollisions::default(),
    }
}

fn invalid_row_address_projection(error: RowAddressProjectionOrderError) -> Error {
    Error::index(format!("invalid FTS row-address projection: {error}"))
}

fn map_validated_scorer_to_row_addresses<'a>(
    source: BoxScorer<'a>,
    projection: &PreparedRowAddressProjection,
    validation: std::result::Result<OrderedRowAddressProjection, RowAddressProjectionOrderError>,
    local_document_lower_bound: u64,
) -> Result<Option<RowAddressSource<'a>>> {
    match validation {
        Ok(ordered) => {
            let Some(first_row_address) = ordered
                .address(local_document_lower_bound)
                .or_else(|| ordered.next_address(local_document_lower_bound))
            else {
                return Ok(None);
            };
            Ok(Some(RowAddressSource::new(
                first_row_address,
                Box::new(RowAddressScorer::new(source, ordered)),
            )))
        }
        Err(error @ RowAddressProjectionOrderError::Duplicate { .. }) => {
            Err(invalid_row_address_projection(error))
        }
        Err(RowAddressProjectionOrderError::OutOfOrder { .. }) => {
            materialize_row_address_scorer(source, &projection.projection, &projection.collisions)
        }
    }
}

/// A lazily initialized scorer source and a conservative lower bound on its
/// first possible row address.
pub(super) struct RowAddressSource<'a> {
    min_possible_row_address: u64,
    scorer: BoxScorer<'a>,
}

impl<'a> RowAddressSource<'a> {
    pub(super) fn new(min_possible_row_address: u64, scorer: BoxScorer<'a>) -> Self {
        Self {
            min_possible_row_address,
            scorer,
        }
    }

    pub(super) fn into_scorer(self) -> BoxScorer<'a> {
        self.scorer
    }
}

/// Map a partition-local scorer into the shared row-address domain.
///
/// Strictly ordered projections stay streaming. Descending or sufficiently
/// sparse unknown projections use an exact materialized fallback. Duplicate
/// projections are rejected because two local documents cannot share one row.
pub(super) fn map_scorer_to_row_addresses<'a>(
    source: BoxScorer<'a>,
    projection: &PreparedRowAddressProjection,
    local_document_lower_bound: u64,
) -> Result<Option<RowAddressSource<'a>>> {
    map_scorer_to_row_addresses_with_threshold(
        source,
        projection,
        local_document_lower_bound,
        *FLAT_SEARCH_PERCENT_THRESHOLD,
    )
}

fn map_scorer_to_row_addresses_with_threshold<'a>(
    source: BoxScorer<'a>,
    projection: &PreparedRowAddressProjection,
    local_document_lower_bound: u64,
    flat_search_percent_threshold: u64,
) -> Result<Option<RowAddressSource<'a>>> {
    match projection.projection.cached_row_address_order() {
        CachedRowAddressOrder::Ordered => map_validated_scorer_to_row_addresses(
            source,
            projection,
            projection.projection.try_ordered_row_addresses(),
            local_document_lower_bound,
        ),
        CachedRowAddressOrder::Duplicate => map_validated_scorer_to_row_addresses(
            source,
            projection,
            projection.projection.try_ordered_row_addresses(),
            local_document_lower_bound,
        ),
        CachedRowAddressOrder::OutOfOrder => {
            materialize_row_address_scorer(source, &projection.projection, &projection.collisions)
        }
        CachedRowAddressOrder::Unknown
            if projection.projection.should_materialize_unknown_projection(
                source.cost(),
                flat_search_percent_threshold,
            ) =>
        {
            materialize_row_address_scorer(source, &projection.projection, &projection.collisions)
        }
        CachedRowAddressOrder::Unknown => map_validated_scorer_to_row_addresses(
            source,
            projection,
            projection.projection.try_ordered_row_addresses(),
            local_document_lower_bound,
        ),
    }
}

#[derive(Debug, Clone, Copy)]
enum MergeShallowBounds {
    Current { source_index: usize },
    Global(ScoreBounds),
    Empty,
}

#[derive(Debug, Clone, Copy)]
struct MergeShallowRange {
    target: u64,
    up_to: u64,
    bounds: MergeShallowBounds,
}

/// Merge disjoint sources for one semantic leaf in their shared row-address
/// domain.
///
/// Exactly one source must own each row address. Keeping the current source
/// outside the heap makes both `next` and one-source `advance` O(log P), where
/// P is the number of sources, instead of scanning every source per hit.
pub(super) struct RowAddressMergeScorer<'a> {
    sources: Vec<BoxScorer<'a>>,
    source_minimums: Vec<u64>,
    pending: BinaryHeap<Reverse<(u64, usize)>>,
    heads: BinaryHeap<Reverse<(u64, usize)>>,
    active_sources: HashSet<usize>,
    current: Option<(u64, usize)>,
    shallow: Option<MergeShallowRange>,
    min_competitive_score: f32,
}

impl<'a> RowAddressMergeScorer<'a> {
    pub(super) fn try_new(sources: Vec<RowAddressSource<'a>>) -> Result<Self> {
        if sources.is_empty() {
            return Err(Error::internal(
                "row-address merge scorer requires at least one source",
            ));
        }
        let mut pending = BinaryHeap::with_capacity(sources.len());
        let mut source_minimums = Vec::with_capacity(sources.len());
        let mut scorers = Vec::with_capacity(sources.len());
        for (source_index, source) in sources.into_iter().enumerate() {
            pending.push(Reverse((source.min_possible_row_address, source_index)));
            source_minimums.push(source.min_possible_row_address);
            scorers.push(source.scorer);
        }
        Ok(Self {
            heads: BinaryHeap::with_capacity(scorers.len()),
            active_sources: HashSet::with_capacity(scorers.len()),
            sources: scorers,
            source_minimums,
            pending,
            current: None,
            shallow: None,
            min_competitive_score: f32::NEG_INFINITY,
        })
    }

    fn push_positioned_source(&mut self, source_index: usize, doc: u64) -> Result<()> {
        if self.sources[source_index].doc() != Some(doc) {
            return Err(Error::internal(format!(
                "FTS source {source_index} returned row address {doc} but reported position {:?}",
                self.sources[source_index].doc()
            )));
        }
        self.heads.push(Reverse((doc, source_index)));
        Ok(())
    }

    fn initialize_source(&mut self, source_index: usize, target: u64) -> Result<()> {
        if self.min_competitive_score > f32::NEG_INFINITY {
            self.sources[source_index].set_min_competitive_score(self.min_competitive_score)?;
        }
        let source_target = target.max(self.source_minimums[source_index]);
        if let Some(doc) = self.sources[source_index].advance(source_target)? {
            if doc < source_target {
                return Err(Error::internal(format!(
                    "FTS source {source_index} initialized at row address {doc} before target {source_target}"
                )));
            }
            self.active_sources.insert(source_index);
            self.push_positioned_source(source_index, doc)?;
        }
        Ok(())
    }

    fn ensure_candidate_head(&mut self, target: u64) -> Result<()> {
        loop {
            let actual_head = self.heads.peek().map(|Reverse((doc, _))| *doc);
            let pending_head = self.pending.peek().map(|Reverse((minimum, _))| *minimum);
            let should_initialize = match (actual_head, pending_head) {
                (_, None) => false,
                (None, Some(_)) => true,
                (Some(actual), Some(pending)) => pending <= actual,
            };
            if !should_initialize {
                return Ok(());
            }
            let Reverse((_, source_index)) = self.pending.pop().ok_or_else(|| {
                Error::internal("FTS pending source heap unexpectedly became empty")
            })?;
            self.initialize_source(source_index, target)?;
        }
    }

    fn select_current(&mut self, target: u64) -> Result<Option<u64>> {
        self.shallow = None;
        self.ensure_candidate_head(target)?;
        let Some(Reverse((doc, source_index))) = self.heads.pop() else {
            self.current = None;
            return Ok(None);
        };
        if let Some(Reverse((duplicate, duplicate_source))) = self.heads.peek()
            && *duplicate == doc
        {
            self.current = None;
            return Err(Error::internal(format!(
                "FTS sources {source_index} and {duplicate_source} produced duplicate row address {doc}"
            )));
        }
        self.current = Some((doc, source_index));
        Ok(Some(doc))
    }

    fn advance_source(&mut self, source_index: usize, target: u64) -> Result<()> {
        if let Some(doc) = self.sources[source_index].advance(target)? {
            if doc < target {
                return Err(Error::internal(format!(
                    "FTS source {source_index} advanced to row address {doc} before target {target}"
                )));
            }
            self.push_positioned_source(source_index, doc)?;
        } else {
            self.active_sources.remove(&source_index);
        }
        Ok(())
    }

    fn next_source(&mut self, source_index: usize) -> Result<()> {
        if let Some(doc) = self.sources[source_index].next()? {
            self.push_positioned_source(source_index, doc)?;
        } else {
            self.active_sources.remove(&source_index);
        }
        Ok(())
    }

    fn current_source_mut(&mut self) -> Result<&mut BoxScorer<'a>> {
        let (_, source_index) = self.current.ok_or_else(|| {
            Error::internal("row-address merge scorer is not positioned on a document")
        })?;
        Ok(&mut self.sources[source_index])
    }

    fn next_source_boundary(&self) -> Option<u64> {
        self.heads
            .peek()
            .map(|Reverse((doc, _))| *doc)
            .into_iter()
            .chain(self.pending.peek().map(|Reverse((minimum, _))| *minimum))
            .min()
    }

    fn global_range_bounds(&self) -> ScoreBounds {
        ScoreBounds {
            lower: if self.scores_non_negative() {
                0.0
            } else {
                f32::NEG_INFINITY
            },
            upper: self.global_score_upper_bound().unwrap_or(f32::INFINITY),
        }
    }
}

impl ComposableScorer for RowAddressMergeScorer<'_> {
    fn doc(&self) -> Option<u64> {
        self.current.map(|(doc, _)| doc)
    }

    fn document_key(&self) -> Option<u64> {
        self.doc()
    }

    fn next(&mut self) -> Result<Option<u64>> {
        let target = match self.current.take() {
            Some((u64::MAX, source_index)) => {
                self.active_sources.remove(&source_index);
                self.shallow = None;
                return Ok(None);
            }
            Some((doc, source_index)) => {
                self.next_source(source_index)?;
                doc + 1
            }
            None if self.heads.is_empty() && self.pending.is_empty() => return Ok(None),
            None => 0,
        };
        self.select_current(target)
    }

    fn advance(&mut self, target: u64) -> Result<Option<u64>> {
        if self.doc().is_some_and(|doc| doc >= target) {
            return Ok(self.doc());
        }
        if let Some((_, source_index)) = self.current.take() {
            self.advance_source(source_index, target)?;
        }
        while let Some(Reverse((doc, _))) = self.heads.peek() {
            if *doc >= target {
                break;
            }
            let Reverse((_, source_index)) = self
                .heads
                .pop()
                .ok_or_else(|| Error::internal("FTS source heap unexpectedly became empty"))?;
            self.advance_source(source_index, target)?;
        }
        self.select_current(target)
    }

    fn cost(&self) -> usize {
        self.sources
            .iter()
            .map(|source| source.cost())
            .fold(0, usize::saturating_add)
    }

    fn score(&mut self) -> Result<f32> {
        self.current_source_mut()?.score()
    }

    fn advance_shallow(&mut self, target: u64) -> Result<u64> {
        let Some((current, source_index)) = self.current else {
            self.shallow = Some(MergeShallowRange {
                target,
                up_to: u64::MAX,
                bounds: MergeShallowBounds::Empty,
            });
            return Ok(u64::MAX);
        };
        let next_source = self.next_source_boundary();
        if next_source.is_some_and(|boundary| boundary <= target) {
            let bounds = self.global_range_bounds();
            self.shallow = Some(MergeShallowRange {
                target,
                up_to: target,
                bounds: MergeShallowBounds::Global(bounds),
            });
            return Ok(target);
        }

        let source_target = target.max(current);
        let source_up_to = self.sources[source_index].advance_shallow(source_target)?;
        if source_up_to < source_target {
            return Err(Error::internal(format!(
                "FTS source {source_index} returned shallow range ending at {source_up_to} before target {source_target}"
            )));
        }
        let up_to = next_source
            .map(|boundary| source_up_to.min(boundary.saturating_sub(1)))
            .unwrap_or(source_up_to);
        self.shallow = Some(MergeShallowRange {
            target,
            up_to,
            bounds: MergeShallowBounds::Current { source_index },
        });
        Ok(up_to)
    }

    fn score_bounds(&mut self, up_to: u64) -> Result<ScoreBounds> {
        let shallow = self.shallow.ok_or_else(|| {
            Error::internal("score_bounds requires advance_shallow on the row-address merge scorer")
        })?;
        if up_to < shallow.target || up_to > shallow.up_to {
            return Err(Error::internal(format!(
                "FTS row-address merge bound up_to={up_to} is outside shallow range [{}, {}]",
                shallow.target, shallow.up_to
            )));
        }
        match shallow.bounds {
            MergeShallowBounds::Current { source_index } => {
                self.sources[source_index].score_bounds(up_to)
            }
            MergeShallowBounds::Global(bounds) => Ok(bounds),
            MergeShallowBounds::Empty => Ok(ScoreBounds::ZERO),
        }
    }

    fn global_score_upper_bound(&self) -> Option<f32> {
        self.sources
            .iter()
            .map(|source| source.global_score_upper_bound())
            .try_fold(f32::NEG_INFINITY, |upper, source_upper| {
                let source_upper = source_upper?;
                source_upper.is_finite().then_some(upper.max(source_upper))
            })
    }

    fn set_min_competitive_score(&mut self, min_score: f32) -> Result<()> {
        if min_score.is_nan() {
            return Err(Error::invalid_input(
                "minimum competitive FTS score cannot be NaN",
            ));
        }
        if min_score <= self.min_competitive_score {
            return Ok(());
        }
        for source_index in self.active_sources.iter().copied() {
            self.sources[source_index].set_min_competitive_score(min_score)?;
        }
        self.min_competitive_score = min_score;
        Ok(())
    }

    fn current_score_upper_bound(&mut self) -> Result<Option<f32>> {
        self.current_source_mut()?.current_score_upper_bound()
    }

    fn supports_doc_local_confirmation_pruning(&self) -> bool {
        self.sources
            .iter()
            .any(|source| source.supports_doc_local_confirmation_pruning())
    }

    fn matches(&mut self) -> Result<bool> {
        self.current_source_mut()?.matches()
    }

    fn match_cost(&self) -> Option<f32> {
        self.sources
            .iter()
            .map(|source| source.match_cost())
            .try_fold(0.0_f32, |cost, source_cost| {
                source_cost.map(|source_cost| cost.max(source_cost))
            })
    }

    fn scores_non_negative(&self) -> bool {
        self.sources
            .iter()
            .all(|source| source.scores_non_negative())
    }
}

/// Monotonic score-only floor shared by partition-local top-k collectors.
///
/// Equal-score candidates are never pruned because final ordering also uses
/// row id. The score-only floor is therefore a safe lower bound even when
/// partitions encounter ties in different orders.
#[derive(Debug)]
pub(super) struct CompetitiveScore {
    bits: AtomicU32,
    // Carry the query's test observer across the CPU worker boundary.
    #[cfg(test)]
    reqopt_dispatch_observer: Option<Arc<std::sync::atomic::AtomicBool>>,
}

impl Default for CompetitiveScore {
    fn default() -> Self {
        Self {
            bits: AtomicU32::new(f32::NEG_INFINITY.to_bits()),
            #[cfg(test)]
            reqopt_dispatch_observer: reqopt_bulk::DISPATCH_OBSERVER.try_with(Arc::clone).ok(),
        }
    }
}

impl CompetitiveScore {
    fn get(&self) -> f32 {
        f32::from_bits(self.bits.load(AtomicOrdering::Relaxed))
    }

    fn raise(&self, score: f32) {
        debug_assert!(!score.is_nan());
        let mut current = self.bits.load(AtomicOrdering::Relaxed);
        while score > f32::from_bits(current) {
            match self.bits.compare_exchange_weak(
                current,
                score.to_bits(),
                AtomicOrdering::Relaxed,
                AtomicOrdering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => current = actual,
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct HeapRow<K>(ScoredRow<K>);

impl<K: PartialEq> PartialEq for HeapRow<K> {
    fn eq(&self, other: &Self) -> bool {
        self.0.row_id == other.0.row_id && self.0.score.to_bits() == other.0.score.to_bits()
    }
}

impl<K: Eq> Eq for HeapRow<K> {}

impl<K: Ord> PartialOrd for HeapRow<K> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<K: Ord> Ord for HeapRow<K> {
    fn cmp(&self, other: &Self) -> Ordering {
        // The worst result is the heap maximum: lower score, then higher row id.
        other
            .0
            .score
            .total_cmp(&self.0.score)
            .then_with(|| self.0.row_id.cmp(&other.0.row_id))
    }
}

fn compare_scored_rows<K: Ord>(left: &ScoredRow<K>, right: &ScoredRow<K>) -> Ordering {
    right
        .score
        .total_cmp(&left.score)
        .then_with(|| left.row_id.cmp(&right.row_id))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CollectionStatus {
    Complete,
    ScoreFloorOverflow,
}

#[derive(Debug, Clone, Copy)]
enum TieHandling {
    ResolveByKey,
    RetainScoreFloor { max_buffered: usize },
}

/// The sole owner of top-k state for a compound scorer tree.
///
/// Resolved document keys use the normal `(score DESC, row_id ASC)` ordering
/// and keep exactly `limit` rows. An unresolved partition temporarily retains
/// its kth-score floor, but stops once the bounded resolution buffer fills.
pub(super) struct TopKCollector<K = u64> {
    limit: usize,
    heap: BinaryHeap<HeapRow<K>>,
    competitive_score: Arc<CompetitiveScore>,
    tie_handling: TieHandling,
}

impl<K: Copy + Ord> TopKCollector<K> {
    pub(super) fn new(limit: usize) -> Self {
        Self::with_competitive_score(limit, Arc::new(CompetitiveScore::default()))
    }

    pub(super) fn with_competitive_score(
        limit: usize,
        competitive_score: Arc<CompetitiveScore>,
    ) -> Self {
        Self::with_tie_handling(limit, competitive_score, TieHandling::ResolveByKey)
    }

    fn retaining_score_floor(
        limit: usize,
        competitive_score: Arc<CompetitiveScore>,
        max_buffered: usize,
    ) -> Self {
        debug_assert!(max_buffered >= limit);
        Self::with_tie_handling(
            limit,
            competitive_score,
            TieHandling::RetainScoreFloor { max_buffered },
        )
    }

    fn with_tie_handling(
        limit: usize,
        competitive_score: Arc<CompetitiveScore>,
        tie_handling: TieHandling,
    ) -> Self {
        Self {
            limit,
            heap: BinaryHeap::with_capacity(limit.min(DEFAULT_BLOCK_SIZE)),
            competitive_score,
            tie_handling,
        }
    }

    fn insert(&mut self, row: ScoredRow<K>) -> CollectionStatus {
        if self.limit == 0 {
            return CollectionStatus::Complete;
        }
        if self.heap.len() < self.limit {
            self.heap.push(HeapRow(row));
        } else {
            let worst = self.heap.peek().expect("a full top-k heap is non-empty").0;
            match row.score.total_cmp(&worst.score) {
                Ordering::Less => {}
                Ordering::Equal => match self.tie_handling {
                    TieHandling::ResolveByKey => {
                        if row.row_id < worst.row_id {
                            self.heap.pop();
                            self.heap.push(HeapRow(row));
                        }
                    }
                    TieHandling::RetainScoreFloor { max_buffered } => {
                        if self.heap.len() >= max_buffered {
                            self.raise_competitive_score();
                            return CollectionStatus::ScoreFloorOverflow;
                        }
                        self.heap.push(HeapRow(row));
                    }
                },
                Ordering::Greater => {
                    match self.tie_handling {
                        TieHandling::ResolveByKey => {
                            self.heap.pop();
                            self.heap.push(HeapRow(row));
                        }
                        TieHandling::RetainScoreFloor { max_buffered } => {
                            self.heap.push(HeapRow(row));
                            self.prune_obsolete_score_floors();
                            if self.heap.len() > max_buffered {
                                // This collector is discarded and the partition is
                                // retried with resolved keys. Keep its observable
                                // working set within the advertised bound meanwhile.
                                self.heap.pop();
                                self.raise_competitive_score();
                                return CollectionStatus::ScoreFloorOverflow;
                            }
                        }
                    }
                }
            }
        }
        self.raise_competitive_score();
        CollectionStatus::Complete
    }

    fn raise_competitive_score(&self) {
        if self.heap.len() >= self.limit
            && let Some(worst) = self.heap.peek()
        {
            self.competitive_score.raise(worst.0.score);
        }
    }

    fn prune_obsolete_score_floors(&mut self) {
        while self.heap.len() > self.limit {
            let floor = self
                .heap
                .peek()
                .expect("a non-empty top-k heap has a score floor")
                .0
                .score;
            let floor_count = self
                .heap
                .iter()
                .filter(|row| row.0.score.total_cmp(&floor) == Ordering::Equal)
                .count();
            if self.heap.len() - floor_count < self.limit {
                break;
            }
            self.heap
                .retain(|row| row.0.score.total_cmp(&floor) != Ordering::Equal);
        }
    }

    #[inline]
    fn reserve_for_cost(&mut self, cost: usize) {
        let capacity_limit = match self.tie_handling {
            TieHandling::ResolveByKey => self.limit,
            TieHandling::RetainScoreFloor { max_buffered } => max_buffered,
        };
        let expected = cost.min(capacity_limit);
        self.heap
            .reserve(expected.saturating_sub(self.heap.capacity()));
    }

    pub(super) fn collect_mapped(
        &mut self,
        scorer: &mut dyn ComposableScorer,
        mut map_document: impl FnMut(u64) -> Result<K>,
    ) -> Result<CollectionStatus> {
        self.collect_filter_map(scorer, |document| map_document(document).map(Some))
    }

    pub(super) fn collect_filter_map(
        &mut self,
        scorer: &mut dyn ComposableScorer,
        mut map_document: impl FnMut(u64) -> Result<Option<K>>,
    ) -> Result<CollectionStatus> {
        if self.limit == 0 {
            return Ok(CollectionStatus::Complete);
        }
        self.reserve_for_cost(scorer.cost());

        let mut last_min_score = self.competitive_score.get();
        scorer.set_min_competitive_score(last_min_score)?;
        let mut cached_window: Option<(u64, f32)> = None;
        let mut doc = scorer.next()?;
        while let Some(doc_id) = doc {
            let min_score = self.competitive_score.get();
            if min_score > last_min_score {
                scorer.set_min_competitive_score(min_score)?;
                last_min_score = min_score;
            }
            let (up_to, bounds_upper) = match cached_window {
                Some((up_to, upper)) if doc_id <= up_to => (up_to, upper),
                _ => {
                    let up_to = scorer.advance_shallow(doc_id)?;
                    let bounds = scorer.score_bounds(up_to)?;
                    cached_window = Some((up_to, bounds.upper));
                    (up_to, bounds.upper)
                }
            };
            if bounds_upper < min_score {
                cached_window = None;
                doc = if up_to == u64::MAX {
                    None
                } else {
                    scorer.advance(up_to + 1)?
                };
                continue;
            }

            // Phrase leaves expose their score from posting frequencies before
            // positions are decoded. Composite scorers combine those doc-local
            // uppers with sibling residuals, so a strict miss can bypass every
            // pending position confirmation. Equality remains live because row
            // id is the final top-k tie breaker.
            if min_score.is_finite()
                && scorer.supports_doc_local_confirmation_pruning()
                && scorer
                    .current_score_upper_bound()?
                    .is_some_and(|upper| upper < min_score)
            {
                doc = scorer.next()?;
                continue;
            }

            if let Some(match_cost) = scorer.match_cost()
                && (!match_cost.is_finite() || match_cost < 0.0)
            {
                return Err(Error::internal(format!(
                    "FTS scorer reported invalid two-phase match cost: {match_cost}"
                )));
            }
            if scorer.matches()? {
                let score = checked_score(scorer.score()?, "compound scorer")?;
                // A shared partition floor is already known to be globally
                // competitive. Scores strictly below it cannot enter final top-k.
                if score >= self.competitive_score.get() {
                    let document_key = scorer.document_key().ok_or_else(|| {
                        Error::internal(
                            "compound FTS scorer did not expose its current document key",
                        )
                    })?;
                    if let Some(row_id) = map_document(document_key)? {
                        let status = self.insert(ScoredRow { row_id, score });
                        if status == CollectionStatus::ScoreFloorOverflow {
                            return Ok(status);
                        }
                    }
                }
            }
            doc = scorer.next()?;
        }

        Ok(CollectionStatus::Complete)
    }

    fn into_candidates(self) -> Vec<ScoredRow<K>> {
        let mut rows = self.heap.into_iter().map(|row| row.0).collect::<Vec<_>>();
        rows.sort_unstable_by(compare_scored_rows);
        rows
    }

    pub(super) fn into_rows(self) -> Vec<ScoredRow<K>> {
        let limit = self.limit;
        let mut rows = self.into_candidates();
        rows.truncate(limit);
        rows
    }
}

impl TopKCollector<u64> {
    pub(super) fn collect(mut self, scorer: &mut dyn ComposableScorer) -> Result<Vec<ScoredRow>> {
        self.collect_mapped(scorer, Ok)?;
        Ok(self.into_rows())
    }
}

/// Evaluate a compound query over exact, materialized leaf result sets.
///
/// This is the bridge used by query-local residual postings: it keeps Boolean,
/// Boost, and MultiMatch semantics in the same scorer tree as the on-disk
/// compound path while allowing a different posting source.
#[doc(hidden)]
pub fn materialized_compound_top_k(
    query: &FtsQuery,
    leaves: Vec<Vec<(u64, f32)>>,
    limit: usize,
) -> Result<(Vec<u64>, Vec<f32>)> {
    let rows = collect_materialized_compound(query, leaves, limit, Ok)?;
    Ok(rows.into_iter().map(|row| (row.row_id, row.score)).unzip())
}

/// Evaluate materialized leaves, using the caller's key to break score ties.
/// The leaf keys still identify documents and are returned with the scores.
#[doc(hidden)]
pub fn materialized_compound_top_k_with_tiebreak(
    query: &FtsQuery,
    leaves: Vec<Vec<(u64, f32)>>,
    limit: usize,
    mut tiebreak: impl FnMut(u64) -> Result<u64>,
) -> Result<(Vec<u64>, Vec<f32>)> {
    let rows = collect_materialized_compound(query, leaves, limit, |document| {
        Ok((tiebreak(document)?, document))
    })?;
    Ok(rows
        .into_iter()
        .map(|row| (row.row_id.1, row.score))
        .unzip())
}

fn collect_materialized_compound<K: Copy + Ord>(
    query: &FtsQuery,
    leaves: Vec<Vec<(u64, f32)>>,
    limit: usize,
    rank_key: impl FnMut(u64) -> Result<K>,
) -> Result<Vec<ScoredRow<K>>> {
    let mut leaf_count = 0;
    let plan = CompoundScorerPlan::from_query(query, &mut leaf_count)?;
    if leaf_count != leaves.len() {
        return Err(Error::internal(format!(
            "compound FTS planned {leaf_count} leaves but received {} materialized leaves",
            leaves.len()
        )));
    }
    let mut scorers = leaves
        .into_iter()
        .map(|rows| {
            let rows = rows
                .into_iter()
                .map(|(row_id, score)| ScoredRow { row_id, score })
                .collect();
            MaterializedScorer::try_new(rows).map(|scorer| Some(Box::new(scorer) as BoxScorer<'_>))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut scorer = plan.build(&mut scorers)?;
    let mut collector = TopKCollector::new(limit);
    collector.collect_mapped(scorer.as_mut(), rank_key)?;
    Ok(collector.into_rows())
}

#[derive(Debug, Clone, Copy)]
pub(super) enum DisjunctionScore {
    Sum,
    Max,
}

pub(super) struct EmptyScorer;

impl ComposableScorer for EmptyScorer {
    fn doc(&self) -> Option<u64> {
        None
    }

    fn next(&mut self) -> Result<Option<u64>> {
        Ok(None)
    }

    fn advance(&mut self, _target: u64) -> Result<Option<u64>> {
        Ok(None)
    }

    fn cost(&self) -> usize {
        0
    }

    fn score(&mut self) -> Result<f32> {
        Err(Error::internal(
            "score requested from an empty compound FTS scorer",
        ))
    }

    fn advance_shallow(&mut self, _target: u64) -> Result<u64> {
        Ok(u64::MAX)
    }

    fn score_bounds(&mut self, _up_to: u64) -> Result<ScoreBounds> {
        Ok(ScoreBounds::ZERO)
    }

    fn global_score_upper_bound(&self) -> Option<f32> {
        Some(0.0)
    }

    fn set_min_competitive_score(&mut self, _min_score: f32) -> Result<()> {
        Ok(())
    }

    fn current_score_upper_bound(&mut self) -> Result<Option<f32>> {
        Ok(Some(0.0))
    }

    fn scores_non_negative(&self) -> bool {
        true
    }
}

struct ScaleScorer<'a> {
    child: BoxScorer<'a>,
    factor: f32,
    last_parent_score_floor: f32,
    #[cfg(test)]
    score_floor_translations: usize,
}

impl<'a> ScaleScorer<'a> {
    fn try_new(child: BoxScorer<'a>, factor: f32) -> Result<Self> {
        if !factor.is_finite() || factor < 0.0 {
            return Err(Error::invalid_input(format!(
                "MatchQuery boost must be finite and non-negative, got {factor}"
            )));
        }
        Ok(Self {
            child,
            factor,
            last_parent_score_floor: f32::NEG_INFINITY,
            #[cfg(test)]
            score_floor_translations: 0,
        })
    }
}

impl ComposableScorer for ScaleScorer<'_> {
    fn doc(&self) -> Option<u64> {
        self.child.doc()
    }

    fn document_key(&self) -> Option<u64> {
        self.child.document_key()
    }

    fn next(&mut self) -> Result<Option<u64>> {
        self.child.next()
    }

    fn advance(&mut self, target: u64) -> Result<Option<u64>> {
        self.child.advance(target)
    }

    fn cost(&self) -> usize {
        self.child.cost()
    }

    fn score(&mut self) -> Result<f32> {
        checked_score(self.child.score()? * self.factor, "MatchQuery boost")
    }

    fn advance_shallow(&mut self, target: u64) -> Result<u64> {
        self.child.advance_shallow(target)
    }

    fn score_bounds(&mut self, up_to: u64) -> Result<ScoreBounds> {
        Ok(self
            .child
            .score_bounds(up_to)?
            .scale_non_negative(self.factor))
    }

    fn global_score_upper_bound(&self) -> Option<f32> {
        self.child
            .global_score_upper_bound()
            .map(|upper| {
                ScoreBounds { lower: 0.0, upper }
                    .scale_non_negative(self.factor)
                    .upper
            })
            .filter(|upper| upper.is_finite() && *upper >= 0.0)
    }

    fn set_min_competitive_score(&mut self, min_score: f32) -> Result<()> {
        if min_score.is_nan() {
            return Err(Error::invalid_input(
                "minimum competitive MatchQuery score cannot be NaN",
            ));
        }
        if min_score <= self.last_parent_score_floor {
            return Ok(());
        }
        #[cfg(test)]
        {
            self.score_floor_translations += 1;
        }
        if let Some(child_floor) = exclusive_scaled_score_floor(min_score, self.factor) {
            self.child.set_min_competitive_score(child_floor)?;
        }
        self.last_parent_score_floor = min_score;
        Ok(())
    }

    fn current_score_upper_bound(&mut self) -> Result<Option<f32>> {
        Ok(self.child.current_score_upper_bound()?.map(|upper| {
            ScoreBounds { lower: 0.0, upper }
                .scale_non_negative(self.factor)
                .upper
        }))
    }

    fn supports_doc_local_confirmation_pruning(&self) -> bool {
        self.child.supports_doc_local_confirmation_pruning()
    }

    fn matches(&mut self) -> Result<bool> {
        self.child.matches()
    }

    fn match_cost(&self) -> Option<f32> {
        self.child.match_cost()
    }

    fn scores_non_negative(&self) -> bool {
        self.child.scores_non_negative()
    }
}

/// Union scorer used for Boolean SHOULD sums and MultiMatch DisMax.
pub(super) struct DisjunctionScorer<'a> {
    children: Vec<BoxScorer<'a>>,
    mode: DisjunctionScore,
    current: Option<u64>,
    confirmed_doc: Option<u64>,
    confirmed: Vec<bool>,
    min_competitive_score: f32,
}

impl<'a> DisjunctionScorer<'a> {
    pub(super) fn try_new(children: Vec<BoxScorer<'a>>, mode: DisjunctionScore) -> Result<Self> {
        if children.is_empty() {
            return Err(Error::internal(
                "FTS disjunction scorer requires at least one child",
            ));
        }
        let confirmed = vec![false; children.len()];
        Ok(Self {
            children,
            mode,
            current: None,
            confirmed_doc: None,
            confirmed,
            min_competitive_score: f32::NEG_INFINITY,
        })
    }

    fn set_current_from_children(&mut self) -> Option<u64> {
        self.current = self.children.iter().filter_map(|child| child.doc()).min();
        self.confirmed_doc = None;
        self.confirmed.fill(false);
        self.current
    }

    fn ensure_confirmed(&mut self) -> Result<bool> {
        let Some(current) = self.current else {
            return Ok(false);
        };
        if self.confirmed_doc == Some(current) {
            return Ok(self.confirmed.iter().any(|matched| *matched));
        }
        self.confirmed.fill(false);
        for (matched, child) in self.confirmed.iter_mut().zip(&mut self.children) {
            if child.doc() == Some(current) {
                *matched = child.matches()?;
            }
        }
        self.confirmed_doc = Some(current);
        Ok(self.confirmed.iter().any(|matched| *matched))
    }
}

impl ComposableScorer for DisjunctionScorer<'_> {
    fn doc(&self) -> Option<u64> {
        self.current
    }

    fn document_key(&self) -> Option<u64> {
        let current = self.current?;
        self.children
            .iter()
            .find(|child| child.doc() == Some(current))
            .and_then(|child| child.document_key())
    }

    fn next(&mut self) -> Result<Option<u64>> {
        match self.current {
            None => {
                for child in &mut self.children {
                    child.next()?;
                }
            }
            Some(current) => {
                for child in &mut self.children {
                    if child.doc() == Some(current) {
                        child.next()?;
                    }
                }
            }
        }
        Ok(self.set_current_from_children())
    }

    fn advance(&mut self, target: u64) -> Result<Option<u64>> {
        if self.current.is_some_and(|current| current >= target) {
            return Ok(self.current);
        }
        for child in &mut self.children {
            if child.doc().is_none_or(|doc| doc < target) {
                child.advance(target)?;
            }
        }
        Ok(self.set_current_from_children())
    }

    fn cost(&self) -> usize {
        self.children
            .iter()
            .map(|child| child.cost())
            .fold(0, usize::saturating_add)
    }

    fn score(&mut self) -> Result<f32> {
        if !self.ensure_confirmed()? {
            return Err(Error::internal(
                "FTS disjunction score requested for an unconfirmed document",
            ));
        }
        let mut score = match self.mode {
            DisjunctionScore::Sum => 0.0_f32,
            DisjunctionScore::Max => f32::NEG_INFINITY,
        };
        for (matched, child) in self.confirmed.iter().zip(&mut self.children) {
            if !matched {
                continue;
            }
            let child_score = child.score()?;
            score = match self.mode {
                DisjunctionScore::Sum => score + child_score,
                DisjunctionScore::Max => score.max(child_score),
            };
        }
        checked_score(score, "FTS disjunction")
    }

    fn advance_shallow(&mut self, target: u64) -> Result<u64> {
        let mut up_to = u64::MAX;
        for child in &mut self.children {
            if let Some(doc) = child.doc() {
                up_to = up_to.min(child.advance_shallow(target.max(doc))?);
            }
        }
        Ok(up_to)
    }

    fn score_bounds(&mut self, up_to: u64) -> Result<ScoreBounds> {
        let mut bounds = match self.mode {
            DisjunctionScore::Sum => ScoreBounds::ZERO,
            DisjunctionScore::Max => ScoreBounds {
                lower: f32::INFINITY,
                upper: f32::NEG_INFINITY,
            },
        };
        for child in &mut self.children {
            let child_bounds = if child.doc().is_some_and(|doc| doc <= up_to) {
                child.score_bounds(up_to)?
            } else {
                ScoreBounds::ZERO
            };
            bounds = match self.mode {
                DisjunctionScore::Sum => bounds.add(child_bounds.include_zero()),
                DisjunctionScore::Max => ScoreBounds {
                    lower: bounds.lower.min(child_bounds.lower),
                    upper: bounds.upper.max(child_bounds.upper),
                },
            };
        }
        if bounds.lower == f32::INFINITY {
            Ok(ScoreBounds::ZERO)
        } else {
            Ok(bounds)
        }
    }

    fn global_score_upper_bound(&self) -> Option<f32> {
        match self.mode {
            DisjunctionScore::Sum => sum_global_score_upper_bounds(&self.children),
            DisjunctionScore::Max => self.children.iter().try_fold(0.0_f32, |upper, child| {
                let child_upper = child.global_score_upper_bound()?;
                child_upper.is_finite().then_some(upper.max(child_upper))
            }),
        }
    }

    fn set_min_competitive_score(&mut self, min_score: f32) -> Result<()> {
        if min_score.is_nan() {
            return Err(Error::invalid_input(
                "minimum competitive FTS score cannot be NaN",
            ));
        }
        if min_score <= self.min_competitive_score {
            return Ok(());
        }
        self.min_competitive_score = min_score;
        // A child below a DisMax threshold cannot affect a competitive max.
        // Sum scorers need sibling-global bounds before translating the floor,
        // so they keep it at this node and prune from their combined block bound.
        if matches!(self.mode, DisjunctionScore::Max) {
            for child in &mut self.children {
                child.set_min_competitive_score(min_score)?;
            }
        }
        Ok(())
    }

    fn current_score_upper_bound(&mut self) -> Result<Option<f32>> {
        let Some(current) = self.current else {
            return Ok(None);
        };
        let mut upper = 0.0_f32;
        for child in &mut self.children {
            if child.doc() != Some(current) {
                continue;
            }
            let Some(child_upper) = child.current_score_upper_bound()? else {
                return Ok(None);
            };
            if !child_upper.is_finite() {
                return Ok(None);
            }
            upper = match self.mode {
                DisjunctionScore::Sum => {
                    ScoreBounds { lower: 0.0, upper }
                        .add(ScoreBounds {
                            lower: 0.0,
                            upper: child_upper.max(0.0),
                        })
                        .upper
                }
                DisjunctionScore::Max => upper.max(child_upper),
            };
        }
        Ok(upper.is_finite().then_some(upper))
    }

    fn supports_doc_local_confirmation_pruning(&self) -> bool {
        self.children
            .iter()
            .any(|child| child.supports_doc_local_confirmation_pruning())
    }

    fn matches(&mut self) -> Result<bool> {
        self.ensure_confirmed()
    }

    fn match_cost(&self) -> Option<f32> {
        self.children
            .iter()
            .filter_map(|child| child.match_cost())
            .reduce(|left, right| left + right)
    }

    fn scores_non_negative(&self) -> bool {
        self.children
            .iter()
            .all(|child| child.scores_non_negative())
    }
}

#[derive(Clone, Copy)]
struct ConjunctionShallowWindow {
    start: u64,
    up_to: u64,
    bounds: ScoreBounds,
    /// Block upper bound of the cheapest lead child in `[start, up_to]`.
    lead_upper: f32,
    /// Conservative sum of non-lead children's block upper bounds in `[start, up_to]`,
    /// used to prune the cheapest lead child before aligning more frequent clauses.
    rest_upper: f64,
    cached_lead_floor_at: f32,
    lead_block_floor: Option<f32>,
}

/// Intersection scorer that requires and scores every Boolean MUST child.
pub(super) struct RequiredConjunctionScorer<'a> {
    children: Vec<BoxScorer<'a>>,
    /// Child indices sorted by approximation cost, omitted when query order is
    /// already cheapest-first. `children` remains in query order so scoring and
    /// score-bound arithmetic stay bit-for-bit stable.
    approximation_order: Option<Vec<usize>>,
    /// Child indices sorted by two-phase confirmation cost. Children without a
    /// cost hint remain in query order after costed confirmations.
    confirmation_order: Option<Vec<usize>>,
    /// Precomputed guarded sibling upper-bound sums for each child, present when
    /// every child exposes a finite non-negative global upper bound and residual
    /// floor propagation across >= 2 children is sound.
    sibling_global_uppers: Option<Vec<f64>>,
    last_min_competitive_score: f32,
    shallow_window: Option<ConjunctionShallowWindow>,
    reported_shallow: Option<ConjunctionShallowWindow>,
    current: Option<u64>,
    confirmed_doc: Option<u64>,
    confirmed: bool,
}

fn compare_confirmation_cost(
    left: &dyn ComposableScorer,
    right: &dyn ComposableScorer,
) -> Ordering {
    match (left.match_cost(), right.match_cost()) {
        (Some(left), Some(right)) => left.total_cmp(&right),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

fn confirm_conjunction_children(
    children: &mut [BoxScorer<'_>],
    child_index: impl Fn(usize) -> usize,
) -> Result<bool> {
    for position in 0..children.len() {
        if !children[child_index(position)].matches()? {
            return Ok(false);
        }
    }
    Ok(true)
}

impl<'a> RequiredConjunctionScorer<'a> {
    pub(super) fn try_new(children: Vec<BoxScorer<'a>>) -> Result<Self> {
        if children.is_empty() {
            return Err(Error::internal(
                "FTS conjunction scorer requires at least one child",
            ));
        }
        let approximation_order = if children
            .windows(2)
            .all(|pair| pair[0].cost() <= pair[1].cost())
        {
            None
        } else {
            let mut order = (0..children.len()).collect::<Vec<_>>();
            order.sort_by_key(|&index| (children[index].cost(), index));
            Some(order)
        };
        for (index, child) in children.iter().enumerate() {
            if let Some(match_cost) = child.match_cost()
                && (!match_cost.is_finite() || match_cost < 0.0)
            {
                return Err(Error::internal(format!(
                    "FTS conjunction child {index} reported invalid two-phase match cost: {match_cost}"
                )));
            }
        }
        let confirmation_order = if children.windows(2).all(|pair| {
            compare_confirmation_cost(pair[0].as_ref(), pair[1].as_ref()) != Ordering::Greater
        }) {
            None
        } else {
            let mut order = (0..children.len()).collect::<Vec<_>>();
            order.sort_by(|&left, &right| {
                compare_confirmation_cost(children[left].as_ref(), children[right].as_ref())
                    .then_with(|| left.cmp(&right))
            });
            Some(order)
        };
        let sibling_global_uppers =
            if children.len() >= 2 && children.iter().all(|child| child.scores_non_negative()) {
                children
                    .iter()
                    .map(|child| {
                        child
                            .global_score_upper_bound()
                            .filter(|upper| upper.is_finite() && *upper >= 0.0)
                    })
                    .collect::<Option<Vec<_>>>()
                    .map(|uppers| {
                        let num_children = uppers.len();
                        // Guard against f64 rounding drift when summing multiple sibling bounds.
                        let sum_guard = if num_children == 2 {
                            1.0
                        } else {
                            1.0 + (num_children as f64) * f64::EPSILON
                        };
                        let mut prefix = vec![0.0_f64; num_children];
                        for i in 1..num_children {
                            prefix[i] = prefix[i - 1] + f64::from(uppers[i - 1]);
                        }
                        let mut sibling_uppers = vec![0.0_f64; num_children];
                        let mut suffix = 0.0_f64;
                        for i in (0..num_children).rev() {
                            sibling_uppers[i] = (prefix[i] + suffix) * sum_guard;
                            suffix += f64::from(uppers[i]);
                        }
                        sibling_uppers
                    })
            } else {
                None
            };
        Ok(Self {
            children,
            approximation_order,
            confirmation_order,
            sibling_global_uppers,
            last_min_competitive_score: f32::NEG_INFINITY,
            shallow_window: None,
            reported_shallow: None,
            current: None,
            confirmed_doc: None,
            confirmed: false,
        })
    }

    #[inline]
    fn approx_child_index(&self, position: usize) -> usize {
        match &self.approximation_order {
            Some(order) => order[position],
            None => position,
        }
    }

    fn exhaust(&mut self) -> Option<u64> {
        self.current = None;
        self.confirmed_doc = None;
        self.confirmed = false;
        self.shallow_window = None;
        self.reported_shallow = None;
        None
    }

    fn probe_shallow_window(
        &mut self,
        target: u64,
        min_score: f32,
    ) -> Result<Option<ConjunctionShallowWindow>> {
        let mut up_to = u64::MAX;
        for child in &mut self.children {
            let Some(doc) = child.doc() else {
                return Ok(None);
            };
            debug_assert!(doc <= target);
            let child_up_to = child.advance_shallow(target)?;
            if child_up_to < target {
                return Ok(None);
            }
            up_to = up_to.min(child_up_to);
        }
        let lead_idx = self.approx_child_index(0);
        let num_children = self.children.len();
        let mut bounds = ScoreBounds::ZERO;
        let mut lead_upper = 0.0_f32;
        let mut rest_upper = 0.0_f64;
        for (index, child) in self.children.iter_mut().enumerate() {
            let child_bounds = child.score_bounds(up_to)?;
            if !child_bounds.upper.is_finite() {
                return Ok(None);
            }
            let clamped_upper = child_bounds.upper.max(0.0);
            if index == lead_idx {
                lead_upper = clamped_upper;
            } else {
                rest_upper += f64::from(clamped_upper);
            }
            bounds = bounds.add(child_bounds);
        }
        if num_children > 2 {
            rest_upper *= 1.0 + (num_children as f64) * f64::EPSILON;
        }
        // Only pay per-doc frequency decoding for lead/doc-local pruning when
        // the required residual reaches at least half of the lead's block max;
        // loose floors (e.g. from ReqOpt residual subtraction) reject too few
        // postings to amortize eager frequency decoding.
        let lead_block_floor =
            residual_competitive_score_floor(min_score, rest_upper, num_children)
                .filter(|&floor| floor >= lead_upper * 0.5);
        Ok(bounds
            .upper
            .is_finite()
            .then_some(ConjunctionShallowWindow {
                start: target,
                up_to,
                bounds,
                lead_upper,
                rest_upper,
                cached_lead_floor_at: min_score,
                lead_block_floor,
            }))
    }

    fn align(&mut self, mut target: u64) -> Result<Option<u64>> {
        self.reported_shallow = None;
        let min_score = self.last_min_competitive_score;
        let can_prune = min_score.is_finite()
            && min_score > 0.0
            && self.children.len() >= 2
            && self.scores_non_negative();

        loop {
            if can_prune
                && let Some(window) = self.shallow_window
                && target >= window.start
                && target <= window.up_to
                && window.bounds.upper < min_score
            {
                self.shallow_window = None;
                if window.up_to == u64::MAX {
                    return Ok(self.exhaust());
                }
                target = window.up_to + 1;
            }

            let lead_idx = self.approx_child_index(0);
            let lead_doc = if self.children[lead_idx].doc().is_none_or(|doc| doc < target) {
                match self.children[lead_idx].advance(target)? {
                    Some(doc) => doc,
                    None => return Ok(self.exhaust()),
                }
            } else {
                self.children[lead_idx]
                    .doc()
                    .expect("checked lead child doc is present")
            };
            target = target.max(lead_doc);

            let mut tight_window = false;
            if can_prune {
                let mut all_positioned = true;
                let mut max_doc = target;
                for child in &self.children {
                    match child.doc() {
                        Some(doc) => max_doc = max_doc.max(doc),
                        None => {
                            all_positioned = false;
                            break;
                        }
                    }
                }
                if all_positioned {
                    target = max_doc;
                    let window = match self.shallow_window {
                        Some(mut window) if target >= window.start && target <= window.up_to => {
                            if min_score != window.cached_lead_floor_at {
                                window.lead_block_floor = residual_competitive_score_floor(
                                    min_score,
                                    window.rest_upper,
                                    self.children.len(),
                                )
                                .filter(|&floor| floor >= window.lead_upper * 0.5);
                                window.cached_lead_floor_at = min_score;
                                self.shallow_window = Some(window);
                            }
                            Some(window)
                        }
                        _ => {
                            let probed = self.probe_shallow_window(target, min_score)?;
                            self.shallow_window = probed;
                            probed
                        }
                    };
                    if let Some(window) = window {
                        if window.bounds.upper < min_score {
                            self.shallow_window = None;
                            if window.up_to == u64::MAX {
                                return Ok(self.exhaust());
                            }
                            target = window.up_to + 1;
                            continue;
                        }
                        if target > lead_doc {
                            continue;
                        }
                        if let Some(lead_floor) = window.lead_block_floor {
                            tight_window = true;
                            if self.children[lead_idx]
                                .current_score_upper_bound()?
                                .is_some_and(|upper| upper.is_finite() && upper < lead_floor)
                            {
                                if target == u64::MAX {
                                    return Ok(self.exhaust());
                                }
                                target += 1;
                                continue;
                            }
                        }
                    } else if target > lead_doc {
                        continue;
                    }
                }
            }

            let mut aligned = true;
            for position in 1..self.children.len() {
                let idx = self.approx_child_index(position);
                let child = &mut self.children[idx];
                let doc = if child.doc().is_none_or(|doc| doc < target) {
                    match child.advance(target)? {
                        Some(doc) => doc,
                        None => return Ok(self.exhaust()),
                    }
                } else {
                    child.doc().expect("checked child doc is present")
                };
                if doc > target {
                    target = doc;
                    aligned = false;
                    break;
                }
            }

            if aligned {
                self.current = Some(target);
                self.confirmed_doc = None;
                self.confirmed = false;
                if tight_window
                    && self
                        .current_score_upper_bound()?
                        .is_some_and(|upper| upper < min_score)
                {
                    if target == u64::MAX {
                        return Ok(self.exhaust());
                    }
                    target += 1;
                    continue;
                }
                return Ok(Some(target));
            }
        }
    }

    fn ensure_confirmed(&mut self) -> Result<bool> {
        let Some(current) = self.current else {
            return Ok(false);
        };
        if self.confirmed_doc == Some(current) {
            return Ok(self.confirmed);
        }
        self.confirmed = if let Some(order) = &self.confirmation_order {
            confirm_conjunction_children(&mut self.children, |position| order[position])?
        } else {
            confirm_conjunction_children(&mut self.children, |position| position)?
        };
        self.confirmed_doc = Some(current);
        Ok(self.confirmed)
    }
}

impl ComposableScorer for RequiredConjunctionScorer<'_> {
    fn doc(&self) -> Option<u64> {
        self.current
    }

    fn document_key(&self) -> Option<u64> {
        self.children.first().and_then(|child| child.document_key())
    }

    fn next(&mut self) -> Result<Option<u64>> {
        let target = match self.current {
            None => 0,
            Some(u64::MAX) => return Ok(None),
            Some(current) => current + 1,
        };
        self.align(target)
    }

    fn advance(&mut self, target: u64) -> Result<Option<u64>> {
        if self.current.is_some_and(|current| current >= target) {
            return Ok(self.current);
        }
        self.align(target)
    }

    fn cost(&self) -> usize {
        self.children
            .iter()
            .map(|child| child.cost())
            .min()
            .unwrap_or(0)
    }

    fn score(&mut self) -> Result<f32> {
        if !self.ensure_confirmed()? {
            return Err(Error::internal(
                "FTS conjunction score requested for an unconfirmed document",
            ));
        }
        let mut score = 0.0_f32;
        for child in &mut self.children {
            score += child.score()?;
        }
        checked_score(score, "FTS conjunction")
    }

    fn advance_shallow(&mut self, target: u64) -> Result<u64> {
        if let Some(window) = self.shallow_window
            && target >= window.start
            && target <= window.up_to
        {
            self.reported_shallow = Some(ConjunctionShallowWindow {
                start: target,
                ..window
            });
            return Ok(window.up_to);
        }
        self.reported_shallow = None;
        let mut up_to = u64::MAX;
        for child in &mut self.children {
            let child_target = child.doc().map_or(target, |doc| target.max(doc));
            up_to = up_to.min(child.advance_shallow(child_target)?);
        }
        Ok(up_to)
    }

    fn score_bounds(&mut self, up_to: u64) -> Result<ScoreBounds> {
        if let Some(reported) = self.reported_shallow {
            if up_to < reported.start || up_to > reported.up_to {
                return Err(Error::internal(format!(
                    "FTS conjunction score bound up_to={up_to} is outside shallow range [{}, {}]",
                    reported.start, reported.up_to
                )));
            }
            return Ok(reported.bounds);
        }
        let mut bounds = ScoreBounds::ZERO;
        for child in &mut self.children {
            bounds = bounds.add(child.score_bounds(up_to)?);
        }
        Ok(bounds)
    }

    fn global_score_upper_bound(&self) -> Option<f32> {
        self.scores_non_negative()
            .then(|| sum_global_score_upper_bounds(&self.children))
            .flatten()
    }

    fn set_min_competitive_score(&mut self, min_score: f32) -> Result<()> {
        if min_score.is_nan() {
            return Err(Error::invalid_input(
                "minimum competitive FTS score cannot be NaN",
            ));
        }
        if self.children.len() == 1 {
            self.children[0].set_min_competitive_score(min_score)?;
            return Ok(());
        }
        if min_score <= self.last_min_competitive_score {
            return Ok(());
        }
        self.last_min_competitive_score = min_score;
        let Some(sibling_uppers) = &self.sibling_global_uppers else {
            return Ok(());
        };
        let num_children = sibling_uppers.len();
        for (child, &other_upper) in self.children.iter_mut().zip(sibling_uppers) {
            if let Some(child_floor) =
                residual_competitive_score_floor(min_score, other_upper, num_children)
            {
                child.set_min_competitive_score(child_floor)?;
            }
        }
        Ok(())
    }

    fn current_score_upper_bound(&mut self) -> Result<Option<f32>> {
        let Some(current) = self.current else {
            return Ok(None);
        };
        let mut bounds = ScoreBounds::ZERO;
        for child in &mut self.children {
            if child.doc() != Some(current) {
                return Ok(None);
            }
            let Some(upper) = child.current_score_upper_bound()? else {
                return Ok(None);
            };
            if !upper.is_finite() {
                return Ok(None);
            }
            bounds = bounds.add(ScoreBounds {
                lower: 0.0,
                upper: upper.max(0.0),
            });
        }
        Ok(bounds.upper.is_finite().then_some(bounds.upper))
    }

    fn supports_doc_local_confirmation_pruning(&self) -> bool {
        self.children
            .iter()
            .any(|child| child.supports_doc_local_confirmation_pruning())
    }

    fn matches(&mut self) -> Result<bool> {
        self.ensure_confirmed()
    }

    fn match_cost(&self) -> Option<f32> {
        self.children
            .iter()
            .filter_map(|child| child.match_cost())
            .reduce(|left, right| left + right)
    }

    fn scores_non_negative(&self) -> bool {
        self.children
            .iter()
            .all(|child| child.scores_non_negative())
    }
}

/// Positive-driven Boost scorer with signed conservative bounds.
pub(super) struct BoostScorer<'a> {
    positive: BoxScorer<'a>,
    negative: BoxScorer<'a>,
    negative_boost: f32,
    negative_matches_doc: Option<u64>,
    negative_matches: bool,
}

impl<'a> BoostScorer<'a> {
    pub(super) fn try_new(
        positive: BoxScorer<'a>,
        negative: BoxScorer<'a>,
        negative_boost: f32,
    ) -> Result<Self> {
        if !negative_boost.is_finite() || negative_boost < 0.0 {
            return Err(Error::invalid_input(format!(
                "BoostQuery negative_boost must be finite and non-negative, got {negative_boost}"
            )));
        }
        Ok(Self {
            positive,
            negative,
            negative_boost,
            negative_matches_doc: None,
            negative_matches: false,
        })
    }

    fn reset_confirmation(&mut self) {
        self.negative_matches_doc = None;
        self.negative_matches = false;
    }

    fn confirm_negative(&mut self) -> Result<bool> {
        let Some(current) = self.positive.doc() else {
            return Ok(false);
        };
        if self.negative_matches_doc == Some(current) {
            return Ok(self.negative_matches);
        }
        self.negative_matches =
            self.negative.advance(current)? == Some(current) && self.negative.matches()?;
        self.negative_matches_doc = Some(current);
        Ok(self.negative_matches)
    }
}

impl ComposableScorer for BoostScorer<'_> {
    fn doc(&self) -> Option<u64> {
        self.positive.doc()
    }

    fn document_key(&self) -> Option<u64> {
        self.positive.document_key()
    }

    fn next(&mut self) -> Result<Option<u64>> {
        self.reset_confirmation();
        self.positive.next()
    }

    fn advance(&mut self, target: u64) -> Result<Option<u64>> {
        self.reset_confirmation();
        self.positive.advance(target)
    }

    fn cost(&self) -> usize {
        self.positive.cost()
    }

    fn score(&mut self) -> Result<f32> {
        let positive = self.positive.score()?;
        let score = if self.confirm_negative()? {
            positive - self.negative_boost * self.negative.score()?
        } else {
            positive
        };
        checked_score(score, "BoostQuery scorer")
    }

    fn advance_shallow(&mut self, target: u64) -> Result<u64> {
        let mut up_to = self.positive.advance_shallow(target)?;
        if self.negative.doc().is_none_or(|doc| doc < target) {
            self.negative.advance(target)?;
        }
        if let Some(doc) = self.negative.doc() {
            up_to = up_to.min(self.negative.advance_shallow(target.max(doc))?);
        }
        Ok(up_to)
    }

    fn score_bounds(&mut self, up_to: u64) -> Result<ScoreBounds> {
        let positive = self.positive.score_bounds(up_to)?;
        let negative = if self.negative.doc().is_some_and(|doc| doc <= up_to) {
            self.negative.score_bounds(up_to)?.include_zero()
        } else {
            ScoreBounds::ZERO
        };
        Ok(positive.subtract_scaled(negative, self.negative_boost))
    }

    fn set_min_competitive_score(&mut self, min_score: f32) -> Result<()> {
        // With a non-negative negative scorer, Boost can only demote the
        // positive score, so the parent's floor is safe for the positive side.
        if self.negative.scores_non_negative() {
            self.positive.set_min_competitive_score(min_score)?;
        }
        Ok(())
    }

    fn current_score_upper_bound(&mut self) -> Result<Option<f32>> {
        if self.negative.scores_non_negative() {
            self.positive.current_score_upper_bound()
        } else {
            Ok(None)
        }
    }

    fn supports_doc_local_confirmation_pruning(&self) -> bool {
        self.positive.supports_doc_local_confirmation_pruning()
    }

    fn matches(&mut self) -> Result<bool> {
        self.positive.matches()
    }

    fn match_cost(&self) -> Option<f32> {
        self.positive.match_cost()
    }
}

/// Required-plus-optional scorer that only touches the optional side when it
/// can change competitiveness or an exact score is requested.
///
/// The required scorer drives iteration. Once a score floor is available,
/// block bounds may either skip the whole range or temporarily turn the
/// optional approximation into a required iterator when the required score
/// cannot reach the floor on its own.
#[derive(Clone, Copy)]
struct ReqOptBounds {
    start: u64,
    up_to: u64,
    required: ScoreBounds,
    combined: ScoreBounds,
}

struct ReqOptScorer<'a> {
    required: BoxScorer<'a>,
    optional: BoxScorer<'a>,
    optional_global_upper: Option<f32>,
    current: Option<u64>,
    exhausted: bool,
    optional_initialized: bool,
    optional_is_required: bool,
    optional_checked_doc: Option<u64>,
    optional_matches: bool,
    confirmed_doc: Option<u64>,
    confirmed: bool,
    min_competitive_score: f32,
    shallow_target: Option<u64>,
    shallow_bounds: Option<ReqOptBounds>,
}

impl<'a> ReqOptScorer<'a> {
    fn new(required: BoxScorer<'a>, optional: BoxScorer<'a>) -> Self {
        debug_assert!(required.scores_non_negative());
        debug_assert!(optional.scores_non_negative());
        let optional_global_upper = optional
            .global_score_upper_bound()
            .filter(|upper| upper.is_finite() && *upper >= 0.0);
        Self {
            required,
            optional,
            optional_global_upper,
            current: None,
            exhausted: false,
            optional_initialized: false,
            optional_is_required: false,
            optional_checked_doc: None,
            optional_matches: false,
            confirmed_doc: None,
            confirmed: false,
            min_competitive_score: f32::NEG_INFINITY,
            shallow_target: None,
            shallow_bounds: None,
        }
    }

    fn set_current(&mut self, current: Option<u64>) {
        if self.current != current {
            self.optional_checked_doc = None;
            self.optional_matches = false;
            self.confirmed_doc = None;
            self.confirmed = false;
        }
        self.current = current;
        self.optional_is_required = false;
    }

    fn set_optional_required(&mut self, required: bool) {
        if self.optional_is_required != required {
            self.confirmed_doc = None;
            self.confirmed = false;
        }
        self.optional_is_required = required;
    }

    fn exhaust(&mut self) -> Option<u64> {
        self.exhausted = true;
        self.set_current(None);
        None
    }

    fn ensure_optional_at_or_after(&mut self, target: u64) -> Result<Option<u64>> {
        if !self.optional_initialized || self.optional.doc().is_some_and(|doc| doc < target) {
            self.optional.advance(target)?;
            self.optional_initialized = true;
        }
        Ok(self.optional.doc())
    }

    fn optional_matches_current(&mut self) -> Result<bool> {
        let Some(current) = self.current else {
            return Ok(false);
        };
        if self.optional_checked_doc == Some(current) {
            return Ok(self.optional_matches);
        }
        self.optional_matches = self.ensure_optional_at_or_after(current)? == Some(current)
            && self.optional.matches()?;
        self.optional_checked_doc = Some(current);
        Ok(self.optional_matches)
    }

    fn usable_bounds(bounds: ScoreBounds) -> bool {
        bounds.lower.is_finite() && bounds.upper.is_finite() && bounds.lower <= bounds.upper
    }

    fn bounds(&mut self, up_to: u64) -> Result<ReqOptBounds> {
        if let Some(bounds) = self.shallow_bounds
            && up_to >= self.shallow_target.unwrap_or(bounds.start)
            && up_to <= bounds.up_to
        {
            return Ok(bounds);
        }

        let start = self.shallow_target.unwrap_or(0);
        let required = self.required.score_bounds(up_to)?;
        let optional = if self.optional.doc().is_some_and(|doc| doc <= up_to) {
            let bounds = self.optional.score_bounds(up_to)?;
            if Self::usable_bounds(bounds) {
                bounds.include_zero()
            } else {
                ScoreBounds::UNBOUNDED
            }
        } else {
            ScoreBounds::ZERO
        };
        let combined = required.add(optional);
        let bounds = ReqOptBounds {
            start,
            up_to,
            required,
            combined,
        };
        self.shallow_bounds = Some(bounds);
        Ok(bounds)
    }

    fn position(&mut self, mut target: u64) -> Result<Option<u64>> {
        if self.exhausted {
            return Ok(None);
        }

        'search: loop {
            let bounds = self
                .shallow_bounds
                .filter(|bounds| target >= bounds.start && target <= bounds.up_to);

            if self.min_competitive_score.is_finite()
                && self.min_competitive_score > 0.0
                && let Some(bounds) = bounds
                && Self::usable_bounds(bounds.required)
                && Self::usable_bounds(bounds.combined)
            {
                if bounds.combined.upper < self.min_competitive_score {
                    if bounds.up_to == u64::MAX {
                        return Ok(self.exhaust());
                    }
                    target = bounds.up_to + 1;
                    self.shallow_bounds = None;
                    continue;
                }

                if bounds.required.upper < self.min_competitive_score {
                    // The optional contribution is necessary throughout this
                    // cached shallow range. Intersect approximations until
                    // both sides agree or the range is exhausted.
                    let Some(mut required_doc) = self.required.advance(target)? else {
                        return Ok(self.exhaust());
                    };
                    if required_doc > bounds.up_to {
                        target = required_doc;
                        self.shallow_bounds = None;
                        continue;
                    }
                    self.set_current(Some(required_doc));
                    self.set_optional_required(true);
                    loop {
                        self.set_current(Some(required_doc));
                        self.set_optional_required(true);
                        let Some(optional_doc) = self.ensure_optional_at_or_after(required_doc)?
                        else {
                            if bounds.up_to == u64::MAX {
                                return Ok(self.exhaust());
                            }
                            target = bounds.up_to + 1;
                            self.shallow_bounds = None;
                            continue 'search;
                        };
                        if optional_doc > bounds.up_to {
                            if bounds.up_to == u64::MAX {
                                return Ok(self.exhaust());
                            }
                            target = bounds.up_to + 1;
                            self.shallow_bounds = None;
                            continue 'search;
                        }
                        if optional_doc == required_doc {
                            return Ok(self.current);
                        }
                        let Some(next_required) = self.required.advance(optional_doc)? else {
                            return Ok(self.exhaust());
                        };
                        if next_required > bounds.up_to {
                            target = next_required;
                            self.shallow_bounds = None;
                            continue 'search;
                        }
                        required_doc = next_required;
                    }
                }
            }

            let Some(required_doc) = self.required.advance(target)? else {
                return Ok(self.exhaust());
            };
            self.set_current(Some(required_doc));
            self.set_optional_required(false);
            return Ok(self.current);
        }
    }

    fn ensure_confirmed(&mut self) -> Result<bool> {
        let Some(current) = self.current else {
            return Ok(false);
        };
        if self.confirmed_doc == Some(current) {
            return Ok(self.confirmed);
        }
        self.confirmed = self.required.matches()?
            && (!self.optional_is_required || self.optional_matches_current()?);
        self.confirmed_doc = Some(current);
        Ok(self.confirmed)
    }
}

impl ComposableScorer for ReqOptScorer<'_> {
    fn doc(&self) -> Option<u64> {
        self.current
    }

    fn document_key(&self) -> Option<u64> {
        self.required.document_key()
    }

    fn next(&mut self) -> Result<Option<u64>> {
        let target = match self.current {
            None => 0,
            Some(u64::MAX) => return Ok(self.exhaust()),
            Some(current) => current + 1,
        };
        self.position(target)
    }

    fn advance(&mut self, target: u64) -> Result<Option<u64>> {
        if self.current.is_some_and(|current| current >= target) {
            return Ok(self.current);
        }
        self.position(target)
    }

    fn cost(&self) -> usize {
        self.required.cost()
    }

    fn score(&mut self) -> Result<f32> {
        if !self.ensure_confirmed()? {
            return Err(Error::internal(
                "required-plus-optional FTS score requested for an unconfirmed document",
            ));
        }
        let mut score = self.required.score()?;
        if self.optional_matches_current()? {
            score += self.optional.score()?;
        }
        checked_score(score, "required-plus-optional FTS scorer")
    }

    fn advance_shallow(&mut self, target: u64) -> Result<u64> {
        let target = self.current.map_or(target, |current| target.max(current));
        if let Some(bounds) = self.shallow_bounds
            && target >= bounds.start
            && target <= bounds.up_to
        {
            self.shallow_target = Some(target);
            return Ok(bounds.up_to);
        }
        self.shallow_bounds = None;
        self.shallow_target = Some(target);
        let mut up_to = self.required.advance_shallow(target)?;
        match self.ensure_optional_at_or_after(target)? {
            Some(optional_doc) if optional_doc <= target => {
                up_to = up_to.min(self.optional.advance_shallow(target)?);
            }
            Some(optional_doc) => {
                up_to = up_to.min(optional_doc.saturating_sub(1));
            }
            None => {}
        }
        Ok(up_to)
    }

    fn score_bounds(&mut self, up_to: u64) -> Result<ScoreBounds> {
        Ok(self.bounds(up_to)?.combined)
    }

    fn global_score_upper_bound(&self) -> Option<f32> {
        let required = self.required.global_score_upper_bound()?;
        let optional = self.optional.global_score_upper_bound()?;
        let combined = ScoreBounds {
            lower: 0.0,
            upper: required,
        }
        .add(ScoreBounds {
            lower: 0.0,
            upper: optional,
        })
        .upper;
        combined.is_finite().then_some(combined)
    }

    fn set_min_competitive_score(&mut self, min_score: f32) -> Result<()> {
        if min_score.is_nan() {
            return Err(Error::invalid_input(
                "minimum competitive FTS score cannot be NaN",
            ));
        }
        if min_score > self.min_competitive_score {
            self.min_competitive_score = min_score;
            if let Some(opt_upper) = self.optional_global_upper
                && let Some(req_floor) =
                    residual_competitive_score_floor(min_score, f64::from(opt_upper), 2)
            {
                self.required.set_min_competitive_score(req_floor)?;
            }
        }
        Ok(())
    }

    fn current_score_upper_bound(&mut self) -> Result<Option<f32>> {
        let Some(current) = self.current else {
            return Ok(None);
        };
        let Some(required_upper) = self.required.current_score_upper_bound()? else {
            return Ok(None);
        };
        if !required_upper.is_finite() {
            return Ok(None);
        }
        if required_upper >= self.min_competitive_score {
            // The required side alone keeps this document competitive. Keep
            // the optional iterator lazy; scoring will align it only for a
            // surviving candidate.
            return Ok(Some(f32::INFINITY));
        }
        let optional_upper = if self.ensure_optional_at_or_after(current)? == Some(current) {
            let Some(optional_upper) = self.optional.current_score_upper_bound()? else {
                return Ok(None);
            };
            if !optional_upper.is_finite() {
                return Ok(None);
            }
            optional_upper.max(0.0)
        } else {
            0.0
        };
        let upper = ScoreBounds {
            lower: 0.0,
            upper: required_upper.max(0.0),
        }
        .add(ScoreBounds {
            lower: 0.0,
            upper: optional_upper,
        })
        .upper;
        Ok(upper.is_finite().then_some(upper))
    }

    fn supports_doc_local_confirmation_pruning(&self) -> bool {
        self.required.supports_doc_local_confirmation_pruning()
            || self.optional.supports_doc_local_confirmation_pruning()
    }

    fn matches(&mut self) -> Result<bool> {
        self.ensure_confirmed()
    }

    fn match_cost(&self) -> Option<f32> {
        self.required
            .match_cost()
            .into_iter()
            .chain(self.optional.match_cost())
            .reduce(|left, right| left + right)
    }

    fn scores_non_negative(&self) -> bool {
        true
    }
}

/// Boolean scorer preserving the current membership and score semantics.
pub(super) struct BooleanScorer<'a> {
    driver: BoxScorer<'a>,
    optional: Option<BoxScorer<'a>>,
    prohibited: Option<BoxScorer<'a>>,
    current: Option<u64>,
    confirmed_doc: Option<u64>,
    confirmed: bool,
    optional_matches: bool,
    defer_confirmation: bool,
}

impl<'a> BooleanScorer<'a> {
    pub(super) fn try_new(
        should: Vec<BoxScorer<'a>>,
        must: Vec<BoxScorer<'a>>,
        mut must_not: Vec<BoxScorer<'a>>,
    ) -> Result<Self> {
        let (driver, optional) = if must.is_empty() {
            if should.is_empty() {
                return Err(Error::invalid_input(
                    "boolean query must have at least one should/must query",
                ));
            }
            let driver = if let Some(global_bounds) = ShouldMaxScoreScorer::global_bounds(&should) {
                Box::new(ShouldMaxScoreScorer::new(should, global_bounds)) as BoxScorer<'a>
            } else {
                Box::new(DisjunctionScorer::try_new(should, DisjunctionScore::Sum)?)
                    as BoxScorer<'a>
            };
            (driver, None)
        } else {
            let mut optional = if should.is_empty() {
                None
            } else {
                Some(
                    Box::new(DisjunctionScorer::try_new(should, DisjunctionScore::Sum)?)
                        as BoxScorer<'a>,
                )
            };
            let required = Box::new(RequiredConjunctionScorer::try_new(must)?) as BoxScorer<'a>;
            let driver = if required.scores_non_negative()
                && optional
                    .as_ref()
                    .is_some_and(|optional| optional.scores_non_negative())
            {
                Box::new(ReqOptScorer::new(
                    required,
                    optional
                        .take()
                        .expect("checked that the optional scorer is present"),
                )) as BoxScorer<'a>
            } else {
                required
            };
            (driver, optional)
        };
        let prohibited = match must_not.len() {
            0 => None,
            1 => must_not.pop(),
            _ => Some(
                Box::new(DisjunctionScorer::try_new(must_not, DisjunctionScore::Max)?)
                    as BoxScorer<'a>,
            ),
        };
        let scores_non_negative = driver.scores_non_negative()
            && optional
                .as_ref()
                .is_none_or(|optional| optional.scores_non_negative());
        let has_doc_local_confirmation = driver.supports_doc_local_confirmation_pruning()
            || optional
                .as_ref()
                .is_some_and(|optional| optional.supports_doc_local_confirmation_pruning())
            || prohibited
                .as_ref()
                .is_some_and(|prohibited| prohibited.supports_doc_local_confirmation_pruning());
        Ok(Self {
            driver,
            optional,
            prohibited,
            current: None,
            confirmed_doc: None,
            confirmed: false,
            optional_matches: false,
            defer_confirmation: scores_non_negative && has_doc_local_confirmation,
        })
    }

    fn set_current(&mut self, current: Option<u64>) -> Option<u64> {
        if self.current != current {
            self.confirmed_doc = None;
            self.confirmed = false;
            self.optional_matches = false;
        }
        self.current = current;
        current
    }

    fn ensure_confirmed(&mut self) -> Result<bool> {
        let Some(current) = self.current else {
            return Ok(false);
        };
        if self.confirmed_doc == Some(current) {
            return Ok(self.confirmed);
        }
        if !self.driver.matches()? {
            self.confirmed_doc = Some(current);
            self.confirmed = false;
            return Ok(false);
        }
        if let Some(prohibited) = &mut self.prohibited
            && prohibited.advance(current)? == Some(current)
            && prohibited.matches()?
        {
            self.confirmed_doc = Some(current);
            self.confirmed = false;
            return Ok(false);
        }
        self.optional_matches = if let Some(optional) = &mut self.optional {
            optional.advance(current)? == Some(current) && optional.matches()?
        } else {
            false
        };
        self.confirmed_doc = Some(current);
        self.confirmed = true;
        Ok(true)
    }

    fn next_candidate(&mut self, target: Option<u64>) -> Result<Option<u64>> {
        let mut candidate = match target {
            Some(target) => self.driver.advance(target)?,
            None => self.driver.next()?,
        };
        loop {
            self.set_current(candidate);
            if self.defer_confirmation || candidate.is_none() || self.ensure_confirmed()? {
                return Ok(self.current);
            }
            candidate = self.driver.next()?;
        }
    }
}

impl ComposableScorer for BooleanScorer<'_> {
    fn doc(&self) -> Option<u64> {
        self.current
    }

    fn document_key(&self) -> Option<u64> {
        self.driver.document_key()
    }

    fn next(&mut self) -> Result<Option<u64>> {
        self.next_candidate(None)
    }

    fn advance(&mut self, target: u64) -> Result<Option<u64>> {
        if self.current.is_some_and(|current| current >= target) {
            return Ok(self.current);
        }
        self.next_candidate(Some(target))
    }

    fn cost(&self) -> usize {
        self.driver.cost()
    }

    fn score(&mut self) -> Result<f32> {
        if !self.ensure_confirmed()? {
            return Err(Error::internal(
                "Boolean FTS score requested for an unconfirmed document",
            ));
        }
        let mut score = self.driver.score()?;
        if self.optional_matches
            && let Some(optional) = &mut self.optional
        {
            score += optional.score()?;
        }
        checked_score(score, "BooleanQuery scorer")
    }

    fn advance_shallow(&mut self, target: u64) -> Result<u64> {
        let mut up_to = self.driver.advance_shallow(target)?;
        if let Some(optional) = &mut self.optional
            && let Some(doc) = optional.doc()
        {
            up_to = up_to.min(optional.advance_shallow(target.max(doc))?);
        }
        Ok(up_to)
    }

    fn score_bounds(&mut self, up_to: u64) -> Result<ScoreBounds> {
        let mut bounds = self.driver.score_bounds(up_to)?;
        if let Some(optional) = &mut self.optional
            && optional.doc().is_some_and(|doc| doc <= up_to)
        {
            bounds = bounds.add(optional.score_bounds(up_to)?.include_zero());
        }
        Ok(bounds)
    }

    fn global_score_upper_bound(&self) -> Option<f32> {
        if !self.scores_non_negative() {
            return None;
        }
        let driver = self.driver.global_score_upper_bound()?;
        let combined = if let Some(optional) = &self.optional {
            let optional = optional.global_score_upper_bound()?;
            ScoreBounds {
                lower: 0.0,
                upper: driver,
            }
            .add(ScoreBounds {
                lower: 0.0,
                upper: optional,
            })
            .upper
        } else {
            driver
        };
        (combined.is_finite() && combined >= 0.0).then_some(combined)
    }

    fn set_min_competitive_score(&mut self, min_score: f32) -> Result<()> {
        // When SHOULD is also present, a global sibling bound is required to
        // translate the parent threshold safely. The combined block bound still
        // prunes at this node. Without SHOULD, driver score is the full score.
        if self.optional.is_none() {
            self.driver.set_min_competitive_score(min_score)?;
        }
        Ok(())
    }

    fn current_score_upper_bound(&mut self) -> Result<Option<f32>> {
        let Some(current) = self.current else {
            return Ok(None);
        };
        if !self.scores_non_negative() {
            return Ok(None);
        }
        let Some(driver_upper) = self.driver.current_score_upper_bound()? else {
            return Ok(None);
        };
        if !driver_upper.is_finite() {
            return Ok(None);
        }
        let optional_upper = if let Some(optional) = &mut self.optional {
            if optional.advance(current)? == Some(current) {
                let Some(optional_upper) = optional.current_score_upper_bound()? else {
                    return Ok(None);
                };
                if !optional_upper.is_finite() {
                    return Ok(None);
                }
                optional_upper.max(0.0)
            } else {
                0.0
            }
        } else {
            0.0
        };
        let upper = ScoreBounds {
            lower: 0.0,
            upper: driver_upper,
        }
        .add(ScoreBounds {
            lower: 0.0,
            upper: optional_upper,
        })
        .upper;
        Ok(upper.is_finite().then_some(upper))
    }

    fn supports_doc_local_confirmation_pruning(&self) -> bool {
        self.defer_confirmation
    }

    fn matches(&mut self) -> Result<bool> {
        self.ensure_confirmed()
    }

    fn match_cost(&self) -> Option<f32> {
        self.driver
            .match_cost()
            .into_iter()
            .chain(
                self.optional
                    .as_ref()
                    .and_then(|optional| optional.match_cost()),
            )
            .chain(
                self.prohibited
                    .as_ref()
                    .and_then(|prohibited| prohibited.match_cost()),
            )
            .reduce(|left, right| left + right)
    }

    fn scores_non_negative(&self) -> bool {
        self.driver.scores_non_negative()
            && self
                .optional
                .as_ref()
                .is_none_or(|optional| optional.scores_non_negative())
    }
}

#[derive(Clone)]
pub(super) enum LeafQuery {
    Match(MatchQuery),
    Phrase(PhraseQuery),
}

impl LeafQuery {
    pub(super) fn terms(&self) -> &str {
        match self {
            Self::Match(query) => &query.terms,
            Self::Phrase(query) => &query.terms,
        }
    }

    pub(super) fn operator(&self) -> Operator {
        match self {
            Self::Match(query) => query.operator,
            Self::Phrase(_) => Operator::And,
        }
    }

    pub(super) fn effective_params(&self, params: &FtsSearchParams) -> FtsSearchParams {
        match self {
            Self::Match(query) => params
                .clone()
                .with_limit(None)
                .with_phrase_slop(None)
                .with_fuzziness(query.fuzziness)
                .with_max_expansions(query.max_expansions)
                .with_prefix_length(query.prefix_length)
                .with_last_as_prefix(query.last_as_prefix),
            Self::Phrase(query) => params
                .clone()
                .with_limit(None)
                .with_phrase_slop(Some(query.slop)),
        }
    }
}

pub(super) fn collect_leaf_queries(query: &FtsQuery, leaves: &mut Vec<LeafQuery>) -> Result<()> {
    match query {
        FtsQuery::Match(query) => leaves.push(LeafQuery::Match(query.clone())),
        FtsQuery::Phrase(query) => leaves.push(LeafQuery::Phrase(query.clone())),
        FtsQuery::Boost(query) => {
            collect_leaf_queries(&query.positive, leaves)?;
            collect_leaf_queries(&query.negative, leaves)?;
        }
        FtsQuery::MultiMatch(query) => {
            leaves.extend(query.match_queries.iter().cloned().map(LeafQuery::Match));
        }
        FtsQuery::Boolean(query) => {
            for child in query
                .should
                .iter()
                .chain(&query.must)
                .chain(&query.must_not)
            {
                collect_leaf_queries(child, leaves)?;
            }
        }
        FtsQuery::CombinedFields(_) => return Err(combined_fields_unsupported()),
    }
    Ok(())
}

/// A `combined_fields` node reaching the compound scorer is a planner bug.
///
/// Every leaf here draws its postings from one column's index and scores them
/// with a `MemBM25Scorer`, whereas BM25F blends `tf'`/`dl'`/`docFreq'` across
/// several columns before scoring. The planner keeps such trees out via
/// `supports_compound_scorer`, so this is an explicit error.
fn combined_fields_unsupported() -> Error {
    Error::not_supported(
        "the compound FTS scorer cannot score a combined_fields (BM25F) node: its statistics \
         are blended across columns and do not fit the single-index leaf protocol",
    )
}

/// A prepared scoring leaf retaining its Match or Phrase semantics.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub enum PreparedFtsQueryLeaf {
    /// Term matching with the globally selected fuzzy vocabulary.
    Match(PreparedBm25Query),
    /// Phrase matching with the original token positions.
    Phrase(PreparedBm25Query),
}

/// Prepared query leaves and their shared corpus-wide BM25 scorer.
///
/// Leaf order follows [`collect_leaf_queries`], so callers can preserve the
/// identity and Match term groups or Phrase token positions of every scoring
/// leaf when moving statistics between distributed executors.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct PreparedFtsGlobalStatistics {
    scorer: Arc<MemBM25Scorer>,
    query_leaves: Vec<PreparedFtsQueryLeaf>,
}

impl PreparedFtsGlobalStatistics {
    /// BM25 statistics covering every term referenced by `query_leaves`.
    #[doc(hidden)]
    pub fn scorer(&self) -> &Arc<MemBM25Scorer> {
        &self.scorer
    }

    /// Canonically ordered prepared Match and Phrase leaves.
    #[doc(hidden)]
    pub fn query_leaves(&self) -> &[PreparedFtsQueryLeaf] {
        &self.query_leaves
    }
}

#[doc(hidden)]
pub use leaf_prepare::{
    FtsGlobalStatisticsAccumulator, FtsGlobalStatisticsSegmentPlan, SegmentStatsDelta,
};

/// Validate that a query can be prepared for global FTS statistics before
/// opening any physical index segments.
#[doc(hidden)]
pub fn validate_fts_global_statistics_query(query: &FtsQuery) -> Result<()> {
    let mut leaf_queries = Vec::new();
    collect_leaf_queries(query, &mut leaf_queries)?;
    if leaf_queries.is_empty() {
        return Err(Error::invalid_input(
            "FTS query must contain at least one scoring leaf",
        ));
    }
    Ok(())
}

/// Prepare every scoring leaf and one corpus-wide BM25 scorer for a
/// one-column FTS query.
///
/// Compound queries can contain multiple leaves with different fuzzy and
/// phrase parameters. This helper applies each leaf's effective parameters,
/// collects fuzzy expansions across every supplied segment, and retains each
/// leaf's final vocabulary with its Match term groups or Phrase token
/// positions alongside a scorer whose term table is complete for every leaf.
///
/// ```no_run
/// # use std::sync::Arc;
/// # use lance_core::Result;
/// # use lance_index::scalar::inverted::{
/// #     InvertedIndex, prepare_fts_global_statistics,
/// #     query::{FtsQuery, FtsSearchParams},
/// # };
/// # async fn example(
/// #     indices: &[Arc<InvertedIndex>],
/// #     query: &FtsQuery,
/// #     params: &FtsSearchParams,
/// # ) -> Result<()> {
/// let statistics = prepare_fts_global_statistics(indices, query, params, None).await?;
/// assert!(statistics.scorer().num_docs() > 0);
/// assert!(!statistics.query_leaves().is_empty());
/// # Ok(())
/// # }
/// ```
pub async fn prepare_fts_global_statistics(
    indices: &[Arc<InvertedIndex>],
    query: &FtsQuery,
    params: &FtsSearchParams,
    metrics: Option<&dyn MetricsCollector>,
) -> Result<PreparedFtsGlobalStatistics> {
    let first_index = indices
        .first()
        .ok_or_else(|| Error::invalid_input("FTS index requires at least one segment"))?;
    let mut leaf_queries = Vec::new();
    collect_leaf_queries(query, &mut leaf_queries)?;
    if leaf_queries.is_empty() {
        return Err(Error::invalid_input(
            "FTS query must contain at least one scoring leaf",
        ));
    }

    leaf_prepare::prepare_fts_global_statistics_leaves(
        indices,
        first_index,
        leaf_queries,
        params,
        metrics,
    )
    .await
}

struct PreparedLeaf {
    query: Arc<PreparedBm25Query>,
    params: Arc<FtsSearchParams>,
    operator: Operator,
}

pub(super) fn tokenize_leaf(
    index: &InvertedIndex,
    leaf: &LeafQuery,
    params: &FtsSearchParams,
) -> Result<Tokens> {
    let mut tokenizer = match leaf {
        LeafQuery::Match(_) => index.tokenizer_for_match_query(params.fuzziness),
        LeafQuery::Phrase(_) => index.tokenizer(),
    };
    try_collect_query_tokens(leaf.terms(), &mut tokenizer)
}

async fn prepare_compound_query(
    indices: &[Arc<InvertedIndex>],
    query: &FtsQuery,
    params: &FtsSearchParams,
    metrics: &dyn MetricsCollector,
    base_scorer: Option<Arc<MemBM25Scorer>>,
    prepared_leaves: Option<&[Arc<PreparedBm25Query>]>,
) -> Result<(CompoundScorerPlan, Vec<PreparedLeaf>)> {
    let first_index = indices
        .first()
        .ok_or_else(|| Error::invalid_input("compound FTS requires at least one index segment"))?;
    let mut leaf_queries = Vec::new();
    collect_leaf_queries(query, &mut leaf_queries)?;
    let mut num_plan_leaves = 0;
    let plan = CompoundScorerPlan::from_query(query, &mut num_plan_leaves)?;
    if num_plan_leaves != leaf_queries.len() {
        return Err(Error::internal(format!(
            "compound FTS planned {num_plan_leaves} leaves but prepared {}",
            leaf_queries.len()
        )));
    }

    if let Some(prepared_leaves) = prepared_leaves
        && prepared_leaves.len() != leaf_queries.len()
    {
        return Err(Error::invalid_input(format!(
            "prepared compound FTS leaves count ({}) does not match query leaf count ({})",
            prepared_leaves.len(),
            leaf_queries.len()
        )));
    }
    let leaves = leaf_prepare::prepare_compound_leaves(
        indices,
        first_index,
        leaf_queries,
        params,
        metrics,
        base_scorer,
        prepared_leaves,
    )
    .await?;
    Ok((plan, leaves))
}

struct LoadedLeaf {
    postings: Vec<PostingIterator>,
    params: Arc<FtsSearchParams>,
    operator: Operator,
    scorer: Arc<MemBM25Scorer>,
}

#[allow(clippy::large_enum_variant)]
enum LoadedDocuments {
    Legacy(Arc<DocSet>),
    Modern {
        documents: Arc<PartitionDocuments>,
        lengths: Arc<DocLengths>,
        visibility: DocVisibility,
        projection: Option<ResidentAddressProjection>,
    },
}

pub(super) struct StableCompoundSearch {
    pub(super) resolver: FtsStableRowIdResolver,
    pub(super) pool: Arc<dyn MemoryPool>,
}

struct LoadedPartition {
    segment_ordinal: usize,
    partition_ordinal: usize,
    partition: Arc<InvertedPartition>,
    documents: LoadedDocuments,
    leaves: Vec<LoadedLeaf>,
    stable_row_id: Option<FtsStableRowIdFn>,
}

async fn load_compound_partition(
    segment_ordinal: usize,
    partition_ordinal: usize,
    partition: Arc<InvertedPartition>,
    leaves: &[PreparedLeaf],
    mask: Arc<RowAddrMask>,
    metrics: Arc<dyn MetricsCollector>,
    stable_order: Option<&StableCompoundSearch>,
) -> Result<Option<LoadedPartition>> {
    let io_stats = metrics.io_stats().map(|s| s.recorder());
    // Resolve visibility first so a selective prefilter can skip posting and length I/O.
    let modern_prep = if partition.docs.legacy().is_none() {
        let documents = partition.docs.modern().cloned().ok_or_else(|| {
            Error::internal("FTS partition contains neither legacy nor modern documents")
        })?;
        let materialize_selected = mask.max_len().is_some_and(|selected| {
            u128::from(selected).saturating_mul(100)
                <= u128::from(*FLAT_SEARCH_PERCENT_THRESHOLD)
                    .saturating_mul(documents.len() as u128)
        });
        if mask.max_len() == Some(0) {
            return Ok(None);
        }
        let (visibility, projection) = if let Some(stable) = stable_order {
            // Reserve or pin before resolving visibility, which can load the column.
            let (pinned_reverse_lookup, lookup_bytes) =
                if materialize_selected && !mask.is_select_all() {
                    documents.pin_or_size_reverse_lookup()
                } else {
                    (None, 0)
                };
            let lookup_reservation = if lookup_bytes > 0 {
                let reservation =
                    MemoryConsumer::new("FtsStableRowIdReverseLookup").register(&stable.pool);
                reserve_bytes(Some(&reservation), lookup_bytes)?;
                Some(Arc::new(reservation))
            } else {
                None
            };
            let (projection, _) = documents
                .address_projection_for_search(Some(&stable.pool), io_stats.clone())
                .await?;
            let visibility = documents
                .visibility_with_projection(
                    projection.clone(),
                    mask.clone(),
                    materialize_selected,
                    lookup_reservation,
                    pinned_reverse_lookup,
                )
                .await?;
            (visibility, Some(projection))
        } else {
            let visibility =
                match documents.immediate_visibility(mask.clone(), materialize_selected, None) {
                    Some(visibility) => visibility,
                    None => {
                        documents
                            .visibility_with_io_stats(
                                mask.clone(),
                                materialize_selected,
                                None,
                                io_stats.clone(),
                            )
                            .await?
                    }
                };
            (visibility, None)
        };
        if visibility.is_empty() {
            return Ok(None);
        }
        Some((documents, visibility, projection))
    } else {
        None
    };

    let leaf_loads = leaves.iter().map(|leaf| {
        let partition = partition.clone();
        let tokens = leaf.query.tokens().clone();
        let params = leaf.params.clone();
        let scorer = leaf.query.scorer().clone();
        let metrics = metrics.clone();
        let operator = leaf.operator;
        let has_all_query_positions = leaf.query.has_all_query_positions();
        async move {
            let postings = if tokens.is_empty()
                || ((operator == Operator::And || params.phrase_slop.is_some())
                    && !has_all_query_positions)
            {
                Vec::new()
            } else {
                // A compound leaf scores its postings directly with
                // `WandCursor`, folding them left to right in term-index
                // order like the standalone Match path does.
                partition
                    .load_posting_lists(
                        tokens.as_ref(),
                        params.as_ref(),
                        operator,
                        scorer.as_ref(),
                        metrics.as_ref(),
                    )
                    .await?
                    .postings
            };
            Result::Ok(LoadedLeaf {
                postings,
                params,
                operator,
                scorer,
            })
        }
    });

    let (leaves, documents) = if let Some((documents, visibility, projection)) = modern_prep {
        let (leaves, lengths) =
            tokio::try_join!(futures::future::try_join_all(leaf_loads), async {
                match documents.cached_lengths() {
                    Some(lengths) => Ok(lengths),
                    None => documents.lengths_with_io_stats(io_stats.clone()).await,
                }
            })?;
        let projection = projection.or_else(|| documents.resident_address_projection());
        (
            leaves,
            LoadedDocuments::Modern {
                documents,
                lengths,
                visibility,
                projection,
            },
        )
    } else {
        let leaves = futures::future::try_join_all(leaf_loads).await?;
        let docs = partition
            .docs
            .legacy()
            .cloned()
            .ok_or_else(|| Error::internal("expected legacy partition documents"))?;
        (leaves, LoadedDocuments::Legacy(docs))
    };

    let stable_row_id = if let Some(stable) = stable_order {
        if leaves.iter().all(|leaf| leaf.postings.is_empty()) {
            return Ok(None);
        }
        let fragments = if stable.resolver.needs_fragment_scope() {
            match &documents {
                LoadedDocuments::Modern {
                    projection: Some(projection),
                    visibility,
                    ..
                } => projection.candidate_fragment_scope(visibility).await?,
                LoadedDocuments::Legacy(docs) => {
                    let mut fragments = roaring::RoaringBitmap::new();
                    AddressKeyedDocuments::from_docset(docs.clone())
                        .extend_candidate_fragments(mask.as_ref(), &mut fragments);
                    fragments
                }
                LoadedDocuments::Modern {
                    projection: None, ..
                } => {
                    return Err(Error::internal(
                        "compound FTS lacks an address projection for stable row ordering",
                    ));
                }
            }
        } else {
            roaring::RoaringBitmap::new()
        };
        Some(stable.resolver.prepare(fragments).await?)
    } else {
        None
    };
    Ok(Some(LoadedPartition {
        segment_ordinal,
        partition_ordinal,
        partition,
        documents,
        leaves,
        stable_row_id,
    }))
}

struct DeferredCompoundRows {
    documents: Arc<PartitionDocuments>,
    rows: Vec<ScoredRow<DocId>>,
}

struct OverflowedCompoundPartition {
    segment_ordinal: usize,
    partition_ordinal: usize,
    partition: Arc<InvertedPartition>,
    documents: Arc<PartitionDocuments>,
}

fn collect_partition_with_documents<D, K>(
    bulk_plan: Option<(reqopt_bulk::Eligible, usize)>,
    documents: &D,
    leaves: Vec<LoadedLeaf>,
    plan: &CompoundScorerPlan,
    metrics: &dyn MetricsCollector,
    collector: &mut TopKCollector<K>,
    map_document: impl FnMut(u64) -> Result<Option<K>>,
) -> Result<CollectionStatus>
where
    D: WandDocuments + Sync,
    K: Copy + Ord,
{
    if let Some(plan) = bulk_plan {
        return reqopt_bulk::collect(documents, leaves, plan, metrics, collector, map_document);
    }
    let mut leaf_scorers = leaves
        .into_iter()
        .map(|leaf| {
            let scorer: BoxScorer<'_> = if leaf.postings.is_empty() {
                Box::new(EmptyScorer)
            } else {
                build_leaf_scorer(
                    leaf.operator,
                    leaf.postings,
                    documents,
                    leaf.scorer,
                    leaf.params.as_ref(),
                    metrics,
                )
            };
            Some(scorer)
        })
        .collect::<Vec<_>>();
    let mut scorer = plan.build(&mut leaf_scorers)?;
    if leaf_scorers.iter().any(Option::is_some) {
        return Err(Error::internal(
            "compound FTS scorer did not consume every prepared leaf",
        ));
    }
    collector.collect_filter_map(scorer.as_mut(), map_document)
}

enum SinglePartitionOutcome {
    Direct(Vec<ScoredRow<u64>>),
    Stable(Vec<ScoredRow<(u64, u64)>>),
    Deferred(DeferredCompoundRows),
    Overflow(OverflowedCompoundPartition),
}

fn collect_single_partition(
    partition: LoadedPartition,
    plan: &CompoundScorerPlan,
    mask: &RowAddrMask,
    metrics: &dyn MetricsCollector,
    limit: usize,
    competitive_score: Arc<CompetitiveScore>,
    bulk: Option<reqopt_bulk::Eligible>,
) -> Result<SinglePartitionOutcome> {
    let LoadedPartition {
        segment_ordinal,
        partition_ordinal,
        partition: source,
        documents,
        leaves,
        stable_row_id: _,
    } = partition;
    match documents {
        LoadedDocuments::Legacy(docs) => {
            let mut local_collector =
                TopKCollector::with_competitive_score(limit, competitive_score);
            let documents = LegacyWandDocuments::new(docs.as_ref(), mask);
            let status = collect_partition_with_documents(
                None,
                &documents,
                leaves,
                plan,
                metrics,
                &mut local_collector,
                |key| Ok(Some(key)),
            )?;
            debug_assert_eq!(status, CollectionStatus::Complete);
            Ok(SinglePartitionOutcome::Direct(
                local_collector.into_candidates(),
            ))
        }
        LoadedDocuments::Modern {
            documents: partition_documents,
            lengths,
            visibility,
            projection,
        } => {
            let documents = ModernWandDocuments::filtered(lengths.as_ref(), &visibility);
            let bulk_plan = bulk
                .filter(|_| visibility.is_all())
                .and_then(|plan| plan.partition(&leaves));
            if let Some(projection) = projection {
                let mut local_collector =
                    TopKCollector::with_competitive_score(limit, competitive_score);
                let status = collect_partition_with_documents(
                    bulk_plan,
                    &documents,
                    leaves,
                    plan,
                    metrics,
                    &mut local_collector,
                    |doc_id| {
                        let doc_id = DocId::new(u32::try_from(doc_id).map_err(|_| {
                            Error::index(format!(
                                "FTS DocId {doc_id} exceeds the modern u32 domain"
                            ))
                        })?);
                        let row_id = projection.address(doc_id).ok_or_else(|| {
                            Error::internal(format!(
                                "compound FTS scorer returned non-visible DocId {} in segment {segment_ordinal}, partition {partition_ordinal}",
                                doc_id.get()
                            ))
                        })?;
                        Ok(Some(row_id))
                    },
                )?;
                debug_assert_eq!(status, CollectionStatus::Complete);
                Ok(SinglePartitionOutcome::Direct(
                    local_collector.into_candidates(),
                ))
            } else {
                let max_buffered = limit.saturating_add(SCORE_FLOOR_RESOLUTION_BATCH_SIZE);
                let mut local_collector =
                    TopKCollector::retaining_score_floor(limit, competitive_score, max_buffered);
                let status = collect_partition_with_documents(
                    bulk_plan,
                    &documents,
                    leaves,
                    plan,
                    metrics,
                    &mut local_collector,
                    |doc_id| {
                        let doc_id = u32::try_from(doc_id).map_err(|_| {
                            Error::index(format!(
                                "FTS DocId {doc_id} exceeds the modern u32 domain"
                            ))
                        })?;
                        Ok(Some(DocId::new(doc_id)))
                    },
                )?;
                match status {
                    CollectionStatus::Complete => {
                        Ok(SinglePartitionOutcome::Deferred(DeferredCompoundRows {
                            documents: partition_documents,
                            rows: local_collector.into_candidates(),
                        }))
                    }
                    CollectionStatus::ScoreFloorOverflow => Ok(SinglePartitionOutcome::Overflow(
                        OverflowedCompoundPartition {
                            segment_ordinal,
                            partition_ordinal,
                            partition: source,
                            documents: partition_documents,
                        },
                    )),
                }
            }
        }
    }
}

fn collect_stable_partition(
    partition: LoadedPartition,
    plan: &CompoundScorerPlan,
    mask: &RowAddrMask,
    metrics: &dyn MetricsCollector,
    limit: usize,
    competitive_score: Arc<CompetitiveScore>,
) -> Result<SinglePartitionOutcome> {
    let stable_row_id = partition
        .stable_row_id
        .ok_or_else(|| Error::internal("compound FTS is missing its scoped stable row lookup"))?;
    let mut collector = TopKCollector::with_competitive_score(limit, competitive_score);
    let rank = |stored| Ok(stable_row_id(stored)?.map(|id| (id, stored)));
    let status = match partition.documents {
        LoadedDocuments::Legacy(docs) => collect_partition_with_documents(
            None,
            &LegacyWandDocuments::new(docs.as_ref(), mask),
            partition.leaves,
            plan,
            metrics,
            &mut collector,
            rank,
        )?,
        LoadedDocuments::Modern {
            lengths,
            visibility,
            projection,
            ..
        } => {
            let projection = projection.ok_or_else(|| {
                Error::internal("compound FTS stable row ordering requires an address projection")
            })?;
            collect_partition_with_documents(
                None,
                &ModernWandDocuments::filtered(lengths.as_ref(), &visibility),
                partition.leaves,
                plan,
                metrics,
                &mut collector,
                |key| {
                    let doc_id = u32::try_from(key).map(DocId::new).map_err(|_| {
                        Error::index(format!("FTS DocId {key} exceeds the modern u32 domain"))
                    })?;
                    let stored = projection.address(doc_id).ok_or_else(|| {
                        Error::internal(format!("compound FTS DocId {key} has no stored address"))
                    })?;
                    rank(stored)
                },
            )?
        }
    };
    debug_assert_eq!(status, CollectionStatus::Complete);
    Ok(SinglePartitionOutcome::Stable(collector.into_candidates()))
}

async fn resolve_deferred_compound_rows(
    deferred: DeferredCompoundRows,
    io_stats: Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>>,
) -> Result<Vec<ScoredRow<u64>>> {
    let mut resolved = Vec::with_capacity(deferred.rows.len());
    for rows in deferred.rows.chunks(SCORE_FLOOR_RESOLUTION_BATCH_SIZE) {
        let doc_ids = rows.iter().map(|row| row.row_id).collect::<Vec<_>>();
        let addresses = deferred
            .documents
            .resolve_addresses_with_io_stats(&doc_ids, io_stats.clone())
            .await?;
        if addresses.len() != rows.len() {
            return Err(Error::internal(format!(
                "compound FTS resolved {} addresses for {} DocIds",
                addresses.len(),
                rows.len()
            )));
        }
        for (row, row_id) in rows.iter().zip(addresses) {
            resolved.push(ScoredRow {
                row_id,
                score: row.score,
            });
        }
    }
    Ok(resolved)
}

async fn reload_compound_partition_with_projection(
    overflow: OverflowedCompoundPartition,
    leaves: &[PreparedLeaf],
    mask: Arc<RowAddrMask>,
    metrics: Arc<dyn MetricsCollector>,
) -> Result<LoadedPartition> {
    let io_stats = metrics.io_stats().map(|s| s.recorder());
    let projection = overflow
        .documents
        .address_projection_with_io_stats(io_stats)
        .await?;
    let mut loaded = load_compound_partition(
        overflow.segment_ordinal,
        overflow.partition_ordinal,
        overflow.partition,
        leaves,
        mask,
        metrics,
        None,
    )
    .await?
    .ok_or_else(|| {
        Error::internal(format!(
            "compound FTS retry lost visible documents in segment {}, partition {}",
            overflow.segment_ordinal, overflow.partition_ordinal
        ))
    })?;
    match &mut loaded.documents {
        LoadedDocuments::Modern {
            projection: loaded_projection,
            ..
        } => *loaded_projection = Some(projection),
        LoadedDocuments::Legacy(_) => {
            return Err(Error::internal(format!(
                "compound FTS retry changed segment {}, partition {} from modern to legacy documents",
                overflow.segment_ordinal, overflow.partition_ordinal
            )));
        }
    }
    Ok(loaded)
}

/// Search one-column compound FTS directly over posting-backed scorers.
///
/// The caller must provide all committed index segments for the column and a
/// ready prefilter. One collector owns the global top-k heap and propagates its
/// score floor through every partition-local scorer tree. Modern partitions
/// resolve candidates in bounded batches; an oversized kth-score tie is retried
/// against a resident row-address projection so final row-id ordering stays exact.
pub async fn compound_search(
    indices: &[Arc<InvertedIndex>],
    query: &FtsQuery,
    params: &FtsSearchParams,
    prefilter: Arc<dyn PreFilter>,
    metrics: Arc<dyn MetricsCollector>,
) -> Result<(Vec<u64>, Vec<f32>)> {
    compound_search_impl(
        indices, query, params, prefilter, metrics, None, None, None, None,
    )
    .await
}

/// Search one-column compound FTS with caller-supplied corpus-wide BM25 statistics.
///
/// The scorer must contain an entry for every token used by every query leaf,
/// including terms produced by fuzzy expansion. An incomplete scorer is rejected
/// instead of treating missing token statistics as zero.
pub async fn compound_search_with_base_scorer(
    indices: &[Arc<InvertedIndex>],
    query: &FtsQuery,
    params: &FtsSearchParams,
    prefilter: Arc<dyn PreFilter>,
    metrics: Arc<dyn MetricsCollector>,
    base_scorer: Arc<MemBM25Scorer>,
) -> Result<(Vec<u64>, Vec<f32>)> {
    compound_search_impl(
        indices,
        query,
        params,
        prefilter,
        metrics,
        Some(base_scorer),
        None,
        None,
        None,
    )
    .await
}

/// Search one-column compound FTS with corpus-wide BM25 statistics and an
/// inclusive initial score floor.
///
/// The floor may only remove scores strictly below it. Equal-score rows must
/// still be visited because final ordering uses row id as its secondary key.
pub async fn compound_search_with_base_scorer_and_score_floor(
    indices: &[Arc<InvertedIndex>],
    query: &FtsQuery,
    params: &FtsSearchParams,
    prefilter: Arc<dyn PreFilter>,
    metrics: Arc<dyn MetricsCollector>,
    base_scorer: Arc<MemBM25Scorer>,
    score_floor: f32,
) -> Result<(Vec<u64>, Vec<f32>)> {
    compound_search_impl(
        indices,
        query,
        params,
        prefilter,
        metrics,
        Some(base_scorer),
        Some(score_floor),
        None,
        None,
    )
    .await
}

/// Replay one root Match query with the exact vocabulary/scorer pair used by
/// an earlier bounded WAND probe.
#[doc(hidden)]
pub async fn compound_search_prepared_match(
    indices: &[Arc<InvertedIndex>],
    query: &FtsQuery,
    params: &FtsSearchParams,
    prefilter: Arc<dyn PreFilter>,
    metrics: Arc<dyn MetricsCollector>,
    prepared_match: Arc<PreparedBm25Query>,
) -> Result<(Vec<u64>, Vec<f32>)> {
    if !matches!(query, FtsQuery::Match(_)) {
        return Err(Error::invalid_input(
            "prepared Match replay requires a root Match query",
        ));
    }
    compound_search_prepared_leaves(
        indices,
        query,
        params,
        prefilter,
        metrics,
        std::slice::from_ref(&prepared_match),
    )
    .await
}

/// Replay one root Match query with a prepared vocabulary/scorer pair and an
/// inclusive initial score floor.
#[doc(hidden)]
pub async fn compound_search_prepared_match_with_score_floor(
    indices: &[Arc<InvertedIndex>],
    query: &FtsQuery,
    params: &FtsSearchParams,
    prefilter: Arc<dyn PreFilter>,
    metrics: Arc<dyn MetricsCollector>,
    prepared_match: Arc<PreparedBm25Query>,
    score_floor: f32,
) -> Result<(Vec<u64>, Vec<f32>)> {
    if !matches!(query, FtsQuery::Match(_)) {
        return Err(Error::invalid_input(
            "prepared Match replay requires a root Match query",
        ));
    }
    compound_search_prepared_leaves_with_score_floor(
        indices,
        query,
        params,
        prefilter,
        metrics,
        std::slice::from_ref(&prepared_match),
        score_floor,
    )
    .await
}

/// Execute a compound FTS query using one canonical prepared vocabulary/scorer
/// pair per leaf in DFS traversal order (supporting multi-leaf fuzzy compounds
/// over segment subsets).
pub async fn compound_search_prepared_leaves(
    indices: &[Arc<InvertedIndex>],
    query: &FtsQuery,
    params: &FtsSearchParams,
    prefilter: Arc<dyn PreFilter>,
    metrics: Arc<dyn MetricsCollector>,
    prepared_leaves: &[Arc<PreparedBm25Query>],
) -> Result<(Vec<u64>, Vec<f32>)> {
    compound_search_impl(
        indices,
        query,
        params,
        prefilter,
        metrics,
        None,
        None,
        Some(prepared_leaves),
        None,
    )
    .await
}

/// Like [`compound_search_prepared_leaves`] with an inclusive initial score floor.
#[doc(hidden)]
pub async fn compound_search_prepared_leaves_with_score_floor(
    indices: &[Arc<InvertedIndex>],
    query: &FtsQuery,
    params: &FtsSearchParams,
    prefilter: Arc<dyn PreFilter>,
    metrics: Arc<dyn MetricsCollector>,
    prepared_leaves: &[Arc<PreparedBm25Query>],
    score_floor: f32,
) -> Result<(Vec<u64>, Vec<f32>)> {
    compound_search_impl(
        indices,
        query,
        params,
        prefilter,
        metrics,
        None,
        Some(score_floor),
        Some(prepared_leaves),
        None,
    )
    .await
}

/// Select a bounded compound result using stable row IDs only as ranking keys.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub async fn compound_search_with_stable_row_ids(
    indices: &[Arc<InvertedIndex>],
    query: &FtsQuery,
    params: &FtsSearchParams,
    prefilter: Arc<dyn PreFilter>,
    metrics: Arc<dyn MetricsCollector>,
    base_scorer: Option<Arc<MemBM25Scorer>>,
    prepared_leaves: Option<&[Arc<PreparedBm25Query>]>,
    stable_row_id: FtsStableRowIdResolver,
    memory_pool: Arc<dyn MemoryPool>,
) -> Result<(Vec<u64>, Vec<f32>)> {
    compound_search_impl(
        indices,
        query,
        params,
        prefilter,
        metrics,
        base_scorer,
        None,
        prepared_leaves,
        Some(StableCompoundSearch {
            resolver: stable_row_id,
            pool: memory_pool,
        }),
    )
    .await
}

// These arguments keep the public entry points explicit while centralizing the
// shared search loop; bundling them would only move the same independent inputs
// into an internal forwarding struct.
#[allow(clippy::too_many_arguments)]
async fn compound_search_impl(
    indices: &[Arc<InvertedIndex>],
    query: &FtsQuery,
    params: &FtsSearchParams,
    prefilter: Arc<dyn PreFilter>,
    metrics: Arc<dyn MetricsCollector>,
    base_scorer: Option<Arc<MemBM25Scorer>>,
    initial_score_floor: Option<f32>,
    prepared_leaves: Option<&[Arc<PreparedBm25Query>]>,
    stable_order: Option<StableCompoundSearch>,
) -> Result<(Vec<u64>, Vec<f32>)> {
    super::reject_admitted_compound_inputs(indices, prepared_leaves)?;
    let limit = params.limit.unwrap_or(usize::MAX);
    if limit == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    match folded_match::try_fold_compound_query(
        indices,
        query,
        params,
        metrics.as_ref(),
        base_scorer.clone(),
        prepared_leaves,
    )
    .await?
    {
        folded_match::FoldedMatchOutcome::Empty => {
            if let Some(score_floor) = initial_score_floor {
                checked_score(score_floor, "initial compound score floor")?;
            }
            prefilter.wait_for_ready().await?;
            #[cfg(test)]
            folded_match::mark_folded_wand_dispatch();
            return Ok((Vec::new(), Vec::new()));
        }
        folded_match::FoldedMatchOutcome::Folded(folded) => {
            prefilter.wait_for_ready().await?;
            #[cfg(test)]
            folded_match::mark_folded_wand_dispatch();
            return folded_match::execute_folded_match_search(
                indices,
                folded,
                prefilter,
                metrics,
                initial_score_floor,
                stable_order,
            )
            .await;
        }
        folded_match::FoldedMatchOutcome::NotFoldable => {}
    }
    compound_search_with_scorer_plan(
        indices,
        query,
        params,
        prefilter,
        metrics,
        base_scorer,
        initial_score_floor,
        prepared_leaves,
        stable_order,
    )
    .await
}

fn score_compound_partition_chunk(
    partitions: Vec<LoadedPartition>,
    plan: &CompoundScorerPlan,
    mask: &RowAddrMask,
    metrics: &dyn MetricsCollector,
    limit: usize,
    shared_score: Arc<CompetitiveScore>,
    bulk: Option<reqopt_bulk::Eligible>,
) -> Result<Vec<SinglePartitionOutcome>> {
    partitions
        .into_iter()
        .map(|partition| {
            if partition.stable_row_id.is_some() {
                collect_stable_partition(
                    partition,
                    plan,
                    mask,
                    metrics,
                    limit,
                    Arc::clone(&shared_score),
                )
            } else {
                collect_single_partition(
                    partition,
                    plan,
                    mask,
                    metrics,
                    limit,
                    Arc::clone(&shared_score),
                    bulk,
                )
            }
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn compound_search_with_scorer_plan(
    indices: &[Arc<InvertedIndex>],
    query: &FtsQuery,
    params: &FtsSearchParams,
    prefilter: Arc<dyn PreFilter>,
    metrics: Arc<dyn MetricsCollector>,
    base_scorer: Option<Arc<MemBM25Scorer>>,
    initial_score_floor: Option<f32>,
    prepared_leaves: Option<&[Arc<PreparedBm25Query>]>,
    stable_order: Option<StableCompoundSearch>,
) -> Result<(Vec<u64>, Vec<f32>)> {
    super::reject_admitted_compound_inputs(indices, prepared_leaves)?;
    let limit = params.limit.unwrap_or(usize::MAX);
    if limit == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let (plan, leaves) = prepare_compound_query(
        indices,
        query,
        params,
        metrics.as_ref(),
        base_scorer,
        prepared_leaves,
    )
    .await?;
    let plan = Arc::new(plan);
    let bulk = if params.limit.is_some() && initial_score_floor.is_none() && stable_order.is_none()
    {
        reqopt_bulk::query_eligibility(query, &leaves)
    } else {
        None
    };
    prefilter.wait_for_ready().await?;
    let mask = prefilter.mask();
    let competitive_score = Arc::new(CompetitiveScore::default());
    if let Some(score_floor) = initial_score_floor {
        competitive_score.raise(checked_score(score_floor, "initial compound score floor")?);
    }
    let mut stable_collector = stable_order
        .as_ref()
        .map(|_| TopKCollector::with_competitive_score(limit, competitive_score.clone()));
    let stored_limit = if stable_collector.is_some() { 0 } else { limit };
    let mut collector = TopKCollector::with_competitive_score(stored_limit, competitive_score);

    for (segment_ordinal, index) in indices.iter().enumerate() {
        let mask = index.restrict_mask(mask.clone());
        let loads =
            index
                .partitions
                .iter()
                .cloned()
                .enumerate()
                .map(|(partition_ordinal, partition)| {
                    load_compound_partition(
                        segment_ordinal,
                        partition_ordinal,
                        partition,
                        &leaves,
                        mask.clone(),
                        metrics.clone(),
                        stable_order.as_ref(),
                    )
                });
        let mut partitions = stream::iter(loads)
            .buffer_unordered(get_num_compute_intensive_cpus().clamp(1, 32))
            .try_collect::<Vec<_>>()
            .await?
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
        while !partitions.is_empty() {
            let shared_score = collector.competitive_score.clone();
            // Scope concurrency tracking strictly to the CPU scoring dispatch
            // (excluding partition I/O and deferred-row resolution) so waiting
            // I/O queries do not inflate active CPU pressure.
            let outcomes: Vec<SinglePartitionOutcome> = {
                let search_guard = super::index::scheduling::MODERN_SEARCHES.enter();
                let workers = get_num_compute_intensive_cpus().max(1);
                let (chunk_size, max_in_flight) =
                    search_guard.compound_scheduling(partitions.len(), workers);
                if chunk_size >= partitions.len() {
                    let cpu_plan = Arc::clone(&plan);
                    let cpu_mask = mask.clone();
                    let cpu_metrics = metrics.clone();
                    spawn_cpu(move || {
                        score_compound_partition_chunk(
                            partitions,
                            &cpu_plan,
                            cpu_mask.as_ref(),
                            cpu_metrics.as_ref(),
                            limit,
                            shared_score,
                            bulk,
                        )
                    })
                    .await?
                } else {
                    let mut iter = partitions.into_iter();
                    let chunks = std::iter::from_fn(move || {
                        (iter.len() > 0).then(|| iter.by_ref().take(chunk_size).collect::<Vec<_>>())
                    });
                    // Dispatch chunks lazily via `buffer_unordered(max_in_flight)` so
                    // `with_compute_concurrency`, >16-partition indexes, and small
                    // `LANCE_FTS_SEARCH_CHUNK` values never oversubscribe `lance-cpu`.
                    stream::iter(chunks)
                        .map(|chunk| {
                            let cpu_plan = Arc::clone(&plan);
                            let cpu_mask = mask.clone();
                            let cpu_metrics = metrics.clone();
                            let chunk_score = Arc::clone(&shared_score);
                            async move {
                                spawn_cpu(move || {
                                    score_compound_partition_chunk(
                                        chunk,
                                        &cpu_plan,
                                        cpu_mask.as_ref(),
                                        cpu_metrics.as_ref(),
                                        limit,
                                        chunk_score,
                                        bulk,
                                    )
                                })
                                .await
                            }
                        })
                        .buffer_unordered(max_in_flight)
                        .try_collect::<Vec<_>>()
                        .await?
                        .into_iter()
                        .flatten()
                        .collect()
                }
            };

            let mut deferred_list = Vec::new();
            let mut overflow_list = Vec::new();
            for outcome in outcomes {
                match outcome {
                    SinglePartitionOutcome::Direct(rows) => {
                        for row in rows {
                            let status = collector.insert(row);
                            debug_assert_eq!(status, CollectionStatus::Complete);
                        }
                    }
                    SinglePartitionOutcome::Stable(rows) => {
                        let collector = stable_collector.as_mut().ok_or_else(|| {
                            Error::internal(
                                "compound FTS stable partition has no matching collector",
                            )
                        })?;
                        for row in rows {
                            let status = collector.insert(row);
                            debug_assert_eq!(status, CollectionStatus::Complete);
                        }
                    }
                    SinglePartitionOutcome::Deferred(deferred) => {
                        if !deferred.rows.is_empty() {
                            deferred_list.push(deferred);
                        }
                    }
                    SinglePartitionOutcome::Overflow(overflow) => {
                        overflow_list.push(overflow);
                    }
                }
            }
            if !deferred_list.is_empty() {
                let io_stats = metrics.io_stats().map(|s| s.recorder());
                let resolved_batches =
                    futures::future::try_join_all(deferred_list.into_iter().map(|deferred| {
                        resolve_deferred_compound_rows(deferred, io_stats.clone())
                    }))
                    .await?;
                for rows in resolved_batches {
                    for row in rows {
                        let status = collector.insert(row);
                        debug_assert_eq!(status, CollectionStatus::Complete);
                    }
                }
            }
            if !overflow_list.is_empty() {
                partitions =
                    futures::future::try_join_all(overflow_list.into_iter().map(|overflow| {
                        reload_compound_partition_with_projection(
                            overflow,
                            &leaves,
                            mask.clone(),
                            metrics.clone(),
                        )
                    }))
                    .await?;
            } else {
                partitions = Vec::new();
            }
        }
    }

    if let Some(collector) = stable_collector {
        return Ok(collector
            .into_rows()
            .into_iter()
            .map(|row| (row.row_id.1, row.score))
            .unzip());
    }
    let rows = collector.into_rows();
    Ok(rows.into_iter().map(|row| (row.row_id, row.score)).unzip())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::atomic::AtomicUsize;

    use arrow::buffer::ScalarBuffer;
    use rand::{Rng, SeedableRng, rngs::SmallRng};

    use super::super::documents::{
        ordered_row_address_projection_for_test, resident_row_address_projection_for_test,
    };
    use super::super::encoding::compress_posting_list;
    use super::super::index::{
        CompressedPostingList, PlainPostingList, PostingList, PostingTailCodec,
    };
    use super::super::scorer::Scorer;
    use super::super::tokenizer::LEGACY_BLOCK_SIZE;
    use super::super::wand::score_sum_upper_bound;
    use super::*;
    use crate::metrics::NoOpMetricsCollector;
    use crate::scalar::inverted::query::MultiMatchQuery;

    fn rows(values: &[(u64, f32)]) -> Vec<ScoredRow> {
        values
            .iter()
            .map(|(row_id, score)| ScoredRow::new(*row_id, *score).unwrap())
            .collect()
    }

    fn materialized(values: &[(u64, f32)]) -> Box<dyn ComposableScorer> {
        Box::new(MaterializedScorer::try_new(rows(values)).unwrap())
    }

    #[test]
    fn materialized_compound_top_k_preserves_multimatch_and_tie_order() {
        let query = FtsQuery::MultiMatch(MultiMatchQuery {
            match_queries: vec![
                MatchQuery::new("alpha".to_string()).with_column(Some("text".to_string())),
                MatchQuery::new("alpha".to_string()).with_column(Some("text".to_string())),
            ],
        });
        let leaves = vec![vec![(7, 1.0), (3, 2.0)], vec![(7, 3.0), (5, 3.0)]];
        let (row_ids, scores) = materialized_compound_top_k(&query, leaves.clone(), 2).unwrap();
        assert_eq!(row_ids, vec![5, 7]);
        assert_eq!(scores, vec![3.0, 3.0]);

        let (row_ids, scores) =
            materialized_compound_top_k_with_tiebreak(&query, leaves, 1, |addr| Ok(7 - addr))
                .unwrap();
        assert_eq!(row_ids, vec![7]);
        assert_eq!(scores, vec![3.0]);
    }

    fn zero_weight_wand<'a>(
        documents: &'a DocSet,
        scorer: Arc<MemBM25Scorer>,
        params: &'a FtsSearchParams,
        metrics: &'a dyn MetricsCollector,
    ) -> BoxScorer<'a> {
        let query_weight = scorer.query_weight("common");
        assert_eq!(query_weight, 0.0);
        let posting = PostingIterator::with_query_weight(
            "common".to_owned(),
            0,
            0,
            query_weight,
            PostingList::Plain(PlainPostingList::new(
                ScalarBuffer::from(vec![0_u64]),
                ScalarBuffer::from(vec![1.0_f32]),
                Some(0.0),
                None,
            )),
            1,
        );
        Box::new(WandCursor::new(
            Operator::Or,
            vec![posting],
            documents,
            scorer,
            params,
            metrics,
        ))
    }

    fn mapping_error(result: Result<Option<RowAddressSource<'_>>>) -> Error {
        match result {
            Err(error) => error,
            Ok(_) => panic!("row-address mapping unexpectedly succeeded"),
        }
    }

    fn should_maxscore<'a>(children: Vec<BoxScorer<'a>>) -> ShouldMaxScoreScorer<'a> {
        let global_bounds = ShouldMaxScoreScorer::global_bounds(&children).unwrap();
        ShouldMaxScoreScorer::new(children, global_bounds)
    }

    #[test]
    fn score_bounds_are_conservative_under_nested_sum_and_boost() {
        let should = DisjunctionScorer::try_new(
            vec![
                materialized(&[(0, 0.1), (2, 2.0)]),
                materialized(&[(0, 0.2)]),
            ],
            DisjunctionScore::Sum,
        )
        .unwrap();
        let negative = materialized(&[(0, 0.3), (2, 5.0)]);
        let mut scorer = BoostScorer::try_new(Box::new(should), negative, 0.5).unwrap();

        assert_eq!(scorer.next().unwrap(), Some(0));
        let up_to = scorer.advance_shallow(0).unwrap();
        let bounds = scorer.score_bounds(up_to).unwrap();
        let first_score = scorer.score().unwrap();
        assert!(bounds.lower <= first_score);
        assert!(bounds.upper >= first_score);

        assert_eq!(scorer.next().unwrap(), Some(2));
        let second_score = scorer.score().unwrap();
        assert!(second_score.is_sign_negative());
        let up_to = scorer.advance_shallow(2).unwrap();
        let bounds = scorer.score_bounds(up_to).unwrap();
        assert!(bounds.lower <= second_score);
        assert!(bounds.upper >= second_score);
    }

    #[test]
    fn scaled_score_floor_is_maximal_and_preserves_equalities() {
        let cases = [
            (3.75_f32, 2.5_f32),
            (f32::from_bits(1.0_f32.to_bits() + 1), 1.000_000_2_f32),
            (2.0_f32, f32::MIN_POSITIVE),
            (1.0_f32, f32::from_bits(1)),
        ];
        for (raw_score, factor) in cases {
            let scaled_score = raw_score * factor;
            assert!(scaled_score.is_finite() && scaled_score > 0.0);
            let child_floor = exclusive_scaled_score_floor(scaled_score, factor).unwrap();
            assert!(child_floor * factor < scaled_score);
            assert!(child_floor < raw_score);
            let next_raw = f32::from_bits(child_floor.to_bits() + 1);
            assert!(next_raw * factor >= scaled_score);

            let mut scorer = ScaleScorer::try_new(materialized(&[(0, raw_score)]), factor).unwrap();
            scorer.set_min_competitive_score(scaled_score).unwrap();
            assert_eq!(scorer.next().unwrap(), Some(0));
            assert_eq!(scorer.score().unwrap(), scaled_score);
        }

        let subnormal_factor = f32::from_bits(1);
        let raw_score = 0.25_f32;
        let scaled_score = raw_score * subnormal_factor;
        assert_eq!(scaled_score, 0.0);
        assert_eq!(
            exclusive_scaled_score_floor(scaled_score, subnormal_factor),
            None
        );
        let mut scorer =
            ScaleScorer::try_new(materialized(&[(0, raw_score)]), subnormal_factor).unwrap();
        scorer.set_min_competitive_score(scaled_score).unwrap();
        assert_eq!(scorer.next().unwrap(), Some(0));
        assert_eq!(scorer.score().unwrap(), 0.0);
    }

    #[test]
    fn scale_scorer_only_translates_strictly_higher_floors() {
        let (child, work) = instrumented(materialized(&[(0, 10.0)]));
        let mut scorer = ScaleScorer::try_new(child, 2.0).unwrap();

        scorer.set_min_competitive_score(4.0).unwrap();
        scorer.set_min_competitive_score(4.0).unwrap();
        scorer.set_min_competitive_score(3.0).unwrap();
        assert_eq!(scorer.score_floor_translations, 1);
        assert_eq!(work.floors.load(AtomicOrdering::Relaxed), 1);

        scorer.set_min_competitive_score(5.0).unwrap();
        assert_eq!(scorer.score_floor_translations, 2);
        assert_eq!(work.floors.load(AtomicOrdering::Relaxed), 2);

        let error = scorer.set_min_competitive_score(f32::NAN).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("cannot be NaN"));
        assert_eq!(scorer.score_floor_translations, 2);

        let subnormal_factor = f32::from_bits(1);
        let (child, work) = instrumented(materialized(&[(0, 1.0)]));
        let mut scorer = ScaleScorer::try_new(child, subnormal_factor).unwrap();
        scorer.set_min_competitive_score(0.0).unwrap();
        scorer.set_min_competitive_score(0.0).unwrap();
        assert_eq!(scorer.score_floor_translations, 1);
        assert_eq!(work.floors.load(AtomicOrdering::Relaxed), 0);

        scorer.set_min_competitive_score(f32::from_bits(1)).unwrap();
        assert_eq!(scorer.score_floor_translations, 2);
        assert_eq!(work.floors.load(AtomicOrdering::Relaxed), 1);
    }

    #[test]
    fn materialized_scorer_precomputes_multi_block_bounds() {
        assert_eq!(std::mem::size_of::<ScoreBounds>(), 8);
        let values = [
            (0, 5.0),
            (1, 1.0),
            (2, 3.0),
            (3, -2.0),
            (4, 7.0),
            (5, 4.0),
            (6, 8.0),
            (7, 6.0),
            (8, 9.0),
            (9, 0.0),
        ];
        let mut scorer = MaterializedScorer::try_new(rows(&values))
            .unwrap()
            .with_block_size(3);

        assert_eq!(scorer.num_bound_blocks(), 4);
        assert_eq!(scorer.bound_score_visits(), values.len());
        assert_eq!(scorer.global_score_upper_bound(), Some(9.0));
        assert_eq!(scorer.advance_shallow(4).unwrap(), 5);
        assert_eq!(
            scorer.score_bounds(4).unwrap(),
            ScoreBounds {
                lower: -2.0,
                upper: 7.0,
            }
        );
        for _ in 0..100 {
            assert_eq!(scorer.score_bounds(5).unwrap().upper, 7.0);
        }
        assert_eq!(scorer.bound_score_visits(), values.len());

        scorer.set_min_competitive_score(8.0).unwrap();
        assert_eq!(scorer.next().unwrap(), Some(6));
        assert_eq!(scorer.bound_score_visits(), values.len());
    }

    #[test]
    fn collector_propagates_threshold_across_partitions_and_keeps_ties() {
        let mut collector = TopKCollector::new(2);
        let mut first = MaterializedScorer::try_new(rows(&[(8, 9.0), (4, 10.0), (3, 9.0)]))
            .unwrap()
            .with_block_size(1);
        collector.collect_mapped(&mut first, Ok).unwrap();
        assert_eq!(collector.competitive_score.get(), 9.0);

        let mut second = MaterializedScorer::try_new(rows(&[(1, 1.0), (2, 9.0)]))
            .unwrap()
            .with_block_size(1);
        collector.collect_mapped(&mut second, Ok).unwrap();
        assert_eq!(
            collector.into_rows(),
            vec![
                ScoredRow {
                    row_id: 4,
                    score: 10.0
                },
                ScoredRow {
                    row_id: 2,
                    score: 9.0
                }
            ]
        );
    }

    #[test]
    fn seeded_collector_keeps_floor_equalities_for_row_id_ordering() {
        let competitive_score = Arc::new(CompetitiveScore::default());
        competitive_score.raise(5.0);
        let mut collector = TopKCollector::with_competitive_score(2, competitive_score);

        let mut later_segment = MaterializedScorer::try_new(rows(&[(2, 4.0), (99, 5.0)])).unwrap();
        collector.collect_mapped(&mut later_segment, Ok).unwrap();
        let mut earlier_segment =
            MaterializedScorer::try_new(rows(&[(1, 5.0), (50, 6.0)])).unwrap();
        collector.collect_mapped(&mut earlier_segment, Ok).unwrap();

        assert_eq!(collector.into_rows(), rows(&[(50, 6.0), (1, 5.0)]));
    }

    #[test]
    fn collector_bounds_equal_score_candidates() {
        let limit = 1;
        let num_candidates = DEFAULT_BLOCK_SIZE * 4;
        let values = (0..num_candidates)
            .map(|row_id| (row_id as u64, 1.0))
            .collect::<Vec<_>>();
        let mut scorer = MaterializedScorer::try_new(rows(&values)).unwrap();
        let max_buffered = limit + SCORE_FLOOR_RESOLUTION_BATCH_SIZE;
        let mut collector = TopKCollector::retaining_score_floor(
            limit,
            Arc::new(CompetitiveScore::default()),
            max_buffered,
        );

        let status = collector.collect_mapped(&mut scorer, Ok).unwrap();

        assert_eq!(status, CollectionStatus::ScoreFloorOverflow);
        assert_eq!(collector.heap.len(), max_buffered);
    }

    #[test]
    fn collector_reclaims_obsolete_score_floor_before_overflowing() {
        let limit = 2;
        let max_buffered = 4;
        let values = [
            (0, 1.0),
            (1, 1.0),
            (2, 1.0),
            (3, 2.0),
            (4, 2.0),
            (5, 2.0),
            (6, 2.0),
            (7, 2.0),
        ];
        let mut scorer = MaterializedScorer::try_new(rows(&values)).unwrap();
        let competitive_score = Arc::new(CompetitiveScore::default());
        let mut collector =
            TopKCollector::retaining_score_floor(limit, competitive_score.clone(), max_buffered);

        let status = collector.collect_mapped(&mut scorer, Ok).unwrap();

        assert_eq!(status, CollectionStatus::ScoreFloorOverflow);
        assert_eq!(collector.heap.len(), max_buffered);
        assert!(collector.heap.iter().all(|row| row.0.score == 2.0));
        assert_eq!(competitive_score.get(), 2.0);
    }

    struct TwoPhaseScorer {
        inner: MaterializedScorer,
        accepted: Vec<u64>,
        match_cost: Option<f32>,
        has_doc_upper: bool,
        approximations: Arc<AtomicUsize>,
        confirmations: Arc<AtomicUsize>,
    }

    impl ComposableScorer for TwoPhaseScorer {
        fn doc(&self) -> Option<u64> {
            self.inner.doc()
        }

        fn next(&mut self) -> Result<Option<u64>> {
            let doc = self.inner.next()?;
            if doc.is_some() {
                self.approximations.fetch_add(1, AtomicOrdering::Relaxed);
            }
            Ok(doc)
        }

        fn advance(&mut self, target: u64) -> Result<Option<u64>> {
            let doc = self.inner.advance(target)?;
            if doc.is_some() {
                self.approximations.fetch_add(1, AtomicOrdering::Relaxed);
            }
            Ok(doc)
        }

        fn cost(&self) -> usize {
            self.inner.cost()
        }

        fn score(&mut self) -> Result<f32> {
            self.inner.score()
        }

        fn advance_shallow(&mut self, target: u64) -> Result<u64> {
            self.inner.advance_shallow(target)
        }

        fn score_bounds(&mut self, up_to: u64) -> Result<ScoreBounds> {
            self.inner.score_bounds(up_to)
        }

        fn global_score_upper_bound(&self) -> Option<f32> {
            self.inner.global_score_upper_bound()
        }

        fn set_min_competitive_score(&mut self, min_score: f32) -> Result<()> {
            self.inner.set_min_competitive_score(min_score)
        }

        fn current_score_upper_bound(&mut self) -> Result<Option<f32>> {
            if self.has_doc_upper {
                self.inner.score().map(Some)
            } else {
                Ok(None)
            }
        }

        fn supports_doc_local_confirmation_pruning(&self) -> bool {
            true
        }

        fn matches(&mut self) -> Result<bool> {
            self.confirmations.fetch_add(1, AtomicOrdering::Relaxed);
            Ok(self
                .doc()
                .is_some_and(|doc| self.accepted.binary_search(&doc).is_ok()))
        }

        fn match_cost(&self) -> Option<f32> {
            self.match_cost
        }

        fn scores_non_negative(&self) -> bool {
            true
        }
    }

    fn two_phase(
        values: &[(u64, f32)],
        accepted: Vec<u64>,
        match_cost: Option<f32>,
    ) -> (
        Box<dyn ComposableScorer>,
        Arc<AtomicUsize>,
        Arc<AtomicUsize>,
    ) {
        let approximations = Arc::new(AtomicUsize::new(0));
        let confirmations = Arc::new(AtomicUsize::new(0));
        let scorer = TwoPhaseScorer {
            inner: MaterializedScorer::try_new(rows(values)).unwrap(),
            accepted,
            match_cost,
            has_doc_upper: true,
            approximations: approximations.clone(),
            confirmations: confirmations.clone(),
        };
        (Box::new(scorer), approximations, confirmations)
    }

    fn two_phase_without_doc_upper(
        values: &[(u64, f32)],
        accepted: Vec<u64>,
    ) -> (
        Box<dyn ComposableScorer>,
        Arc<AtomicUsize>,
        Arc<AtomicUsize>,
    ) {
        let approximations = Arc::new(AtomicUsize::new(0));
        let confirmations = Arc::new(AtomicUsize::new(0));
        let scorer = TwoPhaseScorer {
            inner: MaterializedScorer::try_new(rows(values)).unwrap(),
            accepted,
            match_cost: Some(1.0),
            has_doc_upper: false,
            approximations: approximations.clone(),
            confirmations: confirmations.clone(),
        };
        (Box::new(scorer), approximations, confirmations)
    }

    #[derive(Default)]
    struct ScorerWork {
        advances: AtomicUsize,
        confirmations: AtomicUsize,
        shallow_advances: AtomicUsize,
        bounds: AtomicUsize,
        floors: AtomicUsize,
    }

    struct InstrumentedScorer<'a> {
        inner: BoxScorer<'a>,
        work: Arc<ScorerWork>,
    }

    impl ComposableScorer for InstrumentedScorer<'_> {
        fn doc(&self) -> Option<u64> {
            self.inner.doc()
        }

        fn document_key(&self) -> Option<u64> {
            self.inner.document_key()
        }

        fn next(&mut self) -> Result<Option<u64>> {
            let doc = self.inner.next()?;
            if doc.is_some() {
                self.work.advances.fetch_add(1, AtomicOrdering::Relaxed);
            }
            Ok(doc)
        }

        fn advance(&mut self, target: u64) -> Result<Option<u64>> {
            let doc = self.inner.advance(target)?;
            if doc.is_some() {
                self.work.advances.fetch_add(1, AtomicOrdering::Relaxed);
            }
            Ok(doc)
        }

        fn cost(&self) -> usize {
            self.inner.cost()
        }

        fn score(&mut self) -> Result<f32> {
            self.inner.score()
        }

        fn advance_shallow(&mut self, target: u64) -> Result<u64> {
            self.work
                .shallow_advances
                .fetch_add(1, AtomicOrdering::Relaxed);
            self.inner.advance_shallow(target)
        }

        fn score_bounds(&mut self, up_to: u64) -> Result<ScoreBounds> {
            self.work.bounds.fetch_add(1, AtomicOrdering::Relaxed);
            self.inner.score_bounds(up_to)
        }

        fn global_score_upper_bound(&self) -> Option<f32> {
            self.inner.global_score_upper_bound()
        }

        fn set_min_competitive_score(&mut self, min_score: f32) -> Result<()> {
            self.work.floors.fetch_add(1, AtomicOrdering::Relaxed);
            self.inner.set_min_competitive_score(min_score)
        }

        fn current_score_upper_bound(&mut self) -> Result<Option<f32>> {
            self.inner.current_score_upper_bound()
        }

        fn supports_doc_local_confirmation_pruning(&self) -> bool {
            self.inner.supports_doc_local_confirmation_pruning()
        }

        fn matches(&mut self) -> Result<bool> {
            self.work
                .confirmations
                .fetch_add(1, AtomicOrdering::Relaxed);
            self.inner.matches()
        }

        fn match_cost(&self) -> Option<f32> {
            self.inner.match_cost()
        }

        fn scores_non_negative(&self) -> bool {
            self.inner.scores_non_negative()
        }
    }

    fn instrumented<'a>(inner: BoxScorer<'a>) -> (BoxScorer<'a>, Arc<ScorerWork>) {
        let work = Arc::new(ScorerWork::default());
        (
            Box::new(InstrumentedScorer {
                inner,
                work: work.clone(),
            }),
            work,
        )
    }

    fn row_address_source(values: &[(u64, f32)]) -> RowAddressSource<'static> {
        let min_possible_row_address = values
            .iter()
            .map(|(row_address, _)| *row_address)
            .min()
            .unwrap();
        RowAddressSource::new(min_possible_row_address, materialized(values))
    }

    #[test]
    fn row_address_scorer_maps_gaps_advance_and_shallow_bounds() {
        let projection = ordered_row_address_projection_for_test(vec![10, 20, 50, 100, 200]);
        let source = Box::new(
            MaterializedScorer::try_new(rows(&[(0, 1.0), (2, 5.0), (4, 9.0)]))
                .unwrap()
                .with_block_size(2),
        );
        let mut scorer = RowAddressScorer::new(source, projection);

        assert_eq!(scorer.next().unwrap(), Some(10));
        assert_eq!(scorer.document_key(), Some(10));
        let up_to = scorer.advance_shallow(10).unwrap();
        assert_eq!(up_to, 199);
        assert_eq!(
            scorer.score_bounds(150).unwrap(),
            ScoreBounds {
                lower: 1.0,
                upper: 5.0,
            }
        );
        assert_eq!(scorer.global_score_upper_bound(), Some(9.0));

        assert_eq!(scorer.advance(21).unwrap(), Some(50));
        assert_eq!(scorer.score().unwrap(), 5.0);
        assert_eq!(scorer.advance(51).unwrap(), Some(200));
        assert_eq!(scorer.score().unwrap(), 9.0);
        assert_eq!(scorer.next().unwrap(), None);
    }

    #[test]
    fn prepared_row_address_projection_is_reusable_across_leaf_scorers() {
        let ordered_projection = resident_row_address_projection_for_test(vec![10, 20, 50]);
        let ordered = prepare_row_address_projection(&ordered_projection);
        assert_eq!(
            ordered_projection.cached_row_address_order(),
            CachedRowAddressOrder::Unknown
        );
        assert_eq!(ordered_projection.ordered_validation_visited_docs(), 0);

        let first = map_scorer_to_row_addresses_with_threshold(
            materialized(&[(0, 1.0), (2, 3.0)]),
            &ordered,
            0,
            10,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            ordered_projection.cached_row_address_order(),
            CachedRowAddressOrder::Ordered
        );
        assert_eq!(ordered_projection.ordered_validation_visited_docs(), 3);
        let second = map_scorer_to_row_addresses(materialized(&[(1, 2.0)]), &ordered, 0)
            .unwrap()
            .unwrap();
        assert_eq!(ordered_projection.ordered_validation_visited_docs(), 3);
        let first = TopKCollector::new(10)
            .collect(first.into_scorer().as_mut())
            .unwrap();
        let second = TopKCollector::new(10)
            .collect(second.into_scorer().as_mut())
            .unwrap();
        assert_eq!(first, rows(&[(50, 3.0), (10, 1.0)]));
        assert_eq!(second, rows(&[(20, 2.0)]));

        let delayed = map_scorer_to_row_addresses(materialized(&[(2, 3.0)]), &ordered, 2)
            .unwrap()
            .unwrap();
        assert_eq!(delayed.min_possible_row_address, 50);

        let unordered_projection = resident_row_address_projection_for_test(vec![30, 10, 20]);
        let unordered = prepare_row_address_projection(&unordered_projection);
        let first = map_scorer_to_row_addresses_with_threshold(
            materialized(&[(0, 1.0), (1, 2.0)]),
            &unordered,
            0,
            10,
        )
        .unwrap()
        .unwrap();
        assert!(matches!(
            unordered_projection.cached_row_address_order(),
            CachedRowAddressOrder::OutOfOrder
        ));
        assert_eq!(unordered_projection.ordered_validation_visited_docs(), 2);
        let second = map_scorer_to_row_addresses(materialized(&[(2, 4.0)]), &unordered, 0)
            .unwrap()
            .unwrap();
        assert_eq!(unordered_projection.ordered_validation_visited_docs(), 2);
        let first = TopKCollector::new(10)
            .collect(first.into_scorer().as_mut())
            .unwrap();
        let second = TopKCollector::new(10)
            .collect(second.into_scorer().as_mut())
            .unwrap();
        assert_eq!(first, rows(&[(10, 2.0), (30, 1.0)]));
        assert_eq!(second, rows(&[(20, 4.0)]));
    }

    #[test]
    fn adaptive_projection_materializes_sparse_unknown_without_validation() {
        let projection = resident_row_address_projection_for_test(
            (0..100).map(|local_doc| local_doc * 10).collect(),
        );
        let prepared = prepare_row_address_projection(&projection);

        let source = map_scorer_to_row_addresses_with_threshold(
            materialized(&[(73, 4.0)]),
            &prepared,
            73,
            10,
        )
        .unwrap()
        .unwrap();

        assert_eq!(projection.ordered_validation_visited_docs(), 0);
        assert_eq!(
            projection.cached_row_address_order(),
            CachedRowAddressOrder::Unknown
        );
        let result = TopKCollector::new(1)
            .collect(source.into_scorer().as_mut())
            .unwrap();
        assert_eq!(result, rows(&[(730, 4.0)]));
    }

    #[test]
    fn adaptive_projection_amortizes_repeated_sparse_materialization() {
        let projection = resident_row_address_projection_for_test(
            (0..100).map(|local_doc| local_doc * 10).collect(),
        );
        let prepared = prepare_row_address_projection(&projection);

        for _ in 0..10 {
            map_scorer_to_row_addresses_with_threshold(
                materialized(&[(73, 4.0)]),
                &prepared,
                73,
                10,
            )
            .unwrap();
        }
        assert_eq!(projection.ordered_validation_visited_docs(), 0);
        assert_eq!(
            projection.cached_row_address_order(),
            CachedRowAddressOrder::Unknown
        );

        map_scorer_to_row_addresses_with_threshold(materialized(&[(73, 4.0)]), &prepared, 73, 10)
            .unwrap();
        assert_eq!(projection.ordered_validation_visited_docs(), 100);
        assert_eq!(
            projection.cached_row_address_order(),
            CachedRowAddressOrder::Ordered
        );

        map_scorer_to_row_addresses_with_threshold(materialized(&[(73, 4.0)]), &prepared, 73, 10)
            .unwrap();
        assert_eq!(projection.ordered_validation_visited_docs(), 100);
    }

    #[test]
    fn adaptive_projection_validates_dense_unknown_once() {
        let projection = resident_row_address_projection_for_test(vec![10, 20, 30, 40]);
        let prepared = prepare_row_address_projection(&projection);

        map_scorer_to_row_addresses_with_threshold(
            materialized(&[(0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0)]),
            &prepared,
            0,
            10,
        )
        .unwrap();
        assert_eq!(projection.ordered_validation_visited_docs(), 4);
        assert_eq!(
            projection.cached_row_address_order(),
            CachedRowAddressOrder::Ordered
        );

        map_scorer_to_row_addresses_with_threshold(
            materialized(&[(0, 2.0), (1, 2.0), (2, 2.0), (3, 2.0)]),
            &prepared,
            0,
            10,
        )
        .unwrap();
        assert_eq!(projection.ordered_validation_visited_docs(), 4);
    }

    #[test]
    fn adaptive_projection_tracks_unknown_duplicates_across_leaves() {
        let projection = resident_row_address_projection_for_test(vec![10, 10]);
        let prepared = prepare_row_address_projection(&projection);

        map_scorer_to_row_addresses_with_threshold(materialized(&[(0, 1.0)]), &prepared, 0, 1000)
            .unwrap();
        // The same physical local document can match more than one leaf.
        map_scorer_to_row_addresses_with_threshold(materialized(&[(0, 2.0)]), &prepared, 0, 1000)
            .unwrap();
        let error = mapping_error(map_scorer_to_row_addresses_with_threshold(
            materialized(&[(1, 3.0)]),
            &prepared,
            1,
            1000,
        ));

        assert!(
            error
                .to_string()
                .contains("distinct local documents 0 and 1")
        );
        assert_eq!(projection.ordered_validation_visited_docs(), 0);
        assert_eq!(
            projection.cached_row_address_order(),
            CachedRowAddressOrder::Unknown
        );
    }

    #[test]
    fn adaptive_projection_tracks_out_of_order_duplicates_across_leaves() {
        let projection = resident_row_address_projection_for_test(vec![10, 30, 10]);
        let prepared = prepare_row_address_projection(&projection);

        map_scorer_to_row_addresses_with_threshold(materialized(&[(0, 1.0)]), &prepared, 0, 0)
            .unwrap();
        assert!(matches!(
            projection.cached_row_address_order(),
            CachedRowAddressOrder::OutOfOrder
        ));
        assert_eq!(projection.ordered_validation_visited_docs(), 3);

        let error = mapping_error(map_scorer_to_row_addresses_with_threshold(
            materialized(&[(2, 2.0)]),
            &prepared,
            2,
            100,
        ));
        assert!(
            error
                .to_string()
                .contains("distinct local documents 0 and 2")
        );
        assert_eq!(projection.ordered_validation_visited_docs(), 3);
    }

    #[test]
    fn adaptive_projection_rejects_cached_duplicates_without_materializing() {
        let projection = resident_row_address_projection_for_test(vec![10, 10]);
        let prepared = prepare_row_address_projection(&projection);

        let first_error = mapping_error(map_scorer_to_row_addresses_with_threshold(
            materialized(&[(0, 1.0)]),
            &prepared,
            0,
            0,
        ));
        assert!(
            first_error
                .to_string()
                .contains("shared by local documents 0 and 1")
        );
        assert_eq!(projection.ordered_validation_visited_docs(), 2);
        assert!(matches!(
            projection.cached_row_address_order(),
            CachedRowAddressOrder::Duplicate
        ));

        let second_error = mapping_error(map_scorer_to_row_addresses_with_threshold(
            materialized(&[(1, 2.0)]),
            &prepared,
            1,
            100,
        ));
        assert!(
            second_error
                .to_string()
                .contains("shared by local documents 0 and 1")
        );
        // The atomic cache stores only the invalid category. Reconstructing
        // exact duplicate diagnostics is a rare error-path rescan.
        assert_eq!(projection.ordered_validation_visited_docs(), 4);
    }

    #[test]
    fn materialized_projection_reports_single_leaf_duplicates_locally() {
        let projection = resident_row_address_projection_for_test(vec![10, 10]);
        let prepared = prepare_row_address_projection(&projection);
        let error = mapping_error(map_scorer_to_row_addresses_with_threshold(
            materialized(&[(0, 1.0), (1, 2.0)]),
            &prepared,
            0,
            100,
        ));

        assert!(error.to_string().contains("duplicate row_id=10"));
        assert_eq!(projection.ordered_validation_visited_docs(), 0);
    }

    #[test]
    fn row_address_merge_orders_gapped_sources_and_keeps_score_ties() {
        let mut scorer = RowAddressMergeScorer::try_new(vec![
            row_address_source(&[(10, 5.0), (100, 2.0)]),
            row_address_source(&[(20, 5.0), (70, 8.0)]),
        ])
        .unwrap();

        let results = TopKCollector::new(10).collect(&mut scorer).unwrap();
        assert_eq!(
            results,
            rows(&[(70, 8.0), (10, 5.0), (20, 5.0), (100, 2.0)])
        );
    }

    #[test]
    fn row_address_merge_advance_skips_sources_with_a_heap() {
        let mut scorer = RowAddressMergeScorer::try_new(vec![
            row_address_source(&[(10, 1.0), (100, 2.0)]),
            row_address_source(&[(20, 3.0), (70, 4.0)]),
            row_address_source(&[(30, 5.0), (90, 6.0)]),
        ])
        .unwrap();

        assert_eq!(scorer.advance(65).unwrap(), Some(70));
        assert_eq!(scorer.next().unwrap(), Some(90));
        assert_eq!(scorer.next().unwrap(), Some(100));
        assert_eq!(scorer.next().unwrap(), None);
    }

    #[test]
    fn row_address_merge_delays_pending_sources_and_shallow_work() {
        let first = Box::new(
            MaterializedScorer::try_new(rows(&[(10, 1.0), (20, 4.0), (2_000, 8.0)]))
                .unwrap()
                .with_block_size(3),
        );
        let second = Box::new(
            MaterializedScorer::try_new(rows(&[(1_000, 10.0)]))
                .unwrap()
                .with_block_size(1),
        );
        let (first, first_work) = instrumented(first);
        let (second, second_work) = instrumented(second);
        let mut scorer = RowAddressMergeScorer::try_new(vec![
            RowAddressSource::new(10, first),
            RowAddressSource::new(1_000, second),
        ])
        .unwrap();

        assert_eq!(scorer.next().unwrap(), Some(10));
        assert_eq!(first_work.advances.load(AtomicOrdering::Relaxed), 1);
        assert_eq!(second_work.advances.load(AtomicOrdering::Relaxed), 0);

        let up_to = scorer.advance_shallow(10).unwrap();
        assert_eq!(up_to, 999);
        // Materialized bounds conservatively cover the whole source block,
        // including its row at 2_000, while the merge window still stops
        // before the pending source at 1_000.
        assert_eq!(scorer.score_bounds(up_to).unwrap().upper, 8.0);
        assert_eq!(first_work.shallow_advances.load(AtomicOrdering::Relaxed), 1);
        assert_eq!(first_work.bounds.load(AtomicOrdering::Relaxed), 1);
        assert_eq!(
            second_work.shallow_advances.load(AtomicOrdering::Relaxed),
            0
        );
        assert_eq!(second_work.bounds.load(AtomicOrdering::Relaxed), 0);
        assert_eq!(scorer.global_score_upper_bound(), Some(10.0));
    }

    #[test]
    fn row_address_merge_pushes_new_floors_only_to_active_sources() {
        let (first, first_work) = instrumented(materialized(&[(10, 1.0), (20, 2.0)]));
        let (second, second_work) = instrumented(materialized(&[(1_000, 10.0)]));
        let mut scorer = RowAddressMergeScorer::try_new(vec![
            RowAddressSource::new(10, first),
            RowAddressSource::new(1_000, second),
        ])
        .unwrap();

        assert_eq!(scorer.next().unwrap(), Some(10));
        scorer.set_min_competitive_score(5.0).unwrap();
        scorer.set_min_competitive_score(5.0).unwrap();
        assert_eq!(first_work.floors.load(AtomicOrdering::Relaxed), 1);
        assert_eq!(second_work.floors.load(AtomicOrdering::Relaxed), 0);

        assert_eq!(scorer.advance(1_000).unwrap(), Some(1_000));
        assert_eq!(second_work.floors.load(AtomicOrdering::Relaxed), 1);
    }

    #[test]
    fn row_address_merge_rejects_duplicate_source_addresses() {
        let mut scorer = RowAddressMergeScorer::try_new(vec![
            row_address_source(&[(20, 1.0)]),
            row_address_source(&[(20, 2.0)]),
        ])
        .unwrap();

        let error = scorer.next().unwrap_err();
        assert!(error.to_string().contains("duplicate row address 20"));
    }

    #[test]
    fn materialized_address_fallback_sorts_nonmonotonic_projection() {
        let addresses = [30, 10, 20];
        let source = materialized(&[(0, 1.0), (1, 2.0), (2, 3.0)]);
        let source = materialize_mapped_scorer(source, |doc| {
            addresses
                .get(doc as usize)
                .copied()
                .ok_or_else(|| Error::internal(format!("missing test address for document {doc}")))
        })
        .unwrap()
        .unwrap();
        let mut scorer = source.into_scorer();

        assert_eq!(scorer.next().unwrap(), Some(10));
        assert_eq!(scorer.score().unwrap(), 2.0);
        assert_eq!(scorer.next().unwrap(), Some(20));
        assert_eq!(scorer.score().unwrap(), 3.0);
        assert_eq!(scorer.next().unwrap(), Some(30));
        assert_eq!(scorer.score().unwrap(), 1.0);
        assert_eq!(scorer.next().unwrap(), None);
    }

    #[test]
    fn materialized_address_fallback_rejects_duplicate_matches() {
        let source = materialized(&[(0, 1.0), (1, 2.0)]);
        let Err(error) = materialize_mapped_scorer(source, |_| Ok(10)) else {
            panic!("duplicate projected addresses must fail");
        };

        assert!(error.to_string().contains("duplicate row_id=10"));
    }

    struct UnboundedScorer {
        inner: MaterializedScorer,
    }

    impl ComposableScorer for UnboundedScorer {
        fn doc(&self) -> Option<u64> {
            self.inner.doc()
        }

        fn next(&mut self) -> Result<Option<u64>> {
            self.inner.next()
        }

        fn advance(&mut self, target: u64) -> Result<Option<u64>> {
            self.inner.advance(target)
        }

        fn cost(&self) -> usize {
            self.inner.cost()
        }

        fn score(&mut self) -> Result<f32> {
            self.inner.score()
        }

        fn advance_shallow(&mut self, target: u64) -> Result<u64> {
            self.inner.advance_shallow(target)
        }

        fn score_bounds(&mut self, _up_to: u64) -> Result<ScoreBounds> {
            Ok(ScoreBounds::UNBOUNDED)
        }

        fn set_min_competitive_score(&mut self, min_score: f32) -> Result<()> {
            self.inner.set_min_competitive_score(min_score)
        }

        fn scores_non_negative(&self) -> bool {
            true
        }
    }

    struct CountingScorer {
        inner: MaterializedScorer,
        cost: usize,
        advance_calls: Arc<AtomicUsize>,
    }

    impl ComposableScorer for CountingScorer {
        fn doc(&self) -> Option<u64> {
            self.inner.doc()
        }

        fn next(&mut self) -> Result<Option<u64>> {
            self.inner.next()
        }

        fn advance(&mut self, target: u64) -> Result<Option<u64>> {
            self.advance_calls.fetch_add(1, AtomicOrdering::Relaxed);
            self.inner.advance(target)
        }

        fn cost(&self) -> usize {
            self.cost
        }

        fn score(&mut self) -> Result<f32> {
            self.inner.score()
        }

        fn advance_shallow(&mut self, target: u64) -> Result<u64> {
            self.inner.advance_shallow(target)
        }

        fn score_bounds(&mut self, up_to: u64) -> Result<ScoreBounds> {
            self.inner.score_bounds(up_to)
        }

        fn global_score_upper_bound(&self) -> Option<f32> {
            self.inner.global_score_upper_bound()
        }

        fn set_min_competitive_score(&mut self, min_score: f32) -> Result<()> {
            self.inner.set_min_competitive_score(min_score)
        }

        fn matches(&mut self) -> Result<bool> {
            self.inner.matches()
        }

        fn scores_non_negative(&self) -> bool {
            self.inner.scores_non_negative()
        }
    }

    fn counting(
        values: &[(u64, f32)],
        cost: usize,
    ) -> (Box<dyn ComposableScorer>, Arc<AtomicUsize>) {
        let advance_calls = Arc::new(AtomicUsize::new(0));
        let scorer = CountingScorer {
            inner: MaterializedScorer::try_new(rows(values)).unwrap(),
            cost,
            advance_calls: advance_calls.clone(),
        };
        (Box::new(scorer), advance_calls)
    }

    #[test]
    fn collector_confirms_two_phase_matches_without_a_cost_hint() {
        let (mut scorer, approximations, confirmations) =
            two_phase(&[(1, 100.0), (2, 2.0), (3, 1.0)], vec![2, 3], None);
        let results = TopKCollector::new(2).collect(scorer.as_mut()).unwrap();
        assert_eq!(results, rows(&[(2, 2.0), (3, 1.0)]));
        assert_eq!(approximations.load(AtomicOrdering::Relaxed), 3);
        assert_eq!(confirmations.load(AtomicOrdering::Relaxed), 3);
        assert_eq!(scorer.match_cost(), None);
    }

    #[test]
    fn required_conjunction_confirms_cheapest_first_and_short_circuits() {
        let values = (0..100).map(|doc| (doc, 1.0)).collect::<Vec<_>>();
        let accepted_by_cheap = (0..100).step_by(5).collect::<Vec<_>>();

        let (expensive, expensive_approximations, expensive_confirmations) =
            two_phase(&values, (0..100).collect(), Some(10.0));
        let (cheap, cheap_approximations, cheap_confirmations) =
            two_phase(&values, accepted_by_cheap.clone(), Some(1.0));
        let mut scorer = RequiredConjunctionScorer::try_new(vec![expensive, cheap]).unwrap();
        assert_eq!(scorer.confirmation_order.as_deref(), Some(&[1, 0][..]));

        let results = TopKCollector::new(100).collect(&mut scorer).unwrap();
        let expected = accepted_by_cheap
            .iter()
            .map(|doc| (*doc, 2.0))
            .collect::<Vec<_>>();
        assert_eq!(results, rows(&expected));
        assert_eq!(cheap_confirmations.load(AtomicOrdering::Relaxed), 100);
        assert_eq!(expensive_confirmations.load(AtomicOrdering::Relaxed), 20);
        let approximations = cheap_approximations.load(AtomicOrdering::Relaxed)
            + expensive_approximations.load(AtomicOrdering::Relaxed);
        let confirmations = cheap_confirmations.load(AtomicOrdering::Relaxed)
            + expensive_confirmations.load(AtomicOrdering::Relaxed);
        assert_eq!(approximations, 200);
        assert_eq!(confirmations, 120);
        assert!(
            confirmations * 5 <= approximations * 4,
            "confirmation ordering should reduce work by at least 20%: {confirmations}/{approximations}"
        );

        let (cheap, _, _) = two_phase(&values, accepted_by_cheap, Some(1.0));
        let (expensive, _, _) = two_phase(&values, (0..100).collect(), Some(10.0));
        let scorer = RequiredConjunctionScorer::try_new(vec![cheap, expensive]).unwrap();
        assert!(scorer.confirmation_order.is_none());
    }

    #[test]
    fn required_conjunction_confirms_children_without_cost_hints() {
        let (unknown, _, unknown_confirmations) = two_phase(&[(0, 1.0)], Vec::new(), None);
        let (costed, _, costed_confirmations) = two_phase(&[(0, 1.0)], vec![0], Some(1.0));
        let mut scorer = RequiredConjunctionScorer::try_new(vec![unknown, costed]).unwrap();

        assert_eq!(scorer.confirmation_order.as_deref(), Some(&[1, 0][..]));
        assert!(
            TopKCollector::new(1)
                .collect(&mut scorer)
                .unwrap()
                .is_empty()
        );
        assert_eq!(costed_confirmations.load(AtomicOrdering::Relaxed), 1);
        assert_eq!(unknown_confirmations.load(AtomicOrdering::Relaxed), 1);
    }

    #[test]
    fn required_conjunction_rejects_invalid_match_cost() {
        let (invalid, _, _) = two_phase(&[(0, 1.0)], vec![0], Some(f32::NAN));

        let error = RequiredConjunctionScorer::try_new(vec![invalid])
            .err()
            .unwrap();
        assert!(matches!(error, Error::Internal { .. }));
        assert!(
            error
                .to_string()
                .contains("child 0 reported invalid two-phase match cost: NaN")
        );
    }

    #[test]
    fn required_conjunction_uses_all_must_scores_for_competitive_bounds() {
        let left = Box::new(
            MaterializedScorer::try_new(rows(&[(1, 3.0), (3, 1.0)]))
                .unwrap()
                .with_block_size(1),
        );
        let right = Box::new(
            MaterializedScorer::try_new(rows(&[(1, 30.0), (3, 10.0)]))
                .unwrap()
                .with_block_size(1),
        );
        let mut scorer = RequiredConjunctionScorer::try_new(vec![left, right]).unwrap();
        let competitive_score = Arc::new(CompetitiveScore::default());
        competitive_score.raise(10.0);

        let results = TopKCollector::with_competitive_score(10, competitive_score)
            .collect(&mut scorer)
            .unwrap();

        assert_eq!(results, rows(&[(1, 33.0), (3, 11.0)]));
    }

    #[test]
    fn required_conjunction_aligns_cheapest_clause_first() {
        let dense_rows = (0..=100).map(|row_id| (row_id, 1.0)).collect::<Vec<_>>();
        let (dense, dense_advance_calls) = counting(&dense_rows, 101);
        let (rare, rare_advance_calls) = counting(&[(50, 1.0)], 1);
        let mut scorer = RequiredConjunctionScorer::try_new(vec![dense, rare]).unwrap();
        assert_eq!(scorer.approximation_order.as_deref(), Some(&[1, 0][..]));

        assert_eq!(scorer.next().unwrap(), Some(50));
        assert_eq!(scorer.next().unwrap(), None);
        assert_eq!(dense_advance_calls.load(AtomicOrdering::Relaxed), 1);
        assert_eq!(rare_advance_calls.load(AtomicOrdering::Relaxed), 2);

        let (rare, _) = counting(&[(50, 1.0)], 1);
        let (dense, _) = counting(&dense_rows, 101);
        let scorer = RequiredConjunctionScorer::try_new(vec![rare, dense]).unwrap();
        assert!(scorer.approximation_order.is_none());
    }

    #[test]
    fn required_conjunction_preserves_query_score_order() {
        let (large, _) = counting(&[(0, 16_777_216.0)], 3);
        let (first_small, _) = counting(&[(0, 1.0)], 1);
        let (second_small, _) = counting(&[(0, 1.0)], 2);
        let mut scorer =
            RequiredConjunctionScorer::try_new(vec![large, first_small, second_small]).unwrap();

        assert_eq!(scorer.next().unwrap(), Some(0));
        assert_eq!(scorer.score().unwrap(), 16_777_216.0);
    }

    #[test]
    fn boolean_sums_all_matching_clause_scores() {
        let must = vec![
            materialized(&[(1, 3.0), (2, 2.0), (3, 1.0)]),
            materialized(&[(1, 30.0), (3, 10.0)]),
        ];
        let should = vec![
            materialized(&[(1, 0.5), (3, 4.0)]),
            materialized(&[(3, 2.0)]),
        ];
        let must_not = vec![materialized(&[(1, 9.0)])];
        let mut boolean = BooleanScorer::try_new(should, must, must_not).unwrap();
        let results = TopKCollector::new(10).collect(&mut boolean).unwrap();
        assert_eq!(
            results,
            vec![ScoredRow {
                row_id: 3,
                score: 17.0
            }]
        );

        let mut dismax = DisjunctionScorer::try_new(
            vec![
                materialized(&[(1, 2.0), (3, 3.0)]),
                materialized(&[(1, 4.0), (2, 4.0)]),
            ],
            DisjunctionScore::Max,
        )
        .unwrap();
        let results = TopKCollector::new(2).collect(&mut dismax).unwrap();
        assert_eq!(results, rows(&[(1, 4.0), (2, 4.0)]));
    }

    #[test]
    fn exhausted_nested_must_not_does_not_exclude_later_rows() {
        // The nested MUST_NOT cancels every nested match, so the nested clause
        // excludes nothing. It runs out while the outer scorer is on row 1.
        let values = [(1, 1.0), (2, 1.0), (3, 1.0), (4, 1.0)];
        let nested = BooleanScorer::try_new(
            Vec::new(),
            vec![materialized(&values)],
            vec![materialized(&values)],
        )
        .unwrap();
        let mut boolean = BooleanScorer::try_new(
            Vec::new(),
            vec![materialized(&values)],
            vec![Box::new(nested)],
        )
        .unwrap();
        let results = TopKCollector::new(10).collect(&mut boolean).unwrap();
        assert_eq!(results, rows(&values));
    }

    #[test]
    fn materialized_scorer_stays_exhausted() {
        let mut scorer = materialized(&[(1, 1.0), (2, 1.0)]);
        assert_eq!(scorer.advance(3).unwrap(), None);
        assert_eq!(scorer.next().unwrap(), None);
        assert_eq!(scorer.advance(1).unwrap(), None);
    }

    #[test]
    fn boolean_preserves_zero_weight_required_and_prohibited_membership() {
        let mut token_docs = HashMap::new();
        token_docs.insert("common".to_owned(), 10_000_000);
        let scorer = Arc::new(MemBM25Scorer::new(10_000_000, 10_000_000, token_docs));
        assert_eq!(scorer.query_weight("common"), 0.0);

        let mut documents = DocSet::default();
        documents.append(0, 1);
        let params = FtsSearchParams::default();
        let metrics = NoOpMetricsCollector;

        let mut required = BooleanScorer::try_new(
            Vec::new(),
            vec![zero_weight_wand(
                &documents,
                scorer.clone(),
                &params,
                &metrics,
            )],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(required.next().unwrap(), Some(0));
        assert!(required.matches().unwrap());
        assert_eq!(required.score().unwrap(), 0.0);
        drop(required);

        let mut excluded = BooleanScorer::try_new(
            Vec::new(),
            vec![materialized(&[(0, 1.0)])],
            vec![zero_weight_wand(&documents, scorer, &params, &metrics)],
        )
        .unwrap();
        assert_eq!(excluded.next().unwrap(), None);
    }

    #[test]
    fn phrase_doc_bound_records_exact_and_sloppy_confirmation_avoidance() {
        let mut token_docs = HashMap::new();
        token_docs.insert("common".to_owned(), 10_000_000);
        let scorer = Arc::new(MemBM25Scorer::new(10_000_000, 10_000_000, token_docs));
        let mut documents = DocSet::default();
        documents.append(0, 1);

        for slop in [0, 2] {
            let params = FtsSearchParams::default().with_phrase_slop(Some(slop));
            let metrics = NoOpMetricsCollector;
            let phrase = zero_weight_wand(&documents, scorer.clone(), &params, &metrics);
            // The high-scoring sibling keeps the shared block competitive, while
            // doc 0 still has a combined doc-local upper below the score floor.
            let mut phrase = DisjunctionScorer::try_new(
                vec![phrase, materialized(&[(0, 0.0), (1, 2.0)])],
                DisjunctionScore::Sum,
            )
            .unwrap();
            let competitive_score = Arc::new(CompetitiveScore::default());
            competitive_score.raise(1.0);

            assert_eq!(
                TopKCollector::with_competitive_score(1, competitive_score)
                    .collect(&mut phrase)
                    .unwrap(),
                rows(&[(1, 2.0)])
            );
        }
    }

    #[test]
    fn phrase_positive_boost_uses_positive_upper_before_confirmation() {
        let (phrase, _, confirmations) = two_phase(&[(0, 2.0), (1, 10.0)], vec![1], Some(1.0));
        let mut scorer = BoostScorer::try_new(phrase, materialized(&[(1, 1.0)]), 0.5).unwrap();
        let competitive_score = Arc::new(CompetitiveScore::default());
        competitive_score.raise(9.5);

        assert_eq!(
            TopKCollector::with_competitive_score(1, competitive_score)
                .collect(&mut scorer)
                .unwrap(),
            rows(&[(1, 9.5)])
        );
        assert_eq!(confirmations.load(AtomicOrdering::Relaxed), 1);
    }

    #[test]
    fn phrase_must_not_never_contributes_to_score_upper_bound() {
        let (prohibited, approximations, confirmations) =
            two_phase(&[(0, 100.0)], Vec::new(), Some(1.0));
        let mut scorer = BooleanScorer::try_new(
            Vec::new(),
            vec![materialized(&[(0, 1.0), (1, 10.0)])],
            vec![prohibited],
        )
        .unwrap();
        let competitive_score = Arc::new(CompetitiveScore::default());
        competitive_score.raise(10.0);

        assert_eq!(
            TopKCollector::with_competitive_score(1, competitive_score)
                .collect(&mut scorer)
                .unwrap(),
            rows(&[(1, 10.0)])
        );
        // Doc 0 is rejected from the positive score alone. The prohibited
        // phrase is never advanced, so it cannot inflate that upper bound.
        assert_eq!(approximations.load(AtomicOrdering::Relaxed), 0);
        assert_eq!(confirmations.load(AtomicOrdering::Relaxed), 0);
    }

    #[test]
    fn signed_and_unknown_doc_bounds_use_exact_confirmation_fallback() {
        let (signed_phrase, _, signed_confirmations) = two_phase(&[(0, 2.0)], vec![0], Some(1.0));
        let signed_optional =
            Box::new(BoostScorer::try_new(signed_phrase, materialized(&[(0, 2.0)]), 2.0).unwrap());
        let mut signed = BooleanScorer::try_new(
            vec![signed_optional],
            vec![materialized(&[(0, 1.0)])],
            Vec::new(),
        )
        .unwrap();
        let competitive_score = Arc::new(CompetitiveScore::default());
        competitive_score.raise(10.0);

        assert!(
            TopKCollector::with_competitive_score(1, competitive_score)
                .collect(&mut signed)
                .unwrap()
                .is_empty()
        );
        assert_eq!(signed_confirmations.load(AtomicOrdering::Relaxed), 1);
        let (unknown_phrase, approximations, confirmations) =
            two_phase_without_doc_upper(&[(0, 1.0), (1, 100.0)], vec![1]);
        let mut unknown = BooleanScorer::try_new(
            vec![unknown_phrase, materialized(&[(0, 0.0), (1, 0.0)])],
            Vec::new(),
            Vec::new(),
        )
        .unwrap();
        let competitive_score = Arc::new(CompetitiveScore::default());
        competitive_score.raise(50.0);

        assert_eq!(
            TopKCollector::with_competitive_score(1, competitive_score)
                .collect(&mut unknown)
                .unwrap(),
            rows(&[(1, 100.0)])
        );
        assert_eq!(approximations.load(AtomicOrdering::Relaxed), 2);
        assert_eq!(confirmations.load(AtomicOrdering::Relaxed), 2);
    }

    #[test]
    fn row_address_merge_forwards_phrase_doc_bound_and_avoidance() {
        // Cross-column eager execution maps each leaf into row-address space
        // and merges disjoint sources through this same wrapper stack.
        let (phrase, approximations, confirmations) =
            two_phase(&[(0, 2.0), (1, 10.0)], vec![1], Some(1.0));
        let mapped_phrase = Box::new(RowAddressScorer::new(
            phrase,
            ordered_row_address_projection_for_test(vec![100, 200]),
        ));
        let mut scorer = RowAddressMergeScorer::try_new(vec![
            RowAddressSource::new(100, mapped_phrase),
            row_address_source(&[(300, 100.0)]),
        ])
        .unwrap();
        let competitive_score = Arc::new(CompetitiveScore::default());
        competitive_score.raise(10.0);

        assert_eq!(
            TopKCollector::with_competitive_score(2, competitive_score)
                .collect(&mut scorer)
                .unwrap(),
            rows(&[(300, 100.0), (200, 10.0)])
        );
        assert_eq!(approximations.load(AtomicOrdering::Relaxed), 2);
        assert_eq!(confirmations.load(AtomicOrdering::Relaxed), 1);
    }

    #[test]
    fn phrase_outward_upper_equal_to_ulp_floor_still_confirms() {
        let exact_score = next_down(1.0);
        let floor = 1.0;
        assert_eq!(
            ScoreBounds::ZERO
                .add(ScoreBounds::point(exact_score).unwrap())
                .upper(),
            floor
        );
        let (phrase, _, confirmations) = two_phase(&[(7, exact_score)], vec![7], Some(1.0));
        let mut phrase = DisjunctionScorer::try_new(vec![phrase], DisjunctionScore::Sum).unwrap();
        let competitive_score = Arc::new(CompetitiveScore::default());
        competitive_score.raise(floor);

        assert!(
            TopKCollector::with_competitive_score(1, competitive_score)
                .collect(&mut phrase)
                .unwrap()
                .is_empty()
        );
        assert_eq!(confirmations.load(AtomicOrdering::Relaxed), 1);
    }

    #[test]
    fn surviving_nested_phrase_is_confirmed_exactly_once() {
        let (phrase, _, confirmations) = two_phase(&[(3, 5.0)], vec![3], Some(1.0));
        let nested = Box::new(
            DisjunctionScorer::try_new(
                vec![phrase, materialized(&[(3, 0.0)])],
                DisjunctionScore::Sum,
            )
            .unwrap(),
        );
        let mut scorer = BooleanScorer::try_new(vec![nested], Vec::new(), Vec::new()).unwrap();

        assert_eq!(
            TopKCollector::new(1).collect(&mut scorer).unwrap(),
            rows(&[(3, 5.0)])
        );
        assert_eq!(confirmations.load(AtomicOrdering::Relaxed), 1);
    }

    #[test]
    fn reqopt_delays_sparse_optional_probes() {
        let values = (0..100).map(|doc| (doc, 1.0)).collect::<Vec<_>>();
        let build = || {
            let required =
                Box::new(RequiredConjunctionScorer::try_new(vec![materialized(&values)]).unwrap());
            let optional = Box::new(
                DisjunctionScorer::try_new(
                    vec![materialized(&[(99, 100.0)])],
                    DisjunctionScore::Sum,
                )
                .unwrap(),
            );
            let (required, required_work) = instrumented(required);
            let (optional, optional_work) = instrumented(optional);
            (required, required_work, optional, optional_work)
        };

        let (required, _, optional, eager_optional_work) = build();
        let mut eager = BooleanScorer {
            driver: required,
            optional: Some(optional),
            prohibited: None,
            current: None,
            confirmed_doc: None,
            confirmed: false,
            optional_matches: false,
            defer_confirmation: false,
        };
        let eager_results = TopKCollector::new(1).collect(&mut eager).unwrap();

        let (required, required_work, optional, optional_work) = build();
        let mut scorer = ReqOptScorer::new(required, optional);
        let results = TopKCollector::new(1).collect(&mut scorer).unwrap();

        assert_eq!(eager_results, rows(&[(99, 101.0)]));
        assert_eq!(results, rows(&[(99, 101.0)]));
        let required_advances = required_work.advances.load(AtomicOrdering::Relaxed);
        let eager_optional_probes = eager_optional_work.advances.load(AtomicOrdering::Relaxed);
        let optional_probes = optional_work.advances.load(AtomicOrdering::Relaxed);
        assert_eq!(required_advances, 100);
        assert_eq!(eager_optional_probes, 100);
        assert_eq!(optional_probes, 1);
        assert_eq!(
            required_work.shallow_advances.load(AtomicOrdering::Relaxed),
            2
        );
        assert_eq!(required_work.bounds.load(AtomicOrdering::Relaxed), 2);
        assert_eq!(
            required_work.confirmations.load(AtomicOrdering::Relaxed),
            100
        );
        assert_eq!(optional_work.confirmations.load(AtomicOrdering::Relaxed), 1);
        assert!(
            optional_probes * 5 <= eager_optional_probes * 4,
            "lazy required-plus-optional scoring should reduce optional probes by at least 20%: \
             {optional_probes}/{eager_optional_probes}"
        );
    }

    #[test]
    fn reqopt_temporarily_requires_optional_contribution() {
        let values = (0..100).map(|doc| (doc, 1.0)).collect::<Vec<_>>();
        let (required, required_work) = instrumented(materialized(&values));
        let (optional, optional_work) = instrumented(materialized(&[(50, 10.0)]));
        let mut scorer = ReqOptScorer::new(required, optional);
        let competitive_score = Arc::new(CompetitiveScore::default());
        competitive_score.raise(10.0);

        let results = TopKCollector::with_competitive_score(1, competitive_score)
            .collect(&mut scorer)
            .unwrap();

        assert_eq!(results, rows(&[(50, 11.0)]));
        assert!(required_work.advances.load(AtomicOrdering::Relaxed) < 10);
        assert_eq!(required_work.confirmations.load(AtomicOrdering::Relaxed), 1);
        assert_eq!(optional_work.advances.load(AtomicOrdering::Relaxed), 1);
        assert_eq!(optional_work.confirmations.load(AtomicOrdering::Relaxed), 1);
    }

    #[test]
    fn boolean_reqopt_keeps_current_confirmation_stable_after_bounds() {
        let mut scorer = BooleanScorer::try_new(
            vec![materialized(&[(1, 10.0)])],
            vec![materialized(&[(0, 1.0), (1, 1.0)])],
            Vec::new(),
        )
        .unwrap();
        let competitive_score = Arc::new(CompetitiveScore::default());
        competitive_score.raise(5.0);

        let results = TopKCollector::with_competitive_score(1, competitive_score)
            .collect(&mut scorer)
            .unwrap();

        assert_eq!(results, rows(&[(1, 11.0)]));
    }

    #[test]
    fn boolean_gates_reqopt_and_signed_boost_uses_exact_fallback() {
        let supported = BooleanScorer::try_new(
            vec![materialized(&[(1, 4.0)])],
            vec![materialized(&[(1, 2.0)])],
            Vec::new(),
        )
        .unwrap();
        assert!(supported.optional.is_none());

        let signed_optional = Box::new(
            BoostScorer::try_new(
                materialized(&[(1, 4.0), (2, 1.0)]),
                materialized(&[(1, 1.0), (2, 4.0)]),
                0.5,
            )
            .unwrap(),
        );
        let mut fallback = BooleanScorer::try_new(
            vec![signed_optional],
            vec![materialized(&[(1, 2.0), (2, 2.0)])],
            Vec::new(),
        )
        .unwrap();
        assert!(fallback.optional.is_some());
        assert_eq!(
            TopKCollector::new(2).collect(&mut fallback).unwrap(),
            rows(&[(1, 5.5), (2, 1.0)])
        );
    }

    #[test]
    fn reqopt_uses_exact_iteration_for_unbounded_scorers() {
        let required = Box::new(UnboundedScorer {
            inner: MaterializedScorer::try_new(rows(&[(1, 1.0), (2, 1.0)])).unwrap(),
        });
        let optional = materialized(&[(2, 10.0)]);
        let mut scorer = ReqOptScorer::new(required, optional);
        let competitive_score = Arc::new(CompetitiveScore::default());
        competitive_score.raise(5.0);

        let results = TopKCollector::with_competitive_score(1, competitive_score)
            .collect(&mut scorer)
            .unwrap();

        assert_eq!(results, rows(&[(2, 11.0)]));
    }

    fn pure_should_canary_children() -> (Vec<BoxScorer<'static>>, Vec<Arc<ScorerWork>>) {
        let mut children = Vec::new();
        let mut work = Vec::new();
        let mut push = |child: BoxScorer<'static>| {
            let (child, child_work) = instrumented(child);
            children.push(child);
            work.push(child_work);
        };

        push(materialized(&[(0, 2.0)]));
        let dense = (1..=1024).map(|doc| (doc, 0.125)).collect::<Vec<_>>();
        for _ in 0..8 {
            push(materialized(&dense));
        }
        let sparse = (127..=1023)
            .step_by(128)
            .map(|doc| (doc, 1.5))
            .collect::<Vec<_>>();
        push(materialized(&sparse));
        (children, work)
    }

    fn scorer_advances(work: &[Arc<ScorerWork>]) -> usize {
        work.iter()
            .map(|work| work.advances.load(AtomicOrdering::Relaxed))
            .sum()
    }

    fn exhaustive_should_top_k(children: &[Vec<(u64, f32)>], limit: usize) -> Vec<ScoredRow> {
        let mut scores = HashMap::<u64, f32>::new();
        for child in children {
            for (doc, score) in child {
                *scores.entry(*doc).or_default() += *score;
            }
        }
        let mut rows = scores
            .into_iter()
            .map(|(doc, score)| ScoredRow::new(doc, score).unwrap())
            .collect::<Vec<_>>();
        rows.sort_unstable_by(compare_scored_rows);
        rows.truncate(limit);
        rows
    }

    fn exhaustive_compound_scores(
        plan: &CompoundScorerPlan,
        leaves: &[HashMap<u64, f32>],
    ) -> HashMap<u64, f32> {
        match plan {
            CompoundScorerPlan::Leaf { index, boost } => leaves[*index]
                .iter()
                .map(|(row_address, score)| (*row_address, *score * *boost))
                .collect(),
            CompoundScorerPlan::Boost {
                positive,
                negative,
                negative_boost,
            } => {
                let mut positive = exhaustive_compound_scores(positive, leaves);
                let negative = exhaustive_compound_scores(negative, leaves);
                for (row_address, score) in &mut positive {
                    if let Some(negative_score) = negative.get(row_address) {
                        *score -= *negative_boost * *negative_score;
                    }
                }
                positive
            }
            CompoundScorerPlan::MultiMatch(children) => {
                let mut scores = HashMap::<u64, f32>::new();
                for child in children {
                    for (row_address, score) in exhaustive_compound_scores(child, leaves) {
                        scores
                            .entry(row_address)
                            .and_modify(|current| *current = current.max(score))
                            .or_insert(score);
                    }
                }
                scores
            }
            CompoundScorerPlan::Boolean {
                should,
                must,
                must_not,
            } => {
                let mut scores = if let Some((first, remaining)) = must.split_first() {
                    let mut scores = exhaustive_compound_scores(first, leaves);
                    for child in remaining {
                        let required = exhaustive_compound_scores(child, leaves);
                        scores.retain(|row_address, score| {
                            if let Some(required_score) = required.get(row_address) {
                                *score += required_score;
                                true
                            } else {
                                false
                            }
                        });
                    }
                    for child in should {
                        for (row_address, optional_score) in
                            exhaustive_compound_scores(child, leaves)
                        {
                            if let Some(score) = scores.get_mut(&row_address) {
                                *score += optional_score;
                            }
                        }
                    }
                    scores
                } else {
                    let mut scores = HashMap::<u64, f32>::new();
                    for child in should {
                        for (row_address, score) in exhaustive_compound_scores(child, leaves) {
                            *scores.entry(row_address).or_default() += score;
                        }
                    }
                    scores
                };

                for child in must_not {
                    for row_address in exhaustive_compound_scores(child, leaves).into_keys() {
                        scores.remove(&row_address);
                    }
                }
                scores
            }
        }
    }

    fn exhaustive_compound_top_k(
        plan: &CompoundScorerPlan,
        leaves: &[HashMap<u64, f32>],
        limit: usize,
    ) -> Vec<ScoredRow> {
        let mut scores = exhaustive_compound_scores(plan, leaves)
            .into_iter()
            .collect::<Vec<_>>();
        scores.sort_unstable_by(|(left_row, left_score), (right_row, right_score)| {
            right_score
                .total_cmp(left_score)
                .then_with(|| left_row.cmp(right_row))
        });
        scores.truncate(limit);
        scores
            .into_iter()
            .map(|(row_address, score)| ScoredRow::new(row_address, score).unwrap())
            .collect()
    }

    fn randomized_mapped_leaf(
        scores: &HashMap<u64, f32>,
        canonical_row_addresses: &[u64],
        rng: &mut SmallRng,
    ) -> BoxScorer<'static> {
        let source_count = rng.random_range(2..=3);
        let source_by_row = (0..256)
            .find_map(|_| {
                let source_by_row = (0..canonical_row_addresses.len())
                    .map(|_| rng.random_range(0..source_count))
                    .collect::<Vec<_>>();
                let mut projection_lengths = vec![0_u64; source_count];
                let mut local_matches = vec![Vec::<u64>::new(); source_count];
                for (row_index, row_address) in canonical_row_addresses.iter().enumerate() {
                    let source_index = source_by_row[row_index];
                    let local_doc = projection_lengths[source_index];
                    projection_lengths[source_index] += 1;
                    if scores.contains_key(row_address) {
                        local_matches[source_index].push(local_doc);
                    }
                }

                let local_gap_patterns = local_matches
                    .iter()
                    .map(|matches| {
                        matches
                            .windows(2)
                            .map(|pair| pair[1] - pair[0])
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>();
                let has_distinct_gapped_sources =
                    local_matches
                        .iter()
                        .enumerate()
                        .all(|(source_index, matches)| {
                            matches.len() >= 2
                                && matches.windows(2).any(|pair| pair[1] > pair[0] + 1)
                                && matches.len() * 4 > projection_lengths[source_index] as usize
                        })
                        && local_gap_patterns
                            .iter()
                            .enumerate()
                            .all(|(source_index, gaps)| {
                                local_gap_patterns[..source_index]
                                    .iter()
                                    .all(|previous| previous != gaps)
                            });
                has_distinct_gapped_sources.then_some(source_by_row)
            })
            .expect("randomized physical sources should have distinct local-document gaps");

        let mut sources = Vec::with_capacity(source_count);
        for source_index in 0..source_count {
            let projection_addresses = canonical_row_addresses
                .iter()
                .enumerate()
                .filter_map(|(row_index, row_address)| {
                    (source_by_row[row_index] == source_index).then_some(*row_address)
                })
                .collect::<Vec<_>>();
            let local_rows = projection_addresses
                .iter()
                .enumerate()
                .filter_map(|(local_doc, row_address)| {
                    scores
                        .get(row_address)
                        .map(|score| (local_doc as u64, *score))
                })
                .collect::<Vec<_>>();
            let first_match = local_rows
                .first()
                .expect("every randomized physical source should have postings")
                .0;
            let local_document_lower_bound = rng.random_range(0..=first_match);
            let projection = resident_row_address_projection_for_test(projection_addresses.clone());
            let prepared = prepare_row_address_projection(&projection);
            let source = map_scorer_to_row_addresses(
                materialized(&local_rows),
                &prepared,
                local_document_lower_bound,
            )
            .unwrap()
            .expect("a randomized physical source with postings should map");
            assert_eq!(
                projection.cached_row_address_order(),
                CachedRowAddressOrder::Ordered
            );
            assert_eq!(
                projection.ordered_validation_visited_docs(),
                projection_addresses.len()
            );
            sources.push(source);
        }

        Box::new(RowAddressMergeScorer::try_new(sources).unwrap())
    }

    fn plan_leaf(index: usize) -> CompoundScorerPlan {
        CompoundScorerPlan::Leaf { index, boost: 1.0 }
    }

    #[test]
    fn phrase_doc_bounds_match_exhaustive_oracle_across_boolean_shapes() {
        // Leaf 0 models an exact phrase and leaf 1 a sloppy phrase. Their
        // approximation scores include false position candidates, including a
        // high-scoring false candidate at doc 4. Docs 1 and 3 deliberately tie.
        let exact_approximations = [(0, 2.0), (1, 4.0), (2, 3.0), (3, 4.0), (4, 100.0)];
        let sloppy_approximations = [(0, 1.0), (1, 2.0), (2, 3.0), (3, 2.0), (4, 1.0)];
        let exact_matches = HashMap::from([(1, 4.0), (3, 4.0)]);
        let sloppy_matches = HashMap::from([(1, 2.0), (2, 3.0), (3, 2.0)]);
        let optional = HashMap::from([(0, 1.0), (1, 4.0), (2, 2.0), (3, 4.0), (4, 1.0)]);
        let required = HashMap::from([(0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0), (4, 1.0)]);
        let oracle_leaves = vec![exact_matches, sloppy_matches, optional.clone(), required];

        let pure_should = CompoundScorerPlan::Boolean {
            should: vec![plan_leaf(0), plan_leaf(1), plan_leaf(2)],
            must: Vec::new(),
            must_not: Vec::new(),
        };
        let must_should = CompoundScorerPlan::Boolean {
            should: vec![plan_leaf(0), plan_leaf(1), plan_leaf(2)],
            must: vec![plan_leaf(3)],
            must_not: Vec::new(),
        };
        let nested = CompoundScorerPlan::Boolean {
            should: vec![pure_should.clone()],
            must: vec![plan_leaf(3)],
            must_not: Vec::new(),
        };

        for (shape, plan, floor) in [
            ("should", pure_should, 10.0),
            ("must_should", must_should, 11.0),
            ("nested", nested, 11.0),
        ] {
            let (exact, _, exact_confirmations) =
                two_phase(&exact_approximations, vec![1, 3], Some(1.0));
            let (sloppy, _, sloppy_confirmations) =
                two_phase(&sloppy_approximations, vec![1, 2, 3], Some(2.0));
            let mut leaves = vec![
                Some(exact),
                Some(sloppy),
                Some(materialized(
                    &optional
                        .iter()
                        .map(|(doc, score)| (*doc, *score))
                        .collect::<Vec<_>>(),
                )),
                Some(materialized(&[
                    (0, 1.0),
                    (1, 1.0),
                    (2, 1.0),
                    (3, 1.0),
                    (4, 1.0),
                ])),
            ];
            let mut scorer = plan.build(&mut leaves).unwrap();
            let competitive_score = Arc::new(CompetitiveScore::default());
            competitive_score.raise(floor);
            let actual = TopKCollector::with_competitive_score(2, competitive_score)
                .collect(scorer.as_mut())
                .unwrap();
            let expected = exhaustive_compound_top_k(&plan, &oracle_leaves, 2);

            assert_eq!(actual, expected, "shape={shape}");
            assert_eq!(actual, rows(&[(1, floor), (3, floor)]), "shape={shape}");
            assert!(
                exact_confirmations.load(AtomicOrdering::Relaxed) > 0
                    && sloppy_confirmations.load(AtomicOrdering::Relaxed) > 0,
                "shape={shape} must confirm surviving equal-floor phrase candidates"
            );
        }
    }

    fn plan_input(possible: bool, cost: usize, lower: f32, upper: f32) -> CompoundLeafPlanInput {
        CompoundLeafPlanInput::new(possible, cost, ScoreBounds::try_new(lower, upper).unwrap())
    }

    #[test]
    fn staged_plan_analysis_selects_stable_must_generator() {
        let plan = CompoundScorerPlan::Boolean {
            should: vec![plan_leaf(0)],
            must: vec![
                CompoundScorerPlan::MultiMatch(vec![plan_leaf(1), plan_leaf(2)]),
                CompoundScorerPlan::Boost {
                    positive: Box::new(plan_leaf(3)),
                    negative: Box::new(plan_leaf(4)),
                    negative_boost: 0.5,
                },
            ],
            must_not: vec![plan_leaf(5)],
        };
        let analysis = plan
            .analyze_leaves(&[
                plan_input(true, 9, 1.0, 2.0),
                plan_input(true, 2, 2.0, 4.0),
                plan_input(true, 2, -1.0, 3.0),
                plan_input(true, 4, 5.0, 6.0),
                plan_input(true, 1, 1.0, 2.0),
                plan_input(true, 1, 0.0, 10.0),
            ])
            .unwrap();

        assert_eq!(plan.leaf_count(), 6);
        assert!(analysis.possible);
        assert_eq!(analysis.generator_cost, 4);
        // Equal-cost MUST covers retain query order, then expose a canonical
        // sorted/deduplicated leaf list to the I/O scheduler.
        assert_eq!(analysis.generator_leaves, vec![1, 2]);
        assert!(analysis.bounds.lower() <= 3.0);
        assert!(analysis.bounds.upper() >= 12.0);
    }

    #[test]
    fn staged_plan_analysis_handles_optional_missing_and_impossible_required() {
        let pure_should = CompoundScorerPlan::Boolean {
            // Deliberately use non-canonical traversal order so the public
            // generator list must sort independently of query-tree layout.
            should: vec![plan_leaf(2), plan_leaf(0), plan_leaf(1)],
            must: Vec::new(),
            must_not: Vec::new(),
        };
        let analysis = pure_should
            .analyze_leaves(&[
                plan_input(true, 7, 1.0, 2.0),
                plan_input(false, 1, 100.0, 200.0),
                plan_input(true, 3, -4.0, -1.0),
            ])
            .unwrap();
        assert!(analysis.possible);
        assert_eq!(analysis.generator_cost, 10);
        assert_eq!(analysis.generator_leaves, vec![0, 2]);
        assert!(analysis.bounds.lower() <= -4.0);
        assert!(analysis.bounds.upper() >= 2.0);

        let missing_must = CompoundScorerPlan::Boolean {
            should: vec![plan_leaf(0)],
            must: vec![plan_leaf(1)],
            must_not: Vec::new(),
        };
        let analysis = missing_must
            .analyze_leaves(&[
                plan_input(true, 1, 0.0, 10.0),
                plan_input(false, 1, 0.0, 10.0),
            ])
            .unwrap();
        assert!(!analysis.possible);
        assert_eq!(analysis.bounds, ScoreBounds::ZERO);
        assert!(analysis.generator_leaves.is_empty());

        let only_must_not = CompoundScorerPlan::Boolean {
            should: Vec::new(),
            must: Vec::new(),
            must_not: vec![plan_leaf(0)],
        };
        let analysis = only_must_not
            .analyze_leaves(&[plan_input(true, 1, 0.0, 10.0)])
            .unwrap();
        assert!(!analysis.possible);
        assert!(analysis.generator_leaves.is_empty());
    }

    #[test]
    fn staged_plan_analysis_composes_signed_nested_boost_and_unbounded_inputs() {
        let plan = CompoundScorerPlan::Boost {
            positive: Box::new(plan_leaf(0)),
            negative: Box::new(CompoundScorerPlan::Boost {
                positive: Box::new(plan_leaf(1)),
                negative: Box::new(plan_leaf(2)),
                negative_boost: 1.0,
            }),
            negative_boost: 0.5,
        };
        let analysis = plan
            .analyze_leaves(&[
                plan_input(true, 3, 2.0, 3.0),
                plan_input(true, 1, 1.0, 2.0),
                plan_input(true, 1, 4.0, 5.0),
            ])
            .unwrap();
        assert_eq!(analysis.generator_leaves, vec![0]);
        // The nested negative can itself be negative, so subtracting it may
        // increase the outer Boost score.
        assert!(analysis.bounds.lower() <= 1.0);
        assert!(analysis.bounds.upper() >= 5.0);

        let unbounded = CompoundScorerPlan::Boolean {
            should: vec![plan_leaf(0), plan_leaf(1)],
            must: Vec::new(),
            must_not: Vec::new(),
        }
        .analyze_leaves(&[
            CompoundLeafPlanInput::new(true, 1, ScoreBounds::UNBOUNDED),
            plan_input(true, 1, 0.0, 1.0),
        ])
        .unwrap();
        assert_eq!(unbounded.bounds, ScoreBounds::UNBOUNDED);

        assert!(ScoreBounds::try_new(f32::NAN, 1.0).is_err());
        let invalid = [CompoundLeafPlanInput {
            possible: true,
            cost: 1,
            bounds: ScoreBounds {
                lower: 2.0,
                upper: 1.0,
            },
        }];
        assert!(plan_leaf(0).analyze_leaves(&invalid).is_err());
    }

    fn random_staged_plan(
        rng: &mut SmallRng,
        depth: usize,
        next_leaf: &mut usize,
    ) -> CompoundScorerPlan {
        if depth == 0 || rng.random_bool(0.35) {
            let index = *next_leaf;
            *next_leaf += 1;
            return CompoundScorerPlan::Leaf {
                index,
                boost: [0.0, 0.5, 1.0, 2.0][rng.random_range(0..4)],
            };
        }
        match rng.random_range(0..3) {
            0 => CompoundScorerPlan::Boost {
                positive: Box::new(random_staged_plan(rng, depth - 1, next_leaf)),
                negative: Box::new(random_staged_plan(rng, depth - 1, next_leaf)),
                negative_boost: [0.0, 0.5, 1.0, 1.5][rng.random_range(0..4)],
            },
            1 => CompoundScorerPlan::MultiMatch(
                (0..rng.random_range(1..=3))
                    .map(|_| random_staged_plan(rng, depth - 1, next_leaf))
                    .collect(),
            ),
            _ => {
                let must_count = rng.random_range(0..=2);
                let should_count = if must_count == 0 {
                    rng.random_range(1..=3)
                } else {
                    rng.random_range(0..=2)
                };
                let should = (0..should_count)
                    .map(|_| random_staged_plan(rng, depth - 1, next_leaf))
                    .collect();
                let must = (0..must_count)
                    .map(|_| random_staged_plan(rng, depth - 1, next_leaf))
                    .collect();
                let must_not = (0..rng.random_range(0..=2))
                    .map(|_| random_staged_plan(rng, depth - 1, next_leaf))
                    .collect();
                CompoundScorerPlan::Boolean {
                    should,
                    must,
                    must_not,
                }
            }
        }
    }

    #[test]
    fn randomized_staged_plan_bounds_and_generator_cover_exact_matches() {
        for seed in 0..64 {
            let mut rng = SmallRng::seed_from_u64(seed);
            let mut leaf_count = 0;
            let plan = random_staged_plan(&mut rng, 3, &mut leaf_count);
            assert_eq!(plan.leaf_count(), leaf_count, "seed={seed}");
            let inputs = (0..leaf_count)
                .map(|_| {
                    let possible = rng.random_bool(0.8);
                    let lower = rng.random_range(-4..=2) as f32;
                    let upper = rng.random_range(lower as i32..=5) as f32;
                    plan_input(possible, rng.random_range(1..=32), lower, upper)
                })
                .collect::<Vec<_>>();
            let analysis = plan.analyze_leaves(&inputs).unwrap();
            assert!(
                analysis
                    .generator_leaves
                    .windows(2)
                    .all(|pair| pair[0] < pair[1])
            );

            for document in 0..128_u64 {
                let mut leaves = vec![HashMap::new(); leaf_count];
                for (leaf_index, input) in inputs.iter().enumerate() {
                    if input.possible && rng.random_bool(0.5) {
                        let score = rng.random_range(input.bounds.lower()..=input.bounds.upper());
                        leaves[leaf_index].insert(document, score);
                    }
                }
                if let Some(score) = exhaustive_compound_scores(&plan, &leaves).get(&document) {
                    assert!(analysis.possible, "seed={seed}, document={document}");
                    assert!(
                        analysis.bounds.lower() <= *score && *score <= analysis.bounds.upper(),
                        "seed={seed}, document={document}, score={score}, bounds={:?}",
                        analysis.bounds
                    );
                    assert!(
                        analysis
                            .generator_leaves
                            .iter()
                            .any(|leaf| leaves[*leaf].contains_key(&document)),
                        "seed={seed}, document={document}, generators={:?}",
                        analysis.generator_leaves
                    );
                }
            }
        }
    }

    #[test]
    fn randomized_mapped_sources_match_recursive_exhaustive_oracle() {
        let plans = [
            (
                "should_sum",
                CompoundScorerPlan::Boolean {
                    should: (0..4).map(plan_leaf).collect(),
                    must: Vec::new(),
                    must_not: Vec::new(),
                },
            ),
            (
                "multimatch_max",
                CompoundScorerPlan::MultiMatch((0..4).map(plan_leaf).collect()),
            ),
            (
                "must_sum",
                CompoundScorerPlan::Boolean {
                    should: Vec::new(),
                    must: (0..4).map(plan_leaf).collect(),
                    must_not: Vec::new(),
                },
            ),
            (
                "required_optional",
                CompoundScorerPlan::Boolean {
                    should: vec![plan_leaf(1), plan_leaf(2), plan_leaf(3)],
                    must: vec![plan_leaf(0)],
                    must_not: Vec::new(),
                },
            ),
            (
                "signed_boost",
                CompoundScorerPlan::Boost {
                    positive: Box::new(CompoundScorerPlan::MultiMatch(vec![
                        plan_leaf(0),
                        CompoundScorerPlan::Leaf {
                            index: 1,
                            boost: 0.5,
                        },
                    ])),
                    negative: Box::new(CompoundScorerPlan::Boolean {
                        should: vec![plan_leaf(2), plan_leaf(3)],
                        must: Vec::new(),
                        must_not: Vec::new(),
                    }),
                    negative_boost: 1.5,
                },
            ),
            (
                "must_not",
                CompoundScorerPlan::Boolean {
                    should: vec![plan_leaf(1)],
                    must: vec![plan_leaf(0)],
                    must_not: vec![CompoundScorerPlan::MultiMatch(vec![
                        plan_leaf(2),
                        plan_leaf(3),
                    ])],
                },
            ),
        ];

        for seed in 0..12 {
            let mut rng = SmallRng::seed_from_u64(seed);
            let num_rows = rng.random_range(32..=64);
            let mut next_row_address = (seed + 1) << 32;
            let canonical_row_addresses = (0..num_rows)
                .map(|_| {
                    next_row_address += rng.random_range(1..=16);
                    next_row_address
                })
                .collect::<Vec<_>>();
            let mut leaves = vec![HashMap::<u64, f32>::new(); 4];
            for (row_index, row_address) in canonical_row_addresses.iter().enumerate() {
                let mut matched = false;
                for (leaf_index, leaf) in leaves.iter_mut().enumerate() {
                    let is_required_only_canary = row_index < 16 && leaf_index < 2;
                    let is_random_match = row_index >= 16 && rng.random_bool(0.5);
                    if row_index < 8 || is_required_only_canary || is_random_match {
                        let score = if row_index < 8 {
                            2.0
                        } else {
                            rng.random_range(1..=4) as f32 * 0.5
                        };
                        leaf.insert(*row_address, score);
                        matched = true;
                    }
                }
                if !matched {
                    let leaf_index = rng.random_range(0..leaves.len());
                    let score = rng.random_range(1..=4) as f32 * 0.5;
                    leaves[leaf_index].insert(*row_address, score);
                }
            }

            let max_scores = exhaustive_compound_scores(&plans[1].1, &leaves);
            let max_score = max_scores.values().copied().max_by(f32::total_cmp).unwrap();
            assert!(
                max_scores
                    .values()
                    .filter(|score| **score == max_score)
                    .count()
                    >= 8,
                "seed={seed} should retain enough top-score ties to cross every tested limit"
            );
            assert!(
                exhaustive_compound_scores(&plans[4].1, &leaves)
                    .values()
                    .any(|score| *score < 0.0),
                "seed={seed} should exercise signed Boost scores"
            );
            let must_not_scores = exhaustive_compound_scores(&plans[5].1, &leaves);
            assert!(
                canonical_row_addresses[..8]
                    .iter()
                    .all(|row_address| !must_not_scores.contains_key(row_address))
                    && canonical_row_addresses[8..16]
                        .iter()
                        .all(|row_address| must_not_scores.contains_key(row_address)),
                "seed={seed} should exercise both prohibited and retained candidates"
            );

            for (shape, plan) in &plans {
                for limit in [1, 3, 7] {
                    let expected = exhaustive_compound_top_k(plan, &leaves, limit);
                    let mut mapped_leaves = leaves
                        .iter()
                        .map(|leaf| {
                            Some(randomized_mapped_leaf(
                                leaf,
                                &canonical_row_addresses,
                                &mut rng,
                            ))
                        })
                        .collect::<Vec<_>>();
                    let mut scorer = plan.build(&mut mapped_leaves).unwrap();
                    assert!(mapped_leaves.iter().all(Option::is_none));
                    let actual = TopKCollector::new(limit).collect(scorer.as_mut()).unwrap();
                    assert_eq!(actual, expected, "seed={seed} shape={shape} limit={limit}");
                }
            }
        }
    }

    #[test]
    fn pure_should_maxscore_reduces_posting_comparisons() {
        let (children, eager_work) = pure_should_canary_children();
        let mut eager = DisjunctionScorer::try_new(children, DisjunctionScore::Sum).unwrap();
        let eager_results = TopKCollector::new(1).collect(&mut eager).unwrap();
        let eager_comparisons = scorer_advances(&eager_work);

        let (children, optimized_work) = pure_should_canary_children();
        let optimized_results = {
            let mut optimized = should_maxscore(children);
            TopKCollector::new(1).collect(&mut optimized).unwrap()
        };
        let optimized_comparisons = scorer_advances(&optimized_work);

        assert_eq!(eager_results, rows(&[(127, 2.5)]));
        assert_eq!(optimized_results, eager_results);
        assert!(eager_comparisons > 0);
        assert!(
            optimized_comparisons * 5 <= eager_comparisons * 4,
            "pure-SHOULD MAXSCORE should reduce posting candidate probes by at least 20%: \
             optimized={optimized_comparisons} eager={eager_comparisons}"
        );
    }

    #[test]
    fn pure_should_maxscore_matches_randomized_exhaustive_top_k() {
        for seed in 0..8 {
            let mut rng = SmallRng::seed_from_u64(seed);
            let children = (0..6)
                .map(|_| {
                    (0..256)
                        .filter_map(|doc| {
                            if rng.random_bool(0.35) {
                                let score = rng.random_range(1..=16) as f32 * 0.25;
                                Some((doc, score))
                            } else {
                                None
                            }
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();

            for limit in [1, 7, 31, 512] {
                let expected = exhaustive_should_top_k(&children, limit);

                let mut optimized =
                    should_maxscore(children.iter().map(|values| materialized(values)).collect());
                let actual = TopKCollector::new(limit).collect(&mut optimized).unwrap();
                assert_eq!(actual, expected, "seed={seed} limit={limit}");
            }
        }
    }

    #[test]
    fn pure_should_maxscore_confirms_two_phase_children_before_scoring() {
        let (phrase, _, confirmations) = two_phase(&[(1, 100.0)], Vec::new(), Some(10.0));
        let competitive_score = Arc::new(CompetitiveScore::default());
        competitive_score.raise(10.0);
        let results = {
            let mut scorer = should_maxscore(vec![
                materialized(&[(0, 10.0)]),
                phrase,
                materialized(&[(1, 6.0)]),
                materialized(&[(1, 5.0)]),
            ]);
            TopKCollector::with_competitive_score(1, competitive_score)
                .collect(&mut scorer)
                .unwrap()
        };

        assert_eq!(results, rows(&[(1, 11.0)]));
        assert_eq!(confirmations.load(AtomicOrdering::Relaxed), 1);
    }

    #[test]
    fn pure_should_maxscore_preserves_query_score_order_and_terminal_doc() {
        let mut scorer = should_maxscore(vec![
            materialized(&[(u64::MAX, 16_777_216.0)]),
            materialized(&[(u64::MAX, 1.0)]),
            materialized(&[(u64::MAX, 1.0)]),
            materialized(&[]),
        ]);

        assert_eq!(
            TopKCollector::new(1).collect(&mut scorer).unwrap(),
            rows(&[(u64::MAX, 16_777_216.0)])
        );
    }

    #[test]
    fn pure_should_maxscore_keeps_equal_floor_across_bound_ordering() {
        let scores = [
            f32::from_bits(0x4783_798b),
            f32::from_bits(0x4dd3_8b75),
            f32::from_bits(0x48e7_7236),
            f32::from_bits(0x418e_5b26),
            f32::from_bits(0x4241_b1eb),
        ];
        let exact_score = scores
            .into_iter()
            .fold(0.0_f32, |total, score| total + score);
        assert_eq!(exact_score.to_bits(), 0x4dd3_cd8d);

        let mut scorer = should_maxscore(
            scores
                .into_iter()
                .map(|score| materialized(&[(7, score)]))
                .collect(),
        );
        let competitive_score = Arc::new(CompetitiveScore::default());
        competitive_score.raise(exact_score);

        assert_eq!(
            TopKCollector::with_competitive_score(1, competitive_score)
                .collect(&mut scorer)
                .unwrap(),
            rows(&[(7, exact_score)])
        );
    }

    #[test]
    fn pure_should_maxscore_supports_nested_non_negative_children() {
        let nested_dismax = Box::new(
            DisjunctionScorer::try_new(
                vec![
                    materialized(&[(0, 1.0), (1, 5.0)]),
                    materialized(&[(0, 3.0), (2, 4.0)]),
                ],
                DisjunctionScore::Max,
            )
            .unwrap(),
        );
        let nested_boolean = Box::new(
            BooleanScorer::try_new(
                Vec::new(),
                vec![materialized(&[(0, 2.0), (1, 2.0), (2, 2.0)])],
                vec![materialized(&[(1, 0.0)])],
            )
            .unwrap(),
        );
        let results = {
            let mut scorer = BooleanScorer::try_new(
                vec![
                    nested_dismax,
                    nested_boolean,
                    materialized(&[(0, 0.5), (1, 0.5), (2, 0.5)]),
                ],
                Vec::new(),
                Vec::new(),
            )
            .unwrap();
            TopKCollector::new(1).collect(&mut scorer).unwrap()
        };

        assert_eq!(results, rows(&[(2, 6.5)]));
    }

    #[test]
    fn pure_should_maxscore_applies_must_not_before_raising_the_floor() {
        let results = {
            let mut scorer = BooleanScorer::try_new(
                vec![
                    materialized(&[(0, 10.0), (1, 5.0)]),
                    materialized(&[(0, 1.0), (1, 1.0)]),
                    materialized(&[(2, 8.0)]),
                ],
                Vec::new(),
                vec![materialized(&[(0, 1.0)])],
            )
            .unwrap();
            TopKCollector::new(1).collect(&mut scorer).unwrap()
        };

        assert_eq!(results, rows(&[(2, 8.0)]));
    }

    #[test]
    fn pure_should_uses_exact_fallback_for_unsupported_shapes() {
        let signed_results = {
            let signed = Box::new(
                BoostScorer::try_new(
                    materialized(&[(0, 5.0), (1, 1.0)]),
                    materialized(&[(0, 2.0), (1, 4.0)]),
                    1.0,
                )
                .unwrap(),
            );
            let mut scorer = BooleanScorer::try_new(
                vec![
                    signed,
                    materialized(&[(0, 1.0), (1, 1.0)]),
                    materialized(&[(1, 5.0)]),
                ],
                Vec::new(),
                Vec::new(),
            )
            .unwrap();
            TopKCollector::new(2).collect(&mut scorer).unwrap()
        };
        assert_eq!(signed_results, rows(&[(0, 4.0), (1, 3.0)]));

        let unbounded_results = {
            let unbounded = Box::new(UnboundedScorer {
                inner: MaterializedScorer::try_new(rows(&[(0, 1.0), (2, 3.0)])).unwrap(),
            });
            let mut scorer = BooleanScorer::try_new(
                vec![
                    unbounded,
                    materialized(&[(0, 2.0), (1, 2.0)]),
                    materialized(&[(1, 4.0)]),
                ],
                Vec::new(),
                Vec::new(),
            )
            .unwrap();
            TopKCollector::new(3).collect(&mut scorer).unwrap()
        };
        assert_eq!(unbounded_results, rows(&[(1, 6.0), (0, 3.0), (2, 3.0)]));

        {
            let mut scorer = BooleanScorer::try_new(
                vec![materialized(&[(0, 1.0)]), materialized(&[(1, 2.0)])],
                Vec::new(),
                Vec::new(),
            )
            .unwrap();
            assert_eq!(
                TopKCollector::new(2).collect(&mut scorer).unwrap(),
                rows(&[(1, 2.0), (0, 1.0)])
            );
        }

        let large_score = f32::MAX / 2.0;
        {
            let mut scorer = BooleanScorer::try_new(
                vec![
                    materialized(&[(0, large_score)]),
                    materialized(&[(1, large_score)]),
                    materialized(&[(2, large_score)]),
                ],
                Vec::new(),
                Vec::new(),
            )
            .unwrap();
            assert_eq!(
                TopKCollector::new(3).collect(&mut scorer).unwrap(),
                rows(&[(0, large_score), (1, large_score), (2, large_score)])
            );
        }
    }

    #[test]
    fn residual_competitive_score_floor_preserves_ties_and_rounding_bounds() {
        assert_eq!(residual_competitive_score_floor(0.0, 1.0, 2), None);
        assert_eq!(residual_competitive_score_floor(-1.0, 0.0, 2), None);
        assert_eq!(residual_competitive_score_floor(f32::NAN, 0.0, 2), None);
        assert_eq!(
            residual_competitive_score_floor(f32::INFINITY, 0.0, 2),
            None
        );
        assert_eq!(residual_competitive_score_floor(5.0, -0.1, 2), None);
        assert_eq!(residual_competitive_score_floor(5.0, f64::NAN, 2), None);
        assert_eq!(
            residual_competitive_score_floor(5.0, f64::INFINITY, 2),
            None
        );
        assert_eq!(residual_competitive_score_floor(5.0, 1.0, 1), None);

        // Zero sibling upper leaves the total floor unchanged, including subnormals.
        assert_eq!(residual_competitive_score_floor(5.0, 0.0, 2), Some(5.0));
        let min_subnormal = f32::from_bits(1);
        assert_eq!(
            residual_competitive_score_floor(min_subnormal, 0.0, 2),
            Some(min_subnormal)
        );

        // Exact tie with a zero child score must not be pruned.
        assert_eq!(residual_competitive_score_floor(5.0, 5.0, 2), None);
        assert_eq!(residual_competitive_score_floor(5.0, 5.5, 2), None);

        // Two-term exact boundary: strictly below floor cannot tie, floor itself can.
        for (total, other) in [
            (5.0_f32, 2.0_f32),
            (1.0, 0.3),
            (16_777_216.0, 1.0),
            (next_up(1.0), 2.0_f32.powi(-24)),
            (10.0, next_down(10.0)),
        ] {
            let floor = residual_competitive_score_floor(total, f64::from(other), 2)
                .expect("strictly smaller sibling upper should yield a positive residual floor");
            assert!(floor > 0.0 && floor <= total);
            let below = next_down(floor);
            assert!(
                below + other < total,
                "score below residual floor must stay strictly below total: \
                 below={below} other={other} total={total}"
            );
            let exact_at_floor = f64::from(floor) + f64::from(other);
            let rounded_at_floor = exact_at_floor as f32;
            let upper_at_floor = if f64::from(rounded_at_floor) < exact_at_floor {
                next_up(rounded_at_floor)
            } else {
                rounded_at_floor
            };
            assert!(
                upper_at_floor >= total,
                "residual floor should be minimal for the outward sum bound: \
                 floor={floor} other={other} upper={upper_at_floor} total={total}"
            );
        }

        // Multi-term f32 summation order soundness: widened bound refuses to prune
        // when the gap is smaller than the k-term rounding margin, and when positive
        // any score strictly below the residual floor stays below `total` in every order.
        let others = [16_777_216.0_f32, 1.0, 1.0, 1.0];
        let other_sum =
            others.iter().map(|&u| f64::from(u)).sum::<f64>() * (1.0 + 5.0 * f64::EPSILON);
        assert_eq!(
            residual_competitive_score_floor(16_777_224.0_f32, other_sum, 5),
            None
        );
        let total = 16_777_248.0_f32;
        let floor = residual_competitive_score_floor(total, other_sum, 5).unwrap();
        let below = next_down(floor);
        let sum_left_to_right = others.iter().fold(below, |acc, &u| acc + u);
        let sum_small_first = others.iter().rev().fold(below, |acc, &u| acc + u);
        assert!(sum_left_to_right < total);
        assert!(sum_small_first < total);
    }

    #[test]
    fn residual_competitive_score_floor_matches_binary_search() {
        let check = |total: f32, other: f64, num_terms: usize| {
            let factor = score_sum_upper_bound_factor(num_terms);
            let strictly_below = |score| score_sum_upper_bound(score, other, factor) < total;
            let actual = residual_competitive_score_floor(total, other, num_terms);
            if let Some(floor) = actual {
                assert!(
                    floor > 0.0 && floor <= total,
                    "out-of-range floor={floor} for total={total} other={other} num_terms={num_terms}"
                );
                let predecessor = f32::from_bits(floor.to_bits() - 1);
                assert!(
                    strictly_below(predecessor) && !strictly_below(floor),
                    "boundary must be between predecessor={predecessor} and floor={floor} \
                     for total={total} other={other} num_terms={num_terms}"
                );
            } else {
                assert!(
                    !strictly_below(0.0),
                    "missing floor for total={total} other={other} num_terms={num_terms}"
                );
            }

            let expected = if strictly_below(0.0) {
                let mut low = 1;
                let mut high = total.to_bits();
                while low < high {
                    let mid = low + (high - low) / 2;
                    if strictly_below(f32::from_bits(mid)) {
                        low = mid + 1;
                    } else {
                        high = mid;
                    }
                }
                Some(low)
            } else {
                None
            };
            assert_eq!(
                actual.map(f32::to_bits),
                expected,
                "total={total} other={other} num_terms={num_terms}"
            );
        };

        // The inverse estimate rounds up here and down for other=0.3 below.
        check(1.0, 0.2, 2);

        // The inverse estimate cancels to zero here. The first competitive
        // child score is just above half a f64 ULP at the sibling bound.
        let other = f64::from(next_down(1.0));
        assert_eq!(
            residual_competitive_score_floor(1.0, other, 2).map(f32::to_bits),
            Some(0x2480_0001)
        );

        for total in [
            f32::from_bits(1),
            f32::MIN_POSITIVE,
            1.0,
            next_up(1.0),
            f32::MAX,
        ] {
            for num_terms in [2, 3, 5, 64, usize::MAX] {
                let factor = score_sum_upper_bound_factor(num_terms);
                let previous = f64::from(next_down(total));
                for other in [0.0, f64::from(total) * 0.3, previous / factor, f64::MAX] {
                    check(total, other, num_terms);
                }
            }
        }

        let mut rng = SmallRng::seed_from_u64(613);
        for _ in 0..4096 {
            let total = f32::from_bits(rng.random_range(1..=f32::MAX.to_bits()));
            let other = f64::from(total) * rng.random::<f64>();
            check(total, other, rng.random_range(2..=32));
        }
    }

    #[test]
    fn required_conjunction_skips_blocks_and_prunes_lead_without_losing_ties() {
        // 256 docs in blocks of 8:
        // - docs 0..240: dead blocks (lead=1.0, dense=2.0 -> block upper 3.0 < floor 10.0)
        // - docs 240..247: live block (dense block max = 6.0), lead mostly 1.0 (< lead_floor 4.0)
        //   except doc 244 (lead=4.0, dense=6.0 -> exact tie 10.0!) and doc 246 (lead=6.0, dense=6.0 -> 12.0)
        let mut lead_rows = Vec::new();
        let mut dense_rows = Vec::new();
        for doc in 0..256_u64 {
            let dense_score = if (240..248).contains(&doc) { 6.0 } else { 2.0 };
            dense_rows.push((doc, dense_score));
            if doc % 2 == 0 {
                let lead_score = match doc {
                    244 => 4.0,
                    246 => 6.0,
                    _ => 1.0,
                };
                lead_rows.push((doc, lead_score));
            }
        }
        let (dense, dense_work) = instrumented(Box::new(
            MaterializedScorer::try_new(rows(&dense_rows))
                .unwrap()
                .with_block_size(8),
        ));
        let (lead, lead_work) = instrumented(Box::new(
            MaterializedScorer::try_new(rows(&lead_rows))
                .unwrap()
                .with_block_size(8),
        ));
        let mut scorer = RequiredConjunctionScorer::try_new(vec![dense, lead]).unwrap();
        let competitive_score = Arc::new(CompetitiveScore::default());
        competitive_score.raise(10.0);

        let results = TopKCollector::with_competitive_score(5, competitive_score)
            .collect(&mut scorer)
            .unwrap();
        assert_eq!(results, rows(&[(246, 12.0), (244, 10.0)]));

        let dense_advances = dense_work.advances.load(AtomicOrdering::Relaxed);
        let lead_advances = lead_work.advances.load(AtomicOrdering::Relaxed);
        // Dense child must skip both the dead blocks and the lead-pruned docs in [240..248].
        assert!(
            dense_advances <= 6,
            "expected dense child to skip dead blocks and lead-pruned docs, got {dense_advances} advances"
        );
        assert!(
            lead_advances <= 40,
            "expected lead child to skip dead blocks via residual/block bounds, got {lead_advances} advances"
        );
    }

    #[test]
    fn reqopt_pushes_residual_floor_to_required_and_preserves_ties() {
        // Required has 256 docs in blocks of 8; optional global max is 2.0.
        // With floor = 10.0, residual required floor is 8.0, so blocks 0..240
        // (max 3.0) are skipped directly inside `required`, while exact ties at
        // doc 242 (req=8.0 + opt=2.0 == 10.0) and doc 245 (req=10.0 == 10.0) survive.
        let required_rows = (0..256_u64)
            .map(|doc| {
                let score = match doc {
                    242 => 8.0,
                    245 => 10.0,
                    250 => 12.0,
                    _ => 3.0,
                };
                (doc, score)
            })
            .collect::<Vec<_>>();
        let optional_rows = vec![(10, 2.0), (242, 2.0)];

        let (required, required_work) = instrumented(Box::new(
            MaterializedScorer::try_new(rows(&required_rows))
                .unwrap()
                .with_block_size(8),
        ));
        let (optional, _) = instrumented(materialized(&optional_rows));
        let mut scorer = ReqOptScorer::new(required, optional);
        let competitive_score = Arc::new(CompetitiveScore::default());
        competitive_score.raise(10.0);

        let results = TopKCollector::with_competitive_score(5, competitive_score)
            .collect(&mut scorer)
            .unwrap();
        assert_eq!(results, rows(&[(250, 12.0), (242, 10.0), (245, 10.0)]));

        let required_advances = required_work.advances.load(AtomicOrdering::Relaxed);
        assert!(
            required_advances <= 20,
            "residual floor pushdown should skip dead required blocks, got {required_advances} advances"
        );
    }

    #[test]
    fn two_clause_should_maxscore_skips_non_essential_clause_and_keeps_ties() {
        // Dense low-scoring clause spans 1024 docs; sparse high-scoring clause
        // hits once per 128-doc block so eager DisjunctionScorer cannot skip
        // blocks via TopKCollector, while 2-clause ShouldMaxScoreScorer turns
        // the dense clause non-essential after the top-2 heap fills.
        let dense = (0..1024_u64).map(|doc| (doc, 0.5)).collect::<Vec<_>>();
        let mut sparse = vec![(0, 5.0), (1, 5.0)];
        for block in 1..8_u64 {
            let doc = block * 128 + 64;
            let score = match block {
                3 => 4.5, // + 0.5 from dense == exact tie 5.0 under floor 5.0
                6 => 6.0,
                _ => 4.0,
            };
            sparse.push((doc, score));
        }

        let two_clauses = vec![materialized(&dense), materialized(&sparse)];
        assert!(
            ShouldMaxScoreScorer::global_bounds(&two_clauses).is_some(),
            "2-clause non-negative SHOULD must qualify for ShouldMaxScoreScorer"
        );

        let (dense_eager, dense_eager_work) = instrumented(materialized(&dense));
        let (sparse_eager, _) = instrumented(materialized(&sparse));
        let mut eager =
            DisjunctionScorer::try_new(vec![dense_eager, sparse_eager], DisjunctionScore::Sum)
                .unwrap();
        let expected = TopKCollector::new(2).collect(&mut eager).unwrap();

        let (dense_opt, dense_opt_work) = instrumented(materialized(&dense));
        let (sparse_opt, _) = instrumented(materialized(&sparse));
        let mut optimized =
            BooleanScorer::try_new(vec![dense_opt, sparse_opt], Vec::new(), Vec::new()).unwrap();
        let actual = TopKCollector::new(2).collect(&mut optimized).unwrap();

        assert_eq!(actual, expected);
        assert_eq!(actual, rows(&[(832, 6.5), (0, 5.5)]));

        // Exact floor tie preservation: doc 448 scores 4.5 + 0.5 == 5.0.
        let (dense_tie, _) = instrumented(materialized(&dense));
        let (sparse_tie, _) = instrumented(materialized(&sparse));
        let mut tie_scorer =
            BooleanScorer::try_new(vec![dense_tie, sparse_tie], Vec::new(), Vec::new()).unwrap();
        let competitive_score = Arc::new(CompetitiveScore::default());
        competitive_score.raise(5.0);
        let tie_results = TopKCollector::with_competitive_score(4, competitive_score)
            .collect(&mut tie_scorer)
            .unwrap();
        assert_eq!(
            tie_results,
            rows(&[(832, 6.5), (0, 5.5), (1, 5.5), (448, 5.0)])
        );

        let eager_advances = dense_eager_work.advances.load(AtomicOrdering::Relaxed);
        let opt_advances = dense_opt_work.advances.load(AtomicOrdering::Relaxed);
        assert!(
            opt_advances * 5 < eager_advances,
            "2-clause ShouldMaxScoreScorer should cut non-essential probes by >80%: \
             opt={opt_advances} eager={eager_advances}"
        );
    }

    #[test]
    fn required_conjunction_handles_terminal_doc_and_unbounded_children_with_floor() {
        // Terminal u64::MAX must never overflow when pruned or retained under a floor.
        let mut pruned = RequiredConjunctionScorer::try_new(vec![
            materialized(&[(u64::MAX, 1.0)]),
            materialized(&[(u64::MAX, 1.0)]),
        ])
        .unwrap();
        let high_floor = Arc::new(CompetitiveScore::default());
        high_floor.raise(5.0);
        assert!(
            TopKCollector::with_competitive_score(1, high_floor)
                .collect(&mut pruned)
                .unwrap()
                .is_empty()
        );

        let mut retained = RequiredConjunctionScorer::try_new(vec![
            materialized(&[(u64::MAX, 3.0)]),
            materialized(&[(u64::MAX, 2.0)]),
        ])
        .unwrap();
        let tie_floor = Arc::new(CompetitiveScore::default());
        tie_floor.raise(5.0);
        assert_eq!(
            TopKCollector::with_competitive_score(1, tie_floor)
                .collect(&mut retained)
                .unwrap(),
            rows(&[(u64::MAX, 5.0)])
        );

        // Unbounded child disables global residual pushdown and falls back cleanly.
        let unbounded = Box::new(UnboundedScorer {
            inner: MaterializedScorer::try_new(rows(&[(1, 2.0), (2, 8.0)])).unwrap(),
        });
        let bounded = materialized(&[(1, 1.0), (2, 4.0)]);
        let mut mixed = RequiredConjunctionScorer::try_new(vec![unbounded, bounded]).unwrap();
        let floor = Arc::new(CompetitiveScore::default());
        floor.raise(10.0);
        assert_eq!(
            TopKCollector::with_competitive_score(2, floor)
                .collect(&mut mixed)
                .unwrap(),
            rows(&[(2, 12.0)])
        );
    }

    #[test]
    fn nested_reqopt_in_conjunction_reuses_contained_shallow_bounds() {
        // Reproduces an outer ReqOpt clipping a nested ReqOpt's cached shallow
        // range after the inner required scorer advanced and cleared its own
        // shallow state.
        let inner = Box::new(
            BooleanScorer::try_new(
                vec![materialized(&[(2, 1.0), (3, f32::MAX)])],
                vec![materialized(&[(0, 1.0), (1, 1.0), (2, 1.0)])],
                Vec::new(),
            )
            .unwrap(),
        );
        let mut outer = BooleanScorer::try_new(
            vec![materialized(&[(3, 1.0)])],
            vec![materialized(&[(0, 1.0), (1, 1.0), (2, 1.0)]), inner],
            Vec::new(),
        )
        .unwrap();

        let results = TopKCollector::new(1).collect(&mut outer).unwrap();
        assert_eq!(results, rows(&[(2, 3.0)]));
    }

    #[test]
    fn required_conjunction_with_partially_initialized_children_avoids_phantom_match() {
        let first = materialized(&[(1, 1.0)]);
        let mut second = materialized(&[(2, 1.0)]);
        let third = materialized(&[(2, 1.0)]);
        assert_eq!(second.next().unwrap(), Some(2));

        let mut scorer = RequiredConjunctionScorer::try_new(vec![first, second, third]).unwrap();
        scorer.set_min_competitive_score(1.0).unwrap();
        assert_eq!(scorer.next().unwrap(), None);
    }

    #[test]
    fn boolean_singleton_must_and_should_preserve_negative_zero_and_match_cost_validation() {
        let mut singleton_should = BooleanScorer::try_new(
            vec![materialized(&[(0, -0.0), (1, 0.0)])],
            Vec::new(),
            Vec::new(),
        )
        .unwrap();
        assert_eq!(
            TopKCollector::new(1)
                .collect(&mut singleton_should)
                .unwrap(),
            rows(&[(0, 0.0)])
        );

        let mut singleton_must = BooleanScorer::try_new(
            Vec::new(),
            vec![materialized(&[(0, -0.0), (1, 0.0)])],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(
            TopKCollector::new(1).collect(&mut singleton_must).unwrap(),
            rows(&[(0, 0.0)])
        );

        let (invalid_must, _, _) = two_phase(&[(0, 1.0)], vec![0], Some(-1.0));
        let (valid_should, _, _) = two_phase(&[(0, 1.0)], vec![0], Some(1.0));
        assert!(
            BooleanScorer::try_new(vec![valid_should], vec![invalid_must], Vec::new()).is_err()
        );
    }

    #[test]
    fn cross_column_must_with_lagging_or_leaf_does_not_fail_shallow_probe() {
        let mut documents = DocSet::default();
        for doc_id in 0..600_u64 {
            documents.append(doc_id, 10);
        }
        let mut token_docs = HashMap::new();
        token_docs.insert("alpha".to_owned(), 257);
        token_docs.insert("beta".to_owned(), 3);
        let bm25 = Arc::new(MemBM25Scorer::new(600, 6_000, token_docs));

        // `alpha` sits in `head` at doc 2 with block 0 ending at doc 129 (`2..=129`),
        // while `beta` produces doc 0 so the OR leaf aligns at doc 0 first.
        let mut alpha_docs: Vec<u32> = (2..=257).collect();
        alpha_docs.push(512);
        let alpha_freqs = vec![1_u32; alpha_docs.len()];
        let alpha_max = bm25.query_weight("alpha") * 2.2;
        let alpha_blocks = compress_posting_list(
            alpha_docs.len(),
            alpha_docs.iter(),
            alpha_freqs.iter(),
            vec![alpha_max; alpha_docs.len()].into_iter(),
        )
        .unwrap();
        let alpha_posting = PostingIterator::with_query_weight(
            "alpha".to_owned(),
            0,
            0,
            bm25.query_weight("alpha"),
            PostingList::Compressed(CompressedPostingList::new(
                alpha_blocks,
                alpha_max,
                alpha_docs.len() as u32,
                PostingTailCodec::VarintDelta,
                LEGACY_BLOCK_SIZE,
                None,
                None,
            )),
            alpha_docs.len(),
        );

        let beta_docs: Vec<u32> = vec![0, 1, 512];
        let beta_freqs = vec![1_u32; beta_docs.len()];
        let beta_max = bm25.query_weight("beta") * 2.2;
        let beta_blocks = compress_posting_list(
            beta_docs.len(),
            beta_docs.iter(),
            beta_freqs.iter(),
            vec![beta_max; beta_docs.len()].into_iter(),
        )
        .unwrap();
        let beta_posting = PostingIterator::with_query_weight(
            "beta".to_owned(),
            1,
            1,
            bm25.query_weight("beta"),
            PostingList::Compressed(CompressedPostingList::new(
                beta_blocks,
                beta_max,
                beta_docs.len() as u32,
                PostingTailCodec::VarintDelta,
                LEGACY_BLOCK_SIZE,
                None,
                None,
            )),
            beta_docs.len(),
        );

        let params = FtsSearchParams::default();
        let metrics = NoOpMetricsCollector;
        let or_cursor = Box::new(WandCursor::new(
            Operator::Or,
            vec![alpha_posting, beta_posting],
            &documents,
            bm25.clone(),
            &params,
            &metrics,
        ));
        let mapped_or = Box::new(RowAddressScorer::new(
            or_cursor,
            ordered_row_address_projection_for_test((0..600_u64).collect()),
        ));

        // Cheapest lead matches docs 0 and 1 (propagating a positive top-1 floor
        // into the conjunction on doc 1), then jumps directly to doc 512 while
        // `mapped_or` still has `alpha` at head doc 2 whose block ends at 129.
        let lead = materialized(&[(0, 5.0), (1, 5.0), (512, 6.0)]);
        let mut conjunction = RequiredConjunctionScorer::try_new(vec![lead, mapped_or]).unwrap();

        let results = TopKCollector::new(1).collect(&mut conjunction).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].row_id, 512);
        let expected_512: f32 = 6.0
            + (bm25.query_weight("alpha") * bm25.doc_weight(1, 10)
                + bm25.query_weight("beta") * bm25.doc_weight(1, 10));
        assert_eq!(results[0].score.to_bits(), expected_512.to_bits());
    }

    #[test]
    fn checked_score_preserves_finite_bits_and_non_finite_error() {
        for score in [0.0_f32, -0.0_f32, 1.25_f32, f32::MAX] {
            let ok = checked_score(score, "unit test").unwrap();
            assert_eq!(ok.to_bits(), score.to_bits());
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let err = checked_score(bad, "unit test").unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
            assert!(
                err.to_string()
                    .contains(&format!("unit test produced a non-finite FTS score: {bad}")),
                "{err}"
            );
        }
    }
}
