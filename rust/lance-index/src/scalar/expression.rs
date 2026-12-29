// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Split a filter into scalar index searches and a refine expression.
//!
//! [`apply_scalar_indices`] routes a filter in two steps.
//!
//! 1. Planners. The filter's top-level AND is split into conjuncts, and each
//!    [`ScalarIndexPlanner`] from [`IndexInformationProvider::planners`] is
//!    offered all of them. The plan that consumes the most conjuncts wins. A tie
//!    goes to the index name that sorts first.
//! 2. Per-column parsers. The conjuncts the winning plan leaves, or the whole
//!    filter when no planner returns a plan, go to the per-column visitor. It
//!    asks each column's [`MultiQueryParser`] for searches. What no parser
//!    answers becomes the refine expression, which the scan evaluates on rows.
//!
//! The result ANDs the winning plan's search with the searches from step 2.
//! A conjunct that an index evaluates on its own key columns counts as
//! consumed, even when the index cannot seek on it. A filter whose root is an
//! OR or NOT over more than one column skips step 1, so the per-column visitor
//! can combine two column indices. A nested field such as `s.x` counts as its
//! own column. An OR or NOT root over at most one column reaches the planners
//! as one conjunct. Inside an AND, an OR or NOT conjunct reaches the planners
//! whole.
//!
//! The rule reads the filter passed to [`apply_scalar_indices`], after
//! balancing deep AND/OR regions. The dataset scanner
//! optimizes the filter with `Planner::optimize_expr` before calling
//! [`create_filter_plan`], so the root can differ from the one the user wrote.
//! For example, the optimizer turns `NOT (a = 1 AND b = 2)` into an OR over two
//! columns, which skips step 1, and it turns `a IN (1, 2)` into `a = 1 OR a = 2`,
//! which reaches the planners. Aliases around the root do not change the rule.

use std::{
    cmp::{Ordering, Reverse},
    collections::{HashMap, HashSet, VecDeque, hash_map::DefaultHasher, hash_map::Entry},
    hash::{Hash, Hasher},
    ops::Bound,
    sync::Arc,
};

use arrow_array::ArrayRef;
use arrow_schema::{DataType, Field};
use datafusion_common::ScalarValue;
use datafusion_expr::{
    Between, BinaryExpr, Expr, Operator, ReturnFieldArgs, ScalarUDF,
    expr::{InList, Like, ScalarFunction},
    utils::{conjunction, split_conjunction},
};
use lance_derive::async_trait;

use super::{
    AnyQuery, BloomFilterQuery, LabelListQuery, MetricsCollector, SargableQuery, ScalarIndex,
    TextQuery, TokenQuery, eval::EvaluatedIndexExpr, label_list::validate_label_list_data_type,
};
use crate::scalar::inverted::InvertedIndexParams;
use crate::scalar::inverted::query::try_collect_query_tokens;
use lance_core::{Error, Result};
use lance_datafusion_exec::expr::{column_names_in_expr, safe_coerce_scalar};
use lance_select::{IndexExprResult, MaskDomain, NullableIndexExprResult, RowAddrMask};
use roaring::RoaringBitmap;
use tracing::instrument;

mod filter_depth;

use filter_depth::{MAX_FILTER_DEPTH, normalize_filter};

/// Most index searches that `a = b` / `a != b` between two predicates may
/// expand to; see [`visit_predicate_equality`].
const MAX_PREDICATE_EQUALITY_SEARCHES: usize = 64;

/// An indexed expression consists of a scalar index query with a post-scan filter
///
/// When a user wants to filter the data returned by a scan we may be able to use
/// one or more scalar indices to reduce the amount of data we load from the disk.
///
/// For example, if a user provides the filter "x = 7", and we have a scalar index
/// on x, then we can possibly identify the exact row that the user desires with our
/// index.  A full-table scan can then turn into a take operation fetching the rows
/// desired.  This would create an IndexedExpression with a scalar_query but no
/// refine.
///
/// If the user asked for "type = 'dog' && z = 3" and we had a scalar index on the
/// "type" column then we could convert this to an indexed scan for "type='dog'"
/// followed by an in-memory filter for z=3.  This would create an IndexedExpression
/// with both a scalar_query AND a refine.
///
/// Finally, if the user asked for "z = 3" and we do not have a scalar index on the
/// "z" column then we must fallback to an IndexedExpression with no scalar_query and
/// only a refine.
///
/// Two IndexedExpressions can be AND'd together. Each part is AND'd together.
/// Two IndexedExpressions can be OR'd when both have a scalar query. If either side
/// has a refine, the original OR expression refines the union of the index results.
/// An IndexedExpression cannot be negated if it has both a refine and a scalar_query.
///
/// When an operation cannot be performed we fallback to the original expression-only
/// representation
#[derive(Debug, Clone, PartialEq)]
pub struct IndexedExpression {
    /// The portion of the query that can be satisfied by scalar indices
    pub scalar_query: Option<ScalarIndexExpr>,
    /// The portion of the query that cannot be satisfied by scalar indices
    pub refine_expr: Option<Expr>,
}

pub trait ScalarQueryParser: std::fmt::Debug + Send + Sync {
    /// Match positive equality or IN on a projection whose result and index key
    /// have different representations. The parser must validate the projection
    /// and every literal together before returning a search.
    fn visit_projected_equality(
        &self,
        _column: &str,
        _projection: &ScalarFunction,
        _literals: &[Expr],
    ) -> Option<IndexedExpression> {
        None
    }

    /// Visit a between expression
    ///
    /// Returns an IndexedExpression if the index can accelerate between expressions
    fn visit_between(
        &self,
        column: &str,
        low: &Bound<ScalarValue>,
        high: &Bound<ScalarValue>,
    ) -> Option<IndexedExpression>;
    /// Visit an in list expression
    ///
    /// Returns an IndexedExpression if the index can accelerate in list expressions
    fn visit_in_list(&self, column: &str, in_list: &[ScalarValue]) -> Option<IndexedExpression>;
    /// Visit an is bool expression
    ///
    /// Returns an IndexedExpression if the index can accelerate is bool expressions
    fn visit_is_bool(&self, column: &str, value: bool) -> Option<IndexedExpression>;
    /// Visit an is null expression
    ///
    /// Returns an IndexedExpression if the index can accelerate is null expressions
    fn visit_is_null(&self, column: &str) -> Option<IndexedExpression>;
    /// Visit a comparison expression
    ///
    /// Returns an IndexedExpression if the index can accelerate comparison expressions
    fn visit_comparison(
        &self,
        column: &str,
        value: &ScalarValue,
        op: &Operator,
    ) -> Option<IndexedExpression>;
    /// Visit a scalar function expression
    ///
    /// Returns an IndexedExpression if the index can accelerate the given scalar function.
    /// For example, an ngram index can accelerate the contains function.
    fn visit_scalar_function(
        &self,
        column: &str,
        data_type: &DataType,
        func: &ScalarUDF,
        args: &[Expr],
    ) -> Option<IndexedExpression>;

    /// Visit a LIKE expression
    ///
    /// Returns an IndexedExpression if the index can accelerate LIKE expressions.
    /// For prefix patterns (e.g., "foo%"):
    /// - ZoneMaps prune zones based on min/max statistics
    /// - BTrees use range query conversion `[prefix, next_prefix)`
    ///
    /// For patterns with wildcards in the middle (e.g., "foo%bar%"), the leading prefix
    /// can still be used for pruning, with the full pattern as a refine expression.
    ///
    /// # Arguments
    /// * `column` - The column name
    /// * `like` - The full LIKE expression (for constructing refine_expr if needed)
    /// * `pattern` - The LIKE pattern as ScalarValue (e.g., "foo%")
    fn visit_like(
        &self,
        _column: &str,
        _like: &Like,
        _pattern: &ScalarValue,
    ) -> Option<IndexedExpression> {
        None
    }

    /// Visits a potential reference to a column
    ///
    /// This function is a little different from the other visitors.  It is used to test if a potential
    /// column reference is a reference the index handles.
    ///
    /// Most indexes are designed to run on references to the indexed column.  For example, if a query
    /// is "x = 7" and we have a scalar index on "x" then we apply the index to the "x" column reference.
    ///
    /// However, some indexes are designed to run on projections of the indexed column.  For example,
    /// if a query is "json_get_string(json, 'name') = 'books'" and we have a JSON index on the "json" column
    /// then we apply the index to the projection of the "json" column.
    ///
    /// This function is used to test if a potential column reference is a reference the index handles.
    /// The default implementation matches references to the indexed column, including a `get_field` path
    /// to an indexed nested field, but this can be overridden by indexes that handle projections.
    ///
    /// The function is also passed in the data type of the column and should return the data type of the
    /// reference.  Normally this is the same as the input for a direct column reference and possibly something
    /// different for a projection.  E.g. a JSON column (LargeBinary) might be projected to a string or float
    ///
    /// Note: higher logic in the expression parser already limits references to either Expr::Column or Expr::ScalarFunction
    /// where the first argument is an Expr::Column.  If your projection doesn't fit that mold then the
    /// expression parser will need to be modified.
    fn is_valid_reference(&self, func: &Expr, data_type: &DataType) -> Option<DataType> {
        match func {
            Expr::Column(_) => Some(data_type.clone()),
            // Also accept get_field expressions for nested field access
            Expr::ScalarFunction(udf) if udf.name() == "get_field" => Some(data_type.clone()),
            _ => None,
        }
    }
}

/// A [`ScalarIndexPlanner`]'s claim on some conjuncts of a filter.
#[derive(Debug)]
pub struct ScalarIndexPlan<'a> {
    /// The search to run. Set `column` to the index's first key column, which
    /// keys its fragment coverage. The query's `to_expr` must express the
    /// consumed conjuncts, because a recheck evaluates it on rows. Set
    /// `needs_recheck` when the index can return [`SearchResult::AtMost`] or
    /// [`SearchResult::AtLeast`], because some scans decide whether to recheck
    /// rows before the search runs.
    ///
    /// [`SearchResult::AtMost`]: crate::scalar::SearchResult::AtMost
    /// [`SearchResult::AtLeast`]: crate::scalar::SearchResult::AtLeast
    pub search: ScalarIndexSearch,
    /// The conjuncts that `search` answers, borrowed from the slice passed to
    /// [`ScalarIndexPlanner::plan`]. Every other conjunct goes on to the
    /// per-column parsers and then to row evaluation.
    pub consumed: Vec<&'a Expr>,
}

/// Plans a conjunctive filter across the key columns of one index.
///
/// [`apply_scalar_indices`] offers the conjuncts of each filter to every planner
/// before the per-column parsers, and runs the plan that consumes the most. The
/// module docs give the full rule.
///
/// The example builds on [`plan_tuple_predicate`]. Its query carries the key
/// residual, which the index evaluates on the keys it reads. So the planner
/// consumes the key residual too, and the search returns
/// [`SearchResult::Exact`]. The row residual stays unconsumed.
///
/// [`SearchResult::Exact`]: crate::scalar::SearchResult::Exact
/// [`plan_tuple_predicate`]: crate::scalar::tuple::planner::plan_tuple_predicate
///
/// ```
/// use std::any::Any;
/// use std::sync::Arc;
///
/// use arrow_schema::{DataType, Field, Fields};
/// use datafusion_expr::{Expr, col, lit, utils::conjunction};
/// use lance_index::scalar::AnyQuery;
/// use lance_index::scalar::expression::{ScalarIndexPlan, ScalarIndexPlanner, ScalarIndexSearch};
/// use lance_index::scalar::tuple::TupleQuery;
/// use lance_index::scalar::tuple::planner::plan_tuple_predicate;
///
/// #[derive(Debug, PartialEq)]
/// struct KeyQuery {
///     tuples: TupleQuery,
///     key_residual: Vec<Expr>,
/// }
///
/// impl AnyQuery for KeyQuery {
///     fn as_any(&self) -> &dyn Any {
///         self
///     }
///
///     fn format(&self, col: &str) -> String {
///         self.to_expr(col.to_string()).to_string()
///     }
///
///     fn to_expr(&self, col: String) -> Expr {
///         let tuples = self.tuples.to_expr(col);
///         conjunction(std::iter::once(tuples).chain(self.key_residual.iter().cloned())).unwrap()
///     }
///
///     fn dyn_eq(&self, other: &dyn AnyQuery) -> bool {
///         other.as_any().downcast_ref::<Self>() == Some(self)
///     }
/// }
///
/// #[derive(Debug)]
/// struct TuplePlanner {
///     keys: Fields,
/// }
///
/// impl ScalarIndexPlanner for TuplePlanner {
///     fn plan<'a>(&self, conjuncts: &'a [Expr]) -> Option<ScalarIndexPlan<'a>> {
///         let tuple = plan_tuple_predicate(conjuncts, &self.keys)?;
///         let query = KeyQuery {
///             tuples: tuple.query,
///             key_residual: tuple.key_residual.iter().map(|&term| term.clone()).collect(),
///         };
///         Some(ScalarIndexPlan {
///             search: ScalarIndexSearch {
///                 column: self.keys[0].name().clone(),
///                 index_name: "tenant_ts_idx".to_string(),
///                 index_type: "Tuple".to_string(),
///                 query: Arc::new(query),
///                 needs_recheck: false,
///                 fragment_bitmap: None,
///             },
///             consumed: [tuple.consumed, tuple.key_residual].concat(),
///         })
///     }
/// }
///
/// let planner = TuplePlanner {
///     keys: Fields::from(vec![
///         Field::new("tenant", DataType::Int32, true),
///         Field::new("ts", DataType::Int64, true),
///     ]),
/// };
/// let conjuncts = [
///     col("tenant").eq(lit(1)),
///     col("ts").gt(lit(10_i64)),
///     (col("ts") % lit(7_i64)).eq(lit(0_i64)),
///     col("status").eq(lit("a")),
/// ];
/// let plan = planner.plan(&conjuncts).expect("tenant binds the first key");
/// assert_eq!(plan.consumed, vec![&conjuncts[0], &conjuncts[1], &conjuncts[2]]);
/// assert_eq!(
///     plan.search.query.to_expr("tenant".to_string()).to_string(),
///     "tenant = Int32(1) AND ts > Int64(10) AND ts % Int64(7) = Int64(0)"
/// );
/// ```
pub trait ScalarIndexPlanner: std::fmt::Debug + Send + Sync {
    /// Plan `conjuncts`, the terms of a filter's top-level AND.
    ///
    /// Returns None when the index answers none of them.
    fn plan<'a>(&self, conjuncts: &'a [Expr]) -> Option<ScalarIndexPlan<'a>>;
}

/// The search a parser answered with, unless its answer combines several.
fn single_search(answer: &IndexedExpression) -> Option<&ScalarIndexSearch> {
    match &answer.scalar_query {
        Some(ScalarIndexExpr::Query(search)) => Some(search),
        _ => None,
    }
}

// Chooses one answer for a predicate from `queries`, the answers of the index
// segments on a column in registration order.
//
// The first answer wins, unless it needs a recheck and a later index answers
// the whole predicate exactly and covers at least the same fragments. Both
// coverages must be known, so the first answer always wins on a column that
// has coverage for fewer than two indices.
//
// Execution combines all segments with the chosen name, so an index is exact
// only if every one of its segments is. A ZoneMap without a null bitmap makes
// the whole IS NULL lookup inexact, even when a segment with exact null
// positions was registered first. `is_null_lookup` applies that to the first
// answer. Other lookups keep the first answer's own flag, so an exact first
// answer does not visit the later parsers.
fn choose_query(
    fragment_bitmaps: &HashMap<String, Arc<RoaringBitmap>>,
    mut queries: impl Iterator<Item = IndexedExpression>,
    is_null_lookup: bool,
) -> Option<IndexedExpression> {
    let mut first = queries.next()?;
    let Some(ScalarIndexExpr::Query(search)) = &mut first.scalar_query else {
        return Some(first);
    };
    let has_choice = fragment_bitmaps.len() > 1;
    let needs_later_answers = if search.needs_recheck {
        has_choice
    } else {
        is_null_lookup
    };
    if !needs_later_answers {
        return Some(first);
    }
    let later = queries.collect::<Vec<_>>();
    if !search.needs_recheck {
        search.needs_recheck = later
            .iter()
            .filter_map(single_search)
            .any(|segment| segment.index_name == search.index_name && segment.needs_recheck);
    }
    if !search.needs_recheck || !has_choice {
        return Some(first);
    }
    let Some(covered) = fragment_bitmaps.get(&search.index_name) else {
        return Some(first);
    };
    // An answer with a refine expression covers only part of the predicate,
    // so it is not known to beat the first answer.
    let exact = later.iter().position(|answer| {
        single_search(answer).is_some_and(|candidate| {
            candidate.index_name != search.index_name
                && fragment_bitmaps
                    .get(&candidate.index_name)
                    .is_some_and(|fragments| fragments.is_superset(covered))
                && later.iter().all(|other| {
                    single_search(other).is_none_or(|segment| {
                        segment.index_name != candidate.index_name
                            || (!segment.needs_recheck && other.refine_expr.is_none())
                    })
                })
        })
    });
    match exact {
        Some(position) => later.into_iter().nth(position),
        None => Some(first),
    }
}

/// A generic parser that wraps multiple scalar query parsers
///
/// It asks each parser in order and returns the first non-None result, unless
/// a later index is known to be a better choice. See
/// [`Self::set_fragment_bitmap`].
#[derive(Debug)]
pub struct MultiQueryParser {
    parsers: Vec<Box<dyn ScalarQueryParser>>,
    /// The fragments each index covers, keyed by index name. An index without
    /// an entry has unknown coverage.
    fragment_bitmaps: HashMap<String, Arc<RoaringBitmap>>,
}

impl MultiQueryParser {
    /// Create a new MultiQueryParser with a single parser
    pub fn single(parser: Box<dyn ScalarQueryParser>) -> Self {
        Self {
            parsers: vec![parser],
            fragment_bitmaps: HashMap::new(),
        }
    }

    /// Add a new parser to the MultiQueryParser
    pub fn add(&mut self, other: Box<dyn ScalarQueryParser>) {
        self.parsers.push(other);
    }

    /// Record the fragments that the index named `index_name` covers.
    ///
    /// The first parser that answers a predicate wins, unless its answer needs
    /// a recheck and a later index answers the whole predicate exactly and
    /// covers at least the same fragments. An index is exact only if every one
    /// of its segments is. Without coverage for both indices the first answer
    /// wins, so a caller that never sets coverage keeps registration order.
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use datafusion_common::ScalarValue;
    /// use datafusion_expr::Operator;
    /// use lance_index::scalar::expression::{
    ///     MultiQueryParser, SargableQueryParser, ScalarIndexExpr, ScalarQueryParser,
    /// };
    /// use roaring::RoaringBitmap;
    ///
    /// let zone_map = SargableQueryParser::new("x_zonemap".to_string(), "ZoneMap".to_string(), true);
    /// let btree = SargableQueryParser::new("x_btree".to_string(), "BTree".to_string(), false);
    /// let mut parsers = MultiQueryParser::single(Box::new(zone_map));
    /// parsers.add(Box::new(btree));
    ///
    /// let chosen = |parsers: &MultiQueryParser| {
    ///     let answer = parsers.visit_comparison("x", &ScalarValue::Int32(Some(7)), &Operator::Eq);
    ///     match answer.and_then(|answer| answer.scalar_query) {
    ///         Some(ScalarIndexExpr::Query(search)) => search.index_name,
    ///         _ => unreachable!("both parsers answer an equality with one search"),
    ///     }
    /// };
    /// assert_eq!(chosen(&parsers), "x_zonemap");
    ///
    /// let fragments = Arc::new(RoaringBitmap::from_iter([0_u32, 1]));
    /// parsers.set_fragment_bitmap("x_zonemap", fragments.clone());
    /// parsers.set_fragment_bitmap("x_btree", fragments);
    /// assert_eq!(chosen(&parsers), "x_btree");
    /// ```
    pub fn set_fragment_bitmap(
        &mut self,
        index_name: impl Into<String>,
        fragment_bitmap: Arc<RoaringBitmap>,
    ) {
        self.fragment_bitmaps
            .insert(index_name.into(), fragment_bitmap);
    }

    /// Collect every underlying parser whose `is_valid_reference` accepts `expr`.
    ///
    /// Reference validation ("does this index handle this column / JSON path?")
    /// and capability matching ("can this index serve this query shape?") are
    /// two distinct decisions.  `is_valid_reference` only sees the column
    /// reference, not the operator, so it cannot answer the second question.
    /// Committing to the first accepting parser here would, for example, route
    /// `x > 7` to a bloom filter (which only serves equality) even though a
    /// btree on the same column could accelerate the range.
    ///
    /// We therefore keep *all* parsers that accept the reference and defer the
    /// capability decision to the `visit_*` calls on the returned
    /// [`MultiQueryParserView`], which choose among the candidates as
    /// [`Self::set_fragment_bitmap`] describes.
    ///
    /// All parsers that accept the same reference describe the same underlying
    /// value, so they agree on its data type; we report the first one.
    pub fn select(
        &self,
        expr: &Expr,
        data_type: &DataType,
    ) -> Option<(MultiQueryParserView<'_>, DataType)> {
        let mut parsers = Vec::new();
        let mut reference_type = None;
        for parser in &self.parsers {
            if let Some(dt) = parser.is_valid_reference(expr, data_type) {
                reference_type.get_or_insert(dt);
                parsers.push(parser.as_ref());
            }
        }
        reference_type.map(|dt| {
            let view = MultiQueryParserView {
                parsers,
                fragment_bitmaps: &self.fragment_bitmaps,
            };
            (view, dt)
        })
    }
}

/// A borrowed view over the subset of a [`MultiQueryParser`]'s parsers whose
/// `is_valid_reference` accepted a particular column reference.
///
/// It behaves exactly like the parent [`MultiQueryParser`]: every `visit_*`
/// method fans out to its parsers and chooses among their answers the same
/// way. It operates on a borrowed subset rather than owning the parsers.  Selecting
/// the reference-valid subset up front, then deferring the capability decision
/// to the `visit_*` calls, lets a column carrying several indexes (e.g. a bloom
/// filter that only serves equality alongside a btree that serves ranges) pick
/// the right index per query instead of being locked to whichever parser was
/// registered first.
#[derive(Debug)]
pub struct MultiQueryParserView<'a> {
    parsers: Vec<&'a dyn ScalarQueryParser>,
    fragment_bitmaps: &'a HashMap<String, Arc<RoaringBitmap>>,
}

impl MultiQueryParserView<'_> {
    fn visit_is_null_for_type(
        &self,
        column: &str,
        data_type: &DataType,
    ) -> Option<IndexedExpression> {
        let mut label_list_valid = None;
        let queries = self
            .parsers
            .iter()
            .filter_map(|parser| parser.visit_is_null(column))
            .filter(|indexed| {
                let is_label_list = matches!(
                    indexed.scalar_query.as_ref(),
                    Some(ScalarIndexExpr::Query(search))
                        if search.query.as_any().is::<LabelListQuery>()
                );
                !is_label_list
                    || *label_list_valid
                        .get_or_insert_with(|| validate_label_list_data_type(data_type).is_ok())
            });
        choose_query(self.fragment_bitmaps, queries, true)
    }
}

impl ScalarQueryParser for MultiQueryParserView<'_> {
    fn visit_between(
        &self,
        column: &str,
        low: &Bound<ScalarValue>,
        high: &Bound<ScalarValue>,
    ) -> Option<IndexedExpression> {
        let queries = self
            .parsers
            .iter()
            .filter_map(|parser| parser.visit_between(column, low, high));
        choose_query(self.fragment_bitmaps, queries, false)
    }
    fn visit_in_list(&self, column: &str, in_list: &[ScalarValue]) -> Option<IndexedExpression> {
        let queries = self
            .parsers
            .iter()
            .filter_map(|parser| parser.visit_in_list(column, in_list));
        choose_query(self.fragment_bitmaps, queries, false)
    }
    fn visit_is_bool(&self, column: &str, value: bool) -> Option<IndexedExpression> {
        let queries = self
            .parsers
            .iter()
            .filter_map(|parser| parser.visit_is_bool(column, value));
        choose_query(self.fragment_bitmaps, queries, false)
    }
    fn visit_is_null(&self, column: &str) -> Option<IndexedExpression> {
        let queries = self
            .parsers
            .iter()
            .filter_map(|parser| parser.visit_is_null(column));
        choose_query(self.fragment_bitmaps, queries, true)
    }
    fn visit_comparison(
        &self,
        column: &str,
        value: &ScalarValue,
        op: &Operator,
    ) -> Option<IndexedExpression> {
        let queries = self
            .parsers
            .iter()
            .filter_map(|parser| parser.visit_comparison(column, value, op));
        choose_query(self.fragment_bitmaps, queries, false)
    }
    fn visit_scalar_function(
        &self,
        column: &str,
        data_type: &DataType,
        func: &ScalarUDF,
        args: &[Expr],
    ) -> Option<IndexedExpression> {
        let queries = self
            .parsers
            .iter()
            .filter_map(|parser| parser.visit_scalar_function(column, data_type, func, args));
        choose_query(self.fragment_bitmaps, queries, false)
    }
    fn visit_like(
        &self,
        column: &str,
        like: &Like,
        pattern: &ScalarValue,
    ) -> Option<IndexedExpression> {
        let queries = self
            .parsers
            .iter()
            .filter_map(|parser| parser.visit_like(column, like, pattern));
        choose_query(self.fragment_bitmaps, queries, false)
    }
}

impl ScalarQueryParser for MultiQueryParser {
    fn visit_projected_equality(
        &self,
        column: &str,
        projection: &ScalarFunction,
        literals: &[Expr],
    ) -> Option<IndexedExpression> {
        let queries = self
            .parsers
            .iter()
            .filter_map(|parser| parser.visit_projected_equality(column, projection, literals));
        choose_query(&self.fragment_bitmaps, queries, false)
    }

    fn visit_between(
        &self,
        column: &str,
        low: &Bound<ScalarValue>,
        high: &Bound<ScalarValue>,
    ) -> Option<IndexedExpression> {
        let queries = self
            .parsers
            .iter()
            .filter_map(|parser| parser.visit_between(column, low, high));
        choose_query(&self.fragment_bitmaps, queries, false)
    }
    fn visit_in_list(&self, column: &str, in_list: &[ScalarValue]) -> Option<IndexedExpression> {
        let queries = self
            .parsers
            .iter()
            .filter_map(|parser| parser.visit_in_list(column, in_list));
        choose_query(&self.fragment_bitmaps, queries, false)
    }
    fn visit_is_bool(&self, column: &str, value: bool) -> Option<IndexedExpression> {
        let queries = self
            .parsers
            .iter()
            .filter_map(|parser| parser.visit_is_bool(column, value));
        choose_query(&self.fragment_bitmaps, queries, false)
    }
    fn visit_is_null(&self, column: &str) -> Option<IndexedExpression> {
        let queries = self
            .parsers
            .iter()
            .filter_map(|parser| parser.visit_is_null(column));
        choose_query(&self.fragment_bitmaps, queries, true)
    }
    fn visit_comparison(
        &self,
        column: &str,
        value: &ScalarValue,
        op: &Operator,
    ) -> Option<IndexedExpression> {
        let queries = self
            .parsers
            .iter()
            .filter_map(|parser| parser.visit_comparison(column, value, op));
        choose_query(&self.fragment_bitmaps, queries, false)
    }
    fn visit_scalar_function(
        &self,
        column: &str,
        data_type: &DataType,
        func: &ScalarUDF,
        args: &[Expr],
    ) -> Option<IndexedExpression> {
        let queries = self
            .parsers
            .iter()
            .filter_map(|parser| parser.visit_scalar_function(column, data_type, func, args));
        choose_query(&self.fragment_bitmaps, queries, false)
    }
    fn visit_like(
        &self,
        column: &str,
        like: &Like,
        pattern: &ScalarValue,
    ) -> Option<IndexedExpression> {
        let queries = self
            .parsers
            .iter()
            .filter_map(|parser| parser.visit_like(column, like, pattern));
        choose_query(&self.fragment_bitmaps, queries, false)
    }
    /// TODO(low-priority): This is maybe not quite right.  We should filter down the list of parsers based
    /// on those that consider the reference valid.  Instead what we are doing is checking all parsers if any one
    /// parser considers the reference valid.
    ///
    /// This will be a problem if the user creates two indexes (e.g. btree and json) on the same column and those two
    /// indexes have different reference schemes.
    fn is_valid_reference(&self, func: &Expr, data_type: &DataType) -> Option<DataType> {
        self.parsers
            .iter()
            .find_map(|parser| parser.is_valid_reference(func, data_type))
    }
}

/// A parser for indices that handle SARGable queries
#[derive(Debug)]
pub struct SargableQueryParser {
    index_name: String,
    index_type: String,
    needs_recheck: bool,
    /// Whether IS NULL queries need post-filter rechecking. May be false even
    /// when `needs_recheck` is true for indexes that track exact null positions
    /// (e.g. zone maps with a null bitmap).
    is_null_needs_recheck: bool,
    supports_like_prefix: bool,
}

impl SargableQueryParser {
    pub fn new(index_name: String, index_type: String, needs_recheck: bool) -> Self {
        Self {
            index_name,
            index_type,
            needs_recheck,
            is_null_needs_recheck: needs_recheck,
            supports_like_prefix: true,
        }
    }

    /// Bitmap (and similar) indexes cannot answer prefix queries; disabling
    /// `LikePrefix` emission makes `LIKE`/`starts_with` predicates fall back to
    /// ordinary filtering instead of failing at search time.
    pub fn without_like_prefix(mut self) -> Self {
        self.supports_like_prefix = false;
        self
    }

    /// Mark IS NULL as exact so that IS NOT NULL can be served by the index
    /// without a post-filter. Use this when the index tracks null row addresses
    /// precisely (e.g. a zone map with a null bitmap).
    pub fn with_exact_null_tracking(mut self) -> Self {
        self.is_null_needs_recheck = false;
        self
    }
}

fn in_list_array(values: &[ScalarValue]) -> Option<ArrayRef> {
    let (first, rest) = values.split_first()?;
    let data_type = first.data_type();
    // iter_to_array takes metadata such as decimal scale from the first value.
    if rest.iter().any(|value| value.data_type() != data_type) {
        return None;
    }
    ScalarValue::iter_to_array(values.iter().cloned()).ok()
}

impl ScalarQueryParser for SargableQueryParser {
    fn visit_between(
        &self,
        column: &str,
        low: &Bound<ScalarValue>,
        high: &Bound<ScalarValue>,
    ) -> Option<IndexedExpression> {
        if let Bound::Included(val) | Bound::Excluded(val) = low
            && val.is_null()
        {
            return None;
        }
        if let Bound::Included(val) | Bound::Excluded(val) = high
            && val.is_null()
        {
            return None;
        }
        let query = SargableQuery::Range(low.clone(), high.clone());
        Some(IndexedExpression::index_query_with_recheck(
            column.to_string(),
            self.index_name.clone(),
            self.index_type.clone(),
            Arc::new(query),
            self.needs_recheck,
        ))
    }

    fn visit_in_list(&self, column: &str, in_list: &[ScalarValue]) -> Option<IndexedExpression> {
        if in_list.iter().any(|val| val.is_null()) {
            return None;
        }
        let query = SargableQuery::IsIn(in_list_array(in_list)?);
        Some(IndexedExpression::index_query_with_recheck(
            column.to_string(),
            self.index_name.clone(),
            self.index_type.clone(),
            Arc::new(query),
            self.needs_recheck,
        ))
    }

    fn visit_is_bool(&self, column: &str, value: bool) -> Option<IndexedExpression> {
        Some(IndexedExpression::index_query_with_recheck(
            column.to_string(),
            self.index_name.clone(),
            self.index_type.clone(),
            Arc::new(SargableQuery::Equals(ScalarValue::Boolean(Some(value)))),
            self.needs_recheck,
        ))
    }

    fn visit_is_null(&self, column: &str) -> Option<IndexedExpression> {
        Some(IndexedExpression::index_query_with_recheck(
            column.to_string(),
            self.index_name.clone(),
            self.index_type.clone(),
            Arc::new(SargableQuery::IsNull()),
            self.is_null_needs_recheck,
        ))
    }

    fn visit_comparison(
        &self,
        column: &str,
        value: &ScalarValue,
        op: &Operator,
    ) -> Option<IndexedExpression> {
        if value.is_null() {
            return None;
        }
        let query = match op {
            Operator::Lt => SargableQuery::Range(Bound::Unbounded, Bound::Excluded(value.clone())),
            Operator::LtEq => {
                SargableQuery::Range(Bound::Unbounded, Bound::Included(value.clone()))
            }
            Operator::Gt => SargableQuery::Range(Bound::Excluded(value.clone()), Bound::Unbounded),
            Operator::GtEq => {
                SargableQuery::Range(Bound::Included(value.clone()), Bound::Unbounded)
            }
            Operator::Eq => SargableQuery::Equals(value.clone()),
            // This will be negated by the caller
            Operator::NotEq => SargableQuery::Equals(value.clone()),
            _ => unreachable!(),
        };
        Some(IndexedExpression::index_query_with_recheck(
            column.to_string(),
            self.index_name.clone(),
            self.index_type.clone(),
            Arc::new(query),
            self.needs_recheck,
        ))
    }

    fn visit_scalar_function(
        &self,
        column: &str,
        _data_type: &DataType,
        func: &ScalarUDF,
        args: &[Expr],
    ) -> Option<IndexedExpression> {
        // Handle starts_with(col, 'prefix') -> convert to LikePrefix query
        if func.name() == "starts_with" && args.len() == 2 {
            // Indexes that cannot answer prefix queries (e.g. bitmap) fall back to
            // ordinary filtering rather than emitting a query they would reject.
            if !self.supports_like_prefix {
                return None;
            }
            // Extract the prefix from the second argument
            let prefix = match &args[1] {
                Expr::Literal(ScalarValue::Utf8(Some(s)), _) => ScalarValue::Utf8(Some(s.clone())),
                Expr::Literal(ScalarValue::LargeUtf8(Some(s)), _) => {
                    ScalarValue::LargeUtf8(Some(s.clone()))
                }
                // Lance stores `Utf8View` columns as `Utf8` (normalized at write time), so a
                // `Utf8View` literal is normalized to `Utf8` to match the indexed data: the
                // BTree compares the query bound against `Utf8` page statistics at the Arrow
                // level, which rejects a `Utf8View` bound.
                Expr::Literal(ScalarValue::Utf8View(Some(s)), _) => {
                    ScalarValue::Utf8(Some(s.clone()))
                }
                _ => return None,
            };

            let query = SargableQuery::LikePrefix(prefix);
            return Some(IndexedExpression::index_query_with_recheck(
                column.to_string(),
                self.index_name.clone(),
                self.index_type.clone(),
                Arc::new(query),
                self.needs_recheck,
            ));
        }

        None
    }

    fn visit_like(
        &self,
        column: &str,
        like: &Like,
        pattern: &ScalarValue,
    ) -> Option<IndexedExpression> {
        // Case-insensitive LIKE (ILIKE) cannot be efficiently pruned with zone maps
        if like.case_insensitive {
            return None;
        }

        // Indexes that cannot answer prefix queries (e.g. bitmap) fall back to
        // ordinary filtering rather than emitting a query they would reject.
        if !self.supports_like_prefix {
            return None;
        }

        // Extract the pattern string
        let pattern_str = match pattern {
            ScalarValue::Utf8(Some(s))
            | ScalarValue::LargeUtf8(Some(s))
            | ScalarValue::Utf8View(Some(s)) => s.as_str(),
            _ => return None,
        };

        // Try to extract a prefix from the LIKE pattern
        let (prefix, needs_refine) = extract_like_leading_prefix(pattern_str, like.escape_char)?;

        // Create the prefix ScalarValue with the same type as the pattern. `Utf8View` is
        // normalized to `Utf8` because Lance stores `Utf8View` columns as `Utf8`, and the
        // downstream BTree compares the query bound against `Utf8` page statistics at the
        // Arrow level (a `Utf8View` bound would fail that comparison).
        let prefix_value = match pattern {
            ScalarValue::Utf8(_) | ScalarValue::Utf8View(_) => ScalarValue::Utf8(Some(prefix)),
            ScalarValue::LargeUtf8(_) => ScalarValue::LargeUtf8(Some(prefix)),
            _ => return None,
        };

        let query = SargableQuery::LikePrefix(prefix_value);
        let scalar_query = Some(ScalarIndexExpr::Query(ScalarIndexSearch {
            column: column.to_string(),
            index_name: self.index_name.clone(),
            index_type: self.index_type.clone(),
            query: Arc::new(query),
            needs_recheck: self.needs_recheck,
            fragment_bitmap: None,
        }));

        // If the pattern has wildcards beyond simple prefix, add refine expression
        let refine_expr = if needs_refine {
            Some(Expr::Like(like.clone()))
        } else {
            None
        };

        Some(IndexedExpression {
            scalar_query,
            refine_expr,
        })
    }
}

/// Extract the leading literal prefix from a LIKE pattern.
///
/// Returns `Some((prefix, needs_refine))` where:
/// - `prefix` is the leading literal portion before any wildcards
/// - `needs_refine` is true if the pattern has wildcards beyond a simple trailing `%`
///
/// Returns `None` if the pattern starts with a wildcard (no leading literal), has
/// no unescaped wildcard, or uses an escape character other than backslash.
///
/// Examples:
/// - "foo%" -> Some(("foo", false)) - pure prefix, no recheck needed
/// - "foo%bar%" -> Some(("foo", true)) - can use prefix for pruning, needs recheck
/// - "foo_bar%" -> Some(("foo", true)) - _ is a wildcard, needs recheck
/// - "foo\%bar%" with escape '\' -> Some(("foo%bar", false)) - escaped %, pure prefix
/// - "%foo" -> None - starts with wildcard, cannot prune
/// - "foo" -> None - no wildcard at all, use equality instead
/// - "a\b%" -> Some(("ab", false)) - an escape consumes any character
fn extract_like_leading_prefix(pattern: &str, escape_char: Option<char>) -> Option<(String, bool)> {
    // DataFusion's starts_with simplification escapes special characters with backslash
    // but doesn't set escape_char, so backslash is the default escape. It is also the
    // only escape the executor defines: DataFusion's physical planner rejects any other
    // ESCAPE character, so decline here rather than answer a query the executor
    // refuses (an index query would replace the predicate and skip that rejection).
    // Pattern: starts_with(col, 'test_ns$') -> col LIKE 'test\_ns$%' (escape_char: None)
    let esc = match escape_char {
        None | Some('\\') => '\\',
        Some(_) => return None,
    };

    let chars: Vec<char> = pattern.chars().collect();
    let len = chars.len();

    // Single left-to-right pass. An escape consumes whatever follows it, matching
    // arrow's LIKE kernel ("\x" matches a literal x for any x), so wildcard detection
    // and prefix extraction must share this tokenization: judging a wildcard by its
    // neighbours alone misreads runs of escapes such as "\\\%".
    let mut prefix = String::new();
    let mut i = 0;
    let mut first_wildcard = None;
    while i < len {
        let c = chars[i];
        if c == esc && i + 1 < len {
            prefix.push(chars[i + 1]);
            i += 2;
            continue;
        }
        if c == '%' || c == '_' {
            first_wildcard = Some(i);
            break;
        }
        prefix.push(c);
        i += 1;
    }

    // No unescaped wildcard: the pattern is an exact literal, use equality instead.
    let wildcard_at = first_wildcard?;
    // Starts with a wildcard: nothing to prune on.
    if prefix.is_empty() {
        return None;
    }

    // "prefix%" is a pure prefix match; anything after the first wildcard, or a `_`
    // wildcard, needs the original predicate re-applied.
    let needs_refine = !(chars[wildcard_at] == '%' && wildcard_at + 1 == len);

    Some((prefix, needs_refine))
}

/// A parser for bloom filter indices that only support equals, is_null, and is_in operations
#[derive(Debug)]
pub struct BloomFilterQueryParser {
    index_name: String,
    index_type: String,
    needs_recheck: bool,
}

impl BloomFilterQueryParser {
    pub fn new(index_name: String, index_type: String, needs_recheck: bool) -> Self {
        Self {
            index_name,
            index_type,
            needs_recheck,
        }
    }
}

impl ScalarQueryParser for BloomFilterQueryParser {
    fn visit_between(
        &self,
        _: &str,
        _: &Bound<ScalarValue>,
        _: &Bound<ScalarValue>,
    ) -> Option<IndexedExpression> {
        // Bloom filters don't support range queries
        None
    }

    fn visit_in_list(&self, column: &str, in_list: &[ScalarValue]) -> Option<IndexedExpression> {
        let query = BloomFilterQuery::IsIn(in_list_array(in_list)?);
        Some(IndexedExpression::index_query_with_recheck(
            column.to_string(),
            self.index_name.clone(),
            self.index_type.clone(),
            Arc::new(query),
            self.needs_recheck,
        ))
    }

    fn visit_is_bool(&self, column: &str, value: bool) -> Option<IndexedExpression> {
        Some(IndexedExpression::index_query_with_recheck(
            column.to_string(),
            self.index_name.clone(),
            self.index_type.clone(),
            Arc::new(BloomFilterQuery::Equals(ScalarValue::Boolean(Some(value)))),
            self.needs_recheck,
        ))
    }

    fn visit_is_null(&self, column: &str) -> Option<IndexedExpression> {
        Some(IndexedExpression::index_query_with_recheck(
            column.to_string(),
            self.index_name.clone(),
            self.index_type.clone(),
            Arc::new(BloomFilterQuery::IsNull()),
            self.needs_recheck,
        ))
    }

    fn visit_comparison(
        &self,
        column: &str,
        value: &ScalarValue,
        op: &Operator,
    ) -> Option<IndexedExpression> {
        let query = match op {
            // Bloom filters only support equality comparisons
            Operator::Eq => BloomFilterQuery::Equals(value.clone()),
            // This will be negated by the caller
            Operator::NotEq => BloomFilterQuery::Equals(value.clone()),
            // Bloom filters don't support range operations
            _ => return None,
        };
        Some(IndexedExpression::index_query_with_recheck(
            column.to_string(),
            self.index_name.clone(),
            self.index_type.clone(),
            Arc::new(query),
            self.needs_recheck,
        ))
    }

    fn visit_scalar_function(
        &self,
        _: &str,
        _: &DataType,
        _: &ScalarUDF,
        _: &[Expr],
    ) -> Option<IndexedExpression> {
        // Bloom filters don't support scalar functions
        None
    }
}

/// A parser for indices that handle label list queries
#[derive(Debug)]
pub struct LabelListQueryParser {
    index_name: String,
    index_type: String,
}

impl LabelListQueryParser {
    pub fn new(index_name: String, index_type: String) -> Self {
        Self {
            index_name,
            index_type,
        }
    }
}

impl ScalarQueryParser for LabelListQueryParser {
    fn visit_between(
        &self,
        _: &str,
        _: &Bound<ScalarValue>,
        _: &Bound<ScalarValue>,
    ) -> Option<IndexedExpression> {
        None
    }

    fn visit_in_list(&self, _: &str, _: &[ScalarValue]) -> Option<IndexedExpression> {
        None
    }

    fn visit_is_bool(&self, _: &str, _: bool) -> Option<IndexedExpression> {
        None
    }

    fn visit_is_null(&self, column: &str) -> Option<IndexedExpression> {
        Some(IndexedExpression::index_query(
            column.to_string(),
            self.index_name.clone(),
            self.index_type.clone(),
            Arc::new(LabelListQuery::IsNull),
        ))
    }

    fn visit_comparison(
        &self,
        _: &str,
        _: &ScalarValue,
        _: &Operator,
    ) -> Option<IndexedExpression> {
        None
    }

    fn visit_scalar_function(
        &self,
        column: &str,
        data_type: &DataType,
        func: &ScalarUDF,
        args: &[Expr],
    ) -> Option<IndexedExpression> {
        if args.len() != 2 {
            return None;
        }
        // LABEL_LIST stores unnested items as bitmap keys. Nested items cannot be
        // ordered by the bitmap lookup, so legacy indexes must fall back to a scan.
        if validate_label_list_data_type(data_type).is_err() {
            return None;
        }
        // DataFusion normalizes array_contains to array_has
        if func.name() == "array_has" {
            let inner_type = match data_type {
                DataType::List(field) | DataType::LargeList(field) => field.data_type(),
                _ => return None,
            };
            let scalar = maybe_scalar(&args[1], inner_type)?;
            // array_has(..., NULL) returns no matches in datafusion, but the index would
            // match rows containing NULL. Fallback to match datafusion behavior.
            if scalar.is_null() {
                return None;
            }
            let query = LabelListQuery::HasAnyLabel(vec![scalar]);
            return Some(IndexedExpression::index_query(
                column.to_string(),
                self.index_name.clone(),
                self.index_type.clone(),
                Arc::new(query),
            ));
        }

        let label_list = maybe_scalar(&args[1], data_type)?;
        let list_values = match label_list {
            ScalarValue::List(list_arr) => list_arr.values().clone(),
            ScalarValue::LargeList(list_arr) => list_arr.values().clone(),
            _ => return None,
        };
        if list_values.is_empty() {
            return None;
        }
        let mut scalars = Vec::with_capacity(list_values.len());
        for idx in 0..list_values.len() {
            scalars.push(ScalarValue::try_from_array(list_values.as_ref(), idx).ok()?);
        }
        // Coercing the literal to the column's item type turns an item that does not
        // fit into NULL, which the index would match against NULL items.
        if scalars.iter().any(ScalarValue::is_null) {
            return None;
        }
        if func.name() == "array_has_all" {
            let query = LabelListQuery::HasAllLabels(scalars);
            Some(IndexedExpression::index_query(
                column.to_string(),
                self.index_name.clone(),
                self.index_type.clone(),
                Arc::new(query),
            ))
        } else if func.name() == "array_has_any" {
            let query = LabelListQuery::HasAnyLabel(scalars);
            Some(IndexedExpression::index_query(
                column.to_string(),
                self.index_name.clone(),
                self.index_type.clone(),
                Arc::new(query),
            ))
        } else {
            None
        }
    }
}

/// How an index can answer a particular substring pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ContainsQuerySupport {
    /// The index returns exact matches for this pattern.
    Exact,
    /// The index returns candidates that must be rechecked against source values.
    NeedsRecheck,
    /// The index cannot produce a sound candidate set for this pattern.
    Unsupported,
}

/// A parser for indices that handle string `contains` queries, and -- when
/// `supports_regex` is set -- `regexp_like` / `regexp_match` queries.
#[derive(Debug, Clone)]
pub struct TextQueryParser {
    index_name: String,
    index_type: String,
    needs_recheck: bool,
    supports_regex: bool,
    /// The shortest `contains` pattern (in characters, not bytes) the index can
    /// say anything useful about.  Shorter patterns bypass the index entirely so
    /// they are answered by a full scan.  Use 0 for indices with no such limit.
    min_contains_chars: usize,
    contains_query_support: Option<fn(&str) -> ContainsQuerySupport>,
}

impl TextQueryParser {
    pub fn new(
        index_name: String,
        index_type: String,
        needs_recheck: bool,
        supports_regex: bool,
        min_contains_chars: usize,
    ) -> Self {
        Self {
            index_name,
            index_type,
            needs_recheck,
            supports_regex,
            min_contains_chars,
            contains_query_support: None,
        }
    }

    /// Override exactness or bypass the index according to its representation of a pattern.
    pub(crate) fn with_contains_query_support(
        mut self,
        support: fn(&str) -> ContainsQuerySupport,
    ) -> Self {
        self.contains_query_support = Some(support);
        self
    }
}

impl ScalarQueryParser for TextQueryParser {
    fn visit_between(
        &self,
        _: &str,
        _: &Bound<ScalarValue>,
        _: &Bound<ScalarValue>,
    ) -> Option<IndexedExpression> {
        None
    }

    fn visit_in_list(&self, _: &str, _: &[ScalarValue]) -> Option<IndexedExpression> {
        None
    }

    fn visit_is_bool(&self, _: &str, _: bool) -> Option<IndexedExpression> {
        None
    }

    fn visit_is_null(&self, _: &str) -> Option<IndexedExpression> {
        None
    }

    fn visit_comparison(
        &self,
        _: &str,
        _: &ScalarValue,
        _: &Operator,
    ) -> Option<IndexedExpression> {
        None
    }

    fn visit_scalar_function(
        &self,
        column: &str,
        data_type: &DataType,
        func: &ScalarUDF,
        args: &[Expr],
    ) -> Option<IndexedExpression> {
        // The first argument is the indexed column; the second is the substring
        // / pattern. `contains` takes exactly two arguments; the regex functions
        // optionally take a third flags argument.
        if args.len() < 2 {
            return None;
        }
        // A non-string pattern cannot be handled.
        let (ScalarValue::Utf8(Some(pattern)) | ScalarValue::LargeUtf8(Some(pattern))) =
            maybe_scalar(&args[1], data_type)?
        else {
            return None;
        };

        let mut needs_recheck = self.needs_recheck;
        let query = match func.name() {
            "contains" if args.len() == 2 => {
                // Every non-null string contains the empty pattern, so no index
                // can narrow it down.  A pattern shorter than the index's token
                // width produces no tokens, so the index can only answer
                // "recheck everything".  Leave both to a full scan instead.  The
                // count is in characters because tokenizers split on characters,
                // not bytes.
                if pattern.is_empty() || pattern.chars().count() < self.min_contains_chars {
                    return None;
                }
                if let Some(support) = self.contains_query_support {
                    match support(&pattern) {
                        ContainsQuerySupport::Exact => {}
                        ContainsQuerySupport::NeedsRecheck => needs_recheck = true,
                        ContainsQuerySupport::Unsupported => return None,
                    }
                }
                TextQuery::StringContains(pattern)
            }
            "regexp_like" | "regexp_match" if self.supports_regex => {
                let pattern = match args.get(2) {
                    Some(flags_expr) => apply_regex_flags(&pattern, flags_expr)?,
                    None => pattern,
                };
                // If the pattern yields no usable trigram (e.g. `a.b`), leave it
                // to a full scan instead of routing it to the index, which could
                // only answer with an unsupported "recheck everything" result.
                if !crate::scalar::ngram::regex_can_use_index(&pattern) {
                    return None;
                }
                TextQuery::Regex(pattern)
            }
            _ => return None,
        };

        Some(IndexedExpression::index_query_with_recheck(
            column.to_string(),
            self.index_name.clone(),
            self.index_type.clone(),
            Arc::new(query),
            needs_recheck,
        ))
    }

    fn visit_like(
        &self,
        column: &str,
        like: &Like,
        pattern: &ScalarValue,
    ) -> Option<IndexedExpression> {
        // Infix LIKE is accelerated only by the ngram index (via its regex
        // machinery). A plain-literal `regexp_like(col, 'foo')` is rewritten to
        // `col LIKE '%foo%'` before it reaches the index, so this is the path
        // that accelerates those.
        if !self.supports_regex {
            return None;
        }
        let pattern_str = match pattern {
            ScalarValue::Utf8(Some(s)) | ScalarValue::LargeUtf8(Some(s)) => s.as_str(),
            _ => return None,
        };
        // Translate the LIKE pattern into a loose regex used only for candidate
        // generation; the original LIKE stays as the recheck filter, so the
        // regex only needs to be a sound superset.
        let mut regex = like_to_regex(pattern_str, like.escape_char)?;
        if like.case_insensitive {
            regex.insert_str(0, "(?i)");
        }
        if !crate::scalar::ngram::regex_can_use_index(&regex) {
            return None;
        }
        Some(IndexedExpression {
            scalar_query: Some(ScalarIndexExpr::Query(ScalarIndexSearch {
                column: column.to_string(),
                index_name: self.index_name.clone(),
                index_type: self.index_type.clone(),
                query: Arc::new(TextQuery::Regex(regex)),
                needs_recheck: self.needs_recheck,
                fragment_bitmap: None,
            })),
            refine_expr: Some(Expr::Like(like.clone())),
        })
    }
}

/// Translate a LIKE pattern into a regular expression used purely for ngram
/// candidate generation: `%` becomes `.*`, `_` becomes `.`, and literal
/// characters are regex-escaped. Returns `None` when no literal run is long
/// enough to yield a trigram (the index could not help, so a full scan is left
/// to handle it).
fn like_to_regex(pattern: &str, escape: Option<char>) -> Option<String> {
    let mut regex = String::new();
    let mut run = 0usize;
    let mut longest_run = 0usize;
    let mut chars = pattern.chars();
    while let Some(c) = chars.next() {
        let literal = if Some(c) == escape {
            // The next character is escaped, i.e. a literal.
            chars.next()
        } else {
            match c {
                '%' => {
                    regex.push_str(".*");
                    run = 0;
                    None
                }
                '_' => {
                    regex.push('.');
                    run = 0;
                    None
                }
                other => Some(other),
            }
        };
        if let Some(lit) = literal {
            if regex_syntax::is_meta_character(lit) {
                regex.push('\\');
            }
            regex.push(lit);
            // Only runs of alphanumeric characters can produce a trigram.
            if lit.is_alphanumeric() {
                run += 1;
                longest_run = longest_run.max(run);
            } else {
                run = 0;
            }
        }
    }
    (longest_run >= 3).then_some(regex)
}

/// Fold the supported `regexp_like` / `regexp_match` flags into an inline prefix
/// on the pattern (e.g. flags `"i"` -> `"(?i)pattern"`). Returns `None` for a
/// non-literal flags argument or an unrecognized flag, so the caller leaves the
/// predicate to a full recheck rather than risk changing its semantics.
fn apply_regex_flags(pattern: &str, flags_expr: &Expr) -> Option<String> {
    let (Expr::Literal(ScalarValue::Utf8(Some(flags)), _)
    | Expr::Literal(ScalarValue::LargeUtf8(Some(flags)), _)
    | Expr::Literal(ScalarValue::Utf8View(Some(flags)), _)) = flags_expr
    else {
        return None;
    };
    let mut inline = String::new();
    for flag in flags.chars() {
        // Only flags expressible as an inline `(?...)` group in the regex crate
        // (which the recheck uses) are safe to fold.
        if ['i', 's', 'm', 'x'].contains(&flag) {
            inline.push(flag);
        } else {
            return None;
        }
    }
    if inline.is_empty() {
        Some(pattern.to_string())
    } else {
        Some(format!("(?{inline}){pattern}"))
    }
}

/// A parser for indices that handle queries with the contains_tokens function
#[derive(Debug, Clone)]
pub struct FtsQueryParser {
    index_name: String,
    index_type: String,
    tokenizer_params: Option<InvertedIndexParams>,
}

impl FtsQueryParser {
    pub fn new(name: String, index_type: String) -> Self {
        Self {
            index_name: name,
            index_type,
            tokenizer_params: None,
        }
    }

    /// The tokenizer settings of the index. A query the index tokenizer reduces
    /// to no tokens, such as one made only of stop words, is left to the scan,
    /// since the index cannot narrow the rows it matches.
    pub fn with_tokenizer_params(mut self, params: InvertedIndexParams) -> Self {
        self.tokenizer_params = Some(params);
        self
    }

    fn has_index_tokens(&self, query: &str) -> bool {
        let Some(params) = &self.tokenizer_params else {
            return true;
        };
        params
            .build()
            .and_then(|mut tokenizer| try_collect_query_tokens(query, &mut tokenizer))
            .is_ok_and(|tokens| !tokens.is_empty())
    }
}

impl ScalarQueryParser for FtsQueryParser {
    fn visit_between(
        &self,
        _: &str,
        _: &Bound<ScalarValue>,
        _: &Bound<ScalarValue>,
    ) -> Option<IndexedExpression> {
        None
    }

    fn visit_in_list(&self, _: &str, _: &[ScalarValue]) -> Option<IndexedExpression> {
        None
    }

    fn visit_is_bool(&self, _: &str, _: bool) -> Option<IndexedExpression> {
        None
    }

    fn visit_is_null(&self, _: &str) -> Option<IndexedExpression> {
        None
    }

    fn visit_comparison(
        &self,
        _: &str,
        _: &ScalarValue,
        _: &Operator,
    ) -> Option<IndexedExpression> {
        None
    }

    fn visit_scalar_function(
        &self,
        column: &str,
        data_type: &DataType,
        func: &ScalarUDF,
        args: &[Expr],
    ) -> Option<IndexedExpression> {
        if args.len() != 2 {
            return None;
        }
        let scalar = maybe_scalar(&args[1], data_type)?;
        if let ScalarValue::Utf8(Some(scalar_str)) = scalar
            && func.name() == "contains_tokens"
            && self.has_index_tokens(&scalar_str)
        {
            let query = TokenQuery::TokensContains(scalar_str);
            // The index tokenizer can lowercase, fold and drop stop words, so
            // its rows are candidates the scan still has to check.
            return Some(IndexedExpression::index_query_with_recheck(
                column.to_string(),
                self.index_name.clone(),
                self.index_type.clone(),
                Arc::new(query),
                true,
            ));
        }
        None
    }
}

impl IndexedExpression {
    /// Create an expression that only does refine
    fn refine_only(refine_expr: Expr) -> Self {
        Self {
            scalar_query: None,
            refine_expr: Some(refine_expr),
        }
    }

    /// Create an expression that is only an index query
    fn index_query(
        column: String,
        index_name: String,
        index_type: String,
        query: Arc<dyn AnyQuery>,
    ) -> Self {
        Self {
            scalar_query: Some(ScalarIndexExpr::Query(ScalarIndexSearch {
                column,
                index_name,
                index_type,
                query,
                needs_recheck: false,  // Default to false, will be set by parser
                fragment_bitmap: None, // Filled in by `apply_scalar_indices`
            })),
            refine_expr: None,
        }
    }

    /// Create an expression that is only an index query with explicit needs_recheck
    ///
    /// Set `needs_recheck` when the results of the index are inexact and have to be
    /// filtered again. A [`ScalarQueryParser`] outside this crate builds its answer here.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance_index::scalar::AnyQuery;
    /// # use lance_index::scalar::expression::IndexedExpression;
    /// # fn parse(query: Arc<dyn AnyQuery>) -> IndexedExpression {
    /// IndexedExpression::index_query_with_recheck(
    ///     "column".to_string(),
    ///     "column_idx".to_string(),
    ///     "MyIndex".to_string(),
    ///     query,
    ///     true,
    /// )
    /// # }
    /// ```
    pub fn index_query_with_recheck(
        column: String,
        index_name: String,
        index_type: String,
        query: Arc<dyn AnyQuery>,
        needs_recheck: bool,
    ) -> Self {
        Self {
            scalar_query: Some(ScalarIndexExpr::Query(ScalarIndexSearch {
                column,
                index_name,
                index_type,
                query,
                needs_recheck,
                fragment_bitmap: None, // Filled in by `apply_scalar_indices`
            })),
            refine_expr: None,
        }
    }

    /// Try and negate the expression
    ///
    /// If the expression contains both an index query and a refine expression then it
    /// cannot be negated today and None will be returned (we give up trying to use indices)
    ///
    /// An inexact index query and one that reports NULL rows as FALSE cannot be negated
    /// either, because the negation would claim rows that do not match.
    fn maybe_not(self) -> Option<Self> {
        match (self.scalar_query, self.refine_expr) {
            (Some(_), Some(_)) => None,
            (Some(scalar_query), None) => {
                if scalar_query.needs_recheck() || !scalar_query.reports_null_rows() {
                    return None;
                }
                Some(Self {
                    scalar_query: Some(ScalarIndexExpr::Not(Box::new(scalar_query))),
                    refine_expr: None,
                })
            }
            (None, Some(refine_expr)) => Some(Self {
                scalar_query: None,
                refine_expr: Some(Expr::Not(Box::new(refine_expr))),
            }),
            (None, None) => panic!("Empty node should not occur"),
        }
    }

    /// Perform a logical AND of two indexed expressions
    ///
    /// This is straightforward because we can just AND the individual parts
    /// because (A && B) && (C && D) == (A && C) && (B && D)
    fn and(self, other: Self) -> Self {
        let scalar_query = match (self.scalar_query, other.scalar_query) {
            (Some(scalar_query), Some(other_scalar_query)) => Some(ScalarIndexExpr::And(
                Box::new(scalar_query),
                Box::new(other_scalar_query),
            )),
            (Some(scalar_query), None) => Some(scalar_query),
            (None, Some(scalar_query)) => Some(scalar_query),
            (None, None) => None,
        };
        let refine_expr = match (self.refine_expr, other.refine_expr) {
            (Some(refine_expr), Some(other_refine_expr)) => {
                Some(refine_expr.and(other_refine_expr))
            }
            (Some(refine_expr), None) => Some(refine_expr),
            (None, Some(refine_expr)) => Some(refine_expr),
            (None, None) => None,
        };
        Self {
            scalar_query,
            refine_expr,
        }
    }

    /// Try and perform a logical OR of two indexed expressions, where `expr` is the
    /// original OR expression
    ///
    /// The refine expressions cannot be OR'd on their own because something like:
    ///   (color == 'blue' AND size < 20) OR (color == 'green' AND size < 50)
    /// is not equivalent to:
    ///   (color == 'blue' OR color == 'green') AND (size < 20 OR size < 50)
    ///
    /// Every row matching a side is in the result of that side's index query, so the OR
    /// of the two index queries still finds every matching row. If either side has a
    /// refine then the rows found are refined with the original expression.
    fn maybe_or(self, other: Self, expr: &BinaryExpr) -> Option<Self> {
        // If either expression is missing a scalar_query then we need to load all rows from
        // the database and so we short-circuit and return None
        let scalar_query = self.scalar_query?;
        let other_scalar_query = other.scalar_query?;
        let scalar_query = Some(ScalarIndexExpr::Or(
            Box::new(scalar_query),
            Box::new(other_scalar_query),
        ));
        let refine_expr = (self.refine_expr.is_some() || other.refine_expr.is_some())
            .then(|| Expr::BinaryExpr(expr.clone()));
        Some(Self {
            scalar_query,
            refine_expr,
        })
    }

    fn refine(self, expr: Expr) -> Self {
        match self.refine_expr {
            Some(refine_expr) => Self {
                scalar_query: self.scalar_query,
                refine_expr: Some(refine_expr.and(expr)),
            },
            None => Self {
                scalar_query: self.scalar_query,
                refine_expr: Some(expr),
            },
        }
    }
}

/// A trait implemented by anything that can load indices by name
///
/// This is used during the evaluation of an index expression
#[async_trait]
pub trait ScalarIndexLoader: Send + Sync {
    /// Load the index with the given name
    async fn load_index(
        &self,
        column: &str,
        index_name: &str,
        metrics: &dyn MetricsCollector,
    ) -> Result<Arc<dyn ScalarIndex>>;

    /// Translate a row-id-domain index result into the row-address domain
    ///
    /// Row-id-domain indices (see [`ScalarIndex::results_are_row_addresses`])
    /// report matches as stable row ids rather than physical row addresses.
    /// The default returns `result` just retagged, which is correct when
    /// addresses and row ids coincide (no stable row ids). A dataset with
    /// stable row ids overrides this to remap row ids to physical row
    /// addresses via its row-id index (an id -> address lookup, cheap and
    /// batched).
    async fn row_id_result_to_row_addrs(
        &self,
        result: NullableIndexExprResult,
    ) -> Result<NullableIndexExprResult> {
        Ok(result.with_domain(MaskDomain::RowAddress))
    }
}

/// This represents a search into a scalar index
#[derive(Debug, Clone)]
pub struct ScalarIndexSearch {
    /// The column to search (redundant, used for debugging messages)
    pub column: String,
    /// The name of the index to search
    pub index_name: String,
    /// The type of the index being searched (e.g. "BTree", "Bitmap"), used for display purposes
    pub index_type: String,
    /// The query to search for
    pub query: Arc<dyn AnyQuery>,
    /// If true, the query results are inexact and will need a recheck
    pub needs_recheck: bool,
    /// The fragments the underlying index has entries for.
    ///
    /// `None` means coverage is unknown (e.g. constructed outside of scanner
    /// planning, or from a legacy code path). Optimizer rules that need to
    /// decide whether the index covers the dataset must treat `None` as
    /// "refuse to use" — the bitmap is the only way to safely answer that
    /// question synchronously without an async metadata load.
    pub fragment_bitmap: Option<RoaringBitmap>,
}

impl PartialEq for ScalarIndexSearch {
    fn eq(&self, other: &Self) -> bool {
        // `fragment_bitmap` is metadata derived from the dataset state, not
        // part of the query identity, so it intentionally does not participate
        // in equality.
        self.column == other.column
            && self.index_name == other.index_name
            && self.query.as_ref().eq(other.query.as_ref())
    }
}

/// This represents a lookup into one or more scalar indices
///
/// This is a tree of operations because we may need to logically combine or
/// modify the results of scalar lookups
#[derive(Debug, Clone)]
pub enum ScalarIndexExpr {
    Not(Box<Self>),
    And(Box<Self>, Box<Self>),
    Or(Box<Self>, Box<Self>),
    Query(ScalarIndexSearch),
}

impl PartialEq for ScalarIndexExpr {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Not(l0), Self::Not(r0)) => l0 == r0,
            (Self::And(l0, l1), Self::And(r0, r1)) => l0 == r0 && l1 == r1,
            (Self::Or(l0, l1), Self::Or(r0, r1)) => l0 == r0 && l1 == r1,
            (Self::Query(l_search), Self::Query(r_search)) => l_search == r_search,
            _ => false,
        }
    }
}

/// Conservative grouping key for rewrites targeting the same parsed scalar index.
/// `index_type` is display metadata, but including it prevents rewrites across
/// index implementations that may not share query semantics.
type ScalarIndexQueryKey = (String, String, String);

/// Returns the tighter (more restrictive) lower bound.
///
/// Returns `None` if the bound values cannot be compared. In that case callers
/// keep the original predicates rather than inventing ordering semantics.
fn tighter_lower_bound(
    a: &Bound<ScalarValue>,
    b: &Bound<ScalarValue>,
) -> Option<Bound<ScalarValue>> {
    match (a, b) {
        (Bound::Unbounded, Bound::Unbounded) => Some(Bound::Unbounded),
        (Bound::Unbounded, other) | (other, Bound::Unbounded) => Some(other.clone()),
        (
            Bound::Included(a_value) | Bound::Excluded(a_value),
            Bound::Included(b_value) | Bound::Excluded(b_value),
        ) => match a_value.partial_cmp(b_value)? {
            Ordering::Less => Some(b.clone()),
            Ordering::Equal => Some(stricter_bound_for_equal_value(a_value, a, b)),
            Ordering::Greater => Some(a.clone()),
        },
    }
}

/// Returns the tighter (more restrictive) upper bound.
///
/// Returns `None` if the bound values cannot be compared. In that case callers
/// keep the original predicates rather than inventing ordering semantics.
fn tighter_upper_bound(
    a: &Bound<ScalarValue>,
    b: &Bound<ScalarValue>,
) -> Option<Bound<ScalarValue>> {
    match (a, b) {
        (Bound::Unbounded, Bound::Unbounded) => Some(Bound::Unbounded),
        (Bound::Unbounded, other) | (other, Bound::Unbounded) => Some(other.clone()),
        (
            Bound::Included(a_value) | Bound::Excluded(a_value),
            Bound::Included(b_value) | Bound::Excluded(b_value),
        ) => match a_value.partial_cmp(b_value)? {
            Ordering::Less => Some(a.clone()),
            Ordering::Equal => Some(stricter_bound_for_equal_value(a_value, a, b)),
            Ordering::Greater => Some(b.clone()),
        },
    }
}

fn is_excluded_bound(bound: &Bound<ScalarValue>) -> bool {
    matches!(bound, Bound::Excluded(_))
}

/// For an equal scalar value, an excluded bound is stricter than an included
/// bound. This handles cases like `x >= 5 AND x > 5`.
fn stricter_bound_for_equal_value(
    value: &ScalarValue,
    lhs: &Bound<ScalarValue>,
    rhs: &Bound<ScalarValue>,
) -> Bound<ScalarValue> {
    if is_excluded_bound(lhs) || is_excluded_bound(rhs) {
        Bound::Excluded(value.clone())
    } else {
        Bound::Included(value.clone())
    }
}

fn range_has_non_null_bound(lower: &Bound<ScalarValue>, upper: &Bound<ScalarValue>) -> bool {
    let mut has_bound = false;
    for bound in [lower, upper] {
        match bound {
            Bound::Included(value) | Bound::Excluded(value) => {
                if value.is_null() {
                    return false;
                }
                has_bound = true;
            }
            Bound::Unbounded => {}
        }
    }
    has_bound
}

/// Null bounds are skipped by range optimization. Comparisons with NULL should
/// already be rejected by normal parsing, but this keeps manually constructed
/// ScalarIndexExpr values from being rewritten into misleading ranges.
fn range_has_null_bound(lower: &Bound<ScalarValue>, upper: &Bound<ScalarValue>) -> bool {
    [lower, upper].iter().any(|bound| match bound {
        Bound::Included(value) | Bound::Excluded(value) => value.is_null(),
        Bound::Unbounded => false,
    })
}

impl ScalarIndexSearch {
    /// Only SargableQuery participates in these expression-level rewrites.
    /// Other AnyQuery implementations may have different null/range semantics.
    fn sargable_query(&self) -> Option<&SargableQuery> {
        self.query.as_any().downcast_ref::<SargableQuery>()
    }

    /// Require a concrete SargableQuery before producing a key so callers do not
    /// accidentally group unrelated AnyQuery implementations by metadata alone.
    fn sargable_query_key(&self) -> Option<ScalarIndexQueryKey> {
        self.sargable_query()?;
        Some((
            self.column.clone(),
            self.index_name.clone(),
            self.index_type.clone(),
        ))
    }

    /// Only exact SargableQuery values may drive NULL-elimination rewrites.
    /// Range merging also accepts inexact queries and preserves their recheck.
    fn exact_sargable_query(&self) -> Option<&SargableQuery> {
        if self.needs_recheck {
            return None;
        }
        self.sargable_query()
    }

    /// Return a scalar-index key only when the query is an exact SargableQuery.
    fn exact_sargable_query_key(&self) -> Option<ScalarIndexQueryKey> {
        self.exact_sargable_query()?;
        self.sargable_query_key()
    }

    /// A query is null-intolerant if the original predicate cannot match NULL.
    /// Only exact queries can make `IS NOT NULL` redundant in the index expression.
    fn is_null_intolerant_sargable_query(&self) -> bool {
        match self.exact_sargable_query() {
            Some(SargableQuery::Range(lower, upper)) => range_has_non_null_bound(lower, upper),
            Some(SargableQuery::Equals(value)) => !value.is_null(),
            Some(SargableQuery::IsIn(values)) => {
                !values.is_empty() && values.logical_null_count() == 0
            }
            _ => false,
        }
    }

    fn exact_label_list_query(&self) -> Option<&LabelListQuery> {
        if self.needs_recheck {
            return None;
        }
        self.query.as_any().downcast_ref::<LabelListQuery>()
    }

    fn exact_label_list_query_key(&self) -> Option<ScalarIndexQueryKey> {
        self.exact_label_list_query()?;
        Some((
            self.column.clone(),
            self.index_name.clone(),
            self.index_type.clone(),
        ))
    }

    fn is_null_intolerant_label_list_query(&self) -> bool {
        match self.exact_label_list_query() {
            Some(LabelListQuery::HasAllLabels(labels) | LabelListQuery::HasAnyLabel(labels)) => {
                !labels.is_empty() && labels.iter().all(|value| !value.is_null())
            }
            _ => false,
        }
    }
}

impl ScalarIndexExpr {
    /// Apply scalar-index optimizer rules within each contiguous AND region.
    ///
    /// Range queries for the same parsed scalar index are intersected and retain
    /// `needs_recheck` if any input range requires it. An exact `IS NOT NULL`
    /// query is removed when another exact same-index query is null-intolerant.
    /// OR branches are optimized independently. Range queries are still merged
    /// under NOT, but `IS NOT NULL` elimination is disabled there to preserve
    /// SQL NULL semantics.
    ///
    /// Compatible [`SargableQuery::Range`] values carried by
    /// [`ScalarIndexSearch`] are merged into one query.
    ///
    /// # Example
    ///
    /// ```
    /// # use std::{ops::Bound, sync::Arc};
    /// # use lance_index::scalar::{SargableQuery, expression::{ScalarIndexExpr, ScalarIndexSearch}};
    /// # let range = |lower, upper| ScalarIndexExpr::Query(ScalarIndexSearch {
    /// #     column: "x".into(),
    /// #     index_name: "x_idx".into(),
    /// #     index_type: "BTree".into(),
    /// #     query: Arc::new(SargableQuery::Range(lower, upper)),
    /// #     needs_recheck: false,
    /// #     fragment_bitmap: None,
    /// # });
    /// let optimized = ScalarIndexExpr::And(
    ///     Box::new(range(Bound::Included(10_i64.into()), Bound::Unbounded)),
    ///     Box::new(range(Bound::Unbounded, Bound::Included(20_i64.into()))),
    /// )
    /// .optimize();
    ///
    /// assert!(matches!(optimized, ScalarIndexExpr::Query(_)));
    /// ```
    pub fn optimize(self) -> Self {
        self.optimize_with_context(true)
    }

    fn optimize_with_context(self, is_not_null_elidable: bool) -> Self {
        match self {
            Self::And(_, _) => self.optimize_and_tree(is_not_null_elidable),
            Self::Or(lhs, rhs) => Self::optimize_or_tree(*lhs, *rhs, is_not_null_elidable),
            Self::Not(inner) => Self::Not(Box::new(inner.optimize_with_context(false))),
            other => other,
        }
    }

    /// Flatten one contiguous OR region iteratively, optimize each branch,
    /// deduplicate identical disjuncts preserving first-seen order, and rebuild
    /// a balanced OR tree.
    fn optimize_or_tree(lhs: Self, rhs: Self, is_not_null_elidable: bool) -> Self {
        let mut stack = vec![rhs];
        let mut current = lhs;
        let first = loop {
            current = match current {
                Self::Or(l, r) => {
                    stack.push(*r);
                    *l
                }
                other => match other.optimize_with_context(is_not_null_elidable) {
                    Self::Or(l, r) => {
                        stack.push(*r);
                        *l
                    }
                    branch => break branch,
                },
            };
        };

        let mut rest = VecDeque::new();
        let mut seen: HashMap<u64, Vec<usize>> = HashMap::new();
        seen.entry(hash_expr(&first)).or_default().push(0);

        while let Some(node) = stack.pop() {
            match node {
                Self::Or(l, r) => {
                    stack.push(*r);
                    stack.push(*l);
                }
                other => match other.optimize_with_context(is_not_null_elidable) {
                    Self::Or(l, r) => {
                        stack.push(*r);
                        stack.push(*l);
                    }
                    branch => {
                        let hash = hash_expr(&branch);
                        let is_dup = seen.get(&hash).is_some_and(|indices| {
                            indices.iter().any(|&idx| {
                                let existing = if idx == 0 {
                                    &first
                                } else if let Some(node) = rest.get(idx - 1) {
                                    node
                                } else {
                                    return false;
                                };
                                exact_expr_eq(existing, &branch)
                            })
                        });
                        if !is_dup {
                            let idx = rest.len() + 1;
                            rest.push_back(branch);
                            seen.entry(hash).or_default().push(idx);
                        }
                    }
                },
            }
        }

        Self::rebuild_or_tree(first, rest)
    }

    /// Flatten one contiguous AND region, apply local optimizer rules, and
    /// rebuild a balanced AND tree.
    fn optimize_and_tree(self, is_not_null_elidable: bool) -> Self {
        let mut leaves = Vec::new();
        self.collect_and_leaves(&mut leaves, is_not_null_elidable);
        let leaves = Self::optimize_and_leaves(leaves, is_not_null_elidable);

        Self::rebuild_and_tree(leaves).expect("AND tree optimization should keep at least one leaf")
    }

    fn push_unique_expr(
        optimized: &mut Vec<Self>,
        seen: &mut HashMap<u64, Vec<usize>>,
        expr: Self,
    ) {
        let hash = hash_expr(&expr);
        let is_dup = seen.get(&hash).is_some_and(|indices| {
            indices.iter().any(|&idx| {
                optimized
                    .get(idx)
                    .is_some_and(|existing| exact_expr_eq(existing, &expr))
            })
        });
        if !is_dup {
            let idx = optimized.len();
            optimized.push(expr);
            seen.entry(hash).or_default().push(idx);
        }
    }

    /// Apply optimizer rules within one AND region only. OR branches have already
    /// been kept as opaque leaves, so range and null-intolerance rewrites cannot
    /// cross boolean boundaries.
    fn optimize_and_leaves(leaves: Vec<Self>, is_not_null_elidable: bool) -> Vec<Self> {
        let null_intolerant_keys = if !is_not_null_elidable {
            HashSet::new()
        } else {
            let is_not_null_keys = leaves
                .iter()
                .filter_map(Self::is_not_null_query_key)
                .collect::<HashSet<_>>();
            if is_not_null_keys.is_empty() {
                HashSet::new()
            } else {
                leaves
                    .iter()
                    .filter_map(Self::null_intolerant_query_key)
                    .filter(|key| is_not_null_keys.contains(key))
                    .collect()
            }
        };

        let mut optimized = Vec::with_capacity(leaves.len());
        let mut range_positions = HashMap::new();
        let mut seen: HashMap<u64, Vec<usize>> = HashMap::new();

        for leaf in leaves {
            if let Some(key) = leaf.is_not_null_query_key()
                && null_intolerant_keys.contains(&key)
            {
                continue;
            }

            if let Some(key) = leaf.range_query_key() {
                match range_positions.entry(key) {
                    Entry::Vacant(entry) => {
                        let idx = optimized.len();
                        entry.insert(idx);
                        seen.entry(hash_expr(&leaf)).or_default().push(idx);
                        optimized.push(leaf);
                    }
                    Entry::Occupied(entry) => {
                        let target_idx = *entry.get();
                        let merged = optimized
                            .get_mut(target_idx)
                            .is_some_and(|existing| existing.try_merge_range(&leaf));
                        if !merged {
                            Self::push_unique_expr(&mut optimized, &mut seen, leaf);
                        }
                    }
                }
            } else {
                Self::push_unique_expr(&mut optimized, &mut seen, leaf);
            }
        }

        optimized
    }

    /// Iteratively collect all leaf nodes from a contiguous AND tree. OR
    /// branches are optimized independently with the current null-elision
    /// context. NOT branches remain leaves while their children are optimized
    /// with null elimination disabled.
    fn collect_and_leaves(self, leaves: &mut Vec<Self>, is_not_null_elidable: bool) {
        let mut stack = vec![self];
        while let Some(node) = stack.pop() {
            match node {
                Self::And(lhs, rhs) => {
                    stack.push(*rhs);
                    stack.push(*lhs);
                }
                or_node @ Self::Or(_, _) => {
                    match or_node.optimize_with_context(is_not_null_elidable) {
                        Self::And(lhs, rhs) => {
                            stack.push(*rhs);
                            stack.push(*lhs);
                        }
                        other => leaves.push(other),
                    }
                }
                Self::Not(inner) => {
                    leaves.push(Self::Not(Box::new(inner.optimize_with_context(false))));
                }
                other => leaves.push(other),
            }
        }
    }

    /// Rebuild a non-empty list of nodes into a balanced binary tree so large
    /// conjunctions and disjunctions have O(log2 N) depth.
    fn rebuild_non_empty_binary_tree(
        mut first: Self,
        mut rest: VecDeque<Self>,
        combine: fn(Box<Self>, Box<Self>) -> Self,
    ) -> Self {
        while !rest.is_empty() {
            let mut next_rest = VecDeque::with_capacity(rest.len() / 2);
            if let Some(second) = rest.pop_front() {
                first = combine(Box::new(first), Box::new(second));
            }
            while let Some(lhs) = rest.pop_front() {
                if let Some(rhs) = rest.pop_front() {
                    next_rest.push_back(combine(Box::new(lhs), Box::new(rhs)));
                } else {
                    next_rest.push_back(lhs);
                }
            }
            rest = next_rest;
        }
        first
    }

    fn rebuild_or_tree(first: Self, rest: VecDeque<Self>) -> Self {
        Self::rebuild_non_empty_binary_tree(first, rest, Self::Or)
    }

    /// Rebuild as a balanced tree so large planner-generated conjunctions do not
    /// become deep left-leaning trees after optimization.
    fn rebuild_and_tree(leaves: Vec<Self>) -> Option<Self> {
        let mut rest = VecDeque::from(leaves);
        let first = rest.pop_front()?;
        Some(Self::rebuild_non_empty_binary_tree(first, rest, Self::And))
    }

    /// Detect the scalar-index representation of `col IS NOT NULL`, which is
    /// stored as `NOT(col IS NULL)`.
    fn is_not_null_query_key(&self) -> Option<ScalarIndexQueryKey> {
        match self {
            Self::Not(inner) => match inner.as_ref() {
                Self::Query(search)
                    if matches!(search.sargable_query(), Some(SargableQuery::IsNull())) =>
                {
                    search.exact_sargable_query_key()
                }
                Self::Query(search)
                    if matches!(
                        search.exact_label_list_query(),
                        Some(LabelListQuery::IsNull)
                    ) =>
                {
                    search.exact_label_list_query_key()
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// Return the key of a same-column predicate that makes `IS NOT NULL`
    /// redundant in the same AND region.
    fn null_intolerant_query_key(&self) -> Option<ScalarIndexQueryKey> {
        match self {
            Self::Query(search) if search.is_null_intolerant_sargable_query() => {
                search.exact_sargable_query_key()
            }
            Self::Query(search) if search.is_null_intolerant_label_list_query() => {
                search.exact_label_list_query_key()
            }
            Self::Not(inner) => match inner.as_ref() {
                // `NOT (predicate)` is NULL wherever the predicate is, so it
                // cannot match a NULL row either, and `IS NOT NULL` adds nothing.
                Self::Query(search) if search.is_null_intolerant_sargable_query() => {
                    search.exact_sargable_query_key()
                }
                Self::Query(search) if search.is_null_intolerant_label_list_query() => {
                    search.exact_label_list_query_key()
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// Return the grouping key for an optimizable range query. Ranges with NULL
    /// bounds are left unchanged.
    fn range_query_key(&self) -> Option<ScalarIndexQueryKey> {
        let Self::Query(search) = self else {
            return None;
        };
        let SargableQuery::Range(lower, upper) = search.sargable_query()? else {
            return None;
        };
        if range_has_null_bound(lower, upper) {
            return None;
        }
        search.sargable_query_key()
    }

    /// Merge another compatible range into this expression.
    ///
    /// The caller must first group both expressions by [`ScalarIndexQueryKey`].
    /// Different fragment coverage or incomparable bounds leave both predicates
    /// unchanged. Empty intersections are retained as ranges.
    fn try_merge_range(&mut self, other: &Self) -> bool {
        let (Self::Query(search), Self::Query(other_search)) = (self, other) else {
            return false;
        };
        if search.fragment_bitmap != other_search.fragment_bitmap {
            return false;
        }

        let (
            Some(SargableQuery::Range(lower, upper)),
            Some(SargableQuery::Range(other_lower, other_upper)),
        ) = (search.sargable_query(), other_search.sargable_query())
        else {
            return false;
        };
        let Some(lower) = tighter_lower_bound(lower, other_lower) else {
            return false;
        };
        let Some(upper) = tighter_upper_bound(upper, other_upper) else {
            return false;
        };

        search.query = Arc::new(SargableQuery::Range(lower, upper));
        search.needs_recheck |= other_search.needs_recheck;
        true
    }
}

/// Hash an entire [`ScalarIndexExpr`] iteratively for O(N) structural deduplication.
fn hash_expr(expr: &ScalarIndexExpr) -> u64 {
    let mut hasher = DefaultHasher::new();
    let mut stack = vec![expr];
    while let Some(node) = stack.pop() {
        match node {
            ScalarIndexExpr::Not(inner) => {
                0u8.hash(&mut hasher);
                stack.push(inner.as_ref());
            }
            ScalarIndexExpr::And(lhs, rhs) => {
                1u8.hash(&mut hasher);
                stack.push(rhs.as_ref());
                stack.push(lhs.as_ref());
            }
            ScalarIndexExpr::Or(lhs, rhs) => {
                2u8.hash(&mut hasher);
                stack.push(rhs.as_ref());
                stack.push(lhs.as_ref());
            }
            ScalarIndexExpr::Query(search) => {
                3u8.hash(&mut hasher);
                search.column.hash(&mut hasher);
                search.index_name.hash(&mut hasher);
                super::eval::hash_search_key(search).hash(&mut hasher);
                match &search.fragment_bitmap {
                    None => 0u8.hash(&mut hasher),
                    Some(bm) => {
                        1u8.hash(&mut hasher);
                        bm.len().hash(&mut hasher);
                        bm.min().hash(&mut hasher);
                        bm.max().hash(&mut hasher);
                    }
                }
            }
        }
    }
    hasher.finish()
}

/// Exact structural equality for optimizer deduplication, respecting all
/// [`ScalarIndexSearch`] metadata (`index_type`, `needs_recheck`, `fragment_bitmap`).
fn exact_expr_eq(a: &ScalarIndexExpr, b: &ScalarIndexExpr) -> bool {
    let mut stack = vec![(a, b)];
    while let Some((lhs, rhs)) = stack.pop() {
        match (lhs, rhs) {
            (ScalarIndexExpr::Not(l), ScalarIndexExpr::Not(r)) => {
                stack.push((l.as_ref(), r.as_ref()));
            }
            (ScalarIndexExpr::And(l0, l1), ScalarIndexExpr::And(r0, r1))
            | (ScalarIndexExpr::Or(l0, l1), ScalarIndexExpr::Or(r0, r1)) => {
                stack.push((l1.as_ref(), r1.as_ref()));
                stack.push((l0.as_ref(), r0.as_ref()));
            }
            (ScalarIndexExpr::Query(ls), ScalarIndexExpr::Query(rs)) => {
                if !super::eval::canonical_search_eq(ls, rs)
                    || ls.fragment_bitmap != rs.fragment_bitmap
                {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}

impl std::fmt::Display for ScalarIndexExpr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Not(inner) => write!(f, "NOT({})", inner),
            Self::And(lhs, rhs) => write!(f, "AND({},{})", lhs, rhs),
            Self::Or(lhs, rhs) => write!(f, "OR({},{})", lhs, rhs),
            Self::Query(search) => write!(
                f,
                "[{}]@{}({})",
                search.query.format(&search.column),
                search.index_name,
                search.index_type
            ),
        }
    }
}

impl ScalarIndexExpr {
    /// Evaluates the scalar index expression
    ///
    /// This will result in loading one or more scalar indices and searching them
    ///
    /// TODO: We could potentially try and be smarter about reusing loaded indices for
    /// any situations where the session cache has been disabled.
    pub async fn evaluate_nullable(
        &self,
        index_loader: &dyn ScalarIndexLoader,
        metrics: &dyn MetricsCollector,
    ) -> Result<NullableIndexExprResult> {
        Ok(self
            .evaluate_with_options(index_loader, metrics, true)
            .await?
            .into_nullable())
    }

    async fn evaluate_with_options(
        &self,
        index_loader: &dyn ScalarIndexLoader,
        metrics: &dyn MetricsCollector,
        track_nulls: bool,
    ) -> Result<EvaluatedIndexExpr> {
        super::eval::evaluate_expr(self, index_loader, metrics, track_nulls).await
    }

    #[instrument(level = "debug", skip_all)]
    pub async fn evaluate(
        &self,
        index_loader: &dyn ScalarIndexLoader,
        metrics: &dyn MetricsCollector,
    ) -> Result<IndexExprResult> {
        Ok(self
            .evaluate_with_options(index_loader, metrics, false)
            .await?
            .drop_nulls())
    }

    /// Evaluate the candidate mask consumed by a prefilter without materializing
    /// an unused lower endpoint for an exact expression.
    ///
    /// The returned owned mask has the same membership as [`Self::evaluate`]'s
    /// upper endpoint. NULL rows are discarded only after boolean evaluation;
    /// NOT still tracks NULLs throughout its subtree. The accompanying domain
    /// identifies whether the mask names physical addresses or stable row IDs.
    ///
    /// ```
    /// # use lance_index::scalar::{MetricsCollector, expression::{ScalarIndexExpr, ScalarIndexLoader}};
    /// # async fn example(expr: &ScalarIndexExpr, loader: &dyn ScalarIndexLoader, metrics: &dyn MetricsCollector) -> lance_core::Result<()> {
    /// let candidates = expr.evaluate_prefilter(loader, metrics).await?;
    /// let result = expr.evaluate(loader, metrics).await?;
    /// assert_eq!(candidates, (result.upper, result.domain));
    /// # Ok(())
    /// # }
    /// ```
    #[instrument(level = "debug", skip_all)]
    pub async fn evaluate_prefilter(
        &self,
        index_loader: &dyn ScalarIndexLoader,
        metrics: &dyn MetricsCollector,
    ) -> Result<(RowAddrMask, MaskDomain)> {
        Ok(self
            .evaluate_with_options(index_loader, metrics, false)
            .await?
            .into_prefilter())
    }

    /// Like [`Self::evaluate_prefilter`], also reporting whether the returned mask
    /// is an exact candidate set (not an overestimate requiring residual recheck).
    #[doc(hidden)]
    #[instrument(level = "debug", skip_all)]
    pub async fn evaluate_prefilter_with_exactness(
        &self,
        index_loader: &dyn ScalarIndexLoader,
        metrics: &dyn MetricsCollector,
    ) -> Result<(RowAddrMask, MaskDomain, bool)> {
        let evaluated = self
            .evaluate_with_options(index_loader, metrics, false)
            .await?;
        let is_exact = evaluated.is_exact() && !self.needs_recheck();
        let (mask, domain) = evaluated.into_prefilter();
        Ok((mask, domain, is_exact))
    }

    pub fn to_expr(&self) -> Expr {
        match self {
            Self::Not(inner) => Expr::Not(inner.to_expr().into()),
            Self::And(lhs, rhs) => {
                let lhs = lhs.to_expr();
                let rhs = rhs.to_expr();
                lhs.and(rhs)
            }
            Self::Or(lhs, rhs) => {
                let lhs = lhs.to_expr();
                let rhs = rhs.to_expr();
                lhs.or(rhs)
            }
            Self::Query(search) => search.query.to_expr(search.column.clone()),
        }
    }

    pub fn needs_recheck(&self) -> bool {
        let mut stack = vec![self];
        while let Some(node) = stack.pop() {
            match node {
                Self::Not(inner) => stack.push(inner.as_ref()),
                Self::And(lhs, rhs) | Self::Or(lhs, rhs) => {
                    stack.push(rhs.as_ref());
                    stack.push(lhs.as_ref());
                }
                Self::Query(search) => {
                    if search.needs_recheck {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Whether every search in the expression reports rows where its predicate
    /// is NULL, see [`AnyQuery::reports_null_rows`].
    pub fn reports_null_rows(&self) -> bool {
        match self {
            Self::Not(inner) => inner.reports_null_rows(),
            Self::And(lhs, rhs) | Self::Or(lhs, rhs) => {
                lhs.reports_null_rows() && rhs.reports_null_rows()
            }
            Self::Query(search) => search.query.reports_null_rows(),
        }
    }

    fn search_count(&self) -> usize {
        match self {
            Self::Not(inner) => inner.search_count(),
            Self::And(lhs, rhs) | Self::Or(lhs, rhs) => lhs.search_count() + rhs.search_count(),
            Self::Query(_) => 1,
        }
    }
}

// Extract a column from the expression, if it is a column, or None
fn maybe_column(expr: &Expr) -> Option<&str> {
    match expr {
        Expr::Column(col) => Some(&col.name),
        _ => None,
    }
}

/// Extract the full column path from a column or from chained or variadic `get_field` expressions.
///
/// For example, both `get_field(get_field(metadata, "status"), "code")` and
/// `get_field(metadata, "status", "code")` produce `metadata.status.code`. Returns `None` for any
/// other expression.
pub fn extract_nested_column_path(expr: &Expr) -> Option<String> {
    let mut current_expr = expr;
    let mut parts = Vec::new();

    // Walk up the get_field chain. Add variadic arguments in reverse because all
    // parts are reversed after reaching the base column.
    loop {
        match current_expr {
            Expr::ScalarFunction(udf) if udf.name() == "get_field" => {
                if udf.args.len() < 2 {
                    return None;
                }

                for field_expr in udf.args[1..].iter().rev() {
                    if let Expr::Literal(ScalarValue::Utf8(Some(field_name)), _) = field_expr {
                        parts.push(field_name.clone());
                    } else {
                        return None;
                    }
                }

                current_expr = &udf.args[0];
            }
            Expr::Column(col) => {
                // We've reached the base column
                parts.push(col.name.clone());
                break;
            }
            _ => {
                return None;
            }
        }
    }

    // Reverse to get the correct order (parent.child.grandchild)
    parts.reverse();

    // Format the path correctly
    let field_refs: Vec<&str> = parts.iter().map(|s| s.as_str()).collect();
    Some(lance_core::datatypes::format_field_path(&field_refs))
}

/// Whether `data_type` is one of Arrow's three plain string encodings.
///
/// The three carry the same values with the same ordering, so a cast between them
/// preserves equality, ordering and nullness.  That is what makes it sound both to
/// look through such a cast on a column reference and to renormalize a literal from
/// one variant to another.
fn is_plain_string(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
    )
}

/// Whether `from` is a list whose integer items convert to `to`'s item type without
/// changing any value.
///
/// DataFusion coerces `array_has` and friends to the union item type of the column
/// and the literal, and the literal list is typed from its first value as Int64.
/// So a narrower integer list column reaches the planner as `CAST(col AS List(Int64))`.
fn is_lossless_integer_list_cast(from: &DataType, to: &DataType) -> bool {
    let (from, to) = match (from, to) {
        (DataType::List(from), DataType::List(to))
        | (DataType::LargeList(from), DataType::LargeList(to)) => {
            (from.data_type(), to.data_type())
        }
        _ => return false,
    };
    let (Some(from_width), Some(to_width)) = (from.primitive_width(), to.primitive_width()) else {
        return false;
    };
    match (from.is_signed_integer(), from.is_unsigned_integer()) {
        (true, _) => to.is_signed_integer() && from_width <= to_width,
        (_, true) => {
            (to.is_unsigned_integer() && from_width <= to_width)
                || (to.is_signed_integer() && from_width < to_width)
        }
        _ => false,
    }
}

// Extract a column from the expression, if it is a column, and we have an index for that column, or None
//
// There's two ways to get a column.  First, the obvious way, is a
// simple column reference (e.g. x = 7).  Second, a more complex way,
// is some kind of projection into a column (e.g. json_get_string(json, '$.name')).
// Third way is nested field access (e.g. get_field(metadata, "status.code"))
fn maybe_indexed_column<'b>(
    expr: &Expr,
    index_info: &'b dyn IndexInformationProvider,
) -> Option<(String, DataType, MultiQueryParserView<'b>)> {
    // First try to extract the full nested column path for get_field expressions
    if let Some(nested_path) = extract_nested_column_path(expr)
        && let Some((data_type, multi)) = index_info.get_index(&nested_path)
        && let Some((parser, data_type)) = multi.select(expr, data_type)
    {
        return Some((nested_path, data_type, parser));
    }

    match expr {
        Expr::Column(col) => {
            let col = col.name.as_str();
            let (data_type, multi) = index_info.get_index(col)?;
            let (parser, data_type) = multi.select(expr, data_type)?;
            Some((col.to_string(), data_type, parser))
        }
        // A child field can be null even when its parent is valid.
        Expr::ScalarFunction(udf) if udf.name() == "get_field" => None,
        Expr::ScalarFunction(udf) => {
            if udf.args.is_empty() {
                return None;
            }
            // Function-specific parsers, such as JSON parsers, bind to the base column.
            let col = maybe_column(&udf.args[0])?;
            let (data_type, multi) = index_info.get_index(col)?;
            let (parser, data_type) = multi.select(expr, data_type)?;
            Some((col.to_string(), data_type, parser))
        }
        // DataFusion's LIKE coercion promotes both operands to a common string type
        // and casts the column to it, and no later pass unwraps that cast the way
        // `unwrap_cast_in_comparison` does for a comparison.  Looking through it is
        // what keeps a LIKE whose pattern is a wider string variant on the index
        // instead of a full scan; restricting it to casts that stay within the string
        // types is what keeps the index answer equal to the original predicate, which
        // matters because an exact answer skips the recheck.  The same holds for a
        // list cast that only widens integer items, which is how a LABEL_LIST column
        // narrower than int64 reaches `array_has`.
        Expr::Cast(cast) => {
            let (column, data_type, parser) = maybe_indexed_column(&cast.expr, index_info)?;
            ((is_plain_string(&data_type) && is_plain_string(cast.field.data_type()))
                || is_lossless_integer_list_cast(&data_type, cast.field.data_type()))
            .then_some((column, data_type, parser))
        }
        _ => None,
    }
}

// Extract a literal scalar value from an expression, if it is a literal, or None
fn maybe_scalar(expr: &Expr, expected_type: &DataType) -> Option<ScalarValue> {
    match expr {
        Expr::Literal(value, _) => safe_coerce_scalar(value, expected_type),
        // Some literals can't be expressed in datafusion's SQL and can only be expressed with
        // a cast.  For example, there is no way to express a fixed-size-binary literal (which is
        // commonly used for UUID).  As a result the expression could look like...
        //
        // col = arrow_cast(value, 'fixed_size_binary(16)')
        //
        // In this case we need to extract the value, apply the cast, and then test the casted value
        Expr::Cast(cast) => match cast.expr.as_ref() {
            Expr::Literal(value, _) => {
                let casted = value.cast_to(cast.field.data_type()).ok()?;
                safe_coerce_scalar(&casted, expected_type)
            }
            _ => None,
        },
        Expr::ScalarFunction(scalar_function) => {
            if scalar_function.name() == "arrow_cast" {
                if scalar_function.args.len() != 2 {
                    return None;
                }
                match (&scalar_function.args[0], &scalar_function.args[1]) {
                    (Expr::Literal(value, _), Expr::Literal(cast_type, _)) => {
                        let target_type = scalar_function
                            .func
                            .return_field_from_args(ReturnFieldArgs {
                                arg_fields: &[
                                    Arc::new(Field::new("expression", value.data_type(), false)),
                                    Arc::new(Field::new("datatype", cast_type.data_type(), false)),
                                ],
                                scalar_arguments: &[Some(value), Some(cast_type)],
                            })
                            .ok()?;
                        let casted = value.cast_to(target_type.data_type()).ok()?;
                        safe_coerce_scalar(&casted, expected_type)
                    }
                    _ => None,
                }
            } else {
                None
            }
        }
        _ => None,
    }
}

// Extract a list of scalar values from an expression, if it is a list of scalar values, or None
fn maybe_scalar_list(exprs: &Vec<Expr>, expected_type: &DataType) -> Option<Vec<ScalarValue>> {
    let mut scalar_values = Vec::with_capacity(exprs.len());
    for expr in exprs {
        match maybe_scalar(expr, expected_type) {
            Some(scalar_val) => {
                scalar_values.push(scalar_val);
            }
            None => {
                return None;
            }
        }
    }
    Some(scalar_values)
}

fn visit_between(
    between: &Between,
    index_info: &dyn IndexInformationProvider,
) -> Option<IndexedExpression> {
    let (column, col_type, query_parser) = maybe_indexed_column(&between.expr, index_info)?;
    let low = maybe_scalar(&between.low, &col_type)?;
    let high = maybe_scalar(&between.high, &col_type)?;

    let indexed_expr =
        query_parser.visit_between(&column, &Bound::Included(low), &Bound::Included(high))?;

    if between.negated {
        indexed_expr.maybe_not()
    } else {
        Some(indexed_expr)
    }
}

fn visit_projected_equality(
    reference: &Expr,
    literals: &[Expr],
    index_info: &dyn IndexInformationProvider,
) -> Option<IndexedExpression> {
    let Expr::ScalarFunction(projection) = reference else {
        return None;
    };
    let column = maybe_column(projection.args.first()?)?;
    let (_, parsers) = index_info.get_index(column)?;
    parsers.visit_projected_equality(column, projection, literals)
}

fn visit_in_list(
    in_list: &InList,
    index_info: &dyn IndexInformationProvider,
) -> Option<IndexedExpression> {
    if !in_list.negated
        && let Some(indexed) = visit_projected_equality(&in_list.expr, &in_list.list, index_info)
    {
        return Some(indexed);
    }
    let (column, col_type, query_parser) = maybe_indexed_column(&in_list.expr, index_info)?;
    let values = maybe_scalar_list(&in_list.list, &col_type)?;

    let indexed_expr = query_parser.visit_in_list(&column, &values)?;

    if in_list.negated {
        indexed_expr.maybe_not()
    } else {
        Some(indexed_expr)
    }
}

fn visit_is_bool(
    expr: &Expr,
    index_info: &dyn IndexInformationProvider,
    value: bool,
) -> Option<IndexedExpression> {
    let (column, col_type, query_parser) = maybe_indexed_column(expr, index_info)?;
    if col_type != DataType::Boolean {
        None
    } else {
        query_parser.visit_is_bool(&column, value)
    }
}

// A column can be a valid indexed expression if the column is boolean (e.g. 'WHERE on_sale')
fn visit_column(
    col: &Expr,
    index_info: &dyn IndexInformationProvider,
) -> Option<IndexedExpression> {
    let (column, col_type, query_parser) = maybe_indexed_column(col, index_info)?;
    if col_type != DataType::Boolean {
        None
    } else {
        query_parser.visit_is_bool(&column, true)
    }
}

fn visit_is_null(
    expr: &Expr,
    index_info: &dyn IndexInformationProvider,
    negated: bool,
) -> Option<IndexedExpression> {
    let (column, col_type, query_parser) = maybe_indexed_column(expr, index_info)?;
    let indexed_expr = query_parser.visit_is_null_for_type(&column, &col_type)?;
    if negated {
        indexed_expr.maybe_not()
    } else {
        Some(indexed_expr)
    }
}

fn visit_comparison(
    expr: &BinaryExpr,
    index_info: &dyn IndexInformationProvider,
) -> Option<IndexedExpression> {
    if expr.op == Operator::Eq
        && let Some(indexed) = visit_projected_equality(
            &expr.left,
            std::slice::from_ref(expr.right.as_ref()),
            index_info,
        )
    {
        return Some(indexed);
    }
    let left_col = maybe_indexed_column(&expr.left, index_info);
    if let Some((column, col_type, query_parser)) = left_col {
        let scalar = maybe_scalar(&expr.right, &col_type)?;
        query_parser.visit_comparison(&column, &scalar, &expr.op)
    } else {
        // Datafusion's query simplifier will canonicalize expressions and so we shouldn't reach this case.  If, for some reason, we
        // do reach this case we can handle it in the future by inverting expr.op and swapping the left and right sides
        None
    }
}

fn maybe_range(
    expr: &BinaryExpr,
    index_info: &dyn IndexInformationProvider,
) -> Option<IndexedExpression> {
    let left_expr = match expr.left.as_ref() {
        Expr::BinaryExpr(binary_expr) => Some(binary_expr),
        _ => None,
    }?;
    let right_expr = match expr.right.as_ref() {
        Expr::BinaryExpr(binary_expr) => Some(binary_expr),
        _ => None,
    }?;

    let (left_col, dt, parser) = maybe_indexed_column(&left_expr.left, index_info)?;
    let right_col = maybe_column(&right_expr.left)?;

    if left_col != right_col {
        return None;
    }

    let left_value = maybe_scalar(&left_expr.right, &dt)?;
    let right_value = maybe_scalar(&right_expr.right, &dt)?;

    let (low, high) = match (left_expr.op, right_expr.op) {
        // x >= a && x <= b
        (Operator::GtEq, Operator::LtEq) => {
            (Bound::Included(left_value), Bound::Included(right_value))
        }
        // x >= a && x < b
        (Operator::GtEq, Operator::Lt) => {
            (Bound::Included(left_value), Bound::Excluded(right_value))
        }
        // x > a && x <= b
        (Operator::Gt, Operator::LtEq) => {
            (Bound::Excluded(left_value), Bound::Included(right_value))
        }
        // x > a && x < b
        (Operator::Gt, Operator::Lt) => (Bound::Excluded(left_value), Bound::Excluded(right_value)),
        // x <= a && x >= b
        (Operator::LtEq, Operator::GtEq) => {
            (Bound::Included(right_value), Bound::Included(left_value))
        }
        // x <= a && x > b
        (Operator::LtEq, Operator::Gt) => {
            (Bound::Excluded(right_value), Bound::Included(left_value))
        }
        // x < a && x >= b
        (Operator::Lt, Operator::GtEq) => {
            (Bound::Included(right_value), Bound::Excluded(left_value))
        }
        // x < a && x > b
        (Operator::Lt, Operator::Gt) => (Bound::Excluded(right_value), Bound::Excluded(left_value)),
        _ => return None,
    };

    parser.visit_between(&left_col, &low, &high)
}

fn combine_and(
    expr: &BinaryExpr,
    left: Option<IndexedExpression>,
    right: Option<IndexedExpression>,
) -> Option<IndexedExpression> {
    match (left, right) {
        (Some(left), Some(right)) => Some(left.and(right)),
        (Some(left), None) => Some(left.refine((*expr.right).clone())),
        (None, Some(right)) => Some(right.refine((*expr.left).clone())),
        (None, None) => None,
    }
}

/// `left = right` or `left != right` between two predicates, as
/// `(left AND right) OR (NOT left AND NOT right)` or
/// `(left AND NOT right) OR (NOT left AND right)`.
///
/// The result is NULL if either `left` or `right` are null, provided that
/// each side reports its NULL rows.
///
/// Each side appears twice, so nested comparisons double the plan per level;
/// past [`MAX_PREDICATE_EQUALITY_SEARCHES`] the comparison is left to the scan.
fn visit_predicate_equality(
    expr: &BinaryExpr,
    left: IndexedExpression,
    right: IndexedExpression,
) -> Option<IndexedExpression> {
    let (left_query, right_query) = (left.scalar_query.as_ref()?, right.scalar_query.as_ref()?);
    let searches = 2 * (left_query.search_count() + right_query.search_count());
    if searches > MAX_PREDICATE_EQUALITY_SEARCHES
        || !left_query.reports_null_rows()
        || !right_query.reports_null_rows()
    {
        return None;
    }
    let not_left = left.clone().maybe_not()?;
    let not_right = right.clone().maybe_not()?;
    if expr.op == Operator::Eq {
        left.and(right).maybe_or(not_left.and(not_right), expr)
    } else {
        left.and(not_right).maybe_or(not_left.and(right), expr)
    }
}

/// Returns the plain column whose NULL values make `predicate` evaluate to NULL.
///
/// Supports a Boolean column, comparisons, `BETWEEN`, or `IN` against non-NULL
/// literals, and `NOT`/`AND`/`OR` combinations that all refer to the same column.
/// Computed expressions, such as JSON accessors, are excluded because they can
/// be NULL even when the underlying column is not.
fn null_where_column_is<'a>(
    predicate: &'a Expr,
    index_info: &dyn IndexInformationProvider,
) -> Option<&'a Expr> {
    let against_literals = |column: &'a Expr, literals: &[&Expr]| {
        if !matches!(column, Expr::Column(_)) {
            return None;
        }
        let (_, column_type, _) = maybe_indexed_column(column, index_info)?;
        literals
            .iter()
            .all(|literal| maybe_scalar(literal, &column_type).is_some_and(|v| !v.is_null()))
            .then_some(column)
    };
    let mut stack = vec![predicate];
    let mut common_column = None;
    while let Some(predicate) = stack.pop() {
        let column = match predicate {
            Expr::Column(_) => predicate,
            Expr::Not(inner) => {
                stack.push(inner);
                continue;
            }
            Expr::BinaryExpr(BinaryExpr {
                left,
                op: Operator::And | Operator::Or,
                right,
            }) => {
                stack.push(right);
                stack.push(left);
                continue;
            }
            Expr::BinaryExpr(BinaryExpr {
                left,
                op:
                    Operator::Eq
                    | Operator::NotEq
                    | Operator::Lt
                    | Operator::LtEq
                    | Operator::Gt
                    | Operator::GtEq,
                right,
            }) => against_literals(left, &[right])?,
            Expr::Between(between) => {
                against_literals(&between.expr, &[&between.low, &between.high])?
            }
            Expr::InList(in_list) => {
                against_literals(&in_list.expr, &in_list.list.iter().collect::<Vec<_>>())?
            }
            _ => return None,
        };
        if common_column.is_some_and(|common| common != column) {
            return None;
        }
        common_column = Some(column);
    }
    common_column
}

/// `predicate IS TRUE`, or `predicate IS FALSE` when `value` is false, for a
/// predicate that is NULL exactly where one indexed column is, such as a
/// Boolean column or a comparison against a non-null literal.
///
/// That makes `IS TRUE` the predicate with the column's NULL rows excluded,
/// which is what tells the two apart once negated: `NOT (x = 1)` drops NULL
/// rows, `NOT ((x = 1) IS TRUE)` keeps them.
fn finish_truth_value(
    predicate: &Expr,
    column: &Expr,
    value: bool,
    matches: IndexedExpression,
    index_info: &dyn IndexInformationProvider,
) -> Option<IndexedExpression> {
    let (column, col_type, query_parser) = maybe_indexed_column(column, index_info)?;
    let not_null = query_parser
        .visit_is_null_for_type(&column, &col_type)
        .and_then(IndexedExpression::maybe_not);
    Some(match not_null {
        Some(not_null) => matches.and(not_null),
        // Without an exact NULL search, recheck the predicate on the candidates.
        None if value => matches.refine(predicate.clone().is_true()),
        None => matches.refine(predicate.clone().is_false()),
    })
}

/// `column IS [NOT] DISTINCT FROM literal`, as `column IS [NOT] NULL` for a NULL
/// literal and as `(column = literal) IS [NOT] TRUE` otherwise.
fn visit_distinct_from(
    expr: &BinaryExpr,
    index_info: &dyn IndexInformationProvider,
) -> Option<IndexedExpression> {
    let is_distinct = expr.op == Operator::IsDistinctFrom;
    if matches!(expr.right.as_ref(), Expr::Literal(value, _) if value.is_null()) {
        return visit_is_null(&expr.left, index_info, is_distinct);
    }
    let equals = BinaryExpr::new(expr.left.clone(), Operator::Eq, expr.right.clone());
    let matches = visit_comparison(&equals, index_info)?;
    let predicate = Expr::BinaryExpr(equals);
    let column = null_where_column_is(&predicate, index_info)?;
    let is_true = finish_truth_value(&predicate, column, true, matches, index_info)?;
    if is_distinct {
        is_true.maybe_not()
    } else {
        Some(is_true)
    }
}

/// `col ~ 'pat'` is `regexp_like(col, 'pat')`; `~*` adds the `i` flag.
fn visit_regex_match(
    expr: &BinaryExpr,
    index_info: &dyn IndexInformationProvider,
) -> Option<IndexedExpression> {
    let (column, data_type, query_parser) = maybe_indexed_column(&expr.left, index_info)?;
    let mut args = vec![expr.left.as_ref().clone(), expr.right.as_ref().clone()];
    if expr.op == Operator::RegexIMatch {
        args.push(Expr::Literal(ScalarValue::Utf8(Some("i".into())), None));
    }
    let regexp_like = datafusion_functions::regex::regexp_like();
    query_parser.visit_scalar_function(&column, &data_type, &regexp_like, &args)
}

fn visit_scalar_fn(
    scalar_fn: &ScalarFunction,
    index_info: &dyn IndexInformationProvider,
) -> Option<IndexedExpression> {
    if scalar_fn.args.is_empty() {
        return None;
    }
    let (col, data_type, query_parser) = maybe_indexed_column(&scalar_fn.args[0], index_info)?;
    query_parser.visit_scalar_function(&col, &data_type, &scalar_fn.func, &scalar_fn.args)
}

fn visit_like_expr(
    like: &Like,
    index_info: &dyn IndexInformationProvider,
) -> Option<IndexedExpression> {
    let (column, col_type, query_parser) = maybe_indexed_column(&like.expr, index_info)?;

    // Extract the pattern as a ScalarValue
    let Expr::Literal(pattern, _) = like.pattern.as_ref() else {
        return None;
    };

    // Every other visitor coerces its operand to the indexed column's type through
    // `maybe_scalar`; LIKE has to as well.  Once the column-side coercion cast is
    // looked through, the pattern can be a wider string variant than the indexed
    // data, and a parser that takes its bound's type from the pattern would emit a
    // bound the index cannot compare against.  A non-string reference (a dictionary
    // column, which the LIKE coercion leaves uncast) keeps its pattern verbatim.
    let pattern = if is_plain_string(&col_type) {
        safe_coerce_scalar(pattern, &col_type)?
    } else {
        pattern.clone()
    };

    query_parser.visit_like(&column, like, &pattern)
}

fn visit_node(expr: &Expr, index_info: &dyn IndexInformationProvider) -> Option<IndexedExpression> {
    enum Step<'a> {
        Visit(&'a Expr),
        Binary(&'a BinaryExpr),
        Not,
        TruthValue {
            predicate: &'a Expr,
            column: &'a Expr,
            value: bool,
            negated: bool,
        },
    }

    // Visit children left-to-right and combine their results on the way back up.
    let mut stack = vec![Step::Visit(expr)];
    let mut results: Vec<Option<IndexedExpression>> = Vec::new();
    while let Some(step) = stack.pop() {
        let result = match step {
            Step::Binary(expr) => {
                let right = results.pop()?;
                let left = results.pop()?;
                match expr.op {
                    Operator::And => combine_and(expr, left, right),
                    Operator::Or => left
                        .zip(right)
                        .and_then(|(left, right)| left.maybe_or(right, expr)),
                    _ => left
                        .zip(right)
                        .and_then(|(left, right)| visit_predicate_equality(expr, left, right)),
                }
            }
            Step::Not => results.pop()?.and_then(IndexedExpression::maybe_not),
            Step::TruthValue {
                predicate,
                column,
                value,
                negated,
            } => results.pop()?.and_then(|matches| {
                let matches = if value { matches } else { matches.maybe_not()? };
                let result = finish_truth_value(predicate, column, value, matches, index_info)?;
                if negated {
                    result.maybe_not()
                } else {
                    Some(result)
                }
            }),
            Step::Visit(expr) => match expr {
                Expr::Alias(alias) => {
                    stack.push(Step::Visit(&alias.expr));
                    continue;
                }
                Expr::Not(inner) => {
                    stack.push(Step::Not);
                    stack.push(Step::Visit(inner));
                    continue;
                }
                Expr::BinaryExpr(binary) => {
                    let direct = match binary.op {
                        Operator::Lt | Operator::LtEq | Operator::Gt | Operator::GtEq => {
                            Some(visit_comparison(binary, index_info))
                        }
                        Operator::Eq => visit_comparison(binary, index_info).map(Some),
                        Operator::NotEq => {
                            visit_comparison(binary, index_info).map(IndexedExpression::maybe_not)
                        }
                        Operator::IsDistinctFrom | Operator::IsNotDistinctFrom => {
                            Some(visit_distinct_from(binary, index_info))
                        }
                        Operator::And => maybe_range(binary, index_info).map(Some),
                        Operator::Or => None,
                        Operator::RegexMatch | Operator::RegexIMatch => {
                            Some(visit_regex_match(binary, index_info))
                        }
                        _ => Some(None),
                    };
                    if let Some(direct) = direct {
                        direct
                    } else {
                        stack.push(Step::Binary(binary));
                        stack.push(Step::Visit(&binary.right));
                        stack.push(Step::Visit(&binary.left));
                        continue;
                    }
                }
                Expr::IsTrue(predicate)
                | Expr::IsFalse(predicate)
                | Expr::IsNotTrue(predicate)
                | Expr::IsNotFalse(predicate) => {
                    let value = matches!(expr, Expr::IsTrue(_) | Expr::IsNotTrue(_));
                    let negated = matches!(expr, Expr::IsNotTrue(_) | Expr::IsNotFalse(_));
                    if let Some(column) = null_where_column_is(predicate, index_info) {
                        if matches!(predicate.as_ref(), Expr::Column(_)) {
                            visit_is_bool(predicate, index_info, value)
                                .and_then(|matches| {
                                    finish_truth_value(
                                        predicate, column, value, matches, index_info,
                                    )
                                })
                                .and_then(|matches| {
                                    if negated {
                                        matches.maybe_not()
                                    } else {
                                        Some(matches)
                                    }
                                })
                        } else {
                            stack.push(Step::TruthValue {
                                predicate,
                                column,
                                value,
                                negated,
                            });
                            stack.push(Step::Visit(predicate));
                            continue;
                        }
                    } else {
                        None
                    }
                }
                Expr::Between(between) => visit_between(between, index_info),
                Expr::Column(_) => visit_column(expr, index_info),
                Expr::InList(in_list) => visit_in_list(in_list, index_info),
                Expr::IsNull(inner) => visit_is_null(inner, index_info, false),
                Expr::IsNotNull(inner) => {
                    // `regexp_match` returns a list and reaches here as an IS NOT NULL check.
                    if let Expr::ScalarFunction(scalar_fn) = inner.as_ref()
                        && scalar_fn.func.name() == "regexp_match"
                    {
                        visit_scalar_fn(scalar_fn, index_info)
                    } else {
                        visit_is_null(inner, index_info, true)
                    }
                }
                Expr::ScalarFunction(scalar_fn) => visit_scalar_fn(scalar_fn, index_info),
                Expr::Like(like) if !like.negated => visit_like_expr(like, index_info),
                _ => None,
            },
        };
        results.push(result);
    }
    results.pop().flatten()
}

/// A trait to be used in `apply_scalar_indices` to inform the function which columns are indexeds
pub trait IndexInformationProvider {
    /// Check if an index exists for `col` and, if so, return the data type of col
    /// as well as a query parser that can parse queries for that column
    fn get_index(&self, col: &str) -> Option<(&DataType, &MultiQueryParser)>;

    /// The set of fragments covered by `(column, index_name)`.
    ///
    /// Returns `None` when the provider doesn't know — callers must treat
    /// that as "coverage unknown" rather than "covers everything". The
    /// default implementation always returns `None`, so providers that
    /// haven't been updated cannot accidentally claim full coverage.
    fn fragment_bitmap(&self, _column: &str, _index_name: &str) -> Option<RoaringBitmap> {
        None
    }

    /// Planners for indices keyed on more than one column. The default has none.
    fn planners(&self) -> &[Box<dyn ScalarIndexPlanner>] {
        &[]
    }
}

/// Attempt to split a filter expression into a search of scalar indexes and an
///   optional post-search refinement query
///
/// The module docs describe how planners and per-column parsers share a filter.
///
/// # Errors
///
/// Returns [`Error::Internal`] when a planner returns a plan whose consumed
/// conjuncts are empty, repeated, or not among the conjuncts it was offered.
/// Rejects filters whose remaining nesting is too deep for recursive execution.
pub fn apply_scalar_indices(
    expr: Expr,
    index_info: &dyn IndexInformationProvider,
) -> Result<IndexedExpression> {
    apply_normalized_scalar_indices(normalize_filter(expr)?, index_info)
}

fn apply_normalized_scalar_indices(
    expr: Expr,
    index_info: &dyn IndexInformationProvider,
) -> Result<IndexedExpression> {
    let mut result = match apply_index_planners(&expr, index_info)? {
        Some(planned) => planned,
        None => visit_node(&expr, index_info).unwrap_or(IndexedExpression::refine_only(expr)),
    };
    if let Some(query) = result.scalar_query.as_mut() {
        populate_fragment_bitmaps(query, index_info)?;
    }
    if let Some(refine) = result.refine_expr.take() {
        result.refine_expr = Some(normalize_filter(refine)?);
    }
    Ok(result)
}

fn apply_index_planners(
    expr: &Expr,
    index_info: &dyn IndexInformationProvider,
) -> Result<Option<IndexedExpression>> {
    let planners = index_info.planners();
    let mut root = expr;
    while let Expr::Alias(alias) = root {
        root = alias.expr.as_ref();
    }
    let root_is_or_not = matches!(
        root,
        Expr::Not(_)
            | Expr::BinaryExpr(BinaryExpr {
                op: Operator::Or,
                ..
            })
    );
    if planners.is_empty() || (root_is_or_not && column_names_in_expr(root).len() > 1) {
        return Ok(None);
    }
    let conjuncts = split_conjunction(root)
        .into_iter()
        .cloned()
        .collect::<Vec<_>>();
    let mut best: Option<(usize, ScalarIndexSearch, Vec<bool>)> = None;
    for planner in planners {
        let Some(plan) = planner.plan(&conjuncts) else {
            continue;
        };
        let consumed = consumed_mask(&conjuncts, &plan)?;
        let count = plan.consumed.len();
        let search = plan.search;
        let wins = best.as_ref().is_none_or(|(best_count, best_search, _)| {
            (count, Reverse(&search.index_name)) > (*best_count, Reverse(&best_search.index_name))
        });
        if wins {
            best = Some((count, search, consumed));
        }
    }
    let Some((_, search, consumed)) = best else {
        return Ok(None);
    };
    let planned = IndexedExpression {
        scalar_query: Some(ScalarIndexExpr::Query(search)),
        refine_expr: None,
    };
    let rest = conjunction(
        conjuncts
            .into_iter()
            .zip(consumed)
            .filter_map(|(conjunct, consumed)| (!consumed).then_some(conjunct)),
    );
    let Some(rest) = rest else {
        return Ok(Some(planned));
    };
    let rest = normalize_filter(rest)?;
    let rest = visit_node(&rest, index_info).unwrap_or(IndexedExpression::refine_only(rest));
    Ok(Some(planned.and(rest)))
}

fn consumed_mask(conjuncts: &[Expr], plan: &ScalarIndexPlan) -> Result<Vec<bool>> {
    let index_name = &plan.search.index_name;
    if plan.consumed.is_empty() {
        return Err(Error::internal(format!(
            "Scalar index planner for '{index_name}' returned a plan that consumes no conjuncts"
        )));
    }
    let mut consumed = vec![false; conjuncts.len()];
    for conjunct in &plan.consumed {
        match conjuncts
            .iter()
            .position(|offered| std::ptr::eq(offered, *conjunct))
        {
            Some(position) if !consumed[position] => consumed[position] = true,
            _ => {
                return Err(Error::internal(format!(
                    "Scalar index planner for '{index_name}' consumed `{conjunct}`, which is not a distinct member of the {} conjuncts it was offered",
                    conjuncts.len()
                )));
            }
        }
    }
    Ok(consumed)
}

/// Walk a [`ScalarIndexExpr`] and fill in `fragment_bitmap` on each leaf from
/// the `index_info` provider. Leaves the bitmap as `None` if the provider
/// can't answer.
fn populate_fragment_bitmaps(
    expr: &mut ScalarIndexExpr,
    index_info: &dyn IndexInformationProvider,
) -> Result<()> {
    let mut stack = vec![(expr, 1)];
    while let Some((expr, depth)) = stack.pop() {
        if depth > MAX_FILTER_DEPTH {
            return Err(Error::invalid_input(format!(
                "scalar index expression nesting exceeds {MAX_FILTER_DEPTH} levels"
            )));
        }
        match expr {
            ScalarIndexExpr::Not(inner) => stack.push((inner, depth + 1)),
            ScalarIndexExpr::And(lhs, rhs) | ScalarIndexExpr::Or(lhs, rhs) => {
                stack.push((rhs, depth + 1));
                stack.push((lhs, depth + 1));
            }
            ScalarIndexExpr::Query(search) => {
                search.fragment_bitmap =
                    index_info.fragment_bitmap(&search.column, &search.index_name);
            }
        }
    }
    Ok(())
}

#[derive(Clone, Default, Debug)]
pub struct FilterPlan {
    pub index_query: Option<ScalarIndexExpr>,
    /// True if the index query is guaranteed to return exact results
    pub skip_recheck: bool,
    pub refine_expr: Option<Expr>,
    pub full_expr: Option<Expr>,
}

impl FilterPlan {
    pub fn empty() -> Self {
        Self {
            index_query: None,
            skip_recheck: true,
            refine_expr: None,
            full_expr: None,
        }
    }

    pub fn new_refine_only(expr: Expr) -> Self {
        Self {
            index_query: None,
            skip_recheck: true,
            refine_expr: Some(expr.clone()),
            full_expr: Some(expr),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.refine_expr.is_none() && self.index_query.is_none()
    }

    pub fn all_columns(&self) -> Vec<String> {
        self.full_expr
            .as_ref()
            .map(column_names_in_expr)
            .unwrap_or_default()
    }

    pub fn refine_columns(&self) -> Vec<String> {
        self.refine_expr
            .as_ref()
            .map(column_names_in_expr)
            .unwrap_or_default()
    }

    /// Return true if this has a refine step, regardless of the status of prefilter
    pub fn has_refine(&self) -> bool {
        self.refine_expr.is_some()
    }

    /// Return true if this has a scalar index query
    pub fn has_index_query(&self) -> bool {
        self.index_query.is_some()
    }

    pub fn has_any_filter(&self) -> bool {
        self.refine_expr.is_some() || self.index_query.is_some()
    }

    pub fn make_refine_only(&mut self) {
        self.index_query = None;
        self.refine_expr = self.full_expr.clone();
    }

    /// Return true if there is no refine or recheck of any kind and there is an index query
    pub fn is_exact_index_search(&self) -> bool {
        self.index_query.is_some() && self.refine_expr.is_none() && self.skip_recheck
    }
}

/// Determine how to apply a provided filter
///
/// The filter is split into a portion that can be satisfied by an index
/// search (of one or more indices) and a refine portion that must be applied
/// after the index search.
///
/// `filter` should already be optimized (e.g. by `Planner::optimize_expr` in
/// `lance-datafusion`), since index matching relies on the simplified and
/// type-coerced form of the expression.
pub fn create_filter_plan(
    filter: Expr,
    index_info: &dyn IndexInformationProvider,
    use_scalar_index: bool,
) -> Result<FilterPlan> {
    let filter = normalize_filter(filter)?;
    if use_scalar_index {
        let indexed_expr = apply_normalized_scalar_indices(filter.clone(), index_info)?;
        let mut skip_recheck = false;
        if let Some(scalar_query) = indexed_expr.scalar_query.as_ref() {
            skip_recheck = !scalar_query.needs_recheck();
        }
        Ok(FilterPlan {
            index_query: indexed_expr.scalar_query,
            refine_expr: indexed_expr.refine_expr,
            full_expr: Some(filter),
            skip_recheck,
        })
    } else {
        Ok(FilterPlan {
            index_query: None,
            skip_recheck: true,
            refine_expr: Some(filter.clone()),
            full_expr: Some(filter),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering as AtomicOrdering},
    };

    use arrow_array::{
        Array, ArrayRef, BooleanArray, Int64Array, RecordBatch, StructArray,
        TimestampMicrosecondArray,
    };
    use arrow_schema::{Field, Fields, Schema};
    use chrono::Utc;
    use datafusion::physical_plan::SendableRecordBatchStream;
    use datafusion_common::{Column, DFSchema};
    use datafusion_expr::simplify::SimplifyContext;
    use lance_core::deepsize::DeepSizeOf;
    use lance_core::utils::row_addr_remap::RowAddrRemap;
    use lance_datafusion::exec::{LanceExecutionOptions, get_session_context};
    use lance_datafusion::planner::Planner;
    use lance_select::NullableRowAddrMask;
    use lance_select::result::IndexExprResultWireFormat;
    use lance_select::{NullableRowAddrSet, RowAddrTreeMap};
    use roaring::RoaringBitmap;
    use rstest::rstest;

    use crate::metrics::NoOpMetricsCollector;
    use crate::scalar::registry::ScalarIndexPlugin;
    use crate::scalar::{
        CreatedIndex, IndexStore, OldIndexDataFilter, ScalarIndexParams, SearchOptions,
        SearchResult, UpdateCriteria,
        json::{JsonQuery, JsonQueryParser},
    };
    use crate::{Index, IndexType};
    use datafusion_expr::{col, lit};

    use super::filter_depth::exceeds_filter_depth;
    use super::*;

    fn nullable_mask(selected: &[u64], nulls: &[u64]) -> NullableRowAddrMask {
        NullableRowAddrMask::AllowList(NullableRowAddrSet::new(
            selected.iter().copied().collect(),
            nulls.iter().copied().collect(),
        ))
    }

    #[rstest]
    #[case::and(false)]
    #[case::or(true)]
    fn exact_owned_boolean_composition_preserves_nulls(#[case] is_or: bool) {
        let lhs = nullable_mask(&[0, 1, 2], &[1]);
        let rhs = nullable_mask(&[1, 2, 3], &[3]);
        let exact_lhs = EvaluatedIndexExpr::ExactOwned(lhs.clone(), MaskDomain::RowAddress);
        let exact_rhs = EvaluatedIndexExpr::ExactOwned(rhs.clone(), MaskDomain::RowAddress);
        let public_lhs = NullableIndexExprResult::exact(lhs);
        let public_rhs = NullableIndexExprResult::exact(rhs);
        let (owned, expected) = if is_or {
            (!(exact_lhs | exact_rhs), !(public_lhs | public_rhs))
        } else {
            (!(exact_lhs & exact_rhs), !(public_lhs & public_rhs))
        };
        assert!(matches!(&owned, EvaluatedIndexExpr::ExactOwned(..)));
        let actual = owned.drop_nulls();
        let expected = expected.drop_nulls();
        assert!(actual.is_exact());
        assert_eq!(actual.lower, expected.lower);
        assert_eq!(actual.upper, expected.upper);
    }

    enum BoundShape {
        AtMost,
        AtLeast,
        Refined,
    }

    #[rstest]
    #[case::at_most_and(BoundShape::AtMost, false)]
    #[case::at_most_or(BoundShape::AtMost, true)]
    #[case::at_least_and(BoundShape::AtLeast, false)]
    #[case::at_least_or(BoundShape::AtLeast, true)]
    #[case::refined_and(BoundShape::Refined, false)]
    #[case::refined_or(BoundShape::Refined, true)]
    fn mixed_bounds_keep_the_existing_endpoint_algebra(
        #[case] shape: BoundShape,
        #[case] is_or: bool,
    ) {
        let exact = nullable_mask(&[0, 1, 2], &[1]);
        let bound = nullable_mask(&[1, 2, 3], &[3]);
        let bounds = match shape {
            BoundShape::AtMost => NullableIndexExprResult::at_most(bound),
            BoundShape::AtLeast => NullableIndexExprResult::at_least(bound),
            BoundShape::Refined => NullableIndexExprResult::new(nullable_mask(&[2], &[]), bound),
        };
        let expected_exact = NullableIndexExprResult::exact(exact.clone());
        let expected_bounds = bounds.clone();
        let exact = EvaluatedIndexExpr::ExactOwned(exact, MaskDomain::RowAddress);
        let bounds = EvaluatedIndexExpr::Bounds(bounds);
        let (actual, expected) = if is_or {
            (!(exact | bounds), !(expected_exact | expected_bounds))
        } else {
            (!(exact & bounds), !(expected_exact & expected_bounds))
        };
        assert!(matches!(&actual, EvaluatedIndexExpr::Bounds(_)));
        let actual = actual.into_nullable();
        assert_eq!(actual.is_exact(), expected.is_exact());
        assert_eq!(actual.lower, expected.lower);
        assert_eq!(actual.upper, expected.upper);
        assert_eq!(
            EvaluatedIndexExpr::Bounds(actual).into_prefilter(),
            (expected.drop_nulls().upper, MaskDomain::RowAddress)
        );
    }

    #[derive(Debug, DeepSizeOf)]
    struct EvaluationIndex {
        rows: NullableRowAddrSet,
        is_row_address: bool,
        tracked_nulls: Mutex<Vec<bool>>,
    }

    #[async_trait]
    impl Index for EvaluationIndex {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn as_index(self: Arc<Self>) -> Arc<dyn Index> {
            self
        }

        fn statistics(&self) -> Result<serde_json::Value> {
            Ok(serde_json::json!({}))
        }

        async fn prewarm(&self) -> Result<()> {
            Ok(())
        }

        fn index_type(&self) -> IndexType {
            IndexType::Bitmap
        }

        async fn calculate_included_frags(&self) -> Result<RoaringBitmap> {
            Ok([0].into_iter().collect())
        }
    }

    #[async_trait]
    impl ScalarIndex for EvaluationIndex {
        async fn search(
            &self,
            query: &dyn AnyQuery,
            metrics: &dyn MetricsCollector,
        ) -> Result<SearchResult> {
            self.search_with_options(query, SearchOptions::default(), metrics)
                .await
        }

        async fn search_with_options(
            &self,
            _query: &dyn AnyQuery,
            options: SearchOptions,
            _metrics: &dyn MetricsCollector,
        ) -> Result<SearchResult> {
            self.tracked_nulls
                .lock()
                .unwrap()
                .push(options.track_nulls());
            let rows = if options.track_nulls() {
                self.rows.clone()
            } else {
                NullableRowAddrSet::new(self.rows.true_rows(), RowAddrTreeMap::new())
            };
            Ok(SearchResult::Exact(rows))
        }

        fn results_are_row_addresses(&self) -> bool {
            self.is_row_address
        }

        fn can_remap(&self) -> bool {
            false
        }

        async fn remap(
            &self,
            _mapping: &RowAddrRemap,
            _dest_store: &dyn IndexStore,
        ) -> Result<CreatedIndex> {
            Err(Error::not_supported("Expression fixture is read-only"))
        }

        async fn update(
            &self,
            _new_data: SendableRecordBatchStream,
            _dest_store: &dyn IndexStore,
            _old_data_filter: Option<OldIndexDataFilter>,
        ) -> Result<CreatedIndex> {
            Err(Error::not_supported("Expression fixture is read-only"))
        }

        fn update_criteria(&self) -> UpdateCriteria {
            unreachable!("Expression fixture is read-only")
        }

        fn derive_index_params(&self) -> Result<ScalarIndexParams> {
            Err(Error::not_supported(
                "Expression fixture has no durable parameters",
            ))
        }
    }

    struct EvaluationLoader {
        row_address_index: Arc<EvaluationIndex>,
        row_id_index: Arc<EvaluationIndex>,
        translations: AtomicUsize,
    }

    fn shifted_mask(mask: NullableRowAddrMask) -> NullableRowAddrMask {
        let shift =
            |rows: &RowAddrTreeMap| rows.clone().into_addr_iter().map(|row| row + 100).collect();
        match mask {
            NullableRowAddrMask::AllowList(set) => NullableRowAddrMask::AllowList(
                NullableRowAddrSet::new(shift(set.selected_rows()), shift(set.null_rows())),
            ),
            NullableRowAddrMask::BlockList(set) => NullableRowAddrMask::BlockList(
                NullableRowAddrSet::new(shift(set.selected_rows()), shift(set.null_rows())),
            ),
        }
    }

    #[async_trait]
    impl ScalarIndexLoader for EvaluationLoader {
        async fn load_index(
            &self,
            _column: &str,
            index_name: &str,
            _metrics: &dyn MetricsCollector,
        ) -> Result<Arc<dyn ScalarIndex>> {
            if index_name == "address_idx" {
                Ok(self.row_address_index.clone())
            } else {
                Ok(self.row_id_index.clone())
            }
        }

        async fn row_id_result_to_row_addrs(
            &self,
            result: NullableIndexExprResult,
        ) -> Result<NullableIndexExprResult> {
            self.translations.fetch_add(1, AtomicOrdering::Relaxed);
            assert_eq!(result.domain, MaskDomain::RowId);
            result
                .try_map(|mask| std::future::ready(Ok(shifted_mask(mask))))
                .await
                .map(|result| result.with_domain(MaskDomain::RowAddress))
        }
    }

    #[tokio::test]
    async fn prefilter_matches_upper_and_preserves_recursive_not_and_translation() {
        let index = |is_row_address, selected: u64, null: u64| {
            Arc::new(EvaluationIndex {
                rows: NullableRowAddrSet::new(
                    [selected, null].into_iter().collect(),
                    [null].into_iter().collect(),
                ),
                is_row_address,
                tracked_nulls: Mutex::new(Vec::new()),
            })
        };
        let loader = EvaluationLoader {
            row_address_index: index(true, 102, 101),
            row_id_index: index(false, 0, 1),
            translations: AtomicUsize::new(0),
        };
        let leaf = |name: &str| {
            ScalarIndexExpr::Query(ScalarIndexSearch {
                column: "x".into(),
                index_name: name.into(),
                index_type: "Bitmap".into(),
                query: Arc::new(SargableQuery::Equals(ScalarValue::Int64(Some(7)))),
                needs_recheck: false,
                fragment_bitmap: None,
            })
        };
        let row_ids = leaf("id_idx");
        let row_addresses = leaf("address_idx");
        let expr = ScalarIndexExpr::Not(Box::new(ScalarIndexExpr::Or(
            Box::new(row_ids.clone()),
            Box::new(ScalarIndexExpr::And(
                Box::new(row_addresses.clone()),
                Box::new(row_addresses.clone()),
            )),
        )));
        let metrics = NoOpMetricsCollector;
        let (candidates, domain) = expr.evaluate_prefilter(&loader, &metrics).await.unwrap();
        let evaluated = expr.evaluate(&loader, &metrics).await.unwrap();
        let nullable = expr.evaluate_nullable(&loader, &metrics).await.unwrap();
        assert_eq!(domain, MaskDomain::RowAddress);
        assert_eq!(evaluated.domain, domain);
        assert!(evaluated.is_exact());
        assert_eq!(candidates, evaluated.upper);
        assert_eq!(candidates, nullable.drop_nulls().upper);
        assert!(!candidates.selected(100));
        assert!(!candidates.selected(101));
        assert!(!candidates.selected(102));
        assert!(candidates.selected(103));
        assert_eq!(
            *loader.row_id_index.tracked_nulls.lock().unwrap(),
            [true; 3]
        );
        assert_eq!(
            *loader.row_address_index.tracked_nulls.lock().unwrap(),
            [true; 3]
        );
        assert_eq!(loader.translations.load(AtomicOrdering::Relaxed), 3);

        for (leaf, domain) in [
            (row_ids, MaskDomain::RowId),
            (row_addresses, MaskDomain::RowAddress),
        ] {
            let owned = leaf
                .evaluate_with_options(&loader, &metrics, false)
                .await
                .unwrap();
            assert!(matches!(owned, EvaluatedIndexExpr::ExactOwned(_, actual) if actual == domain));
        }
        assert_eq!(loader.translations.load(AtomicOrdering::Relaxed), 3);
    }

    struct ColInfo {
        data_type: DataType,
        parser: Box<MultiQueryParser>,
    }

    fn f16_scalar(value: f32) -> ScalarValue {
        ScalarValue::Float16(Some(half::f16::from_f32(value)))
    }

    impl ColInfo {
        fn new(data_type: DataType, parser: Box<dyn ScalarQueryParser>) -> Self {
            Self {
                data_type,
                parser: Box::new(MultiQueryParser::single(parser)),
            }
        }

        fn with_multi(data_type: DataType, parser: Box<MultiQueryParser>) -> Self {
            Self { data_type, parser }
        }
    }

    struct MockIndexInfoProvider {
        indexed_columns: HashMap<String, ColInfo>,
    }

    impl MockIndexInfoProvider {
        fn new(indexed_columns: Vec<(&str, ColInfo)>) -> Self {
            Self {
                indexed_columns: HashMap::from_iter(
                    indexed_columns
                        .into_iter()
                        .map(|(s, ty)| (s.to_string(), ty)),
                ),
            }
        }
    }

    impl IndexInformationProvider for MockIndexInfoProvider {
        fn get_index(&self, col: &str) -> Option<(&DataType, &MultiQueryParser)> {
            self.indexed_columns
                .get(col)
                .map(|col_info| (&col_info.data_type, col_info.parser.as_ref()))
        }
    }

    fn check(
        index_info: &dyn IndexInformationProvider,
        expr: &str,
        expected: Option<IndexedExpression>,
        optimize: bool,
    ) {
        let schema = Schema::new(vec![
            Field::new("color", DataType::Utf8, false),
            Field::new("size", DataType::Float32, false),
            Field::new("aisle", DataType::UInt32, false),
            Field::new("on_sale", DataType::Boolean, false),
            Field::new("price", DataType::Float32, false),
            Field::new("json", DataType::LargeBinary, false),
        ]);
        check_with_schema(index_info, expr, expected, optimize, schema);
    }

    fn check_with_schema(
        index_info: &dyn IndexInformationProvider,
        expr: &str,
        expected: Option<IndexedExpression>,
        optimize: bool,
        schema: Schema,
    ) {
        let df_schema: DFSchema = schema.try_into().unwrap();

        let ctx = get_session_context(&LanceExecutionOptions::default());
        let state = ctx.state();
        let mut expr = state.create_logical_expr(expr, &df_schema).unwrap();
        if optimize {
            let simplify_context = SimplifyContext::builder()
                .with_schema(Arc::new(df_schema))
                .with_query_execution_start_time(Some(Utc::now()))
                .build();
            let simplifier =
                datafusion::optimizer::simplify_expressions::ExprSimplifier::new(simplify_context);
            expr = simplifier.simplify(expr).unwrap();
        }

        let actual = apply_scalar_indices(expr.clone(), index_info).unwrap();
        if let Some(expected) = expected {
            assert_eq!(actual, expected);
        } else {
            assert!(actual.scalar_query.is_none());
            assert_eq!(actual.refine_expr.unwrap(), expr);
        }
    }

    fn check_no_index(index_info: &dyn IndexInformationProvider, expr: &str) {
        check(index_info, expr, None, false)
    }

    fn check_simple(
        index_info: &dyn IndexInformationProvider,
        expr: &str,
        col: &str,
        query: impl AnyQuery,
    ) {
        check(
            index_info,
            expr,
            Some(IndexedExpression::index_query(
                col.to_string(),
                format!("{}_idx", col),
                "BTree".to_string(),
                Arc::new(query),
            )),
            false,
        )
    }

    fn check_range(
        index_info: &dyn IndexInformationProvider,
        expr: &str,
        col: &str,
        query: SargableQuery,
    ) {
        check(
            index_info,
            expr,
            Some(IndexedExpression::index_query(
                col.to_string(),
                format!("{}_idx", col),
                "BTree".to_string(),
                Arc::new(query),
            )),
            true,
        )
    }

    /// `on_sale = value AND NOT on_sale IS NULL`, negated when `negated`.
    fn check_is_truth_value(
        index_info: &dyn IndexInformationProvider,
        expr: &str,
        value: bool,
        negated: bool,
    ) {
        let query = |query| {
            IndexedExpression::index_query(
                "on_sale".to_string(),
                "on_sale_idx".to_string(),
                "BTree".to_string(),
                Arc::new(query),
            )
        };
        let not_null = query(SargableQuery::IsNull()).maybe_not().unwrap();
        let is_value =
            query(SargableQuery::Equals(ScalarValue::Boolean(Some(value)))).and(not_null);
        let expected = if negated {
            is_value.maybe_not().unwrap()
        } else {
            is_value
        };
        check(index_info, expr, Some(expected), false)
    }

    fn check_simple_negated(
        index_info: &dyn IndexInformationProvider,
        expr: &str,
        col: &str,
        query: SargableQuery,
    ) {
        check(
            index_info,
            expr,
            Some(
                IndexedExpression::index_query(
                    col.to_string(),
                    format!("{}_idx", col),
                    "BTree".to_string(),
                    Arc::new(query),
                )
                .maybe_not()
                .unwrap(),
            ),
            false,
        )
    }

    #[rstest]
    #[case::list(DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))))]
    #[case::large_list(DataType::LargeList(Arc::new(Field::new("item", DataType::Utf8, true))))]
    fn test_label_list_query_parser(#[case] label_type: DataType) {
        let index_info = MockIndexInfoProvider::new(vec![(
            "labels",
            ColInfo::new(
                label_type.clone(),
                Box::new(LabelListQueryParser::new(
                    "labels_idx".to_string(),
                    "LabelList".to_string(),
                )),
            ),
        )]);
        let schema = Schema::new(vec![Field::new("labels", label_type, true)]);

        check_with_schema(
            &index_info,
            "array_has_any(labels, ['distributed'])",
            Some(IndexedExpression::index_query(
                "labels".to_string(),
                "labels_idx".to_string(),
                "LabelList".to_string(),
                Arc::new(LabelListQuery::HasAnyLabel(vec![ScalarValue::Utf8(Some(
                    "distributed".to_string(),
                ))])),
            )),
            true,
            schema,
        );
    }

    #[rstest]
    #[case::list(DataType::List(Arc::new(Field::new(
        "item",
        DataType::List(Arc::new(Field::new("item", DataType::Int64, true))),
        true,
    ))))]
    #[case::large_list(DataType::LargeList(Arc::new(Field::new(
        "item",
        DataType::List(Arc::new(Field::new("item", DataType::Int64, true))),
        true,
    ))))]
    fn test_label_list_nested_item(#[case] label_type: DataType) {
        let index_info = MockIndexInfoProvider::new(vec![(
            "labels",
            ColInfo::new(
                label_type.clone(),
                Box::new(LabelListQueryParser::new(
                    "labels_idx".to_string(),
                    "LabelList".to_string(),
                )),
            ),
        )]);
        let schema = Schema::new(vec![Field::new("labels", label_type, true)]);

        // Nested item types must not produce a scalar index query.
        check_with_schema(
            &index_info,
            "array_has_any(labels, [[1]])",
            None,
            true,
            schema,
        );
    }

    fn label_list_index_info(label_type: &DataType) -> MockIndexInfoProvider {
        MockIndexInfoProvider::new(vec![(
            "labels",
            ColInfo::new(
                label_type.clone(),
                Box::new(LabelListQueryParser::new(
                    "labels_idx".to_string(),
                    "LabelList".to_string(),
                )),
            ),
        )])
    }

    fn plan_label_list_filter(label_type: DataType, filter: &str) -> FilterPlan {
        let index_info = label_list_index_info(&label_type);
        let planner = Planner::new(Arc::new(Schema::new(vec![Field::new(
            "labels", label_type, true,
        )])));
        let expr = planner.parse_filter(filter).unwrap();
        create_filter_plan(planner.optimize_expr(expr).unwrap(), &index_info, true).unwrap()
    }

    // DataFusion types the literal list as Int64 and casts a narrower integer column
    // to match, so the parser only sees the column through a `Cast`.
    #[rstest]
    #[case::int8(DataType::Int8, ScalarValue::Int8(Some(5)), ScalarValue::Int8(Some(7)))]
    #[case::int32(
        DataType::Int32,
        ScalarValue::Int32(Some(5)),
        ScalarValue::Int32(Some(7))
    )]
    #[case::uint8(
        DataType::UInt8,
        ScalarValue::UInt8(Some(5)),
        ScalarValue::UInt8(Some(7))
    )]
    #[case::uint32(
        DataType::UInt32,
        ScalarValue::UInt32(Some(5)),
        ScalarValue::UInt32(Some(7))
    )]
    fn test_label_list_integer_items_narrower_than_int64(
        #[case] item_type: DataType,
        #[case] first: ScalarValue,
        #[case] second: ScalarValue,
        #[values(false, true)] large: bool,
    ) {
        let item = Arc::new(Field::new("item", item_type, true));
        let label_type = if large {
            DataType::LargeList(item)
        } else {
            DataType::List(item)
        };
        let expected_any = LabelListQuery::HasAnyLabel(vec![first.clone(), second.clone()]);
        let expected_all = LabelListQuery::HasAllLabels(vec![first.clone(), second]);
        for (filter, expected) in [
            (
                "array_has(labels, 5)",
                LabelListQuery::HasAnyLabel(vec![first]),
            ),
            ("array_has_any(labels, [5, 7])", expected_any),
            ("array_has_all(labels, [5, 7])", expected_all),
        ] {
            let plan = plan_label_list_filter(label_type.clone(), filter);
            let Some(ScalarIndexExpr::Query(search)) = plan.index_query.as_ref() else {
                panic!("{filter} did not use the index: {:?}", plan.index_query);
            };
            assert_eq!(search.index_name, "labels_idx");
            assert_eq!(
                search.query.as_any().downcast_ref::<LabelListQuery>(),
                Some(&expected),
                "{filter}"
            );
        }
    }

    // A literal outside the item type's range cannot be answered by the index:
    // coercing it to the item type would turn it into NULL, and the index would
    // match rows with NULL items instead of nothing.
    #[rstest]
    #[case::int32_array_has("array_has(labels, 3000000000)")]
    #[case::int32_array_has_any("array_has_any(labels, [1, 3000000000])")]
    #[case::int32_array_has_all("array_has_all(labels, [1, 3000000000])")]
    fn test_label_list_integer_literal_out_of_item_range(#[case] filter: &str) {
        let label_type = DataType::List(Arc::new(Field::new("item", DataType::Int32, true)));
        let plan = plan_label_list_filter(label_type, filter);

        assert!(plan.index_query.is_none(), "{filter}");
        assert!(plan.refine_expr.is_some());
    }

    #[test]
    fn test_label_list_lossless_integer_cast() {
        let list = |item_type| DataType::List(Arc::new(Field::new("item", item_type, true)));
        let large = |item_type| DataType::LargeList(Arc::new(Field::new("item", item_type, true)));
        assert!(is_lossless_integer_list_cast(
            &list(DataType::Int32),
            &list(DataType::Int64)
        ));
        assert!(is_lossless_integer_list_cast(
            &large(DataType::UInt32),
            &large(DataType::Int64)
        ));
        assert!(is_lossless_integer_list_cast(
            &list(DataType::UInt8),
            &list(DataType::UInt64)
        ));
        // These change values or the type of the items.
        assert!(!is_lossless_integer_list_cast(
            &list(DataType::Int64),
            &list(DataType::Int32)
        ));
        assert!(!is_lossless_integer_list_cast(
            &list(DataType::UInt64),
            &list(DataType::Int64)
        ));
        assert!(!is_lossless_integer_list_cast(
            &list(DataType::Int32),
            &list(DataType::UInt64)
        ));
        assert!(!is_lossless_integer_list_cast(
            &list(DataType::Int32),
            &list(DataType::Float64)
        ));
        assert!(!is_lossless_integer_list_cast(
            &list(DataType::Int32),
            &large(DataType::Int64)
        ));
    }

    /// A filter on a nested column uses the index on that column, whatever the
    /// index type. The rows are right without the index, so only the plan shows
    /// that it is left out.
    #[rstest]
    #[case::btree(
        DataType::Int32,
        Box::new(SargableQueryParser::new("idx".to_string(), "BTree".to_string(), false)),
        "user_profile.basic.value > 900",
        Arc::new(SargableQuery::Range(
            Bound::Excluded(ScalarValue::Int32(Some(900))),
            Bound::Unbounded,
        ))
    )]
    #[case::bloom_filter(
        DataType::Int32,
        Box::new(BloomFilterQueryParser::new("idx".to_string(), "BloomFilter".to_string(), true)),
        "user_profile.basic.value = 900",
        Arc::new(BloomFilterQuery::Equals(ScalarValue::Int32(Some(900))))
    )]
    #[case::bloom_filter_is_null(
        DataType::Int32,
        Box::new(BloomFilterQueryParser::new("idx".to_string(), "BloomFilter".to_string(), true)),
        "user_profile.basic.value IS NULL",
        Arc::new(BloomFilterQuery::IsNull())
    )]
    #[case::label_list(
        DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
        Box::new(LabelListQueryParser::new("idx".to_string(), "LabelList".to_string())),
        "array_has_any(user_profile.basic.value, ['a'])",
        Arc::new(LabelListQuery::HasAnyLabel(vec![ScalarValue::Utf8(Some("a".to_string()))]))
    )]
    #[case::text(
        DataType::Utf8,
        Box::new(TextQueryParser::new("idx".to_string(), "NGram".to_string(), true, true, 3)),
        "contains(user_profile.basic.value, 'lance')",
        Arc::new(TextQuery::StringContains("lance".to_string()))
    )]
    #[case::fts(
        DataType::Utf8,
        Box::new(FtsQueryParser::new("idx".to_string(), "Inverted".to_string())),
        "contains_tokens(user_profile.basic.value, 'lance')",
        Arc::new(TokenQuery::TokensContains("lance".to_string()))
    )]
    fn test_nested_column_index(
        #[case] data_type: DataType,
        #[case] parser: Box<dyn ScalarQueryParser>,
        #[case] filter: &str,
        #[case] expected: Arc<dyn AnyQuery>,
    ) {
        let column = "user_profile.basic.value";
        let index_info =
            MockIndexInfoProvider::new(vec![(column, ColInfo::new(data_type.clone(), parser))]);
        let schema = Schema::new(vec![Field::new(
            "user_profile",
            DataType::Struct(Fields::from(vec![Field::new(
                "basic",
                DataType::Struct(Fields::from(vec![Field::new("value", data_type, true)])),
                true,
            )])),
            true,
        )]);

        let planner = Planner::new(Arc::new(schema));
        let filter = planner.parse_filter(filter).unwrap();
        let plan =
            create_filter_plan(planner.optimize_expr(filter).unwrap(), &index_info, true).unwrap();

        let Some(ScalarIndexExpr::Query(search)) = plan.index_query else {
            panic!("expected a single index query, got {:?}", plan.index_query);
        };
        assert_eq!(search.column, column);
        assert_eq!(search.index_name, "idx");
        assert!(
            search.query.dyn_eq(expected.as_ref()),
            "{:?} != {expected:?}",
            search.query
        );
        assert!(plan.refine_expr.is_none());
    }

    /// A `Float16` column must reach its scalar index like any other numeric
    /// column. This is the second, quieter face of the coercion gap: `maybe_scalar`
    /// runs `safe_coerce_scalar` on a literal the planner has *already* coerced,
    /// so without a `ScalarValue::Float16` source arm the whole predicate silently
    /// becomes a refine filter. The rows stay correct, which is why only the plan
    /// catches it.
    ///
    /// This drives `Planner::parse_filter` rather than `check_with_schema` on
    /// purpose. `check_with_schema` builds the expression with
    /// `create_logical_expr`, which does no type coercion, so the literal would
    /// still be `Float64` here and would exercise the `Float64` to `Float16`
    /// target arm instead. Production coerces first, in `resolve_value`, and only
    /// this order needs the source arm.
    #[rstest]
    #[case("temp = 1.0", SargableQuery::Equals(f16_scalar(1.0)))]
    #[case("temp = 1", SargableQuery::Equals(f16_scalar(1.0)))]
    #[case(
        "temp < 1.0",
        SargableQuery::Range(
            Bound::Included(f16_scalar(f32::NEG_INFINITY)),
            Bound::Excluded(f16_scalar(1.0))
        )
    )]
    // A two-sided bound needs neither negative-NaN range, so it stays one range.
    #[case(
        "temp BETWEEN 1.0 AND 2.5",
        SargableQuery::Range(Bound::Included(f16_scalar(1.0)), Bound::Included(f16_scalar(2.5)))
    )]
    #[case(
        "temp > 0.0 AND temp < 2.5",
        SargableQuery::Range(Bound::Excluded(f16_scalar(0.0)), Bound::Excluded(f16_scalar(2.5)))
    )]
    #[case(
        // Four elements so DataFusion's `ShortenInListSimplifier` leaves the list
        // alone; at three or fewer over a bare column it becomes an `OR` chain and
        // stops exercising `maybe_scalar_list`.
        "temp IN (1.0, 2.5, 3.0, 4.0)",
        SargableQuery::IsIn(ScalarValue::iter_to_array([
            f16_scalar(1.0),
            f16_scalar(2.5),
            f16_scalar(3.0),
            f16_scalar(4.0),
        ]).unwrap())
    )]
    fn test_float16_column_reaches_its_index(#[case] expr: &str, #[case] expected: SargableQuery) {
        let index_info = MockIndexInfoProvider::new(vec![(
            "temp",
            ColInfo::new(
                DataType::Float16,
                Box::new(SargableQueryParser::new(
                    "temp_idx".to_string(),
                    "BTree".to_string(),
                    false,
                )),
            ),
        )]);
        let schema = Schema::new(vec![Field::new("temp", DataType::Float16, true)]);

        let planner = Planner::new(Arc::new(schema));
        let filter = planner.parse_filter(expr).unwrap();
        let plan =
            create_filter_plan(planner.optimize_expr(filter).unwrap(), &index_info, true).unwrap();
        let wanted = IndexedExpression::index_query(
            "temp".to_string(),
            "temp_idx".to_string(),
            "BTree".to_string(),
            Arc::new(expected),
        );

        assert_eq!(plan.index_query, wanted.scalar_query, "predicate: {expr}");
        assert!(plan.refine_expr.is_none(), "predicate: {expr}");
    }

    #[rstest]
    #[case::indexed_or(true)]
    #[case::mixed_or(false)]
    fn plans_deep_or_with_large_in_list(#[case] is_fully_indexed: bool) {
        let index_info = MockIndexInfoProvider::new(vec![(
            "id",
            ColInfo::new(
                DataType::Int32,
                Box::new(SargableQueryParser::new(
                    "id_idx".into(),
                    "BTree".into(),
                    false,
                )),
            ),
        )]);
        let in_list = Expr::InList(InList::new(
            Box::new(col("id")),
            (0..700).map(lit).collect(),
            false,
        ));
        let filter = (700..1400).fold(in_list, |expr, value| expr.or(col("id").eq(lit(value))));
        let filter = if is_fully_indexed {
            filter
        } else {
            filter.or(col("other").eq(lit(1)))
        };
        let plan = apply_scalar_indices(filter, &index_info).unwrap();
        if is_fully_indexed {
            assert_eq!(plan.scalar_query.unwrap().search_count(), 701);
            assert!(plan.refine_expr.is_none());
        } else {
            assert!(plan.scalar_query.is_none());
            assert!(!exceeds_filter_depth(&plan.refine_expr.unwrap()).unwrap());
        }
    }

    #[test]
    fn evaluates_deep_or_on_a_two_mib_stack() {
        std::thread::Builder::new()
            .stack_size(2 * 1024 * 1024)
            .spawn(|| {
                let index_info = MockIndexInfoProvider::new(vec![(
                    "id",
                    ColInfo::new(
                        DataType::Int32,
                        Box::new(SargableQueryParser::new(
                            "id_idx".into(),
                            "BTree".into(),
                            false,
                        )),
                    ),
                )]);
                let filter = (1..=700).fold(col("id").eq(lit(0)), |expr, value| {
                    expr.or(col("id").eq(lit(value)))
                });
                let query = apply_scalar_indices(filter, &index_info)
                    .unwrap()
                    .scalar_query
                    .unwrap();
                let loader = MockLoader::new(vec![(
                    "id_idx",
                    MockScalarIndex {
                        domain: MaskDomain::RowAddress,
                        matches: RowAddrTreeMap::from_iter(&[1, 2, 3]),
                    },
                )]);
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .build()
                    .unwrap();
                let result = runtime
                    .block_on(query.evaluate(&loader, &crate::metrics::NoOpMetricsCollector))
                    .unwrap();
                assert!(result.is_exact());
                assert!(result.lower.selected(1));
                assert!(!result.lower.selected(4));
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[rstest]
    #[case::rest_shape(false)]
    #[case::mixed_nullable_operands(true)]
    fn evaluates_deep_zoned_comparisons_on_a_two_mib_stack(#[case] mixed_operands: bool) {
        std::thread::Builder::new()
            .name(format!("deep-zoned-comparisons-mixed-{mixed_operands}"))
            .stack_size(2 * 1024 * 1024)
            .spawn(move || {
                const HOUR_MICROS: i64 = 3_600_000_000;
                const MIDNIGHT_UTC: i64 = 1_705_276_800_000_000;
                let times = TimestampMicrosecondArray::from(vec![
                    MIDNIGHT_UTC,
                    MIDNIGHT_UTC + 8 * HOUR_MICROS,
                    MIDNIGHT_UTC,
                    MIDNIGHT_UTC + 8 * HOUR_MICROS,
                    MIDNIGHT_UTC,
                ])
                .with_timezone("America/Los_Angeles");
                let time_field = Arc::new(Field::new("at", times.data_type().clone(), false));
                let events = StructArray::from(vec![(time_field, Arc::new(times) as ArrayRef)]);
                let batch = RecordBatch::try_from_iter([
                    (
                        "id",
                        Arc::new(Int64Array::from(vec![
                            Some(0),
                            Some(1),
                            Some(-1),
                            None,
                            Some(-1),
                        ])) as ArrayRef,
                    ),
                    (
                        "other",
                        Arc::new(Int64Array::from(vec![
                            Some(0),
                            Some(0),
                            Some(0),
                            Some(-1),
                            None,
                        ])) as ArrayRef,
                    ),
                    ("ev", Arc::new(events) as ArrayRef),
                ])
                .unwrap();
                let planner = Planner::new(batch.schema());
                let mut sql = String::from("ev.at >= timestamp '2024-01-15 00:00:00'");
                if mixed_operands {
                    sql.push_str(&" >= (id >= 0)".repeat(252));
                    sql.push_str(" >= (other >= 0)");
                } else {
                    sql.push_str(&" >= (id >= 0)".repeat(253));
                }
                let filter = planner.parse_filter(&sql).unwrap();
                assert!(!exceeds_filter_depth(&filter).unwrap());
                let filter = planner.optimize_expr(filter).unwrap();
                let index_info = MockIndexInfoProvider::new(vec![]);
                let plan = create_filter_plan(filter, &index_info, true).unwrap();
                let result = planner
                    .create_physical_expr(plan.refine_expr.as_ref().unwrap())
                    .unwrap()
                    .evaluate(&batch)
                    .unwrap()
                    .into_array(batch.num_rows())
                    .unwrap();
                // Rows 3 and 4 pair a NULL comparison with a false one.
                // SQL AND would return false for those pairs.
                let last_row = if mixed_operands { None } else { Some(true) };
                let expected =
                    BooleanArray::from(vec![Some(false), Some(true), Some(true), None, last_row]);
                assert_eq!(result.as_ref(), &expected);
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn rejects_deep_non_associative_nesting() {
        let filter = (0..700).fold(col("id").eq(lit(1)), |expr, _| Expr::Not(Box::new(expr)));
        let error = normalize_filter(filter).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("after balancing AND/OR expressions")
        );
    }

    #[test]
    fn test_expressions() {
        let index_info = MockIndexInfoProvider::new(vec![
            (
                "color",
                ColInfo::new(
                    DataType::Utf8,
                    Box::new(SargableQueryParser::new(
                        "color_idx".to_string(),
                        "BTree".to_string(),
                        false,
                    )),
                ),
            ),
            (
                "aisle",
                ColInfo::new(
                    DataType::UInt32,
                    Box::new(SargableQueryParser::new(
                        "aisle_idx".to_string(),
                        "BTree".to_string(),
                        false,
                    )),
                ),
            ),
            (
                "on_sale",
                ColInfo::new(
                    DataType::Boolean,
                    Box::new(SargableQueryParser::new(
                        "on_sale_idx".to_string(),
                        "BTree".to_string(),
                        false,
                    )),
                ),
            ),
            (
                "price",
                ColInfo::new(
                    DataType::Float32,
                    Box::new(SargableQueryParser::new(
                        "price_idx".to_string(),
                        "BTree".to_string(),
                        false,
                    )),
                ),
            ),
            (
                "json",
                ColInfo::new(
                    DataType::LargeBinary,
                    Box::new(JsonQueryParser::new(
                        "name".to_string(),
                        Box::new(SargableQueryParser::new(
                            "json_idx".to_string(),
                            "BTree".to_string(),
                            false,
                        )),
                    )),
                ),
            ),
        ]);

        // The typed accessors decode the path value, matching the representation
        // the index was trained on, so they route.
        check_simple(
            &index_info,
            "json_get_string(json, 'name') = 'foo'",
            "json",
            JsonQuery::new(
                Arc::new(SargableQuery::Equals(ScalarValue::Utf8(Some(
                    "foo".to_string(),
                )))),
                "name".to_string(),
            ),
        );
        // `json_extract` evaluates to serialized JSON text, which does not match the
        // decoded keys in the index, so it must not route.
        // https://github.com/lance-format/lance/issues/8806
        check_no_index(&index_info, "json_extract(json, 'name') = 'foo'");
        check_no_index(&index_info, "json_extract(json, 'name') = '\"foo\"'");
        check_no_index(&index_info, "json_extract(json, 'name') < 'foo'");
        // The typed JSONPath functions are not routed to the index either.
        check_no_index(&index_info, "json_extract_string(json, 'name') = 'foo'");
        check_no_index(&index_info, "json_extract_string(json, '$.name') = 'foo'");
        // Root-prefixed and nested JSONPath expressions do not have the same
        // semantics as the typed accessors' literal key argument.
        check_no_index(&index_info, "json_get_string(json, '$.name') = 'foo'");
        check_no_index(&index_info, "json_get_string(json, 'name.first') = 'foo'");
        // A typed accessor on a path the index was not built for still declines.
        check_no_index(&index_info, "json_get_string(json, 'other') = 'foo'");

        check_no_index(&index_info, "size BETWEEN 5 AND 10");
        // Cast case.  We will cast 5 (an int64) to Int16 and then coerce to UInt32
        check_simple(
            &index_info,
            "aisle = arrow_cast(5, 'Int16')",
            "aisle",
            SargableQuery::Equals(ScalarValue::UInt32(Some(5))),
        );
        // 5 different ways of writing BETWEEN (all should be recognized)
        check_range(
            &index_info,
            "aisle BETWEEN 5 AND 10",
            "aisle",
            SargableQuery::Range(
                Bound::Included(ScalarValue::UInt32(Some(5))),
                Bound::Included(ScalarValue::UInt32(Some(10))),
            ),
        );
        check_range(
            &index_info,
            "aisle >= 5 AND aisle <= 10",
            "aisle",
            SargableQuery::Range(
                Bound::Included(ScalarValue::UInt32(Some(5))),
                Bound::Included(ScalarValue::UInt32(Some(10))),
            ),
        );

        check_range(
            &index_info,
            "aisle <= 10 AND aisle >= 5",
            "aisle",
            SargableQuery::Range(
                Bound::Included(ScalarValue::UInt32(Some(5))),
                Bound::Included(ScalarValue::UInt32(Some(10))),
            ),
        );

        check_range(
            &index_info,
            "5 <= aisle AND 10 >= aisle",
            "aisle",
            SargableQuery::Range(
                Bound::Included(ScalarValue::UInt32(Some(5))),
                Bound::Included(ScalarValue::UInt32(Some(10))),
            ),
        );

        check_range(
            &index_info,
            "10 >= aisle AND 5 <= aisle",
            "aisle",
            SargableQuery::Range(
                Bound::Included(ScalarValue::UInt32(Some(5))),
                Bound::Included(ScalarValue::UInt32(Some(10))),
            ),
        );
        check_range(
            &index_info,
            "aisle <= 10 AND aisle > 5",
            "aisle",
            SargableQuery::Range(
                Bound::Excluded(ScalarValue::UInt32(Some(5))),
                Bound::Included(ScalarValue::UInt32(Some(10))),
            ),
        );
        check_range(
            &index_info,
            "aisle < 10 AND aisle >= 5",
            "aisle",
            SargableQuery::Range(
                Bound::Included(ScalarValue::UInt32(Some(5))),
                Bound::Excluded(ScalarValue::UInt32(Some(10))),
            ),
        );
        check_is_truth_value(&index_info, "on_sale IS TRUE", true, false);
        check_simple(
            &index_info,
            "on_sale",
            "on_sale",
            SargableQuery::Equals(ScalarValue::Boolean(Some(true))),
        );
        // NULL rows are not TRUE, so they are in the negation of `IS TRUE`.
        check_is_truth_value(&index_info, "on_sale IS NOT TRUE", true, true);
        check_is_truth_value(&index_info, "NOT (on_sale IS TRUE)", true, true);
        check_is_truth_value(&index_info, "on_sale IS NOT FALSE", false, true);
        check_simple_negated(
            &index_info,
            "NOT on_sale",
            "on_sale",
            SargableQuery::Equals(ScalarValue::Boolean(Some(true))),
        );
        check_is_truth_value(&index_info, "on_sale IS FALSE", false, false);
        check_simple_negated(
            &index_info,
            "aisle NOT BETWEEN 5 AND 10",
            "aisle",
            SargableQuery::Range(
                Bound::Included(ScalarValue::UInt32(Some(5))),
                Bound::Included(ScalarValue::UInt32(Some(10))),
            ),
        );
        // Small in-list (in-list with 3 or fewer items optimizes into or-chain)
        check_simple(
            &index_info,
            "aisle IN (5, 6, 7)",
            "aisle",
            SargableQuery::IsIn(Arc::new(arrow_array::UInt32Array::from(vec![5, 6, 7]))),
        );
        check_simple_negated(
            &index_info,
            "NOT aisle IN (5, 6, 7)",
            "aisle",
            SargableQuery::IsIn(Arc::new(arrow_array::UInt32Array::from(vec![5, 6, 7]))),
        );
        check_simple_negated(
            &index_info,
            "aisle NOT IN (5, 6, 7)",
            "aisle",
            SargableQuery::IsIn(Arc::new(arrow_array::UInt32Array::from(vec![5, 6, 7]))),
        );
        check_simple(
            &index_info,
            "aisle IN (5, 6, 7, 8, 9)",
            "aisle",
            SargableQuery::IsIn(Arc::new(arrow_array::UInt32Array::from(vec![
                5, 6, 7, 8, 9,
            ]))),
        );
        check_simple_negated(
            &index_info,
            "NOT aisle IN (5, 6, 7, 8, 9)",
            "aisle",
            SargableQuery::IsIn(Arc::new(arrow_array::UInt32Array::from(vec![
                5, 6, 7, 8, 9,
            ]))),
        );
        check_simple_negated(
            &index_info,
            "aisle NOT IN (5, 6, 7, 8, 9)",
            "aisle",
            SargableQuery::IsIn(Arc::new(arrow_array::UInt32Array::from(vec![
                5, 6, 7, 8, 9,
            ]))),
        );
        check_is_truth_value(&index_info, "on_sale is false", false, false);
        check_is_truth_value(&index_info, "on_sale is true", true, false);
        check_simple(
            &index_info,
            "aisle < 10",
            "aisle",
            SargableQuery::Range(
                Bound::Unbounded,
                Bound::Excluded(ScalarValue::UInt32(Some(10))),
            ),
        );
        check_simple(
            &index_info,
            "aisle <= 10",
            "aisle",
            SargableQuery::Range(
                Bound::Unbounded,
                Bound::Included(ScalarValue::UInt32(Some(10))),
            ),
        );
        check_simple(
            &index_info,
            "aisle > 10",
            "aisle",
            SargableQuery::Range(
                Bound::Excluded(ScalarValue::UInt32(Some(10))),
                Bound::Unbounded,
            ),
        );
        // In the future we can handle this case if we need to.  For
        // now let's make sure we don't accidentally do the wrong thing
        // (we were getting this backwards in the past)
        check_no_index(&index_info, "10 > aisle");
        check_simple(
            &index_info,
            "aisle >= 10",
            "aisle",
            SargableQuery::Range(
                Bound::Included(ScalarValue::UInt32(Some(10))),
                Bound::Unbounded,
            ),
        );
        check_simple(
            &index_info,
            "aisle = 10",
            "aisle",
            SargableQuery::Equals(ScalarValue::UInt32(Some(10))),
        );
        check_simple_negated(
            &index_info,
            "aisle <> 10",
            "aisle",
            SargableQuery::Equals(ScalarValue::UInt32(Some(10))),
        );
        // // Common compound case, AND'd clauses
        let left = Box::new(ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "aisle".to_string(),
            index_name: "aisle_idx".to_string(),
            index_type: "BTree".to_string(),
            query: Arc::new(SargableQuery::Equals(ScalarValue::UInt32(Some(10)))),
            needs_recheck: false,
            fragment_bitmap: None,
        }));
        let right = Box::new(ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "color".to_string(),
            index_name: "color_idx".to_string(),
            index_type: "BTree".to_string(),
            query: Arc::new(SargableQuery::Equals(ScalarValue::Utf8(Some(
                "blue".to_string(),
            )))),
            needs_recheck: false,
            fragment_bitmap: None,
        }));
        check(
            &index_info,
            "aisle = 10 AND color = 'blue'",
            Some(IndexedExpression {
                scalar_query: Some(ScalarIndexExpr::And(left.clone(), right.clone())),
                refine_expr: None,
            }),
            false,
        );
        // Compound AND's and not all of them are indexed columns
        let refine = Expr::Column(Column::new_unqualified("size")).gt(datafusion_expr::lit(30_i64));
        check(
            &index_info,
            "aisle = 10 AND color = 'blue' AND size > 30",
            Some(IndexedExpression {
                scalar_query: Some(ScalarIndexExpr::And(left.clone(), right.clone())),
                refine_expr: Some(refine.clone()),
            }),
            false,
        );
        // Compounded OR's where ALL columns are indexed
        check(
            &index_info,
            "aisle = 10 OR color = 'blue'",
            Some(IndexedExpression {
                scalar_query: Some(ScalarIndexExpr::Or(left.clone(), right.clone())),
                refine_expr: None,
            }),
            false,
        );
        // Compounded OR's with one or more unindexed columns
        check_no_index(&index_info, "aisle = 10 OR color = 'blue' OR size > 30");
        // AND'd group of OR
        check(
            &index_info,
            "(aisle = 10 OR color = 'blue') AND size > 30",
            Some(IndexedExpression {
                scalar_query: Some(ScalarIndexExpr::Or(left.clone(), right.clone())),
                refine_expr: Some(refine),
            }),
            false,
        );
        // OR'd group of refined index searches: the OR of the index searches finds every
        // row either side could match and the original OR refines them
        let col = |name: &str| Expr::Column(Column::new_unqualified(name));
        let aisle_refined = col("aisle")
            .eq(datafusion_expr::lit(10_i64))
            .and(col("size").gt(datafusion_expr::lit(30_i64)));
        let color_refined = col("color")
            .eq(datafusion_expr::lit("blue"))
            .and(col("size").gt(datafusion_expr::lit(20_i64)));
        let or_query = ScalarIndexExpr::Or(left, right.clone());
        check(
            &index_info,
            "(aisle = 10 AND size > 30) OR color = 'blue'",
            Some(IndexedExpression {
                scalar_query: Some(or_query.clone()),
                refine_expr: Some(
                    aisle_refined
                        .clone()
                        .or(col("color").eq(datafusion_expr::lit("blue"))),
                ),
            }),
            false,
        );
        check(
            &index_info,
            "(aisle = 10 AND size > 30) OR (color = 'blue' AND size > 20)",
            Some(IndexedExpression {
                scalar_query: Some(or_query.clone()),
                refine_expr: Some(aisle_refined.clone().or(color_refined.clone())),
            }),
            false,
        );
        // Nested in an AND, the original OR is AND'd with the other refine
        check(
            &index_info,
            "((aisle = 10 AND size > 30) OR (color = 'blue' AND size > 20)) AND size < 50",
            Some(IndexedExpression {
                scalar_query: Some(or_query.clone()),
                refine_expr: Some(
                    aisle_refined
                        .clone()
                        .or(color_refined.clone())
                        .and(col("size").lt(datafusion_expr::lit(50_i64))),
                ),
            }),
            false,
        );
        // Nested in an OR, the outermost OR is the refine
        check(
            &index_info,
            "((aisle = 10 AND size > 30) OR color = 'blue') OR (color = 'blue' AND size > 20)",
            Some(IndexedExpression {
                scalar_query: Some(ScalarIndexExpr::Or(Box::new(or_query), right)),
                refine_expr: Some(
                    aisle_refined
                        .or(col("color").eq(datafusion_expr::lit("blue")))
                        .or(color_refined),
                ),
            }),
            false,
        );
        // An index search with a refine cannot be negated, so NOT gives up on the index
        check_no_index(
            &index_info,
            "NOT ((aisle = 10 AND size > 30) OR color = 'blue')",
        );
        // A side with no index search still makes the OR a full scan
        check_no_index(&index_info, "(aisle = 10 AND size > 30) OR size < 5");

        // Examples of things that are not yet supported but should be supportable someday

        // Non-normalized arithmetic (can use expression simplification)
        check_no_index(&index_info, "aisle + 3 < 10");

        // Currently we assume that the return of an index search tells us which rows are
        // TRUE and all other rows are FALSE.  This will need to change but for now it is
        // safer to not support the following cases because the return value of non-matched
        // rows is NULL and not FALSE.
        check_no_index(&index_info, "aisle IN (5, 6, NULL)");
        // OR-list with NULL (in future DF version this will be optimized repr of
        // small in-list with NULL so let's get ready for it)
        check_no_index(&index_info, "aisle = 5 OR aisle = 6 OR NULL");
        check_no_index(&index_info, "aisle IN (5, 6, 7, 8, NULL)");
        check_no_index(&index_info, "aisle = NULL");
        check_no_index(&index_info, "aisle BETWEEN 5 AND NULL");
        check_no_index(&index_info, "aisle BETWEEN NULL AND 10");
    }

    #[tokio::test]
    async fn test_not_flips_certainty() {
        use lance_select::{NullableRowAddrSet, RowAddrTreeMap};

        // Test that NOT flips certainty for inexact index results.
        // Under the {lower, upper} form, `!{l, u} = {!u, !l}`, which
        // preserves the AtMost ↔ AtLeast swap and leaves Exact as Exact.

        // AtMost: superset of matches (e.g., bloom filter says "might be in [1,2]")
        let at_most = NullableIndexExprResult::at_most(NullableRowAddrMask::AllowList(
            NullableRowAddrSet::new(RowAddrTreeMap::from_iter(&[1, 2]), RowAddrTreeMap::new()),
        ));
        // NOT(AtMost) should be AtLeast (definitely NOT in [1,2], might be elsewhere)
        assert!((!at_most).is_at_least());

        // AtLeast: subset of matches (e.g., definitely in [1,2], might be more)
        let at_least = NullableIndexExprResult::at_least(NullableRowAddrMask::AllowList(
            NullableRowAddrSet::new(RowAddrTreeMap::from_iter(&[1, 2]), RowAddrTreeMap::new()),
        ));
        // NOT(AtLeast) should be AtMost (might NOT be in [1,2], definitely elsewhere)
        assert!((!at_least).is_at_most());

        // Exact should stay Exact
        let exact = NullableIndexExprResult::exact(NullableRowAddrMask::AllowList(
            NullableRowAddrSet::new(RowAddrTreeMap::from_iter(&[1, 2]), RowAddrTreeMap::new()),
        ));
        assert!((!exact).is_exact());
    }

    #[tokio::test]
    async fn test_and_or_preserve_certainty() {
        use lance_select::{NullableRowAddrSet, RowAddrTreeMap};

        // Test that AND/OR correctly propagate certainty under the
        // {lower, upper} algebra. Each binary op is elementwise on the
        // endpoints, so degenerate shapes (Exact / AtMost / AtLeast)
        // combine into a result that lands in one of those same shapes
        // in every case exercised below.
        let make_at_most = || {
            NullableIndexExprResult::at_most(NullableRowAddrMask::AllowList(
                NullableRowAddrSet::new(
                    RowAddrTreeMap::from_iter(&[1, 2, 3]),
                    RowAddrTreeMap::new(),
                ),
            ))
        };

        let make_at_least = || {
            NullableIndexExprResult::at_least(NullableRowAddrMask::AllowList(
                NullableRowAddrSet::new(
                    RowAddrTreeMap::from_iter(&[2, 3, 4]),
                    RowAddrTreeMap::new(),
                ),
            ))
        };

        let make_exact = || {
            NullableIndexExprResult::exact(NullableRowAddrMask::AllowList(NullableRowAddrSet::new(
                RowAddrTreeMap::from_iter(&[1, 2]),
                RowAddrTreeMap::new(),
            )))
        };

        // AtMost & AtMost → AtMost
        assert!((make_at_most() & make_at_most()).is_at_most());

        // AtLeast & AtLeast → AtLeast
        assert!((make_at_least() & make_at_least()).is_at_least());

        // AtMost & AtLeast → AtMost (the lower side stays empty)
        assert!((make_at_most() & make_at_least()).is_at_most());

        // AtMost | AtMost → AtMost
        assert!((make_at_most() | make_at_most()).is_at_most());

        // AtLeast | AtLeast → AtLeast
        assert!((make_at_least() | make_at_least()).is_at_least());

        // AtMost | AtLeast → AtLeast (upper stays universe)
        assert!((make_at_most() | make_at_least()).is_at_least());

        // Exact & AtMost → AtMost
        assert!((make_exact() & make_at_most()).is_at_most());

        // Exact | AtLeast → AtLeast
        assert!((make_exact() | make_at_least()).is_at_least());
    }

    /// The whole point of the `{lower, upper}` representation is that it
    /// can express a Refined result — a non-empty `lower` strictly inside
    /// a non-universe `upper` — which the old enum couldn't. This test
    /// constructs one through the algebra and verifies the endpoints.
    #[tokio::test]
    async fn test_refined_result_constructed_through_algebra() {
        use lance_select::{NullableRowAddrSet, RowAddrTreeMap};

        let allow_set = |rows: &[u64]| {
            NullableRowAddrMask::AllowList(NullableRowAddrSet::new(
                RowAddrTreeMap::from_iter(rows),
                RowAddrTreeMap::new(),
            ))
        };

        // AtLeast({1,2}) & Exact({1,2,3}) is Refined, because:
        //   lower = {1,2} ∩ {1,2,3} = {1,2}        (non-empty)
        //   upper = universe ∩ {1,2,3} = {1,2,3}   (not universe)
        //   lower ≠ upper                          (not Exact)
        let at_least_12 = NullableIndexExprResult::at_least(allow_set(&[1, 2]));
        let exact_123 = NullableIndexExprResult::exact(allow_set(&[1, 2, 3]));
        let refined = at_least_12 & exact_123;

        // None of the shape predicates should fire — that's what makes
        // this a Refined result.
        assert!(
            !refined.is_exact(),
            "Refined must not be classified as Exact"
        );
        assert!(
            !refined.is_at_most(),
            "Refined must not be classified as AtMost"
        );
        assert!(
            !refined.is_at_least(),
            "Refined must not be classified as AtLeast"
        );

        // Check the actual endpoints.
        assert_eq!(refined.lower, allow_set(&[1, 2]));
        assert_eq!(refined.upper, allow_set(&[1, 2, 3]));

        // NOT swaps the endpoints, preserving the Refined shape.
        let negated = !refined;
        assert!(!negated.is_exact());
        assert!(!negated.is_at_most());
        assert!(!negated.is_at_least());
        // !{l, u} = {!u, !l}. AllowList → BlockList.
        assert!(matches!(negated.lower, NullableRowAddrMask::BlockList(_)));
        assert!(matches!(negated.upper, NullableRowAddrMask::BlockList(_)));
    }

    // --- domain-aware evaluation -------------------------------------

    /// Minimal [`ScalarIndex`] for testing domain-aware `And`/`Or`
    /// combination in `evaluate_with_options`, without needing a real
    /// `Dataset`. Always answers with `matches` (ignoring the query itself)
    /// tagged `domain`.
    #[derive(Debug, DeepSizeOf)]
    struct MockScalarIndex {
        domain: MaskDomain,
        matches: RowAddrTreeMap,
    }

    #[lance_derive::async_trait]
    impl Index for MockScalarIndex {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn as_index(self: Arc<Self>) -> Arc<dyn Index> {
            self
        }

        fn statistics(&self) -> Result<serde_json::Value> {
            Ok(serde_json::json!({}))
        }

        async fn prewarm(&self) -> Result<()> {
            Ok(())
        }

        fn index_type(&self) -> IndexType {
            IndexType::Scalar
        }

        async fn calculate_included_frags(&self) -> Result<RoaringBitmap> {
            Ok(RoaringBitmap::new())
        }
    }

    #[lance_derive::async_trait]
    impl ScalarIndex for MockScalarIndex {
        async fn search(
            &self,
            _query: &dyn AnyQuery,
            _metrics: &dyn MetricsCollector,
        ) -> Result<SearchResult> {
            Ok(SearchResult::exact(self.matches.clone()))
        }

        fn results_are_row_addresses(&self) -> bool {
            matches!(self.domain, MaskDomain::RowAddress)
        }

        async fn remap(
            &self,
            _mapping: &lance_core::utils::row_addr_remap::RowAddrRemap,
            _dest_store: &dyn crate::scalar::IndexStore,
        ) -> Result<crate::scalar::CreatedIndex> {
            unimplemented!("not exercised by domain-reconciliation tests")
        }

        async fn update(
            &self,
            _new_data: datafusion_physical_plan::SendableRecordBatchStream,
            _dest_store: &dyn crate::scalar::IndexStore,
            _old_data_filter: Option<crate::scalar::OldIndexDataFilter>,
        ) -> Result<crate::scalar::CreatedIndex> {
            unimplemented!("not exercised by domain-reconciliation tests")
        }

        fn update_criteria(&self) -> crate::scalar::UpdateCriteria {
            unimplemented!("not exercised by domain-reconciliation tests")
        }

        fn derive_index_params(&self) -> Result<crate::scalar::ScalarIndexParams> {
            unimplemented!("not exercised by domain-reconciliation tests")
        }
    }

    /// Shifts every element of `map` by `offset` — a deterministic stand-in
    /// for a `RowIdIndex` id->address lookup, distinguishable from the input
    /// in test assertions.
    fn shift_treemap(map: &RowAddrTreeMap, offset: u64) -> RowAddrTreeMap {
        RowAddrTreeMap::from_iter(
            map.row_addrs()
                .expect("test masks are always finite")
                .map(|addr| u64::from(addr) + offset),
        )
    }

    fn shift_mask(mask: NullableRowAddrMask, offset: u64) -> NullableRowAddrMask {
        let (ctor, set): (fn(NullableRowAddrSet) -> NullableRowAddrMask, _) = match mask {
            NullableRowAddrMask::AllowList(set) => {
                (NullableRowAddrMask::AllowList as fn(_) -> _, set)
            }
            NullableRowAddrMask::BlockList(set) => {
                (NullableRowAddrMask::BlockList as fn(_) -> _, set)
            }
        };
        let (selected, nulls) = set.into_parts();
        ctor(NullableRowAddrSet::new(
            shift_treemap(&selected, offset),
            shift_treemap(&nulls, offset),
        ))
    }

    const TEST_ADDR_OFFSET: u64 = 1_000_000;

    /// `ScalarIndexLoader` backed by [`MockScalarIndex`]es, with a
    /// call-counting `row_id_result_to_row_addrs` so tests can assert
    /// exactly when (and how often) domain conversion happens.
    struct MockLoader {
        indexes: HashMap<&'static str, Arc<MockScalarIndex>>,
        conversions: std::sync::atomic::AtomicUsize,
    }

    impl MockLoader {
        fn new(indexes: Vec<(&'static str, MockScalarIndex)>) -> Self {
            Self {
                indexes: indexes
                    .into_iter()
                    .map(|(name, idx)| (name, Arc::new(idx)))
                    .collect(),
                conversions: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn conversion_count(&self) -> usize {
            self.conversions.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    #[lance_derive::async_trait]
    impl ScalarIndexLoader for MockLoader {
        async fn load_index(
            &self,
            _column: &str,
            index_name: &str,
            _metrics: &dyn MetricsCollector,
        ) -> Result<Arc<dyn ScalarIndex>> {
            Ok(self.indexes[index_name].clone() as Arc<dyn ScalarIndex>)
        }

        async fn row_id_result_to_row_addrs(
            &self,
            result: NullableIndexExprResult,
        ) -> Result<NullableIndexExprResult> {
            self.conversions
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            result
                .try_map(|mask| {
                    std::future::ready(Ok::<_, Error>(shift_mask(mask, TEST_ADDR_OFFSET)))
                })
                .await
                .map(|r| r.with_domain(MaskDomain::RowAddress))
        }
    }

    fn mock_query(column: &str, index_name: &str) -> ScalarIndexExpr {
        ScalarIndexExpr::Query(ScalarIndexSearch {
            column: column.to_string(),
            index_name: index_name.to_string(),
            index_type: "Mock".to_string(),
            query: Arc::new(SargableQuery::Equals(ScalarValue::UInt32(Some(0)))),
            needs_recheck: false,
            fragment_bitmap: None,
        })
    }

    #[tokio::test]
    async fn test_and_of_two_address_domain_leaves_never_converts() {
        let loader = MockLoader::new(vec![
            (
                "a",
                MockScalarIndex {
                    domain: MaskDomain::RowAddress,
                    matches: RowAddrTreeMap::from_iter(&[1, 2, 3]),
                },
            ),
            (
                "b",
                MockScalarIndex {
                    domain: MaskDomain::RowAddress,
                    matches: RowAddrTreeMap::from_iter(&[2, 3, 4]),
                },
            ),
        ]);
        let expr = ScalarIndexExpr::And(
            Box::new(mock_query("a", "a")),
            Box::new(mock_query("b", "b")),
        );
        let result = expr
            .evaluate_nullable(&loader, &crate::metrics::NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(loader.conversion_count(), 0);
        assert_eq!(result.domain, MaskDomain::RowAddress);
        assert_eq!(
            result.lower,
            NullableRowAddrMask::AllowList(NullableRowAddrSet::new(
                RowAddrTreeMap::from_iter(&[2, 3]),
                RowAddrTreeMap::new(),
            ))
        );
    }

    #[tokio::test]
    async fn test_and_of_two_row_id_domain_leaves_never_converts() {
        let loader = MockLoader::new(vec![
            (
                "a",
                MockScalarIndex {
                    domain: MaskDomain::RowId,
                    matches: RowAddrTreeMap::from_iter(&[1, 2, 3]),
                },
            ),
            (
                "b",
                MockScalarIndex {
                    domain: MaskDomain::RowId,
                    matches: RowAddrTreeMap::from_iter(&[2, 3, 4]),
                },
            ),
        ]);
        let expr = ScalarIndexExpr::And(
            Box::new(mock_query("a", "a")),
            Box::new(mock_query("b", "b")),
        );
        let result = expr
            .evaluate_nullable(&loader, &crate::metrics::NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(loader.conversion_count(), 0);
        assert_eq!(result.domain, MaskDomain::RowId);
    }

    #[tokio::test]
    async fn test_and_of_mixed_domain_leaves_converts_row_id_side_once() {
        let loader = MockLoader::new(vec![
            (
                "addr",
                MockScalarIndex {
                    domain: MaskDomain::RowAddress,
                    // Straddles both sides of the shift: {1,2,3} would be the
                    // intersection if the sides were combined *before*
                    // conversion, and the two shifted entries are what the
                    // row-id side lands on once it is converted.
                    matches: RowAddrTreeMap::from_iter(&[
                        1,
                        2,
                        3,
                        2 + TEST_ADDR_OFFSET,
                        3 + TEST_ADDR_OFFSET,
                    ]),
                },
            ),
            (
                "id",
                MockScalarIndex {
                    domain: MaskDomain::RowId,
                    matches: RowAddrTreeMap::from_iter(&[2, 3, 4]),
                },
            ),
        ]);
        let expr = ScalarIndexExpr::And(
            Box::new(mock_query("addr", "addr")),
            Box::new(mock_query("id", "id")),
        );
        let result = expr
            .evaluate_nullable(&loader, &crate::metrics::NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(loader.conversion_count(), 1);
        assert_eq!(result.domain, MaskDomain::RowAddress);
        // The row-id side ({2,3,4}) is shifted by TEST_ADDR_OFFSET before the
        // intersection, so the answer is the shifted pair the address side
        // also holds. Combining before converting would instead give {2,3}.
        assert_eq!(
            result.lower,
            NullableRowAddrMask::AllowList(NullableRowAddrSet::new(
                RowAddrTreeMap::from_iter(&[2 + TEST_ADDR_OFFSET, 3 + TEST_ADDR_OFFSET]),
                RowAddrTreeMap::new(),
            ))
        );
    }

    #[tokio::test]
    async fn test_not_preserves_domain_through_mixed_subtree() {
        let loader = MockLoader::new(vec![(
            "id",
            MockScalarIndex {
                domain: MaskDomain::RowId,
                matches: RowAddrTreeMap::from_iter(&[1, 2, 3]),
            },
        )]);
        let expr = ScalarIndexExpr::Not(Box::new(mock_query("id", "id")));
        let result = expr
            .evaluate_nullable(&loader, &crate::metrics::NoOpMetricsCollector)
            .await
            .unwrap();
        // A lone leaf with no And/Or never triggers reconciliation.
        assert_eq!(loader.conversion_count(), 0);
        assert_eq!(result.domain, MaskDomain::RowId);
    }

    #[tokio::test]
    async fn test_or_of_mixed_domain_block_list_leaf_converts_row_id_side() {
        // NOT(AtMost) produces an AtLeast result whose upper bound is a
        // BlockList — exercise that a row-id-domain BlockList converts
        // correctly (forward id->address lookup of just the listed ids,
        // not the full universe).
        let loader = MockLoader::new(vec![
            (
                "addr",
                MockScalarIndex {
                    domain: MaskDomain::RowAddress,
                    matches: RowAddrTreeMap::from_iter(&[10]),
                },
            ),
            (
                "id",
                MockScalarIndex {
                    domain: MaskDomain::RowId,
                    matches: RowAddrTreeMap::from_iter(&[1, 2, 3]),
                },
            ),
        ]);
        let expr = ScalarIndexExpr::Or(
            Box::new(mock_query("addr", "addr")),
            Box::new(ScalarIndexExpr::Not(Box::new(mock_query("id", "id")))),
        );
        let result = expr
            .evaluate_nullable(&loader, &crate::metrics::NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(loader.conversion_count(), 1);
        assert_eq!(result.domain, MaskDomain::RowAddress);
        assert!(matches!(result.upper, NullableRowAddrMask::BlockList(_)));
    }

    #[test]
    fn test_like_to_regex() {
        // `%` -> `.*`, `_` -> `.`, with a literal run of at least three chars.
        assert_eq!(like_to_regex("%foo%", None).as_deref(), Some(".*foo.*"));
        assert_eq!(like_to_regex("foo%bar", None).as_deref(), Some("foo.*bar"));
        assert_eq!(like_to_regex("foo_bar", None).as_deref(), Some("foo.bar"));
        assert_eq!(like_to_regex("foobar", None).as_deref(), Some("foobar"));

        // Regex metacharacters in the literal portion are escaped.
        assert_eq!(
            like_to_regex("%a.bcd%", None).as_deref(),
            Some(".*a\\.bcd.*")
        );

        // No literal run of three alphanumeric characters -> no index help.
        assert_eq!(like_to_regex("%ab%", None), None);
        assert_eq!(like_to_regex("%a%b%c%", None), None);
        assert_eq!(like_to_regex("%", None), None);

        // The escape character makes the following character a literal.
        assert_eq!(
            like_to_regex(r"%foo\%bar%", Some('\\')).as_deref(),
            Some(".*foo%bar.*")
        );
    }

    #[test]
    fn test_apply_regex_flags() {
        fn flags(s: &str) -> Expr {
            Expr::Literal(ScalarValue::Utf8(Some(s.to_string())), None)
        }

        // Empty flags leave the pattern untouched (no inline group emitted).
        assert_eq!(apply_regex_flags("foo", &flags("")).as_deref(), Some("foo"));
        // Supported flags are folded into an inline `(?...)` prefix.
        assert_eq!(
            apply_regex_flags("foo", &flags("i")).as_deref(),
            Some("(?i)foo")
        );
        assert_eq!(
            apply_regex_flags("foo", &flags("is")).as_deref(),
            Some("(?is)foo")
        );
        // An unrecognized flag bails out so the caller leaves the predicate to a
        // full recheck rather than risk changing its semantics.
        assert_eq!(apply_regex_flags("foo", &flags("g")), None);
        // A non-string (hence non-literal-flags) argument cannot be folded.
        assert_eq!(
            apply_regex_flags("foo", &Expr::Literal(ScalarValue::Int32(Some(1)), None)),
            None
        );
    }

    #[test]
    fn test_extract_like_leading_prefix() {
        // Simple prefix patterns (no recheck needed)
        assert_eq!(
            extract_like_leading_prefix("foo%", None),
            Some(("foo".to_string(), false))
        );
        assert_eq!(
            extract_like_leading_prefix("abc%", None),
            Some(("abc".to_string(), false))
        );

        // Patterns with wildcards in the middle (need recheck)
        assert_eq!(
            extract_like_leading_prefix("foo%bar%", None),
            Some(("foo".to_string(), true))
        );
        assert_eq!(
            extract_like_leading_prefix("foo_bar%", None),
            Some(("foo".to_string(), true))
        );
        assert_eq!(
            extract_like_leading_prefix("foo%bar", None),
            Some(("foo".to_string(), true))
        );
        assert_eq!(
            extract_like_leading_prefix("foo_", None),
            Some(("foo".to_string(), true))
        );

        // Not prefix patterns (starts with wildcard)
        assert_eq!(extract_like_leading_prefix("%foo", None), None);
        assert_eq!(extract_like_leading_prefix("_foo%", None), None);
        assert_eq!(extract_like_leading_prefix("%", None), None);

        // No wildcard at all (should use equality)
        assert_eq!(extract_like_leading_prefix("foo", None), None);

        // With escape character
        assert_eq!(
            extract_like_leading_prefix(r"foo\%bar%", Some('\\')),
            Some(("foo%bar".to_string(), false))
        );
        assert_eq!(
            extract_like_leading_prefix(r"foo\_bar%", Some('\\')),
            Some(("foo_bar".to_string(), false))
        );
        assert_eq!(
            extract_like_leading_prefix(r"foo\\bar%", Some('\\')),
            Some(("foo\\bar".to_string(), false))
        );

        // Escaped trailing % is not a wildcard (no wildcards)
        assert_eq!(extract_like_leading_prefix(r"foo\%", Some('\\')), None);

        // With backslash as default escape (for DataFusion starts_with compatibility):
        // "foo\%" means escaped %, no wildcard -> None (should use equality)
        assert_eq!(extract_like_leading_prefix(r"foo\%", None), None);
        // "foo\bar%" - the escape consumes whatever follows it, so \b is a literal
        // 'b' (arrow's LIKE kernel matches "\x" against "x" for any x), and the
        // prefix must be "foobar" or the index would select rows starting with
        // "foo\bar" and miss the correct ones.
        assert_eq!(
            extract_like_leading_prefix(r"foo\bar%", None),
            Some(("foobar".to_string(), false))
        );
        assert_eq!(
            extract_like_leading_prefix(r"foo\bar%", Some('\\')),
            Some(("foobar".to_string(), false))
        );

        // Only backslash escapes are defined by the executor (DataFusion rejects any
        // other ESCAPE character at physical planning); declining keeps the index
        // from answering a query the executor would refuse.
        assert_eq!(extract_like_leading_prefix(r"a!b%", Some('!')), None);

        // Wildcard detection must use the same escape-pair tokenization as prefix
        // extraction: three backslashes then % is the exact literal "\%" (no
        // wildcard), while a trailing % after it is a prefix on "\%".
        assert_eq!(extract_like_leading_prefix(r"\\\%", Some('\\')), None);
        assert_eq!(extract_like_leading_prefix(r"\\\%", None), None);
        assert_eq!(
            extract_like_leading_prefix(r"\\\%%", None),
            Some(("\\%".to_string(), false))
        );

        // Empty pattern
        assert_eq!(extract_like_leading_prefix("", None), None);

        // Mixed escaped and unescaped
        assert_eq!(
            extract_like_leading_prefix(r"foo\%bar%baz%", Some('\\')),
            Some(("foo%bar".to_string(), true))
        );
    }

    #[test]
    fn test_like_expression_parsing() {
        // Test that LIKE expressions are parsed correctly with refine_expr for complex patterns

        let index_info = MockIndexInfoProvider::new(vec![(
            "color",
            ColInfo::new(
                DataType::Utf8,
                Box::new(SargableQueryParser::new(
                    "color_idx".to_string(),
                    "BTree".to_string(),
                    false,
                )),
            ),
        )]);

        // Simple prefix pattern: LIKE 'foo%' -> LikePrefix("foo"), no refine_expr
        let schema = Schema::new(vec![Field::new("color", DataType::Utf8, false)]);
        let df_schema: DFSchema = schema.try_into().unwrap();
        let ctx = get_session_context(&LanceExecutionOptions::default());
        let state = ctx.state();

        let expr = state
            .create_logical_expr("color LIKE 'foo%'", &df_schema)
            .unwrap();
        let result = apply_scalar_indices(expr, &index_info).unwrap();

        assert!(result.scalar_query.is_some(), "Should have scalar_query");
        assert!(
            result.refine_expr.is_none(),
            "Simple prefix should not need refine_expr"
        );

        // Extract the query and verify it's LikePrefix
        if let Some(ScalarIndexExpr::Query(search)) = &result.scalar_query {
            let query = search.query.as_any().downcast_ref::<SargableQuery>();
            assert!(query.is_some(), "Query should be SargableQuery");
            match query.unwrap() {
                SargableQuery::LikePrefix(prefix) => {
                    assert_eq!(prefix, &ScalarValue::Utf8(Some("foo".to_string())));
                }
                _ => panic!("Expected LikePrefix query"),
            }
        } else {
            panic!("Expected Query variant");
        }

        // Escape followed by an ordinary character: LIKE 'a\b%' means "starts with
        // ab" under arrow's LIKE semantics, so the index prefix must be "ab" (and
        // needs no refine). A prefix of "a\b" would select disjoint rows with no
        // recheck to catch it.
        let expr = state
            .create_logical_expr("color LIKE 'a\\b%'", &df_schema)
            .unwrap();
        let result = apply_scalar_indices(expr, &index_info).unwrap();
        assert!(
            result.refine_expr.is_none(),
            "Escaped literal prefix should not need refine_expr"
        );
        if let Some(ScalarIndexExpr::Query(search)) = &result.scalar_query {
            let query = search.query.as_any().downcast_ref::<SargableQuery>();
            match query.unwrap() {
                SargableQuery::LikePrefix(prefix) => {
                    assert_eq!(prefix, &ScalarValue::Utf8(Some("ab".to_string())));
                }
                _ => panic!("Expected LikePrefix query"),
            }
        } else {
            panic!("Expected Query variant");
        }

        // A non-backslash ESCAPE is accepted by the SQL layer but rejected by
        // DataFusion's physical planner; the index must decline rather than answer
        // a query the executor refuses (it would otherwise replace the predicate
        // entirely and skip the planner's rejection).
        let expr = state
            .create_logical_expr("color LIKE 'a!b%' ESCAPE '!'", &df_schema)
            .unwrap();
        let result = apply_scalar_indices(expr, &index_info).unwrap();
        assert!(
            result.scalar_query.is_none(),
            "non-backslash escape must not be accelerated, got {:?}",
            result.scalar_query
        );

        // Complex pattern: LIKE 'foo%bar%' -> LikePrefix("foo"), with refine_expr
        let expr = state
            .create_logical_expr("color LIKE 'foo%bar%'", &df_schema)
            .unwrap();
        let result = apply_scalar_indices(expr, &index_info).unwrap();

        assert!(result.scalar_query.is_some(), "Should have scalar_query");
        assert!(
            result.refine_expr.is_some(),
            "Complex pattern should have refine_expr"
        );

        // Verify the query is still LikePrefix("foo")
        if let Some(ScalarIndexExpr::Query(search)) = &result.scalar_query {
            let query = search.query.as_any().downcast_ref::<SargableQuery>();
            assert!(query.is_some(), "Query should be SargableQuery");
            match query.unwrap() {
                SargableQuery::LikePrefix(prefix) => {
                    assert_eq!(prefix, &ScalarValue::Utf8(Some("foo".to_string())));
                }
                _ => panic!("Expected LikePrefix query"),
            }
        }

        // Verify the refine_expr is the original LIKE expression
        let refine = result.refine_expr.unwrap();
        match refine {
            Expr::Like(like) => {
                assert!(!like.negated);
                assert!(!like.case_insensitive);
                if let Expr::Literal(ScalarValue::Utf8(Some(pattern)), _) = like.pattern.as_ref() {
                    assert_eq!(pattern, "foo%bar%");
                } else {
                    panic!("Expected Utf8 literal pattern");
                }
            }
            _ => panic!("Expected Like expression in refine_expr"),
        }

        // Pattern starting with wildcard: LIKE '%foo' -> no index, only refine
        let expr = state
            .create_logical_expr("color LIKE '%foo'", &df_schema)
            .unwrap();
        let result = apply_scalar_indices(expr, &index_info).unwrap();

        assert!(
            result.scalar_query.is_none(),
            "Pattern starting with wildcard should not use index"
        );
        assert!(result.refine_expr.is_some(), "Should fall back to refine");
    }

    #[test]
    fn test_starts_with_with_underscore_after_optimization() {
        // Test that starts_with with underscore in prefix works correctly after DataFusion optimization
        // DataFusion simplifies starts_with(col, 'test_ns$') to col LIKE 'test_ns$%'
        // The underscore in the prefix should NOT be treated as a wildcard!
        let index_info = MockIndexInfoProvider::new(vec![(
            "object_id",
            ColInfo::new(
                DataType::Utf8,
                Box::new(SargableQueryParser::new(
                    "object_id_idx".to_string(),
                    "BTree".to_string(),
                    false,
                )),
            ),
        )]);

        let schema = Schema::new(vec![Field::new("object_id", DataType::Utf8, false)]);
        let df_schema: DFSchema = schema.try_into().unwrap();
        let ctx = get_session_context(&LanceExecutionOptions::default());
        let state = ctx.state();

        // Create the expression with starts_with containing underscore
        let expr = state
            .create_logical_expr("starts_with(object_id, 'test_ns$')", &df_schema)
            .unwrap();

        // Apply DataFusion simplification (this may convert starts_with to LIKE)
        let simplify_context = SimplifyContext::builder()
            .with_schema(Arc::new(df_schema))
            .with_query_execution_start_time(Some(Utc::now()))
            .build();
        let simplifier =
            datafusion::optimizer::simplify_expressions::ExprSimplifier::new(simplify_context);
        let simplified_expr = simplifier.simplify(expr).unwrap();

        // Apply scalar indices
        let result = apply_scalar_indices(simplified_expr, &index_info).unwrap();

        // The prefix should be "test_ns$", NOT "test"
        // This test documents the current (potentially broken) behavior
        if let Some(ScalarIndexExpr::Query(search)) = &result.scalar_query {
            let query = search
                .query
                .as_any()
                .downcast_ref::<SargableQuery>()
                .unwrap();
            match query {
                SargableQuery::LikePrefix(prefix) => {
                    let prefix_str = match prefix {
                        ScalarValue::Utf8(Some(s)) => s.clone(),
                        _ => panic!("Expected Utf8 prefix"),
                    };
                    // Verify the prefix is correctly extracted with underscore as literal
                    assert_eq!(
                        prefix_str, "test_ns$",
                        "Prefix should be 'test_ns$', not 'test' (underscore should not be a wildcard)"
                    );
                }
                _ => panic!("Expected LikePrefix query"),
            }
        } else {
            // If no scalar query, it means the pattern was not recognized
            panic!("Expected scalar_query to be present");
        }
    }

    #[test]
    fn test_starts_with_to_like_conversion() {
        // Test that starts_with(col, 'prefix') is converted to LikePrefix query
        let index_info = MockIndexInfoProvider::new(vec![(
            "color",
            ColInfo::new(
                DataType::Utf8,
                Box::new(SargableQueryParser::new(
                    "color_idx".to_string(),
                    "BTree".to_string(),
                    false,
                )),
            ),
        )]);

        let schema = Schema::new(vec![Field::new("color", DataType::Utf8, false)]);
        let df_schema: DFSchema = schema.try_into().unwrap();
        let ctx = get_session_context(&LanceExecutionOptions::default());
        let state = ctx.state();

        // starts_with(color, 'foo') should be converted to LikePrefix("foo")
        let expr = state
            .create_logical_expr("starts_with(color, 'foo')", &df_schema)
            .unwrap();
        let result = apply_scalar_indices(expr, &index_info).unwrap();

        assert!(
            result.scalar_query.is_some(),
            "starts_with should use index"
        );
        assert!(
            result.refine_expr.is_none(),
            "Pure prefix starts_with should not need refine_expr"
        );

        // Extract the query and verify it's LikePrefix
        if let Some(ScalarIndexExpr::Query(search)) = &result.scalar_query {
            let query = search.query.as_any().downcast_ref::<SargableQuery>();
            assert!(query.is_some(), "Query should be SargableQuery");
            match query.unwrap() {
                SargableQuery::LikePrefix(prefix) => {
                    assert_eq!(prefix, &ScalarValue::Utf8(Some("foo".to_string())));
                }
                _ => panic!("Expected LikePrefix query"),
            }
        } else {
            panic!("Expected Query variant");
        }

        // Both starts_with and LIKE 'prefix%' should produce the same LikePrefix query
        let like_expr = state
            .create_logical_expr("color LIKE 'foo%'", &df_schema)
            .unwrap();
        let like_result = apply_scalar_indices(like_expr, &index_info).unwrap();

        // Compare the queries - both should be LikePrefix("foo")
        if let (
            Some(ScalarIndexExpr::Query(starts_with_search)),
            Some(ScalarIndexExpr::Query(like_search)),
        ) = (&result.scalar_query, &like_result.scalar_query)
        {
            let sw_query = starts_with_search
                .query
                .as_any()
                .downcast_ref::<SargableQuery>()
                .unwrap();
            let like_query = like_search
                .query
                .as_any()
                .downcast_ref::<SargableQuery>()
                .unwrap();
            assert_eq!(
                sw_query, like_query,
                "starts_with and LIKE 'prefix%' should produce identical queries"
            );
        }
    }

    #[test]
    fn test_sargable_query_parser_utf8view() {
        // Follow-up to PR #7310 / #7139: the BTree `SargableQueryParser` must accept
        // `Utf8View` prefixes for `starts_with` and infix-free LIKE, not only `Utf8` /
        // `LargeUtf8`. DataFusion can coerce the predicate literal to `ScalarValue::Utf8View`;
        // dropping that variant silently skips the index. The `Utf8View` prefix is normalized
        // to `Utf8` (Lance stores `Utf8View` columns as `Utf8`), so the emitted query is a
        // `LikePrefix(Utf8(..))`. `visit_scalar_function` / `visit_like` are exercised directly
        // so the test does not depend on the planner's coercion choices, and the `Utf8` case
        // is a parity control: the pre-existing path must keep behaving identically.
        let parser = SargableQueryParser::new("color_idx".to_string(), "BTree".to_string(), false);

        let assert_like_prefix =
            |indexed: &IndexedExpression, expected: &ScalarValue, needs_refine: bool| {
                assert_eq!(
                    indexed.refine_expr.is_some(),
                    needs_refine,
                    "unexpected refine_expr presence"
                );
                let Some(ScalarIndexExpr::Query(search)) = &indexed.scalar_query else {
                    panic!("expected a scalar index query");
                };
                match search
                    .query
                    .as_any()
                    .downcast_ref::<SargableQuery>()
                    .expect("query should be a SargableQuery")
                {
                    SargableQuery::LikePrefix(prefix) => assert_eq!(prefix, expected),
                    _ => panic!("expected a LikePrefix query"),
                }
            };

        // starts_with(col, <Utf8View prefix>) -> LikePrefix(Utf8). Reuse a real
        // `starts_with` UDF parsed from SQL, then swap in a `Utf8View` literal argument.
        let schema = Schema::new(vec![Field::new("color", DataType::Utf8View, false)]);
        let df_schema: DFSchema = schema.try_into().unwrap();
        let ctx = get_session_context(&LanceExecutionOptions::default());
        let state = ctx.state();
        let Expr::ScalarFunction(starts_with) = state
            .create_logical_expr("starts_with(color, 'foo')", &df_schema)
            .unwrap()
        else {
            panic!("expected starts_with to parse as a scalar function");
        };
        let args = vec![
            starts_with.args[0].clone(),
            Expr::Literal(ScalarValue::Utf8View(Some("foo".to_string())), None),
        ];
        let indexed = parser
            .visit_scalar_function(
                "color",
                &DataType::Utf8View,
                starts_with.func.as_ref(),
                &args,
            )
            .expect("starts_with should use the BTree index");
        assert_like_prefix(&indexed, &ScalarValue::Utf8(Some("foo".to_string())), false);

        // col LIKE <Utf8View pattern>. `visit_like` is called directly so the test does not
        // depend on DataFusion's LIKE type coercion choosing `Utf8View` for the pattern.
        let like = |pattern: ScalarValue| {
            Like::new(
                false,
                Box::new(Expr::Column(Column::new_unqualified("color"))),
                Box::new(Expr::Literal(pattern, None)),
                None,
                false,
            )
        };

        // Pure prefix: routed to the index with no recheck needed.
        let pattern = ScalarValue::Utf8View(Some("foo%".to_string()));
        let indexed = parser
            .visit_like("color", &like(pattern.clone()), &pattern)
            .expect("LIKE prefix should use the BTree index");
        assert_like_prefix(&indexed, &ScalarValue::Utf8(Some("foo".to_string())), false);

        // Wildcards beyond the leading prefix keep the original LIKE as a recheck.
        let pattern = ScalarValue::Utf8View(Some("foo%bar%".to_string()));
        let indexed = parser
            .visit_like("color", &like(pattern.clone()), &pattern)
            .expect("LIKE prefix should use the BTree index");
        assert_like_prefix(&indexed, &ScalarValue::Utf8(Some("foo".to_string())), true);

        // Parity control: the pre-existing `Utf8` path is unchanged.
        let pattern = ScalarValue::Utf8(Some("foo%".to_string()));
        let indexed = parser
            .visit_like("color", &like(pattern.clone()), &pattern)
            .expect("LIKE prefix should use the BTree index");
        assert_like_prefix(&indexed, &ScalarValue::Utf8(Some("foo".to_string())), false);
    }

    /// Run a filter through the real planner so the assertion covers DataFusion's
    /// type coercion instead of a hand-shaped expression.
    fn plan_filter(
        schema: Schema,
        expr: Expr,
        index_info: &dyn IndexInformationProvider,
    ) -> FilterPlan {
        let planner = Planner::new(Arc::new(schema));
        create_filter_plan(planner.optimize_expr(expr).unwrap(), index_info, true).unwrap()
    }

    fn like_expr(pattern: ScalarValue) -> Expr {
        Expr::Like(Like::new(
            false,
            Box::new(Expr::Column(Column::new_unqualified("color"))),
            Box::new(Expr::Literal(pattern, None)),
            None,
            false,
        ))
    }

    fn ngram_index_info() -> MockIndexInfoProvider {
        MockIndexInfoProvider::new(vec![(
            "color",
            ColInfo::new(
                DataType::Utf8,
                Box::new(TextQueryParser::new(
                    "color_idx".to_string(),
                    "NGram".to_string(),
                    true,
                    true,
                    3,
                )),
            ),
        )])
    }

    #[rstest]
    #[case::nul("left\0right", ContainsQuerySupport::Unsupported)]
    #[case::nul_and_space("left\0 right", ContainsQuerySupport::Unsupported)]
    #[case::space("left right", ContainsQuerySupport::NeedsRecheck)]
    #[case::space_only(" ", ContainsQuerySupport::NeedsRecheck)]
    #[case::safe("left_right", ContainsQuerySupport::Exact)]
    fn test_fm_contains_eligibility(#[case] pattern: &str, #[case] support: ContainsQuerySupport) {
        let fm_parser = crate::scalar::fmindex::FMIndexPlugin
            .new_query_parser("color_idx".to_string(), &prost_types::Any::default())
            .unwrap();
        let index_info =
            MockIndexInfoProvider::new(vec![("color", ColInfo::new(DataType::Utf8, fm_parser))]);
        let expr = datafusion::functions::string::expr_fn::contains(col("color"), lit(pattern));
        let schema = Schema::new(vec![Field::new("color", DataType::Utf8, true)]);
        let plan = plan_filter(schema.clone(), expr.clone(), &index_info);
        let is_supported = support != ContainsQuerySupport::Unsupported;
        assert_eq!(plan.index_query.is_some(), is_supported);
        if let Some(query) = plan.index_query.as_ref() {
            assert_eq!(
                query.needs_recheck(),
                support == ContainsQuerySupport::NeedsRecheck
            );
            assert_eq!(plan.skip_recheck, support == ContainsQuerySupport::Exact);
        }
        let negated = plan_filter(schema.clone(), !expr.clone(), &index_info);
        if support != ContainsQuerySupport::Exact {
            assert!(negated.index_query.is_none());
            assert!(negated.refine_expr.is_some());
            let safe = datafusion::functions::string::expr_fn::contains(col("color"), lit("right"));
            let combined = plan_filter(schema.clone(), expr.clone().and(safe.clone()), &index_info);
            assert!(combined.index_query.is_some());
            assert_eq!(combined.refine_expr.is_some(), !is_supported);
            assert_eq!(combined.skip_recheck, !is_supported);
            let combined = plan_filter(schema.clone(), expr.clone().or(safe), &index_info);
            assert_eq!(combined.index_query.is_some(), is_supported);
            assert_eq!(combined.refine_expr.is_some(), !is_supported);
            assert!(!combined.skip_recheck);
        }
        // NGRAM retains its existing eligibility for both normalized bytes.
        let ngram_plan = plan_filter(schema, expr, &ngram_index_info());
        assert_eq!(
            ngram_plan.index_query.is_some(),
            pattern.chars().count() >= 3
        );
    }

    fn expect_query<Q: AnyQuery>(plan: &FilterPlan) -> &Q {
        let Some(ScalarIndexExpr::Query(search)) = plan.index_query.as_ref() else {
            panic!("expected a scalar index query, got {:?}", plan.index_query);
        };
        assert_eq!(search.column, "color");
        assert_eq!(search.index_name, "color_idx");
        search
            .query
            .as_any()
            .downcast_ref::<Q>()
            .expect("unexpected query type")
    }

    // A `LIKE` whose pattern literal is a wider string variant than the indexed
    // column makes DataFusion's `like_coercion` promote *both* operands, which wraps
    // the column in a `Cast`.  Unlike a comparison, no later pass unwraps that cast,
    // so index discovery has to look through it or the predicate silently falls back
    // to a full scan.
    #[rstest]
    #[case::utf8_view(ScalarValue::Utf8View(Some("%foobar%".to_string())))]
    #[case::large_utf8(ScalarValue::LargeUtf8(Some("%foobar%".to_string())))]
    #[case::utf8(ScalarValue::Utf8(Some("%foobar%".to_string())))]
    fn test_planner_ngram_like_string_variants(#[case] pattern: ScalarValue) {
        let index_info = ngram_index_info();
        let plan = plan_filter(
            Schema::new(vec![Field::new("color", DataType::Utf8, true)]),
            like_expr(pattern),
            &index_info,
        );

        assert_eq!(
            expect_query::<TextQuery>(&plan),
            &TextQuery::Regex(".*foobar.*".to_string())
        );
        assert!(plan.refine_expr.is_some());
        assert!(!plan.skip_recheck);
    }

    // The emitted bound must carry the *indexed* column's string variant, not the
    // pattern's: a `LargeUtf8` bound against `Utf8` page statistics compares as
    // `None` in the zone map (pruning every zone) and fails the BTree's physical
    // `LIKE`, which asserts both sides share a type.
    #[rstest]
    #[case::utf8_col_utf8_pattern(DataType::Utf8, ScalarValue::Utf8(Some("foo%".to_string())), ScalarValue::Utf8(Some("foo".to_string())))]
    #[case::utf8_col_view_pattern(DataType::Utf8, ScalarValue::Utf8View(Some("foo%".to_string())), ScalarValue::Utf8(Some("foo".to_string())))]
    #[case::utf8_col_large_pattern(DataType::Utf8, ScalarValue::LargeUtf8(Some("foo%".to_string())), ScalarValue::Utf8(Some("foo".to_string())))]
    #[case::large_col_large_pattern(DataType::LargeUtf8, ScalarValue::LargeUtf8(Some("foo%".to_string())), ScalarValue::LargeUtf8(Some("foo".to_string())))]
    #[case::large_col_view_pattern(DataType::LargeUtf8, ScalarValue::Utf8View(Some("foo%".to_string())), ScalarValue::LargeUtf8(Some("foo".to_string())))]
    #[case::large_col_utf8_pattern(DataType::LargeUtf8, ScalarValue::Utf8(Some("foo%".to_string())), ScalarValue::LargeUtf8(Some("foo".to_string())))]
    fn test_planner_like_prefix_normalizes_to_index_type(
        #[case] column_type: DataType,
        #[case] pattern: ScalarValue,
        #[case] expected_prefix: ScalarValue,
    ) {
        let index_info = MockIndexInfoProvider::new(vec![(
            "color",
            ColInfo::new(
                column_type.clone(),
                Box::new(SargableQueryParser::new(
                    "color_idx".to_string(),
                    "BTree".to_string(),
                    false,
                )),
            ),
        )]);
        let plan = plan_filter(
            Schema::new(vec![Field::new("color", column_type, true)]),
            like_expr(pattern),
            &index_info,
        );

        assert_eq!(
            expect_query::<SargableQuery>(&plan),
            &SargableQuery::LikePrefix(expected_prefix)
        );
        assert!(plan.refine_expr.is_none());
        assert!(plan.skip_recheck);
    }

    // `regexp_like`'s per-argument coercible signature never unifies its arguments,
    // so the flags literal reaches the parser with whatever string variant the
    // caller built and the column is left uncast.  The flag is `s` rather than `i`
    // because a case-insensitive pattern yields no usable trigram.
    #[rstest]
    #[case::utf8(ScalarValue::Utf8(Some("s".to_string())))]
    #[case::large_utf8(ScalarValue::LargeUtf8(Some("s".to_string())))]
    #[case::utf8_view(ScalarValue::Utf8View(Some("s".to_string())))]
    fn test_planner_regexp_flags_string_variants(#[case] flags: ScalarValue) {
        let schema = Schema::new(vec![Field::new("color", DataType::Utf8, true)]);
        let df_schema: DFSchema = schema.clone().try_into().unwrap();
        let ctx = get_session_context(&LanceExecutionOptions::default());
        let Expr::ScalarFunction(mut regexp_like) = ctx
            .state()
            .create_logical_expr("regexp_like(color, 'foobar', 's')", &df_schema)
            .unwrap()
        else {
            panic!("expected regexp_like to parse as a scalar function");
        };
        regexp_like.args[2] = Expr::Literal(flags, None);

        let index_info = ngram_index_info();
        let plan = plan_filter(schema, Expr::ScalarFunction(regexp_like), &index_info);

        assert_eq!(
            expect_query::<TextQuery>(&plan),
            &TextQuery::Regex("(?s)foobar".to_string())
        );
    }

    // Looking through a cast is only sound while it stays inside the string types,
    // which share a value domain and an ordering.  A cast that crosses out of them
    // changes what the predicate means, so the index must not answer it.
    #[test]
    fn test_planner_rejects_cast_out_of_string_types() {
        let index_info = MockIndexInfoProvider::new(vec![(
            "color",
            ColInfo::new(
                DataType::Utf8,
                Box::new(SargableQueryParser::new(
                    "color_idx".to_string(),
                    "BTree".to_string(),
                    false,
                )),
            ),
        )]);
        let schema = Schema::new(vec![Field::new("color", DataType::Utf8, true)]);
        let planner = Planner::new(Arc::new(schema));
        let expr = planner
            .parse_filter("cast(color as bigint) is null")
            .unwrap();
        let plan =
            create_filter_plan(planner.optimize_expr(expr).unwrap(), &index_info, true).unwrap();

        assert!(plan.index_query.is_none());
        assert_eq!(plan.refine_expr, plan.full_expr);
    }

    // The same guard from the other side: the cast target is a string type but the
    // indexed values are not, so the index's ordering is not the string ordering.
    #[test]
    fn test_planner_rejects_cast_from_non_string_column() {
        let index_info = MockIndexInfoProvider::new(vec![(
            "color",
            ColInfo::new(
                DataType::LargeBinary,
                Box::new(SargableQueryParser::new(
                    "color_idx".to_string(),
                    "BTree".to_string(),
                    false,
                )),
            ),
        )]);
        let plan = plan_filter(
            Schema::new(vec![Field::new("color", DataType::LargeBinary, true)]),
            like_expr(ScalarValue::Utf8(Some("foo%".to_string()))),
            &index_info,
        );

        assert!(plan.index_query.is_none());
    }

    #[test]
    fn test_sargable_query_parser_without_like_prefix() {
        // Bitmap indexes configure the parser with `without_like_prefix`: a bitmap index
        // cannot answer `LikePrefix` queries (its `search` rejects them), so `starts_with` /
        // `LIKE 'prefix%'` must not be turned into an index query. Returning `None` lets the
        // predicate fall back to ordinary filtering instead of failing at search time.
        let bitmap_parser =
            SargableQueryParser::new("color_idx".to_string(), "BITMAP".to_string(), false)
                .without_like_prefix();
        let btree_parser =
            SargableQueryParser::new("color_idx".to_string(), "BTree".to_string(), false);

        let schema = Schema::new(vec![Field::new("color", DataType::Utf8, false)]);
        let df_schema: DFSchema = schema.try_into().unwrap();
        let ctx = get_session_context(&LanceExecutionOptions::default());
        let state = ctx.state();
        let Expr::ScalarFunction(starts_with) = state
            .create_logical_expr("starts_with(color, 'foo')", &df_schema)
            .unwrap()
        else {
            panic!("expected starts_with to parse as a scalar function");
        };

        let pattern = ScalarValue::Utf8(Some("foo%".to_string()));
        let like = Like::new(
            false,
            Box::new(Expr::Column(Column::new_unqualified("color"))),
            Box::new(Expr::Literal(pattern.clone(), None)),
            None,
            false,
        );

        // Bitmap parser: both prefix paths fall back (return `None`).
        assert!(
            bitmap_parser
                .visit_scalar_function(
                    "color",
                    &DataType::Utf8,
                    starts_with.func.as_ref(),
                    &starts_with.args,
                )
                .is_none(),
            "bitmap parser must not emit a LikePrefix for starts_with"
        );
        assert!(
            bitmap_parser.visit_like("color", &like, &pattern).is_none(),
            "bitmap parser must not emit a LikePrefix for LIKE"
        );

        // A prefix-capable parser (e.g. BTree) still emits the index query.
        assert!(
            btree_parser
                .visit_scalar_function(
                    "color",
                    &DataType::Utf8,
                    starts_with.func.as_ref(),
                    &starts_with.args,
                )
                .is_some(),
            "BTree parser should still emit a LikePrefix for starts_with"
        );
        assert!(
            btree_parser.visit_like("color", &like, &pattern).is_some(),
            "BTree parser should still emit a LikePrefix for LIKE"
        );
    }

    #[test]
    fn test_serialize_index_expr_result_round_trip() {
        use lance_select::{RowAddrMask, RowAddrTreeMap};

        for format in [
            IndexExprResultWireFormat::TwoMask,
            IndexExprResultWireFormat::ThreeVariant,
        ] {
            let mut addrs = RowAddrTreeMap::new();
            addrs.insert_range(0..5);
            addrs.insert_range(100..103);

            let mut fragments_covered = RoaringBitmap::new();
            fragments_covered.insert(0);
            fragments_covered.insert(7);

            let cases = [
                (
                    "exact",
                    IndexExprResult::exact(RowAddrMask::from_allowed(addrs.clone())),
                ),
                (
                    "at_most",
                    IndexExprResult::at_most(RowAddrMask::from_allowed(addrs.clone())),
                ),
                (
                    "at_least",
                    IndexExprResult::at_least(RowAddrMask::from_allowed(addrs)),
                ),
            ];

            for (label, original) in cases {
                let batch = original.serialize(&fragments_covered, format).unwrap();
                assert_eq!(
                    batch.schema(),
                    *format.schema(),
                    "format {format:?}, case {label}"
                );
                assert_eq!(batch.num_rows(), 2, "format {format:?}, case {label}");

                let (round_tripped, round_tripped_frags) =
                    IndexExprResult::deserialize(&batch).unwrap();
                assert_eq!(
                    round_tripped.lower, original.lower,
                    "format {format:?}, case {label}: lower"
                );
                assert_eq!(
                    round_tripped.upper, original.upper,
                    "format {format:?}, case {label}: upper"
                );
                assert_eq!(
                    round_tripped_frags, fragments_covered,
                    "format {format:?}, case {label}: frags"
                );
                assert_eq!(
                    round_tripped.is_exact(),
                    original.is_exact(),
                    "format {format:?}, case {label}"
                );
                assert_eq!(
                    round_tripped.is_at_most(),
                    original.is_at_most(),
                    "format {format:?}, case {label}"
                );
                assert_eq!(
                    round_tripped.is_at_least(),
                    original.is_at_least(),
                    "format {format:?}, case {label}"
                );
            }
        }
    }

    /// Exact results encode `upper` as a fully-null column on the wire — the
    /// payload only needs to ship once. `RowAddrMask::into_arrow` never
    /// produces a fully-null array (it always sets exactly one of the two
    /// rows), so the sentinel can't collide with a real mask. This pins
    /// both halves: exact ⇒ upper fully null, non-exact ⇒ upper carries the
    /// real mask.
    #[test]
    fn test_serialize_omits_upper_when_exact() {
        use lance_select::{RowAddrMask, RowAddrTreeMap};

        let mask = RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(0u64..5));
        let fragments_covered = RoaringBitmap::from_iter([0u32]);

        use arrow::array::AsArray;

        // Exact: upper column must be fully null on the wire.
        let exact_batch = IndexExprResult::exact(mask.clone())
            .serialize(&fragments_covered, IndexExprResultWireFormat::TwoMask)
            .unwrap();
        let exact_upper = exact_batch["upper"].as_binary::<i32>();
        assert!(exact_upper.is_null(0) && exact_upper.is_null(1));

        // Non-exact (at_most): upper column must carry the upper mask, so at
        // least one row is non-null (`AllowList(mask)` puts the payload at
        // row 1).
        let at_most_batch = IndexExprResult::at_most(mask.clone())
            .serialize(&fragments_covered, IndexExprResultWireFormat::TwoMask)
            .unwrap();
        let at_most_upper = at_most_batch["upper"].as_binary::<i32>();
        assert!(!(at_most_upper.is_null(0) && at_most_upper.is_null(1)));

        // Non-exact (at_least): upper = all_rows, which `into_arrow`
        // encodes as `BlockList(empty)` — row 0 holds the empty-tree bytes,
        // row 1 is null. Round-trip must preserve `is_at_least`.
        let at_least_batch = IndexExprResult::at_least(mask)
            .serialize(&fragments_covered, IndexExprResultWireFormat::TwoMask)
            .unwrap();
        let at_least_upper = at_least_batch["upper"].as_binary::<i32>();
        assert!(!at_least_upper.is_null(0));
        let (round_tripped, _) = IndexExprResult::deserialize(&at_least_batch).unwrap();
        assert!(round_tripped.is_at_least());
        assert!(!round_tripped.is_exact());
    }

    /// A refined `IndexExprResult` (`lower` strictly inside a non-universe
    /// `upper`) has no legacy three-shape encoding. The serializer
    /// must not error in that case — it must degrade to `AtMost(upper)` so
    /// older read planners still see a valid superset and recheck.
    #[test]
    fn test_three_variant_serialize_refined_degrades_to_at_most() {
        use lance_select::{RowAddrMask, RowAddrTreeMap};

        let lower_addrs = RowAddrTreeMap::from_iter(0u64..3);
        let upper_addrs = RowAddrTreeMap::from_iter(0u64..10);
        let refined = IndexExprResult::new(
            RowAddrMask::from_allowed(lower_addrs),
            RowAddrMask::from_allowed(upper_addrs.clone()),
        );
        assert!(!refined.is_exact() && !refined.is_at_most() && !refined.is_at_least());

        let fragments_covered = RoaringBitmap::from_iter([0u32, 1]);

        let batch = refined
            .serialize(&fragments_covered, IndexExprResultWireFormat::ThreeVariant)
            .unwrap();
        assert_eq!(
            batch.schema(),
            *IndexExprResultWireFormat::ThreeVariant.schema()
        );

        // Discriminant 1 == AtMost; the round-tripped result carries the
        // original `upper` as the AtMost mask (empty lower, upper = upper).
        let (round_tripped, round_tripped_frags) = IndexExprResult::deserialize(&batch).unwrap();
        assert!(round_tripped.is_at_most());
        assert_eq!(round_tripped.upper, RowAddrMask::from_allowed(upper_addrs));
        assert_eq!(round_tripped_frags, fragments_covered);
    }

    /// Regression test: when two JSON indices target different paths on the same
    /// column, a query against one path must be routed to its own index instead
    /// of being intercepted by whichever parser was registered first.
    #[test]
    fn test_multi_json_indices_route_by_path() {
        // Build a MultiQueryParser containing two JSON sub-parsers: one for
        // path "a" and one for path "b".
        let mut multi = MultiQueryParser::single(Box::new(JsonQueryParser::new(
            "a".to_string(),
            Box::new(SargableQueryParser::new(
                "json_a_idx".to_string(),
                "Json".to_string(),
                false,
            )),
        )));
        multi.add(Box::new(JsonQueryParser::new(
            "b".to_string(),
            Box::new(SargableQueryParser::new(
                "json_b_idx".to_string(),
                "Json".to_string(),
                false,
            )),
        )));

        let index_info = MockIndexInfoProvider::new(vec![(
            "json",
            ColInfo::with_multi(DataType::LargeBinary, Box::new(multi)),
        )]);

        // Query against path "$.b" must hit the "$.b" index.
        let expected_b = IndexedExpression::index_query(
            "json".to_string(),
            "json_b_idx".to_string(),
            "Json".to_string(),
            Arc::new(JsonQuery::new(
                Arc::new(SargableQuery::Equals(ScalarValue::Utf8(Some(
                    "foo".to_string(),
                )))),
                "b".to_string(),
            )),
        );
        check(
            &index_info,
            "json_get_string(json, 'b') = 'foo'",
            Some(expected_b),
            false,
        );

        // Query against path "$.a" must hit the "$.a" index.
        let expected_a = IndexedExpression::index_query(
            "json".to_string(),
            "json_a_idx".to_string(),
            "Json".to_string(),
            Arc::new(JsonQuery::new(
                Arc::new(SargableQuery::Equals(ScalarValue::Utf8(Some(
                    "foo".to_string(),
                )))),
                "a".to_string(),
            )),
        );
        check(
            &index_info,
            "json_get_string(json, 'a') = 'foo'",
            Some(expected_a),
            false,
        );

        // Query against an unindexed path must not bind to either index.
        check_no_index(&index_info, "json_get_string(json, 'c') = 'foo'");
    }

    /// Regression test for https://github.com/lance-format/lance/issues/7091.
    ///
    /// When a column carries both a bloom filter (equality only) and a btree
    /// (ranges) index, parser selection must not commit to a single index based
    /// on the column reference alone.  With the bloom filter registered first,
    /// a range query like `size > 7` would otherwise be intercepted by the
    /// bloom parser (which returns `None` for ranges) and fall back to a full
    /// scan, even though the btree can serve it.
    #[test]
    fn test_multi_index_defers_to_operator_capability() {
        // Register the bloom filter *first* so the pre-fix "first valid
        // reference wins" behavior would route every query to it.
        let mut multi = MultiQueryParser::single(Box::new(BloomFilterQueryParser::new(
            "size_bloom_idx".to_string(),
            "BloomFilter".to_string(),
            false,
        )));
        multi.add(Box::new(SargableQueryParser::new(
            "size_btree_idx".to_string(),
            "BTree".to_string(),
            false,
        )));

        let index_info = MockIndexInfoProvider::new(vec![(
            "size",
            ColInfo::with_multi(DataType::Float32, Box::new(multi)),
        )]);

        // `size > 7`: bloom can't serve ranges, so the btree must pick it up.
        check(
            &index_info,
            "size > 7",
            Some(IndexedExpression::index_query(
                "size".to_string(),
                "size_btree_idx".to_string(),
                "BTree".to_string(),
                Arc::new(SargableQuery::Range(
                    Bound::Excluded(ScalarValue::Float32(Some(7.0))),
                    Bound::Unbounded,
                )),
            )),
            false,
        );

        // `size = 7`: the bloom filter is registered first and serves equality,
        // so it still wins for the query shape it supports.
        check(
            &index_info,
            "size = 7",
            Some(IndexedExpression::index_query_with_recheck(
                "size".to_string(),
                "size_bloom_idx".to_string(),
                "BloomFilter".to_string(),
                Arc::new(BloomFilterQuery::Equals(ScalarValue::Float32(Some(7.0)))),
                false,
            )),
            false,
        );
    }

    #[test]
    fn null_recheck_is_scoped_to_the_chosen_index() {
        let mut multi = MultiQueryParser::single(Box::new(
            SargableQueryParser::new("a".into(), "ZoneMap".into(), true).with_exact_null_tracking(),
        ));
        for name in ["b", "a"] {
            multi.add(Box::new(SargableQueryParser::new(
                name.into(),
                "ZoneMap".into(),
                true,
            )));
            let query = multi.visit_is_null("v").unwrap().scalar_query.unwrap();
            assert_eq!(query.needs_recheck(), name == "a");
        }
    }

    /// A zone map is registered before a btree on the same column. The btree
    /// answers exactly, so it takes over once it is known to cover at least
    /// the fragments the zone map covers.
    #[rstest]
    #[case::unknown_coverage(None, None, false)]
    #[case::unknown_first_coverage(None, Some(0..2), false)]
    #[case::unknown_exact_coverage(Some(0..2), None, false)]
    #[case::equal_coverage(Some(0..2), Some(0..2), true)]
    #[case::exact_covers_more(Some(0..2), Some(0..3), true)]
    #[case::exact_covers_less(Some(0..2), Some(0..1), false)]
    #[case::exact_covers_other_fragments(Some(0..2), Some(1..3), false)]
    fn test_multi_index_prefers_exact_index_with_enough_coverage(
        #[case] zone_map_fragments: Option<std::ops::Range<u32>>,
        #[case] btree_fragments: Option<std::ops::Range<u32>>,
        #[case] prefers_btree: bool,
    ) {
        let mut multi = MultiQueryParser::single(Box::new(SargableQueryParser::new(
            "x_zonemap".to_string(),
            "ZoneMap".to_string(),
            true,
        )));
        multi.add(Box::new(SargableQueryParser::new(
            "x_btree".to_string(),
            "BTree".to_string(),
            false,
        )));
        for (index_name, fragments) in [
            ("x_zonemap", zone_map_fragments),
            ("x_btree", btree_fragments),
        ] {
            if let Some(fragments) = fragments {
                multi
                    .set_fragment_bitmap(index_name, Arc::new(RoaringBitmap::from_iter(fragments)));
            }
        }
        let index_info = MockIndexInfoProvider::new(vec![(
            "x",
            ColInfo::with_multi(DataType::Int64, Box::new(multi)),
        )]);

        let index = if prefers_btree {
            "x_btree(BTree)"
        } else {
            "x_zonemap(ZoneMap)"
        };
        for (filter, query) in [
            ("x = 7", "x = 7"),
            ("x IN (1, 2)", "x IN [1,2]"),
            ("x BETWEEN 3 AND 5", "x >= 3 && x <= 5"),
            ("x IS NULL", "x IS NULL"),
        ] {
            let scalar_query = parse_int64_filter(filter, &index_info)
                .scalar_query
                .unwrap();
            assert_eq!(
                scalar_query.to_string(),
                format!("[{query}]@{index}"),
                "{filter}"
            );
            assert_eq!(scalar_query.needs_recheck(), !prefers_btree, "{filter}");
        }

        // Only an exact search can be negated, so the zone map leaves `!=` to a scan.
        let negated = parse_int64_filter("x != 7", &index_info).scalar_query;
        assert_eq!(
            negated.map(|query| query.to_string()),
            prefers_btree.then(|| "NOT([x = 7]@x_btree(BTree))".to_string())
        );
    }

    /// Execution opens every segment of an index, so an index answers IS NULL
    /// exactly only when all its segments do. Index `a` is registered first.
    /// Index `b` takes over when `a` is inexact and `b` is exact.
    #[rstest]
    #[case::all_segments_exact([false, false], [true, true], "b", false)]
    #[case::later_segment_inexact([false, false], [true, false], "a", true)]
    #[case::earlier_segment_inexact([false, false], [false, true], "a", true)]
    #[case::first_index_exact([true, true], [true, true], "a", false)]
    #[case::first_index_later_segment_inexact([true, false], [true, true], "b", false)]
    fn test_multi_index_exact_index_needs_every_segment_exact(
        #[case] a_segments_track_nulls: [bool; 2],
        #[case] b_segments_track_nulls: [bool; 2],
        #[case] expected_index: &str,
        #[case] needs_recheck: bool,
    ) {
        let zone_map = |index_name: &str, tracks_nulls: bool| {
            let parser = SargableQueryParser::new(index_name.into(), "ZoneMap".into(), true);
            Box::new(if tracks_nulls {
                parser.with_exact_null_tracking()
            } else {
                parser
            })
        };
        let [first, second] = a_segments_track_nulls;
        let mut multi = MultiQueryParser::single(zone_map("a", first));
        multi.add(zone_map("a", second));
        for tracks_nulls in b_segments_track_nulls {
            multi.add(zone_map("b", tracks_nulls));
        }
        for index_name in ["a", "b"] {
            multi.set_fragment_bitmap(index_name, Arc::new(RoaringBitmap::from_iter([0_u32])));
        }

        let indexed = multi.visit_is_null("v").unwrap();
        let Some(ScalarIndexExpr::Query(search)) = &indexed.scalar_query else {
            panic!("expected a scalar index query");
        };
        assert_eq!(search.index_name, expected_index);
        assert_eq!(search.needs_recheck, needs_recheck);
    }

    /// The btree answers `LIKE 'foo%bar%'` through the leading prefix only and
    /// leaves the rest to a refine expression, so the first index keeps it.
    #[test]
    fn test_multi_index_keeps_first_index_for_partly_exact_answer() {
        let mut multi = MultiQueryParser::single(Box::new(SargableQueryParser::new(
            "color_zonemap".to_string(),
            "ZoneMap".to_string(),
            true,
        )));
        multi.add(Box::new(SargableQueryParser::new(
            "color_btree".to_string(),
            "BTree".to_string(),
            false,
        )));
        for index_name in ["color_zonemap", "color_btree"] {
            multi.set_fragment_bitmap(index_name, Arc::new(RoaringBitmap::from_iter([0_u32])));
        }

        for (pattern, expected_index) in [("foo%", "color_btree"), ("foo%bar%", "color_zonemap")] {
            let pattern = ScalarValue::Utf8(Some(pattern.to_string()));
            let like = Like::new(
                false,
                Box::new(Expr::Column(Column::new_unqualified("color"))),
                Box::new(Expr::Literal(pattern.clone(), None)),
                None,
                false,
            );
            let indexed = multi.visit_like("color", &like, &pattern).unwrap();
            let Some(ScalarIndexExpr::Query(search)) = &indexed.scalar_query else {
                panic!("expected a scalar index query");
            };
            assert_eq!(search.index_name, expected_index, "{pattern}");
        }
    }

    #[test]
    fn test_optimize_nested_and_tree() {
        use super::{ScalarIndexExpr, ScalarIndexSearch};
        use crate::scalar::SargableQuery;
        use datafusion_common::ScalarValue;
        use std::ops::Bound;
        use std::sync::Arc;

        // Simulate: AND(AND(fqdn@idx_fqdn, log_time >= X @idx_time), AND(log_time <= Y @idx_time, channel@idx_ch))
        let fqdn_query = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "fqdn".to_string(),
            index_name: "fqdn_idx".to_string(),
            index_type: "".to_string(),
            query: Arc::new(SargableQuery::Equals(ScalarValue::Utf8(Some(
                "eng.bhd.0068".to_string(),
            )))),
            needs_recheck: false,
            fragment_bitmap: None,
        });
        let time_gte = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "log_time".to_string(),
            index_name: "log_time_idx".to_string(),
            index_type: "".to_string(),
            query: Arc::new(SargableQuery::Range(
                Bound::Included(ScalarValue::Int64(Some(100))),
                Bound::Unbounded,
            )),
            needs_recheck: false,
            fragment_bitmap: None,
        });
        let time_lte = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "log_time".to_string(),
            index_name: "log_time_idx".to_string(),
            index_type: "".to_string(),
            query: Arc::new(SargableQuery::Range(
                Bound::Unbounded,
                Bound::Included(ScalarValue::Int64(Some(200))),
            )),
            needs_recheck: false,
            fragment_bitmap: None,
        });
        let channel_query = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "channel".to_string(),
            index_name: "channel_idx".to_string(),
            index_type: "".to_string(),
            query: Arc::new(SargableQuery::Equals(ScalarValue::Utf8(Some(
                "/ados/node/monitor".to_string(),
            )))),
            needs_recheck: false,
            fragment_bitmap: None,
        });

        // Build nested AND: AND(AND(fqdn, time_gte), AND(time_lte, channel))
        let nested = ScalarIndexExpr::And(
            Box::new(ScalarIndexExpr::And(
                Box::new(fqdn_query),
                Box::new(time_gte),
            )),
            Box::new(ScalarIndexExpr::And(
                Box::new(time_lte),
                Box::new(channel_query),
            )),
        );

        // Optimize should merge time_gte + time_lte into a single Range
        let optimized = nested.optimize();

        // The optimized tree should contain a merged Range(Included(100), Included(200))
        // and the other queries as separate leaves
        // Let's verify by collecting leaves
        let mut leaves = Vec::new();
        optimized.collect_and_leaves(&mut leaves, true);

        // Should have 3 leaves: fqdn, merged_time, channel
        assert_eq!(
            leaves.len(),
            3,
            "Expected 3 leaves after merge, got: {:?}",
            leaves
        );

        // Find the merged time query
        let time_query = leaves
            .iter()
            .find(|l| {
                if let ScalarIndexExpr::Query(s) = l {
                    s.index_name == "log_time_idx"
                } else {
                    false
                }
            })
            .expect("Should have a log_time query");

        if let ScalarIndexExpr::Query(s) = time_query {
            let range = s.query.as_any().downcast_ref::<SargableQuery>().unwrap();
            assert_eq!(
                *range,
                SargableQuery::Range(
                    Bound::Included(ScalarValue::Int64(Some(100))),
                    Bound::Included(ScalarValue::Int64(Some(200))),
                ),
                "Range should be merged into closed interval"
            );
        }
    }

    #[test]
    fn test_optimize_no_merge_different_indexes() {
        use super::{ScalarIndexExpr, ScalarIndexSearch};
        use crate::scalar::SargableQuery;
        use datafusion_common::ScalarValue;
        use std::ops::Bound;
        use std::sync::Arc;

        // Two range queries on DIFFERENT indexes should NOT be merged
        let range_a = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "a".to_string(),
            index_name: "idx_a".to_string(),
            index_type: "".to_string(),
            query: Arc::new(SargableQuery::Range(
                Bound::Included(ScalarValue::Int64(Some(10))),
                Bound::Unbounded,
            )),
            needs_recheck: false,
            fragment_bitmap: None,
        });
        let range_b = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "b".to_string(),
            index_name: "idx_b".to_string(),
            index_type: "".to_string(),
            query: Arc::new(SargableQuery::Range(
                Bound::Unbounded,
                Bound::Included(ScalarValue::Int64(Some(100))),
            )),
            needs_recheck: false,
            fragment_bitmap: None,
        });

        let expr = ScalarIndexExpr::And(Box::new(range_a), Box::new(range_b));
        let optimized = expr.optimize();

        // Should remain as two separate leaves (not merged)
        let mut leaves = Vec::new();
        optimized.collect_and_leaves(&mut leaves, true);
        assert_eq!(leaves.len(), 2);
    }

    #[test]
    fn test_optimize_no_merge_non_range() {
        use super::{ScalarIndexExpr, ScalarIndexSearch};
        use crate::scalar::SargableQuery;
        use datafusion_common::ScalarValue;
        use std::ops::Bound;
        use std::sync::Arc;

        // Equals + Range on same index should NOT merge
        let eq_query = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "x".to_string(),
            index_name: "idx_x".to_string(),
            index_type: "".to_string(),
            query: Arc::new(SargableQuery::Equals(ScalarValue::Int64(Some(42)))),
            needs_recheck: false,
            fragment_bitmap: None,
        });
        let range_query = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "x".to_string(),
            index_name: "idx_x".to_string(),
            index_type: "".to_string(),
            query: Arc::new(SargableQuery::Range(
                Bound::Unbounded,
                Bound::Included(ScalarValue::Int64(Some(100))),
            )),
            needs_recheck: false,
            fragment_bitmap: None,
        });

        let expr = ScalarIndexExpr::And(Box::new(eq_query), Box::new(range_query));
        let optimized = expr.optimize();

        let mut leaves = Vec::new();
        optimized.collect_and_leaves(&mut leaves, true);
        assert_eq!(leaves.len(), 2, "Equals + Range should not merge");
    }

    #[test]
    fn test_optimize_exclusive_bounds() {
        use super::{ScalarIndexExpr, ScalarIndexSearch};
        use crate::scalar::SargableQuery;
        use datafusion_common::ScalarValue;
        use std::ops::Bound;
        use std::sync::Arc;

        // x > 10 AND x < 20 → Range(Excluded(10), Excluded(20))
        let gt = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "x".to_string(),
            index_name: "idx_x".to_string(),
            index_type: "".to_string(),
            query: Arc::new(SargableQuery::Range(
                Bound::Excluded(ScalarValue::Int64(Some(10))),
                Bound::Unbounded,
            )),
            needs_recheck: false,
            fragment_bitmap: None,
        });
        let lt = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "x".to_string(),
            index_name: "idx_x".to_string(),
            index_type: "".to_string(),
            query: Arc::new(SargableQuery::Range(
                Bound::Unbounded,
                Bound::Excluded(ScalarValue::Int64(Some(20))),
            )),
            needs_recheck: false,
            fragment_bitmap: None,
        });

        let expr = ScalarIndexExpr::And(Box::new(gt), Box::new(lt));
        let optimized = expr.optimize();

        let mut leaves = Vec::new();
        optimized.collect_and_leaves(&mut leaves, true);
        assert_eq!(leaves.len(), 1);

        if let ScalarIndexExpr::Query(s) = &leaves[0] {
            let range = s.query.as_any().downcast_ref::<SargableQuery>().unwrap();
            assert_eq!(
                *range,
                SargableQuery::Range(
                    Bound::Excluded(ScalarValue::Int64(Some(10))),
                    Bound::Excluded(ScalarValue::Int64(Some(20))),
                )
            );
        } else {
            panic!("Expected a Query leaf");
        }
    }

    #[test]
    fn test_optimize_preserves_or_and_not() {
        use super::{ScalarIndexExpr, ScalarIndexSearch};
        use crate::scalar::SargableQuery;
        use datafusion_common::ScalarValue;
        use std::ops::Bound;
        use std::sync::Arc;

        // AND(OR(a, b), Range_gte, Range_lte)
        // OR node should be preserved, ranges should merge
        let or_node = ScalarIndexExpr::Or(
            Box::new(ScalarIndexExpr::Query(ScalarIndexSearch {
                column: "c".to_string(),
                index_name: "idx_c".to_string(),
                index_type: "".to_string(),
                query: Arc::new(SargableQuery::Equals(ScalarValue::Utf8(Some(
                    "a".to_string(),
                )))),
                needs_recheck: false,
                fragment_bitmap: None,
            })),
            Box::new(ScalarIndexExpr::Query(ScalarIndexSearch {
                column: "c".to_string(),
                index_name: "idx_c".to_string(),
                index_type: "".to_string(),
                query: Arc::new(SargableQuery::Equals(ScalarValue::Utf8(Some(
                    "b".to_string(),
                )))),
                needs_recheck: false,
                fragment_bitmap: None,
            })),
        );
        let range_gte = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "t".to_string(),
            index_name: "idx_t".to_string(),
            index_type: "".to_string(),
            query: Arc::new(SargableQuery::Range(
                Bound::Included(ScalarValue::Int64(Some(5))),
                Bound::Unbounded,
            )),
            needs_recheck: false,
            fragment_bitmap: None,
        });
        let range_lte = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "t".to_string(),
            index_name: "idx_t".to_string(),
            index_type: "".to_string(),
            query: Arc::new(SargableQuery::Range(
                Bound::Unbounded,
                Bound::Included(ScalarValue::Int64(Some(50))),
            )),
            needs_recheck: false,
            fragment_bitmap: None,
        });

        let expr = ScalarIndexExpr::And(
            Box::new(ScalarIndexExpr::And(Box::new(or_node), Box::new(range_gte))),
            Box::new(range_lte),
        );
        let optimized = expr.optimize();

        let mut leaves = Vec::new();
        optimized.collect_and_leaves(&mut leaves, true);
        // Should have 2 leaves: OR node (preserved) + merged range
        assert_eq!(leaves.len(), 2);

        // One leaf should be the merged range
        let merged = leaves
            .iter()
            .find(|l| matches!(l, ScalarIndexExpr::Query(s) if s.index_name == "idx_t"))
            .expect("Should have merged range");

        if let ScalarIndexExpr::Query(s) = merged {
            let range = s.query.as_any().downcast_ref::<SargableQuery>().unwrap();
            assert_eq!(
                *range,
                SargableQuery::Range(
                    Bound::Included(ScalarValue::Int64(Some(5))),
                    Bound::Included(ScalarValue::Int64(Some(50))),
                )
            );
        }

        // Other leaf should be the OR node
        assert!(
            leaves
                .iter()
                .any(|l| matches!(l, ScalarIndexExpr::Or(_, _)))
        );
    }

    #[test]
    fn test_optimize_respects_fragment_coverage_when_merging_ranges() {
        let fragments = RoaringBitmap::from_iter([1, 3, 5]);
        let lower = test_scalar_range_with_metadata(
            Bound::Included(ScalarValue::Int64(Some(1))),
            Bound::Unbounded,
            true,
            Some(fragments.clone()),
        );
        let upper = test_scalar_range_with_metadata(
            Bound::Unbounded,
            Bound::Included(ScalarValue::Int64(Some(99))),
            false,
            Some(fragments.clone()),
        );

        let leaves = collect_test_and_leaves(test_and_terms(vec![lower.clone(), upper]).optimize());
        assert_eq!(leaves.len(), 1);
        assert!(matches!(
            &leaves[0],
            ScalarIndexExpr::Query(search)
                if search.needs_recheck
                    && search.fragment_bitmap.as_ref() == Some(&fragments)
                    && matches!(
                        search.sargable_query(),
                        Some(SargableQuery::Range(
                            Bound::Included(ScalarValue::Int64(Some(1))),
                            Bound::Included(ScalarValue::Int64(Some(99))),
                        ))
                    )
        ));

        let upper_without_coverage = test_scalar_range_with_metadata(
            Bound::Unbounded,
            Bound::Included(ScalarValue::Int64(Some(99))),
            false,
            None,
        );
        for (lhs, rhs) in [
            (lower.clone(), upper_without_coverage.clone()),
            (upper_without_coverage, lower),
        ] {
            let optimized = ScalarIndexExpr::And(Box::new(lhs), Box::new(rhs)).optimize();
            let leaves = collect_test_and_leaves(optimized);
            assert_eq!(leaves.len(), 2);
            assert!(leaves.iter().any(|leaf| {
                matches!(leaf, ScalarIndexExpr::Query(search)
                    if search.needs_recheck
                        && search.fragment_bitmap.as_ref() == Some(&fragments))
            }));
            assert!(leaves.iter().any(|leaf| {
                matches!(leaf, ScalarIndexExpr::Query(search)
                    if !search.needs_recheck && search.fragment_bitmap.is_none())
            }));
        }
    }

    #[test]
    fn test_optimize_merges_recheck_ranges_into_empty_range() {
        let lower = test_scalar_query_with_recheck(
            "x",
            "idx_x",
            SargableQuery::Range(
                Bound::Included(ScalarValue::Int64(Some(200))),
                Bound::Unbounded,
            ),
        );
        let upper = test_scalar_query_with_recheck(
            "x",
            "idx_x",
            SargableQuery::Range(
                Bound::Unbounded,
                Bound::Included(ScalarValue::Int64(Some(100))),
            ),
        );

        let leaves = collect_test_and_leaves(test_and_terms(vec![lower, upper]).optimize());

        assert_eq!(leaves.len(), 1);
        assert!(matches!(
            &leaves[0],
            ScalarIndexExpr::Query(search)
                if search.needs_recheck
                    && matches!(
                        search.sargable_query(),
                        Some(SargableQuery::Range(
                            Bound::Included(ScalarValue::Int64(Some(200))),
                            Bound::Included(ScalarValue::Int64(Some(100))),
                        ))
                    )
        ));
    }

    fn test_scalar_query(column: &str, index_name: &str, query: SargableQuery) -> ScalarIndexExpr {
        ScalarIndexExpr::Query(ScalarIndexSearch {
            column: column.to_string(),
            index_name: index_name.to_string(),
            index_type: "BTree".to_string(),
            query: Arc::new(query),
            needs_recheck: false,
            fragment_bitmap: None,
        })
    }

    fn test_scalar_query_with_recheck(
        column: &str,
        index_name: &str,
        query: SargableQuery,
    ) -> ScalarIndexExpr {
        ScalarIndexExpr::Query(ScalarIndexSearch {
            column: column.to_string(),
            index_name: index_name.to_string(),
            index_type: "ZoneMap".to_string(),
            query: Arc::new(query),
            needs_recheck: true,
            fragment_bitmap: None,
        })
    }

    fn test_scalar_range(
        column: &str,
        index_name: &str,
        lower: Bound<ScalarValue>,
        upper: Bound<ScalarValue>,
    ) -> ScalarIndexExpr {
        test_scalar_query(column, index_name, SargableQuery::Range(lower, upper))
    }

    fn test_scalar_range_with_metadata(
        lower: Bound<ScalarValue>,
        upper: Bound<ScalarValue>,
        needs_recheck: bool,
        fragment_bitmap: Option<RoaringBitmap>,
    ) -> ScalarIndexExpr {
        ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "x".to_string(),
            index_name: "idx_x".to_string(),
            index_type: "ZoneMap".to_string(),
            query: Arc::new(SargableQuery::Range(lower, upper)),
            needs_recheck,
            fragment_bitmap,
        })
    }

    fn test_and_terms(mut terms: Vec<ScalarIndexExpr>) -> ScalarIndexExpr {
        assert!(!terms.is_empty());
        while terms.len() > 1 {
            let mut next = Vec::with_capacity(terms.len().div_ceil(2));
            let mut iter = terms.into_iter();
            while let Some(lhs) = iter.next() {
                if let Some(rhs) = iter.next() {
                    next.push(ScalarIndexExpr::And(Box::new(lhs), Box::new(rhs)));
                } else {
                    next.push(lhs);
                }
            }
            terms = next;
        }
        terms.pop().unwrap()
    }

    fn collect_test_and_leaves(expr: ScalarIndexExpr) -> Vec<ScalarIndexExpr> {
        let mut leaves = Vec::new();
        expr.collect_and_leaves(&mut leaves, true);
        leaves
    }

    fn test_and_depth(expr: &ScalarIndexExpr) -> usize {
        match expr {
            ScalarIndexExpr::And(lhs, rhs) => 1 + test_and_depth(lhs).max(test_and_depth(rhs)),
            ScalarIndexExpr::Or(lhs, rhs) => test_and_depth(lhs).max(test_and_depth(rhs)),
            ScalarIndexExpr::Not(inner) => test_and_depth(inner),
            ScalarIndexExpr::Query(_) => 0,
        }
    }

    fn balanced_depth_bound(mut term_count: usize) -> usize {
        let mut depth = 0;
        while term_count > 1 {
            term_count = term_count.div_ceil(2);
            depth += 1;
        }
        depth
    }

    fn int64_index_info(index_type: &str, needs_recheck: bool) -> MockIndexInfoProvider {
        let parser = |column: &str| {
            ColInfo::new(
                DataType::Int64,
                Box::new(SargableQueryParser::new(
                    format!("{}_idx", column),
                    index_type.to_string(),
                    needs_recheck,
                )),
            )
        };
        MockIndexInfoProvider::new(vec![("x", parser("x")), ("y", parser("y"))])
    }

    fn parse_int64_filter(
        expr: &str,
        index_info: &dyn IndexInformationProvider,
    ) -> IndexedExpression {
        let schema = Schema::new(vec![
            Field::new("x", DataType::Int64, true),
            Field::new("y", DataType::Int64, true),
        ]);
        let df_schema: DFSchema = schema.try_into().unwrap();
        let ctx = get_session_context(&LanceExecutionOptions::default());
        let state = ctx.state();
        let expr = state.create_logical_expr(expr, &df_schema).unwrap();
        apply_scalar_indices(expr, index_info).unwrap()
    }

    fn optimize_parsed_scalar_filter(
        expr: &str,
        index_info: &dyn IndexInformationProvider,
    ) -> Vec<ScalarIndexExpr> {
        let indexed = parse_int64_filter(expr, index_info);
        collect_test_and_leaves(indexed.scalar_query.unwrap().optimize())
    }

    #[test]
    fn test_optimize_does_not_remove_is_not_null_for_recheck_range() {
        let is_not_null = ScalarIndexExpr::Not(Box::new(test_scalar_query(
            "x",
            "idx_x",
            SargableQuery::IsNull(),
        )));
        let mut range = test_scalar_range(
            "x",
            "idx_x",
            Bound::Included(ScalarValue::Int64(Some(10))),
            Bound::Unbounded,
        );
        let ScalarIndexExpr::Query(search) = &mut range else {
            panic!("expected a range query");
        };
        search.needs_recheck = true;

        let leaves = collect_test_and_leaves(test_and_terms(vec![is_not_null, range]).optimize());

        assert_eq!(leaves.len(), 2);
        assert!(leaves.iter().any(|leaf| {
            matches!(
                leaf,
                ScalarIndexExpr::Not(inner)
                    if matches!(inner.as_ref(), ScalarIndexExpr::Query(search)
                        if matches!(search.sargable_query(), Some(SargableQuery::IsNull()))
                            && !search.needs_recheck)
            )
        }));
    }

    #[test]
    fn test_optimize_does_not_remove_is_not_null_across_or() {
        let is_not_null = ScalarIndexExpr::Not(Box::new(test_scalar_query(
            "x",
            "idx_x",
            SargableQuery::IsNull(),
        )));
        let range = test_scalar_range(
            "x",
            "idx_x",
            Bound::Included(ScalarValue::Int64(Some(10))),
            Bound::Unbounded,
        );
        let other = test_scalar_query(
            "y",
            "idx_y",
            SargableQuery::Equals(ScalarValue::Int64(Some(1))),
        );
        let disjunction = ScalarIndexExpr::Or(Box::new(range), Box::new(other));

        let leaves = collect_test_and_leaves(
            ScalarIndexExpr::And(Box::new(is_not_null), Box::new(disjunction)).optimize(),
        );

        assert_eq!(leaves.len(), 2);
        assert!(
            leaves
                .iter()
                .any(|leaf| matches!(leaf, ScalarIndexExpr::Not(_)))
        );
        assert!(
            leaves
                .iter()
                .any(|leaf| matches!(leaf, ScalarIndexExpr::Or(_, _)))
        );
    }

    #[test]
    fn test_optimize_does_not_remove_is_not_null_for_different_index() {
        let is_not_null = ScalarIndexExpr::Not(Box::new(test_scalar_query(
            "x",
            "idx_x",
            SargableQuery::IsNull(),
        )));
        let range = test_scalar_range(
            "x",
            "idx_x_other",
            Bound::Included(ScalarValue::Int64(Some(10))),
            Bound::Unbounded,
        );

        let leaves = collect_test_and_leaves(
            ScalarIndexExpr::And(Box::new(is_not_null), Box::new(range)).optimize(),
        );

        assert_eq!(leaves.len(), 2);
        assert!(
            leaves
                .iter()
                .any(|leaf| matches!(leaf, ScalarIndexExpr::Not(_)))
        );
    }

    #[test]
    fn test_optimize_does_not_merge_different_index_types() {
        let range = |index_type: &str, lower, upper| {
            ScalarIndexExpr::Query(ScalarIndexSearch {
                column: "x".to_string(),
                index_name: "idx_x".to_string(),
                index_type: index_type.to_string(),
                query: Arc::new(SargableQuery::Range(lower, upper)),
                needs_recheck: false,
                fragment_bitmap: None,
            })
        };
        let btree = range(
            "BTree",
            Bound::Included(ScalarValue::Int64(Some(10))),
            Bound::Unbounded,
        );
        let zone_map = range(
            "ZoneMap",
            Bound::Unbounded,
            Bound::Included(ScalarValue::Int64(Some(20))),
        );

        let leaves = collect_test_and_leaves(test_and_terms(vec![btree, zone_map]).optimize());

        assert_eq!(leaves.len(), 2);
    }

    #[test]
    fn test_optimize_parser_exact_removes_is_not_null_and_merges_ranges() {
        let index_info = int64_index_info("BTree", false);

        let leaves = optimize_parsed_scalar_filter(
            "x IS NOT NULL AND y = 1 AND x >= 10 AND x <= 20",
            &index_info,
        );

        assert_eq!(leaves.len(), 2);
        assert!(leaves.iter().any(|leaf| {
            matches!(
                leaf,
                ScalarIndexExpr::Query(search)
                    if search.column == "x"
                        && matches!(
                            search.sargable_query(),
                            Some(SargableQuery::Range(
                                Bound::Included(ScalarValue::Int64(Some(10))),
                                Bound::Included(ScalarValue::Int64(Some(20))),
                            ))
                        )
            )
        }));
        assert!(leaves.iter().any(|leaf| {
            matches!(
                leaf,
                ScalarIndexExpr::Query(search)
                    if search.column == "y"
                        && matches!(
                            search.sargable_query(),
                            Some(SargableQuery::Equals(ScalarValue::Int64(Some(1))))
                        )
            )
        }));
        assert!(
            !leaves
                .iter()
                .any(|leaf| matches!(leaf, ScalarIndexExpr::Not(_)))
        );
    }

    #[test]
    fn test_optimize_parser_merges_ranges_for_multiple_columns() {
        let index_info = int64_index_info("BTree", false);

        let leaves =
            optimize_parsed_scalar_filter("x > 10 AND x < 20 AND y > 30 AND y < 40", &index_info);

        assert_eq!(leaves.len(), 2);
        assert!(leaves.iter().any(|leaf| {
            matches!(
                leaf,
                ScalarIndexExpr::Query(search)
                    if search.column == "x"
                        && matches!(
                            search.sargable_query(),
                            Some(SargableQuery::Range(
                                Bound::Excluded(ScalarValue::Int64(Some(10))),
                                Bound::Excluded(ScalarValue::Int64(Some(20))),
                            ))
                        )
            )
        }));
        assert!(leaves.iter().any(|leaf| {
            matches!(
                leaf,
                ScalarIndexExpr::Query(search)
                    if search.column == "y"
                        && matches!(
                            search.sargable_query(),
                            Some(SargableQuery::Range(
                                Bound::Excluded(ScalarValue::Int64(Some(30))),
                                Bound::Excluded(ScalarValue::Int64(Some(40))),
                            ))
                        )
            )
        }));
    }

    #[test]
    fn test_optimize_parser_preserves_standalone_null_checks() {
        let index_info = int64_index_info("BTree", false);

        let is_not_null = optimize_parsed_scalar_filter("x IS NOT NULL", &index_info);
        assert_eq!(is_not_null.len(), 1);
        assert!(matches!(&is_not_null[0], ScalarIndexExpr::Not(_)));

        let is_null = optimize_parsed_scalar_filter("x IS NULL", &index_info);
        assert_eq!(is_null.len(), 1);
        assert!(matches!(
            &is_null[0],
            ScalarIndexExpr::Query(search)
                if matches!(search.sargable_query(), Some(SargableQuery::IsNull()))
        ));
    }

    #[test]
    fn test_optimize_parser_does_not_remove_is_not_null_for_different_column() {
        let index_info = int64_index_info("BTree", false);

        let leaves = optimize_parsed_scalar_filter("x IS NOT NULL AND y >= 10", &index_info);

        assert_eq!(leaves.len(), 2);
        assert!(leaves.iter().any(|leaf| {
            matches!(
                leaf,
                ScalarIndexExpr::Not(inner)
                    if matches!(inner.as_ref(), ScalarIndexExpr::Query(search)
                        if search.column == "x"
                            && matches!(search.sargable_query(), Some(SargableQuery::IsNull())))
            )
        }));
    }

    #[rstest]
    #[case::not_distinct(
        "x IS NOT DISTINCT FROM 3",
        "AND([x = 3]@x_idx(BTree),NOT([x IS NULL]@x_idx(BTree)))"
    )]
    #[case::distinct(
        "x IS DISTINCT FROM 3",
        "NOT(AND([x = 3]@x_idx(BTree),NOT([x IS NULL]@x_idx(BTree))))"
    )]
    #[case::not_distinct_null("x IS NOT DISTINCT FROM NULL", "[x IS NULL]@x_idx(BTree)")]
    #[case::distinct_null("x IS DISTINCT FROM NULL", "NOT([x IS NULL]@x_idx(BTree))")]
    #[case::in_list_is_true(
        "(x IN (1, 2)) IS TRUE",
        "AND([x IN [1,2]]@x_idx(BTree),NOT([x IS NULL]@x_idx(BTree)))"
    )]
    #[case::is_not_true(
        "(x = 1) IS NOT TRUE",
        "NOT(AND([x = 1]@x_idx(BTree),NOT([x IS NULL]@x_idx(BTree))))"
    )]
    #[case::or_chain(
        "(x = 1 OR NOT x BETWEEN 3 AND 5) IS NOT TRUE",
        "NOT(AND(OR([x = 1]@x_idx(BTree),NOT([x >= 3 && x <= 5]@x_idx(BTree))),NOT([x IS NULL]@x_idx(BTree))))"
    )]
    #[case::is_false(
        "(x = 1) IS FALSE",
        "AND(NOT([x = 1]@x_idx(BTree)),NOT([x IS NULL]@x_idx(BTree)))"
    )]
    #[case::is_not_false(
        "(x < 1) IS NOT FALSE",
        "NOT(AND(NOT([x < 1]@x_idx(BTree)),NOT([x IS NULL]@x_idx(BTree))))"
    )]
    #[case::xor(
        "(x > 2) != (y < 6)",
        "OR(AND([x > 2]@x_idx(BTree),NOT([y < 6]@y_idx(BTree))),AND(NOT([x > 2]@x_idx(BTree)),[y < 6]@y_idx(BTree)))"
    )]
    #[case::equivalent(
        "(x > 2) = (y < 6)",
        "OR(AND([x > 2]@x_idx(BTree),[y < 6]@y_idx(BTree)),AND(NOT([x > 2]@x_idx(BTree)),NOT([y < 6]@y_idx(BTree))))"
    )]
    fn test_predicate_truth_and_equality_use_index(#[case] filter: &str, #[case] expected: &str) {
        let indexed = parse_int64_filter(filter, &int64_index_info("BTree", false));
        assert_eq!(indexed.refine_expr, None, "{filter}");
        assert_eq!(
            indexed.scalar_query.unwrap().to_string(),
            expected,
            "{filter}"
        );
    }

    #[rstest]
    // `x IN (1, NULL)` is NULL for every row but 1, not just the NULL ones.
    #[case::null_in_list("(x IN (1, NULL)) IS TRUE")]
    #[case::null_literal("(x = CAST(NULL AS BIGINT)) IS NOT TRUE")]
    #[case::computed("(x + 1 = 2) IS TRUE")]
    #[case::two_columns("(x = 1 OR y = 2) IS NOT TRUE")]
    #[case::computed_side("(x > 2) != (x + y > 3)")]
    #[case::recheck_xor("(x > 2) != (y < 6)")]
    #[case::recheck_distinct("x IS DISTINCT FROM 3")]
    fn test_predicate_truth_and_equality_decline(#[case] filter: &str) {
        // The last two only decline because the index needs a recheck, which
        // cannot be negated.
        let needs_recheck = filter.contains("!=") || filter.contains("DISTINCT");
        let indexed = parse_int64_filter(filter, &int64_index_info("BTree", needs_recheck));
        assert_eq!(indexed.scalar_query, None, "{filter}");
    }

    /// Each side of a predicate equality appears twice in its plan, so a chain
    /// of them grows exponentially until the budget declines it.
    #[rstest]
    #[case::one(2, Some(4))]
    #[case::three(4, Some(22))]
    #[case::four(5, Some(46))]
    #[case::five(6, None)]
    #[case::seventeen(18, None)]
    fn test_nested_predicate_equality_is_bounded(
        #[case] comparisons: usize,
        #[case] expected_searches: Option<usize>,
    ) {
        let filter = (1..comparisons).fold("x > 0".to_string(), |lhs, rhs| {
            format!("({lhs}) = (x > {rhs})")
        });
        let indexed = parse_int64_filter(&filter, &int64_index_info("BTree", false));
        let searches = indexed
            .scalar_query
            .as_ref()
            .map(ScalarIndexExpr::search_count);
        assert_eq!(searches, expected_searches, "{filter}");
    }

    /// An index whose NULL search needs a recheck still narrows `IS TRUE` down,
    /// and rechecks the predicate on what it finds.
    #[rstest]
    #[case::is_true("(x = 3) IS TRUE", "[x = 3]@x_idx(ZoneMap)")]
    #[case::not_distinct("x IS NOT DISTINCT FROM 3", "[x = 3]@x_idx(ZoneMap)")]
    fn test_is_truth_value_rechecks_without_exact_null_search(
        #[case] filter: &str,
        #[case] expected: &str,
    ) {
        let indexed = parse_int64_filter(filter, &int64_index_info("ZoneMap", true));
        assert_eq!(
            indexed.scalar_query.unwrap().to_string(),
            expected,
            "{filter}"
        );
        let refine = indexed.refine_expr.unwrap();
        assert!(matches!(refine, Expr::IsTrue(_)), "{filter}: {refine}");
    }

    #[rstest]
    #[case::empty(&[])]
    #[case::mixed_types(&[ScalarValue::from(1_i32), ScalarValue::from("one")])]
    #[case::different_scales(&[ScalarValue::Decimal128(Some(10), 10, 1), ScalarValue::Decimal128(Some(10), 10, 2)])]
    fn in_list_parsers_decline_unrepresentable_values(#[case] values: &[ScalarValue]) {
        let btree = SargableQueryParser::new("idx".into(), "BTree".into(), false);
        let bloom = BloomFilterQueryParser::new("idx".into(), "BloomFilter".into(), true);
        assert!(btree.visit_in_list("x", values).is_none());
        assert!(bloom.visit_in_list("x", values).is_none());
    }

    #[test]
    fn test_optimize_parser_handles_in_list_null_semantics() {
        let index_info = int64_index_info("BTree", false);

        let leaves = optimize_parsed_scalar_filter("x IS NOT NULL AND x IN (1, 2)", &index_info);
        assert_eq!(leaves.len(), 1);
        assert!(matches!(
            &leaves[0],
            ScalarIndexExpr::Query(search)
                if matches!(search.sargable_query(), Some(SargableQuery::IsIn(values)) if values.len() == 2)
        ));

        let indexed = parse_int64_filter("x IS NOT NULL AND x IN (1, NULL)", &index_info);
        assert!(indexed.refine_expr.is_some());
        let leaves = collect_test_and_leaves(indexed.scalar_query.unwrap().optimize());
        assert_eq!(leaves.len(), 1);
        assert!(matches!(&leaves[0], ScalarIndexExpr::Not(_)));
    }

    #[test]
    fn test_optimize_parser_removes_is_not_null_from_not_equal() {
        let index_info = int64_index_info("BTree", false);

        let leaves = optimize_parsed_scalar_filter("x IS NOT NULL AND x != 5", &index_info);

        assert_eq!(leaves.len(), 1);
        assert!(matches!(
            &leaves[0],
            ScalarIndexExpr::Not(inner)
                if matches!(inner.as_ref(), ScalarIndexExpr::Query(search)
                    if matches!(search.sargable_query(), Some(SargableQuery::Equals(value))
                        if *value == ScalarValue::Int64(Some(5))))
        ));
    }

    #[test]
    fn test_optimize_parser_removes_is_not_null_from_not_in_list() {
        let index_info = int64_index_info("BTree", false);

        // The signed-zero rewrite turns `x != 0.0` into this shape, and it is just
        // as null-intolerant as `x != 5`.
        let leaves =
            optimize_parsed_scalar_filter("x IS NOT NULL AND x NOT IN (1, 2)", &index_info);

        assert_eq!(leaves.len(), 1);
        assert!(matches!(
            &leaves[0],
            ScalarIndexExpr::Not(inner)
                if matches!(inner.as_ref(), ScalarIndexExpr::Query(search)
                    if matches!(search.sargable_query(), Some(SargableQuery::IsIn(values))
                        if values.len() == 2))
        ));
    }

    #[test]
    fn test_optimize_parser_merges_recheck_ranges() {
        let index_info = int64_index_info("ZoneMap", true);

        let leaves = optimize_parsed_scalar_filter("x >= 10 AND y = 1 AND x <= 20", &index_info);

        assert_eq!(leaves.len(), 2);
        assert!(leaves.iter().any(|leaf| {
            matches!(
                leaf,
                ScalarIndexExpr::Query(search)
                    if search.column == "x"
                        && search.needs_recheck
                        && matches!(
                            search.sargable_query(),
                            Some(SargableQuery::Range(
                                Bound::Included(ScalarValue::Int64(Some(10))),
                                Bound::Included(ScalarValue::Int64(Some(20))),
                            ))
                        )
            )
        }));
    }

    #[test]
    fn test_optimize_parser_keeps_recheck_is_not_null_as_refine() {
        let index_info = int64_index_info("ZoneMap", true);

        let indexed = parse_int64_filter("x IS NOT NULL AND x >= 10", &index_info);

        assert!(indexed.scalar_query.is_some());
        assert!(matches!(
            indexed.refine_expr.as_ref(),
            Some(Expr::IsNotNull(expr))
                if matches!(expr.as_ref(), Expr::Column(column) if column.name == "x")
        ));
        let leaves = collect_test_and_leaves(indexed.scalar_query.unwrap().optimize());
        assert_eq!(leaves.len(), 1);
        assert!(matches!(
            &leaves[0],
            ScalarIndexExpr::Query(search)
                if search.needs_recheck
                    && matches!(search.sargable_query(), Some(SargableQuery::Range(_, _)))
        ));
    }

    #[test]
    fn test_optimize_preserves_balanced_depth_for_unmerged_terms() {
        let term_count = 2048;
        let terms = (0..term_count)
            .map(|value| {
                test_scalar_query(
                    "x",
                    "idx_x",
                    SargableQuery::Equals(ScalarValue::Int64(Some(value))),
                )
            })
            .collect::<Vec<_>>();

        let optimized = test_and_terms(terms).optimize();

        assert_eq!(
            collect_test_and_leaves(optimized.clone()).len(),
            term_count as usize
        );
        assert!(
            test_and_depth(&optimized) <= balanced_depth_bound(term_count as usize),
            "optimized AND depth should stay balanced, got {} for {} terms",
            test_and_depth(&optimized),
            term_count
        );
    }

    #[test]
    fn test_optimize_merges_ranges_inside_not() {
        let lower = test_scalar_range(
            "x",
            "idx_x",
            Bound::Included(ScalarValue::Int64(Some(10))),
            Bound::Unbounded,
        );
        let upper = test_scalar_range(
            "x",
            "idx_x",
            Bound::Unbounded,
            Bound::Included(ScalarValue::Int64(Some(20))),
        );
        let sibling = test_scalar_query(
            "y",
            "idx_y",
            SargableQuery::Equals(ScalarValue::Int64(Some(1))),
        );

        let nested_not = ScalarIndexExpr::Not(Box::new(test_and_terms(vec![lower, upper])));
        let optimized = ScalarIndexExpr::And(Box::new(nested_not), Box::new(sibling)).optimize();

        let ScalarIndexExpr::And(nested_not, _) = optimized else {
            panic!("expected outer AND expression");
        };
        let ScalarIndexExpr::Not(inner) = *nested_not else {
            panic!("expected NOT expression");
        };
        let leaves = collect_test_and_leaves(*inner);

        assert_eq!(leaves.len(), 1);
        assert!(matches!(
            &leaves[0],
            ScalarIndexExpr::Query(search)
                if matches!(
                    search.sargable_query(),
                    Some(SargableQuery::Range(
                        Bound::Included(ScalarValue::Int64(Some(10))),
                        Bound::Included(ScalarValue::Int64(Some(20))),
                    ))
                )
        ));
    }

    #[test]
    fn test_optimize_does_not_remove_is_not_null_inside_not() {
        let is_not_null = ScalarIndexExpr::Not(Box::new(test_scalar_query(
            "x",
            "idx_x",
            SargableQuery::IsNull(),
        )));
        let range = test_scalar_range(
            "x",
            "idx_x",
            Bound::Included(ScalarValue::Int64(Some(10))),
            Bound::Unbounded,
        );
        let guarded_range = test_and_terms(vec![is_not_null, range]);
        let alternative = test_scalar_query(
            "y",
            "idx_y",
            SargableQuery::Equals(ScalarValue::Int64(Some(1))),
        );
        let or = ScalarIndexExpr::Or(Box::new(guarded_range), Box::new(alternative));
        let sibling = test_scalar_query(
            "z",
            "idx_z",
            SargableQuery::Equals(ScalarValue::Int64(Some(2))),
        );
        let outer_sibling = test_scalar_query(
            "w",
            "idx_w",
            SargableQuery::Equals(ScalarValue::Int64(Some(3))),
        );

        let nested_not = ScalarIndexExpr::Not(Box::new(test_and_terms(vec![or, sibling])));
        let optimized =
            ScalarIndexExpr::And(Box::new(nested_not), Box::new(outer_sibling)).optimize();

        let ScalarIndexExpr::And(nested_not, _) = optimized else {
            panic!("expected outer AND expression");
        };
        let ScalarIndexExpr::Not(inner) = *nested_not else {
            panic!("expected NOT expression");
        };
        let ScalarIndexExpr::And(or, _) = *inner else {
            panic!("expected AND expression");
        };
        let ScalarIndexExpr::Or(lhs, _) = *or else {
            panic!("expected OR expression");
        };
        let leaves = collect_test_and_leaves(*lhs);

        assert_eq!(leaves.len(), 2);
        assert!(leaves.iter().any(|leaf| {
            matches!(
                leaf,
                ScalarIndexExpr::Not(inner)
                    if matches!(inner.as_ref(), ScalarIndexExpr::Query(search)
                        if matches!(search.sargable_query(), Some(SargableQuery::IsNull())))
            )
        }));
    }

    #[test]
    fn test_optimize_single_query_passthrough() {
        use super::{ScalarIndexExpr, ScalarIndexSearch};
        use crate::scalar::SargableQuery;
        use datafusion_common::ScalarValue;
        use std::ops::Bound;
        use std::sync::Arc;

        // A single query (not in AND) should pass through unchanged
        let single = ScalarIndexExpr::Query(ScalarIndexSearch {
            column: "x".to_string(),
            index_name: "idx_x".to_string(),
            index_type: "".to_string(),
            query: Arc::new(SargableQuery::Range(
                Bound::Included(ScalarValue::Int64(Some(1))),
                Bound::Unbounded,
            )),
            needs_recheck: false,
            fragment_bitmap: None,
        });

        let optimized = single.clone().optimize();
        assert_eq!(optimized, single);
    }

    #[test]
    fn test_optimize_complex_nested_cases() {
        use super::{ScalarIndexExpr, ScalarIndexSearch};
        use crate::scalar::SargableQuery;
        use datafusion_common::ScalarValue;
        use std::ops::Bound;
        use std::sync::Arc;

        let make_range =
            |col: &str, idx: &str, low: Bound<ScalarValue>, high: Bound<ScalarValue>| {
                ScalarIndexExpr::Query(ScalarIndexSearch {
                    column: col.to_string(),
                    index_name: idx.to_string(),
                    index_type: "".to_string(),
                    query: Arc::new(SargableQuery::Range(low, high)),
                    needs_recheck: false,
                    fragment_bitmap: None,
                })
            };
        let make_eq = |col: &str, idx: &str, val: ScalarValue| {
            ScalarIndexExpr::Query(ScalarIndexSearch {
                column: col.to_string(),
                index_name: idx.to_string(),
                index_type: "".to_string(),
                query: Arc::new(SargableQuery::Equals(val)),
                needs_recheck: false,
                fragment_bitmap: None,
            })
        };

        // Case 1: Multiple ranges on same index should all merge
        // x >= 10 AND x <= 200 AND x >= 50 AND x <= 100 → Range(50, 100)
        {
            let expr = ScalarIndexExpr::And(
                Box::new(ScalarIndexExpr::And(
                    Box::new(make_range(
                        "x",
                        "idx_x",
                        Bound::Included(ScalarValue::Int64(Some(10))),
                        Bound::Unbounded,
                    )),
                    Box::new(make_range(
                        "x",
                        "idx_x",
                        Bound::Unbounded,
                        Bound::Included(ScalarValue::Int64(Some(200))),
                    )),
                )),
                Box::new(ScalarIndexExpr::And(
                    Box::new(make_range(
                        "x",
                        "idx_x",
                        Bound::Included(ScalarValue::Int64(Some(50))),
                        Bound::Unbounded,
                    )),
                    Box::new(make_range(
                        "x",
                        "idx_x",
                        Bound::Unbounded,
                        Bound::Included(ScalarValue::Int64(Some(100))),
                    )),
                )),
            );

            let optimized = expr.optimize();
            let mut leaves = Vec::new();
            optimized.collect_and_leaves(&mut leaves, true);
            assert_eq!(leaves.len(), 1, "All 4 ranges should merge into 1");

            if let ScalarIndexExpr::Query(s) = &leaves[0] {
                let range = s.query.as_any().downcast_ref::<SargableQuery>().unwrap();
                assert_eq!(
                    *range,
                    SargableQuery::Range(
                        Bound::Included(ScalarValue::Int64(Some(50))),
                        Bound::Included(ScalarValue::Int64(Some(100))),
                    )
                );
            } else {
                panic!("Expected merged Query");
            }
        }

        // Case 2: NOT(range) should NOT be merged with sibling range
        // AND(NOT(x >= 10), x <= 20) → stays as 2 leaves
        {
            let not_node = ScalarIndexExpr::Not(Box::new(make_range(
                "x",
                "idx_x",
                Bound::Included(ScalarValue::Int64(Some(10))),
                Bound::Unbounded,
            )));
            let range_lte = make_range(
                "x",
                "idx_x",
                Bound::Unbounded,
                Bound::Included(ScalarValue::Int64(Some(20))),
            );

            let expr = ScalarIndexExpr::And(Box::new(not_node), Box::new(range_lte));
            let optimized = expr.optimize();

            let mut leaves = Vec::new();
            optimized.collect_and_leaves(&mut leaves, true);
            assert_eq!(
                leaves.len(),
                2,
                "NOT(range) should not merge with sibling range"
            );
            assert!(leaves.iter().any(|l| matches!(l, ScalarIndexExpr::Not(_))));
        }

        // Case 3: Ranges inside OR branches get optimized independently
        // OR(AND(x >= 10, x <= 20), AND(x >= 30, x <= 40))
        {
            let branch1 = ScalarIndexExpr::And(
                Box::new(make_range(
                    "x",
                    "idx_x",
                    Bound::Included(ScalarValue::Int64(Some(10))),
                    Bound::Unbounded,
                )),
                Box::new(make_range(
                    "x",
                    "idx_x",
                    Bound::Unbounded,
                    Bound::Included(ScalarValue::Int64(Some(20))),
                )),
            );
            let branch2 = ScalarIndexExpr::And(
                Box::new(make_range(
                    "x",
                    "idx_x",
                    Bound::Included(ScalarValue::Int64(Some(30))),
                    Bound::Unbounded,
                )),
                Box::new(make_range(
                    "x",
                    "idx_x",
                    Bound::Unbounded,
                    Bound::Included(ScalarValue::Int64(Some(40))),
                )),
            );

            let expr = ScalarIndexExpr::Or(Box::new(branch1), Box::new(branch2));
            let optimized = expr.optimize();

            // Top level should still be OR
            if let ScalarIndexExpr::Or(lhs, rhs) = &optimized {
                // Each branch should be a single merged range
                let mut left_leaves = Vec::new();
                lhs.clone().collect_and_leaves(&mut left_leaves, true);
                assert_eq!(
                    left_leaves.len(),
                    1,
                    "Left OR branch should have merged range"
                );
                if let ScalarIndexExpr::Query(s) = &left_leaves[0] {
                    let range = s.query.as_any().downcast_ref::<SargableQuery>().unwrap();
                    assert_eq!(
                        *range,
                        SargableQuery::Range(
                            Bound::Included(ScalarValue::Int64(Some(10))),
                            Bound::Included(ScalarValue::Int64(Some(20))),
                        )
                    );
                }

                let mut right_leaves = Vec::new();
                rhs.clone().collect_and_leaves(&mut right_leaves, true);
                assert_eq!(
                    right_leaves.len(),
                    1,
                    "Right OR branch should have merged range"
                );
                if let ScalarIndexExpr::Query(s) = &right_leaves[0] {
                    let range = s.query.as_any().downcast_ref::<SargableQuery>().unwrap();
                    assert_eq!(
                        *range,
                        SargableQuery::Range(
                            Bound::Included(ScalarValue::Int64(Some(30))),
                            Bound::Included(ScalarValue::Int64(Some(40))),
                        )
                    );
                }
            } else {
                panic!("Expected OR at top level");
            }
        }

        // Case 4: Multiple indexes, each with its own range pair
        // AND(a >= 1, a <= 10, b >= 100, b <= 200)
        // → merged into: AND(a in [1,10], b in [100,200])
        {
            let expr = ScalarIndexExpr::And(
                Box::new(ScalarIndexExpr::And(
                    Box::new(make_range(
                        "a",
                        "idx_a",
                        Bound::Included(ScalarValue::Int64(Some(1))),
                        Bound::Unbounded,
                    )),
                    Box::new(make_range(
                        "a",
                        "idx_a",
                        Bound::Unbounded,
                        Bound::Included(ScalarValue::Int64(Some(10))),
                    )),
                )),
                Box::new(ScalarIndexExpr::And(
                    Box::new(make_range(
                        "b",
                        "idx_b",
                        Bound::Included(ScalarValue::Int64(Some(100))),
                        Bound::Unbounded,
                    )),
                    Box::new(make_range(
                        "b",
                        "idx_b",
                        Bound::Unbounded,
                        Bound::Included(ScalarValue::Int64(Some(200))),
                    )),
                )),
            );

            let optimized = expr.optimize();
            let mut leaves = Vec::new();
            optimized.collect_and_leaves(&mut leaves, true);
            assert_eq!(
                leaves.len(),
                2,
                "Two indexes should each merge independently"
            );

            let a_leaf = leaves
                .iter()
                .find(|l| matches!(l, ScalarIndexExpr::Query(s) if s.index_name == "idx_a"))
                .expect("Should have idx_a");
            if let ScalarIndexExpr::Query(s) = a_leaf {
                let range = s.query.as_any().downcast_ref::<SargableQuery>().unwrap();
                assert_eq!(
                    *range,
                    SargableQuery::Range(
                        Bound::Included(ScalarValue::Int64(Some(1))),
                        Bound::Included(ScalarValue::Int64(Some(10))),
                    )
                );
            }

            let b_leaf = leaves
                .iter()
                .find(|l| matches!(l, ScalarIndexExpr::Query(s) if s.index_name == "idx_b"))
                .expect("Should have idx_b");
            if let ScalarIndexExpr::Query(s) = b_leaf {
                let range = s.query.as_any().downcast_ref::<SargableQuery>().unwrap();
                assert_eq!(
                    *range,
                    SargableQuery::Range(
                        Bound::Included(ScalarValue::Int64(Some(100))),
                        Bound::Included(ScalarValue::Int64(Some(200))),
                    )
                );
            }
        }

        // Case 5: Mix of Equals and Range on different indexes
        // AND(fqdn = 'x', time >= 100, time <= 200, channel = 'y')
        // → AND(fqdn = 'x', time in [100,200], channel = 'y')
        {
            let expr = ScalarIndexExpr::And(
                Box::new(ScalarIndexExpr::And(
                    Box::new(make_eq(
                        "fqdn",
                        "fqdn_idx",
                        ScalarValue::Utf8(Some("x".to_string())),
                    )),
                    Box::new(make_range(
                        "time",
                        "time_idx",
                        Bound::Included(ScalarValue::Int64(Some(100))),
                        Bound::Unbounded,
                    )),
                )),
                Box::new(ScalarIndexExpr::And(
                    Box::new(make_range(
                        "time",
                        "time_idx",
                        Bound::Unbounded,
                        Bound::Included(ScalarValue::Int64(Some(200))),
                    )),
                    Box::new(make_eq(
                        "channel",
                        "ch_idx",
                        ScalarValue::Utf8(Some("y".to_string())),
                    )),
                )),
            );

            let optimized = expr.optimize();
            let mut leaves = Vec::new();
            optimized.collect_and_leaves(&mut leaves, true);
            assert_eq!(leaves.len(), 3, "fqdn + merged_time + channel = 3 leaves");

            let time_leaf = leaves
                .iter()
                .find(|l| matches!(l, ScalarIndexExpr::Query(s) if s.index_name == "time_idx"))
                .expect("Should have time query");
            if let ScalarIndexExpr::Query(s) = time_leaf {
                let range = s.query.as_any().downcast_ref::<SargableQuery>().unwrap();
                assert_eq!(
                    *range,
                    SargableQuery::Range(
                        Bound::Included(ScalarValue::Int64(Some(100))),
                        Bound::Included(ScalarValue::Int64(Some(200))),
                    )
                );
            }
        }

        // Case 6: Overlapping closed ranges → takes intersection
        // Range(10, 50) AND Range(30, 80) → Range(30, 50)
        {
            let expr = ScalarIndexExpr::And(
                Box::new(make_range(
                    "x",
                    "idx_x",
                    Bound::Included(ScalarValue::Int64(Some(10))),
                    Bound::Included(ScalarValue::Int64(Some(50))),
                )),
                Box::new(make_range(
                    "x",
                    "idx_x",
                    Bound::Included(ScalarValue::Int64(Some(30))),
                    Bound::Included(ScalarValue::Int64(Some(80))),
                )),
            );

            let optimized = expr.optimize();
            let mut leaves = Vec::new();
            optimized.collect_and_leaves(&mut leaves, true);
            assert_eq!(leaves.len(), 1);
            if let ScalarIndexExpr::Query(s) = &leaves[0] {
                let range = s.query.as_any().downcast_ref::<SargableQuery>().unwrap();
                assert_eq!(
                    *range,
                    SargableQuery::Range(
                        Bound::Included(ScalarValue::Int64(Some(30))),
                        Bound::Included(ScalarValue::Int64(Some(50))),
                    )
                );
            }
        }

        // Case 7: Mixed Included/Excluded on same value
        // x >= 5 AND x > 5 → Excluded(5) (stricter)
        {
            let expr = ScalarIndexExpr::And(
                Box::new(make_range(
                    "x",
                    "idx_x",
                    Bound::Included(ScalarValue::Int64(Some(5))),
                    Bound::Unbounded,
                )),
                Box::new(make_range(
                    "x",
                    "idx_x",
                    Bound::Excluded(ScalarValue::Int64(Some(5))),
                    Bound::Unbounded,
                )),
            );

            let optimized = expr.optimize();
            let mut leaves = Vec::new();
            optimized.collect_and_leaves(&mut leaves, true);
            assert_eq!(leaves.len(), 1);
            if let ScalarIndexExpr::Query(s) = &leaves[0] {
                let range = s.query.as_any().downcast_ref::<SargableQuery>().unwrap();
                assert_eq!(
                    *range,
                    SargableQuery::Range(
                        Bound::Excluded(ScalarValue::Int64(Some(5))),
                        Bound::Unbounded,
                    )
                );
            }
        }

        // Case 8: Empty range (lower > upper) — still valid, just produces empty results
        // x >= 200 AND x <= 100 → Range(Included(200), Included(100))
        // BTree search will find 0 pages matching this, which is correct.
        {
            let expr = ScalarIndexExpr::And(
                Box::new(make_range(
                    "x",
                    "idx_x",
                    Bound::Included(ScalarValue::Int64(Some(200))),
                    Bound::Unbounded,
                )),
                Box::new(make_range(
                    "x",
                    "idx_x",
                    Bound::Unbounded,
                    Bound::Included(ScalarValue::Int64(Some(100))),
                )),
            );

            let optimized = expr.optimize();
            let mut leaves = Vec::new();
            optimized.collect_and_leaves(&mut leaves, true);
            assert_eq!(leaves.len(), 1);
            if let ScalarIndexExpr::Query(s) = &leaves[0] {
                let range = s.query.as_any().downcast_ref::<SargableQuery>().unwrap();
                // Merged: lower=Included(200), upper=Included(100) — empty range, but valid
                assert_eq!(
                    *range,
                    SargableQuery::Range(
                        Bound::Included(ScalarValue::Int64(Some(200))),
                        Bound::Included(ScalarValue::Int64(Some(100))),
                    )
                );
            }
        }
    }

    fn collect_test_or_branches(expr: &ScalarIndexExpr, out: &mut Vec<ScalarIndexExpr>) {
        let mut stack = vec![expr];
        while let Some(node) = stack.pop() {
            match node {
                ScalarIndexExpr::Or(lhs, rhs) => {
                    stack.push(rhs.as_ref());
                    stack.push(lhs.as_ref());
                }
                other => out.push(other.clone()),
            }
        }
    }

    fn test_or_depth(expr: &ScalarIndexExpr) -> usize {
        let mut max_depth = 0;
        let mut stack = vec![(expr, 0usize)];
        while let Some((node, depth)) = stack.pop() {
            max_depth = max_depth.max(depth);
            match node {
                ScalarIndexExpr::Or(lhs, rhs) => {
                    stack.push((rhs.as_ref(), depth + 1));
                    stack.push((lhs.as_ref(), depth + 1));
                }
                ScalarIndexExpr::And(lhs, rhs) => {
                    stack.push((rhs.as_ref(), depth));
                    stack.push((lhs.as_ref(), depth));
                }
                ScalarIndexExpr::Not(inner) => {
                    stack.push((inner.as_ref(), depth));
                }
                ScalarIndexExpr::Query(_) => {}
            }
        }
        max_depth
    }

    #[test]
    fn test_optimize_flattens_balances_and_deduplicates_deep_or_and_trees() {
        // 1. Deep 2,000-branch left-deep OR flattens without stack overflow and becomes balanced.
        let mut deep_or = test_scalar_query("x", "idx_x", SargableQuery::Equals(0_i64.into()));
        for i in 1..2000_i64 {
            deep_or = ScalarIndexExpr::Or(
                Box::new(deep_or),
                Box::new(test_scalar_query(
                    "x",
                    "idx_x",
                    SargableQuery::Equals(i.into()),
                )),
            );
        }
        let optimized_or = deep_or.optimize();
        let mut branches = Vec::new();
        collect_test_or_branches(&optimized_or, &mut branches);
        assert_eq!(branches.len(), 2000);
        assert!(
            test_or_depth(&optimized_or) <= balanced_depth_bound(2000),
            "OR depth should be balanced (<= {}), got {}",
            balanced_depth_bound(2000),
            test_or_depth(&optimized_or)
        );

        // 2. Deep 2,000-branch left-deep AND flattens iteratively without stack overflow.
        let mut deep_and = test_scalar_query("x", "idx_x", SargableQuery::Equals(0_i64.into()));
        for i in 1..2000_i64 {
            deep_and = ScalarIndexExpr::And(
                Box::new(deep_and),
                Box::new(test_scalar_query(
                    "x",
                    "idx_x",
                    SargableQuery::Equals(i.into()),
                )),
            );
        }
        let optimized_and = deep_and.optimize();
        let leaves = collect_test_and_leaves(optimized_and.clone());
        assert_eq!(leaves.len(), 2000);
        assert!(test_and_depth(&optimized_and) <= balanced_depth_bound(2000));

        // 3. OR deduplicates identical branches preserving first-seen order, including branches
        // that become identical only after inner AND optimization (`A OR B OR A -> OR(A, B)`).
        let a_branch = ScalarIndexExpr::And(
            Box::new(test_scalar_range(
                "x",
                "idx_x",
                Bound::Included(10_i64.into()),
                Bound::Unbounded,
            )),
            Box::new(test_scalar_range(
                "x",
                "idx_x",
                Bound::Unbounded,
                Bound::Included(20_i64.into()),
            )),
        );
        let a_swapped = ScalarIndexExpr::And(
            Box::new(test_scalar_range(
                "x",
                "idx_x",
                Bound::Unbounded,
                Bound::Included(20_i64.into()),
            )),
            Box::new(test_scalar_range(
                "x",
                "idx_x",
                Bound::Included(10_i64.into()),
                Bound::Unbounded,
            )),
        );
        let b_branch = test_scalar_query("y", "idx_y", SargableQuery::Equals(1_i64.into()));
        let or_with_dups = ScalarIndexExpr::Or(
            Box::new(ScalarIndexExpr::Or(
                Box::new(a_branch),
                Box::new(b_branch.clone()),
            )),
            Box::new(a_swapped),
        );
        let opt_or_dups = or_with_dups.optimize();
        let mut dedup_branches = Vec::new();
        collect_test_or_branches(&opt_or_dups, &mut dedup_branches);
        assert_eq!(dedup_branches.len(), 2);
        assert!(matches!(opt_or_dups, ScalarIndexExpr::Or(_, _)));
        assert_eq!(dedup_branches[1], b_branch);

        // `A OR A` collapses to `A`.
        let collapsed =
            ScalarIndexExpr::Or(Box::new(b_branch.clone()), Box::new(b_branch.clone())).optimize();
        assert_eq!(collapsed, b_branch);

        // 4. AND deduplicates exact duplicate conjuncts (`A AND A -> A`), while preserving
        // distinct `needs_recheck`, `index_type`, or `fragment_bitmap` metadata.
        let eq_exact = test_scalar_query("y", "idx_y", SargableQuery::Equals(7_i64.into()));
        let and_dups = ScalarIndexExpr::And(
            Box::new(ScalarIndexExpr::And(
                Box::new(eq_exact.clone()),
                Box::new(b_branch.clone()),
            )),
            Box::new(eq_exact.clone()),
        )
        .optimize();
        let and_dup_leaves = collect_test_and_leaves(and_dups);
        assert_eq!(and_dup_leaves, vec![eq_exact.clone(), b_branch]);

        let mut eq_recheck = eq_exact.clone();
        if let ScalarIndexExpr::Query(search) = &mut eq_recheck {
            search.needs_recheck = true;
        }
        let preserved = ScalarIndexExpr::And(Box::new(eq_exact), Box::new(eq_recheck)).optimize();
        assert_eq!(collect_test_and_leaves(preserved).len(), 2);

        // 5. `is_not_null` is elided inside top-level OR branches, and preserved under NOT(OR(...)).
        let is_not_null_x = ScalarIndexExpr::Not(Box::new(test_scalar_query(
            "x",
            "idx_x",
            SargableQuery::IsNull(),
        )));
        let eq_x = test_scalar_query("x", "idx_x", SargableQuery::Equals(5_i64.into()));
        let eq_y = test_scalar_query("y", "idx_y", SargableQuery::Equals(9_i64.into()));
        let guarded_or = ScalarIndexExpr::Or(
            Box::new(ScalarIndexExpr::And(
                Box::new(is_not_null_x),
                Box::new(eq_x.clone()),
            )),
            Box::new(eq_y),
        );
        let opt_top_or = guarded_or.clone().optimize();
        let mut top_branches = Vec::new();
        collect_test_or_branches(&opt_top_or, &mut top_branches);
        assert_eq!(top_branches[0], eq_x);

        let opt_not_or = ScalarIndexExpr::Not(Box::new(guarded_or)).optimize();
        let ScalarIndexExpr::Not(inner_or) = opt_not_or else {
            panic!("expected Not");
        };
        let mut not_branches = Vec::new();
        collect_test_or_branches(&inner_or, &mut not_branches);
        assert_eq!(collect_test_and_leaves(not_branches[0].clone()).len(), 2);
    }

    #[rstest]
    #[case::list(DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))))]
    #[case::large_list(DataType::LargeList(Arc::new(Field::new("item", DataType::Utf8, true))))]
    fn test_label_list_is_null_and_is_not_null_planning(#[case] label_type: DataType) {
        let index_info = label_list_index_info(&label_type);
        let schema = Schema::new(vec![Field::new("labels", label_type.clone(), true)]);

        let is_null = IndexedExpression::index_query(
            "labels".to_string(),
            "labels_idx".to_string(),
            "LabelList".to_string(),
            Arc::new(LabelListQuery::IsNull),
        );
        let is_not_null = is_null.clone().maybe_not().unwrap();

        for (filter, expected) in [
            ("labels IS NULL", is_null.clone()),
            ("labels IS NOT NULL", is_not_null.clone()),
            ("labels IS NOT DISTINCT FROM NULL", is_null),
            ("labels IS DISTINCT FROM NULL", is_not_null),
        ] {
            check_with_schema(&index_info, filter, Some(expected), true, schema.clone());
        }
    }

    #[rstest]
    #[case::list(DataType::List(Arc::new(Field::new(
        "item",
        DataType::List(Arc::new(Field::new("item", DataType::Int64, true))),
        true,
    ))))]
    #[case::large_list(DataType::LargeList(Arc::new(Field::new(
        "item",
        DataType::List(Arc::new(Field::new("item", DataType::Int64, true))),
        true,
    ))))]
    fn test_label_list_nested_item_is_null_rejected_without_blocking_sibling(
        #[case] label_type: DataType,
    ) {
        let schema = Schema::new(vec![Field::new("labels", label_type.clone(), true)]);

        // LabelList alone must decline IS NULL / IS NOT NULL on legacy nested-item lists.
        let label_only = label_list_index_info(&label_type);
        for filter in ["labels IS NULL", "labels IS NOT NULL"] {
            check_with_schema(&label_only, filter, None, true, schema.clone());
        }

        // With a sibling parser on the same column, filtering out the invalid
        // LabelList candidate before choose_query preserves selection of the sibling.
        let mut multi = MultiQueryParser::single(Box::new(LabelListQueryParser::new(
            "labels_ll_idx".to_string(),
            "LabelList".to_string(),
        )));
        multi.add(Box::new(SargableQueryParser::new(
            "labels_bt_idx".to_string(),
            "BTree".to_string(),
            false,
        )));
        let with_sibling = MockIndexInfoProvider::new(vec![(
            "labels",
            ColInfo::with_multi(label_type, Box::new(multi)),
        )]);
        check_with_schema(
            &with_sibling,
            "labels IS NULL",
            Some(IndexedExpression::index_query(
                "labels".to_string(),
                "labels_bt_idx".to_string(),
                "BTree".to_string(),
                Arc::new(SargableQuery::IsNull()),
            )),
            true,
            schema,
        );
    }

    #[test]
    fn test_label_list_is_not_null_optimizer_elision_and_guards() {
        let label_type = DataType::List(Arc::new(Field::new("item", DataType::Utf8, true)));

        // Positive elisions: array_has_any, array_has, and NOT array_has_any all
        // evaluate to NULL on NULL lists, so same-index IS NOT NULL is redundant.
        let has_any_and_not_null = plan_label_list_filter(
            label_type.clone(),
            "array_has_any(labels, ['a']) AND labels IS NOT NULL",
        )
        .index_query
        .unwrap()
        .optimize();
        assert!(matches!(
            has_any_and_not_null,
            ScalarIndexExpr::Query(ref s)
                if s.query.as_any().downcast_ref::<LabelListQuery>()
                    == Some(&LabelListQuery::HasAnyLabel(vec![ScalarValue::Utf8(Some("a".into()))]))
        ));

        let has_one_and_not_null = plan_label_list_filter(
            label_type.clone(),
            "array_has(labels, 'a') AND labels IS NOT NULL",
        )
        .index_query
        .unwrap()
        .optimize();
        assert!(matches!(
            has_one_and_not_null,
            ScalarIndexExpr::Query(ref s)
                if s.query.as_any().downcast_ref::<LabelListQuery>()
                    == Some(&LabelListQuery::HasAnyLabel(vec![ScalarValue::Utf8(Some("a".into()))]))
        ));

        let not_has_any_and_not_null = plan_label_list_filter(
            label_type.clone(),
            "NOT array_has_any(labels, ['a']) AND labels IS NOT NULL",
        )
        .index_query
        .unwrap()
        .optimize();
        assert!(matches!(
            not_has_any_and_not_null,
            ScalarIndexExpr::Not(ref inner)
                if matches!(
                    inner.as_ref(),
                    ScalarIndexExpr::Query(s)
                        if s.query.as_any().downcast_ref::<LabelListQuery>()
                            == Some(&LabelListQuery::HasAnyLabel(vec![ScalarValue::Utf8(Some("a".into()))]))
                )
        ));

        // Guard 1: outer NOT disables IS NOT NULL elision to preserve 3VL on NULL rows.
        let mk_search = |index_name: &str, query: LabelListQuery, needs_recheck: bool| {
            ScalarIndexExpr::Query(ScalarIndexSearch {
                column: "labels".to_string(),
                index_name: index_name.to_string(),
                index_type: "LabelList".to_string(),
                query: Arc::new(query),
                needs_recheck,
                fragment_bitmap: None,
            })
        };
        let has_a = mk_search(
            "labels_idx",
            LabelListQuery::HasAnyLabel(vec![ScalarValue::Utf8(Some("a".into()))]),
            false,
        );
        let is_null = mk_search("labels_idx", LabelListQuery::IsNull, false);
        let is_not_null = ScalarIndexExpr::Not(Box::new(is_null.clone()));

        let under_outer_not = ScalarIndexExpr::Not(Box::new(ScalarIndexExpr::And(
            Box::new(ScalarIndexExpr::Not(Box::new(has_a.clone()))),
            Box::new(is_not_null.clone()),
        )))
        .optimize();
        assert!(
            matches!(
                under_outer_not,
                ScalarIndexExpr::Not(ref inner) if matches!(inner.as_ref(), ScalarIndexExpr::And(_, _))
            ),
            "outer NOT must preserve IS NOT NULL: {under_outer_not:?}"
        );

        // Guard 2: needs_recheck=true on either leaf prevents elision.
        let recheck_has_a = mk_search(
            "labels_idx",
            LabelListQuery::HasAnyLabel(vec![ScalarValue::Utf8(Some("a".into()))]),
            true,
        );
        let recheck_pred =
            ScalarIndexExpr::And(Box::new(recheck_has_a), Box::new(is_not_null.clone())).optimize();
        assert!(matches!(recheck_pred, ScalarIndexExpr::And(_, _)));

        let recheck_is_not_null = ScalarIndexExpr::Not(Box::new(mk_search(
            "labels_idx",
            LabelListQuery::IsNull,
            true,
        )));
        let recheck_null_side =
            ScalarIndexExpr::And(Box::new(has_a.clone()), Box::new(recheck_is_not_null)).optimize();
        assert!(matches!(recheck_null_side, ScalarIndexExpr::And(_, _)));

        // Guard 3: distinct index_names on the same column must not cross-elide.
        let other_idx_not_null = ScalarIndexExpr::Not(Box::new(mk_search(
            "labels_idx_other",
            LabelListQuery::IsNull,
            false,
        )));
        let distinct_names =
            ScalarIndexExpr::And(Box::new(has_a), Box::new(other_idx_not_null)).optimize();
        assert!(matches!(distinct_names, ScalarIndexExpr::And(_, _)));

        // Guard 4: `labels IS NULL AND labels IS NOT NULL` must not elide `IS NOT NULL`.
        let contradiction =
            ScalarIndexExpr::And(Box::new(is_null), Box::new(is_not_null)).optimize();
        assert!(matches!(contradiction, ScalarIndexExpr::And(_, _)));
    }
}

#[cfg(test)]
mod planner_tests {
    use std::any::Any;

    use arrow_schema::{Fields, Schema};
    use datafusion_expr::{col, lit};
    use lance_core::deepsize::{Context, DeepSizeOf};
    use lance_core::utils::row_addr_remap::RowAddrRemap;
    use lance_datafusion::planner::Planner;
    use lance_select::{RowAddrMask, RowAddrTreeMap};
    use rstest::rstest;

    use super::*;
    use crate::metrics::NoOpMetricsCollector;
    use crate::scalar::{
        CreatedIndex, IndexStore, ScalarIndexParams, SearchResult, UpdateCriteria,
    };
    use crate::{Index, IndexType};

    /// Consumes every conjunct that reads only its key columns.
    #[derive(Debug)]
    struct KeyPlanner {
        index_name: &'static str,
        keys: &'static [&'static str],
        needs_recheck: bool,
    }

    fn key_planner(index_name: &'static str, keys: &'static [&'static str]) -> KeyPlanner {
        KeyPlanner {
            index_name,
            keys,
            needs_recheck: false,
        }
    }

    impl ScalarIndexPlanner for KeyPlanner {
        fn plan<'a>(&self, conjuncts: &'a [Expr]) -> Option<ScalarIndexPlan<'a>> {
            let consumed = conjuncts
                .iter()
                .filter(|conjunct| {
                    let columns = conjunct.column_refs();
                    !columns.is_empty()
                        && columns
                            .iter()
                            .all(|column| self.keys.contains(&column.name.as_str()))
                })
                .collect::<Vec<_>>();
            let filter = conjunction(consumed.iter().map(|conjunct| (*conjunct).clone()))?;
            Some(ScalarIndexPlan {
                search: ScalarIndexSearch {
                    column: self.keys[0].to_string(),
                    index_name: self.index_name.to_string(),
                    index_type: "Keys".to_string(),
                    query: Arc::new(KeyQuery(filter)),
                    needs_recheck: self.needs_recheck,
                    fragment_bitmap: None,
                },
                consumed,
            })
        }
    }

    #[derive(Debug, PartialEq)]
    struct KeyQuery(Expr);

    impl AnyQuery for KeyQuery {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn format(&self, _col: &str) -> String {
            self.0.to_string()
        }

        fn to_expr(&self, _col: String) -> Expr {
            self.0.clone()
        }

        fn dyn_eq(&self, other: &dyn AnyQuery) -> bool {
            other.as_any().downcast_ref::<Self>() == Some(self)
        }
    }

    struct Indices {
        btrees: HashMap<String, (DataType, MultiQueryParser)>,
        planners: Vec<Box<dyn ScalarIndexPlanner>>,
    }

    impl Indices {
        fn new(btree_columns: &[&str], planners: Vec<Box<dyn ScalarIndexPlanner>>) -> Self {
            let btrees = btree_columns
                .iter()
                .map(|column| {
                    let parser = SargableQueryParser::new(
                        format!("{column}_idx"),
                        "BTree".to_string(),
                        false,
                    );
                    (
                        column.to_string(),
                        (DataType::Int32, MultiQueryParser::single(Box::new(parser))),
                    )
                })
                .collect();
            Self { btrees, planners }
        }
    }

    impl IndexInformationProvider for Indices {
        fn get_index(&self, col: &str) -> Option<(&DataType, &MultiQueryParser)> {
            self.btrees
                .get(col)
                .map(|(data_type, parser)| (data_type, parser))
        }

        fn planners(&self) -> &[Box<dyn ScalarIndexPlanner>] {
            &self.planners
        }
    }

    fn plan(indices: &Indices, filter: &str) -> Result<FilterPlan> {
        let mut fields = ["a", "b", "c", "d"]
            .map(|name| Field::new(name, DataType::Int32, true))
            .to_vec();
        fields.push(Field::new("flag", DataType::Boolean, true));
        let planner = Planner::new(Arc::new(Schema::new(fields)));
        create_filter_plan(
            planner.optimize_expr(planner.parse_filter(filter)?)?,
            indices,
            true,
        )
    }

    fn render(plan: &FilterPlan) -> (Option<String>, Option<String>) {
        (
            plan.index_query.as_ref().map(ToString::to_string),
            plan.refine_expr.as_ref().map(ToString::to_string),
        )
    }

    const AB: &[&str] = &["a", "b"];
    const AB_QUERY: &str = "[a = Int32(1) AND b > Int32(5)]@ab_idx(Keys)";

    #[rstest]
    #[case::full_consumption(
        vec![key_planner("ab_idx", AB)],
        &[],
        "a = 1 AND b > 5",
        AB_QUERY,
        None
    )]
    #[case::partial_consumption(
        vec![key_planner("ab_idx", AB)],
        &["c"],
        "a = 1 AND b > 5 AND c = 3",
        "AND([a = Int32(1) AND b > Int32(5)]@ab_idx(Keys),[c = 3]@c_idx(BTree))",
        None
    )]
    #[case::more_consumed_conjuncts_win(
        vec![key_planner("ab_idx", AB), key_planner("abc_idx", &["a", "b", "c"])],
        &[],
        "a = 1 AND b > 5 AND c = 3",
        "[a = Int32(1) AND b > Int32(5) AND c = Int32(3)]@abc_idx(Keys)",
        None
    )]
    #[case::tie_goes_to_first_name(
        vec![key_planner("zz_idx", AB), key_planner("ab_idx", AB)],
        &[],
        "a = 1 AND b > 5",
        AB_QUERY,
        None
    )]
    #[case::tie_ignores_registration_order(
        vec![key_planner("ab_idx", AB), key_planner("zz_idx", AB)],
        &[],
        "a = 1 AND b > 5",
        AB_QUERY,
        None
    )]
    #[case::planner_beats_column_index_on_its_key(
        vec![key_planner("ab_idx", AB)],
        &["a", "b"],
        "a = 1 AND b > 5",
        AB_QUERY,
        None
    )]
    #[case::query_carries_key_residual(
        vec![key_planner("ab_idx", AB)],
        &["b"],
        "a = 1 AND b <> 7",
        "[a = Int32(1) AND b != Int32(7)]@ab_idx(Keys)",
        None
    )]
    #[case::leftover_conjunct_goes_to_rows(
        vec![key_planner("ab_idx", AB)],
        &[],
        "a = 1 AND b > 5 AND d < 7",
        AB_QUERY,
        Some("d < Int32(7)")
    )]
    #[case::declined_filter_keeps_column_path(
        vec![key_planner("ab_idx", AB)],
        &["c"],
        "c = 3",
        "[c = 3]@c_idx(BTree)",
        None
    )]
    #[case::or_root_keeps_column_path(
        vec![key_planner("ab_idx", AB)],
        &["a", "b"],
        "a = 1 OR b = 2",
        "OR([a = 1]@a_idx(BTree),[b = 2]@b_idx(BTree))",
        None
    )]
    #[case::two_value_in_list_reaches_planners(
        vec![key_planner("ab_idx", AB)],
        &[],
        "a IN (1, 2)",
        "[a = Int32(1) OR a = Int32(2)]@ab_idx(Keys)",
        None
    )]
    #[case::three_value_in_list_reaches_planners(
        vec![key_planner("ab_idx", AB)],
        &[],
        "a IN (1, 2, 3)",
        "[a = Int32(1) OR a = Int32(2) OR a = Int32(3)]@ab_idx(Keys)",
        None
    )]
    #[case::not_of_boolean_key_reaches_planners(
        vec![key_planner("flag_idx", &["flag"])],
        &[],
        "NOT flag",
        "[NOT flag]@flag_idx(Keys)",
        None
    )]
    #[case::declined_one_column_or_keeps_column_path(
        vec![key_planner("ab_idx", AB)],
        &["c"],
        "c IN (1, 2)",
        "OR([c = 1]@c_idx(BTree),[c = 2]@c_idx(BTree))",
        None
    )]
    fn routes_conjuncts_to_planners(
        #[case] planners: Vec<KeyPlanner>,
        #[case] btree_columns: &[&str],
        #[case] filter: &str,
        #[case] index_query: &str,
        #[case] refine: Option<&str>,
    ) {
        let planners = planners
            .into_iter()
            .map(|planner| Box::new(planner) as Box<dyn ScalarIndexPlanner>)
            .collect();
        let plan = plan(&Indices::new(btree_columns, planners), filter).unwrap();
        assert_eq!(
            render(&plan),
            (
                Some(index_query.to_string()),
                refine.map(ToString::to_string)
            )
        );
    }

    // The filter planner's simplifier pushes NOT below comparisons and ANDs, so
    // build the roots directly, as callers of apply_scalar_indices may.
    #[rstest]
    #[case::or_over_two_columns(
        col("a").eq(lit(1)).or(col("b").eq(lit(2))),
        "OR([a = 1]@a_idx(BTree),[b = 2]@b_idx(BTree))"
    )]
    #[case::or_over_one_column(
        col("a").eq(lit(1)).or(col("a").eq(lit(2))),
        "[a = Int32(1) OR a = Int32(2)]@ab_idx(Keys)"
    )]
    #[case::not_over_two_columns(
        Expr::Not(Box::new(col("a").is_null().and(col("b").is_null()))),
        "NOT(AND([a IS NULL]@a_idx(BTree),[b IS NULL]@b_idx(BTree)))"
    )]
    #[case::not_over_one_column(
        Expr::Not(Box::new(col("a").is_null())),
        "[NOT a IS NULL]@ab_idx(Keys)"
    )]
    #[case::and(col("a").eq(lit(1)).and(col("b").gt(lit(5))), AB_QUERY)]
    fn aliased_roots_route_like_bare_roots(
        #[case] root: Expr,
        #[case] index_query: &str,
        #[values(0, 1, 2)] aliases: usize,
    ) {
        let indices = Indices::new(AB, vec![Box::new(key_planner("ab_idx", AB))]);
        let filter = (0..aliases).fold(root, |expr, depth| expr.alias(format!("alias_{depth}")));
        let planned = apply_scalar_indices(filter, &indices).unwrap();
        assert_eq!(
            planned.scalar_query.as_ref().map(ToString::to_string),
            Some(index_query.to_string())
        );
        assert_eq!(planned.refine_expr, None);
    }

    #[test]
    fn nested_fields_count_as_separate_columns() {
        let indices = Indices::new(
            &["s.x", "s.y"],
            vec![Box::new(key_planner("s_idx", &["s"]))],
        );
        let fields = Fields::from(
            ["x", "y"]
                .map(|name| Field::new(name, DataType::Int32, true))
                .to_vec(),
        );
        let schema = Schema::new(vec![Field::new("s", DataType::Struct(fields), true)]);
        let planner = Planner::new(Arc::new(schema));
        let filter = planner.parse_filter("s.x = 1 OR s.y = 2").unwrap();
        let plan =
            create_filter_plan(planner.optimize_expr(filter).unwrap(), &indices, true).unwrap();
        assert_eq!(
            render(&plan),
            (
                Some("OR([s.x = 1]@s.x_idx(BTree),[s.y = 2]@s.y_idx(BTree))".to_string()),
                None
            )
        );
    }

    #[derive(Debug)]
    struct FixedIndex(fn() -> SearchResult);

    impl DeepSizeOf for FixedIndex {
        fn deep_size_of_children(&self, _context: &mut Context) -> usize {
            0
        }
    }

    #[async_trait]
    impl Index for FixedIndex {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_index(self: Arc<Self>) -> Arc<dyn Index> {
            self
        }
        fn statistics(&self) -> Result<serde_json::Value> {
            Ok(serde_json::Value::Null)
        }
        async fn prewarm(&self) -> Result<()> {
            Ok(())
        }
        fn index_type(&self) -> IndexType {
            IndexType::Scalar
        }
        async fn calculate_included_frags(&self) -> Result<RoaringBitmap> {
            Ok(RoaringBitmap::new())
        }
    }

    #[async_trait]
    impl ScalarIndex for FixedIndex {
        async fn search(&self, _: &dyn AnyQuery, _: &dyn MetricsCollector) -> Result<SearchResult> {
            Ok((self.0)())
        }
        fn can_remap(&self) -> bool {
            false
        }
        async fn remap(&self, _: &RowAddrRemap, _: &dyn IndexStore) -> Result<CreatedIndex> {
            unimplemented!()
        }
        async fn update(
            &self,
            _: datafusion::execution::SendableRecordBatchStream,
            _: &dyn IndexStore,
            _: Option<crate::scalar::OldIndexDataFilter>,
        ) -> Result<CreatedIndex> {
            unimplemented!()
        }
        fn update_criteria(&self) -> UpdateCriteria {
            unimplemented!()
        }
        fn derive_index_params(&self) -> Result<ScalarIndexParams> {
            unimplemented!()
        }
    }

    #[async_trait]
    impl ScalarIndexLoader for FixedIndex {
        async fn load_index(
            &self,
            _column: &str,
            _index_name: &str,
            _metrics: &dyn MetricsCollector,
        ) -> Result<Arc<dyn ScalarIndex>> {
            Ok(Arc::new(Self(self.0)))
        }
    }

    fn rows_1_2() -> RowAddrTreeMap {
        RowAddrTreeMap::from_iter([1, 2])
    }

    #[rstest]
    #[case::exact(|| SearchResult::exact(rows_1_2()), false)]
    #[case::at_most(|| SearchResult::at_most(rows_1_2()), true)]
    #[case::at_least(|| SearchResult::at_least(rows_1_2()), true)]
    #[tokio::test]
    async fn inexact_planner_results_request_recheck(
        #[case] result: fn() -> SearchResult,
        #[case] needs_recheck: bool,
    ) {
        let planner = KeyPlanner {
            needs_recheck,
            ..key_planner("ab_idx", AB)
        };
        let indices = Indices::new(&[], vec![Box::new(planner)]);
        let plan = plan(&indices, "a = 1 AND b > 5").unwrap();
        assert_eq!(render(&plan), (Some(AB_QUERY.to_string()), None));
        assert_eq!(plan.skip_recheck, !needs_recheck);

        let evaluated = plan
            .index_query
            .unwrap()
            .evaluate(&FixedIndex(result), &NoOpMetricsCollector)
            .await
            .unwrap();
        let rows = RowAddrMask::from_allowed(rows_1_2());
        let (lower, upper) = match result() {
            SearchResult::Exact(_) => (rows.clone(), rows),
            SearchResult::AtMost(_) => (RowAddrMask::allow_nothing(), rows),
            SearchResult::AtLeast(_) => (rows, RowAddrMask::all_rows()),
        };
        assert_eq!((evaluated.lower, evaluated.upper), (lower, upper));
    }

    #[derive(Debug)]
    enum Forgery {
        NoConjuncts,
        RepeatedConjunct,
        SubExpression,
    }

    impl ScalarIndexPlanner for Forgery {
        fn plan<'a>(&self, conjuncts: &'a [Expr]) -> Option<ScalarIndexPlan<'a>> {
            let consumed = match self {
                Self::NoConjuncts => vec![],
                Self::RepeatedConjunct => vec![&conjuncts[0], &conjuncts[0]],
                Self::SubExpression => match &conjuncts[0] {
                    Expr::BinaryExpr(binary) => vec![binary.left.as_ref()],
                    other => panic!("expected a comparison, got {other}"),
                },
            };
            Some(ScalarIndexPlan {
                search: ScalarIndexSearch {
                    column: "a".to_string(),
                    index_name: "forged_idx".to_string(),
                    index_type: "Keys".to_string(),
                    query: Arc::new(KeyQuery(conjuncts[0].clone())),
                    needs_recheck: false,
                    fragment_bitmap: None,
                },
                consumed,
            })
        }
    }

    #[rstest]
    #[case::no_conjuncts(Forgery::NoConjuncts, "consumes no conjuncts")]
    #[case::repeated_conjunct(
        Forgery::RepeatedConjunct,
        "not a distinct member of the 2 conjuncts it was offered"
    )]
    #[case::sub_expression(
        Forgery::SubExpression,
        "not a distinct member of the 2 conjuncts it was offered"
    )]
    fn rejects_plans_that_misreport_consumed_conjuncts(
        #[case] forgery: Forgery,
        #[case] reason: &str,
    ) {
        let indices = Indices::new(&[], vec![Box::new(forgery)]);
        let error = plan(&indices, "a = 1 AND b > 5").unwrap_err();
        assert!(matches!(error, Error::Internal { .. }), "{error}");
        let message = error.to_string();
        assert!(
            message.contains("'forged_idx'") && message.contains(reason),
            "{message}"
        );
    }
}
