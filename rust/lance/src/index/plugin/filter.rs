// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Connects plugins to filters and ordered reads.
//!
//! The scanner already splits a predicate, combines index results and scans
//! unindexed rows without knowing which index answers. A plugin takes part by
//! posing as one more query parser and one more scalar index.

use std::any::Any;
use std::ops::Bound;
use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch};
use arrow_schema::{DataType, Field, Schema, SortOptions};
use datafusion::common::Column;
use datafusion::error::DataFusionError;
use datafusion::physical_plan::SendableRecordBatchStream;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::scalar::ScalarValue;
use datafusion_expr::expr::{InList, ScalarFunction};
use datafusion_expr::{Between, BinaryExpr, Expr, Operator, ScalarUDF};
use futures::{TryStreamExt, stream};
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_core::{Error, ROW_ADDR, ROW_ID, Result};
use lance_derive::async_trait;
use lance_index::metrics::MetricsCollector;
use lance_index::scalar::expression::{
    IndexedExpression, ScalarIndexExpr, ScalarIndexSearch, ScalarQueryParser,
};
use lance_index::scalar::registry::VALUE_COLUMN_NAME;
use lance_index::scalar::{
    AnyQuery, CreatedIndex, IndexStore, OldIndexDataFilter, OrderedScalarIndex, ScalarIndex,
    ScalarIndexParams, SearchResult, UpdateCriteria,
};
use lance_index::{Index, IndexType};
use lance_index_api::{
    Arg, Call, FilterPlan, Guarantee, IndexPlugin, IndexSegment, Literal, OrderedRequest,
    Predicate, SegmentMeta, function,
};
use lance_select::NullableRowAddrSet;
use lance_table::format::IndexMetadata;
use roaring::RoaringBitmap;

use super::{PluginIndex, from_row_set, plugin_error};
use crate::Dataset;

/// A predicate a plugin agreed to answer.
///
/// Carries the predicate, not the plugin's plan, because each segment plans it
/// again: segments of one index can differ in format version.
#[derive(Clone)]
struct PluginQuery {
    index: Arc<PluginIndex>,
    predicate: Predicate,
    /// The same predicate, for `EXPLAIN` and for rows the index does not cover.
    expr: Expr,
}

impl std::fmt::Debug for PluginQuery {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PluginQuery({})", self.expr)
    }
}

impl PartialEq for PluginQuery {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.index, &other.index)
            && self.predicate == other.predicate
            && self.expr == other.expr
    }
}

impl AnyQuery for PluginQuery {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn format(&self, _col: &str) -> String {
        self.expr.to_string()
    }

    fn to_expr(&self, _col: String) -> Expr {
        self.expr.clone()
    }

    fn dyn_eq(&self, other: &dyn AnyQuery) -> bool {
        other.as_any().downcast_ref::<Self>() == Some(self)
    }
}

/// Offers predicates on one column to a plugin.
pub struct PluginQueryParser {
    index_name: String,
    index: Arc<PluginIndex>,
    column_type: DataType,
}

impl std::fmt::Debug for PluginQueryParser {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PluginQueryParser")
            .field("index_name", &self.index_name)
            .field("plugin", &self.index.plugin.descriptor().name)
            .finish()
    }
}

impl PluginQueryParser {
    pub fn new(index_name: String, index: PluginIndex, column_type: DataType) -> Self {
        Self {
            index_name,
            index: Arc::new(index),
            column_type,
        }
    }

    fn plan(&self, column: &str, predicate: Predicate, expr: Expr) -> Option<IndexedExpression> {
        let guarantee = plan_index(&self.index, &self.index_name, &predicate)?;
        let query = PluginQuery {
            index: self.index.clone(),
            predicate,
            expr,
        };
        Some(IndexedExpression::index_query_with_recheck(
            column.to_string(),
            self.index_name.clone(),
            self.index.plugin.descriptor().name,
            Arc::new(query),
            guarantee != Guarantee::Exact,
        ))
    }

    fn call(&self, function: &str, value: ArrayRef) -> Option<Predicate> {
        // A constant in another type would compare by that type's rules.
        (value.data_type() == &self.column_type).then(|| {
            let args = [Arg::Column(0), Arg::Literal(Literal::new(value))];
            Predicate::Call(Call::new(function, args))
        })
    }

    fn compare(&self, function: &str, value: &ScalarValue) -> Option<Predicate> {
        if value.is_null() {
            return None;
        }
        self.call(function, stored_type(value).to_array().ok()?)
    }
}

/// Lance stores view strings as plain strings, so constants follow.
fn stored_type(value: &ScalarValue) -> ScalarValue {
    match value {
        ScalarValue::Utf8View(value) => ScalarValue::Utf8(value.clone()),
        ScalarValue::BinaryView(value) => ScalarValue::Binary(value.clone()),
        other => other.clone(),
    }
}

/// What `index` promises about `predicate`, or `None` if it declines.
///
/// Every segment must plan it, and one that answers loosely makes Lance check
/// the rows of all of them.
fn plan_index(index: &PluginIndex, name: &str, predicate: &Predicate) -> Option<Guarantee> {
    let mut guarantee = Guarantee::Exact;
    for (_, segment) in &index.segments {
        match plan_segment(index.plugin.as_ref(), segment, predicate) {
            Ok(Some(plan)) if plan.guarantee == Guarantee::Exact => {}
            Ok(Some(_)) => guarantee = Guarantee::Superset,
            Ok(None) => return None,
            Err(error) => {
                log::warn!("Index '{name}' failed to plan a query and will not be used: {error}");
                return None;
            }
        }
    }
    Some(guarantee)
}

fn plan_segment(
    plugin: &dyn IndexPlugin,
    segment: &SegmentMeta,
    predicate: &Predicate,
) -> Result<Option<FilterPlan>> {
    let Some(query) = plugin.as_query() else {
        return Ok(None);
    };
    let functions = query.functions(segment).map_err(plugin_error)?;
    if !predicate.all_calls(&mut |call| functions.contains(&call.function)) {
        return Ok(None);
    }
    query.plan_filter(segment, predicate).map_err(plugin_error)
}

/// Combine searches of one index where its plugin can answer them as one.
///
/// Offers the largest piece first. What a plugin declines stays as separate
/// searches, whose results Lance combines.
pub fn push_down(expr: ScalarIndexExpr) -> ScalarIndexExpr {
    if let Some(search) = as_one_search(&expr) {
        return ScalarIndexExpr::Query(search);
    }
    match expr {
        ScalarIndexExpr::Not(term) => ScalarIndexExpr::Not(Box::new(push_down(*term))),
        ScalarIndexExpr::And(..) | ScalarIndexExpr::Or(..) => {
            let connective = if matches!(expr, ScalarIndexExpr::And(..)) {
                Connective::And
            } else {
                Connective::Or
            };
            let mut terms = Vec::new();
            connective.flatten(expr, &mut terms);
            let terms = connective.push_down(terms);
            connective.join(terms)
        }
        query @ ScalarIndexExpr::Query(_) => query,
    }
}

/// The whole of `expr` as one search, if it concerns one index whose plugin
/// agrees.
fn as_one_search(expr: &ScalarIndexExpr) -> Option<ScalarIndexSearch> {
    if let ScalarIndexExpr::Query(search) = expr {
        return Some(search.clone());
    }
    let (first, query) = as_one_query(expr)?;
    let guarantee = plan_index(&query.index, &first.index_name, &query.predicate)?;
    // Lance has already decided which predicates to check again.
    if guarantee != Guarantee::Exact && !expr.needs_recheck() {
        return None;
    }
    Some(ScalarIndexSearch {
        query: Arc::new(query),
        needs_recheck: guarantee != Guarantee::Exact,
        ..first.clone()
    })
}

/// The predicate of all of `expr`, with one of the searches it is made of.
fn as_one_query(expr: &ScalarIndexExpr) -> Option<(&ScalarIndexSearch, PluginQuery)> {
    let both = |a, b, connective: Connective| {
        let ((first, a), (_, b)) = (as_one_query(a)?, as_one_query(b)?);
        if !Arc::ptr_eq(&a.index, &b.index) {
            return None;
        }
        let query = PluginQuery {
            index: a.index,
            predicate: connective.predicate(a.predicate, b.predicate),
            expr: connective.expr(a.expr, b.expr),
        };
        Some((first, query))
    };
    match expr {
        ScalarIndexExpr::Query(search) => {
            let query = search.query.as_any().downcast_ref::<PluginQuery>()?;
            Some((search, query.clone()))
        }
        ScalarIndexExpr::Not(term) => {
            let (first, query) = as_one_query(term)?;
            let query = PluginQuery {
                index: query.index,
                predicate: Predicate::Not(Box::new(query.predicate)),
                expr: Expr::Not(Box::new(query.expr)),
            };
            Some((first, query))
        }
        ScalarIndexExpr::And(a, b) => both(a, b, Connective::And),
        ScalarIndexExpr::Or(a, b) => both(a, b, Connective::Or),
    }
}

#[derive(Clone, Copy)]
enum Connective {
    And,
    Or,
}

/// Merging terms one by one asks the plugin about each pair of them.
const MAX_TERMS_TO_MERGE: usize = 16;

impl Connective {
    fn predicate(self, a: Predicate, b: Predicate) -> Predicate {
        let mut terms = Vec::new();
        for term in [a, b] {
            match (self, term) {
                (Self::And, Predicate::And(inner)) | (Self::Or, Predicate::Or(inner)) => {
                    terms.extend(inner)
                }
                (_, term) => terms.push(term),
            }
        }
        match self {
            Self::And => Predicate::And(terms),
            Self::Or => Predicate::Or(terms),
        }
    }

    fn expr(self, a: Expr, b: Expr) -> Expr {
        match self {
            Self::And => a.and(b),
            Self::Or => a.or(b),
        }
    }

    fn pair(self, a: ScalarIndexExpr, b: ScalarIndexExpr) -> ScalarIndexExpr {
        match self {
            Self::And => ScalarIndexExpr::And(Box::new(a), Box::new(b)),
            Self::Or => ScalarIndexExpr::Or(Box::new(a), Box::new(b)),
        }
    }

    fn flatten(self, expr: ScalarIndexExpr, terms: &mut Vec<ScalarIndexExpr>) {
        match (self, expr) {
            (Self::And, ScalarIndexExpr::And(a, b)) | (Self::Or, ScalarIndexExpr::Or(a, b)) => {
                self.flatten(*a, terms);
                self.flatten(*b, terms);
            }
            (_, term) => terms.push(term),
        }
    }

    /// Joins as a balanced tree, because Lance limits how deep one may be.
    fn join(self, mut terms: Vec<ScalarIndexExpr>) -> ScalarIndexExpr {
        while terms.len() > 1 {
            let mut rest = terms.into_iter();
            terms = Vec::new();
            while let Some(a) = rest.next() {
                terms.push(match rest.next() {
                    Some(b) => self.pair(a, b),
                    None => a,
                });
            }
        }
        // Only called with the terms of a pair.
        terms.remove(0)
    }

    fn push_down(self, terms: Vec<ScalarIndexExpr>) -> Vec<ScalarIndexExpr> {
        // By index, in order of appearance. A term over several stands alone.
        let mut groups: Vec<(Option<Arc<PluginIndex>>, Vec<ScalarIndexExpr>)> = Vec::new();
        for term in terms {
            let index = as_one_query(&term).map(|(_, query)| query.index);
            let same = groups.iter_mut().find(|(group, _)| match (group, &index) {
                (Some(group), Some(index)) => Arc::ptr_eq(group, index),
                _ => false,
            });
            match same {
                Some((_, group)) => group.push(term),
                None => groups.push((index, vec![term])),
            }
        }
        groups
            .into_iter()
            .flat_map(|(_, group)| self.merge(group))
            .collect()
    }

    /// Merge the terms on one index into as few searches as its plugin allows.
    fn merge(self, terms: Vec<ScalarIndexExpr>) -> Vec<ScalarIndexExpr> {
        if terms.len() > 1
            && let Some(search) = as_one_search(&self.join(terms.clone()))
        {
            return vec![ScalarIndexExpr::Query(search)];
        }
        let few = terms.len() <= MAX_TERMS_TO_MERGE;
        let mut merged: Vec<ScalarIndexExpr> = Vec::with_capacity(terms.len());
        for term in terms {
            let term = push_down(term);
            let together = merged
                .iter()
                .enumerate()
                .filter(|_| few)
                .find_map(|(i, other)| {
                    as_one_search(&self.pair(other.clone(), term.clone())).map(|search| (i, search))
                });
            match together {
                Some((i, search)) => merged[i] = ScalarIndexExpr::Query(search),
                None => merged.push(term),
            }
        }
        merged
    }
}

fn column_expr(column: &str) -> Expr {
    Expr::Column(Column::new_unqualified(column))
}

fn binary(column: &str, op: Operator, value: &ScalarValue) -> Expr {
    Expr::BinaryExpr(BinaryExpr::new(
        Box::new(column_expr(column)),
        op,
        Box::new(Expr::Literal(value.clone(), None)),
    ))
}

impl ScalarQueryParser for PluginQueryParser {
    fn visit_between(
        &self,
        column: &str,
        low: &Bound<ScalarValue>,
        high: &Bound<ScalarValue>,
    ) -> Option<IndexedExpression> {
        let mut calls = Vec::with_capacity(2);
        let mut exprs = Vec::with_capacity(2);
        let (low_op, high_op) = (
            [
                (function::GT_EQ, Operator::GtEq),
                (function::GT, Operator::Gt),
            ],
            [
                (function::LT_EQ, Operator::LtEq),
                (function::LT, Operator::Lt),
            ],
        );
        for (bound, [inclusive, exclusive]) in [(low, low_op), (high, high_op)] {
            let ((function, op), value) = match bound {
                Bound::Included(value) => (inclusive, value),
                Bound::Excluded(value) => (exclusive, value),
                Bound::Unbounded => continue,
            };
            calls.push(self.compare(function, value)?);
            exprs.push(binary(column, op, value));
        }
        let predicate = if calls.len() == 1 {
            calls.remove(0)
        } else {
            Predicate::And(calls)
        };
        let expr = match (low, high) {
            (Bound::Included(low), Bound::Included(high)) => Expr::Between(Between::new(
                Box::new(column_expr(column)),
                false,
                Box::new(Expr::Literal(low.clone(), None)),
                Box::new(Expr::Literal(high.clone(), None)),
            )),
            _ => exprs.into_iter().reduce(Expr::and)?,
        };
        self.plan(column, predicate, expr)
    }

    fn visit_in_list(&self, column: &str, in_list: &[ScalarValue]) -> Option<IndexedExpression> {
        if in_list.is_empty() || in_list.iter().any(ScalarValue::is_null) {
            return None;
        }
        let values = ScalarValue::iter_to_array(in_list.iter().map(stored_type)).ok()?;
        let expr = Expr::InList(InList::new(
            Box::new(column_expr(column)),
            in_list
                .iter()
                .map(|value| Expr::Literal(value.clone(), None))
                .collect(),
            false,
        ));
        self.plan(column, self.call(function::IN, values)?, expr)
    }

    fn visit_is_bool(&self, column: &str, value: bool) -> Option<IndexedExpression> {
        self.visit_comparison(column, &ScalarValue::Boolean(Some(value)), &Operator::Eq)
    }

    fn visit_is_null(&self, column: &str) -> Option<IndexedExpression> {
        let call = Call::new(function::IS_NULL, [Arg::Column(0)]);
        let expr = Expr::IsNull(Box::new(column_expr(column)));
        self.plan(column, Predicate::Call(call), expr)
    }

    fn visit_comparison(
        &self,
        column: &str,
        value: &ScalarValue,
        op: &Operator,
    ) -> Option<IndexedExpression> {
        let (function, op) = match op {
            // The caller negates `!=`.
            Operator::Eq | Operator::NotEq => (function::EQ, Operator::Eq),
            Operator::Lt => (function::LT, Operator::Lt),
            Operator::LtEq => (function::LT_EQ, Operator::LtEq),
            Operator::Gt => (function::GT, Operator::Gt),
            Operator::GtEq => (function::GT_EQ, Operator::GtEq),
            _ => return None,
        };
        let predicate = self.compare(function, value)?;
        self.plan(column, predicate, binary(column, op, value))
    }

    fn visit_scalar_function(
        &self,
        column: &str,
        _data_type: &DataType,
        func: &ScalarUDF,
        args: &[Expr],
    ) -> Option<IndexedExpression> {
        let mut has_column = false;
        let mut arguments = Vec::with_capacity(args.len());
        for arg in args {
            match arg {
                Expr::Literal(value, metadata) => {
                    let value = stored_type(value);
                    // Field metadata carries what the type cannot, such as the
                    // coordinate reference system of a geometry.
                    let field = Field::new("literal", value.data_type(), value.is_null())
                        .with_metadata(
                            metadata
                                .as_ref()
                                .map(|metadata| metadata.to_hashmap())
                                .unwrap_or_default(),
                        );
                    arguments.push(Arg::Literal(Literal {
                        field,
                        value: value.to_array().ok()?,
                    }));
                }
                _ if !has_column => {
                    has_column = true;
                    arguments.push(Arg::Column(0));
                }
                _ => return None,
            }
        }
        if !has_column {
            return None;
        }
        let call = Call::new(func.name(), arguments);
        let expr = Expr::ScalarFunction(ScalarFunction::new_udf(
            Arc::new(func.clone()),
            args.to_vec(),
        ));
        self.plan(column, Predicate::Call(call), expr)
    }
}

/// One plugin segment, as the scanner sees it.
pub struct PluginScalarIndex {
    plugin: Arc<dyn IndexPlugin>,
    meta: SegmentMeta,
    segment: Arc<dyn IndexSegment>,
    column_type: DataType,
    fragments: Option<RoaringBitmap>,
    results_are_row_addresses: bool,
    ordered: bool,
}

impl std::fmt::Debug for PluginScalarIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PluginScalarIndex")
            .field("plugin", &self.plugin.descriptor().name)
            .field("type_url", &self.meta.type_url)
            .finish()
    }
}

impl DeepSizeOf for PluginScalarIndex {
    // The segment is charged to the index cache where it is opened.
    fn deep_size_of_children(&self, _context: &mut Context) -> usize {
        0
    }
}

impl PluginScalarIndex {
    /// Open one segment for a query, or return `None` to leave it to Lance.
    pub async fn open(
        dataset: &Dataset,
        column: &str,
        index: &IndexMetadata,
    ) -> Result<Option<Arc<dyn ScalarIndex>>> {
        let Some(resolved) = PluginIndex::resolve(dataset, column, &index.name).await? else {
            return Ok(None);
        };
        let Some((_, meta)) = resolved
            .segments
            .iter()
            .find(|(segment, _)| segment.uuid == index.uuid)
        else {
            return Ok(None);
        };
        // Ranked searches do not come through here. What does is Lance's own
        // reader, wanted for a search the plugin declined.
        let functions = resolved.query()?.functions(meta).map_err(plugin_error)?;
        if functions.iter().all(|function| {
            matches!(
                function.as_str(),
                function::BM25
                    | function::MATCHES
                    | function::L2
                    | function::COSINE
                    | function::DOT
            )
        }) {
            return Ok(None);
        }
        let field = dataset
            .schema()
            .field(column)
            .ok_or_else(|| Error::field_not_found(column, dataset.schema().field_paths()))?;
        Ok(Some(Arc::new(Self {
            segment: resolved.open(dataset, index, meta).await?,
            ordered: resolved.query()?.plan_ordered(meta).map_err(plugin_error)?,
            meta: meta.clone(),
            column_type: field.data_type(),
            fragments: index.fragment_bitmap.clone(),
            results_are_row_addresses: index.results_are_row_addrs(),
            plugin: resolved.plugin,
        })))
    }

    fn plan(&self, query: &dyn AnyQuery) -> Result<FilterPlan> {
        let name = self.plugin.descriptor().name;
        let query = query
            .as_any()
            .downcast_ref::<PluginQuery>()
            .ok_or_else(|| {
                Error::not_supported(format!(
                    "index plugin '{name}' was sent a query it did not plan: {query:?}"
                ))
            })?;
        plan_segment(self.plugin.as_ref(), &self.meta, &query.predicate)?.ok_or_else(|| {
            Error::internal(format!(
                "index plugin '{name}' declined a query it had agreed to answer: {}",
                query.expr
            ))
        })
    }

    fn read_only(&self, operation: &str) -> Error {
        Error::not_supported(format!(
            "a session with index plugins cannot {operation} a segment of '{}'; \
             use a session without them",
            self.plugin.descriptor().name
        ))
    }
}

#[async_trait]
impl Index for PluginScalarIndex {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_index(self: Arc<Self>) -> Arc<dyn Index> {
        self
    }

    fn statistics(&self) -> Result<serde_json::Value> {
        let descriptor = self.plugin.descriptor();
        Ok(serde_json::json!({
            "plugin": descriptor.name,
            "plugin_version": descriptor.plugin_version,
            "type_url": self.meta.type_url,
        }))
    }

    async fn prewarm(&self) -> Result<()> {
        Ok(())
    }

    fn index_type(&self) -> IndexType {
        IndexType::Scalar
    }

    async fn calculate_included_frags(&self) -> Result<RoaringBitmap> {
        self.fragments.clone().ok_or_else(|| {
            Error::not_supported("this index segment does not record the fragments it covers")
        })
    }
}

#[async_trait]
impl ScalarIndex for PluginScalarIndex {
    async fn search(
        &self,
        query: &dyn AnyQuery,
        _metrics: &dyn MetricsCollector,
    ) -> Result<SearchResult> {
        let plan = self.plan(query)?;
        let result = self
            .segment
            .filter(plan.query)
            .await
            .map_err(plugin_error)?;
        let rows = NullableRowAddrSet::new(from_row_set(result.rows), from_row_set(result.nulls));
        Ok(match plan.guarantee {
            Guarantee::Exact => SearchResult::Exact(rows),
            Guarantee::Superset => SearchResult::AtMost(rows),
        })
    }

    fn as_ordered(&self) -> Option<&dyn OrderedScalarIndex> {
        self.ordered.then_some(self as &dyn OrderedScalarIndex)
    }

    fn results_are_row_addresses(&self) -> bool {
        self.results_are_row_addresses
    }

    async fn remap(
        &self,
        _mapping: &RowAddrRemap,
        _dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        Err(self.read_only("remap"))
    }

    async fn update(
        &self,
        _new_data: SendableRecordBatchStream,
        _dest_store: &dyn IndexStore,
        _old_data_filter: Option<OldIndexDataFilter>,
    ) -> Result<CreatedIndex> {
        Err(self.read_only("update"))
    }

    fn update_criteria(&self) -> UpdateCriteria {
        UpdateCriteria::requires_old_data(lance_index::scalar::registry::TrainingCriteria::new(
            lance_index::scalar::registry::TrainingOrdering::None,
        ))
    }

    fn derive_index_params(&self) -> Result<ScalarIndexParams> {
        Err(self.read_only("rebuild"))
    }
}

impl OrderedScalarIndex for PluginScalarIndex {
    fn search_ordered(
        &self,
        query: Option<&dyn AnyQuery>,
        options: SortOptions,
        _metrics: Arc<dyn MetricsCollector>,
    ) -> Result<SendableRecordBatchStream> {
        let filter = query.map(|query| self.plan(query)).transpose()?;
        if let Some(plan) = &filter
            && plan.guarantee != Guarantee::Exact
        {
            return Err(Error::not_supported(
                "an ordered read needs a filter that the index answers exactly",
            ));
        }
        let request = OrderedRequest {
            filter: filter.map(|plan| plan.query),
            descending: options.descending,
            nulls_first: options.nulls_first,
        };
        let row_column = if self.results_are_row_addresses {
            ROW_ADDR
        } else {
            ROW_ID
        };
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, self.column_type.clone(), true),
            Field::new(row_column, DataType::UInt64, false),
        ]));
        let segment = self.segment.clone();
        let batch_schema = schema.clone();
        let batches = stream::once(async move { segment.ordered(request).await })
            .try_flatten()
            .map_err(|error| DataFusionError::from(plugin_error(error)))
            .and_then(move |batch| {
                let batch = RecordBatch::try_new(batch_schema.clone(), batch.columns().to_vec());
                std::future::ready(batch.map_err(DataFusionError::from))
            });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, batches)))
    }
}
