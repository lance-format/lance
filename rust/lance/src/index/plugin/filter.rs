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
use lance_index::scalar::expression::{IndexedExpression, ScalarQueryParser};
use lance_index::scalar::registry::VALUE_COLUMN_NAME;
use lance_index::scalar::{
    AnyQuery, CreatedIndex, IndexStore, OldIndexDataFilter, OrderedScalarIndex, ScalarIndex,
    ScalarIndexParams, SearchResult, UpdateCriteria,
};
use lance_index::{Index, IndexType};
use lance_index_api::{
    Clause, FilterPlan, Guarantee, IndexPlugin, IndexSegment, Literal, OrderedRequest, SegmentMeta,
    function,
};
use lance_select::NullableRowAddrSet;
use lance_table::format::IndexMetadata;
use roaring::RoaringBitmap;

use super::{PluginIndex, from_row_set, plugin_error};
use crate::Dataset;

/// A predicate a plugin agreed to answer.
///
/// Carries the clauses, not the plugin's plan, because each segment plans them
/// again: segments of one index can differ in format version.
#[derive(Debug, Clone, PartialEq)]
struct PluginQuery {
    clauses: Vec<Clause>,
    /// The same predicate, for `EXPLAIN` and for rows the index does not cover.
    predicate: Expr,
}

impl AnyQuery for PluginQuery {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn format(&self, _col: &str) -> String {
        self.predicate.to_string()
    }

    fn to_expr(&self, _col: String) -> Expr {
        self.predicate.clone()
    }

    fn dyn_eq(&self, other: &dyn AnyQuery) -> bool {
        other.as_any().downcast_ref::<Self>() == Some(self)
    }
}

/// Offers predicates on one column to a plugin.
pub struct PluginQueryParser {
    index_name: String,
    index: PluginIndex,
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
            index,
            column_type,
        }
    }

    /// Every segment must answer the whole predicate, and one that answers it
    /// loosely makes Lance evaluate it again for all of them.
    fn plan(
        &self,
        column: &str,
        clauses: Vec<Clause>,
        predicate: Expr,
    ) -> Option<IndexedExpression> {
        let mut needs_recheck = false;
        for (_, segment) in &self.index.segments {
            match plan_segment(self.index.plugin.as_ref(), segment, &clauses) {
                Ok(Some(plan)) => needs_recheck |= plan.guarantee != Guarantee::Exact,
                Ok(None) => return None,
                Err(error) => {
                    log::warn!(
                        "Index '{}' failed to plan a query and will not be used: {error}",
                        self.index_name
                    );
                    return None;
                }
            }
        }
        Some(IndexedExpression::index_query_with_recheck(
            column.to_string(),
            self.index_name.clone(),
            self.index.plugin.descriptor().name,
            Arc::new(PluginQuery { clauses, predicate }),
            needs_recheck,
        ))
    }

    fn clause(&self, function: &str, value: ArrayRef) -> Option<Clause> {
        // A constant in another type would compare by that type's rules.
        (value.data_type() == &self.column_type).then(|| Clause {
            function: function.to_string(),
            key_arg: 0,
            args: vec![Literal::new(value)],
        })
    }

    fn compare(&self, function: &str, value: &ScalarValue) -> Option<Clause> {
        if value.is_null() {
            return None;
        }
        self.clause(function, stored_type(value).to_array().ok()?)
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

/// The plan for one segment, if it answers all of `clauses`.
fn plan_segment(
    plugin: &dyn IndexPlugin,
    segment: &SegmentMeta,
    clauses: &[Clause],
) -> Result<Option<FilterPlan>> {
    let Some(query) = plugin.as_query() else {
        return Ok(None);
    };
    let operators = query.operators(segment).map_err(plugin_error)?;
    let offered = clauses
        .iter()
        .all(|clause| operators.iter().any(|operator| operator.matches(clause)));
    if !offered {
        return Ok(None);
    }
    let plan = query.plan_filter(segment, clauses).map_err(plugin_error)?;
    Ok(plan.filter(|plan| (0..clauses.len()).all(|clause| plan.consumed.contains(&clause))))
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
        let mut clauses = Vec::with_capacity(2);
        let mut predicates = Vec::with_capacity(2);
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
            clauses.push(self.compare(function, value)?);
            predicates.push(binary(column, op, value));
        }
        let predicate = match (low, high) {
            (Bound::Included(low), Bound::Included(high)) => Expr::Between(Between::new(
                Box::new(column_expr(column)),
                false,
                Box::new(Expr::Literal(low.clone(), None)),
                Box::new(Expr::Literal(high.clone(), None)),
            )),
            _ => predicates.into_iter().reduce(Expr::and)?,
        };
        self.plan(column, clauses, predicate)
    }

    fn visit_in_list(&self, column: &str, in_list: &[ScalarValue]) -> Option<IndexedExpression> {
        if in_list.is_empty() || in_list.iter().any(ScalarValue::is_null) {
            return None;
        }
        let values = ScalarValue::iter_to_array(in_list.iter().map(stored_type)).ok()?;
        let predicate = Expr::InList(InList::new(
            Box::new(column_expr(column)),
            in_list
                .iter()
                .map(|value| Expr::Literal(value.clone(), None))
                .collect(),
            false,
        ));
        self.plan(column, vec![self.clause(function::IN, values)?], predicate)
    }

    fn visit_is_bool(&self, column: &str, value: bool) -> Option<IndexedExpression> {
        self.visit_comparison(column, &ScalarValue::Boolean(Some(value)), &Operator::Eq)
    }

    fn visit_is_null(&self, column: &str) -> Option<IndexedExpression> {
        let clause = Clause {
            function: function::IS_NULL.to_string(),
            key_arg: 0,
            args: vec![],
        };
        let predicate = Expr::IsNull(Box::new(column_expr(column)));
        self.plan(column, vec![clause], predicate)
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
        let clause = self.compare(function, value)?;
        self.plan(column, vec![clause], binary(column, op, value))
    }

    fn visit_scalar_function(
        &self,
        column: &str,
        _data_type: &DataType,
        func: &ScalarUDF,
        args: &[Expr],
    ) -> Option<IndexedExpression> {
        let mut key_arg = None;
        let mut literals = Vec::with_capacity(args.len());
        for (position, arg) in args.iter().enumerate() {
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
                    literals.push(Literal {
                        field,
                        value: value.to_array().ok()?,
                    });
                }
                _ if key_arg.is_none() => key_arg = Some(position),
                _ => return None,
            }
        }
        let clause = Clause {
            function: func.name().to_string(),
            key_arg: key_arg?,
            args: literals,
        };
        let predicate = Expr::ScalarFunction(ScalarFunction::new_udf(
            Arc::new(func.clone()),
            args.to_vec(),
        ));
        self.plan(column, vec![clause], predicate)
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
        let operators = resolved.query()?.operators(meta).map_err(plugin_error)?;
        if operators.iter().all(|operator| {
            matches!(
                operator.function.as_str(),
                function::BM25 | function::L2 | function::COSINE | function::DOT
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
        plan_segment(self.plugin.as_ref(), &self.meta, &query.clauses)?.ok_or_else(|| {
            Error::internal(format!(
                "index plugin '{name}' declined a query it had agreed to answer: {}",
                query.predicate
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
