// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Physical optimizer rule that late-materializes the non-sort columns of a
//! top-k (`ORDER BY ... LIMIT k`) over a single [`FilteredReadExec`].
//!
//! ```text
//!   [SortPreservingMergeExec]             ProjectionExec (original column order)
//!     SortExec(TopK)                        TakeExec (every other column)
//!       [pass-through]*          ==>          [SortPreservingMergeExec]
//!         FilteredReadExec                      SortExec(TopK)
//!                                                 [pass-through]*
//!                                                   FilteredReadExec (sort keys + _rowid)
//! ```
//!
//! A `TableProvider::scan` carries no ordering, so a DataFusion-planned top-k
//! otherwise reads every projected column for every matching row and then
//! discards all but `k` of them. [`Scanner::order_by`](crate::dataset::scanner::Scanner::order_by)
//! makes the same split when it plans the sort itself; this rule does it for
//! plans built elsewhere, such as SQL over [`LanceTableProvider`](crate::datafusion::LanceTableProvider).
//!
//! A pass-through node is one the rule can rebuild over the narrowed read
//! without changing any value the take later fetches:
//!
//! - a [`ProjectionExec`] that selects or renames columns;
//! - a deterministic [`FilterExec`], whose predicate columns stay in the read;
//! - a [`RepartitionExec`] that does not hash (hash partitioning holds column
//!   indices into the wide schema);
//! - a [`CoalescePartitionsExec`] or [`CooperativeExec`];
//! - a custom node the caller certifies with
//!   [`TopKLateMaterialization::with_pass_through`], such as one a
//!   `TableProvider` wraps around the scan. A certified node that rewrites
//!   schema metadata is applied again above the take, since [`TakeExec`] emits
//!   the dataset's metadata. The rule declines if that node may reorder rows.
//!
//! A [`TakeExec`] or row-stream [`FilteredReadExec`] in the chain (the
//! scanner's own late materialization behind a filter) is dropped: the take
//! above the sort fetches its columns instead.
//! Row-stream reads with a physical row selection or fragment scope prevent the
//! rewrite, since dropping them would remove a restriction that must apply before sorting.
//!
//! Rebuilding the read and fetching deferred columns can replace the planner's
//! field metadata with the dataset's storage metadata. Projections under the new
//! sort and above the take restore the original field metadata, which sort
//! expressions can inspect.

use std::collections::HashSet;
use std::fmt::{Debug, Formatter};
use std::sync::Arc;

use arrow_schema::{Fields, Schema as ArrowSchema};
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::config::ConfigOptions;
use datafusion::error::Result as DFResult;
use datafusion::physical_expr_common::physical_expr::is_volatile;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::coop::CooperativeExec;
use datafusion::physical_plan::execution_plan::CardinalityEffect;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::replace_children_if_necessary;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::{ExecutionPlan, Partitioning};
use datafusion_physical_expr::expressions::{Column, DynamicFilterPhysicalExpr};
use datafusion_physical_expr::utils::{collect_columns, reassign_expr_columns};
use datafusion_physical_expr::{
    DynamicFilterTracking, LexOrdering, PhysicalExpr, PhysicalSortExpr,
};
use lance_core::datatypes::OnMissing;
use lance_core::{ROW_ADDR, ROW_ID};
use lance_select::RowSetOps;

use super::filtered_read::FilteredReadExec;
use super::{TakeExec, with_field_metadata};

/// Decides whether a read may be narrowed. Returning `false` leaves the top-k
/// over that read unchanged.
pub type ReadEligibility = Arc<dyn Fn(&FilteredReadExec, &ConfigOptions) -> bool + Send + Sync>;

/// Decides whether a custom node may be walked through. See
/// [`TopKLateMaterialization::with_pass_through`].
pub type PassThrough = Arc<dyn Fn(&dyn ExecutionPlan) -> bool + Send + Sync>;

/// Defer every non-sort column of a top-k over a Lance read to a take of the
/// surviving rows. See the module docs.
///
/// ```
/// # use std::sync::Arc;
/// # use datafusion::execution::SessionStateBuilder;
/// # use lance::io::exec::topk_late_materialization::TopKLateMaterialization;
/// let state = SessionStateBuilder::new()
///     .with_default_features()
///     .with_physical_optimizer_rule(Arc::new(TopKLateMaterialization::new()))
///     .build();
/// ```
#[derive(Clone, Default)]
pub struct TopKLateMaterialization {
    /// `None`: every read qualifies.
    read_eligibility: Option<ReadEligibility>,
    /// `None`: only the built-in pass-through nodes.
    pass_through: Option<PassThrough>,
}

impl Debug for TopKLateMaterialization {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TopKLateMaterialization")
            .field("read_eligibility", &self.read_eligibility.is_some())
            .field("pass_through", &self.pass_through.is_some())
            .finish()
    }
}

impl TopKLateMaterialization {
    pub fn new() -> Self {
        Self::default()
    }

    /// Only narrow reads for which `eligibility` returns `true`, for callers
    /// that know a read cannot be served by a take (for example, one unioned
    /// with rows that have no row id).
    pub fn with_read_eligibility(
        mut self,
        eligibility: impl Fn(&FilteredReadExec, &ConfigOptions) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.read_eligibility = Some(Arc::new(eligibility));
        self
    }

    /// Also walk through custom nodes for which `pass_through` returns `true`.
    /// Such a node must keep every row, column, and value of its single input
    /// (it may rewrite schema metadata), and must hold no column indices, as
    /// it is rebuilt over the narrowed read with `with_new_children`. It must
    /// also report [`CardinalityEffect::Equal`] and no fetch, or the rule
    /// declines. A node that rewrites schema metadata is applied again above
    /// the take, so it must also keep its input's row order and report that in
    /// [`ExecutionPlan::maintains_input_order`], or the rule declines.
    pub fn with_pass_through(
        mut self,
        pass_through: impl Fn(&dyn ExecutionPlan) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.pass_through = Some(Arc::new(pass_through));
        self
    }

    /// `Ok(None)`: not a top-k. `Err`: a top-k this rule declines, and why.
    fn rewrite(
        &self,
        node: &Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>, String> {
        let (merge, sort) = if let Some(merge) = node.downcast_ref::<SortPreservingMergeExec>() {
            match merge.input().downcast_ref::<SortExec>() {
                Some(sort) if merge.fetch().is_some() && sort.preserve_partitioning() => {
                    (Some(merge), sort)
                }
                _ => return Ok(None),
            }
        } else if let Some(sort) = node.downcast_ref::<SortExec>() {
            if sort.preserve_partitioning() {
                // The merge above it is the top-k root.
                return Ok(None);
            }
            (None, sort)
        } else {
            return Ok(None);
        };
        let Some(fetch) = sort.fetch() else {
            return Ok(None);
        };

        let mut chain = Vec::new();
        let mut dropped_takes = Vec::new();
        let mut augmented_fields = HashSet::new();
        let mut output_blob_handling = None;
        let mut current = sort.input().clone();
        loop {
            if let Some(read) = current.downcast_ref::<FilteredReadExec>() {
                if read.row_stream_input().is_none() {
                    break;
                }
                if read.options().physical_row_addr_prefilter.is_some()
                    || read.options().fragments.is_some()
                {
                    return Err("row-stream read has a row selection".into());
                }
                // Row-stream reads take every input row: their constructor
                // rejects filters, scan ranges, and deleted rows, and the
                // guard above excludes physical row selections and fragment scopes.
                record_augmented_fields(&current, &mut augmented_fields);
                // The scan can use descriptors for filtering while this take produces
                // payload bytes. Keep the outermost take's requested representation.
                output_blob_handling
                    .get_or_insert_with(|| read.options().projection.blob_handling.clone());
                dropped_takes.push(read.dataset().clone());
            } else if let Some(take) = current.downcast_ref::<TakeExec>() {
                record_augmented_fields(&current, &mut augmented_fields);
                dropped_takes.push(take.dataset().clone());
            } else {
                self.check_pass_through(&current)?;
                if let Some(projection) = current.downcast_ref::<ProjectionExec>() {
                    for projected in projection.expr() {
                        if augmented_fields.contains(&projected.alias)
                            && projected
                                .expr
                                .downcast_ref::<Column>()
                                .is_some_and(|column| column.name() != projected.alias)
                        {
                            return Err("a take adds fields to a renamed input column".into());
                        }
                    }
                }
                chain.push(current.clone());
            }
            let [child] = &current.children()[..] else {
                return Err(format!(
                    "{} does not have exactly one child",
                    current.name()
                ));
            };
            current = (*child).clone();
        }
        let read = current
            .downcast_ref::<FilteredReadExec>()
            .ok_or("the loop exits on a FilteredReadExec")?;
        let dataset = read.dataset().clone();
        if dropped_takes.iter().any(|take| {
            take.uri() != dataset.uri() || take.manifest.version != dataset.manifest.version
        }) {
            return Err("a take in the chain reads a different dataset".into());
        }
        if read.options().with_deleted_rows {
            // Deleted rows carry a null row id, which a take cannot follow.
            return Err("read includes deleted rows".into());
        }
        if let Some(eligibility) = &self.read_eligibility
            && !eligibility(read, config)
        {
            return Err("read is not eligible".into());
        }

        if max_rows(read).is_some_and(|rows| fetch >= rows) {
            // The sort drops nothing, so the take would re-read every row.
            return Err("the limit keeps every row".into());
        }

        let original = node.schema();
        let mut output_sources = original
            .fields()
            .iter()
            .map(|field| field.name().clone())
            .collect::<Vec<_>>();
        let mut read_columns = sort_column_names(sort.expr());
        if let Some(merge) = merge {
            read_columns.extend(sort_column_names(merge.expr()));
        }
        for node in &chain {
            if let Some(projection) = node.downcast_ref::<ProjectionExec>() {
                for name in read_columns.iter_mut().chain(&mut output_sources) {
                    if let Some(projected) =
                        projection.expr().iter().find(|expr| &expr.alias == name)
                        && let Some(column) = projected.expr.downcast_ref::<Column>()
                    {
                        *name = column.name().to_string();
                    }
                }
            } else if let Some(filter) = node.downcast_ref::<FilterExec>() {
                read_columns.extend(
                    collect_columns(filter.predicate())
                        .into_iter()
                        .map(|column| column.name().to_string()),
                );
            }
        }
        let has_aliases = original
            .fields()
            .iter()
            .zip(&output_sources)
            .any(|(field, source)| field.name() != source);
        let full = &read.options().projection;
        let source_schema = ArrowSchema::new(
            original
                .fields()
                .iter()
                .zip(&output_sources)
                .map(|(field, source)| field.as_ref().clone().with_name(source.clone()))
                .collect::<Vec<_>>(),
        );
        let wanted = dataset
            .empty_projection()
            .union_arrow_schema(&source_schema, OnMissing::Ignore)
            .map_err(|e| e.to_string())?
            .with_blob_handling(output_blob_handling.unwrap_or_else(|| full.blob_handling.clone()));
        let mut narrow = dataset
            .empty_projection()
            .union_columns(read_columns, OnMissing::Ignore)
            .map_err(|e| e.to_string())?
            .with_row_id();
        narrow.with_row_addr = full.with_row_addr;
        narrow.with_row_last_updated_at_version = full.with_row_last_updated_at_version;
        narrow.with_row_created_at_version = full.with_row_created_at_version;
        narrow.blob_handling = full.blob_handling.clone();
        let narrow_read = Arc::new(read.with_projection(narrow).map_err(|e| e.to_string())?);
        let build_input =
            |read_exec: Arc<dyn ExecutionPlan>| -> Result<Arc<dyn ExecutionPlan>, String> {
                let mut input = read_exec;
                for node in chain.iter().rev() {
                    input = rebuild(node, input)?;
                }
                with_field_metadata(input, &sort.input().schema()).map_err(|e| e.to_string())
            };
        let input = build_input(narrow_read.clone())?;

        let schema = input.schema();
        let new_sort_expr = rebind(sort.expr(), &schema)?;
        let mut new_sort = SortExec::new(new_sort_expr.clone(), input)
            .with_preserve_partitioning(sort.preserve_partitioning())
            .with_fetch(sort.fetch());
        let produced_dynamic_filter = |plan: &dyn ExecutionPlan| {
            plan.dynamic_expressions_produced()
                .into_iter()
                .find_map(|expr| {
                    (expr as Arc<dyn std::any::Any + Send + Sync>)
                        .downcast::<DynamicFilterPhysicalExpr>()
                        .ok()
                })
        };
        if let Some(old_df) = produced_dynamic_filter(sort)
            && let Some(old_id) = old_df.expression_id()
            && let Some(new_df) = produced_dynamic_filter(&new_sort)
            && let Some(rebound_read) = narrow_read
                .with_rebound_dynamic_filter(old_id, &new_df)
                .map_err(|e| e.to_string())?
        {
            let rebound_input = build_input(Arc::new(rebound_read))?;
            new_sort = SortExec::new(new_sort_expr, rebound_input)
                .with_preserve_partitioning(sort.preserve_partitioning())
                .with_fetch(sort.fetch())
                .with_dynamic_filter_expr(new_df)
                .map_err(|e| e.to_string())?;
        }
        let mut top: Arc<dyn ExecutionPlan> = Arc::new(new_sort);
        if let Some(merge) = merge {
            top = Arc::new(
                SortPreservingMergeExec::new(rebind(merge.expr(), &schema)?, top)
                    .with_fetch(merge.fetch()),
            );
        }

        if has_aliases {
            // The take fetches by dataset column name. Keep the surviving sort
            // columns under their source names until the final projection.
            let schema = top.schema();
            let mut seen = HashSet::new();
            let available = original
                .fields()
                .iter()
                .map(|field| field.name().as_str())
                .zip(output_sources.iter().map(String::as_str))
                .chain([(ROW_ID, ROW_ID)])
                .filter(|(name, source)| schema.index_of(name).is_ok() && seen.insert(*source));
            top = project(top, available)?;
        }
        let take = TakeExec::try_new(dataset, top, wanted)
            .map_err(|e| e.to_string())?
            .ok_or("the sort reads every output column")?;
        // Reapplied wrappers restore the schema's own metadata.
        let mut output = select_columns_from(Arc::new(take), original.fields(), &output_sources)?;
        for node in chain.iter().rev().filter(|node| rewrites_metadata(node)) {
            output = replace_children_if_necessary(node.clone(), vec![output])
                .map_err(|e| e.to_string())?;
        }
        if output.schema() != original {
            return Err(format!(
                "rewritten plan does not reproduce the original schema: expected {original:?}, got {:?}",
                output.schema()
            ));
        }
        Ok(Some(output))
    }

    /// `Ok` if [`rebuild`] can re-create `node` over the narrowed read.
    fn check_pass_through(&self, node: &Arc<dyn ExecutionPlan>) -> Result<(), String> {
        let decline = |why: &str| {
            Err(format!(
                "{} between the sort and the read {why}",
                node.name()
            ))
        };
        if node.fetch().is_some() {
            // `CoalescePartitionsExec` reports `Equal` even when a fetch caps its rows.
            return decline("has a fetch");
        }
        if let Some(projection) = node.downcast_ref::<ProjectionExec>() {
            let schema = projection.input().schema();
            let mut names = HashSet::new();
            let selects_columns = projection.expr().iter().all(|projected| {
                names.insert(&projected.alias)
                    && projected
                        .expr
                        .downcast_ref::<Column>()
                        .is_some_and(|column| {
                            schema
                                .index_of(column.name())
                                .is_ok_and(|index| index == column.index())
                                && (column.name() == projected.alias
                                    || (!matches!(column.name(), ROW_ID | ROW_ADDR)
                                        && !matches!(projected.alias.as_str(), ROW_ID | ROW_ADDR)))
                        })
            });
            return if selects_columns {
                Ok(())
            } else {
                decline("computes columns or has ambiguous aliases")
            };
        }
        if let Some(filter) = node.downcast_ref::<FilterExec>() {
            return if filter.projection().is_none()
                && !is_volatile(filter.predicate())
                && !DynamicFilterTracking::classify(filter.predicate()).contains_dynamic_filter()
            {
                Ok(())
            } else {
                decline("has a projected, volatile, or dynamic filter")
            };
        }
        if let Some(repartition) = node.downcast_ref::<RepartitionExec>() {
            return if matches!(repartition.partitioning(), Partitioning::Hash(..)) {
                decline("hash-partitions")
            } else {
                Ok(())
            };
        }
        if node.is::<CoalescePartitionsExec>() || node.is::<CooperativeExec>() {
            return Ok(());
        }
        // `Equal` cardinality and unchanged columns do not mean unchanged values.
        if !self
            .pass_through
            .as_ref()
            .is_some_and(|pass_through| pass_through(node.as_ref()))
        {
            return decline("is not a known pass-through node");
        }
        if !matches!(node.cardinality_effect(), CardinalityEffect::Equal) {
            return decline("may change the row count");
        }
        let [input] = &node.children()[..] else {
            return decline("does not have exactly one child");
        };
        if node.schema().fields() != input.schema().fields() {
            return decline("changes the columns");
        }
        // It is applied again above the take, where reordering would undo the sort.
        if rewrites_metadata(node) && node.maintains_input_order() != [true] {
            return decline("rewrites schema metadata and may reorder rows");
        }
        Ok(())
    }
}

/// A materializer can extend a projected struct with children from storage.
fn record_augmented_fields(node: &Arc<dyn ExecutionPlan>, names: &mut HashSet<String>) {
    let [child] = &node.children()[..] else {
        return;
    };
    let input = child.schema();
    for field in node.schema().fields() {
        if let Ok(before) = input.field_with_name(field.name())
            && before.data_type() != field.data_type()
        {
            names.insert(field.name().clone());
        }
    }
}

impl PhysicalOptimizerRule for TopKLateMaterialization {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        Ok(plan
            .transform_down(|node| match self.rewrite(&node, config) {
                Ok(Some(rewritten)) => {
                    Ok(Transformed::new(rewritten, true, TreeNodeRecursion::Jump))
                }
                Ok(None) => Ok(Transformed::no(node)),
                Err(reason) => {
                    log::debug!("Skipping topk_late_materialization: {reason}");
                    Ok(Transformed::no(node))
                }
            })?
            .data)
    }

    fn name(&self) -> &str {
        "topk_late_materialization"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

fn rewrites_metadata(node: &Arc<dyn ExecutionPlan>) -> bool {
    !node.is::<ProjectionExec>()
        && !node.is::<RepartitionExec>()
        && !node.is::<CoalescePartitionsExec>()
        && !node.is::<CooperativeExec>()
        && node
            .children()
            .first()
            .is_some_and(|input| input.schema().metadata() != node.schema().metadata())
}

/// `node` over the narrowed `input`.
fn rebuild(
    node: &Arc<dyn ExecutionPlan>,
    input: Arc<dyn ExecutionPlan>,
) -> Result<Arc<dyn ExecutionPlan>, String> {
    if let Some(projection) = node.downcast_ref::<ProjectionExec>() {
        // Keep the original order where possible. Narrowing can move sort columns
        // below a dropped take, so an earlier projection must also carry those
        // newly available columns through to the sort.
        let schema = input.schema();
        let mut kept = projection
            .expr()
            .iter()
            .filter_map(|projected| {
                let column = projected.expr.downcast_ref::<Column>()?;
                (column.name() != ROW_ID && schema.index_of(column.name()).is_ok())
                    .then_some((column.name(), projected.alias.as_str()))
            })
            .chain([(ROW_ID, ROW_ID)])
            .collect::<Vec<_>>();
        for field in schema.fields() {
            // An alias may reuse this name for a deferred column. Passing the
            // input column through under it would return the wrong values.
            let is_alias = projection
                .expr()
                .iter()
                .any(|projected| projected.alias == *field.name());
            if !is_alias && field.name() != ROW_ID {
                kept.push((field.name(), field.name()));
            }
        }
        return project(input, kept);
    }
    if let Some(filter) = node.downcast_ref::<FilterExec>() {
        // Predicates such as arrow_metadata read field metadata from their input.
        let original = filter.input().schema();
        let input = with_field_metadata(input, &original).map_err(|e| e.to_string())?;
        let narrowed = input.schema();
        for column in collect_columns(filter.predicate()) {
            let before = original.fields().get(column.index());
            let after = narrowed.field_with_name(column.name()).ok();
            // Reading a whole struct in place of a partial projection can
            // change predicates that inspect the input type, even if the
            // column is dropped before the sort.
            if before.map(AsRef::as_ref) != after {
                return Err(format!("narrowing changes filter column {}", column.name()));
            }
        }
        let predicate = reassign_expr_columns(filter.predicate().clone(), &narrowed)
            .map_err(|e| e.to_string())?;
        let rebuilt = FilterExec::try_new(predicate, input)
            .and_then(|rebuilt| rebuilt.with_default_selectivity(filter.default_selectivity()))
            .and_then(|rebuilt| rebuilt.with_batch_size(filter.batch_size()))
            .map_err(|e| e.to_string())?;
        return Ok(Arc::new(rebuilt));
    }
    replace_children_if_necessary(node.clone(), vec![input]).map_err(|e| e.to_string())
}

/// Select and rename columns from the input.
fn project<'a>(
    input: Arc<dyn ExecutionPlan>,
    columns: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> Result<Arc<dyn ExecutionPlan>, String> {
    let schema = input.schema();
    let columns = columns
        .into_iter()
        .map(|(name, alias)| {
            let index = schema.index_of(name).map_err(|e| e.to_string())?;
            Ok((
                Arc::new(Column::new(name, index)) as Arc<dyn PhysicalExpr>,
                alias.to_string(),
            ))
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(Arc::new(
        ProjectionExec::try_new(columns, input).map_err(|e| e.to_string())?,
    ))
}

fn select_columns_from(
    input: Arc<dyn ExecutionPlan>,
    fields: &Fields,
    sources: &[String],
) -> Result<Arc<dyn ExecutionPlan>, String> {
    let schema = input.schema();
    let columns = fields
        .iter()
        .zip(sources)
        .map(|(field, source)| {
            let index = schema.index_of(source).map_err(|e| e.to_string())?;
            Ok((
                Arc::new(Column::new(source, index)) as Arc<dyn PhysicalExpr>,
                field.name().clone(),
            ))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let projected_schema =
        ArrowSchema::new_with_metadata(fields.clone(), schema.metadata().clone());
    Ok(Arc::new(
        ProjectionExec::try_new_with_schema_metadata(columns, input, &projected_schema)
            .map_err(|e| e.to_string())?,
    ))
}

fn sort_column_names(ordering: &LexOrdering) -> Vec<String> {
    ordering
        .iter()
        .flat_map(|sort| collect_columns(&sort.expr))
        .map(|column| column.name().to_string())
        .collect::<HashSet<_>>()
        .into_iter()
        .collect()
}

/// `ordering` with each column re-resolved by name against `schema`.
fn rebind(ordering: &LexOrdering, schema: &ArrowSchema) -> Result<LexOrdering, String> {
    let exprs = ordering
        .iter()
        .map(|sort| {
            let expr =
                reassign_expr_columns(sort.expr.clone(), schema).map_err(|e| e.to_string())?;
            Ok(PhysicalSortExpr::new(expr, sort.options))
        })
        .collect::<Result<Vec<_>, String>>()?;
    LexOrdering::new(exprs).ok_or_else(|| "empty ordering".into())
}

/// An upper bound on the rows `read` can produce: the rows its precomputed plan
/// selects, else the live rows of its fragments.
fn max_rows(read: &FilteredReadExec) -> Option<usize> {
    if let Some(rows) = read.plan().and_then(|plan| plan.rows.len()) {
        return Some(rows as usize);
    }
    read.options()
        .fragments
        .as_deref()
        .map(Vec::as_slice)
        .unwrap_or_else(|| read.dataset().fragments().as_slice())
        .iter()
        .map(|fragment| fragment.num_rows().or(fragment.physical_rows))
        .sum()
}

#[cfg(test)]
mod tests {
    use arrow_array::cast::AsArray;
    use arrow_array::{
        ArrayRef, Int32Array, RecordBatch, RecordBatchIterator, StringArray, StructArray,
    };
    use arrow_buffer::NullBuffer;
    use arrow_schema::{DataType, Field, SortOptions};
    use datafusion::common::DFSchema;
    use datafusion::execution::TaskContext;
    use datafusion::logical_expr::when;
    use datafusion::physical_plan::collect;
    use datafusion::physical_plan::execution_plan::reset_plan_states;
    use datafusion::prelude::{SessionContext, col as logical_col, lit};
    use datafusion_functions::core::expr_fn::{arrow_metadata, arrow_typeof};
    use datafusion_physical_expr::expressions::{col, is_null};
    use rstest::rstest;

    use super::*;
    use crate::Dataset;
    use crate::dataset::WriteParams;
    use crate::io::exec::filtered_read::FilteredReadOptions;

    #[cfg(feature = "substrait")]
    use crate::io::exec::filtered_read_proto::{
        filtered_read_exec_from_proto, filtered_read_exec_to_proto,
    };
    #[cfg(feature = "substrait")]
    use lance_select::RowAddrTreeMap;

    /// `wide` and `other` are functions of `key`, so a take that fetched the
    /// wrong rows shows up as a mismatch against the unrewritten plan. With
    /// `has_deletions`, the top row (`key = 9`) and one mid row are deleted, so row
    /// ids have gaps and the answer changes.
    async fn dataset(has_stable_row_ids: bool, has_deletions: bool) -> Arc<Dataset> {
        let batch = arrow_array::record_batch!(
            ("key", Int32, [5, 3, 8, 1, 9, 2, 7, 4, 6, 0]),
            (
                "wide",
                Utf8,
                ["f", "d", "i", "b", "j", "c", "h", "e", "g", "a"]
            ),
            ("other", Int32, [50, 30, 80, 10, 90, 20, 70, 40, 60, 0])
        )
        .unwrap();
        let params = WriteParams {
            max_rows_per_file: 3,
            enable_stable_row_ids: has_stable_row_ids,
            ..Default::default()
        };
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(params),
        )
        .await
        .unwrap();
        if has_deletions {
            dataset.delete("key = 9 OR key = 7").await.unwrap();
        }
        Arc::new(dataset)
    }

    fn read(dataset: &Arc<Dataset>, is_filtered: bool, columns: &[&str]) -> Arc<dyn ExecutionPlan> {
        let mut options = FilteredReadOptions::basic_full_read(dataset).with_projection(
            dataset
                .empty_projection()
                .union_columns(columns, OnMissing::Error)
                .unwrap(),
        );
        if is_filtered {
            options = options
                .with_filter(None, Some(logical_col("other").gt(lit(20))))
                .unwrap();
        }
        Arc::new(FilteredReadExec::try_new(dataset.clone(), options, None).unwrap())
    }

    /// `ORDER BY key DESC LIMIT 3`, planned the way DataFusion plans it: a
    /// per-partition top-k under a merge, or one top-k over coalesced input.
    fn top_k(input: Arc<dyn ExecutionPlan>, is_partitioned: bool) -> Arc<dyn ExecutionPlan> {
        let ordering = LexOrdering::new([PhysicalSortExpr::new(
            col("key", &input.schema()).unwrap(),
            SortOptions {
                descending: true,
                nulls_first: false,
            },
        )])
        .unwrap();
        top_k_by(input, ordering, is_partitioned)
    }

    /// `ORDER BY ordering LIMIT 3`, planned as [`top_k`] plans it.
    fn top_k_by(
        input: Arc<dyn ExecutionPlan>,
        ordering: LexOrdering,
        is_partitioned: bool,
    ) -> Arc<dyn ExecutionPlan> {
        if is_partitioned {
            let input = Arc::new(
                RepartitionExec::try_new(input, Partitioning::RoundRobinBatch(4)).unwrap(),
            );
            let sort = SortExec::new(ordering.clone(), input)
                .with_preserve_partitioning(true)
                .with_fetch(Some(3));
            Arc::new(SortPreservingMergeExec::new(ordering, Arc::new(sort)).with_fetch(Some(3)))
        } else {
            let input = Arc::new(CoalescePartitionsExec::new(input));
            Arc::new(SortExec::new(ordering, input).with_fetch(Some(3)))
        }
    }

    /// Select fields by name and use the supplied field metadata.
    fn select_columns(
        input: Arc<dyn ExecutionPlan>,
        fields: &Fields,
    ) -> Result<Arc<dyn ExecutionPlan>, String> {
        let sources = fields
            .iter()
            .map(|field| field.name().clone())
            .collect::<Vec<_>>();
        select_columns_from(input, fields, &sources)
    }

    /// `SELECT names FROM input`.
    fn select(input: Arc<dyn ExecutionPlan>, names: &[&str]) -> Arc<dyn ExecutionPlan> {
        let schema = input.schema();
        let indices = names
            .iter()
            .map(|name| schema.index_of(name).unwrap())
            .collect::<Vec<_>>();
        select_columns(input, schema.project(&indices).unwrap().fields()).unwrap()
    }

    fn optimize(
        rule: &TopKLateMaterialization,
        plan: &Arc<dyn ExecutionPlan>,
    ) -> Arc<dyn ExecutionPlan> {
        rule.optimize(plan.clone(), &ConfigOptions::default())
            .unwrap()
    }

    async fn run(plan: Arc<dyn ExecutionPlan>) -> RecordBatch {
        let schema = plan.schema();
        let batches = collect(plan, Arc::new(TaskContext::default()))
            .await
            .unwrap();
        arrow_select::concat::concat_batches(&schema, &batches).unwrap()
    }

    fn reads(plan: &Arc<dyn ExecutionPlan>) -> Vec<Vec<String>> {
        let mut reads = Vec::new();
        plan.apply(|node| {
            if node.is::<FilteredReadExec>() {
                reads.push(
                    node.schema()
                        .fields()
                        .iter()
                        .map(|f| f.name().clone())
                        .collect(),
                );
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
        reads
    }

    #[rstest]
    #[tokio::test]
    async fn reads_sort_keys_and_takes_the_rest(
        #[values(true, false)] is_partitioned: bool,
        #[values(true, false)] is_filtered: bool,
        #[values(true, false)] is_projected: bool,
        #[values(true, false)] has_stable_row_ids: bool,
        #[values(true, false)] has_deletions: bool,
    ) {
        let dataset = dataset(has_stable_row_ids, has_deletions).await;
        let mut scan = read(&dataset, is_filtered, &["key", "wide", "other"]);
        if is_projected {
            // `SELECT wide, key`: reordered, and `other` dropped.
            scan = select(scan, &["wide", "key"]);
        }
        let plan = top_k(scan, is_partitioned);

        let rewritten = optimize(&TopKLateMaterialization::new(), &plan);

        assert_eq!(reads(&rewritten), [["key", "_rowid"]]);
        assert_eq!(rewritten.schema(), plan.schema());
        let expected = run(plan).await;
        assert_eq!(expected.num_rows(), 3);
        assert_eq!(run(rewritten).await, expected);
    }

    #[tokio::test]
    async fn retains_caller_width_for_the_sort_key() {
        use lance_core::utils::tempfile::TempStrDir;
        use lance_file::version::LanceFileVersion;

        use crate::dataset::builder::DatasetBuilder;
        use crate::dataset::scanner::DecodedColumnWidths;
        use crate::session::Session;

        const WIDTH: u64 = 128 * 1024;
        let dir = TempStrDir::default();
        let batch = arrow_array::record_batch!(
            ("id", Int32, [0, 1, 2, 3]),
            ("value", Utf8, ["d", "c", "b", "a"])
        )
        .unwrap();
        Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            dir.as_str(),
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let session = Arc::new(Session::default().with_read_memory_limit(16 * 1024 * 1024));
        let dataset = Arc::new(
            DatasetBuilder::from_uri(format!("file-object-store://{dir}"))
                .with_session(session.clone())
                .load()
                .await
                .unwrap(),
        );
        let mut widths = DecodedColumnWidths::default();
        widths
            .insert(dataset.schema().field("value").unwrap(), WIDTH as f64)
            .unwrap();
        let read = Arc::new(
            FilteredReadExec::try_new(
                dataset.clone(),
                FilteredReadOptions::basic_full_read(&dataset),
                None,
            )
            .unwrap()
            .with_decoded_column_widths(widths),
        );
        let ordering = LexOrdering::new([PhysicalSortExpr::new(
            col("value", &read.schema()).unwrap(),
            SortOptions::default(),
        )])
        .unwrap();
        let plan: Arc<dyn ExecutionPlan> =
            Arc::new(SortExec::new(ordering, read).with_fetch(Some(1)));
        let rewritten = optimize(&TopKLateMaterialization::new(), &plan);

        assert_eq!(reads(&rewritten), [["value", "_rowid"]]);
        let result = run(rewritten).await;
        assert_eq!(result.num_rows(), 1);
        assert_eq!(
            result["id"]
                .as_primitive::<arrow_array::types::Int32Type>()
                .value(0),
            3
        );
        assert_eq!(result["value"].as_string::<i32>().value(0), "a");
        let budget = session.read_budget().unwrap().stats();
        assert!(budget.peak_reserved_bytes >= WIDTH, "{budget:?}");
    }

    #[rstest]
    #[tokio::test]
    async fn preserves_aliases_and_filter_columns(#[values(false, true)] is_partitioned: bool) {
        let dataset = dataset(true, true).await;
        let input = read(&dataset, false, &["key", "wide", "other"]);
        // Shadow a dataset column with an alias. The take must fetch the
        // deferred string from `wide`, even though the sort output is `wide`.
        let input = project(
            input,
            [("key", "wide"), ("wide", "payload"), ("other", "other")],
        )
        .unwrap();
        let fields = Fields::from(
            input
                .schema()
                .fields()
                .iter()
                .map(|field| {
                    if field.name() == "other" {
                        Arc::new(field.as_ref().clone().with_metadata(
                            std::collections::HashMap::from([(
                                "scope".to_string(),
                                "query".to_string(),
                            )]),
                        ))
                    } else {
                        field.clone()
                    }
                })
                .collect::<Vec<_>>(),
        );
        let input = select_columns(input, &fields).unwrap();
        let schema: DFSchema = input.schema().as_ref().clone().try_into().unwrap();
        let predicate = SessionContext::new()
            .create_physical_expr(
                logical_col("other")
                    .lt(lit(80))
                    .and(arrow_metadata(vec![logical_col("other"), lit("scope")]).eq(lit("query"))),
                &schema,
            )
            .unwrap();
        let input = Arc::new(FilterExec::try_new(predicate, input).unwrap());
        let input = select(input, &["payload", "wide"]);
        let ordering = LexOrdering::new([PhysicalSortExpr::new(
            col("wide", &input.schema()).unwrap(),
            SortOptions {
                descending: true,
                nulls_first: false,
            },
        )])
        .unwrap();
        let plan = top_k_by(input, ordering, is_partitioned);
        let rewritten = optimize(&TopKLateMaterialization::new(), &plan);
        assert_eq!(reads(&rewritten), [["key", "other", ROW_ID]]);
        assert_eq!(rewritten.schema(), plan.schema());
        let expected = run(plan).await;
        let keys: ArrayRef = Arc::new(Int32Array::from(vec![6, 5, 4]));
        assert_eq!(&expected["wide"], &keys);
        assert_eq!(run(rewritten).await, expected);
    }

    /// `other AS key` reuses the name of the sort key's source column. The
    /// deferred output must come from `other`, not from the narrowed `key`.
    #[rstest]
    #[case::renamed_sort_key("rank")]
    #[case::swapped_names("other")]
    #[tokio::test]
    async fn takes_an_alias_that_reuses_the_sort_key_name(
        #[case] sort_alias: &str,
        #[values(false, true)] is_partitioned: bool,
    ) {
        let dataset = dataset(true, true).await;
        let input = read(&dataset, false, &["key", "wide", "other"]);
        // Without `wide` there would be nothing left to take, so the rule would
        // decline instead of returning the wrong column.
        let input = project(
            input,
            [("key", sort_alias), ("other", "key"), ("wide", "wide")],
        )
        .unwrap();
        let ordering = LexOrdering::new([PhysicalSortExpr::new(
            col(sort_alias, &input.schema()).unwrap(),
            SortOptions::default(),
        )])
        .unwrap();
        let plan = top_k_by(input, ordering, is_partitioned);

        let rewritten = optimize(&TopKLateMaterialization::new(), &plan);

        assert_eq!(reads(&rewritten), [["key", ROW_ID]]);
        assert_eq!(rewritten.schema(), plan.schema());
        let expected = run(plan).await;
        let others: ArrayRef = Arc::new(Int32Array::from(vec![0, 10, 20]));
        assert_eq!(&expected["key"], &others);
        assert_eq!(run(rewritten).await, expected);
    }

    #[rstest]
    #[tokio::test]
    async fn preserves_explicit_take_row_addresses(
        #[values(false, true)] is_partitioned: bool,
        #[values(false, true)] is_row_stream: bool,
    ) {
        let batch = arrow_array::record_batch!(
            ("key", Int32, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
            ("target", UInt64, [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]),
            (
                "wide",
                Utf8,
                ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]
            )
        )
        .unwrap();
        let dataset = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
                "memory://",
                None,
            )
            .await
            .unwrap(),
        );
        let input = read(&dataset, false, &["key", "target"]);
        let input = project(input, [("key", "key"), ("target", ROW_ADDR)]).unwrap();
        let wanted = dataset
            .empty_projection()
            .union_columns(["wide"], OnMissing::Error)
            .unwrap();
        let materialized: Arc<dyn ExecutionPlan> = if is_row_stream {
            Arc::new(
                FilteredReadExec::try_new(
                    dataset.clone(),
                    FilteredReadOptions::new(wanted),
                    Some(input),
                )
                .unwrap(),
            )
        } else {
            Arc::new(
                TakeExec::try_new(dataset.clone(), input, wanted)
                    .unwrap()
                    .unwrap(),
            )
        };
        let plan = top_k(materialized, is_partitioned);
        let rewritten = optimize(&TopKLateMaterialization::new(), &plan);
        assert!(Arc::ptr_eq(&rewritten, &plan));
        let expected = run(plan).await;
        let payload: ArrayRef = Arc::new(StringArray::from(vec!["a", "b", "c"]));
        assert_eq!(&expected["wide"], &payload);
    }

    #[rstest]
    #[tokio::test]
    async fn preserves_struct_fields_added_by_take(#[values(false, true)] is_partitioned: bool) {
        let fields = Fields::from(vec![
            Field::new("x", DataType::Int32, true),
            Field::new("y", DataType::Int32, true),
        ]);
        let make_struct = |offset| {
            Arc::new(StructArray::new(
                fields.clone(),
                vec![
                    Arc::new(Int32Array::from_iter_values((0..10).map(|i| i + offset))),
                    Arc::new(Int32Array::from_iter_values(
                        (0..10).map(|i| i + offset + 10),
                    )),
                ],
                None,
            )) as ArrayRef
        };
        let batch = RecordBatch::try_from_iter([
            (
                "key",
                Arc::new(Int32Array::from_iter_values(0..10)) as ArrayRef,
            ),
            ("s", make_struct(100)),
            ("t", make_struct(200)),
        ])
        .unwrap();
        let dataset = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
                "memory://",
                None,
            )
            .await
            .unwrap(),
        );
        let options = FilteredReadOptions::basic_full_read(&dataset).with_projection(
            dataset
                .empty_projection()
                .union_columns(["key", "s.y"], OnMissing::Error)
                .unwrap()
                .with_row_id(),
        );
        let input: Arc<dyn ExecutionPlan> =
            Arc::new(FilteredReadExec::try_new(dataset.clone(), options, None).unwrap());
        let input = project(input, [("key", "key"), ("s", "t"), (ROW_ID, ROW_ID)]).unwrap();
        let wanted = dataset
            .empty_projection()
            .union_columns(["t.x"], OnMissing::Error)
            .unwrap();
        let input = Arc::new(TakeExec::try_new(dataset, input, wanted).unwrap().unwrap());
        let plan = top_k(input, is_partitioned);
        let rewritten = optimize(&TopKLateMaterialization::new(), &plan);
        assert!(Arc::ptr_eq(&rewritten, &plan));
        let expected = run(plan).await;
        let expected_x: ArrayRef = Arc::new(Int32Array::from(vec![209, 208, 207]));
        assert_eq!(
            expected["t"].as_struct().column_by_name("x").unwrap(),
            &expected_x
        );
    }

    /// A take in the chain is the scanner's own late materialization of the
    /// filter; the rule drops it and takes those columns after the sort.
    #[tokio::test]
    async fn drops_a_take_under_the_sort() {
        let dataset = dataset(false, false).await;
        let options = FilteredReadOptions::basic_full_read(&dataset)
            .with_projection(
                dataset
                    .empty_projection()
                    .union_columns(["key", "other"], OnMissing::Error)
                    .unwrap()
                    .with_row_id(),
            )
            .with_filter(None, Some(logical_col("other").gt(lit(20))))
            .unwrap();
        let narrow: Arc<dyn ExecutionPlan> =
            Arc::new(FilteredReadExec::try_new(dataset.clone(), options, None).unwrap());
        let wide = dataset
            .empty_projection()
            .union_columns(["key", "wide", "other"], OnMissing::Error)
            .unwrap();
        let take = TakeExec::try_new(dataset.clone(), narrow, wide)
            .unwrap()
            .unwrap();
        let scan = select(Arc::new(take), &["key", "wide", "other"]);
        let plan = top_k(scan, true);

        let rewritten = optimize(&TopKLateMaterialization::new(), &plan);

        assert_eq!(reads(&rewritten), [["key", "_rowid"]]);
        let mut takes = 0;
        rewritten
            .apply(|node| {
                takes += usize::from(node.is::<TakeExec>());
                Ok(TreeNodeRecursion::Continue)
            })
            .unwrap();
        assert_eq!(takes, 1);
        assert_eq!(run(rewritten).await, run(plan).await);
    }

    #[rstest]
    #[case::single(Some(vec![0]), &[8, 5, 3])]
    #[case::multiple(Some(vec![0, 2]), &[8, 7, 6])]
    #[case::empty(Some(vec![]), &[])]
    #[case::unscoped(None, &[9, 8, 7])]
    #[tokio::test]
    async fn preserves_row_stream_fragment_scope(
        #[case] fragment_indices: Option<Vec<usize>>,
        #[case] expected_keys: &[i32],
        #[values(false, true)] has_stable_row_ids: bool,
        #[values(false, true)] is_partitioned: bool,
    ) {
        let dataset = dataset(has_stable_row_ids, false).await;
        let projection = dataset
            .empty_projection()
            .union_columns(["key"], OnMissing::Error)
            .unwrap()
            .with_row_id();
        let source: Arc<dyn ExecutionPlan> = Arc::new(
            FilteredReadExec::try_new(dataset.clone(), FilteredReadOptions::new(projection), None)
                .unwrap(),
        );
        let projection = dataset
            .empty_projection()
            .union_columns(["key", "wide", "other"], OnMissing::Error)
            .unwrap();
        let mut options = FilteredReadOptions::new(projection);
        let has_scope = fragment_indices.is_some();
        if let Some(indices) = fragment_indices {
            options = options.with_fragments(Arc::new(
                indices
                    .into_iter()
                    .map(|i| dataset.fragments()[i].clone())
                    .collect(),
            ));
        }
        let selected = FilteredReadExec::try_new(dataset, options, Some(source)).unwrap();
        let plan = top_k(Arc::new(selected), is_partitioned);
        let rewritten = optimize(&TopKLateMaterialization::new(), &plan);
        if !has_scope {
            assert!(!Arc::ptr_eq(&rewritten, &plan));
        }
        let expected = run(reset_plan_states(plan).unwrap()).await;
        assert_eq!(
            expected["key"]
                .as_primitive::<arrow_array::types::Int32Type>()
                .values()
                .as_ref(),
            expected_keys,
        );
        assert_eq!(run(reset_plan_states(rewritten).unwrap()).await, expected);
    }

    #[cfg(feature = "substrait")]
    #[rstest]
    #[tokio::test]
    async fn preserves_physical_row_stream_selection(
        #[values(false, true)] has_stable_row_ids: bool,
        #[values(false, true)] is_partitioned: bool,
    ) {
        let dataset = dataset(has_stable_row_ids, false).await;
        let source_options = FilteredReadOptions::basic_full_read(&dataset).with_projection(
            dataset
                .empty_projection()
                .union_columns(["key"], OnMissing::Error)
                .unwrap()
                .with_row_id(),
        );
        let source: Arc<dyn ExecutionPlan> =
            Arc::new(FilteredReadExec::try_new(dataset.clone(), source_options, None).unwrap());
        let options = FilteredReadOptions::basic_full_read(&dataset).with_projection(
            dataset
                .empty_projection()
                .union_columns(["key", "wide", "other"], OnMissing::Error)
                .unwrap(),
        );
        let state = SessionContext::new().state();
        let exec = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
        let mut proto = filtered_read_exec_to_proto(&exec, &state).await.unwrap();
        // Only the intermediate read restricts the selection; its source reads
        // every fragment, as custom decoded plans are allowed to do.
        let mut rows = RowAddrTreeMap::new();
        rows.insert_fragment(0);
        let mut encoded = Vec::new();
        rows.serialize_into(&mut encoded).unwrap();
        proto.options.as_mut().unwrap().physical_row_addr_allowlist = Some(encoded);
        let selected = filtered_read_exec_from_proto(proto, Some(dataset), Some(source), &state)
            .await
            .unwrap();
        let plan = top_k(Arc::new(selected), is_partitioned);
        let rewritten = optimize(&TopKLateMaterialization::new(), &plan);
        assert!(Arc::ptr_eq(&rewritten, &plan));
        let expected = arrow_array::record_batch!(
            ("key", Int32, [8, 5, 3]),
            ("wide", Utf8, ["i", "f", "d"]),
            ("other", Int32, [80, 50, 30])
        )
        .unwrap();
        assert_eq!(run(rewritten).await, expected);
    }

    #[rstest]
    #[case::no_fetch(None, Partitioning::RoundRobinBatch(4), &["key", "wide"], true, false)]
    #[case::limit_keeps_every_row(Some(10), Partitioning::RoundRobinBatch(4), &["key", "wide"], true, false)]
    // 10 physical rows, 8 live.
    #[case::limit_keeps_every_live_row(Some(8), Partitioning::RoundRobinBatch(4), &["key", "wide"], true, true)]
    #[case::hash_repartition(Some(3), Partitioning::Hash(vec![], 4), &["key", "wide"], true, false)]
    #[case::sort_reads_everything(Some(3), Partitioning::RoundRobinBatch(4), &["key"], true, false)]
    #[case::read_not_eligible(Some(3), Partitioning::RoundRobinBatch(4), &["key", "wide"], false, false)]
    #[tokio::test]
    async fn declines(
        #[case] fetch: Option<usize>,
        #[case] partitioning: Partitioning,
        #[case] columns: &[&str],
        #[case] is_eligible: bool,
        #[case] has_deletions: bool,
    ) {
        let dataset = dataset(false, has_deletions).await;
        let scan = read(&dataset, false, columns);
        let partitioning = match partitioning {
            Partitioning::Hash(_, n) => {
                Partitioning::Hash(vec![col("key", &scan.schema()).unwrap()], n)
            }
            other => other,
        };
        let input = Arc::new(RepartitionExec::try_new(scan, partitioning).unwrap());
        let ordering = LexOrdering::new([PhysicalSortExpr::new_default(
            col("key", &input.schema()).unwrap(),
        )])
        .unwrap();
        let sort = SortExec::new(ordering.clone(), input)
            .with_preserve_partitioning(true)
            .with_fetch(fetch);
        let plan: Arc<dyn ExecutionPlan> =
            Arc::new(SortPreservingMergeExec::new(ordering, Arc::new(sort)).with_fetch(fetch));
        let rule = TopKLateMaterialization::new().with_read_eligibility(move |_, _| is_eligible);

        assert!(Arc::ptr_eq(&optimize(&rule, &plan), &plan));
    }

    /// A sort key can read the row id's field metadata, which a projection may
    /// set.
    #[rstest]
    #[tokio::test]
    async fn sorting_on_row_id_metadata_keeps_its_order(
        #[values(false, true)] is_partitioned: bool,
    ) {
        let dataset = dataset(false, false).await;
        let options = FilteredReadOptions::basic_full_read(&dataset).with_projection(
            dataset
                .empty_projection()
                .union_columns(["key", "wide", "other"], OnMissing::Error)
                .unwrap()
                .with_row_id(),
        );
        let scan: Arc<dyn ExecutionPlan> =
            Arc::new(FilteredReadExec::try_new(dataset.clone(), options, None).unwrap());
        let schema = scan.schema();
        let fields = ["key", "wide", ROW_ID].map(|name| {
            let field = schema.field_with_name(name).unwrap().clone();
            if name == ROW_ID {
                field.with_metadata(std::collections::HashMap::from([(
                    "k".to_string(),
                    "v".to_string(),
                )]))
            } else {
                field
            }
        });
        let scan = select_columns(scan, &Fields::from(fields.to_vec())).unwrap();
        // ORDER BY CASE WHEN arrow_metadata(_rowid, 'k') = 'v' THEN -key ELSE key END
        let sort_key = when(
            arrow_metadata(vec![logical_col(ROW_ID), lit("k")]).eq(lit("v")),
            -logical_col("key"),
        )
        .otherwise(logical_col("key"))
        .unwrap();
        let sort_key = SessionContext::new()
            .create_physical_expr(
                sort_key,
                &DFSchema::try_from(scan.schema().as_ref().clone()).unwrap(),
            )
            .unwrap();
        let ordering = LexOrdering::new([PhysicalSortExpr::new_default(sort_key)]).unwrap();
        let plan = top_k_by(scan, ordering, is_partitioned);

        let rewritten = optimize(&TopKLateMaterialization::new(), &plan);

        assert_eq!(reads(&rewritten), [["key", "_rowid"]]);
        let expected = run(plan).await;
        let keys: ArrayRef = Arc::new(Int32Array::from(vec![9, 8, 7]));
        assert_eq!(&expected["key"], &keys);
        assert_eq!(run(rewritten).await, expected);
    }

    /// `s` is `{x, y}`, with `x` falling and `y` rising in row order, and null
    /// on even rows.
    async fn struct_dataset() -> Arc<Dataset> {
        let fields = Fields::from(vec![
            Field::new("x", DataType::Int32, true),
            Field::new("y", DataType::Int32, true),
        ]);
        let s = StructArray::try_new(
            fields,
            vec![
                Arc::new(Int32Array::from_iter_values((0..12).rev())),
                Arc::new(Int32Array::from_iter_values(0..12)),
            ],
            Some(NullBuffer::from(
                (0..12).map(|i| i % 2 == 1).collect::<Vec<_>>(),
            )),
        )
        .unwrap();
        let batch = RecordBatch::try_from_iter([
            ("s", Arc::new(s) as ArrayRef),
            ("other", Arc::new(Int32Array::from_iter_values(0..12))),
            (
                "t",
                Arc::new(StringArray::from_iter_values(
                    (0..12).map(|i| format!("t{i}")),
                )),
            ),
        ])
        .unwrap();
        let params = WriteParams {
            max_rows_per_file: 4,
            ..Default::default()
        };
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(params),
        )
        .await
        .unwrap();
        Arc::new(dataset)
    }

    #[rstest]
    #[tokio::test]
    async fn declines_a_filter_on_a_partial_struct(#[values(false, true)] is_partitioned: bool) {
        let dataset = struct_dataset().await;
        let scan = read(&dataset, false, &["s.y", "other", "t"]);
        let schema: DFSchema = scan.schema().as_ref().clone().try_into().unwrap();
        let predicate = SessionContext::new()
            .create_physical_expr(arrow_typeof(logical_col("s")).not_like(lit("%x%")), &schema)
            .unwrap();
        let input = Arc::new(FilterExec::try_new(predicate, scan).unwrap());
        let input = select(input, &["other", "t"]);
        let ordering = LexOrdering::new([PhysicalSortExpr::new(
            col("other", &input.schema()).unwrap(),
            SortOptions {
                descending: true,
                nulls_first: false,
            },
        )])
        .unwrap();
        let plan = top_k_by(input, ordering, is_partitioned);
        let rewritten = optimize(&TopKLateMaterialization::new(), &plan);

        assert!(Arc::ptr_eq(&rewritten, &plan));
        let keys: ArrayRef = Arc::new(Int32Array::from(vec![11, 10, 9]));
        assert_eq!(&run(rewritten).await["other"], &keys);
    }

    /// The read holds only `s.y`, while a narrowed read holds whole columns.
    #[rstest]
    #[tokio::test]
    async fn declines_a_sort_on_a_partial_struct(
        #[values(false, true)] is_null_key: bool,
        #[values(false, true)] is_projected: bool,
    ) {
        let dataset = struct_dataset().await;
        let mut scan = read(&dataset, false, &["s.y", "other", "t"]);
        if is_projected {
            scan = select(scan, &["t", "s", "other"]);
        }
        let schema = scan.schema();
        let s = col("s", &schema).unwrap();
        let ordering = if is_null_key {
            // ORDER BY s IS NULL DESC, other
            vec![
                PhysicalSortExpr::new(
                    is_null(s).unwrap(),
                    SortOptions {
                        descending: true,
                        nulls_first: false,
                    },
                ),
                PhysicalSortExpr::new_default(col("other", &schema).unwrap()),
            ]
        } else {
            // ORDER BY s NULLS LAST
            vec![PhysicalSortExpr::new(
                s,
                SortOptions {
                    descending: false,
                    nulls_first: false,
                },
            )]
        };
        let input = Arc::new(CoalescePartitionsExec::new(scan));
        let sort = SortExec::new(LexOrdering::new(ordering).unwrap(), input);
        let plan: Arc<dyn ExecutionPlan> = Arc::new(sort.with_fetch(Some(2)));

        assert!(Arc::ptr_eq(
            &optimize(&TopKLateMaterialization::new(), &plan),
            &plan
        ));
    }
}
