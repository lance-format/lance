// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Coordinator side: divide a scan into tasks and encode them.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use chrono::Utc;
use datafusion::common::DFSchema;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_expr::expr::{Cast, TryCast};
use datafusion_expr::utils::conjunction;
use datafusion_expr::{Expr, ExprSchemable};
use lance_core::{
    Error, ROW_CREATED_AT_VERSION, ROW_LAST_UPDATED_AT_VERSION, Result, is_system_column,
};
use lance_datafusion::exec::{LanceExecutionOptions, get_session_context};
use lance_datafusion::pb::TableIdentifier;
use lance_datafusion::planner::Planner;
use lance_datafusion::substrait::{
    encode_substrait, parse_substrait, prune_schema_for_substrait, validate_substrait_expr,
};
use roaring::RoaringBitmap;

use super::{ScanTaskPlan, pb};
use crate::Dataset;
use crate::dataset::scanner::{ExprFilter, Scanner, SplitOptions};

/// The fragments a scan planned by [`plan_scan_tasks`] reads.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum FragmentScope {
    /// Every fragment of the dataset version.
    #[default]
    All,
    /// Only these fragments, each named once. An empty list plans no tasks.
    Fragments(Vec<u32>),
}

/// What [`plan_scan_tasks`] divides into tasks.
#[derive(Debug, Clone, Default)]
pub struct TaskPlanOptions {
    /// Output columns in stream order, as accepted by
    /// [`Scanner::project`](crate::dataset::scanner::Scanner::project).
    pub columns: Vec<String>,
    /// Conditions joined by AND. Each must return a Boolean, call no volatile
    /// function, reference only stored columns that Substrait can type and
    /// cast to no time zone but UTC.
    pub predicates: Vec<ExprFilter>,
    /// The fragments to read.
    pub scope: FragmentScope,
    /// Caps on the size of each task.
    pub split: SplitOptions,
}

/// Divide a scan of the version `dataset` is checked out at into tasks that
/// readers run with [`execute_scan_task`](crate::dataset::scanner::execute_scan_task).
///
/// Experimental: the encoding can change between Lance versions, so the
/// planner and the readers must run the same Lance build.
///
/// The tasks are the splits
/// [`Scanner::plan_splits`](crate::dataset::scanner::Scanner::plan_splits)
/// returns, so its refusals and its limit of 100,000 splits apply. Each
/// predicate is resolved and optimized on the coordinator and sent as
/// Substrait, with `now()` bound once for the whole scan. The descriptor names
/// the table by URI, version and manifest ETag. It includes the
/// [table UUID](Dataset::uuid) and [snapshot identity](Dataset::snapshot_identity)
/// when available and carries no storage options. A missing manifest ETag
/// causes [`Error::NotSupported`] even for tables with a UUID, since all
/// versions and branches share the UUID.
///
/// ```
/// # use lance::dataset::scanner::{ExprFilter, SplitOptions, TaskPlanOptions, plan_scan_tasks};
/// # use lance::{Dataset, Result};
/// # async fn example(coordinator: &Dataset) -> Result<()> {
/// let options = TaskPlanOptions {
///     columns: vec!["id".into(), "score".into()],
///     predicates: vec![ExprFilter::Sql("score >= 0.9".into())],
///     split: SplitOptions { max_rows: Some(1 << 20), max_bytes: None },
///     ..Default::default()
/// };
/// let plan = plan_scan_tasks(coordinator, &options).await?;
/// // `plan.descriptor` goes to every worker, `plan.assignments[i]` to the
/// // worker that runs task `i`.
/// # Ok(())
/// # }
/// ```
pub async fn plan_scan_tasks(dataset: &Dataset, options: &TaskPlanOptions) -> Result<ScanTaskPlan> {
    let table = table_identifier(dataset)?;
    let (predicates, filters) = encode_predicates(dataset, &options.predicates).await?;
    let mut scanner = dataset.scan();
    project(dataset, &mut scanner, &options.columns).map_err(|err| {
        Error::invalid_input(format!(
            "cannot plan scan tasks on version {} of dataset {}: cannot project columns {:?}: \
             {err}",
            dataset.version_id(),
            dataset.uri(),
            options.columns
        ))
    })?;
    if let Some(filter) = conjunction(filters) {
        scanner.filter_expr(filter);
    }
    if let FragmentScope::Fragments(fragment_ids) = &options.scope {
        let mut named = RoaringBitmap::new();
        let fragments = fragment_ids
            .iter()
            .map(|&fragment_id| {
                if !named.insert(fragment_id) {
                    return Err(Error::invalid_input(format!(
                        "cannot plan scan tasks on version {} of dataset {}: the scope names \
                         fragment_id={fragment_id} more than once",
                        dataset.version_id(),
                        dataset.uri()
                    )));
                }
                dataset
                    .find_fragment(u64::from(fragment_id))
                    .cloned()
                    .ok_or_else(|| {
                        Error::invalid_input(format!(
                            "cannot plan scan tasks: the scope names fragment_id={fragment_id}, \
                             which is not in version {} of dataset {}",
                            dataset.version_id(),
                            dataset.uri()
                        ))
                    })
            })
            .collect::<Result<_>>()?;
        scanner.with_fragments(fragments);
    }
    let tasks = scanner.plan_splits(&options.split).await?;
    let request = pb::ScanRequestProto {
        table: Some(table),
        table_uuid: dataset.uuid().as_ref().map(Into::into),
        snapshot_id: dataset.snapshot_identity().map(|id| id.to_string()),
        columns: options.columns.clone(),
        predicates,
    };
    ScanTaskPlan::encode(&request, &tasks)
}

/// Project `columns`, refusing those that readers could not return from `dataset`.
fn project(dataset: &Dataset, scanner: &mut Scanner, columns: &[String]) -> Result<()> {
    scanner.project(columns)?;
    // `project` accepts columns it cannot resolve, which would fail only on the readers.
    scanner.projection_plan.output_schema()?;
    // Readers would otherwise refuse this only on their first read.
    let physical = &scanner.projection_plan.physical_projection;
    if !dataset.manifest.uses_stable_row_ids()
        && let Some((_, column)) = [
            (physical.with_row_created_at_version, ROW_CREATED_AT_VERSION),
            (
                physical.with_row_last_updated_at_version,
                ROW_LAST_UPDATED_AT_VERSION,
            ),
        ]
        .into_iter()
        .find(|(requested, _)| *requested)
    {
        return Err(Error::invalid_input(format!(
            "`{column}` needs stable row IDs, which the dataset does not use"
        )));
    }
    Ok(())
}

/// The identity readers check `dataset` against. It is built here because
/// `table_identifier_from_dataset` also fetches the storage options.
fn table_identifier(dataset: &Dataset) -> Result<TableIdentifier> {
    dataset.ensure_published()?;
    let Some(manifest_etag) = dataset.manifest_location().e_tag.clone() else {
        return Err(Error::not_supported(format!(
            "cannot plan scan tasks on version {} of dataset {}: its manifest has no ETag, \
             which readers require to verify the planned version",
            dataset.version_id(),
            dataset.uri()
        )));
    };
    Ok(TableIdentifier {
        uri: dataset.uri().to_string(),
        version: dataset.manifest.version,
        manifest_etag: Some(manifest_etag),
        ..Default::default()
    })
}

/// The zoned timestamp types of the casts and literals in `expr`, in visiting order.
fn zoned_types(expr: &Expr) -> Result<Vec<DataType>> {
    let mut types = Vec::new();
    expr.apply(|expr| {
        let data_type = match expr {
            Expr::Literal(value, _) => value.data_type(),
            Expr::Cast(Cast { field, .. }) | Expr::TryCast(TryCast { field, .. }) => {
                field.data_type().clone()
            }
            _ => return Ok(TreeNodeRecursion::Continue),
        };
        let schema = ArrowSchema::new(vec![Field::new("", data_type, true)]);
        types.extend(
            schema
                .flattened_fields()
                .into_iter()
                .map(|field| field.data_type().clone())
                .filter(|data_type| matches!(data_type, DataType::Timestamp(_, Some(_)))),
        );
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(types)
}

/// Encode each predicate as readers receive it, returning the encodings and
/// the expressions readers decode from them.
async fn encode_predicates(
    dataset: &Dataset,
    predicates: &[ExprFilter],
) -> Result<(Vec<Vec<u8>>, Vec<Expr>)> {
    if predicates.is_empty() {
        return Ok(Default::default());
    }
    let filterable_schema = dataset.scan().filterable_schema()?;
    let df_schema = DFSchema::try_from(filterable_schema.clone())?;
    let planner = Planner::new(filterable_schema.clone());
    let dataset_schema = ArrowSchema::from(dataset.schema());
    let base_schema = Arc::new(prune_schema_for_substrait(&dataset_schema));
    let state = get_session_context(&LanceExecutionOptions::default()).state();
    let query_start = Utc::now();

    let mut encoded = Vec::with_capacity(predicates.len());
    let mut decoded = Vec::with_capacity(predicates.len());
    for (index, predicate) in predicates.iter().enumerate() {
        let described = match predicate {
            ExprFilter::Sql(sql) => format!("`{sql}`"),
            ExprFilter::Substrait(bytes) => format!("a Substrait message of {} bytes", bytes.len()),
            ExprFilter::Datafusion(expr) => format!("`{expr}`"),
        };
        let invalid = |reason: String| {
            Error::invalid_input(format!(
                "cannot plan scan tasks on version {} of dataset {}: cannot resolve predicate \
                 {index}, {described}: {reason}",
                dataset.version_id(),
                dataset.uri()
            ))
        };
        let unsendable = |reason: String| {
            Error::not_supported(format!(
                "cannot plan scan tasks on version {} of dataset {}: cannot send predicate \
                 {index}, {described}, to readers: {reason}",
                dataset.version_id(),
                dataset.uri()
            ))
        };
        // Optimizing binds query-scoped values such as `now()` to `query_start` for every reader.
        let expr = predicate
            .to_datafusion_with_arrow_unoptimized(
                dataset.schema(),
                || Ok(filterable_schema.clone()),
                &HashMap::new(),
            )
            .and_then(|expr| planner.optimize_expr_at(expr, query_start))
            .map_err(|err| invalid(err.to_string()))?;
        let data_type = expr
            .get_type(&df_schema)
            .map_err(|err| invalid(err.to_string()))?;
        if data_type != DataType::Boolean {
            return Err(invalid(format!("it returns {data_type}, not Boolean")));
        }
        if expr.is_volatile() {
            return Err(unsendable(
                "it calls a volatile function, so readers would keep different rows".to_string(),
            ));
        }
        if let Some(column) = expr
            .column_refs()
            .into_iter()
            .find(|column| is_system_column(&column.name))
        {
            return Err(unsendable(format!(
                "it references `{}`, but readers decode predicates against stored columns only",
                column.name
            )));
        }
        validate_substrait_expr(&expr, &dataset_schema)
            .map_err(|err| unsendable(err.to_string()))?;
        let zoned = zoned_types(&expr)?;
        let substrait = encode_substrait(expr, base_schema.clone(), &state)
            .map_err(|err| unsendable(err.to_string()))?;
        // Pruning must use what readers evaluate, and decoding can rewrite
        // the expression or reject an operator encoding accepted.
        let filter = parse_substrait(&substrait, base_schema.clone(), &state)
            .await
            .map_err(|err| unsendable(err.to_string()))?;
        // Substrait decodes every time zone as UTC. Optimizing, as readers do,
        // returns a literal to the zone of the column it is compared with.
        let received = planner
            .optimize_expr_at(filter.clone(), query_start)
            .map_err(|err| unsendable(err.to_string()))?;
        if zoned_types(&received)? != zoned {
            return Err(unsendable(format!(
                "Substrait carries no time zone but UTC, so readers would run `{received}`"
            )));
        }
        encoded.push(substrait);
        decoded.push(filter);
    }
    Ok((encoded, decoded))
}
