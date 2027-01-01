// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::RecordBatch;
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema, SchemaBuilder};
use datafusion::{
    common::tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    logical_expr::{
        Expr, ExprSchemable, Volatility, expr::ScalarFunction,
        physical_planning_context::PhysicalPlanningContext,
    },
    physical_plan::projection::ProjectionExec,
};
use datafusion_common::{Column, DFSchema};
use datafusion_physical_expr::{PhysicalExpr, expressions::CastExpr};
use futures::TryStreamExt;
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};
use tracing::instrument;

use lance_core::{
    Error, ROW_ADDR, ROW_CREATED_AT_VERSION, ROW_ID, ROW_LAST_UPDATED_AT_VERSION, ROW_OFFSET,
    ROW_OFFSET_FIELD, Result, WILDCARD,
    datatypes::{
        Field, OnMissing, OnTypeMismatch, Projectable, Projection, Schema,
        format_field_path_minimal,
    },
};

use crate::{
    exec::{LanceExecutionOptions, OneShotExec, execute_plan},
    planner::Planner,
};

const SCORING_COLUMNS: [&str; 2] = ["_distance", "_score"];

fn canonical_scoring_column(name: &str) -> Option<&'static str> {
    SCORING_COLUMNS
        .into_iter()
        .find(|scoring_column| name.eq_ignore_ascii_case(scoring_column))
}

struct ProjectionBuilder {
    base: Arc<dyn Projectable>,
    planner: Planner,
    output: HashMap<String, Expr>,
    output_cols: Vec<OutputColumn>,
    scoring_exprs: HashMap<String, String>,
    raw_output_exprs: HashMap<String, Expr>,
    physical_cols_set: HashSet<String>,
    physical_cols: Vec<String>,
    needs_row_id: bool,
    needs_row_addr: bool,
    needs_row_last_updated_at: bool,
    needs_row_created_at: bool,
    must_add_row_offset: bool,
    has_wildcard: bool,
}

impl ProjectionBuilder {
    fn new(base: Arc<dyn Projectable>) -> Self {
        let full_schema = Arc::new(Projection::full(base.clone()).to_arrow_schema());
        let full_schema = Arc::new(ProjectionPlan::add_system_columns(&full_schema));
        let planner = Planner::new(full_schema);

        Self {
            base,
            planner,
            output: HashMap::default(),
            output_cols: Vec::default(),
            scoring_exprs: HashMap::default(),
            raw_output_exprs: HashMap::default(),
            physical_cols_set: HashSet::default(),
            physical_cols: Vec::default(),
            needs_row_id: false,
            needs_row_addr: false,
            needs_row_created_at: false,
            needs_row_last_updated_at: false,
            must_add_row_offset: false,
            has_wildcard: false,
        }
    }

    fn check_duplicate_column(&self, name: &str) -> Result<()> {
        if self.output.contains_key(name) {
            return Err(Error::invalid_input(format!(
                "Duplicate column name: {}",
                name
            )));
        }
        Ok(())
    }

    fn add_column(&mut self, output_name: &str, raw_expr: &str) -> Result<()> {
        self.check_duplicate_column(output_name)?;

        let expr = self.planner.parse_expr(raw_expr)?;
        self.raw_output_exprs
            .insert(output_name.to_string(), expr.clone());
        let expr = if Self::references_scoring_column(&expr) {
            // A scoring name can refer to either a stored column or a search-generated
            // Float32 column. Reparse and coerce once the physical input schema disambiguates it.
            self.scoring_exprs
                .insert(output_name.to_string(), raw_expr.to_string());
            expr
        } else {
            // Run simplification + coercion so that expressions like `coalesce(...)`
            // (which DataFusion's physical evaluator expects to have been rewritten
            // into a `CASE` expression by the simplifier) work correctly.
            self.planner.optimize_expr(expr)?
        };

        for col in Planner::read_columns_in_expr(&expr, self.base.as_ref()) {
            // A system column has to be requested whether it is the whole
            // expression or part of one, such as `_rowid + 1`.
            match col.as_str() {
                ROW_ID => self.needs_row_id = true,
                ROW_ADDR => self.needs_row_addr = true,
                ROW_OFFSET => self.must_add_row_offset = true,
                ROW_LAST_UPDATED_AT_VERSION => self.needs_row_last_updated_at = true,
                ROW_CREATED_AT_VERSION => self.needs_row_created_at = true,
                _ => {}
            }
            // Discovery can bind an exact provisional scoring field beside a mixed-case stored
            // field. Load the stored field too so final-schema replanning can select the stored
            // or search-generated field from the physical input.
            let physical_col = if canonical_scoring_column(&col).is_some() {
                self.base
                    .schema()
                    .field_case_insensitive(&col)
                    .map(|field| field.name.clone())
                    .unwrap_or(col)
            } else {
                col
            };
            if self.physical_cols_set.contains(&physical_col) {
                continue;
            }
            self.physical_cols.push(physical_col.clone());
            self.physical_cols_set.insert(physical_col);
        }
        self.output.insert(output_name.to_string(), expr.clone());

        self.output_cols.push(OutputColumn {
            expr,
            name: output_name.to_string(),
        });

        Ok(())
    }

    fn references_scoring_column(expr: &Expr) -> bool {
        Planner::column_names_in_expr(expr)
            .iter()
            .any(|name| canonical_scoring_column(name).is_some())
    }

    fn add_columns(&mut self, columns: &[(impl AsRef<str>, impl AsRef<str>)]) -> Result<()> {
        for (output_name, raw_expr) in columns {
            if raw_expr.as_ref() == WILDCARD {
                self.has_wildcard = true;
                for col in self.base.schema().fields.iter().map(|f| f.name.as_str()) {
                    self.check_duplicate_column(col)?;
                    self.output_cols.push(OutputColumn {
                        expr: Expr::Column(Column::from_name(col)),
                        name: col.to_string(),
                    });
                    // Throw placeholder expr in self.output, this will trigger error on duplicates
                    self.output.insert(col.to_string(), Expr::default());
                }
            } else {
                self.add_column(output_name.as_ref(), raw_expr.as_ref())?;
            }
        }
        Ok(())
    }

    fn build(self) -> Result<ProjectionPlan> {
        // Now, calculate the physical projection from the columns referenced by the expressions
        //
        // If a column is missing it might be a system column (_rowid, _distance, etc.) and so
        // we ignore it.  We don't need to load that column from disk at least, which is all we are
        // trying to calculate here.
        let mut physical_projection = if self.has_wildcard {
            Projection::full(self.base.clone())
        } else {
            Projection::empty(self.base.clone())
                .union_columns(&self.physical_cols, OnMissing::Ignore)?
        };

        physical_projection.with_row_id = self.needs_row_id;
        physical_projection.with_row_addr = self.needs_row_addr || self.must_add_row_offset;
        physical_projection.with_row_last_updated_at_version = self.needs_row_last_updated_at;
        physical_projection.with_row_created_at_version = self.needs_row_created_at;

        Ok(ProjectionPlan {
            physical_projection,
            must_add_row_offset: self.must_add_row_offset,
            requested_output_expr: self.output_cols,
            scoring_exprs: self.scoring_exprs,
            raw_output_exprs: self.raw_output_exprs,
        })
    }
}

#[derive(Clone, Debug)]
pub struct OutputColumn {
    /// The expression that represents the output column
    pub expr: Expr,
    /// The name of the output column
    pub name: String,
}

#[derive(Clone, Debug)]
pub struct ProjectionPlan {
    /// The physical schema that must be loaded from the dataset
    pub physical_projection: Projection,

    /// Needs the row address converted into a row offset
    pub must_add_row_offset: bool,

    /// The desired output columns
    pub requested_output_expr: Vec<OutputColumn>,

    /// Original SQL for scoring expressions that must be replanned against the physical schema.
    scoring_exprs: HashMap<String, String>,

    /// Unoptimized parsed expressions before constant folding (for volatility inspection).
    raw_output_exprs: HashMap<String, Expr>,
}

/// Like [`inlinable_derived_columns`], but returns the pre-optimization parsed AST for every
/// non-scoring derived column (without filtering out non-immutable definitions) so callers such
/// as cursor pagination can reject filters referencing non-deterministic aliases like `now()`.
pub fn raw_derived_columns(
    plan: &ProjectionPlan,
    filterable_schema: &ArrowSchema,
) -> HashMap<String, Expr> {
    let known_columns: HashSet<&str> = filterable_schema
        .fields()
        .iter()
        .map(|field| field.name().as_str())
        .collect();
    plan.requested_output_expr
        .iter()
        .filter(|column| !known_columns.contains(column.name.as_str()))
        .filter(|column| !plan.scoring_exprs.contains_key(&column.name))
        .map(|column| {
            let raw = plan
                .raw_output_exprs
                .get(&column.name)
                .unwrap_or(&column.expr)
                .clone();
            (column.name.clone(), raw)
        })
        .collect()
}

pub fn inlinable_derived_columns(
    plan: &ProjectionPlan,
    filterable_schema: &ArrowSchema,
) -> Result<HashMap<String, Expr>> {
    let known_columns: HashSet<&str> = filterable_schema
        .fields()
        .iter()
        .map(|field| field.name().as_str())
        .collect();
    let candidates: HashMap<String, Expr> = plan
        .requested_output_expr
        .iter()
        .filter(|column| !known_columns.contains(column.name.as_str()))
        .filter(|column| !plan.scoring_exprs.contains_key(&column.name))
        .map(|column| (column.name.clone(), column.expr.clone()))
        .collect();

    let mut definitions = HashMap::with_capacity(candidates.len());
    let mut visiting = HashSet::new();
    let mut resolved = HashSet::new();
    for (name, expr) in &candidates {
        if is_inlinable_definition(name, expr, &candidates, &mut visiting, &mut resolved)? {
            definitions.insert(name.clone(), expr.clone());
        }
    }
    Ok(definitions)
}

fn is_inlinable_definition(
    name: &str,
    expr: &Expr,
    candidates: &HashMap<String, Expr>,
    visiting: &mut HashSet<String>,
    resolved: &mut HashSet<String>,
) -> Result<bool> {
    if resolved.contains(name) {
        return Ok(true);
    }
    if !visiting.insert(name.to_string()) {
        return Ok(false);
    }

    let mut inlinable = is_immutable(expr)?;
    if inlinable {
        for referenced in Planner::column_names_in_expr(expr) {
            if let Some(definition) = candidates.get(&referenced)
                && !is_inlinable_definition(
                    &referenced,
                    definition,
                    candidates,
                    visiting,
                    resolved,
                )?
            {
                inlinable = false;
                break;
            }
        }
    }

    visiting.remove(name);
    if inlinable {
        resolved.insert(name.to_string());
    }
    Ok(inlinable)
}

fn is_immutable(expr: &Expr) -> Result<bool> {
    let mut immutable = true;
    expr.apply(|node| {
        if let Expr::ScalarFunction(ScalarFunction { func, .. }) = node
            && func.signature().volatility != Volatility::Immutable
        {
            immutable = false;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(immutable)
}

pub fn inline_derived_columns(expr: Expr, definitions: &HashMap<String, Expr>) -> Result<Expr> {
    let rewritten = expr.transform_down(|node| {
        if let Expr::Column(column) = &node
            && let Some(definition) = definitions.get(&column.name)
        {
            return Ok(Transformed::yes(definition.clone()));
        }
        Ok(Transformed::no(node))
    })?;
    Ok(rewritten.data)
}

pub fn parse_schema_with_derived_columns(
    full_schema: &ArrowSchema,
    derived_columns: &HashMap<String, Expr>,
) -> Result<ArrowSchema> {
    if derived_columns.is_empty() {
        return Ok(full_schema.clone());
    }

    let df_schema = DFSchema::try_from(full_schema.clone())?;
    let mut fields = full_schema.fields().to_vec();
    for (name, expr) in derived_columns {
        if full_schema.index_of(name).is_ok() {
            return Err(Error::internal(format!(
                "Derived column {name} would duplicate a field name"
            )));
        }
        if let Ok((_, field)) = expr.to_field(&df_schema) {
            fields.push(Arc::new(ArrowField::new(
                name.clone(),
                field.data_type().clone(),
                field.is_nullable(),
            )));
        }
    }
    Ok(ArrowSchema::new_with_metadata(
        fields,
        full_schema.metadata().clone(),
    ))
}

impl ProjectionPlan {
    fn add_system_columns(schema: &ArrowSchema) -> ArrowSchema {
        let mut fields = Vec::from_iter(schema.fields.iter().cloned());
        fields.push(Arc::new(ArrowField::new(ROW_ID, DataType::UInt64, true)));
        fields.push(Arc::new(ArrowField::new(ROW_ADDR, DataType::UInt64, true)));
        fields.push(Arc::new(ArrowField::new(
            ROW_OFFSET,
            DataType::UInt64,
            true,
        )));
        fields.push(Arc::new(
            (*lance_core::ROW_LAST_UPDATED_AT_VERSION_FIELD).clone(),
        ));
        fields.push(Arc::new(
            (*lance_core::ROW_CREATED_AT_VERSION_FIELD).clone(),
        ));
        // Exact scoring fields are needed for initial parsing of schema-dependent functions, even
        // beside a mixed-case stored field. The stored field is carried into the physical
        // projection separately, and scoring expressions are replanned against the final schema.
        for name in SCORING_COLUMNS {
            if schema.field_with_name(name).is_err() {
                fields.push(Arc::new(ArrowField::new(name, DataType::Float32, true)));
            }
        }
        ArrowSchema::new(fields)
    }

    /// Set the projection from SQL expressions
    pub fn from_expressions(
        base: Arc<dyn Projectable>,
        columns: &[(impl AsRef<str>, impl AsRef<str>)],
    ) -> Result<Self> {
        let mut builder = ProjectionBuilder::new(base);
        builder.add_columns(columns)?;
        builder.build()
    }

    /// Set the projection from a schema
    ///
    /// This plan will have no complex expressions, the schema must be a subset of the dataset schema.
    ///
    /// With this approach it is possible to refer to portions of nested fields.
    ///
    /// For example, if the schema is:
    ///
    /// ```ignore
    /// {
    ///   "metadata": {
    ///     "location": {
    ///       "x": f32,
    ///       "y": f32,
    ///     },
    ///     "age": i32,
    ///   }
    /// }
    /// ```
    ///
    /// It is possible to project a partial schema that drops `y` like:
    ///
    /// ```ignore
    /// {
    ///   "metadata": {
    ///     "location": {
    ///       "x": f32,
    ///     },
    ///     "age": i32,
    ///   }
    /// }
    /// ```
    ///
    /// This is something that cannot be done easily using expressions.
    pub fn from_schema(base: Arc<dyn Projectable>, projection: &Schema) -> Result<Self> {
        let physical_projection = Projection::from_schema(base, projection)?;
        let must_add_row_offset = projection
            .fields
            .iter()
            .any(|field| field.name == ROW_OFFSET);

        let mut plan =
            Self::from_physical_projection(physical_projection, Self::output_columns(projection));
        plan.must_add_row_offset = must_add_row_offset;
        Ok(plan)
    }

    fn output_columns(schema: &Schema) -> Vec<OutputColumn> {
        schema
            .fields
            .iter()
            .map(|field| OutputColumn {
                expr: Expr::Column(Column::from_name(&field.name)),
                name: field.name.clone(),
            })
            .collect()
    }

    /// Build a plan from selected field IDs and ordered output expressions.
    /// Each expression must reference columns available in the physical projection.
    ///
    /// ```
    /// use std::sync::Arc;
    /// use datafusion_common::Column;
    /// use datafusion::logical_expr::Expr;
    /// use lance_core::{ROW_ID, datatypes::{Projection, Schema}};
    /// use lance_datafusion::projection::{OutputColumn, ProjectionPlan};
    ///
    /// let physical = Projection::empty(Arc::new(Schema::default())).with_row_id();
    /// let plan = ProjectionPlan::from_physical_projection(physical, vec![OutputColumn {
    ///     expr: Expr::Column(Column::from_name(ROW_ID)),
    ///     name: ROW_ID.to_owned(),
    /// }]);
    /// assert!(plan.has_output_cols());
    /// ```
    pub fn from_physical_projection(
        physical_projection: Projection,
        requested_output_expr: Vec<OutputColumn>,
    ) -> Self {
        Self {
            physical_projection,
            requested_output_expr,
            must_add_row_offset: false,
            scoring_exprs: HashMap::default(),
            raw_output_exprs: HashMap::default(),
        }
    }

    pub fn full(base: Arc<dyn Projectable>) -> Result<Self> {
        let schema = base.schema();
        let requested_output_expr = Self::output_columns(schema);
        // Standalone Arrow schemas can give virtual columns ordinary field IDs.
        // Preserve name-based resolution for these, even though datasets reject them.
        let physical_projection = if schema
            .fields
            .iter()
            .any(|field| lance_core::is_system_column(&field.name))
        {
            let paths = schema
                .fields
                .iter()
                .map(|field| format_field_path_minimal(&[&field.name]));
            Projection::empty(Arc::clone(&base)).union_columns(paths, OnMissing::Ignore)?
        } else {
            // Walk the base once instead of resolving every name against the same schema.
            // Unlike union_schema, this also keeps children with unassigned IDs (-1)
            // between Schema::merge and field ID assignment.
            Projection::empty(base).union_predicate(|_| true)
        };

        Ok(Self::from_physical_projection(
            physical_projection,
            requested_output_expr,
        ))
    }

    /// Convert the projection to a list of physical expressions
    ///
    /// This is used to apply the final projection (including dynamic expressions) to the data.
    pub fn to_physical_exprs(
        &self,
        current_schema: &ArrowSchema,
    ) -> Result<Vec<(Arc<dyn PhysicalExpr>, String)>> {
        let physical_df_schema = Arc::new(DFSchema::try_from(current_schema.clone())?);
        let projection_schema = self.physical_projection.to_schema();
        self.requested_output_expr
            .iter()
            .map(|output_column| {
                let expr = if let Some(raw_expr) = self.scoring_exprs.get(&output_column.name) {
                    let planner = Planner::new(Arc::new(current_schema.clone()));
                    let expr = planner.parse_expr(raw_expr)?;
                    planner.optimize_expr(expr)?
                } else {
                    output_column.expr.clone()
                };
                let mut physical_expr = datafusion::physical_expr::create_physical_expr(
                    &expr,
                    physical_df_schema.as_ref(),
                    &Default::default(),
                    &PhysicalPlanningContext::default(),
                )?;
                // A filter can load additional children of a projected struct or list.
                // A bare column expression would retain those filter-only children.
                if let Expr::Column(column) = &expr
                    && let Some(field) = projection_schema
                        .fields
                        .iter()
                        .find(|field| field.name == column.name)
                    && field.data_type().is_nested()
                {
                    let current_field = physical_expr.return_field(current_schema)?;
                    if current_field.data_type().is_nested()
                        && field.data_type() != *current_field.data_type()
                    {
                        // Readers may materialize blob children as plain binary. Select
                        // children from that runtime field so their types and metadata survive.
                        let projected_type = Field::try_from(current_field.as_ref())?
                            .project_by_field(field, OnTypeMismatch::TakeSelf)?
                            .data_type();
                        if projected_type != *current_field.data_type() {
                            let target_field = current_field
                                .as_ref()
                                .clone()
                                .with_data_type(projected_type);
                            physical_expr = Arc::new(CastExpr::new_with_target_field(
                                physical_expr,
                                Arc::new(target_field),
                                None,
                            ));
                        }
                    }
                }
                Ok((physical_expr, output_column.name.clone()))
            })
            .collect::<Result<Vec<_>>>()
    }

    /// Include the row id in the output
    pub fn include_row_id(&mut self) {
        self.physical_projection.with_row_id = true;
        if !self
            .requested_output_expr
            .iter()
            .any(|OutputColumn { name, .. }| name == ROW_ID)
        {
            self.requested_output_expr.push(OutputColumn {
                expr: Expr::Column(Column::from_name(ROW_ID)),
                name: ROW_ID.to_string(),
            });
        }
    }

    /// Include the row address in the output
    pub fn include_row_addr(&mut self) {
        self.physical_projection.with_row_addr = true;
        if !self
            .requested_output_expr
            .iter()
            .any(|OutputColumn { name, .. }| name == ROW_ADDR)
        {
            self.requested_output_expr.push(OutputColumn {
                expr: Expr::Column(Column::from_name(ROW_ADDR)),
                name: ROW_ADDR.to_string(),
            });
        }
    }

    /// Check if the projection has any output columns
    ///
    /// This doesn't mean there is a physical projection.  For example, we may someday support
    /// something like `SELECT 1 AS foo` which would have an output column (foo) but no physical projection
    pub fn has_output_cols(&self) -> bool {
        !self.requested_output_expr.is_empty()
    }

    /// The output expressions as parsed, before constant folding, so callers
    /// can inspect their volatility.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    /// # use datafusion::logical_expr::{Expr, Volatility};
    /// # use lance_core::datatypes::Schema;
    /// # use lance_datafusion::projection::ProjectionPlan;
    /// # fn example() -> lance_core::Result<()> {
    /// let x = Field::new("x", DataType::Int64, false);
    /// let schema = Schema::try_from(&ArrowSchema::new(vec![x]))?;
    /// let columns = [("x", "x"), ("at", "now()")];
    /// let plan = ProjectionPlan::from_expressions(Arc::new(schema), &columns)?;
    /// let is_volatile = |expr: &Expr| {
    ///     matches!(expr, Expr::ScalarFunction(f)
    ///         if f.func.signature().volatility != Volatility::Immutable)
    /// };
    /// assert!(plan.raw_output_exprs().any(is_volatile));
    /// // The output plan holds `now()` folded into a literal.
    /// assert!(!plan.requested_output_expr.iter().any(|column| is_volatile(&column.expr)));
    /// # Ok(())
    /// # }
    /// # example().unwrap();
    /// ```
    pub fn raw_output_exprs(&self) -> impl Iterator<Item = &Expr> {
        self.requested_output_expr.iter().map(|column| {
            self.raw_output_exprs
                .get(&column.name)
                .unwrap_or(&column.expr)
        })
    }

    pub fn output_schema(&self) -> Result<ArrowSchema> {
        let physical_schema = self.physical_projection.to_arrow_schema();
        let physical_schema = if self.must_add_row_offset {
            // A nonempty take computes this column before applying the projection.
            let mut schema = SchemaBuilder::from(&physical_schema);
            schema.push(ROW_OFFSET_FIELD.clone().with_nullable(false));
            schema.finish()
        } else {
            physical_schema
        };
        let exprs = self.to_physical_exprs(&physical_schema)?;
        let fields = exprs
            .iter()
            .map(|(expr, name)| {
                let metadata = expr.return_field(&physical_schema)?.metadata().clone();
                Ok(ArrowField::new(
                    name,
                    expr.data_type(&physical_schema)?,
                    expr.nullable(&physical_schema)?,
                )
                .with_metadata(metadata))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(ArrowSchema::new_with_metadata(
            fields,
            physical_schema.metadata().clone(),
        ))
    }

    #[instrument(skip_all, level = "debug")]
    pub async fn project_batch(&self, batch: RecordBatch) -> Result<RecordBatch> {
        let src = Arc::new(OneShotExec::from_batch(batch));

        // Need to add ROW_OFFSET to get filterable schema
        let extra_columns = vec![
            ArrowField::new(ROW_ADDR, DataType::UInt64, true),
            ArrowField::new(ROW_OFFSET, DataType::UInt64, true),
        ];
        let mut filterable_schema = self.physical_projection.to_schema();
        filterable_schema = filterable_schema.merge(&ArrowSchema::new(extra_columns))?;

        let physical_exprs = self.to_physical_exprs(&(&filterable_schema).into())?;
        let projection = Arc::new(ProjectionExec::try_new(physical_exprs, src)?);

        // Run dummy plan to execute projection, do not log the plan run
        let stream = execute_plan(
            projection,
            LanceExecutionOptions {
                skip_logging: true,
                ..Default::default()
            },
        )?;
        let batches = stream.try_collect::<Vec<_>>().await?;
        if batches.len() != 1 {
            Err(Error::internal("Expected exactly one batch".to_string()))
        } else {
            Ok(batches.into_iter().next().unwrap())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow_array::{
        ArrayRef, Decimal128Array, Float32Array, Float64Array, Int32Array, Int64Array, UInt8Array,
    };
    use arrow_schema::Fields;
    use lance_arrow::json::{is_json_field, json_field};
    use lance_arrow::{ARROW_EXT_NAME_KEY, BLOB_V2_EXT_NAME};
    use lance_core::datatypes::{BLOB_V2_LOGICAL_MINIMAL_FIELDS, BlobHandling};

    #[rstest::rstest]
    #[case::full(false)]
    #[case::partial(true)]
    fn test_nested_projection_preserves_materialized_blob_fields(
        #[case] is_partial: bool,
        #[values(false, true)] is_list: bool,
    ) {
        let filter_field = ArrowField::new("t", DataType::Int32, true);
        let blob_field = ArrowField::new(
            "b",
            DataType::Struct(BLOB_V2_LOGICAL_MINIMAL_FIELDS.clone()),
            true,
        )
        .with_metadata(HashMap::from([(
            ARROW_EXT_NAME_KEY.to_string(),
            BLOB_V2_EXT_NAME.to_string(),
        )]));
        let nested_field = |fields: Vec<ArrowField>| {
            let data_type = DataType::Struct(fields.into());
            let data_type = if is_list {
                DataType::List(Arc::new(ArrowField::new("item", data_type, true)))
            } else {
                data_type
            };
            ArrowField::new("c", data_type, true).with_metadata(HashMap::from([(
                "container".to_string(),
                "metadata".to_string(),
            )]))
        };
        let base = Arc::new(
            Schema::try_from(&ArrowSchema::new(vec![nested_field(vec![
                filter_field.clone(),
                blob_field,
            ])]))
            .unwrap(),
        );
        let path = if !is_partial {
            "c"
        } else if is_list {
            "c.item.b"
        } else {
            "c.b"
        };
        let requested = base.project(&[path]).unwrap();
        let mut plan = ProjectionPlan::from_schema(base, &requested).unwrap();
        plan.physical_projection.blob_handling = BlobHandling::AllBinary;

        let materialized = ArrowField::new("b", DataType::LargeBinary, true).with_metadata(
            HashMap::from([("reader".to_string(), "binary".to_string())]),
        );
        let current_schema = ArrowSchema::new(vec![nested_field(vec![
            filter_field.clone(),
            materialized.clone(),
        ])]);
        let expected = nested_field(if is_partial {
            vec![materialized]
        } else {
            vec![filter_field, materialized]
        });
        let exprs = plan.to_physical_exprs(&current_schema).unwrap();
        assert_eq!(
            exprs[0].0.return_field(&current_schema).unwrap().as_ref(),
            &expected,
        );
    }

    #[test]
    fn test_scoring_column_expression() {
        for scoring_column in ["_distance", "_score"] {
            for has_stored_column in [false, true] {
                let base = if has_stored_column {
                    Arc::new(
                        Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
                            scoring_column,
                            DataType::Float64,
                            true,
                        )]))
                        .unwrap(),
                    )
                } else {
                    Arc::new(Schema::default())
                };
                let expression = format!("1 - {scoring_column}");
                let plan =
                    ProjectionPlan::from_expressions(base, &[("inverted", expression.as_str())])
                        .unwrap();

                if has_stored_column {
                    let stored_output = plan.output_schema().unwrap();
                    assert_eq!(stored_output.field(0).data_type(), &DataType::Float64);
                }

                let batch = RecordBatch::try_from_iter([(
                    scoring_column,
                    Arc::new(Float32Array::from(vec![0.25, 0.75])) as ArrayRef,
                )])
                .unwrap();

                let physical_exprs = plan.to_physical_exprs(batch.schema().as_ref()).unwrap();
                let values = physical_exprs[0]
                    .0
                    .evaluate(&batch)
                    .unwrap()
                    .into_array(batch.num_rows())
                    .unwrap();

                assert_eq!(
                    values.as_ref(),
                    &Float32Array::from(vec![0.75, 0.25]),
                    "unexpected result for {scoring_column}",
                );
            }
        }
    }

    #[test]
    fn test_stored_scoring_column_does_not_break_other_expressions() {
        for scoring_column in ["_distance", "_score"] {
            let base = Arc::new(
                Schema::try_from(&ArrowSchema::new(vec![
                    ArrowField::new("id", DataType::Int64, false),
                    ArrowField::new(scoring_column, DataType::Float64, true),
                ]))
                .unwrap(),
            );

            ProjectionPlan::from_expressions(base, &[("incremented", "id + 1")]).unwrap();
        }
    }

    /// A literal in arithmetic on a column that does not convert to the
    /// column's type, such as the `1.5` in `x * 1.5`, promotes the arithmetic as
    /// SQL does instead of failing to plan. A literal that converts keeps the
    /// column's type, so `x * 2` is still `Int32`.
    #[rstest::rstest]
    #[case::float_times_int("x * 1.5", Arc::new(Float64Array::from(vec![1.5, 3.0, 4.5])) as ArrayRef)]
    #[case::float_times_int_reversed("1.5 * x", Arc::new(Float64Array::from(vec![1.5, 3.0, 4.5])) as ArrayRef)]
    #[case::float_divisor("x / 2.0", Arc::new(Float64Array::from(vec![0.5, 1.0, 1.5])) as ArrayRef)]
    #[case::above_unsigned_type("u + 300", Arc::new(Int64Array::from(vec![301, 302, 550])) as ArrayRef)]
    #[case::above_int_type(
        "x + 3000000000",
        Arc::new(Int64Array::from(vec![3_000_000_001, 3_000_000_002, 3_000_000_003])) as ArrayRef
    )]
    #[case::float_times_decimal("d * 1.5", Arc::new(Float64Array::from(vec![1.5, 3.0, 4.5])) as ArrayRef)]
    #[case::in_type("x * 2", Arc::new(Int32Array::from(vec![2, 4, 6])) as ArrayRef)]
    fn test_arithmetic_with_literal_outside_column_type(
        #[case] expression: &str,
        #[case] expected: ArrayRef,
    ) {
        let batch = RecordBatch::try_from_iter([
            ("x", Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef),
            ("u", Arc::new(UInt8Array::from(vec![1, 2, 250])) as ArrayRef),
            (
                "d",
                Arc::new(
                    Decimal128Array::from(vec![100, 200, 300])
                        .with_precision_and_scale(10, 2)
                        .unwrap(),
                ) as ArrayRef,
            ),
        ])
        .unwrap();
        let base = Arc::new(Schema::try_from(batch.schema().as_ref()).unwrap());
        let plan = ProjectionPlan::from_expressions(base, &[("y", expression)])
            .unwrap_or_else(|error| panic!("{expression}: {error}"));
        assert_eq!(
            plan.output_schema().unwrap().field(0).data_type(),
            expected.data_type(),
            "{expression}"
        );

        let physical_exprs = plan.to_physical_exprs(batch.schema().as_ref()).unwrap();
        let values = physical_exprs[0]
            .0
            .evaluate(&batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap();
        assert_eq!(&values, &expected, "{expression}");
    }

    /// A map lookup such as `m['k']` reads the map column. Its key is not a
    /// field, so the column it is on was not read and the lookup failed.
    #[test]
    fn test_map_lookup_projection() {
        use arrow_array::builder::{Int32Builder, MapBuilder, StringBuilder};

        let mut builder = MapBuilder::new(None, StringBuilder::new(), Int32Builder::new());
        builder.keys().append_value("k");
        builder.values().append_value(1);
        builder.append(true).unwrap();
        builder.keys().append_value("j");
        builder.values().append_value(3);
        builder.keys().append_value("k");
        builder.values().append_value(2);
        builder.append(true).unwrap();
        builder.append(false).unwrap();
        let batch = RecordBatch::try_from_iter([
            ("id", Arc::new(Int64Array::from(vec![0, 1, 2])) as ArrayRef),
            ("m", Arc::new(builder.finish()) as ArrayRef),
        ])
        .unwrap();
        let base = Arc::new(Schema::try_from(batch.schema().as_ref()).unwrap());

        for (expression, expected) in [
            ("m['k']", Int32Array::from(vec![Some(1), Some(2), None])),
            ("m['j']", Int32Array::from(vec![None, Some(3), None])),
        ] {
            let plan = ProjectionPlan::from_expressions(base.clone(), &[("y", expression)])
                .unwrap_or_else(|error| panic!("{expression}: {error}"));
            assert_eq!(
                plan.physical_projection.to_arrow_schema().field(0).name(),
                "m",
                "{expression}"
            );
            let physical_exprs = plan.to_physical_exprs(batch.schema().as_ref()).unwrap();
            let values = physical_exprs[0]
                .0
                .evaluate(&batch)
                .unwrap()
                .into_array(batch.num_rows())
                .unwrap();
            assert_eq!(
                values.as_ref(),
                &expected as &dyn arrow_array::Array,
                "{expression}"
            );
        }
    }

    #[test]
    fn test_stored_scoring_column_is_case_insensitive() {
        for (stored_name, requested_name) in [("_Distance", "_distance"), ("_Score", "_score")] {
            let base = Arc::new(
                Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
                    stored_name,
                    DataType::Float64,
                    true,
                )]))
                .unwrap(),
            );
            let plan =
                ProjectionPlan::from_expressions(base, &[("stored", requested_name)]).unwrap();

            assert_eq!(
                plan.output_schema().unwrap().field(0).data_type(),
                &DataType::Float64,
            );

            let batch = RecordBatch::try_from_iter([(
                requested_name,
                Arc::new(Float32Array::from(vec![0.25, 0.75])) as ArrayRef,
            )])
            .unwrap();
            let physical_exprs = plan.to_physical_exprs(batch.schema().as_ref()).unwrap();
            assert_eq!(
                physical_exprs[0]
                    .0
                    .data_type(batch.schema().as_ref())
                    .unwrap(),
                DataType::Float32,
            );
        }
    }

    #[test]
    fn test_generated_scoring_function_with_mixed_case_stored_column() {
        for (stored_name, generated_name) in [("_Distance", "_distance"), ("_Score", "_score")] {
            let base = Arc::new(
                Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
                    stored_name,
                    DataType::Float64,
                    true,
                )]))
                .unwrap(),
            );
            let expression = format!("coalesce(1 - {generated_name}, 0)");
            let plan =
                ProjectionPlan::from_expressions(base, &[("normalized", expression.as_str())])
                    .unwrap();
            let batch = RecordBatch::try_from_iter([(
                generated_name,
                Arc::new(Float32Array::from(vec![Some(0.25), None])) as ArrayRef,
            )])
            .unwrap();

            let physical_exprs = plan.to_physical_exprs(batch.schema().as_ref()).unwrap();
            let values = physical_exprs[0]
                .0
                .evaluate(&batch)
                .unwrap()
                .into_array(batch.num_rows())
                .unwrap();
            assert_eq!(values.as_ref(), &Float32Array::from(vec![0.75, 0.0]));
        }
    }

    #[test]
    fn test_scoring_column_function_expression() {
        for scoring_column in ["_distance", "_score"] {
            let expression = format!("coalesce(1 - {scoring_column}, 0)");
            let plan = ProjectionPlan::from_expressions(
                Arc::new(Schema::default()),
                &[("normalized", expression.as_str())],
            )
            .unwrap();
            let batch = RecordBatch::try_from_iter([(
                scoring_column,
                Arc::new(Float32Array::from(vec![Some(0.25), None])) as ArrayRef,
            )])
            .unwrap();

            let physical_exprs = plan.to_physical_exprs(batch.schema().as_ref()).unwrap();
            let values = physical_exprs[0]
                .0
                .evaluate(&batch)
                .unwrap()
                .into_array(batch.num_rows())
                .unwrap();
            assert_eq!(values.as_ref(), &Float32Array::from(vec![0.75, 0.0]));
        }
    }

    #[tokio::test]
    async fn test_coalesce_in_column_map() {
        // Regression test: `coalesce` in a column-map expression used to fail with
        // "coalesce should have been simplified to case" because the parsed expression
        // was passed straight to `create_physical_expr` without running the simplifier.
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("col_a", DataType::Int64, true),
            ArrowField::new("col_b", DataType::Int64, true),
        ]));
        let base_schema = Schema::try_from(arrow_schema.as_ref()).unwrap();
        let base = Arc::new(base_schema);

        let plan =
            ProjectionPlan::from_expressions(base, &[("foo", "coalesce(col_a, col_b)")]).unwrap();

        let batch = RecordBatch::try_new(
            arrow_schema,
            vec![
                Arc::new(Int64Array::from(vec![Some(1), None, Some(3), None])),
                Arc::new(Int64Array::from(vec![Some(10), Some(20), None, None])),
            ],
        )
        .unwrap();

        let projected = plan.project_batch(batch).await.unwrap();
        let foo = projected
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(
            foo.iter().collect::<Vec<_>>(),
            vec![Some(1), Some(20), Some(3), None],
        );
    }

    #[test]
    fn test_output_schema_preserves_json_extension_metadata() {
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            json_field("meta", true),
        ]);
        let base_schema = Schema::try_from(&arrow_schema).unwrap();
        let base = Arc::new(base_schema.clone());

        let plan = ProjectionPlan::from_schema(base, &base_schema).unwrap();

        let physical = plan.physical_projection.to_arrow_schema();
        assert!(is_json_field(physical.field_with_name("meta").unwrap()));

        let output = plan.output_schema().unwrap();
        let output_field = output.field_with_name("meta").unwrap();
        assert!(is_json_field(output_field));
    }

    #[rstest::rstest]
    #[case::plain("plain")]
    #[case::embedded_backtick("a`b")]
    #[case::quoted_name("`a`")]
    #[case::quoted_system_name("`_rowaddr`")]
    fn test_from_schema_preserves_literal_names(#[case] name: &str) {
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new(name, DataType::Int32, false),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        let plan = ProjectionPlan::from_schema(Arc::new(schema.clone()), &schema).unwrap();

        assert_eq!(plan.physical_projection.to_arrow_schema(), arrow_schema);
        assert!(!plan.physical_projection.with_row_addr);
        assert_eq!(plan.output_schema().unwrap().as_ref(), &arrow_schema);
    }

    fn nested_base_schema() -> Schema {
        Schema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new(
                "meta",
                DataType::Struct(Fields::from(vec![
                    ArrowField::new("a", DataType::Int32, true),
                    ArrowField::new("b", DataType::Int32, true),
                ])),
                true,
            ),
        ]))
        .unwrap()
    }

    #[test]
    fn test_full_preserves_nested_ids_and_literal_output_names() {
        let mut schema = nested_base_schema();
        schema.fields[0].name = "a`b".into();
        schema.fields[0].id = 42;
        schema.fields[1].children[0].name = ROW_ID.into();
        let expected_ids = schema.field_ids().into_iter().collect::<HashSet<_>>();
        let plan = ProjectionPlan::full(Arc::new(schema)).unwrap();

        assert_eq!(plan.physical_projection.field_ids, expected_ids);
        assert!(!plan.physical_projection.with_row_id);
        assert_eq!(plan.requested_output_expr.len(), 2);
        for (output, name) in plan.requested_output_expr.iter().zip(["a`b", "meta"]) {
            assert_eq!(output.name, name);
            assert_eq!(output.expr, Expr::Column(Column::from_name(name)));
        }
    }

    #[test]
    fn test_full_preserves_unassigned_fields() {
        let mut base = nested_base_schema();
        base.fields[1].children.clear();
        let mut additions = nested_base_schema();
        additions.fields[1].children[0].name = ROW_ID.into();
        let mut merged = base.merge(&additions).unwrap();
        merged
            .extend(&[ArrowField::new("extra", DataType::Int32, true)])
            .unwrap();
        let expected = ArrowSchema::from(&merged);
        let plan = ProjectionPlan::full(Arc::new(merged)).unwrap();

        assert!(!plan.physical_projection.with_row_id);
        assert_eq!(plan.output_schema().unwrap(), expected);
    }

    #[test]
    fn test_full_resolves_virtual_columns_by_name() {
        let schema = Schema::try_from(&ArrowSchema::new(vec![
            ArrowField::new("value", DataType::Int32, false),
            ArrowField::new(ROW_ADDR, DataType::UInt64, false),
        ]))
        .unwrap();
        let value_id = schema.fields[0].id;
        let plan = ProjectionPlan::full(Arc::new(schema)).unwrap();

        assert!(plan.physical_projection.with_row_addr);
        assert_eq!(
            plan.physical_projection.field_ids,
            HashSet::from([value_id])
        );
    }

    /// A nested child the base does not have must be reported, not dropped.
    ///
    /// Only top-level names are checked before the projection is built, so
    /// `meta` passes and the walk then records every id beneath it. `c` carries
    /// a non-negative id the base never issued, which resolves to nothing: the
    /// caller asked for two children, silently got one.
    #[test]
    fn test_from_schema_rejects_a_nested_child_the_base_does_not_have() {
        let requested = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            "meta",
            DataType::Struct(Fields::from(vec![
                ArrowField::new("a", DataType::Int32, true),
                ArrowField::new("c", DataType::Int32, true),
            ])),
            true,
        )]))
        .unwrap();

        let error = ProjectionPlan::from_schema(Arc::new(nested_base_schema()), &requested)
            .expect_err("a nested child outside the base schema must be rejected");
        assert!(
            error.to_string().contains('c'),
            "the error should name the offending child: {error}"
        );
    }

    /// Ids must be resolved against the base, not trusted.
    ///
    /// A schema built on its own numbers from scratch, so `meta.b` here carries
    /// the id the base issued to `meta.a`. Taken at face value the projection
    /// reads the wrong column and reports no error at all.
    #[test]
    fn test_from_schema_resolves_independently_numbered_ids() {
        let requested = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            "meta",
            DataType::Struct(Fields::from(vec![ArrowField::new(
                "b",
                DataType::Int32,
                true,
            )])),
            true,
        )]))
        .unwrap();
        let base_schema = nested_base_schema();
        // Numbered alone, `b` takes an id the base issued to a different field.
        let requested_b = requested.fields[0].children[0].id;
        let base_b = base_schema.fields[1].children[1].id;
        assert_ne!(
            requested_b, base_b,
            "the requested id must differ from the base's for this to bite"
        );

        let plan = ProjectionPlan::from_schema(Arc::new(base_schema), &requested).unwrap();
        let projected = plan.physical_projection.to_bare_schema();
        assert_eq!(
            projected.fields[0]
                .children
                .iter()
                .map(|child| child.name.as_str())
                .collect::<Vec<_>>(),
            vec!["b"],
            "the projection must follow the requested name, not the colliding id"
        );
    }

    #[test]
    fn test_inlinable_derived_columns_with_wide_schema() {
        let arrow_schema = ArrowSchema::new(
            (0..512)
                .map(|i| ArrowField::new(format!("c{i}"), DataType::Int32, true))
                .collect::<Vec<_>>(),
        );
        let base = Arc::new(Schema::try_from(&arrow_schema).unwrap());
        let mut plan = ProjectionPlan::full(base).unwrap();

        assert!(
            inlinable_derived_columns(&plan, &arrow_schema)
                .unwrap()
                .is_empty()
        );

        plan.requested_output_expr.push(OutputColumn {
            name: "alias_c0".to_string(),
            expr: Expr::Column(Column::from_name("c0")),
        });
        let definitions = inlinable_derived_columns(&plan, &arrow_schema).unwrap();
        assert_eq!(definitions.len(), 1);
        assert!(definitions.contains_key("alias_c0"));
    }
}
