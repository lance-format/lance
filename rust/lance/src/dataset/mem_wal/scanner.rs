// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! LSM Scanner - Unified scanner for LSM tree data
//!
//! This module provides scanners that read from multiple data sources
//! in an LSM tree architecture:
//! - Base table (compacted data)
//! - SSTables (persisted but not yet compacted)
//! - Active MemTable (in-memory buffer)
//!
//! The scanner handles deduplication by primary key, keeping the newest
//! version based on generation number and row address.
//!
//! ## Supported Query Types
//!
//! - **Scan**: Full table scan with deduplication
//! - **Point Lookup**: Primary key-based lookup with bloom filter optimization
//! - **Vector Search**: KNN search with staleness detection
//!
//! ## Example
//!
//! ```ignore
//! use lance::dataset::mem_wal::scanner::LsmScanner;
//!
//! let scanner = LsmScanner::new(base_table, shard_snapshots, vec!["pk".to_string()])
//!     .project(&["id", "name"])?
//!     .filter("id > 10")?
//!     .limit(Some(100), None)?;
//!
//! let stream = scanner.try_into_stream().await?;
//! ```

use std::ops::ControlFlow;
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, GenericListArray, OffsetSizeTrait, cast::AsArray,
    types::Float32Type,
};
use arrow_schema::{DataType, Field, Fields, Schema as ArrowSchema};
use datafusion::common::ToDFSchema;
use datafusion::execution::context::SessionState;
use datafusion::prelude::{Expr, SessionContext};
use datafusion::sql::sqlparser::ast::{
    AccessExpr, Expr as SqlExpr, FunctionArguments, Ident, ObjectNamePart, Query, VisitMut,
    VisitorMut,
};
use lance_arrow::FieldExt;
use lance_arrow::floats::{FloatType, coerce_float_vector};
use lance_core::datatypes::{
    BLOB_V2_DESC_FIELD, BLOB_V2_DESC_TYPE, BLOB_V2_PREPARED_TYPE, LANCE_FIELD_ID_KEY,
};
use lance_core::{Error, Result};
use lance_datafusion::planner::resolve_column;
use lance_linalg::distance::DistanceType;

mod block_list;
mod builder;
mod collector;
mod count;
mod data_source;
pub mod exec;
mod fts_search;
mod generation_read;
mod planner;
mod point_lookup;
mod projection;
pub(crate) mod sstable_cache;
mod vector_search;

#[cfg(test)]
mod append_only_tests;
#[cfg(test)]
mod overlay_tests;

pub use block_list::write_pk_sidecar;
pub use builder::LsmScanner;
pub use collector::{
    ActiveMemTableRef, InMemoryMemTableRef, InMemoryMemTables, LsmDataSourceCollector,
};
pub use data_source::{FreshTierWatermark, LsmDataSource, LsmGeneration, ShardSnapshot, SsTable};
pub use fts_search::{LsmFtsSearchPlanner, SCORE_COLUMN};
pub use point_lookup::LsmPointLookupPlanner;
pub use projection::DISTANCE_COLUMN;
pub use sstable_cache::{DatasetCache, SsTableCache, SsTableWarmer, sstable_dataset_builder};
pub use vector_search::LsmVectorSearchPlanner;
#[doc(hidden)]
pub use vector_search::{
    MemWalEligibleVectorsExec, MultivectorColumnKind, MultivectorQueryValidation,
    allocate_scoring_column_name, classify_multivector_column, extract_multivector_list_column,
    filter_multivector_batch, filter_multivector_list, gather_fsl_tokens,
    validate_multivector_query,
};
pub(in crate::dataset::mem_wal) use vector_search::{
    collect_eligible_multivector_indices, eligible_fsl_mask, resolve_field_in_schema,
    resolve_vector_with_parent_nulls, validate_multivector_distance_type,
};

/// Rewrite Blob v2 fields in an Arrow schema to their `Dataset::scan()`
/// descriptor view, preserving nullability and any [`LANCE_FIELD_ID_KEY`].
pub(super) fn unload_blob_v2_schema(schema: &ArrowSchema) -> ArrowSchema {
    fn unload_field(field: &Field) -> Field {
        if field.is_blob_v2() {
            let mut metadata = BLOB_V2_DESC_FIELD.metadata().clone();
            if let Some(id) = field.metadata().get(LANCE_FIELD_ID_KEY) {
                metadata.insert(LANCE_FIELD_ID_KEY.to_string(), id.clone());
            }
            return Field::new(
                field.name().as_str(),
                BLOB_V2_DESC_TYPE.clone(),
                field.is_nullable(),
            )
            .with_metadata(metadata);
        }
        let data_type = match field.data_type() {
            DataType::Struct(children) => {
                DataType::Struct(children.iter().map(|c| Arc::new(unload_field(c))).collect())
            }
            DataType::List(item) => DataType::List(Arc::new(unload_field(item))),
            DataType::LargeList(item) => DataType::LargeList(Arc::new(unload_field(item))),
            _ => return field.clone(),
        };
        field.clone().with_data_type(data_type)
    }

    let fields: Vec<Field> = schema.fields().iter().map(|f| unload_field(f)).collect();
    ArrowSchema::new_with_metadata(fields, schema.metadata().clone())
}

/// The inverse of [`unload_blob_v2_schema`] for a memtable: Blob v2 fields in
/// the writer-prepared layout its batches hold, each under its own field id.
pub(super) fn load_prepared_blob_v2_schema(schema: &ArrowSchema) -> ArrowSchema {
    fn load_field(field: &Field) -> Field {
        if field.is_blob_v2() {
            return field.clone().with_data_type(BLOB_V2_PREPARED_TYPE.clone());
        }
        let data_type = match field.data_type() {
            DataType::Struct(children) => {
                DataType::Struct(children.iter().map(|c| Arc::new(load_field(c))).collect())
            }
            DataType::List(item) => DataType::List(Arc::new(load_field(item))),
            DataType::LargeList(item) => DataType::LargeList(Arc::new(load_field(item))),
            _ => return field.clone(),
        };
        field.clone().with_data_type(data_type)
    }

    let fields: Vec<Field> = schema.fields().iter().map(|f| load_field(f)).collect();
    ArrowSchema::new_with_metadata(fields, schema.metadata().clone())
}

/// Quotes the unquoted column names in a parsed filter as the columns they
/// refer to. DataFusion would lowercase them, and so miss a mixed-case column.
struct QuoteColumnNames<'a> {
    columns: &'a Fields,
    state: &'a SessionState,
    /// How many subqueries the visit is inside. Their names are left alone, as
    /// they may refer to what the subquery itself defines.
    subquery_depth: usize,
}

impl QuoteColumnNames<'_> {
    fn quote(&self, ident: &mut Ident) {
        if ident.quote_style.is_none()
            && let Some(column) = resolve_column(self.columns, &ident.value)
        {
            ident.value.clone_from(column.name());
            ident.quote_style = Some('"');
        }
    }
}

impl VisitorMut for QuoteColumnNames<'_> {
    type Break = ();

    fn pre_visit_query(&mut self, _query: &mut Query) -> ControlFlow<()> {
        self.subquery_depth += 1;
        ControlFlow::Continue(())
    }

    fn post_visit_query(&mut self, _query: &mut Query) -> ControlFlow<()> {
        self.subquery_depth -= 1;
        ControlFlow::Continue(())
    }

    fn pre_visit_expr(&mut self, expr: &mut SqlExpr) -> ControlFlow<()> {
        if self.subquery_depth > 0 {
            return ControlFlow::Continue(());
        }
        match expr {
            SqlExpr::Identifier(ident) => self.quote(ident),
            // Only the first part is a column. The rest are struct children.
            SqlExpr::CompoundIdentifier(idents) => {
                if let Some(ident) = idents.first_mut() {
                    self.quote(ident);
                }
            }
            // `User` and a few other SQL keywords parse as calls without
            // parentheses. DataFusion reads one as a column unless it names a
            // function, as `current_date` does.
            SqlExpr::Function(function) if matches!(function.args, FunctionArguments::None) => {
                if let [ObjectNamePart::Identifier(ident)] = function.name.0.as_mut_slice()
                    && !self
                        .state
                        .scalar_functions()
                        .contains_key(&ident.value.to_ascii_lowercase())
                {
                    self.quote(ident);
                }
            }
            // In `a.b[1]`, `b` is visited next as an identifier of its own.
            // Quote it as DataFusion reads it, so it is not taken for a column.
            SqlExpr::CompoundFieldAccess { access_chain, .. } => {
                for access in access_chain {
                    if let AccessExpr::Dot(SqlExpr::Identifier(ident)) = access
                        && ident.quote_style.is_none()
                    {
                        ident.value.make_ascii_lowercase();
                        ident.quote_style = Some('"');
                    }
                }
            }
            _ => {}
        }
        ControlFlow::Continue(())
    }
}

fn quote_column_names(expr: &mut SqlExpr, columns: &Fields, state: &SessionState) {
    let mut names = QuoteColumnNames {
        columns,
        state,
        subquery_depth: 0,
    };
    // Walk operators with a stack, as DataFusion does: `a = 1 OR a = 2 OR ..`
    // nests one level per operator, and visiting it would recurse as deep.
    let mut pending = vec![expr];
    while let Some(expr) = pending.pop() {
        match expr {
            SqlExpr::BinaryOp { left, right, .. } => {
                pending.push(left);
                pending.push(right);
            }
            SqlExpr::Nested(inner) | SqlExpr::UnaryOp { expr: inner, .. } => pending.push(inner),
            _ => {
                let _ = expr.visit(&mut names);
            }
        }
    }
}

/// Parse a SQL filter expression against a MemWAL source schema.
///
/// An unquoted column name refers to the column [`resolve_column`] finds: the
/// exact match, or else the first one in schema order ignoring case. A dataset
/// scan does the same, except that it only matches SQL keywords such as `USER`
/// exactly. Here, a name in double quotes or backticks matches exactly.
/// Unquoted struct children are lowercased: `info.Score` reads `score`.
pub fn parse_filter_expr(schema: &ArrowSchema, filter_expr: &str) -> Result<Expr> {
    let df_schema = unload_blob_v2_schema(schema)
        .to_dfschema()
        .map_err(|e| Error::invalid_input(format!("Failed to create DFSchema: {}", e)))?;
    let state = SessionContext::new().state();
    let dialect = state.config_options().sql_parser.dialect;
    state
        .sql_to_expr_with_alias(filter_expr, &dialect)
        .and_then(|mut sql_expr| {
            quote_column_names(&mut sql_expr.expr, df_schema.as_arrow().fields(), &state);
            state.create_logical_expr_from_sql_expr(sql_expr, &df_schema)
        })
        .map_err(|e| Error::invalid_input(format!("Failed to parse filter expression: {}", e)))
}

pub(crate) fn validate_overfetch_factor(factor: f64) -> Result<f64> {
    if !factor.is_finite() || factor < 1.0 {
        return Err(Error::invalid_input(format!(
            "overfetch_factor must be finite and at least 1.0, got {}",
            factor
        )));
    }
    Ok(factor)
}

/// The search selected by a MemWAL scanner builder's state setters.
pub(crate) enum SearchQuery<'a, V, F> {
    Scan,
    Vector(&'a V),
    FullText(&'a F),
}

/// The vector and full-text queries configured on a MemWAL scanner builder.
///
/// The public setters are state setters: a caller may call either one first,
/// and both may be present before planning. Keeping both slots together
/// makes the deferred mutual-exclusion rule and its single dispatch point
/// shared by the LSM and MemTable scanners.
#[derive(Clone, Debug)]
pub(crate) struct SearchState<V, F> {
    vector: Option<V>,
    full_text: Option<F>,
}

impl<V, F> Default for SearchState<V, F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V, F> SearchState<V, F> {
    pub(crate) fn new() -> Self {
        Self {
            vector: None,
            full_text: None,
        }
    }

    pub(crate) fn set_vector(&mut self, query: V) {
        self.vector = Some(query);
    }

    pub(crate) fn set_full_text(&mut self, query: F) {
        self.full_text = Some(query);
    }

    #[cfg(test)]
    pub(crate) fn vector(&self) -> Option<&V> {
        self.vector.as_ref()
    }

    pub(crate) fn vector_mut(&mut self) -> Option<&mut V> {
        self.vector.as_mut()
    }

    pub(crate) fn full_text_mut(&mut self) -> Option<&mut F> {
        self.full_text.as_mut()
    }

    pub(crate) fn has_search(&self) -> bool {
        self.vector.is_some() || self.full_text.is_some()
    }

    /// Resolve the configured searches into the one plan they select.
    ///
    /// The two queries are rejected together here, at plan time, rather than
    /// by the second setter, so both setters keep their existing state-setter
    /// behavior. `combined_error` carries each scanner's existing public error
    /// text.
    pub(crate) fn resolve(&self, combined_error: &str) -> Result<SearchQuery<'_, V, F>> {
        match (self.vector.as_ref(), self.full_text.as_ref()) {
            (Some(_), Some(_)) => Err(Error::invalid_input(combined_error.to_string())),
            (Some(vector), None) => Ok(SearchQuery::Vector(vector)),
            (None, Some(full_text)) => Ok(SearchQuery::FullText(full_text)),
            (None, None) => Ok(SearchQuery::Scan),
        }
    }
}

/// Validate that a query vector array contains neither outer nulls nor child
/// element nulls within its active slice.
pub(crate) fn validate_query_non_null(query: &dyn Array) -> Result<()> {
    use arrow_array::cast::AsArray;
    use arrow_schema::DataType;

    if query.null_count() != 0 {
        return Err(Error::invalid_input(
            "query vector must be non-null".to_string(),
        ));
    }
    let has_child_nulls = match query.data_type() {
        DataType::FixedSizeList(_, _) => {
            let fsl = query.as_fixed_size_list();
            (0..fsl.len()).any(|i| fsl.value(i).null_count() != 0)
        }
        DataType::List(_) => {
            let list = query.as_list::<i32>();
            (0..list.len()).any(|i| {
                let sub = list.value(i);
                sub.null_count() != 0
                    || sub
                        .as_fixed_size_list_opt()
                        .is_some_and(|fsl| (0..fsl.len()).any(|j| fsl.value(j).null_count() != 0))
            })
        }
        DataType::LargeList(_) => {
            let list = query.as_list::<i64>();
            (0..list.len()).any(|i| {
                let sub = list.value(i);
                sub.null_count() != 0
                    || sub
                        .as_fixed_size_list_opt()
                        .is_some_and(|fsl| (0..fsl.len()).any(|j| fsl.value(j).null_count() != 0))
            })
        }
        _ => false,
    };
    if has_child_nulls {
        return Err(Error::invalid_input(
            "query vector values must be non-null".to_string(),
        ));
    }
    Ok(())
}

/// Validate the `nearest` setter arguments shared by both MemWAL scanners.
pub(crate) fn validate_nearest_query(query: &dyn Array, k: usize) -> Result<()> {
    if k == 0 {
        return Err(Error::invalid_input("k must be positive".to_string()));
    }
    if query.is_empty() {
        return Err(Error::invalid_input(
            "query vector must have non-zero length".to_string(),
        ));
    }
    validate_query_non_null(query)
}

/// Coerce a non-null query for a Float16 column as the dataset scanner does.
pub(super) fn coerce_f16_query(query: ArrayRef) -> Result<ArrayRef> {
    match query.data_type() {
        DataType::Float16 => Ok(query),
        DataType::Float32 => Ok(coerce_float_vector(
            query.as_primitive::<Float32Type>(),
            FloatType::Float16,
        )?),
        dtype => Err(Error::invalid_input(format!(
            "Float16 vector column requires a Float16 or Float32 query, got {dtype}"
        ))),
    }
}

/// Resolved shape of a MemWAL vector column (`FixedSizeList<T, D>` for single
/// vectors, or `List<FixedSizeList<T, D>>` for multivectors).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::dataset::mem_wal) struct VectorColumnShape {
    pub(in crate::dataset::mem_wal) element: DataType,
    pub(in crate::dataset::mem_wal) dim: i32,
    pub(in crate::dataset::mem_wal) is_multivector: bool,
}

/// Resolve a top-level or nested struct vector column's element type,
/// dimension, and single- vs multivector shape in `schema`.
pub(in crate::dataset::mem_wal) fn resolve_vector_column_shape(
    schema: &ArrowSchema,
    column: &str,
) -> Result<VectorColumnShape> {
    let field = resolve_field_in_schema(schema, column)
        .ok_or_else(|| Error::invalid_input(format!("vector column '{}' not found", column)))?;
    let (element, dim, is_multivector) = match field.data_type() {
        DataType::FixedSizeList(item, dim) => (item.data_type().clone(), *dim, false),
        DataType::List(list_item) => match list_item.data_type() {
            DataType::FixedSizeList(item, dim) => (item.data_type().clone(), *dim, true),
            other => {
                return Err(Error::invalid_input(format!(
                    "column '{}' is not a valid vector or multivector column (got List<{:?}>)",
                    column, other
                )));
            }
        },
        other => {
            return Err(Error::invalid_input(format!(
                "column '{}' is not a fixed-size-list or multivector list column (got {:?})",
                column, other
            )));
        }
    };
    if dim <= 0 {
        return Err(Error::invalid_input(format!(
            "vector column '{}' must have positive dimension, got {}",
            column, dim
        )));
    }
    Ok(VectorColumnShape {
        element,
        dim,
        is_multivector,
    })
}

/// Validate that `distance_type` is supported for `shape` and `query_element`,
/// matching `DistanceType::batch` / `DistanceType::multivec` before any
/// eligibility or empty-source shortcuts can mask an unsupported metric.
pub(in crate::dataset::mem_wal) fn validate_vector_distance_type(
    distance_type: DistanceType,
    shape: &VectorColumnShape,
    query_element: &DataType,
) -> Result<()> {
    if shape.is_multivector {
        return validate_multivector_distance_type(distance_type, &shape.element);
    }
    if matches!(shape.element, DataType::Int16 | DataType::Int32)
        && query_element == &DataType::Int8
    {
        return if matches!(
            distance_type,
            DistanceType::L2 | DistanceType::Cosine | DistanceType::Dot
        ) {
            Ok(())
        } else {
            Err(Error::invalid_input(format!(
                "Distance type {} does not support {} vectors with Int8 query",
                distance_type, shape.element
            )))
        };
    }
    crate::index::vector::utils::validate_distance_type_for(distance_type, &shape.element)
}

fn flatten_list_query<O: OffsetSizeTrait>(
    query: &GenericListArray<O>,
    column: &str,
    dim: usize,
) -> Result<ArrayRef> {
    let offsets = query.value_offsets();
    for (index, bounds) in offsets.windows(2).enumerate() {
        let query_dim = bounds[1] - bounds[0];
        if query_dim.to_usize() != Some(dim) {
            return Err(Error::invalid_input(format!(
                "query dim({query_dim:?}) doesn't match the column {column} vector dim({dim}) at query index {index}"
            )));
        }
    }
    let (Some(start), Some(end)) = (offsets[0].to_usize(), offsets[query.len()].to_usize()) else {
        return Err(Error::invalid_input(format!(
            "query offsets for column {column} do not fit in usize"
        )));
    };
    Ok(query.values().slice(start, end - start))
}

/// Normalize and validate a query vector against `shape` into a
/// `FixedSizeListArray` of width `shape.dim`.
///
/// - Single-vector columns accept a flat primitive array of length `dim` or a
///   1-row `FixedSizeListArray`, preserving legacy `Int8` queries against
///   `Float32`/`Int16`/`Int32` columns alongside `Float32 -> Float16|Float64`
///   coercion.
/// - Multivector columns accept a 1-token flat primitive array, a `>= 1`-row
///   `FixedSizeListArray`, or a `List`/`LargeList` of primitive tokens of
///   length `dim`, with strict element validation (`Float16|Float32|Float64|UInt8`
///   and `Float32 -> Float16|Float64` coercion).
pub(in crate::dataset::mem_wal) fn normalize_vector_query_to_fsl(
    query: &dyn Array,
    shape: &VectorColumnShape,
    column: &str,
) -> Result<FixedSizeListArray> {
    if query.is_empty() {
        return Err(Error::invalid_input(
            "query vector must have non-zero length".to_string(),
        ));
    }
    validate_query_non_null(query)?;
    let dim = usize::try_from(shape.dim).map_err(|_| {
        Error::invalid_input(format!(
            "vector column '{}' has invalid dimension {}",
            column, shape.dim
        ))
    })?;

    let flat_values: ArrayRef = if !shape.is_multivector {
        match query.data_type() {
            DataType::FixedSizeList(_, _) => {
                let fsl = query.as_fixed_size_list();
                if fsl.len() != 1 {
                    return Err(Error::invalid_input(format!(
                        "single-vector search on column '{column}' expects a single query vector, got {} rows",
                        fsl.len()
                    )));
                }
                if fsl.value_length() != shape.dim {
                    return Err(Error::invalid_input(format!(
                        "query vector dimension {} does not match column dimension {} for '{}'",
                        fsl.value_length(),
                        shape.dim,
                        column
                    )));
                }
                fsl.value(0)
            }
            DataType::List(_) | DataType::LargeList(_) => {
                return Err(Error::invalid_input(format!(
                    "single-vector search on column '{column}' does not support list query type {:?}",
                    query.data_type()
                )));
            }
            _ => {
                if query.len() != dim {
                    return Err(Error::invalid_input(format!(
                        "query vector dimension {} does not match column dimension {} for '{}'",
                        query.len(),
                        shape.dim,
                        column
                    )));
                }
                query.slice(0, query.len())
            }
        }
    } else {
        match query.data_type() {
            DataType::FixedSizeList(_, _) => {
                let fsl = query.as_fixed_size_list();
                if fsl.value_length() != shape.dim {
                    return Err(Error::invalid_input(format!(
                        "query vector dimension {} does not match column dimension {} for '{}'",
                        fsl.value_length(),
                        shape.dim,
                        column
                    )));
                }
                // FixedSizeListArray slicing also slices its child values buffer.
                fsl.values().clone()
            }
            DataType::List(_) => flatten_list_query(query.as_list::<i32>(), column, dim)?,
            DataType::LargeList(_) => flatten_list_query(query.as_list::<i64>(), column, dim)?,
            _ => {
                if query.len() != dim {
                    return Err(Error::invalid_input(format!(
                        "query vector dimension {} does not match column dimension {} for '{}'",
                        query.len(),
                        shape.dim,
                        column
                    )));
                }
                query.slice(0, query.len())
            }
        }
    };

    if flat_values.is_empty() {
        return Err(Error::invalid_input(
            "query vector must have non-zero length".to_string(),
        ));
    }
    if flat_values.null_count() != 0 {
        return Err(Error::invalid_input(
            "query vector values must be non-null".to_string(),
        ));
    }

    if shape.is_multivector
        && !matches!(
            shape.element,
            DataType::Float16 | DataType::Float32 | DataType::Float64 | DataType::UInt8
        )
    {
        return Err(Error::invalid_input(format!(
            "Multivector column '{}' has unsupported element type {}",
            column, shape.element
        )));
    }

    let coerced = match (&shape.element, flat_values.data_type()) {
        (elem, q) if elem == q => flat_values,
        (elem, DataType::Float32) if elem.is_floating() => coerce_float_vector(
            flat_values.as_primitive::<Float32Type>(),
            FloatType::try_from(elem)?,
        )?,
        (DataType::Float32 | DataType::Int16 | DataType::Int32, DataType::Int8)
            if !shape.is_multivector =>
        {
            flat_values
        }
        (elem, q) => {
            return Err(Error::invalid_input(format!(
                "Column '{}' has element type {} and the query vector is {}",
                column, elem, q
            )));
        }
    };

    Ok(FixedSizeListArray::try_new(
        Arc::new(Field::new("item", coerced.data_type().clone(), true)),
        shape.dim,
        coerced,
        None,
    )?)
}

/// Reject multi-row `FixedSizeList` and `List`/`LargeList` queries when `column`
/// cannot be resolved in the target schema (e.g., schema evolution) so callers
/// fail closed instead of silently treating an unresolved column as empty.
pub(in crate::dataset::mem_wal) fn reject_unresolved_multivector_query(
    query: &dyn Array,
    column: &str,
) -> Result<()> {
    match query.data_type() {
        DataType::FixedSizeList(_, _) if query.len() != 1 => Err(Error::invalid_input(format!(
            "vector column '{}' not found in schema; multi-row FixedSizeList query ({} rows) cannot be dispatched",
            column,
            query.len()
        ))),
        DataType::List(_) | DataType::LargeList(_) => Err(Error::invalid_input(format!(
            "vector column '{}' not found in schema; list query cannot be dispatched",
            column
        ))),
        _ => Ok(()),
    }
}
