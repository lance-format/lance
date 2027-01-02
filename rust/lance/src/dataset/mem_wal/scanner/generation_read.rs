// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Reading a flushed generation under the table's current schema.
//!
//! A flushed generation is a Lance dataset of its own, written under whatever
//! the table's schema was at the time. The names it stores are therefore its
//! own: a rename since the freeze moved the table's name and left the file
//! holding the old one, and only field ids relate the two. Every read path —
//! scan, point lookup, vector search, full-text search — goes through
//! [`GenerationRead`] so they resolve a generation the same way.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_schema::{DataType, Field, Fields, Schema, SchemaRef};
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{DFSchema, ScalarValue};
use datafusion::execution::context::ExecutionProps;
use datafusion::logical_expr::physical_planning_context::PhysicalPlanningContext;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::prelude::Expr;
use datafusion_physical_expr::create_physical_expr;
use lance_core::datatypes::format_field_path_minimal;
use lance_core::is_system_column;
use lance_core::{Error, Result};
use lance_datafusion::planner::Planner;

use super::exec::ReconcileExec;
use super::projection::{is_auto_managed, resolve_data_fields_or_drop, top_level_of};
use super::{load_prepared_blob_v2_schema, unload_blob_v2_schema};
use crate::blob::logical_to_prepared_blob_schema;
use crate::dataset::mem_wal::reconcile::{Plan, field_id_of, without_field_id};
use crate::dataset::mem_wal::{TOMBSTONE, arrow_schema_with_field_ids};

/// One flushed generation, read under the table's schema.
///
/// Answers what to project ([`Self::stored_projection`]), whether a predicate
/// can be pushed down and under which names ([`Self::to_stored`]), and how to
/// bring the result back to the table's names ([`Self::reconcile`]).
///
/// # Invariant
///
/// A field id must name the same column for as long as any generation holds it.
/// A dataset migrated with
/// [`Dataset::migrate_to_non_reusable_field_ids`](crate::Dataset::migrate_to_non_reusable_field_ids)
/// never reuses ids. Without that, a column added after a drop can get the
/// dropped column's id, and reads then return the dropped column's values for
/// it. Drain generations before such a drop and add.
pub(super) struct GenerationRead {
    /// The generation's own schema, carrying its field ids.
    stored_schema: Schema,
    /// The table's name for a column → the name this generation stores it
    /// under, matched by field id. Kept as names because scan projections and
    /// predicates refer to columns by name. Columns the table no longer has are
    /// absent.
    names: HashMap<String, String>,
    /// The stored names that belong to one of the table's columns.
    stored_columns: HashSet<String>,
    /// Like `names`, but for full-text paths.
    fts_names: HashMap<String, String>,
    /// The table's schema, also carrying field ids.
    table_schema: SchemaRef,
    pk_columns: Vec<String>,
    /// The columns this read produces, in order, each under the name the
    /// table gives it. Not only what the caller asked for --
    /// [`Self::also_produce`] adds what a deferred predicate needs.
    projection: Vec<String>,
}

impl GenerationRead {
    /// `projection` is what the caller asks for, under the table's names.
    pub(super) fn new(
        dataset_schema: &lance_core::datatypes::Schema,
        table_schema: &SchemaRef,
        pk_columns: &[String],
        projection: Vec<String>,
    ) -> Self {
        Self::from_stored(
            unload_blob_v2_schema(&arrow_schema_with_field_ids(dataset_schema)),
            table_schema,
            pk_columns,
            projection,
        )
    }

    /// [`Self::new`], with blob columns as the writer-prepared layout a lookup
    /// that keeps blob payload references produces.
    pub(super) fn with_prepared_blobs(
        dataset_schema: &lance_core::datatypes::Schema,
        table_schema: &SchemaRef,
        pk_columns: &[String],
        projection: Vec<String>,
    ) -> Result<Self> {
        Ok(Self::from_stored(
            logical_to_prepared_blob_schema(&arrow_schema_with_field_ids(dataset_schema))?,
            table_schema,
            pk_columns,
            projection,
        ))
    }

    /// Read a memtable under the table's schema.
    ///
    /// A memtable keeps the schema it was created with, so one created before a
    /// schema change resolves like a flushed generation does.
    pub(super) fn for_memtable(
        memtable_schema: &Schema,
        table_schema: &SchemaRef,
        pk_columns: &[String],
        projection: Vec<String>,
    ) -> Self {
        Self::from_stored(
            unload_blob_v2_schema(memtable_schema),
            table_schema,
            pk_columns,
            projection,
        )
    }

    /// [`Self::for_memtable`], for rows gathered as the memtable stores them:
    /// blob columns in the writer-prepared layout. `memtable_schema` is the
    /// one the memtable scans under, which shows a blob as its descriptor.
    pub(super) fn for_prepared_memtable(
        memtable_schema: &Schema,
        table_schema: &SchemaRef,
        pk_columns: &[String],
        projection: Vec<String>,
    ) -> Result<Self> {
        Ok(Self::from_stored(
            load_prepared_blob_v2_schema(memtable_schema),
            table_schema,
            pk_columns,
            projection,
        ))
    }

    /// The whole stored columns [`Self::stored_projection`] names, as the
    /// generation declares them.
    pub(super) fn stored_columns(&self) -> Result<SchemaRef> {
        let mut fields: Vec<Field> = Vec::new();
        for name in self.stored_projection() {
            let column = top_level_of(name)?;
            if fields.iter().all(|field| field.name() != &column) {
                fields.push(self.stored_schema.field_with_name(&column)?.clone());
            }
        }
        Ok(Arc::new(Schema::new(fields)))
    }

    fn from_stored(
        stored_schema: Schema,
        table_schema: &SchemaRef,
        pk_columns: &[String],
        projection: Vec<String>,
    ) -> Self {
        let (names, fts_names) = stored_names(&stored_schema, table_schema);
        let stored_columns = stored_schema
            .fields()
            .iter()
            .map(|field| field.name())
            .filter(|name| names.contains_key(&format_field_path_minimal(&[name])))
            .cloned()
            .collect();
        // Invert once so a lookup is a map get, not a scan.
        let invert = |m: HashMap<String, String>| {
            m.into_iter()
                .map(|(stored, in_table)| (in_table, stored))
                .collect::<HashMap<_, _>>()
        };
        let (names, fts_names) = (invert(names), invert(fts_names));
        let (table_schema, pk_columns) = (Arc::clone(table_schema), pk_columns.to_vec());
        Self {
            stored_schema,
            names,
            fts_names,
            stored_columns,
            table_schema,
            pk_columns,
            projection,
        }
    }

    /// The generation's name for `column`. `column` is the table's name for it.
    pub(super) fn stored_name(&self, column: &str) -> Option<&str> {
        self.names.get(column).map(String::as_str)
    }

    /// [`Self::stored_name`] for a full-text path, which leaves out a list's
    /// element name. A separate map because a struct child named `item` inside
    /// a list has the same path as the list element.
    pub(super) fn stored_fts_name(&self, column: &str) -> Option<&str> {
        self.fts_names.get(column).map(String::as_str)
    }

    /// The primary key columns under this generation's names.
    ///
    /// Primary key columns cannot be added or dropped, so a missing one is an
    /// error.
    pub(super) fn stored_pk_columns(&self) -> Result<Vec<String>> {
        self.pk_columns
            .iter()
            .map(|pk| {
                self.stored_name(pk).map(str::to_string).ok_or_else(|| {
                    Error::internal(format!(
                        "primary key column `{pk}` is not stored by a generation of this table"
                    ))
                })
            })
            .collect()
    }

    /// Also produce `column`, which the caller needs even though it did not ask
    /// for it — a predicate that runs after reconciliation reads its columns
    /// from this scan.
    pub(super) fn also_produce(&mut self, column: &str) {
        if !self.projection.iter().any(|w| w == column) {
            self.projection.push(column.to_string());
        }
    }

    /// What to project from the file: the projected columns under the names it
    /// has.
    /// A column it never stored is dropped here and filled in by
    /// [`Self::reconcile`].
    pub(super) fn stored_projection(&self) -> Vec<&str> {
        self.projection
            .iter()
            .filter_map(|name| {
                self.stored_name(name)
                    .or_else(|| self.stored_system_column(name))
            })
            .collect()
    }

    /// A system column (`_tombstone`, `_rowaddr`) is not one of the table's, so
    /// no field id relates it; the generation stores it under the name it is
    /// asked for, or not at all.
    fn stored_system_column(&self, name: &str) -> Option<&str> {
        (is_system_column(name) || name == TOMBSTONE)
            .then(|| self.stored_schema.field_with_name(name).ok())
            .flatten()
            .map(|f| f.name().as_str())
    }

    /// `expr` with each column reference moved to the name this generation
    /// stores it under, so it can be pushed into the generation's own scan.
    ///
    /// `None` when the generation does not store a referenced column, or stores
    /// it under a different shape; the predicate then runs above the
    /// reconciliation instead. A nested reference names its parent (`info.a`
    /// refers to `info`), and a child rename does not move the parent's name, so
    /// the parent's whole type is compared rather than its name.
    pub(super) fn to_stored(&self, expr: &Expr) -> Option<Expr> {
        let refs = expr.column_refs();
        let names = refs
            .iter()
            .map(|c| {
                let stored = self.stored_filter_field(&c.name)?;
                let declared = self.table_schema.field_with_name(&c.name).ok()?;
                // Comparing the full Arrow type also checks nested field ids and renames.
                (stored.data_type() == declared.data_type())
                    .then_some((c.name.as_str(), stored.name()))
            })
            .collect::<Option<HashMap<_, _>>>()?;
        expr.clone()
            .transform(|e| match e {
                Expr::Column(mut c) => {
                    c.name = names[c.name.as_str()].clone();
                    Ok(Transformed::yes(Expr::Column(c)))
                }
                other => Ok(Transformed::no(other)),
            })
            .map(|t| t.data)
            .ok()
    }

    /// Split `filter` into the part this generation can answer under its own
    /// names and the part that has to run above the reconciliation.
    ///
    /// The deferred part reads its columns from this scan, so they are added to
    /// what the scan produces whether the caller asked for them or not. At most
    /// one of the two is `Some`: a predicate is pushed whole or deferred whole.
    pub(super) fn split_filter(&mut self, filter: Option<&Expr>) -> (Option<Expr>, Option<Expr>) {
        let pushed = filter.and_then(|expr| self.to_stored(expr));
        let deferred = filter.filter(|_| pushed.is_none()).cloned();
        if let Some(expr) = &deferred {
            for column in expr.column_refs() {
                self.also_produce(&format_field_path_minimal(&[&column.name]));
            }
        }
        (pushed, deferred)
    }

    /// Bind filters to the physical data while keeping homonymous search outputs
    /// available for ranking and element coordinates.
    pub(super) fn split_fts_filter(
        &mut self,
        filter: Option<&Expr>,
        computed_columns: &[&str],
    ) -> Result<(Option<Expr>, Option<Expr>)> {
        let filter = filter
            .map(|expr| {
                expr.clone().transform(|expr| {
                    // A field added after this generation reads as a typed NULL.
                    // Bind it here so the rest of the predicate can still read
                    // stored fields, including one sharing a search output's name.
                    if let Expr::Column(column) = &expr
                        && let Some(field) = self.missing_filter_field(&column.name)
                    {
                        return Ok(Transformed::yes(Expr::Literal(
                            ScalarValue::try_from(field.data_type())?,
                            None,
                        )));
                    }
                    Ok(Transformed::no(expr))
                })
            })
            .transpose()?;
        let filters = self.split_filter(filter.as_ref().map(|f| &f.data));

        // A computed output has no stored field id, even when the generation
        // contains a physical field with the same name.
        for &name in computed_columns {
            if self.stored_columns.remove(name) {
                for stored in self.stored_projection() {
                    if top_level_of(stored)? == name {
                        return Err(Error::invalid_input(format!(
                            "the scan requests both a stored and a computed column named {name}"
                        )));
                    }
                }
            }
        }
        Ok(filters)
    }

    /// A table field whose values this generation does not store.
    fn missing_filter_field(&self, name: &str) -> Option<&Field> {
        if self.stored_filter_field(name).is_none() && self.stored_system_column(name).is_none() {
            self.table_schema.field_with_name(name).ok()
        } else {
            None
        }
    }

    /// Whether a count can replace a null test without examining row data.
    pub(super) fn is_missing_nullable_count_field(&self, name: &str) -> bool {
        self.missing_filter_field(name).is_some_and(|field| {
            field.is_nullable() && self.stored_schema.field_with_name(name).ok().is_none_or(|stored| {
                // A namesake is only definitely a different field when both
                // sides have explicit identities.
                matches!((field_id_of(stored), field_id_of(field)), (Some(a), Some(b)) if a != b)
            })
        })
    }

    /// An expression names one top-level Arrow field. The mapping uses paths,
    /// which quote literal dots and backticks even in a single field name.
    fn stored_filter_field(&self, column: &str) -> Option<&Field> {
        let path = self.stored_name(&format_field_path_minimal(&[column]))?;
        let name = top_level_of(path).ok()?;
        self.stored_schema.field_with_name(&name).ok()
    }

    /// [`Self::reconcile`], then apply a filter that could only run once rows
    /// carry the table's names.
    pub(super) fn reconcile_above(
        &self,
        scan: Arc<dyn ExecutionPlan>,
        above: &Option<Expr>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let reconciled = self.reconcile(scan)?;
        match above {
            Some(expr) => {
                let expr = Planner::new(reconciled.schema()).optimize_expr(expr.clone())?;
                filter_above(reconciled, &expr)
            }
            None => Ok(reconciled),
        }
    }

    /// Bring the scan's output back to the table's names and shapes: renames
    /// followed, columns the generation never stored filled with nulls, nested
    /// columns rebuilt to the shape the table declares.
    ///
    /// `scan` may produce more than was asked for (`_rowaddr`, `_tombstone`);
    /// those pass through untouched, as does anything the generation has that
    /// the table does not.
    pub(super) fn reconcile(&self, scan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
        let source =
            self.with_only_table_field_ids(with_ids_from(&scan.schema(), &self.stored_schema));
        let target = self.target(&source)?;
        let plan = Plan::resolve(&source, &target, &self.pk_columns)?.emitting_plain_schema();
        if plan.is_identity() {
            return Ok(scan);
        }
        Ok(Arc::new(ReconcileExec::new(scan, Arc::new(plan))))
    }

    /// `source` keeping a field id only where the column is one of the
    /// table's, and stripping it everywhere else.
    ///
    /// A generation numbers its own columns in its own schema — `_tombstone`,
    /// and anything it holds that the table has since dropped — so those ids
    /// collide with whatever the table gave those numbers. Left in place, a
    /// column added to the table resolves to whichever of them happens to share
    /// its id.
    fn with_only_table_field_ids(&self, source: Schema) -> Schema {
        let fields: Vec<Field> = source
            .fields()
            .iter()
            .map(|field| match self.stored_columns.contains(field.name()) {
                true => field.as_ref().clone(),
                false => without_field_id(field),
            })
            .collect();
        Schema::new_with_metadata(fields, source.metadata().clone())
    }

    /// The schema [`Self::reconcile`] produces: the projected columns under the
    /// table's names, then whatever else the scan carries.
    ///
    /// Nullability comes from the source, not the table, because generations
    /// store non-key columns as nullable so a strict table can hold a tombstone.
    /// Each arm's canonical projection restores the table's nullability once
    /// tombstones are dropped.
    fn target(&self, source: &Schema) -> Result<SchemaRef> {
        // Resolve like the canonical projection so both produce the same shape.
        // Unknown names are dropped, not refused: a memtable can predate them.
        let data_names: Vec<String> = self
            .projection
            .iter()
            .filter(|name| !is_auto_managed(name))
            .cloned()
            .collect();
        let resolved = resolve_data_fields_or_drop(&data_names, &self.table_schema)?;
        // The resolver renumbers field ids, and `Plan::resolve` matches by id,
        // so put the table's ids back.
        let resolved = with_ids_from(
            &Schema::new(
                resolved
                    .iter()
                    .map(|f| f.as_ref().clone())
                    .collect::<Vec<_>>(),
            ),
            &self.table_schema,
        );
        let mut fields: Vec<Field> = resolved
            .fields()
            .iter()
            .map(|field| {
                // Absent from the source means synthesized, so nullable.
                let nullable = self
                    .stored_filter_field(field.name())
                    .and_then(|stored| source.field_with_name(stored.name()).ok())
                    .is_none_or(|f| f.is_nullable());
                field.as_ref().clone().with_nullable(nullable)
            })
            .collect();
        // A generation's own columns are not the table's, so they pass through
        // as the generation has them.
        for field in source.fields() {
            let is_the_tables = self.stored_columns.contains(field.name());
            if !is_the_tables && fields.iter().all(|f| f.name() != field.name()) {
                fields.push(field.as_ref().clone());
            }
        }
        Ok(Arc::new(Schema::new(fields)))
    }
}

/// Whether a memtable stores the table's columns exactly as the table declares
/// them, so it can skip [`GenerationRead`].
///
/// Compared by position: same columns in the same order, then only `_tombstone`.
pub(super) fn memtable_matches_table(memtable_schema: &Schema, table_schema: &Schema) -> bool {
    let memtable_schema = unload_blob_v2_schema(memtable_schema);
    let stored = memtable_schema.fields();
    let declared = table_schema.fields();
    let extra = &stored[declared.len().min(stored.len())..];
    stored.len() >= declared.len()
        && extra.iter().all(|f| f.name() == TOMBSTONE)
        && stored
            .iter()
            .zip(declared.iter())
            .all(|(stored, declared)| {
                stored.name() == declared.name()
                    && match (field_id_of(stored), field_id_of(declared)) {
                        (Some(stored_id), Some(declared_id)) => {
                            stored_id == declared_id && stored.data_type() == declared.data_type()
                        }
                        // Without ids on both sides, compare types ignoring nested ids.
                        _ => stored.data_type().equals_datatype(declared.data_type()),
                    }
            })
}

/// Run `expr` above `plan`, for a predicate that could not be pushed into the
/// generation's own scan.
pub(super) fn filter_above(
    plan: Arc<dyn ExecutionPlan>,
    expr: &Expr,
) -> Result<Arc<dyn ExecutionPlan>> {
    let schema = plan.schema();
    let df_schema = DFSchema::try_from(schema.as_ref().clone())
        .map_err(|e| Error::internal(format!("build a filter schema for `{expr}`: {e}")))?;
    let props = ExecutionProps::new();
    let physical = create_physical_expr(
        expr,
        &df_schema,
        &props,
        &PhysicalPlanningContext::default(),
    )
    .map_err(|e| Error::internal(format!("plan filter `{expr}`: {e}")))?;
    Ok(Arc::new(
        FilterExec::try_new(physical, plan).map_err(|e| Error::internal(format!("filter: {e}")))?,
    ))
}

/// Each column the generation stores, keyed by the name it stores it under,
/// mapped to the table's name for it. Paired by field id, since a rename
/// changes the name and keeps the id.
fn stored_names(
    stored_schema: &Schema,
    table_schema: &Schema,
) -> (HashMap<String, String>, HashMap<String, String>) {
    let table = field_paths(table_schema);
    // Keyed by id and path style: a list element has a projection path and a
    // full-text path, and mixing them would give the index a path it lacks.
    let by_id: HashMap<(i32, bool), &String> = table
        .iter()
        .filter_map(|(id, elided, path)| id.map(|id| ((id, *elided), path)))
        .collect();
    // Without ids, match by name: a path maps to itself if the table has it.
    if by_id.is_empty() {
        let known: std::collections::HashSet<&String> =
            table.iter().map(|(_, _, path)| path).collect();
        let mut physical = HashMap::new();
        let mut fts = HashMap::new();
        for (_, elided, path) in field_paths(stored_schema) {
            if !known.contains(&path) {
                continue;
            }
            let into = if elided { &mut fts } else { &mut physical };
            into.insert(path.clone(), path);
        }
        return (physical, fts);
    }
    let mut physical = HashMap::new();
    let mut fts = HashMap::new();
    for (id, elided, stored_path) in field_paths(stored_schema) {
        let Some(id) = id else { continue };
        let Some(table_path) = by_id.get(&(id, elided)) else {
            continue;
        };
        let into = if elided { &mut fts } else { &mut physical };
        into.insert(stored_path, (*table_path).clone());
    }
    (physical, fts)
}

/// The fields nested inside `data_type`, each with its own field id.
fn nested_children(data_type: &DataType) -> Vec<&Arc<Field>> {
    match data_type {
        DataType::Struct(children) => children.iter().collect(),
        DataType::List(element)
        | DataType::LargeList(element)
        | DataType::FixedSizeList(element, _)
        | DataType::Map(element, _) => vec![element],
        _ => Vec::new(),
    }
}

/// Every field in the schema, nested ones included, as (field id, is full-text
/// path, dotted path).
///
/// Fields inside a list get both paths: a projection writes `tags.item.body`,
/// full-text search writes `tags.body`. `_tombstone` and system columns are
/// skipped because their ids collide with the table's.
fn field_paths(schema: &Schema) -> Vec<(Option<i32>, bool, String)> {
    /// `elided` is `physical` without the list element names.
    fn walk(
        field: &Field,
        physical: &mut Vec<String>,
        elided: &mut Vec<String>,
        in_list: bool,
        out: &mut Vec<(Option<i32>, bool, String)>,
    ) {
        physical.push(field.name().clone());
        if !in_list {
            elided.push(field.name().clone());
        }
        // Not the SQL form: its backtick quoting would stop matching the names
        // used by index metadata and projections.
        let id = field_id_of(field);
        let as_path = |segments: &[String]| {
            format_field_path_minimal(&segments.iter().map(String::as_str).collect::<Vec<_>>())
        };
        let physical_path = as_path(physical);
        // Every field gets a full-text path, so full-text lookups never need the
        // projection map, where another field can have the same path.
        if !in_list {
            out.push((id, true, as_path(elided)));
        }
        out.push((id, false, physical_path));
        let list = matches!(
            field.data_type(),
            DataType::List(_) | DataType::LargeList(_) | DataType::FixedSizeList(..)
        );
        for child in nested_children(field.data_type()) {
            walk(child, physical, elided, list, out);
        }
        physical.pop();
        if !in_list {
            elided.pop();
        }
    }

    let mut out = Vec::new();
    let (mut physical, mut elided) = (Vec::new(), Vec::new());
    for field in schema
        .fields()
        .iter()
        .filter(|f| f.name() != TOMBSTONE && !is_system_column(f.name()))
    {
        walk(field, &mut physical, &mut elided, false, &mut out);
    }
    out
}

/// Put back the field ids a scan's output schema drops, so the reconciliation
/// can resolve its columns by id.
fn with_ids_from(schema: &Schema, stored_schema: &Schema) -> Schema {
    fn restore(field: &Field, among: &Fields) -> Field {
        let Some(source) = among.iter().find(|f| f.name() == field.name()) else {
            return field.clone();
        };
        let mut metadata = field.metadata().clone();
        metadata.extend(source.metadata().clone());
        let field = field.clone().with_metadata(metadata);
        // A struct's children carry their own ids, and a child can be renamed
        // while its parent's name does not move.
        let data_type = field.data_type().clone();
        match (&data_type, source.data_type()) {
            (DataType::Struct(children), DataType::Struct(source_children)) => {
                let children: Vec<Field> = children
                    .iter()
                    .map(|child| restore(child, source_children))
                    .collect();
                field.with_data_type(DataType::Struct(children.into()))
            }
            // A list's element is a field with an id of its own, and so are its
            // children in turn.
            (DataType::List(element), DataType::List(source_element)) => {
                let one: Fields = vec![source_element.as_ref().clone()].into();
                field.with_data_type(DataType::List(Arc::new(restore(element, &one))))
            }
            (DataType::LargeList(element), DataType::LargeList(source_element)) => {
                let one: Fields = vec![source_element.as_ref().clone()].into();
                field.with_data_type(DataType::LargeList(Arc::new(restore(element, &one))))
            }
            (
                DataType::FixedSizeList(element, size),
                DataType::FixedSizeList(source_element, _),
            ) => {
                let size = *size;
                let one: Fields = vec![source_element.as_ref().clone()].into();
                field.with_data_type(DataType::FixedSizeList(
                    Arc::new(restore(element, &one)),
                    size,
                ))
            }
            (DataType::Map(entries, sorted), DataType::Map(source_entries, _)) => {
                let sorted = *sorted;
                let one: Fields = vec![source_entries.as_ref().clone()].into();
                field.with_data_type(DataType::Map(Arc::new(restore(entries, &one)), sorted))
            }
            _ => field,
        }
    }
    let fields: Vec<Field> = schema
        .fields()
        .iter()
        .map(|field| restore(field, stored_schema.fields()))
        .collect();
    Schema::new_with_metadata(fields, schema.metadata().clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_schema::Fields;
    use datafusion::prelude::{col, lit};
    use lance_core::datatypes::LANCE_FIELD_ID_KEY;
    use lance_core::datatypes::Schema as LanceSchema;

    /// An Arrow field carrying a Lance field id, as a generation's schema and
    /// the table's both do.
    fn with_id(name: &str, data_type: DataType, id: i32) -> Field {
        Field::new(name, data_type, true).with_metadata(HashMap::from([(
            LANCE_FIELD_ID_KEY.to_string(),
            id.to_string(),
        )]))
    }

    fn schema(fields: Vec<Field>) -> SchemaRef {
        Arc::new(Schema::new(fields))
    }

    /// `GenerationRead` resolves against a generation's *Lance* schema, which
    /// is where the stored ids come from.
    fn generation(
        stored_schema: SchemaRef,
        table_schema: SchemaRef,
        projection: &[&str],
    ) -> GenerationRead {
        let lance = LanceSchema::try_from(stored_schema.as_ref()).expect("a lance schema");
        GenerationRead::new(
            &lance,
            &table_schema,
            &["id".to_string()],
            projection.iter().map(|s| s.to_string()).collect(),
        )
    }

    /// The generation was frozen as `value`; the table has since renamed it.
    fn renamed() -> GenerationRead {
        generation(
            schema(vec![
                with_id("id", DataType::Int64, 0),
                with_id("value", DataType::Int64, 1),
            ]),
            schema(vec![
                with_id("id", DataType::Int64, 0),
                with_id("amount", DataType::Int64, 1),
            ]),
            &["id", "amount"],
        )
    }

    /// A predicate on a struct reaches the stored data only where the whole
    /// struct still matches, child names included.
    #[test]
    fn a_struct_predicate_is_pushed_down_only_when_its_children_did_not_move() {
        // The child as the generation stored it, as the table now declares it,
        // and whether a predicate on the parent may reach the stored data.
        let cases = [
            // Deferring this one was the bug: a search takes its top-k first,
            // so a predicate applied afterwards loses a lower-ranked row that
            // should have won.
            ("nothing moved", ("c", 2), ("c", 2), true),
            ("the child was renamed", ("c", 2), ("d", 2), false),
            // Same name, same type, different field id: a child dropped and
            // added back is a different column wearing the old one's shape, so
            // a predicate on it must not reach the retired values.
            ("the child was replaced", ("c", 2), ("c", 9), false),
        ];
        for (case, stored_child, table_child, pushed_down) in cases {
            let info = |(name, id): (&str, i32)| {
                with_id(
                    "info",
                    DataType::Struct(Fields::from(vec![with_id(name, DataType::Int64, id)])),
                    1,
                )
            };
            let read = generation(
                schema(vec![with_id("id", DataType::Int64, 0), info(stored_child)]),
                schema(vec![with_id("id", DataType::Int64, 0), info(table_child)]),
                &["id", "info"],
            );
            let expr = col("info").is_not_null();
            let got = read.to_stored(&expr);
            assert_eq!(
                got,
                pushed_down.then_some(expr),
                "{case}: the predicate was pushed down when it should not have been, or the reverse"
            );
        }
    }

    #[test]
    fn a_renamed_column_is_asked_for_under_the_name_the_generation_has() {
        assert_eq!(renamed().stored_projection(), vec!["id", "value"]);
        assert_eq!(renamed().stored_name("amount"), Some("value"));
    }

    /// What the [`GenerationRead`] field-id invariant costs when a caller does
    /// not keep it: an id taken back by a later column reads as that column,
    /// and `reconcile_batches` pairs them the same way, so a merge persists it.
    #[test]
    fn a_field_id_taken_back_after_a_drop_is_read_as_the_column_that_took_it() {
        let read = generation(
            // Frozen while id 1 was `retired`.
            schema(vec![
                with_id("id", DataType::Int64, 0),
                with_id("retired", DataType::Int64, 1),
            ]),
            // `retired` was dropped and `added` took its id back.
            schema(vec![
                with_id("id", DataType::Int64, 0),
                with_id("added", DataType::Int64, 1),
            ]),
            &["id", "added"],
        );
        assert_eq!(
            read.stored_name("added"),
            Some("retired"),
            "today the reused id pairs them; a fix makes this `None`, and the \
             generation contributes null for `added` instead"
        );
    }

    #[test]
    fn a_column_the_generation_never_stored_is_left_out_of_the_projection() {
        let read = generation(
            schema(vec![with_id("id", DataType::Int64, 0)]),
            schema(vec![
                with_id("id", DataType::Int64, 0),
                with_id("added", DataType::Int64, 7),
            ]),
            &["id", "added"],
        );
        assert_eq!(read.stored_projection(), vec!["id"]);
        assert_eq!(read.stored_name("added"), None);
    }

    /// A generation numbers its own columns in its own schema, so `_tombstone`
    /// carries an id that collides with whatever the table gave that number.
    #[test]
    fn a_system_column_never_answers_for_one_of_the_tables() {
        let read = generation(
            schema(vec![
                with_id("id", DataType::Int64, 0),
                with_id(TOMBSTONE, DataType::Boolean, 7),
            ]),
            schema(vec![
                with_id("id", DataType::Int64, 0),
                with_id("added", DataType::Int64, 7),
            ]),
            &["id", "added", TOMBSTONE],
        );
        assert_eq!(read.stored_name("added"), None, "not the tombstone's id");
        assert_eq!(
            read.stored_projection(),
            vec!["id", TOMBSTONE],
            "the tombstone is still asked for, under its own name"
        );
    }

    #[test]
    fn fts_filter_preserves_a_quoted_stored_field_alongside_a_missing_field() {
        let mut read = generation(
            schema(vec![
                with_id("id", DataType::Int64, 0),
                with_id("old`score", DataType::Float32, 1),
            ]),
            schema(vec![
                with_id("id", DataType::Int64, 0),
                with_id("new`score", DataType::Float32, 1),
                with_id("label", DataType::Utf8, 2),
            ]),
            &["id"],
        );
        let field = |name| Expr::Column(datafusion::common::Column::from_name(name));
        let expr = field("new`score").is_not_null().and(col("label").is_null());
        let (pushed, above) = read.split_fts_filter(Some(&expr), &["_score"]).unwrap();
        assert_eq!(
            pushed,
            Some(
                field("old`score")
                    .is_not_null()
                    .and(lit(ScalarValue::Utf8(None)).is_null())
            )
        );
        assert_eq!(above, None);

        // A deferred predicate also needs the physical id to survive the scan
        // so reconciliation can pair the quoted names across the rename.
        read.also_produce("`new``score`");
        let source = read.with_only_table_field_ids(read.stored_schema.clone());
        assert_eq!(
            field_id_of(source.field_with_name("old`score").unwrap()),
            Some(1)
        );
        assert_eq!(read.stored_projection(), vec!["id", "`old``score`"]);
    }

    #[test]
    fn a_predicate_naming_a_renamed_column_is_rewritten_to_the_stored_name() {
        let read = renamed();
        assert_eq!(
            read.to_stored(&col("amount").eq(lit(1i64))),
            Some(col("value").eq(lit(1i64))),
        );
    }

    #[test]
    fn a_predicate_naming_a_column_that_did_not_move_is_left_alone() {
        let read = renamed();
        let expr = col("id").eq(lit(1i64));
        assert_eq!(read.to_stored(&expr), Some(expr));
    }

    /// A predicate on a column the generation never stored cannot be pushed
    /// down; it belongs above the reconciliation, where the column exists as
    /// nulls.
    #[test]
    fn a_predicate_naming_a_column_the_generation_lacks_is_not_pushable() {
        let read = generation(
            schema(vec![with_id("id", DataType::Int64, 0)]),
            schema(vec![
                with_id("id", DataType::Int64, 0),
                with_id("added", DataType::Int64, 7),
            ]),
            &["id", "added"],
        );
        assert_eq!(read.to_stored(&col("added").eq(lit(1i64))), None);
    }

    /// With no ids to match on, the table's own names are the only link — the
    /// behaviour a caller that supplies no identity schema gets.
    #[test]
    fn a_table_without_ids_matches_by_name() {
        let stored_schema = Schema::new(vec![
            with_id("id", DataType::Int64, 0),
            with_id("value", DataType::Int64, 1),
            with_id(TOMBSTONE, DataType::Boolean, 2),
        ]);
        let table_schema = Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("value", DataType::Int64, true),
        ]);
        let (names, _) = stored_names(&stored_schema, &table_schema);
        assert_eq!(names.get("value"), Some(&"value".to_string()));
        assert_eq!(names.get(TOMBSTONE), None, "not one of the table's columns");
    }

    /// A full-text lookup of a renamed list child returns the stored name.
    #[test]
    fn a_full_text_alias_resolves_the_current_name_to_the_stored_one() {
        let list = |child: &str, id: i32| {
            let element = Arc::new(with_id(
                "item",
                DataType::Struct(vec![Arc::new(with_id(child, DataType::Utf8, id))].into()),
                2,
            ));
            Schema::new(vec![with_id("tags", DataType::List(element), 1)])
        };
        let (_, fts) = stored_names(&list("body", 3), &list("text", 3));
        let read = GenerationRead {
            names: HashMap::new(),
            stored_columns: HashSet::new(),
            fts_names: fts
                .into_iter()
                .map(|(stored, in_table)| (in_table, stored))
                .collect(),
            stored_schema: Schema::empty(),
            table_schema: Arc::new(Schema::empty()),
            pk_columns: Vec::new(),
            projection: Vec::new(),
        };
        assert_eq!(
            read.stored_fts_name("tags.text"),
            Some("tags.body"),
            "the renamed child still has to find its stored index name"
        );
    }

    /// A list element and a struct child named `item` inside it keep separate
    /// mappings even though their paths match.
    #[test]
    fn a_list_element_and_a_child_named_item_do_not_share_a_mapping() {
        let child = Arc::new(with_id("item", DataType::Utf8, 3));
        let element = Arc::new(with_id(
            "item",
            DataType::Struct(vec![Arc::clone(&child)].into()),
            2,
        ));
        let schema = Schema::new(vec![with_id("tags", DataType::List(element), 1)]);
        let (physical, fts) = stored_names(&schema, &schema);

        assert_eq!(
            physical.get("tags.item").map(String::as_str),
            Some("tags.item"),
            "the element keeps the path a projection spells out"
        );
        assert_eq!(
            fts.get("tags.item").map(String::as_str),
            Some("tags.item"),
            "the child keeps the path a full-text query uses"
        );
    }
}
