// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

mod staging;

use super::cleanup_data_fragments;
use super::retry::{RetryConfig, RetryExecutor, execute_with_retry};
use super::{
    CommitArtifacts, CommitBuilder, TargetBaseInfo, WriteParams, write_fragments_internal_impl,
};
use crate::dataset::blob::{BlobPayloadInventory, logical_blob_field};
use crate::dataset::rowids::{
    get_row_id_index, inline_row_lineage_max_bytes, place_carried_row_lineage,
};
use crate::dataset::transaction::UpdateMode::RewriteRows;
use crate::dataset::transaction::{Operation, Transaction, TransactionBuilder};
use crate::dataset::utils::capture_unordered_rowids;
use crate::{Dataset, io::exec::Planner};
use crate::{Error, Result};
use arrow_array::cast::AsArray;
use arrow_array::{
    Array, ArrayRef, BooleanArray, LargeListArray, ListArray, RecordBatch, StructArray,
    new_empty_array, new_null_array,
};
use arrow_buffer::NullBuffer;
use arrow_cast::CastOptions;
use arrow_schema::{DataType, Field, FieldRef, Fields, Schema as ArrowSchema, SchemaRef};
use arrow_select::nullif::nullif;
use datafusion::common::DFSchema;
use datafusion::common::nested_struct::cast_column;
use datafusion::error::{DataFusionError, Result as DFResult};
use datafusion::logical_expr::{ColumnarValue, ExprSchemable};
use datafusion::physical_plan::PhysicalExpr;
use datafusion::prelude::Expr;
use futures::{StreamExt, TryStreamExt};
use lance_arrow::json::{
    JsonArray, convert_json_columns, convert_lance_json_to_arrow, has_arrow_json_fields,
    has_json_fields, is_arrow_json_field, is_json_field, lance_json_to_arrow_json, try_decode_json,
};
use lance_arrow::{ARROW_EXT_META_KEY, ARROW_EXT_NAME_KEY, FieldExt};
use lance_core::datatypes::{BLOB_V2_LOGICAL_FIELDS, BLOB_V2_LOGICAL_TYPE, BlobHandling};
use lance_core::datatypes::{
    Field as LanceField, Schema as LanceSchema, format_field_path_minimal,
};
use lance_core::error::{InvalidInputSnafu, box_error};
use lance_core::memory::{ObservedOperation, OperationScope};
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_core::{ROW_ADDR_FIELD, ROW_CREATED_AT_VERSION_FIELD, ROW_ID_FIELD, ROW_OFFSET_FIELD};
use lance_datafusion::utils::from_datafusion_stream;
use lance_file::version::{ConcreteFileVersion, LanceFileVersion};
use lance_io::stream::{RecordBatchStreamAdapter, SendableRecordBatchStream};
use lance_select::RowAddrTreeMap;
use lance_table::format::{Fragment, RowDatasetVersionMeta, RowDatasetVersionSequence, RowIdMeta};
use lance_table::rowids::version::rechunk_version_sequences;
use lance_table::rowids::{RowIdSequence, rechunk_sequences, write_row_ids};
use lance_table_runtime::write::{
    AppliedDeletions, DeletionArtifacts, DeletionWriteOptions, write_deletions,
};
use snafu::ResultExt;

/// Collect a field id and all of its descendant field ids (pre-order). A struct
/// column update rewrites the whole subtree, so an index on any descendant must be
/// treated as modified.
fn collect_subtree_field_ids(field: &lance_core::datatypes::Field, out: &mut Vec<u32>) {
    out.push(field.id as u32);
    for child in &field.children {
        collect_subtree_field_ids(child, out);
    }
}

/// Build an update operation.
///
/// This operation is similar to SQL's UPDATE statement. It allows you to change
/// the values of all or a subset of columns with SQL expressions.
///
/// Use the [UpdateBuilder] to construct an update job. For example:
///
/// ```
/// # use lance::{Dataset, Result};
/// # use lance::dataset::UpdateBuilder;
/// # use std::sync::Arc;
/// # async fn example(dataset: Arc<Dataset>) -> Result<()> {
/// let result = UpdateBuilder::new(dataset)
///     .update_where("region_id = 10")?
///     .set("region_name", "New York")?
///     .build()?
///     .execute()
///     .await?;
/// # Ok(())
/// # }
/// ```
///
#[derive(Debug, Clone)]
pub struct UpdateBuilder {
    /// The dataset snapshot to update.
    dataset: Arc<Dataset>,
    /// The condition to apply to find matching rows to update. If None, all rows are updated.
    condition: Option<Expr>,
    /// Original SQL assignments by the resolved names of the assigned field's
    /// path, replanned against each attempt's schema. No path is a prefix of
    /// another.
    updates: HashMap<Vec<String>, String>,
    /// Number of times to retry on commit conflicts.
    conflict_retries: u32,
    /// Total timeout for retries.
    retry_timeout: Duration,
    data_storage_version: Option<LanceFileVersion>,
    transaction_properties: Option<Arc<HashMap<String, String>>>,
}

impl UpdateBuilder {
    pub fn new(dataset: Arc<Dataset>) -> Self {
        Self {
            dataset,
            condition: None,
            updates: HashMap::new(),
            conflict_retries: 10,
            retry_timeout: Duration::from_secs(30),
            data_storage_version: None,
            transaction_properties: None,
        }
    }

    pub(crate) fn dataset(&self) -> &Arc<Dataset> {
        &self.dataset
    }

    pub(crate) fn condition(&self) -> Option<&Expr> {
        self.condition.as_ref()
    }

    fn filterable_schema(dataset_schema: &lance_core::datatypes::Schema) -> ArrowSchema {
        let extra_columns = ArrowSchema::new(vec![
            ROW_ID_FIELD.clone(),
            ROW_ADDR_FIELD.clone(),
            ROW_OFFSET_FIELD.clone(),
        ]);
        let merged = dataset_schema
            .merge(&extra_columns)
            .expect("Failed to merge system columns into filterable schema");
        (&merged).into()
    }

    pub fn update_where(self, filter: &str) -> Result<Self> {
        let filter_schema = Self::filterable_schema(self.dataset.schema());
        let planner = Planner::new(Arc::new(filter_schema));
        let expr = planner
            .parse_filter(filter)
            .map_err(box_error)
            .context(InvalidInputSnafu {})?;
        self.update_where_expr(expr)
    }

    /// Set the row filter from a DataFusion expression.
    ///
    /// This is equivalent to [`Self::update_where`] for callers that already
    /// have an expression instead of a SQL string.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use lance::dataset::UpdateBuilder;
    /// # use datafusion::prelude::{col, lit};
    /// # use std::sync::Arc;
    /// # fn example(dataset: Arc<Dataset>) -> Result<()> {
    /// let builder = UpdateBuilder::new(dataset)
    ///     .update_where_expr(col("region_id").eq(lit(10)))?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn update_where_expr(mut self, expr: Expr) -> Result<Self> {
        let filter_schema = Self::filterable_schema(self.dataset.schema());
        let planner = Planner::new(Arc::new(filter_schema));
        self.condition = Some(
            planner
                .optimize_expr(expr)
                .map_err(box_error)
                .context(InvalidInputSnafu {})?,
        );
        Ok(self)
    }

    /// Assign the SQL expression `value` to `column` in every matched row.
    ///
    /// `column` may name a field nested in struct columns, such as `s.x`.
    /// Quote a name that contains a dot with backticks. Assigning `s.x` keeps
    /// the other fields of `s`. In a row where `s` is null, `s` becomes a
    /// struct with `x` set and its other fields null, which fails if one of
    /// them is not nullable. A field cannot be assigned in the same update as
    /// a field nested in it.
    ///
    /// A Blob v2 field, whether it is `column` itself or nested in its structs
    /// and lists, takes either bytes, stored as a new blob, or an external
    /// reference: a struct whose fields are exactly `uri`, or `uri`, `position`
    /// and `size`, in any order. `uri` is a string that must fall under a
    /// registered external base; `position` and `size` are integers selecting
    /// a byte range of that object. Any other struct is refused.
    ///
    /// A JSON column takes null, JSON text, or bytes that hold JSONB or JSON text.
    /// The update fails on any other value. Cast a number to a string to store it.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use lance::dataset::UpdateBuilder;
    /// # use std::sync::Arc;
    /// # fn example(dataset: Arc<Dataset>) -> Result<()> {
    /// let builder = UpdateBuilder::new(dataset)
    ///     .update_where("id = 1")?
    ///     .set("payload", "named_struct('uri', 's3://bucket/media/clip.bin')")?
    ///     .set("location.city", "'Lyon'")?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn set(mut self, column: impl AsRef<str>, value: &str) -> Result<Self> {
        let column = column.as_ref();
        let schema = self.dataset.schema();
        let fields = resolve_assigned_field(schema, column)?;
        // Validate eagerly, but retain SQL because parsing and optimization can
        // bake in types that a concurrent schema change invalidates on retry.
        let Some(field) = fields.last() else {
            return Err(Error::internal(format!("'{column}' resolved to no field")));
        };
        assignment_expr(schema, field, value)?;

        // Key by the resolved names: `column` may be quoted.
        let path = fields
            .iter()
            .map(|field| field.name.clone())
            .collect::<Vec<_>>();
        if let Some(assigned) = self.updates.keys().find(|assigned| {
            **assigned != path && (assigned.starts_with(&path) || path.starts_with(assigned))
        }) {
            return Err(Error::invalid_input(format!(
                "Cannot assign both '{}' and '{}' in one update, because one is nested in the other",
                field_path(assigned),
                field_path(&path)
            )));
        }
        self.updates.insert(path, value.to_owned());
        Ok(self)
    }

    /// Set the number of times to retry on commit conflicts.
    ///
    /// Default is 10.
    pub fn conflict_retries(mut self, retries: u32) -> Self {
        self.conflict_retries = retries;
        self
    }

    /// Set the total timeout for all retries.
    ///
    /// A commit that has already started finishes even if this timeout expires.
    ///
    /// Default is 30 seconds.
    pub fn retry_timeout(mut self, timeout: Duration) -> Self {
        self.retry_timeout = timeout;
        self
    }

    /// Set the exact V2 data file version for rewritten rows.
    ///
    /// If omitted, the dataset's default write version is used. The default
    /// remains unchanged. Targets cannot cross the V1/V2 boundary.
    ///
    /// ```
    /// # use lance::{Dataset, Result, dataset::UpdateBuilder};
    /// # use lance_file::version::LanceFileVersion;
    /// # use std::sync::Arc;
    /// # async fn example(dataset: Arc<Dataset>) -> Result<()> {
    /// let result = UpdateBuilder::new(dataset)
    ///     .set("value", "value + 1")?
    ///     .data_storage_version(LanceFileVersion::V2_2)
    ///     .build()?.execute().await?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn data_storage_version(mut self, version: LanceFileVersion) -> Self {
        self.data_storage_version = Some(version);
        self
    }

    /// Set the properties stored on the committed update transaction.
    pub fn with_transaction_properties(mut self, properties: HashMap<String, String>) -> Self {
        self.transaction_properties = Some(Arc::new(properties));
        self
    }

    // TODO: set write params
    // pub fn with_write_params(mut self, params: WriteParams) -> Self { ... }

    pub fn build(self) -> Result<UpdateJob> {
        let default_version = self
            .dataset
            .manifest
            .data_storage_format
            .lance_file_format();
        let write_version = self
            .data_storage_version
            .map(LanceFileVersion::resolve)
            .unwrap_or(default_version);
        super::super::versions::validate_write_version(default_version, write_version)?;
        if self.updates.is_empty() {
            return Err(Error::invalid_input("No updates provided"));
        }
        // Rejects invalid updates before any IO; each attempt plans again.
        UpdatePlan::try_new(&self.dataset, &self.updates)?;

        Ok(UpdateJob {
            dataset: self.dataset,
            condition: self.condition,
            updates: Arc::new(self.updates),
            conflict_retries: self.conflict_retries,
            retry_timeout: self.retry_timeout,
            write_version,
            carry_created_at: false,
            fragments: None,
            preserve_row_lineage: true,
            write_deletions: true,
            deletion_options: DeletionWriteOptions::default(),
            write_params: None,
            target_bases_info: None,
            transaction_properties: self.transaction_properties,
        })
    }
}

// TODO: support distributed operation.

#[derive(Debug, Clone)]
pub struct UpdateResult {
    pub new_dataset: Arc<Dataset>,
    pub rows_updated: u64,
}

/// Physical update artifacts produced by [`UpdateJob::execute_uncommitted`]
/// without wrapping them in a [`Transaction`].
#[derive(Debug, Clone)]
pub struct UncommittedUpdate {
    /// Per-fragment deletion artifacts for the rewritten source rows.
    pub deletions: DeletionArtifacts,
    /// Newly written fragments holding the updated rows.
    pub new_fragments: Vec<Fragment>,
    /// Row addresses rewritten by this update, for conflict resolution on commit.
    pub affected_rows: RowAddrTreeMap,
    /// Number of rows matched and rewritten by this update.
    pub rows_updated: u64,
    /// Field IDs (including nested descendants) whose index fragment bitmaps
    /// cannot be preserved across this rewrite.
    pub fields_for_preserving_frag_bitmap: Vec<u32>,
    /// Dataset version this update read from.
    pub read_version: u64,
}

/// Deprecated compatibility alias for [`UncommittedUpdate`].
#[deprecated(note = "Renamed to UncommittedUpdate")]
pub type UpdateData = UncommittedUpdate;

impl UncommittedUpdate {
    /// Returns `true` when no rows matched the update.
    pub fn is_noop(&self) -> bool {
        self.deletions.is_empty() && self.new_fragments.is_empty()
    }
}

/// Physical update outputs paired with non-fragment storage artifacts owned
/// by this update execution.
pub(in crate::dataset) struct ExecutedUpdate {
    pub uncommitted: UncommittedUpdate,
    pub blob_payloads: Option<BlobPayloadInventory>,
    pub target_bases_info: Option<Vec<TargetBaseInfo>>,
}

impl ExecutedUpdate {
    pub(in crate::dataset) fn commit_artifacts(&self) -> CommitArtifacts {
        let mut artifacts = CommitArtifacts::new()
            .with_data_fragments(self.uncommitted.new_fragments.clone())
            .with_target_bases(self.target_bases_info.clone())
            .with_deletion_files(self.uncommitted.deletions.external_relative_paths());
        if let Some(payloads) = self
            .blob_payloads
            .as_ref()
            .filter(|payloads| !payloads.is_empty())
        {
            artifacts = artifacts.with_blob_payloads(Some(payloads.clone()));
        }
        artifacts
    }
}

fn build_update_transaction(
    uncommitted: UncommittedUpdate,
    view: lance_table_runtime::TableView<'_>,
    transaction_properties: Option<Arc<HashMap<String, String>>>,
) -> Result<Option<Transaction>> {
    if uncommitted.is_noop() {
        return Ok(None);
    }
    if view.version_id() != uncommitted.read_version {
        return Err(Error::invalid_input(format!(
            "UncommittedUpdate was built from table version {} (expected {})",
            uncommitted.read_version,
            view.version_id()
        )));
    }
    let AppliedDeletions {
        updated_fragments,
        removed_fragment_ids,
    } = uncommitted.deletions.into_applied_deletions(view)?;
    let operation = Operation::Update {
        removed_fragment_ids,
        updated_fragments,
        new_fragments: uncommitted.new_fragments,
        // In "rewrite rows" mode, the rows that are updated in the fragment
        // are moved(deleted and appended).
        // so we do not need to handle the frag bitmap of the index about it.
        fields_modified: vec![],
        mem_wal_dir_id: None,
        compacted_sstables: Vec::new(),
        fields_for_preserving_frag_bitmap: uncommitted.fields_for_preserving_frag_bitmap,
        update_mode: Some(RewriteRows),
        inserted_rows_filter: None,
        updated_fragment_offsets: None,
    };
    Ok(Some(
        TransactionBuilder::new(uncommitted.read_version, operation)
            .transaction_properties(transaction_properties)
            .build(),
    ))
}

fn encode_created_at_meta(created_at: &RowDatasetVersionSequence) -> Result<RowDatasetVersionMeta> {
    RowDatasetVersionMeta::from_sequence(created_at)
        .map_err(|e| Error::internal(format!("Failed to encode carried created-at versions: {e}")))
}

#[derive(Clone)]
pub struct UpdateJob {
    dataset: Arc<Dataset>,
    condition: Option<Expr>,
    updates: Arc<HashMap<Vec<String>, String>>,
    conflict_retries: u32,
    retry_timeout: Duration,
    write_version: ConcreteFileVersion,
    carry_created_at: bool,
    fragments: Option<Vec<Fragment>>,
    preserve_row_lineage: bool,
    write_deletions: bool,
    deletion_options: DeletionWriteOptions,
    write_params: Option<WriteParams>,
    target_bases_info: Option<Vec<TargetBaseInfo>>,
    transaction_properties: Option<Arc<HashMap<String, String>>>,
}

impl std::fmt::Debug for UpdateJob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UpdateJob")
            .field("condition", &self.condition)
            .field("conflict_retries", &self.conflict_retries)
            .field("retry_timeout", &self.retry_timeout)
            .field("write_version", &self.write_version)
            .field("carry_created_at", &self.carry_created_at)
            .field("preserve_row_lineage", &self.preserve_row_lineage)
            .field("write_deletions", &self.write_deletions)
            .field("deletion_options", &self.deletion_options)
            .field("write_params", &self.write_params)
            .field(
                "target_bases_count",
                &self.target_bases_info.as_ref().map(Vec::len),
            )
            .finish_non_exhaustive()
    }
}

/// An update planned against one dataset version, so a retry after a
/// concurrent schema change reads and writes that version's columns.
struct UpdatePlan {
    /// The assignment to each assigned top-level column, evaluated against
    /// batches of `scan_schema`.
    updates: Arc<BTreeMap<String, Assignment>>,
    /// Assigned columns holding blob v2 fields, as the dataset schema declares them.
    blob_columns: Arc<HashMap<String, Arc<Field>>>,
    /// The top-level columns the update reads: all but the columns assigned
    /// whole that no SET expression reads.
    scan_schema: LanceSchema,
}

/// What an update writes to a column or to a field nested in one.
enum Assignment {
    /// New values for the whole column or field.
    Value(Arc<dyn PhysicalExpr>),
    /// New values for some fields of a struct, by name. The struct keeps its
    /// other fields.
    Fields(BTreeMap<String, Self>),
}

impl UpdatePlan {
    fn try_new(dataset: &Dataset, updates: &HashMap<Vec<String>, String>) -> Result<Self> {
        let schema = dataset.schema();
        let assignments = updates
            .iter()
            .map(|(path, value)| {
                let fields = resolve_assigned_field(schema, &field_path(path))?;
                let Some(field) = fields.last() else {
                    return Err(Error::internal(format!(
                        "'{}' resolved to no field",
                        field_path(path)
                    )));
                };
                Ok((path, assignment_expr(schema, field, value)?))
            })
            .collect::<Result<Vec<_>>>()?;

        // Blob fields come from the dataset schema: scans drop their extension
        // metadata, so a scanned field cannot tell blob v2 apart. Only a whole
        // column can hold them, see `resolve_assigned_field`.
        let blob_columns = assignments
            .iter()
            .filter_map(|(path, _)| {
                let [column] = path.as_slice() else {
                    return None;
                };
                let field = schema.field(column)?;
                crate::dataset::blob::field_contains_blob_v2(field)
                    .then(|| (column.clone(), Arc::new(Field::from(field))))
            })
            .collect::<HashMap<_, _>>();
        for (path, expr) in &assignments {
            if let Some(read) = expr
                .column_refs()
                .into_iter()
                .find(|read| blob_columns.contains_key(&read.name))
            {
                return Err(Error::not_supported_source(
                    format!(
                        "The update to column '{}' reads blob v2 column '{}', which this update also assigns",
                        field_path(path),
                        read.name
                    )
                    .into(),
                ));
            }
        }

        // A column assigned whole is read only if a SET expression reads it;
        // the scanner reads WHERE columns on its own. A struct with assigned
        // fields is always read, for the fields it keeps.
        let assigned_columns = assignments
            .iter()
            .filter_map(|(path, _)| path.first().map(String::as_str))
            .collect::<HashSet<_>>();
        let read_columns = assignments
            .iter()
            .flat_map(|(path, expr)| {
                let struct_column = path.first().filter(|_| path.len() > 1).map(String::as_str);
                expr.column_refs()
                    .into_iter()
                    .map(|column| column.name.as_str())
                    .chain(struct_column)
            })
            .collect::<HashSet<_>>();
        let scan_schema = LanceSchema {
            fields: schema
                .fields
                .iter()
                .filter(|field| {
                    !assigned_columns.contains(field.name.as_str())
                        || read_columns.contains(field.name.as_str())
                })
                .cloned()
                .collect(),
            metadata: schema.metadata.clone(),
        };
        let planner = Planner::new(Arc::new((&scan_schema).into()));

        let mut updates = BTreeMap::new();
        for (path, expr) in &assignments {
            insert_assignment(&mut updates, path, planner.create_physical_expr(expr)?)?;
        }

        Ok(Self {
            updates: Arc::new(updates),
            blob_columns: Arc::new(blob_columns),
            scan_schema,
        })
    }
}

/// Adds the assignment of `values` to the field at `path` under `fields`.
fn insert_assignment(
    fields: &mut BTreeMap<String, Assignment>,
    path: &[String],
    values: Arc<dyn PhysicalExpr>,
) -> Result<()> {
    match path {
        [] => Err(Error::internal("an update assigns an empty field path")),
        [name] => {
            fields.insert(name.clone(), Assignment::Value(values));
            Ok(())
        }
        [name, nested @ ..] => match fields
            .entry(name.clone())
            .or_insert_with(|| Assignment::Fields(BTreeMap::new()))
        {
            Assignment::Fields(nested_fields) => insert_assignment(nested_fields, nested, values),
            Assignment::Value(_) => Err(Error::internal(format!(
                "an update assigns '{name}' and a field nested in it"
            ))),
        },
    }
}

/// `path` quoted so that it resolves back to the same field.
fn field_path(path: &[String]) -> String {
    format_field_path_minimal(&path.iter().map(String::as_str).collect::<Vec<_>>())
}

/// The fields on the path to the field `column` names, starting with its
/// top-level column, if an update can assign that field.
///
/// A nested field must be reached through structs alone, since
/// [`UpdateJob::apply_updates`] rebuilds each struct around the assigned field.
/// Blob fields are laid out apart from the rest of their column and JSON
/// strings are only encoded for whole columns, so a nested field cannot be
/// assigned in a column that holds blobs, nor be or hold a JSON field.
fn resolve_assigned_field<'a>(
    schema: &'a LanceSchema,
    column: &str,
) -> Result<Vec<&'a LanceField>> {
    let fields = schema.resolve(column).ok_or_else(|| {
        Error::invalid_input(format!(
            "Column '{column}' does not exist in dataset schema: {schema:?}"
        ))
    })?;
    let [top_level, parents @ .., field] = fields.as_slice() else {
        return Ok(fields);
    };
    if let Some(parent) = std::iter::once(top_level)
        .chain(parents)
        .find(|parent| !matches!(parent.data_type(), DataType::Struct(_)))
    {
        return Err(Error::not_supported_source(
            format!(
                "Cannot assign '{column}': '{}' has type {}, and only fields nested in structs can be assigned",
                parent.name,
                parent.data_type()
            )
            .into(),
        ));
    }
    fn holds(field: &LanceField, matches: &dyn Fn(&LanceField) -> bool) -> bool {
        matches(field) || field.children.iter().any(|child| holds(child, matches))
    }
    if holds(top_level, &|field| field.is_blob() || field.is_blob_v2()) {
        return Err(Error::not_supported_source(
            format!(
                "Cannot assign '{column}' because column '{}' holds a blob field. Assign the whole column instead",
                top_level.name
            )
            .into(),
        ));
    }
    if holds(field, &|field| is_json_field(&Field::from(field))) {
        return Err(Error::not_supported_source(
            format!(
                "Cannot assign '{column}' because it is or holds a JSON field. Assign the whole column '{}' instead",
                top_level.name
            )
            .into(),
        ));
    }
    Ok(fields)
}

fn assignment_expr(dataset_schema: &LanceSchema, field: &LanceField, value: &str) -> Result<Expr> {
    let schema: Arc<ArrowSchema> = Arc::new(dataset_schema.into());
    let planner = Planner::new(schema.clone());
    // Only a number means the same in every integer type: an `Int32` cast to
    // `Date64` counts days, an `Int64` milliseconds.
    let mut expr = if field.data_type().is_numeric() {
        planner.parse_promoted_expr(value)
    } else {
        planner.parse_expr(value)
    }
    .map_err(box_error)
    .context(InvalidInputSnafu {})?;

    let df_schema = DFSchema::try_from(schema.as_ref().clone())?;
    let declared = Field::from(field);
    let src_type = expr
        .get_type(&df_schema)
        .map_err(box_error)
        .context(InvalidInputSnafu {})?;
    // Cast expression to the column's data type if necessary. Blob v2 fields
    // take bytes or an external reference struct, which `apply_updates` lays
    // out in the logical layout.
    let assigned = assignment_field(&declared, Some(&src_type), &field.name)?;
    let dest_type = assigned.data_type().clone();
    if has_json_fields(&assigned) {
        // A `CASE` has the type of its first branch until optimization coerces all
        // branches to one type, which is the type that is cast. Use it only for this
        // check: coercion drops the markers of JSON fields.
        let coerced_type = planner
            .optimize_expr(expr.clone())
            .map_err(box_error)
            .context(InvalidInputSnafu {})?
            .get_type(&df_schema)
            .map_err(box_error)
            .context(InvalidInputSnafu {})?;
        check_json_source(&assigned, &coerced_type, &field.name)?;
    }
    // A string assigned to a JSON field is logical JSON, not its LargeBinary storage.
    // Keep it as UTF-8 here so `apply_updates` can validate and encode it as JSONB.
    let is_json_string = is_json_field(&declared)
        && matches!(
            &src_type,
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
        );
    if dest_type != src_type && !is_json_string {
        // DataFusion rejects casting a nullable nested field to a non-nullable
        // one at plan time, whatever the values. Cast to the column type with
        // nested fields relaxed; `apply_updates` restores the declared type and
        // Arrow rejects real nulls there.
        expr = expr
            .cast_to(&relax_nested_nullability(&dest_type), &df_schema)
            .map_err(box_error)
            .context(InvalidInputSnafu {})?;
    }

    // Optimization applies casts to literals as well as coercing arithmetic.
    planner
        .optimize_expr(expr)
        .map_err(box_error)
        .context(InvalidInputSnafu {})
}

/// `data_type` with every nested field made nullable.
fn relax_nested_nullability(data_type: &DataType) -> DataType {
    let relax_field = |field: &FieldRef| -> FieldRef {
        Arc::new(
            field
                .as_ref()
                .clone()
                .with_data_type(relax_nested_nullability(field.data_type()))
                .with_nullable(true),
        )
    };
    match data_type {
        DataType::Struct(fields) => DataType::Struct(fields.iter().map(relax_field).collect()),
        DataType::List(field) => DataType::List(relax_field(field)),
        DataType::LargeList(field) => DataType::LargeList(relax_field(field)),
        DataType::FixedSizeList(field, size) => DataType::FixedSizeList(relax_field(field), *size),
        other => other.clone(),
    }
}

/// The evaluator can relax nullability and discard item names/metadata from
/// list literals. Restore the declared fields only when the storage types
/// match; keep struct names and logical extension types significant.
fn assignment_types_match(actual: &DataType, expected: &DataType) -> bool {
    fn fields_match(actual: &Field, expected: &Field) -> bool {
        let metadata = actual.metadata();
        let declared = expected.metadata();
        let extensions_match = metadata.get(ARROW_EXT_NAME_KEY) == declared.get(ARROW_EXT_NAME_KEY)
            && metadata.get(ARROW_EXT_META_KEY) == declared.get(ARROW_EXT_META_KEY);
        // Update planning deliberately keeps JSON text as strings. Attaching
        // the Arrow JSON marker here only prepares those strings for validation
        // and encoding, not for direct storage as Lance JSONB.
        let json_text = is_arrow_json_field(expected)
            && !metadata.contains_key(ARROW_EXT_NAME_KEY)
            && !metadata.contains_key(ARROW_EXT_META_KEY);
        (extensions_match || json_text)
            && assignment_types_match(actual.data_type(), expected.data_type())
    }
    match (actual, expected) {
        (DataType::List(actual), DataType::List(expected))
        | (DataType::LargeList(actual), DataType::LargeList(expected)) => {
            fields_match(actual, expected)
        }
        (DataType::FixedSizeList(actual, size), DataType::FixedSizeList(expected, len)) => {
            size == len && fields_match(actual, expected)
        }
        (DataType::Struct(actual), DataType::Struct(expected)) => {
            actual.len() == expected.len()
                && actual.iter().zip(expected).all(|(actual, expected)| {
                    actual.name() == expected.name() && fields_match(actual, expected)
                })
        }
        _ => actual == expected,
    }
}

/// Restore nested field names, metadata and nullability. Arrow rechecks the
/// nullability constraints when it rebuilds the nested array.
fn restore_assignment_type(
    values: ArrayRef,
    expected: &DataType,
    column: &str,
) -> DFResult<ArrayRef> {
    if values.data_type() == expected || !assignment_types_match(values.data_type(), expected) {
        return Ok(values);
    }
    arrow_cast::cast(values.as_ref(), expected).map_err(|error| {
        DataFusionError::ArrowError(
            Box::new(error),
            Some(format!("update for column '{column}'")),
        )
    })
}

/// Validate and encode JSON text inside assigned composite values before
/// restoring the on-disk field type. Already-typed JSON values need no work.
fn restore_assignment_values(
    mut values: ArrayRef,
    declared: &Field,
    column: &str,
) -> DFResult<ArrayRef> {
    if values.data_type() == declared.data_type() {
        return Ok(values);
    }
    if has_json_fields(declared) {
        let field = assignment_field(declared, Some(values.data_type()), column)
            .map_err(|error| DataFusionError::External(Box::new(error)))?;
        if has_arrow_json_fields(&field) {
            let transport = field
                .clone()
                .with_data_type(relax_nested_nullability(field.data_type()))
                .with_nullable(true);
            values = restore_assignment_type(values, transport.data_type(), column)?;
            let schema = Arc::new(ArrowSchema::new(vec![transport]));
            let batch = RecordBatch::try_new(schema, vec![values])?;
            let converted = convert_json_columns(&batch).map_err(|error| {
                DataFusionError::ArrowError(
                    Box::new(error),
                    Some(format!("encode update for JSON in column '{column}'")),
                )
            })?;
            values = converted.column(0).clone();
        }
    }
    restore_assignment_type(values, declared.data_type(), column)
}

/// Fail for a value of `declared` that holds JSON a read could not decode. An
/// expression does not say what its bytes hold, and one such value fails every
/// read that includes its row.
fn check_json_values(values: &ArrayRef, declared: &Field, column: &str) -> DFResult<()> {
    if !has_json_fields(declared) || values.data_type() != declared.data_type() {
        return Ok(());
    }
    let checked = if is_json_field(declared) {
        values
            .as_binary::<i64>()
            .iter()
            .flatten()
            .try_for_each(|value| try_decode_json(value).map(|_| ()))
    } else {
        // The caller rejects nulls that the column does not allow.
        let field = declared.clone().with_nullable(true);
        RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![field])),
            vec![values.clone()],
        )
        .and_then(|batch| convert_lance_json_to_arrow(&batch))
        .map(|_| ())
    };
    checked.map_err(|error| {
        DataFusionError::External(Box::new(Error::invalid_input(format!(
            "Cannot update JSON in column '{column}' with a value that is not JSON: {error}"
        ))))
    })
}

impl UpdateJob {
    /// Configure how deletion artifacts for source fragments are written.
    pub fn with_deletion_options(mut self, deletion_options: DeletionWriteOptions) -> Self {
        self.deletion_options = deletion_options;
        self
    }

    pub(in crate::dataset) fn with_fragments(mut self, fragments: Vec<Fragment>) -> Self {
        self.fragments = Some(fragments);
        self
    }

    pub(in crate::dataset) fn with_preserve_row_lineage(mut self, preserve: bool) -> Self {
        self.preserve_row_lineage = preserve;
        self
    }

    pub(in crate::dataset) fn write_version(&self) -> ConcreteFileVersion {
        self.write_version
    }

    pub(in crate::dataset) fn fragment_copy(
        dataset: Arc<Dataset>,
        fragments: Vec<Fragment>,
        write_version: ConcreteFileVersion,
    ) -> Self {
        Self {
            dataset,
            condition: None,
            updates: Arc::new(HashMap::new()),
            conflict_retries: 0,
            retry_timeout: Duration::from_secs(0),
            write_version,
            carry_created_at: false,
            fragments: Some(fragments),
            preserve_row_lineage: true,
            write_deletions: false,
            deletion_options: DeletionWriteOptions::default(),
            write_params: None,
            target_bases_info: None,
            transaction_properties: None,
        }
    }

    pub(in crate::dataset) fn with_write_params(mut self, write_params: WriteParams) -> Self {
        self.write_params = Some(write_params);
        self
    }

    pub(in crate::dataset) fn with_target_bases(
        mut self,
        target_bases: Vec<TargetBaseInfo>,
    ) -> Self {
        self.target_bases_info = Some(target_bases);
        self
    }

    /// Execute the update and commit it, retrying on concurrent conflicts.
    pub async fn execute(self) -> Result<UpdateResult> {
        let scope = OperationScope::start(ObservedOperation::Update, || None)?;
        let dataset = self.dataset.clone();
        let config = RetryConfig {
            max_retries: self.conflict_retries,
            retry_timeout: self.retry_timeout,
        };

        let result = Box::pin(execute_with_retry(
            UpdateRetryJob(self),
            dataset,
            config,
            &scope.stages(),
        ))
        .await?;
        scope.finish();
        Ok(result)
    }

    /// Execute the update physically without committing or constructing a
    /// [`Transaction`] envelope.
    ///
    /// On tables with stable row IDs, rewritten fragments carry per-row
    /// `created_at_version_meta` even when row lineage stays inline, so
    /// action-based callers (such as staged transactions publishing via
    /// `AddFragment`) preserve original row creation versions.
    pub async fn execute_uncommitted(self) -> Result<UncommittedUpdate> {
        let executed = self.execute_uncommitted_with_artifacts().await?;
        Ok(executed.uncommitted)
    }

    pub(in crate::dataset) async fn execute_uncommitted_with_artifacts(
        mut self,
    ) -> Result<ExecutedUpdate> {
        let scope = OperationScope::start(ObservedOperation::Update, || None)?;
        let stage = scope.stages().start("execute");
        self.carry_created_at = true;
        let executed = self.execute_impl().await?;
        stage.complete();
        scope.finish();
        Ok(executed)
    }

    pub(in crate::dataset) async fn execute_impl(self) -> Result<ExecutedUpdate> {
        let plan = UpdatePlan::try_new(&self.dataset, &self.updates)?;
        // Resolved before any IO, so a malformed budget fails the update
        // before it rewrites the rows rather than after. Only a table with
        // stable row ids carries lineage over, so no other table depends on
        // the setting.
        let spill_budget = if self.dataset.manifest.uses_stable_row_ids() {
            inline_row_lineage_max_bytes(&self.dataset)?
        } else {
            None
        };
        let mut scanner = self.dataset.scan();
        if let Some(fragments) = &self.fragments {
            scanner.with_fragments(fragments.clone());
        }
        let legacy_blob_ids = self
            .dataset
            .schema()
            .fields_pre_order()
            .filter(|field| field.is_blob() && !field.is_blob_v2())
            .filter_map(|field| u32::try_from(field.id).ok())
            .collect::<HashSet<_>>();
        if !legacy_blob_ids.is_empty() {
            scanner.blob_handling(BlobHandling::SomeBlobsBinary(legacy_blob_ids));
        }
        let use_row_addr_staging = self.dataset.manifest.uses_stable_row_ids()
            && self.dataset.supports_physical_row_selection();
        let has_blob_v2_columns = self
            .dataset
            .schema()
            .fields_pre_order()
            .any(|field| field.is_blob_v2());
        let mut projection = plan.scan_schema.clone();
        if use_row_addr_staging {
            // Capture physical addresses directly from the matched scan so we
            // avoid eager per-fragment lineage reads on unmatched fragments and
            // skip the dataset-wide reverse row-ID index build for deletions.
            scanner.with_row_address();
        } else {
            if has_blob_v2_columns {
                scanner.with_row_address();
            }
            scanner.with_row_id();
            // The rewritten rows keep their created-at versions. On a table that
            // may spill, read them here, where the source rows are in hand: once
            // their row ids spill the commit can no longer look them up. Elsewhere
            // the commit looks them up from the inline row ids, and reading them
            // would only build a column for every scanned row.
            if self.preserve_row_lineage
                && self.dataset.manifest.uses_stable_row_ids()
                && (spill_budget.is_some() || self.carry_created_at)
            {
                projection
                    .fields
                    .push(LanceField::try_from(&*ROW_CREATED_AT_VERSION_FIELD)?);
            }
        }
        scanner.project_with_schema(&projection)?;

        if let Some(expr) = &self.condition {
            scanner.filter_expr(expr.clone());
        }

        let stream = scanner
            .try_into_dfstream(scanner.execution_options())
            .await?;

        // Track matched row identities/addresses so we can delete them from the
        // existing fragments and carry lineage onto the rewritten fragments.
        enum CapturedUpdateRows {
            RowAddrs(std::sync::mpsc::Receiver<staging::CapturedRowAddrs>),
            RowIds(std::sync::mpsc::Receiver<crate::dataset::utils::CapturedRowIds>),
        }
        let (stream, captured_rx) = if use_row_addr_staging {
            let (stream, rx) = staging::make_rowaddr_capture_stream(
                from_datafusion_stream(stream),
                has_blob_v2_columns,
            )?;
            (stream, CapturedUpdateRows::RowAddrs(rx))
        } else {
            let (stream, rx) = capture_unordered_rowids(
                from_datafusion_stream(stream),
                self.dataset.manifest.uses_stable_row_ids(),
            )?;
            (stream, CapturedUpdateRows::RowIds(rx))
        };

        let scan_schema = stream.schema();
        let expected_schema: ArrowSchema = (&plan.scan_schema).into();
        if !has_blob_v2_columns && scan_schema.as_ref() != &expected_schema {
            return Err(Error::internal(format!(
                "Expected schema {:?} but got {:?}",
                expected_schema, scan_schema
            )));
        }

        let stream = if has_blob_v2_columns {
            let rewrite_plan = Arc::new(crate::dataset::blob::BlobV2BatchRewritePlan::try_new(
                self.dataset.schema(),
                scan_schema.as_ref(),
                false,
                false,
            )?);
            let output_schema = rewrite_plan.output_schema().clone();
            let dataset = self.dataset.clone();
            let transformed = stream.and_then(move |batch| {
                let dataset = dataset.clone();
                let rewrite_plan = rewrite_plan.clone();
                async move { rewrite_plan.transform_batch(&dataset, batch).await }
            });
            Box::pin(RecordBatchStreamAdapter::new(output_schema, transformed))
                as SendableRecordBatchStream
        } else {
            stream
        };
        let scan_schema = stream.schema();
        // The rewritten rows in dataset order. Assigned columns the scan skipped
        // take their dataset field, in the logical layout for blob v2.
        let schema = Arc::new(ArrowSchema::new_with_metadata(
            ArrowSchema::from(self.dataset.schema())
                .fields()
                .iter()
                .map(|field| {
                    if let Ok(scanned) = scan_schema.field_with_name(field.name()) {
                        Arc::new(scanned.clone())
                    } else if let Some(declared) = plan.blob_columns.get(field.name()) {
                        Arc::new(map_blob_fields(declared, &logical_blob_field))
                    } else {
                        field.clone()
                    }
                })
                .collect::<Vec<_>>(),
            scan_schema.metadata().clone(),
        ));

        let updated_blob_column_indices = schema
            .fields()
            .iter()
            .enumerate()
            .filter_map(|(column_idx, field)| {
                plan.blob_columns
                    .contains_key(field.name())
                    .then_some(column_idx)
            })
            .collect::<Vec<_>>();
        let mut write_params = self.write_params.clone().unwrap_or_default();
        write_params.allow_external_blob_outside_bases |= has_blob_v2_columns;
        let external_base_resolver = if updated_blob_column_indices.is_empty() {
            None
        } else {
            super::blob_v2_external_base_resolver(
                Some(self.dataset.as_ref()),
                &write_params,
                self.dataset.schema(),
            )
            .await?
        };

        let updates_ref = plan.updates.clone();
        let blob_columns = plan.blob_columns.clone();
        let output_schema = schema.clone();
        let stream = stream
            .map(move |batch| {
                let updates = updates_ref.clone();
                let blob_columns = blob_columns.clone();
                let output_schema = output_schema.clone();
                tokio::task::spawn_blocking(move || {
                    Self::apply_updates(batch?, &updates, &blob_columns, &output_schema)
                        .map_err(Error::from)
                })
            })
            .buffered(get_num_compute_intensive_cpus())
            .map(|res| match res {
                Ok(Ok(batch)) => Ok(batch),
                Ok(Err(err)) => Err(err),
                Err(e) => Err(DataFusionError::ExecutionJoin(Box::new(e)).into()),
            })
            .and_then(move |batch| {
                let external_base_resolver = external_base_resolver.clone();
                let updated_blob_column_indices = updated_blob_column_indices.clone();
                async move {
                    if let Some(resolver) = external_base_resolver.as_deref() {
                        let updated_blob_batch = batch.project(&updated_blob_column_indices)?;
                        let selected_rows = vec![true; batch.num_rows()];
                        crate::dataset::blob::validate_external_blob_references(
                            resolver,
                            &updated_blob_batch,
                            &selected_rows,
                        )
                        .await?;
                    }
                    Ok(batch)
                }
            });
        let stream = RecordBatchStreamAdapter::new(schema, stream);

        let created_blob_payloads = Some(BlobPayloadInventory::default());
        let (mut new_fragments, _) = write_fragments_internal_impl(
            self.write_version,
            Some(&self.dataset),
            self.dataset.table_state.storage.clone(),
            &self.dataset.table_state.base,
            self.dataset.schema().clone(),
            Box::pin(stream),
            write_params,
            self.target_bases_info.clone(),
            None,
            None,
            false,
            false,
            created_blob_payloads.clone(),
            None,
            None,
        )
        .await?;

        let num_updated_rows = new_fragments
            .iter()
            .map(|f| f.physical_rows.unwrap() as u64)
            .sum::<u64>();

        let row_addrs = match captured_rx {
            CapturedUpdateRows::RowAddrs(addr_rx) => {
                let captured_addrs = match addr_rx.try_recv() {
                    Ok(captured) => captured,
                    Err(err) => {
                        self.cleanup_uncommitted_artifacts(&new_fragments, &created_blob_payloads)
                            .await;
                        return Err(Error::internal(format!(
                            "Failed to receive row addresses: {}",
                            err
                        )));
                    }
                };
                let stage_result = async {
                    let (row_addrs, touched_fragment_ids) =
                        staging::resolve_captured_row_addrs(&captured_addrs, num_updated_rows)?;
                    if !self.preserve_row_lineage || row_addrs.is_empty() {
                        return Ok(row_addrs);
                    }
                    let include_created_at = spill_budget.is_some() || self.carry_created_at;
                    let loaded = staging::load_touched_fragment_lineage(
                        &self.dataset,
                        &touched_fragment_ids,
                        include_created_at,
                    )
                    .await?;
                    let (row_id_sequence, created_at_sequence) = staging::gather_carried_lineage(
                        &captured_addrs,
                        &loaded,
                        include_created_at,
                    )?;
                    self.place_rewritten_lineage(
                        &mut new_fragments,
                        &row_id_sequence,
                        created_at_sequence.as_ref(),
                        spill_budget,
                    )
                    .await?;
                    Ok(row_addrs)
                }
                .await;
                match stage_result {
                    Ok(row_addrs) => row_addrs,
                    Err(e) => {
                        self.cleanup_uncommitted_artifacts(&new_fragments, &created_blob_payloads)
                            .await;
                        return Err(e);
                    }
                }
            }
            CapturedUpdateRows::RowIds(row_id_rx) => {
                let removed_row_ids = match row_id_rx.try_recv() {
                    Ok(ids) => ids,
                    Err(err) => {
                        self.cleanup_uncommitted_artifacts(&new_fragments, &created_blob_payloads)
                            .await;
                        return Err(Error::internal(format!(
                            "Failed to receive row ids: {}",
                            err
                        )));
                    }
                };

                if self.preserve_row_lineage
                    && let Some(row_id_sequence) = removed_row_ids.row_id_sequence()
                {
                    let placed = self
                        .place_rewritten_lineage(
                            &mut new_fragments,
                            row_id_sequence,
                            removed_row_ids.created_at_sequence(),
                            spill_budget,
                        )
                        .await;
                    if let Err(e) = placed {
                        self.cleanup_uncommitted_artifacts(&new_fragments, &created_blob_payloads)
                            .await;
                        return Err(e);
                    }
                }

                if !self.write_deletions {
                    roaring::RoaringTreemap::new()
                } else {
                    // Apply deletions
                    let row_id_index = match get_row_id_index(&self.dataset).await {
                        Ok(idx) => idx,
                        Err(e) => {
                            self.cleanup_uncommitted_artifacts(
                                &new_fragments,
                                &created_blob_payloads,
                            )
                            .await;
                            return Err(e);
                        }
                    };
                    match removed_row_ids.row_addrs(row_id_index.as_deref()) {
                        Ok(addrs) => addrs.into_owned(),
                        Err(e) => {
                            self.cleanup_uncommitted_artifacts(
                                &new_fragments,
                                &created_blob_payloads,
                            )
                            .await;
                            return Err(e);
                        }
                    }
                }
            }
        };

        let read_version = self.dataset.manifest.version;

        if row_addrs.is_empty() && new_fragments.is_empty() {
            return Ok(ExecutedUpdate {
                uncommitted: UncommittedUpdate {
                    deletions: DeletionArtifacts::default(),
                    new_fragments,
                    affected_rows: RowAddrTreeMap::new(),
                    rows_updated: 0,
                    fields_for_preserving_frag_bitmap: Vec::new(),
                    read_version,
                },
                blob_payloads: created_blob_payloads,
                target_bases_info: self.target_bases_info,
            });
        }

        if !self.write_deletions {
            return Ok(ExecutedUpdate {
                uncommitted: UncommittedUpdate {
                    deletions: DeletionArtifacts::default(),
                    new_fragments,
                    affected_rows: RowAddrTreeMap::new(),
                    rows_updated: num_updated_rows,
                    fields_for_preserving_frag_bitmap: Vec::new(),
                    read_version,
                },
                blob_payloads: created_blob_payloads,
                target_bases_info: self.target_bases_info,
            });
        }

        let deletions = match write_deletions(
            self.dataset.table_view(),
            &row_addrs,
            &self.deletion_options,
        )
        .await
        {
            Ok(v) => v,
            Err(e) => {
                self.cleanup_uncommitted_artifacts(&new_fragments, &created_blob_payloads)
                    .await;
                return Err(e);
            }
        };
        let affected_rows = RowAddrTreeMap::from(row_addrs);

        // Assigning a field rewrites all of its descendants. Collect the full field
        // subtree so an index on a nested child field is recognized as modified and not
        // wrongly extended over the rewritten fragment. An index on an ancestor of an
        // assigned nested field depends on it too, while one on a sibling does not.
        let mut fields_for_preserving_frag_bitmap = Vec::new();
        for path in self.updates.keys() {
            if let Some(field) = self.dataset.schema().field(&field_path(path)) {
                collect_subtree_field_ids(field, &mut fields_for_preserving_frag_bitmap);
            }
        }

        Ok(ExecutedUpdate {
            uncommitted: UncommittedUpdate {
                deletions,
                new_fragments,
                affected_rows,
                rows_updated: num_updated_rows,
                fields_for_preserving_frag_bitmap,
                read_version,
            },
            blob_payloads: created_blob_payloads,
            target_bases_info: self.target_bases_info,
        })
    }

    /// Give each new fragment the row ids its rows carried before the rewrite
    /// and, where the lineage spills under `spill_budget` (or `carry_created_at`
    /// is enabled), their created-at versions too; see [`place_carried_row_lineage`].
    /// The last-updated-at version is the commit's to stamp.
    async fn place_rewritten_lineage(
        &self,
        new_fragments: &mut [Fragment],
        row_ids: &RowIdSequence,
        created_at: Option<&RowDatasetVersionSequence>,
        spill_budget: Option<usize>,
    ) -> Result<()> {
        let fragment_sizes = new_fragments
            .iter()
            .map(|f| f.physical_rows.unwrap() as u64)
            .collect::<Vec<_>>();
        let row_ids = rechunk_sequences([row_ids.clone()], fragment_sizes.iter().copied(), false)
            .map_err(|e| {
            Error::internal(format!(
                "Captured row ids not equal to number of rows written: {}",
                e
            ))
        })?;
        let created_at_chunks = created_at
            .map(|created_at| {
                rechunk_version_sequences(
                    [created_at.clone()],
                    fragment_sizes.iter().copied(),
                    false,
                )
                .map_err(|e| {
                    Error::internal(format!(
                        "Captured created-at versions not equal to number of rows written: {e}"
                    ))
                })
            })
            .transpose()?;
        match (spill_budget, created_at_chunks) {
            (Some(limit), Some(created_at_chunks)) => {
                for ((fragment, row_ids), created_at) in
                    new_fragments.iter_mut().zip(row_ids).zip(created_at_chunks)
                {
                    place_carried_row_lineage(&self.dataset, limit, &row_ids, &created_at)
                        .await?
                        .apply(fragment);
                    if self.carry_created_at && fragment.created_at_version_meta.is_none() {
                        fragment.created_at_version_meta =
                            Some(encode_created_at_meta(&created_at)?);
                    }
                }
            }
            (None, Some(created_at_chunks)) if self.carry_created_at => {
                for ((fragment, row_ids), created_at) in
                    new_fragments.iter_mut().zip(row_ids).zip(created_at_chunks)
                {
                    fragment.row_id_meta = Some(RowIdMeta::Inline(write_row_ids(&row_ids).into()));
                    fragment.created_at_version_meta = Some(encode_created_at_meta(&created_at)?);
                }
            }
            _ => {
                // Nothing can spill and `carry_created_at` is disabled: the row
                // ids stay inline and the commit resolves created-at versions
                // from them, as it always has.
                for (fragment, row_ids) in new_fragments.iter_mut().zip(row_ids) {
                    fragment.row_id_meta = Some(RowIdMeta::Inline(write_row_ids(&row_ids).into()));
                }
            }
        }
        Ok(())
    }

    /// Commit `executed` against `dataset` as an `Update` transaction.
    async fn commit_impl(
        &self,
        dataset: Arc<Dataset>,
        executed: ExecutedUpdate,
    ) -> Result<UpdateResult> {
        let artifacts = executed.commit_artifacts();
        let uncommitted = executed.uncommitted;
        let rows_updated = uncommitted.rows_updated;
        let affected_rows = uncommitted.affected_rows.clone();
        let Some(transaction) = build_update_transaction(
            uncommitted,
            dataset.table_view(),
            self.transaction_properties.clone(),
        )?
        else {
            return Ok(UpdateResult {
                new_dataset: dataset,
                rows_updated: 0,
            });
        };

        let new_dataset = CommitBuilder::new(dataset)
            .with_affected_rows(affected_rows)
            .with_inserted_row_count(0)
            .with_artifacts(artifacts)
            .execute(transaction)
            .await?;

        Ok(UpdateResult {
            new_dataset: Arc::new(new_dataset),
            rows_updated,
        })
    }

    /// Evaluate every SET expression against the scanned `batch` and lay the
    /// results out as `output_schema`.
    fn apply_updates(
        batch: RecordBatch,
        updates: &BTreeMap<String, Assignment>,
        blob_columns: &HashMap<String, Arc<Field>>,
        output_schema: &SchemaRef,
    ) -> DFResult<RecordBatch> {
        let mut assigned = HashMap::with_capacity(updates.len());
        for (column, assignment) in updates.iter() {
            let new_values = match assignment {
                Assignment::Value(expr) => {
                    let new_values = expr.evaluate(&batch)?.into_array(batch.num_rows())?;
                    let output_field = output_schema.field_with_name(column).ok();
                    if output_field.is_some_and(is_json_field)
                        && matches!(
                            new_values.data_type(),
                            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
                        )
                    {
                        let new_values = if new_values.data_type() == &DataType::Utf8View {
                            arrow_cast::cast(new_values.as_ref(), &DataType::Utf8).map_err(
                                |error| {
                                    DataFusionError::ArrowError(
                                        Box::new(error),
                                        Some(format!(
                                            "convert Utf8View update for JSON column '{column}'"
                                        )),
                                    )
                                },
                            )?
                        } else {
                            new_values
                        };
                        let json_array = JsonArray::try_from(new_values).map_err(|error| {
                            DataFusionError::ArrowError(
                                Box::new(error),
                                Some(format!("encode update for JSON column '{column}'")),
                            )
                        })?;
                        Arc::new(json_array.into_inner())
                    } else {
                        let new_values = if let Some(declared) = blob_columns.get(column) {
                            map_blob_values(&new_values, declared, None, column)?
                        } else if let Some(field) = output_field {
                            restore_assignment_values(new_values, field, column)?
                        } else {
                            new_values
                        };
                        if let Some(field) = output_field {
                            check_json_values(&new_values, field, column)?;
                        }
                        new_values
                    }
                }
                Assignment::Fields(fields) => {
                    let values = batch.column_by_name(column).ok_or_else(|| {
                        DataFusionError::Internal(format!("update scan is missing '{column}'"))
                    })?;
                    let declared = output_schema.field_with_name(column)?.data_type();
                    assign_fields(
                        values,
                        declared,
                        fields,
                        &batch,
                        &format_field_path_minimal(&[column]),
                    )?
                }
            };
            assigned.insert(column.as_str(), new_values);
        }
        let columns = output_schema
            .fields()
            .iter()
            .map(|field| match assigned.remove(field.name().as_str()) {
                Some(values) => Ok(values),
                None => batch.column_by_name(field.name()).cloned().ok_or_else(|| {
                    DataFusionError::Internal(format!("update scan is missing '{}'", field.name()))
                }),
            })
            .collect::<DFResult<Vec<_>>>()?;
        if let Some(column) = assigned.keys().next() {
            return Err(DataFusionError::Internal(format!(
                "update output has no column '{column}'"
            )));
        }
        Ok(RecordBatch::try_new(output_schema.clone(), columns)?)
    }

    async fn cleanup_uncommitted_artifacts(
        &self,
        new_fragments: &[Fragment],
        blob_payloads: &Option<BlobPayloadInventory>,
    ) {
        cleanup_data_fragments(
            &self.dataset.table_state.storage,
            &self.dataset.table_state.base,
            self.target_bases_info.as_deref(),
            new_fragments,
        )
        .await;
        if let Some(blob_payloads) = blob_payloads {
            blob_payloads.delete_all().await;
        }
    }
}

#[derive(Clone)]
struct UpdateRetryJob(UpdateJob);

impl RetryExecutor<Dataset> for UpdateRetryJob {
    type Data = ExecutedUpdate;
    type Result = UpdateResult;

    async fn execute_impl(&self) -> Result<Self::Data> {
        self.0.clone().execute_impl().await
    }

    async fn commit(&self, dataset: Arc<Dataset>, data: Self::Data) -> Result<Self::Result> {
        self.0.commit_impl(dataset, data).await
    }

    fn update_dataset(&mut self, dataset: Arc<Dataset>) {
        self.0.dataset = dataset;
    }
}

/// The field an expression of type `source` assigned to `field` is cast to.
/// Each blob v2 field beneath `field` takes bytes, or keeps the assigned type
/// where that is an external reference struct. Struct children of `source` are
/// matched by name and list items by position.
/// The struct `values` at `path`, laid out as `declared`, with the fields
/// `assignments` names replaced by their new values.
///
/// Every row comes out as a struct. A row where `values` is null gets the
/// assigned fields and nulls in the others, as SQL assigns a field of a null
/// composite value, so a non-nullable field left unassigned fails there.
fn assign_fields(
    values: &ArrayRef,
    declared: &DataType,
    assignments: &BTreeMap<String, Assignment>,
    batch: &RecordBatch,
    path: &str,
) -> DFResult<ArrayRef> {
    let (DataType::Struct(fields), Some(values)) = (declared, values.as_struct_opt()) else {
        return Err(DataFusionError::Internal(format!(
            "update of '{path}' expected a struct of type {declared}, got {}",
            values.data_type()
        )));
    };
    if values.num_columns() != fields.len() {
        return Err(DataFusionError::Internal(format!(
            "update of '{path}' expected {} struct fields, got {}",
            fields.len(),
            values.num_columns()
        )));
    }
    // DataFusion and Arrow leave a child unmasked under a null struct, so mask
    // the fields the struct keeps before it stops being null.
    let null_rows = values
        .nulls()
        .filter(|nulls| nulls.null_count() > 0)
        .map(|nulls| BooleanArray::new(!nulls.inner(), None));
    let mask = |child: &ArrayRef| -> DFResult<ArrayRef> {
        match &null_rows {
            Some(null_rows) => Ok(nullif(child.as_ref(), null_rows)?),
            None => Ok(child.clone()),
        }
    };
    let columns = fields
        .iter()
        .zip(values.columns())
        .map(|(field, child)| {
            let field_path = format!("{path}.{}", format_field_path_minimal(&[field.name()]));
            let new_values = match assignments.get(field.name()) {
                Some(Assignment::Value(expr)) => restore_assignment_values(
                    expr.evaluate(batch)?.into_array(batch.num_rows())?,
                    field,
                    &field_path,
                )?,
                Some(Assignment::Fields(nested)) => {
                    assign_fields(&mask(child)?, field.data_type(), nested, batch, &field_path)?
                }
                None => mask(child)?,
            };
            if !field.is_nullable() && new_values.logical_null_count() > 0 {
                return Err(DataFusionError::Execution(
                    match assignments.contains_key(field.name()) {
                        true => format!("Cannot assign null to non-nullable field '{field_path}'"),
                        false => format!(
                            "Cannot assign fields of '{path}' in a row where it is null, because its field '{field_path}' is not nullable"
                        ),
                    },
                ));
            }
            Ok(new_values)
        })
        .collect::<DFResult<Vec<_>>>()?;
    Ok(Arc::new(StructArray::try_new(
        fields.clone(),
        columns,
        None,
    )?))
}

fn assignment_field(field: &Field, source: Option<&DataType>, column: &str) -> Result<Field> {
    if field.is_blob_v2() {
        let data_type = match source {
            Some(DataType::Struct(reference)) => {
                check_external_blob_reference(reference, field, column)?;
                DataType::Struct(reference.clone())
            }
            _ => DataType::LargeBinary,
        };
        return Ok(Field::new(field.name(), data_type, field.is_nullable()));
    }
    let child = |child: &Arc<Field>, source: Option<&Field>| {
        if is_json_field(child) {
            match source {
                Some(source) if is_json_field(source) => return Ok(child.clone()),
                // Preserve text for the JSON encoder rather than letting
                // DataFusion cast it to the large-binary storage type.
                Some(source)
                    if matches!(
                        source.data_type(),
                        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
                    ) =>
                {
                    return Ok(Arc::new(
                        lance_json_to_arrow_json(child).with_data_type(source.data_type().clone()),
                    ));
                }
                None => return Ok(Arc::new(lance_json_to_arrow_json(child))),
                Some(source) if source.data_type() == &DataType::Null => {
                    return Ok(Arc::new(lance_json_to_arrow_json(child)));
                }
                Some(source) => {
                    return Err(Error::invalid_input(format!(
                        "Cannot assign {} to JSON field '{}' of column '{column}': \
                         expected JSON text or a typed JSON value",
                        source.data_type(),
                        child.name()
                    )));
                }
            }
        }
        assignment_field(child, source.map(Field::data_type), column).map(Arc::new)
    };
    let source_item = match source {
        Some(
            DataType::List(item) | DataType::LargeList(item) | DataType::FixedSizeList(item, _),
        ) => Some(item.as_ref()),
        _ => None,
    };
    let data_type = match field.data_type() {
        DataType::Struct(children) => {
            let source_children = match source {
                Some(DataType::Struct(source_children)) => Some(source_children),
                _ => None,
            };
            DataType::Struct(
                children
                    .iter()
                    .map(|field| {
                        let source = source_children
                            .and_then(|source_children| source_children.find(field.name()))
                            .map(|(_, source)| source.as_ref());
                        child(field, source)
                    })
                    .collect::<Result<_>>()?,
            )
        }
        DataType::List(item) => DataType::List(child(item, source_item)?),
        DataType::LargeList(item) => DataType::LargeList(child(item, source_item)?),
        _ => return Ok(field.clone()),
    };
    Ok(field.clone().with_data_type(data_type))
}

/// Refuse a source type whose cast to `assigned` would store the raw bytes of a
/// number in a JSON field. Arrow casts integers to `LargeBinary` but not to
/// `BinaryView`, which takes the same text and bytes.
fn check_json_source(assigned: &Field, source: &DataType, column: &str) -> Result<()> {
    fn with_json_views(field: &Field) -> Field {
        if is_json_field(field) {
            return field.clone().with_data_type(DataType::BinaryView);
        }
        let child = |child: &FieldRef| Arc::new(with_json_views(child));
        let data_type = match field.data_type() {
            DataType::Struct(children) => DataType::Struct(children.iter().map(child).collect()),
            DataType::List(item) => DataType::List(child(item)),
            DataType::LargeList(item) => DataType::LargeList(child(item)),
            DataType::FixedSizeList(item, size) => DataType::FixedSizeList(child(item), *size),
            DataType::Map(entries, sorted) => DataType::Map(child(entries), *sorted),
            _ => return field.clone(),
        };
        field.clone().with_data_type(data_type)
    }
    if !can_build_array(source) {
        return Ok(());
    }
    // Run the cast of the update on no rows. `can_cast_types` is not enough: it can
    // match the fields of a struct by position where the cast matches them by name.
    let no_rows = ColumnarValue::Array(new_empty_array(source));
    let casts_to = |field: &Field| {
        let data_type = relax_nested_nullability(field.data_type());
        no_rows.cast_to(&data_type, None).is_ok()
    };
    if casts_to(assigned) && !casts_to(&with_json_views(assigned)) {
        return Err(Error::invalid_input(format!(
            "Cannot assign {source} to column '{column}': JSON must be text, or bytes that \
             hold JSON. Cast a number to a string first"
        )));
    }
    Ok(())
}

/// Whether `new_empty_array` takes this type. It panics on types that no array can
/// have but SQL can name, such as `Dictionary(Utf8, Int64)`. Their casts fail later.
fn can_build_array(data_type: &DataType) -> bool {
    match data_type {
        DataType::Dictionary(keys, values) => {
            keys.is_dictionary_key_type() && can_build_array(values)
        }
        DataType::RunEndEncoded(run_ends, values) => {
            run_ends.data_type().is_run_ends_type() && can_build_array(values.data_type())
        }
        DataType::Map(entries, _) => {
            matches!(entries.data_type(), DataType::Struct(fields) if fields.len() == 2)
                && can_build_array(entries.data_type())
        }
        DataType::Struct(fields) => fields.iter().all(|f| can_build_array(f.data_type())),
        DataType::List(item)
        | DataType::LargeList(item)
        | DataType::ListView(item)
        | DataType::LargeListView(item)
        | DataType::FixedSizeList(item, _) => can_build_array(item.data_type()),
        DataType::Union(..) => false,
        _ => true,
    }
}

/// Refuse a struct assigned to the blob v2 field `blob` of `column` unless it
/// is an external reference.
fn check_external_blob_reference(reference: &Fields, blob: &Field, column: &str) -> Result<()> {
    let mut names = reference
        .iter()
        .map(|field| field.name().as_str())
        .collect::<Vec<_>>();
    names.sort_unstable();
    let is_reference_shape = matches!(names.as_slice(), ["uri"] | ["position", "size", "uri"]);
    // Float bounds are refused so a fractional bound cannot be truncated.
    let has_reference_types = reference.iter().all(|field| match field.data_type() {
        DataType::Null => true,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => field.name() == "uri",
        data_type => data_type.is_integer() && field.name() != "uri",
    });
    if is_reference_shape && has_reference_types {
        return Ok(());
    }
    let assigned = reference
        .iter()
        .map(|field| format!("{}: {}", field.name(), field.data_type()))
        .collect::<Vec<_>>()
        .join(", ");
    Err(Error::invalid_input(format!(
        "Cannot assign struct {{{assigned}}} to blob v2 field '{}' of column '{column}': \
         a blob v2 value must be bytes or an external reference struct with fields \
         {{uri}} or {{uri, position, size}}, where `uri` is a string and `position` and \
         `size` are integers",
        blob.name()
    )))
}

/// `field` with each blob v2 field beneath it replaced by `blob(field)`.
fn map_blob_fields(field: &Field, blob: &dyn Fn(&Field) -> Field) -> Field {
    if field.is_blob_v2() {
        return blob(field);
    }
    let child = |child: &Arc<Field>| Arc::new(map_blob_fields(child, blob));
    let data_type = match field.data_type() {
        DataType::Struct(children) => DataType::Struct(children.iter().map(child).collect()),
        DataType::List(item) => DataType::List(child(item)),
        DataType::LargeList(item) => DataType::LargeList(child(item)),
        _ => return field.clone(),
    };
    field.clone().with_data_type(data_type)
}

/// `values` of `field` with each blob v2 field beneath it laid out as logical
/// blob v2 values by `logical_blobs`; nesting, offsets and nulls are kept.
/// `live` marks the rows that are logically present (`None`: all of them):
/// rows under a null parent or outside the live list offsets are dead and are
/// never refused.
fn map_blob_values(
    values: &ArrayRef,
    field: &Field,
    live: Option<&NullBuffer>,
    column: &str,
) -> DFResult<ArrayRef> {
    if field.is_blob_v2() {
        return logical_blobs(values, field, live, column);
    }
    let output = map_blob_fields(field, &logical_blob_field);
    Ok(match (field.data_type(), output.data_type()) {
        (DataType::Struct(children), DataType::Struct(fields)) => {
            let values = values.as_struct();
            let live = NullBuffer::union(live, values.nulls());
            let columns = children
                .iter()
                .zip(values.columns())
                .map(|(child, values)| map_blob_values(values, child, live.as_ref(), column))
                .collect::<DFResult<Vec<_>>>()?;
            Arc::new(StructArray::try_new(
                fields.clone(),
                columns,
                values.nulls().cloned(),
            )?)
        }
        (DataType::List(item), DataType::List(output)) => {
            let values = values.as_list::<i32>();
            let live = crate::dataset::blob::live_list_items(values, live);
            Arc::new(ListArray::try_new(
                output.clone(),
                values.offsets().clone(),
                map_blob_values(values.values(), item, live.as_ref(), column)?,
                values.nulls().cloned(),
            )?)
        }
        (DataType::LargeList(item), DataType::LargeList(output)) => {
            let values = values.as_list::<i64>();
            let live = crate::dataset::blob::live_list_items(values, live);
            Arc::new(LargeListArray::try_new(
                output.clone(),
                values.offsets().clone(),
                map_blob_values(values.values(), item, live.as_ref(), column)?,
                values.nulls().cloned(),
            )?)
        }
        _ => values.clone(),
    })
}

/// Lay out values assigned to the blob v2 field `blob` of `column` as logical
/// blob v2 values: an external reference struct is converted by field name,
/// and bytes become inline `data`. Only rows marked by `live` are checked.
fn logical_blobs(
    values: &ArrayRef,
    blob: &Field,
    live: Option<&NullBuffer>,
    column: &str,
) -> DFResult<ArrayRef> {
    if let DataType::Struct(reference) = values.data_type() {
        // The evaluated type can differ from the type `set` checked, for
        // example after a CASE coerces its branches.
        check_external_blob_reference(reference, blob, column)
            .map_err(|error| DataFusionError::External(Box::new(error)))?;
        let refuse = |reason: String| {
            DataFusionError::External(Box::new(Error::invalid_input(format!(
                "Cannot assign the external blob reference in column '{column}': {reason}"
            ))))
        };
        // Safe, so a bound in a dead row cannot fail the batch; live rows are
        // checked below.
        let options = CastOptions {
            safe: true,
            ..Default::default()
        };
        let logical = cast_column(values, &BLOB_V2_LOGICAL_TYPE, &options)
            .map_err(|error| refuse(error.to_string()))?;
        let source = values.as_struct();
        let live = NullBuffer::union(live, source.nulls());
        for bound in ["position", "size"] {
            let (Some(source), Some(converted)) = (
                source.column_by_name(bound),
                logical.as_struct().column_by_name(bound),
            ) else {
                continue;
            };
            let source_nulls = source.logical_nulls();
            let refused = (0..source.len()).any(|row| {
                let row_live = match &live {
                    Some(live) => live.is_valid(row),
                    None => true,
                };
                let source_set = match &source_nulls {
                    Some(nulls) => nulls.is_valid(row),
                    None => true,
                };
                row_live && source_set && converted.is_null(row)
            });
            if refused {
                return Err(refuse(format!(
                    "`{bound}` must be a non-negative integer that fits in 64 bits"
                )));
            }
        }
        return Ok(logical);
    }
    let children = BLOB_V2_LOGICAL_FIELDS
        .iter()
        .map(|field| {
            if field.name() == "data" {
                values.clone()
            } else {
                new_null_array(field.data_type(), values.len())
            }
        })
        .collect();
    Ok(Arc::new(StructArray::try_new(
        BLOB_V2_LOGICAL_FIELDS.clone(),
        children,
        values.nulls().cloned(),
    )?))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::time::Duration;

    use crate::{
        dataset::{InsertBuilder, ReadParams, WriteParams, builder::DatasetBuilder},
        session::Session,
        utils::test::ThrottledStoreWrapper,
    };

    use super::*;

    use crate::dataset::rowids::{
        INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, SPILL_ROW_LINEAGE_CONFIG_KEY,
        read_spilled_row_ids, read_spilled_versions,
    };
    use crate::dataset::{ColumnAlteration, NewColumnTransform, WriteDestination, WriteMode};
    use crate::index::CreateIndexBuilder;
    use crate::index::DatasetIndexExt;
    use crate::index::vector::VectorIndexParams;
    use crate::utils::test::{DatagenExt, FailingProxyStore, FragmentCount, FragmentRowCount};
    use arrow::{
        array::AsArray,
        datatypes::{Int64Type, UInt32Type},
    };
    use arrow_array::record_batch;
    use arrow_array::types::{Float32Type, Int32Type};
    use arrow_array::{
        Decimal128Array, FixedSizeListArray, Float64Array, Int32Array, Int64Array, MapArray,
        RecordBatchIterator, StringArray, StructArray, TimestampMicrosecondArray, UInt32Array,
        UInt64Array,
    };
    use arrow_buffer::OffsetBuffer;
    use arrow_cast::display::array_value_to_string;
    use arrow_schema::{Field, Schema as ArrowSchema};
    use arrow_select::concat::concat_batches;
    use futures::{TryStreamExt, future::try_join_all};
    use lance_arrow::ARROW_EXT_NAME_KEY;
    use lance_arrow::json::{ARROW_JSON_EXT_NAME, is_arrow_json_field, json_field};
    use lance_core::ROW_ID;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_datagen::{Dimension, RowCount};
    use lance_file::version::LanceFileVersion;
    use lance_index::IndexType;
    use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
    use lance_io::storage::StorageParams;
    use lance_io::utils::testing::DelayConfig;
    use lance_linalg::distance::MetricType;
    use lance_table::feature_flags::FLAG_MIXED_DATA_FILE_VERSIONS;
    use lance_table::format::{BasePath, ROW_CREATED_AT_VERSION_FIELD_ID};
    use rstest::rstest;
    use tokio::sync::Barrier;

    /// Returns a dataset with 3 fragments, each with 10 rows.
    ///
    /// Also returns the TempDir, which should be kept alive as long as the
    /// dataset is being accessed. Once that is dropped, the temp directory is
    /// deleted.
    async fn make_test_dataset(
        version: LanceFileVersion,
        enable_stable_row_ids: bool,
    ) -> (Arc<Dataset>, TempStrDir) {
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from_iter_values(0..30)),
                Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
                    "foo", 30,
                ))),
            ],
        )
        .unwrap();

        let write_params = WriteParams {
            max_rows_per_file: 10,
            data_storage_version: Some(version),
            enable_stable_row_ids,
            ..Default::default()
        };

        let test_dir = TempStrDir::default();
        let test_uri = &test_dir;

        let batches = RecordBatchIterator::new([Ok(batch)], schema.clone());
        let ds = Dataset::write(batches, test_uri, Some(write_params))
            .await
            .unwrap();

        (Arc::new(ds), test_dir)
    }

    #[rstest]
    #[tokio::test]
    async fn update_uses_explicit_exact_version(
        #[values(
            None,
            Some(LanceFileVersion::V2_1),
            Some(LanceFileVersion::V2_2),
            Some(LanceFileVersion::V2_3)
        )]
        target: Option<LanceFileVersion>,
    ) {
        let (dataset, _test_dir) = make_test_dataset(LanceFileVersion::V2_0, false).await;

        let mut builder = UpdateBuilder::new(dataset)
            .update_where("id < 10")
            .unwrap()
            .set("name", "'bar'")
            .unwrap();
        if let Some(target) = target {
            builder = builder.data_storage_version(target);
        }
        let result = builder.build().unwrap().execute().await.unwrap();

        assert_eq!(
            result
                .new_dataset
                .manifest
                .data_storage_format
                .lance_file_format(),
            lance_file::version::ConcreteFileVersion::V2_0
        );
        assert!(
            result
                .new_dataset
                .manifest
                .fragments
                .iter()
                .flat_map(Fragment::referenced_lance_files)
                .any(|file| file.file_version().unwrap()
                    == target.unwrap_or(LanceFileVersion::V2_0).resolve())
        );
        assert_eq!(
            result.new_dataset.manifest.reader_feature_flags & FLAG_MIXED_DATA_FILE_VERSIONS != 0,
            target.is_some()
        );
        assert_eq!(
            result
                .new_dataset
                .count_rows(Some("name = 'bar'".to_string()))
                .await
                .unwrap(),
            10
        );

        let result = UpdateBuilder::new(result.new_dataset)
            .update_where("name = 'bar'")
            .unwrap()
            .set("name", "'baz'")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(result.rows_updated, 10);
        assert!(
            result
                .new_dataset
                .manifest
                .fragments
                .iter()
                .flat_map(Fragment::referenced_lance_files)
                .all(|file| file.file_version().unwrap() == ConcreteFileVersion::V2_0)
        );
        assert_eq!(
            result
                .new_dataset
                .count_rows(Some("name = 'baz'".to_string()))
                .await
                .unwrap(),
            10
        );
    }

    #[rstest]
    #[case(LanceFileVersion::Legacy, LanceFileVersion::V2_0)]
    #[case(LanceFileVersion::V2_0, LanceFileVersion::Legacy)]
    #[tokio::test]
    async fn update_rejects_cross_family_target(
        #[case] source: LanceFileVersion,
        #[case] target: LanceFileVersion,
    ) {
        let (dataset, _dir) = make_test_dataset(source, false).await;
        let error = UpdateBuilder::new(dataset)
            .set("name", "'bar'")
            .unwrap()
            .data_storage_version(target)
            .build()
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("V1 and V2 storage versions cannot be mixed")
        );
    }

    #[tokio::test]
    async fn no_op_update_ignores_explicit_exact_version() {
        let (dataset, _test_dir) = make_test_dataset(LanceFileVersion::V2_0, false).await;

        let result = UpdateBuilder::new(dataset)
            .update_where("id < 0")
            .unwrap()
            .set("name", "'bar'")
            .unwrap()
            .data_storage_version(LanceFileVersion::V2_1)
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();

        assert_eq!(result.rows_updated, 0);
        assert_eq!(
            result
                .new_dataset
                .manifest
                .data_storage_format
                .lance_file_format(),
            lance_file::version::ConcreteFileVersion::V2_0
        );
        assert_eq!(
            result.new_dataset.manifest.reader_feature_flags & FLAG_MIXED_DATA_FILE_VERSIONS,
            0
        );
    }

    #[tokio::test]
    async fn test_ifnull_on_large_unsigned_integers() {
        let ids = UInt64Array::from(vec![
            Some(1 << 24),
            Some((1 << 24) + 1),
            Some(u64::MAX >> 1),
            None,
        ]);
        let batch = RecordBatch::try_from_iter([("id", Arc::new(ids) as ArrayRef)]).unwrap();
        let dataset = InsertBuilder::new("memory://")
            .execute(vec![batch])
            .await
            .unwrap();

        let mut dataset = UpdateBuilder::new(Arc::new(dataset))
            .set("id", "ifnull(id, 0)")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset
            .as_ref()
            .clone();
        let batch = dataset.scan().try_into_batch().await.unwrap();
        let expected = UInt64Array::from(vec![1 << 24, (1 << 24) + 1, u64::MAX >> 1, 0]);
        assert_eq!(batch["id"].as_ref(), &expected);

        dataset.delete("ifnull(id, 0) = 16777217").await.unwrap();
        let batch = dataset.scan().try_into_batch().await.unwrap();
        let expected = UInt64Array::from(vec![1 << 24, u64::MAX >> 1, 0]);
        assert_eq!(batch["id"].as_ref(), &expected);
    }

    #[tokio::test]
    async fn test_ifnull_with_float_and_decimal() {
        let values = Float64Array::from(vec![Some(1e-16), Some(0.125), None]);
        let defaults = Decimal128Array::from(vec![Some(100), Some(200), Some(456)])
            .with_precision_and_scale(10, 2)
            .unwrap();
        let batch = RecordBatch::try_from_iter([
            ("v", Arc::new(values) as ArrayRef),
            ("d", Arc::new(defaults) as ArrayRef),
        ])
        .unwrap();
        let dataset = InsertBuilder::new("memory://")
            .execute(vec![batch])
            .await
            .unwrap();

        let dataset = UpdateBuilder::new(Arc::new(dataset))
            .set("v", "ifnull(v, d)")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset;
        let batch = dataset.scan().try_into_batch().await.unwrap();
        let expected = Float64Array::from(vec![1e-16, 0.125, 4.56]);
        assert_eq!(batch["v"].as_ref(), &expected);
    }

    #[tokio::test]
    async fn test_update_validation() {
        let (dataset, _test_dir) = make_test_dataset(LanceFileVersion::Legacy, false).await;

        let builder = UpdateBuilder::new(dataset);

        assert!(
            matches!(
                builder.clone().update_where("foo = 10"),
                Err(Error::InvalidInput { .. })
            ),
            "Should return error if condition references non-existent column"
        );

        assert!(
            matches!(
                builder.clone().set("foo", "1"),
                Err(Error::InvalidInput { .. })
            ),
            "Should return error if update key references non-existent column"
        );

        assert!(
            matches!(
                builder.clone().set("id", "id2 + 1"),
                Err(Error::InvalidInput { .. })
            ),
            "Should return error if update expression references non-existent column"
        );

        let err = builder.clone().set("id", "coalesce(id), 0").unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }) && err.to_string().contains("not valid"),
            "Should return error instead of keeping only the first of two expressions, got {err}"
        );

        assert!(
            matches!(builder.build(), Err(Error::InvalidInput { .. })),
            "Should return error if no update expressions are provided"
        );
    }

    #[rstest]
    #[case::integers("[3, 4]", Some(vec![Some(3.0), Some(4.0)]), None)]
    #[case::floats("[3.5, 4.5]", Some(vec![Some(3.5), Some(4.5)]), None)]
    #[case::integer_then_float("[3, 4.5]", Some(vec![Some(3.0), Some(4.5)]), None)]
    #[case::null_then_integer("[NULL, 4]", Some(vec![None, Some(4.0)]), None)]
    #[case::strings("['3.5', '4.5']", Some(vec![Some(3.5), Some(4.5)]), None)]
    #[case::invalid_element("['invalid', '4.5']", None, Some("Cannot cast string"))]
    #[case::all_null_elements("[NULL, NULL]", Some(vec![None, None]), None)]
    #[case::null_list("NULL", None, None)]
    #[case::short_list("[3]", None, Some("has length 1"))]
    #[case::long_list("[3, 4, 5]", None, Some("has length 3"))]
    #[tokio::test]
    async fn test_update_vector_literal(
        #[case] expression: &str,
        #[case] expected: Option<Vec<Option<f32>>>,
        #[case] cast_error: Option<&str>,
    ) {
        let dataset = lance_datagen::gen_batch()
            .col("id", lance_datagen::array::step::<Int64Type>())
            .col(
                "vector",
                lance_datagen::array::rand_vec::<Float32Type>(Dimension::from(2)),
            )
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(1))
            .await
            .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);

        let dataset = Arc::new(dataset);
        let original = dataset.scan().try_into_batch().await.unwrap();
        let result = async {
            UpdateBuilder::new(dataset.clone())
                .set("vector", expression)?
                .build()?
                .execute()
                .await
        }
        .await;
        if let Some(message) = cast_error {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
            assert!(error.to_string().contains(message), "{error}");
            let mut reopened = dataset.as_ref().clone();
            reopened.checkout_latest().await.unwrap();
            assert_eq!(reopened.version().version, dataset.version().version);
            assert_eq!(reopened.scan().try_into_batch().await.unwrap(), original);
            return;
        }
        let result = result.unwrap();
        assert_eq!(result.rows_updated, 2);
        let batch = result.new_dataset.scan().try_into_batch().await.unwrap();
        let actual = batch["vector"].as_fixed_size_list();
        let expected = arrow_array::FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            [expected.clone(), expected],
            2,
        );
        assert_eq!(actual, &expected);
    }

    #[rstest]
    #[tokio::test]
    async fn test_update_all(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::V2_0)] version: LanceFileVersion,
        #[values(false, true)] enable_stable_row_ids: bool,
    ) {
        let (dataset, _test_dir) = make_test_dataset(version, enable_stable_row_ids).await;

        let update_result = UpdateBuilder::new(dataset)
            .set("name", "'bar' || cast(id as string)")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();

        let dataset = update_result.new_dataset;
        let actual_batches = dataset
            .scan()
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let actual_batch = concat_batches(&actual_batches[0].schema(), &actual_batches).unwrap();

        let expected = RecordBatch::try_new(
            Arc::new(dataset.schema().into()),
            vec![
                Arc::new(Int64Array::from_iter_values(0..30)),
                Arc::new(StringArray::from_iter_values(
                    (0..30).map(|i| format!("bar{}", i)),
                )),
            ],
        )
        .unwrap();

        assert_eq!(actual_batch, expected);

        assert_eq!(dataset.get_fragments().len(), 1);
    }

    /// Arithmetic with a literal is not limited to the type of the column it
    /// reads: only the assigned column has to hold the result.
    #[tokio::test]
    async fn test_update_integer_arithmetic_does_not_wrap() {
        let batch = record_batch!(
            ("id", Int32, [0, 1, 2, 3]),
            ("qty", UInt8, [Some(0), Some(100), Some(200), None]),
            ("total", Int64, [0, 0, 0, 0])
        )
        .unwrap();
        let dataset = InsertBuilder::new("memory://")
            .execute(vec![batch])
            .await
            .unwrap();

        let updated = UpdateBuilder::new(Arc::new(dataset))
            .set("total", "qty * 100")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset;
        let batch = updated.scan().try_into_batch().await.unwrap();
        assert_eq!(
            batch["total"].as_primitive::<Int64Type>(),
            &Int64Array::from(vec![Some(0), Some(10_000), Some(20_000), None])
        );

        // The row with 0 has no value in an unsigned column.
        let error = UpdateBuilder::new(updated.clone())
            .set("qty", "qty - 1")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap_err();
        assert!(error.to_string().contains("cast value -1"), "{error}");

        let updated = UpdateBuilder::new(updated)
            .update_where("qty > 0")
            .unwrap()
            .set("qty", "qty - 1")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset;
        let mut scan = updated.scan();
        scan.filter("qty = 99 OR qty = 199").unwrap();
        assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), 2);
    }

    /// A date and a time read integers by the width of their type, so arithmetic
    /// assigned to one keeps the type of the column it reads.
    #[tokio::test]
    async fn test_update_temporal_from_integer_arithmetic() {
        let batch = RecordBatch::try_from_iter([
            ("n", Arc::new(Int32Array::from(vec![10])) as ArrayRef),
            ("big", Arc::new(UInt64Array::from(vec![3])) as ArrayRef),
            (
                "day",
                Arc::new(arrow_array::Date64Array::from(vec![0])) as ArrayRef,
            ),
            (
                "time",
                Arc::new(arrow_array::Time32SecondArray::from(vec![0])) as ArrayRef,
            ),
            (
                "flag",
                Arc::new(arrow_array::BooleanArray::from(vec![false])) as ArrayRef,
            ),
        ])
        .unwrap();
        let dataset = InsertBuilder::new("memory://")
            .execute(vec![batch])
            .await
            .unwrap();
        let updated = UpdateBuilder::new(Arc::new(dataset))
            .set("day", "n * 2")
            .unwrap()
            .set("time", "n + 5")
            .unwrap()
            .set("flag", "big - 1")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset;
        let batch = updated.scan().try_into_batch().await.unwrap();
        // An `Int32` counts days, an `Int64` would count milliseconds.
        assert_eq!(
            batch["day"].as_ref(),
            &arrow_array::Date64Array::from(vec![20 * 86_400_000]) as &dyn arrow_array::Array
        );
        assert_eq!(
            batch["time"].as_ref(),
            &arrow_array::Time32SecondArray::from(vec![15]) as &dyn arrow_array::Array
        );
        assert_eq!(
            batch["flag"].as_ref(),
            &arrow_array::BooleanArray::from(vec![true]) as &dyn arrow_array::Array
        );
    }

    /// `||` returns null for a null operand, but the result can still hold the bytes
    /// of the other operand in that slot.
    #[rstest]
    #[tokio::test]
    async fn test_update_concat_keeps_nulls(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::V2_0)] version: LanceFileVersion,
    ) {
        let batch = arrow_array::record_batch!(
            ("id", Int32, [0, 1, 2, 3]),
            ("name", Utf8, [Some("a"), None, Some("b"), None])
        )
        .unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                data_storage_version: Some(version),
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let updated = UpdateBuilder::new(Arc::new(dataset))
            .set("name", "name || '!'")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset;

        let actual = updated.scan().try_into_batch().await.unwrap();
        let expected = StringArray::from(vec![Some("a!"), None, Some("b!"), None]);
        assert_eq!(actual["name"].as_string::<i32>(), &expected);
    }

    #[rstest]
    #[tokio::test]
    async fn test_update_with_partial_scalar_index(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)] version: LanceFileVersion,
        #[values(false, true)] enable_stable_row_ids: bool,
    ) {
        let (dataset, _test_dir) = make_test_dataset(version, enable_stable_row_ids).await;
        let mut dataset = dataset.as_ref().clone();
        // The index leaves out the middle fragment, so the scan reads that one apart
        // from its neighbours and the matched rows arrive out of address order.
        let segment = dataset
            .create_index_builder(&["id"], IndexType::BTree, &ScalarIndexParams::default())
            .fragments(vec![0, 2])
            .execute_uncommitted()
            .await
            .unwrap();
        dataset
            .commit_existing_index_segments("id_idx", "id", vec![segment])
            .await
            .unwrap();

        let result = UpdateBuilder::new(Arc::new(dataset))
            .update_where("id >= 5")
            .unwrap()
            .set("name", "'bar' || cast(id as string)")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(result.rows_updated, 25);

        let dataset = result.new_dataset;
        dataset.validate().await.unwrap();
        let batch = dataset.scan().try_into_batch().await.unwrap();
        let ids = batch["id"].as_primitive::<Int64Type>().values();
        let names = batch["name"].as_string::<i32>();
        let mut actual = ids
            .iter()
            .zip(names)
            .map(|(id, name)| (*id, name.unwrap().to_string()))
            .collect::<Vec<_>>();
        actual.sort_unstable();
        let expected = (0..30)
            .map(|id| match id {
                0..5 => (id, "foo".to_string()),
                _ => (id, format!("bar{id}")),
            })
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
    }

    #[rstest]
    #[tokio::test]
    async fn test_update_conditional(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::V2_0)] version: LanceFileVersion,
        #[values(false, true)] enable_stable_row_ids: bool,
    ) {
        let (dataset, _test_dir) = make_test_dataset(version, enable_stable_row_ids).await;

        let original_fragments = dataset.get_fragments();

        let update_result = UpdateBuilder::new(dataset)
            .update_where("id >= 15")
            .unwrap()
            .set("name", "'bar' || cast(id as string)")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();

        let dataset = update_result.new_dataset;
        let actual_batches = dataset
            .scan()
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let actual_batch = concat_batches(&actual_batches[0].schema(), &actual_batches).unwrap();

        let expected = RecordBatch::try_new(
            Arc::new(dataset.schema().into()),
            vec![
                Arc::new(Int64Array::from_iter_values(0..30)),
                Arc::new(StringArray::from_iter_values(
                    (0..15)
                        .map(|_| "foo".to_string())
                        .chain((15..30).map(|i| format!("bar{}", i))),
                )),
            ],
        )
        .unwrap();

        assert_eq!(actual_batch, expected);

        let fragments = dataset.get_fragments();
        assert_eq!(fragments.len(), 3);

        // One fragment not touched (id = 0..10)
        assert_eq!(
            fragments[0].metadata().id,
            original_fragments[0].metadata().id
        );
        assert_eq!(
            fragments[0].metadata().files,
            original_fragments[0].metadata().files
        );
        assert_eq!(
            fragments[0].metadata().physical_rows,
            original_fragments[0].metadata().physical_rows
        );
        assert_eq!(
            fragments[0].metadata().row_id_meta,
            original_fragments[0].metadata().row_id_meta
        );
        // One fragment partially modified (id = 10..15)
        assert_eq!(
            fragments[1].metadata().files,
            original_fragments[1].metadata().files,
        );
        assert_eq!(
            fragments[1]
                .metadata()
                .deletion_file
                .as_ref()
                .and_then(|f| f.num_deleted_rows),
            Some(5)
        );
        // One fragment fully modified
        assert_eq!(fragments[2].metadata().physical_rows, Some(15));
    }

    #[rstest]
    #[case::utf8(r#"'{"after": true, "n": 2}'"#)]
    #[case::utf8_view(r#"arrow_cast('{"after": true, "n": 2}', 'Utf8View')"#)]
    #[tokio::test]
    async fn test_update_json_and_regular_columns(#[case] json_expression: &str) {
        let mut metadata = HashMap::new();
        metadata.insert(
            ARROW_EXT_NAME_KEY.to_string(),
            ARROW_JSON_EXT_NAME.to_string(),
        );
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8, true),
            Field::new("meta", DataType::Utf8, true).with_metadata(metadata),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from_iter_values([1, 2, 3])),
                Arc::new(StringArray::from(vec!["a", "b", "c"])),
                Arc::new(StringArray::from(vec![
                    r#"{"before":1}"#,
                    r#"{"before":2}"#,
                    r#"{"before":3}"#,
                ])),
            ],
        )
        .unwrap();

        let test_dir = TempStrDir::default();
        let batches = RecordBatchIterator::new([Ok(batch)], schema);
        let dataset = Arc::new(
            Dataset::write(batches, &test_dir, Some(WriteParams::default()))
                .await
                .unwrap(),
        );

        let physical_schema: ArrowSchema = dataset.schema().into();
        assert!(is_json_field(
            physical_schema.field_with_name("meta").unwrap()
        ));

        let update_result = UpdateBuilder::new(dataset)
            .update_where("id = 2")
            .unwrap()
            .set("name", "'updated'")
            .unwrap()
            .set("meta", json_expression)
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();

        let updated_dataset = update_result.new_dataset;
        let actual_batches = updated_dataset
            .scan()
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let actual_batch = concat_batches(&actual_batches[0].schema(), &actual_batches).unwrap();
        assert!(is_arrow_json_field(
            actual_batch.schema().field_with_name("meta").unwrap()
        ));

        let ids = actual_batch["id"].as_primitive::<Int64Type>();
        let names = actual_batch["name"].as_string::<i32>();
        let metas = actual_batch["meta"].as_string::<i32>();
        let updated_row_idx = ids.iter().position(|id| id == Some(2)).unwrap();

        assert_eq!(names.value(updated_row_idx), "updated");
        assert_eq!(metas.value(updated_row_idx), r#"{"after":true,"n":2}"#);

        let filtered_batch = updated_dataset
            .scan()
            .filter("json_extract(meta, '$.n') = '2'")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(filtered_batch.num_rows(), 1);
        assert_eq!(filtered_batch["id"].as_primitive::<Int64Type>().value(0), 2);
    }

    #[test]
    fn test_check_json_source_skips_types_without_arrays() {
        let source = "Dictionary(Utf8, Int64)".parse().unwrap();
        check_json_source(&json_field("j", true), &source, "j").unwrap();
    }

    /// `expected` is the stored value of the first row, or part of the error.
    #[rstest]
    #[case::text_bytes("j", "X'7b226b223a20317d'", Ok(r#"{"k": 1}"#))]
    #[case::jsonb("j", "j2", Ok(r#"{"n":1}"#))]
    #[case::empty("j", "X''", Ok("null"))]
    #[case::null("j", "NULL", Ok(""))]
    #[case::null_bytes("j", "CAST(NULL AS BINARY)", Ok(""))]
    #[case::number_as_text("j", "CAST(id AS STRING)", Ok("1"))]
    #[case::dictionary("j", "arrow_cast('5', 'Dictionary(Int32, Utf8)')", Ok("5"))]
    #[case::mixed_case("j", "CASE WHEN id = 1 THEN 5 ELSE '6' END", Ok("5"))]
    #[case::list("l", "array_append(l, j2)", Ok(r#"[1, {"n":1}]"#))]
    // The type of the first branch differs from the type of both.
    #[case::list_or_stored("l", "CASE WHEN id > 0 THEN ['5'] ELSE l END", Ok("[5]"))]
    #[case::list_number_as_text("l", "CASE WHEN id = 2 THEN [NULL] ELSE [5] END", Ok("[5]"))]
    #[case::map("m", "map(['a'], [j2])", Ok(r#"{a: {"n":1}}"#))]
    #[case::map_text("m", "map(['a'], ['5'])", Ok("{a: 5}"))]
    #[case::map_of_lists("ml", "map(['a'], [named_struct('j', '5')])", Ok("{a: [{j: 5}]}"))]
    #[case::map_reordered_struct_text(
        "ms",
        "map(['a'], [named_struct('n', '1', 'j', '32')])",
        Ok("{a: {j: 32, n: 1}}")
    )]
    #[case::map_partial_positional_struct(
        "ms",
        "map(['a'], [named_struct('x', '1', 'j', 32)])",
        Ok("{a: {j: 1, n: 32}}")
    )]
    #[case::list_partial_positional_struct(
        "f",
        "make_array(named_struct('x', '1', 'j', 32))",
        Ok("[{j: 1, n: 32}]")
    )]
    #[case::bad_bytes("j", "X'6e6f74'", Err("is not JSON"))]
    #[case::bad_bytes_in_one_row(
        "j",
        "CASE WHEN id = 2 THEN X'6e6f74' ELSE j END",
        Err("is not JSON")
    )]
    #[case::bad_list(
        "l",
        "array_append(l, arrow_cast('not', 'LargeBinary'))",
        Err("is not JSON")
    )]
    #[case::bad_map("m", "map(['a'], [X'6e6f74'])", Err("is not JSON"))]
    #[case::bad_map_text("m", "map(['a'], ['not'])", Err("is not JSON"))]
    #[case::bad_map_beside_blob(
        "b",
        "named_struct('blob', X'00', 'm', map(['a'], ['not']))",
        Err("is not JSON")
    )]
    // The bytes of the integer 32 read as JSON null.
    #[case::integer("j", "32", Err("Cast a number to a string first"))]
    #[case::integer_column("j", "id", Err("Cast a number to a string first"))]
    #[case::integer_in_one_row(
        "j",
        "CASE WHEN id = 1 THEN 5 END",
        Err("Cast a number to a string first")
    )]
    #[case::integer_map_of_lists(
        "ml",
        "map(['a'], [named_struct('j', 32)])",
        Err("Cast a number to a string first")
    )]
    #[case::integer_map_in_partial_struct(
        "b",
        "named_struct('m', map(['a'], [32]))",
        Err("Cast a number to a string first")
    )]
    #[case::integer_map("m", "map(['a'], [32])", Err("Cast a number to a string first"))]
    #[case::integer_map_after_null(
        "m",
        "CASE WHEN id = 1 THEN map(['a'], [NULL]) ELSE map(['a'], [32]) END",
        Err("Cast a number to a string first")
    )]
    #[case::integer_reordered_struct_in_map(
        "ms",
        "map(['a'], [named_struct('n', '1', 'j', 32)])",
        Err("Cast a number to a string first")
    )]
    #[case::integer_reordered_struct_in_fixed_size_list(
        "f",
        "named_struct('n', '1', 'j', 32)",
        Err("Cast a number to a string first")
    )]
    #[case::integer_reordered_struct_in_dictionary(
        "f",
        r#"arrow_cast(named_struct('n', '1', 'j', 32), 'Dictionary(Int32, Struct("n": Utf8, "j": Int64))')"#,
        Err("Cast a number to a string first")
    )]
    #[tokio::test]
    async fn test_update_json_values(
        #[case] column: &str,
        #[case] value: &str,
        #[case] expected: std::result::Result<&str, &str>,
    ) {
        let jsonb = |values: [&str; 2]| -> ArrayRef {
            let values = JsonArray::try_from_iter(values.map(Some)).unwrap();
            Arc::new(values.into_inner())
        };
        let list = ListArray::new(
            Arc::new(json_field("item", true)),
            OffsetBuffer::from_lengths([1, 1]),
            jsonb(["1", "2"]),
            None,
        );
        let map = |value: Field, values: ArrayRef| {
            let entries = StructArray::from(vec![
                (
                    Arc::new(Field::new("key", DataType::Utf8, false)),
                    Arc::new(StringArray::from(vec!["a", "b"])) as ArrayRef,
                ),
                (Arc::new(value), values),
            ]);
            MapArray::new(
                Arc::new(Field::new("entries", entries.data_type().clone(), false)),
                OffsetBuffer::from_lengths([1, 1]),
                entries,
                None,
                false,
            )
        };
        let structs = StructArray::from(vec![(Arc::new(json_field("j", true)), jsonb(["1", "2"]))]);
        let structs = ListArray::new(
            Arc::new(Field::new("item", structs.data_type().clone(), true)),
            OffsetBuffer::from_lengths([1, 1]),
            Arc::new(structs),
            None,
        );
        let map_of_lists = map(
            Field::new("value", structs.data_type().clone(), true),
            Arc::new(structs),
        );
        let named_structs: ArrayRef = Arc::new(StructArray::from(vec![
            (Arc::new(json_field("j", true)), jsonb(["1", "2"])),
            (
                Arc::new(Field::new("n", DataType::Utf8, true)),
                Arc::new(StringArray::from(vec!["x", "y"])) as ArrayRef,
            ),
        ]));
        let map_of_structs = map(
            Field::new("value", named_structs.data_type().clone(), true),
            named_structs.clone(),
        );
        let fixed_size_list = FixedSizeListArray::new(
            Arc::new(Field::new("item", named_structs.data_type().clone(), true)),
            1,
            named_structs,
            None,
        );
        let map = map(json_field("value", true), jsonb(["1", "2"]));
        let mut blobs = crate::BlobArrayBuilder::new(2);
        blobs.push_bytes(b"zero").unwrap();
        blobs.push_bytes(b"one").unwrap();
        let blob_and_map = StructArray::from(vec![
            (
                Arc::new(crate::blob_field("blob", true)),
                blobs.finish().unwrap(),
            ),
            (
                Arc::new(Field::new("m", map.data_type().clone(), true)),
                Arc::new(map.clone()) as ArrayRef,
            ),
        ]);
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int64, false),
            json_field("j", true),
            json_field("j2", true),
            Field::new("l", list.data_type().clone(), true),
            Field::new("m", map.data_type().clone(), true),
            Field::new("ms", map_of_structs.data_type().clone(), true),
            Field::new("ml", map_of_lists.data_type().clone(), true),
            Field::new("f", fixed_size_list.data_type().clone(), true),
            Field::new("b", blob_and_map.data_type().clone(), true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                jsonb(["1", "2"]),
                jsonb([r#"{"n":1}"#, r#"{"n":2}"#]),
                Arc::new(list),
                Arc::new(map),
                Arc::new(map_of_structs),
                Arc::new(map_of_lists),
                Arc::new(fixed_size_list),
                Arc::new(blob_and_map),
            ],
        )
        .unwrap();
        let test_dir = TempStrDir::default();
        let params = WriteParams {
            // Map columns need it.
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        };
        let batches = RecordBatchIterator::new([Ok(batch)], schema);
        let dataset = Dataset::write(batches, &test_dir, Some(params))
            .await
            .unwrap();
        let version = dataset.version().version;

        let result = async {
            UpdateBuilder::new(Arc::new(dataset))
                .set(column, value)?
                .build()?
                .execute()
                .await
        }
        .await;

        match expected {
            Ok(expected) => {
                let stored = result.unwrap().new_dataset.scan().try_into_batch().await;
                let stored = array_value_to_string(&stored.unwrap()[column], 0).unwrap();
                assert_eq!(stored, expected);
            }
            Err(expected) => {
                let error = result.unwrap_err();
                assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
                assert!(error.to_string().contains(expected), "{error}");
                let latest = Dataset::open(&test_dir).await.unwrap();
                assert_eq!(latest.version().version, version);
            }
        }
    }

    #[rstest]
    #[tokio::test]
    async fn test_update_concurrency(#[values(false, true)] enable_stable_row_ids: bool) {
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::UInt32, false),
            Field::new("value", DataType::UInt32, false),
        ]));
        let concurrency = 3;
        let initial_data = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt32Array::from_iter_values(0..concurrency)),
                Arc::new(UInt32Array::from_iter_values(std::iter::repeat_n(
                    0,
                    concurrency as usize,
                ))),
            ],
        )
        .unwrap();

        // Increase likelihood of contention by throttling the store
        let throttled = Arc::new(ThrottledStoreWrapper {
            config: DelayConfig {
                wait_list_per_call: Duration::from_millis(1),
                wait_get_per_call: Duration::from_millis(1),
                ..Default::default()
            },
        });
        let session = Arc::new(Session::default());

        let mut dataset = InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                store_params: Some(StorageParams {
                    backend_wrappers: vec![throttled.clone()],
                    ..Default::default()
                }),
                session: Some(session.clone()),
                enable_stable_row_ids,
                ..Default::default()
            })
            .execute(vec![initial_data])
            .await
            .unwrap();

        let barrier = Arc::new(Barrier::new(concurrency as usize));
        let mut handles = Vec::new();
        for i in 0..concurrency {
            let session_ref = session.clone();
            let barrier_ref = barrier.clone();
            let throttled_ref = throttled.clone();
            let handle = tokio::task::spawn(async move {
                let dataset = DatasetBuilder::from_uri("memory://")
                    .with_read_params(ReadParams {
                        store_params: Some(StorageParams {
                            backend_wrappers: vec![throttled_ref.clone()],
                            ..Default::default()
                        }),
                        session: Some(session_ref.clone()),
                        ..Default::default()
                    })
                    .load()
                    .await
                    .unwrap();

                let job = UpdateBuilder::new(Arc::new(dataset))
                    .update_where(&format!("id = {}", i))
                    .unwrap()
                    .set("value", "1")
                    .unwrap()
                    .build()
                    .unwrap();
                barrier_ref.wait().await;

                job.execute().await.unwrap();
            });
            handles.push(handle);
        }

        try_join_all(handles).await.unwrap();

        dataset.checkout_latest().await.unwrap();

        let data = dataset.scan().try_into_batch().await.unwrap();

        let mut ids = data["id"]
            .as_primitive::<UInt32Type>()
            .values()
            .iter()
            .copied()
            .collect::<Vec<_>>();
        ids.sort();
        assert_eq!(ids, vec![0, 1, 2],);
        let values = data["value"].as_primitive::<UInt32Type>().values();
        assert!(values.iter().all(|&value| value == 1));
    }

    #[rstest]
    #[tokio::test]
    async fn test_update_same_row_concurrency(#[values(false, true)] enable_stable_row_ids: bool) {
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::UInt32, false),
            Field::new("value", DataType::UInt32, false),
        ]));
        let concurrency = 3;
        // Create dataset with just one row that all workers will update
        let initial_data = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt32Array::from(vec![0])),
                Arc::new(UInt32Array::from(vec![10])),
            ],
        )
        .unwrap();

        // Increase likelihood of contention by throttling the store
        let throttled = Arc::new(ThrottledStoreWrapper {
            config: DelayConfig {
                wait_list_per_call: Duration::from_millis(1),
                wait_get_per_call: Duration::from_millis(1),
                ..Default::default()
            },
        });
        let session = Arc::new(Session::default());

        let mut dataset = InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                store_params: Some(StorageParams {
                    backend_wrappers: vec![throttled.clone()],
                    ..Default::default()
                }),
                session: Some(session.clone()),
                enable_stable_row_ids,
                ..Default::default()
            })
            .execute(vec![initial_data])
            .await
            .unwrap();

        let barrier = Arc::new(Barrier::new(concurrency as usize));
        let mut handles = Vec::new();
        for _i in 0..concurrency {
            let session_ref = session.clone();
            let barrier_ref = barrier.clone();
            let throttled_ref = throttled.clone();
            let handle = tokio::task::spawn(async move {
                let dataset = DatasetBuilder::from_uri("memory://")
                    .with_read_params(ReadParams {
                        store_params: Some(StorageParams {
                            backend_wrappers: vec![throttled_ref.clone()],
                            ..Default::default()
                        }),
                        session: Some(session_ref.clone()),
                        ..Default::default()
                    })
                    .load()
                    .await
                    .unwrap();

                let job = UpdateBuilder::new(Arc::new(dataset))
                    .update_where("id = 0")
                    .unwrap()
                    .set("value", "99")
                    .unwrap()
                    .build()
                    .unwrap();
                barrier_ref.wait().await;

                job.execute().await.unwrap();
            });
            handles.push(handle);
        }

        try_join_all(handles).await.unwrap();

        dataset.checkout_latest().await.unwrap();

        let data = dataset.scan().try_into_batch().await.unwrap();

        // With retry-based conflict resolution, all concurrent updates should succeed
        // Even though they all target the same row, they should not fail with commit conflicts
        // The final result should be exactly one row (not duplicated) because the retries
        // should work from the latest dataset state, preventing duplicate row creation
        let ids = data["id"].as_primitive::<UInt32Type>().values();
        assert_eq!(ids, &[0]);

        let values = data["value"].as_primitive::<UInt32Type>().values();
        assert_eq!(values, &[99]);
    }

    #[tokio::test]
    async fn test_row_ids_stable_after_update() {
        let (dataset, _test_dir) = make_test_dataset(LanceFileVersion::V2_0, true).await;

        let orig_batch = dataset.scan().with_row_id().try_into_batch().await.unwrap();
        let orig_row_ids = orig_batch
            .column_by_name(ROW_ID)
            .unwrap()
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        let orig_ids = orig_batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();

        let updated_batch = UpdateBuilder::new(dataset)
            .update_where("id >= 15")
            .unwrap()
            .set("name", "'updated'")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset
            .scan()
            .with_row_id()
            .try_into_batch()
            .await
            .unwrap();

        let updated_row_ids = updated_batch
            .column_by_name(ROW_ID)
            .unwrap()
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        let updated_ids = updated_batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();

        assert_eq!(orig_row_ids, updated_row_ids);
        assert_eq!(orig_ids, updated_ids);
    }

    #[tokio::test]
    async fn test_row_ids_stable_after_update_odd_id() {
        use std::collections::HashSet;

        let (dataset, _test_dir) = make_test_dataset(LanceFileVersion::V2_0, true).await;

        let orig_batch = dataset.scan().with_row_id().try_into_batch().await.unwrap();
        let orig_row_ids = orig_batch
            .column_by_name(ROW_ID)
            .unwrap()
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        let orig_ids = orig_batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let orig_names = orig_batch
            .column_by_name("name")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();

        let updated_batch = UpdateBuilder::new(dataset)
            .update_where("id % 2 = 1")
            .unwrap()
            .set("name", "'updated'")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset
            .scan()
            .with_row_id()
            .try_into_batch()
            .await
            .unwrap();

        let updated_row_ids = updated_batch
            .column_by_name(ROW_ID)
            .unwrap()
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        let updated_ids = updated_batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let updated_names = updated_batch
            .column_by_name("name")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();

        assert_eq!(
            orig_row_ids
                .values()
                .iter()
                .copied()
                .collect::<HashSet<_>>(),
            updated_row_ids
                .values()
                .iter()
                .copied()
                .collect::<HashSet<_>>()
        );
        assert_eq!(
            orig_ids.values().iter().copied().collect::<HashSet<_>>(),
            updated_ids.values().iter().copied().collect::<HashSet<_>>()
        );

        for i in 0..orig_row_ids.len() {
            let row_id = orig_row_ids.value(i);
            let updated_idx = updated_row_ids
                .iter()
                .position(|rid| rid == Some(row_id))
                .unwrap();
            let id = orig_ids.value(i);
            let updated_name = updated_names.value(updated_idx);
            if id % 2 == 1 {
                assert_eq!(updated_name, "updated");
            } else {
                assert_eq!(updated_name, orig_names.value(i));
            }
        }
    }

    #[tokio::test]
    async fn test_update_affects_index_fragment_bitmap() {
        let mut dataset = lance_datagen::gen_batch()
            .col(
                "str",
                lance_datagen::array::cycle_utf8_literals(&["a", "b", "c", "d", "e", "f"]),
            )
            .col(
                "vec",
                lance_datagen::array::rand_vec::<Float32Type>(Dimension::from(4)),
            )
            .into_ram_dataset_with_params(
                FragmentCount::from(2),
                FragmentRowCount::from(3),
                Some(WriteParams {
                    max_rows_per_file: 3,
                    enable_stable_row_ids: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();

        let scalar_params = ScalarIndexParams::for_builtin(BuiltinIndexType::Inverted);
        let segment =
            CreateIndexBuilder::new(&mut dataset, &["str"], IndexType::Inverted, &scalar_params)
                .name("str_idx".to_string())
                .execute_uncommitted()
                .await
                .unwrap();
        let legacy_segment = crate::utils::test::as_legacy_row_id_segment(segment);
        // Genuine legacy v0 segments predate staged coverage receipts; drop the
        // v2 build receipt written by `execute_uncommitted`.
        dataset
            .table_state
            .storage
            .delete(
                &dataset
                    .indices_dir()
                    .join(legacy_segment.uuid.to_string())
                    .join(crate::index::provenance::STAGED_COVERAGE_FILE),
            )
            .await
            .unwrap();
        dataset
            .commit_existing_index_segments("str_idx", "str", vec![legacy_segment])
            .await
            .unwrap();

        let vector_params = VectorIndexParams::ivf_flat(1, MetricType::L2);
        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                Some("vec_idx".to_string()),
                &vector_params,
                true,
            )
            .await
            .unwrap();

        let indices = dataset.load_indices().await.unwrap();
        let str_index = indices.iter().find(|idx| idx.name == "str_idx").unwrap();
        let vec_index = indices.iter().find(|idx| idx.name == "vec_idx").unwrap();

        assert_eq!(
            str_index
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            vec![0, 1]
        );
        assert_eq!(
            vec_index
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            vec![0, 1]
        );

        let updated_dataset = UpdateBuilder::new(Arc::new(dataset))
            .update_where("str = 'e'")
            .unwrap()
            .set("vec", "array[25.0, 26.0, 27.0, 28.0]")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset;

        let updated_indices = updated_dataset.load_indices().await.unwrap();
        let updated_str_index = updated_indices
            .iter()
            .find(|idx| idx.name == "str_idx")
            .unwrap();
        let updated_vec_index = updated_indices
            .iter()
            .find(|idx| idx.name == "vec_idx")
            .unwrap();

        let str_bitmap = updated_str_index.fragment_bitmap.as_ref().unwrap();
        assert_eq!(str_bitmap.len(), 3);
        assert_eq!(str_bitmap.iter().collect::<Vec<_>>(), vec![0, 1, 2]);

        let vec_bitmap = updated_vec_index.fragment_bitmap.as_ref().unwrap();
        assert_eq!(vec_bitmap.len(), 2);
        assert_eq!(vec_bitmap.iter().collect::<Vec<_>>(), vec![0, 1]);

        let fragments = updated_dataset.get_fragments();
        assert!(fragments.len() > 2);

        let second_fragment = &fragments[1];
        assert!(
            second_fragment
                .get_deletion_vector()
                .await
                .unwrap()
                .is_some()
        );
    }

    #[rstest]
    #[case::zone_map(BuiltinIndexType::ZoneMap, IndexType::ZoneMap, "i", "i < 100", 100)]
    #[case::bloom_filter(BuiltinIndexType::BloomFilter, IndexType::BloomFilter, "i", "i = 0", 1)]
    #[case::btree(BuiltinIndexType::BTree, IndexType::BTree, "i", "i < 100", 100)]
    #[case::fm(
        BuiltinIndexType::Fm,
        IndexType::Fm,
        "text",
        "contains(text, 'needle')",
        50
    )]
    #[tokio::test]
    async fn test_addr_domain_index_does_not_cover_rewritten_update_fragment(
        #[case] builtin: BuiltinIndexType,
        #[case] index_type: IndexType,
        #[case] indexed_column: &str,
        #[case] query: &str,
        #[case] expected_rows: usize,
    ) {
        let mut dataset = lance_datagen::gen_batch()
            .col("i", lance_datagen::array::step::<Int32Type>())
            .col("category", lance_datagen::array::step::<Int32Type>())
            .col(
                "text",
                lance_datagen::array::cycle_utf8_literals(&["needle", "haystack"]),
            )
            .into_ram_dataset_with_params(
                FragmentCount::from(1),
                FragmentRowCount::from(100),
                Some(WriteParams {
                    max_rows_per_file: 100,
                    enable_stable_row_ids: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();

        dataset
            .create_index(
                &[indexed_column],
                index_type,
                Some("addr_idx".to_string()),
                &ScalarIndexParams::for_builtin(builtin),
                true,
            )
            .await
            .unwrap();

        let before = dataset
            .scan()
            .filter(query)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(before.num_rows(), expected_rows);

        let dataset = UpdateBuilder::new(Arc::new(dataset))
            .update_where("i < 20")
            .unwrap()
            .set("category", "-1")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset;

        let indices = dataset.load_indices().await.unwrap();
        let index = indices
            .iter()
            .find(|index| index.name == "addr_idx")
            .unwrap();
        assert_eq!(
            index
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            vec![0],
            "the address-domain index must not cover the rewritten fragment"
        );

        // Regression for https://github.com/lance-format/lance/issues/8278: a later
        // update must find rows moved out of the address-domain index's coverage.
        let second_update = UpdateBuilder::new(dataset)
            .update_where(query)
            .unwrap()
            .set("category", "-2")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(second_update.rows_updated, expected_rows as u64);
        let dataset = second_update.new_dataset;

        let after = dataset
            .scan()
            .filter(query)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(after.num_rows(), expected_rows);

        let updated = dataset
            .scan()
            .filter("category = -2")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(updated.num_rows(), expected_rows);
    }

    /// Regression test for https://github.com/lance-format/lance/issues/8076
    ///
    /// A bloom filter index reports matches as physical row addresses. An update that
    /// replaces every row of a fragment removes that fragment, but the index keeps the
    /// addresses it holds for it, so translating its results to row ids has to tolerate
    /// a fragment that is gone rather than fail with an internal error.
    #[tokio::test]
    async fn test_addr_domain_index_after_update_drops_fragment() {
        let mut dataset = lance_datagen::gen_batch()
            .col("i", lance_datagen::array::step::<Int32Type>())
            .into_ram_dataset_with_params(
                FragmentCount::from(2),
                FragmentRowCount::from(3),
                Some(WriteParams {
                    max_rows_per_file: 3,
                    enable_stable_row_ids: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();

        dataset
            .create_index(
                &["i"],
                IndexType::BloomFilter,
                Some("i_idx".to_string()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter),
                true,
            )
            .await
            .unwrap();

        // Rewrites all of fragment 1 (rows 3, 4, 5), which drops the fragment.
        let dataset = UpdateBuilder::new(Arc::new(dataset))
            .update_where("i >= 3")
            .unwrap()
            .set("i", "-1")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset;
        assert!(dataset.get_fragments().iter().all(|frag| frag.id() != 1));

        // The index still holds a block for the dropped fragment, and a bloom filter
        // cannot rule out a value it once held, so this query is the one that reaches
        // the index with addresses in that fragment.
        let matched = dataset
            .scan()
            .filter("i = 4")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(matched.num_rows(), 0);

        let updated = dataset
            .scan()
            .filter("i = -1")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(updated.num_rows(), 3);
    }

    #[tokio::test]
    async fn test_update_mixed_indexed_unindexed_fragments() {
        let mut dataset = lance_datagen::gen_batch()
            .col(
                "str",
                lance_datagen::array::cycle_utf8_literals(&["a", "b", "c", "d", "e", "f"]),
            )
            .col(
                "vec",
                lance_datagen::array::rand_vec::<Float32Type>(Dimension::from(4)),
            )
            .into_ram_dataset_with_params(
                FragmentCount::from(2),
                FragmentRowCount::from(3),
                Some(WriteParams {
                    max_rows_per_file: 3,
                    enable_stable_row_ids: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();

        dataset
            .create_index(
                &["str"],
                IndexType::Scalar,
                Some("str_idx".to_string()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();

        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                Some("vec_idx".to_string()),
                &VectorIndexParams::ivf_flat(1, MetricType::L2),
                true,
            )
            .await
            .unwrap();

        let initial_indices = dataset.load_indices().await.unwrap();
        let str_index = initial_indices
            .iter()
            .find(|idx| idx.name == "str_idx")
            .unwrap();
        let vec_index = initial_indices
            .iter()
            .find(|idx| idx.name == "vec_idx")
            .unwrap();

        assert_eq!(
            str_index
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            vec![0, 1]
        );
        assert_eq!(
            vec_index
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            vec![0, 1]
        );

        // insert data to create the third frag
        let new_batch = lance_datagen::gen_batch()
            .col(
                "str",
                lance_datagen::array::cycle_utf8_literals(&["g", "h", "i"]),
            )
            .col(
                "vec",
                lance_datagen::array::rand_vec::<Float32Type>(Dimension::from(4)),
            )
            .into_batch_rows(RowCount::from(3))
            .unwrap();

        dataset = InsertBuilder::new(WriteDestination::Dataset(Arc::new(dataset)))
            .with_params(&WriteParams {
                mode: WriteMode::Append,
                enable_stable_row_ids: true,
                ..Default::default()
            })
            .execute(vec![new_batch])
            .await
            .unwrap();

        assert_eq!(dataset.get_fragments().len(), 3);

        let indices_after_insert = dataset.load_indices().await.unwrap();
        let str_index_after_insert = indices_after_insert
            .iter()
            .find(|idx| idx.name == "str_idx")
            .unwrap();
        let vec_index_after_insert = indices_after_insert
            .iter()
            .find(|idx| idx.name == "vec_idx")
            .unwrap();

        assert_eq!(
            str_index_after_insert
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .len(),
            2
        );
        assert!(
            !str_index_after_insert
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .contains(2)
        );
        assert_eq!(
            vec_index_after_insert
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .len(),
            2
        );
        assert!(
            !vec_index_after_insert
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .contains(2)
        );

        let updated_dataset = UpdateBuilder::new(Arc::new(dataset))
            // 'a' in fragment 0，'g' in fragment 2, and frag 2 not in frag bitmap
            .update_where("str = 'a' OR str = 'g'")
            .unwrap()
            .set("vec", "array[99.0, 99.0, 99.0, 99.0]")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset;

        // reload indices
        let updated_indices = updated_dataset.load_indices().await.unwrap();
        let updated_str_index = updated_indices
            .iter()
            .find(|idx| idx.name == "str_idx")
            .unwrap();
        let updated_vec_index = updated_indices
            .iter()
            .find(|idx| idx.name == "vec_idx")
            .unwrap();

        let str_bitmap = updated_str_index.fragment_bitmap.as_ref().unwrap();
        let vec_bitmap = updated_vec_index.fragment_bitmap.as_ref().unwrap();

        assert!(updated_dataset.get_fragments().len() > 3);
        assert_eq!(str_bitmap.len(), 2);
        assert_eq!(vec_bitmap.len(), 2);

        // frag 3 not in the index's frag bitmap
        for &fragment_id in str_bitmap.iter().collect::<Vec<_>>().iter() {
            assert!(
                fragment_id < 2,
                "str index bitmap should not contain fragments with unindexed data, found fragment {}",
                fragment_id
            );
        }

        // frag 3 not in the index's frag bitmap
        for &fragment_id in vec_bitmap.iter().collect::<Vec<_>>().iter() {
            assert!(
                fragment_id < 2,
                "vec index bitmap should not contain fragments with unindexed data, found fragment {}",
                fragment_id
            );
        }
    }

    #[tokio::test]
    async fn test_update_by_rowid() {
        let (dataset, _test_dir) = make_test_dataset(LanceFileVersion::Stable, true).await;

        let orig_batch = dataset.scan().with_row_id().try_into_batch().await.unwrap();
        let orig_row_ids = orig_batch
            .column_by_name(ROW_ID)
            .unwrap()
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        let orig_ids = orig_batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();

        let target_idx = 5;
        let target_row_id = orig_row_ids.value(target_idx);
        let target_id = orig_ids.value(target_idx);

        let update_result = UpdateBuilder::new(dataset)
            .update_where(&format!("_rowid = {}", target_row_id))
            .unwrap()
            .set("name", "'updated'")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();

        assert_eq!(update_result.rows_updated, 1);

        let updated_batch = update_result
            .new_dataset
            .scan()
            .with_row_id()
            .try_into_batch()
            .await
            .unwrap();
        let updated_ids = updated_batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let updated_names = updated_batch
            .column_by_name("name")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();

        for i in 0..updated_ids.len() {
            if updated_ids.value(i) == target_id {
                assert_eq!(updated_names.value(i), "updated");
            } else {
                assert_eq!(updated_names.value(i), "foo");
            }
        }
    }

    #[tokio::test]
    async fn test_update_by_rowid_in_list() {
        let (dataset, _test_dir) = make_test_dataset(LanceFileVersion::Stable, true).await;

        let orig_batch = dataset.scan().with_row_id().try_into_batch().await.unwrap();
        let orig_row_ids = orig_batch
            .column_by_name(ROW_ID)
            .unwrap()
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        let orig_ids = orig_batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();

        let target_indices = [3, 7, 15];
        let target_row_ids: Vec<u64> = target_indices
            .iter()
            .map(|&i| orig_row_ids.value(i))
            .collect();
        let target_ids: std::collections::HashSet<i64> =
            target_indices.iter().map(|&i| orig_ids.value(i)).collect();
        let in_list: String = target_row_ids
            .iter()
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(", ");

        let update_result = UpdateBuilder::new(dataset)
            .update_where(&format!("_rowid IN ({})", in_list))
            .unwrap()
            .set("name", "'updated'")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();

        assert_eq!(update_result.rows_updated, 3);

        let updated_batch = update_result
            .new_dataset
            .scan()
            .with_row_id()
            .try_into_batch()
            .await
            .unwrap();
        let updated_ids = updated_batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let updated_names = updated_batch
            .column_by_name("name")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();

        for i in 0..updated_ids.len() {
            if target_ids.contains(&updated_ids.value(i)) {
                assert_eq!(updated_names.value(i), "updated");
            } else {
                assert_eq!(updated_names.value(i), "foo");
            }
        }
    }

    fn count_data_files(base_dir: &str) -> usize {
        let data_dir = std::path::Path::new(base_dir).join("data");
        if !data_dir.exists() {
            return 0;
        }
        std::fs::read_dir(data_dir)
            .unwrap()
            .filter(|e| e.as_ref().unwrap().path().is_file())
            .count()
    }

    /// Site 4 in PR #6320: when `write::apply_deletions` fails after the new
    /// rewrite fragments have been written, those new data files must be cleaned up.
    #[tokio::test]
    async fn test_update_cleans_up_data_on_apply_deletions_failure() {
        use crate::utils::test::FailingProxyStore;
        use lance_io::storage::StorageParams;

        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from_iter_values(0..30)),
                Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
                    "foo", 30,
                ))),
            ],
        )
        .unwrap();

        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();
        // Prefix `/` so Windows drive letters (e.g. `C:`) don't get parsed as
        // the URL authority.
        let path_prefix = if test_uri.starts_with('/') { "" } else { "/" };
        let routed_uri = format!("file-object-store://{path_prefix}{test_uri}");

        let write_params = WriteParams {
            max_rows_per_file: 10,
            data_storage_version: Some(LanceFileVersion::V2_1),
            ..Default::default()
        };
        let batches = RecordBatchIterator::new([Ok(batch)], schema.clone());
        Dataset::write(batches, &routed_uri, Some(write_params))
            .await
            .unwrap();

        let baseline_files = count_data_files(test_uri);
        assert!(baseline_files > 0);

        // Fail writes to `_deletions/`: this is where `apply_deletions` writes
        // the new deletion file. The rewrite fragments (in `data/`) are written
        // earlier and should be successfully created, then cleaned up on failure.
        let failing = Arc::new(FailingProxyStore::new());
        failing.fail_when("put", "_deletions", "injected deletions failure");
        failing.fail_when("put_multipart", "_deletions", "injected deletions failure");

        let dataset = DatasetBuilder::from_uri(&routed_uri)
            .with_read_params(ReadParams {
                store_params: Some(StorageParams {
                    backend_wrappers: vec![failing.clone()],
                    ..Default::default()
                }),
                ..Default::default()
            })
            .load()
            .await
            .unwrap();

        let result = UpdateBuilder::new(Arc::new(dataset))
            .update_where("id < 5")
            .unwrap()
            .set("name", "'bar'")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await;

        assert!(
            result.is_err(),
            "Update should fail when deletion-file write fails"
        );

        assert_eq!(
            count_data_files(test_uri),
            baseline_files,
            "Rewritten data files should be cleaned up on apply_deletions failure"
        );
    }

    /// On a table that cannot spill, or when nothing an update carries over
    /// exceeds the inline budget, the new fragments carry only inline row ids:
    /// the commit resolves their created-at versions, as it always has.
    #[rstest]
    #[case::not_opted_in(false)]
    #[case::under_budget(true)]
    #[tokio::test]
    async fn update_leaves_inline_created_at_to_the_commit(#[case] opted_in: bool) {
        let (dataset, _test_dir) = make_test_dataset(LanceFileVersion::V2_0, true).await;
        let mut dataset = dataset.as_ref().clone();
        if opted_in {
            dataset
                .update_config([(SPILL_ROW_LINEAGE_CONFIG_KEY, "true")])
                .await
                .unwrap();
        }
        let update_data = UpdateBuilder::new(Arc::new(dataset))
            .update_where("id >= 15")
            .unwrap()
            .set("name", "'bar'")
            .unwrap()
            .build()
            .unwrap()
            .execute_impl()
            .await
            .unwrap()
            .uncommitted;

        assert!(!update_data.new_fragments.is_empty());
        for fragment in &update_data.new_fragments {
            assert!(
                matches!(fragment.row_id_meta, Some(RowIdMeta::Inline(_))),
                "{fragment:?}"
            );
            assert_eq!(fragment.created_at_version_meta, None);
            assert_eq!(fragment.last_updated_at_version_meta, None);
            assert_eq!(fragment.files.len(), 1, "no lineage file: {fragment:?}");
        }
    }

    /// A malformed inline budget fails the update before it writes anything.
    /// Every write to the data directory fails here, so an update that
    /// rewrote the rows first would report that failure instead.
    #[tokio::test]
    async fn update_rejects_malformed_inline_max_bytes_before_writing() {
        let test_dir = TempStrDir::default();
        let test_uri = test_dir.as_str();
        // Prefix `/` so Windows drive letters (e.g. `C:`) don't get parsed as
        // the URL authority.
        let path_prefix = if test_uri.starts_with('/') { "" } else { "/" };
        let routed_uri = format!("file-object-store://{path_prefix}{test_uri}");
        let batch = record_batch!(("id", Int64, [0, 1, 2, 3, 4, 5])).unwrap();
        let schema = batch.schema();
        let write_params = WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        };
        let batches = RecordBatchIterator::new([Ok(batch)], schema);
        let mut dataset = Dataset::write(batches, &routed_uri, Some(write_params))
            .await
            .unwrap();
        dataset
            .update_config([
                (SPILL_ROW_LINEAGE_CONFIG_KEY, "true"),
                (INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, "200KB"),
            ])
            .await
            .unwrap();

        let failing = Arc::new(FailingProxyStore::new());
        failing.fail_when("put", "/data/", "injected data write failure");
        failing.fail_when("put_multipart", "/data/", "injected data write failure");
        let dataset = DatasetBuilder::from_uri(&routed_uri)
            .with_read_params(ReadParams {
                store_params: Some(StorageParams {
                    backend_wrappers: vec![failing],
                    ..Default::default()
                }),
                ..Default::default()
            })
            .load()
            .await
            .unwrap();

        let error = UpdateBuilder::new(Arc::new(dataset))
            .update_where("id >= 3")
            .unwrap()
            .set("id", "id + 100")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error
                .to_string()
                .contains(INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY),
            "{error}"
        );
    }

    /// The captured lineage is split across the new fragments by their row
    /// counts, and a created-at capture that does not cover every written row
    /// is an error rather than a silent fallback to the commit.
    #[tokio::test]
    async fn place_rewritten_lineage_splits_lineage_by_output_fragment() {
        let (dataset, _test_dir) = make_test_dataset(LanceFileVersion::V2_0, true).await;
        let job = UpdateBuilder::new(dataset)
            .set("name", "'bar'")
            .unwrap()
            .build()
            .unwrap();
        let output_fragments = || {
            [(1, 3), (2, 2)].map(|(id, rows)| {
                let mut fragment = Fragment::new(id);
                fragment.physical_rows = Some(rows);
                fragment
            })
        };
        let row_ids = RowIdSequence::from([10u64, 11, 12, 20, 21].as_slice());

        // A zero budget spills everything, so each fragment's share is read
        // back from its own lineage file.
        let mut fragments = output_fragments();
        let created_at = RowDatasetVersionSequence::from_versions(&[1, 1, 2, 3, 3]);
        job.place_rewritten_lineage(&mut fragments, &row_ids, Some(&created_at), Some(0))
            .await
            .unwrap();
        let mut placed = Vec::new();
        for fragment in &fragments {
            let ids = read_spilled_row_ids(&job.dataset, fragment).await.unwrap();
            let versions =
                read_spilled_versions(&job.dataset, fragment, ROW_CREATED_AT_VERSION_FIELD_ID)
                    .await
                    .unwrap();
            placed.push((
                ids.iter().collect::<Vec<_>>(),
                versions.versions().collect::<Vec<_>>(),
            ));
        }
        assert_eq!(placed[0], (vec![10, 11, 12], vec![1, 1, 2]));
        assert_eq!(placed[1], (vec![20, 21], vec![3, 3]));

        let mut fragments = output_fragments();
        let too_few = RowDatasetVersionSequence::from_versions(&[1, 1, 2, 3]);
        let error = job
            .place_rewritten_lineage(&mut fragments, &row_ids, Some(&too_few), Some(0))
            .await
            .unwrap_err();
        assert!(matches!(error, Error::Internal { .. }), "{error:?}");
    }

    #[tokio::test]
    async fn test_update_with_blob() {
        use arrow_array::LargeBinaryArray;
        use arrow_schema::Field;
        use lance_arrow::BLOB_META_KEY;

        let test_dir = TempStrDir::default();
        let blob_meta = HashMap::from([(BLOB_META_KEY.to_string(), "true".to_string())]);
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("blobs", DataType::LargeBinary, true).with_metadata(blob_meta),
            Field::new("id", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(LargeBinaryArray::from(vec![
                    Some(b"foo".as_slice()),
                    Some(b"bar".as_slice()),
                    Some(b"baz".as_slice()),
                ])),
                Arc::new(Int64Array::from(vec![0, 1, 2])),
            ],
        )
        .unwrap();

        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let dataset = Dataset::write(
            reader,
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_1),
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        // Perform an update: update the "blobs" column where id = 1
        let dataset = Arc::new(dataset);
        let updated_dataset = UpdateBuilder::new(dataset)
            .update_where("id = 1")
            .unwrap()
            .set("blobs", "arrow_cast('updated_bar', 'LargeBinary')")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset;

        // Verify the updated value
        let mut scanner = updated_dataset.scan();
        // Read as binary to assert actual value
        scanner.blob_handling(BlobHandling::AllBinary);
        let batches = scanner.try_into_batch().await.unwrap();
        let blobs = batches.column_by_name("blobs").unwrap().as_binary::<i64>();
        let ids = batches
            .column_by_name("id")
            .unwrap()
            .as_primitive::<Int64Type>();

        // Find the index of id = 1
        let idx = ids.values().iter().position(|&x| x == 1).unwrap();
        assert_eq!(blobs.value(idx), b"updated_bar");

        let idx_foo = ids.values().iter().position(|&x| x == 0).unwrap();
        assert_eq!(blobs.value(idx_foo), b"foo");
    }

    #[rstest]
    #[case::inline("X'FF'", Some(vec![0xFF]))]
    #[case::packed("X'ABABABABABABABAB'", Some(vec![0xAB; 8]))]
    #[case::dedicated(
        "X'CDCDCDCDCDCDCDCDCDCDCDCDCDCDCDCDCDCDCDCDCDCDCDCDCDCDCDCDCDCDCDCD'",
        Some(vec![0xCD; 32])
    )]
    #[case::empty("X''", Some(vec![]))]
    #[case::null("NULL", None)]
    #[case::column("src", Some(b"src".to_vec()))]
    #[tokio::test]
    async fn test_update_assigns_blob_v2(
        #[case] value: &str,
        #[case] expected: Option<Vec<u8>>,
        #[values(false, true)] enable_stable_row_ids: bool,
    ) {
        use crate::{BlobArrayBuilder, BlobFieldOptions, blob_field_with_options};
        use arrow_array::LargeBinaryArray;
        use lance_core::datatypes::BlobKind;
        use std::num::NonZeroUsize;

        // Tiny thresholds so the cases cover inline, packed and dedicated storage.
        let options = BlobFieldOptions::default()
            .with_inline_size_threshold(4)
            .with_dedicated_size_threshold(NonZeroUsize::new(16).unwrap());
        let schema = Arc::new(ArrowSchema::new_with_metadata(
            vec![
                Field::new("id", DataType::Int64, false),
                Field::new("src", DataType::LargeBinary, true),
                blob_field_with_options("payload", true, options),
            ],
            std::collections::HashMap::from([(
                lance_table::feature_flags::MANAGED_BLOBS_META_KEY.to_string(),
                "false".to_string(),
            )]),
        ));
        let original = |id: i64| format!("orig-{id}").into_bytes();
        let mut blobs = BlobArrayBuilder::new(4);
        for id in 0..4 {
            blobs.push_bytes(original(id)).unwrap();
        }
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![0, 1, 2, 3])),
                Arc::new(LargeBinaryArray::from_iter_values([b"src"; 4])),
                blobs.finish().unwrap(),
            ],
        )
        .unwrap();
        let test_dir = TempStrDir::default();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                max_rows_per_file: 2,
                enable_stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let result = UpdateBuilder::new(Arc::new(dataset))
            .update_where("id IN (1, 2)")
            .unwrap()
            .set("payload", value)
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(result.rows_updated, 2);

        let dataset = result.new_dataset;
        let mut scanner = dataset.scan();
        scanner.project(&["id"]).unwrap().with_row_id();
        let batch = scanner.try_into_batch().await.unwrap();
        let ids = batch["id"].as_primitive::<Int64Type>();
        let row_ids = batch[ROW_ID].as_primitive::<arrow_array::types::UInt64Type>();
        assert_eq!(ids.len(), 4);
        for (&id, &row_id) in ids.values().iter().zip(row_ids.values()) {
            let want = if matches!(id, 1 | 2) {
                expected.clone()
            } else {
                Some(original(id))
            };
            let blob = dataset
                .take_blobs(&[row_id], "payload")
                .await
                .unwrap()
                .pop()
                .unwrap();
            let got = match blob {
                Some(blob) => {
                    let bytes = blob.read().await.unwrap().to_vec();
                    let kind = match bytes.len() {
                        0..=4 => BlobKind::Inline,
                        5..=16 => BlobKind::Packed,
                        _ => BlobKind::Dedicated,
                    };
                    assert_eq!(blob.kind(), kind, "id {id}");
                    Some(bytes)
                }
                None => None,
            };
            assert_eq!(got, want, "id {id}");
        }
    }

    /// A column of `rows` rows holding `per_row` blob v2 values from `blob`,
    /// nested as `shape` names: top level, struct, or a kind of list.
    fn nested_blob_column(
        shape: &str,
        rows: usize,
        per_row: usize,
        blob: &dyn Fn(usize) -> Vec<u8>,
    ) -> (Field, ArrayRef) {
        use crate::{BlobArrayBuilder, blob_field};
        use arrow_buffer::OffsetBuffer;

        let blobs = |count: usize| {
            let mut builder = BlobArrayBuilder::new(count);
            for index in 0..count {
                builder.push_bytes(blob(index)).unwrap();
            }
            builder.finish().unwrap()
        };
        let offsets = OffsetBuffer::from_lengths(vec![per_row; rows]);
        let in_struct = |count| {
            let fields = vec![blob_field("blob", true)];
            let values = StructArray::try_new(fields.clone().into(), vec![blobs(count)], None);
            (
                DataType::Struct(fields.into()),
                Arc::new(values.unwrap()) as ArrayRef,
            )
        };
        match shape {
            "blob" => (blob_field("col", true), blobs(rows)),
            "struct" => {
                let (data_type, values) = in_struct(rows);
                (Field::new("col", data_type, true), values)
            }
            "list" | "list_of_struct" => {
                let (item, values) = if shape == "list" {
                    (blob_field("item", true), blobs(rows * per_row))
                } else {
                    let (data_type, values) = in_struct(rows * per_row);
                    (Field::new("item", data_type, true), values)
                };
                let item = Arc::new(item);
                let list = ListArray::try_new(item.clone(), offsets, values, None).unwrap();
                (
                    Field::new("col", DataType::List(item), true),
                    Arc::new(list),
                )
            }
            "large_list" => {
                let item = Arc::new(blob_field("item", true));
                let offsets = arrow_buffer::OffsetBuffer::from_lengths(vec![per_row; rows]);
                let list =
                    LargeListArray::try_new(item.clone(), offsets, blobs(rows * per_row), None)
                        .unwrap();
                (
                    Field::new("col", DataType::LargeList(item), true),
                    Arc::new(list),
                )
            }
            _ => unreachable!("{shape}"),
        }
    }

    async fn write_blob_dataset(
        shape: &str,
        rows: usize,
        per_row: usize,
        blob: &dyn Fn(usize) -> Vec<u8>,
    ) -> (TempStrDir, Arc<Dataset>) {
        let (field, values) = nested_blob_column(shape, rows, per_row, blob);
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int64, false),
            field,
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from_iter_values(0..rows as i64)),
                values,
            ],
        )
        .unwrap();
        let test_dir = TempStrDir::default();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &test_dir,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        (test_dir, Arc::new(dataset))
    }

    /// Overwriting blobs, at any nesting, must not read the payloads it
    /// replaces: the update succeeds with those payloads gone.
    #[rstest]
    #[case::top_level("blob", "X'00'")]
    #[case::in_struct("struct", "named_struct('blob', X'00')")]
    #[case::in_list("list", "make_array(X'00')")]
    #[case::in_list_of_struct("list_of_struct", "make_array(named_struct('blob', X'00'))")]
    #[case::in_large_list(
        "large_list",
        "arrow_cast(make_array(X'00'), 'LargeList(LargeBinary)')"
    )]
    #[tokio::test]
    async fn test_update_does_not_read_assigned_blobs(#[case] shape: &str, #[case] value: &str) {
        const ROWS: usize = 4;
        let (test_dir, dataset) = write_blob_dataset(shape, ROWS, 1, &|_| vec![7u8; 1 << 20]).await;
        // Payloads larger than the inline threshold live in `.blob` files.
        let sidecars = walkdir(std::path::Path::new(test_dir.as_str()))
            .into_iter()
            .filter(|path| path.extension().is_some_and(|ext| ext == "blob"))
            .collect::<Vec<_>>();
        assert!(!sidecars.is_empty());
        for path in sidecars {
            std::fs::remove_file(path).unwrap();
        }
        let mut scanner = dataset.scan();
        scanner.blob_handling(BlobHandling::AllBinary);
        assert!(
            scanner.try_into_batch().await.is_err(),
            "payloads still readable"
        );

        let result = UpdateBuilder::new(dataset)
            .set("col", value)
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(result.rows_updated, ROWS as u64);
    }

    /// Assigning a list of blobs stores the new payloads and keeps the
    /// unmatched row's.
    #[rstest]
    #[case::list("list", "make_array(X'01', X'0203')")]
    #[case::large_list(
        "large_list",
        "arrow_cast(make_array(X'01', X'0203'), 'LargeList(LargeBinary)')"
    )]
    #[tokio::test]
    async fn test_update_assigns_blobs_in_lists(#[case] shape: &str, #[case] value: &str) {
        let (_dir, dataset) =
            write_blob_dataset(shape, 2, 2, &|index| format!("old{index}").into_bytes()).await;
        let result = UpdateBuilder::new(dataset)
            .update_where("id = 1")
            .unwrap()
            .set("col", value)
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(result.rows_updated, 1);

        let mut scanner = result.new_dataset.scan();
        scanner.blob_handling(BlobHandling::AllBinary);
        let batch = scanner.try_into_batch().await.unwrap();
        let ids = batch["id"].as_primitive::<Int64Type>();
        let column = &batch["col"];
        let payloads = |row: usize| -> Vec<Vec<u8>> {
            let values = match shape {
                "list" => column.as_list::<i32>().value(row),
                _ => column.as_list::<i64>().value(row),
            };
            let values = values.as_binary::<i64>();
            values.iter().map(|value| value.unwrap().to_vec()).collect()
        };
        for row in 0..batch.num_rows() {
            let want: Vec<Vec<u8>> = match ids.value(row) {
                0 => vec![b"old0".to_vec(), b"old1".to_vec()],
                _ => vec![vec![1], vec![2, 3]],
            };
            assert_eq!(payloads(row), want, "id {}", ids.value(row));
        }
    }

    fn walkdir(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
        std::fs::read_dir(dir)
            .unwrap()
            .flat_map(|entry| {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    walkdir(&path)
                } else {
                    vec![path]
                }
            })
            .collect()
    }

    #[tokio::test]
    async fn test_update_struct_null_in_non_nullable_child_errors() {
        let fields: arrow_schema::Fields = vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Utf8, true),
        ]
        .into();
        let info = StructArray::try_new(
            fields.clone(),
            vec![
                Arc::new(Int64Array::from(vec![0, 1])),
                Arc::new(arrow_array::StringArray::from(vec![Some("x"), Some("y")])),
            ],
            None,
        )
        .unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("info", DataType::Struct(fields), true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from(vec![0, 1])), Arc::new(info)],
        )
        .unwrap();
        let test_dir = TempStrDir::default();
        let dataset = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema),
                &test_dir,
                None,
            )
            .await
            .unwrap(),
        );

        let result = UpdateBuilder::new(dataset)
            .update_where("id = 1")
            .unwrap()
            .set("info", "named_struct('a', CAST(NULL AS BIGINT), 'b', 'z')")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await;
        assert!(
            result.is_err(),
            "null in non-nullable child must be rejected"
        );
    }

    #[rstest]
    #[case::struct_value("info", "named_struct('a', 7, 'b', 'z')")]
    #[case::struct_value_with_null("info", "named_struct('a', 7, 'b', NULL)")]
    #[tokio::test]
    async fn test_update_struct_with_non_nullable_child(#[case] column: &str, #[case] value: &str) {
        let fields: arrow_schema::Fields = vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Utf8, true),
        ]
        .into();
        let info = StructArray::try_new(
            fields.clone(),
            vec![
                Arc::new(Int64Array::from(vec![0, 1])),
                Arc::new(arrow_array::StringArray::from(vec![Some("x"), Some("y")])),
            ],
            None,
        )
        .unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("info", DataType::Struct(fields), true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from(vec![0, 1])), Arc::new(info)],
        )
        .unwrap();
        let test_dir = TempStrDir::default();
        let dataset = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema),
                &test_dir,
                None,
            )
            .await
            .unwrap(),
        );

        let result = UpdateBuilder::new(dataset)
            .update_where("id = 1")
            .unwrap()
            .set(column, value)
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();

        let batch = result.new_dataset.scan().try_into_batch().await.unwrap();
        let info = batch["info"].as_struct();
        let a = info
            .column_by_name("a")
            .unwrap()
            .as_primitive::<Int64Type>();
        assert_eq!(a.values(), &[0, 7]);
    }

    /// Four rows in two fragments of a struct column `s`. Row 2 has a null
    /// `s` and row 3 a null `s.inner`, both over non-null child values, which
    /// needs file version 2.1 or later to keep struct validity.
    async fn write_nested_struct_dataset(version: LanceFileVersion) -> Arc<Dataset> {
        let inner_fields: arrow_schema::Fields = vec![
            Field::new("z", DataType::Int32, true),
            Field::new("w", DataType::Int32, false),
        ]
        .into();
        let inner = StructArray::try_new(
            inner_fields.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2, 3])),
                Arc::new(Int32Array::from(vec![0, 1, 2, 3])),
            ],
            Some(vec![true, true, true, false].into()),
        )
        .unwrap();
        let fields: arrow_schema::Fields = vec![
            Field::new("x", DataType::Int32, true),
            Field::new("y", DataType::Utf8, true),
            Field::new("c.d", DataType::Int32, true),
            Field::new("inner", DataType::Struct(inner_fields), true),
        ]
        .into();
        let s = StructArray::try_new(
            fields.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2, 3])),
                Arc::new(StringArray::from(vec![
                    Some("a"),
                    Some("b"),
                    Some("c"),
                    None,
                ])),
                Arc::new(Int32Array::from(vec![0, 1, 2, 3])),
                Arc::new(inner),
            ],
            Some(vec![true, true, false, true].into()),
        )
        .unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("s", DataType::Struct(fields), true),
            Field::new("other", DataType::Int32, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1, 2, 3])),
                Arc::new(s),
                Arc::new(Int32Array::from(vec![0, 1, 2, 3])),
            ],
        )
        .unwrap();
        Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema),
                "memory://",
                Some(WriteParams {
                    max_rows_per_file: 2,
                    data_storage_version: Some(version),
                    ..Default::default()
                }),
            )
            .await
            .unwrap(),
        )
    }

    /// `column` of every row, in `id` order, as Arrow displays it. An update
    /// moves the rows it rewrites to the end of the table.
    async fn display_rows(dataset: &Dataset, column: &str) -> Vec<String> {
        let batch = dataset.scan().try_into_batch().await.unwrap();
        let ids = batch["id"].as_primitive::<Int32Type>();
        let options = arrow_cast::display::FormatOptions::default().with_null("null");
        let formatter =
            arrow_cast::display::ArrayFormatter::try_new(batch[column].as_ref(), &options).unwrap();
        let mut rows = (0..batch.num_rows())
            .map(|row| (ids.value(row), formatter.value(row).to_string()))
            .collect::<Vec<_>>();
        rows.sort_unstable();
        rows.into_iter().map(|(_, value)| value).collect()
    }

    const NESTED_ROWS: [&str; 4] = [
        "{x: 0, y: a, c.d: 0, inner: {z: 0, w: 0}}",
        "{x: 1, y: b, c.d: 1, inner: {z: 1, w: 1}}",
        "null",
        "{x: 3, y: null, c.d: 3, inner: null}",
    ];

    #[rstest]
    #[case::leaf(Some("id = 1"), &[("s.x", "42")], &[(1, "{x: 42, y: b, c.d: 1, inner: {z: 1, w: 1}}")])]
    #[case::reads_columns(
        Some("id = 1"),
        &[("s.y", "concat(s.y, '-', CAST(id AS STRING))")],
        &[(1, "{x: 1, y: b-1, c.d: 1, inner: {z: 1, w: 1}}")]
    )]
    #[case::two_fields(
        Some("id = 0"),
        &[("s.x", "7"), ("s.y", "'q'")],
        &[(0, "{x: 7, y: q, c.d: 0, inner: {z: 0, w: 0}}")]
    )]
    #[case::quoted_name(Some("id = 0"), &[("s.`c.d`", "5")], &[(0, "{x: 0, y: a, c.d: 5, inner: {z: 0, w: 0}}")])]
    #[case::deep_leaf(
        Some("id = 1"),
        &[("s.inner.z", "s.inner.z + 10")],
        &[(1, "{x: 1, y: b, c.d: 1, inner: {z: 11, w: 1}}")]
    )]
    #[case::nested_struct(
        Some("id = 0"),
        &[("s.inner", "named_struct('z', 5, 'w', 6)")],
        &[(0, "{x: 0, y: a, c.d: 0, inner: {z: 5, w: 6}}")]
    )]
    #[case::null_struct(Some("id = 2"), &[("s.y", "'new'")], &[(2, "{x: null, y: new, c.d: null, inner: null}")])]
    #[case::null_nested_struct(
        Some("id = 3"),
        &[("s.inner.w", "9")],
        &[(3, "{x: 3, y: null, c.d: 3, inner: {z: null, w: 9}}")]
    )]
    #[case::every_row(
        None,
        &[("s.x", "id * 10")],
        &[
            (1, "{x: 10, y: b, c.d: 1, inner: {z: 1, w: 1}}"),
            (2, "{x: 20, y: null, c.d: null, inner: null}"),
            (3, "{x: 30, y: null, c.d: 3, inner: null}"),
        ]
    )]
    #[case::same_field_twice(Some("id = 1"), &[("s.x", "5"), ("s.x", "6")], &[(1, "{x: 6, y: b, c.d: 1, inner: {z: 1, w: 1}}")])]
    #[tokio::test]
    async fn test_update_nested_field(
        #[values(LanceFileVersion::V2_1, LanceFileVersion::V2_2)] version: LanceFileVersion,
        #[case] filter: Option<&str>,
        #[case] assignments: &[(&str, &str)],
        #[case] changed: &[(usize, &str)],
    ) {
        let dataset = write_nested_struct_dataset(version).await;
        let mut builder = UpdateBuilder::new(dataset.clone());
        if let Some(filter) = filter {
            builder = builder.update_where(filter).unwrap();
        }
        for (column, value) in assignments {
            builder = builder.set(column, value).unwrap();
        }
        let result = builder.build().unwrap().execute().await.unwrap();

        let mut expected = NESTED_ROWS.map(String::from).to_vec();
        for (row, value) in changed {
            expected[*row] = value.to_string();
        }
        assert_eq!(display_rows(&result.new_dataset, "s").await, expected);
        assert_eq!(result.rows_updated, filter.map_or(4, |_| 1));
        assert_eq!(
            display_rows(&result.new_dataset, "other").await,
            ["0", "1", "2", "3"]
        );
    }

    #[rstest]
    #[case::null_nested_struct(
        "id = 3",
        "s.inner.z",
        "1",
        "Cannot assign fields of 's.inner' in a row where it is null, because its field 's.inner.w' is not nullable"
    )]
    #[case::null_struct(
        "id = 2",
        "s.inner.z",
        "1",
        "Cannot assign fields of 's.inner' in a row where it is null, because its field 's.inner.w' is not nullable"
    )]
    #[case::null_value(
        "id = 0",
        "s.inner.w",
        "NULL",
        "Cannot assign null to non-nullable field 's.inner.w'"
    )]
    #[tokio::test]
    async fn test_update_nested_field_non_nullable(
        #[case] filter: &str,
        #[case] column: &str,
        #[case] value: &str,
        #[case] message: &str,
    ) {
        let dataset = write_nested_struct_dataset(LanceFileVersion::V2_2).await;
        let err = UpdateBuilder::new(dataset.clone())
            .update_where(filter)
            .unwrap()
            .set(column, value)
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap_err();
        assert!(err.to_string().contains(message), "{err}");
        assert_eq!(display_rows(&dataset, "s").await, NESTED_ROWS);
    }

    #[tokio::test]
    async fn test_update_nested_field_validation() {
        let dataset = write_nested_struct_dataset(LanceFileVersion::V2_2).await;
        let builder = UpdateBuilder::new(dataset.clone());

        let err = builder.clone().set("s.missing", "1").unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }) && err.to_string().contains("'s.missing'"),
            "{err}"
        );
        for (first, second) in [
            ("s", "s.x"),
            ("s.x", "s"),
            ("s.inner.z", "s.inner"),
            ("s.inner", "s.inner.z"),
        ] {
            let value = |column: &str| match column {
                "s" => {
                    "named_struct('x', 1, 'y', 'v', 'c.d', 1, 'inner', named_struct('z', 1, 'w', 1))"
                }
                "s.inner" => "named_struct('z', 1, 'w', 1)",
                _ => "1",
            };
            let err = builder
                .clone()
                .set(first, value(first))
                .unwrap()
                .set(second, value(second))
                .unwrap_err();
            assert!(
                matches!(err, Error::InvalidInput { .. })
                    && err
                        .to_string()
                        .contains(&format!("Cannot assign both '{first}' and '{second}'")),
                "{err}"
            );
        }

        let list_item = Arc::new(Field::new(
            "item",
            DataType::Struct(vec![Field::new("a", DataType::Int32, true)].into()),
            true,
        ));
        let json_fields: arrow_schema::Fields = vec![
            Field::new("j", DataType::LargeBinary, true).with_metadata(HashMap::from([(
                ARROW_EXT_NAME_KEY.to_string(),
                lance_arrow::json::JSON_EXT_NAME.to_string(),
            )])),
            Field::new("k", DataType::Int32, true),
        ]
        .into();
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("l", DataType::List(list_item), true),
            Field::new("u", DataType::Struct(json_fields), true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            schema
                .fields()
                .iter()
                .map(|field| new_null_array(field.data_type(), 1))
                .collect(),
        )
        .unwrap();
        let dataset = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema),
                "memory://",
                None,
            )
            .await
            .unwrap(),
        );
        let err = UpdateBuilder::new(dataset.clone())
            .set("l.item.a", "1")
            .unwrap_err();
        assert!(
            matches!(err, Error::NotSupported { .. })
                && err.to_string().contains("'l' has type List"),
            "{err}"
        );
        let err = UpdateBuilder::new(dataset.clone())
            .set("u.j", "'{}'")
            .unwrap_err();
        assert!(
            matches!(err, Error::NotSupported { .. }) && err.to_string().contains("JSON field"),
            "{err}"
        );
        // A JSON field the update keeps is copied as stored.
        let result = UpdateBuilder::new(dataset)
            .set("u.k", "7")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        let batch = result.new_dataset.scan().try_into_batch().await.unwrap();
        let u = batch["u"].as_struct();
        assert_eq!(
            u.column_by_name("k")
                .unwrap()
                .as_primitive::<Int32Type>()
                .value(0),
            7
        );
        assert!(u.column_by_name("j").unwrap().is_null(0));

        let (_test_dir, dataset) = write_blob_dataset("struct", 2, 1, &|_| vec![1u8]).await;
        let err = UpdateBuilder::new(dataset)
            .set("col.blob", "X'00'")
            .unwrap_err();
        assert!(
            matches!(err, Error::NotSupported { .. })
                && err.to_string().contains("holds a blob field"),
            "{err}"
        );
    }

    #[rstest]
    #[case::bytes("named_struct('label', 7, 'blob', X'0102')", Some((7, Some(&[1u8, 2][..]))))]
    #[case::empty("named_struct('label', 8, 'blob', X'')", Some((8, Some(&[][..]))))]
    #[case::null_blob("named_struct('label', 9, 'blob', NULL)", Some((9, None)))]
    #[case::null_struct("NULL", None)]
    #[tokio::test]
    async fn test_update_assigns_struct_with_blob_v2(
        #[case] value: &str,
        #[case] expected: Option<(i32, Option<&[u8]>)>,
    ) {
        use crate::{BlobArrayBuilder, blob_field};

        let mut blobs = BlobArrayBuilder::new(2);
        blobs.push_bytes(b"zero").unwrap();
        blobs.push_bytes(b"one").unwrap();
        let fields = vec![
            Field::new("label", DataType::Int32, true),
            blob_field("blob", true),
        ];
        let info = StructArray::try_new(
            fields.clone().into(),
            vec![
                Arc::new(Int32Array::from(vec![0, 1])),
                blobs.finish().unwrap(),
            ],
            None,
        )
        .unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("info", DataType::Struct(fields.into()), true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from(vec![0, 1])), Arc::new(info)],
        )
        .unwrap();
        let test_dir = TempStrDir::default();
        let dataset = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema),
                &test_dir,
                Some(WriteParams {
                    data_storage_version: Some(LanceFileVersion::V2_2),
                    ..Default::default()
                }),
            )
            .await
            .unwrap(),
        );

        let result = UpdateBuilder::new(dataset)
            .update_where("id = 1")
            .unwrap()
            .set("info", value)
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(result.rows_updated, 1);

        let mut scanner = result.new_dataset.scan();
        scanner.blob_handling(BlobHandling::AllBinary);
        let batch = scanner.try_into_batch().await.unwrap();
        let ids = batch["id"].as_primitive::<Int64Type>();
        let info = batch["info"].as_struct();
        let labels = info
            .column_by_name("label")
            .unwrap()
            .as_primitive::<Int32Type>();
        let blobs = info.column_by_name("blob").unwrap().as_binary::<i64>();
        let read = |row| {
            info.is_valid(row).then(|| {
                (
                    labels.value(row),
                    blobs.is_valid(row).then(|| blobs.value(row)),
                )
            })
        };
        for row in 0..batch.num_rows() {
            let want = match ids.value(row) {
                0 => Some((0, Some(b"zero".as_slice()))),
                _ => expected,
            };
            assert_eq!(read(row), want, "id {}", ids.value(row));
        }
    }

    #[rstest]
    #[case::non_empty(0)]
    #[case::empty(1)]
    #[case::null(2)]
    #[tokio::test]
    async fn test_update_preserves_blob_v2(#[case] selected_id: i64) {
        use crate::{BlobArrayBuilder, blob_field};

        let make_blobs = || {
            let mut builder = BlobArrayBuilder::new(3);
            builder.push_bytes(b"one").unwrap();
            builder.push_bytes(b"").unwrap();
            builder.push_null().unwrap();
            builder.finish().unwrap()
        };
        let nested_fields = vec![blob_field("blob", true)];
        let nested: Arc<StructArray> = Arc::new(
            StructArray::try_new(nested_fields.clone().into(), vec![make_blobs()], None).unwrap(),
        );
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("body", DataType::Utf8, false),
            blob_field("payload", true),
            Field::new("info", DataType::Struct(nested_fields.into()), true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![0, 1, 2])),
                Arc::new(StringArray::from(vec!["body-0", "body-1", "body-2"])),
                make_blobs(),
                nested,
            ],
        )
        .unwrap();
        let test_dir = TempStrDir::default();
        let dataset = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema),
                &test_dir,
                Some(WriteParams {
                    data_storage_version: Some(LanceFileVersion::V2_2),
                    ..Default::default()
                }),
            )
            .await
            .unwrap(),
        );

        let error = UpdateBuilder::new(dataset.clone())
            .set(
                "info",
                "named_struct('blob', named_struct('uri', arrow_typeof(info)))",
            )
            .unwrap()
            .build()
            .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(
            error.to_string().contains(
                "The update to column 'info' reads blob v2 column 'info', which this update also assigns"
            ),
            "unexpected error: {error}"
        );

        // The rewrite skips reading old values of an assigned blob column.
        let error = UpdateBuilder::new(dataset.clone())
            .set("payload", "X'00'")
            .unwrap()
            .set("body", "arrow_typeof(payload)")
            .unwrap()
            .build()
            .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(
            error.to_string().contains(
                "The update to column 'body' reads blob v2 column 'payload', which this update also assigns"
            ),
            "unexpected error: {error}"
        );

        let result = UpdateBuilder::new(dataset)
            .update_where(&format!("id = {selected_id}"))
            .unwrap()
            .set("body", "'updated'")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(result.rows_updated, 1);

        let mut scanner = result.new_dataset.scan();
        scanner.blob_handling(BlobHandling::AllBinary);
        let batch = scanner.try_into_batch().await.unwrap();
        let ids = batch["id"].as_primitive::<Int64Type>();
        let bodies = batch["body"].as_string::<i32>();
        let payloads = batch["payload"].as_binary::<i64>();
        let nested = batch["info"]
            .as_struct()
            .column_by_name("blob")
            .unwrap()
            .as_binary::<i64>();
        let expected = [Some(b"one".as_slice()), Some(b"".as_slice()), None];

        for row_idx in 0..batch.num_rows() {
            let id = ids.value(row_idx) as usize;
            let expected_body = if id as i64 == selected_id {
                "updated"
            } else {
                ["body-0", "body-1", "body-2"][id]
            };
            assert_eq!(bodies.value(row_idx), expected_body);
            assert_eq!(payloads.iter().nth(row_idx).unwrap(), expected[id]);
            assert_eq!(nested.iter().nth(row_idx).unwrap(), expected[id]);
        }
    }

    /// Writes `id` and `col` (three rows `old{id}` nested as `shape`, see
    /// `nested_blob_column`) in two fragments under `{dir}/dataset`, with
    /// `{dir}/external` registered as external base 1.
    async fn write_external_base_dataset(shape: &str) -> (TempStrDir, String, Arc<Dataset>) {
        let (field, values) =
            nested_blob_column(shape, 3, 1, &|index| format!("old{index}").into_bytes());
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int64, false),
            field,
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from(vec![0, 1, 2])), values],
        )
        .unwrap();
        let dir = TempStrDir::default();
        std::fs::create_dir_all(format!("{}/external/objects", dir.as_str())).unwrap();
        let dataset_uri = format!("{}/dataset", dir.as_str());
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &dataset_uri,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                max_rows_per_file: 2,
                initial_bases: Some(vec![BasePath::new(
                    1,
                    format!("file://{}/external", dir.as_str()),
                    Some("external".to_string()),
                    false,
                )]),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        (dir, dataset_uri, Arc::new(dataset))
    }

    /// Writes `bytes` to `{dir}/{relative}` and returns its file URI.
    fn write_external_object(dir: &TempStrDir, relative: &str, bytes: &[u8]) -> String {
        let path = format!("{}/{relative}", dir.as_str());
        std::fs::write(&path, bytes).unwrap();
        format!("file://{path}")
    }

    /// A struct of `uri`, or of `uri`, `position` and `size`, assigned to a
    /// blob v2 column is stored as an external reference to a registered base.
    #[rstest]
    #[case::uri("named_struct('uri', '{uri}')", Some(&b"external payload"[..]))]
    #[case::uri_view(
        "named_struct('uri', arrow_cast('{uri}', 'Utf8View'))",
        Some(&b"external payload"[..])
    )]
    #[case::range(
        "named_struct('uri', '{uri}', 'position', 1, 'size', 4)",
        Some(&b"xter"[..])
    )]
    #[case::range_reordered(
        "named_struct('size', 4, 'position', 1, 'uri', '{uri}')",
        Some(&b"xter"[..])
    )]
    #[case::null_struct("CASE WHEN id < 0 THEN named_struct('uri', '{uri}') END", None)]
    #[tokio::test]
    async fn test_update_assigns_external_blob_v2(
        #[case] value: &str,
        #[case] expected: Option<&[u8]>,
    ) {
        use arrow_array::types::UInt8Type;
        use lance_core::datatypes::BlobKind;

        let (dir, _, dataset) = write_external_base_dataset("blob").await;
        let uri = write_external_object(&dir, "external/objects/new.bin", b"external payload");
        let result = UpdateBuilder::new(dataset)
            .update_where("id = 1")
            .unwrap()
            .set("col", &value.replace("{uri}", &uri))
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(result.rows_updated, 1);

        let dataset = result.new_dataset;
        let batch = dataset
            .scan()
            .project(&["id", "col"])
            .unwrap()
            .scan_in_order(true)
            .try_into_batch()
            .await
            .unwrap();
        let ids = batch["id"].as_primitive::<Int64Type>();
        let descriptors = batch["col"].as_struct();
        let kinds = descriptors
            .column_by_name("kind")
            .unwrap()
            .as_primitive::<UInt8Type>();
        let base_ids = descriptors
            .column_by_name("blob_id")
            .unwrap()
            .as_primitive::<UInt32Type>();
        let paths = descriptors
            .column_by_name("blob_uri")
            .unwrap()
            .as_string::<i32>();
        assert_eq!(batch.num_rows(), 3);
        for row in 0..batch.num_rows() {
            let id = ids.value(row);
            let blob = dataset
                .take_blobs_by_indices(&[row as u64], "col")
                .await
                .unwrap()
                .pop()
                .unwrap();
            let bytes = match blob {
                Some(blob) => Some(blob.read().await.unwrap().to_vec()),
                None => None,
            };
            if id != 1 {
                assert_eq!(bytes, Some(format!("old{id}").into_bytes()), "id {id}");
                continue;
            }
            assert_eq!(bytes.as_deref(), expected);
            if expected.is_some() {
                assert_eq!(kinds.value(row), BlobKind::External as u8);
                assert_eq!(base_ids.value(row), 1);
                assert_eq!(paths.value(row), "objects/new.bin");
            }
        }
    }

    /// External references are assignable to blob v2 fields nested in
    /// structs and lists.
    #[rstest]
    #[case::in_struct(
        "struct",
        "named_struct('blob', named_struct('uri', '{uri}'))",
        &b"external payload"[..]
    )]
    #[case::in_list(
        "list",
        "make_array(named_struct('uri', '{uri}', 'position', 1, 'size', 4))",
        &b"xter"[..]
    )]
    #[case::in_list_of_struct(
        "list_of_struct",
        "make_array(named_struct('blob', named_struct('uri', '{uri}')))",
        &b"external payload"[..]
    )]
    #[case::in_large_list(
        "large_list",
        "make_array(named_struct('uri', '{uri}'))",
        &b"external payload"[..]
    )]
    #[tokio::test]
    async fn test_update_assigns_nested_external_blob_v2(
        #[case] shape: &str,
        #[case] value: &str,
        #[case] expected: &[u8],
    ) {
        let (dir, _, dataset) = write_external_base_dataset(shape).await;
        let uri = write_external_object(&dir, "external/objects/new.bin", b"external payload");
        let result = UpdateBuilder::new(dataset)
            .update_where("id = 1")
            .unwrap()
            .set("col", &value.replace("{uri}", &uri))
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(result.rows_updated, 1);

        let mut scanner = result.new_dataset.scan();
        scanner.blob_handling(BlobHandling::AllBinary);
        let batch = scanner.try_into_batch().await.unwrap();
        let ids = batch["id"].as_primitive::<Int64Type>();
        let column = &batch["col"];
        let read = |row: usize| -> Vec<u8> {
            let blobs = match shape {
                "struct" => column
                    .as_struct()
                    .column_by_name("blob")
                    .unwrap()
                    .slice(row, 1),
                "list" => column.as_list::<i32>().value(row),
                "large_list" => column.as_list::<i64>().value(row),
                _ => column
                    .as_list::<i32>()
                    .value(row)
                    .as_struct()
                    .column_by_name("blob")
                    .unwrap()
                    .clone(),
            };
            blobs.as_binary::<i64>().value(0).to_vec()
        };
        assert_eq!(batch.num_rows(), 3);
        for row in 0..batch.num_rows() {
            let id = ids.value(row);
            let want = if id == 1 {
                expected.to_vec()
            } else {
                format!("old{id}").into_bytes()
            };
            assert_eq!(read(row), want, "id {id}");
        }
    }

    /// A struct assigned to a blob v2 field, at any nesting, is refused unless
    /// it is an external reference.
    #[rstest]
    #[case::data("blob", "named_struct('data', X'00', 'uri', '{uri}')")]
    #[case::null_data("blob", "named_struct('data', NULL, 'uri', '{uri}')")]
    #[case::kind("blob", "named_struct('kind', 3, 'uri', '{uri}')")]
    #[case::position_without_size("blob", "named_struct('uri', '{uri}', 'position', 1)")]
    #[case::integer_uri("blob", "named_struct('uri', 5)")]
    #[case::float_bound("blob", "named_struct('uri', '{uri}', 'position', 1.5, 'size', 4)")]
    #[case::string_bound("blob", "named_struct('uri', '{uri}', 'position', '1', 'size', '4')")]
    #[case::in_struct(
        "struct",
        "named_struct('blob', named_struct('data', X'00', 'uri', '{uri}'))"
    )]
    #[case::in_list("list", "make_array(named_struct('kind', 3, 'uri', '{uri}'))")]
    #[tokio::test]
    async fn test_update_rejects_non_reference_blob_v2_struct(
        #[case] shape: &str,
        #[case] value: &str,
    ) {
        let (dir, _, dataset) = write_external_base_dataset(shape).await;
        let uri = format!("file://{}/external/objects/new.bin", dir.as_str());
        let error = UpdateBuilder::new(dataset)
            .set("col", &value.replace("{uri}", &uri))
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        let message = error.to_string();
        assert!(message.contains("column 'col'"), "{message}");
        assert!(
            message.contains("{uri} or {uri, position, size}"),
            "{message}"
        );
    }

    /// A reference refused by the row checks or the base check fails the
    /// update, naming the cause, without committing a version.
    #[rstest]
    #[case::outside_bases("named_struct('uri', '{outside}')", "'{outside}'")]
    #[case::later_row_outside_bases(
        "named_struct('uri', CASE WHEN id = 2 THEN '{outside}' ELSE '{inside}' END)",
        "'{outside}'"
    )]
    #[case::unknown_scheme(
        "named_struct('uri', 'unknownscheme://bucket/new.bin')",
        "'unknownscheme://bucket/new.bin'"
    )]
    #[case::null_uri(
        "named_struct('uri', NULL)",
        "must set exactly one of `data` and `uri`"
    )]
    #[case::size_without_position(
        "named_struct('uri', '{inside}', 'position', NULL, 'size', 4)",
        "must set both `position` and `size`"
    )]
    #[case::zero_size(
        "named_struct('uri', '{inside}', 'position', 0, 'size', 0)",
        "`size` must be greater than zero"
    )]
    #[case::negative_position(
        "named_struct('uri', '{inside}', 'position', -1, 'size', 4)",
        "`position` must be a non-negative integer"
    )]
    #[tokio::test]
    async fn test_update_refuses_invalid_external_blob_v2(
        #[case] value: &str,
        #[case] expected: &str,
    ) {
        let (dir, dataset_uri, dataset) = write_external_base_dataset("blob").await;
        let inside = write_external_object(&dir, "external/objects/new.bin", b"external payload");
        let outside = write_external_object(&dir, "outside.bin", b"outside payload");
        let fill = |text: &str| {
            text.replace("{inside}", &inside)
                .replace("{outside}", &outside)
        };
        let version = dataset.version().version;

        let Err(error) = UpdateBuilder::new(dataset)
            .set("col", &fill(value))
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
        else {
            panic!("the update is refused")
        };
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains(&fill(expected)), "{error}");
        let reopened = Dataset::open(&dataset_uri).await.unwrap();
        assert_eq!(reopened.version().version, version);
    }

    /// A value whose evaluated type or content is not a valid external
    /// reference fails the update, whether `set` or the evaluation refuses it,
    /// without committing a version.
    #[rstest]
    #[case::coerced_float_bound(
        "blob",
        "named_struct('uri', '{inside}', 'position', CASE WHEN id = 0 THEN 0 ELSE 1.5 END, 'size', 4)",
        Some("{uri} or {uri, position, size}")
    )]
    #[case::mixed_struct_branches(
        "blob",
        "CASE WHEN id = 0 THEN named_struct('uri', '{inside}', 'x', 1, 'y', 4) \
         ELSE named_struct('uri', '{inside}', 'position', 1, 'size', 4) END",
        None
    )]
    #[case::nested_outside_bases(
        "struct",
        "named_struct('blob', named_struct('uri', '{outside}'))",
        Some("'{outside}'")
    )]
    #[tokio::test]
    async fn test_update_refuses_evaluated_external_blob_v2(
        #[case] shape: &str,
        #[case] value: &str,
        #[case] expected: Option<&str>,
    ) {
        let (dir, dataset_uri, dataset) = write_external_base_dataset(shape).await;
        let inside = write_external_object(&dir, "external/objects/new.bin", b"external payload");
        let outside = write_external_object(&dir, "outside.bin", b"outside payload");
        let fill = |text: &str| {
            text.replace("{inside}", &inside)
                .replace("{outside}", &outside)
        };
        let version = dataset.version().version;

        let error = match UpdateBuilder::new(dataset).set("col", &fill(value)) {
            Ok(builder) => match builder.build().unwrap().execute().await {
                Ok(_) => panic!("the update is refused"),
                Err(error) => error,
            },
            Err(error) => error,
        };
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        if let Some(expected) = expected {
            assert!(error.to_string().contains(&fill(expected)), "{error}");
        }
        let reopened = Dataset::open(&dataset_uri).await.unwrap();
        assert_eq!(reopened.version().version, version);
    }

    /// An external reference struct of `uri`, `position` and `size`, with
    /// `valid` as its validity.
    fn external_reference(positions: Vec<i64>, valid: Option<Vec<bool>>) -> ArrayRef {
        let rows = positions.len();
        let fields = Fields::from(vec![
            Field::new("uri", DataType::Utf8, true),
            Field::new("position", DataType::Int64, true),
            Field::new("size", DataType::Int64, true),
        ]);
        let columns: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from(vec!["file:///objects/new.bin"; rows])),
            Arc::new(Int64Array::from(positions)),
            Arc::new(Int64Array::from(vec![4; rows])),
        ];
        Arc::new(StructArray::try_new(fields, columns, valid.map(NullBuffer::from)).unwrap())
    }

    /// A negative bound is refused only in a live reference: a null
    /// reference, a null parent struct, or list items outside the live
    /// offsets never fail the conversion.
    #[test]
    fn test_map_blob_values_checks_only_live_bounds() {
        use crate::blob_field;

        let blob = blob_field("col", true);
        let converted = map_blob_values(
            &external_reference(vec![-1, 1], Some(vec![false, true])),
            &blob,
            None,
            "col",
        )
        .unwrap();
        assert!(converted.is_null(0));
        assert!(converted.is_valid(1));

        let Err(error) =
            map_blob_values(&external_reference(vec![1, -1], None), &blob, None, "col")
        else {
            panic!("a live negative position is refused")
        };
        let message = error.to_string();
        assert!(message.contains("column 'col'"), "{message}");
        assert!(message.contains("`position`"), "{message}");
        assert!(
            matches!(
                &error,
                DataFusionError::External(source)
                    if matches!(source.downcast_ref::<Error>(), Some(Error::InvalidInput { .. }))
            ),
            "{error:?}"
        );

        let item = Arc::new(Field::new(
            "item",
            external_reference(vec![], None).data_type().clone(),
            true,
        ));
        let list_field = Field::new(
            "col",
            DataType::List(Arc::new(blob_field("item", true))),
            true,
        );
        // The item at index 1 lies only under a null list row.
        let under_null_row = ListArray::try_new(
            item.clone(),
            arrow_buffer::OffsetBuffer::new(vec![0, 1, 2, 3].into()),
            external_reference(vec![1, -1, 1], None),
            Some(NullBuffer::from(vec![true, false, true])),
        )
        .unwrap();
        let converted = map_blob_values(
            &(Arc::new(under_null_row) as ArrayRef),
            &list_field,
            None,
            "col",
        )
        .unwrap();
        assert!(converted.is_null(1));
        // The item at index 1 lies outside the live offsets.
        let outside_offsets = ListArray::try_new(
            item,
            arrow_buffer::OffsetBuffer::new(vec![0, 1].into()),
            external_reference(vec![1, -1], None),
            None,
        )
        .unwrap();
        map_blob_values(
            &(Arc::new(outside_offsets) as ArrayRef),
            &list_field,
            None,
            "col",
        )
        .unwrap();
        let sliced = ListArray::try_new(
            Arc::new(Field::new(
                "item",
                external_reference(vec![], None).data_type().clone(),
                true,
            )),
            arrow_buffer::OffsetBuffer::new(vec![0, 1, 2].into()),
            external_reference(vec![-1, 1], None),
            None,
        )
        .unwrap()
        .slice(1, 1);
        map_blob_values(&(Arc::new(sliced) as ArrayRef), &list_field, None, "col").unwrap();

        let parent_field = Field::new(
            "col",
            DataType::Struct(vec![Arc::new(blob_field("blob", true))].into()),
            true,
        );
        let reference = external_reference(vec![-1], None);
        let parent = StructArray::try_new(
            vec![Arc::new(Field::new(
                "blob",
                reference.data_type().clone(),
                true,
            ))]
            .into(),
            vec![reference],
            Some(NullBuffer::from(vec![false])),
        )
        .unwrap();
        let converted =
            map_blob_values(&(Arc::new(parent) as ArrayRef), &parent_field, None, "col").unwrap();
        assert!(converted.is_null(0));
    }

    /// Only assigned columns are checked against the registered bases: an
    /// unassigned reference outside them is kept as it was.
    #[tokio::test]
    async fn test_update_preserves_unassigned_external_blob_outside_bases() {
        use crate::{BlobArrayBuilder, blob_field};
        use lance_core::datatypes::BlobKind;

        let dir = TempStrDir::default();
        std::fs::create_dir_all(format!("{}/external", dir.as_str())).unwrap();
        let inside = write_external_object(&dir, "external/inside.bin", b"inside payload");
        let outside = write_external_object(&dir, "outside.bin", b"outside payload");
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int64, false),
            blob_field("col", true),
            blob_field("other", true),
        ]));
        let mut col = BlobArrayBuilder::new(2);
        col.push_bytes(b"old0").unwrap();
        col.push_bytes(b"old1").unwrap();
        let mut other = BlobArrayBuilder::new(2);
        other.push_uri(outside.clone()).unwrap();
        other.push_uri(outside.clone()).unwrap();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![0, 1])),
                col.finish().unwrap(),
                other.finish().unwrap(),
            ],
        )
        .unwrap();
        let dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &format!("{}/dataset", dir.as_str()),
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                initial_bases: Some(vec![BasePath::new(
                    1,
                    format!("file://{}/external", dir.as_str()),
                    None,
                    false,
                )]),
                allow_external_blob_outside_bases: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let result = UpdateBuilder::new(Arc::new(dataset))
            .update_where("id = 1")
            .unwrap()
            .set("col", &format!("named_struct('uri', '{inside}')"))
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(result.rows_updated, 1);

        let dataset = result.new_dataset;
        let batch = dataset
            .scan()
            .project(&["id"])
            .unwrap()
            .scan_in_order(true)
            .try_into_batch()
            .await
            .unwrap();
        let dataset =
            Arc::new(crate::dataset::blob::test_util::with_legacy_blob_reads(&dataset).await);
        let ids = batch["id"].as_primitive::<Int64Type>();
        assert_eq!(batch.num_rows(), 2);
        for row in 0..batch.num_rows() {
            let id = ids.value(row);
            let col = dataset
                .take_blobs_by_indices(&[row as u64], "col")
                .await
                .unwrap()
                .pop()
                .unwrap()
                .unwrap();
            let want = if id == 1 {
                b"inside payload".to_vec()
            } else {
                format!("old{id}").into_bytes()
            };
            assert_eq!(col.read().await.unwrap().to_vec(), want, "id {id}");
            let other = dataset
                .take_blobs_by_indices(&[row as u64], "other")
                .await
                .unwrap()
                .pop()
                .unwrap()
                .unwrap();
            assert_eq!(other.kind(), BlobKind::External, "id {id}");
            assert_eq!(
                other.read().await.unwrap().as_ref(),
                b"outside payload",
                "id {id}"
            );
        }
    }

    /// `id` steps 0..64; `payload` is 16 KiB per row. Returns the dataset with
    /// its IO counters reset.
    async fn payload_dataset() -> Arc<Dataset> {
        let batch = lance_datagen::gen_batch()
            .col("id", lance_datagen::array::step::<Int32Type>())
            .col(
                "payload",
                lance_datagen::array::rand_fixedbin(
                    lance_datagen::ByteCount::from(16 * 1024),
                    true,
                ),
            )
            .into_batch_rows(RowCount::from(64))
            .unwrap();
        let ds = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        ds.table_state.storage.io_stats_incremental();
        Arc::new(ds)
    }

    /// An assigned column is read only when a SET expression reads it.
    #[rstest]
    #[case::literal("'x'", false)]
    #[case::reads_itself("payload", true)]
    #[tokio::test]
    async fn update_reads_assigned_column_only_if_referenced(
        #[case] value: &str,
        #[case] reads_payload: bool,
    ) {
        const MATCHED_PAYLOAD_BYTES: u64 = 32 * 16 * 1024;
        let ds = payload_dataset().await;
        let result = UpdateBuilder::new(ds.clone())
            .update_where("id < 32")
            .unwrap()
            .set("payload", value)
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(result.rows_updated, 32);
        let read_bytes = ds.table_state.storage.io_stats_incremental().read_bytes;
        assert_eq!(
            read_bytes >= MATCHED_PAYLOAD_BYTES,
            reads_payload,
            "read {read_bytes} bytes; matched payloads hold {MATCHED_PAYLOAD_BYTES}"
        );
    }

    /// Every SET expression sees the row as scanned, not another assignment's result.
    #[tokio::test]
    async fn update_assignments_read_old_values() {
        let batch = record_batch!(("a", Int32, [1, 2]), ("b", Int32, [10, 20])).unwrap();
        let ds = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let result = UpdateBuilder::new(Arc::new(ds))
            .set("a", "b")
            .unwrap()
            .set("b", "a")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        let actual = result.new_dataset.scan().try_into_batch().await.unwrap();
        assert_eq!(
            actual,
            record_batch!(("a", Int32, [10, 20]), ("b", Int32, [1, 2])).unwrap()
        );
    }

    /// A quoted column name assigns the field it resolves to.
    #[rstest]
    #[case::simple("a", "`a`")]
    #[case::space("a b", "`a b`")]
    #[case::backtick("a`b", "`a``b`")]
    #[tokio::test]
    async fn update_quoted_column_name(#[case] column: &str, #[case] quoted_column: &str) {
        let batch = record_batch!((column, Int32, [1, 2]), ("b", Int32, [10, 20])).unwrap();
        let ds = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let result = UpdateBuilder::new(Arc::new(ds))
            .set(quoted_column, "b + 1")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        let actual = result
            .new_dataset
            .scan()
            .project_with_schema(result.new_dataset.schema())
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            actual,
            record_batch!((column, Int32, [11, 21]), ("b", Int32, [10, 20])).unwrap()
        );
    }

    /// A retry after a concurrent schema change plans against the new schema.
    #[rstest]
    #[case::add_column(true)]
    #[case::drop_column(false)]
    #[tokio::test]
    async fn update_retries_against_new_schema(#[case] add: bool) {
        let batch = record_batch!(
            ("a", Int32, [1, 2]),
            ("b", Int32, [10, 20]),
            ("c", Int32, [0, 0])
        )
        .unwrap();
        let mut ds = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let job = UpdateBuilder::new(Arc::new(ds.clone()))
            .set("c", "b")
            .unwrap()
            .build()
            .unwrap();
        if add {
            ds.add_columns(
                NewColumnTransform::SqlExpressions(vec![("d".into(), "a + 100".into())]),
                None,
                None,
            )
            .await
            .unwrap();
        } else {
            ds.drop_columns(&["a"]).await.unwrap();
        }
        let result = job.execute().await.unwrap();
        let mut scanner = result.new_dataset.scan();
        scanner.scan_in_order(true);
        let actual = scanner.try_into_batch().await.unwrap();
        let expected = if add {
            record_batch!(
                ("a", Int32, [1, 2]),
                ("b", Int32, [10, 20]),
                ("c", Int32, [10, 20]),
                ("d", Int32, [101, 102])
            )
        } else {
            record_batch!(("b", Int32, [10, 20]), ("c", Int32, [10, 20]))
        };
        assert_eq!(actual, expected.unwrap());
    }

    #[rstest]
    #[case::null("NULL", vec![Some(1), None, None])]
    #[case::literal("5", vec![Some(1), Some(5), Some(5)])]
    #[case::arithmetic("x + 1", vec![Some(1), Some(3), None])]
    #[case::explicit_cast("CAST(5 AS INT)", vec![Some(1), Some(5), Some(5)])]
    #[tokio::test]
    async fn update_retries_after_column_cast(
        #[case] value: &str,
        #[case] expected: Vec<Option<i64>>,
        #[values(false, true)] enable_stable_row_ids: bool,
    ) {
        let batch = record_batch!(
            ("id", Int64, [1, 2, 3]),
            ("x", Int32, [Some(1), Some(2), None])
        )
        .unwrap();
        let mut ds = InsertBuilder::new("memory://")
            .with_params(&WriteParams {
                max_rows_per_file: 2,
                enable_stable_row_ids,
                ..Default::default()
            })
            .execute(vec![batch])
            .await
            .unwrap();
        assert_eq!(ds.get_fragments().len(), 2);
        let job = UpdateBuilder::new(Arc::new(ds.clone()))
            .update_where("id > 1")
            .unwrap()
            .set("x", value)
            .unwrap()
            .build()
            .unwrap();

        ds.alter_columns(&[ColumnAlteration::new("x".into()).cast_to(DataType::Int64)])
            .await
            .unwrap();

        let result = job.execute().await.unwrap();
        assert_eq!(result.rows_updated, 2);
        let actual = result
            .new_dataset
            .scan()
            .scan_in_order(true)
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            actual["id"].as_primitive::<Int64Type>().values(),
            &[1, 2, 3]
        );
        assert_eq!(
            actual["x"].as_primitive::<Int64Type>(),
            &Int64Array::from(expected)
        );
    }

    /// Assigning every column of a blob v2 table from literals scans only row ids.
    #[rstest]
    #[tokio::test]
    async fn update_assigning_every_column_with_blob(
        #[values(false, true)] with_id: bool,
        #[values(false, true)] enable_stable_row_ids: bool,
    ) {
        let mut blobs = crate::BlobArrayBuilder::new(2);
        blobs.push_bytes(b"a").unwrap();
        blobs.push_bytes(b"b").unwrap();
        let mut fields = vec![crate::blob_field("payload", true)];
        let mut columns = vec![blobs.finish().unwrap()];
        if with_id {
            fields.push(Field::new("id", DataType::Int32, true));
            columns.push(Arc::new(Int32Array::from(vec![1, 2])));
        }
        let schema = Arc::new(ArrowSchema::new(fields));
        let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
        let ds = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids,
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let mut builder = UpdateBuilder::new(Arc::new(ds))
            .set("payload", "X'00'")
            .unwrap();
        if with_id {
            builder = builder.set("id", "0").unwrap();
        }
        let result = builder.build().unwrap().execute().await.unwrap();
        assert_eq!(result.rows_updated, 2);
        let mut scanner = result.new_dataset.scan();
        scanner.project(&["payload"]).unwrap().with_row_id();
        let batch = scanner.try_into_batch().await.unwrap();
        let row_ids = batch[ROW_ID].as_primitive::<arrow_array::types::UInt64Type>();
        let blobs = result
            .new_dataset
            .take_blobs(row_ids.values(), "payload")
            .await
            .unwrap();
        assert_eq!(blobs.len(), 2);
        for blob in blobs {
            assert_eq!(blob.unwrap().read().await.unwrap().as_ref(), b"\x00");
        }
    }

    /// Assigning every column from literals scans no column at all.
    #[tokio::test]
    async fn update_assigning_every_column() {
        let batch = record_batch!(("a", Int32, [1, 2, 3]), ("b", Utf8, ["x", "y", "z"])).unwrap();
        let ds = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let result = UpdateBuilder::new(Arc::new(ds))
            .update_where("a > 1")
            .unwrap()
            .set("b", "'w'")
            .unwrap()
            .set("a", "0")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(result.rows_updated, 2);
        let mut scanner = result.new_dataset.scan();
        scanner.scan_in_order(true);
        let actual = scanner.try_into_batch().await.unwrap();
        assert_eq!(
            actual,
            record_batch!(("a", Int32, [1, 0, 0]), ("b", Utf8, ["x", "w", "w"])).unwrap()
        );
    }

    #[tokio::test]
    async fn test_update_execute_uncommitted_and_commit() {
        let batch = record_batch!(("a", Int32, [1, 2, 3]), ("b", Utf8, ["x", "y", "z"])).unwrap();
        let dir = lance_core::utils::tempfile::TempStrDir::default();
        let ds = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            dir.as_str(),
            None,
        )
        .await
        .unwrap();
        let initial_version = ds.manifest.version;
        let ds = Arc::new(ds);

        let uncommitted = UpdateBuilder::new(ds.clone())
            .update_where("a > 1")
            .unwrap()
            .set("b", "'w'")
            .unwrap()
            .build()
            .unwrap()
            .execute_uncommitted()
            .await
            .unwrap();

        assert_eq!(uncommitted.rows_updated, 2);
        assert!(!uncommitted.is_noop());
        assert_eq!(uncommitted.new_fragments.len(), 1);
        assert_eq!(uncommitted.deletions.updated.len(), 1);
        assert!(uncommitted.deletions.removed_fragment_ids.is_empty());
        assert_eq!(
            ds.manifest.version, initial_version,
            "staging an update must not publish before CommitBuilder::execute"
        );

        let observer = Dataset::open(dir.as_str()).await.unwrap();
        assert_eq!(observer.version_id(), initial_version);
        assert_eq!(observer.scan().try_into_batch().await.unwrap(), batch);

        let affected_rows = uncommitted.affected_rows.clone();
        let tx = build_update_transaction(uncommitted, ds.table_view(), None)
            .unwrap()
            .expect("matching rows must produce a transaction");

        let committed = CommitBuilder::new(ds)
            .with_affected_rows(affected_rows)
            .with_inserted_row_count(0)
            .execute(tx)
            .await
            .unwrap();
        assert_eq!(committed.manifest.version, initial_version + 1);
        let mut scanner = committed.scan();
        scanner.scan_in_order(true);
        let actual = scanner.try_into_batch().await.unwrap();
        assert_eq!(observer.scan().try_into_batch().await.unwrap(), batch);
        let latest = Dataset::open(dir.as_str()).await.unwrap();
        assert_eq!(latest.version_id(), initial_version + 1);
        assert_eq!(latest.scan().try_into_batch().await.unwrap(), actual);
        assert_eq!(
            actual,
            record_batch!(("a", Int32, [1, 2, 3]), ("b", Utf8, ["x", "w", "w"])).unwrap()
        );
    }

    #[tokio::test]
    async fn test_update_execute_uncommitted_noop() {
        let batch = record_batch!(("a", Int32, [1, 2, 3]), ("b", Utf8, ["x", "y", "z"])).unwrap();
        let ds = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let ds_ref = ds.clone();

        let uncommitted = UpdateBuilder::new(Arc::new(ds))
            .update_where("a > 100")
            .unwrap()
            .set("b", "'w'")
            .unwrap()
            .build()
            .unwrap()
            .execute_uncommitted()
            .await
            .unwrap();

        assert!(uncommitted.is_noop());
        assert_eq!(uncommitted.rows_updated, 0);
        assert!(
            build_update_transaction(uncommitted, ds_ref.table_view(), None)
                .unwrap()
                .is_none()
        );
    }

    fn uncommitted_update_to_composite_tx(
        read_version: u64,
        uncommitted: UncommittedUpdate,
    ) -> Transaction {
        use lance_table::transaction::action::{
            Action, AddDataFile, AddFragment, AddFragmentParts, CompositeOperation, FieldRef, Ref,
            RemoveFragment, SetDeletionFile, UserStep,
        };

        let mut actions = Vec::new();
        for removed_id in uncommitted.deletions.removed_fragment_ids {
            actions.push(Action::RemoveFragment(RemoveFragment::new_unchecked(
                Ref::Committed(removed_id),
                true,
            )));
        }
        for updated in uncommitted.deletions.updated {
            if let Some(deletion_file) = updated.deletion_file {
                actions.push(Action::SetDeletionFile(
                    SetDeletionFile::try_new_unchecked(
                        Ref::Committed(updated.fragment_id),
                        deletion_file,
                        None,
                        true,
                    )
                    .unwrap(),
                ));
            }
        }
        for (local_idx, fragment) in uncommitted.new_fragments.into_iter().enumerate() {
            let local_ref = Ref::Local(local_idx as u32);
            actions.push(Action::AddFragment(AddFragment::new_unchecked(
                AddFragmentParts {
                    id: local_ref,
                    physical_rows: fragment.physical_rows.unwrap() as u64,
                    row_id_meta: fragment.row_id_meta,
                    last_updated_at_version_meta: fragment.last_updated_at_version_meta,
                    created_at_version_meta: fragment.created_at_version_meta,
                    clustering_id: fragment
                        .clustering_id
                        .map(|id| Ref::Committed(u64::from(id))),
                    metadata: Arc::new(fragment.metadata),
                    data_change: true,
                },
            )));
            for file in fragment.files {
                let field_ids = file
                    .fields
                    .iter()
                    .copied()
                    .map(FieldRef::Committed)
                    .collect();
                let mut stripped = file;
                stripped.fields = Arc::from([]);
                stripped.base_id = None;
                actions.push(Action::AddDataFile(
                    AddDataFile::try_new_unchecked(local_ref, stripped, field_ids, None, true)
                        .unwrap(),
                ));
            }
        }

        Transaction::new(
            read_version,
            Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                "update", actions,
            )])),
            None,
        )
    }

    #[tokio::test]
    async fn test_update_execute_uncommitted_carry_created_at_for_composite_operation() {
        use arrow_array::types::UInt64Type;
        use lance_core::ROW_LAST_UPDATED_AT_VERSION;

        let dir = TempStrDir::default();
        let v1_batch = record_batch!(("a", Int32, [1, 2]), ("b", Utf8, ["v1_a", "v1_b"])).unwrap();
        let ds = Dataset::write(
            RecordBatchIterator::new([Ok(v1_batch.clone())], v1_batch.schema()),
            dir.as_str(),
            Some(WriteParams {
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let v2_batch = record_batch!(("a", Int32, [3]), ("b", Utf8, ["v2_c"])).unwrap();
        let ds = Arc::new(
            InsertBuilder::new(Arc::new(ds))
                .with_params(&WriteParams {
                    mode: WriteMode::Append,
                    enable_stable_row_ids: true,
                    ..Default::default()
                })
                .execute(vec![v2_batch])
                .await
                .unwrap(),
        );
        assert_eq!(ds.manifest.version, 2);

        // Update one row from v1 (a=2) and the row from v2 (a=3) via execute_uncommitted.
        let uncommitted = UpdateBuilder::new(ds.clone())
            .update_where("a >= 2")
            .unwrap()
            .set("b", "'updated'")
            .unwrap()
            .build()
            .unwrap()
            .execute_uncommitted()
            .await
            .unwrap();

        assert_eq!(uncommitted.rows_updated, 2);
        assert_eq!(uncommitted.new_fragments.len(), 1);
        let carried_created_at = uncommitted.new_fragments[0]
            .created_at_version_meta
            .as_ref()
            .expect(
                "execute_uncommitted must populate created_at_version_meta on rewritten fragments",
            );
        assert_eq!(
            carried_created_at
                .load_sequence()
                .unwrap()
                .versions()
                .collect::<Vec<_>>(),
            vec![1, 2]
        );

        let affected_rows = uncommitted.affected_rows.clone();
        let tx = uncommitted_update_to_composite_tx(ds.manifest.version, uncommitted);
        let committed = CommitBuilder::new(ds)
            .with_experimental_composite_operations(true)
            .with_affected_rows(affected_rows)
            .with_inserted_row_count(0)
            .execute(tx)
            .await
            .unwrap();
        assert_eq!(committed.manifest.version, 3);

        let batch = committed
            .scan()
            .project(&[
                "a",
                "b",
                lance_core::ROW_CREATED_AT_VERSION,
                ROW_LAST_UPDATED_AT_VERSION,
            ])
            .unwrap()
            .scan_in_order(true)
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(batch["a"].as_primitive::<Int32Type>().values(), &[1, 2, 3]);
        assert_eq!(
            batch[lance_core::ROW_CREATED_AT_VERSION]
                .as_primitive::<UInt64Type>()
                .values(),
            &[1, 1, 2]
        );
        assert_eq!(
            batch[ROW_LAST_UPDATED_AT_VERSION]
                .as_primitive::<UInt64Type>()
                .values(),
            &[1, 3, 3]
        );
    }

    #[tokio::test]
    async fn test_update_deletion_read_version_override_keeps_snapshot_version() {
        let initial = record_batch!(("a", Int32, [1, 2]), ("b", Utf8, ["x", "y"])).unwrap();
        let dir = TempStrDir::default();
        let ds_v1 = Dataset::write(
            RecordBatchIterator::new([Ok(initial.clone())], initial.schema()),
            dir.as_str(),
            None,
        )
        .await
        .unwrap();
        assert_eq!(ds_v1.manifest.version, 1);

        let extra = record_batch!(("a", Int32, [3]), ("b", Utf8, ["z"])).unwrap();
        let ds_v2 = Arc::new(
            Dataset::write(
                RecordBatchIterator::new([Ok(extra.clone())], extra.schema()),
                dir.as_str(),
                Some(WriteParams {
                    mode: WriteMode::Append,
                    ..Default::default()
                }),
            )
            .await
            .unwrap(),
        );
        assert_eq!(ds_v2.manifest.version, 2);

        let uncommitted = UpdateBuilder::new(ds_v2.clone())
            .update_where("a = 1")
            .unwrap()
            .set("b", "'w'")
            .unwrap()
            .build()
            .unwrap()
            .with_deletion_options(DeletionWriteOptions::default().with_read_version(1))
            .execute_uncommitted()
            .await
            .unwrap();

        assert_eq!(uncommitted.read_version, 2);
        assert_eq!(uncommitted.deletions.updated.len(), 1);
        let del_file = uncommitted.deletions.updated[0]
            .deletion_file
            .as_ref()
            .expect("partial-fragment update should write a deletion file");
        assert_eq!(del_file.read_version, 1);

        let affected_rows = uncommitted.affected_rows.clone();
        let tx = build_update_transaction(uncommitted, ds_v2.table_view(), None)
            .unwrap()
            .expect("matching rows must produce a transaction");
        assert_eq!(tx.read_version, 2);

        let ds_v3 = Arc::new(
            CommitBuilder::new(ds_v2)
                .with_affected_rows(affected_rows)
                .with_inserted_row_count(0)
                .execute(tx)
                .await
                .unwrap(),
        );
        assert_eq!(ds_v3.manifest.version, 3);

        // Execute end-to-end with a deletion read_version override on a newer snapshot.
        let result = UpdateBuilder::new(ds_v3)
            .update_where("a = 1")
            .unwrap()
            .set("b", "'v'")
            .unwrap()
            .build()
            .unwrap()
            .with_deletion_options(DeletionWriteOptions::default().with_read_version(1))
            .execute()
            .await
            .unwrap();
        assert_eq!(result.rows_updated, 1);
        assert_eq!(result.new_dataset.manifest.version, 4);

        let mut scanner = result.new_dataset.scan();
        scanner.scan_in_order(true);
        let actual = scanner.try_into_batch().await.unwrap();
        assert_eq!(
            actual,
            record_batch!(("a", Int32, [2, 3, 1]), ("b", Utf8, ["y", "z", "v"])).unwrap()
        );
    }

    #[tokio::test]
    async fn update_with_transaction_properties() {
        let batch = record_batch!(("id", Int32, [1, 2, 3]), ("val", Int32, [10, 20, 30])).unwrap();
        let ds = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let props = HashMap::from([("reason".to_string(), "backfill".to_string())]);
        let result = UpdateBuilder::new(Arc::new(ds))
            .update_where("id > 1")
            .unwrap()
            .set("val", "val + 1")
            .unwrap()
            .with_transaction_properties(props.clone())
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(result.rows_updated, 2);
        let txn = result
            .new_dataset
            .read_transaction()
            .await
            .unwrap()
            .expect("expected update transaction");
        assert_eq!(txn.transaction_properties.as_deref(), Some(&props));
    }

    #[tokio::test]
    async fn update_reclaims_managed_blob_payloads_on_confirmed_conflict() {
        use arrow_array::LargeBinaryArray;
        use lance_arrow::BLOB_META_KEY;

        let dir = TempStrDir::default();
        let blob_meta = HashMap::from([(BLOB_META_KEY.to_string(), "true".to_string())]);
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("blob", DataType::LargeBinary, true).with_metadata(blob_meta),
        ]));
        let make_batch = |id: i32, payload: &[u8]| {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![id])) as ArrayRef,
                    Arc::new(LargeBinaryArray::from(vec![Some(payload)])) as ArrayRef,
                ],
            )
            .unwrap()
        };
        let committed_payload = vec![b'a'; 100 * 1024];
        let ds = Dataset::write(
            RecordBatchIterator::new([Ok(make_batch(1, &committed_payload))], schema.clone()),
            dir.as_str(),
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let blobs_dir = std::path::Path::new(dir.as_str()).join("_blobs");
        let committed_blobs: std::collections::BTreeSet<String> = std::fs::read_dir(&blobs_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(committed_blobs.len(), 1);

        let ds = Arc::new(ds);
        let large_hex_1 = format!("X'{}'", "aa".repeat(100 * 1024));
        let executed = UpdateBuilder::new(ds.clone())
            .update_where("id = 1")
            .unwrap()
            .set("blob", &large_hex_1)
            .unwrap()
            .build()
            .unwrap()
            .execute_impl()
            .await
            .unwrap();
        let artifacts = executed.commit_artifacts();
        assert!(
            artifacts
                .blob_payloads
                .as_ref()
                .is_some_and(|p| !p.is_empty())
        );

        // Force a confirmed NotPublished conflict on UpdateJob::execute by updating the same row concurrently.
        let racer_hex = format!("X'{}'", "cc".repeat(100 * 1024));
        UpdateBuilder::new(ds.clone())
            .update_where("id = 1")
            .unwrap()
            .set("blob", &racer_hex)
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        let blobs_before_conflicting_update: std::collections::BTreeSet<String> =
            std::fs::read_dir(&blobs_dir)
                .unwrap()
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .collect();
        assert_eq!(blobs_before_conflicting_update.len(), 3);

        let large_hex_2 = format!("X'{}'", "bb".repeat(100 * 1024));
        let err = UpdateBuilder::new(ds)
            .update_where("id = 1")
            .unwrap()
            .set("blob", &large_hex_2)
            .unwrap()
            .conflict_retries(0)
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("Too many concurrent writers")
                || matches!(
                    err,
                    Error::CommitConflict { .. }
                        | Error::RetryableCommitConflict { .. }
                        | Error::IncompatibleTransaction { .. }
                ),
            "{err}"
        );

        let blobs_after_failed_update: std::collections::BTreeSet<String> =
            std::fs::read_dir(&blobs_dir)
                .unwrap()
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .collect();
        assert_eq!(
            blobs_after_failed_update, blobs_before_conflicting_update,
            "confirmed NotPublished conflict on UpdateJob must reclaim newly written managed blob payloads"
        );
    }

    #[tokio::test]
    async fn test_update_fills_zoned_timestamp_from_utc_literal() {
        let start = 1_704_110_400_000_000_i64; // 2024-01-01T12:00:00Z
        let zoned = |values: Vec<Option<i64>>| {
            Arc::new(TimestampMicrosecondArray::from(values).with_timezone("America/New_York"))
                as ArrayRef
        };
        let batch =
            RecordBatch::try_from_iter([("ts", zoned(vec![Some(start + 1_000_000), None]))])
                .unwrap();
        let dataset = InsertBuilder::new("memory://")
            .execute(vec![batch])
            .await
            .unwrap();

        let literal = "TIMESTAMP '2024-01-01T12:00:00Z'";
        let dataset = UpdateBuilder::new(Arc::new(dataset))
            .set("ts", &format!("coalesce(ts, {literal})"))
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset;

        let actual = dataset.scan().try_into_batch().await.unwrap();
        assert_eq!(
            &actual["ts"],
            &zoned(vec![Some(start + 1_000_000), Some(start)])
        );
        let filter = format!("coalesce(ts > {literal}, FALSE)");
        assert_eq!(dataset.count_rows(Some(filter)).await.unwrap(), 1);
    }
}
