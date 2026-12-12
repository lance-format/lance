// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Schema

use std::{
    collections::{HashMap, HashSet, VecDeque},
    fmt::{self, Debug, Formatter},
    sync::Arc,
};

use crate::deepsize::DeepSizeOf;
use arrow_array::RecordBatch;
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use lance_arrow::*;

use super::FieldId;
use super::field::{Field, OnTypeMismatch, SchemaCompareOptions};
use crate::{
    Error, ROW_ADDR, ROW_ADDR_FIELD, ROW_CREATED_AT_VERSION, ROW_CREATED_AT_VERSION_FIELD, ROW_ID,
    ROW_ID_FIELD, ROW_LAST_UPDATED_AT_VERSION, ROW_LAST_UPDATED_AT_VERSION_FIELD, ROW_OFFSET,
    ROW_OFFSET_FIELD, Result, WILDCARD,
};

/// Number of requested columns at which [`Schema::project`] and its variants
/// look names up through a hash index instead of scanning the fields.
const MIN_COLUMNS_FOR_NAME_INDEX: usize = 32;

/// Lance Schema.
#[derive(Default, Debug, Clone, DeepSizeOf)]
pub struct Schema {
    /// Top-level fields in the dataset.
    pub fields: Vec<Field>,
    /// Metadata of the schema
    pub metadata: HashMap<String, String>,
}

/// Reference to a field in a schema, either by ID or by path.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum FieldRef<'a> {
    /// Reference by field ID
    ById(FieldId),
    /// Reference by field path (e.g., "struct_field.sub_field")
    ByPath(&'a str),
}

impl FieldRef<'_> {
    /// Convert this field reference to a field ID by looking it up in the schema.
    pub fn into_id(self, schema: &Schema) -> Result<FieldId> {
        match self {
            FieldRef::ById(id) => {
                if schema.field_by_id(id).is_none() {
                    return Err(Error::invalid_input_source(
                        format!("Field ID {} not found in schema", id).into(),
                    ));
                }
                Ok(id)
            }
            FieldRef::ByPath(path) => {
                let field = schema
                    .field(path)
                    .ok_or_else(|| Error::field_not_found(path, schema.field_paths()))?;
                Ok(field.id)
            }
        }
    }
}

impl From<i32> for FieldRef<'_> {
    fn from(id: i32) -> Self {
        FieldRef::ById(FieldId::from(id))
    }
}

impl<'a> From<FieldId> for FieldRef<'a> {
    fn from(id: FieldId) -> Self {
        FieldRef::ById(id)
    }
}

impl<'a> From<&'a str> for FieldRef<'a> {
    fn from(path: &'a str) -> Self {
        FieldRef::ByPath(path)
    }
}

impl<'a> From<&'a String> for FieldRef<'a> {
    fn from(path: &'a String) -> Self {
        FieldRef::ByPath(path.as_str())
    }
}

/// State for a pre-order DFS iterator over the fields of a schema.
struct SchemaFieldIterPreOrder<'a> {
    field_stack: Vec<&'a Field>,
}

impl<'a> SchemaFieldIterPreOrder<'a> {
    fn new(schema: &'a Schema) -> Self {
        let mut field_stack = Vec::with_capacity(schema.fields.len() * 2);
        for field in schema.fields.iter().rev() {
            field_stack.push(field);
        }
        Self { field_stack }
    }
}

/// Iterator implementation for a pre-order traversal of fields
impl<'a> Iterator for SchemaFieldIterPreOrder<'a> {
    type Item = &'a Field;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(next_field) = self.field_stack.pop() {
            for child in next_field.children.iter().rev() {
                self.field_stack.push(child);
            }
            Some(next_field)
        } else {
            None
        }
    }
}

/// Reject `FixedSizeList` types whose dimension is not a positive integer.
///
/// The row count of a fixed-size list is derived by dividing the number of
/// child items by the dimension, so a zero dimension panics with a
/// divide-by-zero further down the write path (see issue #5102). A
/// `FixedSizeList` of a `FixedSizeList` over a primitive collapses into a
/// single leaf field, so the pre-order field walk never visits the inner list;
/// recurse through the nested list types here to catch an inner zero dimension.
///
/// Shared by [`Schema::validate`] on the write path and the decoder's
/// field-scheduler builders on the read path.
pub fn validate_fixed_size_list_dimensions(field_name: &str, data_type: &DataType) -> Result<()> {
    if let DataType::FixedSizeList(inner, dimension) = data_type {
        if *dimension <= 0 {
            return Err(Error::schema(format!(
                "Field \"{field_name}\" contains a FixedSizeList with dimension {dimension}; dimension must be a positive integer"
            )));
        }
        validate_fixed_size_list_dimensions(field_name, inner.data_type())?;
    }
    Ok(())
}

/// Field IDs of a new table must be below this (2^30), leaving room for about a
/// billion fields added later.
pub const NEW_TABLE_FIELD_ID_LIMIT: i32 = 1 << 30;

impl Schema {
    /// Convert an Arrow schema without checking primary-key constraints.
    ///
    /// This is intended for derived query schemas, where a primary-key field or
    /// its ancestors may become nullable (for example, after an outer join).
    /// Field IDs are assigned, metadata is preserved, and structural schema
    /// validation still runs. Use [`Self::try_from`] for dataset schemas, which
    /// must also satisfy [`Self::verify_primary_key`].
    ///
    /// ```
    /// use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    /// use lance_core::datatypes::{LANCE_UNENFORCED_PRIMARY_KEY, Schema};
    ///
    /// let arrow = ArrowSchema::new(vec![
    ///     Field::new("id", DataType::Utf8, true).with_metadata(
    ///         [(LANCE_UNENFORCED_PRIMARY_KEY.to_string(), "true".to_string())].into(),
    ///     ),
    /// ]);
    /// let schema = Schema::try_from_arrow_without_primary_key_validation(&arrow).unwrap();
    /// assert!(schema.field("id").unwrap().nullable);
    /// assert!(schema.verify_primary_key().is_err());
    /// ```
    pub fn try_from_arrow_without_primary_key_validation(schema: &ArrowSchema) -> Result<Self> {
        let mut schema = Self {
            fields: schema
                .fields
                .iter()
                .map(|f| Field::try_from(f.as_ref()))
                .collect::<Result<_>>()?,
            metadata: schema.metadata.clone(),
        };
        schema.try_set_field_id(None)?;
        schema.validate()?;
        Ok(schema)
    }

    /// The unenforced primary key fields in the schema, ordered by position.
    ///
    /// Fields with explicit positions (1, 2, 3, ...) are ordered by their position value.
    /// Fields without explicit positions (using the legacy boolean flag) are ordered
    /// by their schema field id and come after fields with explicit positions.
    pub fn unenforced_primary_key(&self) -> Vec<&Field> {
        let mut pk_fields: Vec<&Field> = self
            .fields_pre_order()
            .filter(|f| f.is_unenforced_primary_key())
            .collect();

        pk_fields.sort_by_key(|f| {
            let pk_position = f.unenforced_primary_key_position.unwrap_or(0);
            if pk_position > 0 {
                (false, pk_position as i32, f.id.get())
            } else {
                (true, f.id.get(), f.id.get())
            }
        });

        pk_fields
    }

    /// The unenforced clustering key fields in the schema, ordered by position.
    ///
    /// Fields are ordered by their explicit position value (1-based).
    pub fn unenforced_clustering_key(&self) -> Vec<&Field> {
        let mut ck_fields: Vec<&Field> = self
            .fields_pre_order()
            .filter(|f| f.is_unenforced_clustering_key())
            .collect();

        ck_fields.sort_by_key(|f| f.unenforced_clustering_key_position.unwrap_or(0));

        ck_fields
    }

    pub fn compare_with_options(&self, expected: &Self, options: &SchemaCompareOptions) -> bool {
        compare_fields(&self.fields, &expected.fields, options)
            && (!options.compare_metadata || self.metadata == expected.metadata)
    }

    pub fn explain_difference(
        &self,
        expected: &Self,
        options: &SchemaCompareOptions,
    ) -> Option<String> {
        let mut differences =
            explain_fields_difference(&self.fields, &expected.fields, options, None);

        if options.compare_metadata
            && let Some(difference) =
                explain_metadata_difference(&self.metadata, &expected.metadata)
        {
            differences.push(difference);
        }

        if differences.is_empty() {
            None
        } else {
            Some(differences.join(", "))
        }
    }

    pub fn has_dictionary_types(&self) -> bool {
        self.fields.iter().any(|f| f.has_dictionary_types())
    }

    pub fn check_compatible(&self, expected: &Self, options: &SchemaCompareOptions) -> Result<()> {
        if !self.compare_with_options(expected, options) {
            let difference = self.explain_difference(expected, options);
            // unknown reason is messy but this shouldn't happen.
            Err(Error::schema_mismatch(
                difference.unwrap_or("unknown reason".to_string()),
            ))
        } else {
            Ok(())
        }
    }

    /// Convert to a compact string representation.
    ///
    /// This is intended for display purposes and not for serialization.
    pub fn to_compact_string(&self, indent: Indentation) -> String {
        ArrowSchema::from(self).to_compact_string(indent)
    }

    /// Given a string column reference, resolve the path of fields
    ///
    /// For example, given a.b.c we will return the fields [a, b, c]
    /// Field names containing dots must be quoted: parent."child.with.dot"
    ///
    /// Returns None if we can't find a segment at any point
    pub fn resolve(&self, column: impl AsRef<str>) -> Option<Vec<&Field>> {
        let split = parse_field_path(column.as_ref()).ok()?;
        if split.is_empty() {
            return None;
        }

        if split.len() == 1 {
            let field_name = &split[0];
            if let Some(field) = self.fields.iter().find(|f| &f.name == field_name) {
                return Some(vec![field]);
            }
            return None;
        }

        // Multiple segments - resolve as a nested field path
        let mut fields = Vec::with_capacity(split.len());
        let first = &split[0];

        // Find the first field
        let field = self.fields.iter().find(|f| &f.name == first)?;

        let mut split_refs: VecDeque<&str> = split[1..].iter().map(|s| s.as_str()).collect();
        if field.resolve(&mut split_refs, &mut fields) {
            Some(fields)
        } else {
            None
        }
    }

    fn do_project<T: AsRef<str>>(
        &self,
        columns: &[T],
        err_on_missing: bool,
        preserve_system_columns: bool,
        err_on_missing_nested: bool,
    ) -> Result<Self> {
        let mut candidates: Vec<Field> = vec![];
        // A linear scan of the fields per requested column is quadratic when
        // most of a wide schema is requested, so index the names once. For a
        // few columns, hashing every name would cost more than the scans.
        // `or_insert` keeps the first of duplicate names, like the scan.
        let name_index: Option<HashMap<&str, usize>> =
            (columns.len() >= MIN_COLUMNS_FOR_NAME_INDEX).then(|| {
                let mut index = HashMap::with_capacity(self.fields.len());
                for (i, f) in self.fields.iter().enumerate() {
                    index.entry(f.name.as_str()).or_insert(i);
                }
                index
            });
        // Top-level field index -> position of its projection in `candidates`.
        let mut candidate_pos: HashMap<usize, usize> = HashMap::new();
        for col in columns {
            let split = parse_field_path(col.as_ref())?;
            let first = split[0].as_str();
            let field_idx = match &name_index {
                Some(index) => index.get(first).copied(),
                None => self.fields.iter().position(|f| f.name == first),
            };
            if let Some(field_idx) = field_idx {
                let split_refs: Vec<&str> = split[1..].iter().map(|s| s.as_str()).collect();
                if err_on_missing_nested && self.fields[field_idx].sub_field(&split_refs).is_none()
                {
                    return Err(Error::field_not_found(col.as_ref(), self.field_paths()));
                }
                let projected_field = self.fields[field_idx].project(&split_refs)?;
                if let Some(&pos) = candidate_pos.get(&field_idx) {
                    candidates[pos].merge(&projected_field)?;
                } else {
                    candidate_pos.insert(field_idx, candidates.len());
                    candidates.push(projected_field);
                }
            } else if crate::is_system_column(first) {
                if err_on_missing_nested && split.len() > 1 {
                    return Err(Error::field_not_found(col.as_ref(), self.field_paths()));
                }
                if preserve_system_columns {
                    if first == ROW_ID {
                        candidates.push(Field::try_from(ROW_ID_FIELD.clone())?);
                    } else if first == ROW_ADDR {
                        candidates.push(Field::try_from(ROW_ADDR_FIELD.clone())?);
                    } else if first == ROW_OFFSET {
                        candidates.push(Field::try_from(ROW_OFFSET_FIELD.clone())?);
                    } else if first == ROW_CREATED_AT_VERSION {
                        candidates.push(Field::try_from(ROW_CREATED_AT_VERSION_FIELD.clone())?);
                    } else if first == ROW_LAST_UPDATED_AT_VERSION {
                        candidates
                            .push(Field::try_from(ROW_LAST_UPDATED_AT_VERSION_FIELD.clone())?);
                    } else {
                        return Err(Error::schema(format!(
                            "System column {} is currently not supported in projection",
                            first
                        )));
                    }
                }
            } else if err_on_missing {
                return Err(Error::field_not_found(col.as_ref(), self.field_paths()));
            }
        }

        Ok(Self {
            fields: candidates,
            metadata: self.metadata.clone(),
        })
    }

    /// Project the columns over the schema.
    ///
    /// ```ignore
    /// let schema = Schema::from(...);
    /// let projected = schema.project(&["col1", "col2.sub_col3.field4"])?;
    /// ```
    pub fn project<T: AsRef<str>>(&self, columns: &[T]) -> Result<Self> {
        self.do_project(columns, true, false, false)
    }

    /// Project the columns over the schema, dropping unrecognized columns
    pub fn project_or_drop<T: AsRef<str>>(&self, columns: &[T]) -> Result<Self> {
        self.do_project(columns, false, false, false)
    }

    /// Project the columns over the schema, preserving system columns.
    ///
    /// Unlike [`Self::project`], a nested path whose last field does not exist
    /// is an error rather than a parent struct with no children, because the
    /// columns usually come from a user.
    pub fn project_preserve_system_columns<T: AsRef<str>>(&self, columns: &[T]) -> Result<Self> {
        self.do_project(columns, true, true, true)
    }

    /// Check field ids, sibling names, fixed-size-list dimensions, and top-level
    /// names (which cannot contain `.` to distinguish them from nested paths).
    // TODO: pub(crate)
    pub fn validate(&self) -> Result<()> {
        let mut seen_names = HashSet::new();

        for field in self.fields.iter() {
            if field.name.contains('.') {
                return Err(Error::schema(format!(
                    "Top level field {} cannot contain `.`. Maybe you meant to create a struct field?",
                    field.name.clone()
                )));
            }

            if !seen_names.insert(field.name.as_str()) {
                return Err(Error::schema(format!(
                    "Duplicate field name \"{}\" in schema:\n {:#?}",
                    field.name, self
                )));
            }
        }

        // Each child collection has its own namespace. Checking only the root
        // makes a later sibling with the same name unreachable by field path.
        for parent in self.fields_pre_order() {
            let mut seen_children = HashSet::with_capacity(parent.children.len());
            for child in &parent.children {
                if !seen_children.insert(child.name.as_str()) {
                    return Err(Error::schema(format!(
                        "Duplicate field name \"{}\" under field \"{}\" in schema:\n {:#?}",
                        child.name, parent.name, self
                    )));
                }
            }
        }

        // A negative id is reserved for system use; the only ones a schema may
        // carry are the hidden row lineage columns a data file stores next to
        // the user columns, as top-level fields under their own names. A
        // nested field reusing one of these ids fails the duplicate check.
        let row_lineage_ids = self
            .fields
            .iter()
            .filter(|field| crate::row_lineage_field_id(&field.name) == Some(field.id))
            .map(|field| field.id)
            .collect::<HashSet<_>>();

        // Check for duplicate field ids
        let mut seen_ids = HashSet::new();
        for field in self.fields_pre_order() {
            if field.id.get() < 0 && !row_lineage_ids.contains(&field.id) {
                return Err(Error::schema(format!(
                    "Field {} has a negative id {}",
                    field.name, field.id
                )));
            }
            if !seen_ids.insert(field.id) {
                return Err(Error::schema(format!(
                    "Duplicate field id {} in schema {:?}",
                    field.id, self
                )));
            }
            // The row count of a fixed-size list is derived by dividing the
            // number of items by the dimension, so a zero dimension would
            // panic with a divide-by-zero further down the write path.
            if field.logical_type.as_str().starts_with("fixed_size_list:") {
                validate_fixed_size_list_dimensions(&field.name, &field.data_type())?;
            }
        }

        Ok(())
    }

    /// The blob fields nested in a Map or FixedSizeList: Blob v2 supports
    /// nesting only under Struct, List and LargeList.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::{collections::HashMap, sync::Arc};
    ///
    /// use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    /// use lance_arrow::{ARROW_EXT_NAME_KEY, BLOB_V2_EXT_NAME};
    /// use lance_core::datatypes::Schema;
    ///
    /// let blob = Field::new("blob", DataType::Binary, true).with_metadata(HashMap::from([(
    ///     ARROW_EXT_NAME_KEY.to_string(),
    ///     BLOB_V2_EXT_NAME.to_string(),
    /// )]));
    /// let key = Field::new("key", DataType::Utf8, false);
    /// let entries = Field::new("entries", DataType::Struct(vec![key, blob].into()), false);
    /// let attrs = Field::new("attrs", DataType::Map(Arc::new(entries), false), true);
    /// let schema = Schema::try_from(&ArrowSchema::new(vec![attrs]))?;
    ///
    /// let nested = schema
    ///     .nested_blob_fields()
    ///     .map(|field| field.name.as_str())
    ///     .collect::<Vec<_>>();
    /// assert_eq!(nested, ["blob"]);
    /// let error = schema.check_blob_nesting(|field| field.is_blob_v2()).unwrap_err();
    /// assert!(error.to_string().contains("nested in Map field 'attrs'"));
    /// # Ok::<(), lance_core::Error>(())
    /// ```
    pub fn nested_blob_fields(&self) -> impl Iterator<Item = &Field> {
        self.nested_blobs().into_iter().map(|(field, _, _)| field)
    }

    /// Reject the blob fields `rejects` selects among [`Self::nested_blob_fields`].
    /// See [`Self::nested_blob_fields`] for an example that combines both checks.
    pub fn check_blob_nesting(&self, rejects: impl Fn(&Field) -> bool) -> Result<()> {
        for (field, kind, container_path) in self.nested_blobs() {
            if rejects(field) {
                return Err(Error::not_supported(format!(
                    "Blob v2 fields nested in {kind} field '{container_path}' are not supported; Blob v2 can be nested only in Struct, List and LargeList"
                )));
            }
        }
        Ok(())
    }

    /// Each blob nested in a Map or FixedSizeList, with the kind and path of
    /// the container, in schema order.
    fn nested_blobs(&self) -> Vec<(&Field, &'static str, String)> {
        fn collect<'a>(
            field: &'a Field,
            path: &str,
            container: Option<(&'static str, &str)>,
            out: &mut Vec<(&'a Field, &'static str, String)>,
        ) {
            if let Some((kind, container_path)) = container
                && field.is_blob()
            {
                out.push((field, kind, container_path.to_string()));
            }
            // The logical type, not `data_type()`, which rebuilds the whole subtree.
            let container = if field.logical_type.is_map() {
                Some(("Map", path))
            } else if field.logical_type.is_fixed_size_list_struct() {
                Some(("FixedSizeList", path))
            } else {
                container
            };
            for child in &field.children {
                collect(child, &format!("{path}.{}", child.name), container, out);
            }
        }
        let mut out = Vec::new();
        for field in &self.fields {
            collect(field, &field.name, None, &mut out);
        }
        out
    }

    /// Validate a schema before storing it in a dataset manifest.
    ///
    /// System columns are virtual on reads, so [`Self::validate`] permits their
    /// names in projection schemas. Stored top-level fields must have nonempty
    /// names and may not use system-column names. Nested fields may use system
    /// names because virtual columns are added only at the schema root.
    ///
    /// ```
    /// use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    /// use lance_core::datatypes::Schema;
    ///
    /// let arrow = ArrowSchema::new(vec![Field::new("_rowid", DataType::UInt64, false)]);
    /// let schema = Schema::try_from(&arrow)?;
    /// assert!(schema.validate_writable().is_err());
    /// let empty = ArrowSchema::new(vec![Field::new("", DataType::UInt64, false)]);
    /// assert!(Schema::try_from(&empty)?.validate_writable().is_err());
    ///
    /// let nested = ArrowSchema::new(vec![Field::new(
    ///     "outer",
    ///     DataType::Struct(vec![Field::new("_rowid", DataType::UInt64, false)].into()),
    ///     false,
    /// )]);
    /// Schema::try_from(&nested)?.validate_writable()?;
    /// # Ok::<(), lance_core::Error>(())
    /// ```
    pub fn validate_writable(&self) -> Result<()> {
        self.validate()?;
        for (index, field) in self.fields.iter().enumerate() {
            if field.name.is_empty() {
                return Err(Error::invalid_input(format!(
                    "The top-level column at index {index} has an empty name and cannot be stored in a Lance dataset"
                )));
            }
            if crate::is_system_column(&field.name) {
                return Err(Error::invalid_input(format!(
                    "The column '{}' at path '{}' is a reserved name and cannot be stored in a Lance dataset",
                    field.name,
                    self.field_path_minimal(field.id)?
                )));
            }
        }
        Ok(())
    }

    /// Intersection between two [`Schema`].
    pub fn intersection(&self, other: &Self) -> Result<Self> {
        self.do_intersection(other, false)
    }

    /// Intersection between two [`Schema`], ignoring data types.
    pub fn intersection_ignore_types(&self, other: &Self) -> Result<Self> {
        self.do_intersection(other, true)
    }

    fn do_intersection(&self, other: &Self, ignore_types: bool) -> Result<Self> {
        let mut candidates: Vec<Field> = vec![];
        for field in other.fields.iter() {
            // Schema fields carry literal root names, not field paths.
            if let Some(candidate_field) = self.fields.iter().find(|f| f.name == field.name) {
                candidates.push(candidate_field.do_intersection(field, ignore_types)?);
            }
        }

        Ok(Self {
            fields: candidates,
            metadata: self.metadata.clone(),
        })
    }

    /// Iterates over the fields using a pre-order traversal
    ///
    /// This is a DFS traversal where the parent is visited
    /// before its children
    pub fn fields_pre_order(&self) -> impl Iterator<Item = &Field> {
        SchemaFieldIterPreOrder::new(self)
    }

    /// Get all field paths in the schema as a list of strings.
    ///
    /// This returns all field paths in the schema, including nested fields.
    /// For example, if there's a struct field "user" with a field "name",
    /// this will return "user.name" as one of the paths.
    pub fn field_paths(&self) -> Vec<String> {
        let mut paths = Vec::new();
        for field in self.fields_pre_order() {
            let ancestry = self.field_ancestry_by_id(field.id);
            if let Some(ancestry) = ancestry {
                let path = ancestry
                    .iter()
                    .map(|f| f.name.as_str())
                    .collect::<Vec<_>>()
                    .join(".");
                paths.push(path);
            }
        }
        paths
    }

    /// Returns a new schema that only contains the fields in `column_ids`.
    ///
    /// This projection can filter out both top-level and nested fields
    ///
    /// If `include_all_children` is true, then if a parent field id is passed,
    /// then all children of that field will be included in the projection
    /// regardless of whether their ids were passed. If this is false, then
    /// only the child fields with the passed ids will be included.
    pub fn project_by_ids(&self, column_ids: &[FieldId], include_all_children: bool) -> Self {
        let filtered_fields = self
            .fields
            .iter()
            .filter_map(|f| f.project_by_ids(column_ids, include_all_children))
            .collect();
        Self {
            fields: filtered_fields,
            metadata: self.metadata.clone(),
        }
    }

    fn apply_projection(&self, projection: &Projection) -> Self {
        let filtered_fields = self
            .fields
            .iter()
            .filter_map(|f| f.apply_projection(projection))
            .collect();
        Self {
            fields: filtered_fields,
            metadata: self.metadata.clone(),
        }
    }

    /// Project the schema by another schema, and preserves field metadata, i.e., Field IDs.
    ///
    /// Parameters
    /// - `projection`: The schema to project by. Can be [`arrow_schema::Schema`] or [`Schema`].
    pub fn project_by_schema<S: TryInto<Self, Error = Error>>(
        &self,
        projection: S,
        on_missing: OnMissing,
        on_type_mismatch: OnTypeMismatch,
    ) -> Result<Self> {
        let projection = projection.try_into()?;
        let mut new_fields = vec![];
        for field in projection.fields.iter() {
            // Ensure the field is a top-level field (no dots in the name)
            if field.name.contains('.') {
                return Err(Error::schema(format!(
                    "Field '{}' contains dots. project_by_schema only accepts top-level fields. \
                     Use project() method for nested field paths.",
                    field.name
                )));
            }

            if let Some(self_field) = self.fields.iter().find(|f| f.name == field.name) {
                new_fields.push(self_field.project_by_field(field, on_type_mismatch)?);
            } else if matches!(on_missing, OnMissing::Error) {
                return Err(Error::schema(format!("Field {} not found", field.name)));
            }
        }
        Ok(Self {
            fields: new_fields,
            metadata: self.metadata.clone(),
        })
    }

    /// Exclude the fields from `other` Schema, and returns a new Schema.
    pub fn exclude<T: TryInto<Self> + Debug>(&self, schema: T) -> Result<Self> {
        let other = schema.try_into().map_err(|_| {
            Error::schema("The other schema is not compatible with this schema".to_string())
        })?;
        let mut fields = vec![];
        for field in self.fields.iter() {
            // Schema fields carry literal root names, not field paths.
            if let Some(other_field) = other.fields.iter().find(|f| f.name == field.name) {
                if field.data_type().is_nested()
                    && let Some(f) = field.exclude(other_field)
                {
                    fields.push(f)
                }
            } else {
                fields.push(field.clone());
            }
        }
        Ok(Self {
            fields,
            metadata: self.metadata.clone(),
        })
    }

    /// Get a field by its path. Return `None` if the field does not exist.
    /// Field names containing dots must be quoted: parent."child.with.dot"
    pub fn field(&self, name: &str) -> Option<&Field> {
        self.resolve(name).and_then(|fields| fields.last().copied())
    }

    /// Get a field by its path, with case-insensitive matching.
    ///
    /// This first tries an exact match, then falls back to case-insensitive matching.
    /// Returns the actual field from the schema (preserving original case).
    /// Field names containing dots must be quoted: parent."child.with.dot"
    pub fn field_case_insensitive(&self, name: &str) -> Option<&Field> {
        self.resolve_case_insensitive(name)
            .and_then(|fields| fields.last().copied())
    }

    /// Given a string column reference, resolve the path of fields with case-insensitive matching.
    ///
    /// This first tries an exact match, then falls back to case-insensitive matching.
    /// Returns the actual fields from the schema (preserving original case).
    pub fn resolve_case_insensitive(&self, column: impl AsRef<str>) -> Option<Vec<&Field>> {
        let split = parse_field_path(column.as_ref()).ok()?;
        if split.is_empty() {
            return None;
        }

        if split.len() == 1 {
            let field_name = &split[0];
            // Try exact match first
            if let Some(field) = self.fields.iter().find(|f| &f.name == field_name) {
                return Some(vec![field]);
            }
            // Fall back to case-insensitive match
            if let Some(field) = self
                .fields
                .iter()
                .find(|f| f.name.eq_ignore_ascii_case(field_name))
            {
                return Some(vec![field]);
            }
            return None;
        }

        // Multiple segments - resolve as a nested field path
        let mut fields = Vec::with_capacity(split.len());
        let first = &split[0];

        // Find the first field (try exact match, then case-insensitive)
        let field = self.fields.iter().find(|f| &f.name == first).or_else(|| {
            self.fields
                .iter()
                .find(|f| f.name.eq_ignore_ascii_case(first))
        })?;

        let mut split_refs: VecDeque<&str> = split[1..].iter().map(|s| s.as_str()).collect();
        if field.resolve_case_insensitive(&mut split_refs, &mut fields) {
            Some(fields)
        } else {
            None
        }
    }

    // TODO: This is not a public API, change to pub(crate) after refactor is done.
    pub fn field_id(&self, column: &str) -> Result<FieldId> {
        self.field(column)
            .map(|f| f.id)
            .ok_or_else(|| Error::schema("Vector column not in schema".to_string()))
    }

    pub fn top_level_field_ids(&self) -> Vec<FieldId> {
        self.fields.iter().map(|f| f.id).collect()
    }

    // Recursively collect all the field IDs, in pre-order traversal order.
    // TODO: pub(crate)
    pub fn field_ids(&self) -> Vec<FieldId> {
        self.fields_pre_order().map(|f| f.id).collect()
    }

    /// Get field by its id.
    pub fn field_by_id_mut(&mut self, id: impl Into<FieldId>) -> Option<&mut Field> {
        let id = id.into();
        for field in self.fields.iter_mut() {
            if field.id == id {
                return Some(field);
            }
            if let Some(grandchild) = field.field_by_id_mut(id) {
                return Some(grandchild);
            }
        }
        None
    }

    pub fn field_by_id(&self, id: impl Into<FieldId>) -> Option<&Field> {
        let id = id.into();
        for field in self.fields.iter() {
            if field.id == id {
                return Some(field);
            }
            if let Some(grandchild) = field.field_by_id(id) {
                return Some(grandchild);
            }
        }
        None
    }

    /// Get the sequence of fields from the root to the field with the given id.
    pub fn field_ancestry_by_id(&self, id: FieldId) -> Option<Vec<&Field>> {
        // Keep only ancestors and their remaining siblings, rather than copying
        // the whole path for every candidate. Preserve the reverse sibling order.
        let mut ancestors: Vec<(&Field, &[Field])> = Vec::new();
        let mut remaining = self.fields.as_slice();
        loop {
            if let Some((field, siblings)) = remaining.split_last() {
                if field.id == id {
                    let mut path = Vec::with_capacity(ancestors.len() + 1);
                    path.extend(ancestors.iter().map(|(parent, _)| *parent));
                    path.push(field);
                    return Some(path);
                }
                if field.children.is_empty() {
                    remaining = siblings;
                } else {
                    ancestors.push((field, siblings));
                    remaining = &field.children;
                }
            } else if let Some((_, siblings)) = ancestors.pop() {
                remaining = siblings;
            } else {
                return None;
            }
        }
    }

    pub fn mut_field_by_id(&mut self, id: impl Into<FieldId>) -> Option<&mut Field> {
        let id = id.into();
        for field in self.fields.as_mut_slice() {
            if field.id == id {
                return Some(field);
            }
            if let Some(grandchild) = field.mut_field_by_id(id) {
                return Some(grandchild);
            }
        }
        None
    }

    // TODO: pub(crate)
    /// Get the maximum field id in the schema.
    ///
    /// Note: When working with Datasets, you should prefer `Manifest::max_field_id()`
    /// over this method. This method does not take into account the field IDs
    /// of dropped fields.
    pub fn max_field_id(&self) -> Option<FieldId> {
        self.fields.iter().map(|f| f.max_id()).max()
    }

    /// Recursively attach set up dictionary values to the dictionary fields.
    // TODO: pub(crate)
    pub fn set_dictionary(&mut self, batch: &RecordBatch) -> Result<()> {
        for field in self.fields.as_mut_slice() {
            let column = batch.column_by_name(&field.name).ok_or_else(|| {
                Error::schema(format!(
                    "column '{}' does not exist in the record batch",
                    field.name
                ))
            })?;
            field.set_dictionary(column);
        }
        Ok(())
    }

    /// Walk through the fields and assign a new field id to each field that does
    /// not have one (e.g. is set to -1)
    ///
    /// If this schema is on an existing dataset, pass the result of
    /// `Manifest::max_field_id` to `max_existing_id`. If for some reason that
    /// id is lower than the maximum field id in this schema, the field IDs will
    /// be reassigned starting from the maximum field id in this schema.
    ///
    /// If this schema is not associated with a dataset, pass `None` to
    /// `max_existing_id`. This is the same as passing [Self::max_field_id()].
    ///
    /// # Panics
    ///
    /// Panics when the ID space is exhausted. Prefer [`Self::try_set_field_id`],
    /// which reports the same condition as an error.
    pub fn set_field_id(&mut self, max_existing_id: Option<FieldId>) {
        self.try_set_field_id(max_existing_id)
            .expect("field ID space is exhausted while assigning field IDs");
    }

    /// Assign IDs to every unassigned field using checked arithmetic.
    ///
    /// Existing IDs are preserved. New IDs start after both this schema's
    /// maximum ID and `max_existing_id`.
    /// If allocation fails, discard the partially updated schema.
    pub fn try_set_field_id(&mut self, max_existing_id: Option<FieldId>) -> Result<()> {
        let schema_max_id = self.max_field_id().unwrap_or(FieldId::UNASSIGNED);
        let max_existing_id = max_existing_id.unwrap_or(FieldId::UNASSIGNED);
        let mut current_id = i64::from(schema_max_id.max(max_existing_id).get()) + 1;
        for field in &mut self.fields {
            field.try_set_id(FieldId::UNASSIGNED, &mut current_id)?;
        }
        Ok(())
    }

    /// Assign field IDs for a new table: keep the IDs the fields carry and give
    /// each field without one an ID above the largest.
    ///
    /// Fails when two fields share an ID, or when an ID is not below
    /// [`NEW_TABLE_FIELD_ID_LIMIT`], so the table has room for fields added later.
    pub fn try_assign_new_table_field_ids(&mut self) -> Result<()> {
        self.try_keep_field_ids()?;
        if let Some(max_id) = self.max_field_id()
            && max_id.get() >= NEW_TABLE_FIELD_ID_LIMIT
        {
            return Err(Error::invalid_input(format!(
                "field ID {max_id} is too large for a new table: field IDs must be below \
                 {NEW_TABLE_FIELD_ID_LIMIT} to leave room for fields added later"
            )));
        }
        Ok(())
    }

    /// Keep the IDs the fields carry and give each field without one an ID
    /// above the largest. Unlike [`Self::try_assign_new_table_field_ids`] there
    /// is no upper limit, for IDs an existing table already uses, which may be
    /// past [`NEW_TABLE_FIELD_ID_LIMIT`].
    ///
    /// Fails when two fields share an ID.
    pub fn try_keep_field_ids(&mut self) -> Result<()> {
        self.try_set_field_id(None)?;
        self.validate()
    }

    /// Replace every field ID with a fresh checked allocation.
    ///
    /// The first assigned ID is one greater than `max_existing_id`. Use this when
    /// every input field must receive a new identity.
    /// If allocation fails, discard the partially updated schema.
    pub fn try_reassign_field_ids(&mut self, max_existing_id: Option<FieldId>) -> Result<()> {
        self.reset_id();
        self.try_set_field_id(max_existing_id)
    }

    fn reset_id(&mut self) {
        self.fields.iter_mut().for_each(|f| f.reset_id());
    }

    /// Append fields in the supplied order, leaving the schema unchanged on error.
    pub fn extend(&mut self, fields: &[ArrowField]) -> Result<()> {
        let new_fields = fields
            .iter()
            .map(Field::try_from)
            .collect::<Result<Vec<_>>>()?;
        let mut names = HashSet::with_capacity(self.fields.len() + new_fields.len());
        if self
            .fields
            .iter()
            .chain(&new_fields)
            .any(|field| !names.insert(&field.name))
        {
            return Err(Error::internal(format!(
                "Attempt to add fields [{:?}] would lead to duplicate field names",
                fields.iter().map(|f| f.name()).collect::<Vec<_>>()
            )));
        }
        self.fields.extend(new_fields);
        Ok(())
    }

    /// Merge this schema from the other schema.
    ///
    /// After merging, the field IDs from `other` schema will be reassigned,
    /// following the fields in `self`. Schema metadata is combined, with values
    /// from `self` taking precedence when both schemas contain the same key.
    pub fn merge<S: TryInto<Self, Error = Error>>(&self, other: S) -> Result<Self> {
        let mut other: Self = other.try_into()?;
        other.reset_id();

        let mut merged_fields: Vec<Field> = vec![];
        for mut field in self.fields.iter().cloned() {
            // Schema fields carry literal root names, not field paths.
            if let Some(other_field) = other.fields.iter().find(|f| f.name == field.name) {
                // if both are struct types, then merge the fields
                field.merge(other_field)?;
            }
            merged_fields.push(field);
        }

        // we already checked for overlap so just need to add new top-level fields
        // in the incoming schema
        for field in other.fields.as_slice() {
            if !merged_fields.iter().any(|f| f.name == field.name) {
                merged_fields.push(field.clone());
            }
        }
        let mut metadata = other.metadata;
        metadata.extend(
            self.metadata
                .iter()
                .map(|(key, value)| (key.clone(), value.clone())),
        );
        let schema = Self {
            fields: merged_fields,
            metadata,
        };
        Ok(schema)
    }

    /// Returns the properly formatted path from root to the field.
    /// Field names containing dots are quoted (e.g., struct.`field.with.dot`)
    ///
    /// The result is suitable for SQL parsing. For a human-readable path
    /// (e.g. for display in index metadata), use [`Self::field_path_minimal`].
    pub fn field_path(&self, field_id: FieldId) -> Result<String> {
        self.field_ancestry_by_id(field_id)
            .map(|ancestry| {
                let field_refs: Vec<&str> = ancestry.iter().map(|f| f.name.as_str()).collect();
                format_field_path(&field_refs)
            })
            .ok_or_else(|| {
                Error::index(format!("Could not find field ancestry for id {}", field_id))
            })
    }

    /// Returns the path from root to the field using *minimal* quoting.
    ///
    /// A segment is wrapped in backticks only when it contains a character that
    /// [`parse_field_path`] treats specially (a `.` separator or a `` ` `` quote);
    /// any other character — including hyphens — is left bare. Unlike
    /// [`Self::field_path`] (which quotes for SQL-expression safety and so wraps
    /// e.g. `my-col` in backticks), the result here is both human-readable and
    /// round-trips back through `parse_field_path`, so it is safe to feed into
    /// field-path APIs such as `drop_columns` / `update_field_metadata`.
    ///
    /// This is what should be exposed as the column name in index metadata.
    ///
    /// ```
    /// use arrow_schema::{DataType, Field, Fields, Schema as ArrowSchema};
    /// use lance_core::datatypes::{parse_field_path, Schema};
    ///
    /// let arrow = ArrowSchema::new(vec![
    ///     Field::new("my-col", DataType::Int32, false),
    ///     Field::new(
    ///         "parent",
    ///         DataType::Struct(Fields::from(vec![Field::new("child.x", DataType::Int32, true)])),
    ///         true,
    ///     ),
    /// ]);
    /// let schema = Schema::try_from(&arrow).unwrap();
    ///
    /// // A hyphen is not special to `parse_field_path`, so it is left bare
    /// // (unlike `field_path`, which would quote it as `` `my-col` ``).
    /// let hyphen_id = schema.field("my-col").unwrap().id;
    /// assert_eq!(schema.field_path_minimal(hyphen_id).unwrap(), "my-col");
    ///
    /// // A `.` in a segment forces quoting so the path still round-trips.
    /// let dotted_id = schema.field("parent").unwrap().children[0].id;
    /// let path = schema.field_path_minimal(dotted_id).unwrap();
    /// assert_eq!(path, "parent.`child.x`");
    /// assert_eq!(
    ///     parse_field_path(&path).unwrap(),
    ///     vec!["parent".to_string(), "child.x".to_string()],
    /// );
    /// ```
    pub fn field_path_minimal(&self, field_id: FieldId) -> Result<String> {
        self.field_ancestry_by_id(field_id)
            .map(|ancestry| {
                let field_refs: Vec<&str> = ancestry.iter().map(|f| f.name.as_str()).collect();
                format_field_path_minimal(&field_refs)
            })
            .ok_or_else(|| {
                Error::index(format!("Could not find field ancestry for id {}", field_id))
            })
    }

    pub fn verify_primary_key(&self) -> Result<()> {
        let pk = self.unenforced_primary_key();
        for pk_col in pk.into_iter() {
            if !pk_col.is_leaf() {
                return Err(Error::schema(format!(
                    "Primary key column must be a leaf: {}",
                    pk_col
                )));
            }

            if let Some(ancestors) = self.field_ancestry_by_id(pk_col.id) {
                for ancestor in ancestors {
                    if ancestor.nullable {
                        return Err(Error::schema(format!(
                            "Primary key column and all its ancestors must not be nullable: {}",
                            ancestor
                        )));
                    }

                    if ancestor.logical_type.is_list() || ancestor.logical_type.is_large_list() {
                        return Err(Error::schema(format!(
                            "Primary key column must not be in a list type: {}",
                            ancestor
                        )));
                    }

                    if ancestor.logical_type.is_map() {
                        return Err(Error::schema(format!(
                            "Primary key column must not be in a map type: {}",
                            ancestor
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

impl PartialEq for Schema {
    fn eq(&self, other: &Self) -> bool {
        self.fields == other.fields
    }
}

impl fmt::Display for Schema {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        for field in self.fields.iter() {
            writeln!(f, "{field}")?
        }
        Ok(())
    }
}

/// Convert `arrow2::datatype::Schema` to Lance
impl TryFrom<&ArrowSchema> for Schema {
    type Error = Error;

    fn try_from(schema: &ArrowSchema) -> Result<Self> {
        let schema = Self::try_from_arrow_without_primary_key_validation(schema)?;
        schema.verify_primary_key()?;
        Ok(schema)
    }
}

/// Convert Lance Schema to Arrow Schema
impl From<&Schema> for ArrowSchema {
    fn from(schema: &Schema) -> Self {
        Self {
            fields: schema.fields.iter().map(ArrowField::from).collect(),
            metadata: schema.metadata.clone(),
        }
    }
}

/// Make API cleaner to accept both [`Schema`] and Arrow Schema.
impl TryFrom<&Self> for Schema {
    type Error = Error;

    fn try_from(schema: &Self) -> Result<Self> {
        Ok(schema.clone())
    }
}

pub fn compare_fields(
    fields: &[Field],
    expected: &[Field],
    options: &SchemaCompareOptions,
) -> bool {
    if options.allow_missing_if_nullable || options.ignore_field_order || options.allow_subschema {
        let expected_names = expected
            .iter()
            .map(|f| f.name.as_str())
            .collect::<HashSet<_>>();
        for field in fields {
            if !expected_names.contains(field.name.as_str()) {
                // Extra field
                return false;
            }
        }

        let field_mapping = fields
            .iter()
            .enumerate()
            .map(|(pos, f)| (f.name.as_str(), (f, pos)))
            .collect::<HashMap<_, _>>();
        let mut cumulative_position = 0;
        for expected_field in expected {
            if let Some((field, pos)) = field_mapping.get(expected_field.name.as_str()) {
                if !field.compare_with_options(expected_field, options) {
                    return false;
                }
                if !options.ignore_field_order && *pos < cumulative_position {
                    return false;
                }
                cumulative_position = *pos;
            } else if options.allow_subschema {
                // allow_subschema: allow missing any field
                continue;
            } else if options.allow_missing_if_nullable && expected_field.nullable {
                continue;
            } else {
                return false;
            }
        }
        true
    } else {
        // Fast path: we can just zip
        fields.len() == expected.len()
            && fields
                .iter()
                .zip(expected.iter())
                .all(|(lhs, rhs)| lhs.compare_with_options(rhs, options))
    }
}

pub fn explain_fields_difference(
    fields: &[Field],
    expected: &[Field],
    options: &SchemaCompareOptions,
    path: Option<&str>,
) -> Vec<String> {
    let field_names = fields
        .iter()
        .map(|f| f.name.as_str())
        .collect::<HashSet<_>>();
    let expected_names = expected
        .iter()
        .map(|f| f.name.as_str())
        .collect::<HashSet<_>>();

    let prepend_path = |f: &str| {
        if let Some(path) = path {
            format!("{}.{}", path, f)
        } else {
            f.to_string()
        }
    };

    // Check there are no extra fields or missing fields
    let unexpected_fields = field_names
        .difference(&expected_names)
        .copied()
        .map(prepend_path)
        .collect::<Vec<_>>();
    let missing_fields = expected_names.difference(&field_names);
    let missing_fields = if options.allow_subschema {
        // allow_subschema: don't report any missing fields
        Vec::new()
    } else if options.allow_missing_if_nullable {
        missing_fields
            .filter(|f| {
                let expected_field = expected.iter().find(|ef| ef.name == **f).unwrap();
                !expected_field.nullable
            })
            .copied()
            .map(prepend_path)
            .collect::<Vec<_>>()
    } else {
        missing_fields
            .copied()
            .map(prepend_path)
            .collect::<Vec<_>>()
    };

    let mut differences = vec![];
    if !missing_fields.is_empty() || !unexpected_fields.is_empty() {
        differences.push(format!(
            "fields did not match, missing=[{}], unexpected=[{}]",
            missing_fields.join(", "),
            unexpected_fields.join(", ")
        ));
    }

    // Map the expected fields to position of field
    let field_mapping = expected
        .iter()
        .filter_map(|ef| {
            fields
                .iter()
                .position(|f| ef.name == f.name)
                .map(|pos| (ef, pos))
        })
        .collect::<Vec<_>>();

    // Check the fields are in the same order
    if !options.ignore_field_order {
        let fields_out_of_order = field_mapping.windows(2).any(|w| w[0].1 > w[1].1);
        if fields_out_of_order {
            let expected_order = expected.iter().map(|f| f.name.as_str()).collect::<Vec<_>>();
            let actual_order = fields.iter().map(|f| f.name.as_str()).collect::<Vec<_>>();
            differences.push(format!(
                "fields in different order, expected: [{}], actual: [{}]",
                expected_order.join(", "),
                actual_order.join(", ")
            ));
        }
    }

    // Check for individual differences in the fields
    for (expected_field, field_pos) in field_mapping.iter() {
        let field = &fields[*field_pos];
        debug_assert_eq!(field.name, expected_field.name);
        let field_diffs = field.explain_differences(expected_field, options, path);
        if !field_diffs.is_empty() {
            differences.push(field_diffs.join(", "))
        }
    }

    differences
}

fn explain_metadata_difference(
    metadata: &HashMap<String, String>,
    expected: &HashMap<String, String>,
) -> Option<String> {
    if metadata != expected {
        Some(format!(
            "metadata did not match, expected: {:?}, actual: {:?}",
            expected, metadata
        ))
    } else {
        None
    }
}

/// What to do when a column is missing in the schema
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnMissing {
    Error,
    Ignore,
}

/// A trait for something that we can project fields from.
pub trait Projectable: Debug + Send + Sync {
    fn schema(&self) -> &Schema;

    /// Whether scalar list predicates may automatically read only their needed
    /// element fields. Sources that merge whole list values must opt out.
    fn supports_list_element_pruning(&self) -> bool {
        true
    }
}

impl Projectable for Schema {
    fn schema(&self) -> &Schema {
        self
    }
}

/// Specifies how to handle blob columns when projecting
#[derive(Debug, Clone, Default, PartialEq)]
pub enum BlobHandling {
    /// Read all blobs as binary
    AllBinary,
    #[default]
    /// Read all blobs as descriptions and other binary columns as binary
    BlobsDescriptions,
    /// Read all binary columns as descriptions
    AllDescriptions,
    /// Read specific blobs as binary and the rest as descriptions
    ///
    /// Non-blob binary columns will be read as binary
    ///
    /// The set contains the field ids that should be read as binary
    SomeBlobsBinary(HashSet<FieldId>),
    /// Read specific columns as binary and all other binary columns as descriptions
    ///
    /// The set contains the field ids that should be read as binary
    SomeBinary(HashSet<FieldId>),
}

impl BlobHandling {
    fn should_load_binary(&self, field: &Field) -> bool {
        if !field.is_blob() {
            return false;
        }
        match self {
            Self::AllBinary => true,
            Self::SomeBlobsBinary(set) | Self::SomeBinary(set) => set.contains(&field.id),
            Self::BlobsDescriptions | Self::AllDescriptions => false,
        }
    }

    fn should_unload(&self, field: &Field) -> bool {
        // Blob v2 columns are Structs, so we need to treat any blob-marked field as unloadable
        // even if the physical data type is not binary-like.
        if !(field.data_type().is_binary_like() || field.is_blob()) {
            return false;
        }
        match self {
            Self::AllBinary => false,
            Self::BlobsDescriptions => field.is_blob(),
            Self::AllDescriptions => true,
            Self::SomeBlobsBinary(set) => field.is_blob() && !set.contains(&field.id),
            Self::SomeBinary(set) => !set.contains(&field.id),
        }
    }

    /// Whether `field` will be projected as a lightweight blob *description*
    /// (offset + size) rather than its full binary value under this handling.
    ///
    /// A description is tiny and cheap to read eagerly; the full binary value is
    /// not. Materialization heuristics use this to decide early vs late loading.
    pub fn returns_description(&self, field: &Field) -> bool {
        self.should_unload(field)
    }

    /// Apply this blob handling policy to a projected field tree.
    ///
    /// Blob descriptor modes convert blob leaves to descriptor views. Binary
    /// modes convert selected blob leaves to `LargeBinary`. Non-blob nested
    /// fields are preserved while their children are handled recursively.
    pub fn unload_if_needed(&self, mut field: Field) -> Field {
        if self.should_load_binary(&field) {
            field.binary_blob_mut();
            return field;
        }
        if self.should_unload(&field) {
            field.unload();
            return field;
        }
        field.children = field
            .children
            .into_iter()
            .map(|child| self.unload_if_needed(child))
            .collect();
        field
    }
}

/// A projection is a selection of fields in a schema
///
/// In addition we record whether the row_id or row_addr are
/// selected (these fields have no field id)
#[derive(Clone)]
pub struct Projection {
    base: Arc<dyn Projectable>,
    pub field_ids: HashSet<FieldId>,
    pub with_row_id: bool,
    pub with_row_addr: bool,
    pub with_row_last_updated_at_version: bool,
    pub with_row_created_at_version: bool,
    pub blob_handling: BlobHandling,
}

impl Debug for Projection {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("Projection")
            .field("field_ids", &self.field_ids)
            .field("with_row_id", &self.with_row_id)
            .field("with_row_addr", &self.with_row_addr)
            .field(
                "with_row_last_updated_at_version",
                &self.with_row_last_updated_at_version,
            )
            .field(
                "with_row_created_at_version",
                &self.with_row_created_at_version,
            )
            .field("blob_handling", &self.blob_handling)
            .finish()
    }
}

impl Projection {
    /// Create a new empty projection
    pub fn empty(base: Arc<dyn Projectable>) -> Self {
        Self {
            base,
            field_ids: HashSet::new(),
            with_row_id: false,
            with_row_addr: false,
            with_row_last_updated_at_version: false,
            with_row_created_at_version: false,
            blob_handling: BlobHandling::default(),
        }
    }

    /// Resolve a requested schema against the base schema by name and type.
    ///
    /// Fields can select a subset of the children of a nested column. System
    /// columns are represented by projection flags. In particular, a request
    /// for `_rowoffset` selects the row address needed to compute it.
    ///
    /// ```
    /// use std::sync::Arc;
    /// use lance_core::{ROW_ADDR, datatypes::{Projection, Schema}};
    ///
    /// let base = Arc::new(Schema::default());
    /// let requested = base.project_preserve_system_columns(&[ROW_ADDR])?;
    /// let projection = Projection::from_schema(base, &requested)?;
    /// assert!(projection.with_row_addr);
    /// # Ok::<(), lance_core::Error>(())
    /// ```
    pub fn from_schema(base: Arc<dyn Projectable>, requested: &Schema) -> Result<Self> {
        let mut projection = Self::empty(base);
        let mut data_fields = Vec::with_capacity(requested.fields.len());
        for field in &requested.fields {
            match field.name.as_str() {
                ROW_ID => projection.with_row_id = true,
                ROW_ADDR | ROW_OFFSET => projection.with_row_addr = true,
                ROW_LAST_UPDATED_AT_VERSION => {
                    projection.with_row_last_updated_at_version = true;
                }
                ROW_CREATED_AT_VERSION => projection.with_row_created_at_version = true,
                name => {
                    if !projection
                        .base_schema()
                        .fields
                        .iter()
                        .any(|f| f.name == name)
                    {
                        return Err(Error::invalid_input(format!(
                            "Column '{name}' not found in schema"
                        )));
                    }
                    data_fields.push(field.clone());
                }
            }
        }
        // Resolve names and types first. A schema assembled independently can
        // contain field IDs that designate different columns in this table.
        let data_schema = Schema {
            fields: data_fields,
            metadata: requested.metadata.clone(),
        };
        let data_schema = projection.base_schema().project_by_schema(
            &data_schema,
            OnMissing::Error,
            OnTypeMismatch::Error,
        )?;
        Ok(projection.union_schema(&data_schema))
    }

    pub fn full(base: Arc<dyn Projectable>) -> Self {
        let schema = base.schema().clone();
        Self::empty(base).union_schema(&schema)
    }

    /// The source the projection selects from.
    pub fn base(&self) -> &dyn Projectable {
        self.base.as_ref()
    }

    /// The schema the projection selects from
    pub fn base_schema(&self) -> &Schema {
        self.base.schema()
    }

    pub fn with_row_id(mut self) -> Self {
        self.with_row_id = true;
        self
    }

    pub fn with_row_addr(mut self) -> Self {
        self.with_row_addr = true;
        self
    }

    pub fn with_row_last_updated_at_version(mut self) -> Self {
        self.with_row_last_updated_at_version = true;
        self
    }

    pub fn with_row_created_at_version(mut self) -> Self {
        self.with_row_created_at_version = true;
        self
    }

    pub fn with_blob_handling(mut self, blob_handling: BlobHandling) -> Self {
        self.blob_handling = blob_handling;
        self
    }

    fn add_field_children(field_ids: &mut HashSet<FieldId>, field: &Field) {
        for child in &field.children {
            field_ids.insert(child.id);
            Self::add_field_children(field_ids, child);
        }
    }

    /// Add a column to the projection from a string reference
    ///
    /// The string reference can be a dotted field path (x.y.z) to reference inner struct fields
    ///
    /// Parent fields will automatically be added.  If the specified field has any children then
    /// those will be added to.  Siblings, aunts, etc. are not automatically added
    pub fn union_column(mut self, column: impl AsRef<str>, on_missing: OnMissing) -> Result<Self> {
        let column = column.as_ref();
        if column == ROW_ID {
            self.with_row_id = true;
            return Ok(self);
        } else if column == ROW_ADDR {
            self.with_row_addr = true;
            return Ok(self);
        } else if column == crate::ROW_LAST_UPDATED_AT_VERSION {
            self.with_row_last_updated_at_version = true;
            return Ok(self);
        } else if column == crate::ROW_CREATED_AT_VERSION {
            self.with_row_created_at_version = true;
            return Ok(self);
        }

        let fields = self.base.schema().resolve(column).or_else(|| {
            let path = parse_field_path(column).ok()?;
            // The longest prefix of the path that names a field.
            let (len, fields) = (1..path.len()).rev().find_map(|len| {
                let prefix = format_field_path_minimal(
                    &path[..len].iter().map(String::as_str).collect::<Vec<_>>(),
                );
                Some((len, self.base.schema().resolve(prefix)?))
            })?;
            let field = fields.last()?;
            if len + 1 == path.len()
                && field.is_blob_v2()
                && self.blob_handling.returns_description(field)
                && super::BLOB_V2_DESC_LANCE_FIELD
                    .children
                    .iter()
                    .any(|descriptor| descriptor.name == path[len])
            {
                // Descriptor children are synthesized at read time and have no stored field
                // IDs. Select the physical blob and its ancestors, not a descriptor child.
                return Some(fields);
            }
            // Past a map the rest of the path is a key lookup, read below.
            fields
                .iter()
                .any(|f| f.logical_type.is_map())
                .then_some(fields)
        });
        // A map is read as a whole: the rest of a path through it is a key
        // lookup, such as `m.k` for `m['k']`, and a lookup needs the keys and
        // the values even when the key spells a child, as `m['entries'].key`
        // spells `m.entries.key`. The outermost map is read, as `Field::project`
        // does.
        let fields = fields.map(|mut fields| {
            if let Some(map) = fields.iter().position(|f| f.logical_type.is_map()) {
                fields.truncate(map + 1);
            }
            fields
        });
        if let Some(fields) = fields {
            self.field_ids.extend(fields.iter().map(|f| f.id));
            if let Some(last_field) = fields.last() {
                Self::add_field_children(&mut self.field_ids, last_field);
            }
        } else if matches!(on_missing, OnMissing::Error) {
            return Err(Error::invalid_input_source(
                format!("Column {} does not exist", column).into(),
            ));
        }
        Ok(self)
    }

    /// True if the projection selects the given field id
    pub fn contains_field_id(&self, id: FieldId) -> bool {
        self.field_ids.contains(&id)
    }

    /// True if the projection selects fields other than the row id / addr
    pub fn has_data_fields(&self) -> bool {
        !self.field_ids.is_empty()
    }

    /// Add multiple columns (and their parents) to the projection
    pub fn union_columns(
        mut self,
        columns: impl IntoIterator<Item = impl AsRef<str>>,
        on_missing: OnMissing,
    ) -> Result<Self> {
        for column in columns {
            self = self.union_column(column, on_missing)?;
        }
        Ok(self)
    }

    /// Adds all fields from the base schema satisfying a predicate
    pub fn union_predicate(mut self, predicate: impl Fn(&Field) -> bool) -> Self {
        for field in self.base.schema().fields_pre_order() {
            if predicate(field) {
                self.field_ids.insert(field.id);
            }
        }
        self
    }

    /// Removes all fields in the base schema satisfying a predicate
    pub fn subtract_predicate(mut self, predicate: impl Fn(&Field) -> bool) -> Self {
        for field in self.base.schema().fields_pre_order() {
            if predicate(field) {
                self.field_ids.remove(&field.id);
            }
        }
        self
    }

    /// Creates a new projection that is the intersection of this projection and another
    pub fn intersect(mut self, other: &Self) -> Self {
        // Nested projections include their ancestors. Two sibling paths share
        // a struct ID even when they have no projected value in common.
        fn retain_paths(field: &Field, common: &mut HashSet<FieldId>) -> bool {
            if field.is_leaf() || field.logical_type.is_map() || field.is_blob() {
                return common.contains(&field.id);
            }
            let mut has_child = false;
            for child in &field.children {
                has_child |= retain_paths(child, common);
            }
            if has_child {
                common.insert(field.id);
            } else {
                common.remove(&field.id);
            }
            has_child
        }

        self.field_ids.retain(|id| other.field_ids.contains(id));
        if !self.field_ids.is_empty() {
            for field in &self.base.schema().fields {
                if !field.is_leaf() {
                    retain_paths(field, &mut self.field_ids);
                }
            }
        }
        self.with_row_id = self.with_row_id && other.with_row_id;
        self.with_row_addr = self.with_row_addr && other.with_row_addr;
        self.with_row_last_updated_at_version =
            self.with_row_last_updated_at_version && other.with_row_last_updated_at_version;
        self.with_row_created_at_version =
            self.with_row_created_at_version && other.with_row_created_at_version;
        self
    }

    /// Adds all fields from the provided schema to the projection
    ///
    /// Fields are only added if they exist in the base schema, otherwise they
    /// are ignored.
    ///
    /// Will panic if a field in the given schema has a non-negative id and is not in the base schema.
    pub fn union_schema(mut self, other: &Schema) -> Self {
        for field in other.fields_pre_order() {
            if field.id.get() >= 0 {
                self.field_ids.insert(field.id);
            } else if field.name == ROW_ID {
                self.with_row_id = true;
            } else if field.name == ROW_ADDR {
                self.with_row_addr = true;
            } else if field.name == crate::ROW_LAST_UPDATED_AT_VERSION {
                self.with_row_last_updated_at_version = true;
            } else if field.name == crate::ROW_CREATED_AT_VERSION {
                self.with_row_created_at_version = true;
            } else {
                // If a field is not in our schema then it should probably have an id of -1.  If it isn't -1
                // that probably implies some kind of weird schema mixing is going on and we should panic.
                debug_assert_eq!(field.id, FieldId::UNASSIGNED);
            }
        }
        self
    }

    /// Creates a new projection that is the union of this projection and another
    pub fn union_projection(mut self, other: &Self) -> Self {
        self.field_ids.extend(&other.field_ids);
        self.with_row_id = self.with_row_id || other.with_row_id;
        self.with_row_addr = self.with_row_addr || other.with_row_addr;
        self.with_row_last_updated_at_version =
            self.with_row_last_updated_at_version || other.with_row_last_updated_at_version;
        self.with_row_created_at_version =
            self.with_row_created_at_version || other.with_row_created_at_version;
        self
    }

    /// Adds all fields from the given schema to the projection
    ///
    /// on_missing controls what happen to fields that are not in the base schema
    ///
    /// Name based matching is used to determine if a field is in the base schema.
    pub fn union_arrow_schema(
        mut self,
        other: &ArrowSchema,
        on_missing: OnMissing,
    ) -> Result<Self> {
        self.with_row_id |= other.fields().iter().any(|f| f.name() == ROW_ID);
        self.with_row_addr |= other.fields().iter().any(|f| f.name() == ROW_ADDR);
        self.with_row_last_updated_at_version |= other
            .fields()
            .iter()
            .any(|f| f.name() == crate::ROW_LAST_UPDATED_AT_VERSION);
        self.with_row_created_at_version |= other
            .fields()
            .iter()
            .any(|f| f.name() == crate::ROW_CREATED_AT_VERSION);
        let other =
            self.base
                .schema()
                .project_by_schema(other, on_missing, OnTypeMismatch::TakeSelf)?;
        Ok(self.union_schema(&other))
    }

    /// Removes all fields from the projection that are in the given schema
    ///
    /// on_missing controls what happen to fields that are not in the base schema
    ///
    /// Name based matching is used to determine if a field is in the base schema.
    pub fn subtract_arrow_schema(
        mut self,
        other: &ArrowSchema,
        on_missing: OnMissing,
    ) -> Result<Self> {
        self.with_row_id &= !other.fields().iter().any(|f| f.name() == ROW_ID);
        self.with_row_addr &= !other.fields().iter().any(|f| f.name() == ROW_ADDR);
        self.with_row_last_updated_at_version &= !other
            .fields()
            .iter()
            .any(|f| f.name() == crate::ROW_LAST_UPDATED_AT_VERSION);
        self.with_row_created_at_version &= !other
            .fields()
            .iter()
            .any(|f| f.name() == crate::ROW_CREATED_AT_VERSION);
        let other =
            self.base
                .schema()
                .project_by_schema(other, on_missing, OnTypeMismatch::TakeSelf)?;
        Ok(self.subtract_schema(&other))
    }

    /// Removes all fields from this projection that are present in the given projection
    pub fn subtract_projection(mut self, other: &Self) -> Self {
        self.field_ids = self
            .field_ids
            .difference(&other.field_ids)
            .copied()
            .collect();
        self.with_row_addr = self.with_row_addr && !other.with_row_addr;
        self.with_row_id = self.with_row_id && !other.with_row_id;
        self.with_row_last_updated_at_version =
            self.with_row_last_updated_at_version && !other.with_row_last_updated_at_version;
        self.with_row_created_at_version =
            self.with_row_created_at_version && !other.with_row_created_at_version;
        self
    }

    /// Removes all fields from the projection that are in the given schema
    ///
    /// Fields are only removed if they exist in the base schema, otherwise they
    /// are ignored.
    ///
    /// Will panic if a field in the given schema has a non-negative id and is not in the base schema.
    pub fn subtract_schema(mut self, other: &Schema) -> Self {
        for field in other.fields_pre_order() {
            if field.id.get() >= 0 {
                self.field_ids.remove(&field.id);
            } else if field.name == ROW_ID {
                self.with_row_id = false;
            } else if field.name == ROW_ADDR {
                self.with_row_addr = false;
            } else if field.name == crate::ROW_LAST_UPDATED_AT_VERSION {
                self.with_row_last_updated_at_version = false;
            } else if field.name == crate::ROW_CREATED_AT_VERSION {
                self.with_row_created_at_version = false;
            } else {
                debug_assert_eq!(field.id, FieldId::UNASSIGNED);
            }
        }
        self
    }

    /// True if the projection does not select any fields or take the row id / addr
    pub fn is_empty(&self) -> bool {
        self.field_ids.is_empty()
            && !self.with_row_addr
            && !self.with_row_id
            && !self.with_row_last_updated_at_version
            && !self.with_row_created_at_version
    }

    /// True if the projection is only the row_id or row_addr columns
    ///
    /// Note: this will return false for a completely empty projection
    pub fn is_metadata_only(&self) -> bool {
        self.field_ids.is_empty()
            && (self.with_row_addr
                || self.with_row_id
                || self.with_row_last_updated_at_version
                || self.with_row_created_at_version)
    }

    /// True if the projection has at least one non-metadata column
    pub fn has_non_meta_cols(&self) -> bool {
        !self.field_ids.is_empty()
    }

    /// Convert the projection to a schema that does not include metadata columns
    pub fn to_bare_schema(&self) -> Schema {
        self.base.schema().apply_projection(self)
    }

    /// Convert the projection to a schema
    ///
    /// Includes the _rowid and _rowaddr columns if requested
    pub fn to_schema(&self) -> Schema {
        let mut schema = self.to_bare_schema();
        let mut extra_fields = Vec::new();
        if self.with_row_id {
            extra_fields.push(ROW_ID_FIELD.clone());
        }
        if self.with_row_addr {
            extra_fields.push(ROW_ADDR_FIELD.clone());
        }
        if self.with_row_last_updated_at_version {
            extra_fields.push(crate::ROW_LAST_UPDATED_AT_VERSION_FIELD.clone());
        }
        if self.with_row_created_at_version {
            extra_fields.push(crate::ROW_CREATED_AT_VERSION_FIELD.clone());
        }
        schema.extend(&extra_fields).unwrap();
        schema
    }

    /// Convert the projection to a schema
    pub fn into_schema(self) -> Schema {
        self.to_schema()
    }

    /// Convert the projection to a schema reference
    pub fn into_schema_ref(self) -> Arc<Schema> {
        Arc::new(self.into_schema())
    }

    /// Convert the projection into an Arrow schema
    pub fn to_arrow_schema(&self) -> arrow_schema::Schema {
        (&self.to_schema()).into()
    }
}

/// Parse a field path that may contain quoted field names.
///
/// Field names containing dots must be quoted with backticks.
/// For example: "parent.`child.with.dot`" parses to ["parent", "child.with.dot"]
///
/// Backticks within quoted fields must be escaped by doubling them.
/// For example: "`field``with``backticks`" represents the field name "field`with`backticks"
///
/// Returns an error if:
/// - The input path is empty
/// - The path has malformed quotes (unclosed, misplaced, etc.)
/// - The path has empty segments (e.g., "parent..child" or "parent.")
///
/// The result is guaranteed to contain at least one element.
pub fn parse_field_path(path: &str) -> Result<Vec<String>> {
    if path.is_empty() {
        return Err(Error::schema("Field path cannot be empty".to_string()));
    }

    let mut result = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    let mut chars = path.chars().peekable();

    while let Some(ch) = chars.next() {
        match ch {
            '`' => {
                if in_quotes {
                    // Check if this is an escaped backtick (double backtick)
                    if chars.peek() == Some(&'`') {
                        // Consume the second backtick and add a single backtick to current
                        chars.next();
                        current.push('`');
                    } else {
                        // End of quoted field
                        in_quotes = false;
                        // After closing quote, we should either see a dot or end of string
                        if let Some(&next_ch) = chars.peek()
                            && next_ch != '.'
                        {
                            return Err(Error::schema(format!(
                                "Invalid field path '{}': expected '.' or end of string after closing quote",
                                path
                            )));
                        }
                    }
                } else if current.is_empty() {
                    // Start of quoted field
                    in_quotes = true;
                } else {
                    // Quote in the middle of unquoted field name
                    return Err(Error::schema(format!(
                        "Invalid field path '{}': unexpected quote in the middle of field name",
                        path
                    )));
                }
            }
            '.' if !in_quotes => {
                if current.is_empty() {
                    return Err(Error::schema(format!(
                        "Invalid field path '{}': empty field name",
                        path
                    )));
                }
                result.push(current);
                current = String::new();
            }
            _ => {
                current.push(ch);
            }
        }
    }

    if in_quotes {
        return Err(Error::schema(format!(
            "Invalid field path '{}': unclosed quote",
            path
        )));
    }

    if !current.is_empty() {
        result.push(current);
    } else if !result.is_empty() {
        return Err(Error::schema(format!(
            "Invalid field path '{}': trailing dot",
            path
        )));
    }

    // This check is now redundant since we check for empty input at the beginning,
    // but keeping it for extra safety
    if result.is_empty() {
        return Err(Error::schema(format!("Invalid field path '{}'", path)));
    }

    Ok(result)
}

/// Format a field path, quoting field names that require escaping.
///
/// Field names are quoted if they contain any character that is not
/// alphanumeric or underscore, to ensure safe SQL parsing. Names after the
/// first are also quoted if they start with a digit or are one of the literals
/// `null`, `true` or `false` (in any case): after a `.`, SQL reads those as a
/// number or a value rather than a field name.
///
/// For example: ["parent", "child.with.dot"] formats to "parent.`child.with.dot`"
/// For example: ["meta-data", "user-id"] formats to "`meta-data`.`user-id`"
/// For example: ["parent", "1st"] formats to "parent.`1st`"
/// Backticks in field names are escaped by doubling them.
/// For example: \["field`with`backticks"\] formats to "`field``with``backticks`"
pub fn format_field_path(fields: &[&str]) -> String {
    fields
        .iter()
        .enumerate()
        .map(|(index, field)| {
            // Quote if the field contains any non-identifier character
            // (i.e., anything other than alphanumeric or underscore), or if it
            // follows a `.` and SQL would read it as a number (`s.1st`) or a
            // literal (`s.null`) instead of a field.
            let needs_quoting = field.chars().any(|c| !c.is_alphanumeric() && c != '_')
                || (index > 0
                    && (field.starts_with(|c: char| c.is_ascii_digit())
                        || ["null", "true", "false"]
                            .iter()
                            .any(|keyword| field.eq_ignore_ascii_case(keyword))));
            if needs_quoting {
                // Escape backticks by doubling them (PostgreSQL style)
                let escaped = field.replace('`', "``");
                format!("`{}`", escaped)
            } else {
                field.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(".")
}

/// Like [`format_field_path`], but quotes a segment only when strictly required
/// for the result to round-trip back through [`parse_field_path`].
///
/// `parse_field_path` only treats `.` (segment separator) and `` ` `` (quote)
/// specially, so those are the only characters that force quoting here. Notably
/// a hyphen does NOT force quoting (`my-col` stays `my-col`), unlike
/// `format_field_path` which quotes any non-identifier character for
/// SQL-expression safety. Use this for human-readable, round-trippable paths
/// (e.g. column names in index metadata); use `format_field_path` when the
/// result will be embedded in a SQL expression.
///
/// ```
/// use lance_core::datatypes::{format_field_path_minimal, parse_field_path};
///
/// // Plain identifiers and hyphenated names are left bare.
/// assert_eq!(format_field_path_minimal(&["parent", "my-col"]), "parent.my-col");
/// // A `.` in a segment forces quoting.
/// assert_eq!(format_field_path_minimal(&["parent", "child.x"]), "parent.`child.x`");
/// // Embedded backticks are escaped by doubling them.
/// assert_eq!(format_field_path_minimal(&["child`x"]), "`child``x`");
///
/// // Whatever it produces round-trips back through `parse_field_path`.
/// for segments in [vec!["parent", "my-col"], vec!["parent", "child.x"], vec!["child`x"]] {
///     let path = format_field_path_minimal(&segments);
///     assert_eq!(parse_field_path(&path).unwrap(), segments);
/// }
/// ```
pub fn format_field_path_minimal(fields: &[&str]) -> String {
    fields
        .iter()
        .map(|field| {
            let needs_quoting = field.contains('.') || field.contains('`');
            if needs_quoting {
                // Escape embedded backticks by doubling them, matching parse_field_path.
                let escaped = field.replace('`', "``");
                format!("`{}`", escaped)
            } else {
                field.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(".")
}

/// Escape a field path for project
///
/// Parses the field path and formats it for SQL usage.
/// Always quotes all segments with backticks to prevent special characters.
///
/// For example:
/// - "parent.child" -> “`parent`.`child`”
/// - "parent.`child.with.dot`" -> “`parent`.`child.with.dot`”
pub fn escape_field_path_for_project(name: &str) -> String {
    if name == WILDCARD {
        return name.to_string();
    }
    let segments = parse_field_path(name).unwrap_or_else(|_| vec![name.to_string()]);
    segments
        .iter()
        .map(|s| {
            let escaped = s.replace('`', "``");
            format!("`{}`", escaped)
        })
        .collect::<Vec<_>>()
        .join(".")
}

#[cfg(test)]
mod tests {
    use crate::datatypes::field::LANCE_FIELD_ID_KEY;
    use crate::datatypes::{BLOB_V2_LOGICAL_FIELDS, BLOB_V2_LOGICAL_MINIMAL_FIELDS};
    use arrow_schema::{DataType as ArrowDataType, Fields as ArrowFields};
    use rstest::rstest;
    use std::{collections::HashMap, sync::Arc};

    use super::*;

    #[rstest::rstest]
    fn test_blob_v2_descriptor_subfield_projection(
        #[values("kind", "position", "size", "blob_id", "blob_uri")] child: &str,
        #[values(false, true)] complete: bool,
        #[values(false, true)] nested: bool,
    ) {
        let blob = ArrowField::new(
            if nested { "video.with.dot" } else { "video" },
            DataType::Struct(if complete {
                BLOB_V2_LOGICAL_FIELDS.clone()
            } else {
                BLOB_V2_LOGICAL_MINIMAL_FIELDS.clone()
            }),
            true,
        )
        .with_metadata(HashMap::from([(
            "ARROW:extension:name".to_string(),
            "lance.blob.v2".to_string(),
        )]));
        let (field, path) = if nested {
            (
                ArrowField::new("parent", DataType::Struct(vec![blob].into()), true),
                "parent.`video.with.dot`",
            )
        } else {
            (blob, "video")
        };
        let schema = Arc::new(Schema::try_from(&ArrowSchema::new(vec![field])).unwrap());
        let expected = Projection::empty(schema.clone())
            .union_column(path, OnMissing::Error)
            .unwrap();
        let actual = Projection::empty(schema.clone())
            .union_column(format!("{path}.{child}"), OnMissing::Error)
            .unwrap();
        assert_eq!(actual.to_arrow_schema(), expected.to_arrow_schema());
        assert!(actual.field_ids.iter().all(|id| id.get() >= 0));

        for missing in [format!("{path}.missing"), format!("{path}.{child}.missing")] {
            let error = Projection::empty(schema.clone())
                .union_column(&missing, OnMissing::Error)
                .unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains(&missing));
            assert!(
                Projection::empty(schema.clone())
                    .union_column(&missing, OnMissing::Ignore)
                    .unwrap()
                    .field_ids
                    .is_empty()
            );
        }
    }

    /// The planner writes a map lookup such as `m['k']` as the path `m.k`, so
    /// the rest of a path past a map field is a key, and the whole map is
    /// selected, both by a projection and by `Schema::project`.
    #[rstest::rstest]
    #[case::top_level("m", "m.k")]
    #[case::past_key("m", "m.k.x")]
    #[case::in_struct("s.m", "s.m.k")]
    #[case::key_named_like_entries("ms", "ms.entries.x")]
    #[case::key_named_like_entries_in_struct("s.ms", "s.ms.entries.x")]
    // `ms['entries'].x` on a value with field `x`, and `m['entries'].key`,
    // spell real paths through the map but are lookups all the same.
    #[case::key_spells_value_child("ms", "ms.entries.value.x")]
    #[case::key_spells_map_key("m", "m.entries.key")]
    #[case::key_spells_map_key_in_struct("s.ms", "s.ms.entries.key")]
    fn test_map_key_path_projects_map(#[case] map_path: &str, #[case] key_path: &str) {
        let entries = ArrowField::new(
            "entries",
            DataType::Struct(ArrowFields::from(vec![
                ArrowField::new("key", DataType::Utf8, false),
                ArrowField::new("value", DataType::Int32, true),
            ])),
            false,
        );
        let map = ArrowField::new("m", DataType::Map(Arc::new(entries), false), true);
        // A map whose value is a struct, so `ms.entries.x` is the lookup
        // `ms['entries'].x` and not a field.
        let struct_entries = ArrowField::new(
            "entries",
            DataType::Struct(ArrowFields::from(vec![
                ArrowField::new("key", DataType::Utf8, false),
                ArrowField::new(
                    "value",
                    DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                        "x",
                        DataType::Int32,
                        true,
                    )])),
                    true,
                ),
            ])),
            false,
        );
        let struct_map =
            ArrowField::new("ms", DataType::Map(Arc::new(struct_entries), false), true);
        let schema = ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            map.clone(),
            struct_map.clone(),
            ArrowField::new(
                "s",
                DataType::Struct(ArrowFields::from(vec![map, struct_map])),
                true,
            ),
        ]);
        let schema = Arc::new(Schema::try_from(&schema).unwrap());

        let expected = Projection::empty(schema.clone())
            .union_column(map_path, OnMissing::Error)
            .unwrap();
        let actual = Projection::empty(schema.clone())
            .union_column(key_path, OnMissing::Error)
            .unwrap();
        assert_eq!(actual.to_arrow_schema(), expected.to_arrow_schema());
        assert_eq!(
            schema.project(&[key_path]).unwrap(),
            schema.project(&[map_path]).unwrap()
        );

        // Selecting by id still names only the field: dropping a map child
        // uses it.
        let key_id = schema.field(&format!("{map_path}.entries.key")).unwrap().id;
        let key = schema.project_by_ids(&[key_id], true);
        assert!(key.field(&format!("{map_path}.entries.key")).is_some());
        assert!(key.field(&format!("{map_path}.entries.value")).is_none());

        // A path past a struct field still has to name a field.
        let missing = format!("s.missing.{}", key_path);
        assert!(
            Projection::empty(schema)
                .union_column(&missing, OnMissing::Error)
                .is_err()
        );
    }

    #[rstest::rstest]
    #[case::last_id(i32::MAX - 1, 1, true)]
    #[case::last_two_ids(i32::MAX - 2, 2, true)]
    #[case::exhausted_mid_allocation(i32::MAX - 1, 2, false)]
    #[case::exhausted_before_allocation(i32::MAX, 1, false)]
    #[case::no_allocation_needed(i32::MAX, 0, true)]
    fn checked_field_id_allocation_bounds(
        #[case] max_existing_id: i32,
        #[case] field_count: usize,
        #[case] succeeds: bool,
        #[values(false, true)] reassign: bool,
    ) {
        let arrow_schema = ArrowSchema::new(
            (0..field_count)
                .map(|i| ArrowField::new(format!("field_{i}"), ArrowDataType::Int32, false))
                .collect::<Vec<_>>(),
        );
        let mut schema = Schema::try_from(&arrow_schema).unwrap();
        let result = if reassign {
            schema.try_reassign_field_ids(Some(FieldId::from(max_existing_id)))
        } else {
            schema.reset_id();
            schema.try_set_field_id(Some(FieldId::from(max_existing_id)))
        };
        if succeeds {
            result.unwrap();
            for (i, field) in schema.fields.iter().enumerate() {
                assert_eq!(
                    i64::from(field.id.get()),
                    i64::from(max_existing_id) + 1 + i as i64
                );
            }
            // An exhausted ID space must still allow schemas with all IDs assigned.
            schema
                .try_set_field_id(Some(FieldId::from(i32::MAX)))
                .unwrap();
        } else {
            let err = result.unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
            assert!(err.to_string().contains("IDs are exhausted"), "{err}");
        }
    }

    #[test]
    #[should_panic(expected = "field ID space is exhausted")]
    fn test_set_field_id_panics_when_id_space_is_exhausted() {
        let arrow_schema = ArrowSchema::new(vec![ArrowField::new(
            "field_0",
            ArrowDataType::Int32,
            false,
        )]);
        let mut schema = Schema::try_from(&arrow_schema).unwrap();
        schema.reset_id();
        schema.set_field_id(Some(FieldId::from(i32::MAX)));
    }

    #[test]
    fn test_resolve_with_quoted_fields() {
        // Create a schema with fields containing dots
        let field_with_dots = Field::try_from(&ArrowField::new(
            "simple.name.with.dot",
            ArrowDataType::Int32,
            false,
        ))
        .unwrap();
        let normal_field =
            Field::try_from(&ArrowField::new("normal", ArrowDataType::Int32, false)).unwrap();
        let nested_field = Field::try_from(&ArrowField::new(
            "parent",
            ArrowDataType::Struct(ArrowFields::from(vec![
                ArrowField::new("child.with.dot", ArrowDataType::Int32, false),
                ArrowField::new("normal_child", ArrowDataType::Int32, false),
            ])),
            false,
        ))
        .unwrap();

        let schema = Schema {
            fields: vec![field_with_dots, normal_field, nested_field],
            metadata: HashMap::new(),
        };

        // Test 1: Resolving a field with dots using quotes
        let resolved = schema.resolve("`simple.name.with.dot`");
        assert!(resolved.is_some());
        let fields = resolved.unwrap();
        assert_eq!(fields.len(), 1);
        assert_eq!(fields[0].name, "simple.name.with.dot");

        // Test 2: Resolving a normal field
        let resolved = schema.resolve("normal");
        assert!(resolved.is_some());
        let fields = resolved.unwrap();
        assert_eq!(fields.len(), 1);
        assert_eq!(fields[0].name, "normal");

        // Test 3: Resolving a nested field with dots
        let resolved = schema.resolve("parent.`child.with.dot`");
        assert!(resolved.is_some());
        let fields = resolved.unwrap();
        assert_eq!(fields.len(), 2);
        assert_eq!(fields[0].name, "parent");
        assert_eq!(fields[1].name, "child.with.dot");

        // Test 4: Resolving a normal nested field
        let resolved = schema.resolve("parent.normal_child");
        assert!(resolved.is_some());
        let fields = resolved.unwrap();
        assert_eq!(fields.len(), 2);
        assert_eq!(fields[0].name, "parent");
        assert_eq!(fields[1].name, "normal_child");

        // Test 5: Non-existent field should return None
        let resolved = schema.resolve("\"non.existent\"");
        assert!(resolved.is_none());

        // Test 6: Schema::field should work the same way
        let field = schema.field("`simple.name.with.dot`");
        assert!(field.is_some());
        assert_eq!(field.unwrap().name, "simple.name.with.dot");

        let field = schema.field("parent.`child.with.dot`");
        assert!(field.is_some());
        assert_eq!(field.unwrap().name, "child.with.dot");

        let field = schema.field("parent.normal_child");
        assert!(field.is_some());
        assert_eq!(field.unwrap().name, "normal_child");
    }

    #[test]
    fn test_field_path_parsing() {
        // Simple paths without quotes
        assert_eq!(
            parse_field_path("a.b.c").unwrap(),
            vec!["a".to_string(), "b".to_string(), "c".to_string()]
        );

        // Single quoted field with dots
        assert_eq!(
            parse_field_path("`simple.name.with.dot`").unwrap(),
            vec!["simple.name.with.dot".to_string()]
        );

        // Path with quoted field containing dots
        assert_eq!(
            parse_field_path("parent.`child.with.dot`.normal").unwrap(),
            vec![
                "parent".to_string(),
                "child.with.dot".to_string(),
                "normal".to_string()
            ]
        );

        // Quoted field at the beginning
        assert_eq!(
            parse_field_path("`field.with.dot`.child").unwrap(),
            vec!["field.with.dot".to_string(), "child".to_string()]
        );

        // Simple field
        assert_eq!(
            parse_field_path("simple").unwrap(),
            vec!["simple".to_string()]
        );

        assert_eq!(
            parse_field_path("tags[*]").unwrap(),
            vec!["tags[*]".to_string()]
        );

        // Quoted field at the end
        assert_eq!(
            parse_field_path("parent.`field.with.dot`").unwrap(),
            vec!["parent".to_string(), "field.with.dot".to_string()]
        );

        // Field with escaped backticks (PostgreSQL style - double backticks)
        assert_eq!(
            parse_field_path("parent.`field``with``backticks`").unwrap(),
            vec!["parent".to_string(), "field`with`backticks".to_string()]
        );

        // Invalid: unclosed quote
        assert!(parse_field_path("parent.`unclosed").is_err());

        // Invalid: quote in middle of unquoted field
        assert!(parse_field_path("par`ent.child").is_err());

        // Invalid: empty field name
        assert!(parse_field_path("parent..child").is_err());

        // Invalid: trailing dot
        assert!(parse_field_path("parent.").is_err());

        // Test formatting
        assert_eq!(
            format_field_path(&["parent", "child.with.dot", "normal"]),
            "parent.`child.with.dot`.normal"
        );

        assert_eq!(
            format_field_path(&["field`with`backticks"]),
            "`field``with``backticks`"
        );

        // After a `.`, SQL reads a name starting with a digit as a number and
        // a literal keyword as a value.
        assert_eq!(format_field_path(&["parent", "1st"]), "parent.`1st`");
        assert_eq!(format_field_path(&["s", "null"]), "s.`null`");
        assert_eq!(format_field_path(&["s", "TRUE"]), "s.`TRUE`");
        assert_eq!(format_field_path(&["x1", "_1"]), "x1._1");
        assert_eq!(format_field_path(&["s", "nullable"]), "s.nullable");
        // A top-level name is resolved as a column and stays bare.
        assert_eq!(format_field_path(&["1st"]), "1st");
    }

    #[test]
    fn test_validate_top_level_names_without_field_id_lookup() {
        let mut first = Field::new_arrow("first", DataType::Int32, false).unwrap();
        first.id = FieldId::from(0);
        let mut second = Field::new_arrow("second", DataType::Int32, false).unwrap();
        second.id = FieldId::from(0);
        let schema = Schema {
            fields: vec![first, second],
            metadata: HashMap::new(),
        };

        let error = schema.validate().unwrap_err();
        assert!(matches!(&error, Error::Schema { .. }));
        assert!(error.to_string().contains("Duplicate field id 0"));
    }

    #[rstest]
    #[case::direct(false)]
    #[case::deeply_nested(true)]
    fn test_validate_rejects_duplicate_sibling_names(#[case] is_nested: bool) {
        let duplicate_children = DataType::Struct(ArrowFields::from(vec![
            ArrowField::new("x", DataType::Int32, false),
            ArrowField::new("x", DataType::Int64, false),
        ]));
        let data_type = if is_nested {
            DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                "inner",
                duplicate_children,
                false,
            )]))
        } else {
            duplicate_children
        };
        let arrow = ArrowSchema::new(vec![ArrowField::new("outer", data_type, false)]);
        let error = Schema::try_from(&arrow).unwrap_err();
        assert!(matches!(&error, Error::Schema { .. }));
        assert!(error.to_string().contains("Duplicate field name \"x\""));

        let valid = ArrowSchema::new(vec![
            ArrowField::new(
                "left",
                DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                    "x",
                    DataType::Int32,
                    false,
                )])),
                false,
            ),
            ArrowField::new(
                "right",
                DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                    "x",
                    DataType::Int64,
                    false,
                )])),
                false,
            ),
        ]);
        assert!(Schema::try_from(&valid).is_ok());
    }

    #[rstest]
    #[case::row_id(ROW_ID)]
    #[case::row_address(ROW_ADDR)]
    #[case::row_offset(ROW_OFFSET)]
    #[case::last_updated(ROW_LAST_UPDATED_AT_VERSION)]
    #[case::created(ROW_CREATED_AT_VERSION)]
    fn test_validate_writable_rejects_system_names_only_at_root(
        #[case] name: &str,
        #[values(false, true)] is_nested: bool,
    ) {
        let field = ArrowField::new(name, DataType::UInt64, false);
        let arrow = if is_nested {
            ArrowSchema::new(vec![ArrowField::new(
                "outer",
                DataType::Struct(ArrowFields::from(vec![field])),
                false,
            )])
        } else {
            ArrowSchema::new(vec![field])
        };
        let schema = Schema::try_from(&arrow).unwrap();
        schema.validate().unwrap();
        if is_nested {
            schema.validate_writable().unwrap();
            return;
        }
        let error = schema.validate_writable().unwrap_err();
        assert!(matches!(&error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(&format!("path '{name}'")));
        assert!(error.to_string().contains("reserved name"));
    }

    #[test]
    fn test_validate_writable_rejects_empty_top_level_name() {
        let arrow = ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("", DataType::Int32, false),
        ]);
        let schema = Schema::try_from(&arrow).unwrap();
        let error = schema.validate_writable().unwrap_err();
        assert!(matches!(&error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("index 1"), "{error}");
        assert!(error.to_string().contains("empty name"), "{error}");
    }

    #[test]
    fn test_validate_admits_row_lineage_ids_only_at_top_level() {
        let uint64_field = |name: &str, id: FieldId| {
            let mut field = Field::new_arrow(name, DataType::UInt64, false).unwrap();
            field.id = id;
            field
        };
        let mut key = Field::new_arrow("i", DataType::Int32, false).unwrap();
        key.id = FieldId::from(0);

        // A hidden lineage column: top-level, under its own name's reserved id.
        let schema = Schema {
            fields: vec![key.clone(), uint64_field(ROW_ID, crate::ROW_ID_FIELD_ID)],
            metadata: HashMap::new(),
        };
        schema.validate().unwrap();

        // Another lineage column's id does not belong to this name.
        let schema = Schema {
            fields: vec![
                key.clone(),
                uint64_field(ROW_ID, crate::ROW_CREATED_AT_VERSION_FIELD_ID),
            ],
            metadata: HashMap::new(),
        };
        let error = schema.validate().unwrap_err();
        assert!(matches!(error, Error::Schema { .. }), "{error}");
        assert!(error.to_string().contains("negative id"), "{error}");

        // A data file stores lineage columns only at the top level.
        let mut parent = Field::new_arrow(
            "s",
            DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                ROW_CREATED_AT_VERSION,
                DataType::UInt64,
                false,
            )])),
            true,
        )
        .unwrap();
        parent.id = FieldId::from(1);
        parent.children[0].id = crate::ROW_CREATED_AT_VERSION_FIELD_ID;
        let schema = Schema {
            fields: vec![key, parent],
            metadata: HashMap::new(),
        };
        let error = schema.validate().unwrap_err();
        assert!(matches!(error, Error::Schema { .. }), "{error}");
        assert!(error.to_string().contains("negative id"), "{error}");
    }

    #[test]
    fn test_resolve_quoted_fields() {
        // Test that top-level fields with dots are rejected during validation
        let arrow_schema_with_dots = ArrowSchema::new(vec![ArrowField::new(
            "field.with.dots",
            DataType::Int32,
            false,
        )]);

        // Schema creation should fail due to validation
        let schema_result = Schema::try_from(&arrow_schema_with_dots);
        assert!(schema_result.is_err());
        let err = schema_result.unwrap_err();
        assert!(
            err.to_string()
                .contains("Top level field field.with.dots cannot contain `.`")
        );

        // Test that nested fields with dots are allowed
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("regular_field", DataType::Int32, false),
            ArrowField::new(
                "parent",
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("child.with.dot", DataType::Utf8, true),
                    ArrowField::new("normal_child", DataType::Int32, false),
                ])),
                false,
            ),
        ]);

        let schema = Schema::try_from(&arrow_schema).unwrap();

        // Test resolving regular field
        let resolved = schema.resolve("regular_field");
        assert!(resolved.is_some());
        let fields = resolved.unwrap();
        assert_eq!(fields.len(), 1);
        assert_eq!(fields[0].name, "regular_field");

        // Test resolving nested field with dots using quotes
        let resolved = schema.resolve("parent.`child.with.dot`");
        assert!(resolved.is_some());
        let fields = resolved.unwrap();
        assert_eq!(fields.len(), 2);
        assert_eq!(fields[0].name, "parent");
        assert_eq!(fields[1].name, "child.with.dot");

        // Test resolving normal nested field
        let resolved = schema.resolve("parent.normal_child");
        assert!(resolved.is_some());
        let fields = resolved.unwrap();
        assert_eq!(fields.len(), 2);
        assert_eq!(fields[0].name, "parent");
        assert_eq!(fields[1].name, "normal_child");
    }

    use arrow_schema::DataType;

    #[test]
    fn test_schema_projection() {
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new(
                "b",
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("f1", DataType::Utf8, true),
                    ArrowField::new("f2", DataType::Boolean, false),
                    ArrowField::new("f3", DataType::Float32, false),
                ])),
                true,
            ),
            ArrowField::new("c", DataType::Float64, false),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        let projected = schema.project(&["b.f1", "b.f3", "c"]).unwrap();

        let expected_arrow_schema = ArrowSchema::new(vec![
            ArrowField::new(
                "b",
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("f1", DataType::Utf8, true),
                    ArrowField::new("f3", DataType::Float32, false),
                ])),
                true,
            ),
            ArrowField::new("c", DataType::Float64, false),
        ]);
        assert_eq!(ArrowSchema::from(&projected), expected_arrow_schema);
    }

    #[test]
    fn test_schema_projection_preserving_system_columns() {
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new(
                "b",
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("f1", DataType::Utf8, true),
                    ArrowField::new("f2", DataType::Boolean, false),
                    ArrowField::new("f3", DataType::Float32, false),
                ])),
                true,
            ),
            ArrowField::new("c", DataType::Float64, false),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        let projected = schema
            .project_preserve_system_columns(&["b.f1", "b.f3", "_rowid", "c"])
            .unwrap();

        let expected_arrow_schema = ArrowSchema::new(vec![
            ArrowField::new(
                "b",
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("f1", DataType::Utf8, true),
                    ArrowField::new("f3", DataType::Float32, false),
                ])),
                true,
            ),
            ArrowField::new("_rowid", DataType::UInt64, true),
            ArrowField::new("c", DataType::Float64, false),
        ]);
        assert_eq!(ArrowSchema::from(&projected), expected_arrow_schema);

        // A missing nested field is an error, wherever the path stops resolving
        // and whether or not another path under the same column comes first.
        for missing in ["b.nope", "c.nope", "b.f1.nope", "nope", "_rowid.x"] {
            for columns in [["a", missing], ["b.f1", missing]] {
                let err = schema
                    .project_preserve_system_columns(&columns)
                    .unwrap_err();
                assert!(matches!(err, Error::FieldNotFound { .. }), "{err:?}");
                assert!(err.to_string().contains(missing), "{err}");
            }
        }

        // A list whose projection would have no item is not merged.
        let list_schema = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            "l",
            DataType::List(Arc::new(ArrowField::new("item", DataType::Int32, true))),
            true,
        )]))
        .unwrap();
        for columns in [["l.item", "l.nope"], ["l.nope", "l.item"]] {
            let err = list_schema
                .project_preserve_system_columns(&columns)
                .unwrap_err();
            assert!(matches!(err, Error::FieldNotFound { .. }), "{err:?}");
        }
    }

    #[test]
    fn test_schema_project_by_ids() {
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new(
                "b",
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("f1", DataType::Utf8, true),
                    ArrowField::new("f2", DataType::Boolean, false),
                    ArrowField::new("f3", DataType::Float32, false),
                ])),
                true,
            ),
            ArrowField::new("c", DataType::Float64, false),
        ]);
        let mut schema = Schema::try_from(&arrow_schema).unwrap();
        schema.set_field_id(None);
        let projected = schema.project_by_ids(&[2, 4, 5].map(FieldId::from), true);

        let expected_arrow_schema = ArrowSchema::new(vec![
            ArrowField::new(
                "b",
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("f1", DataType::Utf8, true),
                    ArrowField::new("f3", DataType::Float32, false),
                ])),
                true,
            ),
            ArrowField::new("c", DataType::Float64, false),
        ]);
        assert_eq!(ArrowSchema::from(&projected), expected_arrow_schema);

        let projected = schema.project_by_ids(&[FieldId::from(2)], true);
        let expected_arrow_schema = ArrowSchema::new(vec![ArrowField::new(
            "b",
            DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                "f1",
                DataType::Utf8,
                true,
            )])),
            true,
        )]);
        assert_eq!(ArrowSchema::from(&projected), expected_arrow_schema);

        let projected = schema.project_by_ids(&[FieldId::from(1)], true);
        let expected_arrow_schema = ArrowSchema::new(vec![ArrowField::new(
            "b",
            DataType::Struct(ArrowFields::from(vec![
                ArrowField::new("f1", DataType::Utf8, true),
                ArrowField::new("f2", DataType::Boolean, false),
                ArrowField::new("f3", DataType::Float32, false),
            ])),
            true,
        )]);
        assert_eq!(ArrowSchema::from(&projected), expected_arrow_schema);

        let projected = schema.project_by_ids(&[1, 2].map(FieldId::from), false);
        let expected_arrow_schema = ArrowSchema::new(vec![ArrowField::new(
            "b",
            DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                "f1",
                DataType::Utf8,
                true,
            )])),
            true,
        )]);
        assert_eq!(ArrowSchema::from(&projected), expected_arrow_schema);
    }

    #[test]
    fn test_schema_project_by_schema() {
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new(
                "b",
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("f1", DataType::Utf8, true),
                    ArrowField::new("f2", DataType::Boolean, false),
                    ArrowField::new("f3", DataType::Float32, false),
                ])),
                true,
            ),
            ArrowField::new("c", DataType::Float64, false),
            ArrowField::new("s", DataType::Utf8, false),
            ArrowField::new(
                "l",
                DataType::List(Arc::new(ArrowField::new("le", DataType::Int32, false))),
                false,
            ),
            ArrowField::new(
                "fixed_l",
                DataType::List(Arc::new(ArrowField::new("elem", DataType::Float32, false))),
                false,
            ),
            ArrowField::new(
                "d",
                DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Utf8)),
                false,
            ),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();

        let projection = ArrowSchema::new(vec![
            ArrowField::new(
                "b",
                DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                    "f1",
                    DataType::Utf8,
                    true,
                )])),
                true,
            ),
            ArrowField::new("s", DataType::Utf8, false),
            ArrowField::new(
                "l",
                DataType::List(Arc::new(ArrowField::new("le", DataType::Int32, false))),
                false,
            ),
            ArrowField::new(
                "fixed_l",
                DataType::List(Arc::new(ArrowField::new("elem", DataType::Float32, false))),
                false,
            ),
            ArrowField::new(
                "d",
                DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Utf8)),
                false,
            ),
        ]);
        let projected = schema
            .project_by_schema(&projection, OnMissing::Error, OnTypeMismatch::TakeSelf)
            .unwrap();

        assert_eq!(ArrowSchema::from(&projected), projection);
    }

    #[test]
    fn test_get_nested_field() {
        let arrow_schema = ArrowSchema::new(vec![ArrowField::new(
            "b",
            DataType::Struct(ArrowFields::from(vec![
                ArrowField::new("f1", DataType::Utf8, true),
                ArrowField::new("f2", DataType::Boolean, false),
                ArrowField::new("f3", DataType::Float32, false),
            ])),
            true,
        )]);
        let schema = Schema::try_from(&arrow_schema).unwrap();

        let field = schema.field("b.f2").unwrap();
        assert_eq!(field.data_type(), DataType::Boolean);
    }

    #[test]
    fn test_exclude_fields() {
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new(
                "b",
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("f1", DataType::Utf8, true),
                    ArrowField::new("f2", DataType::Boolean, false),
                    ArrowField::new("f3", DataType::Float32, false),
                ])),
                true,
            ),
            ArrowField::new("c", DataType::Float64, false),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();

        let projection = schema.project(&["a", "b.f2", "b.f3"]).unwrap();
        let excluded = schema.exclude(&projection).unwrap();

        let expected_arrow_schema = ArrowSchema::new(vec![
            ArrowField::new(
                "b",
                DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                    "f1",
                    DataType::Utf8,
                    true,
                )])),
                true,
            ),
            ArrowField::new("c", DataType::Float64, false),
        ]);
        assert_eq!(ArrowSchema::from(&excluded), expected_arrow_schema);
    }

    #[test]
    fn test_project_scanned_and_indexed_lookups_agree() {
        let struct_children = ArrowFields::from(vec![
            ArrowField::new("a", DataType::Int32, true),
            ArrowField::new("b", DataType::Int32, true),
            ArrowField::new("c", DataType::Int32, true),
        ]);
        let mut fields: Vec<ArrowField> = (0..MIN_COLUMNS_FOR_NAME_INDEX)
            .map(|i| ArrowField::new(format!("c{i}"), DataType::Int32, true))
            .collect();
        fields.push(ArrowField::new(
            "s",
            DataType::Struct(struct_children.clone()),
            true,
        ));
        fields.push(ArrowField::new("a`b", DataType::Int32, true));
        let schema = Schema::try_from(&ArrowSchema::new(fields.clone())).unwrap();
        let merged_s = ArrowField::new(
            "s",
            DataType::Struct(ArrowFields::from(vec![
                struct_children[2].as_ref().clone(),
                struct_children[0].as_ref().clone(),
            ])),
            true,
        );

        // A repeated column and sibling sub-paths each merge into the
        // candidate created by their first occurrence.
        let repeats = ["s.c", "c1", "s.a", "c1"];
        assert!(repeats.len() < MIN_COLUMNS_FOR_NAME_INDEX);
        let scanned = schema.project(&repeats).unwrap();
        assert_eq!(
            ArrowSchema::from(&scanned),
            ArrowSchema::new(vec![merged_s.clone(), fields[1].clone()])
        );

        let mut wide: Vec<String> = (0..MIN_COLUMNS_FOR_NAME_INDEX)
            .map(|i| format!("c{i}"))
            .collect();
        wide.extend(repeats.iter().map(|c| c.to_string()));
        let indexed = schema.project(&wide).unwrap();
        let mut expected = fields[..MIN_COLUMNS_FOR_NAME_INDEX].to_vec();
        expected.push(merged_s);
        assert_eq!(ArrowSchema::from(&indexed), ArrowSchema::new(expected));

        // A quoted first segment names a top-level field literally: `a``b`
        // finds the field named a`b, and `s.a` is not re-split into the
        // nested path s.a.
        let quoted = fields.last().unwrap().clone();
        let scanned = schema.project(&["`a``b`"]).unwrap();
        assert_eq!(
            ArrowSchema::from(&scanned),
            ArrowSchema::new(vec![quoted.clone()])
        );
        let indexed = schema
            .project(&["`a``b`"; MIN_COLUMNS_FOR_NAME_INDEX])
            .unwrap();
        assert_eq!(ArrowSchema::from(&indexed), ArrowSchema::new(vec![quoted]));

        let err = schema.project(&["`s.a`"]).unwrap_err();
        assert!(matches!(err, Error::FieldNotFound { .. }), "{err}");
        wide.push("`s.a`".to_string());
        let err = schema.project(&wide).unwrap_err();
        assert!(matches!(err, Error::FieldNotFound { .. }), "{err}");
    }

    #[test]
    fn projection_intersection_retains_only_shared_paths() {
        let group = ArrowField::new_struct(
            "group",
            vec![
                ArrowField::new("a", DataType::Utf8, true),
                ArrowField::new("b", DataType::Utf8, true),
                ArrowField::new("c", DataType::Utf8, true),
            ],
            true,
        );
        let schema = ArrowSchema::new(vec![ArrowField::new_struct("s", vec![group], true)]);
        let schema = Arc::new(Schema::try_from(&schema).unwrap());
        let project = |cols: &[&str]| {
            Projection::empty(schema.clone())
                .union_columns(cols, OnMissing::Error)
                .unwrap()
        };

        let left = project(&["s.group.a", "s.group.b"]).with_row_id();
        let disjoint = left.clone().intersect(&project(&["s.group.c"]));
        assert!(disjoint.is_empty());
        let right = project(&["s.group.b", "s.group.c"]).with_row_id();
        let common = left.intersect(&right);
        assert!(common.with_row_id);
        assert_eq!(common.field_ids, project(&["s.group.b"]).field_ids);
    }

    #[rstest]
    #[case::plain("plain")]
    #[case::embedded_backtick("a`b")]
    #[case::quoted_name("`a`")]
    fn test_project_by_schema_preserves_literal_names(#[case] name: &str) {
        // Keep a sibling that would match if the literal name "`a`" were unquoted.
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new(name, DataType::Int32, false),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        schema.validate_writable().unwrap();

        // These names work through path-based APIs when properly escaped.
        let path = format_field_path(&[name]);
        assert_eq!(schema.field(&path).unwrap().name, name);
        assert_eq!(schema.project(&[path]).unwrap().fields[0].name, name);

        let actual = schema
            .project_by_schema(&arrow_schema, OnMissing::Error, OnTypeMismatch::Error)
            .unwrap();

        assert_eq!(ArrowSchema::from(&actual), arrow_schema);
    }

    #[test]
    fn test_projection_from_schema_preserves_literal_names() {
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int64, false),
            ArrowField::new("`a`", DataType::Int32, false),
            ArrowField::new("a`b", DataType::Utf8, false),
            ArrowField::new("`_rowaddr`", DataType::Int32, false),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        let projection = Projection::from_schema(Arc::new(schema.clone()), &schema).unwrap();
        assert_eq!(projection.to_arrow_schema(), arrow_schema);
        assert!(!projection.with_row_addr);
    }

    #[rstest]
    #[case::plain("plain")]
    #[case::embedded_backtick("a`b")]
    #[case::quoted_name("`a`")]
    #[case::unclosed_backtick("`a")]
    fn test_merge_preserves_literal_names(#[case] name: &str) {
        let left_arrow = ArrowSchema::new(vec![ArrowField::new(
            name,
            DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                "x",
                DataType::Int32,
                true,
            )])),
            true,
        )]);
        let right_arrow = ArrowSchema::new(vec![
            ArrowField::new(
                name,
                DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                    "y",
                    DataType::Int32,
                    true,
                )])),
                true,
            ),
            // Unrelated top-level column that would collide if "`a`" were unquoted.
            ArrowField::new("a", DataType::Utf8, true),
        ]);
        let left = Schema::try_from(&left_arrow).unwrap();
        let right = Schema::try_from(&right_arrow).unwrap();
        left.validate_writable().unwrap();
        right.validate_writable().unwrap();
        let merged = left.merge(&right).unwrap();
        let target = merged.fields.iter().find(|f| f.name == name).unwrap();
        let child_names: Vec<&str> = target.children.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(child_names, vec!["x", "y"]);
        assert!(merged.fields.iter().any(|f| f.name == "a"));

        // Merging incompatible types on the same literal column name must fail.
        let int_schema = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            name,
            DataType::Int32,
            true,
        )]))
        .unwrap();
        let str_schema = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            name,
            DataType::Utf8,
            true,
        )]))
        .unwrap();
        assert!(int_schema.merge(&str_schema).is_err());

        // Merging disjoint literal column `name` (Int32) and "a" (Utf8) must keep both.
        let plain_str = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            "a",
            DataType::Utf8,
            true,
        )]))
        .unwrap();
        let disjoint = int_schema.merge(&plain_str).unwrap();
        let names: Vec<&str> = disjoint.fields.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, vec![name, "a"]);
    }

    #[rstest]
    #[case::plain("plain")]
    #[case::embedded_backtick("a`b")]
    #[case::quoted_name("`a`")]
    #[case::unclosed_backtick("`a")]
    fn test_exclude_preserves_literal_names(#[case] name: &str) {
        // Primitive column: excluding itself drops it; excluding unrelated "a" keeps it.
        let primitive_base = Schema::try_from(&ArrowSchema::new(vec![
            ArrowField::new(name, DataType::Int32, true),
            ArrowField::new("keep", DataType::Int32, true),
        ]))
        .unwrap();
        primitive_base.validate_writable().unwrap();

        let drop_primitive = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            name,
            DataType::Int32,
            true,
        )]))
        .unwrap();
        let excluded_primitive = primitive_base.exclude(&drop_primitive).unwrap();
        let remaining_primitive: Vec<&str> = excluded_primitive
            .fields
            .iter()
            .map(|f| f.name.as_str())
            .collect();
        assert_eq!(remaining_primitive, vec!["keep"]);

        let unrelated_primitive = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            "a",
            DataType::Int32,
            true,
        )]))
        .unwrap();
        let untouched_primitive = primitive_base.exclude(&unrelated_primitive).unwrap();
        let untouched_primitive_names: Vec<&str> = untouched_primitive
            .fields
            .iter()
            .map(|f| f.name.as_str())
            .collect();
        assert_eq!(untouched_primitive_names, vec![name, "keep"]);

        // Nested struct column: full drop, partial child drop, and non-collision with "a".
        let base = Schema::try_from(&ArrowSchema::new(vec![
            ArrowField::new(
                name,
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("x", DataType::Int32, true),
                    ArrowField::new("y", DataType::Int32, true),
                ])),
                true,
            ),
            ArrowField::new("keep", DataType::Int32, true),
        ]))
        .unwrap();
        base.validate_writable().unwrap();

        let drop_all = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            name,
            DataType::Struct(ArrowFields::from(vec![
                ArrowField::new("x", DataType::Int32, true),
                ArrowField::new("y", DataType::Int32, true),
            ])),
            true,
        )]))
        .unwrap();
        let excluded_all = base.exclude(&drop_all).unwrap();
        let remaining: Vec<&str> = excluded_all
            .fields
            .iter()
            .map(|f| f.name.as_str())
            .collect();
        assert_eq!(remaining, vec!["keep"]);

        let drop_child = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            name,
            DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                "y",
                DataType::Int32,
                true,
            )])),
            true,
        )]))
        .unwrap();
        let excluded_child = base.exclude(&drop_child).unwrap();
        let target = excluded_child
            .fields
            .iter()
            .find(|f| f.name == name)
            .unwrap();
        let children: Vec<&str> = target.children.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(children, vec!["x"]);

        let unrelated_struct = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            "a",
            DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                "y",
                DataType::Int32,
                true,
            )])),
            true,
        )]))
        .unwrap();
        let untouched = base.exclude(&unrelated_struct).unwrap();
        let untouched_target = untouched.fields.iter().find(|f| f.name == name).unwrap();
        let untouched_children: Vec<&str> = untouched_target
            .children
            .iter()
            .map(|c| c.name.as_str())
            .collect();
        assert_eq!(untouched_children, vec!["x", "y"]);
    }

    #[rstest]
    #[case::plain("plain")]
    #[case::backtick("a`b")]
    #[case::quoted_name("`a`")]
    fn test_intersection(#[case] name: &str) {
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int64, false),
            ArrowField::new(name, DataType::Int32, false),
            ArrowField::new(
                "b",
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("f1", DataType::Utf8, true),
                    ArrowField::new("f2", DataType::Boolean, false),
                    ArrowField::new("f3", DataType::Float32, false),
                ])),
                true,
            ),
            ArrowField::new("c", DataType::Float64, false),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        assert_eq!(schema.intersection(&schema).unwrap(), schema);
        assert_eq!(schema.intersection_ignore_types(&schema).unwrap(), schema);

        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new(
                "b",
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("f1", DataType::Utf8, true),
                    ArrowField::new("f2", DataType::Boolean, false),
                ])),
                true,
            ),
            ArrowField::new("c", DataType::Float64, false),
            ArrowField::new("d", DataType::Utf8, false),
        ]);
        let other = Schema::try_from(&arrow_schema).unwrap();

        let actual: ArrowSchema = (&schema.intersection(&other).unwrap()).into();

        let expected = ArrowSchema::new(vec![
            ArrowField::new(
                "b",
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("f1", DataType::Utf8, true),
                    ArrowField::new("f2", DataType::Boolean, false),
                ])),
                true,
            ),
            ArrowField::new("c", DataType::Float64, false),
        ]);
        assert_eq!(actual, expected);

        let schema_with_list_struct = ArrowSchema::new(vec![ArrowField::new(
            "struct_list",
            DataType::List(Arc::new(ArrowField::new(
                "item",
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("f1", DataType::Utf8, true),
                    ArrowField::new("f2", DataType::Boolean, false),
                ])),
                true,
            ))),
            true,
        )]);
        let schema_with_list_struct = Schema::try_from(&schema_with_list_struct).unwrap();

        let with_missing_field =
            schema_with_list_struct.project_by_ids(&[1, 3].map(FieldId::from), false);
        let intersection = schema_with_list_struct
            .intersection_ignore_types(&with_missing_field)
            .unwrap();
        assert_eq!(intersection, with_missing_field);
        let intersection = with_missing_field
            .intersection_ignore_types(&schema_with_list_struct)
            .unwrap();
        assert_eq!(intersection, with_missing_field);

        // LargeList must narrow its item children the same way List does.
        let schema_with_large_list_struct = ArrowSchema::new(vec![ArrowField::new(
            "struct_list",
            DataType::LargeList(Arc::new(ArrowField::new(
                "item",
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("f1", DataType::Utf8, true),
                    ArrowField::new("f2", DataType::Boolean, false),
                ])),
                true,
            ))),
            true,
        )]);
        let schema_with_large_list_struct =
            Schema::try_from(&schema_with_large_list_struct).unwrap();

        let with_missing_field =
            schema_with_large_list_struct.project_by_ids(&[1, 3].map(FieldId::from), false);
        let intersection = schema_with_large_list_struct
            .intersection_ignore_types(&with_missing_field)
            .unwrap();
        assert_eq!(intersection, with_missing_field);
        let intersection = with_missing_field
            .intersection_ignore_types(&schema_with_large_list_struct)
            .unwrap();
        assert_eq!(intersection, with_missing_field);
        // Strict mode must narrow as well: item child types are shared here,
        // so the recursion is not gated behind ignore_types.
        let intersection = schema_with_large_list_struct
            .intersection(&with_missing_field)
            .unwrap();
        assert_eq!(intersection, with_missing_field);
    }

    #[test]
    fn test_merge_schemas_and_assign_field_ids() {
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new(
                "b",
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("f1", DataType::Utf8, true),
                    ArrowField::new("f2", DataType::Boolean, false),
                    ArrowField::new("f3", DataType::Float32, false),
                ])),
                true,
            ),
            ArrowField::new("c", DataType::Float64, false),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();

        assert_eq!(schema.max_field_id(), Some(FieldId::from(5)));

        let to_merged_arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("d", DataType::Int32, false),
            ArrowField::new("e", DataType::Binary, false),
        ]);
        let to_merged = Schema::try_from(&to_merged_arrow_schema).unwrap();
        // It is already assigned with field ids.
        assert_eq!(to_merged.max_field_id(), Some(FieldId::from(1)));

        let mut merged = schema.merge(&to_merged).unwrap();
        assert_eq!(merged.max_field_id(), Some(FieldId::from(5)));

        let field = merged.field("d").unwrap();
        assert_eq!(field.id, FieldId::UNASSIGNED);
        let field = merged.field("e").unwrap();
        assert_eq!(field.id, FieldId::UNASSIGNED);

        // Need to explicitly assign field ids. Testing we can pass a larger
        // field id to set_field_id.
        merged.set_field_id(Some(FieldId::from(7)));
        let field = merged.field("d").unwrap();
        assert_eq!(field.id, FieldId::from(8));
        let field = merged.field("e").unwrap();
        assert_eq!(field.id, FieldId::from(9));
        assert_eq!(merged.max_field_id(), Some(FieldId::from(9)));
    }

    #[test]
    fn test_merge_schema_metadata_preserves_self_values() {
        let schema = Schema {
            metadata: HashMap::from([
                ("shared".to_string(), "left".to_string()),
                ("left_only".to_string(), "left".to_string()),
            ]),
            ..Default::default()
        };
        let other = Schema {
            metadata: HashMap::from([
                ("shared".to_string(), "right".to_string()),
                ("right_only".to_string(), "right".to_string()),
            ]),
            ..Default::default()
        };

        let merged = schema.merge(&other).unwrap();

        assert_eq!(
            merged.metadata,
            HashMap::from([
                ("shared".to_string(), "left".to_string()),
                ("left_only".to_string(), "left".to_string()),
                ("right_only".to_string(), "right".to_string()),
            ])
        );
    }

    fn with_field_id(field: ArrowField, id: i32) -> ArrowField {
        field.with_metadata(HashMap::from([(
            LANCE_FIELD_ID_KEY.to_string(),
            id.to_string(),
        )]))
    }

    #[test]
    fn test_new_table_keeps_supplied_field_ids() {
        let arrow_schema = ArrowSchema::new(vec![
            with_field_id(ArrowField::new("a", DataType::Int32, false), 0),
            with_field_id(
                ArrowField::new(
                    "s",
                    DataType::Struct(ArrowFields::from(vec![
                        with_field_id(ArrowField::new("x", DataType::Utf8, true), 7),
                        ArrowField::new("y", DataType::Utf8, true),
                    ])),
                    true,
                ),
                3,
            ),
            ArrowField::new("b", DataType::Int64, true),
        ]);
        let mut schema = Schema::try_from(&arrow_schema).unwrap();
        schema.try_assign_new_table_field_ids().unwrap();

        let ids: Vec<(&str, i32)> = schema
            .fields_pre_order()
            .map(|field| (field.name.as_str(), field.id.get()))
            .collect();
        assert_eq!(ids, vec![("a", 0), ("s", 3), ("x", 7), ("y", 8), ("b", 9)]);
    }

    #[rstest::rstest]
    #[case::at_the_limit(vec![NEW_TABLE_FIELD_ID_LIMIT])]
    #[case::filled_up_to_the_limit(vec![NEW_TABLE_FIELD_ID_LIMIT - 1, -1])]
    #[case::largest_possible(vec![i32::MAX])]
    #[case::shared(vec![1, 1])]
    fn test_new_table_rejects_unusable_field_ids(#[case] ids: Vec<i32>) {
        let fields: Vec<ArrowField> = (0..ids.len())
            .map(|i| ArrowField::new(format!("f{i}"), DataType::Int32, true))
            .collect();
        let mut schema = Schema::try_from(&ArrowSchema::new(fields)).unwrap();
        for (field, id) in schema.fields.iter_mut().zip(ids) {
            field.id = FieldId::from(id);
        }
        assert!(schema.try_assign_new_table_field_ids().is_err());
    }

    #[rstest]
    #[case::existing_field("a")]
    #[case::incoming_field("b")]
    fn test_extend_preserves_schema_on_duplicate_name(#[case] duplicate: &str) {
        let field = |name: &str| ArrowField::new(name, DataType::Int32, false);
        let mut schema = Schema::try_from(&ArrowSchema::new(vec![field("a")])).unwrap();
        let before = schema.clone();

        let err = schema.extend(&[field("b"), field(duplicate)]).unwrap_err();
        assert!(matches!(err, Error::Internal { .. }));
        assert!(err.to_string().contains("duplicate field names"));
        assert_eq!(schema, before);
    }

    #[test]
    fn test_merge_arrow_schema() {
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new(
                "b",
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("f1", DataType::Utf8, true),
                    ArrowField::new("f2", DataType::Boolean, false),
                    ArrowField::new("f3", DataType::Float32, false),
                ])),
                true,
            ),
            ArrowField::new("c", DataType::Float64, false),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();

        assert_eq!(schema.max_field_id(), Some(FieldId::from(5)));

        let to_merged_arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("d", DataType::Int32, false).with_metadata(HashMap::from([(
                LANCE_FIELD_ID_KEY.to_string(),
                "100".to_string(),
            )])),
            ArrowField::new("e", DataType::Binary, false).with_metadata(HashMap::from([(
                LANCE_FIELD_ID_KEY.to_string(),
                "101".to_string(),
            )])),
        ]);
        let mut merged = schema.merge(&to_merged_arrow_schema).unwrap();
        merged.set_field_id(None);
        assert_eq!(merged.max_field_id(), Some(FieldId::from(7)));

        let field = merged.field("d").unwrap();
        assert_eq!(field.id, FieldId::from(6));
        let field = merged.field("e").unwrap();
        assert_eq!(field.id, FieldId::from(7));
    }

    #[test]
    fn test_merge_nested_field() {
        let arrow_schema1 = ArrowSchema::new(vec![ArrowField::new(
            "b",
            DataType::Struct(ArrowFields::from(vec![
                ArrowField::new(
                    "f1",
                    DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                        "f11",
                        DataType::Utf8,
                        true,
                    )])),
                    true,
                ),
                ArrowField::new("f2", DataType::Float32, false),
            ])),
            true,
        )]);
        let schema1 = Schema::try_from(&arrow_schema1).unwrap();

        let arrow_schema2 = ArrowSchema::new(vec![ArrowField::new(
            "b",
            DataType::Struct(ArrowFields::from(vec![
                ArrowField::new(
                    "f1",
                    DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                        "f22",
                        DataType::Utf8,
                        true,
                    )])),
                    true,
                ),
                ArrowField::new("f3", DataType::Float32, false),
            ])),
            true,
        )]);
        let schema2 = Schema::try_from(&arrow_schema2).unwrap();

        let expected_arrow_schema = ArrowSchema::new(vec![ArrowField::new(
            "b",
            DataType::Struct(ArrowFields::from(vec![
                ArrowField::new(
                    "f1",
                    DataType::Struct(ArrowFields::from(vec![
                        ArrowField::new("f11", DataType::Utf8, true),
                        ArrowField::new("f22", DataType::Utf8, true),
                    ])),
                    true,
                ),
                ArrowField::new("f2", DataType::Float32, false),
                ArrowField::new("f3", DataType::Float32, false),
            ])),
            true,
        )]);
        let mut expected_schema = Schema::try_from(&expected_arrow_schema).unwrap();
        expected_schema.fields[0]
            .child_mut("f1")
            .unwrap()
            .child_mut("f22")
            .unwrap()
            .id = FieldId::from(4);
        expected_schema.fields[0].child_mut("f2").unwrap().id = FieldId::from(3);

        let mut result = schema1.merge(&schema2).unwrap();
        result.set_field_id(None);
        assert_eq!(result, expected_schema);
    }

    #[test]
    fn test_field_by_id() {
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new(
                "b",
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("f1", DataType::Utf8, true),
                    ArrowField::new("f2", DataType::Boolean, false),
                    ArrowField::new("f3", DataType::Float32, false),
                ])),
                true,
            ),
            ArrowField::new("c", DataType::Float64, false),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();

        let field = schema.field_by_id(1).unwrap();
        assert_eq!(field.name, "b");

        let field = schema.field_by_id(3).unwrap();
        assert_eq!(field.name, "f2");

        for (id, names) in [
            (0, vec!["a"]),
            (1, vec!["b"]),
            (2, vec!["b", "f1"]),
            (3, vec!["b", "f2"]),
            (4, vec!["b", "f3"]),
            (5, vec!["c"]),
        ] {
            let path = schema.field_ancestry_by_id(FieldId::from(id)).unwrap();
            assert_eq!(
                path.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(),
                names
            );
            assert!(std::ptr::eq(
                *path.last().unwrap(),
                schema.field_by_id(FieldId::from(id)).unwrap()
            ));
        }
        assert!(schema.field_ancestry_by_id(FieldId::UNASSIGNED).is_none());
        assert!(
            Schema::default()
                .field_ancestry_by_id(FieldId::from(0))
                .is_none()
        );
    }

    #[test]
    fn test_field_ancestry_backtracking_and_duplicate_ids() {
        let mut root =
            Field::new_arrow("root", DataType::Struct(Default::default()), true).unwrap();
        root.id = FieldId::from(0);
        let mut left = Field::new_arrow("left", DataType::Int32, true).unwrap();
        left.id = FieldId::from(1);
        let mut right =
            Field::new_arrow("right", DataType::Struct(Default::default()), true).unwrap();
        right.id = FieldId::from(2);
        let mut leaf = Field::new_arrow("leaf", DataType::Int32, true).unwrap();
        leaf.id = FieldId::from(3);
        right.children.push(leaf);
        root.children = vec![left, right];
        let mut schema = Schema {
            fields: vec![root],
            ..Default::default()
        };
        let path = schema.field_ancestry_by_id(FieldId::from(3)).unwrap();
        assert_eq!(
            path.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(),
            ["root", "right", "leaf"]
        );
        let path = schema.field_ancestry_by_id(FieldId::from(1)).unwrap();
        assert_eq!(
            path.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(),
            ["root", "left"]
        );
        assert!(schema.field_ancestry_by_id(FieldId::from(4)).is_none());

        // Preserve the original traversal's first match, even on unvalidated schemas.
        schema.fields[0].children[1].children[0].id = FieldId::from(1);
        assert_eq!(
            schema
                .field_ancestry_by_id(FieldId::from(1))
                .unwrap()
                .last()
                .unwrap()
                .name,
            "leaf"
        );
        schema.fields[0].children[1].id = FieldId::from(1);
        assert_eq!(
            schema
                .field_ancestry_by_id(FieldId::from(1))
                .unwrap()
                .last()
                .unwrap()
                .name,
            "right"
        );
        schema.fields[0].id = FieldId::from(1);
        assert_eq!(
            schema
                .field_ancestry_by_id(FieldId::from(1))
                .unwrap()
                .last()
                .unwrap()
                .name,
            "root"
        );
    }

    #[test]
    fn test_explain_difference() {
        let expected = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new(
                "b",
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("f1", DataType::Utf8, true),
                    ArrowField::new("f2", DataType::Boolean, false),
                    ArrowField::new("f3", DataType::Float32, false),
                ])),
                true,
            ),
            ArrowField::new("c", DataType::Float64, false),
        ]);
        let expected = Schema::try_from(&expected).unwrap();

        let mismatched = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new(
                "b",
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("f1", DataType::Utf8, true),
                    ArrowField::new("f3", DataType::Float32, false),
                ])),
                true,
            ),
            ArrowField::new("c", DataType::Float64, true),
        ]);
        let mismatched = Schema::try_from(&mismatched).unwrap();

        assert_eq!(
            mismatched.explain_difference(&expected, &SchemaCompareOptions::default()),
            Some(
                "`b` had mismatched children: fields did not match, missing=[b.f2], \
                  unexpected=[], `c` should have nullable=false but nullable=true"
                    .to_string()
            )
        );
    }

    #[test]
    fn test_schema_difference_subschema() {
        let expected = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new(
                "b",
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("f1", DataType::Utf8, true),
                    ArrowField::new("f2", DataType::Boolean, false),
                    ArrowField::new("f3", DataType::Float32, false),
                ])),
                true,
            ),
            ArrowField::new("c", DataType::Float64, true),
        ]);
        let expected = Schema::try_from(&expected).unwrap();

        // Can omit nullable fields and subfields
        let subschema = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new(
                "b",
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("f2", DataType::Boolean, false),
                    ArrowField::new("f3", DataType::Float32, false),
                ])),
                true,
            ),
        ]);
        let subschema = Schema::try_from(&subschema).unwrap();

        assert!(!subschema.compare_with_options(&expected, &SchemaCompareOptions::default()));
        assert_eq!(
            subschema.explain_difference(&expected, &SchemaCompareOptions::default()),
            Some(
                "fields did not match, missing=[c], unexpected=[], `b` had mismatched \
                 children: fields did not match, missing=[b.f1], unexpected=[]"
                    .to_string()
            )
        );
        let options = SchemaCompareOptions {
            allow_missing_if_nullable: true,
            ..Default::default()
        };
        assert!(subschema.compare_with_options(&expected, &options));
        let res = subschema.explain_difference(&expected, &options);
        assert!(res.is_none(), "Expected None, got {:?}", res);

        // Omitting non-nullable fields should fail
        let subschema = ArrowSchema::new(vec![ArrowField::new(
            "b",
            DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                "f2",
                DataType::Boolean,
                false,
            )])),
            true,
        )]);
        let subschema = Schema::try_from(&subschema).unwrap();
        assert!(!subschema.compare_with_options(&expected, &options));
        assert_eq!(
            subschema.explain_difference(&expected, &options),
            Some(
                "fields did not match, missing=[a], unexpected=[], `b` had mismatched \
                 children: fields did not match, missing=[b.f3], unexpected=[]"
                    .to_string()
            )
        );

        let out_of_order = ArrowSchema::new(vec![
            ArrowField::new("c", DataType::Float64, true),
            ArrowField::new(
                "b",
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("f3", DataType::Float32, false),
                    ArrowField::new("f2", DataType::Boolean, false),
                    ArrowField::new("f1", DataType::Utf8, true),
                ])),
                true,
            ),
            ArrowField::new("a", DataType::Int32, false),
        ]);
        let out_of_order = Schema::try_from(&out_of_order).unwrap();
        assert!(!out_of_order.compare_with_options(&expected, &options));
        assert_eq!(
            out_of_order.explain_difference(&expected, &options),
            Some(
                "fields in different order, expected: [a, b, c], actual: [c, b, a], \
                 `b` had mismatched children: fields in different order, \
                 expected: [f1, f2, f3], actual: [f3, f2, f1]"
                    .to_string()
            )
        );

        let options = SchemaCompareOptions {
            ignore_field_order: true,
            ..Default::default()
        };
        assert!(out_of_order.compare_with_options(&expected, &options));
        let res = out_of_order.explain_difference(&expected, &options);
        assert!(res.is_none(), "Expected None, got {:?}", res);
    }

    fn int_struct(names: &[&str]) -> DataType {
        DataType::Struct(
            names
                .iter()
                .map(|name| ArrowField::new(*name, DataType::Int64, true))
                .collect(),
        )
    }

    fn packed(field: ArrowField) -> ArrowField {
        field.with_metadata(HashMap::from([(
            "lance-encoding:packed".to_string(),
            "true".to_string(),
        )]))
    }

    fn list_of(item: ArrowField) -> DataType {
        DataType::List(Arc::new(item))
    }

    fn map_of(value: DataType) -> DataType {
        let entries = DataType::Struct(ArrowFields::from(vec![
            ArrowField::new("key", DataType::Utf8, false),
            ArrowField::new("value", value, true),
        ]));
        DataType::Map(Arc::new(ArrowField::new("entries", entries, false)), false)
    }

    /// A column `w` that holds `pair` in or under a packed struct or a map.
    fn stored_whole(shape: &str, pair: DataType) -> ArrowField {
        let w = |data_type| ArrowField::new("w", data_type, true);
        let named = |name, data_type| ArrowField::new(name, data_type, true);
        match shape {
            "packed_struct" => packed(w(pair)),
            "map_value" => w(map_of(pair)),
            "packed_in_struct" => w(DataType::Struct(ArrowFields::from(vec![packed(named(
                "p", pair,
            ))]))),
            "list_of_packed" => w(list_of(packed(named("item", pair)))),
            "list_in_map_value" => w(map_of(list_of(named("item", pair)))),
            _ => unreachable!("unknown shape {shape}"),
        }
    }

    #[rstest]
    #[case(
        "packed_struct",
        "`w` had mismatched children: fields did not match, missing=[w.y], unexpected=[]"
    )]
    #[case(
        "map_value",
        "`w` had mismatched children: `w.entries` had mismatched children: \
         `w.entries.value` had mismatched children: fields did not match, \
         missing=[w.entries.value.y], unexpected=[]"
    )]
    #[case(
        "packed_in_struct",
        "`w` had mismatched children: `w.p` had mismatched children: fields did not match, \
         missing=[w.p.y], unexpected=[]"
    )]
    #[case(
        "list_of_packed",
        "`w` had mismatched children: `w.item` had mismatched children: fields did not match, \
         missing=[w.item.y], unexpected=[]"
    )]
    #[case(
        "list_in_map_value",
        "`w` had mismatched children: `w.entries` had mismatched children: \
         `w.entries.value` had mismatched children: `w.entries.value.item` had mismatched \
         children: fields did not match, missing=[w.entries.value.item.y], unexpected=[]"
    )]
    fn test_packed_struct_and_map_fields_cannot_be_missing(
        #[case] shape: &str,
        #[case] difference: &str,
        #[values(false, true)] allow_subschema: bool,
    ) {
        let schema = |pair: DataType| {
            Schema::try_from(&ArrowSchema::new(vec![
                ArrowField::new("id", DataType::Int64, true),
                stored_whole(shape, pair),
            ]))
            .unwrap()
        };
        let expected = schema(int_struct(&["x", "y"]));
        // What an append and a merge insert allow: a missing nullable field or
        // a subschema, in any field order.
        let options = SchemaCompareOptions {
            allow_missing_if_nullable: !allow_subschema,
            allow_subschema,
            ignore_field_order: true,
            ..Default::default()
        };

        let partial = schema(int_struct(&["x"]));
        assert!(!partial.compare_with_options(&expected, &options));
        assert_eq!(
            partial.explain_difference(&expected, &options).as_deref(),
            Some(difference)
        );

        // The whole column can still be left out, and field order is not
        // part of the rule.
        let without_column = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int64,
            true,
        )]))
        .unwrap();
        assert!(without_column.compare_with_options(&expected, &options));
        assert_eq!(without_column.explain_difference(&expected, &options), None);
        let reordered = schema(int_struct(&["y", "x"]));
        assert!(reordered.compare_with_options(&expected, &options));
        assert_eq!(reordered.explain_difference(&expected, &options), None);

        // Legacy files store the fields of a packed struct one by one, so
        // their writers ask for those to be compared as a plain struct's.
        let options = SchemaCompareOptions {
            allow_missing_packed_struct_fields: true,
            ..options
        };
        let has_map = shape.contains("map");
        assert_eq!(partial.compare_with_options(&expected, &options), !has_map);
        assert_eq!(
            partial.explain_difference(&expected, &options).as_deref(),
            has_map.then_some(difference)
        );
    }

    #[test]
    fn test_schema_unenforced_primary_key() {
        let cases = vec![
            ArrowSchema::new(vec![ArrowField::new("a", DataType::Int32, false)]),
            ArrowSchema::new(vec![
                ArrowField::new("a", DataType::Int32, false).with_metadata(
                    vec![(
                        "lance-schema:unenforced-primary-key".to_owned(),
                        "true".to_owned(),
                    )]
                    .into_iter()
                    .collect::<HashMap<_, _>>(),
                ),
            ]),
            ArrowSchema::new(vec![
                ArrowField::new("a", DataType::Int32, false).with_metadata(
                    vec![(
                        "lance-schema:unenforced-primary-key".to_owned(),
                        "true".to_owned(),
                    )]
                    .into_iter()
                    .collect::<HashMap<_, _>>(),
                ),
                ArrowField::new(
                    "b",
                    DataType::Struct(ArrowFields::from(vec![
                        ArrowField::new("f1", DataType::Utf8, false).with_metadata(
                            vec![(
                                "lance-schema:unenforced-primary-key".to_owned(),
                                "true".to_owned(),
                            )]
                            .into_iter()
                            .collect::<HashMap<_, _>>(),
                        ),
                    ])),
                    false,
                ),
            ]),
        ];
        let expected = [
            vec![],
            vec!["a".to_owned()],
            vec!["a".to_owned(), "f1".to_owned()],
        ];

        for (idx, case) in cases.into_iter().enumerate() {
            let schema = Schema::try_from(&case).unwrap();
            assert_eq!(
                schema
                    .unenforced_primary_key()
                    .iter()
                    .map(|f| f.name.clone())
                    .collect::<Vec<_>>(),
                expected[idx]
            );
        }
    }

    #[test]
    fn test_schema_unenforced_primary_key_failures() {
        let cases = vec![
            ArrowSchema::new(vec![
                ArrowField::new("a", DataType::Int32, true).with_metadata(
                    vec![(
                        "lance-schema:unenforced-primary-key".to_owned(),
                        "true".to_owned(),
                    )]
                    .into_iter()
                    .collect::<HashMap<_, _>>(),
                ),
            ]),
            ArrowSchema::new(vec![
                ArrowField::new(
                    "b",
                    DataType::Struct(ArrowFields::from(vec![ArrowField::new(
                        "f1",
                        DataType::Utf8,
                        false,
                    )])),
                    false,
                )
                .with_metadata(
                    vec![(
                        "lance-schema:unenforced-primary-key".to_owned(),
                        "true".to_owned(),
                    )]
                    .into_iter()
                    .collect::<HashMap<_, _>>(),
                ),
            ]),
            ArrowSchema::new(vec![ArrowField::new(
                "b",
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("f1", DataType::Utf8, false).with_metadata(
                        vec![(
                            "lance-schema:unenforced-primary-key".to_owned(),
                            "true".to_owned(),
                        )]
                        .into_iter()
                        .collect::<HashMap<_, _>>(),
                    ),
                ])),
                true,
            )]),
            ArrowSchema::new(vec![ArrowField::new(
                "b",
                DataType::List(Arc::new(
                    ArrowField::new("f1", DataType::Utf8, false).with_metadata(
                        vec![(
                            "lance-schema:unenforced-primary-key".to_owned(),
                            "true".to_owned(),
                        )]
                        .into_iter()
                        .collect::<HashMap<_, _>>(),
                    ),
                )),
                false,
            )]),
        ];
        let error_message_contains = [
            "Primary key column and all its ancestors must not be nullable",
            "Primary key column must be a leaf",
            "Primary key column and all its ancestors must not be nullable",
            "Primary key column must not be in a list type",
        ];

        for (idx, case) in cases.into_iter().enumerate() {
            let error = Schema::try_from(&case).unwrap_err();
            assert!(matches!(error, Error::Schema { .. }));
            assert!(error.to_string().contains(error_message_contains[idx]));

            let schema = Schema::try_from_arrow_without_primary_key_validation(&case).unwrap();
            let error = schema.verify_primary_key().unwrap_err();
            assert!(matches!(error, Error::Schema { .. }));
            assert!(error.to_string().contains(error_message_contains[idx]));
        }
    }

    #[test]
    fn test_schema_unenforced_primary_key_ordering() {
        use crate::datatypes::field::LANCE_UNENFORCED_PRIMARY_KEY_POSITION;

        // When positions are specified, fields are ordered by their position values
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false).with_metadata(
                vec![
                    (
                        "lance-schema:unenforced-primary-key".to_owned(),
                        "true".to_owned(),
                    ),
                    (
                        LANCE_UNENFORCED_PRIMARY_KEY_POSITION.to_owned(),
                        "2".to_owned(),
                    ),
                ]
                .into_iter()
                .collect::<HashMap<_, _>>(),
            ),
            ArrowField::new("b", DataType::Int64, false).with_metadata(
                vec![
                    (
                        "lance-schema:unenforced-primary-key".to_owned(),
                        "true".to_owned(),
                    ),
                    (
                        LANCE_UNENFORCED_PRIMARY_KEY_POSITION.to_owned(),
                        "1".to_owned(),
                    ),
                ]
                .into_iter()
                .collect::<HashMap<_, _>>(),
            ),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        let pk_fields = schema.unenforced_primary_key();
        assert_eq!(pk_fields.len(), 2);
        assert_eq!(pk_fields[0].name, "b");
        assert_eq!(pk_fields[1].name, "a");

        // When positions are not specified, fields are ordered by their schema field id
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("c", DataType::Int32, false).with_metadata(
                vec![(
                    "lance-schema:unenforced-primary-key".to_owned(),
                    "true".to_owned(),
                )]
                .into_iter()
                .collect::<HashMap<_, _>>(),
            ),
            ArrowField::new("d", DataType::Int64, false).with_metadata(
                vec![(
                    "lance-schema:unenforced-primary-key".to_owned(),
                    "true".to_owned(),
                )]
                .into_iter()
                .collect::<HashMap<_, _>>(),
            ),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        let pk_fields = schema.unenforced_primary_key();
        assert_eq!(pk_fields.len(), 2);
        assert_eq!(pk_fields[0].name, "c");
        assert_eq!(pk_fields[1].name, "d");

        // Fields with explicit positions are ordered before fields without
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("e", DataType::Int32, false).with_metadata(
                vec![(
                    "lance-schema:unenforced-primary-key".to_owned(),
                    "true".to_owned(),
                )]
                .into_iter()
                .collect::<HashMap<_, _>>(),
            ),
            ArrowField::new("f", DataType::Int64, false).with_metadata(
                vec![
                    (
                        "lance-schema:unenforced-primary-key".to_owned(),
                        "true".to_owned(),
                    ),
                    (
                        LANCE_UNENFORCED_PRIMARY_KEY_POSITION.to_owned(),
                        "1".to_owned(),
                    ),
                ]
                .into_iter()
                .collect::<HashMap<_, _>>(),
            ),
            ArrowField::new("g", DataType::Utf8, false).with_metadata(
                vec![(
                    "lance-schema:unenforced-primary-key".to_owned(),
                    "true".to_owned(),
                )]
                .into_iter()
                .collect::<HashMap<_, _>>(),
            ),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        let pk_fields = schema.unenforced_primary_key();
        assert_eq!(pk_fields.len(), 3);
        assert_eq!(pk_fields[0].name, "f");
        assert_eq!(pk_fields[1].name, "e");
        assert_eq!(pk_fields[2].name, "g");
    }

    #[test]
    fn test_project_with_suggestion() {
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("vector", ArrowDataType::Float32, false),
            ArrowField::new("label", ArrowDataType::Utf8, true),
            ArrowField::new("score", ArrowDataType::Float64, false),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();

        // Typo: "vectr" is close to "vector" → should get suggestion
        let err = schema.project(&["vectr"]).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("Did you mean 'vector'?"),
            "Expected suggestion for 'vectr', got: {}",
            msg
        );
        // Should also list available fields
        assert!(
            msg.contains("Available fields:"),
            "Expected available fields list, got: {}",
            msg
        );

        // Completely wrong name → no suggestion but still lists fields
        let err = schema.project(&["nonexistent_column"]).unwrap_err();
        let msg = err.to_string();
        assert!(
            !msg.contains("Did you mean"),
            "Should not suggest for completely different name, got: {}",
            msg
        );
        assert!(
            msg.contains("Available fields:"),
            "Expected available fields list even without suggestion, got: {}",
            msg
        );
    }

    #[test]
    fn test_field_paths() {
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("id", ArrowDataType::Int32, false),
            ArrowField::new("vector", ArrowDataType::Float32, false),
            ArrowField::new("name", ArrowDataType::Utf8, true),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        let paths = schema.field_paths();
        assert!(paths.contains(&"id".to_string()));
        assert!(paths.contains(&"vector".to_string()));
        assert!(paths.contains(&"name".to_string()));
    }

    #[test]
    fn test_field_path_minimal() {
        // A struct child whose own NAME contains a dot is the case that makes
        // "just strip all backticks" wrong: it must stay quoted to round-trip.
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("mycol", ArrowDataType::Int32, false),
            ArrowField::new("my_col", ArrowDataType::Int32, false),
            ArrowField::new("my-col", ArrowDataType::Int32, false),
            ArrowField::new(
                "parent",
                ArrowDataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("child-field", ArrowDataType::Int32, true),
                    ArrowField::new("child.x", ArrowDataType::Int32, true),
                    ArrowField::new("child`x", ArrowDataType::Int32, true),
                ])),
                true,
            ),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        let id_of = |path: &str| schema.field(path).unwrap().id;
        let child_id = |name: &str| {
            schema
                .field("parent")
                .unwrap()
                .children
                .iter()
                .find(|c| c.name == name)
                .unwrap()
                .id
        };

        // Plain identifiers: unchanged by either method.
        assert_eq!(schema.field_path_minimal(id_of("mycol")).unwrap(), "mycol");
        assert_eq!(
            schema.field_path_minimal(id_of("my_col")).unwrap(),
            "my_col"
        );

        // Hyphen is NOT special to parse_field_path, so minimal quoting leaves it
        // bare (field_path would quote it for SQL safety).
        assert_eq!(schema.field_path(id_of("my-col")).unwrap(), "`my-col`");
        assert_eq!(
            schema.field_path_minimal(id_of("my-col")).unwrap(),
            "my-col"
        );

        // Nested hyphenated leaf: bare under minimal quoting.
        assert_eq!(
            schema.field_path_minimal(child_id("child-field")).unwrap(),
            "parent.child-field"
        );

        // Nested leaf whose NAME contains a dot: MUST stay quoted so it
        // round-trips through parse_field_path (this is the regression guard).
        let dotted = schema.field_path_minimal(child_id("child.x")).unwrap();
        assert_eq!(dotted, "parent.`child.x`");
        assert_eq!(
            parse_field_path(&dotted).unwrap(),
            vec!["parent".to_string(), "child.x".to_string()]
        );

        // Nested leaf whose NAME contains a backtick: it must be quoted AND the
        // backtick doubled so it round-trips through parse_field_path.
        let backticked = schema.field_path_minimal(child_id("child`x")).unwrap();
        assert_eq!(backticked, "parent.`child``x`");
        assert_eq!(
            parse_field_path(&backticked).unwrap(),
            vec!["parent".to_string(), "child`x".to_string()]
        );
    }

    #[test]
    fn test_validate_rejects_zero_dimension_fixed_size_list() {
        // A zero dimension divides-by-zero further down the write path (#5102)
        let fsl = |dimension: i32| {
            ArrowDataType::FixedSizeList(
                Arc::new(ArrowField::new("item", ArrowDataType::Float32, true)),
                dimension,
            )
        };

        let arrow_schema = ArrowSchema::new(vec![ArrowField::new("vec", fsl(0), true)]);
        let err = Schema::try_from(&arrow_schema).unwrap_err();
        assert!(
            err.to_string()
                .contains("dimension must be a positive integer"),
            "unexpected error: {}",
            err
        );

        // Nested inside a struct is rejected too
        let arrow_schema = ArrowSchema::new(vec![ArrowField::new(
            "outer",
            ArrowDataType::Struct(ArrowFields::from(vec![ArrowField::new(
                "vec",
                fsl(0),
                true,
            )])),
            true,
        )]);
        let err = Schema::try_from(&arrow_schema).unwrap_err();
        assert!(
            err.to_string()
                .contains("dimension must be a positive integer"),
            "unexpected error: {}",
            err
        );

        // A zero-dimension FixedSizeList nested inside a positive-dimension
        // FixedSizeList collapses into a single leaf field, so the inner
        // dimension is not visited by the pre-order field walk and must still
        // be rejected: FixedSizeList(FixedSizeList(Float32, 0), 4).
        let nested =
            ArrowDataType::FixedSizeList(Arc::new(ArrowField::new("inner", fsl(0), true)), 4);
        let arrow_schema = ArrowSchema::new(vec![ArrowField::new("vec", nested, true)]);
        let err = Schema::try_from(&arrow_schema).unwrap_err();
        assert!(
            err.to_string()
                .contains("dimension must be a positive integer"),
            "unexpected error: {}",
            err
        );

        // A positive dimension still validates, including nested lists
        let arrow_schema = ArrowSchema::new(vec![ArrowField::new("vec", fsl(2), true)]);
        assert!(Schema::try_from(&arrow_schema).is_ok());
        let nested_ok =
            ArrowDataType::FixedSizeList(Arc::new(ArrowField::new("inner", fsl(2), true)), 4);
        let arrow_schema = ArrowSchema::new(vec![ArrowField::new("vec", nested_ok, true)]);
        assert!(Schema::try_from(&arrow_schema).is_ok());
    }

    #[test]
    fn test_schema_unenforced_clustering_key() {
        use crate::datatypes::field::LANCE_UNENFORCED_CLUSTERING_KEY_POSITION;

        // No clustering key fields
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new("b", DataType::Utf8, true),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        assert!(schema.unenforced_clustering_key().is_empty());

        // Single clustering key field
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false).with_metadata(
                vec![(
                    LANCE_UNENFORCED_CLUSTERING_KEY_POSITION.to_owned(),
                    "1".to_owned(),
                )]
                .into_iter()
                .collect::<HashMap<_, _>>(),
            ),
            ArrowField::new("b", DataType::Utf8, true),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        let ck = schema.unenforced_clustering_key();
        assert_eq!(ck.len(), 1);
        assert_eq!(ck[0].name, "a");

        // Clustering key fields can be nullable (unlike primary keys)
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, true).with_metadata(
                vec![(
                    LANCE_UNENFORCED_CLUSTERING_KEY_POSITION.to_owned(),
                    "1".to_owned(),
                )]
                .into_iter()
                .collect::<HashMap<_, _>>(),
            ),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        assert_eq!(schema.unenforced_clustering_key().len(), 1);
    }

    #[test]
    fn test_schema_unenforced_clustering_key_ordering() {
        use crate::datatypes::field::LANCE_UNENFORCED_CLUSTERING_KEY_POSITION;

        // Fields ordered by position regardless of schema column order
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("c", DataType::Utf8, true).with_metadata(
                vec![(
                    LANCE_UNENFORCED_CLUSTERING_KEY_POSITION.to_owned(),
                    "3".to_owned(),
                )]
                .into_iter()
                .collect::<HashMap<_, _>>(),
            ),
            ArrowField::new("a", DataType::Int32, false).with_metadata(
                vec![(
                    LANCE_UNENFORCED_CLUSTERING_KEY_POSITION.to_owned(),
                    "1".to_owned(),
                )]
                .into_iter()
                .collect::<HashMap<_, _>>(),
            ),
            ArrowField::new("b", DataType::Int64, false).with_metadata(
                vec![(
                    LANCE_UNENFORCED_CLUSTERING_KEY_POSITION.to_owned(),
                    "2".to_owned(),
                )]
                .into_iter()
                .collect::<HashMap<_, _>>(),
            ),
            ArrowField::new("d", DataType::Float64, true),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        let ck = schema.unenforced_clustering_key();
        assert_eq!(ck.len(), 3);
        assert_eq!(ck[0].name, "a");
        assert_eq!(ck[1].name, "b");
        assert_eq!(ck[2].name, "c");
    }
}
