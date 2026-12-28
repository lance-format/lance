// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Pure metadata rules for schema evolution (`drop_columns` and metadata-only `alter_columns`).

use arrow_schema::DataType;
use lance_arrow::{ARROW_EXT_META_KEY, ARROW_EXT_NAME_KEY, DataTypeExt};
use lance_core::datatypes::{Field, Schema};
use lance_core::{Error, Result};
use lance_file::version::ConcreteFileVersion;
use std::collections::HashSet;

use super::{Fragment, Manifest};

/// Definition of a change to a column in a dataset
pub struct ColumnAlteration {
    /// Path to the existing column to be altered.
    pub path: String,
    /// The new name of the column. If None, the column name will not be changed.
    pub rename: Option<String>,
    /// Whether the column is nullable. If None, the nullability will not be changed.
    pub nullable: Option<bool>,
    /// The new data type of the column. If None, the data type will not be changed.
    pub data_type: Option<DataType>,
}

impl ColumnAlteration {
    pub fn new(path: String) -> Self {
        Self {
            path,
            rename: None,
            nullable: None,
            data_type: None,
        }
    }

    pub fn rename(mut self, name: String) -> Self {
        self.rename = Some(name);
        self
    }

    pub fn set_nullable(mut self, nullable: bool) -> Self {
        self.nullable = Some(nullable);
        self
    }

    pub fn cast_to(mut self, data_type: DataType) -> Self {
        self.data_type = Some(data_type);
        self
    }
}

const EXTENSION_METADATA_KEYS: [&str; 2] = [ARROW_EXT_NAME_KEY, ARROW_EXT_META_KEY];

/// Returns the outermost strict ancestor carrying Arrow extension metadata,
/// along with the matching metadata key.
///
/// Extension types bind their logical meaning to the storage schema under them,
/// so dropping or renaming a descendant would leave the surviving extension
/// column with a mismatched storage layout.
fn extension_ancestor(schema: &Schema, field_id: i32) -> Option<(&Field, &'static str)> {
    let ancestry = schema.field_ancestry_by_id(field_id)?;
    let (_, strict_ancestors) = ancestry.split_last()?;
    strict_ancestors.iter().find_map(|&ancestor| {
        EXTENSION_METADATA_KEYS
            .into_iter()
            .find(|&key| ancestor.metadata.contains_key(key))
            .map(|key| (ancestor, key))
    })
}

/// Whether a map has both a key and a value. Older versions could drop one of them.
fn is_complete_map(field: &Field) -> bool {
    field.logical_type.is_map()
        && matches!(field.children.as_slice(), [e] if e.logical_type.is_struct() && e.children.len() == 2)
}

#[doc(hidden)]
pub fn apply_column_metadata_alteration<'a>(
    new_schema: &'a mut Schema,
    field_id: i32,
    alteration: &ColumnAlteration,
) -> Result<&'a mut Field> {
    if let Some(rename) = &alteration.rename
        && let Some(field) = new_schema.field_by_id(field_id)
        && *rename != field.name
        && let Some((ancestor, key)) = extension_ancestor(new_schema, field_id)
    {
        let ancestor_path = new_schema.field_path(ancestor.id)?;
        return Err(Error::invalid_input(format!(
            "Cannot rename column \"{}\" because field \"{ancestor_path}\" has metadata key \"{key}\": \
             renaming a child field would break the extension type's storage layout",
            alteration.path
        )));
    }
    if alteration.nullable == Some(true)
        && let Some(ancestry) = new_schema.field_ancestry_by_id(field_id)
        && let Some((map_id, role)) = match ancestry.as_slice() {
            [.., m, e] if m.logical_type.is_map() && !e.nullable => Some((m.id, "entries child")),
            [.., m, e, k] if is_complete_map(m) && e.children[0].id == k.id && !k.nullable => {
                Some((m.id, "key field"))
            }
            _ => None,
        }
    {
        let map_path = new_schema.field_path(map_id)?;
        return Err(Error::invalid_input(format!(
            "Cannot make column \"{}\" nullable because map field \"{map_path}\" {role} \
             must be non-nullable according to Arrow Map specification",
            alteration.path
        )));
    }
    let field_dest = new_schema.mut_field_by_id(field_id).ok_or_else(|| {
        Error::invalid_input(format!(
            "Column \"{}\" was already modified by an earlier type change. \
             Combine the changes in one alteration or use separate alter_columns calls",
            alteration.path
        ))
    })?;
    if let Some(rename) = &alteration.rename {
        field_dest.name.clone_from(rename);
    }
    if let Some(nullable) = alteration.nullable {
        field_dest.nullable = nullable;
    }
    Ok(field_dest)
}

/// Validate and apply metadata-only alterations (renames and non-tightening nullability changes) to `schema`.
pub fn plan_metadata_alter_columns(
    schema: &Schema,
    alterations: &[ColumnAlteration],
) -> Result<Schema> {
    let mut new_schema = schema.clone();
    for alteration in alterations {
        let field_src = schema.field(&alteration.path).ok_or_else(|| {
            Error::invalid_input(format!(
                "Column \"{}\" does not exist in the dataset",
                alteration.path
            ))
        })?;
        if alteration.data_type.is_some() {
            return Err(Error::invalid_input(format!(
                "Cannot plan type cast for column \"{}\" without rewriting column data",
                alteration.path
            )));
        }
        if alteration.nullable == Some(false) && field_src.nullable {
            return Err(Error::invalid_input(format!(
                "Cannot tighten column \"{}\" to non-nullable without checking rows for nulls",
                alteration.path
            )));
        }
        apply_column_metadata_alteration(&mut new_schema, field_src.id, alteration)?;
    }
    new_schema.validate()?;
    new_schema.verify_primary_key()?;
    Ok(new_schema)
}

fn exclude_struct_field(field: &Field, other: &Field) -> Option<Field> {
    field
        .data_type()
        .is_struct()
        .then(|| field.exclude(other))
        .flatten()
}

fn exclude_nested_field(field: &Field, other: &Field) -> Option<Field> {
    field
        .data_type()
        .is_nested()
        .then(|| field.exclude(other))
        .flatten()
}

fn exclude_with(
    source: &Schema,
    other: &Schema,
    exclude_nested_field: fn(&Field, &Field) -> Option<Field>,
) -> Result<Schema> {
    let mut fields = vec![];
    for field in source.fields.iter() {
        if let Some(other_field) = other.fields.iter().find(|other| other.name == field.name) {
            if let Some(f) = exclude_nested_field(field, other_field) {
                fields.push(f)
            }
        } else {
            fields.push(field.clone());
        }
    }
    Ok(Schema {
        fields,
        metadata: source.metadata.clone(),
    })
}

fn exclude_schema(version: ConcreteFileVersion, source: &Schema, other: &Schema) -> Result<Schema> {
    let exclude = match version {
        ConcreteFileVersion::V1 | ConcreteFileVersion::V2_0 | ConcreteFileVersion::V2_1 => {
            exclude_struct_field
        }
        ConcreteFileVersion::V2_2 | ConcreteFileVersion::V2_3 => exclude_nested_field,
    };
    exclude_with(source, other, exclude)
}

fn drops_child(original: &[Field], projected: &[Field]) -> bool {
    original.iter().any(|child| {
        projected
            .iter()
            .find(|remaining| remaining.id == child.id)
            .is_none_or(|remaining| drops_child(&child.children, &remaining.children))
    })
}

/// Check that every fragment that stores a nested field still stores one of its
/// children under `schema`.
///
/// From file version 2.1 on, the nulls and list lengths of a nested field are
/// stored with its children. A fragment can lack some of them: they were added
/// later, or left out of an append. Dropping the children it does store would turn
/// the whole field into nulls.
pub fn validate_stored_child_drop(manifest: &Manifest, schema: &Schema) -> Result<()> {
    let mut parents = HashSet::new();
    let mut top_level = HashSet::new();
    for field in manifest.schema.fields_pre_order() {
        let keeps_part = schema
            .field_by_id(field.id)
            .is_some_and(|remaining| drops_child(&field.children, &remaining.children));
        if keeps_part && let Some(ancestry) = manifest.schema.field_ancestry_by_id(field.id) {
            parents.insert(field.id);
            top_level.extend(ancestry.first().map(|ancestor| ancestor.id));
        }
    }
    if parents.is_empty() {
        return Ok(());
    }

    for fragment in manifest.fragments.iter() {
        // Overlays are left out: they hold the parent of only some rows.
        let stored_parents = |schema: &Schema| -> HashSet<i32> {
            fragment
                .files
                .iter()
                .flat_map(|file| {
                    file.schema_filtered(schema, |field| top_level.contains(&field.id))
                        .field_ids()
                })
                .filter(|id| parents.contains(id))
                .collect()
        };
        let before = stored_parents(&manifest.schema);
        let after = stored_parents(schema);
        if let Some(parent) = manifest
            .schema
            .fields_pre_order()
            .find(|field| before.contains(&field.id) && !after.contains(&field.id))
        {
            let path = manifest.schema.field_path(parent.id)?;
            return Err(Error::invalid_input(format!(
                "Cannot drop the only children of \"{path}\" that fragment {} stores: its nulls \
                 and list lengths are stored with them, so \"{path}\" would become null in every \
                 row of the fragment. Rewrite the fragment first, with compact_files if it can \
                 be merged with another one or by updating its rows, or drop \"{path}\" itself",
                fragment.id
            )));
        }
    }
    Ok(())
}

/// A surviving packed column needs its full child layout while its file is reused.
pub fn validate_packed_struct_drop(manifest: &Manifest, schema: &Schema) -> Result<()> {
    let partial_drops: HashSet<_> = manifest
        .schema
        .fields_pre_order()
        .filter(|field| {
            field.is_packed_struct()
                && schema
                    .field_by_id(field.id)
                    .is_some_and(|remaining| drops_child(&field.children, &remaining.children))
        })
        .map(|field| field.id)
        .collect();
    if partial_drops.is_empty() {
        return Ok(());
    }

    for file in manifest
        .fragments
        .iter()
        .flat_map(Fragment::referenced_lance_files)
    {
        // A packed schema flag alone is insufficient. Older files can mark
        // structs as packed while storing their children in separate columns.
        if let Some((&id, _)) = file
            .fields
            .iter()
            .zip(file.column_indices.iter())
            .find(|&(id, &index)| index >= 0 && partial_drops.contains(id))
        {
            match file.file_version()? {
                ConcreteFileVersion::V1 | ConcreteFileVersion::V2_0 => {}
                version @ (ConcreteFileVersion::V2_1
                | ConcreteFileVersion::V2_2
                | ConcreteFileVersion::V2_3) => {
                    let path = manifest.schema.field_path(id)?;
                    return Err(Error::not_supported(format!(
                        "Cannot drop part of packed struct '{}' in Lance {} data file '{}'. Drop the entire packed struct instead.",
                        path, version, file.path
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Compute and validate the resulting schema for dropping `columns` from `manifest`.
pub fn plan_drop_columns(manifest: &Manifest, columns: &[&str]) -> Result<Schema> {
    let targets = columns
        .iter()
        .map(|&col| {
            manifest
                .schema
                .field(col)
                .map(|field| (col, field.id))
                .ok_or_else(|| {
                    Error::invalid_input(format!("Column {} does not exist in the dataset", col))
                })
        })
        .collect::<Result<Vec<_>>>()?;
    let ids: Vec<i32> = targets.iter().map(|&(_, id)| id).collect();

    // Selected by field id, not with `Schema::project`, which reads a whole map
    // for any path through it: dropping `m.entries.value.x` drops only `x`.
    let columns_to_remove = manifest.schema.project_by_ids(&ids, true);
    let fallback_version = manifest.data_storage_format.lance_file_format();
    let mut new_schema = manifest.schema.clone();
    for field in &columns_to_remove.fields {
        let source = manifest.schema.project_by_ids(&[field.id], true);
        let removed = columns_to_remove.project_by_ids(&[field.id], true);
        let mut projected = None;
        for data_file in manifest
            .fragments
            .iter()
            .flat_map(Fragment::referenced_lance_files)
            .filter(|file| {
                file.fields
                    .iter()
                    .any(|id| source.field_by_id(*id).is_some())
            })
        {
            let file_version = data_file.file_version()?;
            let candidate = exclude_schema(file_version, &source, &removed)?;
            if projected
                .as_ref()
                .is_some_and(|schema| schema != &candidate)
            {
                return Err(Error::not_supported_source(
                    format!(
                        "Dropping columns from '{}' has different metadata semantics for data file '{}' using exact version {}",
                        field.name, data_file.path, file_version
                    )
                    .into(),
                ));
            }
            projected = Some(candidate);
        }
        let projected = match projected {
            Some(schema) => schema,
            None => exclude_schema(fallback_version, &source, &removed)?,
        };
        new_schema.fields.retain_mut(|existing| {
            if existing.id != field.id {
                return true;
            }
            if let Some(replacement) = projected.fields.first() {
                *existing = replacement.clone();
                true
            } else {
                false
            }
        });
    }

    if new_schema.fields.is_empty() {
        return Err(Error::invalid_input(
            "Cannot drop all columns from a dataset",
        ));
    }

    // Checked on the result: dropping every child of an extension column
    // drops the column too, which leaves no layout to break.
    for &(col, id) in &targets {
        if let Some((ancestor, key)) = extension_ancestor(&manifest.schema, id)
            && new_schema.field_by_id(ancestor.id).is_some()
        {
            let ancestor_path = manifest.schema.field_path(ancestor.id)?;
            return Err(Error::invalid_input(format!(
                "Cannot drop column \"{col}\" because field \"{ancestor_path}\" has metadata key \"{key}\": \
                 dropping a child field would break the extension type's storage layout. \
                 Drop the extension column instead"
            )));
        }
        let ancestry = manifest.schema.field_ancestry_by_id(id).unwrap_or_default();
        for ancestor in ancestry.into_iter().rev().skip(1) {
            if is_complete_map(ancestor)
                && let Some(remaining) = new_schema.field_by_id(ancestor.id)
                && !is_complete_map(remaining)
            {
                let map_path = manifest.schema.field_path(ancestor.id)?;
                return Err(Error::invalid_input(format!(
                    "Cannot drop column \"{col}\" because map field \"{map_path}\" must keep \
                     an entries struct with both key and value fields. Drop the map column instead"
                )));
            }
        }
    }
    validate_packed_struct_drop(manifest, &new_schema)?;
    validate_stored_child_drop(manifest, &new_schema)?;
    Ok(new_schema)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use arrow_schema::{DataType, Field as ArrowField, Fields, Schema as ArrowSchema};
    use lance_arrow::{ARROW_EXT_META_KEY, ARROW_EXT_NAME_KEY};
    use lance_core::datatypes::Schema;
    use lance_file::version::ConcreteFileVersion;
    use rstest::rstest;

    use super::*;
    use crate::format::{DataFile, DataStorageFormat, Fragment, Manifest};

    fn test_schema() -> Schema {
        let nested_fields = Fields::from(vec![
            ArrowField::new("x", DataType::Int32, true),
            ArrowField::new("y", DataType::Int32, true),
        ]);
        let arrow = ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("note", DataType::Utf8, true),
            ArrowField::new("nested", DataType::Struct(nested_fields), true),
            ArrowField::new(
                "items",
                DataType::List(Arc::new(ArrowField::new(
                    "item",
                    DataType::Struct(Fields::from(vec![
                        ArrowField::new("a", DataType::Int32, true),
                        ArrowField::new("b", DataType::Int32, true),
                    ])),
                    true,
                ))),
                true,
            ),
        ]);
        Schema::try_from(&arrow).unwrap()
    }

    fn manifest_with_files(
        schema: Schema,
        files: Vec<(ConcreteFileVersion, Vec<i32>)>,
    ) -> Manifest {
        let data_files: Vec<_> = files
            .into_iter()
            .enumerate()
            .map(|(i, (version, field_ids))| {
                let col_indices = (0..field_ids.len() as i32).collect();
                DataFile::new(
                    format!("{i}.lance"),
                    field_ids,
                    col_indices,
                    version,
                    None,
                    None,
                )
            })
            .collect();
        let fragments = if data_files.is_empty() {
            vec![]
        } else {
            vec![Fragment {
                files: data_files,
                ..Fragment::new(0)
            }]
        };
        Manifest::new(
            schema,
            Arc::new(fragments),
            DataStorageFormat::new(ConcreteFileVersion::V2_1),
            Default::default(),
        )
    }

    #[test]
    fn test_plan_drop_columns_top_level_and_struct_pruning() {
        let manifest = manifest_with_files(test_schema(), vec![]);
        let dropped = plan_drop_columns(&manifest, &["note", "nested.x"]).unwrap();
        assert!(dropped.field("note").is_none());
        assert!(dropped.field("nested.x").is_none());
        assert!(dropped.field("nested.y").is_some());

        let parent_removed = plan_drop_columns(&manifest, &["nested.x", "nested.y"]).unwrap();
        assert!(parent_removed.field("nested").is_none());
    }

    #[test]
    fn test_plan_drop_columns_errors() {
        let schema = test_schema();
        let manifest = manifest_with_files(schema.clone(), vec![]);
        assert!(plan_drop_columns(&manifest, &["missing"]).is_err());

        let err = plan_drop_columns(&manifest, &["id", "note", "nested", "items"]).unwrap_err();
        assert!(err.to_string().contains("Cannot drop all columns"));

        let item_field_ids = schema.project(&["items"]).unwrap().field_ids();
        let mixed = manifest_with_files(
            schema,
            vec![
                (ConcreteFileVersion::V2_1, item_field_ids.clone()),
                (ConcreteFileVersion::V2_2, item_field_ids),
            ],
        );
        let err = plan_drop_columns(&mixed, &["items.item.a"]).unwrap_err();
        assert!(err.to_string().contains("different metadata semantics"));
    }

    /// Field IDs in `test_schema`: nested 2 (x 3, y 4), items 5 (item 6 (a 7, b 8)).
    #[rstest]
    #[case::struct_only_child(
        vec![(ConcreteFileVersion::V2_1, vec![0, 3])],
        "nested.x",
        Some("nested")
    )]
    #[case::list_only_child(
        vec![(ConcreteFileVersion::V2_2, vec![0, 7])],
        "items.item.a",
        Some("items")
    )]
    #[case::sibling_in_same_file(
        vec![(ConcreteFileVersion::V2_2, vec![0, 7, 8])],
        "items.item.a",
        None
    )]
    #[case::sibling_in_other_file(
        vec![(ConcreteFileVersion::V2_2, vec![0, 3]), (ConcreteFileVersion::V2_2, vec![4])],
        "nested.x",
        None
    )]
    #[case::parent_not_stored(vec![(ConcreteFileVersion::V2_2, vec![0])], "nested.x", None)]
    // A 2.0 file stores the struct in a column of its own.
    #[case::struct_header(vec![(ConcreteFileVersion::V2_0, vec![0, 2, 3])], "nested.x", None)]
    fn test_drop_only_stored_child(
        #[case] files: Vec<(ConcreteFileVersion, Vec<i32>)>,
        #[case] column: &str,
        #[case] rejected_parent: Option<&str>,
    ) {
        let manifest = manifest_with_files(test_schema(), files);
        let result = plan_drop_columns(&manifest, &[column]);
        match rejected_parent {
            Some(parent) => {
                let error = result.unwrap_err();
                assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
                assert!(
                    error.to_string().contains(&format!(
                        "the only children of \"{parent}\" that fragment 0"
                    )),
                    "{error}"
                );
                // Dropping the whole column stays possible.
                assert!(plan_drop_columns(&manifest, &[parent]).is_ok());
            }
            None => assert!(result.unwrap().field(column).is_none()),
        }
    }

    #[rstest]
    #[case::plain("a", "b", &["a", "b.f2", "b.f3"])]
    #[case::literal_backtick("a`b", "c`d", &["`a``b`", "`c``d`.f2", "`c``d`.f3"])]
    #[case::quoted_name("`a`", "`b`", &["```a```", "```b```.f2", "```b```.f3"])]
    fn test_exclude_fields(
        #[case] scalar_name: &str,
        #[case] struct_name: &str,
        #[case] columns: &[&str],
    ) {
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new(scalar_name, DataType::Int32, false),
            ArrowField::new(
                struct_name,
                DataType::Struct(Fields::from(vec![
                    ArrowField::new("f1", DataType::Utf8, true),
                    ArrowField::new("f2", DataType::Boolean, false),
                    ArrowField::new("f3", DataType::Float32, false),
                ])),
                true,
            ),
            ArrowField::new("c", DataType::Float64, false),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();

        let projection = schema.project(columns).unwrap();
        let excluded = exclude_schema(ConcreteFileVersion::V2_2, &schema, &projection).unwrap();

        let expected_arrow_schema = ArrowSchema::new(vec![
            ArrowField::new(
                struct_name,
                DataType::Struct(Fields::from(vec![ArrowField::new(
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
    fn test_plan_metadata_alter_columns() {
        let schema = test_schema();
        let note_id = schema.field("note").unwrap().id;
        let updated = plan_metadata_alter_columns(
            &schema,
            &[
                ColumnAlteration::new("note".into())
                    .rename("comment".into())
                    .set_nullable(true),
                ColumnAlteration::new("id".into()).set_nullable(false),
            ],
        )
        .unwrap();
        assert!(updated.field("note").is_none());
        let comment = updated.field("comment").unwrap();
        assert_eq!(comment.id, note_id);
        assert!(comment.nullable);
        assert!(!updated.field("id").unwrap().nullable);

        let loosened = plan_metadata_alter_columns(
            &schema,
            &[ColumnAlteration::new("id".into()).set_nullable(true)],
        )
        .unwrap();
        assert!(loosened.field("id").unwrap().nullable);
    }

    #[test]
    fn test_plan_metadata_alter_columns_rejects_invalid_and_data_changes() {
        let schema = test_schema();
        assert!(
            plan_metadata_alter_columns(
                &schema,
                &[ColumnAlteration::new("missing".into()).rename("x".into())]
            )
            .is_err()
        );
        assert!(
            plan_metadata_alter_columns(
                &schema,
                &[ColumnAlteration::new("note".into()).rename("id".into())]
            )
            .is_err()
        );
        assert!(
            plan_metadata_alter_columns(
                &schema,
                &[ColumnAlteration::new("note".into()).cast_to(DataType::Int32)]
            )
            .is_err()
        );
        assert!(
            plan_metadata_alter_columns(
                &schema,
                &[ColumnAlteration::new("note".into()).set_nullable(false)]
            )
            .is_err()
        );
    }

    fn extension_test_schema(ext_meta: &[(&str, &str)]) -> Schema {
        let point_fields = || {
            Fields::from(vec![
                ArrowField::new("x", DataType::Float64, true),
                ArrowField::new("y", DataType::Float64, true),
            ])
        };
        let point_meta: HashMap<String, String> = ext_meta
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        let meta_with_name = |name: &str| -> HashMap<String, String> {
            ext_meta
                .iter()
                .map(|(k, v)| {
                    let value = if *k == ARROW_EXT_NAME_KEY { name } else { *v };
                    ((*k).to_string(), value.to_string())
                })
                .collect()
        };
        let arrow = ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new("point", DataType::Struct(point_fields()), true)
                .with_metadata(point_meta.clone()),
            ArrowField::new(
                "wrapper",
                DataType::Struct(Fields::from(vec![
                    ArrowField::new("point", DataType::Struct(point_fields()), true)
                        .with_metadata(point_meta),
                    ArrowField::new("note", DataType::Utf8, true),
                ])),
                true,
            ),
            ArrowField::new(
                "line",
                DataType::List(Arc::new(ArrowField::new(
                    "item",
                    DataType::Struct(point_fields()),
                    true,
                ))),
                true,
            )
            .with_metadata(meta_with_name("geoarrow.linestring")),
            ArrowField::new(
                "attrs",
                DataType::Map(
                    Arc::new(ArrowField::new(
                        "entries",
                        DataType::Struct(Fields::from(vec![
                            ArrowField::new("key", DataType::Utf8, false),
                            ArrowField::new("value", DataType::Struct(point_fields()), true),
                        ])),
                        false,
                    )),
                    false,
                ),
                true,
            )
            .with_metadata(meta_with_name("example.map")),
        ]);
        Schema::try_from(&arrow).unwrap()
    }

    #[rstest]
    #[case::struct_ext_name_and_meta(
        &[(ARROW_EXT_META_KEY, "{}"), (ARROW_EXT_NAME_KEY, "geoarrow.point")],
        "point.x",
        "lon",
        "point",
        ARROW_EXT_NAME_KEY
    )]
    #[case::struct_ext_meta_only(
        &[(ARROW_EXT_META_KEY, "{}")],
        "point.x",
        "lon",
        "point",
        ARROW_EXT_META_KEY
    )]
    #[case::case_only_rename(
        &[(ARROW_EXT_NAME_KEY, "geoarrow.point")],
        "point.x",
        "X",
        "point",
        ARROW_EXT_NAME_KEY
    )]
    #[case::nested_struct_ext(
        &[(ARROW_EXT_NAME_KEY, "geoarrow.point")],
        "wrapper.point.x",
        "lon",
        "wrapper.point",
        ARROW_EXT_NAME_KEY
    )]
    #[case::list_struct_ext(
        &[(ARROW_EXT_NAME_KEY, "geoarrow.point")],
        "line.item.x",
        "lon",
        "line",
        ARROW_EXT_NAME_KEY
    )]
    #[case::map_struct_ext(
        &[(ARROW_EXT_NAME_KEY, "geoarrow.point")],
        "attrs.entries.value.x",
        "lon",
        "attrs",
        ARROW_EXT_NAME_KEY
    )]
    fn test_extension_child_drop_and_rename_rejected(
        #[case] ext_meta: &[(&str, &str)],
        #[case] target_path: &str,
        #[case] new_name: &str,
        #[case] ancestor_path: &str,
        #[case] expected_key: &str,
    ) {
        let schema = extension_test_schema(ext_meta);
        let manifest = Manifest::new(
            schema.clone(),
            Arc::new(vec![]),
            DataStorageFormat::new(ConcreteFileVersion::V2_2),
            Default::default(),
        );
        let expected_field =
            format!("field \"{ancestor_path}\" has metadata key \"{expected_key}\"");

        let drop_err = plan_drop_columns(&manifest, &[target_path]).unwrap_err();
        assert!(matches!(drop_err, Error::InvalidInput { .. }), "{drop_err}");
        let drop_msg = drop_err.to_string();
        assert!(
            drop_msg.contains(&format!("Cannot drop column \"{target_path}\"")),
            "{drop_msg}"
        );
        assert!(drop_msg.contains(&expected_field), "{drop_msg}");

        let rename_err = plan_metadata_alter_columns(
            &schema,
            &[ColumnAlteration::new(target_path.into()).rename(new_name.into())],
        )
        .unwrap_err();
        assert!(
            matches!(rename_err, Error::InvalidInput { .. }),
            "{rename_err}"
        );
        let rename_msg = rename_err.to_string();
        assert!(
            rename_msg.contains(&format!("Cannot rename column \"{target_path}\"")),
            "{rename_msg}"
        );
        assert!(rename_msg.contains(&expected_field), "{rename_msg}");
    }

    #[test]
    fn test_plan_drop_columns_allows_dropping_extension_column_itself() {
        let schema = extension_test_schema(&[(ARROW_EXT_NAME_KEY, "geoarrow.point")]);
        let manifest = Manifest::new(
            schema,
            Arc::new(vec![]),
            DataStorageFormat::new(ConcreteFileVersion::V2_2),
            Default::default(),
        );
        let dropped =
            plan_drop_columns(&manifest, &["point", "wrapper.point", "line", "attrs"]).unwrap();
        assert!(dropped.field("point").is_none());
        assert!(dropped.field("wrapper.point").is_none());
        assert!(dropped.field("wrapper.note").is_some());
        assert!(dropped.field("line").is_none());
        assert!(dropped.field("attrs").is_none());

        // Dropping an extension column and its child in the same call drops the whole column.
        let with_child = plan_drop_columns(&manifest, &["point", "point.x"]).unwrap();
        assert!(with_child.field("point").is_none());

        let with_enclosing = plan_drop_columns(&manifest, &["wrapper", "wrapper.point.x"]).unwrap();
        assert!(with_enclosing.field("wrapper").is_none());

        // Dropping every child drops the extension column with them.
        let all_children = plan_drop_columns(
            &manifest,
            &["point.x", "point.y", "wrapper.point.x", "wrapper.point.y"],
        )
        .unwrap();
        assert!(all_children.field("point").is_none());
        assert!(all_children.field("wrapper.point").is_none());
        assert!(all_children.field("wrapper.note").is_some());

        // Files before 2.2 cannot drop part of a list, so the whole column goes.
        let older_files = Manifest::new(
            manifest.schema,
            Arc::new(vec![]),
            DataStorageFormat::new(ConcreteFileVersion::V2_1),
            Default::default(),
        );
        let list_child = plan_drop_columns(&older_files, &["line.item.x"]).unwrap();
        assert!(list_child.field("line").is_none());
    }

    #[test]
    fn test_plan_metadata_alter_columns_allows_renaming_extension_column_itself() {
        let schema = extension_test_schema(&[(ARROW_EXT_NAME_KEY, "geoarrow.point")]);
        let updated = plan_metadata_alter_columns(
            &schema,
            &[
                ColumnAlteration::new("point".into()).rename("loc".into()),
                ColumnAlteration::new("wrapper.point".into()).rename("loc".into()),
                ColumnAlteration::new("wrapper".into()).rename("outer".into()),
            ],
        )
        .unwrap();
        assert!(updated.field("loc").is_some());
        assert!(updated.field("outer.loc").is_some());

        // Same-name rename and nullability changes keep the child layout intact.
        let unchanged = plan_metadata_alter_columns(
            &schema,
            &[ColumnAlteration::new("point.x".into())
                .rename("x".into())
                .set_nullable(true)],
        )
        .unwrap();
        assert!(unchanged.field("point.x").is_some());
    }

    fn packed_struct_schema(meta_key: &str) -> Schema {
        let arrow = ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            ArrowField::new(
                "s",
                DataType::Struct(Fields::from(vec![
                    ArrowField::new("a", DataType::Int32, false),
                    ArrowField::new("b", DataType::Int32, false),
                ])),
                false,
            )
            .with_metadata(HashMap::from([(meta_key.into(), "true".into())])),
        ]);
        Schema::try_from(&arrow).unwrap()
    }

    #[rstest]
    #[case::v2_1(ConcreteFileVersion::V2_1, "packed")]
    #[case::v2_2(ConcreteFileVersion::V2_2, "packed")]
    #[case::v2_3_legacy_key(ConcreteFileVersion::V2_3, "packed")]
    #[case::v2_3_encoding_key(ConcreteFileVersion::V2_3, "lance-encoding:packed")]
    fn test_packed_struct_partial_drop_rejected_for_v2_1_through_v2_3(
        #[case] version: ConcreteFileVersion,
        #[case] meta_key: &str,
    ) {
        let schema = packed_struct_schema(meta_key);
        let id_col = schema.field("id").unwrap().id;
        let packed_id = schema.field("s").unwrap().id;
        let mut manifest = Manifest::new(
            schema.clone(),
            Arc::new(vec![
                Fragment {
                    files: vec![DataFile::new(
                        "older.lance",
                        vec![id_col, packed_id],
                        vec![0, 1],
                        ConcreteFileVersion::V2_0,
                        None,
                        None,
                    )],
                    ..Fragment::new(0)
                },
                Fragment {
                    files: vec![DataFile::new(
                        "packed.lance",
                        vec![id_col, packed_id],
                        vec![0, 1],
                        version,
                        None,
                        None,
                    )],
                    ..Fragment::new(1)
                },
            ]),
            DataStorageFormat::new(version),
            Default::default(),
        );
        // Partial drop is rejected both during planning and commit validation.
        let plan_err = plan_drop_columns(&manifest, &["s.a"]).unwrap_err();
        assert!(matches!(plan_err, Error::NotSupported { .. }), "{plan_err}");
        assert!(
            plan_err
                .to_string()
                .contains(&format!("in Lance {version} data file 'packed.lance'")),
            "{plan_err}"
        );

        let partial_schema =
            exclude_schema(version, &schema, &schema.project(&["s.a"]).unwrap()).unwrap();
        let commit_err = crate::transaction::validate_operation(
            Some(&manifest),
            &crate::transaction::Operation::Project {
                schema: partial_schema,
                preserves_nullability: true,
            },
        )
        .unwrap_err();
        assert_eq!(commit_err.to_string(), plan_err.to_string());

        // Dropping the entire packed struct remains supported.
        let full_drop = plan_drop_columns(&manifest, &["s"]).unwrap();
        assert!(full_drop.field("s").is_none());
        assert!(full_drop.field("id").is_some());

        // Without the V2.1+ packed file (V2.0 only), partial drop succeeds.
        Arc::make_mut(&mut manifest.fragments).truncate(1);
        let v20_drop = plan_drop_columns(&manifest, &["s.a"]).unwrap();
        assert!(v20_drop.field("s.a").is_none());
        assert!(v20_drop.field("s.b").is_some());
    }
}

#[cfg(test)]
mod map_tests;
