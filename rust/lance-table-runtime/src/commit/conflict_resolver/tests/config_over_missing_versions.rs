// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Config and metadata updates whose read version is separated from the
//! latest version by cleaned-up versions.

use lance_table::transaction::UpdateMapEntry;

use super::*;

/// One of the maps an `UpdateConfig` can update.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UpdatedMap {
    Config,
    TableMetadata,
    SchemaMetadata,
    /// The metadata of field 0, `a`.
    FieldMetadata,
}

impl UpdatedMap {
    const ALL: [Self; 4] = [
        Self::Config,
        Self::TableMetadata,
        Self::SchemaMetadata,
        Self::FieldMetadata,
    ];

    fn of(self, manifest: &mut Manifest) -> &mut HashMap<String, String> {
        match self {
            Self::Config => &mut manifest.config,
            Self::TableMetadata => &mut manifest.table_metadata,
            Self::SchemaMetadata => &mut manifest.schema.metadata,
            Self::FieldMetadata => {
                &mut manifest
                    .schema
                    .field_by_id_mut(FieldId::from(0))
                    .unwrap()
                    .metadata
            }
        }
    }

    fn update_config(self, update: UpdateMap) -> Operation {
        let (mut config_updates, mut table_metadata_updates, mut schema_metadata_updates) =
            (None, None, None);
        let mut field_metadata_updates = HashMap::new();
        match self {
            Self::Config => config_updates = Some(update),
            Self::TableMetadata => table_metadata_updates = Some(update),
            Self::SchemaMetadata => schema_metadata_updates = Some(update),
            Self::FieldMetadata => {
                field_metadata_updates.insert(FieldId::from(0), update);
            }
        }
        Operation::UpdateConfig {
            config_updates,
            table_metadata_updates,
            schema_metadata_updates,
            field_metadata_updates,
        }
    }
}

/// A cleaned-up version hides its transaction from `check_update_config_txn`,
/// so an `UpdateConfig` compares the keys it updates at its read version and
/// at the latest one. Every map holds `k` and `other` at the read version.
/// `hidden` is the entry a cleaned-up transaction wrote: it conflicts only
/// when it is in the map the update writes to.
#[rstest::rstest]
#[case::nothing_changed(&[("k", Some("late"))], false, None, false)]
#[case::other_key_set(&[("k", Some("late"))], false, Some(("other", Some("hidden"))), false)]
#[case::other_key_deleted(&[("k", None)], false, Some(("other", None)), false)]
#[case::other_key_added(&[("k", Some("late"))], false, Some(("new", Some("hidden"))), false)]
#[case::same_key_set(&[("k", Some("late"))], false, Some(("k", Some("hidden"))), true)]
#[case::same_key_deleted(&[("k", Some("late"))], false, Some(("k", None)), true)]
#[case::deleted_key_set(&[("k", None)], false, Some(("k", Some("hidden"))), true)]
// Stricter than `upsert_key_conflict`, which lets two config deletes of one
// key through: the two manifests cannot tell a delete from a delete that
// followed another write.
#[case::deleted_key_deleted(&[("k", None)], false, Some(("k", None)), true)]
#[case::new_key_set_twice(&[("new", Some("late"))], false, Some(("new", Some("hidden"))), true)]
#[case::replace_nothing_changed(&[("k", Some("late"))], true, None, false)]
// A replacement would drop the key the hidden transaction wrote.
#[case::replace_other_key_set(&[("k", Some("late"))], true, Some(("other", Some("hidden"))), true)]
#[case::replace_other_key_deleted(&[("k", Some("late"))], true, Some(("other", None)), true)]
#[case::replace_other_key_added(&[], true, Some(("new", Some("hidden"))), true)]
#[tokio::test]
async fn test_update_config_over_missing_versions_checks_updated_keys(
    #[case] entries: &[(&str, Option<&str>)],
    #[case] replace: bool,
    #[case] hidden: Option<(&str, Option<&str>)>,
    #[case] expected: bool,
    #[values(
        UpdatedMap::Config,
        UpdatedMap::TableMetadata,
        UpdatedMap::SchemaMetadata,
        UpdatedMap::FieldMetadata
    )]
    updated: UpdatedMap,
) {
    let dataset = test_dataset(4, 2).await;
    let mut read = dataset.manifest.as_ref().clone();
    for map in UpdatedMap::ALL {
        map.of(&mut read).extend([
            ("k".to_string(), "read".to_string()),
            ("other".to_string(), "read".to_string()),
        ]);
    }
    let operation = updated.update_config(UpdateMap {
        update_entries: entries.iter().map(|&entry| entry.into()).collect(),
        replace,
    });

    for hidden_map in UpdatedMap::ALL {
        let mut latest = read.clone();
        match hidden {
            Some((key, Some(value))) => {
                hidden_map
                    .of(&mut latest)
                    .insert(key.to_string(), value.to_string());
            }
            Some((key, None)) => {
                hidden_map.of(&mut latest).remove(key);
            }
            None => {}
        }
        assert_eq!(
            super::super::missing_config::update_config_targets_changed(&operation, &read, &latest),
            expected && hidden_map == updated,
            "hidden change in {hidden_map:?}"
        );
    }
}

/// Field metadata updates are keyed by field id, so across a cleaned-up
/// version the id must still name the field the transaction read: an
/// overwrite assigns field ids again from 0. The updated field, the fields
/// that contain it and the fields nested in it must keep their ids, names
/// and kinds. A change to another field, or to the metadata or the
/// nullability of a nested one, leaves the update where it belongs.
#[rstest::rstest]
#[case::unchanged("a", "none", "a", false)]
#[case::other_field_dropped("a", "drop", "b", false)]
#[case::other_field_retyped("a", "retype", "b", false)]
#[case::other_field_renamed("a", "rename", "b", false)]
#[case::sibling_retyped("s.x", "retype", "s.y", false)]
#[case::child_metadata_set("s", "set_metadata", "s.x", false)]
#[case::nullability_relaxed("a", "relax", "a", false)]
#[case::child_nullability_relaxed("s", "relax", "s.y", false)]
#[case::dropped("a", "drop", "a", true)]
#[case::retyped("a", "retype", "a", true)]
#[case::swapped_with_same_type_field("a", "swap_ids", "b", true)]
#[case::parent_renamed("s.x", "rename", "s", true)]
// An overwrite can give a parent another id and leave the ids below it.
#[case::parent_id_changed("s.x", "new_id", "s", true)]
#[case::grandparent_id_changed("points.item.x", "new_id", "points", true)]
#[case::child_added("s", "add_child", "s", true)]
#[case::child_dropped("s", "drop_child", "s", true)]
#[case::child_retyped("s", "retype", "s.x", true)]
#[case::child_renamed("s", "rename", "s.x", true)]
#[case::child_ids_swapped("s", "swap_child_ids", "s", true)]
#[case::list_item_retyped("tags", "retype", "tags.item", true)]
// `alter_columns` gives a cast item a new id.
#[case::list_item_cast("tags", "cast", "tags.item", true)]
// An overwrite can then give the old id to another column of the old type.
#[case::list_item_cast_and_id_reused("tags", "cast_and_reuse_id", "tags.item", true)]
#[case::large_list_item_retyped("big_tags", "retype", "big_tags.item", true)]
#[case::child_added_under_list_of_structs("points", "add_child", "points.item", true)]
#[case::child_retyped_under_list_of_structs("points", "retype", "points.item.x", true)]
#[case::child_retyped_under_large_list_of_structs(
    "big_points",
    "retype",
    "big_points.item.x",
    true
)]
#[case::child_retyped_under_fixed_size_list_of_structs(
    "fixed_points",
    "retype",
    "fixed_points.item.x",
    true
)]
#[case::map_value_retyped("m", "retype", "m.entries.value", true)]
#[case::map_value_retyped_under_entries("m.entries", "retype", "m.entries.value", true)]
#[case::child_added_under_struct_map_value("sm", "add_child", "sm.entries.value", true)]
#[case::child_retyped_under_struct_map_value("sm", "retype", "sm.entries.value.v", true)]
#[case::map_value_retyped_under_list("deep", "retype", "deep.item.entries.value", true)]
#[tokio::test]
async fn test_field_metadata_update_over_missing_versions_checks_the_field(
    #[case] updated: &str,
    #[case] change: &str,
    #[case] changed: &str,
    #[case] expected_conflict: bool,
) {
    let dataset = test_dataset(4, 2).await;
    let version = dataset.manifest.version;
    let mut read = dataset.manifest.as_ref().clone();
    let int_struct =
        |name: &str| DataType::Struct(vec![Field::new(name, DataType::Int32, true)].into());
    let item = |data_type: DataType| Arc::new(Field::new("item", data_type, true));
    let map = |value: DataType| {
        let entries = vec![
            Field::new("key", DataType::Utf8, false),
            Field::new("value", value, true),
        ];
        let entries = Field::new("entries", DataType::Struct(entries.into()), false);
        DataType::Map(Arc::new(entries), false)
    };
    // `s.y` is a required field under a nullable struct.
    let s = vec![
        Field::new("x", DataType::Int32, true),
        Field::new("y", DataType::Int32, false),
    ];
    read.schema = lance_core::datatypes::Schema::try_from(&Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Int32, true),
        Field::new("s", DataType::Struct(s.into()), true),
        Field::new("tags", DataType::List(item(DataType::Int32)), true),
        Field::new("big_tags", DataType::LargeList(item(DataType::Int32)), true),
        Field::new("points", DataType::List(item(int_struct("x"))), true),
        Field::new(
            "big_points",
            DataType::LargeList(item(int_struct("x"))),
            true,
        ),
        Field::new(
            "fixed_points",
            DataType::FixedSizeList(item(int_struct("x")), 2),
            true,
        ),
        Field::new("m", map(DataType::Int32), true),
        Field::new("sm", map(int_struct("v")), true),
        Field::new("deep", DataType::List(item(map(DataType::Int32))), true),
    ]))
    .unwrap();
    let updated_id = read.schema.field(updated).unwrap().id;
    let changed_id = read.schema.field(changed).unwrap().id;

    let mut latest = read.clone();
    latest.version = version + 2;
    let next_id = FieldId::from(latest.schema.max_field_id().unwrap().get() + 1);
    match change {
        "none" => {}
        "drop" => latest.schema.fields.retain(|field| field.id != changed_id),
        "swap_ids" => {
            for field in &mut latest.schema.fields {
                if field.id == updated_id {
                    field.id = changed_id;
                } else if field.id == changed_id {
                    field.id = updated_id;
                }
            }
        }
        _ => {
            let field = latest.schema.mut_field_by_id(changed_id).unwrap();
            match change {
                "retype" | "cast" | "cast_and_reuse_id" => {
                    field.logical_type =
                        lance_core::datatypes::LogicalType::try_from(&DataType::Int64).unwrap();
                    if change != "retype" {
                        field.id = next_id;
                    }
                }
                "rename" => field.name = "renamed".to_string(),
                "new_id" => {
                    field.id = next_id;
                    for child in &mut field.children {
                        child.parent_id = next_id;
                    }
                }
                "relax" => field.nullable = true,
                "drop_child" => {
                    field.children.remove(0);
                }
                "swap_child_ids" => {
                    let (first, second) = (field.children[0].id, field.children[1].id);
                    field.children[0].id = second;
                    field.children[1].id = first;
                }
                "set_metadata" => {
                    field
                        .metadata
                        .insert("owner".to_string(), "hidden".to_string());
                }
                "add_child" => {
                    let mut child =
                        lance_core::datatypes::Field::new_arrow("added", DataType::Int32, true)
                            .unwrap();
                    child.id = next_id;
                    child.parent_id = field.id;
                    field.children.push(child);
                }
                other => panic!("unknown change: {other}"),
            }
            if change == "cast_and_reuse_id" {
                let mut reused =
                    lance_core::datatypes::Field::new_arrow("extra", DataType::Int32, true)
                        .unwrap();
                reused.id = changed_id;
                latest.schema.fields.push(reused);
            }
        }
    }
    let update = |update_entries: Vec<UpdateMapEntry>| Operation::UpdateConfig {
        config_updates: None,
        table_metadata_updates: None,
        schema_metadata_updates: None,
        field_metadata_updates: HashMap::from([(
            updated_id,
            UpdateMap {
                update_entries,
                replace: false,
            },
        )]),
    };
    let transaction =
        Transaction::new_from_version(version, update(vec![("owner", "late").into()]));

    let rebase = TransactionRebase::try_new(&dataset, transaction, None)
        .await
        .unwrap();
    // With every version at hand the transactions themselves are checked.
    rebase
        .check_missing_config_changes(&[], &read, &latest)
        .unwrap();
    let result = rebase.check_missing_config_changes(&[version + 1], &read, &latest);

    if expected_conflict {
        let error = result.unwrap_err();
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error}"
        );
        assert!(
            error
                .to_string()
                .contains(&format!("versions [{}]", version + 1)),
            "{error}"
        );
        assert!(
            error.to_string().contains("fields and keys it updates"),
            "{error}"
        );
    } else {
        result.unwrap();
    }
    // An update that sets nothing changes nothing, whatever happened to its
    // field.
    assert!(
        !super::super::missing_config::update_config_targets_changed(
            &update(vec![]),
            &read,
            &latest
        )
    );
}
