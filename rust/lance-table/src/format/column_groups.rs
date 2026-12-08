// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Persistent column-group storage placement configuration.
//!
//! Maps disjoint sets of top-level schema field IDs to registered storage bases
//! (`Manifest.base_paths`) or primary storage (`None`). Readers require no new
//! feature flag because each `DataFile` already carries its own `fields` and
//! `base_id`.

use std::collections::HashSet;

use lance_core::datatypes::{Field, Schema};
use lance_core::{Error, Result};
use lance_file::version::ConcreteFileVersion;
use serde::{Deserialize, Serialize};

use crate::format::{Fragment, Manifest};

/// Table metadata key storing persistent column-group storage placement.
pub const COLUMN_GROUPS_PLACEMENT_KEY: &str = "lance.column_groups.placement";

const PLACEMENT_VERSION: u32 = 1;

/// Specification of one column group and its target registered storage base.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ColumnGroupSpec {
    /// Human-readable group name (for example, `"hot"` or `"cold"`).
    pub name: String,
    /// Disjoint top-level Lance field IDs assigned to this group.
    pub field_ids: Vec<i32>,
    /// Optional registered non-primary base ID (`None` = primary storage).
    #[serde(default)]
    pub base_id: Option<u32>,
}

/// Persistent table-level column-group storage placement policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ColumnGroupPlacement {
    version: u32,
    /// Ordered list of configured column groups.
    pub groups: Vec<ColumnGroupSpec>,
}

/// Where to place an output file after accounting for the fragment's default base.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColumnGroupDestination {
    /// Use the base that the operation selected for this fragment.
    Inherit,
    /// Use the table's primary storage even when the fragment has another default.
    Primary,
    /// Use a registered non-primary base.
    Registered(u32),
}

impl ColumnGroupDestination {
    /// Resolve this destination to a data file's optional base ID.
    pub fn base_id(self, default_base_id: Option<u32>) -> Option<u32> {
        match self {
            Self::Inherit => default_base_id,
            Self::Primary => None,
            Self::Registered(base_id) => Some(base_id),
        }
    }
}

impl ColumnGroupSpec {
    fn destination(&self) -> ColumnGroupDestination {
        self.base_id.map_or(
            ColumnGroupDestination::Primary,
            ColumnGroupDestination::Registered,
        )
    }
}

fn holds_blob(field: &Field) -> bool {
    field.is_blob() || field.is_blob_v2() || field.children.iter().any(holds_blob)
}

impl ColumnGroupPlacement {
    /// Validate `groups` against `manifest` and serialize the table metadata value.
    pub fn prepare_metadata(manifest: &Manifest, groups: Vec<ColumnGroupSpec>) -> Result<String> {
        let placement = Self {
            version: PLACEMENT_VERSION,
            groups,
        };
        placement.validate(manifest)?;
        Ok(serde_json::to_string(&placement)?)
    }

    /// Parse and validate active column-group placement from `manifest`, if configured.
    pub fn from_manifest(manifest: &Manifest) -> Result<Option<Self>> {
        let Some(raw) = manifest.table_metadata.get(COLUMN_GROUPS_PLACEMENT_KEY) else {
            return Ok(None);
        };
        let placement: Self = serde_json::from_str(raw).map_err(|error| {
            Error::invalid_input(format!(
                "Invalid {COLUMN_GROUPS_PLACEMENT_KEY} metadata: {error}"
            ))
        })?;
        placement.validate(manifest)?;
        Ok(Some(placement))
    }

    /// Validate that every group has a unique non-empty name, disjoint non-Blob
    /// top-level field IDs, and valid registered non-primary `base_id`s.
    pub fn validate(&self, manifest: &Manifest) -> Result<()> {
        if self.version != PLACEMENT_VERSION {
            return Err(Error::not_supported(format!(
                "Column group placement version {} is not supported",
                self.version,
            )));
        }
        if manifest.data_storage_format.lance_file_format() == ConcreteFileVersion::V1 {
            return Err(Error::not_supported(
                "Column group storage placement requires V2 data files",
            ));
        }
        if self.groups.is_empty() {
            return Err(Error::invalid_input(
                "Column group placement must define at least one column group",
            ));
        }
        let mut seen_names = HashSet::with_capacity(self.groups.len());
        let mut seen_fields = HashSet::new();
        for group in &self.groups {
            if group.name.trim().is_empty() {
                return Err(Error::invalid_input("Column group name cannot be empty"));
            }
            if !seen_names.insert(group.name.as_str()) {
                return Err(Error::invalid_input(format!(
                    "Duplicate column group name '{}'",
                    group.name
                )));
            }
            if group.field_ids.is_empty() {
                return Err(Error::invalid_input(format!(
                    "Column group '{}' must include at least one field ID",
                    group.name
                )));
            }
            if let Some(base_id) = group.base_id {
                if base_id == 0 {
                    return Err(Error::invalid_input(format!(
                        "Column group '{}' cannot use base ID 0; omit base_id for primary storage",
                        group.name
                    )));
                }
                if !manifest.base_paths.contains_key(&base_id) {
                    return Err(Error::invalid_input(format!(
                        "Column group '{}' references unregistered base ID {base_id}",
                        group.name
                    )));
                }
            }
            for &field_id in &group.field_ids {
                let Some(field) = manifest
                    .schema
                    .fields
                    .iter()
                    .find(|field| field.id == field_id)
                else {
                    return Err(Error::invalid_input(format!(
                        "Column group '{}' references field ID {field_id}, which is not a top-level schema field",
                        group.name
                    )));
                };
                if group.base_id.is_some() && holds_blob(field) {
                    return Err(Error::not_supported(format!(
                        "Column group '{}' cannot place Blob column '{}' (field ID {field_id}) in external base {:?}",
                        group.name, field.name, group.base_id
                    )));
                }
                if !seen_fields.insert(field_id) {
                    return Err(Error::invalid_input(format!(
                        "Top-level field ID {field_id} is assigned to more than one column group"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Resolve the ordered groups and their storage destinations for `schema`.
    ///
    /// Unassigned top-level fields form a trailing group that inherits the
    /// fragment's default base. Hidden spilled row-lineage fields are attached
    /// to the first group.
    pub fn resolve_groups_for_schema(
        &self,
        schema: &Schema,
    ) -> Vec<(Vec<i32>, ColumnGroupDestination)> {
        let mut present_top_level: HashSet<i32> = schema
            .fields
            .iter()
            .filter(|field| field.id >= 0)
            .map(|field| field.id)
            .collect();
        let hidden_lineage: Vec<i32> = schema
            .fields
            .iter()
            .filter(|field| field.id < 0)
            .map(|field| field.id)
            .collect();

        let mut resolved = Vec::with_capacity(self.groups.len() + 1);
        for group in &self.groups {
            let mut ids = Vec::with_capacity(group.field_ids.len());
            for &id in &group.field_ids {
                if present_top_level.remove(&id) {
                    ids.push(id);
                }
            }
            if !ids.is_empty() {
                resolved.push((ids, group.destination()));
            }
        }
        if !present_top_level.is_empty() {
            let unassigned: Vec<i32> = schema
                .fields
                .iter()
                .filter(|field| present_top_level.contains(&field.id))
                .map(|field| field.id)
                .collect();
            if !unassigned.is_empty() {
                resolved.push((unassigned, ColumnGroupDestination::Inherit));
            }
        }
        if !hidden_lineage.is_empty()
            && let Some((first_fields, _)) = resolved.first_mut()
        {
            first_fields.extend(hidden_lineage);
        }
        resolved
    }

    /// Resolve the destination for a write that stages exactly one column file.
    /// Returns an error if the fields span more than one group.
    pub fn destination_for_file(&self, field_ids: &[i32]) -> Result<ColumnGroupDestination> {
        let group_for = |field_id| {
            self.groups
                .iter()
                .position(|group| group.field_ids.contains(field_id))
        };
        let group_index = field_ids.first().and_then(group_for);
        if !field_ids.iter().all(|id| group_for(id) == group_index) {
            return Err(Error::invalid_input(format!(
                "Column file contains fields from multiple placement groups: {field_ids:?}"
            )));
        }
        Ok(
            group_index.map_or(ColumnGroupDestination::Inherit, |index| {
                self.groups[index].destination()
            }),
        )
    }

    /// Return true when `fragment`'s live data files already match this
    /// column-group layout (exact column groups and `base_id`s).
    pub fn fragment_matches_layout(&self, schema: &Schema, fragment: &Fragment) -> bool {
        let expected = self.resolve_groups_for_schema(schema);
        // File metadata can omit structural parents that have no physical column.
        // Reconstruct the same logical coverage that readers use.
        let live_files: Vec<_> = fragment
            .files
            .iter()
            .filter_map(|file| {
                let field_ids = file.schema(schema).field_ids();
                (!field_ids.is_empty()).then_some((field_ids, file.base_id))
            })
            .collect();
        if live_files.len() != expected.len() {
            return false;
        }
        for (group_top_ids, destination) in &expected {
            let expected_ids = schema.project_by_ids(group_top_ids, true).field_ids();
            let matched = live_files.iter().any(|(field_ids, base_id)| {
                field_ids == &expected_ids
                    && (*destination == ColumnGroupDestination::Inherit
                        || *base_id == destination.base_id(None))
            });
            if !matched {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};

    use super::*;
    use crate::format::overlay::TOMBSTONE_FIELD_ID;
    use crate::format::{BasePath, DataFile, DataStorageFormat};

    fn sample_manifest() -> Manifest {
        let arrow = ArrowSchema::new(vec![
            ArrowField::new("doc_id", DataType::Int64, false),
            ArrowField::new("collection", DataType::Utf8, false),
            ArrowField::new("full_text", DataType::Utf8, false),
            ArrowField::new("extra", DataType::Int32, true),
        ]);
        let mut manifest = Manifest::new(
            Schema::try_from(&arrow).unwrap(),
            Arc::new(vec![]),
            DataStorageFormat::default(),
            HashMap::new(),
        );
        manifest.base_paths.insert(
            1,
            BasePath::new(1, "memory://hot".into(), Some("hot".into()), true),
        );
        manifest.base_paths.insert(
            2,
            BasePath::new(2, "memory://cold".into(), Some("cold".into()), true),
        );
        manifest
    }

    #[test]
    fn test_column_group_validation_and_resolution() {
        let mut manifest = sample_manifest();
        let doc_id = manifest.schema.field("doc_id").unwrap().id;
        let collection = manifest.schema.field("collection").unwrap().id;
        let full_text = manifest.schema.field("full_text").unwrap().id;
        let extra = manifest.schema.field("extra").unwrap().id;

        let encoded = ColumnGroupPlacement::prepare_metadata(
            &manifest,
            vec![
                ColumnGroupSpec {
                    name: "hot".into(),
                    field_ids: vec![doc_id, collection],
                    base_id: Some(1),
                },
                ColumnGroupSpec {
                    name: "cold".into(),
                    field_ids: vec![full_text],
                    base_id: Some(2),
                },
            ],
        )
        .unwrap();
        manifest
            .table_metadata
            .insert(COLUMN_GROUPS_PLACEMENT_KEY.into(), encoded);

        let placement = ColumnGroupPlacement::from_manifest(&manifest)
            .unwrap()
            .unwrap();
        let resolved = placement.resolve_groups_for_schema(&manifest.schema);
        assert_eq!(
            resolved,
            vec![
                (
                    vec![doc_id, collection],
                    ColumnGroupDestination::Registered(1)
                ),
                (vec![full_text], ColumnGroupDestination::Registered(2)),
                (vec![extra], ColumnGroupDestination::Inherit),
            ]
        );
        assert_eq!(
            placement.destination_for_file(&[full_text]).unwrap(),
            ColumnGroupDestination::Registered(2)
        );
        let mixed = placement
            .destination_for_file(&[doc_id, full_text])
            .unwrap_err();
        assert!(matches!(mixed, Error::InvalidInput { .. }));
        assert!(mixed.to_string().contains("multiple placement groups"));
        assert_eq!(
            placement.destination_for_file(&[extra]).unwrap(),
            ColumnGroupDestination::Inherit
        );
        assert_eq!(ColumnGroupDestination::Inherit.base_id(Some(1)), Some(1));
        assert_eq!(ColumnGroupDestination::Primary.base_id(Some(1)), None);

        // Matching multi-file fragment vs non-matching single-file fragment.
        let mut split_frag = Fragment::new(0);
        split_frag.files = vec![
            DataFile::new(
                "h.lance",
                vec![doc_id, collection],
                vec![0, 1],
                ConcreteFileVersion::V2_1,
                None,
                Some(1),
            ),
            DataFile::new(
                "c.lance",
                vec![full_text],
                vec![0],
                ConcreteFileVersion::V2_1,
                None,
                Some(2),
            ),
            DataFile::new(
                "e.lance",
                vec![extra],
                vec![0],
                ConcreteFileVersion::V2_1,
                None,
                None,
            ),
        ];
        assert!(placement.fragment_matches_layout(&manifest.schema, &split_frag));

        let mut single_frag = Fragment::new(1);
        single_frag.files = vec![DataFile::new(
            "all.lance",
            vec![doc_id, collection, full_text, extra],
            vec![0, 1, 2, 3],
            ConcreteFileVersion::V2_1,
            None,
            None,
        )];
        assert!(!placement.fragment_matches_layout(&manifest.schema, &single_frag));

        // Duplicate field ID rejected.
        let dup_err = ColumnGroupPlacement::prepare_metadata(
            &manifest,
            vec![
                ColumnGroupSpec {
                    name: "a".into(),
                    field_ids: vec![doc_id],
                    base_id: Some(1),
                },
                ColumnGroupSpec {
                    name: "b".into(),
                    field_ids: vec![doc_id],
                    base_id: Some(2),
                },
            ],
        )
        .unwrap_err();
        assert!(dup_err.to_string().contains("more than one column group"));
    }

    #[test]
    fn test_nested_column_group_layout_uses_logical_coverage() {
        let arrow = ArrowSchema::new(vec![
            ArrowField::new(
                "payload",
                DataType::Struct(
                    vec![
                        ArrowField::new("left", DataType::Int32, true),
                        ArrowField::new("right", DataType::Int32, true),
                    ]
                    .into(),
                ),
                true,
            ),
            ArrowField::new("score", DataType::Int32, false),
        ]);
        let schema = Schema::try_from(&arrow).unwrap();
        let payload = schema.field("payload").unwrap();
        let left_id = payload.children[0].id;
        let right_id = payload.children[1].id;
        let score_id = schema.field("score").unwrap().id;
        let placement = ColumnGroupPlacement {
            version: PLACEMENT_VERSION,
            groups: vec![ColumnGroupSpec {
                name: "cold".into(),
                field_ids: vec![payload.id],
                base_id: Some(2),
            }],
        };
        let payload_file = |field_ids, column_indices| {
            DataFile::new(
                "payload.lance",
                field_ids,
                column_indices,
                ConcreteFileVersion::V2_1,
                None,
                Some(2),
            )
        };
        let mut fragment = Fragment::new(0);
        fragment.files = vec![
            payload_file(vec![left_id, right_id], vec![0, 1]),
            DataFile::new(
                "score.lance",
                vec![score_id],
                vec![0],
                ConcreteFileVersion::V2_1,
                None,
                Some(1),
            ),
            DataFile::new(
                "tombstoned.lance",
                vec![TOMBSTONE_FIELD_ID],
                vec![0],
                ConcreteFileVersion::V2_1,
                None,
                None,
            ),
        ];
        assert!(placement.fragment_matches_layout(&schema, &fragment));

        fragment.files[0].base_id = None;
        assert!(!placement.fragment_matches_layout(&schema, &fragment));

        // Older metadata can include the parent with no mapped column.
        fragment.files[0] = payload_file(vec![payload.id, left_id, right_id], vec![-1, 0, 1]);
        assert!(placement.fragment_matches_layout(&schema, &fragment));

        fragment.files[0].column_indices = vec![-1, 0, -1].into();
        assert!(!placement.fragment_matches_layout(&schema, &fragment));
    }
}
