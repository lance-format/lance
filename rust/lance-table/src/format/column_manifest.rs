// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Column-group manifests (unstable).
//!
//! The data files of a group of columns can live in a separate, immutable
//! [`ColumnManifest`] referenced from the root [`Manifest`] through a
//! [`ColumnManifestRef`]. The root manifest keeps the row dimension (fragment
//! ids, row counts, deletion files, row-id metadata, schema, indexes), while
//! the group manifests keep only the data files of their columns.
//!
//! This module is format + in-memory transformation only. Persisting the group
//! objects and reassembling them on open is the IO layer's job.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use lance_core::datatypes::{Field, Schema};
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};

use super::column_group::validate_column_group_state;
use super::pb;
use super::{ColumnGroupDefinition, DataFile, Fragment, IndexMetadata, Manifest};

/// Directory under the dataset root that holds column-group manifests.
pub const COLUMN_MANIFESTS_DIR: &str = "_column_manifests";

/// Manifest-config key that enables column groups and sets the target number of
/// top-level fields per packed group.
pub const COLUMN_GROUPS_PACK_SIZE_KEY: &str = "lance.column_groups.pack_size";

/// Field metadata key naming the business column group (a label family).
pub const COLUMN_GROUP_NAME_KEY: &str = "lance.column_group";
/// Field metadata key naming the version/generation of a business column group.
pub const COLUMN_GROUP_VERSION_KEY: &str = "lance.column_group_version";

/// The business column group a field declares, if any.
pub fn field_column_group(field: &Field) -> Option<(String, String)> {
    let name = field.metadata.get(COLUMN_GROUP_NAME_KEY)?.clone();
    let version = field
        .metadata
        .get(COLUMN_GROUP_VERSION_KEY)
        .cloned()
        .unwrap_or_default();
    Some((name, version))
}

/// Target number of groups for a table created without an explicit width.
pub const DEFAULT_COLUMN_GROUPS_TARGET: usize = 16;
/// Smallest width the default derivation will pick.
pub const MIN_DEFAULT_COLUMN_GROUP_PACK_SIZE: usize = 8;
/// Largest width the default derivation will pick.
pub const MAX_DEFAULT_COLUMN_GROUP_PACK_SIZE: usize = 128;
/// Physical-column budget used to narrow wide nested groups.
pub const DEFAULT_COLUMN_GROUP_LEAF_BUDGET: usize = 256;

/// Largest number of data files the writer opens for one fragment.
///
/// A grouped fragment holds one file per group plus at most one root file for
/// blob and spilled-lineage columns. The limit applies when a layout is
/// derived or changed (a new table, the first write into an empty table, or an
/// explicit regroup); a persisted layout is always honored, so maintenance
/// never silently stops writing the groups it was given. 256 covers every
/// default width (8 through 128) for tables up to 2,048 columns.
///
/// Schema evolution through `add_columns` adds groups through explicit group
/// actions rather than the writer and enforces the same limit. A persisted
/// layout is honored by later writes; an explicit regroup must produce a
/// result within the limit and may split or merge groups to do so.
pub const MAX_COLUMN_GROUP_FILES_PER_FRAGMENT: usize = 256;

/// Pick a starting `pack_size` for a newly created table.
///
/// The width is a power of two that targets about
/// [`DEFAULT_COLUMN_GROUPS_TARGET`] groups, narrowed when the average
/// top-level column expands to many physical columns (structs/lists) so a
/// group stays near [`DEFAULT_COLUMN_GROUP_LEAF_BUDGET`] leaves. This is a
/// heuristic: the actual groups are defined by the `field_ids` of the
/// committed column manifests and do not change when this value is changed.
pub fn default_column_group_pack_size(schema: &Schema) -> usize {
    let top_level = schema.fields.len().max(1);
    let leaves = schema
        .fields
        .iter()
        .map(leaf_column_count)
        .sum::<usize>()
        .max(1);
    let raw = top_level.div_ceil(DEFAULT_COLUMN_GROUPS_TARGET).max(1);
    let target = nearest_power_of_two(raw);
    let average_leaves = leaves.div_ceil(top_level);
    let leaf_bound = (DEFAULT_COLUMN_GROUP_LEAF_BUDGET / average_leaves).max(1);
    target.min(leaf_bound).clamp(
        MIN_DEFAULT_COLUMN_GROUP_PACK_SIZE,
        MAX_DEFAULT_COLUMN_GROUP_PACK_SIZE,
    )
}

fn leaf_column_count(field: &Field) -> usize {
    if field.children.is_empty() {
        1
    } else {
        field.children.iter().map(leaf_column_count).sum()
    }
}

fn nearest_power_of_two(value: usize) -> usize {
    if value <= 1 {
        return 1;
    }
    let upper = value.next_power_of_two();
    let lower = upper / 2;
    if value - lower <= upper - value {
        lower
    } else {
        upper
    }
}

/// Manifest-config key that moves field definitions out of the root manifest
/// and into the column-group objects, leaving an ordered top-level field
/// directory in the root. Only meaningful with column groups enabled.
pub const COLUMN_GROUPS_SHARD_SCHEMA_KEY: &str = "lance.column_groups.shard_schema";

/// `table_metadata` key of the upstream `#12148` column-group placement policy.
///
/// On the column-group layout (B layout) the
/// [`ColumnGroupDefinition`]s are the single placement authority: each group's
/// `base_id` places its data, group object and co-located indices. A B-layout
/// table that also carries this policy would have two placement authorities
/// that could disagree, so the key is refused on B-layout tables and left to
/// `#12148` (not interpreted as definitions) on the legacy layout.
pub const COLUMN_GROUP_PLACEMENT_POLICY_KEY: &str = "lance.column_groups.placement";

/// Default packing when a dataset already has group refs but the config key is
/// absent (for example a dataset written by a newer client that later removed
/// the key).
pub const DEFAULT_COLUMN_GROUP_PACK_SIZE: usize = 8;

/// Reference from the root manifest to one column-group manifest.
///
/// The reference is only a storage pointer: the
/// [`super::ColumnGroupDefinition`] with the same `group_id` is the authority
/// for the group's members and data base. It carries neither.
#[derive(Debug, Clone, PartialEq, DeepSizeOf)]
pub struct ColumnManifestRef {
    /// Identifier of the group, unique within the dataset and matching the
    /// definition with this id. Zero is a valid id.
    pub group_id: u32,
    /// Path of the group manifest relative to the base root of its group
    /// definition (the dataset root when that definition's `base_id` is
    /// `None`), for example `_column_manifests/ab/abcdef....manifest`.
    pub manifest_path: String,
    /// Size of the group manifest object, when known. Storing it here avoids a
    /// HEAD request before every read.
    pub manifest_size: Option<u64>,
    /// Whether this group manifest currently owns index metadata.
    ///
    /// `None` is the compatibility state for manifests written before this
    /// hint existed; commit bookkeeping then has to inspect the group.
    pub has_indices: Option<bool>,
}

impl From<&ColumnManifestRef> for pb::ColumnManifestRef {
    fn from(r: &ColumnManifestRef) -> Self {
        Self {
            group_id: Some(r.group_id),
            manifest_path: r.manifest_path.clone(),
            manifest_size: r.manifest_size,
            has_indices: r.has_indices,
        }
    }
}

impl TryFrom<pb::ColumnManifestRef> for ColumnManifestRef {
    type Error = Error;

    fn try_from(p: pb::ColumnManifestRef) -> Result<Self> {
        // `group_id` is optional on the wire because zero is a valid id:
        // absence is corrupt, not zero.
        let group_id = p.group_id.ok_or_else(|| {
            Error::corrupt_file_named("manifest", "column manifest ref does not set group_id")
        })?;
        Ok(Self {
            group_id,
            manifest_path: p.manifest_path,
            manifest_size: p.manifest_size,
            has_indices: p.has_indices,
        })
    }
}

/// The files of one column group within one table fragment. The fragment
/// itself (row count, deletion file, row ids) stays in the root manifest.
#[derive(Debug, Clone, PartialEq, DeepSizeOf)]
pub struct ColumnFragmentData {
    pub fragment_id: u64,
    pub files: Vec<DataFile>,
}

impl From<&ColumnFragmentData> for pb::ColumnFragmentData {
    fn from(c: &ColumnFragmentData) -> Self {
        Self {
            fragment_id: c.fragment_id,
            files: c.files.iter().map(Into::into).collect(),
        }
    }
}

impl TryFrom<pb::ColumnFragmentData> for ColumnFragmentData {
    type Error = Error;

    fn try_from(p: pb::ColumnFragmentData) -> Result<Self> {
        Ok(Self {
            fragment_id: p.fragment_id,
            files: p
                .files
                .into_iter()
                .map(DataFile::try_from)
                .collect::<Result<Vec<_>>>()?,
        })
    }
}

/// One immutable column-group manifest.
#[derive(Debug, Clone, PartialEq, DeepSizeOf)]
pub struct ColumnManifest {
    pub group_id: u32,
    pub field_ids: Vec<i32>,
    /// One entry per fragment that has files for this group, ordered by
    /// fragment id.
    pub fragments: Vec<ColumnFragmentData>,
    /// Definitions of this group's top-level fields and their descendants.
    ///
    /// Present when the root omits the schema (schema sharding) or when the
    /// group owns a struct or list, whose files store leaf column ids that
    /// cannot be resolved to the group without the definitions. Empty for a
    /// flat group in the legacy layout, where the root carries the schema.
    pub fields: Vec<Field>,
    /// Index segments owned by this group. Their files live on the group's
    /// base; the root manifest only carries global indices.
    pub indices: Vec<IndexMetadata>,
}

impl ColumnManifest {
    /// Structural validation: field ids present, fragments strictly ordered by
    /// id, and every file covers only this group's fields.
    ///
    /// A file records physical column ids, so when the group carries its field
    /// definitions they are resolved to the owning top-level field first. The
    /// legacy layout (definitions in the root) only groups flat columns, whose
    /// ids are already top-level.
    pub fn validate(&self) -> Result<()> {
        if self.field_ids.is_empty() {
            return Err(Error::invalid_input(
                "column manifest must list at least one field id",
            ));
        }
        // `group_id` is an opaque group identity assigned by the writer and
        // checked against the root definition; it is deliberately not derived
        // from the member field ids (zero is valid, ids need not be the
        // smallest member). The root's definitions/refs validation owns that
        // cross-check.
        for pair in self.fragments.windows(2) {
            if pair[0].fragment_id >= pair[1].fragment_id {
                return Err(Error::invalid_input(format!(
                    "column manifest fragments must be sorted by fragment id ({} >= {})",
                    pair[0].fragment_id, pair[1].fragment_id
                )));
            }
        }
        let fields: HashSet<i32> = self.field_ids.iter().copied().collect();
        let owners = (!self.fields.is_empty()).then(|| top_level_owner_map(&self.fields));
        for fragment in &self.fragments {
            for file in &fragment.files {
                for field in file.fields.iter() {
                    let owner = match &owners {
                        Some(owners) => *owners.get(field).ok_or_else(|| {
                            Error::invalid_input(format!(
                                "file '{}' covers field {field}, which is not defined in column \
                                 group {}",
                                file.path, self.group_id
                            ))
                        })?,
                        None => *field,
                    };
                    if !fields.contains(&owner) {
                        return Err(Error::invalid_input(format!(
                            "file '{}' covers fields {:?} outside column group {}",
                            file.path, file.fields, self.group_id
                        )));
                    }
                }
            }
        }
        if !self.fields.is_empty() {
            let top_level: HashSet<i32> = self.fields.iter().map(|field| field.id).collect();
            if top_level != fields {
                return Err(Error::invalid_input(format!(
                    "column manifest {} carries field definitions {:?} that do not match its field ids {:?}",
                    self.group_id, top_level, self.field_ids
                )));
            }
        }
        Ok(())
    }
}

impl From<&ColumnManifest> for pb::ColumnManifest {
    fn from(m: &ColumnManifest) -> Self {
        Self {
            group_id: m.group_id,
            field_ids: m.field_ids.clone(),
            fragments: m.fragments.iter().map(Into::into).collect(),
            // `fields` is a flat, pre-order protobuf list: a top-level field is
            // followed by its descendants. Flatten each subtree, not just the
            // top-level node.
            fields: m
                .fields
                .iter()
                .flat_map(|field| lance_file::datatypes::Fields::from(field).0)
                .collect(),
            indices: m.indices.iter().map(Into::into).collect(),
        }
    }
}

impl TryFrom<pb::ColumnManifest> for ColumnManifest {
    type Error = Error;

    fn try_from(p: pb::ColumnManifest) -> Result<Self> {
        let fields = if p.fields.is_empty() {
            Vec::new()
        } else {
            let schema = Schema::try_from(lance_file::datatypes::FieldsWithMeta {
                fields: lance_file::datatypes::Fields(p.fields),
                metadata: Default::default(),
            })?;
            schema.fields
        };
        let manifest = Self {
            group_id: p.group_id,
            field_ids: p.field_ids,
            fragments: p
                .fragments
                .into_iter()
                .map(ColumnFragmentData::try_from)
                .collect::<Result<Vec<_>>>()?,
            fields,
            indices: p
                .indices
                .into_iter()
                .map(IndexMetadata::try_from)
                .collect::<Result<Vec<_>>>()?,
        };
        manifest.validate()?;
        Ok(manifest)
    }
}

/// The result of splitting a full manifest for persistence.
///
/// `root` is a copy of the input manifest with the grouped data files removed
/// and the group refs attached (with empty paths for the caller to fill in
/// after writing each group object). `groups` are the group manifests, in the
/// same order as `root.column_manifests`.
#[derive(Debug, Clone)]
pub struct ColumnGroupSplit {
    pub root: Manifest,
    pub groups: Vec<ColumnManifest>,
}

impl Manifest {
    /// The configured packing size, if column groups are enabled.
    pub fn column_groups_pack_size(&self) -> Result<Option<usize>> {
        let Some(raw) = self.config.get(COLUMN_GROUPS_PACK_SIZE_KEY) else {
            return Ok(None);
        };
        let pack_size: usize = raw.parse().map_err(|_| {
            Error::invalid_input(format!(
                "invalid {COLUMN_GROUPS_PACK_SIZE_KEY} value '{raw}': expected a positive integer"
            ))
        })?;
        if pack_size == 0 {
            return Err(Error::invalid_input(format!(
                "invalid {COLUMN_GROUPS_PACK_SIZE_KEY} value '0': expected a positive integer"
            )));
        }
        Ok(Some(pack_size))
    }

    /// Whether the root manifest omits `fields` and carries only the top-level
    /// field directory, with field definitions in the column-group objects.
    pub fn column_groups_shard_schema(&self) -> bool {
        self.config
            .get(COLUMN_GROUPS_SHARD_SCHEMA_KEY)
            .is_some_and(|value| value == "true")
            // Dictionary-encoded fields need their dictionaries populated from
            // the manifest object; that happens before groups are assembled, so
            // keep the full schema when any are present.
            && !self.schema.has_dictionary_types()
    }

    /// Look up a top-level field id by name in a sharded root's directory.
    ///
    /// Returns `None` on the legacy layout, where `schema` is authoritative.
    pub fn directory_field_id(&self, name: &str) -> Option<i32> {
        self.schema_directory
            .iter()
            .find(|(entry_name, _)| entry_name == name)
            .map(|(_, id)| *id)
    }

    /// Validate the manifest's persisted group state.
    ///
    /// Definitions are authoritative for identity, membership and data base:
    /// when present they must match the refs one-to-one by `group_id` and their
    /// members must be top-level schema fields. The refs contribute only their
    /// pointer fields (unique group id and safe, distinct manifest path).
    pub fn validate_column_group_refs(&self) -> Result<()> {
        validate_column_group_state(self)
    }

    /// The persisted layout's field sets, for maintenance passes that must keep
    /// the groups unchanged.
    ///
    /// Membership comes solely from the authoritative definitions: nothing is
    /// packed by width and no field is added to a group here. Fields outside
    /// the definitions stay ungrouped at the root (the strict split leaves them
    /// there; the write rules decide whether the layout allows that). A
    /// manifest with no group state has no groups to preserve.
    pub fn column_group_field_sets_preserving_groups(&self) -> Result<Vec<Vec<i32>>> {
        Ok(groups_from_definitions_b_layout(self)?
            .into_iter()
            .map(|group| group.definition.field_ids)
            .collect())
    }

    /// Split this manifest into a persistable root plus per-group manifests.
    ///
    /// The persisted definitions are the only authority for the B layout: every
    /// group's membership, identity and data base comes from its definition,
    /// fields not covered by any definition stay ungrouped at the root, and no
    /// group is derived from field metadata, a pack width or the physical
    /// files. `pack_size` is validated but no longer affects the split: a plain
    /// (L0) table has no groups to persist and returns `None`.
    ///
    /// Files whose fields are all inside one group move into that group; a file
    /// that spans groups, covers an ungrouped field, or is a blob or spilled
    /// lineage file stays in the root. Every definition is persisted, even when
    /// none of its files can move (an empty S2 group), so group identity, bases
    /// and the high-water mark survive.
    ///
    /// Returns `None` when the manifest has no persisted groups (a plain table
    /// or an empty B layout), so an ungrouped dataset keeps the plain manifest
    /// format.
    pub fn split_for_storage(&self, pack_size: usize) -> Result<Option<ColumnGroupSplit>> {
        if pack_size == 0 {
            return Err(Error::invalid_input(
                "column group pack size must be at least 1",
            ));
        }
        // A table is already in the B layout once it carries group state: the
        // layout flag is sticky, so an empty layout (every group dropped, high
        // water kept) must not be treated as a plain table and re-grouped from
        // its files. The pack size no longer derives groups: a plain table
        // stays plain until a grouped create/overwrite/regroup gives it explicit
        // definitions.
        if !self.has_column_groups() {
            return Ok(None);
        }
        let planned = groups_from_definitions_b_layout(self)?;
        if planned.is_empty() {
            // Empty B layout (every group dropped or a restore onto a
            // pre-group snapshot): uncovered fields stay ungrouped at the
            // root, so there is nothing to persist as groups.
            return Ok(None);
        }
        // Schema sharding lists every top-level field in the root directory, so
        // every field must be carried by a group; a sharded B layout with an
        // uncovered field cannot be persisted.
        if self.column_groups_shard_schema() {
            let covered: HashSet<i32> = planned
                .iter()
                .flat_map(|group| group.definition.field_ids.iter().copied())
                .collect();
            let mut missing: Vec<i32> = self
                .schema
                .fields
                .iter()
                .map(|field| field.id)
                .filter(|field| !covered.contains(field))
                .collect();
            if !missing.is_empty() {
                missing.sort_unstable();
                return Err(Error::invalid_input(format!(
                    "column-group layout has schema sharding enabled, so every top-level \
                     field must belong to a group; uncovered fields: {missing:?}"
                )));
            }
        }
        self.split_with_groups(planned)
    }

    /// Build the persistable root and group manifests for `groups`.
    ///
    /// Every planned group already carries its authoritative definition: the
    /// split never invents an id, derives a name/version from field metadata,
    /// or rewrites a base from the files it moves. Group members are exactly
    /// their definition's `field_ids`.
    fn split_with_groups(&self, groups: Vec<PlannedGroup>) -> Result<Option<ColumnGroupSplit>> {
        let schema_ids = top_level_field_ids(&self.schema);
        let mut seen = HashSet::new();
        for group in &groups {
            let fields = &group.definition.field_ids;
            if fields.is_empty() {
                return Err(Error::invalid_input(format!(
                    "column group {} has no field ids",
                    group.definition.group_id
                )));
            }
            for field in fields {
                if !schema_ids.contains(field) {
                    return Err(Error::invalid_input(format!(
                        "column group {} lists field {field} which is not a top-level schema field",
                        group.definition.group_id
                    )));
                }
                if !seen.insert(*field) {
                    return Err(Error::invalid_input(format!(
                        "field {field} is listed in more than one column group"
                    )));
                }
            }
        }

        let mut field_to_group: HashMap<i32, usize> = HashMap::new();
        for (group_idx, group) in groups.iter().enumerate() {
            for field in &group.definition.field_ids {
                field_to_group.insert(*field, group_idx);
            }
        }
        // Blob files carry sidecars and are not repackable yet. Leave them in
        // the root rather than moving them into a group the reader cannot
        // reconstruct from the same layout.
        let blob_fields = self
            .schema
            .fields
            .iter()
            .filter(|field| field_contains_blob(field))
            .map(|field| field.id)
            .collect::<HashSet<_>>();

        let owners = top_level_owner_map(&self.schema.fields);

        let shard_schema = self.column_groups_shard_schema();
        // A group that owns a struct or list stores leaf column ids in its
        // files. Carry its field definitions either way so the group manifest
        // can resolve those ids without the root schema.
        let nested_top_level: HashSet<i32> = self
            .schema
            .fields
            .iter()
            .filter(|field| !field.children.is_empty())
            .map(|field| field.id)
            .collect();
        let carry_definitions =
            |fields: &[i32]| shard_schema || fields.iter().any(|id| nested_top_level.contains(id));
        let mut models: Vec<ColumnManifest> = groups
            .iter()
            .map(|group| ColumnManifest {
                group_id: group.definition.group_id,
                field_ids: group.definition.field_ids.clone(),
                fragments: Vec::new(),
                fields: if carry_definitions(&group.definition.field_ids) {
                    self.schema
                        .fields
                        .iter()
                        .filter(|field| group.definition.field_ids.contains(&field.id))
                        .cloned()
                        .collect()
                } else {
                    Vec::new()
                },
                indices: Vec::new(),
            })
            .collect();

        let mut new_fragments = Vec::with_capacity(self.fragments.len());
        for fragment in self.fragments.iter() {
            let mut per_group: HashMap<usize, Vec<DataFile>> = HashMap::new();
            let mut root_files = Vec::with_capacity(fragment.files.len());
            for file in &fragment.files {
                // Blob sidecars are not repackable, and a file covering a
                // top-level nested field inherits that field's blob status.
                let Some(tops) = file_top_level_fields(file, &owners) else {
                    root_files.push(file.clone());
                    continue;
                };
                if tops.iter().any(|field| blob_fields.contains(field)) {
                    root_files.push(file.clone());
                    continue;
                }
                match group_of_file(file, &field_to_group, &owners) {
                    Some(group_idx) => {
                        let definition = &groups[group_idx].definition;
                        // The definition owns the data base: a group's files
                        // must already live on it. Moving a group's data is an
                        // explicit Q4 `move_column_group` or 3A regroup, not a
                        // silent base rewrite during publish.
                        if file.base_id != definition.base_id {
                            return Err(Error::invalid_input(format!(
                                "data file '{}' covers fields of column group {} but lives on {} \
                                 while its definition places the group's data on {}; move the \
                                 group's data to its definition base with move_column_group \
                                 (Q4) or an explicit RegroupColumnGroupsRequest, or declare the \
                                 group on that base explicitly",
                                file.path,
                                definition.group_id,
                                describe_data_base(file.base_id),
                                describe_data_base(definition.base_id),
                            )));
                        }
                        per_group.entry(group_idx).or_default().push(file.clone());
                    }
                    None => root_files.push(file.clone()),
                }
            }
            for (group_idx, files) in per_group {
                models[group_idx].fragments.push(ColumnFragmentData {
                    fragment_id: fragment.id,
                    files,
                });
            }
            let mut root_fragment = fragment.clone();
            root_fragment.files = root_files;
            new_fragments.push(root_fragment);
        }

        for model in &mut models {
            model.fragments.sort_by_key(|f| f.fragment_id);
            model.validate()?;
        }

        // Definitions survive exactly as the manifest carried them, even when
        // no file can move: every group is persisted as an empty (S2) object
        // and all files stay at the root. This preserves action-assigned group
        // ids, names, versions, bases and the high-water mark, and keeps
        // spanning or root-only files read-compatible instead of silently
        // dropping the groups (design §7.1/§7.4).
        let mut root = self.clone();
        root.fragments = Arc::new(new_fragments);
        root.column_groups = groups
            .iter()
            .map(|group| group.definition.clone())
            .collect();
        root.column_manifests = groups
            .iter()
            .map(|group| ColumnManifestRef {
                group_id: group.definition.group_id,
                // The caller writes the object and fills the path.
                manifest_path: String::new(),
                manifest_size: None,
                has_indices: None,
            })
            .collect();
        // Carry the inherited mark forward: the new mark is the maximum of the
        // previous mark and every group id in this split, so it never decreases.
        root.max_column_group_id = root.column_group_high_water();
        validate_column_group_state(&root)?;
        Ok(Some(ColumnGroupSplit {
            root,
            groups: models,
        }))
    }

    /// Build a partial manifest holding only the files that serve `field_ids`.
    ///
    /// Used by projection-scoped readers: the root keeps its fragments and
    /// overlays, but `Fragment::files` is narrowed to root files that intersect
    /// the projection plus the selected groups' files. The manifest is only
    /// valid for reading those fields; write paths must not use it.
    pub fn assemble_projected(
        &self,
        groups: &[ColumnManifest],
        field_ids: &HashSet<i32>,
    ) -> Result<Self> {
        // The definitions are the membership authority for loaded group
        // objects too; a projection must not read an object that describes a
        // different group than the root definitions.
        self.validate_loaded_group_definitions(groups)?;
        // Resolve physical column ids to their top-level owner: a struct or
        // list file carries leaf ids, not the projected field id. A sharded
        // root has no schema of its own, so the loaded groups supply it.
        let owners = if self.schema.fields.is_empty() {
            let mut owners = HashMap::new();
            for group in groups {
                owners.extend(top_level_owner_map(&group.fields));
            }
            owners
        } else {
            top_level_owner_map(&self.schema.fields)
        };
        let serves_projection = |file: &DataFile| {
            file_known_top_level_fields(file, &owners)
                .iter()
                .any(|field| field_ids.contains(field))
        };
        let mut fragments: Vec<Fragment> = Vec::with_capacity(self.fragments.len());
        for previous in self.fragments.iter() {
            let mut fragment = previous.clone();
            let mut files = Vec::new();
            for file in &previous.files {
                if serves_projection(file) {
                    files.push(file.clone());
                }
            }
            for group in groups {
                for data in &group.fragments {
                    if data.fragment_id != fragment.id {
                        continue;
                    }
                    for file in &data.files {
                        if serves_projection(file) {
                            files.push(file.clone());
                        }
                    }
                }
            }
            files.sort_by(|left, right| left.path.cmp(&right.path));
            files.dedup_by(|left, right| left.path == right.path);
            fragment.files = files;
            fragments.push(fragment);
        }
        let mut partial = self.clone();
        partial.fragments = Arc::new(fragments);
        if partial.schema.fields.is_empty() && !partial.schema_directory.is_empty() {
            partial.schema = partial.assemble_projected_schema(groups, field_ids)?;
        }
        Ok(partial)
    }

    /// Build the schema of a projection from the loaded group manifests.
    fn assemble_projected_schema(
        &self,
        groups: &[ColumnManifest],
        field_ids: &HashSet<i32>,
    ) -> Result<Schema> {
        let mut fields = Vec::new();
        for (name, id) in &self.schema_directory {
            if !field_ids.contains(id) {
                continue;
            }
            let field = Self::group_field(groups, *id).ok_or_else(|| {
                Error::invalid_input(format!(
                    "projected field '{name}' ({id}) has no definition in the loaded column groups"
                ))
            })?;
            if &field.name != name {
                return Err(Error::invalid_input(format!(
                    "schema directory name '{name}' does not match field {id} ('{}')",
                    field.name
                )));
            }
            fields.push(field.clone());
        }
        let schema = Schema {
            fields,
            metadata: self.schema.metadata.clone(),
        };
        schema.validate()?;
        Ok(schema)
    }

    /// Rebuild the full in-memory manifest by merging the group files back into
    /// the root fragments.
    ///
    /// The result keeps the root's group refs (so a later commit can reuse
    /// unchanged group objects) and is byte-for-byte equivalent, in file
    /// content, to the manifest that was split.
    pub fn reassemble_column_groups(&self, groups: &[ColumnManifest]) -> Result<Self> {
        let mut root = self.clone();
        // A sharded root carries only the top-level directory; rebuild the full
        // schema from the group definitions before any validation touches it.
        if root.schema.fields.is_empty() && !root.schema_directory.is_empty() {
            root.schema = root.assemble_schema_from_groups(groups)?;
        }
        root.validate_column_group_refs()?;
        // Duplicate objects are refused before any object is matched against
        // a definition: one object would otherwise shadow another sharing its
        // group id and report a misleading mismatch first.
        let mut seen_group_ids = HashSet::with_capacity(groups.len());
        for group in groups {
            if !seen_group_ids.insert(group.group_id) {
                return Err(Error::invalid_input(format!(
                    "duplicate column-group manifest for group {}",
                    group.group_id
                )));
            }
        }
        if !root.column_groups.is_empty() {
            // The reassembled root has the complete schema even when the wire
            // root was sharded, so member ids can be checked against it here.
            super::column_group::validate_definitions_against_schema(
                &root.schema,
                &root.column_groups,
            )?;
        }
        if groups.len() != root.column_manifests.len() {
            return Err(Error::invalid_input(format!(
                "expected {} column-group manifests, got {}",
                root.column_manifests.len(),
                groups.len()
            )));
        }

        // Match objects to refs by group id and require a one-to-one cover: a
        // duplicate group id in `groups` would otherwise leave one reference
        // unserved even though the counts agree.
        // Definitions are the membership authority: every loaded object must
        // describe the same members as its definition.
        let definitions = root.effective_column_groups()?;
        root.validate_loaded_group_definitions(groups)?;
        let defs_by_id: HashMap<u32, &ColumnGroupDefinition> = definitions
            .iter()
            .map(|definition| (definition.group_id, definition))
            .collect();
        let mut loaded: HashMap<u32, &ColumnManifest> = HashMap::with_capacity(groups.len());
        for group in groups {
            if loaded.insert(group.group_id, group).is_some() {
                return Err(Error::invalid_input(format!(
                    "duplicate column-group manifest for group {}",
                    group.group_id
                )));
            }
        }

        let mut fragments: Vec<Fragment> = root.fragments.as_ref().clone();
        let fragment_index: HashMap<u64, usize> = fragments
            .iter()
            .enumerate()
            .map(|(idx, fragment)| (fragment.id, idx))
            .collect();
        let mut seen_paths: HashSet<String> = fragments
            .iter()
            .flat_map(|fragment| fragment.files.iter())
            .map(|file| file.path.clone())
            .collect();

        for reference in &root.column_manifests {
            let Some(group) = loaded.remove(&reference.group_id) else {
                return Err(Error::invalid_input(format!(
                    "column group {} has no column-group manifest object",
                    reference.group_id
                )));
            };
            let Some(definition) = defs_by_id.get(&reference.group_id) else {
                return Err(Error::invalid_input(format!(
                    "column group {} has no column-group definition",
                    reference.group_id
                )));
            };
            if definition.field_ids != group.field_ids {
                return Err(Error::invalid_input(format!(
                    "column-group manifest {} field ids do not match its definition",
                    group.group_id
                )));
            }
            for fragment_data in &group.fragments {
                let Some(idx) = fragment_index.get(&fragment_data.fragment_id).copied() else {
                    return Err(Error::invalid_input(format!(
                        "column-group manifest {} references unknown fragment {}",
                        group.group_id, fragment_data.fragment_id
                    )));
                };
                for file in &fragment_data.files {
                    if !seen_paths.insert(file.path.clone()) {
                        return Err(Error::invalid_input(format!(
                            "data file '{}' appears more than once across the root and column groups",
                            file.path
                        )));
                    }
                    fragments[idx].files.push(file.clone());
                }
            }
        }
        if let Some(group_id) = loaded.keys().next() {
            return Err(Error::invalid_input(format!(
                "column-group manifest {group_id} has no reference in the root manifest"
            )));
        }

        let mut full = root;
        full.fragments = Arc::new(fragments);
        Ok(full)
    }

    /// Definitions of `id` from the loaded group manifests.
    fn group_field(groups: &[ColumnManifest], id: i32) -> Option<&Field> {
        groups
            .iter()
            .flat_map(|group| group.fields.iter())
            .find(|field| field.id == id)
    }

    /// Rebuild the full schema from the group manifests and the root directory.
    fn assemble_schema_from_groups(&self, groups: &[ColumnManifest]) -> Result<Schema> {
        self.validate_loaded_group_definitions(groups)?;
        let mut fields = Vec::with_capacity(self.schema_directory.len());
        for (name, id) in &self.schema_directory {
            let field = Self::group_field(groups, *id).ok_or_else(|| {
                Error::invalid_input(format!(
                    "schema directory field '{name}' ({id}) has no definition in any column-group manifest"
                ))
            })?;
            if &field.name != name {
                return Err(Error::invalid_input(format!(
                    "schema directory name '{name}' does not match field {id} ('{}')",
                    field.name
                )));
            }
            fields.push(field.clone());
        }
        let schema = Schema {
            fields,
            metadata: self.schema.metadata.clone(),
        };
        schema.validate()?;
        Ok(schema)
    }

    /// Validate that every loaded group object describes the group its root
    /// definition declares.
    ///
    /// Also checks the object against its reference and the base rules: the
    /// `has_indices` hint must match the object's index list, each index in a
    /// group object must be owned by that group, and a group-owned index that
    /// names a base must point at a registered false base. A group-owned index
    /// without a base is read-compatible (a root group's co-located index, or a
    /// Q4 intermediate version).
    fn validate_loaded_group_definitions(&self, groups: &[ColumnManifest]) -> Result<()> {
        let definitions = self.effective_column_groups()?;
        for group in groups {
            let Some(definition) = definitions
                .iter()
                .find(|definition| definition.group_id == group.group_id)
            else {
                return Err(Error::invalid_input(format!(
                    "column-group manifest {} has no root definition",
                    group.group_id
                )));
            };
            if definition.field_ids != group.field_ids {
                return Err(Error::invalid_input(format!(
                    "column-group manifest {} field ids do not match its definition",
                    group.group_id
                )));
            }
            let Some(reference) = self
                .column_manifests
                .iter()
                .find(|reference| reference.group_id == group.group_id)
            else {
                return Err(Error::invalid_input(format!(
                    "column-group manifest {} has no root reference",
                    group.group_id
                )));
            };
            if let Some(hint) = reference.has_indices
                && hint != !group.indices.is_empty()
            {
                return Err(Error::invalid_input(format!(
                    "column-group reference for group {} records has_indices={hint} but its \
                     manifest owns {} indices",
                    group.group_id,
                    group.indices.len()
                )));
            }
            for index in &group.indices {
                if index.column_group_id != Some(group.group_id) {
                    return Err(Error::invalid_input(format!(
                        "column-group manifest {} carries index '{}' (segment {}) owned by {:?}; \
                         a group object may only own indices of its own group",
                        group.group_id, index.name, index.uuid, index.column_group_id
                    )));
                }
                if let Some(base_id) = index.base_id {
                    let Some(base) = self.base_paths.get(&base_id) else {
                        return Err(Error::invalid_input(format!(
                            "column-group owned index '{}' (segment {}) names base {base_id}, \
                             which is not registered in base_paths",
                            index.name, index.uuid
                        )));
                    };
                    if base.is_dataset_root {
                        return Err(Error::invalid_input(format!(
                            "column-group owned index '{}' (segment {}, group {}) names base \
                             {base_id} at '{}', a dataset-root-layout (is_dataset_root=true) \
                             base; group-owned index files may only live at the dataset root or \
                             on a false base",
                            index.name, index.uuid, group.group_id, base.path
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

/// Validate the pointer fields of the group references: unique group ids and
/// safe, distinct manifest paths. Paths may be empty here because this is also
/// used for the in-memory split before the objects are written.
///
/// Membership, names and bases are never read from the refs: definitions own
/// them (see [`super::column_group::validate_column_group_state`]).
pub fn validate_ref_pointers(refs: &[ColumnManifestRef]) -> Result<()> {
    let mut group_ids = HashSet::new();
    let mut paths = HashSet::new();
    for reference in refs {
        if !group_ids.insert(reference.group_id) {
            return Err(Error::invalid_input(format!(
                "duplicate column group id {}",
                reference.group_id
            )));
        }
        if !reference.manifest_path.is_empty() {
            if !is_safe_group_path(&reference.manifest_path) {
                return Err(Error::invalid_input(format!(
                    "invalid column-group manifest path '{}': expected a relative path under {COLUMN_MANIFESTS_DIR}/",
                    reference.manifest_path
                )));
            }
            if !paths.insert(reference.manifest_path.clone()) {
                return Err(Error::invalid_input(format!(
                    "duplicate column-group manifest path '{}'",
                    reference.manifest_path
                )));
            }
        }
    }
    Ok(())
}

/// Refuse `table_metadata` that carries the `#12148` placement policy when the
/// table is in the column-group layout.
///
/// Callers decide when the table is (or is becoming) a B-layout table: a
/// manifest carrying definitions, references, the high-water mark, a schema
/// directory or the paired layout flag. On the legacy layout the key belongs
/// to `#12148` and is not interpreted here.
pub fn validate_no_column_group_placement_policy(
    table_metadata: &HashMap<String, String>,
) -> Result<()> {
    if table_metadata.contains_key(COLUMN_GROUP_PLACEMENT_POLICY_KEY) {
        return Err(Error::invalid_input(format!(
            "table_metadata carries '{COLUMN_GROUP_PLACEMENT_POLICY_KEY}' (the #12148 \
             column-group placement policy) on a table with column-group state: the group \
             definitions are the only placement authority on the column-group layout, so two \
             placement authorities must not coexist. Migrate the policy into column-group \
             definitions and remove the key (for example with UpdateConfig) before switching \
             the table to the column-group layout"
        )));
    }
    Ok(())
}

/// Refuse a manifest that is in the column-group layout and also carries the
/// `#12148` placement policy in `table_metadata`.
///
/// A legacy (L0) manifest that carries the key is left alone: there the key is
/// the placement authority `#12148` defines, not an ambiguity.
pub fn validate_column_group_placement_policy(manifest: &Manifest) -> Result<()> {
    if manifest.has_column_groups() {
        validate_no_column_group_placement_policy(&manifest.table_metadata)?;
    }
    Ok(())
}

/// A group path comes from an untrusted manifest. Keep it relative and under
/// the managed directory so `..` or an absolute path cannot escape the dataset.
fn is_safe_group_path(path: &str) -> bool {
    if path.starts_with('/') || path.contains('\\') {
        return false;
    }
    let mut parts = path.split('/');
    if parts.next() != Some(COLUMN_MANIFESTS_DIR) {
        return false;
    }
    parts.all(|part| !part.is_empty() && part != "." && part != "..")
}

/// Blob columns can be nested inside structs; their sidecars are still not
/// group-safe, so a top-level field containing one stays in the root.
pub fn field_contains_blob(field: &lance_core::datatypes::Field) -> bool {
    field.is_blob() || field.is_blob_v2() || field.children.iter().any(field_contains_blob)
}

fn top_level_field_ids(schema: &Schema) -> HashSet<i32> {
    schema.fields.iter().map(|field| field.id).collect()
}

/// Map every field id in `fields` to the id of the top-level field that owns it.
///
/// A data file records the ids of the physical columns it stores. A flat column
/// uses its own id, but a struct or list is stored as its leaf columns, so the
/// ids in `DataFile::fields` are descendants of the top-level field a reader
/// projects. Column-group membership is decided on top-level fields, so every
/// check that reads a file's field ids translates them through this map first.
pub fn top_level_owner_map(fields: &[Field]) -> HashMap<i32, i32> {
    fn walk(field: &Field, top: i32, owners: &mut HashMap<i32, i32>) {
        owners.insert(field.id, top);
        for child in &field.children {
            walk(child, top, owners);
        }
    }
    let mut owners = HashMap::new();
    for field in fields {
        walk(field, field.id, &mut owners);
    }
    owners
}

/// The distinct top-level fields a data file covers.
///
/// Returns `None` when the file names a field id the schema does not contain: a
/// dropped column or spilled row lineage, both of which keep the file in the
/// root manifest.
pub fn file_top_level_fields(file: &DataFile, owners: &HashMap<i32, i32>) -> Option<Vec<i32>> {
    if file.fields.iter().any(|field| !owners.contains_key(field)) {
        return None;
    }
    Some(file_known_top_level_fields(file, owners))
}

/// The top-level fields a file covers, ignoring ids the schema does not know.
///
/// Projection filtering uses this variant: a file that mixes projected columns
/// with a dropped column or spilled lineage must still be readable.
fn file_known_top_level_fields(file: &DataFile, owners: &HashMap<i32, i32>) -> Vec<i32> {
    let mut tops = HashSet::with_capacity(file.fields.len());
    for field in file.fields.iter() {
        if let Some(top) = owners.get(field) {
            tops.insert(*top);
        }
    }
    let mut tops = tops.into_iter().collect::<Vec<_>>();
    // Sorted so file membership checks and split output are deterministic.
    tops.sort_unstable();
    tops
}

fn group_of_file(
    file: &DataFile,
    field_to_group: &HashMap<i32, usize>,
    owners: &HashMap<i32, i32>,
) -> Option<usize> {
    let tops = file_top_level_fields(file, owners)?;
    let mut tops = tops.iter();
    let first = *tops.next()?;
    let group = *field_to_group.get(&first)?;
    if tops.all(|field| field_to_group.get(field) == Some(&group)) {
        Some(group)
    } else {
        None
    }
}

/// A group a storage split will persist: its authoritative definition.
///
/// The definition is the only source of the group id, name/version, members
/// and data base; the split never mints a group the manifest did not define.
struct PlannedGroup {
    definition: ColumnGroupDefinition,
}

/// The groups a B-layout storage split persists, derived from the manifest's
/// authoritative definitions alone.
///
/// Membership is exactly each definition's `field_ids`, and every member must
/// be a live top-level schema field: a stale member is refused rather than
/// dropped, because membership changes go through explicit group actions
/// (`UpdateColumnGroup`/`DropColumnGroup`), never a silent split. Fields
/// outside every definition stay ungrouped at the root. Field metadata,
/// physical files and the pack width are never consulted, and no group is
/// created or packed here.
///
/// Groups are ordered by `group_id`, so the split root's definitions and
/// references line up one-to-one with the group objects.
fn groups_from_definitions_b_layout(manifest: &Manifest) -> Result<Vec<PlannedGroup>> {
    let definitions = manifest.effective_column_groups()?;
    let schema_ids = top_level_field_ids(&manifest.schema);
    let mut covered: HashSet<i32> = HashSet::new();
    let mut groups: Vec<PlannedGroup> = Vec::with_capacity(definitions.len());
    for definition in definitions {
        if definition.field_ids.is_empty() {
            return Err(Error::invalid_input(format!(
                "column group {} has no field ids",
                definition.group_id
            )));
        }
        for field in &definition.field_ids {
            if !schema_ids.contains(field) {
                return Err(Error::invalid_input(format!(
                    "column group {} lists field {field}, which is not a live top-level schema \
                     field; update the group's members with an explicit UpdateColumnGroup (or \
                     drop the group with DropColumnGroup) before splitting the layout",
                    definition.group_id
                )));
            }
            if !covered.insert(*field) {
                return Err(Error::invalid_input(format!(
                    "field {field} is listed in more than one column group"
                )));
            }
        }
        groups.push(PlannedGroup { definition });
    }
    groups.sort_by_key(|group| group.definition.group_id);
    Ok(groups)
}

/// Human-readable label for a data base in split errors.
fn describe_data_base(base_id: Option<u32>) -> String {
    match base_id {
        Some(base_id) => format!("base {base_id}"),
        None => "the dataset root".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use lance_file::version::ConcreteFileVersion;

    fn schema(columns: usize) -> Schema {
        let fields = (0..columns)
            .map(|idx| ArrowField::new(format!("col_{idx}"), DataType::Int32, true))
            .collect::<Vec<_>>();
        Schema::try_from(&ArrowSchema::new(fields)).unwrap()
    }

    fn file(path: &str, fields: &[i32]) -> DataFile {
        DataFile::new(
            path.to_string(),
            fields.to_vec(),
            (0..fields.len() as i32).collect(),
            ConcreteFileVersion::V2_1,
            None,
            None,
        )
    }

    fn file_on_base(path: &str, fields: &[i32], base_id: Option<u32>) -> DataFile {
        let mut file = file(path, fields);
        file.base_id = base_id;
        file
    }

    fn fragment(id: u64, files: Vec<DataFile>) -> Fragment {
        let mut fragment = Fragment::new(id);
        fragment.physical_rows = Some(16);
        fragment.files = files;
        fragment
    }

    fn manifest(columns: usize, fragments: Vec<Fragment>) -> Manifest {
        Manifest::new(
            schema(columns),
            Arc::new(fragments),
            Default::default(),
            Default::default(),
        )
    }

    fn reference(group_id: u32) -> ColumnManifestRef {
        ColumnManifestRef {
            group_id,
            manifest_path: format!("_column_manifests/{group_id}.manifest"),
            manifest_size: Some(1),
            has_indices: None,
        }
    }

    /// A manifest with explicit group definitions and their references, as a B
    /// commit carries them; the high-water mark covers every id.
    fn grouped(mut manifest: Manifest, definitions: Vec<ColumnGroupDefinition>) -> Manifest {
        manifest.column_manifests = definitions
            .iter()
            .map(|definition| reference(definition.group_id))
            .collect();
        manifest.max_column_group_id = definitions
            .iter()
            .map(|definition| definition.group_id)
            .max();
        manifest.column_groups = definitions;
        manifest
    }

    type FileSignature = Vec<(u64, Vec<(String, Vec<i32>)>)>;

    fn file_signature(manifest: &Manifest) -> FileSignature {
        let mut fragments: Vec<_> = manifest
            .fragments
            .iter()
            .map(|fragment| {
                let mut files: Vec<_> = fragment
                    .files
                    .iter()
                    .map(|file| (file.path.clone(), file.fields.to_vec()))
                    .collect();
                files.sort();
                (fragment.id, files)
            })
            .collect();
        fragments.sort();
        fragments
    }

    #[test]
    fn split_covers_a_field_without_files() {
        // Column 1 has no data file (an all-null column added as metadata) and
        // has an explicit definition; a sharded root lists every top-level field
        // in its directory, so the split persists a group that carries it.
        let mut manifest = manifest(2, vec![fragment(0, vec![file("a.lance", &[0])])]);
        manifest = grouped(
            manifest,
            vec![
                ColumnGroupDefinition::anonymous(0, vec![0]),
                ColumnGroupDefinition::anonymous(1, vec![1]),
            ],
        );
        manifest.config.insert(
            COLUMN_GROUPS_SHARD_SCHEMA_KEY.to_string(),
            "true".to_string(),
        );

        let split = manifest.split_for_storage(1).unwrap().unwrap();
        let mut grouped_fields: Vec<i32> = split
            .root
            .column_groups
            .iter()
            .flat_map(|definition| definition.field_ids.iter().copied())
            .collect();
        grouped_fields.sort_unstable();
        assert_eq!(grouped_fields, vec![0, 1]);

        let group = split
            .groups
            .iter()
            .find(|group| group.field_ids.contains(&1))
            .expect("the file-less field has a group");
        assert_eq!(group.fields.len(), 1);
        assert!(group.fragments.is_empty(), "the S2 group has no data files");

        let full = split.root.reassemble_column_groups(&split.groups).unwrap();
        assert_eq!(full.schema.fields.len(), 2);
    }

    #[test]
    fn split_and_reassemble_single_column_files() {
        let mut manifest = manifest(
            4,
            vec![
                fragment(
                    0,
                    vec![
                        file("f0.lance", &[0]),
                        file("f1.lance", &[1]),
                        file("f2.lance", &[2]),
                        file("f3.lance", &[3]),
                    ],
                ),
                fragment(
                    1,
                    vec![
                        file("g0.lance", &[0]),
                        file("g1.lance", &[1]),
                        file("g2.lance", &[2]),
                        file("g3.lance", &[3]),
                    ],
                ),
            ],
        );
        manifest = grouped(
            manifest,
            vec![
                ColumnGroupDefinition::anonymous(0, vec![0, 1]),
                ColumnGroupDefinition::anonymous(1, vec![2, 3]),
            ],
        );
        let before = file_signature(&manifest);
        let split = manifest.split_for_storage(2).unwrap().unwrap();
        assert_eq!(split.groups.len(), 2);
        assert_eq!(split.root.fragments[0].files.len(), 0);
        assert_eq!(split.root.column_manifests.len(), 2);
        let full = split.root.reassemble_column_groups(&split.groups).unwrap();
        assert_eq!(file_signature(&full), before);

        // The split result is a valid input for another split (definitions and
        // refs persist).
        manifest.column_manifests = split.root.column_manifests;
        manifest.column_groups = split.root.column_groups;
        manifest.max_column_group_id = split.root.max_column_group_id;
        let split_again = manifest.split_for_storage(2).unwrap().unwrap();
        assert_eq!(split_again.groups[0].field_ids, vec![0, 1]);
    }

    #[test]
    fn keeps_multi_field_anchor_together() {
        // A multi-field file belongs to the one group that lists all of its
        // fields; the split moves it as a unit so the anchors stay together.
        let manifest = grouped(
            manifest(
                3,
                vec![fragment(
                    0,
                    vec![file("base.lance", &[0, 1]), file("label.lance", &[2])],
                )],
            ),
            vec![
                ColumnGroupDefinition::anonymous(0, vec![0, 1]),
                ColumnGroupDefinition::anonymous(1, vec![2]),
            ],
        );
        let split = manifest.split_for_storage(1).unwrap().unwrap();
        assert_eq!(split.groups.len(), 2);
        assert_eq!(split.groups[0].field_ids, vec![0, 1]);
        assert_eq!(split.groups[1].field_ids, vec![2]);
        assert_eq!(split.groups[0].fragments[0].files.len(), 1);
        assert_eq!(split.groups[0].fragments[0].files[0].path, "base.lance");
        let full = split.root.reassemble_column_groups(&split.groups).unwrap();
        assert_eq!(full.fragments[0].files.len(), 2);
    }

    #[test]
    fn spanning_file_stays_in_root() {
        let mut manifest = manifest(
            3,
            vec![fragment(
                0,
                vec![file("span.lance", &[0, 1]), file("two.lance", &[2])],
            )],
        );
        // Force two groups that split the spanning file's fields.
        manifest.column_groups = vec![
            ColumnGroupDefinition::anonymous(0, vec![0]),
            ColumnGroupDefinition::anonymous(1, vec![1, 2]),
        ];
        manifest.column_manifests = vec![
            ColumnManifestRef {
                group_id: 0,
                manifest_path: String::new(),
                manifest_size: None,
                has_indices: None,
            },
            ColumnManifestRef {
                group_id: 1,
                manifest_path: String::new(),
                manifest_size: None,
                has_indices: None,
            },
        ];
        manifest.max_column_group_id = Some(1);
        let split = manifest.split_for_storage(8).unwrap().unwrap();
        assert_eq!(split.root.fragments[0].files.len(), 1);
        assert_eq!(split.root.fragments[0].files[0].path, "span.lance");
        let full = split.root.reassemble_column_groups(&split.groups).unwrap();
        assert_eq!(full.fragments[0].files.len(), 2);
    }

    /// A cross-group (spanning) file stays at the root, and the explicit group
    /// definitions survive as empty (S2) groups instead of being silently
    /// dropped. This rewrites the legacy `all_spanning_files_drop_old_groups`
    /// test per design §7.1/§7.4: the old fallback that cleared refs/definitions
    /// is forbidden in the B write path.
    #[test]
    fn all_spanning_files_keep_definitions_with_empty_groups() {
        let mut manifest = manifest(2, vec![fragment(0, vec![file("all.lance", &[0, 1])])]);
        manifest.column_groups = vec![
            ColumnGroupDefinition::anonymous(0, vec![0]),
            ColumnGroupDefinition::anonymous(1, vec![1]),
        ];
        manifest.column_manifests = vec![
            ColumnManifestRef {
                group_id: 0,
                manifest_path: "_column_manifests/old0.manifest".to_string(),
                manifest_size: Some(1),
                has_indices: None,
            },
            ColumnManifestRef {
                group_id: 1,
                manifest_path: "_column_manifests/old1.manifest".to_string(),
                manifest_size: Some(1),
                has_indices: None,
            },
        ];
        manifest.max_column_group_id = Some(1);
        manifest.reader_feature_flags = crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
        manifest.writer_feature_flags = crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
        let split = manifest.split_for_storage(8).unwrap().unwrap();
        // Both groups survive as empty objects; the spanning file stays root.
        assert_eq!(split.groups.len(), 2);
        assert!(split.groups.iter().all(|group| group.fragments.is_empty()));
        assert_eq!(split.root.column_groups, manifest.column_groups);
        assert_eq!(
            split
                .root
                .column_manifests
                .iter()
                .map(|reference| reference.group_id)
                .collect::<Vec<_>>(),
            vec![0, 1]
        );
        assert_eq!(split.root.max_column_group_id, Some(1));
        assert_eq!(
            split.root.reader_feature_flags & crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT,
            crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT
        );
        assert_eq!(
            split.root.writer_feature_flags & crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT,
            crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT
        );
        assert_eq!(split.root.fragments[0].files.len(), 1);
        // The split reassembles back to the same live files and definitions.
        let full = split.root.reassemble_column_groups(&split.groups).unwrap();
        assert_eq!(full.fragments[0].files.len(), 1);
        assert_eq!(full.column_groups, manifest.column_groups);
    }

    /// A plain table (no group state, layout flag unset) with no files has
    /// nothing to group and stays in the plain layout.
    #[test]
    fn plain_empty_table_without_groups_stays_plain() {
        let mut manifest = manifest(2, Vec::new());
        manifest
            .config
            .insert(COLUMN_GROUPS_PACK_SIZE_KEY.to_string(), "1".to_string());
        assert!(manifest.split_for_storage(1).unwrap().is_none());
        assert!(manifest.column_groups.is_empty());
        assert!(manifest.max_column_group_id.is_none());
    }

    /// An empty table with action-assigned definitions splits into empty group
    /// objects and keeps ids, names, and the high-water mark.
    #[test]
    fn empty_table_split_keeps_explicit_definitions() {
        let mut manifest = manifest(2, Vec::new());
        manifest.column_groups = vec![
            ColumnGroupDefinition::named(0, "price", "v1", vec![0]),
            ColumnGroupDefinition::anonymous(1, vec![1]),
        ];
        // Placeholder refs as apply leaves them before publish.
        manifest.column_manifests = vec![
            ColumnManifestRef {
                group_id: 0,
                manifest_path: String::new(),
                manifest_size: None,
                has_indices: None,
            },
            ColumnManifestRef {
                group_id: 1,
                manifest_path: String::new(),
                manifest_size: None,
                has_indices: None,
            },
        ];
        manifest.max_column_group_id = Some(1);
        manifest.reader_feature_flags = crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
        manifest.writer_feature_flags = crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
        let split = manifest.split_for_storage(8).unwrap().unwrap();
        assert_eq!(split.groups.len(), 2);
        assert!(split.groups.iter().all(|group| group.fragments.is_empty()));
        assert_eq!(split.root.column_groups, manifest.column_groups);
        assert_eq!(split.root.max_column_group_id, Some(1));
    }

    /// After every group was dropped, the B layout stays empty: the high-water
    /// mark and sticky layout flag remain, and the files are not re-grouped as
    /// if this were a plain table's first split.
    #[test]
    fn empty_b_layout_after_dropping_all_groups_is_not_regrouped() {
        let mut manifest = manifest(1, vec![fragment(0, vec![file("a.lance", &[0])])]);
        manifest
            .config
            .insert(COLUMN_GROUPS_PACK_SIZE_KEY.to_string(), "1".to_string());
        manifest.max_column_group_id = Some(0);
        manifest.reader_feature_flags = crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
        manifest.writer_feature_flags = crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
        assert!(manifest.split_for_storage(1).unwrap().is_none());
        assert!(manifest.column_groups.is_empty());
        assert_eq!(manifest.max_column_group_id, Some(0));
    }

    /// An empty B layout does not read field metadata to open groups: with no
    /// definitions, a root file whose field still carries legacy business
    /// metadata stays ungrouped and no group is derived.
    #[test]
    fn empty_b_layout_ignores_field_metadata() {
        let mut manifest = manifest(1, vec![fragment(0, vec![file("a.lance", &[0])])]);
        manifest
            .schema
            .field_by_id_mut(0)
            .unwrap()
            .metadata
            .insert(COLUMN_GROUP_NAME_KEY.to_string(), "price".to_string());
        manifest
            .schema
            .field_by_id_mut(0)
            .unwrap()
            .metadata
            .insert(COLUMN_GROUP_VERSION_KEY.to_string(), "v1".to_string());
        manifest.max_column_group_id = Some(0);
        manifest.reader_feature_flags = crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
        manifest.writer_feature_flags = crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
        assert!(manifest.split_for_storage(8).unwrap().is_none());
        assert!(manifest.column_groups.is_empty());
    }

    #[test]
    fn nested_blob_files_stay_in_the_root() {
        use lance_arrow::{ARROW_EXT_NAME_KEY, BLOB_V2_EXT_NAME};

        let mut blob =
            lance_core::datatypes::Field::new_arrow("blob", DataType::LargeBinary, true).unwrap();
        blob.metadata
            .insert(ARROW_EXT_NAME_KEY.to_string(), BLOB_V2_EXT_NAME.to_string());
        let nested = ArrowField::new(
            "nested",
            DataType::Struct(vec![ArrowField::from(&blob)].into()),
            true,
        );
        let arrow_schema = ArrowSchema::new(vec![
            nested,
            ArrowField::new("col_0", DataType::Int32, true),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        let mut m = manifest(1, vec![fragment(0, Vec::new())]);
        m.schema = schema;
        let nested_id = m.schema.field("nested").unwrap().id;
        let col_id = m.schema.field("col_0").unwrap().id;
        m.fragments = Arc::new(vec![fragment(
            0,
            vec![
                file("nested.lance", &[nested_id]),
                file("col.lance", &[col_id]),
            ],
        )]);
        m = grouped(
            m,
            vec![
                ColumnGroupDefinition::anonymous(0, vec![nested_id]),
                ColumnGroupDefinition::anonymous(1, vec![col_id]),
            ],
        );
        let split = m.split_for_storage(1).unwrap().unwrap();
        assert!(
            split.root.fragments[0]
                .files
                .iter()
                .any(|file| file.path == "nested.lance"),
            "a nested blob file must stay in the root"
        );
        assert_eq!(
            split.groups[1]
                .fragments
                .iter()
                .flat_map(|data| data.files.iter())
                .map(|file| file.path.as_str())
                .collect::<Vec<_>>(),
            vec!["col.lance"],
            "the non-blob file still moves into its group"
        );
    }

    #[test]
    fn lineage_files_stay_in_the_root() {
        let m = grouped(
            manifest(
                1,
                vec![fragment(
                    0,
                    vec![file("lineage.lance", &[-1]), file("col.lance", &[0])],
                )],
            ),
            vec![ColumnGroupDefinition::anonymous(0, vec![0])],
        );
        let split = m.split_for_storage(1).unwrap().unwrap();
        assert!(
            split.root.fragments[0]
                .files
                .iter()
                .any(|file| file.path == "lineage.lance"),
            "the spilled-lineage file must stay in the root"
        );
        assert!(
            !split.groups.iter().any(|group| group
                .fragments
                .iter()
                .flat_map(|data| data.files.iter())
                .any(|file| file.path == "lineage.lance")),
            "no group may reference the lineage file"
        );
        assert_eq!(
            split.groups[0].fragments[0].files[0].path, "col.lance",
            "the schema file still moves into its group"
        );
    }

    #[test]
    fn blob_files_stay_in_the_root() {
        use lance_arrow::{ARROW_EXT_NAME_KEY, BLOB_V2_EXT_NAME};

        let mut blob =
            lance_core::datatypes::Field::new_arrow("blob", DataType::LargeBinary, true).unwrap();
        blob.metadata
            .insert(ARROW_EXT_NAME_KEY.to_string(), BLOB_V2_EXT_NAME.to_string());
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::from(&blob),
            ArrowField::new("col_0", DataType::Int32, true),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        let mut m = manifest(
            1,
            vec![fragment(
                0,
                vec![file("blob.lance", &[0]), file("col.lance", &[1])],
            )],
        );
        m.schema = schema;
        m = grouped(
            m,
            vec![
                ColumnGroupDefinition::anonymous(0, vec![0]),
                ColumnGroupDefinition::anonymous(1, vec![1]),
            ],
        );

        let split = m.split_for_storage(1).unwrap().unwrap();
        assert!(
            split.root.fragments[0]
                .files
                .iter()
                .any(|file| file.path == "blob.lance"),
            "the blob file must stay in the root"
        );
        assert!(
            !split.groups.iter().any(|group| group
                .fragments
                .iter()
                .flat_map(|data| data.files.iter())
                .any(|file| file.path == "blob.lance")),
            "no group may reference the blob file"
        );
    }

    #[test]
    fn rejects_unsafe_group_manifest_paths() {
        let reference = |path: &str| ColumnManifestRef {
            group_id: 0,
            manifest_path: path.to_string(),
            manifest_size: None,
            has_indices: None,
        };
        for path in [
            "../outside.manifest",
            "/absolute.manifest",
            "_column_manifests/../outside.manifest",
            "_column_manifests/./a.manifest",
            "_column_manifests//a.manifest",
            "other/a.manifest",
            "_column_manifests\\a.manifest",
        ] {
            assert!(
                validate_ref_pointers(&[reference(path)]).is_err(),
                "path {path} should be rejected"
            );
        }
        assert!(validate_ref_pointers(&[reference("_column_manifests/00/a.manifest")]).is_ok());
        // Duplicate group ids are pointer errors too.
        let mut duplicate = reference("_column_manifests/00/b.manifest");
        duplicate.group_id = 0;
        let error =
            validate_ref_pointers(&[reference("_column_manifests/00/a.manifest"), duplicate])
                .unwrap_err();
        assert!(
            error.to_string().contains("duplicate column group id 0"),
            "{error}"
        );
    }

    #[test]
    fn rejects_duplicate_fields_and_bad_manifest() {
        let mut manifest = manifest(2, vec![fragment(0, vec![file("a.lance", &[0, 1])])]);
        manifest.column_groups = vec![
            ColumnGroupDefinition::anonymous(0, vec![0]),
            ColumnGroupDefinition::anonymous(1, vec![0]),
        ];
        manifest.column_manifests = vec![reference(0), reference(1)];
        manifest.max_column_group_id = Some(1);
        assert!(manifest.split_for_storage(1).is_err());

        let bad = ColumnManifest {
            group_id: 0,
            field_ids: vec![0],
            fragments: vec![ColumnFragmentData {
                fragment_id: 1,
                files: vec![file("x.lance", &[1])],
            }],
            fields: Vec::new(),
            indices: Vec::new(),
        };
        assert!(bad.validate().is_err());
    }

    #[test]
    fn protobuf_roundtrip() {
        let manifest = grouped(
            manifest(
                2,
                vec![fragment(
                    0,
                    vec![file("a.lance", &[0]), file("b.lance", &[1])],
                )],
            ),
            vec![
                ColumnGroupDefinition::anonymous(0, vec![0]),
                ColumnGroupDefinition::anonymous(1, vec![1]),
            ],
        );
        let split = manifest.split_for_storage(2).unwrap().unwrap();
        for group in &split.groups {
            let proto: pb::ColumnManifest = group.into();
            let back = ColumnManifest::try_from(proto).unwrap();
            assert_eq!(&back, group);
        }
        let root = split.root;
        let proto: pb::Manifest = (&root).into();
        let back = Manifest::try_from(proto).unwrap();
        assert_eq!(back.column_manifests, root.column_manifests);
    }

    #[test]
    fn sharded_group_fields_keep_nested_children() {
        use arrow_schema::{
            DataType, Field as ArrowField, Fields as ArrowFields, Schema as ArrowSchema,
        };
        let arrow = ArrowSchema::new(vec![
            ArrowField::new("c0", DataType::Int32, true),
            ArrowField::new(
                "s",
                DataType::Struct(ArrowFields::from(vec![
                    ArrowField::new("a", DataType::Int32, true),
                    ArrowField::new("b", DataType::Utf8, true),
                ])),
                true,
            ),
        ]);
        let schema = Schema::try_from(&arrow).unwrap();
        let group = ColumnManifest {
            group_id: u32::try_from(schema.fields[0].id).unwrap(),
            field_ids: schema.fields.iter().map(|field| field.id).collect(),
            fragments: Vec::new(),
            fields: schema.fields.clone(),
            indices: Vec::new(),
        };
        let proto: pb::ColumnManifest = (&group).into();
        // c0, s, s.a, s.b — the children must be flattened into the proto list.
        assert_eq!(proto.fields.len(), 4);
        let back = ColumnManifest::try_from(proto).unwrap();
        assert_eq!(back, group);
        assert_eq!(back.fields[1].children.len(), 2);
    }

    #[test]
    fn split_keeps_carried_definition_ids_and_high_water() {
        // A definition keeps its allocator-assigned id even when it is not the
        // smallest member field id, and the files it does not own stay at the
        // root: field 2 is outside the definition.
        let manifest = grouped(
            manifest(
                3,
                vec![fragment(
                    0,
                    vec![
                        file("a.lance", &[0]),
                        file("b.lance", &[1]),
                        file("c.lance", &[2]),
                    ],
                )],
            ),
            vec![ColumnGroupDefinition::anonymous(7, vec![0, 1])],
        );

        let split = manifest.split_for_storage(2).unwrap().unwrap();
        let carried = split
            .root
            .column_groups
            .iter()
            .find(|definition| definition.field_ids == vec![0, 1])
            .expect("carried group");
        assert_eq!(
            carried.group_id, 7,
            "carried id need not equal min(field_ids)"
        );
        let ids: HashSet<u32> = split
            .root
            .column_groups
            .iter()
            .map(|definition| definition.group_id)
            .collect();
        assert_eq!(ids.len(), split.root.column_groups.len());
        for (definition, reference) in split
            .root
            .column_groups
            .iter()
            .zip(&split.root.column_manifests)
        {
            assert_eq!(definition.group_id, reference.group_id);
        }
        assert_eq!(split.root.max_column_group_id, Some(7));
        assert_eq!(
            split.root.fragments[0]
                .files
                .iter()
                .map(|file| file.path.as_str())
                .collect::<Vec<_>>(),
            vec!["c.lance"],
            "uncovered field 2 stays ungrouped at the root"
        );
    }

    #[test]
    fn dropped_group_member_is_rejected_on_split() {
        // A definition member that is no longer in the schema is a stale
        // manifest: membership changes only through explicit group actions, so
        // the split refuses instead of silently dropping the field.
        let mut manifest = manifest(1, vec![fragment(0, vec![file("a.lance", &[0])])]);
        manifest.column_groups = vec![ColumnGroupDefinition::anonymous(0, vec![0, 1])];
        manifest.column_manifests = vec![reference(0)];
        let error = manifest.split_for_storage(8).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        let message = error.to_string();
        assert!(message.contains("field 1"), "{message}");
        assert!(message.contains("UpdateColumnGroup"), "{message}");
        assert!(message.contains("DropColumnGroup"), "{message}");
    }

    #[test]
    fn removed_member_splits_after_explicit_action() {
        // The action already removed field 1 from the definition and dropped it
        // from the schema; its leftover data file belongs to no group and stays
        // ungrouped at the root.
        let manifest = grouped(
            manifest(
                1,
                vec![fragment(
                    0,
                    vec![file("a.lance", &[0]), file("b.lance", &[1])],
                )],
            ),
            vec![ColumnGroupDefinition::anonymous(0, vec![0])],
        );
        let split = manifest.split_for_storage(8).unwrap().unwrap();
        assert_eq!(split.groups.len(), 1);
        assert_eq!(split.groups[0].field_ids, vec![0]);
        assert_eq!(split.groups[0].fragments[0].files[0].path, "a.lance");
        assert_eq!(
            split.root.fragments[0]
                .files
                .iter()
                .map(|file| file.path.as_str())
                .collect::<Vec<_>>(),
            vec!["b.lance"],
            "the removed member's old file stays at the root"
        );
        let full = split.root.reassemble_column_groups(&split.groups).unwrap();
        assert_eq!(full.fragments[0].files.len(), 2);
    }

    #[test]
    fn new_from_previous_keeps_group_refs() {
        let manifest = manifest(2, vec![fragment(0, vec![file("a.lance", &[0])])]);
        let mut previous = manifest;
        previous.column_groups = vec![ColumnGroupDefinition::anonymous(0, vec![0, 1])];
        previous.column_manifests = vec![reference(0)];
        previous.max_column_group_id = Some(0);
        let next = Manifest::new_from_previous(
            &previous,
            previous.schema.clone(),
            Arc::new(vec![fragment(0, vec![file("b.lance", &[1])])]),
        );
        assert_eq!(next.column_manifests, previous.column_manifests);
        assert_eq!(next.column_groups, previous.column_groups);
        assert_eq!(next.max_column_group_id, Some(0));
    }

    #[test]
    fn pack_size_config_is_validated() {
        let mut manifest = manifest(2, vec![]);
        assert_eq!(manifest.column_groups_pack_size().unwrap(), None);
        manifest
            .config
            .insert(COLUMN_GROUPS_PACK_SIZE_KEY.to_string(), "8".to_string());
        assert_eq!(manifest.column_groups_pack_size().unwrap(), Some(8));
        manifest
            .config
            .insert(COLUMN_GROUPS_PACK_SIZE_KEY.to_string(), "0".to_string());
        assert!(manifest.column_groups_pack_size().is_err());
        manifest
            .config
            .insert(COLUMN_GROUPS_PACK_SIZE_KEY.to_string(), "x".to_string());
        assert!(manifest.column_groups_pack_size().is_err());
    }

    #[test]
    fn preserving_group_field_sets_follow_definitions_only() {
        let grouped_manifest = grouped(
            manifest(4, vec![fragment(0, vec![file("a.lance", &[0])])]),
            vec![
                ColumnGroupDefinition::anonymous(2, vec![0, 1]),
                ColumnGroupDefinition::named(5, "wide", "v1", vec![2]),
            ],
        );
        assert_eq!(
            grouped_manifest
                .column_group_field_sets_preserving_groups()
                .unwrap(),
            vec![vec![0, 1], vec![2]],
            "sets come from definitions, ordered by group id; field 3 stays ungrouped"
        );
        // A plain table has no persisted groups to preserve.
        let plain = manifest(2, vec![fragment(0, vec![file("a.lance", &[0, 1])])]);
        assert!(
            plain
                .column_group_field_sets_preserving_groups()
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn duplicate_named_group_keys_are_rejected() {
        let mut manifest = manifest(4, vec![fragment(0, vec![file("a.lance", &[0])])]);
        manifest.column_groups = vec![
            ColumnGroupDefinition::named(0, "dup", "v1", vec![0, 1]),
            ColumnGroupDefinition::named(2, "dup", "v1", vec![2, 3]),
        ];
        manifest.column_manifests = vec![reference(0), reference(2)];
        manifest.max_column_group_id = Some(2);

        let error = manifest.validate_column_group_refs().unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("dup"), "{error}");
    }

    #[test]
    fn split_keeps_overlays_in_root() {
        use crate::format::overlay::{DataOverlayFile, OverlayCoverage};
        let mut fragment = fragment(0, vec![file("a.lance", &[0]), file("b.lance", &[1])]);
        fragment.overlays = vec![DataOverlayFile {
            data_file: file("overlay.lance", &[0]),
            coverage: OverlayCoverage::Shared(Arc::new(Default::default())),
            committed_version: 1,
        }];
        let manifest = grouped(
            manifest(2, vec![fragment]),
            vec![
                ColumnGroupDefinition::anonymous(0, vec![0]),
                ColumnGroupDefinition::anonymous(1, vec![1]),
            ],
        );
        let split = manifest.split_for_storage(2).unwrap().unwrap();
        assert_eq!(split.root.fragments[0].overlays.len(), 1);
        assert!(
            split
                .groups
                .iter()
                .flat_map(|group| group.fragments.iter())
                .flat_map(|fragment| fragment.files.iter())
                .all(|file| file.path != "overlay.lance"),
            "overlays stay on the root fragment"
        );
    }

    #[test]
    fn reassemble_rejects_duplicate_path() {
        let manifest = grouped(
            manifest(
                2,
                vec![fragment(
                    0,
                    vec![file("a.lance", &[0]), file("b.lance", &[1])],
                )],
            ),
            vec![
                ColumnGroupDefinition::anonymous(0, vec![0]),
                ColumnGroupDefinition::anonymous(1, vec![1]),
            ],
        );
        let split = manifest.split_for_storage(1).unwrap().unwrap();
        let mut groups = split.groups;
        assert_eq!(groups.len(), 2);
        groups[1].fragments[0].files[0].path = "a.lance".to_string();
        assert!(split.root.reassemble_column_groups(&groups).is_err());
    }

    #[test]
    fn default_pack_size_scales_with_width_and_nesting() {
        assert_eq!(default_column_group_pack_size(&schema(64)), 8);
        assert_eq!(default_column_group_pack_size(&schema(128)), 8);
        assert_eq!(default_column_group_pack_size(&schema(544)), 32);
        assert_eq!(default_column_group_pack_size(&schema(1056)), 64);
        assert_eq!(default_column_group_pack_size(&schema(2048)), 128);

        // Four physical columns per top-level field: the leaf budget narrows
        // the 2,048-column default from 128 to 64.
        let mut nested = schema(2048);
        for field in &mut nested.fields {
            field.children = (0..4)
                .map(|idx| {
                    Field::new_arrow(&format!("child_{idx}"), DataType::Int32, true).unwrap()
                })
                .collect();
        }
        assert_eq!(default_column_group_pack_size(&nested), 64);
    }

    #[test]
    fn split_emits_definitions_and_high_water_matching_refs() {
        // Definitions are authoritative for the split output: id 0 is a named
        // group, id 2 is anonymous, and the field metadata names a different
        // group that must be ignored.
        let mut manifest = manifest(
            3,
            vec![fragment(
                0,
                vec![
                    file("a.lance", &[0]),
                    file("b.lance", &[1]),
                    file("c.lance", &[2]),
                ],
            )],
        );
        for field in manifest.schema.fields.iter_mut().take(2) {
            field
                .metadata
                .insert(COLUMN_GROUP_NAME_KEY.to_string(), "legacy".to_string());
            field
                .metadata
                .insert(COLUMN_GROUP_VERSION_KEY.to_string(), "v0".to_string());
        }
        manifest = grouped(
            manifest,
            vec![
                ColumnGroupDefinition::named(0, "price", "v1", vec![0, 1]),
                ColumnGroupDefinition::anonymous(2, vec![2]),
            ],
        );

        let split = manifest.split_for_storage(2).unwrap().unwrap();
        assert_eq!(split.root.column_manifests.len(), 2);
        assert_eq!(split.root.column_groups.len(), 2);
        for (definition, reference) in split
            .root
            .column_groups
            .iter()
            .zip(&split.root.column_manifests)
        {
            assert_eq!(definition.group_id, reference.group_id);
            // The split only fills the pointer fields; the caller writes the
            // group object and fills its content address.
            assert!(reference.manifest_path.is_empty());
            assert_eq!(reference.manifest_size, None);
            assert_eq!(reference.has_indices, None);
        }
        let named = &split.root.column_groups[0];
        assert_eq!(named.group_id, 0);
        assert_eq!(named.field_ids, vec![0, 1]);
        assert_eq!(
            (named.name.as_str(), named.version.as_str()),
            ("price", "v1")
        );
        let anonymous = &split.root.column_groups[1];
        assert_eq!(anonymous.group_id, 2);
        assert_eq!(anonymous.field_ids, vec![2]);
        assert!(anonymous.is_anonymous());
        assert_eq!(split.root.max_column_group_id, Some(2));
        validate_column_group_state(&split.root).unwrap();

        let full = split.root.reassemble_column_groups(&split.groups).unwrap();
        assert_eq!(full.column_groups, split.root.column_groups);
        assert_eq!(full.max_column_group_id, Some(2));
    }

    #[test]
    fn split_keeps_high_water_across_previous_mark_and_unmoved_files() {
        // The new mark is the maximum of the inherited mark and this split's ids.
        let mut base_manifest = manifest(
            2,
            vec![fragment(
                0,
                vec![file("a.lance", &[0]), file("b.lance", &[1])],
            )],
        );
        base_manifest.column_groups = vec![
            ColumnGroupDefinition::anonymous(0, vec![0]),
            ColumnGroupDefinition::anonymous(1, vec![1]),
        ];
        base_manifest.column_manifests = vec![reference(0), reference(1)];
        base_manifest.max_column_group_id = Some(10);
        base_manifest.reader_feature_flags = crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
        base_manifest.writer_feature_flags = crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
        let split = base_manifest.split_for_storage(1).unwrap().unwrap();
        assert_eq!(split.root.max_column_group_id, Some(10));
        assert_eq!(split.root.column_groups.len(), 2);
        validate_column_group_state(&split.root).unwrap();

        // A spanning file stays at the root, and the explicit definitions
        // survive as empty (S2) groups: the sticky layout flag and the
        // high-water mark are both kept.
        let mut spanning = manifest(2, vec![fragment(0, vec![file("all.lance", &[0, 1])])]);
        spanning.column_groups = vec![
            ColumnGroupDefinition::anonymous(0, vec![0]),
            ColumnGroupDefinition::anonymous(1, vec![1]),
        ];
        spanning.column_manifests = vec![reference(0), reference(1)];
        spanning.max_column_group_id = Some(4);
        spanning.reader_feature_flags = crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
        spanning.writer_feature_flags = crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
        let split = spanning.split_for_storage(8).unwrap().unwrap();
        assert_eq!(split.groups.len(), 2);
        assert!(split.groups.iter().all(|group| group.fragments.is_empty()));
        assert_eq!(split.root.column_manifests.len(), 2);
        assert_eq!(split.root.column_groups, spanning.column_groups);
        assert_eq!(split.root.max_column_group_id, Some(4));
        assert_eq!(
            split.root.reader_feature_flags & crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT,
            crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT
        );
        assert_eq!(split.root.fragments[0].files.len(), 1);
        validate_column_group_state(&split.root).unwrap();

        // A manifest with definitions but no persisted mark still bounds the
        // mark by the ids it already uses, so they cannot be handed out again.
        let mut unmarked = manifest(2, vec![fragment(0, vec![file("all.lance", &[0, 1])])]);
        unmarked.column_groups = vec![
            ColumnGroupDefinition::anonymous(0, vec![0]),
            ColumnGroupDefinition::anonymous(2, vec![1]),
        ];
        unmarked.column_manifests = vec![reference(0), reference(2)];
        unmarked.reader_feature_flags = crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
        unmarked.writer_feature_flags = crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
        let split = unmarked.split_for_storage(8).unwrap().unwrap();
        assert_eq!(split.root.column_manifests.len(), 2);
        assert_eq!(split.root.column_groups, unmarked.column_groups);
        assert_eq!(split.root.max_column_group_id, Some(2));
        assert_eq!(split.root.fragments[0].files.len(), 1);
    }

    #[test]
    fn reassemble_validates_definitions_refs_and_high_water() {
        let base_manifest = grouped(
            manifest(
                3,
                vec![fragment(
                    0,
                    vec![file("ab.lance", &[0, 1]), file("c.lance", &[2])],
                )],
            ),
            vec![
                ColumnGroupDefinition::anonymous(0, vec![0, 1]),
                ColumnGroupDefinition::anonymous(2, vec![2]),
            ],
        );
        let split = base_manifest.split_for_storage(2).unwrap().unwrap();
        assert_eq!(split.root.column_groups.len(), 2);
        assert_eq!(split.root.max_column_group_id, Some(2));

        // A loaded group object whose members disagree with its definition is
        // refused.
        let mut wrong_fields = split.root.clone();
        wrong_fields.column_groups[0].field_ids = vec![0];
        let error = wrong_fields
            .reassemble_column_groups(&split.groups)
            .unwrap_err();
        assert!(error.to_string().contains("field ids"), "{error}");

        // A reference whose group_id does not match its definition is refused.
        let mut wrong_ref = split.root.clone();
        wrong_ref.column_manifests[1].group_id = 7;
        let error = wrong_ref
            .reassemble_column_groups(&split.groups)
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("has no column-manifest reference"),
            "{error}"
        );

        // Definitions require a high-water mark that covers every group id.
        let mut missing_mark = split.root.clone();
        missing_mark.max_column_group_id = None;
        let error = missing_mark
            .reassemble_column_groups(&split.groups)
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("without a column-group high-water mark"),
            "{error}"
        );
        let mut low_mark = split.root.clone();
        low_mark.max_column_group_id = Some(1);
        let error = low_mark
            .reassemble_column_groups(&split.groups)
            .unwrap_err();
        assert!(
            error.to_string().contains("below the highest group id 2"),
            "{error}"
        );

        // Definitions without references are invalid.
        let mut no_refs = split.root.clone();
        no_refs.column_manifests.clear();
        let error = no_refs.reassemble_column_groups(&split.groups).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("definitions without column-manifest references"),
            "{error}"
        );

        // A reference without a loaded object is refused even when the counts
        // agree (here the second reference was renumbered).
        let mut unserved = split.root.clone();
        unserved.column_manifests[1].group_id = 5;
        let error = unserved
            .reassemble_column_groups(&split.groups)
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("has no column-manifest reference"),
            "{error}"
        );

        // A loaded object whose members disagree with its reference is refused.
        let wrong_group = split.root.clone();
        let mut groups = split.groups.clone();
        groups[1].field_ids = vec![2, 0];
        let error = wrong_group.reassemble_column_groups(&groups).unwrap_err();
        assert!(
            error.to_string().contains("field ids do not match"),
            "{error}"
        );

        // Two loaded objects for one reference are refused rather than one
        // silently shadowing the other.
        let duplicate_ids = split.root.clone();
        let mut groups = split.groups.clone();
        groups[1].group_id = groups[0].group_id;
        let error = duplicate_ids.reassemble_column_groups(&groups).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("duplicate column-group manifest for group 0"),
            "{error}"
        );

        // Definitions omitted is not a legacy shape that reassembles: a
        // reference set without definitions carries no membership or base.
        let mut legacy = split.root.clone();
        legacy.column_groups.clear();
        let error = legacy.reassemble_column_groups(&split.groups).unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
        assert!(
            error
                .to_string()
                .contains("without column-group definitions"),
            "{error}"
        );

        // An empty LB (no definitions, no refs) is legal and keeps its mark.
        let mut empty_lb = manifest(2, vec![fragment(0, vec![file("a.lance", &[0, 1])])]);
        empty_lb.max_column_group_id = Some(3);
        empty_lb.reader_feature_flags = crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
        empty_lb.writer_feature_flags = crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
        let full = empty_lb.reassemble_column_groups(&[]).unwrap();
        assert!(full.column_groups.is_empty());
        assert!(full.column_manifests.is_empty());
        assert_eq!(full.max_column_group_id, Some(3));
    }

    #[test]
    fn group_manifest_wire_roundtrip_carries_definitions() {
        let mut base_manifest = manifest(
            2,
            vec![fragment(
                0,
                vec![file("a.lance", &[0]), file("b.lance", &[1])],
            )],
        );
        for field in base_manifest.schema.fields.iter_mut() {
            field
                .metadata
                .insert(COLUMN_GROUP_NAME_KEY.to_string(), "wide".to_string());
            field
                .metadata
                .insert(COLUMN_GROUP_VERSION_KEY.to_string(), "v2".to_string());
        }
        let base_manifest = grouped(
            base_manifest,
            vec![ColumnGroupDefinition::named(0, "wide", "v2", vec![0, 1])],
        );
        let split = base_manifest.split_for_storage(2).unwrap().unwrap();
        let root = split.root;
        let proto: pb::Manifest = (&root).into();
        assert_eq!(proto.column_groups.len(), root.column_groups.len());
        assert_eq!(proto.max_column_group_id, root.max_column_group_id);
        let decoded = Manifest::try_from(proto).unwrap();
        assert_eq!(decoded.column_groups, root.column_groups);
        assert_eq!(decoded.max_column_group_id, root.max_column_group_id);
        assert_eq!(decoded.column_manifests, root.column_manifests);
        assert_eq!(decoded.column_groups[0].name, "wide");
        assert_eq!(decoded.column_groups[0].version, "v2");
        assert_eq!(decoded.max_column_group_id, Some(0));
    }

    #[test]
    fn column_manifest_group_id_need_not_match_smallest_field() {
        // The group id is an opaque identity assigned by the writer: zero is
        // valid and it need not be the smallest member (WP3 allocator).
        let group = ColumnManifest {
            group_id: 7,
            field_ids: vec![0, 1],
            fragments: Vec::new(),
            fields: Vec::new(),
            indices: Vec::new(),
        };
        group.validate().unwrap();
        let proto: pb::ColumnManifest = (&group).into();
        assert_eq!(ColumnManifest::try_from(proto).unwrap(), group);
    }

    #[test]
    fn split_carries_definition_identity_members_and_base() {
        // Definitions are authoritative for identity, name/version and data
        // base: the schema metadata disagrees with the definition, and group 5
        // has no data file in this split so its registered base must survive.
        let mut manifest = manifest(3, vec![fragment(0, vec![file("ab.lance", &[0, 1])])]);
        for field in manifest.schema.fields.iter_mut().take(2) {
            field
                .metadata
                .insert(COLUMN_GROUP_NAME_KEY.to_string(), "legacy".to_string());
            field
                .metadata
                .insert(COLUMN_GROUP_VERSION_KEY.to_string(), "v0".to_string());
        }
        let mut remote = ColumnGroupDefinition::anonymous(5, vec![2]);
        remote.base_id = Some(7);
        manifest.column_groups = vec![
            ColumnGroupDefinition::named(4, "price", "v1", vec![0, 1]),
            remote,
        ];
        manifest.column_manifests = vec![
            ColumnManifestRef {
                group_id: 4,
                manifest_path: "_column_manifests/old4.manifest".to_string(),
                manifest_size: Some(1),
                has_indices: Some(false),
            },
            ColumnManifestRef {
                group_id: 5,
                manifest_path: "_column_manifests/old5.manifest".to_string(),
                manifest_size: Some(1),
                has_indices: Some(false),
            },
        ];
        manifest.max_column_group_id = Some(7);

        let split = manifest.split_for_storage(8).unwrap().unwrap();
        let definition4 = split
            .root
            .column_groups
            .iter()
            .find(|definition| definition.group_id == 4)
            .expect("carried definition 4");
        assert_eq!(
            (definition4.name.as_str(), definition4.version.as_str()),
            ("price", "v1")
        );
        assert_eq!(definition4.field_ids, vec![0, 1]);
        let definition5 = split
            .root
            .column_groups
            .iter()
            .find(|definition| definition.group_id == 5)
            .expect("carried definition 5");
        assert_eq!(definition5.base_id, Some(7));
        assert_eq!(definition5.field_ids, vec![2]);
        let reference5 = split
            .root
            .column_manifests
            .iter()
            .find(|reference| reference.group_id == 5)
            .expect("reference 5");
        // The split writes the pointer fields only; the base lives on the
        // carried definition and the object path is filled by the caller.
        assert!(reference5.manifest_path.is_empty());
        assert_eq!(reference5.manifest_size, None);
        assert_eq!(reference5.has_indices, None);
        assert_eq!(split.root.max_column_group_id, Some(7));
        validate_column_group_state(&split.root).unwrap();
    }

    #[test]
    fn projected_assembly_validates_objects_against_definitions() {
        let manifest = grouped(
            manifest(
                3,
                vec![fragment(
                    0,
                    vec![file("ab.lance", &[0, 1]), file("c.lance", &[2])],
                )],
            ),
            vec![
                ColumnGroupDefinition::anonymous(0, vec![0, 1]),
                ColumnGroupDefinition::anonymous(2, vec![2]),
            ],
        );
        let split = manifest.split_for_storage(2).unwrap().unwrap();
        let mut groups = split.groups;
        groups[1].field_ids = vec![2, 0];
        let wanted: HashSet<i32> = [2].into_iter().collect();
        let error = split.root.assemble_projected(&groups, &wanted).unwrap_err();
        assert!(
            error.to_string().contains("field ids do not match"),
            "{error}"
        );

        groups[1].field_ids = vec![2];
        let partial = split.root.assemble_projected(&groups, &wanted).unwrap();
        assert_eq!(partial.fragments[0].files.len(), 1);
        assert_eq!(partial.fragments[0].files[0].path, "c.lance");
    }

    #[test]
    fn plain_table_with_configured_pack_size_is_not_grouped() {
        // The pack size no longer derives groups from a plain table's files.
        let mut manifest = manifest(
            2,
            vec![fragment(
                0,
                vec![file("a.lance", &[0]), file("b.lance", &[1])],
            )],
        );
        manifest
            .config
            .insert(COLUMN_GROUPS_PACK_SIZE_KEY.to_string(), "1".to_string());
        assert!(manifest.split_for_storage(1).unwrap().is_none());
        assert!(manifest.column_groups.is_empty());
        assert!(manifest.max_column_group_id.is_none());
    }

    #[test]
    fn uncovered_fields_stay_at_the_root() {
        // Only fields named by a definition join a group. A field with no
        // definition is never packed into one and keeps its file at the root.
        let manifest = grouped(
            manifest(
                3,
                vec![fragment(
                    0,
                    vec![
                        file("a.lance", &[0]),
                        file("b.lance", &[1]),
                        file("c.lance", &[2]),
                    ],
                )],
            ),
            vec![ColumnGroupDefinition::anonymous(0, vec![0])],
        );
        let split = manifest.split_for_storage(1).unwrap().unwrap();
        assert_eq!(split.groups.len(), 1);
        assert_eq!(split.groups[0].field_ids, vec![0]);
        assert_eq!(split.groups[0].fragments[0].files.len(), 1);
        assert_eq!(
            split.root.fragments[0]
                .files
                .iter()
                .map(|file| file.path.as_str())
                .collect::<Vec<_>>(),
            vec!["b.lance", "c.lance"]
        );
        let full = split.root.reassemble_column_groups(&split.groups).unwrap();
        assert_eq!(full.fragments[0].files.len(), 3);
    }

    #[test]
    fn sharding_rejects_uncovered_fields() {
        let mut manifest = grouped(
            manifest(2, vec![fragment(0, vec![file("a.lance", &[0, 1])])]),
            vec![ColumnGroupDefinition::anonymous(0, vec![0])],
        );
        manifest.config.insert(
            COLUMN_GROUPS_SHARD_SCHEMA_KEY.to_string(),
            "true".to_string(),
        );
        let error = manifest.split_for_storage(1).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        let message = error.to_string();
        assert!(message.contains("uncovered fields"), "{message}");
        assert!(message.contains('1'), "{message}");
    }

    #[test]
    fn definitions_without_live_members_are_rejected() {
        // A definition member that is not a live schema field is refused, not
        // filtered out.
        let stale = grouped(
            manifest(2, vec![fragment(0, vec![file("a.lance", &[0])])]),
            vec![ColumnGroupDefinition::anonymous(0, vec![3])],
        );
        let error = stale.split_for_storage(8).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("field 3"), "{error}");

        // An empty member list is not a valid group either.
        let empty = grouped(
            manifest(2, vec![fragment(0, vec![file("a.lance", &[0])])]),
            vec![
                ColumnGroupDefinition::anonymous(0, vec![0]),
                ColumnGroupDefinition::anonymous(1, vec![]),
            ],
        );
        let error = empty.split_for_storage(8).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("no field ids"), "{error}");
    }

    #[test]
    fn files_must_live_on_their_groups_definition_base() {
        // Group 0 is defined on base 7, but its file has no base.
        let mismatch = grouped(
            manifest(2, vec![fragment(0, vec![file("a.lance", &[0])])]),
            vec![
                ColumnGroupDefinition {
                    base_id: Some(7),
                    ..ColumnGroupDefinition::anonymous(0, vec![0])
                },
                ColumnGroupDefinition::anonymous(1, vec![1]),
            ],
        );
        let error = mismatch.split_for_storage(8).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        let message = error.to_string();
        assert!(message.contains("a.lance"), "{message}");
        assert!(message.contains("move_column_group"), "{message}");
        assert!(message.contains("RegroupColumnGroupsRequest"), "{message}");

        // The same layout with its file already on base 7 splits cleanly.
        let matching = grouped(
            manifest(
                2,
                vec![fragment(0, vec![file_on_base("a.lance", &[0], Some(7))])],
            ),
            vec![
                ColumnGroupDefinition {
                    base_id: Some(7),
                    ..ColumnGroupDefinition::anonymous(0, vec![0])
                },
                ColumnGroupDefinition::anonymous(1, vec![1]),
            ],
        );
        let split = matching.split_for_storage(8).unwrap().unwrap();
        assert_eq!(split.groups[0].fragments[0].files[0].base_id, Some(7));
        assert!(split.groups[1].fragments.is_empty());
        assert_eq!(split.root.column_groups[0].base_id, Some(7));
    }

    #[test]
    fn split_orders_groups_by_group_id() {
        let manifest = grouped(
            manifest(
                2,
                vec![fragment(
                    0,
                    vec![file("a.lance", &[0]), file("b.lance", &[1])],
                )],
            ),
            vec![
                ColumnGroupDefinition::named(5, "later", "v1", vec![1]),
                ColumnGroupDefinition::anonymous(2, vec![0]),
            ],
        );
        let split = manifest.split_for_storage(8).unwrap().unwrap();
        assert_eq!(
            split
                .root
                .column_groups
                .iter()
                .map(|definition| definition.group_id)
                .collect::<Vec<_>>(),
            vec![2, 5]
        );
        assert_eq!(
            split
                .root
                .column_manifests
                .iter()
                .map(|reference| reference.group_id)
                .collect::<Vec<_>>(),
            vec![2, 5]
        );
        assert_eq!(
            split
                .groups
                .iter()
                .map(|group| group.group_id)
                .collect::<Vec<_>>(),
            vec![2, 5]
        );
        // Each group object aligns with the definition at the same index.
        assert_eq!(split.groups[0].field_ids, vec![0]);
        assert_eq!(split.groups[1].field_ids, vec![1]);
    }
}
