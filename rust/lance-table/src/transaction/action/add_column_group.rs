// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Mint a column-group definition in the complete column-group layout (B).

use std::collections::HashSet;

use super::apply::column_group::validate_group_name_version;
use super::apply::{ApplyError, ApplyResult, WorkingManifest};
use super::{FieldRef, Footprint, Ref};
use crate::format::{ColumnGroupDefinition, pb_actions};
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};

/// Mint a new column group.
///
/// The group id is allocated by apply from the manifest's `max_column_group_id`
/// high-water mark; `local` is the token later actions in the same operation
/// name the group by. Replay onto a newer version allocates a fresh id and
/// re-resolves every `Ref::Local`, so the action never bakes in a group id.
///
/// The group definitions are PROVISIONAL wire (Action tag 30) pending a
/// maintainer allocation; group objects are written at publish, not by apply.
///
/// ```
/// use lance_table::transaction::action::{AddColumnGroup, FieldRef};
/// let group = AddColumnGroup::try_new(
///     0,
///     "price".into(),
///     "v1".into(),
///     vec![FieldRef::Committed(1)],
///     None,
/// )?;
/// assert_eq!(group.local(), 0);
/// # Ok::<(), lance_core::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, DeepSizeOf)]
pub struct AddColumnGroup {
    local: u32,
    name: String,
    version: String,
    field_ids: Vec<FieldRef>,
    base: Option<Ref>,
}

impl AddColumnGroup {
    /// Create a group definition with a non-empty, distinct list of member
    /// fields and a name/version pair that is either both empty (anonymous) or
    /// both non-empty (named). Manifest-dependent rules -- field existence,
    /// top-level membership, uniqueness across groups, base registration, and
    /// blob/lineage/placement constraints -- are enforced when apply runs.
    pub fn try_new(
        local: u32,
        name: String,
        version: String,
        field_ids: Vec<FieldRef>,
        base: Option<Ref>,
    ) -> Result<Self> {
        validate_group_name_version(&name, &version, "AddColumnGroup")?;
        if field_ids.is_empty() {
            return Err(Error::invalid_input(
                "AddColumnGroup.field_ids must not be empty",
            ));
        }
        let mut seen = HashSet::with_capacity(field_ids.len());
        for field in &field_ids {
            if matches!(field, FieldRef::Committed(id) if *id < 0) {
                return Err(Error::invalid_input(format!(
                    "AddColumnGroup.field_ids contains reserved {field}; a column group owns \
                     schema fields only"
                )));
            }
            if !seen.insert(*field) {
                return Err(Error::invalid_input(format!(
                    "AddColumnGroup.field_ids repeats {field}"
                )));
            }
        }
        Ok(Self {
            local,
            name,
            version,
            field_ids,
            base,
        })
    }

    /// The token later actions name the minted group by.
    pub fn local(&self) -> u32 {
        self.local
    }

    /// The group name; empty together with `version` for an anonymous group.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The group version; empty together with `name` for an anonymous group.
    pub fn version(&self) -> &str {
        &self.version
    }

    /// Ordered member fields, before resolving local references.
    pub fn field_ids(&self) -> &[FieldRef] {
        &self.field_ids
    }

    /// The group's data base; `None` is the dataset root.
    pub fn base(&self) -> Option<Ref> {
        self.base
    }

    pub(super) fn apply(&self, state: &mut WorkingManifest) -> ApplyResult<()> {
        // Re-checked here (not only in the constructor) so every path that
        // reaches apply enforces the pair rule.
        validate_group_name_version(&self.name, &self.version, "AddColumnGroup")?;
        let field_ids = state.resolve_group_fields(&self.field_ids, "AddColumnGroup")?;
        state.check_group_members_exist(&field_ids, "AddColumnGroup")?;
        state.check_members_ungrouped(&field_ids, "AddColumnGroup")?;
        state.check_group_key_free(&self.name, &self.version, None)?;
        let base_id = self
            .base
            .map(|reference| state.resolve_group_base(reference, "AddColumnGroup"))
            .transpose()?;
        state.check_group_placement(&field_ids, base_id, "AddColumnGroup")?;

        let group_id = state.mint_group(self.local)?;
        let definition = ColumnGroupDefinition {
            group_id,
            name: self.name.clone(),
            version: self.version.clone(),
            field_ids,
            base_id,
        };
        definition.validate().map_err(ApplyError::rejection)?;
        state.push_group(definition);
        Ok(())
    }

    /// Group metadata is not row data: a reader sees the same rows before and
    /// after a group is defined.
    pub(super) fn is_data_change(&self) -> bool {
        false
    }

    /// Record what minting a group depends on: the whole group state (a new
    /// definition and high-water mark are written), the set of named keys when
    /// the group installs one, and the root data and existence of every
    /// committed member field, so a concurrent root append or drop of a field
    /// the group is about to own conflicts. A new group has no committed
    /// definition or data yet, so there is nothing else to claim.
    ///
    /// A base given as `Ref::Local` is registered by an `AddBase` in the same
    /// operation, which claims its name and location; a committed base is
    /// immutable (bases are only ever added), so no base part is needed here.
    pub(super) fn footprint(&self, footprint: &mut Footprint) {
        footprint.touch_column_group_set();
        if !self.name.is_empty() {
            footprint.touch_column_group_name();
        }
        for field in &self.field_ids {
            if let FieldRef::Committed(id) = field {
                footprint.require_field(*field);
                footprint.touch_column_group_field_data(*id);
            }
        }
        // The committed members are being re-homed into a group: a concurrent
        // index write over any of them cannot land, and committed, this counts
        // as a group change over those fields.
        footprint.record_column_group_change(
            self.field_ids.iter().filter_map(|field| field.committed()),
        );
    }
}

impl From<&AddColumnGroup> for pb_actions::AddColumnGroup {
    fn from(value: &AddColumnGroup) -> Self {
        Self {
            local: value.local,
            name: value.name.clone(),
            version: value.version.clone(),
            field_ids: value.field_ids.iter().copied().map(Into::into).collect(),
            base: value.base.map(Into::into),
        }
    }
}

impl TryFrom<pb_actions::AddColumnGroup> for AddColumnGroup {
    type Error = Error;

    fn try_from(message: pb_actions::AddColumnGroup) -> Result<Self> {
        Self::try_new(
            message.local,
            message.name,
            message.version,
            message
                .field_ids
                .into_iter()
                .map(FieldRef::try_from)
                .collect::<Result<Vec<_>>>()?,
            message.base.map(Ref::try_from).transpose()?,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
    use crate::format::{BasePath, RowIdMeta};
    use crate::transaction::action::test_support::{
        added_field, apply, backed_manifest, manifest_with_base, one_column_file, unbacked_manifest,
    };
    use crate::transaction::action::{
        Action, AddBase, AddDataFile, AddField, CompositeOperation, DropColumnGroup, ResetTable,
        UpdateColumnGroup, UserStep,
    };
    use crate::transaction::test_support::default_build_config;
    use crate::transaction::{Operation, ReadVersionState, Transaction};
    use arrow_schema::{DataType, Field as ArrowField};
    use lance_arrow::BLOB_META_KEY;
    use lance_core::Error;
    use rstest::rstest;
    use std::collections::HashMap;
    use std::sync::Arc;

    fn add(local: u32, fields: Vec<FieldRef>, base: Option<Ref>) -> Action {
        Action::AddColumnGroup(
            AddColumnGroup::try_new(local, String::new(), String::new(), fields, base).unwrap(),
        )
    }

    fn add_named(local: u32, name: &str, version: &str, fields: Vec<FieldRef>) -> Action {
        Action::AddColumnGroup(
            AddColumnGroup::try_new(local, name.into(), version.into(), fields, None).unwrap(),
        )
    }

    fn false_base(local: u32, path: &str) -> Action {
        Action::AddBase(AddBase::new(
            local,
            BasePath::new(0, path.into(), None, false),
        ))
    }

    fn true_base(local: u32, path: &str) -> Action {
        Action::AddBase(AddBase::new(
            local,
            BasePath::new(0, path.into(), None, true),
        ))
    }

    #[test]
    fn test_add_group_allocates_zero_then_one_and_records_high_water() {
        let read = unbacked_manifest();
        let next = apply(
            &read,
            vec![
                Action::AddField(AddField::new(0, added_field("a"))),
                add(0, vec![FieldRef::Committed(0)], None),
                add_named(1, "price", "v1", vec![FieldRef::Local(0)]),
            ],
        )
        .unwrap();
        assert_eq!(
            next.column_groups
                .iter()
                .map(|definition| (
                    definition.group_id,
                    definition.name.as_str(),
                    definition.version.as_str(),
                    definition.field_ids.clone(),
                ))
                .collect::<Vec<_>>(),
            vec![(0, "", "", vec![0]), (1, "price", "v1", vec![1]),]
        );
        assert_eq!(next.max_column_group_id, Some(1));
        assert_eq!(
            next.reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT,
            FLAG_COLUMN_GROUP_LAYOUT
        );
        assert_eq!(
            next.writer_feature_flags & FLAG_COLUMN_GROUP_LAYOUT,
            FLAG_COLUMN_GROUP_LAYOUT
        );
        // The in-memory manifest keeps placeholder refs consistent with the
        // new definitions; publish fills in paths and sizes.
        assert_eq!(next.column_manifests.len(), 2);
        assert_eq!(next.column_manifests[0].group_id, 0);
        assert_eq!(next.column_manifests[1].group_id, 1);
    }

    #[rstest]
    #[case::empty_fields(Vec::new(), "", "", "field_ids must not be empty")]
    #[case::duplicate_field(vec![FieldRef::Committed(0), FieldRef::Committed(0)], "", "", "repeats field 0")]
    #[case::reserved_field(vec![FieldRef::Committed(-3)], "", "", "reserved field -3")]
    #[case::name_without_version(vec![FieldRef::Committed(0)], "price", "", "sets column-group name")]
    #[case::version_without_name(vec![FieldRef::Committed(0)], "", "v1", "sets column-group name")]
    fn test_invalid_add_group_is_rejected_by_constructor_and_decoder(
        #[case] fields: Vec<FieldRef>,
        #[case] name: &str,
        #[case] version: &str,
        #[case] message: &str,
    ) {
        let wire = pb_actions::AddColumnGroup {
            local: 0,
            name: name.into(),
            version: version.into(),
            field_ids: fields.iter().copied().map(Into::into).collect(),
            base: None,
        };
        for result in [
            AddColumnGroup::try_new(0, name.into(), version.into(), fields, None),
            AddColumnGroup::try_from(wire),
        ] {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
            assert!(error.to_string().contains(message), "{error}");
        }
    }

    #[test]
    fn test_add_group_accepts_same_op_add_field_and_add_base_locals() {
        let next = apply(
            &unbacked_manifest(),
            vec![
                false_base(0, "s3://bucket/group-base"),
                Action::AddField(AddField::new(0, added_field("a"))),
                Action::AddColumnGroup(
                    AddColumnGroup::try_new(
                        0,
                        "price".into(),
                        "v1".into(),
                        vec![FieldRef::Local(0)],
                        Some(Ref::Local(0)),
                    )
                    .unwrap(),
                ),
            ],
        )
        .unwrap();
        let definition = &next.column_groups[0];
        assert_eq!(definition.field_ids, vec![1]);
        assert_eq!(definition.base_id, Some(1));
        assert_eq!(next.base_paths[&1].path, "s3://bucket/group-base");
        assert_eq!(next.max_column_group_id, Some(0));
    }

    #[test]
    fn test_add_group_committed_base_refs_must_exist_at_the_read_version() {
        // A base minted in the same operation is named by its Local token; a
        // committed reference to the id it will receive is above the read
        // version's base mark and is rejected.
        let error = apply(
            &unbacked_manifest(),
            vec![
                false_base(0, "s3://bucket/group-base"),
                add(0, vec![FieldRef::Committed(0)], Some(Ref::Committed(1))),
            ],
        )
        .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains("base 1") && error.to_string().contains("high-water mark"),
            "{error}"
        );

        // A committed id in range that names no registered base is rejected.
        let mut read = unbacked_manifest();
        read.base_paths
            .insert(2, BasePath::new(2, "s3://bucket/two".into(), None, false));
        let error = apply(
            &read,
            vec![add(
                0,
                vec![FieldRef::Committed(0)],
                Some(Ref::Committed(1)),
            )],
        )
        .unwrap_err();
        assert!(error.to_string().contains("names no base path"), "{error}");
    }

    #[test]
    fn test_add_group_rejects_a_dataset_root_layout_base() {
        let error = apply(
            &unbacked_manifest(),
            vec![
                true_base(0, "s3://bucket/root-layout"),
                add(0, vec![FieldRef::Committed(0)], Some(Ref::Local(0))),
            ],
        )
        .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains("is_dataset_root=true"),
            "{error}"
        );
        assert!(error.to_string().contains("false base"), "{error}");
    }

    #[test]
    fn test_add_group_rejects_a_registered_true_base_by_committed_ref() {
        let mut read = manifest_with_base();
        read.base_paths.insert(
            2,
            BasePath::new(
                2,
                "s3://bucket/extra-root".into(),
                Some("extra".into()),
                true,
            ),
        );
        let error = apply(
            &read,
            vec![add(
                0,
                vec![FieldRef::Committed(0)],
                Some(Ref::Committed(2)),
            )],
        )
        .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(
            error.to_string().contains("is_dataset_root=true"),
            "{error}"
        );
    }

    #[test]
    fn test_add_group_rejects_members_that_are_missing_nested_or_already_grouped() {
        let read = apply(
            &unbacked_manifest(),
            vec![Action::AddField(AddField::new(0, added_field("a")))],
        )
        .unwrap();

        // Missing field id: the read version has handed out field 7's id (so
        // the committed ref is in range) but no live field carries it.
        let mut with_marks = read.clone();
        with_marks.max_allocated_field_id = Some(7);
        with_marks.writer_feature_flags |= crate::feature_flags::FLAG_NON_REUSABLE_FIELD_IDS;
        let error = apply(
            &with_marks,
            vec![add(0, vec![FieldRef::Committed(7)], None)],
        )
        .unwrap_err();
        assert!(error.to_string().contains("field 7"), "{error}");
        assert!(error.to_string().contains("top-level"), "{error}");

        // Nested field: a struct's child is not a top-level member.
        let mut nested = unbacked_manifest();
        nested.schema = lance_core::datatypes::Schema::try_from(&arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("id", arrow_schema::DataType::Int32, true),
            arrow_schema::Field::new(
                "s",
                arrow_schema::DataType::Struct(
                    vec![arrow_schema::Field::new(
                        "child",
                        arrow_schema::DataType::Int32,
                        true,
                    )]
                    .into(),
                ),
                true,
            ),
        ]))
        .unwrap();
        let child_id = nested.schema.field("s").unwrap().children[0].id;
        let error = apply(
            &nested,
            vec![add(0, vec![FieldRef::Committed(child_id)], None)],
        )
        .unwrap_err();
        assert!(error.to_string().contains("top-level"), "{error}");

        // Already grouped, including a group minted in the same operation.
        let error = apply(
            &read,
            vec![
                add(0, vec![FieldRef::Committed(0)], None),
                add(1, vec![FieldRef::Committed(0)], None),
            ],
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("already belongs to column group 0"),
            "{error}"
        );
    }

    #[test]
    fn test_add_group_rejects_duplicate_named_keys_but_allows_many_anonymous_groups() {
        let read = unbacked_manifest();
        let error = apply(
            &read,
            vec![
                Action::AddField(AddField::new(0, added_field("a"))),
                add_named(0, "price", "v1", vec![FieldRef::Committed(0)]),
                add_named(1, "price", "v1", vec![FieldRef::Local(0)]),
            ],
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("already used by column group 0"),
            "{error}"
        );

        let next = apply(
            &read,
            vec![
                Action::AddField(AddField::new(0, added_field("a"))),
                add(0, vec![FieldRef::Committed(0)], None),
                add(1, vec![FieldRef::Local(0)], None),
            ],
        )
        .unwrap();
        assert_eq!(next.column_groups.len(), 2);
        assert!(
            next.column_groups
                .iter()
                .all(|definition| definition.is_anonymous())
        );
    }

    #[test]
    fn test_add_group_rejects_duplicate_and_unbound_local_tokens() {
        let read = unbacked_manifest();
        let error = apply(
            &read,
            vec![
                Action::AddField(AddField::new(0, added_field("a"))),
                add(0, vec![FieldRef::Committed(0)], None),
                add(0, vec![FieldRef::Local(0)], None),
            ],
        )
        .unwrap_err();
        assert!(error.to_string().contains("token 0"), "{error}");
        assert!(
            error.to_string().contains("minted more than once"),
            "{error}"
        );

        let error = apply(
            &read,
            vec![Action::DropColumnGroup(DropColumnGroup::new(Ref::Local(0)))],
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("local column group token 0"),
            "{error}"
        );
        assert!(error.to_string().contains("no earlier action"), "{error}");
    }

    #[test]
    fn test_add_group_rejects_exhausted_high_water() {
        let mut read = unbacked_manifest();
        read.max_column_group_id = Some(u32::MAX);
        let error = apply(&read, vec![add(0, vec![FieldRef::Committed(0)], None)]).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("column group id"), "{error}");
        assert!(error.to_string().contains(&u32::MAX.to_string()), "{error}");
    }

    #[test]
    fn test_add_group_rejects_committed_id_above_the_read_mark() {
        // The read version never allocated a group; the landing version has
        // group 0, minted by a concurrent commit. Naming it as Committed must
        // be rejected, while the group id 0 itself is a real id.
        let read = unbacked_manifest();
        let landing = apply(
            &read,
            vec![
                add(0, vec![FieldRef::Committed(0)], None),
                Action::DropColumnGroup(DropColumnGroup::new(Ref::Local(0))),
            ],
        )
        .unwrap();
        assert!(landing.column_groups.is_empty());
        let error = apply_after_reading(
            &read,
            &landing,
            vec![Action::UpdateColumnGroup(
                UpdateColumnGroup::try_new(
                    Ref::Committed(0),
                    Some("renamed".into()),
                    Some("v2".into()),
                    vec![],
                    vec![],
                    None,
                    false,
                )
                .unwrap(),
            )],
        )
        .unwrap_err();
        assert!(error.to_string().contains("column group 0"), "{error}");
        assert!(error.to_string().contains("high-water mark"), "{error}");
    }

    #[test]
    fn test_retry_reallocates_group_ids_through_local_tokens() {
        let read = apply(
            &unbacked_manifest(),
            vec![Action::AddField(AddField::new(0, added_field("a")))],
        )
        .unwrap();
        // A concurrent commit allocated group id 0 for field 0.
        let landing = apply(&read, vec![add(0, vec![FieldRef::Committed(0)], None)]).unwrap();
        assert_eq!(landing.max_column_group_id, Some(0));
        let actions = vec![
            Action::AddColumnGroup(
                AddColumnGroup::try_new(
                    0,
                    "ours".into(),
                    "v1".into(),
                    vec![FieldRef::Committed(1)],
                    None,
                )
                .unwrap(),
            ),
            Action::UpdateColumnGroup(
                UpdateColumnGroup::try_new(
                    Ref::Local(0),
                    Some("ours".into()),
                    Some("v2".into()),
                    vec![],
                    vec![],
                    None,
                    false,
                )
                .unwrap(),
            ),
        ];
        let next = apply_after_reading(&read, &landing, actions).unwrap();
        assert_eq!(
            next.column_groups
                .iter()
                .map(|definition| (
                    definition.group_id,
                    definition.name.as_str(),
                    definition.version.as_str(),
                ))
                .collect::<Vec<_>>(),
            vec![(0, "", ""), (1, "ours", "v2")]
        );
        assert_eq!(next.max_column_group_id, Some(1));
    }

    #[test]
    fn test_add_group_does_not_reuse_a_dropped_id() {
        let read = unbacked_manifest();
        let next = apply(
            &read,
            vec![
                add(0, vec![FieldRef::Committed(0)], None),
                Action::DropColumnGroup(DropColumnGroup::new(Ref::Local(0))),
                add(1, vec![FieldRef::Committed(0)], None),
            ],
        )
        .unwrap();
        assert_eq!(
            next.column_groups
                .iter()
                .map(|definition| definition.group_id)
                .collect::<Vec<_>>(),
            vec![1]
        );
        assert_eq!(next.max_column_group_id, Some(1));
        assert!(
            next.column_manifests
                .iter()
                .all(|reference| reference.group_id == 1)
        );
    }

    #[test]
    fn test_reset_keeps_the_group_high_water_and_drops_definitions() {
        let read = apply(
            &unbacked_manifest(),
            vec![add_named(0, "price", "v1", vec![FieldRef::Committed(0)])],
        )
        .unwrap();
        assert_eq!(read.max_column_group_id, Some(0));
        let next = apply(
            &read,
            vec![
                Action::ResetTable(ResetTable),
                Action::AddField(AddField::new(0, added_field("a"))),
                add_named(1, "price", "v2", vec![FieldRef::Local(0)]),
            ],
        )
        .unwrap();
        assert_eq!(next.column_groups.len(), 1);
        assert_eq!(next.column_groups[0].group_id, 1);
        assert_eq!(next.column_groups[0].field_ids, vec![1]);
        assert_eq!(next.max_column_group_id, Some(1));

        // Reset alone keeps the mark and leaves an empty B layout.
        let reset = apply(&read, vec![Action::ResetTable(ResetTable)]).unwrap();
        assert!(reset.column_groups.is_empty());
        assert!(reset.column_manifests.is_empty());
        assert_eq!(reset.max_column_group_id, Some(0));
        assert_eq!(
            reset.reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT,
            FLAG_COLUMN_GROUP_LAYOUT
        );
    }

    #[test]
    fn test_add_group_rejects_committed_ref_after_a_concurrent_drop() {
        // At read, group 0 existed. The landing version dropped it, so a
        // committed reference to it no longer names a live group.
        let read = apply(
            &unbacked_manifest(),
            vec![add(0, vec![FieldRef::Committed(0)], None)],
        )
        .unwrap();
        let landing = apply(
            &read,
            vec![Action::DropColumnGroup(DropColumnGroup::new(
                Ref::Committed(0),
            ))],
        )
        .unwrap();
        let error = apply_after_reading(
            &read,
            &landing,
            vec![Action::UpdateColumnGroup(
                UpdateColumnGroup::try_new(
                    Ref::Committed(0),
                    Some("renamed".into()),
                    Some("v2".into()),
                    vec![],
                    vec![],
                    None,
                    false,
                )
                .unwrap(),
            )],
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("names no column group"),
            "{error}"
        );
    }

    #[test]
    fn test_checked_steps_isolate_group_allocations() {
        let read = apply(
            &unbacked_manifest(),
            vec![Action::AddField(AddField::new(0, added_field("a")))],
        )
        .unwrap();
        let initial = WorkingManifest::at_read_version(
            std::sync::Arc::new(read),
            vec![],
            &default_build_config(),
        )
        .unwrap();
        let first = initial
            .apply_step_checked(&UserStep::new(
                "first group",
                vec![Action::AddColumnGroup(
                    AddColumnGroup::try_new(
                        0,
                        "a".into(),
                        "v1".into(),
                        vec![FieldRef::Committed(0)],
                        None,
                    )
                    .unwrap(),
                )],
            ))
            .unwrap();
        let error = first
            .apply_step_checked(&UserStep::new(
                "rejected group\n",
                vec![Action::UpdateColumnGroup(
                    UpdateColumnGroup::try_new(
                        Ref::Local(9),
                        Some("renamed".into()),
                        Some("v2".into()),
                        vec![],
                        vec![],
                        None,
                        false,
                    )
                    .unwrap(),
                )],
            ))
            .err()
            .unwrap();
        assert!(error.to_string().contains("token 9"), "{error}");
        let second = first
            .apply_step_checked(&UserStep::new(
                "second group",
                vec![Action::AddColumnGroup(
                    AddColumnGroup::try_new(
                        1,
                        "b".into(),
                        "v1".into(),
                        vec![FieldRef::Committed(1)],
                        None,
                    )
                    .unwrap(),
                )],
            ))
            .unwrap();
        let (manifest, _) = second.build_manifest().unwrap();
        assert_eq!(manifest.max_column_group_id, Some(1));
        assert_eq!(manifest.column_groups.len(), 2);
    }

    fn blob_field() -> lance_core::datatypes::Field {
        lance_core::datatypes::Field::try_from(
            ArrowField::new("blob", DataType::LargeBinary, true)
                .with_metadata(HashMap::from([(BLOB_META_KEY.into(), "true".into())])),
        )
        .unwrap()
    }

    fn spilled_lineage_manifest() -> crate::format::Manifest {
        let mut manifest = backed_manifest();
        let mut fragment = manifest.fragments[0].clone();
        let mut file = fragment.files[0].clone();
        file.fields = vec![0, lance_core::ROW_ID_FIELD_ID].into();
        fragment.files = vec![file];
        fragment.row_id_meta = Some(RowIdMeta::Column);
        manifest.fragments = Arc::new(vec![fragment]);
        manifest
    }

    #[test]
    fn test_add_group_keeps_blob_and_lineage_groups_at_the_root() {
        let blob_read = apply(
            &unbacked_manifest(),
            vec![Action::AddField(AddField::new(0, blob_field()))],
        )
        .unwrap();
        // The blob field (id 1) must stay at the root.
        let error = apply(
            &blob_read,
            vec![
                false_base(0, "s3://bucket/g"),
                add(1, vec![FieldRef::Committed(1)], Some(Ref::Local(0))),
            ],
        )
        .unwrap_err();
        assert!(error.to_string().contains("blob field"), "{error}");
        assert!(error.to_string().contains("root base"), "{error}");
        // A root group may hold the blob field.
        let root = apply(&blob_read, vec![add(1, vec![FieldRef::Committed(1)], None)]).unwrap();
        assert_eq!(root.column_groups[0].base_id, None);

        // A group whose data file carries a spilled row-lineage column must
        // also stay at the root.
        let lineage_read = spilled_lineage_manifest();
        let error = apply(
            &lineage_read,
            vec![
                false_base(0, "s3://bucket/g"),
                add(0, vec![FieldRef::Committed(0)], Some(Ref::Local(0))),
            ],
        )
        .unwrap_err();
        assert!(error.to_string().contains("row-lineage"), "{error}");
        let root = apply(
            &lineage_read,
            vec![add(0, vec![FieldRef::Committed(0)], None)],
        )
        .unwrap();
        assert_eq!(root.column_groups[0].base_id, None);
    }

    #[test]
    fn test_high_water_never_decreases_across_drop_and_empty_layout() {
        let mut read = unbacked_manifest();
        read.max_column_group_id = Some(4);
        read.reader_feature_flags = FLAG_COLUMN_GROUP_LAYOUT;
        read.writer_feature_flags = FLAG_COLUMN_GROUP_LAYOUT;
        let created = apply(&read, vec![add(0, vec![FieldRef::Committed(0)], None)]).unwrap();
        assert_eq!(created.column_groups[0].group_id, 5);
        assert_eq!(created.max_column_group_id, Some(5));

        let dropped = apply(
            &created,
            vec![Action::DropColumnGroup(DropColumnGroup::new(
                Ref::Committed(5),
            ))],
        )
        .unwrap();
        assert!(dropped.column_groups.is_empty());
        assert!(dropped.column_manifests.is_empty());
        assert_eq!(dropped.max_column_group_id, Some(5));
        assert_eq!(
            dropped.reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT,
            FLAG_COLUMN_GROUP_LAYOUT
        );
        assert_eq!(
            dropped.writer_feature_flags & FLAG_COLUMN_GROUP_LAYOUT,
            FLAG_COLUMN_GROUP_LAYOUT
        );
        // The next allocation continues above the preserved mark.
        let re_added = apply(&dropped, vec![add(0, vec![FieldRef::Committed(0)], None)]).unwrap();
        assert_eq!(re_added.column_groups[0].group_id, 6);
        assert_eq!(re_added.max_column_group_id, Some(6));
    }

    #[test]
    fn test_split_for_storage_preserves_action_definitions_and_base() {
        // A backfilled root table with two data files plus a field with no data.
        let read = apply(
            &backed_manifest(),
            vec![
                Action::AddField(AddField::new(0, added_field("a"))),
                Action::AddDataFile(
                    AddDataFile::try_new_unchecked(
                        Ref::Committed(0),
                        one_column_file("data/a.lance"),
                        vec![FieldRef::Local(0)],
                        None,
                        true,
                    )
                    .unwrap(),
                ),
                Action::AddField(AddField::new(1, added_field("b"))),
            ],
        )
        .unwrap();
        let next = apply(
            &read,
            vec![
                false_base(0, "s3://bucket/g"),
                Action::AddColumnGroup(
                    AddColumnGroup::try_new(
                        0,
                        "price".into(),
                        "v1".into(),
                        vec![FieldRef::Committed(0), FieldRef::Committed(1)],
                        None,
                    )
                    .unwrap(),
                ),
                Action::AddColumnGroup(
                    AddColumnGroup::try_new(
                        1,
                        String::new(),
                        String::new(),
                        vec![FieldRef::Committed(2)],
                        Some(Ref::Local(0)),
                    )
                    .unwrap(),
                ),
            ],
        )
        .unwrap();
        // apply leaves placeholder refs; split_for_storage turns them into the
        // persistable group objects without changing the action-assigned ids,
        // names, versions or bases.
        let split = next.split_for_storage(8).unwrap().unwrap();
        assert_eq!(
            split
                .root
                .column_groups
                .iter()
                .map(|definition| (
                    definition.group_id,
                    definition.name.as_str(),
                    definition.version.as_str(),
                    definition.field_ids.clone(),
                    definition.base_id,
                ))
                .collect::<Vec<_>>(),
            vec![
                (0, "price", "v1", vec![0, 1], None),
                (1, "", "", vec![2], Some(1)),
            ]
        );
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
        // The backfilled files moved into group 0; the file-less group 1 is an
        // empty (S2) group on its false base.
        assert_eq!(split.groups[0].field_ids, vec![0, 1]);
        assert_eq!(split.groups[0].fragments[0].files.len(), 2);
        assert_eq!(split.groups[1].field_ids, vec![2]);
        assert!(split.groups[1].fragments.is_empty());
        // The split reassembles back to the full table.
        let full = split.root.reassemble_column_groups(&split.groups).unwrap();
        assert_eq!(full.schema.fields.len(), 3);
        assert_eq!(full.fragments[0].files.len(), 2);
        assert_eq!(full.column_groups, next.column_groups);
    }

    #[test]
    fn test_split_for_storage_keeps_groups_when_no_data_can_move() {
        // Explicit groups over a spanning root file: the definitions stay,
        // every group is empty, and the spanning file remains at the root.
        let with_file = apply(
            &apply(
                &unbacked_manifest(),
                vec![Action::AddField(AddField::new(0, added_field("a")))],
            )
            .unwrap(),
            vec![Action::AddDataFile(
                AddDataFile::try_new_unchecked(
                    Ref::Committed(0),
                    crate::format::DataFile {
                        column_indices: Arc::from([0, 1]),
                        ..one_column_file("data/span.lance")
                    },
                    vec![FieldRef::Committed(0), FieldRef::Committed(1)],
                    None,
                    true,
                )
                .unwrap(),
            )],
        )
        .unwrap();
        assert_eq!(with_file.fragments[0].files[0].fields.as_ref(), &[0, 1]);
        let next = apply(
            &with_file,
            vec![
                add(0, vec![FieldRef::Committed(0)], None),
                add(1, vec![FieldRef::Committed(1)], None),
            ],
        )
        .unwrap();
        let split = next.split_for_storage(8).unwrap().unwrap();
        assert_eq!(split.groups.len(), 2);
        assert!(split.groups.iter().all(|group| group.fragments.is_empty()));
        assert_eq!(split.root.column_groups, next.column_groups);
        assert_eq!(split.root.column_manifests.len(), 2);
        assert_eq!(split.root.max_column_group_id, Some(1));
        assert_eq!(split.root.fragments[0].files.len(), 1);
        assert_eq!(split.root.fragments[0].files[0].path, "data/span.lance");
        let full = split.root.reassemble_column_groups(&split.groups).unwrap();
        assert_eq!(full.fragments[0].files.len(), 1);
        assert_eq!(full.column_groups, next.column_groups);
    }

    fn apply_after_reading(
        read: &crate::format::Manifest,
        current: &crate::format::Manifest,
        actions: Vec<Action>,
    ) -> lance_core::Result<crate::format::Manifest> {
        Transaction::new(
            read.version,
            Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                "step", actions,
            )])),
            None,
        )
        .build_manifest_with_read_version(
            Some(current),
            Vec::new(),
            "tx.txn",
            &default_build_config(),
            Some(ReadVersionState {
                manifest: read,
                indices: &[],
            }),
        )
        .map(|(manifest, _)| manifest)
    }
}
