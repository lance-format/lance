// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Drop a column-group definition.

use super::apply::{ApplyError, ApplyResult, WorkingManifest};
use super::{Footprint, Ref};
use crate::format::pb_actions;
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};

/// Drop a column group definition.
///
/// The group must exist, own no index segments in the working index list, and
/// have no remaining data files in the operation's result. Its data files must
/// be removed or moved by data actions earlier in the same operation (the check
/// is conservative until data-migration/removal validation lands in WP4). For a
/// committed group placed on a non-root base, apply cannot verify from the root
/// manifest that its group object holds no data, so that drop is refused
/// conservatively too. Dropping a group never reuses its id and keeps the
/// high-water mark; its member fields become ungrouped.
///
/// The group definitions are PROVISIONAL wire (Action tag 32) pending a
/// maintainer allocation.
///
/// ```
/// use lance_table::transaction::action::{DropColumnGroup, Ref};
/// let drop = DropColumnGroup::new(Ref::Committed(0));
/// assert_eq!(drop.group(), Ref::Committed(0));
/// ```
#[derive(Debug, Clone, PartialEq, DeepSizeOf)]
pub struct DropColumnGroup {
    group: Ref,
}

impl DropColumnGroup {
    /// Drop the group named by `group` (a Committed id or a same-operation
    /// Local token).
    pub fn new(group: Ref) -> Self {
        Self { group }
    }

    /// The group this action drops.
    pub fn group(&self) -> Ref {
        self.group
    }

    pub(super) fn apply(&self, state: &mut WorkingManifest) -> ApplyResult<()> {
        let group_id = state.resolve_group(self.group)?;
        let definition = state.group_by_id(group_id).cloned().ok_or_else(|| {
            ApplyError::Internal(lance_core::Error::internal(format!(
                "resolved column group {group_id} is not in the working definitions"
            )))
        })?;

        if state.group_has_owned_index(group_id) {
            let names: Vec<&str> = state
                .indices_owned_by_group(group_id)
                .map(|index| index.name.as_str())
                .collect();
            return Err(ApplyError::rejected(format!(
                "DropColumnGroup names column group {group_id}, which still owns index metadata \
                 for {:?}; drop or remove its index segments (DropIndex or RemoveIndexSegment) \
                 earlier in the same operation before dropping the group",
                names
            )));
        }

        let data_files = state.group_data_file_paths(&definition.field_ids)?;
        if !data_files.is_empty() {
            let shown = data_files
                .iter()
                .take(3)
                .map(|path| format!("'{path}'"))
                .collect::<Vec<_>>()
                .join(", ");
            let more = data_files.len().saturating_sub(3);
            let more = if more > 0 {
                format!(" and {more} more")
            } else {
                String::new()
            };
            return Err(ApplyError::rejected(format!(
                "DropColumnGroup names column group {group_id}, which still has data files \
                 {shown}{more}; remove or move the group's data with data actions earlier in the \
                 same operation before dropping the group (data migration/removal validation is \
                 conservative until WP4)"
            )));
        }

        // A committed group on a non-root base may have group-object files the
        // root manifest view cannot see when apply is called with a root-only
        // snapshot. A commit entry whose landing manifest is complete marks
        // that in the build config; without that certification the drop stays
        // conservative rather than orphaning data.
        if let Some(base_id) = definition.base_id
            && !state.group_is_new(group_id)
            && !state.group_manifests_loaded()
        {
            return Err(ApplyError::rejected(format!(
                "DropColumnGroup names committed column group {group_id}, whose data base is \
                 base {base_id}; apply cannot verify from the root manifest that the group's \
                 object holds no data files, so dropping it is refused conservatively. Drop it \
                 on a commit whose manifest was loaded with its column-group objects, or remove \
                 the group's data on the root first"
            )));
        }

        state.remove_group(group_id)?;
        Ok(())
    }

    /// Dropping group metadata changes no row a reader sees.
    pub(super) fn is_data_change(&self) -> bool {
        false
    }

    /// Record what dropping a group depends on: the whole group state, the
    /// group's definition and data state for a committed group, and the set of
    /// named keys.
    ///
    /// The footprint cannot read the manifest to learn whether the dropped
    /// group is named, and the key set is one part, so the part is claimed
    /// unconditionally; a drop already claims the whole group state, so this
    /// only spells the dependency out. A group minted earlier in the same
    /// operation has no committed definition or data; its `AddColumnGroup`
    /// claimed those parts.
    pub(super) fn footprint(&self, footprint: &mut Footprint) {
        footprint.touch_column_group_set();
        let mut members = Vec::new();
        if let Some(group_id) = self
            .group
            .committed()
            .and_then(|group_id| u32::try_from(group_id).ok())
        {
            footprint.touch_column_group_definition(group_id);
            footprint.touch_column_group_data(group_id);
            members = footprint.group_members(group_id).to_vec();
        }
        footprint.touch_column_group_name();
        // Dropping the group re-homes every member: a concurrent index write
        // over any of them cannot land.
        footprint.record_column_group_change(members);
    }
}

impl From<&DropColumnGroup> for pb_actions::DropColumnGroup {
    fn from(value: &DropColumnGroup) -> Self {
        Self {
            group: Some(value.group.into()),
        }
    }
}

impl TryFrom<pb_actions::DropColumnGroup> for DropColumnGroup {
    type Error = Error;

    fn try_from(message: pb_actions::DropColumnGroup) -> Result<Self> {
        Ok(Self::new(Ref::try_from(super::proto::required(
            message.group,
            "DropColumnGroup.group",
        )?)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::BasePath;
    use crate::transaction::action::test_support::{
        apply, apply_with_indices, backed_manifest, unbacked_manifest,
    };
    use crate::transaction::action::{
        Action, AddBase, AddColumnGroup, DropIndex, RemoveIndexSegment,
    };
    use crate::transaction::test_support::sample_index_metadata;

    fn add_group(
        local: u32,
        name: &str,
        version: &str,
        fields: Vec<super::super::FieldRef>,
    ) -> Action {
        Action::AddColumnGroup(
            AddColumnGroup::try_new(local, name.into(), version.into(), fields, None).unwrap(),
        )
    }

    fn empty_group_manifest() -> crate::format::Manifest {
        apply(
            &unbacked_manifest(),
            vec![add_group(
                0,
                "price",
                "v1",
                vec![super::super::FieldRef::Committed(0)],
            )],
        )
        .unwrap()
    }

    fn group_owned_index(group_id: u32) -> crate::format::IndexMetadata {
        crate::format::IndexMetadata {
            column_group_id: Some(group_id),
            ..sample_index_metadata("by_a")
        }
    }

    #[test]
    fn test_drop_removes_the_definition_and_keeps_high_water_and_fields() {
        let read = empty_group_manifest();
        let next = apply(
            &read,
            vec![Action::DropColumnGroup(DropColumnGroup::new(
                Ref::Committed(0),
            ))],
        )
        .unwrap();
        assert!(next.column_groups.is_empty());
        assert!(next.column_manifests.is_empty());
        assert_eq!(next.max_column_group_id, Some(0));
        // Member fields become ungrouped but stay in the schema.
        assert_eq!(next.schema.field("id").unwrap().id, 0);
        assert_eq!(
            next.reader_feature_flags & crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT,
            crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT
        );
        // The id is not reused by a later allocation.
        let next = apply(
            &next,
            vec![add_group(
                0,
                "price",
                "v2",
                vec![super::super::FieldRef::Committed(0)],
            )],
        )
        .unwrap();
        assert_eq!(next.column_groups[0].group_id, 1);
        assert_eq!(next.max_column_group_id, Some(1));
    }

    #[test]
    fn test_drop_refuses_a_group_that_still_owns_index_segments() {
        let read = empty_group_manifest();
        let index = group_owned_index(0);
        let error = apply_with_indices(
            &read,
            vec![Action::DropColumnGroup(DropColumnGroup::new(
                Ref::Committed(0),
            ))],
            vec![index.clone()],
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("still owns index metadata"),
            "{error}"
        );
        assert!(error.to_string().contains("by_a"), "{error}");

        // Clearing the segments first (same operation) lets the drop land.
        let (next, indices) = apply_with_indices(
            &read,
            vec![
                Action::RemoveIndexSegment(
                    RemoveIndexSegment::try_new(index.uuid, "by_a").unwrap(),
                ),
                Action::DropColumnGroup(DropColumnGroup::new(Ref::Committed(0))),
            ],
            vec![index],
        )
        .unwrap();
        assert!(indices.is_empty());
        assert!(next.column_groups.is_empty());

        // DropIndex clears the whole logical index just as well.
        let (next, indices) = apply_with_indices(
            &read,
            vec![
                Action::DropIndex(DropIndex::try_new("by_a").unwrap()),
                Action::DropColumnGroup(DropColumnGroup::new(Ref::Committed(0))),
            ],
            vec![group_owned_index(0)],
        )
        .unwrap();
        assert!(indices.is_empty());
        assert!(next.column_groups.is_empty());
    }

    #[test]
    fn test_drop_refuses_a_group_with_remaining_data_files() {
        let read = apply(
            &backed_manifest(),
            vec![add_group(
                0,
                "",
                "",
                vec![super::super::FieldRef::Committed(0)],
            )],
        )
        .unwrap();
        let error = apply(
            &read,
            vec![Action::DropColumnGroup(DropColumnGroup::new(
                Ref::Committed(0),
            ))],
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("still has data files"),
            "{error}"
        );
        assert!(error.to_string().contains("data/0.lance"), "{error}");
        // Dropping the field too (so the data is tombstoned) lets the group go.
        let next = apply(
            &read,
            vec![
                Action::DropField(super::super::DropField::new(
                    super::super::FieldRef::Committed(0),
                )),
                Action::DropColumnGroup(DropColumnGroup::new(Ref::Committed(0))),
            ],
        )
        .unwrap();
        assert!(next.column_groups.is_empty());
        assert!(next.schema.fields.is_empty());
        assert_eq!(next.max_column_group_id, Some(0));
    }

    #[test]
    fn test_drop_refuses_a_committed_group_on_a_false_base_conservatively() {
        let read = apply(
            &unbacked_manifest(),
            vec![
                Action::AddBase(AddBase::new(
                    0,
                    BasePath::new(0, "s3://bucket/g".into(), None, false),
                )),
                Action::AddColumnGroup(
                    AddColumnGroup::try_new(
                        0,
                        String::new(),
                        String::new(),
                        vec![super::super::FieldRef::Committed(0)],
                        Some(Ref::Local(0)),
                    )
                    .unwrap(),
                ),
            ],
        )
        .unwrap();
        let error = apply(
            &read,
            vec![Action::DropColumnGroup(DropColumnGroup::new(
                Ref::Committed(0),
            ))],
        )
        .unwrap_err();
        assert!(error.to_string().contains("data base is base 1"), "{error}");
        assert!(error.to_string().contains("conservatively"), "{error}");
    }

    #[test]
    fn test_drop_of_a_same_operation_false_base_group_is_allowed() {
        let next = apply(
            &unbacked_manifest(),
            vec![
                Action::AddBase(AddBase::new(
                    0,
                    BasePath::new(0, "s3://bucket/g".into(), None, false),
                )),
                Action::AddColumnGroup(
                    AddColumnGroup::try_new(
                        0,
                        String::new(),
                        String::new(),
                        vec![super::super::FieldRef::Committed(0)],
                        Some(Ref::Local(0)),
                    )
                    .unwrap(),
                ),
                Action::DropColumnGroup(DropColumnGroup::new(Ref::Local(0))),
            ],
        )
        .unwrap();
        assert!(next.column_groups.is_empty());
        assert!(next.column_manifests.is_empty());
        assert_eq!(next.max_column_group_id, Some(0));
        assert!(next.base_paths.contains_key(&1));
    }

    #[test]
    fn test_drop_rejects_unknown_or_already_dropped_groups() {
        // No group has ever been allocated: any committed id is above the read
        // mark, including zero.
        let error = apply(
            &unbacked_manifest(),
            vec![Action::DropColumnGroup(DropColumnGroup::new(
                Ref::Committed(0),
            ))],
        )
        .unwrap_err();
        assert!(error.to_string().contains("high-water mark"), "{error}");

        // A local token whose group was already dropped cannot be reused.
        let error = apply(
            &empty_group_manifest(),
            vec![
                Action::DropColumnGroup(DropColumnGroup::new(Ref::Committed(0))),
                Action::DropColumnGroup(DropColumnGroup::new(Ref::Committed(0))),
            ],
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("names no column group"),
            "{error}"
        );
    }
}
