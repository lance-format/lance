// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Update an existing column group's name/version, members, or data base.

use std::collections::HashSet;

use super::apply::column_group::validate_group_name_version;
use super::apply::{ApplyError, ApplyResult, WorkingManifest};
use super::{FieldRef, Footprint, Ref};
use crate::format::{ColumnGroupDefinition, pb_actions};
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};

/// Update a column group without changing its id.
///
/// Omitted optional facets stay as they are. `name`/`version` set to `""` clear
/// the key to anonymous (both must end up empty or both non-empty). Members can
/// be added or removed in one action, but never the same field in both, and the
/// resulting member list must stay non-empty (drop the group to delete it).
/// `base` and `clear_base` are mutually exclusive.
///
/// The group definitions are PROVISIONAL wire (Action tag 31) pending a
/// maintainer allocation; group objects are written at publish, not by apply.
///
/// ```
/// use lance_table::transaction::action::{FieldRef, Ref, UpdateColumnGroup};
/// // Rename group 0 to a named key.
/// let update = UpdateColumnGroup::try_new(
///     Ref::Committed(0),
///     Some("price".into()),
///     Some("v1".into()),
///     Vec::new(),
///     Vec::new(),
///     None,
///     false,
/// )?;
/// assert!(update.name().is_some());
/// # Ok::<(), lance_core::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, DeepSizeOf)]
pub struct UpdateColumnGroup {
    group: Ref,
    name: Option<String>,
    version: Option<String>,
    add_field_ids: Vec<FieldRef>,
    remove_field_ids: Vec<FieldRef>,
    base: Option<Ref>,
    clear_base: bool,
}

impl UpdateColumnGroup {
    /// Create an update action.
    ///
    /// Structural rules (mutually exclusive `base`/`clear_base`, no reserved or
    /// duplicated field references, no field added and removed at once) are
    /// checked here. Manifest-dependent rules -- group existence, final
    /// name/version pairing and key uniqueness, member membership/existence, and
    /// base/placement constraints -- are enforced when apply runs.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        group: Ref,
        name: Option<String>,
        version: Option<String>,
        add_field_ids: Vec<FieldRef>,
        remove_field_ids: Vec<FieldRef>,
        base: Option<Ref>,
        clear_base: bool,
    ) -> Result<Self> {
        if base.is_some() && clear_base {
            return Err(Error::invalid_input(
                "UpdateColumnGroup sets both base and clear_base; set a base or clear it, not \
                 both",
            ));
        }
        // An update with nothing to change would commit an empty version and
        // claim the whole column-group state for nothing. Callers skip such an
        // action instead (rename retries, Q4 re-entry, 3A identity plans).
        if name.is_none()
            && version.is_none()
            && add_field_ids.is_empty()
            && remove_field_ids.is_empty()
            && base.is_none()
            && !clear_base
        {
            return Err(Error::invalid_input(
                "UpdateColumnGroup has no change: set a name, version, member change, or base \
                 change, or skip the action",
            ));
        }
        check_field_list(&add_field_ids, "UpdateColumnGroup.add_field_ids")?;
        check_field_list(&remove_field_ids, "UpdateColumnGroup.remove_field_ids")?;
        for field in &add_field_ids {
            if remove_field_ids.contains(field) {
                return Err(Error::invalid_input(format!(
                    "UpdateColumnGroup both adds and removes {field}; one action may do either, \
                     not both"
                )));
            }
        }
        Ok(Self {
            group,
            name,
            version,
            add_field_ids,
            remove_field_ids,
            base,
            clear_base,
        })
    }

    /// The group this update targets.
    pub fn group(&self) -> Ref {
        self.group
    }

    /// Replacement name, or `None` to leave it unchanged.
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Replacement version, or `None` to leave it unchanged.
    pub fn version(&self) -> Option<&str> {
        self.version.as_deref()
    }

    /// Members to add.
    pub fn add_field_ids(&self) -> &[FieldRef] {
        &self.add_field_ids
    }

    /// Members to remove.
    pub fn remove_field_ids(&self) -> &[FieldRef] {
        &self.remove_field_ids
    }

    /// New data base, or `None` when absent.
    pub fn base(&self) -> Option<Ref> {
        self.base
    }

    /// Whether the data base is set back to the dataset root.
    pub fn clear_base(&self) -> bool {
        self.clear_base
    }

    pub(super) fn apply(&self, state: &mut WorkingManifest) -> ApplyResult<()> {
        if self.base.is_some() && self.clear_base {
            return Err(ApplyError::rejected(
                "UpdateColumnGroup sets both base and clear_base; set a base or clear it, not \
                 both",
            ));
        }
        let group_id = state.resolve_group(self.group)?;
        let current = state.group_by_id(group_id).cloned().ok_or_else(|| {
            ApplyError::Internal(lance_core::Error::internal(format!(
                "resolved column group {group_id} is not in the working definitions"
            )))
        })?;

        let name = self.name.clone().unwrap_or_else(|| current.name.clone());
        let version = self
            .version
            .clone()
            .unwrap_or_else(|| current.version.clone());
        validate_group_name_version(&name, &version, "UpdateColumnGroup")?;
        state.check_group_key_free(&name, &version, Some(group_id))?;

        let added = state.resolve_group_fields(&self.add_field_ids, "UpdateColumnGroup")?;
        let removed = state.resolve_group_fields(&self.remove_field_ids, "UpdateColumnGroup")?;
        if let Some(field_id) = added.iter().find(|field_id| removed.contains(field_id)) {
            return Err(ApplyError::rejected(format!(
                "UpdateColumnGroup both adds and removes field {field_id}; one action may do \
                 either, not both"
            )));
        }
        state.check_group_members_exist(&added, "UpdateColumnGroup")?;
        state.check_members_ungrouped(&added, "UpdateColumnGroup")?;
        for field_id in &removed {
            if !current.field_ids.contains(field_id) {
                return Err(ApplyError::rejected(format!(
                    "UpdateColumnGroup removes field {field_id}, which does not belong to column \
                     group {group_id}"
                )));
            }
        }
        let mut field_ids: Vec<i32> = current
            .field_ids
            .iter()
            .copied()
            .filter(|field_id| !removed.contains(field_id))
            .collect();
        field_ids.extend(added);
        if field_ids.is_empty() {
            return Err(ApplyError::rejected(format!(
                "UpdateColumnGroup leaves column group {group_id} with no member fields; a group \
                 must keep at least one member, so drop it with DropColumnGroup instead"
            )));
        }

        let base_id = match (&self.base, self.clear_base) {
            (Some(reference), false) => {
                Some(state.resolve_group_base(*reference, "UpdateColumnGroup")?)
            }
            (None, true) => None,
            (None, false) => current.base_id,
            (Some(_), true) => unreachable!("rejected above"),
        };

        let definition = ColumnGroupDefinition {
            group_id,
            name,
            version,
            field_ids,
            base_id,
        };
        definition.validate().map_err(ApplyError::rejection)?;
        // The action's fields resolve to the definition the group already has
        // (for example a base set to its current base or a rename to the same
        // key): refuse it instead of publishing an unchanged definition.
        if definition == current {
            return Err(ApplyError::rejected(format!(
                "UpdateColumnGroup leaves column group {group_id} unchanged: the resulting \
                 definition has the same name, version, members and data base as the current \
                 one. Skip the action instead of committing an empty update"
            )));
        }
        state.check_group_placement(
            &definition.field_ids,
            definition.base_id,
            "UpdateColumnGroup",
        )?;
        state.replace_group(definition)?;
        Ok(())
    }

    /// Group metadata and placement are not row data: a reader sees the same
    /// rows before and after a group definition is updated.
    pub(super) fn is_data_change(&self) -> bool {
        false
    }

    /// Record what updating a group depends on.
    ///
    /// Always the whole group state and, for a committed group, its definition:
    /// a concurrent group-state or same-group change conflicts. A rename also
    /// claims the named-key set (it installs or clears a key). A membership or
    /// base change claims the group's data state (definition, object pointer
    /// and root member files) and the root data and existence of every
    /// committed field added or removed; a same-operation `AddBase` covers a
    /// local base, and committed bases are immutable.
    ///
    /// A group minted earlier in the same operation has no committed definition
    /// or data; the `AddColumnGroup` already claimed the group state, key and
    /// member parts.
    pub(super) fn footprint(&self, footprint: &mut Footprint) {
        footprint.touch_column_group_set();
        let committed_group = self
            .group
            .committed()
            .and_then(|group_id| u32::try_from(group_id).ok());
        if let Some(group_id) = committed_group {
            footprint.touch_column_group_definition(group_id);
        }
        if self.name.is_some() || self.version.is_some() {
            footprint.touch_column_group_name();
        }
        let changes_members_or_base = !self.add_field_ids.is_empty()
            || !self.remove_field_ids.is_empty()
            || self.base.is_some()
            || self.clear_base;
        if changes_members_or_base && let Some(group_id) = committed_group {
            footprint.touch_column_group_data(group_id);
        }
        for field in self.add_field_ids.iter().chain(&self.remove_field_ids) {
            if let FieldRef::Committed(id) = field {
                footprint.require_field(*field);
                footprint.touch_column_group_field_data(*id);
            }
        }
        // A membership or base change re-homes every member: the fields the
        // group had at the read version plus the ones added or removed. A
        // concurrent index write over any of them cannot land.
        if changes_members_or_base {
            let mut affected: Vec<i32> = committed_group
                .map(|group_id| footprint.group_members(group_id).to_vec())
                .unwrap_or_default();
            affected.extend(
                self.add_field_ids
                    .iter()
                    .chain(&self.remove_field_ids)
                    .filter_map(|field| field.committed()),
            );
            footprint.record_column_group_change(affected);
        }
    }
}

fn check_field_list(fields: &[FieldRef], what: &str) -> Result<()> {
    let mut seen = HashSet::with_capacity(fields.len());
    for field in fields {
        if matches!(field, FieldRef::Committed(id) if *id < 0) {
            return Err(Error::invalid_input(format!(
                "{what} contains reserved {field}; a column group owns schema fields only"
            )));
        }
        if !seen.insert(*field) {
            return Err(Error::invalid_input(format!("{what} repeats {field}")));
        }
    }
    Ok(())
}

impl From<&UpdateColumnGroup> for pb_actions::UpdateColumnGroup {
    fn from(value: &UpdateColumnGroup) -> Self {
        Self {
            group: Some(value.group.into()),
            name: value.name.clone(),
            version: value.version.clone(),
            add_field_ids: value
                .add_field_ids
                .iter()
                .copied()
                .map(Into::into)
                .collect(),
            remove_field_ids: value
                .remove_field_ids
                .iter()
                .copied()
                .map(Into::into)
                .collect(),
            base: value.base.map(Into::into),
            clear_base: value.clear_base,
        }
    }
}

impl TryFrom<pb_actions::UpdateColumnGroup> for UpdateColumnGroup {
    type Error = Error;

    fn try_from(message: pb_actions::UpdateColumnGroup) -> Result<Self> {
        Self::try_new(
            Ref::try_from(super::proto::required(
                message.group,
                "UpdateColumnGroup.group",
            )?)?,
            message.name,
            message.version,
            message
                .add_field_ids
                .into_iter()
                .map(FieldRef::try_from)
                .collect::<Result<Vec<_>>>()?,
            message
                .remove_field_ids
                .into_iter()
                .map(FieldRef::try_from)
                .collect::<Result<Vec<_>>>()?,
            message.base.map(Ref::try_from).transpose()?,
            message.clear_base,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::BasePath;
    use crate::transaction::action::test_support::{
        added_field, apply, one_column_file, unbacked_manifest,
    };
    use crate::transaction::action::{
        Action, AddBase, AddColumnGroup, AddDataFile, AddField, DropColumnGroup, DropField,
        TombstoneFieldData, UserStep,
    };
    use crate::transaction::test_support::default_build_config;
    use rstest::rstest;

    fn add_group(local: u32, name: &str, version: &str, fields: Vec<FieldRef>) -> Action {
        Action::AddColumnGroup(
            AddColumnGroup::try_new(local, name.into(), version.into(), fields, None).unwrap(),
        )
    }

    fn update(
        group: Ref,
        name: Option<&str>,
        version: Option<&str>,
        add: Vec<FieldRef>,
        remove: Vec<FieldRef>,
        base: Option<Ref>,
        clear_base: bool,
    ) -> Action {
        Action::UpdateColumnGroup(
            UpdateColumnGroup::try_new(
                group,
                name.map(str::to_owned),
                version.map(str::to_owned),
                add,
                remove,
                base,
                clear_base,
            )
            .unwrap(),
        )
    }

    fn false_base(local: u32, path: &str) -> Action {
        Action::AddBase(AddBase::new(
            local,
            BasePath::new(0, path.into(), None, false),
        ))
    }

    /// A backed root table with fields 0 ("id"), 1 ("a"), 2 ("b") each in their
    /// own root data file, grouped as: group 0 = [0, 1] named "price/v1",
    /// group 1 = [2] anonymous.
    fn grouped_read() -> crate::format::Manifest {
        apply(
            &crate::transaction::action::test_support::backed_manifest(),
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
                Action::AddDataFile(
                    AddDataFile::try_new_unchecked(
                        Ref::Committed(0),
                        one_column_file("data/b.lance"),
                        vec![FieldRef::Local(1)],
                        None,
                        true,
                    )
                    .unwrap(),
                ),
                add_group(
                    0,
                    "price",
                    "v1",
                    vec![FieldRef::Committed(0), FieldRef::Local(0)],
                ),
                add_group(1, "", "", vec![FieldRef::Local(1)]),
            ],
        )
        .unwrap()
    }

    #[test]
    fn test_rename_changes_the_key_but_not_the_id_or_members() {
        let read = grouped_read();
        let next = apply(
            &read,
            vec![update(
                Ref::Committed(0),
                Some("cost"),
                Some("v2"),
                vec![],
                vec![],
                None,
                false,
            )],
        )
        .unwrap();
        assert_eq!(next.column_groups[0].group_id, 0);
        assert_eq!(
            (
                next.column_groups[0].name.as_str(),
                next.column_groups[0].version.as_str()
            ),
            ("cost", "v2")
        );
        assert_eq!(next.column_groups[0].field_ids, vec![0, 1]);
        assert_eq!(next.max_column_group_id, Some(1));
        // Clearing the key makes the group anonymous.
        let cleared = apply(
            &next,
            vec![update(
                Ref::Committed(0),
                Some(""),
                Some(""),
                vec![],
                vec![],
                None,
                false,
            )],
        )
        .unwrap();
        assert!(cleared.column_groups[0].is_anonymous());
        // A single empty component is rejected; both must be empty or both set.
        let error = apply(
            &read,
            vec![update(
                Ref::Committed(0),
                Some(""),
                None,
                vec![],
                vec![],
                None,
                false,
            )],
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("sets column-group name"),
            "{error}"
        );
    }

    #[test]
    fn test_rename_rejects_another_groups_key() {
        let read = apply(
            &grouped_read(),
            vec![update(
                Ref::Committed(1),
                Some("cost"),
                Some("v2"),
                vec![],
                vec![],
                None,
                false,
            )],
        )
        .unwrap();
        let error = apply(
            &read,
            vec![update(
                Ref::Committed(0),
                Some("cost"),
                Some("v2"),
                vec![],
                vec![],
                None,
                false,
            )],
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("already used by column group 1"),
            "{error}"
        );
        // Keeping its own key while changing another facet (here adding a
        // member) is not a collision with itself.
        apply(
            &read,
            vec![
                Action::AddField(AddField::new(0, added_field("c"))),
                update(
                    Ref::Committed(1),
                    Some("cost"),
                    Some("v2"),
                    vec![FieldRef::Local(0)],
                    vec![],
                    None,
                    false,
                ),
            ],
        )
        .unwrap();
    }

    #[test]
    fn test_members_can_be_added_and_removed_but_never_emptied() {
        let read = grouped_read();
        // Add a new field (minted in the same operation).
        let next = apply(
            &read,
            vec![
                Action::AddField(AddField::new(0, added_field("c"))),
                update(
                    Ref::Committed(0),
                    None,
                    None,
                    vec![FieldRef::Local(0)],
                    vec![],
                    None,
                    false,
                ),
            ],
        )
        .unwrap();
        assert_eq!(next.column_groups[0].field_ids, vec![0, 1, 3]);
        assert_eq!(next.column_groups[0].group_id, 0);

        // Remove member 0, leaving group 0 with fields 1 and 3.
        let next = apply(
            &next,
            vec![update(
                Ref::Committed(0),
                None,
                None,
                vec![],
                vec![FieldRef::Committed(0)],
                None,
                false,
            )],
        )
        .unwrap();
        assert_eq!(next.column_groups[0].field_ids, vec![1, 3]);

        // Removing the last member is refused; DropColumnGroup is the way.
        let mut single = apply(
            &read,
            vec![
                Action::DropField(DropField::new(FieldRef::Committed(0))),
                update(
                    Ref::Committed(0),
                    None,
                    None,
                    vec![],
                    vec![FieldRef::Committed(0)],
                    None,
                    false,
                ),
            ],
        )
        .unwrap();
        assert_eq!(single.column_groups[0].field_ids, vec![1]);
        let error = apply(
            &single,
            vec![update(
                Ref::Committed(0),
                None,
                None,
                vec![],
                vec![FieldRef::Committed(1)],
                None,
                false,
            )],
        )
        .unwrap_err();
        assert!(error.to_string().contains("no member fields"), "{error}");
        assert!(error.to_string().contains("DropColumnGroup"), "{error}");
        // (Keep clippy quiet about the unused mut in some cfg combinations.)
        let _ = &mut single;

        // Adding a field that already belongs to another group is refused.
        let error = apply(
            &read,
            vec![update(
                Ref::Committed(0),
                None,
                None,
                vec![FieldRef::Committed(2)],
                vec![],
                None,
                false,
            )],
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("already belongs to column group 1"),
            "{error}"
        );

        // Removing a field not in this group is refused.
        let error = apply(
            &read,
            vec![update(
                Ref::Committed(0),
                None,
                None,
                vec![],
                vec![FieldRef::Committed(2)],
                None,
                false,
            )],
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("does not belong to column group 0"),
            "{error}"
        );
    }

    #[test]
    fn test_same_field_cannot_be_added_and_removed_at_once() {
        let error = UpdateColumnGroup::try_new(
            Ref::Committed(0),
            None,
            None,
            vec![FieldRef::Committed(0)],
            vec![FieldRef::Committed(0)],
            None,
            false,
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("both adds and removes"),
            "{error}"
        );
    }

    #[test]
    fn test_remove_accepts_a_field_dropped_earlier_in_the_same_operation() {
        let read = grouped_read();
        let next = apply(
            &read,
            vec![
                Action::DropField(DropField::new(FieldRef::Committed(0))),
                update(
                    Ref::Committed(0),
                    None,
                    None,
                    vec![],
                    vec![FieldRef::Committed(0)],
                    None,
                    false,
                ),
            ],
        )
        .unwrap();
        assert_eq!(next.column_groups[0].field_ids, vec![1]);
        // Without the member update, finish refuses the dangling member.
        let error = apply(
            &read,
            vec![Action::DropField(DropField::new(FieldRef::Committed(0)))],
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("not a top-level schema field"),
            "{error}"
        );
    }

    #[test]
    fn test_update_sets_and_clears_the_data_base_with_its_data() {
        // Existing empty group on a false base: Q4 can move its base without
        // any data actions.
        let read = apply(
            &unbacked_manifest(),
            vec![
                Action::AddField(AddField::new(0, added_field("a"))),
                Action::AddBase(AddBase::new(
                    0,
                    BasePath::new(0, "s3://bucket/g".into(), None, false),
                )),
                Action::AddColumnGroup(
                    AddColumnGroup::try_new(
                        0,
                        String::new(),
                        String::new(),
                        vec![FieldRef::Local(0)],
                        Some(Ref::Local(0)),
                    )
                    .unwrap(),
                ),
            ],
        )
        .unwrap();
        assert_eq!(read.column_groups[0].base_id, Some(1));
        let moved = apply(
            &read,
            vec![
                Action::AddBase(AddBase::new(
                    0,
                    BasePath::new(0, "s3://bucket/h".into(), None, false),
                )),
                update(
                    Ref::Committed(0),
                    None,
                    None,
                    vec![],
                    vec![],
                    Some(Ref::Local(0)),
                    false,
                ),
            ],
        )
        .unwrap();
        assert_eq!(moved.column_groups[0].base_id, Some(2));
        // Clearing the base back to root is allowed for an empty group.
        let cleared = apply(
            &moved,
            vec![update(
                Ref::Committed(0),
                None,
                None,
                vec![],
                vec![],
                None,
                true,
            )],
        )
        .unwrap();
        assert_eq!(cleared.column_groups[0].base_id, None);
        // Setting a dataset-root-layout (true) base is refused.
        let mut read = read;
        read.base_paths.insert(
            3,
            BasePath::new(3, "s3://bucket/root-layout".into(), None, true),
        );
        let error = apply(
            &read,
            vec![update(
                Ref::Committed(0),
                None,
                None,
                vec![],
                vec![],
                Some(Ref::Committed(3)),
                false,
            )],
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("is_dataset_root=true"),
            "{error}"
        );
    }

    #[test]
    fn test_base_change_requires_the_data_to_be_moved_in_the_same_operation() {
        let read = grouped_read();
        // Group 1 holds field 2, backed by a root data file.
        let error = apply(
            &read,
            vec![
                false_base(0, "s3://bucket/g"),
                update(
                    Ref::Committed(1),
                    None,
                    None,
                    vec![],
                    vec![],
                    Some(Ref::Local(0)),
                    false,
                ),
            ],
        )
        .unwrap_err();
        assert!(error.to_string().contains("data file"), "{error}");
        assert!(
            error.to_string().contains("is on the dataset root"),
            "{error}"
        );

        // Moving the data to the target base first makes the update valid.
        let moved = apply(
            &read,
            vec![
                false_base(0, "s3://bucket/g"),
                Action::TombstoneFieldData(TombstoneFieldData::new_unchecked(
                    Ref::Committed(0),
                    vec![FieldRef::Committed(2)],
                    false,
                )),
                Action::AddDataFile(
                    AddDataFile::try_new_unchecked(
                        Ref::Committed(0),
                        one_column_file("g/2.lance"),
                        vec![FieldRef::Committed(2)],
                        Some(Ref::Local(0)),
                        false,
                    )
                    .unwrap(),
                ),
                update(
                    Ref::Committed(1),
                    None,
                    None,
                    vec![],
                    vec![],
                    Some(Ref::Local(0)),
                    false,
                ),
            ],
        )
        .unwrap();
        assert_eq!(moved.column_groups[1].base_id, Some(1));
    }

    #[test]
    fn test_update_reports_unknown_and_dropped_groups() {
        let error = apply(
            &grouped_read(),
            vec![update(
                Ref::Committed(7),
                Some("renamed"),
                Some("v2"),
                vec![],
                vec![],
                None,
                false,
            )],
        )
        .unwrap_err();
        assert!(error.to_string().contains("high-water mark"), "{error}");

        let empty = apply(
            &unbacked_manifest(),
            vec![add_group(0, "", "", vec![FieldRef::Committed(0)])],
        )
        .unwrap();
        let error = apply(
            &empty,
            vec![
                Action::DropColumnGroup(DropColumnGroup::new(Ref::Committed(0))),
                update(
                    Ref::Committed(0),
                    Some("x"),
                    Some("y"),
                    vec![],
                    vec![],
                    None,
                    false,
                ),
            ],
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("names no column group"),
            "{error}"
        );
    }

    #[test]
    fn test_update_with_both_base_and_clear_base_is_rejected() {
        let error = UpdateColumnGroup::try_new(
            Ref::Committed(0),
            None,
            None,
            vec![],
            vec![],
            Some(Ref::Committed(1)),
            true,
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("both base and clear_base"),
            "{error}"
        );
    }

    #[rstest]
    #[case::reserved_add(vec![FieldRef::Committed(-3)], vec![])]
    #[case::reserved_remove(vec![], vec![FieldRef::Committed(-3)])]
    fn test_reserved_field_refs_are_rejected_by_the_constructor(
        #[case] add: Vec<FieldRef>,
        #[case] remove: Vec<FieldRef>,
    ) {
        let error =
            UpdateColumnGroup::try_new(Ref::Committed(0), None, None, add, remove, None, false)
                .unwrap_err();
        assert!(error.to_string().contains("reserved field -3"), "{error}");
    }

    #[test]
    fn test_local_group_reference_resolves_to_the_minted_group() {
        let next = apply(
            &unbacked_manifest(),
            vec![
                add_group(0, "price", "v1", vec![FieldRef::Committed(0)]),
                update(
                    Ref::Local(0),
                    Some("price"),
                    Some("v2"),
                    vec![],
                    vec![],
                    None,
                    false,
                ),
            ],
        )
        .unwrap();
        assert_eq!(next.column_groups.len(), 1);
        assert_eq!(next.column_groups[0].version, "v2");
        assert_eq!(next.column_groups[0].group_id, 0);
    }

    #[test]
    fn test_checked_steps_validate_group_state() {
        let state = crate::transaction::action::WorkingManifest::at_read_version(
            std::sync::Arc::new(grouped_read()),
            vec![],
            &default_build_config(),
        )
        .unwrap();
        let state = state
            .apply_step_checked(&UserStep::new(
                "rename",
                vec![update(
                    Ref::Committed(0),
                    Some("cost"),
                    Some("v2"),
                    vec![],
                    vec![],
                    None,
                    false,
                )],
            ))
            .unwrap();
        let (manifest, _) = state.build_manifest().unwrap();
        assert_eq!(manifest.column_groups[0].name, "cost");
        // A step dropping a grouped field without updating the group leaves an
        // invalid intermediate state.
        let error = state
            .apply_step_checked(&UserStep::new(
                "drop grouped field",
                vec![Action::DropField(DropField::new(FieldRef::Committed(0)))],
            ))
            .err()
            .unwrap();
        assert!(
            error.to_string().contains("not a top-level schema field"),
            "{error}"
        );
    }

    #[test]
    fn test_update_constructor_requires_a_change() {
        let error =
            UpdateColumnGroup::try_new(Ref::Committed(0), None, None, vec![], vec![], None, false)
                .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("UpdateColumnGroup has no change"),
            "{error}"
        );
    }

    #[test]
    fn test_update_resolving_to_the_current_definition_is_rejected() {
        let read = grouped_read();
        // Group 0 is already named `price`/`v1` at the root.
        let error = apply(
            &read,
            vec![update(
                Ref::Committed(0),
                Some("price"),
                Some("v1"),
                vec![],
                vec![],
                None,
                false,
            )],
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("leaves column group 0 unchanged"),
            "{error}"
        );
        // Clearing the base of a group already at the root resolves to the same
        // definition and is rejected as well.
        let error = apply(
            &read,
            vec![update(
                Ref::Committed(0),
                None,
                None,
                vec![],
                vec![],
                None,
                true,
            )],
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("leaves column group 0 unchanged"),
            "{error}"
        );
    }

    #[test]
    fn test_group_actions_refuse_the_12148_placement_policy() {
        use crate::format::column_manifest::COLUMN_GROUP_PLACEMENT_POLICY_KEY;

        // The first group action on an L0 manifest (the create/first-group
        // case) is refused while the policy is present.
        let mut read = unbacked_manifest();
        read.table_metadata
            .insert(COLUMN_GROUP_PLACEMENT_POLICY_KEY.into(), "{}".into());
        let error = apply(
            &read,
            vec![
                Action::AddField(AddField::new(0, added_field("a"))),
                add_group(0, "price", "v1", vec![FieldRef::Local(0)]),
            ],
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains(COLUMN_GROUP_PLACEMENT_POLICY_KEY),
            "{error}"
        );
        assert!(
            error.to_string().contains("only placement authority"),
            "{error}"
        );

        // A group update on a B manifest that carries the policy is refused too.
        let mut read = grouped_read();
        read.table_metadata
            .insert(COLUMN_GROUP_PLACEMENT_POLICY_KEY.into(), "{}".into());
        let error = apply(
            &read,
            vec![update(
                Ref::Committed(0),
                Some("new"),
                Some("v9"),
                vec![],
                vec![],
                None,
                false,
            )],
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains(COLUMN_GROUP_PLACEMENT_POLICY_KEY),
            "{error}"
        );

        // Without the policy the same first group action activates the B layout.
        let next = apply(
            &unbacked_manifest(),
            vec![
                Action::AddField(AddField::new(0, added_field("a"))),
                add_group(0, "price", "v1", vec![FieldRef::Local(0)]),
            ],
        )
        .unwrap();
        assert!(next.has_column_groups());
    }
}
