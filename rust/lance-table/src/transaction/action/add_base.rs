// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Mint a new base path.

use super::Footprint;
use super::apply::{ApplyError, ApplyResult, WorkingManifest};
use super::proto::required;
use crate::format::{BasePath, pb, pb_actions};
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};

/// Mint a new base path.
#[derive(Debug, Clone, PartialEq, DeepSizeOf)]
pub struct AddBase {
    local: u32,
    base: BasePath,
}

impl AddBase {
    /// Mint `base` under the token `local`, which stands in for the base id
    /// until it is allocated at apply. The base's `id` is ignored and stamped
    /// in at apply.
    pub fn new(local: u32, base: BasePath) -> Self {
        Self { local, base }
    }

    /// The token later actions name the base by.
    pub fn local(&self) -> u32 {
        self.local
    }

    /// The base path, with its `id` not yet stamped.
    pub fn base(&self) -> &BasePath {
        &self.base
    }

    pub(super) fn apply(&self, state: &mut WorkingManifest) -> ApplyResult<()> {
        let id = state.mint_base(self.local)?;

        // Two separate uniqueness rules, reported separately: a caller that
        // trips one needs to know which, and the two are fixed differently.
        if let Some(name) = &self.base.name {
            // Only a name that is actually set: the name is an optional alias,
            // and the format puts no uniqueness rule on its absence.
            if let Some(conflicting) = state.bases().find(|base| base.name.as_ref() == Some(name)) {
                return Err(ApplyError::rejected(format!(
                    "a base path named {:?} already exists (id {}, at '{}'); base names are \
                     unique within a dataset",
                    name, conflicting.id, conflicting.path
                )));
            }
        }
        if let Some(conflicting) = state.bases().find(|base| base.path == self.base.path) {
            return Err(ApplyError::rejected(format!(
                "a base path at '{}' already exists (id {}, named {:?}); base locations \
                 are unique within a dataset",
                self.base.path, conflicting.id, conflicting.name
            )));
        }

        let mut base = self.base.clone();
        base.id = id;
        state.push_base(base);
        Ok(())
    }

    /// A base path is a location, not data.
    pub(super) fn is_data_change(&self) -> bool {
        false
    }

    /// The base id is minted, but the name and location are not.
    pub(super) fn footprint(&self, footprint: &mut Footprint) {
        footprint.add_base(&self.base);
    }
}

impl From<&AddBase> for pb_actions::AddBase {
    fn from(value: &AddBase) -> Self {
        Self {
            local: value.local,
            base: Some(pb::BasePath::from(value.base.clone())),
        }
    }
}

impl TryFrom<pb_actions::AddBase> for AddBase {
    type Error = Error;

    fn try_from(message: pb_actions::AddBase) -> Result<Self> {
        Ok(Self::new(
            message.local,
            BasePath::from(required(message.base, "AddBase.base")?),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transaction::action::Action;
    use crate::transaction::action::test_support::{apply, unbacked_manifest};

    #[test]
    fn test_add_base_mints_an_id_and_rejects_duplicates() {
        let manifest = unbacked_manifest();
        let next = apply(
            &manifest,
            vec![Action::AddBase(AddBase::new(
                0,
                BasePath::new(0, "s3://bucket/a".into(), Some("a".into()), false),
            ))],
        )
        .unwrap();
        assert_eq!(next.base_paths.len(), 1);
        assert_eq!(next.base_paths[&1].path, "s3://bucket/a");

        // A fresh name, but the location is taken.
        let error = apply(
            &next,
            vec![Action::AddBase(AddBase::new(
                0,
                BasePath::new(0, "s3://bucket/a".into(), Some("other".into()), false),
            ))],
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("base path at 's3://bucket/a' already exists"),
            "unexpected error: {error}"
        );
    }

    /// A base removed after its last reference went keeps its id reserved:
    /// minting continues above `max_allocated_base_id`, not above the
    /// highest id still bound.
    #[test]
    fn test_add_base_mints_above_a_removed_base_id() {
        let mut manifest = unbacked_manifest();
        manifest
            .base_paths
            .insert(1, BasePath::new(1, "s3://bucket/kept".into(), None, false));
        manifest.max_allocated_base_id = Some(4);
        manifest.writer_feature_flags |= crate::feature_flags::FLAG_NON_REUSABLE_BASE_IDS;
        let next = apply(
            &manifest,
            vec![Action::AddBase(AddBase::new(
                0,
                BasePath::new(0, "s3://bucket/a".into(), None, false),
            ))],
        )
        .unwrap();
        assert_eq!(next.base_paths[&5].path, "s3://bucket/a");
        assert_eq!(next.max_allocated_base_id, Some(5));
    }

    /// The name is an optional alias, so leaving it unset is not a name two
    /// bases can share. `Operation::UpdateBases` guards its name comparison
    /// with `is_some()` for the same reason.
    #[test]
    fn test_unnamed_bases_do_not_collide_with_each_other() {
        let manifest = unbacked_manifest();
        let next = apply(
            &manifest,
            vec![
                Action::AddBase(AddBase::new(
                    0,
                    BasePath::new(0, "s3://bucket/a".into(), None, false),
                )),
                Action::AddBase(AddBase::new(
                    1,
                    BasePath::new(0, "s3://bucket/b".into(), None, false),
                )),
            ],
        )
        .unwrap();
        assert_eq!(next.base_paths.len(), 2);
    }

    /// The second base takes a different id and a different location, but the
    /// same name, and the first is only visible to it because both land in one
    /// operation.
    #[test]
    fn test_two_add_bases_in_one_operation_see_each_other() {
        let manifest = unbacked_manifest();
        let error = apply(
            &manifest,
            vec![
                Action::AddBase(AddBase::new(
                    0,
                    BasePath::new(0, "s3://bucket/a".into(), Some("a".into()), false),
                )),
                Action::AddBase(AddBase::new(
                    1,
                    BasePath::new(0, "s3://bucket/b".into(), Some("a".into()), false),
                )),
            ],
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("base path named \"a\" already exists"),
            "unexpected error: {error}"
        );
    }
}
