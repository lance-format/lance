// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The write gate of a table carrying column-group state (B layout).
//!
//! A B-layout table has one authority for its group definitions, members and
//! data bases, and only the V2 column-group actions may change them. The
//! legacy named operations that would install a schema or a whole table
//! post-image (`Merge`, `MergeDelta`, `Project`, `Overwrite`, `Clone`) cannot
//! express group state, so they are refused; `Restore` is the one B-aware
//! exception and legacy data and index operations keep working as long as
//! they do not change the schema or group state (apply, seal and the storage
//! split enforce the rest).
//!
//! `classify` is a pure function of the operation and the manifest it builds
//! on, so it can be unit-tested without a dataset. It runs at both commit
//! entrances (`Transaction::prepare_indices` and the
//! `build_manifest_prepared_or_apply_error` chokepoint) after the tagged-table
//! write gate; the public write entries that carry group state use the V2
//! actions, so the legacy operations the gate refuses have no B-layout caller
//! left.
//!
//! A table without column-group state (L0) is admitted unchanged: the gate is
//! only about B-layout tables, and `None` (creating a table) is never gated
//! here.

use crate::format::Manifest;
use crate::transaction::Operation;
use lance_core::{Error, Result};

/// Why the gate admits an operation on a B-layout table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admission {
    /// The table is not in the B layout (or does not exist yet): upstream
    /// behavior applies.
    NotGrouped,
    /// An action-based transaction. Group definitions, ids, high-water mark
    /// and placement are enforced by action apply and seal, not by a legacy
    /// operation shape.
    AppliesActions,
    /// `Restore` copies an older manifest whole. It is B-aware: the sticky
    /// layout flag and high-water mark are handled by the restore path, not by
    /// treating groups as a legacy delta.
    RestoresManifest,
    /// A legacy data or index operation that may rewrite a group's data or
    /// indices. It must not change the schema or the group definitions; apply,
    /// seal and publish enforce the invariants and its footprint claims the
    /// whole group state so it conflicts with concurrent group changes.
    DataChange,
    /// A configuration or metadata update: it changes neither the schema
    /// fields nor the group state.
    UpdatesConfig,
    /// Adds base paths: bases are only ever added, and the group actions that
    /// reference them validate the registration.
    AddsBases,
    /// Reserves fragment ids without touching any table state.
    ReservesFragments,
    /// Records MemWAL compaction progress in its own system index.
    MaintainsMemWalState,
}

/// Classify `operation` against the manifest it builds on.
///
/// `current_manifest` is `None` when the operation creates the table; creating
/// a table is not gated here. A manifest without column-group state admits
/// every operation with [`Admission::NotGrouped`].
pub fn classify(operation: &Operation, current_manifest: Option<&Manifest>) -> Result<Admission> {
    let Some(current) = current_manifest else {
        return Ok(Admission::NotGrouped);
    };
    if !current.has_column_groups() {
        return Ok(Admission::NotGrouped);
    }
    match operation {
        Operation::CompositeOperation(_) => Ok(Admission::AppliesActions),
        Operation::Restore { .. } => Ok(Admission::RestoresManifest),
        Operation::Append { .. }
        | Operation::Delete { .. }
        | Operation::Update { .. }
        | Operation::DataReplacement { .. }
        | Operation::DataOverlay { .. }
        | Operation::Rewrite { .. }
        | Operation::CreateIndex { .. } => Ok(Admission::DataChange),
        Operation::UpdateConfig { .. } => Ok(Admission::UpdatesConfig),
        Operation::UpdateBases { .. } => Ok(Admission::AddsBases),
        Operation::ReserveFragments { .. } => Ok(Admission::ReservesFragments),
        Operation::UpdateMemWalState { .. } => Ok(Admission::MaintainsMemWalState),
        Operation::Merge { .. } | Operation::MergeDelta { .. } => Err(Error::not_supported(
            "Merge is not supported on a table with column-group state (B layout): it cannot \
             express explicit group definitions and base placement. Use the V2 schema and \
             column-group actions (AddField/DropField/AlterField with AddColumnGroup/\
             UpdateColumnGroup/DropColumnGroup) instead",
        )),
        Operation::Project { .. } => Err(Error::not_supported(
            "Project is not supported on a table with column-group state (B layout): it would \
             change the schema and group objects outside explicit group actions. Use DropField \
             plus UpdateColumnGroup/DropColumnGroup, or a projection reader instead",
        )),
        Operation::Overwrite { .. } => Err(Error::not_supported(
            "Overwrite is not supported on a table with column-group state (B layout) without \
             an explicit group specification: it would leave the old group state behind. Use a \
             V2 ResetTable with explicit AddColumnGroup actions instead",
        )),
        Operation::Clone { .. } => Err(Error::not_supported(
            "branch/clone of a table with column-group state (B layout) is not supported: the \
             copied definitions and group objects would point outside the new dataset root",
        )),
        // `manifest_build` already refuses an unknown operation (it cannot be
        // re-encoded), so the gate gives the same verdict for completeness.
        Operation::Unknown { .. } => Err(Error::not_supported(
            "a transaction written by a newer version of Lance cannot be committed on a table \
             with column-group state (B layout)",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
    use crate::format::{ColumnGroupDefinition, ColumnManifestRef, Manifest};
    use crate::transaction::action::CompositeOperation;
    use crate::transaction::test_support::sample_manifest;
    use rstest::rstest;

    fn b_manifest() -> Manifest {
        let mut manifest = sample_manifest();
        manifest.column_groups = vec![ColumnGroupDefinition::anonymous(0, vec![0])];
        manifest.column_manifests = vec![ColumnManifestRef {
            group_id: 0,
            manifest_path: "_column_manifests/00/aaaa.manifest".into(),
            manifest_size: Some(100),
            has_indices: Some(false),
        }];
        manifest.max_column_group_id = Some(0);
        manifest.reader_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;
        manifest.writer_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;
        manifest
    }

    fn empty_b_manifest() -> Manifest {
        // An empty B layout (every group dropped, high-water mark and sticky
        // layout flag kept) still is a B-layout table.
        let mut manifest = sample_manifest();
        manifest.max_column_group_id = Some(0);
        manifest.reader_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;
        manifest.writer_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;
        manifest
    }

    fn merge(schema: &lance_core::datatypes::Schema) -> Operation {
        Operation::Merge {
            fragments: vec![],
            schema: schema.clone(),
            preserves_nullability: true,
        }
    }

    fn merge_delta(schema: &lance_core::datatypes::Schema) -> Operation {
        Operation::MergeDelta {
            fragments: vec![],
            schema: schema.clone(),
            preserves_nullability: true,
        }
    }

    fn project(schema: &lance_core::datatypes::Schema) -> Operation {
        Operation::Project {
            schema: schema.clone(),
            preserves_nullability: true,
        }
    }

    fn overwrite(schema: &lance_core::datatypes::Schema) -> Operation {
        Operation::Overwrite {
            fragments: vec![],
            schema: schema.clone(),
            config_upsert_values: None,
            initial_bases: None,
        }
    }

    fn clone() -> Operation {
        Operation::Clone {
            is_shallow: true,
            ref_name: None,
            ref_version: 1,
            ref_path: "memory://clone".into(),
            branch_name: None,
        }
    }

    fn update() -> Operation {
        Operation::Update {
            removed_fragment_ids: vec![],
            updated_fragments: vec![],
            new_fragments: vec![],
            fields_modified: vec![],
            compacted_sstables: vec![],
            mem_wal_dir_id: None,
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: None,
            inserted_rows_filter: None,
            updated_fragment_offsets: None,
        }
    }

    fn data_replacement() -> Operation {
        Operation::DataReplacement {
            replacements: vec![],
            data_change: true,
        }
    }

    fn data_overlay() -> Operation {
        Operation::DataOverlay { groups: vec![] }
    }

    fn rewrite() -> Operation {
        Operation::Rewrite {
            groups: vec![],
            rewritten_indices: vec![],
            frag_reuse_index: None,
        }
    }

    fn create_index() -> Operation {
        Operation::CreateIndex {
            new_indices: vec![],
            removed_indices: vec![],
        }
    }

    fn update_config() -> Operation {
        Operation::UpdateConfig {
            config_updates: None,
            table_metadata_updates: None,
            schema_metadata_updates: None,
            field_metadata_updates: Default::default(),
        }
    }

    fn append() -> Operation {
        Operation::Append { fragments: vec![] }
    }

    fn delete() -> Operation {
        Operation::Delete {
            updated_fragments: vec![],
            deleted_fragment_ids: vec![],
            predicate: String::new(),
        }
    }

    fn restore() -> Operation {
        Operation::Restore { version: 1 }
    }

    fn update_bases() -> Operation {
        Operation::UpdateBases { new_bases: vec![] }
    }

    fn reserve_fragments() -> Operation {
        Operation::ReserveFragments { num_fragments: 0 }
    }

    fn mem_wal_state() -> Operation {
        Operation::UpdateMemWalState {
            compacted_sstables: vec![],
            dir_id: String::new(),
        }
    }

    fn actions() -> Operation {
        Operation::CompositeOperation(CompositeOperation::new(vec![]))
    }

    #[rstest]
    #[case::append(append(), Admission::DataChange)]
    #[case::delete(delete(), Admission::DataChange)]
    #[case::update(update(), Admission::DataChange)]
    #[case::data_replacement(data_replacement(), Admission::DataChange)]
    #[case::data_overlay(data_overlay(), Admission::DataChange)]
    #[case::rewrite(rewrite(), Admission::DataChange)]
    #[case::create_index(create_index(), Admission::DataChange)]
    #[case::composite(actions(), Admission::AppliesActions)]
    #[case::restore(restore(), Admission::RestoresManifest)]
    #[case::update_config(update_config(), Admission::UpdatesConfig)]
    #[case::update_bases(update_bases(), Admission::AddsBases)]
    #[case::reserve_fragments(reserve_fragments(), Admission::ReservesFragments)]
    #[case::mem_wal_state(mem_wal_state(), Admission::MaintainsMemWalState)]
    fn b_layout_admits_data_index_and_aware_operations(
        #[case] operation: Operation,
        #[case] expected: Admission,
    ) {
        let manifest = b_manifest();
        assert_eq!(classify(&operation, Some(&manifest)).unwrap(), expected);
        let empty = empty_b_manifest();
        assert_eq!(classify(&operation, Some(&empty)).unwrap(), expected);
    }

    #[test]
    fn b_layout_refuses_operations_that_cannot_express_group_state() {
        let manifest = b_manifest();
        let schema = manifest.schema.clone();
        for (name, operation) in [
            ("merge", merge(&schema)),
            ("merge_delta", merge_delta(&schema)),
            ("project", project(&schema)),
            ("overwrite", overwrite(&schema)),
            ("clone", clone()),
            ("unknown", Operation::Unknown {}),
        ] {
            let error = classify(&operation, Some(&manifest))
                .expect_err("a legacy schema or group-state operation is refused on a B layout");
            assert!(
                matches!(error, Error::NotSupported { .. }),
                "{name}: {error}"
            );
            assert!(
                error.to_string().contains("column-group"),
                "{name}: {error}"
            );
        }
    }

    #[test]
    fn empty_b_layout_is_still_gated() {
        let manifest = empty_b_manifest();
        let schema = manifest.schema.clone();
        for operation in [
            merge(&schema),
            merge_delta(&schema),
            project(&schema),
            overwrite(&schema),
            clone(),
        ] {
            let error = classify(&operation, Some(&manifest)).unwrap_err();
            assert!(matches!(error, Error::NotSupported { .. }), "{error}");
            assert!(error.to_string().contains("column-group"), "{error}");
        }
        assert_eq!(
            classify(&restore(), Some(&manifest)).unwrap(),
            Admission::RestoresManifest
        );
    }

    #[test]
    fn l0_and_create_keep_upstream_behavior() {
        let l0 = sample_manifest();
        let schema = l0.schema.clone();
        for operation in [
            merge(&schema),
            merge_delta(&schema),
            project(&schema),
            overwrite(&schema),
            clone(),
            Operation::Unknown {},
            restore(),
            append(),
        ] {
            assert_eq!(
                classify(&operation, Some(&l0)).unwrap(),
                Admission::NotGrouped
            );
        }
        // Creating a table is not gated: the caller's operation is the create.
        assert_eq!(
            classify(&overwrite(&schema), None).unwrap(),
            Admission::NotGrouped
        );
    }
}
