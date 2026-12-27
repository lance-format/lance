// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Column-group / B-layout tests for manifest build and restore.
//!
//! Kept beside the upstream `manifest_build` tests so the B-layout merge,
//! restore and placement-policy rules stay covered after the upstream split
//! of `manifest_build.rs` into logical preparation modules.

use super::*;
use crate::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
use crate::format::column_manifest::COLUMN_GROUP_PLACEMENT_POLICY_KEY;
use crate::format::{ColumnGroupDefinition, ColumnManifestRef};
use crate::transaction::test_support::{default_build_config, sample_manifest};
use crate::transaction::{UpdateMap, UpdateMapEntry};
use std::collections::HashMap;
use uuid::Uuid;

fn group_segment(name: &str, uuid: Uuid, owner: Option<u32>, base: Option<u32>) -> IndexMetadata {
    IndexMetadata {
        uuid,
        name: name.to_string(),
        column_group_id: owner,
        base_id: base,
        ..crate::transaction::test_support::sample_index_metadata(name)
    }
}

/// The restore/commit merge keeps the column-group UUID namespace: a root
/// copy and a group copy of the same segment (name, owner and base) are one
/// mirror and merge to one entry.
#[test]
fn merge_group_indices_collapses_a_root_group_mirror_on_the_column_group_layout() {
    let uuid = Uuid::new_v4();
    let root = group_segment("idx", uuid, Some(4), Some(7));
    let mut indices = vec![root.clone()];
    merge_group_indices(&mut indices, vec![root.clone()], true).unwrap();
    assert_eq!(indices.len(), 1, "the mirror collapses to the root entry");
    assert_eq!(indices[0], root);
}

/// Anything other than the same segment under one UUID fails closed, and a
/// duplicate inside either listing does too.
#[test]
fn merge_group_indices_rejects_a_uuid_conflict_without_appending() {
    let uuid = Uuid::new_v4();
    let root = group_segment("idx", uuid, Some(4), Some(7));
    for group in [
        group_segment("other", uuid, Some(4), Some(7)),
        group_segment("idx", uuid, Some(5), Some(7)),
        group_segment("idx", uuid, Some(4), Some(8)),
        group_segment("idx", uuid, None, Some(7)),
    ] {
        let mut indices = vec![root.clone()];
        let error = merge_group_indices(&mut indices, vec![group], true).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains(&uuid.to_string()), "{error}");
        assert!(
            error.to_string().contains("must name one logical index"),
            "{error}"
        );
        assert_eq!(indices.len(), 1, "a conflict never appends");
    }

    let mut duplicated_root = vec![root.clone(), root.clone()];
    let error = merge_group_indices(&mut duplicated_root, vec![], true).unwrap_err();
    assert!(
        error.to_string().contains("duplicate index segment UUID"),
        "{error}"
    );
    assert!(
        error.to_string().contains("the root index section"),
        "{error}"
    );

    let mut indices = vec![root.clone()];
    let error = merge_group_indices(&mut indices, vec![root.clone(), root], true).unwrap_err();
    assert!(
        error.to_string().contains("duplicate index segment UUID"),
        "{error}"
    );
    assert!(
        error.to_string().contains("column-group manifest"),
        "{error}"
    );
}

/// The legacy layout keeps the upstream skip behavior unchanged.
#[test]
fn merge_group_indices_keeps_the_legacy_skip_behavior() {
    let uuid = Uuid::new_v4();
    let first = group_segment("idx", uuid, None, None);
    let mut reused = first.clone();
    reused.name = "other".to_string();
    let fresh = group_segment("new", Uuid::new_v4(), None, None);
    let mut indices = vec![first];
    merge_group_indices(&mut indices, vec![reused, fresh.clone()], false).unwrap();
    assert_eq!(
        indices.len(),
        2,
        "L0 keeps the upstream UUID skip without error"
    );
    assert_eq!(indices[0].name, "idx");
    assert_eq!(indices[1], fresh);
}

/// A legacy `UpdateConfig` on a B table may not set or keep the #12148
/// placement policy; removing it is the migration path and is allowed. On
/// the legacy layout the key stays #12148's own state.
#[test]
fn update_config_guards_the_12148_placement_policy() {
    let mut grouped = sample_manifest();
    grouped.column_groups = vec![ColumnGroupDefinition::anonymous(0, vec![0])];
    grouped.column_manifests = vec![ColumnManifestRef {
        group_id: 0,
        manifest_path: "_column_manifests/00/x.manifest".into(),
        manifest_size: Some(1),
        has_indices: Some(false),
    }];
    grouped.max_column_group_id = Some(0);
    grouped.reader_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;
    grouped.writer_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;

    let build = |manifest: &Manifest, updates: UpdateMap| {
        let transaction = Transaction::new(
            manifest.version,
            Operation::UpdateConfig {
                config_updates: None,
                table_metadata_updates: Some(updates),
                schema_metadata_updates: None,
                field_metadata_updates: HashMap::new(),
            },
            None,
        );
        transaction
            .build_manifest(Some(manifest), vec![], "txn", &default_build_config())
            .map(|(built, _)| built)
    };
    let policy_update = |value: Option<&str>| UpdateMap {
        update_entries: vec![UpdateMapEntry {
            key: COLUMN_GROUP_PLACEMENT_POLICY_KEY.into(),
            value: value.map(str::to_string),
        }],
        replace: false,
    };
    let unrelated_update = || UpdateMap {
        update_entries: vec![UpdateMapEntry {
            key: "unrelated".into(),
            value: Some("1".into()),
        }],
        replace: false,
    };

    // Setting the policy on a B table is refused.
    let error = build(&grouped, policy_update(Some("{}"))).unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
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
    // Unrelated metadata on a B table without the policy is allowed.
    let built = build(&grouped, unrelated_update()).unwrap();
    assert_eq!(
        built.table_metadata.get("unrelated").map(String::as_str),
        Some("1")
    );

    // A B table that already carries the policy (a legacy state) refuses an
    // update that keeps it, and allows one that removes it.
    let mut with_policy = grouped;
    with_policy
        .table_metadata
        .insert(COLUMN_GROUP_PLACEMENT_POLICY_KEY.into(), "{}".into());
    let error = build(&with_policy, unrelated_update()).unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error
            .to_string()
            .contains(COLUMN_GROUP_PLACEMENT_POLICY_KEY),
        "{error}"
    );
    let built = build(&with_policy, policy_update(None)).unwrap();
    assert!(
        !built
            .table_metadata
            .contains_key(COLUMN_GROUP_PLACEMENT_POLICY_KEY)
    );
    // A full replacement without the key removes it as well.
    let built = build(
        &with_policy,
        UpdateMap {
            update_entries: vec![UpdateMapEntry {
                key: "other".into(),
                value: Some("v".into()),
            }],
            replace: true,
        },
    )
    .unwrap();
    assert!(
        !built
            .table_metadata
            .contains_key(COLUMN_GROUP_PLACEMENT_POLICY_KEY)
    );
    assert_eq!(
        built.table_metadata.get("other").map(String::as_str),
        Some("v")
    );

    // On the legacy layout the policy is #12148's own state: setting it is
    // allowed and the table stays L0.
    let l0 = sample_manifest();
    let built = build(&l0, policy_update(Some("{}"))).unwrap();
    assert_eq!(
        built
            .table_metadata
            .get(COLUMN_GROUP_PLACEMENT_POLICY_KEY)
            .map(String::as_str),
        Some("{}")
    );
    assert!(!built.has_column_groups());
}
