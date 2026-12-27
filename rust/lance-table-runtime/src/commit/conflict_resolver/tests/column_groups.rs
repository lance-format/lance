// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! `check_txns`-level direction matrix for column groups (B-18/B-19) and the
//! read-version index ownership snapshot.
//!
//! The manifests are synthetic B layouts over the ordinary test table: the
//! window check compares root manifests, so simulating what a committed
//! transaction published (a rewritten group object pointer, a renamed or
//! dropped definition) is enough to exercise the same path the commit uses.
//! The owner snapshot is passed exactly as `check_commit_window` builds it.

use super::*;
use lance_table::feature_flags::FLAG_COLUMN_GROUP_LAYOUT;
use lance_table::format::{
    BasePath, ColumnGroupDefinition, ColumnManifestRef, IndexMetadata, Manifest,
};
use lance_table::transaction::action::{
    Action as TxnAction, AddIndexSegment, AddIndexSegmentParts, AdjustIndexCoverage,
    AdjustIndexCoverageParts, CompositeOperation, DropColumnGroup, DropIndex, FieldRef,
    IndexOwners, Ref as ActionRef, RemoveIndexSegment, UpdateColumnGroup, UserStep,
};

const FIELD_A: i32 = 0;
const FIELD_B: i32 = 1;

const GROUP0_INDEX: u128 = 0x1000;
const GROUP1_INDEX: u128 = 0x1001;
const ROOT_INDEX: u128 = 0x1002;

/// The test table's manifest turned into a B layout: group 0 owns `a`, group 1
/// owns `b` (named `price/v1`), and base 1 is registered as a false base.
fn b_manifest(read: &Manifest) -> Manifest {
    let mut manifest = read.clone();
    manifest
        .base_paths
        .insert(1, BasePath::new(1, "s3://bucket/other".into(), None, false));
    manifest.column_groups = vec![
        ColumnGroupDefinition::anonymous(0, vec![FIELD_A]),
        ColumnGroupDefinition::named(1, "price", "v1", vec![FIELD_B]),
    ];
    manifest.column_manifests = vec![
        ColumnManifestRef {
            group_id: 0,
            manifest_path: "_column_manifests/00/aaaa.manifest".into(),
            manifest_size: Some(100),
            has_indices: Some(true),
        },
        ColumnManifestRef {
            group_id: 1,
            manifest_path: "_column_manifests/11/bbbb.manifest".into(),
            manifest_size: Some(200),
            has_indices: Some(false),
        },
    ];
    manifest.max_column_group_id = Some(1);
    manifest.reader_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;
    manifest.writer_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;
    manifest
}

fn index_entry(
    uuid: u128,
    name: &str,
    fields: &[i32],
    owner: Option<u32>,
    base: Option<u32>,
) -> IndexMetadata {
    IndexMetadata {
        uuid: Uuid::from_u128(uuid),
        name: name.into(),
        fields: fields.to_vec(),
        covering_fields: vec![],
        dataset_version: 1,
        fragment_bitmap: Some([0u32, 1u32].into_iter().collect()),
        index_details: None,
        index_version: 1,
        created_at: None,
        base_id: base,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
        column_group_id: owner,
        content_digest: None,
    }
}

/// The read-version ownership snapshot: group 0's index, group 1's index and a
/// root/global index.
fn owners(read: &Manifest) -> IndexOwners {
    IndexOwners::from_read(
        read,
        &[
            index_entry(GROUP0_INDEX, "price_idx", &[FIELD_A], Some(0), None),
            index_entry(GROUP1_INDEX, "other_idx", &[FIELD_B], Some(1), None),
            index_entry(ROOT_INDEX, "root_idx", &[FIELD_B], None, None),
        ],
    )
}

fn composite(actions: Vec<TxnAction>) -> Transaction {
    Transaction::new_from_version(
        1,
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
            "step", actions,
        )])),
    )
}

fn rename_group(group: u32, name: &str, version: &str) -> Transaction {
    composite(vec![TxnAction::UpdateColumnGroup(
        UpdateColumnGroup::try_new(
            ActionRef::Committed(group as u64),
            Some(name.into()),
            Some(version.into()),
            vec![],
            vec![],
            None,
            false,
        )
        .unwrap(),
    )])
}

fn drop_group(group: u32) -> Transaction {
    composite(vec![TxnAction::DropColumnGroup(DropColumnGroup::new(
        ActionRef::Committed(group as u64),
    ))])
}

/// Move `group` to base 1 (the Q4 data commit's group update).
fn move_group_to_base1(group: u32) -> Transaction {
    composite(vec![TxnAction::UpdateColumnGroup(
        UpdateColumnGroup::try_new(
            ActionRef::Committed(group as u64),
            None,
            None,
            vec![],
            vec![],
            Some(ActionRef::Committed(1)),
            false,
        )
        .unwrap(),
    )])
}

fn group_index(group: u32, name: &str, field: i32, fragments: &[u32]) -> Transaction {
    composite(vec![TxnAction::AddIndexSegment(
        AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            column_group: Some(ActionRef::Committed(group as u64)),
            uuid: Uuid::new_v4(),
            name: name.into(),
            fields: vec![FieldRef::Committed(field)],
            covering_fields: vec![],
            index_details: None,
            index_version: 1,
            covered_fragments: Some(
                fragments
                    .iter()
                    .map(|fragment| ActionRef::Committed(u64::from(*fragment)))
                    .collect(),
            ),
            files: vec![],
            base: None,
            created_at: None,
            dataset_version: None,
            clustering_id: None,
            metadata: Default::default(),
            data_change: false,
            minor_version: 0,
        })
        .unwrap(),
    )])
}

fn root_index(name: &str, field: i32, fragments: &[u32]) -> Transaction {
    composite(vec![TxnAction::AddIndexSegment(
        AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            column_group: None,
            uuid: Uuid::new_v4(),
            name: name.into(),
            fields: vec![FieldRef::Committed(field)],
            covering_fields: vec![],
            index_details: None,
            index_version: 1,
            covered_fragments: Some(
                fragments
                    .iter()
                    .map(|fragment| ActionRef::Committed(u64::from(*fragment)))
                    .collect(),
            ),
            files: vec![],
            base: None,
            created_at: None,
            dataset_version: None,
            clustering_id: None,
            metadata: Default::default(),
            data_change: false,
            minor_version: 0,
        })
        .unwrap(),
    )])
}

fn remove_segment(uuid: u128, name: &str) -> Transaction {
    composite(vec![TxnAction::RemoveIndexSegment(
        RemoveIndexSegment::try_new(Uuid::from_u128(uuid), name).unwrap(),
    )])
}

fn adjust_coverage(uuid: u128, name: &str, field: i32, add: &[u32]) -> Transaction {
    composite(vec![TxnAction::AdjustIndexCoverage(
        AdjustIndexCoverage::try_new_unchecked(AdjustIndexCoverageParts {
            uuid: Uuid::from_u128(uuid),
            name: name.into(),
            add_fragments: add
                .iter()
                .map(|fragment| ActionRef::Committed(u64::from(*fragment)))
                .collect(),
            remove_fragments: vec![0],
            fields: vec![FieldRef::Committed(field)],
            covering_fields: vec![],
        })
        .unwrap(),
    )])
}

fn drop_index(name: &str) -> Transaction {
    composite(vec![TxnAction::DropIndex(
        DropIndex::try_new(name).unwrap(),
    )])
}

/// A named legacy `CreateIndex` over `fields`, owned by `owner` and placed on
/// `base`.
fn legacy_create_index(
    name: &str,
    fields: &[i32],
    owner: Option<u32>,
    base: Option<u32>,
) -> Transaction {
    Transaction::new_from_version(
        1,
        Operation::CreateIndex {
            new_indices: vec![index_entry(0x2000, name, fields, owner, base)],
            removed_indices: vec![],
        },
    )
}

/// A committed legacy root/global create over `field`.
fn legacy_root_create_index(name: &str, field: i32) -> Transaction {
    legacy_create_index(name, &[field], None, None)
}

/// A committed or pending legacy append of one new fragment carrying `field`.
fn legacy_append(field: i32) -> Transaction {
    let mut fragment = Fragment::new(0);
    fragment.physical_rows = Some(1);
    fragment.files = vec![DataFile::new_legacy_from_fields(
        "appended.lance",
        vec![field],
        None,
    )];
    Transaction::new_from_version(
        1,
        Operation::Append {
            fragments: vec![fragment],
        },
    )
}

fn with_rewritten_group_object(read: &Manifest, group: usize) -> Manifest {
    let mut latest = read.clone();
    latest.version = read.version + 1;
    latest.column_manifests[group].manifest_path =
        format!("_column_manifests/{group:02}/rewritten.manifest");
    latest.column_manifests[group].has_indices = Some(true);
    latest
}

fn renamed(read: &Manifest, group: usize, name: &str, version: &str) -> Manifest {
    let mut latest = read.clone();
    latest.version = read.version + 1;
    latest.column_groups[group].name = name.into();
    latest.column_groups[group].version = version.into();
    latest
}

fn moved_to_base1(read: &Manifest, group: usize) -> Manifest {
    let mut latest = read.clone();
    latest.version = read.version + 1;
    latest.column_groups[group].base_id = Some(1);
    latest.column_manifests[group].manifest_path =
        format!("_column_manifests/{group:02}/rewritten.manifest");
    latest
}

fn dropped(read: &Manifest, group: usize) -> Manifest {
    let mut latest = read.clone();
    latest.version = read.version + 1;
    latest.column_groups.remove(group);
    latest.column_manifests.remove(group);
    latest
}

/// Check `pending` (read at `read`) against `committed` landing as `latest`,
/// passing `owners` exactly as the commit path does. `None` uses the
/// compatibility `check_txns` (empty owner snapshot).
async fn check(
    dataset: &Table,
    read: &Manifest,
    latest: &Manifest,
    committed: &Transaction,
    pending: Transaction,
    owners: Option<&IndexOwners>,
) -> Result<()> {
    let mut rebase = TransactionRebase::try_new(dataset, pending, None)
        .await
        .unwrap();
    let committed = [(latest.version, committed)];
    match owners {
        Some(owners) => rebase.check_txns_with_owners(read, latest, &committed, owners),
        None => rebase.check_txns(read, latest, &committed),
    }
}

fn assert_conflict(result: Result<()>, what: &str) {
    assert!(
        matches!(result, Err(Error::RetryableCommitConflict { .. })),
        "{what}: expected a retryable conflict, got {result:?}"
    );
}

fn assert_ok(result: Result<()>, what: &str) {
    assert!(
        result.is_ok(),
        "{what}: expected no conflict, got {result:?}"
    );
}

/// B-18/B-19: a committed V2 group-owned index changes its group's object
/// pointer (GroupSet). Every pending group-state or legacy action conflicts;
/// pending V2 index actions in other groups/fields land through `check_txns`.
#[tokio::test]
async fn committed_group_index_blocks_pending_group_state_through_check_txns() {
    let dataset = test_dataset(10, 2).await;
    let read = b_manifest(&dataset.manifest);
    let owners = owners(&read);
    let committed = group_index(0, "price_idx", FIELD_A, &[0]);
    let latest = with_rewritten_group_object(&read, 0);

    for (name, pending) in [
        ("rename group 1", rename_group(1, "price2", "v2")),
        ("drop group 1", drop_group(1)),
        ("move group 0 to base 1", move_group_to_base1(0)),
        ("legacy append", legacy_append(FIELD_A)),
        (
            "legacy root/global index",
            legacy_root_create_index("legacy", FIELD_B),
        ),
    ] {
        let result = check(&dataset, &read, &latest, &committed, pending, Some(&owners)).await;
        assert_conflict(result, name);
    }

    // Pending V2 index actions carry no GroupSet and land when disjoint.
    assert_ok(
        check(
            &dataset,
            &read,
            &latest,
            &committed,
            group_index(1, "other_idx", FIELD_B, &[1]),
            Some(&owners),
        )
        .await,
        "disjoint group index",
    );
    assert_ok(
        check(
            &dataset,
            &read,
            &latest,
            &committed,
            root_index("root_idx", FIELD_B, &[1]),
            Some(&owners),
        )
        .await,
        "disjoint root/global index",
    );
    // Same group: the group object pointer and the shared field conflict.
    assert_conflict(
        check(
            &dataset,
            &read,
            &latest,
            &committed,
            group_index(0, "price_idx2", FIELD_A, &[1]),
            Some(&owners),
        )
        .await,
        "same group index",
    );
    // Different logical index over the shared field: B-18 shared-field rule.
    assert_conflict(
        check(
            &dataset,
            &read,
            &latest,
            &committed,
            root_index("root_on_a", FIELD_A, &[1]),
            Some(&owners),
        )
        .await,
        "root/global index over the shared field",
    );
}

/// B-18: committed group state conflicts with a pending V2 group index in the
/// same group (or over a re-homed field), and lands otherwise.
#[tokio::test]
async fn committed_group_state_blocks_same_group_index_through_check_txns() {
    let dataset = test_dataset(10, 2).await;
    let read = b_manifest(&dataset.manifest);
    let owners = owners(&read);

    // Rename group 1.
    let committed = rename_group(1, "price2", "v2");
    let latest = renamed(&read, 1, "price2", "v2");
    assert_conflict(
        check(
            &dataset,
            &read,
            &latest,
            &committed,
            group_index(1, "other_idx", FIELD_B, &[0]),
            Some(&owners),
        )
        .await,
        "rename(g) then index(g)",
    );
    assert_ok(
        check(
            &dataset,
            &read,
            &latest,
            &committed,
            group_index(0, "price_idx", FIELD_A, &[0]),
            Some(&owners),
        )
        .await,
        "rename(g) then disjoint group index",
    );
    assert_ok(
        check(
            &dataset,
            &read,
            &latest,
            &committed,
            root_index("root_idx", FIELD_A, &[0]),
            Some(&owners),
        )
        .await,
        "rename(g) then root/global index",
    );

    // Move group 1 to base 1: it re-homes its member `b`.
    let committed = move_group_to_base1(1);
    let latest = moved_to_base1(&read, 1);
    assert_conflict(
        check(
            &dataset,
            &read,
            &latest,
            &committed,
            group_index(1, "other_idx", FIELD_B, &[0]),
            Some(&owners),
        )
        .await,
        "base move(g) then index(g)",
    );
    assert_conflict(
        check(
            &dataset,
            &read,
            &latest,
            &committed,
            root_index("root_on_b", FIELD_B, &[0]),
            Some(&owners),
        )
        .await,
        "base move(g) then root/global index over the member field",
    );
    assert_ok(
        check(
            &dataset,
            &read,
            &latest,
            &committed,
            group_index(0, "price_idx", FIELD_A, &[0]),
            Some(&owners),
        )
        .await,
        "base move(g) then disjoint group index",
    );
    assert_ok(
        check(
            &dataset,
            &read,
            &latest,
            &committed,
            root_index("root_on_a", FIELD_A, &[0]),
            Some(&owners),
        )
        .await,
        "base move(g) then root/global index over a disjoint field",
    );

    // Drop group 1: its member `b` is re-homed.
    let committed = drop_group(1);
    let latest = dropped(&read, 1);
    assert_conflict(
        check(
            &dataset,
            &read,
            &latest,
            &committed,
            group_index(1, "other_idx", FIELD_B, &[0]),
            Some(&owners),
        )
        .await,
        "drop(g) then index(g)",
    );
    assert_conflict(
        check(
            &dataset,
            &read,
            &latest,
            &committed,
            root_index("root_on_b", FIELD_B, &[0]),
            Some(&owners),
        )
        .await,
        "drop(g) then root/global index over the member field",
    );
    assert_ok(
        check(
            &dataset,
            &read,
            &latest,
            &committed,
            group_index(0, "price_idx", FIELD_A, &[0]),
            Some(&owners),
        )
        .await,
        "drop(g) then disjoint group index",
    );
}

/// Shared fields between a committed index write and a pending group state
/// action, through `check_txns`.
#[tokio::test]
async fn committed_index_shared_fields_block_pending_group_state_through_check_txns() {
    let dataset = test_dataset(10, 2).await;
    let read = b_manifest(&dataset.manifest);
    let owners = owners(&read);

    // Committed V2 root/global index over the member field `a`.
    let committed = root_index("root_on_a", FIELD_A, &[0]);
    assert_conflict(
        check(
            &dataset,
            &read,
            &read,
            &committed,
            move_group_to_base1(0),
            Some(&owners),
        )
        .await,
        "root/global index over `a` then move group 0",
    );
    assert_ok(
        check(
            &dataset,
            &read,
            &read,
            &committed,
            move_group_to_base1(1),
            Some(&owners),
        )
        .await,
        "root/global index over `a` then move group 1",
    );
    assert_conflict(
        check(
            &dataset,
            &read,
            &read,
            &committed,
            drop_group(0),
            Some(&owners),
        )
        .await,
        "root/global index over `a` then drop group 0",
    );
    assert_ok(
        check(
            &dataset,
            &read,
            &read,
            &committed,
            drop_group(1),
            Some(&owners),
        )
        .await,
        "root/global index over `a` then drop group 1",
    );

    // Committed legacy root/global create over `a`: it does not change
    // GroupSet, so only the shared field collides.
    let committed = legacy_root_create_index("legacy_root", FIELD_A);
    assert_conflict(
        check(
            &dataset,
            &read,
            &read,
            &committed,
            move_group_to_base1(0),
            Some(&owners),
        )
        .await,
        "legacy root/global index over `a` then move group 0",
    );
    assert_conflict(
        check(
            &dataset,
            &read,
            &read,
            &committed,
            drop_group(0),
            Some(&owners),
        )
        .await,
        "legacy root/global index over `a` then drop group 0",
    );
    assert_ok(
        check(
            &dataset,
            &read,
            &read,
            &committed,
            move_group_to_base1(1),
            Some(&owners),
        )
        .await,
        "legacy root/global index over `a` then move group 1",
    );

    // A pending legacy create: disjoint field lands, shared field conflicts.
    let committed = root_index("root_on_a", FIELD_A, &[0]);
    assert_ok(
        check(
            &dataset,
            &read,
            &read,
            &committed,
            legacy_root_create_index("legacy_b", FIELD_B),
            Some(&owners),
        )
        .await,
        "root/global index over `a` then legacy index over `b`",
    );
    assert_conflict(
        check(
            &dataset,
            &read,
            &read,
            &committed,
            legacy_root_create_index("legacy_a", FIELD_A),
            Some(&owners),
        )
        .await,
        "root/global index over `a` then legacy index over `a`",
    );
}

/// Q4: the second commit reads the data commit's version and lands; concurrent
/// ones conflict; a V2 index in another group stays disjoint.
#[tokio::test]
async fn q4_sequential_and_concurrent_through_check_txns() {
    let dataset = test_dataset(10, 2).await;
    let read = b_manifest(&dataset.manifest);
    let owners = owners(&read);
    let data = move_group_to_base1(0);
    let latest_data = moved_to_base1(&read, 0);
    let q4_index = legacy_create_index("price_q4", &[FIELD_A], Some(0), Some(1));

    // Sequential: since == latest, nothing landed in between.
    let mut rebase = TransactionRebase::try_new(&dataset, q4_index.clone(), None)
        .await
        .unwrap();
    assert_ok(
        rebase.check_txns_with_owners(&latest_data, &latest_data, &[], &owners),
        "Q4 index after its data commit",
    );
    let mut rebase =
        TransactionRebase::try_new(&dataset, group_index(0, "price_idx2", FIELD_A, &[0]), None)
            .await
            .unwrap();
    assert_ok(
        rebase.check_txns_with_owners(&latest_data, &latest_data, &[], &owners),
        "Q4 group index after its data commit",
    );

    // Concurrent: both read the base version.
    assert_conflict(
        check(
            &dataset,
            &read,
            &latest_data,
            &data,
            q4_index,
            Some(&owners),
        )
        .await,
        "concurrent Q4 data then legacy Q4 index",
    );
    assert_conflict(
        check(
            &dataset,
            &read,
            &latest_data,
            &data,
            group_index(0, "price_idx2", FIELD_A, &[0]),
            Some(&owners),
        )
        .await,
        "concurrent Q4 data then V2 group index",
    );
    assert_ok(
        check(
            &dataset,
            &read,
            &latest_data,
            &data,
            group_index(1, "other_idx", FIELD_B, &[0]),
            Some(&owners),
        )
        .await,
        "concurrent Q4 data(g=0) then disjoint group index(g=1)",
    );

    // Committed Q4 index: legacy group-owned create rewrote group 0's object.
    let latest_index = with_rewritten_group_object(&read, 0);
    let q4_index = legacy_create_index("price_q4", &[FIELD_A], Some(0), Some(1));
    assert_conflict(
        check(
            &dataset,
            &read,
            &latest_index,
            &q4_index,
            rename_group(1, "price2", "v2"),
            Some(&owners),
        )
        .await,
        "Q4 index then rename",
    );
    assert_ok(
        check(
            &dataset,
            &read,
            &latest_index,
            &q4_index,
            group_index(1, "other_idx", FIELD_B, &[0]),
            Some(&owners),
        )
        .await,
        "Q4 index then disjoint group index",
    );
}

/// Owner snapshot through the commit-level `check_txns`: the same pending
/// action lands or conflicts depending on the read-version listing, and the
/// compatibility `check_txns` (empty snapshot) conservatively conflicts.
#[tokio::test]
async fn owner_snapshot_drives_remove_adjust_drop_through_check_txns() {
    let dataset = test_dataset(10, 2).await;
    let read = b_manifest(&dataset.manifest);
    let owners = owners(&read);
    let rename0 = rename_group(0, "renamed", "v1");
    let rename1 = rename_group(1, "price2", "v2");
    let latest0 = renamed(&read, 0, "renamed", "v1");
    let latest1 = renamed(&read, 1, "price2", "v2");

    // RemoveIndexSegment of group 0's segment: group 0 rename conflicts,
    // group 1 rename lands with the snapshot and conflicts without it.
    let remove_g0 = remove_segment(GROUP0_INDEX, "price_idx");
    assert_conflict(
        check(
            &dataset,
            &read,
            &latest0,
            &rename0,
            remove_g0.clone(),
            Some(&owners),
        )
        .await,
        "remove group 0 segment then rename group 0",
    );
    assert_ok(
        check(
            &dataset,
            &read,
            &latest1,
            &rename1,
            remove_g0.clone(),
            Some(&owners),
        )
        .await,
        "remove group 0 segment then rename group 1",
    );
    assert_conflict(
        check(&dataset, &read, &latest1, &rename1, remove_g0, None).await,
        "remove group 0 segment then rename group 1 without snapshot",
    );

    // Root/global segment claims no group.
    let remove_root = remove_segment(ROOT_INDEX, "root_idx");
    let committed_g0 = group_index(0, "price_idx", FIELD_A, &[0]);
    let latest_g0 = with_rewritten_group_object(&read, 0);
    assert_ok(
        check(
            &dataset,
            &read,
            &latest_g0,
            &committed_g0,
            remove_root.clone(),
            Some(&owners),
        )
        .await,
        "remove root/global segment then committed group 0 index",
    );
    assert_conflict(
        check(
            &dataset,
            &read,
            &latest_g0,
            &committed_g0,
            remove_root,
            None,
        )
        .await,
        "remove root/global segment then committed group 0 index without snapshot",
    );

    // AdjustIndexCoverage and DropIndex resolve the same way.
    let adjust_g0 = adjust_coverage(GROUP0_INDEX, "price_idx", FIELD_A, &[1]);
    assert_ok(
        check(
            &dataset,
            &read,
            &latest1,
            &rename1,
            adjust_g0.clone(),
            Some(&owners),
        )
        .await,
        "adjust group 0 segment then rename group 1",
    );
    assert_conflict(
        check(
            &dataset,
            &read,
            &latest0,
            &rename0,
            adjust_g0,
            Some(&owners),
        )
        .await,
        "adjust group 0 segment then rename group 0",
    );
    let drop_g0 = drop_index("price_idx");
    assert_ok(
        check(
            &dataset,
            &read,
            &latest1,
            &rename1,
            drop_g0.clone(),
            Some(&owners),
        )
        .await,
        "drop group 0 index then rename group 1",
    );
    assert_conflict(
        check(&dataset, &read, &latest0, &rename0, drop_g0, Some(&owners)).await,
        "drop group 0 index then rename group 0",
    );

    // An unknown segment/index claims every read group.
    let remove_unknown = remove_segment(0xDEAD, "missing");
    assert_conflict(
        check(
            &dataset,
            &read,
            &latest1,
            &rename1,
            remove_unknown,
            Some(&owners),
        )
        .await,
        "remove unknown segment then rename group 1",
    );
    let drop_unknown = drop_index("missing");
    assert_conflict(
        check(
            &dataset,
            &read,
            &latest1,
            &rename1,
            drop_unknown,
            Some(&owners),
        )
        .await,
        "drop unknown index then rename group 1",
    );
}

/// Restore at the commit level: committed Restore resets the table and
/// conflicts with everything pending; pending Restore conflicts with a
/// committed group-state change through GroupSet; the reverse against a
/// committed root/global index or root append is a recorded boundary.
#[tokio::test]
async fn restore_boundaries_through_check_txns() {
    let dataset = test_dataset(10, 2).await;
    let read = b_manifest(&dataset.manifest);
    let owners = owners(&read);
    let restore = Transaction::new_from_version(1, Operation::Restore { version: 1 });
    let mut latest_restore = read.clone();
    latest_restore.version = read.version + 1;

    for (name, pending) in [
        ("rename group", rename_group(1, "price2", "v2")),
        ("group index", group_index(0, "price_idx", FIELD_A, &[0])),
        ("root/global index", root_index("root_idx", FIELD_B, &[0])),
    ] {
        assert_conflict(
            check(
                &dataset,
                &read,
                &latest_restore,
                &restore,
                pending,
                Some(&owners),
            )
            .await,
            name,
        );
    }

    // Pending Restore over a committed group-state change conflicts.
    let committed = rename_group(0, "renamed", "v1");
    let latest0 = renamed(&read, 0, "renamed", "v1");
    assert_conflict(
        check(
            &dataset,
            &read,
            &latest0,
            &committed,
            restore.clone(),
            Some(&owners),
        )
        .await,
        "rename then restore",
    );

    // Recorded boundary: pending Restore does not claim root index/append
    // parts today, so these land.
    let committed = root_index("root_on_b", FIELD_B, &[0]);
    assert_ok(
        check(
            &dataset,
            &read,
            &read,
            &committed,
            restore.clone(),
            Some(&owners),
        )
        .await,
        "root/global index then restore",
    );
    let committed = legacy_append(FIELD_A);
    let mut latest_append = read.clone();
    latest_append.version = read.version + 1;
    latest_append.fragments = Arc::new(vec![Fragment::new(3)]);
    assert_ok(
        check(
            &dataset,
            &read,
            &latest_append,
            &committed,
            restore,
            Some(&owners),
        )
        .await,
        "root append then restore",
    );
}
