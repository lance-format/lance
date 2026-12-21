// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::num::NonZeroUsize;

use super::*;

#[tokio::test]
async fn test_plan_distributed_branch_lineage_respects_manifest_budget() {
    let dir = TempStrDir::default();
    let mut parent = write_base_dataset(dir.as_str(), None).await;
    let child = parent
        .create_branch("child", (None, None), None)
        .await
        .unwrap();
    let child = overwrite_dataset(child, 100).await;
    let child_root = child.uri().to_owned();
    let (store, child_base) = store_and_base(&child_root).await;
    let mut template = child.manifest().clone();
    // One compute thread allows 64 MiB of encoded manifests to remain decoded.
    // Each fixture exceeds half that budget, so only one may remain decoded.
    template
        .table_metadata
        .insert("gate-padding".into(), "x".repeat(33 * 1024 * 1024));
    let now = Utc::now();
    for version in 3..=5u64 {
        let uuid = Uuid::from_u128(0x9000 + u128::from(version));
        let content =
            build_fri_transition_bytes(&Uuid::from_u128(u128::from(version)).to_string(), 10, 20);
        put_fri_details(&store, &child_base, uuid, &content).await;
        let entry = external_fri_metadata(uuid, version, 1, None, content.len());
        write_version_manifest(
            &store,
            &child_base,
            &template,
            version,
            now,
            Some(vec![entry]),
        )
        .await;
    }
    let _ = overwrite_dataset(parent, 1000).await;

    let mut probe = ConcurrencyProbe::with_sort_versions_v2("frag_reuse_details.binpb", 2);
    Arc::get_mut(&mut probe).unwrap().hold_timeout = Duration::from_millis(500);
    let parent = open_with_probe(dir.as_str(), 2, Arc::clone(&probe)).await;
    let policy = CleanupPolicy {
        before_version: Some(parent.version().version),
        clean_referenced_branches: false,
        ..Default::default()
    };
    let _plan = Box::pin(lance_core::utils::tokio::with_compute_concurrency(
        NonZeroUsize::new(1).unwrap(),
        parent
            .cleanup(policy)
            .plan_distributed(NonZeroU32::new(1).unwrap(), None),
    ))
    .await
    .unwrap();
    assert_eq!(
        probe.seen_paths().len(),
        3,
        "expected all three padded branch FRI entries to be read"
    );
    let peak = probe.peak();
    assert_eq!(
        peak, 1,
        "decoded branch manifests must obey the 64 MiB single-thread manifest budget, got peak={peak}"
    );
}

#[tokio::test]
async fn test_plan_distributed_branch_lineage_error_not_masked_by_later_reference() {
    let dir = TempStrDir::default();
    let mut parent = write_base_dataset(dir.as_str(), None).await;
    let child = parent
        .create_branch("child", (None, None), None)
        .await
        .unwrap();
    let child = overwrite_dataset(child, 100).await;
    let child = overwrite_dataset(child, 200).await;
    let child = overwrite_dataset(child, 300).await;
    let child_root = child.uri().to_owned();
    let (_, child_base) = store_and_base(&child_root).await;
    let child_root_segment = child_base.filename().unwrap().to_owned();
    let _ = overwrite_dataset(parent, 1000).await;

    // Sort order is newest-first: v4 is probed alone, then wave 1 runs [v3, v2, v1].
    // v1 (C) finishes first and marks parent v1 referenced while v3 (A) sleeps;
    // v2 (B)'s fatal read error must still propagate.
    let v3 = format!(
        "{child_root_segment}/_versions/{:020}.manifest",
        u64::MAX - 3
    );
    let v2 = format!(
        "{child_root_segment}/_versions/{:020}.manifest",
        u64::MAX - 2
    );
    let probe = ConcurrencyProbe::with_rules(
        ".manifest",
        vec![
            InjectRule {
                substr: v3,
                delay: Duration::from_millis(120),
                fail: None,
            },
            InjectRule {
                substr: v2,
                delay: Duration::ZERO,
                fail: Some(FailureKind::Generic),
            },
        ],
    );
    let parent = open_with_probe(dir.as_str(), 4, Arc::clone(&probe)).await;
    let policy = CleanupPolicy {
        before_version: Some(parent.version().version),
        clean_referenced_branches: false,
        ..Default::default()
    };
    let result = parent
        .cleanup(policy)
        .plan_distributed(NonZeroU32::new(1).unwrap(), None)
        .await;
    assert!(
        result.is_err(),
        "fatal error on child v2 must not be masked when child v1 completes early"
    );
}
