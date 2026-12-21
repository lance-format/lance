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
