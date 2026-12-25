// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

use lance_io::utils::testing::{ProxyBackend, ProxyBackendPolicy, TestBackendWrapper};
use std::sync::{Mutex, mpsc};
use std::time::Duration;

async fn branch_table() -> crate::Table {
    let table = crate::test_util::test_commit_table(2, 2).await;
    publish_branch(&table, "dev").await;
    table
}

async fn publish_branch(table: &crate::Table, name: &str) {
    table.branches().create(name, 1, None).await.unwrap();
    let dev = table.branch_location().find_branch(Some(name)).unwrap();
    let mut manifest = table.manifest.as_ref().clone();
    manifest.branch = Some(name.into());
    crate::test_util::publish_manifest(&table.state.storage, &dev.path, &mut manifest).await;
}

#[tokio::test]
async fn delete_rechecks_tags_after_inspection() {
    let table = branch_table().await;
    let branches = table.branches();
    let (id, blockers) = branches.inspect_deletion("dev").await.unwrap();
    assert!(blockers.branches.is_empty() && blockers.tags.is_empty());

    let peer = table.checkout_branch("dev").await.unwrap();
    peer.tags().create("release", ("dev", 1)).await.unwrap();
    let err = branches.delete_if_matches("dev", &id).await.unwrap_err();
    assert!(matches!(err, Error::RefConflict { .. }));
    assert!(err.to_string().contains("release"));
    assert_eq!(
        table
            .checkout_version("release")
            .await
            .unwrap()
            .version_id(),
        1
    );
}

#[tokio::test]
async fn checked_branch_delete_rechecks_generation_and_children() {
    let table = branch_table().await;
    let branches = table.branches();
    let (old, _) = branches.inspect_deletion("dev").await.unwrap();
    branches.delete_if_matches("dev", &old).await.unwrap();
    assert!(matches!(
        branches.delete_if_matches("dev", &old).await,
        Err(Error::RefConflict { .. })
    ));
    publish_branch(&table, "dev").await;
    let (current, _) = branches.inspect_deletion("dev").await.unwrap();
    assert_ne!(old, current);
    let error = branches.delete_if_matches("dev", &old).await.unwrap_err();
    assert!(matches!(error, Error::RefConflict { .. }));
    assert!(error.to_string().contains("dev"), "{error}");
    assert_eq!(branches.get("dev").await.unwrap().identifier, current);

    branches.create("child", 1, Some("dev")).await.unwrap();
    let error = branches
        .delete_if_matches("dev", &current)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::RefConflict { .. }));
    assert!(error.to_string().contains("child"), "{error}");
    branches.delete("child", false).await.unwrap();
    branches
        .replace_metadata("dev", HashMap::from([("status".into(), "done".into())]))
        .await
        .unwrap();
    branches.delete_if_matches("dev", &current).await.unwrap();
}

#[tokio::test]
async fn checked_branch_delete_requires_a_stored_generation_only_for_the_target() {
    let table = branch_table().await;
    let branches = table.branches();
    let path = branch_contents_path(table.refs.base(), "dev");
    let mut legacy = serde_json::to_value(branches.get("dev").await.unwrap()).unwrap();
    legacy
        .as_object_mut()
        .unwrap()
        .remove("identifier")
        .unwrap();
    table
        .refs
        .storage
        .put(&path, &serde_json::to_vec(&legacy).unwrap())
        .await
        .unwrap();

    let (id, _) = branches.inspect_deletion("dev").await.unwrap();
    let err = branches.delete_if_matches("dev", &id).await.unwrap_err();
    assert!(matches!(err, Error::NotSupported { .. }), "{err}");
    assert!(err.to_string().contains("dev"), "{err}");

    let child = branches.create("child", 1, Some("dev")).await.unwrap();
    branches
        .delete_if_matches("child", &child.identifier)
        .await
        .unwrap();
    branches.delete("dev", false).await.unwrap();
}

#[tokio::test]
async fn inspection_checks_tags_even_when_a_child_blocks_deletion() {
    let table = branch_table().await;
    let branches = table.branches();
    branches.create("child", 1, Some("dev")).await.unwrap();
    let path = tag_path(table.refs.base(), "broken");
    table.refs.storage.put(&path, &[0xff]).await.unwrap();

    let err = branches.deletion_blockers("dev").await.unwrap_err();
    assert!(matches!(err, Error::CorruptFile { path: p, .. } if p == path.as_ref()));
    let err = branches.delete("dev", false).await.unwrap_err();
    assert!(matches!(err, Error::RefConflict { .. }));
    assert!(err.to_string().contains("child"));
}

#[tokio::test]
async fn nested_main_name_cannot_remove_tags_or_main() {
    let table = branch_table().await;
    publish_branch(&table, "main/experiment").await;
    table.tags().create("stable", 1).await.unwrap();
    table.tags().create("release", ("dev", 1)).await.unwrap();
    table
        .branches()
        .delete("main/experiment", false)
        .await
        .unwrap();
    for name in ["stable", "release"] {
        assert_eq!(table.checkout_version(name).await.unwrap().version_id(), 1);
    }
}

#[rstest::rstest]
#[case::sibling("experiment/old", "experiment/new")]
#[case::parent("a/data", "a")]
#[tokio::test]
async fn a_late_tagged_branch_survives_the_cleanup_snapshot(
    #[case] deleted: &str,
    #[case] late: &str,
) {
    let table = branch_table().await;
    let refs = &table.refs;
    publish_branch(&table, deleted).await;
    let mut intent = BranchIntent::acquire(refs, deleted, Operation::Delete)
        .await
        .unwrap();
    refs.storage
        .delete(&branch_contents_path(refs.base(), deleted))
        .await
        .unwrap();
    let snapshot = table.branches().list().await.unwrap();
    let remaining = snapshot.keys().map(String::as_str).collect_vec();

    // A parent can own the deleted legacy branch's entire directory.
    publish_branch(&table, late).await;
    let data = table
        .branch_location()
        .find_branch(Some(late))
        .unwrap()
        .path
        .join("data")
        .join("part.lance");
    refs.storage.put(&data, b"retained").await.unwrap();
    table.tags().create("release", (late, 1)).await.unwrap();
    let result = table
        .branches()
        .cleanup_branch_directories(deleted, &remaining, CleanupMode::Remove(&mut intent))
        .await;
    intent.finish(result).await.unwrap();
    assert_eq!(
        refs.storage.read_one_all(&data).await.unwrap().as_ref(),
        b"retained"
    );
    assert_eq!(
        table
            .checkout_version("release")
            .await
            .unwrap()
            .version_id(),
        1
    );
}

#[tokio::test]
async fn reject_target_from_previous_branch_generation() {
    let table = branch_table().await;
    let refs = &table.refs;
    let tags = refs.tags();
    let (contents, target) = tags
        .build_tag_content_by_ref(
            Selector::Explicit(("dev", 1).into()),
            None,
            None,
            HashMap::new(),
        )
        .await
        .unwrap();
    refs.branches().delete("dev", false).await.unwrap();
    tags.create("stable", 1).await.unwrap();
    let (_, update) = tags
        .read_for_update("stable", TagRead::ForMutation)
        .await
        .unwrap();
    let err = tags
        .publish("stable", &contents, Some(target.clone()), update)
        .await
        .unwrap_err();
    assert!(matches!(err, Error::RefConflict { .. }), "{err}");
    assert!(err.to_string().contains("dev"), "{err}");
    assert!(tags.get("stable").await.unwrap().branch.is_none());
    tags.delete("stable").await.unwrap();
    let replacement = refs.branches().create("dev", 1, None).await.unwrap();
    assert_ne!(replacement.identifier, target);
    let update = TagUpdate::Create(tag_path(refs.base(), "release"));
    assert!(matches!(
        tags.publish("release", &contents, Some(target), update)
            .await,
        Err(Error::RefConflict { .. })
    ));
    assert!(tags.list().await.unwrap().is_empty());
    refs.branches().delete("dev", false).await.unwrap();
}

#[tokio::test]
async fn interrupted_delete_blocks_only_its_branch_until_reconciled() {
    let table = branch_table().await;
    let refs = &table.refs;
    let mut intent = BranchIntent::acquire(refs, "dev", Operation::Delete)
        .await
        .unwrap();
    let directory = refs.base().clone().join(REFS_DIR).join("intents");
    let mut files = refs.storage.list(Some(&directory));
    let marker = files.try_next().await.unwrap().unwrap().location;
    assert!(files.try_next().await.unwrap().is_none());
    assert!(futures::poll!(Box::pin(intent.write(std::future::pending()))).is_pending());
    drop(intent);

    refs.tags().create("stable", 1).await.unwrap();
    refs.branches().create("other", 1, None).await.unwrap();
    let target = table.checkout_branch("dev").await.unwrap();
    for result in [
        refs.tags()
            .observe("stable")
            .await
            .unwrap()
            .publish(&target, HashMap::new())
            .await,
        refs.tags().create("release", ("dev", 1)).await,
        refs.branches().delete("dev", true).await,
        refs.branches()
            .replace_metadata("dev", HashMap::new())
            .await,
        refs.branches().create("dev", 1, None).await.map(|_| ()),
    ] {
        let err = result.unwrap_err();
        assert!(matches!(err, Error::RefConflict { .. }));
        assert!(err.to_string().contains(marker.as_ref()), "{err}");
    }

    // Only after quiescing all writers and confirming the outcome.
    refs.storage.delete(&marker).await.unwrap();
    refs.tags().create("release", ("dev", 1)).await.unwrap();
    refs.tags().create("alias", "release").await.unwrap();
    refs.tags().delete("release").await.unwrap();
    refs.tags().delete("alias").await.unwrap();
    refs.branches().delete("dev", false).await.unwrap();
}

#[tokio::test]
async fn publication_rechecks_the_stored_manifest() {
    let table = crate::test_util::test_commit_table(2, 2).await;
    let tags = table.tags();
    tags.create("stable", 1).await.unwrap();
    let release = tags.observe("stable").await.unwrap();
    let view = table.view().with_manifest_view(table.manifest.clone());
    assert!(matches!(
        tags.observe("stable")
            .await
            .unwrap()
            .publish(&view, HashMap::new())
            .await,
        Err(Error::InvalidInput { .. })
    ));

    // Replace the object without changing its path, branch or version.
    let mut changed = table.manifest.as_ref().clone();
    changed.timestamp_nanos += 1;
    crate::test_util::publish_manifest(&table.state.storage, table.refs.base(), &mut changed).await;
    let qa = HashMap::from([("qa".into(), "passed".into())]);
    assert!(matches!(
        release.publish(&table, qa).await,
        Err(Error::RefConflict { .. })
    ));
    assert!(tags.get("stable").await.unwrap().metadata.is_empty());
}

#[tokio::test]
async fn leftover_manifest_is_not_a_tag_target() {
    let table = branch_table().await;
    let refs = &table.refs;
    refs.storage
        .delete(&branch_contents_path(refs.base(), "dev"))
        .await
        .unwrap();
    assert!(matches!(
        refs.tags().create("release", ("dev", 1)).await,
        Err(Error::RefNotFound { .. })
    ));
    refs.branches().delete("dev", true).await.unwrap();
}

fn pause_request(
    refs: &Refs,
    pause: impl Fn(&str, &Path) -> bool + Send + Sync + 'static,
) -> (Refs, tokio::sync::oneshot::Receiver<()>, mpsc::Sender<()>) {
    let (ready, paused) = tokio::sync::oneshot::channel();
    let (resume, wait) = mpsc::channel();
    let barrier = Mutex::new(Some((ready, wait)));
    let mut policy = ProxyBackendPolicy::new();
    policy.set_before_policy(
        "pause_publication",
        Arc::new(move |method, path| {
            if pause(method, path)
                && let Some((ready, wait)) = barrier.lock().unwrap().take()
            {
                ready.send(()).unwrap();
                wait.recv_timeout(Duration::from_secs(5)).unwrap();
            }
            Ok(())
        }),
    );
    let mut store = refs.storage.as_ref().clone();
    let policy = Arc::new(Mutex::new(policy));
    store.apply_wrapper(&TestBackendWrapper::new(move |backend| {
        Arc::new(ProxyBackend::new(backend, policy.clone()))
    }));
    let peer = Refs::new(
        Arc::new(store),
        refs.commit_handler.clone(),
        refs.base_location.clone(),
    );
    (peer, paused, resume)
}

#[tokio::test]
async fn stale_branch_handle_cannot_publish_tags_on_replacement() {
    let table = branch_table().await;
    let stale = table.checkout_branch("dev").await.unwrap();
    table.tags().create("stable", 1).await.unwrap();
    let promotion = stale.tags().observe("stable").await.unwrap();
    let release = table.tags().observe("stable").await.unwrap();
    let missing = table.tags().observe("stable").await.unwrap();
    table.branches().delete("dev", false).await.unwrap();
    assert!(matches!(
        missing.publish(&stale, HashMap::new()).await,
        Err(Error::RefConflict { .. })
    ));
    for reference in [Ref::from(1), Ref::from(("dev", 1))] {
        let err = stale.tags().update("stable", reference).await.unwrap_err();
        assert!(matches!(err, Error::RefConflict { .. }), "{err}");
        assert!(err.to_string().contains("dev"), "{err}");
    }
    let err = stale.tags().update("stable", "unknown").await.unwrap_err();
    assert!(matches!(err, Error::RefNotFound { .. }), "{err}");
    assert!(err.to_string().contains("unknown"), "{err}");
    publish_branch(&table, "dev").await;
    assert!(matches!(
        stale.tags().create("release", 1).await,
        Err(Error::RefNotFound { .. })
    ));
    // The replacement has the same path, version and even the same manifest.
    assert!(matches!(
        release.publish(&stale, HashMap::new()).await,
        Err(Error::RefConflict { .. })
    ));
    let err = promotion.update(1).await.unwrap_err();
    assert!(matches!(err, Error::RefConflict { .. }), "{err}");
    assert!(err.to_string().contains("dev"), "{err}");
    assert!(table.tags().get("stable").await.unwrap().branch.is_none());
    assert!(table.tags().get("release").await.is_err());
    let fresh = table.checkout_branch("dev").await.unwrap();
    let qa = HashMap::from([("qa".into(), "passed".into())]);
    table
        .tags()
        .observe("stable")
        .await
        .unwrap()
        .publish(&fresh, qa.clone())
        .await
        .unwrap();
    let published = table.tags().get("stable").await.unwrap();
    assert_eq!(published.branch.as_deref(), Some("dev"));
    assert_eq!(published.metadata, qa);
    assert!(matches!(
        table.branches().delete("dev", false).await,
        Err(Error::RefConflict { .. })
    ));
    fresh.tags().create("release", 1).await.unwrap();
    assert_eq!(
        table.tags().get("release").await.unwrap().branch.as_deref(),
        Some("dev")
    );
}

#[tokio::test]
async fn rejected_clone_does_not_block_abandoning_the_reservation() {
    let table = branch_table().await;
    let reservation = table.reserve_branch("candidate", 1).await.unwrap();
    let destination = table
        .branch_location()
        .find_branch(Some("candidate"))
        .unwrap();
    let builder =
        crate::CommitBuilder::new(destination.uri.as_str()).with_timeout(Some(Duration::ZERO));
    let err = table
        .branches()
        .complete_reservation(&reservation, builder, None)
        .await
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(
        err.to_string().contains("timeout must be non-zero"),
        "{err}"
    );
    table.branches().delete("candidate", true).await.unwrap();
}

#[rstest]
#[case::changed_source(true)]
#[case::leftover_destination(false)]
#[tokio::test]
async fn reservation_rechecks_both_ends(#[case] change_source: bool) {
    let table = branch_table().await;
    let refs = &table.refs;
    table.tags().create("release", ("dev", 1)).await.unwrap();
    let dir = refs.base().clone().join(REFS_DIR).join("intents");
    let (peer, paused, resume) = pause_request(refs, move |method, path| {
        method == "put" && path.prefix_matches(&dir)
    });
    let mut client = table.clone();
    client.refs = peer;
    let handle = tokio::runtime::Handle::current();
    let first = tokio::task::spawn_blocking(move || {
        handle.block_on(client.reserve_branch("candidate", "release"))
    });
    paused.await.unwrap();
    if change_source {
        table.tags().update("release", 1).await.unwrap();
        table.branches().delete("dev", false).await.unwrap();
        publish_branch(&table, "dev").await;
    } else {
        publish_branch(&table, "candidate").await;
        let mut sibling = BranchIntent::acquire(refs, "candidate/nested", Operation::Publish)
            .await
            .unwrap();
        sibling
            .subtree("candidate/nested", Operation::Publish)
            .await
            .unwrap();
        assert!(matches!(
            table.branches().delete("candidate", false).await,
            Err(Error::RefConflict { .. })
        ));
        sibling.finish(Ok(())).await.unwrap();
    }
    resume.send(()).unwrap();
    let result = first.await.unwrap();
    assert!(
        matches!(result, Err(Error::RefConflict { .. })),
        "{result:?}"
    );
    assert!(table.branches().get("candidate").await.is_err());
    assert!(table.tags().create("old", ("candidate", 1)).await.is_err());
    if !change_source {
        table.branches().delete("candidate", true).await.unwrap();
    }
    let retry = table.reserve_branch("candidate", "release").await.unwrap();
    assert_eq!(retry.source_branch(), (!change_source).then_some("dev"));
}

#[rstest]
#[case::delete_before_create(true, false)]
#[case::create_before_delete(false, false)]
#[case::delete_before_promotion(true, true)]
#[case::promotion_before_delete(false, true)]
#[tokio::test]
async fn coordinate_branch_tags(#[case] delete_first: bool, #[case] promote: bool) {
    let table = branch_table().await;
    let refs = &table.refs;
    if promote {
        refs.tags().create("release", 1).await.unwrap();
    }
    let (operation, target) = if delete_first {
        ("delete", branch_contents_path(refs.base(), "dev"))
    } else {
        ("put", tag_path(refs.base(), "release"))
    };
    let (peer, paused, resume) = pause_request(refs, move |method, path| {
        method == operation && path == &target
    });
    let publish = async move |refs: &Refs| {
        if promote && delete_first {
            refs.tags()
                .observe("release")
                .await?
                .update(("dev", 1))
                .await
        } else if promote {
            // Wrapping the store disables generation support.
            refs.tags().update("release", ("dev", 1)).await
        } else {
            refs.tags().create("release", ("dev", 1)).await
        }
    };
    // The proxy callback is synchronous. Only the first handle runs on
    // the blocking pool so the competing request can always make progress.
    let handle = tokio::runtime::Handle::current();
    let publish_first = publish;
    let first = tokio::task::spawn_blocking(move || {
        handle.block_on(async {
            if delete_first {
                peer.branches().delete("dev", promote).await
            } else {
                publish_first(&peer).await
            }
        })
    });
    paused.await.unwrap();
    let child = if delete_first {
        Some(refs.branches().create("candidate", 1, Some("dev")).await)
    } else {
        None
    };
    let second = if delete_first {
        publish(refs).await
    } else {
        refs.branches().delete("dev", promote).await
    };
    resume.send(()).unwrap();
    first.await.unwrap().unwrap();
    if let Some(child) = child {
        assert!(matches!(child, Err(Error::RefConflict { .. })), "{child:?}");
    }
    assert!(
        matches!(second, Err(Error::RefConflict { .. })),
        "{second:?}"
    );
    let release = refs.tags().get("release").await;
    if delete_first {
        assert!(refs.branches().get("dev").await.is_err());
        if promote {
            assert!(release.unwrap().branch.is_none());
        } else {
            assert!(release.is_err());
        }
        assert!(publish(refs).await.is_err());
    } else {
        assert_eq!(release.unwrap().branch.as_deref(), Some("dev"));
        assert_eq!(
            table
                .checkout_version("release")
                .await
                .unwrap()
                .version_id(),
            1
        );
        assert!(matches!(
            refs.branches().delete("dev", false).await,
            Err(Error::RefConflict { .. })
        ));
        refs.tags().delete("release").await.unwrap();
        refs.branches().delete("dev", false).await.unwrap();
    }
}
