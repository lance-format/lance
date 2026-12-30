// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use tokio::sync::Semaphore;

#[test]
fn test_copy_phase_permits_round_up_and_check_both_pool_bounds() {
    let mib = REMAP_PERMIT_BYTES;
    let sizes = [Some(1); 3];
    let plan = UnchangedCopyPlan::try_new(sizes, mib + 1, 2 * mib, 2, 1).unwrap();
    assert_eq!(plan.permits, 2);
    assert!(UnchangedCopyPlan::try_new(sizes, mib + 1, mib, 2, 1).is_none());
    assert!(UnchangedCopyPlan::try_new(sizes, mib + 1, mib + 1, 1, 1).is_none());
    assert!(UnchangedCopyPlan::try_new([Some(1), None, Some(1)], mib, mib, 1, 1).is_none());
    assert!(UnchangedCopyPlan::try_new(sizes, usize::MAX, 2 * mib, 2, 1).is_none());
}

#[tokio::test]
async fn test_copy_phase_releases_old_reservations_and_cancels_waiter() -> Result<()> {
    let storage = Arc::new(Storage::memory());
    let source = LanceIndexStore::new(
        storage.clone(),
        Path::from("input"),
        Arc::new(LanceCache::no_cache()),
    );
    let destination = LanceIndexStore::new(
        storage.clone(),
        Path::from("output"),
        Arc::new(LanceCache::no_cache()),
    );
    let paths = [posting_file_path(0), token_file_path(0), doc_file_path(0)];
    for path in &paths {
        storage
            .put(&Path::from("input").join(path.as_str()), b"data")
            .await?;
    }
    let budget = Semaphore::new(4);
    let first_old = budget.acquire_many(2).await.unwrap();
    let second_old = budget.acquire_many(2).await.unwrap();
    let pool = 4 * REMAP_PERMIT_BYTES;
    let cancelled = AtomicBool::new(false);
    let plan =
        || UnchangedCopyPlan::try_new([Some(4); 3], 3 * REMAP_PERMIT_BYTES, pool, 4, 2).unwrap();
    let mut first = Box::pin(async {
        drop(first_old);
        plan()
            .copy(0, &source, &destination, &budget, &cancelled, pool)
            .await
    });
    let mut second = Box::pin(async {
        drop(second_old);
        plan()
            .copy(0, &source, &destination, &budget, &cancelled, pool)
            .await
    });

    assert!(futures::poll!(first.as_mut()).is_pending());
    assert!(futures::poll!(second.as_mut()).is_pending());
    assert!(destination.list_files_with_sizes().await?.is_empty());
    drop(second);

    let copied = tokio::time::timeout(std::time::Duration::from_secs(5), first)
        .await
        .expect("released old reservations allow the first queued copy to finish")?;
    assert_eq!(copied.len(), 3);
    assert_eq!(budget.available_permits(), 4);
    for path in paths {
        let copied = storage
            .read_one_all(&Path::from("output").join(path.as_str()))
            .await?;
        assert_eq!(copied.as_ref(), b"data");
    }
    Ok(())
}

#[tokio::test]
async fn test_copy_phase_malformed_size_does_not_publish_or_leak_permits() -> Result<()> {
    let storage = Arc::new(Storage::memory());
    let source = LanceIndexStore::new(
        storage.clone(),
        Path::from("input"),
        Arc::new(LanceCache::no_cache()),
    );
    let destination = LanceIndexStore::new(
        storage.clone(),
        Path::from("output"),
        Arc::new(LanceCache::no_cache()),
    );
    for path in [posting_file_path(0), token_file_path(0), doc_file_path(0)] {
        storage
            .put(&Path::from("input").join(path.as_str()), b"data")
            .await?;
    }
    let pool = 4 * REMAP_PERMIT_BYTES;
    let budget = Semaphore::new(4);
    let plan = UnchangedCopyPlan::try_new(
        [Some(4), Some(4), Some(5)],
        3 * REMAP_PERMIT_BYTES,
        pool,
        4,
        2,
    )
    .unwrap();
    let error = plan
        .copy(
            0,
            &source,
            &destination,
            &budget,
            &AtomicBool::new(false),
            pool,
        )
        .await
        .expect_err("copy must recheck the admitted source size");
    assert!(
        error
            .to_string()
            .contains("admitted copy source size changed")
    );
    assert_eq!(budget.available_permits(), 4);
    let files = destination.list_files_with_sizes().await?;
    assert!(files.iter().any(|file| file.path == posting_file_path(0)));
    assert!(
        !files
            .iter()
            .any(|file| file.path == METADATA_FILE || file.path == doc_file_path(0))
    );
    Ok(())
}
