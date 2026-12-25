// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! GooseFS integration tests via OpenDAL.
//!
//! Covers Stage 2 (OpenDAL direct), Stage 3 (Lance Storage I/O),
//! and diagnostic tests (OpenDAL via lance-io Storage).
//!
//! Run:
//!   cargo test -p lance-io --features "goosefs goosefs-test" --test goosefs_integration -- --ignored --nocapture --test-threads=1
#![cfg(feature = "goosefs-test")]
#![allow(clippy::print_stderr)]

use std::collections::HashMap;
use std::sync::Arc;

use futures::TryStreamExt;
use lance_io::storage::{Error as StorageError, Path, Storage, StorageParams, StorageRegistry};
use opendal::{Operator, services::GooseFs};

fn get_operator() -> Operator {
    let addr = std::env::var("GOOSEFS_MASTER_ADDR").unwrap_or("127.0.0.1:9200".into());
    let auth_type = std::env::var("GOOSEFS_AUTH_TYPE").unwrap_or("simple".into());
    let mut cfg = HashMap::new();
    cfg.insert("master_addr".to_string(), addr);
    cfg.insert("root".to_string(), "/lance-test/opendal".to_string());
    cfg.insert("auth_type".to_string(), auth_type);
    Operator::from_iter::<GooseFs>(cfg).unwrap()
}

// ============================================================
// Stage 2: OpenDAL GooseFs Service tests
// ============================================================

#[ignore = "Requires GooseFS cluster"]
#[tokio::test]
async fn test_opendal_write_read() {
    let op = get_operator();
    // Cleanup any leftover from previous runs
    let _ = op.delete("hello.txt").await;
    op.write("hello.txt", "Hello from OpenDAL").await.unwrap();
    let data = op.read("hello.txt").await.unwrap();
    assert_eq!(data.to_vec(), b"Hello from OpenDAL");
    op.delete("hello.txt").await.unwrap();
}

#[ignore = "Requires GooseFS cluster"]
#[tokio::test]
async fn test_opendal_list() {
    let op = get_operator();
    // Write files directly (GooseFS may have h2 issues with newly-created subdirs)
    let _ = op.delete("list_a.txt").await;
    let _ = op.delete("list_b.txt").await;
    op.write("list_a.txt", "aaa").await.unwrap();
    op.write("list_b.txt", "bbb").await.unwrap();
    let entries: Vec<_> = op.list("/").await.unwrap();
    let names: Vec<String> = entries.iter().map(|e| e.name().to_string()).collect();
    eprintln!("Listed entries: {:?}", names);
    assert!(
        entries.len() >= 2,
        "Expected at least 2 entries, got {}",
        entries.len()
    );
    op.delete("list_a.txt").await.unwrap();
    op.delete("list_b.txt").await.unwrap();
}

#[ignore = "Requires GooseFS cluster"]
#[tokio::test]
async fn test_opendal_stat() {
    let op = get_operator();
    // Cleanup leftover from previous runs
    let _ = op.delete("stat_test.txt").await;
    op.write("stat_test.txt", "12345").await.unwrap();
    let meta = op.stat("stat_test.txt").await.unwrap();
    assert_eq!(meta.content_length(), 5);
    op.delete("stat_test.txt").await.unwrap();
}

// ============================================================
// Stage 3: Lance Storage I/O tests
// ============================================================

async fn get_lance_store() -> Arc<Storage> {
    let addr = std::env::var("GOOSEFS_MASTER_ADDR").unwrap_or("127.0.0.1:9200".into());
    let uri = format!("goosefs://{}/lance-test/lance-io", addr);
    Storage::from_uri(&uri).await.unwrap().0
}

#[ignore = "Requires GooseFS cluster"]
#[tokio::test]
async fn test_lance_storage_put_get() {
    let store = get_lance_store().await;
    let path = Path::from("test_put_get.bin");

    // Cleanup
    let _ = store.delete(&path).await;

    // Write
    store
        .put_if_absent(&path, "lance-goosefs-test".into())
        .await
        .unwrap();

    assert!(matches!(
        store.put_payload(&path, "overwrite".into()).await,
        Err(StorageError::NotSupported { .. })
    ));

    // The rejected overwrite must leave the existing object readable.
    let result = store.read_object(&path).await.unwrap();
    let bytes = result.bytes().await.unwrap();
    assert_eq!(&bytes[..], b"lance-goosefs-test");

    // Cleanup
    store.delete(&path).await.unwrap();
}

#[ignore = "Requires GooseFS cluster"]
#[tokio::test]
async fn test_lance_storage_list() {
    let store = get_lance_store().await;

    let file_a = Path::from("list_a.bin");
    let file_b = Path::from("list_b.bin");

    // Cleanup leftovers
    let _ = store.delete(&file_a).await;
    let _ = store.delete(&file_b).await;

    store.put_if_absent(&file_a, "aaa".into()).await.unwrap();
    store.put_if_absent(&file_b, "bbb".into()).await.unwrap();

    let entries: Vec<_> = store.list(None).try_collect().await.unwrap();
    eprintln!("Listed {} entries", entries.len());
    assert!(
        entries.len() >= 2,
        "Expected at least 2 entries, got {}",
        entries.len()
    );

    store.delete(&file_a).await.unwrap();
    store.delete(&file_b).await.unwrap();
}

#[ignore = "Requires GooseFS cluster"]
#[tokio::test]
async fn test_lance_storage_large_file() {
    let store = get_lance_store().await;
    let path = Path::from("large_file.bin");
    let _ = store.delete(&path).await;

    // Write 5MB file
    let data = vec![42u8; 5 * 1024 * 1024];
    store.put_if_absent(&path, data.into()).await.unwrap();

    let result = store.read_object(&path).await.unwrap();
    let bytes = result.bytes().await.unwrap();
    assert_eq!(bytes.len(), 5 * 1024 * 1024);
    assert_eq!(&bytes[..10], &[42u8; 10]);

    store.delete(&path).await.unwrap();
}

// ============================================================
// Diagnostic: lance-io Storage advanced write modes
// ============================================================

#[tokio::test]
#[ignore = "Requires GooseFS cluster"]
async fn test_diag_lance_io_write_modes() {
    let addr = std::env::var("GOOSEFS_MASTER_ADDR").unwrap_or_else(|_| "127.0.0.1:9200".into());
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis();
    let root = format!("goosefs://{}/lance-test/lance_io_direct_{}", addr, ts);

    eprintln!("[DIAG] Creating Storage at: {}", root);

    let params = StorageParams::default();
    let registry = Arc::new(StorageRegistry::default());
    let (storage, _path) = Storage::from_uri_and_params(registry, &root, &params)
        .await
        .expect("Failed to create Storage");

    // Best-effort cleanup of leftover test files. OpenDAL maps
    // relative paths to the GooseFS root, so prior runs leave files at /
    // even when the Storage URI uses a per-run subdirectory. The
    // concurrent exactly-one-winner race now lives in its own
    // `test_diag_concurrent_put_create_exactly_one_winner` test, which
    // uses a per-run filename so it does not share state with this test.
    for name in [
        "test_file.txt",
        "test_create.txt",
        "_tmp_rename.txt",
        "renamed.txt",
    ] {
        let p = Path::parse(name).unwrap();
        let _ = storage.delete(&p).await;
    }

    // GooseFS can publish a new file atomically, but overwrite removes
    // the existing destination before renaming the staged file.
    let test_path = Path::parse("test_file.txt").unwrap();
    let test_data = bytes::Bytes::from("Hello from lance-io Storage!");

    eprintln!(
        "[DIAG] Writing test_file.txt ({} bytes)...",
        test_data.len()
    );
    match storage
        .put_if_absent(&test_path, test_data.clone().into())
        .await
    {
        Ok(_) => eprintln!("[DIAG] Write succeeded! ✅"),
        Err(e) => {
            eprintln!("[DIAG] Write FAILED: {:?}", e);
            eprintln!("[DIAG] Error source: {:?}", std::error::Error::source(&e));
            return;
        }
    }

    eprintln!("[DIAG] Reading test_file.txt...");
    match storage.read_object(&test_path).await {
        Ok(result) => {
            let bytes = result.bytes().await.unwrap();
            let content = String::from_utf8_lossy(&bytes);
            eprintln!("[DIAG] Read content: '{}' ({} bytes)", content, bytes.len());
            assert_eq!(bytes, test_data);
        }
        Err(e) => eprintln!("[DIAG] Read FAILED: {:?}", e),
    }

    // PutMode::Create (if_not_exists) — required by
    // ConditionalPutCommitHandler for concurrent-safe manifest commits.
    let create_path = Path::parse("test_create.txt").unwrap();
    eprintln!("[DIAG] Writing with PutMode::Create (if_not_exists)...");
    storage
        .put_if_absent(&create_path, "conditional write!".into())
        .await
        .expect("PutMode::Create should succeed for a new path");
    eprintln!("[DIAG] PutMode::Create succeeded! ✅");

    eprintln!("[DIAG] Second PutMode::Create on same path (expect AlreadyExists)...");
    let conflict = storage
        .put_if_absent(&create_path, "should not overwrite".into())
        .await;
    assert!(
        matches!(
            conflict,
            Err(StorageError::AlreadyExists { .. }) | Err(StorageError::Precondition { .. })
        ),
        "second PutMode::Create must fail with AlreadyExists/Precondition, got: {conflict:?}"
    );
    eprintln!("[DIAG] PutMode::Create conflict correctly rejected! ✅");

    // Test 3: rename_if_not_exists
    eprintln!("[DIAG] Testing rename_if_not_exists...");
    let tmp_path = Path::parse("_tmp_rename.txt").unwrap();
    let dest_path = Path::parse("renamed.txt").unwrap();
    match storage.put_if_absent(&tmp_path, "rename me!".into()).await {
        Ok(_) => {
            eprintln!("[DIAG] Tmp file written ✅");
            match storage.rename_if_not_exists(&tmp_path, &dest_path).await {
                Ok(_) => eprintln!("[DIAG] rename_if_not_exists succeeded! ✅"),
                Err(e) => eprintln!("[DIAG] rename_if_not_exists FAILED: {:?}", e),
            }
        }
        Err(e) => eprintln!("[DIAG] Tmp file write FAILED: {:?}", e),
    }

    eprintln!("[DIAG] lance-io direct write test complete ✅");
}

/// Concurrency regression: two `PutMode::Create` writers racing on the
/// same fresh path must produce exactly one winner, and the stored bytes
/// must match the winner's payload byte-for-byte. This is the property
/// that makes `ConditionalPutCommitHandler` safe under concurrent
/// manifest commits: every writer either commits its manifest or observes
/// the loser's precondition failure and retries against a fresh version.
///
/// Split out of `test_diag_lance_io_write_modes` so the race assertions
/// cannot be silently skipped — the basic-write `return` on error in the
/// diagnostic test no longer covers the race, and the race is now a
/// first-class ignored test with its own setup/teardown invariants:
///
/// 1. **Per-run path.** The race filename embeds a nanosecond timestamp so
///    concurrent or back-to-back runs in the same process never share
///    state. OpenDAL maps the relative filename to the
///    GooseFS root regardless of the Storage URI path, so a
///    per-run URI subdirectory would not isolate runs on its own.
/// 2. **Explicit pre-cleanup.** A leftover from a prior crashed run is
///    expected (`NotFound` is the only accepted pre-cleanup error); any
///    other error fails the test rather than being silently ignored.
/// 3. **Strict setup.** Every setup step uses `expect` so a transient
///    `Storage` construction or filename-parse error is surfaced
///    rather than logged and skipped.
/// 4. **Post-cleanup.** The winning path is removed on success; cleanup
///    must report `Ok`.
///
/// Requires a live GooseFS cluster.
#[tokio::test]
#[ignore = "Requires GooseFS cluster"]
async fn test_diag_concurrent_put_create_exactly_one_winner() {
    let addr = std::env::var("GOOSEFS_MASTER_ADDR").unwrap_or_else(|_| "127.0.0.1:9200".into());
    // Nanosecond timestamp gives effectively unique filenames even for
    // back-to-back runs in the same process. The race path is *not* put
    // under the per-run URI subdirectory because OpenDAL
    // ignores the URL path when resolving relative keys.
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let race_filename = format!("test_create_race_{}.txt", ts);
    let root = format!("goosefs://{}/lance-test", addr);
    eprintln!(
        "[DIAG] Creating Storage at: {} (race path: {})",
        root, race_filename
    );

    let params = StorageParams::default();
    let registry = Arc::new(StorageRegistry::default());
    let (storage, _path) = Storage::from_uri_and_params(registry.clone(), &root, &params)
        .await
        .expect("Failed to create Storage");

    let race_path = Path::parse(&race_filename).unwrap();

    // Pre-flight cleanup: the race path is per-run, so a leftover can
    // only come from a prior run that crashed before its post-cleanup
    // completed. `Ok` and `NotFound` are both expected; any other error
    // is a setup failure that would otherwise silently skip the race.
    match storage.delete(&race_path).await {
        Ok(_) => {}
        Err(StorageError::NotFound { .. }) => {}
        Err(e) => panic!("pre-cleanup of race path {race_filename} failed: {e:?}"),
    }

    let store_a = storage.clone();
    let store_b = storage.clone();
    let path_a = race_path.clone();
    let path_b = race_path.clone();
    let payload_a = bytes::Bytes::from("writer-A");
    let payload_b = bytes::Bytes::from("writer-B");

    eprintln!("[DIAG] Launching two concurrent PutMode::Create on fresh path...");
    let fut_a = tokio::spawn(async move {
        store_a
            .put_if_absent(&path_a, payload_a.clone().into())
            .await
            .map(|_| payload_a)
    });
    let fut_b = tokio::spawn(async move {
        store_b
            .put_if_absent(&path_b, payload_b.clone().into())
            .await
            .map(|_| payload_b)
    });
    let (res_a, res_b) = tokio::join!(fut_a, fut_b);
    let res_a = res_a.expect("writer A join");
    let res_b = res_b.expect("writer B join");

    let (expected, conflict) = match (res_a, res_b) {
        (Ok(payload), Err(error)) | (Err(error), Ok(payload)) => (payload, error),
        (Ok(_), Ok(_)) => panic!("both writers succeeded on the same fresh path"),
        (Err(a), Err(b)) => panic!("both writers failed: a={a:?} b={b:?}"),
    };
    assert!(
        matches!(
            conflict,
            StorageError::AlreadyExists { .. } | StorageError::Precondition { .. }
        ),
        "loser must report AlreadyExists/Precondition, got: {conflict:?}"
    );

    // Read back — stored bytes must match the winner's payload exactly.
    let stored = storage
        .read_object(&race_path)
        .await
        .expect("get winning payload")
        .bytes()
        .await
        .expect("read winning payload");
    assert_eq!(
        stored, expected,
        "stored bytes must match the winner's payload"
    );
    eprintln!(
        "[DIAG] concurrent exactly-one-winner ok ✅ stored={} bytes",
        stored.len()
    );

    // Post-flight cleanup: must succeed. `NotFound` after a winning write
    // would mean the file never actually persisted, contradicting the
    // assertion above, so we surface it as a failure rather than masking
    // a real regression.
    match storage.delete(&race_path).await {
        Ok(_) => {}
        Err(StorageError::NotFound { .. }) => {
            panic!(
                "post-cleanup of race path {race_filename} reported NotFound after a winning write"
            )
        }
        Err(e) => panic!("post-cleanup of race path {race_filename} failed: {e:?}"),
    }
}
