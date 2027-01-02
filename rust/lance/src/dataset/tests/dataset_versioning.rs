// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{HashMap, HashSet};
#[cfg(any(target_os = "linux", target_os = "macos"))]
use std::os::fd::AsRawFd;
use std::process::Command;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering},
};
use std::time::Duration;
use std::vec;

use crate::Dataset;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::cleanup::CleanupPolicyBuilder;
use crate::dataset::transaction::{Operation, Transaction};
use crate::dataset::{
    AutoCleanupParams, DatasetRuntimeConfig, MergeInsertBuilder, NewColumnTransform,
    TransactionReadSource, UpdateBuilder, WhenNotMatched,
};
use crate::datatypes::Schema;
use crate::io::commit::load_and_sort_new_transactions;
#[cfg(feature = "aws")]
use crate::session::Session;
use crate::session::caches::ManifestTransactionKey;
use lance_table::io::commit::{
    CommitError, CommitHandler, ManifestLocation, ManifestNamingScheme, ManifestWriter,
};

use crate::dataset::write::{CommitBuilder, WriteMode, WriteParams};
use arrow_array::RecordBatch;
use arrow_array::RecordBatchReader;
use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_array::{Int8DictionaryArray, StringArray};
use arrow_array::{RecordBatchIterator, UInt32Array, types::Int32Type};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use chrono::{DateTime, Utc};
use lance_core::utils::tempfile::{TempDir, TempStdDir, TempStrDir};
use lance_datagen::{BatchCount, RowCount, array, gen_batch};
use lance_file::version::LanceFileVersion;
use lance_io::local::to_local_path;
use lance_io::storage::{Storage, StorageParams, StorageProvider};
use lance_io::utils::testing::{
    ProxyBackend, ProxyBackendPolicy, TestBackendWrapper, TestStorageProvider,
};
use lance_table::feature_flags::FLAG_STABLE_ROW_IDS;
use lance_table::format::{DETACHED_VERSION_MASK, is_detached_version};
use lance_table::io::commit::write_manifest_file_to_path;
use mock_instant::thread_local::MockClock;
use tokio::sync::{Barrier, Notify};

use crate::dataset::refs::{
    Ref, Refs, base_branches_contents_path, branch_contents_path, tag_path,
};
use crate::dataset::version_retention::ProtectedVersions;
use crate::utils::test::{AmbiguousCommitHandler, AmbiguousFailure, copy_test_data_to_tmp};
use futures::StreamExt as _;
use futures::TryStreamExt;
use futures::stream::BoxStream;
use lance_core::Error;
use lance_io::storage::{
    self, CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, Path,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, StorageBackend,
};
use prost::Message;
use rstest::rstest;
use std::cmp::Ordering;
use url::Url;

fn assert_all_manifests_use_scheme(test_dir: &TempStdDir, scheme: ManifestNamingScheme) {
    let entries_names = test_dir
        .join("_versions")
        .read_dir()
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        // Ignore the version hint and the persistent local publication lock.
        .filter(|name| !name.starts_with("latest_version_hint") && name != ".lancedb_v1.lock")
        .collect::<Vec<_>>();
    assert!(
        !entries_names.is_empty()
            && entries_names
                .iter()
                .all(|name| ManifestNamingScheme::detect_scheme(name) == Some(scheme)),
        "Entries: {:?}",
        entries_names
    );
}

#[tokio::test]
async fn deep_clone_with_resume_matches_a_normal_clone() {
    let root = TempStdDir::default();
    let source_path = root.join("source");
    let target_path = root.join("resume");
    let clean_path = root.join("clean");
    let batch = gen_batch()
        .col("n", array::step::<Int32Type>())
        .into_batch_rows(RowCount::from(16))
        .unwrap();
    let reader = || RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    let mut source = Dataset::write(reader(), source_path.to_str().unwrap(), None)
        .await
        .unwrap();
    let version = source.version_id();
    let resumed = source
        .deep_clone_with_resume(target_path.to_str().unwrap(), version, None, true)
        .await
        .unwrap();
    let clean = source
        .deep_clone(clean_path.to_str().unwrap(), version, None)
        .await
        .unwrap();
    let resumed_batch = resumed.scan().try_into_batch().await.unwrap();
    let clean_batch = clean.scan().try_into_batch().await.unwrap();
    assert_eq!(resumed_batch, clean_batch);
    assert_eq!(resumed_batch, batch);
    assert!(
        source
            .deep_clone_with_resume(target_path.to_str().unwrap(), version, None, true)
            .await
            .is_err()
    );
    assert!(
        !target_path
            .join("_versions/.tmp-lance-clone/resume-v1")
            .exists()
    );
}

#[cfg(unix)]
#[tokio::test]
async fn resumable_dataset_clone_worker() {
    let Some(root) = std::env::var_os("LANCE_RESUMABLE_DATASET_TEST_ROOT") else {
        return;
    };
    let root = std::path::PathBuf::from(root);
    let mut source = Dataset::open(root.join("source").to_str().unwrap())
        .await
        .unwrap();
    let version = source.version_id();
    source
        .deep_clone_with_resume(root.join("resume").to_str().unwrap(), version, None, true)
        .await
        .unwrap();
}

#[cfg(unix)]
#[tokio::test]
async fn interrupted_dataset_clone_resumes_without_recopying() {
    use std::os::unix::fs::MetadataExt;

    let root = TempStdDir::default();
    let source_path = root.join("source");
    let destination = root.join("resume");
    let clean_path = root.join("clean");
    let marker = root.join("first-file-complete");
    let batch = gen_batch()
        .col("n", array::step::<Int32Type>())
        .into_batch_rows(RowCount::from(16))
        .unwrap();
    let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    let mut source = Dataset::write(
        reader,
        source_path.to_str().unwrap(),
        Some(WriteParams {
            max_rows_per_file: 4,
            max_rows_per_group: 4,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert!(std::fs::read_dir(source_path.join("data")).unwrap().count() > 1);
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "dataset::tests::dataset_versioning::resumable_dataset_clone_worker",
        ])
        .env(
            "LANCE_RESUMABLE_DATASET_TEST_ROOT",
            source_path.parent().unwrap(),
        )
        .env("LANCE_RESUMABLE_DATASET_TEST_MARKER", &marker)
        .spawn()
        .unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    let copied = loop {
        if let Ok(path) = std::fs::read_to_string(&marker)
            && !path.is_empty()
            && destination.join(&path).is_file()
        {
            break Some(destination.join(path));
        }
        if let Some(status) = child.try_wait().unwrap() {
            panic!("worker exited before its checkpoint: {status}");
        }
        if std::time::Instant::now() >= deadline {
            break None;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    };
    child.kill().unwrap();
    assert!(!child.wait().unwrap().success());
    let copied = copied.expect("worker did not finish its first file");
    let original_inode = std::fs::metadata(&copied).unwrap().ino();
    assert!(Dataset::open(destination.to_str().unwrap()).await.is_err());
    assert_eq!(
        std::fs::read_dir(destination.join("data")).unwrap().count(),
        1
    );

    let version = source.version_id();
    let resumed = source
        .deep_clone_with_resume(destination.to_str().unwrap(), version, None, true)
        .await
        .unwrap();
    let clean = source
        .deep_clone(clean_path.to_str().unwrap(), version, None)
        .await
        .unwrap();
    assert_eq!(std::fs::metadata(copied).unwrap().ino(), original_inode);
    assert_eq!(
        std::fs::read_dir(destination.join("data")).unwrap().count(),
        std::fs::read_dir(clean_path.join("data")).unwrap().count(),
    );
    assert_eq!(
        resumed.scan().try_into_batch().await.unwrap(),
        clean.scan().try_into_batch().await.unwrap(),
    );
}

#[cfg(target_os = "linux")]
const INITIAL_CLONE_BARRIER: &str = "LANCE_INITIAL_CLONE_TEST_BARRIER";

#[cfg(target_os = "linux")]
fn contains_os_error(error: &(dyn std::error::Error + 'static), errno: i32) -> bool {
    let mut cause = Some(error);
    while let Some(error) = cause {
        if error
            .downcast_ref::<std::io::Error>()
            .is_some_and(|error| error.raw_os_error() == Some(errno))
        {
            return true;
        }
        cause = error.source();
    }
    false
}

#[cfg(target_os = "linux")]
async fn wait_for_clone_file(path: &std::path::Path) {
    tokio::time::timeout(Duration::from_secs(20), async {
        while !path.exists() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("Timed out waiting for {}", path.display()));
}

#[cfg(target_os = "linux")]
pub(in crate::dataset) async fn pause_initial_deep_clone() {
    if let Some(path) = std::env::var_os(INITIAL_CLONE_BARRIER) {
        let path = std::path::PathBuf::from(path);
        std::fs::write(path.join("ready"), []).unwrap();
        wait_for_clone_file(&path.join("release")).await;
    }
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn initial_mount_inspection_error_worker() {
    use lance_table::io::commit::{
        ConditionalPutCommitHandler, InitialManifestPublication, write_manifest_file_to_path,
    };
    use std::fs::File;

    static FDS: Mutex<Vec<File>> = Mutex::new(Vec::new());

    let Ok(uri) = std::env::var("LANCE_INITIAL_MOUNT_TEST_TARGET") else {
        return;
    };
    let winner = Dataset::open(&uri).await.unwrap();
    let mut manifest = winner.manifest.as_ref().clone();
    let mut publication = InitialManifestPublication::Unverified;
    let error = ConditionalPutCommitHandler
        .commit_new_history(
            &mut manifest,
            None,
            &winner.table_state.base,
            &winner.table_state.storage,
            |store, manifest, indices, path, transaction| {
                Box::pin(async move {
                    let result =
                        write_manifest_file_to_path(store, manifest, indices, path, transaction)
                            .await?;
                    let mut nofile = libc::rlimit {
                        rlim_cur: 256,
                        rlim_max: 256,
                    };
                    // SAFETY: The limit only affects the isolated test process.
                    unsafe {
                        assert_eq!(libc::getrlimit(libc::RLIMIT_NOFILE, &mut nofile), 0);
                        nofile.rlim_cur = std::cmp::min(nofile.rlim_cur, 256);
                        assert_eq!(libc::setrlimit(libc::RLIMIT_NOFILE, &nofile), 0);
                    }
                    let mut fds = FDS.lock().unwrap();
                    loop {
                        match File::open("/dev/null") {
                            Ok(file) => fds.push(file),
                            Err(error) => {
                                assert_eq!(error.raw_os_error(), Some(libc::EMFILE));
                                break;
                            }
                        }
                    }
                    // The staged file can open. Opening mountinfo after it cannot.
                    drop(fds.pop().unwrap());
                    Ok(result)
                })
            },
            ManifestNamingScheme::V2,
            None,
            "mount-inspection-fault",
            0,
            &mut publication,
            None,
        )
        .await
        .unwrap_err();
    FDS.lock().unwrap().clear();
    let CommitError::OtherError(error) = error else {
        panic!("Unexpected commit result: {error:?}");
    };
    assert!(contains_os_error(&error, libc::EMFILE), "{error:?}");
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn initial_mount_inspection_error_does_not_publish_alternate_manifest() {
    let target = TempStdDir::default();
    let uri = target.to_str().unwrap();
    let batch = gen_batch()
        .col("key", array::step::<Int32Type>())
        .into_batch_rows(RowCount::from(32))
        .unwrap();
    Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        uri,
        Some(WriteParams {
            enable_v2_manifest_paths: false,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "dataset::tests::dataset_versioning::initial_mount_inspection_error_worker",
            "--nocapture",
        ])
        .env("LANCE_INITIAL_MOUNT_TEST_TARGET", uri)
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert_all_manifests_use_scheme(&target, ManifestNamingScheme::V1);
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), 1);
    let manifests = DatasetBuilder::from_uri(uri)
        .list_manifest_locations()
        .await
        .unwrap();
    assert_eq!(manifests.len(), 1);
    assert_eq!(reopened.scan().try_into_batch().await.unwrap(), batch);
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn initial_deep_clone_limited_worker() {
    extern "C" fn stop_copy(_: libc::c_int) {
        // SAFETY: raise is async-signal-safe and SIGSTOP pauses this worker.
        unsafe { libc::raise(libc::SIGSTOP) };
    }

    let Ok(source_uri) = std::env::var("LANCE_INITIAL_CLONE_TEST_SOURCE") else {
        return;
    };
    let target_uri = std::env::var("LANCE_INITIAL_CLONE_TEST_TARGET").unwrap();
    let mut source = Dataset::open(&source_uri).await.unwrap();
    let limit = libc::rlimit {
        rlim_cur: 4096,
        rlim_max: 4096,
    };
    let handler = if std::env::var_os("LANCE_INITIAL_CLONE_TEST_KILL").is_some() {
        stop_copy as *const () as libc::sighandler_t
    } else {
        libc::SIG_IGN
    };
    // SAFETY: The signal disposition and file-size limit affect only this
    // subprocess. The limit pointer is valid through the system call.
    unsafe {
        assert_ne!(libc::signal(libc::SIGXFSZ, handler), libc::SIG_ERR);
        assert_eq!(libc::setrlimit(libc::RLIMIT_FSIZE, &limit), 0);
    }
    let error = source.deep_clone(&target_uri, 2, None).await.unwrap_err();
    if std::env::var_os("LANCE_INITIAL_CLONE_TEST_LOSER").is_some() {
        assert!(
            matches!(error, Error::DatasetAlreadyExists { .. }),
            "{error:?}"
        );
    } else {
        assert!(contains_os_error(&error, libc::EFBIG), "{error:?}");
        if std::env::var_os("LANCE_INITIAL_CLONE_TEST_MANAGED").is_some() {
            assert!(error.to_string().contains("/_blobs/"), "{error:?}");
        }
    }
}

#[cfg(target_os = "linux")]
async fn wait_for_stopped_copy(child: &std::process::Child) {
    tokio::time::timeout(Duration::from_secs(20), async {
        loop {
            let mut status = 0;
            // SAFETY: `status` is writable and the child PID belongs to our live process.
            let result = unsafe {
                libc::waitpid(
                    child.id() as i32,
                    &mut status,
                    libc::WNOHANG | libc::WUNTRACED,
                )
            };
            match result {
                0 => tokio::time::sleep(Duration::from_millis(5)).await,
                result if result > 0 => {
                    assert!(
                        libc::WIFSTOPPED(status),
                        "worker exited before stopping: {status}"
                    );
                    break;
                }
                _ => panic!(
                    "failed to wait for worker: {}",
                    std::io::Error::last_os_error()
                ),
            }
        }
    })
    .await
    .expect("timed out waiting for worker to stop while copying");
}

#[cfg(target_os = "linux")]
#[rstest]
#[case::winner_before_limited_copy(true, false, false)]
#[case::retry_after_limited_copy(false, false, false)]
#[case::winner_before_limited_managed_copy(true, true, false)]
#[case::retry_after_limited_managed_copy(false, true, false)]
#[case::retry_after_killed_copy(false, false, true)]
#[case::retry_after_killed_managed_copy(false, true, true)]
#[tokio::test]
async fn initial_deep_clone_keeps_winner_files(
    #[case] winner_first: bool,
    #[case] managed: bool,
    #[case] kill: bool,
) {
    use crate::blob::{BlobArrayBuilder, blob_field};
    use crate::dataset::blob::test_util::managed_blob_schema;
    use lance_datagen::ByteCount;

    let root = TempStdDir::default();
    let source = root.join("source.lance");
    let target = root.join("target alias.lance");
    let target_alias = Url::from_directory_path(&target).unwrap();
    let source_uri = source.to_str().unwrap();
    let target_uri = target.to_str().unwrap();
    // The devbox can rerun this matrix with destination data on tmpfs.
    let _data_mount = std::env::var_os("LANCE_INITIAL_CLONE_TEST_DATA_MOUNT").map(|mount| {
        let data_mount = tempfile::tempdir_in(mount).unwrap();
        std::fs::create_dir_all(&target).unwrap();
        let directory = if managed { "_blobs" } else { "data" };
        std::os::unix::fs::symlink(data_mount.path(), target.join(directory)).unwrap();
        data_mount
    });
    let payload = vec![42; 256 * 1024];
    let batch = if managed {
        let mut blobs = BlobArrayBuilder::new(1);
        blobs.push_bytes(&payload).unwrap();
        let schema = Arc::new(managed_blob_schema(vec![blob_field("blob", true)]));
        RecordBatch::try_new(schema, vec![blobs.finish().unwrap()]).unwrap()
    } else {
        gen_batch()
            .col("data", array::rand_fixedbin(ByteCount::from(1024), false))
            .into_batch_rows(RowCount::from(256))
            .unwrap()
    };
    let reader = || RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    let mut dataset = Dataset::write(
        reader(),
        source_uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_3),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.append(reader(), None).await.unwrap();
    assert_eq!(dataset.version_id(), 2);
    assert_eq!(dataset.manifest.has_managed_blobs(), managed);

    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .args([
            "--exact",
            "dataset::tests::dataset_versioning::initial_deep_clone_limited_worker",
            "--nocapture",
        ])
        // The child lowers RLIMIT_FSIZE. Keep its output on pipes even when
        // the outer test runner sends its output to a regular log file.
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .env("LANCE_INITIAL_CLONE_TEST_SOURCE", source_uri)
        .env("LANCE_INITIAL_CLONE_TEST_TARGET", target_alias.as_str());
    if winner_first {
        command
            .env(INITIAL_CLONE_BARRIER, root.as_ref())
            .env("LANCE_INITIAL_CLONE_TEST_LOSER", "1");
    }
    if managed {
        command.env("LANCE_INITIAL_CLONE_TEST_MANAGED", "1");
    }
    if kill {
        command.env("LANCE_INITIAL_CLONE_TEST_KILL", "1");
    }
    let mut child = command.spawn().unwrap();
    if winner_first {
        wait_for_clone_file(&root.join("ready")).await;
        dataset.deep_clone(target_uri, 2, None).await.unwrap();
        std::fs::write(root.join("release"), []).unwrap();
    }
    let mut abandoned = None;
    if kill {
        use std::os::unix::process::ExitStatusExt;

        wait_for_stopped_copy(&child).await;
        child.kill().unwrap();
        assert_eq!(
            child.wait_with_output().unwrap().status.signal(),
            Some(libc::SIGKILL)
        );
        let stages = target.join("_versions/.tmp-lance-clone");
        let attempt = std::fs::read_dir(&stages)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        assert!(
            std::fs::read_dir(&attempt).unwrap().any(|file| file
                .unwrap()
                .metadata()
                .unwrap()
                .len()
                == 4096)
        );
        abandoned = Some(attempt);
    } else {
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success(), "{output:?}");
    }
    if !winner_first {
        assert!(matches!(
            Dataset::open(target_uri).await,
            Err(Error::DatasetNotFound { .. })
        ));
        dataset.deep_clone(target_uri, 2, None).await.unwrap();
    }
    if let Some(abandoned) = abandoned {
        assert!(!abandoned.exists());
    }

    let reopened = Dataset::open(target_alias.as_str()).await.unwrap();
    assert_eq!(reopened.version_id(), 2);
    let versions = std::fs::read_dir(target.join("_versions")).unwrap();
    assert_eq!(
        versions
            .filter(|entry| entry
                .as_ref()
                .unwrap()
                .path()
                .extension()
                .is_some_and(|extension| extension == "manifest"))
            .count(),
        1
    );
    if managed {
        let blobs = Arc::new(reopened)
            .take_blobs_by_indices(&[0, 1], "blob")
            .await
            .unwrap();
        for blob in blobs {
            let blob = blob.unwrap();
            assert_eq!(blob.kind(), lance_core::datatypes::BlobKind::Managed);
            assert_eq!(blob.read().await.unwrap().as_ref(), payload.as_slice());
        }
    } else {
        let expected =
            arrow_select::concat::concat_batches(&batch.schema(), [&batch, &batch]).unwrap();
        let actual = reopened.scan().try_into_batch().await.unwrap();
        assert_eq!(actual, expected);
    }
}

#[rstest]
#[case::one_io(1)]
#[case::two_io(2)]
fn test_transaction_reads_with_low_io_parallelism(#[case] io_parallelism: usize) {
    // Isolate the process-wide I/O setting from concurrently running tests.
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "dataset::tests::dataset_versioning::test_low_io_transaction_child",
            "--nocapture",
        ])
        .env("LANCE_LOW_IO_TRANSACTION_TEST", "1")
        .env("LANCE_IO_THREADS", io_parallelism.to_string())
        .output()
        .unwrap();
    assert!(output.status.success(), "child process failed: {output:?}");
}

#[tokio::test]
async fn test_low_io_transaction_child() {
    if std::env::var_os("LANCE_LOW_IO_TRANSACTION_TEST").is_none() {
        return;
    }
    tokio::time::timeout(Duration::from_secs(1), async {
        let data = gen_batch()
            .col("key", array::step::<Int32Type>())
            .into_batch_rows(RowCount::from(4))
            .unwrap();
        let reader = || RecordBatchIterator::new([Ok(data.clone())], data.schema());
        let mut dataset = Dataset::write(
            reader(),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), 2);

        // An empty history must finish too: no sender will publish a manifest.
        let (current, transactions) =
            load_and_sort_new_transactions(&dataset, TransactionReadSource::SessionCache)
                .await
                .unwrap();
        assert_eq!(current.version().version, 1);
        assert!(transactions.is_empty());

        let stale = dataset.clone();
        dataset.append(reader(), None).await.unwrap();
        let (current, transactions) =
            load_and_sort_new_transactions(&stale, TransactionReadSource::SessionCache)
                .await
                .unwrap();
        assert_eq!(current.version().version, 2);
        assert_eq!(transactions.len(), 1);
        assert_eq!(transactions[0].0, 2);

        dataset.delete("key = 1").await.unwrap();
        assert_eq!(dataset.version().version, 3);
        assert_eq!(dataset.count_rows(None).await.unwrap(), 6);
        assert_eq!(dataset.count_rows(Some("key = 1".into())).await.unwrap(), 0);
    })
    .await
    .expect("transaction reads and delete must progress with one I/O slot");
}

#[tokio::test]
async fn test_list_manifest_locations_rejects_explicit_refs() {
    let test_dir = TempStdDir::default();
    let test_uri = test_dir.to_str().unwrap();
    let builders = [
        DatasetBuilder::from_uri(test_uri).with_version(1),
        DatasetBuilder::from_uri(test_uri).with_branch("dev", None),
        DatasetBuilder::from_uri(test_uri).with_tag("release"),
    ];

    for builder in builders {
        let err = builder.list_manifest_locations().await.unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(err.to_string().contains("does not support an explicit"));
    }
}

#[tokio::test]
async fn test_v2_manifest_path_create() {
    // Can create a dataset, using V2 paths
    let data = lance_datagen::gen_batch()
        .col("key", array::step::<Int32Type>())
        .into_batch_rows(RowCount::from(10))
        .unwrap();
    let test_dir = TempStdDir::default();
    let test_uri = test_dir.to_str().unwrap();
    Dataset::write(
        RecordBatchIterator::new([Ok(data.clone())], data.schema().clone()),
        test_uri,
        Some(WriteParams {
            enable_v2_manifest_paths: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    assert_all_manifests_use_scheme(&test_dir, ManifestNamingScheme::V2);

    // Appending to it will continue to use those paths
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(data.clone())], data.schema().clone()),
        test_uri,
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    assert_all_manifests_use_scheme(&test_dir, ManifestNamingScheme::V2);

    UpdateBuilder::new(Arc::new(dataset))
        .update_where("key = 5")
        .unwrap()
        .set("key", "200")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();

    assert_all_manifests_use_scheme(&test_dir, ManifestNamingScheme::V2);
}

#[tokio::test]
async fn test_v2_manifest_path_commit() {
    let schema = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
        "x",
        DataType::Int32,
        false,
    )]))
    .unwrap();
    let operation = Operation::Overwrite {
        fragments: vec![],
        schema,
        config_upsert_values: None,
        initial_bases: None,
    };
    let test_dir = TempStdDir::default();
    let test_uri = test_dir.to_str().unwrap();
    let dataset = Dataset::commit(
        test_uri,
        operation,
        None,
        None,
        None,
        Default::default(),
        true, // enable_v2_manifest_paths
    )
    .await
    .unwrap();

    assert!(dataset.table_state.manifest_location.naming_scheme == ManifestNamingScheme::V2);

    assert_all_manifests_use_scheme(&test_dir, ManifestNamingScheme::V2);
}

#[rstest]
#[tokio::test]
async fn test_versions_with_options(
    #[values(true, false)] lexical_store: bool,
    #[values(true, false)] enable_v2_manifest_paths: bool,
) {
    let tmp_dir = TempStrDir::default();
    let test_uri = if lexical_store {
        "memory://".to_string()
    } else {
        tmp_dir.as_str().to_string()
    };
    let data = gen_batch()
        .col("i", array::step::<Int32Type>())
        .into_batch_rows(RowCount::from(10))
        .unwrap();
    let schema = data.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(data.clone())], schema.clone()),
        &test_uri,
        Some(WriteParams {
            enable_v2_manifest_paths,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    for _ in 0..4 {
        dataset
            .append(
                RecordBatchIterator::new([Ok(data.clone())], schema.clone()),
                None,
            )
            .await
            .unwrap();
    }

    let ids = |versions: Vec<crate::dataset::Version>| {
        versions.into_iter().map(|v| v.version).collect::<Vec<_>>()
    };

    assert_eq!(ids(dataset.versions().await.unwrap()), vec![1, 2, 3, 4, 5]);
    assert_eq!(dataset.count_versions().await.unwrap(), 5);

    let cases = [
        ((0, None, false), vec![1, 2, 3, 4, 5]),
        ((0, None, true), vec![5, 4, 3, 2, 1]),
        ((0, Some(2), true), vec![5, 4]),
        ((2, Some(2), true), vec![3, 2]),
        ((4, Some(2), true), vec![1]),
        ((5, Some(2), true), vec![]),
        ((1, Some(3), false), vec![2, 3, 4]),
        ((3, None, false), vec![4, 5]),
        ((0, Some(0), true), vec![]),
    ];
    for ((offset, limit, descending), expected) in cases {
        let actual = ids(dataset
            .versions_with_options(offset, limit, descending)
            .await
            .unwrap());
        assert_eq!(
            actual, expected,
            "offset={offset}, limit={limit:?}, descending={descending}"
        );
    }

    dataset.table_state.storage.io_stats_incremental();
    let full = dataset.versions().await.unwrap();
    let full_reads = dataset.table_state.storage.io_stats_incremental().read_iops;
    dataset
        .versions_with_options(0, Some(2), true)
        .await
        .unwrap();
    let page_reads = dataset.table_state.storage.io_stats_incremental().read_iops;
    assert_eq!(full_reads - page_reads, 3);

    let page = dataset.versions_before(4, Some(2)).await.unwrap();
    assert_eq!(version_ids(&page), vec![3, 2]);
    assert_eq!(
        dataset.table_state.storage.io_stats_incremental().read_iops,
        page_reads
    );
    assert_eq!(page[0].manifest_size, full[2].manifest_size);
    assert_eq!(page[0].timestamp, full[2].timestamp);
    assert_eq!(page[0].metadata, full[2].metadata);
    assert!(dataset.versions_before(0, None).await.unwrap().is_empty());

    let latest = dataset
        .versions_with_options(0, Some(1), true)
        .await
        .unwrap();
    assert_eq!(latest[0].version, full[4].version);
    assert_eq!(latest[0].timestamp, full[4].timestamp);
    assert_eq!(latest[0].metadata, full[4].metadata);
    assert_eq!(latest[0].manifest_size, full[4].manifest_size);
    assert!(latest[0].manifest_size.unwrap() > 0);
}

#[tokio::test]
async fn test_versions_reject_recreated_branch() {
    let mut root = write_versions("memory://", 1, true).await;
    let mut branch = root.create_branch("exp", 1, None).await.unwrap();
    let table = branch.table_view().to_table();
    branch.append(id_rows(1, 1), None).await.unwrap();
    let first = branch
        .versions_with_options(0, Some(1), true)
        .await
        .unwrap();
    assert_eq!(version_ids(&first), vec![2]);
    assert_eq!(version_ids(&table.versions().await.unwrap()), vec![1, 2]);
    assert_eq!(table.count_versions().await.unwrap(), 2);

    root.delete_branch("exp").await.unwrap();
    assert!(branch.version_refs().await.unwrap().is_empty());
    assert_eq!(table.count_versions().await.unwrap(), 0);
    let new_branch = root.create_branch("exp", 1, None).await.unwrap();
    assert!(
        branch
            .versions_with_options(0, Some(0), true)
            .await
            .unwrap()
            .is_empty()
    );
    for error in [
        branch
            .versions_before(first[0].version, None)
            .await
            .unwrap_err(),
        branch.versions().await.unwrap_err(),
        branch
            .versions_with_options(1, Some(1), true)
            .await
            .unwrap_err(),
        branch.version_refs().await.unwrap_err(),
        branch.count_versions().await.unwrap_err(),
        table.versions().await.unwrap_err(),
        table
            .versions_with_options(0, Some(1), true)
            .await
            .unwrap_err(),
        table.version_refs().await.unwrap_err(),
        table.count_versions().await.unwrap_err(),
    ] {
        assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
        assert!(
            error.to_string().contains("deleted and recreated"),
            "{error}"
        );
    }
    assert_eq!(version_ids(&new_branch.versions().await.unwrap()), vec![1]);
    assert_eq!(new_branch.version_refs().await.unwrap()[0].version, 1);
    assert_eq!(new_branch.count_versions().await.unwrap(), 1);
    assert_eq!(
        version_ids(&new_branch.versions_before(2, None).await.unwrap()),
        vec![1]
    );
}

#[tokio::test]
async fn test_versions_reject_branch_replaced_during_read() {
    let mut root = write_versions("memory://", 1, true).await;
    let branch = root.create_branch("exp", 1, None).await.unwrap();
    let gate = Arc::new(ManifestGetGate {
        path: branch.table_state.manifest_location.path.clone(),
        ..Default::default()
    });
    let probe = Arc::new(ManifestReadProbe {
        get_gate: Some(gate.clone()),
        ..Default::default()
    });
    let branch =
        branch.with_backend_wrappers([probe.clone() as Arc<dyn lance_io::storage::BackendWrapper>]);
    assert_eq!(branch.count_versions().await.unwrap(), 1);
    assert_eq!(branch.version_refs().await.unwrap()[0].version, 1);
    assert_eq!(probe.manifest_gets.load(AtomicOrdering::SeqCst), 0);

    let replace = async {
        tokio::time::timeout(Duration::from_secs(2), gate.started.notified())
            .await
            .expect("the page must read the branch manifest");
        root.delete_branch("exp").await.unwrap();
        root.create_branch("exp", 1, None).await.unwrap();
        gate.resume.notify_one();
    };
    let (page, ()) = tokio::join!(branch.versions(), replace);
    assert!(probe.manifest_gets.load(AtomicOrdering::SeqCst) > 0);
    let error = page.unwrap_err();
    assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
    assert!(
        error.to_string().contains("deleted and recreated"),
        "{error}"
    );
}

#[rstest]
#[case::different(true, true)]
#[case::removed(true, false)]
#[case::added(false, true)]
#[tokio::test]
async fn test_versions_before_rejects_changed_table_uuid(
    #[case] original: bool,
    #[case] replacement: bool,
) {
    let dir = TempDir::default();
    let path = dir.std_path().join("table");
    let write = |enable_table_uuid| {
        Dataset::write(
            id_rows(0, 1),
            path.to_str().unwrap(),
            Some(WriteParams {
                enable_table_uuid,
                ..Default::default()
            }),
        )
    };
    let dataset = write(original).await.unwrap();
    assert_eq!(
        version_ids(&dataset.versions_before(2, None).await.unwrap()),
        vec![1]
    );
    std::fs::rename(&path, dir.std_path().join("old")).unwrap();
    let new = write(replacement).await.unwrap();
    assert_ne!(dataset.uuid(), new.uuid());
    let error = dataset.transaction_history(1, None, &[]).await.unwrap_err();
    assert!(error.to_string().contains("expected table UUID"), "{error}");
    let error = dataset.versions_before(2, None).await.unwrap_err();
    assert!(matches!(error, Error::CorruptFile { .. }), "{error}");
    assert!(error.to_string().contains("expected table UUID"), "{error}");
    let error = dataset
        .checkout_as_of_matching(|_| Ok::<_, ()>(true))
        .await
        .unwrap_err();
    assert!(matches!(error, Error::VersionNotFound { .. }), "{error}");
}

#[tokio::test]
async fn test_versions_before_rejects_sibling_manifest() {
    let mut root = Dataset::write(
        id_rows(0, 1),
        "memory://",
        Some(WriteParams {
            enable_table_uuid: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let left = root.create_branch("left", 1, None).await.unwrap();
    let right = root.create_branch("right", 1, None).await.unwrap();
    assert_eq!(left.uuid(), right.uuid());
    root.table_state
        .storage
        .copy(
            &right.manifest_location().path,
            &left.manifest_location().path,
        )
        .await
        .unwrap();
    let error = left.versions_before(2, None).await.unwrap_err();
    assert!(matches!(error, Error::CorruptFile { .. }), "{error}");
    assert!(error.to_string().contains("expected branch"), "{error}");
}

#[tokio::test]
async fn test_versions_before_ignores_noncanonical_manifests() {
    let dataset = write_versions("memory://", 4, false).await;
    let base = &dataset.table_state.base;
    let path = ManifestNamingScheme::V1.manifest_path(base, 3);
    for alias in [
        "3.backup.manifest",
        "nested/3.manifest",
        "000/18446744073709551612.manifest",
    ] {
        let dest = Path::parse(format!("{base}/_versions/{alias}")).unwrap();
        dataset
            .table_state
            .storage
            .copy(&path, &dest)
            .await
            .unwrap();
    }
    let page = dataset.versions_before(4, Some(2)).await.unwrap();
    assert_eq!(version_ids(&page), vec![3, 2]);
    let rest = dataset
        .versions_before(page[1].version, Some(2))
        .await
        .unwrap();
    assert_eq!(version_ids(&rest), vec![1]);
    // The full storage inventory still sees all three noncanonical objects.
    assert_eq!(dataset.count_versions().await.unwrap(), 7);
}

#[tokio::test]
async fn test_versions_with_options_excludes_detached() {
    let data = gen_batch()
        .col("i", array::step::<Int32Type>())
        .into_batch_rows(RowCount::from(10))
        .unwrap();
    let schema = data.schema();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(data.clone())], schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    let dataset = Arc::new(dataset);
    let detached = CommitBuilder::new(dataset.clone())
        .with_detached(true)
        .execute(Transaction::new(
            dataset.version().version,
            Operation::Append { fragments: vec![] },
            None,
        ))
        .await
        .unwrap();
    assert_ne!(detached.version().version, dataset.version().version);

    let page = dataset.versions_with_options(0, None, true).await.unwrap();
    let history = dataset.versions_before(u64::MAX, None).await.unwrap();
    assert_eq!(version_ids(&history), vec![1]);
    assert_eq!(page.iter().map(|v| v.version).collect::<Vec<_>>(), vec![1]);
    assert_eq!(dataset.count_versions().await.unwrap(), 1);
}

#[tokio::test]
async fn test_strict_overwrite() {
    let schema = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
        "x",
        DataType::Int32,
        false,
    )]))
    .unwrap();
    let operation = Operation::Overwrite {
        fragments: vec![],
        schema,
        config_upsert_values: None,
        initial_bases: None,
    };
    let test_uri = TempStrDir::default();
    let read_version_0_transaction = Transaction::new(0, operation, None);
    let strict_builder = CommitBuilder::new(&test_uri).with_max_retries(0);
    let unstrict_builder = CommitBuilder::new(&test_uri).with_max_retries(1);
    strict_builder
        .clone()
        .execute(read_version_0_transaction.clone())
        .await
        .expect("Strict overwrite should succeed when writing a new dataset");
    strict_builder
        .clone()
        .execute(read_version_0_transaction.clone())
        .await
        .expect_err("Strict overwrite should fail when committing to a stale version");
    unstrict_builder
        .clone()
        .execute(read_version_0_transaction.clone())
        .await
        .expect("Unstrict overwrite should succeed when committing to a stale version");
}

#[tokio::test]
async fn test_version_id_fast_path() {
    let test_uri = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "i",
        DataType::UInt32,
        false,
    )]));

    let data = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(UInt32Array::from_iter_values(0..5))],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![data].into_iter().map(Ok), schema.clone());

    let original = Dataset::write(reader, &test_uri, None).await.unwrap();
    assert_eq!(original.version_id(), 1);
    assert_eq!(original.version_id(), original.version().version);
    assert_eq!(original.latest_version_id().await.unwrap(), 1);

    let data = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(UInt32Array::from_iter_values(5..10))],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![data].into_iter().map(Ok), schema);
    let updated = Dataset::write(
        reader,
        &test_uri,
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(updated.version_id(), 2);
    assert_eq!(updated.version_id(), updated.version().version);
    assert_eq!(updated.latest_version_id().await.unwrap(), 2);

    let historical = updated.checkout_version(1).await.unwrap();
    assert_eq!(historical.version_id(), 1);
    assert_eq!(historical.version_id(), historical.version().version);
    assert_eq!(historical.latest_version_id().await.unwrap(), 2);
}

#[rstest]
#[tokio::test]
async fn test_stale_checks_cover_fast_successor_and_latest_version(
    #[values(false, true)] enable_v2_manifest_paths: bool,
) {
    let expected_scheme = if enable_v2_manifest_paths {
        ManifestNamingScheme::V2
    } else {
        ManifestNamingScheme::V1
    };
    let test_uri = TempStrDir::default();
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "i",
        DataType::UInt32,
        false,
    )]));

    let data = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(UInt32Array::from_iter_values(0..5))],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![data].into_iter().map(Ok), schema.clone());

    let original = Dataset::write(
        reader,
        &test_uri,
        Some(WriteParams {
            enable_v2_manifest_paths,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(original.manifest_location().naming_scheme, expected_scheme);
    assert!(!original.is_stale().await.unwrap());
    assert!(!original.has_successor_version().await.unwrap());

    let data = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(UInt32Array::from_iter_values(5..10))],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![data].into_iter().map(Ok), schema);
    let updated = Dataset::write(
        reader,
        &test_uri,
        Some(WriteParams {
            mode: WriteMode::Append,
            enable_v2_manifest_paths,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    assert!(original.is_stale().await.unwrap());
    assert!(original.has_successor_version().await.unwrap());
    assert_eq!(updated.manifest_location().naming_scheme, expected_scheme);
    assert!(!updated.is_stale().await.unwrap());
    assert!(!updated.has_successor_version().await.unwrap());

    let historical = updated.checkout_version(1).await.unwrap();
    assert_eq!(
        historical.manifest_location().naming_scheme,
        expected_scheme
    );
    assert!(historical.is_stale().await.unwrap());
    assert!(historical.has_successor_version().await.unwrap());
}

/// All row ids visible in `dataset`, in scan order.
async fn scan_row_ids(dataset: &Dataset) -> Vec<u64> {
    let batch = dataset
        .scan()
        .with_row_id()
        .project(&["i"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    batch["_rowid"]
        .as_primitive::<UInt64Type>()
        .values()
        .to_vec()
}

fn u32_batch(values: std::ops::Range<u32>) -> RecordBatch {
    arrow_array::record_batch!(("i", UInt32, values.collect::<Vec<u32>>())).unwrap()
}

/// Restoring past activation would turn stable row ids off, putting row
/// addresses back into a namespace this table has already issued ids from.
#[tokio::test]
async fn test_restore_rejects_crossing_stable_id_activation() {
    let test_uri = TempStrDir::default();
    let batch = u32_batch(0..10);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        test_uri.as_str(),
        None,
    )
    .await
    .unwrap();
    dataset.migrate_to_stable_row_ids().await.unwrap();

    let mut restored = dataset.checkout_version(1).await.unwrap();
    let err = restored.restore().await.unwrap_err();
    assert!(
        err.to_string()
            .contains("stable row ids were enabled after"),
        "{err}"
    );
}

/// A restore must not rewind the row-id high-water mark, or the next append reuses old ids.
#[tokio::test]
async fn test_restore_preserves_row_id_high_water_mark() {
    let test_uri = TempStrDir::default();
    let write = |values: std::ops::Range<u32>, mode| {
        let uri = test_uri.as_str().to_string();
        async move {
            let batch = u32_batch(values);
            Dataset::write(
                RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                &uri,
                Some(WriteParams {
                    mode,
                    enable_stable_row_ids: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap()
        }
    };

    write(0..10, WriteMode::Create).await;
    let appended = write(10..20, WriteMode::Append).await;
    let mark = appended.manifest.next_row_id;

    let mut restored = appended.checkout_version(1).await.unwrap();
    restored.restore().await.unwrap();
    assert!(
        restored.manifest.next_row_id >= mark,
        "restore rewound the row id high-water mark: {} < {mark}",
        restored.manifest.next_row_id
    );

    // The rows appended after the restore must not reuse the dropped rows' ids.
    let reused = write(20..30, WriteMode::Append).await;
    let ids = scan_row_ids(&reused).await;
    assert_eq!(
        ids.iter().filter(|id| **id >= mark).count(),
        10,
        "appended rows did not all take fresh ids past {mark}: {ids:?}"
    );
}

#[derive(Debug, Clone, Copy)]
enum CopyKind {
    ShallowClone,
    Branch,
    DeepClone,
}

/// Once every row is deleted no fragment is left to show that the table uses
/// stable row ids, so only the flag records it. A copy that lost the flag would
/// hand out row addresses from the namespace the source has already issued ids
/// from.
#[rstest]
#[case::shallow_clone(CopyKind::ShallowClone)]
#[case::branch(CopyKind::Branch)]
#[case::deep_clone(CopyKind::DeepClone)]
#[tokio::test]
async fn test_copy_of_emptied_table_keeps_stable_row_ids(#[case] copy: CopyKind) {
    let test_dir = TempStrDir::default();
    let source_uri = format!("{}/source", test_dir.as_str());
    let copy_uri = format!("{}/copy", test_dir.as_str());
    let batch = u32_batch(0..20);
    let mut source = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &source_uri,
        Some(WriteParams {
            max_rows_per_file: 10,
            enable_stable_row_ids: true,
            enable_table_uuid: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    source.delete("i >= 0").await.unwrap();
    assert!(source.manifest.fragments.is_empty());
    assert!(source.manifest.uses_stable_row_ids());
    let next_row_id = source.manifest.next_row_id;
    assert_eq!(next_row_id, 20);

    let version = source.version().version;
    match copy {
        CopyKind::ShallowClone => {
            source
                .shallow_clone(&copy_uri, version, None)
                .await
                .unwrap();
        }
        CopyKind::Branch => {
            source.create_branch("copy", version, None).await.unwrap();
        }
        CopyKind::DeepClone => {
            source.deep_clone(&copy_uri, version, None).await.unwrap();
        }
    }
    let open_copy = async || match copy {
        CopyKind::Branch => Dataset::open(&source_uri)
            .await
            .unwrap()
            .checkout_branch("copy")
            .await
            .unwrap(),
        CopyKind::ShallowClone | CopyKind::DeepClone => Dataset::open(&copy_uri).await.unwrap(),
    };
    let mut copied = open_copy().await;
    let same_uuid = copied.uuid().unwrap() == source.uuid().unwrap();
    assert_eq!(same_uuid, matches!(copy, CopyKind::Branch));
    assert!(copied.manifest.fragments.is_empty());
    assert!(
        copied.manifest.uses_stable_row_ids(),
        "the copy lost stable row ids: reader flags {}",
        copied.manifest.reader_feature_flags
    );
    assert_ne!(
        copied.manifest.writer_feature_flags & FLAG_STABLE_ROW_IDS,
        0,
        "the copy lost stable row ids: writer flags {}",
        copied.manifest.writer_feature_flags
    );
    assert_eq!(copied.manifest.next_row_id, next_row_id);

    let batch = u32_batch(20..25);
    copied
        .append(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            None,
        )
        .await
        .unwrap();
    assert_eq!(
        scan_row_ids(&open_copy().await).await,
        (next_row_id..next_row_id + 5).collect::<Vec<_>>()
    );
}

/// Commit `rows` on top of `dataset` as a detached version.
async fn commit_detached_append(dataset: &Dataset, rows: std::ops::Range<u32>) -> Dataset {
    let batch = u32_batch(rows);
    let append = crate::dataset::write::InsertBuilder::new(Arc::new(dataset.clone()))
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        })
        .execute_uncommitted(vec![batch])
        .await
        .unwrap();
    let detached = CommitBuilder::new(Arc::new(dataset.clone()))
        .with_detached(true)
        .execute(append)
        .await
        .unwrap();
    assert!(is_detached_version(detached.version().version));
    detached
}

#[derive(Debug, Clone, Copy)]
enum DetachedSource {
    /// A detached version of the main branch, by number.
    Version,
    /// A tag that points at a detached version of the main branch.
    Tag,
    /// A detached version of another branch, by branch and number.
    BranchVersion,
}

/// A detached version is not part of the dataset's history. A copy started
/// from one used to keep its detached version number, so the copy's only
/// manifest was itself detached: the clone or branch reported success but
/// could not be opened as its latest version, and a later append to the
/// clone's URI silently created a new, unrelated dataset in its place.
#[rstest]
#[case::shallow_clone(CopyKind::ShallowClone)]
#[case::branch(CopyKind::Branch)]
#[case::deep_clone(CopyKind::DeepClone)]
#[tokio::test]
async fn test_copy_of_detached_version_is_rejected(
    #[case] copy: CopyKind,
    #[values(
        DetachedSource::Version,
        DetachedSource::Tag,
        DetachedSource::BranchVersion
    )]
    source_ref: DetachedSource,
) {
    let test_dir = TempStrDir::default();
    let source_uri = format!("{}/source", test_dir.as_str());
    let copy_uri = format!("{}/copy", test_dir.as_str());
    let batch = u32_batch(0..10);
    let mut source = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &source_uri,
        None,
    )
    .await
    .unwrap();
    let staged_on = match source_ref {
        DetachedSource::BranchVersion => source.create_branch("dev", 1, None).await.unwrap(),
        DetachedSource::Version | DetachedSource::Tag => source.clone(),
    };
    let detached_version = commit_detached_append(&staged_on, 10..15)
        .await
        .version()
        .version;
    if matches!(source_ref, DetachedSource::Tag) {
        source
            .tags()
            .create("staged", detached_version)
            .await
            .unwrap();
    }
    let reference = |version: u64| -> Ref {
        match source_ref {
            DetachedSource::Version => Ref::VersionNumber(version),
            DetachedSource::Tag if version == detached_version => Ref::Tag("staged".to_string()),
            DetachedSource::Tag => Ref::VersionNumber(version),
            DetachedSource::BranchVersion => Ref::Version(Some("dev".to_string()), Some(version)),
        }
    };

    let error = match copy {
        CopyKind::ShallowClone => source
            .shallow_clone(&copy_uri, reference(detached_version), None)
            .await
            .map(|_| ()),
        CopyKind::Branch => source
            .create_branch("copy", reference(detached_version), None)
            .await
            .map(|_| ()),
        CopyKind::DeepClone => source
            .deep_clone(&copy_uri, reference(detached_version), None)
            .await
            .map(|_| ()),
    }
    .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains(&format!("detached version {detached_version}")),
        "{error}"
    );

    // Nothing was published or copied for the rejected copy, so the branch
    // name stays free and the target stays empty.
    assert!(!source.list_branches().await.unwrap().contains_key("copy"));
    assert!(!std::path::Path::new(&copy_uri).exists());

    // Restoring the detached version brings it into the history, and the
    // restored version can be copied.
    let mut staged = source
        .checkout_version(reference(detached_version))
        .await
        .unwrap();
    let error = staged.transaction_history(1, None, &[]).await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    staged.restore().await.unwrap();
    let restored = staged.version().version;
    let copied = match copy {
        CopyKind::ShallowClone => {
            source
                .shallow_clone(&copy_uri, reference(restored), None)
                .await
                .unwrap();
            Dataset::open(&copy_uri).await.unwrap()
        }
        CopyKind::Branch => {
            source
                .create_branch("copy", reference(restored), None)
                .await
                .unwrap();
            Dataset::open(&source_uri)
                .await
                .unwrap()
                .checkout_branch("copy")
                .await
                .unwrap()
        }
        CopyKind::DeepClone => {
            source
                .deep_clone(&copy_uri, reference(restored), None)
                .await
                .unwrap();
            Dataset::open(&copy_uri).await.unwrap()
        }
    };
    assert_eq!(copied.version().version, restored);
    assert_eq!(copied.uuid(), None);
    assert_eq!(copied.count_rows(None).await.unwrap(), 15);
}

#[rstest]
#[case::earlier(true, true, 1.into())]
#[case::tag(true, false, "release".into())]
#[case::added(false, true, 1.into())]
#[case::held_without_uuid(false, false, 2.into())]
#[case::earlier_without_uuid(false, false, 1.into())]
#[case::tag_without_uuid(false, false, "release".into())]
#[tokio::test]
async fn clone_rejects_replaced_source(
    #[case] original: bool,
    #[case] replacement: bool,
    #[case] reference: Ref,
) {
    let dir = TempDir::default();
    let path = dir.std_path().join("source");
    let write = async |start, enable_table_uuid| {
        let mut ds = Dataset::write(
            id_rows(start, 2),
            path.to_str().unwrap(),
            Some(WriteParams {
                enable_table_uuid,
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        ds.append(id_rows(start + 2, 1), None).await.unwrap();
        ds.tags().create("release", 1).await.unwrap();
        ds
    };
    let original_table = write(10, original).await;
    let target = dir.std_path().join("target");
    let uri = target.to_str().unwrap();
    let preview = original_table
        .explain_deep_clone(uri, reference.clone(), None)
        .await
        .unwrap();
    // Keep the preview's version out of the stale handle's session cache.
    let mut stale = Dataset::open(path.to_str().unwrap()).await.unwrap();
    std::fs::rename(&path, dir.std_path().join("old")).unwrap();
    let mut current = write(90, replacement).await;

    for result in [
        stale
            .explain_deep_clone(uri, reference.clone(), None)
            .await
            .map(|_| ()),
        stale
            .shallow_clone(uri, reference.clone(), None)
            .await
            .map(|_| ()),
        stale
            .deep_clone(uri, reference.clone(), None)
            .await
            .map(|_| ()),
        stale
            .deep_clone_with_resume(uri, reference.clone(), None, true)
            .await
            .map(|_| ()),
    ] {
        assert!(
            matches!(result, Err(Error::RefConflict { .. })),
            "{result:?}"
        );
    }
    assert!(!target.exists());
    let cloned = current.deep_clone(uri, reference, None).await.unwrap();
    let rows = if preview.version == 1 { 2 } else { 3 };
    assert_eq!(
        cloned.count_rows(Some("id >= 90".into())).await.unwrap(),
        rows
    );
    if replacement {
        assert_ne!(cloned.uuid().unwrap(), current.uuid().unwrap());
    }
}

#[tokio::test]
async fn clone_rechecks_source_before_publication() {
    let dir = TempDir::default();
    let path = dir.std_path().join("source");
    let uri = path.to_str().unwrap();
    let target = dir.std_path().join("target");
    let source = Dataset::write(id_rows(10, 2), uri, None).await.unwrap();
    let held = source.table_view().to_table();
    let clone = Operation::Clone {
        is_shallow: true,
        ref_name: None,
        ref_version: 1,
        ref_path: source.uri().to_owned(),
        branch_name: None,
    };
    std::fs::rename(&path, dir.std_path().join("old")).unwrap();
    Dataset::write(id_rows(90, 2), uri, None).await.unwrap();
    let result = CommitBuilder::new(target.to_str().unwrap())
        .execute_with_initial_history_lock(Transaction::new(1, clone, None), None, Some(&held))
        .await;
    assert!(
        matches!(result, Err(Error::RefConflict { .. })),
        "{result:?}"
    );
    assert!(Dataset::open(target.to_str().unwrap()).await.is_err());
}

#[tokio::test]
async fn deep_clone_rejects_changed_index_section() {
    use crate::index::{DatasetIndexExt, DatasetIndexInternalExt};
    use lance_index::{IndexType, metrics::NoOpMetricsCollector, scalar::ScalarIndexParams};

    let dir = TempDir::default();
    let prefix = if cfg!(windows) { "/" } else { "" };
    let uri = format!("file-object-store://{prefix}{}/source", dir.path_str());
    let mut source = Dataset::write(id_rows(0, 2), &uri, None).await.unwrap();
    let mut index = source
        .create_index(
            &["id"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let version = source.version().version;
    let original = index.uuid;
    let clean = format!("{}/clean", dir.path_str());
    source.deep_clone(&clean, version, None).await.unwrap();
    Dataset::open(&clean)
        .await
        .unwrap()
        .open_scalar_index("id", &original, &NoOpMetricsCollector)
        .await
        .unwrap();

    // Change only the index UUID. The manifest still points at the same offset.
    index.uuid = uuid::Uuid::new_v4();
    let replacement = source.table_state.base.clone().join("replacement.manifest");
    let transaction = source.read_transaction().await.unwrap().unwrap();
    let mut manifest = source.manifest().clone();
    write_manifest_file_to_path(
        &source.table_state.storage,
        &mut manifest,
        Some(vec![index]),
        &replacement,
        Some(
            lance_table::format::pb::Transaction::try_from(&transaction)
                .unwrap()
                .into(),
        ),
    )
    .await
    .unwrap();
    assert_eq!(&manifest, source.manifest());

    let path = source.manifest_location().path.clone();
    let original = original.to_string();
    let mut policy = ProxyBackendPolicy::new();
    policy.set_before_policy(
        "change_index",
        Arc::new(move |method, key| {
            if method == "list" && key.filename() == Some(original.as_str()) {
                std::fs::rename(to_local_path(&replacement), to_local_path(&path))?;
            }
            Ok(())
        }),
    );
    let mut source = source
        .with_backend_wrappers([Arc::new(BranchTagReadPolicy(Arc::new(Mutex::new(policy))))
            as Arc<dyn lance_io::storage::BackendWrapper>]);
    let target = format!("{}/target", dir.path_str());
    let result = source.deep_clone(&target, version, None).await;
    assert!(
        matches!(result, Err(Error::RefConflict { .. })),
        "{result:?}"
    );
    assert!(Dataset::open(&target).await.is_err());
}

/// The commit API takes the clone source as plain fields, so the check cannot
/// rely on `shallow_clone` having resolved the reference.
#[tokio::test]
async fn test_clone_transaction_from_detached_version_is_rejected() {
    let test_dir = TempStrDir::default();
    let source_uri = format!("{}/source", test_dir.as_str());
    let copy_uri = format!("{}/copy", test_dir.as_str());
    let batch = u32_batch(0..10);
    let source = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &source_uri,
        None,
    )
    .await
    .unwrap();
    let detached_version = commit_detached_append(&source, 10..15)
        .await
        .version()
        .version;

    let clone = Operation::Clone {
        is_shallow: true,
        ref_name: None,
        ref_version: detached_version,
        ref_path: source_uri.clone(),
        branch_name: None,
    };
    let error = CommitBuilder::new(copy_uri.as_str())
        .execute(Transaction::new(detached_version, clone, None))
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains(&format!("detached version {detached_version}")),
        "{error}"
    );
    assert!(!std::path::Path::new(&copy_uri).exists());
}

#[derive(Debug, Clone, Copy)]
enum WriteFromDetached {
    Append,
    Delete,
    UpdateConfig,
    Compact,
    RawCommit,
}

/// A write through a detached checkout has no version to follow in the
/// history; it used to fail with an internal error that asked for a bug
/// report. It is invalid input instead, and the dataset is left as it was.
#[rstest]
#[case::append(WriteFromDetached::Append)]
#[case::delete(WriteFromDetached::Delete)]
#[case::update_config(WriteFromDetached::UpdateConfig)]
#[case::compact(WriteFromDetached::Compact)]
#[case::raw_commit(WriteFromDetached::RawCommit)]
#[tokio::test]
async fn test_attached_commit_from_detached_version_is_rejected(#[case] write: WriteFromDetached) {
    let test_dir = TempStrDir::default();
    let batch = u32_batch(0..10);
    let source = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        test_dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: 5,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let detached_version = commit_detached_append(&source, 10..15)
        .await
        .version()
        .version;
    let mut checkout = source.checkout_version(detached_version).await.unwrap();

    let result = match write {
        WriteFromDetached::Append => {
            let batch = u32_batch(15..20);
            checkout
                .append(
                    RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                    None,
                )
                .await
        }
        WriteFromDetached::Delete => checkout.delete("i < 3").await.map(|_| ()),
        WriteFromDetached::UpdateConfig => {
            checkout.update_config([("key", "value")]).await.map(|_| ())
        }
        WriteFromDetached::Compact => crate::dataset::optimize::compact_files(
            &mut checkout,
            crate::dataset::optimize::CompactionOptions::default(),
            None,
        )
        .await
        .map(|_| ()),
        WriteFromDetached::RawCommit => CommitBuilder::new(test_dir.as_str())
            .execute(Transaction::new(
                detached_version,
                Operation::Append { fragments: vec![] },
                None,
            ))
            .await
            .map(|_| ()),
    };
    let error = result.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains(&format!("detached version {detached_version}")),
        "{error}"
    );

    let latest = Dataset::open(test_dir.as_str()).await.unwrap();
    assert_eq!(latest.version().version, source.version().version);
    assert_eq!(latest.count_rows(None).await.unwrap(), 10);
    let staged = latest.checkout_version(detached_version).await.unwrap();
    assert_eq!(staged.count_rows(None).await.unwrap(), 15);

    // A detached commit on top of the detached version is still allowed.
    let restacked = commit_detached_append(&staged, 15..20).await;
    assert_eq!(restacked.count_rows(None).await.unwrap(), 20);
}

#[rstest]
#[tokio::test]
async fn test_restore(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    // Create a table
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "i",
        DataType::UInt32,
        false,
    )]));

    let test_uri = TempStrDir::default();

    let data = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(UInt32Array::from_iter_values(0..100))],
    );
    let reader = RecordBatchIterator::new(vec![data.unwrap()].into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            enable_table_uuid: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.manifest.version, 1);
    let original_manifest = dataset.manifest.clone();

    // Delete some rows
    dataset.delete("i > 50").await.unwrap();
    assert_eq!(dataset.manifest.version, 2);

    // Checkout a previous version
    let mut dataset = dataset.checkout_version(1).await.unwrap();
    assert_eq!(dataset.manifest.version, 1);
    let fragments = dataset.get_fragments();
    assert_eq!(fragments.len(), 1);
    assert_eq!(dataset.count_fragments(), 1);
    assert_eq!(fragments[0].metadata().deletion_file, None);
    assert_eq!(dataset.manifest, original_manifest);

    // Checkout latest and then go back.
    dataset.checkout_latest().await.unwrap();
    assert_eq!(dataset.manifest.version, 2);
    let mut dataset = dataset.checkout_version(1).await.unwrap();

    // Restore to a previous version
    dataset.restore().await.unwrap();
    assert_eq!(dataset.manifest.version, 3);
    assert_eq!(dataset.uuid(), original_manifest.table_uuid);
    assert_eq!(dataset.manifest.fragments, original_manifest.fragments);
    assert_eq!(dataset.manifest.schema, original_manifest.schema);

    // Delete some rows again (make sure we can still write as usual)
    dataset.delete("i > 30").await.unwrap();
    assert_eq!(dataset.manifest.version, 4);
    let fragments = dataset.get_fragments();
    assert_eq!(fragments.len(), 1);
    assert_eq!(dataset.count_fragments(), 1);
    assert!(fragments[0].metadata().deletion_file.is_some());
}

/// Both historical spellings of the Unicode tag protect a version distinct from "release".
#[tokio::test]
async fn test_list_tags_keeps_records_with_the_same_decoded_name() {
    let dir = copy_test_data_to_tmp("v14.0.3/unicode_tags/tags.lance").unwrap();
    let dataset = Dataset::open(&dir.path_str()).await.unwrap();
    let listed = dataset.tags().list().await.unwrap();
    let ordered = dataset.tags().list_tags_ordered(None).await.unwrap();

    assert_eq!(listed.len(), 3);
    assert_eq!(listed["release"].version, 3);
    assert_eq!(
        listed["é"].version,
        dataset.tags().get_version("é").await.unwrap()
    );
    let versions: Vec<_> = ordered
        .iter()
        .map(|(name, tag)| {
            assert_eq!(listed[name].version, tag.version);
            tag.version
        })
        .collect();
    assert_eq!(versions, [3, 2, 1]);
    let protected = ProtectedVersions::resolve(&dataset).await.unwrap();
    assert_eq!(protected.tagged, HashSet::from([1, 2, 3]));
    let policy = CleanupPolicyBuilder::default()
        .versions(vec![1, 2])
        .unwrap()
        .error_if_tagged_old_versions(false)
        .build();
    let stats = dataset.cleanup(policy).execute().await.unwrap();
    assert_eq!(stats.old_versions, 0);
    for version in [1, 2] {
        let snapshot = dataset.checkout_version(version).await.unwrap();
        assert_eq!(snapshot.count_rows(None).await.unwrap(), version as usize);
    }
}

#[rstest]
#[tokio::test]
async fn test_tag(
    #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
    data_storage_version: LanceFileVersion,
) {
    // Create a table
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "i",
        DataType::UInt32,
        false,
    )]));

    let test_uri = TempStrDir::default();

    let data = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(UInt32Array::from_iter_values(0..100))],
    );
    let reader = RecordBatchIterator::new(vec![data.unwrap()].into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        &test_uri,
        Some(WriteParams {
            data_storage_version: Some(data_storage_version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.manifest.version, 1);

    // delete some rows
    dataset.delete("i > 50").await.unwrap();
    assert_eq!(dataset.manifest.version, 2);

    assert_eq!(dataset.tags().list().await.unwrap().len(), 0);

    let bad_tag_creation = dataset.tags().create("tag1", 3).await;
    assert_eq!(
        bad_tag_creation.err().unwrap().to_string(),
        "Version not found error: version main:3 does not exist"
    );

    let bad_tag_deletion = dataset.tags().delete("tag1").await;
    assert_eq!(
        bad_tag_deletion.err().unwrap().to_string(),
        "Ref not found error: tag tag1 does not exist"
    );

    dataset.tags().create("tag1", 1).await.unwrap();
    let mut tag_map = dataset.tags().list().await.unwrap();
    let tag1_meta = tag_map.remove("tag1").unwrap();
    assert_eq!(tag1_meta.created_at, tag1_meta.updated_at);
    assert!(tag1_meta.created_at.is_some());

    assert_eq!(dataset.tags().list().await.unwrap().len(), 1);

    let another_bad_tag_creation = dataset.tags().create("tag1", 1).await;
    assert_eq!(
        another_bad_tag_creation.err().unwrap().to_string(),
        "Ref conflict error: tag tag1 already exists"
    );

    dataset.tags().delete("tag1").await.unwrap();

    assert_eq!(dataset.tags().list().await.unwrap().len(), 0);

    dataset.tags().create("tag1", 1).await.unwrap();
    dataset.tags().create("é", 1).await.unwrap();
    dataset.tags().create("v1.0.0-rc1", 2).await.unwrap();

    let default_order = dataset.tags().list_tags_ordered(None).await.unwrap();
    let default_names: Vec<_> = default_order.iter().map(|t| &t.0).collect();
    assert_eq!(
        default_names,
        ["v1.0.0-rc1", "tag1", "é"],
        "Default ordering mismatch"
    );

    let asc_order = dataset
        .tags()
        .list_tags_ordered(Some(Ordering::Less))
        .await
        .unwrap();
    let asc_names: Vec<_> = asc_order.iter().map(|t| &t.0).collect();
    assert_eq!(
        asc_names,
        ["tag1", "é", "v1.0.0-rc1"],
        "Ascending ordering mismatch"
    );

    let desc_order = dataset
        .tags()
        .list_tags_ordered(Some(Ordering::Greater))
        .await
        .unwrap();
    let desc_names: Vec<_> = desc_order.iter().map(|t| &t.0).collect();
    assert_eq!(
        desc_names,
        ["v1.0.0-rc1", "tag1", "é"],
        "Descending ordering mismatch"
    );

    let listed = dataset.tags().list().await.unwrap();
    assert_eq!(listed.len(), 3);
    for (name, contents) in listed {
        assert_eq!(
            dataset.tags().get_version(&name).await.unwrap(),
            contents.version
        );
    }

    let bad_checkout = dataset.checkout_version("tag3").await;
    assert_eq!(
        bad_checkout.err().unwrap().to_string(),
        "Ref not found error: tag tag3 does not exist"
    );

    dataset = dataset.checkout_version("tag1").await.unwrap();
    assert_eq!(dataset.manifest.version, 1);

    let first_ver = DatasetBuilder::from_uri(&test_uri)
        .with_tag("tag1")
        .load()
        .await
        .unwrap();
    assert_eq!(first_ver.version().version, 1);

    // test update tag
    let bad_tag_update = dataset.tags().update("tag3", 1).await;
    assert_eq!(
        bad_tag_update.err().unwrap().to_string(),
        "Ref not found error: tag tag3 does not exist"
    );

    let another_bad_tag_update = dataset.tags().update("tag1", 3).await;
    assert_eq!(
        another_bad_tag_update.err().unwrap().to_string(),
        "Version not found error: version main:3 does not exist"
    );

    let tag_path = tag_path(&dataset.branch_location().path, "tag1");
    for version in [2, 1] {
        // Seed a known older update timestamp so the assertion is independent
        // of the resolution of the system clock used by the table runtime.
        let mut before = dataset.tags().get("tag1").await.unwrap();
        before.updated_at = Some(chrono::DateTime::UNIX_EPOCH);
        dataset
            .storage(None)
            .await
            .unwrap()
            .put(&tag_path, &serde_json::to_vec(&before).unwrap())
            .await
            .unwrap();

        dataset.tags().update("tag1", version).await.unwrap();
        let after = dataset.tags().get("tag1").await.unwrap();
        assert_eq!(after.created_at, before.created_at);
        assert!(after.updated_at > before.updated_at);
        dataset = dataset.checkout_version("tag1").await.unwrap();
        assert_eq!(dataset.manifest.version, version);
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[derive(Debug)]
struct PublishDuringTagResolution {
    uri: String,
    mutation: &'static str,
    inner: Arc<dyn CommitHandler>,
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[lance_derive::async_trait]
impl CommitHandler for PublishDuringTagResolution {
    async fn resolve_version_location(
        &self,
        base: &Path,
        version: u64,
        store: &Storage,
    ) -> lance_core::Result<ManifestLocation> {
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "dataset::tests::dataset_versioning::test_tag_mutation_child",
                "--nocapture",
            ])
            .env("LANCE_TEST_TAG_URI", &self.uri)
            .env("LANCE_TEST_TAG_MUTATION", self.mutation)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        self.inner
            .resolve_version_location(base, version, store)
            .await
    }

    async fn commit(
        &self,
        manifest: &mut lance_table::format::Manifest,
        indices: Option<Vec<lance_table::format::IndexMetadata>>,
        base: &Path,
        store: &Storage,
        writer: ManifestWriter,
        scheme: ManifestNamingScheme,
        transaction: Option<lance_table::format::Transaction>,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        self.inner
            .commit(manifest, indices, base, store, writer, scheme, transaction)
            .await
    }
}

// Keep the fixture independent of the tag implementation so the same race
// runs when replaying this test on older versions.
#[cfg(target_os = "linux")]
fn supports_tag_race_fixture(dir: &std::fs::File) -> bool {
    let Ok(fdinfo) =
        std::fs::read_to_string(format!("/proc/thread-self/fdinfo/{}", dir.as_raw_fd()))
    else {
        return false;
    };
    let Some(id) = fdinfo.lines().find_map(|line| line.strip_prefix("mnt_id:")) else {
        return false;
    };
    let Ok(mounts) = std::fs::read("/proc/thread-self/mountinfo") else {
        return false;
    };
    String::from_utf8_lossy(&mounts).lines().any(|line| {
        let Some((mount_id, rest)) = line.split_once(' ') else {
            return false;
        };
        mount_id == id.trim_ascii()
            && rest.split_once(" - ").is_some_and(|(_, fs)| {
                matches!(
                    fs.split_ascii_whitespace().next(),
                    Some("ext4" | "overlay" | "tmpfs")
                )
            })
    })
}

#[cfg(target_os = "macos")]
fn supports_tag_race_fixture(dir: &std::fs::File) -> bool {
    let mut attrs = libc::attrlist {
        bitmapcount: libc::ATTR_BIT_MAP_COUNT,
        reserved: 0,
        commonattr: libc::ATTR_CMN_OBJTAG,
        volattr: libc::ATTR_VOL_INFO,
        dirattr: 0,
        fileattr: 0,
        forkattr: 0,
    };
    let mut reply = [0_u32; 2]; // byte length, then volume root vnode tag
    // SAFETY: attrs and reply are live, aligned buffers of the declared sizes.
    let status = unsafe {
        libc::fgetattrlist(
            dir.as_raw_fd(),
            (&raw mut attrs).cast(),
            reply.as_mut_ptr().cast(),
            size_of_val(&reply),
            0,
        )
    };
    assert_eq!(status, 0, "{}", std::io::Error::last_os_error());
    reply == [size_of_val(&reply) as u32, 25] // VT_APFS in <sys/vnode.h>
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[rstest]
#[case::metadata("metadata")]
#[case::delete("delete")]
#[case::recreate("recreate")]
#[tokio::test]
async fn test_tag_retarget_observes_concurrent_writer(#[case] mutation: &'static str) {
    let temp = TempStdDir::default();
    if !supports_tag_race_fixture(&std::fs::File::open(&*temp).unwrap()) {
        return;
    }
    let table = temp.join("space %2F");
    let path = table.to_str().unwrap();
    let mut first = Dataset::write(id_rows(0, 2), path, None).await.unwrap();
    first.delete("id = 0").await.unwrap();
    first.tags().create("发布", 1).await.unwrap();
    let original_creation = first.tags().get("发布").await.unwrap().created_at.unwrap();

    let peer = PublishDuringTagResolution {
        uri: format!(
            "file-object-store://{}",
            Url::from_directory_path(&table).unwrap().path()
        ),
        mutation,
        inner: first.commit_handler(),
    };
    first.refs = Refs::new(
        first.table_state.storage.clone(),
        Arc::new(peer),
        first.branch_location(),
    );
    let result = first.tags().update("发布", 2).await;
    let fresh = Dataset::open(path).await.unwrap();
    let observed = fresh.tags().get("发布").await;
    if mutation == "delete" {
        assert!(
            matches!(observed, Err(Error::RefNotFound { .. })),
            "retarget={result:?}, fresh={observed:?}"
        );
    } else {
        let tag = observed.unwrap();
        assert_eq!(
            tag.metadata.get("owner").map(String::as_str),
            Some(mutation),
            "retarget={result:?}, fresh={tag:?}"
        );
        assert!(
            tag.updated_at >= tag.created_at,
            "retarget={result:?}, fresh={tag:?}"
        );
        if mutation == "recreate" {
            assert_ne!(tag.created_at, Some(original_creation));
        } else {
            assert_eq!(tag.created_at, Some(original_creation));
        }
        if mutation == "recreate" && result.is_ok() {
            // A serialized retarget can precede deletion or follow recreation.
            assert!(matches!(tag.version, 1 | 2), "fresh={tag:?}");
        } else {
            assert_eq!(tag.version, if result.is_ok() { 2 } else { 1 });
        }
    }
    assert!(
        matches!(
            result,
            Ok(()) | Err(Error::RefConflict { .. } | Error::RefNotFound { .. })
        ),
        "{result:?}"
    );
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test]
async fn test_tag_mutation_child() {
    let Ok(uri) = std::env::var("LANCE_TEST_TAG_URI") else {
        return;
    };
    let mutation = std::env::var("LANCE_TEST_TAG_MUTATION").unwrap();
    let dataset = Dataset::open(&uri).await.unwrap();
    let tags = dataset.tags();
    if mutation != "metadata" {
        tags.delete("发布").await.unwrap();
        if mutation == "delete" {
            return;
        }
        tags.create("发布", 1).await.unwrap();
    }
    tags.replace_metadata("发布", HashMap::from([("owner".to_owned(), mutation)]))
        .await
        .unwrap();
}

#[tokio::test]
async fn test_create_ref_metadata_without_overwrite() {
    let mut dataset = Dataset::write(id_rows(0, 2), "memory://", None)
        .await
        .unwrap();
    let tag = tag_path(&dataset.table_state.base, "release");
    let branch = branch_contents_path(&dataset.table_state.base, "experiment");
    let written = Arc::new(Mutex::new(HashSet::new()));
    let mut policy = ProxyBackendPolicy::new();
    let ref_writes = written.clone();
    policy.set_before_policy(
        "create_only_refs",
        Arc::new(move |method, path| {
            if matches!(method, "put" | "put_multipart")
                && (path == &tag || path == &branch)
                && !ref_writes.lock().unwrap().insert(path.clone())
            {
                return Err(storage::Error::PermissionDenied {
                    path: path.to_string(),
                    source: "ref overwrites are disabled".into(),
                }
                .into());
            }
            Ok(())
        }),
    );
    let mut store = dataset.table_state.storage.as_ref().clone();
    store.apply_wrapper(&BranchTagReadPolicy(Arc::new(Mutex::new(policy))));
    dataset.refs = Refs::new(
        Arc::new(store),
        dataset.commit_handler(),
        dataset.branch_location(),
    );

    let metadata = HashMap::from([("owner".to_string(), "analytics".to_string())]);
    dataset
        .tags()
        .create_with_metadata("release", 1, metadata.clone())
        .await
        .unwrap();
    dataset
        .create_branch_with_metadata("experiment", "release", None, metadata.clone())
        .await
        .unwrap();
    assert_eq!(
        dataset.tags().get("release").await.unwrap().metadata,
        metadata
    );
    assert_eq!(
        dataset.branches().get("experiment").await.unwrap().metadata,
        metadata
    );
    assert_eq!(written.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn test_concurrent_tag_creation_conflict() {
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "i",
        DataType::UInt32,
        false,
    )]));
    let data = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(UInt32Array::from_iter_values(0..10))],
    )
    .unwrap();
    let test_uri = TempStrDir::default();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(data)], schema),
        &test_uri,
        None,
    )
    .await
    .unwrap();
    dataset.delete("i >= 5").await.unwrap();

    let dataset = Arc::new(dataset);
    let concurrency = 32;
    let barrier = Arc::new(Barrier::new(concurrency));
    let handles = (0..concurrency)
        .map(|attempt| {
            let dataset = dataset.clone();
            let barrier = barrier.clone();
            let version = (attempt % 2 + 1) as u64;
            tokio::spawn(async move {
                barrier.wait().await;
                (version, dataset.tags().create("race", version).await)
            })
        })
        .collect::<Vec<_>>();

    let mut successful_version = None;
    let mut conflicts = 0;
    for handle in handles {
        let (version, result) = handle.await.unwrap();
        match result {
            Ok(()) => successful_version = Some(version),
            Err(Error::RefConflict { .. }) => conflicts += 1,
            Err(error) => panic!("unexpected tag creation error: {error}"),
        }
    }

    assert_eq!(conflicts, concurrency - 1);
    assert_eq!(
        dataset.tags().get_version("race").await.unwrap(),
        successful_version.unwrap()
    );
}

#[rstest]
#[case::shared_memory(true)]
#[case::filesystem(false)]
#[tokio::test]
async fn test_observed_tag_promotion(#[case] shared_memory: bool) {
    // Publication needs a nonzero commit timestamp to verify the target.
    MockClock::set_system_time(Duration::from_secs(1));
    let temp = TempDir::default();
    let uri = if shared_memory {
        format!("shared-memory://release-{}/table", uuid::Uuid::new_v4())
    } else {
        temp.path_str()
    };
    let mut publisher = Dataset::write(id_rows(0, 3), uri.as_str(), None)
        .await
        .unwrap();
    publisher.delete("id = 2").await.unwrap();
    publisher.delete("id = 1").await.unwrap();
    let peer = Dataset::open(&uri).await.unwrap();
    let tags = publisher.tags();
    tags.create("release", 1).await.unwrap();
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    let local_supported = supports_tag_race_fixture(&std::fs::File::open(temp.std_path()).unwrap());
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let local_supported = false;
    let stale = match tags.observe("release").await {
        Err(Error::NotSupported { .. }) if !shared_memory && !local_supported => return,
        result => result.unwrap(),
    };
    assert_eq!(stale.contents().version, 1);
    peer.tags()
        .observe("release")
        .await
        .unwrap()
        .update(3)
        .await
        .unwrap();
    assert!(matches!(
        stale.update(2).await,
        Err(Error::RefConflict { .. })
    ));
    let current = Dataset::open(&uri)
        .await
        .unwrap()
        .checkout_version("release")
        .await
        .unwrap();
    assert_eq!(current.count_rows(None).await.unwrap(), 1);
    tags.observe("release")
        .await
        .unwrap()
        .update(1)
        .await
        .unwrap();
    assert_eq!(
        peer.checkout_version("release")
            .await
            .unwrap()
            .count_rows(None)
            .await
            .unwrap(),
        3
    );

    let pinned = peer.checkout_version(2).await.unwrap();
    let observed = tags.observe("release").await.unwrap();
    let created = observed.contents().created_at;
    let metadata = HashMap::from([("qa".into(), "passed-v2".into())]);
    observed.publish(&pinned, metadata.clone()).await.unwrap();
    let published = peer.tags().get("release").await.unwrap();
    assert_eq!(published.version, 2);
    assert_eq!(published.created_at, created);
    assert!(published.updated_at.is_some());
    assert_eq!(published.metadata, metadata);
    assert_eq!(
        peer.checkout_version("release")
            .await
            .unwrap()
            .count_rows(None)
            .await
            .unwrap(),
        2
    );
    let first = peer.checkout_version(1).await.unwrap();
    tags.observe("release")
        .await
        .unwrap()
        .publish(&first, HashMap::new())
        .await
        .unwrap();
    assert!(
        peer.tags()
            .get("release")
            .await
            .unwrap()
            .metadata
            .is_empty()
    );

    for change in ["retarget", "metadata", "delete", "recreate"] {
        let observed = tags.observe("release").await.unwrap();
        let release = tags.observe("release").await.unwrap();
        let retirement = tags.observe("release").await.unwrap();
        match change {
            "retarget" => {
                peer.tags().update("release", 2).await.unwrap();
                peer.tags().update("release", 1).await.unwrap();
            }
            "metadata" => {
                peer.tags()
                    .replace_metadata("release", HashMap::from([("owner".into(), "team".into())]))
                    .await
                    .unwrap();
                peer.tags()
                    .replace_metadata("release", HashMap::new())
                    .await
                    .unwrap();
            }
            _ => {
                peer.tags().delete("release").await.unwrap();
                if change == "recreate" {
                    peer.tags().create("release", 1).await.unwrap();
                }
            }
        }
        assert!(
            matches!(observed.update(3).await, Err(Error::RefConflict { .. })),
            "{change}"
        );
        assert!(
            matches!(
                release.publish(&pinned, metadata.clone()).await,
                Err(Error::RefConflict { .. })
            ),
            "{change}"
        );
        if !shared_memory {
            let err = retirement.delete().await.unwrap_err();
            assert!(matches!(err, Error::RefConflict { .. }), "{change}: {err}");
            assert!(err.to_string().contains("release"), "{err}");
        }
        if change == "delete" {
            assert!(matches!(
                peer.tags().get("release").await,
                Err(Error::RefNotFound { .. })
            ));
            tags.create("release", 1).await.unwrap();
        } else {
            assert_eq!(peer.tags().get_version("release").await.unwrap(), 1);
        }
    }

    let first = tags.observe("release").await.unwrap();
    if shared_memory {
        let err = first.delete().await.unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }));
        assert!(err.to_string().contains("release"), "{err}");
        assert_eq!(peer.tags().get_version("release").await.unwrap(), 1);
        tags.delete("release").await.unwrap();
        return;
    }

    // The exact same bytes in a replacement file are a new generation.
    let path = temp.std_path().join("_refs/tags/release.json");
    let original = std::fs::read(&path).unwrap();
    peer.tags().delete("release").await.unwrap();
    std::fs::write(&path, &original).unwrap();
    assert!(matches!(
        first.delete().await,
        Err(Error::RefConflict { .. })
    ));
    assert_eq!(std::fs::read(path).unwrap(), original);

    let a = tags.observe("release").await.unwrap();
    let b = peer.tags().observe("release").await.unwrap();
    let outcomes = tokio::join!(a.delete(), b.delete());
    assert!(matches!(
        outcomes,
        (Ok(()), Err(Error::RefConflict { .. })) | (Err(Error::RefConflict { .. }), Ok(()))
    ));
    assert!(matches!(
        tags.get("release").await,
        Err(Error::RefNotFound { .. })
    ));
}

/// A tag on an old version must not stop auto cleanup: the tagged version stays
/// and the untagged ones are still removed.
#[tokio::test]
async fn test_auto_cleanup_keeps_tagged_versions() {
    let test_uri = TempStrDir::default();
    let mut tagged_batch = None;
    for version in 1..=4u32 {
        // The mock clock does not advance on its own, and with `older_than` zero a
        // version is old only if it was committed before the current time.
        MockClock::set_system_time(Duration::from_secs(version.into()));
        let batch = u32_batch(version * 10..version * 10 + 10);
        let params = if version == 1 {
            WriteParams {
                auto_cleanup: Some(AutoCleanupParams {
                    interval: 1,
                    older_than: chrono::TimeDelta::zero(),
                }),
                ..Default::default()
            }
        } else {
            WriteParams {
                mode: WriteMode::Overwrite,
                ..Default::default()
            }
        };
        let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
        let dataset = Dataset::write(reader, test_uri.as_str(), Some(params))
            .await
            .unwrap();
        if version == 1 {
            dataset.tags().create("keep", 1).await.unwrap();
            tagged_batch = Some(dataset.scan().try_into_batch().await.unwrap());
        }
    }

    // A commit cleans up from the version before it, so that version stays.
    let dataset = Dataset::open(test_uri.as_str()).await.unwrap();
    let versions = dataset.versions().await.unwrap();
    let versions: Vec<u64> = versions.iter().map(|v| v.version).collect();
    assert_eq!(versions, [1, 3, 4]);
    let tagged = dataset.checkout_version("keep").await.unwrap();
    let batch = tagged.scan().try_into_batch().await.unwrap();
    assert_eq!(Some(batch), tagged_batch);
}

#[rstest]
#[tokio::test]
async fn test_fragment_id_zero_not_reused() {
    // Test case 1: Fragment id zero isn't re-used
    // 1. Create a dataset with 1 fragment
    // 2. Delete all rows
    // 3. Append another fragment
    // 4. Assert new fragment has id 1 not 0

    let test_uri = TempStrDir::default();

    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "i",
        DataType::UInt32,
        false,
    )]));

    // Create dataset with 1 fragment
    let data = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(UInt32Array::from_iter_values(0..10))],
    )
    .unwrap();
    let batches = RecordBatchIterator::new(vec![data].into_iter().map(Ok), schema.clone());
    let mut dataset = Dataset::write(batches, &test_uri, None).await.unwrap();

    // Verify we have 1 fragment with id 0
    assert_eq!(dataset.get_fragments().len(), 1);
    assert_eq!(dataset.get_fragments()[0].id(), 0);
    assert_eq!(dataset.manifest.max_fragment_id(), Some(0));

    // Delete all rows
    dataset.delete("true").await.unwrap();

    // After deletion, dataset should be empty but max_fragment_id preserved
    assert_eq!(dataset.get_fragments().len(), 0);
    assert_eq!(dataset.count_rows(None).await.unwrap(), 0);
    assert_eq!(dataset.manifest.max_fragment_id(), Some(0));

    // Append another fragment
    let data = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(UInt32Array::from_iter_values(20..30))],
    )
    .unwrap();
    let batches = RecordBatchIterator::new(vec![data].into_iter().map(Ok), schema.clone());
    let write_params = WriteParams {
        mode: WriteMode::Append,
        ..Default::default()
    };
    let dataset = Dataset::write(batches, &test_uri, Some(write_params))
        .await
        .unwrap();

    // Assert new fragment has id 1, not 0
    assert_eq!(dataset.get_fragments().len(), 1);
    assert_eq!(dataset.get_fragments()[0].id(), 1);
    assert_eq!(dataset.manifest.max_fragment_id(), Some(1));
}

#[rstest]
#[tokio::test]
async fn test_fragment_id_never_reset() {
    // Test case 2: Fragment id is never reset, even if all rows are deleted
    // 1. Create dataset with N fragments
    // 2. Delete all rows
    // 3. Append more fragments
    // 4. Assert new fragments have ids >= N

    let test_uri = TempStrDir::default();

    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "i",
        DataType::UInt32,
        false,
    )]));

    // Create dataset with 3 fragments (N=3)
    let data = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(UInt32Array::from_iter_values(0..30))],
    )
    .unwrap();
    let batches = RecordBatchIterator::new(vec![Ok(data)], schema.clone());
    let write_params = WriteParams {
        max_rows_per_file: 10, // Force multiple fragments
        ..Default::default()
    };
    let mut dataset = Dataset::write(batches, &test_uri, Some(write_params))
        .await
        .unwrap();

    // Verify we have 3 fragments with ids 0, 1, 2
    assert_eq!(dataset.get_fragments().len(), 3);
    assert_eq!(dataset.get_fragments()[0].id(), 0);
    assert_eq!(dataset.get_fragments()[1].id(), 1);
    assert_eq!(dataset.get_fragments()[2].id(), 2);
    assert_eq!(dataset.manifest.max_fragment_id(), Some(2));

    // Delete all rows
    dataset.delete("true").await.unwrap();

    // After deletion, dataset should be empty but max_fragment_id preserved
    assert_eq!(dataset.get_fragments().len(), 0);
    assert_eq!(dataset.count_rows(None).await.unwrap(), 0);
    assert_eq!(dataset.manifest.max_fragment_id(), Some(2));

    // Append more fragments (2 new fragments)
    let data = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(UInt32Array::from_iter_values(100..120))],
    )
    .unwrap();
    let batches = RecordBatchIterator::new(vec![Ok(data)], schema.clone());
    let write_params = WriteParams {
        mode: WriteMode::Append,
        max_rows_per_file: 10, // Force multiple fragments
        ..Default::default()
    };
    let dataset = Dataset::write(batches, &test_uri, Some(write_params))
        .await
        .unwrap();

    // Assert new fragments have ids >= N (3, 4)
    assert_eq!(dataset.get_fragments().len(), 2);
    assert_eq!(dataset.get_fragments()[0].id(), 3);
    assert_eq!(dataset.get_fragments()[1].id(), 4);
    assert_eq!(dataset.manifest.max_fragment_id(), Some(4));
}

#[tokio::test]
async fn test_overwrite_does_not_reuse_fragment_ids() {
    // An overwrite replaces every fragment, but the ids it hands out must still
    // continue from the dataset's high water mark: an id that named one set of
    // rows must never name another.
    let test_dir = TempStrDir::default();
    let write = |mode: WriteMode, rows: u64| {
        let reader = gen_batch()
            .col("i", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(rows), BatchCount::from(1));
        let params = WriteParams {
            mode,
            max_rows_per_file: 10,
            enable_table_uuid: true,
            ..Default::default()
        };
        Dataset::write(reader, test_dir.as_str(), Some(params))
    };
    let fragment_ids = |dataset: &Dataset| {
        dataset
            .get_fragments()
            .iter()
            .map(|f| f.id())
            .collect::<Vec<_>>()
    };

    let dataset = write(WriteMode::Create, 30).await.unwrap();
    let table_uuid = dataset.uuid().unwrap();
    assert_eq!(fragment_ids(&dataset), vec![0, 1, 2]);

    let dataset = write(WriteMode::Overwrite, 20).await.unwrap();
    assert_eq!(dataset.uuid(), Some(table_uuid));
    assert_eq!(fragment_ids(&dataset), vec![3, 4]);
    assert_eq!(dataset.manifest.max_fragment_id(), Some(4));

    let dataset = write(WriteMode::Append, 10).await.unwrap();
    assert_eq!(fragment_ids(&dataset), vec![3, 4, 5]);
}

#[rstest]
#[tokio::test]
async fn test_overwrite_rejects_fragment_with_deletion_file(
    // Every form of the operation must be rejected: upserting config alongside
    // the overwrite does not make renumbering the fragment any safer.
    #[values(None, Some(HashMap::from([("key".to_string(), "value".to_string())])))]
    config_upsert_values: Option<HashMap<String, String>>,
) {
    // A deletion file's path embeds the fragment id, so it cannot follow its
    // fragment to the fresh id an overwrite assigns. Such a fragment belongs to
    // the dataset being replaced, so the operation is rejected rather than
    // silently losing the deletions.
    let test_dir = TempStrDir::default();
    let reader = gen_batch()
        .col("i", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(10), BatchCount::from(1));
    let mut dataset = Dataset::write(reader, test_dir.as_str(), None)
        .await
        .unwrap();
    dataset.delete("i < 3").await.unwrap();

    let fragment = dataset.manifest.fragments[0].clone();
    assert!(fragment.deletion_file.is_some());
    let schema = dataset.schema().clone();
    let read_version = dataset.manifest.version;

    let err = CommitBuilder::new(Arc::new(dataset))
        .execute(Transaction::new(
            read_version,
            Operation::Overwrite {
                fragments: vec![fragment],
                schema,
                config_upsert_values,
                initial_bases: None,
            },
            None,
        ))
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }),
        "expected invalid input, got {err:?}"
    );
    assert!(
        err.to_string().contains("must be newly written"),
        "unexpected message: {err}"
    );
}

#[tokio::test]
async fn test_commit_rejects_duplicate_fragment_ids() {
    // Append honors an id a fragment arrives with, so a caller can still hand in
    // one that an existing fragment already uses. Committing that would leave two
    // fragments sharing everything keyed by the id.
    let test_dir = TempStrDir::default();
    let write = |mode: WriteMode| {
        let reader = gen_batch()
            .col("i", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(10), BatchCount::from(1));
        let params = WriteParams {
            mode,
            max_rows_per_file: 5,
            ..Default::default()
        };
        Dataset::write(reader, test_dir.as_str(), Some(params))
    };
    let dataset = write(WriteMode::Create).await.unwrap();
    let existing = dataset.manifest.fragments[1].clone();
    assert_eq!(existing.id, 1);

    let err = CommitBuilder::new(Arc::new(dataset))
        .execute(Transaction::new(
            1,
            Operation::Append {
                fragments: vec![existing],
            },
            None,
        ))
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("two fragments with id 1"),
        "unexpected message: {err}"
    );
}

#[tokio::test]
async fn test_commit_on_dataset_with_mixed_file_versions() {
    // A v0.16 dataset that has both v1 and v2 files also has two fragments with
    // id 1, because the id allocation of that era could hand out an id a caller
    // had already supplied. The mixture is the more actionable diagnosis, so the
    // duplicate check must not preempt it during commit.
    let test_dir = copy_test_data_to_tmp("v0.16.0/wrong_data_version_no_fix.lance").unwrap();
    let mut dataset = Dataset::open(&test_dir.path_str()).await.unwrap();
    let ids = dataset
        .manifest
        .fragments
        .iter()
        .map(|fragment| fragment.id)
        .collect::<Vec<_>>();
    assert_eq!(ids, vec![0, 1, 1, 2]);

    let err = dataset.delete("false").await.unwrap_err();
    assert!(
        err.to_string()
            .contains("The dataset contains a mixture of file versions"),
        "unexpected message: {err}"
    );
}

/// create_branch and shallow_clone must read the SOURCE ref's chain, not the
/// receiver's. Both chains get a version 2 with diverged row counts so a clone
/// that wrongly resolves the version under the receiver succeeds silently with
/// the wrong data.
#[tokio::test]
async fn test_create_branch_and_shallow_clone_from_other_branch() {
    let tempdir = TempDir::default();
    let test_uri = tempdir.path_str();

    let gen_rows = |start: i32, rows: u64| {
        gen_batch()
            .col("id", array::step_custom::<Int32Type>(start, 1))
            .into_reader_rows(RowCount::from(rows), BatchCount::from(1))
    };
    let write = |uri: String, start: i32, rows: u64, mode: WriteMode| async move {
        Dataset::write(
            gen_rows(start, rows),
            uri.as_str(),
            Some(WriteParams {
                mode,
                ..Default::default()
            }),
        )
        .await
        .unwrap()
    };

    // main v1: 50 rows.
    let mut main_ds = write(test_uri.clone(), 0, 50, WriteMode::Create).await;
    // dev: forked at v1, appended 30 rows -> dev v2 has 80 rows.
    let dev_ds = main_ds.create_branch("dev", 1, None).await.unwrap();
    write(dev_ds.uri().to_string(), 1000, 30, WriteMode::Append).await;
    // Diverge main to the same version number with a different row count.
    let mut main_ds = write(test_uri.clone(), 5000, 10, WriteMode::Append).await; // main v2: 60 rows

    // Cross-source create_branch: receiver is main, source is dev.
    let child_ds = main_ds
        .create_branch("child", ("dev", 2), None)
        .await
        .unwrap();
    assert_eq!(
        child_ds.count_rows(None).await.unwrap(),
        80,
        "child must clone dev@2, not main@2"
    );

    // Cross-source shallow_clone: same rule.
    let clone_uri = format!("{}_clone", test_uri);
    let cloned_ds = main_ds
        .shallow_clone(&clone_uri, ("dev", 2), None)
        .await
        .unwrap();
    assert_eq!(
        cloned_ds.count_rows(None).await.unwrap(),
        80,
        "shallow clone must read dev@2, not main@2"
    );
}

/// A branch reads the files it inherits through its parent's registered base.
/// On `memory://` that base must resolve to the store the table was written
/// to, which holds the only copy of the files.
#[rstest]
#[case::root("memory://")]
#[case::path("memory://table")]
#[tokio::test]
async fn test_memory_branch_reads_inherited_data(#[case] uri: &str) {
    let mut root = Dataset::write(id_rows(0, 2), uri, None).await.unwrap();
    root.append(id_rows(2, 2), None).await.unwrap();
    let mut branch = root.create_branch("exp", 2, None).await.unwrap();

    let ids = branch.scan().try_into_batch().await.unwrap();
    let ids = ids["id"].as_primitive::<Int32Type>().values().to_vec();
    assert_eq!(ids, vec![0, 1, 2, 3]);

    branch.delete("id = 0").await.unwrap();
    assert_eq!(branch.count_rows(None).await.unwrap(), 3);
}

#[tokio::test]
async fn test_main_branch_management() {
    let tempdir = TempDir::default();
    let test_uri = tempdir.path_str();
    let data = gen_batch()
        .col("id", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(10), BatchCount::from(1));
    let mut dataset = Dataset::write(data, &test_uri, None).await.unwrap();

    let main_branch = dataset.checkout_branch("main").await.unwrap();
    assert_eq!(main_branch.version().version, dataset.version().version);
    assert_eq!(main_branch.manifest.branch, None);

    let main_ref = dataset.checkout_version(("main", None)).await.unwrap();
    assert_eq!(main_ref.version().version, dataset.version().version);
    assert_eq!(main_ref.manifest.branch, None);

    let Err(create_branch_err) = dataset.create_branch("main", ("main", None), None).await else {
        panic!("creating a branch named main should fail");
    };
    assert!(matches!(create_branch_err, Error::InvalidRef { .. }));
    assert!(
        create_branch_err
            .to_string()
            .contains("\"main\" is reserved"),
        "{create_branch_err}"
    );

    assert!(!tempdir.std_path().join("tree").join("main").exists());
    assert!(dataset.list_branches().await.unwrap().is_empty());

    let get_branch_err = dataset.branches().get("main").await.unwrap_err();
    assert!(matches!(get_branch_err, Error::InvalidRef { .. }));
    assert!(
        get_branch_err.to_string().contains("\"main\" is reserved"),
        "{get_branch_err}"
    );

    let delete_branch_err = dataset.delete_branch("main").await.unwrap_err();
    assert!(matches!(delete_branch_err, Error::InvalidRef { .. }));
    assert!(
        delete_branch_err
            .to_string()
            .contains("\"main\" is reserved"),
        "{delete_branch_err}"
    );
}

#[tokio::test]
async fn test_cannot_delete_branch_referenced_by_tag() {
    let tempdir = TempDir::default();
    let test_uri = tempdir.path_str();
    let data = gen_batch()
        .col("id", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(1), BatchCount::from(1));
    let mut dataset = Dataset::write(data, &test_uri, None).await.unwrap();
    let branch = dataset
        .create_branch("dev", /*version=*/ 1, /*store_params=*/ None)
        .await
        .unwrap();
    dataset
        .tags()
        .create("keep-dev", ("dev", branch.version().version))
        .await
        .unwrap();

    let error = dataset.delete_branch("dev").await.unwrap_err();
    assert!(matches!(&error, Error::RefConflict { .. }));
    assert!(error.to_string().contains("keep-dev"));
    dataset.checkout_version("keep-dev").await.unwrap();
}

#[rstest]
#[tokio::test]
async fn test_deleted_branch_rejects_stale_writes(
    #[values(false, true)] recreate: bool,
    #[values(false, true)] reopen: bool,
) {
    let tempdir = TempStrDir::default();
    let mut root = Dataset::write(
        id_rows(0, 4),
        &tempdir,
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(root.get_fragments().len(), 2);
    let mut stale = root.create_branch("exp", 1, None).await.unwrap();
    if reopen {
        stale = Dataset::open(stale.uri()).await.unwrap();
    }
    let identifier = stale.branch_identifier().await.unwrap();
    root.delete_branch("exp").await.unwrap();
    if recreate {
        let current = root.create_branch("exp", 1, None).await.unwrap();
        assert_ne!(identifier, current.branch_identifier().await.unwrap());
    }

    let error = stale.append(id_rows(100, 1), None).await.unwrap_err();
    assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
    assert!(error.to_string().contains("branch exp"), "{error}");
    let error = stale.delete("id = 0").await.unwrap_err();
    assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
    let error = MergeInsertBuilder::try_new(Arc::new(stale.clone()), vec!["id".into()])
        .unwrap()
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap()
        .execute_reader(Box::new(id_rows(100, 1)) as Box<dyn RecordBatchReader + Send>)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
    let error = UpdateBuilder::new(Arc::new(stale.clone()))
        .set("id", "id + 1")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap_err();
    assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
    let error = stale
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("twice".into(), "id * 2".into())]),
            None,
            None,
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
    let error = CommitBuilder::new(Arc::new(stale.clone()))
        .with_detached(true)
        .execute(Transaction::new(
            stale.version().version,
            Operation::Append { fragments: vec![] },
            None,
        ))
        .await
        .unwrap_err();
    assert!(matches!(error, Error::RefNotFound { .. }), "{error}");

    assert_eq!(stale.version().version, 1);
    let error = stale.checkout_version(1).await.unwrap_err();
    assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
    assert!(error.to_string().contains("branch exp"), "{error}");
    assert_eq!(root.count_rows(None).await.unwrap(), 4);
    if recreate {
        let clone_target = TempStrDir::default();
        let error = stale
            .shallow_clone(&clone_target, stale.version_id(), None)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("branch exp was deleted and recreated"),
            "{error}"
        );
        assert!(matches!(
            Dataset::open(&clone_target).await,
            Err(Error::NotFound { .. } | Error::DatasetNotFound { .. })
        ));

        let mut current = root.checkout_branch("exp").await.unwrap();
        assert_eq!(current.version().version, 1);
        assert_eq!(current.count_rows(None).await.unwrap(), 4);
        current.append(id_rows(10, 1), None).await.unwrap();
        assert_eq!(current.count_rows(None).await.unwrap(), 5);
    } else {
        assert!(root.list_branches().await.unwrap().is_empty());
    }
}

#[rstest]
#[case::root("table")]
#[case::root_under_tree("tree/table")]
#[tokio::test]
async fn test_cold_open_branch_tag(#[case] suffix: &str) {
    let dir = TempStrDir::default();
    let uri = format!("{dir}/{suffix}");
    let mut root = Dataset::write(id_rows(0, 2), uri.as_str(), None)
        .await
        .unwrap();
    let mut branch = root.create_branch("team/dev", 1, None).await.unwrap();
    branch.append(id_rows(10, 1), None).await.unwrap();
    branch.tags().create("snapshot", 2).await.unwrap();
    branch.append(id_rows(20, 1), None).await.unwrap();

    let mut future = root.manifest().clone();
    future.version += 1;
    future.reader_feature_flags |= lance_table::feature_flags::FLAG_UNKNOWN;
    let path = root
        .manifest_location()
        .naming_scheme
        .manifest_path(&root.table_state.base, future.version);
    lance_table::io::commit::write_manifest_file_to_path(
        &root.table_state.storage,
        &mut future,
        None,
        &path,
        None,
    )
    .await
    .unwrap();
    let error = Dataset::open(root.uri()).await.unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }), "{error}");
    let exact = DatasetBuilder::from_uri(branch.uri())
        .with_version(2)
        .load()
        .await
        .unwrap();
    assert_eq!(exact.count_rows(None).await.unwrap(), 3);

    let snapshot = DatasetBuilder::from_uri(root.uri())
        .with_tag("snapshot")
        .load()
        .await
        .expect("tagged snapshot");
    assert_eq!(snapshot.manifest().branch.as_deref(), Some("team/dev"));
    assert_eq!(snapshot.version().version, 2);
    assert_eq!(snapshot.count_rows(None).await.unwrap(), 3);

    // A branch-local tag object is not authoritative, even when its name matches.
    let mut shadow = root.tags().get("snapshot").await.unwrap();
    shadow.version = 3;
    branch
        .table_state
        .storage
        .put(
            &tag_path(&branch.table_state.base, "snapshot"),
            &serde_json::to_vec(&shadow).unwrap(),
        )
        .await
        .unwrap();
    let from_branch = DatasetBuilder::from_uri(branch.uri())
        .with_tag("snapshot")
        .load()
        .await
        .unwrap();
    assert_eq!(from_branch.version().version, 2);
    assert_eq!(from_branch.count_rows(None).await.unwrap(), 3);

    shadow.branch = None;
    shadow.version = 999;
    branch
        .table_state
        .storage
        .put(
            &tag_path(&branch.table_state.base, "snapshot"),
            &serde_json::to_vec(&shadow).unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        DatasetBuilder::from_uri(branch.uri())
            .with_tag("snapshot")
            .load()
            .await
            .unwrap()
            .version_id(),
        2
    );

    let target = exact.manifest_location().path.clone();
    let mut unreadable = exact.manifest().clone();
    unreadable.reader_feature_flags |= lance_table::feature_flags::FLAG_UNKNOWN;
    lance_table::io::commit::write_manifest_file_to_path(
        &branch.table_state.storage,
        &mut unreadable,
        None,
        &target,
        None,
    )
    .await
    .unwrap();
    let error = DatasetBuilder::from_uri(root.uri())
        .with_tag("snapshot")
        .load()
        .await
        .unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }), "{error}");
    assert!(error.to_string().contains("Flags:"), "{error}");

    let mut wrong = branch.manifest().clone();
    lance_table::io::commit::write_manifest_file_to_path(
        &branch.table_state.storage,
        &mut wrong,
        None,
        &target,
        None,
    )
    .await
    .unwrap();
    let error = DatasetBuilder::from_uri(root.uri())
        .with_tag("snapshot")
        .load()
        .await
        .unwrap_err();
    assert!(matches!(error, Error::CorruptFile { .. }), "{error}");
    assert!(error.to_string().contains("team/dev@2"), "{error}");
    branch.table_state.storage.delete(&target).await.unwrap();
    let error = DatasetBuilder::from_uri(root.uri())
        .with_tag("snapshot")
        .load()
        .await
        .unwrap_err();
    assert!(matches!(error, Error::DatasetNotFound { .. }), "{error}");
}

#[derive(Debug)]
struct BranchTagReadPolicy(Arc<Mutex<ProxyBackendPolicy>>);

impl lance_io::storage::BackendWrapper for BranchTagReadPolicy {
    fn wrap(&self, _: &str, original: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend> {
        Arc::new(ProxyBackend::new(original, self.0.clone()))
    }
}

#[rstest]
#[case::cold(false, true)]
#[case::warm(true, true)]
#[case::cold_without_etag(false, false)]
#[case::warm_without_etag(true, false)]
#[tokio::test]
async fn test_tag_checkout_branch_replacement(#[case] warm: bool, #[case] has_etag: bool) {
    let dir = TempDir::default();
    let prefix = if cfg!(windows) { "/" } else { "" };
    let uri = format!("file-object-store://{prefix}{}", dir.path_str());
    let mut root = Dataset::write(id_rows(0, 1), uri.as_str(), None)
        .await
        .unwrap();
    let mut original = root.create_branch("dev", 1, None).await.unwrap();
    original.append(id_rows(10, 1), None).await.unwrap();
    original.tags().create("pin", 2).await.unwrap();

    let change = Arc::new(AtomicBool::new(false));
    let branch_ref = branch_contents_path(&root.table_state.base, "dev");
    let mut policy = ProxyBackendPolicy::new();
    if !has_etag {
        policy.set_obj_meta_policy(
            "no_etag",
            Arc::new(|_, mut meta| {
                meta.e_tag = None;
                Ok(meta)
            }),
        );
    }
    let pending = change.clone();
    let peer = root.clone();
    policy.set_before_policy(
        "replace_branch",
        Arc::new(move |method, path| {
            if method == "get_opts"
                && path == &branch_ref
                && pending.swap(false, AtomicOrdering::SeqCst)
            {
                let mut peer = peer.clone();
                std::thread::spawn(move || {
                    tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .unwrap()
                        .block_on(async {
                            peer.tags().update("pin", 1).await.unwrap();
                            peer.delete_branch("dev").await.unwrap();
                            let mut branch = peer.create_branch("dev", 1, None).await.unwrap();
                            branch.append(id_rows(20, 3), None).await.unwrap();
                        });
                })
                .join()
                .unwrap();
            }
            Ok(())
        }),
    );
    let options = StorageParams {
        backend_wrappers: vec![Arc::new(BranchTagReadPolicy(Arc::new(Mutex::new(policy))))],
        ..Default::default()
    };
    let reader = DatasetBuilder::from_uri(&uri)
        .with_session(Arc::default())
        .with_store_params(options);
    let attachment = reader.clone().load().await.unwrap();
    let read_tag = || async {
        if warm {
            attachment.checkout_version("pin").await
        } else {
            reader.clone().with_tag("pin").load().await
        }
    };
    let old = read_tag().await.unwrap();
    assert_eq!(old.count_rows(None).await.unwrap(), 2);
    let old_transaction = attachment
        .checkout_version(("dev", 2))
        .await
        .unwrap()
        .read_transaction()
        .await
        .unwrap()
        .unwrap();

    change.store(true, AtomicOrdering::SeqCst);
    match read_tag().await {
        Ok(table) => {
            let count = table.count_rows(None).await.unwrap();
            assert!([1, 2].contains(&count), "pin never selected {count} rows");
        }
        Err(Error::RefConflict { message }) => {
            assert!(
                message.contains("tag pin changed during checkout"),
                "{message}"
            );
        }
        Err(other) => panic!("unexpected checkout error: {other}"),
    }
    assert!(!change.load(AtomicOrdering::SeqCst));
    assert_eq!(read_tag().await.unwrap().count_rows(None).await.unwrap(), 1);
    root.tags().update("pin", ("dev", 2)).await.unwrap();
    let selected = read_tag().await.unwrap();
    let count = selected.count_rows(None).await.unwrap();
    assert_eq!(count, 4, "new pin never selected the previous generation");
    let actual = selected.read_transaction().await.unwrap().unwrap().uuid;
    let committed = selected
        .read_version_transaction(2)
        .await
        .unwrap()
        .transaction
        .unwrap()
        .uuid;
    assert_ne!(old_transaction.uuid, committed);
    assert_eq!(actual, committed);
    let old_rebound = old
        .reconfigure(DatasetRuntimeConfig {
            session: Some(Arc::default()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(
        old_rebound.read_transaction().await.unwrap().unwrap().uuid,
        old_transaction.uuid
    );
    assert_eq!(
        old.read_transaction().await.unwrap().unwrap().uuid,
        old_transaction.uuid,
        "the retained tag handle must read its original transaction"
    );
    let rebound = selected
        .reconfigure(DatasetRuntimeConfig {
            session: Some(attachment.session.clone()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(
        rebound.read_transaction().await.unwrap().unwrap().uuid,
        committed
    );
}

#[rstest]
#[case::conditional(true, 2048, false)]
#[case::tokenless_tail(false, 65536, false)]
#[case::tokenless_dictionary_outside_tail(false, 128, false)]
#[case::tokenless_spill_cap(false, 128, true)]
#[tokio::test]
async fn test_tag_checkout_branch_replacement_dictionary(
    #[case] etag: bool,
    #[case] block_size: usize,
    #[case] limit_spill: bool,
) {
    let dir = TempDir::default();
    let prefix = if cfg!(windows) { "/" } else { "" };
    let uri = format!("file-object-store://{prefix}{}", dir.path_str());
    let column: Int8DictionaryArray = std::iter::once(Some("before")).collect();
    let batch =
        RecordBatch::try_from_iter([("word", Arc::new(column) as arrow_array::ArrayRef)]).unwrap();
    let mut root = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::Legacy),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let dev = root.create_branch("dev", 1, None).await.unwrap();
    dev.tags().create("pin", 1).await.unwrap();
    let path = dev.manifest_location().path.clone();
    let replacement = dev.table_state.base.clone().join("replacement.manifest");
    let mut manifest = dev.manifest().clone();
    manifest
        .schema
        .metadata
        .insert("publication".into(), "after!".into());
    manifest.schema.fields[0]
        .dictionary
        .as_mut()
        .unwrap()
        .values = Some(Arc::new(StringArray::from(vec!["after!"])));
    lance_table::io::commit::write_manifest_file_to_path(
        &dev.table_state.storage,
        &mut manifest,
        None,
        &replacement,
        None,
    )
    .await
    .unwrap();
    let reads = Arc::new(AtomicUsize::new(0));
    let mut policy = ProxyBackendPolicy::new();
    let target_path = path.clone();
    let observed = reads.clone();
    policy.set_obj_meta_policy(
        "manifest_head",
        Arc::new(move |method, mut meta| {
            if method == "head" && meta.location == target_path {
                observed.store(0, AtomicOrdering::SeqCst);
                if !etag {
                    meta.e_tag = None;
                }
            }
            Ok(meta)
        }),
    );
    policy.set_before_policy(
        "replace_between_reads",
        Arc::new(move |method, target| {
            if !limit_spill
                && method == "get_opts"
                && target == &path
                && reads.fetch_add(1, AtomicOrdering::SeqCst) == 1
                && std::path::Path::new(&to_local_path(&replacement)).exists()
            {
                std::fs::rename(to_local_path(&replacement), to_local_path(&path))?;
            }
            Ok(())
        }),
    );
    let mut session = crate::session::Session::default();
    if limit_spill {
        session = session.with_spill_store(Arc::new(
            lance_io::spill::LocalSpillStore::with_cap(1).unwrap(),
        ));
    }
    let opened = DatasetBuilder::from_uri(&uri)
        .with_session(Arc::new(session))
        .with_tag("pin")
        .with_store_params(StorageParams {
            block_size: Some(block_size),
            backend_wrappers: vec![Arc::new(BranchTagReadPolicy(Arc::new(Mutex::new(policy))))],
            ..Default::default()
        })
        .load()
        .await;
    if limit_spill {
        let error = opened.unwrap_err();
        assert!(error.to_string().contains("cap"), "{error}");
        return;
    }
    match opened {
        Ok(snapshot) => {
            let schema = snapshot.schema();
            let expected = schema
                .metadata
                .get("publication")
                .map_or("before", String::as_str);
            let values = schema.fields[0]
                .dictionary
                .as_ref()
                .unwrap()
                .values
                .as_ref()
                .unwrap();
            assert_eq!(values.as_string::<i32>().value(0), expected);
        }
        Err(err) => {
            let message = err.to_string().to_lowercase();
            assert!(
                message.contains("changed") || message.contains("precondition"),
                "{err}"
            );
        }
    }
}

#[rstest]
#[case::etag_full_tail(true, 65536, false)]
#[case::etag_partial_tail(true, 128, false)]
#[case::tokenless_partial_tail(false, 128, false)]
#[case::replace_after_opening_spill(false, 4096, true)]
#[tokio::test]
async fn test_explicit_version_open_replacement_dictionary(
    #[case] etag: bool,
    #[case] block_size: usize,
    #[case] replace_after_opening_spill: bool,
) {
    let dir = TempDir::default();
    let prefix = if cfg!(windows) { "/" } else { "" };
    let uri = format!("file-object-store://{prefix}{}", dir.path_str());
    let repeats = if replace_after_opening_spill { 4096 } else { 1 };
    let original_value = "before".repeat(repeats);
    let column: Int8DictionaryArray = std::iter::once(Some(original_value.as_str())).collect();
    let batch =
        RecordBatch::try_from_iter([("word", Arc::new(column) as arrow_array::ArrayRef)]).unwrap();
    let schema = batch.schema();
    let root = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::Legacy),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let path = root.manifest_location().path.clone();
    let replacement = root.table_state.base.clone().join("replacement.manifest");
    let mut manifest = root.manifest().clone();
    manifest
        .schema
        .metadata
        .insert("publication".into(), "after!".into());
    manifest.schema.fields[0]
        .dictionary
        .as_mut()
        .unwrap()
        .values = Some(Arc::new(StringArray::from(vec!["after!".repeat(repeats)])));
    lance_table::io::commit::write_manifest_file_to_path(
        &root.table_state.storage,
        &mut manifest,
        None,
        &replacement,
        None,
    )
    .await
    .unwrap();

    let spill_replacement = replace_after_opening_spill.then(|| {
        Arc::new(SpillManifestReplacement {
            path: path.clone(),
            staged_file: to_local_path(&replacement),
            full_reads: AtomicUsize::new(0),
            reads_after_replacement: AtomicUsize::new(0),
        })
    });
    let reads = AtomicUsize::new(0);
    let mut policy = ProxyBackendPolicy::new();
    let target_path = path.clone();
    policy.set_obj_meta_policy(
        "manifest_meta",
        Arc::new(move |method, mut meta| {
            if (method == "head" || method == "get_opts") && meta.location == target_path && !etag {
                meta.e_tag = None;
            }
            Ok(meta)
        }),
    );
    policy.set_before_policy(
        "replace_after_suffix_get",
        Arc::new(move |method, target| {
            if method == "get_opts"
                && target == &path
                && reads.fetch_add(1, AtomicOrdering::SeqCst) == 1
                && std::path::Path::new(&to_local_path(&replacement)).exists()
            {
                std::fs::rename(to_local_path(&replacement), to_local_path(&path))?;
            }
            Ok(())
        }),
    );

    let wrapper: Arc<dyn lance_io::storage::BackendWrapper> =
        if let Some(replacement) = &spill_replacement {
            Arc::new(ManifestReadProbe {
                omit_listing_etag: true,
                omit_body_etag: true,
                spill_replacement: Some(replacement.clone()),
                ..Default::default()
            })
        } else {
            Arc::new(BranchTagReadPolicy(Arc::new(Mutex::new(policy))))
        };
    let session = Arc::new(crate::session::Session::default());
    let opened = DatasetBuilder::from_uri(&uri)
        .with_session(session)
        .with_version(1)
        .with_store_params(StorageParams {
            block_size: Some(block_size),
            backend_wrappers: vec![wrapper],
            ..Default::default()
        })
        .load()
        .await;

    match opened {
        Ok(snapshot) => {
            let schema = snapshot.schema();
            let expected = schema
                .metadata
                .get("publication")
                .map_or("before", String::as_str);
            let values = schema.fields[0]
                .dictionary
                .as_ref()
                .unwrap()
                .values
                .as_ref()
                .unwrap();
            if let Some(replacement) = &spill_replacement {
                assert_eq!(replacement.full_reads.load(AtomicOrdering::SeqCst), 1);
                assert!(!std::path::Path::new(&replacement.staged_file).exists());
                assert_eq!(
                    replacement
                        .reads_after_replacement
                        .load(AtomicOrdering::SeqCst),
                    0
                );
                assert_eq!(expected, "before");
                assert_eq!(values.as_string::<i32>().value(0), original_value);
                return;
            }
            assert_eq!(
                values.as_string::<i32>().value(0),
                expected,
                "dictionary values must match schema generation (never mix A and B)"
            );
            if etag && block_size == 65536 {
                assert_eq!(
                    expected, "before",
                    "full-tail suffix GET must decode dictionary from in-memory tail without reopening"
                );
            }
        }
        Err(err) => {
            assert!(
                etag && block_size == 128,
                "unexpected error for etag={etag}, block_size={block_size}: {err}"
            );
            assert!(
                matches!(err, Error::RefConflict { .. }),
                "expected RefConflict on dictionary generation mismatch, got {err:?}"
            );
        }
    }
}

#[rstest]
#[case::tokenless_tail(false, 32, false)]
#[case::tokenless_stream(false, 8192, false)]
#[case::conditional(true, 8192, false)]
#[case::tokenless_default_writer(false, 8192, true)]
#[tokio::test]
async fn test_tag_checkout_branch_replacement_inline(
    #[case] etag: bool,
    #[case] payload_size: usize,
    #[case] sidecar: bool,
) {
    let dir = TempDir::default();
    let prefix = if cfg!(windows) { "/" } else { "" };
    let uri = format!("file-object-store://{prefix}{}", dir.path_str());
    let mut root = Dataset::write(id_rows(0, 1), uri.as_str(), None)
        .await
        .unwrap();
    let params = |byte: &str| WriteParams {
        disable_transaction_file: !sidecar,
        transaction_properties: Some(Arc::new(HashMap::from([(
            "payload".into(),
            byte.repeat(payload_size),
        )]))),
        ..Default::default()
    };
    let mut dev = root.create_branch("dev", 1, None).await.unwrap();
    dev.append(id_rows(10, 1), Some(params("a"))).await.unwrap();
    dev.tags().create("pin", 2).await.unwrap();
    let original_manifest = dir.std_path().join("original.manifest");
    std::fs::copy(
        to_local_path(&dev.manifest_location().path),
        &original_manifest,
    )
    .unwrap();
    let mut policy = ProxyBackendPolicy::new();
    if !etag {
        policy.set_obj_meta_policy(
            "no_etag",
            Arc::new(|_, mut meta| {
                meta.e_tag = None;
                Ok(meta)
            }),
        );
    }
    let policy = Arc::new(Mutex::new(policy));
    let reader = DatasetBuilder::from_uri(&uri)
        .with_metadata_cache_size_bytes(0)
        .with_store_params(StorageParams {
            block_size: Some(if payload_size > 2048 { 128 } else { 2048 }),
            backend_wrappers: vec![Arc::new(BranchTagReadPolicy(policy.clone()))],
            ..Default::default()
        })
        .with_tag("pin");
    let old = reader.clone().load().await.unwrap();
    let original = dev.read_transaction().await.unwrap().unwrap().uuid;
    assert_eq!(old.manifest.transaction_file.is_some(), sidecar);
    if sidecar {
        assert!(old.manifest.index_section.is_none());
        assert!(
            old.manifest.transaction_section.unwrap() as u64 + 128
                < old.manifest_location().size.unwrap()
        );
        let sidecar_path = |table: &Dataset| {
            to_local_path(
                &table
                    .table_state
                    .transactions_dir()
                    .join(table.manifest().transaction_file.as_deref().unwrap()),
            )
        };
        // The inline transaction remains authoritative if an external file is
        // replaced by a different valid transaction or is removed entirely.
        assert_ne!(
            root.read_transaction().await.unwrap().unwrap().uuid,
            original
        );
        std::fs::copy(sidecar_path(&root), sidecar_path(&dev)).unwrap();
        assert_eq!(
            old.read_transaction().await.unwrap().unwrap().uuid,
            original
        );
        std::fs::remove_file(sidecar_path(&dev)).unwrap();
    }
    assert_eq!(
        old.read_transaction().await.unwrap().unwrap().uuid,
        original
    );
    root.tags().update("pin", 1).await.unwrap();
    root.delete_branch("dev").await.unwrap();
    let mut replacement = root.create_branch("dev", 1, None).await.unwrap();
    replacement
        .append(id_rows(20, 1), Some(params("b")))
        .await
        .unwrap();
    root.tags().update("pin", ("dev", 2)).await.unwrap();
    let fresh = reader.clone().load().await.unwrap();
    let current = fresh.read_transaction().await.unwrap().unwrap().uuid;
    assert_ne!(current, original);
    let stale = old.read_transaction().await.unwrap_err();
    assert!(matches!(stale, Error::RefConflict { .. }), "{stale}");
    for version in [1, 2] {
        let stale = old.read_version_transaction(version).await.unwrap_err();
        assert!(matches!(stale, Error::RefNotFound { .. }), "{stale}");
        let stale = old.read_transaction_by_version(version).await.unwrap_err();
        assert!(matches!(stale, Error::RefNotFound { .. }), "{stale}");
    }

    // Both held and historical numeric reads follow the live registration.
    root.tags().create("historical", ("dev", 1)).await.unwrap();
    let historical = reader
        .with_tag("historical")
        .with_metadata_cache_size_bytes(1 << 20)
        .load()
        .await
        .unwrap();
    let entries = historical.session.metadata_cache_stats().await.num_entries;
    for handle in [&fresh, &historical] {
        let record = handle.read_version_transaction(2).await.unwrap();
        assert_eq!(record.timestamp, replacement.manifest().timestamp());
        assert_eq!(record.transaction.unwrap().uuid, current);
    }
    let path = fresh.manifest_location().path.clone();
    let reads = Arc::new(AtomicUsize::new(0));
    if payload_size > 2048 {
        // Publish the original bytes again under the same registration, after
        // the reader has obtained the replacement header but before its inline
        // transaction fits. A previous header paired with the new UUID is invalid.
        let counter = reads.clone();
        let target = path.clone();
        let previous = original_manifest.clone();
        let mut policy = policy.lock().unwrap();
        policy.set_obj_meta_policy(
            "count_body_reads",
            Arc::new(move |method, meta| {
                if method == "head" && meta.location == target {
                    counter.store(0, AtomicOrdering::SeqCst);
                }
                Ok(meta)
            }),
        );
        policy.set_before_policy(
            "republish",
            Arc::new(move |method, target| {
                if method == "get_opts"
                    && target == &path
                    && reads.fetch_add(1, AtomicOrdering::SeqCst) == 2
                    && previous.exists()
                {
                    std::fs::rename(&previous, to_local_path(target))?;
                }
                Ok(())
            }),
        );
    } else {
        std::fs::rename(&original_manifest, to_local_path(&path)).unwrap();
    }
    let raced = fresh.read_version_transaction(2).await;
    assert!(!original_manifest.exists(), "the replacement must have run");
    match raced {
        Ok(record) => assert_eq!(
            (record.timestamp, record.transaction.unwrap().uuid),
            (dev.manifest().timestamp(), original.clone())
        ),
        Err(error) => assert!(matches!(error, Error::RefConflict { .. }), "{error}"),
    }
    for handle in [&fresh, &historical] {
        let record = handle.read_version_transaction(2).await.unwrap();
        assert_eq!(record.timestamp, dev.manifest().timestamp());
        assert_eq!(record.transaction.unwrap().uuid, original);
    }
    assert_eq!(
        historical.session.metadata_cache_stats().await.num_entries,
        entries
    );
}

#[rstest]
#[case::conditional(true, Some(2048))]
#[case::tokenless_tail(false, Some(65536))]
#[case::tokenless_stream(false, Some(128))]
#[case::prefetched_transaction(false, None)]
#[tokio::test]
async fn test_tag_checkout_branch_replacement_index_section(
    #[case] etag: bool,
    #[case] block_size: Option<usize>,
) {
    use crate::index::DatasetIndexExt;
    use lance_index::{IndexType, scalar::ScalarIndexParams};
    let dir = TempDir::default();
    let prefix = if cfg!(windows) { "/" } else { "" };
    let uri = format!("file-object-store://{prefix}{}", dir.path_str());
    let mut root = Dataset::write(id_rows(0, 2), &uri, None).await.unwrap();
    let mut first = root.create_branch("dev", 1, None).await.unwrap();
    let original = first
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("first".into()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    first.tags().create("pin", 2).await.unwrap();
    let prefetched = if block_size.is_none() {
        let offset = first.manifest.transaction_section.unwrap();
        assert!(first.manifest.index_section.unwrap() < offset);
        Some((
            first.read_transaction().await.unwrap().unwrap().uuid,
            first
                .table_state
                .transactions_dir()
                .join(first.manifest.transaction_file.as_ref().unwrap().as_str()),
        ))
    } else {
        None
    };
    let block_size = block_size.unwrap_or_else(|| {
        first.manifest_location().size.unwrap() as usize
            - first.manifest.transaction_section.unwrap()
    });
    let mut policy = ProxyBackendPolicy::new();
    if !etag {
        policy.set_obj_meta_policy(
            "no_etag",
            Arc::new(|_, mut meta| {
                meta.e_tag = None;
                Ok(meta)
            }),
        );
    }
    let reader = DatasetBuilder::from_uri(&uri)
        .with_tag("pin")
        .with_metadata_cache_size_bytes(if prefetched.is_some() { 1 << 20 } else { 0 })
        .with_index_cache_size_bytes(0)
        .with_store_params(StorageParams {
            block_size: Some(block_size),
            backend_wrappers: vec![Arc::new(BranchTagReadPolicy(Arc::new(Mutex::new(policy))))],
            ..Default::default()
        });
    let retained = reader.clone().load().await.unwrap();
    assert_eq!(
        retained.load_indices().await.unwrap()[0].uuid,
        original.uuid
    );
    if prefetched.is_none() {
        let selected = first.read_transaction().await.unwrap().unwrap().uuid;
        let sidecar = first
            .table_state
            .transactions_dir()
            .join(first.manifest.transaction_file.as_deref().unwrap());
        first.table_state.storage.delete(&sidecar).await.unwrap();
        assert_eq!(
            retained.read_transaction().await.unwrap().unwrap().uuid,
            selected
        );
    }
    root.tags().update("pin", 1).await.unwrap();
    root.delete_branch("dev").await.unwrap();
    let mut second = root.create_branch("dev", 1, None).await.unwrap();
    let replacement = second
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("other".into()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    root.tags().update("pin", ("dev", 2)).await.unwrap();
    assert_ne!(original.uuid, replacement.uuid);
    assert_eq!(
        reader.load().await.unwrap().load_indices().await.unwrap()[0].uuid,
        replacement.uuid
    );
    let stale = retained.load_indices().await.unwrap_err();
    assert!(matches!(stale, Error::RefConflict { .. }), "{stale}");
    if let Some((uuid, old_sidecar)) = prefetched {
        assert!(
            !first
                .table_state
                .storage
                .exists(&old_sidecar)
                .await
                .unwrap()
        );
        assert_eq!(
            retained.read_transaction().await.unwrap().unwrap().uuid,
            uuid
        );
    }
}

#[rstest]
#[case::cold(false)]
#[case::warm(true)]
#[tokio::test]
async fn test_tag_checkout_branch_replacement_after_deserialization(#[case] warm: bool) {
    let dir = TempDir::default();
    let mut root = Dataset::write(id_rows(0, 1), dir.path_str().as_str(), None)
        .await
        .unwrap();
    let mut old = root.create_branch("dev", 1, None).await.unwrap();
    old.append(id_rows(10, 1), None).await.unwrap();
    let saved = lance_table::format::pb::Manifest::from(old.manifest.as_ref()).encode_to_vec();
    root.delete_branch("dev").await.unwrap();
    let mut new = root.create_branch("dev", 1, None).await.unwrap();
    new.append(id_rows(20, 3), None).await.unwrap();
    new.tags().create("pin", 2).await.unwrap();

    let reader = DatasetBuilder::from_uri(new.uri())
        .with_serialized_manifest(&saved)
        .unwrap();
    let selected = if warm {
        let mut restored = reader.clone().load().await.unwrap();
        assert!(restored.manifest_location().e_tag.is_some());
        let listing_scope = |ds: &Dataset| {
            ds.table_state
                .index_listing_cache(&ds.manifest, &ds.index_cache)
                .unwrap()
                .namespace()
        };
        let private = listing_scope(&restored);
        assert_eq!(listing_scope(&restored.clone()), private);
        let independent = reader
            .with_session(restored.session())
            .load()
            .await
            .unwrap();
        assert_ne!(listing_scope(&independent), private);
        assert_ne!(private, restored.index_cache.namespace());
        let (rows, etag) = restored
            .table_state
            .row_visibility_cache(&restored.manifest, &restored.index_cache);
        assert!(etag.is_none());
        assert_eq!(rows.namespace(), private);
        drop(rows);

        let tagged = restored.checkout_version("pin").await.unwrap();
        let numbered = restored.checkout_version(2).await.unwrap();
        assert_eq!(numbered.count_rows(None).await.unwrap(), 4);
        assert_eq!(restored.count_rows(None).await.unwrap(), 2);
        restored.checkout_latest().await.unwrap();
        assert_eq!(restored.count_rows(None).await.unwrap(), 4);
        assert_eq!(listing_scope(&restored), restored.index_cache.namespace());
        tagged
    } else {
        reader.with_tag("pin").load().await.unwrap()
    };
    assert_eq!(
        selected.count_rows(None).await.unwrap(),
        4,
        "pin never selected the serialized branch"
    );
}

#[tokio::test]
async fn test_deleted_branch_cannot_checkout_retained_manifests() {
    let mut root = Dataset::write(
        id_rows(0, 2),
        "memory://",
        Some(WriteParams {
            session: Some(Arc::default()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let mut stale = root.create_branch("exp", 1, None).await.unwrap();
    root.tags().create("snapshot", ("exp", 1)).await.unwrap();
    // Model an interrupted cleanup or an in-flight writer leaving manifests.
    let metadata = branch_contents_path(&root.table_state.base, "exp");
    root.table_state.storage.delete(&metadata).await.unwrap();

    for version in [None, Some(1)] {
        let error = root.checkout_version(("exp", version)).await.unwrap_err();
        assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
        assert!(error.to_string().contains("branch exp"), "{error}");
    }
    let error = root.checkout_version("snapshot").await.unwrap_err();
    assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
    let error = DatasetBuilder::from_uri(root.uri())
        .with_session(root.session())
        .with_branch("exp", None)
        .load()
        .await
        .unwrap_err();
    assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
    let error = DatasetBuilder::from_uri(stale.uri())
        .with_session(root.session())
        .load()
        .await
        .unwrap_err();
    assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
    let error = stale.checkout_latest().await.unwrap_err();
    assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
}

#[derive(Debug)]
struct DeleteBranchOnCommit {
    root: Dataset,
    after_publish: bool,
    inner: AmbiguousCommitHandler,
}

#[lance_derive::async_trait]
impl CommitHandler for DeleteBranchOnCommit {
    async fn commit(
        &self,
        manifest: &mut lance_table::format::Manifest,
        indices: Option<Vec<lance_table::format::IndexMetadata>>,
        base_path: &Path,
        storage: &lance_io::storage::Storage,
        manifest_writer: ManifestWriter,
        naming_scheme: ManifestNamingScheme,
        transaction: Option<lance_table::format::Transaction>,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        if !self.after_publish {
            self.root
                .branches()
                .delete("exp", false)
                .await
                .map_err(CommitError::OtherError)?;
        }
        let result = self
            .inner
            .commit(
                manifest,
                indices,
                base_path,
                storage,
                manifest_writer,
                naming_scheme,
                transaction,
            )
            .await;
        if self.after_publish {
            self.root
                .branches()
                .delete("exp", false)
                .await
                .map_err(CommitError::OtherError)?;
        }
        result
    }
}

#[rstest]
#[case::success(None)]
#[case::ambiguous_conflict(Some(AmbiguousFailure::LandAndConflict))]
#[case::ambiguous_error(Some(AmbiguousFailure::LandAndError))]
#[tokio::test]
async fn test_deleted_branch_during_commit_is_not_acknowledged(
    #[case] failure: Option<AmbiguousFailure>,
    #[values(false, true)] after_publish: bool,
    #[values(false, true)] detached: bool,
) {
    let mut root = Dataset::write(id_rows(0, 2), "memory://", None)
        .await
        .unwrap();
    let stale = root.create_branch("exp", 1, None).await.unwrap();
    let handler = Arc::new(DeleteBranchOnCommit {
        root: root.clone(),
        after_publish,
        inner: AmbiguousCommitHandler::default(),
    });
    if let Some(failure) = failure {
        handler.inner.fail_next(failure);
    }
    let error = CommitBuilder::new(Arc::new(stale))
        .with_commit_handler(handler)
        .with_detached(detached)
        .execute(Transaction::new(
            1,
            Operation::Append { fragments: vec![] },
            None,
        ))
        .await
        .unwrap_err();
    assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
    assert!(error.to_string().contains("branch exp"), "{error}");
    assert!(root.list_branches().await.unwrap().is_empty());
    let error = root.checkout_branch("exp").await.unwrap_err();
    assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
}

#[rstest]
#[tokio::test]
async fn test_deleted_branch_cleanup_failure_keeps_ref_authoritative(
    #[values(false, true)] local: bool,
) {
    let tempdir = TempStrDir::default();
    let uri = if local { tempdir.as_ref() } else { "memory://" };
    let mut root = Dataset::write(id_rows(0, 2), uri, None).await.unwrap();
    root.append(id_rows(2, 1), None).await.unwrap();
    let mut deleted = root.create_branch("a", 2, None).await.unwrap();
    root.create_branch("a/b", 1, None).await.unwrap();
    let mut store = root.table_state.storage.as_ref().clone();
    store.apply_wrapper(&TestBackendWrapper::new(|inner| {
        Arc::new(DirectoryMarkerStore {
            inner,
            marker: deleted.table_state.base.clone(),
            // Force the shared-directory traversal to fail before removing files.
            listings: Arc::new(AtomicUsize::new(1)),
        })
    }));
    root.refs = Refs::new(
        Arc::new(store),
        root.commit_handler(),
        root.branch_location(),
    );

    let error = root.delete_branch("a").await.unwrap_err();
    assert!(matches!(error, Error::IO { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains("shared directory was listed more than once"),
        "{error}"
    );
    assert!(
        deleted
            .table_state
            .storage
            .exists(&deleted.table_state.manifest_location.path)
            .await
            .unwrap()
    );
    assert!(!root.list_branches().await.unwrap().contains_key("a"));
    let error = root.checkout_branch("a").await.unwrap_err();
    assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
    assert!(error.to_string().contains("branch a"), "{error}");
    let error = deleted.append(id_rows(3, 1), None).await.unwrap_err();
    assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
    assert!(error.to_string().contains("branch a"), "{error}");
    let child = root.checkout_branch("a/b").await.unwrap();
    assert_eq!(child.count_rows(None).await.unwrap(), 2);

    // Finish the failed cleanup before reusing the name for a different history.
    root.refs = Refs::new(
        root.table_state.storage.clone(),
        root.commit_handler(),
        root.branch_location(),
    );
    root.force_delete_branch("a").await.unwrap();
    let recreated = root.create_branch("a", 1, None).await.unwrap();
    assert_eq!(recreated.count_rows(None).await.unwrap(), 2);
    let reopened = root.checkout_branch("a").await.unwrap();
    assert_eq!(reopened.count_rows(None).await.unwrap(), 2);
    let child = root.checkout_branch("a/b").await.unwrap();
    assert_eq!(child.count_rows(None).await.unwrap(), 2);
}

#[rstest]
#[case::older_source(1, 2)]
#[case::newer_source(2, 1)]
#[tokio::test]
async fn test_duplicate_branch_creation_preserves_dataset(
    #[case] source_version: u64,
    #[case] conflicting_version: u64,
) {
    let tempdir = TempStrDir::default();
    let data = || {
        gen_batch()
            .col("id", array::step::<Int32Type>())
            .into_reader_rows(RowCount::from(2), BatchCount::from(1))
    };
    let mut dataset = Dataset::write(
        data(),
        &tempdir,
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.append(data(), None).await.unwrap();

    let branch = dataset
        .create_branch("race", source_version, None)
        .await
        .unwrap();
    let expected = branch.scan().try_into_batch().await.unwrap();
    let contents = dataset.branches().get("race").await.unwrap();

    let error = dataset
        .create_branch("race", conflicting_version, None)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::RefConflict { .. }), "{error}");
    assert!(error.to_string().contains("branch race already exists"));

    let branch = dataset.checkout_branch("race").await.unwrap();
    assert_eq!(branch.scan().try_into_batch().await.unwrap(), expected);
    assert_eq!(
        branch
            .versions()
            .await
            .unwrap()
            .iter()
            .map(|version| version.version)
            .collect::<Vec<_>>(),
        vec![source_version]
    );
    assert_eq!(
        serde_json::to_value(dataset.branches().get("race").await.unwrap()).unwrap(),
        serde_json::to_value(contents).unwrap()
    );
}

#[tokio::test]
async fn test_concurrent_branch_creation_preserves_winner() {
    let tempdir = TempStrDir::default();
    let data = gen_batch()
        .col("id", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(4), BatchCount::from(1));
    let mut dataset = Dataset::write(
        data,
        &tempdir,
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.delete("id >= 2").await.unwrap();

    let barrier = Arc::new(Barrier::new(2));
    let handles = (1..=2)
        .map(|version| {
            let mut dataset = dataset.clone();
            let barrier = barrier.clone();
            tokio::spawn(async move {
                barrier.wait().await;
                (version, dataset.create_branch("race", version, None).await)
            })
        })
        .collect::<Vec<_>>();

    let mut successful_version = None;
    let mut conflicts = 0;
    for handle in handles {
        let (version, result) = handle.await.unwrap();
        match result {
            Ok(_) => {
                assert!(successful_version.replace(version).is_none());
            }
            Err(error) => {
                // A concurrent loser can observe either the reserved branch
                // name or the winner's version directory first. Both paths are
                // valid RefConflict outcomes; the winner invariants below are
                // the contract exercised here.
                assert!(matches!(error, Error::RefConflict { .. }), "{error}");
                conflicts += 1;
            }
        }
    }
    assert_eq!(conflicts, 1);
    let successful_version = successful_version.unwrap();
    let branch = dataset.checkout_branch("race").await.unwrap();
    let source = dataset.checkout_version(successful_version).await.unwrap();
    assert_eq!(
        branch.scan().try_into_batch().await.unwrap(),
        source.scan().try_into_batch().await.unwrap()
    );
    assert_eq!(
        branch
            .versions()
            .await
            .unwrap()
            .iter()
            .map(|version| version.version)
            .collect::<Vec<_>>(),
        vec![successful_version]
    );
    let contents = dataset.branches().get("race").await.unwrap();
    assert_eq!(contents.parent_version, successful_version);
    assert_eq!(contents.parent_branch, None);
}

#[rstest]
#[case::failed(AmbiguousFailure::FailOutright)]
#[case::in_flight(AmbiguousFailure::LandAfterError)]
#[tokio::test]
async fn test_failed_branch_clone_retains_reservation_until_explicit_cleanup(
    #[case] failure: AmbiguousFailure,
) {
    let tempdir = TempStrDir::default();
    let handler = Arc::new(AmbiguousCommitHandler::default());
    let data = gen_batch()
        .col("id", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(2), BatchCount::from(1));
    let mut dataset = Dataset::write(
        data,
        &tempdir,
        Some(WriteParams {
            commit_handler: Some(handler.clone()),
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    handler.fail_next(failure);

    let error = dataset.create_branch("retry", 1, None).await.unwrap_err();
    assert!(matches!(error, Error::IO { .. }), "{error}");
    let delayed = failure == AmbiguousFailure::LandAfterError;
    let expected = if delayed {
        "simulated manifest write timeout"
    } else {
        "simulated outright commit failure"
    };
    assert!(error.to_string().contains(expected), "{error}");
    let branches = dataset.list_branches().await.unwrap();
    assert_eq!(branches.len(), 1);
    let reservation = branches.get("retry").unwrap();
    assert_eq!(reservation.parent_version, 1);
    let error = dataset.create_branch("retry", 1, None).await.unwrap_err();
    assert!(matches!(error, Error::RefConflict { .. }), "{error}");
    assert!(error.to_string().contains("branch retry already exists"));

    // Both failures look identical to the caller until the write settles.
    let error = dataset.force_delete_branch("retry").await.unwrap_err();
    assert!(matches!(error, Error::RefConflict { .. }), "{error}");
    assert!(error.to_string().contains("publish-"), "{error}");
    if delayed {
        handler.land_delayed_write().await;
        let landed = dataset.checkout_branch("retry").await.unwrap();
        assert_eq!(
            landed.scan().try_into_batch().await.unwrap(),
            dataset.scan().try_into_batch().await.unwrap()
        );
    }

    // The test owns the only writer and now knows its outcome.
    let store = &dataset.table_state.storage;
    let directory = dataset
        .table_state
        .base
        .clone()
        .join("_refs")
        .join("intents");
    let mut intents = store.list(Some(&directory));
    let marker = intents.try_next().await.unwrap().unwrap().location;
    assert!(intents.try_next().await.unwrap().is_none());
    store.delete(&marker).await.unwrap();
    drop(intents);
    dataset.force_delete_branch("retry").await.unwrap();
    let mut branch = dataset.create_branch("retry", 1, None).await.unwrap();
    assert_eq!(
        branch.scan().try_into_batch().await.unwrap(),
        dataset.scan().try_into_batch().await.unwrap()
    );
    let replacement = dataset.branches().get("retry").await.unwrap();
    assert_ne!(replacement.identifier, reservation.identifier);
    branch.append(id_rows(99, 1), None).await.unwrap();
    assert_eq!(
        dataset.branches().get("retry").await.unwrap().identifier,
        replacement.identifier
    );
    let reopened = dataset.checkout_branch("retry").await.unwrap();
    assert_eq!(
        reopened.scan().try_into_batch().await.unwrap(),
        branch.scan().try_into_batch().await.unwrap()
    );
}

#[rstest]
#[case::lost_conflict_response(AmbiguousFailure::LandAndConflict, false)]
#[case::lost_error_response(AmbiguousFailure::LandAndError, false)]
#[case::unknown_outcome(AmbiguousFailure::LandAndErrorWithoutVerification, false)]
#[case::custom_handler_error(AmbiguousFailure::LandAndError, true)]
#[tokio::test]
async fn test_branch_clone_preserves_landed_commit(
    #[case] failure: AmbiguousFailure,
    #[case] propagate_error: bool,
) {
    let tempdir = TempStrDir::default();
    let handler = Arc::new(AmbiguousCommitHandler::default());
    let mut dataset = Dataset::write(
        id_rows(0, 4),
        &tempdir,
        Some(WriteParams {
            commit_handler: Some(handler.clone()),
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.append(id_rows(10, 2), None).await.unwrap();
    handler
        .propagate_error_after_success
        .store(propagate_error, AtomicOrdering::SeqCst);
    handler.fail_next(failure);

    let result = dataset.create_branch("retry", 2, None).await;
    if failure == AmbiguousFailure::LandAndErrorWithoutVerification {
        let error = result.unwrap_err();
        assert!(error.is_commit_status_unknown(), "{error}");
        assert!(
            error
                .to_string()
                .contains("simulated ambiguous commit failure"),
            "{error}"
        );
        handler.fail_resolve.store(false, AtomicOrdering::SeqCst);
    } else if propagate_error {
        let error = result.unwrap_err();
        assert!(matches!(error, Error::IO { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("simulated ambiguous commit failure"),
            "{error}"
        );
    } else {
        assert_eq!(result.unwrap().version().version, 2);
    }
    assert_eq!(
        dataset
            .branches()
            .get("retry")
            .await
            .unwrap()
            .parent_version,
        2
    );
    let error = dataset.create_branch("retry", 2, None).await.unwrap_err();
    assert!(matches!(error, Error::RefConflict { .. }), "{error}");
    assert!(error.to_string().contains("branch retry already exists"));
    let branch = dataset.checkout_branch("retry").await.unwrap();
    assert_eq!(
        branch.scan().try_into_batch().await.unwrap(),
        dataset.scan().try_into_batch().await.unwrap()
    );
    assert_eq!(branch.versions().await.unwrap().len(), 1);
    if propagate_error {
        // Readback proved the write landed despite the handler error.
        dataset.delete_branch("retry").await.unwrap();
    }
}

#[tokio::test]
async fn test_branch_reservation_uses_replaced_storage() {
    let original = Dataset::write(
        id_rows(0, 2),
        "memory:///table",
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let source = &original.table_state.storage;
    let replacement = Arc::new(Storage::memory());
    let mut files = source.list(Some(&original.table_state.base));
    while let Some(file) = files.try_next().await.unwrap() {
        let bytes = source.read_one_all(&file.location).await.unwrap();
        replacement.put(&file.location, &bytes).await.unwrap();
    }

    // Only the replacement has leftover versions at the destination.
    let leftover = original
        .branch_location()
        .find_branch(Some("candidate"))
        .unwrap()
        .path
        .join("_versions")
        .join("1.manifest");
    replacement.put(&leftover, b"leftover").await.unwrap();
    let rebound = original.with_storage(replacement.clone(), None);
    let error = rebound.reserve_branch("candidate", 1).await.unwrap_err();
    assert!(matches!(error, Error::RefConflict { .. }), "{error}");
    assert!(error.to_string().contains("leftover version data"));
    assert!(original.list_branches().await.unwrap().is_empty());

    replacement.delete(&leftover).await.unwrap();
    let reservation = rebound.reserve_branch("candidate", 1).await.unwrap();
    let contents = rebound.branches().get("candidate").await.unwrap();
    assert_eq!(&contents.identifier, reservation.identifier());
    assert!(original.list_branches().await.unwrap().is_empty());
}

#[tokio::test]
async fn test_reserve_branch_pins_source_until_completion() {
    let tempdir = TempStrDir::default();
    let mut dataset = Dataset::write(
        id_rows(0, 2),
        &tempdir,
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let expected = dataset.scan().try_into_batch().await.unwrap();
    dataset.tags().create("rc", 1).await.unwrap();

    let reservation = dataset.reserve_branch("exp", "rc").await.unwrap();
    assert_eq!(reservation.branch(), "exp");
    assert_eq!(reservation.source_branch(), None);
    assert_eq!(reservation.source_version(), 1);
    let contents = dataset.branches().get("exp").await.unwrap();
    assert_eq!(&contents.identifier, reservation.identifier());
    assert_eq!(contents.parent_version, 1);
    let error = dataset.reserve_branch("exp", 1).await.unwrap_err();
    assert!(matches!(error, Error::RefConflict { .. }), "{error}");

    // Only the ref exists until the reservation is completed.
    assert!(dataset.list_branches().await.unwrap().contains_key("exp"));
    assert!(dataset.checkout_branch("exp").await.is_err());
    let branch_path = dataset
        .branch_location()
        .find_branch(Some("exp"))
        .unwrap()
        .path;
    assert!(
        dataset
            .table_state
            .storage
            .list(Some(&branch_path))
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .is_empty()
    );

    // Moving the tag or the source branch must not change the reserved source.
    dataset.append(id_rows(10, 2), None).await.unwrap();
    dataset.tags().update("rc", 2).await.unwrap();
    let branch = dataset.complete_branch(reservation, None).await.unwrap();
    assert_eq!(branch.scan().try_into_batch().await.unwrap(), expected);
    let branch = dataset.checkout_branch("exp").await.unwrap();
    assert_eq!(branch.scan().try_into_batch().await.unwrap(), expected);
    assert_eq!(
        branch
            .versions()
            .await
            .unwrap()
            .iter()
            .map(|version| version.version)
            .collect::<Vec<_>>(),
        vec![1]
    );
    assert_eq!(
        dataset.branches().get("exp").await.unwrap().identifier,
        contents.identifier
    );
}

#[rstest]
#[case::local(false)]
#[case::file_object_store(true)]
#[tokio::test]
async fn test_delete_with_pending_reservation(#[case] use_storage: bool) {
    let dir = TempDir::default();
    let uri = if use_storage {
        let prefix = if cfg!(windows) { "/" } else { "" };
        format!("file-object-store://{prefix}{}", dir.path_str())
    } else {
        dir.path_str()
    };
    let mut root = Dataset::write(id_rows(0, 1), &uri, None).await.unwrap();
    let expected = root.scan().try_into_batch().await.unwrap();
    let mut target = root.create_branch("a", 1, None).await.unwrap();
    target.append(id_rows(10, 1), None).await.unwrap();
    let reservation = root.reserve_branch("b", 1).await.unwrap();

    root.delete_branch("a").await.unwrap();
    let branches = root.list_branches().await.unwrap();
    assert!(!branches.contains_key("a"));
    assert!(branches.contains_key("b"));
    let error = root.checkout_branch("a").await.unwrap_err();
    assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
    assert!(error.to_string().contains("branch a"), "{error}");
    let replacement = root.create_branch("a", 1, None).await;
    let completed = root.complete_branch(reservation, None).await.unwrap();
    assert_eq!(completed.scan().try_into_batch().await.unwrap(), expected);
    let replacement = replacement.expect("successful deletion must free the name");
    assert_eq!(replacement.versions().await.unwrap().len(), 1);
    assert_eq!(replacement.scan().try_into_batch().await.unwrap(), expected);
}

#[cfg(unix)]
#[tokio::test]
async fn test_delete_with_pending_reservation_through_symlink() {
    let dir = TempDir::default();
    let mut root = Dataset::write(id_rows(0, 1), &dir.path_str(), None)
        .await
        .unwrap();
    let expected = root.scan().try_into_batch().await.unwrap();
    root.create_branch("a", 1, None).await.unwrap();
    let tree = dir.std_path().join("tree");
    let destination = dir.std_path().join("destination");
    std::fs::create_dir(&destination).unwrap();
    std::os::unix::fs::symlink(&destination, tree.join("a/gateway")).unwrap();
    std::os::unix::fs::symlink("a/gateway", tree.join("route")).unwrap();
    let reservation = root.reserve_branch("route/b", 1).await.unwrap();

    let error = root.delete_branch("a").await.unwrap_err();
    assert!(matches!(error, Error::RefConflict { .. }), "{error}");
    assert!(error.to_string().contains("route/b"), "{error}");
    assert_eq!(
        std::fs::canonicalize(tree.join("route")).unwrap(),
        std::fs::canonicalize(&destination).unwrap()
    );
    let completed = root.complete_branch(reservation, None).await.unwrap();
    assert_eq!(completed.scan().try_into_batch().await.unwrap(), expected);
    assert_eq!(
        root.checkout_branch("a")
            .await
            .unwrap()
            .scan()
            .try_into_batch()
            .await
            .unwrap(),
        expected
    );
}

#[cfg(unix)]
#[rstest]
#[case::external(false)]
#[case::nested(true)]
#[tokio::test]
async fn test_delete_with_pending_reservation_and_relocated_versions(#[case] within_branch: bool) {
    let dir = TempDir::default();
    let uri = format!("file-object-store://{}", dir.path_str());
    let mut root = Dataset::write(id_rows(0, 1), &uri, None).await.unwrap();
    let expected = root.scan().try_into_batch().await.unwrap();
    root.create_branch("a", 1, None).await.unwrap();
    let versions = dir.std_path().join("tree/a/_versions");
    let relocated = if within_branch {
        dir.std_path().join("tree/a/nested")
    } else {
        dir.std_path().join("relocated_versions")
    };
    std::fs::rename(&versions, &relocated).unwrap();
    std::os::unix::fs::symlink(&relocated, &versions).unwrap();
    let reservation = root.reserve_branch("b", 1).await.unwrap();

    let error = root.delete_branch("a").await.unwrap_err();
    assert!(matches!(error, Error::RefConflict { .. }), "{error}");
    assert!(error.to_string().contains("_versions"), "{error}");
    assert_eq!(
        root.checkout_branch("a")
            .await
            .unwrap()
            .scan()
            .try_into_batch()
            .await
            .unwrap(),
        expected
    );
    std::fs::remove_file(&versions).unwrap();
    std::fs::rename(relocated, versions).unwrap();
    root.delete_branch("a").await.unwrap();
    root.create_branch("a", 1, None).await.unwrap();
    let completed = root.complete_branch(reservation, None).await.unwrap();
    assert_eq!(completed.scan().try_into_batch().await.unwrap(), expected);
}

#[cfg(unix)]
#[rstest]
#[case::main(false)]
#[case::surviving_branch(true)]
#[tokio::test]
async fn test_delete_with_pending_reservation_and_unresolved_storage(
    #[case] on_branch: bool,
    #[values(false, true)] use_storage: bool,
) {
    let dir = TempDir::default();
    let uri = if use_storage {
        format!("file-object-store://{}", dir.path_str())
    } else {
        dir.path_str()
    };
    let mut root = Dataset::write(id_rows(0, 1), &uri, None).await.unwrap();
    root.create_branch("a", 1, None).await.unwrap();
    let data_dir = if on_branch {
        let mut retained = root.create_branch("retained", 1, None).await.unwrap();
        retained.append(id_rows(1, 1), None).await.unwrap();
        dir.std_path().join("tree/retained/data")
    } else {
        dir.std_path().join("data")
    };
    let alias = data_dir.join("alias");
    std::os::unix::fs::symlink("missing", &alias).unwrap();
    let reservation = root.reserve_branch("b", 1).await.unwrap();

    let error = root.delete_branch("a").await.unwrap_err();
    assert!(matches!(error, Error::RefConflict { .. }), "{error}");
    assert!(error.to_string().contains("retained storage"), "{error}");
    assert_eq!(
        root.checkout_branch("a")
            .await
            .unwrap()
            .count_rows(None)
            .await
            .unwrap(),
        1
    );
    std::fs::remove_file(alias).unwrap();
    root.delete_branch("a").await.unwrap();
    root.create_branch("a", 1, None).await.unwrap();
    let completed = root.complete_branch(reservation, None).await.unwrap();
    assert_eq!(completed.count_rows(None).await.unwrap(), 1);
}

#[tokio::test]
async fn test_reserve_branch_pins_latest_version_of_source_branch() {
    let tempdir = TempStrDir::default();
    let mut dataset = Dataset::write(
        id_rows(0, 2),
        &tempdir,
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let mut dev = dataset.create_branch("dev", 1, None).await.unwrap();
    dev.append(id_rows(10, 2), None).await.unwrap();
    let expected = dev.scan().try_into_batch().await.unwrap();

    let reservation = dataset
        .reserve_branch("child", ("dev", None))
        .await
        .unwrap();
    assert_eq!(reservation.source_branch(), Some("dev"));
    assert_eq!(reservation.source_version(), 2);
    dev.append(id_rows(20, 2), None).await.unwrap();

    let child = dataset.complete_branch(reservation, None).await.unwrap();
    assert_eq!(child.scan().try_into_batch().await.unwrap(), expected);
    let contents = dataset.branches().get("child").await.unwrap();
    assert_eq!(contents.parent_branch.as_deref(), Some("dev"));
    assert_eq!(contents.parent_version, 2);
}

#[rstest]
#[tokio::test]
async fn test_branch_clone_excludes_delete_during_commit(#[values(false, true)] two_phase: bool) {
    let dir = TempStrDir::default();
    let root = Dataset::write(id_rows(0, 2), &dir, None).await.unwrap();
    let mut writer = DatasetBuilder::from_uri(root.uri())
        .with_commit_handler(Arc::new(DeleteBranchOnCommit {
            root: root.clone(),
            after_publish: false,
            inner: AmbiguousCommitHandler::default(),
        }))
        .load()
        .await
        .unwrap();
    // The injected handler propagates the competing delete's error.
    let result = if two_phase {
        let reservation = root.reserve_branch("exp", 1).await.unwrap();
        writer.complete_branch(reservation, None).await
    } else {
        writer.create_branch("exp", 1, None).await
    };
    // A custom handler's failure is ambiguous. Keep protecting the original
    // reservation even after the clone call returns.
    let error = result.unwrap_err();
    assert!(error.is_commit_status_unknown(), "{error}");
    assert!(
        error
            .to_string()
            .contains("branch exp has a conflicting operation"),
        "{error}"
    );
    let delete = root.branches().delete("exp", true).await.unwrap_err();
    assert!(matches!(delete, Error::RefConflict { .. }), "{delete}");
    assert_eq!(root.branches().get("exp").await.unwrap().parent_version, 1);
}

#[tokio::test]
async fn test_complete_branch_rejects_a_removed_or_replaced_reservation() {
    let tempdir = TempStrDir::default();
    let mut dataset = Dataset::write(
        id_rows(0, 2),
        &tempdir,
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.append(id_rows(10, 2), None).await.unwrap();
    let branch_path = dataset
        .branch_location()
        .find_branch(Some("exp"))
        .unwrap()
        .path;

    let abandoned = dataset.reserve_branch("exp", 1).await.unwrap();
    dataset.delete_branch("exp").await.unwrap();
    let error = dataset.complete_branch(abandoned, None).await.unwrap_err();
    assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
    assert!(dataset.list_branches().await.unwrap().is_empty());
    assert!(
        dataset
            .table_state
            .storage
            .list(Some(&branch_path))
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .is_empty()
    );

    let replaced = dataset.reserve_branch("exp", 1).await.unwrap();
    dataset.delete_branch("exp").await.unwrap();
    let replacement = dataset.reserve_branch("exp", 2).await.unwrap();
    let error = dataset.complete_branch(replaced, None).await.unwrap_err();
    assert!(matches!(error, Error::RefConflict { .. }), "{error}");
    assert!(
        dataset
            .table_state
            .storage
            .list(Some(&branch_path))
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        &dataset.branches().get("exp").await.unwrap().identifier,
        replacement.identifier()
    );

    let branch = dataset.complete_branch(replacement, None).await.unwrap();
    assert_eq!(branch.version().version, 2);
    assert_eq!(
        branch.scan().try_into_batch().await.unwrap(),
        dataset.scan().try_into_batch().await.unwrap()
    );
}

#[tokio::test]
async fn test_complete_branch_commits_through_the_completing_handle() {
    let tempdir = TempStrDir::default();
    let dataset = Dataset::write(
        id_rows(0, 2),
        &tempdir,
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let reservation = dataset.reserve_branch("exp", 1).await.unwrap();
    let identifier = reservation.identifier().clone();

    let handler = Arc::new(AmbiguousCommitHandler::default());
    let completer = DatasetBuilder::from_uri(dataset.uri())
        .with_commit_handler(handler.clone())
        .load()
        .await
        .unwrap();
    handler.fail_next(AmbiguousFailure::FailOutright);
    let error = completer
        .complete_branch(reservation, None)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::IO { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains("simulated outright commit failure"),
        "{error}"
    );
    // As with create_branch, a failed clone keeps the reservation.
    assert_eq!(
        dataset.branches().get("exp").await.unwrap().identifier,
        identifier
    );
    assert!(dataset.checkout_branch("exp").await.is_err());
}

#[rstest]
#[case::complete_history(false)]
#[case::missing_first_manifest(true)]
#[tokio::test]
async fn test_create_branch_rejects_orphaned_versions(
    #[case] remove_first_manifest: bool,
    #[values(false, true)] enable_v2_manifest_paths: bool,
) {
    let tempdir = TempStrDir::default();
    let mut dataset = Dataset::write(
        id_rows(0, 4),
        &tempdir,
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let branch_location = dataset.branch_location().find_branch(Some("exp")).unwrap();
    dataset.branches().create("exp", 1, None).await.unwrap();
    // Choose the branch's naming scheme independently of create_branch's default.
    let mut orphan = CommitBuilder::new(branch_location.uri.as_str())
        .with_storage(dataset.table_state.storage.clone())
        .with_commit_handler(dataset.table_state.commit_handler.clone())
        .enable_v2_manifest_paths(enable_v2_manifest_paths)
        .execute(Transaction::new(
            1,
            Operation::Clone {
                is_shallow: true,
                ref_name: None,
                ref_version: 1,
                ref_path: dataset.uri().to_string(),
                branch_name: Some("exp".to_string()),
            },
            None,
        ))
        .await
        .unwrap();
    let first_manifest = orphan.table_state.manifest_location.path.clone();
    orphan.append(id_rows(999, 1), None).await.unwrap();
    // Leave the same storage state as a write racing branch deletion, without
    // depending on whether writes through deleted handles are permitted.
    dataset
        .table_state
        .storage
        .delete(&branch_contents_path(&dataset.table_state.base, "exp"))
        .await
        .unwrap();
    if remove_first_manifest {
        dataset
            .table_state
            .storage
            .delete(&first_manifest)
            .await
            .unwrap();
    }
    dataset.append(id_rows(10, 2), None).await.unwrap();
    let source_version = if remove_first_manifest { 1 } else { 2 };
    let expected = dataset
        .checkout_version(source_version)
        .await
        .unwrap()
        .scan()
        .try_into_batch()
        .await
        .unwrap();

    for _ in 0..2 {
        let error = dataset
            .create_branch("exp", source_version, None)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::RefConflict { .. }), "{error}");
        assert!(error.to_string().contains("exp"), "{error}");
        assert!(error.to_string().contains("_versions"), "{error}");
        assert!(dataset.list_branches().await.unwrap().is_empty());
        assert!(
            dataset
                .table_state
                .storage
                .exists(&orphan.table_state.manifest_location.path)
                .await
                .unwrap()
        );
        assert_eq!(
            dataset
                .table_state
                .storage
                .exists(&first_manifest)
                .await
                .unwrap(),
            !remove_first_manifest
        );
    }

    dataset.force_delete_branch("exp").await.unwrap();
    let recreated = dataset
        .create_branch("exp", source_version, None)
        .await
        .unwrap();
    assert_eq!(recreated.scan().try_into_batch().await.unwrap(), expected);
    assert_eq!(recreated.versions().await.unwrap().len(), 1);
    assert_eq!(recreated.version().version, source_version);
}

#[rstest]
#[case::dot(".".to_string(), Some("'.' segment"))]
#[case::leading_dot_segment("./feature".to_string(), Some("'.' segment"))]
#[case::trailing_dot_segment("feature/.".to_string(), Some("'.' segment"))]
#[case::middle_dot_segment("feature/./child".to_string(), Some("'.' segment"))]
#[case::ascii_boundary("x".repeat(211), None)]
#[case::ascii_too_long("x".repeat(212), Some("maximum is 211 bytes"))]
#[case::reported_name("x".repeat(300), Some("maximum is 211 bytes"))]
#[case::nested_boundary(format!("{}/{}", "x".repeat(101), "y".repeat(105)), None)]
#[case::nested_too_long(format!("{}/{}", "x".repeat(102), "y".repeat(105)), Some("maximum is 211 bytes"))]
#[case::unicode_boundary(format!("{}x", "é".repeat(21)), None)]
#[case::unicode_too_long("é".repeat(22), Some("maximum is 211 bytes"))]
#[tokio::test]
async fn test_create_branch_name_storage_limits(
    #[case] branch_name: String,
    #[case] expected_error: Option<&str>,
) {
    let tempdir = TempStrDir::default();
    let mut dataset = Dataset::write(
        id_rows(0, 2),
        &tempdir,
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let result = dataset.create_branch(&branch_name, 1, None).await;

    if let Some(expected_error) = expected_error {
        let error = result.unwrap_err();
        assert!(matches!(error, Error::InvalidRef { .. }), "{error}");
        assert!(error.to_string().contains(expected_error), "{error}");
        assert!(dataset.list_branches().await.unwrap().is_empty());
        assert!(!std::path::Path::new(tempdir.as_str()).join("tree").exists());
        assert!(
            dataset
                .table_state
                .storage
                .list(Some(&base_branches_contents_path(
                    &dataset.table_state.base
                )))
                .try_collect::<Vec<_>>()
                .await
                .unwrap()
                .is_empty()
        );
    } else {
        let branch = result.unwrap();
        assert_eq!(branch.count_rows(None).await.unwrap(), 2);
        assert_eq!(
            dataset
                .checkout_branch(&branch_name)
                .await
                .unwrap()
                .count_rows(None)
                .await
                .unwrap(),
            2
        );
        assert!(
            dataset
                .list_branches()
                .await
                .unwrap()
                .contains_key(&branch_name)
        );
    }
}

pub(super) async fn memory_config() -> storage::BackendConfig {
    lance_io::storage::providers::memory::MemoryStoreProvider
        .new_backend(Url::parse("memory:///").unwrap(), &StorageParams::default())
        .await
        .unwrap()
}

#[rstest]
#[case::released_local("é".repeat(22), false)]
#[case::storage("x".repeat(300), true)]
#[tokio::test]
async fn test_existing_branch_above_creation_limit(
    #[case] branch_name: String,
    #[case] in_memory: bool,
    #[values(false, true)] force_delete: bool,
) {
    let test_dir = copy_test_data_to_tmp("v14.0.2/long_branch.lance").unwrap();
    let mut dataset = if in_memory {
        // Reopening the clone and its source must resolve to the same memory backend.
        let session = Arc::new(Session::default());
        session.store_registry().insert(
            "memory",
            Arc::new(TestStorageProvider(memory_config().await)),
        );
        let dataset = Dataset::write(
            id_rows(0, 2),
            "memory://",
            Some(WriteParams {
                session: Some(session),
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        create_branch_before_name_check(&dataset, &branch_name).await;
        dataset
    } else {
        Dataset::open(&test_dir.path_str()).await.unwrap()
    };

    assert!(
        dataset
            .list_branches()
            .await
            .unwrap()
            .contains_key(&branch_name)
    );
    assert_eq!(
        dataset
            .branches()
            .get(&branch_name)
            .await
            .unwrap()
            .parent_version,
        1
    );
    let expected = dataset.scan().try_into_batch().await.unwrap();
    let branch = dataset.checkout_branch(&branch_name).await.unwrap();
    assert_eq!(branch.get_fragments().len(), 2);
    assert_eq!(branch.count_rows(None).await.unwrap(), 2);
    assert_eq!(branch.scan().try_into_batch().await.unwrap(), expected);
    let reopened = DatasetBuilder::from_uri(dataset.uri())
        .with_session(dataset.session.clone())
        .with_branch(&branch_name, None)
        .load()
        .await
        .unwrap();
    assert_eq!(reopened.scan().try_into_batch().await.unwrap(), expected);

    let metadata = HashMap::from([("description".to_string(), "existing branch".to_string())]);
    dataset
        .branches()
        .replace_metadata(&branch_name, metadata.clone())
        .await
        .unwrap();
    assert_eq!(
        dataset.branches().get(&branch_name).await.unwrap().metadata,
        metadata
    );

    if force_delete {
        dataset.force_delete_branch(&branch_name).await.unwrap();
    } else {
        dataset.delete_branch(&branch_name).await.unwrap();
    }
    assert!(dataset.list_branches().await.unwrap().is_empty());
    let branch_path = dataset
        .branch_location()
        .find_branch(Some(&branch_name))
        .unwrap()
        .path;
    assert!(
        dataset
            .table_state
            .storage
            .list(Some(&branch_path))
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .is_empty()
    );
    assert_eq!(dataset.scan().try_into_batch().await.unwrap(), expected);
}

#[cfg(feature = "aws")]
#[tokio::test]
async fn test_opendal_hierarchical_branch_lifecycle() {
    let session = Arc::new(Session::default());
    session.store_registry().insert(
        "memory",
        Arc::new(TestStorageProvider(
            Storage::opendal_memory_backend_for_test(),
        )),
    );
    let uri = "memory:///table";
    let mut main = Dataset::write(
        id_rows(0, 2),
        uri,
        Some(WriteParams {
            session: Some(session.clone()),
            store_params: Some(StorageParams {
                backend_wrappers: vec![Arc::new(
                    lance_io::utils::tracking_store::IOTracker::default(),
                )],
                ..Default::default()
            }),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // OpenDAL 0.60 stored this registration under nested physical parts. Seed
    // that key directly, independently of the new branch reservation code.
    let parent = "features/nested";
    let parent_ref = Path::from("table/_refs/branches/features/nested.json");
    let store = main.table_state.storage.clone();
    let manifest_size = store.size(&main.manifest_location().path).await.unwrap();
    let bytes = serde_json::to_vec(&serde_json::json!({
        "parentBranch": null,
        "parentVersion": 1,
        "createAt": 1470000000,
        "manifestSize": manifest_size,
    }))
    .unwrap();
    store.put(&parent_ref, &bytes).await.unwrap();
    clone_branch_tree(&main, parent).await;

    let mut opened = DatasetBuilder::from_uri(uri)
        .with_session(session)
        .with_branch(parent, None)
        .load()
        .await
        .unwrap();
    let expected = main.scan().try_into_batch().await.unwrap();
    assert_eq!(opened.scan().try_into_batch().await.unwrap(), expected);
    assert_eq!(
        main.checkout_branch(parent)
            .await
            .unwrap()
            .manifest()
            .branch
            .as_deref(),
        Some(parent)
    );
    let registered = main.list_branches().await.unwrap();
    let parent_identifier = registered[parent].identifier.clone();
    let metadata = HashMap::from([("owner".into(), "features".into())]);
    main.branches()
        .replace_metadata(parent, metadata.clone())
        .await
        .unwrap();
    let registered_parent = main.branches().get(parent).await.unwrap();
    assert_eq!(registered_parent.metadata, metadata);
    assert_eq!(registered_parent.identifier, parent_identifier);

    let child = opened.create_branch("child", 1, None).await.unwrap();
    assert_eq!(
        main.branches()
            .get("child")
            .await
            .unwrap()
            .parent_branch
            .as_deref(),
        Some(parent)
    );
    assert_eq!(child.scan().try_into_batch().await.unwrap(), expected);
    let error = main.create_branch(parent, 1, None).await.unwrap_err();
    assert!(matches!(error, Error::RefConflict { .. }), "{error}");

    main.delete_branch("child").await.unwrap();
    main.delete_branch(parent).await.unwrap();
    assert!(!store.exists(&parent_ref).await.unwrap());
    assert!(main.list_branches().await.unwrap().is_empty());
    assert_eq!(main.scan().try_into_batch().await.unwrap(), expected);
}

#[tokio::test]
async fn test_list_hierarchical_branches() {
    let data = gen_batch()
        .col("id", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(1), BatchCount::from(1));
    let mut dataset = Dataset::write(data, "memory://", None).await.unwrap();

    dataset.create_branch("release", 1, None).await.unwrap();
    dataset
        .create_branch("features/nested", 1, None)
        .await
        .unwrap();

    // OpenDAL-backed stores such as OSS may decode the '%2F' path part and
    // expose the branch metadata as a nested object during listing.
    let root_path = dataset.refs.root().unwrap().path;
    let encoded_path = branch_contents_path(&root_path, "features/nested");
    let nested_path = Path::parse(format!(
        "{}/features/nested.json",
        base_branches_contents_path(&root_path)
    ))
    .unwrap();
    dataset
        .table_state
        .storage
        .copy(&encoded_path, &nested_path)
        .await
        .unwrap();
    dataset
        .table_state
        .storage
        .delete(&encoded_path)
        .await
        .unwrap();

    let branches = dataset.list_branches().await.unwrap();
    assert_eq!(branches.len(), 2);
    assert!(branches.contains_key("release"));
    assert!(branches.contains_key("features/nested"));
}

#[rstest]
#[case::deleted_ref(true)]
#[case::storage_error(false)]
#[tokio::test]
async fn test_list_branches_with_concurrent_ref_deletion(#[case] is_not_found: bool) {
    let tempdir = TempDir::default();
    let path_prefix = if cfg!(windows) { "/" } else { "" };
    let uri = format!("file-object-store://{path_prefix}{}", tempdir.path_str());
    let data = gen_batch()
        .col("id", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(2), BatchCount::from(1));
    let mut dataset = Dataset::write(
        data,
        &uri,
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.create_branch("deleted", 1, None).await.unwrap();
    dataset.create_branch("retained", 1, None).await.unwrap();

    let deleted_ref = branch_contents_path(&dataset.table_state.base, "deleted");
    let mut policy = ProxyBackendPolicy::new();
    let has_deleted_ref = AtomicBool::new(false);
    policy.set_before_policy(
        "ref_disappears_after_listing",
        Arc::new(move |method, path| {
            if method == "get_opts" && path == &deleted_ref {
                if is_not_found {
                    if !has_deleted_ref.swap(true, AtomicOrdering::SeqCst) {
                        std::fs::remove_file(to_local_path(path)).unwrap();
                    }
                } else {
                    return Err(storage::Error::PermissionDenied {
                        path: path.to_string(),
                        source: "ref cannot be read".into(),
                    }
                    .into());
                }
            }
            Ok(())
        }),
    );
    let mut store = dataset.table_state.storage.as_ref().clone();
    store.apply_wrapper(&BranchTagReadPolicy(Arc::new(Mutex::new(policy))));
    dataset.refs = Refs::new(
        Arc::new(store),
        dataset.commit_handler(),
        dataset.branch_location(),
    );

    let first = dataset.branches().fetch_page(None, Some(1)).await;
    if is_not_found {
        let (page, next) = first.unwrap();
        assert!(page.is_empty());
        assert_eq!(next.as_deref(), Some("deleted"));
        let (page, next) = dataset
            .branches()
            .fetch_page(next.as_deref(), Some(1))
            .await
            .unwrap();
        assert_eq!(page.len(), 1);
        assert_eq!(page[0].0, "retained");
        assert!(next.is_none());
        let branches = dataset.list_branches().await.unwrap();
        assert_eq!(branches.len(), 1);
        assert!(branches.contains_key("retained"));
        let ordered = dataset.branches().list_ordered(None).await.unwrap();
        assert_eq!(ordered.len(), 1);
        assert_eq!(ordered[0].0, "retained");
        dataset.delete_branch("retained").await.unwrap();
        assert!(dataset.list_branches().await.unwrap().is_empty());
        assert!(
            dataset
                .table_state
                .storage
                .list(Some(
                    &dataset
                        .table_state
                        .base
                        .clone()
                        .join("tree")
                        .join("retained")
                ))
                .try_collect::<Vec<_>>()
                .await
                .unwrap()
                .is_empty()
        );
    } else {
        assert!(matches!(first, Err(Error::IO { .. })));
        let error = dataset.list_branches().await.unwrap_err();
        assert!(matches!(error, Error::IO { .. }), "{error}");
        assert!(error.to_string().contains("ref cannot be read"), "{error}");
        let error = dataset.delete_branch("retained").await.unwrap_err();
        assert!(matches!(error, Error::IO { .. }), "{error}");
        assert!(error.to_string().contains("ref cannot be read"), "{error}");
        assert!(
            dataset
                .table_state
                .storage
                .exists(&branch_contents_path(&dataset.table_state.base, "retained"))
                .await
                .unwrap()
        );
    }
}

#[rstest]
#[case::local(false)]
#[case::storage(true)]
#[tokio::test]
async fn test_delete_branch_with_ref_removed_during_cleanup(#[case] use_storage: bool) {
    let tempdir = TempDir::default();
    let uri = if use_storage {
        let path_prefix = if cfg!(windows) { "/" } else { "" };
        format!("file-object-store://{path_prefix}{}", tempdir.path_str())
    } else {
        tempdir.path_str()
    };
    let mut dataset = Dataset::write(
        id_rows(0, 2),
        &uri,
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let branch = dataset.create_branch("deleted", 1, None).await.unwrap();
    let concurrent = dataset.create_branch("concurrent", 1, None).await.unwrap();
    let concurrent_ref = branch_contents_path(&dataset.table_state.base, "concurrent");
    let deleted_ref = branch_contents_path(&dataset.table_state.base, "deleted");
    let mut policy = ProxyBackendPolicy::new();
    let has_deleted_ref = Arc::new(AtomicBool::new(false));
    let has_deleted_ref_for_directory_policy = has_deleted_ref.clone();
    let has_deleted_ref_for_ref_policy = has_deleted_ref.clone();
    let has_removed_concurrent_ref = Arc::new(AtomicBool::new(false));
    let has_removed_concurrent_ref_for_policy = has_removed_concurrent_ref.clone();
    let concurrent_ref_reads = Arc::new(AtomicUsize::new(0));
    let concurrent_ref_reads_for_policy = concurrent_ref_reads.clone();
    let concurrent_base_for_policy = concurrent.table_state.base.clone();
    let concurrent_ref_for_policy = concurrent_ref.clone();
    policy.set_before_policy(
        "target_ref_removed",
        Arc::new(move |method, path| {
            if method == "delete" && path == &deleted_ref {
                has_deleted_ref_for_directory_policy.store(true, AtomicOrdering::SeqCst);
                // The other delete has removed the branch directory but not its ref.
                std::fs::remove_dir_all(to_local_path(&concurrent_base_for_policy)).unwrap();
            }
            Ok(())
        }),
    );
    policy.set_before_policy(
        "concurrent_ref_disappears_before_recheck",
        Arc::new(move |method, path| {
            if method == "get_opts"
                && path == &concurrent_ref_for_policy
                && has_deleted_ref_for_ref_policy.load(AtomicOrdering::SeqCst)
            {
                let reads =
                    concurrent_ref_reads_for_policy.fetch_add(1, AtomicOrdering::SeqCst) + 1;
                // Local file reads bypass the proxy. Object-store refs are read once
                // during the cleanup list before the existence recheck.
                let recheck_read = if use_storage { 2 } else { 1 };
                if reads == recheck_read {
                    std::fs::remove_file(to_local_path(&concurrent_ref_for_policy)).unwrap();
                    has_removed_concurrent_ref_for_policy.store(true, AtomicOrdering::SeqCst);
                }
            }
            Ok(())
        }),
    );
    let mut store = dataset.table_state.storage.as_ref().clone();
    store.apply_wrapper(&BranchTagReadPolicy(Arc::new(Mutex::new(policy))));
    dataset.refs = Refs::new(
        Arc::new(store),
        dataset.commit_handler(),
        dataset.branch_location(),
    );

    assert!(
        dataset
            .table_state
            .storage
            .exists(&branch.table_state.manifest_location.path)
            .await
            .unwrap()
    );
    assert!(
        !dataset
            .table_state
            .storage
            .list(Some(&branch.table_state.base))
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .is_empty()
    );
    dataset.delete_branch("deleted").await.unwrap();
    assert!(has_deleted_ref.load(AtomicOrdering::SeqCst));
    assert!(has_removed_concurrent_ref.load(AtomicOrdering::SeqCst));
    assert!(
        !dataset
            .table_state
            .storage
            .exists(&branch.table_state.manifest_location.path)
            .await
            .unwrap()
    );
    assert!(
        !dataset
            .table_state
            .storage
            .exists(&concurrent_ref)
            .await
            .unwrap()
    );
    assert!(dataset.list_branches().await.unwrap().is_empty());
    assert!(
        dataset
            .table_state
            .storage
            .list(Some(&branch.table_state.base))
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .is_empty()
    );
    assert!(
        dataset
            .table_state
            .storage
            .list(Some(&concurrent.table_state.base))
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .is_empty()
    );
}

#[rstest]
#[case::child("a", "a/b")]
#[case::legacy_parent("a/data", "a")]
#[tokio::test]
async fn test_delete_preserves_branch_created_during_cleanup(
    #[case] deleted: &'static str,
    #[case] created: &'static str,
    #[values(false, true)] use_storage: bool,
    #[values(false, true)] after_cleanup_listing: bool,
) {
    let tempdir = TempDir::default();
    let uri = if use_storage {
        let path_prefix = if cfg!(windows) { "/" } else { "" };
        format!("file-object-store://{path_prefix}{}", tempdir.path_str())
    } else {
        tempdir.path_str()
    };
    let mut dataset = Dataset::write(
        id_rows(0, 2),
        &uri,
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    if deleted == "a/data" {
        create_branch_before_name_check(&dataset, deleted).await;
    } else {
        dataset.create_branch(deleted, 1, None).await.unwrap();
    }

    let reservation = if after_cleanup_listing {
        Some(dataset.reserve_branch("b", 1).await.unwrap())
    } else {
        None
    };
    let mut creator = dataset.clone();
    let (start_tx, start_rx) = std::sync::mpsc::sync_channel(1);
    let (done_tx, done_rx) = std::sync::mpsc::sync_channel(1);
    // The proxy hook is synchronous, so keep the other client on a separate
    // runtime and OS thread rather than blocking the async or CPU pools.
    let creator_thread = std::thread::spawn(move || {
        start_rx.recv_timeout(Duration::from_secs(30)).unwrap();
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async move {
                let mut child = creator.create_branch(created, 1, None).await.unwrap();
                child.append(id_rows(10, 2), None).await.unwrap();
                child
                    .tags()
                    .create("release", child.version().version)
                    .await
                    .unwrap();
                assert_eq!(child.count_rows(None).await.unwrap(), 4);
                done_tx.send(()).unwrap();
            });
    });

    let target = branch_contents_path(&dataset.table_state.base, deleted);
    let pending_ref = branch_contents_path(&dataset.table_state.base, "b");
    let unlink_started = AtomicBool::new(false);
    let pending_reads = AtomicUsize::new(0);
    let done_rx = Mutex::new(done_rx);
    let has_created_child = AtomicBool::new(false);
    let mut policy = ProxyBackendPolicy::new();
    policy.set_before_policy(
        "create_during_delete",
        Arc::new(move |method, path| {
            let start_creator = if method == "delete" && path == &target {
                unlink_started.store(true, AtomicOrdering::SeqCst);
                !after_cleanup_listing
            } else if after_cleanup_listing
                && unlink_started.load(AtomicOrdering::SeqCst)
                && method == "get_opts"
                && path == &pending_ref
            {
                // Rechecking the pending ref happens after cleanup has collected the names.
                // Only file-object-store also opens this ref through the proxy while listing.
                pending_reads.fetch_add(1, AtomicOrdering::SeqCst) == usize::from(use_storage)
            } else {
                false
            };
            if start_creator && !has_created_child.swap(true, AtomicOrdering::SeqCst) {
                start_tx.send(()).unwrap();
                done_rx
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(30))
                    .unwrap();
            }
            Ok(())
        }),
    );
    let mut store = dataset.table_state.storage.as_ref().clone();
    store.apply_wrapper(&BranchTagReadPolicy(Arc::new(Mutex::new(policy))));
    dataset.refs = Refs::new(
        Arc::new(store),
        dataset.commit_handler(),
        dataset.branch_location(),
    );

    dataset.delete_branch(deleted).await.unwrap();
    creator_thread.join().unwrap();
    let branches = dataset.list_branches().await.unwrap();
    assert_eq!(branches.len(), 1 + usize::from(after_cleanup_listing));
    if let Some(reservation) = reservation {
        let independent = dataset.complete_branch(reservation, None).await.unwrap();
        assert_eq!(independent.count_rows(None).await.unwrap(), 2);
        if deleted == "a" {
            dataset.create_branch(deleted, 1, None).await.unwrap();
        }
    }
    assert!(branches.contains_key(created));
    let child = dataset.checkout_version("release").await.unwrap();
    let batch = child.scan().try_into_batch().await.unwrap();
    assert_eq!(
        batch["id"].as_primitive::<Int32Type>().values().as_ref(),
        &[0, 1, 10, 11]
    );
}

/// On a store without directories, deleting `a/b` must not remove a sibling
/// `a/c` created while the delete runs. A sibling created before cleanup's
/// final listing survives the cleanup. A sibling created during removal is
/// refused by the delete's subtree intent and succeeds on retry.
#[rstest]
#[case::before_final_listing(false)]
#[case::during_removal(true)]
#[tokio::test]
async fn test_delete_preserves_sibling_created_during_cleanup(#[case] during_removal: bool) {
    let mut dataset = Dataset::write(id_rows(0, 2), "memory://", None)
        .await
        .unwrap();
    dataset.create_branch("a/b", 1, None).await.unwrap();

    let mut creator = dataset.clone();
    let (start_tx, start_rx) = std::sync::mpsc::sync_channel(1);
    let (done_tx, done_rx) = std::sync::mpsc::sync_channel(1);
    // The proxy hook is synchronous, so keep the other client on a separate
    // runtime and OS thread rather than blocking the async or CPU pools.
    let creator_thread = std::thread::spawn(move || {
        start_rx.recv_timeout(Duration::from_secs(30)).unwrap();
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async move {
                let result = creator.create_branch("a/c", 1, None).await.map(|_| ());
                done_tx.send(()).unwrap();
                result
            })
    });

    let target = branch_contents_path(&dataset.table_state.base, "a/b");
    let tree = dataset.table_state.base.clone().join("tree");
    let unlinked = AtomicBool::new(false);
    let done_rx = Mutex::new(done_rx);
    let has_created_sibling = Arc::new(AtomicBool::new(false));
    let paused = has_created_sibling.clone();
    let mut policy = ProxyBackendPolicy::new();
    // The pause points assume that `delete` unlinks the ref, then registers
    // its subtree intent before the final listing, then removes storage
    // under `tree/` with a `list` or `delete`. `list_with_delimiter` does not
    // reach this hook. The assertion after the delete catches a cleanup that
    // never pauses.
    policy.set_before_policy(
        "create_during_cleanup",
        Arc::new(move |method, path| {
            if method == "delete" && path == &target {
                unlinked.store(true, AtomicOrdering::SeqCst);
                return Ok(());
            }
            let is_pause_point = if during_removal {
                matches!(method, "list" | "delete") && path.prefix_matches(&tree)
            } else {
                method == "put"
                    && path
                        .filename()
                        .is_some_and(|name| name.starts_with("delete-"))
            };
            if unlinked.load(AtomicOrdering::SeqCst)
                && is_pause_point
                && !paused.swap(true, AtomicOrdering::SeqCst)
            {
                start_tx.send(()).unwrap();
                done_rx
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(30))
                    .unwrap();
            }
            Ok(())
        }),
    );
    let mut store = dataset.table_state.storage.as_ref().clone();
    store.apply_wrapper(&BranchTagReadPolicy(Arc::new(Mutex::new(policy))));
    dataset.refs = Refs::new(
        Arc::new(store),
        dataset.commit_handler(),
        dataset.branch_location(),
    );

    dataset.delete_branch("a/b").await.unwrap();
    assert!(
        has_created_sibling.load(AtomicOrdering::SeqCst),
        "cleanup never paused after the ref was unlinked"
    );
    let created = creator_thread.join().unwrap();
    if during_removal {
        let error = created.unwrap_err();
        assert!(matches!(error, Error::RefConflict { .. }), "{error}");
        dataset.create_branch("a/c", 1, None).await.unwrap();
    } else {
        created.unwrap();
    }
    let branches = dataset.list_branches().await.unwrap();
    assert_eq!(branches.keys().collect::<Vec<_>>(), vec!["a/c"]);
    let sibling = dataset.checkout_branch("a/c").await.unwrap();
    assert_eq!(sibling.count_rows(None).await.unwrap(), 2);
}

/// Deleting a nested branch removes everything stored under its directory,
/// including every dataset directory, while its sibling keeps its data.
#[rstest]
#[case::memory("memory")]
#[case::local("local")]
#[case::file_object_store("file-object-store")]
#[tokio::test]
async fn test_delete_branch_removes_all_of_its_storage(#[case] store: &str) {
    use crate::index::DatasetIndexExt;
    use lance_index::{IndexType, scalar::ScalarIndexParams};

    let tempdir = TempDir::default();
    let uri = match store {
        "memory" => "memory://".to_string(),
        "local" => tempdir.path_str(),
        _ => {
            let path_prefix = if cfg!(windows) { "/" } else { "" };
            format!("file-object-store://{path_prefix}{}", tempdir.path_str())
        }
    };
    let mut root = Dataset::write(id_rows(0, 4), &uri, None).await.unwrap();
    root.create_branch("a/c", 1, None).await.unwrap();
    let mut deleted = root.create_branch("a/b", 1, None).await.unwrap();
    deleted.append(id_rows(4, 2), None).await.unwrap();
    deleted.delete("id = 0").await.unwrap();
    deleted
        .create_index(
            &["id"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    // Directories the steps above do not write.
    let base = deleted.table_state.base.clone();
    for directory in ["_blobs", "_fri", "_a1b2c3d4_mem_wal"] {
        root.table_state
            .storage
            .put(&base.clone().join(directory).join("file"), b"x")
            .await
            .unwrap();
    }
    let object_store = root.table_state.storage.clone();
    let list = |prefix: Path| {
        let store = object_store.clone();
        async move {
            store
                .list(Some(&prefix))
                .map_ok(|file| file.location.to_string())
                .try_collect::<Vec<_>>()
                .await
                .unwrap()
        }
    };
    let written = list(base.clone()).await;
    for directory in [
        "data",
        "_versions",
        "_transactions",
        "_deletions",
        "_indices",
    ] {
        let prefix = format!("{base}/{directory}/");
        assert!(
            written.iter().any(|file| file.starts_with(&prefix)),
            "branch a/b should have written {directory}: {written:?}"
        );
    }

    root.delete_branch("a/b").await.unwrap();

    let remaining = list(base.clone()).await;
    assert!(remaining.is_empty(), "a/b left {remaining:?}");
    if store != "memory" {
        let directory = tempdir.std_path().join("tree/a/b");
        assert!(!directory.exists(), "{} remains", directory.display());
    }
    let sibling = root.checkout_branch("a/c").await.unwrap();
    assert_eq!(sibling.count_rows(None).await.unwrap(), 4);
}

#[rstest]
#[case::local(false)]
#[case::storage(true)]
#[tokio::test]
async fn test_concurrent_branch_deletes_and_listing(#[case] use_storage: bool) {
    let tempdir = TempDir::default();
    let uri = if use_storage {
        let path_prefix = if cfg!(windows) { "/" } else { "" };
        format!("file-object-store://{path_prefix}{}", tempdir.path_str())
    } else {
        tempdir.path_str()
    };
    let data = gen_batch()
        .col("id", array::step::<Int32Type>())
        .into_reader_rows(RowCount::from(2), BatchCount::from(1));
    let mut dataset = Dataset::write(
        data,
        &uri,
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    const BRANCH_COUNT: usize = 8;
    for i in 0..BRANCH_COUNT {
        dataset
            .create_branch(&format!("b{i}"), 1, None)
            .await
            .unwrap();
    }
    let barrier = Arc::new(Barrier::new(BRANCH_COUNT + 1));
    let deletes = (0..BRANCH_COUNT).map(|i| {
        let mut dataset = dataset.clone();
        let barrier = barrier.clone();
        async move {
            barrier.wait().await;
            dataset.delete_branch(&format!("b{i}")).await.unwrap();
        }
    });
    let list = async {
        barrier.wait().await;
        for _ in 0..BRANCH_COUNT {
            dataset.list_branches().await.unwrap();
            tokio::task::yield_now().await;
        }
    };
    tokio::join!(futures::future::join_all(deletes), list);
    assert!(dataset.list_branches().await.unwrap().is_empty());
    let files = dataset
        .table_state
        .storage
        .list(Some(&dataset.table_state.base.clone().join("tree")))
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert!(files.is_empty(), "orphaned branch files: {files:?}");
    for i in 0..BRANCH_COUNT {
        let branch = dataset
            .create_branch(&format!("b{i}"), 1, None)
            .await
            .unwrap();
        assert_eq!(branch.count_rows(None).await.unwrap(), 2);
    }
}

#[derive(Debug)]
struct DirectoryMarkerStore {
    inner: Arc<dyn StorageBackend>,
    marker: Path,
    listings: Arc<AtomicUsize>,
}

impl std::fmt::Display for DirectoryMarkerStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DirectoryMarkerStore")
    }
}

#[lance_derive::async_trait]
impl StorageBackend for DirectoryMarkerStore {
    async fn get_ranges(
        &self,
        path: &Path,
        ranges: &[std::ops::Range<u64>],
    ) -> storage::Result<Vec<bytes::Bytes>> {
        self.inner.get_ranges(path, ranges).await
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, storage::Result<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: storage::PaginatedListOptions,
    ) -> storage::Result<storage::PaginatedListResult> {
        self.inner.list_paginated(prefix, options).await
    }

    async fn rename_opts(
        &self,
        from: &Path,
        to: &Path,
        opts: storage::RenameOptions,
    ) -> storage::Result<()> {
        self.inner.rename_opts(from, to, opts).await
    }

    async fn put_opts(
        &self,
        path: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> storage::Result<PutResult> {
        self.inner.put_opts(path, payload, options).await
    }

    async fn put_multipart_opts(
        &self,
        path: &Path,
        options: PutMultipartOptions,
    ) -> storage::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(path, options).await
    }

    async fn get_opts(&self, path: &Path, options: GetOptions) -> storage::Result<GetResult> {
        self.inner.get_opts(path, options).await
    }

    fn delete_stream(
        &self,
        paths: BoxStream<'static, storage::Result<Path>>,
    ) -> BoxStream<'static, storage::Result<Path>> {
        self.inner.delete_stream(paths)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, storage::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> storage::Result<ListResult> {
        let mut entries = self.inner.list_with_delimiter(prefix).await?;
        if prefix == Some(&self.marker) {
            // Fail promptly if cleanup requeues the marker instead of hanging.
            if self.listings.fetch_add(1, AtomicOrdering::SeqCst) > 0 {
                return Err(storage::Error::Generic {
                    store: "DirectoryMarkerStore",
                    source: "shared directory was listed more than once".into(),
                });
            }
            // Hierarchical OpenDAL stores can return the listed directory itself.
            entries.common_prefixes.push(self.marker.clone());
        }
        Ok(entries)
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> storage::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

#[rstest]
#[case::child("a/b", false, false)]
#[case::nested_child("a/b/c", false, false)]
#[case::data_directory("a/data/child", false, true)]
#[case::force("a/b", true, false)]
#[case::sibling("ab", false, false)]
#[tokio::test]
async fn test_delete_branch_with_shared_directory(
    #[case] remaining_branch: &str,
    #[case] force: bool,
    #[case] use_legacy_branch_creation: bool,
    #[values(false, true)] use_storage: bool,
    #[values(false, true)] has_directory_marker: bool,
) {
    let tempdir = TempDir::default();
    let uri = if use_storage {
        let path_prefix = if cfg!(windows) { "/" } else { "" };
        format!("file-object-store://{path_prefix}{}", tempdir.path_str())
    } else {
        tempdir.path_str()
    };
    let data = |start| {
        gen_batch()
            .col("id", array::step_custom::<Int32Type>(start, 1))
            .into_reader_rows(RowCount::from(2), BatchCount::from(1))
    };
    let params = || WriteParams {
        max_rows_per_file: 1,
        ..Default::default()
    };
    let mut dataset = Dataset::write(data(0), &uri, Some(params())).await.unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    let mut deleted = dataset.create_branch("a", 1, None).await.unwrap();
    deleted.append(data(10), Some(params())).await.unwrap();
    if use_legacy_branch_creation {
        create_branch_before_name_check(&dataset, remaining_branch).await;
    } else {
        dataset
            .create_branch(remaining_branch, 1, None)
            .await
            .unwrap();
    }
    let mut remaining = dataset.checkout_branch(remaining_branch).await.unwrap();
    remaining.append(data(20), Some(params())).await.unwrap();

    let marker_listings = has_directory_marker.then(|| {
        let mut store = dataset.table_state.storage.as_ref().clone();
        let listings = Arc::new(AtomicUsize::new(0));
        store.apply_wrapper(&TestBackendWrapper::new(|inner| {
            Arc::new(DirectoryMarkerStore {
                inner,
                marker: deleted.table_state.base.clone(),
                listings: listings.clone(),
            })
        }));
        let store = Arc::new(store);
        dataset.table_state.storage = store.clone();
        dataset.refs = Refs::new(store, dataset.commit_handler(), dataset.branch_location());
        listings
    });
    if force {
        let metadata = branch_contents_path(&dataset.table_state.base, "a");
        dataset.table_state.storage.delete(&metadata).await.unwrap();
        dataset.force_delete_branch("a").await.unwrap();
    } else {
        dataset.delete_branch("a").await.unwrap();
    }
    if let Some(listings) = marker_listings {
        // Cleanup always lists the deleted branch's own directory, once.
        assert_eq!(listings.load(AtomicOrdering::SeqCst), 1);
    }
    let branches = dataset.list_branches().await.unwrap();
    assert_eq!(branches.len(), 1);
    assert!(branches.contains_key(remaining_branch));
    for version in [None, Some(1), Some(2)] {
        let error = dataset.checkout_version(("a", version)).await.unwrap_err();
        assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
        assert!(error.to_string().contains("branch a"), "{error}");
    }
    let files = dataset
        .table_state
        .storage
        .list(Some(&deleted.table_state.base))
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert!(
        files
            .iter()
            .all(|file| file.location.prefix_matches(&remaining.table_state.base))
    );

    let mut recreated = dataset.create_branch("a", 1, None).await.unwrap();
    assert_eq!(recreated.count_rows(None).await.unwrap(), 2);
    recreated.append(data(30), Some(params())).await.unwrap();
    assert_eq!(recreated.count_rows(None).await.unwrap(), 4);

    let mut remaining = dataset.checkout_branch(remaining_branch).await.unwrap();
    remaining.append(data(40), Some(params())).await.unwrap();
    let batch = remaining.scan().try_into_batch().await.unwrap();
    assert_eq!(
        batch["id"].as_primitive::<Int32Type>().values().as_ref(),
        &[0, 1, 20, 21, 40, 41]
    );
}

#[rstest]
#[case::direct(false, false)]
#[case::storage(true, false)]
#[case::rooted(false, true)]
#[tokio::test]
async fn test_delete_branch_preserves_case_aliased_shared_directories(
    #[case] use_storage: bool,
    #[case] is_rooted_store: bool,
) {
    let tempdir = TempDir::default();
    let uri = if use_storage {
        let path_prefix = if cfg!(windows) { "/" } else { "" };
        format!("file-object-store://{path_prefix}{}", tempdir.path_str())
    } else {
        tempdir.path_str()
    };
    let mut root = Dataset::write(id_rows(0, 1), &uri, None).await.unwrap();
    let mut deleted = root.create_branch("a", 1, None).await.unwrap();
    deleted.append(id_rows(10, 1), None).await.unwrap();
    // Exercise physical aliases on case-sensitive hosts as well as Windows.
    #[cfg(unix)]
    if !tempdir.std_path().join("tree/A").exists() {
        std::os::unix::fs::symlink(
            tempdir.std_path().join("tree/a"),
            tempdir.std_path().join("tree/A"),
        )
        .unwrap();
    }
    let mut lower_child = root.create_branch("a/b", 1, None).await.unwrap();
    lower_child.append(id_rows(20, 1), None).await.unwrap();
    let mut case_child = root.create_branch("A/c", 1, None).await.unwrap();
    case_child.append(id_rows(30, 1), None).await.unwrap();
    if is_rooted_store {
        // A provider without native path resolution must preserve ambiguous subtrees.
        let mut store = root.table_state.storage.as_ref().clone();
        store.store_prefix = "file$rooted-test".to_owned();
        assert!(!store.has_direct_local_paths());
        let store = Arc::new(store);
        root.table_state.storage = store.clone();
        root.refs = Refs::new(store, root.commit_handler(), root.branch_location());
    }

    root.delete_branch("a").await.unwrap();

    let branches = root.list_branches().await.unwrap();
    assert_eq!(branches.len(), 2);
    assert!(branches.contains_key("a/b"));
    assert!(branches.contains_key("A/c"));

    for (branch, expected_before, appended, expected_after) in [
        ("a/b", [0, 20], 40, [0, 20, 40]),
        ("A/c", [0, 30], 50, [0, 30, 50]),
    ] {
        let mut dataset = root.checkout_branch(branch).await.unwrap();
        assert_eq!(
            dataset.scan().try_into_batch().await.unwrap()["id"]
                .as_primitive::<Int32Type>()
                .values()
                .as_ref(),
            &expected_before
        );
        dataset.append(id_rows(appended, 1), None).await.unwrap();
        assert_eq!(
            root.checkout_branch(branch)
                .await
                .unwrap()
                .scan()
                .try_into_batch()
                .await
                .unwrap()["id"]
                .as_primitive::<Int32Type>()
                .values()
                .as_ref(),
            &expected_after
        );
    }
}

#[rstest]
#[case::same_name(false, false)]
#[case::alias(true, false)]
#[case::alias_storage(true, true)]
#[tokio::test]
async fn test_delete_branch_preserves_aliased_parent_data(
    #[case] has_alias: bool,
    #[case] use_storage: bool,
) {
    let tempdir = TempDir::default();
    let uri = if use_storage {
        let path_prefix = if cfg!(windows) { "/" } else { "" };
        format!("file-object-store://{path_prefix}{}", tempdir.path_str())
    } else {
        tempdir.path_str()
    };
    let mut root = Dataset::write(id_rows(0, 1), &uri, None).await.unwrap();
    let parent_branch = if has_alias { "A" } else { "a" };
    let mut parent = root.create_branch(parent_branch, 1, None).await.unwrap();
    parent.append(id_rows(10, 1), None).await.unwrap();
    #[cfg(unix)]
    if has_alias && !tempdir.std_path().join("tree/a").exists() {
        std::os::unix::fs::symlink(
            tempdir.std_path().join("tree/A"),
            tempdir.std_path().join("tree/a"),
        )
        .unwrap();
    }
    create_branch_before_name_check(&parent, "a/data").await;
    create_branch_before_name_check(&root, "a/data/x").await;

    root.delete_branch("a/data").await.unwrap();

    let mut parent = Dataset::open(&uri)
        .await
        .unwrap()
        .checkout_branch(parent_branch)
        .await
        .unwrap();
    let batch = parent.scan().try_into_batch().await.unwrap();
    assert_eq!(
        batch["id"].as_primitive::<Int32Type>().values().as_ref(),
        &[0, 10]
    );
    parent.append(id_rows(20, 1), None).await.unwrap();
    assert_eq!(parent.count_rows(None).await.unwrap(), 3);
    assert!(root.list_branches().await.unwrap().contains_key("a/data/x"));
}

#[cfg(unix)]
#[tokio::test]
async fn test_delete_branch_preserves_unicode_aliased_parent_data() {
    let tempdir = TempDir::default();
    let uri = tempdir.path_str();
    let mut root = Dataset::write(id_rows(0, 1), &uri, None).await.unwrap();
    let mut parent = root.create_branch("a", 1, None).await.unwrap();
    parent.append(id_rows(10, 1), None).await.unwrap();

    let versions = tempdir.std_path().join("tree/a/_versions");
    let unicode_alias = tempdir.std_path().join("tree/a/_ver\u{017f}ions");
    if !unicode_alias.exists() {
        std::os::unix::fs::symlink(&versions, &unicode_alias).unwrap();
    }

    let middle_name = "a/_ver\u{017f}ions";
    let mut middle = root.create_branch(middle_name, 1, None).await.unwrap();
    middle.append(id_rows(20, 1), None).await.unwrap();
    let mut leaf = root
        .create_branch("a/_ver\u{017f}ions/x", 1, None)
        .await
        .unwrap();
    leaf.append(id_rows(30, 1), None).await.unwrap();

    root.delete_branch(middle_name).await.unwrap();

    assert!(
        root.list_branches()
            .await
            .unwrap()
            .contains_key("a/_ver\u{017f}ions/x")
    );
    let mut parent = Dataset::open(&uri)
        .await
        .unwrap()
        .checkout_branch("a")
        .await
        .unwrap();
    let batch = parent.scan().try_into_batch().await.unwrap();
    assert_eq!(
        batch["id"].as_primitive::<Int32Type>().values().as_ref(),
        &[0, 10]
    );
    parent.append(id_rows(40, 1), None).await.unwrap();
    assert_eq!(parent.count_rows(None).await.unwrap(), 3);
}

#[cfg(unix)]
#[rstest]
#[case::data("data", "data")]
#[case::unicode_versions("_versions", "_ver\u{017f}ions")]
#[tokio::test]
async fn test_delete_branch_preserves_relocated_parent_data(
    #[case] dataset_dir: &str,
    #[case] alias: &str,
    #[values(false, true)] use_storage: bool,
    #[values(false, true)] has_child: bool,
    #[values(false, true)] has_sibling: bool,
) {
    let tempdir = TempDir::default();
    let uri = if use_storage {
        format!("file-object-store://{}", tempdir.path_str())
    } else {
        tempdir.path_str()
    };
    let mut root = Dataset::write(id_rows(0, 1), &uri, None).await.unwrap();
    let mut parent = root.create_branch("A", 1, None).await.unwrap();
    parent.append(id_rows(10, 1), None).await.unwrap();

    let owned_path = tempdir.std_path().join("tree/A").join(dataset_dir);
    let relocated_path = tempdir.std_path().join("relocated");
    std::fs::rename(&owned_path, &relocated_path).unwrap();
    std::os::unix::fs::symlink(&relocated_path, &owned_path).unwrap();
    let alias_path = tempdir.std_path().join("tree/A").join(alias);
    if !alias_path.exists() {
        std::os::unix::fs::symlink(&owned_path, &alias_path).unwrap();
    }
    if !tempdir.std_path().join("tree/a").exists() {
        std::os::unix::fs::symlink(
            tempdir.std_path().join("tree/A"),
            tempdir.std_path().join("tree/a"),
        )
        .unwrap();
    }
    let deleted_branch = format!("a/{alias}");
    create_branch_before_name_check(&parent, &deleted_branch).await;
    if has_sibling {
        // Keep recursive cleanup rooted at the dataset directory without a child branch.
        root.create_branch("a/sibling", 1, None).await.unwrap();
    }
    let child_branch = format!("{deleted_branch}/x");
    if has_child {
        create_branch_before_name_check(&root, &child_branch).await;
    }

    for after_deletion in [false, true] {
        if after_deletion {
            root.delete_branch(&deleted_branch).await.unwrap();
            let branches = root.list_branches().await.unwrap();
            assert!(!branches.contains_key(&deleted_branch));
            assert!(branches.contains_key("A"));
            assert_eq!(branches.contains_key("a/sibling"), has_sibling);
            assert_eq!(branches.contains_key(&child_branch), has_child);
        }
        let mut parent = Dataset::open(&uri)
            .await
            .unwrap()
            .checkout_branch("A")
            .await
            .unwrap();
        let batch = parent.scan().try_into_batch().await.unwrap();
        assert_eq!(
            batch["id"].as_primitive::<Int32Type>().values().as_ref(),
            &[0, 10]
        );
        if after_deletion {
            parent.append(id_rows(20, 1), None).await.unwrap();
            assert_eq!(parent.count_rows(None).await.unwrap(), 3);
        }
    }
    for branch in [
        has_sibling.then_some("a/sibling"),
        has_child.then_some(child_branch.as_str()),
    ]
    .into_iter()
    .flatten()
    {
        let mut survivor = root.checkout_branch(branch).await.unwrap();
        survivor.append(id_rows(30, 1), None).await.unwrap();
        let batch = survivor.scan().try_into_batch().await.unwrap();
        assert_eq!(
            batch["id"].as_primitive::<Int32Type>().values().as_ref(),
            &[0, 30]
        );
    }
}

#[cfg(unix)]
#[rstest]
#[case::direct_nested(false, true)]
#[case::storage_nested(true, true)]
#[case::direct_alias(false, false)]
#[case::storage_alias(true, false)]
#[tokio::test]
async fn test_delete_branch_preserves_nested_dataset_data(
    #[case] use_storage: bool,
    #[case] relocate_into_deleted: bool,
    #[values(false, true)] deep_alias: bool,
    #[values(false, true)] has_child: bool,
) {
    let tempdir = TempDir::default();
    let uri = if use_storage {
        format!("file-object-store://{}", tempdir.path_str())
    } else {
        tempdir.path_str()
    };
    let mut root = Dataset::write(id_rows(0, 1), &uri, None).await.unwrap();
    let mut parent = root.create_branch("retained", 1, None).await.unwrap();
    parent.append(id_rows(10, 1), None).await.unwrap();
    let mut deleted = root.create_branch("a", 1, None).await.unwrap();
    deleted.append(id_rows(20, 1), None).await.unwrap();
    if has_child {
        root.create_branch("a/b", 1, None).await.unwrap();
    }

    let parent_data = tempdir.std_path().join("tree/retained/data");
    let container = tempdir.std_path().join(if deep_alias {
        "tree/a/container"
    } else {
        "tree/a"
    });
    std::fs::create_dir_all(&container).unwrap();
    let nested_data = container.join("parent-data");
    if relocate_into_deleted {
        std::fs::rename(&parent_data, &nested_data).unwrap();
        std::os::unix::fs::symlink(&nested_data, &parent_data).unwrap();
    } else {
        std::os::unix::fs::symlink(&parent_data, &nested_data).unwrap();
    }

    for after_deletion in [false, true] {
        if after_deletion {
            root.delete_branch("a").await.unwrap();
            assert!(!root.list_branches().await.unwrap().contains_key("a"));
        }
        let mut parent = Dataset::open(&uri)
            .await
            .unwrap()
            .checkout_branch("retained")
            .await
            .unwrap();
        let batch = parent.scan().try_into_batch().await.unwrap();
        assert_eq!(
            batch["id"].as_primitive::<Int32Type>().values().as_ref(),
            &[0, 10]
        );
        if after_deletion {
            parent.append(id_rows(30, 1), None).await.unwrap();
            assert_eq!(parent.count_rows(None).await.unwrap(), 3);
        }
    }
    let error = root.checkout_branch("a").await.unwrap_err();
    assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
    assert!(error.to_string().contains("branch a"), "{error}");
    let mut recreated = root.create_branch("a", 1, None).await.unwrap();
    recreated.append(id_rows(40, 1), None).await.unwrap();
    assert_eq!(recreated.count_rows(None).await.unwrap(), 2);
    if has_child {
        let mut child = root.checkout_branch("a/b").await.unwrap();
        child.append(id_rows(50, 1), None).await.unwrap();
        let batch = child.scan().try_into_batch().await.unwrap();
        assert_eq!(
            batch["id"].as_primitive::<Int32Type>().values().as_ref(),
            &[0, 50]
        );
    }
}

#[cfg(unix)]
#[rstest]
#[case::data("data")]
#[case::versions("_versions")]
#[tokio::test]
async fn test_delete_branch_preserves_aliased_main_dataset(
    #[case] dataset_dir: &str,
    #[values(false, true)] use_storage: bool,
    #[values(false, true)] has_child: bool,
) {
    let tempdir = TempDir::default();
    let uri = if use_storage {
        format!("file-object-store://{}", tempdir.path_str())
    } else {
        tempdir.path_str()
    };
    let mut root = Dataset::write(id_rows(0, 1), &uri, None).await.unwrap();
    root.append(id_rows(10, 1), None).await.unwrap();
    std::fs::create_dir_all(tempdir.std_path().join("tree")).unwrap();
    std::os::unix::fs::symlink(
        tempdir.std_path().join(dataset_dir),
        tempdir.std_path().join("tree/a"),
    )
    .unwrap();
    root.create_branch("a", 1, None).await.unwrap();
    if has_child {
        root.create_branch("a/b", 1, None).await.unwrap();
    }

    for after_deletion in [false, true] {
        if after_deletion {
            root.delete_branch("a").await.unwrap();
            assert!(!root.list_branches().await.unwrap().contains_key("a"));
        }
        let mut main = Dataset::open(&uri).await.unwrap();
        let batch = main.scan().try_into_batch().await.unwrap();
        assert_eq!(
            batch["id"].as_primitive::<Int32Type>().values().as_ref(),
            &[0, 10]
        );
        if after_deletion {
            main.append(id_rows(20, 1), None).await.unwrap();
            let batch = main.scan().try_into_batch().await.unwrap();
            assert_eq!(
                batch["id"].as_primitive::<Int32Type>().values().as_ref(),
                &[0, 10, 20]
            );
        }
    }
    if has_child {
        let mut child = root.checkout_branch("a/b").await.unwrap();
        child.append(id_rows(30, 1), None).await.unwrap();
        let batch = child.scan().try_into_batch().await.unwrap();
        assert_eq!(
            batch["id"].as_primitive::<Int32Type>().values().as_ref(),
            &[0, 30]
        );
    }
}

#[derive(Debug)]
struct GateSpelledRefsStore {
    inner: Arc<dyn StorageBackend>,
    root: Path,
    spelling: &'static str,
}

impl std::fmt::Display for GateSpelledRefsStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GateSpelledRefsStore")
    }
}

#[lance_derive::async_trait]
impl StorageBackend for GateSpelledRefsStore {
    async fn get_ranges(
        &self,
        path: &Path,
        ranges: &[std::ops::Range<u64>],
    ) -> storage::Result<Vec<bytes::Bytes>> {
        self.inner.get_ranges(path, ranges).await
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, storage::Result<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: storage::PaginatedListOptions,
    ) -> storage::Result<storage::PaginatedListResult> {
        self.inner.list_paginated(prefix, options).await
    }

    async fn rename_opts(
        &self,
        from: &Path,
        to: &Path,
        opts: storage::RenameOptions,
    ) -> storage::Result<()> {
        self.inner.rename_opts(from, to, opts).await
    }

    async fn put_opts(
        &self,
        path: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> storage::Result<PutResult> {
        self.inner.put_opts(path, payload, options).await
    }

    async fn put_multipart_opts(
        &self,
        path: &Path,
        options: PutMultipartOptions,
    ) -> storage::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(path, options).await
    }

    async fn get_opts(&self, path: &Path, options: GetOptions) -> storage::Result<GetResult> {
        self.inner.get_opts(path, options).await
    }

    fn delete_stream(
        &self,
        paths: BoxStream<'static, storage::Result<Path>>,
    ) -> BoxStream<'static, storage::Result<Path>> {
        self.inner.delete_stream(paths)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, storage::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> storage::Result<ListResult> {
        let mut entries = self.inner.list_with_delimiter(prefix).await?;
        if prefix == Some(&self.root) {
            for directory in &mut entries.common_prefixes {
                if directory.filename() == Some("_refs") {
                    *directory = self.root.clone().join(self.spelling);
                }
            }
        }
        Ok(entries)
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> storage::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

#[cfg(unix)]
#[rstest]
#[tokio::test]
async fn test_delete_branch_preserves_shared_refs(
    #[values(false, true)] use_storage: bool,
    #[values(false, true)] deep_alias: bool,
    #[values(false, true)] has_child: bool,
) {
    let tempdir = TempDir::default();
    let uri = if use_storage {
        format!("file-object-store://{}", tempdir.path_str())
    } else {
        tempdir.path_str()
    };
    let mut root = Dataset::write(id_rows(0, 1), &uri, None).await.unwrap();
    root.tags().create("checkpoint", 1).await.unwrap();
    let mut survivor = root.create_branch("retained", 1, None).await.unwrap();
    survivor.append(id_rows(10, 1), None).await.unwrap();
    let metadata = HashMap::from([("owner".to_string(), "retained".to_string())]);
    root.refs
        .branches()
        .replace_metadata("retained", metadata.clone())
        .await
        .unwrap();
    root.refs
        .tags()
        .replace_metadata("checkpoint", metadata)
        .await
        .unwrap();
    if !deep_alias {
        std::os::unix::fs::symlink(
            tempdir.std_path().join("_refs"),
            tempdir.std_path().join("tree/a"),
        )
        .unwrap();
    }
    root.create_branch("a", 1, None).await.unwrap();
    if has_child {
        root.create_branch("a/b", 1, None).await.unwrap();
    }
    if deep_alias {
        let container = tempdir.std_path().join("tree/a/container");
        std::fs::create_dir_all(&container).unwrap();
        std::os::unix::fs::symlink(
            tempdir.std_path().join("_refs"),
            container.join("shared-refs"),
        )
        .unwrap();
    }
    let mut expected_branches = root.list_branches().await.unwrap();
    expected_branches.remove("a").unwrap();
    let expected_tags = root.tags().list().await.unwrap();

    root.delete_branch("a").await.unwrap();

    let fresh = Dataset::open(&uri).await.unwrap();
    assert_eq!(
        serde_json::to_value(fresh.list_branches().await.unwrap()).unwrap(),
        serde_json::to_value(expected_branches).unwrap()
    );
    assert_eq!(
        serde_json::to_value(fresh.tags().list().await.unwrap()).unwrap(),
        serde_json::to_value(expected_tags).unwrap()
    );
    let mut survivor = fresh.checkout_branch("retained").await.unwrap();
    survivor.append(id_rows(20, 1), None).await.unwrap();
    let batch = survivor.scan().try_into_batch().await.unwrap();
    assert_eq!(
        batch["id"].as_primitive::<Int32Type>().values().as_ref(),
        &[0, 10, 20]
    );
}

#[cfg(unix)]
#[rstest]
#[case::normal("_refs")]
#[case::uppercase("_REFS")]
#[case::unicode("_ref\u{017f}")]
#[tokio::test]
async fn test_gatekeeper_case_spelled_shared_refs(
    #[case] spelling: &'static str,
    #[values(false, true)] use_storage: bool,
) {
    let tempdir = TempDir::default();
    let uri = if use_storage {
        format!("file-object-store://{}", tempdir.path_str())
    } else {
        tempdir.path_str()
    };
    let mut root = Dataset::write(id_rows(0, 1), &uri, None).await.unwrap();
    root.tags().create("checkpoint", 1).await.unwrap();
    let mut survivor = root.create_branch("retained", 1, None).await.unwrap();
    survivor.append(id_rows(10, 1), None).await.unwrap();
    std::os::unix::fs::symlink(
        tempdir.std_path().join("_refs"),
        tempdir.std_path().join("tree/a"),
    )
    .unwrap();
    root.create_branch("a", 1, None).await.unwrap();
    root.create_branch("a/b", 1, None).await.unwrap();
    let mut expected_branches = root.list_branches().await.unwrap();
    expected_branches.remove("a").unwrap();
    let expected_tags = root.tags().list().await.unwrap();
    assert_eq!(
        Dataset::open(&uri)
            .await
            .unwrap()
            .checkout_branch("retained")
            .await
            .unwrap()
            .scan()
            .try_into_batch()
            .await
            .unwrap()["id"]
            .as_primitive::<Int32Type>()
            .values()
            .as_ref(),
        &[0, 10],
    );

    let mut store = root.table_state.storage.as_ref().clone();
    store.apply_wrapper(&TestBackendWrapper::new(|inner| {
        Arc::new(GateSpelledRefsStore {
            inner,
            root: root.refs.root().unwrap().path,
            spelling,
        })
    }));
    let store = Arc::new(store);
    root.table_state.storage = store.clone();
    root.refs = Refs::new(store, root.commit_handler(), root.branch_location());
    assert!(root.list_branches().await.unwrap().contains_key("retained"));
    root.delete_branch("a").await.unwrap();

    let fresh = Dataset::open(&uri).await.unwrap();
    let branches = fresh.list_branches().await.unwrap();
    let tags = fresh.tags().list().await.unwrap();
    assert_eq!(
        serde_json::to_value(&branches).unwrap(),
        serde_json::to_value(expected_branches).unwrap(),
        "shared branch records lost: {:?}",
        branches.keys().collect::<Vec<_>>(),
    );
    assert_eq!(
        serde_json::to_value(tags).unwrap(),
        serde_json::to_value(expected_tags).unwrap(),
    );
}

#[cfg(unix)]
#[rstest]
#[tokio::test]
async fn test_delete_branch_preserves_nested_blob_target(
    #[values(false, true)] use_storage: bool,
    #[values(false, true)] relocate_owned_child: bool,
    #[values(false, true)] is_file_alias: bool,
    #[values(false, true)] has_child: bool,
) {
    let tempdir = TempDir::default();
    let uri = if use_storage {
        format!("file-object-store://{}", tempdir.path_str())
    } else {
        tempdir.path_str()
    };
    let owned_dir = tempdir.std_path().join("_blobs/nested/deeper");
    std::fs::create_dir_all(&owned_dir).unwrap();
    std::fs::write(owned_dir.join("payload.blob"), b"payload").unwrap();
    let mut values = crate::blob::BlobDescriptorArrayBuilder::new("blob");
    values
        .push(crate::blob::BlobDescriptor::Managed {
            base_id: None,
            uri: "_blobs/nested/deeper/payload.blob".to_string(),
            offset: 0,
            size: 7,
        })
        .unwrap();
    let (field, values) = values.finish().unwrap().into_parts();
    let schema = Arc::new(crate::dataset::blob::test_util::managed_blob_schema(vec![
        field,
    ]));
    let batch = RecordBatch::try_new(schema.clone(), vec![values]).unwrap();
    let mut root = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    root.create_branch("a", 1, None).await.unwrap();
    if has_child {
        root.create_branch("a/b", 1, None).await.unwrap();
    }
    let container = tempdir.std_path().join("tree/a/container");
    std::fs::create_dir_all(&container).unwrap();
    let target = container.join("blob-payload");
    let owned_path = if is_file_alias {
        owned_dir.join("payload.blob")
    } else {
        owned_dir
    };
    if relocate_owned_child {
        std::fs::rename(&owned_path, &target).unwrap();
        std::os::unix::fs::symlink(&target, &owned_path).unwrap();
    } else {
        std::os::unix::fs::symlink(&owned_path, &target).unwrap();
    }
    std::os::unix::fs::symlink(
        tempdir.std_path().join("_blobs"),
        tempdir.std_path().join("_blobs/cycle"),
    )
    .unwrap();
    for after_deletion in [false, true] {
        if after_deletion {
            root.delete_branch("a").await.unwrap();
        }
        let fresh = Arc::new(Dataset::open(&uri).await.unwrap());
        let handles = fresh.take_blobs_by_indices(&[0], "blob").await.unwrap();
        let bytes = handles[0].as_ref().unwrap().read().await.unwrap();
        assert_eq!(bytes.as_ref(), b"payload");
    }
}

#[cfg(unix)]
#[tokio::test]
async fn test_delete_branch_preserves_symlink_routed_child_namespace() {
    let tempdir = TempDir::default();
    let uri = tempdir.path_str();
    let mut root = Dataset::write(id_rows(0, 1), &uri, None).await.unwrap();
    let mut parent = root.create_branch("p", 1, None).await.unwrap();
    parent.append(id_rows(10, 2), None).await.unwrap();
    let mut removed = root.create_branch("a", 1, None).await.unwrap();
    removed.append(id_rows(20, 1), None).await.unwrap();

    let data_path = tempdir.std_path().join("tree/p/data");
    let relocated_data = tempdir.std_path().join("relocated-data");
    std::fs::rename(&data_path, &relocated_data).unwrap();
    std::os::unix::fs::symlink(&relocated_data, &data_path).unwrap();
    let route = tempdir.std_path().join("tree/a/b");
    std::os::unix::fs::symlink(&relocated_data, &route).unwrap();

    let mut child = root.create_branch("a/b/x", 1, None).await.unwrap();
    child.append(id_rows(30, 1), None).await.unwrap();

    root.delete_branch("a").await.unwrap();

    assert!(route.is_symlink(), "the surviving branch route was removed");
    assert!(root.list_branches().await.unwrap().contains_key("a/b/x"));
    let parent = Dataset::open(&uri)
        .await
        .unwrap()
        .checkout_branch("p")
        .await
        .unwrap();
    assert_eq!(
        parent.scan().try_into_batch().await.unwrap()["id"]
            .as_primitive::<Int32Type>()
            .values()
            .as_ref(),
        &[0, 10, 11]
    );
    let child = Dataset::open(&uri)
        .await
        .unwrap()
        .checkout_branch("a/b/x")
        .await
        .unwrap();
    assert_eq!(
        child.scan().try_into_batch().await.unwrap()["id"]
            .as_primitive::<Int32Type>()
            .values()
            .as_ref(),
        &[0, 30]
    );
    match Dataset::open(&uri)
        .await
        .unwrap()
        .checkout_version(("a", None))
        .await
    {
        Err(Error::RefNotFound { .. }) => {}
        Err(error) => panic!("unexpected checkout error: {error}"),
        Ok(still_readable) => panic!(
            "deleted branch is still readable: {:?}",
            still_readable.scan().try_into_batch().await.unwrap()["id"]
                .as_primitive::<Int32Type>()
                .values()
                .as_ref()
        ),
    }
}

#[tokio::test]
async fn test_branch() {
    let tempdir = TempDir::default();
    let test_uri = tempdir.path_str();
    let data_storage_version = LanceFileVersion::Stable;

    // Generate consistent test data batches
    let generate_data = |prefix: &str, start_id: i32, row_count: u64| {
        gen_batch()
            .col("id", array::step_custom::<Int32Type>(start_id, 1))
            .col("value", array::fill_utf8(format!("{prefix}_data")))
            .into_reader_rows(RowCount::from(row_count), BatchCount::from(1))
    };

    // Reusable dataset writer with configurable mode
    async fn write_dataset(
        uri: &str,
        data_reader: impl RecordBatchReader + Send + 'static,
        mode: WriteMode,
        version: LanceFileVersion,
    ) -> Dataset {
        let params = WriteParams {
            max_rows_per_file: 100,
            max_rows_per_group: 20,
            data_storage_version: Some(version),
            mode,
            ..Default::default()
        };
        Dataset::write(data_reader, uri, Some(params))
            .await
            .unwrap()
    }

    // Unified dataset scanning and row counting
    async fn collect_rows(dataset: &Dataset) -> (usize, Vec<RecordBatch>) {
        let batches = dataset
            .scan()
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        (batches.iter().map(|b| b.num_rows()).sum(), batches)
    }

    // Phase 1: Create empty dataset, write data batch 1, create branch1 based on version_number, write data batch 2
    let mut dataset = write_dataset(
        &test_uri,
        generate_data("batch1", 0, 50),
        WriteMode::Create,
        data_storage_version,
    )
    .await;

    let original_version = dataset.version().version;
    assert_eq!(original_version, 1);

    // Create branch1 on the latest version and write data batch 2
    let mut branch1_dataset = dataset
        .create_branch("branch1", original_version, None)
        .await
        .unwrap();
    assert_eq!(
        branch1_dataset.table_state.uri,
        format!("{}/tree/branch1", test_uri)
    );

    branch1_dataset = write_dataset(
        branch1_dataset.uri(),
        generate_data("batch2", 50, 30),
        WriteMode::Append,
        data_storage_version,
    )
    .await;

    // Phase 2: Create branch2 based on branch1's latest version_number, write data batch 3
    let mut branch2_dataset = branch1_dataset
        .create_branch(
            "dev/branch2",
            ("branch1", branch1_dataset.version().version),
            None,
        )
        .await
        .unwrap();
    assert_eq!(
        branch2_dataset.table_state.uri,
        format!("{}/tree/dev/branch2", test_uri)
    );

    branch2_dataset = write_dataset(
        branch2_dataset.uri(),
        generate_data("batch3", 80, 20),
        WriteMode::Append,
        data_storage_version,
    )
    .await;

    // Phase 3: Create a tag on branch2, the actual tag content is under root dataset
    // create branch3 based on that tag, write data batch 4
    branch2_dataset
        .tags()
        .create("tag1", ("dev/branch2", branch2_dataset.version().version))
        .await
        .unwrap();

    let mut branch3_dataset = branch2_dataset
        .create_branch("feature/nathan/branch3", "tag1", None)
        .await
        .unwrap();
    assert_eq!(
        branch3_dataset.table_state.uri,
        format!("{}/tree/feature/nathan/branch3", test_uri)
    );

    branch3_dataset = write_dataset(
        branch3_dataset.uri(),
        generate_data("batch4", 100, 25),
        WriteMode::Append,
        data_storage_version,
    )
    .await;

    // Verify data correctness and independence of each branch
    // Main branch only has data 1 (50 rows)
    let main_dataset = Dataset::open(&test_uri).await.unwrap();
    let (main_rows, _) = collect_rows(&main_dataset).await;
    assert_eq!(main_rows, 50); // only batch1
    assert_eq!(main_dataset.version().version, 1);
    let main_versions = main_dataset.version_refs().await.unwrap();
    assert_eq!(
        main_versions
            .iter()
            .map(|version| version.version)
            .collect::<Vec<_>>(),
        vec![1]
    );
    assert_eq!(
        main_dataset.latest_version_id().await.unwrap(),
        main_versions.last().unwrap().version
    );

    // branch1 has data 1 + 2 (80 rows)
    let updated_branch1 = Dataset::open(branch1_dataset.uri()).await.unwrap();
    let (branch1_rows, _) = collect_rows(&updated_branch1).await;
    assert_eq!(branch1_rows, 80); // batch1+batch2
    assert_eq!(updated_branch1.version().version, 2);
    // Only the branch registration should be read, regardless of history length.
    let storage = &updated_branch1.table_state.storage;
    storage.io_stats_incremental();
    updated_branch1
        .table_view()
        .ensure_branch_exists()
        .await
        .unwrap();
    let registration = storage.io_stats_incremental().read_bytes;
    assert!(registration > 0);
    let branch1_versions = updated_branch1.version_refs().await.unwrap();
    assert_eq!(storage.io_stats_incremental().read_bytes, registration);
    assert_eq!(updated_branch1.count_versions().await.unwrap(), 2);
    assert_eq!(storage.io_stats_incremental().read_bytes, registration);
    assert_eq!(
        branch1_versions
            .iter()
            .map(|version| version.version)
            .collect::<Vec<_>>(),
        vec![1, 2]
    );
    assert_eq!(
        updated_branch1.latest_version_id().await.unwrap(),
        branch1_versions.last().unwrap().version
    );

    // branch2 has data 1 + 2 + 3 (100 rows)
    let updated_branch2 = Dataset::open(branch2_dataset.uri()).await.unwrap();
    let (branch2_rows, _) = collect_rows(&updated_branch2).await;
    assert_eq!(branch2_rows, 100); // batch1+batch2+batch3
    assert_eq!(updated_branch2.version().version, 3);

    // branch3 has data 1 + 2 + 3 + 4 (125 rows)
    let updated_branch3 = Dataset::open(branch3_dataset.uri()).await.unwrap();
    let (branch3_rows, _) = collect_rows(&updated_branch3).await;
    assert_eq!(branch3_rows, 125); // batch1+batch2+batch3+batch4
    assert_eq!(updated_branch3.version().version, 4);

    // Use list_branches to get branch list and verify each field of branch_content
    let branches = dataset.list_branches().await.unwrap();
    assert_eq!(branches.len(), 3);
    assert!(branches.contains_key("branch1"));
    assert!(branches.contains_key("dev/branch2"));
    assert!(branches.contains_key("feature/nathan/branch3"));

    // Verify branch1 content
    let branch1_content = branches.get("branch1").unwrap();
    assert_eq!(branch1_content.parent_branch, None); // Created based on main branch
    assert_eq!(branch1_content.parent_version, 1);
    assert!(branch1_content.create_at > 0);
    assert!(branch1_content.manifest_size > 0);

    // Verify branch2 content
    let branch2_content = branches.get("dev/branch2").unwrap();
    assert_eq!(branch2_content.parent_branch.as_deref().unwrap(), "branch1");
    assert_eq!(branch2_content.parent_version, 2);
    assert!(branch2_content.create_at > 0);
    assert!(branch2_content.manifest_size > 0);
    assert!(branch2_content.create_at >= branch1_content.create_at);

    // Verify branch3 content
    let branch3_content = branches.get("feature/nathan/branch3").unwrap();
    // Created based on tag pointed to branch2
    assert_eq!(
        branch3_content.parent_branch.as_deref().unwrap(),
        "dev/branch2"
    );
    assert_eq!(branch3_content.parent_version, 3);
    assert!(branch3_content.create_at > 0);
    assert!(branch3_content.manifest_size > 0);
    assert!(branch3_content.create_at >= branch2_content.create_at);

    // Verify checkout_branch
    let checkout_branch1 = main_dataset.checkout_branch("branch1").await.unwrap();
    let checkout_branch2 = checkout_branch1
        .checkout_branch("dev/branch2")
        .await
        .unwrap();
    let checkout_branch2_tag = checkout_branch1.checkout_version("tag1").await.unwrap();
    let checkout_branch3 = checkout_branch2_tag
        .checkout_branch("feature/nathan/branch3")
        .await
        .unwrap();
    let checkout_branch3_at_version3 = checkout_branch2
        .checkout_version(("feature/nathan/branch3", 3))
        .await
        .unwrap();
    assert_eq!(checkout_branch3.version().version, 4);
    assert_eq!(checkout_branch3_at_version3.version().version, 3);
    assert_eq!(checkout_branch2.version().version, 3);
    assert_eq!(checkout_branch2_tag.version().version, 3);
    assert_eq!(checkout_branch1.version().version, 2);
    assert_eq!(checkout_branch3.count_rows(None).await.unwrap(), 125);
    assert_eq!(
        checkout_branch3_at_version3.count_rows(None).await.unwrap(),
        100
    );
    assert_eq!(checkout_branch2.count_rows(None).await.unwrap(), 100);
    assert_eq!(checkout_branch2_tag.count_rows(None).await.unwrap(), 100);
    assert_eq!(checkout_branch1.count_rows(None).await.unwrap(), 80);
    assert_eq!(
        checkout_branch3.manifest.branch.as_deref().unwrap(),
        "feature/nathan/branch3"
    );
    assert_eq!(
        checkout_branch3_at_version3
            .manifest
            .branch
            .as_deref()
            .unwrap(),
        "feature/nathan/branch3"
    );
    assert_eq!(
        checkout_branch2.manifest.branch.as_deref().unwrap(),
        "dev/branch2"
    );
    assert_eq!(
        checkout_branch2_tag.manifest.branch.as_deref().unwrap(),
        "dev/branch2"
    );
    assert_eq!(
        checkout_branch1.manifest.branch.as_deref().unwrap(),
        "branch1"
    );

    // Opening a branch version that main does not have (main only has version 1)
    // must resolve the version on the branch chain.
    let branch_version_open = DatasetBuilder::from_uri(&test_uri)
        .with_branch("feature/nathan/branch3", Some(3))
        .load()
        .await
        .unwrap();
    assert_eq!(
        branch_version_open.manifest.branch.as_deref(),
        Some("feature/nathan/branch3")
    );
    assert_eq!(branch_version_open.version().version, 3);
    assert_eq!(
        branch_version_open.count_rows(None).await.unwrap(),
        checkout_branch3_at_version3.count_rows(None).await.unwrap()
    );
    // A version the branch does not have is still an error, not its latest version.
    let err = DatasetBuilder::from_uri(&test_uri)
        .with_branch("feature/nathan/branch3", Some(99))
        .load()
        .await
        .unwrap_err();
    assert!(matches!(err, Error::DatasetNotFound { .. }), "{err}");
    assert!(err.to_string().contains("feature/nathan/branch3"), "{err}");

    // From the branch's own directory, an older version of that branch is checked out on it.
    let branch_dir_open = DatasetBuilder::from_uri(branch1_dataset.uri())
        .with_branch("branch1", Some(1))
        .load()
        .await
        .unwrap();
    assert_eq!(branch_dir_open.manifest.branch.as_deref(), Some("branch1"));
    assert_eq!(branch_dir_open.version().version, 1);
    assert_eq!(branch_dir_open.count_rows(None).await.unwrap(), 50);

    // Opening at a branch-pointing tag through the builder must check out the
    // tag's branch chain, not main's chain at the tag's version number.
    let tag_open = DatasetBuilder::from_uri(&test_uri)
        .with_tag("tag1")
        .load()
        .await
        .unwrap();
    assert_eq!(tag_open.manifest.branch.as_deref(), Some("dev/branch2"));
    assert_eq!(tag_open.version().version, 3);
    assert_eq!(tag_open.count_rows(None).await.unwrap(), 100);

    // Opening a branch URI with a tag pointing to a non-latest version on that same branch must check out the tag's version.
    main_dataset
        .tags()
        .create("tag_branch1_v1", ("branch1", 1))
        .await
        .unwrap();
    let branch_tag_open = DatasetBuilder::from_uri(branch1_dataset.uri())
        .with_tag("tag_branch1_v1")
        .load()
        .await
        .unwrap();
    assert_eq!(branch_tag_open.manifest.branch.as_deref(), Some("branch1"));
    assert_eq!(branch_tag_open.version().version, 1);
    assert_eq!(branch_tag_open.count_rows(None).await.unwrap(), 50);

    // Malformed branch names are rejected at the boundary
    for bad_name in ["", "branch1/"] {
        let err = main_dataset
            .checkout_version((Some(bad_name), None::<u64>))
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::InvalidRef { .. }),
            "checkout of {:?} must be rejected as InvalidRef, got: {}",
            bad_name,
            err
        );
        let err = DatasetBuilder::from_uri(&test_uri)
            .with_branch(bad_name, None)
            .load()
            .await
            .unwrap_err();
        assert!(
            matches!(err, Error::InvalidRef { .. }),
            "open of {:?} must be rejected as InvalidRef, got: {}",
            bad_name,
            err
        );
    }

    // "main" stays a valid spelling of the main branch on checkout; the JNI
    // bindings construct Ref::Version(Some("main"), _) directly.
    let main_by_name = checkout_branch1.checkout_branch("main").await.unwrap();
    assert_eq!(main_by_name.manifest.branch, None);
    assert_eq!(main_by_name.version().version, 1);
    let main_by_ref = checkout_branch1
        .checkout_version(crate::dataset::refs::Ref::Version(
            Some("main".to_string()),
            None,
        ))
        .await
        .unwrap();
    assert_eq!(main_by_ref.manifest.branch, None);

    // A checkout whose resolved manifest is not on the requested branch must
    // error loudly instead of handing back another branch's data: reserve a
    // branch name but stage main's manifest there instead of cloning it.
    let staged_manifest = main_dataset.manifest_location().path.clone();
    let staged_copy = Path::parse(format!(
        "{}/tree/ghost/_versions/{}",
        test_uri,
        staged_manifest.filename().unwrap()
    ))
    .unwrap();
    main_dataset
        .table_state
        .storage
        .copy(&staged_manifest, &staged_copy)
        .await
        .unwrap();
    main_dataset
        .branches()
        .create("ghost", 1, None)
        .await
        .unwrap();
    let err = main_dataset.checkout_branch("ghost").await.unwrap_err();
    assert!(
        err.to_string().contains("resolved a manifest belonging to"),
        "expected the branch-mismatch guardrail, got: {}",
        err
    );
    main_dataset
        .table_state
        .storage
        .remove_dir_all(Path::parse(format!("{}/tree/ghost", test_uri)).unwrap())
        .await
        .unwrap();
    main_dataset
        .table_state
        .storage
        .delete(&branch_contents_path(
            &main_dataset.table_state.base,
            "ghost",
        ))
        .await
        .unwrap();

    let mut dataset = main_dataset;
    // Finally delete all branches
    assert!(matches!(
        dataset.delete_branch("branch1").await,
        Err(Error::RefConflict { message: _ })
    ));
    // Test deleting zombie branch
    let root_location = dataset.refs.root().unwrap();
    let branch_file = branch_contents_path(&root_location.path, "feature/nathan/branch3");
    dataset
        .table_state
        .storage
        .delete(&branch_file)
        .await
        .unwrap();
    // Now "feature/nathan/branch3" is a zombie branch
    // Use delete_branch to verify if the directory is cleaned up
    dataset
        .force_delete_branch("feature/nathan/branch3")
        .await
        .unwrap();
    let cleaned_path = Path::parse(format!("{}/tree/feature", test_uri)).unwrap();
    assert!(
        !dataset
            .table_state
            .storage
            .exists(&cleaned_path)
            .await
            .unwrap()
    );

    dataset.tags().delete("tag1").await.unwrap();
    dataset.tags().delete("tag_branch1_v1").await.unwrap();
    dataset.delete_branch("dev/branch2").await.unwrap();
    dataset.delete_branch("branch1").await.unwrap();

    // Verify list_branches is empty
    let branches_after_delete = dataset.list_branches().await.unwrap();
    assert!(branches_after_delete.is_empty());

    // Verify branch directories are all deleted cleanly
    let test_path = tempdir.obj_path();
    let branches = dataset
        .table_state
        .storage
        .read_dir(test_path.clone().join("tree"))
        .await
        .unwrap();
    assert!(branches.is_empty());
}

/// Delays every read under `_versions/` and records how many are in flight at once.
///
/// Also counts the manifest entries each listing actually yields, which is what a
/// consumer can stop early on; the store may still have materialized every key.
#[derive(Debug, Default)]
struct ManifestReadProbe {
    reject_if_match: bool,
    omit_listing_etag: bool,
    omit_body_etag: bool,
    replacement: Option<Arc<ManifestReplacement>>,
    spill_replacement: Option<Arc<SpillManifestReplacement>>,
    interrupt_if_match: Arc<AtomicBool>,
    in_flight: Arc<AtomicUsize>,
    peak_in_flight: Arc<AtomicUsize>,
    manifest_gets: Arc<AtomicUsize>,
    manifest_lists: Arc<AtomicUsize>,
    listed_manifests: Arc<AtomicUsize>,
    get_gate: Option<Arc<ManifestGetGate>>,
    fail_manifest_list: bool,
}

impl lance_io::storage::BackendWrapper for ManifestReadProbe {
    fn wrap(&self, _prefix: &str, original: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend> {
        Arc::new(ManifestReadProbeStore {
            inner: original,
            reject_if_match: self.reject_if_match,
            omit_listing_etag: self.omit_listing_etag,
            omit_body_etag: self.omit_body_etag,
            replacement: self.replacement.clone(),
            spill_replacement: self.spill_replacement.clone(),
            interrupt_if_match: self.interrupt_if_match.clone(),
            in_flight: self.in_flight.clone(),
            peak_in_flight: self.peak_in_flight.clone(),
            manifest_gets: self.manifest_gets.clone(),
            manifest_lists: self.manifest_lists.clone(),
            listed_manifests: self.listed_manifests.clone(),
            get_gate: self.get_gate.clone(),
            fail_manifest_list: self.fail_manifest_list,
        })
    }
}

#[derive(Debug)]
struct ManifestReplacement {
    path: Path,
    staged_file: String,
    replace_at: usize,
    guarded_reads: AtomicUsize,
}

#[derive(Debug)]
struct SpillManifestReplacement {
    path: Path,
    staged_file: String,
    full_reads: AtomicUsize,
    reads_after_replacement: AtomicUsize,
}

#[derive(Debug, Default)]
struct ManifestGetGate {
    path: Path,
    was_started: AtomicBool,
    started: Notify,
    resume: Notify,
    resume_after_get: Option<Path>,
    wait_for_start: Option<Path>,
    deny_get: bool,
    wrap_not_found: bool,
}

struct InFlightManifestRead<'a>(&'a AtomicUsize);

impl Drop for InFlightManifestRead<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, AtomicOrdering::SeqCst);
    }
}

#[derive(Debug)]
struct ManifestReadProbeStore {
    inner: Arc<dyn StorageBackend>,
    reject_if_match: bool,
    omit_listing_etag: bool,
    omit_body_etag: bool,
    replacement: Option<Arc<ManifestReplacement>>,
    spill_replacement: Option<Arc<SpillManifestReplacement>>,
    interrupt_if_match: Arc<AtomicBool>,
    in_flight: Arc<AtomicUsize>,
    peak_in_flight: Arc<AtomicUsize>,
    manifest_gets: Arc<AtomicUsize>,
    manifest_lists: Arc<AtomicUsize>,
    listed_manifests: Arc<AtomicUsize>,
    get_gate: Option<Arc<ManifestGetGate>>,
    fail_manifest_list: bool,
}

impl std::fmt::Display for ManifestReadProbeStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ManifestReadProbeStore")
    }
}

#[lance_derive::async_trait]
impl StorageBackend for ManifestReadProbeStore {
    async fn get_ranges(
        &self,
        path: &Path,
        ranges: &[std::ops::Range<u64>],
    ) -> storage::Result<Vec<bytes::Bytes>> {
        self.inner.get_ranges(path, ranges).await
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, storage::Result<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: storage::PaginatedListOptions,
    ) -> storage::Result<storage::PaginatedListResult> {
        self.inner.list_paginated(prefix, options).await
    }

    async fn rename_opts(
        &self,
        from: &Path,
        to: &Path,
        opts: storage::RenameOptions,
    ) -> storage::Result<()> {
        self.inner.rename_opts(from, to, opts).await
    }

    async fn put_opts(
        &self,
        path: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> storage::Result<PutResult> {
        self.inner.put_opts(path, payload, options).await
    }

    async fn put_multipart_opts(
        &self,
        path: &Path,
        options: PutMultipartOptions,
    ) -> storage::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(path, options).await
    }

    async fn get_opts(&self, path: &Path, options: GetOptions) -> storage::Result<GetResult> {
        if !path.as_ref().contains("_versions/") {
            return self.inner.get_opts(path, options).await;
        }
        let is_head = options.head;
        if !is_head {
            self.manifest_gets.fetch_add(1, AtomicOrdering::SeqCst);
        }
        let spill_replacement = self.spill_replacement.as_ref().filter(|r| &r.path == path);
        if let Some(replacement) = spill_replacement
            && replacement.full_reads.load(AtomicOrdering::SeqCst) > 0
        {
            replacement
                .reads_after_replacement
                .fetch_add(1, AtomicOrdering::SeqCst);
        }
        if self.reject_if_match && options.if_match.is_some() {
            return Err(storage::Error::NotSupported {
                source: "conditional reads unavailable".into(),
            });
        }
        if options.if_match.is_some()
            && let Some(replacement) = &self.replacement
            && path == &replacement.path
            && replacement
                .guarded_reads
                .fetch_add(1, AtomicOrdering::SeqCst)
                == replacement.replace_at
        {
            std::fs::rename(&replacement.staged_file, to_local_path(path)).map_err(Error::from)?;
        }
        if options.if_match.is_some() && self.interrupt_if_match.swap(false, AtomicOrdering::SeqCst)
        {
            let mut result = self.inner.get_opts(path, options).await?;
            result.payload = storage::GetResultPayload::Stream(
                futures::stream::once(async {
                    Err(storage::Error::Generic {
                        store: "ManifestReadProbe",
                        source: "interrupted download".into(),
                    })
                })
                .boxed(),
            );
            return Ok(result);
        }
        let in_flight = self.in_flight.fetch_add(1, AtomicOrdering::SeqCst) + 1;
        let _in_flight = InFlightManifestRead(&self.in_flight);
        self.peak_in_flight
            .fetch_max(in_flight, AtomicOrdering::SeqCst);
        if let Some(gate) = &self.get_gate
            && !is_head
        {
            if gate.wait_for_start.as_ref() == Some(path) {
                gate.started.notified().await;
            }
            if &gate.path == path && !gate.was_started.swap(true, AtomicOrdering::SeqCst) {
                gate.started.notify_one();
                gate.resume.notified().await;
                if gate.deny_get {
                    return Err(storage::Error::PermissionDenied {
                        path: path.to_string(),
                        source: "manifest read denied by test probe".into(),
                    });
                }
            }
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
        let omit_etag = if is_head {
            self.omit_listing_etag
        } else {
            self.omit_body_etag
        };
        let full_get = !is_head && options.range.is_none() && options.suffix.is_none();
        let result = self
            .inner
            .get_opts(path, options)
            .await
            .map_err(|error| {
                if matches!(error, storage::Error::NotFound { .. })
                    && self
                        .get_gate
                        .as_ref()
                        .is_some_and(|gate| gate.wrap_not_found && &gate.path == path)
                {
                    storage::Error::Generic {
                        store: "ManifestReadProbe",
                        source: Box::new(error),
                    }
                } else {
                    error
                }
            })
            .and_then(|mut result| {
                if omit_etag {
                    result.meta.e_tag = None;
                }
                if full_get
                    && let Some(replacement) = spill_replacement
                    && replacement.full_reads.fetch_add(1, AtomicOrdering::SeqCst) == 0
                {
                    std::fs::rename(&replacement.staged_file, to_local_path(path))
                        .map_err(Error::from)?;
                }
                Ok(result)
            });
        if let Some(gate) = &self.get_gate
            && !is_head
            && gate.resume_after_get.as_ref() == Some(path)
        {
            gate.resume.notify_one();
        }
        result
    }

    fn delete_stream(
        &self,
        paths: BoxStream<'static, storage::Result<Path>>,
    ) -> BoxStream<'static, storage::Result<Path>> {
        self.inner.delete_stream(paths)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, storage::Result<ObjectMeta>> {
        if let Some(prefix) = prefix.filter(|path| path.filename() == Some("_versions")) {
            self.manifest_lists.fetch_add(1, AtomicOrdering::SeqCst);
            if self.fail_manifest_list {
                let error = storage::Error::NotFound {
                    path: prefix.to_string(),
                    source: "manifest listing failed in test probe".into(),
                };
                return futures::stream::iter([Err(error)]).boxed();
            }
        }
        let listed_manifests = self.listed_manifests.clone();
        let omit_listing_etag = self.omit_listing_etag;
        self.inner
            .list(prefix)
            .map(move |mut entry| {
                // Count the entries `list_manifests` accepts, not every key in the
                // directory, and only once the stream yields them.
                if entry
                    .as_ref()
                    .is_ok_and(|meta| ManifestLocation::try_from(meta.clone()).is_ok())
                {
                    listed_manifests.fetch_add(1, AtomicOrdering::SeqCst);
                    if omit_listing_etag && let Ok(meta) = &mut entry {
                        meta.e_tag = None;
                    }
                }
                entry
            })
            .boxed()
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> storage::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> storage::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

#[rstest]
#[case::same_etag(false, false)]
#[case::missing_get_etag(false, true)]
#[case::missing_listing_etag(true, false)]
#[tokio::test]
async fn test_catch_up_fallback_after_table_recreation(
    #[case] omit_listing_etag: bool,
    #[case] omit_body_etag: bool,
) {
    let dir = TempDir::default();
    let prefix = if cfg!(windows) { "/" } else { "" };
    let uri = format!("file-object-store://{prefix}{}", dir.path_str());
    let mut original = Dataset::write(id_rows(0, 1), &uri, None).await.unwrap();
    original.append(id_rows(1, 1), None).await.unwrap();
    let old_transaction = original.read_transaction().await.unwrap().unwrap();
    let old_key =
        ManifestTransactionKey::new(&original.table_state.storage, original.manifest_location())
            .unwrap();
    let session = original.session.clone();
    std::fs::remove_dir_all(dir.std_path()).unwrap();

    let mut recreated = Dataset::write(id_rows(10, 1), &uri, None).await.unwrap();
    recreated.append(id_rows(11, 1), None).await.unwrap();
    let new_transaction = recreated.read_transaction().await.unwrap().unwrap();
    assert_ne!(new_transaction.uuid, old_transaction.uuid);
    assert!(recreated.manifest_location().e_tag.is_some());
    let base = DatasetBuilder::from_uri(&uri)
        .with_session(session)
        .with_version(1)
        .load()
        .await
        .unwrap()
        .with_backend_wrappers([Arc::new(ManifestReadProbe {
            reject_if_match: true,
            omit_listing_etag,
            omit_body_etag,
            ..Default::default()
        }) as Arc<dyn lance_io::storage::BackendWrapper>]);
    let new_key = ManifestTransactionKey::new(
        &recreated.table_state.storage,
        recreated.manifest_location(),
    )
    .unwrap();
    let cache = &base.table_state.metadata_cache;
    assert_eq!(
        cache.get_with_key(&old_key).await.unwrap().uuid,
        old_transaction.uuid
    );
    assert!(cache.get_with_key(&new_key).await.is_none());

    let (latest, transactions) =
        load_and_sort_new_transactions(&base, TransactionReadSource::SessionCache)
            .await
            .unwrap();
    assert_eq!(transactions.len(), 1);
    assert_eq!(transactions[0].0, 2);
    assert_eq!(transactions[0].1.uuid, new_transaction.uuid);
    let is_tokenless = omit_listing_etag || omit_body_etag;
    assert_eq!(latest.manifest_location().e_tag.is_none(), is_tokenless);
    assert_eq!(
        latest.read_transaction().await.unwrap().unwrap().uuid,
        new_transaction.uuid
    );
    assert_eq!(
        cache.get_with_key(&old_key).await.unwrap().uuid,
        old_transaction.uuid
    );
    assert!(cache.get_with_key(&new_key).await.is_none());
}

#[cfg(unix)]
#[rstest]
#[case::before_tail(0)]
#[case::before_inline_section(1)]
#[tokio::test]
async fn test_catch_up_refuses_replaced_manifest_generation(
    #[case] replace_at: usize,
    #[values(false, true)] cache_disabled: bool,
) {
    let dir = TempDir::default();
    let uri = format!("file-object-store://{}", dir.path_str());
    let mut root = Dataset::write(id_rows(0, 1), &uri, None).await.unwrap();
    let mut dev = root.create_branch("dev", 1, None).await.unwrap();
    dev.append(
        id_rows(1, 1),
        Some(WriteParams {
            disable_transaction_file: true,
            transaction_properties: Some(Arc::new(HashMap::from([(
                "padding".into(),
                "a".repeat(8192),
            )]))),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let listed = dev.manifest_location().clone();
    let replacement = dev.table_state.base.clone().join("replacement.manifest");
    let mut manifest = dev.manifest().clone();
    let mut transaction = dev.read_transaction().await.unwrap().unwrap();
    transaction.uuid = uuid::Uuid::new_v4().to_string();
    let replacement_write = lance_table::io::commit::write_manifest_file_to_path(
        &dev.table_state.storage,
        &mut manifest,
        None,
        &replacement,
        Some(
            lance_table::format::pb::Transaction::try_from(&transaction)
                .unwrap()
                .into(),
        ),
    )
    .await
    .unwrap();
    assert_eq!(Some(replacement_write.size as u64), listed.size);
    let path = listed.path.clone();
    let replacement_file = to_local_path(&replacement);
    let original_bytes = std::fs::read(to_local_path(&path)).unwrap();
    const BLOCK_SIZE: usize = 2048;
    let tail_start = original_bytes.len() - BLOCK_SIZE;
    let offset = lance_io::utils::read_metadata_offset(&original_bytes.into()).unwrap();
    assert!(dev.manifest().transaction_section.unwrap() < tail_start && tail_start <= offset);

    let base = DatasetBuilder::from_uri(&uri)
        .with_metadata_cache_size_bytes(if cache_disabled { 0 } else { 1 << 20 })
        .with_store_params(StorageParams {
            block_size: Some(BLOCK_SIZE),
            ..Default::default()
        })
        .with_branch("dev", Some(1))
        .load()
        .await
        .unwrap();
    let replacement = Arc::new(ManifestReplacement {
        path,
        staged_file: replacement_file,
        replace_at,
        guarded_reads: AtomicUsize::new(0),
    });
    let base = base.with_backend_wrappers([Arc::new(ManifestReadProbe {
        replacement: Some(replacement.clone()),
        ..Default::default()
    }) as Arc<dyn lance_io::storage::BackendWrapper>]);
    let error = load_and_sort_new_transactions(&base, TransactionReadSource::SessionCache)
        .await
        .unwrap_err();
    assert!(
        !std::path::Path::new(&replacement.staged_file).exists(),
        "the replacement must have run"
    );
    assert!(matches!(error, Error::CommitConflict { .. }), "{error}");
    assert!(error.to_string().contains("changed during commit catch-up"));
    let key = ManifestTransactionKey::new(&base.table_state.storage, &listed).unwrap();
    assert!(
        base.table_state
            .metadata_cache
            .get_with_key(&key)
            .await
            .is_none()
    );
}

#[tokio::test]
async fn test_catch_up_cache_hit_pins_latest_transaction() {
    let base = Dataset::write(id_rows(0, 1), "memory://", None)
        .await
        .unwrap();
    let mut writer = base.clone();
    writer.append(id_rows(1, 1), None).await.unwrap();
    let (held, transactions) =
        load_and_sort_new_transactions(&base, TransactionReadSource::SessionCache)
            .await
            .unwrap();
    let transaction = &transactions[0].1;
    let mut stale = (**transaction).clone();
    stale.uuid = uuid::Uuid::new_v4().to_string();
    let stale = Arc::new(stale);
    let cache = &base.table_state.metadata_cache;
    let key =
        ManifestTransactionKey::new(&held.table_state.storage, held.manifest_location()).unwrap();
    cache.insert_with_key(&key, stale.clone()).await;

    let (latest, transactions) =
        load_and_sort_new_transactions(&base, TransactionReadSource::SessionCache)
            .await
            .unwrap();
    assert!(Arc::ptr_eq(&latest.manifest, &held.manifest));
    assert_eq!(transactions[0].1.uuid, transaction.uuid);
    assert_eq!(cache.get_with_key(&key).await.unwrap().uuid, stale.uuid);
    assert_eq!(
        latest.read_transaction().await.unwrap().unwrap().uuid,
        transaction.uuid
    );
}

#[cfg(unix)]
#[rstest]
#[case::buffered(2048, true)]
#[case::spilled(128, true)]
#[case::verified(128, false)]
#[tokio::test]
async fn test_catch_up_pins_index_section(#[case] block_size: usize, #[case] tokenless: bool) {
    use crate::index::DatasetIndexExt;
    use lance_index::{IndexType, scalar::ScalarIndexParams};

    let dir = TempDir::default();
    let uri = format!("file-object-store://{}", dir.path_str());
    let base = Dataset::write(id_rows(0, 2), &uri, None).await.unwrap();
    let mut writer = base.clone();
    let original = writer
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("first".into()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let transaction = writer.read_transaction().await.unwrap().unwrap();
    let replacement = writer.table_state.base.clone().join("replacement.manifest");
    let mut manifest = writer.manifest().clone();
    let mut replacement_index = original.clone();
    replacement_index.uuid = uuid::Uuid::new_v4();
    let replacement_uuid = replacement_index.uuid;
    lance_table::io::commit::write_manifest_file_to_path(
        &writer.table_state.storage,
        &mut manifest,
        Some(vec![replacement_index]),
        &replacement,
        Some(
            lance_table::format::pb::Transaction::try_from(&transaction)
                .unwrap()
                .into(),
        ),
    )
    .await
    .unwrap();
    let base = DatasetBuilder::from_uri(&uri)
        .with_block_size(block_size)
        .with_index_cache_size_bytes(if tokenless { 0 } else { 1 << 20 })
        .with_version(1)
        .load()
        .await
        .unwrap()
        .with_backend_wrappers([Arc::new(ManifestReadProbe {
            reject_if_match: tokenless,
            omit_body_etag: tokenless,
            ..Default::default()
        }) as Arc<dyn lance_io::storage::BackendWrapper>]);
    let ordinary = base.checkout_version(2).await.unwrap();
    let (latest, _) = load_and_sort_new_transactions(&base, TransactionReadSource::SessionCache)
        .await
        .unwrap();
    assert_eq!(latest.manifest_location().e_tag.is_none(), tokenless);
    // Keep the catch-up snapshot alive while an ordinary handle fills the
    // shared listing key from a different publication of the same version.
    ordinary.index_cache.clear().await;
    std::fs::rename(
        to_local_path(&replacement),
        to_local_path(&writer.manifest_location().path),
    )
    .unwrap();
    let ordinary_entries = ordinary
        .table_view()
        .to_table()
        .load_index_metadata()
        .await
        .unwrap();
    assert_eq!(ordinary_entries[0].uuid, replacement_uuid);
    let entries = latest
        .table_view()
        .to_table()
        .load_index_metadata()
        .await
        .unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].uuid, original.uuid);
    assert!(
        latest
            .table_state
            .index_listing_cache(&latest.manifest, &latest.index_cache)
            .is_none()
    );
}

#[tokio::test]
async fn test_catch_up_append_without_conditional_get_or_index_cache() {
    use crate::index::DatasetIndexExt;
    use lance_index::{IndexType, scalar::ScalarIndexParams};

    let session = Arc::new(crate::session::Session::new(0, 1 << 20, Default::default()));
    let mut stale = Dataset::write(
        id_rows(0, 2),
        "memory://",
        Some(WriteParams {
            session: Some(session),
            ..Default::default()
        }),
    )
    .await
    .unwrap()
    .with_backend_wrappers([Arc::new(ManifestReadProbe {
        reject_if_match: true,
        ..Default::default()
    }) as Arc<dyn lance_io::storage::BackendWrapper>]);
    let mut writer = stale.clone();
    let original = writer
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("retained".into()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    assert!(writer.manifest_location().e_tag.is_some());

    stale.append(id_rows(2, 1), None).await.unwrap();
    assert_eq!(stale.version().version, 3);
    assert_eq!(stale.count_rows(None).await.unwrap(), 3);
    let entries = stale.load_indices().await.unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].uuid, original.uuid);
}

#[rstest]
#[case::unsupported(true)]
#[case::interrupted(false)]
#[tokio::test]
async fn test_tag_checkout_branch_replacement_conditional_read(#[case] unsupported: bool) {
    let mut root = Dataset::write(id_rows(0, 1), "memory://", None)
        .await
        .unwrap();
    let mut dev = root.create_branch("dev", 1, None).await.unwrap();
    dev.append(
        id_rows(1, 1),
        Some(WriteParams {
            disable_transaction_file: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dev.tags().create("pin", 2).await.unwrap();
    assert!(
        root.checkout_version(("dev", 2))
            .await
            .unwrap()
            .manifest_location()
            .e_tag
            .is_some()
    );
    let interrupted = Arc::new(AtomicBool::new(!unsupported));
    let probe = ManifestReadProbe {
        reject_if_match: unsupported,
        interrupt_if_match: interrupted.clone(),
        ..Default::default()
    };
    let wrapped = root.with_backend_wrappers(vec![
        Arc::new(probe) as Arc<dyn lance_io::storage::BackendWrapper>
    ]);
    let pinned = wrapped.checkout_version("pin").await.unwrap();
    assert_eq!(pinned.manifest_location().e_tag.is_none(), unsupported);
    assert!(!interrupted.load(AtomicOrdering::SeqCst));
    assert_eq!(
        pinned.read_transaction().await.unwrap().unwrap().uuid,
        dev.read_transaction().await.unwrap().unwrap().uuid
    );
}

#[tokio::test]
async fn test_versions_reads_manifests_concurrently() {
    const VERSIONS: i32 = 12;

    let mut dataset = Dataset::write(id_rows(0, 1), "memory://", None)
        .await
        .unwrap();
    for i in 1..VERSIONS {
        dataset.append(id_rows(i, 1), None).await.unwrap();
    }

    let probe = Arc::new(ManifestReadProbe::default());
    let dataset = dataset.with_backend_wrappers(vec![
        probe.clone() as Arc<dyn lance_io::storage::BackendWrapper>
    ]);
    // LANCE_IO_THREADS can legitimately reduce the window to one, so overlap is
    // only required when the effective window permits it.
    let effective_window = dataset.table_state.storage.io_parallelism();
    let versions = dataset.versions().await.unwrap();

    let ids: Vec<u64> = versions.iter().map(|v| v.version).collect();
    assert_eq!(ids, (1..=VERSIONS as u64).collect::<Vec<_>>());

    let peak_in_flight = probe.peak_in_flight.load(AtomicOrdering::SeqCst);
    let max_in_flight = (VERSIONS as usize).min(effective_window);
    assert!(
        peak_in_flight > 0,
        "no manifest reads were observed through the probe"
    );
    assert!(
        peak_in_flight <= max_in_flight,
        "observed {peak_in_flight} concurrent manifest reads, but at most \
         {max_in_flight} are expected for {VERSIONS} versions with an effective window of \
         {effective_window}"
    );
    if effective_window > 1 {
        assert!(
            peak_in_flight > 1,
            "manifests were read one at a time despite an effective window of {effective_window}"
        );
    }
}

/// A descending page on a lexically ordered store with V2 manifest names stops
/// consuming the listing once the page is filled.
#[tokio::test]
async fn test_versions_descending_page_stops_listing_early() {
    let dataset = write_versions("memory://", 5, true).await;
    let probe = Arc::new(ManifestReadProbe::default());
    let dataset = dataset.with_backend_wrappers(vec![
        probe.clone() as Arc<dyn lance_io::storage::BackendWrapper>
    ]);

    probe.listed_manifests.store(0, AtomicOrdering::SeqCst);
    let page = dataset
        .versions_with_options(1, Some(2), true)
        .await
        .unwrap();
    assert_eq!(version_ids(&page), vec![4, 3]);
    assert_eq!(
        probe.listed_manifests.load(AtomicOrdering::SeqCst),
        3,
        "a descending page of 2 at offset 1 should stop after 3 manifest entries"
    );

    probe.listed_manifests.store(0, AtomicOrdering::SeqCst);
    let page = dataset.versions_before(4, Some(2)).await.unwrap();
    assert_eq!(version_ids(&page), vec![3, 2]);
    assert_eq!(probe.listed_manifests.load(AtomicOrdering::SeqCst), 4);

    // A zero limit returns without listing at all.
    probe.listed_manifests.store(0, AtomicOrdering::SeqCst);
    assert!(
        dataset
            .versions_before(4, Some(0))
            .await
            .unwrap()
            .is_empty()
    );
    assert!(
        dataset
            .versions_with_options(0, Some(0), true)
            .await
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        probe.listed_manifests.load(AtomicOrdering::SeqCst),
        0,
        "a zero limit must not list any manifest"
    );

    // Ascending pages select from the full history, so they enumerate it.
    probe.listed_manifests.store(0, AtomicOrdering::SeqCst);
    let page = dataset
        .versions_with_options(3, Some(2), false)
        .await
        .unwrap();
    assert_eq!(version_ids(&page), vec![4, 5]);
    assert_eq!(
        probe.listed_manifests.load(AtomicOrdering::SeqCst),
        5,
        "an ascending page must enumerate every manifest location"
    );
}

/// When the listing cannot stop early (V1 names, or a store whose listing is not
/// lexically ordered) the descending page still selects the same versions, but it
/// consumes the whole directory in order to sort it.
#[rstest]
#[case::v1_naming(false, false)]
#[case::local_store(true, true)]
#[tokio::test]
async fn test_versions_descending_page_enumerates_all_when_it_cannot_stop_early(
    #[case] local_store: bool,
    #[case] enable_v2_manifest_paths: bool,
) {
    let temp_dir = TempStrDir::default();
    let uri = if local_store {
        temp_dir.as_str().to_string()
    } else {
        "memory://".to_string()
    };
    let dataset = write_versions(&uri, 5, enable_v2_manifest_paths).await;
    let probe = Arc::new(ManifestReadProbe::default());
    let dataset = dataset.with_backend_wrappers(vec![
        probe.clone() as Arc<dyn lance_io::storage::BackendWrapper>
    ]);
    let context =
        format!("local_store={local_store}, enable_v2_manifest_paths={enable_v2_manifest_paths}");

    probe.listed_manifests.store(0, AtomicOrdering::SeqCst);
    let page = dataset
        .versions_with_options(1, Some(2), true)
        .await
        .unwrap();
    assert_eq!(version_ids(&page), vec![4, 3], "{context}");
    assert_eq!(
        probe.listed_manifests.load(AtomicOrdering::SeqCst),
        5,
        "the page is selected by sorting, so every entry is consumed: {context}"
    );
}

fn version_ids(versions: &[crate::dataset::Version]) -> Vec<u64> {
    versions.iter().map(|version| version.version).collect()
}

#[cfg_attr(coverage, coverage(off))]
async fn write_timestamped_manifests(versions: impl IntoIterator<Item = (u64, u64)>) -> Dataset {
    let dataset = Dataset::write(
        id_rows(0, 1),
        "memory://",
        Some(WriteParams {
            enable_v2_manifest_paths: true,
            store_params: Some(StorageParams {
                io_parallelism: Some(64),
                ..Default::default()
            }),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let mut manifest = dataset.manifest().clone();
    for (version, seconds) in versions {
        manifest.version = version;
        manifest.timestamp_nanos = u128::from(seconds) * 1_000_000_000;
        write_manifest_file_to_path(
            &dataset.table_state.storage,
            &mut manifest,
            None,
            &history_manifest_path(&dataset, version),
            None,
        )
        .await
        .unwrap();
    }
    dataset
}

#[cfg_attr(coverage, coverage(off))]
fn history_manifest_path(dataset: &Dataset, version: u64) -> Path {
    ManifestNamingScheme::V2.manifest_path(&dataset.table_state.base, version)
}

#[rstest]
#[case::no_match(10, None)]
#[case::equal_timestamps_are_excluded(20, Some(2))]
#[case::highest_id_wins(21, Some(5))]
#[tokio::test]
async fn test_version_as_of_orders_by_version(#[case] cutoff: i64, #[case] expected: Option<u64>) {
    let dataset = write_timestamped_manifests([
        (1, 30),
        (2, 10),
        (4, 20),
        (5, 20),
        (DETACHED_VERSION_MASK, 1),
    ])
    .await;
    let probe = Arc::new(ManifestReadProbe {
        get_gate: Some(Arc::new(ManifestGetGate {
            path: history_manifest_path(&dataset, 5),
            // Version 5 can finish only after version 2's earlier timestamp is read.
            resume_after_get: Some(history_manifest_path(&dataset, 2)),
            ..Default::default()
        })),
        ..Default::default()
    });
    let dataset = dataset
        .with_backend_wrappers([probe.clone() as Arc<dyn lance_io::storage::BackendWrapper>]);
    let cutoff = DateTime::<Utc>::from_timestamp(cutoff, 0).unwrap();
    let version = tokio::time::timeout(Duration::from_secs(2), dataset.version_as_of(cutoff))
        .await
        .expect("a lower version must finish reading while the highest is gated")
        .unwrap();
    assert_eq!(version, expected);
    assert_eq!(probe.in_flight.load(AtomicOrdering::SeqCst), 0);
}

#[tokio::test]
async fn test_version_as_of_uses_current_branch_history() {
    let dir = TempStrDir::default();
    let mut root = Dataset::write(id_rows(0, 1), dir.as_str(), None)
        .await
        .unwrap();
    let mut branch = root.create_branch("dev", 1, None).await.unwrap();
    branch.append(id_rows(1, 1), None).await.unwrap();
    let older_branch_snapshot = branch.checkout_version(1).await.unwrap();

    let cutoff = DateTime::<Utc>::MAX_UTC;
    assert_eq!(root.version_as_of(cutoff).await.unwrap(), Some(1));
    assert_eq!(
        older_branch_snapshot.version_as_of(cutoff).await.unwrap(),
        Some(2)
    );

    root.delete_branch("dev").await.unwrap();
    let replacement = root.create_branch("dev", 1, None).await.unwrap();
    assert_eq!(replacement.version_as_of(cutoff).await.unwrap(), Some(1));

    let error = older_branch_snapshot
        .version_as_of(cutoff)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
    assert!(error.to_string().contains("branch dev"), "{error}");
}

#[tokio::test]
async fn test_version_as_of_drops_prefetched_reads() {
    let dataset = write_timestamped_manifests([(1, 1), (2, 2)]).await;
    let gate = Arc::new(ManifestGetGate {
        path: history_manifest_path(&dataset, 1),
        wait_for_start: Some(history_manifest_path(&dataset, 2)),
        ..Default::default()
    });
    let probe = Arc::new(ManifestReadProbe {
        get_gate: Some(gate.clone()),
        ..Default::default()
    });
    let dataset = dataset
        .with_backend_wrappers([probe.clone() as Arc<dyn lance_io::storage::BackendWrapper>]);
    let cutoff = DateTime::<Utc>::from_timestamp(3, 0).unwrap();
    let version = tokio::time::timeout(Duration::from_secs(2), dataset.version_as_of(cutoff))
        .await
        .expect("the newest match must resolve without the gated older read")
        .unwrap();
    assert_eq!(version, Some(2));
    assert!(gate.was_started.load(AtomicOrdering::SeqCst));
    assert_eq!(probe.in_flight.load(AtomicOrdering::SeqCst), 0);
}

#[derive(Clone, Copy)]
enum ManifestReadRace {
    CleanupRecent,
    DeleteCandidate { wrap_not_found: bool },
    DenyCandidate,
    CorruptCandidate,
    ReplaceWithWrongVersion,
}

#[rstest]
#[case::cleanup_recent(ManifestReadRace::CleanupRecent)]
#[case::delete_candidate(ManifestReadRace::DeleteCandidate { wrap_not_found: false })]
#[case::wrapped_not_found(ManifestReadRace::DeleteCandidate { wrap_not_found: true })]
#[case::deny_candidate(ManifestReadRace::DenyCandidate)]
#[case::corrupt_candidate(ManifestReadRace::CorruptCandidate)]
#[case::wrong_version(ManifestReadRace::ReplaceWithWrongVersion)]
#[tokio::test]
async fn test_version_as_of_manifest_read_race(#[case] race: ManifestReadRace) {
    // Only versions 18 and 20 qualify. Version 24 is the first read after the recent page.
    let dataset = write_timestamped_manifests((1..=40).map(|version| {
        let seconds = if matches!(version, 18 | 20) { 1 } else { 2 };
        (version, seconds)
    }))
    .await;
    let gated_version = if matches!(race, ManifestReadRace::CleanupRecent) {
        24
    } else {
        20
    };
    let gate = Arc::new(ManifestGetGate {
        path: history_manifest_path(&dataset, gated_version),
        deny_get: matches!(race, ManifestReadRace::DenyCandidate),
        wrap_not_found: matches!(
            race,
            ManifestReadRace::DeleteCandidate {
                wrap_not_found: true
            }
        ),
        ..Default::default()
    });
    let probe = Arc::new(ManifestReadProbe {
        get_gate: Some(gate.clone()),
        ..Default::default()
    });
    let wrapped = dataset
        .with_backend_wrappers([probe.clone() as Arc<dyn lance_io::storage::BackendWrapper>]);
    let cutoff = DateTime::<Utc>::from_timestamp(2, 0).unwrap();
    let (result, ()) = tokio::time::timeout(Duration::from_secs(2), async {
        tokio::join!(wrapped.version_as_of(cutoff), async {
            gate.started.notified().await;
            let store = &dataset.table_state.storage;
            match race {
                ManifestReadRace::CleanupRecent => {
                    for version in 25..=30 {
                        store
                            .delete(&history_manifest_path(&dataset, version))
                            .await
                            .unwrap();
                    }
                }
                ManifestReadRace::DeleteCandidate { .. } => store.delete(&gate.path).await.unwrap(),
                ManifestReadRace::CorruptCandidate => {
                    let size = store.size(&gate.path).await.unwrap();
                    store
                        .put(&gate.path, &vec![0; size as usize])
                        .await
                        .unwrap();
                }
                ManifestReadRace::ReplaceWithWrongVersion => {
                    store
                        .copy(&history_manifest_path(&dataset, 18), &gate.path)
                        .await
                        .unwrap();
                }
                ManifestReadRace::DenyCandidate => (),
            }
            gate.resume.notify_one();
        })
    })
    .await
    .expect("lookup must reach the gated read before resolving");
    match race {
        ManifestReadRace::CleanupRecent => assert_eq!(result.unwrap(), Some(20)),
        ManifestReadRace::DeleteCandidate { .. } => assert_eq!(result.unwrap(), Some(18)),
        ManifestReadRace::DenyCandidate => {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::IO { .. }), "{error}");
            assert!(
                error
                    .to_string()
                    .contains("manifest read denied by test probe"),
                "{error}"
            );
        }
        ManifestReadRace::CorruptCandidate => {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::CorruptFile { .. }), "{error}");
            assert!(
                error.to_string().contains("magic number does not match"),
                "{error}"
            );
        }
        ManifestReadRace::ReplaceWithWrongVersion => {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::CorruptFile { .. }), "{error}");
            assert!(
                error
                    .to_string()
                    .contains("expected manifest version 20, found 18"),
                "{error}"
            );
        }
    }
    assert_eq!(probe.manifest_lists.load(AtomicOrdering::SeqCst), 1);
    assert_eq!(probe.in_flight.load(AtomicOrdering::SeqCst), 0);
}

#[tokio::test]
async fn test_version_as_of_propagates_listing_not_found() {
    let dataset = write_timestamped_manifests([(1, 1)]).await;
    let dataset = dataset.with_backend_wrappers([Arc::new(ManifestReadProbe {
        fail_manifest_list: true,
        ..Default::default()
    })
        as Arc<dyn lance_io::storage::BackendWrapper>]);
    let cutoff = DateTime::<Utc>::from_timestamp(2, 0).unwrap();
    let error = dataset.version_as_of(cutoff).await.unwrap_err();
    assert!(matches!(error, Error::NotFound { .. }), "{error}");
    assert!(error.to_string().contains("_versions"), "{error}");
}

#[rstest]
#[case::first(Some(1))]
#[case::sixteenth(Some(16))]
#[case::seventeenth(Some(17))]
#[case::hundredth(Some(100))]
#[case::no_match(None)]
#[tokio::test]
async fn test_version_as_of_manifest_io(#[case] rank: Option<u64>) {
    const VERSIONS: u64 = 192;
    const PAGE: usize = 16;
    const WINDOW: usize = 64;
    let dataset =
        write_timestamped_manifests((1..=VERSIONS).map(|version| (version, version))).await;
    let probe = Arc::new(ManifestReadProbe::default());
    let dataset = dataset
        .with_backend_wrappers([probe.clone() as Arc<dyn lance_io::storage::BackendWrapper>]);
    assert_eq!(dataset.table_state.storage.io_parallelism(), WINDOW);
    let expected = rank.map(|rank| VERSIONS + 1 - rank);
    let cutoff = DateTime::<Utc>::from_timestamp(expected.unwrap_or(0) as i64 + 1, 0).unwrap();
    let page = dataset
        .versions_with_options(0, Some(PAGE), true)
        .await
        .unwrap();
    let in_page = page.iter().find(|version| version.timestamp < cutoff);
    let baseline = if let Some(version) = in_page {
        Some(version.version)
    } else {
        dataset
            .versions()
            .await
            .unwrap()
            .iter()
            .rfind(|version| version.timestamp < cutoff)
            .map(|version| version.version)
    };
    assert_eq!(baseline, expected);
    let baseline_gets = probe.manifest_gets.swap(0, AtomicOrdering::SeqCst);
    let baseline_lists = probe.manifest_lists.swap(0, AtomicOrdering::SeqCst);
    let baseline_entries = probe.listed_manifests.swap(0, AtomicOrdering::SeqCst);
    probe.peak_in_flight.store(0, AtomicOrdering::SeqCst);

    assert_eq!(dataset.version_as_of(cutoff).await.unwrap(), expected);
    let gets = probe.manifest_gets.load(AtomicOrdering::SeqCst);
    let lists = probe.manifest_lists.load(AtomicOrdering::SeqCst);
    let entries = probe.listed_manifests.load(AtomicOrdering::SeqCst);
    let peak = probe.peak_in_flight.load(AtomicOrdering::SeqCst);
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_ansi(false)
        .without_time()
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        tracing::info!(
            ?rank,
            baseline_gets,
            baseline_lists,
            baseline_entries,
            gets,
            lists,
            entries
        );
    });

    let baseline_entries_expected = PAGE
        + if in_page.is_some() {
            0
        } else {
            VERSIONS as usize
        };
    assert_eq!(baseline_gets, baseline_entries_expected);
    assert_eq!(baseline_entries, baseline_entries_expected);
    assert_eq!(baseline_lists, if in_page.is_some() { 1 } else { 2 });
    assert_eq!(lists, 1);
    assert_eq!(probe.in_flight.load(AtomicOrdering::SeqCst), 0);
    match rank.map(|rank| rank as usize) {
        Some(rank) if rank <= PAGE => {
            assert!((rank..=baseline_gets).contains(&gets));
            assert_eq!(entries, PAGE);
            assert!(peak <= PAGE);
        }
        Some(rank) => {
            assert!(gets < baseline_gets);
            assert!((rank..=rank + WINDOW - 1).contains(&entries));
            assert!((rank..=entries).contains(&gets));
            assert!(peak <= WINDOW);
        }
        None => {
            assert_eq!(gets, VERSIONS as usize);
            assert_eq!(entries, VERSIONS as usize);
            assert!(peak <= WINDOW);
        }
    }
}

async fn write_versions(uri: &str, count: i32, enable_v2_manifest_paths: bool) -> Dataset {
    let mut dataset = Dataset::write(
        id_rows(0, 1),
        uri,
        Some(WriteParams {
            enable_v2_manifest_paths,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    for i in 1..count {
        dataset.append(id_rows(i, 1), None).await.unwrap();
    }
    dataset
}

#[tokio::test]
async fn test_implicit_branch_source_replaced_after_reservation() {
    let dir = TempDir::default();
    let other = TempDir::default();
    let source = Dataset::write(id_rows(0, 1), &dir.path_str(), None)
        .await
        .unwrap();
    let replacement = Dataset::write(id_rows(10, 1), &other.path_str(), None)
        .await
        .unwrap();
    let reservation = source
        .table_view()
        .reserve_branch_from_ref("child", None, HashMap::new())
        .await
        .unwrap();
    std::fs::copy(
        to_local_path(&replacement.manifest_location().path),
        to_local_path(&source.manifest_location().path),
    )
    .unwrap();

    let err = source.complete_branch(reservation, None).await.unwrap_err();
    assert!(matches!(err, Error::RefConflict { .. }), "{err}");
    assert!(source.checkout_version(("child", None)).await.is_err());
}

fn id_rows(start: i32, rows: u64) -> impl RecordBatchReader + Send + 'static {
    gen_batch()
        .col("id", array::step_custom::<Int32Type>(start, 1))
        .into_reader_rows(RowCount::from(rows), BatchCount::from(1))
}

#[rstest]
#[case::positional(r#"["other",1,"child",1,2,"tx"]"#)]
#[case::missing("{}")]
#[case::duplicate(r#"{"request_id":"a","request_id":"b","fork":1,"generation":"child","after":1,"through":2,"source_transaction":"tx"}"#)]
#[case::empty_range(r#"{"request_id":"other","fork":1,"generation":"child","after":2,"through":2,"source_transaction":"tx"}"#)]
#[tokio::test]
async fn merge_branch_appends_rejects_invalid_records_on_replay(#[case] value: &str) {
    MockClock::set_system_time(Duration::from_secs(1));
    let dir = TempDir::default();
    let mut main = Dataset::write(id_rows(0, 1), &dir.path_str(), None)
        .await
        .unwrap();
    let mut child = main.create_branch("checked", 1, None).await.unwrap();
    child.append(id_rows(1, 1), None).await.unwrap();
    let mut published = main.merge_appends(&child, 1, "batch").await.unwrap();
    let properties = HashMap::from([("lance.branch_appends".to_owned(), value.to_owned())]);
    // Ordinary writes reject the reserved key. Model an invalid record
    // already present in storage and reopen it without the writer's cache.
    published.append(id_rows(2, 1), None).await.unwrap();
    let mut tx = published.read_transaction().await.unwrap().unwrap();
    tx.transaction_properties = Some(Arc::new(properties));
    let mut manifest = published.manifest().clone();
    write_manifest_file_to_path(
        &published.table_state.storage,
        &mut manifest,
        None,
        &published.manifest_location().path,
        Some(
            lance_table::format::pb::Transaction::try_from(&tx)
                .unwrap()
                .into(),
        ),
    )
    .await
    .unwrap();
    let published = DatasetBuilder::from_uri(dir.path_str())
        .with_session(Arc::new(crate::session::Session::default()))
        .load()
        .await
        .unwrap();
    let err = published
        .merge_appends(&child, 1, "batch")
        .await
        .unwrap_err();
    assert!(err.to_string().contains("lance.branch_appends"), "{err}");
    assert_eq!(main.latest_version_id().await.unwrap(), 3);
}

#[tokio::test]
async fn merge_branch_appends_accepts_stats_filled_at_commit() {
    MockClock::set_system_time(Duration::from_secs(1));
    let dir = TempDir::default();
    let uri = dir.path_str();
    let mut main = Dataset::write(id_rows(0, 1), &uri, None).await.unwrap();
    let child = Arc::new(main.create_branch("checked", 1, None).await.unwrap());
    let mut tx = crate::dataset::write::InsertBuilder::new(child.clone())
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            max_rows_per_file: 1,
            ..Default::default()
        })
        .execute_uncommitted(vec![id_rows(1, 3).next().unwrap().unwrap()])
        .await
        .unwrap();
    let Operation::Append { fragments } = &mut tx.operation else {
        panic!("expected an append")
    };
    fragments[0].files[0].file_size_bytes = Default::default();
    fragments[1].physical_rows = None;
    fragments[2].physical_rows = None;
    fragments[2].files[0].file_size_bytes = Default::default();
    CommitBuilder::new(child).execute(tx).await.unwrap();

    let cold = DatasetBuilder::from_uri(uri)
        .with_session(Arc::new(crate::session::Session::default()))
        .load()
        .await
        .unwrap();
    let source = cold.checkout_version(("checked", 2)).await.unwrap();
    let published = cold.merge_appends(&source, 1, "batch").await.unwrap();
    assert_eq!(published.version_id(), 2);
    let replay = cold.merge_appends(&source, 1, "batch").await.unwrap();
    assert_eq!(replay.version_id(), 2);
    let rows = replay.scan().try_into_batch().await.unwrap();
    assert_eq!(
        rows["id"].as_primitive::<Int32Type>().values().as_ref(),
        &[0, 1, 2, 3]
    );
}

#[tokio::test]
async fn merge_branch_appends_reads_cold_tips() {
    MockClock::set_system_time(Duration::from_secs(1));
    let dir = TempDir::default();
    let uri = dir.path_str();
    let mut main = Dataset::write(id_rows(0, 1), &uri, None).await.unwrap();
    let mut child = main.create_branch("checked", 1, None).await.unwrap();
    let props = HashMap::from([(
        "payload".to_owned(),
        "x".repeat(2 * crate::io::commit::MAX_INLINE_TRANSACTION_BYTES),
    )]);
    child
        .append(
            id_rows(1, 1),
            Some(WriteParams {
                transaction_properties: Some(Arc::new(props)),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    main.append(id_rows(2, 1), None).await.unwrap();
    assert!(child.manifest.transaction_section.is_none());
    assert!(main.manifest.transaction_section.is_some());

    // Neither the external branch transaction nor the inline main
    // transaction fits in a single tail read. Retry with a fresh session.
    for _ in 0..2 {
        let cold = DatasetBuilder::from_uri(&uri)
            .with_session(Arc::new(crate::session::Session::default()))
            .with_block_size(64)
            .load()
            .await
            .unwrap();
        let source = cold.checkout_version(("checked", 2)).await.unwrap();
        let result = cold.merge_appends(&source, 1, "review").await.unwrap();
        assert_eq!(result.version_id(), 3);
        assert_eq!(result.count_rows(None).await.unwrap(), 3);
    }

    // A warm retry must still prove that the external history exists.
    let warm = main.merge_appends(&child, 1, "review").await.unwrap();
    let path = child
        .transactions_dir()
        .join(child.manifest().transaction_file.as_deref().unwrap());
    child.table_state.storage.delete(&path).await.unwrap();
    let err = warm.merge_appends(&child, 1, "review").await.unwrap_err();
    assert!(
        err.to_string()
            .contains("missing append history for checked version 2"),
        "{err}"
    );
    assert_eq!(main.latest_version_id().await.unwrap(), 3);
}

#[rstest]
#[tokio::test]
async fn merge_branch_appends_rejects_replaced_main_during_copy(
    #[values(false, true)] enable_table_uuid: bool,
) {
    MockClock::set_system_time(Duration::from_secs(1));
    let dir = TempDir::default();
    let replacement = TempDir::default();
    let params = || {
        Some(WriteParams {
            enable_table_uuid,
            ..Default::default()
        })
    };
    let mut main = Dataset::write(id_rows(0, 1), &dir.path_str(), params())
        .await
        .unwrap();
    let mut child = main.create_branch("checked", 1, None).await.unwrap();
    child.append(id_rows(1, 1), None).await.unwrap();
    let other = Dataset::write(id_rows(42, 1), &replacement.path_str(), params())
        .await
        .unwrap();

    // Publish the replacement's v1 after planning, when the copy is validated.
    let data = main.data_dir();
    let destination = std::path::PathBuf::from(to_local_path(&data));
    for entry in std::fs::read_dir(to_local_path(&other.data_dir())).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), destination.join(entry.file_name())).unwrap();
    }
    let files = || {
        std::fs::read_dir(&destination)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect::<HashSet<_>>()
    };
    let before = files();
    let original = to_local_path(&main.manifest_location().path);
    let new = to_local_path(&other.manifest_location().path);
    let mut policy = ProxyBackendPolicy::new();
    policy.set_obj_meta_policy(
        "replace_main",
        Arc::new(move |method, mut meta| {
            if method == "head" && meta.location.prefix_matches(&data) {
                std::fs::copy(&new, &original).unwrap();
            }
            meta.e_tag = None;
            Ok(meta)
        }),
    );
    let wrapper = BranchTagReadPolicy(Arc::new(Mutex::new(policy)));
    let target = main
        .with_backend_wrappers([Arc::new(wrapper) as Arc<dyn lance_io::storage::BackendWrapper>]);
    let result = target.merge_appends(&child, 1, "release").await;
    let reopened = Dataset::open(&dir.path_str()).await.unwrap();
    assert_eq!(reopened.version_id(), 1);
    assert!(
        matches!(result, Err(Error::DatasetNotFound { .. })),
        "{result:?}"
    );
    let batch = reopened.scan().try_into_batch().await.unwrap();
    assert_eq!(
        batch["id"].as_primitive::<Int32Type>().values().as_ref(),
        &[42]
    );
    assert_eq!(files(), before);
}

#[tokio::test]
async fn merge_branch_appends_reclaims_copies_after_failed_validation() {
    MockClock::set_system_time(Duration::from_secs(1));
    let dir = TempDir::default();
    let mut main = Dataset::write(id_rows(0, 1), &dir.path_str(), None)
        .await
        .unwrap();
    let mut child = main.create_branch("checked", 1, None).await.unwrap();
    child.append(id_rows(1, 1), None).await.unwrap();
    child.append(id_rows(2, 1), None).await.unwrap();

    // Fail only after the destination exists. A sibling copy can already
    // have succeeded when validation of this one fails.
    let data = main.data_dir();
    let heads = AtomicUsize::new(0);
    let mut policy = ProxyBackendPolicy::new();
    policy.set_obj_meta_policy(
        "fail_copy_validation",
        Arc::new(move |method, meta| {
            if method == "head"
                && meta.location.prefix_matches(&data)
                && heads.fetch_add(1, AtomicOrdering::Relaxed) == 1
            {
                return Err(Error::io("destination HEAD failed"));
            }
            Ok(meta)
        }),
    );
    let wrapper = BranchTagReadPolicy(Arc::new(Mutex::new(policy)));
    let target = main
        .with_backend_wrappers([Arc::new(wrapper) as Arc<dyn lance_io::storage::BackendWrapper>]);
    let files = || {
        std::fs::read_dir(to_local_path(&main.data_dir()))
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect::<HashSet<_>>()
    };
    let before = files();
    let err = target.merge_appends(&child, 1, "batch").await.unwrap_err();
    assert!(err.to_string().contains("destination HEAD failed"), "{err}");
    assert_eq!(main.latest_version_id().await.unwrap(), 1);
    assert_eq!(files(), before);

    let result = target.merge_appends(&child, 1, "batch").await.unwrap();
    assert_eq!(result.version_id(), 2);
    let batch = result.scan().try_into_batch().await.unwrap();
    assert_eq!(
        batch["id"].as_primitive::<Int32Type>().values().as_ref(),
        &[0, 1, 2]
    );
    assert_eq!(files().len(), before.len() + 2);
}

#[tokio::test]
async fn merge_branch_appends_pins_range_and_retries_once() {
    MockClock::set_system_time(Duration::from_secs(1));
    let dir = TempDir::default();
    let uri = dir.path_str();
    let mut main = Dataset::write(
        id_rows(0, 1),
        &uri,
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    main.append(id_rows(1, 1), None).await.unwrap();
    let mut child = main.create_branch("checked", 2, None).await.unwrap();
    child
        .append(
            id_rows(10, 2),
            Some(WriteParams {
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    child.append(id_rows(12, 1), None).await.unwrap();
    let reviewed = child.clone();
    child.append(id_rows(13, 1), None).await.unwrap();
    let stale = main.clone();
    main.append(id_rows(5, 1), None).await.unwrap();

    let (first, retry) = tokio::join!(
        stale.merge_appends(&reviewed, 2, "release"),
        main.merge_appends(&reviewed, 2, "release")
    );
    let published = first.unwrap();
    assert_eq!(published.version_id(), 4);
    assert_eq!(retry.unwrap().version_id(), 4);
    let tx = published.read_transaction().await.unwrap().unwrap();
    let properties = tx.transaction_properties.unwrap();
    let record: serde_json::Value =
        serde_json::from_str(&properties["lance.branch_appends"]).unwrap();
    assert_eq!(
        record,
        serde_json::json!({
            "request_id": "release",
            "fork": 2,
            "generation": reviewed.branch_identifier().await.unwrap().version_mapping[0].1,
            "after": 2,
            "through": 4,
            "source_transaction": reviewed.read_transaction().await.unwrap().unwrap().uuid,
        })
    );
    // Copying a real publication record cannot make an ordinary append
    // stand in for the reviewed fragments.
    let err = published
        .clone()
        .append(
            id_rows(6, 1),
            Some(WriteParams {
                transaction_properties: Some(properties),
                ..Default::default()
            }),
        )
        .await
        .unwrap_err();
    assert!(err.to_string().contains("lance.branch_appends"), "{err}");
    assert_eq!(main.latest_version_id().await.unwrap(), 4);
    let batch = published
        .scan()
        .with_row_id()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        batch["id"].as_primitive::<Int32Type>().values().as_ref(),
        &[0, 1, 5, 10, 11, 12]
    );
    assert_eq!(
        batch["_rowid"]
            .as_primitive::<UInt64Type>()
            .values()
            .as_ref(),
        &[0, 1, 2, 3, 4, 5]
    );
    assert_eq!(main.count_rows(None).await.unwrap(), 3);
    assert!(main.merge_appends(&child, 4, "release").await.is_err());
    assert!(main.merge_appends(&child, 3, "overlap").await.is_err());
    let mut next = main.merge_appends(&child, 4, "next").await.unwrap();
    assert_eq!(next.version_id(), 5);
    next.delete_branch("checked").await.unwrap();
    let cold = Dataset::open(&uri).await.unwrap();
    let batch = cold.scan().try_into_batch().await.unwrap();
    assert_eq!(
        batch["id"].as_primitive::<Int32Type>().values().as_ref(),
        &[0, 1, 5, 10, 11, 12, 13]
    );
    next.create_branch("checked", 2, None).await.unwrap();
    assert!(next.merge_appends(&reviewed, 2, "release").await.is_err());
}

#[rstest]
#[tokio::test]
async fn merge_branch_appends_rejects_mixed_history(#[values(false, true)] on_source: bool) {
    MockClock::set_system_time(Duration::from_secs(1));
    let dir = TempDir::default();
    let mut main = Dataset::write(id_rows(0, 2), &dir.path_str(), None)
        .await
        .unwrap();
    let mut child = main.create_branch("checked", 1, None).await.unwrap();
    let stale = main.clone();
    let changed = if on_source { &mut child } else { &mut main };
    changed.append(id_rows(10, 2), None).await.unwrap();
    changed.delete("id = 10").await.unwrap();
    child.append(id_rows(12, 1), None).await.unwrap();
    let err = stale.merge_appends(&child, 1, "release").await.unwrap_err();
    assert!(err.to_string().contains("not an append"), "{err}");
    assert_eq!(main.latest_version_id().await.unwrap(), main.version_id());
}

// Simulate a branch created before the new name validation.
async fn create_branch_before_name_check(source: &Dataset, branch: &str) {
    source
        .branches()
        .create(
            branch,
            source.version().version,
            source.manifest.branch.as_deref(),
        )
        .await
        .unwrap();
    clone_branch_tree(source, branch).await;
}

async fn clone_branch_tree(source: &Dataset, branch: &str) {
    let version = source.version().version;
    let source_branch = source.manifest.branch.clone();
    let source_location = source
        .branch_location()
        .find_branch(source_branch.as_deref())
        .unwrap();
    let location = source.branch_location().find_branch(Some(branch)).unwrap();
    let clone = Operation::Clone {
        is_shallow: true,
        ref_name: source_branch.clone(),
        ref_version: version,
        ref_path: source_location.uri,
        branch_name: Some(branch.to_string()),
    };
    CommitBuilder::new(location.uri.as_str())
        .with_store_params(
            source
                .table_state
                .store_params
                .as_deref()
                .cloned()
                .unwrap_or_default(),
        )
        .with_storage(source.table_state.storage.clone())
        .with_source_store(source.table_state.storage.clone())
        .with_commit_handler(source.table_state.commit_handler.clone())
        .with_exact_storage_format(source.manifest.data_storage_format.lance_file_format())
        .execute(Transaction::new(version, clone, None))
        .await
        .unwrap();
}

#[rstest]
#[case::data_directory("data", true)]
#[case::data_directory_case_alias("Data", true)]
#[case::versions_directory("_versions", true)]
#[case::deletions_directory("_deletions", true)]
#[case::dir_id_mem_wal_directory("_a1b2c3d4_mem_wal", true)]
#[case::ordinary_name("child", false)]
#[tokio::test]
async fn deleting_nested_branch_preserves_parent(
    #[case] segment: &str,
    #[case] directory_stays: bool,
) {
    let tempdir = TempStrDir::default();
    let uri = tempdir.as_str();
    let mut root = Dataset::write(id_rows(0, 4), uri, None).await.unwrap();
    let mut outer = root
        .create_branch("outer", root.version().version, None)
        .await
        .unwrap();
    outer.delete("id = 0").await.unwrap();
    outer.append(id_rows(4, 2), None).await.unwrap();
    let nested = format!("outer/{segment}");
    create_branch_before_name_check(&outer, &nested).await;
    assert!(root.list_branches().await.unwrap().contains_key(&nested));
    let nested_rows = root.checkout_branch(&nested).await.unwrap();
    assert_eq!(nested_rows.count_rows(None).await.unwrap(), 5);

    root.delete_branch(&nested).await.unwrap();

    assert!(!root.list_branches().await.unwrap().contains_key(&nested));
    let nested_dir = std::path::Path::new(uri).join("tree/outer").join(segment);
    let error = root.checkout_branch(&nested).await.unwrap_err();
    assert!(matches!(error, Error::RefNotFound { .. }), "{error}");
    assert!(error.to_string().contains(&nested), "{error}");
    if !directory_stays {
        assert!(
            !nested_dir.exists(),
            "ordinary nested branch directory should be removed: {}",
            nested_dir.display()
        );
    }
    let outer = Dataset::open(uri)
        .await
        .unwrap()
        .checkout_branch("outer")
        .await
        .unwrap_or_else(|error| panic!("branch outer is gone: {error}"));
    let rows = outer
        .count_rows(Some("id >= 0".to_string()))
        .await
        .unwrap_or_else(|error| panic!("branch outer cannot be scanned: {error}"));
    assert_eq!(rows, 5);
}

#[rstest]
#[case::data_directory("data")]
#[case::versions_directory("_versions")]
#[case::deletions_directory("_deletions")]
#[tokio::test]
async fn create_branch_refuses_a_nested_name_of_a_dataset_directory(#[case] segment: &str) {
    let tempdir = TempStrDir::default();
    let uri = tempdir.as_str();
    let mut root = Dataset::write(id_rows(0, 4), uri, None).await.unwrap();
    let mut outer = root
        .create_branch("outer", root.version().version, None)
        .await
        .unwrap();
    let nested = format!("outer/{segment}");

    let error = outer
        .create_branch(&nested, outer.version().version, None)
        .await
        .unwrap_err();

    assert!(matches!(error, Error::InvalidRef { .. }), "{error}");
    assert!(!root.list_branches().await.unwrap().contains_key(&nested));
    let nested_versions = std::path::Path::new(uri)
        .join("tree/outer")
        .join(segment)
        .join("_versions");
    assert!(!nested_versions.exists(), "{}", nested_versions.display());
    let outer = root.checkout_branch("outer").await.unwrap();
    assert_eq!(outer.count_rows(None).await.unwrap(), 4);
}

#[tokio::test]
async fn test_restore_with_transaction_properties() {
    let tempdir = TempStrDir::default();
    let uri = tempdir.as_str();
    let mut dataset = Dataset::write(id_rows(0, 4), uri, None).await.unwrap();
    dataset.delete("id >= 2").await.unwrap();

    let mut v1 = dataset.checkout_version(1).await.unwrap();
    let props = HashMap::from([("reason".to_string(), "revert delete".to_string())]);
    v1.restore_with_transaction_properties(Some(props.clone()))
        .await
        .unwrap();
    let txn = v1.read_transaction().await.unwrap().unwrap();
    assert_eq!(txn.transaction_properties.as_deref(), Some(&props));
    assert_eq!(v1.count_rows(None).await.unwrap(), 4);

    let mut v2 = dataset.checkout_version(2).await.unwrap();
    let expected = v1.latest_version_id().await.unwrap();
    let props2 = HashMap::from([("reason".to_string(), "fenced restore".to_string())]);
    v2.restore_from_with_transaction_properties(expected, Some(props2.clone()))
        .await
        .unwrap();
    let txn2 = v2.read_transaction().await.unwrap().unwrap();
    assert_eq!(txn2.transaction_properties.as_deref(), Some(&props2));
    assert_eq!(v2.count_rows(None).await.unwrap(), 2);
}
