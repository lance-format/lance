// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance_io::storage::Storage;
use lance_io::storage::{Error as StorageError, Path, WriteCondition};

/// Error from [`put_marker_file_atomic`].
#[derive(Debug)]
pub enum MarkerFileError {
    /// The final marker path is already present (Create / rename race).
    AlreadyExists { description: String },
    /// Staging or publish failed for a non-conflict reason.
    Other { message: String },
}

impl std::fmt::Display for MarkerFileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AlreadyExists { description } => {
                write!(f, "{} already exists", description)
            }
            Self::Other { message } => write!(f, "{}", message),
        }
    }
}

/// Atomically create a marker file (e.g. `.lance-reserved`) with Create semantics.
///
/// S3 uses `WriteCondition::Create` directly: some S3-compatible stores enforce
/// create-only PUTs but ignore destination conditions on multipart copy
/// completion, making conditional rename/copy unsafe for claiming markers.
/// A failed S3 PUT is returned without falling back to rename/copy.
///
/// Other stores may implement `WriteCondition::Create` via temp+rename that reuses the
/// final basename. Dotfile targets such as `.lance-reserved` therefore produce
/// temp names containing `..`, which these stores reject. Stage under a non-dot
/// sibling, then claim the final path with `rename_if_not_exists`.
///
/// When `rename_if_not_exists` is unavailable, fall back to
/// `copy_if_not_exists(staging → target)`, then `WriteCondition::Create` on the target.
///
/// Some object stores also fail to flush empty objects, so the conditional rename
/// can fail with NotFound. Use a tiny non-empty payload.
///
/// Staging cleanup is best-effort with a few short retries. A delete that still
/// fails after retries leaves a tiny `lance-marker.staging.*` orphan. Async Drop
/// cannot await object-store I/O, so RAII is not used here. Each staged call uses a
/// unique staging UUID, so concurrent callers never contend on the same cleanup.
pub async fn put_marker_file_atomic(
    storage: &Storage,
    path: &Path,
    file_description: &str,
) -> std::result::Result<(), MarkerFileError> {
    let publish_result = if matches!(storage.scheme(), "s3" | "s3+ddb") {
        storage
            .put_payload_opts(
                path,
                bytes::Bytes::from_static(b"reserved").into(),
                WriteCondition::Create,
            )
            .await
            .map(|_| ())
    } else {
        let staging_name = format!("lance-marker.staging.{}", uuid::Uuid::new_v4().simple());
        // Build staging path from the parent Path object (preserving its encoding)
        // rather than string-rebuilding, which would double-encode non-ASCII parents.
        let staging_path = match path.parent() {
            Some(parent) => parent.join(staging_name.as_str()),
            None => Path::from(staging_name.as_str()),
        };

        storage
            .put_payload(&staging_path, bytes::Bytes::from_static(b"reserved").into())
            .await
            .map_err(|e| MarkerFileError::Other {
                message: format!("Failed to stage {}: {:?}", file_description, e),
            })?;

        // Successful rename consumes the staging object; every other path must
        // delete it (best-effort) so conflict/fallback races do not accumulate.
        let mut staging_consumed = false;
        let publish_result = match storage.rename_if_not_exists(&staging_path, path).await {
            Ok(()) => {
                staging_consumed = true;
                Ok(())
            }
            Err(StorageError::NotSupported { .. }) => {
                match storage.copy_if_not_exists(&staging_path, path).await {
                    Ok(()) => Ok(()),
                    Err(StorageError::NotSupported { .. }) => storage
                        .put_payload_opts(
                            path,
                            bytes::Bytes::from_static(b"reserved").into(),
                            WriteCondition::Create,
                        )
                        .await
                        .map(|_| ()),
                    Err(e) => Err(e),
                }
            }
            Err(e) => Err(e),
        };

        if !staging_consumed {
            delete_staging_marker_best_effort(storage, &staging_path).await;
        }
        publish_result
    };

    match publish_result {
        Ok(()) => Ok(()),
        Err(StorageError::AlreadyExists { .. }) | Err(StorageError::Precondition { .. }) => {
            Err(MarkerFileError::AlreadyExists {
                description: file_description.to_string(),
            })
        }
        Err(e) => Err(MarkerFileError::Other {
            message: format!("Failed to create {}: {:?}", file_description, e),
        }),
    }
}

/// Best-effort delete of a per-call staging marker, with short retries for
/// transient store errors. `NotFound` is treated as success (delete may have
/// succeeded despite an earlier ambiguous failure).
async fn delete_staging_marker_best_effort(storage: &Storage, staging_path: &Path) {
    const MAX_ATTEMPTS: u32 = 3;
    const BACKOFF_MS: [u64; 2] = [20, 50];

    let mut last_err: Option<StorageError> = None;
    for attempt in 0..MAX_ATTEMPTS {
        match storage.delete(staging_path).await {
            Ok(()) => return,
            Err(StorageError::NotFound { .. }) => return,
            Err(e) => {
                last_err = Some(e);
                if let Some(&delay_ms) = BACKOFF_MS.get(attempt as usize) {
                    tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                }
            }
        }
    }
    if let Some(del_err) = last_err {
        log::warn!(
            "Failed to delete staging marker at '{}' after {} attempts: {:?}",
            staging_path,
            MAX_ATTEMPTS,
            del_err
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use futures::TryStreamExt;
    use lance_derive::async_trait;
    use lance_io::storage::providers::memory::MemoryStoreProvider;
    use lance_io::storage::{
        BackendConfig, Metadata, ReadOptions, ReadResponse, Result as OSResult, StatOptions,
        StorageBackend, StorageWriter, WriteCondition, WritePayload,
    };
    use lance_io::storage::{StorageParams, StorageProvider};
    use lance_io::utils::testing::TestStorageProvider;
    use rstest::rstest;
    use url::Url;

    #[derive(Debug, Clone, Copy)]
    enum StoreBehavior {
        IgnoresCopyCondition,
        RequiresStaging,
    }

    #[derive(Debug)]
    struct MarkerStore {
        inner: Arc<dyn StorageBackend>,
        behavior: StoreBehavior,
        copy_calls: AtomicUsize,
    }

    impl MarkerStore {
        async fn new(behavior: StoreBehavior) -> Self {
            let config = MemoryStoreProvider
                .new_backend(Url::parse("memory://").unwrap(), &StorageParams::default())
                .await
                .unwrap();
            Self {
                inner: config.backend,
                behavior,
                copy_calls: AtomicUsize::new(0),
            }
        }
    }

    impl std::fmt::Display for MarkerStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "MarkerStore({:?})", self.behavior)
        }
    }

    #[async_trait]
    impl StorageBackend for MarkerStore {
        fn capabilities(&self) -> lance_io::storage::Capabilities {
            self.inner.capabilities()
        }
        async fn write(
            &self,
            location: &Path,
            payload: WritePayload,
            opts: WriteCondition,
        ) -> OSResult<Option<String>> {
            if matches!(self.behavior, StoreBehavior::RequiresStaging)
                && opts == WriteCondition::Create
                && location
                    .filename()
                    .is_some_and(|name| name.starts_with('.'))
            {
                return Err(StorageError::NotSupported {
                    source: "basename-derived temporary path contains '..'".into(),
                });
            }
            // Let concurrent publishers reach the store before either mutation.
            tokio::task::yield_now().await;
            self.inner.write(location, payload, opts).await
        }
        async fn writer(
            &self,
            location: &Path,
            opts: WriteCondition,
        ) -> OSResult<Box<dyn StorageWriter>> {
            self.inner.writer(location, opts).await
        }
        async fn stat(&self, location: &Path, opts: StatOptions) -> OSResult<Metadata> {
            self.inner.stat(location, opts).await
        }
        async fn read(&self, location: &Path, opts: ReadOptions) -> OSResult<ReadResponse> {
            self.inner.read(location, opts).await
        }
        async fn delete(
            &self,
            targets: &[lance_io::storage::DeleteTarget],
        ) -> lance_io::storage::Result<lance_io::storage::DeleteReport> {
            self.inner.delete(targets).await
        }
        fn list(
            &self,
            req: lance_io::storage::ListRequest,
        ) -> futures::stream::BoxStream<
            'static,
            lance_io::storage::Result<lance_io::storage::ListPage>,
        > {
            self.inner.list(req)
        }
        async fn copy(&self, from: &Path, to: &Path, opts: WriteCondition) -> OSResult<()> {
            self.copy_calls.fetch_add(1, Ordering::SeqCst);
            // Model an S3-compatible endpoint that silently ignores conditional copy.
            let opts = match self.behavior {
                StoreBehavior::IgnoresCopyCondition => WriteCondition::default(),
                StoreBehavior::RequiresStaging => opts,
            };
            self.inner.copy(from, to, opts).await
        }
        async fn rename(&self, _: &Path, _: &Path, _: WriteCondition) -> OSResult<()> {
            // Exercise the conditional-copy fallback on stores without atomic rename.
            Err(StorageError::NotSupported {
                source: "atomic rename is unavailable".into(),
            })
        }
    }

    fn marker_storage(inner: Arc<MarkerStore>, uri: &str) -> Storage {
        let parsed = Url::parse(uri).unwrap();
        let mut config = BackendConfig::new(inner, parsed.scheme().to_string());
        config.is_remote = true;
        config.io_parallelism = 1;
        TestStorageProvider(config).build(parsed, &StorageParams::default())
    }

    #[rstest]
    #[case::s3("s3://bucket/", StoreBehavior::IgnoresCopyCondition)]
    #[case::s3_ddb("s3+ddb://bucket/", StoreBehavior::IgnoresCopyCondition)]
    #[case::staged("custom://bucket/", StoreBehavior::RequiresStaging)]
    #[tokio::test]
    async fn test_put_marker_file_atomic(
        #[case] uri: &str,
        #[case] behavior: StoreBehavior,
        #[values(".lance-reserved", ".lance-deregistered")] marker_name: &str,
    ) {
        let inner = Arc::new(MarkerStore::new(behavior).await);
        let store = marker_storage(inner.clone(), uri);
        let path = Path::from("namespace/表.lance").join(marker_name);
        store.put(&path, b"existing marker").await.unwrap();

        let err = put_marker_file_atomic(&store, &path, "table marker")
            .await
            .unwrap_err();
        assert!(matches!(err, MarkerFileError::AlreadyExists { .. }));
        assert_eq!(err.to_string(), "table marker already exists");
        assert_eq!(store.read_one_all(&path).await.unwrap(), "existing marker");

        store.delete(&path).await.unwrap();
        let (first, second) = tokio::join!(
            put_marker_file_atomic(&store, &path, "table marker"),
            put_marker_file_atomic(&store, &path, "table marker"),
        );
        let err = match (first, second) {
            (Ok(()), Err(err)) | (Err(err), Ok(())) => err,
            results => panic!("expected exactly one marker owner, got {results:?}"),
        };
        assert!(matches!(err, MarkerFileError::AlreadyExists { .. }));
        assert_eq!(err.to_string(), "table marker already exists");
        assert_eq!(store.read_one_all(&path).await.unwrap(), "reserved");
        let objects: Vec<_> = store.list_objects(None).try_collect().await.unwrap();
        assert_eq!(objects.len(), 1, "staging objects must be cleaned up");
        assert_eq!(objects[0].location, path);
        match behavior {
            StoreBehavior::IgnoresCopyCondition => {
                assert_eq!(inner.copy_calls.load(Ordering::SeqCst), 0);
            }
            StoreBehavior::RequiresStaging => {
                assert!(inner.copy_calls.load(Ordering::SeqCst) > 0);
            }
        }
    }

    #[tokio::test]
    async fn test_s3_marker_create_error_does_not_fall_back_to_copy() {
        let inner = Arc::new(MarkerStore::new(StoreBehavior::RequiresStaging).await);
        let store = marker_storage(inner.clone(), "s3://bucket/");
        let err = put_marker_file_atomic(&store, &Path::from(".lance-reserved"), "table marker")
            .await
            .unwrap_err();
        assert!(matches!(err, MarkerFileError::Other { .. }));
        assert!(err.to_string().contains("Failed to create table marker"));
        assert!(err.to_string().contains("NotSupported"));
        assert_eq!(inner.copy_calls.load(Ordering::SeqCst), 0);
        assert!(
            store
                .list_objects(None)
                .try_collect::<Vec<_>>()
                .await
                .unwrap()
                .is_empty()
        );
    }
}
