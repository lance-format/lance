// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{collections::HashMap, sync::Arc};

#[cfg(any(windows, test, feature = "test-util"))]
use crate::object_store::LocalDirOperations;
use crate::object_store::{
    CommitHandlerType, DEFAULT_LOCAL_BLOCK_SIZE, DEFAULT_LOCAL_IO_PARALLELISM,
    DEFAULT_MAX_IOP_SIZE, DIRECT_IO_MIN_IOP_SIZE, MutationBackend, ObjectStore, ObjectStoreParams,
    ObjectStoreProvider, StorageOptions,
    providers::{BackendConfig, LocalIo},
};
use lance_core::Error;
use lance_core::error::Result;
use object_store::{local::LocalFileSystem, path::Path};
#[cfg(any(windows, test, feature = "test-util"))]
use std::io::ErrorKind;
use url::Url;

#[derive(Default, Debug)]
pub struct FileStoreProvider;

#[cfg(any(windows, test, feature = "test-util"))]
#[derive(Debug)]
struct FileSystemDirOperations {
    local_file_system: LocalFileSystem,
}

#[cfg(any(windows, test, feature = "test-util"))]
#[lance_derive::async_trait]
impl LocalDirOperations for FileSystemDirOperations {
    fn directory_to_filesystem(&self, path: &Path) -> Result<std::path::PathBuf> {
        // This maps directory prefixes, which may themselves end in '#<digits>'.
        // A valid placeholder filename bypasses LocalFileSystem's file-name guard
        // while retaining its rooted path and Windows filename conversions.
        let placeholder = self
            .local_file_system
            .path_to_filesystem(&path.clone().join("__lance_directory__"))?;
        placeholder
            .parent()
            .map(std::path::Path::to_path_buf)
            .ok_or_else(|| Error::io(format!("Cannot resolve local directory prefix {path}")))
    }

    async fn remove_dir_all(&self, path: &Path) -> Result<()> {
        let local_path = self.local_file_system.path_to_filesystem(path)?;
        let object_store_path = path.to_string();
        tokio::task::spawn_blocking(move || {
            std::fs::remove_dir_all(local_path).map_err(|error| match error.kind() {
                ErrorKind::NotFound => Error::not_found(object_store_path),
                _ => Error::from(error),
            })
        })
        .await
        .map_err(|error| Error::io(format!("recursive directory removal task failed: {error}")))?
    }

    async fn canonicalize(&self, path: &Path) -> Result<Option<std::path::PathBuf>> {
        let local_path = self.local_file_system.path_to_filesystem(path)?;
        crate::object_store::canonicalize_local_io_result(tokio::fs::canonicalize(local_path).await)
    }
}

/// Build a test backend using the same rooted path mapping as UNC storage.
#[doc(hidden)]
#[cfg(any(test, feature = "test-util"))]
pub fn rooted_local_store_for_test(
    root: &std::path::Path,
    store_prefix: String,
) -> Result<ObjectStore> {
    let local_file_system = LocalFileSystem::new_with_prefix(root)?;
    let mut store = ObjectStore::local();
    store.local_dir_operations = Some(Arc::new(FileSystemDirOperations {
        local_file_system: local_file_system.clone(),
    }));
    store.inner = Arc::new(local_file_system);
    store.mutation_backend = Some((
        MutationBackend::Local {
            external_tag_coordination: false,
        },
        Arc::downgrade(&store.inner),
    ));
    store.commit_handler_type = Some((CommitHandlerType::Rename, Arc::downgrade(&store.inner)));
    store.store_prefix = store_prefix;
    Ok(store)
}

#[cfg(windows)]
mod windows {
    use std::path::PathBuf;

    use super::*;

    #[derive(Debug)]
    pub(super) struct UncPath {
        pub(super) root: PathBuf,
        pub(super) relative_path: Path,
        pub(super) store_prefix: String,
    }

    pub(super) fn extract_unc_path(url: &Url) -> Result<Option<UncPath>> {
        if url.scheme() != "file" {
            return Ok(None);
        }

        let Some(host) = url.host_str().filter(|host| *host != "localhost") else {
            return Ok(None);
        };
        let encoded_path = url.path().strip_prefix('/').unwrap_or(url.path());
        let (encoded_share, relative_path) =
            encoded_path.split_once('/').unwrap_or((encoded_path, ""));
        if encoded_share.is_empty() {
            return Err(Error::invalid_input(format!(
                "UNC URL '{}' is missing a share name",
                url
            )));
        }

        let share = Path::from_url_path(encoded_share).map_err(|error| {
            Error::invalid_input(format!(
                "Failed to parse share name from UNC URL '{}': {}",
                url, error
            ))
        })?;
        if share.parts_count() != 1 || share.as_ref().contains('\\') {
            return Err(Error::invalid_input(format!(
                "UNC URL '{}' has an invalid share name",
                url
            )));
        }

        Ok(Some(UncPath {
            root: PathBuf::from(format!(r"\\{}\{}", host, share)),
            relative_path: Path::from_url_path(relative_path).map_err(|error| {
                Error::invalid_input(format!(
                    "Failed to parse path '{}' from UNC URL '{}': {}",
                    relative_path, url, error
                ))
            })?,
            store_prefix: format!("{}${}/{}", url.scheme(), host, encoded_share),
        }))
    }
}

#[lance_derive::async_trait]
impl ObjectStoreProvider for FileStoreProvider {
    fn builtin_physical_provider_token(&self) -> Option<super::BuiltinPhysicalProviderToken> {
        Some(super::BuiltinPhysicalProviderToken::new(
            super::BuiltinPhysicalStoreKind::Local,
        ))
    }
    async fn new_store(&self, base_path: Url, params: &ObjectStoreParams) -> Result<ObjectStore> {
        let block_size = params.block_size.unwrap_or(DEFAULT_LOCAL_BLOCK_SIZE);
        let storage_options = StorageOptions(params.storage_options().cloned().unwrap_or_default());
        let download_retry_count = storage_options.download_retry_count();
        let local_fsync = storage_options.local_bool("local_fsync")?;
        let external_tag_coordination =
            storage_options.local_bool("local_tag_external_coordination")?;

        #[cfg(windows)]
        let (inner, local_dir_operations) = match windows::extract_unc_path(&base_path)? {
            Some(unc_path) => {
                let inner =
                    LocalFileSystem::new_with_prefix(unc_path.root)?.with_fsync(local_fsync);
                let operations = FileSystemDirOperations {
                    local_file_system: inner.clone(),
                };
                (
                    inner,
                    Some(Arc::new(operations) as Arc<dyn LocalDirOperations>),
                )
            }
            None => (LocalFileSystem::new().with_fsync(local_fsync), None),
        };
        #[cfg(not(windows))]
        let inner = LocalFileSystem::new().with_fsync(local_fsync);
        #[cfg(not(windows))]
        let local_dir_operations = None;

        let inner: Arc<dyn object_store::ObjectStore> = Arc::new(inner);
        let max_iop_size = if base_path.scheme() == "file+direct" {
            (*DEFAULT_MAX_IOP_SIZE).max(DIRECT_IO_MIN_IOP_SIZE)
        } else {
            *DEFAULT_MAX_IOP_SIZE
        };
        Ok(ObjectStore {
            directory_store: None,
            mutation_backend: Some((
                MutationBackend::Local {
                    external_tag_coordination,
                },
                Arc::downgrade(&inner),
            )),
            opendal_path_encoding: None,
            native_s3_lister_backend: None,
            builtin_physical_store: Some((
                super::BuiltinPhysicalStoreKind::Local,
                Arc::downgrade(&inner),
            )),
            commit_handler_type: cfg!(windows)
                .then(|| (CommitHandlerType::Rename, Arc::downgrade(&inner))),
            inner,
            external_blob_inner: None,
            _external_blob_origin: None,
            local_dir_operations,
            local_fsync,
            scheme: base_path.scheme().to_owned(),
            block_size,
            has_explicit_block_size: params.block_size.is_some(),
            max_iop_size,
            use_constant_size_upload_parts: false,
            list_is_lexically_ordered: false,
            io_parallelism: params.resolved_io_parallelism(DEFAULT_LOCAL_IO_PARALLELISM)?,
            download_retry_count,
            scheduler_error_mode: Default::default(),
            io_tracker: Default::default(),
            store_prefix: self
                .calculate_object_store_prefix(&base_path, params.storage_options())?,
            // Listed in full: reading a directory is one local walk whatever the page size,
            // so there is no request for a page to be pushed into.
            paginated_lister: None,
        })
    }

    async fn new_backend(
        &self,
        base_path: Url,
        params: &ObjectStoreParams,
    ) -> Result<BackendConfig> {
        let block_size = params.block_size.unwrap_or(DEFAULT_LOCAL_BLOCK_SIZE);
        let storage_options = StorageOptions(params.storage_options().cloned().unwrap_or_default());
        let local_fsync = storage_options.local_bool("local_fsync")?;
        let external_tag_coordination =
            storage_options.local_bool("local_tag_external_coordination")?;

        #[cfg(windows)]
        let (inner, local_dir_operations) = match windows::extract_unc_path(&base_path)? {
            Some(unc_path) => {
                let inner =
                    LocalFileSystem::new_with_prefix(unc_path.root)?.with_fsync(local_fsync);
                let operations = FileSystemDirOperations {
                    local_file_system: inner.clone(),
                };
                (
                    inner,
                    Some(Arc::new(operations) as Arc<dyn LocalDirOperations>),
                )
            }
            None => (LocalFileSystem::new().with_fsync(local_fsync), None),
        };
        #[cfg(not(windows))]
        let inner = LocalFileSystem::new().with_fsync(local_fsync);
        #[cfg(not(windows))]
        let local_dir_operations = None;

        let scheme = base_path.scheme().to_owned();
        let local_io = match scheme.as_str() {
            "file+uring" => LocalIo::Uring,
            "file+direct" => LocalIo::DirectIo,
            "file-object-store" => LocalIo::Backend,
            _ => LocalIo::Direct,
        };
        let max_iop_size = if scheme == "file+direct" {
            (*DEFAULT_MAX_IOP_SIZE).max(DIRECT_IO_MIN_IOP_SIZE)
        } else {
            *DEFAULT_MAX_IOP_SIZE
        };
        let mut config = BackendConfig::new(
            crate::storage::backend::object_store::from_object_store(Arc::new(inner)),
            scheme.clone(),
        );
        config.store_prefix =
            Some(self.calculate_object_store_prefix(&base_path, params.storage_options())?);
        config.block_size = block_size;
        config.has_explicit_block_size = params.block_size.is_some();
        config.max_iop_size = max_iop_size;
        config.io_parallelism = DEFAULT_LOCAL_IO_PARALLELISM;
        config.list_is_lexically_ordered = false;
        config.local_dir_operations = local_dir_operations;
        config.local_fsync = local_fsync;
        config.direct_local_io = true;
        config.local_io = local_io;
        config.is_local = scheme != "file-object-store";
        config.is_remote = scheme == "file-object-store";
        config.prefers_lite_scheduler = scheme == "file+uring";
        config.commit_handler_type = cfg!(windows).then_some(CommitHandlerType::Rename);
        config.mutation_backend = Some(MutationBackend::Local {
            external_tag_coordination,
        });
        config.builtin_physical_store = Some(super::BuiltinPhysicalStoreKind::Local);
        Ok(config)
    }

    fn extract_path(&self, url: &Url) -> Result<Path> {
        #[cfg(windows)]
        if let Some(unc_path) = windows::extract_unc_path(url)? {
            return Ok(unc_path.relative_path);
        }
        if let Ok(file_path) = url.to_file_path()
            && let Ok(path) = Path::from_absolute_path(&file_path)
        {
            return Ok(path);
        }

        Path::from_url_path(url.path()).map_err(|e| {
            Error::invalid_input(format!("Failed to parse path '{}': {}", url.path(), e))
        })
    }

    fn calculate_object_store_prefix(
        &self,
        url: &Url,
        _storage_options: Option<&HashMap<String, String>>,
    ) -> Result<String> {
        #[cfg(windows)]
        if let Some(unc_path) = windows::extract_unc_path(url)? {
            return Ok(unc_path.store_prefix);
        }

        Ok(url.scheme().to_string())
    }
}

#[cfg(test)]
mod tests {
    use std::fs::{create_dir_all, write};
    use std::path::Path as StdPath;

    use crate::object_store::{StorageOptionsAccessor, uri_to_url};
    use rstest::rstest;
    #[cfg(unix)]
    use std::os::unix::fs::symlink;
    use tempfile::tempdir;

    use super::*;

    #[rstest]
    #[case::direct("file")]
    #[case::object_store("file-object-store")]
    #[tokio::test]
    async fn test_local_fsync_storage_option(#[case] scheme: &str) {
        let provider = FileStoreProvider;
        let url = Url::parse(&format!("{scheme}:///")).unwrap();
        let default_store = provider
            .new_store(url.clone(), &ObjectStoreParams::default())
            .await
            .unwrap();
        assert!(!default_store.local_fsync);

        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([("local_fsync".to_owned(), "true".to_owned())]),
            ))),
            ..Default::default()
        };
        let store = provider.new_store(url, &params).await.unwrap();
        assert!(store.local_fsync);

        let directory = tempdir().unwrap();
        let file_path = directory.path().join("data");
        let object_path = Path::from_absolute_path(&file_path).unwrap();
        store.put(&object_path, b"data").await.unwrap();
        assert_eq!(std::fs::read(file_path).unwrap(), b"data");
    }

    #[rstest]
    #[case::durability("local_fsync")]
    #[case::tag_coordination("local_tag_external_coordination")]
    #[tokio::test]
    async fn test_invalid_local_boolean_storage_option(#[case] option: &str) {
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([(option.to_owned(), "sometimes".to_owned())]),
            ))),
            ..Default::default()
        };
        let error = FileStoreProvider
            .new_store(Url::parse("file:///").unwrap(), &params)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains(option), "{error}");
        assert!(error.to_string().contains("sometimes"), "{error}");
    }

    #[cfg(unix)]
    #[rstest]
    #[case::direct("file")]
    #[case::object_store("file-object-store")]
    #[tokio::test]
    async fn test_external_tag_coordination_preserves_local_paths(#[case] scheme: &str) {
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([("local_tag_external_coordination".into(), "true".into())]),
            ))),
            ..Default::default()
        };
        let store = FileStoreProvider
            .new_store(Url::parse(&format!("{scheme}:///")).unwrap(), &params)
            .await
            .unwrap();
        assert!(store.has_absolute_local_mapping());
        assert_eq!(store.has_direct_local_paths(), scheme == "file");
        let dir = tempdir().unwrap();
        let missing = Path::from_absolute_path(dir.path().join("absent")).unwrap();
        assert!(store.open_local_mutation(&missing).await.unwrap().is_none());
    }

    fn rooted_local_store(root: &StdPath) -> ObjectStore {
        rooted_local_store_for_test(root, "file$rooted-test".to_owned()).unwrap()
    }

    #[tokio::test]
    async fn test_rooted_remove_dir_all_removes_tree() {
        let sandbox = tempdir().unwrap();
        let root = sandbox.path().join("share");
        let dataset = root.join("dataset");
        create_dir_all(dataset.join("nested")).unwrap();
        write(dataset.join("nested/data"), "delete").unwrap();

        rooted_local_store(&root)
            .remove_dir_all(Path::from("dataset"))
            .await
            .unwrap();

        assert!(!dataset.exists(), "recursive deletion must remove the tree");
    }

    #[tokio::test]
    async fn test_rooted_staging_listing_uses_local_root() {
        let sandbox = tempdir().unwrap();
        let root = sandbox.path().join("share");
        let dataset = root.join("dataset");
        create_dir_all(dataset.join("nested#1")).unwrap();
        write(dataset.join("nested#1/file#1"), "staging").unwrap();
        let store = rooted_local_store(&root);
        let mut files = store.read_local_staging_files(&Path::from("dataset"));
        let file = futures::TryStreamExt::try_next(&mut files)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            file.location,
            Path::parse("dataset/nested#1/file#1").unwrap()
        );
        assert_eq!(file.size, 7);
        store.delete(&file.location).await.unwrap();
        assert!(!dataset.join("nested#1/file#1").exists());
        assert!(
            futures::TryStreamExt::try_next(&mut files)
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn test_rooted_canonicalize_uses_local_root() {
        let sandbox = tempdir().unwrap();
        let root = sandbox.path().join("share");
        let dataset = root.join("dataset");
        create_dir_all(&dataset).unwrap();
        let store = rooted_local_store(&root);

        let canonical = store
            .canonicalize_local_path(&Path::from("dataset"))
            .await
            .unwrap()
            .expect("rooted local paths should canonicalize");

        assert_eq!(
            canonical,
            std::fs::canonicalize(&dataset).unwrap(),
            "canonicalization must use the store's filesystem root"
        );
        assert!(!store.has_direct_local_paths());
        #[cfg(unix)]
        {
            symlink(&dataset, root.join("alias")).unwrap();
            assert_eq!(
                store
                    .resolve_local_reference(&Path::from("alias/missing/empty.blob"))
                    .await
                    .unwrap(),
                Some(canonical.join("missing/empty.blob"))
            );
            assert_eq!(
                store
                    .canonicalize_local_path(&Path::from("alias"))
                    .await
                    .unwrap(),
                Some(canonical)
            );
        }
        assert!(
            store
                .canonicalize_local_path(&Path::from("missing"))
                .await
                .unwrap()
                .is_none()
        );
        assert!(
            ObjectStore::memory()
                .canonicalize_local_path(&Path::from("dataset"))
                .await
                .unwrap()
                .is_none()
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_rooted_remove_dir_all_does_not_follow_directory_symlink() {
        let sandbox = tempdir().unwrap();
        let root = sandbox.path().join("share");
        let dataset = root.join("dataset");
        let outside = sandbox.path().join("outside");
        create_dir_all(&dataset).unwrap();
        create_dir_all(&outside).unwrap();
        let sentinel = outside.join("sentinel");
        write(&sentinel, "keep").unwrap();
        symlink(&outside, dataset.join("link")).unwrap();

        rooted_local_store(&root)
            .remove_dir_all(Path::from("dataset"))
            .await
            .unwrap();

        assert!(
            sentinel.exists(),
            "recursive deletion must not follow links"
        );
        assert!(!dataset.exists(), "recursive deletion must remove the tree");
    }

    #[test]
    fn test_file_store_path() {
        let provider = FileStoreProvider;

        let cases = [
            ("file:///", ""),
            ("file:///usr/local/bin", "usr/local/bin"),
            ("file-object-store:///path/to/file", "path/to/file"),
            ("file:///path/to/foo/../bar", "path/to/bar"),
        ];

        for (uri, expected_path) in cases {
            let url = uri_to_url(uri).unwrap();
            let path = provider.extract_path(&url).unwrap();
            assert_eq!(path.as_ref(), expected_path, "uri: '{}'", uri);
        }
    }

    #[test]
    fn test_calculate_object_store_prefix() {
        let provider = FileStoreProvider;
        assert_eq!(
            "file",
            provider
                .calculate_object_store_prefix(&Url::parse("file:///etc").unwrap(), None)
                .unwrap()
        );
    }

    #[test]
    fn test_calculate_object_store_prefix_for_file_object_store() {
        let provider = FileStoreProvider;
        assert_eq!(
            "file-object-store",
            provider
                .calculate_object_store_prefix(
                    &Url::parse("file-object-store:///etc").unwrap(),
                    None
                )
                .unwrap()
        );
    }

    #[test]
    #[cfg(windows)]
    fn test_file_store_path_windows() {
        let provider = FileStoreProvider;

        let cases = [
            (
                "C:\\Users\\ADMINI~1\\AppData\\Local\\",
                "C:/Users/ADMINI~1/AppData/Local",
            ),
            (
                "C:\\Users\\ADMINI~1\\AppData\\Local\\..\\",
                "C:/Users/ADMINI~1/AppData",
            ),
            (
                "file-object-store:///C:/Users/ADMINI~1/AppData/Local",
                "C:/Users/ADMINI~1/AppData/Local",
            ),
            (
                "file:///C:/Users/RUNNER~1/AppData/Local/Temp/tmpm49j_w0f",
                "C:/Users/RUNNER~1/AppData/Local/Temp/tmpm49j_w0f",
            ),
            (
                "file://192.168.0.1/My%20Share/data/my-dataset.lance",
                "data/my-dataset.lance",
            ),
        ];

        for (uri, expected_path) in cases {
            let url = uri_to_url(uri).unwrap();
            let path = provider.extract_path(&url).unwrap();
            assert_eq!(path.as_ref(), expected_path);
        }
    }

    #[test]
    #[cfg(windows)]
    fn test_unc_share_path() {
        let url = Url::parse("file://server/My%20Share/data/my-dataset.lance").unwrap();
        let unc_path = windows::extract_unc_path(&url).unwrap().unwrap();

        assert_eq!(
            unc_path.root,
            std::path::PathBuf::from(r"\\server\My Share")
        );
        assert_eq!(unc_path.relative_path.as_ref(), "data/my-dataset.lance");
        assert_eq!(unc_path.store_prefix, "file$server/My%20Share");

        let object_store_url =
            Url::parse("file-object-store://server/My%20Share/data/my-dataset.lance").unwrap();
        assert!(
            windows::extract_unc_path(&object_store_url)
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn test_file_new_backend_preserves_scheme_policies() {
        let provider = FileStoreProvider;
        let params = ObjectStoreParams::default();

        let file = provider
            .new_backend(Url::parse("file:///tmp/a").unwrap(), &params)
            .await
            .unwrap();
        assert_eq!(file.local_io, LocalIo::Direct);
        assert!(file.is_local);
        assert!(!file.is_remote);
        assert!(!file.prefers_lite_scheduler);

        let uring = provider
            .new_backend(Url::parse("file+uring:///tmp/a").unwrap(), &params)
            .await
            .unwrap();
        assert_eq!(uring.local_io, LocalIo::Uring);
        assert!(uring.is_local);
        assert!(!uring.is_remote);
        assert!(uring.prefers_lite_scheduler);

        let direct = provider
            .new_backend(Url::parse("file+direct:///tmp/a").unwrap(), &params)
            .await
            .unwrap();
        assert_eq!(direct.local_io, LocalIo::DirectIo);
        assert!(direct.is_local);
        assert!(!direct.is_remote);
        assert!(direct.max_iop_size >= DIRECT_IO_MIN_IOP_SIZE);

        let object_store_scheme = provider
            .new_backend(Url::parse("file-object-store:///tmp/a").unwrap(), &params)
            .await
            .unwrap();
        assert_eq!(object_store_scheme.local_io, LocalIo::Backend);
        assert!(!object_store_scheme.is_local);
        assert!(object_store_scheme.is_remote);
    }
}
