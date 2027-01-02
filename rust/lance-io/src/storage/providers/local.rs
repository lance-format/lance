// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{collections::HashMap, sync::Arc};

use crate::storage::LocalDirOperations;
use crate::storage::Path;
use crate::storage::{
    CommitHandlerType, DEFAULT_LOCAL_BLOCK_SIZE, DEFAULT_LOCAL_IO_PARALLELISM,
    DEFAULT_MAX_IOP_SIZE, DIRECT_IO_MIN_IOP_SIZE, MutationBackend, StorageOptions, StorageParams,
    StorageProvider,
    providers::{BackendConfig, LocalIo},
};
use lance_core::Error;
use lance_core::error::Result;
use object_store::local::LocalFileSystem;
#[cfg(any(windows, test, feature = "test-util"))]
use std::io::ErrorKind;
use url::Url;

#[derive(Default, Debug)]
pub struct FileStoreProvider;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReadMode {
    Buffered,
    Direct,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReadEngine {
    Standard,
    IoUring,
}

fn scheme_io(scheme: &str) -> LocalIo {
    match scheme {
        "file+uring" => LocalIo::Uring,
        "file+direct" => LocalIo::DirectIo,
        "file-object-store" => LocalIo::Backend,
        _ => LocalIo::Direct,
    }
}

// A scheme constrains only the axis it names. Resolve the pair to a reader
// before opening files so an unsupported combination cannot silently degrade.
pub(super) fn local_reader(scheme: &str, params: &StorageParams) -> Result<LocalIo> {
    let option = |key| {
        params
            .storage_options()
            .and_then(|options| StorageOptions::local_option(options, key))
            .map(|value| value.trim().to_ascii_lowercase())
    };
    let mode = option("local_read_mode");
    let engine = option("local_read_engine");
    let default = scheme_io(scheme);
    if mode.is_none() && engine.is_none() {
        return Ok(default);
    }
    let mode = match mode.as_deref() {
        None if default == LocalIo::DirectIo => ReadMode::Direct,
        Some("buffered") if default == LocalIo::DirectIo => {
            return Err(Error::invalid_input(
                "file+direct conflicts with local_read_mode=buffered",
            ));
        }
        None | Some("buffered") => ReadMode::Buffered,
        Some("direct") => ReadMode::Direct,
        Some(value) => {
            return Err(Error::invalid_input(format!(
                "storage option local_read_mode must be `buffered` or `direct`, got `{value}`"
            )));
        }
    };
    let engine = match engine.as_deref() {
        None if default == LocalIo::Uring => ReadEngine::IoUring,
        Some("standard") if default == LocalIo::Uring => {
            return Err(Error::invalid_input(
                "file+uring conflicts with local_read_engine=standard",
            ));
        }
        None | Some("standard") => ReadEngine::Standard,
        Some("io_uring") => ReadEngine::IoUring,
        Some(value) => {
            return Err(Error::invalid_input(format!(
                "storage option local_read_engine must be `standard` or `io_uring`, got `{value}`"
            )));
        }
    };
    let (reader, requested) = match (mode, engine) {
        (ReadMode::Buffered, ReadEngine::Standard) => return Ok(default),
        (ReadMode::Direct, ReadEngine::Standard) => (LocalIo::DirectIo, "local_read_mode=direct"),
        (ReadMode::Buffered, ReadEngine::IoUring) => (LocalIo::Uring, "local_read_engine=io_uring"),
        (ReadMode::Direct, ReadEngine::IoUring) => {
            return Err(Error::invalid_input(
                "local_read_mode=direct cannot be combined with local_read_engine=io_uring",
            ));
        }
    };
    if default == LocalIo::Backend || !params.backend_wrappers.is_empty() {
        return Err(Error::not_supported(format!(
            "{requested} requires an unwrapped native local file reader"
        )));
    }
    if !cfg!(target_os = "linux") {
        return Err(Error::not_supported(format!("{requested} requires Linux")));
    }
    Ok(reader)
}

impl FileStoreProvider {
    pub(super) fn default_backend() -> BackendConfig {
        let mut config = BackendConfig::new(
            crate::storage::backend::object_store::from_object_store(Arc::new(
                LocalFileSystem::new(),
            )),
            "file",
        );
        config.store_prefix = Some("file".to_owned());
        config.block_size = DEFAULT_LOCAL_BLOCK_SIZE;
        config.io_parallelism = DEFAULT_LOCAL_IO_PARALLELISM;
        config.list_is_lexically_ordered = false;
        config.direct_local_io = true;
        config.local_io = LocalIo::Direct;
        config.native_local_writer = true;
        config.is_local = true;
        config.is_remote = false;
        config.prefers_lite_scheduler = false;
        config.commit_handler_type = cfg!(windows).then_some(CommitHandlerType::Rename);
        config.mutation_backend = Some(MutationBackend::Local {
            external_tag_coordination: false,
        });
        config.builtin_physical_store = Some(super::BuiltinPhysicalStoreKind::Local);
        config.physical_store_id = Some(crate::storage::physical_id::local_physical_store_id(None));
        config.physical_store_provenance = Some(super::BuiltinPhysicalProviderKind::Physical(
            super::BuiltinPhysicalStoreKind::Local,
        ));
        config
    }
}

#[cfg(any(windows, test, feature = "test-util"))]
fn to_os_path(path: &Path) -> Result<object_store::path::Path> {
    crate::storage::backend::object_store::to_path(path).map_err(Error::from)
}

#[cfg(any(windows, test, feature = "test-util"))]
#[derive(Debug)]
struct FileSystemDirOperations {
    local_file_system: LocalFileSystem,
}

#[cfg(any(windows, test, feature = "test-util"))]
#[lance_derive::async_trait]
impl LocalDirOperations for FileSystemDirOperations {
    fn file_to_filesystem(&self, path: &Path) -> Result<std::path::PathBuf> {
        self.local_file_system
            .path_to_filesystem(&to_os_path(path)?)
            .map_err(|error| crate::storage::backend::object_store::from_error(error).into())
    }

    fn directory_to_filesystem(&self, path: &Path) -> Result<std::path::PathBuf> {
        // This maps directory prefixes, which may themselves end in '#<digits>'.
        // A valid placeholder filename bypasses LocalFileSystem's file-name guard
        // while retaining its rooted path and Windows filename conversions.
        let placeholder = self
            .local_file_system
            .path_to_filesystem(&to_os_path(&path.clone().join("__lance_directory__"))?)
            .map_err(crate::storage::backend::object_store::from_error)?;
        placeholder
            .parent()
            .map(std::path::Path::to_path_buf)
            .ok_or_else(|| Error::io(format!("Cannot resolve local directory prefix {path}")))
    }

    async fn remove_dir_all(&self, path: &Path) -> Result<()> {
        let local_path = self
            .local_file_system
            .path_to_filesystem(&to_os_path(path)?)
            .map_err(crate::storage::backend::object_store::from_error)?;
        let storage_path = path.to_string();
        tokio::task::spawn_blocking(move || {
            std::fs::remove_dir_all(local_path).map_err(|error| match error.kind() {
                ErrorKind::NotFound => Error::not_found(storage_path),
                _ => Error::from(error),
            })
        })
        .await
        .map_err(|error| Error::io(format!("recursive directory removal task failed: {error}")))?
    }

    async fn canonicalize(&self, path: &Path) -> Result<Option<std::path::PathBuf>> {
        let local_path = self
            .local_file_system
            .path_to_filesystem(&to_os_path(path)?)
            .map_err(crate::storage::backend::object_store::from_error)?;
        crate::storage::canonicalize_local_io_result(tokio::fs::canonicalize(local_path).await)
    }
}

/// Build a test backend config using the same rooted path mapping as UNC storage.
#[doc(hidden)]
#[cfg(any(test, feature = "test-util"))]
pub fn rooted_local_backend_for_test(
    root: &std::path::Path,
    store_prefix: String,
) -> Result<BackendConfig> {
    let local_file_system = LocalFileSystem::new_with_prefix(root)
        .map_err(crate::storage::backend::object_store::from_error)?;
    let mut config = BackendConfig::new(
        crate::storage::backend::object_store::from_object_store(Arc::new(
            local_file_system.clone(),
        )),
        "file",
    );
    config.store_prefix = Some(store_prefix);
    config.io_parallelism = DEFAULT_LOCAL_IO_PARALLELISM;
    config.local_dir_operations = Some(Arc::new(FileSystemDirOperations { local_file_system }));
    config.local_io = LocalIo::Backend;
    config.is_local = true;
    config.is_remote = false;
    config.mutation_backend = Some(MutationBackend::Local {
        external_tag_coordination: false,
    });
    config.commit_handler_type = Some(CommitHandlerType::Rename);
    let canonical_root = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    config.builtin_physical_store = Some(super::BuiltinPhysicalStoreKind::Local);
    config.physical_store_id = Some(crate::storage::physical_id::local_physical_store_id(Some(
        &canonical_root.to_string_lossy(),
    )));
    config.physical_store_provenance = Some(super::BuiltinPhysicalProviderKind::Physical(
        super::BuiltinPhysicalStoreKind::Local,
    ));
    Ok(config)
}

/// Build a test backend using the same rooted path mapping as UNC storage.
#[doc(hidden)]
#[cfg(any(test, feature = "test-util"))]
pub fn rooted_local_store_for_test(
    root: &std::path::Path,
    store_prefix: String,
) -> Result<crate::storage::Storage> {
    let local_file_system = LocalFileSystem::new_with_prefix(root)
        .map_err(crate::storage::backend::object_store::from_error)?;
    let mut store = crate::storage::Storage::local();
    store.local_dir_operations = Some(Arc::new(FileSystemDirOperations {
        local_file_system: local_file_system.clone(),
    }));
    store.inner =
        crate::storage::backend::object_store::from_object_store(Arc::new(local_file_system));
    store.direct_local_io = false;
    store.mutation_backend = Some(MutationBackend::Local {
        external_tag_coordination: false,
    });
    store.commit_handler_type = Some(CommitHandlerType::Rename);
    store.store_prefix = store_prefix;
    let canonical_root = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    store.physical_store_id = Some(crate::storage::physical_id::local_physical_store_id(Some(
        &canonical_root.to_string_lossy(),
    )));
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
impl StorageProvider for FileStoreProvider {
    fn builtin_physical_provider_token(&self) -> Option<super::BuiltinPhysicalProviderToken> {
        Some(super::BuiltinPhysicalProviderToken::new(
            super::BuiltinPhysicalStoreKind::Local,
        ))
    }
    async fn new_backend(&self, base_path: Url, params: &StorageParams) -> Result<BackendConfig> {
        let local_io = local_reader(base_path.scheme(), params)?;
        let block_size = params.block_size.unwrap_or(DEFAULT_LOCAL_BLOCK_SIZE);
        let storage_options = StorageOptions(params.storage_options().cloned().unwrap_or_default());
        let local_fsync = storage_options.local_bool("local_fsync")?;
        let local_writer_thread = storage_options.local_bool("local_writer_thread")?;
        let external_tag_coordination =
            storage_options.local_bool("local_tag_external_coordination")?;

        #[cfg(windows)]
        let (inner, local_dir_operations, unc_root_id) =
            match windows::extract_unc_path(&base_path)? {
                Some(unc_path) => {
                    let inner = LocalFileSystem::new_with_prefix(unc_path.root)
                        .map_err(crate::storage::backend::object_store::from_error)?
                        .with_fsync(local_fsync);
                    let operations = FileSystemDirOperations {
                        local_file_system: inner.clone(),
                    };
                    (
                        inner,
                        Some(Arc::new(operations) as Arc<dyn LocalDirOperations>),
                        Some(unc_path.store_prefix),
                    )
                }
                None => (LocalFileSystem::new().with_fsync(local_fsync), None, None),
            };
        #[cfg(not(windows))]
        let inner = LocalFileSystem::new().with_fsync(local_fsync);
        #[cfg(not(windows))]
        let local_dir_operations: Option<Arc<dyn LocalDirOperations>> = None;
        #[cfg(not(windows))]
        let unc_root_id: Option<String> = None;

        let scheme = base_path.scheme().to_owned();
        let max_iop_size = if local_io == LocalIo::DirectIo {
            (*DEFAULT_MAX_IOP_SIZE).max(DIRECT_IO_MIN_IOP_SIZE)
        } else {
            *DEFAULT_MAX_IOP_SIZE
        };
        let mut config = BackendConfig::new(
            crate::storage::backend::object_store::from_object_store(Arc::new(inner)),
            scheme.clone(),
        );
        config.store_prefix =
            Some(self.calculate_storage_prefix(&base_path, params.storage_options())?);
        config.block_size = block_size;
        config.has_explicit_block_size = params.block_size.is_some();
        config.max_iop_size = max_iop_size;
        config.io_parallelism = DEFAULT_LOCAL_IO_PARALLELISM;
        config.list_is_lexically_ordered = false;
        config.direct_local_io = local_dir_operations.is_none();
        config.local_dir_operations = local_dir_operations;
        config.local_fsync = local_fsync;
        config.local_writer_thread = local_writer_thread;
        config.local_io = local_io;
        // Keep the original writer for each scheme regardless of read options.
        config.native_local_writer = scheme_io(&scheme) == LocalIo::Direct;
        config.is_local = scheme != "file-object-store";
        config.is_remote = scheme == "file-object-store";
        config.prefers_lite_scheduler = false;
        config.commit_handler_type = cfg!(windows).then_some(CommitHandlerType::Rename);
        config.mutation_backend = Some(MutationBackend::Local {
            external_tag_coordination,
        });
        config.builtin_physical_store = Some(super::BuiltinPhysicalStoreKind::Local);
        config.physical_store_id = Some(crate::storage::physical_id::local_physical_store_id(
            unc_root_id.as_deref(),
        ));
        config.physical_store_provenance = Some(super::BuiltinPhysicalProviderKind::Physical(
            super::BuiltinPhysicalStoreKind::Local,
        ));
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

        Path::from_url_path(url.path()).map_err(|e| Error::invalid_input_source(Box::new(e)))
    }

    fn calculate_storage_prefix(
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

    use crate::storage::{Storage, StorageOptionsAccessor, StorageRegistry, uri_to_url};
    use rstest::rstest;
    #[cfg(unix)]
    use std::os::unix::fs::symlink;
    use tempfile::tempdir;

    use super::*;

    #[rstest]
    #[case::direct("file")]
    #[case::storage("file-object-store")]
    #[tokio::test]
    async fn test_local_fsync_storage_option(#[case] scheme: &str) {
        let registry = StorageRegistry::default();
        let url = Url::parse(&format!("{scheme}:///")).unwrap();
        let default_store = registry
            .new_store(url.clone(), &StorageParams::default())
            .await
            .unwrap();
        assert!(!default_store.local_fsync);

        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([("local_fsync".to_owned(), "true".to_owned())]),
            ))),
            ..Default::default()
        };
        let store = registry.new_store(url, &params).await.unwrap();
        assert!(store.local_fsync);

        let directory = tempdir().unwrap();
        let file_path = directory.path().join("data");
        let object_path = Path::from_absolute_path(&file_path).unwrap();
        store.put(&object_path, b"data").await.unwrap();
        assert_eq!(std::fs::read(file_path).unwrap(), b"data");
    }

    #[tokio::test]
    async fn test_local_writer_thread_storage_option() {
        for (value, expected) in [(None, false), (Some("true"), true), (Some("FALSE"), false)] {
            let options: HashMap<String, String> = value
                .map(|v| HashMap::from([("local_writer_thread".to_owned(), v.to_owned())]))
                .unwrap_or_default();
            let params = StorageParams {
                storage_options_accessor: Some(Arc::new(
                    StorageOptionsAccessor::with_static_options(options),
                )),
                ..Default::default()
            };
            let config = FileStoreProvider
                .new_backend(Url::parse("file:///").unwrap(), &params)
                .await
                .unwrap();
            assert_eq!(config.local_writer_thread, expected, "{value:?}");
        }
    }

    #[rstest]
    #[case::writer_thread("local_writer_thread")]
    #[case::durability("local_fsync")]
    #[case::tag_coordination("local_tag_external_coordination")]
    #[tokio::test]
    async fn test_invalid_local_boolean_storage_option(#[case] option: &str) {
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([(option.to_owned(), "sometimes".to_owned())]),
            ))),
            ..Default::default()
        };
        let error = FileStoreProvider
            .new_backend(Url::parse("file:///").unwrap(), &params)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains(option), "{error}");
        assert!(error.to_string().contains("sometimes"), "{error}");
    }

    #[cfg(unix)]
    #[rstest]
    #[case::direct("file")]
    #[case::storage("file-object-store")]
    #[tokio::test]
    async fn test_external_tag_coordination_preserves_local_paths(#[case] scheme: &str) {
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([("local_tag_external_coordination".into(), "true".into())]),
            ))),
            ..Default::default()
        };
        let store = StorageRegistry::default()
            .new_store(Url::parse(&format!("{scheme}:///")).unwrap(), &params)
            .await
            .unwrap();
        assert!(store.has_absolute_local_mapping());
        assert_eq!(store.has_direct_local_paths(), scheme == "file");
        let dir = tempdir().unwrap();
        let missing = Path::from_absolute_path(dir.path().join("absent")).unwrap();
        assert!(store.open_local_mutation(&missing).await.unwrap().is_none());
    }

    fn rooted_local_store(root: &StdPath) -> Storage {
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
            Storage::memory()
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
    fn test_calculate_storage_prefix() {
        let provider = FileStoreProvider;
        assert_eq!(
            "file",
            provider
                .calculate_storage_prefix(&Url::parse("file:///etc").unwrap(), None)
                .unwrap()
        );
    }

    #[test]
    fn test_calculate_storage_prefix_for_file_object_store() {
        let provider = FileStoreProvider;
        assert_eq!(
            "file-object-store",
            provider
                .calculate_storage_prefix(&Url::parse("file-object-store:///etc").unwrap(), None)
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

        let storage_url =
            Url::parse("file-object-store://server/My%20Share/data/my-dataset.lance").unwrap();
        assert!(windows::extract_unc_path(&storage_url).unwrap().is_none());
    }

    #[rstest]
    #[case("file+direct", "local_read_mode", "buffered")]
    #[case("file+uring", "local_read_engine", "standard")]
    #[case("file+direct", "local_read_engine", "io_uring")]
    #[case("file+uring", "local_read_mode", "direct")]
    #[case("file-object-store", "local_read_mode", "direct")]
    fn test_local_read_conflicts(#[case] scheme: &str, #[case] key: &str, #[case] value: &str) {
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([(key.to_owned(), value.to_owned())]),
            ))),
            ..Default::default()
        };
        let error = local_reader(scheme, &params).unwrap_err();
        assert!(
            error.to_string().contains(&format!("{key}={value}")),
            "{error}"
        );
    }

    #[tokio::test]
    async fn test_file_new_backend_preserves_scheme_policies() {
        let provider = FileStoreProvider;
        let params = StorageParams::default();

        let file = provider
            .new_backend(Url::parse("file:///tmp/a").unwrap(), &params)
            .await
            .unwrap();
        assert_eq!(file.local_io, LocalIo::Direct);
        assert!(file.native_local_writer);
        assert_eq!(file.io_parallelism, DEFAULT_LOCAL_IO_PARALLELISM);
        assert!(file.is_local);
        assert!(!file.is_remote);
        assert!(!file.prefers_lite_scheduler);

        let uring = provider
            .new_backend(Url::parse("file+uring:///tmp/a").unwrap(), &params)
            .await
            .unwrap();
        assert_eq!(uring.local_io, LocalIo::Uring);
        assert!(!uring.native_local_writer);
        assert!(uring.is_local);
        assert!(!uring.is_remote);
        assert!(!uring.prefers_lite_scheduler);

        let direct = provider
            .new_backend(Url::parse("file+direct:///tmp/a").unwrap(), &params)
            .await
            .unwrap();
        assert_eq!(direct.local_io, LocalIo::DirectIo);
        assert!(!direct.native_local_writer);
        assert!(direct.is_local);
        assert!(!direct.is_remote);
        assert!(direct.max_iop_size >= DIRECT_IO_MIN_IOP_SIZE);

        let storage_scheme = provider
            .new_backend(Url::parse("file-object-store:///tmp/a").unwrap(), &params)
            .await
            .unwrap();
        assert_eq!(storage_scheme.local_io, LocalIo::Backend);
        assert!(!storage_scheme.is_local);
        assert!(storage_scheme.is_remote);
        assert_eq!(storage_scheme.io_parallelism, DEFAULT_LOCAL_IO_PARALLELISM);

        let root = tempdir().unwrap();
        let rooted = rooted_local_backend_for_test(root.path(), "file$rooted-test".into()).unwrap();
        assert_eq!(rooted.io_parallelism, DEFAULT_LOCAL_IO_PARALLELISM);
    }
}
