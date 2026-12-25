// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Where a MemWAL's files live.
//!
//! The MemWAL directory, `_{dir_id}_mem_wal/`, sits under the *MemWAL root*:
//! the table root, or the path of the registered base that
//! [`MemWalIndexDetails::base_id`] names. On a branch the root is the branch's
//! location relative to either one, `tree/{branch}`. Every WAL, shard manifest
//! and SSTable path is resolved from a [`MemWalLocation`], so none is built
//! from the table root directly.

use std::sync::Arc;

use lance_core::{Error, Result};
use lance_index::mem_wal::MemWalIndexDetails;
use lance_io::object_store::{ObjectStore, ObjectStoreParams};
use lance_table_runtime::branch_location::BRANCH_DIR;
use object_store::path::Path;
use uuid::Uuid;

use super::util::{derived_store_params, mem_wal_path, sstable_uri};
use crate::Dataset;

/// The store, root and identity of one table's MemWAL.
///
/// Resolve it with [`DatasetMemWalExt::mem_wal_location`](super::DatasetMemWalExt::mem_wal_location),
/// then hand its parts to the readers that take a store and a root:
///
/// ```
/// # use lance::{Dataset, Result};
/// # use lance::dataset::mem_wal::{DatasetMemWalExt, ShardManifestStore, WalTailer};
/// # async fn read(dataset: &Dataset, shard_id: uuid::Uuid) -> Result<()> {
/// let location = dataset.mem_wal_location().await?.expect("MemWAL is initialized");
/// let tailer = WalTailer::new(
///     location.object_store().clone(),
///     location.root_path().clone(),
///     location.dir_id(),
///     shard_id,
/// );
/// let manifests = ShardManifestStore::new(
///     location.object_store().clone(),
///     location.root_path(),
///     location.dir_id(),
///     shard_id,
///     2,
/// );
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct MemWalLocation {
    object_store: Arc<ObjectStore>,
    root_path: Path,
    root_uri: String,
    dir_id: String,
    base_id: Option<u32>,
    store_params: Option<ObjectStoreParams>,
}

impl std::fmt::Debug for MemWalLocation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemWalLocation")
            .field("root_uri", &self.root_uri)
            .field("dir_id", &self.dir_id)
            .field("base_id", &self.base_id)
            .finish()
    }
}

impl MemWalLocation {
    /// The location `details` records for `dataset`, as checked out.
    pub async fn resolve(dataset: &Dataset, details: &MemWalIndexDetails) -> Result<Self> {
        Self::for_base(dataset, details.base_id, details.dir_id.clone()).await
    }

    /// The location of a MemWAL `dir_id` rooted at `base_id`, or at the table
    /// root when `None`.
    pub(crate) async fn for_base(
        dataset: &Dataset,
        base_id: Option<u32>,
        dir_id: String,
    ) -> Result<Self> {
        let Some(base_id) = base_id else {
            return Ok(Self {
                object_store: dataset.object_store(None).await?,
                root_path: dataset.branch_location().path,
                root_uri: dataset.uri().to_string(),
                dir_id,
                base_id: None,
                store_params: dataset.store_params().map(derived_store_params),
            });
        };
        let base = dataset.manifest().base_paths.get(&base_id).ok_or_else(|| {
            Error::invalid_input(format!(
                "the MemWAL storage base {base_id} is not registered in the table's base paths"
            ))
        })?;
        let branch = dataset.branch_location().branch;
        let base_path = base.extract_path(dataset.session().store_registry())?;
        Ok(Self {
            object_store: dataset.object_store(Some(base_id)).await?,
            root_path: branch_root_path(&base_path, branch.as_deref()),
            root_uri: branch_root_uri(&base.path, branch.as_deref()),
            dir_id,
            base_id: Some(base_id),
            store_params: Some(derived_store_params(
                &dataset.store_params_for_base(Some(base)),
            )),
        })
    }

    /// A location from its parts: a detached writer's, which is given a store
    /// and root rather than a dataset.
    pub(crate) fn from_parts(
        object_store: Arc<ObjectStore>,
        root_path: Path,
        root_uri: String,
        dir_id: String,
        store_params: Option<ObjectStoreParams>,
    ) -> Self {
        Self {
            object_store,
            root_path,
            root_uri,
            dir_id,
            base_id: None,
            store_params: store_params.as_ref().map(derived_store_params),
        }
    }

    /// The store holding the MemWAL root.
    pub fn object_store(&self) -> &Arc<ObjectStore> {
        &self.object_store
    }

    /// The MemWAL root in [`Self::object_store`]: the parent of the MemWAL
    /// directory.
    pub fn root_path(&self) -> &Path {
        &self.root_path
    }

    /// The MemWAL root as a URI.
    pub fn root_uri(&self) -> &str {
        &self.root_uri
    }

    pub fn dir_id(&self) -> &str {
        &self.dir_id
    }

    /// The registered base holding the MemWAL root; `None` for the table root.
    pub fn base_id(&self) -> Option<u32> {
        self.base_id
    }

    /// Params to open an SSTable URI with: those of the MemWAL root's base,
    /// without a store binding pinned to another location.
    pub fn store_params(&self) -> Option<&ObjectStoreParams> {
        self.store_params.as_ref()
    }

    /// The MemWAL directory, `_{dir_id}_mem_wal/` under the root.
    pub fn dir_path(&self) -> Path {
        mem_wal_path(&self.root_path, &self.dir_id)
    }

    /// URI of the SSTable that a shard manifest records as `folder`.
    pub fn sstable_uri(&self, shard_id: &Uuid, folder: &str) -> String {
        sstable_uri(&self.root_uri, &self.dir_id, shard_id, folder)
    }
}

/// `base` on `branch`: `{base}/tree/{branch}`, or `base` itself on main.
fn branch_root_path(base: &Path, branch: Option<&str>) -> Path {
    match branch {
        Some(branch) => Path::from_iter(
            base.parts()
                .chain(std::iter::once(BRANCH_DIR.into()))
                .chain(branch.split('/').map(Into::into)),
        ),
        None => base.clone(),
    }
}

fn branch_root_uri(base: &str, branch: Option<&str>) -> String {
    let base = base.trim_end_matches('/');
    match branch {
        Some(branch) => format!("{base}/{BRANCH_DIR}/{branch}"),
        None => base.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator};
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use lance_table::format::BasePath;
    use rstest::rstest;

    use super::*;
    use crate::dataset::mem_wal::DatasetMemWalExt;

    #[rstest]
    #[case::main("store/memwal", None, "store/memwal")]
    #[case::branch("store/memwal", Some("dev"), "store/memwal/tree/dev")]
    #[case::nested_branch("store/memwal", Some("a/b"), "store/memwal/tree/a/b")]
    #[case::store_root("", Some("dev"), "tree/dev")]
    fn test_branch_root_path(
        #[case] base: &str,
        #[case] branch: Option<&str>,
        #[case] expected: &str,
    ) {
        assert_eq!(
            branch_root_path(&Path::from(base), branch).as_ref(),
            expected
        );
    }

    #[rstest]
    #[case::main(
        "s3://bucket--use1-az4--x-s3/m/",
        None,
        "s3://bucket--use1-az4--x-s3/m"
    )]
    #[case::branch(
        "s3://bucket--use1-az4--x-s3/m",
        Some("dev"),
        "s3://bucket--use1-az4--x-s3/m/tree/dev"
    )]
    fn test_branch_root_uri(
        #[case] base: &str,
        #[case] branch: Option<&str>,
        #[case] expected: &str,
    ) {
        assert_eq!(branch_root_uri(base, branch), expected);
    }

    async fn table(uri: &str) -> Dataset {
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(HashMap::from([(
                "lance-schema:unenforced-primary-key".to_string(),
                "true".to_string(),
            )])),
        ]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(vec![1]))])
            .unwrap();
        Dataset::write(RecordBatchIterator::new([Ok(batch)], schema), uri, None)
            .await
            .unwrap()
    }

    /// Without a storage base the MemWAL sits under the table root, as it
    /// always has; with one, under the base's path, and on a branch under
    /// `tree/{branch}` of either.
    #[tokio::test]
    async fn test_location_follows_the_storage_base_and_the_branch() {
        let dir = tempfile::tempdir().unwrap();
        let table_uri = format!("{}/table", dir.path().display());
        let mem_wal_uri = format!("{}/memwal", dir.path().display());
        let dataset = Arc::new(table(&table_uri).await);

        let root = MemWalLocation::for_base(&dataset, None, "d1".to_string())
            .await
            .unwrap();
        assert_eq!(root.root_uri(), dataset.uri());
        assert_eq!(root.root_path(), &dataset.branch_location().path);
        assert_eq!(root.base_id(), None);

        let dataset = dataset
            .add_bases(
                vec![BasePath::new(
                    0,
                    mem_wal_uri.clone(),
                    Some("wal".into()),
                    true,
                )],
                None,
            )
            .await
            .unwrap();
        let base_id = dataset.manifest().base_paths.values().next().unwrap().id;
        let on_base = MemWalLocation::for_base(&dataset, Some(base_id), "d1".to_string())
            .await
            .unwrap();
        assert_eq!(on_base.base_id(), Some(base_id));
        assert!(on_base.root_uri().ends_with("/memwal"));
        assert!(on_base.dir_path().as_ref().ends_with("memwal/_d1_mem_wal"));
        assert!(
            on_base
                .sstable_uri(&Uuid::nil(), "ab_gen_1")
                .ends_with("/memwal/_d1_mem_wal/00000000-0000-0000-0000-000000000000/ab_gen_1")
        );

        let mut dataset = dataset;
        let version = dataset.version().version;
        let branch = dataset.create_branch("dev", version, None).await.unwrap();
        let on_branch = MemWalLocation::for_base(&branch, Some(base_id), "d1".to_string())
            .await
            .unwrap();
        assert!(
            on_branch
                .dir_path()
                .as_ref()
                .ends_with("memwal/tree/dev/_d1_mem_wal"),
            "{}",
            on_branch.dir_path()
        );
        assert!(on_branch.root_uri().ends_with("/memwal/tree/dev"));

        assert!(dataset.mem_wal_location().await.unwrap().is_none());
    }

    /// `storage_base` names a registered base by name or by path, and nothing
    /// else.
    #[rstest]
    #[case::by_name("wal", true)]
    #[case::by_path("", true)]
    #[case::unregistered("elsewhere", false)]
    #[tokio::test]
    async fn test_storage_base_resolves_a_registered_base(
        #[case] name_or_path: &str,
        #[case] accepted: bool,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let table_uri = format!("{}/table", dir.path().display());
        let mem_wal_uri = format!("{}/memwal", dir.path().display());
        let dataset = Arc::new(table(&table_uri).await);
        let mut dataset = dataset
            .add_bases(
                vec![BasePath::new(
                    0,
                    mem_wal_uri.clone(),
                    Some("wal".into()),
                    true,
                )],
                None,
            )
            .await
            .unwrap();
        let name_or_path = if name_or_path.is_empty() {
            mem_wal_uri.as_str()
        } else {
            name_or_path
        };
        let result = dataset
            .initialize_mem_wal()
            .storage_base(name_or_path)
            .execute()
            .await;
        if !accepted {
            let error = result.unwrap_err().to_string();
            assert!(error.contains("no registered base"), "{error}");
            return;
        }
        result.unwrap();
        let location = dataset.mem_wal_location().await.unwrap().unwrap();
        assert!(location.base_id().is_some());
        assert_eq!(location.root_uri(), mem_wal_uri);
    }
}
