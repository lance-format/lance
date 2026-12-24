// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Which physical payload keys a table's managed blob references resolve to.

use std::{
    collections::{BTreeSet, HashMap},
    sync::Arc,
};

use lance_core::{Error, Result};
use lance_io::storage::{Path, Storage, StorageRegistry};

use super::locate::join_base_and_relative_path;
use super::managed::is_local_scheme;
use crate::TableView;

/// Compare physical keys using the adapter that reads or lists this path.
pub async fn payload_key(store: &Storage, path: &Path) -> Result<Option<String>> {
    if is_local_scheme(store.scheme()) {
        return Ok(store
            .canonicalize_local_path(path)
            .await?
            .and_then(|p| p.into_os_string().into_string().ok()));
    }
    Ok(Some(store.object_key(path).into_owned()))
}

/// Where a managed blob base sits relative to the dataset being cleaned.
#[derive(Clone)]
enum BaseResolution {
    Resolved(Arc<Storage>, Path),
    /// Opened store is not the dataset being cleaned.
    Foreign,
    /// The base did not open.
    Unresolved,
}

/// Physical payload keys this cleanup owner may still reference.
/// A missing key means local identity could not be established.
///
/// Retained snapshots can protect a path through lineage when a base is
/// unavailable. Expired snapshots only verify paths on the owner's store
/// under their resolved root.
pub async fn managed_paths(
    table: TableView<'_>,
    owner: TableView<'_>,
    owner_base_ids: &BTreeSet<Option<u32>>,
    references: &HashMap<(Option<u32>, String), u64>,
    retained: bool,
) -> Result<Vec<(Option<String>, Path, u64)>> {
    let local_root = tokio::sync::OnceCell::new();
    let retained_key = async |store: &Storage, path: &Path| match store
        .resolve_local_reference(path)
        .await
    {
        Ok(key) => key.and_then(|p| p.into_os_string().into_string().ok()),
        Err(error) => {
            tracing::warn!(target: "lance::dataset::blob::managed", %path, %error, "Cannot resolve retained local blob reference");
            None
        }
    };
    let base = &owner.state().base;
    let owner_store = &owner.state().storage;
    // OpenDAL trims whitespace at the end of a key, so append the directory
    // before normalizing to preserve trailing spaces in the table name.
    let directories = [base.clone().join("_blobs"), base.clone().join("data")];
    let prefixes = directories
        .each_ref()
        .map(|dir| owner_store.object_key(dir));
    let in_scope = |key: &str| {
        prefixes.iter().any(|prefix| {
            key.strip_prefix(prefix.as_ref())
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
        })
    };
    let mut paths = Vec::with_capacity(references.len());
    let mut resolution_by_base = HashMap::new();
    let primary = primary_root(table, owner, retained);
    for (&(base_id, ref uri), &size) in references {
        let root = match base_id {
            Some(id) => {
                registered_root(
                    table,
                    owner,
                    id,
                    owner_base_ids,
                    retained,
                    &mut resolution_by_base,
                )
                .await?
            }
            None => primary.clone(),
        };
        match &root {
            BaseResolution::Resolved(store, root) => {
                let path = join_base_and_relative_path(root, uri)?;
                if !is_local_scheme(store.scheme()) {
                    // Each adapter decodes its own base and relative path.
                    let key = store.object_key(&path);
                    if in_scope(&key) {
                        paths.push((Some(key.into_owned()), path, size));
                        continue;
                    }
                } else if retained {
                    // A directory link below an unrelated local base can enter the
                    // owner's payload tree. Resolve it before rejecting the prefix.
                    let key = retained_key(store, &path).await;
                    let physical_base = local_root
                        .get_or_try_init(|| owner_store.canonicalize_local_path(base))
                        .await?;
                    match (physical_base, key) {
                        (Some(root), Some(key)) => {
                            let physical = std::path::Path::new(&key);
                            if physical.starts_with(root.join("_blobs"))
                                || physical.starts_with(root.join("data"))
                            {
                                paths.push((Some(key), path, size));
                                continue;
                            }
                        }
                        _ => {
                            paths.push((None, path, size));
                            continue;
                        }
                    }
                } else if in_scope(path.as_ref()) {
                    paths.push((payload_key(store, &path).await?, path, size));
                    continue;
                }
            }
            BaseResolution::Foreign => continue,
            BaseResolution::Unresolved => {}
        }
        if retained && owner_base_ids.contains(&base_id) {
            let path = join_base_and_relative_path(base, uri)?;
            if in_scope(&owner_store.object_key(&path)) {
                let key = if is_local_scheme(owner_store.scheme()) {
                    retained_key(owner_store, &path).await
                } else {
                    payload_key(owner_store, &path).await?
                };
                paths.push((key, path, size));
            }
        }
    }
    Ok(paths)
}

// Store prefixes can omit the endpoint. A possible match is sufficient to
// protect a live path, but only the same opened store proves prior ownership.
fn matches_store(
    registry: &StorageRegistry,
    owner: &Storage,
    store: &Storage,
    retained: bool,
) -> bool {
    owner.same_backend(store)
        || (retained && may_be_same_store(registry, owner, store.scheme(), &store.store_prefix))
}

fn primary_root(table: TableView<'_>, owner: TableView<'_>, retained: bool) -> BaseResolution {
    let registry = table.session().store_registry();
    if matches_store(
        registry.as_ref(),
        &owner.state().storage,
        &table.state().storage,
        retained,
    ) {
        BaseResolution::Resolved(table.state().storage.clone(), table.state().base.clone())
    } else {
        BaseResolution::Foreign
    }
}

async fn registered_root(
    table: TableView<'_>,
    owner: TableView<'_>,
    base_id: u32,
    owner_base_ids: &BTreeSet<Option<u32>>,
    retained: bool,
    resolution_by_base: &mut HashMap<u32, BaseResolution>,
) -> Result<BaseResolution> {
    if let Some(root) = resolution_by_base.get(&base_id) {
        return Ok(root.clone());
    }
    let registry = table.session().store_registry();
    let root = match table.storage(Some(base_id)).await {
        Ok(base_store) => {
            if !matches_store(
                registry.as_ref(),
                &owner.state().storage,
                &base_store,
                retained,
            ) {
                BaseResolution::Foreign
            } else {
                let root = table
                    .manifest()
                    .base_paths
                    .get(&base_id)
                    .ok_or_else(|| {
                        Error::invalid_input(format!(
                            "Managed blob references unknown base_id {base_id}"
                        ))
                    })?
                    .extract_path(registry)?;
                BaseResolution::Resolved(base_store, root)
            }
        }
        // An inherited base may be unavailable here. Fall back to lineage.
        Err(_) if owner_base_ids.contains(&Some(base_id)) => BaseResolution::Unresolved,
        Err(error) => return Err(error),
    };
    resolution_by_base.insert(base_id, root.clone());
    Ok(root)
}

/// Whether `owner` may be the store named by `scheme` and `prefix`.
///
/// `prefix` comes from the opened store and includes an Azure account.
/// An unknown provider or a prefix that is not `scheme$location` matches.
pub fn may_be_same_store(
    registry: &StorageRegistry,
    owner: &Storage,
    scheme: &str,
    prefix: &str,
) -> bool {
    if owner.store_prefix == prefix {
        return true;
    }
    let local = |scheme: &str| {
        matches!(
            scheme,
            "file" | "file-object-store" | "file+uring" | "file+direct"
        )
    };
    if local(owner.scheme()) && local(scheme) {
        return true;
    }
    if local(owner.scheme()) || local(scheme) {
        return false;
    }
    let Some(owner_provider) = registry.get_provider(owner.scheme()) else {
        return true;
    };
    let Some(provider) = registry.get_provider(scheme) else {
        return true;
    };
    if !Arc::ptr_eq(&owner_provider, &provider) {
        return false;
    }
    match (
        prefix_location(&owner.store_prefix, owner.scheme()),
        prefix_location(prefix, scheme),
    ) {
        (Some(owner_location), Some(location)) => owner_location == location,
        _ => true,
    }
}

fn prefix_location<'a>(prefix: &'a str, scheme: &str) -> Option<&'a str> {
    prefix.strip_prefix(scheme)?.strip_prefix('$')
}

#[cfg(test)]
mod tests {
    use lance_io::storage::StorageParams;
    use lance_io::storage::storage_options::StorageOptionsAccessor;

    use super::*;

    async fn opened_store(uri: &str, options: &[(&str, &str)]) -> Arc<Storage> {
        let options = options
            .iter()
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .collect();
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                options,
            ))),
            ..Default::default()
        };
        Storage::from_uri_and_params(Arc::new(StorageRegistry::default()), uri, &params)
            .await
            .unwrap()
            .0
    }

    #[tokio::test]
    async fn local_scheme_alias_names_one_store() {
        let registry = StorageRegistry::default();
        let owner = opened_store("file:///tmp/orders", &[]).await;
        let base = opened_store("file-object-store:///tmp/orders/_blobs", &[]).await;
        assert!(super::may_be_same_store(
            &registry,
            &owner,
            base.scheme(),
            &base.store_prefix
        ));
    }

    #[cfg(feature = "aws")]
    #[tokio::test]
    async fn distinct_buckets_are_different_stores() {
        let registry = StorageRegistry::default();
        let options = [
            ("region", "us-east-1"),
            ("aws_access_key_id", "test"),
            ("aws_secret_access_key", "test"),
        ];
        let owner = opened_store("s3://bucket-a/orders", &options).await;
        let same_bucket = opened_store("s3://bucket-a/orders/_blobs", &options).await;
        let other_bucket = opened_store("s3://bucket-b/orders/_blobs", &options).await;
        let dynamo_alias = opened_store("s3+ddb://bucket-a/orders/_blobs", &options).await;
        assert!(super::may_be_same_store(
            &registry,
            &owner,
            same_bucket.scheme(),
            &same_bucket.store_prefix
        ));
        assert!(!super::may_be_same_store(
            &registry,
            &owner,
            other_bucket.scheme(),
            &other_bucket.store_prefix
        ));
        assert!(super::may_be_same_store(
            &registry,
            &owner,
            dynamo_alias.scheme(),
            &dynamo_alias.store_prefix
        ));
    }

    #[cfg(feature = "azure")]
    #[tokio::test]
    async fn azure_account_comes_from_storage_options() {
        let registry = StorageRegistry::default();
        let owner = opened_store("az://container/orders", &[("account_name", "account-a")]).await;
        let same_account = opened_store(
            "az://container/orders/_blobs",
            &[("account_name", "account-a")],
        )
        .await;
        let other_account = opened_store(
            "az://container/orders/_blobs",
            &[("account_name", "account-b")],
        )
        .await;
        let scheme_alias = opened_store(
            "abfss://container/orders/_blobs",
            &[("account_name", "account-a")],
        )
        .await;
        assert_eq!(owner.store_prefix, "az$container@account-a");
        assert_eq!(same_account.store_prefix, "az$container@account-a");
        assert_eq!(other_account.store_prefix, "az$container@account-b");
        assert!(super::may_be_same_store(
            &registry,
            &owner,
            same_account.scheme(),
            &same_account.store_prefix
        ));
        assert!(!super::may_be_same_store(
            &registry,
            &owner,
            other_account.scheme(),
            &other_account.store_prefix
        ));
        assert!(super::may_be_same_store(
            &registry,
            &owner,
            scheme_alias.scheme(),
            &scheme_alias.store_prefix
        ));
    }
}
