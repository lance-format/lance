// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;

use chrono::Utc;
use lance_table::format::is_detached_version;
use lance_table::io::manifest::read_manifest_with_size;

use super::{
    BranchIdentifier, Error, Ref, Refs, Result, TagContents, TagSnapshot, standardize_branch,
};
use crate::TableView;
use crate::commit::same_read_snapshot;

impl TagSnapshot {
    /// Publish a checked-out version and replace the entire metadata map in
    /// one conditional tag write. An empty map clears existing metadata.
    ///
    /// Validate the target before calling this method. Keep that checkout
    /// unchanged and coordinate history cleanup separately. This verifies the
    /// committed manifest on the observing store and the target branch generation.
    /// A changed tag or replaced target returns [Error::RefConflict]. After an
    /// uncertain write, read the tag again before deciding whether to retry.
    ///
    /// ```
    /// # use lance_table_runtime::Table;
    /// # async fn promote(table: &Table) -> lance_core::Result<()> {
    /// let release = table.tags().observe("release").await?;
    /// let target = table.checkout_version(("candidate", 2)).await?;
    /// // Validate this checkout before publishing the result.
    /// release.publish(&target, [("qa".into(), "passed".into())].into()).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn publish<'a>(
        self,
        target: impl Into<TableView<'a>>,
        metadata: HashMap<String, String>,
    ) -> Result<()> {
        let target = target.into();
        let manifest_size = self.refs.verify_publication_snapshot(target).await?;
        let contents = TagContents {
            branch: target.manifest.branch.clone(),
            version: target.manifest.version,
            manifest_size,
            created_at: self.contents.created_at,
            updated_at: Some(Utc::now()),
            metadata,
        };
        self.refs
            .tags()
            .publish(
                &self.name,
                &contents,
                Some(target.state.branch_identifier.as_ref().clone()),
                self.update,
            )
            .await
    }
}

impl Refs {
    pub(super) async fn verify_publication_snapshot(&self, target: TableView<'_>) -> Result<usize> {
        let manifest = target.manifest();
        let store = &self.object_store;
        if !self.base_location.same_root(&target.refs.base_location)?
            || store.store_prefix != target.state.object_store.store_prefix
        {
            return Err(Error::invalid_input(
                "publication target belongs to a different table",
            ));
        }
        if target.state.is_manifest_view()
            || !target.state.is_same_manifest(manifest)
            || is_detached_version(manifest.version)
        {
            return Err(Error::invalid_input(
                "publication target must be a committed table version",
            ));
        }
        if !self.commit_handler.is_manifest_write_once()
            || self.commit_handler.version_tag_resolver().is_some()
            || !target.state.commit_handler.is_manifest_write_once()
            || target.state.commit_handler.version_tag_resolver().is_some()
            || manifest.timestamp_nanos == 0
            || manifest.transaction_file.is_none()
        {
            return Err(Error::not_supported(
                "publication needs a native write-once manifest with a transaction and timestamp",
            ));
        }

        // Never resolve latest or trust a cached manifest for a reused path.
        // The branch intent will check the *opened* identifier at the write.
        let branch = manifest.branch.as_deref();
        if let Some(name) = branch {
            super::check_valid_branch(name)?;
        }
        let location = self.base_location.find_branch(branch)?;
        let changed = || Error::RefConflict {
            message: format!(
                "publication target {} changed",
                Ref::Version(manifest.branch.clone(), Some(manifest.version))
            ),
        };
        let missing = |error: Error| {
            if error.is_not_found() {
                changed()
            } else {
                error
            }
        };
        let current = self
            .commit_handler
            .resolve_version_location(&location.path, manifest.version, &store.inner)
            .await
            .map_err(missing)?;
        if current.path != target.manifest_location().path || current.version != manifest.version {
            return Err(changed());
        }
        let (stored, size) = read_manifest_with_size(store, &current.path, current.size)
            .await
            .map_err(missing)?;
        if !same_read_snapshot(manifest, &stored) {
            return Err(changed());
        }
        Ok(size as usize)
    }
}

/// Keep the selector until its branch generation has been established.
/// A reservation may have to wait for other writers after reading a tag.
pub(super) struct Target {
    pub branch: Option<String>,
    pub version: Option<u64>,
    tag: Option<(String, TagContents)>,
}

pub(super) struct Snapshot {
    pub branch: Option<String>,
    pub identifier: BranchIdentifier,
    pub version: u64,
    pub manifest_size: usize,
}

impl Refs {
    pub(super) async fn target(&self, reference: Ref) -> Result<Target> {
        let (branch, version, tag) = match reference {
            Ref::Version(branch, version) => (branch, version, None),
            Ref::VersionNumber(version) => (self.base_location.branch.clone(), Some(version), None),
            Ref::Tag(name) => {
                let contents = self.tags().get(&name).await?;
                (
                    contents.branch.clone(),
                    Some(contents.version),
                    Some((name, contents)),
                )
            }
        };
        Ok(Target {
            branch: branch.as_deref().and_then(standardize_branch),
            version,
            tag,
        })
    }

    pub(super) async fn resolve_target(&self, target: Target) -> Result<Snapshot> {
        let Target {
            branch,
            version,
            tag,
        } = target;
        let identifier = self.branches().get_identifier(branch.as_deref()).await?;
        if let Some(name) = &branch
            && branch == self.base_location.branch
            && let Some(opened) = &self.opened
            && opened.as_ref() != &identifier
        {
            return Err(Error::RefNotFound {
                message: format!("branch {name} was deleted and recreated"),
            });
        }
        if let Some((name, contents)) = tag
            && branch.is_some()
        {
            self.tags().confirm_checkout(&name, &contents).await?;
        }
        let location = self.base_location.find_branch(branch.as_deref())?;
        let manifest = if let Some(version) = version {
            self.commit_handler
                .resolve_version_location(&location.path, version, &self.object_store.inner)
                .await?
        } else {
            self.commit_handler
                .resolve_latest_location(&location.path, &self.object_store)
                .await?
        };
        if !self.object_store.exists(&manifest.path).await? {
            return Err(Error::VersionNotFound {
                message: format!("version {} does not exist", Ref::Version(branch, version)),
            });
        }
        let manifest_size = match manifest.size {
            Some(size) => size as usize,
            None => self.object_store.size(&manifest.path).await? as usize,
        };
        Ok(Snapshot {
            branch,
            identifier,
            version: manifest.version,
            manifest_size,
        })
    }
}
