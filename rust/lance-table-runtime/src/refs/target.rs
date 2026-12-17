// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::{BranchIdentifier, Error, Ref, Refs, Result, TagContents, standardize_branch};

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
