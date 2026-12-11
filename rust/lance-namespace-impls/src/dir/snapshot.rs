// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance::dataset::Dataset;
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::refs::{
    BRANCH_DIR, BranchIdentifier, BranchLocation, Refs, TagContents, tag_name_from_selector,
};
use lance::session::Session;
use lance_core::{Error, Result};
use lance_namespace::error::NamespaceError;
use lance_namespace::models::{DescribeTableRequest, DescribeTableResponse};
use lance_namespace::schema::arrow_schema_to_json;
use object_store::path::Path;
use std::{collections::HashMap, sync::Arc};

use super::{DirectoryNamespace, manifest};

enum SnapshotSelection<'a> {
    Version,
    TaggedVersion,
    Branch {
        name: &'a str,
        identifier: &'a BranchIdentifier,
    },
}

/// Opens snapshots within the table location resolved by the namespace.
pub(super) struct SnapshotReader<'a> {
    pub(super) table_path: &'a Path,
    pub(super) storage_options: Option<&'a HashMap<String, String>>,
    pub(super) session: Option<&'a Arc<Session>>,
}

impl SnapshotReader<'_> {
    pub(super) async fn describe(
        &self,
        request: &DescribeTableRequest,
        table_name: &str,
        table_uri: &str,
        is_only_declared: Option<bool>,
    ) -> Result<DescribeTableResponse> {
        let load_detailed_metadata = request.load_detailed_metadata.unwrap_or(false);
        if let Some(tag) = request.tag.as_deref()
            && (request.branch.is_some() || request.version.is_some())
        {
            return Err(NamespaceError::InvalidInput {
                message: format!("Tag '{tag}' cannot be combined with a version or branch"),
            }
            .into());
        }
        let branch = DirectoryNamespace::normalized_branch(request.branch.as_deref())?;
        let version = request
            .version
            .map(|version| {
                u64::try_from(version).map_err(|_| NamespaceError::InvalidInput {
                    message: format!("Table version must be non-negative, got {version}"),
                })
            })
            .transpose()?;
        if load_detailed_metadata && is_only_declared == Some(true) {
            if let Some(tag) = request.tag.as_deref() {
                tag_name_from_selector(tag)
                    .map_err(|err| DirectoryNamespace::map_tag_error(err, tag, table_uri))?;
                return Err(NamespaceError::TableTagNotFound {
                    message: format!("Tag '{tag}' does not exist on declared table '{table_name}'"),
                }
                .into());
            }
            if let Some(branch) = branch {
                return Err(NamespaceError::TableBranchNotFound {
                    message: format!(
                        "Branch '{branch}' does not exist on declared table '{table_name}'"
                    ),
                }
                .into());
            }
            if let Some(version) = version {
                return Err(NamespaceError::TableVersionNotFound {
                    message: format!(
                        "Version {version} does not exist on declared table '{table_name}'"
                    ),
                }
                .into());
            }
        }
        if !load_detailed_metadata || is_only_declared == Some(true) {
            return Ok(DescribeTableResponse::default());
        }

        let dataset = match (request.tag.as_deref(), branch) {
            // Keep named-reference resolution out of shallow and ordinary version lookups.
            (Some(tag), _) => Box::pin(self.open_tag(table_uri, tag)).await?,
            (None, Some(name)) => {
                Box::pin(async {
                    let refs = self.table_refs(table_uri).await?;
                    self.open_branch(table_uri, &refs, name, version).await
                })
                .await?
            }
            (None, None) => {
                let dataset = self
                    .open_version(table_uri, version, SnapshotSelection::Version)
                    .await?;
                if request.branch.is_some() && dataset.manifest().branch.is_some() {
                    return Err(NamespaceError::Unsupported {
                        message: format!("The main branch is outside the table '{table_uri}'"),
                    }
                    .into());
                }
                dataset
            }
        };
        let version_info = dataset.version();
        let wire_version =
            i64::try_from(version_info.version).map_err(|_| NamespaceError::Unsupported {
                message: format!(
                    "Version {} exceeds the signed 64-bit namespace version range",
                    version_info.version
                ),
            })?;
        let lance_schema = dataset.schema();
        let arrow_schema: arrow_schema::Schema = lance_schema.into();
        let json_schema = arrow_schema_to_json(&arrow_schema)?;
        Ok(DescribeTableResponse {
            version: Some(wire_version),
            schema: Some(Box::new(json_schema)),
            metadata: Some(version_info.metadata.into_iter().collect()),
            ..Default::default()
        })
    }

    async fn open_version(
        &self,
        table_uri: &str,
        version: Option<u64>,
        selection: SnapshotSelection<'_>,
    ) -> Result<Dataset> {
        let mut builder = self.configured_builder(table_uri);
        if let Some(session) = self.session
            && (!matches!(selection, SnapshotSelection::Version)
                || self
                    .table_path
                    .parts()
                    .any(|part| part.as_ref() == BRANCH_DIR))
        {
            // An ordinary table and a branch can successively occupy the same
            // path below a tree directory. Main tags and legacy branch refs
            // also have no generation UUID to distinguish earlier occupants.
            let generation = match selection {
                SnapshotSelection::Branch { identifier, .. } => identifier
                    .version_mapping
                    .last()
                    .filter(|(version, _)| *version > 0)
                    .map(|(_, uuid)| uuid.as_str()),
                SnapshotSelection::Version | SnapshotSelection::TaggedVersion => None,
            };
            builder = builder.with_session(session.with_cache_identity(generation).into());
        }
        let builder = match (selection, version) {
            // The namespace selected the table root. Keep that binding while
            // resolving the branch, including when main's latest version is unreadable.
            (SnapshotSelection::Branch { name, .. }, version) => builder.with_branch(name, version),
            (_, Some(version)) => builder.with_version(version),
            (_, None) => builder,
        };
        builder.load().await.map_err(|err| {
            let message =
                format!("Failed to open table '{table_uri}' with version {version:?}: {err}");
            Self::describe_version_error(err, message)
        })
    }

    async fn table_refs(&self, table_uri: &str) -> Result<Refs> {
        let (store, path, handler) = self
            .configured_builder(table_uri)
            .build_object_store()
            .await?;
        let root = BranchLocation {
            uri: table_uri.to_owned(),
            path,
            branch: None,
        };
        Ok(Refs::new(store, handler, root))
    }

    async fn open_tag(&self, table_uri: &str, tag: &str) -> Result<Dataset> {
        let refs = self.table_refs(table_uri).await?;
        let tag_error = |err| match err {
            Error::IO { .. } => DirectoryNamespace::classify_storage_error(err),
            _ => DirectoryNamespace::map_tag_error(err, tag, table_uri),
        };
        // The namespace can prune and republish a version within a live branch.
        // Confirm the tag through the opened snapshot's owner after reading the manifest.
        let confirm_target = async |snapshot: &Dataset, target: &TagContents| {
            let current = snapshot.tags().get(tag).await.map_err(tag_error)?;
            if current.branch != target.branch
                || current.version != target.version
                || current.created_at != target.created_at
                || current.updated_at != target.updated_at
            {
                return Err(Error::from(NamespaceError::ConcurrentModification {
                    message: format!("Tag '{tag}' changed while describing '{table_uri}'"),
                }));
            }
            Ok(())
        };
        // A catalog entry may name a physical branch prefix. The resolved
        // location bounds ref lookup even when the branch has an owning table.
        let target = refs.tags().get(tag).await.map_err(tag_error)?;
        if let Some(branch) = DirectoryNamespace::normalized_branch(target.branch.as_deref())? {
            let snapshot = self
                .open_branch(table_uri, &refs, branch, Some(target.version))
                .await?;
            confirm_target(&snapshot, &target).await?;
            return Ok(snapshot);
        }
        let snapshot = self
            .open_version(
                table_uri,
                Some(target.version),
                SnapshotSelection::TaggedVersion,
            )
            .await?;
        if snapshot.manifest().branch.is_some() {
            return Err(NamespaceError::Unsupported {
                message: format!("Tag '{tag}' refers to main outside the table '{table_uri}'"),
            }
            .into());
        }
        // Restoring a table can bring back the original tag, including its timestamp.
        // Compare the manifests on both sides of the confirming tag read.
        confirm_target(&snapshot, &target).await?;
        let current = self
            .open_version(
                table_uri,
                Some(target.version),
                SnapshotSelection::TaggedVersion,
            )
            .await?;
        if current.manifest() != snapshot.manifest() {
            return Err(NamespaceError::ConcurrentModification {
                message: format!(
                    "Tagged manifest changed while describing '{tag}' at '{table_uri}'"
                ),
            }
            .into());
        }
        Ok(snapshot)
    }

    /// Bind the cache to the branch generation before loading the snapshot.
    async fn open_branch(
        &self,
        table_uri: &str,
        refs: &Refs,
        branch: &str,
        version: Option<u64>,
    ) -> Result<Dataset> {
        let map_error = |err| Self::describe_branch_error(err, branch, table_uri);
        let expected = refs
            .branches()
            .get_identifier(Some(branch))
            .await
            .map_err(map_error)?;
        let dataset = self
            .open_version(
                table_uri,
                version,
                SnapshotSelection::Branch {
                    name: branch,
                    identifier: &expected,
                },
            )
            .await?;
        let actual = dataset.branch_identifier().await.map_err(map_error)?;
        if actual != expected {
            return Err(NamespaceError::ConcurrentModification {
                message: format!("Branch '{branch}' changed while describing '{table_uri}'"),
            }
            .into());
        }
        Ok(dataset)
    }

    fn describe_branch_error(err: Error, branch: &str, uri: &str) -> Error {
        match err {
            Error::IO { .. } => DirectoryNamespace::classify_storage_error(err),
            _ => DirectoryNamespace::map_branch_error(err, branch, uri),
        }
    }

    fn describe_version_error(err: Error, message: String) -> Error {
        match err.find_root() {
            Error::RefNotFound { .. } => NamespaceError::TableBranchNotFound { message }.into(),
            Error::VersionNotFound { .. } | Error::DatasetNotFound { .. } => {
                NamespaceError::TableVersionNotFound { message }.into()
            }
            Error::NotSupported { .. } => NamespaceError::Unsupported { message }.into(),
            Error::InvalidInput { .. } => NamespaceError::InvalidInput { message }.into(),
            _ if manifest::ManifestNamespace::is_not_found_load_error(&err) => {
                NamespaceError::TableVersionNotFound { message }.into()
            }
            _ => DirectoryNamespace::classify_storage_error(err),
        }
    }

    pub(super) fn configured_builder(&self, table_uri: &str) -> DatasetBuilder {
        let mut builder = DatasetBuilder::from_uri(table_uri);
        if let Some(opts) = self.storage_options {
            builder = builder.with_storage_options(opts.clone());
        }
        if let Some(sess) = self.session {
            builder = builder.with_session(sess.clone());
        }
        builder
    }
}
