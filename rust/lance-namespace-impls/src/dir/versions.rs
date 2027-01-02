// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{HashMap, HashSet};

use futures::stream::{self, BoxStream, StreamExt, TryStreamExt};
use lance_core::Result;
use lance_core::utils::parse::str_is_truthy;
use lance_io::storage::{
    Error as StorageError, ListOptions, ObjectMeta, Path, PutMode, PutOptions,
    Result as StorageResult,
};
use lance_namespace::error::NamespaceError;
use lance_namespace::models::{
    CreateTableVersionResponse, ListTableVersionsResponse, TableVersion,
};
use lance_table::format::{STAGED_VERSION, is_detached_version};
use lance_table::io::commit::{ManifestNamingScheme, VERSIONS_DIR};

use super::DirectoryNamespace;

fn table_version(version: u64, meta: ObjectMeta) -> TableVersion {
    TableVersion {
        version: version as i64,
        manifest_path: meta.location.to_string(),
        manifest_size: Some(meta.size as i64),
        e_tag: meta.e_tag,
        timestamp_millis: Some(meta.last_modified.timestamp_millis()),
        metadata: None,
    }
}

/// Reject duplicate logical versions in an ordered page, including its lookahead.
fn validate_version_page(versions: &[TableVersion]) -> Result<()> {
    if let Some(pair) = versions
        .windows(2)
        .find(|pair| pair[0].version == pair[1].version)
    {
        return Err(NamespaceError::Internal {
            message: format!(
                "Multiple manifests for version {}: '{}' and '{}'",
                pair[0].version, pair[0].manifest_path, pair[1].manifest_path
            ),
        }
        .into());
    }
    Ok(())
}

/// Inputs for resolving an already-published `create_table_version` target.
pub(super) struct ExistingTableVersionResolve<'a> {
    pub(super) staging_path: &'a Path,
    pub(super) final_path: &'a Path,
    pub(super) version: u64,
    pub(super) table_uri: &'a str,
    pub(super) final_meta: &'a ObjectMeta,
    pub(super) request_manifest_size: Option<i64>,
}

/// Describes the version ranges to delete for a single table.
/// Used by `batch_delete_table_versions` and `delete_physical_version_files`.
pub(super) struct TableDeleteEntry {
    pub(super) table_id: Option<Vec<String>>,
    pub(super) ranges: Vec<(i64, i64)>,
}

impl DirectoryNamespace {
    /// Recursive listings also contain staging files, backups and nested manifests.
    pub(super) fn committed_manifest(
        table_path: &Path,
        location: &Path,
    ) -> Option<(ManifestNamingScheme, u64)> {
        let filename = location.filename()?;
        let scheme = ManifestNamingScheme::detect_scheme(filename)?;
        let version = scheme.parse_version(filename)?;
        (scheme.manifest_path(table_path, version) == *location).then_some((scheme, version))
    }

    /// Build a successful `CreateTableVersionResponse` from an existing final manifest.
    pub(super) fn create_table_version_response(
        version: u64,
        final_path: &Path,
        final_meta: &ObjectMeta,
    ) -> CreateTableVersionResponse {
        CreateTableVersionResponse {
            transaction_id: None,
            version: Some(Box::new(TableVersion {
                version: version as i64,
                manifest_path: final_path.to_string(),
                manifest_size: Some(final_meta.size as i64),
                e_tag: final_meta.e_tag.clone(),
                timestamp_millis: None,
                metadata: None,
            })),
            ..Default::default()
        }
    }

    /// Whether the staging blob matches the already-published version blob.
    ///
    /// Used for idempotent retries of `create_table_version`. Object-store
    /// `e_tag` is opaque metadata (not a validated content hash) and may also
    /// change across Create/rename materialize, so it is never used for
    /// identity. Size mismatch is a cheap negative check; byte equality is the
    /// durable success condition.
    async fn staging_matches_final_manifest(
        &self,
        staging_path: &Path,
        final_path: &Path,
        final_meta: &ObjectMeta,
        request_manifest_size: Option<i64>,
    ) -> Result<bool> {
        if let Some(size) = request_manifest_size
            && size != final_meta.size as i64
        {
            return Ok(false);
        }

        let staging_bytes = match self.storage.read_object(staging_path).await {
            Ok(r) => r.bytes().await.map_err(|e| {
                lance_core::Error::from(NamespaceError::Internal {
                    message: format!(
                        "Failed to read staging manifest at '{}': {}",
                        staging_path, e
                    ),
                })
            })?,
            Err(StorageError::NotFound { .. }) => return Ok(false),
            Err(e) => {
                return Err(lance_core::Error::from(NamespaceError::Internal {
                    message: format!(
                        "Failed to read staging manifest at '{}': {}",
                        staging_path, e
                    ),
                }));
            }
        };

        let final_bytes = self
            .storage
            .read_object(final_path)
            .await
            .map_err(|e| {
                lance_core::Error::from(NamespaceError::Internal {
                    message: format!(
                        "Failed to read existing version manifest at '{}': {}",
                        final_path, e
                    ),
                })
            })?
            .bytes()
            .await
            .map_err(|e| {
                lance_core::Error::from(NamespaceError::Internal {
                    message: format!(
                        "Failed to read existing version manifest bytes at '{}': {}",
                        final_path, e
                    ),
                })
            })?;

        Ok(staging_bytes.as_ref() == final_bytes.as_ref())
    }

    /// Idempotent success or conflict when the target version path already exists.
    pub(super) async fn resolve_existing_table_version(
        &self,
        args: ExistingTableVersionResolve<'_>,
    ) -> Result<CreateTableVersionResponse> {
        if self
            .staging_matches_final_manifest(
                args.staging_path,
                args.final_path,
                args.final_meta,
                args.request_manifest_size,
            )
            .await?
        {
            // Best-effort cleanup of a retry's staging blob.
            if let Err(e) = self.storage.delete(args.staging_path).await {
                log::warn!(
                    "Failed to delete staging manifest at '{}': {:?}",
                    args.staging_path,
                    e
                );
            }
            return Ok(Self::create_table_version_response(
                args.version,
                args.final_path,
                args.final_meta,
            ));
        }

        Err(lance_core::Error::from(
            NamespaceError::ConcurrentModification {
                message: format!(
                    "Version {} already exists for table at '{}' with different content",
                    args.version, args.table_uri
                ),
            },
        ))
    }

    /// Validate before the retry path can accept an existing manifest.
    pub(super) fn version_manifest_path(
        table_path: &Path,
        version: u64,
        naming_scheme: Option<&str>,
    ) -> Result<Path> {
        if version == STAGED_VERSION {
            return Err(NamespaceError::InvalidInput {
                message: format!(
                    "Invalid version -1 (staged sentinel) for table at '{table_path}'"
                ),
            }
            .into());
        }
        let scheme = match naming_scheme {
            Some("V1") => ManifestNamingScheme::V1,
            _ => ManifestNamingScheme::V2,
        };
        Ok(scheme.manifest_path(table_path, version))
    }

    /// Attached versions must advance the head by one. Detached versions require an existing V2 head.
    ///
    /// Empty-chain bootstrap:
    /// - main must start at v1
    /// - a registered branch must start at `BranchContents.parent_version` (the
    ///   shallow-clone fork version, which may be > 1)
    /// - an unregistered branch (create_branch phase-1, ref not written yet)
    ///   accepts the requested version because `parent_version` is not known yet
    pub(super) async fn enforce_create_table_version_cas(
        &self,
        table_path: &Path,
        version: u64,
        table_uri: &str,
        naming_scheme: Option<&str>,
        is_branch: bool,
        branch_parent_version: Option<u64>,
    ) -> Result<()> {
        // Both schemes name detached manifests alike. Allow retries of an
        // existing manifest, but require V2 before publishing a new one.
        if is_detached_version(version) && naming_scheme == Some("V1") {
            return Err(NamespaceError::InvalidInput {
                message: format!(
                    "Detached version {version} requires V2 manifest paths for table at '{table_path}'"
                ),
            }
            .into());
        }
        let latest = self.list_versions_under(table_path, true, Some(1)).await?;
        if is_detached_version(version) {
            let Some(head) = latest.first() else {
                return Err(NamespaceError::ConcurrentModification {
                    message: format!(
                        "Cannot create detached version {version} for table at '{table_uri}' with no attached versions"
                    ),
                }.into());
            };
            let v2 = ManifestNamingScheme::V2.manifest_path(table_path, head.version as u64);
            if head.manifest_path != v2.as_ref() {
                return Err(NamespaceError::InvalidInput {
                    message: format!(
                        "Detached version {version} requires a V2 head for table at '{table_uri}'"
                    ),
                }
                .into());
            }
            return Ok(());
        }
        let expected = match latest.first() {
            Some(v) => (v.version as u64).checked_add(1).ok_or_else(|| {
                lance_core::Error::from(NamespaceError::ConcurrentModification {
                    message: format!(
                        "Version overflow computing next version for table at '{}': \
                             latest version {} cannot advance",
                        table_uri, v.version
                    ),
                })
            })?,
            None => {
                if is_branch {
                    // Prefer BranchContents.parent_version when the ref exists so a
                    // branch forked at v5 cannot bootstrap at an arbitrary version.
                    match branch_parent_version {
                        Some(parent_version) => parent_version,
                        None => version,
                    }
                } else {
                    1
                }
            }
        };
        if version != expected {
            let latest_display = latest
                .first()
                .map(|v| v.version.to_string())
                .unwrap_or_else(|| "none".to_string());
            return Err(lance_core::Error::from(
                NamespaceError::ConcurrentModification {
                    message: format!(
                        "Version CAS failed for table at '{}': requested {}, expected {} (latest {})",
                        table_uri, version, expected, latest_display
                    ),
                },
            ));
        }
        Ok(())
    }

    /// Materialize staging → final with Create semantics only (never overwrite).
    pub(super) async fn materialize_version_manifest_create(
        &self,
        staging_path: &Path,
        final_path: &Path,
        staging_manifest_path: &str,
    ) -> std::result::Result<(), StorageError> {
        match self
            .storage
            .copy_if_not_exists(staging_path, final_path)
            .await
        {
            Ok(()) => Ok(()),
            Err(StorageError::NotSupported { .. }) => {
                let manifest_data = self
                    .storage
                    .read_object(staging_path)
                    .await?
                    .bytes()
                    .await
                    .map_err(|e| StorageError::Generic {
                        store: "DirectoryNamespace",
                        source: Box::new(std::io::Error::other(format!(
                            "Failed to read staging manifest bytes at '{}': {}",
                            staging_manifest_path, e
                        ))),
                    })?;
                self.storage
                    .put_payload_opts(
                        final_path,
                        manifest_data.into(),
                        PutOptions {
                            mode: PutMode::Create,
                            ..Default::default()
                        },
                    )
                    .await
                    .map(|_| ())
            }
            Err(e) => Err(e),
        }
    }

    pub(super) async fn list_table_versions_from_storage(
        &self,
        table_uri: &str,
        descending: bool,
        limit: Option<i32>,
    ) -> Result<Vec<TableVersion>> {
        let table_path = self.storage_path_from_uri(table_uri)?;
        self.list_versions_under(&table_path, descending, limit)
            .await
    }

    /// Resolve an attached or detached version without listing the branch history for each tag.
    pub(super) async fn find_stored_version(
        &self,
        table_uri: &str,
        version: i64,
    ) -> Result<Option<TableVersion>> {
        let table_path = self.storage_path_from_uri(table_uri)?;
        let lookup = async |scheme: ManifestNamingScheme, number: u64| {
            let path = scheme.manifest_path(&table_path, number);
            match self.storage.stat(&path).await {
                Ok(mut meta) => {
                    // HEAD can return a re-encoded location. Keep the request path
                    // that successfully addressed this manifest.
                    meta.location = path;
                    Ok(Some(table_version(number, meta)))
                }
                Err(StorageError::NotFound { .. }) => Ok(None),
                Err(error) => Err(lance_core::Error::from(NamespaceError::Internal {
                    message: format!("Failed to stat manifest {path}: {error}"),
                })),
            }
        };
        if version < -1 {
            return lookup(ManifestNamingScheme::V2, version as u64).await;
        }
        let Ok(number) = u64::try_from(version) else {
            return Ok(None);
        };
        let (v1, v2) = futures::try_join!(
            lookup(ManifestNamingScheme::V1, number),
            lookup(ManifestNamingScheme::V2, number)
        )?;
        match (v1, v2) {
            // A partial path migration may have both names. Preserve the
            // version choice made by an existing reader on this store.
            (Some(_), Some(_)) => Ok(self
                .list_versions_under(&table_path, true, None)
                .await?
                .into_iter()
                .find(|record| record.version == version)),
            (legacy, current) => Ok(current.or(legacy)),
        }
    }

    /// Seek to a dense window of V2 versions on an ordered store. The caller
    /// falls back to numeric selection if cleanup left holes or V1 keys could
    /// contribute to the window (including a duplicate at a page boundary).
    async fn dense_version_window(
        &self,
        table_path: &Path,
        low: u64,
        high: u64,
    ) -> Result<Option<Vec<TableVersion>>> {
        let dir = table_path.clone().join(VERSIONS_DIR);
        let low_digits = low.to_string();
        if low_digits.len() != high.to_string().len() {
            // V1 lexical and numeric order agree only within one digit width.
            return Ok(None);
        }
        let v1_start = dir.clone().join(low_digits);
        let v1_end = ManifestNamingScheme::V1.manifest_path(table_path, high);
        if self
            .storage
            .list_with_options(Some(&dir), ListOptions::default().with_offset(v1_start))
            .try_next()
            .await?
            .is_some_and(|meta| meta.location <= v1_end)
        {
            return Ok(None);
        }

        // A bare number sorts just before the corresponding ".manifest" key.
        // This also works when cleanup has removed either endpoint.
        let start = dir.clone().join(format!("{:020}", u64::MAX - high));
        let end = ManifestNamingScheme::V2.manifest_path(table_path, low);
        let mut objects = self
            .storage
            .list_with_options(Some(&dir), ListOptions::default().with_offset(start));
        let mut versions = Vec::new();
        let mut expected = high;
        while let Some(meta) = objects.try_next().await? {
            if meta.location > end {
                break;
            }
            if let Some((ManifestNamingScheme::V2, version)) =
                Self::committed_manifest(table_path, &meta.location)
            {
                if version != expected {
                    break;
                }
                versions.push(table_version(version, meta));
                if version == low {
                    return Ok(Some(versions));
                }
                expected -= 1;
            }
        }
        Ok(None)
    }

    /// Page by logical version so cleanup or a manifest naming migration does
    /// not invalidate the last version returned to a client.
    pub(super) async fn list_ascending_version_page(
        &self,
        table_uri: &str,
        limit: Option<i32>,
        page_token: Option<&str>,
    ) -> Result<ListTableVersionsResponse> {
        let after = parse_version_page_token(page_token)?;
        let limit = limit.and_then(|n| usize::try_from(n).ok());
        if limit == Some(0) {
            return Ok(ListTableVersionsResponse::default());
        }
        let table_path = self.storage_path_from_uri(table_uri)?;
        let versions_dir = table_path.clone().join(VERSIONS_DIR);
        // Only use seeks on ordered backends with native offset support. Some
        // stores implement list_with_offset by streaming from the beginning.
        if self.storage.list_is_lexically_ordered
            && matches!(self.storage.scheme(), "s3" | "s3+ddb")
            && let (Some(after), Some(limit)) = (after, limit)
            && let Some(high) = after.checked_add(limit as i64 + 1)
            && let Some(mut versions) = self
                .dense_version_window(&table_path, after as u64 + 1, high as u64)
                .await
                .map_err(|err| NamespaceError::Internal {
                    message: format!("Failed to list manifest files under '{versions_dir}': {err}"),
                })?
        {
            versions.reverse();
            versions.truncate(limit);
            return Ok(ListTableVersionsResponse {
                page_token: versions.last().map(|v| v.version.to_string()),
                versions,
                ..Default::default()
            });
        }
        let mut manifests = self.storage.list(Some(&versions_dir));
        let mut versions = Vec::new();
        let keep = limit.map(|n| n + 1);
        while let Some(meta) =
            manifests
                .try_next()
                .await
                .map_err(|err| NamespaceError::Internal {
                    message: format!("Failed to list manifest files under '{versions_dir}': {err}"),
                })?
        {
            let Some((_, version)) = Self::committed_manifest(&table_path, &meta.location) else {
                continue;
            };
            if after.is_some_and(|after| version <= after as u64) {
                continue;
            }
            versions.push(table_version(version, meta));
            if let Some(keep) = keep
                && versions.len() >= keep.saturating_mul(2)
            {
                // Compact in batches. Storage order need not match numeric order,
                // even on a lexically ordered store with mixed manifest layouts.
                versions.select_nth_unstable_by_key(keep, |v| v.version);
                versions.truncate(keep);
            }
        }
        versions.sort_unstable_by_key(|v| v.version);
        if let Some(keep) = keep {
            versions.truncate(keep);
        }
        validate_version_page(&versions)?;
        let page_token = if let Some(limit) = limit
            && versions.len() > limit
        {
            versions.truncate(limit);
            versions.last().map(|last| last.version.to_string())
        } else {
            None
        };
        Ok(ListTableVersionsResponse {
            versions,
            page_token,
            ..Default::default()
        })
    }

    /// Newest-first counterpart of [`Self::list_ascending_version_page`]. The
    /// token is the last (oldest) version returned, and the next page holds
    /// the versions below it. Ordered V2 stores keep the early stop, so the
    /// `get_latest_version` hot path still reads only `limit + 1` manifests.
    pub(super) async fn list_descending_version_page(
        &self,
        table_uri: &str,
        limit: Option<i32>,
        page_token: Option<&str>,
    ) -> Result<ListTableVersionsResponse> {
        let before = parse_version_page_token(page_token)?;
        let limit = limit.and_then(|n| usize::try_from(n).ok());
        if limit == Some(0) {
            return Ok(ListTableVersionsResponse::default());
        }
        let table_path = self.storage_path_from_uri(table_uri)?;
        // Only use seeks on ordered backends with native offset support. Some
        // stores implement list_with_offset by streaming from the beginning.
        if self.storage.list_is_lexically_ordered
            && matches!(self.storage.scheme(), "s3" | "s3+ddb")
            && let (Some(before), Some(limit)) = (before, limit)
            && let Ok(limit_i64) = i64::try_from(limit)
            && let Some(high) = before.checked_sub(1)
            && let Some(low) = high.checked_sub(limit_i64)
            && low >= 1
            && let Some(mut versions) = self
                .dense_version_window(&table_path, low as u64, high as u64)
                .await
                .map_err(|err| {
                    let versions_dir = table_path.clone().join(VERSIONS_DIR);
                    NamespaceError::Internal {
                        message: format!(
                            "Failed to list manifest files under '{versions_dir}': {err}"
                        ),
                    }
                })?
        {
            versions.truncate(limit);
            return Ok(ListTableVersionsResponse {
                page_token: versions.last().map(|v| v.version.to_string()),
                versions,
                ..Default::default()
            });
        }
        // One extra row tells whether another page follows.
        let mut versions = self
            .list_versions_below(
                &table_path,
                true,
                limit.map(|n| n.saturating_add(1)),
                before.map(|v| v as u64),
            )
            .await?;
        validate_version_page(&versions)?;
        let page_token = if let Some(limit) = limit
            && versions.len() > limit
        {
            versions.truncate(limit);
            versions.last().map(|last| last.version.to_string())
        } else {
            None
        };
        Ok(ListTableVersionsResponse {
            versions,
            page_token,
            ..Default::default()
        })
    }

    /// List committed manifest versions under `table_path/_versions/`.
    /// `table_path` must be an object-store `Path`; converting a URI to a path
    /// can miss manifests on Windows.
    pub(super) async fn list_versions_under(
        &self,
        table_path: &Path,
        descending: bool,
        limit: Option<i32>,
    ) -> Result<Vec<TableVersion>> {
        let limit = limit.and_then(|limit| usize::try_from(limit).ok());
        self.list_versions_below(table_path, descending, limit, None)
            .await
    }

    /// [`Self::list_versions_under`], keeping only versions below `before`.
    pub(super) async fn list_versions_below(
        &self,
        table_path: &Path,
        descending: bool,
        limit: Option<usize>,
        before: Option<u64>,
    ) -> Result<Vec<TableVersion>> {
        if limit == Some(0) {
            return Ok(Vec::new());
        }
        let versions_dir = table_path.clone().join(VERSIONS_DIR);
        let mut stream = self
            .storage
            .list(Some(&versions_dir))
            .try_filter_map(|meta| {
                let manifest = Self::committed_manifest(table_path, &meta.location)
                    .map(|(scheme, version)| (scheme, table_version(version, meta)));
                std::future::ready(Ok(manifest))
            });
        let list_err = |e: StorageError| {
            lance_core::Error::from(NamespaceError::Internal {
                message: format!(
                    "Failed to list manifest files under '{}': {}",
                    versions_dir, e
                ),
            })
        };

        let Some((scheme, first)) = stream.try_next().await.map_err(list_err)? else {
            return Ok(Vec::new());
        };
        // Bounded after the scheme is read: the order check below depends on
        // the first manifest listed, not the first one kept.
        let in_range = |v: &TableVersion| before.is_none_or(|before| (v.version as u64) < before);
        let mut table_versions = Vec::new();
        if in_range(&first) {
            table_versions.push(first);
        }

        // Only V2 names may be trusted to match stream order: V2 filenames
        // invert and zero-pad the version, so a lexically-ordered stream
        // arrives newest-first and a descending request can stop after
        // `limit` manifests instead of paginating the whole directory (the
        // `get_latest_version` hot path: descending, limit 1). V1 names are
        // unpadded, so lexical order diverges from version order across
        // digit widths (`10.manifest` sorts before `2.manifest`); V1
        // listings are always collected and sorted numerically.
        let list_is_ordered = self.storage.list_is_lexically_ordered;
        let stream_matches_request =
            list_is_ordered && scheme == ManifestNamingScheme::V2 && descending;
        //
        // A V2 first entry is taken to mean the table uses V2 names, the same
        // assumption `resolve_version_from_listing` makes when a dataset is
        // opened, so the latest-version lookup stays one bounded listing on
        // every backend. A V1 manifest met while scanning (a partly migrated
        // table, or one sorting between V2 names) drops the early stop, and
        // the listing is collected and sorted numerically. V1 names that sort
        // after every manifest the early stop reads are not seen; such a table
        // should finish `migrate_manifest_paths_v2`.
        let mut early_stop_at = limit.filter(|_| stream_matches_request);

        while early_stop_at.is_none_or(|n| table_versions.len() < n) {
            match stream.try_next().await.map_err(list_err)? {
                Some((manifest_scheme, manifest)) => {
                    if manifest_scheme != scheme {
                        early_stop_at = None;
                    }
                    if in_range(&manifest) {
                        table_versions.push(manifest);
                    }
                }
                None => break,
            }
        }

        if early_stop_at.is_none() {
            if descending {
                table_versions.sort_by_key(|v| std::cmp::Reverse(v.version));
            } else {
                table_versions.sort_by_key(|v| v.version);
            }
            if let Some(limit) = limit {
                table_versions.truncate(limit);
            }
        }

        Ok(table_versions)
    }

    /// Delete physical manifest files for the given table version ranges.
    ///
    /// This helper backs `batch_delete_table_versions`. It resolves each table's storage
    /// location, computes the version file paths, and deletes them. On a failure, it
    /// stops submitting deletes, but other keys in the current batch may be removed.
    ///
    /// Returns the number of files successfully deleted.
    pub(super) async fn delete_physical_version_files(
        &self,
        table_entries: &[TableDeleteEntry],
        branch: Option<&str>,
    ) -> Result<i64> {
        // The native S3 store supports DeleteObjects and reports outcomes by key.
        // Keep the existing single-path behavior for other providers.
        let batch_s3_deletes = self.storage.scheme() == "s3"
            && !self
                .storage_options
                .as_ref()
                .and_then(|options| options.get("use_opendal"))
                .is_some_and(|value| str_is_truthy(value));

        let mut deleted_count = 0i64;
        for te in table_entries {
            let table_uri = self.resolve_table_location(&te.table_id).await?;
            let table_uri = match branch {
                Some(b) => self.resolve_branch_location(&table_uri, b).await?,
                None => table_uri,
            };
            let table_path = self.storage_path_from_uri(&table_uri)?;
            let versions_dir_path = table_path.clone().join(VERSIONS_DIR);

            // Match listed files, not constructed names (`{version}.manifest` misses V2).
            let manifest_metas: Vec<_> = self
                .storage
                .list(Some(&versions_dir_path))
                .try_collect()
                .await
                .map_err(|e| {
                    lance_core::Error::from(NamespaceError::Internal {
                        message: format!(
                            "Failed to list manifest files for table at '{}': {}",
                            table_uri, e
                        ),
                    })
                })?;
            let location_by_version: HashMap<u64, Path> = manifest_metas
                .into_iter()
                .filter_map(|meta| {
                    let (_, version) = Self::committed_manifest(&table_path, &meta.location)?;
                    Some((version, meta.location))
                })
                .collect();

            let matched = location_by_version.into_iter().filter(|(version, _)| {
                let version = *version as i64;
                te.ranges
                    .iter()
                    .any(|&(start, end)| version >= start && (end < 0 || version < end))
            });

            if batch_s3_deletes {
                // One S3 DeleteObjects request per batch limits partial deletion on
                // a failure. Passing the full stream lets the client start up to 20
                // requests before the first result is available.
                const S3_DELETE_BATCH_SIZE: usize = 1_000;
                let mut paths = matched.map(|(_, path)| path);
                loop {
                    let batch: Vec<_> = paths.by_ref().take(S3_DELETE_BATCH_SIZE).collect();
                    if batch.is_empty() {
                        break;
                    }
                    let pending = batch.iter().map(ToString::to_string).collect();
                    let locations = stream::iter(batch.into_iter().map(Ok)).boxed();
                    let results = self.storage.delete_stream(locations);
                    deleted_count += count_manifest_deletes(&table_uri, pending, results).await?;
                }
                continue;
            }

            for (v, version_path) in matched {
                match self.storage.delete(&version_path).await {
                    Ok(_) => {
                        deleted_count += 1;
                    }
                    Err(StorageError::NotFound { .. }) => {}
                    Err(e) => {
                        return Err(NamespaceError::Internal {
                            message: format!(
                                "Failed to delete version {} for table at '{}': {}",
                                v, table_uri, e
                            ),
                        }
                        .into());
                    }
                }
            }
        }
        Ok(deleted_count)
    }
}

async fn count_manifest_deletes(
    table_uri: &str,
    mut pending: HashSet<String>,
    mut results: BoxStream<'static, StorageResult<Path>>,
) -> Result<i64> {
    let mut deleted_count = 0;
    while let Some(result) = results.next().await {
        match result {
            Ok(path) if pending.remove(path.as_ref()) => deleted_count += 1,
            Err(StorageError::NotFound { ref path, .. }) if pending.remove(path) => {}
            outcome => {
                let message = match outcome {
                    Ok(path) => format!("unexpected delete result for '{path}'"),
                    Err(error) => error.to_string(),
                };
                return Err(NamespaceError::Internal {
                    message: format!(
                        "Failed to delete versions for table at '{table_uri}': {message}"
                    ),
                }
                .into());
            }
        }
    }
    if !pending.is_empty() {
        return Err(NamespaceError::Internal {
            message: format!(
                "Failed to delete versions for table at '{table_uri}': missing delete results for {} manifest(s)",
                pending.len(),
            ),
        }
        .into());
    }
    Ok(deleted_count)
}

/// Parse a table version `page_token`: the canonical decimal form of a
/// non-negative version. Empty or absent means the first page.
fn parse_version_page_token(page_token: Option<&str>) -> Result<Option<i64>> {
    Ok(page_token
        .filter(|token| !token.is_empty())
        .map(|token| {
            token
                .parse::<i64>()
                .ok()
                .filter(|v| *v >= 0 && v.to_string() == token)
                .ok_or_else(|| NamespaceError::InvalidInput {
                    message: format!("Invalid table version page_token '{token}'"),
                })
        })
        .transpose()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    #[rstest]
    #[case::empty(&[], None)]
    #[case::single(&[1], None)]
    #[case::ascending(&[1, 2, 3], None)]
    #[case::descending(&[3, 2, 1], None)]
    #[case::duplicate_ascending(&[1, 2, 2, 3], Some(2))]
    #[case::duplicate_descending(&[3, 2, 2, 1], Some(2))]
    #[case::duplicate_only(&[2, 2], Some(2))]
    fn test_validate_version_page(
        #[case] version_numbers: &[u64],
        #[case] duplicate_version: Option<u64>,
    ) {
        let table = Path::from("table.lance");
        let versions: Vec<_> = version_numbers
            .iter()
            .enumerate()
            .map(|(index, &version)| {
                let scheme = [ManifestNamingScheme::V1, ManifestNamingScheme::V2][index % 2];
                TableVersion {
                    version: version as i64,
                    manifest_path: scheme.manifest_path(&table, version).to_string(),
                    ..Default::default()
                }
            })
            .collect();
        let result = validate_version_page(&versions);
        if let Some(version) = duplicate_version {
            let err = result.unwrap_err();
            let lance_core::Error::Namespace { source, .. } = err else {
                panic!("expected Namespace error, got: {err:?}");
            };
            let err = source.downcast_ref::<NamespaceError>().unwrap();
            assert!(matches!(err, NamespaceError::Internal { .. }));
            let message = err.to_string();
            assert!(message.contains(&format!("Multiple manifests for version {version}")));
            for scheme in [ManifestNamingScheme::V1, ManifestNamingScheme::V2] {
                assert!(message.contains(scheme.manifest_path(&table, version).as_ref()));
            }
        } else {
            result.unwrap();
        }
    }

    #[rstest]
    #[case::already_absent("v1.manifest", Some("v2.manifest"), None)]
    #[case::wrong_key("v1.manifest", Some("v3.manifest"), Some("v3.manifest"))]
    #[case::duplicate("v1.manifest", Some("v1.manifest"), Some("v1.manifest"))]
    #[case::omitted("v1.manifest", None, Some("missing delete results"))]
    #[tokio::test]
    async fn delete_results_must_account_for_each_requested_key(
        #[case] deleted: &str,
        #[case] absent: Option<&str>,
        #[case] expected_error: Option<&str>,
    ) {
        let pending = HashSet::from(["v1.manifest".to_string(), "v2.manifest".to_string()]);
        let mut results = vec![Ok(Path::from(deleted))];
        if let Some(path) = absent {
            results.push(Err(StorageError::NotFound {
                path: path.to_string(),
                source: "object is absent".into(),
            }));
        }
        let result = count_manifest_deletes(
            "s3://bucket/table.lance",
            pending,
            stream::iter(results).boxed(),
        )
        .await;
        if let Some(message) = expected_error {
            assert!(result.unwrap_err().to_string().contains(message));
        } else {
            assert_eq!(result.unwrap(), 1);
        }
    }
}
