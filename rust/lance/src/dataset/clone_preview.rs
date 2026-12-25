// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use futures::{StreamExt, TryStreamExt};
use lance_io::storage::{Storage, StorageParams};
use lance_table::feature_flags::ensure_can_write_manifest;
use lance_table_runtime::blob::locate::join_base_and_relative_path;

use super::{Dataset, refs};
use crate::Result;

/// Source-object copy estimate for a fresh deep clone.
///
/// Counts represent planned copy operations, including repeated references if
/// the clone's copy plan includes them. Generated metadata and rewritten blob
/// descriptor files have unknown sizes and are not counted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeepClonePreview {
    /// Resolved source snapshot version.
    pub version: u64,
    /// Resolved source branch, or None for main.
    pub branch: Option<String>,
    /// Number of planned copies of existing source objects.
    pub copy_operations: u64,
    /// Total source-object size in bytes summed over those operations.
    pub source_bytes: u64,
    /// Whether the schema has Blob v2 fields whose External references may
    /// still depend on external storage after cloning.
    pub may_retain_external_blobs: bool,
}

impl Dataset {
    /// Estimate what a fresh deep clone will copy, without writing to its target.
    ///
    /// Uses the same source snapshot and file selection as [Self::deep_clone].
    /// This performs object listings, size requests, and (for managed blobs)
    /// descriptor scans. It does not account for generated manifest, transaction,
    /// index metadata or rewritten descriptor files, resumed copies, request
    /// overhead, or destination storage costs. Size lookup failures are errors.
    ///
    /// The target URI and store parameters select the same destination path
    /// mapping as a clone. The estimate does not guarantee that a subsequent
    /// clone will succeed or that the destination is available.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # async fn example(dataset: &Dataset) -> Result<()> {
    /// let preview = dataset.explain_deep_clone(
    ///     "memory://", dataset.version().version, None
    /// ).await?;
    /// println!("{} source bytes", preview.source_bytes);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn explain_deep_clone(
        &self,
        target_path: &str,
        version: impl Into<refs::Ref>,
        store_params: Option<StorageParams>,
    ) -> Result<DeepClonePreview> {
        let source = self.checkout_version(version).await?;
        refs::ensure_clone_source_attached(source.manifest.version)?;
        ensure_can_write_manifest(&source.manifest)?;
        let (target_store, _) = Storage::from_uri_and_params(
            self.session.store_registry(),
            target_path,
            &store_params.unwrap_or_default(),
        )
        .await?;

        let paths = source.collect_paths(&target_store).await?;
        let concurrency = source.table_state.storage.io_parallelism().max(1);
        let mut preview = DeepClonePreview {
            version: source.version().version,
            branch: source.manifest.branch.clone(),
            copy_operations: 0,
            source_bytes: 0,
            may_retain_external_blobs: source.schema().fields_pre_order().any(|f| f.is_blob_v2()),
        };
        let sizes =
            futures::stream::iter(paths)
                .map(|(_, path, base_id)| {
                    let source = &source;
                    async move {
                        Ok::<_, crate::Error>(source.storage(base_id).await?.size(&path).await?)
                    }
                })
                .buffer_unordered(concurrency);
        futures::pin_mut!(sizes);
        while let Some(size) = sizes.try_next().await? {
            preview.add_copy(size)?;
        }

        if source.manifest.has_managed_blobs() {
            let requirements = super::blob::clone::clone_requirements(&source, None).await?;
            let sizes = futures::stream::iter(requirements)
                .map(|((base_id, uri), required)| {
                    let source = &source;
                    async move {
                        let root = source.table_view().blob_base_path(base_id)?;
                        let path = join_base_and_relative_path(&root, &uri)?;
                        let store = source.storage(base_id).await?;
                        if required || store.exists(&path).await? {
                            Ok::<_, crate::Error>(Some(store.size(&path).await?))
                        } else {
                            Ok(None)
                        }
                    }
                })
                .buffer_unordered(concurrency);
            futures::pin_mut!(sizes);
            while let Some(size) = sizes.try_next().await? {
                if let Some(size) = size {
                    preview.add_copy(size)?;
                }
            }
        }
        Ok(preview)
    }
}

impl DeepClonePreview {
    fn add_copy(&mut self, size: u64) -> Result<()> {
        self.copy_operations = self
            .copy_operations
            .checked_add(1)
            .ok_or_else(|| crate::Error::internal("Deep clone copy count overflow"))?;
        self.source_bytes = self
            .source_bytes
            .checked_add(size)
            .ok_or_else(|| crate::Error::internal("Deep clone source bytes overflow"))?;
        Ok(())
    }
}
