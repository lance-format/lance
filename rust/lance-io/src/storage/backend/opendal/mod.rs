// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Lance's OpenDAL storage binding. Only ordinary reads and listings may use
//! RetryLayer. Reopening a snapshot or replaying publication can change its result.

mod errors;
mod list;
mod read;
mod writer;

use std::fmt;
use std::num::NonZeroUsize;
#[cfg(any(test, feature = "test-util", feature = "aws"))]
use std::sync::Arc;
#[cfg(feature = "aws")]
use std::sync::atomic::{AtomicBool, Ordering};

use async_trait::async_trait;
use futures::stream::BoxStream;
use opendal::Operator;

use super::{ReadResponse, StorageBackend, StorageWriter};
use crate::storage::{
    Capabilities, DeleteReport, DeleteTarget, ListPage, ListRequest, Metadata, Path, ReadOptions,
    Result, StatOptions, WriteCondition, WritePayload,
};
use errors::{publication, unsupported};

#[derive(Clone)]
pub(in crate::storage) struct OpendalBackend {
    reader: Operator,
    cached_reader: Option<Operator>,
    snapshot: Operator,
    publisher: Operator,
    caps: Capabilities,
    constant_parts: bool,
}

pub(in crate::storage) fn capabilities(ordered_list: bool) -> Capabilities {
    Capabilities {
        ordered_list,
        max_delete_batch: NonZeroUsize::new(1),
        directory_markers: true,
        ..Default::default()
    }
}

impl OpendalBackend {
    pub(in crate::storage) fn new(operator: Operator) -> Self {
        Self {
            reader: operator.clone(),
            cached_reader: None,
            snapshot: operator.clone(),
            publisher: operator,
            caps: capabilities(true),
            constant_parts: false,
        }
    }

    pub(in crate::storage) fn with_readers(mut self, reader: Operator, snapshot: Operator) -> Self {
        self.reader = reader;
        self.snapshot = snapshot;
        self
    }

    #[cfg(feature = "huggingface")]
    pub(in crate::storage) fn with_cached_reader(mut self, reader: Operator) -> Self {
        self.cached_reader = Some(reader);
        self
    }

    #[cfg(any(
        feature = "aws",
        feature = "azure",
        feature = "gcp",
        feature = "oss",
        feature = "tencent",
        feature = "tos",
        feature = "huggingface"
    ))]
    pub(in crate::storage) fn with_constant_parts(mut self, constant_parts: bool) -> Self {
        self.constant_parts = constant_parts;
        self
    }

    #[cfg(feature = "aws")]
    pub(in crate::storage) fn with_s3(mut self, conditional_updates: bool) -> Self {
        if conditional_updates && self.publisher.info().capability().write_with_if_match {
            self.caps.cas = crate::storage::Cas::ContentETag;
        }
        self
    }

    #[cfg(any(
        feature = "aws",
        feature = "goosefs",
        feature = "tos",
        feature = "tencent",
        feature = "oss",
        feature = "huggingface"
    ))]
    pub(in crate::storage) fn with_ordered_list(mut self, ordered: bool) -> Self {
        self.caps.ordered_list = ordered;
        self
    }

    fn check_publication(&self, condition: &WriteCondition) -> Result<()> {
        match self.publisher.info().scheme() {
            "goosefs" if *condition == WriteCondition::Overwrite => Err(unsupported(
                "GooseFS deletes the destination before renaming the staged file",
            )),
            "azdls" => Err(unsupported(
                "AzDLS cannot stage writes privately before publication",
            )),
            "cos" if *condition == WriteCondition::Create => Err(unsupported(
                "Tencent COS can ignore conditional create after bucket versioning has been enabled",
            )),
            _ => Ok(()),
        }
    }

    async fn delete_target(&self, target: &DeleteTarget) -> Result<()> {
        let path = match target {
            DeleteTarget::Object(path) | DeleteTarget::DirectoryMarker(path) => path,
        };
        let mut key = key(path)?;
        if matches!(target, DeleteTarget::DirectoryMarker(_)) {
            key.push('/');
        }
        // Preserve an explicit NotFound from the service. A successful
        // idempotent delete (e.g. S3 204) says nothing about prior existence,
        // and a separate HEAD would race the delete and double request cost.
        self.publisher
            .delete(&key)
            .await
            .map_err(|e| publication(e, path, false))
    }
}

fn key(path: &Path) -> Result<String> {
    let raw = path.as_ref();
    // Decoding an escaped slash would address a different hierarchy.
    if raw.contains("%2F") || raw.contains("%2f") {
        return Err(unsupported(format!(
            "path {path} contains an encoded slash within a path part"
        )));
    }
    Ok(opendal::raw::percent_decode_path(raw))
}

impl fmt::Debug for OpendalBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpendalBackend")
            .field("scheme", &self.reader.info().scheme())
            .field("capabilities", &self.caps)
            .finish_non_exhaustive()
    }
}

impl fmt::Display for OpendalBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "OpendalBackend({})", self.reader.info().scheme())
    }
}

#[async_trait]
impl StorageBackend for OpendalBackend {
    fn capabilities(&self) -> Capabilities {
        self.caps
    }

    async fn stat(&self, path: &Path, opts: StatOptions) -> Result<Metadata> {
        self.stat_object(path, opts).await
    }

    async fn read(&self, path: &Path, opts: ReadOptions) -> Result<ReadResponse> {
        self.read_object(path, opts).await
    }

    async fn write(
        &self,
        path: &Path,
        data: WritePayload,
        condition: WriteCondition,
    ) -> Result<Option<String>> {
        self.write_payload(path, data, condition).await
    }

    async fn writer(
        &self,
        path: &Path,
        condition: WriteCondition,
    ) -> Result<Box<dyn StorageWriter>> {
        Ok(Box::new(self.open_writer(path, condition, None).await?))
    }

    async fn copy(&self, from: &Path, to: &Path, condition: WriteCondition) -> Result<()> {
        self.check_publication(&condition)?;
        let cap = self.publisher.info().capability();
        let create = match condition {
            WriteCondition::Overwrite if cap.copy => false,
            WriteCondition::Create if cap.copy && cap.copy_with_if_not_exists => true,
            _ => return Err(unsupported(format!("OpenDAL copy with {condition:?}"))),
        };
        #[cfg(feature = "aws")]
        if self.publisher.info().scheme() == "s3" {
            // Operator::copy_with aborts on every close error. OpenDAL drives
            // both UploadPartCopy and CompleteMultipartUpload inside close,
            // so only the transport can tell whether publication has started.
            let publishing = Arc::new(AtomicBool::new(false));
            let operator = crate::storage::providers::aws::track_completion(
                &self.publisher,
                publishing.clone(),
            );
            let mut copier = operator
                .copier_with(&key(from)?, &key(to)?)
                .if_not_exists(create)
                .await
                .map_err(|e| errors::from_error(e, to))?;
            return match copier.close().await {
                Ok(_) => Ok(()),
                Err(error) if !publishing.load(Ordering::Acquire) => {
                    if let Err(abort) = copier.abort().await {
                        log::warn!("Failed to abort staged S3 copy: {abort}");
                    }
                    // A precondition during staging belongs to the source.
                    Err(errors::from_error(error, from))
                }
                Err(error) => Err(publication(error, to, create)),
            };
        }
        self.publisher
            .copy_with(&key(from)?, &key(to)?)
            .if_not_exists(create)
            .await
            .map(drop)
            .map_err(|e| publication(e, to, create))
    }

    async fn rename(&self, from: &Path, to: &Path, condition: WriteCondition) -> Result<()> {
        self.check_publication(&condition)?;
        let info = self.publisher.info();
        // GooseFS uses a native no-replace rename for create, but deletes the
        // destination first for overwrite. Other providers may emulate a move.
        if info.scheme() != "goosefs"
            || condition != WriteCondition::Create
            || !info.capability().rename_with_if_not_exists
        {
            return Err(unsupported(format!(
                "atomic OpenDAL rename with {condition:?}"
            )));
        }
        self.publisher
            .rename_with(&key(from)?, &key(to)?)
            .if_not_exists(true)
            .await
            .map_err(|e| publication(e, to, true))
    }

    fn list(&self, req: ListRequest) -> BoxStream<'static, Result<ListPage>> {
        self.list_entries(req)
    }

    async fn delete(&self, targets: &[DeleteTarget]) -> Result<DeleteReport> {
        let mut outcomes = Vec::with_capacity(targets.len());
        for target in targets {
            outcomes.push(self.delete_target(target).await);
        }
        Ok(DeleteReport {
            outcomes,
            request_error: None,
        })
    }
}

#[cfg(any(test, feature = "test-util"))]
impl crate::storage::Storage {
    /// Create a backend config backed by OpenDAL memory with strict path parts.
    #[doc(hidden)]
    pub fn opendal_memory_backend_for_test() -> crate::storage::BackendConfig {
        let operator = Operator::new(opendal::services::Memory::default())
            .expect("in-memory OpenDAL operator");
        let mut config =
            crate::storage::BackendConfig::new(Arc::new(OpendalBackend::new(operator)), "memory");
        config.opendal_path_encoding = true;
        config.prefers_lite_scheduler = true;
        config
    }

    /// Create a Lance store backed by OpenDAL memory with strict path parts.
    #[doc(hidden)]
    pub fn opendal_memory_for_test() -> Self {
        let mut store = Self::memory();
        let config = Self::opendal_memory_backend_for_test();
        store.inner = config.backend;
        store.opendal_path_encoding = config.opendal_path_encoding;
        store
    }
}

#[cfg(test)]
mod tests;
