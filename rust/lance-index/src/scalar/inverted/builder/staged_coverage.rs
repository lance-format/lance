// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use futures::{StreamExt, TryStreamExt, stream};
use lance_core::{Error, Result};
use lance_io::object_store::ObjectStore;
use object_store::ObjectStoreExt;
use object_store::path::Path;
use serde::{Deserialize, Serialize};

use super::{
    FinalizeOptions, IndexBuildProgress, IndexFile, IndexStore, METADATA_FILE,
    delete_index_files_best_effort, finalize_staged_partitions, is_staged_path, list_index_files,
};

const RECEIPT: &str = "_staged_coverage_v1.json";
const CLAIM: &str = "_fts_finalize_claim";

pub(super) fn is_coordination_file(path: &str) -> bool {
    matches!(path, RECEIPT | CLAIM)
}

#[derive(Deserialize, Serialize)]
struct StagedCoverage {
    files: Vec<FileIdentity>,
    // The dataset layer owns the producing snapshot and fragment bounds.
    #[serde(flatten)]
    producer: serde_json::Map<String, serde_json::Value>,
}

#[derive(Deserialize, Serialize)]
struct FileIdentity {
    path: String,
    size: u64,
    etag: Option<String>,
    version: Option<String>,
}

impl FileIdentity {
    fn etag(&self) -> Option<&str> {
        self.etag.as_deref().filter(|etag| !etag.is_empty())
    }

    fn version(&self) -> Option<&str> {
        self.version
            .as_deref()
            .filter(|version| !version.is_empty() && *version != "null")
    }
}

impl StagedCoverage {
    async fn read(store: &ObjectStore, dir: &Path) -> Result<Option<Self>> {
        let path = dir.clone().join(RECEIPT);
        let result = match store.inner.get(&path).await {
            Ok(result) => result,
            Err(object_store::Error::NotFound { .. }) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let record = serde_json::from_slice::<Self>(&result.bytes().await?).map_err(|error| {
            Error::corrupt_file(path.clone(), format!("Invalid staged coverage: {error}"))
        })?;
        if record.files.is_empty() {
            return Err(Error::corrupt_file(path, "Empty staged coverage file list"));
        }
        Ok(Some(record))
    }

    fn is_staged(&self) -> bool {
        self.files.iter().any(|file| is_staged_path(&file.path))
    }

    fn final_files(&self) -> Vec<IndexFile> {
        self.files
            .iter()
            .map(|file| IndexFile {
                path: file.path.clone(),
                size_bytes: file.size,
            })
            .collect()
    }

    /// Distinguish missing identity support from a known replacement.
    async fn verify(&self, store: &ObjectStore, dir: &Path, files: &[IndexFile]) -> Result<bool> {
        if files.len() != self.files.len() {
            return Err(changed_files(dir));
        }
        let actual = file_identities(store, dir, files).await?;
        let mut expected = self.files.iter().collect::<Vec<_>>();
        expected.sort_unstable_by(|left, right| left.path.cmp(&right.path));
        let mut verified = true;
        for (expected, actual) in expected.into_iter().zip(actual) {
            let version = expected.version().zip(actual.version());
            let etag = expected.etag().zip(actual.etag());
            if expected.path != actual.path
                || expected.size != actual.size
                || version.is_some_and(|(a, b)| a != b)
                || etag.is_some_and(|(a, b)| a != b)
            {
                return Err(changed_files(dir));
            }
            verified &= version.is_some() || etag.is_some();
        }
        Ok(verified)
    }

    async fn rebind(
        mut self,
        store: &ObjectStore,
        dir: &Path,
        files: &[IndexFile],
    ) -> Result<bool> {
        self.files = file_identities(store, dir, files).await?;
        if self
            .files
            .iter()
            .any(|file| file.etag().is_none() && file.version().is_none())
        {
            return Ok(false);
        }
        let payload = serde_json::to_vec(&self).map_err(|error| {
            Error::internal(format!("Could not encode finalized FTS coverage: {error}"))
        })?;
        store.put(&dir.clone().join(RECEIPT), &payload).await?;
        Ok(true)
    }
}

fn changed_files(dir: &Path) -> Error {
    Error::invalid_input(format!(
        "FTS files in {dir} changed since the recorded build. Rebuild the staged index"
    ))
}

async fn file_identities(
    store: &ObjectStore,
    dir: &Path,
    files: &[IndexFile],
) -> Result<Vec<FileIdentity>> {
    let files = files.to_vec();
    let dir = dir.clone();
    let inner = store.inner.clone();
    let mut result = stream::iter(files.into_iter().map(move |file| {
        let dir = dir.clone();
        let inner = inner.clone();
        async move {
            let path = Path::parse(format!("{dir}/{}", file.path))?;
            let meta = match inner.head(&path).await {
                Ok(meta) => meta,
                Err(object_store::Error::NotFound { .. }) => return Err(changed_files(&dir)),
                Err(error) => return Err(error.into()),
            };
            if meta.size != file.size_bytes {
                return Err(changed_files(&dir));
            }
            Ok(FileIdentity {
                path: file.path,
                size: meta.size,
                etag: meta.e_tag,
                version: meta.version,
            })
        }
    }))
    .buffer_unordered(store.io_parallelism().max(1))
    .try_collect::<Vec<_>>()
    .await?;
    result.sort_unstable_by(|left, right| left.path.cmp(&right.path));
    Ok(result)
}

pub(super) async fn finalize_in_place(
    object_store: &ObjectStore,
    index_dir: &Path,
    store: Arc<dyn IndexStore>,
    options: FinalizeOptions,
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<Vec<IndexFile>> {
    let receipt = StagedCoverage::read(object_store, index_dir).await?;
    if receipt.is_none() {
        return finalize_with_receipt(
            object_store,
            index_dir,
            store,
            options,
            progress,
            None,
            false,
        )
        .await;
    }

    let claim = index_dir.clone().join(CLAIM);
    match object_store
        .put_if_absent(&claim, bytes::Bytes::new().into())
        .await
    {
        Ok(()) => {}
        Err(object_store::Error::AlreadyExists { .. }) => {
            if let Some(receipt) = StagedCoverage::read(object_store, index_dir).await?
                && !receipt.is_staged()
            {
                let files = receipt.final_files();
                if receipt.verify(object_store, index_dir, &files).await? {
                    return Ok(files);
                }
            }
            return Err(Error::io(format!(
                "FTS finalization is already in progress for {index_dir}. Retry publication, or use a fresh UUID if the previous finalizer stopped"
            )));
        }
        Err(
            object_store::Error::NotSupported { .. } | object_store::Error::NotImplemented { .. },
        ) => {
            return finalize_with_receipt(
                object_store,
                index_dir,
                store,
                options,
                progress,
                receipt,
                false,
            )
            .await;
        }
        Err(error) => return Err(error.into()),
    }

    let result = async {
        let receipt = StagedCoverage::read(object_store, index_dir)
            .await?
            .ok_or_else(|| changed_files(index_dir))?;
        finalize_with_receipt(
            object_store,
            index_dir,
            store,
            options,
            progress,
            Some(receipt),
            true,
        )
        .await
    }
    .await;
    if let Err(error) = object_store.delete(&claim).await {
        log::warn!("Failed to release FTS finalization claim at {claim}: {error}");
    }
    result
}

async fn finalize_with_receipt(
    object_store: &ObjectStore,
    index_dir: &Path,
    store: Arc<dyn IndexStore>,
    options: FinalizeOptions,
    progress: Arc<dyn IndexBuildProgress>,
    receipt: Option<StagedCoverage>,
    may_rebind: bool,
) -> Result<Vec<IndexFile>> {
    let index_files = list_index_files(object_store, index_dir).await?;
    let (staged, finalized): (Vec<_>, Vec<_>) = index_files
        .into_iter()
        .partition(|file| is_staged_path(&file.path));
    let has_root = object_store
        .exists(&index_dir.clone().join(METADATA_FILE))
        .await?;
    if let Some(receipt) = &receipt {
        if !receipt.is_staged() {
            let files = receipt.final_files();
            if receipt.verify(object_store, index_dir, &files).await? {
                delete_index_files_best_effort(
                    &store,
                    staged.into_iter().map(|file| file.path).collect(),
                )
                .await;
            }
            return Ok(files);
        }
        if has_root {
            // A root written before the receipt was rebound cannot supply new
            // proof. Leave any staged inputs available for diagnosis or retry.
            if !staged.is_empty() {
                receipt.verify(object_store, index_dir, &staged).await?;
            }
            return Ok(finalized);
        }
    }

    if has_root {
        delete_index_files_best_effort(&store, staged.into_iter().map(|file| file.path).collect())
            .await;
        return Ok(finalized);
    }
    let verified = match &receipt {
        Some(receipt) => receipt.verify(object_store, index_dir, &staged).await?,
        None => false,
    };
    let files = finalize_staged_partitions(
        object_store,
        store.clone(),
        None,
        &staged,
        options,
        progress,
    )
    .await?;
    if let Some(receipt) = receipt
        && may_rebind
    {
        let remaining_staged = list_index_files(object_store, index_dir)
            .await?
            .into_iter()
            .filter(|file| is_staged_path(&file.path))
            .collect::<Vec<_>>();
        if !receipt
            .verify(object_store, index_dir, &remaining_staged)
            .await?
            || !verified
            || !receipt.rebind(object_store, index_dir, &files).await?
        {
            return Ok(files);
        }
    }
    delete_index_files_best_effort(&store, staged.into_iter().map(|file| file.path).collect())
        .await;
    Ok(files)
}
