// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::storage::{Path, Result, StorageBackend};

use futures::StreamExt;

use super::Storage;

/// The most conservative server-side-copy size limit across the object
/// stores we support. This is not S3-specific: S3's `CopyObject` and GCS's
/// single-shot `Objects: copy` both reject sources above ~5 GiB, so we use
/// 5 GiB as a backend-agnostic threshold. Above it we stream the source
/// through the client and re-upload via multipart instead of relying on a
/// server-side copy.
const MAX_SERVER_SIDE_COPY_BYTES: u64 = 5 * 1024 * 1024 * 1024;

impl Storage {
    /// Copy an immutable object whose size is already known.
    ///
    /// Use native copy below 5 GiB and sequential multipart upload above it.
    /// Read and write failures abort staging. Completion consumes the upload.
    /// Source-not-found errors retain their classification for commit recovery.
    ///
    /// ```
    /// # use lance_io::storage::Storage;
    /// # use lance_io::storage::Path;
    /// # async fn example(store: &Storage) -> lance_io::storage::Result<()> {
    /// let source = Path::from("staging/manifest");
    /// let size = store.stat(&source).await?.size;
    /// store.copy_with_size(&source, &"manifest".into(), size).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn copy_with_size(&self, from: &Path, to: &Path, size: u64) -> Result<()> {
        if size < MAX_SERVER_SIDE_COPY_BYTES {
            self.inner
                .copy(from, to, super::WriteCondition::Overwrite)
                .await
        } else {
            copy_via_read_rewrite(self.inner.as_ref(), from, to).await
        }
    }
}

async fn copy_via_read_rewrite(store: &dyn StorageBackend, from: &Path, to: &Path) -> Result<()> {
    // NotFound here propagates upward unchanged.
    let mut stream = store.read(from, Default::default()).await?.body;
    let mut writer = store.writer(to, super::WriteCondition::Overwrite).await?;
    while let Some(chunk) = stream.next().await {
        let result = match chunk {
            Ok(data) => writer.write(data).await,
            Err(e) => Err(e),
        };
        if let Err(error) = result {
            if let Err(e) = writer.abort().await {
                log::warn!("Aborting copy to {to}: {e}");
            }
            return Err(error);
        }
    }
    writer.finish().await.map(|_| ())
}
