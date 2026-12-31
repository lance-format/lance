// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use futures::{StreamExt, TryStreamExt};
use lance::Dataset;
use lance_core::{Error, Result};

/// Sum the full physical length of each base file and overlay referenced by
/// the snapshot's fragments, including file metadata and any bytes retained
/// for dropped columns.
pub(super) async fn total(dataset: &Dataset) -> Result<i64> {
    let resolved_fragments = dataset.load_all_fragments().await?;
    let mut total_bytes = 0u128;
    let mut size_lookups = Vec::new();
    for fragment in resolved_fragments.iter() {
        for file in fragment.referenced_lance_files() {
            if let Some(size) = file.file_size_bytes.get() {
                total_bytes += u128::from(size.get());
            } else {
                // Older manifests and external files can omit the size.
                size_lookups.push(async move {
                    let (store, path) = dataset.resolve_data_file_location(file).await?;
                    store.size(&path).await
                });
            }
        }
    }
    if !size_lookups.is_empty() {
        total_bytes = futures::stream::iter(size_lookups)
            .buffer_unordered(dataset.storage(None).await?.io_parallelism())
            .try_fold(total_bytes, |total, size| async move {
                Ok(total + u128::from(size))
            })
            .await?;
    }
    i64::try_from(total_bytes).map_err(|_| {
        Error::internal(format!(
            "Total data file size {total_bytes} bytes exceeds {} bytes",
            i64::MAX
        ))
    })
}
