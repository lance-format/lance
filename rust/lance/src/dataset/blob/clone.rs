// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use lance_io::object_store::{ObjectStore, is_local_storage_uri};
use lance_table::format::Manifest;
use lance_table::io::commit::InitialHistoryLock;
use object_store::path::Path;
use roaring::RoaringBitmap;

use super::managed::managed_references;
use crate::dataset::write::seeds::LanceWriteSeedHook;
use crate::{Dataset, Result};

pub async fn copy_blob_columns(
    source: Arc<Dataset>,
    store: Arc<ObjectStore>,
    base: Path,
    uri: &str,
    manifest: &mut Manifest,
    initial_lock: Option<&InitialHistoryLock>,
) -> Result<()> {
    let remote_target = !is_local_storage_uri(uri)?;
    let mut external_bases = RoaringBitmap::new();
    let references = managed_references(
        &source,
        source.scan(),
        true,
        remote_target.then_some(&mut external_bases),
    )
    .await?;
    let hook = Arc::new(LanceWriteSeedHook::new(source.session.clone()));
    Box::pin(
        lance_table_runtime::blob::copy_blob_columns_with_initial_lock(
            &source.table_view().to_table(),
            store,
            base,
            uri,
            manifest,
            references,
            Some(hook),
            initial_lock,
        ),
    )
    .await?;

    if remote_target {
        // The copied data and Managed descriptors no longer need local bases.
        // Keep those still named by External descriptors for destination validation.
        let mut materialized = Vec::new();
        for (id, base) in &manifest.base_paths {
            if !external_bases.contains(*id) && is_local_storage_uri(&base.path)? {
                materialized.push(*id);
            }
        }
        for id in materialized {
            manifest.base_paths.remove(&id);
        }
    }
    Ok(())
}
