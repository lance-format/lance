// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use lance_io::object_store::{ObjectStore, is_local_storage_uri};
use lance_table::format::Manifest;
use lance_table::io::commit::InitialHistoryLock;
use object_store::path::Path;
use roaring::RoaringBitmap;

use super::managed::blob_descriptor_stream;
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
    let source_table = source.table_view().to_table();
    let references = match blob_descriptor_stream(&source, source.scan()).await? {
        Some(stream) => {
            lance_table_runtime::blob::managed_clone_references(
                &source_table,
                stream,
                remote_target.then_some(&mut external_bases),
            )
            .await?
        }
        None => Default::default(),
    };
    let hook = Arc::new(LanceWriteSeedHook::new(source.session.clone()));
    let copy_parallelism = crate::dataset::deep_clone_copy_parallelism_for_stores(
        &source.table_state.object_store,
        &store,
    )?;
    Box::pin(
        lance_table_runtime::blob::copy_blob_columns_with_initial_lock(
            &source_table,
            store,
            base,
            uri,
            manifest,
            references,
            Some(hook),
            initial_lock,
            copy_parallelism,
        ),
    )
    .await?;

    if remote_target {
        // Copied files and Managed payloads use the target root. Only live
        // External descriptors can still refer to a local base.
        let mut unused_local_bases = Vec::new();
        for (&id, base) in &manifest.base_paths {
            if !external_bases.contains(id) && is_local_storage_uri(&base.path)? {
                unused_local_bases.push(id);
            }
        }
        for id in unused_local_bases {
            manifest.base_paths.remove(&id);
        }
    }
    Ok(())
}
