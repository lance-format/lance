// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashSet;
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
    let mut copy_parallelism = crate::dataset::deep_clone_copy_parallelism_for_stores(
        &source.table_state.object_store,
        &store,
    )?;
    // Payloads on a registered base stream from that base's store, which may be
    // remote even when the primary store and the target are local.
    let base_ids: HashSet<u32> = references.iter().filter_map(|(id, _)| *id).collect();
    for id in base_ids {
        let base_store = source_table.object_store(Some(id)).await?;
        copy_parallelism = copy_parallelism.min(
            crate::dataset::deep_clone_copy_parallelism_for_stores(&base_store, &store)?,
        );
    }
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
