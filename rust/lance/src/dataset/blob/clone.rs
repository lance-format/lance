// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use lance_io::object_store::{ObjectStore, is_local_storage_uri};
use lance_table::format::Manifest;
use lance_table::io::commit::InitialHistoryLock;
use object_store::path::Path;
use roaring::RoaringBitmap;

use super::managed::blob_descriptor_stream;
use crate::dataset::write::seeds::LanceWriteSeedHook;
use crate::{Dataset, Result};

pub async fn clone_requirements(
    source: &Dataset,
    external_bases: Option<&mut RoaringBitmap>,
) -> Result<HashMap<(Option<u32>, String), bool>> {
    match blob_descriptor_stream(source, source.scan()).await? {
        Some(stream) => {
            lance_table_runtime::blob::managed_clone_requirements(
                &source.table_view().to_table(),
                stream,
                external_bases,
            )
            .await
        }
        None => Ok(Default::default()),
    }
}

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
    let requirements =
        clone_requirements(&source, remote_target.then_some(&mut external_bases)).await?;
    let hook = Arc::new(LanceWriteSeedHook::new(source.session.clone()));
    // Each payload streams from the store of its own base, which may be remote
    // even when the primary store and the target are local.
    let base_ids: HashSet<Option<u32>> = requirements.keys().map(|(id, _)| *id).collect();
    let mut copy_parallelism = usize::MAX;
    for id in base_ids {
        let source_store = source_table.object_store(id).await?;
        copy_parallelism = copy_parallelism.min(
            crate::dataset::deep_clone_copy_parallelism_for_stores(&source_store, &store)?,
        );
    }
    Box::pin(
        lance_table_runtime::blob::copy_blob_columns_with_requirements(
            &source_table,
            store,
            base,
            uri,
            manifest,
            requirements,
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
