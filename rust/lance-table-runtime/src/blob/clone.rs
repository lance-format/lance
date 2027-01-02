// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Copy Managed payloads and rebind descriptors for an independent deep clone.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{UInt8Type, UInt32Type};
use arrow_array::{
    Array, ArrayRef, GenericListArray, RecordBatch, StringArray, StructArray, UInt8Array,
    UInt32Array,
};
use arrow_schema::DataType;
use futures::{StreamExt, TryStreamExt, future, stream};
use lance_core::datatypes::{BlobHandling, BlobKind, Field};
use lance_core::{Error, ROW_ADDR, Result};
use lance_io::storage::Path;
use lance_io::storage::Storage;
use lance_table::feature_flags::MANAGED_BLOBS_META_KEY;
use lance_table::format::{Fragment, Manifest};
use lance_table::io::commit::InitialHistoryLock;
use uuid::Uuid;

use super::BlobV2BatchRewritePlan;
use super::locate::join_base_and_relative_path;
use super::managed::field_contains_blob;
use crate::{FragReadConfig, Table, WriteSeedHook, paths::BLOBS_DIR};

type BlobCopies = HashMap<(Option<u32>, String), String>;

fn replace_array(copies: &BlobCopies, field: &Field, array: ArrayRef) -> Result<ArrayRef> {
    if !field_contains_blob(field) {
        return Ok(array);
    }
    if field.is_blob_v2() {
        let values = array.as_struct();
        let column = |name: &str| {
            values.column_by_name(name).ok_or_else(|| {
                Error::internal(format!("Prepared Managed rewrite is missing {name}"))
            })
        };
        let kinds = column("kind")?.as_primitive::<UInt8Type>();
        let blob_ids = column("blob_id")?.as_primitive::<UInt32Type>();
        let blob_uris = column("uri")?.as_string::<i32>();
        let mut ids = blob_ids.iter().collect::<Vec<_>>();
        let mut new_kinds = kinds.values().to_vec();
        let mut uris = Vec::with_capacity(values.len());
        for (row, id) in ids.iter_mut().enumerate() {
            let uri = blob_uris.value(row);
            let managed_base_id = if values.is_null(row) || kinds.is_null(row) {
                None
            } else {
                match BlobKind::try_from(kinds.value(row))? {
                    BlobKind::Managed => Some(None),
                    BlobKind::ManagedWithBase => Some(Some(blob_ids.value(row))),
                    _ => None,
                }
            };
            if let Some(base_id) = managed_base_id
                && let Some(replacement) = copies.get(&(base_id, uri.to_string()))
            {
                *id = None;
                new_kinds[row] = BlobKind::Managed as u8;
                uris.push(Some(replacement.as_str()));
            } else {
                uris.push(blob_uris.is_valid(row).then_some(uri));
            }
        }
        let arrays = values
            .fields()
            .iter()
            .zip(values.columns())
            .map(|(field, array)| -> ArrayRef {
                match field.name().as_str() {
                    "kind" => Arc::new(UInt8Array::new(
                        new_kinds.clone().into(),
                        kinds.nulls().cloned(),
                    )),
                    "blob_id" => Arc::new(UInt32Array::from(ids.clone())),
                    "uri" => Arc::new(StringArray::from(uris.clone())),
                    _ => array.clone(),
                }
            })
            .collect();
        return Ok(Arc::new(StructArray::try_new(
            values.fields().clone(),
            arrays,
            values.nulls().cloned(),
        )?));
    }
    match array.data_type() {
        DataType::Struct(_) => {
            let values = array.as_struct();
            let arrays = field
                .children
                .iter()
                .zip(values.columns())
                .map(|(child, array)| replace_array(copies, child, array.clone()))
                .collect::<Result<Vec<_>>>()?;
            Ok(Arc::new(StructArray::try_new(
                values.fields().clone(),
                arrays,
                values.nulls().cloned(),
            )?))
        }
        DataType::List(child) => {
            let values = array.as_list::<i32>();
            Ok(Arc::new(GenericListArray::<i32>::try_new(
                child.clone(),
                values.offsets().clone(),
                replace_array(copies, &field.children[0], values.values().clone())?,
                values.nulls().cloned(),
            )?))
        }
        DataType::LargeList(child) => {
            let values = array.as_list::<i64>();
            Ok(Arc::new(GenericListArray::<i64>::try_new(
                child.clone(),
                values.offsets().clone(),
                replace_array(copies, &field.children[0], values.values().clone())?,
                values.nulls().cloned(),
            )?))
        }
        datatype => Err(Error::not_supported(format!(
            "Managed replacement does not support {datatype}"
        ))),
    }
}

/// Rewrite only top-level columns that contain selected references. Fragment
/// identity, row IDs, deletion vectors, and unrelated column files survive.
async fn rewrite_blob_columns(
    copies: &BlobCopies,
    source: &Table,
    target: &Table,
    seed_hook: Option<&Arc<dyn WriteSeedHook>>,
) -> Result<Vec<Fragment>> {
    let fields = source
        .schema()
        .fields
        .iter()
        .filter(|field| field_contains_blob(field))
        .collect::<Vec<_>>();
    let mut updated = Vec::new();
    if fields.is_empty() {
        return Ok(updated);
    }
    for fragment in source.load_file_fragments().await? {
        // Neither deleted slots nor values shadowed by overlays participate
        // in the live-row copy. Rewrite them out of the clone's active files.
        let has_blob_overlay = fragment.metadata().overlays.iter().any(|overlay| {
            overlay.data_file.fields.iter().any(|&id| {
                source
                    .schema()
                    .field_by_id(id)
                    .is_some_and(|field| field.is_blob_v2())
            })
        });
        if copies.is_empty() && fragment.metadata().deletion_file.is_none() && !has_blob_overlay {
            continue;
        }
        let columns = fields
            .iter()
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>();
        let mut write_schema = source.schema().project(&columns)?;
        write_schema
            .metadata
            .insert(MANAGED_BLOBS_META_KEY.to_string(), "true".to_string());
        let mut projection = columns.clone();
        projection.push(ROW_ADDR);
        let destination_fragment = target
            .load_file_fragment(fragment.id())
            .await?
            .ok_or_else(|| Error::internal("Managed rewrite target fragment is missing"))?;
        let mut updater = destination_fragment
            .updater_with_version(
                Some(&projection),
                Some((write_schema, target.schema().clone())),
                Some(64),
                Some(BlobHandling::BlobsDescriptions),
                target.manifest.data_storage_format.lance_file_format(),
                || 1024,
                FragReadConfig::default(),
            )
            .await?;
        if let Some(hook) = seed_hook {
            updater = updater.with_seed_hook(hook.clone());
        }
        updater.allow_external_blob_outside_bases();
        while let Some(batch) = updater.next().await? {
            let plan = BlobV2BatchRewritePlan::try_new(
                source.schema(),
                batch.schema().as_ref(),
                false,
                true,
            )?;
            let prepared = plan.transform_batch(source, batch.clone()).await?;
            let arrays = prepared
                .schema()
                .fields()
                .iter()
                .zip(prepared.columns())
                .map(|(field, array)| {
                    let field = source
                        .schema()
                        .field(field.name())
                        .ok_or_else(|| Error::internal("Managed rewrite field is missing"))?;
                    replace_array(copies, field, array.clone())
                })
                .collect::<Result<Vec<_>>>()?;
            updater
                .update(RecordBatch::try_new(prepared.schema(), arrays)?)
                .await?;
        }
        let mut fragment = updater.finish().await?;
        let replaced = fragment
            .files
            .last()
            .ok_or_else(|| Error::internal("Managed rewrite produced no data file"))?
            .fields
            .clone();
        for file in fragment.files.iter_mut().rev().skip(1) {
            file.fields = file
                .fields
                .iter()
                .map(|id| if replaced.contains(id) { -2 } else { *id })
                .collect::<Vec<_>>()
                .into();
        }
        fragment
            .files
            .retain(|file| file.fields.iter().any(|id| *id != -2));
        let replaced = replaced
            .iter()
            .filter_map(|&id| u32::try_from(id).ok())
            .collect::<Vec<_>>();
        lance_table::format::overlay::tombstone_overlay_fields(&mut fragment.overlays, &replaced);
        updated.push(fragment);
    }
    Ok(updated)
}

/// Copy the live blob objects discovered in the source descriptors, then
/// rewrite descriptors whose objects changed base or relative path.
#[doc(hidden)]
pub async fn copy_blob_columns(
    source: &Table,
    store: Arc<Storage>,
    base: Path,
    uri: &str,
    manifest: &mut Manifest,
    references: impl IntoIterator<Item = (Option<u32>, String)>,
    seed_hook: Option<Arc<dyn WriteSeedHook>>,
) -> Result<()> {
    let copy_parallelism = source.state.storage.io_parallelism();
    copy_blob_columns_with_initial_lock(
        source,
        store,
        base,
        uri,
        manifest,
        references,
        seed_hook,
        None,
        copy_parallelism,
    )
    .await
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub async fn copy_blob_columns_with_initial_lock(
    source: &Table,
    store: Arc<Storage>,
    base: Path,
    uri: &str,
    manifest: &mut Manifest,
    references: impl IntoIterator<Item = (Option<u32>, String)>,
    seed_hook: Option<Arc<dyn WriteSeedHook>>,
    initial_lock: Option<&InitialHistoryLock>,
    copy_parallelism: usize,
) -> Result<()> {
    copy_blob_columns_with_requirements(
        source,
        store,
        base,
        uri,
        manifest,
        references.into_iter().map(|key| (key, true)),
        seed_hook,
        initial_lock,
        copy_parallelism,
    )
    .await
}

/// Copy the objects identified by [`super::managed_clone_requirements`] and
/// rebind registered descriptors even when an empty range has no source object.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub async fn copy_blob_columns_with_requirements(
    source: &Table,
    store: Arc<Storage>,
    base: Path,
    uri: &str,
    manifest: &mut Manifest,
    requirements: impl IntoIterator<Item = ((Option<u32>, String), bool)>,
    seed_hook: Option<Arc<dyn WriteSeedHook>>,
    initial_lock: Option<&InitialHistoryLock>,
    copy_parallelism: usize,
) -> Result<()> {
    let mut target = source.clone();
    target.state.storage = store;
    target.state.base = base;
    target.state.uri = uri.to_string();
    target.state.clear_base_stores();
    // The registered bases still belong to the source. Bind them to the params the
    // source reads them with, which cannot be derived from the target's URI.
    let mut base_store_params = source
        .state
        .base_store_params
        .as_deref()
        .cloned()
        .unwrap_or_default();
    for base in manifest.base_paths.values() {
        base_store_params.insert(
            base.path.clone(),
            source.state.store_params_for_base(Some(base)),
        );
    }
    target.state.base_store_params = Some(Arc::new(base_store_params));
    target.manifest = Arc::new(manifest.clone());
    let target = &target;
    let copies: BlobCopies = stream::iter(requirements)
        .map(|((id, uri), required)| async move {
            let root = source.view().blob_base_path(id)?;
            let path = join_base_and_relative_path(&root, &uri)?;
            // Local objects keep their relative address, so their data files can be
            // copied verbatim. Registered bases may contain colliding object names.
            let target_uri = if id.is_none() {
                uri.clone()
            } else {
                format!("{BLOBS_DIR}/{}.blob", Uuid::new_v4())
            };
            let target_path = join_base_and_relative_path(&target.state.base, &target_uri)?;
            let source_store = source.storage(id).await?;
            if required || source_store.exists(&path).await? {
                InitialHistoryLock::copy_file(
                    initial_lock,
                    &source_store,
                    &path,
                    &target.state.storage,
                    &target_path,
                )
                .await?;
            }
            Ok::<_, Error>(id.map(|_| ((id, uri), target_uri)))
        })
        .buffer_unordered(copy_parallelism.max(1))
        .try_filter_map(|copy| future::ready(Ok(copy)))
        .try_collect()
        .await?;
    let rewritten = rewrite_blob_columns(&copies, source, target, seed_hook.as_ref()).await?;
    let fragments = Arc::make_mut(&mut manifest.fragments);
    for fragment in rewritten {
        let existing = fragments
            .iter_mut()
            .find(|entry| entry.id == fragment.id)
            .ok_or_else(|| Error::internal("Cloned fragment is missing"))?;
        *existing = fragment;
    }
    Ok(())
}
