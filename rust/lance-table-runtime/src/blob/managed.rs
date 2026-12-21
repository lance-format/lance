// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::{Array, ArrayRef, RecordBatch, StructArray, cast::AsArray, types::UInt64Type};
use arrow_schema::{DataType as ArrowDataType, Field as ArrowField};
use futures::{
    StreamExt, TryStreamExt,
    stream::{self, BoxStream},
};
use lance_core::{
    Error, ROW_ADDR, Result,
    datatypes::{BlobHandling, BlobV2Layout, Field as LanceField, Schema},
};
use lance_file::blob_ref_summary::{ManagedBlobExtent, ManagedBlobObject};
use lance_file::version::ConcreteFileVersion;
use lance_io::object_store::providers::BuiltinPhysicalStoreKind;
use lance_io::object_store::{
    ObjectStore, ObjectStoreParams, ObjectStoreRegistry, canonical_storage_scheme,
    is_same_registered_base_authority, uri_to_url,
};
use lance_io::stream::SendableRecordBatchStream;
use lance_table::feature_flags::{MANAGED_BLOBS_META_KEY, managed_blobs_enabled};
use lance_table::format::{BasePath, DataFile, Fragment, Manifest};
use object_store::path::Path;
use roaring::RoaringBitmap;

use super::locate::{BlobLocator, StoredBlob};
use super::read_blob_files;
use super::{BlobDescriptor, BlobDescriptorArrayBuilder};
use crate::fragment::GenericFileReader;
use crate::optimize::budget::ActiveBatchReservation;
use crate::session::UnregisteredExternalBlobPolicy;
use crate::{FileFragment, FragReadConfig, FragmentReadContext, Table, TableStorage};

#[doc(hidden)]
pub fn field_contains_blob(field: &LanceField) -> bool {
    field.is_blob_v2() || field.children.iter().any(field_contains_blob)
}

/// Find each Blob leaf and its enclosing fields in one schema traversal.
#[doc(hidden)]
pub fn blob_leaf_paths(schema: &Schema) -> Vec<(i32, Vec<&LanceField>)> {
    fn visit<'a>(
        fields: &'a [LanceField],
        path: &mut Vec<&'a LanceField>,
        leaves: &mut Vec<(i32, Vec<&'a LanceField>)>,
    ) {
        for field in fields {
            path.push(field);
            if field.is_blob_v2() {
                leaves.push((field.id, path.clone()));
            } else {
                visit(&field.children, path, leaves);
            }
            path.pop();
        }
    }
    let mut leaves = Vec::new();
    visit(&schema.fields, &mut Vec::new(), &mut leaves);
    leaves
}

/// Iterate a projected Blob leaf with the physical address of its parent row.
/// Null parents suppress their children, including physically present values.
#[doc(hidden)]
pub fn stored_blob_rows<'a>(
    batch: &'a RecordBatch,
    ancestry: &[&LanceField],
) -> Result<impl Iterator<Item = Result<(u64, StoredBlob<'a>)>> + Send + use<'a>> {
    let addresses = batch
        .column_by_name(ROW_ADDR)
        .ok_or_else(|| Error::internal("Missing row addresses during Blob descriptor scan"))?
        .as_primitive::<UInt64Type>();
    stored_blob_slots(batch, ancestry, addresses.values().iter().copied(), None)
}

fn stored_blob_slots<'a, I: Iterator<Item = u64> + Send + 'a>(
    batch: &'a RecordBatch,
    ancestry: &[&LanceField],
    addresses: I,
    physical: Option<(&'a FragmentReadContext, Option<u32>)>,
) -> Result<impl Iterator<Item = Result<(u64, StoredBlob<'a>)>> + Send + use<'a, I>> {
    let (root, children) = ancestry
        .split_first()
        .ok_or_else(|| Error::internal("Blob leaf has no field ancestry"))?;
    let mut values = batch
        .column_by_name(&root.name)
        .ok_or_else(|| Error::internal(format!("Missing projected Blob field {}", root.name)))?
        .as_ref();
    let mut rows: Box<dyn Iterator<Item = (usize, u64)> + Send> = Box::new(addresses.enumerate());
    for child in children {
        if values.null_count() > 0 {
            let parent = values;
            rows = Box::new(rows.filter(move |&(i, _)| parent.is_valid(i)));
        }
        match values.data_type() {
            ArrowDataType::Struct(_) => {
                values = values
                    .as_struct()
                    .column_by_name(&child.name)
                    .ok_or_else(|| {
                        Error::internal(format!("Missing projected Blob child {}", child.name))
                    })?
                    .as_ref();
            }
            ArrowDataType::List(_) => {
                let list = values.as_list::<i32>();
                let offsets = list.value_offsets();
                rows = Box::new(rows.flat_map(move |(i, addr)| {
                    (offsets[i] as usize..offsets[i + 1] as usize).map(move |item| (item, addr))
                }));
                values = list.values().as_ref();
            }
            ArrowDataType::LargeList(_) => {
                let list = values.as_list::<i64>();
                let offsets = list.value_offsets();
                rows = Box::new(rows.flat_map(move |(i, addr)| {
                    (offsets[i] as usize..offsets[i + 1] as usize).map(move |item| (item, addr))
                }));
                values = list.values().as_ref();
            }
            other => {
                return Err(Error::not_supported(format!(
                    "Cannot scan Blob descriptors in {other}"
                )));
            }
        }
    }
    let values = values.as_struct_opt().ok_or_else(|| {
        Error::internal("Expected a Blob descriptor struct during reference scan")
    })?;
    Ok(rows.filter_map(move |(row, addr)| {
        StoredBlob::parse_with_context(values, row, |id, uri, error| match physical {
            Some((ctx, file_base)) => reference_error(
                ctx.storage(),
                ctx.base_paths(),
                id.or(file_base),
                uri,
                error,
            ),
            None => error,
        })
        .transpose()
        .map(|value| value.map(|blob| (addr, blob)))
    }))
}

// Resolve links in existing ancestors even before the writer creates the leaf.
pub(super) async fn physical_directory(
    store: &ObjectStore,
    path: &Path,
) -> Result<Option<std::path::PathBuf>> {
    let mut ancestor = path.clone();
    loop {
        if let Some(mut directory) = store.canonicalize_local_path(&ancestor).await? {
            directory.extend(
                path.prefix_match(&ancestor)
                    .unwrap()
                    .map(|part| part.as_ref().to_owned()),
            );
            return Ok(Some(directory));
        }
        let Some(parent) = ancestor.parent() else {
            return Ok(None);
        };
        ancestor = parent;
    }
}

// Azure prefixes already encode container and account. This equivalence is
// for overlap detection only and grants no read authority.
pub fn storage_scheme(scheme: &str) -> &str {
    match scheme {
        "az" | "azure" | "abfs" | "abfss" => "az",
        other => canonical_storage_scheme(other),
    }
}

pub async fn nested_base_error(
    store: &ObjectStore,
    root: &Path,
    base: &BasePath,
    prefix: &str,
    path: &Path,
) -> Result<Option<String>> {
    fn identity(prefix: &str) -> (&str, &str) {
        let (scheme, location) = prefix.split_once('$').unwrap_or((prefix, ""));
        (storage_scheme(scheme), location)
    }
    let primary = identity(&store.store_prefix);
    if identity(prefix) != primary {
        return Ok(None);
    }
    let mut nested = path != root && path.prefix_matches(root);
    if !nested
        && primary.0 == "file"
        && path != root
        && let Some(root) = physical_directory(store, root).await?
        && let Some(path) = physical_directory(store, path).await?
    {
        nested = path != root && path.starts_with(root);
    }
    Ok(nested.then(|| {
        format!(
            "Managed blob base_id {} ({}) is nested inside table root /{root}",
            base.id, base.path
        )
    }))
}

#[derive(Hash, PartialEq, Eq)]
struct BlobColumn<'a> {
    path: &'a str,
    base_id: Option<u32>,
    version: (u32, u32),
    field_id: i32,
    column_index: Option<i32>,
}

fn blob_columns(
    manifest: &Manifest,
) -> impl Iterator<Item = (&Fragment, &DataFile, BlobColumn<'_>)> {
    let fields = manifest
        .schema
        .fields_pre_order()
        .filter(|field| field.is_blob_v2())
        .map(|field| field.id)
        .collect::<HashSet<_>>();
    manifest
        .fragments
        .iter()
        .flat_map(|fragment| {
            fragment
                .referenced_lance_files()
                .map(move |file| (fragment, file))
        })
        .flat_map(|(fragment, file)| {
            file.fields
                .iter()
                .enumerate()
                .map(move |(index, &field_id)| {
                    (
                        fragment,
                        file,
                        BlobColumn {
                            path: &file.path,
                            base_id: file.base_id,
                            version: (file.file_major_version, file.file_minor_version),
                            field_id,
                            column_index: file.column_indices.get(index).copied(),
                        },
                    )
                })
        })
        .filter(move |(_, _, column)| fields.contains(&column.field_id))
}

// Prepared files bypass the writer. A kind 5 descriptor can select a base
// independently of its file, so a new nested binding invalidates every column.
pub async fn validate_commit_bases(
    storage: TableStorage,
    manifest: &Manifest,
    mut prev_manifest: Option<&Manifest>,
) -> Result<()> {
    let mut nested = HashMap::new();
    for (&id, base) in &manifest.base_paths {
        if let Some((path, reason)) = storage.nested_managed_base(base).await? {
            if let Some(prev) = prev_manifest {
                let unchanged = match prev.base_paths.get(&id) {
                    Some(old) if old.path == base.path => true,
                    Some(old) => storage
                        .nested_managed_base(old)
                        .await?
                        .is_some_and(|(old_path, _)| old_path == path),
                    None => false,
                };
                if !unchanged {
                    prev_manifest = None;
                }
            }
            nested.insert(id, reason);
        }
    }
    if nested.is_empty() {
        return Ok(());
    }
    let mut validated = HashSet::new();
    if let Some(prev) = prev_manifest {
        for (_, file, column) in blob_columns(prev) {
            // Rebinding the file base can point the same relative path at another object.
            if let Some(id) = file.base_id
                && prev.base_paths.get(&id) != manifest.base_paths.get(&id)
            {
                continue;
            }
            validated.insert(column);
        }
    }
    let context = FragmentReadContext::from_manifest(Arc::new(storage), Arc::new(manifest.clone()));
    for (fragment, file, column) in blob_columns(manifest) {
        if validated.contains(&column)
            || !matches!(
                file.file_version()?,
                ConcreteFileVersion::V2_2 | ConcreteFileVersion::V2_3
            )
        {
            continue;
        }
        let mut batches = managed_batches(
            &context,
            fragment,
            file,
            column.field_id,
            &FragReadConfig::default(),
        )
        .await?;
        while let Some(batch) = batches.try_next().await? {
            for ((base_id, uri), _) in batch {
                if let Some(reason) = base_id.and_then(|id| nested.get(&id)) {
                    return Err(Error::invalid_input(format!("{reason}, blob_uri {uri:?}")));
                }
                if !manifest.has_managed_blobs() {
                    return Err(Error::invalid_input(format!(
                        "Managed blob_uri {uri:?} requires lance.blob.managed=true"
                    )));
                }
            }
        }
    }
    Ok(())
}

fn reference_error(
    storage: &TableStorage,
    bases: &HashMap<u32, BasePath>,
    id: Option<u32>,
    uri: &str,
    error: Error,
) -> Error {
    let binding = match id {
        None => format!("primary base {}", storage.uri),
        Some(id) => format!(
            "base_id {id} ({})",
            bases.get(&id).map_or("unknown", |base| base.path.as_str())
        ),
    };
    Error::invalid_input(format!(
        "Table {} {binding}, Managed blob_uri {uri:?}: {error}. Please rewrite the affected references to use the canonical layout before cleanup or deep clone.",
        storage.uri
    ))
}

pub(super) async fn validate_payload_path(
    checked: &mut HashSet<u32>,
    storage: &TableStorage,
    bases: &HashMap<u32, BasePath>,
    base_id: Option<u32>,
    uri: &str,
) -> Result<()> {
    let result = async {
        let dataset_root = if let Some(id) = base_id {
            let base = bases.get(&id).ok_or_else(|| {
                Error::invalid_input(format!("Managed blob references unknown base_id {id}"))
            })?;
            if checked.insert(id)
                && let Some(reason) = storage.nested_managed_base_error(base).await?
            {
                return Err(Error::invalid_input(reason));
            }
            base.is_dataset_root
        } else {
            true
        };
        lance_core::utils::blob::validate_managed_payload_path(uri, Some(dataset_root))
    }
    .await;
    result.map_err(|error| reference_error(storage, bases, base_id, uri, error))
}

/// Read every physical slot in one descriptor column. Opening the file directly
/// bypasses fragment deletion vectors and overlay merging. The implicit base
/// belongs to this file, even when another file covers the same logical rows.
#[doc(hidden)]
pub async fn managed_column_references(
    fragment: &FileFragment,
    file: &DataFile,
    field_id: i32,
) -> Result<HashSet<(Option<u32>, String)>> {
    let mut references = HashSet::new();
    let mut batches = managed_column_reference_batches(fragment, file, field_id).await?;
    while let Some(batch) = batches.try_next().await? {
        references.extend(batch);
    }
    Ok(references)
}

type ReferenceBatch = HashMap<(Option<u32>, String), u64>;

/// Stream validated references one physical read batch at a time, so cleanup
/// can spill large columns without first collecting every URI in memory.
#[doc(hidden)]
pub async fn managed_column_reference_batches<'a>(
    fragment: &'a FileFragment,
    file: &DataFile,
    field_id: i32,
) -> Result<BoxStream<'a, Result<HashSet<(Option<u32>, String)>>>> {
    Ok(managed_column_extents(fragment, file, field_id, None)
        .await?
        .map_ok(|batch| batch.into_keys().collect())
        .boxed())
}

pub(super) async fn managed_column_references_with_config(
    fragment: &FileFragment,
    file: &DataFile,
    field_id: i32,
    read_config: &FragReadConfig,
) -> Result<HashSet<(Option<u32>, String)>> {
    let mut references = HashSet::new();
    let mut batches =
        managed_column_extents_with_config(fragment, file, field_id, None, read_config).await?;
    while let Some(batch) = batches.try_next().await? {
        references.extend(batch.into_keys());
    }
    Ok(references)
}

/// Validate both file-local summaries and decoded descriptors against the snapshot.
/// Each value is the object size or the largest observed exclusive end.
#[doc(hidden)]
pub async fn managed_column_extents<'a>(
    fragment: &'a FileFragment,
    file: &DataFile,
    field_id: i32,
    summary: Option<std::collections::BTreeMap<ManagedBlobObject, ManagedBlobExtent>>,
) -> Result<BoxStream<'a, Result<ReferenceBatch>>> {
    managed_column_extents_with_config(
        fragment,
        file,
        field_id,
        summary,
        &FragReadConfig::default(),
    )
    .await
}

async fn managed_column_extents_with_config<'a>(
    fragment: &'a FileFragment,
    file: &DataFile,
    field_id: i32,
    summary: Option<std::collections::BTreeMap<ManagedBlobObject, ManagedBlobExtent>>,
    read_config: &FragReadConfig,
) -> Result<BoxStream<'a, Result<ReferenceBatch>>> {
    let ctx = fragment.read_context();
    let batches = if let Some(objects) = summary {
        let base = file.base_id;
        stream::iter(objects)
            .chunks(1024)
            .map(move |chunk| {
                let mut batch = ReferenceBatch::new();
                for (object, extent) in chunk {
                    let size = batch
                        .entry((object.base_id.or(base), object.blob_uri))
                        .or_default();
                    *size = (*size).max(extent.object_size.unwrap_or(extent.max_end));
                }
                Ok(batch)
            })
            .boxed()
    } else {
        managed_batches(ctx, fragment.metadata(), file, field_id, read_config).await?
    };
    Ok(stream::try_unfold(
        (batches, HashSet::new()),
        move |(mut batches, mut checked)| async move {
            let Some(batch) = batches.try_next().await? else {
                return Ok(None);
            };
            for (id, uri) in batch.keys() {
                validate_payload_path(&mut checked, ctx.storage(), ctx.base_paths(), *id, uri)
                    .await?;
            }
            Ok(Some((batch, (batches, checked))))
        },
    )
    .boxed())
}

/// Out-of-line Lance-owned blob file references found in one physical descriptor column.
#[doc(hidden)]
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ColumnBlobReferences {
    /// Raw Managed references: `(descriptor_base_id, blob_uri)`.
    /// `None` is Kind 4 (inherits owning `DataFile.base_id`);
    /// `Some(id)` is Kind 5 (explicit base in `manifest.base_paths`, including `0`).
    pub managed: Vec<(Option<u32>, String)>,
    /// Sidecar `blob_id` values from Kind 1 (`Packed`) and Kind 2 (`Dedicated`) descriptors.
    pub sidecars: RoaringBitmap,
}

async fn open_blob_descriptor_reader(
    context: &FragmentReadContext,
    fragment: &Fragment,
    file: &DataFile,
    field_id: i32,
    read_config: &FragReadConfig,
) -> Result<Option<(Box<dyn GenericFileReader>, Schema)>> {
    let mut projection = context.schema().project_by_ids(&[field_id], true);
    projection.fields = projection
        .fields
        .into_iter()
        .map(|field| BlobHandling::BlobsDescriptions.unload_if_needed(field))
        .collect();
    // The session cache is scoped by URI and path, which can name different
    // layouts on different stores. Callers deduplicate by store separately.
    let reader = context
        .without_metadata_cache()
        .open_reader(fragment, file, Some(&projection), read_config, None)
        .await?
        .ok_or_else(|| {
            Error::invalid_input(format!("Missing Blob field {field_id} in {}", file.path))
        })?;
    if reader.is_legacy_blob(field_id) {
        return Ok(None);
    }
    Ok(Some((reader, projection)))
}

/// Stream every physical slot in one Blob v2 descriptor column and collect all
/// deduplicated Lance-owned out-of-line blob references (Managed and Packed/Dedicated sidecars).
///
/// Bypasses deletion vectors and overlay merging so every blob file referenced by
/// the data file's descriptors is discovered. Inline, Empty, Null, External, and
/// legacy Blob v1 values produce no entries.
#[doc(hidden)]
pub async fn column_blob_references(
    context: &FragmentReadContext,
    fragment: &Fragment,
    file: &DataFile,
    field_id: i32,
) -> Result<ColumnBlobReferences> {
    let Some((reader, projection)) = open_blob_descriptor_reader(
        context,
        fragment,
        file,
        field_id,
        &FragReadConfig::default(),
    )
    .await?
    else {
        return Ok(ColumnBlobReferences::default());
    };
    let leaves = blob_leaf_paths(&projection);
    let [(_, ancestry)] = leaves.as_slice() else {
        return Err(Error::internal(format!(
            "Expected one Blob leaf for field {field_id}"
        )));
    };
    let tasks = reader
        .read_all_tasks(1024, reader.projection().clone())
        .await?;
    let mut batches = tasks.then(|task| task.task).boxed();
    let mut managed = HashSet::new();
    let mut sidecars = RoaringBitmap::new();
    let base_id = file.base_id;
    while let Some(batch) = batches.try_next().await? {
        for slot in stored_blob_slots(
            &batch,
            ancestry,
            0..batch.num_rows() as u64,
            Some((context, base_id)),
        )? {
            match slot? {
                (_, StoredBlob::Managed { base_id, uri, .. }) => {
                    managed.insert((base_id, uri.to_owned()));
                }
                (_, StoredBlob::Packed { blob_id, .. })
                | (_, StoredBlob::Dedicated { blob_id, .. }) => {
                    sidecars.insert(blob_id);
                }
                (
                    _,
                    StoredBlob::Empty | StoredBlob::Inline { .. } | StoredBlob::External { .. },
                ) => {}
            }
        }
    }
    Ok(ColumnBlobReferences {
        managed: managed.into_iter().collect(),
        sidecars,
    })
}

async fn managed_batches<'a>(
    context: &'a FragmentReadContext,
    fragment: &Fragment,
    file: &DataFile,
    field_id: i32,
    read_config: &FragReadConfig,
) -> Result<BoxStream<'a, Result<ReferenceBatch>>> {
    let Some((reader, projection)) =
        open_blob_descriptor_reader(context, fragment, file, field_id, read_config).await?
    else {
        return Ok(stream::empty().boxed());
    };
    let tasks = reader
        .read_all_tasks(1024, reader.projection().clone())
        .await?;
    let base_id = file.base_id;
    // Drive the producer from the consumer so dropping the stream also cancels decoding.
    // A single list row can expand to many more descriptors than the reader's row limit.
    let (mut sender, receiver) = futures::channel::mpsc::channel(0);
    let producer = async move {
        use futures::SinkExt;
        let mut batches = tasks.then(|task| task.task).boxed();
        while let Some(batch) = batches.try_next().await? {
            let leaves = blob_leaf_paths(&projection);
            let [(_, ancestry)] = leaves.as_slice() else {
                return Err(Error::internal(format!(
                    "Expected one Blob leaf for field {field_id}"
                )));
            };
            let mut references = ReferenceBatch::new();
            let mut bytes = 0;
            for slot in stored_blob_slots(
                &batch,
                ancestry,
                0..batch.num_rows() as u64,
                Some((context, base_id)),
            )? {
                if let (
                    _,
                    StoredBlob::Managed {
                        base_id: id,
                        uri,
                        position,
                        size,
                    },
                ) = slot?
                {
                    bytes += uri.len() + size_of::<(Option<u32>, String)>();
                    let end = references
                        .entry((id.or(base_id), uri.to_owned()))
                        .or_default();
                    *end = (*end).max(position + size);
                    if references.len() >= 1024 || bytes >= 256 * 1024 {
                        if sender
                            .send(Ok(std::mem::take(&mut references)))
                            .await
                            .is_err()
                        {
                            return Ok(());
                        }
                        bytes = 0;
                    }
                }
            }
            if !references.is_empty() && sender.send(Ok(references)).await.is_err() {
                break;
            }
        }
        Ok::<_, Error>(())
    };
    let errors =
        stream::once(producer).filter_map(|result| std::future::ready(result.err().map(Err)));
    Ok(stream::select(receiver, errors).boxed())
}

/// Discover referenced objects from stored descriptors without reading payloads.
#[doc(hidden)]
pub async fn managed_references(
    table: &Table,
    stream: SendableRecordBatchStream,
    include_registered_sidecars: bool,
) -> Result<HashSet<(Option<u32>, String)>> {
    collect_managed_references(table, stream, include_registered_sidecars, None).await
}

/// Discover payloads to copy and retain the IDs of bases used by External Blobs
/// during the same descriptor scan for a Managed Blob deep clone.
#[doc(hidden)]
pub async fn managed_clone_references(
    table: &Table,
    stream: SendableRecordBatchStream,
    external_base_ids: Option<&mut RoaringBitmap>,
) -> Result<HashSet<(Option<u32>, String)>> {
    collect_managed_references(table, stream, true, external_base_ids).await
}

async fn collect_managed_references(
    table: &Table,
    stream: SendableRecordBatchStream,
    include_registered_sidecars: bool,
    external_base_ids: Option<&mut RoaringBitmap>,
) -> Result<HashSet<(Option<u32>, String)>> {
    let mut references = HashSet::new();
    visit_managed_references(
        table,
        stream,
        include_registered_sidecars,
        external_base_ids,
        |key, _| {
            references.insert(key);
        },
    )
    .await?;
    Ok(references)
}

/// Group live clone references by resolved base and path. A payload is required
/// if any descriptor reads bytes from it, even in a different column or batch.
#[doc(hidden)]
pub async fn managed_clone_requirements(
    table: &Table,
    stream: SendableRecordBatchStream,
    external_base_ids: Option<&mut RoaringBitmap>,
) -> Result<HashMap<(Option<u32>, String), bool>> {
    let mut requirements = HashMap::new();
    visit_managed_references(table, stream, true, external_base_ids, |key, required| {
        *requirements.entry(key).or_default() |= required;
    })
    .await?;
    Ok(requirements)
}

async fn visit_managed_references(
    table: &Table,
    mut stream: SendableRecordBatchStream,
    include_registered_sidecars: bool,
    mut external_base_ids: Option<&mut RoaringBitmap>,
    mut visit: impl FnMut((Option<u32>, String), bool),
) -> Result<()> {
    let storage = table.state.to_storage();
    let mut checked = HashSet::new();
    let leaves = blob_leaf_paths(table.schema());
    if leaves.is_empty() {
        return Ok(());
    }
    while let Some(batch) = stream.try_next().await? {
        for (id, ancestry) in &leaves {
            let mut locator = BlobLocator::new(table, *id as u32);
            for row in stored_blob_rows(&batch, ancestry)? {
                let (addr, blob) = row?;
                match blob {
                    StoredBlob::Managed {
                        base_id, uri, size, ..
                    } => {
                        // Ordinary sidecars may live on nested data bases. Validate
                        // Managed references before merging the two sets.
                        let id = locator.managed_base(base_id, addr)?;
                        validate_payload_path(
                            &mut checked,
                            &storage,
                            &table.manifest.base_paths,
                            id,
                            uri,
                        )
                        .await?;
                        visit((id, uri.to_owned()), size != 0);
                    }
                    StoredBlob::Packed { blob_id, .. } | StoredBlob::Dedicated { blob_id, .. }
                        if include_registered_sidecars =>
                    {
                        if let (Some(base_id), uri) = locator.sidecar(addr, blob_id)? {
                            visit((Some(base_id), uri.to_string()), true);
                        }
                    }
                    StoredBlob::External { base_id, .. } if base_id != 0 => {
                        if let Some(ids) = &mut external_base_ids {
                            ids.insert(base_id);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

/// Preserve Managed references and adopt Packed/Dedicated objects in place.
/// Only Inline payloads are copied. Source bases are made explicit when needed
/// to preserve their identity at the destination.
/// Convert scanned descriptors into prepared write values without reading
/// out-of-line payloads. `row_addrs` must identify each descriptor's source
/// row in `dataset`; `field_id` identifies its blob leaf. Inline values are
/// read from their source data file. The caller must retain the source snapshot
/// until the new references have been committed.
///
/// `field` supplies the destination name, nullability and metadata. The returned
/// array has the prepared Blob v2 layout and can be interleaved with values from
/// [`BlobDescriptorArrayBuilder`] before writing.
///
/// `target_base_id` is the destination data file's base in the same dataset:
/// `None` for primary storage, or `Some(id)` for a registered base. Write the
/// returned array only to that base, using the same base registry. Reusing
/// primary-storage objects in a registered base requires a registered base
/// whose path is spelled exactly like the dataset URI, or resolves to the same
/// storage authority, store prefix and path with the same effective store
/// params (so a trailing slash or scheme case is tolerated). A differently
/// spelled base also needs its store to share the dataset store's backend, or
/// both must come from the same built-in local or cloud provider, so such a
/// `memory://` or custom-provider base usually does not match.
/// If several match, a base marked `is_dataset_root` wins, then an exact
/// spelling, then the lowest ID. If none matches, this function returns an
/// error.
///
/// ```
/// # use std::sync::Arc;
/// # use arrow_array::StructArray;
/// # use arrow_schema::Field;
/// # use lance_table_runtime::{Table, blob::preserve_managed_descriptors};
/// # async fn preserve(dataset: Arc<Table>, values: &StructArray, rows: &[u64], field: &Field) -> lance_core::Result<()> {
/// let prepared = preserve_managed_descriptors(
///     &dataset, 0, values, rows, field, None,
/// ).await?;
/// # let _ = prepared;
/// # Ok(()) }
/// ```
/// Transient metadata stamped by `try_new_for_target` so `BlobPreprocessor` rejects
/// routing implicit primary-root managed blobs (`base_id = None`) into a non-primary `target_bases`.
pub(super) const ADOPTED_PRIMARY_BASE_META_KEY: &str = "lance:blob_v2_adopted_primary_base";

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum StoreIdentity {
    /// Built-in local filesystem schemes (`file`, `file-object-store`, `file+uring`, `file+direct`).
    Local,
    /// Deprecated caller-injected `params.object_store`, matched by `Arc` pointer identity.
    CustomStore { store_ptr: usize },
    /// Instance-local (`memory://`) or custom scheme; requires `Arc::ptr_eq` on resolved stores.
    InstanceLocal { scheme: String },
    /// Built-in remote store matched by backend kind, prefix, location options, and provider ID.
    Remote {
        kind: BuiltinPhysicalStoreKind,
        store_prefix: String,
        location_options: Vec<(String, String)>,
        dynamic_accessor_id: Option<String>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum CandidateVerification {
    /// Deprecated `params.object_store`: pointer and wrapper identity already verified.
    ExactCustomStore,
    /// Local match: `Arc::ptr_eq` or proven built-in local provenance with compatible prefixes.
    BuiltinLocal,
    /// Remote match: `Arc::ptr_eq` or proven built-in remote provenance with matching `store_prefix`.
    BuiltinRemote {
        kind: BuiltinPhysicalStoreKind,
        store_prefix: String,
    },
    /// Instance-local or custom scheme: requires `Arc::ptr_eq` on resolved stores or inner backends.
    StorePtrEq,
}

impl StoreIdentity {
    fn verification(&self) -> CandidateVerification {
        match self {
            Self::CustomStore { .. } => CandidateVerification::ExactCustomStore,
            Self::Local => CandidateVerification::BuiltinLocal,
            Self::Remote {
                kind, store_prefix, ..
            } => CandidateVerification::BuiltinRemote {
                kind: *kind,
                store_prefix: store_prefix.clone(),
            },
            Self::InstanceLocal { .. } => CandidateVerification::StorePtrEq,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct BaseLocationKey {
    store: StoreIdentity,
    /// `Arc` identity of `object_store_wrapper` (wrappers like `PrefixStore` can rewrite paths).
    wrapper_ptr: Option<usize>,
    /// `Arc` identity of `http_connector` (can route requests to distinct endpoints).
    http_connector_ptr: Option<usize>,
    /// Store prefix passed to `WrappingObjectStore::wrap` when `wrapper_ptr` is set.
    wrapper_store_prefix: Option<String>,
    path: Path,
}

fn is_local_scheme(scheme: &str) -> bool {
    matches!(
        scheme,
        "file" | "file-object-store" | "file+uring" | "file+direct"
    )
}

fn canonical_known_remote_kind(scheme: &str) -> Option<BuiltinPhysicalStoreKind> {
    match scheme {
        "s3" | "s3+ddb" => Some(BuiltinPhysicalStoreKind::Aws),
        "gs" | "gcs" => Some(BuiltinPhysicalStoreKind::Gcp),
        "az" | "abfs" | "abfss" => Some(BuiltinPhysicalStoreKind::Azure),
        "oss" => Some(BuiltinPhysicalStoreKind::Oss),
        "cos" | "cosn" => Some(BuiltinPhysicalStoreKind::Tencent),
        "goosefs" => Some(BuiltinPhysicalStoreKind::GooseFs),
        "tos" => Some(BuiltinPhysicalStoreKind::Tos),
        _ => None,
    }
}

fn local_store_prefixes_compatible(src_prefix: &str, tgt_prefix: &str) -> bool {
    (is_local_scheme(src_prefix) && is_local_scheme(tgt_prefix)) || src_prefix == tgt_prefix
}

/// Normalize storage options that affect the physical endpoint, dropping credentials/timeouts.
fn normalize_location_options(options: Option<&HashMap<String, String>>) -> Vec<(String, String)> {
    let Some(options) = options else {
        return Vec::new();
    };
    let mut normalized: HashMap<String, String> = HashMap::new();
    for (raw_key, value) in options {
        let key = raw_key.to_ascii_lowercase();
        if matches!(
            key.as_str(),
            "aws_access_key_id"
                | "access_key_id"
                | "aws_secret_access_key"
                | "secret_access_key"
                | "aws_session_token"
                | "aws_token"
                | "session_token"
                | "token"
                | "expires_at_millis"
                | "refresh_offset_millis"
                | "timeout"
                | "connect_timeout"
                | "client_max_retries"
                | "client_retry_timeout"
                | "client_retry_init_backoff"
                | "client_retry_max_backoff"
                | "download_retry_count"
        ) {
            continue;
        }
        let canonical_key = match key.as_str() {
            "aws_endpoint" | "aws_endpoint_url" | "endpoint_url" => "endpoint".to_string(),
            "aws_region" => "region".to_string(),
            "azure_storage_account_name" => "account_name".to_string(),
            _ => key,
        };
        normalized.insert(canonical_key, value.clone());
    }
    let mut entries: Vec<(String, String)> = normalized.into_iter().collect();
    entries.sort();
    entries
}

fn store_identity_for_uri(
    registry: &Arc<ObjectStoreRegistry>,
    uri: &str,
    scheme: &str,
    params: &ObjectStoreParams,
) -> Option<StoreIdentity> {
    #[allow(deprecated)]
    if let Some((custom_store, _)) = &params.object_store {
        return Some(StoreIdentity::CustomStore {
            store_ptr: Arc::as_ptr(custom_store) as *const () as usize,
        });
    }
    if is_local_scheme(scheme) {
        return Some(StoreIdentity::Local);
    }
    let scoped = params.scoped_to_base(None);
    let params = scoped.as_ref();
    let options = params.storage_options();

    let Some(kind) = canonical_known_remote_kind(scheme) else {
        return Some(StoreIdentity::InstanceLocal {
            scheme: scheme.to_string(),
        });
    };

    let store_prefix = registry.calculate_object_store_prefix(uri, options).ok()?;
    let location_options = normalize_location_options(options);
    let dynamic_accessor_id = params
        .storage_options_accessor
        .as_ref()
        .filter(|a| a.has_provider())
        .map(|a| a.accessor_id());

    Some(StoreIdentity::Remote {
        kind,
        store_prefix,
        location_options,
        dynamic_accessor_id,
    })
}

fn build_location_key(
    registry: &Arc<ObjectStoreRegistry>,
    uri: &str,
    scheme: &str,
    params: &ObjectStoreParams,
    path: Path,
) -> Option<BaseLocationKey> {
    let store = store_identity_for_uri(registry, uri, scheme, params)?;
    let wrapper_ptr = params
        .object_store_wrapper
        .as_ref()
        .map(|w| Arc::as_ptr(w) as *const () as usize);
    let wrapper_store_prefix = if wrapper_ptr.is_some() {
        let scoped = params.scoped_to_base(None);
        Some(
            registry
                .calculate_object_store_prefix(uri, scoped.as_ref().storage_options())
                .ok()?,
        )
    } else {
        None
    };
    #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
    let http_connector_ptr = params
        .http_connector
        .as_ref()
        .map(|c| Arc::as_ptr(c) as *const () as usize);
    #[cfg(not(any(feature = "aws", feature = "azure", feature = "gcp")))]
    let http_connector_ptr = None;
    Some(BaseLocationKey {
        store,
        wrapper_ptr,
        http_connector_ptr,
        wrapper_store_prefix,
        path,
    })
}

fn table_primary_location_key(
    table: &Table,
    registry: &Arc<ObjectStoreRegistry>,
) -> Option<BaseLocationKey> {
    let params = table.store_params_for_base(None);
    build_location_key(
        registry,
        table.uri(),
        table.state.object_store.scheme(),
        &params,
        table.state.base.clone(),
    )
}

fn registered_base_location_key(
    table: &Table,
    registry: &Arc<ObjectStoreRegistry>,
    base: &BasePath,
) -> Option<BaseLocationKey> {
    let url = uri_to_url(&base.path).ok()?;
    let path = base.extract_path(Arc::clone(registry)).ok()?;
    let params = table.store_params_for_base(Some(base));
    build_location_key(registry, &base.path, url.scheme(), &params, path)
}

#[derive(Clone, Debug)]
struct TargetBaseCandidate {
    target_base_id: Option<u32>,
    verification: CandidateVerification,
}

/// Maps source storage bases (`None` = primary, `Some(id)` = registered) onto target bases
/// for zero-copy managed blob adoption.
#[derive(Clone, Debug)]
pub(super) struct TargetBaseMapping {
    source_to_target: HashMap<Option<u32>, Vec<TargetBaseCandidate>>,
    target_allows_managed: bool,
    target: Table,
}

impl TargetBaseMapping {
    pub(super) fn new(source: &Table, target: &Table) -> Result<Self> {
        let target_registry = target.session().store_registry();
        let source_registry = source.session().store_registry();

        // Prefer an explicit registered base ID so primary blobs stay pinned when writing to other `target_bases`.
        let mut target_by_location: HashMap<BaseLocationKey, Vec<TargetBaseCandidate>> =
            HashMap::new();
        let mut target_bases: Vec<(&u32, &BasePath)> = target.base_paths().iter().collect();
        target_bases.sort_by_key(|(id, _)| **id);
        for (&id, base) in target_bases {
            if let Some(key) = registered_base_location_key(target, &target_registry, base) {
                let verification = key.store.verification();
                target_by_location
                    .entry(key)
                    .or_default()
                    .push(TargetBaseCandidate {
                        target_base_id: Some(id),
                        verification,
                    });
            }
        }
        if let Some(primary_key) = table_primary_location_key(target, &target_registry) {
            let verification = primary_key.store.verification();
            target_by_location
                .entry(primary_key)
                .or_default()
                .push(TargetBaseCandidate {
                    target_base_id: None,
                    verification,
                });
        }

        let mut source_to_target = HashMap::new();
        if let Some(primary_key) = table_primary_location_key(source, &source_registry)
            && let Some(candidates) = target_by_location.get(&primary_key)
        {
            source_to_target.insert(None, candidates.clone());
        }
        for (&id, base) in source.base_paths() {
            if let Some(key) = registered_base_location_key(source, &source_registry, base)
                && let Some(candidates) = target_by_location.get(&key)
            {
                source_to_target.insert(Some(id), candidates.clone());
            }
        }

        Ok(Self {
            source_to_target,
            target_allows_managed: managed_blobs_enabled(target.schema())?,
            target: target.clone(),
        })
    }

    async fn resolve_base(
        &self,
        source: &Table,
        source_base_id: Option<u32>,
        field_name: &str,
        verified_cache: &mut HashMap<Option<u32>, Option<u32>>,
    ) -> Result<Option<u32>> {
        if let Some(&cached) = verified_cache.get(&source_base_id) {
            return Ok(cached);
        }
        let candidates = self.source_to_target.get(&source_base_id).ok_or_else(|| {
            Error::invalid_input(format!(
                "Cannot adopt blob field '{field_name}' referencing source base \
                 {source_base_id:?} into target '{}': base is not owned by or registered on the \
                 target dataset",
                self.target.uri(),
            ))
        })?;
        let mut src_store: Option<Arc<ObjectStore>> = None;
        for candidate in candidates {
            if candidate.verification == CandidateVerification::ExactCustomStore {
                verified_cache.insert(source_base_id, candidate.target_base_id);
                return Ok(candidate.target_base_id);
            }
            let src = match &src_store {
                Some(store) => store,
                None => src_store.insert(source.object_store(source_base_id).await?),
            };
            let tgt = self.target.object_store(candidate.target_base_id).await?;
            if Arc::ptr_eq(src, &tgt) || Arc::ptr_eq(&src.inner, &tgt.inner) {
                verified_cache.insert(source_base_id, candidate.target_base_id);
                return Ok(candidate.target_base_id);
            }
            let matches_builtin = match &candidate.verification {
                CandidateVerification::BuiltinLocal => {
                    src.builtin_physical_store_kind() == Some(BuiltinPhysicalStoreKind::Local)
                        && tgt.builtin_physical_store_kind()
                            == Some(BuiltinPhysicalStoreKind::Local)
                        && local_store_prefixes_compatible(&src.store_prefix, &tgt.store_prefix)
                }
                CandidateVerification::BuiltinRemote { kind, store_prefix } => {
                    src.builtin_physical_store_kind() == Some(*kind)
                        && tgt.builtin_physical_store_kind() == Some(*kind)
                        && src.store_prefix == *store_prefix
                        && tgt.store_prefix == *store_prefix
                }
                CandidateVerification::StorePtrEq | CandidateVerification::ExactCustomStore => {
                    false
                }
            };
            if matches_builtin {
                verified_cache.insert(source_base_id, candidate.target_base_id);
                return Ok(candidate.target_base_id);
            }
        }
        Err(Error::invalid_input(format!(
            "Cannot adopt blob field '{field_name}' referencing source base {source_base_id:?} \
             into target '{}': base is not owned by or registered on the target dataset's object \
             store",
            self.target.uri(),
        )))
    }
}

struct BasePreserver<'a> {
    dataset: &'a Table,
    field_name: &'a str,
    target_base_id: Option<u32>,
    primary_base_id: Option<u32>,
    target_mapping: Option<&'a TargetBaseMapping>,
    verified_target_bases: HashMap<Option<u32>, Option<u32>>,
}

impl BasePreserver<'_> {
    async fn preserve_managed(&mut self, source_base_id: Option<u32>) -> Result<Option<u32>> {
        if let Some(mapping) = self.target_mapping {
            if !mapping.target_allows_managed {
                return Err(Error::invalid_input(format!(
                    "Cannot adopt managed blob field '{}' into target '{}' without schema \
                     metadata {}=true",
                    self.field_name,
                    mapping.target.uri(),
                    MANAGED_BLOBS_META_KEY,
                )));
            }
            return mapping
                .resolve_base(
                    self.dataset,
                    source_base_id,
                    self.field_name,
                    &mut self.verified_target_bases,
                )
                .await;
        }
        match (source_base_id, self.target_base_id) {
            (None, Some(target)) => self.primary_base_id.map(Some).ok_or_else(|| {
                Error::invalid_input(format!(
                    "Cannot preserve primary-storage blob references in target base {target}: \
                     dataset URI '{}' has no registered base",
                    self.dataset.uri()
                ))
            }),
            _ => Ok(source_base_id),
        }
    }

    async fn preserve_external(&mut self, base_id: u32, uri: &str) -> Result<u32> {
        let Some(mapping) = self.target_mapping else {
            return Ok(base_id);
        };
        if base_id == 0 {
            if mapping.target.session().unregistered_external_blob_policy()
                == UnregisteredExternalBlobPolicy::Deny
            {
                return Err(Error::invalid_input(format!(
                    "Cannot adopt unregistered external blob field '{}' ('{uri}') with base_id=0 \
                     into target '{}': unregistered external blobs are disallowed by the target \
                     session",
                    self.field_name,
                    mapping.target.uri(),
                )));
            }
            if !mapping.target.state.allow_external_blob_outside_bases {
                return Err(Error::invalid_input(format!(
                    "Cannot adopt unregistered external blob field '{}' ('{uri}') with base_id=0 \
                     into target '{}': target does not allow external blobs outside registered \
                     storage bases (`allow_external_blob_outside_bases=true`)",
                    self.field_name,
                    mapping.target.uri(),
                )));
            }
            return Ok(0);
        }
        match mapping
            .resolve_base(
                self.dataset,
                Some(base_id),
                self.field_name,
                &mut self.verified_target_bases,
            )
            .await?
        {
            Some(id) => Ok(id),
            None => Err(Error::invalid_input(format!(
                "Cannot adopt external blob field '{}' referencing source base_id \
                 {base_id}: target '{}' has no matching registered base",
                self.field_name,
                mapping.target.uri(),
            ))),
        }
    }
}

pub async fn preserve_managed_descriptors(
    dataset: &Table,
    field_id: u32,
    values: &StructArray,
    row_addrs: &[u64],
    field: &ArrowField,
    target_base_id: Option<u32>,
) -> Result<ArrayRef> {
    preserve_managed_descriptors_with_reservation(
        dataset,
        field_id,
        values,
        row_addrs,
        field,
        target_base_id,
        None,
        None,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn preserve_managed_descriptors_with_reservation(
    dataset: &Table,
    field_id: u32,
    values: &StructArray,
    row_addrs: &[u64],
    field: &ArrowField,
    target_base_id: Option<u32>,
    batch_reservation: Option<&ActiveBatchReservation>,
    target_mapping: Option<&TargetBaseMapping>,
    slots: Option<&super::evacuation::SlotRewrite>,
) -> Result<ArrayRef> {
    if values.len() != row_addrs.len() {
        return Err(Error::invalid_input(format!(
            "Blob descriptor count {} does not match row address count {}",
            values.len(),
            row_addrs.len()
        )));
    }
    if BlobV2Layout::classify(values.fields()) != Some(BlobV2Layout::Descriptor) {
        return Err(Error::invalid_input(format!(
            "Expected Blob v2 descriptors, got {:?}",
            values.data_type()
        )));
    }
    let source_field = i32::try_from(field_id)
        .ok()
        .and_then(|id| dataset.schema().field_by_id(id));
    if !source_field.is_some_and(|field| field.is_blob_v2()) {
        return Err(Error::invalid_input(format!(
            "Source field {field_id} is not a Blob v2 field"
        )));
    }
    if target_mapping.is_none() {
        dataset.view().blob_base_path(target_base_id)?;
    }
    // Only same-dataset preservation into a registered base names the root
    // base; cross-dataset adoption resolves bases through `target_mapping`.
    let primary_base_id = match (target_base_id, target_mapping) {
        (Some(_), None) => find_primary_base_id(dataset).await,
        _ => None,
    };
    let mut preserver = BasePreserver {
        dataset,
        field_name: field.name(),
        target_base_id,
        primary_base_id,
        target_mapping,
        verified_target_bases: HashMap::new(),
    };
    let mut builder = BlobDescriptorArrayBuilder::new_with_metadata(
        field.name(),
        field.is_nullable(),
        field.metadata().clone(),
    );
    let mut locator = BlobLocator::new(dataset, field_id);
    // Inline payloads are copied into the output. Read them in one planned
    // read, which coalesces neighbours, instead of a round trip per row.
    let mut inline_files = Vec::new();
    let mut inline_total_bytes: u64 = 0;
    for (row, row_addr) in row_addrs.iter().copied().enumerate() {
        if slots.is_some_and(|s| s.deleted(row_addr)) {
            continue;
        }
        if let Some(blob @ (StoredBlob::Empty | StoredBlob::Inline { .. })) =
            StoredBlob::parse(values, row)?
        {
            let file = locator.locate(&blob, row_addr).await?;
            inline_total_bytes = inline_total_bytes.saturating_add(file.size());
            inline_files.push(file);
        }
    }
    if let Some(reservation) = batch_reservation {
        reservation.grow_by(inline_total_bytes);
    }
    let mut inline_payloads = read_blob_files(inline_files.iter().map(Some))
        .try_into_stream()
        .await?;
    for (row, row_addr) in row_addrs.iter().copied().enumerate() {
        if slots.is_some_and(|s| s.deleted(row_addr)) {
            if field.is_nullable() {
                builder.push_null()?;
            } else {
                builder.push_inline(bytes::Bytes::new())?;
            }
            continue;
        }
        let Some(blob) = StoredBlob::parse(values, row)? else {
            builder.push_null()?;
            continue;
        };
        if let Some(slots) = slots
            && let Some(replacement) = slots.replacement(&mut locator, row_addr, blob)?
        {
            builder.push(replacement)?;
            continue;
        }
        match blob {
            StoredBlob::Managed {
                base_id,
                uri,
                position,
                size,
            } => {
                // Reject descriptors whose base cannot be resolved before
                // making their base explicit.
                locator.locate(&blob, row_addr).await?;
                let source_base_id = locator.managed_base(base_id, row_addr)?;
                builder.push(BlobDescriptor::Managed {
                    base_id: preserver.preserve_managed(source_base_id).await?,
                    uri: uri.to_string(),
                    offset: position,
                    size,
                })?;
            }
            StoredBlob::Packed {
                blob_id,
                position,
                size,
            } => {
                let (base_id, uri) = locator.sidecar(row_addr, blob_id)?;
                builder.push(BlobDescriptor::Managed {
                    base_id: preserver.preserve_managed(base_id).await?,
                    uri: uri.to_string(),
                    offset: position,
                    size,
                })?;
            }
            StoredBlob::Dedicated { blob_id, size } => {
                let (base_id, uri) = locator.sidecar(row_addr, blob_id)?;
                builder.push(BlobDescriptor::Managed {
                    base_id: preserver.preserve_managed(base_id).await?,
                    uri: uri.to_string(),
                    offset: 0,
                    size,
                })?;
            }
            StoredBlob::External {
                base_id,
                uri,
                position,
                size,
            } => {
                let target_ext_base_id = preserver.preserve_external(base_id, uri).await?;
                builder.push(BlobDescriptor::External {
                    base_id: target_ext_base_id,
                    uri: uri.to_string(),
                    offset: position,
                    size,
                })?;
            }
            StoredBlob::Empty | StoredBlob::Inline { .. } => {
                let payload = inline_payloads
                    .try_next()
                    .await?
                    .and_then(|payload| payload.data)
                    .ok_or_else(|| {
                        Error::internal(format!("inline blob at row {row} has no read payload"))
                    })?;
                builder.push_inline(payload)?;
            }
        }
    }
    Ok(builder.finish()?.into_parts().1)
}

/// Find the registered base ID that refers to `dataset`'s primary root.
///
/// A base matches when its path is spelled exactly like `dataset.uri()`, or
/// when it is in the dataset's storage authority and its provider-extracted
/// path, store prefix and effective store params equal the dataset's, so
/// spellings the provider normalizes (a trailing slash,
/// scheme case, a local path vs `file://`) still match. Store params are part
/// of the check because base-scoped options, such as an endpoint, can point a
/// base with the same bucket and path at another store. Among matches, a base
/// marked `is_dataset_root` wins, then an exact spelling, then the lowest ID.
///
/// An exact spelling is accepted without opening a store, as before. Any
/// other spelling is accepted only if the store opened for it shares the
/// primary store's backend or comes from the same built-in local or cloud
/// provider; `memory://` and custom providers can open a new backend for it.
async fn find_primary_base_id(dataset: &Table) -> Option<u32> {
    let mut candidates = primary_base_candidates(dataset);
    candidates.sort_unstable_by_key(|&(is_root, exact, id)| (Reverse(is_root), Reverse(exact), id));
    let primary_store = &dataset.state.object_store;
    for (_, exact_match, id) in candidates {
        if exact_match {
            return Some(id);
        }
        match dataset.object_store(Some(id)).await {
            Ok(store) if reaches_same_backend(&store, primary_store) => return Some(id),
            Ok(_) => {}
            Err(error) => log::warn!(
                "Skipping base {id} as the root of dataset '{}': its store failed to open: {error}",
                dataset.uri()
            ),
        }
    }
    None
}

/// Whether `store`, opened for a registered base, reads the same objects as
/// `primary`: it shares the primary store's backend, or both come from the
/// same built-in provider. The caller has already matched the store prefix.
fn reaches_same_backend(store: &ObjectStore, primary: &ObjectStore) -> bool {
    Arc::ptr_eq(&store.inner, &primary.inner)
        || store
            .builtin_physical_store_kind()
            .is_some_and(|kind| primary.builtin_physical_store_kind() == Some(kind))
}

/// Registered bases whose location matches `dataset`'s primary root, as
/// `(is_dataset_root, exact_spelling, id)`.
fn primary_base_candidates(dataset: &Table) -> Vec<(bool, bool, u32)> {
    let registry = dataset.session().store_registry();
    let primary_path = &dataset.state.base;
    let primary_store_prefix = &dataset.state.object_store.store_prefix;
    let primary_store_params = dataset.state.store_params_for_base(None);

    let mut candidates = Vec::new();
    for base in dataset.manifest.base_paths.values() {
        let exact_match = base.path == dataset.uri();
        let location_match = exact_match || {
            let Ok(url) = uri_to_url(&base.path) else {
                continue;
            };
            let Some(provider) = registry.get_provider(url.scheme()) else {
                continue;
            };
            let Ok(extracted_path) = provider.extract_path(&url) else {
                continue;
            };
            if &extracted_path != primary_path {
                continue;
            }
            // A base outside the root's storage authority opens only with
            // `allow_external_blob_outside_bases`, which a reader need not set.
            if !is_same_registered_base_authority(
                dataset.uri(),
                dataset.initial_storage_options(),
                &base.path,
            )
            .unwrap_or(false)
            {
                continue;
            }
            let store_params = dataset.state.store_params_for_base(Some(base));
            store_params == primary_store_params
                && matches!(
                    provider.calculate_object_store_prefix_for_match(
                        &url,
                        store_params.storage_options()
                    ),
                    Ok(Some(prefix)) if prefix == *primary_store_prefix
                )
        };
        if location_match {
            candidates.push((base.is_dataset_root, exact_match, base.id));
        }
    }
    candidates
}

#[cfg(test)]
mod tests {
    use arrow_array::types::UInt32Type;
    use arrow_schema::Schema as ArrowSchema;
    use bytes::Bytes;
    use lance_core::utils::tempfile::TempDir;
    use lance_file::version::LanceFileVersion;
    use lance_io::object_store::providers::shared_memory::SharedMemoryStoreProvider;
    use lance_io::object_store::{
        ObjectStoreProvider, StorageOptionsAccessor, WrappingObjectStore,
    };
    use object_store::ObjectStore as OSObjectStore;
    use rstest::rstest;
    use url::Url;

    use super::*;
    use crate::blob::{BlobArrayBuilder, BlobFieldOptions, blob_field_with_options};
    use crate::{InsertBuilder, TableBuilder, WriteParams};

    fn blob_input() -> (ArrowField, RecordBatch) {
        let field = blob_field_with_options(
            "blob",
            true,
            BlobFieldOptions::default().with_inline_size_threshold(0),
        );
        let mut builder = BlobArrayBuilder::new(1);
        builder.push_bytes(b"hello").unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![field.clone()]));
        let batch = RecordBatch::try_new(schema, vec![builder.finish().unwrap()]).unwrap();
        (field, batch)
    }

    async fn write_with_bases(uri: &str, bases: Vec<BasePath>) -> (Table, ArrowField) {
        let (field, batch) = blob_input();
        let params = WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            initial_bases: Some(bases),
            ..Default::default()
        };
        let table = InsertBuilder::new(uri)
            .with_params(&params)
            .execute(vec![batch])
            .await
            .unwrap();
        (table, field)
    }

    /// Preserve row 0 of the `blob` column into `target_base_id`.
    async fn preserve_row0(table: &Table, field: &ArrowField, target: u32) -> Result<ArrayRef> {
        let field_id = u32::try_from(table.schema().field("blob").unwrap().id).unwrap();
        let projection = table
            .schema()
            .project_preserve_system_columns(&["blob", ROW_ADDR])
            .unwrap();
        let batch = table.take(&[0], &projection).await.unwrap();
        let row_addrs = batch[ROW_ADDR].as_primitive::<UInt64Type>().values();
        preserve_managed_descriptors(
            table,
            field_id,
            batch["blob"].as_struct(),
            row_addrs,
            field,
            Some(target),
        )
        .await
    }

    fn blob_id(prepared: &ArrayRef) -> u32 {
        prepared
            .as_struct()
            .column_by_name("blob_id")
            .unwrap()
            .as_primitive::<UInt32Type>()
            .value(0)
    }

    /// Read the payload of row 0 of `prepared` through the store of the base
    /// it names, as a reader of the written descriptor would.
    async fn read_prepared_row0(table: &Table, prepared: &ArrayRef) -> Bytes {
        let base_id = blob_id(prepared);
        let prepared = prepared.as_struct();
        let uri = prepared["uri"].as_string::<i32>().value(0);
        let position = prepared["position"].as_primitive::<UInt64Type>().value(0);
        let size = prepared["blob_size"].as_primitive::<UInt64Type>().value(0);
        let root = table.view().blob_base_path(Some(base_id)).unwrap();
        let store = table.object_store(Some(base_id)).await.unwrap();
        let path = super::super::locate::join_base_and_relative_path(&root, uri).unwrap();
        let range = usize::try_from(position).unwrap()..usize::try_from(position + size).unwrap();
        store.read_one_range(&path, range).await.unwrap()
    }

    #[derive(Debug)]
    struct PassThroughWrapper;

    impl WrappingObjectStore for PassThroughWrapper {
        fn wrap(
            &self,
            _store_prefix: &str,
            original: Arc<dyn OSObjectStore>,
        ) -> Arc<dyn OSObjectStore> {
            original
        }

        fn wrap_paginated(
            &self,
            _store_prefix: &str,
            original: Arc<dyn object_store::list::PaginatedListStore>,
        ) -> Option<Arc<dyn object_store::list::PaginatedListStore>> {
            Some(original)
        }
    }

    fn base(id: u32, path: impl Into<String>, is_dataset_root: bool) -> BasePath {
        BasePath::new(id, path.into(), Some(format!("base{id}")), is_dataset_root)
    }

    /// A differently spelled `memory://` base opens a new, empty backend,
    /// unless the store registry hands back the primary store itself. That
    /// happens only when the write and the base share a session and no
    /// wrapper bypasses the registry cache.
    #[rstest]
    #[case::trailing_slash("memory:///ds/", false, false)]
    #[case::scheme_case("MEMORY:///ds", false, false)]
    #[case::wrapped_trailing_slash("memory:///ds/", true, false)]
    #[case::wrapped_shared_session("memory:///ds/", true, true)]
    #[case::shared_session("memory:///ds/", false, true)]
    #[tokio::test]
    async fn test_primary_base_memory_spelling(
        #[case] open_uri: &str,
        #[case] is_wrapped: bool,
        #[case] is_shared_session: bool,
    ) {
        let (field, batch) = blob_input();
        let params = WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            store_params: is_wrapped.then(|| ObjectStoreParams {
                object_store_wrapper: Some(Arc::new(PassThroughWrapper)),
                ..Default::default()
            }),
            session: is_shared_session.then(|| Arc::new(crate::TableSession::default())),
            initial_bases: Some(vec![
                base(1, "memory:///ds", true),
                base(2, "memory:///other", false),
            ]),
            ..Default::default()
        };
        let table = InsertBuilder::new(open_uri)
            .with_params(&params)
            .execute(vec![batch])
            .await
            .unwrap();
        let result = preserve_row0(&table, &field, 2).await;
        if is_shared_session && !is_wrapped {
            let prepared = result.unwrap();
            let store = table.object_store(Some(1)).await.unwrap();
            assert!(Arc::ptr_eq(&store, &table.state.object_store));
            assert_eq!(blob_id(&prepared), 1);
            assert_eq!(read_prepared_row0(&table, &prepared).await, "hello");
        } else {
            let err = result.unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
            assert!(err.to_string().contains("has no registered base"), "{err}");
        }
    }

    /// An exact spelling is the root without opening its store, as on main,
    /// even when its own base-scoped options make its store a separate
    /// instance with different store params. `shared-memory://` has no
    /// built-in kind, so a backend check would refuse it although it reads the
    /// same objects.
    #[tokio::test]
    async fn test_primary_base_exact_spelling_skips_backend_check() {
        let (field, batch) = blob_input();
        let params = WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            store_params: Some(ObjectStoreParams {
                storage_options_accessor: Some(Arc::new(
                    StorageOptionsAccessor::with_static_options(HashMap::from([(
                        "base_1.aws_endpoint".to_string(),
                        "http://independent".to_string(),
                    )])),
                )),
                ..Default::default()
            }),
            initial_bases: Some(vec![
                base(1, "shared-memory://exact-spelling/ds", true),
                base(2, "shared-memory://exact-spelling/other", false),
            ]),
            ..Default::default()
        };
        let table = InsertBuilder::new("shared-memory://exact-spelling/ds")
            .with_params(&params)
            .execute(vec![batch])
            .await
            .unwrap();
        let store = table.object_store(Some(1)).await.unwrap();
        assert!(!Arc::ptr_eq(&store.inner, &table.state.object_store.inner));
        let prepared = preserve_row0(&table, &field, 2).await.unwrap();
        assert_eq!(blob_id(&prepared), 1);
        assert_eq!(read_prepared_row0(&table, &prepared).await, "hello");
    }

    /// Resolves every `pathonly://<host>/<path>` to one shared backend, with
    /// `<path>` as the object path, so bases on different hosts share
    /// extracted path, store prefix and backend.
    #[derive(Debug, Default)]
    struct PathOnlyProvider(SharedMemoryStoreProvider);

    #[lance_derive::async_trait]
    impl ObjectStoreProvider for PathOnlyProvider {
        async fn new_store(
            &self,
            base_path: Url,
            params: &ObjectStoreParams,
        ) -> Result<ObjectStore> {
            let shared = Url::parse(&format!("shared-memory://pathonly{}", base_path.path()))
                .map_err(|err| Error::invalid_input(err.to_string()))?;
            let mut store = self.0.new_store(shared, params).await?;
            store.store_prefix = "pathonly".to_string();
            Ok(store)
        }

        fn extract_path(&self, url: &Url) -> Result<Path> {
            Ok(Path::from(url.path().trim_start_matches('/')))
        }

        fn calculate_object_store_prefix(
            &self,
            _url: &Url,
            _storage_options: Option<&HashMap<String, String>>,
        ) -> Result<String> {
            Ok("pathonly".to_string())
        }
    }

    /// A base in another storage authority opens only while
    /// `allow_external_blob_outside_bases` is set, so a reader without it
    /// could not read a descriptor that names it.
    #[tokio::test]
    async fn test_primary_base_rejects_base_in_another_authority() {
        let session = Arc::new(crate::TableSession::default());
        session
            .store_registry()
            .insert("pathonly", Arc::new(PathOnlyProvider::default()));
        let (field, batch) = blob_input();
        let params = WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            session: Some(session),
            allow_external_blob_outside_bases: true,
            initial_bases: Some(vec![
                base(1, "pathonly://other-host/ds", true),
                base(2, "pathonly://host/other", false),
            ]),
            ..Default::default()
        };
        let mut table = InsertBuilder::new("pathonly://host/ds")
            .with_params(&params)
            .execute(vec![batch])
            .await
            .unwrap();
        table.state.allow_external_blob_outside_bases = true;
        assert!(table.object_store(Some(1)).await.is_ok());
        let err = preserve_row0(&table, &field, 2).await.unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains("has no registered base"), "{err}");
    }

    /// The root is registered as an encoded `file://` URL. Opening by plain path
    /// and by a trailing-slash URL must both resolve to it, with or without a
    /// wrapper, and the payload must be readable through it.
    #[rstest]
    #[tokio::test]
    async fn test_primary_base_matches_local_path_and_file_url(
        #[values(false, true)] is_wrapped: bool,
    ) {
        let root = TempDir::default();
        let ds_path = root.std_path().join("my ds");
        std::fs::create_dir_all(&ds_path).unwrap();
        let other_path = root.std_path().join("other");
        std::fs::create_dir_all(&other_path).unwrap();
        let registered = Url::from_file_path(&ds_path).unwrap().to_string();
        assert!(registered.contains("%20"), "{registered}");

        let (field, batch) = blob_input();
        let store_params = is_wrapped.then(|| ObjectStoreParams {
            object_store_wrapper: Some(Arc::new(PassThroughWrapper)),
            ..Default::default()
        });
        let params = WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            store_params: store_params.clone(),
            initial_bases: Some(vec![
                base(1, registered, true),
                base(
                    2,
                    Url::from_file_path(&other_path).unwrap().to_string(),
                    false,
                ),
            ]),
            ..Default::default()
        };
        let written = InsertBuilder::new(ds_path.to_str().unwrap())
            .with_params(&params)
            .execute(vec![batch])
            .await
            .unwrap();
        let mut reopen =
            TableBuilder::from_uri(Url::from_directory_path(&ds_path).unwrap().as_str());
        if let Some(store_params) = store_params {
            reopen = reopen.with_store_params(store_params);
        }
        let reopened = reopen.load().await.unwrap();
        for table in [&written, &reopened] {
            let prepared = preserve_row0(table, &field, 2).await.unwrap();
            assert_eq!(blob_id(&prepared), 1, "opened as {}", table.uri());
            assert_eq!(read_prepared_row0(table, &prepared).await, "hello");
        }
    }

    /// When several registered bases resolve to the root, a base marked
    /// `is_dataset_root` wins, then the one spelled like the dataset URI, then
    /// the lowest ID. Each spelling names the dataset's `file://` URL as is,
    /// with a trailing slash, or with an uppercase scheme.
    #[rstest]
    #[case::root_flag_over_exact_spelling(vec![(1, "exact", false), (3, "slash", true)], 3)]
    #[case::lowest_id_among_roots(vec![(5, "scheme", true), (3, "slash", true)], 3)]
    #[case::exact_spelling_over_lower_id(vec![(1, "slash", false), (4, "exact", false)], 4)]
    #[case::exact_spelling_among_roots(vec![(1, "slash", true), (4, "exact", true)], 4)]
    #[tokio::test]
    async fn test_primary_base_tie_break(
        #[case] roots: Vec<(u32, &str, bool)>,
        #[case] expected: u32,
    ) {
        let root = TempDir::default();
        let ds_path = root.std_path().join("ds");
        std::fs::create_dir_all(&ds_path).unwrap();
        let other_path = root.std_path().join("other");
        std::fs::create_dir_all(&other_path).unwrap();
        let ds_url = Url::from_file_path(&ds_path).unwrap().to_string();
        let mut bases: Vec<_> = roots
            .into_iter()
            .map(|(id, spelling, is_root)| {
                let path = match spelling {
                    "exact" => ds_url.clone(),
                    "slash" => format!("{ds_url}/"),
                    "scheme" => ds_url.replacen("file://", "FILE://", 1),
                    other => unreachable!("unknown spelling {other}"),
                };
                base(id, path, is_root)
            })
            .collect();
        bases.push(base(
            2,
            Url::from_file_path(&other_path).unwrap().to_string(),
            false,
        ));
        let (table, field) = write_with_bases(&ds_url, bases).await;
        let prepared = preserve_row0(&table, &field, 2).await.unwrap();
        assert_eq!(blob_id(&prepared), expected);
        assert_eq!(read_prepared_row0(&table, &prepared).await, "hello");
    }

    /// Make `<root>/ds` and `<root>/other` and return the `file://` URL of
    /// each.
    fn local_dirs(root: &TempDir) -> (String, String) {
        let ds = root.std_path().join("ds");
        let other = root.std_path().join("other");
        std::fs::create_dir_all(&ds).unwrap();
        std::fs::create_dir_all(&other).unwrap();
        let url = |path| Url::from_file_path(path).unwrap().to_string();
        (url(&ds), url(&other))
    }

    /// A base-scoped option such as an endpoint makes a base a different store
    /// even when its path, store prefix and backend kind match, so only the
    /// exact spelling may refer to the root.
    #[tokio::test]
    async fn test_primary_base_rejects_normalized_base_with_scoped_options() {
        let root = TempDir::default();
        let (ds_url, other_url) = local_dirs(&root);
        let (field, batch) = blob_input();
        let params = WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            store_params: Some(ObjectStoreParams {
                storage_options_accessor: Some(Arc::new(
                    StorageOptionsAccessor::with_static_options(HashMap::from([(
                        "base_3.aws_endpoint".to_string(),
                        "http://independent".to_string(),
                    )])),
                )),
                ..Default::default()
            }),
            initial_bases: Some(vec![
                base(1, ds_url.clone(), false),
                base(2, other_url, false),
                base(3, format!("{ds_url}/"), true),
            ]),
            ..Default::default()
        };
        let table = InsertBuilder::new(ds_url.as_str())
            .with_params(&params)
            .execute(vec![batch])
            .await
            .unwrap();
        let prepared = preserve_row0(&table, &field, 2).await.unwrap();
        assert_eq!(blob_id(&prepared), 1);
        assert_eq!(read_prepared_row0(&table, &prepared).await, "hello");
    }

    /// `file-object-store` reads the same local files as `file`, but its
    /// store prefix differs, and a base must have the root's store prefix.
    #[tokio::test]
    async fn test_primary_base_requires_same_store_prefix() {
        let root = TempDir::default();
        let (ds_url, other_url) = local_dirs(&root);
        let alias = ds_url.replacen("file://", "file-object-store://", 1);
        let (table, field) = write_with_bases(
            &ds_url,
            vec![base(1, alias, true), base(2, other_url, false)],
        )
        .await;
        let err = preserve_row0(&table, &field, 2).await.unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains("has no registered base"), "{err}");
    }

    /// Neither a base on another scheme at the same path nor a root base
    /// elsewhere is the dataset's root.
    #[tokio::test]
    async fn test_primary_base_rejects_same_path_on_another_store() {
        let root = TempDir::default();
        let ds_path = root.std_path().join("ds");
        std::fs::create_dir_all(&ds_path).unwrap();
        let other_path = root.std_path().join("other");
        std::fs::create_dir_all(&other_path).unwrap();
        let ds_url_path = Url::from_file_path(&ds_path).unwrap().path().to_string();
        let (table, field) = write_with_bases(
            ds_path.to_str().unwrap(),
            vec![
                base(1, format!("memory://{ds_url_path}"), true),
                base(
                    2,
                    Url::from_file_path(&other_path).unwrap().to_string(),
                    true,
                ),
            ],
        )
        .await;
        let err = preserve_row0(&table, &field, 2).await.unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains("has no registered base"), "{err}");
    }

    #[test]
    fn store_identity_verification_and_remote_endpoints() {
        let reg = Arc::new(ObjectStoreRegistry::default());
        let p0 = ObjectStoreParams::default();
        let id = |u, s, p| store_identity_for_uri(&reg, u, s, p).unwrap();
        let (mem, custom) = (
            id("memory://t", "memory", &p0),
            id("custom://t", "custom", &p0),
        );
        assert_eq!(mem.verification(), CandidateVerification::StorePtrEq);
        assert_eq!(custom.verification(), CandidateVerification::StorePtrEq);
        assert_ne!(mem, custom);
        assert_eq!(
            id("file:///t", "file", &p0).verification(),
            CandidateVerification::BuiltinLocal
        );

        let s3 = |opts: &[(&str, &str)]| {
            let m = opts.iter().map(|&(k, v)| (k.into(), v.into())).collect();
            let acc = Arc::new(StorageOptionsAccessor::with_static_options(m));
            let p = ObjectStoreParams {
                storage_options_accessor: Some(acc),
                ..Default::default()
            };
            store_identity_for_uri(&reg, "s3://bucket/t", "s3", &p)
        };
        let ep_a = s3(&[
            ("aws_endpoint", "http://a:9000"),
            ("aws_region", "us-east-1"),
        ]);
        let ep_b = s3(&[
            ("aws_endpoint", "http://b:9000"),
            ("aws_region", "us-east-1"),
        ]);
        let tok = s3(&[
            ("endpoint", "http://a:9000"),
            ("region", "us-east-1"),
            ("aws_session_token", "x"),
        ]);
        if let (Some(a), Some(b), Some(tok)) = (ep_a, ep_b, tok) {
            let exp = CandidateVerification::BuiltinRemote {
                kind: BuiltinPhysicalStoreKind::Aws,
                store_prefix: "s3$bucket".into(),
            };
            assert_eq!(a.verification(), exp);
            assert_ne!(a, b);
            assert_eq!(a, tok);
        }
    }
}
