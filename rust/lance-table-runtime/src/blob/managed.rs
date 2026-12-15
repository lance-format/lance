// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashSet;

use arrow_array::{Array, ArrayRef, RecordBatch, StructArray, cast::AsArray, types::UInt64Type};
use arrow_schema::{DataType as ArrowDataType, Field as ArrowField};
use futures::{StreamExt, TryStreamExt};
use lance_core::{
    Error, ROW_ADDR, Result,
    datatypes::{BlobHandling, BlobV2Layout, Field as LanceField, Schema},
};
use lance_io::stream::SendableRecordBatchStream;
use roaring::RoaringBitmap;

use super::locate::{BlobLocator, StoredBlob};
use super::read_blob_files;
use super::{BlobDescriptor, BlobDescriptorArrayBuilder};
use crate::optimize::budget::ActiveBatchReservation;
use crate::{FileFragment, FragReadConfig, Table};
use lance_table::format::DataFile;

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
    stored_blob_slots(batch, ancestry, addresses.values().iter().copied())
}

fn stored_blob_slots<'a, I: Iterator<Item = u64> + Send + 'a>(
    batch: &'a RecordBatch,
    ancestry: &[&LanceField],
    addresses: I,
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
        StoredBlob::parse(values, row)
            .transpose()
            .map(|value| value.map(|blob| (addr, blob)))
    }))
}

pub(super) fn validate_payload_path(table: &Table, base_id: Option<u32>, uri: &str) -> Result<()> {
    let is_dataset_root = match base_id {
        None => true,
        Some(id) => {
            table
                .manifest
                .base_paths
                .get(&id)
                .ok_or_else(|| {
                    Error::invalid_input(format!("Managed blob references unknown base_id {id}"))
                })?
                .is_dataset_root
        }
    };
    lance_core::utils::blob::validate_managed_payload_path(uri, Some(is_dataset_root))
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
    let mut projection = fragment.schema().project_by_ids(&[field_id], true);
    projection.fields = projection
        .fields
        .into_iter()
        .map(|field| BlobHandling::BlobsDescriptions.unload_if_needed(field))
        .collect();
    // The session cache is scoped by URI and path, which can name different
    // layouts on different stores. Cleanup deduplicates by store separately.
    let reader = fragment
        .read_context()
        .without_metadata_cache()
        .open_reader(
            fragment.metadata(),
            file,
            Some(&projection),
            &FragReadConfig::default(),
            None,
        )
        .await?
        .ok_or_else(|| {
            Error::invalid_input(format!("Missing Blob field {field_id} in {}", file.path))
        })?;
    if reader.is_legacy_blob(field_id) {
        return Ok(HashSet::new());
    }
    let leaves = blob_leaf_paths(&projection);
    let [(_, ancestry)] = leaves.as_slice() else {
        return Err(Error::internal(format!(
            "Expected one Blob leaf for field {field_id}"
        )));
    };
    let mut tasks = reader
        .read_all_tasks(1024, reader.projection().clone())
        .await?;
    let mut references = HashSet::new();
    while let Some(task) = tasks.next().await {
        let batch = task.task.await?;
        for slot in stored_blob_slots(&batch, ancestry, 0..batch.num_rows() as u64)? {
            if let (_, StoredBlob::Managed { base_id, uri, .. }) = slot? {
                let base_id = base_id.or(file.base_id);
                validate_payload_path(fragment.table(), base_id, uri)?;
                references.insert((base_id, uri.to_owned()));
            }
        }
    }
    Ok(references)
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
    mut stream: SendableRecordBatchStream,
    include_registered_sidecars: bool,
    mut external_base_ids: Option<&mut RoaringBitmap>,
) -> Result<HashSet<(Option<u32>, String)>> {
    let leaves = blob_leaf_paths(table.schema());
    let mut references = HashSet::new();
    if leaves.is_empty() {
        return Ok(references);
    }
    while let Some(batch) = stream.try_next().await? {
        for (id, ancestry) in &leaves {
            let mut locator = BlobLocator::new(table, *id as u32);
            for row in stored_blob_rows(&batch, ancestry)? {
                let (addr, blob) = row?;
                match blob {
                    StoredBlob::Managed { base_id, uri, .. } => {
                        references.insert((locator.managed_base(base_id, addr)?, uri.to_owned()));
                    }
                    StoredBlob::Packed { blob_id, .. } | StoredBlob::Dedicated { blob_id, .. }
                        if include_registered_sidecars =>
                    {
                        if let (Some(base_id), uri) = locator.sidecar(addr, blob_id)? {
                            references.insert((Some(base_id), uri.to_string()));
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
    Ok(references)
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
/// whose URI matches the dataset URI; otherwise this function returns an error.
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
    )
    .await
}

pub(super) async fn preserve_managed_descriptors_with_reservation(
    dataset: &Table,
    field_id: u32,
    values: &StructArray,
    row_addrs: &[u64],
    field: &ArrowField,
    target_base_id: Option<u32>,
    batch_reservation: Option<&ActiveBatchReservation>,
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
    dataset.view().blob_base_path(target_base_id)?;
    let primary_base_id = dataset
        .manifest
        .base_paths
        .values()
        .find(|base| base.path == dataset.uri())
        .map(|base| base.id);
    let preserve_base = |source_base_id: Option<u32>| -> Result<Option<u32>> {
        match (source_base_id, target_base_id) {
            (None, Some(target)) => primary_base_id.map(Some).ok_or_else(|| {
                Error::invalid_input(format!(
                    "Cannot preserve primary-storage blob references in target base {target}: \
                     dataset URI '{}' has no registered base",
                    dataset.uri()
                ))
            }),
            _ => Ok(source_base_id),
        }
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
        let Some(blob) = StoredBlob::parse(values, row)? else {
            builder.push_null()?;
            continue;
        };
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
                builder.push(BlobDescriptor::Managed {
                    base_id: preserve_base(locator.managed_base(base_id, row_addr)?)?,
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
                    base_id: preserve_base(base_id)?,
                    uri: uri.to_string(),
                    offset: position,
                    size,
                })?;
            }
            StoredBlob::Dedicated { blob_id, size } => {
                let (base_id, uri) = locator.sidecar(row_addr, blob_id)?;
                builder.push(BlobDescriptor::Managed {
                    base_id: preserve_base(base_id)?,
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
            } => builder.push(BlobDescriptor::External {
                base_id,
                uri: uri.to_string(),
                offset: position,
                size,
            })?,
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
