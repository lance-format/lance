// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::{Array, ArrayRef, RecordBatch, StructArray, cast::AsArray, types::UInt64Type};
use arrow_schema::{DataType as ArrowDataType, Field as ArrowField};
use futures::TryStreamExt;
use lance_core::{
    Error, ROW_ADDR, Result,
    datatypes::{BlobV2Layout, Field as LanceField, Schema},
};
use lance_io::object_store::{ObjectStoreParams, ObjectStoreRegistry, uri_to_url};
use lance_io::stream::SendableRecordBatchStream;
use lance_table::feature_flags::{MANAGED_BLOBS_META_KEY, managed_blobs_enabled};
use lance_table::format::BasePath;
use object_store::path::Path;
use roaring::RoaringBitmap;

use super::locate::{BlobLocator, StoredBlob};
use super::read_blob_files;
use super::{BlobDescriptor, BlobDescriptorArrayBuilder};
use crate::Table;
use crate::optimize::budget::ActiveBatchReservation;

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
    let (root, children) = ancestry
        .split_first()
        .ok_or_else(|| Error::internal("Blob leaf has no field ancestry"))?;
    let mut values = batch
        .column_by_name(&root.name)
        .ok_or_else(|| Error::internal(format!("Missing projected Blob field {}", root.name)))?
        .as_ref();
    let addresses = batch
        .column_by_name(ROW_ADDR)
        .ok_or_else(|| Error::internal("Missing row addresses during Blob descriptor scan"))?
        .as_primitive::<UInt64Type>();
    let mut rows: Box<dyn Iterator<Item = (usize, u64)> + Send> =
        Box::new(addresses.values().iter().copied().enumerate());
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
/// Transient field metadata key stamped on prepared Blob v2 fields produced by
/// `BlobV2BatchRewritePlan::try_new_for_target` so `BlobPreprocessor` rejects
/// routing an implicit primary-root `BlobKind::Managed` (`base_id = None`) into
/// a non-primary registered `target_bases` destination. Stripped before schema
/// comparison and before writing to storage.
pub(super) const ADOPTED_PRIMARY_BASE_META_KEY: &str = "lance:blob_v2_adopted_primary_base";

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum StoreIdentity {
    /// Local filesystem schemes (`file`, `file-object-store`, `file+uring`,
    /// `file+direct`) with no caller-injected `params.object_store`.
    Local,
    /// Deprecated caller-injected `params.object_store = Some((store, _))`,
    /// matched strictly by underlying `Arc` pointer identity.
    CustomStore { store_ptr: usize },
    /// Instance-local `memory://` store. Two tables share the same in-memory
    /// backend only when they share the same `ObjectStoreRegistry` and resolve
    /// to the same cache slot (matching `params` + `accessor_id`).
    Memory {
        registry_ptr: usize,
        block_size: Option<usize>,
        io_parallelism: Option<usize>,
        wrapper_ptr: Option<usize>,
        accessor_id: Option<String>,
        options: Vec<(String, String)>,
    },
    /// Known remote store (S3, GCS, Azure, OSS, HF, HTTP/HTTPS) matched by
    /// canonical scheme, provider prefix, location-defining storage options
    /// (endpoint, region, virtual-hosted style, etc.), and dynamic provider ID.
    Remote {
        canonical_scheme: String,
        store_prefix: String,
        location_options: Vec<(String, String)>,
        dynamic_accessor_id: Option<String>,
    },
    /// Unrecognized / custom provider scheme: requires the exact same
    /// `ObjectStoreProvider` instance plus matching prefix and options.
    CustomProvider {
        provider_ptr: usize,
        store_prefix: String,
        location_options: Vec<(String, String)>,
        dynamic_accessor_id: Option<String>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct BaseLocationKey {
    store: StoreIdentity,
    path: Path,
}

fn is_local_scheme(scheme: &str) -> bool {
    matches!(
        scheme,
        "file" | "file-object-store" | "file+uring" | "file+direct"
    )
}

fn canonical_known_remote_scheme(scheme: &str) -> Option<&'static str> {
    match scheme {
        "s3" | "s3+ddb" => Some("s3"),
        "gs" | "gcs" => Some("gs"),
        "az" | "abfs" | "abfss" => Some("az"),
        "oss" => Some("oss"),
        "hf" => Some("hf"),
        "http" => Some("http"),
        "https" => Some("https"),
        _ => None,
    }
}

/// Normalize storage options that can influence which physical store/endpoint
/// is reached, dropping only ephemeral credential and retry/timeout knobs.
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
    if scheme == "memory" {
        let mut sorted_options: Vec<(String, String)> = options
            .map(|opts| opts.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default();
        sorted_options.sort();
        return Some(StoreIdentity::Memory {
            registry_ptr: Arc::as_ptr(registry) as usize,
            block_size: params.block_size,
            io_parallelism: params.io_parallelism,
            wrapper_ptr: params
                .object_store_wrapper
                .as_ref()
                .map(|w| Arc::as_ptr(w) as *const () as usize),
            accessor_id: params
                .storage_options_accessor
                .as_ref()
                .map(|a| a.accessor_id()),
            options: sorted_options,
        });
    }

    let store_prefix = registry.calculate_object_store_prefix(uri, options).ok()?;
    let location_options = normalize_location_options(options);
    let dynamic_accessor_id = params
        .storage_options_accessor
        .as_ref()
        .filter(|a| a.has_provider())
        .map(|a| a.accessor_id());

    if let Some(canonical_scheme) = canonical_known_remote_scheme(scheme) {
        Some(StoreIdentity::Remote {
            canonical_scheme: canonical_scheme.to_string(),
            store_prefix,
            location_options,
            dynamic_accessor_id,
        })
    } else {
        let provider = registry.get_provider(scheme)?;
        Some(StoreIdentity::CustomProvider {
            provider_ptr: Arc::as_ptr(&provider) as *const () as usize,
            store_prefix,
            location_options,
            dynamic_accessor_id,
        })
    }
}

fn table_primary_location_key(
    table: &Table,
    registry: &Arc<ObjectStoreRegistry>,
) -> Option<BaseLocationKey> {
    let params = table.store_params_for_base(None);
    let store = store_identity_for_uri(
        registry,
        table.uri(),
        table.state.object_store.scheme(),
        &params,
    )?;
    Some(BaseLocationKey {
        store,
        path: table.state.base.clone(),
    })
}

fn registered_base_location_key(
    table: &Table,
    registry: &Arc<ObjectStoreRegistry>,
    base: &BasePath,
) -> Option<BaseLocationKey> {
    let url = uri_to_url(&base.path).ok()?;
    let path = base.extract_path(Arc::clone(registry)).ok()?;
    let params = table.store_params_for_base(Some(base));
    let store = store_identity_for_uri(registry, &base.path, url.scheme(), &params)?;
    Some(BaseLocationKey { store, path })
}

/// Maps a source table's storage bases (`None` for source primary, `Some(id)`
/// for registered bases) onto a target table's storage bases (`None` for target
/// primary, `Some(id)` for target registered bases) so managed blob descriptors
/// can be adopted into `target` without copying payloads.
#[derive(Clone, Debug)]
pub(super) struct TargetBaseMapping {
    source_to_target: HashMap<Option<u32>, Option<u32>>,
    target_allows_managed: bool,
    target_uri: String,
}

impl TargetBaseMapping {
    pub(super) fn new(source: &Table, target: &Table) -> Result<Self> {
        let target_registry = target.session().store_registry();
        let source_registry = source.session().store_registry();

        // Prefer an explicit registered base ID when `target` registers its own
        // primary root, so adopted descriptors stay pinned to primary storage
        // even when written into another `target_bases` destination.
        let mut target_by_location: HashMap<BaseLocationKey, Option<u32>> = HashMap::new();
        let mut target_bases: Vec<(&u32, &BasePath)> = target.base_paths().iter().collect();
        target_bases.sort_by_key(|(id, _)| **id);
        for (&id, base) in target_bases {
            if let Some(key) = registered_base_location_key(target, &target_registry, base) {
                target_by_location.entry(key).or_insert(Some(id));
            }
        }
        if let Some(primary_key) = table_primary_location_key(target, &target_registry) {
            target_by_location.entry(primary_key).or_insert(None);
        }

        let mut source_to_target = HashMap::new();
        if let Some(primary_key) = table_primary_location_key(source, &source_registry)
            && let Some(&mapped) = target_by_location.get(&primary_key)
        {
            source_to_target.insert(None, mapped);
        }
        for (&id, base) in source.base_paths() {
            if let Some(key) = registered_base_location_key(source, &source_registry, base)
                && let Some(&mapped) = target_by_location.get(&key)
            {
                source_to_target.insert(Some(id), mapped);
            }
        }

        Ok(Self {
            source_to_target,
            target_allows_managed: managed_blobs_enabled(target.schema())?,
            target_uri: target.uri().to_string(),
        })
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
    let primary_base_id = dataset
        .manifest
        .base_paths
        .values()
        .find(|base| base.path == dataset.uri())
        .map(|base| base.id);
    let preserve_base = |source_base_id: Option<u32>| -> Result<Option<u32>> {
        if let Some(mapping) = target_mapping {
            if !mapping.target_allows_managed {
                return Err(Error::invalid_input(format!(
                    "Cannot adopt managed blob field '{}' into target '{}' without schema \
                     metadata {}=true",
                    field.name(),
                    mapping.target_uri,
                    MANAGED_BLOBS_META_KEY,
                )));
            }
            return mapping
                .source_to_target
                .get(&source_base_id)
                .copied()
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "Cannot adopt blob field '{}' referencing source base {:?} into target \
                         '{}': base is not owned by or registered on the target dataset",
                        field.name(),
                        source_base_id,
                        mapping.target_uri,
                    ))
                });
        }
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
            } => {
                let target_ext_base_id = if base_id == 0 {
                    0
                } else if let Some(mapping) = target_mapping {
                    match mapping.source_to_target.get(&Some(base_id)) {
                        Some(Some(id)) => *id,
                        _ => {
                            return Err(Error::invalid_input(format!(
                                "Cannot adopt external blob field '{}' referencing source base_id \
                                 {base_id}: target '{}' has no matching registered base",
                                field.name(),
                                mapping.target_uri,
                            )));
                        }
                    }
                } else {
                    base_id
                };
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

#[cfg(test)]
mod tests {
    use super::*;
    use lance_io::object_store::StorageOptionsAccessor;

    #[test]
    fn store_identity_distinguishes_memory_registries_and_remote_endpoints() {
        let reg_a = Arc::new(ObjectStoreRegistry::default());
        let reg_b = Arc::new(ObjectStoreRegistry::default());
        let params = ObjectStoreParams::default();

        // Distinct registries own distinct InMemory stores for the same memory:// URI.
        let mem_a = store_identity_for_uri(&reg_a, "memory://table", "memory", &params).unwrap();
        let mem_b = store_identity_for_uri(&reg_b, "memory://table", "memory", &params).unwrap();
        assert_ne!(mem_a, mem_b);

        // Same registry + same params resolves to the same cached InMemory store.
        let mem_a2 = store_identity_for_uri(&reg_a, "memory://table", "memory", &params).unwrap();
        assert_eq!(mem_a, mem_a2);

        // Different S3 endpoints for the same bucket must not match.
        let params_ep_a = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([
                    (
                        "aws_endpoint".to_string(),
                        "http://minio-a:9000".to_string(),
                    ),
                    ("aws_region".to_string(), "us-east-1".to_string()),
                ]),
            ))),
            ..Default::default()
        };
        let params_ep_b = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([
                    (
                        "aws_endpoint".to_string(),
                        "http://minio-b:9000".to_string(),
                    ),
                    ("aws_region".to_string(), "us-east-1".to_string()),
                ]),
            ))),
            ..Default::default()
        };
        let params_ep_a_rotated_token = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([
                    ("endpoint".to_string(), "http://minio-a:9000".to_string()),
                    ("region".to_string(), "us-east-1".to_string()),
                    ("aws_session_token".to_string(), "rotated-token".to_string()),
                ]),
            ))),
            ..Default::default()
        };
        if let (Some(s3_a), Some(s3_b), Some(s3_a_tok)) = (
            store_identity_for_uri(&reg_a, "s3://bucket/table", "s3", &params_ep_a),
            store_identity_for_uri(&reg_a, "s3://bucket/table", "s3", &params_ep_b),
            store_identity_for_uri(
                &reg_a,
                "s3://bucket/table",
                "s3",
                &params_ep_a_rotated_token,
            ),
        ) {
            assert_ne!(s3_a, s3_b);
            assert_eq!(s3_a, s3_a_tok);
        }
    }
}
