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
use lance_io::object_store::providers::BuiltinPhysicalStoreKind;
use lance_io::object_store::{ObjectStore, ObjectStoreParams, ObjectStoreRegistry, uri_to_url};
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
use crate::session::UnregisteredExternalBlobPolicy;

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
    /// Instance-local or custom-provider store (`memory://` or any unrecognized
    /// scheme). Candidate matches by `(scheme, path)` must verify `Arc::ptr_eq`
    /// against the resolved `Arc<ObjectStore>`s at transform time so distinct
    /// sessions, distinct cache-slot params, or replaced providers can never
    /// silently rebind payloads.
    InstanceLocal { scheme: String },
    /// Known remote store (S3, GCS, Azure, OSS, COS, GooseFS, TOS) matched by
    /// built-in backend kind, provider prefix, location-defining storage
    /// options (endpoint, region, virtual-hosted style, etc.), and dynamic
    /// provider ID.
    Remote {
        kind: BuiltinPhysicalStoreKind,
        store_prefix: String,
        location_options: Vec<(String, String)>,
        dynamic_accessor_id: Option<String>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum CandidateVerification {
    /// Deprecated `params.object_store`: exact injected `Arc` pointer and
    /// wrapper identity already verified by `BaseLocationKey`.
    ExactCustomStore,
    /// Local filesystem match requires either shared resolved `ObjectStore`
    /// handles (`Arc::ptr_eq`) or proven built-in local-provider provenance on
    /// both resolved stores with compatible local store prefixes.
    BuiltinLocal,
    /// Known remote match requires either shared resolved `ObjectStore` handles
    /// (`Arc::ptr_eq`) or proven provenance from the expected built-in remote
    /// provider with matching resolved `store_prefix`.
    BuiltinRemote {
        kind: BuiltinPhysicalStoreKind,
        store_prefix: String,
    },
    /// Instance-local or unrecognized scheme: requires exact `Arc::ptr_eq` on
    /// the resolved `ObjectStore`s or their inner backends.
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
    /// Exact `Arc` identity of `ObjectStoreParams::object_store_wrapper`.
    /// Wrappers can rewrite paths (e.g. `PrefixStore`), so wrapped bases only
    /// match when both sides use the same wrapper instance and store prefix.
    wrapper_ptr: Option<usize>,
    /// Exact `Arc` identity of `ObjectStoreParams::http_connector`, which can
    /// route cloud requests to distinct endpoints.
    http_connector_ptr: Option<usize>,
    /// Store prefix passed to `WrappingObjectStore::wrap` whenever
    /// `wrapper_ptr.is_some()`.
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

/// Maps a source table's storage bases (`None` for source primary, `Some(id)`
/// for registered bases) onto a target table's storage bases (`None` for target
/// primary, `Some(id)` for target registered bases) so managed blob descriptors
/// can be adopted into `target` without copying payloads.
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

        // Prefer an explicit registered base ID when `target` registers its own
        // primary root, so adopted descriptors stay pinned to primary storage
        // even when written into another `target_bases` destination.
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

#[cfg(test)]
mod tests {
    use super::*;
    use lance_io::object_store::StorageOptionsAccessor;

    #[test]
    fn store_identity_marks_instance_local_and_distinguishes_remote_endpoints() {
        let reg = Arc::new(ObjectStoreRegistry::default());
        let params = ObjectStoreParams::default();

        // Instance-local and custom-provider schemes require runtime `Arc::ptr_eq`
        // verification against the resolved `ObjectStore`s rather than trusting
        // URI/scheme equality alone.
        let mem = store_identity_for_uri(&reg, "memory://table", "memory", &params).unwrap();
        assert_eq!(mem.verification(), CandidateVerification::StorePtrEq);
        let custom = store_identity_for_uri(&reg, "custom://table", "custom", &params).unwrap();
        assert_eq!(custom.verification(), CandidateVerification::StorePtrEq);
        assert_ne!(mem, custom);

        let local = store_identity_for_uri(&reg, "file:///tmp/table", "file", &params).unwrap();
        assert_eq!(local.verification(), CandidateVerification::BuiltinLocal);

        // Different object_store_wrappers, wrapped vs unwrapped, and same wrapper
        // on different store prefixes must produce distinct location keys.
        #[derive(Debug)]
        struct NoopWrapper;
        impl lance_io::object_store::WrappingObjectStore for NoopWrapper {
            fn wrap(
                &self,
                _store_prefix: &str,
                original: Arc<dyn object_store::ObjectStore>,
            ) -> Arc<dyn object_store::ObjectStore> {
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
        let wrapper_a = Arc::new(NoopWrapper);
        let wrapper_b = Arc::new(NoopWrapper);
        let path = Path::from("table");
        let unwrapped_key = build_location_key(
            &reg,
            "file-object-store:///table",
            "file-object-store",
            &params,
            path.clone(),
        )
        .unwrap();
        let wrapped_a = build_location_key(
            &reg,
            "file-object-store:///table",
            "file-object-store",
            &ObjectStoreParams {
                object_store_wrapper: Some(wrapper_a.clone()),
                ..Default::default()
            },
            path.clone(),
        )
        .unwrap();
        let wrapped_a_same = build_location_key(
            &reg,
            "file-object-store:///table",
            "file-object-store",
            &ObjectStoreParams {
                object_store_wrapper: Some(wrapper_a.clone()),
                ..Default::default()
            },
            path.clone(),
        )
        .unwrap();
        let wrapped_a_file_scheme = build_location_key(
            &reg,
            "file:///table",
            "file",
            &ObjectStoreParams {
                object_store_wrapper: Some(wrapper_a),
                ..Default::default()
            },
            path.clone(),
        )
        .unwrap();
        let wrapped_b = build_location_key(
            &reg,
            "file-object-store:///table",
            "file-object-store",
            &ObjectStoreParams {
                object_store_wrapper: Some(wrapper_b),
                ..Default::default()
            },
            path,
        )
        .unwrap();
        assert_eq!(wrapped_a, wrapped_a_same);
        assert_ne!(wrapped_a, unwrapped_key);
        assert_ne!(wrapped_a, wrapped_b);
        assert_ne!(wrapped_a, wrapped_a_file_scheme);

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
            store_identity_for_uri(&reg, "s3://bucket/table", "s3", &params_ep_a),
            store_identity_for_uri(&reg, "s3://bucket/table", "s3", &params_ep_b),
            store_identity_for_uri(&reg, "s3://bucket/table", "s3", &params_ep_a_rotated_token),
        ) {
            assert_eq!(
                s3_a.verification(),
                CandidateVerification::BuiltinRemote {
                    kind: BuiltinPhysicalStoreKind::Aws,
                    store_prefix: "s3$bucket".to_string(),
                }
            );
            assert_ne!(s3_a, s3_b);
            assert_eq!(s3_a, s3_a_tok);
        }
    }
}
