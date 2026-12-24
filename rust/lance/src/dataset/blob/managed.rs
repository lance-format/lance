// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

#[cfg(test)]
use std::collections::HashSet;
use std::{
    collections::{BTreeSet, HashMap},
    sync::Arc,
};

use arrow_array::{ArrayRef, StructArray};
use arrow_schema::Field as ArrowField;
use lance_datafusion::utils::from_datafusion_stream;
use object_store::path::Path;

use super::locate::join_base_and_relative_path;
use crate::dataset::Dataset;
use lance_core::{Error, Result};
use lance_io::object_store::{ObjectStore, ObjectStoreRegistry};
use lance_io::stream::SendableRecordBatchStream;
use lance_table_runtime::blob::field_contains_blob;

#[cfg(test)]
async fn managed_references(
    dataset: &Dataset,
    scan: crate::dataset::scanner::Scanner,
) -> Result<HashSet<(Option<u32>, String)>> {
    let Some(stream) = blob_descriptor_stream(dataset, scan).await? else {
        return Ok(HashSet::new());
    };
    lance_table_runtime::blob::managed_references(&dataset.table_view().to_table(), stream, false)
        .await
}

pub(super) async fn blob_descriptor_stream(
    dataset: &Dataset,
    mut scan: crate::dataset::scanner::Scanner,
) -> Result<Option<SendableRecordBatchStream>> {
    let names = dataset
        .schema()
        .fields
        .iter()
        .filter(|field| field_contains_blob(field))
        .map(|field| field.name.as_str())
        .collect::<Vec<_>>();
    if names.is_empty() {
        return Ok(None);
    }
    scan.project(&names)?.with_row_address();
    Ok(Some(from_datafusion_stream(
        scan.try_into_stream().await?.into(),
    )))
}

/// Where a managed blob base sits relative to the dataset being cleaned.
#[derive(Clone)]
enum BaseResolution {
    Resolved(Arc<ObjectStore>, Path),
    /// Opened store is not the dataset being cleaned.
    Foreign,
    /// The base did not open.
    Unresolved,
}

/// Physical payload keys this cleanup owner may still reference.
/// A missing key means local identity could not be established.
///
/// Retained snapshots can protect a path through lineage when a base is
/// unavailable. Expired snapshots only verify paths on the owner's store
/// under their resolved root.
pub(in crate::dataset) async fn managed_paths(
    dataset: &Dataset,
    owner: &Dataset,
    owner_base_ids: &BTreeSet<Option<u32>>,
    references: &HashMap<(Option<u32>, String), u64>,
    retained: bool,
) -> Result<Vec<(Option<String>, Path, u64)>> {
    let local_root = tokio::sync::OnceCell::new();
    let retained_key =
        async |store: &ObjectStore, path: &Path| match store.resolve_local_reference(path).await {
            Ok(key) => key.and_then(|p| p.into_os_string().into_string().ok()),
            Err(error) => {
                tracing::warn!(%path, %error, "Cannot resolve retained local blob reference");
                None
            }
        };
    let base = &owner.table_state.base;
    let owner_store = &owner.table_state.object_store;
    // OpenDAL trims whitespace at the end of a key, so append the directory
    // before normalizing to preserve trailing spaces in the table name.
    let directories = [base.clone().join("_blobs"), base.clone().join("data")];
    let prefixes = directories
        .each_ref()
        .map(|dir| owner_store.object_key(dir));
    let in_scope = |key: &str| {
        prefixes.iter().any(|prefix| {
            key.strip_prefix(prefix.as_ref())
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
        })
    };
    let mut paths = Vec::with_capacity(references.len());
    let mut resolution_by_base = HashMap::new();
    let primary = primary_root(dataset, owner, retained);
    for (&(base_id, ref uri), &size) in references {
        let root = match base_id {
            Some(id) => {
                registered_root(
                    dataset,
                    owner,
                    id,
                    owner_base_ids,
                    retained,
                    &mut resolution_by_base,
                )
                .await?
            }
            None => primary.clone(),
        };
        match &root {
            BaseResolution::Resolved(store, root) => {
                let path = join_base_and_relative_path(root, uri)?;
                if !crate::dataset::cleanup::is_local_scheme(store.scheme()) {
                    // Each adapter decodes its own base and relative path.
                    let key = store.object_key(&path);
                    if in_scope(&key) {
                        paths.push((Some(key.into_owned()), path, size));
                        continue;
                    }
                } else if retained {
                    // A directory link below an unrelated local base can enter the
                    // owner's payload tree. Resolve it before rejecting the prefix.
                    let key = retained_key(store, &path).await;
                    let physical_base = local_root
                        .get_or_try_init(|| owner_store.canonicalize_local_path(base))
                        .await?;
                    match (physical_base, key) {
                        (Some(root), Some(key)) => {
                            let physical = std::path::Path::new(&key);
                            if physical.starts_with(root.join("_blobs"))
                                || physical.starts_with(root.join("data"))
                            {
                                paths.push((Some(key), path, size));
                                continue;
                            }
                        }
                        _ => {
                            paths.push((None, path, size));
                            continue;
                        }
                    }
                } else if in_scope(path.as_ref()) {
                    paths.push((
                        crate::dataset::cleanup::payload_key(store, &path).await?,
                        path,
                        size,
                    ));
                    continue;
                }
            }
            BaseResolution::Foreign => continue,
            BaseResolution::Unresolved => {}
        }
        if retained && owner_base_ids.contains(&base_id) {
            let path = join_base_and_relative_path(base, uri)?;
            if in_scope(&owner_store.object_key(&path)) {
                let key = if crate::dataset::cleanup::is_local_scheme(owner_store.scheme()) {
                    retained_key(owner_store, &path).await
                } else {
                    crate::dataset::cleanup::payload_key(owner_store, &path).await?
                };
                paths.push((key, path, size));
            }
        }
    }
    Ok(paths)
}

// Store prefixes can omit the endpoint. A possible match is sufficient to
// protect a live path, but only the same opened store proves prior ownership.
fn matches_store(
    registry: &ObjectStoreRegistry,
    owner: &ObjectStore,
    store: &ObjectStore,
    retained: bool,
) -> bool {
    Arc::ptr_eq(&owner.inner, &store.inner)
        || (retained && may_be_same_store(registry, owner, store.scheme(), &store.store_prefix))
}

fn primary_root(dataset: &Dataset, owner: &Dataset, retained: bool) -> BaseResolution {
    let registry = dataset.session.store_registry();
    if matches_store(
        registry.as_ref(),
        &owner.table_state.object_store,
        &dataset.table_state.object_store,
        retained,
    ) {
        BaseResolution::Resolved(
            dataset.table_state.object_store.clone(),
            dataset.table_state.base.clone(),
        )
    } else {
        BaseResolution::Foreign
    }
}

async fn registered_root(
    dataset: &Dataset,
    owner: &Dataset,
    base_id: u32,
    owner_base_ids: &BTreeSet<Option<u32>>,
    retained: bool,
    resolution_by_base: &mut HashMap<u32, BaseResolution>,
) -> Result<BaseResolution> {
    if let Some(root) = resolution_by_base.get(&base_id) {
        return Ok(root.clone());
    }
    let registry = dataset.session.store_registry();
    let root = match dataset.object_store(Some(base_id)).await {
        Ok(base_store) => {
            if !matches_store(
                registry.as_ref(),
                &owner.table_state.object_store,
                &base_store,
                retained,
            ) {
                BaseResolution::Foreign
            } else {
                let root = dataset
                    .manifest
                    .base_paths
                    .get(&base_id)
                    .ok_or_else(|| {
                        Error::invalid_input(format!(
                            "Managed blob references unknown base_id {base_id}"
                        ))
                    })?
                    .extract_path(registry)?;
                BaseResolution::Resolved(base_store, root)
            }
        }
        // An inherited base may be unavailable here. Fall back to lineage.
        Err(_) if owner_base_ids.contains(&Some(base_id)) => BaseResolution::Unresolved,
        Err(error) => return Err(error),
    };
    resolution_by_base.insert(base_id, root.clone());
    Ok(root)
}

/// Whether `owner` may be the store named by `scheme` and `prefix`.
///
/// `prefix` comes from the opened store and includes an Azure account.
/// An unknown provider or a prefix that is not `scheme$location` matches.
pub(in crate::dataset) fn may_be_same_store(
    registry: &ObjectStoreRegistry,
    owner: &ObjectStore,
    scheme: &str,
    prefix: &str,
) -> bool {
    if owner.store_prefix == prefix {
        return true;
    }
    let local = |scheme: &str| {
        matches!(
            scheme,
            "file" | "file-object-store" | "file+uring" | "file+direct"
        )
    };
    if local(owner.scheme()) && local(scheme) {
        return true;
    }
    if local(owner.scheme()) || local(scheme) {
        return false;
    }
    let Some(owner_provider) = registry.get_provider(owner.scheme()) else {
        return true;
    };
    let Some(provider) = registry.get_provider(scheme) else {
        return true;
    };
    if !Arc::ptr_eq(&owner_provider, &provider) {
        return false;
    }
    match (
        prefix_location(&owner.store_prefix, owner.scheme()),
        prefix_location(prefix, scheme),
    ) {
        (Some(owner_location), Some(location)) => owner_location == location,
        _ => true,
    }
}

fn prefix_location<'a>(prefix: &'a str, scheme: &str) -> Option<&'a str> {
    prefix.strip_prefix(scheme)?.strip_prefix('$')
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
/// [`BlobDescriptorArrayBuilder`](crate::blob::BlobDescriptorArrayBuilder) before writing.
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
/// # use lance::Dataset;
/// # async fn preserve(dataset: Arc<Dataset>, values: &StructArray, rows: &[u64], field: &Field) -> lance::Result<()> {
/// let prepared = lance::dataset::preserve_managed_descriptors(
///     &dataset, 0, values, rows, field, None,
/// ).await?;
/// # let _ = prepared;
/// # Ok(()) }
/// ```
pub async fn preserve_managed_descriptors(
    dataset: &Arc<Dataset>,
    field_id: u32,
    values: &StructArray,
    row_addrs: &[u64],
    field: &ArrowField,
    target_base_id: Option<u32>,
) -> Result<ArrayRef> {
    let table = dataset.table_view().to_table();
    Box::pin(lance_table_runtime::blob::preserve_managed_descriptors(
        &table,
        field_id,
        values,
        row_addrs,
        field,
        target_base_id,
    ))
    .await
}

/// Convert a scanned descriptor batch (with `_rowaddr`) from `source` into a
/// writer-prepared batch for `target` without downloading out-of-line managed payloads.
pub async fn prepare_blob_descriptors_for_target(
    source: &Arc<Dataset>,
    target: &Dataset,
    batch: arrow_array::RecordBatch,
    keep_row_addr: bool,
) -> Result<arrow_array::RecordBatch> {
    let plan = super::BlobV2BatchRewritePlan::try_new_for_target(
        source,
        target,
        batch.schema().as_ref(),
        keep_row_addr,
    )?;
    plan.transform_batch(source, batch).await
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::dataset::blob::test_util::{managed_blob_schema, unmanaged_blob_schema};
    use crate::{
        Dataset,
        blob::{BlobArrayBuilder, blob_field},
        dataset::WriteParams,
    };
    use arrow_array::RecordBatch;
    use arrow_array::RecordBatchIterator;
    use arrow_schema::Schema;
    use lance_arrow::{
        ARROW_EXT_NAME_KEY, BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY,
        BLOB_INLINE_SIZE_THRESHOLD_META_KEY, BLOB_V2_EXT_NAME,
    };
    use lance_core::datatypes::BlobKind;
    use lance_core::{Error, utils::tempfile::TempStrDir};
    use lance_file::version::LanceFileVersion;
    use lance_io::object_store::storage_options::StorageOptionsAccessor;
    use lance_io::object_store::{ObjectStore, ObjectStoreParams, ObjectStoreRegistry};
    use lance_table::feature_flags::Feature;
    use lance_table::format::BasePath;
    use rstest::rstest;
    use std::collections::HashMap;
    use std::sync::Arc;
    use uuid::Uuid;

    #[rstest]
    #[case::inline(6, BlobKind::Inline)]
    #[case::packed(16, BlobKind::Packed)]
    #[case::dedicated(32, BlobKind::Dedicated)]
    #[tokio::test]
    async fn managed_write_read(
        #[case] size: usize,
        #[case] kind: BlobKind,
        #[values(false, true)] enabled: bool,
        #[values(false, true)] maximum_base_id: bool,
        #[values(false, true)] primary_write: bool,
        #[values(LanceFileVersion::V2_2, LanceFileVersion::V2_3)] version: LanceFileVersion,
    ) {
        let test_dir = TempStrDir::default();
        let payload = vec![42u8; size];
        let mut blobs = BlobArrayBuilder::new(3);
        blobs.push_bytes(&payload).unwrap();
        blobs.push_bytes(b"").unwrap();
        blobs.push_null().unwrap();
        let field = blob_field("blob", true).with_metadata(HashMap::from([
            (ARROW_EXT_NAME_KEY.to_string(), BLOB_V2_EXT_NAME.to_string()),
            (
                BLOB_INLINE_SIZE_THRESHOLD_META_KEY.to_string(),
                "8".to_string(),
            ),
            (
                BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY.to_string(),
                "24".to_string(),
            ),
        ]));
        let schema = Arc::new(if enabled {
            Schema::new(vec![field])
        } else {
            unmanaged_blob_schema(vec![field])
        });
        let batch = RecordBatch::try_new(schema.clone(), vec![blobs.finish().unwrap()]).unwrap();
        let dataset = Arc::new(
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema),
                &test_dir,
                Some(WriteParams {
                    data_storage_version: Some(version),
                    initial_bases: maximum_base_id.then(|| {
                        vec![BasePath::new(
                            u32::MAX,
                            test_dir.to_string(),
                            Some("payload".to_string()),
                            true,
                        )]
                    }),
                    target_bases: (maximum_base_id && !primary_write).then_some(vec![u32::MAX]),
                    ..Default::default()
                }),
            )
            .await
            .unwrap(),
        );
        let flag = Feature::ManagedBlobs.test_mask();
        let expected_flags = if enabled { flag } else { 0 };
        assert_eq!(
            dataset.manifest.reader_feature_word() & flag,
            expected_flags
        );
        assert_eq!(
            dataset.manifest.writer_feature_word() & flag,
            expected_flags
        );
        for (_, uri) in managed_references(&dataset, dataset.scan()).await.unwrap() {
            assert!(uri.starts_with("_blobs/"), "{uri}");
            assert_eq!(uri.split('/').count(), 2);
            Uuid::parse_str(uri.trim_start_matches("_blobs/").trim_end_matches(".blob")).unwrap();
        }
        let id = (maximum_base_id && !primary_write).then_some(u32::MAX);
        assert_eq!(
            dataset.manifest.base_paths.len(),
            usize::from(maximum_base_id)
        );
        for fragment in dataset.get_fragments() {
            assert_eq!(fragment.metadata().files[0].base_id, id);
        }
        let values = dataset
            .take_blobs_by_indices(&[0, 1, 2], "blob")
            .await
            .unwrap();
        let kind = if enabled && kind != BlobKind::Inline {
            BlobKind::Managed
        } else {
            kind
        };
        assert_eq!(values[0].as_ref().unwrap().kind(), kind);
        assert_eq!(
            values[0].as_ref().unwrap().read().await.unwrap().as_ref(),
            payload
        );
        assert!(values[1].as_ref().unwrap().read().await.unwrap().is_empty());
        assert!(values[2].is_none());
        if kind == BlobKind::Managed
            && let Some(id) = id
        {
            let mut missing_base = dataset.as_ref().clone();
            let manifest = Arc::make_mut(&mut missing_base.manifest);
            // The data file lives at the dataset root even when the writer
            // selected an explicit base. Isolate the descriptor's base lookup.
            for fragment in Arc::make_mut(&mut manifest.fragments) {
                for file in fragment.referenced_lance_files_mut() {
                    file.base_id = None;
                }
            }
            manifest.base_paths.clear();
            let error = Arc::new(missing_base)
                .take_blobs_by_indices(&[0], "blob")
                .await
                .err()
                .unwrap();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(
                error.to_string().contains(&format!("unknown base_id {id}")),
                "{error}"
            );
        }
    }

    async fn opened_store(uri: &str, options: &[(&str, &str)]) -> Arc<ObjectStore> {
        let options = options
            .iter()
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .collect();
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                options,
            ))),
            ..Default::default()
        };
        ObjectStore::from_uri_and_params(Arc::new(ObjectStoreRegistry::default()), uri, &params)
            .await
            .unwrap()
            .0
    }

    #[tokio::test]
    async fn local_scheme_alias_names_one_store() {
        let registry = ObjectStoreRegistry::default();
        let owner = opened_store("file:///tmp/orders", &[]).await;
        let base = opened_store("file-object-store:///tmp/orders/_blobs", &[]).await;
        assert!(super::may_be_same_store(
            &registry,
            &owner,
            base.scheme(),
            &base.store_prefix
        ));
    }

    #[cfg(feature = "aws")]
    #[tokio::test]
    async fn distinct_buckets_are_different_stores() {
        let registry = ObjectStoreRegistry::default();
        let options = [
            ("region", "us-east-1"),
            ("aws_access_key_id", "test"),
            ("aws_secret_access_key", "test"),
        ];
        let owner = opened_store("s3://bucket-a/orders", &options).await;
        let same_bucket = opened_store("s3://bucket-a/orders/_blobs", &options).await;
        let other_bucket = opened_store("s3://bucket-b/orders/_blobs", &options).await;
        let dynamo_alias = opened_store("s3+ddb://bucket-a/orders/_blobs", &options).await;
        assert!(super::may_be_same_store(
            &registry,
            &owner,
            same_bucket.scheme(),
            &same_bucket.store_prefix
        ));
        assert!(!super::may_be_same_store(
            &registry,
            &owner,
            other_bucket.scheme(),
            &other_bucket.store_prefix
        ));
        assert!(super::may_be_same_store(
            &registry,
            &owner,
            dynamo_alias.scheme(),
            &dynamo_alias.store_prefix
        ));
    }

    #[cfg(feature = "azure")]
    #[tokio::test]
    async fn azure_account_comes_from_storage_options() {
        let registry = ObjectStoreRegistry::default();
        let owner = opened_store("az://container/orders", &[("account_name", "account-a")]).await;
        let same_account = opened_store(
            "az://container/orders/_blobs",
            &[("account_name", "account-a")],
        )
        .await;
        let other_account = opened_store(
            "az://container/orders/_blobs",
            &[("account_name", "account-b")],
        )
        .await;
        let scheme_alias = opened_store(
            "abfss://container/orders/_blobs",
            &[("account_name", "account-a")],
        )
        .await;
        assert_eq!(owner.store_prefix, "az$container@account-a");
        assert_eq!(same_account.store_prefix, "az$container@account-a");
        assert_eq!(other_account.store_prefix, "az$container@account-b");
        assert!(super::may_be_same_store(
            &registry,
            &owner,
            same_account.scheme(),
            &same_account.store_prefix
        ));
        assert!(!super::may_be_same_store(
            &registry,
            &owner,
            other_account.scheme(),
            &other_account.store_prefix
        ));
        assert!(super::may_be_same_store(
            &registry,
            &owner,
            scheme_alias.scheme(),
            &scheme_alias.store_prefix
        ));
    }

    /// Inspects the Lance 2.3 descriptor page of the sole data file for the blob column
    /// and returns `(page_buffer_count, zipped_addressing, child_compressions)`.
    async fn inspect_v23_blob_descriptor_page(
        dataset: &Dataset,
    ) -> (
        usize,
        lance_encoding::format::pb23::zipped_values::Addressing,
        Vec<lance_encoding::format::metadata::compressive_encoding::Compression>,
    ) {
        use lance_encoding::format::{metadata::compressive_encoding::Compression, pb23};
        use prost::Message;
        let frag = &dataset.get_fragments()[0];
        let file = &frag.metadata().files[0];
        let path = dataset
            .data_file_dir(file)
            .unwrap()
            .join(file.path.as_str());
        let store = dataset.object_store(file.base_id).await.unwrap();
        let scheduler = lance_io::scheduler::ScanScheduler::new(
            store.clone(),
            lance_io::scheduler::SchedulerConfig::max_bandwidth(&store),
        );
        let file_scheduler = scheduler
            .open_file(&path, &lance_io::utils::CachedFileSize::unknown())
            .await
            .unwrap();
        let meta = lance_file::reader::FileReader::read_all_metadata(&file_scheduler)
            .await
            .unwrap();
        let col = &meta.column_metadatas[0];
        assert_eq!(col.pages.len(), 1, "expected a single descriptor page");
        let page = &col.pages[0];
        let buf_count = page.buffer_offsets.len();
        let encoding_any = page
            .encoding
            .as_ref()
            .and_then(|e| e.location.as_ref())
            .and_then(|l| match l {
                lance_file::format::pbfile::encoding::Location::Direct(d) => {
                    prost_types::Any::decode(d.encoding.as_slice()).ok()
                }
                _ => None,
            })
            .expect("expected direct planar page encoding");
        let planar: pb23::PlanarLayout = encoding_any
            .to_msg()
            .expect("expected Lance 2.3 PlanarLayout");
        let pb23::value_plane::Codec::Zipped(zipped) = planar
            .values
            .as_ref()
            .and_then(|v| v.codec.as_ref())
            .expect("expected ZippedValues")
        else {
            panic!("expected ZippedValues on descriptor page, got {planar:?}");
        };
        let addressing = zipped.addressing.expect("expected addressing");
        let Some(Compression::VariablePackedStruct(packed)) = zipped
            .compression
            .as_ref()
            .and_then(|c| c.compression.as_ref())
        else {
            panic!("expected VariablePackedStruct compression");
        };
        let child_compressions = packed
            .fields
            .iter()
            .map(|f| {
                f.value
                    .as_ref()
                    .and_then(|v| v.compression.clone())
                    .expect("missing child compression")
            })
            .collect();
        (buf_count, addressing, child_compressions)
    }

    /// Checks cold range GETs and a zero-GET repeat of a single-row take on a small
    /// descriptor page, and verifies the blob payload read.
    async fn assert_descriptor_take_iops(
        uri: &str,
        row_idx: u64,
        expected: &[u8],
        expected_cold_iops: u64,
    ) {
        use crate::dataset::ReadParams;
        use crate::session::Session;
        use arrow_array::{Array, cast::AsArray};
        use futures::TryStreamExt;

        let session = Arc::new(Session::new(0, 0, Default::default()));
        let ds = Arc::new(
            crate::dataset::builder::DatasetBuilder::from_uri(uri)
                .with_read_params(ReadParams {
                    session: Some(session),
                    ..Default::default()
                })
                .load()
                .await
                .unwrap(),
        );
        let frag = &ds.get_fragments()[0];
        let data_file = &frag.metadata().files[0];
        let data_path = ds
            .data_file_dir(data_file)
            .unwrap()
            .join(data_file.path.as_str());
        let store = ds.object_store(data_file.base_id).await.unwrap();
        let scheduler = lance_io::scheduler::ScanScheduler::new(
            store.clone(),
            lance_io::scheduler::SchedulerConfig::max_bandwidth(&store),
        );
        // Use open_range_reader directly so tiny test files don't trigger SmallReader's
        // whole-file memory cache and we observe the real per-range GET count.
        let range_reader: Arc<dyn lance_io::traits::Reader> =
            Arc::from(store.open_range_reader(&data_path, None).await.unwrap());
        let file_scheduler = scheduler.open_reader(range_reader);
        let page_cache = Arc::new(lance_core::cache::LanceCache::with_capacity(
            16 * 1024 * 1024,
        ));
        let reader = lance_file::reader::FileReader::try_open(
            file_scheduler,
            None,
            Default::default(),
            &page_cache,
            lance_file::reader::FileReaderOptions::default(),
        )
        .await
        .unwrap();

        // Cold single-row take: fixed-width v2.3 needs 1 GET (0 rep_index); v2.2 needs 2 GETs.
        let _ = store.io_stats_incremental();
        let stream = reader
            .read_stream(
                lance_io::ReadBatchParams::Indices(arrow_array::UInt32Array::from(vec![
                    row_idx as u32,
                ])),
                1,
                1,
                lance_encoding::decoder::FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        let cold_stats = store.io_stats_incremental();
        assert_eq!(
            cold_stats.read_iops, expected_cold_iops,
            "Cold single-row descriptor take expected {expected_cold_iops} GET(s), got {}: {cold_stats:?}",
            cold_stats.read_iops
        );
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows(), 1);
        assert!(batches[0].column(0).as_struct().is_valid(0));

        // The first take fills the value tile, so the same take needs no descriptor I/O.
        let _ = store.io_stats_incremental();
        let warm_stream = reader
            .read_stream(
                lance_io::ReadBatchParams::Indices(arrow_array::UInt32Array::from(vec![
                    row_idx as u32,
                ])),
                1,
                1,
                lance_encoding::decoder::FilterExpression::no_filter(),
            )
            .await
            .unwrap();
        let warm_batches: Vec<RecordBatch> = warm_stream.try_collect().await.unwrap();
        let warm_stats = store.io_stats_incremental();
        assert_eq!(
            warm_stats.read_iops, 0,
            "Warm single-row descriptor take must hit the value tile cache: {warm_stats:?}"
        );
        assert_eq!(warm_batches, batches);

        // Also verify full Blob payload read through Dataset::take_blobs_by_indices.
        let taken = ds.take_blobs_by_indices(&[row_idx], "blob").await.unwrap();
        assert_eq!(
            taken[0].as_ref().unwrap().read().await.unwrap().as_ref(),
            expected
        );
    }

    #[tokio::test]
    async fn blob_v2_v23_adaptive_e2e_layouts_and_single_get_reads() {
        use crate::dataset::blob::test_util::{complete_blob_v2_array, complete_blob_v2_field};
        use arrow_array::{ListArray, StructArray};
        use arrow_buffer::{NullBuffer, OffsetBuffer};
        use arrow_schema::{DataType, Field as ArrowField};
        use lance_arrow::BLOB_PACK_FILE_SIZE_THRESHOLD_META_KEY;
        use lance_encoding::format::{
            metadata::compressive_encoding::Compression, pb23::zipped_values::Addressing,
        };

        // 1. Pure Inline (4 rows -> BitsPerValue(128) = 16 B/row, 1 buffer, 0 rep_index, 1 GET).
        {
            let dir = TempStrDir::default();
            let mut builder = BlobArrayBuilder::new(4);
            let payloads = [b"aa".as_slice(), b"bbb", b"cccc", b"ddddd"];
            for p in payloads {
                builder.push_bytes(p).unwrap();
            }
            let field = blob_field("blob", false).with_metadata(HashMap::from([
                (ARROW_EXT_NAME_KEY.to_string(), BLOB_V2_EXT_NAME.to_string()),
                (
                    BLOB_INLINE_SIZE_THRESHOLD_META_KEY.to_string(),
                    "64".to_string(),
                ),
            ]));
            let schema = Arc::new(managed_blob_schema(vec![field]));
            let batch =
                RecordBatch::try_new(schema.clone(), vec![builder.finish().unwrap()]).unwrap();
            let ds = Arc::new(
                Dataset::write(
                    RecordBatchIterator::new(vec![Ok(batch)], schema),
                    &dir,
                    Some(WriteParams {
                        data_storage_version: Some(LanceFileVersion::V2_3),
                        ..Default::default()
                    }),
                )
                .await
                .unwrap(),
            );

            let (buf_count, addressing, children) = inspect_v23_blob_descriptor_page(&ds).await;
            assert_eq!(buf_count, 1, "Inline page must have 0 rep_index");
            assert_eq!(addressing, Addressing::BitsPerValue(128));
            assert!(matches!(children[0], Compression::Constant(_)));
            assert!(matches!(children[1], Compression::Flat(_)));
            assert!(matches!(children[2], Compression::Flat(_)));
            assert!(matches!(children[3], Compression::Constant(_)));
            assert!(matches!(children[4], Compression::Constant(_)));
            assert_descriptor_take_iops(&dir, 2, payloads[2], 1).await;

            // Out-of-order batch take and full scan.
            let taken = ds
                .take_blobs_by_indices(&[3, 0, 2, 1], "blob")
                .await
                .unwrap();
            for (blob, expected) in
                taken
                    .iter()
                    .zip([payloads[3], payloads[0], payloads[2], payloads[1]])
            {
                assert_eq!(
                    blob.as_ref().unwrap().read().await.unwrap().as_ref(),
                    expected
                );
            }
            let scanned = ds.scan().try_into_batch().await.unwrap();
            assert_eq!(scanned.num_rows(), 4);
        }

        // 2. Single-pack Managed (4 rows -> BitsPerValue(128) = 16 B/row, uri = Constant(48B), 1 GET).
        {
            let dir = TempStrDir::default();
            let mut builder = BlobArrayBuilder::new(4);
            let payloads: Vec<Vec<u8>> = (0_u8..4).map(|i| vec![i + 10; 16 + i as usize]).collect();
            for p in &payloads {
                builder.push_bytes(p).unwrap();
            }
            let field = blob_field("blob", false).with_metadata(HashMap::from([
                (ARROW_EXT_NAME_KEY.to_string(), BLOB_V2_EXT_NAME.to_string()),
                (
                    BLOB_INLINE_SIZE_THRESHOLD_META_KEY.to_string(),
                    "4".to_string(),
                ),
                (
                    BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY.to_string(),
                    "1024".to_string(),
                ),
                (
                    BLOB_PACK_FILE_SIZE_THRESHOLD_META_KEY.to_string(),
                    "4096".to_string(),
                ),
            ]));
            let schema = Arc::new(managed_blob_schema(vec![field]));
            let batch =
                RecordBatch::try_new(schema.clone(), vec![builder.finish().unwrap()]).unwrap();
            let ds = Arc::new(
                Dataset::write(
                    RecordBatchIterator::new(vec![Ok(batch)], schema),
                    &dir,
                    Some(WriteParams {
                        data_storage_version: Some(LanceFileVersion::V2_3),
                        ..Default::default()
                    }),
                )
                .await
                .unwrap(),
            );

            let (buf_count, addressing, children) = inspect_v23_blob_descriptor_page(&ds).await;
            assert_eq!(buf_count, 1);
            assert_eq!(addressing, Addressing::BitsPerValue(128));
            assert!(matches!(children[0], Compression::Constant(_)));
            assert!(matches!(children[4], Compression::Constant(_)));
            assert_descriptor_take_iops(&dir, 1, &payloads[1], 1).await;
        }

        // 3. Multi-pack Managed (pack threshold = 40B -> 2 rows per 48B pack file so both
        //    position and pack URI vary -> BitsPerValue(512) = 64 B/row, uri = Variable(Range(32, 0, 48)), 1 GET).
        {
            let dir = TempStrDir::default();
            let mut builder = BlobArrayBuilder::new(4);
            let payloads: Vec<Vec<u8>> = (0_u8..4).map(|i| vec![i + 20; 16 + i as usize]).collect();
            for p in &payloads {
                builder.push_bytes(p).unwrap();
            }
            let field = blob_field("blob", false).with_metadata(HashMap::from([
                (ARROW_EXT_NAME_KEY.to_string(), BLOB_V2_EXT_NAME.to_string()),
                (
                    BLOB_INLINE_SIZE_THRESHOLD_META_KEY.to_string(),
                    "4".to_string(),
                ),
                (
                    BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY.to_string(),
                    "1024".to_string(),
                ),
                (
                    BLOB_PACK_FILE_SIZE_THRESHOLD_META_KEY.to_string(),
                    "40".to_string(),
                ),
            ]));
            let schema = Arc::new(managed_blob_schema(vec![field]));
            let batch =
                RecordBatch::try_new(schema.clone(), vec![builder.finish().unwrap()]).unwrap();
            let ds = Arc::new(
                Dataset::write(
                    RecordBatchIterator::new(vec![Ok(batch)], schema),
                    &dir,
                    Some(WriteParams {
                        data_storage_version: Some(LanceFileVersion::V2_3),
                        ..Default::default()
                    }),
                )
                .await
                .unwrap(),
            );

            let (buf_count, addressing, children) = inspect_v23_blob_descriptor_page(&ds).await;
            assert_eq!(buf_count, 1);
            assert_eq!(addressing, Addressing::BitsPerValue(512));
            assert!(matches!(children[0], Compression::Constant(_)));
            assert!(matches!(children[4], Compression::Variable(_)));
            assert_descriptor_take_iops(&dir, 3, &payloads[3], 1).await;
        }

        // 4. Dedicated Managed (48B UUID) WITH NULLs:
        //    blob.rs zero placeholders must not pollute sampling -> BitsPerValue(448) = 56 B/row, 1 GET.
        {
            let dir = TempStrDir::default();
            let mut builder = BlobArrayBuilder::new(5);
            let p0 = vec![1_u8; 32];
            let p2 = vec![2_u8; 40];
            let p4 = vec![3_u8; 48];
            builder.push_bytes(&p0).unwrap();
            builder.push_null().unwrap();
            builder.push_bytes(&p2).unwrap();
            builder.push_null().unwrap();
            builder.push_bytes(&p4).unwrap();
            let field = blob_field("blob", true).with_metadata(HashMap::from([
                (ARROW_EXT_NAME_KEY.to_string(), BLOB_V2_EXT_NAME.to_string()),
                (
                    BLOB_INLINE_SIZE_THRESHOLD_META_KEY.to_string(),
                    "4".to_string(),
                ),
                (
                    BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY.to_string(),
                    "16".to_string(),
                ),
            ]));
            let schema = Arc::new(managed_blob_schema(vec![field]));
            let batch =
                RecordBatch::try_new(schema.clone(), vec![builder.finish().unwrap()]).unwrap();
            let ds = Arc::new(
                Dataset::write(
                    RecordBatchIterator::new(vec![Ok(batch)], schema),
                    &dir,
                    Some(WriteParams {
                        data_storage_version: Some(LanceFileVersion::V2_3),
                        ..Default::default()
                    }),
                )
                .await
                .unwrap(),
            );

            let (buf_count, addressing, children) = inspect_v23_blob_descriptor_page(&ds).await;
            assert_eq!(
                buf_count, 1,
                "Nullable dedicated managed page must have 0 rep_index"
            );
            assert_eq!(addressing, Addressing::BitsPerValue(448));
            assert!(matches!(children[0], Compression::Constant(_)));
            assert!(matches!(children[1], Compression::Constant(_)));
            assert!(matches!(children[2], Compression::Flat(_)));
            assert!(matches!(children[3], Compression::Constant(_)));
            assert!(matches!(children[4], Compression::Variable(_)));
            assert_descriptor_take_iops(&dir, 2, &p2, 1).await;

            let taken = ds
                .take_blobs_by_indices(&[4, 1, 0, 3, 2], "blob")
                .await
                .unwrap();
            assert_eq!(
                taken[0].as_ref().unwrap().read().await.unwrap().as_ref(),
                p4
            );
            assert!(taken[1].is_none());
            assert_eq!(
                taken[2].as_ref().unwrap().read().await.unwrap().as_ref(),
                p0
            );
            assert!(taken[3].is_none());
            assert_eq!(
                taken[4].as_ref().unwrap().read().await.unwrap().as_ref(),
                p2
            );
        }

        // 5. External equal-length URIs (with size == 0, lossless whole-object resolution)
        //    and External variable-length URIs.
        {
            let dir = TempStrDir::default();
            let ext_dir = std::path::Path::new(dir.as_str()).join("ext");
            std::fs::create_dir_all(&ext_dir).unwrap();
            let ext_base_uri = format!("file://{}", ext_dir.display());
            let f0 = ext_dir.join("img_0001.bin");
            let f1 = ext_dir.join("img_0002.bin");
            let f2 = ext_dir.join("img_0003.bin");
            std::fs::write(&f0, b"ext_zero_payload_0").unwrap();
            std::fs::write(&f1, b"ext_zero_payload_11").unwrap();
            std::fs::write(&f2, b"ext_zero_payload_222").unwrap();

            // 5a: Equal-length external URIs mapped to registered base ("img_000X.bin" = 12 B <= 64 B)
            //     with whole-object size == 0 (`None` position/size in logical input).
            let eq_arr = complete_blob_v2_array(
                vec![None, None, None],
                vec![
                    Some(format!("file://{}", f0.display())),
                    Some(format!("file://{}", f1.display())),
                    Some(format!("file://{}", f2.display())),
                ],
                vec![None, None, None],
                vec![None, None, None],
                None,
            );
            let schema = Arc::new(Schema::new(vec![complete_blob_v2_field("blob", false)]));
            let batch = RecordBatch::try_new(schema.clone(), vec![eq_arr]).unwrap();
            let eq_dir = TempStrDir::default();
            let ds = Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema),
                &eq_dir,
                Some(WriteParams {
                    data_storage_version: Some(LanceFileVersion::V2_3),
                    initial_bases: Some(vec![BasePath::new(
                        1,
                        ext_base_uri.clone(),
                        Some("ext".to_string()),
                        false,
                    )]),
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            let (buf_count, addressing, children) = inspect_v23_blob_descriptor_page(&ds).await;
            assert_eq!(buf_count, 1);
            // kind=Const(3), position=Const(0), size=Const(0), blob_id=Const(1), uri=Range(32, 0, 12) => 96 bits.
            assert_eq!(addressing, Addressing::BitsPerValue(96));
            assert!(matches!(children[0], Compression::Constant(_)));
            assert!(matches!(children[1], Compression::Constant(_)));
            assert!(matches!(children[2], Compression::Constant(_)));
            assert!(matches!(children[3], Compression::Constant(_)));
            assert!(matches!(children[4], Compression::Variable(_)));
            assert_descriptor_take_iops(&eq_dir, 1, b"ext_zero_payload_11", 1).await;

            // 5b: Variable-length external URIs -> kind=Constant(External), outer BitsPerOffset.
            let flong = ext_dir.join("img_much_longer_filename_0004.bin");
            std::fs::write(&flong, b"ext_var_long").unwrap();
            let var_arr = complete_blob_v2_array(
                vec![None, None],
                vec![
                    Some(format!("file://{}", f0.display())),
                    Some(format!("file://{}", flong.display())),
                ],
                vec![None, None],
                vec![None, None],
                None,
            );
            let var_schema = Arc::new(Schema::new(vec![complete_blob_v2_field("blob", false)]));
            let var_batch = RecordBatch::try_new(var_schema.clone(), vec![var_arr]).unwrap();
            let var_dir = TempStrDir::default();
            let var_ds = Arc::new(
                Dataset::write(
                    RecordBatchIterator::new(vec![Ok(var_batch)], var_schema),
                    &var_dir,
                    Some(WriteParams {
                        data_storage_version: Some(LanceFileVersion::V2_3),
                        initial_bases: Some(vec![BasePath::new(
                            1,
                            ext_base_uri,
                            Some("ext".to_string()),
                            false,
                        )]),
                        ..Default::default()
                    }),
                )
                .await
                .unwrap(),
            );
            let (var_buf_count, var_addr, var_children) =
                inspect_v23_blob_descriptor_page(&var_ds).await;
            assert_eq!(var_buf_count, 2);
            assert!(matches!(var_addr, Addressing::BitsPerOffset(_)));
            assert!(matches!(var_children[0], Compression::Constant(_)));
            let var_taken = var_ds.take_blobs_by_indices(&[1, 0], "blob").await.unwrap();
            assert_eq!(
                var_taken[0]
                    .as_ref()
                    .unwrap()
                    .read()
                    .await
                    .unwrap()
                    .as_ref(),
                b"ext_var_long"
            );
            assert_eq!(
                var_taken[1]
                    .as_ref()
                    .unwrap()
                    .read()
                    .await
                    .unwrap()
                    .as_ref(),
                b"ext_zero_payload_0"
            );
        }

        // 6. Multi-Base ManagedWithBase (2 registered bases written across fragments -> fixed-width!).
        {
            let dir = TempStrDir::default();
            let bases = TempStrDir::default();
            let base1_dir = std::path::Path::new(bases.as_str()).join("base1");
            let base2_dir = std::path::Path::new(bases.as_str()).join("base2");
            std::fs::create_dir_all(&base1_dir).unwrap();
            std::fs::create_dir_all(&base2_dir).unwrap();
            let field = blob_field("blob", false).with_metadata(HashMap::from([
                (ARROW_EXT_NAME_KEY.to_string(), BLOB_V2_EXT_NAME.to_string()),
                (
                    BLOB_INLINE_SIZE_THRESHOLD_META_KEY.to_string(),
                    "4".to_string(),
                ),
                (
                    BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY.to_string(),
                    "16".to_string(),
                ),
            ]));
            let schema = Arc::new(managed_blob_schema(vec![field]));
            let mut b1 = BlobArrayBuilder::new(2);
            let p1a = vec![7_u8; 32];
            let p1b = vec![8_u8; 40];
            b1.push_bytes(&p1a).unwrap();
            b1.push_bytes(&p1b).unwrap();
            let batch1 = RecordBatch::try_new(schema.clone(), vec![b1.finish().unwrap()]).unwrap();
            let ds = Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch1)], schema.clone()),
                &dir,
                Some(WriteParams {
                    data_storage_version: Some(LanceFileVersion::V2_3),
                    initial_bases: Some(vec![
                        BasePath::new(
                            1,
                            format!("file://{}", base1_dir.display()),
                            Some("b1".to_string()),
                            true,
                        ),
                        BasePath::new(
                            2,
                            format!("file://{}", base2_dir.display()),
                            Some("b2".to_string()),
                            true,
                        ),
                    ]),
                    target_bases: Some(vec![1]),
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            let (buf_count, addressing, _) = inspect_v23_blob_descriptor_page(&ds).await;
            assert_eq!(buf_count, 1);
            assert_eq!(addressing, Addressing::BitsPerValue(448));

            let mut b2 = BlobArrayBuilder::new(2);
            let p2a = vec![9_u8; 32];
            let p2b = vec![10_u8; 40];
            b2.push_bytes(&p2a).unwrap();
            b2.push_bytes(&p2b).unwrap();
            let batch2 = RecordBatch::try_new(schema.clone(), vec![b2.finish().unwrap()]).unwrap();
            let ds = Arc::new(
                Dataset::write(
                    RecordBatchIterator::new(vec![Ok(batch2)], schema),
                    &dir,
                    Some(WriteParams {
                        mode: crate::dataset::WriteMode::Append,
                        data_storage_version: Some(LanceFileVersion::V2_3),
                        target_bases: Some(vec![2]),
                        ..Default::default()
                    }),
                )
                .await
                .unwrap(),
            );
            let taken = ds
                .take_blobs_by_indices(&[3, 0, 2, 1], "blob")
                .await
                .unwrap();
            assert_eq!(
                taken[0].as_ref().unwrap().read().await.unwrap().as_ref(),
                p2b
            );
            assert_eq!(
                taken[1].as_ref().unwrap().read().await.unwrap().as_ref(),
                p1a
            );
            assert_eq!(
                taken[2].as_ref().unwrap().read().await.unwrap().as_ref(),
                p2a
            );
            assert_eq!(
                taken[3].as_ref().unwrap().read().await.unwrap().as_ref(),
                p1b
            );
        }

        // 7. Nested Struct<Blob> and List<Blob> on v2.3.
        {
            let dir = TempStrDir::default();
            let b_field = blob_field("b", true).with_metadata(HashMap::from([
                (ARROW_EXT_NAME_KEY.to_string(), BLOB_V2_EXT_NAME.to_string()),
                (
                    BLOB_INLINE_SIZE_THRESHOLD_META_KEY.to_string(),
                    "4".to_string(),
                ),
                (
                    BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY.to_string(),
                    "16".to_string(),
                ),
            ]));
            let mut sb = BlobArrayBuilder::new(3);
            sb.push_bytes(vec![11_u8; 32]).unwrap();
            sb.push_null().unwrap();
            sb.push_bytes(vec![12_u8; 40]).unwrap();
            let nested_struct_fields = arrow_schema::Fields::from(vec![b_field.clone()]);
            let nested_struct: arrow_array::ArrayRef = Arc::new(
                StructArray::try_new(
                    nested_struct_fields.clone(),
                    vec![sb.finish().unwrap()],
                    Some(NullBuffer::from(vec![true, false, true])),
                )
                .unwrap(),
            );

            let mut lb = BlobArrayBuilder::new(3);
            lb.push_bytes(vec![21_u8; 32]).unwrap();
            lb.push_bytes(vec![22_u8; 40]).unwrap();
            lb.push_bytes(vec![23_u8; 48]).unwrap();
            let list_item = Arc::new(b_field);
            let nested_list: arrow_array::ArrayRef = Arc::new(
                ListArray::try_new(
                    list_item.clone(),
                    OffsetBuffer::new(vec![0_i32, 2, 2, 3].into()),
                    lb.finish().unwrap(),
                    Some(NullBuffer::from(vec![true, false, true])),
                )
                .unwrap(),
            );

            let schema = Arc::new(managed_blob_schema(vec![
                ArrowField::new("s", DataType::Struct(nested_struct_fields), true),
                ArrowField::new("l", DataType::List(list_item), true),
            ]));
            let batch =
                RecordBatch::try_new(schema.clone(), vec![nested_struct, nested_list]).unwrap();
            let ds = Arc::new(
                Dataset::write(
                    RecordBatchIterator::new(vec![Ok(batch)], schema),
                    &dir,
                    Some(WriteParams {
                        data_storage_version: Some(LanceFileVersion::V2_3),
                        ..Default::default()
                    }),
                )
                .await
                .unwrap(),
            );
            let scanned = ds.scan().try_into_batch().await.unwrap();
            assert_eq!(scanned.num_rows(), 3);

            // Verify Struct<Blob> parent validity and valid child descriptors.
            use arrow_array::{Array, cast::AsArray};
            let s_col = scanned["s"].as_struct();
            assert!(s_col.is_valid(0));
            assert!(s_col.is_null(1));
            assert!(s_col.is_valid(2));
            let s_blob = s_col.column_by_name("b").unwrap().as_struct();
            assert!(s_blob.is_valid(0));
            assert!(s_blob.is_valid(2));
            let s_kinds = s_blob
                .column_by_name("kind")
                .unwrap()
                .as_primitive::<arrow_array::types::UInt8Type>();
            let s_sizes = s_blob
                .column_by_name("size")
                .unwrap()
                .as_primitive::<arrow_array::types::UInt64Type>();
            let s_uris = s_blob
                .column_by_name("blob_uri")
                .unwrap()
                .as_string::<i32>();
            assert_eq!(s_kinds.value(0), BlobKind::Managed as u8);
            assert_eq!(s_kinds.value(2), BlobKind::Managed as u8);
            assert_eq!(s_sizes.value(0), 32);
            assert_eq!(s_sizes.value(2), 40);
            assert_eq!(s_uris.value(0).len(), 48);
            assert_eq!(s_uris.value(2).len(), 48);

            // Verify List<Blob> validity, offsets, and element descriptors.
            let l_col = scanned["l"].as_list::<i32>();
            assert!(l_col.is_valid(0));
            assert!(l_col.is_null(1));
            assert!(l_col.is_valid(2));
            assert_eq!(l_col.value_offsets(), &[0, 2, 2, 3]);
            let l_vals = l_col.values().as_struct();
            assert_eq!(l_vals.len(), 3);
            let l_kinds = l_vals
                .column_by_name("kind")
                .unwrap()
                .as_primitive::<arrow_array::types::UInt8Type>();
            let l_sizes = l_vals
                .column_by_name("size")
                .unwrap()
                .as_primitive::<arrow_array::types::UInt64Type>();
            let l_uris = l_vals
                .column_by_name("blob_uri")
                .unwrap()
                .as_string::<i32>();
            for (idx, expected_size) in [(0, 32_u64), (1, 40), (2, 48)] {
                assert!(l_vals.is_valid(idx));
                assert_eq!(l_kinds.value(idx), BlobKind::Managed as u8);
                assert_eq!(l_sizes.value(idx), expected_size);
                assert_eq!(l_uris.value(idx).len(), 48);
            }
        }

        // 8. v2.2 regression check: dedicated managed blob file written in v2.2 keeps 2 buffers (rep_index).
        {
            let dir = TempStrDir::default();
            let mut builder = BlobArrayBuilder::new(3);
            builder.push_bytes(vec![1_u8; 32]).unwrap();
            builder.push_bytes(vec![2_u8; 40]).unwrap();
            builder.push_bytes(vec![3_u8; 48]).unwrap();
            let field = blob_field("blob", false).with_metadata(HashMap::from([
                (ARROW_EXT_NAME_KEY.to_string(), BLOB_V2_EXT_NAME.to_string()),
                (
                    BLOB_INLINE_SIZE_THRESHOLD_META_KEY.to_string(),
                    "4".to_string(),
                ),
                (
                    BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY.to_string(),
                    "16".to_string(),
                ),
            ]));
            let schema = Arc::new(managed_blob_schema(vec![field]));
            let batch =
                RecordBatch::try_new(schema.clone(), vec![builder.finish().unwrap()]).unwrap();
            let ds = Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema),
                &dir,
                Some(WriteParams {
                    data_storage_version: Some(LanceFileVersion::V2_2),
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            let frag = &ds.get_fragments()[0];
            let path = ds
                .table_state
                .base
                .clone()
                .join(crate::dataset::DATA_DIR)
                .join(frag.metadata().files[0].path.as_str());
            let store = ds.table_state.object_store.clone();
            let scheduler = lance_io::scheduler::ScanScheduler::new(
                store.clone(),
                lance_io::scheduler::SchedulerConfig::max_bandwidth(&store),
            );
            let file_scheduler = scheduler
                .open_file(&path, &lance_io::utils::CachedFileSize::unknown())
                .await
                .unwrap();
            let meta = lance_file::reader::FileReader::read_all_metadata(&file_scheduler)
                .await
                .unwrap();
            assert_eq!(
                meta.column_metadatas[0].pages[0].buffer_offsets.len(),
                2,
                "v2.2 writer must remain unchanged with 2 buffers (values + rep_index)"
            );
            assert_descriptor_take_iops(&dir, 1, &[2_u8; 40], 2).await;
        }
    }
}
