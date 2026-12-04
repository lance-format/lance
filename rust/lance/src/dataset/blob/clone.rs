// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Copy Managed payloads and rebind descriptors for an independent deep clone.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::{
    Array, ArrayRef, GenericListArray, RecordBatch, StringArray, StructArray, UInt8Array,
    UInt32Array,
};
use arrow_schema::DataType;
use futures::{StreamExt, TryStreamExt, future, stream};
use lance_core::datatypes::{BlobHandling, BlobKind, Field};
use lance_core::{Error, ROW_ADDR, Result};
use lance_io::object_store::ObjectStore;
use lance_table::feature_flags::MANAGED_BLOBS_META_KEY;
use lance_table::format::{Fragment, Manifest};
use object_store::path::Path;
use uuid::Uuid;

use super::locate::{BlobV2DescriptorColumns, join_base_and_relative_path};
use super::managed::{field_contains_blob, managed_references};
use crate::dataset::optimize::BlobV2BatchRewritePlan;
use crate::dataset::{BLOBS_DIR, Dataset, deep_clone_copy_parallelism_for_stores};

pub type BlobCopies = HashMap<(Option<u32>, String), String>;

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
        let columns = BlobV2DescriptorColumns {
            descriptions: values,
            kinds: column("kind")?.as_primitive(),
            positions: column("position")?.as_primitive(),
            sizes: column("blob_size")?.as_primitive(),
            blob_ids: column("blob_id")?.as_primitive(),
            blob_uris: column("uri")?.as_string(),
        };
        let mut ids = columns.blob_ids.iter().collect::<Vec<_>>();
        let mut kinds = columns.kinds.values().to_vec();
        let mut uris = Vec::with_capacity(values.len());
        for (row, id) in ids.iter_mut().enumerate() {
            let uri = columns.blob_uris.value(row);
            if !columns.is_null_blob(row)
                && matches!(
                    BlobKind::try_from(columns.kinds.value(row))?,
                    BlobKind::Managed | BlobKind::ManagedWithBase
                )
                && let Some(replacement) =
                    copies.get(&(columns.managed_base_id(row), uri.to_string()))
            {
                *id = None;
                kinds[row] = BlobKind::Managed as u8;
                uris.push(Some(replacement.as_str()));
            } else {
                uris.push(columns.blob_uris.is_valid(row).then_some(uri));
            }
        }
        let arrays = values
            .fields()
            .iter()
            .zip(values.columns())
            .map(|(field, array)| -> ArrayRef {
                match field.name().as_str() {
                    "kind" => Arc::new(UInt8Array::new(
                        kinds.clone().into(),
                        columns.kinds.nulls().cloned(),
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
    source: Arc<Dataset>,
    target: Arc<Dataset>,
) -> Result<Vec<Fragment>> {
    let fields = source
        .schema()
        .fields
        .iter()
        .filter(|field| field_contains_blob(field))
        .collect::<Vec<_>>();
    let mut updated = Vec::new();
    if copies.is_empty() || fields.is_empty() {
        return Ok(updated);
    }
    for fragment in source.get_fragments() {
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
            .get_fragment(fragment.id())
            .ok_or_else(|| Error::internal("Managed rewrite target fragment is missing"))?;
        let mut updater = destination_fragment
            .updater(
                Some(&projection),
                Some((write_schema, target.schema().clone())),
                Some(64),
                Some(BlobHandling::BlobsDescriptions),
            )
            .await?;
        updater.allow_external_blob_outside_bases();
        while let Some(batch) = updater.next().await? {
            let plan = BlobV2BatchRewritePlan::try_new(
                source.schema(),
                batch.schema().as_ref(),
                false,
                true,
            )?;
            let prepared = plan.transform_batch(&source, batch.clone()).await?;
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
        updated.push(fragment);
    }
    Ok(updated)
}

async fn copy_managed_blobs(
    source: &Dataset,
    target_store: &ObjectStore,
    target_base: &Path,
    references: HashSet<(Option<u32>, String)>,
    parallelism: usize,
) -> Result<BlobCopies> {
    stream::iter(references)
        .map(|(id, uri)| async move {
            let path = join_base_and_relative_path(&source.blob_base_path(id)?, &uri)?;
            let target_uri = if id.is_none() {
                uri.clone()
            } else {
                format!("{BLOBS_DIR}/{}.blob", Uuid::new_v4())
            };
            let target_path = join_base_and_relative_path(target_base, &target_uri)?;
            source
                .object_store(id)
                .await?
                .copy_bulk(&path, target_store, &target_path)
                .await?;
            Ok::<_, Error>(id.map(|_| ((id, uri), target_uri)))
        })
        .buffer_unordered(parallelism)
        .try_filter_map(|copy| future::ready(Ok(copy)))
        .try_collect()
        .await
}

pub async fn prepare_blob_columns(
    source: &Dataset,
    store: &ObjectStore,
    base: &Path,
) -> Result<BlobCopies> {
    let parallelism = deep_clone_copy_parallelism_for_stores(&source.object_store, store)?;
    let references = managed_references(source, source.scan(), true).await?;
    copy_managed_blobs(source, store, base, references, parallelism).await
}

pub async fn rewrite_copied_blob_columns(
    source: Arc<Dataset>,
    store: Arc<ObjectStore>,
    base: Path,
    uri: &str,
    manifest: &mut Manifest,
    copies: &BlobCopies,
) -> Result<()> {
    let mut target = source.as_ref().clone();
    target.object_store = store;
    target.base = base;
    target.uri = uri.to_string();
    target.base_object_stores = Default::default();
    target.manifest = Arc::new(manifest.clone());
    let target = Arc::new(target);
    let rewritten = rewrite_blob_columns(copies, source, target).await?;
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

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    };
    use std::time::Duration;

    use arrow_array::{RecordBatchIterator, record_batch};
    use arrow_schema::Schema as ArrowSchema;
    use lance_core::utils::testing::{ProxyObjectStore, ProxyObjectStorePolicy};
    use lance_file::version::LanceFileVersion;
    use object_store::ObjectStoreExt;
    use object_store::throttle::{ThrottleConfig, ThrottledStore};
    use tokio::sync::Notify;

    use crate::dataset::write::{DEFAULT_COMMIT_TIMEOUT, WriteParams};
    use crate::{BlobArrayBuilder, BlobFieldOptions, blob_field_with_options};

    use super::*;

    #[tokio::test(start_paused = true)]
    async fn test_blob_copy_precedes_the_commit_timeout() {
        let schema = Arc::new(ArrowSchema::new_with_metadata(
            vec![blob_field_with_options(
                "blob",
                false,
                BlobFieldOptions::default()
                    .with_inline_size_threshold(0)
                    .with_dedicated_size_threshold(NonZeroUsize::new(1).unwrap()),
            )],
            HashMap::from([(MANAGED_BLOBS_META_KEY.to_string(), "true".to_string())]),
        ));
        let mut blobs = BlobArrayBuilder::new(1);
        blobs.push_bytes(b"clone payload").unwrap();
        let batch = RecordBatch::try_new(schema.clone(), vec![blobs.finish().unwrap()]).unwrap();
        let mut source = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            "memory://",
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert!(source.manifest.has_managed_blobs());
        let copy_started = Arc::new(Notify::new());
        let notification = copy_started.clone();
        let mut policy = ProxyObjectStorePolicy::new();
        policy.set_before_policy(
            "blob-copy-start",
            Arc::new(move |method, path| {
                if method == "get_opts" && path.as_ref().contains("_blobs/") {
                    notification.notify_one();
                }
                Ok(())
            }),
        );
        let mut store = source.object_store.as_ref().clone();
        store.inner = Arc::new(ProxyObjectStore::new(
            Arc::new(ThrottledStore::new(
                store.inner.clone(),
                ThrottleConfig {
                    wait_get_per_call: Duration::from_millis(10),
                    ..Default::default()
                },
            )),
            Arc::new(Mutex::new(policy)),
        ));
        source.object_store = Arc::new(store);
        let version = source.version().version;
        let (cloned, ()) = tokio::join!(
            source.deep_clone("memory:///blob_clone", version, None),
            async {
                tokio::time::timeout(Duration::from_secs(60), copy_started.notified())
                    .await
                    .unwrap();
                tokio::time::advance(DEFAULT_COMMIT_TIMEOUT + Duration::from_secs(1)).await;
            }
        );
        let cloned = Arc::new(cloned.unwrap());
        let copied = cloned.take_blobs_by_indices(&[0], "blob").await.unwrap();
        assert_eq!(
            copied[0].as_ref().unwrap().read().await.unwrap().as_ref(),
            b"clone payload"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn test_managed_blob_copies_are_bounded_and_independent() {
        let batch = record_batch!(("id", Int32, [1])).unwrap();
        let schema = batch.schema();
        let mut source = Dataset::write(
            RecordBatchIterator::new([Ok(batch)], schema),
            "memory://",
            None,
        )
        .await
        .unwrap();
        let references: HashSet<_> = (0..8)
            .map(|id| (None, format!("_blobs/{id}.blob")))
            .collect();
        for (_, uri) in &references {
            source
                .object_store
                .inner
                .put(&Path::from(uri.as_str()), uri.clone().into())
                .await
                .unwrap();
        }

        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let mut policy = ProxyObjectStorePolicy::new();
        let current = active.clone();
        let maximum = peak.clone();
        policy.set_obj_meta_policy(
            "copy-concurrency",
            Arc::new(move |method, meta| {
                if method == "head" && meta.location.as_ref().starts_with("_blobs/") {
                    let count = current.fetch_add(1, Ordering::SeqCst) + 1;
                    maximum.fetch_max(count, Ordering::SeqCst);
                } else if method == "head" && meta.location.as_ref().starts_with("clone/_blobs/") {
                    current.fetch_sub(1, Ordering::SeqCst);
                }
                Ok(meta)
            }),
        );
        let policy = Arc::new(Mutex::new(policy));
        let mut store = source.object_store.as_ref().clone();
        store.inner = Arc::new(ProxyObjectStore::new(
            Arc::new(ThrottledStore::new(
                store.inner.clone(),
                ThrottleConfig {
                    wait_get_per_call: Duration::from_millis(10),
                    ..Default::default()
                },
            )),
            policy.clone(),
        ));
        source.object_store = Arc::new(store);
        let mut target = source.clone();
        target.base = Path::from("clone");

        let copies = copy_managed_blobs(
            &source,
            &target.object_store,
            &target.base,
            references.clone(),
            3,
        )
        .await
        .unwrap();
        assert!(copies.is_empty());
        assert_eq!(active.load(Ordering::SeqCst), 0);
        assert_eq!(peak.load(Ordering::SeqCst), 3);

        policy.lock().unwrap().set_before_policy(
            "copy-error",
            Arc::new(|method, path| {
                if method == "get_opts" && path.as_ref().starts_with("_blobs/") {
                    return Err(Error::io("managed Blob copy fixture failure"));
                }
                Ok(())
            }),
        );
        let error = copy_managed_blobs(
            &source,
            &target.object_store,
            &target.base,
            references.clone(),
            3,
        )
        .await
        .unwrap_err();
        assert!(matches!(error, Error::IO { .. }));
        assert!(
            error
                .to_string()
                .contains("managed Blob copy fixture failure")
        );
        policy.lock().unwrap().clear_before_policy("copy-error");

        for (_, uri) in references {
            source
                .object_store
                .inner
                .delete(&Path::from(uri.as_str()))
                .await
                .unwrap();
            let copied = target
                .object_store
                .inner
                .get(&join_base_and_relative_path(&target.base, &uri).unwrap())
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap();
            assert_eq!(copied.as_ref(), uri.as_bytes());
        }
    }
}
