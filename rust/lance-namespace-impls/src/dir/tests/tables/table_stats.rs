// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use arrow::array::record_batch;
use lance::dataset::WriteDestination;
use lance::dataset::mem_wal::DatasetMemWalExt;
use lance::dataset::transaction::Operation;
use lance::index::CreateIndexBuilder;
use lance_core::utils::testing::{ProxyObjectStore, ProxyObjectStorePolicy};
use lance_index::is_system_index;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use lance_io::object_store::{ObjectStoreProvider, WrappingObjectStore};
use lance_namespace::models::{GetTableStatsRequest, ListTableIndicesRequest};
use lance_table::format::Manifest;
use lance_table::io::commit::write_manifest_file_to_path;
use std::path::Path as StdPath;

#[derive(Debug)]
struct CountingDataFileReads(Arc<Mutex<ProxyObjectStorePolicy>>);

#[async_trait]
impl ObjectStoreProvider for CountingDataFileReads {
    async fn new_store(&self, base_path: Url, params: &ObjectStoreParams) -> Result<ObjectStore> {
        let mut store = FileStoreProvider.new_store(base_path, params).await?;
        store.apply_wrapper(self);
        Ok(store)
    }

    fn extract_path(&self, url: &Url) -> Result<Path> {
        FileStoreProvider.extract_path(url)
    }

    fn calculate_object_store_prefix(
        &self,
        url: &Url,
        storage_options: Option<&HashMap<String, String>>,
    ) -> Result<String> {
        FileStoreProvider.calculate_object_store_prefix(url, storage_options)
    }
}

impl WrappingObjectStore for CountingDataFileReads {
    fn wrap(&self, _: &str, store: Arc<dyn OSObjectStore>) -> Arc<dyn OSObjectStore> {
        Arc::new(ProxyObjectStore::new(store, self.0.clone()))
    }

    fn wrap_paginated(
        &self,
        _: &str,
        lister: Arc<dyn object_store::list::PaginatedListStore>,
    ) -> Option<Arc<dyn object_store::list::PaginatedListStore>> {
        Some(lister)
    }
}

pub(super) async fn assert_manifest_file_sizes(unknown_sizes: usize) {
    let (writer, temp_dir) = create_test_namespace().await;
    create_scalar_table(&writer, "items").await;
    let mut dataset = open_dataset(&writer, "items").await;
    append_scalar_version(&mut dataset, 100).await;
    let mut manifest = dataset.manifest().clone();
    assert_eq!(manifest.fragments.len(), 2);
    assert!(manifest.fragments.iter().all(|fragment| {
        fragment.files.len() == 1 && fragment.files[0].file_size_bytes.get().is_some()
    }));
    let expected_bytes = data_dir_size(&temp_dir);
    if unknown_sizes > 0 {
        Arc::make_mut(&mut manifest.fragments)[0].files[0].file_size_bytes = Default::default();
        rewrite_manifest(&dataset, &mut manifest).await;
    }

    let (reader, data_file_reads) = counting_reader(&temp_dir).await;
    let response = reader
        .get_table_stats(stats_request("items"))
        .await
        .unwrap();
    assert_eq!(
        data_file_reads.load(Ordering::Relaxed),
        unknown_sizes,
        "data-file HEAD and GET count"
    );
    assert_eq!(response.total_bytes, expected_bytes);
    assert_eq!(response.num_rows, 5);
    assert_eq!(response.fragment_stats.num_fragments, 2);
    assert_eq!(response.fragment_stats.num_small_fragments, 2);
}

#[tokio::test]
async fn test_get_table_stats_counts_logical_indices() {
    let (namespace, _temp_dir) = create_test_namespace().await;
    create_scalar_table(&namespace, "items").await;
    let mut dataset = open_dataset(&namespace, "items").await;
    append_scalar_version(&mut dataset, 100).await;
    append_scalar_version(&mut dataset, 200).await;

    let stats_request = stats_request("items");
    let stats = namespace
        .get_table_stats(stats_request.clone())
        .await
        .unwrap();
    assert_eq!(stats.fragment_stats.num_fragments, 3);
    assert_eq!(stats.num_indices, 0);

    dataset
        .initialize_mem_wal()
        .unsharded()
        .execute()
        .await
        .unwrap();
    let indices = dataset.load_indices().await.unwrap();
    assert_eq!(indices.len(), 1);
    assert!(is_system_index(&indices[0]));
    let stats = namespace
        .get_table_stats(stats_request.clone())
        .await
        .unwrap();
    assert_eq!(stats.num_indices, 0);

    let fragments = dataset.get_fragments();
    let mut segments = Vec::with_capacity(fragments.len());
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    for fragment in fragments {
        let segment = CreateIndexBuilder::new(&mut dataset, &["id"], IndexType::BTree, &params)
            .name("id_idx".to_owned())
            .fragments(vec![fragment.id() as u32])
            .execute_uncommitted()
            .await
            .unwrap();
        segments.push(segment);
    }
    dataset
        .commit_existing_index_segments("id_idx", "id", segments)
        .await
        .unwrap();

    let list_request = ListTableIndicesRequest {
        id: stats_request.id.clone(),
        ..Default::default()
    };
    let listed = namespace
        .list_table_indices(list_request.clone())
        .await
        .unwrap();
    assert_eq!(listed.indexes.len(), 1);
    assert_eq!(listed.indexes[0].index_name, "id_idx");
    assert_eq!(listed.indexes[0].num_segments, Some(3));
    let stats = namespace
        .get_table_stats(stats_request.clone())
        .await
        .unwrap();
    assert_eq!(stats.num_indices, 1);

    create_scalar_index(&namespace, "items", "second_id_idx").await;
    let listed = namespace.list_table_indices(list_request).await.unwrap();
    assert_eq!(listed.indexes.len(), 2);
    let stats = namespace.get_table_stats(stats_request).await.unwrap();
    assert_eq!(stats.num_indices, 2);
}

#[tokio::test]
async fn test_get_table_stats_counts_overlay_file_bytes() {
    let (writer, temp_dir) = create_test_namespace().await;
    create_scalar_table(&writer, "items").await;
    let mut dataset = open_dataset(&writer, "items").await;
    append_scalar_version(&mut dataset, 100).await;
    let (reader, reads) = counting_reader(&temp_dir).await;
    let before = reader
        .get_table_stats(stats_request("items"))
        .await
        .unwrap();
    assert_eq!(before.total_bytes, data_dir_size(&temp_dir));

    let dataset = write_overlay(dataset).await;
    let fragments = &dataset.manifest().fragments;
    assert_eq!(fragments.len(), 2);
    assert_eq!(fragments[0].overlays.len(), 1);
    assert!(fragments[1].overlays.is_empty());
    let file = &fragments[0].overlays[0].data_file;
    let overlay_bytes = std::fs::metadata(temp_dir.join("items.lance/data").join(&file.path))
        .unwrap()
        .len();
    assert!(overlay_bytes > 0);
    assert_eq!(file.file_size_bytes.get().unwrap().get(), overlay_bytes);

    let after = reader
        .get_table_stats(stats_request("items"))
        .await
        .unwrap();
    assert_eq!(
        reads.load(Ordering::Relaxed),
        0,
        "data-file HEAD and GET count"
    );
    assert_eq!(after.total_bytes - before.total_bytes, overlay_bytes as i64);
    assert_eq!(after.num_rows, 5);
    assert_eq!(after.fragment_stats.num_fragments, 2);
}

#[tokio::test]
async fn test_get_table_stats_counts_retained_bytes_after_column_drop() {
    let (namespace, temp_dir) = create_test_namespace().await;
    create_scalar_table(&namespace, "items").await;
    let mut dataset = open_dataset(&namespace, "items").await;
    let expected_bytes = data_dir_size(&temp_dir);
    dataset.drop_columns(&["name"]).await.unwrap();
    assert!(dataset.schema().field("name").is_none());

    let stats = namespace
        .get_table_stats(stats_request("items"))
        .await
        .unwrap();
    assert_eq!(stats.total_bytes, expected_bytes);
}

#[rstest]
#[case::lookup_succeeds(false)]
#[case::lookup_fails(true)]
#[tokio::test]
async fn test_get_table_stats_looks_up_external_overlay_size(#[case] is_file_missing: bool) {
    let (writer, temp_dir) = create_test_namespace().await;
    create_scalar_table(&writer, "items").await;
    let mut source = write_overlay(open_dataset(&writer, "items").await).await;
    let version = source.version().version;
    let clone_path = temp_dir.join("clone.lance");
    let clone = source
        .shallow_clone(clone_path.to_str().unwrap(), version, None)
        .await
        .unwrap();
    let mut manifest = clone.manifest().clone();
    let file = &mut Arc::make_mut(&mut manifest.fragments)[0].overlays[0].data_file;
    assert!(file.base_id.is_some());
    assert!(file.file_size_bytes.get().is_some());
    file.file_size_bytes = Default::default();
    if is_file_missing {
        file.path = "missing-overlay.lance".to_owned();
    }
    rewrite_manifest(&clone, &mut manifest).await;

    let (reader, reads) = counting_reader(&temp_dir).await;
    let stats = reader.get_table_stats(stats_request("clone")).await;
    if is_file_missing {
        let error = stats.unwrap_err();
        assert!(matches!(error, Error::Namespace { .. }), "{error}");
        assert!(
            error.to_string().contains("missing-overlay.lance"),
            "{error}"
        );
    } else {
        assert_eq!(stats.unwrap().total_bytes, data_dir_size(&temp_dir));
    }
    assert_eq!(
        reads.load(Ordering::Relaxed),
        1,
        "external data-file HEAD and GET count"
    );
}

async fn write_overlay(dataset: Dataset) -> Dataset {
    let dataset = Arc::new(dataset);
    let read_version = dataset.version().version;
    let field_id = dataset.schema().field("id").unwrap().id;
    let mut overlay = dataset
        .get_fragment(0)
        .unwrap()
        .write_overlay(&dataset.schema().project_by_ids(&[field_id], true))
        .await
        .unwrap();
    let values = record_batch!(("_rowaddr", UInt64, [0]), ("id", Int32, [42])).unwrap();
    overlay.write_batch(&values).await.unwrap();
    let group = overlay.finish().await.unwrap().unwrap();
    Dataset::commit(
        WriteDestination::Dataset(dataset),
        Operation::DataOverlay {
            groups: vec![group],
        },
        Some(read_version),
        None,
        None,
        Arc::new(Default::default()),
        false,
    )
    .await
    .unwrap()
}

async fn rewrite_manifest(dataset: &Dataset, manifest: &mut Manifest) {
    let store = dataset.object_store(None).await.unwrap();
    write_manifest_file_to_path(
        &store,
        manifest,
        None,
        &dataset.manifest_location().path,
        None,
    )
    .await
    .unwrap();
}

fn data_dir_size(root: &StdPath) -> i64 {
    std::fs::read_dir(root.join("items.lance/data"))
        .unwrap()
        .map(|entry| entry.unwrap().metadata().unwrap().len() as i64)
        .sum()
}

fn stats_request(table: &str) -> GetTableStatsRequest {
    let mut request = GetTableStatsRequest::new();
    request.id = Some(vec![table.to_owned()]);
    request
}

async fn counting_reader(root: &StdPath) -> (DirectoryNamespace, Arc<AtomicUsize>) {
    let data_file_reads = Arc::new(AtomicUsize::new(0));
    let count = data_file_reads.clone();
    let mut policy = ProxyObjectStorePolicy::new();
    policy.set_before_policy(
        "data file reads",
        Arc::new(move |method: &str, path: &Path| {
            if matches!(method, "get_opts" | "get_ranges")
                && path.as_ref().contains("/items.lance/data/")
                && path.extension() == Some("lance")
            {
                count.fetch_add(1, Ordering::Relaxed);
            }
            Ok(())
        }),
    );
    let registry = Arc::new(ObjectStoreRegistry::default());
    registry.insert(
        "file",
        Arc::new(CountingDataFileReads(Arc::new(Mutex::new(policy)))),
    );
    let reader = DirectoryNamespaceBuilder::new(root.to_str().unwrap())
        .session(Arc::new(Session::new(0, 0, registry)))
        .build()
        .await
        .unwrap();
    data_file_reads.store(0, Ordering::Relaxed);
    (reader, data_file_reads)
}
