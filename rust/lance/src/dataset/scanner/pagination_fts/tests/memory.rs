// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::fmt::{self, Display, Formatter};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use datafusion::error::Result as DataFusionResult;
use datafusion::execution::memory_pool::{
    GreedyMemoryPool, MemoryLimit, MemoryPool, MemoryReservation,
};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use lance_core::utils::testing::{ProxyObjectStore, ProxyObjectStorePolicy};
use lance_file::version::LanceFileVersion;
use lance_io::object_store::{ObjectStoreParams, WrappingObjectStore};
use object_store::ObjectStore;
use object_store::list::PaginatedListStore;

use crate::blob::{BlobArrayBuilder, blob_field};
use crate::dataset::builder::DatasetBuilder;

use super::*;

#[derive(Debug)]
struct PagePool {
    inner: GreedyMemoryPool,
    fts_bytes: AtomicUsize,
}

impl Display for PagePool {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Display::fmt(&self.inner, f)
    }
}

impl MemoryPool for PagePool {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        self.inner.grow(reservation, additional);
        if reservation.consumer().name() == "FTS search" {
            self.fts_bytes.fetch_add(additional, Ordering::SeqCst);
        }
    }

    fn try_grow(&self, reservation: &MemoryReservation, additional: usize) -> DataFusionResult<()> {
        self.inner.try_grow(reservation, additional)?;
        if reservation.consumer().name() == "FTS search" {
            self.fts_bytes.fetch_add(additional, Ordering::SeqCst);
        }
        Ok(())
    }

    fn shrink(&self, reservation: &MemoryReservation, bytes: usize) {
        self.inner.shrink(reservation, bytes);
        if reservation.consumer().name() == "FTS search" {
            self.fts_bytes.fetch_sub(bytes, Ordering::SeqCst);
        }
    }

    fn reserved(&self) -> usize {
        self.inner.reserved()
    }

    fn memory_limit(&self) -> MemoryLimit {
        self.inner.memory_limit()
    }
}

#[derive(Debug)]
struct ObserveBlobReads {
    pool: Arc<PagePool>,
    observations: Arc<Mutex<Vec<usize>>>,
}

impl WrappingObjectStore for ObserveBlobReads {
    fn wrap(&self, _prefix: &str, store: Arc<dyn ObjectStore>) -> Arc<dyn ObjectStore> {
        store
    }

    fn wrap_external_blob(
        &self,
        _prefix: &str,
        _unwrapped: Arc<dyn ObjectStore>,
        store: Arc<dyn ObjectStore>,
    ) -> Arc<dyn ObjectStore> {
        let pool = self.pool.clone();
        let observations = self.observations.clone();
        let mut policy = ProxyObjectStorePolicy::new();
        policy.set_before_policy(
            "observe_blob_reads",
            Arc::new(move |method, _| {
                if matches!(method, "get_opts" | "get_ranges") {
                    observations
                        .lock()
                        .unwrap()
                        .push(pool.fts_bytes.load(Ordering::SeqCst));
                }
                Ok(())
            }),
        );
        Arc::new(ProxyObjectStore::new(store, Arc::new(Mutex::new(policy))))
    }

    fn wrap_paginated(
        &self,
        _prefix: &str,
        store: Arc<dyn PaginatedListStore>,
    ) -> Option<Arc<dyn PaginatedListStore>> {
        Some(store)
    }
}

#[tokio::test]
async fn mixed_fts_page_keeps_winners_reserved_during_blob_hydration() {
    const PAGE_SIZE: usize = 3;
    const BLOB: &[u8] = b"external FTS page payload";
    init_mock_clock();
    let temp = tempfile::tempdir().unwrap();
    let payload_path = temp.path().join("payload.bin");
    std::fs::write(&payload_path, BLOB).unwrap();
    let payload_uri = url::Url::from_file_path(payload_path).unwrap().to_string();
    let dataset_uri = temp.path().join("dataset");
    let dataset_uri = dataset_uri.to_str().unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
        blob_field("payload", false),
    ]));
    let batch = |start: i32| {
        let mut builder = BlobArrayBuilder::new(2);
        for _ in 0..2 {
            builder.push_uri(payload_uri.clone()).unwrap();
        }
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![start, start + 1])),
                Arc::new(StringArray::from(vec!["common term"; 2])),
                builder.finish().unwrap(),
            ],
        )
        .unwrap();
        RecordBatchIterator::new([Ok(batch)], schema.clone())
    };
    let params = WriteParams {
        data_storage_version: Some(LanceFileVersion::V2_2),
        allow_external_blob_outside_bases: true,
        ..Default::default()
    };
    let mut dataset = Dataset::write(batch(0), dataset_uri, Some(params.clone()))
        .await
        .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    Dataset::write(
        batch(2),
        dataset_uri,
        Some(WriteParams {
            mode: WriteMode::Append,
            ..params
        }),
    )
    .await
    .unwrap();
    // The wrapper below observes hydration of an unregistered external blob.
    let dataset_builder =
        DatasetBuilder::from_uri(dataset_uri).with_allow_external_blob_outside_bases(true);
    let dataset = dataset_builder.clone().load().await.unwrap();
    assert_eq!(
        dataset.unindexed_fragments("text_idx").await.unwrap().len(),
        1
    );
    let dataset = Arc::new(dataset);
    let query = FullTextSearchQuery::new_query(FtsQuery::Match(
        MatchQuery::new("common".to_owned()).with_column(Some("text".to_owned())),
    ));
    let page = async |dataset: Arc<Dataset>, context: Arc<TaskContext>| {
        let mut scanner = dataset.scan();
        scanner
            .full_text_search(query.clone())
            .unwrap()
            .blob_handling(BlobHandling::AllBinary)
            .project(&["id", "payload"])
            .unwrap()
            .with_row_address();
        let resolved = scanner
            .resolve_full_text_search_query(&query)
            .await
            .unwrap();
        let req = PageRequest::new(NonZeroUsize::new(PAGE_SIZE).unwrap()).with_max_page_bytes(1024);
        let result = Box::pin(scanner.execute_fts_search_after_page(
            &scanner,
            &resolved,
            &req,
            PAGE_SIZE,
            0,
            None,
            dataset.manifest().version,
            &dataset.snapshot_identity().unwrap(),
            "test-fts-blob-page".to_owned(),
            None,
            scanner.execution_options(),
            context,
        ))
        .await
        .unwrap();
        let schema = result.schema();
        let metadata = result.metadata_handle();
        let batches: Vec<RecordBatch> = result.try_collect().await.unwrap();
        (
            arrow_select::concat::concat_batches(&schema, &batches).unwrap(),
            metadata.metadata().unwrap().next_page_token.clone(),
        )
    };
    let (expected, expected_token) = page(dataset.clone(), Arc::new(TaskContext::default())).await;
    assert!(expected_token.is_some());
    assert_eq!(expected.num_rows(), PAGE_SIZE);
    assert_eq!(
        expected["id"].as_primitive::<Int32Type>().values().as_ref(),
        &[0, 1, 2]
    );

    let pool = Arc::new(PagePool {
        inner: GreedyMemoryPool::new(2 * 1024 * 1024),
        fts_bytes: AtomicUsize::new(0),
    });
    let observations = Arc::new(Mutex::new(Vec::new()));
    let observed_dataset = dataset_builder
        .with_base_store_params(
            &payload_uri,
            ObjectStoreParams {
                object_store_wrapper: Some(Arc::new(ObserveBlobReads {
                    pool: pool.clone(),
                    observations: observations.clone(),
                })),
                ..Default::default()
            },
        )
        .load()
        .await
        .unwrap();
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(pool.clone())
        .build()
        .unwrap();
    let (batch, token) = page(
        Arc::new(observed_dataset),
        Arc::new(TaskContext::default().with_runtime(Arc::new(runtime))),
    )
    .await;
    assert_eq!(batch, expected);
    assert_eq!(token, expected_token);
    let payload = batch["payload"].as_binary::<i64>();
    assert!((0..PAGE_SIZE).all(|row| payload.value(row) == BLOB));
    let winner_bytes = PAGE_SIZE * (size_of::<u64>() + size_of::<f32>());
    let observations = observations.lock().unwrap();
    assert!(
        !observations.is_empty(),
        "the external payload must be read"
    );
    assert!(
        observations
            .iter()
            .all(|&observed| observed == winner_bytes),
        "winner reservation at each payload read: {observations:?}"
    );
    assert_eq!(pool.reserved(), 0);
    assert_eq!(pool.fts_bytes.load(Ordering::SeqCst), 0);
}
