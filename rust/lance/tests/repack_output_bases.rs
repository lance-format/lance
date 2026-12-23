// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::fmt;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use arrow_array::{
    FixedSizeListArray, Float32Array, Int64Array, RecordBatch, RecordBatchIterator, StringArray,
    cast::AsArray, types::Int64Type,
};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use futures::stream::BoxStream;
use lance::Dataset;
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::optimize::{
    CompactionMode, CompactionOptions, RepackFileSpec, RepackFragmentRequest,
    RepackPlanWithOutputBases, execute_repack_plan_with_output_bases,
    plan_repack_columns_with_output_bases,
};
use lance::dataset::{WriteMode, WriteParams};
use lance::index::DatasetIndexExt;
use lance_core::Error as LanceError;
use lance_derive::async_trait;
use lance_index::{IndexType, scalar::ScalarIndexParams};
use lance_io::object_store::{ObjectStore as LanceObjectStore, ObjectStoreParams};
use lance_io::storage::{
    BackendWrapper, CopyOptions, Error as ObjectStoreError, GetOptions, GetResult, ListResult,
    MultipartUpload, ObjectMeta, PaginatedListOptions, PaginatedListResult, Path as ObjPath,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions, Result as OSResult,
    StorageBackend,
};
use lance_table::format::{BasePath, IndexMetadata, Manifest, Transaction};
use lance_table::io::commit::{
    CommitError, CommitHandler, ConditionalPutCommitHandler, ManifestLocation,
    ManifestNamingScheme, ManifestWriter,
};

#[derive(Debug, Default)]
struct CountingStore {
    inner: Option<Arc<dyn StorageBackend>>,
    reads: Arc<AtomicUsize>,
    fail_put_at: Option<usize>,
    puts: Arc<AtomicUsize>,
}

impl fmt::Display for CountingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CountingStore")
    }
}

#[async_trait]
impl StorageBackend for CountingStore {
    async fn put_opts(
        &self,
        location: &ObjPath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> OSResult<PutResult> {
        let idx = self.puts.fetch_add(1, Ordering::SeqCst);
        if self.fail_put_at == Some(idx) {
            return Err(ObjectStoreError::Generic {
                store: "CountingStore",
                source: "injected mid-write put failure".into(),
            });
        }
        self.inner
            .as_ref()
            .unwrap()
            .put_opts(location, payload, opts)
            .await
    }

    async fn put_multipart_opts(
        &self,
        location: &ObjPath,
        opts: PutMultipartOptions,
    ) -> OSResult<Box<dyn MultipartUpload>> {
        let idx = self.puts.fetch_add(1, Ordering::SeqCst);
        if self.fail_put_at == Some(idx) {
            return Err(ObjectStoreError::Generic {
                store: "CountingStore",
                source: "injected mid-write multipart failure".into(),
            });
        }
        self.inner
            .as_ref()
            .unwrap()
            .put_multipart_opts(location, opts)
            .await
    }

    async fn get_opts(&self, location: &ObjPath, options: GetOptions) -> OSResult<GetResult> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.inner
            .as_ref()
            .unwrap()
            .get_opts(location, options)
            .await
    }

    async fn get_ranges(&self, location: &ObjPath, ranges: &[Range<u64>]) -> OSResult<Vec<Bytes>> {
        self.reads.fetch_add(ranges.len(), Ordering::SeqCst);
        self.inner
            .as_ref()
            .unwrap()
            .get_ranges(location, ranges)
            .await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, OSResult<ObjPath>>,
    ) -> BoxStream<'static, OSResult<ObjPath>> {
        self.inner.as_ref().unwrap().delete_stream(locations)
    }

    fn list(&self, prefix: Option<&ObjPath>) -> BoxStream<'static, OSResult<ObjectMeta>> {
        self.inner.as_ref().unwrap().list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&ObjPath>,
        offset: &ObjPath,
    ) -> BoxStream<'static, OSResult<ObjectMeta>> {
        self.inner
            .as_ref()
            .unwrap()
            .list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(&self, prefix: Option<&ObjPath>) -> OSResult<ListResult> {
        self.inner
            .as_ref()
            .unwrap()
            .list_with_delimiter(prefix)
            .await
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: PaginatedListOptions,
    ) -> OSResult<PaginatedListResult> {
        self.inner
            .as_ref()
            .unwrap()
            .list_paginated(prefix, options)
            .await
    }

    async fn copy_opts(&self, from: &ObjPath, to: &ObjPath, options: CopyOptions) -> OSResult<()> {
        self.inner
            .as_ref()
            .unwrap()
            .copy_opts(from, to, options)
            .await
    }

    async fn rename_opts(
        &self,
        from: &ObjPath,
        to: &ObjPath,
        options: RenameOptions,
    ) -> OSResult<()> {
        self.inner
            .as_ref()
            .unwrap()
            .rename_opts(from, to, options)
            .await
    }
}

#[derive(Debug)]
struct CountingWrapper {
    reads: Arc<AtomicUsize>,
    fail_put_at: Option<usize>,
    puts: Arc<AtomicUsize>,
}

impl CountingWrapper {
    fn read_counter(reads: Arc<AtomicUsize>) -> Self {
        Self {
            reads,
            fail_put_at: None,
            puts: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn fail_on_put(fail_put_at: usize) -> Self {
        Self {
            reads: Arc::new(AtomicUsize::new(0)),
            fail_put_at: Some(fail_put_at),
            puts: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl BackendWrapper for CountingWrapper {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        Arc::new(CountingStore {
            inner: Some(original),
            reads: self.reads.clone(),
            fail_put_at: self.fail_put_at,
            puts: self.puts.clone(),
        })
    }
}

#[derive(Debug, Default)]
struct AmbiguousTimeoutCommitHandler {
    fail_commits: AtomicBool,
}

#[async_trait]
impl CommitHandler for AmbiguousTimeoutCommitHandler {
    async fn commit(
        &self,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        base_path: &ObjPath,
        object_store: &LanceObjectStore,
        manifest_writer: ManifestWriter,
        naming_scheme: ManifestNamingScheme,
        transaction: Option<Transaction>,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        if self.fail_commits.load(Ordering::SeqCst) {
            return Err(CommitError::OtherError(LanceError::io(
                "simulated ambiguous manifest timeout".to_string(),
            )));
        }
        ConditionalPutCommitHandler
            .commit(
                manifest,
                indices,
                base_path,
                object_store,
                manifest_writer,
                naming_scheme,
                transaction,
            )
            .await
    }
}

fn doc_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("document_id", DataType::Int64, false),
        Field::new("collection", DataType::Utf8, false),
        Field::new("quality", DataType::Float32, false),
        Field::new(
            "embedding",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
            false,
        ),
        Field::new("full_text", DataType::Utf8, false),
        Field::new("raw_metadata", DataType::Utf8, false),
    ]))
}

fn make_doc_batch(schema: &Arc<Schema>, start_id: i64, count: usize) -> RecordBatch {
    let mut ids = Vec::with_capacity(count);
    let mut cols = Vec::with_capacity(count);
    let mut qualities = Vec::with_capacity(count);
    let mut vecs = Vec::with_capacity(count * 4);
    let mut texts = Vec::with_capacity(count);
    let mut metas = Vec::with_capacity(count);
    for i in 0..count {
        let id = start_id + i as i64;
        ids.push(id);
        cols.push(if id % 2 == 0 { "manuals" } else { "tickets" });
        qualities.push(0.5 + (i as f32) * 0.1);
        vecs.extend_from_slice(&[1.0, i as f32 * 0.05, 0.0, 0.0]);
        texts.push(format!("full_text_payload_for_doc_{id}"));
        metas.push(format!("{{\"doc\":{id}}}"));
    }
    let embedding = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Float32, true)),
        4,
        Arc::new(Float32Array::from(vecs)),
        None,
    )
    .unwrap();
    RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(StringArray::from(cols)),
            Arc::new(Float32Array::from(qualities)),
            Arc::new(embedding),
            Arc::new(StringArray::from(texts)),
            Arc::new(StringArray::from(metas)),
        ],
    )
    .unwrap()
}

async fn scan_all_rows_ordered(ds: &Dataset) -> RecordBatch {
    let batch = ds.scan().try_into_batch().await.unwrap();
    let indices =
        arrow_ord::sort::sort_to_indices(batch.column_by_name("document_id").unwrap(), None, None)
            .unwrap();
    let columns = batch
        .columns()
        .iter()
        .map(|col| arrow_select::take::take(col.as_ref(), &indices, None).unwrap())
        .collect();
    RecordBatch::try_new(batch.schema(), columns).unwrap()
}

fn count_lance_files(base_dir: &Path) -> usize {
    let data_dir = base_dir.join("data");
    let Ok(entries) = std::fs::read_dir(data_dir) else {
        return 0;
    };
    entries
        .filter_map(Result::ok)
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "lance"))
        .count()
}

fn split_columns(ds: &Dataset) -> (Vec<i32>, Vec<i32>) {
    let hot_cols = vec![
        ds.schema().field("document_id").unwrap().id,
        ds.schema().field("collection").unwrap().id,
        ds.schema().field("quality").unwrap().id,
        ds.schema().field("embedding").unwrap().id,
    ];
    let cold_cols = vec![
        ds.schema().field("full_text").unwrap().id,
        ds.schema().field("raw_metadata").unwrap().id,
    ];
    (hot_cols, cold_cols)
}

#[tokio::test]
async fn repack_columns_splits_hot_cold_bases_with_zero_cold_reads_on_hot_projection() {
    let tmp = tempfile::tempdir().unwrap();
    let root_uri = format!("file://{}", tmp.path().join("root").display());
    let hot_uri = format!("file://{}", tmp.path().join("hot_base").display());
    let cold_uri = format!("file://{}", tmp.path().join("cold_base").display());

    let schema = doc_schema();

    // Write 2 single-file fragments on primary storage, delete 1 row, and add a ZoneMap index.
    let batch0 = make_doc_batch(&schema, 0, 5);
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch0)], schema.clone()),
        &root_uri,
        Some(WriteParams {
            initial_bases: Some(vec![
                BasePath::new(1, hot_uri.clone(), Some("hot".into()), true),
                BasePath::new(2, cold_uri.clone(), Some("cold".into()), false),
            ]),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let batch1 = make_doc_batch(&schema, 5, 5);
    ds.append(
        RecordBatchIterator::new(vec![Ok(batch1)], schema.clone()),
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.delete("document_id = 0").await.unwrap();
    ds.create_index(
        &["quality"],
        IndexType::Scalar,
        Some("quality_zm".into()),
        &ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::ZoneMap),
        false,
    )
    .await
    .unwrap();

    let pre_repack_version = ds.version().version;
    let pre_repack_rows = scan_all_rows_ordered(&ds).await;
    let pre_index = ds.load_indices_by_name("quality_zm").await.unwrap();
    assert_eq!(pre_index.len(), 1);
    let pre_frag_ids: Vec<u64> = ds.fragments().iter().map(|f| f.id).collect();
    assert_eq!(pre_frag_ids.len(), 2);

    let (hot_cols, cold_cols) = split_columns(&ds);

    // Validation rejects unregistered base IDs, duplicate columns, and unsupported options.
    assert!(
        plan_repack_columns_with_output_bases(
            &ds,
            vec![RepackFragmentRequest {
                fragment_id: pre_frag_ids[0],
                files: vec![RepackFileSpec {
                    columns: hot_cols.clone(),
                    output_base_id: Some(99),
                }],
            }],
            CompactionOptions::default(),
        )
        .is_err()
    );
    assert!(
        plan_repack_columns_with_output_bases(
            &ds,
            vec![RepackFragmentRequest {
                fragment_id: pre_frag_ids[0],
                files: vec![
                    RepackFileSpec {
                        columns: vec![hot_cols[0]],
                        output_base_id: Some(1),
                    },
                    RepackFileSpec {
                        columns: vec![hot_cols[0]],
                        output_base_id: Some(2),
                    },
                ],
            }],
            CompactionOptions::default(),
        )
        .is_err()
    );
    for unsupported in [
        CompactionOptions {
            compaction_mode: Some(CompactionMode::ForceBinaryCopy),
            ..Default::default()
        },
        CompactionOptions {
            max_source_fragments: Some(1),
            ..Default::default()
        },
        CompactionOptions {
            max_source_rows: Some(100),
            ..Default::default()
        },
        CompactionOptions {
            max_source_bytes: Some(1024),
            ..Default::default()
        },
        CompactionOptions {
            num_threads: Some(2),
            ..Default::default()
        },
        CompactionOptions {
            max_bytes_per_file: Some(1024),
            ..Default::default()
        },
        CompactionOptions {
            batch_size: Some(0),
            ..Default::default()
        },
    ] {
        let valid_req = vec![RepackFragmentRequest {
            fragment_id: pre_frag_ids[0],
            files: vec![
                RepackFileSpec {
                    columns: hot_cols.clone(),
                    output_base_id: Some(1),
                },
                RepackFileSpec {
                    columns: cold_cols.clone(),
                    output_base_id: Some(2),
                },
            ],
        }];
        assert!(
            plan_repack_columns_with_output_bases(&ds, valid_req, unsupported).is_err(),
            "unsupported repack option should be rejected explicitly"
        );
    }

    // Plan full hot/cold split for both fragments so the original combined files are dropped.
    let requests: Vec<_> = pre_frag_ids
        .iter()
        .map(|&fragment_id| RepackFragmentRequest {
            fragment_id,
            files: vec![
                RepackFileSpec {
                    columns: hot_cols.clone(),
                    output_base_id: Some(1),
                },
                RepackFileSpec {
                    columns: cold_cols.clone(),
                    output_base_id: Some(2),
                },
            ],
        })
        .collect();
    let plan =
        plan_repack_columns_with_output_bases(&ds, requests, CompactionOptions::default()).unwrap();
    assert_eq!(plan.num_tasks(), 2);
    let plan = serde_json::from_str(&serde_json::to_string(&plan).unwrap()).unwrap();

    let metrics = execute_repack_plan_with_output_bases(&mut ds, plan)
        .await
        .unwrap();
    assert_eq!(metrics.files_added, 4);
    assert_eq!(metrics.files_removed, 2);

    // Fragment IDs, physical rows, deletion vector, ZoneMap coverage, and every cell value match!
    let post_frag_ids: Vec<u64> = ds.fragments().iter().map(|f| f.id).collect();
    assert_eq!(post_frag_ids, pre_frag_ids);
    for frag in ds.fragments().iter() {
        assert_eq!(frag.files.len(), 2);
        let bases: Vec<Option<u32>> = frag.files.iter().map(|f| f.base_id).collect();
        assert_eq!(bases, vec![Some(1), Some(2)]);
        assert!(
            tmp.path()
                .join("hot_base/data")
                .join(&frag.files[0].path)
                .is_file()
        );
        assert!(
            tmp.path()
                .join("cold_base")
                .join(&frag.files[1].path)
                .is_file()
        );
    }
    let post_repack_rows = scan_all_rows_ordered(&ds).await;
    assert_eq!(post_repack_rows, pre_repack_rows);
    let post_index = ds.load_indices_by_name("quality_zm").await.unwrap();
    assert_eq!(post_index[0].uuid, pre_index[0].uuid);
    assert_eq!(post_index[0].fragment_bitmap, pre_index[0].fragment_bitmap);

    // Historical snapshot remains value-identical from original files.
    let historical = ds.checkout_version(pre_repack_version).await.unwrap();
    assert_eq!(scan_all_rows_ordered(&historical).await, pre_repack_rows);

    // Reopen fresh handle with a read-counting wrapper on the cold base.
    let cold_reads = Arc::new(AtomicUsize::new(0));
    let cold_params = ObjectStoreParams {
        backend_wrappers: vec![Arc::new(CountingWrapper::read_counter(cold_reads.clone()))],
        ..Default::default()
    };
    let reopened = DatasetBuilder::from_uri(&root_uri)
        .with_base_store_params(cold_uri, cold_params)
        .load()
        .await
        .unwrap();

    // Hot-only filtered projection must issue ZERO read calls against the cold base!
    let mut hot_scan = reopened.scan();
    hot_scan
        .project(&["document_id", "collection", "quality"])
        .unwrap()
        .filter("collection = 'manuals' AND quality >= 0.6")
        .unwrap();
    let hot_batch = hot_scan.try_into_batch().await.unwrap();
    assert!(hot_batch.num_rows() > 0);
    assert_eq!(
        cold_reads.load(Ordering::SeqCst),
        0,
        "hot-only projection should not read the cold base"
    );

    // Hydrating `full_text` via take on the same snapshot reads from the cold base and matches values.
    let take_ids: Vec<u64> = hot_batch
        .column_by_name("document_id")
        .unwrap()
        .as_primitive::<Int64Type>()
        .values()
        .iter()
        .map(|&id| (id - 1) as u64)
        .collect();
    let cold_proj = reopened
        .schema()
        .project(&["document_id", "full_text"])
        .unwrap();
    let hydrated = reopened.take(&take_ids, cold_proj).await.unwrap();
    assert_eq!(hydrated.num_rows(), take_ids.len());
    for (row_idx, &doc_id) in hydrated
        .column_by_name("document_id")
        .unwrap()
        .as_primitive::<Int64Type>()
        .values()
        .iter()
        .enumerate()
    {
        let text = hydrated
            .column_by_name("full_text")
            .unwrap()
            .as_string::<i32>()
            .value(row_idx);
        assert_eq!(text, format!("full_text_payload_for_doc_{doc_id}"));
    }
    assert!(
        cold_reads.load(Ordering::SeqCst) > 0,
        "hydrating full_text must read from the cold base"
    );
}

#[tokio::test]
async fn repack_columns_rejects_mismatched_snapshot_fragments() {
    let tmp = tempfile::tempdir().unwrap();
    let schema = doc_schema();

    let target_hot_dir = tmp.path().join("target_hot");
    let target_cold_dir = tmp.path().join("target_cold");
    let mut target_ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(make_doc_batch(&schema, 0, 5))], schema.clone()),
        &format!("file://{}", tmp.path().join("target_root").display()),
        Some(WriteParams {
            initial_bases: Some(vec![
                BasePath::new(
                    1,
                    format!("file://{}", target_hot_dir.display()),
                    Some("hot".into()),
                    true,
                ),
                BasePath::new(
                    2,
                    format!("file://{}", target_cold_dir.display()),
                    Some("cold".into()),
                    true,
                ),
            ]),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Build a second dataset with the exact same version (1) and fragment ID (0),
    // but distinct data files and row values.
    let foreign_ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(make_doc_batch(&schema, 5000, 5))], schema.clone()),
        &format!("file://{}", tmp.path().join("foreign_root").display()),
        Some(WriteParams {
            initial_bases: Some(vec![
                BasePath::new(
                    1,
                    format!("file://{}", tmp.path().join("foreign_hot").display()),
                    Some("hot".into()),
                    true,
                ),
                BasePath::new(
                    2,
                    format!("file://{}", tmp.path().join("foreign_cold").display()),
                    Some("cold".into()),
                    true,
                ),
            ]),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(target_ds.version().version, foreign_ds.version().version);
    assert_eq!(target_ds.fragments()[0].id, foreign_ds.fragments()[0].id);

    let (hot_cols, cold_cols) = split_columns(&foreign_ds);
    let foreign_plan = plan_repack_columns_with_output_bases(
        &foreign_ds,
        vec![RepackFragmentRequest {
            fragment_id: foreign_ds.fragments()[0].id,
            files: vec![
                RepackFileSpec {
                    columns: hot_cols,
                    output_base_id: Some(1),
                },
                RepackFileSpec {
                    columns: cold_cols,
                    output_base_id: Some(2),
                },
            ],
        }],
        CompactionOptions::default(),
    )
    .unwrap();

    let expected_rows = scan_all_rows_ordered(&target_ds).await;

    let plan_err = execute_repack_plan_with_output_bases(&mut target_ds, foreign_plan)
        .await
        .unwrap_err();
    assert!(
        plan_err
            .to_string()
            .contains("does not match snapshot version"),
        "unexpected plan error: {plan_err}"
    );

    // A duplicate in a serialized plan bypasses the planning entry point,
    // so execution must validate the entire plan before creating its first file.
    let request = RepackFragmentRequest {
        fragment_id: target_ds.fragments()[0].id,
        files: vec![RepackFileSpec {
            columns: split_columns(&target_ds).1,
            output_base_id: Some(2),
        }],
    };
    let plan = plan_repack_columns_with_output_bases(
        &target_ds,
        vec![request],
        CompactionOptions::default(),
    )
    .unwrap();
    let mut serialized = serde_json::to_value(plan).unwrap();
    let tasks = serialized["tasks"].as_array_mut().unwrap();
    tasks.push(tasks[0].clone());
    let duplicate_plan: RepackPlanWithOutputBases = serde_json::from_value(serialized).unwrap();
    let err = execute_repack_plan_with_output_bases(&mut target_ds, duplicate_plan)
        .await
        .unwrap_err();
    assert!(matches!(err, LanceError::InvalidInput { .. }));
    assert!(err.to_string().contains("duplicate fragment ID"));

    assert_eq!(scan_all_rows_ordered(&target_ds).await, expected_rows);
    assert_eq!(count_lance_files(&target_hot_dir), 0);
    assert_eq!(count_lance_files(&target_cold_dir), 0);
}

#[tokio::test]
async fn repack_columns_preserves_concurrent_deletion() {
    let tmp = tempfile::tempdir().unwrap();
    let root_uri = format!("file://{}", tmp.path().join("root").display());
    let cold_uri = format!("file://{}", tmp.path().join("cold").display());
    let batch = arrow_array::record_batch!(
        ("id", Int64, [0, 1, 2]),
        ("cold`text", Utf8, ["zero", "one", "two"])
    )
    .unwrap();
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        &root_uri,
        Some(WriteParams {
            initial_bases: Some(vec![BasePath::new(1, cold_uri, None, false)]),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let fragment_id = ds.fragments()[0].id;
    let cold_field_id = ds.schema().field("`cold``text`").unwrap().id;
    let plan = plan_repack_columns_with_output_bases(
        &ds,
        vec![RepackFragmentRequest {
            fragment_id,
            files: vec![RepackFileSpec {
                columns: vec![cold_field_id],
                output_base_id: Some(1),
            }],
        }],
        CompactionOptions::default(),
    )
    .unwrap();

    let mut writer = Dataset::open(&root_uri).await.unwrap();
    writer.delete("id = 1").await.unwrap();
    let deleted = writer.fragments()[0].deletion_file.clone().unwrap();
    let expected = writer.take(&[0, 1], writer.schema().clone()).await.unwrap();
    assert_eq!(
        expected.column(0).as_primitive::<Int64Type>().values(),
        &[0, 2]
    );

    execute_repack_plan_with_output_bases(&mut ds, plan)
        .await
        .unwrap();
    let fragment = &ds.fragments()[0];
    assert_eq!(fragment.id, fragment_id);
    assert_eq!(fragment.deletion_file.as_ref(), Some(&deleted));
    assert_eq!(fragment.files[1].base_id, Some(1));
    assert_eq!(fragment.files[1].fields.as_ref(), &[cold_field_id]);
    assert_eq!(
        ds.take(&[0, 1], ds.schema().clone()).await.unwrap(),
        expected
    );
}

#[tokio::test]
async fn repack_columns_cleanup_on_mid_write_failure_not_published_and_unknown_outcome() {
    let tmp = tempfile::tempdir().unwrap();
    let schema = doc_schema();

    // 1. Mid-write failure after fragment 0 completed and fragment 1 wrote its hot file:
    //    all newly written files in both hot and cold bases must be cleaned up.
    {
        let root_uri = format!("file://{}", tmp.path().join("mid_root").display());
        let hot_dir = tmp.path().join("mid_hot");
        let cold_dir = tmp.path().join("mid_cold");
        let hot_uri = format!("file://{}", hot_dir.display());
        let cold_uri = format!("file://{}", cold_dir.display());

        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(make_doc_batch(&schema, 0, 4))], schema.clone()),
            &root_uri,
            Some(WriteParams {
                initial_bases: Some(vec![
                    BasePath::new(1, hot_uri, Some("hot".into()), true),
                    BasePath::new(2, cold_uri.clone(), Some("cold".into()), true),
                ]),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        ds.append(
            RecordBatchIterator::new(vec![Ok(make_doc_batch(&schema, 4, 4))], schema.clone()),
            None,
        )
        .await
        .unwrap();

        let mut failing_ds = DatasetBuilder::from_uri(&root_uri)
            .with_base_store_params(
                cold_uri,
                ObjectStoreParams {
                    // 0th cold put (fragment 0) succeeds; 1st cold put (fragment 1) fails.
                    backend_wrappers: vec![Arc::new(CountingWrapper::fail_on_put(1))],
                    ..Default::default()
                },
            )
            .load()
            .await
            .unwrap();
        let (hot_cols, cold_cols) = split_columns(&failing_ds);
        let requests = failing_ds
            .fragments()
            .iter()
            .map(|frag| RepackFragmentRequest {
                fragment_id: frag.id,
                files: vec![
                    RepackFileSpec {
                        columns: hot_cols.clone(),
                        output_base_id: Some(1),
                    },
                    RepackFileSpec {
                        columns: cold_cols.clone(),
                        output_base_id: Some(2),
                    },
                ],
            })
            .collect();
        let plan = plan_repack_columns_with_output_bases(
            &failing_ds,
            requests,
            CompactionOptions::default(),
        )
        .unwrap();
        let err = execute_repack_plan_with_output_bases(&mut failing_ds, plan)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("injected mid-write"),
            "unexpected error: {err}"
        );
        assert_eq!(count_lance_files(&hot_dir), 0);
        assert_eq!(count_lance_files(&cold_dir), 0);
    }

    // 2. Verified NotPublished failure (preempted by concurrent Overwrite before submission):
    //    staged files in registered bases are deleted.
    {
        let root_uri = format!("file://{}", tmp.path().join("np_root").display());
        let hot_dir = tmp.path().join("np_hot");
        let cold_dir = tmp.path().join("np_cold");

        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(make_doc_batch(&schema, 0, 4))], schema.clone()),
            &root_uri,
            Some(WriteParams {
                initial_bases: Some(vec![
                    BasePath::new(
                        1,
                        format!("file://{}", hot_dir.display()),
                        Some("hot".into()),
                        true,
                    ),
                    BasePath::new(
                        2,
                        format!("file://{}", cold_dir.display()),
                        Some("cold".into()),
                        true,
                    ),
                ]),
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let (hot_cols, cold_cols) = split_columns(&ds);
        let plan = plan_repack_columns_with_output_bases(
            &ds,
            vec![RepackFragmentRequest {
                fragment_id: ds.fragments()[0].id,
                files: vec![
                    RepackFileSpec {
                        columns: hot_cols,
                        output_base_id: Some(1),
                    },
                    RepackFileSpec {
                        columns: cold_cols,
                        output_base_id: Some(2),
                    },
                ],
            }],
            CompactionOptions::default(),
        )
        .unwrap();

        // Concurrently overwrite the table so DataReplacement is rejected before publishing.
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(make_doc_batch(&schema, 100, 4))], schema.clone()),
            &root_uri,
            Some(WriteParams {
                mode: WriteMode::Overwrite,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let err = execute_repack_plan_with_output_bases(&mut ds, plan)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("Overwrite"),
            "unexpected conflict error: {err}"
        );
        assert_eq!(count_lance_files(&hot_dir), 0);
        assert_eq!(count_lance_files(&cold_dir), 0);
    }

    // 3. Unknown publication outcome (ambiguous manifest commit error after submission):
    //    written files in registered bases must NOT be deleted eagerly.
    {
        let root_uri = format!("file://{}", tmp.path().join("unk_root").display());
        let hot_dir = tmp.path().join("unk_hot");
        let cold_dir = tmp.path().join("unk_cold");
        let handler = Arc::new(AmbiguousTimeoutCommitHandler::default());

        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(make_doc_batch(&schema, 0, 4))], schema.clone()),
            &root_uri,
            Some(WriteParams {
                commit_handler: Some(handler.clone()),
                initial_bases: Some(vec![
                    BasePath::new(
                        1,
                        format!("file://{}", hot_dir.display()),
                        Some("hot".into()),
                        true,
                    ),
                    BasePath::new(
                        2,
                        format!("file://{}", cold_dir.display()),
                        Some("cold".into()),
                        true,
                    ),
                ]),
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let (hot_cols, cold_cols) = split_columns(&ds);
        let plan = plan_repack_columns_with_output_bases(
            &ds,
            vec![RepackFragmentRequest {
                fragment_id: ds.fragments()[0].id,
                files: vec![
                    RepackFileSpec {
                        columns: hot_cols,
                        output_base_id: Some(1),
                    },
                    RepackFileSpec {
                        columns: cold_cols,
                        output_base_id: Some(2),
                    },
                ],
            }],
            CompactionOptions::default(),
        )
        .unwrap();

        handler.fail_commits.store(true, Ordering::SeqCst);
        let err = execute_repack_plan_with_output_bases(&mut ds, plan)
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("simulated ambiguous manifest timeout"),
            "unexpected error: {err}"
        );
        assert_eq!(count_lance_files(&hot_dir), 1);
        assert_eq!(count_lance_files(&cold_dir), 1);
    }
}
