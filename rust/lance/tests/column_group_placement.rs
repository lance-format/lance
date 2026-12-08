// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::fmt;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::{
    ArrayRef, FixedSizeListArray, Float32Array, Int32Array, Int64Array, RecordBatch,
    RecordBatchIterator, StringArray, StructArray, cast::AsArray, types::Int64Type,
};
use arrow_schema::{DataType, Field, Schema};
use async_trait::async_trait;
use bytes::Bytes;
use futures::stream::BoxStream;
use lance::Dataset;
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::optimize::{
    CompactionOptions, CompactionPlan, CompactionPlanner, CompactionScope, CompactionTaskKind,
    DefaultCompactionPlanner, compact_files, compact_files_with_planner,
    execute_repack_plan_with_output_bases, plan_compaction,
};
use lance::dataset::{WriteMode, WriteParams};
use lance_file::version::LanceFileVersion;
use lance_io::object_store::{ObjectStoreParams, WrappingObjectStore};
use lance_table::format::{BasePath, ColumnGroupSpec};
use object_store::path::Path as ObjPath;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, Result as OSResult,
};

#[path = "column_group_placement/deep_clone.rs"]
mod deep_clone;

#[derive(Debug)]
struct CountingStore {
    inner: Arc<dyn ObjectStore>,
    reads: Arc<AtomicUsize>,
}

impl fmt::Display for CountingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CountingStore")
    }
}

#[async_trait]
impl ObjectStore for CountingStore {
    async fn put_opts(
        &self,
        location: &ObjPath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> OSResult<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &ObjPath,
        opts: PutMultipartOptions,
    ) -> OSResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(&self, location: &ObjPath, options: GetOptions) -> OSResult<GetResult> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(&self, location: &ObjPath, ranges: &[Range<u64>]) -> OSResult<Vec<Bytes>> {
        self.reads.fetch_add(ranges.len(), Ordering::SeqCst);
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, OSResult<ObjPath>>,
    ) -> BoxStream<'static, OSResult<ObjPath>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&ObjPath>) -> BoxStream<'static, OSResult<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&ObjPath>) -> OSResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(&self, from: &ObjPath, to: &ObjPath, options: CopyOptions) -> OSResult<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

#[derive(Debug)]
struct CountingWrapper {
    reads: Arc<AtomicUsize>,
}

impl WrappingObjectStore for CountingWrapper {
    fn wrap(&self, _store_prefix: &str, original: Arc<dyn ObjectStore>) -> Arc<dyn ObjectStore> {
        Arc::new(CountingStore {
            inner: original,
            reads: self.reads.clone(),
        })
    }

    fn wrap_paginated(
        &self,
        _store_prefix: &str,
        _original: Arc<dyn object_store::list::PaginatedListStore>,
    ) -> Option<Arc<dyn object_store::list::PaginatedListStore>> {
        None
    }
}

fn make_docs(schema: &Arc<Schema>, start: i64, count: usize) -> RecordBatch {
    let mut ids = Vec::with_capacity(count);
    let mut cols = Vec::with_capacity(count);
    let mut qualities = Vec::with_capacity(count);
    let mut vecs = Vec::with_capacity(count * 4);
    let mut texts = Vec::with_capacity(count);
    let mut metas = Vec::with_capacity(count);
    for i in 0..count {
        let id = start + i as i64;
        ids.push(id);
        cols.push(if id % 2 == 0 { "manuals" } else { "tickets" });
        qualities.push(0.5 + (i as f32) * 0.1);
        vecs.extend_from_slice(&[1.0, i as f32 * 0.1, 0.0, 0.0]);
        texts.push(format!("document_body_{id}"));
        metas.push(format!("{{\"id\":{id}}}"));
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

#[tokio::test]
async fn persistent_column_group_placement_append_migration_and_compaction() {
    let tmp = tempfile::tempdir().unwrap();
    let root_uri = format!("file://{}", tmp.path().join("root").display());
    let hot_uri = format!("file://{}", tmp.path().join("hot_base").display());
    let cold_uri = format!("file://{}", tmp.path().join("cold_base").display());

    let schema = Arc::new(Schema::new(vec![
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
    ]));

    // 1. Write an initial single-file fragment BEFORE enabling column group placement.
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(make_docs(&schema, 0, 4))], schema.clone()),
        &root_uri,
        Some(WriteParams {
            enable_stable_row_ids: true,
            initial_bases: Some(vec![
                BasePath::new(1, hot_uri.clone(), Some("hot".into()), true),
                BasePath::new(2, cold_uri.clone(), Some("cold".into()), true),
            ]),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(ds.fragments().len(), 1);
    assert_eq!(ds.fragments()[0].files.len(), 1);
    assert_eq!(ds.fragments()[0].files[0].base_id, None);

    // 2. Persist hot/cold column group placement policy.
    let hot_ids = vec![
        ds.schema().field("document_id").unwrap().id,
        ds.schema().field("collection").unwrap().id,
        ds.schema().field("quality").unwrap().id,
        ds.schema().field("embedding").unwrap().id,
    ];
    let cold_ids = vec![
        ds.schema().field("full_text").unwrap().id,
        ds.schema().field("raw_metadata").unwrap().id,
    ];
    ds.set_column_group_placement(vec![
        ColumnGroupSpec {
            name: "hot".into(),
            field_ids: hot_ids,
            base_id: Some(1),
        },
        ColumnGroupSpec {
            name: "cold".into(),
            field_ids: cold_ids,
            base_id: Some(2),
        },
    ])
    .await
    .unwrap();

    // 3. Subsequent appends automatically split each fragment across hot (1) and cold (2) bases.
    for start in [4_i64, 8_i64] {
        ds.append(
            RecordBatchIterator::new(vec![Ok(make_docs(&schema, start, 4))], schema.clone()),
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    }
    assert_eq!(ds.fragments().len(), 3);
    assert_eq!(ds.fragments()[0].files.len(), 1); // pre-existing legacy fragment
    for frag in &ds.fragments()[1..] {
        assert_eq!(frag.files.len(), 2);
        let bases: Vec<Option<u32>> = frag.files.iter().map(|f| f.base_id).collect();
        assert_eq!(bases, vec![Some(1), Some(2)]);
    }

    // 4. On-demand migration plans ONLY the pre-existing unsplit fragment (1 task, not 3).
    let migration_plan = ds
        .plan_column_group_migration(CompactionOptions::default())
        .unwrap();
    assert_eq!(migration_plan.num_tasks(), 1);
    execute_repack_plan_with_output_bases(&mut ds, migration_plan)
        .await
        .unwrap();
    assert_eq!(
        ds.plan_column_group_migration(CompactionOptions::default())
            .unwrap()
            .num_tasks(),
        0
    );

    // Rewrite all fragments while spilling row lineage into a group file.
    ds.update_config([
        ("lance.row_lineage.spill", "true"),
        ("lance.row_lineage.inline_max_bytes", "0"),
    ])
    .await
    .unwrap();
    let metrics = compact_files(&mut ds, CompactionOptions::default(), None)
        .await
        .unwrap();
    assert_eq!(metrics.fragments_removed, 3);
    assert_eq!(metrics.fragments_added, 1);
    assert_eq!(ds.fragments().len(), 1);
    let compacted = &ds.fragments()[0];
    assert_eq!(compacted.files.len(), 2);
    let bases: Vec<Option<u32>> = compacted.files.iter().map(|f| f.base_id).collect();
    assert_eq!(bases, vec![Some(1), Some(2)]);
    let lineage_ids = compacted.spilled_row_lineage_field_ids();
    assert!(!lineage_ids.is_empty());
    for field_id in lineage_ids {
        assert_eq!(
            compacted
                .row_lineage_file(field_id)
                .unwrap()
                .unwrap()
                .base_id,
            Some(1)
        );
    }
    let row_ids = ds
        .scan()
        .project(&["document_id"])
        .unwrap()
        .with_row_id()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(
        row_ids["_rowid"]
            .as_primitive::<arrow_array::types::UInt64Type>()
            .values(),
        &(0..12).collect::<Vec<_>>()
    );
    assert_eq!(ds.count_rows(None).await.unwrap(), 12);

    // 6. Verify 0 cold-base reads on hot-only filtered query, and cold-base hydration via take.
    let cold_reads = Arc::new(AtomicUsize::new(0));
    let reopened = DatasetBuilder::from_uri(&root_uri)
        .with_base_store_params(
            cold_uri,
            ObjectStoreParams {
                object_store_wrapper: Some(Arc::new(CountingWrapper {
                    reads: cold_reads.clone(),
                })),
                ..Default::default()
            },
        )
        .load()
        .await
        .unwrap();

    let mut hot_scan = reopened.scan();
    hot_scan
        .project(&["document_id", "collection", "quality"])
        .unwrap()
        .filter("collection = 'manuals' AND quality >= 0.7")
        .unwrap();
    let hot_batch = hot_scan.try_into_batch().await.unwrap();
    assert!(hot_batch.num_rows() > 0);
    assert_eq!(
        cold_reads.load(Ordering::SeqCst),
        0,
        "hot-only scan must issue zero cold-base reads after compaction"
    );

    let take_ids: Vec<u64> = hot_batch
        .column_by_name("document_id")
        .unwrap()
        .as_primitive::<Int64Type>()
        .values()
        .iter()
        .map(|&id| id as u64)
        .collect();
    let cold_proj = reopened
        .schema()
        .project(&["document_id", "full_text", "raw_metadata"])
        .unwrap();
    let hydrated = reopened.take(&take_ids, cold_proj).await.unwrap();
    assert_eq!(hydrated.num_rows(), take_ids.len());
    assert!(
        cold_reads.load(Ordering::SeqCst) > 0,
        "hydrating cold columns must read from the cold base"
    );
}

#[tokio::test]
async fn append_keeps_explicit_primary_distinct_from_the_fragment_default() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("table");
    let batch = arrow_array::record_batch!(
        ("primary", Int32, [10, 20]),
        ("registered", Int32, [30, 40]),
        ("inherited", Int32, [50, 60])
    )
    .unwrap();
    let input = || RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    let bases = [(1, "first"), (2, "second")].map(|(id, name)| {
        BasePath::new(
            id,
            format!("file://{}", tmp.path().join(name).display()),
            None,
            true,
        )
    });
    let mut table = Dataset::write(
        input(),
        root.to_str().unwrap(),
        Some(WriteParams {
            initial_bases: Some(bases.into()),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let primary = table.schema().field("primary").unwrap().id;
    let registered = table.schema().field("registered").unwrap().id;
    table
        .set_column_group_placement(vec![
            ColumnGroupSpec {
                name: "primary".into(),
                field_ids: vec![primary],
                base_id: None,
            },
            ColumnGroupSpec {
                name: "registered".into(),
                field_ids: vec![registered],
                base_id: Some(2),
            },
        ])
        .await
        .unwrap();

    table
        .append(
            input(),
            Some(
                WriteParams {
                    max_rows_per_file: 1,
                    ..Default::default()
                }
                .with_target_bases(vec![1, 2]),
            ),
        )
        .await
        .unwrap();

    assert_eq!(table.fragments().len(), 3);
    for (fragment, base_id) in table.fragments()[1..].iter().zip([1, 2]) {
        let bases: Vec<_> = fragment.files.iter().map(|file| file.base_id).collect();
        assert_eq!(bases, vec![None, Some(2), Some(base_id)]);
    }
    assert_eq!(table.count_rows(None).await.unwrap(), 4);
    assert_eq!(
        table
            .plan_column_group_migration(CompactionOptions::default())
            .unwrap()
            .num_tasks(),
        1
    );

    let error = Dataset::write(
        input(),
        root.to_str().unwrap(),
        Some(WriteParams {
            mode: WriteMode::Overwrite,
            ..Default::default()
        }),
    )
    .await
    .unwrap_err();
    assert!(matches!(error, lance_core::Error::NotSupported { .. }));
    assert!(
        error
            .to_string()
            .contains("Column group placement requires V2 appends")
    );
}

#[rstest::rstest]
#[case::v2_0(LanceFileVersion::V2_0)]
#[case::v2_1(LanceFileVersion::V2_1)]
#[case::v2_2(LanceFileVersion::V2_2)]
#[tokio::test]
async fn nested_column_group_migration_converges(#[case] version: LanceFileVersion) {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("table");
    let uri = root.to_str().unwrap();
    let payload = StructArray::from(vec![(
        Arc::new(Field::new("value", DataType::Int32, true)),
        Arc::new(Int32Array::from(vec![Some(11), None])) as ArrayRef,
    )]);
    let batch = RecordBatch::try_from_iter([
        ("id", Arc::new(Int32Array::from(vec![0, 1])) as ArrayRef),
        ("payload", Arc::new(payload) as ArrayRef),
    ])
    .unwrap();
    let mut table = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        uri,
        Some(WriteParams {
            data_storage_version: Some(version),
            initial_bases: Some(vec![BasePath::new(
                1,
                format!("file://{}", tmp.path().join("cold").display()),
                None,
                true,
            )]),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(table.fragments()[0].files.len(), 1);

    let payload_id = table.schema().field("payload").unwrap().id;
    table
        .set_column_group_placement(vec![ColumnGroupSpec {
            name: "cold".into(),
            field_ids: vec![payload_id],
            base_id: Some(1),
        }])
        .await
        .unwrap();
    let plan = table
        .plan_column_group_migration(CompactionOptions::default())
        .unwrap();
    assert_eq!(plan.num_tasks(), 1);
    execute_repack_plan_with_output_bases(&mut table, plan)
        .await
        .unwrap();

    let table = Dataset::open(uri).await.unwrap();
    let files = &table.fragments()[0].files;
    let cold_file = files.iter().find(|file| file.base_id == Some(1)).unwrap();
    assert_eq!(files.len(), 2);
    assert_eq!(
        cold_file.schema(table.schema()).top_level_field_ids(),
        vec![payload_id]
    );
    assert_eq!(
        table
            .plan_column_group_migration(CompactionOptions::default())
            .unwrap()
            .num_tasks(),
        0
    );
    let actual = table.scan().try_into_batch().await.unwrap();
    assert_eq!(actual.columns(), batch.columns());
}

async fn table_for_mixed_compaction() -> Dataset {
    let batch = arrow_array::record_batch!(
        ("id", Int32, (0..12).collect::<Vec<i32>>()),
        ("score", Int32, (20..32).collect::<Vec<i32>>())
    )
    .unwrap();
    let input =
        |offset, len| RecordBatchIterator::new([Ok(batch.slice(offset, len))], batch.schema());
    let mut table = Dataset::write(
        input(0, 0),
        "memory://",
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let score_id = table.schema().field("score").unwrap().id;
    table
        .set_column_group_placement(vec![ColumnGroupSpec {
            name: "scores".into(),
            field_ids: vec![score_id],
            base_id: None,
        }])
        .await
        .unwrap();

    // The full fragment needs a repack. The two small fragments can merge.
    for (offset, rows) in [(0, 8), (8, 2), (10, 2)] {
        table.append(input(offset, rows), None).await.unwrap();
    }
    assert_eq!(table.fragments().len(), 3);
    assert!(table.fragments().iter().all(|f| f.files.len() == 2));
    table
}

#[tokio::test]
async fn compaction_checks_placement_after_source_budget_admission() {
    let mut table = table_for_mixed_compaction().await;
    let options = CompactionOptions {
        target_rows_per_fragment: 8,
        max_data_files_per_fragment: Some(1),
        ..Default::default()
    };
    let error = plan_compaction(&table, &options).await.unwrap_err();
    assert!(matches!(error, lance_core::Error::NotSupported { .. }));
    assert!(
        error
            .to_string()
            .contains("Automatic column repacking would discard active column group placement")
    );

    let rewrite_only = plan_compaction(
        &table,
        &CompactionOptions {
            scope: CompactionScope::RewriteFragments,
            ..options.clone()
        },
    )
    .await
    .unwrap();
    assert_eq!(rewrite_only.num_tasks(), 1);
    assert_eq!(
        rewrite_only.tasks[0].kind,
        CompactionTaskKind::RewriteFragments
    );

    let blocked_options = CompactionOptions {
        max_source_fragments: Some(1),
        ..options.clone()
    };
    let blocked = DefaultCompactionPlanner::new(blocked_options.clone())
        .unwrap()
        .plan_with_budget(&table)
        .await
        .unwrap();
    assert_eq!(blocked.source_budget.candidate_tasks, 2);
    assert!(blocked.source_budget.is_blocked());
    assert_eq!(blocked.plan.num_tasks(), 0);
    let version = table.version_id();
    compact_files(&mut table, blocked_options, None)
        .await
        .unwrap();
    assert_eq!(table.version_id(), version);

    let budgeted_options = CompactionOptions {
        max_source_fragments: Some(2),
        ..options
    };
    let budgeted = DefaultCompactionPlanner::new(budgeted_options.clone())
        .unwrap()
        .plan_with_budget(&table)
        .await
        .unwrap();
    assert_eq!(budgeted.source_budget.candidate_tasks, 2);
    assert!(budgeted.source_budget.budget_exhausted());
    assert_eq!(budgeted.plan.tasks, rewrite_only.tasks);
    let metrics = compact_files(&mut table, budgeted_options, None)
        .await
        .unwrap();
    assert_eq!(metrics.fragments_removed, 2);
    assert_eq!(metrics.fragments_added, 1);
    assert!(table.fragments().iter().all(|f| f.files.len() == 2));
    assert_eq!(table.count_rows(None).await.unwrap(), 12);
}

struct FixedCompactionPlan(CompactionPlan);

#[async_trait]
impl CompactionPlanner for FixedCompactionPlan {
    async fn plan(&self, _table: &Dataset) -> lance::Result<CompactionPlan> {
        Ok(self.0.clone())
    }
}

#[tokio::test]
async fn mixed_compaction_plan_checks_pinned_placement_before_writing() {
    let mut table = table_for_mixed_compaction().await;
    let placement_version = table.version_id();
    table.set_column_group_placement(vec![]).await.unwrap();
    assert!(table.column_group_placement().unwrap().is_none());
    let version = table.version_id();

    let plan = plan_compaction(
        &table,
        &CompactionOptions {
            target_rows_per_fragment: 8,
            max_data_files_per_fragment: Some(1),
            // Without a preflight check, the rewrite finishes before the repack fails.
            num_threads: Some(1),
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(plan.num_tasks(), 2);
    assert_eq!(plan.tasks[0].kind, CompactionTaskKind::RewriteFragments);
    assert!(matches!(
        plan.tasks[1].kind,
        CompactionTaskKind::RepackColumns { .. }
    ));

    // Disabling placement changes metadata only. Reuse the same tasks to
    // emulate a saved plan from before planners checked the active policy.
    let pinned = CompactionPlan {
        read_version: placement_version,
        ..plan.clone()
    };
    let serialized = serde_json::to_vec(&pinned).unwrap();
    let saved = FixedCompactionPlan(serde_json::from_slice(&serialized).unwrap());
    let store = table.object_store(None).await.unwrap();
    store.io_stats_incremental();
    let error = compact_files_with_planner(&mut table, None, &saved)
        .await
        .unwrap_err();
    assert!(matches!(error, lance_core::Error::NotSupported { .. }));
    assert!(
        error
            .to_string()
            .contains("Automatic column repacking would discard active column group placement")
    );
    assert_eq!(
        store.io_stats_incremental().write_iops,
        0,
        "the rejected plan must not stage any files"
    );
    assert_eq!(table.version_id(), version);

    // The same tasks are supported at the newer snapshot without the policy.
    let metrics = compact_files_with_planner(&mut table, None, &FixedCompactionPlan(plan))
        .await
        .unwrap();
    assert_eq!(metrics.fragments_removed, 2);
    assert_eq!(metrics.fragments_added, 1);
    assert!(store.io_stats_incremental().write_iops > 0);
    assert!(table.fragments().iter().all(|f| f.files.len() == 1));
    assert_eq!(table.count_rows(None).await.unwrap(), 12);
}
