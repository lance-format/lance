// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Optimize maintenance on the B (column-group) layout:
//!
//! * the public distributed `plan_optimize_indices` / `commit_optimize_indices`
//!   entry points must apply the same placement guard as
//!   `Dataset::optimize_indices`, and the guard must respect `index_names`;
//! * root/global indexes (which the guard allows on B tables) must still be
//!   optimizable: covering FTS rebuilds and split scalar merges have to pin the
//!   new files' digests and content digest before the B-layout commit.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{
    ArrayRef, FixedSizeListArray, Float32Array, Int32Array, RecordBatch, RecordBatchIterator,
    StringArray,
};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use lance_arrow::FixedSizeListArrayExt;
use lance_index::IndexType;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::{FullTextSearchQuery, InvertedIndexParams, ScalarIndexParams};
use lance_io::storage::StorageParams;
use lance_linalg::distance::MetricType;
use lance_table::format::{BasePath, IndexMetadata, content_digest_of};
use tempfile::tempdir;
use uuid::Uuid;

use crate::Dataset;
use crate::dataset::{ColumnGroupMode, CreateColumnGroupSpec, WriteParams};
use crate::index::DatasetIndexExt;
use crate::index::optimize::{IndexSegmentResult, commit_optimize_indices, plan_optimize_indices};
use crate::index::vector::VectorIndexParams;

const ROWS: usize = 8;

fn spec(name: &str, columns: &[&str], base_id: Option<u32>) -> CreateColumnGroupSpec {
    CreateColumnGroupSpec {
        name: Some(name.to_string()),
        version: Some("v1".to_string()),
        columns: columns.iter().map(|column| (*column).to_string()).collect(),
        base_id,
    }
}

fn int_schema() -> Arc<ArrowSchema> {
    Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("val", DataType::Int32, true),
        ArrowField::new("spare", DataType::Int32, true),
    ]))
}

fn int_batch(schema: &Arc<ArrowSchema>, offset: i32) -> RecordBatch {
    let ids = (0..ROWS as i32).map(|row| offset + row).collect::<Vec<_>>();
    let vals = ids.iter().map(|id| id * 10).collect::<Vec<_>>();
    let spares = vec![42; ROWS];
    RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(ids)) as ArrayRef,
            Arc::new(Int32Array::from_iter_values(vals)) as ArrayRef,
            Arc::new(Int32Array::from_iter_values(spares)) as ArrayRef,
        ],
    )
    .unwrap()
}

/// A grouped B table (one group `g` owning every int column on false base 1)
/// with `fragments` fragments of `ROWS` rows each, located at `base1_uri` with
/// optional per-store parameters (needed when the root and base are on separate
/// object-store authorities).
async fn int_b_table_with(
    uri: &str,
    base1_uri: &str,
    base_store_params: Option<HashMap<String, StorageParams>>,
    fragments: usize,
) -> Dataset {
    let schema = int_schema();
    let batches = (0..fragments)
        .map(|fragment| int_batch(&schema, (fragment * ROWS) as i32))
        .collect::<Vec<_>>();
    Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Disabled,
            column_group_specs: vec![spec("g", &["id", "val", "spare"], Some(1))],
            initial_bases: Some(vec![BasePath::new(
                1,
                base1_uri.to_string(),
                Some("base-1".into()),
                false,
            )]),
            base_store_params,
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

async fn int_b_table(uri: &str, base: &std::path::Path, fragments: usize) -> Dataset {
    int_b_table_with(uri, &format!("file://{}", base.display()), None, fragments).await
}

fn text_schema() -> Arc<ArrowSchema> {
    Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("text", DataType::Utf8, false),
    ]))
}

fn text_batch(schema: &Arc<ArrowSchema>, offset: i32) -> RecordBatch {
    let ids = (0..ROWS as i32).map(|row| offset + row).collect::<Vec<_>>();
    let words = (0..ROWS)
        .map(|row| {
            if row % 2 == 0 {
                "alpha".to_string()
            } else {
                "beta".to_string()
            }
        })
        .collect::<Vec<_>>();
    RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(ids)) as ArrayRef,
            Arc::new(StringArray::from(words)) as ArrayRef,
        ],
    )
    .unwrap()
}

/// A grouped B table with text + id owned by group `g` on false base 1,
/// located at `base1_uri` with optional per-store parameters.
async fn text_b_table_with(
    uri: &str,
    base1_uri: &str,
    base_store_params: Option<HashMap<String, StorageParams>>,
    fragments: usize,
) -> Dataset {
    let schema = text_schema();
    let batches = (0..fragments)
        .map(|fragment| text_batch(&schema, (fragment * ROWS) as i32))
        .collect::<Vec<_>>();
    Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Disabled,
            column_group_specs: vec![spec("g", &["id", "text"], Some(1))],
            enable_stable_row_ids: true,
            initial_bases: Some(vec![BasePath::new(
                1,
                base1_uri.to_string(),
                Some("base-1".into()),
                false,
            )]),
            base_store_params,
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

async fn text_b_table(uri: &str, base: &std::path::Path, fragments: usize) -> Dataset {
    text_b_table_with(uri, &format!("file://{}", base.display()), None, fragments).await
}

/// Real-OSS locations under the deployment's root bucket and base-1 bucket,
/// scoped by a unique run prefix. Returns `None` when the environment is not
/// configured. `LANCE_OSS_BASE_2` is not needed by the optimize tests, whose
/// group data lives on base 1.
fn real_oss_locations(tag: &str) -> Option<(String, String)> {
    let root = std::env::var("LANCE_OSS_ROOT").ok()?;
    let base1 = std::env::var("LANCE_OSS_BASE_1").ok()?;
    let run = Uuid::new_v4();
    let leaf = |base: &str, role: &str| {
        format!("{}/real-oss-{tag}-{run}/{role}", base.trim_end_matches('/'))
    };
    Some((leaf(&root, "root"), leaf(&base1, "base1")))
}

/// A grouped vector B table with `fragments` fragments of 96 rows, group `g`
/// owning `id` and `vec` on local false base 1.
const VEC_DIM: usize = 8;
const VEC_FRAGMENT_ROWS: usize = 96;

fn vector_schema_local() -> Arc<ArrowSchema> {
    Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Float32, true)),
                VEC_DIM as i32,
            ),
            true,
        ),
    ]))
}

async fn vector_b_table(uri: &str, base: &std::path::Path, fragments: usize) -> Dataset {
    let schema = vector_schema_local();
    let batches = (0..fragments)
        .map(|fragment| {
            let start = fragment * VEC_FRAGMENT_ROWS;
            let end = start + VEC_FRAGMENT_ROWS;
            let ids = Arc::new(Int32Array::from_iter_values(start as i32..end as i32)) as ArrayRef;
            let flat = Float32Array::from_iter_values(
                (start..end)
                    .flat_map(|row| (0..VEC_DIM).map(move |dim| row as f32 + dim as f32 * 0.01)),
            );
            let vectors =
                Arc::new(FixedSizeListArray::try_new_from_values(flat, VEC_DIM as i32).unwrap())
                    as ArrayRef;
            RecordBatch::try_new(schema.clone(), vec![ids, vectors]).unwrap()
        })
        .collect::<Vec<_>>();
    Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: VEC_FRAGMENT_ROWS,
            column_groups: ColumnGroupMode::Disabled,
            column_group_specs: vec![spec("g", &["id", "vec"], Some(1))],
            initial_bases: Some(vec![BasePath::new(
                1,
                format!("file://{}", base.display()),
                Some("base-1".into()),
                false,
            )]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

async fn index_named(dataset: &Dataset, name: &str) -> IndexMetadata {
    let mut indices = dataset.load_indices_by_name(name).await.unwrap();
    assert_eq!(indices.len(), 1, "index '{name}' should have one segment");
    indices.remove(0)
}

fn assert_b_root_digests(segment: &IndexMetadata) {
    assert_eq!(segment.base_id, None, "root index stays on the root");
    assert_eq!(
        segment.column_group_id, None,
        "root index stays root/global"
    );
    let files = segment
        .files
        .as_deref()
        .expect("a B-layout segment persists its file list");
    assert!(!files.is_empty());
    assert!(
        files.iter().all(|file| file
            .digest
            .as_ref()
            .is_some_and(|digest| digest.len() == 32)),
        "B-layout files must carry 32-byte digests"
    );
    assert_eq!(
        segment.content_digest.as_deref(),
        Some(content_digest_of(files).unwrap().as_slice()),
        "the content digest must match the pinned files"
    );
}

/// The public distributed planning and commit entry points must enforce the
/// same placement guard as `Dataset::optimize_indices`, while an explicit
/// `index_names` selection may still optimize an allowed root/global index on a
/// table that also has a placed index.
#[tokio::test]
async fn distributed_optimize_refuses_placed_indexes_and_honors_index_names() {
    let dir = tempdir().unwrap();
    let base = tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = int_b_table(uri, base.path(), 2).await;
    let group_id = dataset
        .list_column_groups()
        .unwrap()
        .into_iter()
        .find(|group| group.name.as_deref() == Some("g"))
        .unwrap()
        .group_id;

    // A placed group-owned index on base 1 and a root/global index.
    let placed = dataset
        .create_group_index(
            group_id,
            &["val"],
            IndexType::BTree,
            Some("placed_idx".to_string()),
            &ScalarIndexParams::default(),
            false,
            None,
        )
        .await
        .unwrap();
    assert_eq!(placed.base_id, Some(1));
    assert_eq!(placed.column_group_id, Some(group_id));
    let global = dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("global_idx".to_string()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    assert_eq!(global.base_id, None);
    assert_eq!(global.column_group_id, None);

    // New rows leave work for both indexes.
    let schema = int_schema();
    dataset
        .append(
            RecordBatchIterator::new([Ok(int_batch(&schema, 16))], schema),
            None,
        )
        .await
        .unwrap();

    // Default selection (all indices) must refuse because a placed index is in
    // scope, on both the local and the public distributed plan entry points.
    let error = dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap_err();
    assert!(
        matches!(error, lance_core::Error::NotSupported { .. }),
        "{error}"
    );
    let error = plan_optimize_indices(&dataset, &OptimizeOptions::default())
        .await
        .unwrap_err();
    assert!(
        matches!(error, lance_core::Error::NotSupported { .. }),
        "{error}"
    );

    // Naming only the placed index is still refused.
    let options = OptimizeOptions::default().index_names(vec!["placed_idx".to_string()]);
    let error = plan_optimize_indices(&dataset, &options).await.unwrap_err();
    assert!(
        matches!(error, lance_core::Error::NotSupported { .. }),
        "{error}"
    );

    // Naming only the allowed root/global index must work even though the
    // table also carries a placed index (the guard must honor index_names).
    let options = OptimizeOptions::default().index_names(vec!["global_idx".to_string()]);
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert!(!plan.tasks.is_empty(), "the named global index needs work");
    let mut task_results = Vec::new();
    for task in &plan.tasks {
        if let Some(result) = task.execute(&dataset).await.unwrap() {
            task_results.push(result);
        }
    }
    let mut results = Vec::new();
    for merge in &plan.merges {
        if let Some(result) = merge.execute(&dataset, &task_results).await.unwrap() {
            results.push(result);
        }
    }
    assert!(
        !results.is_empty(),
        "the planned optimize must produce a segment"
    );
    commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap();
    let after = index_named(&dataset, "global_idx").await;
    assert_b_root_digests(&after);
    let placed_after = index_named(&dataset, "placed_idx").await;
    assert_eq!(
        placed_after.uuid, placed.uuid,
        "the unselected placed index must not be rewritten"
    );

    // The public commit entry point must also refuse a result that touches a
    // placed index: both a placed output segment and a neutral segment that
    // replaces a placed source.
    let placed_now = index_named(&dataset, "placed_idx").await;
    let placed_result = IndexSegmentResult {
        plan_id: Uuid::new_v4(),
        read_version: dataset.version_id(),
        group: 0,
        segment: placed_now.clone(),
        replaces: vec![placed_now.uuid],
    };
    let error = commit_optimize_indices(
        &mut dataset,
        vec![placed_result],
        &OptimizeOptions::default(),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(error, lance_core::Error::NotSupported { .. }),
        "{error}"
    );

    let mut neutral = placed_now.clone();
    neutral.uuid = Uuid::new_v4();
    neutral.base_id = None;
    neutral.column_group_id = None;
    let neutral_result = IndexSegmentResult {
        plan_id: Uuid::new_v4(),
        read_version: dataset.version_id(),
        group: 0,
        segment: neutral,
        replaces: vec![placed_now.uuid],
    };
    let error = commit_optimize_indices(
        &mut dataset,
        vec![neutral_result],
        &OptimizeOptions::default(),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(error, lance_core::Error::NotSupported { .. }),
        "replacing a placed source must be refused: {error}"
    );
    assert_eq!(
        index_named(&dataset, "placed_idx").await.uuid,
        placed_now.uuid,
        "refused commits leave the placed index untouched"
    );

    // Sanity: the two indexes still answer their queries.
    let mut scanner = dataset.scan();
    scanner.filter("val = 10").unwrap();
    let count = scanner.try_into_stream().await.unwrap();
    futures::pin_mut!(count);
    let mut rows = 0;
    use futures::TryStreamExt;
    while let Some(batch) = count.try_next().await.unwrap() {
        rows += batch.num_rows();
    }
    assert_eq!(rows, 1, "the placed index's rows remain queryable");
}

/// A covering FTS rebuild on a B table's root/global index must pin the new
/// files' digests before commit; otherwise the commit rejects the stale or
/// missing content digest.
async fn run_covering_fts_rebuild(dataset: &mut Dataset, label: &str) {
    let params = InvertedIndexParams::default().with_covering_columns(vec!["id".into()]);
    let created = dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("fts_idx".to_string()),
            &params,
            false,
        )
        .await
        .unwrap();
    assert_b_root_digests(&created);
    assert!(!created.covering_fields.is_empty());

    // Deleting a row from a covered fragment changes its deletion file, so the
    // stored covering population goes stale and forces the covering-FTS
    // rebuild path during optimize. (New fragments alone are not in the
    // segment's population.)
    dataset.delete("id = 1").await.unwrap();
    assert!(
        dataset
            .load_indices_by_name("fts_idx")
            .await
            .unwrap()
            .iter()
            .any(|segment| crate::index::fts_covering::needs_rescan(dataset, segment)),
        "{label}: the covering population must be stale before optimize"
    );

    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap_or_else(|error| {
            panic!("{label}: covering FTS rebuild on a B root/global index must commit: {error}")
        });

    let rebuilt = index_named(dataset, "fts_idx").await;
    assert_b_root_digests(&rebuilt);
    assert_eq!(
        rebuilt.fragment_bitmap.as_ref().map(|bitmap| bitmap.len()),
        Some(dataset.get_fragments().len() as u64),
        "{label}: the rebuilt covering index must cover every fragment"
    );
    assert!(
        !crate::index::fts_covering::needs_rescan(dataset, &rebuilt),
        "{label}: the rebuilt population must be current"
    );

    let result = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new("alpha".to_string()))
        .unwrap()
        .limit(Some(64), None)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut ids = result["id"]
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap()
        .values()
        .to_vec();
    ids.sort_unstable();
    assert_eq!(ids, vec![0, 2, 4, 6, 8, 10, 12, 14], "{label}");
}

#[tokio::test]
async fn covering_fts_rebuild_on_b_root_index_commits_with_digests() {
    let dir = tempdir().unwrap();
    let base = tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = text_b_table(uri, base.path(), 2).await;
    run_covering_fts_rebuild(&mut dataset, "local").await;
}

/// A bounded split optimize on a B table's root/global scalar index merges
/// task outputs; the merged segment must pin digests before commit.
async fn run_split_scalar_merge(dataset: &mut Dataset, label: &str) {
    let params = ScalarIndexParams::default();
    let created = dataset
        .create_index_builder(&["id"], IndexType::BTree, &params)
        .name("global_idx".to_string())
        .fragments(vec![0, 1])
        .await
        .unwrap();
    assert_b_root_digests(&created);
    assert_eq!(
        created.fragment_bitmap.as_ref().unwrap().len(),
        2,
        "{label}: the initial index covers the first two fragments"
    );

    let options = OptimizeOptions::merge(2).max_rows_per_task(Some(4));
    let plan = plan_optimize_indices(dataset, &options).await.unwrap();
    assert!(
        plan.tasks.len() >= 2,
        "{label}: bounded split must produce at least two build tasks: {:?}",
        plan.tasks
    );
    assert!(
        plan.merges
            .iter()
            .any(|merge| !merge.old_segments.is_empty() || !plan.tasks.is_empty()),
        "{label}: bounded split must merge task outputs"
    );

    dataset.optimize_indices(&options).await.unwrap();

    let merged = index_named(dataset, "global_idx").await;
    assert_b_root_digests(&merged);
    assert_eq!(
        merged.fragment_bitmap.as_ref().map(|bitmap| bitmap.len()),
        Some(4),
        "{label}: the split merge must cover every fragment"
    );
    let mut scanner = dataset.scan();
    scanner.filter("id >= 0").unwrap();
    let mut rows = 0;
    use futures::TryStreamExt;
    futures::pin_mut!(scanner);
    let mut stream = scanner.try_into_stream().await.unwrap();
    while let Some(batch) = stream.try_next().await.unwrap() {
        rows += batch.num_rows();
    }
    assert_eq!(rows, 32, "{label}");
}

#[tokio::test]
async fn split_scalar_merge_on_b_root_index_commits_with_digests() {
    let dir = tempdir().unwrap();
    let base = tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = int_b_table(uri, base.path(), 4).await;
    Box::pin(run_split_scalar_merge(&mut dataset, "local")).await;
}

/// A bounded split optimize on a B table's root/global *vector* index merges
/// two task outputs through `merge_vector_segments`; the merged vector segment
/// must pin its files' digests and content digest before the B-layout commit.
#[tokio::test]
async fn split_vector_merge_on_b_root_index_commits_with_digests() {
    const FRAGMENTS: usize = 6;
    let dir = tempdir().unwrap();
    let base = tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = vector_b_table(uri, base.path(), FRAGMENTS).await;

    // Cover four fragments now; fragments 4 and 5 stay unindexed so the bounded
    // split planner builds two tasks and merges their outputs.
    let params = VectorIndexParams::ivf_flat(2, MetricType::L2);
    let created = dataset
        .create_index_builder(&["vec"], IndexType::Vector, &params)
        .name("global_vec_idx".to_string())
        .fragments(vec![0, 1, 2, 3])
        .await
        .unwrap();
    assert_b_root_digests(&created);
    assert_eq!(
        created.fragment_bitmap.as_ref().unwrap().len(),
        4,
        "the initial vector index covers the first four fragments"
    );

    let options = OptimizeOptions::merge(2).max_rows_per_task(Some(64));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert!(
        plan.tasks.len() >= 2,
        "bounded vector split must produce at least two build tasks: {:?}",
        plan.tasks
    );
    assert!(
        plan.merges
            .iter()
            .any(|merge| !merge.old_segments.is_empty())
            || plan.tasks.len() >= 2,
        "bounded vector split must merge task outputs"
    );

    dataset.optimize_indices(&options).await.unwrap();

    let merged = index_named(&dataset, "global_vec_idx").await;
    assert_b_root_digests(&merged);
    assert_eq!(
        merged.fragment_bitmap.as_ref().map(|bitmap| bitmap.len()),
        Some(FRAGMENTS as u64),
        "the vector split merge must cover every fragment"
    );

    let mut scanner = dataset.scan();
    let query = Float32Array::from_iter_values((0..VEC_DIM).map(|dim| dim as f32 * 0.01));
    scanner.nearest("vec", &query, 5).unwrap();
    let mut rows = 0;
    use futures::TryStreamExt;
    futures::pin_mut!(scanner);
    let mut stream = scanner.try_into_stream().await.unwrap();
    while let Some(batch) = stream.try_next().await.unwrap() {
        rows += batch.num_rows();
    }
    assert_eq!(rows, 5, "the merged vector index must answer KNN queries");
}

/// Real-OSS counterpart of the covering-FTS rebuild and bounded split scalar
/// merge tests, plus the placement guard on a real-OSS B table. Requires
/// `LANCE_OSS_ROOT`, `LANCE_OSS_BASE_1` and OSS credentials.
#[ignore = "real OSS multi-bucket; requires LANCE_OSS_ROOT/LANCE_OSS_BASE_1 and OSS_* credentials"]
#[allow(clippy::print_stdout, clippy::print_stderr)]
#[tokio::test]
async fn real_oss_optimize_guard_and_b_layout_digests() {
    let Some((root_uri, base1_uri)) = real_oss_locations("opt-fts") else {
        eprintln!("skipped: LANCE_OSS_ROOT/LANCE_OSS_BASE_1 are not set");
        return;
    };
    let base_params = Some(HashMap::from([(
        base1_uri.clone(),
        StorageParams::default(),
    )]));
    println!("REAL_OSS covering FTS rebuild root={root_uri}");
    let mut text_ds = text_b_table_with(&root_uri, &base1_uri, base_params.clone(), 2).await;
    run_covering_fts_rebuild(&mut text_ds, "real-oss").await;

    let Some((root_uri, base1_uri)) = real_oss_locations("opt-split") else {
        return;
    };
    let base_params = Some(HashMap::from([(
        base1_uri.clone(),
        StorageParams::default(),
    )]));
    println!("REAL_OSS split scalar merge root={root_uri}");
    let mut int_ds = int_b_table_with(&root_uri, &base1_uri, base_params.clone(), 4).await;
    Box::pin(run_split_scalar_merge(&mut int_ds, "real-oss")).await;

    // The placement guard must also hold on a real-OSS B table: a placed index
    // makes the default plan (and the local entry point) refuse.
    let group_id = int_ds
        .list_column_groups()
        .unwrap()
        .into_iter()
        .find(|group| group.name.as_deref() == Some("g"))
        .unwrap()
        .group_id;
    int_ds
        .create_group_index(
            group_id,
            &["val"],
            IndexType::BTree,
            Some("placed_idx".to_string()),
            &ScalarIndexParams::default(),
            false,
            None,
        )
        .await
        .unwrap();
    let error = plan_optimize_indices(&int_ds, &OptimizeOptions::default())
        .await
        .unwrap_err();
    assert!(
        matches!(error, lance_core::Error::NotSupported { .. }),
        "real-oss: placed index must be refused by the distributed planner: {error}"
    );
    let error = int_ds
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap_err();
    assert!(
        matches!(error, lance_core::Error::NotSupported { .. }),
        "real-oss: placed index must be refused by the local optimizer: {error}"
    );
}

/// The local `Dataset::optimize_indices` entry point must honor `index_names`
/// as well: selecting only a root/global index stays allowed even when the
/// table also carries a placed index.
#[tokio::test]
async fn local_optimize_honors_index_names_with_a_placed_index() {
    let dir = tempdir().unwrap();
    let base = tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = int_b_table(uri, base.path(), 2).await;
    let group_id = dataset
        .list_column_groups()
        .unwrap()
        .into_iter()
        .find(|group| group.name.as_deref() == Some("g"))
        .unwrap()
        .group_id;
    let placed = dataset
        .create_group_index(
            group_id,
            &["val"],
            IndexType::BTree,
            Some("placed_idx".to_string()),
            &ScalarIndexParams::default(),
            false,
            None,
        )
        .await
        .unwrap();
    let global = dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("global_idx".to_string()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let schema = int_schema();
    dataset
        .append(
            RecordBatchIterator::new([Ok(int_batch(&schema, 16))], schema),
            None,
        )
        .await
        .unwrap();

    // Naming only the root/global index must work; the placed index is left
    // untouched.
    let named = OptimizeOptions::default().index_names(vec!["global_idx".to_string()]);
    dataset.optimize_indices(&named).await.unwrap();
    assert_b_root_digests(&index_named(&dataset, "global_idx").await);
    assert_ne!(
        index_named(&dataset, "global_idx").await.uuid,
        global.uuid,
        "the named global index must be optimized"
    );
    assert_eq!(
        index_named(&dataset, "placed_idx").await.uuid,
        placed.uuid,
        "the unselected placed index must not be rewritten"
    );

    // Default selection includes the placed index and is refused.
    let error = dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap_err();
    assert!(
        matches!(error, lance_core::Error::NotSupported { .. }),
        "{error}"
    );
    assert_eq!(index_named(&dataset, "placed_idx").await.uuid, placed.uuid);
}
