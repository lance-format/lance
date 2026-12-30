// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! End-to-end tests for data-overlay index masking: a scalar index masks data overlay files so that
//! queries stay correct while overlays remain (stale index hits are dropped and new
//! matches are added by re-evaluating overlay-covered rows on the flat path).

use std::sync::Arc;

use futures::TryStreamExt;

use arrow_array::builder::{ListBuilder, StringBuilder};
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Int32Type, UInt64Type};
use arrow_array::{
    ArrayRef, Int32Array, RecordBatch, RecordBatchIterator, StringArray, record_batch,
};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use chrono::DateTime;
use lance_core::utils::address::RowAddress;
use lance_core::{ROW_ADDR, ROW_ID};
use lance_index::IndexType;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::BuiltinIndexType;
use lance_index::scalar::FullTextSearchQuery;
use lance_index::scalar::ScalarIndexParams;
use lance_index::scalar::TextQuery;
use lance_index::scalar::inverted::query::{
    BooleanQuery, FtsQuery, MatchQuery, MultiMatchQuery, Occur, PhraseQuery,
};
use lance_index::scalar::inverted::{DocumentGranularity, InvertedIndexParams};
use lance_index::scalar::minhash_lsh::MinHashQuery;
use lance_index::scalar::{AnyQuery, LabelListQuery, SargableQuery};
use lance_io::utils::CachedFileSize;
use lance_linalg::distance::MetricType;
use lance_select::{MaskDomain, RowSetOps};
use lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX;
use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
use lance_table::format::{DataFile, IndexMetadata, ROW_ID_FIELD_ID, RowIdMeta};
use lance_table_runtime::rowids::{
    INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, SPILL_ROW_LINEAGE_CONFIG_KEY,
};
use roaring::RoaringBitmap;
use rstest::rstest;

use datafusion::common::JoinType;
use datafusion::execution::SessionStateBuilder;
use datafusion::prelude::SessionContext;
use datafusion::scalar::ScalarValue;
use lance_file::version::LanceFileVersion;
use lance_file::writer::FileWriterOptions;

use crate::Dataset;
use crate::datafusion::LanceTableProvider;
use crate::datafusion::index_join::{IndexJoinRule, MAX_UNCOVERED_MAP_BYTES};
use crate::datafusion::lookup_index::load_lookup_index;
use crate::dataset::optimize::{CompactionMode, CompactionOptions, compact_files, remapping};
use crate::dataset::scanner::{IndexSplitPolicy, RowAddrMask, RowAddrTreeMap, SplitOptions};
use crate::dataset::transaction::{DataOverlayGroup, Operation, RewriteGroup, Transaction};
use crate::dataset::{
    ColumnAlteration, CommitBuilder, MergeInsertBuilder, MergeInsertWriteMode, NewColumnTransform,
    UpdateBuilder, WhenMatched, WhenNotMatched, WriteDestination, WriteParams,
};
use crate::index::frag_reuse_reader::tests::{persist_fixture, prepare_partition};
use crate::index::optimize::tests::execute_plan;
use crate::index::optimize::{OptimizeIndexTask, commit_optimize_indices, plan_optimize_indices};
use crate::index::vector::{VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY, VectorIndexParams};
use crate::index::{CreateIndexBuilder, DatasetIndexExt, loading::DatasetIndexInternalExt};
use crate::io::exec::filtered_read::{
    FilteredReadExec, FilteredReadOptions, FilteredReadThreadingMode,
};
#[cfg(feature = "substrait")]
use crate::io::exec::filtered_read_proto::{
    filtered_read_exec_from_proto, filtered_read_exec_from_proto_v2, filtered_read_exec_to_proto,
    filtered_read_exec_to_proto_v2,
};
use crate::io::exec::fts::FlatMatchQueryExec;
use crate::session::Session;
#[cfg(feature = "substrait")]
use datafusion::execution::SessionState;
use datafusion::execution::TaskContext;
use datafusion::physical_plan::ExecutionPlan;
#[cfg(feature = "substrait")]
use datafusion::physical_plan::{
    ChildrenPropertiesMode, ReplaceChildrenOptions, collect, stream::RecordBatchStreamAdapter,
};
#[cfg(feature = "substrait")]
use lance_datafusion::exec::OneShotExec;
#[cfg(feature = "substrait")]
use prost::Message;

/// Two-fragment Int32 dataset: `id` (field 0) = 0..12 and `age` (field 1) = id * 10,
/// six rows per file (fragments 0 and 1). In-memory store so overlay files can be written
/// with a store-relative `data/<name>.lance` path and committed against the dataset.
async fn create_base_dataset() -> Dataset {
    create_base_dataset_with(false).await
}

pub(super) async fn create_base_dataset_with(stable_row_ids: bool) -> Dataset {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, true),
        ArrowField::new("age", DataType::Int32, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..12)),
            Arc::new(Int32Array::from_iter_values((0..12).map(|v| v * 10))),
        ],
    )
    .unwrap();
    let write_params = WriteParams {
        max_rows_per_file: 6,
        enable_stable_row_ids: stable_row_ids,
        ..Default::default()
    };
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
    Dataset::write(reader, "memory://", Some(write_params))
        .await
        .unwrap()
}

async fn build_age_index(dataset: &mut Dataset) {
    dataset
        .create_index(
            &["age"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
}

/// Write an overlay file covering `fields` of `fragment_id` with `coverage` and the given
/// per-field value columns, then commit it as a `DataOverlay` transaction. `name` makes
/// the overlay file unique.
pub(super) async fn commit_overlay(
    dataset: Dataset,
    name: &str,
    fragment_id: u64,
    fields: &[i32],
    coverage: OverlayCoverage,
    columns: Vec<ArrayRef>,
) -> Dataset {
    let read_version = dataset.version().version;
    let overlay_schema = dataset.schema().project_by_ids(fields, true);

    let filename = format!("{name}.lance");
    // Use dataset.base so the path is absolute for file:// stores.
    // to_local_path() prepends '/' to the object_store path, so a bare
    // "data/foo.lance" would resolve to /data/foo.lance (root fs). With
    // base we get e.g. tmp/lance-bench/data/foo.lance → /tmp/lance-bench/data/foo.lance.
    // For memory:// stores base is empty so the result is the same as before.
    let path = dataset
        .table_state
        .base
        .clone()
        .join("data")
        .join(filename.as_str());
    let obj_writer = dataset.table_state.storage.create(&path).await.unwrap();
    let file_version = dataset.manifest.data_storage_format.lance_file_format();
    let mut writer = lance_file::versions::create_writer(
        file_version,
        obj_writer,
        overlay_schema,
        FileWriterOptions::default(),
    )
    .unwrap();

    for (i, array) in columns.into_iter().enumerate() {
        writer.write_column(i, array).await.unwrap();
    }
    let summary = writer.finish().await.unwrap();

    let mut data_file = DataFile::new_unstarted(filename, file_version);
    data_file.fields = writer
        .field_id_to_column_indices()
        .iter()
        .map(|(field_id, _)| *field_id as i32)
        .collect::<Vec<_>>()
        .into();
    data_file.column_indices = writer
        .field_id_to_column_indices()
        .iter()
        .map(|(_, column_index)| *column_index as i32)
        .collect::<Vec<_>>()
        .into();
    data_file.file_size_bytes = CachedFileSize::new(summary.size_bytes);

    let overlay = DataOverlayFile {
        data_file,
        coverage,
        committed_version: 0,
    };
    Dataset::commit(
        WriteDestination::Dataset(Arc::new(dataset)),
        Operation::DataOverlay {
            groups: vec![DataOverlayGroup {
                fragment_id,
                overlays: vec![overlay],
            }],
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

fn scalar_params(index_type: IndexType) -> ScalarIndexParams {
    match index_type {
        IndexType::Bitmap => ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap),
        IndexType::ZoneMap => ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
        IndexType::BloomFilter => ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter),
        IndexType::NGram => ScalarIndexParams::for_builtin(BuiltinIndexType::NGram),
        IndexType::Fm => ScalarIndexParams::for_builtin(BuiltinIndexType::Fm),
        _ => ScalarIndexParams::default(),
    }
}

/// One uncommitted segment per live fragment, committed together under `name`. Returns the
/// manifest version the segments were built from (their `dataset_version`).
async fn commit_single_fragment_segments(
    dataset: &mut Dataset,
    column: &str,
    index_type: IndexType,
    name: &str,
) -> u64 {
    let params = scalar_params(index_type);
    let fragment_ids = dataset
        .get_fragments()
        .into_iter()
        .map(|fragment| fragment.id() as u32)
        .collect::<Vec<_>>();
    let mut segments = Vec::with_capacity(fragment_ids.len());
    for fragment_id in fragment_ids {
        segments.push(
            CreateIndexBuilder::new(dataset, &[column], index_type, &params)
                .name(name.to_string())
                .fragments(vec![fragment_id])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    let source_version = segments[0].dataset_version;
    dataset
        .commit_existing_index_segments(name, column, segments)
        .await
        .unwrap();
    source_version
}

/// [`commit_overlay`] of `age` (field 1) for the given `(offset, value)` rows of `fragment_id`.
async fn overlay_age(
    dataset: Dataset,
    name: &str,
    fragment_id: u64,
    rows: &[(u32, Option<i32>)],
) -> Dataset {
    commit_overlay(
        dataset,
        name,
        fragment_id,
        &[1],
        OverlayCoverage::dense(rows.iter().map(|(offset, _)| *offset).collect()),
        vec![i32_array(rows.iter().map(|(_, value)| *value))],
    )
    .await
}

/// Merges `name`'s segments and the unindexed fragments into one segment that covers
/// `fragments` and is stamped with the manifest the merge read.
async fn optimize_into_one_segment(
    dataset: &mut Dataset,
    name: &str,
    options: &OptimizeOptions,
    fragments: &[u32],
) -> IndexMetadata {
    let built_from = dataset.manifest.version;
    dataset.optimize_indices(options).await.unwrap();
    let committed = dataset.load_indices_by_name(name).await.unwrap();
    assert_eq!(committed.len(), 1, "{committed:?}");
    assert_eq!(
        committed[0].fragment_bitmap,
        Some(fragments.iter().copied().collect())
    );
    assert_eq!(committed[0].dataset_version, built_from);
    committed[0].clone()
}

/// One segment and nothing unindexed: another optimize leaves `segment` as it is.
async fn assert_optimize_is_noop(
    dataset: &mut Dataset,
    options: &OptimizeOptions,
    segment: &IndexMetadata,
) {
    let steady_version = dataset.manifest.version;
    dataset.optimize_indices(options).await.unwrap();
    assert_eq!(dataset.manifest.version, steady_version);
    let again = dataset.load_indices_by_name(&segment.name).await.unwrap();
    assert_eq!(again.len(), 1);
    assert_eq!(again[0].uuid, segment.uuid);
    assert_eq!(again[0].dataset_version, segment.dataset_version);
    assert_eq!(again[0].fragment_bitmap, segment.fragment_bitmap);
}

/// Rows the index files themselves hold for `query`, before the scanner applies coverage or
/// masks: what the merge wrote, not what a query returns.
pub(super) async fn scalar_index_hits(
    dataset: &Dataset,
    column: &str,
    index_name: &str,
    query: &dyn AnyQuery,
) -> u64 {
    let index = crate::index::scalar_logical::open_named_scalar_index(
        dataset,
        column,
        index_name,
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();
    let result = index.search(query, &NoOpMetricsCollector).await.unwrap();
    result.row_addrs().true_rows().len().unwrap()
}

/// [`scalar_index_hits`] for `age = value` on the `age_idx` index.
async fn age_hits(dataset: &Dataset, value: i32) -> u64 {
    scalar_index_hits(
        dataset,
        "age",
        "age_idx",
        &SargableQuery::Equals(ScalarValue::Int32(Some(value))),
    )
    .await
}

/// The indexed scan and the index-disabled scan both return exactly `expected`. The flat path
/// reads overlays and deletion vectors itself, so it is the oracle for what the index returns.
async fn assert_ids_match_oracle(dataset: &Dataset, filter: &str, expected: &[i32]) {
    assert_eq!(
        ids_matching(dataset, filter).await,
        expected,
        "indexed scan: {filter}"
    );
    let mut scanner = dataset.scan();
    scanner
        .filter(filter)
        .unwrap()
        .project(&["id"])
        .unwrap()
        .use_scalar_index(false);
    let batch = scanner.try_into_batch().await.unwrap();
    let mut ids = ids_from_batches(std::slice::from_ref(&batch));
    ids.sort_unstable();
    assert_eq!(ids, expected, "index-disabled scan: {filter}");
}

/// The plan for `filter` answers from the index for every fragment: a fragment no segment
/// covers would add a `LanceScan` branch for it.
async fn assert_answered_by_index(dataset: &Dataset, filter: &str) {
    let plan = dataset
        .scan()
        .filter(filter)
        .unwrap()
        .project(&["id"])
        .unwrap()
        .explain_plan(false)
        .await
        .unwrap();
    assert!(plan.contains("ScalarIndexQuery"), "{filter}: {plan}");
    assert!(
        !plan.contains("LanceScan"),
        "{filter}: a fragment fell back to a scan: {plan}"
    );
}

/// Sorted `id` values returned by a filtered scan.
pub(super) async fn ids_matching(dataset: &Dataset, filter: &str) -> Vec<i32> {
    ids_matching_opts(dataset, filter, false).await
}

/// Like [`ids_matching`] but lets a test enable `fast_search()`, which skips unindexed
/// fragments. Overlay masking on indexed fragments must still apply regardless.
async fn ids_matching_opts(dataset: &Dataset, filter: &str, fast_search: bool) -> Vec<i32> {
    let mut scanner = dataset.scan();
    scanner.filter(filter).unwrap().project(&["id"]).unwrap();
    if fast_search {
        scanner.fast_search();
    }
    let batch = scanner.try_into_batch().await.unwrap();
    let mut ids = ids_from_batches(std::slice::from_ref(&batch));
    ids.sort_unstable();
    ids
}

/// Concatenate the `id` (Int32) column from each batch, in batch order.
fn ids_from_batches(batches: &[RecordBatch]) -> Vec<i32> {
    batches
        .iter()
        .flat_map(|b| {
            b.column_by_name("id")
                .unwrap()
                .as_primitive::<Int32Type>()
                .values()
                .to_vec()
        })
        .collect()
}

pub(super) fn i32_array(values: impl IntoIterator<Item = Option<i32>>) -> ArrayRef {
    Arc::new(Int32Array::from_iter(values))
}

fn string_lists(rows: &[&[&str]]) -> ArrayRef {
    let mut builder = ListBuilder::new(StringBuilder::new());
    for row in rows {
        for value in *row {
            builder.values().append_value(value);
        }
        builder.append(true);
    }
    Arc::new(builder.finish())
}

fn null_string_list() -> ArrayRef {
    let mut builder = ListBuilder::new(StringBuilder::new());
    builder.append_null();
    Arc::new(builder.finish())
}

fn fsl(rows: Vec<Vec<f32>>, dim: i32) -> ArrayRef {
    let flat: Vec<f32> = rows.into_iter().flatten().collect();
    let item = Arc::new(ArrowField::new("item", DataType::Float32, true));
    Arc::new(
        arrow_array::FixedSizeListArray::try_new(
            item,
            dim,
            Arc::new(arrow_array::Float32Array::from(flat)),
            None,
        )
        .unwrap(),
    )
}

#[rstest]
#[tokio::test]
async fn test_fragment_pruning_retains_overlay_matches(
    #[values(false, true)] stable_row_ids: bool,
) {
    let mut dataset = create_base_dataset_with(stable_row_ids).await;
    let batch = record_batch!(("id", Int32, [12]), ("age", Int32, [120])).unwrap();
    dataset
        .append(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            None,
        )
        .await
        .unwrap();
    commit_single_fragment_segments(&mut dataset, "age", IndexType::ZoneMap, "age_idx").await;

    let snapshot = dataset.clone();
    let dataset = overlay_age(dataset, "pruning_age_overlay", 0, &[(1, Some(999))]).await;
    let filter = crate::dataset::scanner::ExprFilter::Sql("age = 999".into());
    let candidates = dataset
        .candidate_fragment_ids(filter.clone())
        .await
        .unwrap();
    assert_eq!(candidates, RoaringBitmap::from_iter([0]));
    assert!(
        snapshot
            .candidate_fragment_ids(filter)
            .await
            .unwrap()
            .is_empty()
    );

    let filter = crate::dataset::scanner::ExprFilter::Sql("age IN (60, 999)".into());
    assert_eq!(
        snapshot
            .candidate_fragment_ids(filter.clone())
            .await
            .unwrap(),
        RoaringBitmap::from_iter([1])
    );
    assert_eq!(
        dataset.candidate_fragment_ids(filter).await.unwrap(),
        RoaringBitmap::from_iter([0, 1])
    );

    let mut scan = dataset.scan();
    let matching = scan
        .with_fragments(vec![dataset.fragments()[0].clone()])
        .use_scalar_index(false)
        .filter("age = 999")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(matching.num_rows(), 1);
    assert_eq!(ids_matching(&dataset, "age = 999").await, vec![1]);
}

/// A newer overlay on the indexed field drops stale index hits (the old value no longer
/// matches) and surfaces new matches (the new value is found even though the index never
/// saw it). Mirrors the spec's Bob 25 -> 26 worked example.
///
/// Parametrized over `stable_row_ids` to cover the address-based stale-Take path under both
/// row-id schemes.
#[rstest]
#[tokio::test]
async fn test_overlay_stale_drop_and_new_match(#[values(false, true)] stable_row_ids: bool) {
    let mut dataset = create_base_dataset_with(stable_row_ids).await;
    build_age_index(&mut dataset).await;

    // Fragment 0, offset 1 is id=1, age=10. The overlay (committed after the index)
    // changes its age to 999.
    let dataset = commit_overlay(
        dataset,
        "age_overlay",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![i32_array([Some(999)])],
    )
    .await;

    // Stale-drop: the index still holds age=10 for id=1, but its current value is 999,
    // so it must not be returned.
    assert_eq!(ids_matching(&dataset, "age = 10").await, Vec::<i32>::new());
    // New-match: the index never saw age=999, but re-evaluation finds it.
    assert_eq!(ids_matching(&dataset, "age = 999").await, vec![1]);
    // An untouched indexed value is unaffected.
    assert_eq!(ids_matching(&dataset, "age = 20").await, vec![2]);

    // Only the overlaid fragment gets the smaller unindexed row cap.
    let policy = IndexSplitPolicy::default().with_unindexed_max_rows(3);
    for (predicate, expected) in [("age = 10", vec![]), ("age = 999", vec![1])] {
        let mut scan = dataset.scan();
        scan.project(&["id"]).unwrap().filter(predicate).unwrap();
        let splits = scan
            .plan_splits_by_index(&SplitOptions::default(), &policy)
            .await
            .unwrap();
        assert_eq!(
            splits.iter().map(|s| s[0].row_count).collect::<Vec<_>>(),
            [3, 3, 6]
        );
        let mut ids = Vec::new();
        for split in splits {
            let mut worker = scan.clone();
            worker.with_fragment_slices(&split).await.unwrap();
            let batch = worker.try_into_batch().await.unwrap();
            ids.extend_from_slice(batch["id"].as_primitive::<Int32Type>().values());
        }
        assert_eq!(ids, expected);
    }
}

#[tokio::test]
async fn lookup_snapshot_is_pinned() {
    let mut dataset = create_base_dataset().await;
    build_age_index(&mut dataset).await;
    let original = Arc::new(dataset);
    let old = load_lookup_index(&original, "age").await.unwrap().unwrap();
    let updated = Arc::new(
        overlay_age(
            original.as_ref().clone(),
            "age_change",
            0,
            &[(2, Some(999))],
        )
        .await,
    );
    let fresh = load_lookup_index(&updated, "age").await.unwrap().unwrap();
    assert!(old.stale_rows.is_empty());
    assert!(fresh.stale_rows[&0].contains(2));

    let ctx = SessionContext::new();
    let target = ctx
        .read_table(Arc::new(LanceTableProvider::new(updated, false, false)))
        .unwrap();
    let source = ctx
        .read_batch(record_batch!(("probe", Int32, [20, 999])).unwrap())
        .unwrap();
    let (state, plan) = target
        .join(source, JoinType::Right, &["age"], &["probe"], None)
        .unwrap()
        .select_columns(&["age", "probe"])
        .unwrap()
        .into_parts();

    // The same scan is eligible only with the lookup that knows about the overlay.
    for (key, eligible) in [(old, false), (fresh, true)] {
        let rule = IndexJoinRule::new(Arc::new(key), MAX_UNCOVERED_MAP_BYTES);
        let state = SessionStateBuilder::new_from_existing(state.clone())
            .with_optimizer_rule(Arc::new(rule))
            .build();
        let optimized = state.optimize(&plan).unwrap();
        let display = optimized.display_indent().to_string();
        assert_eq!(display.contains("IndexJoin"), eligible, "{display}");
    }
}

#[rstest]
#[tokio::test]
async fn test_overlay_visibility_is_snapshot_scoped(#[values(false, true)] stable_row_ids: bool) {
    let mut original = create_base_dataset_with(stable_row_ids).await;
    build_age_index(&mut original).await;
    let updated = overlay_age(original.clone(), "snapshot_age", 0, &[(2, Some(999))]).await;
    let mut deleted = updated.clone();
    deleted.delete("id = 2 OR id = 0").await.unwrap();

    assert_ids_match_oracle(&original, "age = 20", &[2]).await;
    assert_ids_match_oracle(&original, "age = 999", &[]).await;
    assert_ids_match_oracle(&updated, "age = 20", &[]).await;
    assert_ids_match_oracle(&updated, "age = 999", &[2]).await;
    assert_ids_match_oracle(&deleted, "age = 999", &[]).await;
    assert_ids_match_oracle(&deleted, "age = 70", &[7]).await;
    let mut strict = updated.scan();
    strict
        .scalar_index_policy(crate::dataset::scanner::ScalarIndexPolicy::RequireFull)
        .filter("age = 999")
        .unwrap();
    let error = strict.create_plan().await.unwrap_err();
    assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
    assert!(error.to_string().contains("stale index rows"), "{error}");

    // Reusing the same session after newer reads must not cache a snapshot mask.
    assert_ids_match_oracle(&original, "age = 20", &[2]).await;
    assert_eq!(
        ids_matching_opts(&updated, "age = 999", true).await,
        vec![2]
    );
}

#[rstest]
#[tokio::test]
async fn test_overlay_replay_does_not_duplicate_uncovered_fragments(
    #[values(false, true)] stable_row_ids: bool,
) {
    let mut dataset = create_base_dataset_with(stable_row_ids).await;
    for (column, name, fragment) in [("age", "age_idx", 0), ("id", "id_idx", 1)] {
        let segment = CreateIndexBuilder::new(
            &mut dataset,
            &[column],
            IndexType::BTree,
            &ScalarIndexParams::default(),
        )
        .name(name.to_string())
        .fragments(vec![fragment])
        .execute_uncommitted()
        .await
        .unwrap();
        dataset
            .commit_existing_index_segments(name, column, vec![segment])
            .await
            .unwrap();
    }
    let dataset = overlay_age(dataset, "uncovered_age", 0, &[(2, Some(999))]).await;
    // Neither fragment has all leaves of this expression. The full scan already
    // reads the overlaid row, so a separate replay would duplicate its identity.
    assert_ids_match_oracle(&dataset, "age = 999 OR id = 7", &[2, 7]).await;
}

#[rstest]
#[tokio::test]
async fn test_overlay_mixed_coverage_replay(
    #[values(false, true)] stable_row_ids: bool,
    #[values(false, true)] fast_search: bool,
) {
    let mut dataset = create_base_dataset_with(stable_row_ids).await;
    append_age_fragment(&mut dataset, 12..18).await;
    for (column, fragments) in [("age", vec![0, 1]), ("id", vec![0, 2])] {
        let name = format!("{column}_idx");
        let segment = CreateIndexBuilder::new(
            &mut dataset,
            &[column],
            IndexType::BTree,
            &ScalarIndexParams::default(),
        )
        .name(name.clone())
        .fragments(fragments)
        .execute_uncommitted()
        .await
        .unwrap();
        dataset
            .commit_existing_index_segments(&name, column, vec![segment])
            .await
            .unwrap();
    }
    for fragment in 0..3 {
        dataset = overlay_age(
            dataset,
            &format!("mixed_{fragment}"),
            fragment,
            &[(1, Some(999))],
        )
        .await;
    }
    let predicate = "age = 999 OR id = 2";
    let expected = if fast_search {
        vec![1, 2]
    } else {
        vec![1, 2, 7, 13]
    };
    assert_eq!(
        ids_matching_opts(&dataset, predicate, fast_search).await,
        expected
    );
    if !fast_search {
        assert_ids_match_oracle(&dataset, predicate, &expected).await;
    }
    let mut scan = dataset.scan();
    scan.with_fragments(
        dataset
            .fragments()
            .iter()
            .filter(|f| f.id != 2)
            .cloned()
            .collect(),
    )
    .with_physical_row_addr_prefilter(
        [
            u64::from(RowAddress::new_from_parts(0, 2)),
            u64::from(RowAddress::new_from_parts(1, 1)),
        ]
        .into_iter()
        .collect(),
    )
    .filter(predicate)
    .unwrap()
    .project(&["id"])
    .unwrap();
    if fast_search {
        scan.fast_search();
    }
    let batch = scan.try_into_batch().await.unwrap();
    let mut ids = ids_from_batches(&[batch]);
    ids.sort_unstable();
    assert_eq!(ids, if fast_search { vec![2] } else { vec![2, 7] });
}

#[rstest]
#[tokio::test]
async fn test_sparse_overlay_fields_and_precedence(#[values(false, true)] stable_row_ids: bool) {
    let mut dataset = create_base_dataset_with(stable_row_ids).await;
    build_age_index(&mut dataset).await;
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset = commit_overlay(
        dataset,
        "sparse_columns",
        1,
        &[0, 1],
        OverlayCoverage::sparse(vec![
            [1].into_iter().collect(),
            [2, 3].into_iter().collect(),
        ]),
        vec![i32_array([Some(777)]), i32_array([Some(999), Some(888)])],
    )
    .await;
    dataset = overlay_age(dataset, "sparse_newest", 1, &[(2, None)]).await;
    for compact in [false, true] {
        if compact {
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 32,
                    max_overlays_per_fragment: Some(0),
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
        }
        assert_ids_match_oracle(&dataset, "age = 70", &[777]).await;
        assert_ids_match_oracle(&dataset, "age = 999", &[]).await;
        assert_ids_match_oracle(&dataset, "age IS NULL", &[8]).await;
        assert_ids_match_oracle(&dataset, "age = 888 OR id = 777", &[9, 777]).await;
    }
}

#[rstest]
#[tokio::test]
async fn test_selected_scalar_segments_use_their_own_overlay_watermarks(
    #[values(false, true)] stable_row_ids: bool,
) {
    let mut dataset = create_base_dataset_with(stable_row_ids).await;
    let params = ScalarIndexParams::default();
    let old = CreateIndexBuilder::new(&mut dataset, &["age"], IndexType::BTree, &params)
        .name("age_idx".into())
        .fragments(vec![0])
        .execute_uncommitted()
        .await
        .unwrap();
    dataset = overlay_age(dataset, "old_segment", 0, &[(1, Some(999))]).await;
    dataset = overlay_age(dataset, "new_segment", 1, &[(2, Some(888))]).await;
    let new = CreateIndexBuilder::new(&mut dataset, &["age"], IndexType::BTree, &params)
        .name("age_idx".into())
        .fragments(vec![1])
        .execute_uncommitted()
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments("age_idx", "age", vec![old, new])
        .await
        .unwrap();
    let segments = dataset.load_indices_by_name("age_idx").await.unwrap();
    assert_eq!(segments.len(), 2);
    assert_ne!(segments[0].dataset_version, segments[1].dataset_version);
    for segment in &segments {
        let fragment = segment
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .iter()
            .next()
            .unwrap();
        let (current, old) = if fragment == 0 { (999, 10) } else { (888, 80) };
        for (value, expected) in [(current, 1), (old, 0)] {
            assert_eq!(
                dataset
                    .count_indexed_rows(
                        "age_idx",
                        &format!("age = {value}"),
                        Some(&[segment.uuid]),
                        Some(&[fragment])
                    )
                    .await
                    .unwrap(),
                expected
            );
        }
    }
    assert_ids_match_oracle(&dataset, "age = 999 OR age = 888", &[1, 8]).await;
}

/// The scalar-index stale-row replay is a second read branch. A physical row selection must
/// constrain it too, otherwise an overlaid row outside the requested slice can be reintroduced.
#[rstest]
#[case::physical("physical")]
#[case::allow("allow")]
#[case::block("block")]
#[tokio::test]
async fn test_overlay_matches_respect_physical_row_selection(
    #[values(false, true)] stable_row_ids: bool,
    #[case] selection: &str,
) {
    let mut dataset = create_base_dataset_with(stable_row_ids).await;
    build_age_index(&mut dataset).await;

    let dataset = commit_overlay(
        dataset,
        "age_physical_selection",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![i32_array([Some(999)])],
    )
    .await;

    let unselected_row_addr = u64::from(RowAddress::new_from_parts(0, 2));
    let mut scanner = dataset.scan();
    match selection {
        "physical" => {
            scanner
                .with_physical_row_addr_prefilter(RowAddrTreeMap::from_iter([unselected_row_addr]));
        }
        "allow" => {
            scanner
                .with_row_id_prefilter(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([2])));
        }
        "block" => {
            scanner.with_row_id_prefilter(RowAddrMask::from_block(RowAddrTreeMap::from_iter([1])));
        }
        _ => unreachable!(),
    }
    scanner
        .filter("age = 999")
        .unwrap()
        .project(&["id"])
        .unwrap();
    assert_eq!(scanner.try_into_batch().await.unwrap().num_rows(), 0);

    let updated_row_addr = u64::from(RowAddress::new_from_parts(0, 1));
    let mut scanner = dataset.scan();
    match selection {
        "physical" => {
            scanner.with_physical_row_addr_prefilter(RowAddrTreeMap::from_iter([updated_row_addr]));
        }
        "allow" => {
            scanner
                .with_row_id_prefilter(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([1])));
        }
        "block" => {
            scanner.with_row_id_prefilter(RowAddrMask::from_block(RowAddrTreeMap::from_iter([2])));
        }
        _ => unreachable!(),
    }
    scanner
        .filter("age = 999")
        .unwrap()
        .project(&["id"])
        .unwrap();
    assert_eq!(
        ids_from_batches(&[scanner.try_into_batch().await.unwrap()]),
        vec![1]
    );
}

async fn create_spilled_replay_dataset(rows: i32, session: Arc<Session>) -> Dataset {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("age", DataType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..rows)),
            Arc::new(Int32Array::from_iter_values(
                (0..rows).map(|id| if (4..=8).contains(&id) { 42 } else { 0 }),
            )),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: (rows / 2) as usize,
            enable_stable_row_ids: true,
            session: Some(session),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .update_config([
            (SPILL_ROW_LINEAGE_CONFIG_KEY, "true"),
            (INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, "0"),
        ])
        .await
        .unwrap();
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: rows as usize,
            compaction_mode: Some(CompactionMode::ForceBinaryCopy),
            num_threads: Some(1),
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let fragments = dataset.get_fragments();
    assert_eq!(fragments.len(), 1);
    assert!(matches!(
        fragments[0].metadata().row_id_meta,
        Some(RowIdMeta::Column)
    ));
    dataset
}

#[tokio::test]
async fn test_sparse_negated_overlay_replay_with_spilled_row_ids() {
    const ROWS: i32 = 140_000;
    let session = Arc::new(Session::default().with_read_memory_limit(1 << 20));
    let mut dataset = create_spilled_replay_dataset(ROWS, session).await;
    let fragment_id = dataset.fragments()[0].id as u32;
    build_age_index(&mut dataset).await;
    dataset.delete("id % 2 = 1").await.unwrap();
    let mut dataset = commit_overlay(
        dataset,
        "age_spilled_replay",
        u64::from(fragment_id),
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([4, 6, 8, 10])),
        vec![i32_array([Some(54), Some(0), Some(58), Some(50)])],
    )
    .await;
    let address = |offset| u64::from(RowAddress::new_from_parts(fragment_id, offset));
    let selection = RowAddrTreeMap::from_iter([4, 5, 6, 10, 12].map(address));
    for use_index in [false, true] {
        let mut scanner = dataset.scan();
        scanner
            .with_physical_row_addr_prefilter(selection.clone())
            .filter("age NOT IN (0)")
            .unwrap()
            .project(&["id", "age"])
            .unwrap()
            .with_row_id()
            .with_row_address()
            .use_scalar_index(use_index);
        let result = scanner.try_into_batch().await.unwrap();
        let mut identities: Vec<_> = (0..result.num_rows())
            .map(|row| {
                (
                    result["id"].as_primitive::<Int32Type>().value(row),
                    result["age"].as_primitive::<Int32Type>().value(row),
                    result[ROW_ID].as_primitive::<UInt64Type>().value(row),
                    result[ROW_ADDR].as_primitive::<UInt64Type>().value(row),
                )
            })
            .collect();
        identities.sort_unstable();
        assert_eq!(
            identities,
            [(4, 54, 4, address(4)), (10, 50, 10, address(10))]
        );
    }

    // System-only reads over the deleted suffix must have no read windows,
    // even when the request spans multiple windows or looks dense before deletes.
    dataset.delete("id >= 66000").await.unwrap();
    for step in [1, 5] {
        let selection = RowAddrTreeMap::from_iter((66_000..ROWS as u32).step_by(step).map(address));
        let mut scanner = dataset.scan();
        scanner
            .empty_project()
            .unwrap()
            .with_physical_row_addr_prefilter(selection.clone())
            .with_row_id()
            .use_scalar_index(false);
        assert_eq!(scanner.try_into_batch().await.unwrap().num_rows(), 0);

        #[cfg(feature = "substrait")]
        {
            let dataset = Arc::new(dataset.clone());
            let ctx = datafusion::prelude::SessionContext::new();
            let options = FilteredReadOptions::new(dataset.empty_projection().with_row_id())
                .with_physical_row_addr_prefilter(Arc::new(selection));
            let read = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
            read.get_or_create_plan(ctx.task_ctx()).await.unwrap();
            let proto = filtered_read_exec_to_proto(&read, &ctx.state())
                .await
                .unwrap();
            assert!(proto.plan.is_some());
            let imported = filtered_read_exec_from_proto(proto, Some(dataset), None, &ctx.state())
                .await
                .unwrap();
            let mut result = imported.execute(0, ctx.task_ctx()).unwrap();
            assert!(result.try_next().await.unwrap().is_none());
            assert_eq!(
                imported
                    .metrics()
                    .unwrap()
                    .sum_by_name("rows_scanned")
                    .unwrap()
                    .as_usize(),
                0
            );
        }
    }

    let selection =
        RowAddrTreeMap::from_iter([4, 65_531, 65_534, 65_536, 65_538, 66_000].map(address));
    let mut scanner = dataset.scan();
    scanner
        .empty_project()
        .unwrap()
        .with_physical_row_addr_prefilter(selection)
        .with_row_id()
        .use_scalar_index(false)
        .scan_in_order(true)
        .limit(Some(3), Some(1))
        .unwrap();
    let output = scanner.try_into_batch().await.unwrap();
    assert_eq!(
        output[ROW_ID]
            .as_primitive::<UInt64Type>()
            .values()
            .as_ref(),
        &[65_534, 65_536, 65_538]
    );
}

#[tokio::test]
async fn test_cancelled_multipart_replay_releases_spilled_lineage() {
    let session = Arc::new(Session::default().with_read_memory_limit(64 << 20));
    let dataset = Arc::new(create_spilled_replay_dataset(140_000, session.clone()).await);
    let fragment_id = dataset.fragments()[0].id as u32;
    let selection = RowAddrTreeMap::from_iter(
        // 70,000 offsets exceed the eager limit and span multiple read windows
        // without reading the lineage while preparing the fixture.
        (0..140_000)
            .step_by(2)
            .map(|offset| u64::from(RowAddress::new_from_parts(fragment_id, offset))),
    );
    let options = FilteredReadOptions::new(dataset.empty_projection().with_row_id())
        .with_physical_row_addr_prefilter(Arc::new(selection))
        .with_threading_mode(FilteredReadThreadingMode::MultiplePartitions(2))
        .with_fragment_readahead(2)
        .with_batch_size(32);
    let plan = FilteredReadExec::try_new(dataset, options, None).unwrap();
    let task = Arc::new(TaskContext::default());
    let mut first = plan.execute(0, task.clone()).unwrap();
    let mut second = plan.execute(1, task).unwrap();
    let (a, b) = futures::try_join!(first.try_next(), second.try_next()).unwrap();
    assert!(a.is_some_and(|batch| batch.num_rows() > 0));
    assert!(b.is_some_and(|batch| batch.num_rows() > 0));
    let budget = session.read_budget().unwrap();
    assert!(budget.reserved_bytes() >= 140_000 * size_of::<u64>() as u64);
    drop((first, second));

    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while budget.reserved_bytes() != 0 || budget.waiting_readers() != 0 {
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("cancelled partitions still own read reservations");
    assert!(
        plan.plan().is_some(),
        "the plan must outlive both consumers"
    );
}

/// A column repack moves base values without changing them, so an overlay on
/// the fragment keeps shadowing the base it was written over.
#[tokio::test]
async fn repack_columns_preserves_data_overlay() {
    let mut dataset = create_base_dataset().await;
    // A backfill gives each fragment a second file, so a limit of 1 repacks.
    dataset
        .add_columns(
            crate::dataset::NewColumnTransform::SqlExpressions(vec![(
                "ext".into(),
                "id + 1".into(),
            )]),
            None,
            None,
        )
        .await
        .unwrap();
    // Fragment 0, offset 1 is id=1, age=10; the overlay changes its age to 999.
    let mut dataset = commit_overlay(
        dataset,
        "age_overlay",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![i32_array([Some(999)])],
    )
    .await;
    assert_eq!(ids_matching(&dataset, "age = 999").await, vec![1]);

    // Merge both files, `age`, the overlaid column, included. Its values only
    // moved, so the overlay on `age` must survive and keep shadowing the base.
    let options = crate::dataset::optimize::CompactionOptions {
        max_data_files_per_fragment: Some(1),
        scope: crate::dataset::optimize::CompactionScope::RepackColumns,
        ..Default::default()
    };
    crate::dataset::optimize::compact_files(&mut dataset, options, None)
        .await
        .unwrap();
    assert_eq!(dataset.get_fragment(0).unwrap().metadata().files.len(), 1);

    assert_eq!(
        dataset.get_fragment(0).unwrap().metadata().overlays.len(),
        1,
        "the data overlay must survive the rewrite"
    );
    // The overlaid value still shadows the base: age=999 for id=1, old 10 gone.
    assert_eq!(ids_matching(&dataset, "age = 999").await, vec![1]);
    assert_eq!(ids_matching(&dataset, "age = 10").await, Vec::<i32>::new());
    dataset.validate().await.unwrap();
}

/// Row-level BTree precision: when one row in a covered fragment is stale, only that row is
/// blocked from the index result and re-evaluated on the stale-Take path. Non-stale rows in
/// the same fragment (including one that matches the predicate) remain on the indexed path.
///
/// Setup: fragment 0 has id=5 → age=50 (not stale). Overlay id=1 → age=50 (stale).
/// After the overlay two rows in fragment 0 have age=50. The row-level optimization must
/// return both: id=5 from the index and id=1 from the stale-Take path.
///
/// Parametrized over `stable_row_ids`: with stable row ids enabled the stale-Take path must
/// identify rows by physical address, not `_rowid`, or it would take the wrong rows.
#[rstest]
#[tokio::test]
async fn test_btree_overlay_row_level_precision(#[values(false, true)] stable_row_ids: bool) {
    let mut dataset = create_base_dataset_with(stable_row_ids).await;
    build_age_index(&mut dataset).await;

    // Fragment 0: ids 0-5, ages 0,10,20,30,40,50. Overlay offset 1 (id=1): age 10→50.
    // After this both id=1 and id=5 have age=50, in the same fragment.
    let dataset = commit_overlay(
        dataset,
        "age_row_level",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![i32_array([Some(50)])],
    )
    .await;

    // Stale drop: id=1's old age=10 entry must not appear.
    assert_eq!(ids_matching(&dataset, "age = 10").await, Vec::<i32>::new());

    // id=5 via index + id=1 via stale-Take path — both in fragment 0.
    assert_eq!(ids_matching(&dataset, "age = 50").await, vec![1, 5]);

    // Non-stale rows in the same fragment still return correctly.
    assert_eq!(ids_matching(&dataset, "age = 20").await, vec![2]);
    assert_eq!(ids_matching(&dataset, "age = 30").await, vec![3]);
}

/// `fast_search` skips *unindexed fragments*, but overlay masking on indexed fragments must
/// still apply: the drop-stale block and the stale-Take re-eval both run regardless of
/// `fast_search` on the scalar path. A regression that gated overlay masking behind
/// `!fast_search` would leak id=1's stale age=10 hit here.
#[rstest]
#[tokio::test]
async fn test_btree_overlay_masked_under_fast_search(#[values(false, true)] stable_row_ids: bool) {
    let mut dataset = create_base_dataset_with(stable_row_ids).await;
    build_age_index(&mut dataset).await;

    // Fragment 0, offset 1 is id=1, age=10. Overlay (committed after the index) → age=999.
    let dataset = commit_overlay(
        dataset,
        "age_fast_search",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![i32_array([Some(999)])],
    )
    .await;

    // Stale hit dropped even under fast_search — the block is not gated by fast_search.
    assert_eq!(
        ids_matching_opts(&dataset, "age = 10", true).await,
        Vec::<i32>::new()
    );
    // The scalar re-eval path is likewise not gated, so the new value is still surfaced.
    assert_eq!(
        ids_matching_opts(&dataset, "age = 999", true).await,
        vec![1]
    );
    // An untouched indexed value on the same fragment is unaffected.
    assert_eq!(ids_matching_opts(&dataset, "age = 20", true).await, vec![2]);

    // COUNT(*) must preserve both stale-hit exclusion and current-value replay.
    // The ordinary scanner currently keeps the union rather than pushing the
    // count into the raw scalar mask.
    for (predicate, expected) in [("age = 10", 0), ("age = 999", 1), ("age >= 0", 12)] {
        assert_eq!(
            dataset
                .count_rows(Some(predicate.to_string()))
                .await
                .unwrap(),
            expected
        );
        let mut scanner = dataset.scan();
        scanner.fast_search().filter(predicate).unwrap();
        assert_eq!(scanner.count_rows().await.unwrap(), expected as u64);
        let mut reference = dataset.scan();
        reference.use_scalar_index(false).filter(predicate).unwrap();
        assert_eq!(
            reference.try_into_batch().await.unwrap().num_rows(),
            expected
        );
    }
    let mut scanner = dataset.scan();
    scanner.filter("age = 999").unwrap();
    scanner
        .aggregate(
            crate::dataset::scanner::AggregateExpr::builder()
                .count_star()
                .build(),
        )
        .unwrap();
    let plan = scanner.create_plan().await.unwrap();
    let display = datafusion::physical_plan::displayable(plan.as_ref())
        .indent(true)
        .to_string();
    assert!(display.contains("UnionExec"), "{display}");
    assert!(!display.contains("CountFromMask"), "{display}");
}

// The caller's codec owns the surrounding DataFusion nodes and the index child.
// Transport the child's evaluated mask as Arrow IPC, and round-trip every read
// (including current-value replay) through the library's wire conversion.
#[cfg(feature = "substrait")]
#[async_recursion::async_recursion]
async fn roundtrip_visibility_reads(
    plan: Arc<dyn ExecutionPlan>,
    dataset: Arc<Dataset>,
    state: &SessionState,
    is_planned: bool,
) -> Arc<dyn ExecutionPlan> {
    if let Some(read) = plan.downcast_ref::<FilteredReadExec>() {
        let index_input = if let Some(input) = read.index_input() {
            let batches = collect(input.clone(), Arc::new(TaskContext::default()))
                .await
                .unwrap();
            assert_eq!(batches.len(), 1);
            let mut bytes = Vec::new();
            let mut writer =
                arrow_ipc::writer::FileWriter::try_new(&mut bytes, &batches[0].schema()).unwrap();
            writer.write(&batches[0]).unwrap();
            writer.finish().unwrap();
            drop(writer);
            let mut reader =
                arrow_ipc::reader::FileReader::try_new(std::io::Cursor::new(bytes), None).unwrap();
            let schema = reader.schema();
            let batch = reader.next().unwrap().unwrap();
            Some(
                Arc::new(OneShotExec::new(Box::pin(RecordBatchStreamAdapter::new(
                    schema,
                    futures::stream::once(async { Ok(batch) }),
                )))) as Arc<dyn ExecutionPlan>,
            )
        } else {
            None
        };
        if is_planned {
            read.get_or_create_plan(Arc::new(TaskContext::default()))
                .await
                .unwrap();
        }
        let proto = filtered_read_exec_to_proto_v2(read, state).await.unwrap();
        assert_eq!(proto.read.as_ref().unwrap().plan.is_some(), is_planned);
        let proto =
            lance_datafusion::pb::FilteredReadExecV2Proto::decode(proto.encode_to_vec().as_slice())
                .unwrap();
        let back = filtered_read_exec_from_proto_v2(proto, Some(dataset), index_input, state)
            .await
            .unwrap();
        assert_eq!(
            back.options().only_indexed_fragments,
            read.options().only_indexed_fragments
        );
        assert_eq!(
            back.options()
                .overlay_block
                .as_ref()
                .and_then(RowAddrMask::block_list),
            read.options()
                .overlay_block
                .as_ref()
                .and_then(RowAddrMask::block_list),
        );
        return Arc::new(back) as Arc<dyn ExecutionPlan>;
    }
    let mut children = Vec::new();
    for child in plan.children() {
        children.push(
            roundtrip_visibility_reads(child.clone(), dataset.clone(), state, is_planned).await,
        );
    }
    if children.is_empty() {
        plan
    } else {
        plan.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
        .unwrap()
    }
}

#[cfg(feature = "substrait")]
#[rstest]
#[tokio::test]
async fn test_distributed_scalar_overlay_visibility(
    #[values(false, true)] stable_row_ids: bool,
    #[values(false, true)] is_planned: bool,
    #[values(false, true)] fast_search: bool,
) {
    let mut dataset = create_base_dataset_with(stable_row_ids).await;
    build_age_index(&mut dataset).await;
    append_age_fragment(&mut dataset, 12..14).await;
    dataset.delete("id = 6").await.unwrap();
    let dataset = Arc::new(
        commit_overlay(
            dataset,
            "distributed_age",
            1,
            &[1],
            OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
            vec![i32_array([Some(999)])],
        )
        .await,
    );
    let state = datafusion::prelude::SessionContext::new().state();
    for (predicate, changed_ids) in [
        ("age = 70 OR age IN (120, 130)", vec![]),
        ("age = 999 OR age IN (120, 130)", vec![7]),
    ] {
        let mut scanner = dataset.scan();
        scanner.filter(predicate).unwrap().project(&["id"]).unwrap();
        scanner.with_fragments(dataset.fragments()[1..].to_vec());
        if fast_search {
            scanner.fast_search();
        }
        let plan = roundtrip_visibility_reads(
            scanner.create_plan().await.unwrap(),
            dataset.clone(),
            &state,
            is_planned,
        )
        .await;
        let batches = collect(plan, Arc::new(TaskContext::default()))
            .await
            .unwrap();
        let mut ids: Vec<i32> = batches
            .iter()
            .flat_map(|batch| {
                batch["id"]
                    .as_primitive::<Int32Type>()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        ids.sort_unstable();
        let mut expected = changed_ids;
        if !fast_search {
            expected.extend([12, 13]);
        }
        assert_eq!(ids, expected, "{predicate}");
    }
}

/// An overlay touching only a non-indexed field excludes nothing from the index on `age`.
#[tokio::test]
async fn test_overlay_on_unrelated_field_excludes_nothing() {
    let mut dataset = create_base_dataset().await;
    build_age_index(&mut dataset).await;

    // Overlay field 0 (`id`), not the indexed `age`. The age index stays fully trusted.
    let dataset = commit_overlay(
        dataset,
        "id_overlay",
        0,
        &[0],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![i32_array([Some(777)])],
    )
    .await;

    let mut strict = dataset.scan();
    strict
        .scalar_index_policy(crate::dataset::scanner::ScalarIndexPolicy::RequireFull)
        .filter("age = 10")
        .unwrap();
    assert_eq!(strict.count_rows().await.unwrap(), 1);

    // The age index is still trusted: age=10 finds the offset-1 row, whose id now reads
    // through the overlay as 777. The fragment was not routed to the flat path on account
    // of an overlay that touches no indexed field.
    assert_eq!(ids_matching(&dataset, "age = 10").await, vec![777]);
    // An untouched row is unaffected.
    assert_eq!(ids_matching(&dataset, "age = 20").await, vec![2]);
    // The overlaid id is the new value on read, and the old one is gone.
    assert_eq!(ids_matching(&dataset, "id = 777").await, vec![777]);
    assert_eq!(ids_matching(&dataset, "id = 1").await, Vec::<i32>::new());
}

/// An overlay whose `committed_version <= index.dataset_version` is already incorporated by
/// the index (the index was built reading merged values) and is not excluded.
#[tokio::test]
async fn test_overlay_older_than_index_not_excluded() {
    let dataset = create_base_dataset().await;

    // Commit the overlay first (age of id=1 becomes 999), then build the index on top.
    let mut dataset = commit_overlay(
        dataset,
        "age_overlay_old",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![i32_array([Some(999)])],
    )
    .await;
    build_age_index(&mut dataset).await;

    // The index incorporates the overlay, so it returns the merged value directly.
    assert_eq!(ids_matching(&dataset, "age = 999").await, vec![1]);
    assert_eq!(ids_matching(&dataset, "age = 10").await, Vec::<i32>::new());
}

/// A covered offset whose overlay value is NULL overrides the cell to NULL, so the stale
/// index hit for its old value is dropped.
#[tokio::test]
async fn test_overlay_null_override() {
    let mut dataset = create_base_dataset().await;
    build_age_index(&mut dataset).await;

    // id=1 (age=10) is overridden to NULL.
    let dataset = commit_overlay(
        dataset,
        "age_overlay_null",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![i32_array([None])],
    )
    .await;

    assert_eq!(ids_matching(&dataset, "age = 10").await, Vec::<i32>::new());
    assert_eq!(ids_matching(&dataset, "age IS NULL").await, vec![1]);
}

/// Overlays on a non-first fragment are masked correctly, and a query spanning both
/// fragments returns the right rows.
///
/// Parametrized over `stable_row_ids`, and crucially overlays fragment 1 (ids 6..12), where a
/// physical address diverges from the stable row id — so this exercises the address-vs-row-id
/// distinction that a fragment-0 overlay cannot.
#[rstest]
#[tokio::test]
async fn test_overlay_multi_fragment(#[values(false, true)] stable_row_ids: bool) {
    let mut dataset = create_base_dataset_with(stable_row_ids).await;
    build_age_index(&mut dataset).await;

    // Fragment 1 holds ids 6..12 (ages 60..110). Offset 2 within fragment 1 is id=8,
    // age=80; change it to 60 (a value that also legitimately exists at id=6).
    let dataset = commit_overlay(
        dataset,
        "age_overlay_frag1",
        1,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([2])),
        vec![i32_array([Some(60)])],
    )
    .await;

    // id=8 no longer has age=80 (stale-drop on fragment 1).
    assert_eq!(ids_matching(&dataset, "age = 80").await, Vec::<i32>::new());
    // Both id=6 (base) and id=8 (overlay) now have age=60 (new-match added to base hit).
    assert_eq!(ids_matching(&dataset, "age = 60").await, vec![6, 8]);
    // A value in the untouched fragment 0 is still served correctly.
    assert_eq!(ids_matching(&dataset, "age = 30").await, vec![3]);
}

/// A deletion below an overlaid row must not corrupt the physical-offset → stable-row-id
/// translation used to build the overlay block mask.
///
/// Under stable row ids the stale-row block/take set is computed by mapping each stale
/// *physical offset* to its stable row id via the fragment's `RowIdSequence`. The sequence
/// keeps one entry per physical row (deleted rows are tracked separately by the deletion
/// vector, not compacted out), so the correct mapping is `sequence.get(offset)`. A regression
/// that instead advanced a `sequence.iter()` cursor only for non-deleted offsets desynced the
/// cursor after any deletion at an offset *below* the stale one, blocking/taking the wrong row
/// id: the stale index hit then leaked and the new value was never surfaced.
///
/// Setup (stable row ids): fragment 1 holds ids 6..12 at offsets 0..6. Delete id=6 (offset 0),
/// then overlay offset 2 (id=8, age 80 → 999). The deletion at offset 0 sits below the stale
/// offset 2, so a cursor-based translation would map offset 2 to id=7 instead of id=8.
///
/// Parametrized over `stable_row_ids`: only the stable-row-id path translates offsets to row
/// ids, so the bug is specific to it; the non-stable case (addresses are row ids) is a control.
#[rstest]
#[tokio::test]
async fn test_btree_overlay_stale_row_with_prior_deletion(
    #[values(false, true)] stable_row_ids: bool,
) {
    let mut dataset = create_base_dataset_with(stable_row_ids).await;
    build_age_index(&mut dataset).await;

    // Delete id=6 (fragment 1, offset 0) — a deletion hole below the row the overlay marks stale.
    dataset.delete("id = 6").await.unwrap();

    // Fragment 1, offset 2 is id=8 (age 80). The overlay (committed after the index) → age 999.
    let dataset = commit_overlay(
        dataset,
        "age_overlay_del",
        1,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([2])),
        vec![i32_array([Some(999)])],
    )
    .await;

    // Stale-drop: id=8's old age=80 index entry must not be returned.
    assert_eq!(ids_matching(&dataset, "age = 80").await, Vec::<i32>::new());
    // New-match: id=8's current age=999 is found by re-evaluating the stale row.
    assert_eq!(ids_matching(&dataset, "age = 999").await, vec![8]);
    // A non-stale row in the same deletion-bearing fragment is still served by the index.
    assert_eq!(ids_matching(&dataset, "age = 70").await, vec![7]);
    // The deleted row is gone.
    assert_eq!(ids_matching(&dataset, "age = 60").await, Vec::<i32>::new());
}

const VEC_DIM: i32 = 8;

fn vec_query() -> Vec<f32> {
    vec![1.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
}

/// 64-row two-fragment vector dataset with a single-partition IVF_FLAT index and no overlay.
/// id=35 equals the query; every other base vector is orthogonal to and far from the query.
async fn create_vector_index_dataset(stable_row_ids: bool, domain: MaskDomain) -> Dataset {
    let query = vec_query();

    let mut vectors: Vec<Vec<f32>> = Vec::with_capacity(64);
    for i in 0..64 {
        if i == 35 {
            vectors.push(query.clone());
        } else {
            let mut v = vec![0.0_f32; VEC_DIM as usize];
            v[1] = (i + 2) as f32; // orthogonal to the query, distinct, far
            vectors.push(v);
        }
    }

    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, true),
        ArrowField::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Float32, true)),
                VEC_DIM,
            ),
            true,
        ),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..64)),
            fsl(vectors, VEC_DIM),
        ],
    )
    .unwrap();
    let write_params = WriteParams {
        max_rows_per_file: 32,
        enable_stable_row_ids: stable_row_ids,
        ..Default::default()
    };
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
    let mut dataset = Dataset::write(reader, "memory://", Some(write_params))
        .await
        .unwrap();

    if domain == MaskDomain::RowAddress {
        dataset
            .update_config([(VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY, "true")])
            .await
            .unwrap();
    }
    // Single-partition IVF_FLAT: the ANN searches every indexed row with exact distances.
    let params = VectorIndexParams::ivf_flat(1, MetricType::L2);
    dataset
        .create_index(&["vec"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    dataset
}

/// [`create_vector_index_dataset`] plus an overlay on fragment 1 that moves id=35 (offset 3)
/// onto `far` (away from the query) and id=40 (offset 8) onto the query. Built before the
/// overlay, the index still believes id=35 is the query and has never seen id=40 near it.
///
/// Overlaying fragment 1 (ids 32..64) is deliberate: a physical address diverges from the
/// stable row id there, so mixing up the two domains would leak a stale hit.
pub(in crate::dataset) async fn create_vector_overlay_dataset(
    stable_row_ids: bool,
    domain: MaskDomain,
) -> Dataset {
    let query = vec_query();
    let far = vec![0.0_f32, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let dataset = create_vector_index_dataset(stable_row_ids, domain).await;

    commit_overlay(
        dataset,
        "vec_overlay",
        1,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([3, 8])),
        vec![fsl(vec![far, query], VEC_DIM)],
    )
    .await
}

/// Run a top-`k` ANN search for the standard query vector and return the returned `id`s,
/// optionally with `fast_search()` enabled.
async fn vector_query_ids(dataset: &Dataset, k: usize, fast_search: bool) -> Vec<i32> {
    let mut scanner = dataset.scan();
    scanner
        .nearest("vec", &arrow_array::Float32Array::from(vec_query()), k)
        .unwrap()
        .minimum_nprobes(1)
        .project(&["id"])
        .unwrap();
    if fast_search {
        scanner.fast_search();
    }
    let results = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    ids_from_batches(&results)
}

#[rstest]
#[case::explicit(true, false)]
#[case::optimize(false, false)]
#[case::distributed(false, true)]
#[tokio::test]
async fn test_vector_merge_preserves_indexed_overlays(
    #[case] explicit: bool,
    #[case] distributed: bool,
    #[values(false, true)] stable_row_ids: bool,
    #[values(false, true)] refresh_old: bool,
) {
    let mut dataset = create_vector_index_dataset(stable_row_ids, MaskDomain::RowId).await;
    dataset.drop_index("vec_idx").await.unwrap();
    // Both sources must use the same trained model for a physical merge.
    let mut ivf = lance_index::vector::ivf::IvfBuildParams::new(1);
    ivf.centroids = Some(Arc::new(
        fsl(vec![vec_query()], VEC_DIM).as_fixed_size_list().clone(),
    ));
    let params = VectorIndexParams::with_ivf_flat_params(MetricType::L2, ivf);
    let old = CreateIndexBuilder::new(&mut dataset, &["vec"], IndexType::Vector, &params)
        .name("vec_idx".into())
        .fragments(vec![0])
        .execute_uncommitted()
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments("vec_idx", "vec", vec![old.clone()])
        .await
        .unwrap();
    let far = vec![0.0_f32, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    if refresh_old {
        dataset = commit_overlay(
            dataset,
            "old_vector",
            0,
            &[1],
            OverlayCoverage::dense([0, 1].into_iter().collect()),
            vec![fsl(vec![far.clone(), vec_query()], VEC_DIM)],
        )
        .await;
    }
    let query_vector = fsl(vec![vec_query()], VEC_DIM);
    let null_vector = arrow_array::new_null_array(query_vector.data_type(), 1);
    dataset = commit_overlay(
        dataset,
        "fresh_vector",
        1,
        &[1],
        OverlayCoverage::dense([3, 8].into_iter().collect()),
        vec![arrow_select::concat::concat(&[null_vector.as_ref(), query_vector.as_ref()]).unwrap()],
    )
    .await;
    let fresh = CreateIndexBuilder::new(&mut dataset, &["vec"], IndexType::Vector, &params)
        .name("vec_idx".into())
        .replace(true)
        .fragments(vec![1])
        .execute_uncommitted()
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments("vec_idx", "vec", vec![old, fresh])
        .await
        .unwrap();
    let before = vector_query_ids(&dataset, 1, true).await;
    assert_eq!(before, vec![40]);
    let merge_version = dataset.version_id();
    if explicit {
        let sources = dataset.load_indices_by_name("vec_idx").await.unwrap();
        let merged = dataset
            .merge_existing_index_segments(sources)
            .await
            .unwrap();
        dataset
            .commit_existing_index_segments("vec_idx", "vec", vec![merged])
            .await
            .unwrap();
    } else {
        let options = OptimizeOptions::merge(2).max_rows_per_task(distributed.then_some(32));
        dataset.optimize_indices(&options).await.unwrap();
    }
    let expected = if refresh_old { vec![1, 40] } else { vec![40] };
    let mut actual = vector_query_ids(&dataset, expected.len(), true).await;
    actual.sort_unstable();
    // A one-partition FLAT index has recall 1 for these exact nearest neighbors.
    assert_eq!(actual, expected);
    let segments = dataset.load_indices_by_name("vec_idx").await.unwrap();
    assert_eq!(segments.len(), 1);
    assert_eq!(segments[0].dataset_version, merge_version);
    assert_eq!(
        segments[0].fragment_bitmap,
        Some([0, 1].into_iter().collect())
    );

    // The merged watermark must still mask a later, never-indexed update.
    dataset = commit_overlay(
        dataset,
        "later_vector",
        1,
        &[1],
        OverlayCoverage::dense([8].into_iter().collect()),
        vec![fsl(vec![far], VEC_DIM)],
    )
    .await;
    assert!(!vector_query_ids(&dataset, 3, true).await.contains(&40));
}

#[rstest]
#[case::default_append(OptimizeOptions::default(), 1, 128, std::cmp::Ordering::Equal)]
#[case::rebalancing_append(OptimizeOptions::append().with_partition_rebalancing(), 1, 128, std::cmp::Ordering::Equal)]
#[case::fixed_merge(OptimizeOptions::merge(1), 1, 128, std::cmp::Ordering::Equal)]
#[case::default_split(OptimizeOptions::default(), 1, 16, std::cmp::Ordering::Greater)]
#[case::rebalancing_split(OptimizeOptions::append().with_partition_rebalancing(), 1, 16, std::cmp::Ordering::Greater)]
#[case::default_join(OptimizeOptions::default(), 8, 64, std::cmp::Ordering::Less)]
#[case::rebalancing_join(OptimizeOptions::append().with_partition_rebalancing(), 8, 64, std::cmp::Ordering::Less)]
#[tokio::test]
async fn test_vector_overlay_optimize_preserves_append_and_rebalancing(
    #[case] options: OptimizeOptions,
    #[case] num_partitions: usize,
    #[case] target_partition_size: usize,
    #[case] expected_partition_change: std::cmp::Ordering,
    #[values(false, true)] stable_row_ids: bool,
    #[values(false, true)] overlay_on_new_fragment: bool,
) {
    let mut dataset = create_vector_index_dataset(stable_row_ids, MaskDomain::RowId).await;
    dataset.drop_index("vec_idx").await.unwrap();
    let params = VectorIndexParams::with_ivf_flat_params(
        MetricType::L2,
        lance_index::vector::ivf::IvfBuildParams {
            num_partitions: Some(num_partitions),
            max_iters: 2,
            sample_rate: 2,
            target_partition_size: Some(target_partition_size),
            ..Default::default()
        },
    );
    dataset
        .create_index(&["vec"], IndexType::Vector, None, &params, true)
        .await
        .unwrap();
    let original = dataset.load_indices_by_name("vec_idx").await.unwrap()[0].clone();
    if !overlay_on_new_fragment {
        let far = vec![0.0_f32, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        dataset = commit_overlay(
            dataset,
            "append_overlay",
            1,
            &[1],
            OverlayCoverage::dense([3, 8].into_iter().collect()),
            vec![fsl(vec![far, vec_query()], VEC_DIM)],
        )
        .await;
    }
    let appended_vectors = (64..80)
        .map(|id| vec![id as f32; VEC_DIM as usize])
        .collect::<Vec<_>>();
    let batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::from(dataset.schema())),
        vec![
            Arc::new(Int32Array::from((64..80).collect::<Vec<_>>())),
            fsl(appended_vectors, VEC_DIM),
        ],
    )
    .unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            None,
        )
        .await
        .unwrap();
    let appended_query = vec![if overlay_on_new_fragment { 123.5 } else { 64.0 }; VEC_DIM as usize];
    if overlay_on_new_fragment {
        dataset = commit_overlay(
            dataset,
            "new_fragment_overlay",
            2,
            &[1],
            OverlayCoverage::dense([0].into_iter().collect()),
            vec![fsl(vec![appended_query.clone()], VEC_DIM)],
        )
        .await;
    }
    let merge_version = dataset.version_id();
    dataset.optimize_indices(&options).await.unwrap();

    let segments = dataset.load_indices_by_name("vec_idx").await.unwrap();
    let logical = dataset
        .open_logical_vector_index("vec", "vec_idx")
        .await
        .unwrap();
    let ivf = logical.as_ivf().unwrap();
    let row_counts = logical.num_rows_per_segment();
    let partitions = ivf.num_partitions_per_segment();
    if expected_partition_change != std::cmp::Ordering::Equal
        || options.num_indices_to_merge.is_some_and(|count| count > 0)
    {
        assert_eq!(segments.len(), 1);
        assert_eq!(row_counts[0].1, 80);
        assert_eq!(
            partitions[0].1.cmp(&num_partitions),
            expected_partition_change
        );
        assert_eq!(segments[0].dataset_version, merge_version);
        let (query, expected_id) = if overlay_on_new_fragment {
            (appended_query.clone(), 64)
        } else {
            (vec_query(), 40)
        };
        let mut scan = dataset.scan();
        let found = scan
            .nearest("vec", &arrow_array::Float32Array::from(query), 1)
            .unwrap()
            .minimum_nprobes(partitions[0].1)
            .fast_search()
            .project(&["id"])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            found["id"].as_primitive::<Int32Type>().value(0),
            expected_id
        );
    } else {
        assert_eq!(
            segments.len(),
            2,
            "an append must retain the existing segment"
        );
        assert_eq!(segments[0].uuid, original.uuid);
        assert_eq!(segments[0].dataset_version, original.dataset_version);
        assert_eq!(
            row_counts.iter().map(|(_, rows)| *rows).collect::<Vec<_>>(),
            vec![64, 16]
        );
        assert!(partitions.iter().all(|(_, count)| *count == 1));
    }
    // Probe every partition of the FLAT index: the appended exact neighbor has recall 1.
    let mut scan = dataset.scan();
    let found = scan
        .nearest("vec", &arrow_array::Float32Array::from(appended_query), 1)
        .unwrap()
        .minimum_nprobes(partitions.iter().map(|(_, count)| *count).max().unwrap())
        .fast_search()
        .project(&["id"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(found["id"].as_primitive::<Int32Type>().value(0), 64);
}

/// A vector index masks overlays: a row whose vector was moved (by a newer overlay) away
/// from the query is dropped from results, and a row moved *onto* the query is found by
/// re-scoring its current vector on the flat path, even though the index never saw it.
#[rstest]
#[case::physical(false, MaskDomain::RowId)]
#[case::stable_ids(true, MaskDomain::RowId)]
#[case::stable_addresses(true, MaskDomain::RowAddress)]
#[tokio::test]
async fn test_vector_index_rescore_on_overlay(
    #[case] stable_row_ids: bool,
    #[case] domain: MaskDomain,
    #[values(false, true)] has_deletion_hole: bool,
) {
    let mut dataset = create_vector_overlay_dataset(stable_row_ids, domain).await;
    if has_deletion_hole {
        dataset.delete("id = 34").await.unwrap();
    }
    let ids = vector_query_ids(&dataset, 3, false).await;

    // IVF_FLAT visits the sole partition. Its current top three are deterministic.
    let expected = [40, 0, 1];
    let recall =
        expected.iter().filter(|id| ids.contains(id)).count() as f64 / expected.len() as f64;
    assert!(recall >= 0.5, "recall={recall}, ids={ids:?}");
    let unique: RoaringBitmap = ids.iter().map(|id| *id as u32).collect();
    assert_eq!(unique.len() as usize, ids.len());

    // id=40 was moved onto the query and is found by re-scoring (new-match recall).
    assert!(
        ids.contains(&40),
        "expected id=40 (re-scored to query) in {ids:?}"
    );
    // id=35's stale index entry (the query) must not resurface: its current vector is far.
    assert!(
        !ids.contains(&35),
        "stale vector for id=35 should be dropped, got {ids:?}"
    );
}

#[rstest]
#[case::physical(false, MaskDomain::RowId)]
#[case::stable_ids(true, MaskDomain::RowId)]
#[case::stable_addresses(true, MaskDomain::RowAddress)]
#[tokio::test]
async fn test_vector_refine_with_overlaid_scalar_prefilter(
    #[case] stable_row_ids: bool,
    #[case] domain: MaskDomain,
    #[values(false, true)] has_external_mask: bool,
) {
    let mut dataset = create_vector_overlay_dataset(stable_row_ids, domain).await;
    dataset
        .create_index(
            &["id"],
            IndexType::Bitmap,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset = commit_overlay(
        dataset,
        "scalar_vector_filter",
        1,
        &[0],
        OverlayCoverage::dense([8].into_iter().collect()),
        vec![i32_array([Some(400)])],
    )
    .await;
    let mut answers = Vec::new();
    for use_index in [false, true] {
        let mut scan = dataset.scan();
        if has_external_mask {
            // Block one live ANN candidate and one row that would re-enter
            // through the flat re-score of the overlay.
            let blocked = if stable_row_ids {
                [32, 40]
            } else {
                [0, 8].map(|offset| u64::from(RowAddress::new_from_parts(1, offset)))
            };
            scan.with_row_id_prefilter(RowAddrMask::from_block(blocked.into_iter().collect()));
        }
        scan.nearest("vec", &arrow_array::Float32Array::from(vec_query()), 3)
            .unwrap()
            .nprobes(1)
            .refine(2)
            .prefilter(true)
            .filter(if has_external_mask {
                "id >= 32 AND id < 500"
            } else {
                "id >= 32 AND id < 50"
            })
            .unwrap()
            .project(&["id"])
            .unwrap()
            .use_index(use_index);
        let batch = scan.try_into_batch().await.unwrap();
        let ids = ids_from_batches(std::slice::from_ref(&batch));
        assert!(!ids.contains(&400));
        assert!(!ids.contains(&35));
        assert_eq!(ids.contains(&32), !has_external_mask);
        answers.push((
            ids,
            batch["_distance"]
                .as_primitive::<Float32Type>()
                .values()
                .to_vec(),
        ));
    }
    assert_eq!(answers[0], answers[1]);
    let recall = answers[0]
        .0
        .iter()
        .filter(|id| answers[1].0.contains(id))
        .count() as f64
        / 3.0;
    assert!(recall >= 0.5);
}

#[rstest]
#[tokio::test]
async fn test_ranked_visibility_snapshots(#[values(false, true)] stable_row_ids: bool) {
    let original = create_vector_index_dataset(stable_row_ids, MaskDomain::RowId).await;
    let updated = commit_overlay(
        original.clone(),
        "snapshot_vector",
        1,
        &[1],
        OverlayCoverage::dense([3, 8].into_iter().collect()),
        vec![fsl(vec![vec![0.0; VEC_DIM as usize], vec_query()], VEC_DIM)],
    )
    .await;
    let mut deleted = updated.clone();
    deleted.delete("id = 40").await.unwrap();
    let before = vector_query_ids(&original, 3, false).await;
    assert!(before.contains(&35));
    let expected = [35, 0, 1];
    let recall = expected.iter().filter(|id| before.contains(id)).count() as f64 / 3.0;
    assert!(recall >= 0.5, "recall={recall}, ids={before:?}");
    assert!(vector_query_ids(&updated, 3, false).await.contains(&40));
    assert!(!vector_query_ids(&deleted, 3, false).await.contains(&40));
    assert_eq!(vector_query_ids(&original, 3, false).await, before);
    let mut original = create_text_dataset(stable_row_ids).await;
    build_text_fts_index(&mut original).await;
    let updated = commit_overlay(
        original.clone(),
        "snapshot_text",
        1,
        &[1],
        OverlayCoverage::dense([1].into_iter().collect()),
        vec![Arc::new(StringArray::from(vec!["apple"]))],
    )
    .await;
    let mut deleted = updated.clone();
    deleted.delete("id = 7").await.unwrap();
    let before = fts_ids_matching(&original, "apple").await;
    assert_eq!(fts_ids_matching(&updated, "apple").await, vec![0, 1, 7]);
    assert_eq!(fts_ids_matching(&deleted, "apple").await, vec![0, 1]);
    assert_eq!(fts_ids_matching(&original, "apple").await, before);
}

/// The ANN prefilter block that drops stale overlay rows runs regardless of `fast_search`;
/// only the flat re-score is gated by it. So under `fast_search` id=35's stale hit must still
/// be dropped, while id=40 (moved onto the query) is intentionally not re-scored — the same
/// recall tradeoff `fast_search` already makes for unindexed data. A regression that moved the
/// `overlay_block` computation inside the `!fast_search` guard would leak id=35's stale vector.
#[rstest]
#[case::physical(false, MaskDomain::RowId)]
#[case::stable_addresses(true, MaskDomain::RowAddress)]
#[tokio::test]
async fn test_vector_overlay_stale_dropped_under_fast_search(
    #[case] stable_row_ids: bool,
    #[case] domain: MaskDomain,
) {
    let dataset = create_vector_overlay_dataset(stable_row_ids, domain).await;
    let ids = vector_query_ids(&dataset, 3, true).await;

    // The stale hit and its replacement are both absent. All three
    // nearest unaffected rows still have to make it through the mask.
    assert_eq!(ids, [0, 1, 2]);
}

#[tokio::test]
async fn test_warp_overlay_and_external_mask_domains() {
    // One token per document. The closest two to [1, 0, ...] are in fragment 1.
    let documents = |slopes: &[f32]| -> ArrayRef {
        let tokens = fsl(
            slopes
                .iter()
                .map(|&slope| {
                    let mut token = vec_query();
                    token[1] = slope;
                    token
                })
                .collect(),
            VEC_DIM,
        );
        Arc::new(arrow_array::ListArray::new(
            Arc::new(ArrowField::new("item", tokens.data_type().clone(), true)),
            arrow_buffer::OffsetBuffer::from_lengths(std::iter::repeat_n(1, slopes.len())),
            tokens,
            None,
        ))
    };
    let batch = RecordBatch::try_from_iter([
        ("id", i32_array((0..8).map(Some))),
        ("vec", documents(&[1., 2., 3., 4., 0.5, 0., 5., 6.])),
    ])
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .update_config([(VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY, "true")])
        .await
        .unwrap();
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            None,
            &VectorIndexParams::ivf_flat(1, MetricType::Cosine),
            true,
        )
        .await
        .unwrap();
    // The overlay masks physical offset 1, the caller blocks stable ID 4.
    let dataset = commit_overlay(
        dataset,
        "warp_overlay",
        1,
        &[1],
        OverlayCoverage::dense([1].into_iter().collect()),
        vec![documents(&[7.])],
    )
    .await;
    let mut scan = dataset.scan();
    scan.nearest("vec", &arrow_array::Float32Array::from(vec_query()), 3)
        .unwrap()
        .nprobes(1)
        .fast_search()
        .with_row_id_prefilter(RowAddrMask::from_block([4].into_iter().collect()))
        .project(&["id"])
        .unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(plan.contains("Warp:"), "{plan}");
    assert_eq!(
        ids_from_batches(&[scan.try_into_batch().await.unwrap()]),
        [0, 1, 2]
    );
}

#[rstest]
#[case::postfilter("postfilter")]
#[case::fast("fast")]
#[case::allow("allow")]
#[case::block("block")]
#[case::empty("empty")]
#[case::deleted_overlay("deleted")]
#[case::batch("batch")]
#[case::compacted_overlay("compact")]
#[tokio::test]
async fn test_vector_overlay_fragment_search(
    #[case] mode: &str,
    #[values((false, MaskDomain::RowId), (true, MaskDomain::RowId), (true, MaskDomain::RowAddress))]
    index: (bool, MaskDomain),
) {
    let (stable_row_ids, domain) = index;
    let mut dataset = create_vector_overlay_dataset(stable_row_ids, domain).await;
    let mut near = vec_query();
    near[1] = 1.0;
    let mut far = vec_query();
    far[1] = 50.0;
    let schema = Arc::new(ArrowSchema::from(dataset.schema()));
    let tail = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![64, 65])),
            fsl(vec![near, far], VEC_DIM),
        ],
    )
    .unwrap();
    dataset
        .append(RecordBatchIterator::new(vec![Ok(tail)], schema), None)
        .await
        .unwrap();
    // A newer overlay outside the requested fragments must never join the stale take.
    dataset = commit_overlay(
        dataset,
        "excluded_vector",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([0])),
        vec![fsl(vec![vec_query()], VEC_DIM)],
    )
    .await;
    if mode == "deleted" {
        dataset.delete("id = 40").await.unwrap();
    }
    let metadata = dataset.load_indices().await.unwrap();
    let index = metadata
        .iter()
        .find(|index| index.fields == vec![1])
        .unwrap();
    for fragment in dataset.fragments().iter().filter(|f| f.id < 2) {
        assert!(
            fragment
                .overlays
                .iter()
                .all(|overlay| overlay.committed_version > index.dataset_version)
        );
    }
    if mode == "compact" {
        let metrics = compact_files(
            &mut dataset,
            CompactionOptions {
                // Keep the short appended tail out of the candidate bin. Exclusions
                // now only permit planning in the suffix after the last excluded ID.
                target_rows_per_fragment: 1,
                max_overlays_per_fragment: Some(0),
                excluded_fragment_ids: vec![0],
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(metrics.fragments_removed, 1);
        let compacted = dataset.fragments().iter().find(|f| f.id > 2).unwrap();
        assert!(compacted.overlays.is_empty());
        let indices = dataset.load_indices().await.unwrap();
        assert!(
            indices
                .iter()
                .filter(|index| index.fields == vec![1])
                .all(|index| !index
                    .fragment_bitmap
                    .as_ref()
                    .unwrap()
                    .contains(compacted.id as u32))
        );
    }
    let fragments: Vec<_> = dataset
        .fragments()
        .iter()
        .filter(|f| f.id != 0)
        .cloned()
        .collect();
    let source = dataset
        .scan()
        .with_fragments(fragments.clone())
        .with_row_id()
        .try_into_batch()
        .await
        .unwrap();
    let source_ids = source["id"].as_primitive::<Int32Type>();
    let row_ids = source["_rowid"].as_primitive::<UInt64Type>();
    let allowed = |id: i32| match mode {
        "allow" => [32, 33, 34, 41, 64, 65].contains(&id),
        "block" => ![40, 64].contains(&id),
        "empty" => false,
        _ => true,
    };
    let mut queries = vec![vec_query()];
    if mode == "batch" {
        let mut second = vec_query();
        second[1] = 10.25;
        queries.push(second);
    }
    let mut scan = dataset.scan();
    scan.with_fragments(fragments);
    let index_ids = dataset
        .load_indices()
        .await
        .unwrap()
        .iter()
        .filter(|index| index.fields == vec![1])
        .map(|index| index.uuid)
        .collect();
    scan.with_index_segments(index_ids).unwrap();
    let key: ArrayRef = if mode == "batch" {
        fsl(queries.clone(), VEC_DIM)
    } else {
        Arc::new(arrow_array::Float32Array::from(queries[0].clone()))
    };
    scan.nearest("vec", key.as_ref(), 5).unwrap().nprobes(1);
    scan.filter("id % 2 = 0")
        .unwrap()
        .prefilter(false)
        .project(&["id"])
        .unwrap();
    if mode == "fast" {
        scan.fast_search();
    }
    if matches!(mode, "allow" | "empty") {
        scan.with_row_id_prefilter(RowAddrMask::from_allowed(
            (0..source.num_rows())
                .filter(|row| allowed(source_ids.value(*row)))
                .map(|row| row_ids.value(row))
                .collect(),
        ));
    } else if mode == "block" {
        scan.with_row_id_prefilter(RowAddrMask::from_block(
            (0..source.num_rows())
                .filter(|row| !allowed(source_ids.value(*row)))
                .map(|row| row_ids.value(row))
                .collect(),
        ));
    }
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(!plan.contains("ANNIvfBatch"), "{plan}");
    if mode != "compact" {
        assert!(plan.contains("ANNSubIndex"), "{plan}");
    }
    if mode == "fast" {
        assert!(!plan.contains("UnionExec"), "{plan}");
    } else if mode != "compact" {
        assert!(plan.contains("UnionExec"), "{plan}");
    }
    let result = scan.try_into_batch().await.unwrap();
    if mode == "batch" {
        let field = result.schema().field(0).clone();
        assert_eq!(field.name(), "query_index");
        assert_eq!(field.data_type(), &DataType::Int32);
        assert!(!field.is_nullable());
    }
    for (query_index, query) in queries.iter().enumerate() {
        let mut expected = Vec::new();
        for row in 0..source.num_rows() {
            let id = source_ids.value(row);
            if !allowed(id) || (mode == "fast" && (id >= 64 || [35, 40].contains(&id))) {
                continue;
            }
            let vector = source["vec"].as_fixed_size_list().value(row);
            let distance = vector
                .as_primitive::<Float32Type>()
                .values()
                .iter()
                .zip(query)
                .map(|(value, query)| (f64::from(*value) - f64::from(*query)).powi(2))
                .sum::<f64>();
            expected.push((id, distance));
        }
        expected.sort_by(|left, right| left.1.total_cmp(&right.1));
        expected.truncate(5);
        expected.retain(|(id, _)| id % 2 == 0);
        let rows: Vec<_> = (0..result.num_rows())
            .filter(|row| {
                mode != "batch"
                    || result["query_index"]
                        .as_primitive::<Int32Type>()
                        .value(*row)
                        == query_index as i32
            })
            .collect();
        let actual_ids: Vec<_> = rows
            .iter()
            .map(|row| result["id"].as_primitive::<Int32Type>().value(*row))
            .collect();
        assert_eq!(
            actual_ids,
            expected.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            "{plan}"
        );
        let unique: RoaringBitmap = actual_ids.iter().map(|id| *id as u32).collect();
        assert_eq!(unique.len() as usize, rows.len());
        if !expected.is_empty() {
            let recall = expected
                .iter()
                .filter(|(id, _)| unique.contains(*id as u32))
                .count() as f64
                / expected.len() as f64;
            assert_eq!(recall, 1.0);
        }
        for (row, (_, distance)) in rows.iter().zip(&expected) {
            let actual = f64::from(
                result["_distance"]
                    .as_primitive::<Float32Type>()
                    .value(*row),
            );
            assert!(
                actual.is_finite() && (actual - distance).abs() <= 1e-5 + 1e-6 * distance.abs(),
                "{plan}"
            );
        }
        if mode == "postfilter" {
            assert!(
                actual_ids.contains(&40) && actual_ids.contains(&64) && actual_ids.contains(&32)
            );
        }
    }
}

/// A batch (multi-vector) nearest query must fall back to the per-query indexed loop when a
/// data overlay makes indexed vector rows stale. The shared-scan batch node (`ANNIvfBatch`)
/// does not apply the overlay block or re-score moved rows, so `batch_index_search_supported`
/// returns false and the per-query loop — which reconciles the overlay exactly as single-query
/// search does — runs instead.
///
/// The no-overlay control confirms the shared-scan node *is* chosen otherwise (nprobes is
/// pinned so no other gate fires), so the fallback is attributable to the overlay alone.
#[rstest]
#[case::physical(false, MaskDomain::RowId)]
#[case::stable_ids(true, MaskDomain::RowId)]
#[case::stable_addresses(true, MaskDomain::RowAddress)]
#[tokio::test]
async fn test_vector_batch_falls_back_on_overlay(
    #[case] stable_row_ids: bool,
    #[case] domain: MaskDomain,
) {
    // Two copies of the standard query, packed as a batch (multi-vector) nearest input.
    let queries = fsl(vec![vec_query(), vec_query()], VEC_DIM);

    // Control: without an overlay the shared-scan batch node handles the batch query.
    let base = create_vector_index_dataset(stable_row_ids, domain).await;
    let mut scanner = base.scan();
    scanner
        .nearest("vec", queries.as_ref(), 3)
        .unwrap()
        .minimum_nprobes(1)
        .maximum_nprobes(1)
        .project(&["id"])
        .unwrap();
    let plan = scanner.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("ANNIvfBatch"),
        "without an overlay the batch query should use the shared-scan node, got:\n{plan}"
    );

    // With an overlay on indexed vector rows the gate must fall back to the per-query loop.
    let dataset = create_vector_overlay_dataset(stable_row_ids, domain).await;
    let mut scanner = dataset.scan();
    scanner
        .nearest("vec", queries.as_ref(), 3)
        .unwrap()
        .minimum_nprobes(1)
        .maximum_nprobes(1)
        .project(&["id"])
        .unwrap();
    let plan = scanner.explain_plan(false).await.unwrap();
    assert!(
        !plan.contains("ANNIvfBatch"),
        "an overlay on indexed rows must disable the shared-scan node, got:\n{plan}"
    );
    assert!(
        plan.contains("ANNSubIndex"),
        "the batch query should fall back to the per-query indexed loop, got:\n{plan}"
    );

    // Correctness: the fallback reconciles the overlay for the batch — id=40 (moved onto the
    // query) is found and id=35 (moved away) is dropped, just like single-query search.
    let results = scanner
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let ids = ids_from_batches(&results);
    assert!(
        ids.contains(&40),
        "overlay-moved id=40 should be found via the fallback path, got {ids:?}"
    );
    assert!(
        !ids.contains(&35),
        "stale id=35 should be dropped via the fallback path, got {ids:?}"
    );
}

/// Each predicate keeps both index leaves after optimization. Stale entries
/// must be blocked after Boolean composition, including NOT and SQL NULLs.
#[rstest]
#[case::and("age = 999 AND id > 0", vec![1])]
#[case::or("age = 999 OR id = 2", vec![1, 2])]
#[case::not("NOT (age = 10 OR id = 2)", vec![0, 1, 4, 5, 6, 7, 8, 9, 10, 11])]
#[case::null("age IS NULL OR id = 2", vec![2, 3])]
#[case::residual("(age = 999 OR id = 2) AND id % 2 = 1", vec![1])]
#[tokio::test]
async fn test_overlay_stale_with_compound_index_expression(
    #[values(false, true)] stable_row_ids: bool,
    #[case] predicate: &str,
    #[case] expected: Vec<i32>,
) {
    let mut dataset = create_base_dataset_with(stable_row_ids).await;
    // Pin NULL-to-value as well as value-to-NULL transitions.
    dataset = overlay_age(dataset, "initial_null", 0, &[(1, None)]).await;
    build_age_index(&mut dataset).await;
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let dataset = overlay_age(dataset, "compound", 0, &[(1, Some(999)), (3, None)]).await;
    let plan = dataset
        .scan()
        .filter(predicate)
        .unwrap()
        .project(&["id"])
        .unwrap()
        .explain_plan(false)
        .await
        .unwrap();
    assert!(plan.contains("ScalarIndexQuery"), "{plan}");
    let index_query = plan
        .lines()
        .find(|line| line.contains("ScalarIndexQuery"))
        .unwrap();
    assert!(
        index_query.contains("@age_idx") && index_query.contains("@id_idx"),
        "{plan}"
    );
    assert_ids_match_oracle(&dataset, predicate, &expected).await;
}

#[rstest]
#[tokio::test]
async fn test_nested_dependency_row_rewrite(
    #[values("id", "s", "s.b")] assigned: &str,
    #[values(false, true)] has_carried_field: bool,
) {
    let nested = arrow_array::StructArray::from(vec![
        (
            Arc::new(ArrowField::new("a", DataType::Utf8, true)),
            Arc::new(StringArray::from(vec!["ten", "twenty", "thirty", "forty"])) as ArrayRef,
        ),
        (
            Arc::new(ArrowField::new("b", DataType::Int32, true)),
            i32_array([Some(1), Some(2), Some(3), Some(4)]),
        ),
    ]);
    let batch = RecordBatch::try_from_iter(vec![
        ("id", i32_array([Some(0), Some(1), Some(2), Some(3)])),
        ("s", Arc::new(nested) as ArrayRef),
    ])
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["s.a"],
            IndexType::NGram,
            Some("nested_idx".into()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    if has_carried_field {
        // No current writer emits carried values. Use the existing declaration
        // fixture to exercise invalidation while projection reads current data.
        crate::utils::test::covering::declare_covering(&mut dataset, "s.a", "id").await;
    }
    // Each update moves row 2 to a new fragment: one assigns an unindexed
    // column, one replaces the indexed field's parent and one assigns the
    // indexed field's sibling.
    let (value, filter, expected): (_, _, &[i32]) = match assigned {
        "id" => ("100", "s.a LIKE '%thirty%'", &[100]),
        "s" => ("named_struct('a', 'new', 'b', 3)", "s.a LIKE '%new%'", &[2]),
        "s.b" => ("99", "s.a LIKE '%thirty%'", &[2]),
        _ => unreachable!("no case assigns {assigned}"),
    };
    let updated = UpdateBuilder::new(Arc::new(dataset))
        .update_where("id = 2")
        .unwrap()
        .set(assigned, value)
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset;
    let mut dataset = updated.as_ref().clone();
    let newest = dataset.fragments().last().unwrap().id as u32;
    let indices = dataset.load_indices_by_name("nested_idx").await.unwrap();
    // NGram is address-domain under stable row ids, so a moved row's physical
    // address changes even though its stable row id (and the indexed value)
    // did not; `can_follow_stable_row_ids` therefore never lets this segment
    // claim the new fragment without a remap, the same as BTree/Bitmap.
    assert!(
        !indices[0]
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .contains(newest)
    );
    assert_ids_match_oracle(&dataset, filter, expected).await;
    if assigned == "s.b" {
        assert_ids_match_oracle(&dataset, "s.b = 99", &[2]).await;
    }
    if has_carried_field {
        return;
    }
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 8,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_ids_match_oracle(&dataset, filter, expected).await;
}

/// A `RewriteRows` update (under stable row ids) that touches only a *non-indexed* column moves
/// the matched rows to a new fragment and, because the scalar index's field was not modified,
/// extends that index's fragment coverage onto the new fragment
/// (`register_pure_rewrite_rows_update_frags_in_indices`) so its existing entries are reused.
///
/// That reuse is unsound when a moved row carried a data overlay on the *indexed* field: the
/// update materializes the overlay's current value into the new fragment, but the reused index
/// entry still holds the stale pre-overlay value, and the new fragment (now marked covered) no
/// longer falls to the flat path that previously served the correct value via overlay masking.
///
/// Here `age` is indexed and overlaid (id=1: age 10 -> 999); the update sets the non-indexed
/// `id` column on that row. After it, `age = 10` must stay dropped and `age = 999` must still
/// find the row — otherwise the stale index entry has resurfaced.
#[rstest]
#[tokio::test]
async fn test_update_nonindexed_column_preserves_overlay_masking(
    #[values(false, true)] stable_row_ids: bool,
) {
    let mut dataset = create_base_dataset_with(stable_row_ids).await;
    build_age_index(&mut dataset).await;

    // Overlay fragment 0, offset 1 (id=1): age 10 -> 999, committed after the index.
    let dataset = commit_overlay(
        dataset,
        "age_update",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![i32_array([Some(999)])],
    )
    .await;

    // Masking works before the update.
    assert_eq!(ids_matching(&dataset, "age = 10").await, Vec::<i32>::new());
    assert_eq!(ids_matching(&dataset, "age = 999").await, vec![1]);

    // Update only the non-indexed `id` column of the overlaid row. This is a rewrite-rows move:
    // the row (with age materialized to 999) is written to a new fragment and deleted from
    // fragment 0, keeping its stable row id.
    let dataset = UpdateBuilder::new(Arc::new(dataset))
        .update_where("id = 1")
        .unwrap()
        .set("id", "100")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset;

    // Still masked: the stale age=10 entry must stay dropped and the overlaid age=999 value must
    // still be found (now on the moved row, whose id is 100).
    assert_eq!(
        ids_matching(&dataset, "age = 10").await,
        Vec::<i32>::new(),
        "stale index entry age=10 resurfaced after updating a non-indexed column"
    );
    assert_eq!(
        ids_matching(&dataset, "age = 999").await,
        vec![100],
        "overlaid value age=999 lost after updating a non-indexed column"
    );
    // A row untouched by the overlay is unaffected.
    assert_eq!(ids_matching(&dataset, "age = 20").await, vec![2]);

    let mut dataset = dataset.as_ref().clone();
    dataset.delete("id = 2").await.unwrap();
    assert_ids_match_oracle(&dataset, "age = 10 OR age = 20", &[]).await;
    assert_ids_match_oracle(&dataset, "age = 999", &[100]).await;
    // Once compaction materializes the overlays, coverage must remain honest
    // without the overlay metadata that previously masked the stale entry.
    for _ in 0..2 {
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 32,
                max_overlays_per_fragment: Some(0),
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert!(
            dataset
                .fragments()
                .iter()
                .all(|fragment| fragment.overlays.is_empty())
        );
        assert_ids_match_oracle(&dataset, "age = 10 OR age = 20", &[]).await;
        assert_ids_match_oracle(&dataset, "age = 999", &[100]).await;
        dataset
            .optimize_indices(&OptimizeOptions::merge(10))
            .await
            .unwrap();
        assert_ids_match_oracle(&dataset, "age = 10 OR age = 20", &[]).await;
        assert_ids_match_oracle(&dataset, "age = 999", &[100]).await;
    }
}

/// Text dataset: two fragments, 6 rows each. Schema: id (Int32), text (Utf8).
/// Texts are unique tokens so each row can be identified by its term.
async fn create_text_dataset(stable_row_ids: bool) -> Dataset {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, true),
        ArrowField::new("text", DataType::Utf8, true),
    ]));
    let texts: Vec<&str> = vec![
        "apple pie",
        "apple banana", // row 1, fragment 0 — will be overlaid in tests
        "cherry cake",
        "banana split",
        "orange juice",
        "grape vine",
        "mango sorbet", // fragment 1 starts here
        "pear tart",
        "lemon curd",
        "peach cobbler",
        "plum pudding",
        "fig newton",
    ];
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..12)),
            Arc::new(StringArray::from(texts)),
        ],
    )
    .unwrap();
    let write_params = WriteParams {
        max_rows_per_file: 6,
        enable_stable_row_ids: stable_row_ids,
        ..Default::default()
    };
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
    Dataset::write(reader, "memory://", Some(write_params))
        .await
        .unwrap()
}

async fn build_text_fts_index(dataset: &mut Dataset) {
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
}

#[derive(Clone, Copy)]
enum FtsPublication {
    Staged,
    Restamped,
    DirectCommit { stable: bool, deferred: bool },
}

#[derive(Clone, Copy)]
enum RestoredFtsChange {
    ReusedField,
    Overlay,
    RewriteColumns,
}

#[rstest]
#[case::staged(FtsPublication::Staged)]
#[case::restamped(FtsPublication::Restamped)]
#[case::direct_addresses(FtsPublication::DirectCommit { stable: false, deferred: false })]
#[case::direct_stable(FtsPublication::DirectCommit { stable: true, deferred: false })]
#[case::deferred_addresses(FtsPublication::DirectCommit { stable: false, deferred: true })]
#[case::deferred_stable(FtsPublication::DirectCommit { stable: true, deferred: true })]
#[tokio::test]
async fn fts_covering_staged_values_after_restore(
    #[case] publication: FtsPublication,
    #[values(
        RestoredFtsChange::ReusedField,
        RestoredFtsChange::Overlay,
        RestoredFtsChange::RewriteColumns
    )]
    change: RestoredFtsChange,
) -> lance_core::Result<()> {
    let reuses_field_id = matches!(change, RestoredFtsChange::ReusedField);
    let stable = matches!(
        publication,
        FtsPublication::DirectCommit { stable: true, .. }
    );
    let mut dataset = create_text_dataset(stable).await;
    if !reuses_field_id {
        dataset.migrate_to_non_reusable_field_ids().await?;
    }
    let mut before = dataset.clone();
    let column = || {
        NewColumnTransform::AllNulls(Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "payload",
            DataType::Int32,
            true,
        )])))
    };
    dataset.add_columns(column(), None, None).await?;
    let id = dataset.schema().field("payload").unwrap().id;
    if !reuses_field_id {
        before = dataset.clone();
    }
    if matches!(change, RestoredFtsChange::RewriteColumns) {
        let update = arrow_array::record_batch!(("id", Int32, [0]), ("payload", Int32, [42]))?;
        let schema = update.schema();
        let mut merge = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".into()])?;
        merge
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::DoNothing)
            .write_mode(MergeInsertWriteMode::RewriteColumns);
        let (updated, _) = merge
            .try_build()?
            .execute_reader(RecordBatchIterator::new([Ok(update)], schema))
            .await?;
        dataset = Arc::unwrap_or_clone(updated);
    } else {
        dataset = commit_overlay(
            dataset,
            "original_value",
            0,
            &[id],
            OverlayCoverage::dense([0].into_iter().collect()),
            vec![Arc::new(Int32Array::from(vec![42]))],
        )
        .await;
    }
    let mut params = InvertedIndexParams::default();
    params.covering_columns.push("payload".into());
    let staged = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Inverted, &params)
        .name("fts".into())
        .fragments(vec![0, 1])
        .execute_uncommitted()
        .await?;
    let mut restamped = staged.clone();
    dataset
        .commit_existing_index_segments("fts", "text", vec![restamped.clone()])
        .await?;
    dataset
        .alter_columns(&[ColumnAlteration::new("payload".into()).rename("renamed".into())])
        .await?;
    fn scan(ds: &Dataset, name: &str) -> lance_core::Result<crate::dataset::scanner::Scanner> {
        let mut scan = ds.scan();
        let query = MatchQuery::new("pie".into()).with_column(Some("text".into()));
        scan.full_text_search(FullTextSearchQuery::new_query(query.into()))?
            .project(&[name])?
            .limit(Some(1), None)?;
        Ok(scan)
    }
    let renamed = scan(&dataset, "renamed")?;
    let hits = renamed.try_into_batch().await?;
    assert_eq!(
        hits["renamed"]
            .as_primitive::<Int32Type>()
            .iter()
            .collect::<Vec<_>>(),
        [Some(42)]
    );
    let metrics = renamed.analyze_plan().await?;
    assert!(metrics.contains("covering_take_rows=0"), "{metrics}");
    assert!(metrics.contains("covering_demand_rows=0"), "{metrics}");

    let compact = async |ds: &mut Dataset, deferred: bool| -> lance_core::Result<()> {
        let result = compact_files(
            ds,
            CompactionOptions {
                target_rows_per_fragment: 32,
                defer_index_remap: deferred,
                ..Default::default()
            },
            None,
        )
        .await?;
        assert_eq!((result.fragments_removed, result.fragments_added), (2, 1));
        Ok(())
    };
    if let FtsPublication::DirectCommit { deferred, .. } = publication {
        compact(&mut dataset, deferred).await?;
        let renamed = scan(&dataset, "renamed")?;
        let hits = renamed.try_into_batch().await?;
        assert_eq!(
            hits["renamed"]
                .as_primitive::<Int32Type>()
                .iter()
                .collect::<Vec<_>>(),
            [Some(42)]
        );
        if !deferred {
            let metrics = renamed.analyze_plan().await?;
            assert!(metrics.contains("covering_take_rows=0"), "{metrics}");
        }
    }

    let mut before = dataset.checkout_version(before.version().version).await?;
    before.restore().await?;
    if reuses_field_id {
        before.add_columns(column(), None, None).await?;
    }
    assert_eq!(before.schema().field("payload").unwrap().id, id);

    // A publisher can re-stamp the descriptor while retaining the same documents.
    restamped.dataset_version = before.version().version;
    restamped.metadata.clear();
    let FtsPublication::DirectCommit { deferred, .. } = publication else {
        let incoming = match publication {
            FtsPublication::Staged => staged,
            _ => restamped,
        };
        let result = before
            .commit_existing_index_segments("fts", "text", vec![incoming])
            .await;
        if reuses_field_id {
            let error = result.unwrap_err();
            assert!(
                matches!(error, lance_core::Error::InvalidInput { .. }),
                "{error}"
            );
            assert!(error.to_string().contains("field identity"), "{error}");
        } else {
            result?;
            let hits = scan(&before, "payload")?.try_into_batch().await?;
            assert_eq!(
                hits["payload"]
                    .as_primitive::<Int32Type>()
                    .iter()
                    .collect::<Vec<_>>(),
                [None]
            );
            let indices = before.load_indices_by_name("fts").await?;
            assert_eq!(
                indices[0].fragment_bitmap.as_ref().unwrap(),
                &RoaringBitmap::from_iter([1])
            );
        }
        return Ok(());
    };

    let mut stale = Dataset::commit(
        WriteDestination::Dataset(Arc::new(before.clone())),
        Operation::CreateIndex {
            new_indices: vec![restamped],
            removed_indices: vec![],
        },
        Some(before.version().version),
        None,
        None,
        dataset.session(),
        false,
    )
    .await?;
    assert!(Arc::ptr_eq(&stale.session, &dataset.session));
    for after_compact in [false, true] {
        if after_compact {
            compact(&mut stale, deferred).await?;
        }
        let expected = stale
            .scan()
            .filter("id = 0")?
            .project(&["payload"])?
            .try_into_batch()
            .await?;
        assert_eq!(
            expected["payload"]
                .as_primitive::<Int32Type>()
                .iter()
                .collect::<Vec<_>>(),
            [None]
        );
        for capacity in [16 << 20, 0] {
            stale.session.set_index_cache_capacity(capacity)?;
            let hits = scan(&stale, "payload")?.try_into_batch().await?;
            assert_eq!(
                hits["payload"].as_primitive::<Int32Type>(),
                expected["payload"].as_primitive::<Int32Type>(),
                "after_compact={after_compact}, capacity={capacity}"
            );
        }
    }
    Ok(())
}

/// FTS index with token positions stored, required for phrase queries.
async fn build_text_fts_index_with_positions(dataset: &mut Dataset) {
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default().with_position(true),
            true,
        )
        .await
        .unwrap();
}

/// Collect sorted IDs of rows returned by an FTS query.
async fn fts_ids(dataset: &Dataset, query: FullTextSearchQuery) -> Vec<i32> {
    let results = dataset
        .scan()
        .full_text_search(query)
        .unwrap()
        .project(&["id"])
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let mut ids = ids_from_batches(&results);
    ids.sort_unstable();
    ids
}

async fn fts_ids_matching(dataset: &Dataset, term: &str) -> Vec<i32> {
    fts_ids(dataset, FullTextSearchQuery::new(term.to_owned())).await
}

/// [`scalar_index_hits`] for `contains(text, pattern)` on the `text_idx` index.
async fn substring_index_hits(dataset: &Dataset, pattern: &str) -> u64 {
    let query = TextQuery::StringContains(pattern.to_string());
    scalar_index_hits(dataset, "text", "text_idx", &query).await
}

#[rstest]
#[case::one_live_fragment(false, None, false)]
#[case::multiple_builds(true, None, false)]
#[case::multiple_outputs(true, Some(2), false)]
#[case::incremental_sibling(true, None, true)]
#[tokio::test]
async fn test_ngram_overlay_refresh_rebuilds_retired_coverage(
    #[case] keep_middle: bool,
    #[case] segment_limit: Option<u64>,
    #[case] sibling: bool,
    #[values(false, true)] stable: bool,
) {
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3, 4, 5]),
        ("text", Utf8, ["elm", "oak", "fir", "nut", "fig", "ash"])
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            enable_stable_row_ids: stable,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::NGram);
    let groups = if sibling {
        vec![vec![0, 2], vec![1]]
    } else {
        vec![vec![0, 1, 2]]
    };
    let mut sources = Vec::new();
    for fragments in groups {
        sources.push(
            dataset
                .create_index_builder(&["text"], IndexType::NGram, &params)
                .name("text_idx".into())
                .fragments(fragments)
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments("text_idx", "text", sources.clone())
        .await
        .unwrap();
    dataset
        .delete(if keep_middle { "id >= 4" } else { "id >= 2" })
        .await
        .unwrap();
    let mut dataset = commit_overlay(
        dataset,
        "text",
        0,
        &[1],
        OverlayCoverage::dense([1].into_iter().collect()),
        vec![Arc::new(StringArray::from(vec!["yew"]))],
    )
    .await;
    if sibling {
        dataset = commit_overlay(
            dataset,
            "sibling",
            1,
            &[1],
            OverlayCoverage::dense([1].into_iter().collect()),
            vec![Arc::new(StringArray::from(vec!["yam"]))],
        )
        .await;
    }
    assert!(
        dataset
            .open_frag_reuse_index(&NoOpMetricsCollector)
            .await
            .unwrap()
            .is_none()
    );
    let snapshot = dataset.version_id();
    let options = OptimizeOptions::default()
        .max_rows_per_task(Some(1))
        .max_rows_per_segment(segment_limit);
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    if sibling {
        let partial = plan.merges[0]
            .execute(&dataset, &[])
            .await
            .unwrap()
            .unwrap();
        assert_eq!(partial.replaces, [sources[1].uuid]);
        assert_eq!(
            partial.segment.fragment_bitmap,
            Some([1].into_iter().collect())
        );
    }
    let mut built = Vec::new();
    for task in &plan.tasks {
        built.extend(task.execute(&dataset).await.unwrap());
    }
    let mut results = Vec::new();
    for merge in &plan.merges {
        results.extend(merge.execute(&dataset, &built).await.unwrap());
    }
    commit_optimize_indices(&mut dataset, results, &options)
        .await
        .unwrap();

    let live = if keep_middle { vec![0, 1] } else { vec![0] };
    let rebuilt = if sibling { &[0][..] } else { &live };
    assert_eq!(
        plan.tasks
            .iter()
            .map(|task| task.fragments.clone())
            .collect::<Vec<_>>(),
        rebuilt.iter().map(|id| vec![*id]).collect::<Vec<_>>()
    );
    assert!(
        plan.tasks
            .iter()
            .all(|task| task.rebuild && task.old_segments.is_empty())
    );
    let segments = dataset.load_indices_by_name("text_idx").await.unwrap();
    assert_eq!(
        segments.len(),
        if segment_limit.is_some() {
            live.len()
        } else {
            1
        }
    );
    let coverage = segments.iter().fold(RoaringBitmap::new(), |acc, segment| {
        assert!(sources.iter().all(|source| source.uuid != segment.uuid));
        assert_eq!(segment.dataset_version, snapshot);
        acc | segment.fragment_bitmap.as_ref().unwrap()
    });
    assert_eq!(coverage, live.into_iter().collect());
    let stats = dataset
        .index_scan_statistics("text_idx", Default::default())
        .await
        .unwrap()
        .coverage
        .unwrap();
    assert_eq!(stats.overlay_stale_row_slots, 0);
    assert!(stats.uncovered_fragment_ids.is_empty());
    // Search the files as well: scanner fallback masks stale and retired postings.
    for (term, expected) in [
        ("elm", vec![0]),
        ("yew", vec![1]),
        ("oak", vec![]),
        ("fig", vec![]),
        ("ash", vec![]),
        ("fir", if keep_middle { vec![2] } else { vec![] }),
        ("yam", if sibling { vec![3] } else { vec![] }),
    ] {
        let mut stored = Vec::new();
        for segment in &segments {
            let index = dataset
                .open_scalar_index("text", &segment.uuid, &NoOpMetricsCollector)
                .await
                .unwrap();
            let hits = index
                .search(
                    &TextQuery::StringContains(term.to_owned()),
                    &NoOpMetricsCollector,
                )
                .await
                .unwrap();
            stored.extend(hits.row_addrs().true_rows().row_addrs().unwrap());
        }
        let addresses = expected
            .iter()
            .map(|&id| RowAddress::new_from_parts(id as u32 / 2, id as u32 % 2))
            .collect::<Vec<_>>();
        assert_eq!(stored, addresses, "{term}");
        assert_ids_match_oracle(&dataset, &format!("contains(text, '{term}')"), &expected).await;
    }
    let refreshed = dataset.version_id();
    dataset.optimize_indices(&options).await.unwrap();
    assert_eq!(dataset.version_id(), refreshed);
}

/// Incremental substring merges replace stale row matches with post-overlay matches.
#[rstest]
#[case::ngram(IndexType::NGram)]
#[case::fmindex(IndexType::Fm)]
#[tokio::test]
async fn test_substring_merge_rescans_overlay_stale_fragment(
    #[case] index_type: IndexType,
    #[values(false, true)] stable_row_ids: bool,
) {
    let mut dataset = create_text_dataset(stable_row_ids).await;
    let source_version =
        commit_single_fragment_segments(&mut dataset, "text", index_type, "text_idx").await;

    // Fragment 0, row 1: "apple banana" -> "cherry mango", committed after the segments.
    let mut dataset = commit_overlay(
        dataset,
        "substring_text_overlay",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![Arc::new(StringArray::from(vec![Some("cherry mango")]))],
    )
    .await;

    let merge = OptimizeOptions::merge(2);
    let merged = optimize_into_one_segment(&mut dataset, "text_idx", &merge, &[0, 1]).await;
    assert!(merged.dataset_version > source_version);
    // Row 1 was re-read with the overlay applied: its "apple" and "banana" are gone, its
    // "cherry" and "mango" join the base rows that hold them; fragment 1 was carried over.
    assert_eq!(substring_index_hits(&dataset, "apple").await, 1);
    assert_eq!(substring_index_hits(&dataset, "banana").await, 1);
    assert_eq!(substring_index_hits(&dataset, "cherry").await, 2);
    assert_eq!(substring_index_hits(&dataset, "mango").await, 2);
    assert_eq!(substring_index_hits(&dataset, "pear").await, 1);
    assert_ids_match_oracle(&dataset, "contains(text, 'apple')", &[0]).await;
    assert_ids_match_oracle(&dataset, "contains(text, 'banana')", &[3]).await;
    assert_ids_match_oracle(&dataset, "contains(text, 'mango')", &[1, 6]).await;
    assert_ids_match_oracle(&dataset, "contains(text, 'cherry')", &[1, 2]).await;
    assert_answered_by_index(&dataset, "contains(text, 'mango')").await;
    assert_optimize_is_noop(&mut dataset, &merge, &merged).await;
}

/// A remapping merge re-reads the rows an overlay replaced after their segment was built, in
/// the one pass that indexes the appended fragment: full coverage, the manifest's stamp,
/// current values (NULL override included), nothing listed twice. The appended fragment is
/// overlaid too, to catch a stale set that is not limited to the carried-over coverage.
#[rstest]
#[case::btree(IndexType::BTree)]
#[case::bitmap(IndexType::Bitmap)]
#[tokio::test]
async fn test_remapping_merge_rescans_overlay_stale_fragment(
    #[case] index_type: IndexType,
    #[values(false, true)] stable_row_ids: bool,
) {
    let mut dataset = create_base_dataset_with(stable_row_ids).await;
    commit_single_fragment_segments(&mut dataset, "age", index_type, "age_idx").await;

    // Fragment 0: id 1 age 10 -> 999, id 2 age 20 -> NULL, committed after the segments.
    let mut dataset = overlay_age(dataset, "age_stale", 0, &[(1, Some(999)), (2, None)]).await;
    append_age_fragment(&mut dataset, 12..18).await;
    // Fragment 2 is unindexed and overlaid: id 12 age 120 -> 555.
    let mut dataset = overlay_age(dataset, "age_unindexed", 2, &[(0, Some(555))]).await;

    let merge = OptimizeOptions::merge(2);
    let merged = optimize_into_one_segment(&mut dataset, "age_idx", &merge, &[0, 1, 2]).await;
    assert!(
        dataset
            .unindexed_fragments("age_idx")
            .await
            .unwrap()
            .is_empty()
    );

    assert_eq!(age_hits(&dataset, 999).await, 1);
    assert_eq!(age_hits(&dataset, 10).await, 0);
    assert_eq!(
        scalar_index_hits(&dataset, "age", "age_idx", &SargableQuery::IsNull()).await,
        1
    );
    assert_eq!(age_hits(&dataset, 20).await, 0);
    assert_eq!(
        age_hits(&dataset, 30).await,
        1,
        "fragment 0 must be scanned once, not scanned and carried over"
    );
    assert_eq!(
        age_hits(&dataset, 60).await,
        1,
        "fragment 1 is carried over"
    );
    assert_eq!(age_hits(&dataset, 555).await, 1);
    assert_eq!(age_hits(&dataset, 120).await, 0);
    assert_eq!(
        age_hits(&dataset, 130).await,
        1,
        "the appended fragment must be scanned once"
    );

    assert_ids_match_oracle(&dataset, "age = 10", &[]).await;
    assert_ids_match_oracle(&dataset, "age = 999", &[1]).await;
    assert_ids_match_oracle(&dataset, "age = 20", &[]).await;
    assert_ids_match_oracle(&dataset, "age IS NULL", &[2]).await;
    assert_ids_match_oracle(&dataset, "age = 30", &[3]).await;
    assert_ids_match_oracle(&dataset, "age = 60", &[6]).await;
    assert_ids_match_oracle(&dataset, "age = 555", &[12]).await;
    assert_ids_match_oracle(&dataset, "age = 120", &[]).await;
    assert_ids_match_oracle(&dataset, "age >= 100", &[1, 10, 11, 12, 13, 14, 15, 16, 17]).await;
    let not_null = (0..18).filter(|id| *id != 2).collect::<Vec<i32>>();
    assert_ids_match_oracle(&dataset, "age IS NOT NULL", &not_null).await;
    assert_answered_by_index(&dataset, "age = 999").await;
    assert_answered_by_index(&dataset, "age IS NULL").await;
    assert_optimize_is_noop(&mut dataset, &merge, &merged).await;
}

/// A tagged segment retains its source fragments as provenance after compaction. An
/// overlay on the destination must be folded using derived coverage before stamping current.
#[rstest]
#[case::btree(IndexType::BTree)]
#[case::bitmap(IndexType::Bitmap)]
#[tokio::test]
async fn test_remapping_merge_rescans_overlay_on_tagged_compaction_destination(
    #[case] index_type: IndexType,
) {
    let mut dataset = create_base_dataset().await;
    dataset
        .create_index(
            &["age"],
            index_type,
            Some("age_idx".into()),
            &scalar_params(index_type),
            true,
        )
        .await
        .unwrap();

    // A drained tagged table retains this flag even without an FRI entry. Its
    // next deferred compaction must write tagged history and preserve provenance.
    let indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap();
    {
        let manifest = Arc::make_mut(&mut dataset.manifest);
        manifest.reader_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
        manifest.writer_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
    }
    persist_fixture(&mut dataset, indices.as_ref().clone()).await;
    compact_files(
        &mut dataset,
        CompactionOptions {
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(dataset.fragments().len(), 1);
    let destination_id = dataset.fragments()[0].id as u32;
    assert!(destination_id > 1);
    let stored = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap();
    assert!(
        stored
            .iter()
            .any(lance_table::system_index::frag_reuse::metadata::is_tagged)
    );
    let source = stored.iter().find(|index| index.name == "age_idx").unwrap();
    assert_eq!(source.fragment_bitmap, Some([0, 1].into_iter().collect()));
    assert_eq!(
        dataset.load_indices_by_name("age_idx").await.unwrap()[0].fragment_bitmap,
        Some([destination_id].into_iter().collect())
    );

    // Overlay commits on tagged tables are currently gated. Persist a real overlay
    // as a fixture to exercise maintenance without changing that admission rule.
    let fragment = dataset.get_fragment(destination_id as usize).unwrap();
    let mut writer = fragment
        .write_overlay(&dataset.schema().project_by_ids(&[1], true))
        .await
        .unwrap();
    let batch = arrow_array::record_batch!(
        (
            "_rowaddr",
            UInt64,
            vec![
                u64::from(RowAddress::new_from_parts(destination_id, 1)),
                u64::from(RowAddress::new_from_parts(destination_id, 2)),
            ]
        ),
        ("age", Int32, vec![Some(999), None])
    )
    .unwrap();
    writer.write_batch(&batch).await.unwrap();
    let mut group = writer.finish().await.unwrap().unwrap();
    group.overlays[0].committed_version = dataset.manifest.version + 1;
    let manifest = Arc::make_mut(&mut dataset.manifest);
    Arc::make_mut(&mut manifest.fragments)[0].overlays = group.overlays;
    persist_fixture(&mut dataset, stored.as_ref().clone()).await;

    assert_ids_match_oracle(&dataset, "age = 10", &[]).await;
    assert_ids_match_oracle(&dataset, "age = 999", &[1]).await;
    append_age_fragment(&mut dataset, 12..18).await;
    let appended_id = dataset.fragments().last().unwrap().id as u32;
    let merge = OptimizeOptions::merge(2);
    let merged = optimize_into_one_segment(
        &mut dataset,
        "age_idx",
        &merge,
        &[destination_id, appended_id],
    )
    .await;

    assert_eq!(age_hits(&dataset, 10).await, 0);
    assert_eq!(age_hits(&dataset, 20).await, 0);
    assert_eq!(age_hits(&dataset, 999).await, 1);
    assert_eq!(
        scalar_index_hits(&dataset, "age", "age_idx", &SargableQuery::IsNull()).await,
        1
    );
    assert_ids_match_oracle(&dataset, "age = 10", &[]).await;
    assert_ids_match_oracle(&dataset, "age = 20", &[]).await;
    assert_ids_match_oracle(&dataset, "age = 999", &[1]).await;
    assert_ids_match_oracle(&dataset, "age IS NULL", &[2]).await;
    assert_ids_match_oracle(&dataset, "age = 60", &[6]).await;
    assert_ids_match_oracle(&dataset, "age = 120", &[12]).await;
    assert_answered_by_index(&dataset, "age = 999").await;
    assert_answered_by_index(&dataset, "age IS NULL").await;
    assert_optimize_is_noop(&mut dataset, &merge, &merged).await;
}

/// The same re-read, with the stale rows on fragment 1 rather than fragment 0.
///
/// Fragment 0's addresses are `0 << 32 | offset`, which in a freshly written dataset are the
/// same integers as its row ids, so a stale set built in one domain and used in the other is
/// indistinguishable there. Fragment 1's are not: address `1 << 32 | 1` against row id 7.
/// Only this placement tells the two domains apart, and since #9481 they differ per index
/// type -- a BTree filters its carried-over entries by address even under stable row ids,
/// while Bitmap still filters by row id. The Bitmap cases are the control: they must stay
/// green, or the stale set is keyed to the index rather than narrowed to it.
#[rstest]
#[case::btree(IndexType::BTree)]
#[case::bitmap(IndexType::Bitmap)]
#[tokio::test]
async fn test_remapping_merge_rescans_overlay_stale_rows_off_fragment_zero(
    #[case] index_type: IndexType,
    #[values(false, true)] stable_row_ids: bool,
) {
    let mut dataset = create_base_dataset_with(stable_row_ids).await;
    commit_single_fragment_segments(&mut dataset, "age", index_type, "age_idx").await;

    // Fragment 1: id 7 age 70 -> 777, id 9 age 90 -> NULL, committed after the segments.
    let mut dataset = overlay_age(dataset, "age_stale", 1, &[(1, Some(777)), (3, None)]).await;
    append_age_fragment(&mut dataset, 12..18).await;

    let merge = OptimizeOptions::merge(2);
    let merged = optimize_into_one_segment(&mut dataset, "age_idx", &merge, &[0, 1, 2]).await;
    assert!(
        dataset
            .unindexed_fragments("age_idx")
            .await
            .unwrap()
            .is_empty()
    );

    // The overlaid values replace the stored ones rather than joining them.
    assert_eq!(age_hits(&dataset, 777).await, 1);
    assert_eq!(age_hits(&dataset, 70).await, 0);
    assert_eq!(
        scalar_index_hits(&dataset, "age", "age_idx", &SargableQuery::IsNull()).await,
        1
    );
    assert_eq!(age_hits(&dataset, 90).await, 0);
    assert_eq!(
        age_hits(&dataset, 60).await,
        1,
        "fragment 1 must be scanned once, not scanned and carried over"
    );
    assert_eq!(
        age_hits(&dataset, 30).await,
        1,
        "fragment 0 is carried over untouched"
    );

    assert_ids_match_oracle(&dataset, "age = 70", &[]).await;
    assert_ids_match_oracle(&dataset, "age = 777", &[7]).await;
    assert_ids_match_oracle(&dataset, "age = 90", &[]).await;
    assert_ids_match_oracle(&dataset, "age IS NULL", &[9]).await;
    assert_ids_match_oracle(&dataset, "age = 30", &[3]).await;
    assert_ids_match_oracle(&dataset, "age = 60", &[6]).await;
    let not_null = (0..18).filter(|id| *id != 9).collect::<Vec<i32>>();
    assert_ids_match_oracle(&dataset, "age IS NOT NULL", &not_null).await;
    assert_answered_by_index(&dataset, "age = 777").await;
    assert_optimize_is_noop(&mut dataset, &merge, &merged).await;
}

/// `id` 0..6 with a nullable `List<Utf8>` `tags` column, three rows per fragment (fragments 0 and 1).
async fn create_tags_dataset() -> Dataset {
    let ids = Arc::new(Int32Array::from_iter_values(0..6)) as ArrayRef;
    let tags = string_lists(&[
        &["red", "big"],
        &["blue"],
        &["red"],
        &["green"],
        &["blue", "small"],
        &["red"],
    ]);
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, true),
        ArrowField::new(
            "tags",
            DataType::List(Arc::new(ArrowField::new("item", DataType::Utf8, true))),
            true,
        ),
    ]));
    let batch = RecordBatch::try_new(schema.clone(), vec![ids, tags]).unwrap();
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 3,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

/// LabelList merges through the single-segment `update` arm, whose old-data filter is built
/// apart from the others: the stale fragment must be in the scan and out of that filter.
#[tokio::test]
async fn test_label_list_update_rescans_overlay_stale_fragment() {
    let mut dataset = create_tags_dataset().await;
    dataset
        .create_index(
            &["tags"],
            IndexType::LabelList,
            Some("tags_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    // Fragment 0 offset 1 (id 1): ["blue"] -> ["green", "tiny"], committed after the index.
    let mut dataset = commit_overlay(
        dataset,
        "tags_overlay",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![string_lists(&[&["green", "tiny"]])],
    )
    .await;
    // Fragment 2: ids 6, 7, 8.
    let ids = Arc::new(Int32Array::from_iter_values(6..9)) as ArrayRef;
    let tags = string_lists(&[&["blue"], &["tiny"], &["red"]]);
    let batch = RecordBatch::try_from_iter(vec![("id", ids), ("tags", tags)]).unwrap();
    let schema = batch.schema();
    dataset
        .append(RecordBatchIterator::new(vec![Ok(batch)], schema), None)
        .await
        .unwrap();

    optimize_into_one_segment(
        &mut dataset,
        "tags_idx",
        &OptimizeOptions::merge(1),
        &[0, 1, 2],
    )
    .await;

    async fn label_hits(dataset: &Dataset, label: &str) -> u64 {
        let query = LabelListQuery::HasAnyLabel(vec![ScalarValue::Utf8(Some(label.to_string()))]);
        scalar_index_hits(dataset, "tags", "tags_idx", &query).await
    }
    assert_eq!(
        label_hits(&dataset, "blue").await,
        2,
        "rows 4 and 6; row 1 no longer"
    );
    assert_eq!(label_hits(&dataset, "tiny").await, 2, "rows 1 and 7");
    assert_eq!(
        label_hits(&dataset, "red").await,
        4,
        "rows 0, 2, 5, 8: fragment 0 once"
    );
    assert_eq!(label_hits(&dataset, "green").await, 2, "rows 1 and 3");
    assert_ids_match_oracle(&dataset, "array_has_any(tags, ['blue'])", &[4, 6]).await;
    assert_ids_match_oracle(&dataset, "array_has_any(tags, ['tiny'])", &[1, 7]).await;
    assert_ids_match_oracle(&dataset, "array_has_any(tags, ['green'])", &[1, 3]).await;
    assert_ids_match_oracle(&dataset, "array_has_all(tags, ['red', 'big'])", &[0]).await;
    assert_answered_by_index(&dataset, "array_has_any(tags, ['tiny'])").await;
}

#[rstest::rstest]
#[case::single_task(6, true)]
#[case::multiple_tasks(3, false)]
#[tokio::test]
async fn test_label_list_bounded_merge_with_overlays(
    #[case] max_rows_per_task: u64,
    #[case] single_task: bool,
) {
    let mut dataset = commit_overlay(
        create_tags_dataset().await,
        "tags_initial_null",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![null_string_list()],
    )
    .await;
    commit_single_fragment_segments(&mut dataset, "tags", IndexType::LabelList, "tags_idx").await;
    assert_ids_match_oracle(&dataset, "tags IS NULL", &[1]).await;

    // These rows exercise NULL-to-empty and label replacement in the same source.
    let dataset = commit_overlay(
        dataset,
        "tags_overlay_replaced",
        0,
        &[1, 2],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1, 2])),
        vec![string_lists(&[&[], &["green", "tiny"]])],
    )
    .await;
    let mut dataset = commit_overlay(
        dataset,
        "tags_overlay_null",
        1,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![null_string_list()],
    )
    .await;

    let ids = Arc::new(Int32Array::from_iter_values(6..12)) as ArrayRef;
    let tags = string_lists(&[&["blue"], &["tiny"], &["red"], &[], &[], &[]]);
    let batch = RecordBatch::try_from_iter(vec![("id", ids), ("tags", tags)]).unwrap();
    let schema = batch.schema();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            Some(WriteParams {
                max_rows_per_file: 3,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

    let read_version = dataset.manifest.version;
    let options = OptimizeOptions::merge(2).max_rows_per_task(Some(max_rows_per_task));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert_eq!(plan.merges.len(), 1);
    if single_task {
        assert_eq!(plan.tasks.len(), 1);
        assert_eq!(plan.tasks[0].fragments, vec![2, 3]);
        assert_eq!(plan.tasks[0].old_segments.len(), 2);
        assert!(plan.merges[0].old_segments.is_empty());
    } else {
        assert_eq!(plan.tasks.len(), 2);
        assert!(plan.tasks.iter().all(|task| task.old_segments.is_empty()));
        assert_eq!(plan.merges[0].old_segments.len(), 2);
    }

    let mut built = Vec::with_capacity(plan.tasks.len());
    for task in &plan.tasks {
        built.push(task.execute(&dataset).await.unwrap().unwrap());
    }
    let result = plan.merges[0]
        .execute(&dataset, &built)
        .await
        .unwrap()
        .unwrap();
    if single_task {
        assert_eq!(result.segment.uuid, built[0].segment.uuid);
    }
    assert_eq!(result.segment.dataset_version, read_version);
    assert_eq!(
        result.segment.fragment_bitmap,
        Some(RoaringBitmap::from_iter(0..4))
    );
    commit_optimize_indices(&mut dataset, vec![result], &options)
        .await
        .unwrap();

    let committed = dataset.load_indices_by_name("tags_idx").await.unwrap();
    assert_eq!(committed[0].dataset_version, read_version);
    assert_eq!(committed.len(), 1);
    for (filter, expected) in [
        ("array_has_any(tags, ['blue'])", vec![6]),
        ("array_has_any(tags, ['tiny'])", vec![2, 7]),
        ("array_has_any(tags, ['green'])", vec![2, 3]),
        ("array_has_any(tags, ['small'])", vec![]),
        ("array_has_all(tags, ['red', 'big'])", vec![0]),
        ("tags IS NULL", vec![4]),
    ] {
        assert_ids_match_oracle(&dataset, filter, &expected).await;
    }
    let not_blue = "NOT array_has_any(tags, ['blue'])";
    assert_ids_match_oracle(&dataset, not_blue, &[0, 1, 2, 3, 5, 7, 8, 9, 10, 11]).await;
    assert_answered_by_index(&dataset, not_blue).await;
    assert_answered_by_index(&dataset, "array_has_any(tags, ['tiny'])").await;
}

/// Staleness is collected over the selected segments only: a stale fragment under a segment
/// `merge(1)` leaves alone keeps its segment, stamp and mask, and is not covered twice.
#[tokio::test]
async fn test_remapping_merge_leaves_unselected_stale_segment_alone() {
    let mut dataset = create_base_dataset().await;
    let source_version =
        commit_single_fragment_segments(&mut dataset, "age", IndexType::BTree, "age_idx").await;
    // Segments commit in fragment order: `merge(1)` selects fragment 1's, fragment 0's stays.
    let untouched = dataset.load_indices_by_name("age_idx").await.unwrap()[0].clone();
    assert_eq!(
        untouched.fragment_bitmap,
        Some(RoaringBitmap::from_iter([0u32]))
    );

    // Fragment 0 offset 1 (id 1): 10 -> 999.
    let mut dataset = overlay_age(dataset, "age_unselected", 0, &[(1, Some(999))]).await;
    append_age_fragment(&mut dataset, 12..18).await;

    let built_from = dataset.manifest.version;
    dataset
        .optimize_indices(&OptimizeOptions::merge(1))
        .await
        .unwrap();
    let after = dataset.load_indices_by_name("age_idx").await.unwrap();
    assert_eq!(after.len(), 2);
    let kept = after
        .iter()
        .find(|segment| segment.uuid == untouched.uuid)
        .expect("the unselected segment survives untouched");
    assert_eq!(kept.dataset_version, source_version);
    assert_eq!(kept.fragment_bitmap, untouched.fragment_bitmap);
    let merged = after
        .iter()
        .find(|segment| segment.uuid != untouched.uuid)
        .unwrap();
    assert_eq!(merged.dataset_version, built_from);
    assert_eq!(
        merged.fragment_bitmap,
        Some(RoaringBitmap::from_iter([1u32, 2])),
        "no fragment is covered twice: {after:?}"
    );

    // The untouched segment's pre-overlay entry stays in its file, masked by its stamp.
    assert_eq!(age_hits(&dataset, 10).await, 1);
    assert_eq!(age_hits(&dataset, 999).await, 0);
    assert_eq!(age_hits(&dataset, 20).await, 1);
    assert_ids_match_oracle(&dataset, "age = 999", &[1]).await;
    assert_ids_match_oracle(&dataset, "age = 10", &[]).await;
    assert_ids_match_oracle(&dataset, "age = 20", &[2]).await;
}

/// Partial publication must leave the other owner available to a new plan.
#[rstest]
#[tokio::test]
async fn test_overlay_only_refresh_partial_commit(#[values(false, true)] stable: bool) {
    let mut dataset = create_base_dataset_with(stable).await;
    commit_single_fragment_segments(&mut dataset, "age", IndexType::BTree, "age_idx").await;
    let options = OptimizeOptions::default().max_rows_per_segment(Some(6));
    let dataset = commit_overlay(
        dataset,
        "unrelated",
        0,
        &[0],
        OverlayCoverage::dense([0].into_iter().collect()),
        vec![i32_array([Some(0)])],
    )
    .await;
    let idle = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert!(idle.tasks.is_empty() && idle.merges.is_empty());
    let dataset = overlay_age(dataset, "first", 0, &[(1, Some(999))]).await;
    // Both segments cover six rows. A size tier can leave the stale first
    // segment alone or select both, even though only the first has an overlay.
    let by_size = OptimizeOptions::default().max_rows_per_task(Some(6));
    let idle = plan_optimize_indices(&dataset, &by_size.clone().segment_size_ratio(Some(0.5)))
        .await
        .unwrap();
    assert!(idle.tasks.is_empty() && idle.merges.is_empty());
    let pair = plan_optimize_indices(&dataset, &by_size.segment_size_ratio(Some(1.0)))
        .await
        .unwrap();
    assert!(pair.tasks.is_empty());
    assert_eq!(pair.merges.len(), 1);
    assert_eq!(pair.merges[0].old_segments.len(), 2);
    // Packing the explicit window into singletons still refreshes the
    // affected owner, without forcing a rewrite of the clean sibling.
    let split = plan_optimize_indices(
        &dataset,
        &OptimizeOptions::merge(2).max_rows_per_segment(Some(6)),
    )
    .await
    .unwrap();
    assert!(split.tasks.is_empty());
    assert_eq!(split.merges.len(), 1);
    assert_eq!(split.merges[0].old_segments.len(), 1);
    assert_eq!(
        split.merges[0].old_segments[0].fragment_bitmap,
        Some([0].into_iter().collect())
    );
    let mut dataset = overlay_age(dataset, "second", 1, &[(1, Some(888))]).await;
    for explicit in [OptimizeOptions::append(), OptimizeOptions::merge(1)] {
        let idle = plan_optimize_indices(&dataset, &explicit).await.unwrap();
        assert!(idle.tasks.is_empty() && idle.merges.is_empty());
    }
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    let plan: crate::index::optimize::OptimizeIndicesPlan =
        serde_json::from_slice(&serde_json::to_vec(&plan).unwrap()).unwrap();
    assert!(plan.tasks.is_empty());
    let [first, second] = plan.merges.as_slice() else {
        panic!("expected two standalone owners")
    };
    let [source] = first.old_segments.as_slice() else {
        panic!("expected one source")
    };
    let [remaining] = second.old_segments.as_slice() else {
        panic!("expected one source")
    };
    assert_ne!(source.uuid, remaining.uuid);
    assert_eq!(source.fragment_bitmap, Some([0].into_iter().collect()));
    assert_eq!(remaining.fragment_bitmap, Some([1].into_iter().collect()));
    let result = first.execute(&dataset, &[]).await.unwrap().unwrap();
    let retry = first.execute(&dataset, &[]).await.unwrap().unwrap();
    assert_eq!(result.replaces, [source.uuid]);
    assert_eq!(result.segment.fragment_bitmap, source.fragment_bitmap);
    assert_eq!(result.segment.dataset_version, plan.read_version);
    assert_eq!(retry.replaces, result.replaces);
    commit_optimize_indices(&mut dataset, vec![result], &options)
        .await
        .unwrap();
    let partial = dataset.version_id();
    assert!(
        commit_optimize_indices(&mut dataset, vec![retry], &options)
            .await
            .is_err()
    );
    dataset.checkout_latest().await.unwrap();
    assert_eq!(dataset.version_id(), partial);
    let next = plan_optimize_indices(&dataset, &options).await.unwrap();
    let [merge] = next.merges.as_slice() else {
        panic!("expected the remaining owner")
    };
    assert!(next.tasks.is_empty());
    assert_eq!(merge.old_segments[0].uuid, remaining.uuid);
    assert_eq!(age_hits(&dataset, 999).await, 1);
    assert_eq!(age_hits(&dataset, 888).await, 0);
    let result = merge.execute(&dataset, &[]).await.unwrap().unwrap();
    assert_eq!(result.replaces, [remaining.uuid]);
    assert_eq!(result.segment.fragment_bitmap, remaining.fragment_bitmap);
    assert_eq!(result.segment.dataset_version, partial);
    commit_optimize_indices(&mut dataset, vec![result], &options)
        .await
        .unwrap();
    let coverage = dataset
        .index_scan_statistics(
            "age_idx",
            crate::index::IndexScanStatisticsOptions::default().with_segment_stats(true),
        )
        .await
        .unwrap()
        .coverage
        .unwrap();
    assert_eq!(coverage.overlay_stale_row_slots, 0);
    assert!(coverage.uncovered_fragment_ids.is_empty());
    assert_eq!(coverage.covered_fragment_count, 2);
    for (age, ids) in [(10, vec![]), (70, vec![]), (888, vec![7]), (999, vec![1])] {
        assert_eq!(age_hits(&dataset, age).await, ids.len() as u64);
        assert_ids_match_oracle(&dataset, &format!("age = {age}"), &ids).await;
    }
    let version = dataset.version_id();
    dataset.optimize_indices(&options).await.unwrap();
    assert_eq!(dataset.version_id(), version);
}

/// `id` = 0..rows and `age` = id * 10 in ONE v2.1 fragment, so the `age` column spans
/// several mini-block chunks (at most 4096 values each).
async fn create_wide_age_dataset(rows: i32) -> Dataset {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, true),
        ArrowField::new("age", DataType::Int32, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..rows)),
            Arc::new(Int32Array::from_iter_values((0..rows).map(|v| v * 10))),
        ],
    )
    .unwrap();
    let write_params = WriteParams {
        max_rows_per_file: rows as usize * 2,
        data_storage_version: Some(LanceFileVersion::V2_1),
        ..Default::default()
    };
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
    let dataset = Dataset::write(reader, "memory://", Some(write_params))
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), 1);
    dataset
}

/// One overlaid row in a fragment whose indexed column spans ~10 chunks: the merge reads a
/// fraction of its file, and the appended fragment in full.
#[rstest]
#[tokio::test]
async fn test_remapping_merge_reads_only_overlaid_rows(#[values(false, true)] append: bool) {
    let mut dataset = create_wide_age_dataset(40_000).await;
    dataset
        .create_index(
            &["age"],
            IndexType::BTree,
            Some("age_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    // Fragment 0 offset 20_000 (id 20000): 200000 -> 999, committed after the index.
    let mut dataset = overlay_age(dataset, "age_wide", 0, &[(20_000, Some(999))]).await;
    if append {
        append_age_fragment(&mut dataset, 40_000..40_006).await;
    }

    let base_file = dataset.get_fragment(0).unwrap().metadata().files[0].clone();
    let base_size = base_file
        .file_size_bytes
        .get()
        .expect("the writer records the data file size")
        .get();
    let appended_file = dataset
        .get_fragment(1)
        .map(|f| f.metadata().files[0].clone());
    dataset.table_state.storage.as_ref().io_stats_incremental(); // Reset
    if append {
        optimize_into_one_segment(&mut dataset, "age_idx", &OptimizeOptions::merge(2), &[0, 1])
            .await;
    } else {
        optimize_into_one_segment(&mut dataset, "age_idx", &OptimizeOptions::default(), &[0]).await;
    }
    let requests = dataset
        .table_state
        .storage
        .as_ref()
        .io_stats_incremental()
        .requests;
    let base_reads = requests
        .iter()
        .filter(|request| request.path.as_ref().ends_with(base_file.path.as_str()))
        .collect::<Vec<_>>();
    // A read without a range is a whole-file read.
    let base_bytes = base_reads
        .iter()
        .map(|request| {
            request
                .range
                .as_ref()
                .map_or(base_size, |range| range.end - range.start)
        })
        .sum::<u64>();
    // Observed: a 167_044-byte file, of which the merge reads one 2_320-byte range (the chunk
    // holding the overlaid row; the footer comes from the metadata cache).
    assert!(
        base_bytes * 3 < base_size,
        "the merge read {base_bytes} of {base_size} bytes of the stale fragment in {} \
         requests: {base_reads:?}",
        base_reads.len()
    );
    if let Some(appended_file) = appended_file {
        assert!(
            requests
                .iter()
                .any(|r| r.path.as_ref().ends_with(appended_file.path.as_str()))
        );
    }

    assert_eq!(age_hits(&dataset, 999).await, 1);
    assert_eq!(age_hits(&dataset, 200_000).await, 0);
    assert_eq!(age_hits(&dataset, 199_990).await, 1);
    assert_ids_match_oracle(&dataset, "age = 999", &[20_000]).await;
    assert_ids_match_oracle(&dataset, "age = 200000", &[]).await;
    assert_ids_match_oracle(&dataset, "age = 199990", &[19_999]).await;
    if append {
        assert_ids_match_oracle(&dataset, "age = 400050", &[40_005]).await;
    }
}

#[rstest]
#[case::btree(IndexType::BTree, false, 0)]
#[case::bitmap(IndexType::Bitmap, false, 0)]
#[case::btree_replaced(IndexType::BTree, true, 1)]
#[case::zonemap(IndexType::ZoneMap, false, 1)]
#[case::zonemap_all(IndexType::ZoneMap, true, 2)]
#[case::bloomfilter(IndexType::BloomFilter, false, 1)]
#[case::bloomfilter_all(IndexType::BloomFilter, true, 2)]
#[tokio::test]
async fn test_scalar_physical_merge_refreshes_overlay(
    #[case] index_type: IndexType,
    #[case] refresh_both: bool,
    #[case] expected_minor: u32,
    #[values(false, true)] stable_ids: bool,
    #[values(false, true)] optimize: bool,
) {
    let mut dataset = create_base_dataset_with(stable_ids).await;
    dataset.start_tracking_index_minor_versions().await.unwrap();
    let params = scalar_params(index_type);
    let old = CreateIndexBuilder::new(&mut dataset, &["age"], index_type, &params)
        .name("age_idx".into())
        .fragments(vec![0])
        .execute_uncommitted()
        .await
        .unwrap();
    let updates = if refresh_both {
        // Together with the deletion, these updates replace all old entries from F0.
        dataset.delete("id = 5").await.unwrap();
        vec![
            (0, Some(100)),
            (1, Some(999)),
            (2, None),
            (3, None),
            (4, None),
        ]
    } else {
        vec![(1, Some(999))]
    };
    if !optimize {
        dataset = overlay_age(dataset, "old_segment", 0, &updates).await;
    }
    dataset = overlay_age(dataset, "new_segment", 1, &[(1, Some(999))]).await;
    crate::index::segment::test_minor_version::set(1);
    let fresh = CreateIndexBuilder::new(&mut dataset, &["age"], index_type, &params)
        .name("age_idx".into())
        .fragments(vec![1])
        .execute_uncommitted()
        .await
        .unwrap();
    let sources = vec![old, fresh];
    if optimize {
        // Publishing after an overlay can withdraw coverage before optimize
        // sees the old segment. Keep both fragments indexed until the update.
        dataset
            .commit_existing_index_segments("age_idx", "age", sources.clone())
            .await
            .unwrap();
        dataset = overlay_age(dataset, "old_segment", 0, &updates).await;
    }
    if refresh_both {
        dataset = overlay_age(dataset, "refresh_second", 1, &[(2, Some(888))]).await;
    }
    // Only sources that supply old entries contribute their generation.
    crate::index::segment::test_minor_version::set(2);
    let minor_version = if optimize {
        optimize_into_one_segment(&mut dataset, "age_idx", &OptimizeOptions::merge(2), &[0, 1])
            .await
            .minor_version
    } else {
        let merged = dataset
            .merge_existing_index_segments(sources)
            .await
            .unwrap();
        assert_eq!(merged.dataset_version, dataset.manifest.version);
        assert_eq!(merged.fragment_bitmap, Some([0, 1].into_iter().collect()));
        let minor_version = merged.minor_version;
        dataset
            .commit_existing_index_segments("age_idx", "age", vec![merged])
            .await
            .unwrap();
        minor_version
    };
    assert_eq!(minor_version, expected_minor);
    assert_ids_match_oracle(&dataset, "age = 999", &[1, 7]).await;
    assert_ids_match_oracle(&dataset, "age = 10 OR age = 70", &[]).await;
    if refresh_both {
        assert_ids_match_oracle(&dataset, "age = 888", &[8]).await;
        assert_ids_match_oracle(&dataset, "age IS NULL", &[2, 3, 4]).await;
    }
    if matches!(index_type, IndexType::BTree | IndexType::Bitmap) {
        assert_eq!(age_hits(&dataset, 999).await, 2);
        assert_eq!(age_hits(&dataset, 10).await, 0);
        assert_eq!(age_hits(&dataset, 70).await, 0);
    }
}

#[rstest]
#[case::unbounded(None, 1)]
#[case::single(Some(18), 1)]
#[case::split(Some(6), 3)]
#[tokio::test]
async fn test_summary_optimize_plans_fully_overlaid_sources(
    #[case] limit: Option<u64>,
    #[case] tasks: usize,
    #[values(IndexType::ZoneMap, IndexType::BloomFilter)] kind: IndexType,
) -> crate::Result<()> {
    let mut dataset = create_base_dataset_with(false).await;
    dataset
        .create_index(
            &["age"],
            kind,
            Some("age_idx".into()),
            &scalar_params(kind),
            true,
        )
        .await?;
    let old = dataset.load_indices_by_name("age_idx").await?[0].uuid;
    // A single new fragment could absorb this owner, but neither of its
    // fragments can contribute any zones. Budget all three before dispatch.
    dataset = overlay_age(dataset, "first", 0, &[(1, Some(999))]).await;
    dataset = overlay_age(dataset, "second", 1, &[(1, None)]).await;
    append_age_fragment(&mut dataset, 12..18).await;
    let options = OptimizeOptions::merge(1).max_rows_per_task(limit);
    let plan = plan_optimize_indices(&dataset, &options).await?;
    assert_eq!(plan.tasks.len(), tasks);
    assert_eq!(plan.merges.len(), 1);
    if let Some(limit) = limit {
        assert_eq!(plan.merges[0].replaces, [old]);
        let mut built = Vec::new();
        for task in &plan.tasks {
            assert!(task.rebuild && task.old_segments.is_empty());
            assert!(task.fragments.len() as u64 * 6 <= limit);
            let result = task.execute(&dataset).await?.unwrap();
            assert_eq!(
                result.segment.fragment_bitmap,
                Some(task.fragments.iter().copied().collect())
            );
            built.push(result);
        }
        let result = plan.merges[0].execute(&dataset, &built).await?.unwrap();
        commit_optimize_indices(&mut dataset, vec![result], &options).await?;
    } else {
        dataset.optimize_indices(&options).await?;
    }
    let segments = dataset.load_indices_by_name("age_idx").await?;
    assert_eq!(segments.len(), 1);
    assert_ne!(segments[0].uuid, old);
    assert_eq!(
        segments[0].fragment_bitmap.as_ref(),
        Some(dataset.fragment_bitmap().as_ref())
    );
    assert_ids_match_oracle(&dataset, "age = 999 OR age = 120", &[1, 12]).await;
    assert_ids_match_oracle(&dataset, "age IS NULL", &[7]).await;
    Ok(())
}

#[tokio::test]
async fn test_srid_fri_zonemap_merge_refreshes_overlay() {
    let mut dataset = create_base_dataset_with(true).await;
    append_age_fragment(&mut dataset, 12..18).await;
    // Create v0 reuse history without changing the fragment that will get an overlay.
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 12,
            excluded_fragment_ids: vec![0],
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(
        dataset
            .open_frag_reuse_index(&NoOpMetricsCollector)
            .await
            .unwrap()
            .is_some()
    );
    let destination = dataset.fragments()[1].id as u32;
    let params = scalar_params(IndexType::ZoneMap);
    let old = CreateIndexBuilder::new(&mut dataset, &["age"], IndexType::ZoneMap, &params)
        .name("age_idx".into())
        .fragments(vec![0])
        .execute_uncommitted()
        .await
        .unwrap();
    let mut dataset = overlay_age(dataset, "new_max", 0, &[(1, Some(999))]).await;

    // Raw publication has no refresh step and must still reject the same stale file.
    let error = CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(Transaction::new(
            dataset.version_id(),
            Operation::CreateIndex {
                new_indices: vec![old.clone()],
                removed_indices: vec![],
            },
            None,
        ))
        .await
        .unwrap_err();
    assert!(
        matches!(error, crate::Error::InvalidInput { .. }),
        "{error}"
    );
    assert!(error.to_string().contains("unverified coverage"), "{error}");

    let fresh = CreateIndexBuilder::new(&mut dataset, &["age"], IndexType::ZoneMap, &params)
        .name("age_idx".into())
        .fragments(vec![destination])
        .execute_uncommitted()
        .await
        .unwrap();
    let merged = dataset
        .merge_existing_index_segments(vec![old, fresh])
        .await
        .unwrap();
    assert_eq!(merged.dataset_version, dataset.version_id());
    assert_eq!(
        merged.fragment_bitmap,
        Some([0, destination].into_iter().collect())
    );
    dataset
        .commit_existing_index_segments("age_idx", "age", vec![merged])
        .await
        .unwrap();
    assert_eq!(
        dataset
            .statistics()
            .column_value_range("age")
            .await
            .unwrap(),
        Some((ScalarValue::Int32(Some(0)), ScalarValue::Int32(Some(999))))
    );
    assert_ids_match_oracle(&dataset, "age = 999", &[1]).await;
}

#[tokio::test]
async fn test_bitmap_merge_refreshes_unsorted_boolean_rows() {
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        ("flag", Boolean, [Some(false), Some(true), None, Some(true)])
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 3,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    commit_single_fragment_segments(&mut dataset, "flag", IndexType::Bitmap, "flag_idx").await;
    let sources = dataset.load_indices_by_name("flag_idx").await.unwrap();
    let mut dataset = commit_overlay(
        dataset,
        "flags",
        0,
        &[1],
        OverlayCoverage::dense((0..3).collect()),
        vec![Arc::new(arrow_array::BooleanArray::from(vec![
            Some(true),
            None,
            Some(false),
        ]))],
    )
    .await;
    let merged = dataset
        .merge_existing_index_segments(sources)
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments("flag_idx", "flag", vec![merged])
        .await
        .unwrap();
    assert_ids_match_oracle(&dataset, "flag = true", &[0, 3]).await;
    assert_ids_match_oracle(&dataset, "flag IS NULL", &[1]).await;
    assert_ids_match_oracle(&dataset, "flag = false", &[2]).await;
}

#[rstest]
#[tokio::test]
async fn test_fmindex_merge_refreshes_overlay(#[values(false, true)] tagged: bool) {
    // FMIndex is admitted on a tagged table without stable row IDs.
    let mut dataset = create_text_dataset(!tagged).await;
    let source_version =
        commit_single_fragment_segments(&mut dataset, "text", IndexType::Fm, "text_idx").await;
    let segments = dataset.load_indices_by_name("text_idx").await.unwrap();
    let mut dataset = commit_overlay(
        dataset,
        "fmindex_overlay",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![Arc::new(StringArray::from(vec![Some("cherry mango")]))],
    )
    .await;
    dataset.delete("id = 3").await.unwrap();
    if tagged {
        // Publish the overlay before tagging. Rewrite only an unindexed
        // fragment, so the two FMIndex sources have an identity plan.
        let appended =
            arrow_array::record_batch!(("id", Int32, [12, 13]), ("text", Utf8, ["lime", "melon"]))
                .unwrap();
        dataset
            .append(
                RecordBatchIterator::new([Ok(appended.clone())], appended.schema()),
                None,
            )
            .await
            .unwrap();
        let old = dataset.fragments().last().unwrap().clone();
        let reserved = Transaction::new(
            dataset.manifest.version,
            Operation::ReserveFragments { num_fragments: 2 },
            None,
        );
        dataset
            .apply_commit(reserved, &Default::default(), &Default::default())
            .await
            .unwrap();
        let (transition, new_fragments) = prepare_partition(&dataset, &[old.id], old.id + 1).await;
        let fri = crate::index::frag_reuse::frag_reuse_entry_appending(&dataset, vec![transition])
            .await
            .unwrap();
        let rewrite = Transaction::new(
            dataset.manifest.version,
            Operation::Rewrite {
                groups: vec![RewriteGroup {
                    old_fragments: vec![old],
                    new_fragments,
                }],
                rewritten_indices: vec![],
                frag_reuse_index: Some(fri),
            },
            None,
        );
        dataset = CommitBuilder::new(Arc::new(dataset))
            .execute(rewrite)
            .await
            .unwrap();
    }
    assert_eq!(
        crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap()
            .iter()
            .any(lance_table::system_index::frag_reuse::metadata::is_tagged),
        tagged
    );
    let untouched = &dataset.fragments()[1].files[0].path;
    dataset.table_state.storage.io_stats_incremental();
    let merged = dataset
        .merge_existing_index_segments(segments)
        .await
        .unwrap();
    let requests = dataset.table_state.storage.io_stats_incremental().requests;
    assert!(
        !requests
            .iter()
            .any(|r| r.path.as_ref().ends_with(untouched.as_str())),
        "FMIndex refresh rescanned the untouched fragment: {requests:?}"
    );
    assert_eq!(merged.dataset_version, dataset.version_id());
    dataset
        .commit_existing_index_segments("text_idx", "text", vec![merged.clone()])
        .await
        .unwrap();
    assert_ids_match_oracle(&dataset, "contains(text, 'apple')", &[0]).await;
    assert_ids_match_oracle(&dataset, "contains(text, 'mango')", &[1, 6]).await;
    if !tagged {
        // The merged file includes the replacement text that restore rolled back.
        let mut restored = dataset.checkout_version(source_version).await.unwrap();
        restored.restore().await.unwrap();
        let error = restored
            .commit_existing_index_segments("text_idx", "text", vec![merged])
            .await
            .unwrap_err();
        assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
        assert!(
            error.to_string().contains("different overlay history"),
            "{error}"
        );
        assert_ids_match_oracle(&restored, "contains(text, 'banana')", &[1, 3]).await;
    }
}

#[tokio::test]
async fn test_ngram_remap_excludes_newer_overlay_fragments() {
    let mut dataset = create_text_dataset(false).await;
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::NGram);
    dataset
        .create_index(
            &["text"],
            IndexType::NGram,
            Some("text_ngram".to_string()),
            &params,
            false,
        )
        .await
        .unwrap();
    let source_version =
        dataset.load_indices_by_name("text_ngram").await.unwrap()[0].dataset_version;

    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 12,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let compacted_fragment_id = dataset.get_fragments()[0].id();
    let mut dataset = commit_overlay(
        dataset,
        "ngram_after_compaction",
        compacted_fragment_id as u64,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![Arc::new(StringArray::from(vec![Some("cherry mango")]))],
    )
    .await;

    remapping::remap_column_index(&mut dataset, &["text"], Some("text_ngram".to_string()))
        .await
        .unwrap();

    let committed = dataset.load_indices_by_name("text_ngram").await.unwrap();
    assert_eq!(committed.len(), 1);
    assert!(committed[0].dataset_version > source_version);
    assert!(
        !committed[0]
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .contains(compacted_fragment_id as u32)
    );
    assert_eq!(
        ids_matching(&dataset, "contains(text, 'apple')").await,
        vec![0]
    );
    assert_eq!(
        ids_matching(&dataset, "contains(text, 'mango')").await,
        vec![1, 6]
    );
}

async fn fts_phrase_ids_matching(dataset: &Dataset, phrase: &str) -> Vec<i32> {
    use lance_index::scalar::inverted::query::{FtsQuery, PhraseQuery};

    let query = FullTextSearchQuery::new_query(FtsQuery::Phrase(
        PhraseQuery::new(phrase.to_owned()).with_column(Some("text".to_owned())),
    ));
    fts_ids(dataset, query).await
}

/// An overlay committed after the FTS index is built replaces a row's text. Searching for
/// the old term must not return the stale row; searching for the new term must find it.
#[rstest]
#[tokio::test]
async fn test_fts_overlay_stale_drop_and_new_match(#[values(false, true)] stable_row_ids: bool) {
    let mut dataset = create_text_dataset(stable_row_ids).await;
    build_text_fts_index(&mut dataset).await;

    // fragment 0, row offset 1 (id=1): "apple banana" → "cherry mango"
    // field ID 1 is the `text` column.
    let dataset = commit_overlay(
        dataset,
        "text_overlay",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![Arc::new(StringArray::from(vec![Some("cherry mango")]))],
    )
    .await;

    // "apple" now matches only id=0 ("apple pie"); id=1's stale index entry must be dropped.
    assert_eq!(fts_ids_matching(&dataset, "apple").await, vec![0]);

    // "banana" matched id=1 and id=3 before; after overlay id=1's stale entry must be gone.
    assert_eq!(fts_ids_matching(&dataset, "banana").await, vec![3]);

    // "cherry" now matches id=1 (via flat path on stale fragment) and id=2 ("cherry cake").
    let cherry_ids = fts_ids_matching(&dataset, "cherry").await;
    assert!(
        cherry_ids.contains(&1),
        "id=1 overlay→cherry mango should be found: {cherry_ids:?}"
    );
    assert!(
        cherry_ids.contains(&2),
        "id=2 cherry cake should still be found: {cherry_ids:?}"
    );

    // "mango" now matches id=1 (overlay) and id=6 ("mango sorbet" in fragment 1).
    let mango_ids = fts_ids_matching(&dataset, "mango").await;
    assert!(
        mango_ids.contains(&1),
        "id=1 overlay→cherry mango should be found: {mango_ids:?}"
    );
    assert!(
        mango_ids.contains(&6),
        "id=6 mango sorbet should still be found: {mango_ids:?}"
    );
}

#[tokio::test]
async fn test_multimatch_shared_prefilter_preserves_field_overlay_masks() {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("text_a", DataType::Utf8, false),
        ArrowField::new("text_b", DataType::Utf8, false),
    ]));
    // Row 0 matches text_a, row 1 matches both fields before its overlay,
    // and row 2 is a negative control.
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2])),
            Arc::new(StringArray::from(vec!["apple", "apple", "none"])),
            Arc::new(StringArray::from(vec!["none", "apple", "none"])),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();
    for column in ["text_a", "text_b"] {
        dataset
            .create_index(
                &[column],
                IndexType::Inverted,
                None,
                &InvertedIndexParams::default(),
                true,
            )
            .await
            .unwrap();
    }
    // Only text_a is stale for row 1. text_b must retain its indexed match,
    // while text_a's stale posting is blocked and re-evaluated separately.
    let dataset = commit_overlay(
        dataset,
        "multimatch_text_a_overlay",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![Arc::new(StringArray::from(vec!["none"]))],
    )
    .await;
    let query: FtsQuery = MultiMatchQuery::try_new(
        "apple".to_owned(),
        vec!["text_a".to_owned(), "text_b".to_owned()],
    )
    .unwrap()
    .into();
    let mut scanner = dataset.scan();
    scanner
        .prefilter(true)
        .use_scalar_index(false)
        .full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap()
        .filter("id >= 0")
        .unwrap()
        .project(&["id"])
        .unwrap();
    let batch = scanner.try_into_batch().await.unwrap();
    let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
    ids.sort_unstable();
    assert_eq!(ids, vec![0, 1]);
}

/// A phrase query must drop stale indexed positions and re-evaluate the current
/// overlay value on the flat phrase path.
#[rstest]
#[tokio::test]
async fn test_fts_phrase_overlay_stale_drop(#[values(false, true)] stable_row_ids: bool) {
    let mut dataset = create_text_dataset(stable_row_ids).await;
    build_text_fts_index_with_positions(&mut dataset).await;

    // Before any overlay the phrase "apple banana" matches only id=1.
    assert_eq!(
        fts_phrase_ids_matching(&dataset, "apple banana").await,
        vec![1]
    );

    // Overlay id=1's text (field 1) so the phrase no longer applies to its current value.
    let dataset = commit_overlay(
        dataset,
        "phrase_overlay",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![Arc::new(StringArray::from(vec![Some("cherry mango")]))],
    )
    .await;

    // The stale inverted-index positions for "apple banana" on id=1 must not be returned.
    assert_eq!(
        fts_phrase_ids_matching(&dataset, "apple banana").await,
        Vec::<i32>::new()
    );
    assert_eq!(
        fts_phrase_ids_matching(&dataset, "cherry mango").await,
        vec![1]
    );
}

#[tokio::test]
async fn test_fts_empty_fragment_selection_is_empty() {
    let mut dataset = create_text_dataset(false).await;
    build_text_fts_index_with_positions(&mut dataset).await;

    let mut match_scan = dataset.scan();
    match_scan.with_fragments(Vec::new());
    match_scan
        .full_text_search(FullTextSearchQuery::new("apple".to_owned()))
        .unwrap();
    match_scan.project(&["id"]).unwrap();
    let match_plan = match_scan.explain_plan(false).await.unwrap();
    assert!(
        match_plan.contains("EmptyExec"),
        "explicit empty fragment selection should produce EmptyExec: {match_plan}"
    );
    assert_eq!(match_scan.try_into_batch().await.unwrap().num_rows(), 0);

    let mut phrase_scan = dataset.scan();
    phrase_scan.with_fragments(Vec::new());
    phrase_scan
        .full_text_search(FullTextSearchQuery::new_query(FtsQuery::Phrase(
            PhraseQuery::new("apple pie".to_owned()).with_column(Some("text".to_owned())),
        )))
        .unwrap();
    phrase_scan.project(&["id"]).unwrap();
    let phrase_plan = phrase_scan.explain_plan(false).await.unwrap();
    assert!(
        phrase_plan.contains("EmptyExec"),
        "explicit empty fragment selection should produce EmptyExec: {phrase_plan}"
    );
    assert_eq!(phrase_scan.try_into_batch().await.unwrap().num_rows(), 0);
}

#[rstest]
#[tokio::test]
async fn test_fts_combines_indexed_overlay_stale_and_unindexed_rows(
    #[values(false, true)] stable_row_ids: bool,
) {
    let mut dataset = create_text_dataset(stable_row_ids).await;
    build_text_fts_index_with_positions(&mut dataset).await;

    let batch =
        arrow_array::record_batch!(("id", Int32, [12]), ("text", Utf8, ["cherry mango"])).unwrap();
    let schema = batch.schema();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let dataset = Dataset::write(
        reader,
        Arc::new(dataset),
        Some(WriteParams {
            mode: crate::dataset::write::WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let dataset = commit_overlay(
        dataset,
        "fts_combined_flat_paths",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![Arc::new(StringArray::from(vec![Some("cherry mango")]))],
    )
    .await;

    assert_eq!(fts_ids_matching(&dataset, "mango").await, vec![1, 6, 12]);
    assert_eq!(
        fts_phrase_ids_matching(&dataset, "cherry mango").await,
        vec![1, 12]
    );
}

#[rstest]
#[case::match_query(|terms: &str| FullTextSearchQuery::new(terms.to_owned()))]
#[case::phrase(|terms: &str| FullTextSearchQuery::new_query(FtsQuery::Phrase(
    PhraseQuery::new(terms.to_owned()).with_column(Some("text".to_owned())),
)))]
#[case::combined_fields(|terms: &str| combined_fields_query(terms, &["text"]))]
#[tokio::test]
async fn test_fts_overlay_in_later_fragment_with_external_ids(
    #[case] query: fn(&str) -> FullTextSearchQuery,
    #[values(false, true)] fast_search: bool,
) {
    let mut dataset = create_text_dataset(true).await;
    build_text_fts_index_with_positions(&mut dataset).await;
    dataset.delete("id = 6").await.unwrap();
    // Row 7 is at offset 1 in fragment 1 even after the preceding deletion.
    // Its old text is "pear tart". Row 0 also has the new text but is masked out.
    let dataset = commit_overlay(
        dataset,
        "fts_later_fragment",
        1,
        &[1],
        OverlayCoverage::dense([1].into_iter().collect()),
        vec![Arc::new(StringArray::from(vec!["apple pie"]))],
    )
    .await;
    let search = async |terms: &str| {
        let mut scan = dataset.scan();
        scan.with_row_id_prefilter(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter([
            6, 7, 8,
        ])))
        .full_text_search(query(terms))
        .unwrap()
        .project(&["id"])
        .unwrap();
        if fast_search {
            scan.fast_search();
        }
        ids_from_batches(&[scan.try_into_batch().await.unwrap()])
    };
    assert!(search("mango sorbet").await.is_empty());
    assert!(search("pear tart").await.is_empty());
    assert_eq!(search("lemon curd").await, vec![8]);
    let expected = if fast_search { vec![] } else { vec![7] };
    assert_eq!(search("apple pie").await, expected);
}

#[rstest]
#[tokio::test]
async fn test_fts_overlay_row_level_masking_under_fast_search(
    #[values(false, true)] stable_row_ids: bool,
) {
    let mut dataset = create_text_dataset(stable_row_ids).await;
    build_text_fts_index_with_positions(&mut dataset).await;

    let dataset = commit_overlay(
        dataset,
        "fts_row_level_fast_search",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![Arc::new(StringArray::from(vec![Some("cherry mango")]))],
    )
    .await;

    let mut match_scan = dataset.scan();
    match_scan
        .full_text_search(FullTextSearchQuery::new("apple".to_owned()))
        .unwrap();
    match_scan.project(&["id"]).unwrap();
    match_scan.fast_search();
    let match_result = match_scan.try_into_batch().await.unwrap();
    assert_eq!(
        ids_from_batches(std::slice::from_ref(&match_result)),
        vec![0]
    );

    let mut indexed_phrase_scan = dataset.scan();
    indexed_phrase_scan
        .full_text_search(FullTextSearchQuery::new_query(FtsQuery::Phrase(
            PhraseQuery::new("apple pie".to_owned()).with_column(Some("text".to_owned())),
        )))
        .unwrap();
    indexed_phrase_scan.project(&["id"]).unwrap();
    indexed_phrase_scan.fast_search();
    let indexed_phrase_result = indexed_phrase_scan.try_into_batch().await.unwrap();
    assert_eq!(
        ids_from_batches(std::slice::from_ref(&indexed_phrase_result)),
        vec![0]
    );

    let mut new_phrase_scan = dataset.scan();
    new_phrase_scan
        .full_text_search(FullTextSearchQuery::new_query(FtsQuery::Phrase(
            PhraseQuery::new("cherry mango".to_owned()).with_column(Some("text".to_owned())),
        )))
        .unwrap();
    new_phrase_scan.project(&["id"]).unwrap();
    new_phrase_scan.fast_search();
    assert_eq!(
        new_phrase_scan.try_into_batch().await.unwrap().num_rows(),
        0
    );

    let match_query = |terms: &str| {
        MatchQuery::new(terms.to_owned())
            .with_column(Some("text".to_owned()))
            .into()
    };
    let compound_query: FtsQuery = BooleanQuery::new([
        (Occur::Must, match_query("apple")),
        (Occur::Should, match_query("pie")),
    ])
    .into();
    let mut compound_scan = dataset.scan();
    compound_scan
        .full_text_search(FullTextSearchQuery::new_query(compound_query))
        .unwrap();
    compound_scan.project(&["id"]).unwrap();
    compound_scan.fast_search();
    compound_scan.limit(Some(10), None).unwrap();
    let compound_plan = compound_scan.explain_plan(false).await.unwrap();
    assert!(
        !compound_plan.contains("CompoundFtsScorer"),
        "overlay-stale rows must keep compound fast search on the masked fallback:\n{compound_plan}"
    );
    let compound_result = compound_scan.try_into_batch().await.unwrap();
    assert_eq!(
        ids_from_batches(std::slice::from_ref(&compound_result)),
        vec![0]
    );
}

#[rstest]
#[tokio::test]
async fn test_fts_overlay_flat_path_takes_only_stale_rows(
    #[values(false, true)] stable_row_ids: bool,
) {
    let mut dataset = create_text_dataset(stable_row_ids).await;
    build_text_fts_index(&mut dataset).await;

    let dataset = commit_overlay(
        dataset,
        "fts_targeted_take",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![Arc::new(StringArray::from(vec![Some("cherry mango")]))],
    )
    .await;

    let mut scan = dataset.scan();
    scan.full_text_search(FullTextSearchQuery::new("cherry".to_owned()))
        .unwrap();
    scan.project(&["id"]).unwrap();
    let plan = scan.create_plan().await.unwrap();

    let mut nodes = vec![plan];
    let mut flat_path_uses_targeted_take = false;
    while let Some(node) = nodes.pop() {
        if node.downcast_ref::<FlatMatchQueryExec>().is_some() {
            let mut flat_nodes = node.children().into_iter().cloned().collect::<Vec<_>>();
            while let Some(flat_node) = flat_nodes.pop() {
                if flat_node
                    .downcast_ref::<FilteredReadExec>()
                    .is_some_and(|read| read.index_input().is_some())
                {
                    flat_path_uses_targeted_take = true;
                    break;
                }
                flat_nodes.extend(flat_node.children().into_iter().cloned());
            }
        }
        nodes.extend(node.children().into_iter().cloned());
    }

    assert!(
        flat_path_uses_targeted_take,
        "overlay-stale FTS rows must be re-evaluated through a targeted take"
    );
}

#[tokio::test]
async fn test_fts_phrase_searches_unindexed_fragments_unless_fast_search() {
    let mut dataset = create_text_dataset(false).await;
    build_text_fts_index_with_positions(&mut dataset).await;

    let batch = arrow_array::record_batch!(
        ("id", Int32, [12, 13, 14]),
        (
            "text",
            Utf8,
            [
                "kiwi berry",
                "kiwi berry filling",
                "kiwi berry filling filling"
            ]
        )
    )
    .unwrap();
    let schema = batch.schema();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let dataset = Dataset::write(
        reader,
        Arc::new(dataset),
        Some(WriteParams {
            mode: crate::dataset::write::WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let query = FullTextSearchQuery::new_query(FtsQuery::Phrase(
        PhraseQuery::new("kiwi berry".to_owned()).with_column(Some("text".to_owned())),
    ));
    assert_eq!(fts_ids(&dataset, query.clone()).await, vec![12, 13, 14]);

    let mut limited_scan = dataset.scan();
    limited_scan.with_fragments(vec![dataset.fragments().last().unwrap().clone()]);
    limited_scan
        .full_text_search(query.clone().limit(Some(1)))
        .unwrap();
    limited_scan.project(&["id"]).unwrap();
    let limited_result = limited_scan.try_into_batch().await.unwrap();
    assert_eq!(
        ids_from_batches(std::slice::from_ref(&limited_result)),
        vec![12]
    );

    let mut filtered_scan = dataset.scan();
    filtered_scan.full_text_search(query.clone()).unwrap();
    filtered_scan.project(&["id"]).unwrap();
    filtered_scan.filter("id < 12").unwrap();
    assert_eq!(filtered_scan.try_into_batch().await.unwrap().num_rows(), 0);

    let mut fast_scan = dataset.scan();
    fast_scan.full_text_search(query).unwrap();
    fast_scan.project(&["id"]).unwrap();
    fast_scan.fast_search();
    assert_eq!(fast_scan.try_into_batch().await.unwrap().num_rows(), 0);
}

#[tokio::test]
async fn test_fts_phrase_stale_rows_honor_query_limit() {
    let mut dataset = create_text_dataset(false).await;
    build_text_fts_index_with_positions(&mut dataset).await;

    let dataset = commit_overlay(
        dataset,
        "phrase_limit_overlay",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![Arc::new(StringArray::from(vec![Some(
            "apple banana filling filling",
        )]))],
    )
    .await;

    let query = FullTextSearchQuery::new_query(FtsQuery::Phrase(
        PhraseQuery::new("apple".to_owned()).with_column(Some("text".to_owned())),
    ))
    .limit(Some(1));
    let mut scan = dataset.scan();
    scan.with_fragments(vec![dataset.fragments()[0].clone()]);
    scan.full_text_search(query).unwrap();
    scan.project(&["id"]).unwrap();

    let result = scan.try_into_batch().await.unwrap();
    assert_eq!(ids_from_batches(std::slice::from_ref(&result)), vec![0]);
}

/// Overlay routing must select FTS segments by both field and document
/// granularity when Row and ListElement indexes coexist.
#[tokio::test]
async fn test_list_element_fts_overlay_uses_exact_index_and_flat_fallback() {
    let ids = Arc::new(Int32Array::from_iter_values(0..4)) as ArrayRef;
    let tags = string_lists(&[
        &["old phrase", "keep"],
        &["other"],
        &["new phrase"],
        &["unrelated"],
    ]);
    let batch = RecordBatch::try_from_iter(vec![("id", ids), ("tags", tags)]).unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    dataset
        .create_index(
            &["tags"],
            IndexType::Inverted,
            Some("tag_elements".into()),
            &InvertedIndexParams::default()
                .with_position(true)
                .document_granularity(DocumentGranularity::ListElement),
            true,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["tags"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default().with_position(true),
            true,
        )
        .await
        .unwrap();

    let mut dataset = commit_overlay(
        dataset,
        "list_element_text_overlay",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([0])),
        vec![string_lists(&[&["new phrase", "keep"]])],
    )
    .await;

    let list_element_match = |terms: &str| {
        FullTextSearchQuery::new_query(FtsQuery::Match(
            MatchQuery::new(terms.to_owned())
                .with_column(Some("tags".to_owned()))
                .with_document_granularity(DocumentGranularity::ListElement),
        ))
    };
    let list_element_phrase = |terms: &str| {
        FullTextSearchQuery::new_query(FtsQuery::Phrase(
            PhraseQuery::new(terms.to_owned())
                .with_column(Some("tags".to_owned()))
                .with_document_granularity(DocumentGranularity::ListElement),
        ))
    };

    assert_eq!(
        fts_ids(&dataset, list_element_match("old")).await,
        Vec::<i32>::new()
    );
    assert_eq!(
        fts_ids(&dataset, list_element_match("new")).await,
        vec![0, 2]
    );
    assert_eq!(
        fts_ids(&dataset, list_element_phrase("new phrase")).await,
        vec![0, 2]
    );
    // Each old element shares its parent's row ID. Refresh all documents
    // for that row, preserving the element coordinates used by phrase search.
    let sources = dataset.load_indices_by_name("tag_elements").await.unwrap();
    let merged = dataset
        .merge_existing_index_segments(sources)
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments("tag_elements", "tags", vec![merged])
        .await
        .unwrap();
    assert_eq!(
        fast_fts_ids(&dataset, list_element_phrase("new phrase")).await,
        vec![0, 2]
    );
    assert!(
        fast_fts_ids(&dataset, list_element_match("old"))
            .await
            .is_empty()
    );
}

#[rstest]
#[case::null(0)]
#[case::empty(1)]
#[case::null_elements(2)]
#[tokio::test]
async fn test_list_element_overlay_null_collections(#[case] replacement: u8) {
    let mut tags = ListBuilder::new(StringBuilder::new());
    tags.values().append_value("old phrase");
    tags.append(true);
    tags.append(false);
    tags.append(true);
    tags.values().append_null();
    tags.append(true);
    tags.values().append_value("new phrase");
    tags.values().append_value("new phrase");
    tags.append(true);
    tags.values().append_value("other");
    tags.append(true);
    let batch = RecordBatch::try_from_iter(vec![
        ("id", i32_array((0..6).map(Some))),
        ("tags", Arc::new(tags.finish()) as ArrayRef),
    ])
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["tags"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default()
                .with_position(true)
                .document_granularity(DocumentGranularity::ListElement),
            true,
        )
        .await
        .unwrap();
    let mut tags = ListBuilder::new(StringBuilder::new());
    if replacement == 2 {
        tags.values().append_null();
    }
    tags.append(replacement != 0);
    let mut dataset = commit_overlay(
        dataset,
        "null_list",
        0,
        &[1],
        OverlayCoverage::dense([0].into_iter().collect()),
        vec![Arc::new(tags.finish())],
    )
    .await;
    let query = |term: &str| {
        FullTextSearchQuery::new_query(FtsQuery::Match(
            MatchQuery::new(term.to_owned())
                .with_column(Some("tags".into()))
                .with_document_granularity(DocumentGranularity::ListElement),
        ))
    };
    assert_eq!(fts_ids(&dataset, query("old")).await, Vec::<i32>::new());
    assert_eq!(fts_ids(&dataset, query("new")).await, vec![4, 4]);
    let phrase = FullTextSearchQuery::new_query(FtsQuery::Phrase(
        PhraseQuery::new("new phrase".into())
            .with_column(Some("tags".into()))
            .with_document_granularity(DocumentGranularity::ListElement),
    ));
    assert_eq!(fts_ids(&dataset, phrase).await, vec![4, 4]);
    dataset.delete("id = 4 OR id = 0").await.unwrap();
    assert_eq!(fts_ids(&dataset, query("new")).await, Vec::<i32>::new());
    assert_eq!(fts_ids(&dataset, query("old")).await, Vec::<i32>::new());
}

/// An overlay on a non-FTS field must not exclude the fragment from phrase search.
#[tokio::test]
async fn test_fts_phrase_overlay_unrelated_field_not_excluded() {
    let mut dataset = create_text_dataset(false).await;
    build_text_fts_index_with_positions(&mut dataset).await;

    // Overlay field 0 (`id`), not the FTS-indexed `text` column: phrase coverage is untouched.
    let dataset = commit_overlay(
        dataset,
        "id_overlay",
        0,
        &[0],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![i32_array([Some(777)])],
    )
    .await;

    assert_eq!(
        fts_phrase_ids_matching(&dataset, "apple banana").await,
        vec![777]
    );
}

/// An overlay on a field the FTS index does NOT cover must not exclude anything.
#[tokio::test]
async fn test_fts_overlay_unrelated_field_not_excluded() {
    let mut dataset = create_text_dataset(false).await;
    build_text_fts_index(&mut dataset).await;

    // Overlay field 0 (id) — not covered by the FTS index on `text`.
    let dataset = commit_overlay(
        dataset,
        "id_overlay_for_fts",
        0,
        &[0],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![i32_array([Some(999)])],
    )
    .await;

    // FTS coverage must be unchanged — both rows containing "apple" are still returned.
    // The `id` overlay changes row offset 1's id from 1 to 999, so the projected id column
    // reflects the overlay even though the FTS index correctly returned that row.
    assert_eq!(fts_ids_matching(&dataset, "apple").await, vec![0, 999]);
    assert_eq!(fts_ids_matching(&dataset, "banana").await, vec![3, 999]);
}

fn combined_fields_query(terms: &str, columns: &[&str]) -> FullTextSearchQuery {
    use lance_index::scalar::inverted::query::{CombinedFieldsQuery, FtsQuery};

    FullTextSearchQuery::new_query(FtsQuery::CombinedFields(
        CombinedFieldsQuery::try_new(
            terms.to_owned(),
            columns.iter().map(|column| column.to_string()).collect(),
        )
        .unwrap(),
    ))
}

/// Optional settings for a `combined_fields` query in these tests.
#[derive(Default)]
struct CombinedScan<'a> {
    /// Applied as a prefilter.
    filter: Option<&'a str>,
    fragment_ids: Option<&'a [u32]>,
    limit: Option<i64>,
    fast_search: bool,
    row_mask: Option<RowAddrMask>,
}

/// `(id, score)` of every cross-field (BM25F) `combined_fields` hit, in score
/// order. Scores are bit patterns, so a corpus that shifted by one document shows
/// up instead of passing a tolerance.
async fn fts_combined_hits(
    dataset: &Dataset,
    terms: &str,
    columns: &[&str],
    scan: CombinedScan<'_>,
) -> Vec<(i32, u32)> {
    let mut scanner = dataset.scan();
    if let Some(fragment_ids) = scan.fragment_ids {
        scanner.with_fragments(
            dataset
                .fragments()
                .iter()
                .filter(|fragment| fragment_ids.contains(&(fragment.id as u32)))
                .cloned()
                .collect(),
        );
    }
    if let Some(filter) = scan.filter {
        scanner.prefilter(true).filter(filter).unwrap();
    }
    if scan.fast_search {
        scanner.fast_search();
    }
    if let Some(mask) = scan.row_mask {
        scanner.with_row_id_prefilter(mask);
    }
    scanner
        .full_text_search(combined_fields_query(terms, columns).limit(scan.limit))
        .unwrap()
        .project(&["id"])
        .unwrap();
    let batch = scanner.try_into_batch().await.unwrap();
    let ids = batch["id"].as_primitive::<Int32Type>();
    let scores = batch["_score"].as_primitive::<Float32Type>();
    (0..batch.num_rows())
        .map(|i| (ids.value(i), scores.value(i).to_bits()))
        .collect()
}

/// Sorted ids of [`fts_combined_hits`].
async fn fts_combined_ids(
    dataset: &Dataset,
    terms: &str,
    columns: &[&str],
    scan: CombinedScan<'_>,
) -> Vec<i32> {
    let mut ids: Vec<i32> = fts_combined_hits(dataset, terms, columns, scan)
        .await
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    ids.sort_unstable();
    ids
}

/// Sorted `id` values a single-column `MatchQuery` returns. This is the reference
/// answer `combined_fields` must agree with: an `Or` combined-fields query matches
/// a document when a query term appears in at least one target column, so the
/// combined result is the union of the per-column match results.
async fn fts_match_ids(dataset: &Dataset, term: &str, column: &str) -> Vec<i32> {
    use lance_index::scalar::inverted::query::{FtsQuery, MatchQuery};

    let query = FullTextSearchQuery::new_query(FtsQuery::Match(
        MatchQuery::new(term.to_owned()).with_column(Some(column.to_owned())),
    ));
    fts_ids(dataset, query).await
}

/// Union of the per-column `MatchQuery` results for `term`, sorted.
async fn fts_match_union_ids(dataset: &Dataset, term: &str, columns: &[&str]) -> Vec<i32> {
    let mut ids = Vec::new();
    for column in columns {
        ids.extend(fts_match_ids(dataset, term, column).await);
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// Build an FTS index on `column` as one segment per fragment, the multi-segment
/// counterpart of the whole-index single segment `build_text_fts_index` produces.
/// An overlay-stale row is blocked from the indexed scan either way, so both
/// layouts run the indexed and the flat side; only the number of segments the
/// indexed side opens differs.
async fn build_per_fragment_fts_index(dataset: &mut Dataset, column: &str) {
    let params = InvertedIndexParams::default();
    let name = format!("{column}_fts");
    let fragment_ids = dataset
        .get_fragments()
        .into_iter()
        .map(|fragment| fragment.id() as u32)
        .collect::<Vec<_>>();
    let mut segments = Vec::with_capacity(fragment_ids.len());
    for fragment_id in fragment_ids {
        segments.push(
            CreateIndexBuilder::new(dataset, &[column], IndexType::Inverted, &params)
                .name(name.clone())
                .fragments(vec![fragment_id])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments(&name, column, segments)
        .await
        .unwrap();
}

/// `combined_fields` must honour the same data-overlay contract as `match`: an
/// overlay-stale row is dropped from the indexed scan and re-evaluated on the flat
/// path. Without that the indexed scan answers from the pre-overlay index, so it
/// both returns stale hits and misses new matches.
///
/// Parametrized over the segment layout: one segment for the whole index, and one
/// segment per fragment.
#[rstest]
#[tokio::test]
async fn test_fts_combined_fields_overlay_agrees_with_match(
    #[values(false, true)] per_fragment_segments: bool,
) {
    let mut dataset = create_text_dataset(false).await;
    if per_fragment_segments {
        build_per_fragment_fts_index(&mut dataset, "text").await;
    } else {
        build_text_fts_index(&mut dataset).await;
    }

    // fragment 0, row offset 1 (id=1): "apple banana" → "cherry mango".
    // Field ID 1 is the `text` column.
    let dataset = commit_overlay(
        dataset,
        "combined_text_overlay",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![Arc::new(StringArray::from(vec![Some("cherry mango")]))],
    )
    .await;

    // Both directions: "apple"/"banana" must lose the stale id=1 hit, and
    // "cherry"/"mango" must gain it.
    for (term, expected) in [
        ("apple", vec![0]),
        ("banana", vec![3]),
        ("cherry", vec![1, 2]),
        ("mango", vec![1, 6]),
    ] {
        let combined = fts_combined_ids(&dataset, term, &["text"], CombinedScan::default()).await;
        assert_eq!(
            combined,
            fts_match_ids(&dataset, term, "text").await,
            "combined_fields disagrees with match for '{term}'"
        );
        assert_eq!(combined, expected, "wrong rows for '{term}'");
    }
}

/// The overlay term must be findable even when no indexed posting list holds it.
///
/// Taking the column's `docFreq_f` from the pre-overlay index alone leaves a term the
/// overlay introduced at `docFreq' == 0`, so `query_weight` is `0.0`, the row scores
/// zero and the flat scan drops it.
#[tokio::test]
async fn test_fts_combined_fields_overlay_new_term_absent_from_index_stats() {
    let mut dataset = create_text_dataset(false).await;
    build_text_fts_index(&mut dataset).await;

    // fragment 0, row offset 1 (id=1): "apple banana" → "quasarunique", a term that
    // occurs in no other row and so in no indexed posting list.
    let dataset = commit_overlay(
        dataset,
        "combined_unique_text_overlay",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![Arc::new(StringArray::from(vec![Some("quasarunique")]))],
    )
    .await;

    assert_eq!(
        fts_match_ids(&dataset, "quasarunique", "text").await,
        vec![1]
    );
    assert_eq!(
        fts_combined_ids(&dataset, "quasarunique", &["text"], CombinedScan::default()).await,
        vec![1]
    );
}

/// Text dataset with an `id` column holding the row offset plus one `Utf8` column per
/// entry of `columns`, laid out `rows_per_file` rows to a fragment. `id` is field 0 and
/// the text columns take the following field IDs in order.
async fn create_text_dataset_with(columns: &[(&str, &[&str])], rows_per_file: usize) -> Dataset {
    let num_rows = columns[0].1.len() as i32;
    let mut fields = vec![ArrowField::new("id", DataType::Int32, true)];
    let mut arrays: Vec<ArrayRef> = vec![Arc::new(Int32Array::from_iter_values(0..num_rows))];
    for (name, values) in columns {
        fields.push(ArrowField::new(*name, DataType::Utf8, true));
        arrays.push(Arc::new(StringArray::from(values.to_vec())));
    }
    let schema = Arc::new(ArrowSchema::new(fields));
    let batch = RecordBatch::try_new(schema.clone(), arrays).unwrap();
    let write_params = WriteParams {
        max_rows_per_file: rows_per_file,
        ..Default::default()
    };
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
    Dataset::write(reader, "memory://", Some(write_params))
        .await
        .unwrap()
}

#[rstest]
#[case::allow(false)]
#[case::block(true)]
#[tokio::test]
async fn test_fts_combined_fields_overlay_preserves_external_mask_corpus(
    #[case] is_block: bool,
    #[values(1, 4)] overwritten_row: u32,
    #[values(false, true)] has_append: bool,
) {
    let texts = ["alpha", "beta", "alpha", "alpha", "alpha", "alpha"];
    let mut dataset = create_text_dataset_with(&[("text", &texts)], 3).await;
    build_text_fts_index(&mut dataset).await;
    if has_append {
        let batch =
            arrow_array::record_batch!(("id", Int32, [6]), ("text", Utf8, ["beta"])).unwrap();
        dataset
            .append(
                RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                None,
            )
            .await
            .unwrap();
    }
    let source = dataset.scan().with_row_id().try_into_batch().await.unwrap();
    let ids = source["id"].as_primitive::<Int32Type>();
    let row_ids = source["_rowid"].as_primitive::<UInt64Type>();
    let selected: RowAddrTreeMap = (0..source.num_rows())
        .filter(|row| ([0, 1, 6].contains(&ids.value(*row))) != is_block)
        .map(|row| row_ids.value(row))
        .collect();
    let mask = if is_block {
        RowAddrMask::from_block(selected)
    } else {
        RowAddrMask::from_allowed(selected)
    };
    let before = fts_combined_hits(
        &dataset,
        "alpha beta",
        &["text"],
        CombinedScan {
            row_mask: Some(mask.clone()),
            ..Default::default()
        },
    )
    .await;
    let value = if overwritten_row == 1 {
        "beta"
    } else {
        "alpha"
    };
    let dataset = commit_overlay(
        dataset,
        "masked_corpus",
        u64::from(overwritten_row / 3),
        &[1],
        OverlayCoverage::dense([overwritten_row % 3].into_iter().collect()),
        vec![Arc::new(StringArray::from(vec![value]))],
    )
    .await;
    let unmasked =
        fts_combined_hits(&dataset, "alpha beta", &["text"], CombinedScan::default()).await;
    let expected: Vec<_> = unmasked
        .into_iter()
        .filter(|(id, _)| [0, 1, 6].contains(id))
        .collect();
    let after = fts_combined_hits(
        &dataset,
        "alpha beta",
        &["text"],
        CombinedScan {
            row_mask: Some(mask),
            ..Default::default()
        },
    )
    .await;
    assert_eq!(after, expected);
    assert_eq!(
        after, before,
        "same-value overlays must preserve every score"
    );
}

/// A same-value overlay must not move top-k: it leaves every searchable value alone, so
/// the corpus the ranking is measured against must not change either.
///
/// The prefilter prunes the flat scan, so statistics folded from that scan describe the
/// filtered subset, while the indexed plan an overlay-free dataset takes uses the whole index.
/// Globally `beta` is the rare term, so id 1 wins; the overlay rewrites a row the filter
/// excludes.
///
/// - `tie`: over the filtered pair the two terms have equal `docFreq`, so the scores tie,
///   which is enough to lose id 1.
/// - `strict`: over ids 0..2, `df(alpha) = 1` against `df(beta) = 2` puts id 0 ahead by
///   roughly 2x, so the ranking flips on a strict inequality rather than on tie order.
///   Id 2 carries filler tokens purely to lengthen it, so it never ties with id 1.
#[rstest]
#[case::tie("alpha", "id < 2", 2)]
#[case::strict("beta gamma delta", "id < 3", 5)]
#[tokio::test]
async fn test_fts_combined_fields_overlay_preserves_prefilter_corpus(
    #[case] third_text: &str,
    #[case] filter: &str,
    #[case] overwritten_row: u32,
) {
    let mut texts = vec!["alpha"; 12];
    texts[1] = "beta";
    texts[2] = third_text;
    let mut dataset = create_text_dataset_with(&[("text", &texts)], 12).await;
    build_text_fts_index(&mut dataset).await;
    let scan = || CombinedScan {
        filter: Some(filter),
        limit: Some(1),
        ..Default::default()
    };
    assert_eq!(
        fts_combined_ids(&dataset, "alpha beta", &["text"], scan()).await,
        vec![1]
    );

    let dataset = commit_overlay(
        dataset,
        "combined_prefilter_same_value_overlay",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([overwritten_row])),
        vec![Arc::new(StringArray::from(vec![Some("alpha")]))],
    )
    .await;
    assert_eq!(
        fts_combined_ids(&dataset, "alpha beta", &["text"], scan()).await,
        vec![1]
    );
}

/// A same-value overlay must not change any score of a filtered query whose flat
/// side also reads an appended fragment.
///
/// The flat scan counts the appended rows the filter excludes whether or not an
/// overlay exists. If the filter were pushed into the scan until an overlay
/// appeared, the overlay would add the excluded `alpha` row (id 4) to the corpus
/// and move every score.
#[tokio::test]
async fn test_fts_combined_fields_overlay_preserves_filtered_appended_scores() {
    let mut dataset = create_text_dataset_with(&[("text", &["alpha", "beta", "gamma"])], 3).await;
    build_text_fts_index(&mut dataset).await;
    let batch = arrow_array::record_batch!(
        ("id", Int32, [3, 4, 5, 6]),
        ("text", Utf8, ["alpha", "alpha", "beta", "alpha"])
    )
    .unwrap();
    let schema = batch.schema();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let dataset = Dataset::write(
        reader,
        Arc::new(dataset),
        Some(WriteParams {
            mode: crate::dataset::write::WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let scan = || CombinedScan {
        filter: Some("id != 4"),
        ..Default::default()
    };
    let before = fts_combined_hits(&dataset, "alpha beta", &["text"], scan()).await;
    let mut before_ids = before.iter().map(|(id, _)| *id).collect::<Vec<_>>();
    before_ids.sort_unstable();
    assert_eq!(before_ids, vec![0, 1, 3, 5, 6]);

    // Row 2 rewritten with the value it already holds.
    let dataset = commit_overlay(
        dataset,
        "combined_filtered_appended_same_value_overlay",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([2])),
        vec![Arc::new(StringArray::from(vec![Some("gamma")]))],
    )
    .await;
    assert_eq!(
        fts_combined_hits(&dataset, "alpha beta", &["text"], scan()).await,
        before
    );
}

/// Fragment selection must restrict which rows are returned, not which corpus they
/// are scored against. A same-value overlay inside the selection leaves every
/// searchable value alone, so top-k must not move.
#[tokio::test]
async fn test_fts_combined_fields_overlay_preserves_fragment_corpus() {
    // Fragment 0 holds the only `beta` rows; the nine `alpha` rows behind it are what
    // make `beta` the rare term, and they are outside the selection.
    let texts: &[&str] = &[
        "alpha",
        "beta",
        "beta gamma delta",
        "alpha",
        "alpha",
        "alpha",
        "alpha",
        "alpha",
        "alpha",
        "alpha",
        "alpha",
        "alpha",
    ];
    let mut dataset = create_text_dataset_with(&[("text", texts)], 3).await;
    build_text_fts_index(&mut dataset).await;

    assert_eq!(
        fts_combined_ids(
            &dataset,
            "alpha beta",
            &["text"],
            CombinedScan {
                fragment_ids: Some(&[0]),
                limit: Some(1),
                ..Default::default()
            },
        )
        .await,
        vec![1]
    );

    // Row offset 2 rewritten with the value it already holds.
    let dataset = commit_overlay(
        dataset,
        "combined_fragment_same_value_overlay",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([2])),
        vec![Arc::new(StringArray::from(vec![Some("beta gamma delta")]))],
    )
    .await;
    assert_eq!(
        fts_combined_ids(
            &dataset,
            "alpha beta",
            &["text"],
            CombinedScan {
                fragment_ids: Some(&[0]),
                limit: Some(1),
                ..Default::default()
            },
        )
        .await,
        vec![1]
    );
}

/// An overlay that rewrites rows with the values they already hold has to leave
/// every score alone, not just the order.
///
/// The index counts a stale row's old value and the flat scan folds in its current
/// one, so the row is counted twice unless the old value is subtracted. Here that
/// makes `alpha` look commoner than `beta` and flips the ranking. Ids alone would
/// not catch it, because the same rows come back either way.
///
/// `multi_block` spreads the stale rows over several posting blocks of each term,
/// including the first and the tail, so the subtraction has to find each one in
/// the block that holds it.
#[rstest]
#[case::single_block(2, 3, &[0, 1])]
#[case::multi_block(300, 400, &[0, 130, 299, 300, 520, 699])]
#[tokio::test]
async fn test_fts_combined_fields_overlay_preserves_every_score(
    #[case] num_alpha: usize,
    #[case] num_beta: usize,
    #[case] stale_rows: &[u32],
) {
    let mut texts = vec!["alpha"; num_alpha];
    texts.extend(vec!["beta"; num_beta]);
    let mut dataset = create_text_dataset_with(&[("text", &texts)], texts.len()).await;
    build_text_fts_index(&mut dataset).await;
    let before =
        fts_combined_hits(&dataset, "alpha beta", &["text"], CombinedScan::default()).await;
    // `alpha` is the rarer term, so its rows lead.
    assert_eq!(before.len(), texts.len());
    assert!(
        before[..num_alpha]
            .iter()
            .all(|(id, _)| (*id as usize) < num_alpha)
    );

    let dataset = commit_overlay(
        dataset,
        "combined_same_value_overlay_scores",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter(stale_rows.iter().copied())),
        vec![Arc::new(StringArray::from(
            stale_rows
                .iter()
                .map(|row| Some(texts[*row as usize]))
                .collect::<Vec<_>>(),
        ))],
    )
    .await;

    assert_eq!(
        fts_combined_hits(&dataset, "alpha beta", &["text"], CombinedScan::default()).await,
        before
    );
}

/// An overlay must cost only the rows it touched: the flat side takes the stale
/// row by address, and the rest of its fragment stays on the indexed side.
///
/// The overlay sits in fragment 1, where row ids and row addresses differ under
/// stable row ids, so both the indexed side's block and the flat side's take have
/// to land in the right id domain.
#[rstest]
#[tokio::test]
async fn test_fts_combined_fields_overlay_routes_only_stale_rows(
    #[values(false, true)] stable_row_ids: bool,
) {
    let mut dataset = create_text_dataset(stable_row_ids).await;
    build_text_fts_index(&mut dataset).await;
    // Fragment 1, row offset 1 (id=7): "pear tart" → "mango tart".
    let dataset = commit_overlay(
        dataset,
        "combined_row_level_overlay",
        1,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![Arc::new(StringArray::from(vec![Some("mango tart")]))],
    )
    .await;

    for (term, expected) in [
        ("pear", vec![]),
        ("mango", vec![6, 7]),
        ("tart", vec![7]),
        // An untouched row of the stale fragment, answered by the indexed side.
        ("lemon", vec![8]),
    ] {
        let combined = fts_combined_ids(&dataset, term, &["text"], CombinedScan::default()).await;
        assert_eq!(
            combined,
            fts_match_ids(&dataset, term, "text").await,
            "combined_fields disagrees with match for '{term}'"
        );
        assert_eq!(combined, expected, "wrong rows for '{term}'");
    }

    let mut scan = dataset.scan();
    scan.project(&["id"])
        .unwrap()
        .full_text_search(combined_fields_query("mango", &["text"]))
        .unwrap();
    let plan = scan.analyze_plan().await.unwrap();
    // The corpus owner rebuilds its children for each execution and reports
    // their runtime I/O metrics; the displayed children are plan templates.
    let corpus = plan
        .lines()
        .find(|line| line.trim_start().starts_with("CombinedFieldsCorpus,"))
        .unwrap_or_else(|| panic!("no combined-fields corpus in the plan:\n{plan}"));
    assert!(
        corpus.contains("rows_scanned=1,"),
        "the flat side must read only the stale row:\n{plan}"
    );
}

/// An overlay must not cost the flat scan the rows only it can return.
///
/// The flat scan is read unfiltered and its emitted rows are picked by a
/// prefilter instead, so that the filter cannot move the corpus (see
/// `test_fts_combined_fields_overlay_preserves_filtered_appended_scores`). That
/// prefilter has to span the fragments the flat scan reads. The indexed
/// child's own prefilter does not: it is built over the fragments the target
/// columns' indexes cover, so it names no row in an appended fragment, and an
/// allow-list can only be narrowed afterwards, never widened.
#[tokio::test]
async fn test_fts_combined_fields_overlay_keeps_unindexed_selected_match() {
    let mut dataset = create_text_dataset(false).await;
    build_text_fts_index(&mut dataset).await;

    // `mango` now sits both in indexed fragment 1 (id 6) and in an appended
    // fragment no index covers, so the two sides of the union are told apart.
    let batch = arrow_array::record_batch!(("id", Int32, [12]), ("text", Utf8, ["mango"])).unwrap();
    let schema = batch.schema();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let dataset = Dataset::write(
        reader,
        Arc::new(dataset),
        Some(WriteParams {
            mode: crate::dataset::write::WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let appended_fragment_id = dataset.fragments().last().unwrap().id as u32;
    // A fragment selection is what makes the prefilter fragment-scoped in the first
    // place; with no filter and no selection it allows every row.
    let selected_fragments = [0, appended_fragment_id];

    assert_eq!(
        fts_combined_ids(
            &dataset,
            "mango",
            &["text"],
            CombinedScan {
                fragment_ids: Some(&selected_fragments),
                limit: Some(10),
                ..Default::default()
            },
        )
        .await,
        vec![12],
        "precondition: the appended match is returned before any overlay exists"
    );

    // Fragment 0 holds no `mango`, so this overlay changes no answer. All it does is
    // move fragment 0 from the indexed side onto the flat side.
    let dataset = commit_overlay(
        dataset,
        "combined_unindexed_selected_match_overlay",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([0])),
        vec![Arc::new(StringArray::from(vec![Some("apple pie")]))],
    )
    .await;

    assert_eq!(
        fts_combined_ids(&dataset, "mango", &["text"], CombinedScan::default()).await,
        vec![6, 12],
        "unselected control: both matches are still reachable"
    );
    assert_eq!(
        fts_combined_ids(
            &dataset,
            "mango",
            &["text"],
            CombinedScan {
                fragment_ids: Some(&selected_fragments),
                limit: Some(10),
                ..Default::default()
            },
        )
        .await,
        vec![12],
        "the overlay dropped a match from a selected unindexed fragment"
    );
}

/// Two-fragment dataset with two indexable text columns: `id`, `title`, `body`.
/// Field IDs are 0 (`id`), 1 (`title`), 2 (`body`).
async fn create_two_column_text_dataset() -> Dataset {
    let titles: &[&str] = &[
        "apple pie",
        "apple banana", // row 1, fragment 0, overlaid in tests
        "cherry cake",
        "banana split",
        "orange juice",
        "grape vine",
        "mango sorbet", // fragment 1 starts here
        "pear tart",
        "lemon curd",
        "peach cobbler",
        "plum pudding",
        "fig newton",
    ];
    // `dessert` spans both fragments, and `fruit` sits on the overlaid row plus a
    // row in the other fragment, so a body term exercises the flat and the indexed
    // side of the union at once.
    let bodies: &[&str] = &[
        "sweet dessert",
        "yellow fruit",
        "red dessert",
        "frozen treat",
        "citrus drink",
        "purple cluster",
        "tropical ice",
        "green fruit",
        "sour spread",
        "warm bake",
        "dark dessert",
        "dry biscuit",
    ];
    create_text_dataset_with(&[("title", titles), ("body", bodies)], 6).await
}

/// The multi-column shape of the contract above. An overlay on one target column
/// makes the row unscorable from the indexes: a stale row poisons the blended
/// `dl'`/`tf'` of every target column, not just the overlaid one, so the row has
/// to be re-evaluated flat across all of them.
///
/// Only `title` is overlaid, so `body`'s index still holds the row. The indexed
/// scan has to skip it for both columns anyway, or the row would be emitted twice,
/// once per side of the union.
#[rstest]
#[tokio::test]
async fn test_fts_combined_fields_multi_column_overlay_agrees_with_match(
    #[values(false, true)] per_fragment_segments: bool,
) {
    let mut dataset = create_two_column_text_dataset().await;
    for column in ["title", "body"] {
        if per_fragment_segments {
            build_per_fragment_fts_index(&mut dataset, column).await;
        } else {
            dataset
                .create_index(
                    &[column],
                    IndexType::Inverted,
                    None,
                    &InvertedIndexParams::default(),
                    true,
                )
                .await
                .unwrap();
        }
    }

    // Overlay `title` (field 1) of fragment 0, row offset 1 (id=1):
    // "apple banana" → "cherry mango". `body` is untouched.
    let dataset = commit_overlay(
        dataset,
        "combined_title_overlay",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![Arc::new(StringArray::from(vec![Some("cherry mango")]))],
    )
    .await;

    let columns = ["title", "body"];
    for (term, expected) in [
        // Stale title hits are dropped.
        ("apple", vec![0]),
        ("banana", vec![3]),
        // New title matches are found.
        ("cherry", vec![1, 2]),
        ("mango", vec![1, 6]),
        // A term of the untouched target column still resolves on both sides of the
        // union: id=1 comes from the flat path, id=7 from the indexed path.
        ("fruit", vec![1, 7]),
        ("dessert", vec![0, 2, 10]),
    ] {
        let combined = fts_combined_ids(&dataset, term, &columns, CombinedScan::default()).await;
        assert_eq!(
            combined,
            fts_match_union_ids(&dataset, term, &columns).await,
            "combined_fields disagrees with match for '{term}'"
        );
        assert_eq!(combined, expected, "wrong rows for '{term}'");
    }
}

/// `fast_search` is index-only, so an overlay-stale row is dropped instead of
/// re-evaluated: its stale hit must not come back, and its new value stays
/// invisible until compaction folds the overlay into the base. Only that row is
/// dropped, as for a single-column match: the rest of its fragment and every other
/// fragment keep answering, whichever segment layout holds them.
#[rstest]
#[tokio::test]
async fn test_fts_combined_fields_overlay_under_fast_search(
    #[values(false, true)] per_fragment_segments: bool,
) {
    let mut dataset = create_text_dataset(false).await;
    if per_fragment_segments {
        build_per_fragment_fts_index(&mut dataset, "text").await;
    } else {
        build_text_fts_index(&mut dataset).await;
    }
    // Row 1 "apple banana" becomes "cherry mango".
    let dataset = commit_overlay(
        dataset,
        "combined_fast_search_overlay",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![Arc::new(StringArray::from(vec![Some("cherry mango")]))],
    )
    .await;

    for (term, expected) in [
        // Row 1's stale hits are gone; its fragment's other rows still answer.
        ("apple", vec![0]),
        ("banana", vec![3]),
        // Row 1's new value is invisible to the index.
        ("cherry", vec![2]),
        ("mango", vec![6]),
    ] {
        assert_eq!(
            fts_combined_ids(
                &dataset,
                term,
                &["text"],
                CombinedScan {
                    fast_search: true,
                    ..Default::default()
                },
            )
            .await,
            expected,
            "wrong fast_search rows for '{term}'"
        );
    }
}

/// Benchmark: measure query latency for BTree, FTS, and vector ANN with 0/4/16 overlay layers.
///
/// Run with:
/// cargo test -p lance --lib --profile release-with-debug -- overlay_index_masking::bench --ignored --nocapture
#[tokio::test]
#[ignore = "benchmark"]
#[allow(clippy::print_stdout)]
async fn bench_index_query_overlay_overhead() {
    use std::time::Instant;

    use arrow_array::Float32Array;

    const DIM: i32 = 32;
    const ROWS: i32 = 1_000_000;
    const ROWS_PER_FRAG: i32 = 100_000; // 10 fragments
    const ITERS: u32 = 10; // large scans — 10 is enough for stable averages

    // Fixed disk path so timings are comparable across runs. Deleted and recreated fresh.
    let uri = "/tmp/lance-bench-overlay-oss1325";
    if std::path::Path::new(uri).exists() {
        std::fs::remove_dir_all(uri).unwrap();
    }

    // --- Build 1M-row dataset on local disk --------------------------------
    // Schema: id, age, vec, text. Resolve field IDs from the Lance schema instead of
    // assuming how nested Arrow child fields are numbered.

    println!("Building {ROWS}-row dataset at {uri} (this takes ~30 s)...");

    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("age", DataType::Int32, false),
        ArrowField::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Float32, true)),
                DIM,
            ),
            false,
        ),
        ArrowField::new("text", DataType::Utf8, false),
    ]));

    let row_ids: Vec<i32> = (0..ROWS).collect();
    let ages: Vec<i32> = row_ids.iter().map(|&i| i * 10).collect();
    // Build the 128 MB flat float array directly (avoids 1M per-row Vec allocations).
    let flat_vecs: Vec<f32> = (0..(ROWS as usize * DIM as usize))
        .map(|j| (j / DIM as usize) as f32 % 1000.0)
        .collect();
    let vec_col = Arc::new(
        arrow_array::FixedSizeListArray::try_new(
            Arc::new(ArrowField::new("item", DataType::Float32, true)),
            DIM,
            Arc::new(Float32Array::from(flat_vecs)),
            None,
        )
        .unwrap(),
    );
    let text_col = Arc::new(StringArray::from_iter_values(
        (0..ROWS).map(|row| if row == 42 { "needle" } else { "common" }),
    ));

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(row_ids)),
            Arc::new(Int32Array::from(ages)),
            vec_col,
            text_col,
        ],
    )
    .unwrap();

    let write_params = WriteParams {
        max_rows_per_file: ROWS_PER_FRAG as usize,
        ..Default::default()
    };
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
    let mut dataset = Dataset::write(reader, uri, Some(write_params))
        .await
        .unwrap();
    let text_field_id = dataset.schema().field_id("text").unwrap();

    println!("Building BTree index on age...");
    dataset
        .create_index(
            &["age"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    println!("Building IVF_FLAT(1 partition) index on vec...");
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            None,
            &VectorIndexParams::ivf_flat(1, MetricType::L2),
            true,
        )
        .await
        .unwrap();

    println!("Building FTS index on text...");
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    println!("Indexes built.\n");

    // --- Timing helper ---------------------------------------------------

    async fn timeit<F, Fut>(iters: u32, mut f: F) -> f64
    where
        F: FnMut() -> Fut,
        Fut: std::future::Future<Output = ()>,
    {
        f().await; // warmup
        let t0 = Instant::now();
        for _ in 0..iters {
            f().await;
        }
        t0.elapsed().as_secs_f64() * 1000.0 / iters as f64
    }

    // === Scenario A: BTree query overhead ================================
    //
    // Overlay on `age` (field 1), covering only offset 0 of fragment 0. The stale row is
    // blocked from the BTree and re-evaluated by targeted take.
    //
    // btree_same_fragment: `age = 420` → id=42 → in fragment 0 (rows 0..99999).
    //   The matching row stays indexed even though another row in the fragment is stale.
    //
    // btree_other_fragment: `age = 1000420` → id=100042 → in fragment 1.
    //   This isolates the index-lookup baseline outside the overlaid fragment.
    println!("=== Scenario A: BTree (one stale row in fragment 0) ===");
    println!(
        "{:>10}  {:>14}  {:>14}",
        "overlays", "same_frag_ms", "other_frag_ms"
    );

    let mut committed_a = 0u32;
    for num_overlays in [0u32, 1, 4, 16] {
        // Commit only the delta since the last iteration.
        for layer in committed_a..num_overlays {
            dataset = commit_overlay(
                dataset,
                &format!("age_ol{layer}"),
                0,    // fragment 0
                &[1], // field 1 = age
                OverlayCoverage::dense(RoaringBitmap::from_iter([0u32])),
                vec![i32_array([Some(999)])],
            )
            .await;
        }
        committed_a = num_overlays;

        let ds = Arc::new(dataset.clone());

        // Same-fragment indexed match plus targeted re-evaluation of the stale row.
        let ds2 = ds.clone();
        let same_fragment_ms = timeit(ITERS, || {
            let ds = ds2.clone();
            async move {
                ds.scan()
                    .filter("age = 420")
                    .unwrap()
                    .project(&["age"])
                    .unwrap()
                    .try_into_batch()
                    .await
                    .unwrap();
            }
        })
        .await;

        // Fragment 1 never has a stale row and stays entirely index-served.
        let ds2 = ds.clone();
        let other_fragment_ms = timeit(ITERS, || {
            let ds = ds2.clone();
            async move {
                ds.scan()
                    .filter("age = 1000420")
                    .unwrap()
                    .project(&["age"])
                    .unwrap()
                    .try_into_batch()
                    .await
                    .unwrap();
            }
        })
        .await;

        println!("{num_overlays:>10}  {same_fragment_ms:>14.1}  {other_fragment_ms:>14.1}");
    }

    // === Scenario B: Vector ANN overhead =================================
    //
    // Overlay on `vec` (field 2), covering only offset 0 of fragment 0.
    // The field-aware check means the 16 age overlays from Scenario A do NOT affect
    // the vector index (they touch field 1, not field 2). Only a vec overlay (field 2)
    // marks fragment 0 stale for the vector index.
    //
    // With a vec overlay, only the stale row is excluded from ANN and re-scored exactly.
    println!("\n=== Scenario B: Vector ANN (one stale row re-scored) ===");
    println!("{:>12}  {:>10}", "vec_overlays", "ann_ms");

    let query_vec = Float32Array::from(vec![0.5f32; DIM as usize]);

    for num_vec_overlays in [0u32, 1] {
        if num_vec_overlays == 1 {
            dataset = commit_overlay(
                dataset,
                "vec_ol0",
                0,    // fragment 0
                &[2], // field 2 = vec (FixedSizeList top-level field)
                OverlayCoverage::dense(RoaringBitmap::from_iter([0u32])),
                vec![fsl(vec![vec![0.0f32; DIM as usize]], DIM)],
            )
            .await;
        }

        let ds = Arc::new(dataset.clone());
        let ds2 = ds.clone();
        let qv = query_vec.clone();
        let ann_ms = timeit(ITERS, || {
            let ds = ds2.clone();
            let q = qv.clone();
            async move {
                ds.scan()
                    .nearest("vec", &q, 10)
                    .unwrap()
                    .minimum_nprobes(1)
                    .project(&["id"])
                    .unwrap()
                    .try_into_batch()
                    .await
                    .unwrap();
            }
        })
        .await;

        println!("{num_vec_overlays:>12}  {ann_ms:>10.1}");
    }

    // === Scenario C: FTS overhead ========================================
    //
    // The FTS index has one segment spanning all 10 fragments. An overlay on one text row must
    // keep that segment indexed, block just the stale row, and re-evaluate that row by targeted
    // take. `needle` belongs to an unaffected row in the same fragment as the stale row.
    println!("\n=== Scenario C: FTS (one stale row in a 1M-row segment) ===");
    println!("{:>13}  {:>10}", "text_overlays", "fts_ms");

    for num_text_overlays in [0u32, 1] {
        if num_text_overlays == 1 {
            dataset = commit_overlay(
                dataset,
                "text_ol0",
                0,
                &[text_field_id],
                OverlayCoverage::dense(RoaringBitmap::from_iter([0u32])),
                vec![Arc::new(StringArray::from(vec![Some("updated")]))],
            )
            .await;
        }

        let ds = Arc::new(dataset.clone());
        let ds2 = ds.clone();
        let fts_ms = timeit(ITERS, || {
            let ds = ds2.clone();
            async move {
                let result = ds
                    .scan()
                    .full_text_search(FullTextSearchQuery::new("needle".to_owned()))
                    .unwrap()
                    .project(&["id"])
                    .unwrap()
                    .try_into_batch()
                    .await
                    .unwrap();
                assert_eq!(result.num_rows(), 1);
            }
        })
        .await;

        println!("{num_text_overlays:>13}  {fts_ms:>10.1}");
    }
}

async fn append_age_fragment(dataset: &mut Dataset, ids: std::ops::Range<i32>) {
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, true),
        ArrowField::new("age", DataType::Int32, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(ids.clone())),
            Arc::new(Int32Array::from_iter_values(ids.map(|v| v * 10))),
        ],
    )
    .unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
            None,
        )
        .await
        .unwrap();
}

async fn compact_indexed_pair(dataset: &mut Dataset) -> u32 {
    // A committed index spanning both inputs makes compaction record the deferred mapping.
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("id_idx".into()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    compact_files(
        dataset,
        CompactionOptions {
            target_rows_per_fragment: 12,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let [fragment] = dataset.fragments().as_slice() else {
        panic!("expected one compaction output")
    };
    fragment.id as u32
}

#[rstest]
#[case::zonemap(IndexType::ZoneMap, false)]
#[case::compacted_zonemap(IndexType::ZoneMap, true)]
#[case::compacted_btree(IndexType::BTree, true)]
#[tokio::test]
async fn test_merge_filters_each_source_by_its_coverage(
    #[case] index_type: IndexType,
    #[case] compact: bool,
) {
    let mut restored = overlay_age(
        create_base_dataset().await,
        "original_null",
        0,
        &[(0, None)],
    )
    .await;
    let mut deleted = restored.clone();
    deleted.delete("id = 1").await.unwrap();
    let params = scalar_params(index_type);
    let old = deleted
        .create_index_builder(&["age"], index_type, &params)
        .name("age_idx".into())
        .fragments(vec![0, 1])
        .execute_uncommitted()
        .await
        .unwrap();

    // Restoring row 1 withdraws F0 from this segment's coverage, but its file still contains F0.
    restored.restore().await.unwrap();
    restored
        .commit_existing_index_segments("age_idx", "age", vec![old])
        .await
        .unwrap();
    let mut sources = restored.load_indices_by_name("age_idx").await.unwrap();
    assert_eq!(sources[0].fragment_bitmap, Some([1].into_iter().collect()));

    let mut dataset = overlay_age(restored, "replace_null", 0, &[(0, Some(999))]).await;
    let fresh = dataset
        .create_index_builder(&["age"], index_type, &params)
        .name("age_idx".into())
        .replace(true)
        .fragments(vec![0])
        .execute_uncommitted()
        .await
        .unwrap();
    sources.push(fresh);
    if compact {
        dataset.drop_index("age_idx").await.unwrap();
        compact_indexed_pair(&mut dataset).await;
    }
    let merged = dataset
        .merge_existing_index_segments(sources)
        .await
        .unwrap();
    let uuid = merged.uuid;
    dataset
        .commit_existing_index_segments("age_idx", "age", vec![merged])
        .await
        .unwrap();

    assert_answered_by_index(&dataset, "age IS NULL").await;
    assert_ids_match_oracle(&dataset, "age IS NULL", &[]).await;
    assert_ids_match_oracle(&dataset, "age IS NOT NULL", &(0..12).collect::<Vec<_>>()).await;
    if index_type == IndexType::ZoneMap && !compact {
        let index = dataset
            .open_scalar_index("age", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        assert_eq!(index.statistics().unwrap()["num_zones"], 2);
    }
}

/// An actual merge refreshes both row indices and fragment summaries. A single segment
/// with no new fragments still follows the normal no-op optimize policy.
#[rstest]
#[case::btree(IndexType::BTree)]
#[case::bitmap(IndexType::Bitmap)]
#[case::zonemap(IndexType::ZoneMap)]
#[case::bloomfilter(IndexType::BloomFilter)]
#[tokio::test]
async fn test_optimize_preserves_scalar_overlay_masking(
    #[case] index_type: IndexType,
    #[values(false, true)] has_deletions: bool,
    #[values(false, true)] has_stable_row_ids: bool,
) {
    let mut dataset = create_base_dataset_with(has_stable_row_ids).await;
    dataset
        .create_index(&["age"], index_type, None, &scalar_params(index_type), true)
        .await
        .unwrap();
    let source = dataset.load_indices_by_name("age_idx").await.unwrap()[0].clone();
    if has_deletions {
        dataset.delete("id = 0").await.unwrap();
    }

    // Overlay fragment 0, offset 1 (id=1): age 10 -> 999, committed after the index.
    let mut dataset = commit_overlay(
        dataset,
        "age_opt",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![i32_array([Some(999)])],
    )
    .await;

    // Masking works before optimize.
    assert_eq!(ids_matching(&dataset, "age = 10").await, Vec::<i32>::new());
    assert_eq!(ids_matching(&dataset, "age = 999").await, vec![1]);

    assert_optimize_is_noop(&mut dataset, &OptimizeOptions::merge(1), &source).await;
    assert_eq!(ids_matching(&dataset, "age = 10").await, Vec::<i32>::new());
    assert_eq!(ids_matching(&dataset, "age = 999").await, vec![1]);

    // Append an unindexed fragment so the merge does real work, then merge all deltas.
    append_age_fragment(&mut dataset, 12..18).await;
    let built_from = dataset.manifest.version;
    dataset
        .optimize_indices(&OptimizeOptions::merge(10))
        .await
        .unwrap();

    assert_eq!(
        ids_matching(&dataset, "age = 10").await,
        Vec::<i32>::new(),
        "stale index entry age=10 for id=1 resurfaced after optimize"
    );
    assert_eq!(
        ids_matching(&dataset, "age = 999").await,
        vec![1],
        "overlaid value age=999 dropped after optimize"
    );
    // A row untouched by the overlay is unaffected.
    assert_eq!(ids_matching(&dataset, "age = 20").await, vec![2]);
    assert_eq!(
        ids_matching(&dataset, "age = 0").await,
        if has_deletions { vec![] } else { vec![0] }
    );

    let indexed = dataset
        .scan()
        .filter("age >= 0")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let scanned = dataset
        .scan()
        .filter("age >= 0")
        .unwrap()
        .use_scalar_index(false)
        .try_into_batch()
        .await
        .unwrap();
    let rows = |batch: &RecordBatch| {
        let ids = batch["id"].as_primitive::<Int32Type>();
        let ages = batch["age"].as_primitive::<Int32Type>();
        let mut rows = ids.iter().zip(ages.iter()).collect::<Vec<_>>();
        rows.sort_unstable();
        rows
    };
    assert_eq!(rows(&indexed), rows(&scanned));

    let merged = dataset.load_indices_by_name("age_idx").await.unwrap();
    assert_eq!(merged.len(), 1);
    assert_eq!(
        merged[0].fragment_bitmap,
        Some(RoaringBitmap::from_iter([0u32, 1, 2]))
    );
    assert_eq!(merged[0].dataset_version, built_from);
    if matches!(index_type, IndexType::BTree | IndexType::Bitmap) {
        assert_eq!(age_hits(&dataset, 999).await, 1);
        assert_eq!(age_hits(&dataset, 10).await, 0);
    }
}

#[rstest]
#[case::indexed_field(0, 1, Some(999), true, true)]
#[case::null_value(0, 1, None, true, true)]
#[case::unrelated_field(0, 0, Some(999), false, true)]
#[case::unindexed_fragment(2, 1, Some(999), true, true)]
#[case::overlay_only_indexed(0, 1, Some(999), true, false)]
#[case::overlay_only_unrelated(0, 0, Some(999), false, false)]
#[tokio::test]
async fn test_optimize_racing_overlay(
    #[case] fragment_id: u64,
    #[case] field_id: i32,
    #[case] value: Option<i32>,
    #[case] expects_conflict: bool,
    #[case] append: bool,
    #[values(false, true)] has_stable_row_ids: bool,
) {
    let mut dataset = create_base_dataset_with(has_stable_row_ids).await;
    dataset
        .create_index(
            &["age"],
            IndexType::Bitmap,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    if append {
        append_age_fragment(&mut dataset, 12..14).await;
    } else {
        dataset = overlay_age(dataset, "initial", 0, &[(2, Some(777))]).await;
    }
    let mut stale = dataset.clone();
    let mut current = commit_overlay(
        dataset,
        "concurrent_optimize",
        fragment_id,
        &[field_id],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![i32_array([value])],
    )
    .await;
    let overlay_version = current.version().version;

    let result = stale.optimize_indices(&OptimizeOptions::default()).await;
    let optimized = if expects_conflict {
        let error = result.unwrap_err();
        assert!(
            matches!(error, crate::Error::RetryableCommitConflict { .. }),
            "{error}"
        );
        assert!(error.to_string().contains("unverified coverage"), "{error}");
        current.checkout_latest().await.unwrap();
        assert_eq!(current.version().version, overlay_version);
        current
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        current
    } else {
        result.unwrap();
        stale
    };

    assert_eq!(
        optimized.count_rows(None).await.unwrap(),
        if append { 14 } else { 12 }
    );
    for filter in [
        "age = 10",
        "age = 20",
        "age = 999",
        "age IS NULL",
        "age = 130",
        "age = 777",
    ] {
        let indexed = optimized
            .scan()
            .filter(filter)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let scanned = optimized
            .scan()
            .filter(filter)
            .unwrap()
            .use_scalar_index(false)
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(indexed, scanned, "{filter}");
    }
}

/// ZoneMap seed path: an *unindexed* fragment carrying an overlay gets folded into the merged
/// segment from its data file's seed buffer. A seed is a zone summary captured while the base
/// data file was written, so it describes pre-overlay values -- the merged segment ends up
/// holding zones that never saw the overlay.
///
/// That is only safe because the merge keeps the old `dataset_version`, so the mask still covers
/// those rows. Stamp the current version (or teach the seed path to claim freshness) and the
/// overlaid value becomes unfindable, since its stale zone prunes it.
///
/// `name` is Utf8, for which seeds are on by default (`default_use_seeds`).
/// An overlay on an appended fragment supersedes the ZoneMap seed in its base file.
#[tokio::test]
async fn test_optimize_seed_path_respects_overlay() {
    use crate::index::DatasetIndexExt;
    use lance_index::optimize::OptimizeOptions;
    use lance_index::scalar::BuiltinIndexType;

    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, true),
        ArrowField::new("name", DataType::Utf8, true),
    ]));
    let names: Vec<String> = (0..12).map(|i| format!("n{i:02}")).collect();
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..12)),
            Arc::new(StringArray::from(names)),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 6,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["name"],
            IndexType::ZoneMap,
            None,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
            true,
        )
        .await
        .unwrap();

    // Append fragment 2. The index already exists, so the write emits a zone-map seed buffer
    // into the new data file.
    let appended: Vec<String> = (12..18).map(|i| format!("n{i:02}")).collect();
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(12..18)),
            Arc::new(StringArray::from(appended)),
        ],
    )
    .unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
            None,
        )
        .await
        .unwrap();

    // Overlay fragment 2, offset 1 (id=13): "n13" -> "zzz", well outside the seed's zone range.
    let mut dataset = commit_overlay(
        dataset,
        "name_seed",
        2,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![Arc::new(StringArray::from(vec![Some("zzz")]))],
    )
    .await;

    // Fragment 2 is unindexed, so the overlaid value is visible via the flat path.
    assert_eq!(ids_matching(&dataset, "name = 'zzz'").await, vec![13]);
    assert_eq!(
        ids_matching(&dataset, "name = 'n13'").await,
        Vec::<i32>::new()
    );

    dataset
        .optimize_indices(&OptimizeOptions::merge(10))
        .await
        .unwrap();

    assert_eq!(
        ids_matching(&dataset, "name = 'zzz'").await,
        vec![13],
        "overlaid value dropped after optimize: the merged segment took pre-overlay zones \
         from fragment 2's seed buffer"
    );
    assert_eq!(
        ids_matching(&dataset, "name = 'n13'").await,
        Vec::<i32>::new(),
        "stale pre-overlay value resurfaced after optimize"
    );
    // Rows the overlay never touched keep working through the index.
    assert_eq!(ids_matching(&dataset, "name = 'n14'").await, vec![14]);
    assert_eq!(ids_matching(&dataset, "name = 'n03'").await, vec![3]);
}

/// `DatasetStatistics::column_value_range` folds ZoneMap summaries into a global `[min, max]`
/// that callers may prune with, so it must be a superset of the live values. An overlay can
/// move a value outside the summarised range, and the ZoneMap never saw it.
#[tokio::test]
async fn test_column_value_range_none_under_overlay() {
    use crate::index::DatasetIndexExt;
    use datafusion::scalar::ScalarValue;
    use lance_index::scalar::BuiltinIndexType;

    let mut dataset = create_base_dataset().await;
    dataset
        .create_index(
            &["age"],
            IndexType::ZoneMap,
            None,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
            true,
        )
        .await
        .unwrap();

    assert_eq!(
        dataset
            .statistics()
            .column_value_range("age")
            .await
            .unwrap(),
        Some((ScalarValue::Int32(Some(0)), ScalarValue::Int32(Some(110))))
    );

    // age 10 -> 999 on fragment 0, committed after the index: 999 is outside [0, 110].
    let dataset = commit_overlay(
        dataset,
        "age_range",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![i32_array([Some(999)])],
    )
    .await;

    assert_eq!(
        dataset
            .statistics()
            .column_value_range("age")
            .await
            .unwrap(),
        None,
        "ZoneMap range must not be reported once an overlay may have moved a value outside it"
    );
}

async fn fast_fts_ids(dataset: &Dataset, query: FullTextSearchQuery) -> Vec<i32> {
    let mut scan = dataset.scan();
    scan.fast_search()
        .full_text_search(query)
        .unwrap()
        .project(&["id"])
        .unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    let mut ids = ids_from_batches(&[batch]);
    ids.sort_unstable();
    ids
}

#[rstest]
#[case::explicit(true, true)]
#[case::optimize(false, true)]
#[case::already_indexed(true, false)]
#[tokio::test]
async fn test_fts_merge_refreshes_overlay(
    #[case] explicit: bool,
    #[case] refresh_old: bool,
    #[values(false, true)] stable_row_ids: bool,
) {
    let mut dataset = create_text_dataset(stable_row_ids).await;
    let params = InvertedIndexParams::default().num_workers(1);
    let old = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Inverted, &params)
        .name("text_idx".into())
        .fragments(vec![0])
        .execute_uncommitted()
        .await
        .unwrap();
    if refresh_old {
        dataset = commit_overlay(
            dataset,
            "old_segment",
            0,
            &[1],
            OverlayCoverage::dense([0, 1].into_iter().collect()),
            vec![Arc::new(StringArray::from(vec![None, Some("ripe guava")]))],
        )
        .await;
    }
    dataset = commit_overlay(
        dataset,
        "fresh_segment",
        1,
        &[1],
        OverlayCoverage::dense([0].into_iter().collect()),
        vec![Arc::new(StringArray::from(vec!["ripe plum"]))],
    )
    .await;
    let fresh = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Inverted, &params)
        .name("text_idx".into())
        .fragments(vec![1])
        .execute_uncommitted()
        .await
        .unwrap();

    if explicit {
        let inputs = [&old, &fresh].map(|s| (s.uuid, s.file_size_map()["metadata.lance"]));
        dataset.table_state.storage.io_stats_incremental();
        let merged = dataset
            .merge_existing_index_segments(vec![old, fresh])
            .await
            .unwrap();
        let requests = dataset.table_state.storage.io_stats_incremental().requests;
        // Reading the deleted-fragment column is separate from opening the file footer.
        for (uuid, size) in inputs {
            let path = format!("{uuid}/metadata.lance");
            let reads = requests
                .iter()
                .filter(|r| {
                    r.path.as_ref().ends_with(&path)
                        && r.range.as_ref().is_some_and(|range| range.end == size)
                })
                .count();
            assert_eq!(
                reads, 1,
                "expected one metadata footer read for {uuid}: {requests:?}"
            );
        }
        assert_eq!(merged.dataset_version, dataset.manifest.version);
        dataset
            .commit_existing_index_segments("text_idx", "text", vec![merged])
            .await
            .unwrap();
    } else {
        dataset
            .commit_existing_index_segments("text_idx", "text", vec![old, fresh])
            .await
            .unwrap();
        assert_eq!(
            fast_fts_ids(&dataset, FullTextSearchQuery::new("ripe".into())).await,
            vec![6]
        );
        optimize_into_one_segment(
            &mut dataset,
            "text_idx",
            &OptimizeOptions::merge(2),
            &[0, 1],
        )
        .await;
    }

    // The new posting from the old segment and the one already indexed by the
    // fresh segment must both be visible without scanning overlay rows.
    let (ripe, apple, banana) = if refresh_old {
        (vec![1, 6], vec![], vec![3])
    } else {
        (vec![6], vec![0, 1], vec![1, 3])
    };
    for (term, expected) in [("ripe", ripe), ("apple", apple), ("banana", banana)] {
        assert_eq!(
            fast_fts_ids(&dataset, FullTextSearchQuery::new(term.into())).await,
            expected
        );
    }
}

#[rstest]
#[tokio::test]
async fn test_fts_merge_rebuild_keeps_tokenizer(#[values(false, true)] covering: bool) {
    let mut dataset = create_text_dataset(true).await;
    let mut params = InvertedIndexParams::default()
        .remove_stop_words(true)
        .custom_stop_words(Some(vec!["plain".into()]))
        .num_workers(1);
    if covering {
        params = params.with_covering_columns(vec!["id".into()]);
    }
    let source = dataset
        .create_index_builder(&["text"], IndexType::Inverted, &params)
        .name("text_idx".into())
        .fragments(vec![0])
        .execute_uncommitted()
        .await
        .unwrap();
    // Every indexed row is replaced. The source contributes its configuration and no postings.
    dataset = commit_overlay(
        dataset,
        "replace_all",
        0,
        &[1],
        OverlayCoverage::dense((0..6).collect()),
        vec![Arc::new(StringArray::from(vec!["plain the"; 6]))],
    )
    .await;
    // A retained sibling with different stop words cannot supply that configuration either.
    let sibling = dataset
        .create_index_builder(
            &["text"],
            IndexType::Inverted,
            &params.custom_stop_words(None),
        )
        .name("text_idx".into())
        .fragments(vec![1])
        .execute_uncommitted()
        .await
        .unwrap();
    let err = dataset
        .merge_existing_index_segments(vec![sibling, source.clone()])
        .await
        .unwrap_err();
    assert!(
        matches!(err, lance_core::Error::InvalidInput { .. }),
        "{err}"
    );
    assert!(
        err.to_string().contains("inconsistent tokenization"),
        "{err}"
    );
    let merged = dataset
        .merge_existing_index_segments(vec![source])
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments("text_idx", "text", vec![merged])
        .await
        .unwrap();
    assert!(
        fast_fts_ids(&dataset, FullTextSearchQuery::new("plain".into()))
            .await
            .is_empty()
    );
    assert_eq!(
        fast_fts_ids(&dataset, FullTextSearchQuery::new("the".into())).await,
        (0..6).collect::<Vec<_>>()
    );
}

#[rstest]
#[tokio::test]
async fn test_fts_bounded_replaces_retired_coverage(
    #[values(false, true)] stable: bool,
) -> crate::Result<()> {
    let mut dataset = create_text_dataset(stable).await;
    let params = InvertedIndexParams::default().with_covering_columns(vec!["id".into()]);
    dataset
        .create_index_builder(&["text"], IndexType::Inverted, &params)
        .name("text_idx".into())
        .await?;
    let old = dataset.load_indices_by_name("text_idx").await?[0].uuid;
    dataset.delete("id < 12").await?;
    assert!(dataset.fragments().is_empty());

    let options = OptimizeOptions::append().max_rows_per_task(Some(1));
    dataset.optimize_indices(&options).await?;
    let segments = dataset.load_indices_by_name("text_idx").await?;
    assert_eq!(segments.len(), 1);
    assert_ne!(segments[0].uuid, old);
    assert!(segments[0].fragment_bitmap.as_ref().unwrap().is_empty());
    let next = plan_optimize_indices(&dataset, &options).await?;
    assert!(next.tasks.is_empty() && next.merges.is_empty());
    Ok(())
}

#[rstest]
#[case::deleted_row(true, None, false, 6)]
#[case::posting(false, Some(1), false, 6)]
#[case::carried_value(true, Some(0), false, 6)]
#[case::overlay_and_append(false, Some(1), true, 6)]
#[case::one_task(true, Some(0), false, 12)]
#[case::one_task_with_append(false, Some(1), true, 13)]
#[tokio::test]
async fn test_fts_bounded_optimize_refreshes_carried_values(
    #[case] stable: bool,
    #[case] overlay_field: Option<i32>,
    #[case] append: bool,
    #[case] limit: u64,
) -> crate::Result<()> {
    let mut dataset = create_text_dataset(stable).await;
    let params = InvertedIndexParams::default().with_covering_columns(vec!["id".into()]);
    // Leave a fresh sibling outside the overlay-only selection, or append
    // an unindexed fragment to exercise the ordinary merge window.
    if overlay_field.is_some() {
        let batch = record_batch!(("id", Int32, [12]), ("text", Utf8, ["kiwi"]))?;
        let schema = batch.schema();
        dataset
            .append(RecordBatchIterator::new([Ok(batch)], schema), None)
            .await?;
    }
    let mut segments = vec![
        dataset
            .create_index_builder(&["text"], IndexType::Inverted, &params)
            .name("text_idx".into())
            .fragments(vec![0, 1])
            .execute_uncommitted()
            .await?,
    ];
    if overlay_field.is_some() && !append {
        // A different custom filter on an unselected sibling must not
        // supply or veto the refreshed owner's tokenizer.
        segments.push(
            dataset
                .create_index_builder(
                    &["text"],
                    IndexType::Inverted,
                    &params.custom_stop_words(Some(vec!["unrelated".into()])),
                )
                .name("text_idx".into())
                .fragments(vec![2])
                .execute_uncommitted()
                .await?,
        );
    }
    dataset
        .commit_existing_index_segments("text_idx", "text", segments)
        .await?;
    let old = dataset.load_indices_by_name("text_idx").await?[0].uuid;
    let options = if let Some(field) = overlay_field {
        let values: ArrayRef = if field == 0 {
            i32_array([Some(42)])
        } else {
            Arc::new(StringArray::from(vec!["ripe guava"]))
        };
        dataset = commit_overlay(
            dataset,
            "refresh",
            0,
            &[field],
            OverlayCoverage::dense([1].into_iter().collect()),
            vec![values],
        )
        .await;
        OptimizeOptions::default().max_rows_per_segment(Some(limit))
    } else {
        dataset.delete("id = 1").await?;
        OptimizeOptions::append()
    }
    .max_rows_per_task(Some(limit));
    let plan = plan_optimize_indices(&dataset, &options).await?;
    if limit >= 12 {
        // The selected owner and any new rows fit. Refresh rows from the
        // existing postings rather than tokenizing the whole owner again.
        assert_eq!(plan.tasks.len(), 1);
        let task = &plan.tasks[0];
        assert!(!task.rebuild);
        assert!(task.old_segments.iter().any(|segment| segment.uuid == old));
        assert_eq!(task.fragments.len(), usize::from(append));
        assert_eq!(plan.merges.len(), 1);
        assert!(plan.merges[0].old_segments.is_empty());
    } else {
        assert_eq!(plan.tasks.len(), if append { 3 } else { 2 });
        for (task, fragment) in plan.tasks.iter().zip(dataset.fragments().iter()) {
            assert!(task.rebuild && task.old_segments.is_empty());
            assert_eq!(task.reference.uuid, old);
            assert_eq!(task.fragments, [fragment.id as u32]);
        }
        assert_eq!(
            plan.merges.len(),
            if overlay_field.is_some() {
                plan.tasks.len()
            } else {
                1
            }
        );
        for merge in &plan.merges {
            assert!(merge.old_segments.is_empty());
            assert_eq!(merge.replaces, [old]);
        }
    }
    dataset.optimize_indices(&options).await?;
    let query = FullTextSearchQuery::new("banana".into())
        .with_column("text".into())
        .unwrap();
    let expected = if overlay_field == Some(0) {
        vec![3, 42]
    } else {
        vec![3]
    };
    assert_eq!(fast_fts_ids(&dataset, query).await, expected);
    if overlay_field == Some(1) {
        assert_eq!(
            fast_fts_ids(&dataset, FullTextSearchQuery::new("ripe".into())).await,
            [1]
        );
    }
    if overlay_field.is_some() {
        assert_eq!(
            fast_fts_ids(&dataset, FullTextSearchQuery::new("kiwi".into())).await,
            [12]
        );
    }
    let next = plan_optimize_indices(&dataset, &options).await?;
    assert!(next.tasks.is_empty() && next.merges.is_empty());
    Ok(())
}

#[tokio::test]
async fn test_fts_merge_refreshes_carried_values() {
    let mut dataset = create_text_dataset(false).await;
    let params = InvertedIndexParams::default().with_covering_columns(vec!["id".into()]);
    let segment = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Inverted, &params)
        .name("text_idx".into())
        .fragments(vec![0, 1])
        .execute_uncommitted()
        .await
        .unwrap();
    let mut dataset = commit_overlay(
        dataset,
        "carried_id",
        0,
        &[0],
        OverlayCoverage::dense([1].into_iter().collect()),
        vec![i32_array([Some(42)])],
    )
    .await;
    let merged = dataset
        .merge_existing_index_segments(vec![segment])
        .await
        .unwrap();
    assert_eq!(merged.dataset_version, dataset.manifest.version);
    dataset
        .commit_existing_index_segments("text_idx", "text", vec![merged])
        .await
        .unwrap();
    let query = FullTextSearchQuery::new("banana".into())
        .with_column("text".into())
        .unwrap();
    assert_eq!(fast_fts_ids(&dataset, query).await, vec![3, 42]);
}

#[tokio::test]
async fn test_fts_single_segment_promotion_skips_deletion_vector_reads() {
    let mut dataset = create_text_dataset(true).await;
    let staged = dataset
        .create_index_builder(
            &["text"],
            IndexType::Inverted,
            &InvertedIndexParams::default().num_workers(1),
        )
        .name("text_idx".into())
        .fragments(vec![0, 1])
        .execute_uncommitted()
        .await
        .unwrap();
    let uuid = staged.uuid;
    dataset.delete("id = 1").await.unwrap();
    dataset.table_state.storage.io_stats_incremental();

    let merged = dataset
        .merge_existing_index_segments(vec![staged])
        .await
        .unwrap();
    assert_eq!(merged.uuid, uuid);
    let requests = dataset.table_state.storage.io_stats_incremental().requests;
    assert!(
        !requests
            .iter()
            .any(|request| request.path.as_ref().contains("_deletions/")),
        "promoting the same index files read a deletion vector: {requests:?}"
    );
}

#[tokio::test]
async fn test_fts_single_segment_merge_survives_remap_cleanup() {
    let dir = lance_core::utils::tempfile::TempStrDir::default();
    let batch =
        arrow_array::record_batch!(("id", Int32, [0, 1]), ("text", Utf8, ["apple", "mango"]))
            .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    build_text_fts_index(&mut dataset).await;
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 2,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let [dest] = dataset.fragments().as_slice() else {
        panic!("expected one compacted fragment")
    };
    let sources = dataset.load_indices_by_name("text_idx").await.unwrap();
    assert_eq!(
        sources[0].fragment_bitmap,
        Some([dest.id as u32].into_iter().collect())
    );
    let merged = dataset
        .merge_existing_index_segments(sources)
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments("text_idx", "text", vec![merged])
        .await
        .unwrap();
    crate::dataset::index::frag_reuse::cleanup_frag_reuse_index(&mut dataset)
        .await
        .unwrap();
    let dataset = Dataset::open(dir.as_str()).await.unwrap();
    assert!(
        dataset
            .frag_reuse_index()
            .await
            .unwrap()
            .unwrap()
            .details
            .versions
            .is_empty()
    );
    assert_eq!(
        fast_fts_ids(&dataset, FullTextSearchQuery::new("mango".into())).await,
        vec![1]
    );
}

#[rstest]
#[case::overlay_before_compaction(true, false)]
#[case::overlay_after_compaction(false, false)]
#[case::restored_overlay(false, true)]
#[tokio::test]
async fn test_fts_merge_indexes_each_compacted_document_once(
    #[case] overlay_before_compaction: bool,
    #[case] restore: bool,
) {
    let mut dataset = create_text_dataset(false).await;
    let params = InvertedIndexParams::default().num_workers(1);
    let old = dataset
        .create_index_builder(&["text"], IndexType::Inverted, &params)
        .name("text_idx".into())
        .fragments(vec![0, 1])
        .execute_uncommitted()
        .await
        .unwrap();
    let overlaid = if overlay_before_compaction {
        0
    } else {
        compact_indexed_pair(&mut dataset).await
    };
    let before_overlay = dataset.version_id();
    dataset = commit_overlay(
        dataset,
        "fresh_text",
        u64::from(overlaid),
        &[1],
        OverlayCoverage::dense([0].into_iter().collect()),
        vec![Arc::new(StringArray::from(vec!["guava"]))],
    )
    .await;
    let destination = if overlay_before_compaction {
        compact_indexed_pair(&mut dataset).await
    } else {
        overlaid
    };
    let fresh = dataset
        .create_index_builder(&["text"], IndexType::Inverted, &params)
        .name("text_idx".into())
        .fragments(vec![destination])
        .execute_uncommitted()
        .await
        .unwrap();
    if restore {
        dataset = dataset.checkout_version(before_overlay).await.unwrap();
        dataset.restore().await.unwrap();
    }
    let excluded_uuid = if restore { fresh.uuid } else { old.uuid }.to_string();
    dataset.table_state.storage.io_stats_incremental();
    let merged = dataset
        .merge_existing_index_segments(vec![old, fresh])
        .await
        .unwrap();
    let requests = dataset.table_state.storage.io_stats_incremental().requests;
    assert!(
        !requests.iter().any(|r| r.method != "head"
            && r.path.as_ref().contains(&excluded_uuid)
            && r.path.as_ref().ends_with("_invert.lance")),
        "merge read postings from a superseded segment: {requests:?}"
    );
    assert_eq!(
        merged.fragment_bitmap,
        Some([destination].into_iter().collect())
    );
    let uuid = merged.uuid;
    dataset
        .commit_existing_index_segments("text_idx", "text", vec![merged])
        .await
        .unwrap();

    for (term, expected) in [
        ("guava", if restore { vec![] } else { vec![0] }),
        ("mango", vec![6]),
    ] {
        assert_eq!(
            fast_fts_ids(&dataset, FullTextSearchQuery::new(term.into())).await,
            expected
        );
    }
    let index = dataset
        .open_scalar_index("text", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(index.statistics().unwrap()["num_docs"], 12);
}

#[tokio::test]
async fn test_fts_merge_after_restore_withdraws_removed_overlay() {
    let original = create_text_dataset(false).await;
    let mut updated = commit_overlay(
        original.clone(),
        "removed_text",
        0,
        &[1],
        OverlayCoverage::dense([0].into_iter().collect()),
        vec![Arc::new(StringArray::from(vec!["obsolete"]))],
    )
    .await;
    let staged = updated
        .create_index_builder(
            &["text"],
            IndexType::Inverted,
            &InvertedIndexParams::default().num_workers(1),
        )
        .name("text_idx".into())
        .fragments(vec![0, 1])
        .execute_uncommitted()
        .await
        .unwrap();
    let mut restored = original;
    restored.restore().await.unwrap();
    let merged = restored
        .merge_existing_index_segments(vec![staged])
        .await
        .unwrap();
    assert_eq!(merged.fragment_bitmap, Some([1].into_iter().collect()));
    restored
        .commit_existing_index_segments("text_idx", "text", vec![merged])
        .await
        .unwrap();
    assert!(
        fast_fts_ids(&restored, FullTextSearchQuery::new("obsolete".into()))
            .await
            .is_empty()
    );
    assert_eq!(fts_ids_matching(&restored, "apple").await, vec![0, 1]);
}

#[tokio::test]
async fn test_fts_overlay_commit_after_restore_rejects_merged_file() {
    let mut original = create_text_dataset(false).await;
    let staged = original
        .create_index_builder(
            &["text"],
            IndexType::Inverted,
            &InvertedIndexParams::default().num_workers(1),
        )
        .name("text_idx".into())
        .fragments(vec![0, 1])
        .execute_uncommitted()
        .await
        .unwrap();
    let updated = commit_overlay(
        original.clone(),
        "rolled_back",
        0,
        &[1],
        OverlayCoverage::dense([0].into_iter().collect()),
        vec![Arc::new(StringArray::from(vec!["obsolete"]))],
    )
    .await;
    let merged = updated
        .merge_existing_index_segments(vec![staged])
        .await
        .unwrap();
    let uuid = merged.uuid;
    original.restore().await.unwrap();
    let restored_version = original.manifest.version;
    let error = original
        .commit_existing_index_segments("text_idx", "text", vec![merged])
        .await
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(&uuid.to_string()) && error.contains("fragment 0"),
        "{error}"
    );
    assert_eq!(original.manifest.version, restored_version);
    assert!(
        original
            .load_indices_by_name("text_idx")
            .await
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn test_fts_overlay_distributed_merge_after_cleanup() {
    let mut dataset = create_text_dataset(false).await;
    let build_version = dataset.manifest.version;
    build_per_fragment_fts_index(&mut dataset, "text").await;
    dataset = commit_overlay(
        dataset,
        "new_term",
        0,
        &[1],
        OverlayCoverage::dense([0].into_iter().collect()),
        vec![Arc::new(StringArray::from(vec!["guava"]))],
    )
    .await;
    let policy = crate::dataset::cleanup::CleanupPolicyBuilder::default()
        .versions(vec![build_version])
        .unwrap()
        .build();
    dataset.cleanup_with_policy(policy).await.unwrap();
    assert!(dataset.checkout_version(build_version).await.is_err());
    assert_eq!(
        fast_fts_ids(&dataset, FullTextSearchQuery::new("mango".into())).await,
        [6]
    );
    let options = OptimizeOptions::merge(2).max_rows_per_task(Some(12));
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    assert!(plan.tasks.is_empty());
    assert_eq!(plan.merges.len(), 1);
    let merge: crate::index::optimize::OptimizeIndexMerge =
        serde_json::from_slice(&serde_json::to_vec(&plan.merges[0]).unwrap()).unwrap();
    let merged = merge.execute(&dataset, &[]).await.unwrap().unwrap();
    assert_eq!(
        merged.segment.fragment_bitmap,
        Some([0, 1].into_iter().collect())
    );
    commit_optimize_indices(&mut dataset, vec![merged], &options)
        .await
        .unwrap();
    for (term, expected) in [("mango", vec![6]), ("apple", vec![1]), ("guava", vec![0])] {
        assert_eq!(
            fast_fts_ids(&dataset, FullTextSearchQuery::new(term.into())).await,
            expected
        );
    }
}

#[tokio::test]
async fn test_fts_overlay_merge_reads_only_live_rows_of_unindexed_fragment() {
    let mut dataset = create_text_dataset(true).await;
    dataset
        .update_config([
            (SPILL_ROW_LINEAGE_CONFIG_KEY, "true"),
            (INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, "0"),
        ])
        .await
        .unwrap();
    let update = UpdateBuilder::new(Arc::new(dataset))
        .update_where("id = 6")
        .unwrap()
        .set("text", "'moved'")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let mut dataset = update.new_dataset.as_ref().clone();
    // F1 retains row 6's deleted physical slot. Its live copy now belongs to F2.
    let mut full = RowAddrTreeMap::new();
    full.insert_fragment(1);
    let mut partial = RowAddrTreeMap::new();
    partial.insert_bitmap(1, (0..6).collect());
    let expected: RowAddrTreeMap = (7..12).collect();
    for selection in [full, partial] {
        assert_eq!(
            crate::dataset::rowids::translate_addr_treemap_to_row_ids(&dataset, &selection)
                .await
                .unwrap(),
            expected
        );
    }
    let params = InvertedIndexParams::default().num_workers(1);
    let mut segments = Vec::new();
    for fragment in [2, 0] {
        segments.push(
            dataset
                .create_index_builder(&["text"], IndexType::Inverted, &params)
                .name("text_idx".into())
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments("text_idx", "text", segments)
        .await
        .unwrap();
    dataset = commit_overlay(
        dataset,
        "reindex_text",
        0,
        &[1],
        OverlayCoverage::dense([0].into_iter().collect()),
        vec![Arc::new(StringArray::from(vec!["guava"]))],
    )
    .await;
    // F2 owns its own segment. Reading F0's overlay and F1's live rows needs no F2 row IDs.
    let carrier = dataset
        .find_fragment(2)
        .unwrap()
        .row_lineage_file(ROW_ID_FIELD_ID)
        .unwrap()
        .unwrap()
        .path
        .clone();
    dataset.table_state.metadata_cache.clear().await;
    dataset.table_state.storage.io_stats_incremental();
    dataset
        .optimize_indices(&OptimizeOptions::merge(1))
        .await
        .unwrap();
    let requests = dataset.table_state.storage.io_stats_incremental().requests;
    assert!(
        !requests
            .iter()
            .any(|read| read.path.as_ref().ends_with(&carrier)),
        "merge read unrelated fragment 2's row-ID file {carrier}: {requests:?}"
    );
    let segments = dataset.load_indices_by_name("text_idx").await.unwrap();
    let merged = segments
        .iter()
        .find(|s| s.fragment_bitmap.as_ref() == Some(&[0, 1].into_iter().collect()))
        .unwrap();
    let fts = dataset
        .open_scalar_index("text", &merged.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert_eq!(fts.statistics().unwrap()["num_docs"], 11);
    assert_eq!(
        fast_fts_ids(&dataset, FullTextSearchQuery::new("moved".into())).await,
        [6]
    );
}

#[rstest]
#[case::append(0, None)]
#[case::merge(1, None)]
#[case::fold_first_fragment(1, Some(13))]
#[tokio::test]
async fn test_stable_fts_splits_incremental_builds(
    #[case] merge_count: usize,
    #[case] segment_limit: Option<u64>,
) -> crate::Result<()> {
    let mut dataset = create_text_dataset(true).await;
    build_text_fts_index(&mut dataset).await;
    let owner = dataset.load_indices_by_name("text_idx").await?[0].uuid;
    for id in [12, 13] {
        let batch = record_batch!(("id", Int32, [id]), ("text", Utf8, ["banana"]))?;
        let schema = batch.schema();
        dataset
            .append(RecordBatchIterator::new([Ok(batch)], schema), None)
            .await?;
    }
    let options = OptimizeOptions::merge(merge_count)
        .max_rows_per_task(Some(1))
        .max_rows_per_segment(segment_limit);
    let plan = plan_optimize_indices(&dataset, &options).await?;
    let plan: crate::index::optimize::OptimizeIndicesPlan =
        serde_json::from_slice(&serde_json::to_vec(&plan).unwrap()).unwrap();
    assert_eq!(plan.tasks.len(), 2);
    assert_eq!(
        plan.merges.len(),
        if segment_limit.is_some() { 2 } else { 1 }
    );
    for (task, fragment) in plan.tasks.iter().zip([2, 3]) {
        assert!(!task.rebuild);
        assert_eq!(task.fragments, [fragment]);
    }
    // When the first task folds the old segment it must leave fragment 3
    // for the second task, even though both are missing from the same index.
    let results = execute_plan(&dataset, &plan).await;
    commit_optimize_indices(&mut dataset, results, &options).await?;
    dataset.validate().await?;
    let segments = dataset.load_indices_by_name("text_idx").await?;
    assert_eq!(segments.iter().any(|s| s.uuid == owner), merge_count == 0);
    assert_eq!(
        fast_fts_ids(&dataset, FullTextSearchQuery::new("banana".into())).await,
        [1, 3, 12, 13]
    );
    Ok(())
}

/// At a fixed output limit, packing the appended fragments together
/// isolates the old owner. Its overlay must be refreshed in either layout.
#[rstest]
#[case::isolated(None, true)]
#[case::folded(Some(1), true)]
#[case::local_isolated(None, false)]
#[tokio::test]
async fn test_fts_overlay_refresh_survives_task_packing(
    #[case] task_limit: Option<u64>,
    #[case] distributed: bool,
) -> crate::Result<()> {
    let mut dataset = create_text_dataset(false).await;
    build_text_fts_index(&mut dataset).await;
    let owner = dataset.load_indices_by_name("text_idx").await?[0].uuid;
    let mut dataset = commit_overlay(
        dataset,
        "fruit",
        0,
        &[1],
        OverlayCoverage::dense([1].into_iter().collect()),
        vec![Arc::new(StringArray::from(vec!["apricot"]))],
    )
    .await;
    let batch = record_batch!(("id", Int32, [12, 13]), ("text", Utf8, ["kiwi", "melon"]))?;
    dataset
        .append(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            Some(WriteParams {
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await?;
    let options = OptimizeOptions::merge(1)
        .max_rows_per_segment(Some(13))
        .max_rows_per_task(task_limit);
    if distributed {
        let plan = plan_optimize_indices(&dataset, &options).await?;
        let plan: crate::index::optimize::OptimizeIndicesPlan =
            serde_json::from_slice(&serde_json::to_vec(&plan).unwrap()).unwrap();
        assert_eq!(plan.merges.len(), 2);
        assert_eq!(plan.tasks.len(), if task_limit.is_some() { 2 } else { 1 });
        let results = execute_plan(&dataset, &plan).await;
        assert_eq!(
            results
                .iter()
                .filter(|r| r.replaces.contains(&owner))
                .count(),
            1
        );
        commit_optimize_indices(&mut dataset, results, &options).await?;
    } else {
        dataset.optimize_indices(&options).await?;
    }
    assert!(
        dataset
            .load_indices_by_name("text_idx")
            .await?
            .iter()
            .all(|s| s.uuid != owner)
    );
    assert_eq!(fts_ids_matching(&dataset, "apricot").await, [1]);
    assert_eq!(
        fast_fts_ids(&dataset, FullTextSearchQuery::new("apricot".into())).await,
        [1]
    );
    assert_eq!(
        fast_fts_ids(&dataset, FullTextSearchQuery::new("banana".into())).await,
        [3]
    );
    Ok(())
}

/// FTS: after an overlay replaces a row's text and the index is optimized, searching for the old
/// terms must not return the stale row, and the new terms must find it.
#[rstest]
#[case::merge_without_stable_ids(false, Some(10), false)]
#[case::bounded_merge(false, Some(10), true)]
#[case::merge_with_stable_ids(true, Some(10), false)]
#[case::bounded_stable_repair(true, Some(10), true)]
#[case::append_with_stable_ids(true, Some(0), false)]
#[case::default_overlay_only(false, None, false)]
#[case::bounded_overlay_only(false, None, true)]
#[tokio::test]
async fn test_optimize_preserves_fts_overlay_masking(
    #[case] stable_row_ids: bool,
    #[case] merge_count: Option<usize>,
    #[case] bounded: bool,
) {
    let mut dataset = create_text_dataset(stable_row_ids).await;
    build_text_fts_index(&mut dataset).await;

    // fragment 0, offset 1 (id=1): "apple banana" -> "cherry mango".
    let mut dataset = commit_overlay(
        dataset,
        "text_opt",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![Arc::new(StringArray::from(vec![Some("cherry mango")]))],
    )
    .await;

    // Masking works before optimize: id=1 no longer matches "banana"/"apple".
    assert_eq!(fts_ids_matching(&dataset, "banana").await, vec![3]);
    assert_eq!(fts_ids_matching(&dataset, "apple").await, vec![0]);

    let mut options = OptimizeOptions::default().max_rows_per_task(bounded.then_some(6));
    options.num_indices_to_merge = merge_count;
    let append_rows = merge_count.is_some_and(|count| count > 0);
    if append_rows {
        let batch = record_batch!(
            ("id", Int32, [12, 13, 14, 15, 16, 17]),
            (
                "text",
                Utf8,
                ["kiwi", "melon", "date", "guava", "papaya", "lychee"]
            )
        )
        .unwrap();
        let schema = batch.schema();
        dataset
            .append(RecordBatchIterator::new([Ok(batch)], schema), None)
            .await
            .unwrap();
    }
    if bounded && stable_row_ids {
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert_eq!(plan.tasks.len(), 1);
        assert_eq!(plan.tasks[0].old_segments.len(), 1);
        assert_eq!(plan.tasks[0].fragments, [0, 2]);
    }
    let read_snapshot = dataset.clone();
    dataset.optimize_indices(&options).await.unwrap();
    let dataset = read_snapshot
        .checkout_version(dataset.version_id())
        .await
        .unwrap();

    assert_eq!(
        fts_ids_matching(&dataset, "banana").await,
        vec![3],
        "stale FTS posting for id=1 (banana) resurfaced after optimize"
    );
    assert_eq!(
        fts_ids_matching(&dataset, "apple").await,
        vec![0],
        "stale FTS posting for id=1 (apple) resurfaced after optimize"
    );
    assert_eq!(fts_ids_matching(&dataset, "cherry").await, vec![1, 2]);
    assert_eq!(fts_ids_matching(&dataset, "mango").await, vec![1, 6]);
    if stable_row_ids {
        let segments = dataset.load_indices_by_name("text_idx").await.unwrap();
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].dataset_version, read_snapshot.version_id());
    }
    for (term, expected) in [("cherry", vec![1, 2]), ("mango", vec![1, 6])] {
        assert_eq!(
            fast_fts_ids(&dataset, FullTextSearchQuery::new(term.into())).await,
            expected
        );
    }
    if append_rows {
        assert_eq!(
            fast_fts_ids(&dataset, FullTextSearchQuery::new("kiwi".into())).await,
            [12]
        );
    }

    if !append_rows {
        let mut dataset = commit_overlay(
            dataset,
            "text_opt_unrelated",
            1,
            &[0],
            OverlayCoverage::dense(RoaringBitmap::from_iter([0])),
            vec![i32_array([Some(6)])],
        )
        .await;
        let version = dataset.version_id();
        dataset.optimize_indices(&options).await.unwrap();
        assert_eq!(dataset.version_id(), version);

        let dataset = commit_overlay(
            dataset,
            "text_opt_later",
            1,
            &[1],
            OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
            vec![Arc::new(StringArray::from(vec![Some("watermelon")]))],
        )
        .await;
        assert!(fts_ids_matching(&dataset, "pear").await.is_empty());
        assert_eq!(fts_ids_matching(&dataset, "watermelon").await, vec![7]);
    }
}

#[tokio::test]
async fn test_fts_overlay_append_round_trips_optimize_task() {
    const URI: &str = "shared-memory://fts-overlay-append-task/";
    let batch = record_batch!(
        ("id", Int32, [0, 1]),
        ("text", Utf8, ["apple banana", "banana mango"])
    )
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        URI,
        Some(WriteParams {
            max_rows_per_file: 1,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let mut source = CreateIndexBuilder::new(
        &mut dataset,
        &["text"],
        IndexType::Inverted,
        &InvertedIndexParams::default(),
    )
    .name("text_idx".to_string())
    .fragments(vec![0])
    .execute_uncommitted()
    .await
    .unwrap();
    let source_uuid = source.uuid;
    // Snapshot verification must not cause a worker to reselect the
    // unaffected sibling when only the first owner needs an overlay repair.
    let sibling = CreateIndexBuilder::new(
        &mut dataset,
        &["text"],
        IndexType::Inverted,
        &InvertedIndexParams::default(),
    )
    .name("text_idx".to_string())
    .fragments(vec![1])
    .execute_uncommitted()
    .await
    .unwrap();
    let sibling_uuid = sibling.uuid;
    // The writer caches this exact timestamp. The task's protobuf rounds it
    // to milliseconds even when a worker uses the same session.
    let created_at = DateTime::from_timestamp(1_700_000_000, 123_456_789).unwrap();
    source.created_at = Some(created_at);
    let transaction = Transaction::new(
        dataset.version_id(),
        Operation::CreateIndex {
            new_indices: vec![source, sibling],
            removed_indices: vec![],
        },
        None,
    );
    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await
        .unwrap();

    let mut overlay = dataset
        .get_fragment(0)
        .unwrap()
        .write_overlay(&dataset.schema().project_by_ids(&[1], true))
        .await
        .unwrap();
    let batch = record_batch!(
        (
            "_rowaddr",
            UInt64,
            [u64::from(RowAddress::new_from_parts(0, 0))]
        ),
        ("text", Utf8, ["cherry mango"])
    )
    .unwrap();
    overlay.write_batch(&batch).await.unwrap();
    let transaction = Transaction::new(
        dataset.version_id(),
        Operation::DataOverlay {
            groups: vec![overlay.finish().await.unwrap().unwrap()],
        },
        None,
    );
    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await
        .unwrap();

    let options = OptimizeOptions::append();
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    let [task] = plan.tasks.as_slice() else {
        panic!("expected one overlay-only append task");
    };
    assert_eq!(task.fragments, vec![0]);
    assert_eq!(task.old_segments.len(), 1);
    assert_eq!(task.num_indices_to_merge, Some(1));
    let cached_source = &task.old_segments[0];
    assert_eq!(cached_source.uuid, source_uuid);
    assert_eq!(cached_source.created_at, Some(created_at));
    assert_eq!(
        cached_source.fragment_bitmap.as_ref(),
        Some(&RoaringBitmap::from_iter([0]))
    );
    let task: OptimizeIndexTask =
        serde_json::from_str(&serde_json::to_string(task).unwrap()).unwrap();
    let serialized_source = &task.old_segments[0];
    assert_ne!(serialized_source.created_at, cached_source.created_at);
    let mut expected = cached_source.clone();
    expected.created_at = DateTime::from_timestamp_millis(created_at.timestamp_millis());
    assert_eq!(serialized_source, &expected);

    let built = task.execute(&dataset).await.unwrap().unwrap();
    assert_eq!(built.read_version, plan.read_version);
    assert_eq!(built.replaces, vec![source_uuid]);
    assert_eq!(built.segment.dataset_version, plan.read_version);
    assert_eq!(
        built.segment.fragment_bitmap.as_ref(),
        Some(&RoaringBitmap::from_iter([0]))
    );
    let output_uuid = built.segment.uuid;
    let [merge] = plan.merges.as_slice() else {
        panic!("expected one append merge");
    };
    let merged = merge.execute(&dataset, &[built]).await.unwrap().unwrap();
    commit_optimize_indices(&mut dataset, vec![merged], &options)
        .await
        .unwrap();

    let reopened = Dataset::open(URI).await.unwrap();
    let indices = reopened.load_indices_by_name("text_idx").await.unwrap();
    assert_eq!(indices.len(), 2);
    assert!(indices.iter().any(|index| index.uuid == output_uuid));
    assert!(indices.iter().any(|index| index.uuid == sibling_uuid));
    assert_eq!(fts_ids_matching(&reopened, "banana").await, vec![1]);
    let mut scan = reopened.scan();
    scan.full_text_search(FullTextSearchQuery::new("mango".to_owned()))
        .unwrap()
        .project(&["id"])
        .unwrap()
        .fast_search();
    let mut ids = ids_from_batches(&[scan.try_into_batch().await.unwrap()]);
    ids.sort_unstable();
    assert_eq!(ids, vec![0, 1]);
}

/// Vector (IVF): after an overlay moves a row's vector and the index is optimized, the ANN must
/// not resurface the stale vector, and the moved-onto-query row is found by flat re-scoring.
#[tokio::test]
async fn test_optimize_preserves_vector_overlay_masking() {
    use crate::index::DatasetIndexExt;
    use lance_index::optimize::OptimizeOptions;

    // Overlay on fragment 1 moves id=35 away from the query and id=40 onto it.
    let mut dataset = create_vector_overlay_dataset(false, MaskDomain::RowId).await;

    // Masking works before optimize.
    let before = vector_query_ids(&dataset, 3, false).await;
    assert!(
        !before.contains(&35),
        "pre-optimize id=35 should be dropped: {before:?}"
    );
    assert!(
        before.contains(&40),
        "pre-optimize id=40 should be found: {before:?}"
    );

    // Append an unindexed fragment of far vectors, then merge all deltas.
    let far_vecs: Vec<Vec<f32>> = (0..32)
        .map(|i| {
            let mut v = vec![0.0_f32; VEC_DIM as usize];
            v[1] = (i + 200) as f32;
            v
        })
        .collect();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, true),
        ArrowField::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("item", DataType::Float32, true)),
                VEC_DIM,
            ),
            true,
        ),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(64..96)),
            fsl(far_vecs, VEC_DIM),
        ],
    )
    .unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
            None,
        )
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::merge(10))
        .await
        .unwrap();

    // Still masked: id=35's stale vector stays dropped and id=40 is still found via re-scoring.
    let after = vector_query_ids(&dataset, 3, false).await;
    assert!(
        !after.contains(&35),
        "stale index vector for id=35 resurfaced after optimize: {after:?}"
    );
    assert!(
        after.contains(&40),
        "overlaid vector for id=40 dropped after optimize: {after:?}"
    );
}

#[rstest]
#[case::minhash(IndexType::MinHashLsh, BuiltinIndexType::MinHashLsh)]
#[case::ngram(IndexType::NGram, BuiltinIndexType::NGram)]
#[case::fm(IndexType::Fm, BuiltinIndexType::Fm)]
#[tokio::test]
async fn test_explicit_text_index_merge_refreshes_overlay(
    #[case] index_type: IndexType,
    #[case] builtin: BuiltinIndexType,
    #[values(false, true)] stable_ids: bool,
) {
    let mut dataset = create_text_dataset(stable_ids).await;
    let mut params = ScalarIndexParams::for_builtin(builtin);
    if index_type == IndexType::MinHashLsh {
        params = params
            .with_params(&serde_json::json!({"num_hashes": 32, "num_bands": 8, "shingle_size": 1}));
    }
    let staged = CreateIndexBuilder::new(&mut dataset, &["text"], index_type, &params)
        .name("text_idx".into())
        .fragments(vec![0, 1])
        .execute_uncommitted()
        .await
        .unwrap();
    dataset = commit_overlay(
        dataset,
        "row_replaced",
        0,
        &[1],
        OverlayCoverage::dense([1].into_iter().collect()),
        vec![Arc::new(StringArray::from(vec!["unique apricot"]))],
    )
    .await;
    let merged = dataset
        .merge_existing_index_segments(vec![staged])
        .await
        .unwrap();
    assert_eq!(merged.dataset_version, dataset.manifest.version);
    dataset
        .commit_existing_index_segments("text_idx", "text", vec![merged])
        .await
        .unwrap();
    if index_type == IndexType::MinHashLsh {
        assert_eq!(
            minhash_ids(&dataset, "unique apricot", true).await.unwrap()[0],
            1
        );
        assert!(
            !minhash_ids(&dataset, "apple banana", true)
                .await
                .unwrap()
                .contains(&1)
        );
    } else {
        for (term, count) in [("apricot", 1), ("banana", 1)] {
            let query = TextQuery::StringContains(term.to_owned());
            assert_eq!(
                scalar_index_hits(&dataset, "text", "text_idx", &query).await,
                count
            );
        }
    }
}

/// Ids returned by a MinHash search for `text`, or the error it raises.
async fn minhash_ids(dataset: &Dataset, text: &str, fast_search: bool) -> crate::Result<Vec<i32>> {
    let mut scan = dataset.scan();
    scan.minhash_search(MinHashQuery::new(text, "text"))?
        .limit(Some(12), None)?
        .project(&["id"])?;
    if fast_search {
        scan.fast_search();
    }
    let batch = scan.try_into_batch().await?;
    Ok(ids_from_batches(std::slice::from_ref(&batch)))
}

#[rstest]
#[case::overlay_only(2, 0)]
#[case::single_task(2, 1)]
#[case::multiple_tasks(1, 2)]
#[tokio::test]
async fn test_minhash_overlay_rows_are_rescored_unless_fast_search(
    #[values(false, true)] stable_row_ids: bool,
    #[case] task_limit: u64,
    #[case] task_count: usize,
) {
    let mut dataset = create_text_dataset(stable_row_ids).await;
    let index_name = "text_idx";
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::MinHashLsh)
        .with_params(&serde_json::json!({"num_hashes": 32, "num_bands": 8, "shingle_size": 1}));
    dataset
        .create_index(&["text"], IndexType::MinHashLsh, None, &params, true)
        .await
        .unwrap();
    assert_eq!(
        minhash_ids(&dataset, "apple banana", false).await.unwrap()[0],
        1
    );

    let dataset = commit_overlay(
        dataset,
        "minhash_row_level",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
        vec![Arc::new(StringArray::from(vec![Some("cherry mango")]))],
    )
    .await;

    // The overlaid row is scored from its current value, not its stale signature
    let ids = minhash_ids(&dataset, "apple banana", false).await.unwrap();
    assert!(!ids.contains(&1), "{ids:?}");
    assert_eq!(
        minhash_ids(&dataset, "cherry mango", false).await.unwrap()[0],
        1
    );

    // fast_search skips the stale row entirely
    let ids = minhash_ids(&dataset, "apple banana", true).await.unwrap();
    assert!(!ids.contains(&1), "{ids:?}");
    let ids = minhash_ids(&dataset, "cherry mango", true).await.unwrap();
    assert!(!ids.contains(&1), "{ids:?}");
    // Rows in fragments without overlays are unaffected
    assert_eq!(
        minhash_ids(&dataset, "mango sorbet", true).await.unwrap()[0],
        6
    );
    let mut dataset = commit_overlay(
        dataset,
        "minhash_second_fragment",
        1,
        &[1],
        OverlayCoverage::dense([0, 1, 2].into_iter().collect()),
        vec![Arc::new(StringArray::from(vec![
            "exact text",
            "exact text",
            "exact text",
        ]))],
    )
    .await;
    dataset.delete("id = 6").await.unwrap();
    let source = dataset.scan().with_row_id().try_into_batch().await.unwrap();
    let ids = source["id"].as_primitive::<Int32Type>();
    let row_ids = source["_rowid"].as_primitive::<UInt64Type>();
    let allowed = (0..source.num_rows())
        .filter(|row| [7, 8].contains(&ids.value(*row)))
        .map(|row| row_ids.value(row))
        .collect();
    let mut scan = dataset.scan();
    scan.minhash_search(MinHashQuery::new("exact text", "text"))
        .unwrap()
        .with_row_id_prefilter(RowAddrMask::from_allowed(allowed))
        .limit(Some(1), Some(1))
        .unwrap()
        .project(&["id"])
        .unwrap();
    assert_eq!(
        ids_from_batches(&[scan.try_into_batch().await.unwrap()]),
        vec![8]
    );

    let options = if task_count == 0 {
        OptimizeOptions::default()
    } else {
        let schema = Arc::new(ArrowSchema::from(dataset.schema()));
        let added = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![12, 13])),
                Arc::new(StringArray::from(vec!["olive brine", "papaya lime"])),
            ],
        )
        .unwrap();
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(added)], schema),
                Some(WriteParams {
                    max_rows_per_file: 1,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        OptimizeOptions::merge(1)
    }
    .max_rows_per_task(Some(task_limit));
    let plan = crate::index::optimize::plan_optimize_indices(&dataset, &options)
        .await
        .unwrap();
    assert_eq!(plan.tasks.len(), task_count);
    dataset.optimize_indices(&options).await.unwrap();
    let merged = dataset.load_indices_by_name(index_name).await.unwrap();
    assert_eq!(merged.len(), 1);
    assert_eq!(merged[0].dataset_version, plan.read_version);

    let ids = minhash_ids(&dataset, "apple banana", false).await.unwrap();
    assert!(!ids.contains(&1), "{ids:?}");
    let hits = minhash_ids(&dataset, "cherry mango", true).await.unwrap();
    assert_eq!(hits.first(), Some(&1), "{hits:?}");
    assert_eq!(hits.iter().filter(|&&id| id == 1).count(), 1);
}

#[tokio::test]
async fn test_fts_merge_trains_from_a_shared_destination() {
    let mut dataset = create_text_dataset(false).await;
    let params = InvertedIndexParams::default().num_workers(1);
    let mut segments = Vec::new();
    for fragment in [0, 1] {
        segments.push(
            dataset
                .create_index_builder(&["text"], IndexType::Inverted, &params)
                .name("text_idx".into())
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    let destination = compact_indexed_pair(&mut dataset).await;
    let merged = dataset
        .merge_existing_index_segments(segments)
        .await
        .unwrap();
    assert_eq!(
        merged.fragment_bitmap,
        Some([destination].into_iter().collect())
    );
    dataset
        .commit_existing_index_segments("text_idx", "text", vec![merged])
        .await
        .unwrap();
    for (term, expected) in [("apple", vec![0, 1]), ("mango", vec![6])] {
        assert_eq!(
            fast_fts_ids(&dataset, FullTextSearchQuery::new(term.into())).await,
            expected
        );
    }
}
