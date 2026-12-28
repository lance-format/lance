// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! A commit replayed over concurrent writes must not re-read table history
//! when its segments prove their own coverage: on a busy table a walk can take
//! longer than new versions take to land, so the commit never wins the race.
//! Paths that build every segment from their own read snapshot prove coverage
//! from it and never walk. A new segment-committing path belongs in
//! [`SegmentCommitPath`].

use std::sync::Arc;

use arrow_array::{
    FixedSizeListArray, Float32Array, Int32Array, RecordBatch, RecordBatchIterator, StringArray,
};
use arrow_schema::{DataType, Field, Schema};
use lance_arrow::FixedSizeListArrayExt;
use lance_index::IndexType;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::{InvertedIndexParams, ScalarIndexParams};
use lance_linalg::distance::MetricType;
use rstest::rstest;
use tracing_subscriber::layer::SubscriberExt;

use crate::Dataset;
use crate::dataset::optimize::remapping::remap_column_index;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::{
    MergeInsertBuilder, MergeInsertWriteMode, UpdateBuilder, WhenMatched, WhenNotMatched,
    WriteParams,
};
use crate::index::DatasetIndexExt;
use crate::index::optimize::{commit_optimize_indices, plan_optimize_indices};
use crate::index::vector::VectorIndexParams;
use crate::utils::test::captured_warnings::CapturedWarnings;
use lance_index::vector::ivf::IvfBuildParams;

const HISTORY_WALK: &str = "Verifying index coverage by reading every table version";
const DIM: i32 = 4;
const ROWS: i32 = 32;
const ROWS_PER_FILE: usize = 4;
const CONCURRENT_APPENDS: [i32; 3] = [100, 200, 300];
/// A key in the first fragment, which every index covers.
const OLD_KEY: i32 = 1;
/// A key in the rows appended for an optimize, which only its output covers.
const OPTIMIZED_KEY: i32 = ROWS + 1;
/// Added to each rewritten key.
const REWRITE_OFFSET: i32 = 10_000;

#[derive(Clone, Copy, Debug)]
enum SegmentCommitPath {
    CreateIndex,
    OptimizeAppend,
    /// Planned, executed and committed as separate steps, as a distributed
    /// incremental build, a consolidation or an SPFresh merge does.
    DistributedOptimize,
    DistributedBuild,
    DistributedMerge,
    Remap,
}

impl SegmentCommitPath {
    fn is_optimize(self) -> bool {
        matches!(self, Self::OptimizeAppend | Self::DistributedOptimize)
    }

    /// Whether every segment the path commits is built from its own read
    /// snapshot, which proves its coverage. An optimize can carry forward
    /// older segment content, so its commit still verifies the history since
    /// its read snapshot.
    fn proven_by_read_snapshot(self) -> bool {
        !self.is_optimize()
    }

    /// Keys whose rows the path's output segment covers.
    fn rewritten_keys(self) -> Vec<i32> {
        if self.is_optimize() {
            vec![OLD_KEY, OPTIMIZED_KEY]
        } else {
            vec![OLD_KEY]
        }
    }
}

/// How a concurrent writer rewrites indexed values.
#[derive(Clone, Copy, Debug)]
enum Rewrite {
    /// An update: the rows move to a new fragment.
    Rows,
    /// A merge-insert column rewrite: the fragment keeps its id but its
    /// indexed column changes.
    InPlace,
}

#[derive(Clone, Copy, Debug)]
enum IndexKind {
    BTree,
    Inverted,
    IvfFlat,
}

impl IndexKind {
    fn column(self) -> &'static str {
        match self {
            Self::BTree => "i",
            Self::Inverted => "text",
            Self::IvfFlat => "vec",
        }
    }

    fn index_name(self) -> String {
        format!("{}_idx", self.column())
    }
}

fn rows(start: i32, count: i32) -> RecordBatch {
    let ids: Vec<i32> = (start..start + count).collect();
    let vectors = Float32Array::from_iter_values(
        ids.iter()
            .flat_map(|id| (0..DIM).map(move |d| (*id * DIM + d) as f32)),
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new("i", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
        Field::new(
            "vec",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), DIM),
            false,
        ),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(ids.clone())),
            Arc::new(StringArray::from_iter_values(
                ids.iter().map(|id| format!("term{id} shared")),
            )),
            Arc::new(FixedSizeListArray::try_new_from_values(vectors, DIM).unwrap()),
        ],
    )
    .unwrap()
}

/// Shards of one distributed vector build must share their centroids; with
/// one partition any centroid does.
fn shared_ivf_flat_params() -> VectorIndexParams {
    let centroid = Float32Array::from(vec![0.0; DIM as usize]);
    let centroids = Arc::new(FixedSizeListArray::try_new_from_values(centroid, DIM).unwrap());
    VectorIndexParams::with_ivf_flat_params(
        MetricType::L2,
        IvfBuildParams::try_with_centroids(1, centroids).unwrap(),
    )
}

async fn append(dataset: &mut Dataset, start: i32, count: i32) {
    let batch = rows(start, count);
    let schema = batch.schema();
    dataset
        .append(RecordBatchIterator::new([Ok(batch)], schema), None)
        .await
        .unwrap();
}

async fn create(dataset: &mut Dataset, kind: IndexKind, name: &str) {
    let column = kind.column();
    let name = Some(name.to_owned());
    match kind {
        IndexKind::BTree => dataset
            .create_index(
                &[column],
                IndexType::BTree,
                name,
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap(),
        IndexKind::Inverted => dataset
            .create_index(
                &[column],
                IndexType::Inverted,
                name,
                &InvertedIndexParams::default(),
                true,
            )
            .await
            .unwrap(),
        IndexKind::IvfFlat => dataset
            .create_index(
                &[column],
                IndexType::Vector,
                name,
                &VectorIndexParams::ivf_flat(1, MetricType::L2),
                true,
            )
            .await
            .unwrap(),
    };
}

/// A table of small fragments, set up so that `path` has work to do: indexed
/// with rows left to index, or, for a remap, compacted with the remap
/// deferred.
async fn prepared(path: SegmentCommitPath, kind: IndexKind) -> Dataset {
    let batch = rows(0, ROWS);
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: ROWS_PER_FILE,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    match path {
        SegmentCommitPath::CreateIndex
        | SegmentCommitPath::DistributedBuild
        | SegmentCommitPath::DistributedMerge => {}
        SegmentCommitPath::OptimizeAppend | SegmentCommitPath::DistributedOptimize => {
            create(&mut dataset, kind, &kind.index_name()).await;
            append(&mut dataset, ROWS, ROWS_PER_FILE as i32).await;
        }
        SegmentCommitPath::Remap => {
            create(&mut dataset, kind, &kind.index_name()).await;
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
        }
    }
    dataset
}

/// Runs `path` on `stale`, which was read before the concurrent writes.
async fn run(path: SegmentCommitPath, kind: IndexKind, stale: &mut Dataset) -> crate::Result<()> {
    let column = kind.column();
    let name = kind.index_name();
    match path {
        SegmentCommitPath::CreateIndex => {
            create(stale, kind, &name).await;
            Ok(())
        }
        SegmentCommitPath::OptimizeAppend => {
            stale.optimize_indices(&OptimizeOptions::append()).await
        }
        SegmentCommitPath::DistributedOptimize => {
            let options = OptimizeOptions::append();
            let plan = plan_optimize_indices(stale, &options).await?;
            let mut built = Vec::new();
            for task in &plan.tasks {
                built.extend(task.execute(stale).await?);
            }
            let mut merged = Vec::new();
            for merge in &plan.merges {
                merged.extend(merge.execute(stale, &built).await?);
            }
            assert!(!merged.is_empty(), "the optimize has work to commit");
            commit_optimize_indices(stale, merged, &options).await
        }
        SegmentCommitPath::DistributedBuild | SegmentCommitPath::DistributedMerge => {
            let fragments: Vec<u32> = stale
                .get_fragments()
                .iter()
                .map(|f| f.id() as u32)
                .collect();
            let groups: Vec<Vec<u32>> = match path {
                SegmentCommitPath::DistributedBuild => vec![fragments],
                _ => fragments
                    .chunks(fragments.len() / 2)
                    .map(<[u32]>::to_vec)
                    .collect(),
            };
            let mut segments = Vec::new();
            for group in groups {
                let segment = match kind {
                    IndexKind::BTree => {
                        stale
                            .create_index_builder(
                                &[column],
                                IndexType::BTree,
                                &ScalarIndexParams::default(),
                            )
                            .name(name.clone())
                            .fragments(group)
                            .execute_uncommitted()
                            .await?
                    }
                    IndexKind::Inverted => {
                        stale
                            .create_index_builder(
                                &[column],
                                IndexType::Inverted,
                                &InvertedIndexParams::default(),
                            )
                            .name(name.clone())
                            .fragments(group)
                            .execute_uncommitted()
                            .await?
                    }
                    IndexKind::IvfFlat => {
                        stale
                            .create_index_builder(
                                &[column],
                                IndexType::Vector,
                                &shared_ivf_flat_params(),
                            )
                            .name(name.clone())
                            .fragments(group)
                            .execute_uncommitted()
                            .await?
                    }
                };
                segments.push(segment);
            }
            if matches!(path, SegmentCommitPath::DistributedMerge) {
                segments = vec![stale.merge_existing_index_segments(segments).await?];
            }
            stale
                .commit_existing_index_segments(&name, column, segments)
                .await
        }
        SegmentCommitPath::Remap => remap_column_index(stale, &[column], None).await,
    }
}

async fn run_capturing(
    path: SegmentCommitPath,
    kind: IndexKind,
    stale: &mut Dataset,
) -> (crate::Result<()>, CapturedWarnings) {
    let warnings = CapturedWarnings::default();
    let subscriber = tracing_subscriber::registry().with(warnings.clone());
    let _guard = tracing::subscriber::set_default(subscriber);
    let result = run(path, kind, stale).await;
    (result, warnings)
}

/// Moves each of `keys` to `key + REWRITE_OFFSET`.
async fn rewrite(dataset: Dataset, keys: &[i32], rewrite: Rewrite) {
    match rewrite {
        Rewrite::Rows => {
            let keys_list = keys
                .iter()
                .map(i32::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            UpdateBuilder::new(Arc::new(dataset))
                .update_where(&format!("i IN ({keys_list})"))
                .unwrap()
                .set("i", &format!("i + {REWRITE_OFFSET}"))
                .unwrap()
                .build()
                .unwrap()
                .execute()
                .await
                .unwrap();
        }
        Rewrite::InPlace => {
            let source = RecordBatch::try_new(
                Arc::new(Schema::new(vec![
                    Field::new("text", DataType::Utf8, false),
                    Field::new("i", DataType::Int32, false),
                ])),
                vec![
                    Arc::new(StringArray::from_iter_values(
                        keys.iter().map(|key| format!("term{key} shared")),
                    )),
                    Arc::new(Int32Array::from_iter_values(
                        keys.iter().map(|key| key + REWRITE_OFFSET),
                    )),
                ],
            )
            .unwrap();
            MergeInsertBuilder::try_new(Arc::new(dataset), vec!["text".into()])
                .unwrap()
                .when_matched(WhenMatched::UpdateAll)
                .when_not_matched(WhenNotMatched::DoNothing)
                .write_mode(MergeInsertWriteMode::RewriteColumns)
                .try_build()
                .unwrap()
                .execute_batches(vec![source])
                .await
                .unwrap();
        }
    }
}

async fn segment_ids(dataset: &Dataset, name: &str) -> Vec<uuid::Uuid> {
    let mut ids = dataset
        .load_indices_by_name(name)
        .await
        .unwrap()
        .iter()
        .map(|segment| segment.uuid)
        .collect::<Vec<_>>();
    ids.sort_unstable();
    ids
}

async fn matching_ids(dataset: &Dataset, filter: &str, use_scalar_index: bool) -> Vec<i32> {
    let mut scanner = dataset.scan();
    scanner
        .filter(filter)
        .unwrap()
        .use_scalar_index(use_scalar_index);
    let batch = scanner.try_into_batch().await.unwrap();
    let mut ids = batch["i"]
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap()
        .values()
        .to_vec();
    ids.sort_unstable();
    ids
}

#[rstest]
#[tokio::test]
async fn replayed_segment_commits_do_not_walk_table_history(
    #[values(
        SegmentCommitPath::CreateIndex,
        SegmentCommitPath::OptimizeAppend,
        SegmentCommitPath::DistributedOptimize,
        SegmentCommitPath::DistributedBuild,
        SegmentCommitPath::DistributedMerge,
        SegmentCommitPath::Remap
    )]
    path: SegmentCommitPath,
    #[values(IndexKind::BTree, IndexKind::Inverted, IndexKind::IvfFlat)] kind: IndexKind,
) {
    let mut dataset = prepared(path, kind).await;
    let mut stale = dataset.clone();
    let read_version = stale.manifest.version;
    for start in CONCURRENT_APPENDS {
        append(&mut dataset, start, ROWS_PER_FILE as i32).await;
    }

    let (result, warnings) = run_capturing(path, kind, &mut stale).await;
    result.unwrap();

    let walks = warnings
        .messages()
        .iter()
        .filter(|message| message.contains(HISTORY_WALK))
        .count();
    let allowed = usize::from(!path.proven_by_read_snapshot());
    assert!(
        walks <= allowed,
        "{path:?} on {kind:?} walked table history {walks} times on a replayed commit \
         (allowed {allowed}): {:?}",
        warnings.messages()
    );
    assert!(
        stale.manifest.version > read_version + CONCURRENT_APPENDS.len() as u64,
        "{path:?} on {kind:?} committed over the concurrent appends"
    );
}

/// Proving coverage from the read snapshot must not hide a value rewritten
/// after it: the commit either refuses with a commit conflict, or both the
/// committed index and a scan without it find each rewritten row only under
/// its new value.
#[rstest]
#[tokio::test]
async fn replayed_segment_commits_serve_values_rewritten_concurrently(
    #[values(
        SegmentCommitPath::CreateIndex,
        SegmentCommitPath::OptimizeAppend,
        SegmentCommitPath::DistributedOptimize,
        SegmentCommitPath::DistributedBuild,
        SegmentCommitPath::DistributedMerge,
        SegmentCommitPath::Remap
    )]
    path: SegmentCommitPath,
    #[values(Rewrite::Rows, Rewrite::InPlace)] concurrent: Rewrite,
) {
    let kind = IndexKind::BTree;
    let dataset = prepared(path, kind).await;
    let mut stale = dataset.clone();
    let keys = path.rewritten_keys();
    rewrite(dataset, &keys, concurrent).await;
    let before = segment_ids(&stale, &kind.index_name()).await;

    match run(path, kind, &mut stale).await {
        Ok(()) => {}
        Err(crate::Error::CommitConflict { .. } | crate::Error::RetryableCommitConflict { .. }) => {
            return;
        }
        Err(error) => panic!("{path:?} over {concurrent:?}: unexpected error {error}"),
    }

    assert_ne!(
        segment_ids(&stale, &kind.index_name()).await,
        before,
        "{path:?} over {concurrent:?}: the output segment is committed"
    );
    for key in keys {
        let moved = key + REWRITE_OFFSET;
        for (filter, expected) in [
            (format!("i = {key}"), vec![]),
            (format!("i = {moved}"), vec![moved]),
        ] {
            for use_scalar_index in [true, false] {
                assert_eq!(
                    matching_ids(&stale, &filter, use_scalar_index).await,
                    expected,
                    "{path:?} over {concurrent:?}: {filter} (scalar index used: {use_scalar_index})"
                );
            }
        }
    }
}
