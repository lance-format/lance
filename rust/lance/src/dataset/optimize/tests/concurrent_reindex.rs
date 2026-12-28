// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! An index built while other processes write to and compact the table, then
//! committed through conflict resolution. On a table whose fragment reuse index
//! is untagged, a deferred compaction does not conflict with the build; changes
//! that leave its coverage stale withdraw that coverage instead. Every index
//! that commits is checked by comparing its lookups with a scan.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};

use arrow_array::StructArray;
use arrow_schema::Fields;
use futures::future::BoxFuture;
use lance_index::optimize::OptimizeOptions;

use super::*;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::cleanup::CleanupPolicyBuilder;
use crate::dataset::{MergeInsertBuilder, MergeInsertWriteMode, WhenMatched, WhenNotMatched};
use crate::session::Session;

const ROWS_PER_FRAGMENT: i32 = 6;

/// `fragments` fragments of `id`, `val = id * 10` and `spare`, with a committed
/// index on `id`, so a deferred compaction records its groups. An update of
/// `val` leaves `spare` alone, so it rewrites the column in place.
async fn indexed_table(uri: &str, fragments: i32) -> Dataset {
    let rows = fragments * ROWS_PER_FRAGMENT;
    let batch = record_batch!(
        ("id", Int32, (0..rows).collect::<Vec<_>>()),
        (
            "val",
            Int32,
            (0..rows).map(|id| id * 10).collect::<Vec<_>>()
        ),
        ("spare", Int32, vec![42; rows as usize])
    )
    .unwrap();
    let params = WriteParams {
        max_rows_per_file: ROWS_PER_FRAGMENT as usize,
        max_rows_per_group: ROWS_PER_FRAGMENT as usize,
        data_storage_version: Some(LanceFileVersion::Stable),
        ..Default::default()
    };
    let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    let mut dataset = Dataset::write(reader, uri, Some(params)).await.unwrap();
    build_index(&mut dataset, "id", "id_idx", false)
        .await
        .unwrap();
    dataset
}

/// The table opened in a fresh session, as another process would.
async fn open_in_new_session(uri: &str) -> Dataset {
    DatasetBuilder::from_uri(uri)
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap()
}

async fn build_index(dataset: &mut Dataset, column: &str, name: &str, replace: bool) -> Result<()> {
    dataset
        .create_index(
            &[column],
            IndexType::BTree,
            Some(name.into()),
            &ScalarIndexParams::default(),
            replace,
        )
        .await
        .map(|_| ())
}

/// Compacts into fragments of `fragments_per_group` inputs, deferring the remap.
fn deferred_compaction(fragments_per_group: i32) -> CompactionOptions {
    CompactionOptions {
        target_rows_per_fragment: (fragments_per_group * ROWS_PER_FRAGMENT) as usize,
        defer_index_remap: true,
        ..Default::default()
    }
}

/// [`deferred_compaction`] that also rewrites every fragment carrying an
/// overlay, folding its values into the base data.
fn folding_compaction(fragments_per_group: i32) -> CompactionOptions {
    CompactionOptions {
        max_overlays_per_fragment: Some(0),
        ..deferred_compaction(fragments_per_group)
    }
}

/// Sets `val` of each id, rewriting the column in place.
async fn update_in_place(dataset: Dataset, ids: Vec<i32>, vals: Vec<i32>) {
    let patch = record_batch!(("id", Int32, ids), ("val", Int32, vals)).unwrap();
    let schema = patch.schema();
    let mut merge = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".into()]).unwrap();
    merge
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns);
    merge
        .try_build()
        .unwrap()
        .execute_reader(RecordBatchIterator::new([Ok(patch)], schema))
        .await
        .unwrap();
}

/// Overlays `val` of the first row of `fragment` with `value`.
async fn overlay_val(dataset: Dataset, fragment: u64, value: i32) -> Dataset {
    let val = dataset.schema().field("val").unwrap().id;
    commit_overlay(
        dataset,
        fragment,
        &[val],
        OverlayCoverage::dense(bitmap([0])),
        vec![i32_array([Some(value)])],
    )
    .await
}

async fn clean_up_versions(uri: &str, versions: Vec<u64>) {
    let policy = CleanupPolicyBuilder::default()
        .versions(versions.clone())
        .unwrap()
        .build();
    let dataset = open_in_new_session(uri).await;
    dataset.cleanup_with_policy(policy).await.unwrap();
    let retained = dataset.version_refs().await.unwrap();
    assert!(
        versions
            .iter()
            .all(|gone| retained.iter().all(|v| v.version != *gone))
    );
}

async fn live_fragments(uri: &str) -> RoaringBitmap {
    let dataset = open_in_new_session(uri).await;
    dataset.fragments().iter().map(|f| f.id as u32).collect()
}

/// The fragment that holds the row with `id`.
async fn fragment_of(uri: &str, id: i32) -> u32 {
    let dataset = open_in_new_session(uri).await;
    let mut scan = dataset.scan();
    scan.filter(&format!("id = {id}"))
        .unwrap()
        .with_row_address()
        .project(&["id"])
        .unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    (batch[lance_core::ROW_ADDR]
        .as_primitive::<UInt64Type>()
        .value(0)
        >> 32) as u32
}

/// Checks that `val_idx` covers every live fragment except the one holding
/// row `id`, or every one when `id` is `None`.
async fn assert_covers_all_but_the_fragment_of(uri: &str, id: Option<i32>) {
    let mut expected = live_fragments(uri).await;
    if let Some(id) = id {
        expected.remove(fragment_of(uri, id).await);
    }
    let live = live_fragments(uri).await;
    assert_eq!(&coverage(uri, "val_idx").await & &live, expected);
}

/// The fragments `name` covers, by their current ids.
async fn coverage(uri: &str, name: &str) -> RoaringBitmap {
    let dataset = open_in_new_session(uri).await;
    let index = dataset.load_index_by_name(name).await.unwrap().unwrap();
    index.fragment_bitmap.unwrap()
}

/// How many rows hold each `val` among those `filter` selects, through
/// `val_idx`, or among all rows by a scan.
async fn val_counts(dataset: &Dataset, filter: Option<&str>) -> HashMap<i32, usize> {
    let mut scan = dataset.scan();
    scan.project(&["val"]).unwrap();
    match filter {
        Some(filter) => scan.filter(filter).unwrap(),
        None => scan.use_scalar_index(false),
    };
    let batch = scan.try_into_batch().await.unwrap();
    let mut counts = HashMap::new();
    for val in batch["val"].as_primitive::<Int32Type>().values() {
        *counts.entry(*val).or_default() += 1;
    }
    counts
}

/// Checks that `val_idx` exists and that looking up `values` together and a
/// few of them alone, and a few ranges, through it finds what a scan finds.
async fn assert_lookups_match_scan(uri: &str, values: impl IntoIterator<Item = i32>) {
    let dataset = open_in_new_session(uri).await;
    assert!(
        dataset
            .load_index_by_name("val_idx")
            .await
            .unwrap()
            .is_some()
    );
    let scanned = val_counts(&dataset, None).await;
    let values = values.into_iter().collect::<Vec<_>>();
    let list = values
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let found = val_counts(&dataset, Some(&format!("val IN ({list})"))).await;
    let want = values
        .iter()
        .filter_map(|value| Some((*value, *scanned.get(value)?)))
        .collect::<HashMap<_, _>>();
    assert_eq!(found, want, "val IN {values:?}");
    for value in [values.first(), values.get(values.len() / 2), values.last()]
        .into_iter()
        .flatten()
    {
        let found = dataset
            .count_rows(Some(format!("val = {value}")))
            .await
            .unwrap();
        let want = scanned.get(value).copied().unwrap_or(0);
        assert_eq!(found, want, "val = {value}");
    }
    for bound in [0, 100, 1_000, 1_000_000, 3_000_000] {
        let found = dataset
            .count_rows(Some(format!("val < {bound}")))
            .await
            .unwrap();
        let want = scanned
            .iter()
            .filter(|(value, _)| **value < bound)
            .map(|(_, count)| count)
            .sum::<usize>();
        assert_eq!(found, want, "val < {bound}");
    }
}

fn assert_retryable(result: Result<()>) {
    let error = result.unwrap_err();
    assert!(
        matches!(error, Error::RetryableCommitConflict { .. }),
        "expected RetryableCommitConflict, got: {error:?}"
    );
}

type Hook = BoxFuture<'static, ()>;

/// Runs the next of `hooks` during each index commit attempt, so that attempt
/// loses its race and the commit retries. Counts the reads under `_versions/`
/// each attempt made.
#[derive(Default)]
struct RacingIndexCommits {
    hooks: Mutex<VecDeque<Hook>>,
    attempts: AtomicUsize,
    version_reads: Mutex<Vec<usize>>,
}

impl std::fmt::Debug for RacingIndexCommits {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RacingIndexCommits").finish_non_exhaustive()
    }
}

#[async_trait]
impl CommitHandler for RacingIndexCommits {
    async fn commit(
        &self,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        base_path: &object_store::path::Path,
        object_store: &ObjectStore,
        manifest_writer: ManifestWriter,
        naming_scheme: ManifestNamingScheme,
        transaction: Option<lance_table::format::Transaction>,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        let is_index = transaction
            .as_ref()
            .and_then(|transaction| transaction.as_pb().operation.as_ref())
            .is_some_and(|operation| matches!(operation, PbOperation::CreateIndex(_)));
        if is_index {
            self.attempts.fetch_add(1, Ordering::SeqCst);
            let reads = object_store
                .io_stats_incremental()
                .requests
                .iter()
                .filter(|request| request.path.as_ref().contains("_versions"))
                .count();
            self.version_reads.lock().unwrap().push(reads);
            let hook = self.hooks.lock().unwrap().pop_front();
            if let Some(hook) = hook {
                hook.await;
            }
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

/// An index builder in another process whose first commit attempt runs `hook`.
async fn builder_racing(uri: &str, hook: Hook) -> (Dataset, Arc<RacingIndexCommits>) {
    builder_racing_each(uri, vec![hook]).await
}

/// An index builder in another process whose index commit attempts run
/// `hooks`, one each.
async fn builder_racing_each(uri: &str, hooks: Vec<Hook>) -> (Dataset, Arc<RacingIndexCommits>) {
    let race = Arc::new(RacingIndexCommits {
        hooks: Mutex::new(hooks.into()),
        ..Default::default()
    });
    let builder = DatasetBuilder::from_uri(uri)
        .with_session(Arc::new(Session::default()))
        .with_commit_handler(race.clone())
        .load()
        .await
        .unwrap();
    (builder, race)
}

/// Original values of the first `rows` ids, plus `extra`.
fn probes(rows: i32, extra: impl IntoIterator<Item = i32>) -> Vec<i32> {
    (0..rows).map(|id| id * 10).chain(extra).collect()
}

/// The index lands past a deferred compaction, in this process or another,
/// covering the compacted fragments under their old ids.
#[rstest]
#[case::other_process(false)]
#[case::same_process(true)]
#[tokio::test]
async fn test_index_commits_past_a_deferred_compaction(#[case] same_process: bool) {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let mut table = indexed_table(uri, 4).await;
    let mut builder = if same_process {
        table.clone()
    } else {
        open_in_new_session(uri).await
    };
    compact_files(&mut table, deferred_compaction(2), None)
        .await
        .unwrap();

    build_index(&mut builder, "val", "val_idx", false)
        .await
        .unwrap();

    assert_eq!(coverage(uri, "val_idx").await, live_fragments(uri).await);
    assert_lookups_match_scan(uri, probes(24, [])).await;
}

/// A chain of deferred compactions is followed to the fragments the index
/// covers.
#[tokio::test]
async fn test_index_commits_past_chained_deferred_compactions() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let mut table = indexed_table(uri, 4).await;
    let mut builder = open_in_new_session(uri).await;
    compact_files(&mut table, deferred_compaction(2), None)
        .await
        .unwrap();
    compact_files(&mut table, deferred_compaction(4), None)
        .await
        .unwrap();
    assert_eq!(table.fragments().len(), 1);

    build_index(&mut builder, "val", "val_idx", false)
        .await
        .unwrap();

    assert_eq!(coverage(uri, "val_idx").await, live_fragments(uri).await);
    assert_lookups_match_scan(uri, probes(24, [])).await;
}

/// A group mixing a fragment the index covers with one written after its
/// build is left out of its coverage, and those rows are scanned.
#[tokio::test]
async fn test_index_leaves_out_a_partly_covered_group() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let mut table = indexed_table(uri, 3).await;
    let mut builder = open_in_new_session(uri).await;
    let batch = record_batch!(
        ("id", Int32, (18..24).collect::<Vec<_>>()),
        ("val", Int32, (18..24).map(|id| id * 10).collect::<Vec<_>>()),
        ("spare", Int32, vec![42; 6])
    )
    .unwrap();
    let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    table.append(reader, None).await.unwrap();
    compact_files(&mut table, deferred_compaction(2), None)
        .await
        .unwrap();

    build_index(&mut builder, "val", "val_idx", false)
        .await
        .unwrap();

    // Fragments 0 and 1 form a covered group; 2 and the appended 3 do not.
    let covered = fragment_of(uri, 0).await;
    assert_ne!(covered, fragment_of(uri, 18).await);
    assert_eq!(
        coverage(uri, "val_idx").await,
        RoaringBitmap::from_iter([covered])
    );
    assert_lookups_match_scan(uri, probes(24, [])).await;
}

/// A compaction that remapped indexes inline leaves nothing to translate an
/// index built before it, so the index retries.
#[tokio::test]
async fn test_index_retries_past_an_eager_compaction() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let mut table = indexed_table(uri, 4).await;
    // Drain an earlier deferred compaction before switching to eager remapping.
    compact_files(&mut table, deferred_compaction(2), None)
        .await
        .unwrap();
    remapping::remap_column_index(&mut table, &["id"], Some("id_idx".into()))
        .await
        .unwrap();
    cleanup_frag_reuse_index(&mut table).await.unwrap();
    let mut builder = open_in_new_session(uri).await;
    let eager = CompactionOptions {
        defer_index_remap: false,
        ..deferred_compaction(4)
    };
    compact_files(&mut table, eager, None).await.unwrap();

    assert_retryable(build_index(&mut builder, "val", "val_idx", false).await);
}

/// Once the remap job trims a compaction's record, an index from another
/// process has nothing to translate its old coverage and retries.
#[tokio::test]
async fn test_index_retries_after_a_trimmed_compaction() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let mut table = indexed_table(uri, 4).await;
    let mut builder = open_in_new_session(uri).await;
    compact_files(&mut table, deferred_compaction(2), None)
        .await
        .unwrap();
    remapping::remap_column_index(&mut table, &["id"], Some("id_idx".into()))
        .await
        .unwrap();
    cleanup_frag_reuse_index(&mut table).await.unwrap();
    assert!(
        table
            .frag_reuse_index()
            .await
            .unwrap()
            .is_none_or(|fri| fri.details.versions.is_empty())
    );

    assert_retryable(build_index(&mut builder, "val", "val_idx", false).await);
}

/// An in-place update on a compaction's output withdraws the index's coverage
/// of the fragments that output came from, and only those.
#[rstest]
#[case::other_process(false)]
#[case::same_process(true)]
#[tokio::test]
async fn test_index_withdraws_a_compaction_output_updated_in_place(#[case] same_process: bool) {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let mut table = indexed_table(uri, 4).await;
    let mut builder = if same_process {
        table.clone()
    } else {
        open_in_new_session(uri).await
    };
    compact_files(&mut table, deferred_compaction(2), None)
        .await
        .unwrap();
    // Row 0 is in fragment 0, compacted with fragment 1.
    update_in_place(table, vec![0], vec![999]).await;

    build_index(&mut builder, "val", "val_idx", false)
        .await
        .unwrap();

    let mut untouched = live_fragments(uri).await;
    untouched.remove(fragment_of(uri, 0).await);
    assert_eq!(coverage(uri, "val_idx").await, untouched);
    assert_lookups_match_scan(uri, probes(24, [999])).await;
}

#[derive(Clone, Copy, Debug)]
enum Fold {
    /// The overlay is folded in by the compaction that reads it.
    ByTheCompaction,
    /// It lands on a compaction's output and a second compaction folds it in.
    ByALaterCompaction,
    /// It stays an overlay, which masks the index's stale values at query time.
    Never,
}

/// An overlay newer than the index, folded into a compaction's output, leaves
/// nothing to mask the stale values, so the group is withdrawn.
#[rstest]
#[case::by_the_compaction(Fold::ByTheCompaction, false)]
#[case::by_the_compaction_same_process(Fold::ByTheCompaction, true)]
#[case::by_a_later_compaction(Fold::ByALaterCompaction, false)]
#[case::never(Fold::Never, false)]
#[tokio::test]
async fn test_index_withdraws_a_folded_overlay(#[case] fold: Fold, #[case] same_process: bool) {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let mut table = indexed_table(uri, 4).await;
    let mut builder = if same_process {
        table.clone()
    } else {
        open_in_new_session(uri).await
    };
    if matches!(fold, Fold::ByALaterCompaction | Fold::Never) {
        compact_files(&mut table, deferred_compaction(2), None)
            .await
            .unwrap();
    }
    // Overlays row 0, the first row of its fragment.
    let fragment = fragment_of(uri, 0).await as u64;
    let mut table = overlay_val(table, fragment, 999).await;
    if !matches!(fold, Fold::Never) {
        compact_files(&mut table, folding_compaction(2), None)
            .await
            .unwrap();
        assert!(table.fragments().iter().all(|f| f.overlays.is_empty()));
    }

    build_index(&mut builder, "val", "val_idx", false)
        .await
        .unwrap();

    assert_lookups_match_scan(uri, probes(24, [999])).await;
    let folded = (!matches!(fold, Fold::Never)).then_some(0);
    assert_covers_all_but_the_fragment_of(uri, folded).await;
}

#[derive(Clone, Copy, Debug)]
enum Racing {
    UpdateInPlace,
    FoldOverlay,
    Overlay,
    OverlayThenDelete,
    /// An in-place update, then cleanup of the compaction's version.
    UpdateAndCleanUpCompaction,
    /// The remap job trims the compaction's record.
    RemapAndTrim,
}

/// The first index commit attempt loses a race to a change; the retry, which
/// only checks what committed since, still accounts for the compaction the
/// first attempt let through.
#[rstest]
#[case::update_in_place(Racing::UpdateInPlace)]
#[case::fold_overlay(Racing::FoldOverlay)]
#[case::overlay(Racing::Overlay)]
#[case::overlay_then_delete(Racing::OverlayThenDelete)]
#[case::update_and_clean_up_compaction(Racing::UpdateAndCleanUpCompaction)]
#[case::remap_and_trim(Racing::RemapAndTrim)]
#[tokio::test]
async fn test_index_retry_accounts_for_a_compaction_already_checked(#[case] racing: Racing) {
    let dir = TempStrDir::default();
    let uri = dir.as_str().to_string();
    let table = indexed_table(&uri, 4).await;
    // Keeps the build's version through the cleanup.
    table
        .tags()
        .create("index-build", table.manifest.version)
        .await
        .unwrap();
    let hook_uri = uri.clone();
    let hook: Hook = Box::pin(async move {
        let mut table = open_in_new_session(&hook_uri).await;
        let compaction = table.manifest.version;
        match racing {
            Racing::Overlay | Racing::OverlayThenDelete => {
                let fragment = fragment_of(&hook_uri, 0).await as u64;
                let mut table = overlay_val(table, fragment, 999).await;
                if matches!(racing, Racing::OverlayThenDelete) {
                    table.delete("id = 0").await.unwrap();
                }
            }
            Racing::UpdateInPlace => update_in_place(table, vec![0], vec![999]).await,
            Racing::FoldOverlay => {
                let fragment = fragment_of(&hook_uri, 0).await as u64;
                let mut table = overlay_val(table, fragment, 999).await;
                compact_files(&mut table, folding_compaction(2), None)
                    .await
                    .unwrap();
            }
            Racing::UpdateAndCleanUpCompaction => {
                update_in_place(table, vec![0], vec![999]).await;
                clean_up_versions(&hook_uri, vec![compaction]).await;
            }
            Racing::RemapAndTrim => {
                remapping::remap_column_index(&mut table, &["id"], Some("id_idx".into()))
                    .await
                    .unwrap();
                cleanup_frag_reuse_index(&mut table).await.unwrap();
            }
        }
    });
    let (mut builder, race) = builder_racing(&uri, hook).await;
    let mut table = open_in_new_session(&uri).await;
    compact_files(&mut table, deferred_compaction(2), None)
        .await
        .unwrap();

    build_index(&mut builder, "val", "val_idx", false)
        .await
        .unwrap();

    assert_eq!(race.attempts.load(Ordering::SeqCst), 2);
    assert_lookups_match_scan(&uri, probes(24, [999])).await;
    if matches!(racing, Racing::RemapAndTrim) {
        // Nothing translates the trimmed groups any more, so the index covers
        // no live fragment and their rows are scanned.
        let live = live_fragments(&uri).await;
        assert!(coverage(&uri, "val_idx").await.is_disjoint(&live));
    } else {
        let withdrawn =
            (!matches!(racing, Racing::Overlay | Racing::OverlayThenDelete)).then_some(0);
        assert_covers_all_but_the_fragment_of(&uri, withdrawn).await;
    }
}

/// A remap changes addresses without refreshing indexed values. An overlay
/// racing its publication must survive as either invalidation or a retry.
#[tokio::test]
async fn test_remap_publication_races_overlay() {
    let dir = TempStrDir::default();
    let uri = dir.as_str().to_string();
    let mut table = indexed_table(&uri, 4).await;
    build_index(&mut table, "val", "val_idx", false)
        .await
        .unwrap();
    compact_files(&mut table, deferred_compaction(2), None)
        .await
        .unwrap();
    let hook_uri = uri.clone();
    let hook: Hook = Box::pin(async move {
        let table = open_in_new_session(&hook_uri).await;
        let fragment = fragment_of(&hook_uri, 0).await as u64;
        overlay_val(table, fragment, 999).await;
    });
    let (mut remapper, race) = builder_racing(&uri, hook).await;
    let result =
        remapping::remap_column_index(&mut remapper, &["val"], Some("val_idx".into())).await;
    assert!(race.attempts.load(Ordering::SeqCst) >= 1);
    if let Err(error) = result {
        assert!(matches!(error, Error::RetryableCommitConflict { .. }));
        assert!(error.to_string().contains("conflict"));
    }
    let mut current = open_in_new_session(&uri).await;
    let published = current.clone();
    assert_lookups_match_scan(&uri, probes(24, [999])).await;
    remapping::remap_column_index(&mut current, &["val"], Some("val_idx".into()))
        .await
        .unwrap();
    assert_lookups_match_scan(&uri, probes(24, [999])).await;
    for snapshot in [&published, &current] {
        let index = snapshot
            .load_index_by_name("val_idx")
            .await
            .unwrap()
            .unwrap();
        for fragment in snapshot.fragments().iter() {
            for overlay in &fragment.overlays {
                // Remapping never reads current values. If its watermark
                // passes this overlay, it must withdraw the fragment.
                assert!(
                    !index
                        .fragment_bitmap
                        .as_ref()
                        .unwrap()
                        .contains(fragment.id as u32)
                        || index.dataset_version < overlay.committed_version
                );
            }
        }
    }
}

/// A retry keeps what the first attempt pruned for an update, even once the
/// update's version is cleaned up. No compaction is involved.
#[tokio::test]
async fn test_index_retry_keeps_pruning_for_a_cleaned_up_update() {
    let dir = TempStrDir::default();
    let uri = dir.as_str().to_string();
    let table = indexed_table(&uri, 2).await;
    table
        .tags()
        .create("index-build", table.manifest.version)
        .await
        .unwrap();
    let hook_uri = uri.clone();
    let hook: Hook = Box::pin(async move {
        let mut table = open_in_new_session(&hook_uri).await;
        let update = table.manifest.version;
        table.update_config([("racing", "true")]).await.unwrap();
        clean_up_versions(&hook_uri, vec![update]).await;
    });
    let (mut builder, race) = builder_racing(&uri, hook).await;
    update_in_place(open_in_new_session(&uri).await, vec![0], vec![999]).await;

    build_index(&mut builder, "val", "val_idx", false)
        .await
        .unwrap();

    assert_eq!(race.attempts.load(Ordering::SeqCst), 2);
    assert_lookups_match_scan(&uri, probes(12, [999])).await;
}

#[derive(Clone, Copy, Debug)]
enum Gap {
    /// The compaction's own version, in the build's window.
    HidesTheCompaction,
    /// A version before the compaction, which stays visible.
    BeforeTheCompaction,
    /// An in-place update of the compaction's sources, before it.
    HidesAnUpdateBeforeTheCompaction,
    /// A version in the window; the compaction came before the build.
    AfterACompactionBeforeTheBuild,
    /// A version in the window; the table never compacted.
    NoFragmentReuseIndex,
}

/// When the index covers a recorded compaction's sources, a cleaned-up version
/// anywhere in its window could hide a change to them before the compaction
/// read them, or to its output after, so the commit is refused. A gap commits
/// when the index covers no such sources, as without the fragment reuse index.
#[rstest]
#[case::hides_the_compaction(Gap::HidesTheCompaction, false)]
#[case::before_the_compaction(Gap::BeforeTheCompaction, false)]
#[case::hides_an_update_before_the_compaction(Gap::HidesAnUpdateBeforeTheCompaction, false)]
#[case::after_a_compaction_before_the_build(Gap::AfterACompactionBeforeTheBuild, true)]
#[case::no_fragment_reuse_index(Gap::NoFragmentReuseIndex, true)]
#[tokio::test]
async fn test_index_over_a_cleaned_up_version(#[case] gap: Gap, #[case] commits: bool) {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let mut table = indexed_table(uri, 2).await;
    if matches!(gap, Gap::HidesAnUpdateBeforeTheCompaction) {
        // An index on `spare`, which the update leaves alone, still covers
        // the updated fragments, so the compaction defers its remap for them.
        build_index(&mut table, "spare", "spare_idx", false)
            .await
            .unwrap();
    }
    if matches!(gap, Gap::AfterACompactionBeforeTheBuild) {
        compact_files(&mut table, deferred_compaction(2), None)
            .await
            .unwrap();
    }
    table
        .tags()
        .create("index-build", table.manifest.version)
        .await
        .unwrap();
    let mut builder = open_in_new_session(uri).await;
    let mut gone = None;
    if matches!(gap, Gap::HidesAnUpdateBeforeTheCompaction) {
        // Rows 0 and 6, one in each fragment the compaction then merges.
        update_in_place(table, vec![0, 6], vec![999, 60]).await;
        table = open_in_new_session(uri).await;
        gone = Some(table.manifest.version);
    } else if !matches!(gap, Gap::HidesTheCompaction) {
        table.update_config([("first", "true")]).await.unwrap();
        gone = Some(table.manifest.version);
    }
    if matches!(
        gap,
        Gap::HidesTheCompaction | Gap::BeforeTheCompaction | Gap::HidesAnUpdateBeforeTheCompaction
    ) {
        compact_files(&mut table, deferred_compaction(2), None)
            .await
            .unwrap();
        if matches!(gap, Gap::HidesTheCompaction) {
            gone = Some(table.manifest.version);
        }
    }
    if !matches!(gap, Gap::HidesAnUpdateBeforeTheCompaction) {
        update_in_place(table, vec![0], vec![999]).await;
    }
    clean_up_versions(uri, vec![gone.unwrap()]).await;

    let result = build_index(&mut builder, "val", "val_idx", false).await;
    if commits {
        result.unwrap();
        assert_lookups_match_scan(uri, probes(12, [999])).await;
    } else {
        assert_retryable(result);
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Op {
    Append,
    Delete,
    UpdateInPlace,
    Overlay,
    Compact,
    CompactFoldingOverlays,
    AddColumn,
    /// The remap job: remap `id_idx`, then trim the fragment reuse index.
    RemapAndTrim,
}

/// Writes from other processes. Appended ids count up with `val = id * 10`,
/// updates set `val` from 1_000_001 and overlays from 2_000_001.
struct Workload {
    uri: String,
    rng: Mutex<u64>,
    next_id: AtomicI32,
    updates: AtomicI32,
    overlays: AtomicI32,
}

impl Workload {
    fn new(uri: &str, seed: u64, rows: i32) -> Self {
        Self {
            uri: uri.to_string(),
            rng: Mutex::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1),
            next_id: rows.into(),
            updates: 0.into(),
            overlays: 0.into(),
        }
    }

    fn next(&self, bound: u64) -> u64 {
        let mut rng = self.rng.lock().unwrap();
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        *rng % bound
    }

    /// `len` operations drawn from `kinds`.
    fn draw(&self, kinds: &[Op], len: usize) -> Vec<Op> {
        (0..len)
            .map(|_| kinds[self.next(kinds.len() as u64) as usize])
            .collect()
    }

    async fn run(&self, ops: Vec<Op>) {
        for op in ops {
            let mut table = open_in_new_session(&self.uri).await;
            match op {
                Op::Append => {
                    let first = self.next_id.fetch_add(ROWS_PER_FRAGMENT, Ordering::SeqCst);
                    let ids = (first..first + ROWS_PER_FRAGMENT).collect::<Vec<_>>();
                    let rows = ids.len();
                    let schema = Arc::new(ArrowSchema::from(table.schema()));
                    let columns = schema
                        .fields()
                        .iter()
                        .map(|field| match field.name().as_str() {
                            "id" => Arc::new(Int32Array::from(ids.clone())) as ArrayRef,
                            "val" => {
                                Arc::new(Int32Array::from_iter_values(ids.iter().map(|id| id * 10)))
                            }
                            "spare" => Arc::new(Int32Array::from(vec![42; rows])),
                            _ => arrow_array::new_null_array(field.data_type(), rows),
                        })
                        .collect();
                    let batch = RecordBatch::try_new(schema, columns).unwrap();
                    let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
                    table.append(reader, None).await.unwrap();
                }
                Op::Delete => {
                    let filter = format!("id % 11 = {}", self.next(11));
                    table.delete(&filter).await.unwrap();
                }
                Op::UpdateInPlace => {
                    let mut ids = Vec::new();
                    while ids.len() < 3 {
                        let id = self.next(self.next_id.load(Ordering::SeqCst) as u64) as i32;
                        if !ids.contains(&id) {
                            ids.push(id);
                        }
                    }
                    let vals = ids
                        .iter()
                        .map(|_| 1_000_001 + self.updates.fetch_add(1, Ordering::SeqCst))
                        .collect();
                    update_in_place(table, ids, vals).await;
                }
                Op::Overlay => {
                    let fragments = table.fragments();
                    let fragment = fragments[self.next(fragments.len() as u64) as usize].id;
                    let value = 2_000_001 + self.overlays.fetch_add(1, Ordering::SeqCst);
                    overlay_val(table, fragment, value).await;
                }
                Op::Compact | Op::CompactFoldingOverlays => {
                    let fragments_per_group = 2 + self.next(3) as i32;
                    let options = if op == Op::Compact {
                        deferred_compaction(fragments_per_group)
                    } else {
                        folding_compaction(fragments_per_group)
                    };
                    compact_files(&mut table, options, None).await.unwrap();
                }
                Op::AddColumn => {
                    let name = format!("extra_{}", table.manifest.version);
                    table
                        .add_columns(
                            crate::dataset::NewColumnTransform::SqlExpressions(vec![(
                                name,
                                "CAST(NULL AS INT)".into(),
                            )]),
                            None,
                            None,
                        )
                        .await
                        .unwrap();
                }
                Op::RemapAndTrim => {
                    if table.frag_reuse_index().await.unwrap().is_some() {
                        remapping::remap_column_index(&mut table, &["id"], Some("id_idx".into()))
                            .await
                            .unwrap();
                        cleanup_frag_reuse_index(&mut table).await.unwrap();
                    }
                }
            }
        }
    }

    fn probes(&self) -> Vec<i32> {
        let updates = self.updates.load(Ordering::SeqCst);
        let overlays = self.overlays.load(Ordering::SeqCst);
        probes(self.next_id.load(Ordering::SeqCst), [])
            .into_iter()
            .chain((1..=updates).map(|n| 1_000_000 + n))
            .chain((1..=overlays).map(|n| 2_000_000 + n))
            .collect()
    }
}

/// Builds `val_idx` in another process while a seeded workload drawn from
/// `kinds` runs, part of it during the first commit attempt. Returns whether
/// the index committed; when it did, every lookup matches a scan.
async fn index_under_workload(seed: u64, kinds: &[Op], rebuild: bool) -> bool {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let mut table = indexed_table(uri, 12).await;
    if rebuild {
        build_index(&mut table, "val", "val_idx", false)
            .await
            .unwrap();
    }
    let workload = Arc::new(Workload::new(uri, seed, 12 * ROWS_PER_FRAGMENT));
    let before = workload.draw(kinds, 6);
    let during = workload.draw(kinds, 3);
    let racing = workload.clone();
    let (mut builder, _) =
        builder_racing(uri, Box::pin(async move { racing.run(during).await })).await;

    Box::pin(workload.run(before.clone())).await;
    match build_index(&mut builder, "val", "val_idx", rebuild).await {
        Ok(()) => {
            assert_lookups_match_scan(uri, workload.probes()).await;
            true
        }
        Err(Error::RetryableCommitConflict { .. }) => false,
        Err(error) => panic!("seed {seed} {before:?}: {error}"),
    }
}

/// Full rebuilds while other processes write, overlay, add columns and run
/// deferred compactions, before and during the commit: every rebuild commits.
#[tokio::test]
async fn test_rebuild_commits_under_writes_and_deferred_compactions() {
    use Op::*;
    let kinds = [
        Append,
        Delete,
        UpdateInPlace,
        Overlay,
        Compact,
        Compact,
        CompactFoldingOverlays,
        AddColumn,
    ];
    for seed in 0..4 {
        assert!(
            Box::pin(index_under_workload(seed, &kinds, true)).await,
            "seed {seed}: the rebuild retried"
        );
    }
}

/// With the remap job trimming records, a new index may retry, but whenever it
/// commits every lookup matches a scan.
#[tokio::test]
async fn test_index_under_the_remap_job_is_correct_or_retries() {
    use Op::*;
    let kinds = [
        Append,
        Delete,
        UpdateInPlace,
        Overlay,
        Compact,
        Compact,
        CompactFoldingOverlays,
        RemapAndTrim,
    ];
    let mut committed = 0;
    for seed in 0..4 {
        if Box::pin(index_under_workload(seed, &kinds, false)).await {
            committed += 1;
        }
    }
    assert!(committed >= 2, "only {committed} of 4 seeds committed");
}

/// An index on `s.x`, where `s` is a packed struct, built before a deferred
/// compaction: rewriting `s` in place on the compaction's output rewrites one
/// physical column for the parent, and must still withdraw the child index's
/// coverage of the fragments that output came from.
#[tokio::test]
async fn test_index_on_a_packed_child_withdraws_a_rewritten_parent() {
    use arrow_array::StructArray;
    use arrow_schema::Fields;
    use lance_encoding::constants::PACKED_STRUCT_META_KEY;

    let children = Fields::from(vec![ArrowField::new("x", DataType::Int32, false)]);
    let mut packed = ArrowField::new("s", DataType::Struct(children.clone()), false);
    packed.set_metadata(std::collections::HashMap::from([(
        PACKED_STRUCT_META_KEY.to_string(),
        "true".to_string(),
    )]));
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("spare", DataType::Int32, false),
        packed.clone(),
    ]));
    let ids = Arc::new(Int32Array::from_iter_values(0..12)) as ArrayRef;
    let xs = Arc::new(StructArray::new(children.clone(), vec![ids.clone()], None)) as ArrayRef;
    let batch = RecordBatch::try_new(schema.clone(), vec![ids.clone(), ids, xs]).unwrap();
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let mut table = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS_PER_FRAGMENT as usize,
            data_storage_version: Some(LanceFileVersion::V2_1),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    build_index(&mut table, "id", "id_idx", false)
        .await
        .unwrap();
    let mut builder = open_in_new_session(uri).await;
    compact_files(&mut table, deferred_compaction(2), None)
        .await
        .unwrap();

    let patch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            packed,
        ])),
        vec![
            Arc::new(Int32Array::from(vec![3])) as ArrayRef,
            Arc::new(StructArray::new(
                children,
                vec![Arc::new(Int32Array::from(vec![333])) as ArrayRef],
                None,
            )) as ArrayRef,
        ],
    )
    .unwrap();
    MergeInsertBuilder::try_new(Arc::new(table), vec!["id".into()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .try_build()
        .unwrap()
        .execute_batches(vec![patch])
        .await
        .unwrap();

    build_index(&mut builder, "s.x", "x_idx", false)
        .await
        .unwrap();

    let dataset = open_in_new_session(uri).await;
    for (filter, expected) in [("s.x = 333", 1), ("s.x = 3", 0)] {
        let mut scan = dataset.scan();
        scan.filter(filter).unwrap().use_scalar_index(false);
        assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), expected);
        assert_eq!(
            dataset.count_rows(Some(filter.into())).await.unwrap(),
            expected,
            "{filter} through the index"
        );
    }
}

/// The distributed index flow: a builder pinned to one version stages a
/// segment per fragment, merges them at that version, and commits after
/// another process ran deferred compactions.
#[rstest]
#[case::untouched(false)]
#[case::updated_after_compaction(true)]
#[tokio::test]
async fn test_staged_index_commits_past_a_deferred_compaction(#[case] update: bool) {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let table = indexed_table(uri, 4).await;
    let pinned_version = table.manifest.version;
    let mut builder = open_in_new_session(uri)
        .await
        .checkout_version(pinned_version)
        .await
        .unwrap();
    let mut staged = Vec::new();
    for fragment in 0..4 {
        staged.push(
            builder
                .create_index_builder(&["val"], IndexType::BTree, &ScalarIndexParams::default())
                .name("val_idx".to_string())
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    let merged = builder.merge_existing_index_segments(staged).await.unwrap();

    let mut table = open_in_new_session(uri).await;
    compact_files(&mut table, deferred_compaction(2), None)
        .await
        .unwrap();
    if update {
        update_in_place(table, vec![0], vec![999]).await;
    }

    builder
        .commit_existing_index_segments("val_idx", "val", vec![merged])
        .await
        .unwrap();

    assert_lookups_match_scan(uri, probes(24, [999])).await;
    let expected = if update { Some(0) } else { None };
    assert_covers_all_but_the_fragment_of(uri, expected).await;
}

fn packed_parent_field() -> (ArrowField, Fields) {
    use lance_encoding::constants::PACKED_STRUCT_META_KEY;

    let children = Fields::from(vec![ArrowField::new("x", DataType::Int32, false)]);
    let mut packed = ArrowField::new("s", DataType::Struct(children.clone()), false);
    packed.set_metadata(std::collections::HashMap::from([(
        PACKED_STRUCT_META_KEY.to_string(),
        "true".to_string(),
    )]));
    (packed, children)
}

async fn packed_parent_dataset(uri: &str) -> Dataset {
    let (packed, children) = packed_parent_field();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("spare", DataType::Int32, false),
        packed,
    ]));
    let ids = Arc::new(Int32Array::from_iter_values(0..12)) as ArrayRef;
    let xs = Arc::new(StructArray::new(children, vec![ids.clone()], None)) as ArrayRef;
    let batch = RecordBatch::try_new(schema.clone(), vec![ids.clone(), ids, xs]).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS_PER_FRAGMENT as usize,
            data_storage_version: Some(LanceFileVersion::V2_1),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    build_index(&mut dataset, "id", "id_idx", false)
        .await
        .unwrap();
    dataset
}

async fn commit_data_replacement(uri: &str, column: &str, values: ArrayRef) {
    let table = open_in_new_session(uri).await;
    let schema = table.schema().project(&[column]).unwrap();
    let batch = RecordBatch::try_new(Arc::new(ArrowSchema::from(&schema)), vec![values]).unwrap();
    let replacement = table.get_fragments()[0]
        .write_columns(futures::stream::iter([Ok(batch)]), &schema)
        .await
        .unwrap();
    assert_eq!(
        replacement.1.fields.as_ref(),
        &[table.schema().field(column).unwrap().id]
    );
    let read_version = table.manifest.version;
    Dataset::commit(
        crate::dataset::WriteDestination::Dataset(Arc::new(table)),
        Operation::DataReplacement {
            replacements: vec![replacement],
            data_change: true,
        },
        Some(read_version),
        None,
        None,
        Arc::new(Default::default()),
        false,
    )
    .await
    .unwrap();
}

async fn replace_packed_parent(uri: &str, children: Fields) {
    let values = Arc::new(StructArray::new(
        children,
        vec![Arc::new(Int32Array::from_iter_values(
            (0..ROWS_PER_FRAGMENT).map(|id| if id == 3 { 333 } else { id }),
        )) as ArrayRef],
        None,
    )) as ArrayRef;
    commit_data_replacement(uri, "s", values).await;
}

async fn replace_spare(uri: &str) {
    let values = Arc::new(Int32Array::from(vec![99; ROWS_PER_FRAGMENT as usize])) as ArrayRef;
    commit_data_replacement(uri, "spare", values).await;
}

async fn count_filter_rows(dataset: &Dataset, filter: &str, use_index: bool) -> usize {
    let mut scan = dataset.scan();
    scan.use_scalar_index(use_index).filter(filter).unwrap();
    scan.try_into_batch().await.unwrap().num_rows()
}

#[derive(Clone, Copy, Debug)]
enum PackedChildIndexCase {
    CreateIndex,
    StagedSegment,
    UnrelatedColumn,
}

/// A packed-child index rejects replacements of the parent and accepts a
/// replacement of an unrelated column.
#[rstest]
#[case::create_index(PackedChildIndexCase::CreateIndex)]
#[case::staged_segment(PackedChildIndexCase::StagedSegment)]
#[case::unrelated_column(PackedChildIndexCase::UnrelatedColumn)]
#[tokio::test]
async fn packed_parent_data_replacement_races_have_expected_outcomes(
    #[case] case: PackedChildIndexCase,
) {
    let dir = TempStrDir::default();
    let uri = dir.as_str().to_string();
    let _dataset = packed_parent_dataset(&uri).await;
    let mut builder = open_in_new_session(&uri).await;
    let staged_segment = match case {
        PackedChildIndexCase::StagedSegment => Some(
            builder
                .create_index_builder(&["s.x"], IndexType::BTree, &ScalarIndexParams::default())
                .name("x_idx".into())
                .execute_uncommitted()
                .await
                .unwrap(),
        ),
        _ => None,
    };
    let hook: Hook = match case {
        PackedChildIndexCase::UnrelatedColumn => {
            let hook_uri = uri.clone();
            Box::pin(async move {
                replace_spare(&hook_uri).await;
            })
        }
        _ => {
            let (_, children) = packed_parent_field();
            let hook_uri = uri.clone();
            Box::pin(async move {
                replace_packed_parent(&hook_uri, children).await;
            })
        }
    };
    let (mut publisher, race) = builder_racing(&uri, hook).await;
    let result = match staged_segment {
        Some(segment) => {
            publisher
                .commit_existing_index_segments("x_idx", "s.x", vec![segment])
                .await
        }
        None => publisher
            .create_index(
                &["s.x"],
                IndexType::BTree,
                Some("x_idx".into()),
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .map(|_| ()),
    };
    match (case, result) {
        (PackedChildIndexCase::UnrelatedColumn, Ok(())) => {
            let dataset = open_in_new_session(&uri).await;
            assert!(dataset.load_index_by_name("x_idx").await.unwrap().is_some());
            let indexed_3 = count_filter_rows(&dataset, "s.x = 3", true).await;
            let scanned_3 = count_filter_rows(&dataset, "s.x = 3", false).await;
            assert_eq!(indexed_3, scanned_3);
        }
        (PackedChildIndexCase::UnrelatedColumn, Err(error)) => {
            panic!("unrelated column replacement conflicted: {error:?}")
        }
        (_, Err(error)) => {
            assert!(
                matches!(error, Error::RetryableCommitConflict { .. }),
                "expected RetryableCommitConflict, got: {error:?}"
            );
            assert!(error.to_string().contains("DataReplacement"), "{error}");
            let dataset = open_in_new_session(&uri).await;
            assert!(dataset.load_index_by_name("x_idx").await.unwrap().is_none());
        }
        (case, Ok(())) => {
            let dataset = open_in_new_session(&uri).await;
            let indexed_3 = count_filter_rows(&dataset, "s.x = 3", true).await;
            let scanned_3 = count_filter_rows(&dataset, "s.x = 3", false).await;
            panic!(
                "{case:?} committed over DataReplacement: indexed/scan s.x = 3 = \
                 {indexed_3}/{scanned_3}"
            )
        }
    }
    assert!(race.attempts.load(Ordering::SeqCst) > 0);
}

/// An index build staged over fragments that no committed index covers yet
/// commits past a deferred compaction that rewrites exactly those fragments.
#[rstest]
#[case::merged(true)]
#[case::unmerged(false)]
#[tokio::test]
async fn test_staged_fts_commits_past_a_deferred_compaction_of_unindexed_fragments(
    #[case] merge: bool,
) {
    use lance_index::scalar::InvertedIndexParams;

    fn text_batch(start: i32, rows: i32) -> RecordBatch {
        let ids: Vec<i32> = (start..start + rows).collect();
        let text: Vec<String> = ids.iter().map(|id| format!("doc {id} word{id}")).collect();
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new("text", DataType::Utf8, false),
            ])),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(arrow_array::StringArray::from(text)),
            ],
        )
        .unwrap()
    }
    let dir = TempStrDir::default();
    let uri = dir.as_str();

    // Indexed base fragments of 12 rows: already at the compaction target.
    let batch = text_batch(0, 48);
    let params = WriteParams {
        max_rows_per_file: 12,
        ..Default::default()
    };
    let mut table = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        uri,
        Some(params),
    )
    .await
    .unwrap();
    let fts = InvertedIndexParams::default();
    table
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_idx".into()),
            &fts,
            false,
        )
        .await
        .unwrap();

    // Small unindexed appends.
    let batch = text_batch(1000, 24);
    let params = WriteParams {
        max_rows_per_file: 6,
        ..Default::default()
    };
    table
        .append(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            Some(params),
        )
        .await
        .unwrap();

    // An index build stages a segment over the unindexed fragments.
    let mut builder = open_in_new_session(uri).await;
    let indexed = coverage(uri, "text_idx").await;
    let unindexed: Vec<u32> = builder
        .get_fragments()
        .iter()
        .map(|f| f.id() as u32)
        .filter(|id| !indexed.contains(*id))
        .collect();
    assert_eq!(unindexed.len(), 4);
    let segment = builder
        .create_index_builder(&["text"], IndexType::Inverted, &fts)
        .name("text_idx".to_string())
        .replace(true)
        .fragments(unindexed.clone())
        .execute_uncommitted()
        .await
        .unwrap();
    let segments = if merge {
        vec![
            builder
                .merge_existing_index_segments(vec![segment])
                .await
                .unwrap(),
        ]
    } else {
        vec![segment]
    };

    // A deferred compaction folds exactly those fragments.
    let options = CompactionOptions {
        target_rows_per_fragment: 12,
        defer_index_remap: true,
        ..Default::default()
    };
    let metrics = compact_files(&mut table, options, None).await.unwrap();
    assert_eq!(metrics.fragments_removed, 4);
    let remaining: Vec<u32> = table
        .get_fragments()
        .iter()
        .map(|f| f.id() as u32)
        .collect();
    assert!(unindexed.iter().all(|id| !remaining.contains(id)));

    builder
        .commit_existing_index_segments("text_idx", "text", segments)
        .await
        .unwrap();
}

const VEC_DIM: i32 = 4;

/// Rows `ids` of a table of `id` and a 4-d `vec` that differs per id.
fn vector_rows(ids: Range<i32>) -> RecordBatch {
    let values: Vec<f32> = ids
        .clone()
        .flat_map(|id| {
            let id = id as f32;
            [id, (id * 7.0) % 13.0, (id * 3.0) % 5.0, 1.0]
        })
        .collect();
    let vectors =
        FixedSizeListArray::try_new_from_values(Float32Array::from(values), VEC_DIM).unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("vec", vectors.data_type().clone(), true),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from_iter_values(ids)),
            Arc::new(vectors),
        ],
    )
    .unwrap()
}

/// Appends rows `ids`, in fragments of 8 rows, as one version from another
/// process.
async fn append_vectors(uri: String, ids: Range<i32>) {
    let batch = vector_rows(ids);
    let params = WriteParams {
        mode: WriteMode::Append,
        max_rows_per_file: 8,
        ..Default::default()
    };
    open_in_new_session(&uri)
        .await
        .append(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            Some(params),
        )
        .await
        .unwrap();
}

/// Four fragments that `vec_idx`, a one-partition IVF-flat index, covers, and
/// two unindexed fragments, rows 32 to 47, for a catch-up to index.
async fn vector_table(uri: &str) {
    let batch = vector_rows(0..32);
    let params = WriteParams {
        max_rows_per_file: 8,
        ..Default::default()
    };
    let mut table = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        uri,
        Some(params),
    )
    .await
    .unwrap();
    let centroids = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![0.0; VEC_DIM as usize]),
        VEC_DIM,
    )
    .unwrap();
    let params = VectorIndexParams::with_ivf_flat_params(
        DistanceType::L2,
        IvfBuildParams::try_with_centroids(1, Arc::new(centroids)).unwrap(),
    );
    table
        .create_index(
            &["vec"],
            IndexType::Vector,
            Some("vec_idx".into()),
            &params,
            false,
        )
        .await
        .unwrap();
    append_vectors(uri.to_string(), 32..48).await;
}

/// The fragments some segment of `vec_idx` covers.
async fn vector_coverage(uri: &str) -> RoaringBitmap {
    let dataset = open_in_new_session(uri).await;
    let mut covered = RoaringBitmap::new();
    for segment in dataset.load_indices_by_name("vec_idx").await.unwrap() {
        covered |= segment.fragment_bitmap.clone().unwrap();
    }
    covered
}

/// The ids of the 5 rows nearest `query`, through `vec_idx` or by a flat scan.
async fn nearest_ids(dataset: &Dataset, query: [f32; 4], use_index: bool) -> Vec<i32> {
    let mut scan = dataset.scan();
    scan.nearest("vec", &Float32Array::from(query.to_vec()), 5)
        .unwrap()
        .use_index(use_index)
        .project(&["id"])
        .unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    batch["id"].as_primitive::<Int32Type>().values().to_vec()
}

/// Queries through `vec_idx` find the rows a flat scan finds.
async fn assert_vector_recall(uri: &str, queries: &[[f32; 4]]) {
    let dataset = open_in_new_session(uri).await;
    let (mut found, mut wanted) = (0, 0);
    for query in queries {
        let exact = nearest_ids(&dataset, *query, false).await;
        let indexed = nearest_ids(&dataset, *query, true).await;
        found += indexed.iter().filter(|id| exact.contains(id)).count();
        wanted += exact.len();
    }
    let recall = found as f64 / wanted as f64;
    assert!(recall >= 0.5, "recall {recall} over {queries:?}");
}

const VECTOR_QUERIES: [[f32; 4]; 3] = [
    [3.0, 8.0, 4.0, 1.0],
    [40.0, 2.0, 0.0, 1.0],
    [1003.0, 5.0, 2.0, 1.0],
];

/// The commit of a catch-up's segment loses its race on each of several
/// attempts. Only the first attempt reads every version committed since the
/// build; each retry reads the versions committed since the attempt before.
#[tokio::test]
async fn test_index_commit_retries_read_only_new_versions() {
    const LANDED_DURING_BUILD: i32 = 24;
    const LANDED_PER_ATTEMPT: i32 = 2;
    const LOSING_ATTEMPTS: i32 = 3;
    let dir = TempStrDir::default();
    let uri = dir.as_str().to_string();
    vector_table(&uri).await;
    let hooks = (0..LOSING_ATTEMPTS)
        .map(|attempt| {
            let uri = uri.clone();
            Box::pin(async move {
                for n in 0..LANDED_PER_ATTEMPT {
                    let first = 1_000 + (attempt * LANDED_PER_ATTEMPT + n) * 8;
                    append_vectors(uri.clone(), first..first + 8).await;
                }
            }) as Hook
        })
        .collect();
    let (mut builder, race) = builder_racing_each(&uri, hooks).await;
    for n in 0..LANDED_DURING_BUILD {
        let first = 100 + n * 8;
        append_vectors(uri.clone(), first..first + 8).await;
    }
    builder.table_state.object_store.io_stats_incremental();

    builder
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let reads = race.version_reads.lock().unwrap().clone();
    let context = format!(
        "reads under _versions/ per attempt: {reads:?}; {LANDED_DURING_BUILD} versions landed \
         during the build and {LANDED_PER_ATTEMPT} during each losing attempt"
    );
    assert_eq!(reads.len(), LOSING_ATTEMPTS as usize + 1, "{context}");
    assert!(reads[0] >= LANDED_DURING_BUILD as usize, "{context}");
    let per_attempt = LANDED_PER_ATTEMPT as usize;
    for retry in &reads[1..] {
        assert!(
            *retry <= 6 * per_attempt + 6 && *retry < LANDED_DURING_BUILD as usize,
            "{context}"
        );
    }
    // The catch-up's segment covers the two fragments it was built for.
    let backlog = RoaringBitmap::from_iter([4, 5]);
    assert!(backlog.is_subset(&vector_coverage(&uri).await));
    assert_vector_recall(&uri, &VECTOR_QUERIES).await;
}
