// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! ZoneMap and BloomFilter segments merged through
//! `merge_existing_index_segments` on a table whose retained tagged history
//! names the fragments they cover. These kernels cannot translate row
//! addresses, so a source is merged only when every address its file stores
//! is one the history returns unchanged: an unregistered segment built on the
//! live destinations it declares. Any other source with a translator attached
//! is refused.

use super::*;

use lance_datagen::ArrayGeneratorExt;

/// The index name [`staged_segment`] builds under.
const INDEX: &str = "staged";
const COLUMN: &str = "n";
/// The destinations the stable partition of {0, 1} produces.
const DESTINATIONS: [u32; 2] = [10, 11];
/// The refusal of a source whose addresses would need translation.
const REFUSED: &str = "does not support asynchronous row-ID remapping";

/// Two fragments of four rows: `i` 0..8 and a nullable `n` equal to `i`
/// except on every third row, which is null.
async fn nullable_fixture(uri: &str) -> Dataset {
    lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .col(
            COLUMN,
            lance_datagen::array::step::<Int32Type>().with_nulls(&[false, false, true]),
        )
        .into_dataset(uri, FragmentCount::from(2), FragmentRowCount::from(4))
        .await
        .unwrap()
}

/// A stable partition of {0, 1} into [`DESTINATIONS`], which the retained
/// tagged history names.
async fn partition_sources(mut dataset: Dataset) -> Dataset {
    reserve_fragments(&mut dataset, 20).await;
    let dataset = commit_stable_partition(dataset, &[0, 1], 10).await;
    assert_eq!(
        fri_entry(&dataset).await.unwrap().index_version,
        1,
        "fixture: a tagged history"
    );
    assert_eq!(
        fragment_ids(&dataset),
        DESTINATIONS.to_vec(),
        "fixture: only the destinations are live"
    );
    dataset
}

/// [`nullable_fixture`] after the partition of {0, 1}.
async fn tagged_fixture(uri: &str) -> Dataset {
    partition_sources(nullable_fixture(uri).await).await
}

/// [`tagged_fixture`] with one uncommitted segment per source fragment, both
/// built before the partition.
async fn stale_fixture(
    uri: &str,
    index_type: IndexType,
) -> (Dataset, IndexMetadata, IndexMetadata) {
    let mut dataset = nullable_fixture(uri).await;
    let first = staged_segment(&mut dataset, COLUMN, index_type, vec![0]).await;
    let second = staged_segment(&mut dataset, COLUMN, index_type, vec![1]).await;
    (partition_sources(dataset).await, first, second)
}

/// One uncommitted segment per live fragment, built at the checked-out version.
async fn destination_segments(
    dataset: &mut Dataset,
    index_type: IndexType,
) -> (IndexMetadata, IndexMetadata) {
    let ids = fragment_ids(dataset);
    assert_eq!(ids.len(), 2, "fixture: two live fragments {ids:?}");
    let first = staged_segment(dataset, COLUMN, index_type, vec![ids[0]]).await;
    let second = staged_segment(dataset, COLUMN, index_type, vec![ids[1]]).await;
    (first, second)
}

/// `segment` declaring `fragments` at the checked-out version.
fn declared_as(dataset: &Dataset, segment: &IndexMetadata, fragments: &[u32]) -> IndexMetadata {
    let mut segment = segment.clone();
    segment.fragment_bitmap = Some(fragments.iter().copied().collect());
    segment.dataset_version = dataset.manifest.version;
    segment
}

/// Compacts the live fragments into one, so none of them stays live.
async fn compact_live_fragments(dataset: &mut Dataset) {
    let before = fragment_ids(dataset);
    compact_files(
        dataset,
        CompactionOptions {
            target_rows_per_fragment: 8,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let after = fragment_ids(dataset);
    assert!(
        after.iter().all(|id| !before.contains(id)),
        "fixture: the compaction rewrote {before:?}, live now {after:?}"
    );
}

/// Point predicates over every value of both inputs, and `IS NULL`.
fn predicates() -> Vec<String> {
    let mut predicates: Vec<String> = (0..8).map(|value| format!("{COLUMN} = {value}")).collect();
    predicates.push(format!("{COLUMN} IS NULL"));
    predicates
}

/// Every predicate returns the rows the index-disabled scan returns; when
/// `indexed`, every plan uses the index.
async fn assert_indexed_matches_scan(dataset: &Dataset, indexed: bool) {
    for predicate in predicates() {
        if indexed {
            let plan = dataset
                .scan()
                .filter(&predicate)
                .unwrap()
                .explain_plan(false)
                .await
                .unwrap();
            assert!(plan.contains(&format!("@{INDEX}(")), "{predicate}: {plan}");
        }
        assert_eq!(
            values(dataset, Some(&predicate), true).await,
            values(dataset, Some(&predicate), false).await,
            "{predicate}"
        );
    }
}

async fn assert_refused(dataset: &Dataset, sources: Vec<IndexMetadata>) {
    let error = dataset
        .merge_existing_index_segments(sources)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }), "{error}");
    assert!(error.to_string().contains(REFUSED), "{error}");
}

async fn commit_and_reopen(dataset: &mut Dataset, uri: &str, merged: &IndexMetadata) -> Dataset {
    dataset
        .commit_existing_index_segments(INDEX, COLUMN, vec![merged.clone()])
        .await
        .unwrap();
    let dataset = Dataset::open(uri).await.unwrap();
    assert_eq!(stored_segment(&dataset, INDEX).await.uuid, merged.uuid);
    dataset
}

#[tokio::test]
#[serial_test::serial(frag_reuse_maintenance)]
async fn zonemap_refresh_beside_a_staged_destination() {
    let dir = TempStrDir::default();
    let mut dataset = nullable_fixture(dir.as_str()).await;
    let old = staged_segment(&mut dataset, COLUMN, IndexType::ZoneMap, vec![0]).await;

    // Overlays must precede tagging. Partition only the other fragment.
    let mut writer = dataset
        .get_fragment(0)
        .unwrap()
        .write_overlay(&dataset.schema().project(&[COLUMN]).unwrap())
        .await
        .unwrap();
    let batch = arrow_array::record_batch!(("_rowaddr", UInt64, [2_u64]), ("n", Int32, [Some(99)]))
        .unwrap();
    writer.write_batch(&batch).await.unwrap();
    let group = writer.finish().await.unwrap().unwrap();
    dataset
        .apply_commit(
            Transaction::new(
                dataset.version_id(),
                Operation::DataOverlay {
                    groups: vec![group],
                },
                None,
            ),
            &Default::default(),
            &Default::default(),
        )
        .await
        .unwrap();
    reserve_fragments(&mut dataset, 20).await;
    let mut dataset = commit_stable_partition(dataset, &[1], 10).await;
    let live = staged_segment(&mut dataset, COLUMN, IndexType::ZoneMap, vec![10, 11]).await;

    let merged = dataset
        .merge_existing_index_segments(vec![old, live])
        .await
        .unwrap();
    assert_eq!(
        merged.fragment_bitmap,
        Some(RoaringBitmap::from_iter([0, 10, 11]))
    );
    let dataset = commit_and_reopen(&mut dataset, dir.as_str(), &merged).await;
    assert_eq!(values(&dataset, Some("n = 99"), true).await, vec![2]);
    assert_indexed_matches_scan(&dataset, true).await;
}

#[rstest::rstest]
#[case::zonemap(IndexType::ZoneMap)]
#[case::bloomfilter(IndexType::BloomFilter)]
#[tokio::test]
#[serial_test::serial(frag_reuse_maintenance)]
async fn segments_on_destinations_merge_and_serve_queries(#[case] index_type: IndexType) {
    let dir = TempStrDir::default();
    let mut dataset = tagged_fixture(dir.as_str()).await;
    let (first, second) = destination_segments(&mut dataset, index_type).await;

    let merged = dataset
        .merge_existing_index_segments(vec![first.clone(), second.clone()])
        .await
        .unwrap();
    assert_ne!(merged.uuid, first.uuid);
    assert_ne!(merged.uuid, second.uuid);
    assert_eq!(
        merged.fragment_bitmap.as_ref().unwrap(),
        &RoaringBitmap::from_iter(DESTINATIONS)
    );
    assert_eq!(merged.dataset_version, dataset.manifest.version);
    assert_eq!(
        transition_count(&dataset).await,
        1,
        "the merge leaves the history in place"
    );

    let dataset = commit_and_reopen(&mut dataset, dir.as_str(), &merged).await;
    assert_indexed_matches_scan(&dataset, true).await;
}

/// One segment over both destinations merges on its own.
#[rstest::rstest]
#[case::zonemap(IndexType::ZoneMap)]
#[case::bloomfilter(IndexType::BloomFilter)]
#[tokio::test]
#[serial_test::serial(frag_reuse_maintenance)]
async fn one_segment_on_destinations_merges_alone(#[case] index_type: IndexType) {
    let dir = TempStrDir::default();
    let mut dataset = tagged_fixture(dir.as_str()).await;
    let segment = staged_segment(&mut dataset, COLUMN, index_type, DESTINATIONS.to_vec()).await;

    let merged = dataset
        .merge_existing_index_segments(vec![segment])
        .await
        .unwrap();
    assert_eq!(
        merged.fragment_bitmap.as_ref().unwrap(),
        &RoaringBitmap::from_iter(DESTINATIONS)
    );

    let dataset = commit_and_reopen(&mut dataset, dir.as_str(), &merged).await;
    assert_indexed_matches_scan(&dataset, true).await;
}

/// A segment on one destination claims that destination only; the rows of
/// the other are still found by the scan.
#[rstest::rstest]
#[case::zonemap(IndexType::ZoneMap)]
#[case::bloomfilter(IndexType::BloomFilter)]
#[tokio::test]
#[serial_test::serial(frag_reuse_maintenance)]
async fn segment_on_one_destination_claims_only_that_destination(#[case] index_type: IndexType) {
    let dir = TempStrDir::default();
    let mut dataset = tagged_fixture(dir.as_str()).await;
    let (first, _) = destination_segments(&mut dataset, index_type).await;

    let merged = dataset
        .merge_existing_index_segments(vec![first])
        .await
        .unwrap();
    assert_eq!(
        merged.fragment_bitmap.as_ref().unwrap(),
        &RoaringBitmap::from_iter([DESTINATIONS[0]])
    );

    let dataset = commit_and_reopen(&mut dataset, dir.as_str(), &merged).await;
    let unclaimed: Vec<i32> = row_addrs_by_i(&dataset)
        .await
        .into_iter()
        .filter(|(_, addr)| *addr >> 32 == u64::from(DESTINATIONS[1]))
        .map(|(i, _)| i)
        .collect();
    let mut found_unclaimed = false;
    for predicate in predicates() {
        let indexed = values(&dataset, Some(&predicate), true).await;
        assert_eq!(
            indexed,
            values(&dataset, Some(&predicate), false).await,
            "{predicate}"
        );
        found_unclaimed |= indexed.iter().any(|i| unclaimed.contains(i));
    }
    assert!(
        found_unclaimed,
        "a row of the unclaimed destination matched"
    );
}

/// The index that pins a retained transition is replaced by a merge of
/// segments on the destinations, and the ordinary trim then releases the
/// transition.
#[rstest::rstest]
#[case::zonemap(IndexType::ZoneMap)]
#[case::bloomfilter(IndexType::BloomFilter)]
#[tokio::test]
#[serial_test::serial(frag_reuse_maintenance)]
async fn merge_replacing_the_pinning_index_releases_the_transition(#[case] index_type: IndexType) {
    let dir = TempStrDir::default();
    let mut dataset = nullable_fixture(dir.as_str()).await;
    let p = staged_segment(&mut dataset, COLUMN, index_type, vec![0]).await;
    let q = staged_segment(&mut dataset, COLUMN, index_type, vec![1]).await;
    dataset
        .commit_existing_index_segments(INDEX, COLUMN, vec![p.clone(), q.clone()])
        .await
        .unwrap();
    let mut dataset = partition_sources(dataset).await;

    cleanup_frag_reuse_index(&mut dataset).await.unwrap();
    assert_eq!(
        transition_count(&dataset).await,
        1,
        "the committed index pins the transition"
    );

    let (first, second) = destination_segments(&mut dataset, index_type).await;
    let merged = dataset
        .merge_existing_index_segments(vec![first, second])
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments(INDEX, COLUMN, vec![merged.clone()])
        .await
        .unwrap();

    let stored = stored_segments(&dataset, INDEX).await;
    assert_eq!(
        stored
            .iter()
            .map(|segment| segment.uuid)
            .collect::<Vec<_>>(),
        vec![merged.uuid],
        "the merged segment replaces {} and {}",
        p.uuid,
        q.uuid
    );
    assert_eq!(
        stored[0].fragment_bitmap.as_ref().unwrap(),
        &RoaringBitmap::from_iter(DESTINATIONS)
    );

    cleanup_frag_reuse_index(&mut dataset).await.unwrap();
    assert_eq!(
        transition_count(&dataset).await,
        0,
        "the rebuilt index releases the transition"
    );

    let dataset = Dataset::open(dir.as_str()).await.unwrap();
    assert_indexed_matches_scan(&dataset, true).await;
}

#[derive(Clone, Copy, Debug)]
enum LaterChange {
    Delete,
    Compaction,
}

/// A merged segment committed after a later change to the fragments it
/// covers answers what the scan answers on the latest version.
#[rstest::rstest]
#[case::zonemap_delete(IndexType::ZoneMap, LaterChange::Delete)]
#[case::zonemap_compaction(IndexType::ZoneMap, LaterChange::Compaction)]
#[case::bloomfilter_delete(IndexType::BloomFilter, LaterChange::Delete)]
#[case::bloomfilter_compaction(IndexType::BloomFilter, LaterChange::Compaction)]
#[tokio::test]
#[serial_test::serial(frag_reuse_maintenance)]
async fn merge_committed_after_a_later_change_matches_the_scan(
    #[case] index_type: IndexType,
    #[case] change: LaterChange,
) {
    let dir = TempStrDir::default();
    let mut dataset = tagged_fixture(dir.as_str()).await;
    let (first, second) = destination_segments(&mut dataset, index_type).await;
    let merged = dataset
        .merge_existing_index_segments(vec![first, second])
        .await
        .unwrap();

    match change {
        // One row in each destination.
        LaterChange::Delete => {
            dataset.delete("i = 0 OR i = 3").await.unwrap();
        }
        LaterChange::Compaction => compact_live_fragments(&mut dataset).await,
    }

    let mut dataset = Dataset::open(dir.as_str()).await.unwrap();
    dataset
        .commit_existing_index_segments(INDEX, COLUMN, vec![merged])
        .await
        .unwrap();
    let dataset = Dataset::open(dir.as_str()).await.unwrap();
    assert_indexed_matches_scan(&dataset, false).await;
}

/// Segments built before the partition, declared on the sources they were
/// built on: replay carries them to the merge, whose kernel finds their
/// stored addresses in retired fragments.
#[rstest::rstest]
#[case::zonemap(IndexType::ZoneMap)]
#[case::bloomfilter(IndexType::BloomFilter)]
#[tokio::test]
#[serial_test::serial(frag_reuse_maintenance)]
async fn segments_built_before_the_partition_are_refused(#[case] index_type: IndexType) {
    let dir = TempStrDir::default();
    let (dataset, first, second) = stale_fixture(dir.as_str(), index_type).await;
    assert_refused(&dataset, vec![first, second]).await;
}

/// The same segments presented as built now on the destinations: the
/// metadata passes, the stored addresses do not.
#[rstest::rstest]
#[case::zonemap(IndexType::ZoneMap)]
#[case::bloomfilter(IndexType::BloomFilter)]
#[tokio::test]
#[serial_test::serial(frag_reuse_maintenance)]
async fn segments_built_before_the_partition_presented_as_current_are_refused(
    #[case] index_type: IndexType,
) {
    let dir = TempStrDir::default();
    let (dataset, first, second) = stale_fixture(dir.as_str(), index_type).await;
    let first = declared_as(&dataset, &first, &[DESTINATIONS[0]]);
    let second = declared_as(&dataset, &second, &[DESTINATIONS[1]]);
    assert_refused(&dataset, vec![first, second]).await;
}

/// A segment built before the partition on {0} beside one built after it on
/// {10}. The ZoneMap merge opens every source and refuses the old one; the
/// BloomFilter merge does not open a source left with no coverage, so it
/// merges the new one alone.
#[rstest::rstest]
#[case::zonemap(IndexType::ZoneMap)]
#[case::bloomfilter(IndexType::BloomFilter)]
#[tokio::test]
#[serial_test::serial(frag_reuse_maintenance)]
async fn old_and_new_segments_together(#[case] index_type: IndexType) {
    let dir = TempStrDir::default();
    let (mut dataset, old, _) = stale_fixture(dir.as_str(), index_type).await;
    let new = staged_segment(&mut dataset, COLUMN, index_type, vec![DESTINATIONS[0]]).await;

    if matches!(index_type, IndexType::ZoneMap) {
        assert_refused(&dataset, vec![old, new]).await;
        return;
    }
    let merged = dataset
        .merge_existing_index_segments(vec![old, new])
        .await
        .unwrap();
    assert_eq!(
        merged.fragment_bitmap.as_ref().unwrap(),
        &RoaringBitmap::from_iter([DESTINATIONS[0]])
    );
    let dataset = commit_and_reopen(&mut dataset, dir.as_str(), &merged).await;
    assert_indexed_matches_scan(&dataset, false).await;
}

/// A segment on {10} declaring {0, 1, 10}: the history derives {10, 11}
/// from the declared sources, more than the segment declares live.
#[rstest::rstest]
#[case::zonemap(IndexType::ZoneMap)]
#[case::bloomfilter(IndexType::BloomFilter)]
#[tokio::test]
#[serial_test::serial(frag_reuse_maintenance)]
async fn segment_declaring_sources_beside_its_destination_is_refused(
    #[case] index_type: IndexType,
) {
    let dir = TempStrDir::default();
    let mut dataset = tagged_fixture(dir.as_str()).await;
    let (first, _) = destination_segments(&mut dataset, index_type).await;
    let over_declared = declared_as(&dataset, &first, &[0, 1, DESTINATIONS[0]]);
    assert_refused(&dataset, vec![over_declared]).await;
}

/// Without a history the same kind of over-declaration claims only the live
/// fragment the segment was built on.
#[rstest::rstest]
#[case::zonemap(IndexType::ZoneMap)]
#[case::bloomfilter(IndexType::BloomFilter)]
#[tokio::test]
async fn over_declaration_without_history_claims_the_built_fragment(#[case] index_type: IndexType) {
    const NOT_LIVE: u32 = 5;
    let dir = TempStrDir::default();
    let mut dataset = nullable_fixture(dir.as_str()).await;
    assert!(
        fri_entry(&dataset).await.is_none(),
        "fixture: no fragment reuse history"
    );
    assert!(!fragment_ids(&dataset).contains(&NOT_LIVE));
    let built = staged_segment(&mut dataset, COLUMN, index_type, vec![0]).await;
    let over_declared = declared_as(&dataset, &built, &[0, NOT_LIVE]);

    let merged = dataset
        .merge_existing_index_segments(vec![over_declared])
        .await
        .unwrap();
    assert_eq!(
        merged.fragment_bitmap.as_ref().unwrap(),
        &RoaringBitmap::from_iter([0u32])
    );
}

/// Segments registered in the manifest keep the refusal, even on the
/// destinations they were built on.
#[rstest::rstest]
#[case::zonemap(IndexType::ZoneMap)]
#[case::bloomfilter(IndexType::BloomFilter)]
#[tokio::test]
#[serial_test::serial(frag_reuse_maintenance)]
async fn registered_segments_on_destinations_are_refused(#[case] index_type: IndexType) {
    let dir = TempStrDir::default();
    let mut dataset = tagged_fixture(dir.as_str()).await;
    let (first, second) = destination_segments(&mut dataset, index_type).await;
    dataset
        .commit_existing_index_segments(INDEX, COLUMN, vec![first, second])
        .await
        .unwrap();
    let registered = stored_segments(&dataset, INDEX).await;
    assert_eq!(registered.len(), 2);
    // Presented at the checked-out version, so no replay runs before the
    // planner sees the registered uuids.
    let presented = registered
        .iter()
        .map(|segment| {
            let fragments: Vec<u32> = segment.fragment_bitmap.as_ref().unwrap().iter().collect();
            declared_as(&dataset, segment, &fragments)
        })
        .collect();
    assert_refused(&dataset, presented).await;
}

/// A segment on {10} after a second partition retired {10, 11}, presented as
/// built now on the new destinations: its stored addresses are in a retired
/// intermediate fragment.
#[rstest::rstest]
#[case::zonemap(IndexType::ZoneMap)]
#[case::bloomfilter(IndexType::BloomFilter)]
#[tokio::test]
#[serial_test::serial(frag_reuse_maintenance)]
async fn segment_on_an_intermediate_destination_is_refused(#[case] index_type: IndexType) {
    let dir = TempStrDir::default();
    let mut dataset = tagged_fixture(dir.as_str()).await;
    let (first, _) = destination_segments(&mut dataset, index_type).await;
    reserve_fragments(&mut dataset, 20).await;
    let dataset = commit_stable_partition(dataset, &[10, 11], 30).await;
    assert_eq!(
        fragment_ids(&dataset),
        vec![30, 31],
        "fixture: only the second destinations are live"
    );
    let presented = declared_as(&dataset, &first, &[30, 31]);
    assert_refused(&dataset, vec![presented]).await;
}

/// Without a fragment reuse history per-fragment segments merge, commit and
/// answer as the scan does.
#[rstest::rstest]
#[case::zonemap(IndexType::ZoneMap)]
#[case::bloomfilter(IndexType::BloomFilter)]
#[tokio::test]
async fn merge_without_history_matches_the_scan(#[case] index_type: IndexType) {
    let dir = TempStrDir::default();
    let mut dataset = nullable_fixture(dir.as_str()).await;
    assert!(
        fri_entry(&dataset).await.is_none(),
        "fixture: no fragment reuse history"
    );
    let (first, second) = destination_segments(&mut dataset, index_type).await;
    let merged = dataset
        .merge_existing_index_segments(vec![first, second])
        .await
        .unwrap();
    assert_eq!(
        merged.fragment_bitmap.as_ref().unwrap(),
        &RoaringBitmap::from_iter([0u32, 1])
    );
    let dataset = commit_and_reopen(&mut dataset, dir.as_str(), &merged).await;
    assert_indexed_matches_scan(&dataset, true).await;
}
