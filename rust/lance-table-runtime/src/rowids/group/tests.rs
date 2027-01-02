// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use lance_table::format::RowIdMeta;
use lance_table::rowids::merged_group::GroupBuilder;

use super::*;
use crate::rowids::get_row_id_index;
use crate::rowids::resolve::resolve_row_ids;
use crate::rowids::test_tables::{
    cold_table, delete, grouped_table, move_row, scattered_id, take_column,
};
use crate::{Table, TableSession};

#[test]
fn group_registry_respects_cache_identity() {
    let session = TableSession::default();
    let first = session.with_cache_identity(Some("first"));
    let second = session.with_cache_identity(Some("second"));
    let first_namespace = first.index_cache().with_key_prefix("memory://").namespace();
    let second_namespace = second
        .index_cache()
        .with_key_prefix("memory://")
        .namespace();

    let sources = vec![InternalCacheKey::from_bytes([0; 16])];
    let key = group_identity(&sources);
    let group = Arc::new(GroupBuilder::sparse(0).finish(sources).unwrap());
    let first_registry = first.row_id_fragment_registry();
    let second_registry = second.row_id_fragment_registry();
    let first_build = first_registry.for_group(first_namespace, key).unwrap();
    let second_build = second_registry.for_group(second_namespace, key).unwrap();
    assert!(!Arc::ptr_eq(&first_build, &second_build));

    first_registry
        .register_group(first_namespace, key, &group)
        .unwrap();
    let live = first_registry.live_groups(first_namespace).unwrap();
    assert_eq!(live.len(), 1);
    assert_eq!(live[0].0, key);
    assert!(Arc::ptr_eq(&live[0].1, &group));
    assert!(
        second_registry
            .live_groups(second_namespace)
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn dense_group_reuses_across_updates_deletes_and_timetravel() {
    // 80 fragments > GROUP_OVERLAP_THRESHOLD (64), 32 rows each -> 2560 rows.
    let table0 = cold_table(grouped_table(80, 32, true).await, 32 << 20, 16 << 20);
    let oracle0 = get_row_id_index(&table0).await.unwrap().unwrap();
    let query: Vec<u64> = vec![0, 5, 5, 42, 1024, 2559, 999_999];

    // Cold build + warm route hit on table0
    let first = resolve_row_ids(table0.view(), &query, true)
        .await
        .unwrap()
        .unwrap();
    let warm = resolve_row_ids(table0.view(), &query, true)
        .await
        .unwrap()
        .unwrap();
    let expected0 = oracle0.get_many(&query).unwrap();
    assert_eq!(first, expected0);
    assert_eq!(warm, expected0);

    // Confirm a MergedSourceGroup is registered and resident
    let groups_v0 = table0
        .state
        .session
        .row_id_fragment_registry()
        .live_groups(table0.state.index_cache.namespace())
        .unwrap();
    assert_eq!(groups_v0.len(), 1);
    let group_ptr = Arc::as_ptr(&groups_v0[0].1);

    // Update row 42 and delete row 5 on a new snapshot sharing the same session
    let mut table1 = table0.clone();
    let position = (0..2560)
        .find(|position| scattered_id(*position, 2560) == 42)
        .unwrap();
    move_row(&mut table1, 42, position).await;
    delete(&mut table1, |position| scattered_id(position, 2560) == 5).await;
    let oracle1 = get_row_id_index(&table1).await.unwrap().unwrap();

    let res1 = resolve_row_ids(table1.view(), &query, true)
        .await
        .unwrap()
        .unwrap();
    let res1_warm = resolve_row_ids(table1.view(), &query, true)
        .await
        .unwrap()
        .unwrap();
    let expected1 = oracle1.get_many(&query).unwrap();
    assert_eq!(res1, expected1);
    assert_eq!(res1_warm, expected1);
    assert_eq!(res1[1], None); // deleted row 5
    assert_eq!(res1[2], None); // duplicate deleted row 5
    assert_ne!(res1[3], expected0[3]); // updated row 42 moved to new fragment

    // Still only ONE MergedSourceGroup shared across table0 and table1!
    let groups_v1 = table1
        .state
        .session
        .row_id_fragment_registry()
        .live_groups(table1.state.index_cache.namespace())
        .unwrap();
    assert_eq!(groups_v1.len(), 1);
    assert_eq!(Arc::as_ptr(&groups_v1[0].1), group_ptr);

    // Time-travel back to table0 still returns original addresses for rows 5 & 42
    let back0 = resolve_row_ids(table0.view(), &query, true)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(back0, expected0);
}

#[tokio::test]
async fn disjoint_spilled_fragments_do_not_build_merged_group() {
    let table = cold_table(grouped_table(80, 32, false).await, 32 << 20, 16 << 20);
    let oracle = get_row_id_index(&table).await.unwrap().unwrap();
    let query = vec![0, 500, 2559, 9999];
    let actual = resolve_row_ids(table.view(), &query, true)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(actual, oracle.get_many(&query).unwrap());
    let groups = table
        .state
        .session
        .row_id_fragment_registry()
        .live_groups(table.state.index_cache.namespace())
        .unwrap();
    assert!(
        groups.is_empty(),
        "disjoint fragments should stay per-fragment"
    );
}

#[tokio::test]
async fn small_cache_or_heavy_deletions_skips_merged_group() {
    let mut table = grouped_table(80, 32, true).await;
    delete(&mut table, |position| scattered_id(position, 2560) % 10 < 8).await; // 80% deleted -> <50% live
    let table = cold_table(table, 32 << 20, 16 << 20);
    let oracle = get_row_id_index(&table).await.unwrap().unwrap();
    let query = vec![8, 9, 18, 19, 0, 1];
    let actual = resolve_row_ids(table.view(), &query, true)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(actual, oracle.get_many(&query).unwrap());
    let groups = table
        .state
        .session
        .row_id_fragment_registry()
        .live_groups(table.state.index_cache.namespace())
        .unwrap();
    assert!(
        groups.is_empty(),
        "heavily deleted cold snapshot should use pruned per-fragment path"
    );
}

#[tokio::test]
async fn eviction_does_not_retain_merged_group_via_route() {
    let table = cold_table(grouped_table(80, 32, true).await, 32 << 20, 16 << 20);
    let _ = resolve_row_ids(table.view(), &[0, 42], true)
        .await
        .unwrap()
        .unwrap();
    let groups = table
        .state
        .session
        .row_id_fragment_registry()
        .live_groups(table.state.index_cache.namespace())
        .unwrap();
    assert_eq!(groups.len(), 1);
    let weak = Arc::downgrade(&groups[0].1);
    drop(groups);

    table.state.index_cache.clear().await;
    assert_eq!(
        weak.strong_count(),
        0,
        "clearing index_cache must release MergedSourceGroup"
    );
    // Subsequent query transparently rebuilds and returns exact results.
    let keys = take_column(&table, &[0, 42], "key").await;
    let keys = keys.as_primitive::<UInt64Type>();
    assert_eq!(keys.values().as_ref(), &[0, 42]);
}

#[tokio::test]
async fn wide_disjoint_multi_range_inline_fragments_are_excluded_from_group() {
    // 65 fragments, each with 17 non-folding Range segments (4,096 rows each,
    // spaced 262,144 > FOLD_GAP apart) interleaved across fragments.
    // Stock `read_row_ids` preserves all 17 segments as `U64Segment::Range`,
    // so all 65 fragments must stay excluded from group admission even in a
    // 64 MiB cache where a dense group (~34.5 MiB) would otherwise fit.
    let num_frags = 65usize;
    let segs_per_frag = 17usize;
    let seg_len = 4096u64;
    // 65 * 4096 = 266_240, so stride 524_288 keeps all 65 fragments' IDs
    // mutually disjoint while spacing each fragment's 17 segments by > FOLD_GAP.
    let stride = 524_288u64; // > FOLD_GAP (65_536) and > num_frags * seg_len
    let rows_per_frag = segs_per_frag * seg_len as usize;

    let mut table = grouped_table(num_frags, 1, false).await;
    let mut fragments = table.manifest().fragments.as_ref().clone();
    let mut max_id = 0u64;
    for (f, frag) in fragments.iter_mut().enumerate() {
        let mut seq = RowIdSequence::new();
        for s in 0..segs_per_frag {
            let start = (s as u64) * stride + (f as u64) * seg_len;
            let end = start + seg_len;
            max_id = max_id.max(end);
            seq.extend(RowIdSequence::from(start..end));
        }
        let encoded = lance_table::rowids::write_row_ids(&seq);
        let inline = lance_table::format::InlineRowIds::from(encoded);
        assert!(
            inline.is_range_only(),
            "17 wide disjoint Range segments must classify as range-only"
        );
        frag.row_id_meta = Some(RowIdMeta::Inline(inline));
        frag.physical_rows = Some(rows_per_frag);
    }
    Arc::make_mut(&mut table.manifest).fragments = Arc::new(fragments);
    Arc::make_mut(&mut table.manifest).next_row_id = max_id;
    let table = cold_table(table, 64 << 20, 16 << 20);

    let query = vec![0, seg_len, stride, stride + 64 * seg_len + 123, max_id - 1];
    let actual = resolve_row_ids(table.view(), &query, true)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        actual,
        vec![
            Some(RowAddress::new_from_parts(0, 0)),
            Some(RowAddress::new_from_parts(1, 0)),
            Some(RowAddress::new_from_parts(0, seg_len as u32)),
            Some(RowAddress::new_from_parts(64, (seg_len + 123) as u32)),
            Some(RowAddress::new_from_parts(64, (rows_per_frag - 1) as u32)),
        ]
    );
    let groups = table
        .state
        .session
        .row_id_fragment_registry()
        .live_groups(table.state.index_cache.namespace())
        .unwrap();
    assert!(
        groups.is_empty(),
        "wide disjoint Range-only fragments must not trigger MergedSourceGroup admission"
    );
}

/// Rows that are far enough apart to be separate ranges.
const FAR: u64 = 1 << 20;

/// Four rows with gaps, so that they are not looked up by arithmetic.
fn sparse(start: u64) -> [u64; 4] {
    [start, start + 1_000, start + 2_000, start + 3_000]
}

/// `table` with exactly these fragments, given as the row IDs of each. Keeps the session, so
/// that it acts as another version of the same table.
fn with_layout(mut table: Table, layout: &[Vec<u64>]) -> Table {
    let template = table.manifest.fragments[0].clone();
    let fragments = (0..)
        .zip(layout)
        .map(|(id, row_ids)| {
            let sequence = RowIdSequence::try_from_iter(row_ids.iter().copied()).unwrap();
            let encoded = lance_table::rowids::write_row_ids(&sequence);
            let mut fragment = template.clone();
            fragment.id = id;
            fragment.row_id_meta = Some(RowIdMeta::Inline(encoded.into()));
            fragment.physical_rows = Some(row_ids.len());
            fragment
        })
        .collect();
    let manifest = Arc::make_mut(&mut table.manifest);
    manifest.fragments = Arc::new(fragments);
    manifest.next_row_id = layout.iter().flatten().max().unwrap() + 1;
    table
}

/// Resolve every row ID in `layout`, and one that is missing, checking the addresses.
async fn check_all(table: &Table, layout: &[Vec<u64>]) {
    let mut row_ids = vec![FAR - 1];
    let mut expected = vec![None];
    for (fragment, ids) in (0..).zip(layout) {
        for (offset, &id) in (0..).zip(ids) {
            row_ids.push(id);
            expected.push(Some(RowAddress::new_from_parts(fragment, offset)));
        }
    }
    let actual = resolve_row_ids(table.view(), &row_ids, true).await;
    assert_eq!(actual.unwrap().unwrap(), expected);
}

async fn grouped_fragments(table: &Table) -> usize {
    let active = cached_route(table.view()).await.unwrap();
    active.group.map_or(0, |(_, group)| group.sources().len())
}

#[tokio::test]
async fn compacted_fragments_are_not_merged() {
    // Every fragment holds rows from both ends of the table, so the bounds of all 80 overlap.
    let layout: Vec<Vec<u64>> = (0..80)
        .map(|fragment| [sparse(fragment * FAR), sparse((200 + fragment) * FAR)].concat())
        .collect();
    let table = cold_table(grouped_table(1, 4, false).await, 32 << 20, 16 << 20);
    let table = with_layout(table, &layout);
    // The first request reads the row IDs, and the second knows their ranges.
    check_all(&table, &layout).await;
    check_all(&table, &layout).await;

    let active = cached_route(table.view()).await.unwrap();
    assert!(active.group.is_none());
    let batch = RowIdBatch::new(&[203 * FAR], u64::MAX);
    assert_eq!(active.route.ungrouped.find(batch.ids()), vec![3]);
}

#[tokio::test]
async fn merges_only_fragments_that_overlap() {
    // Too large for the first request's sample to notice the busy region.
    let quiet = (0..1000).map(|fragment| sparse(fragment * FAR).to_vec());
    let busy = |rows: std::ops::Range<u64>| rows.map(|row| sparse(5 * FAR + 1 + row).to_vec());
    let mut layout: Vec<Vec<u64>> = quiet.chain(busy(0..69)).collect();
    let table = cold_table(grouped_table(1, 4, false).await, 32 << 20, 16 << 20);
    let first = with_layout(table, &layout);
    check_all(&first, &layout).await;
    check_all(&first, &layout).await;
    // The 69 and the quiet fragment that they overlap.
    assert_eq!(grouped_fragments(&first).await, 70);

    // A few new fragments are looked up next to the group.
    layout.extend(busy(69..72));
    let second = with_layout(first.clone(), &layout);
    check_all(&second, &layout).await;
    check_all(&second, &layout).await;
    assert_eq!(grouped_fragments(&second).await, 70);

    // Once those overlap too much themselves, they are merged too.
    layout.extend(busy(72..140));
    let third = with_layout(second, &layout);
    check_all(&third, &layout).await;
    check_all(&third, &layout).await;
    assert_eq!(grouped_fragments(&third).await, 141);

    check_all(&first, &layout[..1069]).await;
}

#[tokio::test]
async fn a_live_row_in_two_far_apart_ranges_is_an_error() {
    let layout = [
        [sparse(0), sparse(5 * FAR)].concat(),
        [sparse(5 * FAR), sparse(9 * FAR)].concat(),
    ];
    let table = cold_table(grouped_table(1, 4, false).await, 32 << 20, 16 << 20);
    let table = with_layout(table, &layout);
    for _ in 0..2 {
        let error = resolve_row_ids(table.view(), &[5 * FAR], true)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("multiple fragments"), "{error}");
    }
}

#[tokio::test]
async fn commits_after_a_smaller_merge_reuse_it() {
    let quiet = (0..800).map(|fragment| sparse((10 + fragment) * FAR).to_vec());
    let busy = |rows: std::ops::Range<u64>| rows.map(|row| sparse(FAR + row).to_vec());
    let mut layout: Vec<Vec<u64>> = quiet.chain(busy(0..200)).collect();
    // Mix them, so that the first request's sample sees the overlap and it merges everything.
    layout.sort_unstable_by_key(|row_ids| row_ids[0] % 7919);
    let table = cold_table(grouped_table(1, 4, false).await, 32 << 20, 16 << 20);
    let table = with_layout(table, &layout);
    check_all(&table, &layout).await;
    assert_eq!(grouped_fragments(&table).await, 1_000);

    layout.extend(busy(200..265));
    let table = with_layout(table, &layout);
    check_all(&table, &layout).await;
    check_all(&table, &layout).await;
    assert_eq!(grouped_fragments(&table).await, 265);

    layout.extend(busy(265..266));
    let table = with_layout(table, &layout);
    check_all(&table, &layout).await;
    check_all(&table, &layout).await;
    assert_eq!(grouped_fragments(&table).await, 265);
}

#[tokio::test]
async fn evicted_ranges_do_not_block_the_route() {
    let mut layout: Vec<Vec<u64>> = (0..3)
        .map(|fragment| sparse(fragment * FAR).to_vec())
        .collect();
    let table = cold_table(grouped_table(1, 4, false).await, 32 << 20, 16 << 20);
    let table = with_layout(table, &layout);
    check_all(&table, &layout).await;

    // The lookups stay in the index cache, so nothing reads these fragments again.
    table.state.metadata_cache.clear().await;
    layout.push(sparse(3 * FAR).to_vec());
    let table = with_layout(table, &layout);
    check_all(&table, &layout).await;
    check_all(&table, &layout).await;
    assert!(cached_route(table.view()).await.is_some());
}

#[tokio::test]
async fn the_first_request_reads_each_fragment_once() {
    let table = cold_table(grouped_table(80, 32, false).await, 32 << 20, 16 << 20);
    let before = table.state.storage.io_stats_snapshot().read_iops;
    resolve_row_ids(table.view(), &[2559], true).await.unwrap();
    let reads = table.state.storage.io_stats_snapshot().read_iops - before;
    assert_eq!(reads, 80);
}
