// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use lance_table::format::RowIdMeta;
use lance_table::rowids::merged_group::GroupBuilder;

use super::*;
use crate::TableSession;
use crate::rowids::get_row_id_index;
use crate::rowids::resolve::resolve_row_ids;
use crate::rowids::test_tables::{
    cold_table, delete, grouped_table, move_row, scattered_id, take_column,
};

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
