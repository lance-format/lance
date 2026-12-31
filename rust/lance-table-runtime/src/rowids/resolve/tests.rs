// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ops::Range;
use std::sync::Arc;

use lance_core::cache::CacheKey;
use lance_table::format::{DeletionFile, DeletionFileType};
use lance_table::rowids::RowIdSequence;
use lance_table::rowids::segment::U64Segment;
use lance_table::rowids::version::RowDatasetVersionSequence;
use roaring::RoaringBitmap;
use rstest::rstest;

use super::*;
use crate::rowids::test_tables::{
    address_of, append, cold_table, delete, interleaved_table, large_shuffled_table,
    numbered_table, numbered_table_at, replace_fragments, restore, session, shuffled_table,
    take_values,
};
use crate::rowids::{RowLineage, get_row_id_index, place_row_lineage};
use crate::{InsertBuilder, TableSession, WriteParams};

fn one_id(id: u64) -> RowIdBatch {
    RowIdBatch::new(&[id], u64::MAX)
}

/// Whether a lookup reads the fragment's encoded row IDs instead of a decoded index.
fn needs_inline_bytes(prepared: &PreparedFragment) -> bool {
    prepared.get_many(0, None, one_id(42).ids(), None).is_err()
}

#[tokio::test]
async fn warm_deleted_fragment_rebuilds_and_reuses_the_smaller_lookup() {
    let mut table = cold_table(large_shuffled_table().await, 1 << 20, 0);
    let old = table.clone();
    let fragment_id = table.manifest.fragments[0].id as u32;
    let key = PreparedRowIdFragmentKey {
        source: sequence_identity(table.view(), &table.manifest.fragments[0]).unwrap(),
        deletion: None,
    };
    let ids = [0, 80, 2053, 4096, 0];
    assert_eq!(
        resolve_row_ids(table.view(), &ids, true)
            .await
            .unwrap()
            .unwrap(),
        [Some(0), Some(16), Some(1), None, Some(0)]
            .map(|offset| offset.map(|offset| RowAddress::new_from_parts(fragment_id, offset)))
    );
    let initial = table.state.index_cache.get_with_key(&key).await.unwrap();
    let initial_bytes = initial.deep_size_of();
    delete(&mut table, |i| i == 3).await;
    resolve_row_ids(table.view(), &ids, true).await.unwrap();
    let lightly_deleted = table.clone();
    delete(&mut table, |i| i % 16 != 0).await;
    assert_eq!(
        resolve_row_ids(table.view(), &ids, true)
            .await
            .unwrap()
            .unwrap(),
        [Some(0), Some(16), None, None, Some(0)]
            .map(|offset| offset.map(|offset| RowAddress::new_from_parts(fragment_id, offset)))
    );
    let pruned_key = PreparedRowIdFragmentKey {
        deletion: deletion_identity(table.view(), &table.manifest.fragments[0], true).unwrap(),
        ..key
    };
    let compacted = table
        .state
        .index_cache
        .get_with_key(&pruned_key)
        .await
        .unwrap();
    assert!(
        compacted.deep_size_of() * 3 < initial_bytes,
        "a resident lookup must release most deleted mappings"
    );
    let first_deleted = table.clone();
    delete(&mut table, |i| i == 16).await;
    let fragment = &table.manifest.fragments[0];
    load_deletions(
        table.view(),
        fragment,
        deletion_identity(table.view(), fragment, true)
            .unwrap()
            .unwrap(),
    )
    .await
    .unwrap();
    let charged_before = table.state.index_cache.size_bytes().await;
    let before = table.state.storage.io_stats_snapshot();
    assert_eq!(
        resolve_row_ids(table.view(), &ids, true)
            .await
            .unwrap()
            .unwrap(),
        [Some(0), None, None, None, Some(0)]
            .map(|offset| offset.map(|offset| RowAddress::new_from_parts(fragment_id, offset)))
    );
    assert_eq!(
        table.state.storage.io_stats_snapshot().read_bytes,
        before.read_bytes,
        "one more deletion must not reread the source after a major rebuild"
    );
    let next = cached_fragment(
        table.view(),
        fragment,
        &PreparedRowIdFragmentKey {
            deletion: deletion_identity(table.view(), fragment, true).unwrap(),
            ..key
        },
    )
    .await
    .unwrap();
    assert!(Arc::ptr_eq(&compacted, &next));
    let alias_charge = table.state.index_cache.size_bytes().await - charged_before;
    assert!(
        alias_charge < 256,
        "snapshot aliases must not charge the shared mapping twice"
    );
    delete(&mut table, |i| i % 32 != 0).await;
    let fragment = &table.manifest.fragments[0];
    let final_key = PreparedRowIdFragmentKey {
        deletion: deletion_identity(table.view(), fragment, true).unwrap(),
        ..key
    };
    resolve_row_ids(table.view(), &[0, 160], true)
        .await
        .unwrap();
    let final_map = table
        .state
        .index_cache
        .get_with_key(&final_key)
        .await
        .unwrap();
    assert!(!Arc::ptr_eq(&compacted, &final_map));
    // 128 rows are left: the next rebuild is due when half of them are deleted.
    let rows = fragment.physical_rows.unwrap();
    assert!(!final_map.should_rebuild(rows - 65));
    assert!(final_map.should_rebuild(rows - 64));
    let before = table.state.storage.io_stats_snapshot();
    assert_eq!(
        resolve_row_ids(lightly_deleted.view(), &[2053], true)
            .await
            .unwrap()
            .unwrap(),
        vec![Some(RowAddress::new_from_parts(fragment_id, 1))]
    );
    assert_eq!(
        table.state.storage.io_stats_snapshot().read_bytes,
        before.read_bytes,
        "an older snapshot must reuse a compatible resident source mapping"
    );
    assert_eq!(
        resolve_row_ids(first_deleted.view(), &[80], true)
            .await
            .unwrap()
            .unwrap(),
        vec![Some(RowAddress::new_from_parts(fragment_id, 16))]
    );
    assert_eq!(
        resolve_row_ids(old.view(), &[2053], true)
            .await
            .unwrap()
            .unwrap(),
        vec![Some(RowAddress::new_from_parts(fragment_id, 1))]
    );
    let reclaimed = Arc::downgrade(&final_map);
    drop(final_map);
    table.state.index_cache.clear().await;
    assert!(
        reclaimed.upgrade().is_none(),
        "weak aliases must not retain evicted mappings"
    );
}

#[tokio::test]
async fn cold_deleted_fragment_fits_the_live_mapping_budget() {
    let mut table = large_shuffled_table().await;
    delete(&mut table, |i| i % 16 != 0).await;
    let fragment = table.manifest.fragments[0].id as u32;
    let table = cold_table(table, 4096, 0);
    let ids = [0, 80, 4096, 2053, 0];
    let expected = [
        Some(RowAddress::new_from_parts(fragment, 0)),
        Some(RowAddress::new_from_parts(fragment, 16)),
        None,
        None,
        Some(RowAddress::new_from_parts(fragment, 0)),
    ];
    assert_eq!(
        resolve_row_ids(table.view(), &ids, true)
            .await
            .unwrap()
            .unwrap(),
        expected
    );
    let before = table.state.storage.io_stats_snapshot();
    for _ in 0..3 {
        assert_eq!(
            resolve_row_ids(table.view(), &ids, true)
                .await
                .unwrap()
                .unwrap(),
            expected
        );
    }
    assert_eq!(
        table.state.storage.io_stats_snapshot().read_bytes,
        before.read_bytes,
        "a cold deleted fragment must retain its live lookup in the small cache"
    );
    assert!(table.state.index_cache.size_bytes().await <= 4096);
}

#[rstest]
#[case::inline(false)]
#[case::spilled(true)]
#[tokio::test]
async fn pruned_lookup_does_not_hide_rows_after_restore(#[case] spilled: bool) {
    let mut table = cold_table(shuffled_table(spilled, true).await, 1 << 20, 0);
    let mut restored = table.clone();
    resolve_row_ids(table.view(), &[0, 7, 17, 27, 37], true)
        .await
        .unwrap();
    delete(&mut table, |i| i % 10 != 0).await;
    assert_eq!(
        resolve_row_ids(table.view(), &[0, 7, 17, 27, 37], true)
            .await
            .unwrap()
            .unwrap(),
        vec![
            Some(RowAddress::new_from_parts(0, 0)),
            None,
            None,
            None,
            None
        ]
    );
    restore(&mut restored).await;
    delete(&mut restored, |i| i % 10 != 1).await;
    let ids = [7, 37, 27, 17, 7, 0, u64::MAX];
    let expected = [Some(0), Some(1), Some(2), Some(3), Some(0), None, None]
        .map(|fragment| fragment.map(|fragment| RowAddress::new_from_parts(fragment, 1)));
    for _ in 0..2 {
        let (before, after) = tokio::join!(
            resolve_row_ids(table.view(), &ids, true),
            resolve_row_ids(restored.view(), &ids, true)
        );
        assert_eq!(after.unwrap().unwrap(), expected);
        assert_eq!(
            before.unwrap().unwrap(),
            [
                None,
                None,
                None,
                None,
                None,
                Some(RowAddress::new_from_parts(0, 0)),
                None
            ]
        );
    }
    let values = take_values(&restored, &ids).await;
    assert_eq!(values, &[1, 11, 21, 31, 1]);
}

#[rstest]
#[case::inline(false)]
#[case::spilled(true)]
#[tokio::test]
async fn distinct_ids_and_batches_reuse_fragment_lookups(#[case] spilled: bool) {
    let table = cold_table(shuffled_table(spilled, false).await, 1 << 20, 1 << 20);
    let expected_7 = address_of(&table, 9);
    let expected_31 = address_of(&table, 37);
    let before = table.state.storage.io_stats_snapshot();
    assert_eq!(
        resolve_row_ids(table.view(), &[7], true)
            .await
            .unwrap()
            .unwrap(),
        vec![Some(expected_7)]
    );
    let after = table.state.storage.io_stats_snapshot();
    if spilled {
        assert!(after.read_bytes > before.read_bytes);
    }
    let first_key = PreparedRowIdFragmentKey {
        source: sequence_identity(table.view(), &table.manifest.fragments[0]).unwrap(),
        deletion: None,
    };
    let first = table
        .state
        .index_cache
        .get_with_key(&first_key)
        .await
        .unwrap();
    assert_eq!(
        resolve_row_ids(table.view(), &[4], true)
            .await
            .unwrap()
            .unwrap(),
        vec![Some(RowAddress::new_from_parts(
            table.manifest.fragments[0].id as u32,
            8
        ))]
    );
    assert!(Arc::ptr_eq(
        &first,
        &table
            .state
            .index_cache
            .get_with_key(&first_key)
            .await
            .unwrap()
    ));
    assert_eq!(
        table.state.storage.io_stats_snapshot().read_bytes,
        after.read_bytes
    );
    assert_eq!(
        resolve_row_ids(table.view(), &[31], true)
            .await
            .unwrap()
            .unwrap(),
        vec![Some(expected_31)]
    );
    assert!(
        table
            .state
            .index_cache
            .get_with_key(&RowIdIndexKey {
                version: table.manifest.version,
                with_deletions: true,
                e_tag: table.state.manifest_location.e_tag.as_deref(),
            })
            .await
            .is_none()
    );
    let values = take_values(&table, &[31, 7, 31]).await;
    assert_eq!(values, &[37, 9, 37]);
    assert!(
        table
            .state
            .index_cache
            .get_with_key(&RowIdIndexKey {
                version: table.manifest.version,
                with_deletions: true,
                e_tag: table.state.manifest_location.e_tag.as_deref(),
            })
            .await
            .is_none(),
        "a batch must reuse fragment lookups without forcing a complete map"
    );
}

#[rstest]
#[case::two(2)]
#[case::lane(32)]
#[case::large(1000)]
#[tokio::test]
async fn batches_preserve_physical_addresses_order_and_missing(
    #[case] count: usize,
    #[values(false, true)] spilled: bool,
    #[values(false, true)] overlapping: bool,
) {
    let table = cold_table(shuffled_table(spilled, overlapping).await, 1 << 20, 1 << 20);
    let ids: Vec<_> = (0..count)
        .map(|position| (position * 17 % 41) as u64)
        .collect();
    // Invert the fixture's mathematical permutation, independently of the
    // reverse index and without a scan that could warm its metadata.
    let expected: Vec<_> = ids
        .iter()
        .map(|&id| {
            if id >= 40 {
                return None;
            }
            let physical = if overlapping {
                (id * 23) % 40
            } else {
                (id / 10) * 10 + (id % 10 * 7) % 10
            };
            Some(RowAddress::new_from_parts(
                table.manifest.fragments[physical as usize / 10].id as u32,
                physical as u32 % 10,
            ))
        })
        .collect();
    assert_eq!(
        resolve_row_ids(table.view(), &ids, true)
            .await
            .unwrap()
            .unwrap(),
        expected
    );
    assert_eq!(
        resolve_row_ids(table.view(), &ids, true)
            .await
            .unwrap()
            .unwrap(),
        expected
    );
    // Repeated batches reuse the prepared fragment working set.
    // Subsequent requests must reuse either that view or fragment state.
    let before = table.state.storage.io_stats_snapshot();
    assert_eq!(
        resolve_row_ids(table.view(), &ids, true)
            .await
            .unwrap()
            .unwrap(),
        expected
    );
    assert_eq!(
        table.state.storage.io_stats_snapshot().read_bytes,
        before.read_bytes
    );
    let values = take_values(&table, &ids).await;
    let physical: Vec<_> = expected
        .into_iter()
        .flatten()
        .map(|address| address.fragment_id() as i32 * 10 + address.row_offset() as i32)
        .collect();
    assert_eq!(values, physical);
}

#[rstest]
#[case::between_representations(false)]
#[case::admission_boundary(true)]
#[tokio::test]
async fn fragment_working_set_serves_batches_below_complete_index_capacity(
    #[case] admission_boundary: bool,
) {
    const ROWS: usize = 1024;
    let table = interleaved_table(ROWS).await;
    let ids = [7, 17, 31, 1000];
    let expected = ids.map(|id| {
        Some(RowAddress::new_from_parts(
            table.manifest.fragments[id as usize % 4].id as u32,
            id as u32 / 4,
        ))
    });
    let whole = cold_table(table.clone(), 1 << 20, 1 << 20);
    let complete = get_row_id_index(&whole).await.unwrap().unwrap();
    let full_bytes = whole.state.index_cache.size_bytes().await;
    assert!(full_bytes > 0);
    drop(complete);
    let fragments = cold_table(table.clone(), 1 << 20, 1 << 20);
    assert_eq!(
        resolve_row_ids(fragments.view(), &ids, true)
            .await
            .unwrap()
            .unwrap(),
        expected
    );
    let fragment_bytes = fragments.state.index_cache.size_bytes().await;
    // Sorted per-fragment IDs have contiguous physical offsets. Their
    // dense union needs interleaved addresses, so its representation grows.
    assert!(
        fragment_bytes < full_bytes,
        "fixture must have a larger complete view"
    );
    let budget = if admission_boundary {
        full_bytes - 1
    } else {
        (fragment_bytes + full_bytes) / 2
    };
    let table = cold_table(table, budget, 1 << 20);
    for _ in 0..4 {
        assert_eq!(
            resolve_row_ids(table.view(), &ids, true)
                .await
                .unwrap()
                .unwrap(),
            expected
        );
    }
    let before = table.state.storage.io_stats_snapshot();
    assert_eq!(
        resolve_row_ids(table.view(), &ids, true)
            .await
            .unwrap()
            .unwrap(),
        expected
    );
    assert_eq!(
        table.state.storage.io_stats_snapshot().read_bytes,
        before.read_bytes,
        "a complete view that cannot enter the cache must not cause repeated source reconstruction"
    );
}

#[rstest]
#[case::inline(false)]
#[case::spilled(true)]
#[tokio::test]
async fn repeated_overlapping_batch_keeps_fragment_only_working_set(
    #[case] spilled: bool,
    #[values(true, false)] has_etag: bool,
) {
    let mut table = cold_table(shuffled_table(spilled, true).await, 1 << 20, 1 << 20);
    if !has_etag {
        table.state.manifest_location.e_tag = None;
    }
    let ids = [7, 17, 31, 7, u64::MAX];
    let expected = ids.map(|id| {
        (id < 40).then(|| {
            let physical = id * 23 % 40;
            RowAddress::new_from_parts(
                table.manifest.fragments[physical as usize / 10].id as u32,
                physical as u32 % 10,
            )
        })
    });
    for _ in 0..2 {
        assert_eq!(
            resolve_row_ids(table.view(), &ids, true)
                .await
                .unwrap()
                .unwrap(),
            expected
        );
    }
    let (cache, e_tag) = table
        .state
        .row_visibility_cache(&table.manifest, &table.state.index_cache);
    assert!(
        cache
            .get_with_key(&RowIdIndexKey {
                version: table.manifest.version,
                with_deletions: true,
                e_tag,
            })
            .await
            .is_none()
    );
    let before = table.state.storage.io_stats_snapshot();
    let results =
        futures::future::join_all((0..4).map(|_| resolve_row_ids(table.view(), &ids, true))).await;
    for result in results {
        assert_eq!(result.unwrap().unwrap(), expected);
    }
    assert_eq!(
        table.state.storage.io_stats_snapshot().read_bytes,
        before.read_bytes
    );
}

#[rstest]
#[case::inline(false)]
#[case::spilled(true)]
#[tokio::test]
async fn cold_same_fragment_batch_prepares_only_its_candidate(#[case] spilled: bool) {
    let table = cold_table(shuffled_table(spilled, false).await, 1 << 20, 1 << 20);
    let ids = [7, 4, 7, 9, u64::MAX, 2];
    let fragment_id = table.manifest.fragments[0].id as u32;
    let expected = [Some(9), Some(8), Some(9), Some(3), None, Some(4)]
        .map(|offset| offset.map(|offset| RowAddress::new_from_parts(fragment_id, offset)));
    assert_eq!(
        resolve_row_ids(table.view(), &ids, true)
            .await
            .unwrap()
            .unwrap(),
        expected
    );
    for (position, fragment) in table.manifest.fragments.iter().enumerate() {
        let key = PreparedRowIdFragmentKey {
            source: sequence_identity(table.view(), fragment).unwrap(),
            deletion: None,
        };
        assert_eq!(
            table.state.index_cache.get_with_key(&key).await.is_some(),
            position == 0
        );
    }
    assert!(
        table
            .state
            .index_cache
            .get_with_key(&RowIdIndexKey {
                version: table.manifest.version,
                with_deletions: true,
                e_tag: table.state.manifest_location.e_tag.as_deref(),
            })
            .await
            .is_none()
    );
    let before = table.state.storage.io_stats_snapshot();
    assert_eq!(
        resolve_row_ids(table.view(), &[9, 4, 2], true)
            .await
            .unwrap()
            .unwrap(),
        vec![expected[3], expected[1], expected[5]]
    );
    assert_eq!(
        table.state.storage.io_stats_snapshot().read_bytes,
        before.read_bytes
    );
}

#[tokio::test]
async fn bounds_survive_lookup_eviction_without_retaining_prepared_state() {
    let table = cold_table(shuffled_table(true, false).await, 1 << 20, 1 << 20);
    let expected = RowAddress::new_from_parts(table.manifest.fragments[0].id as u32, 9);
    assert_eq!(
        resolve_row_ids(table.view(), &[7], true)
            .await
            .unwrap()
            .unwrap(),
        vec![Some(expected)]
    );
    let key = PreparedRowIdFragmentKey {
        source: sequence_identity(table.view(), &table.manifest.fragments[0]).unwrap(),
        deletion: None,
    };
    let cached = table.state.index_cache.get_with_key(&key).await.unwrap();
    let view = Arc::downgrade(&cached);
    assert!(view.upgrade().is_some());
    drop(cached);
    let mut spans = Vec::new();
    for fragment in table.manifest.fragments.iter() {
        let span_key = RowIdFragmentSpanKey {
            source: sequence_identity(table.view(), fragment).unwrap(),
        };
        spans.push((
            span_key,
            table
                .state
                .metadata_cache
                .get_with_key(&span_key)
                .await
                .unwrap(),
        ));
    }
    // Measure the next fragment with no cached file footers, then retain
    // only bounds. Small spilled arrays can otherwise hide in footers.
    let uncached = cold_table(table.clone(), 0, 0);
    let before = table.state.storage.io_stats_snapshot();
    read_row_id_sequence_from_context(&uncached.read_context(), &table.manifest.fragments[3])
        .await
        .unwrap();
    let source_bytes = table.state.storage.io_stats_snapshot().read_bytes - before.read_bytes;
    assert!(source_bytes > 0);
    table.state.metadata_cache.clear().await;
    for (key, span) in spans {
        table.state.metadata_cache.insert_with_key(&key, span).await;
    }
    table.state.index_cache.clear().await;
    assert!(view.upgrade().is_none());
    let before = table.state.storage.io_stats_snapshot();
    // ID31 is in another fragment; immutable bounds rule out fragment0
    // even after its prepared lookup has been reclaimed.
    let result = resolve_row_ids(table.view(), &[31, 34, 31], true)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        result,
        [7, 8, 7].map(|offset| Some(RowAddress::new_from_parts(
            table.manifest.fragments[3].id as u32,
            offset
        )))
    );
    assert!(table.state.index_cache.get_with_key(&key).await.is_none());
    assert_eq!(
        table.state.storage.io_stats_snapshot().read_bytes - before.read_bytes,
        source_bytes
    );
}

#[tokio::test]
async fn resident_candidates_avoid_additional_reads_under_pressure() {
    let table = shuffled_table(true, true).await;
    let fragment = &table.manifest.fragments[3];
    let sequence = Arc::new(
        read_row_id_sequence_from_context(&table.read_context(), fragment)
            .await
            .unwrap(),
    );
    let key = PreparedRowIdFragmentKey {
        source: sequence_identity(table.view(), fragment).unwrap(),
        deletion: deletion_identity(table.view(), fragment, true).unwrap(),
    };
    assert!(key.deletion.is_none());
    let prepared = Arc::new(
        FragmentRowIdSource::new(fragment.id as u32, sequence)
            .prepare(None)
            .unwrap(),
    );
    // Measure the real cache charge, including the current entry overhead.
    let sizing_session = session(1 << 20, 0, table.state.session.store_registry());
    let sizing_cache = sizing_session
        .index_cache()
        .with_key_prefix(&table.state.uri);
    sizing_cache.insert_with_key(&key, prepared.clone()).await;
    assert!(sizing_cache.get_with_key(&key).await.is_some());
    let weight = sizing_cache.size_bytes().await;
    drop(sizing_cache);
    drop(sizing_session);
    // QuickCache also limits entry admission to about 97% of a shard.
    // This budget admits either unit while still excluding both together.
    let capacity = weight * 3 / 2;
    let table = cold_table(table, capacity, 0);
    let expected_7 = address_of(&table, 1);
    let expected_31 = address_of(&table, 33);
    // Measure the three source misses independently of the resolver. The
    // zero-capacity metadata cache keeps this the same physical read path.
    let before = table.state.storage.io_stats_snapshot();
    for fragment in &table.manifest.fragments[..3] {
        read_row_id_sequence_from_context(&table.read_context(), fragment)
            .await
            .unwrap();
    }
    let source_bytes = table.state.storage.io_stats_snapshot().read_bytes - before.read_bytes;
    assert!(source_bytes > 0);
    table
        .state
        .index_cache
        .insert_with_key(&key, prepared)
        .await;
    assert!(table.state.index_cache.get_with_key(&key).await.is_some());
    let before = table.state.storage.io_stats_snapshot();
    assert_eq!(
        resolve_row_ids(table.view(), &[31, 7, 31], true)
            .await
            .unwrap()
            .unwrap(),
        vec![Some(expected_31), Some(expected_7), Some(expected_31)]
    );
    assert_eq!(
        table.state.storage.io_stats_snapshot().read_bytes - before.read_bytes,
        source_bytes
    );
    assert!(table.state.index_cache.size_bytes().await <= capacity);
    let occupancy = table
        .state
        .index_cache
        .diagnostics_by_type(lance_core::cache::CacheSnapshotMode::Approximate)
        .await
        .by_type
        .unwrap()
        .occupancy
        .unwrap();
    let lookup_entries = occupancy
        .types
        .iter()
        .find(|entry| entry.type_name == PreparedRowIdFragmentKey::stable_type_id())
        .map_or(0, |entry| entry.num_entries);
    assert!(lookup_entries < table.manifest.fragments.len() as u64);
    // A later request must rebuild only what is absent, while preserving
    // answers even if this budget cannot retain both fragment lookups.
    assert_eq!(
        resolve_row_ids(table.view(), &[7], true)
            .await
            .unwrap()
            .unwrap(),
        vec![Some(expected_7)]
    );
    assert!(table.state.index_cache.size_bytes().await <= capacity);
    let occupancy = table
        .state
        .index_cache
        .diagnostics_by_type(lance_core::cache::CacheSnapshotMode::Approximate)
        .await
        .by_type
        .unwrap()
        .occupancy
        .unwrap();
    let lookup_entries = occupancy
        .types
        .iter()
        .find(|entry| entry.type_name == PreparedRowIdFragmentKey::stable_type_id())
        .map_or(0, |entry| entry.num_entries);
    assert!(lookup_entries < table.manifest.fragments.len() as u64);
}

#[rstest]
#[case::duplicate_live(false)]
#[case::deleted_old_copy(true)]
#[tokio::test]
async fn all_fragment_candidates_validate_live_copies(#[case] deleted_old: bool) {
    let mut table = numbered_table(false).await;
    let expected = address_of(&table, 17);
    if deleted_old {
        delete(&mut table, |i| i == 7).await;
    }
    let mut fragments = table.manifest.fragments.as_ref().clone();
    let lineage = RowLineage {
        row_ids: RowIdSequence::from(0..10),
        created_at: RowDatasetVersionSequence::from_uniform_row_count(10, 1),
        last_updated_at: RowDatasetVersionSequence::from_uniform_row_count(10, 1),
    };
    place_row_lineage(&table, &lineage)
        .await
        .unwrap()
        .apply(&mut fragments[1]);
    table = replace_fragments(&table, fragments).await;
    table = cold_table(table, 1 << 20, 1 << 20);
    let result = resolve_row_ids(table.view(), &[7, 17, 7, u64::MAX], true).await;
    if deleted_old {
        assert_eq!(
            result.unwrap().unwrap(),
            vec![Some(expected), None, Some(expected), None]
        );
    } else {
        let error = result.unwrap_err();
        assert!(matches!(error, Error::Internal { .. }));
        assert!(error.to_string().contains("live in multiple fragments"));
    }
}

#[rstest]
#[case::small(2)]
#[case::large(INLINE_DIRECT_TAKE_MAX_IDS + 1)]
#[tokio::test]
async fn fragment_lookup_reuses_a_cached_complete_index(#[case] requested: usize) {
    let table = cold_table(shuffled_table(false, true).await, 1 << 20, 1 << 20);
    get_row_id_index(&table).await.unwrap();
    let cached = table.state.index_cache.size_bytes().await;

    let ids: Vec<u64> = (0..requested as u64).map(|i| i % 40).collect();
    let addresses = resolve_take_row_ids(table.view(), &ids, true, RowIdLookup::Fragments)
        .await
        .unwrap()
        .unwrap();
    assert!(addresses.iter().all(Option::is_some));
    assert_eq!(table.state.index_cache.size_bytes().await, cached);
}

/// A stream resolves one batch at a time, so a fragment without a match must not be read again
/// for each batch, but must still be found once it does match.
#[tokio::test]
async fn listed_fragments_without_a_match_are_read_once() {
    let table = cold_table(numbered_table(true).await, 1 << 20, 1 << 20);
    let fragments = table.manifest.fragments.as_ref().clone();
    let mut bytes_read = Vec::new();
    for id in [25_u64, 26, 7] {
        let addresses = resolve_row_ids_in_fragments(table.view(), &[id], &fragments)
            .await
            .unwrap();
        assert_eq!(addresses, vec![Some(address_of(&table, id as usize))]);
        bytes_read.push(table.state.storage.io_stats_snapshot().read_bytes);
    }
    assert_eq!(bytes_read[0], bytes_read[1]);
}

/// Fragments 0 and 1 both hold IDs 0..10, and fragment 3 has unreadable row IDs.
#[rstest]
#[case::one_copy(&[1, 2], Ok(vec![Some((1, 7)), Some((2, 5)), None]))]
#[case::listed_twice(&[1, 1], Ok(vec![Some((1, 7)), None, None]))]
#[case::none(&[], Ok(vec![None, None, None]))]
#[case::both_copies(&[0, 1, 2], Err("stable row id 7 is live in multiple fragments"))]
#[tokio::test]
async fn listed_fragments_alone_decide_the_answer(
    #[case] listed: &[usize],
    #[case] expected: std::result::Result<Vec<Option<(u32, u32)>>, &str>,
) {
    let table = cold_table(numbered_table(false).await, 1 << 20, 1 << 20);
    let mut fragments = table.manifest.fragments.as_ref().clone();
    fragments[1].row_id_meta = fragments[0].row_id_meta.clone();
    fragments[3].row_id_meta = None;
    let listed: Vec<_> = listed.iter().map(|&i| fragments[i].clone()).collect();

    let result = resolve_row_ids_in_fragments(table.view(), &[7, 25, 1_000], &listed).await;
    match expected {
        Ok(expected) => {
            let expected = expected.into_iter().map(|address| {
                address.map(|(fragment, offset)| RowAddress::new_from_parts(fragment, offset))
            });
            assert_eq!(result.unwrap(), expected.collect::<Vec<_>>());
        }
        Err(expected) => {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::Internal { .. }), "{error:?}");
            assert!(error.to_string().contains(expected), "{error}");
        }
    }
}

#[tokio::test]
async fn fragment_answers_follow_deletions_and_old_snapshots() {
    let old = cold_table(numbered_table(true).await, 1 << 20, 1 << 20);
    let expected_7 = address_of(&old, 7);
    let expected_31 = address_of(&old, 31);
    assert_eq!(
        resolve_row_ids(old.view(), &[7], true)
            .await
            .unwrap()
            .unwrap(),
        vec![Some(expected_7)]
    );
    // Write through another session so the old reader's resident fragment
    // states survive. Rebind the new snapshot to that shared read session.
    let mut current = cold_table(old.clone(), 1 << 20, 1 << 20);
    delete(&mut current, |i| i == 7).await;
    current.state.set_session(old.state.session.clone());
    assert!(7 < current.manifest.next_row_id);
    assert_eq!(
        resolve_row_ids(current.view(), &[7, 31, 7, u64::MAX], true)
            .await
            .unwrap()
            .unwrap(),
        vec![None, Some(expected_31), None, None]
    );
    let before = current.state.storage.io_stats_snapshot();
    assert_eq!(
        resolve_row_ids(current.view(), &[31], true)
            .await
            .unwrap()
            .unwrap(),
        vec![Some(expected_31)]
    );
    let after_distinct = current.state.storage.io_stats_snapshot();
    assert_eq!(after_distinct.read_bytes, before.read_bytes);
    assert_eq!(
        resolve_row_ids(current.view(), &[31], true)
            .await
            .unwrap()
            .unwrap(),
        vec![Some(expected_31)]
    );
    assert_eq!(
        resolve_row_ids(old.view(), &[7], true)
            .await
            .unwrap()
            .unwrap(),
        vec![Some(expected_7)]
    );
    assert_eq!(
        current.state.storage.io_stats_snapshot().read_bytes,
        after_distinct.read_bytes
    );
    let values = take_values(&current, &[7, 31, 7]).await;
    assert_eq!(values, &[31]);
}

#[tokio::test]
async fn concurrent_distinct_requests_share_preparation_and_release_evicted_lookups() {
    let table = cold_table(shuffled_table(true, true).await, 1 << 20, 1 << 20);
    let expected_7 = address_of(&table, 1);
    let expected_31 = address_of(&table, 33);
    let before = table.state.storage.io_stats_snapshot();
    for fragment in table.manifest.fragments.iter() {
        read_row_id_sequence_from_context(&table.read_context(), fragment)
            .await
            .unwrap();
    }
    let source_bytes = table.state.storage.io_stats_snapshot().read_bytes - before.read_bytes;
    let before = table.state.storage.io_stats_snapshot();
    let (first, other) = tokio::join!(
        resolve_row_ids(table.view(), &[7], true),
        resolve_row_ids(table.view(), &[31], true)
    );
    assert_eq!(first.unwrap().unwrap(), vec![Some(expected_7)]);
    assert_eq!(other.unwrap().unwrap(), vec![Some(expected_31)]);
    assert_eq!(
        table.state.storage.io_stats_snapshot().read_bytes - before.read_bytes,
        source_bytes
    );
    let fragment = table
        .manifest
        .fragments
        .iter()
        .find(|fragment| fragment.id == u64::from(expected_7.fragment_id()))
        .unwrap();
    let key = PreparedRowIdFragmentKey {
        source: sequence_identity(table.view(), fragment).unwrap(),
        deletion: deletion_identity(table.view(), fragment, true).unwrap(),
    };
    let cached = table.state.index_cache.get_with_key(&key).await.unwrap();
    let held = cached.clone();
    let weak = Arc::downgrade(&held);
    let complete = get_row_id_index(&table).await.unwrap().unwrap();
    assert_eq!(
        complete.get_many(&[7, 31]).unwrap(),
        vec![Some(expected_7), Some(expected_31)]
    );
    assert_eq!(
        held.get_many(fragment.id, None, one_id(7).ids(), None)
            .unwrap(),
        vec![Some(expected_7)]
    );
    table.state.index_cache.clear().await;
    drop(cached);
    assert!(
        weak.upgrade().is_some(),
        "active readers survive cache eviction"
    );
    drop(held);
    assert!(
        weak.upgrade().is_none(),
        "the preparation registry must not retain an evicted lookup"
    );
    assert!(table.state.index_cache.size_bytes().await <= 1 << 20);
}

#[tokio::test]
async fn resident_queries_do_not_wait_for_unrelated_builds() {
    let table = cold_table(shuffled_table(true, false).await, 1 << 20, 1 << 20);
    let expected = RowAddress::new_from_parts(table.manifest.fragments[0].id as u32, 9);
    assert_eq!(
        resolve_row_ids(table.view(), &[7], true)
            .await
            .unwrap()
            .unwrap(),
        vec![Some(expected)]
    );
    let registry = table.state.session.row_id_fragment_registry();
    let fragment = &table.manifest.fragments[3];
    let key = PreparedRowIdFragmentKey {
        source: sequence_identity(table.view(), fragment).unwrap(),
        deletion: deletion_identity(table.view(), fragment, true).unwrap(),
    };
    let cold = registry
        .for_fragment(table.state.index_cache.namespace(), &key)
        .unwrap();
    let _cold_guard = cold.lock().await;
    let pending = resolve_row_ids(table.view(), &[31], true);
    tokio::pin!(pending);
    tokio::select! {
        result = &mut pending => panic!("cold query unexpectedly completed: {result:?}"),
        _ = tokio::task::yield_now() => {}
    }
    let before = table.state.storage.io_stats_snapshot();
    let result = tokio::time::timeout(
        std::time::Duration::from_millis(200),
        resolve_row_ids(table.view(), &[7], true),
    )
    .await
    .expect("resident query must not wait for unrelated builds")
    .unwrap()
    .unwrap();
    assert_eq!(result, vec![Some(expected)]);
    assert_eq!(
        table.state.storage.io_stats_snapshot().read_bytes,
        before.read_bytes
    );
}

#[tokio::test]
async fn oversized_preparation_is_shared_only_by_active_callers() {
    let table = cold_table(shuffled_table(true, false).await, 0, 0);
    let fragment = &table.manifest.fragments[0];
    let key = PreparedRowIdFragmentKey {
        source: sequence_identity(table.view(), fragment).unwrap(),
        deletion: deletion_identity(table.view(), fragment, true).unwrap(),
    };
    let held = prepare_shared(table.view(), fragment, &key, one_id(7).ids())
        .await
        .unwrap();
    // Expired unrelated builds trigger registry cleanup. The completed
    // lookup still held by this reader must remain shareable without a cache.
    for id in 0_u128..512 {
        let unrelated = PreparedRowIdFragmentKey {
            source: InternalCacheKey::from_bytes(id.to_le_bytes()),
            deletion: None,
        };
        drop(
            table
                .state
                .session
                .row_id_fragment_registry()
                .for_fragment(table.state.index_cache.namespace(), &unrelated)
                .unwrap(),
        );
    }
    let before = table.state.storage.io_stats_snapshot();
    let other = prepare_shared(table.view(), fragment, &key, one_id(7).ids())
        .await
        .unwrap();
    assert!(Arc::ptr_eq(&held, &other));
    assert_eq!(
        table.state.storage.io_stats_snapshot().read_bytes,
        before.read_bytes
    );
    let weak = Arc::downgrade(&held);
    drop(other);
    drop(held);
    assert!(weak.upgrade().is_none());
    assert_eq!(table.state.index_cache.size_bytes().await, 0);
}

#[tokio::test]
async fn active_fragment_preparation_respects_cache_identity() {
    // Disable admission so sharing requires the active preparation registry.
    let table = cold_table(numbered_table(false).await, 0, 0);
    let session = table.state.session.clone();
    let prepare = async |session: TableSession| {
        let mut table = table.clone();
        table.state.set_session(Arc::new(session));
        let fragment = &table.manifest.fragments[0];
        let key = PreparedRowIdFragmentKey {
            source: sequence_identity(table.view(), fragment).unwrap(),
            deletion: None,
        };
        let prepared = prepare_shared(table.view(), fragment, &key, one_id(0).ids())
            .await
            .unwrap();
        assert!(prepared.has_lookup());
        prepared
    };

    let known = prepare(session.with_cache_identity(Some("first"))).await;
    let same = prepare(session.with_cache_identity(Some("first"))).await;
    let other = prepare(session.with_cache_identity(Some("second"))).await;
    assert!(Arc::ptr_eq(&known, &same));
    assert!(!Arc::ptr_eq(&known, &other));

    let unknown = session.with_cache_identity(None);
    let another_unknown = session.with_cache_identity(None);
    let active = prepare(unknown.clone()).await;
    let clone = prepare(unknown.clone()).await;
    let independent = prepare(another_unknown.clone()).await;
    assert!(Arc::ptr_eq(&active, &clone));
    assert!(!Arc::ptr_eq(&active, &independent));

    let nested = prepare(unknown.with_cache_identity(Some("first"))).await;
    let other_nested = prepare(another_unknown.with_cache_identity(Some("first"))).await;
    assert!(!Arc::ptr_eq(&nested, &known));
    assert!(!Arc::ptr_eq(&nested, &active));
    assert!(!Arc::ptr_eq(&nested, &other_nested));
}

#[tokio::test]
async fn concurrent_deletion_modes_preserve_their_public_contracts() {
    let mut table = numbered_table(true).await;
    let expected = address_of(&table, 7);
    delete(&mut table, |i| i == 7).await;
    let table = cold_table(table, 1 << 20, 1 << 20);
    let (live, physical) = tokio::join!(
        resolve_row_ids(table.view(), &[7], true),
        get_row_id_index_with_cache(&table, false, &table.state.index_cache)
    );
    assert_eq!(live.unwrap().unwrap(), vec![None]);
    assert_eq!(physical.unwrap().unwrap().get(7).unwrap(), Some(expected));
    assert_eq!(
        resolve_row_ids(table.view(), &[7], true)
            .await
            .unwrap()
            .unwrap(),
        vec![None]
    );
}

#[tokio::test]
async fn allocation_bound_rejects_only_out_of_range_requests_without_io() {
    let table = numbered_table(true).await;
    let bound = table.manifest.next_row_id;
    let before = table.state.storage.io_stats_snapshot();
    for ids in [vec![bound, bound], vec![bound, u64::MAX], vec![]] {
        assert_eq!(
            resolve_row_ids(table.view(), &ids, true)
                .await
                .unwrap()
                .unwrap(),
            vec![None; ids.len()]
        );
    }
    assert_eq!(
        table.state.storage.io_stats_snapshot().read_iops,
        before.read_iops
    );
    let expected = address_of(&table, 7);
    assert_eq!(
        resolve_row_ids(table.view(), &[bound, 7, bound], true)
            .await
            .unwrap()
            .unwrap(),
        vec![None, Some(expected), None]
    );
}

#[rstest]
#[case::visible_rows(true)]
#[case::ignore_deletions(false)]
#[tokio::test]
async fn duplicate_ids_in_one_array_do_not_trigger_a_deletion_retry(#[case] with_deletions: bool) {
    let mut table = numbered_table(false).await;
    delete(&mut table, |i| i == 0).await;
    // An update writes its replacement into another fragment. This invalid
    // array repeats an ID inside one fragment; hiding the first copy with
    // a deletion must not turn a source-build error into a successful retry.
    let mut fragments = table.manifest.fragments.as_ref().clone();
    // Keep a descending pair so the infallible constructor preserves the
    // invalid duplicates in an Array instead of choosing a range encoding.
    let row_ids = [0, 0, 3, 2, 4, 5, 6, 7, 8, 9];
    let sequence = RowIdSequence::from(row_ids.as_slice());
    assert!(matches!(sequence.segments(), [U64Segment::Array(_)]));
    let lineage = RowLineage {
        row_ids: sequence,
        created_at: RowDatasetVersionSequence::from_uniform_row_count(10, 1),
        last_updated_at: RowDatasetVersionSequence::from_uniform_row_count(10, 1),
    };
    place_row_lineage(&table, &lineage)
        .await
        .unwrap()
        .apply(&mut fragments[0]);
    let table = replace_fragments(&table, fragments).await;
    let stored =
        read_row_id_sequence_from_context(&table.read_context(), &table.manifest.fragments[0])
            .await
            .unwrap();
    assert_eq!(stored.iter().collect::<Vec<_>>(), row_ids);
    let error = resolve_row_ids(table.view(), &[0], with_deletions)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::Internal { .. }));
    assert!(
        error
            .to_string()
            .contains("stable row id 0 has multiple physical positions")
    );
}

#[rstest]
#[case::shared(|i| i % 10 == 1)]
#[case::pruned(|i| i % 10 != 0)]
#[tokio::test]
async fn preparation_reuses_cached_deletions(#[case] predicate: fn(usize) -> bool) {
    let mut table = shuffled_table(false, true).await;
    delete(&mut table, predicate).await;
    let table = cold_table(table, 1 << 20, 0);
    for fragment in table.manifest.fragments.iter() {
        if let Some(identity) = deletion_identity(table.view(), fragment, true).unwrap() {
            load_deletions(table.view(), fragment, identity)
                .await
                .unwrap();
        }
    }
    let before = table.state.storage.io_stats_snapshot();
    assert_eq!(
        resolve_row_ids(table.view(), &[0], true)
            .await
            .unwrap()
            .unwrap(),
        [Some(RowAddress::new_from_parts(0, 0))]
    );
    assert_eq!(
        table.state.storage.io_stats_snapshot().read_bytes,
        before.read_bytes,
        "preparing inline mappings must reuse the already cached deletion vectors"
    );
}

#[tokio::test]
async fn stable_id_resolution_shares_external_deletion_vector_with_fragment_reads() {
    let mut written = numbered_table(false).await;
    delete(&mut written, |i| i == 1 || i == 11).await;
    let table = cold_table(written.clone(), 1 << 20, 1 << 20);
    let fragment = table.get_fragment(0).unwrap();
    let metadata = fragment.metadata();
    assert!(metadata.deletion_file.as_ref().unwrap().inline.is_none());

    let store = &table.state.storage;
    let before = store.io_stats_snapshot();
    assert_eq!(
        resolve_row_ids(table.view(), &[2, 1, 40], true)
            .await
            .unwrap()
            .unwrap(),
        [Some(RowAddress::new_from_parts(0, 2)), None, None]
    );
    let resolved = store.io_stats_snapshot();
    assert_eq!(resolved.read_iops - before.read_iops, 1);

    let identity = deletion_identity(table.view(), metadata, true)
        .unwrap()
        .unwrap();
    let from_resolver = load_deletions(table.view(), metadata, identity)
        .await
        .unwrap();
    let from_fragment = fragment.get_deletion_vector().await.unwrap().unwrap();
    assert_eq!(store.io_stats_snapshot().read_iops, resolved.read_iops);
    assert!(Arc::ptr_eq(&from_resolver, &from_fragment));

    let table = cold_table(written, 1 << 20, 1 << 20);
    let fragment = table.get_fragment(0).unwrap();
    let metadata = fragment.metadata();
    let identity = deletion_identity(table.view(), metadata, true)
        .unwrap()
        .unwrap();
    let store = &table.state.storage;
    let before = store.io_stats_snapshot();
    let (from_resolver, from_fragment) = tokio::try_join!(
        load_deletions(table.view(), metadata, identity),
        fragment.get_deletion_vector(),
    )
    .unwrap();
    assert_eq!(store.io_stats_snapshot().read_iops - before.read_iops, 1);
    assert!(Arc::ptr_eq(&from_resolver, &from_fragment.unwrap()));
}

#[rstest]
#[case::inline(false)]
#[case::spilled(true)]
#[tokio::test]
async fn shuffled_fragments_reuse_unchanged_sources_after_append_and_delete(#[case] spilled: bool) {
    let mut current = cold_table(shuffled_table(spilled, true).await, 1 << 20, 1 << 20);
    let old = current.clone();
    let ids = [9, 23, 9, u64::MAX];
    let expected = [
        Some(RowAddress::new_from_parts(0, 7)),
        Some(RowAddress::new_from_parts(0, 9)),
        Some(RowAddress::new_from_parts(0, 7)),
        None,
    ];
    assert_eq!(
        resolve_row_ids(old.view(), &ids, true)
            .await
            .unwrap()
            .unwrap(),
        expected
    );
    let batch = arrow_array::record_batch!(("i", Int32, [40, 41])).unwrap();
    append(&mut current, batch).await;
    let before = current.state.storage.io_stats_snapshot();
    assert_eq!(
        resolve_row_ids(current.view(), &ids, true)
            .await
            .unwrap()
            .unwrap(),
        expected
    );
    assert_eq!(
        current.state.storage.io_stats_snapshot().read_bytes,
        before.read_bytes,
        "append must preserve prepared shuffled fragment lookups"
    );
    let values = take_values(&current, &[9, 23, 9, 40]).await;
    assert_eq!(values, &[7, 9, 7, 40]);
    delete(&mut current, |i| i == 7).await;
    let changed = current
        .manifest
        .fragments
        .iter()
        .find(|f| f.deletion_file.is_some())
        .unwrap();
    let before = current.state.storage.io_stats_snapshot();
    let file = changed.deletion_file.as_ref().unwrap();
    lance_table::io::deletion::read_deletion_file(
        changed.id,
        file,
        &current.view().dataset_dir_for_deletion(file).unwrap(),
        current.storage(file.base_id).await.unwrap().as_ref(),
    )
    .await
    .unwrap();
    let deletion_bytes = current.state.storage.io_stats_snapshot().read_bytes - before.read_bytes;
    let before = current.state.storage.io_stats_snapshot();
    let deleted = [None, expected[1], None, None];
    assert_eq!(
        resolve_row_ids(current.view(), &ids, true)
            .await
            .unwrap()
            .unwrap(),
        deleted
    );
    assert_eq!(
        current.state.storage.io_stats_snapshot().read_bytes - before.read_bytes,
        deletion_bytes,
        "a deletion must read only visibility, never the unchanged row-ID source"
    );
    let before = current.state.storage.io_stats_snapshot();
    for _ in 0..3 {
        assert_eq!(
            resolve_row_ids(old.view(), &ids, true)
                .await
                .unwrap()
                .unwrap(),
            expected
        );
        assert_eq!(
            resolve_row_ids(current.view(), &ids, true)
                .await
                .unwrap()
                .unwrap(),
            deleted
        );
    }
    assert_eq!(
        current.state.storage.io_stats_snapshot().read_bytes,
        before.read_bytes
    );
}

fn encode_inline_ranges(ranges: &[Range<u64>]) -> lance_table::format::InlineRowIds {
    use prost::Message;
    let pb_seq = lance_table::format::pb::RowIdSequence {
        segments: ranges
            .iter()
            .map(|r| lance_table::format::pb::U64Segment {
                segment: Some(lance_table::format::pb::u64_segment::Segment::Range(
                    lance_table::format::pb::u64_segment::Range {
                        start: r.start,
                        end: r.end,
                    },
                )),
            })
            .collect(),
    };
    lance_table::format::InlineRowIds::from(pb_seq.encode_to_vec())
}

fn inline_deletion_file(
    deleted_offsets: impl IntoIterator<Item = u32>,
) -> lance_table::format::DeletionFile {
    let bitmap: RoaringBitmap = deleted_offsets.into_iter().collect();
    let num_deleted = bitmap.len() as usize;
    let mut encoded = Vec::new();
    bitmap.serialize_into(&mut encoded).unwrap();
    lance_table::format::DeletionFile {
        read_version: 1,
        id: 77,
        file_type: lance_table::format::DeletionFileType::Bitmap,
        num_deleted_rows: Some(num_deleted),
        base_id: None,
        path: None,
        inline: Some(encoded.into()),
    }
}

#[tokio::test]
async fn inline_wire_intra_fragment_duplicate_preserves_stock_pruning_semantics() {
    // 4,096 even IDs + trailing duplicate ID 42 (~40 KiB > INLINE_PREPARE_BYTES)
    let mut ranges: Vec<Range<u64>> = (0..4096u64).map(|i| (i * 2)..(i * 2 + 1)).collect();
    ranges.push(42..43);
    let inline = encode_inline_ranges(&ranges);
    assert!(inline.len() > INLINE_PREPARE_BYTES);

    let base = numbered_table(false).await;
    let make_table = |deletion: Option<lance_table::format::DeletionFile>| {
        let mut table = cold_table(base.clone(), 4 << 20, 4 << 20);
        let mut frag = table.manifest.fragments[0].clone();
        frag.row_id_meta = Some(RowIdMeta::Inline(inline.clone()));
        frag.physical_rows = Some(4097);
        frag.deletion_file = deletion;
        Arc::make_mut(&mut table.manifest).fragments = Arc::new(vec![frag]);
        Arc::make_mut(&mut table.manifest).next_row_id = 10_000;
        table
    };

    // Case A: 0 deletions -> querying unrelated ID 2 still errors at build time.
    let table_none = make_table(None);
    let err = resolve_row_ids(table_none.view(), &[2], true)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::Internal { .. }) && err.to_string().contains("multiple"),
        "expected duplicate physical position error, got {err:?}"
    );

    // Case B: single deletion on duplicate copy (< 50% pruning threshold) -> still errors.
    let table_one = make_table(Some(inline_deletion_file([4096])));
    let err = resolve_row_ids(table_one.view(), &[2, 42], true)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::Internal { .. }) && err.to_string().contains("multiple"),
        "below pruning threshold must keep unpruned duplicate error, got {err:?}"
    );

    // Case C: offsets 2048..=4096 deleted (2,049 / 4,097 >= 50%) -> stock prunes first,
    // removing trailing duplicate 42, so querying 2 and 42 succeeds.
    let table_pruned = make_table(Some(inline_deletion_file(2048..=4096)));
    assert_eq!(
        resolve_row_ids(table_pruned.view(), &[2, 42], true)
            .await
            .unwrap()
            .unwrap(),
        vec![
            Some(RowAddress::new_from_parts(0, 1)),
            Some(RowAddress::new_from_parts(0, 21)),
        ]
    );
}

#[tokio::test]
async fn inline_wire_cross_fragment_update_vs_live_duplicate() {
    let ranges0: Vec<Range<u64>> = (0..4096u64).map(|i| (i * 2)..(i * 2 + 1)).collect();
    let ranges1: Vec<Range<u64>> = (0..4096u64)
        .map(|i| {
            let id = if i == 100 { 42 } else { 20_000 + i * 2 };
            id..id + 1
        })
        .collect();
    let inline0 = encode_inline_ranges(&ranges0);
    let inline1 = encode_inline_ranges(&ranges1);
    assert!(inline0.len() > INLINE_PREPARE_BYTES && inline1.len() > INLINE_PREPARE_BYTES);

    let base = numbered_table(false).await;
    let build_table = |delete_old: bool| {
        let mut table = cold_table(base.clone(), 4 << 20, 4 << 20);
        let mut f0 = table.manifest.fragments[0].clone();
        f0.id = 0;
        f0.row_id_meta = Some(RowIdMeta::Inline(inline0.clone()));
        f0.physical_rows = Some(4096);
        f0.deletion_file = delete_old.then(|| inline_deletion_file([21]));
        let mut f1 = table.manifest.fragments[1].clone();
        f1.id = 1;
        f1.row_id_meta = Some(RowIdMeta::Inline(inline1.clone()));
        f1.physical_rows = Some(4096);
        f1.deletion_file = None;
        Arc::make_mut(&mut table.manifest).fragments = Arc::new(vec![f0, f1]);
        Arc::make_mut(&mut table.manifest).next_row_id = 40_000;
        table
    };

    // Valid cross-fragment update: old copy deleted in f0, live copy in f1 at offset 100.
    let valid = build_table(true);
    assert_eq!(
        resolve_row_ids(valid.view(), &[2, 42], true)
            .await
            .unwrap()
            .unwrap(),
        vec![
            Some(RowAddress::new_from_parts(0, 1)),
            Some(RowAddress::new_from_parts(1, 100)),
        ]
    );
    // Confirm both fragments actually used InlineRangeWireIndex.
    for frag in valid.manifest.fragments.iter() {
        let key = PreparedRowIdFragmentKey {
            source: sequence_identity(valid.view(), frag).unwrap(),
            deletion: None,
        };
        let cached = valid.state.index_cache.get_with_key(&key).await.unwrap();
        assert!(needs_inline_bytes(&cached));
    }

    // Corrupt cross-fragment duplicate: both copies live -> Error::Internal.
    let dup = build_table(false);
    let err = resolve_row_ids(dup.view(), &[42], true).await.unwrap_err();
    assert!(
        matches!(err, Error::Internal { .. })
            && err.to_string().contains("live in multiple fragments"),
        "expected cross-fragment duplicate error, got {err:?}"
    );
}

#[tokio::test]
async fn deletion_error_boundary_and_single_range_metadata_validation() {
    // 1. Large inline wire index with missing external deletion file:
    //    - span-interior hole (3) errors
    //    - exact hit (42) errors
    //    - span-exterior miss (9_999) succeeds once span is known
    let ranges: Vec<Range<u64>> = (0..4096u64).map(|i| (i * 2)..(i * 2 + 1)).collect();
    let inline = encode_inline_ranges(&ranges);
    let base = numbered_table(false).await;
    let missing_del = lance_table::format::DeletionFile {
        read_version: 1,
        id: 999,
        file_type: lance_table::format::DeletionFileType::Bitmap,
        num_deleted_rows: Some(1),
        base_id: None,
        path: None,
        inline: None,
    };
    let mut table = cold_table(base.clone(), 4 << 20, 4 << 20);
    let mut f0 = table.manifest.fragments[0].clone();
    f0.id = 0;
    f0.row_id_meta = Some(RowIdMeta::Inline(inline.clone()));
    f0.physical_rows = Some(4096);
    f0.deletion_file = Some(missing_del.clone());
    Arc::make_mut(&mut table.manifest).fragments = Arc::new(vec![f0]);
    Arc::make_mut(&mut table.manifest).next_row_id = 20_000;

    // Span-exterior miss (9_999 > 8_190): succeeds without reading missing deletion file.
    assert_eq!(
        resolve_row_ids(table.view(), &[9_999], true)
            .await
            .unwrap()
            .unwrap(),
        vec![None]
    );
    // Span-interior hole (3 in 0..=8190): must load deletion file and error.
    assert!(resolve_row_ids(table.view(), &[3], true).await.is_err());
    // Exact hit (42): must load deletion file and error.
    assert!(resolve_row_ids(table.view(), &[42], true).await.is_err());

    // 2. Single-Range fast path: valid base + missing deletion object on span-exterior miss
    //    succeeds without I/O; unknown base_id returns InvalidInput even on span-exterior miss.
    let mut table_valid_base = cold_table(base.clone(), 4 << 20, 4 << 20);
    let mut sf = table_valid_base.manifest.fragments[0].clone();
    sf.id = 0;
    sf.row_id_meta = Some(RowIdMeta::Inline(encode_inline_ranges(&[0..10])));
    sf.physical_rows = Some(10);
    sf.deletion_file = Some(missing_del.clone());
    Arc::make_mut(&mut table_valid_base.manifest).fragments = Arc::new(vec![sf.clone()]);
    Arc::make_mut(&mut table_valid_base.manifest).next_row_id = 100;
    assert_eq!(
        resolve_row_ids(table_valid_base.view(), &[50], true)
            .await
            .unwrap()
            .unwrap(),
        vec![None]
    );

    let mut table_bad_base = table_valid_base.clone();
    let mut bad_del = missing_del;
    bad_del.base_id = Some(404);
    let mut bad_sf = sf.clone();
    bad_sf.deletion_file = Some(bad_del);
    Arc::make_mut(&mut table_bad_base.manifest).fragments = Arc::new(vec![bad_sf]);
    let err = resolve_row_ids(table_bad_base.view(), &[50], true)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }) && err.to_string().contains("base_id 404"),
        "unknown base_id on single-Range span-exterior miss must fail, got {err:?}"
    );

    // 3. Single-Range fast path with corrupt duplicate ROW_ID_FIELD_ID lineage carrier files
    //    must still fail on span-exterior miss.
    let mut table_bad_carrier = table_valid_base.clone();
    let mut dup_sf = sf;
    dup_sf.deletion_file = None;
    let mut carrier1 = dup_sf.files[0].clone();
    carrier1.fields = Arc::from([ROW_ID_FIELD_ID]);
    carrier1.column_indices = Arc::from([0]);
    let mut carrier2 = carrier1.clone();
    carrier2.path = "dup_carrier.lance".to_owned();
    dup_sf.files = vec![carrier1, carrier2];
    Arc::make_mut(&mut table_bad_carrier.manifest).fragments = Arc::new(vec![dup_sf]);
    assert!(
        resolve_row_ids(table_bad_carrier.view(), &[50], true)
            .await
            .is_err()
    );
}

#[tokio::test]
async fn inline_wire_cache_entry_holds_no_manifest_or_bytes_reference() {
    let ranges: Vec<Range<u64>> = (0..4096u64).map(|i| (i * 2)..(i * 2 + 1)).collect();
    let inline = encode_inline_ranges(&ranges);
    assert!(inline.len() > INLINE_PREPARE_BYTES);

    let base = numbered_table(false).await;
    // metadata_cache = 0 ensures the manifest is not retained by metadata cache.
    let mut table = cold_table(base, 4 << 20, 0);
    let mut f0 = table.manifest.fragments[0].clone();
    f0.id = 0;
    f0.row_id_meta = Some(RowIdMeta::Inline(inline));
    f0.physical_rows = Some(4096);
    f0.deletion_file = None;
    Arc::make_mut(&mut table.manifest).fragments = Arc::new(vec![f0]);
    Arc::make_mut(&mut table.manifest).next_row_id = 10_000;

    let index_cache = table.state.index_cache.clone();
    let key = PreparedRowIdFragmentKey {
        source: sequence_identity(table.view(), &table.manifest.fragments[0]).unwrap(),
        deletion: None,
    };
    assert_eq!(
        resolve_row_ids(table.view(), &[42], true)
            .await
            .unwrap()
            .unwrap(),
        vec![Some(RowAddress::new_from_parts(0, 21))]
    );
    let cached = index_cache.get_with_key(&key).await.unwrap();
    assert!(needs_inline_bytes(&cached));
    // Dropping the table releases the Arc<Manifest> even while PreparedFragment stays cached.
    let manifest_weak = Arc::downgrade(&table.manifest);
    drop(table);
    assert!(
        manifest_weak.upgrade().is_none(),
        "cached InlineRangeWireIndex must not retain Manifest or InlineRowIds bytes"
    );
    assert!(cached.deep_size_of() > 0);
}

#[tokio::test]
async fn inline_wire_accepts_non_minimal_field_key_above_prepare_threshold() {
    let ranges: Vec<Range<u64>> = (0..4_096u64).map(|i| (i * 2)..(i * 2 + 1)).collect();
    let canonical = encode_inline_ranges(&ranges);
    assert!(canonical.len() > INLINE_PREPARE_BYTES);
    assert_eq!(canonical[0], 0x0a);
    let mut padded = Vec::with_capacity(canonical.len() + 1);
    padded.extend_from_slice(&[0x8a, 0x00]);
    padded.extend_from_slice(&canonical[1..]);

    let expected_seq = lance_table::rowids::read_row_ids(&padded).unwrap();
    assert_eq!(expected_seq.len(), 4_096);

    let base = numbered_table(false).await;
    let mut table = cold_table(base, 4 << 20, 0);
    let mut f0 = table.manifest.fragments[0].clone();
    f0.id = 0;
    f0.row_id_meta = Some(RowIdMeta::Inline(padded.into()));
    f0.physical_rows = Some(4_096);
    f0.deletion_file = None;
    Arc::make_mut(&mut table.manifest).fragments = Arc::new(vec![f0]);
    Arc::make_mut(&mut table.manifest).next_row_id = 10_000;

    let ids = [0u64, 2, 42, 4_096, 8_190, 8_191];
    let got = resolve_row_ids(table.view(), &ids, true)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        got,
        vec![
            Some(RowAddress::new_from_parts(0, 0)),
            Some(RowAddress::new_from_parts(0, 1)),
            Some(RowAddress::new_from_parts(0, 21)),
            Some(RowAddress::new_from_parts(0, 2048)),
            Some(RowAddress::new_from_parts(0, 4095)),
            None,
        ]
    );
}

#[tokio::test]
async fn dataset_inline_take_matches_oracle_on_bitmap_and_sorted_array_batches() {
    let base = numbered_table(false).await;
    let mut table = cold_table(base, 4 << 20, 4 << 20);

    // Fragment 0: RangeWithBitmap over 0..1000 with 10% deleted + 1% updated (90, 190, ...).
    let mut seq0 = RowIdSequence::from(0..1000);
    let dels0: Vec<u32> = (0..1000u32)
        .filter(|i| i % 100 < 10 || i % 100 == 90)
        .collect();
    seq0.mask(dels0).unwrap();
    // Fragment 1: SortedArray of the 10 updated row IDs spanning 90..990.
    let seq1 = RowIdSequence::try_from_iter((0..10u64).map(|k| k * 100 + 90)).unwrap();

    let mut f0 = table.manifest.fragments[0].clone();
    f0.id = 0;
    f0.row_id_meta = Some(RowIdMeta::Inline(
        lance_table::rowids::write_row_ids(&seq0).into(),
    ));
    f0.physical_rows = Some(seq0.len() as usize);
    f0.deletion_file = None;

    let mut f1 = table.manifest.fragments[1].clone();
    f1.id = 1;
    f1.row_id_meta = Some(RowIdMeta::Inline(
        lance_table::rowids::write_row_ids(&seq1).into(),
    ));
    f1.physical_rows = Some(seq1.len() as usize);
    f1.deletion_file = None;

    Arc::make_mut(&mut table.manifest).fragments = Arc::new(vec![f0, f1]);
    Arc::make_mut(&mut table.manifest).next_row_id = 2000;

    let oracle_table = cold_table(table.clone(), 4 << 20, 4 << 20);
    let oracle = get_row_id_index_with_cache(&oracle_table, true, &oracle_table.state.index_cache)
        .await
        .unwrap()
        .unwrap();

    // Single-row cold takes (bitmap hit, bitmap hole, updated SortedArray hit, missing).
    for id in [0u64, 10, 90, 555, 990, 1500] {
        let got = try_resolve_inline_take_row_ids(table.view(), &[id])
            .await
            .unwrap()
            .expect("compact inline bitmap + sorted-array snapshot must hit wire fast path");
        assert_eq!(got, vec![oracle.get(id).unwrap()], "id={id}");
    }

    // 100-row batch with out-of-order IDs, duplicates, holes, and missing IDs.
    let batch_ids: Vec<u64> = (0..100u64)
        .rev()
        .map(|i| if i % 10 == 0 { 90 } else { i * 11 })
        .collect();
    let got = try_resolve_inline_take_row_ids(table.view(), &batch_ids)
        .await
        .unwrap()
        .expect("100-row batch must hit wire fast path");
    assert_eq!(got, oracle.get_many(&batch_ids).unwrap());
}

#[tokio::test]
async fn dataset_inline_take_preserves_metadata_errors_and_manifest_view_isolation() {
    let table_dir = tempfile::tempdir().unwrap();
    let base = numbered_table_at(table_dir.path().to_str().unwrap()).await;
    let mut table = cold_table(base, 4 << 20, 4 << 20);

    let mut seq0 = RowIdSequence::from(0..100);
    // Interior holes keep declared bounds 0..=99 while omitting id 5.
    seq0.mask([5, 15, 25]).unwrap();
    let mut f0 = table.manifest.fragments[0].clone();
    f0.id = 0;
    f0.row_id_meta = Some(RowIdMeta::Inline(
        lance_table::rowids::write_row_ids(&seq0).into(),
    ));
    f0.physical_rows = Some(97);
    f0.deletion_file = Some(lance_table::format::DeletionFile {
        read_version: 1,
        id: 777,
        file_type: lance_table::format::DeletionFileType::Bitmap,
        num_deleted_rows: Some(1),
        base_id: Some(404),
        path: None,
        inline: None,
    });
    Arc::make_mut(&mut table.manifest).fragments = Arc::new(vec![f0.clone()]);
    Arc::make_mut(&mut table.manifest).next_row_id = 500;

    // Out-of-bounds IDs (>= next_row_id) must short-circuit before fragment
    // metadata validation, matching `resolve_row_ids`.
    assert_eq!(
        resolve_take_row_ids(table.view(), &[500, 501], true, RowIdLookup::Fragments)
            .await
            .unwrap()
            .unwrap(),
        vec![None, None]
    );

    // Unknown base_id must still error even on an in-bounds span-exterior miss.
    let err = resolve_take_row_ids(table.view(), &[250], true, RowIdLookup::Fragments)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }) && err.to_string().contains("base_id 404"),
        "unexpected error: {err:?}"
    );

    // Missing deletion file must error on span-interior bitmap hole (id=5 in 0..=99).
    let mut table_missing_del = cold_table(table.clone(), 4 << 20, 4 << 20);
    let mut f0_missing = f0.clone();
    f0_missing.deletion_file.as_mut().unwrap().base_id = None;
    Arc::make_mut(&mut table_missing_del.manifest).fragments = Arc::new(vec![f0_missing]);
    assert!(
        resolve_take_row_ids(table_missing_del.view(), &[5], true, RowIdLookup::Fragments)
            .await
            .is_err()
    );

    // Duplicate ROW_ID_FIELD_ID carrier must still error on span-exterior miss.
    let mut table_dup_carrier = cold_table(table.clone(), 4 << 20, 4 << 20);
    let mut f0_dup = f0;
    f0_dup.deletion_file = None;
    let mut c1 = f0_dup.files[0].clone();
    c1.fields = Arc::from([ROW_ID_FIELD_ID]);
    c1.column_indices = Arc::from([0]);
    let mut c2 = c1.clone();
    c2.path = "dup_carrier.lance".to_owned();
    f0_dup.files = vec![c1, c2];
    Arc::make_mut(&mut table_dup_carrier.manifest).fragments = Arc::new(vec![f0_dup]);
    assert!(
        resolve_take_row_ids(
            table_dup_carrier.view(),
            &[250],
            true,
            RowIdLookup::Fragments
        )
        .await
        .is_err()
    );

    // Shared-session manifest views with different base_paths must use distinct deletion vectors.
    let dir_a = tempfile::tempdir().unwrap();
    let dir_b = tempfile::tempdir().unwrap();
    let store_local = lance_io::storage::Storage::local();
    let path_a = lance_io::storage::Path::from_absolute_path(dir_a.path()).unwrap();
    let path_b = lance_io::storage::Path::from_absolute_path(dir_b.path()).unwrap();
    let del_a = lance_table::io::deletion::write_deletion_file(
        &path_a,
        0,
        1,
        &DeletionVector::from_iter([0u32]), // deletes row_id 0
        &store_local,
        0,
    )
    .await
    .unwrap()
    .unwrap();
    let del_b = lance_table::io::deletion::write_deletion_file(
        &path_b,
        0,
        1,
        &DeletionVector::from_iter([1u32]), // deletes row_id 1
        &store_local,
        0,
    )
    .await
    .unwrap()
    .unwrap();
    // Give both directories the identical deletion filename (`del_a.id`)
    // with distinct deletion bitmaps.
    std::fs::rename(
        dir_b
            .path()
            .join(lance_table::io::deletion::relative_deletion_file_path(
                0, &del_b,
            )),
        dir_b
            .path()
            .join(lance_table::io::deletion::relative_deletion_file_path(
                0, &del_a,
            )),
    )
    .unwrap();

    let mut view_a = cold_table(table_missing_del.clone(), 4 << 20, 4 << 20);
    let mut f_a = view_a.manifest.fragments[0].clone();
    f_a.deletion_file = Some(lance_table::format::DeletionFile {
        base_id: Some(1),
        ..del_a
    });
    Arc::make_mut(&mut view_a.manifest).fragments = Arc::new(vec![f_a]);
    Arc::make_mut(&mut view_a.manifest).base_paths.insert(
        1,
        lance_table::format::BasePath::new(
            1,
            dir_a.path().to_str().unwrap().to_owned(),
            None,
            true,
        ),
    );

    // View B shares the exact same session, index_cache, version, and e_tag,
    // differing only in `base_paths[1]`.
    let mut view_b = view_a.clone();
    Arc::make_mut(&mut view_b.manifest).base_paths.insert(
        1,
        lance_table::format::BasePath::new(
            1,
            dir_b.path().to_str().unwrap().to_owned(),
            None,
            true,
        ),
    );

    assert_eq!(
        resolve_take_row_ids(view_a.view(), &[0, 500, 1], true, RowIdLookup::Fragments)
            .await
            .unwrap()
            .unwrap(),
        vec![None, None, Some(RowAddress::new_from_parts(0, 1))]
    );
    assert_eq!(
        resolve_take_row_ids(view_b.view(), &[0, 500, 1], true, RowIdLookup::Fragments)
            .await
            .unwrap()
            .unwrap(),
        vec![Some(RowAddress::new_from_parts(0, 0)), None, None]
    );

    // Pre-warming full `RowIdIndex` on both views in the shared session must
    // keep their `base_paths`-qualified deletion vectors isolated too.
    let _ = get_row_id_index(&view_a).await.unwrap().unwrap();
    let _ = get_row_id_index(&view_b).await.unwrap().unwrap();
    assert_eq!(
        resolve_take_row_ids(view_a.view(), &[0, 1], true, RowIdLookup::Fragments)
            .await
            .unwrap()
            .unwrap(),
        vec![None, Some(RowAddress::new_from_parts(0, 1))]
    );
    assert_eq!(
        resolve_take_row_ids(view_b.view(), &[0, 1], true, RowIdLookup::Fragments)
            .await
            .unwrap()
            .unwrap(),
        vec![Some(RowAddress::new_from_parts(0, 0)), None]
    );
}

#[tokio::test]
async fn dataset_ignore_deletions_uses_declared_bitmap_bounds_for_overlap() {
    use prost::Message;
    let base = numbered_table(false).await;
    let mut table = cold_table(base, 4 << 20, 4 << 20);
    // Fragment 0 declares RangeWithBitmap 10..13 with endpoint hole at 10 (contains 11, 12).
    let seq0_bytes = lance_table::format::pb::RowIdSequence {
        segments: vec![lance_table::format::pb::U64Segment {
            segment: Some(
                lance_table::format::pb::u64_segment::Segment::RangeWithBitmap(
                    lance_table::format::pb::u64_segment::RangeWithBitmap {
                        start: 10,
                        end: 13,
                        bitmap: vec![0b0000_0110],
                    },
                ),
            ),
        }],
    }
    .encode_to_vec();
    let mut f0 = table.manifest.fragments[0].clone();
    f0.id = 0;
    f0.row_id_meta = Some(RowIdMeta::Inline(seq0_bytes.into()));
    f0.physical_rows = Some(2);
    f0.deletion_file = Some(inline_deletion_file([0u32])); // deletes offset 0 (row_id 11)

    let mut f1 = table.manifest.fragments[0].clone();
    f1.id = 1;
    f1.row_id_meta = Some(RowIdMeta::Inline(
        lance_table::rowids::write_row_ids(&RowIdSequence::from(10..11)).into(),
    ));
    f1.physical_rows = Some(1);
    f1.deletion_file = None;

    Arc::make_mut(&mut table.manifest).fragments = Arc::new(vec![f0, f1]);
    Arc::make_mut(&mut table.manifest).next_row_id = 100;

    // Declared bounds (10..=12 vs 10..=10) overlap at 10, so `with_deletions = false`
    // must still filter deleted row_id 11 in fragment 0, matching `resolve_row_ids`.
    assert_eq!(
        resolve_take_row_ids(table.view(), &[11], false, RowIdLookup::Fragments)
            .await
            .unwrap()
            .unwrap(),
        vec![None]
    );
    assert_eq!(
        resolve_take_row_ids(table.view(), &[12], false, RowIdLookup::Fragments)
            .await
            .unwrap()
            .unwrap(),
        vec![Some(RowAddress::new_from_parts(0, 1))]
    );
}

#[tokio::test]
async fn dataset_warm_tail_point_take_above_segment_cap_uses_inline_wire_index() {
    // 4,096 ascending Range segments (> INLINE_WIRE_LOOKUP_MAX_SEGMENTS = 512)
    // must fall back to `resolve_row_ids` and populate `InlineRangeWireIndex`.
    let ranges: Vec<Range<u64>> = (0..4_096u64).map(|i| (i * 2)..(i * 2 + 1)).collect();
    let inline = encode_inline_ranges(&ranges);
    assert!(inline.len() > INLINE_PREPARE_BYTES);

    let base = numbered_table(false).await;
    let mut table = cold_table(base, 4 << 20, 4 << 20);
    let mut f0 = table.manifest.fragments[0].clone();
    f0.id = 0;
    f0.row_id_meta = Some(RowIdMeta::Inline(inline));
    f0.physical_rows = Some(4_096);
    f0.deletion_file = None;
    Arc::make_mut(&mut table.manifest).fragments = Arc::new(vec![f0]);
    Arc::make_mut(&mut table.manifest).next_row_id = 10_000;

    let tail_id = 4_095 * 2;
    assert_eq!(
        resolve_take_row_ids(table.view(), &[tail_id], true, RowIdLookup::Fragments)
            .await
            .unwrap()
            .unwrap(),
        vec![Some(RowAddress::new_from_parts(0, 4_095))]
    );
    let key = PreparedRowIdFragmentKey {
        source: sequence_identity(table.view(), &table.manifest.fragments[0]).unwrap(),
        deletion: None,
    };
    let cached = table.state.index_cache.get_with_key(&key).await.unwrap();
    assert!(
        needs_inline_bytes(&cached),
        "fragments above INLINE_WIRE_LOOKUP_MAX_SEGMENTS must use InlineRangeWireIndex"
    );
}

#[tokio::test]
async fn dataset_warm_merged_group_preserves_ignore_deletions_and_view_isolation() {
    use crate::rowids::group::SnapshotRowIdRouteKey;
    use arrow_array::{Int32Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};

    // Build 66 fragments (> GROUP_OVERLAP_THRESHOLD = 64):
    // - Fragments 0..65 overlap in ID space (interleaved SortedArray) to trigger MergedSourceGroup.
    // - Fragment 65 is a disjoint Range(100_000..100_010) with row offset 0 (row_id 100_000) deleted.
    let schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        DataType::Int32,
        false,
    )]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from_iter_values(0..10))],
    )
    .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let params = WriteParams {
        enable_stable_row_ids: true,
        ..Default::default()
    };
    let table = InsertBuilder::new(dir.path().to_str().unwrap())
        .with_params(&params)
        .execute(vec![batch])
        .await
        .unwrap();

    let dir_a = tempfile::tempdir().unwrap();
    let dir_b = tempfile::tempdir().unwrap();
    let store_local = lance_io::storage::Storage::local();
    let path_a = lance_io::storage::Path::from_absolute_path(dir_a.path()).unwrap();
    let path_b = lance_io::storage::Path::from_absolute_path(dir_b.path()).unwrap();
    let del_a = lance_table::io::deletion::write_deletion_file(
        &path_a,
        65,
        1,
        &DeletionVector::from_iter([0u32]), // deletes row_id 100_000 in view A
        &store_local,
        7,
    )
    .await
    .unwrap()
    .unwrap();
    let del_b = lance_table::io::deletion::write_deletion_file(
        &path_b,
        65,
        1,
        &DeletionVector::from_iter([1u32]), // deletes row_id 100_001 in view B
        &store_local,
        0,
    )
    .await
    .unwrap()
    .unwrap();
    std::fs::rename(
        dir_b
            .path()
            .join(lance_table::io::deletion::relative_deletion_file_path(
                65, &del_b,
            )),
        dir_b
            .path()
            .join(lance_table::io::deletion::relative_deletion_file_path(
                65, &del_a,
            )),
    )
    .unwrap();

    let template = table.manifest.fragments[0].clone();
    let mut fragments = Vec::with_capacity(66);
    for f in 0..66usize {
        let mut frag = template.clone();
        frag.id = f as u64;
        if f < 65 {
            let ids: Vec<u64> = (0..8u64).map(|o| o * 65 + f as u64).collect();
            let seq = RowIdSequence::try_from_iter(ids).unwrap();
            frag.row_id_meta = Some(RowIdMeta::Inline(
                lance_table::rowids::write_row_ids(&seq).into(),
            ));
            frag.physical_rows = Some(8);
            frag.deletion_file = None;
        } else {
            let seq = RowIdSequence::from(100_000..100_010);
            frag.row_id_meta = Some(RowIdMeta::Inline(
                lance_table::rowids::write_row_ids(&seq).into(),
            ));
            frag.physical_rows = Some(10);
            frag.deletion_file = Some(lance_table::format::DeletionFile {
                base_id: Some(1),
                ..del_a.clone()
            });
        }
        fragments.push(frag);
    }
    let mut view_a = cold_table(table, 16 << 20, 16 << 20);
    Arc::make_mut(&mut view_a.manifest).fragments = Arc::new(fragments);
    Arc::make_mut(&mut view_a.manifest).next_row_id = 200_000;
    Arc::make_mut(&mut view_a.manifest).base_paths.insert(
        1,
        lance_table::format::BasePath::new(
            1,
            dir_a.path().to_str().unwrap().to_owned(),
            None,
            true,
        ),
    );

    // Warm the MergedSourceGroup route on view_a.
    assert_eq!(
        resolve_row_ids(view_a.view(), &[0, 100_000, 100_001], true)
            .await
            .unwrap()
            .unwrap(),
        vec![
            Some(RowAddress::new_from_parts(0, 0)),
            None,
            Some(RowAddress::new_from_parts(65, 1)),
        ]
    );

    // Assert the SnapshotRowIdRoute is resident in view_a's row_visibility_cache.
    let (route_cache_a, e_tag_a) = view_a
        .state
        .row_visibility_cache(&view_a.manifest, &view_a.state.index_cache);
    assert!(
        route_cache_a
            .get_with_key(&SnapshotRowIdRouteKey {
                version: view_a.manifest.version,
                e_tag: e_tag_a.unwrap_or_default(),
            })
            .await
            .is_some(),
        "MergedSourceGroup route must be resident before checking warm take guards"
    );

    // Guard 1: `ignore_deletions` (`with_deletions = false`) point take on
    // disjoint fragment 65 must NOT reuse the deletion-filtering group and
    // must return the physical address of deleted row 100_000.
    assert_eq!(
        resolve_take_row_ids(view_a.view(), &[100_000], false, RowIdLookup::Fragments)
            .await
            .unwrap()
            .unwrap(),
        vec![Some(RowAddress::new_from_parts(65, 0))]
    );

    // Guard 2: A second manifest view sharing `(version, e_tag)` and session
    // with different `base_paths[1]` must NOT reuse view_a's route/deletions.
    let mut view_b = view_a.clone();
    Arc::make_mut(&mut view_b.manifest).base_paths.insert(
        1,
        lance_table::format::BasePath::new(
            1,
            dir_b.path().to_str().unwrap().to_owned(),
            None,
            true,
        ),
    );
    assert_eq!(
        resolve_take_row_ids(
            view_b.view(),
            &[100_000, 100_001],
            true,
            RowIdLookup::Fragments
        )
        .await
        .unwrap()
        .unwrap(),
        vec![Some(RowAddress::new_from_parts(65, 0)), None]
    );
}

#[tokio::test]
async fn dataset_cross_bucket_manifest_views_isolate_base_storages() {
    #[derive(Debug)]
    struct MultiBucketMemoryProvider {
        buckets: std::collections::HashMap<String, Arc<dyn lance_io::storage::StorageBackend>>,
    }

    #[lance_derive::async_trait]
    impl lance_io::storage::StorageProvider for MultiBucketMemoryProvider {
        async fn new_backend(
            &self,
            base_path: url::Url,
            _params: &lance_io::storage::StorageParams,
        ) -> Result<lance_io::storage::BackendConfig> {
            let host = base_path.host_str().unwrap_or_default();
            let backend = self
                .buckets
                .get(host)
                .cloned()
                .ok_or_else(|| Error::invalid_input(format!("unknown mock bucket {host}")))?;
            let mut config = lance_io::storage::BackendConfig::new(backend, "mockbucket");
            config.store_prefix = Some(format!("mockbucket${host}"));
            config.list_is_lexically_ordered = true;
            Ok(config)
        }

        fn calculate_storage_prefix(
            &self,
            url: &url::Url,
            _storage_options: Option<&std::collections::HashMap<String, String>>,
        ) -> Result<String> {
            Ok(format!("mockbucket${}", url.host_str().unwrap_or_default()))
        }
    }

    let backend_a = lance_io::utils::testing::memory_backend();
    let backend_b = lance_io::utils::testing::memory_backend();
    let registry = Arc::new(lance_io::storage::StorageRegistry::default());
    registry.insert(
        "mockbucket",
        Arc::new(MultiBucketMemoryProvider {
            buckets: [
                ("bucket-a".to_owned(), backend_a),
                ("bucket-b".to_owned(), backend_b),
            ]
            .into_iter()
            .collect(),
        }),
    );
    let (store_a, _) = lance_io::storage::Storage::from_uri_and_params(
        registry.clone(),
        "mockbucket://bucket-a/root",
        &Default::default(),
    )
    .await
    .unwrap();
    let (store_b, _) = lance_io::storage::Storage::from_uri_and_params(
        registry.clone(),
        "mockbucket://bucket-b/root",
        &Default::default(),
    )
    .await
    .unwrap();
    let root = lance_io::storage::Path::from("root");

    let del_a = lance_table::io::deletion::write_deletion_file(
        &root,
        0,
        1,
        &DeletionVector::from_iter([0u32]), // deletes offset 0 in bucket-a
        &store_a,
        0,
    )
    .await
    .unwrap()
    .unwrap();
    let del_b = lance_table::io::deletion::write_deletion_file(
        &root,
        0,
        1,
        &DeletionVector::from_iter([1u32]), // deletes offset 1 in bucket-b
        &store_b,
        0,
    )
    .await
    .unwrap()
    .unwrap();
    // Store bucket-b's deletion vector at the exact same object key as bucket-a.
    let src_b = lance_table::io::deletion::deletion_file_path(&root, 0, &del_b);
    let dst_b = lance_table::io::deletion::deletion_file_path(&root, 0, &del_a);
    store_b.copy(&src_b, &dst_b).await.unwrap();

    let base = numbered_table(false).await;
    let mut view_a = base;
    view_a
        .state
        .set_session(Arc::new(session(4 << 20, 4 << 20, registry)));
    view_a.state.base_store_params = Some(Arc::new(std::collections::HashMap::from([
        ("mockbucket://bucket-a/root".to_owned(), Default::default()),
        ("mockbucket://bucket-b/root".to_owned(), Default::default()),
    ])));

    let mut seq0 = RowIdSequence::from(0..10);
    seq0.mask([5]).unwrap(); // RangeWithHoles so the inline wire path exercises deletions
    let mut f0 = view_a.manifest.fragments[0].clone();
    f0.id = 0;
    f0.row_id_meta = Some(RowIdMeta::Inline(
        lance_table::rowids::write_row_ids(&seq0).into(),
    ));
    f0.physical_rows = Some(9);
    f0.deletion_file = Some(lance_table::format::DeletionFile {
        base_id: Some(1),
        ..del_a
    });
    Arc::make_mut(&mut view_a.manifest).fragments = Arc::new(vec![f0]);
    Arc::make_mut(&mut view_a.manifest).next_row_id = 100;
    Arc::make_mut(&mut view_a.manifest).base_paths.insert(
        1,
        lance_table::format::BasePath::new(1, "mockbucket://bucket-a/root".to_owned(), None, true),
    );

    // Clone shares TableState::base_stores, metadata_cache, and session.
    let mut view_b = view_a.clone();
    Arc::make_mut(&mut view_b.manifest).base_paths.insert(
        1,
        lance_table::format::BasePath::new(1, "mockbucket://bucket-b/root".to_owned(), None, true),
    );

    // Cold reads on both views must resolve distinct bucket stores.
    assert_eq!(
        resolve_take_row_ids(view_a.view(), &[0, 1], true, RowIdLookup::Fragments)
            .await
            .unwrap()
            .unwrap(),
        vec![None, Some(RowAddress::new_from_parts(0, 1))]
    );
    assert_eq!(
        resolve_take_row_ids(view_b.view(), &[0, 1], true, RowIdLookup::Fragments)
            .await
            .unwrap()
            .unwrap(),
        vec![Some(RowAddress::new_from_parts(0, 0)), None]
    );

    // Pre-warming full RowIdIndex on both views must also stay isolated.
    let _ = get_row_id_index(&view_a).await.unwrap().unwrap();
    let _ = get_row_id_index(&view_b).await.unwrap().unwrap();
    assert_eq!(
        resolve_take_row_ids(view_a.view(), &[0, 1], true, RowIdLookup::Fragments)
            .await
            .unwrap()
            .unwrap(),
        vec![None, Some(RowAddress::new_from_parts(0, 1))]
    );
    assert_eq!(
        resolve_take_row_ids(view_b.view(), &[0, 1], true, RowIdLookup::Fragments)
            .await
            .unwrap()
            .unwrap(),
        vec![Some(RowAddress::new_from_parts(0, 0)), None]
    );
}

#[tokio::test]
async fn dataset_warm_row_id_index_honors_next_row_id_upper_bound() {
    let base = numbered_table(false).await;
    let mut table = cold_table(base, 4 << 20, 4 << 20);
    let mut f0 = table.manifest.fragments[0].clone();
    f0.id = 0;
    f0.row_id_meta = Some(RowIdMeta::Inline(
        lance_table::rowids::write_row_ids(&RowIdSequence::from(0..3)).into(),
    ));
    f0.physical_rows = Some(3);
    f0.deletion_file = None;
    Arc::make_mut(&mut table.manifest).fragments = Arc::new(vec![f0]);
    // Exclusive upper bound is 2, even though the fragment contains 0..3.
    Arc::make_mut(&mut table.manifest).next_row_id = 2;

    // Cold path filters id 2 out while preserving order.
    assert_eq!(
        resolve_take_row_ids(table.view(), &[2, 0, 2, 1], true, RowIdLookup::Fragments)
            .await
            .unwrap()
            .unwrap(),
        vec![
            None,
            Some(RowAddress::new_from_parts(0, 0)),
            None,
            Some(RowAddress::new_from_parts(0, 1)),
        ]
    );

    // Pre-warmed full RowIdIndex must return the exact same result.
    let _ = get_row_id_index(&table).await.unwrap().unwrap();
    assert_eq!(
        resolve_take_row_ids(table.view(), &[2, 0, 2, 1], true, RowIdLookup::Fragments)
            .await
            .unwrap()
            .unwrap(),
        vec![
            None,
            Some(RowAddress::new_from_parts(0, 0)),
            None,
            Some(RowAddress::new_from_parts(0, 1)),
        ]
    );
}

#[tokio::test]
async fn dataset_ignore_deletions_bitmap_snapshot_preserves_overlapping_missing_deletion_error() {
    use prost::Message;
    let base = numbered_table(false).await;
    let mut table = cold_table(base, 4 << 20, 4 << 20);
    let bitmap_bytes = lance_table::format::pb::RowIdSequence {
        segments: vec![lance_table::format::pb::U64Segment {
            segment: Some(
                lance_table::format::pb::u64_segment::Segment::RangeWithBitmap(
                    lance_table::format::pb::u64_segment::RangeWithBitmap {
                        start: 0,
                        end: 4,
                        bitmap: vec![0b0000_1101], // IDs 0, 2, 3
                    },
                ),
            ),
        }],
    }
    .encode_to_vec();

    let template = table.manifest.fragments[0].clone();
    let mut f0 = template.clone();
    f0.id = 0;
    f0.row_id_meta = Some(RowIdMeta::Inline(bitmap_bytes.into()));
    f0.physical_rows = Some(3);
    f0.deletion_file = None;

    // Fragment 1 overlaps fragment 0's span and has a missing deletion file.
    let mut f1 = template.clone();
    f1.id = 1;
    f1.row_id_meta = Some(RowIdMeta::Inline(
        lance_table::rowids::write_row_ids(&RowIdSequence::from(1..2)).into(),
    ));
    f1.physical_rows = Some(1);
    f1.deletion_file = Some(lance_table::format::DeletionFile {
        read_version: 1,
        id: 999,
        file_type: lance_table::format::DeletionFileType::Bitmap,
        num_deleted_rows: Some(1),
        base_id: None,
        path: None,
        inline: None,
    });

    // Fragment 2 is disjoint from fragments 0 and 1.
    let mut f2 = template;
    f2.id = 2;
    f2.row_id_meta = Some(RowIdMeta::Inline(
        lance_table::rowids::write_row_ids(&RowIdSequence::from(100..104)).into(),
    ));
    f2.physical_rows = Some(4);
    f2.deletion_file = None;

    Arc::make_mut(&mut table.manifest).fragments = Arc::new(vec![f0, f1, f2]);
    Arc::make_mut(&mut table.manifest).next_row_id = 200;

    // Matches `get_row_id_index_with_cache(table, false, ..)`: querying disjoint id 100
    // on a bitmap snapshot still loads deletion files for overlapping fragments 0 & 1
    // and surfaces fragment 1's missing deletion file error.
    assert!(
        resolve_take_row_ids(table.view(), &[100], false, RowIdLookup::Fragments)
            .await
            .is_err()
    );
}

#[tokio::test]
async fn inline_deletion_contents_are_part_of_reuse_identity() {
    let mut table = numbered_table(false).await;
    let mut snapshots = Vec::new();
    for deleted_offset in [0u32, 1] {
        let mut encoded = Vec::new();
        RoaringBitmap::from_iter([deleted_offset])
            .serialize_into(&mut encoded)
            .unwrap();
        let mut fragments = table.manifest.fragments.as_ref().clone();
        // Inline contents determine visibility even if the file-like
        // identity fields are unchanged in a manifest supplied by a caller.
        fragments[0].deletion_file = Some(DeletionFile {
            read_version: 1,
            id: 42,
            file_type: DeletionFileType::Bitmap,
            num_deleted_rows: Some(1),
            base_id: None,
            path: None,
            inline: Some(encoded.into()),
        });
        table = replace_fragments(&table, fragments).await;
        let addresses = resolve_row_ids(table.view(), &[0, 1, 2], true)
            .await
            .unwrap()
            .unwrap();
        for (row_id, address) in addresses.into_iter().enumerate() {
            assert_eq!(
                address,
                if row_id == deleted_offset as usize {
                    None
                } else {
                    Some(RowAddress::new_from_parts(0, row_id as u32))
                }
            );
        }
        snapshots.push(table.clone());
    }
    assert_eq!(
        resolve_row_ids(snapshots[0].view(), &[0], true)
            .await
            .unwrap()
            .unwrap(),
        [None]
    );
    assert_eq!(
        resolve_row_ids(snapshots[1].view(), &[0], true)
            .await
            .unwrap()
            .unwrap(),
        [Some(RowAddress::new_from_parts(0, 0))]
    );
}

#[rstest]
#[case::inline(false)]
#[case::spilled(true)]
#[tokio::test]
async fn new_overlap_changes_effective_deletions(#[case] spilled: bool) {
    let mut current = numbered_table(spilled).await;
    delete(&mut current, |i| i == 7).await;
    let old = current.clone();
    let old_index = get_row_id_index_with_cache(&old, false, &old.state.index_cache)
        .await
        .unwrap()
        .unwrap();
    // Without overlap this mode deliberately maps even deleted IDs.
    assert!(old_index.get(7).unwrap().is_some());

    let batch = arrow_array::record_batch!(("i", Int32, [400])).unwrap();
    append(&mut current, batch).await;
    let mut fragments = current.manifest.fragments.as_ref().clone();
    let fragment = fragments.last_mut().unwrap();
    let new_fragment_id = fragment.id as u32;
    let lineage = RowLineage {
        row_ids: RowIdSequence::try_from_iter([7]).unwrap(),
        created_at: RowDatasetVersionSequence::from_uniform_row_count(1, 1),
        last_updated_at: RowDatasetVersionSequence::from_uniform_row_count(1, 1),
    };
    place_row_lineage(&current, &lineage)
        .await
        .unwrap()
        .apply(fragment);
    current = replace_fragments(&current, fragments).await;
    let index = get_row_id_index_with_cache(&current, false, &current.state.index_cache)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        index.get(7).unwrap(),
        Some(RowAddress::new_from_parts(new_fragment_id, 0))
    );
    let values = take_values(&current, &[7, 7]).await;
    assert_eq!(values, &[400, 400]);
    let revisited = get_row_id_index_with_cache(&old, false, &old.state.index_cache)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(revisited.get(7).unwrap(), old_index.get(7).unwrap());
    assert_ne!(revisited.get(7).unwrap(), index.get(7).unwrap());
}

/// Repeated takes from a snapshot rely on this index; resolving them from the
/// fragments again is many times slower.
#[tokio::test]
async fn table_take_caches_the_complete_index() {
    let table = cold_table(shuffled_table(true, true).await, 1 << 20, 0);
    let resident = || try_resolve_point_take_row_id(table.view(), 1, true);
    assert_eq!(resident().await.unwrap(), None);
    let batch = table.take_rows(&[1, 2], table.schema()).await.unwrap();
    assert_eq!(batch.num_rows(), 2);
    assert!(resident().await.unwrap().is_some());
}

#[test]
fn missing_row_ids_error_names_at_most_ten() {
    let ids = (0..13).collect::<Vec<u64>>();
    let mut resolved = vec![None; 13];
    resolved[0] = Some(RowAddress::new_from_u64(0));
    let error = require_all_row_ids(&ids, &resolved)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(
            "12 of 13 requested row IDs are deleted or unknown; first missing: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]"
        ),
        "{error}"
    );
}
