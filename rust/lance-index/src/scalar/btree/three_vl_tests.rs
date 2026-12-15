// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Exhaustive Track 1 correctness tests for Stock BTree:
//! - Independent per-row pre-DV + FRI 3VL oracle comparing `true_rows()` and `null_rows()`
//! - Legacy mixed pages (`min != NULL, null_count > 0` and `min = 8, max = NULL`)
//! - Overlapping concatenated pages (`[0, 75, 100]` + `[50, 60]`) and reversed range partitions
//! - Cold projected runs mixing `Matches::All` and `Matches::AllUnknown`
//! - `LikePrefix` on `Utf8`/`LargeUtf8`/`Utf8View` + NULL + fallback
//! - Float64 signed zero (`-0.0`/`+0.0`) and both NaN signs (`-NaN`/`+NaN`)
//! - `FlatIndex` point-then-range QuickCache weight invariance & `ResultCache` bypass

use std::collections::HashMap;
use std::ops::Bound;
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, Float64Array, Int32Array, LargeStringArray, RecordBatch, StringArray,
    StringViewArray, UInt32Array, UInt64Array, cast::AsArray, types::UInt64Type,
};
use arrow_schema::{DataType, Field, Schema};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion_common::ScalarValue;
use futures::stream;
use lance_core::cache::LanceCache;
use lance_core::utils::address::RowAddress;
use lance_core::utils::tempfile::TempObjDir;
use lance_core::{ROW_ADDR, Result};
use lance_derive::async_trait;
use lance_index_core::remapping::BatchRowIdRemapper;
use lance_io::object_store::ObjectStore;
use lance_select::{RowAddrTreeMap, RowSetOps};

use super::{
    BTREE_IDS_COLUMN, BTREE_LOOKUP_NAME, BTREE_PAGES_NAME, BTREE_VALUES_COLUMN, BTreeIndex,
    BTreeLookup, BTreePageKey, FlatIndex, Matches, QueryResultKey, train_btree_index,
};
use crate::metrics::NoOpMetricsCollector;
use crate::scalar::lance_format::LanceIndexStore;
use crate::scalar::registry::VALUE_COLUMN_NAME;
use crate::scalar::{
    AnyQuery, IndexStore, RowIdRemapper, SargableQuery, ScalarIndex, SearchOptions, SearchResult,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tri {
    True,
    False,
    Unknown,
}

fn addr(frag: u32, off: u32) -> u64 {
    u64::from(RowAddress::new_from_parts(frag, off))
}

#[derive(Debug, Clone)]
struct SyncMapRemapper(HashMap<u64, Option<u64>>);

impl RowIdRemapper for SyncMapRemapper {
    fn remap_row_id(&self, row_id: u64) -> Option<u64> {
        self.0.get(&row_id).copied().unwrap_or(Some(row_id))
    }

    fn remap_row_addrs_tree_map(&self, row_addrs: &RowAddrTreeMap) -> RowAddrTreeMap {
        let mut out = RowAddrTreeMap::new();
        if let Some(iter) = row_addrs.row_addrs() {
            for a in iter {
                if let Some(m) = self.remap_row_id(u64::from(a)) {
                    out.insert(m);
                }
            }
        }
        out
    }

    fn remap_row_ids_roaring_tree_map(
        &self,
        row_ids: &roaring::RoaringTreemap,
    ) -> roaring::RoaringTreemap {
        let mut out = roaring::RoaringTreemap::new();
        for id in row_ids.iter() {
            if let Some(m) = self.remap_row_id(id) {
                out.insert(m);
            }
        }
        out
    }

    fn remap_row_ids_record_batch(
        &self,
        batch: RecordBatch,
        row_id_col_idx: usize,
    ) -> Result<RecordBatch> {
        let ids = batch.column(row_id_col_idx).as_primitive::<UInt64Type>();
        let mut keep = Vec::with_capacity(batch.num_rows());
        let mut mapped_ids = Vec::with_capacity(batch.num_rows());
        for (i, &id) in ids.values().iter().enumerate() {
            if let Some(mapped) = self.remap_row_id(id) {
                keep.push(i as u32);
                mapped_ids.push(mapped);
            }
        }
        let take_idx = UInt32Array::from(keep);
        let cols: Vec<ArrayRef> = batch
            .columns()
            .iter()
            .enumerate()
            .map(|(c, col)| {
                if c == row_id_col_idx {
                    Ok(Arc::new(UInt64Array::from(mapped_ids.clone())) as ArrayRef)
                } else {
                    Ok(arrow_select::take::take(col.as_ref(), &take_idx, None)?)
                }
            })
            .collect::<Result<_>>()?;
        Ok(RecordBatch::try_new(batch.schema(), cols)?)
    }
}

#[derive(Debug, Clone)]
struct AsyncMapRemapper(HashMap<u64, Option<u64>>);

#[async_trait]
impl BatchRowIdRemapper for AsyncMapRemapper {
    async fn remap_row_ids(&self, row_ids: &[u64]) -> Result<Vec<Option<u64>>> {
        Ok(row_ids
            .iter()
            .map(|id| self.0.get(id).copied().unwrap_or(Some(*id)))
            .collect())
    }
}

fn eval_i32_row(v: Option<i32>, query: &SargableQuery) -> Tri {
    match query {
        SargableQuery::IsNull() => {
            if v.is_none() {
                Tri::True
            } else {
                Tri::False
            }
        }
        SargableQuery::Equals(ScalarValue::Int32(None)) => Tri::Unknown,
        SargableQuery::Equals(ScalarValue::Int32(Some(target))) => match v {
            None => Tri::Unknown,
            Some(x) if x == *target => Tri::True,
            Some(_) => Tri::False,
        },
        SargableQuery::IsIn(arr) => {
            if arr.is_empty() {
                return Tri::False;
            }
            let Some(x) = v else {
                return Tri::Unknown;
            };
            let prim = arr.as_primitive::<arrow_array::types::Int32Type>();
            let mut saw_null = false;
            for i in 0..prim.len() {
                if prim.is_null(i) {
                    saw_null = true;
                } else if prim.value(i) == x {
                    return Tri::True;
                }
            }
            if saw_null { Tri::Unknown } else { Tri::False }
        }
        SargableQuery::Range(Bound::Unbounded, Bound::Unbounded) => Tri::True,
        SargableQuery::Range(lo, hi) => {
            let eval_lo = |val: Option<i32>| -> Tri {
                match lo {
                    Bound::Unbounded => Tri::True,
                    Bound::Included(ScalarValue::Int32(None))
                    | Bound::Excluded(ScalarValue::Int32(None)) => Tri::Unknown,
                    Bound::Included(ScalarValue::Int32(Some(b))) => match val {
                        None => Tri::Unknown,
                        Some(x) if x >= *b => Tri::True,
                        Some(_) => Tri::False,
                    },
                    Bound::Excluded(ScalarValue::Int32(Some(b))) => match val {
                        None => Tri::Unknown,
                        Some(x) if x > *b => Tri::True,
                        Some(_) => Tri::False,
                    },
                    _ => unreachable!(),
                }
            };
            let eval_hi = |val: Option<i32>| -> Tri {
                match hi {
                    Bound::Unbounded => Tri::True,
                    Bound::Included(ScalarValue::Int32(None))
                    | Bound::Excluded(ScalarValue::Int32(None)) => Tri::Unknown,
                    Bound::Included(ScalarValue::Int32(Some(b))) => match val {
                        None => Tri::Unknown,
                        Some(x) if x <= *b => Tri::True,
                        Some(_) => Tri::False,
                    },
                    Bound::Excluded(ScalarValue::Int32(Some(b))) => match val {
                        None => Tri::Unknown,
                        Some(x) if x < *b => Tri::True,
                        Some(_) => Tri::False,
                    },
                    _ => unreachable!(),
                }
            };
            match (eval_lo(v), eval_hi(v)) {
                (Tri::False, _) | (_, Tri::False) => Tri::False,
                (Tri::True, Tri::True) => Tri::True,
                _ => Tri::Unknown,
            }
        }
        _ => unreachable!("unsupported test query: {query:?}"),
    }
}

fn expected_3vl(
    rows: &[(Option<i32>, u64)],
    query: &SargableQuery,
    track_nulls: bool,
    fri: Option<&HashMap<u64, Option<u64>>>,
) -> (RowAddrTreeMap, RowAddrTreeMap) {
    let mut trues = RowAddrTreeMap::new();
    let mut nulls = RowAddrTreeMap::new();
    for &(v, raw_id) in rows {
        let mapped = match fri {
            Some(map) => match map.get(&raw_id).copied().unwrap_or(Some(raw_id)) {
                Some(m) => m,
                None => continue,
            },
            None => raw_id,
        };
        match eval_i32_row(v, query) {
            Tri::True => {
                trues.insert(mapped);
            }
            Tri::Unknown if track_nulls => {
                nulls.insert(mapped);
            }
            Tri::Unknown | Tri::False => {}
        }
    }
    (trues, nulls)
}

async fn write_custom_btree(
    lookup_batch: RecordBatch,
    pages: Vec<RecordBatch>,
    batch_size: u64,
) -> (TempObjDir, Arc<LanceIndexStore>) {
    let tmp = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(ObjectStore::local()),
        tmp.as_ref().clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let mut page_schema = pages.first().map(|b| b.schema()).unwrap_or_else(|| {
        Arc::new(Schema::new(vec![
            Field::new(
                BTREE_VALUES_COLUMN,
                lookup_batch.column(0).data_type().clone(),
                true,
            ),
            Field::new(BTREE_IDS_COLUMN, DataType::UInt64, false),
        ]))
    });
    let mut page_writer = store
        .new_index_file(BTREE_PAGES_NAME, page_schema.clone())
        .await
        .unwrap();
    for p in pages {
        page_schema = p.schema();
        page_writer.write_record_batch(p).await.unwrap();
    }
    page_writer.finish().await.unwrap();
    let _ = page_schema;

    let mut lookup_schema = (*lookup_batch.schema()).clone();
    lookup_schema
        .metadata
        .insert("batch_size".to_string(), batch_size.to_string());
    let lookup_batch =
        RecordBatch::try_new(Arc::new(lookup_schema), lookup_batch.columns().to_vec()).unwrap();
    let mut lookup_writer = store
        .new_index_file(BTREE_LOOKUP_NAME, lookup_batch.schema())
        .await
        .unwrap();
    lookup_writer
        .write_record_batch(lookup_batch)
        .await
        .unwrap();
    lookup_writer.finish().await.unwrap();

    (tmp, store)
}

fn i32_queries() -> Vec<SargableQuery> {
    vec![
        SargableQuery::Equals(ScalarValue::Int32(Some(1))),
        SargableQuery::Equals(ScalarValue::Int32(Some(75))),
        SargableQuery::Equals(ScalarValue::Int32(Some(999))),
        SargableQuery::Equals(ScalarValue::Int32(None)),
        SargableQuery::IsNull(),
        SargableQuery::IsIn(Arc::new(Int32Array::from(Vec::<Option<i32>>::new()))),
        SargableQuery::IsIn(Arc::new(Int32Array::from(vec![Some(1), Some(75)]))),
        SargableQuery::IsIn(Arc::new(Int32Array::from(vec![Some(1), None]))),
        SargableQuery::IsIn(Arc::new(Int32Array::from(vec![Some(5), None]))),
        SargableQuery::IsIn(Arc::new(Int32Array::from(vec![Some(8), None]))),
        SargableQuery::IsIn(Arc::new(Int32Array::from(vec![Some(75), None]))),
        SargableQuery::IsIn(Arc::new(Int32Array::from(vec![Some(120), None]))),
        SargableQuery::IsIn(Arc::new(Int32Array::from(vec![Some(999), None]))),
        SargableQuery::IsIn(Arc::new(Int32Array::from(vec![None]))),
        SargableQuery::Range(Bound::Unbounded, Bound::Unbounded),
        SargableQuery::Range(
            Bound::Included(ScalarValue::Int32(Some(5))),
            Bound::Included(ScalarValue::Int32(Some(80))),
        ),
        SargableQuery::Range(
            Bound::Included(ScalarValue::Int32(Some(50))),
            Bound::Included(ScalarValue::Int32(Some(10))), // inverted
        ),
        SargableQuery::Range(Bound::Included(ScalarValue::Int32(None)), Bound::Unbounded),
        SargableQuery::Range(Bound::Unbounded, Bound::Included(ScalarValue::Int32(None))),
        SargableQuery::Range(
            Bound::Included(ScalarValue::Int32(None)),
            Bound::Included(ScalarValue::Int32(None)),
        ),
        SargableQuery::Range(
            Bound::Included(ScalarValue::Int32(Some(10))),
            Bound::Included(ScalarValue::Int32(None)),
        ),
        SargableQuery::Range(
            Bound::Included(ScalarValue::Int32(None)),
            Bound::Excluded(ScalarValue::Int32(Some(60))),
        ),
    ]
}

async fn assert_all_queries_match_oracle(
    index: &BTreeIndex,
    rows: &[(Option<i32>, u64)],
    fri: Option<&HashMap<u64, Option<u64>>>,
    label: &str,
) {
    for q in i32_queries() {
        for track_nulls in [false, true] {
            let SearchResult::Exact(actual) = index
                .search_with_options(
                    &q,
                    SearchOptions::default().with_track_nulls(track_nulls),
                    &NoOpMetricsCollector,
                )
                .await
                .unwrap()
            else {
                panic!("{label}: expected Exact for {q:?}");
            };
            let (exp_true, exp_null) = expected_3vl(rows, &q, track_nulls, fri);
            assert_eq!(
                actual.true_rows(),
                exp_true,
                "{label}: true_rows mismatch for query={q:?}, track_nulls={track_nulls}"
            );
            assert_eq!(
                *actual.null_rows(),
                exp_null,
                "{label}: null_rows mismatch for query={q:?}, track_nulls={track_nulls}"
            );
        }
    }
}

#[tokio::test]
async fn test_stock_btree_full_3vl_oracle_cold_warm_sync_and_async_fri() {
    // Multi-page fixture with shuffled IDs across fragments:
    // page 0: all-null (4 rows)
    // page 1: partial-null (2 nulls + 1, 1)
    // page 2..7: non-null value pages (including an all-equal page [5,5,5,5] to exercise Matches::All)
    let rows: Vec<(Option<i32>, u64)> = vec![
        // page 0 (all null)
        (None, addr(3, 0)),
        (None, addr(0, 1)),
        (None, addr(2, 2)),
        (None, addr(1, 3)),
        // page 1 (mixed)
        (None, addr(2, 4)),
        (None, addr(0, 5)),
        (Some(1), addr(3, 6)),
        (Some(1), addr(1, 7)),
        // page 2 (all 5 -> Matches::All candidate)
        (Some(5), addr(2, 8)),
        (Some(5), addr(0, 9)),
        (Some(5), addr(3, 10)),
        (Some(5), addr(1, 11)),
        // page 3..7 (fence-excluded pages for IN (5, NULL) -> >=4 contiguous All+AllUnknown pages!)
        (Some(10), addr(1, 12)),
        (Some(12), addr(0, 13)),
        (Some(15), addr(3, 14)),
        (Some(18), addr(2, 15)),
        (Some(20), addr(0, 16)),
        (Some(25), addr(2, 17)),
        (Some(30), addr(1, 18)),
        (Some(35), addr(3, 19)),
        (Some(50), addr(2, 20)),
        (Some(60), addr(0, 21)),
        (Some(75), addr(1, 22)),
        (Some(80), addr(3, 23)),
        (Some(100), addr(3, 24)),
        (Some(120), addr(1, 25)),
        (Some(130), addr(0, 26)),
        (Some(150), addr(2, 27)),
    ];

    let tmp = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(ObjectStore::local()),
        tmp.as_ref().clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let train_schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COLUMN_NAME, DataType::Int32, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let batch = RecordBatch::try_new(
        train_schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter(rows.iter().map(|(v, _)| *v))) as ArrayRef,
            Arc::new(UInt64Array::from_iter_values(
                rows.iter().map(|(_, id)| *id),
            )) as ArrayRef,
        ],
    )
    .unwrap();
    let stream = Box::pin(RecordBatchStreamAdapter::new(
        train_schema,
        stream::iter(vec![Ok(batch)]),
    ));
    train_btree_index(stream, store.as_ref(), 4, None, None)
        .await
        .unwrap();

    // 1. Cold (no cache -> exercises projected read_ids_only_pages with BOTH Matches::All and Matches::AllUnknown!)
    let cold_idx = BTreeIndex::load(store.clone(), None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    // Explicitly verify mixed All + AllUnknown in split_ids_only_pages for IN (5, NULL) with track_nulls=true:
    let in_5_null = SargableQuery::IsIn(Arc::new(Int32Array::from(vec![Some(5), None])));
    let mp = cold_idx
        .matching_pages(&in_5_null, SearchOptions::default().with_track_nulls(true))
        .unwrap();
    assert!(mp.iter().any(|m| matches!(m, Matches::All(2))));
    assert!(mp.iter().any(|m| matches!(m, Matches::AllUnknown(3))));
    let (ids_only, _full) = cold_idx.page_lookup.split_ids_only_pages(mp, true, false);
    assert!(
        ids_only.iter().any(|m| matches!(m, Matches::All(2)))
            && ids_only.iter().any(|m| matches!(m, Matches::AllUnknown(3))),
        "expected projected ids_only run to contain both All and AllUnknown, got {ids_only:?}"
    );
    assert_all_queries_match_oracle(&cold_idx, &rows, None, "cold-no-cache").await;

    // 2. Warm (4 MiB cache -> tests cached FlatIndex + QuickCache weight invariance on point-then-range)
    let warm_cache = LanceCache::with_capacity(4 * 1024 * 1024);
    let warm_idx = BTreeIndex::load(store.clone(), None, &warm_cache, true)
        .await
        .unwrap();
    // Load page 3 via point lookup, record its DeepSizeOf weight, then run whole-page range + AllUnknown.
    let _ = warm_idx
        .search_with_options(
            &SargableQuery::Equals(ScalarValue::Int32(Some(10))),
            SearchOptions::default(),
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
    let resident = warm_cache
        .get_with_key(&BTreePageKey { page_number: 3 })
        .await
        .expect("page 3 must be cached");
    let before_weight = lance_core::deepsize::DeepSizeOf::deep_size_of(resident.as_ref());
    assert_all_queries_match_oracle(&warm_idx, &rows, None, "warm-cached").await;
    let after_weight = lance_core::deepsize::DeepSizeOf::deep_size_of(resident.as_ref());
    assert_eq!(
        before_weight, after_weight,
        "resident FlatIndex DeepSizeOf must not grow after range/AllUnknown queries"
    );

    // 3. Sync FRI with deletions + cross-fragment relocation (including fence-excluded page row addr(2, 27) -> addr(9, 100))
    let fri_map = HashMap::from([
        (addr(3, 0), None),                // deleted null row
        (addr(1, 7), Some(addr(8, 50))),   // relocated matching row
        (addr(2, 27), Some(addr(9, 100))), // relocated non-matching row on fence-excluded page!
        (addr(0, 13), None),               // deleted non-matching row
    ]);
    let sync_fri = BTreeIndex::load(
        store.clone(),
        Some(Arc::new(SyncMapRemapper(fri_map.clone()))),
        &LanceCache::no_cache(),
        true,
    )
    .await
    .unwrap();
    assert_all_queries_match_oracle(&sync_fri, &rows, Some(&fri_map), "sync-fri").await;

    // 4. Async FRI (`BatchRowIdRemapper`) with the exact same deletion + relocation map
    let async_fri = BTreeIndex::load_with_remapping(
        store.clone(),
        Some(Arc::new(AsyncMapRemapper(fri_map.clone()))),
        &LanceCache::no_cache(),
        true,
    )
    .await
    .unwrap();
    assert_all_queries_match_oracle(&async_fri, &rows, Some(&fri_map), "async-fri").await;
}

#[tokio::test]
async fn test_legacy_mixed_overlapping_reversed_empty_and_single_page_directories() {
    let page_schema = Arc::new(Schema::new(vec![
        Field::new(BTREE_VALUES_COLUMN, DataType::Int32, true),
        Field::new(BTREE_IDS_COLUMN, DataType::UInt64, false),
    ]));
    let lookup_schema = Arc::new(Schema::new(vec![
        Field::new("min", DataType::Int32, true),
        Field::new("max", DataType::Int32, true),
        Field::new("null_count", DataType::UInt32, false),
        Field::new("page_idx", DataType::UInt32, false),
    ]));

    // Case A: Empty index
    {
        let lookup = RecordBatch::try_new(
            lookup_schema.clone(),
            vec![
                Arc::new(Int32Array::from(Vec::<Option<i32>>::new())) as ArrayRef,
                Arc::new(Int32Array::from(Vec::<Option<i32>>::new())) as ArrayRef,
                Arc::new(UInt32Array::from(Vec::<u32>::new())) as ArrayRef,
                Arc::new(UInt32Array::from(Vec::<u32>::new())) as ArrayRef,
            ],
        )
        .unwrap();
        let (_tmp, store) = write_custom_btree(lookup, vec![], 4).await;
        let idx = BTreeIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        assert_all_queries_match_oracle(&idx, &[], None, "empty-index").await;
    }

    // Case B: Single-page index
    {
        let rows = vec![
            (None, addr(0, 0)),
            (Some(1), addr(1, 1)),
            (Some(75), addr(0, 2)),
        ];
        let page = RecordBatch::try_new(
            page_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![None, Some(1), Some(75)])) as ArrayRef,
                Arc::new(UInt64Array::from(vec![addr(0, 0), addr(1, 1), addr(0, 2)])) as ArrayRef,
            ],
        )
        .unwrap();
        let lookup = RecordBatch::try_new(
            lookup_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![None])) as ArrayRef,
                Arc::new(Int32Array::from(vec![Some(75)])) as ArrayRef,
                Arc::new(UInt32Array::from(vec![1u32])) as ArrayRef,
                Arc::new(UInt32Array::from(vec![0u32])) as ArrayRef,
            ],
        )
        .unwrap();
        let (_tmp, store) = write_custom_btree(lookup, vec![page], 4).await;
        let idx = BTreeIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        assert_all_queries_match_oracle(&idx, &rows, None, "single-page").await;
    }

    // Case C: Legacy mixed page with non-NULL recorded `min` & `null_count > 0` (ordered.rs:1030)
    {
        let rows = vec![
            (Some(10), addr(0, 0)),
            (Some(20), addr(0, 1)),
            (None, addr(0, 2)),
        ];
        let page = RecordBatch::try_new(
            page_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![Some(10), Some(20), None])) as ArrayRef,
                Arc::new(UInt64Array::from(vec![addr(0, 0), addr(0, 1), addr(0, 2)])) as ArrayRef,
            ],
        )
        .unwrap();
        let lookup = RecordBatch::try_new(
            lookup_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![Some(10)])) as ArrayRef,
                Arc::new(Int32Array::from(vec![Some(20)])) as ArrayRef,
                Arc::new(UInt32Array::from(vec![1u32])) as ArrayRef,
                Arc::new(UInt32Array::from(vec![0u32])) as ArrayRef,
            ],
        )
        .unwrap();
        let (_tmp, store) = write_custom_btree(lookup, vec![page], 4).await;
        let idx = BTreeIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        assert_all_queries_match_oracle(&idx, &rows, None, "legacy-nonnull-min-mixed").await;
    }

    // Case D: Writer-produced mixed page `[8, 9, NULL, NULL]` with `min = 8, max = NULL` (ordered.rs:1581)
    {
        let rows = vec![
            (Some(8), addr(0, 0)),
            (Some(9), addr(0, 1)),
            (None, addr(0, 2)),
            (None, addr(0, 3)),
            (Some(50), addr(1, 0)),
            (Some(60), addr(1, 1)),
        ];
        let p0 = RecordBatch::try_new(
            page_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![Some(8), Some(9), None, None])) as ArrayRef,
                Arc::new(UInt64Array::from(vec![
                    addr(0, 0),
                    addr(0, 1),
                    addr(0, 2),
                    addr(0, 3),
                ])) as ArrayRef,
            ],
        )
        .unwrap();
        let p1 = RecordBatch::try_new(
            page_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![Some(50), Some(60)])) as ArrayRef,
                Arc::new(UInt64Array::from(vec![addr(1, 0), addr(1, 1)])) as ArrayRef,
            ],
        )
        .unwrap();
        let lookup = RecordBatch::try_new(
            lookup_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![Some(8), Some(50)])) as ArrayRef,
                Arc::new(Int32Array::from(vec![None, Some(60)])) as ArrayRef,
                Arc::new(UInt32Array::from(vec![2u32, 0u32])) as ArrayRef,
                Arc::new(UInt32Array::from(vec![0u32, 1u32])) as ArrayRef,
            ],
        )
        .unwrap();
        let (_tmp, store) = write_custom_btree(lookup, vec![p0, p1], 4).await;
        let idx = BTreeIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        assert!(!idx.page_lookup.is_directory_ordered);
        assert!(idx.page_lookup.all_null_pages.is_empty());
        assert_all_queries_match_oracle(&idx, &rows, None, "legacy-min8-max-null").await;
    }

    // Case E: Overlapping concatenated pages `[0, 75, 100]` followed by `[50, 60]`
    {
        let rows = vec![
            (Some(0), addr(0, 0)),
            (Some(75), addr(0, 1)),
            (Some(100), addr(0, 2)),
            (Some(50), addr(1, 0)),
            (Some(60), addr(1, 1)),
        ];
        let p0 = RecordBatch::try_new(
            page_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![Some(0), Some(75), Some(100)])) as ArrayRef,
                Arc::new(UInt64Array::from(vec![addr(0, 0), addr(0, 1), addr(0, 2)])) as ArrayRef,
            ],
        )
        .unwrap();
        let p1 = RecordBatch::try_new(
            page_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![Some(50), Some(60)])) as ArrayRef,
                Arc::new(UInt64Array::from(vec![addr(1, 0), addr(1, 1)])) as ArrayRef,
            ],
        )
        .unwrap();
        let lookup = RecordBatch::try_new(
            lookup_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![Some(0), Some(50)])) as ArrayRef,
                Arc::new(Int32Array::from(vec![Some(100), Some(60)])) as ArrayRef,
                Arc::new(UInt32Array::from(vec![0u32, 0u32])) as ArrayRef,
                Arc::new(UInt32Array::from(vec![0u32, 1u32])) as ArrayRef,
            ],
        )
        .unwrap();
        let (_tmp, store) = write_custom_btree(lookup, vec![p0, p1], 3).await;
        let idx = BTreeIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        assert!(!idx.page_lookup.is_directory_ordered);
        assert_all_queries_match_oracle(&idx, &rows, None, "overlapping-pages").await;
    }

    // Case F: Reversed range-partitioned directory (`100..199` followed by `0..99`, ordered.rs:1513)
    {
        let rows = vec![
            (Some(100), addr(0, 0)),
            (Some(120), addr(0, 1)),
            (Some(199), addr(0, 2)),
            (Some(0), addr(1, 0)),
            (Some(75), addr(1, 1)),
            (Some(99), addr(1, 2)),
        ];
        let p0 = RecordBatch::try_new(
            page_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![Some(100), Some(120), Some(199)])) as ArrayRef,
                Arc::new(UInt64Array::from(vec![addr(0, 0), addr(0, 1), addr(0, 2)])) as ArrayRef,
            ],
        )
        .unwrap();
        let p1 = RecordBatch::try_new(
            page_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![Some(0), Some(75), Some(99)])) as ArrayRef,
                Arc::new(UInt64Array::from(vec![addr(1, 0), addr(1, 1), addr(1, 2)])) as ArrayRef,
            ],
        )
        .unwrap();
        let lookup = RecordBatch::try_new(
            lookup_schema,
            vec![
                Arc::new(Int32Array::from(vec![Some(100), Some(0)])) as ArrayRef,
                Arc::new(Int32Array::from(vec![Some(199), Some(99)])) as ArrayRef,
                Arc::new(UInt32Array::from(vec![0u32, 0u32])) as ArrayRef,
                Arc::new(UInt32Array::from(vec![0u32, 1u32])) as ArrayRef,
            ],
        )
        .unwrap();
        let (_tmp, store) = write_custom_btree(lookup, vec![p0, p1], 3).await;
        let idx = BTreeIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();
        assert!(!idx.page_lookup.is_directory_ordered);
        assert_all_queries_match_oracle(&idx, &rows, None, "reversed-partitions").await;
    }
}

#[tokio::test]
async fn test_like_prefix_utf8_large_utf8_utf8_view_and_null() {
    let vals = vec![
        None,
        Some("apple"),
        Some("apricot"),
        Some("banana"),
        Some("cherry"),
        Some("date"),
    ];
    let ids: Vec<u64> = (0..vals.len() as u32).map(|i| addr(i % 2, i)).collect();

    for dt in [DataType::Utf8, DataType::LargeUtf8] {
        let arr: ArrayRef = match dt {
            DataType::Utf8 => Arc::new(StringArray::from(vals.clone())),
            DataType::LargeUtf8 => Arc::new(LargeStringArray::from(vals.clone())),
            _ => unreachable!(),
        };
        let tmp = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmp.as_ref().clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, dt.clone(), true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![arr, Arc::new(UInt64Array::from(ids.clone())) as ArrayRef],
        )
        .unwrap();
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::iter(vec![Ok(batch)]),
        ));
        train_btree_index(stream, store.as_ref(), 2, None, None)
            .await
            .unwrap();
        let idx = BTreeIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        // Exercise Utf8, LargeUtf8, AND Utf8View prefix literals (matching Gate 1 #2:
        // `LikePrefix(Utf8View("ap"))` must NOT fall through to Matches::All and return "banana").
        let prefix_literals = [
            ScalarValue::Utf8(Some("ap".into())),
            ScalarValue::LargeUtf8(Some("ap".into())),
            ScalarValue::Utf8View(Some("ap".into())),
        ];
        let null_literals = [
            ScalarValue::Utf8(None),
            ScalarValue::LargeUtf8(None),
            ScalarValue::Utf8View(None),
        ];

        for prefix_scalar in &prefix_literals {
            for track_nulls in [false, true] {
                let SearchResult::Exact(res) = idx
                    .search_with_options(
                        &SargableQuery::LikePrefix(prefix_scalar.clone()),
                        SearchOptions::default().with_track_nulls(track_nulls),
                        &NoOpMetricsCollector,
                    )
                    .await
                    .unwrap()
                else {
                    panic!("expected exact for {dt} with {prefix_scalar:?}");
                };
                assert_eq!(res.true_rows(), RowAddrTreeMap::from_iter([ids[1], ids[2]]));
                let exp_null = if track_nulls {
                    RowAddrTreeMap::from_iter([ids[0]])
                } else {
                    RowAddrTreeMap::new()
                };
                assert_eq!(*res.null_rows(), exp_null);
            }
        }

        for null_scalar in &null_literals {
            for track_nulls in [false, true] {
                let SearchResult::Exact(null_res) = idx
                    .search_with_options(
                        &SargableQuery::LikePrefix(null_scalar.clone()),
                        SearchOptions::default().with_track_nulls(track_nulls),
                        &NoOpMetricsCollector,
                    )
                    .await
                    .unwrap()
                else {
                    panic!("expected exact for null prefix {dt} with {null_scalar:?}");
                };
                assert!(null_res.true_rows().is_empty());
                let exp_all_null = if track_nulls {
                    RowAddrTreeMap::from_iter(ids.iter().copied())
                } else {
                    RowAddrTreeMap::new()
                };
                assert_eq!(*null_res.null_rows(), exp_all_null);
            }
        }
    }
}

#[tokio::test]
async fn test_float64_signed_zero_and_both_nan_signs_3vl() {
    let neg_nan = f64::from_bits(f64::NAN.to_bits() | (1u64 << 63));
    let pos_nan = f64::NAN;
    let rows: Vec<(Option<f64>, u64)> = vec![
        (None, addr(0, 0)),
        (Some(neg_nan), addr(1, 1)),
        (Some(-1.0), addr(0, 2)),
        (Some(-0.0), addr(1, 3)),
        (Some(0.0), addr(0, 4)),
        (Some(1.0), addr(1, 5)),
        (Some(pos_nan), addr(0, 6)),
    ];
    let tmp = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(ObjectStore::local()),
        tmp.as_ref().clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COLUMN_NAME, DataType::Float64, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Float64Array::from_iter(rows.iter().map(|(v, _)| *v))) as ArrayRef,
            Arc::new(UInt64Array::from_iter_values(
                rows.iter().map(|(_, id)| *id),
            )) as ArrayRef,
        ],
    )
    .unwrap();
    let stream = Box::pin(RecordBatchStreamAdapter::new(
        schema,
        stream::iter(vec![Ok(batch)]),
    ));
    train_btree_index(stream, store.as_ref(), 2, None, None)
        .await
        .unwrap();
    let idx = BTreeIndex::load(store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();

    // Equals(+0.0) and Equals(-0.0) both match -0.0 and +0.0; NULL row is UNKNOWN when track_nulls=true, NaNs are FALSE.
    for z in [0.0f64, -0.0f64] {
        let SearchResult::Exact(zero_res) = idx
            .search_with_options(
                &SargableQuery::Equals(ScalarValue::Float64(Some(z))),
                SearchOptions::default().with_track_nulls(true),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact");
        };
        assert_eq!(
            zero_res.true_rows(),
            RowAddrTreeMap::from_iter([addr(1, 3), addr(0, 4)])
        );
        assert_eq!(
            *zero_res.null_rows(),
            RowAddrTreeMap::from_iter([addr(0, 0)])
        );
    }

    // Lance's signed_zero planner rewrites `IN (0.0, NULL)` to `IN (-0.0, 0.0, NULL)` for Arrow InListExpr.
    // Both -0.0 & +0.0 are TRUE, and ALL other rows (including -NaN, +NaN, -1.0, 1.0, NULL) are UNKNOWN.
    let SearchResult::Exact(in_null_res) = idx
        .search_with_options(
            &SargableQuery::IsIn(Arc::new(Float64Array::from(vec![
                Some(-0.0),
                Some(0.0),
                None,
            ]))),
            SearchOptions::default().with_track_nulls(true),
            &NoOpMetricsCollector,
        )
        .await
        .unwrap()
    else {
        panic!("expected exact");
    };
    assert_eq!(
        in_null_res.true_rows(),
        RowAddrTreeMap::from_iter([addr(1, 3), addr(0, 4)])
    );
    assert_eq!(
        *in_null_res.null_rows(),
        RowAddrTreeMap::from_iter([addr(0, 0), addr(1, 1), addr(0, 2), addr(1, 5), addr(0, 6)])
    );

    // Direct `IsIn([+0.0, NULL])` without signed_zero rewrite matches +0.0 and marks -0.0 + all other rows UNKNOWN.
    let SearchResult::Exact(in_pos_zero_null) = idx
        .search_with_options(
            &SargableQuery::IsIn(Arc::new(Float64Array::from(vec![Some(0.0), None]))),
            SearchOptions::default().with_track_nulls(true),
            &NoOpMetricsCollector,
        )
        .await
        .unwrap()
    else {
        panic!("expected exact");
    };
    assert_eq!(
        in_pos_zero_null.true_rows(),
        RowAddrTreeMap::from_iter([addr(0, 4)])
    );
    assert_eq!(
        *in_pos_zero_null.null_rows(),
        RowAddrTreeMap::from_iter([
            addr(0, 0),
            addr(1, 1),
            addr(0, 2),
            addr(1, 3),
            addr(1, 5),
            addr(0, 6),
        ])
    );

    // Separate-page signed-zero fixture: page 0 = [-0.0], page 1 = [+0.0], page 2 = [-1.0, 1.0].
    // Verify all 8 half-NULL Range bound combinations match DataFusion's normalized-zero 3VL!
    let z_tmp = TempObjDir::default();
    let z_store = Arc::new(LanceIndexStore::new(
        Arc::new(ObjectStore::local()),
        z_tmp.as_ref().clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let z_schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COLUMN_NAME, DataType::Float64, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    // Sorted order with batch_size = 1 puts each value on its own page:
    // p0=[-1.0], p1=[-0.0], p2=[+0.0], p3=[1.0]
    let z_rows: Vec<(f64, u64)> = vec![
        (-1.0, addr(0, 0)),
        (-0.0, addr(0, 1)),
        (0.0, addr(0, 2)),
        (1.0, addr(0, 3)),
    ];
    let z_batch = RecordBatch::try_new(
        z_schema.clone(),
        vec![
            Arc::new(Float64Array::from_iter_values(
                z_rows.iter().map(|(v, _)| *v),
            )) as ArrayRef,
            Arc::new(UInt64Array::from_iter_values(
                z_rows.iter().map(|(_, id)| *id),
            )) as ArrayRef,
        ],
    )
    .unwrap();
    let z_stream = Box::pin(RecordBatchStreamAdapter::new(
        z_schema,
        stream::iter(vec![Ok(z_batch)]),
    ));
    train_btree_index(z_stream, z_store.as_ref(), 1, None, None)
        .await
        .unwrap();
    let z_idx = BTreeIndex::load(z_store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();

    let half_null_cases: Vec<(SargableQuery, Vec<u64>)> = vec![
        // x >= +0.0 AND x <= NULL  -> -0.0, +0.0, 1.0 are UNKNOWN
        (
            SargableQuery::Range(
                Bound::Included(ScalarValue::Float64(Some(0.0))),
                Bound::Included(ScalarValue::Float64(None)),
            ),
            vec![addr(0, 1), addr(0, 2), addr(0, 3)],
        ),
        // x >= -0.0 AND x <= NULL  -> -0.0, +0.0, 1.0 are UNKNOWN
        (
            SargableQuery::Range(
                Bound::Included(ScalarValue::Float64(Some(-0.0))),
                Bound::Included(ScalarValue::Float64(None)),
            ),
            vec![addr(0, 1), addr(0, 2), addr(0, 3)],
        ),
        // x > +0.0 AND x <= NULL  -> only 1.0 is UNKNOWN
        (
            SargableQuery::Range(
                Bound::Excluded(ScalarValue::Float64(Some(0.0))),
                Bound::Included(ScalarValue::Float64(None)),
            ),
            vec![addr(0, 3)],
        ),
        // x > -0.0 AND x <= NULL  -> only 1.0 is UNKNOWN (neither -0.0 nor +0.0 > -0.0)
        (
            SargableQuery::Range(
                Bound::Excluded(ScalarValue::Float64(Some(-0.0))),
                Bound::Included(ScalarValue::Float64(None)),
            ),
            vec![addr(0, 3)],
        ),
        // x >= NULL AND x <= -0.0 -> -1.0, -0.0, +0.0 are UNKNOWN
        (
            SargableQuery::Range(
                Bound::Included(ScalarValue::Float64(None)),
                Bound::Included(ScalarValue::Float64(Some(-0.0))),
            ),
            vec![addr(0, 0), addr(0, 1), addr(0, 2)],
        ),
        // x >= NULL AND x <= +0.0 -> -1.0, -0.0, +0.0 are UNKNOWN
        (
            SargableQuery::Range(
                Bound::Included(ScalarValue::Float64(None)),
                Bound::Included(ScalarValue::Float64(Some(0.0))),
            ),
            vec![addr(0, 0), addr(0, 1), addr(0, 2)],
        ),
        // x >= NULL AND x < +0.0  -> only -1.0 is UNKNOWN (neither -0.0 nor +0.0 < +0.0)
        (
            SargableQuery::Range(
                Bound::Included(ScalarValue::Float64(None)),
                Bound::Excluded(ScalarValue::Float64(Some(0.0))),
            ),
            vec![addr(0, 0)],
        ),
        // x >= NULL AND x < -0.0  -> only -1.0 is UNKNOWN
        (
            SargableQuery::Range(
                Bound::Included(ScalarValue::Float64(None)),
                Bound::Excluded(ScalarValue::Float64(Some(-0.0))),
            ),
            vec![addr(0, 0)],
        ),
    ];
    for (q, expected_unknown) in half_null_cases {
        let SearchResult::Exact(res) = z_idx
            .search_with_options(
                &q,
                SearchOptions::default().with_track_nulls(true),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap()
        else {
            panic!("expected exact for {q:?}");
        };
        assert!(res.true_rows().is_empty(), "expected 0 true rows for {q:?}");
        assert_eq!(
            *res.null_rows(),
            RowAddrTreeMap::from_iter(expected_unknown),
            "null_rows mismatch for {q:?}"
        );
    }

    // Ordinary (non-null-bound) Float64 ranges on the same single-value-per-page
    // fixture (`-1.0` -> 0, `-0.0` -> 1, `+0.0` -> 2, `1.0` -> 3): verify neither
    // under-selection (`[-0.0]` dropped by `>= +0.0`) nor over-selection
    // (`[+0.0]` falsely returned as `All` by `> -0.0`).
    let ordinary_zero_cases: Vec<(SargableQuery, Vec<u64>)> = vec![
        (
            SargableQuery::Range(
                Bound::Included(ScalarValue::Float64(Some(0.0))),
                Bound::Unbounded,
            ),
            vec![addr(0, 1), addr(0, 2), addr(0, 3)],
        ),
        (
            SargableQuery::Range(
                Bound::Included(ScalarValue::Float64(Some(-0.0))),
                Bound::Unbounded,
            ),
            vec![addr(0, 1), addr(0, 2), addr(0, 3)],
        ),
        (
            SargableQuery::Range(
                Bound::Excluded(ScalarValue::Float64(Some(-0.0))),
                Bound::Unbounded,
            ),
            vec![addr(0, 3)],
        ),
        (
            SargableQuery::Range(
                Bound::Excluded(ScalarValue::Float64(Some(0.0))),
                Bound::Unbounded,
            ),
            vec![addr(0, 3)],
        ),
        (
            SargableQuery::Range(
                Bound::Unbounded,
                Bound::Included(ScalarValue::Float64(Some(-0.0))),
            ),
            vec![addr(0, 0), addr(0, 1), addr(0, 2)],
        ),
        (
            SargableQuery::Range(
                Bound::Unbounded,
                Bound::Included(ScalarValue::Float64(Some(0.0))),
            ),
            vec![addr(0, 0), addr(0, 1), addr(0, 2)],
        ),
        (
            SargableQuery::Range(
                Bound::Unbounded,
                Bound::Excluded(ScalarValue::Float64(Some(0.0))),
            ),
            vec![addr(0, 0)],
        ),
        (
            SargableQuery::Range(
                Bound::Unbounded,
                Bound::Excluded(ScalarValue::Float64(Some(-0.0))),
            ),
            vec![addr(0, 0)],
        ),
        (
            SargableQuery::Range(
                Bound::Included(ScalarValue::Float64(Some(0.0))),
                Bound::Included(ScalarValue::Float64(Some(-0.0))),
            ),
            vec![addr(0, 1), addr(0, 2)],
        ),
        (
            SargableQuery::Range(
                Bound::Excluded(ScalarValue::Float64(Some(-0.0))),
                Bound::Excluded(ScalarValue::Float64(Some(0.0))),
            ),
            vec![],
        ),
        (
            SargableQuery::Range(
                Bound::Excluded(ScalarValue::Float64(Some(-0.0))),
                Bound::Included(ScalarValue::Float64(Some(0.0))),
            ),
            vec![],
        ),
        (
            SargableQuery::Range(
                Bound::Included(ScalarValue::Float64(Some(0.0))),
                Bound::Excluded(ScalarValue::Float64(Some(-0.0))),
            ),
            vec![],
        ),
    ];
    for (q, expected_true) in ordinary_zero_cases {
        for track_nulls in [false, true] {
            let SearchResult::Exact(res) = z_idx
                .search_with_options(
                    &q,
                    SearchOptions::default().with_track_nulls(track_nulls),
                    &NoOpMetricsCollector,
                )
                .await
                .unwrap()
            else {
                panic!("expected exact for {q:?}");
            };
            assert_eq!(
                res.true_rows(),
                RowAddrTreeMap::from_iter(expected_true.clone()),
                "true_rows mismatch for {q:?} (track_nulls={track_nulls})"
            );
            assert!(
                res.null_rows().is_empty(),
                "null_rows mismatch for {q:?} (track_nulls={track_nulls})"
            );
        }

        // Verify `search_ordered` agrees with `search_with_options` on plain Float64 signed-zero ranges.
        use crate::scalar::OrderedScalarIndex;
        use futures::TryStreamExt;
        let ordered_batches: Vec<RecordBatch> = z_idx
            .search_ordered(
                Some(&q),
                arrow_schema::SortOptions::default(),
                Arc::new(NoOpMetricsCollector),
            )
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut ordered_ids: Vec<u64> = ordered_batches
            .iter()
            .flat_map(|b| {
                b.column(1)
                    .as_primitive::<UInt64Type>()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        ordered_ids.sort_unstable();
        assert_eq!(
            ordered_ids, expected_true,
            "plain Float64 search_ordered mismatch for {q:?}"
        );
    }
}

#[tokio::test]
async fn test_dictionary_string_like_prefix_partial_page_cross_width() {
    use arrow_array::DictionaryArray;
    use arrow_array::types::Int16Type;

    // Partial-match page ["apple", "banana"] on Dictionary<Int16, LargeUtf8> and Dictionary<Int16, Utf8>
    // queried with cross-width Utf8, LargeUtf8, and Utf8View prefix literals.
    for val_ty in [DataType::LargeUtf8, DataType::Utf8] {
        let dict_ty = DataType::Dictionary(Box::new(DataType::Int16), Box::new(val_ty.clone()));
        let keys = arrow_array::Int16Array::from(vec![None, Some(0), Some(1), Some(2)]);
        let values: ArrayRef = match val_ty {
            DataType::LargeUtf8 => {
                Arc::new(LargeStringArray::from(vec!["apple", "banana", "cherry"]))
            }
            DataType::Utf8 => Arc::new(StringArray::from(vec!["apple", "banana", "cherry"])),
            _ => unreachable!(),
        };
        let dict_arr: ArrayRef = Arc::new(DictionaryArray::<Int16Type>::new(keys, values));
        let ids = vec![addr(0, 0), addr(0, 1), addr(0, 2), addr(0, 3)];

        let tmp = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            tmp.as_ref().clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, dict_ty.clone(), true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                dict_arr,
                Arc::new(UInt64Array::from(ids.clone())) as ArrayRef,
            ],
        )
        .unwrap();
        let stream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::iter(vec![Ok(batch)]),
        ));
        // batch_size = 4 puts [None, "apple", "banana", "cherry"] on one Matches::Some page.
        train_btree_index(stream, store.as_ref(), 4, None, None)
            .await
            .unwrap();
        let idx = BTreeIndex::load(store, None, &LanceCache::no_cache(), true)
            .await
            .unwrap();

        for prefix in [
            ScalarValue::Utf8(Some("ap".into())),
            ScalarValue::LargeUtf8(Some("ap".into())),
            ScalarValue::Utf8View(Some("ap".into())),
        ] {
            for track_nulls in [false, true] {
                let SearchResult::Exact(res) = idx
                    .search_with_options(
                        &SargableQuery::LikePrefix(prefix.clone()),
                        SearchOptions::default().with_track_nulls(track_nulls),
                        &NoOpMetricsCollector,
                    )
                    .await
                    .unwrap()
                else {
                    panic!("expected exact for {dict_ty} with {prefix:?}");
                };
                assert_eq!(res.true_rows(), RowAddrTreeMap::from_iter([ids[1]]));
                let exp_null = if track_nulls {
                    RowAddrTreeMap::from_iter([ids[0]])
                } else {
                    RowAddrTreeMap::new()
                };
                assert_eq!(*res.null_rows(), exp_null);
            }
        }
    }
}

#[test]
fn test_result_cache_bypass_for_isin_likeprefix_and_null_literals() {
    let id = Arc::new(());
    for track_nulls in [false, true] {
        let opts = SearchOptions::default().with_track_nulls(track_nulls);
        assert!(
            QueryResultKey::new(
                &id,
                &SargableQuery::IsIn(Arc::new(Int32Array::from(vec![Some(1), None]))),
                opts
            )
            .is_none(),
            "IsIn must bypass result cache"
        );
        assert!(
            QueryResultKey::new(
                &id,
                &SargableQuery::LikePrefix(ScalarValue::Utf8(Some("ap".into()))),
                opts
            )
            .is_none(),
            "LikePrefix must bypass result cache"
        );
        assert!(
            QueryResultKey::new(&id, &SargableQuery::Equals(ScalarValue::Int32(None)), opts)
                .is_none(),
            "Equals(NULL) must bypass result cache"
        );
        assert!(
            QueryResultKey::new(
                &id,
                &SargableQuery::Range(
                    Bound::Included(ScalarValue::Int32(Some(1))),
                    Bound::Included(ScalarValue::Int32(None)),
                ),
                opts
            )
            .is_none(),
            "Range with NULL bound must bypass result cache"
        );
        // Eligible non-null Equals and Range DO produce a key carrying track_nulls.
        assert!(
            QueryResultKey::new(
                &id,
                &SargableQuery::Equals(ScalarValue::Int32(Some(1))),
                opts
            )
            .is_some()
        );
        assert!(
            QueryResultKey::new(
                &id,
                &SargableQuery::Range(
                    Bound::Included(ScalarValue::Int32(Some(1))),
                    Bound::Included(ScalarValue::Int32(Some(10))),
                ),
                opts
            )
            .is_some()
        );
    }
}

#[test]
fn test_dictionary_utf8view_like_prefix_and_value_array_nulls_direct_arrow() {
    use arrow_array::DictionaryArray;
    use arrow_array::types::Int16Type;

    // 1. Direct Arrow leaf page retaining `Dictionary<Int16, Utf8View>` (bypassing
    // persistence type normalization) AND unsorted `Utf8View` fallback page.
    let dict_utf8view_ty =
        DataType::Dictionary(Box::new(DataType::Int16), Box::new(DataType::Utf8View));
    let keys = arrow_array::Int16Array::from(vec![Some(0), Some(1)]);
    let vals: ArrayRef = Arc::new(StringViewArray::from(vec!["apple", "banana"]));
    let dict_arr: ArrayRef = Arc::new(DictionaryArray::<Int16Type>::new(keys, vals));
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new(BTREE_VALUES_COLUMN, dict_utf8view_ty, true),
            Field::new(BTREE_IDS_COLUMN, DataType::UInt64, false),
        ])),
        vec![dict_arr, Arc::new(UInt64Array::from(vec![10, 20]))],
    )
    .unwrap();
    let flat = FlatIndex::try_new(batch).unwrap();

    // Unsorted plain Utf8View page forces DataFusion `compile_page_predicate` fallback.
    let unsorted_view_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new(BTREE_VALUES_COLUMN, DataType::Utf8View, true),
            Field::new(BTREE_IDS_COLUMN, DataType::UInt64, false),
        ])),
        vec![
            Arc::new(StringViewArray::from(vec![Some("banana"), Some("apple")])) as ArrayRef,
            Arc::new(UInt64Array::from(vec![20, 10])),
        ],
    )
    .unwrap();
    let unsorted_view_flat = FlatIndex::try_new(unsorted_view_batch).unwrap();

    for (label, index) in [
        ("dict_utf8view", &flat),
        ("unsorted_utf8view", &unsorted_view_flat),
    ] {
        for prefix in [
            ScalarValue::Utf8(Some("ap".into())),
            ScalarValue::LargeUtf8(Some("ap".into())),
            ScalarValue::Utf8View(Some("ap".into())),
        ] {
            for track_nulls in [false, true] {
                let res = index
                    .search(
                        &SargableQuery::LikePrefix(prefix.clone()),
                        track_nulls,
                        &NoOpMetricsCollector,
                    )
                    .unwrap();
                assert_eq!(
                    res.true_rows(),
                    RowAddrTreeMap::from_iter([10u64]),
                    "{label} LikePrefix({prefix:?}) track_nulls={track_nulls}"
                );
                assert!(res.null_rows().is_empty());
            }
        }
    }

    // 2. Valid dictionary keys `[0, 1]` pointing to values `[NULL, "apple"]`:
    // physical `null_count() == 0`, `logical_null_count() == 1`.
    for val_ty in [DataType::Utf8, DataType::Utf8View] {
        let dict_ty = DataType::Dictionary(Box::new(DataType::Int16), Box::new(val_ty.clone()));
        let keys = arrow_array::Int16Array::from(vec![Some(0), Some(1)]);
        let vals: ArrayRef = match val_ty {
            DataType::Utf8 => Arc::new(StringArray::from(vec![None, Some("apple")])),
            DataType::Utf8View => Arc::new(StringViewArray::from(vec![None, Some("apple")])),
            _ => unreachable!(),
        };
        let dict_arr: ArrayRef = Arc::new(DictionaryArray::<Int16Type>::new(keys, vals));
        assert_eq!(dict_arr.null_count(), 0);
        assert_eq!(dict_arr.logical_null_count(), 1);

        let leaf_batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new(BTREE_VALUES_COLUMN, dict_ty.clone(), true),
                Field::new(BTREE_IDS_COLUMN, DataType::UInt64, false),
            ])),
            vec![
                dict_arr.clone(),
                Arc::new(UInt64Array::from(vec![100, 200])),
            ],
        )
        .unwrap();
        let leaf = FlatIndex::try_new(leaf_batch).unwrap();

        // IsNull must return row 100 (logical NULL in dictionary values).
        let is_null_res = leaf
            .search(&SargableQuery::IsNull(), false, &NoOpMetricsCollector)
            .unwrap();
        assert_eq!(
            is_null_res.true_rows(),
            RowAddrTreeMap::from_iter([100u64]),
            "IsNull missed dictionary value-array NULL for {dict_ty}"
        );
        assert!(is_null_res.null_rows().is_empty());

        // LikePrefix("ap") with track_nulls=true: row 200 TRUE, row 100 UNKNOWN.
        let like_res = leaf
            .search(
                &SargableQuery::LikePrefix(ScalarValue::Utf8(Some("ap".into()))),
                true,
                &NoOpMetricsCollector,
            )
            .unwrap();
        assert_eq!(like_res.true_rows(), RowAddrTreeMap::from_iter([200u64]));
        assert_eq!(*like_res.null_rows(), RowAddrTreeMap::from_iter([100u64]));

        // Directory (`BTreeLookup`) using the same logical-NULL dictionary encoding
        // (valid key 0 -> NULL value) must classify the page as null-bearing and match `IsNull`.
        let min_keys = arrow_array::Int16Array::from(vec![Some(0)]);
        let max_keys = arrow_array::Int16Array::from(vec![Some(1)]);
        let dir_vals: ArrayRef = match val_ty {
            DataType::Utf8 => Arc::new(StringArray::from(vec![None, Some("apple")])),
            DataType::Utf8View => Arc::new(StringViewArray::from(vec![None, Some("apple")])),
            _ => unreachable!(),
        };
        let min_col: ArrayRef = Arc::new(DictionaryArray::<Int16Type>::new(
            min_keys,
            dir_vals.clone(),
        ));
        let max_col: ArrayRef = Arc::new(DictionaryArray::<Int16Type>::new(max_keys, dir_vals));
        assert_eq!(min_col.null_count(), 0);
        assert_eq!(min_col.logical_null_count(), 1);
        let dir_batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("min", dict_ty.clone(), true),
                Field::new("max", dict_ty.clone(), true),
                Field::new("null_count", DataType::UInt32, false),
                Field::new("page_idx", DataType::UInt32, false),
            ])),
            vec![
                min_col,
                max_col,
                Arc::new(UInt32Array::from(vec![0u32])), // even if legacy null_count==0!
                Arc::new(UInt32Array::from(vec![0u32])),
            ],
        )
        .unwrap();
        let lookup = BTreeLookup::try_new(dir_batch).unwrap();
        assert_eq!(
            lookup.pages_null(),
            vec![Matches::Some(0)],
            "BTreeLookup missed logical NULL in dictionary min for {dict_ty}"
        );
        assert!(
            !lookup.page_has_no_nulls(0),
            "BTreeLookup must mark logical-NULL dictionary page as null-bearing for {dict_ty}"
        );
    }
}

#[tokio::test]
async fn test_dictionary_float64_signed_zero_consistency_across_some_and_all_pages() {
    use arrow_array::DictionaryArray;
    use arrow_array::types::Int16Type;

    // Two-page `Dictionary<Int16, Float64>` fixture:
    //   Page 0: [-1.0 (row 0), -0.0 (row 1)]  -> Matches::Some for `>= +0.0`
    //   Page 1: [-0.0 (row 2), -0.0 (row 3)]  -> Matches::All  for `>= +0.0`
    //   Page 2: [+0.0 (row 4),  1.0 (row 5)]  -> Matches::Some for `> -0.0`
    // Plus NULL at row 6 (placed first by sort -> Page 0 becomes [NULL, -1.0],
    // so we test BOTH without NULLs and with NULLs!).
    let dict_ty = DataType::Dictionary(Box::new(DataType::Int16), Box::new(DataType::Float64));
    let dict_vals: ArrayRef = Arc::new(Float64Array::from(vec![-1.0, -0.0, 0.0, 1.0]));
    let keys = arrow_array::Int16Array::from(vec![
        Some(0), // -1.0 -> page 0
        Some(1), // -0.0 -> page 0 (Matches::Some)
        Some(1), // -0.0 -> page 1 (Matches::All)
        Some(1), // -0.0 -> page 1 (Matches::All)
        Some(2), // +0.0 -> page 2
        Some(3), //  1.0 -> page 2
    ]);
    let dict_arr: ArrayRef = Arc::new(DictionaryArray::<Int16Type>::new(keys, dict_vals));
    let ids: Vec<u64> = (0..6).map(|r| addr(0, r)).collect();

    let tmp = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(ObjectStore::local()),
        tmp.as_ref().clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COLUMN_NAME, dict_ty, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            dict_arr,
            Arc::new(UInt64Array::from(ids.clone())) as ArrayRef,
        ],
    )
    .unwrap();
    let stream = Box::pin(RecordBatchStreamAdapter::new(
        schema,
        stream::iter(vec![Ok(batch.clone())]),
    ));
    // batch_size = 2 -> Page 0=[-1.0, -0.0], Page 1=[-0.0, -0.0], Page 2=[+0.0, 1.0].
    train_btree_index(stream, store.as_ref(), 2, None, None)
        .await
        .unwrap();
    let idx = BTreeIndex::load(store, None, &LanceCache::no_cache(), true)
        .await
        .unwrap();

    // DataFusion and `ordered_index_scan` (`query.to_expr()`) only apply signed-zero
    // normalization to plain `Float16/32/64` columns; `Dictionary(_, Float*)` uses
    // Arrow total order (`-0.0 < +0.0`). Verify directory pruning, `FlatIndex` leaf
    // evaluation, `search_ordered`, and `query.to_expr()` agree on every row across
    // `Matches::Some` (Page 0) and `Matches::All` (Page 1), and verify mismatched
    // dictionary key widths return `Err(InvalidInput)` rather than panicking.
    let dict_f64 = |v: f64| {
        ScalarValue::Dictionary(
            Box::new(DataType::Int16),
            Box::new(ScalarValue::Float64(Some(v))),
        )
    };
    let cases: Vec<(SargableQuery, Vec<u64>, bool)> = vec![
        // (query, expected_row_ids, test_search_ordered)
        (
            SargableQuery::Range(
                Bound::Included(ScalarValue::Float64(Some(0.0))),
                Bound::Unbounded,
            ),
            vec![ids[4], ids[5]],
            false,
        ),
        (
            SargableQuery::Range(
                Bound::Included(ScalarValue::Float64(Some(-0.0))),
                Bound::Unbounded,
            ),
            vec![ids[4], ids[5]],
            false,
        ),
        (
            SargableQuery::Range(
                Bound::Unbounded,
                Bound::Included(ScalarValue::Float64(Some(-0.0))),
            ),
            vec![ids[0], ids[1], ids[2], ids[3], ids[4]],
            false,
        ),
        (
            SargableQuery::Range(
                Bound::Unbounded,
                Bound::Excluded(ScalarValue::Float64(Some(-0.0))),
            ),
            vec![ids[0], ids[1], ids[2], ids[3]],
            false,
        ),
        (
            SargableQuery::Range(Bound::Included(dict_f64(0.0)), Bound::Unbounded),
            vec![ids[4], ids[5]],
            true,
        ),
        (
            SargableQuery::Range(Bound::Included(dict_f64(-0.0)), Bound::Unbounded),
            vec![ids[1], ids[2], ids[3], ids[4], ids[5]],
            true,
        ),
        (
            SargableQuery::Range(Bound::Excluded(dict_f64(-0.0)), Bound::Unbounded),
            vec![ids[4], ids[5]],
            true,
        ),
        (
            SargableQuery::Range(Bound::Unbounded, Bound::Included(dict_f64(-0.0))),
            vec![ids[0], ids[1], ids[2], ids[3]],
            true,
        ),
        (
            SargableQuery::Range(Bound::Unbounded, Bound::Excluded(dict_f64(0.0))),
            vec![ids[0], ids[1], ids[2], ids[3]],
            true,
        ),
        (SargableQuery::Equals(dict_f64(0.0)), vec![ids[4]], true),
        (
            SargableQuery::Equals(dict_f64(-0.0)),
            vec![ids[1], ids[2], ids[3]],
            true,
        ),
    ];

    use crate::scalar::OrderedScalarIndex;
    use datafusion_common::DFSchema;
    use datafusion_expr::execution_props::ExecutionProps;
    use datafusion_expr::physical_planning_context::PhysicalPlanningContext;
    use datafusion_physical_expr::create_physical_expr;
    use futures::TryStreamExt;
    let df_schema = DFSchema::try_from(batch.schema()).unwrap();

    for (q, expected, check_ordered) in cases {
        // Independent check against `query.to_expr()` (same path `ordered_index_scan` uses).
        let phys = create_physical_expr(
            &q.to_expr(VALUE_COLUMN_NAME.to_string()),
            &df_schema,
            &ExecutionProps::default(),
            &PhysicalPlanningContext::default(),
        )
        .unwrap();
        let mask = phys
            .evaluate(&batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap();
        let mask = mask.as_boolean();
        let expr_ids: Vec<u64> = (0..batch.num_rows())
            .filter(|&i| mask.is_valid(i) && mask.value(i))
            .map(|i| ids[i])
            .collect();
        assert_eq!(
            expr_ids, expected,
            "query.to_expr oracle mismatch for {q:?}"
        );

        for track_nulls in [false, true] {
            let SearchResult::Exact(res) = idx
                .search_with_options(
                    &q,
                    SearchOptions::default().with_track_nulls(track_nulls),
                    &NoOpMetricsCollector,
                )
                .await
                .unwrap()
            else {
                panic!("expected exact for {q:?}");
            };
            assert_eq!(
                res.true_rows(),
                RowAddrTreeMap::from_iter(expected.clone()),
                "Dictionary<Int16, Float64> search_with_options mismatch for {q:?} (track_nulls={track_nulls})"
            );
            assert!(res.null_rows().is_empty());
        }

        if check_ordered {
            let ordered_batches: Vec<RecordBatch> = idx
                .search_ordered(
                    Some(&q),
                    arrow_schema::SortOptions::default(),
                    Arc::new(NoOpMetricsCollector),
                )
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let mut ordered_ids: Vec<u64> = ordered_batches
                .iter()
                .flat_map(|b| {
                    b.column(1)
                        .as_primitive::<UInt64Type>()
                        .values()
                        .iter()
                        .copied()
                })
                .collect();
            ordered_ids.sort_unstable();
            assert_eq!(
                ordered_ids, expected,
                "Dictionary<Int16, Float64> search_ordered mismatch for {q:?}"
            );
        }
    }

    // Half-NULL 3VL check: `x >= Float64(-0.0) AND x <= NULL` on `Dictionary<Int16, Float64>`
    // must mark only rows 4..=5 (`+0.0, 1.0`) as UNKNOWN and keep rows 0..=3 (`-1.0, -0.0`) FALSE,
    // matching `x >= Float64(-0.0)` under DataFusion's operand normalization.
    let half_null_plain_neg_zero = SargableQuery::Range(
        Bound::Included(ScalarValue::Float64(Some(-0.0))),
        Bound::Included(ScalarValue::Float64(None)),
    );
    let SearchResult::Exact(res_half_null) = idx
        .search_with_options(
            &half_null_plain_neg_zero,
            SearchOptions::default().with_track_nulls(true),
            &NoOpMetricsCollector,
        )
        .await
        .unwrap()
    else {
        panic!("expected exact for half_null_plain_neg_zero");
    };
    assert!(res_half_null.true_rows().is_empty());
    assert_eq!(
        *res_half_null.null_rows(),
        RowAddrTreeMap::from_iter([ids[4], ids[5]]),
        "Dictionary<Int16, Float64> half-NULL plain Float64(-0.0) null_rows mismatch"
    );

    // Mismatched dictionary key width (`Int32` vs `Int16`) must return Err, never panic.
    let wrong_width_q = SargableQuery::Equals(ScalarValue::Dictionary(
        Box::new(DataType::Int32),
        Box::new(ScalarValue::Float64(Some(0.0))),
    ));
    assert!(
        idx.search_with_options(
            &wrong_width_q,
            SearchOptions::default(),
            &NoOpMetricsCollector,
        )
        .await
        .is_err(),
        "mismatched dictionary key width must return Err in search_with_options"
    );
    assert!(
        idx.search_ordered(
            Some(&wrong_width_q),
            arrow_schema::SortOptions::default(),
            Arc::new(NoOpMetricsCollector),
        )
        .is_err(),
        "mismatched dictionary key width must return Err in search_ordered"
    );
}

#[tokio::test]
async fn test_unordered_directory_statistics_and_scan_summary_bounds() {
    use super::read_btree_scan_summary;
    use crate::Index;

    // Unordered concatenated directory:
    //   Page 0: legacy mixed nulls-last `[8, 9, NULL, NULL]` -> min=8, max=NULL, null_count=2
    //   Page 1: normal page `[0, 10]`                        -> min=0, max=10,   null_count=0
    // Provable lower bound across pages is `0`; upper bound is unprovable (`None`) because
    // Page 0's `max` is NULL.
    let tmp = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(ObjectStore::local()),
        tmp.as_ref().clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let page_schema = Arc::new(Schema::new(vec![
        Field::new(BTREE_VALUES_COLUMN, DataType::Int32, true),
        Field::new(BTREE_IDS_COLUMN, DataType::UInt64, false),
    ]));
    let mut page_writer = store
        .new_index_file(BTREE_PAGES_NAME, page_schema.clone())
        .await
        .unwrap();
    let p0 = RecordBatch::try_new(
        page_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![Some(8), Some(9), None, None])) as ArrayRef,
            Arc::new(UInt64Array::from(vec![
                addr(0, 0),
                addr(0, 1),
                addr(0, 2),
                addr(0, 3),
            ])) as ArrayRef,
        ],
    )
    .unwrap();
    let p1 = RecordBatch::try_new(
        page_schema,
        vec![
            Arc::new(Int32Array::from(vec![Some(0), Some(10)])) as ArrayRef,
            Arc::new(UInt64Array::from(vec![addr(0, 4), addr(0, 5)])) as ArrayRef,
        ],
    )
    .unwrap();
    page_writer.write_record_batch(p0).await.unwrap();
    page_writer.write_record_batch(p1).await.unwrap();
    page_writer.finish().await.unwrap();

    let lookup_schema = Arc::new(Schema::new(vec![
        Field::new("min", DataType::Int32, true),
        Field::new("max", DataType::Int32, true),
        Field::new("null_count", DataType::UInt32, false),
        Field::new("page_idx", DataType::UInt32, false),
    ]));
    let lookup_batch = RecordBatch::try_new(
        lookup_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![Some(8), Some(0)])) as ArrayRef,
            Arc::new(Int32Array::from(vec![None, Some(10)])) as ArrayRef,
            Arc::new(UInt32Array::from(vec![2u32, 0])) as ArrayRef,
            Arc::new(UInt32Array::from(vec![0u32, 1])) as ArrayRef,
        ],
    )
    .unwrap();
    let mut lookup_writer = store
        .new_index_file(BTREE_LOOKUP_NAME, lookup_schema)
        .await
        .unwrap();
    lookup_writer
        .write_record_batch(lookup_batch)
        .await
        .unwrap();
    lookup_writer.finish().await.unwrap();

    let idx = BTreeIndex::load(store.clone(), None, &LanceCache::no_cache(), true)
        .await
        .unwrap();
    let stats = idx.statistics().unwrap();
    assert_eq!(stats["num_pages"], 2);
    assert_eq!(stats["min"], serde_json::json!("0"));
    assert_eq!(
        stats["max"],
        serde_json::json!("N/A"),
        "expected N/A max for unclosed mixed page, got {stats}"
    );

    let summary = read_btree_scan_summary(store.as_ref(), 0, &DataType::Int32)
        .await
        .unwrap()
        .expect("expected BTreeScanSummary");
    assert_eq!(summary.min, Some(ScalarValue::Int32(Some(0))));
    assert_eq!(summary.max, None);
    assert_eq!(summary.num_pages, 2);
}

#[test]
fn test_unordered_directory_large_in_list_stays_bounded_by_page_count() {
    // 4,096 overlapping pages `[i, 1_000_000 + i]` queried with 65,536 values in
    // `[10_000, 75_535]`: page-first short-circuiting keeps temporary matches O(num_pages)
    // instead of O(num_pages * query.len()) = 268M entries.
    let num_pages = 4096i32;
    let mins = Int32Array::from_iter_values(0..num_pages);
    let maxs = Int32Array::from_iter_values((0..num_pages).map(|i| 1_000_000 + i));
    let null_counts = UInt32Array::from(vec![0u32; num_pages as usize]);
    let page_ids = UInt32Array::from_iter_values(0..num_pages as u32);
    let dir_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("min", DataType::Int32, true),
            Field::new("max", DataType::Int32, true),
            Field::new("null_count", DataType::UInt32, false),
            Field::new("page_idx", DataType::UInt32, false),
        ])),
        vec![
            Arc::new(mins) as ArrayRef,
            Arc::new(maxs) as ArrayRef,
            Arc::new(null_counts) as ArrayRef,
            Arc::new(page_ids) as ArrayRef,
        ],
    )
    .unwrap();
    let lookup = BTreeLookup::try_new(dir_batch).unwrap();
    assert!(!lookup.is_directory_ordered);

    let needles = Int32Array::from_iter_values(10_000..(10_000 + 65_536));
    let matched = lookup.pages_in(&needles).unwrap();
    assert_eq!(matched.len(), num_pages as usize);
    assert!(matched.iter().all(|m| matches!(m, Matches::Some(_))));
}
