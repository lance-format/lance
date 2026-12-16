// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Exhaustive oracle parity, edge-case, and SIMD verification tests for `ZoneMapSoa`.

use std::ops::Bound;
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BinaryArray, BinaryViewArray, DictionaryArray, Float32Array, Float64Array,
    Int32Array, Int64Array, LargeBinaryArray, LargeStringArray, RecordBatch, StringArray,
    StringViewArray, TimestampMicrosecondArray, UInt32Array, UInt64Array, new_null_array,
};
use arrow_schema::{DataType, Field, Schema};
use datafusion_common::ScalarValue;
use lance_core::cache::LanceCache;
use lance_core::deepsize::DeepSizeOf;

use super::super::lance_format::LanceIndexStore;
use super::super::{FullTextSearchQuery, SargableQuery, ScalarIndex};
use super::soa::{
    ZoneMapSoa, eval_i32_raw_scalar, eval_i32_raw_simd, eval_i64_raw_scalar, eval_i64_raw_simd,
    eval_u32_raw_scalar, eval_u32_raw_simd, eval_u64_raw_scalar, eval_u64_raw_simd,
    f32_to_sortable_i32, f64_to_sortable_i64, prefix8_be,
};
use super::{ZoneMapIndex, ZoneMapIndexVersion};
use crate::metrics::NoOpMetricsCollector;

fn make_mem_store() -> Arc<LanceIndexStore> {
    let dir = tempfile::tempdir().unwrap();
    let store = lance_io::object_store::ObjectStore::local();
    let path = object_store::path::Path::from_filesystem_path(dir.keep()).unwrap();
    Arc::new(LanceIndexStore::new(
        Arc::new(store),
        path,
        Arc::new(LanceCache::no_cache()),
    ))
}

#[allow(clippy::too_many_arguments)]
fn build_batch(
    min_col: ArrayRef,
    max_col: ArrayRef,
    null_counts: Vec<u32>,
    nan_counts: Vec<u32>,
    neg_nan_counts: Option<Vec<u32>>,
    fragment_ids: Vec<u64>,
    zone_starts: Vec<u64>,
    zone_lengths: Vec<u64>,
) -> RecordBatch {
    let mut fields = vec![
        Field::new("min", min_col.data_type().clone(), true),
        Field::new("max", max_col.data_type().clone(), true),
        Field::new("null_count", DataType::UInt32, false),
        Field::new("nan_count", DataType::UInt32, false),
        Field::new("fragment_id", DataType::UInt64, false),
        Field::new("zone_start", DataType::UInt64, false),
        Field::new("zone_length", DataType::UInt64, false),
    ];
    let mut cols: Vec<ArrayRef> = vec![
        min_col,
        max_col,
        Arc::new(UInt32Array::from(null_counts)),
        Arc::new(UInt32Array::from(nan_counts)),
        Arc::new(UInt64Array::from(fragment_ids)),
        Arc::new(UInt64Array::from(zone_starts)),
        Arc::new(UInt64Array::from(zone_lengths)),
    ];
    if let Some(neg) = neg_nan_counts {
        fields.push(Field::new("negative_nan_count", DataType::UInt32, true));
        cols.push(Arc::new(UInt32Array::from(neg)));
    }
    RecordBatch::try_new(Arc::new(Schema::new(fields)), cols).unwrap()
}

fn index_from_batch(batch: RecordBatch, version: ZoneMapIndexVersion) -> ZoneMapIndex {
    ZoneMapIndex::try_from_serialized(
        batch,
        make_mem_store(),
        None,
        &LanceCache::no_cache(),
        8192,
        None,
        false,
        false,
        version,
    )
    .unwrap()
}

/// Assert bit-for-bit parity between `ZoneMapSoa::evaluate_zones_mask` and Stock
/// `ZoneMapIndex::evaluate_zone_against_query` for every zone and every query.
fn assert_soa_matches_oracle(index: &ZoneMapIndex, queries: &[SargableQuery]) {
    let zones = index.zones();
    for query in queries {
        let soa_res = index.soa.evaluate_zones_mask(query);
        let oracle_res: lance_core::Result<Vec<bool>> = zones
            .iter()
            .map(|z| index.evaluate_zone_against_query(z, query))
            .collect();
        match (soa_res, oracle_res) {
            (Ok(mask), Ok(expected)) => {
                for (i, &exp) in expected.iter().enumerate() {
                    let got = (mask[i / 64] & (1u64 << (i % 64))) != 0;
                    assert_eq!(
                        got, exp,
                        "mismatch at zone {i} (dt={:?}, zone={:?}) for query {query:?}",
                        index.data_type, zones[i]
                    );
                }
                // Unused tail bits must always be 0.
                let rem = zones.len() % 64;
                if rem > 0 {
                    let last_word = *mask.last().unwrap();
                    assert_eq!(
                        last_word >> rem,
                        0,
                        "non-zero tail bits in mask for query {query:?}"
                    );
                }
            }
            (Err(_), Err(_)) => {}
            (s, o) => panic!("error parity mismatch for query {query:?}: soa={s:?}, oracle={o:?}"),
        }
    }
}

#[tokio::test]
async fn test_excluded_min_max_and_empty_interior_inverted_ranges() {
    // 4 zones:
    // 0: bounded [5, 6]
    // 1: bounded [1, 20]
    // 2: missing extrema WITH comparable values (null_count=1, length=5)
    // 3: missing extrema all-null (null_count=5, length=5)
    let i64_batch = build_batch(
        Arc::new(Int64Array::from(vec![Some(5), Some(1), None, None])),
        Arc::new(Int64Array::from(vec![Some(6), Some(20), None, None])),
        vec![0, 0, 1, 5],
        vec![0, 0, 0, 0],
        Some(vec![0, 0, 0, 0]),
        vec![0, 1, 2, 3],
        vec![0, 0, 0, 0],
        vec![10, 10, 5, 5],
    );
    let i64_idx = index_from_batch(i64_batch, ZoneMapIndexVersion::V1);
    let i64_queries = vec![
        // x > 5 AND x < 6 -> Stock keeps [5, 6] AND [1, 20] AND missing-comparable!
        SargableQuery::Range(
            Bound::Excluded(ScalarValue::Int64(Some(5))),
            Bound::Excluded(ScalarValue::Int64(Some(6))),
        ),
        // Inverted range [10, 5] -> Stock keeps [1, 20] (max>=10 && min<=5) & missing-comparable!
        SargableQuery::Range(
            Bound::Included(ScalarValue::Int64(Some(10))),
            Bound::Included(ScalarValue::Int64(Some(5))),
        ),
        // Excluded(MAX): bounded zones MUST be pruned, missing-comparable MUST be kept!
        SargableQuery::Range(
            Bound::Excluded(ScalarValue::Int64(Some(i64::MAX))),
            Bound::Unbounded,
        ),
        // Excluded(MIN): bounded zones MUST be pruned, missing-comparable MUST be kept!
        SargableQuery::Range(
            Bound::Unbounded,
            Bound::Excluded(ScalarValue::Int64(Some(i64::MIN))),
        ),
    ];
    assert_soa_matches_oracle(&i64_idx, &i64_queries);
    // Explicit assertions on exact bits:
    let m_open = i64_idx.soa.evaluate_zones_mask(&i64_queries[0]).unwrap();
    assert_eq!(m_open[0], 0b0111); // zones 0, 1, 2 kept; zone 3 pruned
    let m_max = i64_idx.soa.evaluate_zones_mask(&i64_queries[2]).unwrap();
    assert_eq!(m_max[0], 0b0100); // bounded 0,1 pruned; missing-comparable 2 kept; all-null 3 pruned
    let m_min = i64_idx.soa.evaluate_zones_mask(&i64_queries[3]).unwrap();
    assert_eq!(m_min[0], 0b0100);

    // Repeat for u64, i32, u32!
    let u64_batch = build_batch(
        Arc::new(UInt64Array::from(vec![Some(5), Some(1), None, None])),
        Arc::new(UInt64Array::from(vec![Some(6), Some(20), None, None])),
        vec![0, 0, 1, 5],
        vec![0, 0, 0, 0],
        Some(vec![0, 0, 0, 0]),
        vec![0, 1, 2, 3],
        vec![0, 0, 0, 0],
        vec![10, 10, 5, 5],
    );
    let u64_idx = index_from_batch(u64_batch, ZoneMapIndexVersion::V1);
    let u64_queries = vec![
        SargableQuery::Range(
            Bound::Excluded(ScalarValue::UInt64(Some(5))),
            Bound::Excluded(ScalarValue::UInt64(Some(6))),
        ),
        SargableQuery::Range(
            Bound::Excluded(ScalarValue::UInt64(Some(u64::MAX))),
            Bound::Unbounded,
        ),
        SargableQuery::Range(
            Bound::Unbounded,
            Bound::Excluded(ScalarValue::UInt64(Some(u64::MIN))),
        ),
    ];
    assert_soa_matches_oracle(&u64_idx, &u64_queries);
    assert_eq!(
        u64_idx.soa.evaluate_zones_mask(&u64_queries[1]).unwrap()[0],
        0b0100
    );
    assert_eq!(
        u64_idx.soa.evaluate_zones_mask(&u64_queries[2]).unwrap()[0],
        0b0100
    );

    let i32_batch = build_batch(
        Arc::new(Int32Array::from(vec![Some(5), Some(1), None, None])),
        Arc::new(Int32Array::from(vec![Some(6), Some(20), None, None])),
        vec![0, 0, 1, 5],
        vec![0, 0, 0, 0],
        Some(vec![0, 0, 0, 0]),
        vec![0, 1, 2, 3],
        vec![0, 0, 0, 0],
        vec![10, 10, 5, 5],
    );
    let i32_idx = index_from_batch(i32_batch, ZoneMapIndexVersion::V1);
    let i32_queries = vec![
        SargableQuery::Range(
            Bound::Excluded(ScalarValue::Int32(Some(5))),
            Bound::Excluded(ScalarValue::Int32(Some(6))),
        ),
        SargableQuery::Range(
            Bound::Excluded(ScalarValue::Int32(Some(i32::MAX))),
            Bound::Unbounded,
        ),
        SargableQuery::Range(
            Bound::Unbounded,
            Bound::Excluded(ScalarValue::Int32(Some(i32::MIN))),
        ),
    ];
    assert_soa_matches_oracle(&i32_idx, &i32_queries);
    assert_eq!(
        i32_idx.soa.evaluate_zones_mask(&i32_queries[1]).unwrap()[0],
        0b0100
    );
    assert_eq!(
        i32_idx.soa.evaluate_zones_mask(&i32_queries[2]).unwrap()[0],
        0b0100
    );

    let u32_batch = build_batch(
        Arc::new(UInt32Array::from(vec![Some(5), Some(1), None, None])),
        Arc::new(UInt32Array::from(vec![Some(6), Some(20), None, None])),
        vec![0, 0, 1, 5],
        vec![0, 0, 0, 0],
        Some(vec![0, 0, 0, 0]),
        vec![0, 1, 2, 3],
        vec![0, 0, 0, 0],
        vec![10, 10, 5, 5],
    );
    let u32_idx = index_from_batch(u32_batch, ZoneMapIndexVersion::V1);
    let u32_queries = vec![
        SargableQuery::Range(
            Bound::Excluded(ScalarValue::UInt32(Some(5))),
            Bound::Excluded(ScalarValue::UInt32(Some(6))),
        ),
        SargableQuery::Range(
            Bound::Excluded(ScalarValue::UInt32(Some(u32::MAX))),
            Bound::Unbounded,
        ),
        SargableQuery::Range(
            Bound::Unbounded,
            Bound::Excluded(ScalarValue::UInt32(Some(u32::MIN))),
        ),
    ];
    assert_soa_matches_oracle(&u32_idx, &u32_queries);
    assert_eq!(
        u32_idx.soa.evaluate_zones_mask(&u32_queries[1]).unwrap()[0],
        0b0100
    );
    assert_eq!(
        u32_idx.soa.evaluate_zones_mask(&u32_queries[2]).unwrap()[0],
        0b0100
    );
}

#[tokio::test]
async fn test_float_is_in_nan_separation_large_list_and_legacy_v0() {
    // V1 Float64 zones:
    // 0: [1.0, 1.0] with 1 +NaN (nan_count=1, neg_nan=0)
    // 1: [-5.0, -2.0] with 1 -NaN (nan_count=1, neg_nan=1)
    // 2: [-0.0, +0.0] clean
    // 3: [10.0, 20.0] clean
    // 4: all-NaN (+NaN only: min=None, max=None, nan_count=4, neg_nan=0, len=4)
    // 5: missing extrema with comparable (min=None, max=None, null_count=1, nan_count=0, len=4)
    let f64_batch = build_batch(
        Arc::new(Float64Array::from(vec![
            Some(1.0),
            Some(-5.0),
            Some(-0.0),
            Some(10.0),
            None,
            None,
        ])),
        Arc::new(Float64Array::from(vec![
            Some(1.0),
            Some(-2.0),
            Some(0.0),
            Some(20.0),
            None,
            None,
        ])),
        vec![0, 0, 0, 0, 0, 1],
        vec![1, 1, 0, 0, 4, 0],
        Some(vec![0, 1, 0, 0, 0, 0]),
        vec![0, 1, 2, 3, 4, 5],
        vec![0; 6],
        vec![4; 6],
    );
    let idx = index_from_batch(f64_batch, ZoneMapIndexVersion::V1);

    // K > 16 probes with +NaN and 18 finite values > 1.0 (must retain zone 0 & zone 4 via +NaN!)
    let mut big_with_pos_nan: Vec<Option<f64>> = (2..20).map(|x| Some(x as f64)).collect();
    big_with_pos_nan.push(Some(f64::NAN));
    let mut big_with_neg_nan: Vec<Option<f64>> = (25..45).map(|x| Some(x as f64)).collect();
    big_with_neg_nan.push(Some(-f64::NAN));
    let mut big_with_null: Vec<Option<f64>> = (25..45).map(|x| Some(x as f64)).collect();
    big_with_null.push(None);

    let queries = vec![
        SargableQuery::IsIn(Arc::new(Float64Array::from(big_with_pos_nan))),
        SargableQuery::IsIn(Arc::new(Float64Array::from(big_with_neg_nan))),
        SargableQuery::IsIn(Arc::new(Float64Array::from(big_with_null))),
        SargableQuery::Equals(ScalarValue::Float64(Some(-0.0))),
        SargableQuery::Equals(ScalarValue::Float64(Some(0.0))),
        SargableQuery::Equals(ScalarValue::Float64(Some(f64::NAN))),
        SargableQuery::Equals(ScalarValue::Float64(Some(-f64::NAN))),
        SargableQuery::Range(
            Bound::Included(ScalarValue::Float64(Some(15.0))),
            Bound::Unbounded,
        ),
        SargableQuery::Range(
            Bound::Unbounded,
            Bound::Included(ScalarValue::Float64(Some(-10.0))),
        ),
        SargableQuery::Range(
            Bound::Excluded(ScalarValue::Float64(Some(f64::INFINITY))),
            Bound::Unbounded,
        ),
        SargableQuery::Range(
            Bound::Unbounded,
            Bound::Excluded(ScalarValue::Float64(Some(f64::NEG_INFINITY))),
        ),
        SargableQuery::Range(
            Bound::Included(ScalarValue::Float64(Some(f64::NAN))),
            Bound::Unbounded,
        ),
        SargableQuery::Range(
            Bound::Unbounded,
            Bound::Included(ScalarValue::Float64(Some(-f64::NAN))),
        ),
    ];
    assert_soa_matches_oracle(&idx, &queries);
    // Explicitly assert zone 0 ([1.0, 1.0] + +NaN) is kept by big_with_pos_nan!
    let m0 = idx.soa.evaluate_zones_mask(&queries[0]).unwrap()[0];
    assert_ne!(m0 & 1, 0, "zone 0 with +NaN must be retained by IsIn(+NaN)");

    // Legacy V0 Float64 with NaN max marker (`has_any_nan_bound = true`)
    let v0_batch = build_batch(
        Arc::new(Float64Array::from(vec![Some(1.0), Some(f64::NAN), None])),
        Arc::new(Float64Array::from(vec![
            Some(f64::NAN),
            Some(f64::NAN),
            None,
        ])),
        vec![0, 0, 1],
        vec![1, 2, 0],
        None,
        vec![0, 1, 2],
        vec![0; 3],
        vec![4; 3],
    );
    let v0_idx = index_from_batch(v0_batch, ZoneMapIndexVersion::V0);
    assert_soa_matches_oracle(&v0_idx, &queries);

    // Float32 parity
    let f32_batch = build_batch(
        Arc::new(Float32Array::from(vec![Some(1.0), Some(-5.0), None])),
        Arc::new(Float32Array::from(vec![Some(1.0), Some(-2.0), None])),
        vec![0, 0, 1],
        vec![1, 1, 0],
        Some(vec![0, 1, 0]),
        vec![0, 1, 2],
        vec![0; 3],
        vec![4; 3],
    );
    let f32_idx = index_from_batch(f32_batch, ZoneMapIndexVersion::V1);
    let mut big_f32: Vec<Option<f32>> = (2..25).map(|x| Some(x as f32)).collect();
    big_f32.push(Some(f32::NAN));
    let f32_queries = vec![
        SargableQuery::IsIn(Arc::new(Float32Array::from(big_f32))),
        SargableQuery::Range(
            Bound::Included(ScalarValue::Float32(Some(0.0))),
            Bound::Unbounded,
        ),
        SargableQuery::Range(
            Bound::Unbounded,
            Bound::Included(ScalarValue::Float32(Some(-10.0))),
        ),
    ];
    assert_soa_matches_oracle(&f32_idx, &f32_queries);
}

#[tokio::test]
async fn test_varlen_prefix_ties_embedded_nuls_utf8_and_inverted_ranges() {
    // Same 8-byte prefix "abcdefgh", short strings, embedded NULs, UTF-8 multibyte.
    let utf8_batch = build_batch(
        Arc::new(StringArray::from(vec![
            Some("abcdefgh0"),
            Some("abcdefgh5"),
            Some("a"),
            Some("a\0"),
            Some("中文a"),
            None,
        ])),
        Arc::new(StringArray::from(vec![
            Some("abcdefgh2"),
            Some("abcdefgh9"),
            Some("z"),
            Some("a\0b"),
            Some("中文z"),
            None,
        ])),
        vec![0, 0, 0, 0, 0, 1],
        vec![0; 6],
        Some(vec![0; 6]),
        vec![0, 1, 2, 3, 4, 5],
        vec![0; 6],
        vec![10; 6],
    );
    let idx = index_from_batch(utf8_batch, ZoneMapIndexVersion::V1);

    let mut big_in: Vec<Option<String>> = (0..25).map(|i| Some(format!("zzz_{i:02}"))).collect();
    big_in.push(Some("abcdefgh1".to_string()));
    big_in.push(Some("a\0".to_string()));

    let queries = vec![
        // Prefix tie on 8 bytes where exact suffix differs
        SargableQuery::Equals(ScalarValue::Utf8(Some("abcdefgh3".into()))),
        SargableQuery::Equals(ScalarValue::Utf8(Some("abcdefgh1".into()))),
        // Short string vs embedded NUL
        SargableQuery::Equals(ScalarValue::Utf8(Some("a".into()))),
        SargableQuery::Equals(ScalarValue::Utf8(Some("a\0".into()))),
        SargableQuery::Range(
            Bound::Included(ScalarValue::Utf8(Some("a\0".into()))),
            Bound::Excluded(ScalarValue::Utf8(Some("a\0b".into()))),
        ),
        // Inverted VarLen range ["z", "a"] -> Stock retains zone ["a", "z"]!
        SargableQuery::Range(
            Bound::Included(ScalarValue::Utf8(Some("z".into()))),
            Bound::Included(ScalarValue::Utf8(Some("a".into()))),
        ),
        // LikePrefix: ASCII, UTF-8, empty, and all-0xFF-like
        SargableQuery::LikePrefix(ScalarValue::Utf8(Some("abcdefgh".into()))),
        SargableQuery::LikePrefix(ScalarValue::Utf8(Some("中文".into()))),
        SargableQuery::LikePrefix(ScalarValue::Utf8(Some("".into()))),
        // Large IsIn (> 16 probes) & mismatched variant (LargeUtf8 on Utf8 column)
        SargableQuery::IsIn(Arc::new(StringArray::from(big_in))),
        SargableQuery::IsIn(Arc::new(LargeStringArray::from(vec![Some("abcdefgh1")]))),
    ];
    assert_soa_matches_oracle(&idx, &queries);

    // Binary with embedded NULs, BinaryView, Utf8View, LargeBinary
    let bin_batch = build_batch(
        Arc::new(BinaryArray::from(vec![
            Some(b"a".as_slice()),
            Some(b"a\0".as_slice()),
            Some(b"abcdefgh\x01".as_slice()),
        ])),
        Arc::new(BinaryArray::from(vec![
            Some(b"a".as_slice()),
            Some(b"a\0\0".as_slice()),
            Some(b"abcdefgh\x05".as_slice()),
        ])),
        vec![0; 3],
        vec![0; 3],
        Some(vec![0; 3]),
        vec![0, 1, 2],
        vec![0; 3],
        vec![10; 3],
    );
    let bin_idx = index_from_batch(bin_batch, ZoneMapIndexVersion::V1);
    let bin_queries = vec![
        SargableQuery::Equals(ScalarValue::Binary(Some(b"a\0".to_vec()))),
        SargableQuery::Range(
            Bound::Included(ScalarValue::Binary(Some(b"a\0".to_vec()))),
            Bound::Included(ScalarValue::Binary(Some(b"a\0".to_vec()))),
        ),
        SargableQuery::Range(
            Bound::Excluded(ScalarValue::Binary(Some(b"abcdefgh\x05".to_vec()))),
            Bound::Unbounded,
        ),
    ];
    assert_soa_matches_oracle(&bin_idx, &bin_queries);

    // Utf8View & BinaryView & LargeBinary
    let uv_batch = build_batch(
        Arc::new(StringViewArray::from(vec![Some("alpha"), Some("gamma")])),
        Arc::new(StringViewArray::from(vec![Some("beta"), Some("omega")])),
        vec![0, 0],
        vec![0, 0],
        Some(vec![0, 0]),
        vec![0, 1],
        vec![0, 0],
        vec![5, 5],
    );
    let uv_idx = index_from_batch(uv_batch, ZoneMapIndexVersion::V1);
    assert_soa_matches_oracle(
        &uv_idx,
        &[
            SargableQuery::Equals(ScalarValue::Utf8View(Some("alpha".into()))),
            SargableQuery::Range(
                Bound::Included(ScalarValue::Utf8View(Some("c".into()))),
                Bound::Included(ScalarValue::Utf8View(Some("h".into()))),
            ),
        ],
    );

    let bv_batch = build_batch(
        Arc::new(BinaryViewArray::from(vec![Some(b"aa".as_slice())])),
        Arc::new(BinaryViewArray::from(vec![Some(b"cc".as_slice())])),
        vec![0],
        vec![0],
        Some(vec![0]),
        vec![0],
        vec![0],
        vec![5],
    );
    let bv_idx = index_from_batch(bv_batch, ZoneMapIndexVersion::V1);
    assert_soa_matches_oracle(
        &bv_idx,
        &[SargableQuery::Equals(ScalarValue::BinaryView(Some(
            b"bb".to_vec(),
        )))],
    );

    let lb_batch = build_batch(
        Arc::new(LargeBinaryArray::from(vec![Some(b"aa".as_slice())])),
        Arc::new(LargeBinaryArray::from(vec![Some(b"cc".as_slice())])),
        vec![0],
        vec![0],
        Some(vec![0]),
        vec![0],
        vec![0],
        vec![5],
    );
    let lb_idx = index_from_batch(lb_batch, ZoneMapIndexVersion::V1);
    assert_soa_matches_oracle(
        &lb_idx,
        &[SargableQuery::Equals(ScalarValue::LargeBinary(Some(
            b"bb".to_vec(),
        )))],
    );
}

#[tokio::test]
async fn test_dictionary_valid_key_pointing_to_null_uses_logical_validity() {
    // Key 0 is valid in the keys array, but dictionary value at index 0 is NULL!
    let values = Arc::new(Int64Array::from(vec![None, Some(10), Some(20)]));
    let min_dict: ArrayRef = Arc::new(
        DictionaryArray::<arrow_array::types::Int32Type>::try_new(
            Int32Array::from(vec![Some(0), Some(1)]),
            values.clone(),
        )
        .unwrap(),
    );
    let max_dict: ArrayRef = Arc::new(
        DictionaryArray::<arrow_array::types::Int32Type>::try_new(
            Int32Array::from(vec![Some(0), Some(2)]),
            values,
        )
        .unwrap(),
    );
    let batch = build_batch(
        min_dict,
        max_dict,
        vec![1, 0], // zone 0 has length=5, null_count=1 -> comparable values exist despite null extrema!
        vec![0, 0],
        Some(vec![0, 0]),
        vec![0, 1],
        vec![0, 0],
        vec![5, 5],
    );
    let idx = index_from_batch(batch, ZoneMapIndexVersion::V1);
    let queries = vec![
        SargableQuery::Equals(ScalarValue::Int64(Some(999))),
        SargableQuery::Range(
            Bound::Excluded(ScalarValue::Int64(Some(i64::MAX))),
            Bound::Unbounded,
        ),
        SargableQuery::IsNull(),
    ];
    assert_soa_matches_oracle(&idx, &queries);
    // Zone 0 MUST be kept on Equals(999) because logical extrema are NULL and length > null_count!
    assert_ne!(
        idx.soa.evaluate_zones_mask(&queries[0]).unwrap()[0] & 1,
        0,
        "dictionary key pointing to NULL value must be treated as missing extrema"
    );

    // zones_as_batch() must normalize valid-key-to-NULL into a null dictionary key,
    // preserving Stock's observable Arrow validity (`is_null(0) == true`, `is_null(1) == false`).
    let out = idx.zones_as_batch().unwrap();
    let out_min = out.column_by_name("min").unwrap();
    let out_max = out.column_by_name("max").unwrap();
    assert!(out_min.is_null(0));
    assert!(out_max.is_null(0));
    assert!(!out_min.is_null(1));
    assert!(!out_max.is_null(1));
}

#[tokio::test]
async fn test_candidate_fragment_ids_zero_length_and_fts_error_order() {
    // All zero-length zones on ordinary column: FullTextSearch must return Ok(empty)!
    let empty_len_batch = build_batch(
        Arc::new(Int64Array::from(vec![Some(1), Some(2)])),
        Arc::new(Int64Array::from(vec![Some(10), Some(20)])),
        vec![0, 0],
        vec![0, 0],
        Some(vec![0, 0]),
        vec![0, 1],
        vec![0, 0],
        vec![0, 0],
    );
    let idx = index_from_batch(empty_len_batch, ZoneMapIndexVersion::V1);
    let fts = SargableQuery::FullTextSearch(FullTextSearchQuery::new("hello".to_string()));
    let frags = idx
        .candidate_fragment_ids(&fts, &NoOpMetricsCollector)
        .await
        .unwrap()
        .unwrap();
    assert!(frags.is_empty());

    // Invalid fragment_id (> u32::MAX) BEFORE a non-empty zone: InvalidInput wins over NotSupported!
    let bad_frag_batch = build_batch(
        Arc::new(Int64Array::from(vec![Some(1), Some(2)])),
        Arc::new(Int64Array::from(vec![Some(10), Some(20)])),
        vec![0, 0],
        vec![0, 0],
        Some(vec![0, 0]),
        vec![u64::from(u32::MAX) + 1, 1],
        vec![0, 0],
        vec![0, 5],
    );
    let bad_idx = index_from_batch(bad_frag_batch, ZoneMapIndexVersion::V1);
    let err = bad_idx
        .candidate_fragment_ids(&fts, &NoOpMetricsCollector)
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("Invalid zone fragment ID"),
        "expected Invalid zone fragment ID, got: {err}"
    );
}

#[tokio::test]
async fn test_sliced_record_batch_and_zones_as_batch_schema_contract() {
    let batch = build_batch(
        Arc::new(TimestampMicrosecondArray::from(vec![
            Some(100),
            Some(200),
            Some(300),
            Some(400),
            Some(500),
        ])),
        Arc::new(TimestampMicrosecondArray::from(vec![
            Some(150),
            Some(250),
            Some(350),
            Some(450),
            Some(550),
        ])),
        vec![0, 1, 0, 2, 0],
        vec![0; 5],
        Some(vec![0; 5]),
        vec![10, 11, 12, 13, 14],
        vec![0, 0, 0, 0, 0],
        vec![100; 5],
    );
    // Slice with non-zero offset!
    let sliced = batch.slice(2, 3);
    let idx = index_from_batch(sliced, ZoneMapIndexVersion::V1);
    assert_eq!(idx.num_zones(), 3);
    let queries = vec![
        SargableQuery::Equals(ScalarValue::TimestampMicrosecond(Some(325), None)),
        SargableQuery::Range(
            Bound::Included(ScalarValue::TimestampMicrosecond(Some(360), None)),
            Bound::Included(ScalarValue::TimestampMicrosecond(Some(420), None)),
        ),
        SargableQuery::IsNull(),
    ];
    assert_soa_matches_oracle(&idx, &queries);

    // Verify zones_as_batch() exact schema contract on both V1 and V0:
    let out_v1 = idx.zones_as_batch().unwrap();
    assert_eq!(
        out_v1.schema().metadata().get("rows_per_zone"),
        Some(&"8192".to_string())
    );
    assert!(
        out_v1
            .schema()
            .field_with_name("negative_nan_count")
            .unwrap()
            .is_nullable(),
        "V1 negative_nan_count field must remain nullable"
    );
    assert!(idx.deep_size_of() > 0);

    // V0 with nan_count > 0 -> negative_nan_count must be NULL (not 0)!
    let v0_batch = build_batch(
        Arc::new(Float64Array::from(vec![Some(1.0), Some(2.0)])),
        Arc::new(Float64Array::from(vec![Some(5.0), Some(6.0)])),
        vec![0, 0],
        vec![0, 2],
        None,
        vec![0, 1],
        vec![0, 0],
        vec![10, 10],
    );
    let v0_idx = index_from_batch(v0_batch, ZoneMapIndexVersion::V0);
    let out_v0 = v0_idx.zones_as_batch().unwrap();
    let neg_col = out_v0
        .column_by_name("negative_nan_count")
        .unwrap()
        .as_any()
        .downcast_ref::<UInt32Array>()
        .unwrap();
    assert!(neg_col.is_valid(0));
    assert_eq!(neg_col.value(0), 0);
    assert!(neg_col.is_null(1));
    assert_eq!(
        out_v0.schema().metadata().get("rows_per_zone"),
        Some(&"8192".to_string())
    );
}

#[test]
fn test_simd_vs_scalar_parity_multi_word_and_tail_lanes() {
    // 135 zones: spans 3 u64 words (64 + 64 + 7 tail lanes) to exercise full SIMD + tail!
    let z = 135usize;
    let mins_i64: Vec<i64> = (0..z as i64).map(|i| i * 10 - 500).collect();
    let maxs_i64: Vec<i64> = mins_i64.iter().map(|&m| m + 15).collect();
    for (lo, hi) in [
        (-1000, 1000),
        (-200, 100),
        (50, 50),
        (200, -200), // inverted!
        (i64::MIN, i64::MAX),
    ] {
        let mut s = vec![0u64; z.div_ceil(64)];
        let mut v = vec![0u64; z.div_ceil(64)];
        eval_i64_raw_scalar(&mins_i64, &maxs_i64, lo, hi, &mut s);
        eval_i64_raw_simd(&mins_i64, &maxs_i64, lo, hi, &mut v);
        assert_eq!(v, s, "i64 SIMD mismatch for [{lo}, {hi}]");
    }

    let mins_u64: Vec<u64> = (0..z as u64)
        .map(|i| {
            if i % 2 == 0 {
                i * 10
            } else {
                (1u64 << 63) + i * 10
            }
        })
        .collect();
    let maxs_u64: Vec<u64> = mins_u64.iter().map(|&m| m + 15).collect();
    for (lo, hi) in [
        (0u64, u64::MAX),
        (100, (1u64 << 63) + 200),
        ((1u64 << 63) + 50, 100), // inverted across sign bit!
    ] {
        let mut s = vec![0u64; z.div_ceil(64)];
        let mut v = vec![0u64; z.div_ceil(64)];
        eval_u64_raw_scalar(&mins_u64, &maxs_u64, lo, hi, &mut s);
        eval_u64_raw_simd(&mins_u64, &maxs_u64, lo, hi, &mut v);
        assert_eq!(v, s, "u64 SIMD mismatch for [{lo}, {hi}]");
    }

    let mins_i32: Vec<i32> = (0..z as i32).map(|i| i * 10 - 500).collect();
    let maxs_i32: Vec<i32> = mins_i32.iter().map(|&m| m + 15).collect();
    for (lo, hi) in [(-200, 100), (50, 50), (200, -200)] {
        let mut s = vec![0u64; z.div_ceil(64)];
        let mut v = vec![0u64; z.div_ceil(64)];
        eval_i32_raw_scalar(&mins_i32, &maxs_i32, lo, hi, &mut s);
        eval_i32_raw_simd(&mins_i32, &maxs_i32, lo, hi, &mut v);
        assert_eq!(v, s, "i32 SIMD mismatch for [{lo}, {hi}]");
    }

    let mins_u32: Vec<u32> = (0..z as u32)
        .map(|i| {
            if i % 2 == 0 {
                i * 10
            } else {
                (1u32 << 31) + i * 10
            }
        })
        .collect();
    let maxs_u32: Vec<u32> = mins_u32.iter().map(|&m| m + 15).collect();
    for (lo, hi) in [(0, u32::MAX), (100, (1u32 << 31) + 200), (1u32 << 31, 50)] {
        let mut s = vec![0u64; z.div_ceil(64)];
        let mut v = vec![0u64; z.div_ceil(64)];
        eval_u32_raw_scalar(&mins_u32, &maxs_u32, lo, hi, &mut s);
        eval_u32_raw_simd(&mins_u32, &maxs_u32, lo, hi, &mut v);
        assert_eq!(v, s, "u32 SIMD mismatch for [{lo}, {hi}]");
    }

    // Verify sortable float bijections and prefix8_be ordering
    let f64s = [
        -f64::NAN,
        f64::NEG_INFINITY,
        -100.0,
        -0.0,
        0.0,
        100.0,
        f64::INFINITY,
        f64::NAN,
    ];
    for w in f64s.windows(2) {
        assert!(f64_to_sortable_i64(w[0]) < f64_to_sortable_i64(w[1]));
    }
    let f32s = [
        -f32::NAN,
        f32::NEG_INFINITY,
        -100.0,
        -0.0,
        0.0,
        100.0,
        f32::INFINITY,
        f32::NAN,
    ];
    for w in f32s.windows(2) {
        assert!(f32_to_sortable_i32(w[0]) < f32_to_sortable_i32(w[1]));
    }
    assert!(prefix8_be(b"a") <= prefix8_be(b"a\0"));
    assert!(prefix8_be(b"a") < prefix8_be(b"b"));
}

#[tokio::test]
async fn test_null_and_nested_types_parity() {
    let null_batch = build_batch(
        new_null_array(&DataType::Null, 2),
        new_null_array(&DataType::Null, 2),
        vec![0, 5],
        vec![0, 0],
        Some(vec![0, 0]),
        vec![0, 1],
        vec![0, 0],
        vec![5, 5],
    );
    let null_idx = index_from_batch(null_batch, ZoneMapIndexVersion::V1);
    let fts = SargableQuery::FullTextSearch(FullTextSearchQuery::new("x".into()));
    assert_soa_matches_oracle(
        &null_idx,
        &[
            SargableQuery::IsNull(),
            SargableQuery::Equals(ScalarValue::Null),
            SargableQuery::Equals(ScalarValue::Int64(Some(1))),
            SargableQuery::IsIn(new_null_array(&DataType::Null, 2)),
            fts.clone(),
        ],
    );

    let struct_dt = DataType::Struct(vec![Field::new("a", DataType::Int32, true)].into());
    let nested_batch = build_batch(
        new_null_array(&struct_dt, 2),
        new_null_array(&struct_dt, 2),
        vec![5, 1],
        vec![0, 0],
        Some(vec![0, 0]),
        vec![0, 1],
        vec![0, 0],
        vec![5, 5],
    );
    let nested_idx = index_from_batch(nested_batch, ZoneMapIndexVersion::V1);
    assert_soa_matches_oracle(
        &nested_idx,
        &[
            SargableQuery::IsNull(),
            SargableQuery::Equals(ScalarValue::Null),
            SargableQuery::Equals(ScalarValue::Int32(Some(1))),
            fts,
        ],
    );

    // Ensure ZoneMapSoa::from_record_batch rejects V1 NaN bound with exact CorruptFile
    let bad_v1 = build_batch(
        Arc::new(Float64Array::from(vec![Some(1.0)])),
        Arc::new(Float64Array::from(vec![Some(f64::NAN)])),
        vec![0],
        vec![1],
        Some(vec![0]),
        vec![0],
        vec![0],
        vec![5],
    );
    assert!(ZoneMapSoa::from_record_batch(&bad_v1, ZoneMapIndexVersion::V1).is_err());
}

#[tokio::test]
async fn test_step2a_regressions_fsb_float_isin_heterogeneous_extrema_and_like_prefix_max_char() {
    // Regression 1: FixedSizeBinary (and Utf8) zone with missing extrema (min=max=NULL, length=1,
    // null_count=0, nan_count=0) queried with IsIn(Float64Array[1.0]) and IsIn(Float64Array[NaN]).
    let fsb_min = Arc::new(
        arrow_array::FixedSizeBinaryArray::try_from_sparse_iter_with_size(
            [None, Some([0x01u8; 16])].into_iter(),
            16,
        )
        .unwrap(),
    );
    let fsb_max = Arc::new(
        arrow_array::FixedSizeBinaryArray::try_from_sparse_iter_with_size(
            [None, Some([0x09u8; 16])].into_iter(),
            16,
        )
        .unwrap(),
    );
    let fsb_batch = build_batch(
        fsb_min,
        fsb_max,
        vec![0, 0],
        vec![0, 0],
        Some(vec![0, 0]),
        vec![10, 11],
        vec![0, 0],
        vec![1, 5],
    );
    let fsb_idx = index_from_batch(fsb_batch, ZoneMapIndexVersion::V1);
    let q_float = SargableQuery::IsIn(Arc::new(Float64Array::from(vec![Some(1.0)])));
    let q_nan = SargableQuery::IsIn(Arc::new(Float64Array::from(vec![Some(f64::NAN)])));
    assert_soa_matches_oracle(&fsb_idx, &[q_float.clone(), q_nan]);
    // Verify via public search() & candidate_fragment_ids() that zone 0 (frag 10) IS kept
    // and bounded zone 1 (frag 11) IS pruned on IsIn(Float64[1.0]).
    let frags = fsb_idx
        .candidate_fragment_ids(&q_float, &NoOpMetricsCollector)
        .await
        .unwrap()
        .unwrap();
    assert!(frags.contains(10));
    assert!(!frags.contains(11));

    // Regression 2: Heterogeneous extrema column types (min: Int32, max: Int64; and min: Utf8,
    // max: LargeUtf8) must decode cleanly into Generic SoA without panicking and match Stock.
    let hetero_num_batch = build_batch(
        Arc::new(Int32Array::from(vec![Some(1), None, Some(10)])),
        Arc::new(Int64Array::from(vec![Some(5), None, Some(20)])),
        vec![0, 0, 0],
        vec![0, 0, 0],
        Some(vec![0, 0, 0]),
        vec![0, 1, 2],
        vec![0, 0, 0],
        vec![10, 10, 10],
    );
    let hetero_num_idx = index_from_batch(hetero_num_batch, ZoneMapIndexVersion::V1);
    assert_soa_matches_oracle(
        &hetero_num_idx,
        &[
            SargableQuery::Equals(ScalarValue::Int32(Some(3))),
            SargableQuery::Range(
                Bound::Included(ScalarValue::Int32(Some(1))),
                Bound::Included(ScalarValue::Int32(Some(15))),
            ),
            SargableQuery::IsIn(Arc::new(Int32Array::from(vec![Some(3), Some(15)]))),
            SargableQuery::IsNull(),
        ],
    );
    assert_eq!(hetero_num_idx.zones_as_batch().unwrap().num_rows(), 3);

    let hetero_str_batch = build_batch(
        Arc::new(StringArray::from(vec![Some("a"), None])),
        Arc::new(LargeStringArray::from(vec![Some("z"), None])),
        vec![0, 0],
        vec![0, 0],
        Some(vec![0, 0]),
        vec![0, 1],
        vec![0, 0],
        vec![5, 5],
    );
    let hetero_str_idx = index_from_batch(hetero_str_batch, ZoneMapIndexVersion::V1);
    assert_soa_matches_oracle(
        &hetero_str_idx,
        &[
            SargableQuery::Equals(ScalarValue::Utf8(Some("m".into()))),
            SargableQuery::IsIn(Arc::new(StringArray::from(vec![Some("m")]))),
            SargableQuery::LikePrefix(ScalarValue::Utf8(Some("\u{10FFFF}".into()))),
        ],
    );

    // Regression 4: LikePrefix with no next prefix (`\u{10FFFF}`) across mismatched Utf8 vs
    // LargeUtf8 variants must prune bounded zones identically to Stock (`!(&mx >= prefix)`).
    let lu_batch = build_batch(
        Arc::new(LargeStringArray::from(vec![Some("a"), None])),
        Arc::new(LargeStringArray::from(vec![Some("z"), None])),
        vec![0, 0],
        vec![0, 0],
        Some(vec![0, 0]),
        vec![0, 1],
        vec![0, 0],
        vec![5, 5],
    );
    let lu_idx = index_from_batch(lu_batch, ZoneMapIndexVersion::V1);
    let q_max_utf8 = SargableQuery::LikePrefix(ScalarValue::Utf8(Some("\u{10FFFF}".into())));
    let q_max_large = SargableQuery::LikePrefix(ScalarValue::LargeUtf8(Some("\u{10FFFF}".into())));
    assert_soa_matches_oracle(&lu_idx, &[q_max_utf8.clone(), q_max_large]);
    let mask = lu_idx.soa.evaluate_zones_mask(&q_max_utf8).unwrap();
    assert_eq!(mask[0] & 1, 0, "mismatched bounded zone must be pruned");
    assert_ne!(mask[0] & 2, 0, "missing-extrema comparable zone kept");
}

#[tokio::test]
async fn test_step2a_r2_dictionary_upper_bound_and_mixed_nested_zero_row_batches() {
    // 1. IsIn with Dictionary-encoded string upper bound (`min = Utf8("a")`,
    //    `max = Dictionary<Int32, Utf8>("z")`, query `IsIn(Utf8["m"])`):
    //    Stock unwraps Dictionary via BorrowedBytes and retains the zone/fragment!
    let dict_values = Arc::new(StringArray::from(vec![Some("z")]));
    let max_dict: ArrayRef = Arc::new(
        DictionaryArray::<arrow_array::types::Int32Type>::try_new(
            Int32Array::from(vec![Some(0)]),
            dict_values,
        )
        .unwrap(),
    );
    let dict_upper_batch = build_batch(
        Arc::new(StringArray::from(vec![Some("a")])),
        max_dict,
        vec![0],
        vec![0],
        Some(vec![0]),
        vec![77],
        vec![0],
        vec![10],
    );
    let dict_upper_idx = index_from_batch(dict_upper_batch, ZoneMapIndexVersion::V1);
    let q_in = SargableQuery::IsIn(Arc::new(StringArray::from(vec![Some("m")])));
    assert_soa_matches_oracle(&dict_upper_idx, std::slice::from_ref(&q_in));
    let frags = dict_upper_idx
        .candidate_fragment_ids(&q_in, &NoOpMetricsCollector)
        .await
        .unwrap()
        .unwrap();
    assert!(
        frags.contains(77),
        "fragment 77 must be retained for IsIn(Utf8['m']) against [Utf8('a'), Dict('z')]"
    );

    // 2. Mixed nested/scalar extrema (`min: List<Int32>`, `max: Float64(NaN)` and `Float64(1.0)`):
    //    Directly assert raw-batch load outcome & zones_as_batch() schema/nulls (NOT via idx.zones()).
    let list_dt = DataType::List(Arc::new(Field::new("item", DataType::Int32, true)));
    let mixed_nan_batch = build_batch(
        new_null_array(&list_dt, 1),
        Arc::new(Float64Array::from(vec![Some(f64::NAN)])),
        vec![0],
        vec![0],
        Some(vec![0]),
        vec![5],
        vec![0],
        vec![4],
    );
    let mixed_nan_soa = ZoneMapSoa::from_record_batch(&mixed_nan_batch, ZoneMapIndexVersion::V1)
        .expect("nested min makes both bounds typed List nulls, so V1 load must succeed");
    let mixed_nan_out = mixed_nan_soa.to_record_batch(8192).unwrap();
    assert_eq!(
        mixed_nan_out.column_by_name("min").unwrap().data_type(),
        &list_dt
    );
    assert_eq!(
        mixed_nan_out.column_by_name("max").unwrap().data_type(),
        &list_dt
    );
    assert!(mixed_nan_out.column_by_name("min").unwrap().is_null(0));
    assert!(mixed_nan_out.column_by_name("max").unwrap().is_null(0));

    let mixed_finite_batch = build_batch(
        new_null_array(&list_dt, 1),
        Arc::new(Float64Array::from(vec![Some(1.0)])),
        vec![0],
        vec![0],
        Some(vec![0]),
        vec![5],
        vec![0],
        vec![4],
    );
    let mixed_finite_soa =
        ZoneMapSoa::from_record_batch(&mixed_finite_batch, ZoneMapIndexVersion::V1).unwrap();
    let mixed_finite_out = mixed_finite_soa.to_record_batch(8192).unwrap();
    assert_eq!(
        mixed_finite_out.column_by_name("min").unwrap().data_type(),
        &list_dt
    );
    assert_eq!(
        mixed_finite_out.column_by_name("max").unwrap().data_type(),
        &list_dt
    );
    assert!(mixed_finite_out.column_by_name("min").unwrap().is_null(0));
    assert!(mixed_finite_out.column_by_name("max").unwrap().is_null(0));

    // 3. Zero-row heterogeneous batch (`min: Int32`, `max: Int64`):
    //    Stock's zones_as_batch() uses `min`'s data type for both empty output columns.
    let zero_row_hetero = build_batch(
        arrow_array::new_empty_array(&DataType::Int32),
        arrow_array::new_empty_array(&DataType::Int64),
        vec![],
        vec![],
        Some(vec![]),
        vec![],
        vec![],
        vec![],
    );
    let zero_soa =
        ZoneMapSoa::from_record_batch(&zero_row_hetero, ZoneMapIndexVersion::V1).unwrap();
    let zero_out = zero_soa.to_record_batch(8192).unwrap();
    assert_eq!(zero_out.num_rows(), 0);
    assert_eq!(
        zero_out.column_by_name("min").unwrap().data_type(),
        &DataType::Int32
    );
    assert_eq!(
        zero_out.column_by_name("max").unwrap().data_type(),
        &DataType::Int32
    );
}

#[tokio::test]
async fn test_extended_typed_soa_fsb_decimal_float16_small_ints_bool_parity() {
    use arrow::datatypes::i256;
    use arrow_array::{
        BooleanArray, Decimal128Array, Decimal256Array, FixedSizeBinaryArray, Float16Array,
        Int8Array, Int16Array, UInt8Array, UInt16Array,
    };

    // 1. FixedSizeBinary(16): prefix ties, inverted range, cross-width query, missing extrema
    let mut k1 = [0u8; 16];
    k1[..8].copy_from_slice(b"samepref");
    k1[15] = 1;
    let mut k2 = [0u8; 16];
    k2[..8].copy_from_slice(b"samepref");
    k2[15] = 5;
    let mut k3 = [0u8; 16];
    k3[..8].copy_from_slice(b"samepref");
    k3[15] = 3;
    let fsb_batch = build_batch(
        Arc::new(
            FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                [Some(k1), Some([0x10; 16]), None].into_iter(),
                16,
            )
            .unwrap(),
        ),
        Arc::new(
            FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                [Some(k2), Some([0x20; 16]), None].into_iter(),
                16,
            )
            .unwrap(),
        ),
        vec![0, 0, 0],
        vec![0, 0, 0],
        Some(vec![0, 0, 0]),
        vec![0, 1, 2],
        vec![0, 0, 0],
        vec![10, 10, 1],
    );
    let fsb_idx = index_from_batch(fsb_batch, ZoneMapIndexVersion::V1);
    let mut fsb_in_keys: Vec<[u8; 16]> = (0..20u8)
        .map(|b| {
            let mut a = [0u8; 16];
            a[0] = b;
            a
        })
        .collect();
    fsb_in_keys.push(k3);
    let fsb_in_arr: ArrayRef = Arc::new(
        FixedSizeBinaryArray::try_from_iter(fsb_in_keys.iter().map(|k| k.as_slice())).unwrap(),
    );
    let fsb_cross_width_arr: ArrayRef = Arc::new(
        FixedSizeBinaryArray::try_from_iter([[0x15u8; 8].as_slice()].into_iter()).unwrap(),
    );
    assert_soa_matches_oracle(
        &fsb_idx,
        &[
            SargableQuery::Equals(ScalarValue::FixedSizeBinary(16, Some(k3.to_vec()))),
            SargableQuery::Equals(ScalarValue::FixedSizeBinary(8, Some(vec![0x15; 8]))),
            SargableQuery::Range(
                Bound::Excluded(ScalarValue::FixedSizeBinary(16, Some(k1.to_vec()))),
                Bound::Excluded(ScalarValue::FixedSizeBinary(16, Some(k2.to_vec()))),
            ),
            SargableQuery::Range(
                Bound::Included(ScalarValue::FixedSizeBinary(16, Some([0x20; 16].to_vec()))),
                Bound::Included(ScalarValue::FixedSizeBinary(16, Some([0x10; 16].to_vec()))),
            ),
            SargableQuery::IsIn(fsb_in_arr),
            SargableQuery::IsIn(fsb_cross_width_arr),
        ],
    );

    // 2. Decimal128 (with Excluded(MAX/MIN), inverted, IsIn K>16, and precision/scale mismatch)
    let dec128_batch = build_batch(
        Arc::new(
            Decimal128Array::from(vec![Some(10), Some(5), None])
                .with_precision_and_scale(38, 2)
                .unwrap(),
        ),
        Arc::new(
            Decimal128Array::from(vec![Some(20), Some(6), None])
                .with_precision_and_scale(38, 2)
                .unwrap(),
        ),
        vec![0, 0, 0],
        vec![0, 0, 0],
        Some(vec![0, 0, 0]),
        vec![0, 1, 2],
        vec![0, 0, 0],
        vec![10, 10, 2],
    );
    let dec128_idx = index_from_batch(dec128_batch, ZoneMapIndexVersion::V1);
    let dec128_in: ArrayRef = Arc::new(
        Decimal128Array::from((0..24i128).map(Some).collect::<Vec<_>>())
            .with_precision_and_scale(38, 2)
            .unwrap(),
    );
    assert_soa_matches_oracle(
        &dec128_idx,
        &[
            SargableQuery::Equals(ScalarValue::Decimal128(Some(15), 38, 2)),
            SargableQuery::Equals(ScalarValue::Decimal128(Some(15), 18, 2)), // scale/precision mismatch
            SargableQuery::Range(
                Bound::Excluded(ScalarValue::Decimal128(Some(5), 38, 2)),
                Bound::Excluded(ScalarValue::Decimal128(Some(6), 38, 2)),
            ),
            SargableQuery::Range(
                Bound::Excluded(ScalarValue::Decimal128(Some(i128::MAX), 38, 2)),
                Bound::Unbounded,
            ),
            SargableQuery::Range(
                Bound::Unbounded,
                Bound::Excluded(ScalarValue::Decimal128(Some(i128::MIN), 38, 2)),
            ),
            SargableQuery::Range(
                Bound::Included(ScalarValue::Decimal128(Some(18), 38, 2)),
                Bound::Included(ScalarValue::Decimal128(Some(12), 38, 2)),
            ),
            SargableQuery::IsIn(dec128_in),
        ],
    );

    // 3. Decimal256
    let dec256_batch = build_batch(
        Arc::new(
            Decimal256Array::from(vec![Some(i256::from_i128(100)), None])
                .with_precision_and_scale(76, 0)
                .unwrap(),
        ),
        Arc::new(
            Decimal256Array::from(vec![Some(i256::from_i128(200)), None])
                .with_precision_and_scale(76, 0)
                .unwrap(),
        ),
        vec![0, 0],
        vec![0, 0],
        Some(vec![0, 0]),
        vec![0, 1],
        vec![0, 0],
        vec![10, 2],
    );
    let dec256_idx = index_from_batch(dec256_batch, ZoneMapIndexVersion::V1);
    let dec256_in: ArrayRef = Arc::new(
        Decimal256Array::from(vec![Some(i256::from_i128(150)), Some(i256::from_i128(999))])
            .with_precision_and_scale(76, 0)
            .unwrap(),
    );
    assert_soa_matches_oracle(
        &dec256_idx,
        &[
            SargableQuery::Equals(ScalarValue::Decimal256(Some(i256::from_i128(150)), 76, 0)),
            SargableQuery::Range(
                Bound::Excluded(ScalarValue::Decimal256(Some(i256::MAX), 76, 0)),
                Bound::Unbounded,
            ),
            SargableQuery::IsIn(dec256_in),
        ],
    );

    // 4. Float16 (sortable bijection + ±0.0 + ±NaN + IsIn K>16 + legacy V0 NaN-max)
    let f16s = [
        -half::f16::NAN,
        half::f16::NEG_INFINITY,
        half::f16::from_f32(-10.0),
        half::f16::from_f32(-0.0),
        half::f16::from_f32(0.0),
        half::f16::from_f32(10.0),
        half::f16::INFINITY,
        half::f16::NAN,
    ];
    for w in f16s.windows(2) {
        assert!(super::soa::f16_to_sortable_i32(w[0]) < super::soa::f16_to_sortable_i32(w[1]));
    }
    let f16_batch = build_batch(
        Arc::new(Float16Array::from(vec![
            Some(half::f16::from_f32(1.0)),
            Some(half::f16::from_f32(-0.0)),
            None,
        ])),
        Arc::new(Float16Array::from(vec![
            Some(half::f16::from_f32(1.0)),
            Some(half::f16::from_f32(5.0)),
            None,
        ])),
        vec![0, 0, 0],
        vec![1, 1, 0],
        Some(vec![0, 1, 0]),
        vec![0, 1, 2],
        vec![0, 0, 0],
        vec![10, 10, 2],
    );
    let f16_idx = index_from_batch(f16_batch, ZoneMapIndexVersion::V1);
    let mut f16_in_vals: Vec<Option<half::f16>> = (2..22)
        .map(|k| Some(half::f16::from_f32(k as f32 * 10.0)))
        .collect();
    f16_in_vals.push(Some(half::f16::NAN));
    let f16_in_arr: ArrayRef = Arc::new(Float16Array::from(f16_in_vals));
    assert_soa_matches_oracle(
        &f16_idx,
        &[
            SargableQuery::Equals(ScalarValue::Float16(Some(half::f16::from_f32(0.0)))),
            SargableQuery::Equals(ScalarValue::Float16(Some(half::f16::from_f32(-0.0)))),
            SargableQuery::Equals(ScalarValue::Float16(Some(half::f16::NAN))),
            SargableQuery::Equals(ScalarValue::Float16(Some(-half::f16::NAN))),
            SargableQuery::Range(
                Bound::Included(ScalarValue::Float16(Some(half::f16::from_f32(10.0)))),
                Bound::Unbounded,
            ),
            SargableQuery::Range(
                Bound::Unbounded,
                Bound::Excluded(ScalarValue::Float16(Some(half::f16::from_f32(-1.0)))),
            ),
            SargableQuery::IsIn(f16_in_arr),
        ],
    );

    // 5. Int8, Int16, UInt8, UInt16, Boolean
    let i8_idx = index_from_batch(
        build_batch(
            Arc::new(Int8Array::from(vec![Some(-10), Some(5), None])),
            Arc::new(Int8Array::from(vec![Some(0), Some(6), None])),
            vec![0, 0, 0],
            vec![0, 0, 0],
            Some(vec![0, 0, 0]),
            vec![0, 1, 2],
            vec![0, 0, 0],
            vec![5, 5, 1],
        ),
        ZoneMapIndexVersion::V1,
    );
    assert_soa_matches_oracle(
        &i8_idx,
        &[
            SargableQuery::Equals(ScalarValue::Int8(Some(-5))),
            SargableQuery::Range(
                Bound::Excluded(ScalarValue::Int8(Some(5))),
                Bound::Excluded(ScalarValue::Int8(Some(6))),
            ),
            SargableQuery::Range(
                Bound::Excluded(ScalarValue::Int8(Some(i8::MAX))),
                Bound::Unbounded,
            ),
            SargableQuery::IsIn(Arc::new(Int8Array::from(vec![Some(-5), Some(100)]))),
        ],
    );

    let u8_idx = index_from_batch(
        build_batch(
            Arc::new(UInt8Array::from(vec![Some(1), Some(200)])),
            Arc::new(UInt8Array::from(vec![Some(10), Some(255)])),
            vec![0, 0],
            vec![0, 0],
            Some(vec![0, 0]),
            vec![0, 1],
            vec![0, 0],
            vec![5, 5],
        ),
        ZoneMapIndexVersion::V1,
    );
    assert_soa_matches_oracle(
        &u8_idx,
        &[
            SargableQuery::Equals(ScalarValue::UInt8(Some(5))),
            SargableQuery::IsIn(Arc::new(UInt8Array::from(vec![Some(5), Some(250)]))),
        ],
    );

    let i16_idx = index_from_batch(
        build_batch(
            Arc::new(Int16Array::from(vec![Some(-1000), Some(500)])),
            Arc::new(Int16Array::from(vec![Some(0), Some(600)])),
            vec![0, 0],
            vec![0, 0],
            Some(vec![0, 0]),
            vec![0, 1],
            vec![0, 0],
            vec![5, 5],
        ),
        ZoneMapIndexVersion::V1,
    );
    assert_soa_matches_oracle(
        &i16_idx,
        &[
            SargableQuery::Equals(ScalarValue::Int16(Some(550))),
            SargableQuery::IsIn(Arc::new(Int16Array::from(vec![Some(-500), Some(700)]))),
        ],
    );

    let u16_idx = index_from_batch(
        build_batch(
            Arc::new(UInt16Array::from(vec![Some(10), Some(50000)])),
            Arc::new(UInt16Array::from(vec![Some(20), Some(60000)])),
            vec![0, 0],
            vec![0, 0],
            Some(vec![0, 0]),
            vec![0, 1],
            vec![0, 0],
            vec![5, 5],
        ),
        ZoneMapIndexVersion::V1,
    );
    assert_soa_matches_oracle(
        &u16_idx,
        &[
            SargableQuery::Equals(ScalarValue::UInt16(Some(55000))),
            SargableQuery::IsIn(Arc::new(UInt16Array::from(vec![Some(15), Some(65000)]))),
        ],
    );

    let bool_idx = index_from_batch(
        build_batch(
            Arc::new(BooleanArray::from(vec![
                Some(false),
                Some(true),
                Some(false),
                None,
            ])),
            Arc::new(BooleanArray::from(vec![
                Some(false),
                Some(true),
                Some(true),
                None,
            ])),
            vec![0, 0, 0, 0],
            vec![0, 0, 0, 0],
            Some(vec![0, 0, 0, 0]),
            vec![0, 1, 2, 3],
            vec![0, 0, 0, 0],
            vec![5, 5, 5, 2],
        ),
        ZoneMapIndexVersion::V1,
    );
    assert_soa_matches_oracle(
        &bool_idx,
        &[
            SargableQuery::Equals(ScalarValue::Boolean(Some(true))),
            SargableQuery::Equals(ScalarValue::Boolean(Some(false))),
            SargableQuery::Range(
                Bound::Excluded(ScalarValue::Boolean(Some(false))),
                Bound::Unbounded,
            ),
            SargableQuery::Range(
                Bound::Excluded(ScalarValue::Boolean(Some(true))),
                Bound::Unbounded,
            ),
            SargableQuery::IsIn(Arc::new(BooleanArray::from(vec![Some(true)]))),
            SargableQuery::IsIn(Arc::new(BooleanArray::from(vec![Some(false), None]))),
        ],
    );
}

#[tokio::test]
#[ignore = "manual release-mode warm 13k-zone micro-benchmark for Gate 1 §3 verification"]
#[allow(clippy::print_stdout)]
async fn bench_warm_13k_zones_timestamp_and_uuid() {
    use super::super::SearchResult;
    use super::ZoneMapStatistics;
    use lance_select::{RowAddrTreeMap, RowSetOps};
    use std::time::Instant;

    const Z: usize = 13_000;
    const ITERS: usize = 200;

    fn stock_search_oracle(
        idx: &ZoneMapIndex,
        zones: &[ZoneMapStatistics],
        q: &SargableQuery,
    ) -> RowAddrTreeMap {
        let mut map = RowAddrTreeMap::new();
        for z in zones {
            if idx.evaluate_zone_against_query(z, q).unwrap() {
                let start = (z.bound.fragment_id << 32) + z.bound.start;
                let end = start + z.bound.length as u64;
                map.insert_range(start..end);
            }
        }
        map
    }

    // 1. TimestampMicrosecond (13,000 sorted non-overlapping zones)
    let ts_mins: Vec<Option<i64>> = (0..Z as i64).map(|i| Some(i * 1_000_000)).collect();
    let ts_maxs: Vec<Option<i64>> = (0..Z as i64)
        .map(|i| Some(i * 1_000_000 + 999_999))
        .collect();
    let ts_batch = build_batch(
        Arc::new(TimestampMicrosecondArray::from(ts_mins)),
        Arc::new(TimestampMicrosecondArray::from(ts_maxs)),
        vec![0; Z],
        vec![0; Z],
        Some(vec![0; Z]),
        (0..Z as u64).map(|i| i / 64).collect(),
        (0..Z as u64).map(|i| (i % 64) * 8192).collect(),
        vec![8192; Z],
    );
    let ts_idx = index_from_batch(ts_batch, ZoneMapIndexVersion::V1);
    let ts_zones = ts_idx.zones();

    let ts_in_vals: ArrayRef = Arc::new(TimestampMicrosecondArray::from(
        (0..64i64)
            .map(|k| Some((k * 197 + 13) * 1_000_000 + 500))
            .collect::<Vec<_>>(),
    ));
    let ts_queries: [(&str, SargableQuery); 3] = [
        (
            "ts_eq",
            SargableQuery::Equals(ScalarValue::TimestampMicrosecond(Some(6_500_000_500), None)),
        ),
        (
            "ts_range_1pct",
            SargableQuery::Range(
                Bound::Included(ScalarValue::TimestampMicrosecond(Some(5_000_000_000), None)),
                Bound::Included(ScalarValue::TimestampMicrosecond(Some(5_130_000_000), None)),
            ),
        ),
        ("ts_in_64", SargableQuery::IsIn(ts_in_vals)),
    ];

    for (name, q) in &ts_queries {
        // Verify exact end-to-end RowAddrTreeMap parity before timing
        let stock_map = stock_search_oracle(&ts_idx, &ts_zones, q);
        let soa_res = ts_idx.search(q, &NoOpMetricsCollector).await.unwrap();
        assert_eq!(
            soa_res,
            SearchResult::at_most(stock_map),
            "full search() RowAddrTreeMap parity mismatch on {name}"
        );
        let soa_cnt: usize = ts_idx
            .soa
            .evaluate_zones_mask(q)
            .unwrap()
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum();

        let t0 = Instant::now();
        let mut stock_rows = 0u64;
        for _ in 0..ITERS {
            let m = stock_search_oracle(&ts_idx, &ts_zones, q);
            stock_rows += m.len().unwrap_or(0);
        }
        let stock_search_us = t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;

        let t1 = Instant::now();
        let mut soa_rows = 0u64;
        for _ in 0..ITERS {
            let SearchResult::AtMost(m) = ts_idx.search(q, &NoOpMetricsCollector).await.unwrap()
            else {
                panic!("expected AtMost");
            };
            soa_rows += m.len().unwrap_or(0);
        }
        let soa_search_us = t1.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
        assert_eq!(stock_rows, soa_rows);
        println!(
            "BENCH_SEARCH {name}: stock={stock_search_us:.1} us, soa={soa_search_us:.1} us, speedup={:.2}x (hits={soa_cnt}/{Z})",
            stock_search_us / soa_search_us
        );
    }

    // 2. Utf8 UUID (13,000 sorted non-overlapping UUID-like zones)
    let uuid_mins: Vec<String> = (0..Z)
        .map(|i| format!("{:08x}-0000-4000-8000-{:012x}", i * 16, i))
        .collect();
    let uuid_maxs: Vec<String> = (0..Z)
        .map(|i| format!("{:08x}-ffff-4000-8000-{:012x}", i * 16 + 15, i))
        .collect();
    let uuid_batch = build_batch(
        Arc::new(StringArray::from(
            uuid_mins
                .iter()
                .map(|s| Some(s.as_str()))
                .collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            uuid_maxs
                .iter()
                .map(|s| Some(s.as_str()))
                .collect::<Vec<_>>(),
        )),
        vec![0; Z],
        vec![0; Z],
        Some(vec![0; Z]),
        (0..Z as u64).map(|i| i / 64).collect(),
        (0..Z as u64).map(|i| (i % 64) * 8192).collect(),
        vec![8192; Z],
    );
    let uuid_idx = index_from_batch(uuid_batch, ZoneMapIndexVersion::V1);
    let uuid_zones = uuid_idx.zones();

    let uuid_in_strings: Vec<String> = (0..64usize)
        .map(|k| format!("{:08x}-1234-4000-8000-{:012x}", (k * 197 + 13) * 16 + 7, k))
        .collect();
    let uuid_in_vals: ArrayRef = Arc::new(StringArray::from(
        uuid_in_strings
            .iter()
            .map(|s| Some(s.as_str()))
            .collect::<Vec<_>>(),
    ));
    let uuid_queries: [(&str, SargableQuery); 4] = [
        (
            "uuid_eq",
            SargableQuery::Equals(ScalarValue::Utf8(Some(format!(
                "{:08x}-1234-4000-8000-{:012x}",
                6500 * 16 + 3,
                6500
            )))),
        ),
        (
            "uuid_range_1pct",
            SargableQuery::Range(
                Bound::Included(ScalarValue::Utf8(Some(format!(
                    "{:08x}-0000-4000-8000-000000000000",
                    5000 * 16
                )))),
                Bound::Included(ScalarValue::Utf8(Some(format!(
                    "{:08x}-ffff-4000-8000-ffffffffffff",
                    5130 * 16
                )))),
            ),
        ),
        ("uuid_in_64", SargableQuery::IsIn(uuid_in_vals)),
        (
            "uuid_prefix",
            SargableQuery::LikePrefix(ScalarValue::Utf8(Some(format!("{:06x}", (6500 * 16) >> 8)))),
        ),
    ];

    for (name, q) in &uuid_queries {
        let stock_map = stock_search_oracle(&uuid_idx, &uuid_zones, q);
        let soa_res = uuid_idx.search(q, &NoOpMetricsCollector).await.unwrap();
        assert_eq!(
            soa_res,
            SearchResult::at_most(stock_map),
            "full search() RowAddrTreeMap parity mismatch on {name}"
        );
        let soa_cnt: usize = uuid_idx
            .soa
            .evaluate_zones_mask(q)
            .unwrap()
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum();

        let t0 = Instant::now();
        let mut stock_rows = 0u64;
        for _ in 0..ITERS {
            let m = stock_search_oracle(&uuid_idx, &uuid_zones, q);
            stock_rows += m.len().unwrap_or(0);
        }
        let stock_search_us = t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;

        let t1 = Instant::now();
        let mut soa_rows = 0u64;
        for _ in 0..ITERS {
            let SearchResult::AtMost(m) = uuid_idx.search(q, &NoOpMetricsCollector).await.unwrap()
            else {
                panic!("expected AtMost");
            };
            soa_rows += m.len().unwrap_or(0);
        }
        let soa_search_us = t1.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
        assert_eq!(stock_rows, soa_rows);
        println!(
            "BENCH_SEARCH {name}: stock={stock_search_us:.1} us, soa={soa_search_us:.1} us, speedup={:.2}x (hits={soa_cnt}/{Z})",
            stock_search_us / soa_search_us
        );
    }

    // 3. FixedSizeBinary(16), Decimal128, Float16 (13,000 zones — Gatekeeper fallback workload)
    let keys: Vec<[u8; 16]> = (0..Z as u128).map(u128::to_be_bytes).collect();
    let fsb_col: ArrayRef = Arc::new(
        arrow_array::FixedSizeBinaryArray::try_from_iter(keys.iter().map(|k| k.as_slice()))
            .unwrap(),
    );
    let dec_col: ArrayRef = Arc::new(
        arrow_array::Decimal128Array::from((0..Z as i128).collect::<Vec<_>>())
            .with_precision_and_scale(38, 0)
            .unwrap(),
    );
    let f16_col: ArrayRef = Arc::new(arrow_array::Float16Array::from(
        (0..Z)
            .map(|i| half::f16::from_f32(i as f32))
            .collect::<Vec<_>>(),
    ));
    for (name, col, target) in [
        (
            "fsb16",
            fsb_col,
            ScalarValue::FixedSizeBinary(16, Some(6500u128.to_be_bytes().to_vec())),
        ),
        (
            "decimal128",
            dec_col,
            ScalarValue::Decimal128(Some(6500), 38, 0),
        ),
        (
            "float16",
            f16_col,
            ScalarValue::Float16(Some(half::f16::from_f32(6500.0))),
        ),
    ] {
        let batch = build_batch(
            col.clone(),
            col,
            vec![0; Z],
            vec![0; Z],
            Some(vec![0; Z]),
            (0..Z as u64).map(|i| i / 64).collect(),
            (0..Z as u64).map(|i| (i % 64) * 8192).collect(),
            vec![8192; Z],
        );
        let idx = index_from_batch(batch, ZoneMapIndexVersion::V1);
        let zones = idx.zones();
        for (kind, q) in [
            ("eq", SargableQuery::Equals(target.clone())),
            (
                "range",
                SargableQuery::Range(Bound::Included(target.clone()), Bound::Included(target)),
            ),
        ] {
            let stock_map = stock_search_oracle(&idx, &zones, &q);
            let soa_res = idx.search(&q, &NoOpMetricsCollector).await.unwrap();
            assert_eq!(
                soa_res,
                SearchResult::at_most(stock_map),
                "full search() parity mismatch on {name}_{kind}"
            );
            let t0 = Instant::now();
            let mut stock_rows = 0u64;
            for _ in 0..ITERS {
                let m = stock_search_oracle(&idx, &zones, &q);
                stock_rows += m.len().unwrap_or(0);
            }
            let stock_us = t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
            let t1 = Instant::now();
            let mut soa_rows = 0u64;
            for _ in 0..ITERS {
                let SearchResult::AtMost(m) = idx.search(&q, &NoOpMetricsCollector).await.unwrap()
                else {
                    panic!("expected AtMost");
                };
                soa_rows += m.len().unwrap_or(0);
            }
            let soa_us = t1.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
            assert_eq!(stock_rows, soa_rows);
            println!(
                "BENCH_SEARCH {name}_{kind}: stock={stock_us:.1} us, soa={soa_us:.1} us, speedup={:.2}x",
                stock_us / soa_us
            );
        }
    }
}
